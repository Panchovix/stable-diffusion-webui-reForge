# Recipes from ComfyUI comfy_extras/nodes_minimax_h3.py at 026ed501 (CANVAS_MULTIPLE, line 32, FPS and
# AUDIO_LATENT_FPS, lines 36-37, IMAGE_SIZE and the image reference sizes, lines 39-42, align_frame_count,
# video_latent_t and temporal_shape, lines 51-64, _resize, lines 81-85, _av_latent and _empty_av_latent, lines 98-108,
# MiniMaxH3ImageToVideo, lines 133-180, MiniMaxH3SigmaShift, lines 412-453, _size_short_edge, _resize_to and
# _image_refs, lines 708-737, and MiniMaxH3ImageConditioning, lines 740-775). The constants and helpers are copied as
# they are. Each recipe is the node method named above it without the node layer: the conditioning ones return the
# positive and the empty latent, the shift one takes the unet and returns the patched clone. tools/comfy_contract.json
# keeps the hash of every upstream body.
import torch

import comfy.model_management
import comfy.model_sampling
import comfy.nested_tensor
import comfy.utils
import node_helpers

CANVAS_MULTIPLE = 32
FPS = 24
AUDIO_LATENT_FPS = 40

IMAGE_SIZE = 2048
# MiniMax-H3-Image edit references: Qwen sees them at a 1024 short edge, the VAE within a 1024-2048 short edge
IMAGE_REF_SHORT_EDGE = 1024
IMAGE_REF_VAE_MAX_SHORT_EDGE = 2048


def align_frame_count(n):
    while n % 17 != 5:
        n += 1
    return n


def video_latent_t(frame_count):
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def temporal_shape(length):
    frame_count = align_frame_count(max(5, length))
    duration = frame_count / FPS
    return frame_count, video_latent_t(frame_count), round(duration * AUDIO_LATENT_FPS)


def _resize(image, width, height, crop):
    # image [B, H, W, C] -> [B, height, width, 3]
    samples = image[..., :3].movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, width, height, "lanczos", crop)
    return samples.movedim(1, -1)


def _av_latent(width, height, latent_t, audio_t, batch_size=1):
    video = torch.zeros([batch_size, 24, latent_t, height // 16, width // 16],
                        device=comfy.model_management.intermediate_device())
    audio = torch.zeros([batch_size, 32, 2, audio_t],
                        device=comfy.model_management.intermediate_device())
    return {"samples": comfy.nested_tensor.NestedTensor((video, audio))}


def _empty_av_latent(width, height, length, batch_size=1):
    frame_count, latent_t, audio_t = temporal_shape(length)
    return _av_latent(width, height, latent_t, audio_t, batch_size), frame_count


# MiniMaxH3ImageToVideo.execute
def minimax_h3_image_to_video(clip, vae, prompt, width, height, length, first_frame=None, last_frame=None):
    latent, frame_count = _empty_av_latent(width, height, length)

    images = []
    keyframes = []
    if first_frame is not None:
        # geometry anchor: plain stretch to canvas
        img = _resize(first_frame[:1], width, height, "disabled")
        images.append(img)
        keyframes.append({"resolved_frame_index": 0, "image": img})
    if last_frame is not None:
        # follower: aspect-preserving cover-crop
        img = _resize(last_frame[:1], width, height, "center")
        images.append(img)
        keyframes.append({"resolved_frame_index": frame_count - 1, "image": img})

    tokens = clip.tokenize(prompt, images=images)
    cond = clip.encode_from_tokens_scheduled(tokens)

    if keyframes:
        for kf in keyframes:
            kf["latent"] = vae.encode(kf.pop("image"))
        cond = node_helpers.conditioning_set_values(cond, {"minimax_keyframes": keyframes})
    return cond, latent


# MiniMaxH3SigmaShift.execute
def minimax_h3_sigma_shift(unet, shift_video, shift_audio):
    m = unet.clone()

    class ModelSamplingAdvanced(comfy.model_sampling.ModelSamplingAV, comfy.model_sampling.CONST):
        pass

    original = m.get_model_object("model_sampling")
    model_sampling = ModelSamplingAdvanced(unet.model.model_config)
    model_sampling.set_parameters(shift=shift_video, audio_shift=shift_audio)
    if hasattr(original, "noise_scale"):
        model_sampling.set_noise_scale(original.noise_scale)
    m.add_object_patch("model_sampling", model_sampling)

    to = m.model_options["transformer_options"] = m.model_options.get("transformer_options", {}).copy()
    to["minimax_h3_sigma_shift_video"] = shift_video
    to["minimax_h3_sigma_shift_audio"] = shift_audio
    return m


def _size_short_edge(width, height, low, high):
    """Aspect-preserving scale putting the short edge inside [low, high], rounded to the canvas grid."""
    scale = min(max(min(width, height), low), high) / min(width, height)
    return tuple(max(CANVAS_MULTIPLE, round(side * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE) for side in (width, height))


def _resize_to(image, size):
    # lanczos round-trips through 8 bit: an image already at its size stays untouched
    if (image.shape[2], image.shape[1]) == size:
        return image[..., :3]
    return _resize(image, size[0], size[1], "disabled")


def _image_refs(images, vae, vision_size, vae_size):
    """Reference slots in order (image_1 is the image to edit) -> the pictures, their Qwen copies and, with a VAE,
    the DiT reference blocks.

    vision_size / vae_size map an image's (width, height) to the size each consumer sees.
    """
    names = sorted(images or {}, key=lambda name: int(name.rsplit("_", 1)[-1]))
    images = [images[name][:1] for name in names if images[name] is not None]
    vision_images = []
    refs = []
    for image in images:
        size = (image.shape[2], image.shape[1])
        vision_images.append(_resize_to(image, vision_size(*size)))
        if vae is not None:
            z = vae.encode(_resize_to(image, vae_size(*size)))
            refs.append({"kind": "image", "latent_h": z.shape[-2], "latent_w": z.shape[-1], "latent": z})
    return images, vision_images, refs


# MiniMaxH3ImageConditioning.execute
def minimax_h3_image_conditioning(clip, prompt, width, height, vae=None, images=None):
    vae_size = lambda w, h: _size_short_edge(w, h, IMAGE_REF_SHORT_EDGE, IMAGE_REF_VAE_MAX_SHORT_EDGE)
    images, vision_images, refs = _image_refs(images, vae, lambda w, h: _size_short_edge(w, h, IMAGE_REF_SHORT_EDGE, IMAGE_REF_SHORT_EDGE), vae_size)
    cond = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=vision_images, picture_label="Picture %d: "))
    if refs:
        cond = node_helpers.conditioning_set_values(cond, {"minimax_refs": refs})
    if not (width and height):
        size = vae_size(images[0].shape[2], images[0].shape[1]) if images else (IMAGE_SIZE, IMAGE_SIZE)
        width, height = width or size[0], height or size[1]
    latent = torch.zeros([1, 24, 1, height // 16, width // 16], device=comfy.model_management.intermediate_device())
    return cond, {"samples": latent}
