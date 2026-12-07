# Recipes from ComfyUI comfy_extras/nodes_lt.py at 026ed501 (EmptyLTXVLatentVideo, lines 63-86, LTXVImgToVideoInplace,
# lines 133-177, _append_guide_attention_entry, conditioning_get_any_value, video_vae_downscale_factors, get_noise_mask and
# get_keyframe_idxs, lines 180-255, LTXVAddGuide without replace_latent_frames, lines 257-528, LTXVCropGuides, lines
# 655-696, LTXVConditioning, lines 699-720, LTXVScheduler, lines 768-831, encode_single_frame, decode_single_frame and
# preprocess, lines 833-871, LTXVPreprocess, lines 874-899, LTXVConcatAVLatent with its static method fit_audio, lines
# 903-975, and LTXVSeparateAVLatent, lines 978-1008). The helpers are copied as they are. Each recipe is the node method
# named above it without the node layer: the latent ones take and return the latent dicts of the node, the conditioning
# one takes and returns the positive and the negative, the guide ones take and return both and the latent dict, the
# scheduler returns the sigmas, the preprocess takes and returns the images. The class methods of LTXVAddGuide and the
# static method fit_audio are module functions here, with PATCHIFIER as a module constant, declared as the local_delta of
# the ones that call them. tools/comfy_contract.json keeps the hash of every upstream body.
import math
from io import BytesIO

import av
import numpy as np
import torch

import comfy.model_management
import comfy.nested_tensor
import comfy.utils
import node_helpers
from comfy.ldm.lightricks.symmetric_patchifier import SymmetricPatchifier, latent_to_pixel_coords

PATCHIFIER = SymmetricPatchifier(1, start_end=True)


# EmptyLTXVLatentVideo.execute
def empty_ltxv_latent_video(width, height, length, batch_size=1):
    latent = torch.zeros([batch_size, 128, ((length - 1) // 8) + 1, height // 32, width // 32], device=comfy.model_management.intermediate_device())
    return {"samples": latent, "downscale_ratio_spacial": 32}


# LTXVImgToVideoInplace.execute
def ltxv_img_to_video_inplace(vae, image, latent, strength, bypass=False):
    if bypass:
        return latent

    samples = latent["samples"].clone()
    _, height_scale_factor, width_scale_factor = video_vae_downscale_factors(vae)

    _, _, _, latent_height, latent_width = samples.shape
    width = latent_width * width_scale_factor
    height = latent_height * height_scale_factor

    if image.shape[1] != height or image.shape[2] != width:
        pixels = comfy.utils.common_upscale(image.movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
    else:
        pixels = image
    encode_pixels = pixels[:, :, :, :3]
    t = vae.encode(encode_pixels)

    samples[:, :, :t.shape[2]] = t

    conditioning_latent_frames_mask = get_noise_mask(latent)
    conditioning_latent_frames_mask[:, :, :t.shape[2]] = 1.0 - strength

    return {"samples": samples, "noise_mask": conditioning_latent_frames_mask}


def _append_guide_attention_entry(positive, negative, pre_filter_count, latent_shape, strength=1.0, attention_mask=None):
    """Append a guide_attention_entry to both positive and negative conditioning.

    Each entry tracks one guide reference for per-reference attention control.
    Entries are derived independently from each conditioning to avoid cross-contamination.
    """
    new_entry = {
        "pre_filter_count": pre_filter_count,
        "strength": strength,
        "pixel_mask": attention_mask.unsqueeze(0).unsqueeze(0) if attention_mask is not None else None,  # reshape to (1, 1, F, H, W)
        "latent_shape": latent_shape,
    }

    results = []
    for cond in (positive, negative):
        # Read existing entries from this specific conditioning
        existing = []
        for t in cond:
            found = t[1].get("guide_attention_entries", None)
            if found is not None:
                existing = found
                break
        # Shallow copy only and append (pixel_mask is never mutated).
        entries = [*existing, new_entry]
        results.append(node_helpers.conditioning_set_values(
            cond, {"guide_attention_entries": entries}
        ))
    return results[0], results[1]


def conditioning_get_any_value(conditioning, key, default=None):
    for t in conditioning:
        if key in t[1]:
            return t[1][key]
    return default


def video_vae_downscale_factors(vae):
    # Image and audio VAEs leave this unset; without the check the nodes fail with an unpack TypeError.
    factors = getattr(vae, "downscale_index_formula", None)
    if factors is None:
        raise ValueError("This node needs a video VAE, such as the LTXV VAE. The connected VAE does not encode video.")
    return factors


def get_noise_mask(latent):
    noise_mask = latent.get("noise_mask", None)
    latent_image = latent["samples"]
    if noise_mask is None:
        batch_size, _, latent_length, _, _ = latent_image.shape
        noise_mask = torch.ones(
            (batch_size, 1, latent_length, 1, 1),
            dtype=torch.float32,
            device=latent_image.device,
        )
    else:
        noise_mask = noise_mask.clone()
    return noise_mask


def get_keyframe_idxs(cond, latent_shape=None):
    keyframe_idxs = conditioning_get_any_value(cond, "keyframe_idxs", None)
    if keyframe_idxs is None:
        return None, 0
    # Get number of keyframes from latent_shape or guide_attention_entries if available
    if latent_shape is not None and len(latent_shape) == 5:
        tokens_per_frame = latent_shape[-2] * latent_shape[-1]
        num_keyframes = keyframe_idxs.shape[2] // tokens_per_frame
        return keyframe_idxs, num_keyframes
    entries = conditioning_get_any_value(cond, "guide_attention_entries", None)
    if entries:
        num_keyframes = sum(e["latent_shape"][0] for e in entries)
        return keyframe_idxs, num_keyframes
    # fallback, may under-count if keyframes share t-start
    # keyframe_idxs contains start/end positions (last dimension), checking for unqiue values only for start
    num_keyframes = torch.unique(keyframe_idxs[:, 0, :, 0]).shape[0]
    return keyframe_idxs, num_keyframes


# LTXVAddGuide.encode, a class method of the node, as a module function
def encode(vae, latent_width, latent_height, images, scale_factors, latent_downscale_factor=1):
    time_scale_factor, width_scale_factor, height_scale_factor = scale_factors
    images = images[:(images.shape[0] - 1) // time_scale_factor * time_scale_factor + 1]
    target_width = int(latent_width * width_scale_factor / latent_downscale_factor)
    target_height = int(latent_height * height_scale_factor / latent_downscale_factor)
    pixels = comfy.utils.common_upscale(images.movedim(-1, 1), target_width, target_height, "bilinear", crop="center").movedim(1, -1)
    encode_pixels = pixels[:, :, :, :3]
    t = vae.encode(encode_pixels)
    return encode_pixels, t


# LTXVAddGuide.dilate_latent, a class method of the node, as a module function
def dilate_latent(guide_latent, latent_downscale_factor):
    if latent_downscale_factor <= 1:
        return guide_latent, None
    scale = int(latent_downscale_factor)
    dilated_shape = guide_latent.shape[:3] + (guide_latent.shape[3] * scale, guide_latent.shape[4] * scale)
    dilated = torch.zeros(dilated_shape, device=guide_latent.device, dtype=guide_latent.dtype)
    dilated[..., ::scale, ::scale] = guide_latent
    dilated_mask = torch.full(
        (dilated.shape[0], 1, dilated.shape[2], dilated.shape[3], dilated.shape[4]),
        -1.0, device=guide_latent.device, dtype=guide_latent.dtype,
    )
    dilated_mask[..., ::scale, ::scale] = 1.0
    return dilated, dilated_mask


# LTXVAddGuide.get_reference_downscale_factor, a class method of the node, as a module function
def get_reference_downscale_factor(iclora_parameters):
    if not iclora_parameters:
        return 1
    try:
        factor = max(1, round(float(iclora_parameters.get("reference_downscale_factor", 1))))
    except (TypeError, ValueError):
        factor = 1
    return factor


# LTXVAddGuide.get_latent_index, a class method of the node, as a module function
def get_latent_index(cond, latent_length, guide_length, frame_idx, scale_factors, latent_shape=None):
    time_scale_factor, _, _ = scale_factors
    _, num_keyframes = get_keyframe_idxs(cond, latent_shape)
    latent_count = latent_length - num_keyframes
    frame_idx = frame_idx if frame_idx >= 0 else max((latent_count - 1) * time_scale_factor + 1 + frame_idx, 0)
    if guide_length > 1 and frame_idx != 0:
        frame_idx = (frame_idx - 1) // time_scale_factor * time_scale_factor + 1 # frame index - 1 must be divisible by 8 or frame_idx == 0

    latent_idx = (frame_idx + time_scale_factor - 1) // time_scale_factor

    return frame_idx, latent_idx


# LTXVAddGuide.add_keyframe_index as a module function, with cls.PATCHIFIER as the module constant PATCHIFIER
def add_keyframe_index(cond, frame_idx, guiding_latent, scale_factors, latent_downscale_factor=1, causal_fix=None):
    keyframe_idxs, _ = get_keyframe_idxs(cond)
    _, latent_coords = PATCHIFIER.patchify(guiding_latent)
    if causal_fix is None:
        causal_fix = frame_idx == 0 or guiding_latent.shape[2] == 1
    pixel_coords = latent_to_pixel_coords(latent_coords, scale_factors, causal_fix=causal_fix)
    pixel_coords[:, 0] += frame_idx

    # The following adjusts keyframe end positions for small grid IC-LoRA.
    # After dilation, the small grid has the same size and position as the large grid,
    # but each token encodes a larger image patch. We adjust the end position (not start)
    # so that RoPE represents the correct middle point of each token.
    # keyframe_idxs dims: (batch, spatial_dim [t,h,w], token_id, [start, end])
    # We only adjust h,w (not t) in dim 1, and only end (not start) in dim 3.
    spatial_end_offset = (latent_downscale_factor - 1) * torch.tensor(
        scale_factors[1:],
        device=pixel_coords.device,
    ).view(1, -1, 1, 1)
    pixel_coords[:, 1:, :, 1:] += spatial_end_offset.to(pixel_coords.dtype)

    if keyframe_idxs is None:
        keyframe_idxs = pixel_coords
    else:
        keyframe_idxs = torch.cat([keyframe_idxs, pixel_coords], dim=2)
    return node_helpers.conditioning_set_values(cond, {"keyframe_idxs": keyframe_idxs})


# LTXVAddGuide.append_keyframe as a module function, with cls.add_keyframe_index as the module function
def append_keyframe(positive, negative, frame_idx, latent_image, noise_mask, guiding_latent, strength, scale_factors, guide_mask=None, in_channels=128, latent_downscale_factor=1, causal_fix=None):
    if latent_image.shape[1] != in_channels or guiding_latent.shape[1] != in_channels:
        raise ValueError("Adding guide to a combined AV latent is not supported.")

    positive = add_keyframe_index(positive, frame_idx, guiding_latent, scale_factors, latent_downscale_factor, causal_fix=causal_fix)
    negative = add_keyframe_index(negative, frame_idx, guiding_latent, scale_factors, latent_downscale_factor, causal_fix=causal_fix)

    if guide_mask is not None:
        target_h = max(noise_mask.shape[3], guide_mask.shape[3])
        target_w = max(noise_mask.shape[4], guide_mask.shape[4])

        if noise_mask.shape[3] == 1 or noise_mask.shape[4] == 1:
            noise_mask = noise_mask.expand(-1, -1, -1, target_h, target_w)

        if guide_mask.shape[3] == 1 or guide_mask.shape[4] == 1:
            guide_mask = guide_mask.expand(-1, -1, -1, target_h, target_w)
        mask = guide_mask - strength
    else:
        mask = torch.full(
            (noise_mask.shape[0], 1, guiding_latent.shape[2], noise_mask.shape[3], noise_mask.shape[4]),
            max(0.0, 1.0 - strength), # clamp here to amplify only via the attention mask
            dtype=noise_mask.dtype,
            device=noise_mask.device,
        )
    # This solves audio video combined latent case where latent_image has audio latent concatenated
    # in channel dimension with video latent. The solution is to pad guiding latent accordingly.
    if latent_image.shape[1] > guiding_latent.shape[1]:
        pad_len = latent_image.shape[1] - guiding_latent.shape[1]
        guiding_latent = torch.nn.functional.pad(guiding_latent, pad=(0, 0, 0, 0, 0, 0, 0, pad_len), value=0)
    latent_image = torch.cat([latent_image, guiding_latent], dim=2)
    noise_mask = torch.cat([noise_mask, mask], dim=2)
    return positive, negative, latent_image, noise_mask


# LTXVAddGuide.attach_guide_latent as a module function, with its cls methods as the module functions
def attach_guide_latent(positive, negative, latent_image, noise_mask, guide_latent, frame_idx, strength,
                        scale_factors, latent_downscale_factor=1, causal_fix=None, attention_mask=None):
    """Dilate a guide latent onto the canvas, pin it, and record its attention entry.

        Keeps the three values that have to agree in one place: the pre-dilation
        shape recorded on the attention entry, the post-dilation token count, and
        the downscale factor handed to append_keyframe. context_windows re-derives
        the factor from the first two, so they must not drift apart.
        """
    guide_latent_shape = list(guide_latent.shape[2:])  # pre-dilation [F, H, W] for spatial-mask downsampling
    guide_mask = None
    if latent_downscale_factor > 1:
        guide_latent, guide_mask = dilate_latent(guide_latent, latent_downscale_factor)

    positive, negative, latent_image, noise_mask = append_keyframe(
        positive,
        negative,
        frame_idx,
        latent_image,
        noise_mask,
        guide_latent,
        strength,
        scale_factors,
        guide_mask=guide_mask,
        latent_downscale_factor=latent_downscale_factor,
        causal_fix=causal_fix,
    )

    # Track this guide for per-reference attention control.
    pre_filter_count = guide_latent.shape[2] * guide_latent.shape[3] * guide_latent.shape[4]
    positive, negative = _append_guide_attention_entry(
        positive, negative, pre_filter_count, guide_latent_shape, strength=strength,
        attention_mask=attention_mask,
    )
    return positive, negative, latent_image, noise_mask


# LTXVAddGuide.execute, with its cls methods as the module functions
def ltxv_add_guide(positive, negative, vae, latent, image, frame_idx, strength, attention_mask=None, iclora_parameters=None):
    scale_factors = video_vae_downscale_factors(vae)
    latent_image = latent["samples"]
    noise_mask = get_noise_mask(latent)

    _, _, latent_length, latent_height, latent_width = latent_image.shape

    latent_downscale_factor = get_reference_downscale_factor(iclora_parameters)
    if latent_downscale_factor > 1:
        if latent_width % latent_downscale_factor != 0 or latent_height % latent_downscale_factor != 0:
            raise ValueError(
                f"Latent spatial size {latent_width}x{latent_height} must be divisible by "
                f"reference_downscale_factor {latent_downscale_factor} from the IC-LoRA parameters."
            )

    # For mid-video multi-frame guides, prepend+strip a throwaway first frame so the VAE's "first latent = 1 pixel frame" asymmetry lands on the discarded slot
    time_scale_factor = scale_factors[0]
    num_frames_to_keep = ((image.shape[0] - 1) // time_scale_factor) * time_scale_factor + 1
    resolved_frame_idx = frame_idx
    if frame_idx < 0:
        _, num_keyframes = get_keyframe_idxs(positive, latent_image.shape)
        resolved_frame_idx = max((latent_length - num_keyframes - 1) * time_scale_factor + 1 + frame_idx, 0)
    causal_fix = resolved_frame_idx == 0 or num_frames_to_keep == 1

    if not causal_fix:
        image = torch.cat([image[:1], image], dim=0)

    image, t = encode(vae, latent_width, latent_height, image, scale_factors, latent_downscale_factor)

    if not causal_fix:
        t = t[:, :, 1:, :, :]
        image = image[1:]

    frame_idx, latent_idx = get_latent_index(positive, latent_length, len(image), frame_idx, scale_factors, latent_shape=latent_image.shape)
    assert latent_idx + t.shape[2] <= latent_length, "Conditioning frames exceed the length of the latent sequence."

    positive, negative, latent_image, noise_mask = attach_guide_latent(
        positive,
        negative,
        latent_image,
        noise_mask,
        t,
        frame_idx,
        strength,
        scale_factors,
        latent_downscale_factor=latent_downscale_factor,
        causal_fix=causal_fix,
        attention_mask=attention_mask,
    )

    return positive, negative, {"samples": latent_image, "noise_mask": noise_mask}


# LTXVCropGuides.execute
def ltxv_crop_guides(positive, negative, latent):
    latent_image = latent["samples"].clone()
    noise_mask = get_noise_mask(latent)

    _, num_keyframes = get_keyframe_idxs(positive, latent_image.shape)
    if num_keyframes == 0:
        return positive, negative, {"samples": latent_image, "noise_mask": noise_mask}

    latent_image = latent_image[:, :, :-num_keyframes]
    noise_mask = noise_mask[:, :, :-num_keyframes]

    positive = node_helpers.conditioning_set_values(positive, {
        "keyframe_idxs": None,
        "guide_attention_entries": None,
    })
    negative = node_helpers.conditioning_set_values(negative, {
        "keyframe_idxs": None,
        "guide_attention_entries": None,
    })

    return positive, negative, {"samples": latent_image, "noise_mask": noise_mask}


# LTXVConditioning.execute
def ltxv_conditioning(positive, negative, frame_rate):
    positive = node_helpers.conditioning_set_values(positive, {"frame_rate": frame_rate})
    negative = node_helpers.conditioning_set_values(negative, {"frame_rate": frame_rate})
    return positive, negative


# LTXVScheduler.execute
def ltxv_scheduler(steps, max_shift, base_shift, stretch, terminal, latent=None):
    if latent is None:
        tokens = 4096
    else:
        tokens = math.prod(latent["samples"].shape[2:])

    sigmas = torch.linspace(1.0, 0.0, steps + 1)

    x1 = 1024
    x2 = 4096
    mm = (max_shift - base_shift) / (x2 - x1)
    b = base_shift - mm * x1
    sigma_shift = (tokens) * mm + b

    power = 1
    sigmas = torch.where(
        sigmas != 0,
        math.exp(sigma_shift) / (math.exp(sigma_shift) + (1 / sigmas - 1) ** power),
        0,
    )

    # Stretch sigmas so that its final value matches the given terminal value.
    if stretch:
        non_zero_mask = sigmas != 0
        non_zero_sigmas = sigmas[non_zero_mask]
        one_minus_z = 1.0 - non_zero_sigmas
        scale_factor = one_minus_z[-1] / (1.0 - terminal)
        stretched = 1.0 - (one_minus_z / scale_factor)
        sigmas[non_zero_mask] = stretched

    return sigmas


def encode_single_frame(output_file, image_array: np.ndarray, crf):
    container = av.open(output_file, "w", format="mp4")
    try:
        stream = container.add_stream(
            "libx264", rate=1, options={"crf": str(crf), "preset": "veryfast"}
        )
        stream.height = image_array.shape[0]
        stream.width = image_array.shape[1]
        av_frame = av.VideoFrame.from_ndarray(image_array, format="rgb24").reformat(
            format="yuv420p"
        )
        container.mux(stream.encode(av_frame))
        container.mux(stream.encode())
    finally:
        container.close()


def decode_single_frame(video_file):
    container = av.open(video_file)
    try:
        stream = next(s for s in container.streams if s.type == "video")
        frame = next(container.decode(stream))
    finally:
        container.close()
    return frame.to_ndarray(format="rgb24")


def preprocess(image: torch.Tensor, crf=29):
    if crf == 0:
        return image

    image_array = (image[:(image.shape[0] // 2) * 2, :(image.shape[1] // 2) * 2] * 255.0).byte().cpu().numpy()
    with BytesIO() as output_file:
        encode_single_frame(output_file, image_array, crf)
        video_bytes = output_file.getvalue()
    with BytesIO(video_bytes) as video_file:
        image_array = decode_single_frame(video_file)
    tensor = torch.tensor(image_array, dtype=image.dtype, device=image.device) / 255.0
    return tensor


# LTXVPreprocess.execute
def ltxv_preprocess(image, img_compression):
    output_images = []
    for i in range(image.shape[0]):
        output_images.append(preprocess(image[i], img_compression))
    return torch.stack(output_images)


# LTXVConcatAVLatent.fit_audio, a static method of the node, as a module function
def fit_audio(reference, audio, noise_mask):
    """Trim or zero-pad the audio stream to the length of the one it replaces.

        The padded tail is left unmasked so the model generates it, which is what a
        clip shorter than the video should do.
        """
    dims = [i for i in range(reference.ndim) if reference.shape[i] != audio.shape[i]]
    if len(dims) == 0:
        return audio, noise_mask
    if len(dims) > 1 or dims[0] < 2:
        raise ValueError("audio latent {} cannot be fitted to {}".format(tuple(audio.shape), tuple(reference.shape)))

    dim, length = dims[0], reference.shape[dims[0]]
    if noise_mask is not None:  # masks carry their own shape until sampling resizes them
        noise_mask = comfy.utils.reshape_mask(noise_mask, audio.shape)

    if audio.shape[dim] > length:
        audio = audio.narrow(dim, 0, length)
        if noise_mask is not None:
            noise_mask = noise_mask.narrow(dim, 0, length)
    else:
        pad = torch.zeros_like(audio.narrow(dim, 0, 1)).repeat(
            [length - audio.shape[dim] if i == dim else 1 for i in range(audio.ndim)])
        audio = torch.cat([audio, pad], dim=dim)
        if noise_mask is not None:
            noise_mask = torch.cat([noise_mask, torch.ones_like(pad)], dim=dim)
    return audio, noise_mask


# LTXVConcatAVLatent.execute, with cls.fit_audio as the module function fit_audio
def ltxv_concat_av_latent(video_latent, audio_latent):
    output = {}
    output.update(video_latent)
    output.update(audio_latent)
    video_samples = video_latent["samples"]
    audio_samples = audio_latent["samples"]
    video_noise_mask = video_latent.get("noise_mask", None)
    audio_noise_mask = audio_latent.get("noise_mask", None)

    if video_samples.is_nested:  # already an AV latent: keep its video and swap the audio stream
        streams = video_samples.unbind()
        video_samples = streams[0]
        if video_noise_mask is not None:
            video_noise_mask = video_noise_mask.unbind()[0]
        audio_samples, audio_noise_mask = fit_audio(streams[1], audio_samples, audio_noise_mask)

    if video_noise_mask is not None or audio_noise_mask is not None:
        if video_noise_mask is None:
            video_noise_mask = torch.ones_like(video_samples)
        if audio_noise_mask is None:
            audio_noise_mask = torch.ones_like(audio_samples)
        output["noise_mask"] = comfy.nested_tensor.NestedTensor((video_noise_mask, audio_noise_mask))

    output["samples"] = comfy.nested_tensor.NestedTensor((video_samples, audio_samples))

    return output


# LTXVSeparateAVLatent.execute
def ltxv_separate_av_latent(av_latent):
    latents = av_latent["samples"].unbind()
    video_latent = av_latent.copy()
    video_latent["samples"] = latents[0]
    audio_latent = av_latent.copy()
    audio_latent["samples"] = latents[1]
    if "noise_mask" in av_latent:
        masks = av_latent["noise_mask"]
        if masks is not None:
            masks = masks.unbind()
            video_latent["noise_mask"] = masks[0]
            audio_latent["noise_mask"] = masks[1]
    return video_latent, audio_latent
