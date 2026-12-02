# Recipes from ComfyUI comfy_extras/nodes_lt.py at 026ed501 (EmptyLTXVLatentVideo, lines 63-86, LTXVImgToVideoInplace,
# lines 133-177, video_vae_downscale_factors and get_noise_mask, lines 217-237, LTXVConditioning, lines 699-720,
# LTXVScheduler, lines 768-831, encode_single_frame, decode_single_frame and preprocess, lines 833-871, LTXVPreprocess,
# lines 874-899, LTXVConcatAVLatent with its static method fit_audio, lines 903-975, and LTXVSeparateAVLatent, lines
# 978-1008). The helpers are copied as they are. Each recipe is the node method named above it without the node layer:
# the latent ones take and return the latent dicts of the node, the conditioning one takes and returns the positive and
# the negative, the scheduler returns the sigmas, the preprocess takes and returns the images. fit_audio is a module
# function here, declared as the local_delta of it and of the concat. tools/comfy_contract.json keeps the hash of every
# upstream body.
import math
from io import BytesIO

import av
import numpy as np
import torch

import comfy.model_management
import comfy.nested_tensor
import comfy.utils
import node_helpers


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
