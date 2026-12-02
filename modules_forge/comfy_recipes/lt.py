# Recipes from ComfyUI comfy_extras/nodes_lt.py at 026ed501 (EmptyLTXVLatentVideo, lines 63-86, LTXVConditioning,
# lines 699-720, LTXVScheduler, lines 768-831, LTXVConcatAVLatent with its static method fit_audio, lines 903-975, and
# LTXVSeparateAVLatent, lines 978-1008). Each recipe is the node method named above it without the node layer: the latent
# ones take and return the latent dicts of the node, the conditioning one takes and returns the positive and the
# negative, the scheduler returns the sigmas. fit_audio is a module function here, declared as the local_delta of it and
# of the concat. tools/comfy_contract.json keeps the hash of every upstream body.
import math

import torch

import comfy.model_management
import comfy.nested_tensor
import comfy.utils
import node_helpers


# EmptyLTXVLatentVideo.execute
def empty_ltxv_latent_video(width, height, length, batch_size=1):
    latent = torch.zeros([batch_size, 128, ((length - 1) // 8) + 1, height // 32, width // 32], device=comfy.model_management.intermediate_device())
    return {"samples": latent, "downscale_ratio_spacial": 32}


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
