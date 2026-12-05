# Recipes from ComfyUI comfy_extras/nodes_wan.py at 026ed501 (WanFunControlToVideo, lines 71-122,
# Wan22FunControlToVideo, lines 124-187, and TrimVideoLatent, lines 380-402). Each recipe is the node method named
# above it without the node layer: the conditioning ones take the positive and the negative and return both with the
# latent, the trim one takes the latent and returns it trimmed. tools/comfy_contract.json keeps the hash of every
# upstream body.
import torch

import comfy.latent_formats
import comfy.model_management
import comfy.utils
import node_helpers


# WanFunControlToVideo.execute
def wan_fun_control_to_video(positive, negative, vae, width, height, length, batch_size, start_image=None, clip_vision_output=None, control_video=None):
    latent = torch.zeros([batch_size, 16, ((length - 1) // 4) + 1, height // 8, width // 8], device=comfy.model_management.intermediate_device())
    concat_latent = torch.zeros([batch_size, 16, ((length - 1) // 4) + 1, height // 8, width // 8], device=comfy.model_management.intermediate_device())
    concat_latent = comfy.latent_formats.Wan21().process_out(concat_latent)
    concat_latent = concat_latent.repeat(1, 2, 1, 1, 1)

    if start_image is not None:
        start_image = comfy.utils.common_upscale(start_image[:length].movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
        concat_latent_image = vae.encode(start_image[:, :, :, :3])
        concat_latent[:,16:,:concat_latent_image.shape[2]] = concat_latent_image[:,:,:concat_latent.shape[2]]

    if control_video is not None:
        control_video = comfy.utils.common_upscale(control_video[:length].movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
        concat_latent_image = vae.encode(control_video[:, :, :, :3])
        concat_latent[:,:16,:concat_latent_image.shape[2]] = concat_latent_image[:,:,:concat_latent.shape[2]]

    positive = node_helpers.conditioning_set_values(positive, {"concat_latent_image": concat_latent})
    negative = node_helpers.conditioning_set_values(negative, {"concat_latent_image": concat_latent})

    if clip_vision_output is not None:
        positive = node_helpers.conditioning_set_values(positive, {"clip_vision_output": clip_vision_output})
        negative = node_helpers.conditioning_set_values(negative, {"clip_vision_output": clip_vision_output})

    out_latent = {}
    out_latent["samples"] = latent
    return positive, negative, out_latent


# Wan22FunControlToVideo.execute
def wan22_fun_control_to_video(positive, negative, vae, width, height, length, batch_size, ref_image=None, start_image=None, control_video=None):
    spacial_scale = vae.spacial_compression_encode()
    latent_channels = vae.latent_channels
    latent = torch.zeros([batch_size, latent_channels, ((length - 1) // 4) + 1, height // spacial_scale, width // spacial_scale], device=comfy.model_management.intermediate_device())
    concat_latent = torch.zeros([batch_size, latent_channels, ((length - 1) // 4) + 1, height // spacial_scale, width // spacial_scale], device=comfy.model_management.intermediate_device())
    if latent_channels == 48:
        concat_latent = comfy.latent_formats.Wan22().process_out(concat_latent)
    else:
        concat_latent = comfy.latent_formats.Wan21().process_out(concat_latent)
    concat_latent = concat_latent.repeat(1, 2, 1, 1, 1)
    mask = torch.ones((1, 1, latent.shape[2] * 4, latent.shape[-2], latent.shape[-1]))

    if start_image is not None:
        start_image = comfy.utils.common_upscale(start_image[:length].movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
        concat_latent_image = vae.encode(start_image[:, :, :, :3])
        concat_latent[:,latent_channels:,:concat_latent_image.shape[2]] = concat_latent_image[:,:,:concat_latent.shape[2]]
        mask[:, :, :start_image.shape[0] + 3] = 0.0

    ref_latent = None
    if ref_image is not None:
        ref_image = comfy.utils.common_upscale(ref_image[:1].movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
        ref_latent = vae.encode(ref_image[:, :, :, :3])

    if control_video is not None:
        control_video = comfy.utils.common_upscale(control_video[:length].movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
        concat_latent_image = vae.encode(control_video[:, :, :, :3])
        concat_latent[:,:latent_channels,:concat_latent_image.shape[2]] = concat_latent_image[:,:,:concat_latent.shape[2]]

    mask = mask.view(1, mask.shape[2] // 4, 4, mask.shape[3], mask.shape[4]).transpose(1, 2)
    positive = node_helpers.conditioning_set_values(positive, {"concat_latent_image": concat_latent, "concat_mask": mask, "concat_mask_index": latent_channels})
    negative = node_helpers.conditioning_set_values(negative, {"concat_latent_image": concat_latent, "concat_mask": mask, "concat_mask_index": latent_channels})

    if ref_latent is not None:
        positive = node_helpers.conditioning_set_values(positive, {"reference_latents": [ref_latent]}, append=True)
        negative = node_helpers.conditioning_set_values(negative, {"reference_latents": [ref_latent]}, append=True)

    out_latent = {}
    out_latent["samples"] = latent
    return positive, negative, out_latent


# TrimVideoLatent.execute
def trim_video_latent(samples, trim_amount):
    samples_out = samples.copy()

    s1 = samples["samples"]
    samples_out["samples"] = s1[:, :, trim_amount:]
    return samples_out
