# Recipes from ComfyUI comfy_extras/nodes_video_model.py at 026ed501. Each recipe is the node method named above it
# without the node layer: a model patch takes the unet and returns the patched clone, and the others return the node
# outputs. tools/comfy_contract.json keeps the hash of every upstream body.
import torch
import comfy.utils


# SVD_img2vid_Conditioning.encode
def svd_img2vid_conditioning(clip_vision, init_image, vae, width, height, video_frames, motion_bucket_id, fps, augmentation_level):
    output = clip_vision.encode_image(init_image)
    pooled = output.image_embeds.unsqueeze(0)
    pixels = comfy.utils.common_upscale(init_image.movedim(-1,1), width, height, "bilinear", "center").movedim(1,-1)
    encode_pixels = pixels[:,:,:,:3]
    if augmentation_level > 0:
        encode_pixels += torch.randn_like(pixels) * augmentation_level
    t = vae.encode(encode_pixels)
    positive = [[pooled, {"motion_bucket_id": motion_bucket_id, "fps": fps, "augmentation_level": augmentation_level, "concat_latent_image": t}]]
    negative = [[torch.zeros_like(pooled), {"motion_bucket_id": motion_bucket_id, "fps": fps, "augmentation_level": augmentation_level, "concat_latent_image": torch.zeros_like(t)}]]
    latent = torch.zeros([video_frames, 4, height // 8, width // 8])
    return (positive, negative, {"samples":latent})


# VideoLinearCFGGuidance.patch
def video_linear_cfg_guidance(unet, min_cfg):
    def linear_cfg(args):
        cond = args["cond"]
        uncond = args["uncond"]
        cond_scale = args["cond_scale"]

        scale = torch.linspace(min_cfg, cond_scale, cond.shape[0], device=cond.device).reshape((cond.shape[0], 1, 1, 1))
        return uncond + scale * (cond - uncond)

    m = unet.clone()
    m.set_model_sampler_cfg_function(linear_cfg)
    return m
