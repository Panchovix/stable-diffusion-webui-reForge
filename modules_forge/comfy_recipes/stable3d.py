# Recipes from ComfyUI comfy_extras/nodes_stable3d.py at 026ed501. camera_embeddings is copied as it is. Each recipe is
# the node method named above it without the node layer: it takes the node inputs and returns the node outputs, a single
# output without its tuple. tools/comfy_contract.json keeps the hash of every upstream body.
import torch
import comfy.utils

def camera_embeddings(elevation, azimuth):
    elevation = torch.as_tensor([elevation])
    azimuth = torch.as_tensor([azimuth])
    embeddings = torch.stack(
        [
                torch.deg2rad(
                    (90 - elevation) - (90)
                ),  # Zero123 polar is 90-elevation
                torch.sin(torch.deg2rad(azimuth)),
                torch.cos(torch.deg2rad(azimuth)),
                torch.deg2rad(
                    90 - torch.full_like(elevation, 0)
                ),
        ], dim=-1).unsqueeze(1)

    return embeddings


# StableZero123_Conditioning.execute
def stable_zero123_conditioning(clip_vision, init_image, vae, width, height, batch_size, elevation, azimuth):
    output = clip_vision.encode_image(init_image)
    pooled = output.image_embeds.unsqueeze(0)
    pixels = comfy.utils.common_upscale(init_image.movedim(-1,1), width, height, "bilinear", "center").movedim(1,-1)
    encode_pixels = pixels[:,:,:,:3]
    t = vae.encode(encode_pixels)
    cam_embeds = camera_embeddings(elevation, azimuth)
    cond = torch.cat([pooled, cam_embeds.to(pooled.device).repeat((pooled.shape[0], 1, 1))], dim=-1)

    positive = [[cond, {"concat_latent_image": t}]]
    negative = [[torch.zeros_like(pooled), {"concat_latent_image": torch.zeros_like(t)}]]
    latent = torch.zeros([batch_size, 4, height // 8, width // 8])
    return (positive, negative, {"samples":latent})


# StableZero123_Conditioning_Batched.execute
def stable_zero123_conditioning_batched(clip_vision, init_image, vae, width, height, batch_size, elevation, azimuth, elevation_batch_increment, azimuth_batch_increment):
    output = clip_vision.encode_image(init_image)
    pooled = output.image_embeds.unsqueeze(0)
    pixels = comfy.utils.common_upscale(init_image.movedim(-1,1), width, height, "bilinear", "center").movedim(1,-1)
    encode_pixels = pixels[:,:,:,:3]
    t = vae.encode(encode_pixels)

    cam_embeds = []
    for i in range(batch_size):
        cam_embeds.append(camera_embeddings(elevation, azimuth))
        elevation += elevation_batch_increment
        azimuth += azimuth_batch_increment

    cam_embeds = torch.cat(cam_embeds, dim=0)
    cond = torch.cat([comfy.utils.repeat_to_batch_size(pooled, batch_size), cam_embeds], dim=-1)

    positive = [[cond, {"concat_latent_image": t}]]
    negative = [[torch.zeros_like(pooled), {"concat_latent_image": torch.zeros_like(t)}]]
    latent = torch.zeros([batch_size, 4, height // 8, width // 8])
    return (positive, negative, {"samples":latent, "batch_index": [0] * batch_size})
