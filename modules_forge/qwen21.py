"""Reference conditioning for the native Qwen-Image 2.1 prompt scheduler."""

import math

import comfy.utils
import node_helpers


def reference_side_limit(value):
    # Numeric settings can round-trip through the API as floats.
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if type(value) is not int or not 0 <= value <= 4096 or value % 32:
        raise ValueError("reference_max_side must be 0 or a multiple of 32 up to 4096")
    return value


def reference_encoder(vae, images, resolution=1024, *, max_side=0, init_latent=None):
    """Share the reference VAE encodes across both prompts and all schedule segments."""
    from modules_forge import prompt_route

    if len(images) > 16:
        raise ValueError("Qwen-Image 2.1 accepts at most 16 reference images")
    if type(resolution) is not int or not 0 <= resolution <= 4096 or resolution % 32:
        raise ValueError("qwen21_edit resolution must be 0 or a multiple of 32 up to 4096")

    max_side = reference_side_limit(max_side)

    # TextEncodeQwenImage21 aligns the vision grid and VAE grid. Keep input
    # order and the output size chosen by the WebUI, including in img2img.
    vision, latents = [], []
    for index, image in enumerate(images):
        pixels = image[:1]
        h, w = pixels.shape[1:3]
        scale = resolution / math.sqrt(w * h) if resolution else 1
        if max_side:
            scale = min(scale, max_side / max(w, h))
        width, height = (max(32, round(side * scale / 32) * 32) for side in (w, h))
        if (width, height) != (w, h):
            pixels = comfy.utils.common_upscale(pixels.movedim(-1, 1), width, height, "lanczos", "disabled").movedim(1, -1)
        rgb = pixels[..., :3]
        if pixels.shape[-1] == 4:
            rgb = 1.0 + pixels[..., 3:] * (rgb - 1.0)
        vision.append(rgb)
        if index == 0 and init_latent is not None and (width, height) == (w, h):
            latents.append(init_latent)
        else:
            latents.append(vae.encode(pixels))

    def encode(clip, route, text):
        tokens = clip.tokenize(prompt_route.text(route, text), images=vision, keep_vision=False, prevent_empty_text=True)
        conditioned = clip.encode_from_tokens_scheduled(tokens)
        if not conditioned or any(len(extra.get("image_slots") or ()) != len(latents) for _, extra in conditioned):
            raise ValueError("Qwen-Image 2.1 needs one image slot per reference. Check the Qwen3-VL text encoder.")
        return node_helpers.conditioning_set_values(conditioned, {"reference_latents": latents}, append=True)

    return encode
