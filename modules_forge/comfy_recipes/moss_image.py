# Recipes from ComfyUI comfy_extras/nodes_moss_image.py at 026ed501 (EDIT_FORMATS and TextEncodeMOSSImageEdit, lines
# 94-149). EDIT_FORMATS is copied as it is. Each recipe is the node method named above it without the node layer: it
# encodes the prompt and returns the conditioning.
# tools/comfy_contract.json keeps the hash of every upstream body.
import math

import torch

import comfy.text_encoders.qwen_vl
import comfy.utils
import node_helpers


# edit LoRA layouts: the reference method and whether the text encoder also sees the references
EDIT_FORMATS = {
    "ai-toolkit": ("index_timestep_zero_isolated", True),
    "ai-toolkit (kv_cache off)": ("index_timestep_zero", True),
    "Moss-Image-Edit": ("index_timestep_zero_text_start", False),
}


# TextEncodeMOSSImageEdit.execute
def text_encode_moss_image_edit(clip, prompt, edit_format, images, vae=None, image_strength=1.0):
    method, vision = EDIT_FORMATS[edit_format]
    images = [images[name] for name in sorted(images) if images[name] is not None]
    vl = []
    if (vision or vae is None) and image_strength > 0:
        # the text encoder sees each reference downscaled to at most 384x384 pixels, after a "Picture N:" marker
        for image in images:
            scale = min(1.0, math.sqrt(384 * 384 / (image.shape[1] * image.shape[2])))
            vl.append(comfy.utils.common_upscale(image.movedim(-1, 1), round(image.shape[2] * scale), round(image.shape[1] * scale), "area", "disabled").movedim(1, -1))
        prompt = "".join("Picture {}: <|vision_start|><|image_pad|><|vision_end|>".format(i + 1) for i in range(len(vl))) + prompt
    tokens = clip.tokenize(prompt, images=vl)
    conditioning = clip.encode_from_tokens_scheduled(tokens)
    if len(vl) > 0 and image_strength != 1.0:
        # log(strength) on each image's vision tokens scales their share of attention, Qwen3.5 merges 2x2 patches of 16 px into one token
        weight = math.log(image_strength)
        bias = []
        for t in next(iter(tokens.values()))[0]:
            if isinstance(t[0], dict):
                _, grid = comfy.text_encoders.qwen_vl.process_qwen2vl_images(t[0]["data"], patch_size=16)
                bias += [weight] * (int(grid[0, 1] * grid[0, 2]) // 4)
            else:
                bias.append(0.0)
        conditioning = node_helpers.conditioning_set_values(conditioning, {"context_attention_bias": torch.tensor([bias])})
    if vae is None:
        return conditioning
    refs = [vae.encode(image[:, :, :, :3]) for image in images]
    return node_helpers.conditioning_set_values(conditioning, {"reference_latents": refs, "reference_latents_method": method})
