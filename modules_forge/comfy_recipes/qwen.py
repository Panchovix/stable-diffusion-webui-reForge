# Recipes from ComfyUI comfy_extras/nodes_qwen.py at 026ed501 (TextEncodeQwenImageEdit, lines 29-51;
# TextEncodeQwenImageEditPlus, lines 54-108). Each recipe is the node method named above it without the node layer: it
# encodes the prompt with one or up to three images and returns the conditioning. tools/comfy_contract.json keeps the
# hash of every upstream body.
import math

import comfy.utils
import node_helpers


# TextEncodeQwenImageEditPlus.execute
def text_encode_qwen_image_edit_plus(clip, prompt, vae=None, image1=None, image2=None, image3=None):
    ref_latents = []
    images = [image1, image2, image3]
    images_vl = []
    llama_template = "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
    image_prompt = ""

    for i, image in enumerate(images):
        if image is not None:
            samples = image.movedim(-1, 1)
            total = int(384 * 384)

            scale_by = math.sqrt(total / (samples.shape[3] * samples.shape[2]))
            width = round(samples.shape[3] * scale_by)
            height = round(samples.shape[2] * scale_by)

            s = comfy.utils.common_upscale(samples, width, height, "area", "disabled")
            images_vl.append(s.movedim(1, -1))
            if vae is not None:
                total = int(1024 * 1024)
                scale_by = math.sqrt(total / (samples.shape[3] * samples.shape[2]))
                width = round(samples.shape[3] * scale_by / 8.0) * 8
                height = round(samples.shape[2] * scale_by / 8.0) * 8

                s = comfy.utils.common_upscale(samples, width, height, "area", "disabled")
                ref_latents.append(vae.encode(s.movedim(1, -1)[:, :, :, :3]))

            image_prompt += "Picture {}: <|vision_start|><|image_pad|><|vision_end|>".format(i + 1)

    tokens = clip.tokenize(image_prompt + prompt, images=images_vl, llama_template=llama_template)
    conditioning = clip.encode_from_tokens_scheduled(tokens)
    if len(ref_latents) > 0:
        conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_latents": ref_latents}, append=True)
    return conditioning


# TextEncodeQwenImageEdit.execute
def text_encode_qwen_image_edit(clip, prompt, vae=None, image=None):
    ref_latent = None
    if image is None:
        images = []
    else:
        samples = image.movedim(-1, 1)
        total = int(1024 * 1024)

        scale_by = math.sqrt(total / (samples.shape[3] * samples.shape[2]))
        width = round(samples.shape[3] * scale_by)
        height = round(samples.shape[2] * scale_by)

        s = comfy.utils.common_upscale(samples, width, height, "area", "disabled")
        image = s.movedim(1, -1)
        images = [image[:, :, :, :3]]
        if vae is not None:
            ref_latent = vae.encode(image[:, :, :, :3])

    tokens = clip.tokenize(prompt, images=images)
    conditioning = clip.encode_from_tokens_scheduled(tokens)
    if ref_latent is not None:
        conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_latents": [ref_latent]}, append=True)
    return conditioning
