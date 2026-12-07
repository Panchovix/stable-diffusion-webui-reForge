# Recipes from ComfyUI comfy_extras/nodes_model_downscale.py at 026ed501. Each recipe is the node method named above it
# without the node layer: it takes the unet and returns the patched clone. tools/comfy_contract.json keeps the hash of
# every upstream body.
import comfy.utils


# PatchModelAddDownscale.execute
def patch_model_add_downscale(unet, block_number, downscale_factor, start_percent, end_percent, downscale_after_skip, downscale_method, upscale_method):
    model_sampling = unet.get_model_object("model_sampling")
    sigma_start = model_sampling.percent_to_sigma(start_percent)
    sigma_end = model_sampling.percent_to_sigma(end_percent)

    def input_block_patch(h, transformer_options):
        if transformer_options["block"][1] == block_number:
            sigma = transformer_options["sigmas"][0].item()
            if sigma <= sigma_start and sigma >= sigma_end:
                h = comfy.utils.common_upscale(h, round(h.shape[-1] * (1.0 / downscale_factor)), round(h.shape[-2] * (1.0 / downscale_factor)), downscale_method, "disabled")
        return h

    def output_block_patch(h, hsp, transformer_options):
        if h.shape[2] != hsp.shape[2]:
            h = comfy.utils.common_upscale(h, hsp.shape[-1], hsp.shape[-2], upscale_method, "disabled")
        return h, hsp

    m = unet.clone()
    if downscale_after_skip:
        m.set_model_input_block_patch_after_skip(input_block_patch)
    else:
        m.set_model_input_block_patch(input_block_patch)
    m.set_model_output_block_patch(output_block_patch)
    return m
