# Recipes from ComfyUI comfy_extras/nodes_slg.py at 026ed501 (SkipLayerGuidanceDiTSimple, lines 91-163). Each recipe is
# the node method named above it without the node layer: it takes the unet and returns the patched clone.
# tools/comfy_contract.json keeps the hash of every upstream body.
import comfy.model_patcher
import comfy.samplers
import re


# SkipLayerGuidanceDiTSimple.execute
def skip_layer_guidance_dit_simple(unet, start_percent, end_percent, double_layers="", single_layers=""):
    def skip(args, extra_args):
        return args

    model_sampling = unet.get_model_object("model_sampling")
    sigma_start = model_sampling.percent_to_sigma(start_percent)
    sigma_end = model_sampling.percent_to_sigma(end_percent)

    double_layers = re.findall(r'\d+', double_layers)
    double_layers = [int(i) for i in double_layers]

    single_layers = re.findall(r'\d+', single_layers)
    single_layers = [int(i) for i in single_layers]

    if len(double_layers) == 0 and len(single_layers) == 0:
        return unet

    def calc_cond_batch_function(args):
        x = args["input"]
        model = args["model"]
        conds = args["conds"]
        sigma = args["sigma"]

        model_options = args["model_options"]
        slg_model_options = model_options.copy()

        for layer in double_layers:
            slg_model_options = comfy.model_patcher.set_model_options_patch_replace(slg_model_options, skip, "dit", "double_block", layer)

        for layer in single_layers:
            slg_model_options = comfy.model_patcher.set_model_options_patch_replace(slg_model_options, skip, "dit", "single_block", layer)

        cond, uncond = conds
        sigma_ = sigma[0].item()
        if sigma_ >= sigma_end and sigma_ <= sigma_start and uncond is not None:
            cond_out, _ = comfy.samplers.calc_cond_batch(model, [cond, None], x, sigma, model_options)
            _, uncond_out = comfy.samplers.calc_cond_batch(model, [None, uncond], x, sigma, slg_model_options)
            out = [cond_out, uncond_out]
        else:
            out = comfy.samplers.calc_cond_batch(model, conds, x, sigma, model_options)

        return out

    m = unet.clone()
    m.set_model_sampler_calc_cond_batch_function(calc_cond_batch_function)

    return m
