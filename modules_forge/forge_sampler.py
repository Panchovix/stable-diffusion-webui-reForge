import math
import torch
from comfy.conds import CONDRegular, CONDCrossAttn
from comfy import model_management


def cond_from_a1111_to_patched_ldm(cond):
    if isinstance(cond, torch.Tensor):
        result = dict(
            cross_attn=cond,
            model_conds=dict(
                c_crossattn=CONDCrossAttn(cond),
            )
        )
        return [result, ]

    cross_attn = cond['crossattn']
    pooled_output = cond['vector']

    result = dict(
        cross_attn=cross_attn,
        pooled_output=pooled_output,
        model_conds=dict(
            c_crossattn=CONDCrossAttn(cross_attn),
            y=CONDRegular(pooled_output)
        )
    )

    return [result, ]


def cond_from_a1111_to_patched_ldm_weighted(cond, weights):
    transposed = list(map(list, zip(*weights)))
    results = []

    for cond_pre in transposed:
        current_indices = []
        current_weight = 0
        for i, w in cond_pre:
            current_indices.append(i)
            current_weight = w

        if hasattr(cond, 'advanced_indexing'):
            feed = cond.advanced_indexing(current_indices)
        else:
            feed = cond[current_indices]

        h = cond_from_a1111_to_patched_ldm(feed)
        h[0]['strength'] = current_weight
        results += h

    return results


def sampling_prepare(unet, x):
    import comfy.sampler_helpers
    from modules_forge import torch_compile

    B, C, H, W = x.shape

    if hasattr(unet, "match_multigpu_clones"):
        unet.match_multigpu_clones()
    multigpu_clones = [m for m in unet.get_additional_models_with_key("multigpu") if getattr(m, "is_multigpu_base_clone", False)] if hasattr(unet, "get_additional_models_with_key") else []

    memory_estimation_function = unet.model_options.get('memory_peak_estimation_modifier', unet.memory_required)

    unet_inference_memory = memory_estimation_function([B * 2, C, H, W])
    additional_inference_memory = unet.extra_preserved_memory_during_sampling
    additional_model_patchers = list(unet.extra_model_patchers_during_sampling)

    if unet.controlnet_linked_list is not None:
        if multigpu_clones:
            comfy.sampler_helpers.preprocess_multigpu_conds({"positive": [{"control": unet.controlnet_linked_list}]}, unet, unet.model_options)
        additional_inference_memory += unet.controlnet_linked_list.inference_memory_requirements(unet.model_dtype())
        additional_model_patchers += unet.controlnet_linked_list.get_models()

    with torch_compile.uniform_grad_mode(unet):
        model_management.load_models_gpu(
            models=[unet] + multigpu_clones + additional_model_patchers,
            memory_required=unet_inference_memory + additional_inference_memory)

    unet.pre_run()

    real_model = unet.model
    device_models = {m.load_device: m.model for m in multigpu_clones}

    percent_to_timestep_function = lambda p: real_model.model_sampling.percent_to_sigma(p)

    for cnet in unet.list_controlnets():
        cnet.pre_run(real_model, percent_to_timestep_function)
        for device, device_cnet in getattr(cnet, "multigpu_clones", {}).items():
            device_cnet.pre_run(device_models.get(device, real_model), percent_to_timestep_function)

    return


def sampling_cleanup(unet):
    for cnet in unet.list_controlnets():
        cnet.cleanup()
        for device_cnet in getattr(cnet, "multigpu_clones", {}).values():
            device_cnet.cleanup()
    if hasattr(unet, "get_additional_models_with_key"):
        for clone in unet.get_additional_models_with_key("multigpu"):
            clone.cleanup()
    unet.cleanup()
    return


def edit_strength_pre_cfg(args):
    out = args["conds_out"]
    if "sampler_cfg_function" in args["model_options"]:
        return out
    strength = sum(item.get('strength', 1) for item in args["conds"][0])
    if math.isclose(strength, 1.0):
        return out
    return [out[1] + (out[0] - out[1]) * strength] + list(out[1:])


def epsilon_scaling_post_cfg(args):
    from modules import shared
    factor = shared.opts.epsilon_scaling_factor
    if math.isclose(factor, 0.0):
        factor = 1e-9
    x = args["input"]
    return x - (x - args["denoised"]) / factor
