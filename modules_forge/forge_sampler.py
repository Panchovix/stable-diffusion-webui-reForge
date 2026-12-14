import math
import torch
from comfy.conds import CONDRegular, CONDCrossAttn
from comfy import model_management


def _cond_from_a1111_single(cond):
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


def _trim_cond_seq(feed, orig_len):
    if isinstance(feed, dict):
        if feed['crossattn'].shape[1] > orig_len:
            trimmed = dict(feed)
            trimmed['crossattn'] = feed['crossattn'][:, :orig_len].contiguous()
            return trimmed
        return feed
    if isinstance(feed, torch.Tensor) and feed.shape[1] > orig_len:
        return feed[:, :orig_len].contiguous()
    return feed


def cond_from_a1111_to_patched_ldm(cond):
    orig_lens = getattr(cond, "_orig_seq_lens", None)
    if orig_lens is not None and len(orig_lens) > 1 and len(set(orig_lens)) > 1:
        results = []
        for row_idx, orig_len in enumerate(orig_lens):
            feed = cond.advanced_indexing([row_idx]) if hasattr(cond, 'advanced_indexing') else cond[[row_idx]]
            feed = _trim_cond_seq(feed, orig_len)
            h = _cond_from_a1111_single(feed)
            h[0]['_batch_row'] = row_idx
            results += h
        return results
    return _cond_from_a1111_single(cond)


def cond_from_a1111_to_patched_ldm_weighted(cond, weights):
    orig_lens = getattr(cond, "_orig_seq_lens", None)
    if len(weights) > 1:
        same_counts = len({len(r) for r in weights}) <= 1
        ref_weights = [w for _, w in weights[0]] if weights[0] else []
        same_weights = same_counts and all([w for _, w in r] == ref_weights for r in weights)
        transposed = list(map(list, zip(*weights))) if same_counts else []
        same_lens = orig_lens is None or (
            same_counts and all(len({orig_lens[i] for i, _ in cond_pre if i < len(orig_lens)}) <= 1 for cond_pre in transposed)
        )
        if not (same_counts and same_weights and same_lens):
            results = []
            for row_idx, row_pairs in enumerate(weights):
                for tensor_idx, w in row_pairs:
                    feed = cond.advanced_indexing([tensor_idx]) if hasattr(cond, 'advanced_indexing') else cond[[tensor_idx]]
                    if orig_lens is not None and tensor_idx < len(orig_lens):
                        feed = _trim_cond_seq(feed, orig_lens[tensor_idx])
                    h = _cond_from_a1111_single(feed)
                    h[0]['strength'] = w
                    h[0]['_batch_row'] = row_idx
                    results += h
            return results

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
        if orig_lens is not None and current_indices and current_indices[0] < len(orig_lens):
            feed = _trim_cond_seq(feed, orig_lens[current_indices[0]])

        h = _cond_from_a1111_single(feed)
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
    cond_items = args["conds"][0] or []
    if any(isinstance(item, dict) and "_batch_row" in item for item in cond_items):
        batch_size = out[0].shape[0]
        strengths = [
            sum(item.get("strength", 1) for item in cond_items if "_batch_row" not in item or item["_batch_row"] == r)
            for r in range(batch_size)
        ]
        if all(math.isclose(s, 1.0) for s in strengths):
            return out
        s_tensor = torch.tensor(strengths, device=out[0].device, dtype=out[0].dtype).view(batch_size, *([1] * (out[0].ndim - 1)))
        return [out[1] + (out[0] - out[1]) * s_tensor] + list(out[1:])
    strength = sum(item.get('strength', 1) for item in cond_items)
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
