import collections
import contextlib
import functools


@contextlib.contextmanager
def scoped_torch_hijack(hijack):
    from comfy.k_diffusion import sampling as comfy_sampling
    from k_diff.k_diffusion import sampling as k_diff_sampling
    from modules import sd_samplers_kdiffusion_smea
    from modules_forge import samplers_extra

    modules = (k_diff_sampling, comfy_sampling, samplers_extra, sd_samplers_kdiffusion_smea)
    originals = [module.torch for module in modules]
    for module in modules:
        module.torch = hijack
    try:
        yield
    finally:
        for module, original in zip(modules, originals):
            module.torch = original


@contextlib.contextmanager
def comfy_sde_noise(seeds=None, *, restore_torchsde=True):
    # A1111 replaces torchsde's noise at import, ComfyUI's SDE samplers seed a CPU generator
    import torch
    import torchsde._brownian.brownian_interval

    brownian_interval = torchsde._brownian.brownian_interval
    replaced = brownian_interval._randn
    if restore_torchsde:
        brownian_interval._randn = getattr(brownian_interval, '_randn_torchsde', replaced)
    patched = []
    if seeds is not None and len(seeds) > 1:
        from comfy.k_diffusion import sampling as comfy_sampling
        from modules_forge import samplers_extra

        batch_seeds = [int(s) for s in seeds]
        for mod in (comfy_sampling, samplers_extra):
            orig_dns = mod.default_noise_sampler
            orig_btns = mod.BrownianTreeNoiseSampler

            def make_dns(orig_fn):
                def wrapped_default_noise_sampler(x, seed=None):
                    if seed is not None and not getattr(x, "is_nested", False) and x.ndim >= 1 and x.shape[0] == len(batch_seeds):
                        row_samplers = [orig_fn(x[i:i + 1], seed=s) for i, s in enumerate(batch_seeds)]
                        return lambda sigma, sigma_next: torch.cat([fn(sigma, sigma_next) for fn in row_samplers], dim=0)
                    if isinstance(seed, (tuple, list)):
                        if not getattr(x, "is_nested", False) and x.ndim >= 1 and x.shape[0] == len(seed):
                            row_samplers = [orig_fn(x[i:i + 1], seed=int(s)) for i, s in enumerate(seed)]
                            return lambda sigma, sigma_next: torch.cat([fn(sigma, sigma_next) for fn in row_samplers], dim=0)
                        seed = int(seed[0]) if seed else None
                    return orig_fn(x, seed=seed)
                return wrapped_default_noise_sampler

            def make_btns(orig_cls):
                class WrappedBrownianTreeNoiseSampler(orig_cls):
                    def __init__(self, x, sigma_min, sigma_max, seed=None, transform=lambda t: t, cpu=False):
                        if seed is not None and not isinstance(seed, (tuple, list)) and not getattr(x, "is_nested", False) and x.ndim >= 1 and x.shape[0] == len(batch_seeds):
                            seed = batch_seeds
                        super().__init__(x, sigma_min, sigma_max, seed=seed, transform=transform, cpu=cpu)
                return WrappedBrownianTreeNoiseSampler

            patched.append((mod, orig_dns, orig_btns))
            mod.default_noise_sampler = make_dns(orig_dns)
            mod.BrownianTreeNoiseSampler = make_btns(orig_btns)
    try:
        yield
    finally:
        for mod, orig_dns, orig_btns in patched:
            mod.default_noise_sampler = orig_dns
            mod.BrownianTreeNoiseSampler = orig_btns
        if restore_torchsde:
            brownian_interval._randn = replaced


def _slerp_noise(val, low, high):
    import torch

    val = float(val)
    if val == 0.0:
        return low
    if val == 1.0:
        return high
    orig_shape = low.shape
    orig_dtype = low.dtype
    low_f = low.reshape(orig_shape[0], -1).to(torch.float32)
    high_f = high.reshape(orig_shape[0], -1).to(torch.float32)
    low_norm = torch.linalg.vector_norm(low_f, dim=1, keepdim=True)
    high_norm = torch.linalg.vector_norm(high_f, dim=1, keepdim=True)
    zero_norm = (low_norm < 1e-8) | (high_norm < 1e-8)
    low_unit = low_f / low_norm.clamp_min(1e-8)
    high_unit = high_f / high_norm.clamp_min(1e-8)
    dot = (low_unit * high_unit).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
    omega = torch.acos(dot)
    so = torch.sin(omega)
    linear = (1.0 - val) * low_f + val * high_f
    slerp_out = (torch.sin((1.0 - val) * omega) / so.clamp_min(1e-6)) * low_f + (torch.sin(val * omega) / so.clamp_min(1e-6)) * high_f
    use_linear = zero_norm | (dot > 0.9995) | (so.abs() < 1e-6)
    res = torch.where(use_linear, linear, slerp_out)
    return res.reshape(orig_shape).to(dtype=orig_dtype)


def prepare_batch_noise(latent_image, seed, seeds=None, subseeds=None, subseed_strength=0.0):
    import torch
    import comfy.nested_tensor
    import comfy.sample

    strength = float(subseed_strength or 0.0)
    has_subseeds = subseeds is not None and (not isinstance(subseeds, (list, tuple)) or len(subseeds) > 0)
    if not has_subseeds or not strength:
        if not seeds or len(seeds) <= 1:
            return comfy.sample.prepare_noise(latent_image, int(seeds[0]) if seeds else seed)
        if getattr(latent_image, "is_nested", False):
            tensors = latent_image.unbind()
            if any(t.shape[0] != len(seeds) for t in tensors):
                return comfy.sample.prepare_noise(latent_image, int(seeds[0]))
            per_seed = [
                comfy.sample.prepare_noise(comfy.nested_tensor.NestedTensor([t[i:i + 1] for t in tensors]), int(s)).unbind()
                for i, s in enumerate(seeds)
            ]
            return comfy.nested_tensor.NestedTensor([
                torch.cat([item[stream_idx] for item in per_seed], dim=0)
                for stream_idx in range(len(tensors))
            ])
        if latent_image.shape[0] != len(seeds):
            return comfy.sample.prepare_noise(latent_image, int(seeds[0]))
        return torch.cat([comfy.sample.prepare_noise(latent_image[i:i + 1], int(s)) for i, s in enumerate(seeds)], dim=0)

    sub_list = [int(s) for s in subseeds] if isinstance(subseeds, (list, tuple)) else [int(subseeds)]

    def blend_single(lat, s, sub_s):
        noise = comfy.sample.prepare_noise(lat, int(s))
        subnoise = comfy.sample.prepare_noise(lat, int(sub_s))
        if getattr(lat, "is_nested", False):
            return comfy.nested_tensor.NestedTensor([
                _slerp_noise(strength, n, sn) for n, sn in zip(noise.unbind(), subnoise.unbind())
            ])
        return _slerp_noise(strength, noise, subnoise)

    if not seeds or len(seeds) <= 1:
        s0 = int(seeds[0]) if seeds else seed
        return blend_single(latent_image, s0, sub_list[0])
    if getattr(latent_image, "is_nested", False):
        tensors = latent_image.unbind()
        if any(t.shape[0] != len(seeds) for t in tensors):
            return blend_single(latent_image, int(seeds[0]), sub_list[0])
        per_seed = [
            blend_single(
                comfy.nested_tensor.NestedTensor([t[i:i + 1] for t in tensors]),
                int(s),
                sub_list[i] if i < len(sub_list) else sub_list[0],
            ).unbind()
            for i, s in enumerate(seeds)
        ]
        return comfy.nested_tensor.NestedTensor([
            torch.cat([item[stream_idx] for item in per_seed], dim=0)
            for stream_idx in range(len(tensors))
        ])
    if latent_image.shape[0] != len(seeds):
        return blend_single(latent_image, int(seeds[0]), sub_list[0])
    return torch.cat([
        blend_single(latent_image[i:i + 1], int(s), sub_list[i] if i < len(sub_list) else sub_list[0])
        for i, s in enumerate(seeds)
    ], dim=0)


def native_prepare_sampling(executor, model, noise_shape, conds, model_options=None, force_full_load=False, force_offload=False):
    import comfy.model_management
    from modules_forge import forge_memory

    with forge_memory.match_inference_mode(model):
        real_model, conds, models = executor(model, noise_shape, conds, model_options=model_options, force_full_load=force_full_load, force_offload=force_offload)
        extra_models = getattr(model, "extra_model_patchers_during_sampling", [])
        extra_memory = getattr(model, "extra_preserved_memory_during_sampling", 0)
        if extra_models or extra_memory or "memory_peak_estimation_modifier" in model_options:
            estimate = model_options.get("memory_peak_estimation_modifier", model.memory_required)
            memory = estimate([noise_shape[0] * 2] + list(noise_shape[1:])) + extra_memory
            comfy.model_management.load_models_gpu([model] + models + extra_models, memory_required=memory, force_full_load=force_full_load)
    return real_model, conds, models


def same_conds(new, old):
    return new is old or isinstance(new, list) and isinstance(old, list) and len(new) == len(old) and all(a is b for a, b in zip(new, old))


def _pad_last_dim(tensor, target_len, pad_dim=1, value=0):
    import torch

    pad_len = target_len - tensor.shape[pad_dim]
    if pad_len <= 0:
        return tensor
    pad = [0] * (tensor.ndim * 2)
    idx = (tensor.ndim - 1 - pad_dim) * 2 + 1
    pad[idx] = pad_len
    return torch.nn.functional.pad(tensor, tuple(pad), value=value)


def _normalize_parallel_cross_attn(model, to_run):
    import torch
    import comfy.conds
    import comfy.model_base

    if len(to_run) < 2:
        return

    # Align T5 ids/weights when Anima runs outside torch.inference_mode() (e.g. CPU tests or training hooks).
    t5_lens = [
        o[0].conditioning['t5xxl_ids'].cond.shape[1]
        for o in to_run
        if 't5xxl_ids' in o[0].conditioning and isinstance(o[0].conditioning['t5xxl_ids'].cond, torch.Tensor) and o[0].conditioning['t5xxl_ids'].cond.ndim >= 2
    ]
    if t5_lens and len(set(t5_lens)) > 1:
        max_t5 = max(t5_lens)
        for o in to_run:
            cond = o[0].conditioning
            if 't5xxl_ids' in cond and isinstance(cond['t5xxl_ids'].cond, torch.Tensor) and cond['t5xxl_ids'].cond.ndim >= 2:
                cond['t5xxl_ids'] = cond['t5xxl_ids']._copy_with(_pad_last_dim(cond['t5xxl_ids'].cond, max_t5, pad_dim=1, value=0))
            if 't5xxl_weights' in cond and cond['t5xxl_weights'].cond is not None and isinstance(cond['t5xxl_weights'].cond, torch.Tensor) and cond['t5xxl_weights'].cond.ndim >= 2:
                cond['t5xxl_weights'] = cond['t5xxl_weights']._copy_with(_pad_last_dim(cond['t5xxl_weights'].cond, max_t5, pad_dim=1, value=0))

    # Pad variable-length CONDRegular c_crossattn (+ attention_mask) on RoPE DiTs so differing prompt lengths run in one batch.
    regular_ca = [
        o[0].conditioning.get('c_crossattn')
        for o in to_run
        if type(o[0].conditioning.get('c_crossattn')) is comfy.conds.CONDRegular and o[0].conditioning['c_crossattn'].cond.ndim == 3
    ]
    if len(regular_ca) != len(to_run):
        return
    seq_lens = [c.cond.shape[1] for c in regular_ca]
    if len(set(seq_lens)) <= 1:
        return
    supports_mask = isinstance(model, (comfy.model_base.QwenImage, comfy.model_base.Kandinsky5)) or any('attention_mask' in o[0].conditioning for o in to_run)
    if not supports_mask:
        return
    max_seq = max(seq_lens)
    for o in to_run:
        cond = o[0].conditioning
        ca = cond['c_crossattn'].cond
        orig_len = ca.shape[1]
        if orig_len < max_seq:
            cond['c_crossattn'] = cond['c_crossattn']._copy_with(_pad_last_dim(ca, max_seq, pad_dim=1, value=0))
        if 'attention_mask' in cond:
            mask_t = cond['attention_mask'].cond
            if mask_t.ndim == 2 and mask_t.shape[1] < max_seq:
                cond['attention_mask'] = cond['attention_mask']._copy_with(_pad_last_dim(mask_t, max_seq, pad_dim=1, value=0))
        else:
            mask_t = torch.cat((torch.ones((ca.shape[0], orig_len), device=ca.device, dtype=torch.long),
                                torch.zeros((ca.shape[0], max_seq - orig_len), device=ca.device, dtype=torch.long)), dim=1)
            cond['attention_mask'] = comfy.conds.CONDRegular(mask_t)


def _control_needs_full_batch(conds, batch_size):
    import torch

    if batch_size <= 1:
        return False
    for cond in conds:
        if cond is None:
            continue
        for x in cond:
            if not isinstance(x, dict):
                continue
            ctrl = x.get('control')
            while ctrl is not None:
                if getattr(ctrl, 'latent_keyframes', None):
                    return True
                hint = getattr(ctrl, 'cond_hint_original', None)
                if isinstance(hint, torch.Tensor) and hint.ndim >= 1 and hint.shape[0] == batch_size > 1:
                    return True
                ctrl = getattr(ctrl, 'previous_controlnet', None)
    return False


_ROW_UUID_CACHE: dict[tuple[object, int], object] = {}


class RowCondsPassCache:
    """Pass-scoped holder (non-dict so `copy_nested_dicts` preserves reference identity across `model_options` clones)."""

    __slots__ = ("entry",)

    def __init__(self):
        self.entry = None


def _get_pass_row_cache_local():
    import threading

    global _PASS_ROW_CACHE
    if _PASS_ROW_CACHE is None:
        _PASS_ROW_CACHE = threading.local()
    return _PASS_ROW_CACHE


_PASS_ROW_CACHE = None


def clear_row_conds_cache():
    _ROW_UUID_CACHE.clear()
    if _PASS_ROW_CACHE is not None:
        cur = getattr(_PASS_ROW_CACHE, "cache", None)
        if isinstance(cur, RowCondsPassCache):
            cur.entry = None
        _PASS_ROW_CACHE.cache = None


def _row_uuid(base_uuid, row: int):
    import uuid

    key = (base_uuid, row)
    cached = _ROW_UUID_CACHE.get(key)
    if cached is None:
        if len(_ROW_UUID_CACHE) >= 2048:
            _ROW_UUID_CACHE.clear()
        cached = uuid.uuid5(base_uuid, f"row:{row}")
        _ROW_UUID_CACHE[key] = cached
    return cached


def _conds_row_cache_sig(conds, batch_size: int):
    """Return `(scalar_sig, ref_tuple)` using live object references (never bare `id()`) to prevent ABA reuse."""
    scalars = [batch_size]
    refs = []
    for cond in conds:
        if cond is None:
            scalars.append(None)
            continue
        c_scalars = []
        for x in cond:
            if not isinstance(x, dict):
                return None
            refs.append(x)
            mc = x.get('model_conds')
            mc_keys = None
            if isinstance(mc, dict):
                mc_keys = tuple(mc.keys())
                for mv in mc.values():
                    refs.append(mv)
                    if hasattr(mv, 'cond'):
                        refs.append(mv.cond)
            refs.append(x.get('cross_attn'))
            refs.append(x.get('pooled_output'))
            refs.append(x.get('mask'))
            refs.append(x.get('control'))
            c_scalars.append((
                x.get('uuid'),
                x.get('_batch_row'),
                mc_keys,
                x.get('strength'),
                x.get('timestep_start'),
                x.get('timestep_end'),
                len(x),
            ))
        scalars.append(tuple(c_scalars))
    return tuple(scalars), tuple(refs)


def _row_sig_matches(cur_sig, cached_sig) -> bool:
    if cur_sig is None or cached_sig is None:
        return False
    cur_scalars, cur_refs = cur_sig
    cached_scalars, cached_refs = cached_sig
    return (
        cur_scalars == cached_scalars
        and len(cur_refs) == len(cached_refs)
        and all(a is b for a, b in zip(cur_refs, cached_refs))
    )


def parallel_rows_calc_cond_batch(executor, model, conds, x_in, timestep, model_options):
    import uuid
    import torch
    import comfy.conds

    has_rows = any(isinstance(x, dict) and '_batch_row' in x for cond in conds if cond is not None for x in cond)
    if getattr(x_in, 'is_nested', False) or x_in.shape[0] <= 1:
        return executor(model, conds, x_in, timestep, model_options)
    if not has_rows and 'multigpu_clones' in model_options:
        return executor(model, conds, x_in, timestep, model_options)
    if not has_rows and any(isinstance(x, dict) and 'default' in x for cond in conds if cond is not None for x in cond):
        return executor(model, conds, x_in, timestep, model_options)
    batch_size = x_in.shape[0]
    if not has_rows and _control_needs_full_batch(conds, batch_size):
        return executor(model, conds, x_in, timestep, model_options)

    # Use a pass-scoped cache (on model_options or active sample_native scope); never retain GPU tensors globally.
    pass_cache = None
    if isinstance(model_options, dict) and '_reforge_row_conds_cache' in model_options:
        pass_cache = model_options['_reforge_row_conds_cache']
    else:
        tls = _get_pass_row_cache_local()
        pass_cache = getattr(tls, 'cache', None)

    cur_sig = _conds_row_cache_sig(conds, batch_size) if pass_cache is not None else None
    if isinstance(pass_cache, RowCondsPassCache):
        cached_entry = pass_cache.entry
    elif isinstance(pass_cache, dict):
        cached_entry = pass_cache.get('entry')
    else:
        cached_entry = None
    if cached_entry is not None and _row_sig_matches(cur_sig, cached_entry[0]):
        pre_sliced_rows = cached_entry[1]
    else:
        pre_sliced_rows = []
        for row in range(batch_size):
            conds_row = []
            for cond in conds:
                if cond is None:
                    conds_row.append(None)
                    continue
                sliced = []
                for x in cond:
                    if '_batch_row' in x and x['_batch_row'] != row:
                        continue
                    x_slice = {k: v for k, v in x.items() if k != '_batch_row'}
                    if '_batch_row' not in x and row > 0 and isinstance(x_slice.get('uuid'), uuid.UUID):
                        x_slice['uuid'] = _row_uuid(x_slice['uuid'], row)
                    mc = dict(x['model_conds'])
                    for mk, mv in mc.items():
                        if isinstance(mv, comfy.conds.CONDList):
                            if any(isinstance(t, torch.Tensor) and t.ndim >= 1 and t.shape[0] == batch_size for t in mv.cond):
                                mc[mk] = mv._copy_with([
                                    t[row:row + 1].contiguous() if isinstance(t, torch.Tensor) and t.ndim >= 1 and t.shape[0] == batch_size else t
                                    for t in mv.cond
                                ])
                        elif isinstance(mv, comfy.conds.CONDRegular) and not isinstance(mv, comfy.conds.CONDConstant) and isinstance(mv.cond, torch.Tensor) and mv.cond.ndim >= 1 and mv.cond.shape[0] == batch_size:
                            mc[mk] = mv._copy_with(mv.cond[row:row + 1].contiguous())
                    x_slice['model_conds'] = mc
                    for tk in ('cross_attn', 'pooled_output', 'mask'):
                        if isinstance(x_slice.get(tk), torch.Tensor) and x_slice[tk].ndim >= 1 and x_slice[tk].shape[0] == batch_size:
                            x_slice[tk] = x_slice[tk][row:row + 1].contiguous()
                    sliced.append(x_slice)
                conds_row.append(sliced)
            pre_sliced_rows.append(conds_row)
        if pass_cache is not None and cur_sig is not None:
            if isinstance(pass_cache, RowCondsPassCache):
                pass_cache.entry = (cur_sig, pre_sliced_rows)
            elif isinstance(pass_cache, dict):
                pass_cache['entry'] = (cur_sig, pre_sliced_rows)

    per_row_outs = []
    ts_is_batched = isinstance(timestep, torch.Tensor) and timestep.ndim >= 1 and timestep.shape[0] == batch_size
    for row in range(batch_size):
        x_row = x_in[row:row + 1].contiguous()
        ts_row = timestep[row:row + 1].contiguous() if ts_is_batched else timestep
        conds_row = [
            None if c is None else [{**xs, 'model_conds': dict(xs['model_conds'])} for xs in c]
            for c in pre_sliced_rows[row]
        ]
        per_row_outs.append(executor(model, conds_row, x_row, ts_row, model_options))

    return [
        None if all(r[i] is None for r in per_row_outs)
        else torch.cat([
            r[i] if r[i] is not None else torch.zeros_like(x_in[row_idx:row_idx + 1])
            for row_idx, r in enumerate(per_row_outs)
        ], dim=0)
        for i in range(len(conds))
    ]


def second_order(sampler):
    from modules import sd_samplers, sd_samplers_kdiffusion

    if any(options.get("second_order", False) for label, funcname, aliases, options in sd_samplers_kdiffusion.samplers_k_diffusion
           if isinstance(funcname, str) and funcname.removeprefix("sample_") == sampler):
        return True
    return any(s.options.get("second_order", False) and sampler in s.aliases for s in sd_samplers.all_samplers)


# reForge samplers that ComfyUI does not have, by their name on the native route
NATIVE_EXTRA_SAMPLERS = {"euler_a2": "sample_euler_a2", "dpmpp_sde_cfg_pp": "sample_dpmpp_sde_cfg_pp"}


def native_sampler_names():
    import comfy.samplers

    return [*comfy.samplers.SAMPLER_NAMES, *NATIVE_EXTRA_SAMPLERS]


def native_sampler_object(name):
    import comfy.samplers
    from modules_forge import sampler_options, samplers_extra

    if name in NATIVE_EXTRA_SAMPLERS:
        func = getattr(samplers_extra, NATIVE_EXTRA_SAMPLERS[name])
        return comfy.samplers.KSAMPLER(func, extra_options=sampler_options.sampler_kwargs(func))
    return comfy.samplers.sampler_object(name)


class NativeDenoiser:
    """The A1111 CFG callbacks and conditioning_modifiers on the native route, as a PREDICT_NOISE wrapper of the guider.

    It runs in the order of CFGDenoiser.forward: on_cfg_denoiser, the conditioning_modifiers of model_options, the
    predict_noise of the guider, on_cfg_denoised and on_cfg_after_cfg, whose x is returned. With none registered it only
    calls the executor. The step schedule callback of the LoRA hooks counts only when the generation has a LoRA with one.
    The callbacks get this object as params.denoiser.

    Differences with the A1111 route: text_cond and text_uncond are shallow copies of the processed conds of the guider
    (lists of comfy cond dicts), not A1111 tensors, image_cond is None, and inner_model is the comfy model of the guider.
    As on the A1111 route, step counts the model evaluations, steps is the number of steps of the sigmas, total_steps
    doubles it for the samplers with the second_order option, and sampling_step starts at 0 and then holds the index of
    the last step the sampler reported, as shared.state.sampling_step. steps_done counts the steps the sampler reported,
    without the lag of sampling_step.
    """

    def __init__(self, p, steps, total_steps=None):
        self.p = p
        self.step = 0
        self.steps = steps
        self.total_steps = steps if total_steps is None else total_steps
        self.sampling_step = 0
        self.steps_done = 0
        self.inner_model = None

    def has_callbacks(self):
        from modules import script_callbacks
        from modules_forge import lora_hooks

        for name in ("cfg_denoiser", "cfg_denoised", "cfg_after_cfg"):
            for c in script_callbacks.callback_map["callbacks_" + name]:
                if c.callback is not lora_hooks.on_cfg_denoiser or lora_hooks.has_step_schedules(self.p):
                    return True
        return False

    def predict_noise(self, executor, x, timestep, model_options={}, seed=None):
        from modules import script_callbacks
        from modules.script_callbacks import AfterCFGCallbackParams, CFGDenoisedParams, CFGDenoiserParams

        modifiers = model_options.get("conditioning_modifiers", [])
        if not modifiers and not self.has_callbacks():
            self.step += 1
            return executor(x, timestep, model_options, seed)

        guider = executor.class_obj
        self.inner_model = guider.inner_model
        conds = guider.conds
        positive, negative = (None if conds.get(name) is None else list(conds[name]) for name in ("positive", "negative"))
        params = CFGDenoiserParams(x, None, timestep, self.sampling_step, self.steps, positive, negative, self)
        script_callbacks.cfg_denoiser_callback(params)
        model, x, sigma, uncond, cond, cfg = guider.inner_model, params.x, params.sigma, params.text_uncond, params.text_cond, guider.cfg
        for modifier in modifiers:
            model, x, sigma, uncond, cond, cfg, model_options, seed = modifier(model, x, sigma, uncond, cond, cfg, model_options, seed)

        changed = {}
        if not same_conds(cond, conds.get("positive")) or not same_conds(uncond, conds.get("negative")):
            changed["conds"] = dict(conds, positive=cond, negative=uncond)
        if cfg != guider.cfg:
            changed["cfg"] = cfg
        if model is not guider.inner_model:
            changed["inner_model"] = model
        saved = {name: getattr(guider, name) for name in changed}
        for name, value in changed.items():
            setattr(guider, name, value)
        try:
            denoised = executor(x, sigma, model_options, seed)
        finally:
            for name, value in saved.items():
                setattr(guider, name, value)

        denoised_params = CFGDenoisedParams(denoised, self.sampling_step, self.steps, guider.inner_model)
        script_callbacks.cfg_denoised_callback(denoised_params)
        after = AfterCFGCallbackParams(denoised_params.x, self.sampling_step, self.steps)
        script_callbacks.cfg_after_cfg_callback(after)
        self.step += 1
        return after.x


def sample_native(unet, positive, negative, latent, *, seed, sampler, steps, scheduler=None, sigmas=None, denoise=1.0,
                  cfg, denoise_mask=None, noise=None, callback=None, interruptible=True, preview=None, guider=None, p=None,
                  downscale_ratio_temporal=None, seeds=None, subseeds=None, subseed_strength=0.0):
    import comfy.model_management
    import comfy.model_patcher
    import comfy.nested_tensor
    import comfy.patcher_extension
    import comfy.sample
    import comfy.samplers
    import comfy.utils
    from modules import shared
    from modules.sd_samplers_common import InterruptedException
    from modules_forge import dynamic_vram, sampling_link

    if not isinstance(seed, int):
        raise TypeError(f"native sampling needs an integer seed, got {seed!r}")
    sampler_name = None
    if isinstance(sampler, str):
        if sampler not in native_sampler_names():
            raise ValueError(f"unknown sampler for native sampling: {sampler!r}")
        sampler_name, sampler = sampler, native_sampler_object(sampler)

    # the downscale_ratio_temporal of the latent node, as common_ksampler passes it
    latent = comfy.sample.fix_empty_latent_channels(unet, latent, **({} if downscale_ratio_temporal is None else {'downscale_ratio_temporal': downscale_ratio_temporal}))
    from modules_forge import multigpu
    unet = multigpu.apply_cfg_split(p, unet)
    if noise is None:
        noise = prepare_batch_noise(latent, seed, seeds, subseeds=subseeds, subseed_strength=subseed_strength)
    if sigmas is None:
        sigmas = sampling_link.pass_sigmas(unet, scheduler, steps, denoise, sampler_name, p=p, latent=latent)

    if guider is None:
        guider = comfy.samplers.CFGGuider(unet)
        guider.set_conds(positive, negative)
        guider.set_cfg(cfg)
    else:
        guider = guider(unet)
    guider.model_options = comfy.model_patcher.create_model_options_clone(guider.model_options)
    if seeds:
        guider.model_options["row_seeds"] = [int(s) for s in seeds]
    comfy.patcher_extension.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.PREPARE_SAMPLING, "sampling_host",
                                                 native_prepare_sampling, guider.model_options, is_model_options=True)
    has_batch_rows = any(isinstance(d, (list, tuple)) and len(d) > 1 and isinstance(d[1], dict) and '_batch_row' in d[1]
                         for side in (positive, negative) if isinstance(side, (list, tuple)) for d in side)
    exact_parity = bool(getattr(shared.opts, 'batch_seed_exact_parity', True))
    if (exact_parity and not getattr(latent, 'is_nested', False) and latent.shape[0] > 1) or has_batch_rows:
        comfy.patcher_extension.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.CALC_COND_BATCH, "parallel_rows",
                                                     parallel_rows_calc_cond_batch, guider.model_options, is_model_options=True)
    denoiser = NativeDenoiser(p, len(sigmas) - 1, (len(sigmas) - 1) * (2 if second_order(sampler_name) else 1))
    comfy.patcher_extension.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.PREDICT_NOISE, "reforge_hooks",
                                                 denoiser.predict_noise, guider.model_options, is_model_options=True)

    last_x0 = None

    def step_callback(step, x0, x, total_steps):
        nonlocal last_x0
        last_x0 = x0
        denoiser.sampling_step = step
        denoiser.steps_done = step + 1
        shared.state.sampling_step = step
        shared.state.sampling_steps = total_steps
        if preview is not None:
            preview(x0)
        elif not x0.is_nested and x0.ndim == 4:
            shared.state.current_latent = x0
        if callback is not None:
            callback(step, x0, x, total_steps)
        if interruptible and (shared.state.interrupted or shared.state.skipped):
            raise InterruptedException

    tls = _get_pass_row_cache_local()
    prev_row_cache = getattr(tls, "cache", None)
    row_cache = RowCondsPassCache()
    guider.model_options["_reforge_row_conds_cache"] = row_cache
    tls.cache = row_cache
    try:
        with comfy_sde_noise(seeds):
            samples = guider.sample(noise, latent, sampler, sigmas, denoise_mask=denoise_mask, callback=step_callback, seed=seed)
    except InterruptedException:
        if last_x0 is None:
            raise
        model = guider.model_patcher.model
        if last_x0.is_nested:
            packed, shapes = comfy.utils.pack_latents(last_x0.unbind())
            samples = comfy.nested_tensor.NestedTensor(comfy.utils.unpack_latents(model.process_latent_out(packed), shapes))
        else:
            samples = model.process_latent_out(last_x0)
    finally:
        row_cache.entry = None
        tls.cache = prev_row_cache
        dynamic_vram.after_stage()
    return samples.to(device=comfy.model_management.intermediate_device(), dtype=comfy.model_management.intermediate_dtype())


Stage = collections.namedtuple("Stage", ["unet", "positive", "negative", "cfg", "sampler", "sigmas", "transform", "guider"], defaults=[None, None])


def sample_stages(stages, latent, *, seed, noise=None, denoise_mask=None, callback=None, p=None, preview=None, seeds=None, subseeds=None, subseed_strength=0.0):
    import torch
    import comfy.nested_tensor
    from modules import shared
    from modules_forge import dynamic_vram

    for index, stage in enumerate(stages):
        # the stages generator encodes the conds of a stage before yielding it
        dynamic_vram.after_stage()
        if stage.transform is not None:
            latent = stage.transform(latent)
        if index > 0:
            noise = comfy.nested_tensor.NestedTensor([torch.zeros_like(t) for t in latent.unbind()]) if latent.is_nested else torch.zeros_like(latent)
        stage_kw = {"subseeds": subseeds if index == 0 else None, "subseed_strength": subseed_strength if index == 0 else 0.0}
        latent = sample_native(stage.unet, stage.positive, stage.negative, latent, seed=seed, seeds=seeds, sampler=stage.sampler,
                               steps=len(stage.sigmas) - 1, sigmas=stage.sigmas, cfg=stage.cfg, denoise_mask=denoise_mask,
                               noise=noise, callback=callback, preview=preview, guider=stage.guider, p=p, **stage_kw)
        if shared.state.interrupted or shared.state.skipped:
            break
    return latent


def sample_processing(p, mode):
    import torch
    import comfy.samplers
    from modules import prompt_parser, sd_models, sd_samplers, sd_samplers_kdiffusion, sd_schedulers, shared
    from modules.processing import DecodedSamples
    from modules_forge import lora_hooks, sampling_link

    init_latent = getattr(p, "init_latent", None)
    if getattr(p, "enable_hr", False) or mode not in ("nativo", "nativo-ab") or mode == "nativo-ab" and init_latent is not None:
        raise NotImplementedError(f"sampling host mode {mode!r} does not cover this generation")
    p.sd_model.forge_objects = p.sd_model.forge_objects_after_applying_lora.shallow_copy()
    # the LoRA hooks go on the conds, as on the native families, so the guider registers them
    sampling_link.patch_unet(p, hooks=False)
    unet = p.sd_model.forge_objects.unet
    if init_latent is None:
        latent, denoise, mask = torch.zeros([p.batch_size, 4, p.height // 8, p.width // 8]), 1.0, None
    else:
        latent, denoise, mask = unet.model.process_latent_out(init_latent.float().cpu()), p.denoising_strength, p.nmask

    def conds(clip):
        if mode == "nativo-ab":
            uc = prompt_parser.reconstruct_multicond_batch(p.uc, 0)[1] if isinstance(p.uc, prompt_parser.MulticondLearnedConditioning) or hasattr(p.uc, "batch") else prompt_parser.reconstruct_cond_batch(p.uc, 0)
            return lora_hooks.apply_hooks_to_comfy_conds(p, [[prompt_parser.reconstruct_multicond_batch(p.c, 0)[1], {}]], [[uc, {}]])
        if len(set(p.prompts)) > 1 or len(set(p.negative_prompts)) > 1:
            cache = {}

            def encode_cached(text):
                if text not in cache:
                    cache[text] = clip.encode_from_tokens_scheduled(clip.tokenize(text))
                return cache[text]

            pos_rows, neg_rows = [], []
            for row, (pt, nt) in enumerate(zip(p.prompts, p.negative_prompts)):
                for item in encode_cached(pt):
                    pos_rows.append([item[0], dict(item[1], _batch_row=row)])
                for item in encode_cached(nt):
                    neg_rows.append([item[0], dict(item[1], _batch_row=row)])
            return lora_hooks.apply_hooks_to_comfy_conds(p, pos_rows, neg_rows)
        return lora_hooks.apply_hooks_to_comfy_conds(p, *(clip.encode_from_tokens_scheduled(clip.tokenize(text)) for text in (p.prompts[0], p.negative_prompts[0])))

    if mode == "nativo":
        sampler = next((funcname.removeprefix("sample_") + ("_" + options["solver_type"] if "solver_type" in options else "")
                        for label, funcname, aliases, options in sd_samplers_kdiffusion.samplers_k_diffusion
                        if label == p.sampler_name and isinstance(funcname, str)), p.sampler_name)
        scheduler = sd_schedulers.schedulers_map[p.scheduler].name
        scheduler = {"automatic": "normal", "ddim": "ddim_uniform"}.get(scheduler, scheduler)
        sigmas = sampling_link.pass_sigmas(unet, scheduler, p.steps, denoise, sampler, p=p, latent=latent)
        noise = None
    else:
        a1111 = sd_samplers.create_sampler(p.sampler_name, p.sd_model)
        a1111.scheduler_name = p.scheduler
        noise = p.rng.next()
        sd_samplers_kdiffusion.sampling_prepare(unet, x=noise)
        try:
            sigmas = a1111.get_sigmas(p, p.steps)
            sampler = comfy.samplers.KSAMPLER(a1111.func, extra_options=a1111.initialize(p))
        except BaseException:
            sd_samplers_kdiffusion.sampling_cleanup(unet)
            raise

    from modules import sd_samplers_common
    ref_cfg, ref_sampler, ref_scheduler = sd_samplers_common.get_refiner_overrides(p)
    need_ckpt = p.refiner_checkpoint_info is not None and p.refiner_checkpoint_info != p.sd_model.sd_checkpoint_info
    need_loras = bool(getattr(p, "_refiner_lora_rules", ()))
    need_stage2 = (need_ckpt or need_loras or ref_cfg is not None or ref_sampler is not None or ref_scheduler is not None) and sd_samplers_common.refiner_allowed_for_pass(p)

    steps = len(sigmas) - 1
    switch = steps
    if need_stage2:
        switch_at = getattr(p, "refiner_switch_at", None)
        switch = next((i for i in range(steps) if switch_at is None or i / steps >= switch_at), steps)

    def stages():
        if switch > 0:
            yield Stage(unet, *conds(p.sd_model.forge_objects.clip), p.cfg_scale, sampler, sigmas[:switch + 1])
        if switch < steps:
            if need_ckpt:
                p.extra_generation_params["Refiner"] = p.refiner_checkpoint_info.short_title
                p.extra_generation_params["Refiner switch at"] = getattr(p, "refiner_switch_at", None)
                with sd_models.SkipWritingToConfig():
                    sd_models.reload_model_weights(info=p.refiner_checkpoint_info)
                from modules_forge import args_parser, torch_compile
                torch_compile.reconcile(p.sd_model, args_parser.args)
                torch_compile.new_batch(p.sd_model)
            if need_ckpt or need_loras:
                from modules_forge import refiner_stage
                refiner_stage.activate(p)
                if mode == "nativo-ab":
                    p.setup_conds()
                p.sd_model.forge_objects = p.sd_model.forge_objects_after_applying_lora.shallow_copy()
                sampling_link.patch_unet(p, is_refiner=True, hooks=False)

            unet2 = p.sd_model.forge_objects.unet
            entry = sd_schedulers.schedulers_map.get(ref_scheduler or p.scheduler)
            if (
                entry is not None
                and entry.name == "flow_match"
                and getattr(p, "sampler_noise_scheduler_override", None) is None
            ):
                sd_schedulers.require_flow_match_compatible(unet2.get_model_object("model_sampling"))
            cfg2 = ref_cfg if ref_cfg is not None else p.cfg_scale
            if mode == "nativo":
                sampler2_name = (
                    next(
                        (funcname.removeprefix("sample_") + ("_" + options["solver_type"] if "solver_type" in options else "")
                         for label, funcname, aliases, options in sd_samplers_kdiffusion.samplers_k_diffusion
                         if label == ref_sampler and isinstance(funcname, str)),
                        ref_sampler,
                    )
                    if ref_sampler is not None
                    else sampler
                )
                sampler2 = sampler2_name
                if ref_scheduler is not None:
                    sched2 = sd_schedulers.schedulers_map[ref_scheduler].name
                    sched2 = {"automatic": "normal", "ddim": "ddim_uniform"}.get(sched2, sched2)
                    sigmas_alt = sampling_link.pass_sigmas(unet2, sched2, p.steps, denoise, sampler2_name, p=p, latent=latent)
                    sigmas2 = sd_samplers_common.align_refiner_sigmas(sigmas_alt[switch:], sigmas[switch])
                else:
                    sigmas2 = sigmas[switch:]
            else:
                if ref_sampler is not None or ref_scheduler is not None:
                    a1111_2 = sd_samplers.create_sampler(ref_sampler or p.sampler_name, p.sd_model)
                    a1111_2.scheduler_name = ref_scheduler or p.scheduler
                    sampler2 = comfy.samplers.KSAMPLER(a1111_2.func, extra_options=a1111_2.initialize(p))
                    if ref_scheduler is not None:
                        orig_sched = p.scheduler
                        orig_sched_label = p.extra_generation_params.get("Schedule type")
                        try:
                            p.scheduler = ref_scheduler
                            sigmas_alt = a1111_2.get_sigmas(p, p.steps)
                        finally:
                            p.scheduler = orig_sched
                            if orig_sched_label is None:
                                p.extra_generation_params.pop("Schedule type", None)
                            else:
                                p.extra_generation_params["Schedule type"] = orig_sched_label
                        sigmas2 = sd_samplers_common.align_refiner_sigmas(sigmas_alt[switch:], sigmas[switch])
                    else:
                        sigmas2 = sigmas[switch:]
                else:
                    sampler2, sigmas2 = sampler, sigmas[switch:]

            sd_samplers_common.record_refiner_params(
                p,
                switch_at=getattr(p, "refiner_switch_at", None),
                ckpt_info=p.refiner_checkpoint_info if need_ckpt else None,
                cfg=ref_cfg,
                sampler=ref_sampler,
                scheduler=ref_scheduler,
            )
            yield Stage(unet2, *conds(p.sd_model.forge_objects.clip), cfg2, sampler2, sigmas2)

    from modules_forge import vae_nan
    seed = None if p.seed is None else p.seeds[0]
    samples = sample_stages(
        stages(),
        latent,
        seed=seed,
        seeds=getattr(p, "seeds", None),
        subseeds=getattr(p, "subseeds", None),
        subseed_strength=float(getattr(p, "subseed_strength", 0.0) or 0.0),
        noise=noise,
        denoise_mask=mask,
        p=p,
    )
    vae = p.sd_model.forge_objects.vae
    exact_parity = bool(getattr(shared.opts, "batch_seed_exact_parity", True))
    decode_fn = (
        (lambda: torch.cat([vae.decode(samples[i:i + 1]) for i in range(samples.shape[0])], dim=0))
        if exact_parity and isinstance(samples, torch.Tensor) and not getattr(samples, "is_nested", False) and samples.shape[0] > 1
        else (lambda: vae.decode(samples))
    )
    images = vae_nan.decode_with_nan_fallback(vae, decode_fn, label="vae").movedim(-1, 1)
    return DecodedSamples(images * 2.0 - 1.0 if mode == "nativo-ab" else images)


def a1111_prepare_sampling(executor, model, noise_shape, conds, model_options=None, force_full_load=False, force_offload=False):
    for k in conds:
        for c in conds[k]:
            hooks = c.get("hooks")
            if hooks is not None:
                for hook in hooks.hooks:
                    hook.initialize_timesteps(model.model)
    getter = getattr(model, "get_additional_models_with_key", None)
    multigpu_clones = [m for m in getter("multigpu") if getattr(m, "is_multigpu_base_clone", False)] if callable(getter) else []
    return model.model, {}, multigpu_clones


@functools.cache
def a1111_sampler_class():
    import comfy.samplers
    from modules.sd_samplers_common import InterruptedException

    class A1111Sampler(comfy.samplers.Sampler):
        def __init__(self, sampler, kwargs):
            self.sampler = sampler
            self.kwargs = kwargs
            self.result = None

        def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
            s = self.sampler
            model_wrap_cfg = s.model_wrap_cfg
            model_wrap_cfg.sample_sigmas = extra_args["model_options"]["transformer_options"]["sample_sigmas"]
            forge_objs = getattr(getattr(getattr(s, "model_wrap", None), "inner_model", None), "forge_objects", None)
            unet_opts = forge_objs.unet.model_options if forge_objs is not None and getattr(forge_objs, "unet", None) is not None else None
            has_prev_reg = unet_opts is not None and "registered_hooks" in unet_opts
            prev_reg = unet_opts.get("registered_hooks") if unet_opts is not None else None
            if unet_opts is not None and "registered_hooks" in extra_args["model_options"]:
                unet_opts["registered_hooks"] = extra_args["model_options"]["registered_hooks"]
            forwarded_mgpu = {}
            for mgpu_key in ("multigpu_clones", "multigpu_thread_pool"):
                if unet_opts is not None and mgpu_key in extra_args["model_options"]:
                    forwarded_mgpu[mgpu_key] = (mgpu_key in unet_opts, unet_opts.get(mgpu_key))
                    unet_opts[mgpu_key] = extra_args["model_options"][mgpu_key]
            extra_to = extra_args["model_options"].get("transformer_options", {})
            forwarded_caches = {}
            cache_vals = {
                ck: extra_to.get(ck)
                for ck in ("easycache", "forecast_cache")
                if extra_to.get(ck) is not None
            }
            unet_to = (
                unet_opts.setdefault("transformer_options", {})
                if unet_opts is not None and cache_vals
                else (unet_opts.get("transformer_options") if unet_opts is not None else None)
            )
            if unet_to is not None and cache_vals:
                for ck, cv in cache_vals.items():
                    forwarded_caches[ck] = (ck in unet_to, unet_to.get(ck))
                    unet_to[ck] = cv
            try:
                self.result = s.func(model_wrap_cfg, noise, extra_args=s.sampler_extra_args, disable=disable_pbar, callback=s.callback_state, **self.kwargs)
            except RecursionError:
                print(
                    'Encountered RecursionError during sampling, returning last latent. '
                    'rho >5 with a polyexponential scheduler may cause this error. '
                    'You should try to use a smaller rho value instead.'
                )
                self.result = s.last_latent
            except InterruptedException:
                self.result = s.last_latent
            finally:
                if unet_to is not None and forwarded_caches:
                    for ck, (had_prev, prev_val) in forwarded_caches.items():
                        if had_prev:
                            unet_to[ck] = prev_val
                        else:
                            unet_to.pop(ck, None)
                if unet_opts is not None:
                    for mgpu_key, (had_prev, prev_val) in forwarded_mgpu.items():
                        if had_prev:
                            unet_opts[mgpu_key] = prev_val
                        else:
                            unet_opts.pop(mgpu_key, None)
                    if has_prev_reg:
                        unet_opts["registered_hooks"] = prev_reg
                    else:
                        unet_opts.pop("registered_hooks", None)
                refiner_hook_state = getattr(model_wrap_cfg, "_refiner_hook_state", None)
                if refiner_hook_state is not None:
                    model_wrap_cfg._refiner_hook_state = None
                    from modules_forge import lora_hooks
                    lora_hooks.cleanup_registered_hooks(refiner_hook_state)
            return self.result

    return A1111Sampler


def a1111_guider(unet):
    import comfy.model_patcher
    import comfy.patcher_extension
    import comfy.samplers

    guider = comfy.samplers.CFGGuider(unet)
    hook_specs = unet.model_options.get("reforge_lora_hook_specs") or []
    if hook_specs:
        guider.set_conds([(None, {"hooks": s.hook_group}) for s in hook_specs], [])
    guider.model_options = comfy.model_patcher.create_model_options_clone(unet.model_options)
    comfy.patcher_extension.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.PREPARE_SAMPLING, "sampling_host",
                                                 a1111_prepare_sampling, guider.model_options, is_model_options=True)
    return guider


def sample_a1111(sampler, unet, x, sigmas, kwargs, *, seed):
    import torch

    p_obj = getattr(sampler, "p", None)
    extra_args = getattr(sampler, "sampler_extra_args", None)
    row_seeds = getattr(p_obj, "seeds", None) or (extra_args.get("row_seeds") if isinstance(extra_args, dict) else None)
    func_mod = getattr(getattr(sampler, "func", None), "__module__", "") or ""
    use_comfy_sde = func_mod.startswith(("modules_forge.", "comfy.")) or type(sampler).__module__.startswith("modules_forge.")
    if sigmas.shape[-1] == 0:
        with comfy_sde_noise(row_seeds, restore_torchsde=use_comfy_sde):
            return sampler.func(sampler.model_wrap_cfg, x, extra_args=sampler.sampler_extra_args, disable=False, callback=sampler.callback_state, **kwargs)
    a1111_sampler = a1111_sampler_class()(sampler, kwargs)
    guider = a1111_guider(unet)
    if row_seeds:
        guider.model_options["row_seeds"] = [int(s) for s in row_seeds]
    with comfy_sde_noise(row_seeds, restore_torchsde=use_comfy_sde):
        guider.sample(x, torch.zeros_like(x), a1111_sampler, sigmas, seed=seed)
    if a1111_sampler.result is None:
        raise RuntimeError("CFGGuider.sample returned without running the A1111 sampler: a sampler_sample wrapper skipped the call")
    return a1111_sampler.result
