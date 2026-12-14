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
def comfy_sde_noise(seeds=None):
    # A1111 replaces torchsde's noise at import, ComfyUI's SDE samplers seed a CPU generator
    import torch
    import torchsde._brownian.brownian_interval

    brownian_interval = torchsde._brownian.brownian_interval
    replaced = brownian_interval._randn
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
        brownian_interval._randn = replaced


def prepare_batch_noise(latent_image, seed, seeds=None):
    import torch
    import comfy.nested_tensor
    import comfy.sample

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


def parallel_rows_calc_cond_batch(executor, model, conds, x_in, timestep, model_options):
    import collections
    import torch
    import comfy.conds
    import comfy.patcher_extension
    import comfy.samplers

    has_rows = any(isinstance(x, dict) and '_batch_row' in x for cond in conds if cond is not None for x in cond)
    if not has_rows or 'multigpu_clones' in model_options:
        return executor(model, conds, x_in, timestep, model_options)
    if any(isinstance(x, dict) and 'default' in x for cond in conds if cond is not None for x in cond):
        return executor(model, conds, x_in, timestep, model_options)

    batch_size = x_in.shape[0]
    out_conds = [None] * len(conds)
    out_counts = [None] * len(conds)
    hooked_to_run = {}

    for i, cond in enumerate(conds):
        if cond is None:
            continue
        for x in cond:
            rows = [x['_batch_row']] if '_batch_row' in x else list(range(batch_size))
            for row in rows:
                x_row = x_in[row:row + 1]
                ts_row = timestep[row:row + 1] if isinstance(timestep, torch.Tensor) and timestep.ndim >= 1 and timestep.shape[0] == batch_size else timestep
                x_slice = dict(x)
                mc = dict(x['model_conds'])
                for mk, mv in mc.items():
                    if isinstance(mv, comfy.conds.CONDRegular) and not isinstance(mv, comfy.conds.CONDConstant) and isinstance(mv.cond, torch.Tensor) and mv.cond.ndim >= 1 and mv.cond.shape[0] == batch_size and batch_size > 1:
                        mc[mk] = mv._copy_with(mv.cond[row:row + 1])
                x_slice['model_conds'] = mc
                if isinstance(x_slice.get('mask'), torch.Tensor) and x_slice['mask'].shape[0] == batch_size and batch_size > 1:
                    x_slice['mask'] = x_slice['mask'][row:row + 1]
                p_obj = comfy.samplers.get_area_and_mult(x_slice, x_row, ts_row)
                if p_obj is None:
                    continue
                if p_obj.hooks is not None:
                    model.current_patcher.prepare_hook_patches_current_keyframe(ts_row, p_obj.hooks, model_options)
                hooked_to_run.setdefault(p_obj.hooks, []).append((p_obj, i, row, ts_row))

    model.current_patcher.prepare_state(timestep, model_options)

    for hooks, to_run in hooked_to_run.items():
        _normalize_parallel_cross_attn(model, to_run)
        while len(to_run) > 0:
            first = to_run[0]
            first_shape = first[0][0].shape
            to_batch_temp = [idx for idx in range(len(to_run)) if comfy.samplers.can_concat_cond(to_run[idx][0], first[0])]
            to_batch_temp.reverse()
            to_batch = to_batch_temp[:1]

            free_memory = model.current_patcher.get_free_memory(x_in.device)
            for idx in range(1, len(to_batch_temp) + 1):
                batch_amount = to_batch_temp[:len(to_batch_temp) // idx]
                input_shape = [len(batch_amount) * first_shape[0]] + list(first_shape)[1:]
                cond_shapes = collections.defaultdict(list)
                for tt in batch_amount:
                    for k, v in to_run[tt][0].conditioning.items():
                        cond_shapes[k].append(v.size())
                if model.memory_required(input_shape, cond_shapes=cond_shapes) * 1.5 < free_memory:
                    to_batch = batch_amount
                    break

            input_x, mult, c, cond_or_uncond, uuids, area, row_indices, ts_chunks = [], [], [], [], [], [], [], []
            control, patches = None, None
            for idx in to_batch:
                p_obj, cond_idx, row, ts_row = to_run.pop(idx)
                input_x.append(p_obj.input_x)
                mult.append(p_obj.mult)
                c.append(p_obj.conditioning)
                area.append(p_obj.area)
                cond_or_uncond.append(cond_idx)
                uuids.append(p_obj.uuid)
                row_indices.append(row)
                ts_chunks.append(ts_row)
                control = p_obj.control
                patches = p_obj.patches

            batch_chunks = len(cond_or_uncond)
            cat_x = torch.cat(input_x)
            c = comfy.samplers.cond_cat(c)
            timestep_ = torch.cat(ts_chunks)

            transformer_options = model.current_patcher.apply_hooks(hooks=hooks)
            if 'transformer_options' in model_options:
                transformer_options = comfy.patcher_extension.merge_nested_dicts(transformer_options, model_options['transformer_options'], copy_dict1=False)
            if patches is not None:
                transformer_options["patches"] = comfy.patcher_extension.merge_nested_dicts(transformer_options.get("patches", {}), patches)
            transformer_options["cond_or_uncond"] = cond_or_uncond[:]
            transformer_options["uuids"] = uuids[:]
            transformer_options["sigmas"] = timestep
            c['transformer_options'] = transformer_options

            if control is not None:
                c['control'] = control.get_control(cat_x, timestep_, c, len(cond_or_uncond), transformer_options)

            if 'model_function_wrapper' in model_options:
                output = model_options['model_function_wrapper'](model.apply_model, {"input": cat_x, "timestep": timestep_, "c": c, "cond_or_uncond": cond_or_uncond}).chunk(batch_chunks)
            else:
                output = model.apply_model(cat_x, timestep_, **c).chunk(batch_chunks)

            for o in range(batch_chunks):
                cond_index = cond_or_uncond[o]
                row = row_indices[o]
                a = area[o]
                if out_conds[cond_index] is None:
                    out_conds[cond_index] = torch.zeros_like(x_in)
                    out_counts[cond_index] = torch.zeros_like(x_in)
                out_slice = out_conds[cond_index][row:row + 1]
                cts_slice = out_counts[cond_index][row:row + 1]
                if a is None:
                    out_slice += output[o] * mult[o]
                    cts_slice += mult[o]
                else:
                    dims = len(a) // 2
                    for d_i in range(dims):
                        out_slice = out_slice.narrow(d_i + 2, a[d_i + dims], a[d_i])
                        cts_slice = cts_slice.narrow(d_i + 2, a[d_i + dims], a[d_i])
                    out_slice += output[o] * mult[o]
                    cts_slice += mult[o]
            del output

    for i in range(len(out_conds)):
        if out_conds[i] is None:
            out_conds[i] = torch.zeros_like(x_in)
        else:
            out_conds[i] /= out_counts[i].clamp(min=1e-37)

    return out_conds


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
                  downscale_ratio_temporal=None, seeds=None):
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
        noise = prepare_batch_noise(latent, seed, seeds)
    if sigmas is None:
        sigmas = sampling_link.native_sigmas(unet.get_model_object("model_sampling"), scheduler, steps, denoise, sampler=sampler_name)

    if guider is None:
        guider = comfy.samplers.CFGGuider(unet)
        guider.set_conds(positive, negative)
        guider.set_cfg(cfg)
    else:
        guider = guider(unet)
    guider.model_options = comfy.model_patcher.create_model_options_clone(guider.model_options)
    comfy.patcher_extension.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.PREPARE_SAMPLING, "sampling_host",
                                                 native_prepare_sampling, guider.model_options, is_model_options=True)
    if any(isinstance(d, (list, tuple)) and len(d) > 1 and isinstance(d[1], dict) and '_batch_row' in d[1]
           for side in (positive, negative) if isinstance(side, (list, tuple)) for d in side):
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
        dynamic_vram.after_stage()
    return samples.to(device=comfy.model_management.intermediate_device(), dtype=comfy.model_management.intermediate_dtype())


Stage = collections.namedtuple("Stage", ["unet", "positive", "negative", "cfg", "sampler", "sigmas", "transform", "guider"], defaults=[None, None])


def sample_stages(stages, latent, *, seed, noise=None, denoise_mask=None, callback=None, p=None, preview=None, seeds=None):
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
        latent = sample_native(stage.unet, stage.positive, stage.negative, latent, seed=seed, seeds=seeds, sampler=stage.sampler,
                               steps=len(stage.sigmas) - 1, sigmas=stage.sigmas, cfg=stage.cfg, denoise_mask=denoise_mask,
                               noise=noise, callback=callback, preview=preview, guider=stage.guider, p=p)
        if shared.state.interrupted or shared.state.skipped:
            break
    return latent


def sample_processing(p, mode):
    import torch
    import comfy.samplers
    from modules import extra_networks, prompt_parser, sd_models, sd_samplers, sd_samplers_kdiffusion, sd_schedulers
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
            raise NotImplementedError("native sampling takes one prompt and one negative prompt per batch")
        return lora_hooks.apply_hooks_to_comfy_conds(p, *(clip.encode_from_tokens_scheduled(clip.tokenize(text)) for text in (p.prompts[0], p.negative_prompts[0])))

    if mode == "nativo":
        sampler = next((funcname.removeprefix("sample_") + ("_" + options["solver_type"] if "solver_type" in options else "")
                        for label, funcname, aliases, options in sd_samplers_kdiffusion.samplers_k_diffusion
                        if label == p.sampler_name and isinstance(funcname, str)), p.sampler_name)
        scheduler = sd_schedulers.schedulers_map[p.scheduler].name
        scheduler = {"automatic": "normal", "ddim": "ddim_uniform"}.get(scheduler, scheduler)
        sigmas = sampling_link.native_sigmas(unet.get_model_object("model_sampling"), scheduler, p.steps, denoise, sampler=sampler)
        noise = None
    else:
        a1111 = sd_samplers.create_sampler(p.sampler_name, p.sd_model)
        a1111.scheduler_name = p.scheduler
        noise = p.rng.next()
        sd_samplers_kdiffusion.sampling_prepare(unet, x=noise)
        sigmas = a1111.get_sigmas(p, p.steps)
        sampler = comfy.samplers.KSAMPLER(a1111.func, extra_options=a1111.initialize(p))

    from modules import sd_samplers_common
    ref_cfg, ref_sampler, ref_scheduler = sd_samplers_common.get_refiner_overrides(p)
    need_ckpt = p.refiner_checkpoint_info is not None and p.refiner_checkpoint_info != p.sd_model.sd_checkpoint_info
    need_stage2 = (need_ckpt or ref_cfg is not None or ref_sampler is not None or ref_scheduler is not None) and sd_samplers_common.refiner_allowed_for_pass(p)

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
                if not p.disable_extra_networks:
                    extra_networks.activate(p, p.extra_network_data)
                if mode == "nativo-ab":
                    p.setup_conds()
                p.sd_model.forge_objects = p.sd_model.forge_objects_after_applying_lora.shallow_copy()
                sampling_link.patch_unet(p, is_refiner=True, hooks=False)

            unet2 = p.sd_model.forge_objects.unet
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
                    sigmas_alt = sampling_link.native_sigmas(unet2.get_model_object("model_sampling"), sched2, p.steps, denoise, sampler=sampler2_name)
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
    samples = sample_stages(stages(), latent, seed=seed, noise=noise, denoise_mask=mask, p=p)
    vae = p.sd_model.forge_objects.vae
    images = vae_nan.decode_with_nan_fallback(vae, lambda: vae.decode(samples), label="vae").movedim(-1, 1)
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
            extra_ec = extra_args["model_options"].get("transformer_options", {}).get("easycache")
            unet_to = (
                unet_opts.setdefault("transformer_options", {})
                if unet_opts is not None and extra_ec is not None
                else (unet_opts.get("transformer_options") if unet_opts is not None else None)
            )
            has_prev_ec = unet_to is not None and "easycache" in unet_to
            prev_ec = unet_to.get("easycache") if unet_to is not None else None
            if unet_to is not None and extra_ec is not None:
                unet_to["easycache"] = extra_ec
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
                if unet_to is not None and extra_ec is not None:
                    if has_prev_ec:
                        unet_to["easycache"] = prev_ec
                    else:
                        unet_to.pop("easycache", None)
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

    if sigmas.shape[-1] == 0:
        return sampler.func(sampler.model_wrap_cfg, x, extra_args=sampler.sampler_extra_args, disable=False, callback=sampler.callback_state, **kwargs)
    a1111_sampler = a1111_sampler_class()(sampler, kwargs)
    a1111_guider(unet).sample(x, torch.zeros_like(x), a1111_sampler, sigmas, seed=seed)
    if a1111_sampler.result is None:
        raise RuntimeError("CFGGuider.sample returned without running the A1111 sampler: a sampler_sample wrapper skipped the call")
    return a1111_sampler.result
