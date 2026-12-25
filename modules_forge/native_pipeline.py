def applies(sd_model):
    family = getattr(sd_model, 'family', None)
    return family is not None and family.sampling_mode == 'native'


def label(family):
    return family.label or family.name


def notice(p, text):
    shown = getattr(p, 'native_notices', None)
    if shown is None:
        shown = p.native_notices = set()
    if text not in shown:
        shown.add(text)
        print(f'Notice: {text}')


def pending(step):
    raise NotImplementedError(f'native pipeline not implemented yet for {step}')


def audio_latent_recipe(family):
    from modules_forge import family_hints

    if getattr(family, 'kind', None) != 'audio':
        return None
    return next((name for name in family.recipes or () if family_hints.RECIPES.get(name, {}).get('applies_to') == 'audio_latent'), None)


def stop_audio(family, txt2img=False):
    # img2img and inpaint of an audio family stop here, txt2img when the family has no recipe for its empty latent, before
    # the text encoder and the VAE run
    if getattr(family, 'kind', None) == 'audio' and not (txt2img and audio_latent_recipe(family) is not None):
        pending(f'audio models ({label(family)}, {family.cls})')


def sampler_name(sampler):
    from modules import sd_samplers, sd_samplers_kdiffusion
    from modules_forge import sampling_host

    name = next((funcname.removeprefix("sample_") + ("_" + options["solver_type"] if "solver_type" in options else "")
                 for title, funcname, aliases, options in sd_samplers_kdiffusion.samplers_k_diffusion
                 if title == sampler and isinstance(funcname, str)), None)
    if name is not None:
        return name
    config = sd_samplers.all_samplers_map.get(sampler)
    names = [sampler, *(config.aliases if config is not None else []), sampler.lower().replace(' ', '_')]
    return next((x for x in names if x in sampling_host.native_sampler_names()), sampler)


def scheduler_name(scheduler):
    from modules import sd_schedulers

    name = sd_schedulers.schedulers_map[scheduler].name
    return {"automatic": "normal", "ddim": "ddim_uniform"}.get(name, name)


def samplers():
    from modules import sd_samplers, sd_samplers_timesteps
    from modules_forge import sampling_host

    timesteps = {x.name for x in sd_samplers_timesteps.samplers_data_timesteps}
    return [x.name for x in sd_samplers.all_samplers if x.name not in timesteps and sampler_name(x.name) in sampling_host.native_sampler_names()]


def flow_match_available(family):
    from modules.sd_schedulers import flow_match_compatible
    from modules_forge import family_controls

    compatible = getattr(family, 'flow_match', None)
    if compatible is not None:
        return compatible
    model_type = getattr(family, 'model_type', None)
    if model_type is not None:
        return model_type in ('FLOW', 'FLUX')
    inferred = family_controls._infer_native_class_sampling(getattr(family, 'cls', None))
    return inferred is None or flow_match_compatible(inferred)


def schedulers(family=None):
    import comfy.samplers
    from modules import sd_schedulers

    # Flux2 depends on the pixel grid, which an audio-only request lacks.
    spatial = getattr(family, 'kind', None) != 'audio'
    flow_match = flow_match_available(family)
    return [x.label for x in sd_schedulers.schedulers
            if scheduler_name(x.name) in comfy.samplers.SCHEDULER_HANDLERS
            or (x.name == 'flow_match' and flow_match) or (x.name == 'flux2' and spatial)]


def check(family, sampler, scheduler):
    from modules import sd_schedulers

    if sampler not in samplers():
        raise ValueError(f'Sampler {sampler} is not available for {label(family)}: native sampling takes the ComfyUI samplers')
    known = sd_schedulers.schedulers_map.get(scheduler)
    if known is None or known.label not in schedulers(family):
        if known is not None and known.name == 'flux2':
            raise ValueError(f'Schedule type Flux2 is not available for {label(family)}: it needs spatial dimensions')
        if known is not None and known.name == 'flow_match':
            raise ValueError(f'Schedule type FlowMatch is not available for {label(family)}: it requires a standard discrete Flow or Flux predictor')
        raise ValueError(f'Schedule type {scheduler} is not available for {label(family)}: native sampling takes the ComfyUI schedulers')


def resolution_mu(spec, width, height):
    return spec['mu_min'] + (spec['mu_max'] - spec['mu_min']) * (width * height / 256 - spec['x1']) / (spec['x2'] - spec['x1'])


_UNSET = object()
_KLEIN_REFERENCE_MAX_SIDE = 4096
_INIT_REFERENCE_OPTIONS = {
    'QwenImage21': ('qwen21_do_reference', False, 'QwenImage21 input reference'),
    'Krea2': ('krea2_do_reference', False, 'Krea 2 input reference'),
    'MOSSImage': ('moss_do_reference', 'Disable', 'MOSS reference method'),
}


def shift(p, family, unet, variant=None, silent=False, silent_notices=False):
    import comfy.model_sampling
    from modules_forge import family_controls
    from modules_forge.comfy_recipes import model_advanced

    value, base = getattr(p, 'shift', None), unet.get_model_object('model_sampling')
    spec, wanted = family_controls.mu_default(family, variant), getattr(p, 'mu_by_resolution', None)
    quiet_notices = silent or silent_notices
    if wanted and spec is None:
        if not quiet_notices:
            notice(p, f'{label(family)} takes no mu by resolution with this model: mu_by_resolution does not apply')
    elif spec is not None and wanted is not False:
        mu = resolution_mu(spec, p.width, p.height)
        if not quiet_notices and value is not None and value not in (mu, getattr(base, 'shift', None)):
            notice(p, f'{label(family)} takes its mu from the image size, {mu:g} at {p.width}x{p.height}: the shift {value} does not apply')
        value = mu
    if value is None or value == getattr(base, 'shift', None):
        return unet
    if isinstance(base, comfy.model_sampling.ModelSamplingFlux):
        if not silent:
            p.extra_generation_params['Mu'] = value
        return model_advanced.model_sampling_flux(unet, value, value, p.width, p.height)
    if getattr(base, 'audio_shift', None) is not None:
        if not silent:
            p.extra_generation_params['Shift'] = value
        return call('shift_av', recipe('shift_av'), unet, value, base.audio_shift)
    if family_controls.shift_label(base) is not None:
        if not silent:
            p.extra_generation_params['Shift'] = value
        return model_advanced.model_sampling_sd3(unet, value, multiplier=base.multiplier)
    if not quiet_notices:
        notice(p, f'{label(family)} takes no shift: {value} does not apply')
    return unet


from collections import OrderedDict
import math
import threading

_NATIVE_COND_CACHE_MAX = 16
_NATIVE_COND_CACHE: "OrderedDict[tuple, list]" = OrderedDict()
_NATIVE_COND_CACHE_LOCK = threading.Lock()
_PREVIEW_FACTOR_CACHE: dict[tuple, tuple] = {}
_PREVIEW_STREAMS: dict[int, object] = {}


def clear_cond_cache():
    with _NATIVE_COND_CACHE_LOCK:
        _NATIVE_COND_CACHE.clear()
    try:
        from modules_forge import clip_cache
        clip_cache.clear()
    except Exception:
        pass


def _prompt_has_schedule(route: str, text: str) -> bool:
    from modules import prompt_parser

    if route != 'weighted' or not text or '[' not in text:
        return False
    try:
        tree = prompt_parser.schedule_parser.parse(text)
    except Exception:
        return (
            prompt_parser.get_learned_conditioning_prompt_schedules([text], 10) != [[[10, text]]]
            or prompt_parser.get_learned_conditioning_prompt_schedules([text], 20) != [[[20, text]]]
        )
    return any(sub.data in ('scheduled', 'alternate') for sub in tree.iter_subtrees())


def _clone_scheduled(scheduled):
    return [
        [
            [(end, [[cond, dict(extra)] for cond, extra in entries]) for end, entries in part]
            for part in branch
        ]
        for branch in scheduled
    ]


def _freeze_cache_value(val):
    if isinstance(val, (str, int, float, bool, type(None), bytes)):
        return val
    if isinstance(val, (list, tuple)):
        return tuple(_freeze_cache_value(x) for x in val)
    if isinstance(val, dict):
        return tuple(sorted((str(k), _freeze_cache_value(v)) for k, v in val.items()))
    if isinstance(val, (set, frozenset)):
        return tuple(sorted(_freeze_cache_value(x) for x in val))
    return repr(val)


def _extra_network_signature(p):
    is_hr = bool(getattr(p, 'is_hr_pass', False))
    ref_active = bool(getattr(p, '_refiner_lora_active', False))
    data = getattr(p, 'hr_extra_network_data', None) if is_hr else getattr(p, 'extra_network_data', None)
    if not data and not ref_active:
        return ()
    sig = [('__refiner__', ref_active)]
    for k in sorted((data or {}).keys()):
        items = data[k] or ()
        sig.append((
            k,
            tuple(
                (
                    _freeze_cache_value(getattr(it, 'positional', ())),
                    _freeze_cache_value(getattr(it, 'named', None) or {}),
                )
                for it in items
            ),
        ))
    return tuple(sig)


def _edit_latents_equal(a, b) -> bool:
    import torch

    if not a and not b:
        return True
    if not a or not b or len(a) != len(b):
        return False
    for ta, tb in zip(a, b):
        if ta is tb:
            continue
        if not (isinstance(ta, torch.Tensor) and isinstance(tb, torch.Tensor)):
            return False
        if ta.shape != tb.shape or ta.dtype != tb.dtype or ta.device != tb.device:
            return False
        if not bool(torch.equal(ta, tb)):
            return False
    return True


def _can_skip_uncond_at_cfg1(p, family, cfg, unet=None, *, is_hr: bool = False) -> bool:
    from modules import script_callbacks, scripts, sd_samplers_common

    if cfg is None:
        return False
    try:
        if not math.isclose(float(cfg), 1.0):
            return False
    except (TypeError, ValueError):
        return False
    if getattr(family, 'kind', None) != 'image':
        return False
    if getattr(family, 'guider', None) is not None:
        return False
    if active(p, family, 'guider') or active(p, family, 'cfg'):
        return False
    for name, _, _ in active(p, family, 'model'):
        lname = str(name).lower()
        if any(tok in lname for tok in ('pag', 'sag', 'slg', 'cfg', 'perp', 'guidance', 'freestyle', 'nag', 'apg')):
            return False
    ref_cfg, _, _ = sd_samplers_common.get_refiner_overrides(p)
    if ref_cfg is not None and not math.isclose(float(ref_cfg), 1.0):
        return False
    if unet is None:
        unet = getattr(getattr(getattr(p, 'sd_model', None), 'forge_objects', None), 'unet', None)
    mopts = getattr(unet, 'model_options', None) if unet is not None else None
    if isinstance(mopts, dict):
        if mopts.get('disable_cfg1_optimization'):
            return False
        for key in ('sampler_cfg_function', 'sampler_pre_cfg_function', 'sampler_post_cfg_function', 'conditioning_modifiers'):
            if mopts.get(key):
                return False
    cb_map = getattr(script_callbacks, 'callback_map', None) or {}
    if cb_map.get('callbacks_cfg_denoiser') or cb_map.get('callbacks_after_cfg'):
        return False
    runner = getattr(p, 'scripts', None)
    if runner is not None:
        s_args = getattr(p, 'script_args', None) or ()
        candidates = list(getattr(runner, 'alwayson_scripts', None) or ()) + list(getattr(runner, 'scripts', None) or ())
        for sc in candidates:
            cls_name = type(sc).__name__.lower()
            mod_name = getattr(type(sc), '__module__', '').lower()
            needs_guard = any(
                tok in cls_name or tok in mod_name
                for tok in ('cfg', 'guidance', 'pag', 'sag', 'slg', 'perp', 'reference', 'controlnet', 'mahiro', 'apg', 'nag', 'dynthres', 'classic_unet')
            )
            if not needs_guard:
                fn = getattr(type(sc), 'process_before_every_sampling', None)
                base_fn = getattr(scripts.Script, 'process_before_every_sampling', None)
                needs_guard = fn is not None and fn is not base_fn
            if not needs_guard:
                continue
            a_from = getattr(sc, 'args_from', None)
            a_to = getattr(sc, 'args_to', None)
            if isinstance(a_from, int) and isinstance(a_to, int) and a_from < a_to and s_args:
                slice_args = s_args[a_from:a_to]
                if any(
                    (isinstance(v, bool) and v)
                    or getattr(v, 'enabled', False)
                    or (isinstance(v, dict) and v.get('enabled'))
                    for v in slice_args
                ):
                    return False
            elif a_from is None or a_to is None:
                return False
    return True


def conds(p, clip, prompt, negative, steps, variant=None, seed=None, on_seconds=None, cfg=None, unet=None):
    from modules import shared
    from modules_forge import dynamic_vram, forge_memory, prompt_route

    family = p.sd_model.family
    route = prompt_route.route(p.sd_model)
    p.extra_generation_params['Text route'] = route
    zero = getattr(family, 'negative_cond', None) == 'zero'
    old = shared.opts.use_old_scheduling
    if family.kind == 'audio':
        one_text(family, route, prompt, None if zero else negative, steps, old)
    for text in prompt_route.notices(route, label(family), prompt, '' if zero else negative):
        notice(p, text)
    if zero and negative.strip():
        notice(p, f'{label(family)} takes the zeroed prompt as its negative: the negative prompt is ignored')
        no_effect(p, 'Negative prompt')
    edit_family = getattr(family, 'cls', None) in ('Flux2', 'Anima')
    edit_latents = getattr(p, '_edit_reference_latents', None)
    if edit_family and edit_latents is None:
        edit_latents = edit_references(p, family, clip, init=getattr(p, 'init_latent', None))
    encoder = None
    if not edit_family:
        encoder = _UNSET if getattr(p, 'is_hr_pass', False) else getattr(p, '_reference_encoder', _UNSET)
        if encoder is _UNSET:
            encoder = references(p, family)
    encoder = encoder or audio_encoder(p, family, variant, seed=seed, on_seconds=on_seconds)
    vid_encoder = video(p, family)
    img_rec = image_recipe(p, family)
    pos_dual, neg_dual = dual_encoder(p, family, getattr(p.sd_model, 'forge_objects', None), base_encoder=encoder)

    skip_neg_cfg1 = (
        not zero
        and cfg is not None
        and encoder is None
        and vid_encoder is None
        and img_rec is None
        and neg_dual is None
        and _can_skip_uncond_at_cfg1(p, family, cfg, unet=unet, is_hr=bool(getattr(p, 'is_hr_pass', False)))
    )
    use_zero_neg = zero or skip_neg_cfg1

    can_cache = (
        bool(getattr(shared.opts, 'persistent_cond_cache', True))
        and family.kind == 'image'
        and not edit_latents
        and encoder is None
        and vid_encoder is None
        and img_rec is None
        and pos_dual is None
        and neg_dual is None
        and on_seconds is None
    )
    cache_key = None
    if can_cache:
        has_sched = _prompt_has_schedule(route, prompt) or (not use_zero_neg and _prompt_has_schedule(route, negative))
        clip_patcher = getattr(clip, 'patcher', None)
        cache_key = (
            id(clip),
            getattr(p.sd_model, 'filename', None),
            getattr(clip_patcher, 'patches_uuid', None),
            getattr(p.sd_model, 'current_lora_hash', None),
            id(getattr(clip, 'cond_stage_model', None)),
            _extra_network_signature(p),
            getattr(shared.opts, 'CLIP_stop_at_last_layers', 1),
            getattr(shared.opts, 'emphasis', 'Original'),
            getattr(shared.opts, 'use_old_emphasis_implementation', False),
            getattr(family, 'cls', None),
            variant,
            route,
            prompt,
            None if use_zero_neg else negative,
            steps if has_sched else None,
            old if has_sched else None,
        )
        with _NATIVE_COND_CACHE_LOCK:
            cached = _NATIVE_COND_CACHE.get(cache_key)
            if cached is not None:
                _NATIVE_COND_CACHE.move_to_end(cache_key)
                scheduled = _clone_scheduled(cached)
                if any(len(x) > 1 for x in scheduled[0] + scheduled[1]):
                    p.extra_generation_params['Prompt editing'] = 'sigma'
                return scheduled

    try:
        with forge_memory.match_inference_mode(clip):
            positive = prompt_route.encode_prompt(clip, route, prompt, steps, old, pos_dual or vid_encoder or img_rec or encoder)
            scheduled = [positive, [zeroed(positive, steps) if use_zero_neg else prompt_route.encode_schedule(clip, route, negative, steps, old, neg_dual or encoder)]]
    finally:
        dynamic_vram.after_stage()
    if edit_latents:
        from node_helpers import conditioning_set_values

        # Both CFG branches and every prompt schedule use the same ordered reference latents.
        for part in scheduled[0] + scheduled[1]:
            part[:] = [(end, conditioning_set_values(entries, {'reference_latents': edit_latents}, append=True))
                       for end, entries in part]
    if can_cache and cache_key is not None:
        with _NATIVE_COND_CACHE_LOCK:
            _NATIVE_COND_CACHE[cache_key] = _clone_scheduled(scheduled)
            _NATIVE_COND_CACHE.move_to_end(cache_key)
            while len(_NATIVE_COND_CACHE) > _NATIVE_COND_CACHE_MAX:
                _NATIVE_COND_CACHE.popitem(last=False)
    if any(len(x) > 1 for x in scheduled[0] + scheduled[1]):
        p.extra_generation_params['Prompt editing'] = 'sigma'
    return scheduled


def one_text(family, route, prompt, negative, steps, old):
    from modules_forge import prompt_route

    # an audio family encodes the prompt as one text, so prompt editing and AND stop before the text encoder runs. BREAK
    # stays in the text
    if any(len(prompt_route.schedule(route, text, steps, old)) > 1 for text in (prompt, negative) if text is not None):
        raise ValueError(f'{label(family)} takes no prompt editing: the prompt or the negative prompt changes during sampling')
    parts = prompt_route.subprompts(prompt)
    if parts is not None and sum(weight for _, weight in parts) > 0:
        raise ValueError(f'{label(family)} takes no AND: the prompt splits into {len(parts)} parts, write and in lower case to keep the word')


def zeroed(positive, steps):
    from modules_forge import prompt_route
    from modules_forge.comfy_recipes import audio

    # ConditioningZeroOut of the encoded prompt, as one schedule
    return [(steps, audio.zero_out(prompt_route.flat(positive)))]


def no_effect(p, name):
    skipped = [x for x in (p.extra_generation_params.get('No effect on this family') or '').split(', ') if x]
    p.extra_generation_params['No effect on this family'] = ', '.join(dict.fromkeys(skipped + [name]))


_SEAMLESS_CLS_CACHE = {}


def _dm_supports_seamless_tiling(dm):
    import inspect

    if dm is None:
        return False
    cls = type(dm)
    cached = _SEAMLESS_CLS_CACHE.get(cls)
    if cached is not None:
        return cached
    supported = False
    for base in cls.__mro__:
        for val in vars(base).values():
            fn = val.__func__ if isinstance(val, (classmethod, staticmethod)) else val
            fn = inspect.unwrap(fn) if callable(fn) else fn
            code = getattr(fn, '__code__', None)
            if code is not None and 'seamless_tiling' in code.co_consts:
                supported = True
                break
        if supported:
            break
    _SEAMLESS_CLS_CACHE[cls] = supported
    return supported


def supports_tiling(family, unet):
    if getattr(family, 'kind', None) not in ('image', 'video', 'av'):
        return False
    if getattr(family, 'arch', None) == 'unet':
        return True
    return _dm_supports_seamless_tiling(getattr(getattr(unet, 'model', None), 'diffusion_model', None))


def apply_unet_tiling(unet, enabled):
    if not enabled or not _dm_supports_seamless_tiling(getattr(getattr(unet, 'model', None), 'diffusion_model', None)):
        return unet
    m = unet.clone()
    m.model_options.setdefault('transformer_options', {})['seamless_tiling'] = (True, True)
    return m


def apply_vae_tiling(vae, enabled):
    if not enabled or vae is None or not hasattr(vae, 'clone'):
        return vae
    tiled = vae.clone()
    tiled.seamless_tiling = (True, True)
    return tiled


def latent_frames(family, frames):
    rule = family.frames_rule
    if not frames or rule is None:
        return 1
    step, offset, ratio = rule['step'], rule['offset'], family.latent['temporal']
    return (frames - offset) // step * ((step - 1) // ratio + 1) + (offset - 1) // ratio + 1


def fit(p, family):
    multiple = family.size_multiple or 1
    width, height = (-(-side // multiple) * multiple for side in (p.width, p.height))
    if (width, height) != (p.width, p.height):
        notice(p, f'{label(family)} uses sides that are multiples of {multiple}: {p.width}x{p.height} runs as {width}x{height}')
        p.width, p.height = width, height
    rule, frames = family.frames_rule, getattr(p, 'frames', None)
    # one frame is a still image, the EmptyLatentImage of the pin
    if not frames or frames == 1 or rule is None:
        return width, height, None
    aligned = max(frames, rule['offset'])
    aligned += -(aligned - rule['offset']) % rule['step']
    if aligned != frames:
        notice(p, f"{label(family)} makes {rule['step']}k+{rule['offset']} frames: {frames} frames run as {aligned}")
        p.frames = aligned
    return width, height, aligned


def limit_batch(p):
    family = p.sd_model.family if applies(p.sd_model) else None
    limit = getattr(family, 'max_batch', None)
    if limit and len(getattr(p, 'init_images', None) or []) > limit:
        raise ValueError(f'{label(family)} takes a batch size of at most {limit}: {len(p.init_images)} init images with batch size {p.batch_size} do not fit in one batch')
    if not limit or p.batch_size <= limit:
        return
    size = next(n for n in range(limit, 0, -1) if p.batch_size % n == 0)
    count = p.n_iter * (p.batch_size // size)
    notice(p, f'{label(family)} takes a batch size of at most {limit}: batch size {p.batch_size} with batch count {p.n_iter} runs as batch size {size} with batch count {count}')
    p.batch_size, p.n_iter = size, count


def empty_latent(family, batch_size, width, height, frames=None):
    import torch

    latent = family.latent
    stop_audio(family)
    if latent['dimensions'] not in (2, 3):
        pending(f"{latent['dimensions']}D latents ({label(family)})")
    ratio = latent['spatial']
    time = [latent_frames(family, frames)] if latent['dimensions'] == 3 else []
    return torch.zeros([batch_size, latent['channels'], *time, height // ratio, width // ratio])


def audio_seconds(p, family, variant, default=True):
    from modules_forge import family_controls

    # a duration in the request wins over the duration of the family defaults
    seconds = getattr(p, 'duration', None)
    if seconds is None and default:
        seconds = family_controls.family_defaults(family, variant).get('duration')
    if seconds is not None and not seconds > 0:
        raise ValueError(f'{label(family)}: duration takes a number of seconds above 0, not {seconds!r}')
    return seconds


def audio_latent(p, family, variant, batch_size=None, group_seconds=_UNSET):
    # the empty latent node of the family: the duration in seconds and the batch size, no width or height. The seconds an
    # audio encode recipe returned take the place of the duration, unless the request gives the recipe its seconds
    name = audio_latent_recipe(family)
    picked = chosen(p, family)
    if name in picked and picked[name] is None:
        raise ValueError(f'recipe {name}: builds the latent of {label(family)}, it cannot be turned off')
    args = picked.get(name) or {}
    seconds = audio_seconds(p, family, variant, 'seconds' not in args)
    resolved_group = getattr(p, 'native_seconds', None) if group_seconds is _UNSET else group_seconds
    if resolved_group is not None and 'seconds' not in args:
        seconds = resolved_group
    fixed = {'batch_size': p.batch_size if batch_size is None else batch_size, **({} if seconds is None else {'seconds': seconds})}
    kwargs = keywords(name, fixed, args)
    # the seconds of the latent, for the conditioning recipes that take them
    p.native_duration = kwargs.get('seconds')
    return call(name, recipe(name), **kwargs)


def encode(vae, pixels):
    import torch
    from modules import sd_vae
    from modules_forge import dynamic_vram, forge_memory

    if getattr(vae, 'first_stage_model', None) is not None:
        sd_vae.apply_vae_reflective_padding(vae)
    pixels_bhwc = pixels.movedim(1, -1)
    if pixels_bhwc.device.type == 'cpu' and pixels_bhwc.dtype != torch.float32:
        pixels_bhwc = pixels_bhwc.to(dtype=torch.float32)
    pixels_bhwc = pixels_bhwc.contiguous()
    can_batch = getattr(vae, 'latent_dim', None) == 2 or bool(getattr(vae, 'not_video', False))
    try:
        with forge_memory.match_inference_mode(vae):
            if not can_batch and pixels_bhwc.shape[0] > 1:
                return torch.cat([vae.encode(pixels_bhwc[i:i + 1]) for i in range(pixels_bhwc.shape[0])])
            return vae.encode(pixels_bhwc)
    finally:
        dynamic_vram.after_stage()


def noise_mask(mask):
    import numpy
    import torch

    # LoadImageMask and SetLatentNoiseMask of the pin: the sampler scales it to the latent with comfy.utils.reshape_mask
    return torch.from_numpy(numpy.array(mask.convert('L'), dtype=numpy.float32) / 255.0).reshape(-1, 1, mask.height, mask.width)


def init_latent(p, pixels, mask=None):
    import torch
    import comfy.utils

    p.native_inpaint_cond = None
    stop_audio(p.sd_model.family)
    tiling = bool(getattr(p, 'tiling', False)) and supports_tiling(p.sd_model.family, p.sd_model.forge_objects.unet)
    vae = apply_vae_tiling(p.sd_model.forge_objects.vae, tiling)
    latent = encode(vae, pixels)
    p._klein_init_reference = None
    p._init_reference = None
    family = p.sd_model.family
    if init_reference_option(family) not in (None, False, 'Disable'):
        # Retain the first input before latent resizing or scripts can change the sampling latent.
        first = pixels[:1].movedim(1, -1).to(device='cpu', dtype=torch.float32).clone()
        p._init_reference = (first, latent[:1].clone())
    if getattr(family, 'cls', None) == 'Flux2' and 'reference_latent' in family.recipes:
        from modules import shared

        args = chosen(p, family).get('reference_latent')
        if args is not None and getattr(shared.opts, 'klein_do_reference', True) and edit_reference_family(family, p.sd_model.forge_objects.clip):
            reference = klein_reference_pixels(pixels[:1], **args)
            if reference.shape[-2:] != pixels.shape[-2:]:
                p._klein_init_reference = encode(vae, reference)
            elif p.resize_mode == 3:
                p._klein_init_reference = latent[:1].clone()
    if getattr(family, 'cls', None) == 'FluxInpaint' and mask is not None:
        mask_t = noise_mask(mask)
        mask_px = torch.nn.functional.interpolate(mask_t, size=(pixels.shape[2], pixels.shape[3]), mode='bilinear')
        x = (pixels.shape[2] // 8) * 8
        y = (pixels.shape[3] // 8) * 8
        masked_px = pixels[:, :3].to(device='cpu', dtype=torch.float32).clone()
        if masked_px.shape[2] != x or masked_px.shape[3] != y:
            x_offset = (masked_px.shape[2] - x) // 2
            y_offset = (masked_px.shape[3] - y) // 2
            masked_px = masked_px[:, :, x_offset:x_offset + x, y_offset:y_offset + y]
            mask_px = mask_px[:, :, x_offset:x_offset + x, y_offset:y_offset + y]
        keep = 1.0 - mask_px.round()
        masked_px = (masked_px - 0.5) * keep + 0.5
        concat_latent = encode(vae, masked_px)
        p.native_inpaint_cond = {'concat_latent_image': concat_latent, 'concat_mask': mask_px}
    if p.resize_mode == 3:
        ratio = p.sd_model.family.latent['spatial']
        latent = comfy.utils.common_upscale(latent, p.width // ratio, p.height // ratio, 'bilinear', 'disabled')
    if mask is not None and p.inpainting_fill in (2, 3):
        notice(p, f'{label(p.sd_model.family)} keeps the original masked content: latent noise and latent nothing do not apply')
    p.denoise_mask = None if mask is None else noise_mask(mask)
    return latent


def upscale(p, family, vae, latent, firstpass_image=None):
    import numpy
    import torch
    import comfy.utils
    from PIL import Image
    from modules import images as image_utils, shared
    from modules.processing import opt_f, save_before_highres_fix

    multiple, ratio = family.size_multiple or 1, family.latent['spatial']
    width, height = (-(-side // multiple) * multiple for side in (p.hr_upscale_to_x, p.hr_upscale_to_y))
    if (width, height) != (p.hr_upscale_to_x, p.hr_upscale_to_y):
        notice(p, f'{label(family)} uses sides that are multiples of {multiple}: the hires pass at {p.hr_upscale_to_x}x{p.hr_upscale_to_y} runs as {width}x{height}')
        p.hr_upscale_to_x, p.hr_upscale_to_y = width, height
    mode = p.latent_scale_mode
    # A gallery upscale can pass an already encoded first image, even in latent mode.
    save_first = (
        shared.opts.save_images_before_highres_fix and family.kind == 'image'
        and firstpass_image is None and getattr(p, 'firstpass_image', None) is None
        and p.save_samples()
    )
    if mode is None and not save_first and firstpass_image is None:
        from modules import upscaler_utils

        exact_parity = bool(getattr(shared.opts, 'batch_seed_exact_parity', True))
        decoded = _decode_rows(vae, latent, exact_parity=exact_parity)
        rgb_t = images(p, decoded)
        del decoded
        use_tensor_path = rgb_t.device.type != 'cpu' or upscaler_utils.is_spandrel_tensor_upscaler(p.hr_upscaler)
        upscaled_t = upscaler_utils.upscale_tensor_rgb(rgb_t, width, height, upscaler_name=p.hr_upscaler) if use_tensor_path else None
        if upscaled_t is not None:
            del rgb_t
            latent = encode(vae, upscaled_t)
            del upscaled_t
        else:
            pixels_u8 = rgb_t.mul(255.0).clamp_(0.0, 255.0).to(dtype=torch.uint8).movedim(1, -1).cpu().numpy()
            del rgb_t
            src_images = [Image.fromarray(x) for x in pixels_u8]
            del pixels_u8
            with upscaler_utils.upscaler_session():
                resized = [image_utils.resize_image(0, x, width, height, upscaler_name=p.hr_upscaler) for x in src_images]
            batch_u8 = numpy.stack([numpy.array(x if x.mode == 'RGB' else x.convert('RGB')) for x in resized], axis=0)
            enc_dev = 'cpu' if getattr(getattr(vae, 'first_stage_model', None), 'comfy_has_chunked_io', False) else shared.device
            batch_t = torch.from_numpy(batch_u8).to(device=enc_dev).permute(0, 3, 1, 2).float().div_(255.0)
            latent = encode(vae, batch_t)
            del batch_t, batch_u8
    else:
        if mode is None or save_first:
            if firstpass_image is not None:
                src_images = [firstpass_image.convert('RGB')]
            else:
                exact_parity = bool(getattr(shared.opts, 'batch_seed_exact_parity', True))
                decoded = _decode_rows(vae, latent, exact_parity=exact_parity)
                pixels = images(p, decoded).movedim(1, -1).cpu().numpy()
                src_images = [Image.fromarray(numpy.clip(255. * x, 0, 255).astype(numpy.uint8)) for x in pixels]
                del decoded, pixels
            if save_first:
                for i, image in enumerate(src_images):
                    save_before_highres_fix(p, image, i, p.seeds[i], p.prompts[i])
        if mode is None:
            from modules import upscaler_utils

            with upscaler_utils.upscaler_session():
                resized = [image_utils.resize_image(0, x, width, height, upscaler_name=p.hr_upscaler) for x in src_images]
            latent = encode(vae, torch.from_numpy(numpy.array([numpy.moveaxis(numpy.array(x.convert('RGB')).astype(numpy.float32) / 255.0, 2, 0) for x in resized])))
        elif mode['antialias']:
            flat = latent.squeeze(2) if latent.ndim == 5 else latent
            flat = torch.nn.functional.interpolate(flat, size=(height // ratio, width // ratio), mode=mode['mode'], antialias=True)
            latent = flat.unsqueeze(2) if latent.ndim == 5 else flat
        else:
            latent = comfy.utils.common_upscale(latent, width // ratio, height // ratio, mode['mode'], 'disabled')
    x, y = (t * opt_f // ratio for t in (p.truncate_x, p.truncate_y))
    return latent[..., y // 2:latent.shape[-2] - (y + 1) // 2, x // 2:latent.shape[-1] - (x + 1) // 2]


def decode_tiled(vae, latent, tile_size=512, overlap=64, temporal_size=64, temporal_overlap=8):
    # VAEDecodeTiled.decode of nodes.py in the pin, with the node defaults
    if tile_size < overlap * 4:
        overlap = tile_size // 4
    if temporal_size < temporal_overlap * 2:
        temporal_overlap = temporal_overlap // 2
    temporal_compression = vae.temporal_compression_decode()
    if temporal_compression is not None:
        temporal_size = max(2, temporal_size // temporal_compression)
        temporal_overlap = max(1, min(temporal_size // 2, temporal_overlap // temporal_compression))
    else:
        temporal_size = temporal_overlap = None
    compression = vae.spacial_compression_decode()
    return vae.decode_tiled(latent, tile_x=tile_size // compression, tile_y=tile_size // compression, overlap=overlap // compression, tile_t=temporal_size, overlap_t=temporal_overlap)


def _decode_impl(vae, samples, tiled=None, exact_parity=False):
    import torch
    from modules import sd_vae
    from modules_forge import dynamic_vram, forge_memory, vae_nan, vae_strips

    if getattr(vae, 'first_stage_model', None) is not None:
        sd_vae.apply_vae_reflective_padding(vae)
    latent = samples.unbind()[0] if samples.is_nested else samples

    def _decode_one(chunk):
        if tiled is not None and chunk.ndim == 5 and chunk.shape[2] > 1:
            return decode_tiled(vae, chunk, **tiled)
        if forge_memory.VAE_ALWAYS_TILED and chunk.ndim == 4:
            if vae_strips.strip_decode_mode() != "Disabled" and vae_strips.supports_strip_decode(vae):
                return vae_strips.decode_with_strips_or_tiled(
                    vae,
                    chunk,
                    tile_x=forge_memory.VAE_DECODE_TILE_SIZE_X,
                    tile_y=forge_memory.VAE_DECODE_TILE_SIZE_Y,
                )
            return vae.decode_tiled(
                chunk,
                tile_x=forge_memory.VAE_DECODE_TILE_SIZE_X,
                tile_y=forge_memory.VAE_DECODE_TILE_SIZE_Y,
            )
        return vae.decode(chunk)

    try:
        if exact_parity and not getattr(samples, 'is_nested', False) and latent.shape[0] > 1:
            decode_fn = lambda: torch.cat([_decode_one(latent[i:i + 1]) for i in range(latent.shape[0])], dim=0)
        else:
            decode_fn = lambda: _decode_one(latent)
        with forge_memory.match_inference_mode(vae):
            return vae_nan.decode_with_nan_fallback(vae, decode_fn, label="vae")
    finally:
        dynamic_vram.after_stage()


def decode(vae, samples, tiled=None):
    return _decode_impl(vae, samples, tiled=tiled, exact_parity=False)


_DEFAULT_DECODE = decode


def _decode_rows(vae, samples, tiled=None, exact_parity=False):
    import torch

    if exact_parity and not getattr(samples, 'is_nested', False) and samples.shape[0] > 1:
        if decode is _DEFAULT_DECODE:
            return _decode_impl(vae, samples, tiled=tiled, exact_parity=True)
        return torch.cat(
            [decode(vae, samples[i:i + 1]) if tiled is None else decode(vae, samples[i:i + 1], tiled) for i in range(samples.shape[0])],
            dim=0,
        )
    return decode(vae, samples) if tiled is None else decode(vae, samples, tiled)


def decode_audio(p, family, objects, samples):
    p.native_audio, vae = [], getattr(objects, 'audio_vae', None)
    if 'audio_vae' not in (family.roles or {}) or vae is None or not samples.is_nested or len(samples.unbind()) < 2:
        return
    run_audio_decode(p, family, vae, samples)


def run_audio_decode(p, family, vae, samples):
    from modules_forge import dynamic_vram, forge_memory, vae_nan
    from modules_forge.comfy_recipes import audio

    function = audio.vae_decode_audio if family.audio_decode is None else recipe(family.audio_decode)
    if function is None:
        raise ValueError(f'{label(family)} decodes its audio with its {family.audio_decode} recipe, not available yet')
    if isinstance(samples, list):
        waveforms = []
        sample_rate = None
        try:
            with forge_memory.match_inference_mode(vae):
                for group_samples in samples:
                    out = vae_nan.decode_with_nan_fallback(
                        vae,
                        lambda gs=group_samples: function(audio_vae=vae, samples={'samples': gs}),
                        label="audio vae",
                    )
                    waveforms.extend(x.float().cpu() for x in out['waveform'])
                    sample_rate = out['sample_rate']
        finally:
            dynamic_vram.after_stage()
        p.native_audio, p.native_sample_rate = waveforms, sample_rate
        return
    try:
        with forge_memory.match_inference_mode(vae):
            out = vae_nan.decode_with_nan_fallback(
                vae,
                lambda: function(audio_vae=vae, samples={'samples': samples}),
                label="audio vae",
            )
    finally:
        dynamic_vram.after_stage()
    p.native_audio, p.native_sample_rate = [x.float().cpu() for x in out['waveform']], out['sample_rate']


def waves(p, family, objects, samples):
    import numpy
    import torch
    from modules_forge import media

    # the main VAE of an audio family is its audio VAE
    run_audio_decode(p, family, objects.vae, samples)
    dump_audio(p)
    # the gallery shows a waveform image per sample: uint8 / 255 converts back to the same uint8
    pictures = numpy.stack([numpy.asarray(media.waveform_image(x)) for x in p.native_audio])
    return torch.from_numpy(pictures).float().div(255.0).movedim(-1, 1)


def dump_audio(p):
    import os
    import torch
    import comfy.utils
    from modules import shared

    # --dump-native-audio: the float waveform and the sample rate of each sample, without the loss of the flac
    folder = getattr(shared.cmd_opts, 'dump_native_audio', None)
    if not folder:
        return
    os.makedirs(folder, exist_ok=True)
    first = (getattr(p, 'iteration', None) or 0) * p.batch_size
    for i, waveform in enumerate(p.native_audio):
        data = {'waveform': waveform.contiguous(), 'sample_rate': torch.tensor([int(p.native_sample_rate)], dtype=torch.int64)}
        comfy.utils.save_torch_file(data, os.path.join(folder, f'native_audio-{first + i:05}-{p.seeds[i]}.safetensors'))


def frames_uint8(pixels, chunk=16):
    import torch

    frames = pixels.reshape(-1, *pixels.shape[-3:])
    out = torch.empty(frames.shape, dtype=torch.uint8)
    for start in range(0, frames.shape[0], chunk):
        out[start:start + chunk] = (frames[start:start + chunk] * 255).clamp(0, 255).byte()
    return out


def images(p, pixels):
    import torch
    from modules_forge import video_upscale

    if pixels.ndim >= 4 and pixels.shape[-1] == 1:
        pixels = pixels.expand(*pixels.shape[:-1], 3).contiguous()
    if pixels.ndim == 5 and pixels.shape[1] > 1:
        family = getattr(getattr(p, 'sd_model', None), 'family', None)
        p.native_frames, p.video_upscaled = video_upscale.videos(p, family, pixels, frames_uint8)
        # the gallery shows frame 0 of the saved video: uint8 / 255 converts back to the same uint8
        pixels = pixels[:, 0] if p.video_upscaled is None else torch.stack([x[0] for x in p.native_frames]).float() / 255.0
    return pixels.reshape(-1, *pixels.shape[-3:]).movedim(-1, 1)


def fps(p):
    from modules_forge.media import FPS

    return getattr(p, 'fps', None) or (p.sd_model.family.frames_rule or {}).get('fps') or FPS


def media(p, index, infotext, saved=None):
    import os
    from modules_forge import media

    frames = getattr(p, 'native_frames', None) or []
    sounds = getattr(p, 'native_audio', None) or []
    if frames:
        if index >= len(frames):
            return []
        track = sounds[index] if index < len(sounds) else None
        result = media.MediaResult('video' if track is None else 'av', frames[index], fps(p), track, None if track is None else p.native_sample_rate,
                                   infotext=infotext, container=media.video_container())
    elif index < len(sounds):
        result = media.MediaResult('audio', audio=sounds[index], sample_rate=p.native_sample_rate, infotext=infotext)
    else:
        return []
    if saved is not None:
        media.save(result, os.path.splitext(saved)[0] + media.extension(result), sample=True)
    elif not getattr(p, 'is_api', False):
        media.save(result, media.temp_file(result))
    return [result]


def _get_preview_stream(device):
    import torch

    if getattr(device, 'type', None) != 'cuda' or not torch.cuda.is_available():
        return None
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _PREVIEW_STREAMS.get(idx)
    if stream is None:
        try:
            stream = torch.cuda.Stream(device=device, priority=1)
        except Exception:
            stream = False
        _PREVIEW_STREAMS[idx] = stream
    return stream or None


def _get_preview_factors(latent_format, device, dtype):
    import torch

    raw_factors = latent_format.latent_rgb_factors
    raw_bias = latent_format.latent_rgb_factors_bias
    key = (
        type(latent_format),
        tuple(tuple(row) for row in raw_factors),
        None if raw_bias is None else tuple(raw_bias),
        device,
        dtype,
    )
    cached = _PREVIEW_FACTOR_CACHE.get(key)
    if cached is not None:
        return cached
    factors = torch.tensor(raw_factors, dtype=dtype, device=device).transpose(0, 1).contiguous()
    bias = None if raw_bias is None else torch.tensor(raw_bias, dtype=dtype, device=device)
    if len(_PREVIEW_FACTOR_CACHE) >= 32:
        _PREVIEW_FACTOR_CACHE.clear()
    _PREVIEW_FACTOR_CACHE[key] = (factors, bias)
    return factors, bias


def preview_images(x0, latent_format):
    import contextlib
    import torch
    from PIL import Image

    x0 = x0.unbind()[0] if x0.is_nested else x0
    if latent_format.latent_rgb_factors_reshape is not None:
        x0 = latent_format.latent_rgb_factors_reshape(x0)
    if x0.ndim == 5:
        x0 = x0[:, :, x0.shape[2] // 2]
    elif x0.ndim == 3:
        x0 = x0.unsqueeze(0)

    stream = _get_preview_stream(x0.device)
    if stream is not None:
        stream.wait_stream(torch.cuda.current_stream(x0.device))
        x0.record_stream(stream)
        ctx = torch.cuda.stream(stream)
    else:
        ctx = contextlib.nullcontext()

    with ctx:
        factors, bias = _get_preview_factors(latent_format, x0.device, x0.dtype)
        rgb = torch.nn.functional.linear(x0.movedim(1, -1), factors, bias=bias)
        arr = rgb.add(1.0).mul_(0.5).clamp_(0.0, 1.0).mul_(0xFF).to('cpu', torch.uint8).numpy()
    return [Image.fromarray(arr[i]) for i in range(arr.shape[0])]


def preview_image(x0, latent_format):
    return preview_images(x0, latent_format)[0]


def live_preview(p, family, unet):
    from modules import errors, images as images_utils, shared
    from modules.shared_state import live_preview_interval

    latent_format = unet.get_model_object('latent_format')
    if latent_format.latent_rgb_factors is None:
        return None
    if shared.opts.live_previews_enable and shared.opts.show_progress_type in ('Approx NN', 'TAESD'):
        notice(p, f'{label(family)} shows live previews from the latent RGB factors: {shared.opts.show_progress_type} does not apply')

    def show(x0):
        state, opts = shared.state, shared.opts
        if state.sampling_step < state.current_image_sampling_step:
            state.current_image_sampling_step = 0
        interval = live_preview_interval(state.sampling_steps)
        if not shared.parallel_processing_allowed or not opts.live_previews_enable or interval == -1 or state.sampling_step - state.current_image_sampling_step < interval:
            return
        try:
            imgs = preview_images(x0, latent_format)
            preview_img = images_utils.image_grid(imgs) if len(imgs) > 1 and getattr(opts, 'show_progress_grid', True) else imgs[0]
            state.assign_current_image(preview_img)
            state.current_image_sampling_step = state.sampling_step
        except Exception:
            errors.record_exception()
    return show


def recipe(name):
    import importlib
    from modules_forge import family_hints

    entry = family_hints.RECIPES.get(name)
    if entry is None:
        return None
    module, _, function = entry['function'].partition('.')
    package = 'modules_forge' if entry.get('host') else 'modules_forge.comfy_recipes'
    return getattr(importlib.import_module(f'{package}.{module}'), function)


def call(name, function, *args, **kwargs):
    import inspect
    from modules_forge import dynamic_vram

    try:
        inspect.signature(function).bind(*args, **kwargs)
    except TypeError as e:
        raise ValueError(f'recipe {name}: {e}') from None
    try:
        return function(*args, **kwargs)
    finally:
        dynamic_vram.after_stage()


def keywords(name, fixed, args):
    for key in fixed:
        if key in args:
            raise ValueError(f"recipe {name}: multiple values for argument '{key}'")
    return dict(fixed, **args)


def read_input(field, function, x):
    try:
        return function(x)
    except ValueError as e:
        raise ValueError(f'{field}: {e}') from None


def chosen(p, family):
    from modules_forge import family_hints

    out = dict((getattr(family, 'defaults', None) or {}).get('recipes', {}))
    out.update(getattr(p, 'variant_recipes', None) or {})
    needs = getattr(p, 'variant_recipe', None)
    if needs is not None:
        # the recipe of the variant takes the place of the defaults of its kind
        kind = family_hints.RECIPES[needs]['applies_to']
        out = {name: args for name, args in out.items() if family_hints.RECIPES.get(name, {}).get('applies_to') != kind}
        out[needs] = {}
    for name, args in (getattr(p, 'recipes', None) or {}).items():
        if not (args is None or isinstance(args, (bool, dict))):
            value = family_hints.RECIPES.get(name, {}).get('value')
            if value is None:
                raise ValueError(f'recipe {name}: takes true, null or a dictionary of arguments, not {args!r}')
            args = {value: args}
        out[name] = None if args is None or args is False else dict(out.get(name) or {}, **({} if args is True else args))
    for name, args in out.items():
        for key, allowed in family_hints.RECIPES.get(name, {}).get('choices', {}).items():
            if args is not None and key in args and args[key] not in allowed:
                raise ValueError(f'recipe {name}: {key} takes one of {", ".join(map(str, allowed))}, not {args[key]!r}')
    return out


def active(p, family, applies_to):
    from modules_forge import family_hints

    return [(name, recipe(name), args) for name, args in chosen(p, family).items()
            if args is not None and name in (getattr(family, 'recipes', None) or ()) and family_hints.RECIPES.get(name, {}).get('applies_to') == applies_to]


def recipes(p, family, unet, silent=False):
    from modules_forge import easycache_option, family_hints

    cache_names = easycache_option.CACHE_RECIPES
    selected = chosen(p, family)
    active_caches = [name for name in cache_names if selected.get(name) is not None]
    if len(active_caches) > 1:
        first_cache, skipped_caches = active_caches[0], active_caches[1:]
        if not silent:
            notice(p, f"{first_cache} and {', '.join(skipped_caches)} cannot run together: using {first_cache} and skipping {', '.join(skipped_caches)}")
        for skipped_cache in skipped_caches:
            selected[skipped_cache] = None
    for name, args in selected.items():
        if args is None:
            continue
        spec = family_hints.RECIPES.get(name)
        function = recipe(name) if spec is not None and (name in family.recipes or spec.get('universal')) else None
        if function is None:
            if not silent:
                notice(p, f'{label(family)} has no recipe {name}: skipped')
        elif spec['applies_to'] == 'unet':
            unet = call(name, function, unet, **args)
            if not silent and 'infotext' in spec:
                p.extra_generation_params.update(recipe_infotext(spec, name, function, args))
    raw_recipes = getattr(p, 'recipes', None) or {}
    cache_active = any(selected.get(name) is not None for name in cache_names)
    cache_disabled = any(name in raw_recipes for name in cache_names) and getattr(p, 'easycache_mode', None) is None
    if not cache_active and not cache_disabled:
        unet = easycache_option.apply_option(p, unet)
    return unet


def picture(x):
    import io
    import numpy
    import torch
    from PIL import Image, ImageOps, ImageSequence
    from modules_forge import media

    # LoadImage of the pin: the file through PyAV, Pillow for a PIL image or a file with no frames in PyAV (animated webp)
    if isinstance(x, str):
        from modules.api import api
        x = api.decode_family_image(x)
    if isinstance(x, bytes):
        images = media.read_video(io.BytesIO(x))[0]
        if images.shape[0] > 0:
            return images
        x = Image.open(io.BytesIO(x))
    frames = [ImageOps.exif_transpose(i).convert('RGB') for i in ImageSequence.Iterator(x)]
    return torch.cat([torch.from_numpy(numpy.array(i).astype(numpy.float32) / 255.0)[None,] for i in frames if i.size == frames[0].size])


def edit_reference_family(family, clip):
    cls = getattr(family, 'cls', None)
    if cls == 'Anima':
        return True
    if cls == 'Flux2':
        from comfy.text_encoders.flux import KleinTokenizer

        return isinstance(getattr(clip, 'tokenizer', None), KleinTokenizer)
    return False


def klein_reference_pixels(pixels, resolution=0, **extra):
    import math
    import torch.nn.functional as F

    if extra:
        raise ValueError(f"recipe reference_latent: unknown arguments {', '.join(extra)}")
    if isinstance(resolution, bool) or not isinstance(resolution, int) or not 0 <= resolution <= _KLEIN_REFERENCE_MAX_SIDE:
        raise ValueError(f'recipe reference_latent: resolution must be an integer from 0 to {_KLEIN_REFERENCE_MAX_SIDE}')
    height, width = pixels.shape[-2:]
    area_scale = resolution / math.sqrt(height * width) if resolution else 1.0
    scale = min(area_scale, _KLEIN_REFERENCE_MAX_SIDE / max(height, width))
    size = tuple(max(16, round(side * scale / 16) * 16) for side in (height, width))
    return pixels if size == (height, width) else F.interpolate(pixels, size=size, mode='area')


def edit_references(p, family, clip, vae=None, size=None, init=None, hires=False):
    import torch.nn.functional as F
    from modules import shared

    if 'reference_latent' not in (getattr(family, 'recipes', None) or ()):
        return []
    args = chosen(p, family).get('reference_latent')
    images = getattr(p, 'reference_images', None) or []
    if args is None:
        return []
    if not edit_reference_family(family, clip):
        if images:
            notice(p, f'{label(family)} takes reference images with a Klein text encoder: {len(images)} ignored')
        return []

    klein = family.cls == 'Flux2'
    automatic = not hires and init is not None and getattr(shared.opts, 'klein_do_reference' if klein else 'anima_do_reference', klein)
    if not klein and args and (automatic or images):
        raise ValueError('recipe reference_latent: Anima uses the sampling size and takes no arguments')
    latents = []
    if automatic:
        klein_init = getattr(p, '_klein_init_reference', None)
        latents.append(klein_init if klein and klein_init is not None else init[:1])
    if images:
        if vae is None:
            vae = p.sd_model.forge_objects.vae
        if not klein and size is None:
            ratio = family.latent['spatial']
            size = (init.shape[-1] * ratio, init.shape[-2] * ratio) if init is not None else fit(p, family)[:2]
        for index, image in enumerate(images):
            pixels = read_input(f'reference_images[{index}]', picture, image)[:1].movedim(-1, 1)
            if klein:
                pixels = klein_reference_pixels(pixels, **args)
            elif pixels.shape[-2:] != (size[1], size[0]):
                pixels = F.interpolate(pixels, size=(size[1], size[0]), mode='area')
            latents.append(encode(vae, pixels))

    if latents:
        p.extra_generation_params['Hires reference images' if hires else 'Reference images'] = len(latents)
        if automatic:
            p.extra_generation_params['Init image reference'] = True
        if klein and args.get('resolution'):
            p.extra_generation_params['Klein reference resolution'] = args['resolution']
    return latents


def patch_edit_model(p, family, unet):
    if getattr(family, 'cls', None) == 'Anima' and getattr(p, '_edit_reference_latents', None):
        from modules_forge import anima_edit

        return anima_edit.patch(unet)
    return unet


def init_reference_option(family):
    from modules import shared

    option = _INIT_REFERENCE_OPTIONS.get(getattr(family, 'cls', None))
    return None if option is None else getattr(shared.opts, option[0], option[1])


def reference_vision(p, family):
    from modules_forge import role_loader

    role, encoder = role_loader.REFERENCE_ENCODERS[family.cls]
    clip = getattr(p.sd_model.forge_objects, 'clip', None)
    model = getattr(clip, 'cond_stage_model', None)
    if model is None:
        return
    transformer = getattr(getattr(model, role, None), 'transformer', None)
    if getattr(transformer, 'visual', None) is None or getattr(model, 'reforge_has_vision', None) is False:
        raise ValueError(f'{label(family)} reference images require the {encoder} text encoder with vision weights.')


class _ReferenceVAE:
    """Share ordered VAE encodes across prompts that use the same edit recipe."""

    def __init__(self, vae, latents, init, minimum_side):
        self.vae = vae
        self.latents = latents
        self.init = init
        self.minimum_side = minimum_side
        self.index = 0

    def encode(self, pixels):
        self.index += 1
        if self.index > len(self.latents):
            if min(pixels.shape[1:3]) < self.minimum_side:
                raise ValueError(f'reference image {self.index} is smaller than the VAE minimum side of {self.minimum_side} pixels')
            # The edit recipe can resize inputs before calling the VAE.
            if self.index == 1 and self.init is not None and pixels.shape == self.init[0].shape:
                latent = self.init[1]
            else:
                latent = self.vae.encode(pixels)
            self.latents.append(latent)
        return self.latents[self.index - 1]


def moss_edit_args(p, family, args, pixels, option):
    import math
    from modules_forge.comfy_recipes.moss_image import EDIT_FORMATS

    if option != 'Disable' and (not isinstance(option, str) or option not in EDIT_FORMATS):
        raise ValueError(f'{label(family)} reference method {option!r} must be Disable or one of {", ".join(EDIT_FORMATS)}')
    explicit = (getattr(p, 'recipes', None) or {}).get('edit')
    explicit_format = isinstance(explicit, str) or isinstance(explicit, dict) and 'edit_format' in explicit
    if option != 'Disable' and not explicit_format:
        args = dict(args, edit_format=option)
    fmt = args.get('edit_format')
    if not isinstance(fmt, str) or fmt not in EDIT_FORMATS:
        raise ValueError(f'recipe edit: edit_format must be one of {", ".join(EDIT_FORMATS)}')
    strength = args.get('image_strength', 1.0)
    if type(strength) not in (float, int) or not math.isfinite(strength) or strength < 0:
        raise ValueError('recipe edit: image_strength must be a finite non-negative number')
    if EDIT_FORMATS[fmt][1] and strength > 0:
        reference_vision(p, family)
        for i, px in enumerate(pixels, 1):
            h, w = px.shape[1:3]
            if round(min(h, w) * min(1.0, 384 / math.sqrt(h * w))) < 1:
                raise ValueError(f'{label(family)} reference image {i} has an aspect ratio too large for vision preprocessing')
    return args


def references(p, family, vae=None):
    import inspect
    from modules_forge import family_hints, prompt_route

    p._reference_pixels = None
    images = getattr(p, 'reference_images', None) or []
    encode, cond = active(p, family, 'encode')[:1], active(p, family, 'cond')
    takes_latent = any('latent' in inspect.signature(function).parameters for _, function, _ in cond)
    cls = getattr(family, 'cls', None)
    hires = getattr(p, 'is_hr_pass', False)
    img2img = not hires and getattr(p, 'init_latent', None) is not None
    option = init_reference_option(family)
    init = getattr(p, '_init_reference', None) if img2img and encode and option not in (None, False, 'Disable') else None
    settings = _INIT_REFERENCE_OPTIONS.get(cls)
    if img2img and settings is not None:
        p.extra_generation_params[settings[2]] = settings[1] if init is None else option
    if (not images and init is None) or not encode and not takes_latent:
        taken = 'reference_images' in cond_inputs(p, family) or any('ref_images' in inspect.signature(function).parameters for _, function, _ in active(p, family, 'video')[:1])
        if images and not taken:
            notice(p, f'{label(family)} has no recipe that takes reference images: {len(images)} ignored')
        return None
    pixels = [read_input(f'reference_images[{i}]', picture, x) for i, x in enumerate(images)]
    p._reference_pixels = pixels
    if init is not None:
        pixels = [init[0], *pixels]
    if vae is None or init is None:
        vae = p.sd_model.forge_objects.vae
    name, function, args = encode[0] if encode else (None, None, None)
    prepare = encode and family_hints.RECIPES[name].get('prepare')
    moss_edit = cls == 'MOSSImage' and name == 'edit'
    image_key = 'Hires reference images' if hires else 'Reference images'
    optimized_edit = init is not None or moss_edit and option != 'Disable'
    if moss_edit:
        args = moss_edit_args(p, family, args, pixels, option)
        fmt = args['edit_format']
        p.extra_generation_params['MOSS edit format'] = fmt
        p.extra_generation_params.setdefault('MOSS reference method', 'Disable')
        if init is not None:
            p.extra_generation_params['MOSS reference method'] = fmt
        strength = args.get('image_strength', 1.0)
        if strength != 1.0:
            p.extra_generation_params['MOSS edit image strength'] = strength
    elif name == 'qwen21_edit' or cls == 'Krea2' and name == 'qwen_edit_plus':
        reference_vision(p, family)
        if cls == 'Krea2':
            if init is not None:
                if len(pixels) > 3:
                    raise ValueError('Krea 2 takes at most three reference images including the img2img input')
                import math

                for i, px in enumerate(pixels, 1):
                    h, w = px.shape[1:3]
                    resized = round(128 * min(h, w) / math.sqrt(h * w)) * 8
                    if resized < family.latent['spatial']:
                        raise ValueError(f'Krea 2 reference image {i} has an aspect ratio too large for VAE preprocessing')
            method = next((a.get('reference_latents_method') for n, _, a in cond if n == 'style_ref'), None)
            p.extra_generation_params['Krea 2 reference method'] = method or 'Disabled'
    if (takes_latent or prepare or optimized_edit) and getattr(vae, 'first_stage_model', None) is not None:
        from modules import sd_vae
        sd_vae.apply_vae_reflective_padding(vae)
    if moss_edit or prepare or init is not None or cls == 'Krea2' and name == 'qwen_edit_plus':
        p.extra_generation_params[image_key] = len(pixels)
    if init is not None:
        p.extra_generation_params['Init image reference'] = True
    if prepare:
        inputs = dict(vae=vae, images=pixels)
        if name == 'qwen21_edit':
            from modules import shared
            from modules_forge.qwen21 import reference_side_limit

            limit = reference_side_limit(shared.opts.reference_max_side)
            inputs.update(max_side=limit, init_latent=None if init is None else init[1])
            if limit:
                p.extra_generation_params['Reference max side'] = limit
            p.extra_generation_params['QwenImage21 reference resolution'] = args.get('resolution', 1024)
        return call(name, function, **keywords(name, inputs, args))
    latents = [{'samples': vae.encode(x)} for x in pixels] if takes_latent else []

    encoded = []

    def encoder(clip, route, text):
        if encode:
            params = inspect.signature(function).parameters
            # an images dictionary, a single image like TextEncodeQwenImageEdit, or image1, image2... like TextEncodeQwenImageEditPlus
            if 'images' in params:
                given = {'images': {f'image_{i:03d}': x for i, x in enumerate(pixels)}}
            elif 'image' in params and 'image1' not in params:
                if len(pixels) > 1:
                    notice(p, f'{label(family)} takes one of the reference images with its {name} recipe: {len(pixels) - 1} left out')
                given = {'image': pixels[0]}
            else:
                given = {f'image{i + 1}': x for i, x in enumerate(pixels)}
            ref_vae = _ReferenceVAE(vae, encoded, init, family.latent['spatial']) if optimized_edit else vae
            out = call(name, function, clip, prompt_route.text(route, text), **keywords(name, dict(given, vae=ref_vae), args))
        else:
            out = prompt_route.encode(clip, route, text)
        for cond_name, cond_function, cond_args in cond:
            if 'latent' not in inspect.signature(cond_function).parameters:
                out = call(cond_name, cond_function, out, **cond_args)
                continue
            for latent in latents:
                out = call(cond_name, cond_function, out, latent, **cond_args)
        return out
    return encoder


def clip_frames(x):
    import io
    from modules_forge import media

    # the images of LoadVideo and GetVideoComponents in the pin
    return media.read_video(io.BytesIO(x) if isinstance(x, bytes) else x)[0]


def mask_frames(x):
    import io
    import numpy
    import torch
    from PIL import Image, ImageOps, ImageSequence
    from modules_forge import media

    # a MASK [N, H, W] from an image or a video: 1 minus the alpha channel, the MASK of LoadImage, when the alpha varies over
    # the file, else the luminance of each frame as LoadVideo reads it, with the ITU-R 601 weights of Pillow's L in float64 so
    # an RGB gray frame keeps its value. An alpha with one value (an opaque file, a palette PNG without transparency) holds no mask
    def masked(images, alpha):
        if alpha is None or alpha.min() == alpha.max():
            return (images.double() @ torch.tensor([0.299, 0.587, 0.114], dtype=torch.float64)).float()
        return 1.0 - alpha[..., -1]

    if isinstance(x, str):
        from modules.api import api
        x = api.decode_family_image(x)
    if isinstance(x, bytes):
        images, _, alpha = media.read_video(io.BytesIO(x), with_alpha=True)
        if images.shape[0] > 0:
            return masked(images, alpha)
        x = Image.open(io.BytesIO(x))
    # Pillow, as picture: an image of the UI or a file with no frames in PyAV (animated webp)
    frames = [ImageOps.exif_transpose(i) for i in ImageSequence.Iterator(x)]
    frames = [i for i in frames if i.size == frames[0].size]
    images = torch.stack([torch.from_numpy(numpy.array(i.convert('RGB')).astype(numpy.float32) / 255.0) for i in frames])
    alpha = None
    if 'A' in frames[0].getbands():
        alpha = torch.stack([torch.from_numpy(numpy.array(i.getchannel('A')).astype(numpy.float32)[..., None] / 255.0) for i in frames])
    return masked(images, alpha)


def sound(x):
    import io
    from modules_forge import media

    # LoadAudio of the pin
    waveform, sample_rate = media.read_audio(io.BytesIO(x) if isinstance(x, bytes) else x)
    return {'waveform': waveform.unsqueeze(0), 'sample_rate': sample_rate}


def video(p, family):
    import inspect
    from modules_forge import prompt_route

    p.video_latent = None
    frames = {key: getattr(p, key, None) for key in ('first_frame', 'last_frame')}
    refs = {key: getattr(p, f'reference_{key}', None) or [] for key in ('images', 'videos', 'video_audios', 'audios')}
    listed = active(p, family, 'video')[:1]
    found = listed if getattr(p, 'init_latent', None) is None else []
    width, height, length = fit(p, family) if found else (None, None, None)
    accepts = inspect.signature(listed[0][1]).parameters if listed else {}
    takes = accepts if length is not None else {}
    # as in generate: when it samples in stages its frame recipes take the frames
    in_stages = family.stages is not None and getattr(p, 'init_latent', None) is None and fit(p, family)[2] is not None
    taken = cond_inputs(p, family)
    dropped = [key for key, x in frames.items() if x is not None and key not in takes and key not in taken]
    if not in_stages and dropped and any(key in taken for key in frames):
        notice(p, f"{label(family)} takes no {' and no '.join(key.replace('_', ' ') for key in dropped)} with its video conditioning recipe: left out")
    elif not in_stages and dropped:
        notice(p, f'{label(family)} takes the first and last frames only in a video from its video recipe: they are left out')
    left = [f'reference_{key}' for key, x in refs.items() if x and f'ref_{key}' not in takes and (key != 'images' or 'ref_images' in accepts) and f'reference_{key}' not in taken]
    if left:
        notice(p, f"{label(family)} takes {', '.join(left)} only in a video from a recipe that takes them: they are left out")
    if length is None:
        return None
    if p.batch_size > 1:
        raise ValueError(f'{label(family)} takes a batch size of 1 with its video recipe: the request asks for {p.batch_size}')
    name, function, args = found[0]
    objects = p.sd_model.forge_objects
    load = {'images': picture, 'videos': clip_frames, 'video_audios': sound, 'audios': sound}
    inputs = {key: None if x is None else read_input(key, picture, x) for key, x in frames.items() if key in takes}
    for key, items in refs.items():
        if items and f'ref_{key}' in takes:
            inputs[f'ref_{key}'] = {f'ref_{key[:-1]}_{i}': read_input(f'reference_{key}[{i}]', load[key], x) for i, x in enumerate(items) if x is not None}
    if 'audio_vae' in takes:
        inputs['audio_vae'] = getattr(objects, 'audio_vae', None)

    def encoder(clip, route, text):
        cond, latent = call(name, function, clip, **keywords(name, dict(vae=objects.vae, prompt=prompt_route.text(route, text), width=width, height=height, length=length, **inputs), args))
        p.video_latent = latent['samples']
        return cond
    return encoder


def image_recipe(p, family):
    from modules_forge import prompt_route

    found = active(p, family, 'image')[:1] if getattr(p, 'init_latent', None) is None else []
    if not found:
        return None
    if p.batch_size > 1:
        raise ValueError(f'{label(family)} takes a batch size of 1 with its image recipe: the request asks for {p.batch_size}')
    name, function, args = found[0]
    width, height, _ = fit(p, family)

    def encoder(clip, route, text):
        cond, latent = call(name, function, clip, prompt_route.text(route, text), width, height, **keywords(name, {'vae': p.sd_model.forge_objects.vae}, args))
        p.video_latent = latent['samples']
        return cond
    return encoder


def audio_encoder(p, family, variant=None, seed=None, on_seconds=None):
    import inspect
    from modules_forge import family_hints, prompt_route

    # the audio encode recipe encodes the prompt in place of the text encoder call, with the lyrics of the request and,
    # when its function takes them, the seed of the sampling and the duration of the audio latent. A recipe the family
    # requires cannot be turned off
    for name, args in chosen(p, family).items():
        if args is None and name in family.recipes and family_hints.RECIPES.get(name, {}).get('required'):
            raise ValueError(f'recipe {name}: encodes the prompt of {label(family)}, it cannot be turned off')
    found = active(p, family, 'audio_encode')[:1]
    if not found:
        return None
    name, function, args = found[0]
    takes = inspect.signature(function).parameters
    fixed = {'lyrics': getattr(p, 'lyrics', None) or ''}
    if 'seed' in takes:
        if seed is None:
            p_seeds = getattr(p, 'seeds', None)
            seed = p_seeds[0] if p_seeds else getattr(p, 'seed', 0)
        fixed['seed'] = 0 if seed is None else int(seed)
    if 'duration' in takes:
        # the seconds given to the latent recipe, as both widgets share one value in the ComfyUI graph
        latent = chosen(p, family).get(audio_latent_recipe(family)) or {}
        fixed['duration'] = latent['seconds'] if 'seconds' in latent else audio_seconds(p, family, variant)
    p.extra_generation_params.update(recipe_infotext(family_hints.RECIPES[name], name, function, args))

    def encoder(clip, route, text):
        out = call(name, function, clip, prompt_route.text(route, text), **keywords(name, fixed, args))
        # a recipe that also returns the seconds of the audio it made, as the node does, gives them to the latent
        if isinstance(out, tuple):
            out, seconds = out
            if on_seconds is not None:
                on_seconds(float(seconds))
            else:
                p.native_seconds = float(seconds)
        return out
    return encoder


def dual_encoder(p, family, objects, base_encoder=None):
    recipes_list = family.recipes or ()
    selected = chosen(p, family)
    if 'anima_qwen35' in recipes_list:
        function = recipe('anima_qwen35')
        if function is not None:
            if 'anima_qwen35' in selected:
                arg = False if selected['anima_qwen35'] is None else selected['anima_qwen35']
                return call('anima_qwen35', function, p, objects, arg)
            return call('anima_qwen35', function, p, objects, None)
    if 'mosstard' in recipes_list:
        function = recipe('mosstard')
        if function is not None:
            if 'mosstard' in selected:
                arg = False if selected['mosstard'] is None else selected['mosstard']
                return call('mosstard', function, p, objects, arg, base_encoder=base_encoder)
            return call('mosstard', function, p, objects, None, base_encoder=base_encoder)
    return None, None


# typed fields of the API that only a video conditioning recipe takes
VIDEO_FIELDS = ('control_video', 'pose_video', 'face_video', 'background_video', 'character_mask', 'camera_pose')


def video_cond(p, family):
    from modules_forge import family_hints

    # the video conditioning recipe that runs: in a video from txt2img, as the video recipes
    if getattr(p, 'init_latent', None) is not None:
        return None
    found = active(p, family, 'video_cond')[:1]
    if found:
        return found[0] if fit(p, family)[2] is not None else None
    if getattr(p, 'first_frame', None) is not None and fit(p, family)[2] is not None:
        picked = chosen(p, family)
        for name in family.recipes:
            spec = family_hints.RECIPES.get(name, {})
            if spec.get('applies_to') == 'video_cond' and list(spec.get('inputs', {})) == ['first_frame'] and name not in picked:
                return (name, recipe(name), {})
    return None


def cond_inputs(p, family):
    from modules_forge import family_hints

    found = video_cond(p, family)
    return family_hints.RECIPES[found[0]].get('inputs', {}) if found is not None else {}


def cond_input(key, value):
    # videos read like LoadVideo, images like LoadImage, the character mask (an image or a video) as a MASK, audios like
    # LoadAudio, of a list field its first item
    loaders = {'first_frame': picture, 'reference_images': picture, 'character_mask': mask_frames, 'reference_audios': sound, 'camera_pose': None}
    field = key
    if isinstance(value, list):
        value, field = value[0], f'{key}[0]'
    load = loaders.get(key, clip_frames)
    return value if load is None else read_input(field, load, value)


def replace_conds(name, schedules, made):
    # the recipe returns new conds: they take the place of the encoded ones, so the sampling gets them. A recipe that
    # splits the conds in sampling ranges (start_percent and end_percent) returns more: a prompt of one part takes them all
    entries = [entries for scheduled in schedules for _, entries in scheduled]
    if len(entries) == 1:
        entries[0][:] = made
        return
    if sum(len(x) for x in entries) != len(made):
        raise ValueError(f'recipe {name}: returns {len(made)} conds for {sum(len(x) for x in entries)}')
    made = list(made)
    for x in entries:
        x[:], made = made[:len(x)], made[len(x):]


def recipe_infotext(spec, name, function, args):
    import inspect
    import json

    key = spec.get('infotext')
    if key is None:
        return {}
    params = inspect.signature(function).parameters
    scalars = {k: v for k, v in args.items() if isinstance(v, (bool, int, float, str)) and k in params and v != params[k].default}
    return {key: name, **({f'{key} arguments': json.dumps(scalars)} if scalars else {})}


def pasted_recipes(params):
    import json
    from modules_forge import family_hints

    found = {}
    for name, spec in family_hints.RECIPES.items():
        key = spec.get('infotext')
        if key is None or params.get(key) != name:
            continue
        try:
            found[name] = json.loads(params.get(f'{key} arguments') or '{}')
        except ValueError:
            found[name] = {}
    if params.get('Family') == 'Flux2':
        resolution = str(params.get('Klein reference resolution', ''))
        if resolution.isascii() and resolution.isdecimal() and len(resolution) <= 4 and 0 < int(resolution) <= _KLEIN_REFERENCE_MAX_SIDE:
            found['reference_latent'] = {'resolution': int(resolution)}
    elif params.get('Family') == 'QwenImage21':
        resolution = str(params.get('QwenImage21 reference resolution', ''))
        if resolution.isascii() and resolution.isdecimal() and len(resolution) <= 4 and int(resolution) <= 4096 and int(resolution) % 32 == 0:
            found['qwen21_edit'] = {'resolution': int(resolution)}
    elif params.get('Family') == 'MOSSImage':
        import math
        from modules_forge.comfy_recipes.moss_image import EDIT_FORMATS

        fmt = params.get('MOSS edit format')
        if isinstance(fmt, str) and fmt in EDIT_FORMATS:
            found['edit'] = {'edit_format': fmt}
            try:
                strength = float(params.get('MOSS edit image strength', 1.0))
            except (ValueError, TypeError):
                strength = 1.0
            if math.isfinite(strength) and strength >= 0 and strength != 1.0:
                found['edit']['image_strength'] = strength
    elif params.get('Family') == 'Krea2':
        method = params.get('Krea 2 reference method')
        allowed = family_hints.RECIPES['style_ref']['choices']['reference_latents_method']
        if method == 'Disabled':
            found.update(qwen_edit_plus={}, style_ref=None)
        elif method in allowed:
            found.update(qwen_edit_plus={}, style_ref={'reference_latents_method': method})
    return found


def conditioned_video(p, family, objects, parts, found):
    import inspect
    from modules_forge import family_hints, prompt_route

    p.trim_latent = 0
    spec = family_hints.RECIPES[found[0]] if found is not None else {}
    takes = spec.get('inputs', {})
    left = [key for key in VIDEO_FIELDS if getattr(p, key, None) is not None and key not in takes]
    if left:
        notice(p, f"{label(family)} takes {', '.join(left)} only in a video from a recipe that takes them: they are left out")
    if found is None:
        return None
    name, function, args = found
    # the recipe writes into the conds once, after they are encoded
    if any(len(x) > 1 for x in parts[0] + parts[1]):
        raise ValueError(f'{label(family)} takes no prompt editing with its video conditioning recipe: the prompt or the negative prompt changes during sampling')
    given = {key: getattr(p, key, None) for key in takes}
    given = {key: value for key, value in given.items() if value is not None and not (isinstance(value, list) and not value)}
    # the audio encoder of the role reaches the recipes that take it, as the VAE does: without one the recipe runs with no
    # audio encoder output
    encoder = {'audio_encoder': getattr(objects, 'audio_encoder', None)} if 'audio_encoder' in inspect.signature(function).parameters else {}
    if 'audio_encoder' in encoder and encoder['audio_encoder'] is None and 'reference_audios' in given:
        notice(p, f'{label(family)} has no audio encoder for its {name} recipe: the reference audio is left out, choose one in the Audio encoder setting')
        del given['reference_audios']
    for key in ('reference_images', 'reference_audios'):
        if len(given.get(key, ())) > 1:
            notice(p, f"{label(family)} takes one of the {key.replace('_', ' ')} with its {name} recipe: {len(given[key]) - 1} left out")
    inputs = {takes[key]: cond_input(key, value) for key, value in given.items()}
    width, height, length = fit(p, family)
    positive, negative = (prompt_route.flat(x) for x in parts)
    fixed = dict(vae=objects.vae, width=width, height=height, length=length, batch_size=p.batch_size, **encoder, **inputs)
    values = dict(zip(spec.get('outputs', ('positive', 'negative', 'latent')), call(name, function, positive, negative, **keywords(name, fixed, args))))
    for schedules, made in zip(parts, (values['positive'], values['negative'])):
        replace_conds(name, schedules, made)
    p.video_latent, p.trim_latent = values['latent']['samples'], values.get('trim_latent') or 0
    p.extra_generation_params.update(recipe_infotext(spec, name, function, args))
    if given.get('camera_pose', 'Static') != 'Static':
        p.extra_generation_params['Camera pose'] = given['camera_pose']
    return values['latent']


def untag(prompt):
    import re
    from modules import extra_networks

    text = re.sub(rf'\s*(?:{extra_networks.re_extra_net.pattern}\s*)+', '\0', prompt)
    text = re.sub(r'^[\s,]*\0[\s,]*|[\s,]*\0[\s,]*$|,?\0(?=[,.;:!?])', '', text)
    return text.replace('\0', ' ')


def parse_prompts(sd_model, prompts):
    from modules import extra_networks

    texts, data = extra_networks.parse_prompts(prompts)
    return [untag(x) for x in prompts] if applies(sd_model) else texts, data


def rewrite(prompt, done):
    from modules import extra_networks

    text = untag(prompt)
    return done[text] + ''.join(m.group(0) for m in extra_networks.re_extra_net.finditer(prompt)) if text in done else prompt


def enhanced_info(key):
    from modules import extra_networks
    from modules_forge import family_ui

    return lambda prompt_text='', **kwargs: family_ui.enhanced.get(extra_networks.parse_prompt(prompt_text)[0].strip(), {}).get(key)


def enhance(p, family):
    import inspect
    from modules_forge import family_ui

    for name, function, args in active(p, family, 'prompt')[:1]:
        params = inspect.signature(function).parameters
        extra = {}
        if 'width' in params and 'width' not in args and getattr(p, 'width', None) is not None:
            extra['width'] = p.width
        if 'height' in params and 'height' not in args and getattr(p, 'height', None) is not None:
            extra['height'] = p.height
        if 'seed' in params and 'seed' not in args:
            seeds = getattr(p, 'seeds', None)
            extra['seed'] = seeds[0] if seeds else getattr(p, 'seed', 0)
        if 'images' in params and 'images' not in args and getattr(p, 'reference_images', None):
            extra['reference_images'] = p.reference_images
        call_args = dict(args, **extra)
        done = {x: family_ui.enhance_prompt(x, p.sd_model, **call_args) for x in dict.fromkeys(p.prompts) if x.strip() not in family_ui.enhanced}
        for key in ('prompts', 'hr_prompts', 'all_prompts', 'all_hr_prompts'):
            if getattr(p, key, None):
                setattr(p, key, [rewrite(x, done) for x in getattr(p, key)])
    if family_ui.enhanced:
        p.extra_generation_params.update({key: enhanced_info(key) for key in ('Prompt enhancer', 'Original prompt')})


def composable_pre_cfg(args):
    import math

    out = args['conds_out']
    if args['conds'][1] is None or 'sampler_cfg_function' in args['model_options']:
        return out
    sigma = args['sigma'][0]
    strength = sum(c.get('strength', 1.0) for c in args['conds'][0] if not ('timestep_start' in c and sigma > c['timestep_start'] or 'timestep_end' in c and sigma < c['timestep_end']))
    if math.isclose(strength, 1.0):
        return out
    return [out[1] + (out[0] - out[1]) * strength] + list(out[1:])


def composable(p, family, unet, parts, cfg):
    import math
    from modules_forge import prompt_route

    total = sum(prompt_route.flat([part])[0][1]['strength'] for part in parts)
    replaced = f'{label(family)} averages the AND parts by their weights: a CFG function replaces the A1111 formula'
    if not math.isclose(total, 1.0) and 'sampler_cfg_function' in unet.model_options:
        notice(p, replaced)
    elif not math.isclose(total, 1.0) and math.isclose(cfg, 1.0) and not unet.model_options.get('disable_cfg1_optimization', False):
        notice(p, f'{label(family)} averages the AND parts by their weights at CFG 1, which leaves the negative prompt out: the weights add up to {total:g}')

    def pre_cfg(args):
        # a guider can bring its CFG function only while it samples
        if not math.isclose(total, 1.0) and 'sampler_cfg_function' in args['model_options']:
            notice(p, replaced)
        return composable_pre_cfg(args)
    unet = unet.clone()
    unet.set_model_sampler_pre_cfg_function(pre_cfg)
    return unet


def infotext(p):
    from modules import sd_text_encoder

    family = p.sd_model.family
    encoder = getattr(sd_text_encoder.current_text_encoder_option, 'te_info', None)
    out = {'Family': family.cls, 'Variant': getattr(p, 'variant', None), 'Text encoder': sd_text_encoder.infotext_name(encoder) if getattr(encoder, 'filename', None) else None, 'Sampling mode': 'native'}
    if family.kind in ('video', 'av'):
        out.update({'Frames': getattr(p, 'frames', None), 'FPS': fps(p)})
        upscale = getattr(p, 'video_upscaled', None)
        if upscale is not None:
            out.update({'Video upscaler': upscale[0], 'Video upscale by': upscale[1]})
    if family.kind == 'audio':
        sounds = getattr(p, 'native_audio', None) or []
        # Size is the waveform image, not the audio
        out.update({'Size': None, 'Duration': getattr(p, 'duration', None), 'Lyrics': getattr(p, 'lyrics', None) or None,
                    'Audio duration': f'{sounds[0].shape[-1] / p.native_sample_rate:.2f} s' if sounds else None, 'Sample rate': p.native_sample_rate if sounds else None})
    if 'audio_vae' in (family.roles or {}):
        out['Audio VAE'] = audio_vae(p, family)
    for role, key in (('clip_vision', 'CLIP vision'), ('audio_encoder', 'Audio encoder')):
        if role in (family.roles or {}):
            out[key] = role_name(family, role)
    dual_info = getattr(p, '_dual_expert_info', None)
    if dual_info:
        out.update(dual_info)
    return out


def audio_vae(p, family):
    import os
    from modules_forge import role_loader

    try:
        return os.path.basename(role_loader.vae_file(family, 'audio_vae', p.sd_model.sd_checkpoint_info))
    except Exception:
        return None


def role_name(family, role):
    import os
    from modules_forge import role_loader

    try:
        path = role_loader.optional_file(family, role)
    except Exception:
        return None
    return None if path is None else os.path.basename(path)


def conditioned(p, family, positive, negative, hook_specs=_UNSET):
    import inspect
    from modules_forge import family_hints

    for name, function, args in active(p, family, 'conditioning'):
        spec = family_hints.RECIPES[name]
        fixed = {'frame_rate': fps(p)} if 'frame_rate' in inspect.signature(function).parameters else {}
        given = {spec['duration']: getattr(p, 'native_duration', None)} if 'duration' in spec else {}
        positive, negative = call(name, function, positive, negative, **keywords(name, fixed, dict(given, **args)))
        p.extra_generation_params.update(recipe_infotext(spec, name, function, args))
    specs = getattr(p, '_lora_hook_specs', None) if hook_specs is _UNSET else hook_specs
    if specs:
        from modules_forge import lora_hooks
        positive, negative = lora_hooks.apply_hooks_to_comfy_conds(p, positive, negative, specs=specs)
    elif hook_specs is _UNSET:
        import comfy.sampler_helpers
        if not any(comfy.sampler_helpers.cond_has_hooks(c) for c in (positive, negative) if c):
            from modules_forge import lora_hooks
            lora_hooks.release_unused_dynamic_delegate(p.sd_model)
    inpaint_cond = getattr(p, 'native_inpaint_cond', None)
    if inpaint_cond is not None:
        import node_helpers
        positive = node_helpers.conditioning_set_values(positive, inpaint_cond)
        negative = node_helpers.conditioning_set_values(negative, inpaint_cond)
    return positive, negative


def guider(p, family, positive, negative, cfg):
    from modules_forge import family_hints

    for name, function, args in active(p, family, 'guider')[:1]:
        scales = dict({key: cfg for key in family_hints.RECIPES[name].get('cfg', ())}, **args)
        return lambda unet: call(name, function, unet, **keywords(name, {'positive': positive, 'negative': negative}, scales))
    return None


def controlled(p, unet, positive, negative, rows=None, hires=False):
    import inspect
    from modules_forge import family_hints

    # the ControlNet units the extension kept on p, the images of the pass and of the rows of the sub-batch: a ControlNet
    # on the conds, with the unit mask when it takes one, a model patch on the model by its recipe
    vae = p.sd_model.forge_objects.vae
    for unit in getattr(p, 'native_controlnets', None) or []:
        if not unit['hires' if hires else 'first']:
            continue
        image = unit['image_hr' if hires else 'image']
        # contiguous B H W C as LoadImage gives it: the layout changes the convolution kernels cuDNN picks to encode the hint
        image = (image if rows is None else image[rows[0]:rows[-1] + 1]).movedim(1, -1).contiguous()
        name = unit.get('patch')
        if name is None:
            control = unit['control']
            if unit.get('control_type') is not None:
                # a union ControlNet samples with a copy that has the type, as SetUnionControlNetType gives it
                control = control.copy()
                control.set_extra_arg('control_type', unit['control_type'])
            mask = unit.get('mask_hr' if hires else 'mask')
            if mask is not None and control.concat_mask:
                mask = mask if rows is None else mask[rows[0]:rows[-1] + 1]
                positive, negative = call('controlnet_inpaint_apply', recipe('controlnet_inpaint_apply'), positive, negative, control, vae, image, mask, unit['strength'], unit['start'], unit['end'])
                continue
            positive, negative = call('controlnet_apply', recipe('controlnet_apply'), positive, negative, control, image, unit['strength'], unit['start'], unit['end'], vae=vae)
            continue
        function = recipe(name)
        fixed = {'model_patch': unit['control'], family_hints.RECIPES[name].get('image', 'image'): image, 'strength': unit['strength'], 'start_percent': unit['start'], 'end_percent': unit['end']}
        unet = call(name, function, unet, **dict(fixed, **({'vae': vae} if 'vae' in inspect.signature(function).parameters else {})))
    return unet, positive, negative


def split_expert_sigmas(sigmas, boundary, split_mode='sigma'):
    if split_mode not in ('sigma', 'step'):
        raise ValueError(f"expert_split must be 'sigma' or 'step', got {split_mode!r}")
    boundary = float(boundary)
    if not (0.0 <= boundary <= 1.0):
        raise ValueError(f'expert_boundary must be between 0.0 and 1.0, got {boundary}')
    n_steps = len(sigmas) - 1
    if n_steps <= 0:
        return None, None, 0
    if split_mode == 'step':
        split_step = max(0, min(n_steps, int(round(n_steps * boundary))))
    else:
        split_step = next((i for i, s in enumerate(sigmas[:-1]) if float(s) <= boundary), n_steps)
    sigmas_high = sigmas[:split_step + 1] if split_step > 0 else None
    sigmas_low = sigmas[split_step:] if split_step < n_steps else None
    return sigmas_high, sigmas_low, split_step


def _propagate_script_patches(high_unet, low_unet, *, propagate_model_sampling=False, same_checkpoint=False):
    import torch
    import comfy.utils
    from modules_forge import torch_compile

    if high_unet is None or low_unet is None or high_unet is low_unet:
        return
    skip_wrappers = {torch_compile.COMPILE_KEY, 'easycache', 'lazycache', 'forecast_cache'}
    skip_transformer = {'optimized_attention_override', 'easycache', 'lazycache', 'forecast_cache', 'seamless_tiling'}

    def _copy_wrappers(src_map, dst_map):
        for w_type, w_entries in (src_map or {}).items():
            if not isinstance(w_entries, dict):
                continue
            for w_key, w_list in w_entries.items():
                if w_key in skip_wrappers:
                    continue
                dst_list = dst_map.setdefault(w_type, {}).setdefault(w_key, [])
                for w in w_list:
                    if w not in dst_list:
                        dst_list.append(w)

    for k, v in (getattr(high_unet, 'model_options', None) or {}).items():
        if k == 'reforge_lora_hook_specs':
            continue
        if k == 'transformer_options':
            low_to = low_unet.model_options.setdefault('transformer_options', {})
            for tk, tv in (v or {}).items():
                if tk in skip_transformer:
                    continue
                if tk == 'wrappers' and isinstance(tv, dict):
                    _copy_wrappers(tv, low_to.setdefault('wrappers', {}))
                elif tk == 'patches' and isinstance(tv, dict):
                    low_patches = low_to.setdefault('patches', {})
                    for pk, pv in tv.items():
                        installed = list(low_patches.get(pk, []))
                        new_patches = (
                            [patch for patch in pv if all(patch is not p for p in installed)]
                            if same_checkpoint else pv
                        )
                        low_patches[pk] = installed + comfy.utils.deepcopy_list_dict(new_patches)
                elif tk == 'patches_replace' and isinstance(tv, dict):
                    low_pr = low_to.setdefault('patches_replace', {})
                    for pk, pv in tv.items():
                        low_pr.setdefault(pk, {}).update(comfy.utils.deepcopy_list_dict(pv))
                else:
                    low_to[tk] = comfy.utils.deepcopy_list_dict(tv)
        elif same_checkpoint and k == 'registered_hooks':
            continue
        elif same_checkpoint and k == 'conditioning_modifiers':
            from modules_forge import lora_hooks

            dst_list = list(low_unet.model_options.get(k, []))
            for fn in v:
                if fn is not lora_hooks._a1111_conditioning_modifier and fn not in dst_list:
                    dst_list.append(fn)
            low_unet.model_options[k] = dst_list
        elif k in ('sampler_pre_cfg_function', 'sampler_post_cfg_function') and isinstance(v, list):
            dst_list = list(low_unet.model_options.get(k, []))
            for fn in v:
                if fn not in dst_list:
                    dst_list.append(fn)
            low_unet.model_options[k] = dst_list
        else:
            low_unet.model_options[k] = comfy.utils.deepcopy_list_dict(v)

    _copy_wrappers(getattr(high_unet, 'wrappers', None), low_unet.wrappers)

    for c_type, c_entries in (getattr(high_unet, 'callbacks', None) or {}).items():
        if not isinstance(c_entries, dict):
            continue
        for c_key, c_list in c_entries.items():
            if same_checkpoint and c_key in skip_wrappers:
                continue
            dst_list = low_unet.callbacks.setdefault(c_type, {}).setdefault(c_key, [])
            for cb in c_list:
                if cb not in dst_list:
                    dst_list.append(cb)

    for ak, av in (getattr(high_unet, 'attachments', None) or {}).items():
        if same_checkpoint and (ak in skip_wrappers or ak in low_unet.attachments):
            continue
        low_unet.attachments[ak] = av.on_model_patcher_clone() if hasattr(av, 'on_model_patcher_clone') else av

    high_model = getattr(high_unet, 'model', None)
    high_module_ids = set()
    if high_model is not None:
        high_module_ids.add(id(high_model))
        if isinstance(high_model, torch.nn.Module):
            high_module_ids.update(id(m) for m in high_model.modules())
        else:
            dm = getattr(high_model, 'diffusion_model', None)
            if dm is not None:
                high_module_ids.add(id(dm))
                if isinstance(dm, torch.nn.Module):
                    high_module_ids.update(id(m) for m in dm.modules())

    for ok, ov in (getattr(high_unet, 'object_patches', None) or {}).items():
        if ok == 'model_sampling' and not propagate_model_sampling:
            continue
        if ok == 'diffusion_model' or str(ok).startswith('diffusion_model.'):
            continue
        self_obj = getattr(ov, '__self__', None)
        if self_obj is not None and id(self_obj) in high_module_ids:
            continue
        low_unet.object_patches[ok] = ov


def prepare_low_expert(p, family, variant=None, tiling=False, script_unet=None, propagate_model_sampling=False):
    import os
    import types
    from modules import shared
    from modules_forge import family_controls, lora_hooks, role_loader

    p._dual_expert_info = None
    expert_name = getattr(p, 'low_noise_expert', None)
    if not expert_name or expert_name == 'None':
        for name in getattr(p, '_low_only_lora_names', None) or []:
            notice(p, f'LoRA {name} targets expert=low, but no Low-noise expert is selected: skipped')
        return None
    spec = family_controls.dual_expert_spec(family, variant)
    if spec is None:
        raise ValueError(f'{label(family)} does not support dual-expert sampling')
    boundary = float(spec['boundary'] if getattr(p, 'expert_boundary', None) is None else p.expert_boundary)
    split_mode = getattr(p, 'expert_split', None) or 'sigma'
    raw_low_cfg = getattr(p, 'low_noise_cfg', None)
    low_cfg = float(raw_low_cfg) if raw_low_cfg is not None and float(raw_low_cfg) > 0 else p.cfg_scale
    low_path, low_unet = role_loader.load_dual_expert(p.sd_model, expert_name, family, shared.opts.sd_unet_dtype)
    cold_start(low_unet)
    low_unet = shift(p, family, low_unet, variant, silent=True)
    _propagate_script_patches(
        script_unet if script_unet is not None else getattr(getattr(p.sd_model, 'forge_objects', None), 'unet', None),
        low_unet,
        propagate_model_sampling=propagate_model_sampling,
    )
    low_loras = getattr(p, '_low_expert_loras', None) or []
    if low_loras:
        import networks
        for lname, filename, mult, _dyn, _shash in low_loras:
            lora_sd = networks.load_lora_state_dict(filename)
            before = networks.patch_count(types.SimpleNamespace(unet=low_unet, clip=None))
            low_unet, _ = networks.load_lora_for_models(low_unet, None, lora_sd, mult, 0.0, filename=filename)
            if networks.patch_count(types.SimpleNamespace(unet=low_unet, clip=None)) - before == 0:
                notice(p, f'LoRA {lname} has no matching keys for Low-noise expert {os.path.basename(low_path)}: skipped')
    low_hook_specs = getattr(p, '_low_expert_hook_specs', None) or []
    if low_hook_specs:
        low_unet = lora_hooks.install_on_unet(low_unet, low_hook_specs)
    low_unet = apply_unet_tiling(recipes(p, family, low_unet, silent=True), tiling)
    p._dual_expert_info = {
        'Low-noise expert': os.path.basename(low_path),
        'Expert boundary': boundary,
        'Expert split': split_mode,
        **({'Low-noise CFG': low_cfg} if raw_low_cfg is not None and float(raw_low_cfg) > 0 else {}),
    }
    return low_unet, boundary, split_mode, low_cfg


def sample_sigmas(p, family, unet, latent, steps, sampler, scheduler, denoise=1.0, hires=False):
    import inspect
    from modules_forge import family_hints, sampling_link

    found = active(p, family, 'sigmas')[:1]
    if found and getattr(family, 'stages', None) is None:
        name, function, args = found[0]
        takes = inspect.signature(function).parameters
        if 'steps' in takes or 'sigmas' in takes:
            fix_steps = sampling_link.use_img2img_fix_steps(p=p, hires=hires)
            fixed = {}
            if 'steps' in takes:
                fixed['steps'] = steps if denoise is None or denoise >= 1.0 or denoise <= 0.0 or not fix_steps else max(steps, int(round(steps / denoise)))
            if 'width' in takes:
                spatial = (getattr(family, 'latent', None) or {}).get('spatial')
                fixed['width'] = latent.shape[-1] * spatial if spatial and latent.ndim >= 4 else p.width
            if 'height' in takes:
                spatial = (getattr(family, 'latent', None) or {}).get('spatial')
                fixed['height'] = latent.shape[-2] * spatial if spatial and latent.ndim >= 4 else p.height
            if 'latent' in takes:
                fixed['latent'] = latent
            sigmas = call(name, function, **keywords(name, fixed, args))
            if denoise is not None and 'steps' in takes:
                if denoise <= 0.0:
                    sigmas = sigmas[:0]
                elif denoise < 1.0:
                    if fix_steps:
                        if len(sigmas) > steps + 1:
                            sigmas = sigmas[-(steps + 1):]
                    else:
                        t_enc = int(min(denoise, 0.999) * steps)
                        sigmas = sigmas[max(0, len(sigmas) - t_enc - 2):]
            if not hires:
                p.extra_generation_params.update(recipe_infotext(family_hints.RECIPES[name], name, function, args))
            return sigmas
    return sampling_link.pass_sigmas(unet, scheduler, steps, denoise, sampler, p=p, latent=latent, family=family, hires=hires)


def _has_refiner_loras(p, family):
    return bool(getattr(p, '_refiner_lora_rules', ())) and family.kind == 'image' and getattr(family, 'stages', None) is None


def _refiner_lora_unet(p, family, unet):
    from modules_forge import refiner_stage

    script_unet = p.sd_model.forge_objects.unet
    refiner_stage.activate(p)
    # The active object includes the refiner's hooks on top of the newly loaded weights.
    refiner = p.sd_model.forge_objects.unet.clone()
    _propagate_script_patches(script_unet, refiner, same_checkpoint=True)
    model_sampling = unet.get_model_object('model_sampling')
    if refiner.get_model_object('model_sampling') is not model_sampling:
        refiner.add_object_patch('model_sampling', model_sampling)
    tiling = bool(unet.model_options.get('transformer_options', {}).get('seamless_tiling'))
    return patch_edit_model(p, family, apply_unet_tiling(recipes(p, family, refiner, silent=True), tiling))


def sample(p, family, unet, scheduled, latent, steps, cfg, sampler, scheduler, denoise=1.0, noise=None, mask=None, rows=None, hires=False, temporal=None, dual=None):
    from modules import sd_samplers_common
    from modules_forge import forge_memory, prompt_route, sampling_host, sampling_link

    p_seeds = getattr(p, 'seeds', None) or [0]
    row_seeds = ([int(p_seeds[i]) for i in rows if i < len(p_seeds)] or [int(p_seeds[0])]) if rows is not None else [int(s) for s in p_seeds[:latent.shape[0]]]
    seed0 = row_seeds[0]
    p_subseeds = getattr(p, 'subseeds', None)
    row_subseeds = (([int(p_subseeds[i]) for i in rows if i < len(p_subseeds)] or None) if rows is not None else ([int(s) for s in p_subseeds[:latent.shape[0]]] or None)) if p_subseeds else None
    sub_strength = float(getattr(p, 'subseed_strength', 0.0) or 0.0)
    sigmas = sample_sigmas(p, family, unet, latent, steps, sampler, scheduler, denoise=denoise, hires=hires)
    for x in scheduled[0] + scheduled[1]:
        prompt_route.set_ranges(x, sigmas)
    if dual is None:
        ref_cfg, ref_sampler, ref_scheduler = sd_samplers_common.get_refiner_overrides(p)
        ref_loras = _has_refiner_loras(p, family)
        if (ref_loras or ref_cfg is not None or ref_sampler is not None or ref_scheduler is not None) and sd_samplers_common.refiner_allowed_for_pass(p) and len(sigmas) > 2:
            steps_n = len(sigmas) - 1
            switch_at = getattr(p, "refiner_switch_at", None)
            switch = next((i for i in range(steps_n) if switch_at is None or i / steps_n >= switch_at), steps_n)
            if switch < steps_n:
                cfg2 = ref_cfg if ref_cfg is not None else cfg
                if ref_loras:
                    import torch
                    from modules_forge import refiner_stage

                    def stages_with_loras():
                        if switch > 0:
                            unet1 = composable(p, family, unet, scheduled[0], cfg) if len(scheduled[0]) > 1 else unet
                            pos1, neg1 = conditioned(p, family, *(prompt_route.flat(x) for x in scheduled))
                            unet1, pos1, neg1 = controlled(p, unet1, pos1, neg1, rows, hires)
                            yield sampling_host.Stage(unet1, pos1, neg1, cfg, sampler, sigmas[:switch + 1], None, guider(p, family, pos1, neg1, cfg))

                        unet2 = _refiner_lora_unet(p, family, unet)
                        sampler2 = sampler_name(ref_sampler) if ref_sampler is not None else sampler
                        sigmas2 = sigmas[switch:]
                        full_sigmas = sigmas
                        if ref_scheduler is not None:
                            sigmas_alt = sampling_link.pass_sigmas(unet2, scheduler_name(ref_scheduler), steps, denoise, sampler2, p=p, latent=latent, family=family, hires=hires)
                            sigmas2 = sd_samplers_common.align_refiner_sigmas(sigmas_alt[switch:], sigmas[switch])
                            full_sigmas = torch.cat((sigmas[:switch], sigmas2))

                        row = rows[0] if rows is not None else 0
                        prompts = (getattr(p, 'hr_prompts', None) or p.prompts) if hires else p.prompts
                        negatives = (getattr(p, 'hr_negative_prompts', None) or p.negative_prompts) if hires else p.negative_prompts
                        ref_scheduled = conds(p, p.sd_model.forge_objects.clip, prompts[row], negatives[row], steps, seed=seed0)
                        for part in ref_scheduled[0] + ref_scheduled[1]:
                            prompt_route.set_ranges(part, full_sigmas)
                        if len(ref_scheduled[0]) > 1:
                            unet2 = composable(p, family, unet2, ref_scheduled[0], cfg2)
                        pos2, neg2 = conditioned(p, family, *(prompt_route.flat(x) for x in ref_scheduled))
                        unet2, pos2, neg2 = controlled(p, unet2, pos2, neg2, rows, hires)
                        sd_samplers_common.record_refiner_params(p, switch_at=switch_at, cfg=ref_cfg, sampler=ref_sampler, scheduler=ref_scheduler)
                        yield sampling_host.Stage(unet2, pos2, neg2, cfg2, sampler2, sigmas2, None, guider(p, family, pos2, neg2, cfg2))

                    with refiner_stage.sampling_pass(p):
                        return sampling_host.sample_stages(stages_with_loras(), latent, seed=seed0, seeds=row_seeds, subseeds=row_subseeds, subseed_strength=sub_strength, noise=noise, denoise_mask=mask, preview=live_preview(p, family, unet), p=p)

                stages = []
                if len(scheduled[0]) > 1:
                    unet1 = composable(p, family, unet, scheduled[0], cfg)
                    unet2 = composable(p, family, unet, scheduled[0], cfg2) if cfg2 != cfg else unet1
                else:
                    unet1 = unet2 = unet
                pos1, neg1 = conditioned(p, family, *(prompt_route.flat(x) for x in scheduled))
                unet1, pos1, neg1 = controlled(p, unet1, pos1, neg1, rows, hires)
                if switch > 0:
                    stages.append(sampling_host.Stage(unet1, pos1, neg1, cfg, sampler, sigmas[:switch + 1], None, guider(p, family, pos1, neg1, cfg)))
                sampler2 = sampler_name(ref_sampler) if ref_sampler is not None else sampler
                if ref_scheduler is not None:
                    sigmas_alt = sampling_link.pass_sigmas(unet2, scheduler_name(ref_scheduler), steps, denoise, sampler2, p=p, latent=latent, family=family, hires=hires)
                    sigmas2 = sd_samplers_common.align_refiner_sigmas(sigmas_alt[switch:], sigmas[switch])
                else:
                    sigmas2 = sigmas[switch:]
                unet2, pos2, neg2 = controlled(p, unet2, pos1, neg1, rows, hires) if unet2 is not unet1 else (unet1, pos1, neg1)
                stages.append(sampling_host.Stage(unet2, pos2, neg2, cfg2, sampler2, sigmas2, None, guider(p, family, pos2, neg2, cfg2)))
                sd_samplers_common.record_refiner_params(p, switch_at=switch_at, cfg=ref_cfg, sampler=ref_sampler, scheduler=ref_scheduler)
                return sampling_host.sample_stages(stages, latent, seed=seed0, seeds=row_seeds, subseeds=row_subseeds, subseed_strength=sub_strength, noise=noise, denoise_mask=mask, preview=live_preview(p, family, unet), p=p)
        if len(scheduled[0]) > 1:
            unet = composable(p, family, unet, scheduled[0], cfg)
        positive, negative = conditioned(p, family, *(prompt_route.flat(x) for x in scheduled))
        unet, positive, negative = controlled(p, unet, positive, negative, rows, hires)
        return sampling_host.sample_native(unet, positive, negative, latent, seed=seed0, seeds=row_seeds, subseeds=row_subseeds, subseed_strength=sub_strength, sampler=sampler, steps=steps, scheduler=scheduler,
                                           sigmas=sigmas, cfg=cfg, denoise_mask=mask, noise=noise, preview=live_preview(p, family, unet),
                                           guider=guider(p, family, positive, negative, cfg), p=p, downscale_ratio_temporal=temporal)
    low_unet, boundary, split_mode, low_cfg = dual
    sigmas_high, sigmas_low, _ = split_expert_sigmas(sigmas, boundary, split_mode)
    base_pos, base_neg = (prompt_route.flat(x) for x in scheduled)
    stages = []
    h_unet = unet
    if sigmas_high is not None:
        if len(scheduled[0]) > 1:
            h_unet = composable(p, family, h_unet, scheduled[0], cfg)
        h_pos, h_neg = conditioned(p, family, base_pos, base_neg)
        h_unet, h_pos, h_neg = controlled(p, h_unet, h_pos, h_neg, rows, hires)
        stages.append(sampling_host.Stage(h_unet, h_pos, h_neg, cfg, sampler, sigmas_high, None, guider(p, family, h_pos, h_neg, cfg)))
    if sigmas_low is not None:
        l_unet = low_unet
        if len(scheduled[0]) > 1:
            l_unet = composable(p, family, l_unet, scheduled[0], low_cfg)
        l_pos, l_neg = conditioned(p, family, base_pos, base_neg, hook_specs=getattr(p, '_low_expert_hook_specs', None) or [])
        l_unet, l_pos, l_neg = controlled(p, l_unet, l_pos, l_neg, rows, hires)
        unload_high = (lambda lat, _h=h_unet: (forge_memory.unload_patcher(_h), lat)[1]) if sigmas_high is not None else None
        stages.append(sampling_host.Stage(l_unet, l_pos, l_neg, low_cfg, sampler, sigmas_low, unload_high, guider(p, family, l_pos, l_neg, low_cfg)))
    return sampling_host.sample_stages(stages, latent, seed=seed0, seeds=row_seeds, subseeds=row_subseeds, subseed_strength=sub_strength, noise=noise, denoise_mask=mask, preview=live_preview(p, family, unet), p=p)


def stage_sigmas(p, family, count):
    import numpy

    tables = getattr(p, 'stage_sigmas', None)
    if tables is None:
        return list(family.stages['sigmas'][:count])
    if len(tables) != count:
        raise ValueError(f'{label(family)} samples in {count} stages: stage_sigmas has {len(tables)} lists of sigmas')
    # the text of ManualSigmas takes no exponent
    return [x if isinstance(x, str) else ', '.join(numpy.format_float_positional(float(v), trim='0') for v in x) for x in tables]


def frame_recipe(p, family, kinds):
    from modules_forge import family_hints

    given = tuple(key for key in ('first_frame', 'last_frame') if getattr(p, key, None) is not None)
    found = next((x for kind in kinds for x in active(p, family, kind) if family_hints.RECIPES[x[0]]['frames'] == given), None)
    if given and found is None:
        notice(p, f"{label(family)} has no frame recipe that takes {' and '.join(x.replace('_', ' ') for x in given)}: left out")
    return found


def frame_images(p, family, name, width, height):
    import inspect
    from modules_forge import family_hints

    out, recipes = [], chosen(p, family)
    for key in family_hints.RECIPES[name]['frames']:
        image = read_input(key, picture, getattr(p, key))
        for step in family_hints.RECIPES[name].get('images', ()):
            if recipes.get(step) is None or step not in family.recipes:
                continue
            function = recipe(step)
            sizes = {k: v for k, v in (('width', width), ('height', height)) if k in inspect.signature(function).parameters}
            image = call(step, function, image, **keywords(step, sizes, recipes[step]))
        out.append(image)
    return out


def staged(p, family, unet, objects, scheduled, size, sampler, scheduler):
    import inspect
    from modules import shared
    from modules_forge import family_hints, prompt_route, sampling_host

    plan, (width, height, length) = family.stages, size
    if len(scheduled) > 1:
        raise ValueError(f'{label(family)} samples in stages with one prompt per batch: the batch has {len(scheduled)} different prompts')
    found = active(p, family, 'stages')[:1]
    name, upscaler, args = found[0] if found else (None, None, {})
    args = dict(args)
    count = args.pop('stages', len(plan['sigmas'])) if found else 1
    if count not in range(1, len(plan['sigmas']) + 1):
        raise ValueError(f"recipe {name}: {label(family)} samples in 1 to {len(plan['sigmas'])} stages, not {count!r}")
    frame = frame_recipe(p, family, ('frame', 'guide'))
    guide = family_hints.RECIPES[frame[0]] if frame is not None and family_hints.RECIPES[frame[0]]['applies_to'] == 'guide' else None
    count = min(count, guide.get('stages', count)) if guide is not None else count
    tables = stage_sigmas(p, family, count)
    sigma_name, sigma_function, sigma_args = (active(p, family, 'sigmas') or [(None, None, {})])[0]
    takes = inspect.signature(sigma_function).parameters if sigma_function is not None else {}
    if count > 1 and 'sigmas' not in takes:
        raise ValueError(f"recipe {name}: {label(family)} samples in {count} stages with the sigmas of each stage, which {sigma_name or 'the scheduler'} does not take: use 1 stage")
    if getattr(p, 'stage_sigmas', None) is not None and 'sigmas' not in takes:
        notice(p, f'{label(family)} takes its sigmas from its {sigma_name or "scheduler"}: stage_sigmas does not apply')
    if len(scheduled[0][0]) > 1:
        unet = composable(p, family, unet, scheduled[0][0], p.cfg_scale)
    positive, negative = conditioned(p, family, *(prompt_route.flat(x) for x in scheduled[0]))
    if any(unit['first'] for unit in getattr(p, 'native_controlnets', None) or []):
        # the stages hang no control: a ControlNet unit kept for the first pass would be lost without a word
        notice(p, f'ControlNet has no effect on the stages of {label(family)}. Skipped')
        skipped = [x for x in (p.extra_generation_params.get('No effect on this family') or '').split(', ') if x]
        p.extra_generation_params['No effect on this family'] = ', '.join(dict.fromkeys(skipped + ['ControlNet']))
    images = frame_images(p, family, frame[0], width, height) if frame is not None else []
    scale = plan['scale'] ** (count - 1)
    video = recipe(plan['latent'][0])(width // scale, height // scale, length, p.batch_size)
    audio = recipe(plan['latent'][1])(length, fps(p), p.batch_size, objects.audio_vae)
    if guide is not None:
        for key, image in zip(guide['frames'], images):
            fixed = {'vae': objects.vae, 'latent': video, 'image': image, 'frame_idx': {'first_frame': 0, 'last_frame': -1}[key]}
            positive, negative, video = call(frame[0], frame[1], positive, negative, **keywords(frame[0], fixed, frame[2]))
        picked = chosen(p, family).get(guide.get('sampler'))
        if picked is not None and guide['sampler'] in family.recipes:
            sampler = call(guide['sampler'], recipe(guide['sampler']), **picked)
    factory = guider(p, family, positive, negative, p.cfg_scale)
    latent = None
    for index in range(count):
        if index > 0:
            video, audio = recipe(plan['separate'])(latent)
            video = call(name, upscaler, **keywords(name, {'samples': video, 'upscale_model': objects.latent_upscaler(), 'vae': objects.vae}, args))
        if frame is not None and guide is None:
            # a list argument of a frame recipe holds one value per stage
            stage = {key: value[index] if isinstance(value, (list, tuple)) else value for key, value in frame[2].items()}
            video = call(frame[0], frame[1], **keywords(frame[0], {'vae': objects.vae, 'image': images[0], 'latent': video}, stage))
        latent = recipe(plan['concat'])(video, audio)
        fixed = {key: value for key, value in (('sigmas', tables[index]), ('steps', p.steps), ('latent', latent)) if key in takes}
        sigmas = None if sigma_function is None else call(sigma_name, sigma_function, **keywords(sigma_name, fixed, sigma_args))
        if sigmas is not None and len(sigmas) < 2:
            raise ValueError(f'{label(family)} needs at least 2 sigmas in each stage: stage {index + 1} has {len(sigmas)}')
        if index == 0 and sigmas is not None and 'steps' not in takes and len(sigmas) - 1 != p.steps:
            notice(p, f'{label(family)} samples with the sigmas of its stages, {len(sigmas) - 1} steps in the first one: the {p.steps} steps of the request do not apply')
        stage_seed = plan['noise_seeds'][index]
        row_seeds = [int(s) for s in p.seeds[:latent['samples'].shape[0]]] if stage_seed is None else None
        p_subseeds = getattr(p, 'subseeds', None)
        row_subseeds = ([int(s) for s in p_subseeds[:latent['samples'].shape[0]]] or None) if stage_seed is None and p_subseeds else None
        sub_strength = float(getattr(p, 'subseed_strength', 0.0) or 0.0) if stage_seed is None else 0.0
        # SamplerCustomAdvanced of the pin: the noise of the stage seed over every stream and the noise mask of the latent
        samples = sampling_host.sample_native(unet, positive, negative, latent['samples'], seed=p.seeds[0] if stage_seed is None else stage_seed, seeds=row_seeds,
                                              subseeds=row_subseeds, subseed_strength=sub_strength, sampler=sampler,
                                              steps=p.steps if sigmas is None else len(sigmas) - 1, scheduler=scheduler, sigmas=sigmas, cfg=p.cfg_scale,
                                              denoise_mask=latent.get('noise_mask'), preview=live_preview(p, family, unet), guider=factory, p=p)
        latent = dict({key: value for key, value in latent.items() if key not in ('downscale_ratio_spacial', 'downscale_ratio_temporal')}, samples=samples)
        if shared.state.interrupted or shared.state.skipped:
            break
    if guide is not None:
        video, audio = recipe(plan['separate'])(latent)
        positive, negative, video = recipe(guide['crop'])(positive, negative, video)
        latent = recipe(plan['concat'])(video, audio)
    return latent['samples']


def batches(prompts, negatives):
    if len(set(zip(prompts, negatives))) > 1:
        return [[i] for i in range(len(prompts))]
    return [list(range(len(prompts)))]


def sub_batch(p, unet, latent, group, temporal=None):
    import comfy.sample
    from modules_forge import sampling_host

    p_seeds = getattr(p, 'seeds', None) or [0]
    sub_seeds = [int(p_seeds[i]) for i in group if i < len(p_seeds)] or [int(p_seeds[0])]
    p_subseeds = getattr(p, 'subseeds', None)
    sub_subseeds = ([int(p_subseeds[i]) for i in group if i < len(p_subseeds)] or None) if p_subseeds else None
    sub_strength = float(getattr(p, 'subseed_strength', 0.0) or 0.0)
    # the downscale_ratio_temporal of the latent node, as common_ksampler passes it
    latent = comfy.sample.fix_empty_latent_channels(unet, latent[group[0]:group[-1] + 1], **({} if temporal is None else {'downscale_ratio_temporal': temporal}))
    return latent, sampling_host.prepare_batch_noise(latent, sub_seeds[0], sub_seeds, subseeds=sub_subseeds, subseed_strength=sub_strength)


def _can_parallel_batch(p, family, unet, groups, scheduled, latent, mask, dual, hires):
    from modules import sd_samplers_common
    from modules_forge import multigpu

    if len(groups) <= 1 or dual is not None:
        return False
    if getattr(family, 'kind', 'image') == 'audio':
        return False
    if getattr(latent, 'is_nested', False) or latent.shape[0] != sum(len(g) for g in groups):
        return False
    if [i for g in groups for i in g] != list(range(latent.shape[0])):
        return False
    if getattr(p, 'native_controlnets', None) and any(u['hires' if hires else 'first'] for u in p.native_controlnets):
        return False
    if multigpu.cfg_split_max_gpus(p) > 1 and getattr(getattr(unet, 'load_device', None), 'type', None) != 'cpu':
        return False
    ref_cfg, ref_sampler, ref_scheduler = sd_samplers_common.get_refiner_overrides(p)
    if (_has_refiner_loras(p, family) or ref_cfg is not None or ref_sampler is not None or ref_scheduler is not None) and sd_samplers_common.refiner_allowed_for_pass(p):
        return False
    return all(len(s[0]) == 1 and len(s[1]) == 1 for s in scheduled)


def sample_parallel_batch(p, family, unet, groups, scheduled, latent, steps, cfg, sampler, scheduler, denoise=1.0, mask=None, hires=False, temporal=None):
    import comfy.sample
    from modules_forge import prompt_route, sampling_host

    sigmas = sample_sigmas(p, family, unet, latent, steps, sampler, scheduler, denoise=denoise, hires=hires)
    for part in scheduled:
        for x in part[0] + part[1]:
            prompt_route.set_ranges(x, sigmas)

    pos_all, neg_all = [], []
    for group, part in zip(groups, scheduled):
        pos_i, neg_i = conditioned(p, family, *(prompt_route.flat(x) for x in part))
        if len(pos_i) != 1 or len(neg_i) != 1:
            return None
        for row in group:
            pos_all.append([pos_i[0][0], dict(pos_i[0][1], _batch_row=row)])
            neg_all.append([neg_i[0][0], dict(neg_i[0][1], _batch_row=row)])

    batch_seeds = [int(s) for s in p.seeds[:latent.shape[0]]]
    p_subseeds = getattr(p, 'subseeds', None)
    batch_subseeds = ([int(s) for s in p_subseeds[:latent.shape[0]]] or None) if p_subseeds else None
    sub_strength = float(getattr(p, 'subseed_strength', 0.0) or 0.0)
    fixed = comfy.sample.fix_empty_latent_channels(unet, latent, **({} if temporal is None else {'downscale_ratio_temporal': temporal}))
    noise = sampling_host.prepare_batch_noise(fixed, batch_seeds[0], batch_seeds, subseeds=batch_subseeds, subseed_strength=sub_strength)
    return sampling_host.sample_native(unet, pos_all, neg_all, latent, seed=batch_seeds[0], seeds=batch_seeds, subseeds=batch_subseeds, subseed_strength=sub_strength, sampler=sampler, steps=steps, scheduler=scheduler,
                                       sigmas=sigmas, cfg=cfg, denoise_mask=mask, noise=noise, preview=live_preview(p, family, unet),
                                       guider=guider(p, family, pos_all, neg_all, cfg), p=p, downscale_ratio_temporal=temporal)


def passes(p, family, unet, latent, groups, scheduled, steps, cfg, sampler, scheduler, denoise=1.0, mask=None, hires=False, temporal=None, dual=None):
    import torch
    from modules import shared

    unet = patch_edit_model(p, family, unet)
    if len(groups) == 1:
        return sample(p, family, unet, scheduled[0], latent, steps, cfg, sampler, scheduler, denoise, mask=mask, hires=hires, temporal=temporal, dual=dual)
    if _can_parallel_batch(p, family, unet, groups, scheduled, latent, mask, dual, hires):
        parallel_out = sample_parallel_batch(p, family, unet, groups, scheduled, latent, steps, cfg, sampler, scheduler, denoise=denoise, mask=mask, hires=hires, temporal=temporal)
        if parallel_out is not None:
            return parallel_out
    out = []
    gallery_hires = hires and getattr(p, 'firstpass_image', None) is not None
    for group, part in zip(groups, scheduled):
        sub, noise = sub_batch(p, unet, latent, group, temporal)
        out.append(sample(p, family, unet, part, sub, steps, cfg, sampler, scheduler, denoise, noise, mask, group, hires, dual=dual))
        if gallery_hires and shared.state.interrupted:
            break
    return torch.cat(out)


def _apply_shift_value(target_unet, value, width, height, base_ms):
    import comfy.model_sampling
    from modules_forge.comfy_recipes import model_advanced

    if isinstance(base_ms, comfy.model_sampling.ModelSamplingFlux):
        return model_advanced.model_sampling_flux(target_unet, value, value, width, height)
    if getattr(base_ms, 'audio_shift', None) is not None:
        return call('shift_av', recipe('shift_av'), target_unet, value, base_ms.audio_shift)
    return model_advanced.model_sampling_sd3(target_unet, value, multiplier=getattr(base_ms, 'multiplier', 1000))


def hires(p, family, unet, objects, latent, variant=None, dual=None, firstpass_image=None, skip_nextjob=False, vae=None, base_ms=None, base_scheduled=None, base_groups=None, base_prompts=None, base_neg=None, base_cfg=None, base_steps=None, base_clip_uuid=None, base_lora_hash=None):
    from modules import shared
    from modules_forge import family_controls, prompt_route
    from modules_forge.comfy_recipes import model_advanced

    base_edit_refs = getattr(p, '_edit_reference_latents', None)
    base_extra_sig = _extra_network_signature(p)
    p.is_hr_pass = True
    try:
        if getattr(p, 'hr_checkpoint_info', None) is not None:
            notice(p, f'{label(family)} runs the hires pass on the loaded model: the hires checkpoint does not apply')
        latent = upscale(p, family, objects.vae if vae is None else vae, latent, firstpass_image=firstpass_image)
        if firstpass_image is not None:
            batch_size = len(getattr(p, 'seeds', None) or [0])
            if batch_size > 1:
                latent = latent.expand(batch_size, *latent.shape[1:]).contiguous()
        width, height = (side * family.latent['spatial'] for side in (latent.shape[-1], latent.shape[-2]))
        if base_ms is None:
            orig_unet = getattr(getattr(getattr(p, 'sd_model', None), 'forge_objects_original', None), 'unet', None) or objects.unet
            base_ms = orig_unet.get_model_object('model_sampling')
        hr_mu_opt = getattr(p, 'hr_mu_by_resolution', None)
        raw_hr_shift = getattr(p, 'hr_shift', None)
        hr_shift_val = float(raw_hr_shift) if raw_hr_shift is not None and float(raw_hr_shift) > 0 else None
        spec = family_controls.mu_default(family, variant)
        if hr_mu_opt is not None and spec is None:
            notice(p, f'{label(family)} does not support Mu by resolution in hires fix: Hires Mu by resolution is ignored')
            no_effect(p, 'Hires Mu by resolution')
        if getattr(p, 'hr_ztsnr', None) is not None:
            notice(p, f'{label(family)} does not use Zero Terminal SNR in hires fix: Hires Zero Terminal SNR is ignored')
            no_effect(p, 'Hires Zero Terminal SNR')
        if spec is None:
            hr_mu_enabled = False
        elif hr_mu_opt is True:
            hr_mu_enabled = True
        elif hr_mu_opt is False:
            hr_mu_enabled = False
        else:
            hr_mu_enabled = False if hr_shift_val is not None else getattr(p, 'mu_by_resolution', None) is not False

        if hr_mu_enabled:
            mu = resolution_mu(spec, width, height)
            if hr_mu_opt is True and hr_shift_val is not None:
                notice(p, f'{label(family)} takes its hires mu from the hires size, {mu:g} at {width}x{height}: Hires Mu by resolution overrides Hires Shift ({hr_shift_val:g})')
            first = resolution_mu(spec, p.width, p.height)
            if hr_mu_opt is True or (mu != first and getattr(unet.get_model_object('model_sampling'), 'shift', None) == first):
                unet = model_advanced.model_sampling_flux(unet, mu, mu, width, height)
                if dual is not None:
                    dual = (model_advanced.model_sampling_flux(dual[0], mu, mu, width, height), *dual[1:])
                p.extra_generation_params['Hires Mu'] = mu
                if hr_mu_opt is True:
                    p.extra_generation_params['Hires Mu by resolution'] = True
        elif hr_shift_val is not None or (hr_mu_opt is False and spec is not None):
            raw_base_shift = getattr(p, 'shift', None)
            target_val = (
                hr_shift_val if hr_shift_val is not None
                else (float(raw_base_shift) if raw_base_shift is not None and float(raw_base_shift) > 0 else getattr(base_ms, 'shift', None))
            )
            if family_controls.shift_label(base_ms) is None:
                if hr_shift_val is not None:
                    notice(p, f'{label(family)} takes no shift in hires fix: Hires Shift ({hr_shift_val:g}) does not apply')
                    no_effect(p, 'Hires Shift')
            elif target_val is not None:
                target_f = float(target_val)
                unet = _apply_shift_value(unet, target_f, width, height, base_ms)
                if dual is not None:
                    dual = (_apply_shift_value(dual[0], target_f, width, height, base_ms), *dual[1:])
                p.extra_generation_params['Hires Shift'] = target_f
                if hr_mu_opt is False and spec is not None:
                    p.extra_generation_params['Hires Mu by resolution'] = False
        steps, cfg = p.hr_second_pass_steps or p.steps, 1.0 if p.hr_cfg < 0 else p.hr_cfg or p.cfg_scale
        p.extra_generation_params['Hires CFG Scale'] = cfg
        if not skip_nextjob:
            shared.state.nextjob()
        hr_prompts = getattr(p, 'hr_prompts', None) or p.prompts
        hr_neg = getattr(p, 'hr_negative_prompts', None) or p.negative_prompts
        groups = batches(hr_prompts, hr_neg)
        edit_refs_changed = False
        if getattr(family, 'cls', None) in ('Flux2', 'Anima'):
            hr_edit_refs = edit_references(p, family, objects.clip, vae, size=(width, height), hires=True)
            edit_refs_changed = not _edit_latents_equal(hr_edit_refs, base_edit_refs)
            p._edit_reference_latents = hr_edit_refs
        hr_extra_sig = _extra_network_signature(p)
        cur_clip_uuid = getattr(getattr(getattr(objects, 'clip', None), 'patcher', None), 'patches_uuid', None)
        cur_lora_hash = getattr(p.sd_model, 'current_lora_hash', None)
        route = prompt_route.route(p.sd_model)
        can_reuse_base = (
            base_scheduled is not None
            and base_groups == groups
            and base_prompts == hr_prompts
            and base_neg == hr_neg
            and not edit_refs_changed
            and hr_extra_sig == base_extra_sig
            and (base_clip_uuid is None or cur_clip_uuid == base_clip_uuid)
            and (base_lora_hash is None or cur_lora_hash == base_lora_hash)
            and getattr(p, 'hr_checkpoint_info', None) is None
            and getattr(p, '_reference_encoder', _UNSET) in (_UNSET, None)
            and not (steps != base_steps and any(_prompt_has_schedule(route, hr_prompts[g[0]]) or _prompt_has_schedule(route, hr_neg[g[0]]) for g in groups))
            and (
                getattr(family, 'negative_cond', None) == 'zero'
                or _can_skip_uncond_at_cfg1(p, family, cfg, unet=unet, is_hr=True)
                == _can_skip_uncond_at_cfg1(p, family, base_cfg, unet=unet, is_hr=False)
            )
        )
        if can_reuse_base:
            scheduled = [_clone_scheduled(part) for part in base_scheduled]
        else:
            scheduled = [conds(p, objects.clip, hr_prompts[g[0]], hr_neg[g[0]], steps, variant, cfg=cfg, unet=unet) for g in groups]
        return passes(p, family, unet, latent, groups, scheduled, steps, cfg, sampler_name(p.hr_sampler_name or p.sampler_name),
                      scheduler_name(p.hr_scheduler or p.scheduler), p.denoising_strength, hires=True, dual=dual)
    finally:
        p.is_hr_pass = False
        p._edit_reference_latents = base_edit_refs


def cold_start(unet):
    # HiDream-O1 keeps the prompt prefix K/V between calls, so a generation would depend on the previous one
    clear = getattr(getattr(unet.model, 'diffusion_model', None), 'clear_kv_cache', None)
    if clear is not None:
        clear()


def post_decode(p, family, pixels):
    import inspect
    import torch
    from modules_forge import family_hints

    for name, function, args in active(p, family, 'post_decode'):
        spec = family_hints.RECIPES[name]
        takes = inspect.signature(function).parameters
        fixed = {}
        if 'reference' in takes:
            refs = getattr(p, '_reference_pixels', None)
            if not refs and getattr(p, 'reference_images', None):
                refs = [read_input('reference_images[0]', picture, p.reference_images[0])]
            if not refs:
                continue
            fixed['reference'] = refs[0]
        if 'mask' in takes and 'mask' not in args and getattr(p, 'image_mask', None) is not None:
            fixed['mask'] = p.image_mask if isinstance(p.image_mask, torch.Tensor) else mask_frames(p.image_mask)
        pixels = call(name, function, pixels, **keywords(name, fixed, args))
        p.extra_generation_params.update(recipe_infotext(spec, name, function, args))
    return pixels


def generate(p):
    try:
        return _generate(p)
    finally:
        p._edit_reference_latents = None
        p._reference_encoder = _UNSET


def _generate(p):
    import torch
    from modules import shared
    from modules.processing import DecodedSamples
    from modules_forge import family_controls, feature_gate, media, prompt_route

    family = p.sd_model.family
    p.native_seconds = None
    p._reference_pixels = None
    cls = getattr(family, 'cls', None)
    if cls in ('Flux2', 'Anima') or cls in _INIT_REFERENCE_OPTIONS:
        for key in ('Reference images', 'Init image reference', 'Hires reference images', 'Klein reference resolution',
                    'QwenImage21 reference resolution', 'Krea 2 reference method', 'Reference max side', 'MOSS edit format', 'MOSS edit image strength',
                    *[entry[2] for entry in _INIT_REFERENCE_OPTIONS.values()]):
            p.extra_generation_params.pop(key, None)
    if getattr(p, 'init_latent', None) is None:
        p.native_inpaint_cond = None
    stop_audio(family, txt2img=getattr(p, 'init_latent', None) is None)
    check(family, p.sampler_name, p.scheduler)
    if family.seed_required and p.seed is None:
        raise ValueError(f'{label(family)} needs an integer seed, -1 for a random one: the request has none')
    if family.max_batch and p.batch_size > family.max_batch:
        raise ValueError(f'{label(family)} takes a batch size of at most {family.max_batch}: the request asks for {p.batch_size}')
    raw_variant = getattr(p, 'variant', None)
    variant = family_controls.resolve_variant(family, raw_variant) if raw_variant else family_controls.detect_variant(family, getattr(getattr(p.sd_model, 'sd_checkpoint_info', None), 'filename', None))
    if raw_variant and variant:
        p.variant = variant
    spec = (family.variants or {}).get(variant) or {}
    needs = spec.get('recipe')
    if needs is not None and recipe(needs) is None:
        raise ValueError(f'{label(family)} {variant} needs its {needs} recipe, not available yet')
    p.variant_recipe, p.variant_recipes = needs, (spec.get('defaults') or {}).get('recipes')
    hires_fix, audio = getattr(p, 'enable_hr', False), family.kind == 'audio'
    if hires_fix and audio:
        notice(p, f'{label(family)} makes audio: hires fix does not apply')
        no_effect(p, 'Hires fix')
        hires_fix = False
    firstpass_image = getattr(p, 'firstpass_image', None) if hires_fix else None
    if hires_fix:
        check(family, p.hr_sampler_name or p.sampler_name, p.hr_scheduler or p.scheduler)
        if firstpass_image is not None and family.kind != 'image':
            pending(f'hires fix of a finished image ({label(family)})')
    from modules import sd_samplers_common
    _, ref_sampler_chk, ref_scheduler_chk = sd_samplers_common.get_refiner_overrides(p)
    if ref_sampler_chk is not None or ref_scheduler_chk is not None:
        check(family, ref_sampler_chk or p.sampler_name, ref_scheduler_chk or p.scheduler)
    feature_gate.check_video(p, family)
    enhance(p, family)
    objects = p.sd_model.forge_objects
    tiling = bool(getattr(p, 'tiling', False))
    if tiling and audio:
        notice(p, f'{label(family)} makes audio: tiling does not apply')
        no_effect(p, 'Tiling')
        p.extra_generation_params['Tiling'] = None
        tiling = False
    elif tiling and not supports_tiling(family, objects.unet):
        notice(p, f'{label(family)} does not support seamless tiling: tiling does not apply')
        no_effect(p, 'Tiling')
        p.extra_generation_params['Tiling'] = None
        tiling = False
    if (getattr(p, 'seed_resize_from_w', 0) or 0) > 0 and (getattr(p, 'seed_resize_from_h', 0) or 0) > 0:
        notice(p, f'{label(family)} does not support seed resize: Resize seed from width/height is ignored')
        no_effect(p, 'Seed resize')
    vae = apply_vae_tiling(objects.vae, tiling)
    cold_start(objects.unet)
    if audio:
        # scripts that read the size see the waveform image of the gallery
        p.width, p.height = media.WAVEFORM_SIZE
    if firstpass_image is not None:
        import numpy
        pristine_ms = objects.unet.get_model_object('model_sampling')
        has_hr_override = (
            (getattr(p, 'hr_shift', None) is not None and float(p.hr_shift) > 0)
            or getattr(p, 'hr_mu_by_resolution', None) is not None
        )
        p.sd_model.forge_objects.unet = shift(p, family, objects.unet, variant, silent_notices=has_hr_override)
        if getattr(p, 'scripts', None) is not None:
            p.scripts.process_before_every_sampling(p, native_gallery=True)
        high_script_unet = p.sd_model.forge_objects.unet
        unet = apply_unet_tiling(recipes(p, family, high_script_unet), tiling)
        dual = prepare_low_expert(p, family, variant, tiling=tiling, script_unet=high_script_unet)
        firstpass_rgb = firstpass_image.convert('RGB')
        init_samples = None
        if getattr(p, 'latent_scale_mode', None) is not None:
            arr = numpy.moveaxis(numpy.array(firstpass_rgb, dtype=numpy.float32) / 255.0, 2, 0)
            init_samples = encode(vae, torch.from_numpy(arr).unsqueeze(0))
        samples = hires(p, family, unet, objects, init_samples, variant, dual=dual, firstpass_image=firstpass_rgb,
                        skip_nextjob=True, vae=vae, base_ms=pristine_ms)
        hr_prompts = getattr(p, 'hr_prompts', None) or p.prompts
        hr_neg = getattr(p, 'hr_negative_prompts', None) or p.negative_prompts
        groups = batches(hr_prompts, hr_neg)
    else:
        found = video_cond(p, family)
        if found is not None and p.batch_size > 1:
            raise ValueError(f'{label(family)} takes a batch size of 1 with its video conditioning recipe: the request asks for {p.batch_size}')
        groups = batches(p.prompts, p.negative_prompts)
        p_seeds = getattr(p, 'seeds', None)
        scheduled, group_seconds = [], []
        if cls in ('Flux2', 'Anima'):
            p._edit_reference_latents = edit_references(p, family, objects.clip, vae, init=getattr(p, 'init_latent', None))
        elif getattr(p, '_init_reference', None) is not None or cls == 'MOSSImage' and init_reference_option(family) != 'Disable':
            p._reference_encoder = references(p, family, vae)
        base_clip_uuid = getattr(getattr(getattr(objects, 'clip', None), 'patcher', None), 'patches_uuid', None)
        base_lora_hash = getattr(p.sd_model, 'current_lora_hash', None)
        for g in groups:
            g_sec = [None]
            g_seed = int(p_seeds[g[0]]) if p_seeds and g[0] < len(p_seeds) else (int(p_seeds[0]) if p_seeds else int(getattr(p, 'seed', 0) or 0))
            scheduled.append(conds(p, objects.clip, p.prompts[g[0]], p.negative_prompts[g[0]], p.steps, variant, seed=g_seed, on_seconds=lambda s, box=g_sec: box.__setitem__(0, s), cfg=p.cfg_scale, unet=objects.unet))
            group_seconds.append(g_sec[0])
        per_group_audio = audio and len(groups) > 1 and len(set(group_seconds)) > 1
        if not per_group_audio and group_seconds and group_seconds[0] is not None:
            p.native_seconds = group_seconds[0]
        made = conditioned_video(p, family, objects, scheduled[0], found)
        positive, negative = (prompt_route.flat(x) for x in scheduled[0])
        size, init = (None, None, None) if audio else fit(p, family), getattr(p, 'init_latent', None)
        if per_group_audio:
            group_latents, group_durations = [], []
            for g, sec in zip(groups, group_seconds):
                group_latents.append(audio_latent(p, family, variant, batch_size=len(g), group_seconds=sec))
                group_durations.append(p.native_duration)
            made_audio = group_latents[0]
            latent = made_audio['samples']
        else:
            made_audio = audio_latent(p, family, variant) if audio else {}
            latent = made_audio['samples'] if audio else init if init is not None else p.video_latent if p.video_latent is not None else empty_latent(family, p.batch_size, *size)
        pristine_ms = objects.unet.get_model_object('model_sampling')
        p.sd_model.forge_objects.unet = shift(p, family, objects.unet, variant)
        pre_script_ms = p.sd_model.forge_objects.unet.object_patches.get('model_sampling')
        if p.scripts is not None:
            p.scripts.process_before_every_sampling(p, x=latent, noise=latent, c=positive, uc=negative)
        high_script_unet = p.sd_model.forge_objects.unet
        ams_replaced_ms = high_script_unet.object_patches.get('model_sampling') is not pre_script_ms
        unet = apply_unet_tiling(recipes(p, family, high_script_unet), tiling)
        dual = prepare_low_expert(p, family, variant, tiling=tiling, script_unet=high_script_unet, propagate_model_sampling=ams_replaced_ms)
        if per_group_audio:
            import comfy.sample
            from modules_forge import sampling_host
            p_seeds_list = p_seeds or [0]
            p_subseeds = getattr(p, 'subseeds', None)
            sub_strength = float(getattr(p, 'subseed_strength', 0.0) or 0.0)
            samples = []
            for group, part, made_i, dur_i in zip(groups, scheduled, group_latents, group_durations):
                p.native_duration = dur_i
                sub_seeds = [int(p_seeds_list[i]) for i in group if i < len(p_seeds_list)] or [int(p_seeds_list[0])]
                sub_subseeds = ([int(p_subseeds[i]) for i in group if i < len(p_subseeds)] or None) if p_subseeds else None
                temporal_i = made_i.get('downscale_ratio_temporal')
                sub_i = comfy.sample.fix_empty_latent_channels(unet, made_i['samples'], **({} if temporal_i is None else {'downscale_ratio_temporal': temporal_i}))
                noise_i = sampling_host.prepare_batch_noise(sub_i, sub_seeds[0], sub_seeds, subseeds=sub_subseeds, subseed_strength=sub_strength)
                samples.append(sample(p, family, unet, part, sub_i, p.steps, p.cfg_scale, sampler_name(p.sampler_name), scheduler_name(p.scheduler), 1.0, noise_i, None, group, temporal=temporal_i, dual=dual))
        elif family.stages is not None and init is None and size[2] is not None:
            samples = staged(p, family, unet, objects, scheduled, size, sampler_name(p.sampler_name), scheduler_name(p.scheduler))
        else:
            samples = passes(p, family, unet, latent, groups, scheduled, p.steps, p.cfg_scale, sampler_name(p.sampler_name), scheduler_name(p.scheduler),
                             1.0 if init is None else p.denoising_strength, getattr(p, 'denoise_mask', None) if made is None else made.get('noise_mask'),
                             temporal=made_audio.get('downscale_ratio_temporal'), dual=dual)
        if hires_fix and not (shared.state.interrupted or shared.state.skipped):
            samples = hires(
                p, family, unet, objects, samples, variant, dual=dual, vae=vae, base_ms=pristine_ms,
                base_scheduled=scheduled, base_groups=groups, base_prompts=p.prompts, base_neg=p.negative_prompts,
                base_cfg=p.cfg_scale, base_steps=p.steps,
                base_clip_uuid=base_clip_uuid, base_lora_hash=base_lora_hash,
            )
            hr_prompts = getattr(p, 'hr_prompts', None) or p.prompts
            hr_neg = getattr(p, 'hr_negative_prompts', None) or p.negative_prompts
            groups = batches(hr_prompts, hr_neg)
    if getattr(p, 'trim_latent', 0):
        samples = call('trim_video_latent', recipe('trim_video_latent'), {'samples': samples}, p.trim_latent)['samples']
    if audio:
        return DecodedSamples(waves(p, family, objects, samples))
    exact_parity = bool(getattr(shared.opts, 'batch_seed_exact_parity', True))
    pixels = _decode_rows(vae, samples, family.decode_tiled, exact_parity=exact_parity)
    pixels = post_decode(p, family, pixels)
    out = DecodedSamples(images(p, pixels))
    if getattr(p, 'native_frames', None):
        decode_audio(p, family, objects, samples)
    return out
