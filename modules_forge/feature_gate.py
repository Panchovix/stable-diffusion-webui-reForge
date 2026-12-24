import collections
import os

Gate = collections.namedtuple('Gate', ['name', 'needs', 'enabled', 'mode'], defaults=[None])

CAPS = {
    'unet_blocks': ('unet_blocks', True, 'UNet blocks'),
    'latent_4d': ('latent_dims', 4, '4D latents'),
    'discrete_timesteps': ('flow', False, 'discrete timesteps'),
    'clip_text': ('clip', True, 'a CLIP text encoder'),
}

GATES = {
    'Classic UNet Tweaks': Gate('Classic UNet Tweaks', ('unet_blocks',), (0, 7, 10, 15, 23, 27, 32, 40, 46)),
    'CFG & Guidance': Gate('Advanced Model Sampling', ('model_sampling',), (39,), mode=40),
    'FreeU Integrated': Gate('FreeU', ('unet_blocks',), (0,)),
    'SelfAttentionGuidance Integrated': Gate('SAG', ('unet_blocks',), (0,)),
    'HyperTile Integrated': Gate('HyperTile', ('unet_blocks',), (0,)),
    'Kohya HRFix Integrated': Gate('Kohya HRFix', ('unet_blocks',), (0,)),
    'MultiDiffusion Integrated': Gate('MultiDiffusion', ('spatial_2d',), (0,)),
    'LatentModifier Integrated': Gate('Latent Modifier', ('latent_4d', 'discrete_timesteps'), (0, 4, 9, 17, 23)),
    'Advanced Model Sampling for reForge': Gate('Advanced Model Sampling', ('model_sampling',), (0,), mode=1),
}

HOOKS = ('process', 'before_process_batch', 'process_batch', 'process_before_every_sampling', 'post_sample')

VERIFIED_THIRD_PARTY = (
    ('forge couple*', frozenset({'Anima'})),
    ('regional prompter*', frozenset({'Anima', 'MOSSImage', 'Krea2'})),
    ('differential regional prompter*', frozenset({'Anima', 'MOSSImage', 'Krea2'})),
    ('lora block weight*', frozenset({'Anima', 'MOSSImage', 'Krea2', 'Flux', 'FluxSchnell', 'Flux2'})),
    ('adetailer*', frozenset({'Anima', 'MOSSImage'})),
    ('snapref*', frozenset({'Anima', 'MOSSImage'})),
    ('dynamic prompts v*', '*'),
    ('cads*', '*'),
)


def is_verified_script(title, family):
    import fnmatch

    if getattr(family, 'verified', False):
        return True
    low = (title or '').strip().lower()
    name = getattr(family, 'name', None)
    for pattern, targets in VERIFIED_THIRD_PARTY:
        if fnmatch.fnmatchcase(low, pattern):
            return targets == '*' or name in targets
    return False


def switched_on(args, enabled):
    return [i for i in enabled if i < len(args) and args[i]]


def timestep_scale(model_sampling):
    import torch

    return float(model_sampling.timestep(torch.tensor([0.5]))[0]) / 0.5


def sampling_problem(script, args, family, unet, label):
    import types
    import comfy.model_sampling

    before = unet.get_model_object('model_sampling')
    if not isinstance(before, comfy.model_sampling.CONST):
        return None
    if family.model_type == 'FLOW_AV':
        return 'it would replace the video and audio shifts of the model'
    trial = types.SimpleNamespace(sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=unet)), extra_generation_params={})
    try:
        script.process_before_every_sampling(trial, *args)
        after = trial.sd_model.forge_objects.unet.get_model_object('model_sampling')
    except Exception as e:
        return f'it fails on this model ({type(e).__name__}: {e})'
    if not isinstance(after, comfy.model_sampling.CONST):
        return 'it is not a flow mode'
    have, want = timestep_scale(after), timestep_scale(before)
    if have != want:
        return f'it would scale the timestep by {have:g} and {label} uses {want:g}' + (', use the Aura Flow mode' if want == 1 else '')
    return None


def third_party(script):
    from modules import paths_internal, scripts

    root = os.path.join(os.path.abspath(paths_internal.extensions_dir), '')
    return os.path.abspath(script.filename or '').startswith(root) and any(getattr(type(script), hook, None) is not getattr(scripts.Script, hook) for hook in HOOKS)


def _missing_caps(family, needs):
    missing = []
    for need in needs:
        if need == 'spatial_2d':
            if not (family.caps.get('latent_dims') in (4, 5) and not family.caps.get('nested', False)):
                missing.append('4D or 5D non-nested latents')
        elif need in CAPS and family.caps.get(CAPS[need][0]) != CAPS[need][1]:
            missing.append(CAPS[need][2])
    return missing


def apply(p, alwayson):
    from modules_forge import native_pipeline

    if not native_pipeline.applies(p.sd_model):
        return
    family = p.sd_model.family
    label = native_pipeline.label(family)
    args = list(p.script_args or ())
    skipped, others = [], []
    for script in alwayson:
        gate = GATES.get(script.title())
        own = args[script.args_from:script.args_to] if script.args_from is not None else []
        if gate is None:
            if third_party(script):
                others.append(script.title())
            continue
        on = switched_on(own, gate.enabled)
        if not on:
            continue
        missing = _missing_caps(family, gate.needs)
        reason = f"it needs {' and '.join(missing)}" if missing else sampling_problem(script, own, family, p.sd_model.forge_objects.unet, label) if 'model_sampling' in gate.needs else None
        if reason is None:
            continue
        mode = f' in {own[gate.mode]} mode' if gate.mode is not None else ''
        native_pipeline.notice(p, f'{gate.name}{mode} has no effect on {label}: {reason}. Skipped')
        skipped.append(gate.name)
        for i in on:
            args[script.args_from + i] = False
    if skipped:
        p.script_args = type(p.script_args)(args)
    if p.get_token_merging_ratio() and not family.caps.get('unet_blocks'):
        native_pipeline.notice(p, f'ToMe has no effect on {label}: it needs UNet blocks. Skipped')
        skipped.append('ToMe')
    if skipped:
        p.extra_generation_params['No effect on this family'] = ', '.join(skipped)
    if others and not family.verified:
        unverified = [title for title in others if not is_verified_script(title, family)]
        if unverified:
            native_pipeline.notice(p, f"{label} is not verified with third-party scripts, they run on it as they are: {', '.join(unverified)}")


def check_video(p, family):
    from modules_forge import native_pipeline

    # one frame is a still image, as in native_pipeline.fit
    frames = getattr(p, 'frames', None)
    if family.kind not in ('video', 'av') or family.frames_rule is None or not frames or frames == 1:
        return
    inpaint = getattr(p, 'image_mask', None) is not None or getattr(p, 'denoise_mask', None) is not None
    img2img = not inpaint and (getattr(p, 'init_latent', None) is not None or bool(getattr(p, 'init_images', None)))
    used = [name for name, on in (('hires fix', getattr(p, 'enable_hr', False)), ('img2img', img2img), ('inpaint', inpaint)) if on]
    if used:
        raise ValueError(f"{native_pipeline.label(family)} does not run hires fix, img2img or inpaint on a video: the request asks for {' and '.join(used)} with {frames} frames, 1 frame makes a still image")
