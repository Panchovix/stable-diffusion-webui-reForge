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


def sampler_name(p):
    import comfy.samplers
    from modules import sd_samplers, sd_samplers_kdiffusion

    name = next((funcname.removeprefix("sample_") + ("_" + options["solver_type"] if "solver_type" in options else "")
                 for title, funcname, aliases, options in sd_samplers_kdiffusion.samplers_k_diffusion
                 if title == p.sampler_name and isinstance(funcname, str)), None)
    if name is not None:
        return name
    config = sd_samplers.all_samplers_map.get(p.sampler_name)
    names = [p.sampler_name, *(config.aliases if config is not None else []), p.sampler_name.lower().replace(' ', '_')]
    return next((x for x in names if x in comfy.samplers.SAMPLER_NAMES), p.sampler_name)


def scheduler_name(p):
    from modules import sd_schedulers

    name = sd_schedulers.schedulers_map[p.scheduler].name
    return {"automatic": "normal", "ddim": "ddim_uniform"}.get(name, name)


def conds(p, clip):
    from modules_forge import prompt_route

    family = p.sd_model.family
    route = prompt_route.route(p.sd_model)
    p.extra_generation_params['Text route'] = route
    if len(set(p.prompts)) > 1 or len(set(p.negative_prompts)) > 1:
        notice(p, f'{label(family)} takes one prompt per batch for now: the first prompt and negative prompt go to every image')
    prompt, negative = p.prompts[0], p.negative_prompts[0]
    for text in prompt_route.notices(route, label(family), prompt, negative):
        notice(p, text)
    return [prompt_route.encode(clip, route, text) for text in (prompt, negative)]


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
    if not frames or rule is None:
        return width, height, None
    aligned = max(frames, rule['offset'])
    aligned += -(aligned - rule['offset']) % rule['step']
    if aligned != frames:
        notice(p, f"{label(family)} makes {rule['step']}k+{rule['offset']} frames: {frames} frames run as {aligned}")
        p.frames = aligned
    return width, height, aligned


def empty_latent(family, batch_size, width, height, frames=None):
    import torch

    latent = family.latent
    if latent['dimensions'] not in (2, 3):
        pending(f"{latent['dimensions']}D latents ({label(family)})")
    ratio = latent['spatial']
    time = [latent_frames(family, frames)] if latent['dimensions'] == 3 else []
    return torch.zeros([batch_size, latent['channels'], *time, height // ratio, width // ratio])


def decode(vae, samples):
    pending('the decode')


def generate(p):
    from modules.processing import DecodedSamples
    from modules_forge import sampling_host

    family = p.sd_model.family
    if getattr(p, 'init_images', None) is not None:
        pending(f'img2img ({label(family)})')
    if getattr(p, 'enable_hr', False):
        pending(f'hires fix ({label(family)})')
    objects = p.sd_model.forge_objects
    positive, negative = conds(p, objects.clip)
    latent = empty_latent(family, p.batch_size, *fit(p, family))
    samples = sampling_host.sample_native(objects.unet, positive, negative, latent, seed=p.seeds[0], sampler=sampler_name(p),
                                          steps=p.steps, scheduler=scheduler_name(p), cfg=p.cfg_scale)
    return DecodedSamples(decode(objects.vae, samples))
