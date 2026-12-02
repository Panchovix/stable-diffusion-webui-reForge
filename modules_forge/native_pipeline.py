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
    pending('the text route')


def empty_latent(p, family):
    pending('the empty latent')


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
    latent = empty_latent(p, family)
    samples = sampling_host.sample_native(objects.unet, positive, negative, latent, seed=p.seeds[0], sampler=sampler_name(p),
                                          steps=p.steps, scheduler=scheduler_name(p), cfg=p.cfg_scale)
    return DecodedSamples(decode(objects.vae, samples))
