import contextlib
import copy
import hashlib
import logging
import weakref

import torch
from torch import nn

from comfy.model_sampling import ModelSamplingDiscrete, rescale_zero_terminal_snr_sigmas
from k_diff.k_diffusion import sampling, utils

logger = logging.getLogger(__name__)
_generations = {}
_ztsnr_tables = {}
_pristine_alphas = {}
_pristine_hashes = weakref.WeakKeyDictionary()


class DiscreteSchedule(nn.Module):
    """A mapping between continuous noise levels (sigmas) and a list of discrete noise
    levels."""

    def __init__(self, sigmas, quantize):
        super().__init__()
        self.register_buffer('sigmas', sigmas)
        self.register_buffer('log_sigmas', sigmas.log())
        self.quantize = quantize

    @property
    def sigma_min(self):
        return self.sigmas[0]

    @property
    def sigma_max(self):
        return self.sigmas[-1]

    def get_sigmas(self, n=None):
        if n is None:
            return sampling.append_zero(self.sigmas.flip(0))
        t_max = len(self.sigmas) - 1
        t = torch.linspace(t_max, 0, n, device=self.sigmas.device)
        return sampling.append_zero(self.t_to_sigma(t))

    def sigma_to_t(self, sigma, quantize=None):
        quantize = self.quantize if quantize is None else quantize
        log_sigma = sigma.log()
        dists = log_sigma - self.log_sigmas[:, None]
        if quantize:
            return dists.abs().argmin(dim=0).view(sigma.shape)
        low_idx = dists.ge(0).cumsum(dim=0).argmax(dim=0).clamp(max=self.log_sigmas.shape[0] - 2)
        high_idx = low_idx + 1
        low, high = self.log_sigmas[low_idx], self.log_sigmas[high_idx]
        w = (low - log_sigma) / (low - high)
        w = w.clamp(0, 1)
        t = (1 - w) * low_idx + w * high_idx
        return t.view(sigma.shape)

    def t_to_sigma(self, t):
        t = t.float()
        low_idx, high_idx, w = t.floor().long(), t.ceil().long(), t.frac()
        log_sigma = (1 - w) * self.log_sigmas[low_idx] + w * self.log_sigmas[high_idx]
        return log_sigma.exp()


class DiscreteEpsDDPMDenoiser(DiscreteSchedule):
    """A wrapper for discrete schedule DDPM models that output eps (the predicted
    noise)."""

    def __init__(self, model, alphas_cumprod, quantize):
        super().__init__(((1 - alphas_cumprod) / alphas_cumprod) ** 0.5, quantize)
        self.inner_model = model
        self.sigma_data = 1.

    def get_scalings(self, sigma):
        c_out = -sigma
        c_in = 1 / (sigma ** 2 + self.sigma_data ** 2) ** 0.5
        return c_out, c_in

    def get_eps(self, *args, **kwargs):
        return self.inner_model(*args, **kwargs)

    def loss(self, input, noise, sigma, **kwargs):
        c_out, c_in = [utils.append_dims(x, input.ndim) for x in self.get_scalings(sigma)]
        noised_input = input + noise * utils.append_dims(sigma, input.ndim)
        eps = self.get_eps(noised_input * c_in, self.sigma_to_t(sigma), **kwargs)
        return (eps - noise).pow(2).flatten(1).mean(1)

    def forward(self, input, sigma, **kwargs):
        c_out, c_in = [utils.append_dims(x, input.ndim) for x in self.get_scalings(sigma)]
        eps = self.get_eps(input * c_in, self.sigma_to_t(sigma), **kwargs)
        return input + eps * c_out


class CompVisDenoiser(DiscreteEpsDDPMDenoiser):
    """A wrapper for CompVis diffusion models."""

    def __init__(self, model, quantize=False, device=None):
        super().__init__(model, model.alphas_cumprod.to(device=device), quantize=quantize)

        # Add model_patcher for compatibility with Comfy samplers (DPM++ SDE, etc.)
        # This allows samplers to access model_sampling via model.inner_model.model_patcher.get_model_object('model_sampling')
        if hasattr(model, 'forge_objects') and hasattr(model.forge_objects, 'unet'):
            self.model_patcher = model.forge_objects.unet
        else:
            self.model_patcher = None

    def get_eps(self, *args, **kwargs):
        return self.inner_model.apply_model(*args, **kwargs)


class DiscreteVDDPMDenoiser(DiscreteSchedule):
    """A wrapper for discrete schedule DDPM models that output v."""

    def __init__(self, model, alphas_cumprod, quantize):
        super().__init__(((1 - alphas_cumprod) / alphas_cumprod) ** 0.5, quantize)
        self.inner_model = model
        self.sigma_data = 1.

    def get_scalings(self, sigma):
        c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        c_out = -sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2) ** 0.5
        c_in = 1 / (sigma ** 2 + self.sigma_data ** 2) ** 0.5
        return c_skip, c_out, c_in

    def get_v(self, *args, **kwargs):
        return self.inner_model(*args, **kwargs)

    def loss(self, input, noise, sigma, **kwargs):
        c_skip, c_out, c_in = [utils.append_dims(x, input.ndim) for x in self.get_scalings(sigma)]
        noised_input = input + noise * utils.append_dims(sigma, input.ndim)
        model_output = self.get_v(noised_input * c_in, self.sigma_to_t(sigma), **kwargs)
        target = (input - c_skip * noised_input) / c_out
        return (model_output - target).pow(2).flatten(1).mean(1)

    def forward(self, input, sigma, **kwargs):
        c_skip, c_out, c_in = [utils.append_dims(x, input.ndim) for x in self.get_scalings(sigma)]
        return self.get_v(input * c_in, self.sigma_to_t(sigma), **kwargs) * c_out + input * c_skip


class CompVisVDenoiser(DiscreteVDDPMDenoiser):
    """A wrapper for CompVis diffusion models that output v."""

    def __init__(self, model, quantize=False, device=None):
        super().__init__(model, model.alphas_cumprod.to(device=device), quantize=quantize)

        if hasattr(model, 'forge_objects') and hasattr(model.forge_objects, 'unet'):
            self.model_patcher = model.forge_objects.unet
        else:
            self.model_patcher = None

    def get_v(self, x, t, cond, **kwargs):
        return self.inner_model.apply_model(x, t, cond)


def use_img2img_fix_steps(p=None, hires=False, fix_steps=None):
    """Match A1111 setup_img2img_steps: exact steps on Hires/Comfy direct calls, opts.img2img_fix_steps on img2img."""
    if fix_steps is not None:
        return bool(fix_steps)
    if hires or p is None or bool(getattr(p, "is_hr_pass", False)):
        return True
    override_settings = getattr(p, "override_settings", None)
    if isinstance(override_settings, dict) and "img2img_fix_steps" in override_settings:
        return bool(override_settings["img2img_fix_steps"])
    from modules import shared
    return bool(getattr(getattr(shared, "opts", None), "img2img_fix_steps", False))


def pass_sigmas(unet, scheduler, steps, denoise, sampler, *, p=None, latent=None, family=None, hires=False, fix_steps=None):
    """Pass a pixel size only to schedules that need one, including refiner overrides."""
    kwargs = {"p": p, "hires": hires}
    if fix_steps is not None:
        kwargs["fix_steps"] = fix_steps
    if scheduler == 'flux2':
        from modules import sd_schedulers

        if family is None and p is not None:
            family = getattr(getattr(p, 'sd_model', None), 'family', None)
        spatial = (getattr(family, 'latent', None) or {}).get('spatial')
        if not spatial and family is None:
            fmt = getattr(getattr(unet, 'model', None), 'latent_format', None)
            spatial = getattr(fmt, 'spacial_downscale_ratio', None)
        if spatial and latent is not None and not getattr(latent, 'is_nested', False) and latent.ndim >= 4:
            kwargs['size'] = (latent.shape[-1] * spatial, latent.shape[-2] * spatial)
        elif p is not None:
            kwargs['size'] = sd_schedulers.pass_size(p, hires)
    elif scheduler == 'flow_match':
        from modules_forge.flow_match import validate_sampler
        if not getattr(p, "sampler_noise_scheduler_override", None):
            validate_sampler({"dpm_fast": "DPM fast", "dpm_adaptive": "DPM adaptive"}.get(sampler), steps)
    return native_sigmas(unet.get_model_object("model_sampling"), scheduler, steps, denoise, sampler=sampler, **kwargs)


def native_sigmas(model_sampling, scheduler, steps, denoise=1.0, sampler=None, *, size=None, p=None, hires=False, fix_steps=None):
    import comfy.samplers

    if scheduler not in ("flux2", "flow_match"):
        model_sampling = copy.deepcopy(model_sampling).to("cpu")
    discard_penultimate = sampler in comfy.samplers.KSampler.DISCARD_PENULTIMATE_SIGMA_SAMPLERS
    override = None
    if scheduler == "flow_match":
        from modules import shared

        override = getattr(p, "sampler_noise_scheduler_override", None)
        if p is not None and getattr(shared.opts, "always_discard_next_to_last_sigma", False) and not discard_penultimate:
            discard_penultimate = True
            p.extra_generation_params["Discard penultimate sigma"] = True

    def calculate(n):
        if discard_penultimate:
            n += 1
        if override is not None:
            sigmas = override(n)
        elif scheduler == "flux2":
            from modules.sd_schedulers import flux2_scheduler
            sigmas = flux2_scheduler(n, *(size or ()))
        elif scheduler == "flow_match":
            from modules.sd_schedulers import flow_match_scheduler
            sigmas = flow_match_scheduler(n, model_sampling, p=p, hires=hires)
        else:
            sigmas = comfy.samplers.calculate_sigmas(model_sampling, scheduler, n)
        if discard_penultimate:
            sigmas = torch.cat([sigmas[:-2], sigmas[-1:]])
        return sigmas

    if denoise is None or denoise > 0.9999:
        return calculate(steps)
    if denoise <= 0.0:
        return torch.FloatTensor([])
    if use_img2img_fix_steps(p=p, hires=hires, fix_steps=fix_steps):
        return calculate(int(steps / denoise))[-(steps + 1):]
    sigmas = calculate(steps)
    t_enc = int(min(denoise, 0.999) * steps)
    return sigmas[max(0, len(sigmas) - t_enc - 2):]


def rescale_zero_terminal_snr_abar(alphas_cumprod):
    alphas_bar_sqrt = alphas_cumprod.sqrt()

    # Store old values.
    alphas_bar_sqrt_0 = alphas_bar_sqrt[0].clone()
    alphas_bar_sqrt_T = alphas_bar_sqrt[-1].clone()

    # Shift so the last timestep is zero.
    alphas_bar_sqrt -= (alphas_bar_sqrt_T)

    # Scale so the first timestep is back to the old value.
    alphas_bar_sqrt *= alphas_bar_sqrt_0 / (alphas_bar_sqrt_0 - alphas_bar_sqrt_T)

    # Convert alphas_bar_sqrt to betas
    alphas_bar = alphas_bar_sqrt ** 2  # Revert sqrt
    alphas_bar[-1] = 4.8973451890853435e-08
    return alphas_bar


def apply_alpha_schedule_override(sd_model, alphas_cumprod, p=None, force_apply=False):
    """
    Applies an override to the alpha schedule of the model according to settings.
    - downcasts the alpha schedule to half precision
    - rescales the alpha schedule to have zero terminal SNR
    """
    from modules import shared

    if not hasattr(sd_model, 'alphas_cumprod'):
        return

    sd_model.alphas_cumprod = alphas_cumprod.to(shared.device)

    if shared.opts.use_downcasted_alpha_bar:
        if p is not None:
            p.extra_generation_params['Downcast alphas_cumprod'] = shared.opts.use_downcasted_alpha_bar
        sd_model.alphas_cumprod = sd_model.alphas_cumprod.half().to(shared.device)

    if shared.opts.sd_noise_schedule == "Zero Terminal SNR" or (hasattr(sd_model, 'ztsnr') and sd_model.ztsnr) or force_apply:
        if p is not None and shared.opts.sd_noise_schedule != "Default":
            p.extra_generation_params['Noise Schedule'] = shared.opts.sd_noise_schedule
        sd_model.alphas_cumprod = rescale_zero_terminal_snr_abar(sd_model.alphas_cumprod).to(shared.device)


def table_device():
    from modules import devices

    return devices.device


def a1111_table(sd_model):
    from modules.shared import opts

    denoiser = CompVisVDenoiser if sd_model.parameterization == "v" else CompVisDenoiser
    table = denoiser(sd_model, quantize=opts.enable_quantization, device=table_device())
    if id(sd_model) in _ztsnr_tables:
        table.ztsnr_anchor = (table.sigmas[-1].item(), _ztsnr_tables[id(sd_model)])
    return table


def sigma_max_anchor(p, model_wrap, label, sigma_max):
    from modules.shared import opts

    anchor = getattr(model_wrap, 'ztsnr_anchor', None)
    if anchor is None or anchor[0] != sigma_max:
        return sigma_max
    if opts.ztsnr_pristine_sigma_max:
        p.extra_generation_params["ztsnr pristine sigma max"] = True
        return anchor[1]
    text = f"{label} schedule starts at sigma max {sigma_max:.2f} of the zero terminal SNR table; the setting 'Start schedules anchored on sigma max from the table without zero terminal SNR' starts it at {anchor[1]:.2f}"
    if text not in p.comments:
        logger.warning(text)
        p.comment(text)
    return sigma_max


def lazy_table(model_wrap):
    import comfy.model_sampling

    unet = getattr(getattr(model_wrap.inner_model, 'forge_objects', None), 'unet', None)
    model_sampling = None if unet is None else unet.get_model_object('model_sampling')
    if model_sampling is None or isinstance(model_sampling, comfy.model_sampling.ModelSamplingDiscrete):
        return
    sigmas = model_sampling.sigmas.to(table_device(), copy=True)
    model_wrap.sigmas = sigmas
    model_wrap.log_sigmas = sigmas.log()
    model_wrap.model_patcher = unet


def lcm_alphas_cumprod(alphas_cumprod, timesteps, original_timesteps):
    skip_steps = timesteps // original_timesteps
    alphas_cumprod_valid = torch.zeros((original_timesteps), dtype=torch.float32, device=table_device())
    for x in range(original_timesteps):
        alphas_cumprod_valid[original_timesteps - 1 - x] = alphas_cumprod[timesteps - 1 - x * skip_steps]
    return alphas_cumprod_valid


def table_model_sampling(model_sampling):
    return copy.deepcopy(model_sampling).to(table_device())


def move_alphas_cumprod(sd_model, device):
    alphas_cumprod = sd_model.alphas_cumprod
    sd_model.alphas_cumprod = alphas_cumprod.to(device)
    return weakref.ref(sd_model), alphas_cumprod, sd_model.alphas_cumprod


def restore_alphas_cumprod(moved):
    from modules import sd_models

    sd_model, alphas_cumprod, moved_alphas_cumprod = moved[0](), moved[1], moved[2]
    if sd_model in sd_models.model_data.loaded_sd_models and sd_model.alphas_cumprod is moved_alphas_cumprod:
        sd_model.alphas_cumprod = alphas_cumprod


def doble_ztsnr(rescale, model_sampling):
    return bool(rescale and getattr(model_sampling, 'zsnr', False))


def tabla_al_crear(override, img2img):
    return bool(override and img2img)


def ztsnr_solo_base(base, model):
    return model is base


def ams_no_refiner(ams, refiner):
    return bool(ams and refiner)


def ztsnr_ams_discreto(mode, zsnr):
    return bool(mode == "Discrete" and zsnr)


def sigmas_hash(sigmas):
    return hashlib.sha256(sigmas.numpy().tobytes()).hexdigest()


def modify_alphas_cumprod(p, modifiers):
    import comfy.model_sampling

    sd_model = p.sd_model
    pristine = sd_model.forge_objects.unet.get_model_object('model_sampling')
    if not isinstance(pristine, comfy.model_sampling.ModelSamplingDiscrete):
        return None
    original = sd_model.alphas_cumprod
    alphas_cumprod = original
    for modifier in modifiers:
        alphas_cumprod = modifier(alphas_cumprod)
    model_sampling = copy.deepcopy(pristine)
    ModelSamplingDiscrete.set_sigmas(model_sampling, (((1 - alphas_cumprod) / alphas_cumprod) ** 0.5).to(table_device(), torch.float32))
    sd_model.alphas_cumprod = alphas_cumprod
    _generations[id(p)] = (weakref.ref(sd_model), model_sampling, weakref.ref(pristine))
    return weakref.ref(sd_model), original, model_sampling


def restore_modified_alphas_cumprod(modified):
    from modules import sd_models

    sd_model, original, model_sampling = modified[0](), modified[1], modified[2]
    if sd_model in sd_models.model_data.loaded_sd_models:
        sd_model.alphas_cumprod = original
        unet = sd_model.forge_objects.unet
        if unet.object_patches.get('model_sampling') is model_sampling:
            unet = unet.clone()
            del unet.object_patches['model_sampling']
            sd_model.forge_objects.unet = unet


def patch_unet(p, is_refiner=False, hooks=True):
    ztsnr = _generations.get(id(p))
    if ztsnr is not None and ztsnr_solo_base(ztsnr[0](), p.sd_model):
        unet = p.sd_model.forge_objects.unet.clone()
        unet.add_object_patch('model_sampling', ztsnr[1])
        p.sd_model.forge_objects.unet = unet
        # tables created earlier read model_sampling through the patcher they captured: repoint it when it resolves to the pristine
        model_wrap = getattr(getattr(p, 'sampler', None), 'model_wrap', None)
        if getattr(model_wrap, 'model_patcher', None) is not None and model_wrap.model_patcher.get_model_object('model_sampling') is ztsnr[2]():
            model_wrap.model_patcher = unet
    is_hr = bool(getattr(p, 'is_hr_pass', False))
    raw_hr = getattr(p, 'hr_shift', None) if is_hr else None
    hr_shift_val = float(raw_hr) if raw_hr is not None and float(raw_hr) > 0 else None
    raw_base = getattr(p, 'shift', None)
    base_shift_val = float(raw_base) if raw_base is not None and float(raw_base) > 0 else None
    active_shift = hr_shift_val if hr_shift_val is not None else base_shift_val
    if not is_refiner and active_shift is not None and getattr(p, 'advanced_model_sampling', None) is None:
        import comfy.model_sampling
        ms = p.sd_model.forge_objects.unet.get_model_object('model_sampling')
        if isinstance(ms, comfy.model_sampling.ModelSamplingDiscreteFlow) and type(ms).sigma is comfy.model_sampling.ModelSamplingDiscreteFlow.sigma:
            if active_shift != getattr(ms, 'shift', None):
                from modules_forge.comfy_recipes import model_advanced
                patched_flow = model_advanced.model_sampling_sd3(p.sd_model.forge_objects.unet, active_shift, multiplier=getattr(ms, 'multiplier', 1000))
                p.sd_model.forge_objects.unet = patched_flow
                model_wrap = getattr(getattr(p, 'sampler', None), 'model_wrap', None)
                if getattr(model_wrap, 'model_patcher', None) is not None:
                    model_wrap.model_patcher = patched_flow
                if hasattr(p, 'extra_generation_params') and isinstance(p.extra_generation_params, dict):
                    if hr_shift_val is not None:
                        p.extra_generation_params['Hires Shift'] = hr_shift_val
                    elif not is_hr or 'Shift' not in p.extra_generation_params:
                        p.extra_generation_params['Shift'] = active_shift
            elif hr_shift_val is not None and hasattr(p, 'extra_generation_params') and isinstance(p.extra_generation_params, dict):
                if base_shift_val is not None and hr_shift_val != base_shift_val:
                    p.extra_generation_params['Hires Shift'] = hr_shift_val
    hook_specs = getattr(p, '_lora_hook_specs', None)
    if hook_specs and hooks:
        from modules_forge import lora_hooks
        p.sd_model.forge_objects.unet = lora_hooks.install_on_unet(p.sd_model.forge_objects.unet, hook_specs)
        model_wrap = getattr(getattr(p, 'sampler', None), 'model_wrap', None)
        if getattr(model_wrap, 'model_patcher', None) is not None and model_wrap.model_patcher.is_dynamic() and not p.sd_model.forge_objects.unet.is_dynamic():
            model_wrap.model_patcher = p.sd_model.forge_objects.unet
    elif not hook_specs and not p.sd_model.forge_objects.unet.model_options.get("reforge_lora_hook_specs"):
        from modules_forge import lora_hooks
        lora_hooks.release_unused_dynamic_delegate(p.sd_model)
    from modules_forge import easycache_option, multigpu
    if is_refiner:
        if easycache_option.would_apply(p):
            from modules_forge import native_pipeline
            msg = "EasyCache does not apply after switching to the refiner checkpoint; running refiner steps uncached"
            if p is None:
                print(f"Notice: {msg}")
            else:
                native_pipeline.notice(p, msg)
    else:
        patched = easycache_option.apply_to_unet(p, p.sd_model.forge_objects.unet)
        if patched is not p.sd_model.forge_objects.unet:
            p.sd_model.forge_objects.unet = patched
            model_wrap = getattr(getattr(p, 'sampler', None), 'model_wrap', None)
            if getattr(model_wrap, 'model_patcher', None) is not None:
                model_wrap.model_patcher = patched
    split_unet = multigpu.apply_cfg_split(p, p.sd_model.forge_objects.unet)
    if split_unet is not p.sd_model.forge_objects.unet:
        p.sd_model.forge_objects.unet = split_unet
        model_wrap = getattr(getattr(p, 'sampler', None), 'model_wrap', None)
        if getattr(model_wrap, 'model_patcher', None) is not None:
            model_wrap.model_patcher = split_unet


@contextlib.contextmanager
def generation(p):
    from modules import processing, sd_models
    from modules.shared import opts

    ams = getattr(p, 'advanced_model_sampling', None)
    p_ztsnr = getattr(p, 'ztsnr', None) if p is not None else None
    explicit_ztsnr = p_ztsnr if (ams is None and isinstance(p_ztsnr, bool)) else None
    force_apply_ztsnr = (ams is not None and ztsnr_ams_discreto(*ams)) or (explicit_ztsnr is True)
    rescale = (
        (
            force_apply_ztsnr if ams is not None and ams[0] == "Discrete"
            else (explicit_ztsnr if explicit_ztsnr is not None else (opts.sd_noise_schedule == "Zero Terminal SNR" or (hasattr(p.sd_model, 'ztsnr') and p.sd_model.ztsnr)))
        )
        and p is not None
        and opts.sampling_host_mode != "nativo"
    )
    override = rescale and not getattr(opts, 'use_old_clip_g_load_and_ztsnr_application', False)
    raw_pristine = p.sd_model.forge_objects.unet.get_model_object('model_sampling') if p is not None and getattr(getattr(p, 'sd_model', None), 'forge_objects', None) is not None else None
    pristine = raw_pristine if rescale else None
    disable_builtin_ztsnr = (
        explicit_ztsnr is False
        and p is not None
        and opts.sampling_host_mode != "nativo"
        and isinstance(raw_pristine, ModelSamplingDiscrete)
        and bool(getattr(raw_pristine, 'zsnr', False) or getattr(p.sd_model, 'ztsnr', False))
    )
    rescale_sigmas = rescale and (not getattr(pristine, 'zsnr', False) or opts.use_old_ztsnr_double_rescale)
    refiner = getattr(p, 'refiner_checkpoint_info', None)
    logger.debug(
        "sampling_link: ztsnr_solo_base=%s doble_ztsnr=%s tabla_al_crear=%s ams_no_refiner=%s ztsnr_ams_discreto=%s",
        p.sd_model.sd_checkpoint_info.title if rescale else None,
        doble_ztsnr(rescale_sigmas, pristine),
        tabla_al_crear(override, isinstance(p, processing.StableDiffusionProcessingImg2Img)),
        ams_no_refiner(ams, refiner is not None and refiner != p.sd_model.sd_checkpoint_info),
        force_apply_ztsnr,
    )
    ztsnr_model = None
    ztsnr_model_sampling = None
    ztsnr_alphas_cumprod = None
    modifiers = p.sd_model.forge_objects.unet.model_options.get('alphas_cumprod_modifiers', [])
    modified = None
    table_key = None
    try:
        if p is not None and getattr(p, 'sd_model', None) is not None and hasattr(p.sd_model, 'alphas_cumprod'):
            try:
                _mref = weakref.ref(p.sd_model)
            except TypeError:
                _mref = lambda _m=p.sd_model: _m
            _pristine_alphas[id(p)] = (_mref, p.sd_model.alphas_cumprod)
        if explicit_ztsnr is not None and isinstance(raw_pristine, ModelSamplingDiscrete):
            model_default_ztsnr = bool(getattr(p.sd_model, 'ztsnr', False))
            if explicit_ztsnr != model_default_ztsnr and isinstance(getattr(p, 'extra_generation_params', None), dict):
                p.extra_generation_params['Zero Terminal SNR'] = explicit_ztsnr
        if rescale:
            # p.sd_model can switch to the refiner during p.sample, so keep the patched model
            ztsnr_model = p.sd_model
            ztsnr_alphas_cumprod = ztsnr_model.alphas_cumprod
            if override:
                apply_alpha_schedule_override(ztsnr_model, ztsnr_alphas_cumprod, p, force_apply=force_apply_ztsnr)
                table_key = id(ztsnr_model)
                _ztsnr_tables[table_key] = (((1 - ztsnr_alphas_cumprod[-1]) / ztsnr_alphas_cumprod[-1]) ** 0.5).item()
            sigmas = pristine.sigmas.to("cpu", torch.float32, copy=True)
            pristine_hash = sigmas_hash(sigmas)
            if _pristine_hashes.setdefault(pristine, pristine_hash) != pristine_hash:
                logger.warning("model_sampling was written in place after it was first read: %s, now %s", _pristine_hashes[pristine], pristine_hash)
                _pristine_hashes[pristine] = pristine_hash
            if rescale_sigmas:
                ztsnr_model_sampling = copy.deepcopy(pristine)
                # fixed devices by rule: rescale on a CPU fp32 copy, table and its log on table_device()
                ModelSamplingDiscrete.set_sigmas(ztsnr_model_sampling, rescale_zero_terminal_snr_sigmas(sigmas).to(table_device()))
                _generations[id(p)] = (weakref.ref(ztsnr_model), ztsnr_model_sampling, weakref.ref(pristine))
            ztsnr_model = weakref.ref(ztsnr_model)
        elif disable_builtin_ztsnr:
            ztsnr_model = p.sd_model
            ztsnr_alphas_cumprod = ztsnr_model.alphas_cumprod
            if getattr(raw_pristine, 'zsnr', False) and hasattr(ztsnr_model, 'alphas_cumprod'):
                abar = ztsnr_alphas_cumprod.to("cpu", torch.float32)
                ztsnr_model_sampling = copy.deepcopy(raw_pristine)
                ztsnr_model_sampling.zsnr = False
                ModelSamplingDiscrete.set_sigmas(ztsnr_model_sampling, (((1.0 - abar) / abar) ** 0.5).to(table_device()))
                _generations[id(p)] = (weakref.ref(ztsnr_model), ztsnr_model_sampling, weakref.ref(raw_pristine))
            ztsnr_model = weakref.ref(ztsnr_model)
        if modifiers:
            modified = modify_alphas_cumprod(p, modifiers)
        yield
    finally:
        _pristine_alphas.pop(id(p), None)
        _generations.pop(id(p), None)
        _ztsnr_tables.pop(table_key, None)
        if modified is not None:
            restore_modified_alphas_cumprod(modified)
        # with sd_checkpoints_limit 1 the refiner swap tears down the base model, which reloads from disk on next use
        ztsnr_model = ztsnr_model() if isinstance(ztsnr_model, weakref.ref) else ztsnr_model
        if ztsnr_alphas_cumprod is not None and ztsnr_model in sd_models.model_data.loaded_sd_models:
            ztsnr_model.alphas_cumprod = ztsnr_alphas_cumprod
            unet = ztsnr_model.forge_objects.unet
            if ztsnr_model_sampling is not None and unet.object_patches.get('model_sampling') is ztsnr_model_sampling:
                unet = unet.clone()
                del unet.object_patches['model_sampling']
                ztsnr_model.forge_objects.unet = unet


@contextlib.contextmanager
def hr_generation(p):
    from modules.shared import opts

    hr_ztsnr = getattr(p, 'hr_ztsnr', None) if p is not None else None
    model = getattr(p, 'sd_model', None) if p is not None else None
    if hr_ztsnr is None or model is None or getattr(p, 'advanced_model_sampling', None) is not None or opts.sampling_host_mode == "nativo":
        yield
        return

    orig_objects = getattr(model, 'forge_objects_original', None) or getattr(model, 'forge_objects', None)
    orig_unet = getattr(orig_objects, 'unet', None) if orig_objects is not None else None
    raw_pristine = orig_unet.get_model_object('model_sampling') if orig_unet is not None and hasattr(orig_unet, 'get_model_object') else None
    if not isinstance(raw_pristine, ModelSamplingDiscrete):
        yield
        return

    model_id = id(model)
    prev_gen = _generations.get(id(p))
    had_ztsnr_table = model_id in _ztsnr_tables
    prev_ztsnr_table = _ztsnr_tables.get(model_id)
    prev_alphas = getattr(model, 'alphas_cumprod', None)
    stashed = _pristine_alphas.get(id(p))
    base_alphas = stashed[1] if (stashed is not None and stashed[0]() is model) else prev_alphas
    hr_ms = None
    modifiers = (getattr(getattr(getattr(model, 'forge_objects', None), 'unet', None), 'model_options', None) or {}).get('alphas_cumprod_modifiers', [])
    want_ztsnr = bool(hr_ztsnr)

    try:
        if base_alphas is not None and hasattr(model, 'alphas_cumprod'):
            model.alphas_cumprod = base_alphas
        if want_ztsnr:
            override = not getattr(opts, 'use_old_clip_g_load_and_ztsnr_application', False)
            if override and base_alphas is not None:
                apply_alpha_schedule_override(model, base_alphas, p, force_apply=True)
                _ztsnr_tables[model_id] = (((1 - base_alphas[-1]) / base_alphas[-1]) ** 0.5).item()
            rescale_sigmas = (not getattr(raw_pristine, 'zsnr', False)) or opts.use_old_ztsnr_double_rescale
            if rescale_sigmas:
                sigmas = raw_pristine.sigmas.to("cpu", torch.float32, copy=True)
                hr_ms = copy.deepcopy(raw_pristine)
                ModelSamplingDiscrete.set_sigmas(hr_ms, rescale_zero_terminal_snr_sigmas(sigmas).to(table_device()))
                _generations[id(p)] = (weakref.ref(model), hr_ms, weakref.ref(raw_pristine))
            else:
                _generations.pop(id(p), None)
        else:
            _ztsnr_tables.pop(model_id, None)
            if getattr(raw_pristine, 'zsnr', False) and base_alphas is not None:
                abar = base_alphas.to("cpu", torch.float32)
                hr_ms = copy.deepcopy(raw_pristine)
                hr_ms.zsnr = False
                ModelSamplingDiscrete.set_sigmas(hr_ms, (((1.0 - abar) / abar) ** 0.5).to(table_device()))
                _generations[id(p)] = (weakref.ref(model), hr_ms, weakref.ref(raw_pristine))
            else:
                _generations.pop(id(p), None)

        if modifiers and getattr(model, 'alphas_cumprod', None) is not None:
            alphas = model.alphas_cumprod
            for modifier in modifiers:
                alphas = modifier(alphas)
            hr_ms = copy.deepcopy(hr_ms if hr_ms is not None else raw_pristine)
            ModelSamplingDiscrete.set_sigmas(hr_ms, (((1 - alphas) / alphas) ** 0.5).to(table_device(), torch.float32))
            model.alphas_cumprod = alphas
            _generations[id(p)] = (weakref.ref(model), hr_ms, weakref.ref(raw_pristine))

        if isinstance(getattr(p, 'extra_generation_params', None), dict):
            p.extra_generation_params['Hires Zero Terminal SNR'] = want_ztsnr
        yield
    finally:
        if prev_gen is None:
            _generations.pop(id(p), None)
        else:
            _generations[id(p)] = prev_gen
        if had_ztsnr_table:
            _ztsnr_tables[model_id] = prev_ztsnr_table
        else:
            _ztsnr_tables.pop(model_id, None)
        if prev_alphas is not None and hasattr(model, 'alphas_cumprod'):
            model.alphas_cumprod = prev_alphas
        if hr_ms is not None:
            unet = getattr(getattr(model, 'forge_objects', None), 'unet', None)
            if unet is not None and getattr(unet, 'object_patches', {}).get('model_sampling') is hr_ms:
                unet = unet.clone()
                del unet.object_patches['model_sampling']
                model.forge_objects.unet = unet


def claim_sampler_cfg_owner(p, owner_name, written_keys, had_existing_cfg_fn=False):
    prev = getattr(p, "_sampler_cfg_owner", None)
    if prev is not None:
        prev_owner, prev_keys = prev
        if prev_owner != owner_name and had_existing_cfg_fn:
            for k in prev_keys:
                p.extra_generation_params.pop(k, None)
            print(f"Notice: {owner_name} replaced {prev_owner} as the active sampler_cfg_function modifier; dropped {prev_owner} infotext parameters")
    p._sampler_cfg_owner = (owner_name, tuple(written_keys))
