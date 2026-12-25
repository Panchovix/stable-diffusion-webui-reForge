import inspect
from collections import namedtuple
import numpy as np
import torch
from PIL import Image
from modules import devices, images, sd_vae_approx, sd_samplers, sd_vae_taesd, shared, sd_models
from modules.shared import opts, state
from modules_forge.forge_sampler import sampling_prepare, sampling_cleanup
from modules_forge.sampling_host import scoped_torch_hijack

SamplerDataTuple = namedtuple('SamplerData', ['name', 'constructor', 'aliases', 'options'])


class SamplerData(SamplerDataTuple):
    def total_steps(self, steps):
        if self.options.get("second_order", False):
            steps = steps * 2

        return steps


def setup_img2img_steps(p, steps=None):
    if opts.img2img_fix_steps or steps is not None:
        requested_steps = (steps or p.steps)
        steps = int(requested_steps / min(p.denoising_strength, 0.999)) if p.denoising_strength > 0 else 0
        t_enc = requested_steps - 1
    else:
        steps = p.steps
        t_enc = int(min(p.denoising_strength, 0.999) * steps)

    return steps, t_enc


approximation_indexes = {"Full": 0, "Approx NN": 1, "Approx cheap": 2, "TAESD": 3, "Approx PCA": 4}


_pca_cache = {}

def _pca_project_latent(sample):
    """Cheap projection of arbitrary-channel latents to RGB using a cached random orthonormal basis."""
    # sample: B,C,H,W
    key = (sample.shape[1], sample.device)
    proj = _pca_cache.get(key, None)
    if proj is None:
        with torch.no_grad():
            rand = torch.randn(sample.shape[1], 3, device=sample.device, dtype=torch.float32)
            # Orthonormalize for stable scaling.
            q, _ = torch.linalg.qr(rand, mode="reduced")
            proj = q.to(sample.dtype)
        _pca_cache[key] = proj

    # Project channels -> 3
    x = torch.einsum("bchw,cp->bhwp", sample, proj)
    # Normalize to [-1,1] to mimic decoded output range.
    max_abs = torch.amax(torch.abs(x), dim=(1,2,3), keepdim=True).clamp_min(1e-6)
    x = (x / max_abs).clamp_(-1, 1)
    x = x.permute(0, 3, 1, 2)  # B,3,H,W
    return x

def samples_to_images_tensor(sample, approximation=None, model=None):
    """Transforms 4-channel latent space images into 3-channel RGB image tensors, with values in range [-1, 1]."""

    if approximation is None or (shared.state.interrupted and opts.live_preview_fast_interrupt):
        approximation = approximation_indexes.get(opts.show_progress_type, 0)
        if approximation == 0:
            approximation = 1

    # For non-4-channel latents (e.g., SD3/Flux2), use PCA projection as a cheap preview.
    if sample.shape[1] != 4 and approximation in (1, 2, 3):
        approximation = 4

    if approximation == 2:
        x_sample = sd_vae_approx.cheap_approximation(sample)
    elif approximation == 1:
        approx_model = sd_vae_approx.model()
        if approx_model is not None:
            x_sample = approx_model(sample.to(devices.device, devices.dtype)).detach()
        else:
            x_sample = sd_vae_approx.cheap_approximation(sample)
    elif approximation == 3:
        x_sample = sd_vae_taesd.decoder_model()(sample.to(devices.device, devices.dtype)).detach()
        x_sample = x_sample * 2 - 1
    elif approximation == 4:
        x_sample = _pca_project_latent(sample)
    else:
        if model is None:
            model = shared.sd_model
        x_sample = model.decode_first_stage(sample)

    return x_sample


def single_sample_to_image(sample, approximation=None):
    x_sample = samples_to_images_tensor(sample.unsqueeze(0), approximation)[0]
    x_sample = x_sample.float().mul(0.5).add_(0.5).clamp_(0.0, 1.0).mul_(255.0).to(torch.uint8)
    x_sample = x_sample.permute(1, 2, 0).contiguous().cpu().numpy()

    return Image.fromarray(x_sample)


def decode_first_stage(model, x):
    approx_index = approximation_indexes.get(opts.sd_vae_decode_method, 0)
    return samples_to_images_tensor(x, approx_index, model)


def sample_to_image(samples, index=0, approximation=None):
    return single_sample_to_image(samples[index], approximation)


def samples_to_image_grid(samples, approximation=None):
    return images.image_grid([single_sample_to_image(sample, approximation) for sample in samples])


def images_tensor_to_samples(image, approximation=None, model=None):
    '''image[0, 1] -> latent'''
    if approximation is None:
        approximation = approximation_indexes.get(opts.sd_vae_encode_method, 0)

    if approximation == 3:
        image = image.to(devices.device, devices.dtype)
        x_latent = sd_vae_taesd.encoder_model()(image)
    else:
        if model is None:
            model = shared.sd_model

        image = image.to(shared.device, dtype=devices.dtype_vae)
        image = image * 2 - 1
        if len(image) > 1 and getattr(opts, 'batch_seed_exact_parity', True):
            x_latent = torch.stack([
                model.get_first_stage_encoding(
                    model.encode_first_stage(torch.unsqueeze(img, 0))
                )[0]
                for img in image
            ])
        else:
            x_latent = model.get_first_stage_encoding(model.encode_first_stage(image))

    return x_latent


def store_latent(decoded):
    state.current_latent = decoded

    if opts.live_previews_enable and not shared.parallel_processing_allowed:
        from modules.shared_state import live_preview_interval
        interval = live_preview_interval(shared.state.sampling_steps)
        if interval > 0 and shared.state.sampling_step % interval == 0:
            shared.state.assign_current_image(sample_to_image(decoded))


def is_sampler_using_eta_noise_seed_delta(p):
    """returns whether sampler from config will use eta noise seed delta for image creation"""

    sampler_config = sd_samplers.find_sampler_config(p.sampler_name)

    eta = p.eta

    if eta is None and p.sampler is not None:
        eta = p.sampler.eta

    if eta is None and sampler_config is not None:
        eta = 0 if sampler_config.options.get("default_eta_is_0", False) else 1.0

    if eta == 0:
        return False

    return sampler_config.options.get("uses_ensd", False)


class InterruptedException(BaseException):
    pass


def replace_torchsde_browinan():
    import torchsde._brownian.brownian_interval

    def torchsde_randn(size, dtype, device, seed):
        return devices.randn_local(seed, size).to(device=device, dtype=dtype)

    brownian_interval = torchsde._brownian.brownian_interval
    brownian_interval._randn_torchsde = getattr(brownian_interval, '_randn_torchsde', brownian_interval._randn)
    torchsde._brownian.brownian_interval._randn = torchsde_randn


replace_torchsde_browinan()


def get_refiner_overrides(p):
    """Return normalized (cfg_scale, sampler, scheduler) overrides for refiner stage."""
    raw_cfg = getattr(p, "refiner_cfg_scale", None)
    try:
        ref_cfg = float(raw_cfg) if raw_cfg not in (None, "", 0, 0.0) else None
    except (TypeError, ValueError):
        ref_cfg = None
    if ref_cfg is not None and ref_cfg <= 0:
        ref_cfg = None
    raw_sampler = getattr(p, "refiner_sampler", None)
    ref_sampler = None if raw_sampler in (None, "", "None", "none", "Use same sampler") else raw_sampler
    raw_sched = getattr(p, "refiner_scheduler", None)
    ref_scheduler = None if raw_sched in (None, "", "None", "none", "Use same scheduler") else raw_sched
    return ref_cfg, ref_sampler, ref_scheduler


def refiner_allowed_for_pass(p):
    """Return True if refiner should run during the current pass (respecting hires fix setting)."""
    if getattr(p, "enable_hr", False):
        is_second_pass = getattr(p, "is_hr_pass", False)
        hr_pass = getattr(opts, "hires_fix_refiner_pass", "second pass")
        if hr_pass == "first pass" and is_second_pass:
            return False
        if hr_pass == "second pass" and not is_second_pass:
            return False
        if hr_pass != "second pass":
            p.extra_generation_params["Hires refiner"] = hr_pass
    return True


def align_refiner_sigmas(sigmas_alt_tail, sigma_mid):
    """Rescale tail of an alternate scheduler's sigma schedule to start seamlessly at sigma_mid."""
    if len(sigmas_alt_tail) <= 2 or float(sigmas_alt_tail[0]) <= 0:
        out = sigmas_alt_tail.clone()
        out[0] = sigma_mid
        return out
    ratio = sigma_mid / sigmas_alt_tail[0]
    out = sigmas_alt_tail * ratio
    out[0] = sigma_mid
    out[-1] = sigmas_alt_tail[-1]
    return out


def record_refiner_params(p, *, switch_at=None, ckpt_info=None, cfg=None, sampler=None, scheduler=None):
    """Record active refiner settings into extra_generation_params for infotext."""
    if ckpt_info is not None:
        p.extra_generation_params['Refiner'] = ckpt_info.short_title
    if switch_at is not None and any(x is not None for x in (ckpt_info, cfg, sampler, scheduler)):
        p.extra_generation_params['Refiner switch at'] = switch_at
    if cfg is not None:
        p.extra_generation_params['Refiner CFG scale'] = cfg
    if sampler is not None:
        p.extra_generation_params['Refiner sampler'] = sampler
    if scheduler is not None:
        p.extra_generation_params['Refiner schedule type'] = scheduler


def apply_refiner(cfg_denoiser, x, sigma=None):
    if getattr(cfg_denoiser, "_refiner_stage_done", False):
        return False

    if opts.refiner_switch_by_sample_steps or sigma is None:
        completed_ratio = cfg_denoiser.step / cfg_denoiser.total_steps
    else:
        # Ensure sigma is on the same device as cfg_denoiser.inner_model.sigmas
        device = cfg_denoiser.inner_model.sigmas.device
        sigma = sigma.to(device)
        
        try:
            timestep = torch.argmin(torch.abs(cfg_denoiser.inner_model.sigmas - torch.max(sigma)))
        except AttributeError:  # for samplers that don't use sigmas (DDIM) sigma is actually the timestep
            timestep = torch.max(sigma).to(dtype=int)
        completed_ratio = (999 - timestep) / 1000
    refiner_switch_at = cfg_denoiser.p.refiner_switch_at
    refiner_checkpoint_info = cfg_denoiser.p.refiner_checkpoint_info
    refiner_cfg, _, _ = get_refiner_overrides(cfg_denoiser.p)

    need_ckpt = refiner_checkpoint_info is not None and shared.sd_model.sd_checkpoint_info != refiner_checkpoint_info
    need_cfg = refiner_cfg is not None and not getattr(cfg_denoiser, "_refiner_cfg_applied", False)
    need_loras = bool(getattr(cfg_denoiser.p, "_refiner_lora_rules", ())) and not getattr(cfg_denoiser.p, "_refiner_lora_active", False)

    if refiner_switch_at is not None and completed_ratio < refiner_switch_at:
        return False

    if not need_ckpt and not need_cfg and not need_loras:
        return False

    if not refiner_allowed_for_pass(cfg_denoiser.p):
        return False

    if need_cfg:
        cfg_denoiser._refiner_cfg_applied = True
        cfg_denoiser._refiner_cfg_scale = refiner_cfg
        record_refiner_params(cfg_denoiser.p, switch_at=refiner_switch_at, cfg=refiner_cfg)

    if not need_ckpt and not need_loras:
        return False

    from modules_forge import refiner_stage
    sampling_cleanup(sd_models.model_data.get_sd_model().forge_objects.unet)
    if need_ckpt:
        record_refiner_params(cfg_denoiser.p, switch_at=refiner_switch_at, ckpt_info=refiner_checkpoint_info)
        with sd_models.SkipWritingToConfig():
            sd_models.reload_model_weights(info=refiner_checkpoint_info)
        from modules_forge import args_parser, torch_compile
        torch_compile.reconcile(sd_models.model_data.get_sd_model(), args_parser.args)
        torch_compile.new_batch(sd_models.model_data.get_sd_model())

    refiner_stage.activate(cfg_denoiser.p)
    cfg_denoiser.p.setup_conds()
    p = cfg_denoiser.p
    sd_model = sd_models.model_data.get_sd_model()
    sd_model.forge_objects = sd_model.forge_objects_after_applying_lora.shallow_copy()
    from modules import processing
    from modules_forge import sampling_link
    processing.apply_token_merging(sd_model, p.get_token_merging_ratio(for_hr=getattr(p, "is_hr_pass", False)))
    sampling_link.patch_unet(p, is_refiner=True)
    if getattr(p, "sampler_noise_scheduler_override", None) is None:
        from modules import sd_schedulers

        _, _, ref_scheduler = get_refiner_overrides(p)
        hires = getattr(p, "is_hr_pass", False)
        base_schedule = getattr(p, "scheduler", None)
        schedule = (getattr(p, "hr_scheduler", None) if hires else None) or base_schedule
        if schedule == "Use same scheduler":
            schedule = base_schedule
        entry = sd_schedulers.schedulers_map.get(ref_scheduler or schedule)
        if entry is not None and entry.name == "flow_match":
            unet = sd_model.forge_objects.unet
            sd_schedulers.require_flow_match_compatible(unet.get_model_object("model_sampling"))
    prev_hook_state = getattr(cfg_denoiser, "_refiner_hook_state", None)
    if prev_hook_state is not None:
        cfg_denoiser._refiner_hook_state = None
        from modules_forge import lora_hooks
        lora_hooks.cleanup_registered_hooks(prev_hook_state)
    if sd_model.forge_objects.unet.model_options.get("reforge_lora_hook_specs"):
        from modules_forge import lora_hooks
        cfg_denoiser._refiner_hook_state = lora_hooks.prepare_registered_hooks(sd_model.forge_objects.unet)
    if p.scripts is not None:
        c, uc = p.get_conds()
        p.scripts.process_before_every_sampling(
            p=p,
            x=x,
            noise=x,
            c=c,
            uc=uc,
        )
        p.modified_noise = None
    cfg_denoiser.update_inner_model()

    sampling_prepare(sd_model.forge_objects.unet, x=x)
    return True


class TorchHijack:
    """This is here to replace torch.randn_like of k-diffusion.

    k-diffusion has random_sampler argument for most samplers, but not for all, so
    this is needed to properly replace every use of torch.randn_like.

    We need to replace to make images generated in batches to be same as images generated individually."""

    def __init__(self, p):
        self.rng = p.rng

    def __getattr__(self, item):
        if item == 'randn_like':
            return self.randn_like

        if hasattr(torch, item):
            return getattr(torch, item)

        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{item}'")

    def randn_like(self, x):
        return self.rng.next()


class Sampler:
    def __init__(self, funcname):
        self.funcname = funcname
        self.func = funcname
        self.extra_params = []
        self.sampler_noises = None
        self.stop_at = None
        self.eta = None
        self.config: SamplerData = None  # set by the function calling the constructor
        self.last_latent = None
        self.s_min_uncond = None
        # Default values for sampler parameters
        self.s_churn = 0.0
        self.s_tmin = 0.0
        self.s_tmax = float('inf')
        self.s_noise = 1.0
        self.dpmpp_sde_r = 0.5
        self.dpmpp_2m_sde_solver = 'midpoint'

        self.eta_option_field = 'eta_ancestral'
        self.eta_infotext_field = 'Eta'
        self.eta_default = 1.0

        self.conditioning_key = getattr(shared.sd_model.model, 'conditioning_key', 'crossattn')

        self.p = None
        self.model_wrap_cfg = None
        self.sampler_extra_args = None
        self.options = {}

    def callback_state(self, d):
        if self.p is not None and self.p.scripts is not None:
            self.p.scripts.process_before_every_step(p=self.p, d=d)

        step = d['i']

        if self.stop_at is not None and step > self.stop_at:
            raise InterruptedException

        state.sampling_step = step
        self.model_wrap_cfg.steps_done = step + 1
        shared.total_tqdm.update()

    def launch_sampling(self, steps, func):
        self.model_wrap_cfg.steps = steps
        self.model_wrap_cfg.total_steps = self.config.total_steps(steps)
        state.sampling_steps = steps
        state.sampling_step = 0
        self.model_wrap_cfg.steps_done = 0

        try:
            with scoped_torch_hijack(TorchHijack(self.p)):
                return func()
        except RecursionError:
            print(
                'Encountered RecursionError during sampling, returning last latent. '
                'rho >5 with a polyexponential scheduler may cause this error. '
                'You should try to use a smaller rho value instead.'
            )
            return self.last_latent
        except InterruptedException:
            return self.last_latent
        finally:
            cfg = self.model_wrap_cfg
            if cfg is not None:
                rc = getattr(cfg, "_row_conds_cache", None)
                if rc is not None and hasattr(rc, "entry"):
                    rc.entry = None
                cfg._cached_blend_masks = None
                cfg._cached_base_mo = None
                cfg._cached_base_mo_refs = None

    def number_of_needed_noises(self, p):
        return p.steps

    def initialize(self, p) -> dict:
        self.p = p
        self.model_wrap_cfg.p = p
        self.model_wrap_cfg.mask = p.mask if hasattr(p, 'mask') else None
        self.model_wrap_cfg.nmask = p.nmask if hasattr(p, 'nmask') else None
        self.model_wrap_cfg.step = 0
        self.model_wrap_cfg.cond_uuids = {}
        self.model_wrap_cfg.image_cfg_scale = getattr(p, 'image_cfg_scale', None)
        self.eta = p.eta if p.eta is not None else getattr(opts, self.eta_option_field, 0.0)
        self.s_min_uncond = getattr(p, 's_min_uncond', 0.0)

        extra_params_kwargs = {}
        for param_name in self.extra_params:
            if hasattr(p, param_name) and param_name in inspect.signature(self.func).parameters:
                extra_params_kwargs[param_name] = getattr(p, param_name)

        # Handle eta parameter
        if 'eta' in inspect.signature(self.func).parameters:
            if self.eta != self.eta_default:
                p.extra_generation_params[self.eta_infotext_field] = self.eta
            extra_params_kwargs['eta'] = self.eta

        # Handle special parameters for DPM++ samplers
        if self.funcname == 'sample_dpmpp_sde':
            r = getattr(opts, 'dpmpp_sde_r', self.dpmpp_sde_r)
            if r != self.dpmpp_sde_r:
                extra_params_kwargs['r'] = r
                p.extra_generation_params['DPM++ SDE r'] = r

        if self.funcname == 'sample_dpmpp_2m_sde':
            solver_type = getattr(opts, 'dpmpp_2m_sde_solver', self.dpmpp_2m_sde_solver)
            if solver_type != self.dpmpp_2m_sde_solver:
                extra_params_kwargs['solver_type'] = solver_type
                p.extra_generation_params['DPM++ 2M solver'] = solver_type

        # Handle standard sigma parameters
        if len(self.extra_params) > 0:
            s_churn = getattr(opts, 's_churn', p.s_churn)
            s_tmin = getattr(opts, 's_tmin', p.s_tmin)
            s_tmax = getattr(opts, 's_tmax', p.s_tmax) or self.s_tmax  # 0 = inf
            s_noise = getattr(opts, 's_noise', p.s_noise)

            if 's_churn' in extra_params_kwargs and s_churn != self.s_churn:
                extra_params_kwargs['s_churn'] = s_churn
                p.s_churn = s_churn
                p.extra_generation_params['Sigma churn'] = s_churn
            if 's_tmin' in extra_params_kwargs and s_tmin != self.s_tmin:
                extra_params_kwargs['s_tmin'] = s_tmin
                p.s_tmin = s_tmin
                p.extra_generation_params['Sigma tmin'] = s_tmin
            if 's_tmax' in extra_params_kwargs and s_tmax != self.s_tmax:
                extra_params_kwargs['s_tmax'] = s_tmax
                p.s_tmax = s_tmax
                p.extra_generation_params['Sigma tmax'] = s_tmax
            if 's_noise' in extra_params_kwargs and s_noise != self.s_noise:
                extra_params_kwargs['s_noise'] = s_noise
                p.s_noise = s_noise
                p.extra_generation_params['Sigma noise'] = s_noise

        return extra_params_kwargs

    def create_noise_sampler(self, x, sigmas, p):
        """For DPM++ SDE: manually create noise sampler to enable deterministic results across different batch sizes"""
        if shared.opts.no_dpmpp_sde_batch_determinism:
            return None

        from k_diff.k_diffusion.sampling import BrownianTreeNoiseSampler
        sigma_min, sigma_max = sigmas[sigmas > 0].min(), sigmas.max()
        current_iter_seeds = p.all_seeds[p.iteration * p.batch_size:(p.iteration + 1) * p.batch_size]
        return BrownianTreeNoiseSampler(x, sigma_min, sigma_max, seed=current_iter_seeds)

    def sample(self, p, x, conditioning, unconditional_conditioning, steps=None, image_conditioning=None):
        raise NotImplementedError()

    def sample_img2img(self, p, x, noise, conditioning, unconditional_conditioning, steps=None, image_conditioning=None):
        raise NotImplementedError()

    def add_infotext(self, p):
        if self.model_wrap_cfg.padded_cond_uncond:
            p.extra_generation_params["Pad conds"] = True

        if self.model_wrap_cfg.padded_cond_uncond_v0:
            p.extra_generation_params["Pad conds v0"] = True
