import contextlib
import torch
import inspect
import comfy.model_sampling
from comfy.k_diffusion import sampling as comfy_sampling
from modules import sd_samplers, sd_samplers_common, sd_samplers_extra, sd_samplers_cfg_denoiser, sd_schedulers
from modules.sd_samplers_cfg_denoiser import CFGDenoiser  # noqa: F401
from modules.script_callbacks import ExtraNoiseParams, extra_noise_callback
import modules.sd_samplers_kdiffusion_smea as sd_samplers_kdiffusion_smea

from modules.shared import opts
import modules.shared as shared
from modules_forge.forge_sampler import sampling_prepare, sampling_cleanup

import k_diff.k_diffusion
from k_diff.k_diffusion import sampling
from modules_forge.sampling_link import CompVisDenoiser, CompVisVDenoiser, a1111_table, lazy_table, sigma_max_anchor
from modules_forge import sampler_options, sampling_host


samplers_k_diffusion = [
    ('DPM++ 2M', 'sample_dpmpp_2m', ['k_dpmpp_2m'], {'scheduler': 'karras'}),
    ('DPM++ SDE', 'sample_dpmpp_sde', ['k_dpmpp_sde'], {'scheduler': 'karras', "second_order": True, "brownian_noise": True}),
    ('DPM++ 2M SDE', 'sample_dpmpp_2m_sde', ['k_dpmpp_2m_sde'], {'scheduler': 'exponential', "brownian_noise": True}),
    ('DPM++ 2M SDE Heun', 'sample_dpmpp_2m_sde', ['k_dpmpp_2m_sde_heun'], {'scheduler': 'exponential', "brownian_noise": True, "solver_type": "heun"}),
    ('DPM++ 2S a', 'sample_dpmpp_2s_ancestral', ['k_dpmpp_2s_a'], {'scheduler': 'karras', "uses_ensd": True, "second_order": True}),
    ('DPM++ 3M SDE', 'sample_dpmpp_3m_sde', ['k_dpmpp_3m_sde'], {'scheduler': 'exponential', 'discard_next_to_last_sigma': True, "brownian_noise": True}),
    ('Euler a', 'sample_euler_ancestral', ['k_euler_a', 'k_euler_ancestral'], {"uses_ensd": True}),
    ('Euler A2', 'sample_euler_a2', ['k_euler_a2'], {"uses_ensd": True}),
    ('Euler', 'sample_euler', ['k_euler'], {}),
    ('LMS', 'sample_lms', ['k_lms'], {}),
    ('Heun', 'sample_heun', ['k_heun'], {"second_order": True}),
    ('DPM2', 'sample_dpm_2', ['k_dpm_2'], {'scheduler': 'karras', 'discard_next_to_last_sigma': True, "second_order": True}),
    ('DPM2 a', 'sample_dpm_2_ancestral', ['k_dpm_2_a'], {'scheduler': 'karras', 'discard_next_to_last_sigma': True, "uses_ensd": True, "second_order": True}),
    ('DPM fast', 'sample_dpm_fast', ['k_dpm_fast'], {"uses_ensd": True}),
    ('DPM adaptive', 'sample_dpm_adaptive', ['k_dpm_ad'], {"uses_ensd": True}),
    ('Restart', sd_samplers_extra.restart_sampler, ['restart'], {'scheduler': 'karras', "second_order": True}),
]

additional_samplers = [
    ('Euler Dy', 'sample_euler_dy', ['k_euler_dy'], {}),
    ('Euler SMEA Dy', 'sample_euler_smea_dy', ['k_euler_smea_dy'], {}),
    ('Euler Negative', 'sample_euler_negative', ['k_euler_negative'], {}),
    ('Euler Negative Dy', 'sample_euler_dy_negative', ['k_euler_dy_negative'], {}),
    # ('Kohaku_LoNyu_Yog', 'sample_Kohaku_LoNyu_Yog', ['k_euler_dy_negative'], {}),
]
samplers_k_diffusion.extend(additional_samplers)

samplers_data_k_diffusion = [
    sd_samplers_common.SamplerData(label, lambda model, funcname=funcname: KDiffusionSampler(funcname, model), aliases, options)
    for label, funcname, aliases, options in samplers_k_diffusion
    if callable(funcname) or hasattr(sampling, funcname) or hasattr(sd_samplers_kdiffusion_smea, funcname)
]

sampler_extra_params = {
    'sample_euler': ['s_churn', 's_tmin', 's_tmax', 's_noise'],
    'sample_euler_ancestral': ['eta', 's_noise'],
    'sample_heun': ['s_churn', 's_tmin', 's_tmax', 's_noise'],
    'sample_dpm_2': ['s_churn', 's_tmin', 's_tmax', 's_noise'],
    'sample_dpm_fast': ['s_noise'],
    'sample_dpm_2_ancestral': ['s_noise'],
    'sample_dpmpp_2s_ancestral': ['eta', 's_noise'],
    'sample_dpmpp_sde': ['eta', 's_noise', 'r'],
    'sample_dpmpp_2m_sde': ['eta', 's_noise', 'solver_type'],
    'sample_dpmpp_3m_sde': ['eta', 's_noise'],
}

sampler_extra_params.update({
    'sample_euler_dy': ['s_churn', 's_tmin', 's_tmax', 's_noise'],
    'sample_euler_smea_dy': ['s_churn', 's_tmin', 's_tmax', 's_noise'],
    'sample_euler_negative': ['s_churn', 's_tmin', 's_tmax', 's_noise'],
    'sample_euler_dy_negative': ['s_churn', 's_tmin', 's_tmax', 's_noise'],
})

k_diffusion_samplers_map = {x.name: x for x in samplers_data_k_diffusion}
k_diffusion_scheduler = {x.name: x.function for x in sd_schedulers.schedulers}

_CONST_COMFY_SAMPLERS = {
    'sample_euler_ancestral': 'sample_euler_ancestral_RF',
    'sample_dpm_2_ancestral': 'sample_dpm_2_ancestral_RF',
    'sample_dpmpp_2s_ancestral': 'sample_dpmpp_2s_ancestral_RF',
    'sample_dpmpp_sde': 'sample_dpmpp_sde',
    'sample_dpmpp_2m_sde': 'sample_dpmpp_2m_sde',
    'sample_dpmpp_3m_sde': 'sample_dpmpp_3m_sde',
}


class CFGDenoiserKDiffusion(sd_samplers_cfg_denoiser.CFGDenoiser):
    @property
    def inner_model(self):
        if self.model_wrap is None:
            self.model_wrap = a1111_table(shared.sd_model)

        return self.model_wrap

    @property
    def latent_image(self):
        return getattr(self, '_latent_image', None)

    @latent_image.setter
    def latent_image(self, value):
        self._latent_image = value

    @latent_image.deleter
    def latent_image(self):
        if hasattr(self, '_latent_image'):
            del self._latent_image

    @property
    def noise(self):
        return getattr(self, '_noise', None)

    @noise.setter
    def noise(self, value):
        self._noise = value

    @noise.deleter
    def noise(self):
        if hasattr(self, '_noise'):
            del self._noise


class KDiffusionSampler(sd_samplers_common.Sampler):
    def __init__(self, funcname, sd_model, options=None):
        super().__init__(funcname)
        self.extra_params = sampler_extra_params.get(funcname, [])
        
        self.options = options or {}
        if callable(funcname):
            self.func = funcname
        elif hasattr(sampling, funcname):
            self.func = getattr(sampling, funcname)
        elif hasattr(sd_samplers_kdiffusion_smea, funcname):
            self.func = getattr(sd_samplers_kdiffusion_smea, funcname)
        else:
            raise ValueError(f"Sampler {funcname} not found in k_diffusion.sampling or sd_samplers_kdiffusion_smea")

        self.model_wrap_cfg = CFGDenoiserKDiffusion(self)
        self.model_wrap = self.model_wrap_cfg.inner_model

    def initialize(self, p):
        extra_params_kwargs = super().initialize(p)
        extra_params_kwargs.update(sampler_options.sampler_kwargs(self.func))
        return extra_params_kwargs

    def get_sigmas(self, p, steps):
        lazy_table(self.model_wrap)
        discard_next_to_last_sigma = self.config is not None and self.config.options.get('discard_next_to_last_sigma', False)
        if opts.always_discard_next_to_last_sigma and not discard_next_to_last_sigma:
            discard_next_to_last_sigma = True
            p.extra_generation_params["Discard penultimate sigma"] = True

        steps += 1 if discard_next_to_last_sigma else 0

        scheduler_name = (p.hr_scheduler if p.is_hr_pass else p.scheduler) or 'Automatic'
        if p.is_hr_pass and p.hr_scheduler in (None, '', 'Use same scheduler'):
            base_scheduler = sd_schedulers.schedulers_map.get(p.scheduler)
            if base_scheduler is not None and base_scheduler.name == 'flow_match':
                scheduler_name = base_scheduler.name
        if scheduler_name == 'Automatic':
            scheduler_name = self.config.options.get('scheduler', None)

        scheduler = sd_schedulers.schedulers_map.get(scheduler_name)

        m_sigma_min, m_sigma_max = self.model_wrap.sigmas[0].item(), self.model_wrap.sigmas[-1].item()
        sigma_min, sigma_max = (0.1, 10) if opts.use_old_karras_scheduler_sigmas else (m_sigma_min, m_sigma_max)

        if p.sampler_noise_scheduler_override:
            sigmas = p.sampler_noise_scheduler_override(steps)
        elif scheduler is not None and scheduler.name in ('flux2', 'flow_match'):
            if scheduler.name == 'flow_match':
                from modules_forge.flow_match import validate_sampler
                validate_sampler(getattr(self.config, "name", None), steps)
                unet = self.model_wrap.inner_model.forge_objects.unet
                sigmas = scheduler.function(steps, unet.get_model_object('model_sampling'), p=p)
            else:
                sigmas = scheduler.function(steps, *sd_schedulers.pass_size(p))
            if not p.is_hr_pass:
                p.extra_generation_params['Schedule type'] = scheduler.label
            elif scheduler.label != p.extra_generation_params.get('Schedule type'):
                p.extra_generation_params['Hires schedule type'] = scheduler.label
        elif scheduler is None or scheduler.function is None:
            sigmas = self.model_wrap.get_sigmas(steps)
        else:
            sigmas_kwargs = {'sigma_min': sigma_min, 'sigma_max': sigma_max}

            if scheduler.label != 'Automatic' and not p.is_hr_pass:
                p.extra_generation_params["Schedule type"] = scheduler.label

            elif scheduler.label != p.extra_generation_params.get("Schedule type"):
                p.extra_generation_params["Hires schedule type"] = scheduler.label

            if opts.sigma_min != 0 and opts.sigma_min != m_sigma_min:
                sigmas_kwargs['sigma_min'] = opts.sigma_min
                p.extra_generation_params["Schedule min sigma"] = opts.sigma_min
            if opts.sigma_max != 0 and opts.sigma_max != m_sigma_max:
                sigmas_kwargs['sigma_max'] = opts.sigma_max
                p.extra_generation_params["Schedule max sigma"] = opts.sigma_max
            elif not scheduler.need_inner_model and not opts.use_old_karras_scheduler_sigmas:
                sigmas_kwargs['sigma_max'] = sigma_max_anchor(p, self.model_wrap, scheduler.label, sigma_max)

            if scheduler.default_rho != -1 and opts.rho != 0 and opts.rho != scheduler.default_rho:
                sigmas_kwargs['rho'] = opts.rho
                p.extra_generation_params["Schedule rho"] = opts.rho

            if scheduler.need_inner_model:
                sigmas_kwargs['inner_model'] = self.model_wrap

            if scheduler.label == 'Beta':
                p.extra_generation_params["Beta schedule alpha"] = opts.beta_dist_alpha
                p.extra_generation_params["Beta schedule beta"] = opts.beta_dist_beta

            sigmas = scheduler.function(n=steps, **sigmas_kwargs, device=shared.device)

        if discard_next_to_last_sigma:
            sigmas = torch.cat([sigmas[:-2], sigmas[-1:]])

        return sigmas.cpu()

    def _resolve_sampling_func(self, unet):
        funcname = getattr(self, 'funcname', None)
        if funcname in _CONST_COMFY_SAMPLERS and getattr(self.func, '__module__', '') == 'k_diff.k_diffusion.sampling':
            model_sampling = unet.get_model_object('model_sampling')
            if isinstance(model_sampling, comfy.model_sampling.CONST):
                return getattr(comfy_sampling, _CONST_COMFY_SAMPLERS[funcname])
        return self.func

    @contextlib.contextmanager
    def _sampling_func_for(self, unet):
        orig_func = self.func
        self.func = self._resolve_sampling_func(unet)
        try:
            yield
        finally:
            self.func = orig_func

    def _build_kdiffusion_kwargs(self, sampler_obj, p, x, sigmas_bounds, sigmas_run, *, is_img2img=False):
        extra_params_kwargs = sampler_obj.initialize(p)
        parameters = inspect.signature(sampler_obj.func).parameters

        if 'sigma_min' in parameters:
            if is_img2img:
                extra_params_kwargs['sigma_min'] = sigmas_bounds[-2] if len(sigmas_bounds) >= 2 else sigmas_run[-1]
            else:
                extra_params_kwargs['sigma_min'] = sampler_obj.model_wrap.sigmas[0].item()
        if 'sigma_max' in parameters:
            if is_img2img:
                extra_params_kwargs['sigma_max'] = sigmas_bounds[0]
            else:
                extra_params_kwargs['sigma_max'] = sampler_obj.model_wrap.sigmas[-1].item()
        if 'n' in parameters:
            extra_params_kwargs['n'] = len(sigmas_run) - 1
        if 'sigma_sched' in parameters:
            extra_params_kwargs['sigma_sched'] = sigmas_run
        if 'sigmas' in parameters:
            extra_params_kwargs['sigmas'] = sigmas_run

        if sampler_obj.config is not None and sampler_obj.config.options.get('brownian_noise', False):
            extra_params_kwargs['noise_sampler'] = sampler_obj.create_noise_sampler(x, sigmas_bounds, p)
        elif sampler_obj.config is not None and sampler_obj.config.options.get('brownian_noise_gpu', False):
            pos_sigmas = sigmas_bounds[sigmas_bounds > 0]
            if len(pos_sigmas) > 0 and not shared.opts.no_dpmpp_sde_batch_determinism:
                sigma_min, sigma_max = pos_sigmas.min(), sigmas_bounds.max()
                current_iter_seeds = p.all_seeds[p.iteration * p.batch_size:(p.iteration + 1) * p.batch_size]
                with sampling_host.comfy_sde_noise():
                    extra_params_kwargs['noise_sampler'] = comfy_sampling.BrownianTreeNoiseSampler(x, sigma_min, sigma_max, seed=current_iter_seeds, cpu=False)

        if 'noise_sampler' in parameters and 'noise_sampler' not in extra_params_kwargs and sampler_obj.func.__module__ == 'comfy.k_diffusion.sampling':
            extra_params_kwargs['noise_sampler'] = lambda sigma, sigma_next: p.rng.next().to(x.device)

        if sampler_obj.config is not None and sampler_obj.config.options.get('solver_type', None) == 'heun':
            extra_params_kwargs['solver_type'] = 'heun'

        return extra_params_kwargs

    def _run_with_refiner_split(self, p, unet, x_in, sigmas_bounds, sigmas_run, full_steps, img2img_offset, conditioning, unconditional_conditioning, image_conditioning, init_latent_for_cfg, *, is_img2img=False):
        ref_cfg, ref_sampler, ref_scheduler = sd_samplers_common.get_refiner_overrides(p)
        if ref_sampler is None and ref_scheduler is None:
            return None
        if not sd_samplers_common.refiner_allowed_for_pass(p):
            return None
        steps_n = len(sigmas_run) - 1
        if steps_n < 2:
            return None
        params_1 = inspect.signature(self.func).parameters
        if 'sigmas' not in params_1 and 'sigma_sched' not in params_1:
            return None

        switch_at = getattr(p, "refiner_switch_at", None)
        switch = next((i for i in range(steps_n) if switch_at is None or i / steps_n >= switch_at), steps_n)
        if switch >= steps_n:
            return None

        from modules import sd_samplers_timesteps

        if sd_samplers.find_sampler_config(ref_sampler) in sd_samplers_timesteps.samplers_data_timesteps:
            sd_samplers_timesteps.validate_timestep_scheduler(p, scheduler=ref_scheduler)

        def resolve_stage2_sigmas(s2):
            if ref_scheduler is None:
                return sigmas_run[switch:]
            orig_sched = p.hr_scheduler if getattr(p, "is_hr_pass", False) else p.scheduler
            saved_scheduler = getattr(s2, "scheduler_name", None)
            override_alter = hasattr(s2, "scheduler_name") and any(
                sd_schedulers.schedulers_map.get(name) is sd_schedulers.schedulers_map["flow_match"]
                for name in (saved_scheduler, ref_scheduler)
            )
            had_sched_lbl = "Schedule type" in p.extra_generation_params
            orig_sched_lbl = p.extra_generation_params.get("Schedule type")
            had_hr_lbl = "Hires schedule type" in p.extra_generation_params
            orig_hr_lbl = p.extra_generation_params.get("Hires schedule type")
            try:
                if override_alter:
                    s2.scheduler_name = ref_scheduler
                if getattr(p, "is_hr_pass", False):
                    p.hr_scheduler = ref_scheduler
                else:
                    p.scheduler = ref_scheduler
                alt_all = s2.get_sigmas(p, full_steps).to(x_in.device)
            finally:
                if override_alter:
                    s2.scheduler_name = saved_scheduler
                if getattr(p, "is_hr_pass", False):
                    p.hr_scheduler = orig_sched
                else:
                    p.scheduler = orig_sched
                if had_sched_lbl:
                    p.extra_generation_params["Schedule type"] = orig_sched_lbl
                else:
                    p.extra_generation_params.pop("Schedule type", None)
                if had_hr_lbl:
                    p.extra_generation_params["Hires schedule type"] = orig_hr_lbl
                else:
                    p.extra_generation_params.pop("Hires schedule type", None)
            alt_sched = alt_all[img2img_offset:]
            alt_tail = alt_sched[switch:]
            if len(alt_tail) < 2:
                return sigmas_run[switch:]
            return sd_samplers_common.align_refiner_sigmas(alt_tail, sigmas_run[switch])

        def run_staged():
            base_cfg = p.cfg_scale
            self.model_wrap_cfg._refiner_stage_done = True
            self.model_wrap_cfg._refiner_cfg_scale = None
            self.model_wrap_cfg.init_latent = init_latent_for_cfg
            if switch > 0:
                sigmas_1 = sigmas_run[:switch + 1]
                kwargs_1 = self._build_kdiffusion_kwargs(self, p, x_in, sigmas_bounds, sigmas_1, is_img2img=is_img2img)
                self.last_latent = x_in
                self.sampler_extra_args = {
                    'cond': conditioning,
                    'image_cond': image_conditioning,
                    'uncond': unconditional_conditioning,
                    'cond_scale': base_cfg,
                    's_min_uncond': self.s_min_uncond,
                    'brownian_seed': list(p.seeds) if getattr(p, 'seeds', None) and len(p.seeds) > 1 else (int(p.seeds[0]) if getattr(p, 'seeds', None) else getattr(p, 'seed', None)),
                    'row_seeds': [int(s) for s in p.seeds] if getattr(p, 'seeds', None) else None,
                }
                x_mid = sampling_host.sample_a1111(self, unet, x_in, sigmas_1, kwargs_1, seed=p.seeds[0])
                if shared.state.interrupted or shared.state.skipped:
                    return x_mid
            else:
                x_mid = x_in

            ckpt_info = getattr(p, "refiner_checkpoint_info", None)
            need_ckpt = ckpt_info is not None and shared.sd_model.sd_checkpoint_info != ckpt_info
            cond2, uncond2 = conditioning, unconditional_conditioning
            change_model = need_ckpt or bool(getattr(p, "_refiner_lora_rules", ()))
            if change_model:
                self.model_wrap_cfg._refiner_stage_done = False
                self.model_wrap_cfg.step = 1
                self.model_wrap_cfg.total_steps = 1
                if sd_samplers_common.apply_refiner(self.model_wrap_cfg, x_mid, sigma=None):
                    cond2 = self.sampler_extra_args['cond']
                    uncond2 = self.sampler_extra_args['uncond']
                self.model_wrap_cfg._refiner_stage_done = True

            unet2 = shared.sd_model.forge_objects.unet
            s2 = sd_samplers.create_sampler(ref_sampler, shared.sd_model, scheduler=ref_scheduler or p.scheduler) if ref_sampler is not None else self
            uses_timesteps = not hasattr(s2, "_sampling_func_for")
            if uses_timesteps:
                sd_samplers_timesteps.validate_timestep_scheduler(p, scheduler=ref_scheduler)
            if s2 is not self and not change_model:
                sampling_prepare(unet2, x=x_mid)
            if uses_timesteps:
                from modules_forge import sampling_link

                sigma_sw = float(sigmas_run[switch])
                x_ddpm = x_mid / ((sigma_sw * sigma_sw + 1.0) ** 0.5)
                moved = sampling_link.move_alphas_cumprod(s2.model_wrap.inner_model, x_ddpm.device)
                try:
                    scheduler_override = {}
                    if ref_scheduler is not None and type(s2) is sd_samplers_timesteps.CompVisSampler:
                        scheduler_override["scheduler"] = ref_scheduler
                    timesteps_all = s2.get_timesteps(p, steps_n, **scheduler_override).to(x_ddpm.device)
                    remaining = max(1, steps_n - switch)
                    timesteps_2 = timesteps_all[:remaining]
                    extra_params_kwargs = s2.initialize(p)
                    params_2 = inspect.signature(s2.func).parameters
                    if 'timesteps' in params_2:
                        extra_params_kwargs['timesteps'] = timesteps_2
                    if 'is_img2img' in params_2:
                        extra_params_kwargs['is_img2img'] = True
                    s2.model_wrap_cfg._refiner_stage_done = True
                    s2.model_wrap_cfg._refiner_cfg_scale = ref_cfg
                    s2.model_wrap_cfg.step = switch
                    s2.model_wrap_cfg.steps = steps_n
                    s2.model_wrap_cfg.total_steps = steps_n
                    s2.model_wrap_cfg.init_latent = init_latent_for_cfg
                    s2.model_wrap_cfg.mask = self.model_wrap_cfg.mask
                    s2.model_wrap_cfg.nmask = self.model_wrap_cfg.nmask
                    s2.last_latent = x_ddpm
                    s2.sampler_extra_args = {
                        'cond': cond2,
                        'image_cond': image_conditioning,
                        'uncond': uncond2,
                        'cond_scale': ref_cfg if ref_cfg is not None else base_cfg,
                        's_min_uncond': s2.s_min_uncond,
                        'brownian_seed': list(p.seeds) if getattr(p, 'seeds', None) and len(p.seeds) > 1 else (int(p.seeds[0]) if getattr(p, 'seeds', None) else getattr(p, 'seed', None)),
                        'row_seeds': [int(s) for s in p.seeds] if getattr(p, 'seeds', None) else None,
                    }
                    sd_samplers_common.record_refiner_params(
                        p,
                        switch_at=switch_at,
                        ckpt_info=ckpt_info if need_ckpt else None,
                        cfg=ref_cfg,
                        sampler=ref_sampler,
                        scheduler=ref_scheduler,
                    )
                    orig_cb = s2.callback_state
                    if switch > 0:
                        s2.callback_state = lambda d: orig_cb(dict(d, i=d['i'] + switch))
                    try:
                        return sampling_host.sample_a1111(s2, unet2, x_ddpm, timesteps_2, extra_params_kwargs, seed=p.seeds[0])
                    finally:
                        s2.callback_state = orig_cb
                finally:
                    sampling_link.restore_alphas_cumprod(moved)
            with s2._sampling_func_for(unet2):
                s2.model_wrap_cfg._refiner_stage_done = True
                s2.model_wrap_cfg._refiner_cfg_scale = ref_cfg
                sigmas_2 = resolve_stage2_sigmas(s2)
                bounds_2 = sigmas_2 if is_img2img and ref_scheduler is not None else sigmas_bounds
                kwargs_2 = self._build_kdiffusion_kwargs(s2, p, x_mid, bounds_2, sigmas_2, is_img2img=is_img2img)
                params_2 = inspect.signature(s2.func).parameters
                if 'sigma_max' in params_2 and 'sigmas' not in params_2 and 'sigma_sched' not in params_2:
                    kwargs_2['sigma_max'] = float(sigmas_run[switch])
                s2.model_wrap_cfg.step = switch
                s2.model_wrap_cfg.steps = steps_n
                s2.model_wrap_cfg.total_steps = steps_n
                s2.model_wrap_cfg.init_latent = init_latent_for_cfg
                s2.model_wrap_cfg.mask = self.model_wrap_cfg.mask
                s2.model_wrap_cfg.nmask = self.model_wrap_cfg.nmask
                s2.last_latent = x_mid
                s2.sampler_extra_args = {
                    'cond': cond2,
                    'image_cond': image_conditioning,
                    'uncond': uncond2,
                    'cond_scale': ref_cfg if ref_cfg is not None else base_cfg,
                    's_min_uncond': s2.s_min_uncond,
                    'brownian_seed': list(p.seeds) if getattr(p, 'seeds', None) and len(p.seeds) > 1 else (int(p.seeds[0]) if getattr(p, 'seeds', None) else getattr(p, 'seed', None)),
                    'row_seeds': [int(s) for s in p.seeds] if getattr(p, 'seeds', None) else None,
                }
                sd_samplers_common.record_refiner_params(
                    p,
                    switch_at=switch_at,
                    ckpt_info=ckpt_info if need_ckpt else None,
                    cfg=ref_cfg,
                    sampler=ref_sampler,
                    scheduler=ref_scheduler,
                )
                orig_cb = s2.callback_state
                if switch > 0:
                    s2.callback_state = lambda d: orig_cb(dict(d, i=d['i'] + switch))
                try:
                    return sampling_host.sample_a1111(s2, unet2, x_mid, sigmas_2, kwargs_2, seed=p.seeds[0])
                finally:
                    s2.callback_state = orig_cb

        self.p = p
        self.model_wrap_cfg.p = p
        return self.launch_sampling(steps_n, run_staged)

    def sample_img2img(self, p, x, noise, conditioning, unconditional_conditioning, steps=None, image_conditioning=None):
        unet = self.model_wrap.inner_model.forge_objects.unet
        orig_x_device = x.device
        target_dev = getattr(unet, 'load_device', None)
        if target_dev is not None and x.device != target_dev:
            x = x.to(target_dev)
        if target_dev is not None and noise.device != target_dev:
            noise = noise.to(target_dev)
        sampling_prepare(unet, x=x)
        try:
            lazy_table(self.model_wrap)

            with self._sampling_func_for(unet):
                self.model_wrap.log_sigmas = self.model_wrap.log_sigmas.to(x.device)
                self.model_wrap.sigmas = self.model_wrap.sigmas.to(x.device)

                steps, t_enc = sd_samplers_common.setup_img2img_steps(p, steps)

                sigmas = self.get_sigmas(p, steps).to(x.device)
                img2img_offset = steps - t_enc - 1
                sigma_sched = sigmas[img2img_offset:]

                x = x.to(noise)
                xi = self.model_wrap.inner_model.forge_objects.unet.get_model_object('model_sampling').noise_scaling(sigma_sched[0], noise, x)

                if opts.img2img_extra_noise > 0:
                    p.extra_generation_params["Extra noise"] = opts.img2img_extra_noise
                    extra_noise_params = ExtraNoiseParams(noise, x, xi)
                    extra_noise_callback(extra_noise_params)
                    noise = extra_noise_params.noise
                    xi += noise * opts.img2img_extra_noise

                samples = self._run_with_refiner_split(
                    p, unet, xi, sigmas, sigma_sched, steps, img2img_offset,
                    conditioning, unconditional_conditioning, image_conditioning, x, is_img2img=True,
                )
                if samples is None:
                    extra_params_kwargs = self._build_kdiffusion_kwargs(self, p, x, sigmas, sigma_sched, is_img2img=True)
                    self.model_wrap_cfg.init_latent = x
                    self.last_latent = x
                    self.sampler_extra_args = {
                        'cond': conditioning,
                        'image_cond': image_conditioning,
                        'uncond': unconditional_conditioning,
                        'cond_scale': p.cfg_scale,
                        's_min_uncond': self.s_min_uncond,
                        'brownian_seed': list(p.seeds) if getattr(p, 'seeds', None) and len(p.seeds) > 1 else (int(p.seeds[0]) if getattr(p, 'seeds', None) else getattr(p, 'seed', None)),
                        'row_seeds': [int(s) for s in p.seeds] if getattr(p, 'seeds', None) else None,
                    }
                    samples = self.launch_sampling(t_enc + 1, lambda: sampling_host.sample_a1111(self, unet, xi, sigma_sched, extra_params_kwargs, seed=p.seeds[0]))
        finally:
            sampling_cleanup(shared.sd_model.forge_objects.unet)

        self.add_infotext(p)

        if samples.device != orig_x_device:
            samples = samples.to(orig_x_device)
        return samples

    def sample(self, p, x, conditioning, unconditional_conditioning, steps=None, image_conditioning=None):
        unet = self.model_wrap.inner_model.forge_objects.unet
        orig_x_device = x.device
        target_dev = getattr(unet, 'load_device', None)
        if target_dev is not None and x.device != target_dev:
            x = x.to(target_dev)
        sampling_prepare(unet, x=x)
        try:
            lazy_table(self.model_wrap)

            with self._sampling_func_for(unet):
                self.model_wrap.log_sigmas = self.model_wrap.log_sigmas.to(x.device)
                self.model_wrap.sigmas = self.model_wrap.sigmas.to(x.device)

                steps = steps or p.steps

                sigmas = self.get_sigmas(p, steps).to(x.device)

                if opts.sgm_noise_multiplier:
                    p.extra_generation_params["SGM noise multiplier"] = True
                    x = x * torch.sqrt(1.0 + sigmas[0] ** 2.0)
                else:
                    x = self.model_wrap.inner_model.forge_objects.unet.get_model_object('model_sampling').noise_scaling(sigmas[0], x, torch.zeros_like(x))

                samples = self._run_with_refiner_split(
                    p, unet, x, sigmas, sigmas, steps, 0,
                    conditioning, unconditional_conditioning, image_conditioning, None, is_img2img=False,
                )
                if samples is None:
                    extra_params_kwargs = self._build_kdiffusion_kwargs(self, p, x, sigmas, sigmas, is_img2img=False)
                    self.last_latent = x
                    self.sampler_extra_args = {
                        'cond': conditioning,
                        'image_cond': image_conditioning,
                        'uncond': unconditional_conditioning,
                        'cond_scale': p.cfg_scale,
                        's_min_uncond': self.s_min_uncond,
                        'brownian_seed': list(p.seeds) if getattr(p, 'seeds', None) and len(p.seeds) > 1 else (int(p.seeds[0]) if getattr(p, 'seeds', None) else getattr(p, 'seed', None)),
                        'row_seeds': [int(s) for s in p.seeds] if getattr(p, 'seeds', None) else None,
                    }
                    samples = self.launch_sampling(steps, lambda: sampling_host.sample_a1111(self, unet, x, sigmas, extra_params_kwargs, seed=p.seeds[0]))
        finally:
            sampling_cleanup(shared.sd_model.forge_objects.unet)

        self.add_infotext(p)

        if samples.device != orig_x_device:
            samples = samples.to(orig_x_device)
        return samples

