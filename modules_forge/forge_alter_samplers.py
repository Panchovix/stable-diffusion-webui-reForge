import torch
from modules import sd_samplers_kdiffusion, sd_samplers_common, sd_schedulers

from modules_forge import samplers_extra as k_diffusion_sampling
from modules_forge.schedulers_extra import calculate_sigmas
from modules_forge import sampler_options
from modules_forge.sampling_link import table_model_sampling
from modules import shared


ADAPTIVE_SOLVERS = {"dopri8", "dopri5", "bosh3", "fehlberg2", "adaptive_heun"}
FIXED_SOLVERS = {"euler", "midpoint", "rk4", "heun3", "explicit_adams", "implicit_adams"}
ALL_SOLVERS = list(ADAPTIVE_SOLVERS | FIXED_SOLVERS)
ALL_SOLVERS.sort()

class AlterSampler(sd_samplers_kdiffusion.KDiffusionSampler):
    def __init__(self, sd_model, sampler_name, solver=None, rtol=None, atol=None):
        self.sampler_name = sampler_name
        self.scheduler_name = None
        self.unet = sd_model.forge_objects.unet
        self.model = sd_model
        self.solver = solver
        self.rtol = rtol
        self.atol = atol
        self.solver = solver
        self.rtol = rtol
        self.atol = atol
        
        sampler_functions = {
            'euler_comfy': k_diffusion_sampling.sample_euler,
            'euler_ancestral_comfy': k_diffusion_sampling.sample_euler_ancestral,
            'euler_ancestral_comfy_RF': k_diffusion_sampling.sample_euler_ancestral_RF,
            'euler_a2': k_diffusion_sampling.sample_euler_a2,
            'heun_comfy': k_diffusion_sampling.sample_heun,
            'dpmpp_2s_ancestral_comfy': k_diffusion_sampling.sample_dpmpp_2s_ancestral,
            'dpmpp_sde_comfy': k_diffusion_sampling.sample_dpmpp_sde,
            'dpmpp_2m_comfy': k_diffusion_sampling.sample_dpmpp_2m,
            'dpmpp_2m_sde_comfy': k_diffusion_sampling.sample_dpmpp_2m_sde,
            'dpmpp_3m_sde_comfy': k_diffusion_sampling.sample_dpmpp_3m_sde,
            'euler_ancestral_turbo': k_diffusion_sampling.sample_euler_ancestral,
            'dpmpp_2m_turbo': k_diffusion_sampling.sample_dpmpp_2m,
            'dpmpp_2m_sde_turbo': k_diffusion_sampling.sample_dpmpp_2m_sde,
            'ddpm': k_diffusion_sampling.sample_ddpm,
            'heunpp2': k_diffusion_sampling.sample_heunpp2,
            'ipndm': k_diffusion_sampling.sample_ipndm,
            'ipndm_v': k_diffusion_sampling.sample_ipndm_v,
            'deis': k_diffusion_sampling.sample_deis,
            'euler_cfg_pp': k_diffusion_sampling.sample_euler_cfg_pp,
            'euler_ancestral_cfg_pp': k_diffusion_sampling.sample_euler_ancestral_cfg_pp,
            'dpmpp_2s_ancestral_cfg_pp': k_diffusion_sampling.sample_dpmpp_2s_ancestral_cfg_pp,
            'sample_dpmpp_2s_ancestral_RF': k_diffusion_sampling.sample_dpmpp_2s_ancestral_RF,
            'dpmpp_2s_ancestral_cfg_pp_dyn': k_diffusion_sampling.sample_dpmpp_2s_ancestral_cfg_pp_dyn,
            'dpmpp_2s_ancestral_cfg_pp_intern': k_diffusion_sampling.sample_dpmpp_2s_ancestral_cfg_pp_intern,
            'dpmpp_sde_cfg_pp': k_diffusion_sampling.sample_dpmpp_sde_cfg_pp,
            'dpmpp_2m_cfg_pp': k_diffusion_sampling.sample_dpmpp_2m_cfg_pp,
            'ode_bosh3': self.sample_ode_bosh3,
            'ode_fehlberg2': self.sample_ode_fehlberg2,
            'ode_adaptive_heun': self.sample_ode_adaptive_heun,
            'ode_dopri5': self.sample_ode_dopri5,
            'ode_custom':self.sample_ode_custom,
            'dpmpp_3m_sde_cfg_pp': k_diffusion_sampling.sample_dpmpp_3m_sde_cfg_pp,
            'dpmpp_2m_dy': k_diffusion_sampling.sample_dpmpp_2m_dy,
            'dpmpp_3m_dy': k_diffusion_sampling.sample_dpmpp_3m_dy,
            'dpmpp_3m_sde_dy': k_diffusion_sampling.sample_dpmpp_3m_sde_dy,
            'euler_dy_cfg_pp': k_diffusion_sampling.sample_euler_dy_cfg_pp,
            'euler_smea_dy_cfg_pp': k_diffusion_sampling.sample_euler_smea_dy_cfg_pp,
            'euler_ancestral_dy_cfg_pp': k_diffusion_sampling.sample_euler_ancestral_dy_cfg_pp,
            'dpmpp_2m_dy_cfg_pp': k_diffusion_sampling.sample_dpmpp_2m_dy_cfg_pp,
            'clyb_4m_sde_momentumized': k_diffusion_sampling.sample_clyb_4m_sde_momentumized,
            'res_solver': k_diffusion_sampling.sample_res_solver,
            'kohaku_lonyu_yog_cfg_pp': k_diffusion_sampling.sample_kohaku_lonyu_yog_cfg_pp,
            'custom_sampler': k_diffusion_sampling.sample_custom,
            'res_multistep' : k_diffusion_sampling.sample_res_multistep,
            'res_multistep_cfg_pp' : k_diffusion_sampling.sample_res_multistep_cfg_pp,
            'res_multistep_ancestral' : k_diffusion_sampling.sample_res_multistep_ancestral,
            'res_multistep_ancestral_cfg_pp' : k_diffusion_sampling.sample_res_multistep_ancestral_cfg_pp,
            'gradient_estimation' : k_diffusion_sampling.sample_gradient_estimation,
            'gradient_estimation_CFG++' : k_diffusion_sampling.sample_gradient_estimation_cfg_pp,
            'Kohaku_LoNyu_Yog' : k_diffusion_sampling.sample_Kohaku_LoNyu_Yog,
            'ER SDE': k_diffusion_sampling.sample_er_sde,
            'SEEDS_2': k_diffusion_sampling.sample_seeds_2,
            'SEEDS_3': k_diffusion_sampling.sample_seeds_3,
            'SA-Solver': k_diffusion_sampling.sample_sa_solver,
            'SA-Solver-Pece': k_diffusion_sampling.sample_sa_solver_pece,
            'dpmpp_sde_classic': k_diffusion_sampling.sample_dpmpp_sde_classic,
            'exp_heun2': k_diffusion_sampling.sample_exp_heun_2_x0,
            'exp_heun2_sde': k_diffusion_sampling.sample_exp_heun_2_x0_sde,
            'ab3': k_diffusion_sampling.sample_ab3,
            'cfgpp_ud10_ab': k_diffusion_sampling.sample_cfgpp_ud10_ab,
            'dpmpp_sde_gpu': k_diffusion_sampling.sample_dpmpp_sde_gpu,
            'dpmpp_2m_sde_gpu': k_diffusion_sampling.sample_dpmpp_2m_sde_gpu,
            'dpmpp_2m_sde_heun_gpu': k_diffusion_sampling.sample_dpmpp_2m_sde_heun_gpu,
            'dpmpp_3m_sde_gpu': k_diffusion_sampling.sample_dpmpp_3m_sde_gpu,
            'uni_pc': k_diffusion_sampling.sample_unipc,
            'uni_pc_bh2': k_diffusion_sampling.sample_unipc_bh2,
        }
        
        sampler_function = sampler_functions.get(sampler_name)
        if sampler_function is None:
            raise ValueError(f"Unknown sampler: {sampler_name}")
        
        super().__init__(sampler_function, sd_model, None)

    def sample_func(self, model, x, sigmas, extra_args=None, callback=None, disable=None):
        if self.sampler_name == 'ode_bosh3':
            return self.sample_ode_bosh3(model, x, sigmas, extra_args, callback, disable)
        elif self.sampler_name == 'ode_fehlberg2':
            return self.sample_ode_fehlberg2(model, x, sigmas, extra_args, callback, disable)
        elif self.sampler_name == 'ode_adaptive_heun':
            return self.sample_ode_adaptive_heun(model, x, sigmas, extra_args, callback, disable)
        elif self.sampler_name == 'ode_dopri5':
            return self.sample_ode_dopri5(model, x, sigmas, extra_args, callback, disable)
        elif self.sampler_name == 'ode_custom':
            return self.sample_ode_custom(model, x, sigmas, extra_args, callback, disable)
        else:
            # For non-ODE samplers, use the original sampler function
            return super().sample_func(model, x, sigmas, extra_args, callback, disable)

    def sample_ode_bosh3(self, model, x, sigmas, extra_args=None, callback=None, disable=None):
        return k_diffusion_sampling.sample_ode(model, x, sigmas, extra_args=extra_args, callback=callback, disable=disable,
                                               solver="bosh3", 
                                               rtol=10**shared.opts.ode_bosh3_rtol, 
                                               atol=10**shared.opts.ode_bosh3_atol, 
                                               max_steps=shared.opts.ode_bosh3_max_steps)

    def sample_ode_fehlberg2(self, model, x, sigmas, extra_args=None, callback=None, disable=None):
        return k_diffusion_sampling.sample_ode(model, x, sigmas, extra_args=extra_args, callback=callback, disable=disable,
                                               solver="fehlberg2", 
                                               rtol=10**shared.opts.ode_fehlberg2_rtol, 
                                               atol=10**shared.opts.ode_fehlberg2_atol, 
                                               max_steps=shared.opts.ode_fehlberg2_max_steps)

    def sample_ode_adaptive_heun(self, model, x, sigmas, extra_args=None, callback=None, disable=None):
        return k_diffusion_sampling.sample_ode(model, x, sigmas, extra_args=extra_args, callback=callback, disable=disable,
                                               solver="adaptive_heun", 
                                               rtol=10**shared.opts.ode_adaptive_heun_rtol, 
                                               atol=10**shared.opts.ode_adaptive_heun_atol, 
                                               max_steps=shared.opts.ode_adaptive_heun_max_steps)

    def sample_ode_dopri5(self, model, x, sigmas, extra_args=None, callback=None, disable=None):
        return k_diffusion_sampling.sample_ode(model, x, sigmas, extra_args=extra_args, callback=callback, disable=disable,
                                               solver="dopri5", 
                                               rtol=10**shared.opts.ode_dopri5_rtol, 
                                               atol=10**shared.opts.ode_dopri5_atol, 
                                               max_steps=shared.opts.ode_dopri5_max_steps)

    def sample_ode_custom(self, model, x, sigmas, extra_args=None, callback=None, disable=None):
        solver = shared.opts.ode_custom_solver
        rtol = 10**shared.opts.ode_custom_rtol if solver in ADAPTIVE_SOLVERS else None
        atol = 10**shared.opts.ode_custom_atol if solver in ADAPTIVE_SOLVERS else None
        max_steps = shared.opts.ode_custom_max_steps
        
        return k_diffusion_sampling.sample_ode(model, x, sigmas, extra_args=extra_args, callback=callback, disable=disable,
                                               solver=solver, rtol=rtol, atol=atol, max_steps=max_steps)
    
    def sample(self, p, x, conditioning, unconditional_conditioning, steps=None, image_conditioning=None):
        self.scheduler_name = p.scheduler
        return super().sample(p, x, conditioning, unconditional_conditioning, steps, image_conditioning)

    def sample_img2img(self, p, x, noise, conditioning, unconditional_conditioning, steps=None, image_conditioning=None):
        self.scheduler_name = p.scheduler
        return super().sample_img2img(p, x, noise, conditioning, unconditional_conditioning, steps, image_conditioning)

    def get_sigmas(self, p, steps):
        # A Hires override can select Flux2 or override a Flux2 base pass.
        hires = getattr(p, "is_hr_pass", False)
        hr_schedule = getattr(p, "hr_scheduler", None) if hires else None
        schedule = hr_schedule or self.scheduler_name or getattr(p, "scheduler", None) or "Normal"
        if hires and hr_schedule == "Use same scheduler":
            base = sd_schedulers.schedulers_map.get(self.scheduler_name or p.scheduler)
            if base is not None and base.name == "flow_match":
                schedule = base.name
        discard_penultimate = self.config is not None and self.config.options.get("discard_next_to_last_sigma", False)
        calc_steps = steps + int(discard_penultimate)
        entry = sd_schedulers.schedulers_map.get(schedule)
        if entry is not None and entry.name == "flow_match":
            if shared.opts.always_discard_next_to_last_sigma and not discard_penultimate:
                discard_penultimate = True
                calc_steps += 1
                p.extra_generation_params["Discard penultimate sigma"] = True
            override = getattr(p, "sampler_noise_scheduler_override", None)
            if override is not None:
                sigmas = override(calc_steps)
            else:
                unet = self.model.forge_objects.unet
                sigmas = entry.function(calc_steps, unet.get_model_object("model_sampling"), p=p)
                if not hires:
                    p.extra_generation_params["Schedule type"] = entry.label
                elif entry.label != p.extra_generation_params.get("Schedule type"):
                    p.extra_generation_params["Hires schedule type"] = entry.label
            if discard_penultimate:
                sigmas = torch.cat([sigmas[:-2], sigmas[-1:]])
            return sigmas.to(self.unet.load_device)

        if schedule.lower() == "flux2":
            sigmas = sd_schedulers.flux2_scheduler(calc_steps, *sd_schedulers.pass_size(p))
            if discard_penultimate:
                sigmas = torch.cat([sigmas[:-2], sigmas[-1:]])
            return sigmas.to(self.unet.load_device)

        forge_schedulers = {
            "Normal": "normal",
            "Karras": "karras",
            "Exponential": "exponential",
            "SGM Uniform": "sgm_uniform",
            "Simple": "simple",
            "DDIM": "ddim_uniform",
            "Align Your Steps": "ays",
            "Align Your Steps GITS": "ays_gits",
            "Align Your Steps 11": "ays_11steps",
            "Align Your Steps 32": "ays_32steps",
            "KL Optimal": "kl_optimal",
            "Beta": "beta",
            "Linear Quadratic": "linear_quadratic",
            "Sinusoidal SF": "sinusoidal_sf",
            "Invcosinusoidal SF": "invcosinusoidal_sf",
            "React Cosinusoidal DynSF": "react_cosinusoidal_dynsf",
            "Cosine": "cosine",
            "Cosine-exponential Blend": "cosexpblend",
            "Phi": "phi",
            "Laplace": "laplace",
            "Karras Dynamic": "karras_dynamic",
            "Uniform": "uniform",
            "Polyexponential": "polyexponential",
            "Turbo": "turbo",
            "Align Your Steps Custom": "ays_custom",
        }
        
        use_turbo = self.sampler_name.endswith('_turbo') or schedule.lower() == "turbo"
    
        forge_schedulers_lower = {k.lower(): v for k, v in forge_schedulers.items()}
        scheduler_key_lower = schedule.lower()
        
        if scheduler_key_lower in forge_schedulers_lower:
            matched_scheduler = forge_schedulers_lower[scheduler_key_lower]
        else:
            from modules_forge import schedulers_extra
            entry = sd_schedulers.schedulers_map.get(schedule)
            if entry is None:
                entry = next(
                    (s for s in sd_schedulers.schedulers if s.name.lower() == scheduler_key_lower or s.label.lower() == scheduler_key_lower),
                    None,
                )
            if entry is not None and entry.name in schedulers_extra.SCHEDULER_HANDLERS:
                matched_scheduler = entry.name
            elif scheduler_key_lower in schedulers_extra.SCHEDULER_HANDLERS:
                matched_scheduler = scheduler_key_lower
            else:
                # Default to 'normal' if not available
                matched_scheduler = 'normal'

        model_sampling = table_model_sampling(self.model.forge_objects.unet.get_model_object('model_sampling'))
        try:
            if use_turbo:
                # Use Turbo scheduler
                timesteps = torch.flip(torch.arange(1, calc_steps + 1) * float(1000.0 / calc_steps) - 1, (0,)).round().long().clip(0, 999)
                sigmas = model_sampling.sigma(timesteps)
                sigmas = torch.cat([sigmas, sigmas.new_zeros([1])])
            else:
                sigmas = calculate_sigmas(model_sampling, matched_scheduler, calc_steps, is_sdxl=getattr(self.model, "is_sdxl", False), **sampler_options.scheduler_kwargs(matched_scheduler))
        except Exception as e:
            print(f"Error calculating sigmas for scheduler {matched_scheduler}: {str(e)}")
            print("Falling back to normal scheduler")
            sigmas = calculate_sigmas(model_sampling, "normal", calc_steps, is_sdxl=getattr(self.model, "is_sdxl", False))

        if sigmas is None:
            raise ValueError(f"Invalid scheduler: {schedule}")

        if discard_penultimate and len(sigmas) >= 3:
            sigmas = torch.cat([sigmas[:-2], sigmas[-1:]])

        return sigmas.to(self.unet.load_device)


def build_constructor(sampler_name):
    def constructor(model):
        return AlterSampler(model, sampler_name)
    return constructor

samplers_data_alter = [
    sd_samplers_common.SamplerData('DPM++ SDE Classic', build_constructor(sampler_name='dpmpp_sde_classic'), ['dpmpp_sde_classic'], {}),
    sd_samplers_common.SamplerData('ER SDE', build_constructor(sampler_name='ER SDE'), ['ER SDE'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('Kohaku_LoNyu_Yog', build_constructor(sampler_name='Kohaku_LoNyu_Yog'), ['Kohaku_LoNyu_Yog'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('Euler CFG++', build_constructor(sampler_name='euler_cfg_pp'), ['euler_cfg_pp'], {}),
    sd_samplers_common.SamplerData('Euler Ancestral CFG++', build_constructor(sampler_name='euler_ancestral_cfg_pp'), ['euler_ancestral_cfg_pp'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('DPM++ 2S Ancestral CFG++', build_constructor(sampler_name='dpmpp_2s_ancestral_cfg_pp'), ['dpmpp_2s_ancestral_cfg_pp'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('DPM++ 2M CFG++', build_constructor(sampler_name='dpmpp_2m_cfg_pp'), ['dpmpp_2m_cfg_pp'], {}),
    sd_samplers_common.SamplerData('DPM++ SDE CFG++', build_constructor(sampler_name='dpmpp_sde_cfg_pp'), ['dpmpp_sde_cfg_pp'], {}),
    sd_samplers_common.SamplerData('DPM++ 3M SDE CFG++', build_constructor(sampler_name='dpmpp_3m_sde_cfg_pp'), ['dpmpp_3m_sde_cfg_pp'], {}),
    sd_samplers_common.SamplerData('Euler DY CFG++', build_constructor(sampler_name='euler_dy_cfg_pp'), ['euler_dy_cfg_pp'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('Euler SMEA DY CFG++', build_constructor(sampler_name='euler_smea_dy_cfg_pp'), ['euler_smea_dy_cfg_pp'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('Euler A DY CFG++', build_constructor(sampler_name='euler_ancestral_dy_cfg_pp'), ['euler_ancestral_dy_cfg_pp'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('DPM++ 2M DY CFG++', build_constructor(sampler_name='dpmpp_2m_dy_cfg_pp'), ['dpmpp_2m_dy_cfg_pp'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('RES Multistep', build_constructor(sampler_name='res_multistep'), ['res_multistep'], {}),
    sd_samplers_common.SamplerData('RES Multistep CFG++', build_constructor(sampler_name='res_multistep_cfg_pp'), ['res_multistep_cfg_pp'], {}),
    sd_samplers_common.SamplerData('RES Multistep Ancestral', build_constructor(sampler_name='res_multistep_ancestral'), ['res_multistep_ancestral', 'Res Multistep A'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('RES Multistep Ancestral CFG++', build_constructor(sampler_name='res_multistep_ancestral_cfg_pp'), ['res_multistep_ancestral_cfg_pp', 'Res Multistep A CFG++'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('Gradient Estimation', build_constructor(sampler_name='gradient_estimation'), ['gradient_estimation'], {}),
    sd_samplers_common.SamplerData('Gradient Estimation CFG++', build_constructor(sampler_name='gradient_estimation_CFG++'), ['gradient_estimation_CFG++', 'gradient_estimation_cfg_pp'], {}),
    sd_samplers_common.SamplerData('SEEDS 2 DP', build_constructor(sampler_name='SEEDS_2'), ['SEEDS_2', 'seeds_2', 'SEEDS 2'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('SEEDS 3 DP', build_constructor(sampler_name='SEEDS_3'), ['SEEDS_3', 'seeds_3', 'SEEDS 3'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('SA-Solver', build_constructor(sampler_name='SA-Solver'), ['SA-Solver', 'sa_solver', 'SA Solver'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('SA-Solver-Pece', build_constructor(sampler_name='SA-Solver-Pece'), ['SA-Solver-Pece', 'sa_solver_pece', 'SA Solver PECE'], {'uses_ensd': True}),
    # sd_samplers_common.SamplerData('Kohaku_LoNyu_Yog CFG++', build_constructor(sampler_name='kohaku_lonyu_yog_cfg_pp'), ['kohaku_lonyu_yog_cfg_pp'], {}),
    sd_samplers_common.SamplerData('EXP Heun 2 x0', build_constructor(sampler_name='exp_heun2'), ['exp_heun2', 'exp_heun_2_x0'], {}),
    sd_samplers_common.SamplerData('EXP Heun 2 x0 SDE', build_constructor(sampler_name='exp_heun2_sde'), ['exp_heun2_sde', 'exp_heun_2_x0_sde'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('AB3', build_constructor(sampler_name='ab3'), ['ab3'], {}),
    sd_samplers_common.SamplerData('CFG++ UD10 AB', build_constructor(sampler_name='cfgpp_ud10_ab'), ['cfgpp_ud10_ab'], {}),
    sd_samplers_common.SamplerData('DPM++ SDE GPU', build_constructor(sampler_name='dpmpp_sde_gpu'), ['dpmpp_sde_gpu'], {'second_order': True, 'brownian_noise_gpu': True}),
    sd_samplers_common.SamplerData('DPM++ 2M SDE GPU', build_constructor(sampler_name='dpmpp_2m_sde_gpu'), ['dpmpp_2m_sde_gpu'], {'brownian_noise_gpu': True}),
    sd_samplers_common.SamplerData('DPM++ 2M SDE Heun GPU', build_constructor(sampler_name='dpmpp_2m_sde_heun_gpu'), ['dpmpp_2m_sde_heun_gpu'], {'brownian_noise_gpu': True, 'solver_type': 'heun'}),
    sd_samplers_common.SamplerData('DPM++ 3M SDE GPU', build_constructor(sampler_name='dpmpp_3m_sde_gpu'), ['dpmpp_3m_sde_gpu'], {'brownian_noise_gpu': True}),
    sd_samplers_common.SamplerData('UniPC Comfy', build_constructor(sampler_name='uni_pc'), ['uni_pc'], {'discard_next_to_last_sigma': True}),
    sd_samplers_common.SamplerData('UniPC BH2', build_constructor(sampler_name='uni_pc_bh2'), ['uni_pc_bh2'], {'discard_next_to_last_sigma': True}),
    sd_samplers_common.SamplerData('DPM++ 2M DY', build_constructor(sampler_name='dpmpp_2m_dy'), ['dpmpp_2m_dy'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('DPM++ 3M DY', build_constructor(sampler_name='dpmpp_3m_dy'), ['dpmpp_3m_dy'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('DPM++ 3M SDE DY', build_constructor(sampler_name='dpmpp_3m_sde_dy'), ['dpmpp_3m_sde_dy'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('DDPM', build_constructor(sampler_name='ddpm'), ['ddpm'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('HeunPP2', build_constructor(sampler_name='heunpp2'), ['heunpp2'], {}),
    sd_samplers_common.SamplerData('IPNDM', build_constructor(sampler_name='ipndm'), ['ipndm'], {}),
    sd_samplers_common.SamplerData('IPNDM_V', build_constructor(sampler_name='ipndm_v'), ['ipndm_v'], {}),
    sd_samplers_common.SamplerData('DEIS', build_constructor(sampler_name='deis'), ['deis'], {}),
    sd_samplers_common.SamplerData('RES Solver', build_constructor(sampler_name='res_solver'), ['res_solver'], {}),
    sd_samplers_common.SamplerData('ODE (Bosh3)', build_constructor(sampler_name='ode_bosh3'), ['ode_bosh3'], {}),
    sd_samplers_common.SamplerData('ODE (Fehlberg2)', build_constructor(sampler_name='ode_fehlberg2'), ['ode_fehlberg2'], {}),
    sd_samplers_common.SamplerData('ODE (Adaptive Heun)', build_constructor(sampler_name='ode_adaptive_heun'), ['ode_adaptive_heun'], {}),
    sd_samplers_common.SamplerData('ODE (Dopri5)', build_constructor(sampler_name='ode_dopri5'), ['ode_dopri5'], {}),
    sd_samplers_common.SamplerData('ODE Custom', build_constructor(sampler_name='ode_custom'), ['ode_custom'], {}),
    sd_samplers_common.SamplerData('Euler A Turbo', build_constructor(sampler_name='euler_ancestral_turbo'), ['euler_ancestral_turbo'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('DPM++ 2M Turbo', build_constructor(sampler_name='dpmpp_2m_turbo'), ['dpmpp_2m_turbo'], {}),
    sd_samplers_common.SamplerData('DPM++ 2M SDE Turbo', build_constructor(sampler_name='dpmpp_2m_sde_turbo'), ['dpmpp_2m_sde_turbo'], {}),
    sd_samplers_common.SamplerData('Euler Comfy', build_constructor(sampler_name='euler_comfy'), ['euler_comfy'], {}),
    sd_samplers_common.SamplerData('Euler A Comfy', build_constructor(sampler_name='euler_ancestral_comfy'), ['euler_ancestral_comfy'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('Euler A Comfy RF', build_constructor(sampler_name='euler_ancestral_comfy_RF'), ['euler_ancestral_comfy_RF'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('Euler A2', build_constructor(sampler_name='euler_a2'), ['euler_a2'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('Heun Comfy', build_constructor(sampler_name='heun_comfy'), ['heun_comfy'], {}),
    sd_samplers_common.SamplerData('DPM++ 2S Ancestral Comfy', build_constructor(sampler_name='dpmpp_2s_ancestral_comfy'), ['dpmpp_2s_ancestral_comfy'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('DPM++ 2S Ancestral Comfy RF', build_constructor(sampler_name='sample_dpmpp_2s_ancestral_RF'), ['sample_dpmpp_2s_ancestral_RF'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('DPM++ SDE Comfy', build_constructor(sampler_name='dpmpp_sde_comfy'), ['dpmpp_sde_comfy'], {}),
    sd_samplers_common.SamplerData('DPM++ 2M Comfy', build_constructor(sampler_name='dpmpp_2m_comfy'), ['dpmpp_2m_comfy'], {}),
    sd_samplers_common.SamplerData('DPM++ 2M SDE Comfy', build_constructor(sampler_name='dpmpp_2m_sde_comfy'), ['dpmpp_2m_sde_comfy'], {}),
    sd_samplers_common.SamplerData('DPM++ 3M SDE Comfy', build_constructor(sampler_name='dpmpp_3m_sde_comfy'), ['dpmpp_3m_sde_comfy'], {}),
    # sd_samplers_common.SamplerData('CLYB 4M SDE Momentumized', build_constructor(sampler_name='clyb_4m_sde_momentumized'), ['clyb_4m_sde_momentumized'], {}), 
    sd_samplers_common.SamplerData('DPM++ 2S Ancestral CFG++ Dyn', build_constructor(sampler_name='dpmpp_2s_ancestral_cfg_pp_dyn'), ['dpmpp_2s_ancestral_cfg_pp_dyn'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('DPM++ 2S Ancestral CFG++ Intern', build_constructor(sampler_name='dpmpp_2s_ancestral_cfg_pp_intern'), ['dpmpp_2s_ancestral_cfg_pp_intern'], {'uses_ensd': True}),
    sd_samplers_common.SamplerData('Custom Sampler', build_constructor(sampler_name='custom_sampler'), ['custom_sampler'], {}),
]
