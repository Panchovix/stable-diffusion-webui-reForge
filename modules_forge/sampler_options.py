from modules import shared
from modules_forge import schedulers_extra

OVERRIDE = 'override'
DEFAULT = 'default'

SAMPLERS = {
    'get_ancestral_step': {'ancestral_eta': DEFAULT},
    'sample_euler': {'euler_og_s_churn': OVERRIDE, 'euler_og_s_tmin': OVERRIDE, 'euler_og_s_noise': OVERRIDE},
    'sample_euler_ancestral': {'euler_ancestral_og_eta': OVERRIDE, 'euler_ancestral_og_s_noise': OVERRIDE},
    'sample_euler_a2': {'euler_a2_eta': DEFAULT, 'euler_a2_s_noise': DEFAULT, 'euler_a2_extrapolation': DEFAULT},
    'sample_heun': {'heun_og_s_churn': OVERRIDE, 'heun_og_s_tmin': OVERRIDE, 'heun_og_s_noise': OVERRIDE},
    'sample_dpm_2_ancestral': {'dpm2_ancestral_s_noise': DEFAULT},
    'sample_dpmpp_2s_ancestral': {'dpm_2s_ancestral_og_eta': OVERRIDE, 'dpm_2s_ancestral_og_s_noise': OVERRIDE},
    'sample_dpmpp_sde_classic': {'dpmpp_sde_og_eta': OVERRIDE, 'dpmpp_sde_og_s_noise': OVERRIDE, 'dpmpp_sde_og_r': OVERRIDE},
    'sample_dpmpp_sde': {'dpmpp_sde_og_eta': OVERRIDE, 'dpmpp_sde_og_s_noise': OVERRIDE, 'dpmpp_sde_og_r': OVERRIDE},
    'sample_dpmpp_2m_sde': {'dpmpp_2m_sde_og_eta': OVERRIDE, 'dpmpp_2m_sde_og_s_noise': OVERRIDE, 'dpmpp_2m_sde_og_solver_type': OVERRIDE},
    'sample_dpmpp_3m_sde': {'dpmpp_3m_sde_og_eta': OVERRIDE, 'dpmpp_3m_sde_og_s_noise': OVERRIDE},
    'sample_heunpp2': {'heunpp2_s_churn': OVERRIDE, 'heunpp2_s_tmin': OVERRIDE, 'heunpp2_s_noise': OVERRIDE},
    'sample_ipndm': {'ipndm_max_order': OVERRIDE},
    'sample_ipndm_v': {'ipndm_v_max_order': OVERRIDE},
    'sample_deis': {'deis_max_order': OVERRIDE, 'deis_mode': OVERRIDE},
    'sample_euler_ancestral_cfg_pp': {'euler_ancestral_cfg_pp_eta': OVERRIDE, 'euler_ancestral_cfg_pp_s_noise': OVERRIDE},
    'sample_dpmpp_2s_ancestral_cfg_pp': {'dpmpp_2s_ancestral_cfg_pp_eta': OVERRIDE, 'dpmpp_2s_ancestral_cfg_pp_s_noise': OVERRIDE},
    'sample_dpmpp_2s_ancestral_cfg_pp_dyn': {'dpmpp_2s_ancestral_dyn_eta': DEFAULT, 'dpmpp_2s_ancestral_dyn_s_noise': DEFAULT},
    'sample_dpmpp_2s_ancestral_cfg_pp_intern': {'dpmpp_2s_ancestral_intern_eta': DEFAULT, 'dpmpp_2s_ancestral_intern_s_noise': DEFAULT},
    'sample_dpmpp_sde_cfg_pp': {'dpmpp_sde_cfg_pp_eta': OVERRIDE, 'dpmpp_sde_cfg_pp_s_noise': OVERRIDE, 'dpmpp_sde_cfg_pp_r': OVERRIDE},
    'sample_dpmpp_3m_sde_cfg_pp': {'dpmpp_3m_sde_cfg_pp_eta': DEFAULT, 'dpmpp_3m_sde_cfg_pp_s_noise': DEFAULT},
    'sample_dpmpp_2m_dy': {'dpmpp_2m_dy_s_noise': DEFAULT, 'dpmpp_2m_dy_s_dy_pow': DEFAULT, 'dpmpp_2m_dy_s_extra_steps': DEFAULT},
    'sample_dpmpp_2m_sde_dy': {'dpmpp_2m_sde_dy_eta': DEFAULT, 'dpmpp_2m_sde_dy_s_noise': DEFAULT, 'dpmpp_2m_sde_dy_solver_type': DEFAULT, 'dpmpp_2m_sde_dy_s_dy_pow': DEFAULT, 'dpmpp_2m_sde_dy_s_extra_steps': DEFAULT},
    'sample_dpmpp_3m_sde_dy': {'dpmpp_3m_sde_dy_eta': DEFAULT, 'dpmpp_3m_sde_dy_s_noise': DEFAULT, 'dpmpp_3m_sde_dy_s_dy_pow': DEFAULT, 'dpmpp_3m_sde_dy_s_extra_steps': DEFAULT},
    'sample_dpmpp_3m_dy': {'dpmpp_3m_dy_s_noise': DEFAULT, 'dpmpp_3m_dy_s_dy_pow': DEFAULT, 'dpmpp_3m_dy_s_extra_steps': DEFAULT},
    'sample_euler_dy_cfg_pp': {'euler_dy_cfg_pp_s_churn': DEFAULT, 'euler_dy_cfg_pp_s_tmin': DEFAULT, 'euler_dy_cfg_pp_s_noise': DEFAULT, 'euler_dy_cfg_pp_s_dy_pow': DEFAULT, 'euler_dy_cfg_pp_s_extra_steps': DEFAULT},
    'sample_euler_smea_dy_cfg_pp': {'euler_smea_dy_cfg_pp_s_churn': DEFAULT, 'euler_smea_dy_cfg_pp_s_tmin': DEFAULT, 'euler_smea_dy_cfg_pp_s_noise': DEFAULT, 'euler_smea_dy_cfg_pp_s_dy_pow': DEFAULT, 'euler_smea_dy_cfg_pp_s_extra_steps': DEFAULT},
    'sample_euler_ancestral_dy_cfg_pp': {'euler_ancestral_dy_cfg_pp_eta': DEFAULT, 'euler_ancestral_dy_cfg_pp_s_noise': DEFAULT, 'euler_ancestral_dy_cfg_pp_s_dy_pow': DEFAULT, 'euler_ancestral_dy_cfg_pp_s_extra_steps': DEFAULT},
    'sample_dpmpp_2m_dy_cfg_pp': {'dpmpp_2m_dy_cfg_pp_s_noise': DEFAULT, 'dpmpp_2m_dy_cfg_pp_s_dy_pow': DEFAULT, 'dpmpp_2m_dy_cfg_pp_s_extra_steps': DEFAULT},
    'sample_Kohaku_LoNyu_Yog': {'kohaku_lonyu_yog_s_churn': DEFAULT, 'kohaku_lonyu_yog_s_tmin': DEFAULT, 'kohaku_lonyu_yog_s_noise': DEFAULT, 'kohaku_lonyu_yog_eta': DEFAULT},
    'sample_kohaku_lonyu_yog_cfg_pp': {'kohaku_lonyu_yog_s_cfgpp_churn': DEFAULT, 'kohaku_lonyu_yog_s_cfgpp_tmin': DEFAULT, 'kohaku_lonyu_yog_s_cfgpp_noise': DEFAULT, 'kohaku_lonyu_yog_cfgpp_eta': DEFAULT},
    'sample_custom': {'custom_sampler_name': OVERRIDE, 'custom_sampler_eta': OVERRIDE, 'custom_sampler_s_noise': OVERRIDE, 'custom_sampler_solver_type': OVERRIDE, 'custom_sampler_r': OVERRIDE, 'custom_cfg_conds': OVERRIDE, 'custom_cfg_cond2_negative': OVERRIDE},
}

SCHEDULERS = {
    'normal_scheduler': {'reforge_normal_sgm': OVERRIDE},
    'beta_scheduler': {'reforge_beta_dist_alpha': OVERRIDE, 'reforge_beta_dist_beta': OVERRIDE},
    'get_sigmas_karras': {'reforge_karras_rho': OVERRIDE},
    'get_sigmas_exponential': {'reforge_exponential_shrink_factor': OVERRIDE},
    'get_sigmas_polyexponential': {'reforge_polyexponential_rho': OVERRIDE},
    'get_sigmas_ays_custom': {'reforge_ays_custom_sigmas': OVERRIDE},
    'cosine_scheduler': {'reforge_cosine_sf_factor': OVERRIDE},
    'cosexpblend_scheduler': {'reforge_cosexpblend_exp_decay': OVERRIDE},
    'phi_scheduler': {'reforge_phi_power': OVERRIDE},
    'get_sigmas_laplace': {'reforge_laplace_mu': OVERRIDE, 'reforge_laplace_beta': OVERRIDE},
    'get_sigmas_karras_dynamic': {'reforge_karras_dynamic_rho': OVERRIDE},
    'get_sigmas_sinusoidal_sf': {'reforge_sinusoidal_sf_factor': OVERRIDE},
    'get_sigmas_invcosinusoidal_sf': {'reforge_invcosinusoidal_sf_factor': OVERRIDE},
    'get_sigmas_react_cosinusoidal_dynsf': {'reforge_react_cosinusoidal_dynsf_factor': OVERRIDE},
}

CUSTOM_SAMPLERS = {
    'euler_comfy': 'sample_euler',
    'euler_ancestral_comfy': 'sample_euler_ancestral',
    'euler_a2': 'sample_euler_a2',
    'heun_comfy': 'sample_heun',
    'dpmpp_2s_ancestral_comfy': 'sample_dpmpp_2s_ancestral',
    'dpmpp_sde_comfy': 'sample_dpmpp_sde',
    'dpmpp_2m_comfy': 'sample_dpmpp_2m',
    'dpmpp_2m_sde_comfy': 'sample_dpmpp_2m_sde',
    'dpmpp_3m_sde_comfy': 'sample_dpmpp_3m_sde',
    'euler_ancestral_turbo': 'sample_euler_ancestral',
    'dpmpp_2m_turbo': 'sample_dpmpp_2m',
    'dpmpp_2m_sde_turbo': 'sample_dpmpp_2m_sde',
    'ddpm': 'sample_ddpm',
    'heunpp2': 'sample_heunpp2',
    'ipndm': 'sample_ipndm',
    'ipndm_v': 'sample_ipndm_v',
    'deis': 'sample_deis',
    'euler_cfg_pp': 'sample_euler_cfg_pp',
    'euler_ancestral_cfg_pp': 'sample_euler_ancestral_cfg_pp',
    'sample_euler_ancestral_RF': 'sample_euler_ancestral_RF',
    'dpmpp_2s_ancestral_cfg_pp': 'sample_dpmpp_2s_ancestral_cfg_pp',
    'sample_dpmpp_2s_ancestral_RF': 'sample_dpmpp_2s_ancestral_RF',
    'dpmpp_2s_ancestral_cfg_pp_dyn': 'sample_dpmpp_2s_ancestral_cfg_pp_dyn',
    'dpmpp_2s_ancestral_cfg_pp_intern': 'sample_dpmpp_2s_ancestral_cfg_pp_intern',
    'dpmpp_sde_cfg_pp': 'sample_dpmpp_sde_cfg_pp',
    'dpmpp_2m_cfg_pp': 'sample_dpmpp_2m_cfg_pp',
    'dpmpp_3m_sde_cfg_pp': 'sample_dpmpp_3m_sde_cfg_pp',
    'dpmpp_2m_dy': 'sample_dpmpp_2m_dy',
    'dpmpp_3m_dy': 'sample_dpmpp_3m_dy',
    'dpmpp_3m_sde_dy': 'sample_dpmpp_3m_sde_dy',
    'euler_dy_cfg_pp': 'sample_euler_dy_cfg_pp',
    'euler_smea_dy_cfg_pp': 'sample_euler_smea_dy_cfg_pp',
    'euler_ancestral_dy_cfg_pp': 'sample_euler_ancestral_dy_cfg_pp',
    'dpmpp_2m_dy_cfg_pp': 'sample_dpmpp_2m_dy_cfg_pp',
    'clyb_4m_sde_momentumized': 'sample_clyb_4m_sde_momentumized',
    'res_solver': 'sample_res_solver',
    'kohaku_lonyu_yog_cfg_pp': 'sample_kohaku_lonyu_yog_cfg_pp',
}


def bind(options):
    return {name: getattr(shared.opts, name) for name in options}


def sampler_kwargs(func):
    if getattr(func, '__module__', None) != 'modules_forge.samplers_extra':
        return {}
    kwargs = bind(SAMPLERS.get(func.__name__, {}))
    if func.__name__ == 'sample_custom':
        kwargs.update(bind(SAMPLERS.get(CUSTOM_SAMPLERS.get(kwargs['custom_sampler_name']), {})))
    return kwargs


def scheduler_kwargs(scheduler_name):
    handler = schedulers_extra.SCHEDULER_HANDLERS.get(scheduler_name)
    if handler is None:
        return {}
    return bind(SCHEDULERS.get(getattr(handler.handler, '__name__', None), {}))
