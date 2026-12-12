# 1st edit by https://github.com/comfyanonymous/ComfyUI
# 2nd edit by Forge Official

from __future__ import annotations
from modules_forge import samplers_extra as k_diffusion_sampling
from typing import Callable, NamedTuple
import torch
from functools import partial
import math
import logging
import numpy as np
import scipy.stats
import numpy


def simple_scheduler(model_sampling, steps):
    s = model_sampling
    sigs = []
    ss = len(s.sigmas) / steps
    for x in range(steps):
        sigs += [float(s.sigmas[-(1 + int(x * ss))])]
    sigs += [0.0]
    return torch.FloatTensor(sigs)


def ddim_scheduler(model_sampling, steps):
    s = model_sampling
    sigs = []
    x = 1
    if math.isclose(float(s.sigmas[x]), 0, abs_tol=0.00001):
        steps += 1
        sigs = []
    else:
        sigs = [0.0]

    ss = max(len(s.sigmas) // steps, 1)
    while x < len(s.sigmas):
        sigs += [float(s.sigmas[x])]
        x += ss
    sigs = sigs[::-1]
    return torch.FloatTensor(sigs)


def normal_scheduler(model_sampling, steps, sgm=False, floor=False, reforge_normal_sgm=None):
    if reforge_normal_sgm is not None:
        sgm = bool(reforge_normal_sgm)
    s = model_sampling
    start = s.timestep(s.sigma_max)
    end = s.timestep(s.sigma_min)

    append_zero = True
    if sgm:
        timesteps = torch.linspace(start, end, steps + 1)[:-1]
    else:
        if math.isclose(float(s.sigma(end)), 0, abs_tol=0.00001):
            steps += 1
            append_zero = False
        timesteps = torch.linspace(start, end, steps)

    sigs = []
    for x in range(len(timesteps)):
        ts = timesteps[x]
        sigs.append(float(s.sigma(ts)))

    if append_zero:
        sigs += [0.0]

    return torch.FloatTensor(sigs)


def get_sigmas_kl_optimal(model_sampling, steps, device='cpu'):
    sigma_min = float(model_sampling.sigma_min)
    sigma_max = float(model_sampling.sigma_max)
    if steps <= 1:
        return torch.tensor([sigma_max, 0.0], dtype=torch.float, device=device)
    adj_idxs = torch.arange(steps, dtype=torch.float, device=device).div_(steps - 1)
    sigmas = adj_idxs.new_zeros(steps + 1)
    sigmas[:-1] = (adj_idxs * math.atan(sigma_min) + (1.0 - adj_idxs) * math.atan(sigma_max)).tan_()
    return sigmas


def beta_scheduler(model_sampling, steps, alpha=0.6, beta=0.6, reforge_beta_dist_alpha=None, reforge_beta_dist_beta=None):
    if reforge_beta_dist_alpha is not None:
        alpha = reforge_beta_dist_alpha
    if reforge_beta_dist_beta is not None:
        beta = reforge_beta_dist_beta
    total_timesteps = (len(model_sampling.sigmas) - 1)
    ts = 1 - numpy.linspace(0, 1, steps, endpoint=False)
    ts = numpy.rint(scipy.stats.beta.ppf(ts, alpha, beta) * total_timesteps)

    sigs = []
    last_t = -1
    for t in ts:
        if t != last_t:
            sigs += [float(model_sampling.sigmas[int(t)])]
        last_t = t
    sigs += [0.0]
    return torch.FloatTensor(sigs)


def linear_quadratic_schedule(model_sampling, steps, threshold_noise=0.025, linear_steps=None):
    if steps == 1:
        sigma_schedule = [1.0, 0.0]
    else:
        if linear_steps is None:
            linear_steps = steps // 2
        linear_sigma_schedule = [i * threshold_noise / linear_steps for i in range(linear_steps)]
        threshold_noise_step_diff = linear_steps - threshold_noise * steps
        quadratic_steps = steps - linear_steps
        quadratic_coef = threshold_noise_step_diff / (linear_steps * quadratic_steps ** 2)
        linear_coef = threshold_noise / linear_steps - 2 * threshold_noise_step_diff / (quadratic_steps ** 2)
        const = quadratic_coef * (linear_steps ** 2)
        quadratic_sigma_schedule = [
            quadratic_coef * (i ** 2) + linear_coef * i + const
            for i in range(linear_steps, steps)
        ]
        sigma_schedule = linear_sigma_schedule + quadratic_sigma_schedule + [1.0]
        sigma_schedule = [1.0 - x for x in sigma_schedule]
    return torch.FloatTensor(sigma_schedule) * model_sampling.sigma_max.cpu()


def get_sigmas_karras(model_sampling, steps, device='cpu', reforge_karras_rho=None):
    rho = 7.0 if reforge_karras_rho is None else reforge_karras_rho
    sigma_min = float(model_sampling.sigma_min)
    sigma_max = float(model_sampling.sigma_max)
    logging.info(f"[Karras Debug] get_sigmas_karras called:")
    logging.info(f"[Karras Debug]   model_sampling type: {type(model_sampling).__name__}")
    logging.info(f"[Karras Debug]   sigma_min: {sigma_min}, sigma_max: {sigma_max}")
    logging.info(f"[Karras Debug]   shift: {getattr(model_sampling, 'shift', 'N/A')}")
    result = k_diffusion_sampling.get_sigmas_karras(steps, sigma_min, sigma_max, rho, device)
    logging.info(f"[Karras Debug]   result sigmas: {result[:5].tolist()}...{result[-5:].tolist()}")
    return result


def get_sigmas_exponential(model_sampling, steps, device='cpu', reforge_exponential_shrink_factor=None):
    shrink_factor = 0.0 if reforge_exponential_shrink_factor is None else reforge_exponential_shrink_factor
    sigma_min = float(model_sampling.sigma_min)
    sigma_max = float(model_sampling.sigma_max)
    sigmas = torch.linspace(math.log(sigma_max), math.log(sigma_min), steps, device=device).exp()
    sigmas = sigmas * torch.exp(shrink_factor * torch.linspace(0, 1, steps, device=device))
    return torch.cat([sigmas, sigmas.new_zeros([1])])


def get_sigmas_polyexponential(model_sampling, steps, device='cpu', reforge_polyexponential_rho=None):
    rho = 1.0 if reforge_polyexponential_rho is None else reforge_polyexponential_rho
    sigma_min = float(model_sampling.sigma_min)
    sigma_max = float(model_sampling.sigma_max)
    return k_diffusion_sampling.get_sigmas_polyexponential(steps, sigma_min, sigma_max, rho, device)


def get_sigmas_ays_custom(model_sampling, steps, device='cpu', reforge_ays_custom_sigmas=None):
    try:
        sigmas_str = reforge_ays_custom_sigmas
        sigmas_values = sigmas_str.strip('[]').split(',')
        sigmas = np.array([float(x.strip()) for x in sigmas_values])
        
        if steps != len(sigmas):
            sigmas = np.interp(np.linspace(0, 1, steps), np.linspace(0, 1, len(sigmas)), sigmas)
        sigmas = np.append(sigmas, [0.0])
        return torch.FloatTensor(sigmas).to(device)
    except Exception as e:
        print(f"Error parsing custom sigmas: {e}")
        print("Falling back to default normal scheduler sigmas")
        return normal_scheduler(model_sampling, steps)


def cosine_scheduler(model_sampling, steps, device='cpu', reforge_cosine_sf_factor=None):
    sf = 1.0 if reforge_cosine_sf_factor is None else reforge_cosine_sf_factor
    sigma_min = float(model_sampling.sigma_min)
    sigma_max = float(model_sampling.sigma_max)
    sigmas = torch.zeros(steps, device=device)
    if steps == 1:
        sigmas[0] = sigma_max ** 0.5
    else:
        for x in range(steps):
            p = x / (steps-1)
            C = sigma_min + 0.5*(sigma_max-sigma_min)*(1 - math.cos(math.pi*(1 - p**0.5)))
            sigmas[x] = C * sf
    return torch.cat([sigmas, sigmas.new_zeros([1])])


def cosexpblend_scheduler(model_sampling, steps, device='cpu', reforge_cosexpblend_exp_decay=None):
    decay = 0.9 if reforge_cosexpblend_exp_decay is None else reforge_cosexpblend_exp_decay
    sigma_min = float(model_sampling.sigma_min)
    sigma_max = float(model_sampling.sigma_max)
    sigmas = []
    if steps == 1:
        sigmas.append(sigma_max ** 0.5)
    else:
        K = decay ** (1/(steps-1))
        E = sigma_max
        for x in range(steps):
            p = x / (steps-1)
            C = sigma_min + 0.5*(sigma_max-sigma_min)*(1 - math.cos(math.pi*(1 - p**0.5)))
            sigmas.append(C + p * (E - C))
            E *= K
    sigmas += [0.0]
    return torch.FloatTensor(sigmas).to(device)


def phi_scheduler(model_sampling, steps, device='cpu', reforge_phi_power=None):
    power = 2.0 if reforge_phi_power is None else reforge_phi_power
    sigma_min = float(model_sampling.sigma_min)
    sigma_max = float(model_sampling.sigma_max)
    sigmas = torch.zeros(steps, device=device)
    if steps == 1:
        sigmas[0] = sigma_max ** 0.5
    else:
        phi = (1 + 5**0.5) / 2
        for x in range(steps):
            sigmas[x] = sigma_min + (sigma_max-sigma_min)*((1-x/(steps-1))**(phi**power))
    return torch.cat([sigmas, sigmas.new_zeros([1])])


def get_sigmas_laplace(model_sampling, steps, device='cpu', reforge_laplace_mu=None, reforge_laplace_beta=None):
    mu = 0.0 if reforge_laplace_mu is None else reforge_laplace_mu
    beta = 0.5 if reforge_laplace_beta is None else reforge_laplace_beta
    sigma_min = float(model_sampling.sigma_min)
    sigma_max = float(model_sampling.sigma_max)
    epsilon = 1e-5 # avoid log(0)
    x = torch.linspace(0, 1, steps, device=device)
    clamp = lambda x: torch.clamp(x, min=sigma_min, max=sigma_max)
    lmb = mu - beta * torch.sign(0.5-x) * torch.log(1 - 2 * torch.abs(0.5-x) + epsilon)
    sigmas = clamp(torch.exp(lmb))
    return torch.cat([sigmas, sigmas.new_zeros([1])])


def get_sigmas_karras_dynamic(model_sampling, steps, device='cpu', reforge_karras_dynamic_rho=None):
    rho = 7.0 if reforge_karras_dynamic_rho is None else reforge_karras_dynamic_rho
    sigma_min = float(model_sampling.sigma_min)
    sigma_max = float(model_sampling.sigma_max)
    ramp = torch.linspace(0, 1, steps, device=device)
    min_inv_rho = sigma_min ** (1 / rho)
    max_inv_rho = sigma_max ** (1 / rho)
    sigmas = torch.zeros_like(ramp)
    for i in range(steps):
        sigmas[i] = (max_inv_rho + ramp[i] * (min_inv_rho - max_inv_rho)) ** (math.cos(i*math.tau/steps)*2+rho) 
    return torch.cat([sigmas, sigmas.new_zeros([1])])


def get_sigmas_sinusoidal_sf(model_sampling, steps, device='cpu', reforge_sinusoidal_sf_factor=None):
    sf = 3.5 if reforge_sinusoidal_sf_factor is None else reforge_sinusoidal_sf_factor
    sigma_min = float(model_sampling.sigma_min)
    sigma_max = float(model_sampling.sigma_max)
    x = torch.linspace(0, 1, steps, device=device)
    sigmas = (sigma_min + (sigma_max - sigma_min) * (1 - torch.sin(torch.pi / 2 * x)))/sigma_max
    sigmas = sigmas**sf
    sigmas = sigmas * sigma_max
    return torch.cat([sigmas, sigmas.new_zeros([1])])


def get_sigmas_invcosinusoidal_sf(model_sampling, steps, device='cpu', reforge_invcosinusoidal_sf_factor=None):
    sf = 3.5 if reforge_invcosinusoidal_sf_factor is None else reforge_invcosinusoidal_sf_factor
    sigma_min = float(model_sampling.sigma_min)
    sigma_max = float(model_sampling.sigma_max)
    x = torch.linspace(0, 1, steps, device=device)
    sigmas = (sigma_min + (sigma_max - sigma_min) * (0.5*(torch.cos(x * math.pi) + 1)))/sigma_max
    sigmas = sigmas**sf
    sigmas = sigmas * sigma_max
    return torch.cat([sigmas, sigmas.new_zeros([1])])


def get_sigmas_react_cosinusoidal_dynsf(model_sampling, steps, device='cpu', reforge_react_cosinusoidal_dynsf_factor=None):
    sf = 2.15 if reforge_react_cosinusoidal_dynsf_factor is None else reforge_react_cosinusoidal_dynsf_factor
    sigma_min = float(model_sampling.sigma_min)
    sigma_max = float(model_sampling.sigma_max)
    x = torch.linspace(0, 1, steps, device=device)
    sigmas = (sigma_min+(sigma_max-sigma_min)*(torch.cos(x*(torch.pi/2))))/sigma_max
    sigmas = sigmas**(sf*(steps*x/steps))
    sigmas = sigmas * sigma_max
    return torch.cat([sigmas, sigmas.new_zeros([1])])


class SchedulerHandler(NamedTuple):
    handler: Callable[..., torch.Tensor]
    use_ms: bool = True  # If True: handler(model_sampling, steps), else: handler(n, sigma_min, sigma_max)
    needs_sdxl: bool = False  # If True: handler needs is_sdxl parameter


SCHEDULER_HANDLERS = {
    "normal": SchedulerHandler(normal_scheduler),
    "karras": SchedulerHandler(get_sigmas_karras),
    "exponential": SchedulerHandler(get_sigmas_exponential),
    "polyexponential": SchedulerHandler(get_sigmas_polyexponential),
    "sgm_uniform": SchedulerHandler(partial(normal_scheduler, sgm=True)),
    "simple": SchedulerHandler(simple_scheduler),
    "ddim_uniform": SchedulerHandler(ddim_scheduler),
    "kl_optimal": SchedulerHandler(get_sigmas_kl_optimal),
    "beta": SchedulerHandler(beta_scheduler),
    "cosine": SchedulerHandler(cosine_scheduler),
    "cosexpblend": SchedulerHandler(cosexpblend_scheduler),
    "phi": SchedulerHandler(phi_scheduler),
    "laplace": SchedulerHandler(get_sigmas_laplace),
    "karras_dynamic": SchedulerHandler(get_sigmas_karras_dynamic),
    "sinusoidal_sf": SchedulerHandler(get_sigmas_sinusoidal_sf),
    "invcosinusoidal_sf": SchedulerHandler(get_sigmas_invcosinusoidal_sf),
    "react_cosinusoidal_dynsf": SchedulerHandler(get_sigmas_react_cosinusoidal_dynsf),
    "ays_custom": SchedulerHandler(get_sigmas_ays_custom),
    "linear_quadratic": SchedulerHandler(linear_quadratic_schedule),
    # AYS schedulers that need SDXL parameter
    "ays": SchedulerHandler(k_diffusion_sampling.get_sigmas_ays, use_ms=False, needs_sdxl=True),
    "ays_gits": SchedulerHandler(k_diffusion_sampling.get_sigmas_ays_gits, use_ms=False, needs_sdxl=True),
    "ays_11steps": SchedulerHandler(k_diffusion_sampling.get_sigmas_ays_11steps, use_ms=False, needs_sdxl=True),
    "ays_32steps": SchedulerHandler(k_diffusion_sampling.get_sigmas_ays_32steps, use_ms=False, needs_sdxl=True),
}


def calculate_sigmas(model_sampling: object, scheduler_name: str, steps: int, is_sdxl: bool = False, **kwargs) -> torch.Tensor:
    # Debug: Check what model_sampling object we're getting
    logging.info(f"[Scheduler Debug] calculate_sigmas called with:")
    logging.info(f"[Scheduler Debug]   model_sampling type: {type(model_sampling).__name__}")
    logging.info(f"[Scheduler Debug]   sigma_min: {model_sampling.sigma_min}")
    logging.info(f"[Scheduler Debug]   sigma_max: {model_sampling.sigma_max}")
    logging.info(f"[Scheduler Debug]   shift: {getattr(model_sampling, 'shift', 'N/A')}")
    logging.info(f"[Scheduler Debug]   scheduler: {scheduler_name}, steps: {steps}")
    handler = SCHEDULER_HANDLERS.get(scheduler_name)
    if handler is None:
        err = f"error invalid scheduler {scheduler_name}"
        logging.error(err)
        raise ValueError(err)

    sigma_min = float(model_sampling.sigma_min)
    sigma_max = float(model_sampling.sigma_max)

    if handler.use_ms:
        return handler.handler(model_sampling, steps, **kwargs)
    elif handler.needs_sdxl:
        return handler.handler(n=steps, sigma_min=sigma_min, sigma_max=sigma_max, is_sdxl=is_sdxl)
    else:
        return handler.handler(n=steps, sigma_min=sigma_min, sigma_max=sigma_max)
