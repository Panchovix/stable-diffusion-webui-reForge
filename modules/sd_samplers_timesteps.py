import torch
import inspect
import sys
from modules import devices, sd_samplers_common, sd_samplers_timesteps_impl
from modules.sd_samplers_cfg_denoiser import CFGDenoiser
from modules.script_callbacks import ExtraNoiseParams, extra_noise_callback

from modules.shared import opts
import modules.shared as shared
from modules_forge.forge_sampler import sampling_prepare, sampling_cleanup
from modules_forge import sampling_link, sampling_host


samplers_timesteps = [
    ('DDIM', sd_samplers_timesteps_impl.ddim, ['ddim'], {}),
    ('PLMS', sd_samplers_timesteps_impl.plms, ['plms'], {}),
    ('UniPC', sd_samplers_timesteps_impl.unipc, ['unipc'], {}),
]


samplers_data_timesteps = [
    sd_samplers_common.SamplerData(label, lambda model, funcname=funcname: CompVisSampler(funcname, model), aliases, options)
    for label, funcname, aliases, options in samplers_timesteps
]


class CompVisTimestepsDenoiser(torch.nn.Module):
    def __init__(self, model, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.inner_model = model

    def forward(self, input, timesteps, **kwargs):
        return self.inner_model.apply_model(input, timesteps, **kwargs)


class CompVisTimestepsVDenoiser(torch.nn.Module):
    def __init__(self, model, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.inner_model = model

    def predict_eps_from_z_and_v(self, x_t, t, v):
        return torch.sqrt(self.inner_model.alphas_cumprod)[t.to(torch.int), None, None, None] * v + torch.sqrt(1 - self.inner_model.alphas_cumprod)[t.to(torch.int), None, None, None] * x_t

    def forward(self, input, timesteps, **kwargs):
        model_output = self.inner_model.apply_model(input, timesteps, **kwargs)
        e_t = self.predict_eps_from_z_and_v(input, timesteps, model_output)
        return e_t


class CFGDenoiserTimesteps(CFGDenoiser):

    def __init__(self, sampler):
        super().__init__(sampler)

        self.alphas = shared.sd_model.alphas_cumprod
        self.classic_ddim_eps_estimation = True

    def get_pred_x0(self, x_in, x_out, sigma):
        ts = sigma.to(dtype=int)
        self.alphas = self.alphas.to(ts.device)

        a_t = self.alphas[ts][:, None, None, None]
        sqrt_one_minus_at = (1 - a_t).sqrt()

        pred_x0 = (x_in - sqrt_one_minus_at * x_out) / a_t.sqrt()

        return pred_x0

    @property
    def inner_model(self):
        if self.model_wrap is None:
            denoiser = CompVisTimestepsVDenoiser if shared.sd_model.parameterization == "v" else CompVisTimestepsDenoiser
            self.model_wrap = denoiser(shared.sd_model)

        return self.model_wrap


def validate_timestep_scheduler(p, *, scheduler=None):
    from modules import sd_schedulers

    if scheduler is None:
        base = getattr(p, "scheduler", None)
        hires = getattr(p, "hr_scheduler", None) if getattr(p, "is_hr_pass", False) else None
        scheduler = base if hires in (None, "", "Use same scheduler") else hires
    if sd_schedulers.schedulers_map.get(scheduler) is sd_schedulers.schedulers_map["flow_match"]:
        raise ValueError("FlowMatch requires a sampler that uses sigma schedules")


class CompVisSampler(sd_samplers_common.Sampler):
    def __init__(self, funcname, sd_model):
        super().__init__(funcname)

        self.eta_option_field = 'eta_ddim'
        self.eta_infotext_field = 'Eta DDIM'
        self.eta_default = 0.0

        self.model_wrap_cfg = CFGDenoiserTimesteps(self)
        self.model_wrap = self.model_wrap_cfg.inner_model

    def get_timesteps(self, p, steps, *, scheduler=None):
        validate_timestep_scheduler(p, scheduler=scheduler)

        discard_next_to_last_sigma = self.config is not None and self.config.options.get('discard_next_to_last_sigma', False)
        if opts.always_discard_next_to_last_sigma and not discard_next_to_last_sigma:
            discard_next_to_last_sigma = True
            p.extra_generation_params["Discard penultimate sigma"] = True

        steps += 1 if discard_next_to_last_sigma else 0

        timesteps = torch.clip(torch.asarray(list(range(0, 1000, 1000 // steps)), device=devices.device) + 1, 0, 999)

        return timesteps

    def sample_img2img(self, p, x, noise, conditioning, unconditional_conditioning, steps=None, image_conditioning=None):
        validate_timestep_scheduler(p)
        unet = self.model_wrap.inner_model.forge_objects.unet
        orig_x_device = x.device
        target_dev = getattr(unet, 'load_device', None)
        if target_dev is not None and x.device != target_dev:
            x = x.to(target_dev)
        if target_dev is not None and noise.device != target_dev:
            noise = noise.to(target_dev)
        sampling_prepare(unet, x=x)

        moved = None
        try:
            moved = sampling_link.move_alphas_cumprod(self.model_wrap.inner_model, x.device)

            steps, t_enc = sd_samplers_common.setup_img2img_steps(p, steps)

            timesteps = self.get_timesteps(p, steps).to(x.device)
            timesteps_sched = timesteps[:t_enc]

            alphas_cumprod = shared.sd_model.alphas_cumprod
            sqrt_alpha_cumprod = torch.sqrt(alphas_cumprod[timesteps[t_enc]])
            sqrt_one_minus_alpha_cumprod = torch.sqrt(1 - alphas_cumprod[timesteps[t_enc]])

            xi = x.to(noise) * sqrt_alpha_cumprod + noise * sqrt_one_minus_alpha_cumprod

            if opts.img2img_extra_noise > 0:
                p.extra_generation_params["Extra noise"] = opts.img2img_extra_noise
                extra_noise_params = ExtraNoiseParams(noise, x, xi)
                extra_noise_callback(extra_noise_params)
                noise = extra_noise_params.noise
                xi += noise * opts.img2img_extra_noise * sqrt_alpha_cumprod

            extra_params_kwargs = self.initialize(p)
            parameters = inspect.signature(self.func).parameters

            if 'timesteps' in parameters:
                extra_params_kwargs['timesteps'] = timesteps_sched
            if 'is_img2img' in parameters:
                extra_params_kwargs['is_img2img'] = True

            self.model_wrap_cfg.init_latent = x
            self.last_latent = x
            self.sampler_extra_args = {
                'cond': conditioning,
                'image_cond': image_conditioning,
                'uncond': unconditional_conditioning,
                'cond_scale': p.cfg_scale,
                's_min_uncond': self.s_min_uncond
            }

            samples = self.launch_sampling(t_enc + 1, lambda: sampling_host.sample_a1111(self, unet, xi, timesteps_sched, extra_params_kwargs, seed=p.seeds[0]))
        finally:
            try:
                sampling_cleanup(shared.sd_model.forge_objects.unet)
            finally:
                if moved is not None:
                    sampling_link.restore_alphas_cumprod(moved)

        self.add_infotext(p)

        if samples.device != orig_x_device:
            samples = samples.to(orig_x_device)
        return samples

    def sample(self, p, x, conditioning, unconditional_conditioning, steps=None, image_conditioning=None):
        validate_timestep_scheduler(p)
        unet = self.model_wrap.inner_model.forge_objects.unet
        orig_x_device = x.device
        target_dev = getattr(unet, 'load_device', None)
        if target_dev is not None and x.device != target_dev:
            x = x.to(target_dev)
        sampling_prepare(unet, x=x)

        moved = None
        try:
            moved = sampling_link.move_alphas_cumprod(self.model_wrap.inner_model, x.device)

            steps = steps or p.steps
            timesteps = self.get_timesteps(p, steps).to(x.device)

            extra_params_kwargs = self.initialize(p)
            parameters = inspect.signature(self.func).parameters

            if 'timesteps' in parameters:
                extra_params_kwargs['timesteps'] = timesteps

            self.last_latent = x
            self.sampler_extra_args = {
                'cond': conditioning,
                'image_cond': image_conditioning,
                'uncond': unconditional_conditioning,
                'cond_scale': p.cfg_scale,
                's_min_uncond': self.s_min_uncond
            }
            samples = self.launch_sampling(steps, lambda: sampling_host.sample_a1111(self, unet, x, timesteps, extra_params_kwargs, seed=p.seeds[0]))
        finally:
            try:
                sampling_cleanup(shared.sd_model.forge_objects.unet)
            finally:
                if moved is not None:
                    sampling_link.restore_alphas_cumprod(moved)

        self.add_infotext(p)

        if samples.device != orig_x_device:
            samples = samples.to(orig_x_device)
        return samples


sys.modules['modules.sd_samplers_compvis'] = sys.modules[__name__]
VanillaStableDiffusionSampler = CompVisSampler  # temp. compatibility with older extensions
