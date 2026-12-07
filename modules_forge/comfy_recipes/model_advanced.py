# Recipes from ComfyUI comfy_extras/nodes_model_advanced.py at 026ed501. LCM and ModelSamplingDiscreteDistilled are
# copied as they are. Each recipe is the node method named above it without the node layer: it takes the unet and
# returns the patched clone. tools/comfy_contract.json keeps the hash of every upstream body.
import comfy.model_sampling
import comfy.latent_formats
import torch


class LCM(comfy.model_sampling.EPS):
    def calculate_denoised(self, sigma, model_output, model_input):
        timestep = self.timestep(sigma).view(sigma.shape[:1] + (1,) * (model_output.ndim - 1))
        sigma = sigma.view(sigma.shape[:1] + (1,) * (model_output.ndim - 1))
        x0 = model_input - model_output * sigma

        sigma_data = 0.5
        scaled_timestep = timestep * 10.0 #timestep_scaling

        c_skip = sigma_data**2 / (scaled_timestep**2 + sigma_data**2)
        c_out = scaled_timestep / (scaled_timestep**2 + sigma_data**2) ** 0.5

        return c_out * x0 + c_skip * model_input


class ModelSamplingDiscreteDistilled(comfy.model_sampling.ModelSamplingDiscrete):
    original_timesteps = 50

    def __init__(self, model_config=None, zsnr=None):
        super().__init__(model_config, zsnr=zsnr)

        self.skip_steps = self.num_timesteps // self.original_timesteps

        sigmas_valid = torch.zeros((self.original_timesteps), dtype=torch.float32)
        for x in range(self.original_timesteps):
            sigmas_valid[self.original_timesteps - 1 - x] = self.sigmas[self.num_timesteps - 1 - x * self.skip_steps]

        self.set_sigmas(sigmas_valid)

    def timestep(self, sigma):
        log_sigma = sigma.log()
        dists = log_sigma.to(self.log_sigmas.device) - self.log_sigmas[:, None]
        return (dists.abs().argmin(dim=0).view(sigma.shape) * self.skip_steps + (self.skip_steps - 1)).to(sigma.device)

    def sigma(self, timestep):
        t = torch.clamp(((timestep.float().to(self.log_sigmas.device) - (self.skip_steps - 1)) / self.skip_steps).float(), min=0, max=(len(self.sigmas) - 1))
        low_idx = t.floor().long()
        high_idx = t.ceil().long()
        w = t.frac()
        log_sigma = (1 - w) * self.log_sigmas[low_idx] + w * self.log_sigmas[high_idx]
        return log_sigma.exp().to(timestep.device)


# ModelSamplingDiscrete.patch
def model_sampling_discrete(unet, sampling, zsnr):
    m = unet.clone()

    sampling_base = comfy.model_sampling.ModelSamplingDiscrete
    if sampling == "eps":
        sampling_type = comfy.model_sampling.EPS
    elif sampling == "v_prediction":
        sampling_type = comfy.model_sampling.V_PREDICTION
    elif sampling == "lcm":
        sampling_type = LCM
        sampling_base = ModelSamplingDiscreteDistilled
    elif sampling == "x0":
        sampling_type = comfy.model_sampling.X0
    elif sampling == "img_to_img":
        sampling_type = comfy.model_sampling.IMG_TO_IMG
    elif sampling == "img_to_img_flow":
        sampling_type = comfy.model_sampling.IMG_TO_IMG_FLOW

    class ModelSamplingAdvanced(sampling_base, sampling_type):
        pass

    model_sampling = ModelSamplingAdvanced(unet.model.model_config, zsnr=zsnr)

    m.add_object_patch("model_sampling", model_sampling)
    return m


# ModelSamplingStableCascade.patch
def model_sampling_stable_cascade(unet, shift):
    m = unet.clone()

    sampling_base = comfy.model_sampling.StableCascadeSampling
    sampling_type = comfy.model_sampling.EPS

    class ModelSamplingAdvanced(sampling_base, sampling_type):
        pass

    model_sampling = ModelSamplingAdvanced(unet.model.model_config)
    model_sampling.set_parameters(shift)
    m.add_object_patch("model_sampling", model_sampling)
    return m


# ModelSamplingSD3.patch
def model_sampling_sd3(unet, shift, multiplier=1000, sampling="flow"):
    m = unet.clone()

    sampling_base = comfy.model_sampling.ModelSamplingDiscreteFlow
    sampling_type = comfy.model_sampling.CONST
    if sampling == "img_to_img_velocity":
        sampling_type = comfy.model_sampling.IMG_TO_IMG_VELOCITY

    class ModelSamplingAdvanced(sampling_base, sampling_type):
        pass

    original = m.get_model_object("model_sampling")
    model_sampling = ModelSamplingAdvanced(unet.model.model_config)
    model_sampling.set_parameters(shift=shift, multiplier=multiplier)
    if hasattr(original, "noise_scale"):
        model_sampling.set_noise_scale(original.noise_scale)
    m.add_object_patch("model_sampling", model_sampling)
    return m


# ModelSamplingAuraFlow.patch_aura
def model_sampling_aura_flow(unet, shift, sampling="flow"):
    return model_sampling_sd3(unet, shift, multiplier=1.0, sampling=sampling)


# ModelSamplingFlux.patch
def model_sampling_flux(unet, max_shift, base_shift, width, height):
    m = unet.clone()

    x1 = 256
    x2 = 4096
    mm = (max_shift - base_shift) / (x2 - x1)
    b = base_shift - mm * x1
    shift = (width * height / (8 * 8 * 2 * 2)) * mm + b

    sampling_base = comfy.model_sampling.ModelSamplingFlux
    sampling_type = comfy.model_sampling.CONST

    class ModelSamplingAdvanced(sampling_base, sampling_type):
        pass

    model_sampling = ModelSamplingAdvanced(unet.model.model_config)
    model_sampling.set_parameters(shift=shift)
    m.add_object_patch("model_sampling", model_sampling)
    return m


# ModelSamplingContinuousEDM.patch
def model_sampling_continuous_edm(unet, sampling, sigma_max, sigma_min):
    m = unet.clone()

    sampling_base = comfy.model_sampling.ModelSamplingContinuousEDM
    latent_format = None
    sigma_data = 1.0
    if sampling == "eps":
        sampling_type = comfy.model_sampling.EPS
    elif sampling == "edm":
        sampling_type = comfy.model_sampling.EDM
        sigma_data = 0.5
    elif sampling == "v_prediction":
        sampling_type = comfy.model_sampling.V_PREDICTION
    elif sampling == "edm_playground_v2.5":
        sampling_type = comfy.model_sampling.EDM
        sigma_data = 0.5
        latent_format = comfy.latent_formats.SDXL_Playground_2_5()
    elif sampling == "cosmos_rflow":
        sampling_type = comfy.model_sampling.COSMOS_RFLOW
        sampling_base = comfy.model_sampling.ModelSamplingCosmosRFlow

    class ModelSamplingAdvanced(sampling_base, sampling_type):
        pass

    model_sampling = ModelSamplingAdvanced(unet.model.model_config)
    model_sampling.set_parameters(sigma_min, sigma_max, sigma_data)
    m.add_object_patch("model_sampling", model_sampling)
    if latent_format is not None:
        m.add_object_patch("latent_format", latent_format)
    return m


# ModelSamplingContinuousV.patch
def model_sampling_continuous_v(unet, sampling, sigma_max, sigma_min):
    m = unet.clone()

    sigma_data = 1.0
    if sampling == "v_prediction":
        sampling_type = comfy.model_sampling.V_PREDICTION

    class ModelSamplingAdvanced(comfy.model_sampling.ModelSamplingContinuousV, sampling_type):
        pass

    model_sampling = ModelSamplingAdvanced(unet.model.model_config)
    model_sampling.set_parameters(sigma_min, sigma_max, sigma_data)
    m.add_object_patch("model_sampling", model_sampling)
    return m


# RescaleCFG.patch
def rescale_cfg(unet, multiplier):
    model_sampling = unet.get_model_object("model_sampling")
    is_flow = isinstance(model_sampling, comfy.model_sampling.CONST)

    def rescale_cfg(args):
        x_orig = args["input"]
        cond_scale = args["cond_scale"]

        if is_flow:
            # Flow-matching models: cond_denoised/uncond_denoised are x_0 estimates,
            # so the eps↔v conversion below would be wrong. Rescale directly in x_0 space.
            x_0_cond = args["cond_denoised"]
            x_0_uncond = args["uncond_denoised"]
            x_0_cfg = x_0_uncond + cond_scale * (x_0_cond - x_0_uncond)
            dims = tuple(range(1, x_0_cond.ndim))
            ro_pos = x_0_cond.std(dim=dims, keepdim=True)
            ro_cfg = x_0_cfg.std(dim=dims, keepdim=True).clamp(min=1e-8)
            x_0_rescaled = x_0_cfg * (ro_pos / ro_cfg)
            x_0_final = multiplier * x_0_rescaled + (1.0 - multiplier) * x_0_cfg
            return x_orig - x_0_final

        cond = args["cond"]
        uncond = args["uncond"]
        sigma = args["sigma"]
        sigma = sigma.view(sigma.shape[:1] + (1,) * (cond.ndim - 1))

        #rescale cfg has to be done on v-pred model output
        x = x_orig / (sigma * sigma + 1.0)
        cond = ((x - (x_orig - cond)) * (sigma ** 2 + 1.0) ** 0.5) / (sigma)
        uncond = ((x - (x_orig - uncond)) * (sigma ** 2 + 1.0) ** 0.5) / (sigma)

        #rescalecfg
        x_cfg = uncond + cond_scale * (cond - uncond)
        ro_pos = torch.std(cond, dim=(1,2,3), keepdim=True)
        ro_cfg = torch.std(x_cfg, dim=(1,2,3), keepdim=True)

        x_rescaled = x_cfg * (ro_pos / ro_cfg)
        x_final = multiplier * x_rescaled + (1.0 - multiplier) * x_cfg

        return x_orig - (x - x_final * sigma / (sigma * sigma + 1.0) ** 0.5)

    m = unet.clone()
    m.set_model_sampler_cfg_function(rescale_cfg)
    return m


# ModelNoiseScale.patch
def model_noise_scale(unet, noise_scale):
    m = unet.clone()
    original = m.get_model_object("model_sampling")
    ms = type(original)(m.model.model_config)
    ms.set_parameters(shift=original.shift, multiplier=original.multiplier)
    ms.set_noise_scale(noise_scale)
    m.add_object_patch("model_sampling", ms)
    return m
