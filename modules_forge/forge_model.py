import contextlib

import torch

from modules import sd_models_types, sd_models_xl
from modules_forge import forge_schedule


class ForgeModel(sd_models_types.WebuiSdModel):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.dtype = torch.get_default_dtype()
        self.device = torch.device('cpu')

    def to(self, *args, **kwargs):
        device, dtype = torch._C._nn._parse_to(*args, **kwargs)[:2]
        if device is not None:
            self.device = device
        if dtype is not None:
            self.dtype = dtype
        return super().to(*args, **kwargs)

    @property
    def model_sampling(self):
        return self.forge_objects.unet.get_model_object("model_sampling")

    def get_learned_conditioning(self, c):
        if self.is_sdxl:
            return sd_models_xl.get_learned_conditioning(self, c)
        return self.cond_stage_model(c)

    def apply_model(self, x, t, cond, **kwargs):
        unet = self.forge_objects.unet.model
        dtype = unet.manual_cast_dtype or unet.get_dtype()
        if self.is_sdxl:
            if self.model.diffusion_model.in_channels == 9:
                x = torch.cat([x] + cond['c_concat'], dim=1)
            x = torch.cat((x, cond.get("concat", torch.Tensor([]).type_as(x))), dim=1)
            context, y = cond.get("crossattn", None), cond.get("vector", None)
            context = context.to(dtype) if context is not None else None
            y = y.to(dtype) if y is not None else None
            return self.model.diffusion_model(x.to(dtype), timesteps=t, context=context, y=y, **kwargs).float()
        if not isinstance(cond, dict):
            cond = {'c_crossattn': cond if isinstance(cond, list) else [cond]}
        if self.model.conditioning_key == 'hybrid':
            x = torch.cat([x] + cond['c_concat'], dim=1)
        return self.model.diffusion_model(x.to(dtype), t, context=torch.cat(cond['c_crossattn'], 1).to(dtype)).float()


class NativeModel(ForgeModel):
    def __init__(self, family, forge_objects):
        super().__init__()
        self.family = family
        self.forge_objects = forge_objects
        self.forge_objects_original = forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = forge_objects.shallow_copy()
        self.model.diffusion_model = forge_objects.unet.model.diffusion_model
        self.first_stage_model = getattr(forge_objects.vae, 'first_stage_model', None)
        self.cond_stage_model = forge_objects.clip
        self.cond_stage_key = 'crossattn'
        self.latent_channels = family.latent_channels
        self.is_sd1 = self.is_sd2 = self.is_sdxl = self.is_sd3 = self.is_sdxl_inpaint = self.is_ssd = False
        self.ztsnr = False
        self.tiling_enabled = False
        self.current_lora_hash = str([])

    def get_learned_conditioning(self, c):
        raise RuntimeError(f'{self.family.label or self.family.name} is a native family: its prompts go through the native sampling path, the A1111 conditioning path does not apply to it')

    def ema_scope(self, *args, **kwargs):
        return contextlib.nullcontext()

    def get_first_stage_encoding(self, x):
        return x

    @torch.inference_mode()
    def decode_first_stage(self, x):
        from modules import sd_vae
        from modules_forge import vae_nan
        vae = self.forge_objects.vae
        sd_vae.apply_vae_reflective_padding(vae)
        latent = self.forge_objects.unet.model.latent_format.process_out(x)
        sample = vae_nan.decode_with_nan_fallback(vae, lambda: vae.decode(latent), label="vae")
        sample = sample.reshape(-1, *sample.shape[-3:])
        return (sample.movedim(-1, 1) * 2.0 - 1.0).to(x)

    @torch.inference_mode()
    def encode_first_stage(self, x):
        from modules import sd_vae
        vae = self.forge_objects.vae
        sd_vae.apply_vae_reflective_padding(vae)
        pixels = x.movedim(1, -1) * 0.5 + 0.5
        if vae.latent_dim == 3 and not vae.not_video:
            sample = torch.cat([vae.encode(pixels[i:i + 1]) for i in range(pixels.shape[0])])
        else:
            sample = vae.encode(pixels)
        return self.forge_objects.unet.model.latent_format.process_in(sample).to(x)


def make_ldm_model(parameterization, in_channels):
    model = ForgeModel()
    model.parameterization = parameterization
    model.model.conditioning_key = 'hybrid' if in_channels in (8, 9) else 'crossattn'
    model.cond_stage_key = 'edit' if in_channels == 8 else 'txt'
    schedule = (0.00085, 0.0120, 1000)
    model.num_timesteps = 1000
    model.register_buffer('betas', torch.tensor(forge_schedule.make_betas(*schedule), dtype=torch.float32))
    model.register_buffer('alphas_cumprod', torch.tensor(forge_schedule.make_alphas_cumprod(*schedule), dtype=torch.float32))
    return model
