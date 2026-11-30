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
