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

    def get_learned_conditioning(self, c):
        if self.is_sdxl:
            return sd_models_xl.get_learned_conditioning(self, c)
        return self.cond_stage_model(c)

    def apply_model(self, x, t, cond, **kwargs):
        if self.is_sdxl:
            if self.model.diffusion_model.in_channels == 9:
                x = torch.cat([x] + cond['c_concat'], dim=1)
            x = torch.cat((x, cond.get("concat", torch.Tensor([]).type_as(x))), dim=1)
            return self.model.diffusion_model(x, timesteps=t, context=cond.get("crossattn", None), y=cond.get("vector", None), **kwargs)
        if not isinstance(cond, dict):
            cond = {'c_crossattn': cond if isinstance(cond, list) else [cond]}
        if self.model.conditioning_key == 'hybrid':
            x = torch.cat([x] + cond['c_concat'], dim=1)
        return self.model.diffusion_model(x, t, context=torch.cat(cond['c_crossattn'], 1))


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
