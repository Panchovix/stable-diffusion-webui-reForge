import dataclasses
import types

import comfy.latent_formats
import comfy.supported_models


class SDXL_Flux2(comfy.latent_formats.Flux2):
    latent_channels = 32
    spacial_downscale_ratio = 8

    def __init__(self):
        super().__init__()
        self.latent_rgb_factors_reshape = None

    def process_in(self, latent):
        return latent * 0.6043 + 0.0760

    def process_out(self, latent):
        return (latent - 0.0760) / 0.6043


class SDXL_flux2(comfy.supported_models.SDXL):
    unet_config = dict(comfy.supported_models.SDXL.unet_config, in_channels=32, out_channels=32)
    latent_format = SDXL_Flux2
    vae_key_prefix = ["vae.", "first_stage_model."]

    def inpaint_model(self):
        return False

    def process_vae_state_dict(self, state_dict):
        return {k: v for k, v in state_dict.items() if k not in ("bn.running_mean", "bn.running_var", "bn.num_batches_tracked")}


TEXT_SD1 = ('clip_l', 'CLIP_SD_15_L', types.SimpleNamespace(layer='last', layer_idx=None))
TEXT_SD2 = ('clip_h', 'CLIP_SD_21_H', types.SimpleNamespace(layer='penultimate', layer_idx=1))
TEXT_XL_L = ('clip_l', 'CLIP_SD_XL_L', types.SimpleNamespace(layer='hidden', layer_idx=11, return_pooled=False))
TEXT_XL_G = ('clip_g', 'CLIP_SD_XL_G', types.SimpleNamespace(layer='penultimate', layer_idx=1, return_pooled=True))


@dataclasses.dataclass
class Family:
    name: str
    texts: list
    sizes: list
    latent_channels: int
    spacial_downscale_ratio: int
    sampling_mode: str


def register():
    models = comfy.supported_models.models
    if SDXL_flux2 not in models:
        models.insert(models.index(comfy.supported_models.SDXL), SDXL_flux2)


def sampling_mode(model_config):
    a1111 = isinstance(model_config, (comfy.supported_models.SD15, comfy.supported_models.SDXL, comfy.supported_models.SDXLRefiner)) or type(model_config) is comfy.supported_models.SD20
    return 'a1111' if a1111 else 'native'


def describe(model_config):
    from modules_forge import forge_clip

    if isinstance(model_config, comfy.supported_models.SDXLRefiner):
        texts, sizes = [TEXT_XL_G], ['original_size_as_tuple', 'crop_coords_top_left', 'aesthetic_score']
    elif isinstance(model_config, comfy.supported_models.SDXL):
        texts, sizes = [TEXT_XL_L, TEXT_XL_G], ['original_size_as_tuple', 'crop_coords_top_left', 'target_size_as_tuple']
    elif type(model_config) is comfy.supported_models.SD20:
        texts, sizes = [TEXT_SD2], []
    elif isinstance(model_config, comfy.supported_models.SD15):
        texts, sizes = [TEXT_SD1], []
    else:
        raise RuntimeError(f'Unsupported model type: {type(model_config).__name__}')
    return Family(
        name=type(model_config).__name__,
        texts=[(name, getattr(forge_clip, wrapper), source) for name, wrapper, source in texts],
        sizes=sizes,
        latent_channels=model_config.latent_format.latent_channels,
        spacial_downscale_ratio=model_config.latent_format.spacial_downscale_ratio,
        sampling_mode=sampling_mode(model_config),
    )
