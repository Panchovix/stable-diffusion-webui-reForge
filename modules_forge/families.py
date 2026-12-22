import dataclasses
import types

import comfy.latent_formats
import comfy.ldm.modules.diffusionmodules.openaimodel
import comfy.model_sampling
import comfy.supported_models

from modules_forge import family_hints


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
    cls: str = None
    arch: str = None
    latent: dict = None
    nested: bool = False
    kind: str = None
    model_type: str = None
    shift_kind: str = None
    shift_default: object = None
    multiplier: float = None
    dtypes: tuple = ()
    te_expected: str = None
    text_route: str = None
    text_kind: str = None
    size_multiple: int = None
    frames_rule: dict = None
    caps: dict = None
    preview: str = None
    rejected: str = None
    clip_type: str = None
    label: str = None
    max_batch: int = None
    seed_required: bool = False
    audio_decode: str = None
    negative_cond: str = None
    stages: dict = None
    dual_expert: dict = None
    decode_tiled: dict = None
    defaults: dict = None
    variants: dict = None
    recipes: tuple = ()
    roles: dict = None
    forbidden: dict = None
    required: dict = None
    compile_verified: bool = False
    compile_emulate_precision_casts: bool = False
    smoke_verified: bool = False
    verified: bool = False
    flow_match: bool = None


KINDS = {1: 'audio', 2: 'image', 3: 'video'}


def register():
    models = comfy.supported_models.models
    if SDXL_flux2 not in models:
        models.insert(models.index(comfy.supported_models.SDXL), SDXL_flux2)


def model_class(model_config):
    return model_config if isinstance(model_config, type) else type(model_config)


def sampling_mode(model_config):
    cls = model_class(model_config)
    a1111 = issubclass(cls, (comfy.supported_models.SD15, comfy.supported_models.SDXL, comfy.supported_models.SDXLRefiner)) or cls is comfy.supported_models.SD20
    return 'a1111' if a1111 else 'native'


def expected_text_encoder(model_config):
    # without weights clip_target fails or returns None for some classes; it only reads class attributes, so a class works as self
    try:
        clip = model_class(model_config).clip_target(model_config, {}).clip
        return f"{clip.__module__.rsplit('.', 1)[-1]}.{clip.__qualname__.split('.<locals>')[0]}"
    except Exception:
        return None


def capabilities(fields, model):
    return {
        'unet_blocks': None if fields['arch'] is None else fields['arch'] == 'unet',
        'clip': None if fields['text_kind'] is None else fields['text_kind'] == 'clip',
        'flow': None if model is None else isinstance(model.model_sampling, comfy.model_sampling.CONST),
        'latent_dims': fields['latent']['dimensions'] + 2,
        'nested': fields['nested'],
    }


def describe(model_config, model=None, clip=None, vae=None):
    from modules_forge import forge_clip

    cls = model_class(model_config)
    if issubclass(cls, comfy.supported_models.SDXLRefiner):
        texts, sizes = [TEXT_XL_G], ['original_size_as_tuple', 'crop_coords_top_left', 'aesthetic_score']
    elif issubclass(cls, comfy.supported_models.SDXL):
        texts, sizes = [TEXT_XL_L, TEXT_XL_G], ['original_size_as_tuple', 'crop_coords_top_left', 'target_size_as_tuple']
    elif cls is comfy.supported_models.SD20:
        texts, sizes = [TEXT_SD2], []
    elif issubclass(cls, comfy.supported_models.SD15):
        texts, sizes = [TEXT_SD1], []
    else:
        texts, sizes = [], []
    fmt = model_config.latent_format
    if isinstance(fmt, type):
        fmt = fmt()
    settings = model_config.sampling_settings
    mode = sampling_mode(cls)
    declared = type(fmt) is not comfy.latent_formats.LatentFormat
    nested = type(fmt).fix_empty_latent is not comfy.latent_formats.LatentFormat.fix_empty_latent
    shift = settings.get('shift')
    if 'audio_shift' in settings:
        shift = (shift, settings['audio_shift'])
    if clip is not None:
        text_kind = 'clip' if any(hasattr(clip.cond_stage_model, name) for name in ('clip_l', 'clip_g', 'clip_h')) else 'llm'
    else:
        text_kind = 'clip' if texts else None
    fields = dict(
        name=cls.__name__,
        texts=[(name, getattr(forge_clip, wrapper), source) for name, wrapper, source in texts],
        sizes=sizes,
        latent_channels=fmt.latent_channels,
        spacial_downscale_ratio=fmt.spacial_downscale_ratio,
        sampling_mode=mode,
        cls=cls.__name__,
        arch=None if model is None else 'unet' if isinstance(model.diffusion_model, comfy.ldm.modules.diffusionmodules.openaimodel.UNetModel) else 'dit',
        latent={'channels': fmt.latent_channels, 'dimensions': fmt.latent_dimensions, 'spatial': fmt.spacial_downscale_ratio, 'temporal': fmt.temporal_downscale_ratio},
        nested=nested,
        kind=('av' if nested else KINDS.get(fmt.latent_dimensions)) if declared else None,
        model_type=None if model is None else model.model_type.name,
        shift_default=shift,
        multiplier=settings.get('multiplier'),
        dtypes=tuple(str(dtype).removeprefix('torch.') for dtype in model_config.supported_inference_dtypes),
        te_expected=expected_text_encoder(model_config),
        text_kind=text_kind,
        size_multiple=None if fmt.latent_dimensions == 1 else fmt.spacial_downscale_ratio * (1 if mode == 'a1111' else 2),
        preview='reshape' if fmt.latent_rgb_factors_reshape is not None else 'factors' if fmt.latent_rgb_factors is not None else None,
        rejected=None if declared else 'the model class declares no latent format',
    )
    fields.update(family_hints.HINTS.get(cls.__name__, {}), clip_type=family_hints.CLIPTYPE.get(cls.__name__))
    if fields.get('frames_rule') is None and fields['kind'] in ('video', 'av') and fmt.temporal_downscale_ratio > 1:
        fields['frames_rule'] = {'step': fmt.temporal_downscale_ratio, 'offset': 1, 'fps': None}
    fields['caps'] = capabilities(fields, model)
    if model is not None:
        from modules.sd_schedulers import flow_match_compatible

        fields['flow_match'] = flow_match_compatible(model.model_sampling)
    return Family(**fields)
