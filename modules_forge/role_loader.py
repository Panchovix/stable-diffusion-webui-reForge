import os

import comfy.model_management
import comfy.sd
import comfy.utils
from modules_forge import _comfy, model_index


def native_diffusion_model(filename):
    entry = model_index.scan(filename)
    if entry.get('role') != 'diffusion_model' or not entry.get('cls'):
        return None
    family = model_index.family(entry)
    return family if family.sampling_mode == 'native' else None


def quantized(sd, metadata):
    return '_quantization_metadata' in (metadata or {}) or any(key.endswith(('.comfy_quant', 'scaled_fp8')) for key in sd)


def model_options(sd, metadata, selected_dtype, load_device):
    from modules_forge import forge_loader
    options = {'load_device': load_device, 'offload_device': comfy.model_management.unet_offload_device()}
    if selected_dtype in forge_loader.UNET_DTYPES and not quantized(sd, metadata):
        options['dtype'] = forge_loader.UNET_DTYPES[selected_dtype]
    return options


def load_diffusion_model(sd, metadata, filename, options):
    from modules_forge import forge_loader
    forge_loader.check_quant_formats(sd, metadata, filename)
    with _comfy.cuda_device_context(options['load_device']):
        patcher = comfy.sd.load_diffusion_model_state_dict(sd, model_options=options, metadata=metadata)
    if patcher is None:
        raise RuntimeError(f'Could not detect a diffusion model in {filename}')
    return patcher


def clip_type(family):
    return getattr(comfy.sd.CLIPType, family.clip_type or 'STABLE_DIFFUSION')


def module_name(cls):
    return f"{cls.__module__.rsplit('.', 1)[-1]}.{cls.__qualname__.split('.<locals>')[0]}"


def check_text_encoder(family, clip, paths):
    found = module_name(type(clip.cond_stage_model))
    if family.te_expected is not None and found != family.te_expected:
        print(f"Warning: the text encoder {', '.join(os.path.basename(p) for p in paths)} loads as {found}, but {family.label or family.name} expects {family.te_expected}")
    return found


def load_text_encoders(paths, family, options=None):
    from modules import shared
    from modules_forge import forge_loader
    options = options or {}
    state_dicts, tokenizer_data = [], {}
    for path in paths:
        sd, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
        forge_loader.check_quant_formats(sd, metadata, path)
        if options.get('custom_operations') is None:
            sd, metadata = comfy.utils.convert_old_quants(sd, model_prefix='', metadata=metadata)
        for key, value in (metadata or {}).items():
            if key.endswith('_tokenizer_json'):
                if tokenizer_data.get(key, value) != value:
                    raise ValueError(f'Conflicting embedded tokenizer: {key}')
                tokenizer_data[key] = value
        state_dicts.append(sd)
    clip = comfy.sd.load_text_encoder_state_dicts(state_dicts, embedding_directory=[shared.cmd_opts.embeddings_dir], clip_type=clip_type(family), model_options=options, tokenizer_data=tokenizer_data)
    check_text_encoder(family, clip, paths)
    return clip


def role_roots(role):
    from modules import paths, shared
    flag = getattr(shared.cmd_opts, model_index.FLAGS.get(role, ''), None)
    extra = flag if isinstance(flag, list) else [flag] if flag else []
    return [os.path.realpath(root) for root in [os.path.join(paths.models_path, folder) for folder in model_index.FOLDERS[role]] + extra]


def text_encoder_option(family, checkpoint_info):
    from modules import sd_text_encoder, shared
    options = sd_text_encoder.text_encoder_options
    selected = getattr(shared.opts, 'sd_text_encoder', 'Automatic')
    if selected not in ('Automatic', 'None'):
        option = next((x for x in options if x.label == selected), None)
        if option is None:
            raise RuntimeError(f"Text encoder '{selected}' not found")
        return option
    roots = tuple(os.path.join(root, '') for root in role_roots('text_encoder'))
    preferred = (family.roles or {}).get('text_encoder')
    for name in (checkpoint_info.model_name, preferred):
        option = next((x for x in options if name and x.model_name == name and os.path.realpath(x.te_info.filename).startswith(roots)), None)
        if option is not None:
            return option
    needed = f'{preferred}.safetensors' if preferred else 'a text encoder'
    raise RuntimeError(f'{family.label or family.name} needs a text encoder: put {needed} in models/text_encoders or choose one in the Text Encoder setting')


def load_roles(checkpoint_info, family, state_dict, metadata, selected_dtype):
    load_device = comfy.model_management.get_torch_device()
    options = model_options(state_dict, metadata, selected_dtype, load_device)
    parts = {'diffusion_model': load_diffusion_model(state_dict, metadata, checkpoint_info.filename, options)}
    option = text_encoder_option(family, checkpoint_info)
    encoder = option.create_text_encoder(family)
    encoder.option = option
    encoder._load_clip_from_checkpoint()
    parts['text_encoder'] = encoder
    return parts
