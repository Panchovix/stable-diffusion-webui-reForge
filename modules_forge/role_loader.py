import comfy.model_management
import comfy.sd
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


def load_roles(checkpoint_info, family, state_dict, metadata, selected_dtype):
    load_device = comfy.model_management.get_torch_device()
    options = model_options(state_dict, metadata, selected_dtype, load_device)
    return {'diffusion_model': load_diffusion_model(state_dict, metadata, checkpoint_info.filename, options)}
