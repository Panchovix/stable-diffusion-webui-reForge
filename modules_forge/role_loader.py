import functools
import json
import os
import struct

import torch

import comfy.memory_management
import comfy.model_detection
import comfy.model_management
import comfy.sd
import comfy.supported_models
import comfy.utils
from modules_forge import _comfy, model_index


def native_diffusion_model(filename):
    entry = model_index.scan(filename)
    if entry.get('role') != 'diffusion_model' or not entry.get('cls'):
        return None
    family = model_index.family(entry)
    return family if family.sampling_mode == 'native' else None


_REJECTION_CACHE: dict[str, tuple[int, int, str | None]] = {}


def clear_rejection_cache():
    _REJECTION_CACHE.clear()


def _rejection_uncached(path):
    from modules_forge import family_hints
    with open(path, 'rb', buffering=0) as f:
        head = f.read(8)
        if head[:4] == b'GGUF':
            return gguf_rejection(path)
        size = struct.unpack('<Q', head)[0] if len(head) == 8 else 0
        header = model_index.attempt(lambda: json.loads(model_index.read_exact(f, size))) if 0 < size <= comfy.utils._SAFETENSORS_MAX_HEADER_SIZE else None
    if not isinstance(header, dict):
        return None
    if any(key.endswith('.quant_state.bitsandbytes__nf4') for key in header):
        return family_hints.REJECTED['nf4']
    if any(key.rsplit('.', 1)[-1] in ('proj_down', 'smooth_factor', 'wscales') for key in header) or 'svdquant' in str((header.get('__metadata__') or {}).get('quantization_config')):
        return family_hints.REJECTED['svdquant']
    entry = model_index.attempt(model_index.detect, path, dict(header), 8 + size)
    family = model_index.family(entry) if entry and entry.get('cls') else None
    if family is not None and family.rejected:
        return f'{family.label or family.name} ({family.cls}): {family.rejected}'
    required = (family.required or {}).get(entry['role']) if family is not None else None
    if required is not None and required not in (header.get('__metadata__') or {}):
        return f"{family.label or family.name} needs the {required} metadata of its {entry['role'].replace('_', ' ')}, which this file does not have"
    forbidden = family.forbidden if family is not None else None
    return next((text for prefix, text in (forbidden or {}).items() if any(key.startswith(prefix) for key in header)), None)


def rejection(path):
    from modules import model_dirs
    if not path.lower().endswith(model_index.HEADERS):
        return None
    norm = os.path.abspath(path)
    try:
        st = os.stat(norm)
        sig = (st.st_mtime_ns, st.st_size)
    except OSError:
        model_dirs.ensure_file_volume_available(path, label="model", fresh=True)
        return _rejection_uncached(path)
    cached = _REJECTION_CACHE.get(norm)
    if cached is not None and cached[0] == sig[0] and cached[1] == sig[1]:
        return cached[2]
    model_dirs.ensure_file_volume_available(path, label="model", fresh=True)
    reason = _rejection_uncached(path)
    _REJECTION_CACHE[norm] = (sig[0], sig[1], reason)
    return reason


def gguf_rejection(path):
    from modules_forge.gguf import reader
    try:
        info = reader.header(path)
    except Exception as e:
        return f'GGUF header that cannot be read: {e}'
    entry = reader.detect(info)
    if entry['role'] == 'text_encoder':
        return None
    if entry['role'] != 'diffusion_model':
        return f"GGUF architecture {info['arch']!r} with tensors that match no diffusion model of the pinned ComfyUI, the GGUF text encoders supported are {', '.join(reader.TEXT_ARCHS)}"
    family = model_index.family(entry)
    if family.sampling_mode != 'native':
        return f'GGUF diffusion models load by role and {family.label or family.name} loads as an A1111 checkpoint, use a safetensors file'
    return None


def reject(path):
    reason = rejection(path)
    if reason is not None:
        raise RuntimeError(f'{os.path.basename(path)}: {reason}')


def gguf_state_dict(sd):
    return any(hasattr(value, 'tensor_type') for value in sd.values())


def quantized(sd, metadata):
    return '_quantization_metadata' in (metadata or {}) or any(key.endswith(('.comfy_quant', 'scaled_fp8')) for key in sd) or gguf_state_dict(sd)


def unet_dtype(selected, sd, metadata, filename, family=None):
    from modules_forge import families, forge_loader
    dtype = forge_loader.UNET_DTYPES.get(selected)
    if dtype is None:
        return None
    if quantized(sd, metadata):
        print(f'Notice: sd_unet_dtype {selected} does not apply to {os.path.basename(filename)}: its weights are quantized and keep their format')
        return None
    if dtype.itemsize == 1:
        return dtype
    if family is None:
        config = model_index.attempt(comfy.model_detection.model_config_from_unet, sd, comfy.model_detection.unet_prefix_from_state_dict(sd), False, metadata)
        family = families.describe(config) if config is not None else None
    supported = family.dtypes if family is not None else ()
    if not supported or str(dtype).removeprefix('torch.') in supported:
        return dtype
    names = {str(x).removeprefix('torch.'): x for x in forge_loader.UNET_DTYPES.values()}
    fallback = next((x for x in supported if x in names), None)
    print(f"Notice: sd_unet_dtype {selected} is not a dtype {family.label or family.name} supports ({', '.join(supported)}): loading in {fallback or 'Automatic'} instead, the setting keeps its value")
    return names.get(fallback)


def model_options(sd, metadata, selected_dtype, load_device, family=None, filename=''):
    from modules_forge import int8_convrot, sdnq_quant
    options = {'load_device': load_device, 'offload_device': comfy.model_management.unet_offload_device()}
    if selected_dtype == int8_convrot.OPTION_NAME:
        if int8_convrot.resolve_option(sd, metadata, load_device, filename):
            options['int8_convrot'] = True
        return options
    if selected_dtype == sdnq_quant.OPTION_NAME:
        if sdnq_quant.resolve_option(sd, metadata, load_device, filename, role='diffusion'):
            options['sdnq'] = True
        return options
    dtype = unet_dtype(selected_dtype, sd, metadata, filename, family)
    if dtype is not None:
        options['dtype'] = dtype
        if selected_dtype == 'fp8_e4m3fn_fast':
            options['fp8_optimizations'] = True
    return options


def _reload_role_diffusion_model(filename, options, classic=False, disable_dynamic=False):
    from modules import model_dirs
    from modules_forge import vae_nan
    model_dirs.ensure_file_volume_available(filename, label="diffusion model", fresh=True)
    vae_nan.sync_disable_mmap()
    with torch.inference_mode(False), torch.no_grad():
        if filename.lower().endswith('.gguf'):
            from modules_forge.gguf import require, reader
            require(filename)
            sd, metadata = reader.load(filename)
        else:
            sd, metadata = comfy.utils.load_torch_file(filename, return_metadata=True)
        patcher = load_diffusion_model(sd, metadata, filename, dict(options), classic=bool(classic or disable_dynamic))
        patcher.model.requires_grad_(False)
        return patcher


def load_diffusion_model(sd, metadata, filename, options, classic=False):
    from modules import model_dirs
    from modules_forge import anima38b, forge_loader, int8_convrot, mosstard, multigpu
    if filename:
        model_dirs.ensure_file_volume_available(filename, label="diffusion model", fresh=True)
    forge_loader.check_quant_formats(sd, metadata, filename)
    v2_bundle = None
    if anima38b.is_v2_bundle(sd, metadata):
        sd, v2_bundle = anima38b.split_v2_bundle(sd, metadata)
    mosstard_bundle = None
    if mosstard.is_mosstard_bundle(sd, metadata):
        sd, mosstard_bundle = mosstard.split_mosstard_bundle(sd, metadata)
    is_gguf = gguf_state_dict(sd)
    opts = dict(options)
    want_int8_convrot = bool(opts.pop('int8_convrot', False))
    want_sdnq = bool(opts.pop('sdnq', False))
    load_dev = opts['load_device']
    is_cpu = multigpu.has_gpu() and getattr(load_dev, 'type', None) == 'cpu'
    if is_cpu:
        opts['offload_device'] = load_dev
    if is_gguf:
        from modules_forge.gguf import ops, patcher as gguf_patcher, reader
        opts = dict(opts, custom_operations=ops.GGMLOps)
        gguf_patcher.classic_notice()
    elif want_int8_convrot:
        sd = int8_convrot.quantize_state_dict(sd, metadata, load_dev, filename=filename)
    elif want_sdnq:
        from modules_forge import sdnq_ops, sdnq_quant
        sd = sdnq_quant.quantize_state_dict(sd, metadata, load_dev, filename=filename, role='diffusion')
        opts = dict(opts, custom_operations=sdnq_ops.make_sdnq_ops(sdnq_quant.get_config('diffusion', load_dev)))
    with _comfy.cuda_device_context(load_dev), forge_loader.comfy_load_overrides(
        fp8_fast=bool(opts.get('fp8_optimizations', False)),
    ):
        patcher = comfy.sd.load_diffusion_model_state_dict(sd, model_options=opts, metadata=metadata, disable_dynamic=is_gguf or classic or is_cpu)
    if patcher is None:
        raise RuntimeError(f'Could not detect a diffusion model in {filename}')
    if v2_bundle is not None:
        anima38b.attach_v2_bundle(patcher, v2_bundle, metadata, filename)
    if mosstard_bundle is not None:
        mosstard.attach_mosstard_bundle(patcher, mosstard_bundle, metadata, filename)
    if is_gguf:
        gguf_patcher.adopt(patcher, patcher.model.diffusion_model, reader.label(metadata or {}, [v.tensor_type for v in sd.values() if hasattr(v, 'tensor_type')]))
    if (classic or is_cpu) and not is_gguf:
        from modules_forge.unet_patcher import cast_to_archived_model_dtypes
        with torch.inference_mode(False):
            if hasattr(patcher.model, "requires_grad_"):
                patcher.model.requires_grad_(False)
            cast_to_archived_model_dtypes(patcher.model)
            if hasattr(patcher, "model_size"):
                patcher.size = 0
                patcher.model_size()
    if load_dev != comfy.model_management.get_torch_device():
        multigpu.force_supported_compute_dtype(patcher, load_dev)
    if filename:
        patcher.cached_patcher_init = (_reload_role_diffusion_model, (filename, dict(options), bool(classic)))
    return patcher


REFERENCE_ENCODERS = {
    'QwenImage21': ('qwen3vl_8b', 'Qwen3-VL-8B'),
    'Krea2': ('qwen3vl_4b', 'Qwen3-VL-4B'),
    'MOSSImage': ('qwen35_9b', 'Qwen3.5-9B'),
}


def checkpoint_vision_roles(sd, prefix="text_encoders."):
    # Capture before Comfy consumes the state dict. A visual submodule can
    # exist even when the checkpoint only supplied text weights.
    prefixes = tuple(f"{prefix}{role}.transformer.visual." for role, _ in REFERENCE_ENCODERS.values())
    return {key[len(prefix):].partition(".")[0] for key in sd if key.startswith(prefixes)}


def mark_checkpoint_vision(clip, roles):
    model = getattr(clip, "cond_stage_model", None)
    for role, _ in REFERENCE_ENCODERS.values():
        if getattr(model, role, None) is not None:
            model.reforge_has_vision = role in roles
            break


def clip_type(family):
    return getattr(comfy.sd.CLIPType, family.clip_type or 'STABLE_DIFFUSION')


def module_name(cls):
    return f"{cls.__module__.rsplit('.', 1)[-1]}.{cls.__qualname__.split('.<locals>')[0]}"


def expected_text_encoders(family):
    # a class shared by several models (Lumina 2 and NewBie) names every encoder it takes
    expected = family.te_expected
    return () if expected is None else (expected,) if isinstance(expected, str) else tuple(expected)


def check_text_encoder(family, clip, paths, strict=False):
    found = module_name(type(clip.cond_stage_model))
    expected = expected_text_encoders(family)
    if expected and found not in expected:
        msg = f"the text encoder {', '.join(os.path.basename(p) for p in paths)} loads as {found}, but {family.label or family.name} expects {' or '.join(expected)}"
        if strict:
            raise RuntimeError(msg)
        print(f"Warning: {msg}")
    return found


def dequantized_formats(module):
    formats = sorted({m.quant_format for m in module.modules() if getattr(m, 'quant_format', None) and getattr(m, '_full_precision_mm', False)})
    return formats + [f'gguf {module.gguf_type}'] if getattr(module, 'gguf_type', None) else formats


def _reload_role_text_encoders(paths, family, options, disable_dynamic=False):
    from modules import model_dirs
    for path in paths:
        model_dirs.ensure_file_volume_available(path, label="text encoder", fresh=True)
    with torch.inference_mode(False), torch.no_grad():
        patcher = load_text_encoders(list(paths), family, dict(options or {}), disable_dynamic=disable_dynamic, apply_sharding=False).patcher
        if getattr(patcher, 'model', None) is not None:
            patcher.model.requires_grad_(False)
        return patcher


def load_text_encoders(paths, family, options=None, disable_dynamic=False, apply_sharding=True):
    from modules import model_dirs, shared
    from modules_forge import forge_clip, forge_loader, multigpu, sdnq_ops, sdnq_quant, vae_nan
    for path in paths:
        model_dirs.ensure_file_volume_available(path, label="text encoder", fresh=True)
    options = dict(options or {})
    reload_options = dict(options)
    if 'load_device' not in options:
        te_device = multigpu.resolve_text_encoder_device()
        if te_device is not None:
            options['load_device'] = te_device
            if te_device.type == 'cpu':
                options['offload_device'] = te_device
    # ComfyUI builds three files as SD3's text encoder and four as HiDream-I1's, whatever the type
    built = {3: 'SD3', 4: 'HIDREAM'}.get(len(paths))
    if built is not None and clip_type(family) != getattr(comfy.sd.CLIPType, built):
        raise RuntimeError(f"{family.label or family.name} cannot load the text encoder {', '.join(os.path.basename(p) for p in paths)}: ComfyUI reads {len(paths)} files only as the {'SD3' if built == 'SD3' else 'HiDream-I1'} text encoder")
    state_dicts, tokenizer_data, labels = [], {}, []
    gguf_paths = [path for path in paths if path.lower().endswith('.gguf')]
    if gguf_paths:
        from modules_forge.gguf import require
        require(gguf_paths[0])
        from modules_forge.gguf import ops, patcher as gguf_patcher, reader
        options = dict(options, custom_operations=ops.GGMLOps, initial_device=options.get('initial_device', comfy.model_management.text_encoder_offload_device()))
    te_opt = forge_loader.text_encoder_dtype_option()
    want_te_sdnq = te_opt == sdnq_quant.OPTION_NAME
    te_load_dev = options.get('load_device') or comfy.model_management.text_encoder_device()
    sdnq_te_used = False
    vae_nan.sync_disable_mmap()
    for path in paths:
        reject(path)
        if path in gguf_paths:
            sd, metadata = reader.load_text_encoder(path)
            labels.append(reader.label(metadata, [v.tensor_type for v in sd.values() if hasattr(v, 'tensor_type')]))
        else:
            sd, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
            forge_loader.check_quant_formats(sd, metadata, path)
            if gguf_paths and quantized(sd, metadata):
                raise RuntimeError(f'{os.path.basename(path)}: a quantized safetensors text encoder cannot load together with the GGUF text encoder {os.path.basename(gguf_paths[0])}')
            if want_te_sdnq and sdnq_quant.resolve_option(sd, metadata, te_load_dev, path, role='text_encoder'):
                if 'transformer.resblocks.0.ln_1.weight' in sd:
                    sd = comfy.utils.clip_text_transformers_convert(sd, '', '')
                elif 'text_projection' in sd:
                    sd = dict(sd)
                    sd['text_projection.weight'] = sd['text_projection'].transpose(0, 1)
                if 'lm_head.weight' in sd:
                    sd = dict(sd)
                    sd['model.lm_head.weight'] = sd.pop('lm_head.weight')
                sd = sdnq_quant.quantize_state_dict(sd, metadata, te_load_dev, filename=path, role='text_encoder')
                sdnq_te_used = True
            elif options.get('custom_operations') is None:
                sd, metadata = comfy.utils.convert_old_quants(sd, model_prefix='', metadata=metadata)
        for key, value in (metadata or {}).items():
            if key.endswith('_tokenizer_json'):
                if tokenizer_data.get(key, value) != value:
                    raise ValueError(f'Conflicting embedded tokenizer: {key}')
                tokenizer_data[key] = value
        state_dicts.append(sd)
    if sdnq_te_used:
        options = dict(
            options,
            custom_operations=sdnq_ops.make_sdnq_ops(
                sdnq_quant.get_config('text_encoder', te_load_dev),
                base_ops=options.get('custom_operations'),
            ),
        )
    # The Qwen classes may instantiate a visual module with a text-only checkpoint.
    if getattr(family, 'cls', None) in REFERENCE_ENCODERS:
        has_vision = any(key.startswith(('visual.', 'model.visual.')) for sd in state_dicts for key in sd)
    else:
        has_vision = None
    if gguf_paths:
        gguf_patcher.classic_notice()
    te_dtype = forge_loader.resolve_te_dtype(te_opt) if te_opt != 'Automatic' else None
    override_te = te_opt if options.get('custom_operations') is None else None
    if te_dtype is not None and options.get('custom_operations') is None:
        options = dict(options, dtype=te_dtype)
    te_is_cpu = multigpu.has_gpu() and getattr(options.get('load_device'), 'type', None) == 'cpu'
    want_classic_te = multigpu.wants_classic_patcher('text_encoder')
    with forge_loader.comfy_load_overrides(te_dtype_opt=override_te):
        clip = comfy.sd.load_text_encoder_state_dicts(state_dicts, embedding_directory=[shared.cmd_opts.embeddings_dir], clip_type=clip_type(family), model_options=options, tokenizer_data=tokenizer_data, disable_dynamic=bool(disable_dynamic or gguf_paths or te_is_cpu or want_classic_te))
    if has_vision is not None:
        clip.cond_stage_model.reforge_has_vision = has_vision
    if gguf_paths:
        gguf_patcher.adopt(clip.patcher, clip.cond_stage_model, '+'.join(sorted(set(labels))))
    check_text_encoder(family, clip, paths)
    formats = dequantized_formats(clip.cond_stage_model)
    if formats:
        print(f"Notice: the text encoder {', '.join(os.path.basename(p) for p in paths)} stores {', '.join(formats)} weights and dequantizes them to encode")
    forge_clip.install_dynamic_vbar_rounding(clip)
    if paths and getattr(clip, 'patcher', None) is not None and clip.patcher.cached_patcher_init is None:
        clip.patcher.cached_patcher_init = (_reload_role_text_encoders, (tuple(paths), family, dict(reload_options)))
    if apply_sharding:
        clip = multigpu.apply_te_sharding(clip, family=family)
    return clip


def role_roots(role):
    from modules import model_dirs, paths
    default_candidates = [os.path.join(paths.models_path, folder) for folder in model_index.FOLDERS[role]]
    extra_candidates = model_dirs.extra_dirs_for_role(role)
    available = [
        *model_dirs.filter_available_dirs(default_candidates, role=role, warn=False),
        *model_dirs.filter_available_dirs(extra_candidates, role=role, warn=True),
    ]
    seen = {}
    for root in available:
        try:
            real = os.path.realpath(root)
        except OSError:
            real = root
        seen.setdefault(real, None)
    return list(seen.keys())


def te_model(option):
    info = getattr(option, 'te_info', None)
    return model_index.scan(info.filename).get('te_model') if info is not None else None


def te_models(option):
    """Return sorted tuple of detected TE architectures across single or multi-file options."""
    info = getattr(option, 'te_info', None)
    if info is None:
        return ()
    filenames = getattr(info, 'filenames', None)
    if filenames and len(filenames) > 1:
        found = [model_index.scan(path).get('te_model') for path in filenames]
        return tuple(sorted(m for m in found if m))
    found_single = te_model(option)
    return (found_single,) if found_single else ()


_MULTI_TE_CLIP_TYPES = frozenset({
    'FLUX', 'SD3', 'HIDREAM', 'HUNYUAN_DIT', 'HUNYUAN_VIDEO',
    'HUNYUAN_IMAGE', 'HUNYUAN_VIDEO_15', 'KANDINSKY5', 'KANDINSKY5_IMAGE', 'NEWBIE',
})


def is_incomplete_multi_te_selection(sd_model):
    """True while selecting loose TE parts sequentially before a multi-TE model has enough files."""
    from modules import sd_text_encoder, shared
    from modules_forge import family_ui

    if sd_model is None:
        return False
    selected = getattr(shared.opts, 'sd_text_encoder', None) or 'Automatic'
    if selected in ('Automatic', 'None'):
        return False

    family = getattr(sd_model, 'family', None)
    if family is None:
        if not getattr(sd_model, 'is_sdxl', False):
            return False
        option = next((x for x in sd_text_encoder.text_encoder_options if x.label == selected), None)
        if option is None or getattr(getattr(option, 'te_info', None), 'filenames', None):
            return False
        entry = model_index.scan(option.te_info.filename)
        return entry.get('role') == 'text_encoder' and entry.get('te_model') in ('CLIP_L', 'CLIP_G')

    option = next((x for x in sd_text_encoder.text_encoder_options if x.label == selected), None) or sd_text_encoder.get_text_encoder_option(selected, family=family)
    if option is None:
        return False
    option_files = getattr(getattr(option, 'te_info', None), 'filenames', None) or ([option.te_info.filename] if getattr(option, 'te_info', None) else [])
    if len(option_files) != 1:
        return False
    found_models = te_models(option)
    if not found_models:
        return False
    loaded = sd_text_encoder.current_text_encoder_option
    loaded_models = te_models(loaded) if loaded is not None else ()
    if len(loaded_models) > 1:
        return set(found_models) <= set(loaded_models)
    ct = getattr(family, 'clip_type', None)
    if ct in _MULTI_TE_CLIP_TYPES:
        if ct == 'FLUX' and str((getattr(family, 'roles', None) or {}).get('text_encoder', '')).startswith('qwen'):
            return False
        allowed = family_ui.MULTI_TE_COMPONENT_SETS.get(ct)
        return allowed is None or set(found_models) <= allowed
    return False


def automatic_text_encoder_option(family, checkpoint_info):
    from modules import sd_text_encoder
    options = sd_text_encoder.text_encoder_options
    roots = tuple(os.path.join(root, '') for root in role_roots('text_encoder'))
    preferred = (getattr(family, 'roles', None) or {}).get('text_encoder')
    return next((x for name in (checkpoint_info.model_name, preferred) for x in options if name and x.model_name == name and os.path.join(os.path.realpath(os.path.dirname(x.te_info.filename)), '').startswith(roots)), None)


def _missing_te_reason(family):
    preferred = (getattr(family, 'roles', None) or {}).get('text_encoder')
    needed = f'{preferred}.safetensors' if preferred else 'a text encoder'
    return f'{family.label or family.name} needs a text encoder: put {needed} in models/text_encoders or choose one in the Text Encoder setting'


def text_encoder_option(family, checkpoint_info, fallback=True):
    from modules import sd_text_encoder, shared
    from modules_forge import family_ui
    options = sd_text_encoder.text_encoder_options
    selected = getattr(shared.opts, 'sd_text_encoder', None) or 'Automatic'
    roots = tuple(os.path.join(root, '') for root in role_roots('text_encoder'))
    automatic = automatic_text_encoder_option(family, checkpoint_info)
    if selected not in ('Automatic', 'None'):
        option = next((x for x in options if x.label == selected), None) or sd_text_encoder.get_text_encoder_option(selected, family=family)
        if option is None:
            err = f"Text encoder '{selected}' not found: put {selected.removeprefix('TE: ')}.safetensors in models/text_encoders or choose another one in the Text Encoder setting"
            if fallback and automatic is not None:
                family_ui.notify_warning(f"Notice: {err}. Loading {automatic.label} instead, the setting keeps its value")
                return automatic
            if automatic is None:
                combined = f"Error: {err}. Automatic fallback also failed: {_missing_te_reason(family)}"
                print(combined)
                raise RuntimeError(combined)
            raise RuntimeError(err)
        info = getattr(option, 'te_info', None)
        opt_paths = getattr(info, 'filenames', None) or ([info.filename] if getattr(info, 'filename', None) else [])
        in_te_roots = bool(opt_paths) and all(os.path.join(os.path.realpath(os.path.dirname(p)), '').startswith(roots) for p in opt_paths)
        ref_models = te_models(automatic) if automatic is not None else ()
        found_models = te_models(option)
        if not found_models and in_te_roots:
            return option
        if not ref_models or found_models == ref_models or (len(ref_models) > 1 and found_models and len(found_models) >= 2 and set(found_models) <= set(ref_models)):
            return option
        found = found_models[0] if len(found_models) == 1 else ('+'.join(found_models) if found_models else None)
        if automatic is None:
            desc = f'a {found} text encoder' if found else 'not a compatible text encoder'
            msg = f"Error: sd_text_encoder {selected} is {desc} for {family.label or family.name}. Automatic fallback also failed: {_missing_te_reason(family)}"
            print(msg)
            raise RuntimeError(msg)
        reference = ref_models[0] if len(ref_models) == 1 else '+'.join(ref_models)
        reason = f"sd_text_encoder {selected} is {f'a {found}' if found else 'not a'} text encoder, but {family.label or family.name} uses {reference} ({automatic.label})"
        if not fallback:
            raise RuntimeError(reason)
        family_ui.notify_warning(f'Notice: {reason}. Loading {automatic.label} instead, the setting keeps its value')
        return automatic
    if automatic is not None:
        return automatic
    raise RuntimeError(_missing_te_reason(family))


def text_encoder_loaded(model):
    from modules import sd_models, sd_text_encoder
    info = getattr(model, 'sd_checkpoint_info', None)
    family = native_diffusion_model(info.filename) if info is not None and any(x is model for x in sd_models.model_data.loaded_sd_models) else None
    loaded = sd_text_encoder.current_text_encoder_option
    if family is None or loaded is None:
        return False
    target = text_encoder_option(family, info, fallback=False)
    target_files = getattr(target.te_info, 'filenames', None) or ([target.te_info.filename] if getattr(target, 'te_info', None) else [])
    loaded_files = getattr(loaded.te_info, 'filenames', None) or ([loaded.te_info.filename] if getattr(loaded, 'te_info', None) else [])
    if target_files and loaded_files:
        return sorted(os.path.realpath(p) for p in target_files) == sorted(os.path.realpath(p) for p in loaded_files)
    return target.label == loaded.label


def latent_stream(family):
    fmt = next(cls for cls in comfy.supported_models.models if cls.__name__ == family.cls).latent_format()
    latent = fmt.fix_empty_latent(torch.zeros([1, fmt.latent_channels] + [1] * fmt.latent_dimensions))
    return (latent.unbind()[0] if latent.is_nested else latent).shape[1], fmt.latent_dimensions


def _reload_role_vae(path, family=None, disable_dynamic=False):
    from modules import model_dirs
    model_dirs.ensure_file_volume_available(path, label="VAE", fresh=True)
    with torch.inference_mode(False), torch.no_grad():
        vae = load_vae(path, family)
        if getattr(vae, 'first_stage_model', None) is not None:
            vae.first_stage_model.requires_grad_(False)
        return vae.patcher


def load_vae(path, family=None):
    from modules import model_dirs
    from modules_forge import family_hints, forge_loader, mossfet_vae, multigpu, qwen2d_vae, vae_nan
    model_dirs.ensure_file_volume_available(path, label="VAE", fresh=True)
    if path.lower().endswith('.gguf'):
        raise RuntimeError(f"{os.path.basename(path)}: {family_hints.REJECTED['gguf']}")
    reject(path)
    vae_nan.sync_disable_mmap()
    sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    forge_loader.check_quant_formats(sd, metadata, path)
    vae_opt = forge_loader.vae_dtype_option()
    dtype, device = forge_loader.resolve_vae_dtype_and_device(vae_opt)
    if device is None:
        device = multigpu.resolve_vae_device()
    vae_kwargs = {}
    if dtype is not None:
        vae_kwargs['dtype'] = dtype
    if device is not None:
        vae_kwargs['device'] = device
    with forge_loader.comfy_load_overrides(vae_dtype_opt=forge_loader.effective_vae_dtype_option(device, vae_opt)):
        if qwen2d_vae.is_qwen2d_vae(sd):
            vae = qwen2d_vae.build_vae(sd=sd, metadata=metadata, **vae_kwargs)
        elif mossfet_vae.is_mossfet_vae(sd):
            vae = mossfet_vae.build_vae(sd=sd, metadata=metadata, **vae_kwargs)
        else:
            vae = comfy.sd.VAE(sd=sd, metadata=metadata, **vae_kwargs)
    vae.throw_exception_if_invalid()
    if family is not None:
        channels, dimensions = latent_stream(family)
        if (vae.latent_channels, vae.latent_dim) != (channels, dimensions):
            raise RuntimeError(f'The VAE {os.path.basename(path)} makes latents with {vae.latent_channels} channels in {vae.latent_dim} dimensions, but {family.label or family.name} uses {channels} channels in {dimensions} dimensions')
    from modules import sd_vae
    sd_vae.tag_vae_source(vae, source_file=path, metadata=metadata)
    sd_vae.apply_vae_reflective_padding(vae)
    if getattr(vae, 'patcher', None) is not None and vae.patcher.cached_patcher_init is None:
        vae.patcher.cached_patcher_init = (_reload_role_vae, (path, family))
    return vae


def pixel_space(family):
    latent = getattr(family, 'latent', None) or {}
    return (latent.get('channels'), latent.get('dimensions'), latent.get('spatial')) == (3, 2, 1)


def vae_file(family, role, checkpoint_info):
    from modules import model_dirs, sd_vae, shared
    from modules_forge import family_controls, family_ui
    preferred = (family.roles or {}).get(role)
    if family_controls.INDEX_ROLES.get(role, 'vae') != 'vae':
        found = {
            name: entry['file']
            for entry in family_controls.role_entries(role)
            if model_dirs.is_path_volume_available(entry['file'], fresh=True)
            for name in (os.path.basename(entry['file']), os.path.splitext(os.path.basename(entry['file']))[0])
        }
        path = found.get(getattr(shared.opts, f'sd_{role}', None)) or found.get(preferred)
        if path is None:
            raise RuntimeError(f'{family.label or family.name} needs a {role.replace("_", " ")}: put {preferred}.safetensors in models/{model_index.FOLDERS[family_controls.INDEX_ROLES[role]][0]} or choose one in the {role.replace("_", " ").capitalize()} setting')
        return path
    path = sd_vae.resolve_vae(checkpoint_info.filename).vae if role == 'vae' else family_ui.role_file('vae', getattr(shared.opts, f'sd_{role}', None))
    if path is not None and not model_dirs.is_path_volume_available(path, fresh=True):
        path = None
    path = path or sd_vae.find_vae(preferred)
    if path is not None and not model_dirs.is_path_volume_available(path, fresh=True):
        path = None
    if path is None:
        needed = f'{preferred}.safetensors' if preferred else 'a VAE'
        raise RuntimeError(f'{family.label or family.name} needs a {role.replace("_", " ")}: put {needed} in models/VAE or models/vae or choose one in the VAE setting')
    return path


def latent_upscaler(family, checkpoint_info):
    from modules import model_dirs
    from modules_forge.comfy_recipes import hunyuan
    def _load():
        path = vae_file(family, 'latent_upscaler', checkpoint_info)
        model_dirs.ensure_file_volume_available(path, label="latent upscaler", fresh=True)
        return hunyuan.latent_upscale_model_loader(path)
    # loaded on first use: only the recipes with an upscale stage need it
    return functools.cache(_load)


def optional_file(family, role):
    from modules import model_dirs, shared
    from modules_forge import family_controls
    # a role the family runs without: Automatic loads the file the family names, none when it names none or the file is
    # not there
    name = getattr(shared.opts, family_controls.ROLES[role], None)
    preferred = (family.roles or {}).get(role)
    if (not name or name == 'Automatic') and preferred is None:
        return None
    found = {
        key: entry['file']
        for entry in family_controls.role_entries(role)
        if model_dirs.is_path_volume_available(entry['file'], fresh=True)
        for key in (os.path.basename(entry['file']), os.path.splitext(os.path.basename(entry['file']))[0])
    }
    if not name or name == 'Automatic':
        return found.get(preferred)
    if name not in found:
        raise RuntimeError(f"{family.label or family.name}: {family_controls.ROLES[role]} {name!r} not found: put it in models/{model_index.FOLDERS[family_controls.INDEX_ROLES[role]][0]} or use Automatic")
    return found[name]


def optional_role(family, role):
    from modules import model_dirs
    from modules_forge import family_controls
    # CLIPVisionLoader and AudioEncoderLoader of the pin on the file of the setting
    path = optional_file(family, role)
    if path is None:
        preferred = (family.roles or {}).get(role)
        if preferred is not None:
            print(f"Notice: {family.label or family.name} takes the {role.replace('_', ' ')} {preferred}, not found in models/{model_index.FOLDERS[family_controls.INDEX_ROLES[role]][0]}: none is loaded")
        return None
    model_dirs.ensure_file_volume_available(path, label=role.replace('_', ' '), fresh=True)
    if role == 'clip_vision':
        from modules_forge.comfy_recipes import clip_vision
        model = clip_vision.clip_vision_loader(path)
    else:
        from modules_forge.comfy_recipes import audio_encoder
        model = audio_encoder.audio_encoder_loader(path)
    print(f"Loaded {role.replace('_', ' ')} {os.path.basename(path)} by role")
    return model


@torch.inference_mode()
def load_roles(checkpoint_info, family, state_dict, metadata, selected_dtype):
    from modules import sd_vae, shared
    from modules_forge import family_ui, forge_loader, multigpu, torch_compile
    load_device = multigpu.resolve_unet_device()
    options = model_options(state_dict, metadata, selected_dtype, load_device, family, checkpoint_info.filename)
    # a compiled model is loaded outside inference mode, where weights built in inference mode turn into broken tensors
    # torch.compile does not compile a dynamically loaded model, so with compile on the family loads classic, as GGUF weights do
    force_cpu_classic = multigpu.has_gpu() and getattr(load_device, 'type', None) == 'cpu'
    want_classic_shard = multigpu.wants_classic_patcher('diffusion')
    classic = torch_compile.wanted(family, forge_loader.args) or force_cpu_classic or want_classic_shard
    dynamic = comfy.memory_management.aimdo_enabled and not gguf_state_dict(state_dict) and not classic
    ordinary = torch_compile.compiles(family, forge_loader.args, dynamic) and not force_cpu_classic
    with torch.inference_mode(not (ordinary or force_cpu_classic)), torch.no_grad():
        parts = {'diffusion_model': load_diffusion_model(state_dict, metadata, checkpoint_info.filename, options, classic=classic)}
    torch_compile.mark(parts['diffusion_model'], ordinary and not parts['diffusion_model'].is_dynamic())

    selected_te = getattr(shared.opts, 'sd_text_encoder', 'Automatic') or 'Automatic'
    option = text_encoder_option(family, checkpoint_info)
    try:
        encoder = option.create_text_encoder(family)
        encoder.option = option
        encoder._load_clip_from_checkpoint()
        if selected_te not in ('Automatic', 'None') and option.label == selected_te and getattr(encoder, 'clip_model', None) is not None and getattr(option, 'te_info', None) is not None:
            te_paths = getattr(option.te_info, 'filenames', None) or ([option.te_info.filename] if getattr(option.te_info, 'filename', None) else [])
            if te_paths:
                check_text_encoder(family, encoder.clip_model, te_paths, strict=True)
    except Exception as e:
        automatic = automatic_text_encoder_option(family, checkpoint_info) if selected_te not in ('Automatic', 'None') else None
        if automatic is not None and automatic.label != option.label:
            family_ui.notify_warning(f"Notice: sd_text_encoder {selected_te} failed for {family.label or family.name}: {e}. Loading {automatic.label} instead, the setting keeps its value")
            try:
                encoder = automatic.create_text_encoder(family)
                encoder.option = automatic
                encoder._load_clip_from_checkpoint()
                parts['te_fallback_notice'] = f"Text Encoder: using {automatic.label} ({selected_te} incompatible)"
            except Exception as fe:
                msg = f"Error: selected sd_text_encoder {selected_te} failed for {family.label or family.name}: {e}. Automatic fallback ({automatic.label}) also failed: {fe}"
                print(msg)
                raise RuntimeError(msg) from fe
        elif selected_te not in ('Automatic', 'None'):
            msg = f"Error: selected sd_text_encoder {selected_te} failed for {family.label or family.name}: {e}. Automatic fallback also failed: {_missing_te_reason(family)}"
            print(msg)
            raise RuntimeError(msg) from e
        else:
            msg = f"Error: Automatic text encoder load failed for {family.label or family.name}: {e}"
            print(msg)
            raise RuntimeError(msg) from e
    parts['text_encoder'] = encoder

    if pixel_space(family):
        # the pixel_space choice of ComfyUI's VAELoader: the family samples RGB pixels and has no VAE file
        parts['vae'] = comfy.sd.VAE(sd={'pixel_space_vae': torch.tensor(1.0)})
        print(f'{family.label or family.name} samples in pixel space: no VAE file is loaded')
    else:
        selected_vae = getattr(shared.opts, 'sd_vae', 'Automatic') or 'Automatic'
        explicit_vae = selected_vae not in ('Automatic', 'auto', 'None')
        path = vae_file(family, 'vae', checkpoint_info)
        try:
            parts['vae'] = load_vae(path, family)
        except Exception as e:
            preferred_vae = (family.roles or {}).get('vae')
            fallback = sd_vae.find_vae(preferred_vae)
            if fallback is not None and os.path.realpath(fallback) != os.path.realpath(path):
                family_ui.notify_warning(f'Notice: sd_vae {os.path.basename(path)} does not fit {family.label or family.name}: {e}. Loading {os.path.basename(fallback)} instead, the setting keeps its value')
                try:
                    parts['vae'], parts['vae_rejected'], path = load_vae(fallback, family), path, fallback
                    parts['vae_fallback_notice'] = f"SD VAE: using {os.path.basename(fallback)} ({os.path.basename(parts['vae_rejected'])} incompatible)"
                except Exception as fe:
                    msg = f'Error: selected sd_vae {os.path.basename(path)} failed for {family.label or family.name}: {e}. Automatic fallback ({os.path.basename(fallback)}) also failed: {fe}'
                    print(msg)
                    raise RuntimeError(msg) from fe
            elif explicit_vae:
                needed = f'{preferred_vae}.safetensors' if preferred_vae else 'a compatible VAE'
                msg = f'Error: selected sd_vae {os.path.basename(path)} failed for {family.label or family.name}: {e}. Automatic fallback also failed: missing {needed} in models/VAE or models/vae.'
                print(msg)
                raise RuntimeError(msg) from e
            else:
                msg = f'Error: Automatic VAE load failed for {family.label or family.name} ({os.path.basename(path)}): {e}'
                print(msg)
                raise RuntimeError(msg) from e
        print(f'Loaded VAE {os.path.basename(path)} by role')
    if 'audio_vae' in (family.roles or {}):
        parts['audio_vae'] = load_vae(vae_file(family, 'audio_vae', checkpoint_info))
    if 'latent_upscaler' in (family.roles or {}):
        parts['latent_upscaler'] = latent_upscaler(family, checkpoint_info)
    for role in ('clip_vision', 'audio_encoder'):
        if role in (family.roles or {}):
            parts[role] = optional_role(family, role)
    return parts


def resolve_dual_expert(name):
    from modules import model_dirs, sd_models
    if not name or name in ('None', 'Automatic', 'auto'):
        return None
    info = sd_models.checkpoint_aliases.get(name)
    if info is not None:
        return info.filename if model_dirs.is_path_volume_available(info.filename, fresh=True) else None
    target_real = None
    if model_dirs.is_path_volume_available(name, fresh=True):
        try:
            if os.path.exists(name):
                target_real = os.path.realpath(name)
        except OSError:
            target_real = None
    for entry in list(model_index.index().values()):
        if entry.get('role') != 'diffusion_model':
            continue
        file_path = entry['file']
        if not model_dirs.is_path_volume_available(file_path, fresh=True):
            continue
        stem = os.path.splitext(os.path.basename(file_path))[0]
        try:
            same_real = target_real is not None and os.path.realpath(file_path) == target_real
        except OSError:
            same_real = False
        if name in (os.path.basename(file_path), stem, file_path) or same_real:
            return file_path
    if model_dirs.is_path_volume_available(name, fresh=True):
        try:
            if os.path.isfile(name):
                return name
        except OSError:
            return None
    return None


def _dual_expert_signature(patcher):
    cfg = patcher.model.model_config
    unet_cfg = getattr(cfg, 'unet_config', None) or {}
    return type(cfg), tuple(unet_cfg.get(k) for k in ('in_dim', 'out_dim', 'in_channels', 'out_channels'))


def _reconcile_expert_compile(patcher, family, args):
    from comfy.patcher_extension import WrappersMP
    from modules_forge import torch_compile
    if not torch_compile.wanted(family, args):
        patcher.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, torch_compile.COMPILE_KEY)
        torch_compile.clear_active_sharded_compile(patcher)
        return
    if not torch_compile.capable(patcher):
        return
    wrapper = torch_compile.patcher_wrapper(patcher)
    mode = torch_compile.effective_mode(args)
    settings = torch_compile.settings_key(args, family)
    if wrapper is None or wrapper.mode != mode or wrapper.settings != settings:
        torch_compile.apply(patcher, args, family)
    wrapper = torch_compile.patcher_wrapper(patcher)
    if wrapper is not None:
        wrapper.new_batch()


def load_dual_expert(sd_model, name, family, selected_dtype):
    from modules import model_dirs
    from modules_forge import attention_kernel, forge_loader, forge_memory, multigpu, sdnq_quant, torch_compile, vae_nan

    path = resolve_dual_expert(name)
    if path is None:
        raise ValueError(f'low_noise_expert {name!r} not found: put it in models/diffusion_models or choose one in Low-noise expert')
    model_dirs.ensure_file_volume_available(path, label="low-noise expert", fresh=True)
    reject(path)
    wanted = bool(torch_compile.wanted(family, forge_loader.args))
    want_classic_shard = bool(multigpu.wants_classic_patcher('diffusion'))
    load_device = multigpu.resolve_unet_device()
    key = (
        os.path.realpath(path),
        os.stat(path).st_mtime_ns,
        selected_dtype,
        wanted,
        want_classic_shard,
        str(load_device),
        attention_kernel.option(),
        sdnq_quant.config_signature('diffusion', load_device),
    )
    cached = getattr(sd_model, '_dual_expert_cache', None)
    if cached is not None and cached[0] == key:
        base_low = cached[1]
    else:
        if cached is not None:
            forge_memory.unload_patcher(cached[1])
            sd_model._dual_expert_cache = None
        vae_nan.sync_disable_mmap()
        if path.lower().endswith('.gguf'):
            from modules_forge.gguf import require, reader
            require(path)
            sd, metadata = reader.load(path)
        else:
            sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
        options = model_options(sd, metadata, selected_dtype, load_device, family, path)
        force_cpu_classic = multigpu.has_gpu() and getattr(load_device, 'type', None) == 'cpu'
        classic = wanted or force_cpu_classic or want_classic_shard
        dynamic = comfy.memory_management.aimdo_enabled and not gguf_state_dict(sd) and not classic
        ordinary = torch_compile.compiles(family, forge_loader.args, dynamic) and not force_cpu_classic
        with torch.inference_mode(not (ordinary or force_cpu_classic)), torch.no_grad():
            base_low = load_diffusion_model(sd, metadata, path, options, classic=classic)
        forge_loader.apply_attention_override(base_low)
        ref = (getattr(sd_model, 'forge_objects_original', None) or sd_model.forge_objects).unet
        expected_cls, expected_dims = _dual_expert_signature(ref)
        actual_cls, actual_dims = _dual_expert_signature(base_low)
        if actual_cls is not expected_cls or actual_dims != expected_dims:
            forge_memory.unload_patcher(base_low)
            raise ValueError(
                f'Low-noise expert {os.path.basename(path)} ({actual_cls.__name__}, dims {actual_dims}) '
                f'does not match {expected_cls.__name__} (dims {expected_dims})'
            )
        torch_compile.mark(base_low, ordinary and not base_low.is_dynamic())
        sd_model._dual_expert_cache = (key, base_low)
    _reconcile_expert_compile(base_low, family, forge_loader.args)
    return path, base_low.clone()
