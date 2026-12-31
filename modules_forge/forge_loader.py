import torch
import contextlib
import functools
import math
import os
import re
import json
import collections
import threading
import comfy.utils
from comfy import model_management

from modules.sd_models_config import find_parameterization
from modules.shared import cmd_opts
from modules import sd_hijack
from modules.sd_models_xl import extend_sdxl, Conditioner, SizeEmbedder
from modules_forge import _comfy, attention_kernel, families, family_ui, forge_clip, forge_memory, forge_model, role_loader, torch_compile
from modules_forge.unet_patcher import UnetPatcher, cast_to_archived_model_dtypes
from comfy.model_base import model_sampling, ModelType
from comfy.ops import get_disabled_quant_formats
from comfy.quant_ops import QUANT_ALGOS

from modules_forge.args_parser import args


def maybe_override_text_encoder(forge_objects, checkpoint_info, family=None):
    if forge_objects is not None:
        forge_objects._te_fallback_notice = None
    try:
        from modules import sd_text_encoder, shared
        import gc
        import torch

        text_encoder_option = getattr(shared.opts, 'sd_text_encoder', 'Automatic')
        
        # Check if we should use a separate text encoder
        should_use_separate_te = False
        selected_option = None
        
        # If CLIP is None (was skipped during loading), we must load a separate TE
        if forge_objects.clip is None:
            should_use_separate_te = True
            print("No checkpoint CLIP loaded - must use separate text encoder")
            if text_encoder_option == 'None':
                raise RuntimeError("Cannot use 'None' text encoder option when checkpoint CLIP was not loaded")
        else:
            # Normal case: checkpoint CLIP was loaded, decide whether to replace it
            if text_encoder_option == 'None':
                # User explicitly wants no separate TE - use checkpoint's built-in
                return forge_objects
            elif text_encoder_option == 'Automatic':
                # In Automatic mode, don't use separate TE - just use checkpoint's built-in
                return forge_objects
            else:
                # User explicitly selected a specific TE
                raw_te = next((x for x in sd_text_encoder.text_encoder_options if x.label == text_encoder_option), None)
                if raw_te is not None and family is None and not family_ui.text_encoder_fits(raw_te):
                    family_ui.notify_warning(f"Notice: sd_text_encoder {text_encoder_option} is a {role_loader.te_model(raw_te)} text encoder, not a CLIP one. Using the checkpoint text encoder instead, the setting keeps its value")
                    sd_text_encoder.current_text_encoder_option = None
                    sd_text_encoder.current_text_encoder = None
                    forge_objects._separate_te_loaded = True
                    forge_objects._te_fallback_notice = f"Text Encoder: built-in ({text_encoder_option} incompatible)"
                    return forge_objects
                matching_te = raw_te if raw_te is not None else sd_text_encoder.get_text_encoder_option(text_encoder_option, family=family)
                if matching_te and family is not None:
                    try:
                        matching_te = role_loader.text_encoder_option(family, checkpoint_info, fallback=False)
                    except RuntimeError as e:
                        family_ui.notify_warning(f"Notice: {e}. Using the checkpoint text encoder instead, the setting keeps its value")
                        sd_text_encoder.current_text_encoder_option = None
                        sd_text_encoder.current_text_encoder = None
                        forge_objects._separate_te_loaded = True
                        forge_objects._te_fallback_notice = f"Text Encoder: built-in ({text_encoder_option} incompatible)"
                        return forge_objects
                if matching_te:
                    # Check if the selected TE is the same as the checkpoint
                    if checkpoint_info and not getattr(matching_te.te_info, 'filenames', None) and matching_te.te_info.model_name == checkpoint_info.model_name:
                        # Same model - use checkpoint's built-in TE
                        print(f"Selected text encoder matches checkpoint model - using checkpoint's built-in text encoder")
                        return forge_objects
                    else:
                        # Different model - use separate TE
                        should_use_separate_te = True
                        selected_option = matching_te
                else:
                    print(f"Warning: Text encoder '{text_encoder_option}' not found, using checkpoint's built-in text encoder")
                    return forge_objects
        
        # If we reach here and should_use_separate_te is False, return original
        if not should_use_separate_te:
            return forge_objects
            
        # Find the text encoder to use if not already selected
        if selected_option is None:
            if family is not None:
                # the text encoder of the family, as a load by role picks it, never the first file of the list
                selected_option = role_loader.text_encoder_option(family, checkpoint_info)
            elif text_encoder_option == 'Automatic' and checkpoint_info:
                matching_options = sd_text_encoder.matching_automatic_te_options(checkpoint_info)
                if not matching_options:
                    # Fallback: use the first available text encoder if none match
                    if sd_text_encoder.text_encoder_options:
                        selected_option = sd_text_encoder.text_encoder_options[0]
                        print(f"No matching TE found, using first available: {selected_option.label}")
                    else:
                        raise RuntimeError("No text encoders available and checkpoint CLIP was not loaded")
                else:
                    selected_option = matching_options[0]
            else:
                selected_option = sd_text_encoder.get_text_encoder_option(text_encoder_option, family=family)
                if selected_option is None:
                    raise RuntimeError(f"Text encoder '{text_encoder_option}' not found and checkpoint CLIP was not loaded")
        
        # Store reference to original CLIP for cleanup
        original_clip = forge_objects.clip
        
        # Load the separate text encoder
        print(f"Loading separate text encoder: {selected_option.label}")
        try:
            separate_te = selected_option.create_text_encoder(family) if family is not None else selected_option.create_text_encoder()
            separate_te.option = selected_option  # Add option reference
            separate_te._load_clip_from_checkpoint()  # Force load
            if (
                family is not None
                and text_encoder_option not in ('Automatic', 'None')
                and getattr(separate_te, 'clip_model', None) is not None
                and getattr(separate_te.clip_model, 'cond_stage_model', None) is not None
            ):
                te_info = getattr(selected_option, 'te_info', None)
                te_paths = (getattr(te_info, 'filenames', None) or ([te_info.filename] if getattr(te_info, 'filename', None) else [])) if te_info is not None else []
                if te_paths:
                    try:
                        role_loader.check_text_encoder(family, separate_te.clip_model, te_paths, strict=True)
                    except Exception:
                        bad_patcher = getattr(separate_te.clip_model, 'patcher', None)
                        if bad_patcher is not None:
                            try:
                                forge_memory.unload_patcher(bad_patcher)
                            except Exception:
                                pass
                        separate_te.clip_model = None
                        raise
        except Exception as e:
            if text_encoder_option not in ('Automatic', 'None'):
                if original_clip is not None:
                    family_ui.notify_warning(f"Notice: sd_text_encoder {text_encoder_option} failed ({e}). Using the checkpoint text encoder instead, the setting keeps its value")
                    sd_text_encoder.current_text_encoder_option = None
                    sd_text_encoder.current_text_encoder = None
                    forge_objects._separate_te_loaded = True
                    forge_objects._te_fallback_notice = f"Text Encoder: built-in ({text_encoder_option} incompatible)"
                    return forge_objects
                if family is not None:
                    automatic = role_loader.automatic_text_encoder_option(family, checkpoint_info)
                    if automatic is not None and automatic.label != selected_option.label:
                        family_ui.notify_warning(f"Notice: sd_text_encoder {text_encoder_option} failed ({e}). Loading {automatic.label} instead, the setting keeps its value")
                        try:
                            selected_option = automatic
                            separate_te = selected_option.create_text_encoder(family)
                            separate_te.option = selected_option
                            separate_te._load_clip_from_checkpoint()
                        except Exception as fe:
                            msg = f"Error: selected sd_text_encoder {text_encoder_option} failed ({e}). Automatic fallback ({automatic.label}) also failed: {fe}"
                            print(msg)
                            raise RuntimeError(msg) from fe
                    else:
                        msg = f"Error: selected sd_text_encoder {text_encoder_option} failed ({e}). Automatic fallback also failed: missing compatible text encoder for {family.label or family.name}."
                        print(msg)
                        raise RuntimeError(msg) from e
                else:
                    msg = f"Error: selected sd_text_encoder {text_encoder_option} failed ({e}) and checkpoint CLIP was not loaded."
                    print(msg)
                    raise RuntimeError(msg) from e
            else:
                msg = f"Error: Automatic text encoder load failed: {e}"
                print(msg)
                raise RuntimeError(msg) from e
        
        # Replace the CLIP in forge_objects
        if separate_te.clip_model is not None:
            print(f"Replacing text encoder with: {selected_option.label}")
            forge_objects.clip = separate_te.clip_model
            # Mark that we've loaded a separate TE to avoid double-loading later
            forge_objects._separate_te_loaded = True
            
            # Update the global text encoder state to match what we loaded
            from modules import sd_text_encoder
            sd_text_encoder.current_text_encoder_option = selected_option
            sd_text_encoder.current_text_encoder = separate_te
            print(f"Updated global TE state to: {selected_option.label}")
            
            # Properly unload the original CLIP model to free VRAM (only if it exists)
            if original_clip is not None and original_clip != separate_te.clip_model:
                print("Unloading original text encoder to free VRAM")

                # Unload model from VRAM/dynamic pins cleanly via forge_memory
                orig_patcher = getattr(original_clip, 'patcher', None)
                if orig_patcher is not None:
                    try:
                        forge_memory.unload_patcher(orig_patcher)
                    except Exception as e:
                        print(f"Warning: Error during original CLIP patcher cleanup: {e}")

                # Move remaining non-dynamic cond_stage_model weights to CPU without invalid `del param.data`
                if hasattr(original_clip, 'cond_stage_model') and original_clip.cond_stage_model is not None:
                    try:
                        is_dyn = orig_patcher is not None and getattr(orig_patcher, 'is_dynamic', lambda: False)()
                        if not is_dyn and hasattr(original_clip.cond_stage_model, 'to'):
                            with forge_memory.match_inference_mode(original_clip):
                                original_clip.cond_stage_model.to('cpu')
                    except Exception as e:
                        print(f"Warning: Error during original CLIP model cleanup: {e}")

                # Clear references
                del original_clip

                # Force garbage collection and backend-safe cache cleanup
                gc.collect()
                model_management.soft_empty_cache()
            
        return forge_objects
        
    except Exception as e:
        if family is not None:
            raise
        print(f"Error loading separate text encoder: {e}")
        return forge_objects  # Fall back to original


class ForgeSD:
    def __init__(self, unet, clip, vae, clipvision):
        self.unet = unet
        self.clip = clip
        self.vae = vae
        self.clipvision = clipvision

    @property
    def clip(self):
        return self._clip

    @clip.setter
    def clip(self, value):
        self._clip = value
        if value is not None:
            forge_clip.install_dynamic_vbar_rounding(value)

    def shallow_copy(self):
        copy = ForgeSD(
            self.unet,
            self.clip,
            self.vae,
            self.clipvision
        )
        copy.audio_vae = getattr(self, 'audio_vae', None)
        copy.latent_upscaler = getattr(self, 'latent_upscaler', None)
        copy.clip_vision = getattr(self, 'clip_vision', None)
        copy.audio_encoder = getattr(self, 'audio_encoder', None)
        return copy


def model_detection_error_hint(path, state_dict):
    filename = os.path.basename(path)
    if 'lora' in filename.lower():
        return "\nHINT: This seems to be a Lora file and Lora files should be put in the lora folder and loaded via <lora:loraname:lorastrength>..."
    return ""


def wrap_clip(clip, name, wrapper, source):
    from modules_forge.compat import tokenizer_compat
    tokenizer_compat.install()
    encoder = getattr(clip.cond_stage_model, name)
    slot = forge_clip.ClipSlot(
        tokenizer=getattr(clip.tokenizer, name).tokenizer,
        transformer=encoder.transformer,
        layer=source.layer,
        layer_idx=source.layer_idx,
        return_pooled=getattr(source, 'return_pooled', None),
        text_projection=encoder.transformer.text_projection if name == 'clip_g' else None,
    )
    embeddings = slot.transformer.text_model.embeddings
    key = {'textual_inversion_key': 'clip_g'} if name == 'clip_g' else {}
    embeddings.token_embedding = sd_hijack.EmbeddingsWithFixes(embeddings.token_embedding, sd_hijack.model_hijack, **key)
    return wrapper(slot, sd_hijack.model_hijack)


UNSUPPORTED = {
    'depth_model.model.pretrained.act_postprocess3.0.project.0.bias': 'depth2img',
    'embedder.model.ln_final.weight': 'unCLIP',
    'cond_stage_model.roberta.embeddings.word_embeddings.weight': 'AltDiffusion',
}

UNET_DTYPES = {
    'fp16': torch.float16,
    'bf16': torch.bfloat16,
    'fp8_e4m3fn': torch.float8_e4m3fn,
    'fp8_e4m3fn_fast': torch.float8_e4m3fn,
    'fp8_e5m2': torch.float8_e5m2,
}

_TE_DTYPES = {
    'fp32': torch.float32,
    'fp16': torch.float16,
    'bf16': torch.bfloat16,
    'fp8_e4m3fn': torch.float8_e4m3fn,
    'fp8_e5m2': torch.float8_e5m2,
}
_TE_ARG_FLAGS = {
    'fp32': 'fp32_text_enc',
    'fp16': 'fp16_text_enc',
    'bf16': 'bf16_text_enc',
    'fp8_e4m3fn': 'fp8_e4m3fn_text_enc',
    'fp8_e5m2': 'fp8_e5m2_text_enc',
}
_VAE_DTYPES = {
    'fp32': torch.float32,
    'fp16': torch.float16,
    'bf16': torch.bfloat16,
}
_VAE_ARG_FLAGS = {
    'fp32': 'fp32_vae',
    'fp16': 'fp16_vae',
    'bf16': 'bf16_vae',
    'cpu': 'cpu_vae',
}
_COMFY_LOAD_LOCK = threading.RLock()

_V_PRED_MODEL_TYPES = (
    ModelType.V_PREDICTION,
    ModelType.V_PREDICTION_EDM,
    ModelType.V_PREDICTION_CONTINUOUS,
    ModelType.V_PREDICTION_DDPM,
)
_FLOW_MODEL_TYPES = (
    ModelType.FLOW,
    ModelType.FLOW_COSMOS,
    ModelType.IMG_TO_IMG_FLOW,
    ModelType.FLOW_AV,
    ModelType.FLUX,
)


def unet_dtype_option():
    from modules import shared
    return getattr(shared.opts, 'sd_unet_dtype', 'Automatic')


def text_encoder_dtype_option():
    from modules import shared
    return getattr(shared.opts, 'sd_text_encoder_dtype', 'Automatic')


def vae_dtype_option():
    from modules import shared
    return getattr(shared.opts, 'sd_vae_dtype', 'Automatic')


def effective_vae_dtype_option(vae_device=None, vae_opt=None):
    opt = vae_dtype_option() if vae_opt is None else vae_opt
    if opt == 'Automatic' and getattr(vae_device, 'type', None) == 'cpu':
        return 'cpu'
    return opt


def resolve_te_dtype(selected):
    return _TE_DTYPES.get(selected)


def resolve_vae_dtype_and_device(selected):
    if selected == 'cpu':
        return (None, torch.device('cpu'))
    return (_VAE_DTYPES.get(selected), None)


@contextlib.contextmanager
def comfy_load_overrides(fp8_fast=False, te_dtype_opt=None, vae_dtype_opt=None):
    import comfy.cli_args

    with _COMFY_LOAD_LOCK:
        comfy_args = comfy.cli_args.args
        saved_attrs = {}

        if fp8_fast:
            prev_fast = getattr(comfy_args, 'fast', None)
            saved_attrs['fast'] = prev_fast
            feat = comfy.cli_args.PerformanceFeature.Fp8MatrixMultiplication
            if isinstance(prev_fast, set):
                comfy_args.fast = set(prev_fast) | {feat}
            elif isinstance(prev_fast, list):
                comfy_args.fast = list(prev_fast) + ([] if feat in prev_fast else [feat])
            else:
                comfy_args.fast = {feat}

        if te_dtype_opt is not None and te_dtype_opt != 'Automatic' and te_dtype_opt in _TE_ARG_FLAGS:
            target = _TE_ARG_FLAGS[te_dtype_opt]
            for flag in _TE_ARG_FLAGS.values():
                saved_attrs[flag] = getattr(comfy_args, flag, False)
                setattr(comfy_args, flag, flag == target)

        if vae_dtype_opt is not None and vae_dtype_opt != 'Automatic' and vae_dtype_opt in _VAE_ARG_FLAGS:
            target = _VAE_ARG_FLAGS[vae_dtype_opt]
            for flag in _VAE_ARG_FLAGS.values():
                saved_attrs[flag] = getattr(comfy_args, flag, False)
                setattr(comfy_args, flag, flag == target)

        try:
            yield
        finally:
            for attr, value in saved_attrs.items():
                setattr(comfy_args, attr, value)


def _metadata_map(metadata):
    raw = {}
    if isinstance(metadata, dict):
        nested = metadata.get('__metadata__')
        if isinstance(nested, dict):
            raw.update(nested)
        for k, v in metadata.items():
            if k != '__metadata__':
                raw[k] = v
    return {str(k).strip().lower(): v for k, v in raw.items()}


def _parse_meta_bool(val):
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return val != 0
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ('true', '1', 'yes', 'on'):
            return True
        if s in ('false', '0', 'no', 'none', 'off', ''):
            return False
    return None


def _parse_meta_prediction(key, val):
    if val is None:
        return None
    if key == 'ss_v_parameterization':
        parsed = _parse_meta_bool(val)
        if parsed is True:
            return 'v'
        if parsed is False:
            return None
    if isinstance(val, bool):
        return None
    s = str(val).strip().lower()
    if s in ('false', '0', 'no', 'none', 'off', ''):
        return None
    if s in ('v', 'v_prediction', 'v-prediction', 'v_pred', 'vpred', 'true', '1'):
        return 'v'
    if s in ('flow', 'rf', 'rectified_flow', 'rectified-flow', 'const', 'flux'):
        return 'flow'
    if s in ('eps', 'epsilon', 'epsilon_prediction', 'epsilon-prediction'):
        return 'eps'
    return None


def _parse_meta_float(val):
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str) and val.strip().lower() in ('', 'none', 'null', 'nan', 'inf', '-inf'):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


_SDXL_SHAPES = (
    'model.diffusion_model.input_blocks.0.0.weight',
    'model.diffusion_model.out.2.weight',
    'model.diffusion_model.label_emb.0.0.weight',
    'model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight',
)
_SAMPLING_MARKERS = (*_SDXL_SHAPES, 'v_pred', 'ztsnr', 'edm_mean', 'edm_std', 'edm_vpred.sigma_max')
_RF_TAG = re.compile(r'(?<![a-z0-9])rf(?![a-z0-9])', re.I)
_RECTIFIED_FLOW = re.compile(r'(?<![a-z0-9])rectified[. _-]*flow(?![a-z0-9])', re.I)
_MUGEN = re.compile(r'(?<![a-z0-9])(?:sloppah)?mugen(?![a-z0-9])', re.I)


def _sdxl_channels(sd):
    """Check SDXL base geometry in a safetensors header or a loaded state dict."""
    def shape(key):
        value = sd.get(key)
        dims = value.get('shape') if isinstance(value, dict) else getattr(value, 'shape', None)
        return tuple(dims) if isinstance(dims, (tuple, list)) else ()

    first, last, adm, context = map(shape, _SDXL_SHAPES)
    if adm == (1280, 2816) and context == (640, 2048):
        for channels in (4, 32):
            if first == (320, channels, 3, 3) and last == (channels, 320, 3, 3):
                return channels
    return None


def _sdxl_flow_source(channels, meta, filename):
    # Some RF releases still carry the exporter's modelspec.prediction_type=epsilon.
    # The 32-channel Flux2 VAE alone says nothing about the prediction method.
    title = str(meta.get('modelspec.title') or '')
    stem = os.path.splitext(os.path.basename(filename or ''))[0]
    if _RF_TAG.search(title) or _RECTIFIED_FLOW.search(title) or (channels == 32 and _MUGEN.search(title)):
        return 'model title'
    # A bare RF suffix on an arbitrary file is ambiguous. Known releases use
    # the short form as well as the full Rectified Flow name.
    if (_RECTIFIED_FLOW.search(stem)
            or (_RF_TAG.search(stem) and re.search(r'(?<![a-z0-9])(?:chenkin(?:noob)?|noobai)(?![a-z0-9])', stem, re.I))
            or (channels == 32 and _MUGEN.search(stem))):
        return 'filename'
    return None


def detect_sampling_info(state_dict, metadata, unet_model=None, yaml_parameterization=None, family=None, *, filename=None):
    sd = state_dict or {}
    meta = _metadata_map(metadata)
    model_type = getattr(unet_model, 'model_type', None)

    meta_pred = None
    explicit_prediction = False
    for key in ('modelspec.prediction_type', 'modelspec.predict_key', 'prediction_type', 'parameterization', 'ss_v_parameterization'):
        parsed = _parse_meta_prediction(key, meta.get(key))
        if parsed is None:
            continue
        meta_pred = parsed
        if parsed != 'eps' or not key.startswith('modelspec.'):
            explicit_prediction = True
            break

    meta_ztsnr = False
    ztsnr_from_meta = False
    for key in ('ss_zero_terminal_snr', 'zero_terminal_snr', 'ztsnr'):
        if key in meta:
            parsed = _parse_meta_bool(meta[key])
            if parsed is True:
                meta_ztsnr = True
                ztsnr_from_meta = True
                break

    shift = None
    for key in ('ss_discrete_flow_shift', 'flow_shift', 'discrete_flow_shift', 'modelspec.shift'):
        if key in meta:
            parsed = _parse_meta_float(meta[key])
            if parsed is not None and parsed > 0:
                shift = parsed
                break

    if yaml_parameterization in ('v', 'flow', 'eps'):
        prediction = yaml_parameterization
        source = 'yaml'
    elif 'v_pred' in sd:
        prediction = 'v'
        source = 'state_dict'
    elif model_type in _V_PRED_MODEL_TYPES:
        prediction = 'v'
        source = 'model_type'
    elif model_type in _FLOW_MODEL_TYPES:
        prediction = 'flow'
        source = 'model_type'
    elif meta_pred is not None:
        prediction = meta_pred
        source = 'metadata'
    elif 'ztsnr' in sd:
        prediction = 'eps'
        source = 'state_dict'
    elif ztsnr_from_meta or shift is not None:
        prediction = 'eps'
        source = 'metadata'
    else:
        prediction = 'eps'
        source = 'model_type'

    ztsnr = bool(('ztsnr' in sd) or meta_ztsnr)
    is_classic = family is None or getattr(family, 'sampling_mode', 'a1111') != 'native'
    channels = _sdxl_channels(sd) if is_classic else None
    if channels:
        if (prediction == 'eps' and yaml_parameterization is None and not ztsnr
                and not explicit_prediction and model_type in (None, ModelType.EPS)
                and not any(k in sd for k in ('edm_mean', 'edm_std', 'edm_vpred.sigma_max'))):
            hint = _sdxl_flow_source(channels, meta, filename)
            if hint:
                prediction, source = 'flow', hint
        if prediction == 'flow' and shift is None:
            shift = 4.5 if channels == 32 else 3.0
    advanced_needed = bool(is_classic and (prediction in ('v', 'flow') or ztsnr))
    return {
        'prediction': prediction,
        'ztsnr': ztsnr,
        'shift': shift,
        'source': source,
        'advanced_needed': advanced_needed,
    }


def check_quant_formats(sd, metadata, filename):
    formats = {json.loads(t.cpu().numpy().tobytes()).get('format') for k, t in sd.items() if k.endswith('.comfy_quant')}
    if metadata and '_quantization_metadata' in metadata:
        formats.update(conf.get('format') for conf in json.loads(metadata['_quantization_metadata']).get('layers', {}).values())
    unknown = sorted(str(f) for f in formats if f not in QUANT_ALGOS)
    if unknown:
        raise RuntimeError(f'{filename} uses quantization formats this backend does not support: {", ".join(unknown)} (supported: {", ".join(QUANT_ALGOS)})')


def quant_modes(module, load_device):
    from modules_forge import sdnq_quant
    formats = sorted({
        m.quant_format for m in module.modules()
        if getattr(m, 'quant_format', None) and m.quant_format != sdnq_quant.OPTION_NAME
    })
    disabled = get_disabled_quant_formats(load_device) if formats else set()
    modes = {f: 'emulated' if f in disabled else 'native' for f in formats}
    sdnq_info = sdnq_quant.format_quant_mode(module)
    if sdnq_info is not None:
        modes[sdnq_info[0]] = sdnq_info[1]
    if getattr(module, 'gguf_type', None):
        modes[f'gguf {module.gguf_type}'] = 'emulated'
    return modes


def role_weights(module, dtype, load_device):
    # dtype None: a part without parameters, its text keeps only the quantized formats
    return ' '.join(([] if dtype is None else [str(dtype).removeprefix('torch.')]) + [f'{f} {mode}' for f, mode in quant_modes(module, load_device).items()])


def module_dtype(module):
    counts = collections.Counter(p.dtype for p in module.parameters() if not (hasattr(p, 'tensor_type') and p.dtype == torch.uint8))
    return counts.most_common(1)[0][0] if counts else None


def weights_info(model, selected, load_device, roles=None):
    modes = quant_modes(model.diffusion_model, load_device)
    dtype = str(model.get_dtype()).removeprefix('torch.')
    shown = selected != 'Automatic' or modes or dtype not in ('float16', 'bfloat16', 'float32')
    text = ', '.join([dtype] + [f'{f} {mode}' for f, mode in modes.items()]) if shown else None
    if roles:
        text = ', '.join(f'{name} {weights}' for name, weights in roles.items())
    return {'quant_config': model.model_config.quant_config, 'dtype': dtype, 'formats': modes, 'selected': selected, 'text': text, 'roles': roles}


def native_roles(family, forge_objects, load_device):
    unet, clip = forge_objects.unet, forge_objects.clip
    roles = {'DiT' if family.arch == 'dit' else 'UNet': role_weights(unet.model.diffusion_model, unet.model.get_dtype(), load_device)}
    if clip is not None:
        # HiDream-O1's text encoder only tokenizes, the diffusion model encodes: no parameters and no role in the text
        weights = role_weights(clip.cond_stage_model, module_dtype(clip.cond_stage_model), clip.patcher.load_device)
        if weights:
            roles['TE'] = weights
    for name, vae in (('VAE', forge_objects.vae), ('audio VAE', getattr(forge_objects, 'audio_vae', None))):
        if vae is not None:
            roles[name] = role_weights(vae.first_stage_model, vae.vae_dtype, vae.device)
    return roles


@functools.cache
def sage_unavailable_notice():
    print("Sage attention requested but the sageattention package is not available, using the default attention")


@functools.cache
def ck_unavailable_notice():
    print("Comfy Kitchen attention requested but comfy_kitchen INT8 attention is not available on this device, using the default attention")


def override_ignored(unet):
    import comfy.supported_models
    # their attention does not take transformer_options, so the override would never run and only turn off CUDA graphs under compile
    return isinstance(unet.model.model_config, (comfy.supported_models.PixArtAlpha, comfy.supported_models.HunyuanDiT, comfy.supported_models.ErnieImage))


def guarded_kernel(unet, name, function):
    # on a native family xformers, flash and ck fall back to pytorch attention when the kernel raises (ltx first-last-frame with --xformers)
    if name not in ("xformers", "flash", "ck") or families.sampling_mode(unet.model.model_config) != 'native':
        return None
    import comfy.ldm.modules.attention as comfy_attention
    return attention_kernel.guarded_attention(name, function, comfy_attention.attention_pytorch)


def guard_backend_kernel(unet):
    if "optimized_attention_override" in unet.model_options.get("transformer_options", {}) or override_ignored(unet):
        return
    import comfy.ldm.modules.attention as comfy_attention
    name = unet.attention_kernel
    if name == "ck" and getattr(getattr(unet, "load_device", None), "type", None) == "cpu":
        unet.set_model_optimized_attention(comfy_attention.attention_pytorch)
        unet.attention_kernel = "pytorch"
        return
    guarded = guarded_kernel(unet, name, attention_kernel.backend_function(name))
    # layers whose checkpoint picks their attention (comfy_kitchen int8 or sol) keep it, an override would win over it
    if guarded is not None and not any(isinstance(m, comfy_attention.ComfyAttention) and m.function is not None for m in unet.model.diffusion_model.modules()):
        unet.set_model_optimized_attention(guarded)


def apply_attention_override(unet):
    from modules_forge import vae_nan
    vae_nan.sync_upcast_attn()
    # per model, so the VAE and the text encoders keep the default attention
    if getattr(getattr(unet, "model", None), "model_config", None) is None:
        return
    if "optimized_attention_override" in unet.model_options.get("transformer_options", {}):
        return
    unet.attention_kernel = attention_kernel.global_name()
    selected = attention_kernel.option()
    flags = "sage3" if args.use_sage_attention3 else "sage" if args.use_sage_attention else "ck" if args.use_ck_attention else None
    requested = flags if selected == "Automatic" else selected
    if requested is None:
        return guard_backend_kernel(unet)
    if override_ignored(unet):
        print(f"Attention kernel {requested} does not reach the attention of {type(unet.model.model_config).__name__}, using the default attention")
        return
    if selected != "Automatic":
        function = attention_kernel.resolve(selected, unet.load_device)
        if function is not None:
            unet.set_model_optimized_attention(guarded_kernel(unet, selected, function) or function)
            unet.attention_kernel = selected
            return
        attention_kernel.unavailable_notice(selected)
        if flags is None:
            return guard_backend_kernel(unet)
    if args.use_sage_attention3:
        from modules_forge import attention_sage3
        sage3 = attention_sage3.function(unet.load_device)
        if sage3 is not None:
            unet.set_model_optimized_attention(sage3)
            unet.attention_kernel = "sage3"
    elif args.use_sage_attention:
        from modules_forge import attention_sage
        if attention_sage.available():
            attention_sage.register()
            unet.set_model_optimized_attention(attention_sage.attention_sage_reforge)
            unet.attention_kernel = "sage"
        else:
            sage_unavailable_notice()
    elif args.use_ck_attention:
        ck = attention_kernel.resolve("ck", unet.load_device)
        if ck is not None:
            unet.set_model_optimized_attention(guarded_kernel(unet, "ck", ck) or ck)
            unet.attention_kernel = "ck"
        else:
            ck_unavailable_notice()
    guard_backend_kernel(unet)


def native_model(timer, checkpoint_info, forge_objects, selected_dtype, load_device, state_dict=None, metadata=None):
    unet = forge_objects.unet
    family = families.describe(unet.model.model_config, model=unet.model, clip=forge_objects.clip)
    for module in (unet.model, getattr(forge_objects.clip, 'cond_stage_model', None), getattr(forge_objects.vae, 'first_stage_model', None)):
        if module is not None:
            module.requires_grad_(False)
    apply_attention_override(unet)
    sd_model = forge_model.NativeModel(family, forge_objects)
    sd_model.sd_model_hash = checkpoint_info.calculate_shorthash()
    sd_model.sd_model_checkpoint = checkpoint_info.filename
    sd_model.sd_checkpoint_info = checkpoint_info
    sd_model.weights_info = weights_info(unet.model, selected_dtype, load_device, native_roles(family, forge_objects, load_device))
    sd_model.attention_kernel = getattr(unet, 'attention_kernel', None)
    effective_meta = metadata if metadata is not None else getattr(checkpoint_info, 'metadata', None)
    if forge_objects.vae is not None and getattr(forge_objects.vae, '_vae_source_file', None) is None:
        from modules import sd_vae
        sd_vae.tag_vae_source(forge_objects.vae, source_file=checkpoint_info.filename, metadata=effective_meta)
        sd_vae.apply_vae_reflective_padding(forge_objects.vae)
    sd_model.sampling_info = detect_sampling_info(state_dict, effective_meta, unet_model=unet.model, family=family)
    print(f"Weights format: {sd_model.weights_info['text']}")
    timer.record("forge native model")
    return sd_model


def _load_checkpoint_clip_sdnq(sd, metadata, te_model_options=None, filename="", disable_dynamic=False):
    import comfy.model_detection
    import comfy.sd
    from modules_forge import sdnq_ops, sdnq_quant

    diffusion_model_prefix = comfy.model_detection.unet_prefix_from_state_dict(sd)
    model_config = comfy.model_detection.model_config_from_unet(sd, diffusion_model_prefix, metadata=metadata)
    if model_config is None:
        return None
    clip_target = model_config.clip_target(state_dict=sd)
    if clip_target is None:
        return None
    clip_sd = model_config.process_clip_state_dict(sd)
    if len(clip_sd) == 0:
        return None
    vision_roles = role_loader.checkpoint_vision_roles(sd)
    te_opts = dict(te_model_options or {})
    te_opts.pop("sdnq", None)
    te_load_dev = te_opts.get("load_device") or model_management.text_encoder_device()
    if sdnq_quant.resolve_option(clip_sd, metadata, te_load_dev, filename, role="text_encoder"):
        clip_sd = sdnq_quant.quantize_state_dict(clip_sd, metadata, te_load_dev, filename=filename, role="text_encoder")
        te_opts["custom_operations"] = sdnq_ops.make_sdnq_ops(
            sdnq_quant.get_config("text_encoder", te_load_dev),
            base_ops=te_opts.get("custom_operations"),
        )
    parameters = comfy.utils.calculate_parameters(clip_sd)
    tokenizer_data = {**clip_sd, **{k: v for k, v in (metadata or {}).items() if k.endswith("_tokenizer_json")}}
    clip = comfy.sd.CLIP(
        clip_target,
        embedding_directory=cmd_opts.embeddings_dir,
        tokenizer_data=tokenizer_data,
        parameters=parameters,
        state_dict=clip_sd,
        model_options=te_opts,
        disable_dynamic=disable_dynamic,
    )
    role_loader.mark_checkpoint_vision(clip, vision_roles)
    return clip


def _set_classic_sampling(base, prediction, shift):
    """Apply the same schedule on first load and on a non-dynamic delegate."""
    if prediction == 'flow':
        sampling = model_sampling(base.model_config, ModelType.FLOW)
        if shift is not None:
            sampling.set_parameters(shift=shift, multiplier=sampling.multiplier)
        base.model_sampling = sampling
        base.model_type = ModelType.FLOW
    elif prediction is True:  # Existing cached patchers use True for v-prediction.
        base.model_sampling = model_sampling(base.model_config, ModelType.V_PREDICTION)
    elif prediction == 'eps' and base.model_type == ModelType.V_PREDICTION:
        # A YAML override can explicitly select EPS for a file marked v_pred.
        base.model_sampling = model_sampling(base.model_config, ModelType.EPS)
        base.model_type = ModelType.EPS


def _reload_checkpoint_unet(filename, model_options, v_prediction=False, disable_dynamic=False, *, flow_shift=None):
    import comfy.model_detection
    from modules import model_dirs
    from modules_forge import int8_convrot, sdnq_ops, sdnq_quant, vae_nan
    model_dirs.ensure_file_volume_available(filename, label="checkpoint", fresh=True)
    vae_nan.sync_disable_mmap()
    opts = dict(model_options)
    want_int8_convrot = bool(opts.pop("int8_convrot", False))
    want_sdnq = bool(opts.pop("sdnq", False))
    with torch.inference_mode(False), torch.no_grad(), _comfy.cuda_device_context(opts["load_device"]), comfy_load_overrides(
        fp8_fast=bool(opts.get("fp8_optimizations", False)),
        te_dtype_opt=text_encoder_dtype_option(),
        vae_dtype_opt=vae_dtype_option(),
    ):
        sd, metadata = comfy.utils.load_torch_file(filename, return_metadata=True)
        sd = _comfy.convert_checkpoint(sd)
        if want_int8_convrot:
            sd = int8_convrot.quantize_state_dict(sd, metadata, opts["load_device"], filename=filename)
        elif want_sdnq:
            unet_prefix = comfy.model_detection.unet_prefix_from_state_dict(sd)
            if unet_prefix and not any(k.startswith(unet_prefix) for k in sd):
                unet_prefix = ""
            sd = sdnq_quant.quantize_state_dict(
                sd, metadata, opts["load_device"], filename=filename, role="diffusion", unet_prefix=unet_prefix
            )
            opts["custom_operations"] = sdnq_ops.make_sdnq_ops(sdnq_quant.get_config("diffusion", opts["load_device"]))
        out = _comfy.load_state_dict_guess_config(
            sd,
            output_model=True,
            output_vae=False,
            output_clip=False,
            output_clipvision=False,
            embedding_directory=cmd_opts.embeddings_dir,
            model_options=opts,
            metadata=metadata,
            disable_dynamic=disable_dynamic,
        )
        if out is None or out[0] is None:
            raise RuntimeError(f"Could not reload checkpoint UNet from {filename}")
        out[0].model.requires_grad_(False)
        if disable_dynamic:
            cast_to_archived_model_dtypes(out[0].model)
            out[0].size = 0
            out[0].model_size()
        _set_classic_sampling(out[0].model, v_prediction, flow_shift)
        return out[0]


def _load_checkpoint_parts(sd, **kwargs):
    roles = role_loader.checkpoint_vision_roles(sd) if kwargs.get("output_clip") else None
    out = _comfy.load_state_dict_guess_config(sd, **kwargs)
    if roles is not None and out is not None and out[1] is not None:
        role_loader.mark_checkpoint_vision(out[1], roles)
    return out


def _reload_checkpoint_clip(filename, te_model_options=None, disable_dynamic=False):
    from modules import model_dirs
    from modules_forge import vae_nan
    model_dirs.ensure_file_volume_available(filename, label="checkpoint", fresh=True)
    vae_nan.sync_disable_mmap()
    te_opts = dict(te_model_options or {})
    want_te_sdnq = bool(te_opts.pop("sdnq", False))
    with torch.inference_mode(False), torch.no_grad(), comfy_load_overrides(
        te_dtype_opt=text_encoder_dtype_option(),
        vae_dtype_opt=vae_dtype_option(),
    ):
        sd, metadata = comfy.utils.load_torch_file(filename, return_metadata=True)
        sd = _comfy.convert_checkpoint(sd)
        if want_te_sdnq:
            clip = _load_checkpoint_clip_sdnq(sd, metadata, te_opts, filename=filename, disable_dynamic=disable_dynamic)
            if clip is None:
                raise RuntimeError(f"Could not reload checkpoint text encoder from {filename}")
            if getattr(clip, "cond_stage_model", None) is not None:
                clip.cond_stage_model.requires_grad_(False)
            return clip.patcher
        out = _load_checkpoint_parts(
            sd,
            output_model=False,
            output_vae=False,
            output_clip=True,
            output_clipvision=False,
            embedding_directory=cmd_opts.embeddings_dir,
            te_model_options=te_opts,
            metadata=metadata,
            disable_dynamic=disable_dynamic,
        )
        if out is None or out[1] is None:
            raise RuntimeError(f"Could not reload checkpoint text encoder from {filename}")
        if getattr(out[1], "cond_stage_model", None) is not None:
            out[1].cond_stage_model.requires_grad_(False)
        return out[1].patcher


def _reload_checkpoint_vae(filename, vae_device=None, disable_dynamic=False):
    from modules import model_dirs, sd_vae
    from modules_forge import vae_nan
    model_dirs.ensure_file_volume_available(filename, label="checkpoint", fresh=True)
    vae_nan.sync_disable_mmap()
    opts = {"load_device": vae_device} if vae_device is not None else {}
    with torch.inference_mode(False), torch.no_grad(), comfy_load_overrides(
        te_dtype_opt=text_encoder_dtype_option(),
        vae_dtype_opt=effective_vae_dtype_option(vae_device),
    ):
        sd, metadata = comfy.utils.load_torch_file(filename, return_metadata=True)
        sd = _comfy.convert_checkpoint(sd)
        out = _comfy.load_state_dict_guess_config(
            sd,
            output_model=False,
            output_vae=True,
            output_clip=False,
            output_clipvision=False,
            embedding_directory=cmd_opts.embeddings_dir,
            model_options=opts,
            metadata=metadata,
        )
        if out is None or out[2] is None:
            raise RuntimeError(f"Could not reload checkpoint VAE from {filename}")
        if getattr(out[2], "first_stage_model", None) is not None:
            out[2].first_stage_model.requires_grad_(False)
        sd_vae.tag_vae_source(out[2], source_file=filename, metadata=metadata)
        sd_vae.apply_vae_reflective_padding(out[2])
        return out[2].patcher


def rebuild_classic_clip_wrappers(sd_model):
    """Wrap sd_model.forge_objects.clip into sd_model.cond_stage_model and .conditioner."""
    forge_objects = getattr(sd_model, "forge_objects", None)
    clip = getattr(forge_objects, "clip", None)
    if clip is None:
        return None
    texts = getattr(sd_model, "_classic_texts", None)
    sizes = getattr(sd_model, "_classic_sizes", None)
    if texts is None:
        family = families.describe(forge_objects.unet.model.model_config)
        texts, sizes = family.texts, family.sizes
    embedders = [wrap_clip(clip, *text) for text in texts]
    if sizes:
        conditioner = Conditioner(embedders + [SizeEmbedder(key, 256) for key in sizes])
        sd_model.conditioner = conditioner
        sd_model.cond_stage_model = embedders[0] if len(embedders) == 1 else conditioner
    else:
        sd_model.conditioner = None
        sd_model.cond_stage_model = embedders[0]
    sd_model.clip = sd_model.cond_stage_model
    return sd_model.cond_stage_model


def load_checkpoint(sd, metadata, model_options, output_clip, compile_at_load, te_model_options=None, vae_device=None, filename=""):
    import comfy.model_detection
    from modules_forge import int8_convrot, multigpu, sdnq_ops, sdnq_quant
    opts = dict(model_options)
    want_int8_convrot = bool(opts.pop("int8_convrot", False))
    want_sdnq = bool(opts.pop("sdnq", False))
    te_opts = dict(te_model_options or {})
    want_te_sdnq = bool(te_opts.pop("sdnq", False))
    unet_load_dev = opts.get("load_device")
    orig_sd = sd
    if want_int8_convrot:
        sd = int8_convrot.quantize_state_dict(sd, metadata, unet_load_dev, filename=filename)
    elif want_sdnq:
        unet_prefix = comfy.model_detection.unet_prefix_from_state_dict(sd)
        if unet_prefix and not any(k.startswith(unet_prefix) for k in sd):
            unet_prefix = ""
        sd = sdnq_quant.quantize_state_dict(
            sd, metadata, unet_load_dev, filename=filename, role="diffusion", unet_prefix=unet_prefix
        )
        opts["custom_operations"] = sdnq_ops.make_sdnq_ops(sdnq_quant.get_config("diffusion", unet_load_dev))
    has_gpu = multigpu.has_gpu()
    is_cpu = has_gpu and getattr(unet_load_dev, "type", None) == "cpu"
    te_is_cpu = has_gpu and getattr(te_opts.get("load_device"), "type", None) == "cpu"
    want_classic_unet = bool(multigpu.wants_classic_patcher("diffusion"))
    want_classic_te = bool(multigpu.wants_classic_patcher("text_encoder"))
    separate_vae = has_gpu and (
        (vae_device is not None and vae_device != unet_load_dev)
        or (vae_device is None and unet_load_dev is not None and unet_load_dev != model_management.get_torch_device())
    )
    load_clip_via_sdnq = bool(output_clip and want_te_sdnq)
    parts = dict(
        output_vae=True,
        output_clip=bool(output_clip and not load_clip_via_sdnq),
        output_clipvision=True,
        embedding_directory=cmd_opts.embeddings_dir,
        model_options=opts,
        te_model_options=te_opts,
        metadata=metadata,
    )
    if not (compile_at_load or is_cpu or separate_vae or want_classic_unet or want_classic_te):
        res = _load_checkpoint_parts(sd, output_model=True, **parts)
        if load_clip_via_sdnq and res is not None:
            clip = _load_checkpoint_clip_sdnq(orig_sd, metadata, te_opts, filename=filename, disable_dynamic=te_is_cpu)
            return (res[0], clip, res[2], res[3])
        return res
    # torch.compile, CPU UNet, or MultiGPU PP/TP sharding need classic weights on the UNet while keeping TE/VAE independent,
    # and a separate VAE device needs load_state_dict_guess_config called without model_options["load_device"]=unet_device.
    force_classic_unet = bool(compile_at_load or is_cpu or want_classic_unet)
    with torch.inference_mode(False):
        model = _comfy.load_state_dict_guess_config(
            dict(sd),
            output_model=True,
            output_vae=False,
            output_clip=False,
            output_clipvision=False,
            embedding_directory=cmd_opts.embeddings_dir,
            model_options=opts,
            metadata=metadata,
            disable_dynamic=force_classic_unet,
        )
        if force_classic_unet and model is not None and getattr(model[0], "model", None) is not None:
            if hasattr(model[0].model, "requires_grad_"):
                model[0].model.requires_grad_(False)
            cast_to_archived_model_dtypes(model[0].model)
            if hasattr(model[0], "model_size"):
                model[0].size = 0
                model[0].model_size()
    # a file that is not a checkpoint comes back as a diffusion model with an empty VAE
    if model is None or model[2] is not None:
        return model
    rest_opts = {"load_device": vae_device} if vae_device is not None else {}
    rest_parts = dict(
        output_vae=True,
        output_clip=bool(output_clip and not load_clip_via_sdnq),
        output_clipvision=True,
        embedding_directory=cmd_opts.embeddings_dir,
        model_options=rest_opts,
        te_model_options=te_opts,
        metadata=metadata,
    )
    if want_classic_te:
        rest_parts["disable_dynamic"] = True
    rest = _load_checkpoint_parts(orig_sd, output_model=False, **rest_parts)
    if load_clip_via_sdnq and rest is not None:
        clip = _load_checkpoint_clip_sdnq(orig_sd, metadata, te_opts, filename=filename, disable_dynamic=bool(te_is_cpu or want_classic_te))
        return (model[0], clip, rest[2], rest[3])
    return (model[0],) + tuple(rest[1:])


def _sdnq_attn_load_settings():
    if attention_kernel.option() != 'sdnq':
        return {}
    from modules import shared
    return {
        'sdnq_attn_dtype': getattr(shared.opts, 'sdnq_attn_dtype', 'int8'),
        'sdnq_attn_smooth_k': getattr(shared.opts, 'sdnq_attn_smooth_k', True),
        'sdnq_attn_hadamard': getattr(shared.opts, 'sdnq_attn_hadamard', False),
    }


@torch.no_grad()
def load_model_for_a1111(timer, checkpoint_info=None, state_dict=None, metadata=None):
    from modules_forge import vae_nan
    vae_nan.sync_disable_mmap()
    family = role_loader.native_diffusion_model(checkpoint_info.filename)
    if family is None or 'anima_qwen35' not in (getattr(family, 'recipes', None) or ()):
        from modules_forge import anima38b
        anima38b.clear_cache()
    if family is not None:
        from modules import sd_text_encoder, shared
        from modules_forge import multigpu
        selected_dtype = unet_dtype_option()
        with comfy_load_overrides(fp8_fast=(selected_dtype == 'fp8_e4m3fn_fast')):
            parts = role_loader.load_roles(checkpoint_info, family, state_dict, metadata, selected_dtype)
        timer.record("forge load by role")
        encoder = parts['text_encoder']
        sd_text_encoder.current_text_encoder_option, sd_text_encoder.current_text_encoder = encoder.option, encoder
        forge_objects = ForgeSD(UnetPatcher.from_model_patcher(parts['diffusion_model']), encoder.clip_model, parts['vae'], None)
        forge_objects.audio_vae = parts.get('audio_vae')
        forge_objects.latent_upscaler = parts.get('latent_upscaler')
        forge_objects.clip_vision = parts.get('clip_vision')
        forge_objects.audio_encoder = parts.get('audio_encoder')
        forge_objects._te_fallback_notice = parts.get('te_fallback_notice')
        forge_objects._vae_fallback_notice = parts.get('vae_fallback_notice')
        sd_model = native_model(timer, checkpoint_info, forge_objects, selected_dtype, parts['diffusion_model'].load_device)
        sd_model.sampling_info = detect_sampling_info(
            state_dict,
            metadata if metadata is not None else getattr(checkpoint_info, 'metadata', None),
            unet_model=forge_objects.unet.model,
            family=getattr(sd_model, 'family', family),
        )
        sd_model._separate_te_loaded = True
        sd_model.vae_rejected = parts.get('vae_rejected')
        from modules_forge import sdnq_quant
        sd_model.load_settings = {
            'sd_unet_dtype': selected_dtype,
            'sd_text_encoder': encoder.option.label,
            'sd_text_encoder_dtype': text_encoder_dtype_option(),
            'sd_vae_dtype': vae_dtype_option(),
            'attention_kernel': attention_kernel.option(),
            **multigpu.load_settings(),
            **torch_compile.load_settings(sd_model),
            **sdnq_quant.load_settings(),
            **_sdnq_attn_load_settings(),
        }
        return sd_model
    for key, name in UNSUPPORTED.items():
        if key in state_dict:
            raise RuntimeError(f'{name} checkpoints are not supported')
    yaml_parameterization = find_parameterization(checkpoint_info)
    # Comfy may consume the state dict during loading. Retain only the detection
    # keys and their shapes, never additional references to the weights.
    sampling_header = {k: {'shape': getattr(state_dict[k], 'shape', ())} for k in _SAMPLING_MARKERS if k in state_dict}
    timer.record("forge solving config")
    
    timer.record("forge instantiate config")
    
    # Check if we should skip loading the checkpoint's CLIP to save memory
    should_skip_clip = False
    try:
        from modules import sd_text_encoder, shared
        text_encoder_option = getattr(shared.opts, 'sd_text_encoder', 'Automatic')
        
        # If we're in Automatic mode and there's a matching separate TE under text_encoder roots, skip loading checkpoint CLIP
        if text_encoder_option == 'Automatic' and checkpoint_info:
            matching_options = sd_text_encoder.matching_automatic_te_options(checkpoint_info)
            if matching_options:
                should_skip_clip = True
                print(f"Skipping checkpoint CLIP loading - will use separate TE: {matching_options[0].label}")
        # If explicitly set to use a separate TE, also skip
        elif text_encoder_option != 'None' and text_encoder_option != 'Automatic':
            separate_option = sd_text_encoder.get_text_encoder_option(text_encoder_option)
            if separate_option and family_ui.text_encoder_fits(separate_option):
                should_skip_clip = True
                print(f"Skipping checkpoint CLIP loading - will use separate TE: {text_encoder_option}")
    except Exception as e:
        print(f"Warning: Error checking text encoder options: {e}")
        should_skip_clip = False
    
    from modules_forge import multigpu
    multigpu.sync_thread_device()
    sd = _comfy.convert_checkpoint(state_dict)
    check_quant_formats(sd, metadata, checkpoint_info.filename)
    load_device = multigpu.resolve_unet_device()
    te_device = multigpu.resolve_text_encoder_device()
    vae_device = multigpu.resolve_vae_device()
    offload_device = load_device if getattr(load_device, 'type', None) == 'cpu' else model_management.unet_offload_device()
    model_options = {"load_device": load_device, "offload_device": offload_device}
    te_model_options = {}
    if te_device is not None:
        te_model_options["load_device"] = te_device
        if getattr(te_device, 'type', None) == 'cpu':
            te_model_options["offload_device"] = te_device
    selected_dtype = unet_dtype_option()
    from modules_forge import int8_convrot, sdnq_quant
    if selected_dtype == int8_convrot.OPTION_NAME:
        if int8_convrot.resolve_option(sd, metadata, load_device, checkpoint_info.filename):
            model_options["int8_convrot"] = True
    elif selected_dtype == sdnq_quant.OPTION_NAME:
        if sdnq_quant.resolve_option(sd, metadata, load_device, checkpoint_info.filename, role="diffusion"):
            model_options["sdnq"] = True
    else:
        dtype = role_loader.unet_dtype(selected_dtype, sd, metadata, checkpoint_info.filename)
        if dtype is not None:
            model_options["dtype"] = dtype
            if selected_dtype == 'fp8_e4m3fn_fast':
                model_options["fp8_optimizations"] = True
    if text_encoder_dtype_option() == sdnq_quant.OPTION_NAME:
        te_model_options["sdnq"] = True
    compile_at_load = torch_compile.wanted(None, args)
    with _comfy.cuda_device_context(load_device), comfy_load_overrides(
        fp8_fast=bool(model_options.get("fp8_optimizations", False)),
        te_dtype_opt=text_encoder_dtype_option(),
        vae_dtype_opt=effective_vae_dtype_option(vae_device),
    ):
        try:
            # Skip CLIP loading if we'll replace it anyway
            if not te_model_options and vae_device is None:
                out = load_checkpoint(sd, metadata, model_options, not should_skip_clip, compile_at_load)
            else:
                out = load_checkpoint(
                    sd,
                    metadata,
                    model_options,
                    not should_skip_clip,
                    compile_at_load,
                    te_model_options=te_model_options,
                    vae_device=vae_device,
                )
        except (KeyError, ValueError) as e:
            raise RuntimeError(f'Could not load the weights of {checkpoint_info.filename}: {type(e).__name__}: {e}') from e
    if out is None or out[0] is None or out[0].model.model_config is None:
        raise RuntimeError(f'Could not detect a supported model in {checkpoint_info.filename}{model_detection_error_hint(checkpoint_info.filename, state_dict)}')
    unet = UnetPatcher.from_model_patcher(out[0])
    # only a UNet built for compile has ordinary weights, one loaded eager during a generation has inference weights
    torch_compile.mark(unet, compile_at_load and not unet.is_dynamic())
    if any(loaded.model is out[0] for loaded in model_management.current_loaded_models):
        model_management.load_models_gpu([unet], force_full_load=True)
    apply_attention_override(unet)
    if load_device != model_management.get_torch_device():
        multigpu.force_supported_compute_dtype(unet, load_device)
    unet.cached_patcher_init = (_reload_checkpoint_unet, (checkpoint_info.filename, dict(model_options), False))
    if out[1] is not None and getattr(out[1], 'patcher', None) is not None and getattr(out[1].patcher, 'cached_patcher_init', None) is None:
        out[1].patcher.cached_patcher_init = (_reload_checkpoint_clip, (checkpoint_info.filename, dict(te_model_options)))
    if out[2] is not None and getattr(out[2], 'patcher', None) is not None and getattr(out[2].patcher, 'cached_patcher_init', None) is None:
        out[2].patcher.cached_patcher_init = (_reload_checkpoint_vae, (checkpoint_info.filename, vae_device))
    clip_out = multigpu.apply_te_sharding(out[1]) if out[1] is not None else out[1]
    forge_objects = ForgeSD(unet, clip_out, out[2], out[3])
    
    family = families.describe(forge_objects.unet.model.model_config)
    if family.sampling_mode == 'native':
        forge_objects = maybe_override_text_encoder(forge_objects, checkpoint_info, family)
        sd_model = native_model(timer, checkpoint_info, forge_objects, selected_dtype, load_device)
        sd_model.sampling_info = detect_sampling_info(
            state_dict,
            metadata if metadata is not None else getattr(checkpoint_info, 'metadata', None),
            unet_model=forge_objects.unet.model,
            family=getattr(sd_model, 'family', family),
        )
        # the text encoder loaded above is the one the model encodes with, apply_text_encoder must not unload it
        if hasattr(forge_objects, '_separate_te_loaded'):
            sd_model._separate_te_loaded = True
        sd_model._te_fallback_notice = getattr(forge_objects, '_te_fallback_notice', None)
        return sd_model
    texts, sizes = family.texts, family.sizes
    sampling_info = detect_sampling_info(
        sampling_header,
        metadata,
        unet_model=forge_objects.unet.model,
        yaml_parameterization=yaml_parameterization,
        family=family,
        filename=checkpoint_info.filename,
    )
    parameterization = sampling_info['prediction']
    forge_objects = maybe_override_text_encoder(forge_objects, checkpoint_info)
    if forge_objects.clip is None:
        raise RuntimeError(f'No text encoder for {checkpoint_info.filename}: the checkpoint has no CLIP weights and no separate text encoder was loaded')
    missing = [name for name, _, _ in texts if not hasattr(forge_objects.clip.cond_stage_model, name)]
    if missing:
        raise RuntimeError(f'The text encoder does not match the {family.name} model of {checkpoint_info.filename}: it has no {", ".join(missing)}')
    for module in (forge_objects.unet.model, getattr(forge_objects.clip, 'cond_stage_model', None), getattr(forge_objects.vae, 'first_stage_model', None)):
        if module is not None:
            module.requires_grad_(False)
    if sizes:
        sd_model = forge_model.ForgeModel()
    else:
        sd_model = forge_model.make_ldm_model(parameterization, forge_objects.unet.model.diffusion_model.in_channels)
    sd_model.first_stage_model = getattr(forge_objects.vae, 'first_stage_model', None)
    sd_model.model.diffusion_model = forge_objects.unet.model.diffusion_model
    sd_model.forge_objects = forge_objects
    prediction = True if parameterization == 'v' else parameterization
    if prediction != 'eps' or yaml_parameterization == 'eps':
        factory = _reload_checkpoint_unet
        if prediction == 'flow':
            factory = functools.partial(factory, flow_shift=sampling_info['shift'])
        forge_objects.unet.cached_patcher_init = (factory, (checkpoint_info.filename, dict(model_options), prediction))
    sd_model.forge_objects_original = forge_objects.shallow_copy()
    sd_model.forge_objects_after_applying_lora = forge_objects.shallow_copy()
    
    # Transfer the separate TE flag to the sd_model
    if hasattr(forge_objects, '_separate_te_loaded'):
        sd_model._separate_te_loaded = True
    timer.record("forge load real models")
    
    sd_model._classic_texts = texts
    sd_model._classic_sizes = sizes
    rebuild_classic_clip_wrappers(sd_model)
    conditioner = sd_model.conditioner

    timer.record("forge set components")
    sd_model_hash = checkpoint_info.calculate_shorthash()
    timer.record("calculate hash")

    _set_classic_sampling(sd_model.forge_objects.unet.model, prediction, sampling_info['shift'])

    sd_model.ztsnr = sampling_info['ztsnr']
    sd_model.sampling_info = sampling_info
    sd_model.weights_info = weights_info(forge_objects.unet.model, selected_dtype, load_device)
    sd_model.attention_kernel = getattr(forge_objects.unet, 'attention_kernel', None)

    sd_model.is_sd3 = False
    sd_model.latent_channels = forge_objects.unet.model.latent_format.latent_channels
    sd_model.is_sdxl = conditioner is not None
    sd_model.is_sdxl_inpaint = sd_model.is_sdxl and forge_objects.unet.model.diffusion_model.in_channels == 9
    sd_model.is_sd2 = not sd_model.is_sdxl and hasattr(sd_model.cond_stage_model, 'model')
    sd_model.is_sd1 = not sd_model.is_sdxl and not sd_model.is_sd2
    sd_model.is_ssd = sd_model.is_sdxl and 'model.diffusion_model.middle_block.1.transformer_blocks.0.attn1.to_q.weight' not in sd_model.state_dict().keys()
    
    if sd_model.is_sdxl:
        extend_sdxl(sd_model, parameterization)
    
    sd_model.sd_model_hash = sd_model_hash
    sd_model.sd_model_checkpoint = checkpoint_info.filename
    sd_model.sd_checkpoint_info = checkpoint_info

    @torch.inference_mode()
    def patched_decode_first_stage(x):
        from modules import sd_vae
        vae = sd_model.forge_objects.vae
        sd_vae.apply_vae_reflective_padding(vae)
        sample = sd_model.forge_objects.unet.model.model_config.latent_format.process_out(x)
        def _decode():
            if forge_memory.VAE_ALWAYS_TILED:
                return vae.decode_tiled(sample, tile_x=forge_memory.VAE_DECODE_TILE_SIZE_X, tile_y=forge_memory.VAE_DECODE_TILE_SIZE_Y)
            return vae.decode(sample)
        sample = vae_nan.decode_with_nan_fallback(vae, _decode, label="vae")
        sample = sample.movedim(-1, 1) * 2.0 - 1.0
        return sample.to(x)

    @torch.inference_mode()
    def patched_encode_first_stage(x):
        from modules import sd_vae
        sd_vae.apply_vae_reflective_padding(sd_model.forge_objects.vae)
        pixels = x.movedim(1, -1) * 0.5 + 0.5
        if forge_memory.VAE_ALWAYS_TILED:
            sample = sd_model.forge_objects.vae.encode_tiled(pixels, tile_x=forge_memory.VAE_ENCODE_TILE_SIZE_X, tile_y=forge_memory.VAE_ENCODE_TILE_SIZE_Y)
        else:
            sample = sd_model.forge_objects.vae.encode(pixels)
        sample = sd_model.forge_objects.unet.model.model_config.latent_format.process_in(sample)
        return sample.to(x)

    from modules import sd_vae
    if sd_model.forge_objects.vae is not None and getattr(sd_model.forge_objects.vae, "_vae_source_file", None) is None:
        sd_vae.tag_vae_source(sd_model.forge_objects.vae, source_file=checkpoint_info.filename, metadata=metadata)
    sd_vae.apply_vae_reflective_padding(sd_model.forge_objects.vae)
    if vae_dtype_option() != 'Automatic':
        sd_vae.apply_vae_dtype(sd_model)

    sd_model.ema_scope = lambda *args, **kwargs: contextlib.nullcontext()
    sd_model.get_first_stage_encoding = lambda x: x
    sd_model.decode_first_stage = patched_decode_first_stage
    sd_model.encode_first_stage = patched_encode_first_stage
    sd_model.clip = sd_model.cond_stage_model
    sd_model.tiling_enabled = False
    timer.record("forge finalize")
    sd_model.current_lora_hash = str([])
    return sd_model
