import torch
import contextlib
import functools
import os
import json
import collections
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
                    print(f"Notice: sd_text_encoder {text_encoder_option} is a {role_loader.te_model(raw_te)} text encoder, not a CLIP one. Using the checkpoint text encoder instead, the setting keeps its value")
                    return forge_objects
                matching_te = raw_te if raw_te is not None else sd_text_encoder.get_text_encoder_option(text_encoder_option)
                if matching_te and family is not None:
                    try:
                        matching_te = role_loader.text_encoder_option(family, checkpoint_info, fallback=False)
                    except RuntimeError as e:
                        print(f"Notice: {e}. Using the checkpoint text encoder instead, the setting keeps its value")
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
                model_name = checkpoint_info.model_name
                matching_options = [x for x in sd_text_encoder.text_encoder_options if x.model_name == model_name]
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
                selected_option = sd_text_encoder.get_text_encoder_option(text_encoder_option)
                if selected_option is None:
                    raise RuntimeError(f"Text encoder '{text_encoder_option}' not found and checkpoint CLIP was not loaded")
        
        # Store reference to original CLIP for cleanup
        original_clip = forge_objects.clip
        
        # Load the separate text encoder
        print(f"Loading separate text encoder: {selected_option.label}")
        separate_te = selected_option.create_text_encoder(family) if family is not None else selected_option.create_text_encoder()
        separate_te.option = selected_option  # Add option reference
        separate_te._load_clip_from_checkpoint()  # Force load
        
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
                
                # Unload model from VRAM if it has a patcher
                if hasattr(original_clip, 'patcher'):
                    try:
                        # Move model to CPU/offload device
                        original_clip.patcher.unpatch_model()
                        if hasattr(original_clip.patcher, 'model_unload'):
                            original_clip.patcher.model_unload()
                        elif hasattr(original_clip.patcher, 'to'):
                            original_clip.patcher.to('cpu')
                    except Exception as e:
                        print(f"Warning: Error during original CLIP patcher cleanup: {e}")
                
                # Clear the conditional stage model
                if hasattr(original_clip, 'cond_stage_model'):
                    try:
                        if hasattr(original_clip.cond_stage_model, 'to'):
                            original_clip.cond_stage_model.to('cpu')
                        # Clear parameters to free memory
                        for param in original_clip.cond_stage_model.parameters():
                            if hasattr(param, 'data'):
                                param.data = param.data.to('cpu')
                                del param.data
                    except Exception as e:
                        print(f"Warning: Error during original CLIP model cleanup: {e}")
                
                # Clear references
                del original_clip
                
                # Force garbage collection and CUDA cache cleanup
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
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
    'fp8_e5m2': torch.float8_e5m2,
}


def unet_dtype_option():
    from modules import shared
    return getattr(shared.opts, 'sd_unet_dtype', 'Automatic')


def check_quant_formats(sd, metadata, filename):
    formats = {json.loads(t.cpu().numpy().tobytes()).get('format') for k, t in sd.items() if k.endswith('.comfy_quant')}
    if metadata and '_quantization_metadata' in metadata:
        formats.update(conf.get('format') for conf in json.loads(metadata['_quantization_metadata']).get('layers', {}).values())
    unknown = sorted(str(f) for f in formats if f not in QUANT_ALGOS)
    if unknown:
        raise RuntimeError(f'{filename} uses quantization formats this backend does not support: {", ".join(unknown)} (supported: {", ".join(QUANT_ALGOS)})')


def quant_modes(module, load_device):
    formats = sorted({m.quant_format for m in module.modules() if getattr(m, 'quant_format', None)})
    disabled = get_disabled_quant_formats(load_device) if formats else set()
    modes = {f: 'emulated' if f in disabled else 'native' for f in formats}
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


def override_ignored(unet):
    import comfy.supported_models
    # their attention does not take transformer_options, so the override would never run and only turn off CUDA graphs under compile
    return isinstance(unet.model.model_config, (comfy.supported_models.PixArtAlpha, comfy.supported_models.HunyuanDiT, comfy.supported_models.ErnieImage))


def guarded_kernel(unet, name, function):
    # on a native family xformers and flash fall back to pytorch attention when the kernel raises (ltx first-last-frame with --xformers)
    if name not in ("xformers", "flash") or families.sampling_mode(unet.model.model_config) != 'native':
        return None
    import comfy.ldm.modules.attention as comfy_attention
    return attention_kernel.guarded_attention(name, function, comfy_attention.attention_pytorch)


def guard_backend_kernel(unet):
    if "optimized_attention_override" in unet.model_options.get("transformer_options", {}) or override_ignored(unet):
        return
    import comfy.ldm.modules.attention as comfy_attention
    name = unet.attention_kernel
    guarded = guarded_kernel(unet, name, getattr(comfy_attention, f"attention_{name}", None))
    # layers whose checkpoint picks their attention (comfy_kitchen int8 or sol) keep it, an override would win over it
    if guarded is not None and not any(isinstance(m, comfy_attention.ComfyAttention) and m.function is not None for m in unet.model.diffusion_model.modules()):
        unet.set_model_optimized_attention(guarded)


def apply_attention_override(unet):
    # per model, so the VAE and the text encoders keep the default attention
    if "optimized_attention_override" in unet.model_options.get("transformer_options", {}):
        return
    unet.attention_kernel = attention_kernel.global_name()
    selected = attention_kernel.option()
    flags = "sage3" if args.use_sage_attention3 else "sage" if args.use_sage_attention else None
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
    else:
        from modules_forge import attention_sage
        if attention_sage.available():
            attention_sage.register()
            unet.set_model_optimized_attention(attention_sage.attention_sage_reforge)
            unet.attention_kernel = "sage"
        else:
            sage_unavailable_notice()
    guard_backend_kernel(unet)


def native_model(timer, checkpoint_info, forge_objects, selected_dtype, load_device):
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
    print(f"Weights format: {sd_model.weights_info['text']}")
    timer.record("forge native model")
    return sd_model


def _reload_checkpoint_unet(filename, model_options, v_prediction=False, disable_dynamic=False):
    sd, metadata = comfy.utils.load_torch_file(filename, return_metadata=True)
    sd = _comfy.convert_checkpoint(sd)
    opts = dict(model_options)
    with torch.inference_mode(False), torch.no_grad(), _comfy.cuda_device_context(opts["load_device"]):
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
        if v_prediction:
            out[0].model.model_sampling = model_sampling(out[0].model.model_config, ModelType.V_PREDICTION)
        return out[0]


def load_checkpoint(sd, metadata, model_options, output_clip, compile_at_load):
    parts = dict(output_vae=True, output_clip=output_clip, output_clipvision=True, embedding_directory=cmd_opts.embeddings_dir, model_options=model_options, metadata=metadata)
    if not compile_at_load:
        return _comfy.load_state_dict_guess_config(sd, output_model=True, **parts)
    # torch.compile needs a classic UNet with ordinary weights, also when it loads during a generation,
    # the text encoder and the VAE load as they do without compile
    with torch.inference_mode(False):
        model = _comfy.load_state_dict_guess_config(dict(sd), output_model=True, output_vae=False, output_clip=False, output_clipvision=False,
                                                    embedding_directory=cmd_opts.embeddings_dir, model_options=model_options, metadata=metadata, disable_dynamic=True)
        if model is not None and getattr(model[0], "model", None) is not None:
            if hasattr(model[0].model, "requires_grad_"):
                model[0].model.requires_grad_(False)
            cast_to_archived_model_dtypes(model[0].model)
            if hasattr(model[0], "model_size"):
                model[0].size = 0
                model[0].model_size()
    # a file that is not a checkpoint comes back as a diffusion model with an empty VAE
    if model is None or model[2] is not None:
        return model
    rest = _comfy.load_state_dict_guess_config(sd, output_model=False, **parts)
    return (model[0],) + tuple(rest[1:])


@torch.no_grad()
def load_model_for_a1111(timer, checkpoint_info=None, state_dict=None, metadata=None):
    family = role_loader.native_diffusion_model(checkpoint_info.filename)
    if family is not None:
        from modules import sd_text_encoder
        selected_dtype = unet_dtype_option()
        parts = role_loader.load_roles(checkpoint_info, family, state_dict, metadata, selected_dtype)
        timer.record("forge load by role")
        encoder = parts['text_encoder']
        sd_text_encoder.current_text_encoder_option, sd_text_encoder.current_text_encoder = encoder.option, encoder
        forge_objects = ForgeSD(UnetPatcher.from_model_patcher(parts['diffusion_model']), encoder.clip_model, parts['vae'], None)
        forge_objects.audio_vae = parts.get('audio_vae')
        forge_objects.latent_upscaler = parts.get('latent_upscaler')
        forge_objects.clip_vision = parts.get('clip_vision')
        forge_objects.audio_encoder = parts.get('audio_encoder')
        sd_model = native_model(timer, checkpoint_info, forge_objects, selected_dtype, parts['diffusion_model'].load_device)
        sd_model._separate_te_loaded = True
        sd_model.vae_rejected = parts.get('vae_rejected')
        sd_model.load_settings = {'sd_unet_dtype': selected_dtype, 'sd_text_encoder': encoder.option.label, 'attention_kernel': attention_kernel.option(),
                                  **torch_compile.load_settings(sd_model)}
        return sd_model
    for key, name in UNSUPPORTED.items():
        if key in state_dict:
            raise RuntimeError(f'{name} checkpoints are not supported')
    ztsnr = 'ztsnr' in state_dict
    timer.record("forge solving config")
    
    parameterization = find_parameterization(checkpoint_info)
    
    timer.record("forge instantiate config")
    
    # Check if we should skip loading the checkpoint's CLIP to save memory
    should_skip_clip = False
    try:
        from modules import sd_text_encoder, shared
        text_encoder_option = getattr(shared.opts, 'sd_text_encoder', 'Automatic')
        
        # If we're in Automatic mode and there's a matching separate TE, skip loading checkpoint CLIP
        if text_encoder_option == 'Automatic' and checkpoint_info:
            model_name = checkpoint_info.model_name
            matching_options = [x for x in sd_text_encoder.text_encoder_options if x.model_name == model_name]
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
    
    sd = _comfy.convert_checkpoint(state_dict)
    check_quant_formats(sd, metadata, checkpoint_info.filename)
    load_device = model_management.get_torch_device()
    model_options = {"load_device": load_device, "offload_device": model_management.unet_offload_device()}
    selected_dtype = unet_dtype_option()
    dtype = role_loader.unet_dtype(selected_dtype, sd, metadata, checkpoint_info.filename)
    if dtype is not None:
        model_options["dtype"] = dtype
    compile_at_load = torch_compile.wanted(None, args)
    with _comfy.cuda_device_context(load_device):
        try:
            # Skip CLIP loading if we'll replace it anyway
            out = load_checkpoint(sd, metadata, model_options, not should_skip_clip, compile_at_load)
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
    unet.cached_patcher_init = (_reload_checkpoint_unet, (checkpoint_info.filename, dict(model_options), False))
    forge_objects = ForgeSD(unet, out[1], out[2], out[3])
    
    family = families.describe(forge_objects.unet.model.model_config)
    if family.sampling_mode == 'native':
        forge_objects = maybe_override_text_encoder(forge_objects, checkpoint_info, family)
        sd_model = native_model(timer, checkpoint_info, forge_objects, selected_dtype, load_device)
        # the text encoder loaded above is the one the model encodes with, apply_text_encoder must not unload it
        if hasattr(forge_objects, '_separate_te_loaded'):
            sd_model._separate_te_loaded = True
        return sd_model
    texts, sizes = family.texts, family.sizes
    if parameterization is None:
        parameterization = 'v' if not sizes and forge_objects.unet.model.model_type == ModelType.V_PREDICTION else 'eps'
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
    if not sizes and parameterization == 'v':
        forge_objects.unet.cached_patcher_init = (_reload_checkpoint_unet, (checkpoint_info.filename, dict(model_options), True))
    sd_model.forge_objects_original = forge_objects.shallow_copy()
    sd_model.forge_objects_after_applying_lora = forge_objects.shallow_copy()
    
    # Transfer the separate TE flag to the sd_model
    if hasattr(forge_objects, '_separate_te_loaded'):
        sd_model._separate_te_loaded = True
    timer.record("forge load real models")
    
    embedders = [wrap_clip(forge_objects.clip, *text) for text in texts]
    if sizes:
        conditioner = Conditioner(embedders + [SizeEmbedder(key, 256) for key in sizes])
        sd_model.conditioner = conditioner
        sd_model.cond_stage_model = embedders[0] if len(embedders) == 1 else conditioner
    else:
        conditioner = None
        sd_model.cond_stage_model = embedders[0]

    timer.record("forge set components")
    sd_model_hash = checkpoint_info.calculate_shorthash()
    timer.record("calculate hash")

    if getattr(sd_model, 'parameterization', None) == 'v':
        sd_model.forge_objects.unet.model.model_sampling = model_sampling(sd_model.forge_objects.unet.model.model_config, ModelType.V_PREDICTION)
    
    sd_model.ztsnr = ztsnr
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
        sd_vae.apply_vae_reflective_padding(sd_model.forge_objects.vae)
        sample = sd_model.forge_objects.unet.model.model_config.latent_format.process_out(x)
        if forge_memory.VAE_ALWAYS_TILED:
            sample = sd_model.forge_objects.vae.decode_tiled(sample, tile_x=forge_memory.VAE_DECODE_TILE_SIZE_X, tile_y=forge_memory.VAE_DECODE_TILE_SIZE_Y)
        else:
            sample = sd_model.forge_objects.vae.decode(sample)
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
    sd_vae.apply_vae_reflective_padding(sd_model.forge_objects.vae)

    sd_model.ema_scope = lambda *args, **kwargs: contextlib.nullcontext()
    sd_model.get_first_stage_encoding = lambda x: x
    sd_model.decode_first_stage = patched_decode_first_stage
    sd_model.encode_first_stage = patched_encode_first_stage
    sd_model.clip = sd_model.cond_stage_model
    sd_model.tiling_enabled = False
    timer.record("forge finalize")
    sd_model.current_lora_hash = str([])
    return sd_model
