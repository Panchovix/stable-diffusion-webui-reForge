import torch
import contextlib
import os
from ldm_patched.modules import model_management
from ldm_patched.modules import supported_models

import ldm_patched.modules.model_patcher

from modules.sd_models_config import find_parameterization
from modules.shared import cmd_opts
from modules import sd_hijack
from modules.sd_models_xl import extend_sdxl, Conditioner, SizeEmbedder
from modules_forge import _comfy, forge_clip, forge_memory, forge_model
from modules_forge.unet_patcher import UnetPatcher
from ldm_patched.modules.model_base import model_sampling, ModelType, SD3
import types

from modules_forge.args_parser import args


def maybe_override_text_encoder(forge_objects, checkpoint_info):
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
                matching_te = next((x for x in sd_text_encoder.text_encoder_options if x.label == text_encoder_option), None)
                if matching_te:
                    # Check if the selected TE is the same as the checkpoint
                    if checkpoint_info and matching_te.te_info.model_name == checkpoint_info.model_name:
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
            if text_encoder_option == 'Automatic' and checkpoint_info:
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
                selected_option = next((x for x in sd_text_encoder.text_encoder_options if x.label == text_encoder_option), None)
                if selected_option is None:
                    raise RuntimeError(f"Text encoder '{text_encoder_option}' not found and checkpoint CLIP was not loaded")
        
        # Store reference to original CLIP for cleanup
        original_clip = forge_objects.clip
        
        # Load the separate text encoder
        print(f"Loading separate text encoder: {selected_option.label}")
        separate_te = selected_option.create_text_encoder()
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
        print(f"Error loading separate text encoder: {e}")
        return forge_objects  # Fall back to original


class ForgeSD:
    def __init__(self, unet, clip, vae, clipvision):
        self.unet = unet
        self.clip = clip
        self.vae = vae
        self.clipvision = clipvision

    def shallow_copy(self):
        return ForgeSD(
            self.unet,
            self.clip,
            self.vae,
            self.clipvision
        )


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
    'model.diffusion_model.x_embedder.proj.weight': 'SD3 and other DiT',
    'depth_model.model.pretrained.act_postprocess3.0.project.0.bias': 'depth2img',
    'embedder.model.ln_final.weight': 'unCLIP',
    'cond_stage_model.roberta.embeddings.word_embeddings.weight': 'AltDiffusion',
}
TEXT_SD1 = ('clip_l', forge_clip.CLIP_SD_15_L, types.SimpleNamespace(layer='last', layer_idx=None))
TEXT_SD2 = ('clip_h', forge_clip.CLIP_SD_21_H, types.SimpleNamespace(layer='penultimate', layer_idx=1))
TEXT_XL_L = ('clip_l', forge_clip.CLIP_SD_XL_L, types.SimpleNamespace(layer='hidden', layer_idx=11, return_pooled=False))
TEXT_XL_G = ('clip_g', forge_clip.CLIP_SD_XL_G, types.SimpleNamespace(layer='penultimate', layer_idx=1, return_pooled=True))


def model_family(model_config):
    if isinstance(model_config, supported_models.SDXLRefiner):
        return [TEXT_XL_G], ['original_size_as_tuple', 'crop_coords_top_left', 'aesthetic_score']
    if isinstance(model_config, supported_models.SDXL):
        return [TEXT_XL_L, TEXT_XL_G], ['original_size_as_tuple', 'crop_coords_top_left', 'target_size_as_tuple']
    if type(model_config) is supported_models.SD20:
        return [TEXT_SD2], []
    if isinstance(model_config, supported_models.SD15):
        return [TEXT_SD1], []
    raise RuntimeError(f'Unsupported model type: {type(model_config).__name__}')


@torch.no_grad()
def load_model_for_a1111(timer, checkpoint_info=None, state_dict=None, metadata=None):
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
            separate_option = next((x for x in sd_text_encoder.text_encoder_options if x.label == text_encoder_option), None)
            if separate_option:
                should_skip_clip = True
                print(f"Skipping checkpoint CLIP loading - will use separate TE: {text_encoder_option}")
    except Exception as e:
        print(f"Warning: Error checking text encoder options: {e}")
        should_skip_clip = False
    
    sd = _comfy.convert_checkpoint(state_dict)
    load_device = model_management.get_torch_device()
    model_options = {"load_device": load_device, "offload_device": model_management.unet_offload_device()}
    with _comfy.cuda_device_context(load_device):
        out = _comfy.load_state_dict_guess_config(
            sd,
            output_vae=True,
            output_clip=not should_skip_clip,  # Skip CLIP loading if we'll replace it anyway
            output_clipvision=True,
            embedding_directory=cmd_opts.embeddings_dir,
            output_model=True,
            model_options=model_options,
            metadata=metadata
        )
    if out is None or out[0] is None or out[0].model.model_config is None:
        raise RuntimeError(f'Could not detect a supported model in {checkpoint_info.filename}{model_detection_error_hint(checkpoint_info.filename, state_dict)}')
    unet = UnetPatcher.from_model_patcher(out[0])
    if any(loaded.model is out[0] for loaded in model_management.current_loaded_models):
        model_management.load_models_gpu([unet], force_full_load=True)
    if args.use_sage_attention:
        from modules_forge import attention_sage
        if attention_sage.available():
            attention_sage.register()
            unet.set_model_optimized_attention(attention_sage.attention_sage_reforge)
        else:
            print("Sage attention requested but the sageattention package is not available, using the default attention")
    forge_objects = ForgeSD(unet, out[1], out[2], out[3])
    
    texts, sizes = model_family(forge_objects.unet.model.model_config)
    if parameterization is None:
        parameterization = 'v' if not sizes and forge_objects.unet.model.model_type == ModelType.V_PREDICTION else 'eps'
    forge_objects = maybe_override_text_encoder(forge_objects, checkpoint_info)
    if forge_objects.clip is None:
        raise RuntimeError(f'No text encoder for {checkpoint_info.filename}: the checkpoint has no CLIP weights and no separate text encoder was loaded')
    for module in (forge_objects.unet.model, getattr(forge_objects.clip, 'cond_stage_model', None), forge_objects.vae.first_stage_model):
        if module is not None:
            module.requires_grad_(False)
    if sizes:
        sd_model = forge_model.ForgeModel()
    else:
        sd_model = forge_model.make_ldm_model(parameterization, forge_objects.unet.model.diffusion_model.in_channels)
    sd_model.first_stage_model = forge_objects.vae.first_stage_model
    sd_model.model.diffusion_model = forge_objects.unet.model.diffusion_model
    sd_model.forge_objects = forge_objects
    sd_model.forge_objects_original = forge_objects.shallow_copy()
    sd_model.forge_objects_after_applying_lora = forge_objects.shallow_copy()
    
    # Transfer the separate TE flag to the sd_model
    if hasattr(forge_objects, '_separate_te_loaded'):
        sd_model._separate_te_loaded = True
    if args.torch_compile:
        print("--torch-compile is not available on the comfy backend yet: the model runs without torch.compile")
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
        sample = sd_model.forge_objects.unet.model.model_config.latent_format.process_out(x)
        if forge_memory.VAE_ALWAYS_TILED:
            sample = sd_model.forge_objects.vae.decode_tiled(sample, tile_x=forge_memory.VAE_DECODE_TILE_SIZE_X, tile_y=forge_memory.VAE_DECODE_TILE_SIZE_Y)
        else:
            sample = sd_model.forge_objects.vae.decode(sample)
        sample = sample.movedim(-1, 1) * 2.0 - 1.0
        return sample.to(x)

    @torch.inference_mode()
    def patched_encode_first_stage(x):
        pixels = x.movedim(1, -1) * 0.5 + 0.5
        if forge_memory.VAE_ALWAYS_TILED:
            sample = sd_model.forge_objects.vae.encode_tiled(pixels, tile_x=forge_memory.VAE_ENCODE_TILE_SIZE_X, tile_y=forge_memory.VAE_ENCODE_TILE_SIZE_Y)
        else:
            sample = sd_model.forge_objects.vae.encode(pixels)
        sample = sd_model.forge_objects.unet.model.model_config.latent_format.process_in(sample)
        return sample.to(x)

    sd_model.ema_scope = lambda *args, **kwargs: contextlib.nullcontext()
    sd_model.get_first_stage_encoding = lambda x: x
    sd_model.decode_first_stage = patched_decode_first_stage
    sd_model.encode_first_stage = patched_encode_first_stage
    sd_model.clip = sd_model.cond_stage_model
    sd_model.tiling_enabled = False
    timer.record("forge finalize")
    sd_model.current_lora_hash = str([])
    return sd_model
