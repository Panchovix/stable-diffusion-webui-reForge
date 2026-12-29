import os
import logging
import stat
import threading
from typing import Optional, Dict, Any
from dataclasses import dataclass

import torch

from modules import catalog_scan, model_dirs, script_callbacks, shared, paths
from modules.timer import Timer
import comfy.utils
import comfy.model_detection
import comfy.sd
from comfy.sd import CLIP

# Global state for text encoder management
_CATALOG_LOCK = threading.RLock()
text_encoder_options = []
# a folder of text encoder files loads as one encoder, as ComfyUI's Dual, Triple and Quadruple CLIP loaders
FOLDER_PARTS = {2: 'L+G', 3: 'L+G+T5', 4: 'L+G+T5+Llama'}
current_text_encoder_option = None
current_text_encoder = None

@dataclass
class TextEncoderInfo:
    """Information about a text encoder file"""
    filename: str
    title: str
    model_name: str
    hash: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    filenames: Optional[list] = None
    source_roles: tuple[str, ...] = ("text_encoder",)
    
    @property
    def name_for_extra(self):
        return os.path.splitext(os.path.basename(self.filename))[0]

class SdTextEncoderOption:
    """Base class for text encoder options - similar to SdUnetOption"""
    model_name = None
    """name of related checkpoint - this option will be selected automatically if checkpoint name matches"""
    
    label = None
    """name of the text encoder in UI"""
    
    def create_text_encoder(self):
        """returns SdTextEncoder object to be used instead of built-in text encoder"""
        raise NotImplementedError()

class SdTextEncoder:
    """Base class for text encoders - similar to SdUnet"""
    def __init__(self, clip_model):
        self.clip_model = clip_model
        
    def encode_prompt(self, prompt, *args, **kwargs):
        """Encode a text prompt into conditioning"""
        raise NotImplementedError()
        
    def activate(self):
        """Called when this text encoder becomes active"""
        pass
        
    def deactivate(self):
        """Called when this text encoder is deactivated"""
        pass

class CheckpointTextEncoderOption(SdTextEncoderOption):
    """Text encoder option that loads from a checkpoint file"""
    def __init__(self, te_info: TextEncoderInfo):
        self.te_info = te_info
        self.model_name = te_info.model_name
        self.label = te_info.title
        
    def create_text_encoder(self, family=None):
        return CheckpointTextEncoder(self.te_info, family)

def _is_clip_g_keys(keys):
    return (
        "transformer.resblocks.0.ln_1.weight" in keys
        or "text_model.encoder.layers.30.mlp.fc1.weight" in keys
        or "encoder.layers.30.mlp.fc1.weight" in keys
    )


def _extract_sdxl_te_from_file(path, slot, full_sd=None):
    if full_sd is None:
        model_dirs.ensure_file_volume_available(path, label="text encoder", fresh=True)
    if slot == "clip_l":
        prefixes = ("conditioner.embedders.0.transformer.", "conditioner.embedders.0.model.")
    else:
        prefixes = ("conditioner.embedders.1.model.", "conditioner.embedders.1.transformer.")

    out = {}
    if full_sd is None and path.lower().endswith(".safetensors"):
        import safetensors
        with safetensors.safe_open(path, framework="pt", device="cpu") as f:
            keys = list(f.keys())
            is_ckpt = any(k.startswith(("conditioner.embedders.0.", "conditioner.embedders.1.")) for k in keys)
            if not is_ckpt:
                return {k: f.get_tensor(k) for k in keys}
            for prefix in prefixes:
                matched = [k for k in keys if k.startswith(prefix)]
                if matched:
                    for k in matched:
                        out[k[len(prefix):]] = f.get_tensor(k)
                    return out
            return out

    sd = full_sd if full_sd is not None else comfy.utils.load_torch_file(path)
    keys = list(sd.keys())
    is_ckpt = any(k.startswith(("conditioner.embedders.0.", "conditioner.embedders.1.")) for k in keys)
    if not is_ckpt:
        return sd
    for prefix in prefixes:
        matched = [k for k in keys if k.startswith(prefix)]
        if matched:
            for k in matched:
                out[k[len(prefix):]] = sd[k]
            return out
    return out


def _te_dtype_override():
    from modules_forge import forge_loader

    te_opt = forge_loader.text_encoder_dtype_option()
    te_dtype = forge_loader.resolve_te_dtype(te_opt) if te_opt != "Automatic" else None
    return te_dtype, forge_loader.comfy_load_overrides(te_dtype_opt=te_opt)


def _te_load_options(te_dtype):
    from modules_forge import multigpu

    opts = {}
    if te_dtype is not None:
        opts["dtype"] = te_dtype
    te_device = multigpu.resolve_text_encoder_device()
    if te_device is not None:
        opts["load_device"] = te_device
        if te_device.type == "cpu":
            opts["offload_device"] = te_device
    return opts


def _prepare_te_state_dict_for_sdnq(sd):
    if "transformer.resblocks.0.ln_1.weight" in sd:
        sd = comfy.utils.clip_text_transformers_convert(sd, "", "")
    elif "text_projection" in sd:
        sd = dict(sd)
        sd["text_projection.weight"] = sd["text_projection"].transpose(0, 1)
    if "lm_head.weight" in sd:
        sd = dict(sd)
        sd["model.lm_head.weight"] = sd.pop("lm_head.weight")
    return sd


def _apply_sdnq_to_te_state_dicts(state_dicts, metadatas, filenames, opts):
    import comfy.model_management
    from modules_forge import forge_loader, sdnq_ops, sdnq_quant

    if forge_loader.text_encoder_dtype_option() != sdnq_quant.OPTION_NAME:
        return state_dicts, opts, False
    te_load_dev = opts.get("load_device") or comfy.model_management.text_encoder_device()
    out_sds = []
    used = False
    for sd, meta, path in zip(state_dicts, metadatas, filenames):
        if sdnq_quant.resolve_option(sd, meta, te_load_dev, path, role="text_encoder"):
            sd = _prepare_te_state_dict_for_sdnq(sd)
            sd = sdnq_quant.quantize_state_dict(sd, meta, te_load_dev, filename=path, role="text_encoder")
            used = True
        out_sds.append(sd)
    if used:
        opts = dict(
            opts,
            custom_operations=sdnq_ops.make_sdnq_ops(
                sdnq_quant.get_config("text_encoder", te_load_dev),
                base_ops=opts.get("custom_operations"),
            ),
        )
    return out_sds, opts, used


def _reload_standalone_sdnq_clip(filenames, embedding_directory, disable_dynamic=False):
    for path in filenames:
        model_dirs.ensure_file_volume_available(path, label="text encoder", fresh=True)
    with torch.inference_mode(False), torch.no_grad():
        clip = _load_loose_clip_with_sdnq(list(filenames), embedding_directory, disable_dynamic=disable_dynamic)
        if getattr(clip, "cond_stage_model", None) is not None:
            clip.cond_stage_model.requires_grad_(False)
        return clip.patcher


def _load_loose_clip_with_sdnq(filenames, embedding_directory, disable_dynamic=False, preloaded=None):
    from modules_forge import multigpu, vae_nan

    vae_nan.sync_disable_mmap()
    te_dtype, override_ctx = _te_dtype_override()
    opts = _te_load_options(te_dtype)
    te_is_cpu = getattr(opts.get("load_device"), "type", None) == "cpu"
    want_classic_te = multigpu.wants_classic_patcher("text_encoder")
    state_dicts, metadatas, tokenizer_data = [], [], {}
    preloaded = preloaded or {}
    for path in filenames:
        if path in preloaded and preloaded[path] is not None:
            sd, meta = preloaded[path], None
        else:
            sd, meta = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
        for key, value in (meta or {}).items():
            if key.endswith("_tokenizer_json"):
                tokenizer_data[key] = value
        state_dicts.append(sd)
        metadatas.append(meta)
    state_dicts, opts, _ = _apply_sdnq_to_te_state_dicts(state_dicts, metadatas, filenames, opts)
    te_kwargs = {"model_options": opts} if opts else {}
    with override_ctx:
        clip = comfy.sd.load_text_encoder_state_dicts(
            state_dicts=state_dicts,
            embedding_directory=embedding_directory,
            clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION,
            tokenizer_data=tokenizer_data,
            disable_dynamic=bool(disable_dynamic or te_is_cpu or want_classic_te),
            **te_kwargs,
        )
    if getattr(clip, "patcher", None) is not None and clip.patcher.cached_patcher_init is None:
        clip.patcher.cached_patcher_init = (_reload_standalone_sdnq_clip, (tuple(filenames), embedding_directory))
    return clip


def _reload_sdxl_extracted_dual_clip(filenames, embedding_directory, te_opts=None, disable_dynamic=False):
    for path in filenames:
        model_dirs.ensure_file_volume_available(path, label="text encoder", fresh=True)
    with torch.inference_mode(False), torch.no_grad():
        clip = _load_sdxl_dual_clip(list(filenames), embedding_directory, disable_dynamic=disable_dynamic)
        if getattr(clip, "cond_stage_model", None) is not None:
            clip.cond_stage_model.requires_grad_(False)
        return clip.patcher


def _load_sdxl_dual_clip(filenames, embedding_directory, disable_dynamic=False):
    from modules_forge import forge_loader, sdnq_quant, vae_nan

    for path in filenames:
        model_dirs.ensure_file_volume_available(path, label="text encoder", fresh=True)

    vae_nan.sync_disable_mmap()
    metas = []
    for path in filenames:
        if path.lower().endswith(".safetensors"):
            import safetensors
            with safetensors.safe_open(path, framework="pt", device="cpu") as f:
                keys = set(f.keys())
            full_sd = None
        else:
            full_sd = comfy.utils.load_torch_file(path)
            keys = set(full_sd.keys())
        is_ckpt = any(k.startswith(("conditioner.embedders.0.", "conditioner.embedders.1.")) for k in keys)
        metas.append((path, keys, is_ckpt, full_sd))

    te_dtype, override_ctx = _te_dtype_override()
    opts = _te_load_options(te_dtype)
    te_is_cpu = getattr(opts.get("load_device"), "type", None) == "cpu"
    from modules_forge import multigpu
    want_classic_te = multigpu.wants_classic_patcher("text_encoder")
    te_kwargs = {"model_options": opts} if opts else {}

    if not any(m[2] for m in metas):
        if forge_loader.text_encoder_dtype_option() == sdnq_quant.OPTION_NAME:
            preloaded = {path: full_sd for path, _, _, full_sd in metas if full_sd is not None}
            clip = _load_loose_clip_with_sdnq(filenames, embedding_directory, disable_dynamic=disable_dynamic, preloaded=preloaded)
            if getattr(clip, "patcher", None) is not None:
                clip.patcher.cached_patcher_init = (_reload_sdxl_extracted_dual_clip, (tuple(filenames), embedding_directory))
            return clip
        with override_ctx:
            return comfy.sd.load_clip(
                filenames,
                embedding_directory=embedding_directory,
                clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION,
                disable_dynamic=bool(disable_dynamic or te_is_cpu or want_classic_te),
                **te_kwargs,
            )

    slots = ["clip_l", "clip_g"]
    if metas[0][2] != metas[1][2]:
        standalone_idx = 1 if metas[0][2] else 0
        standalone_is_g = _is_clip_g_keys(metas[standalone_idx][1])
        if standalone_idx == 0 and standalone_is_g:
            slots = ["clip_g", "clip_l"]
        elif standalone_idx == 1 and not standalone_is_g:
            slots = ["clip_g", "clip_l"]

    state_dicts = [
        _extract_sdxl_te_from_file(path, slot, full_sd=full_sd)
        for (path, _, _, full_sd), slot in zip(metas, slots)
    ]
    del metas
    state_dicts, opts, _ = _apply_sdnq_to_te_state_dicts(state_dicts, [None] * len(state_dicts), filenames, opts)
    te_kwargs = {"model_options": opts} if opts else {}
    with override_ctx:
        clip = comfy.sd.load_text_encoder_state_dicts(
            state_dicts=state_dicts,
            embedding_directory=embedding_directory,
            clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION,
            disable_dynamic=bool(disable_dynamic or te_is_cpu or want_classic_te),
            **te_kwargs,
        )
    if getattr(clip, "patcher", None) is not None and clip.patcher.cached_patcher_init is None:
        clip.patcher.cached_patcher_init = (_reload_sdxl_extracted_dual_clip, (tuple(filenames), embedding_directory))
    return clip


def _reload_checkpoint_extracted_clip(filename, disable_dynamic=False):
    model_dirs.ensure_file_volume_available(filename, label="text encoder", fresh=True)
    with torch.inference_mode(False), torch.no_grad():
        info = TextEncoderInfo(filename=filename, title=os.path.basename(filename), model_name=os.path.splitext(os.path.basename(filename))[0])
        loader = CheckpointTextEncoder(info, family=None)
        loader._skip_te_sharding = True
        loader._load_clip_from_checkpoint(disable_dynamic=disable_dynamic)
        if getattr(loader.clip_model, "cond_stage_model", None) is not None:
            loader.clip_model.cond_stage_model.requires_grad_(False)
        return loader.clip_model.patcher


class CheckpointTextEncoder(SdTextEncoder):
    """Text encoder loaded from a checkpoint file"""
    def __init__(self, te_info: TextEncoderInfo, family=None):
        self.te_info = te_info
        self.clip_model = None
        self.family = family
        
    def _load_standalone_clip(self, filenames, timer):
        from modules_forge import multigpu
        for path in filenames:
            model_dirs.ensure_file_volume_available(path, label="text encoder", fresh=True)
        sharded_in_role_loader = False
        if self.family is not None:
            from modules_forge import role_loader
            if getattr(self, "_skip_te_sharding", False):
                self.clip_model = role_loader.load_text_encoders(filenames, self.family, apply_sharding=False)
            else:
                self.clip_model = role_loader.load_text_encoders(filenames, self.family)
            sharded_in_role_loader = True
        elif len(filenames) == 2:
            self.clip_model = _load_sdxl_dual_clip(filenames, shared.cmd_opts.embeddings_dir)
        else:
            from modules_forge import forge_loader, sdnq_quant, vae_nan
            if forge_loader.text_encoder_dtype_option() == sdnq_quant.OPTION_NAME:
                self.clip_model = _load_loose_clip_with_sdnq(filenames, shared.cmd_opts.embeddings_dir)
            else:
                vae_nan.sync_disable_mmap()
                te_dtype, override_ctx = _te_dtype_override()
                opts = _te_load_options(te_dtype)
                te_is_cpu = getattr(opts.get("load_device"), "type", None) == "cpu"
                want_classic_te = multigpu.wants_classic_patcher("text_encoder")
                te_kwargs = {"model_options": opts} if opts else {}
                with override_ctx:
                    self.clip_model = comfy.sd.load_clip(
                        filenames,
                        embedding_directory=shared.cmd_opts.embeddings_dir,
                        clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION,
                        disable_dynamic=bool(te_is_cpu or want_classic_te),
                        **te_kwargs,
                    )
        from modules_forge import forge_clip
        forge_clip.install_dynamic_vbar_rounding(self.clip_model)
        if not sharded_in_role_loader and not getattr(self, "_skip_te_sharding", False):
            self.clip_model = multigpu.apply_te_sharding(self.clip_model, family=self.family)
        timer.record("load standalone text encoder")
        print(f"Loaded text encoder {self.te_info.title} in {timer.summary()}")
        return self.clip_model

    def _load_clip_from_checkpoint(self, disable_dynamic=False):
        """Load CLIP model from checkpoint file"""
        if self.clip_model is not None:
            return self.clip_model
            
        timer = Timer()
        
        try:
            target_files = self.te_info.filenames or [self.te_info.filename]
            for path in target_files:
                model_dirs.ensure_file_volume_available(path, label="text encoder", fresh=True)
            if self.te_info.filenames or self.family is not None:
                return self._load_standalone_clip(target_files, timer)
            if self.te_info.filename.lower().endswith('.gguf'):
                from modules_forge import role_loader
                role_loader.reject(self.te_info.filename)
                raise RuntimeError(f"{os.path.basename(self.te_info.filename)}: GGUF text encoders load only with the model families sampled natively, an A1111 checkpoint needs a safetensors text encoder")

            from modules_forge import vae_nan
            vae_nan.sync_disable_mmap()
            # Load state dict from file
            state_dict, metadata = comfy.utils.load_torch_file(
                self.te_info.filename, return_metadata=True
            )
            timer.record("load state dict")
            
            # Detect model configuration
            diffusion_model_prefix = comfy.model_detection.unet_prefix_from_state_dict(state_dict)
            model_config = comfy.model_detection.model_config_from_unet(
                state_dict, diffusion_model_prefix, metadata=metadata
            )
            
            if model_config is None:
                del state_dict, metadata
                return self._load_standalone_clip([self.te_info.filename], timer)
            
            timer.record("detect model type")
            
            # Get clip target and process state dict
            clip_target = model_config.clip_target(state_dict=state_dict)
            if clip_target is None:
                raise RuntimeError(f"No text encoder found in: {self.te_info.filename}")
                
            clip_sd = model_config.process_clip_state_dict(state_dict)
            if len(clip_sd) == 0:
                raise RuntimeError(f"No CLIP weights found in: {self.te_info.filename}")
                
            timer.record("process clip state dict")
            
            # Create CLIP model
            from modules_forge import multigpu
            embedding_directory = shared.cmd_opts.embeddings_dir
            te_dtype, override_ctx = _te_dtype_override()
            opts = _te_load_options(te_dtype)
            te_is_cpu = getattr(opts.get("load_device"), "type", None) == "cpu"
            want_classic_te = multigpu.wants_classic_patcher("text_encoder")
            clip_sds, opts, _ = _apply_sdnq_to_te_state_dicts([clip_sd], [metadata], [self.te_info.filename], opts)
            clip_sd = clip_sds[0]
            parameters = comfy.utils.calculate_parameters(clip_sd)
            te_kwargs = {"model_options": opts} if opts else {}
            
            with override_ctx:
                clip = CLIP(
                    clip_target, 
                    embedding_directory=embedding_directory, 
                    tokenizer_data=clip_sd, 
                    parameters=parameters,
                    disable_dynamic=bool(disable_dynamic or te_is_cpu or want_classic_te),
                    **te_kwargs,
                )
            
            # Load weights
            from modules_forge import role_loader
            vision_roles = role_loader.checkpoint_vision_roles(clip_sd, prefix="")
            m, u = clip.load_sd(clip_sd, full_model=True)
            role_loader.mark_checkpoint_vision(clip, vision_roles)
            if len(m) > 0:
                # Filter out expected missing keys
                m_filter = list(filter(
                    lambda a: ".logit_scale" not in a and ".transformer.text_projection.weight" not in a, 
                    m
                ))
                if len(m_filter) > 0:
                    logging.warning(f"Text encoder missing keys: {m_filter}")
                    
            if len(u) > 0:
                logging.debug(f"Text encoder unexpected keys: {u}")
                
            timer.record("load clip weights")
            
            if getattr(clip, "patcher", None) is not None and clip.patcher.cached_patcher_init is None:
                clip.patcher.cached_patcher_init = (_reload_checkpoint_extracted_clip, (self.te_info.filename,))
            self.clip_model = clip
            from modules_forge import forge_clip
            forge_clip.install_dynamic_vbar_rounding(self.clip_model)
            if not getattr(self, "_skip_te_sharding", False):
                self.clip_model = multigpu.apply_te_sharding(self.clip_model, family=self.family)
            print(f"Loaded text encoder {self.te_info.title} in {timer.summary()}")
            
        except Exception as e:
            logging.error(f"Error loading text encoder {self.te_info.filename}: {e}")
            raise
            
        return self.clip_model
        
    def encode_prompt(self, prompt, *args, **kwargs):
        """Encode prompt using this text encoder"""
        if self.clip_model is None:
            self._load_clip_from_checkpoint()
            
        # Use the same encoding logic as the original CLIP model
        return self.clip_model.encode(prompt, *args, **kwargs)
        
    def activate(self):
        """Activate this text encoder"""
        if self.clip_model is None:
            self._load_clip_from_checkpoint()
            
    def deactivate(self):
        """Deactivate this text encoder and free VRAM"""
        if self.clip_model is not None:
            print(f"Deactivating and unloading text encoder: {self.te_info.title}")
            try:
                # Unload from VRAM if it has a patcher
                if hasattr(self.clip_model, 'patcher'):
                    self.clip_model.patcher.unpatch_model()
                    if hasattr(self.clip_model.patcher, 'model_unload'):
                        self.clip_model.patcher.model_unload()
                    elif hasattr(self.clip_model.patcher, 'to'):
                        self.clip_model.patcher.to('cpu')
                
                # Move the weights to CPU, a weight on the meta device (never loaded, or held there by dynamic VRAM) has no data to move
                if hasattr(self.clip_model, 'cond_stage_model'):
                    module = self.clip_model.cond_stage_model
                    for tensor in list(module.parameters()) + list(module.buffers()):
                        if not tensor.is_meta:
                            tensor.data = tensor.data.to('cpu')
                
                # Force cleanup
                import gc
                import torch
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    
            except Exception as e:
                print(f"Warning: Error during text encoder deactivation: {e}")
            
            # Clear the reference
            self.clip_model = None

def infotext_name(info):
    # a folder writes all of its files, so pasting it back restores the folder and not its first file
    return '+'.join(os.path.basename(x) for x in getattr(info, 'filenames', None) or [info.filename])


def gguf_text_encoder(path):
    from modules_forge import model_index
    entry = model_index.scan_for_catalog(path)
    return entry['role'] == 'text_encoder' and entry.get('te_model') is not None


def list_text_encoders():
    """Scan for available text encoder files and update the options list"""
    global text_encoder_options

    build_seq = catalog_scan.begin_catalog_build("text_encoder")
    prev_options = list(text_encoder_options)

    # Look in the same directory as checkpoints and dedicated text encoder directory
    cli_ckpts = model_dirs.cmd_dir_list("ckpt_dir")
    default_ckpt_dirs = [] if cli_ckpts else [os.path.join(paths.models_path, "Stable-diffusion")]
    extra_ckpt_dirs = [*cli_ckpts, *model_dirs.extra_setting_dirs("extra_ckpt_dirs")]

    # Add dedicated text encoder directory
    te_dir = os.path.join(paths.models_path, "text_encoders")
    te_probe = model_dirs.probe_path(te_dir, check_write=False, role="text_encoder")
    if te_probe.code == "missing":
        if model_dirs.safe_makedirs_if_available(te_dir, label="text_encoder dir"):
            model_dirs.invalidate_probe_cache(clear_scan_state=False)

    extra_te_dirs = model_dirs.text_encoders_dirs()

    origin_specs = {}
    ordered_origins = []

    def _add_origin(raw_path, *, role, is_te_root, is_extra):
        if not raw_path:
            return
        key = catalog_scan.normalize_origin_key(raw_path)
        if not key:
            return
        existing = origin_specs.get(key)
        if existing is None:
            origin_specs[key] = {
                "raw": raw_path,
                "role": role,
                "is_te_root": is_te_root,
                "is_extra": is_extra,
            }
            ordered_origins.append(raw_path)
        else:
            if is_te_root:
                existing["is_te_root"] = True
                existing["role"] = "text_encoder"
            if is_extra:
                existing["is_extra"] = True

    for d in default_ckpt_dirs:
        _add_origin(d, role="checkpoint", is_te_root=False, is_extra=False)
    for d in extra_ckpt_dirs:
        _add_origin(d, role="checkpoint", is_te_root=False, is_extra=True)
    _add_origin(te_dir, role="text_encoder", is_te_root=True, is_extra=False)
    for d in extra_te_dirs:
        _add_origin(d, role="text_encoder", is_te_root=True, is_extra=True)

    opts = getattr(shared, "opts", None)
    skip_hidden = not getattr(opts, "list_hidden_files", True)
    loose_exts = (".safetensors", ".ckpt", ".pth", ".bin", ".gguf")
    part_exts = (".safetensors", ".ckpt", ".pth", ".bin")

    # Keep the full catalog for API, infotext and preset lookups. Reuse the
    # header index where possible and classify new files in the scan worker.
    from modules_forge import model_index
    known = model_index.cached_entries()

    def source_role(path, real_path, file_stat, is_te_root):
        if path.lower().endswith(".gguf"):
            return "text_encoder" if gguf_text_encoder(path) else None
        entry = model_index.cached_entry(known, real_path, file_stat) or model_index.scan_for_catalog(path)
        role = entry.get("role", "unknown")
        if role != "unknown":
            return role
        # Preserve new encoders and legacy .bin/.pth files in dedicated TE
        # roots without unpickling weights. Treat .ckpt as a checkpoint.
        if is_te_root and not path.lower().endswith(".ckpt"):
            return "text_encoder"
        return "checkpoint"

    def _te_worker(origin, heartbeat, gen):
        spec = origin_specs.get(origin) or {"raw": origin, "role": "text_encoder", "is_te_root": False, "is_extra": False}
        heartbeat()
        st = model_dirs._probe_path_sync(origin, origin, check_write=False, role=spec["role"], fresh_mounts=False)
        heartbeat()
        if not st.ok:
            return catalog_scan.OriginScanResult(
                scope="text_encoder",
                origin=origin,
                status="unavailable",
                items=(),
                generation=gen,
                detail=st.detail,
                code=st.code,
                error_count=1 if st.code != "missing" else 0,
                failed_subpaths=(origin,) if st.code != "missing" else (),
                resolved_origin=st.resolved,
            )

        walked_files, errs = catalog_scan.walk_origin_files(
            st.normalized,
            heartbeat,
            allowed_extensions=loose_exts,
            skip_hidden=skip_hidden,
            follow_symlinks=True,
            collect_stat=True,
        )
        raw_count = len(walked_files)
        items = []
        roles = {}
        for full_path, file_stat in walked_files:
            heartbeat()
            try:
                real_path = os.path.realpath(full_path)
                heartbeat()
                role = source_role(full_path, real_path, file_stat, spec["is_te_root"])
            except OSError as exc:
                st_err = model_dirs._classify_oserror(exc, full_path, full_path)
                errs.append((full_path, st_err.code, st_err.detail))
                logging.warning("[sd_text_encoder] Skipping unreadable file '%s': %s", full_path, exc)
                continue
            if role is None:
                continue
            roles[full_path] = role
            items.append(("loose", st.normalized, full_path, real_path, role))
            heartbeat()

        if spec["is_te_root"]:
            heartbeat()
            try:
                child_dirs = []
                with os.scandir(st.normalized) as it:
                    for entry in it:
                        heartbeat()
                        child_dirs.append((entry.name, os.path.join(st.normalized, entry.name), entry))
                child_dirs.sort(key=lambda pair: pair[0])
            except OSError as exc:
                st_err = model_dirs._classify_oserror(exc, st.normalized, st.normalized)
                errs.append((st.normalized, st_err.code, st_err.detail))
                logging.warning("[sd_text_encoder] Skipping unreadable text encoder directory '%s': %s", st.normalized, exc)
                child_dirs = []

            for name, folder, entry in child_dirs:
                heartbeat()
                try:
                    if entry.is_symlink() and not model_dirs.is_symlink_target_available(folder):
                        continue
                    fst = entry.stat(follow_symlinks=True)
                    if not stat.S_ISDIR(fst.st_mode):
                        continue
                except OSError as exc:
                    st_err = model_dirs._classify_oserror(exc, folder, folder)
                    errs.append((folder, st_err.code, st_err.detail))
                    logging.warning("[sd_text_encoder] Skipping unreadable text encoder folder '%s': %s", folder, exc)
                    continue

                bundle_files = []
                try:
                    with os.scandir(folder) as fit:
                        for fentry in fit:
                            heartbeat()
                            fpath = os.path.join(folder, fentry.name)
                            try:
                                if fentry.is_symlink() and not model_dirs.is_symlink_target_available(fpath):
                                    continue
                                fstat = fentry.stat(follow_symlinks=True)
                                if not stat.S_ISREG(fstat.st_mode):
                                    continue
                                lower_p = fpath.lower()
                                if lower_p.endswith(part_exts):
                                    bundle_files.append(fpath)
                                elif lower_p.endswith(".gguf") and fpath in roles:
                                    bundle_files.append(fpath)
                            except OSError as exc:
                                st_err = model_dirs._classify_oserror(exc, fpath, fpath)
                                errs.append((fpath, st_err.code, st_err.detail))
                                logging.warning("[sd_text_encoder] Skipping unreadable text encoder file '%s': %s", fpath, exc)
                                continue
                except OSError as exc:
                    st_err = model_dirs._classify_oserror(exc, folder, folder)
                    errs.append((folder, st_err.code, st_err.detail))
                    logging.warning("[sd_text_encoder] Skipping unreadable text encoder folder '%s': %s", folder, exc)
                    continue

                bundle_files.sort()
                if len(bundle_files) in FOLDER_PARTS and all(path in roles for path in bundle_files):
                    try:
                        bundle_key = tuple(os.path.realpath(f) for f in bundle_files)
                    except OSError as exc:
                        st_err = model_dirs._classify_oserror(exc, folder, folder)
                        errs.append((folder, st_err.code, st_err.detail))
                        logging.warning("[sd_text_encoder] Skipping unreadable text encoder bundle '%s': %s", folder, exc)
                        continue
                    bundle_roles = tuple(roles[path] for path in bundle_files)
                    items.append(("bundle", name, tuple(bundle_files), bundle_key, bundle_roles))
                    heartbeat()

        root_failed = any(p == st.normalized or p == origin for p, _c, _d in errs)
        res = catalog_scan._classify_origin_result(
            "text_encoder",
            origin,
            gen,
            items,
            errs,
            resolved_origin=st.resolved,
        )
        if errs and not root_failed and raw_count > 0 and res.status == "error":
            res = catalog_scan.OriginScanResult(
                scope=res.scope,
                origin=res.origin,
                status="partial_error",
                items=res.items,
                generation=res.generation,
                detail=res.detail,
                code=res.code,
                error_count=res.error_count,
                failed_subpaths=res.failed_subpaths,
                resolved_origin=res.resolved_origin,
            )
        return res

    scan_results = catalog_scan.scan_origins(
        "text_encoder",
        ordered_origins,
        _te_worker,
        warn_unavailable=False,
        prune_others=True,
    )

    new_options = []
    seen_files = set()
    seen_bundles = set()
    busy_origins = []

    for res in scan_results:
        spec = origin_specs.get(res.origin)
        if res.status == "unavailable":
            if spec and (spec["is_extra"] or res.code != "missing"):
                model_dirs._warn_once(
                    model_dirs.PathStatus(spec["raw"], res.origin, res.code, False, res.detail, role=spec["role"]),
                    context="model dir",
                )
            continue
        if res.status == "timeout" and res.code == "pool_busy":
            busy_origins.append(res.origin)
            continue
        if res.status not in ("ok", "partial_error"):
            continue
        for item in res.items:
            if item[0] != "loose":
                continue
            _, checkpoint_dir, full_path, real_path, role = item
            if real_path in seen_files:
                continue
            seen_files.add(real_path)

            filename = os.path.basename(full_path)
            model_name = os.path.splitext(filename)[0]

            rel_path = os.path.relpath(full_path, checkpoint_dir)
            rel_dir = os.path.dirname(rel_path)
            if rel_dir and rel_dir != '.':
                title = f"TE: {rel_dir}/{model_name}"
            else:
                title = f"TE: {model_name}"

            te_info = TextEncoderInfo(
                filename=full_path,
                title=title,
                model_name=model_name,
                source_roles=(role,),
            )
            te_info._realpath = real_path
            new_options.append(CheckpointTextEncoderOption(te_info))

    for res in scan_results:
        if res.status not in ("ok", "partial_error"):
            continue
        for item in res.items:
            if item[0] != "bundle":
                continue
            _, name, files_tuple, bundle_key, bundle_roles = item
            if bundle_key in seen_bundles:
                continue
            seen_bundles.add(bundle_key)
            files_list = list(files_tuple)
            bundle_info = TextEncoderInfo(
                filename=files_list[0],
                title=f"TE: {name} ({FOLDER_PARTS[len(files_list)]})",
                model_name=name,
                filenames=files_list,
                source_roles=bundle_roles,
            )
            bundle_info._bundle_key = bundle_key
            new_options.append(CheckpointTextEncoderOption(bundle_info))

    if busy_origins:
        for prev_opt in prev_options:
            info = getattr(prev_opt, "te_info", None)
            if info is None or not getattr(info, "filename", None):
                continue
            target_paths = list(info.filenames) if getattr(info, "filenames", None) else [info.filename]
            if not all(
                model_dirs.matching_root(p, busy_origins) is not None
                and model_dirs.is_path_volume_available(p, fresh=False)
                for p in target_paths
            ):
                continue
            if getattr(info, "filenames", None):
                b_key = getattr(info, "_bundle_key", None) or tuple(target_paths)
                if b_key in seen_bundles:
                    continue
                seen_bundles.add(b_key)
                new_options.append(prev_opt)
            else:
                real_p = getattr(info, "_realpath", None) or info.filename
                if real_p in seen_files:
                    continue
                seen_files.add(real_p)
                new_options.append(prev_opt)

    # Allow extensions to add their own text encoder options
    callback_options = script_callbacks.list_text_encoders_callback()
    new_options.extend(callback_options)

    def _publish_text_encoders():
        global text_encoder_options
        with _CATALOG_LOCK:
            text_encoder_options = new_options

    catalog_scan.publish_catalog_if_latest("text_encoder", build_seq, _publish_text_encoders)


def _resolve_single_te_option(token):
    token = token.strip()
    if not token:
        return None
    for x in text_encoder_options:
        info = getattr(x, 'te_info', None)
        if info is None or getattr(info, 'filenames', None):
            continue
        if x.label == token or os.path.basename(info.filename) == token or x.model_name == token or f"TE: {x.model_name}" == token:
            return x
    return None


def _split_resolve_multi_te(raw_parts, glue, max_parts=4):
    n = len(raw_parts)
    if n < 2:
        return None
    memo = {}

    def search(start, parts_left):
        state = (start, parts_left)
        if state in memo:
            return memo[state]
        if parts_left == 1:
            opt = _resolve_single_te_option(glue.join(raw_parts[start:]))
            res = [opt] if opt is not None else None
            memo[state] = res
            return res
        for end in range(start + 1, n - parts_left + 2):
            head = _resolve_single_te_option(glue.join(raw_parts[start:end]))
            if head is None:
                continue
            tail = search(end, parts_left - 1)
            if tail is not None:
                res = [head, *tail]
                memo[state] = res
                return res
        memo[state] = None
        return None

    for k in range(min(max_parts, n), 1, -1):
        found = search(0, k)
        if found is not None:
            return found
    return None


def resolve_multi_te_options(option, max_parts=4):
    """Resolve a 2-to-4 part delimited Text Encoder string into individual options."""
    if not isinstance(option, str):
        return None
    text = option.strip()
    if not text or text in ("Automatic", "None"):
        return None
    if " + " in text:
        found = _split_resolve_multi_te(text.split(" + "), " + ", max_parts=max_parts)
        if found is not None:
            return found
    if "+" in text:
        return _split_resolve_multi_te(text.split("+"), "+", max_parts=max_parts)
    return None


def _is_bundle_te_label(label):
    opt = next((x for x in text_encoder_options if x.label == label), None)
    info = getattr(opt, "te_info", None) if opt is not None else None
    filenames = getattr(info, "filenames", None) if info is not None else None
    return bool(filenames and len(filenames) > 1)


def _label_te_model(label):
    opt = _resolve_single_te_option(label)
    info = getattr(opt, "te_info", None) if opt is not None else None
    if info is None or not info.filename or not model_dirs.is_path_volume_available(info.filename, fresh=False) or not os.path.isfile(info.filename):
        return None
    from modules_forge import model_index
    entry = model_index.scan(info.filename)
    return entry.get("te_model") if entry.get("role") == "text_encoder" else None


def to_ui_value(value):
    """Encode stored `sd_text_encoder` string option into DropdownMulti chip list."""
    if value is None or value == "" or value == []:
        return ["Automatic"]
    if isinstance(value, (list, tuple)):
        tokens = list(dict.fromkeys(str(x).strip() for x in value if x is not None and str(x).strip()))
        if not tokens:
            return ["Automatic"]
        if len(tokens) > 1:
            return tokens[:4]
        value = tokens[0]
    s = str(value).strip()
    if not s or s in ("Automatic", "None"):
        return [s or "Automatic"]
    if any(x.label == s for x in text_encoder_options):
        return [s]
    if " + " in s or "+" in s:
        resolved = resolve_multi_te_options(s)
        if resolved:
            return [opt.label for opt in resolved]
        if " + " in s:
            parts = [p.strip() for p in s.split(" + ") if p.strip()]
            if parts:
                return parts[:4]
    return [s]


def from_ui_value(value, previous=None):
    """Normalize DropdownMulti chip list into canonical string stored in `opts.sd_text_encoder`."""
    if value is None:
        return "Automatic"
    raw_items = [value] if isinstance(value, str) else [str(x).strip() for x in value if x is not None and str(x).strip()]
    items = list(dict.fromkeys(raw_items))
    if not items:
        return "Automatic"

    prev_items = to_ui_value(previous) if previous is not None else []
    prev_set = set(prev_items)
    added = [x for x in items if x not in prev_set]

    added_sentinels = [x for x in added if x in ("Automatic", "None")]
    if added_sentinels:
        return added_sentinels[-1]
    if any(x in ("Automatic", "None") for x in items):
        items = [x for x in items if x not in ("Automatic", "None")]
        if not items:
            return "Automatic"

    added_bundles = [x for x in added if _is_bundle_te_label(x)]
    if added_bundles:
        return added_bundles[-1]
    if any(not _is_bundle_te_label(x) for x in items):
        items = [x for x in items if not _is_bundle_te_label(x)]

    if len(items) > 1 and len(added) == 1:
        new_model = _label_te_model(added[0])
        if new_model is not None:
            items = [x for x in items if x == added[0] or _label_te_model(x) != new_model]

    items = items[:4]
    return items[0] if len(items) == 1 else " + ".join(items)


def matching_automatic_te_options(checkpoint_info):
    from modules_forge import role_loader

    model_name = getattr(checkpoint_info, 'model_name', None)
    if not model_name:
        return []
    ckpt_file = getattr(checkpoint_info, 'filename', None)
    ckpt_real = os.path.realpath(ckpt_file) if ckpt_file else None
    te_roots = tuple(os.path.join(root, '') for root in role_loader.role_roots('text_encoder'))
    out = []
    for opt in text_encoder_options:
        if getattr(opt, 'model_name', None) != model_name:
            continue
        te_info = getattr(opt, 'te_info', None)
        te_file = getattr(te_info, 'filename', None)
        if not te_file:
            continue
        if ckpt_real and os.path.realpath(te_file) == ckpt_real:
            continue
        if te_roots and not os.path.join(os.path.realpath(os.path.dirname(te_file)), '').startswith(te_roots):
            continue
        out.append(opt)
    return out


def get_text_encoder_option(option=None, family=None):
    """Get text encoder option by name or automatic selection"""
    option = option or getattr(shared.opts, 'sd_text_encoder', 'Automatic')
    
    if option == "None":
        return None
        
    if option == "Automatic":
        # Try to find a separate text encoder under text_encoder roots matching current checkpoint
        if shared.sd_model and hasattr(shared.sd_model, 'sd_checkpoint_info'):
            matching_options = matching_automatic_te_options(shared.sd_model.sd_checkpoint_info)
            if matching_options:
                return matching_options[0]
                
        return None  # Use checkpoint's built-in text encoder
        
    # Find by label
    found = next((x for x in text_encoder_options if x.label == option), None)
    if found is not None:
        return found
    if " + " in option or "+" in option:
        from modules_forge import family_ui, model_index
        resolved = resolve_multi_te_options(option)
        if resolved:
            tag_label = FOLDER_PARTS.get(len(resolved), f"{len(resolved)} TEs")
            combo = CheckpointTextEncoderOption(
                TextEncoderInfo(
                    filename=resolved[0].te_info.filename,
                    title=f"TE: {' + '.join(opt.model_name for opt in resolved)} ({tag_label})",
                    model_name="+".join(opt.model_name for opt in resolved),
                    filenames=[opt.te_info.filename for opt in resolved],
                )
            )
            if family is not None:
                return combo
            if len(resolved) == 2 and family_ui.text_encoder_fits(combo):
                return combo
            if all(
                (entry := model_index.scan(opt.te_info.filename)).get("role") == "text_encoder"
                and entry.get("te_model") is not None
                for opt in resolved
            ):
                return combo
    return None

def apply_text_encoder(option=None):
    """Apply a text encoder option"""
    global current_text_encoder_option, current_text_encoder
    
    from modules import sd_models
    new_option = get_text_encoder_option(option)
    sd_model = sd_models.model_data.sd_model
    if sd_model is not None:
        sd_model._te_fallback_notice = None
    if new_option is not None and sd_model is not None and getattr(sd_model, "family", None) is None:
        from modules_forge import family_ui
        if not family_ui.text_encoder_fits(new_option):
            family_ui.notify_warning(
                f"Notice: sd_text_encoder {new_option.label} is not a CLIP text encoder for this checkpoint. "
                "Using checkpoint/Automatic text encoder instead, the setting keeps its value"
            )
            sd_model._te_fallback_notice = f"Text Encoder: using checkpoint/Automatic ({new_option.label} incompatible)"
            new_option = None
    if new_option == current_text_encoder_option:
        return
        
    # Deactivate current text encoder and ensure proper cleanup
    if current_text_encoder is not None:
        print(f"Deactivating text encoder: {current_text_encoder.option.label}")
        current_text_encoder.deactivate()
        # Clear the reference to help with garbage collection
        current_text_encoder = None
        
        # Force garbage collection after deactivation
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
    current_text_encoder_option = new_option
    
    if current_text_encoder_option is None:
        current_text_encoder = None
        print("Using checkpoint's built-in text encoder")
        return
        
    # Activate new text encoder
    current_text_encoder = current_text_encoder_option.create_text_encoder()
    current_text_encoder.option = current_text_encoder_option
    print(f"Activating text encoder: {current_text_encoder.option.label}")
    current_text_encoder.activate()

def get_current_text_encoder():
    """Get currently active text encoder, or None if using checkpoint's built-in"""
    return current_text_encoder

def reload_text_encoder_list():
    """Reload the list of available text encoders"""
    list_text_encoders()

# Initialize on module load
list_text_encoders()