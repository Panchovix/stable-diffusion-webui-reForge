import os
import logging
from typing import Optional, Dict, Any
from dataclasses import dataclass

import torch

from modules import model_dirs, script_callbacks, shared, paths
from modules.timer import Timer
import comfy.utils
import comfy.model_detection
import comfy.sd
from comfy.sd import CLIP

# Global state for text encoder management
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


def _reload_sdxl_extracted_dual_clip(filenames, embedding_directory, te_opts=None, disable_dynamic=False):
    with torch.inference_mode(False), torch.no_grad():
        clip = _load_sdxl_dual_clip(list(filenames), embedding_directory, disable_dynamic=disable_dynamic)
        if getattr(clip, "cond_stage_model", None) is not None:
            clip.cond_stage_model.requires_grad_(False)
        return clip.patcher


def _load_sdxl_dual_clip(filenames, embedding_directory, disable_dynamic=False):
    from modules_forge import vae_nan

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
    te_kwargs = {"model_options": opts} if opts else {}

    if not any(m[2] for m in metas):
        with override_ctx:
            return comfy.sd.load_clip(
                filenames,
                embedding_directory=embedding_directory,
                clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION,
                disable_dynamic=bool(disable_dynamic or te_is_cpu),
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
    with override_ctx:
        clip = comfy.sd.load_text_encoder_state_dicts(
            state_dicts=state_dicts,
            embedding_directory=embedding_directory,
            clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION,
            disable_dynamic=bool(disable_dynamic or te_is_cpu),
            **te_kwargs,
        )
    if getattr(clip, "patcher", None) is not None and clip.patcher.cached_patcher_init is None:
        clip.patcher.cached_patcher_init = (_reload_sdxl_extracted_dual_clip, (tuple(filenames), embedding_directory))
    return clip


def _reload_checkpoint_extracted_clip(filename, disable_dynamic=False):
    with torch.inference_mode(False), torch.no_grad():
        info = TextEncoderInfo(filename=filename, title=os.path.basename(filename), model_name=os.path.splitext(os.path.basename(filename))[0])
        loader = CheckpointTextEncoder(info, family=None)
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
        if self.family is not None:
            from modules_forge import role_loader
            self.clip_model = role_loader.load_text_encoders(filenames, self.family)
        elif len(filenames) == 2:
            self.clip_model = _load_sdxl_dual_clip(filenames, shared.cmd_opts.embeddings_dir)
        else:
            from modules_forge import vae_nan
            vae_nan.sync_disable_mmap()
            te_dtype, override_ctx = _te_dtype_override()
            opts = _te_load_options(te_dtype)
            te_is_cpu = getattr(opts.get("load_device"), "type", None) == "cpu"
            te_kwargs = {"model_options": opts} if opts else {}
            with override_ctx:
                self.clip_model = comfy.sd.load_clip(
                    filenames,
                    embedding_directory=shared.cmd_opts.embeddings_dir,
                    clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION,
                    disable_dynamic=te_is_cpu,
                    **te_kwargs,
                )
        from modules_forge import forge_clip
        forge_clip.install_dynamic_vbar_rounding(self.clip_model)
        timer.record("load standalone text encoder")
        print(f"Loaded text encoder {self.te_info.title} in {timer.summary()}")
        return self.clip_model

    def _load_clip_from_checkpoint(self, disable_dynamic=False):
        """Load CLIP model from checkpoint file"""
        if self.clip_model is not None:
            return self.clip_model
            
        timer = Timer()
        
        try:
            if self.te_info.filenames or self.family is not None:
                return self._load_standalone_clip(self.te_info.filenames or [self.te_info.filename], timer)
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
            parameters = comfy.utils.calculate_parameters(clip_sd)
            embedding_directory = shared.cmd_opts.embeddings_dir
            te_dtype, override_ctx = _te_dtype_override()
            opts = _te_load_options(te_dtype)
            te_is_cpu = getattr(opts.get("load_device"), "type", None) == "cpu"
            te_kwargs = {"model_options": opts} if opts else {}
            
            with override_ctx:
                clip = CLIP(
                    clip_target, 
                    embedding_directory=embedding_directory, 
                    tokenizer_data=clip_sd, 
                    parameters=parameters,
                    disable_dynamic=bool(disable_dynamic or te_is_cpu),
                    **te_kwargs,
                )
            
            # Load weights
            m, u = clip.load_sd(clip_sd, full_model=True)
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
    entry = model_index.scan(path)
    return entry['role'] == 'text_encoder' and entry.get('te_model') is not None


def list_text_encoders():
    """Scan for available text encoder files and update the options list"""
    text_encoder_options.clear()
    
    # Look in the same directory as checkpoints and dedicated text encoder directory
    cli_ckpts = model_dirs.cmd_dir_list("ckpt_dir")
    default_ckpt_dirs = [] if cli_ckpts else [os.path.join(paths.models_path, "Stable-diffusion")]
    
    # Add dedicated text encoder directory
    te_dir = os.path.join(paths.models_path, "text_encoders")
    if not model_dirs.probe_path(te_dir, check_write=False, role="text_encoder").ok:
        if model_dirs.safe_makedirs_if_available(te_dir, label="text_encoder dir"):
            model_dirs.invalidate_probe_cache()

    available_default_ckpts = model_dirs.filter_available_dirs(default_ckpt_dirs, role="checkpoint", warn=False)
    available_extra_ckpts = model_dirs.filter_available_dirs(
        [*cli_ckpts, *model_dirs.extra_setting_dirs("extra_ckpt_dirs")],
        role="checkpoint",
    )
    available_default_te = model_dirs.filter_available_dirs([te_dir], role="text_encoder", warn=False)
    available_extra_te = model_dirs.filter_available_dirs(model_dirs.text_encoders_dirs(), role="text_encoder")

    checkpoint_dirs = model_dirs.dedupe_real([
        *available_default_ckpts,
        *available_extra_ckpts,
        *available_default_te,
        *available_extra_te,
    ])
    
    seen_files = set()
    for checkpoint_dir in checkpoint_dirs:
        try:
            # Use shared.walk_files for recursive scanning like checkpoints do
            for full_path in shared.walk_files(checkpoint_dir, allowed_extensions=['.safetensors', '.ckpt', '.pth', '.bin', '.gguf']):
                try:
                    if os.path.islink(full_path) and not os.path.exists(full_path):
                        continue
                    if not os.path.isfile(full_path):
                        continue
                    real_path = os.path.realpath(full_path)
                except OSError as exc:
                    logging.warning("[sd_text_encoder] Skipping unreadable file '%s': %s", full_path, exc)
                    continue
                if real_path in seen_files:
                    continue
                if full_path.lower().endswith('.gguf'):
                    try:
                        if not gguf_text_encoder(full_path):
                            continue
                    except OSError as exc:
                        logging.warning("[sd_text_encoder] Skipping unreadable GGUF '%s': %s", full_path, exc)
                        continue
                seen_files.add(real_path)
                    
                # Extract model name from filename for matching  
                filename = os.path.basename(full_path)
                model_name = os.path.splitext(filename)[0]
                
                # For files in subdirectories, include the subdirectory in the title
                rel_path = os.path.relpath(full_path, checkpoint_dir)
                rel_dir = os.path.dirname(rel_path)
                if rel_dir and rel_dir != '.':
                    title = f"TE: {rel_dir}/{model_name}"
                else:
                    title = f"TE: {model_name}"
                
                te_info = TextEncoderInfo(
                    filename=full_path,
                    title=title,
                    model_name=model_name
                )
                
                option = CheckpointTextEncoderOption(te_info)
                text_encoder_options.append(option)
        except OSError as exc:
            logging.warning("[sd_text_encoder] Skipping unreadable directory '%s': %s", checkpoint_dir, exc)
            continue
    
    te_roots = model_dirs.dedupe_real([*available_default_te, *available_extra_te])

    part_exts = ('.safetensors', '.ckpt', '.pth', '.bin')
    for root in te_roots:
        try:
            root_names = sorted(os.listdir(root))
        except OSError as exc:
            logging.warning("[sd_text_encoder] Skipping unreadable text encoder directory '%s': %s", root, exc)
            continue
        for name in root_names:
            folder = os.path.join(root, name)
            try:
                if os.path.islink(folder) and not model_dirs.is_symlink_target_available(folder):
                    continue
                if not os.path.isdir(folder):
                    continue
                folder_entries = os.listdir(folder)
            except OSError as exc:
                logging.warning("[sd_text_encoder] Skipping unreadable text encoder folder '%s': %s", folder, exc)
                continue
            files = []
            for entry_name in folder_entries:
                path = os.path.join(folder, entry_name)
                try:
                    if os.path.islink(path) and not model_dirs.is_symlink_target_available(path):
                        continue
                    if not os.path.isfile(path):
                        continue
                    if path.lower().endswith(part_exts) or (path.lower().endswith('.gguf') and gguf_text_encoder(path)):
                        files.append(path)
                except OSError as exc:
                    logging.warning("[sd_text_encoder] Skipping unreadable text encoder file '%s': %s", path, exc)
                    continue
            files.sort()
            if len(files) in FOLDER_PARTS:
                text_encoder_options.append(CheckpointTextEncoderOption(TextEncoderInfo(filename=files[0], title=f"TE: {name} ({FOLDER_PARTS[len(files)]})", model_name=name, filenames=files)))

    # Allow extensions to add their own text encoder options
    new_options = script_callbacks.list_text_encoders_callback()
    text_encoder_options.extend(new_options)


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
    if info is None or not info.filename or not os.path.isfile(info.filename):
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