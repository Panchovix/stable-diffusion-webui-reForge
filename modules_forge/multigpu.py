"""MultiGPU device selection, per-component placement, and CFG work-splitting for reForge."""

from __future__ import annotations

import copy
import html
import logging
import re

import torch

import comfy.cli_args
import comfy.memory_management
import comfy.model_management
import comfy.multigpu

logger = logging.getLogger(__name__)

_quick_bar_accordion = None
_quick_bar_status = None
_quick_bar_hide_btn = None

BAR_TITLE = "Offloading / MultiGPU / Devices"

OPTION_KEYS = (
    "sd_primary_gpu",
    "sd_unet_device",
    "sd_text_encoder_device",
    "sd_vae_device",
    "multigpu_cfg_split",
)

MULTIGPU_ONLY_KEYS = (
    "sd_primary_gpu",
    "multigpu_cfg_split",
)

_STARTUP_PRIMARY_DEVICE: torch.device | None = None
_ACTIVE_PRIMARY_DEVICE: torch.device | None = None


def visible_gpu_devices() -> list[torch.device]:
    """Return all currently visible non-CPU compute devices (CUDA/ROCm/XPU/NPU/MLU)."""
    devices = comfy.model_management.get_all_torch_devices(exclude_current=False)
    return [d for d in devices if getattr(d, "type", None) not in ("cpu", None)]


def has_gpu() -> bool:
    """Return True when at least one non-CPU GPU device is visible."""
    return len(visible_gpu_devices()) >= 1


def is_available() -> bool:
    """Return True only when two or more GPU devices are visible to this instance."""
    return len(visible_gpu_devices()) > 1


def set_startup_primary_device(device: torch.device | None) -> None:
    """Record the startup default device (--default-device or gpu:0) and sync active primary."""
    global _STARTUP_PRIMARY_DEVICE, _ACTIVE_PRIMARY_DEVICE
    _STARTUP_PRIMARY_DEVICE = device
    _ACTIVE_PRIMARY_DEVICE = comfy.model_management.get_torch_device()


def startup_primary_device() -> torch.device:
    """Return the startup default device restored when Primary GPU is set to 'Default'."""
    if _STARTUP_PRIMARY_DEVICE is not None:
        return _STARTUP_PRIMARY_DEVICE
    gpus = visible_gpu_devices()
    if gpus:
        return gpus[0]
    return comfy.model_management.get_torch_device()


def active_primary_device() -> torch.device:
    """Return the currently active primary device across worker threads."""
    if _ACTIVE_PRIMARY_DEVICE is not None:
        return _ACTIVE_PRIMARY_DEVICE
    return comfy.model_management.get_torch_device()


def sync_thread_device() -> None:
    """Ensure the calling worker thread's active torch device matches the primary GPU."""
    target = _ACTIVE_PRIMARY_DEVICE
    if target is None or target.type in ("cpu", "mps"):
        return
    if comfy.model_management.get_torch_device() != target:
        comfy.model_management.set_torch_device(target)


def device_display_name(device: torch.device) -> str:
    """Return a readable '<Name>, <VRAM> GB' string for a visible GPU device."""
    try:
        props = None
        if device.type == "cuda":
            props = torch.cuda.get_device_properties(device)
        elif device.type == "xpu" and hasattr(torch, "xpu"):
            props = torch.xpu.get_device_properties(device)
        if props is not None:
            name = str(getattr(props, "name", "") or "").strip()
            total_bytes = getattr(props, "total_memory", 0) or 0
            if name and total_bytes > 0:
                gb = total_bytes / (1024 ** 3)
                vram_str = f"{round(gb)} GB" if gb >= 4.0 else f"{gb:.1f} GB"
                return f"{name}, {vram_str}"
            if name:
                return name
    except Exception:
        pass
    return str(device)


def device_choice_label(idx: int, device: torch.device) -> str:
    """Format a plain-string dropdown label for device selection."""
    desc = device_display_name(device)
    return f"gpu:{idx} - {desc}" if desc and desc != str(device) else f"gpu:{idx}"


def normalize_device_option(raw) -> str:
    """Normalize a display label, index, or canonical token into 'default', 'cpu', or 'gpu:N'."""
    if raw is None or isinstance(raw, bool):
        return "default"
    if isinstance(raw, int):
        return f"gpu:{raw}" if raw >= 0 else "default"
    s = str(raw).strip()
    low = s.lower()
    if low in ("", "default", "auto", "automatic", "none"):
        return "default"
    if low == "cpu":
        return "cpu"
    match = re.match(r"^(?:gpu\s*:\s*)?(\d+)(?:\s*(?:$|-|\())", s, re.IGNORECASE)
    if match:
        return f"gpu:{int(match.group(1))}"
    return low


def format_device_for_infotext(raw) -> str | None:
    canon = normalize_device_option(raw)
    if canon == "default":
        return None
    return canon


def resolve_device(raw, *, allow_cpu: bool = True, log_unavailable: bool = True) -> torch.device | None:
    """Resolve a setting value to a torch.device, returning None for 'default' or unavailable."""
    canon = normalize_device_option(raw)
    if canon == "default":
        return None
    if canon == "cpu":
        if not allow_cpu:
            if log_unavailable:
                logger.info("MultiGPU: CPU is not supported for this component, using Default.")
            return None
        return torch.device("cpu")
    if canon.startswith("gpu:"):
        try:
            idx = int(canon[4:])
        except ValueError:
            idx = -1
        gpus = visible_gpu_devices()
        if 0 <= idx < len(gpus):
            return gpus[idx]
        if log_unavailable:
            logger.info("MultiGPU: requested device %r is not available (%d GPU(s) visible), using Default.", raw, len(gpus))
        return None
    if log_unavailable:
        logger.info("MultiGPU: unrecognized device option %r, using Default.", raw)
    return None


def device_choices(include_cpu: bool = True, include_default: bool = True) -> list[str]:
    """Return plain-string dropdown choices for device settings."""
    choices: list[str] = []
    if include_default:
        choices.append("Default")
    if include_cpu:
        choices.append("CPU")
    for idx, dev in enumerate(visible_gpu_devices()):
        choices.append(device_choice_label(idx, dev))
    return choices


def cfg_split_choices() -> list[str]:
    """Return plain-string dropdown choices for MultiGPU CFG Split."""
    gpus = visible_gpu_devices()
    return ["Off"] + [f"{n} GPUs" for n in range(2, len(gpus) + 1)]


def cfg_split_max_gpus(p=None) -> int:
    """Resolve requested MultiGPU CFG Split GPU count (1 disables splitting)."""
    gpus = visible_gpu_devices()
    if len(gpus) < 2:
        return 1
    from modules import shared

    raw = getattr(p, "multigpu_cfg_split", None) if p is not None else None
    if raw is None:
        raw = getattr(shared.opts, "multigpu_cfg_split", "Off")
    if raw is None or raw is False:
        return 1
    if raw is True:
        return min(2, len(gpus))
    if isinstance(raw, int):
        return min(raw, len(gpus)) if raw >= 2 else 1
    s = str(raw).strip().lower()
    if s in ("", "off", "none", "false", "0", "1", "default"):
        return 1
    match = re.match(r"^(\d+)", s)
    if match:
        count = int(match.group(1))
        return min(count, len(gpus)) if count >= 2 else 1
    return 1


def settings_section():
    """Show Offloading / MultiGPU / Devices section whenever at least 1 GPU is visible."""
    if has_gpu():
        return ("multigpu", BAR_TITLE, "sd")
    return (None, BAR_TITLE, "sd")


def multigpu_only_settings_section():
    """Show 2+-GPU-only options (Primary GPU, CFG Split) only when 2+ GPUs are visible."""
    if is_available():
        return ("multigpu", BAR_TITLE, "sd")
    return (None, BAR_TITLE, "sd")


def gpu_summary_html() -> str:
    """Render compact HTML summary of visible GPUs and active primary device."""
    gpus = visible_gpu_devices()
    if not gpus:
        return ""
    primary = active_primary_device()
    multi = len(gpus) >= 2
    heading = f"Visible GPUs ({len(gpus)}):" if multi else "Visible GPU (1):"
    items = []
    for idx, dev in enumerate(gpus):
        label = html.escape(device_choice_label(idx, dev))
        badge = " <b>[Primary]</b>" if (multi and dev == primary) else ""
        items.append(f"<li><code>{label}</code>{badge}</li>")
    return (
        "<div class='settings-info'>"
        f"<strong>{heading}</strong>"
        f"<ul style='margin: 0.25em 0 0.5em 1.25em;'>{''.join(items)}</ul>"
        "</div>"
    )


def resolve_unet_device() -> torch.device:
    """Return effective initial load device for diffusion models."""
    default = active_primary_device()
    if not has_gpu():
        return default
    from modules import shared

    resolved = resolve_device(getattr(shared.opts, "sd_unet_device", "Default"), allow_cpu=True)
    return resolved if resolved is not None else default


def resolve_text_encoder_device() -> torch.device | None:
    """Return effective initial load device override for text encoders, or None for default."""
    if not has_gpu():
        return None
    from modules import shared

    return resolve_device(getattr(shared.opts, "sd_text_encoder_device", "Default"), allow_cpu=True)


def resolve_vae_device() -> torch.device | None:
    """Return effective initial load device override for VAEs, or None for default/CPU-VAE."""
    if not has_gpu():
        return None
    from modules import shared

    if getattr(shared.opts, "sd_vae_dtype", "Automatic") == "cpu":
        return None
    if getattr(comfy.cli_args.args, "cpu_vae", False):
        return None
    return resolve_device(getattr(shared.opts, "sd_vae_device", "Default"), allow_cpu=True)


# ---------------------------------------------------------------------------
# Patcher device retargeting (aligned with ComfyUI comfy_extras/nodes_multigpu)
# ---------------------------------------------------------------------------


def force_supported_compute_dtype(patcher, device: torch.device) -> None:
    """Cast compute dtype to one *device* supports; no-op if already supported."""
    if patcher is None or device is None:
        return
    weight_dtype = patcher.model_dtype()
    cast_dtype = comfy.model_management.unet_manual_cast(weight_dtype, device)
    if cast_dtype is None:
        return
    logger.info("MultiGPU: using %s compute dtype on %s (model weight dtype was %s).", cast_dtype, device, weight_dtype)
    patcher.set_model_compute_dtype(cast_dtype)


def _remember_base_devices(patcher, *, base_load_override=None, base_offload_override=None):
    if not hasattr(patcher.model, "_select_base_load_device"):
        patcher.model._select_base_load_device = base_load_override if base_load_override is not None else patcher.load_device
        patcher.model._select_base_offload_device = base_offload_override if base_offload_override is not None else patcher.offload_device


def _propagate_base_devices(src_model, dst_model):
    if hasattr(src_model, "_select_base_load_device") and not hasattr(dst_model, "_select_base_load_device"):
        dst_model._select_base_load_device = src_model._select_base_load_device
        dst_model._select_base_offload_device = src_model._select_base_offload_device


def _retarget_patcher(patcher, target_load_device, target_offload_device):
    if patcher.load_device == target_load_device:
        patcher.offload_device = target_offload_device
        return patcher
    src_model = patcher.model
    patcher = patcher.deepclone_multigpu(new_load_device=target_load_device)
    # deepclone_multigpu allocates a fresh untainted model; drop parent reference so the previous device model can be GC'd
    patcher.parent = None
    patcher.offload_device = target_offload_device
    _propagate_base_devices(src_model, patcher.model)
    if hasattr(patcher, "register_load_device"):
        patcher.register_load_device(patcher.load_device)
    return patcher


def _apply_patcher_device(patcher, resolved, *, base_load_override=None, base_offload_override=None):
    _remember_base_devices(patcher, base_load_override=base_load_override, base_offload_override=base_offload_override)
    base_load = base_load_override if base_load_override is not None else patcher.model._select_base_load_device
    base_offload = base_offload_override if base_offload_override is not None else patcher.model._select_base_offload_device

    target_load = base_load if resolved is None else resolved
    if target_load.type == "cpu":
        if patcher.is_dynamic():
            from modules_forge.unet_patcher import cast_to_archived_model_dtypes

            patcher = patcher.clone(disable_dynamic=True)
            if hasattr(patcher.model, "state_dict"):
                with torch.inference_mode(False):
                    cast_to_archived_model_dtypes(patcher.model)
                patcher.size = comfy.model_management.module_size(patcher.model)
            patcher.hook_backup = {}
            patcher.parent = None
        patcher.load_device = target_load
        patcher.offload_device = target_load
        return patcher
    if patcher.load_device.type == "cpu" and comfy.memory_management.aimdo_enabled:
        # Avoid pairing a plain non-dynamic ModelPatcher with dynamic-VRAM weights on CPU -> GPU.
        raise RuntimeError("reloading required to move model from CPU back to GPU under DynamicVRAM")
    return _retarget_patcher(patcher, target_load, base_offload)


def _prune_multigpu_collision(model, primary_device):
    multigpu_models = model.get_additional_models_with_key("multigpu")
    if not multigpu_models:
        return
    filtered = [m for m in multigpu_models if m.load_device != primary_device]
    if len(filtered) != len(multigpu_models):
        logger.info("MultiGPU: pruning MultiGPU clone on %s that collides with primary model.", primary_device)
        model.set_additional_models("multigpu", filtered)
        if hasattr(model, "match_multigpu_clones"):
            model.match_multigpu_clones()


def select_model_device(model, device_opt="default", *, base_load_override=None, base_offload_override=None):
    """Return a cloned UNet/DiT ModelPatcher routed to *device_opt*."""
    orig_inner = model.model
    model = model.clone()
    resolved = resolve_device(device_opt, allow_cpu=True)
    if resolved is None and normalize_device_option(device_opt) != "default":
        return model
    model = _apply_patcher_device(
        model,
        resolved,
        base_load_override=base_load_override,
        base_offload_override=base_offload_override,
    )
    if model.model is not orig_inner:
        model.parent = None
    eff_device = model.load_device
    if eff_device is not None:
        force_supported_compute_dtype(model, eff_device)
        _prune_multigpu_collision(model, eff_device)
    return model


def select_clip_device(clip, device_opt="default", *, base_load_override=None, base_offload_override=None):
    """Return a cloned CLIP routed to *device_opt* with cond_stage_model synced."""
    orig_inner = getattr(clip.patcher, "model", None)
    clip = clip.clone()
    resolved = resolve_device(device_opt, allow_cpu=True)
    if resolved is None and normalize_device_option(device_opt) != "default":
        return clip
    clip.patcher = _apply_patcher_device(
        clip.patcher,
        resolved,
        base_load_override=base_load_override,
        base_offload_override=base_offload_override,
    )
    if clip.patcher.model is not orig_inner:
        clip.patcher.parent = None
    clip.cond_stage_model = clip.patcher.model
    return clip


def select_vae_device(vae, device_opt="default", *, base_load_override=None, base_offload_override=None):
    """Return a copied VAE wrapper routed to *device_opt* (supports CPU offload)."""
    if vae is None or getattr(vae, "patcher", None) is None:
        return vae
    orig_inner = getattr(vae.patcher, "model", None)
    vae = copy.copy(vae)
    vae.patcher = vae.patcher.clone()
    resolved = resolve_device(device_opt, allow_cpu=True)
    if resolved is None and normalize_device_option(device_opt) != "default":
        return vae
    if not hasattr(vae, "_select_base_device"):
        vae._select_base_device = base_load_override if base_load_override is not None else vae.device
    if not hasattr(vae, "_select_base_dtype"):
        vae._select_base_dtype = getattr(vae, "vae_dtype", None)
    offload = base_offload_override if base_offload_override is not None else comfy.model_management.vae_offload_device()
    target_offload = torch.device("cpu") if (resolved is not None and resolved.type == "cpu") else offload
    vae.patcher = _apply_patcher_device(
        vae.patcher,
        resolved,
        base_load_override=base_load_override if base_load_override is not None else vae._select_base_device,
        base_offload_override=target_offload,
    )
    if vae.patcher.model is not orig_inner:
        vae.patcher.parent = None
    vae.first_stage_model = vae.patcher.model
    vae.device = vae.patcher.load_device if vae.patcher.load_device is not None else (vae._select_base_device if resolved is None else resolved)
    if getattr(vae.device, "type", None) == "cpu":
        cpu_dtype = comfy.model_management.vae_dtype(torch.device("cpu"), getattr(vae, "working_dtypes", [torch.float32]))
        if getattr(vae, "vae_dtype", None) != cpu_dtype:
            vae.vae_dtype = cpu_dtype
            if vae.first_stage_model is not None and not vae.patcher.is_dynamic() and hasattr(vae.first_stage_model, "to"):
                from modules_forge import forge_memory
                with torch.inference_mode(forge_memory.module_is_inference(vae.first_stage_model)), torch.no_grad():
                    vae.first_stage_model.to(device=torch.device("cpu"), dtype=cpu_dtype)
    else:
        base_dtype = getattr(vae, "_select_base_dtype", None)
        if base_dtype is not None and getattr(vae, "vae_dtype", None) != base_dtype:
            vae.vae_dtype = base_dtype
            if vae.first_stage_model is not None and not vae.patcher.is_dynamic() and hasattr(vae.first_stage_model, "to"):
                from modules_forge import forge_memory
                with torch.inference_mode(forge_memory.module_is_inference(vae.first_stage_model)), torch.no_grad():
                    vae.first_stage_model.to(dtype=base_dtype)
    return vae


# ---------------------------------------------------------------------------
# Runtime primary GPU switching & active sd_model device reconciliation
# ---------------------------------------------------------------------------


def apply_primary_device(option_val=None) -> bool:
    """Switch the active primary GPU at runtime and reload the active checkpoint if needed."""
    global _ACTIVE_PRIMARY_DEVICE
    from modules import devices, sd_models, shared
    from modules_forge import anima38b, forge_memory

    if not is_available():
        return False

    if option_val is None:
        option_val = getattr(shared.opts, "sd_primary_gpu", "Default")

    resolved = resolve_device(option_val, allow_cpu=False)
    target = resolved if resolved is not None else startup_primary_device()
    current = active_primary_device()
    if target == current:
        sync_thread_device()
        return False

    print(f"Switching primary GPU: {current} -> {target}")
    try:
        comfy.model_management.unload_all_models()
    finally:
        forge_memory.drop_unloaded_models()
        anima38b.clear_cache()

    comfy.model_management.soft_empty_cache(force=True)
    comfy.model_management.set_torch_device(target)
    _ACTIVE_PRIMARY_DEVICE = target
    try:
        comfy.model_management.total_vram = comfy.model_management.get_total_memory(target) / (1024 * 1024)
    except Exception:
        pass
    devices.set_device(target)

    if sd_models.model_data.sd_model is not None:
        sd_models.reload_model_weights(forced_reload=True)
    return True


def on_primary_device_change():
    return apply_primary_device()


def _update_forge_holders(sd_model, attr, value):
    for holder_name in ("forge_objects", "forge_objects_original", "forge_objects_after_applying_lora"):
        holder = getattr(sd_model, holder_name, None)
        if holder is not None and hasattr(holder, attr):
            setattr(holder, attr, value)


def _needs_retarget(patcher, target_device):
    return patcher is not None and target_device is not None and getattr(patcher, "load_device", None) != target_device


def apply_component_devices(sd_model) -> bool:
    """Reconcile sd_model component devices (UNet, TE, VAE) with current Settings."""
    if sd_model is None or not has_gpu():
        return False

    from modules import sd_models, sd_vae, shared
    from modules_forge import forge_loader, forge_memory, forge_model, torch_compile

    sync_thread_device()
    orig = getattr(sd_model, "forge_objects_original", None) or getattr(sd_model, "forge_objects", None)
    if orig is None:
        return False

    unet_opt = getattr(shared.opts, "sd_unet_device", "Default")
    te_opt = getattr(shared.opts, "sd_text_encoder_device", "Default")
    vae_opt = getattr(shared.opts, "sd_vae_device", "Default")

    target_unet = resolve_device(unet_opt, allow_cpu=True) or active_primary_device()
    target_te = resolve_device(te_opt, allow_cpu=True) or comfy.model_management.text_encoder_device()
    cpu_vae_active = (
        getattr(shared.opts, "sd_vae_dtype", "Automatic") == "cpu"
        or getattr(comfy.cli_args.args, "cpu_vae", False)
        or getattr(getattr(orig, "vae", None), "_cpu_dtype_override", False)
    )
    target_vae = None if cpu_vae_active else (resolve_device(vae_opt, allow_cpu=True) or comfy.model_management.vae_device())

    cur_unet = getattr(orig, "unet", None)
    cur_clip = getattr(orig, "clip", None)
    cur_vae = getattr(orig, "vae", None)
    cur_audio_vae = getattr(orig, "audio_vae", None)

    need_unet = _needs_retarget(cur_unet, target_unet)
    need_te = cur_clip is not None and getattr(cur_clip, "patcher", None) is not None and _needs_retarget(cur_clip.patcher, target_te)
    need_vae = cur_vae is not None and getattr(cur_vae, "patcher", None) is not None and _needs_retarget(cur_vae.patcher, target_vae)
    need_audio_vae = cur_audio_vae is not None and getattr(cur_audio_vae, "patcher", None) is not None and _needs_retarget(cur_audio_vae.patcher, target_vae)

    if not (need_unet or need_te or need_vae or need_audio_vae):
        return False

    def _needs_cpu_to_gpu_reload(patcher, target_dev):
        return (
            comfy.memory_management.aimdo_enabled
            and patcher is not None
            and target_dev is not None
            and getattr(getattr(patcher, "load_device", None), "type", None) == "cpu"
            and target_dev.type != "cpu"
        )

    if any(
        _needs_cpu_to_gpu_reload(p, d)
        for needed, p, d in (
            (need_unet, cur_unet, target_unet),
            (need_te, getattr(cur_clip, "patcher", None), target_te),
            (need_vae, getattr(cur_vae, "patcher", None), target_vae),
            (need_audio_vae, getattr(cur_audio_vae, "patcher", None), target_vae),
        )
        if needed
    ):
        logger.warning("MultiGPU: cannot hot-retarget component device cleanly (reloading required to move model from CPU back to GPU under DynamicVRAM); reloading active checkpoint.")
        sd_models.reload_model_weights(forced_reload=True)
        return True

    changed = False
    is_native = isinstance(sd_model, forge_model.NativeModel)
    try:
        if need_unet:
            cached_dual = getattr(sd_model, "_dual_expert_cache", None)
            if cached_dual is not None:
                try:
                    with forge_memory.match_inference_mode(cached_dual[1]):
                        forge_memory.unload_patcher(cached_dual[1])
                except Exception:
                    pass
                sd_model._dual_expert_cache = None
            with forge_memory.match_inference_mode(cur_unet):
                forge_memory.unload_patcher(cur_unet)
                new_unet = select_model_device(
                    cur_unet,
                    unet_opt,
                    base_load_override=active_primary_device(),
                    base_offload_override=comfy.model_management.unet_offload_device(),
                )
                topts = new_unet.model_options.get("transformer_options")
                if isinstance(topts, dict):
                    topts.pop("optimized_attention_override", None)
                forge_loader.apply_attention_override(new_unet)
                sd_model.attention_kernel = getattr(new_unet, "attention_kernel", None)
                _update_forge_holders(sd_model, "unet", new_unet)
                if getattr(sd_model, "model", None) is not None and hasattr(sd_model.model, "diffusion_model"):
                    sd_model.model.diffusion_model = new_unet.model.diffusion_model
                sd_model.compile_state = None
                torch_compile.mark(
                    new_unet,
                    torch_compile.capable(cur_unet) and not new_unet.is_dynamic() and new_unet.load_device.type != "cpu",
                )
                changed = True

        if need_te:
            try:
                from modules_forge import anima38b
                anima38b.clear_cache()
            except Exception:
                pass
            with forge_memory.match_inference_mode(cur_clip):
                forge_memory.unload_patcher(cur_clip.patcher)
                new_clip = select_clip_device(
                    cur_clip,
                    te_opt,
                    base_load_override=comfy.model_management.text_encoder_device(),
                    base_offload_override=comfy.model_management.text_encoder_offload_device(),
                )
                _update_forge_holders(sd_model, "clip", new_clip)
                if is_native:
                    sd_model.cond_stage_model = new_clip
                elif new_clip.cond_stage_model is not cur_clip.cond_stage_model:
                    forge_loader.rebuild_classic_clip_wrappers(sd_model)
                from modules import sd_text_encoder
                if getattr(sd_text_encoder, "current_text_encoder", None) is not None and getattr(sd_text_encoder.current_text_encoder, "clip_model", None) is cur_clip:
                    sd_text_encoder.current_text_encoder.clip_model = new_clip
                changed = True

        if need_vae:
            with forge_memory.match_inference_mode(cur_vae):
                forge_memory.unload_patcher(cur_vae.patcher)
                new_vae = select_vae_device(
                    cur_vae,
                    vae_opt,
                    base_load_override=comfy.model_management.vae_device(),
                    base_offload_override=comfy.model_management.vae_offload_device(),
                )
                _update_forge_holders(sd_model, "vae", new_vae)
                sd_model.first_stage_model = new_vae.first_stage_model
                sd_vae.apply_vae_reflective_padding(new_vae)
                changed = True

        if need_audio_vae:
            with forge_memory.match_inference_mode(cur_audio_vae):
                forge_memory.unload_patcher(cur_audio_vae.patcher)
                new_audio_vae = select_vae_device(
                    cur_audio_vae,
                    vae_opt,
                    base_load_override=comfy.model_management.vae_device(),
                    base_offload_override=comfy.model_management.vae_offload_device(),
                )
                _update_forge_holders(sd_model, "audio_vae", new_audio_vae)
                changed = True
    except RuntimeError as e:
        logger.warning("MultiGPU: cannot hot-retarget component device cleanly (%s); reloading active checkpoint.", e)
        sd_models.reload_model_weights(forced_reload=True)
        return True

    if changed:
        if (need_unet or need_te) and hasattr(sd_model, "current_lora_hash"):
            sd_model.current_lora_hash = None
        if hasattr(sd_model, "load_settings") and isinstance(sd_model.load_settings, dict):
            sd_model.load_settings["sd_unet_device"] = normalize_device_option(unet_opt)
            sd_model.load_settings["sd_text_encoder_device"] = normalize_device_option(te_opt)
            sd_model.load_settings["sd_vae_device"] = normalize_device_option(vae_opt)

    return changed


def on_component_device_change():
    from modules import sd_models
    return apply_component_devices(sd_models.model_data.sd_model)


# ---------------------------------------------------------------------------
# MultiGPU CFG Split & infotext
# ---------------------------------------------------------------------------


def apply_cfg_split(p, unet):
    """Attach MultiGPU CFG Split deepclones to *unet* when configured and >= 2 GPUs exist."""
    max_gpus = cfg_split_max_gpus(p)
    if max_gpus <= 1 or unet is None:
        return unet
    if getattr(getattr(unet, "load_device", None), "type", None) == "cpu":
        return unet
    try:
        cloned = comfy.multigpu.create_multigpu_deepclones(unet, max_gpus, reuse_loaded=True)
    except RuntimeError as e:
        logger.warning("MultiGPU CFG Split skipped: %s", e)
        return unet

    clones = cloned.get_additional_models_with_key("multigpu")
    if clones:
        from modules_forge import dynamic_vram
        dynamic_vram.track_extra(clones)
        if p is not None and getattr(p, "extra_generation_params", None) is not None:
            p.extra_generation_params["MultiGPU CFG split"] = 1 + len(clones)
    return cloned


def infotext_devices(sd_model) -> dict[str, str]:
    """Return non-default per-component device overrides for generation infotext."""
    if not has_gpu():
        return {}
    from modules import shared

    out: dict[str, str] = {}
    pairs = (
        ("Model device", "sd_unet_device", True),
        ("Text encoder device", "sd_text_encoder_device", True),
        ("VAE device", "sd_vae_device", True),
    )
    for label, key, allow_cpu in pairs:
        raw = getattr(shared.opts, key, "Default")
        canon = format_device_for_infotext(raw)
        if canon is None:
            continue
        resolved = resolve_device(canon, allow_cpu=allow_cpu, log_unavailable=False)
        if resolved is not None:
            out[label] = canon
    return out


def load_settings() -> dict[str, str]:
    """Return device/offloading load-setting fields whenever >= 1 GPU is visible."""
    if not has_gpu():
        return {}
    from modules import shared

    return {
        "primary_device": str(active_primary_device()),
        "sd_unet_device": normalize_device_option(getattr(shared.opts, "sd_unet_device", "Default")),
        "sd_text_encoder_device": normalize_device_option(getattr(shared.opts, "sd_text_encoder_device", "Default")),
        "sd_vae_device": normalize_device_option(getattr(shared.opts, "sd_vae_device", "Default")),
    }


# ---------------------------------------------------------------------------
# Conditional Top-Bar Accordion (created when >= 1 GPU is visible)
# ---------------------------------------------------------------------------


def create_quick_bar(settings) -> None:
    """Create the collapsible top Offloading / MultiGPU / Devices bar when >= 1 GPU is visible."""
    global _quick_bar_accordion, _quick_bar_status, _quick_bar_hide_btn
    _quick_bar_accordion = None
    _quick_bar_status = None
    _quick_bar_hide_btn = None
    if not has_gpu():
        return
    import gradio as gr
    from modules import shared
    from modules.ui_components import FormRow

    show_bar = bool(getattr(shared.opts, "multigpu_show_bar", False))
    with gr.Accordion(BAR_TITLE, open=False, visible=show_bar, elem_id="multigpu_bar") as bar:
        _quick_bar_accordion = bar
        with gr.Row(elem_id="multigpu_bar_header"):
            _quick_bar_status = gr.HTML(value=gpu_summary_html(), elem_id="multigpu_bar_status", scale=8)
            _quick_bar_hide_btn = gr.Button(
                "Hide bar",
                size="sm",
                scale=0,
                min_width=95,
                elem_id="multigpu_bar_hide",
            )
        with FormRow():
            for key in OPTION_KEYS:
                if key in settings.quicksettings_names:
                    continue
                info = shared.opts.data_labels.get(key)
                if info is None or info.section[0] is None:
                    continue
                comp_args = info.component_args() if callable(info.component_args) else dict(info.component_args or {})
                cur_val = getattr(shared.opts, key)
                choices = comp_args.get("choices") or []
                if key != "multigpu_cfg_split" and isinstance(cur_val, str) and choices and cur_val not in choices:
                    canon = normalize_device_option(cur_val)
                    matched = next((c for c in choices if normalize_device_option(c) == canon), None)
                    if matched is not None:
                        cur_val = matched
                comp = gr.Dropdown(
                    label=info.label,
                    value=cur_val,
                    elem_id=f"multigpu_bar_{key}",
                    **comp_args,
                )
                comp.change(
                    fn=lambda value, key=key: settings.run_settings_single(value, key=key),
                    inputs=[comp],
                    outputs=[comp, settings.text_settings],
                    show_progress=False,
                )


def bind_demo(demo, settings, load_hooks=None) -> None:
    """Refresh status HTML, sync top-bar visibility, and wire Hide bar on load and changes."""
    if not has_gpu():
        return
    import gradio as gr
    from modules import shared

    status_outputs = []
    if _quick_bar_status is not None and getattr(_quick_bar_status, "_id", None) in demo.blocks:
        status_outputs.append(_quick_bar_status)
    settings_status = settings.component_dict.get("multigpu_status")
    if settings_status is not None and getattr(settings_status, "_id", None) in demo.blocks:
        status_outputs.append(settings_status)

    bar_in_demo = _quick_bar_accordion is not None and getattr(_quick_bar_accordion, "_id", None) in demo.blocks
    hide_btn_in_demo = _quick_bar_hide_btn is not None and getattr(_quick_bar_hide_btn, "_id", None) in demo.blocks
    show_cb = settings.component_dict.get("multigpu_show_bar")
    show_cb_in_demo = show_cb is not None and getattr(show_cb, "_id", None) in demo.blocks
    text_settings_in_demo = getattr(getattr(settings, "text_settings", None), "_id", None) in demo.blocks

    refresh_outputs = list(status_outputs) + ([_quick_bar_accordion] if bar_in_demo else [])
    if refresh_outputs:
        def _refresh_ui():
            html_val = gpu_summary_html()
            vals = [html_val for _ in status_outputs]
            if bar_in_demo:
                vals.append(gr.update(visible=bool(getattr(shared.opts, "multigpu_show_bar", False))))
            return vals[0] if len(vals) == 1 else tuple(vals)

        def _refresh_ui_on_load():
            html_val = gpu_summary_html()
            vals = [
                gr.skip() if getattr(comp, "value", None) == html_val else html_val
                for comp in status_outputs
            ]
            if bar_in_demo:
                show_bar = bool(getattr(shared.opts, "multigpu_show_bar", False))
                vals.append(
                    gr.skip() if getattr(_quick_bar_accordion, "visible", None) is show_bar
                    else gr.update(visible=show_bar)
                )
            return vals[0] if len(vals) == 1 else tuple(vals)

        if text_settings_in_demo:
            settings.text_settings.change(fn=_refresh_ui, inputs=[], outputs=refresh_outputs, show_progress=False)
        if load_hooks is not None:
            load_hooks.append({
                "fn": _refresh_ui_on_load,
                "inputs": [],
                "outputs": refresh_outputs,
            })
        else:
            demo.load(fn=_refresh_ui, inputs=[], outputs=refresh_outputs, queue=False, show_progress=False)

    if hide_btn_in_demo and bar_in_demo:
        hide_outputs = [_quick_bar_accordion]
        if text_settings_in_demo:
            hide_outputs.append(settings.text_settings)
        if show_cb_in_demo:
            hide_outputs.append(show_cb)

        def _hide_bar():
            if not shared.cmd_opts.freeze_settings:
                shared.opts.set("multigpu_show_bar", False)
                shared.opts.save(shared.config_filename)
            vals = [gr.update(visible=False)]
            if text_settings_in_demo:
                vals.append(shared.opts.dumpjson())
            if show_cb_in_demo:
                vals.append(False)
            return vals[0] if len(vals) == 1 else tuple(vals)

        _quick_bar_hide_btn.click(
            fn=_hide_bar,
            inputs=[],
            outputs=hide_outputs,
            show_progress=False,
        )
