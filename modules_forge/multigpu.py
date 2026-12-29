"""MultiGPU device selection, per-component placement, and CFG work-splitting for reForge."""

from __future__ import annotations

import copy
import html
import importlib
import inspect
import logging
import math
import re
import sys
from typing import Any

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

DEVICE_OPTION_KEYS = (
    "sd_primary_gpu",
    "sd_unet_device",
    "sd_text_encoder_device",
    "sd_vae_device",
)

OPTION_KEYS = (
    "sd_primary_gpu",
    "sd_unet_device",
    "sd_text_encoder_device",
    "sd_vae_device",
    "multigpu_cfg_split",
    "multigpu_shard_mode",
    "multigpu_te_shard_mode",
)

MULTIGPU_ONLY_KEYS = (
    "sd_primary_gpu",
    "multigpu_cfg_split",
    "multigpu_shard_mode",
    "multigpu_te_shard_mode",
)

SHARD_MODE_CHOICES = [
    "Off",
    "Auto (Overflow + Speed)",
    "Auto (Overflow Only)",
    "Virtual VRAM Pool (Tier 1)",
    "Pipeline Parallel (Tier 2)",
    "Tensor Parallel (Tier 3)",
]

TE_SHARD_MODE_CHOICES = [
    "Off",
    "Auto",
    "Pipeline Parallel",
    "Tensor Parallel",
]

PP_MICROBATCH_CHOICES = [
    "Auto (1F1B CFG/Batch/Tiles)",
    "Force Split",
    "Sequential (VRAM only)",
]

TP_BALANCE_CHOICES = [
    "Auto (Proportional / Asymmetric)",
    "Uniform",
]

CPU_OFFLOAD_MODE_CHOICES = [
    "Auto (Overflow to CPU)",
    "Off (GPUs Only)",
    "Force Hybrid (GPUs + CPU Budget)",
]

_STARTUP_PRIMARY_DEVICE: torch.device | None = None
_ACTIVE_PRIMARY_DEVICE: torch.device | None = None
_P2P_CACHE: dict[tuple[int, int], bool] = {}

_PP_SUPPORTED_FAMILY_PREFIXES = (
    "moss",
    "flux",
    "chroma",
    "qwenimage",
    "qwen_image",
    "krea2",
    "anima",
    "cosmospredict2",
    "wan",
    "ltx",
    "ideogram4",
    "minimax_h3",
    "acemusicflash",
    "ace_music_flash",
    "sd3",
    "lumina",
    "hidream",
    "hunyuan",
    "sdxl",
    "sd15",
    "sd20",
    "unetmodel",
    "llama",
    "qwen35",
    "gemma",
    "museglimmer",
)

_TP_SUPPORTED_FAMILY_PREFIXES = (
    "moss",
    "flux",
    "chroma",
    "qwenimage",
    "qwen_image",
    "krea2",
    "anima",
    "cosmospredict2",
    "wan",
    "ltx",
    "ideogram4",
    "minimax_h3",
    "sd3",
    "lumina",
    "hidream",
    "hunyuandit",
    "hunyuanvideo",
    "hunyuanimage",
    "llama",
    "qwen35",
    "gemma",
    "museglimmer",
)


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


def clear_p2p_cache() -> None:
    """Clear cached pairwise CUDA P2P accessibility results (primarily for tests)."""
    _P2P_CACHE.clear()


def can_p2p(src: torch.device, dst: torch.device) -> bool:
    """Return True if *src* can access *dst* via CUDA P2P without ever initializing CUDA."""
    if src is None or dst is None:
        return False
    if isinstance(src, str):
        src = torch.device(src)
    if isinstance(dst, str):
        dst = torch.device(dst)
    if getattr(src, "type", None) != "cuda" or getattr(dst, "type", None) != "cuda":
        return False
    src_idx = src.index
    dst_idx = dst.index
    if src_idx is None or dst_idx is None or src_idx == dst_idx:
        return False
    key = (int(src_idx), int(dst_idx))
    cached = _P2P_CACHE.get(key)
    if cached is not None:
        return cached
    if not (torch.cuda.is_initialized() and torch.cuda.is_available()):
        return False
    try:
        supported = bool(torch.cuda.can_device_access_peer(key[0], key[1]))
    except Exception:
        supported = False
    _P2P_CACHE[key] = supported
    return supported


def p2p_access_matrix(devices=None) -> dict[tuple[int, int], bool]:
    """Return pairwise CUDA P2P access flags for visible (or given) CUDA devices.

    Never initializes CUDA: returns an empty dict when CUDA is not initialized and no
    pairwise entries are cached.
    """
    devs = visible_gpu_devices() if devices is None else list(devices)
    cuda_devs = [d for d in devs if getattr(d, "type", None) == "cuda" and d.index is not None]
    if len(cuda_devs) < 2:
        return {}
    cuda_ready = bool(torch.cuda.is_initialized() and torch.cuda.is_available())
    matrix: dict[tuple[int, int], bool] = {}
    for src in cuda_devs:
        for dst in cuda_devs:
            if src.index == dst.index:
                continue
            key = (int(src.index), int(dst.index))
            if key in _P2P_CACHE:
                matrix[key] = _P2P_CACHE[key]
            elif cuda_ready:
                matrix[key] = can_p2p(src, dst)
    return matrix


def normalize_shard_mode(raw) -> str:
    """Normalize MultiGPU VRAM sharding mode into a canonical token."""
    if raw is None or raw is False:
        return "off"
    if raw is True:
        return "auto"
    s = str(raw).strip().lower()
    if s in ("", "off", "none", "false", "disabled", "0"):
        return "off"
    if s in ("auto", "automatic", "auto (overflow + speed)", "auto_speed"):
        return "auto"
    if s in ("auto (overflow only)", "auto_overflow", "overflow", "overflow only"):
        return "auto_overflow"
    if s in ("virtual vram pool (tier 1)", "virtual vram pool", "tier1", "tier 1", "offload", "pool", "vram_pool"):
        return "tier1"
    if s in ("pipeline parallel (tier 2)", "pipeline parallel", "tier2", "tier 2", "pp", "pipeline"):
        return "tier2"
    if s in ("tensor parallel (tier 3)", "tensor parallel", "tier3", "tier 3", "tp", "tensor"):
        return "tier3"
    return "off"


def normalize_te_shard_mode(raw) -> str:
    """Normalize MultiGPU Text Encoder sharding mode into 'off' | 'auto' | 'pp' | 'tp'."""
    if raw is None or raw is False:
        return "off"
    if raw is True:
        return "auto"
    s = str(raw).strip().lower()
    if s in ("", "off", "none", "false", "disabled", "0"):
        return "off"
    if s in ("auto", "automatic"):
        return "auto"
    if s in ("pipeline parallel", "pipeline", "pp", "tier2", "tier 2"):
        return "pp"
    if s in ("tensor parallel", "tensor", "tp", "tier3", "tier 3"):
        return "tp"
    return "off"


def normalize_pp_microbatch(raw) -> str:
    """Normalize Pipeline Parallel microbatching mode into 'auto' | 'force_split' | 'sequential'."""
    if raw is False:
        return "sequential"
    if raw is None or raw is True:
        return "auto"
    s = str(raw).strip().lower()
    if s in ("", "auto", "automatic", "auto (1f1b cfg/batch/tiles)", "1f1b"):
        return "auto"
    if s in ("force split", "force_split", "force", "split"):
        return "force_split"
    if s in ("sequential (vram only)", "sequential", "vram only", "vram_only", "off", "none", "0"):
        return "sequential"
    return "auto"


def normalize_tp_balance(raw) -> str:
    """Normalize Tensor Parallel GPU balance mode into 'auto' | 'uniform'."""
    if raw is None or isinstance(raw, bool):
        return "auto"
    s = str(raw).strip().lower()
    if s in ("", "auto", "automatic", "auto (proportional / asymmetric)", "proportional", "asymmetric"):
        return "auto"
    if s in ("uniform", "equal", "symmetric"):
        return "uniform"
    return "auto"


def normalize_shard_devices_option(raw) -> str:
    """Normalize MultiGPU shard devices setting into 'auto' or deduplicated 'gpu:N,...' tokens."""
    if raw is None or isinstance(raw, bool):
        return "auto"
    if isinstance(raw, (list, tuple)):
        tokens = [str(item).strip() for item in raw if item is not None and str(item).strip()]
        if not tokens:
            return "auto"
    else:
        s = str(raw).strip()
        low = s.lower()
        if low in ("", "auto", "auto (all gpus)", "all", "default", "automatic"):
            return "auto"
        tokens = [tok.strip() for tok in s.split(",") if tok.strip()]
    out: list[str] = []
    for tok in tokens:
        canon = normalize_device_option(tok)
        if canon not in out:
            out.append(canon)
    return ",".join(out) if out else "auto"


def normalize_tp_balance_setting(raw) -> str:
    """Normalize MultiGPU TP balance setting, preserving explicit custom ratios like '2:1'."""
    if raw is None or isinstance(raw, bool):
        return "auto"
    if isinstance(raw, str):
        s = raw.strip()
        parts = [tok.strip() for tok in re.split(r"[:,\s/]+", s) if tok.strip()]
        if len(parts) >= 2:
            try:
                weights = [float(tok) for tok in parts]
            except ValueError:
                weights = []
            if len(weights) >= 2 and all(w > 0 for w in weights):
                return ":".join(f"{w:g}" for w in weights)
    return normalize_tp_balance(raw)


def normalize_vram_pool_reserve_mb(raw=None) -> int:
    """Normalize Virtual VRAM / PP reserve setting to a non-negative integer MiB value (default 512)."""
    if raw is None:
        return 512
    try:
        val = float(raw)
        if not math.isfinite(val):
            return 512
        return max(0, int(val))
    except (TypeError, ValueError, OverflowError):
        return 512


def vram_pool_reserve_bytes() -> int:
    """Return Virtual VRAM peer headroom reserve in bytes (default 512 MiB)."""
    try:
        from modules import shared
        raw = getattr(shared.opts, "multigpu_vram_pool_reserve_mb", 512)
    except Exception:
        raw = 512
    return normalize_vram_pool_reserve_mb(raw) * 1024 * 1024


def normalize_cpu_offload_mode(raw) -> str:
    """Normalize MultiGPU CPU offload mode into 'auto' | 'off' | 'force_hybrid'."""
    if raw is False:
        return "off"
    if raw is None or raw is True:
        return "auto"
    s = str(raw).strip().lower()
    if s in ("", "auto", "automatic", "auto (overflow to cpu)", "overflow", "default"):
        return "auto"
    if s in ("off", "none", "false", "disabled", "0", "off (gpus only)", "gpus only", "gpu_only", "gpu only"):
        return "off"
    if s in ("force_hybrid", "force hybrid", "force hybrid (gpus + cpu budget)", "hybrid", "force", "always"):
        return "force_hybrid"
    return "auto"


def resolve_cpu_offload_mode(p=None) -> str:
    """Resolve effective MultiGPU CPU offload mode ('auto' | 'off' | 'force_hybrid')."""
    raw = getattr(p, "multigpu_cpu_offload_mode", None) if p is not None else None
    if raw is None:
        try:
            from modules import shared
            raw = getattr(shared.opts, "multigpu_cpu_offload_mode", "Auto (Overflow to CPU)")
        except Exception:
            raw = "Auto (Overflow to CPU)"
    return normalize_cpu_offload_mode(raw)


def _raw_max_vram_per_gpu_opt(p=None):
    raw = getattr(p, "multigpu_max_vram_per_gpu_gb", None) if p is not None else None
    if raw is None:
        try:
            from modules import shared
            raw = getattr(shared.opts, "multigpu_max_vram_per_gpu_gb", "")
        except Exception:
            raw = ""
    return raw


def parse_max_vram_per_gpu_bytes(raw=None, num_devices: int | None = None) -> list[int | None] | None:
    """Parse per-GPU usable model VRAM cap in GiB into a list of byte limits (or None when uncapped).

    - Empty string, None, '0', 'auto', or invalid inputs return None (automatic free VRAM minus reserve).
    - Single positive number (e.g. '12' or 12.5) caps every GPU (broadcast to *num_devices* when given).
    - Comma-separated values (e.g. '20,10' or '20,0') set asymmetric caps matching shard device order
      ('0' / 'auto' leaves that GPU uncapped as None).
    """
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val) or val < 0:
            logger.warning("MultiGPU: invalid multigpu_max_vram_per_gpu_gb value %r; using automatic VRAM limits.", raw)
            return None
        if val == 0:
            return None
        cap_bytes = int(round(val * (1024 ** 3)))
        if cap_bytes <= 0:
            return None
        if num_devices is None:
            return [cap_bytes]
        n = int(num_devices)
        return [cap_bytes] * n if n > 0 else None

    if isinstance(raw, (list, tuple)):
        tokens = [str(item).strip() for item in raw if item is not None and str(item).strip()]
        if not tokens:
            return None
    else:
        s = str(raw).strip()
        low = s.lower()
        if low in ("", "0", "0.0", "auto", "none", "off", "default", "unlimited"):
            return None
        tokens = [tok.strip() for tok in s.split(",") if tok.strip()]
        if not tokens:
            return None

    parsed: list[int | None] = []
    for tok in tokens:
        tok_low = tok.lower()
        if tok_low in ("auto", "none", "default", "unlimited"):
            parsed.append(None)
            continue
        try:
            val = float(tok)
        except ValueError:
            logger.warning("MultiGPU: invalid multigpu_max_vram_per_gpu_gb value %r; using automatic VRAM limits.", raw)
            return None
        if not math.isfinite(val) or val < 0:
            logger.warning("MultiGPU: invalid multigpu_max_vram_per_gpu_gb value %r; using automatic VRAM limits.", raw)
            return None
        if val == 0:
            parsed.append(None)
        else:
            cap_bytes = int(round(val * (1024 ** 3)))
            parsed.append(cap_bytes if cap_bytes > 0 else None)

    if not parsed or all(v is None for v in parsed):
        return None
    if num_devices is not None:
        n = int(num_devices)
        if n <= 0:
            return None
        if len(parsed) == 1:
            return [parsed[0]] * n
        aligned = list(parsed[:n])
        if len(aligned) < n:
            aligned.extend([None] * (n - len(aligned)))
        if all(v is None for v in aligned):
            return None
        return aligned
    return parsed


def normalize_max_vram_per_gpu_option(raw) -> str:
    """Normalize multigpu_max_vram_per_gpu_gb into a canonical string ('' when uncapped)."""
    parsed = parse_max_vram_per_gpu_bytes(raw)
    if not parsed:
        return ""
    return ",".join("0" if b is None else f"{b / (1024 ** 3):.9g}" for b in parsed)


def resolve_max_vram_per_gpu_list(
    devices: list[torch.device],
    p=None,
    raw_opt=None,
) -> list[int | None] | None:
    """Resolve positional per-GPU byte caps aligned to *devices* order (or None if uncapped)."""
    devs = [torch.device(d) if isinstance(d, str) else d for d in (devices or ()) if d is not None]
    if not devs:
        return None
    raw = _raw_max_vram_per_gpu_opt(p) if raw_opt is None else raw_opt
    return parse_max_vram_per_gpu_bytes(raw, num_devices=len(devs))


def resolve_max_vram_per_gpu_bytes(
    devices: list[torch.device],
    p=None,
    raw_opt=None,
) -> dict[torch.device, int]:
    """Resolve per-device explicit usable VRAM caps in bytes matching *devices* order."""
    devs = [torch.device(d) if isinstance(d, str) else d for d in (devices or ()) if d is not None]
    parsed = resolve_max_vram_per_gpu_list(devs, p=p, raw_opt=raw_opt)
    if not parsed:
        return {}
    return {dev: int(cap) for dev, cap in zip(devs, parsed) if cap is not None}


def _query_usable_gpu_budgets(
    devices: list[torch.device],
    *,
    p=None,
    reserve_bytes: int | None = None,
    free_memory_fn=None,
    max_vram_per_gpu_bytes=None,
) -> tuple[list[int | None], bool]:
    """Return ``(per_device_usable_budgets, known_budgets)`` without initializing CUDA.

    Each entry is an ``int`` byte budget when known (from real initialized CUDA free memory,
    mocked ``get_free_memory`` / ``free_memory_fn``, or explicit ``multigpu_max_vram_per_gpu_gb``),
    or ``None`` when unknown (e.g. CPU-only tests without CUDA and without explicit caps).
    """
    devs = [torch.device(d) if isinstance(d, str) else d for d in (devices or ()) if d is not None]
    if not devs:
        return ([], False)

    res_b = vram_pool_reserve_bytes() if reserve_bytes is None else max(0, int(reserve_bytes))
    caps = (
        max_vram_per_gpu_bytes
        if max_vram_per_gpu_bytes is not None
        else resolve_max_vram_per_gpu_list(devs, p=p)
    )
    gfm = comfy.model_management.get_free_memory
    is_real_gfm = (
        getattr(gfm, "__module__", None) == "comfy.model_management"
        and getattr(gfm, "__name__", None) == "get_free_memory"
    )
    cuda_ready = bool(torch.cuda.is_initialized() and torch.cuda.is_available())

    def _cap_at(dev: torch.device, idx: int) -> int | None:
        if caps is None:
            return None
        if isinstance(caps, int):
            return caps if caps > 0 else None
        if isinstance(caps, dict):
            val = caps.get(dev)
            if val is None:
                val = caps.get(str(dev))
            return int(val) if (val is not None and int(val) > 0) else None
        if isinstance(caps, (list, tuple)):
            if not caps:
                return None
            val = caps[0] if len(caps) == 1 else (caps[idx] if idx < len(caps) else None)
            return int(val) if (val is not None and int(val) > 0) else None
        return None

    budgets: list[int | None] = []
    for idx, dev in enumerate(devs):
        cap = _cap_at(dev, idx)
        usable: int | None = None
        if free_memory_fn is not None:
            usable = max(0, int(free_memory_fn(dev)) - res_b)
        elif not is_real_gfm:
            try:
                usable = max(0, int(gfm(dev)) - res_b)
            except Exception:
                usable = None
        elif dev.type == "cuda":
            if cuda_ready:
                try:
                    usable = max(0, int(gfm(dev)) - res_b)
                except Exception:
                    usable = None
        elif dev.type not in ("cpu", "meta"):
            try:
                usable = max(0, int(gfm(dev)) - res_b)
            except Exception:
                usable = None

        if cap is not None:
            usable = min(usable, cap) if usable is not None else cap
        budgets.append(usable)

    return (budgets, any(b is not None for b in budgets))


def _estimate_model_bytes(target_obj) -> int:
    """Estimate total model weight size in bytes for a ModelPatcher, CLIP wrapper, or nn.Module."""
    if target_obj is None:
        return 0
    patcher = getattr(target_obj, "patcher", None)
    size_owner = patcher if patcher is not None else target_obj
    size_fn = getattr(size_owner, "model_size", None)
    if callable(size_fn):
        try:
            sz = int(size_fn())
            if sz > 0:
                return sz
        except Exception:
            pass
    inner = (
        getattr(size_owner, "model", None)
        or getattr(target_obj, "cond_stage_model", None)
        or target_obj
    )
    if isinstance(inner, torch.nn.Module):
        try:
            return max(0, int(comfy.model_management.module_size(inner)))
        except Exception:
            return 0
    return 0


def _estimate_tp_rank_weights(devices: list[torch.device], *, p=None, role: str = "diffusion") -> list[float]:
    k = len(devices)
    if k == 0:
        return []
    b_mode, custom_weights = _resolve_tp_balance_and_weights(p if role == "diffusion" else None, num_devices=k)
    if custom_weights is not None and len(custom_weights) == k:
        raw_w = [max(1e-6, float(w)) for w in custom_weights]
    elif b_mode == "uniform":
        raw_w = [1.0] * k
    else:
        cuda_ready = bool(torch.cuda.is_initialized() and torch.cuda.is_available())
        raw_w = []
        for dev in devices:
            if getattr(dev, "type", None) == "cuda" and cuda_ready:
                try:
                    total = float(getattr(torch.cuda.get_device_properties(dev), "total_memory", 0) or 0)
                    if total > 0:
                        raw_w.append(total)
                        continue
                except Exception:
                    pass
            raw_w.append(1.0)
        if len(set(raw_w)) <= 1:
            raw_w = [1.0] * k
    w_sum = sum(raw_w) or float(k)
    return [w / w_sum for w in raw_w]


def _should_fallback_from_tp(
    target_obj,
    shard_devices: list[torch.device],
    *,
    p=None,
    role: str = "diffusion",
    free_memory_fn=None,
) -> tuple[bool, str]:
    """Return ``(should_fallback, reason)`` when TP cannot stay resident under active CPU offload mode."""
    cpu_offload = resolve_cpu_offload_mode(p if role == "diffusion" else None)
    if cpu_offload == "off":
        return (False, "")
    if cpu_offload == "force_hybrid":
        return (True, "multigpu_cpu_offload_mode is Force Hybrid (Tensor Parallel requires full GPU residency)")

    budgets, known_budgets = _query_usable_gpu_budgets(
        shard_devices,
        p=p if role == "diffusion" else None,
        free_memory_fn=free_memory_fn,
    )
    if not known_budgets:
        return (False, "")

    model_bytes = _estimate_model_bytes(target_obj)
    if model_bytes <= 0:
        return (False, "")

    if all(b is not None for b in budgets):
        total_usable = sum(int(b) for b in budgets if b is not None)
        if model_bytes > total_usable:
            return (
                True,
                f"model ({model_bytes / (1024 ** 3):.2f} GiB) exceeds combined usable GPU VRAM ({total_usable / (1024 ** 3):.2f} GiB)",
            )

    weights = _estimate_tp_rank_weights(shard_devices, p=p, role=role)
    for r, (dev, budget_r, w_r) in enumerate(zip(shard_devices, budgets, weights)):
        if budget_r is None:
            continue
        est_rank_bytes = int(model_bytes * w_r)
        if est_rank_bytes > budget_r:
            return (
                True,
                f"estimated TP rank {r} on {dev} ({est_rank_bytes / (1024 ** 3):.2f} GiB) exceeds usable GPU budget ({budget_r / (1024 ** 3):.2f} GiB)",
            )
    return (False, "")


def _tp_plan_exceeds_budgets(
    tp_plan,
    shard_devices: list[torch.device],
    *,
    p=None,
    role: str = "diffusion",
) -> tuple[bool, str]:
    """Post-build check verifying built TP shard bytes fit known per-GPU budgets."""
    if tp_plan is None or len(set(shard_devices)) != len(shard_devices):
        return (False, "")
    cpu_offload = resolve_cpu_offload_mode(p if role == "diffusion" else None)
    if cpu_offload == "off":
        return (False, "")
    budgets, known_budgets = _query_usable_gpu_budgets(
        shard_devices,
        p=p if role == "diffusion" else None,
    )
    if not known_budgets:
        return (False, "")
    dev_bytes = getattr(tp_plan, "device_bytes", None)
    if callable(dev_bytes):
        dev_bytes = dev_bytes()
    if not isinstance(dev_bytes, dict) or not dev_bytes:
        return (False, "")
    for r, (dev, budget_r) in enumerate(zip(shard_devices, budgets)):
        if budget_r is None:
            continue
        actual_r = int(dev_bytes.get(dev, 0) or 0)
        if actual_r > budget_r:
            return (
                True,
                f"built TP rank {r} on {dev} ({actual_r / (1024 ** 3):.2f} GiB) exceeds usable GPU budget ({budget_r / (1024 ** 3):.2f} GiB)",
            )
    return (False, "")


def resolve_shard_devices(primary_device=None, raw_opt=None, exclude_devices=()) -> list[torch.device]:
    """Resolve ordered, deduplicated GPU devices for MultiGPU VRAM sharding."""
    gpus = visible_gpu_devices()
    if not gpus:
        return []

    if primary_device is None:
        primary = active_primary_device()
    elif isinstance(primary_device, str):
        primary = torch.device(primary_device)
    else:
        primary = primary_device
    primary_is_gpu = primary is not None and getattr(primary, "type", None) not in ("cpu", None)

    excluded = {
        torch.device(d) if isinstance(d, str) else d
        for d in (exclude_devices or ())
        if d is not None
    }

    if raw_opt is None:
        try:
            from modules import shared
            raw_opt = getattr(shared.opts, "multigpu_shard_devices", "Auto (All GPUs)")
        except Exception:
            raw_opt = "Auto (All GPUs)"

    if isinstance(raw_opt, (list, tuple)):
        tokens = [str(item).strip() for item in raw_opt if item is not None and str(item).strip()]
        is_auto = not tokens
    else:
        s = "" if raw_opt is None else str(raw_opt).strip()
        low = s.lower()
        is_auto = low in ("", "auto", "auto (all gpus)", "all", "default", "automatic")
        tokens = [] if is_auto else [tok.strip() for tok in s.split(",") if tok.strip()]

    ordered: list[torch.device] = []
    if is_auto:
        if primary_is_gpu and primary in gpus:
            ordered.append(primary)
        for d in gpus:
            if d not in ordered:
                ordered.append(d)
    else:
        first_explicit_gpu: torch.device | None = None
        for idx, tok in enumerate(tokens):
            canon = normalize_device_option(tok)
            if canon == "default":
                dev = primary if (primary_is_gpu and primary in gpus) else None
            else:
                dev = resolve_device(tok, allow_cpu=False)
            if dev is None or getattr(dev, "type", None) in ("cpu", None):
                continue
            if idx == 0 and canon != "default":
                first_explicit_gpu = dev
            if dev not in ordered:
                ordered.append(dev)
        if primary_is_gpu and primary in gpus:
            if primary in ordered:
                ordered.remove(primary)
                ordered.insert(0, primary)
            elif ordered and first_explicit_gpu is None:
                ordered.insert(0, primary)

    return [
        d for d in ordered
        if d not in excluded and getattr(d, "type", None) not in ("cpu", None)
    ]


def _is_nccl_available(is_windows: bool) -> bool:
    if is_windows:
        return False
    return hasattr(torch.cuda, "nccl") and hasattr(torch._C, "_nccl_all_reduce")


def _infer_model_family_name(p, unet, family=None) -> str | None:
    if family is not None:
        if isinstance(family, str):
            return family
        return getattr(family, "cls", None) or getattr(family, "name", None) or type(family).__name__
    if p is not None:
        fam = getattr(getattr(p, "sd_model", None), "family", None)
        if fam is not None:
            if isinstance(fam, str):
                return fam
            return getattr(fam, "cls", None) or getattr(fam, "name", None) or type(fam).__name__
    if unet is not None:
        inner = getattr(unet, "model", None)
        if inner is not None:
            mc = getattr(inner, "model_config", None)
            if mc is not None and type(mc).__name__ not in ("object", "SimpleNamespace"):
                return type(mc).__name__
            dm = getattr(inner, "diffusion_model", None)
            if dm is not None and type(dm).__name__ not in ("Module", "Linear", "Sequential", "SimpleNamespace", "object"):
                return type(dm).__name__
            if type(inner).__name__ not in ("Module", "Linear", "Sequential", "SimpleNamespace", "object"):
                return type(inner).__name__
    return None


def _model_supports_pp(family_name: str | None, unet, *, family=None) -> bool:
    try:
        mod = importlib.import_module("modules_forge.pipeline_parallel")
        fn = getattr(mod, "supports_model", None) or getattr(mod, "supports_pp_diffusion", None)
        if callable(fn):
            try:
                return bool(fn(unet, family=family))
            except TypeError:
                return bool(fn(unet))
    except ImportError:
        pass
    if not family_name:
        return False
    low = family_name.strip().lower()
    return any(low.startswith(prefix) for prefix in _PP_SUPPORTED_FAMILY_PREFIXES)


def _model_supports_tp(family_name: str | None, unet, *, family=None) -> bool:
    try:
        mod = importlib.import_module("modules_forge.tp_sharding")
        fn = getattr(mod, "supports_model", None)
        if callable(fn):
            return bool(fn(unet, family=family))
    except ImportError:
        pass
    if not family_name:
        return False
    low = family_name.strip().lower()
    return any(low.startswith(prefix) for prefix in _TP_SUPPORTED_FAMILY_PREFIXES)


def _is_tiled_request(p, unet) -> bool:
    if p is not None:
        if getattr(p, "is_tiled", False) or getattr(p, "tiled_diffusion", False) or getattr(p, "multidiffusion_enabled", False):
            return True
        extra = getattr(p, "extra_generation_params", None)
        if isinstance(extra, dict) and (extra.get("multidiffusion_enabled") or extra.get("Tiled Diffusion")):
            return True
    if unet is not None:
        opts = getattr(unet, "model_options", None)
        if isinstance(opts, dict) and opts.get("tiled_diffusion"):
            return True
    return False


def resolve_effective_shard_mode(
    p,
    unet,
    *,
    family=None,
    model_bytes=None,
    free_primary_bytes=None,
    is_windows=None,
    nccl_available=None,
    p2p_all=None,
    supports_pp=None,
    supports_tp=None,
) -> tuple[str, list[torch.device]]:
    """Resolve effective MultiGPU sharding tier ('off' | 'tier1' | 'tier2' | 'tier3') and device list."""
    raw_mode = getattr(p, "multigpu_shard_mode", None) if p is not None else None
    if raw_mode is None:
        try:
            from modules import shared
            raw_mode = getattr(shared.opts, "multigpu_shard_mode", "Off")
        except Exception:
            raw_mode = "Off"
    mode = normalize_shard_mode(raw_mode)
    if mode == "off":
        return ("off", [])

    primary = getattr(unet, "load_device", None) if unet is not None else None
    if primary is None:
        primary = active_primary_device()
    if primary is None or getattr(primary, "type", None) == "cpu":
        return ("off", [])

    exclude: list[torch.device] = []
    if unet is not None and callable(getattr(unet, "get_additional_models_with_key", None)):
        for clone in unet.get_additional_models_with_key("multigpu") or ():
            cdev = getattr(clone, "load_device", None)
            if cdev is not None and cdev != primary:
                exclude.append(cdev)

    raw_devices = getattr(p, "multigpu_shard_devices", None) if p is not None else None
    devices = resolve_shard_devices(primary_device=primary, raw_opt=raw_devices, exclude_devices=exclude)
    if len(devices) < 2:
        return ("off", [])

    if mode == "auto_overflow":
        if resolve_cpu_offload_mode(p) != "force_hybrid":
            if model_bytes is None and unet is not None and callable(getattr(unet, "model_size", None)):
                try:
                    model_bytes = int(unet.model_size())
                except Exception:
                    model_bytes = None
            if free_primary_bytes is None:
                if getattr(primary, "type", None) != "cuda" or (torch.cuda.is_initialized() and torch.cuda.is_available()):
                    try:
                        free_primary_bytes = int(comfy.model_management.get_free_memory(primary))
                    except Exception:
                        free_primary_bytes = None
            caps = resolve_max_vram_per_gpu_list(devices, p=p)
            primary_cap = caps[0] if caps else None
            primary_usable: int | None = None
            if free_primary_bytes is not None:
                primary_usable = max(0, free_primary_bytes - vram_pool_reserve_bytes())
            if primary_cap is not None:
                primary_usable = min(primary_usable, primary_cap) if primary_usable is not None else primary_cap
            if (
                model_bytes is not None
                and primary_usable is not None
                and model_bytes <= primary_usable
            ):
                return ("off", [])

    fam_name = _infer_model_family_name(p, unet, family=family)
    eff_supports_pp = bool(supports_pp) if supports_pp is not None else _model_supports_pp(fam_name, unet, family=family)
    eff_supports_tp = bool(supports_tp) if supports_tp is not None else _model_supports_tp(fam_name, unet, family=family)

    if mode == "tier1":
        return ("tier1", devices)
    if mode == "tier2":
        if eff_supports_pp:
            return ("tier2", devices)
        logger.warning(
            "MultiGPU: Pipeline Parallel (Tier 2) is not supported for %s; falling back to Virtual VRAM Pool (Tier 1).",
            fam_name or "this model",
        )
        return ("tier1", devices)
    if mode == "tier3":
        if eff_supports_tp:
            return ("tier3", devices)
        if eff_supports_pp:
            logger.warning(
                "MultiGPU: Tensor Parallel (Tier 3) is not supported for %s; falling back to Pipeline Parallel (Tier 2).",
                fam_name or "this model",
            )
            return ("tier2", devices)
        logger.warning(
            "MultiGPU: Tensor Parallel (Tier 3) is not supported for %s; falling back to Virtual VRAM Pool (Tier 1).",
            fam_name or "this model",
        )
        return ("tier1", devices)

    # Auto crossover ("auto" or overflowing "auto_overflow")
    eff_is_windows = (sys.platform == "win32") if is_windows is None else bool(is_windows)
    eff_nccl = _is_nccl_available(eff_is_windows) if nccl_available is None else bool(nccl_available)
    if p2p_all is None:
        eff_p2p_all = len(devices) >= 2 and all(can_p2p(a, b) for a in devices for b in devices if a != b)
    else:
        eff_p2p_all = bool(p2p_all)

    raw_cfg = getattr(p, "cfg_scale", None) if p is not None else None
    try:
        cfg = float(raw_cfg) if raw_cfg is not None else 7.0
    except (TypeError, ValueError):
        cfg = 7.0

    raw_bs = getattr(p, "batch_size", None) if p is not None else None
    try:
        batch_size = max(1, int(raw_bs)) if raw_bs is not None else 1
    except (TypeError, ValueError):
        batch_size = 1

    tiled = _is_tiled_request(p, unet)

    if (
        not eff_is_windows
        and eff_nccl
        and eff_p2p_all
        and cfg <= 1.0
        and batch_size == 1
        and not tiled
        and eff_supports_tp
    ):
        return ("tier3", devices)
    if eff_supports_pp:
        return ("tier2", devices)
    return ("tier1", devices)


def wants_classic_patcher(role: str = "diffusion") -> bool:
    """Return True when active MultiGPU sharding settings require a classic (non-dynamic) patcher."""
    if not is_available():
        return False
    try:
        from modules import shared
        opts = shared.opts
    except Exception:
        return False
    cpu_offload = normalize_cpu_offload_mode(
        getattr(opts, "multigpu_cpu_offload_mode", "Auto (Overflow to CPU)")
    )
    r = str(role or "diffusion").strip().lower()
    if r in ("text_encoder", "te", "clip"):
        te_mode = normalize_te_shard_mode(getattr(opts, "multigpu_te_shard_mode", "Off"))
        if te_mode == "off":
            return False
        if cpu_offload == "off":
            return True
        if cpu_offload == "force_hybrid":
            return False
        # Preserve Dynamic VRAM for TE PP / Auto so hybrid_vbar stays active on overflow;
        # apply_te_pipeline_parallel converts to classic delegate when the model fits on GPUs.
        return te_mode == "tp"
    mode = normalize_shard_mode(getattr(opts, "multigpu_shard_mode", "Off"))
    if cpu_offload == "off":
        return mode in ("tier2", "tier3")
    if cpu_offload == "force_hybrid":
        return False
    # Preserve Dynamic VRAM for Tier 2 PP so hybrid_vbar stays active on overflow;
    # apply_pipeline_parallel converts to classic delegate when the model fits on GPUs.
    return mode == "tier3"


def ensure_classic_patcher_for_sharding(unet):
    """Return a non-dynamic ModelPatcher suitable for PP/TP sharding, hot-switching from DynamicVRAM if needed."""
    if unet is None or not callable(getattr(unet, "is_dynamic", None)) or not unet.is_dynamic():
        return unet
    if callable(getattr(unet, "get_non_dynamic_delegate", None)):
        try:
            return unet.get_non_dynamic_delegate()
        except Exception as e:
            logger.debug("MultiGPU: get_non_dynamic_delegate failed (%s); falling back to clone(disable_dynamic=True).", e)
    from modules_forge.unet_patcher import cast_to_archived_model_dtypes

    classic = unet.clone(disable_dynamic=True)
    if hasattr(classic.model, "state_dict"):
        with torch.inference_mode(False):
            cast_to_archived_model_dtypes(classic.model)
        classic.size = comfy.model_management.module_size(classic.model)
    classic.hook_backup = {}
    classic.parent = None
    return classic


def gpu_summary_html() -> str:
    """Render compact HTML summary of visible GPUs, active primary device, and P2P/sharding status."""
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
    status_parts: list[str] = []
    if multi:
        p2p_matrix = p2p_access_matrix(gpus)
        if p2p_matrix:
            total_pairs = len(p2p_matrix)
            ok_pairs = sum(1 for v in p2p_matrix.values() if v)
            if ok_pairs == total_pairs:
                status_parts.append(f"P2P: direct ({ok_pairs}/{total_pairs} pairs)")
            elif ok_pairs > 0:
                status_parts.append(f"P2P: partial ({ok_pairs}/{total_pairs} pairs)")
            else:
                status_parts.append("P2P: unavailable (host-staged)")
        try:
            from modules import shared
            raw_shard = getattr(shared.opts, "multigpu_shard_mode", "Off")
            raw_te_shard = getattr(shared.opts, "multigpu_te_shard_mode", "Off")
        except Exception:
            raw_shard = "Off"
            raw_te_shard = "Off"
        if normalize_shard_mode(raw_shard) != "off":
            status_parts.append(f"Sharding: {html.escape(str(raw_shard))}")
        if normalize_te_shard_mode(raw_te_shard) != "off":
            status_parts.append(f"TE Sharding: {html.escape(str(raw_te_shard))}")
    status_html = (
        f"<div style='margin: 0.25em 0 0.25em 0; font-size: 0.9em;'>{' | '.join(status_parts)}</div>"
        if status_parts
        else ""
    )
    return (
        "<div class='settings-info'>"
        f"<strong>{heading}</strong>"
        f"<ul style='margin: 0.25em 0 0.5em 1.25em;'>{''.join(items)}</ul>"
        f"{status_html}"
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
    from modules_forge import comfy_multigpu_patcher, multigpu_prefetch

    comfy_multigpu_patcher.install()
    multigpu_prefetch.install()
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


def _is_legacy_3arg_apply(apply_fn, modern_param_names: tuple[str, ...]) -> bool:
    try:
        sig = inspect.signature(apply_fn)
    except (TypeError, ValueError):
        return False
    params = list(sig.parameters.values())
    has_var_kw = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params)
    pos_params = [
        param for param in params
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return (
        not has_var_kw
        and len(pos_params) == 3
        and not any(name in sig.parameters for name in modern_param_names)
    )


def _apply_tier1_vram_pool(p, unet, shard_devices, *, want_compile: bool | None = None):
    display_name = "Virtual VRAM Pool (Tier 1)"
    try:
        mod = importlib.import_module("modules_forge.vram_pool")
    except ImportError:
        logger.info("MultiGPU: %s backend (modules_forge.vram_pool) is not yet available; continuing without sharding.", display_name)
        return _ensure_monolithic_compile_if_wanted(p, unet, want_compile)
    apply_fn = next((getattr(mod, fn, None) for fn in ("apply_vram_pool", "apply") if callable(getattr(mod, fn, None))), None)
    if apply_fn is None:
        logger.info("MultiGPU: %s backend (modules_forge.vram_pool) has no apply entrypoint; continuing without sharding.", display_name)
        return _ensure_monolithic_compile_if_wanted(p, unet, want_compile)

    if _is_legacy_3arg_apply(apply_fn, ("reserve_bytes", "pool_devices", "patcher")):
        sharded = apply_fn(p, unet, shard_devices)
        if sharded is None:
            return _ensure_monolithic_compile_if_wanted(p, unet, want_compile)
        if p is not None and getattr(p, "extra_generation_params", None) is not None:
            p.extra_generation_params["MultiGPU sharding"] = f"{display_name} ({len(shard_devices)} GPUs)"
        return _ensure_monolithic_compile_if_wanted(p, sharded, want_compile, source_unet=unet)

    primary = getattr(unet, "load_device", None)
    pool_devices = [d for d in shard_devices if d != primary] if primary is not None else list(shard_devices[1:])
    if not pool_devices:
        return _ensure_monolithic_compile_if_wanted(p, unet, want_compile)
    call_kw: dict[str, Any] = {"reserve_bytes": vram_pool_reserve_bytes(), "p": p}
    try:
        sig_p = inspect.signature(apply_fn).parameters
        has_var_kw = any(v.kind == inspect.Parameter.VAR_KEYWORD for v in sig_p.values())
        if "max_vram_per_gpu_bytes" in sig_p or has_var_kw:
            ordered_devs = ([primary] + pool_devices) if primary is not None else list(shard_devices)
            call_kw["max_vram_per_gpu_bytes"] = resolve_max_vram_per_gpu_list(ordered_devs, p=p)
        if "cpu_offload_mode" in sig_p or has_var_kw:
            call_kw["cpu_offload_mode"] = resolve_cpu_offload_mode(p)
    except (TypeError, ValueError):
        pass
    sharded = apply_fn(unet, pool_devices, **call_kw)
    if sharded is None:
        return _ensure_monolithic_compile_if_wanted(p, unet, want_compile)
    plan = getattr(sharded, "peer_offload_plan", None)
    overflow = getattr(plan, "overflow_blocks", None) if plan is not None else None
    cpu_spill = getattr(plan, "cpu_spill_modules", None) if plan is not None else None
    if plan is not None and (overflow or cpu_spill):
        active_devs = None
        if callable(getattr(plan, "active_devices", None)):
            try:
                active_devs = plan.active_devices()
            except Exception:
                active_devs = None
        n_gpus = len(active_devs) if active_devs else len(shard_devices)
        if p is not None and getattr(p, "extra_generation_params", None) is not None:
            p.extra_generation_params["MultiGPU sharding"] = f"{display_name} ({n_gpus} GPUs)"
    return _ensure_monolithic_compile_if_wanted(p, sharded, want_compile, source_unet=unet)


def _resolve_pp_microbatch_mode(p=None) -> str:
    raw = getattr(p, "multigpu_pp_microbatch", None) if p is not None else None
    if raw is None:
        try:
            from modules import shared
            raw = getattr(shared.opts, "multigpu_pp_microbatch", "Auto (1F1B CFG/Batch/Tiles)")
        except Exception:
            raw = "Auto (1F1B CFG/Batch/Tiles)"
    return normalize_pp_microbatch(raw)


def _resolve_tp_balance_and_weights(p=None, num_devices: int | None = None) -> tuple[str, list[float] | None]:
    raw = getattr(p, "multigpu_tp_balance", None) if p is not None else None
    if raw is None:
        try:
            from modules import shared
            raw = getattr(shared.opts, "multigpu_tp_balance", "Auto (Proportional / Asymmetric)")
        except Exception:
            raw = "Auto (Proportional / Asymmetric)"
    if isinstance(raw, str):
        s = raw.strip()
        parts = [tok.strip() for tok in re.split(r"[:,\s/]+", s) if tok.strip()]
        if len(parts) >= 2:
            try:
                weights = [float(tok) for tok in parts]
            except ValueError:
                weights = []
            if len(weights) >= 2 and all(w > 0 for w in weights):
                if num_devices is None or len(weights) == num_devices:
                    return ("auto", weights)
    return (normalize_tp_balance(raw), None)


def _resolve_tp_balance_mode(p=None) -> str:
    mode, _ = _resolve_tp_balance_and_weights(p)
    return mode


def _shard_state_anchors(unet) -> list:
    anchors = []
    seen_patchers: set[int] = set()
    cur = unet
    while cur is not None and id(cur) not in seen_patchers:
        seen_patchers.add(id(cur))
        candidates = [getattr(cur, "model", None)]
        del_val = getattr(cur, "non_dynamic_delegate_model", None)
        if del_val is not None:
            candidates.append(del_val[0] if isinstance(del_val, tuple) and del_val else del_val)
        nd_root = getattr(cur, "_non_dynamic_root_patcher", None)
        if nd_root is not None:
            candidates.append(getattr(nd_root, "model", None))
        for obj in candidates:
            if obj is not None and not any(obj is existing for existing in anchors):
                anchors.append(obj)
        cur = getattr(cur, "parent", None)
    return anchors


def _get_active_shard_state(unet) -> dict | None:
    for anchor in _shard_state_anchors(unet):
        state = getattr(anchor, "_active_multigpu_shard_state", None)
        if isinstance(state, dict):
            return state
    return None


def _set_active_shard_state(unet, state: dict | None, extra_anchor=None) -> None:
    anchors = list(_shard_state_anchors(unet))
    if extra_anchor is not None:
        for obj in _shard_state_anchors(extra_anchor):
            if not any(obj is existing for existing in anchors):
                anchors.append(obj)
    for anchor in anchors:
        try:
            if state is None:
                if hasattr(anchor, "_active_multigpu_shard_state"):
                    delattr(anchor, "_active_multigpu_shard_state")
            else:
                setattr(anchor, "_active_multigpu_shard_state", state)
        except Exception:
            pass


def _clear_active_diffusion_sharding(unet):
    """Unshard any previously active Tier 1/2/3 state attached to *unet* or its shared BaseModel."""
    if unet is None:
        return unet
    state = _get_active_shard_state(unet)
    cached = state.get("patcher") if state is not None else None
    targets = []
    if cached is not None:
        targets.append(cached)
    if not any(t is unet for t in targets):
        targets.append(unet)

    dead_tp_wrappers = []
    dead_pp_executors = []
    for target in targets:
        opts = getattr(target, "model_options", None)
        tp_w = getattr(target, "tp_wrapper", None) or (opts.get("tp_wrapper") if isinstance(opts, dict) else None)
        if tp_w is not None and not any(w is tp_w for w in dead_tp_wrappers):
            dead_tp_wrappers.append(tp_w)
        pp_e = opts.get("pipeline_parallel_executor") if isinstance(opts, dict) else None
        if pp_e is not None and not any(e is pp_e for e in dead_pp_executors):
            dead_pp_executors.append(pp_e)
        for anchor in _shard_state_anchors(target):
            dm = getattr(anchor, "diffusion_model", None)
            if dm is not None and getattr(dm, "_is_tp_wrapper", False) and not any(w is dm for w in dead_tp_wrappers):
                dead_tp_wrappers.append(dm)

    # Evict active/retired sharded entries from comfy.model_management.current_loaded_models
    # BEFORE unshard_* touches tensors so peer weights offload cleanly to CPU without spiking primary VRAM.
    has_active_sharding = state is not None or any(
        getattr(t, "tp_wrapper", None) is not None
        or getattr(t, "shard_plan", None) is not None
        or getattr(t, "peer_offload_plan", None) is not None
        or bool(getattr(t, "peer_backup", None))
        for t in targets
    )
    if cached is not None or has_active_sharding:
        try:
            import comfy.model_management as _mm
            target_inners = {
                id(getattr(t, "model", None))
                for t in targets
                if getattr(t, "model", None) is not None
            }
            removed_any = False
            for lm in list(_mm.current_loaded_models):
                lm_model = getattr(lm, "model", None)
                lm_inner = getattr(lm_model, "model", None)
                same_sharded = (
                    (cached is not None and (lm_model is cached or (lm_model is not None and lm_model == cached)))
                    or (lm_inner is not None and id(lm_inner) in target_inners)
                )
                if same_sharded and (has_active_sharding or lm_model is not unet):
                    lm.model_unload()
                    if lm in _mm.current_loaded_models:
                        _mm.current_loaded_models.remove(lm)
                    removed_any = True
            if removed_any:
                _mm.soft_empty_cache()
        except Exception as exc:
            logger.debug("MultiGPU: unloading retired sharded patcher skipped (%s).", exc)

    for target in targets:
        try:
            from modules_forge import torch_compile
            torch_compile._clear_patcher_sharded_compile(target)
        except Exception as exc:
            logger.debug("MultiGPU: sharded torch.compile cleanup skipped (%s).", exc)
        if getattr(target, "tp_wrapper", None) is not None or (
            isinstance(getattr(target, "model_options", None), dict) and "tp_wrapper" in target.model_options
        ):
            try:
                from modules_forge import tp_sharding
                tp_sharding.unshard_tp_model(target)
            except Exception as exc:
                logger.debug("MultiGPU: unshard_tp_model cleanup skipped (%s).", exc)
        if getattr(target, "shard_plan", None) is not None or (
            isinstance(getattr(target, "model_options", None), dict) and "pipeline_parallel_executor" in target.model_options
        ):
            try:
                from modules_forge import pipeline_parallel
                pipeline_parallel.unshard_diffusion_model(target)
            except Exception as exc:
                logger.debug("MultiGPU: unshard_diffusion_model cleanup skipped (%s).", exc)
        if getattr(target, "peer_offload_plan", None) is not None or getattr(target, "peer_backup", None):
            try:
                from modules_forge import vram_pool
                vram_pool.unshard_vram_pool(target)
            except Exception as exc:
                logger.debug("MultiGPU: unshard_vram_pool cleanup skipped (%s).", exc)

    # Clear any stale sharded compile trackers left on ancestor patchers (e.g. base patcher when
    # unet is a clone) pointing to the torn-down TP wrapper or PP executor, without removing
    # a live monolithic CompiledApplyModel wrapper.
    if dead_tp_wrappers or dead_pp_executors:
        try:
            from modules_forge import torch_compile

            cur = getattr(unet, "parent", None)
            seen_anc: set[int] = set()
            while cur is not None and id(cur) not in seen_anc:
                seen_anc.add(id(cur))
                cur_opts = getattr(cur, "model_options", None)
                if isinstance(cur_opts, dict):
                    tp_tr = cur_opts.get(torch_compile._TP_COMPILE_META_KEY)
                    if isinstance(tp_tr, torch_compile.CompiledTPRanks) and any(tp_tr.tp_wrapper is w for w in dead_tp_wrappers):
                        cur_opts.pop(torch_compile._TP_COMPILE_META_KEY, None)
                    pp_tr = cur_opts.get(torch_compile._PP_COMPILE_META_KEY)
                    if isinstance(pp_tr, torch_compile.CompiledPPStages) and any(pp_tr.executor is e for e in dead_pp_executors):
                        cur_opts.pop(torch_compile._PP_COMPILE_META_KEY, None)
                cur = getattr(cur, "parent", None)
        except Exception:
            pass

    # Also ensure BaseModel.diffusion_model is not left pointing at a TP wrapper even if patcher was re-cloned.
    for target in targets:
        for anchor in _shard_state_anchors(target):
            dm = getattr(anchor, "diffusion_model", None)
            if dm is not None and getattr(dm, "_is_tp_wrapper", False) and hasattr(dm, "restore_target"):
                try:
                    dm.stop_pool()
                    dm.restore_target()
                except Exception:
                    pass

    _set_active_shard_state(unet, None, extra_anchor=cached)
    return unet


def _apply_tier2_pipeline_parallel(p, unet, shard_devices, *, want_compile: bool | None = None):
    display_name = "Pipeline Parallel (Tier 2)"
    try:
        mod = importlib.import_module("modules_forge.pipeline_parallel")
    except ImportError:
        logger.info("MultiGPU: %s backend (modules_forge.pipeline_parallel) is not yet available; downgrading to Tier 1.", display_name)
        return _apply_tier1_vram_pool(p, unet, shard_devices, want_compile=want_compile)

    supports_fn = getattr(mod, "supports_pp_diffusion", None) or getattr(mod, "supports_model", None)
    if callable(supports_fn):
        try:
            supported = bool(supports_fn(unet))
        except Exception:
            supported = False
        if not supported:
            logger.warning("MultiGPU: Pipeline Parallel (Tier 2) does not support this model; downgrading to Virtual VRAM Pool (Tier 1).")
            return _apply_tier1_vram_pool(p, unet, shard_devices, want_compile=want_compile)

    apply_fn = next((getattr(mod, fn, None) for fn in ("apply_pipeline_parallel", "apply") if callable(getattr(mod, fn, None))), None)
    if apply_fn is None:
        logger.info("MultiGPU: %s backend (modules_forge.pipeline_parallel) has no apply entrypoint; downgrading to Tier 1.", display_name)
        return _apply_tier1_vram_pool(p, unet, shard_devices, want_compile=want_compile)

    if _is_legacy_3arg_apply(apply_fn, ("reserve_bytes", "stage_devices", "patcher", "microbatch_mode")):
        target_unet = ensure_classic_patcher_for_sharding(unet)
        sharded = apply_fn(p, target_unet, shard_devices)
    else:
        microbatch_mode = _resolve_pp_microbatch_mode(p)
        call_kw = {
            "reserve_bytes": vram_pool_reserve_bytes(),
            "p": p,
            "microbatch_mode": microbatch_mode,
        }
        try:
            sig_p = inspect.signature(apply_fn).parameters
            has_var_kw = any(v.kind == inspect.Parameter.VAR_KEYWORD for v in sig_p.values())
            if "max_vram_per_gpu_bytes" in sig_p or has_var_kw:
                call_kw["max_vram_per_gpu_bytes"] = resolve_max_vram_per_gpu_list(shard_devices, p=p)
            if "cpu_offload_mode" in sig_p or has_var_kw:
                call_kw["cpu_offload_mode"] = resolve_cpu_offload_mode(p)
        except (TypeError, ValueError):
            pass
        sharded = apply_fn(
            unet,
            shard_devices,
            **call_kw,
        )

    if sharded is None:
        logger.warning("MultiGPU: Pipeline Parallel (Tier 2) declined to shard; downgrading to Virtual VRAM Pool (Tier 1).")
        return _apply_tier1_vram_pool(p, unet, shard_devices, want_compile=want_compile)

    plan = getattr(sharded, "shard_plan", None)
    # Upgrade or apply per-stage PP torch.compile independently of whether the previous
    # patcher held CompiledApplyModel, CompiledTPRanks, or CompiledPPStages.
    try:
        from comfy.patcher_extension import WrappersMP
        from modules_forge import args_parser, torch_compile
        sd_model = getattr(p, "sd_model", None) if p is not None else None
        expected_attn = torch_compile.resolve_attention_kernel(sd_model=sd_model, unet=unet, sharded=sharded)
        if expected_attn is not None:
            sharded.attention_kernel = expected_attn
        if _request_disables_compile(p, torch_compile):
            if callable(getattr(sharded, "remove_wrappers_with_key", None)):
                sharded.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, torch_compile.COMPILE_KEY)
            torch_compile._clear_patcher_sharded_compile(sharded)
        else:
            should_compile = (
                bool(want_compile)
                if want_compile is not None
                else (
                    _has_compile_intent(p, unet, torch_compile_mod=torch_compile)
                    or isinstance(
                        torch_compile.patcher_wrapper(sharded),
                        (torch_compile.CompiledApplyModel, torch_compile.CompiledPPStages, torch_compile.CompiledTPRanks),
                    )
                )
            )
            if should_compile:
                fam = getattr(sd_model, "family", None) if sd_model is not None else None
                upgraded = torch_compile.apply_pp_stages(sharded, args_parser.args, family=fam)
                if isinstance(upgraded, torch_compile.CompiledPPStages):
                    upgraded._attention_kernel = expected_attn
                    if isinstance(getattr(sharded, "model_options", None), dict):
                        sharded.model_options.pop(torch_compile._TP_COMPILE_META_KEY, None)
                elif callable(getattr(sharded, "remove_wrappers_with_key", None)):
                    sharded.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, torch_compile.COMPILE_KEY)
    except Exception as exc:
        logger.debug("MultiGPU: per-stage torch.compile upgrade skipped (%s).", exc)
    active_devs = None
    if plan is not None and callable(getattr(plan, "active_devices", None)):
        try:
            active_devs = plan.active_devices()
        except Exception:
            active_devs = None
    n_gpus = len(active_devs) if active_devs else len(shard_devices)
    if p is not None and getattr(p, "extra_generation_params", None) is not None:
        p.extra_generation_params["MultiGPU sharding"] = f"{display_name} ({n_gpus} GPUs)"
    return sharded


def _apply_tier3_tensor_parallel(p, unet, shard_devices, *, want_compile: bool | None = None):
    mod_name = "modules_forge.tp_sharding"
    display_name = "Tensor Parallel (Tier 3)"
    fallback_tp, fb_reason = _should_fallback_from_tp(unet, shard_devices, p=p, role="diffusion")
    if fallback_tp:
        logger.warning(
            "MultiGPU: Tensor Parallel (Tier 3) cannot stay resident on GPUs (%s); "
            "automatically falling back to Pipeline Parallel (Tier 2) / Virtual VRAM Pool (Tier 1) with CPU offload.",
            fb_reason,
        )
        return _apply_tier2_pipeline_parallel(p, unet, shard_devices, want_compile=want_compile)
    try:
        mod = importlib.import_module(mod_name)
    except ImportError:
        logger.info("MultiGPU: %s backend (%s) is not yet available; downgrading to Tier 2.", display_name, mod_name)
        return _apply_tier2_pipeline_parallel(p, unet, shard_devices, want_compile=want_compile)

    supports_fn = getattr(mod, "supports_model", None) or getattr(mod, "supports_tp_diffusion", None)
    if callable(supports_fn):
        try:
            supported = bool(supports_fn(unet))
        except Exception:
            supported = False
        if not supported:
            logger.warning("MultiGPU: Tensor Parallel (Tier 3) does not support this model; downgrading to Pipeline Parallel (Tier 2).")
            return _apply_tier2_pipeline_parallel(p, unet, shard_devices, want_compile=want_compile)

    apply_fn = next((getattr(mod, fn, None) for fn in ("apply_tensor_parallel", "apply") if callable(getattr(mod, fn, None))), None)
    if apply_fn is None:
        logger.info("MultiGPU: %s backend (%s) has no apply entrypoint; downgrading to Tier 2.", display_name, mod_name)
        return _apply_tier2_pipeline_parallel(p, unet, shard_devices, want_compile=want_compile)

    if _is_legacy_3arg_apply(apply_fn, ("balance_mode", "device_weights", "force_comm_backend", "patcher", "devices")):
        target_unet = ensure_classic_patcher_for_sharding(unet)
        sharded = apply_fn(p, target_unet, shard_devices)
    else:
        balance_mode, custom_weights = _resolve_tp_balance_and_weights(p, num_devices=len(shard_devices))
        call_kw = {
            "balance_mode": balance_mode,
            "p": p,
        }
        if custom_weights is not None:
            try:
                sig_p = inspect.signature(apply_fn).parameters
                if "device_weights" in sig_p or any(v.kind == inspect.Parameter.VAR_KEYWORD for v in sig_p.values()):
                    call_kw["device_weights"] = custom_weights
            except (TypeError, ValueError):
                pass
        sharded = apply_fn(
            unet,
            shard_devices,
            **call_kw,
        )

    if sharded is None:
        logger.warning("MultiGPU: Tensor Parallel (Tier 3) declined to shard; downgrading to Pipeline Parallel (Tier 2).")
        return _apply_tier2_pipeline_parallel(p, unet, shard_devices, want_compile=want_compile)

    post_ovf, post_reason = _tp_plan_exceeds_budgets(getattr(sharded, "tp_plan", None), shard_devices, p=p, role="diffusion")
    if post_ovf:
        unshard_fn = getattr(mod, "unshard_tp_model", None)
        if callable(unshard_fn):
            try:
                unshard_fn(sharded)
            except Exception:
                pass
        logger.warning(
            "MultiGPU: Tensor Parallel (Tier 3) cannot stay resident on GPUs (%s); "
            "automatically falling back to Pipeline Parallel (Tier 2) / Virtual VRAM Pool (Tier 1) with CPU offload.",
            post_reason,
        )
        return _apply_tier2_pipeline_parallel(p, unet, shard_devices, want_compile=want_compile)

    # Upgrade or apply per-rank TP torch.compile independently of whether the previous
    # patcher held CompiledApplyModel, CompiledTPRanks, or CompiledPPStages.
    try:
        from comfy.patcher_extension import WrappersMP
        from modules_forge import args_parser, torch_compile
        sd_model = getattr(p, "sd_model", None) if p is not None else None
        expected_attn = torch_compile.resolve_attention_kernel(sd_model=sd_model, unet=unet, sharded=sharded)
        if expected_attn is not None:
            sharded.attention_kernel = expected_attn
        if _request_disables_compile(p, torch_compile):
            if callable(getattr(sharded, "remove_wrappers_with_key", None)):
                sharded.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, torch_compile.COMPILE_KEY)
            torch_compile._clear_patcher_sharded_compile(sharded)
        else:
            should_compile = (
                bool(want_compile)
                if want_compile is not None
                else (
                    _has_compile_intent(p, unet, torch_compile_mod=torch_compile)
                    or isinstance(
                        torch_compile.patcher_wrapper(sharded),
                        (torch_compile.CompiledApplyModel, torch_compile.CompiledPPStages, torch_compile.CompiledTPRanks),
                    )
                )
            )
            if should_compile:
                fam = getattr(sd_model, "family", None) if sd_model is not None else None
                upgraded = torch_compile.apply_tp_ranks(sharded, args_parser.args, family=fam)
                if isinstance(upgraded, torch_compile.CompiledTPRanks):
                    upgraded._attention_kernel = expected_attn
                    if isinstance(getattr(sharded, "model_options", None), dict):
                        sharded.model_options.pop(torch_compile._PP_COMPILE_META_KEY, None)
                elif callable(getattr(sharded, "remove_wrappers_with_key", None)):
                    sharded.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, torch_compile.COMPILE_KEY)
    except Exception as exc:
        logger.debug("MultiGPU: per-rank TP torch.compile upgrade skipped (%s).", exc)

    plan = getattr(sharded, "tp_plan", None)
    active_devs = None
    if plan is not None and callable(getattr(plan, "active_devices", None)):
        try:
            active_devs = plan.active_devices()
        except Exception:
            active_devs = None
    n_gpus = len(active_devs) if active_devs else len(shard_devices)
    if p is not None and getattr(p, "extra_generation_params", None) is not None:
        p.extra_generation_params["MultiGPU sharding"] = f"{display_name} ({n_gpus} GPUs)"
    return sharded


def _desired_shard_signature(p, unet, tier: str, shard_devices: list[torch.device]) -> tuple:
    import os
    devs_key = tuple(str(d) for d in shard_devices)
    patches_uuid = getattr(unet, "patches_uuid", None)
    obj_patches = getattr(unet, "object_patches", None)
    ms_patch_id = id(obj_patches["model_sampling"]) if isinstance(obj_patches, dict) and "model_sampling" in obj_patches else None
    cpu_offload = resolve_cpu_offload_mode(p)
    max_vram_norm = normalize_max_vram_per_gpu_option(_raw_max_vram_per_gpu_opt(p))
    if tier == "tier1":
        submode = (vram_pool_reserve_bytes(), os.environ.get("REFORGE_VRAM_POOL_PRIMARY_CAP_MB", "").strip(), cpu_offload, max_vram_norm)
    elif tier == "tier2":
        submode = (vram_pool_reserve_bytes(), _resolve_pp_microbatch_mode(p), cpu_offload, max_vram_norm)
    elif tier == "tier3":
        b_mode, c_weights = _resolve_tp_balance_and_weights(p, num_devices=len(shard_devices))
        submode = (
            b_mode,
            tuple(c_weights) if c_weights is not None else None,
            cpu_offload,
            max_vram_norm,
            vram_pool_reserve_bytes() if cpu_offload != "off" else None,
            _resolve_pp_microbatch_mode(p) if cpu_offload != "off" else None,
        )
    else:
        submode = (cpu_offload, max_vram_norm)
    return (tier, devs_key, submode, patches_uuid, ms_patch_id)


def _cached_sharded_patcher_valid(prev_state: dict, unet) -> bool:
    cached = prev_state.get("patcher")
    cached_model = getattr(cached, "model", None)
    if cached is None or cached_model is None:
        return False
    valid_models = _shard_state_anchors(unet)
    if not any(cached_model is m for m in valid_models):
        return False
    eff_tier = prev_state.get("eff_tier")
    if eff_tier == "tier3":
        return getattr(cached, "tp_wrapper", None) is not None
    if eff_tier == "tier2":
        opts = getattr(cached, "model_options", None) or {}
        return getattr(cached, "shard_plan", None) is not None and opts.get("pipeline_parallel_executor") is not None
    if eff_tier == "tier1":
        return getattr(cached, "peer_offload_plan", None) is not None
    return False


def _log_multigpu_vram_summary(label: str, devices) -> None:
    """Log per-GPU allocated/peak and driver used/total VRAM in GiB only when multi-GPU sharding is attached on CUDA."""
    devs = list(devices or ())
    if len(devs) < 2:
        return
    if not (torch.cuda.is_initialized() and torch.cuda.is_available()):
        return
    parts: list[str] = []
    for d in devs:
        if getattr(d, "type", None) != "cuda":
            continue
        try:
            alloc_gib = torch.cuda.memory_allocated(d) / (1024 ** 3)
            peak_gib = torch.cuda.max_memory_allocated(d) / (1024 ** 3)
            free_b, total_b = torch.cuda.mem_get_info(d)
            used_gib = (total_b - free_b) / (1024 ** 3)
            total_gib = total_b / (1024 ** 3)
            parts.append(f"{d}: alloc={alloc_gib:.2f}GiB peak={peak_gib:.2f}GiB used={used_gib:.2f}/{total_gib:.2f}GiB")
        except Exception:
            continue
    if parts:
        msg = f"MultiGPU VRAM summary ({label}): {' | '.join(parts)}"
        logger.info(msg)
        print(msg, flush=True)


_SHARD_TIER_CALLBACK_KEYS = {
    "tier1": "vram_pool_tier1",
    "tier2": "pipeline_parallel_tier2",
    "tier3": "tensor_parallel_tier3",
}

_SHARD_TIER_MODEL_OPTION_KEYS = {
    "tier1": (),
    "tier2": ("pipeline_parallel_plan", "pipeline_parallel_executor", "pipeline_parallel_microbatch"),
    "tier3": ("tp_wrapper", "tp_plan"),
}


def _request_disables_compile(p, torch_compile_mod) -> bool:
    """Return True when Settings or request *p* explicitly disables torch.compile / forces eager."""
    if torch_compile_mod.option() == "off":
        return True
    if p is None:
        return False
    if bool(getattr(p, "run_eager", False)):
        return True
    raw_req = getattr(p, "torch_compile", None)
    if raw_req is False or (isinstance(raw_req, str) and raw_req.strip().lower() == "off"):
        return True
    overrides = getattr(p, "override_settings", None)
    if isinstance(overrides, dict):
        ov_tc = overrides.get("torch_compile")
        if ov_tc is False or (isinstance(ov_tc, str) and ov_tc.strip().lower() == "off"):
            return True
    return False


def _has_compile_intent(p, unet, prev_state=None, torch_compile_mod=None) -> bool:
    """Return True when torch.compile is intended for *unet* regardless of prior wrapper/tracker type."""
    if torch_compile_mod is None:
        from modules_forge import torch_compile as torch_compile_mod
    if _request_disables_compile(p, torch_compile_mod):
        return False
    compile_types = (
        torch_compile_mod.CompiledApplyModel,
        torch_compile_mod.CompiledPPStages,
        torch_compile_mod.CompiledTPRanks,
    )
    candidates = [unet]
    if isinstance(prev_state, dict):
        cached = prev_state.get("patcher")
        if cached is not None:
            candidates.append(cached)
    sd_model = getattr(p, "sd_model", None) if p is not None else None
    if sd_model is not None:
        for attr in ("forge_objects_original", "forge_objects_after_applying_lora", "forge_objects"):
            cand = getattr(getattr(sd_model, attr, None), "unet", None)
            if cand is not None:
                candidates.append(cand)
    for cand in candidates:
        if isinstance(torch_compile_mod.patcher_wrapper(cand), compile_types):
            return True
    try:
        from modules_forge import args_parser

        fam = getattr(sd_model, "family", None) if sd_model is not None else None
        if torch_compile_mod.wanted(fam, args_parser.args) and torch_compile_mod.capable(unet):
            return True
    except Exception:
        pass
    return False


def _ensure_monolithic_compile_if_wanted(p, patcher, want_compile: bool | None, source_unet=None):
    """Restore monolithic CompiledApplyModel on unsharded/Tier-1 patchers if compile intent was carried across teardown."""
    if not want_compile or patcher is None:
        return patcher
    try:
        from modules_forge import args_parser, torch_compile

        if _request_disables_compile(p, torch_compile):
            return patcher
        if torch_compile.patcher_wrapper(patcher) is not None:
            return patcher
        sd_model = getattr(p, "sd_model", None) if p is not None else None
        expected_attn = torch_compile.resolve_attention_kernel(
            sd_model=sd_model,
            unet=source_unet if source_unet is not None else patcher,
            sharded=patcher,
        )
        if expected_attn is not None and getattr(patcher, "attention_kernel", None) is None:
            patcher.attention_kernel = expected_attn
        fam = getattr(sd_model, "family", None) if sd_model is not None else None
        torch_compile.apply(patcher, args_parser.args, family=fam)
        built = torch_compile.patcher_wrapper(patcher)
        if built is not None:
            built._attention_kernel = expected_attn
    except Exception as exc:
        logger.debug("MultiGPU: monolithic torch.compile restore skipped (%s).", exc)
    return patcher


def _pp_tracker_reusable(tracker, executor, expected_settings, expected_mode, expected_attn, torch_compile_mod) -> bool:
    if not isinstance(tracker, torch_compile_mod.CompiledPPStages):
        return False
    if executor is None or tracker.executor is not executor:
        return False
    if tracker.settings != expected_settings or tracker.mode != expected_mode:
        return False
    if getattr(tracker, "_attention_kernel", expected_attn) != expected_attn:
        return False
    stages = getattr(executor, "stages", None) or ()
    compiled_stages = getattr(executor, "compiled_stages", None) or {}
    return bool(stages) and all(compiled_stages.get(idx) is not None for idx in range(len(stages)))


def _tp_tracker_reusable(tracker, tp_wrapper, expected_settings, expected_mode, expected_attn, torch_compile_mod) -> bool:
    if not isinstance(tracker, torch_compile_mod.CompiledTPRanks):
        return False
    if tp_wrapper is None or tracker.tp_wrapper is not tp_wrapper:
        return False
    if tracker.settings != expected_settings or tracker.mode != expected_mode:
        return False
    if getattr(tracker, "_attention_kernel", expected_attn) != expected_attn:
        return False
    shards = getattr(tp_wrapper, "shards", None) or ()
    compiled_runners = getattr(tp_wrapper, "compiled_runners", None) or ()
    return bool(shards) and len(compiled_runners) >= len(shards) and all(compiled_runners[r] is not None for r in range(len(shards)))


def _make_sharded_cache_template(sharded, eff_tier: str):
    """Clone *sharded* keeping only persistent MultiGPU state so cached entries never retain request-scoped state."""
    if sharded is None or not callable(getattr(sharded, "clone", None)):
        return sharded
    tpl = sharded.clone()
    # Break strong parent chain back to the first request's patcher so request-scoped
    # objects (patcher, EasyCache holders, tensors) are GC'd without unsharding.
    # Shared model/backup/hook_backup dicts remain directly aliased on tpl via clone().
    if hasattr(tpl, "parent"):
        tpl.parent = None
    if hasattr(sharded, "attention_kernel"):
        tpl.attention_kernel = sharded.attention_kernel
    tier_key = _SHARD_TIER_CALLBACK_KEYS.get(eff_tier)
    keep_opt_keys = _SHARD_TIER_MODEL_OPTION_KEYS.get(eff_tier, ())

    src_opts = getattr(sharded, "model_options", None) or {}
    clean_opts = {"transformer_options": {}}
    for k in keep_opt_keys:
        if k in src_opts:
            clean_opts[k] = src_opts[k]
    try:
        from modules_forge import torch_compile

        if eff_tier == "tier2":
            pp_tracker = src_opts.get(torch_compile._PP_COMPILE_META_KEY)
            if isinstance(pp_tracker, torch_compile.CompiledPPStages):
                clean_opts[torch_compile._PP_COMPILE_META_KEY] = pp_tracker
        elif eff_tier == "tier3":
            tp_tracker = src_opts.get(torch_compile._TP_COMPILE_META_KEY)
            if isinstance(tp_tracker, torch_compile.CompiledTPRanks):
                clean_opts[torch_compile._TP_COMPILE_META_KEY] = tp_tracker
    except Exception:
        pass
    tpl.model_options = clean_opts

    if isinstance(getattr(tpl, "wrappers", None), dict):
        src_wrappers = getattr(sharded, "wrappers", None) or {}
        tpl.wrappers = (
            {
                wtype: {tier_key: list(wmap[tier_key])}
                for wtype, wmap in src_wrappers.items()
                if isinstance(wmap, dict) and tier_key in wmap
            }
            if tier_key
            else {}
        )
    if isinstance(getattr(tpl, "callbacks", None), dict):
        src_callbacks = getattr(sharded, "callbacks", None) or {}
        tpl.callbacks = (
            {
                ctype: {tier_key: list(cmap[tier_key])}
                for ctype, cmap in src_callbacks.items()
                if isinstance(cmap, dict) and tier_key in cmap
            }
            if tier_key
            else {}
        )
    if isinstance(getattr(tpl, "object_patches", None), dict):
        src_obj_patches = getattr(sharded, "object_patches", None) or {}
        tpl.object_patches = (
            {"diffusion_model": src_obj_patches["diffusion_model"]}
            if eff_tier == "tier3" and "diffusion_model" in src_obj_patches
            else {}
        )
    if isinstance(getattr(tpl, "weight_wrapper_patches", None), dict):
        tpl.weight_wrapper_patches = {}
    if isinstance(getattr(tpl, "attachments", None), dict):
        tpl.attachments = {}
    if isinstance(getattr(tpl, "additional_models", None), dict):
        tpl.additional_models = {}
    if isinstance(getattr(tpl, "injections", None), dict):
        tpl.injections = {}
    if isinstance(getattr(tpl, "hook_patches", None), dict):
        tpl.hook_patches = {}
    if hasattr(tpl, "hook_patches_backup"):
        tpl.hook_patches_backup = None
    if isinstance(getattr(tpl, "cached_hook_patches", None), dict):
        tpl.cached_hook_patches = {}
    if hasattr(tpl, "current_hooks"):
        tpl.current_hooks = None
    if hasattr(tpl, "forced_hooks"):
        tpl.forced_hooks = None
    if hasattr(tpl, "controlnet_linked_list"):
        tpl.controlnet_linked_list = None
    if hasattr(tpl, "extra_preserved_memory_during_sampling"):
        tpl.extra_preserved_memory_during_sampling = 0
    if isinstance(getattr(tpl, "extra_model_patchers_during_sampling", None), list):
        tpl.extra_model_patchers_during_sampling = []
    if hasattr(tpl, "extra_concat_condition"):
        tpl.extra_concat_condition = None
    return tpl


def _reuse_cached_sharded_patcher(cached, unet, eff_tier: str, p):
    """Build a fresh per-request clone from *cached* with *unet*'s request-scoped options, wrappers, and hooks."""
    import comfy.model_patcher
    import comfy.utils
    from comfy.patcher_extension import WrappersMP

    reused = cached.clone()
    tier_key = _SHARD_TIER_CALLBACK_KEYS.get(eff_tier)
    keep_opt_keys = _SHARD_TIER_MODEL_OPTION_KEYS.get(eff_tier, ())

    if hasattr(unet, "attention_kernel"):
        reused.attention_kernel = unet.attention_kernel

    reused.model_options = comfy.utils.deepcopy_list_dict(getattr(unet, "model_options", None) or {})
    reused.model_options.setdefault("transformer_options", {})
    cached_opts = getattr(cached, "model_options", None) or {}
    for k in keep_opt_keys:
        if k in cached_opts:
            reused.model_options[k] = cached_opts[k]
    if eff_tier == "tier2":
        reused.model_options["pipeline_parallel_microbatch"] = _resolve_pp_microbatch_mode(p)
        executor = reused.model_options.get("pipeline_parallel_executor")
        if executor is not None and callable(getattr(executor, "claim_session", None)):
            executor.claim_session(reused)
    elif eff_tier == "tier3":
        tp_wrapper = getattr(reused, "tp_wrapper", None) or reused.model_options.get("tp_wrapper")
        if tp_wrapper is not None:
            if callable(getattr(tp_wrapper, "claim_session", None)):
                tp_wrapper.claim_session(reused)
            if callable(getattr(tp_wrapper, "install_target", None)):
                tp_wrapper.install_target()

    if isinstance(getattr(reused, "wrappers", None), dict):
        new_wrappers = {}
        for wtype, wmap in (getattr(unet, "wrappers", None) or {}).items():
            if isinstance(wmap, dict):
                new_wrappers[wtype] = {wk: list(wv) for wk, wv in wmap.items()}
        if tier_key:
            for wtype, wmap in (getattr(cached, "wrappers", None) or {}).items():
                if isinstance(wmap, dict) and tier_key in wmap:
                    new_wrappers.setdefault(wtype, {})[tier_key] = list(wmap[tier_key])
        reused.wrappers = new_wrappers

    if isinstance(getattr(reused, "callbacks", None), dict):
        new_callbacks = {}
        for ctype, cmap in (getattr(unet, "callbacks", None) or {}).items():
            if isinstance(cmap, dict):
                new_callbacks[ctype] = {ck: list(cv) for ck, cv in cmap.items()}
        if tier_key:
            for ctype, cmap in (getattr(cached, "callbacks", None) or {}).items():
                if isinstance(cmap, dict) and tier_key in cmap:
                    new_callbacks.setdefault(ctype, {})[tier_key] = list(cmap[tier_key])
        reused.callbacks = new_callbacks

    if isinstance(getattr(reused, "object_patches", None), dict):
        new_obj_patches = dict(getattr(unet, "object_patches", None) or {})
        if eff_tier == "tier3":
            cached_obj_patches = getattr(cached, "object_patches", None) or {}
            if "diffusion_model" in cached_obj_patches:
                new_obj_patches["diffusion_model"] = cached_obj_patches["diffusion_model"]
        reused.object_patches = new_obj_patches

    if isinstance(getattr(reused, "weight_wrapper_patches", None), dict):
        reused.weight_wrapper_patches = dict(getattr(unet, "weight_wrapper_patches", None) or {})

    if isinstance(getattr(reused, "attachments", None), dict):
        new_attachments = {}
        for k, val in (getattr(unet, "attachments", None) or {}).items():
            new_attachments[k] = val.on_model_patcher_clone() if hasattr(val, "on_model_patcher_clone") else val
        reused.attachments = new_attachments

    if isinstance(getattr(reused, "additional_models", None), dict):
        new_add_models = {}
        for k, models_list in (getattr(unet, "additional_models", None) or {}).items():
            new_add_models[k] = [m.clone() if callable(getattr(m, "clone", None)) else m for m in models_list]
        reused.additional_models = new_add_models

    if isinstance(getattr(reused, "injections", None), dict):
        reused.injections = {
            k: list(v) for k, v in (getattr(unet, "injections", None) or {}).items()
        }

    if hasattr(reused, "hook_patches") and isinstance(getattr(unet, "hook_patches", None), dict):
        reused.hook_patches = comfy.model_patcher.create_hook_patches_clone(unet.hook_patches)
    if hasattr(reused, "hook_patches_backup") and hasattr(unet, "hook_patches_backup"):
        hpb = unet.hook_patches_backup
        reused.hook_patches_backup = comfy.model_patcher.create_hook_patches_clone(hpb) if hpb else hpb
    if hasattr(reused, "cached_hook_patches") and isinstance(getattr(unet, "cached_hook_patches", None), dict):
        reused.cached_hook_patches = {
            group: dict(patches_map) for group, patches_map in unet.cached_hook_patches.items()
        }
    if hasattr(reused, "current_hooks") and hasattr(unet, "current_hooks"):
        ch = unet.current_hooks
        reused.current_hooks = ch.clone() if ch is not None and callable(getattr(ch, "clone", None)) else ch
    if hasattr(reused, "forced_hooks") and hasattr(unet, "forced_hooks"):
        fh = unet.forced_hooks
        reused.forced_hooks = fh.clone() if fh is not None and callable(getattr(fh, "clone", None)) else fh
    if hasattr(reused, "controlnet_linked_list") and hasattr(unet, "controlnet_linked_list"):
        reused.controlnet_linked_list = unet.controlnet_linked_list
    if hasattr(reused, "extra_preserved_memory_during_sampling") and hasattr(unet, "extra_preserved_memory_during_sampling"):
        reused.extra_preserved_memory_during_sampling = unet.extra_preserved_memory_during_sampling
    if hasattr(reused, "extra_model_patchers_during_sampling") and isinstance(getattr(unet, "extra_model_patchers_during_sampling", None), list):
        reused.extra_model_patchers_during_sampling = list(unet.extra_model_patchers_during_sampling)
    if hasattr(reused, "extra_concat_condition") and hasattr(unet, "extra_concat_condition"):
        reused.extra_concat_condition = unet.extra_concat_condition

    # Synchronize torch.compile state AFTER copying wrappers/object_patches so incoming
    # monolithic CompiledApplyModel never overwrites active PP/TP compiled trackers, and
    # Off / eager transitions cleanly clear shared PP/TP compiled runners.
    try:
        from modules_forge import args_parser, torch_compile

        sd_model = getattr(p, "sd_model", None) if p is not None else None
        expected_attn = torch_compile.resolve_attention_kernel(sd_model=sd_model, unet=unet, sharded=reused)
        if expected_attn is not None:
            reused.attention_kernel = expected_attn
            cached.attention_kernel = expected_attn
        disabled = _request_disables_compile(p, torch_compile)
        unet_compile = None if disabled else torch_compile.patcher_wrapper(unet)
        want_sharded_compile = (
            not disabled
            and _has_compile_intent(p, unet, prev_state={"patcher": cached}, torch_compile_mod=torch_compile)
        )
        if eff_tier == "tier2":
            if want_sharded_compile:
                fam = getattr(sd_model, "family", None) if sd_model is not None else None
                expected_settings = torch_compile.settings_key(args_parser.args, fam)
                expected_mode = torch_compile.effective_mode(args_parser.args)
                executor = reused.model_options.get("pipeline_parallel_executor")
                cached_tracker = cached_opts.get(torch_compile._PP_COMPILE_META_KEY)
                reusable_tracker = None
                if _pp_tracker_reusable(cached_tracker, executor, expected_settings, expected_mode, expected_attn, torch_compile):
                    reusable_tracker = cached_tracker
                elif _pp_tracker_reusable(unet_compile, executor, expected_settings, expected_mode, expected_attn, torch_compile):
                    reusable_tracker = unet_compile
                if reusable_tracker is not None:
                    if isinstance(getattr(cached, "model_options", None), dict):
                        cached.model_options[torch_compile._PP_COMPILE_META_KEY] = reusable_tracker
                        cached.model_options.pop(torch_compile._TP_COMPILE_META_KEY, None)
                    reused.model_options[torch_compile._PP_COMPILE_META_KEY] = reusable_tracker
                    reused.model_options.pop(torch_compile._TP_COMPILE_META_KEY, None)
                    if callable(getattr(reused, "remove_wrappers_with_key", None)):
                        reused.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, torch_compile.COMPILE_KEY)
                else:
                    upgraded = torch_compile.apply_pp_stages(reused, args_parser.args, family=fam)
                    if isinstance(upgraded, torch_compile.CompiledPPStages):
                        upgraded._attention_kernel = expected_attn
                        if isinstance(getattr(cached, "model_options", None), dict):
                            cached.model_options[torch_compile._PP_COMPILE_META_KEY] = upgraded
                            cached.model_options.pop(torch_compile._TP_COMPILE_META_KEY, None)
                        reused.model_options[torch_compile._PP_COMPILE_META_KEY] = upgraded
                        reused.model_options.pop(torch_compile._TP_COMPILE_META_KEY, None)
                    else:
                        torch_compile._clear_patcher_sharded_compile(cached)
                        torch_compile._clear_patcher_sharded_compile(reused)
                    if callable(getattr(reused, "remove_wrappers_with_key", None)):
                        reused.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, torch_compile.COMPILE_KEY)
            else:
                torch_compile._clear_patcher_sharded_compile(cached)
                torch_compile._clear_patcher_sharded_compile(reused)
                if callable(getattr(reused, "remove_wrappers_with_key", None)):
                    reused.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, torch_compile.COMPILE_KEY)
        elif eff_tier == "tier3":
            if want_sharded_compile:
                fam = getattr(sd_model, "family", None) if sd_model is not None else None
                expected_settings = torch_compile.settings_key(args_parser.args, fam)
                expected_mode = torch_compile.effective_mode(args_parser.args)
                tp_wrapper = getattr(reused, "tp_wrapper", None) or reused.model_options.get("tp_wrapper")
                cached_tracker = cached_opts.get(torch_compile._TP_COMPILE_META_KEY)
                reusable_tracker = None
                if _tp_tracker_reusable(cached_tracker, tp_wrapper, expected_settings, expected_mode, expected_attn, torch_compile):
                    reusable_tracker = cached_tracker
                elif _tp_tracker_reusable(unet_compile, tp_wrapper, expected_settings, expected_mode, expected_attn, torch_compile):
                    reusable_tracker = unet_compile
                if reusable_tracker is not None:
                    if isinstance(getattr(cached, "model_options", None), dict):
                        cached.model_options[torch_compile._TP_COMPILE_META_KEY] = reusable_tracker
                        cached.model_options.pop(torch_compile._PP_COMPILE_META_KEY, None)
                    reused.model_options[torch_compile._TP_COMPILE_META_KEY] = reusable_tracker
                    reused.model_options.pop(torch_compile._PP_COMPILE_META_KEY, None)
                    if callable(getattr(reused, "remove_wrappers_with_key", None)):
                        reused.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, torch_compile.COMPILE_KEY)
                else:
                    upgraded = torch_compile.apply_tp_ranks(reused, args_parser.args, family=fam)
                    if isinstance(upgraded, torch_compile.CompiledTPRanks):
                        upgraded._attention_kernel = expected_attn
                        if isinstance(getattr(cached, "model_options", None), dict):
                            cached.model_options[torch_compile._TP_COMPILE_META_KEY] = upgraded
                            cached.model_options.pop(torch_compile._PP_COMPILE_META_KEY, None)
                        reused.model_options[torch_compile._TP_COMPILE_META_KEY] = upgraded
                        reused.model_options.pop(torch_compile._PP_COMPILE_META_KEY, None)
                    else:
                        torch_compile._clear_patcher_sharded_compile(cached)
                        torch_compile._clear_patcher_sharded_compile(reused)
                    if callable(getattr(reused, "remove_wrappers_with_key", None)):
                        reused.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, torch_compile.COMPILE_KEY)
            else:
                torch_compile._clear_patcher_sharded_compile(cached)
                torch_compile._clear_patcher_sharded_compile(reused)
                if callable(getattr(reused, "remove_wrappers_with_key", None)):
                    reused.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, torch_compile.COMPILE_KEY)
        elif disabled:
            if callable(getattr(reused, "remove_wrappers_with_key", None)):
                reused.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, torch_compile.COMPILE_KEY)
    except Exception as exc:
        logger.debug("MultiGPU: cached torch.compile wrapper sync skipped (%s).", exc)

    return reused


def apply_multigpu(p, unet):
    """Unified MultiGPU diffusion entrypoint: applies CFG Split first, then VRAM sharding."""
    if unet is None:
        return unet
    if cfg_split_max_gpus(p) >= 2:
        unet = apply_cfg_split(p, unet)

    tier, shard_devices = resolve_effective_shard_mode(p, unet)
    prev_state = _get_active_shard_state(unet)
    if tier == "off" or len(shard_devices) < 2:
        compile_intent = _has_compile_intent(p, unet, prev_state=prev_state)
        cleared = _clear_active_diffusion_sharding(unet)
        return _ensure_monolithic_compile_if_wanted(p, cleared, compile_intent, source_unet=unet)

    sig = _desired_shard_signature(p, unet, tier, shard_devices)
    if prev_state is not None and prev_state.get("sig") == sig and _cached_sharded_patcher_valid(prev_state, unet):
        reused = _reuse_cached_sharded_patcher(prev_state["patcher"], unet, prev_state["eff_tier"], p)
        label = prev_state.get("infotext_label")
        if label and p is not None and getattr(p, "extra_generation_params", None) is not None:
            p.extra_generation_params["MultiGPU sharding"] = label
        return reused

    compile_intent = _has_compile_intent(p, unet, prev_state=prev_state)
    if prev_state is not None or getattr(unet, "tp_wrapper", None) is not None or getattr(unet, "shard_plan", None) is not None or getattr(unet, "peer_offload_plan", None) is not None:
        unet = _clear_active_diffusion_sharding(unet)

    orig_unet = unet
    if tier == "tier1":
        sharded = _apply_tier1_vram_pool(p, unet, shard_devices, want_compile=compile_intent)
    elif tier == "tier2":
        sharded = _apply_tier2_pipeline_parallel(p, unet, shard_devices, want_compile=compile_intent)
    else:
        sharded = _apply_tier3_tensor_parallel(p, unet, shard_devices, want_compile=compile_intent)

    eff_tier = None
    if getattr(sharded, "tp_wrapper", None) is not None:
        eff_tier = "tier3"
    elif getattr(sharded, "shard_plan", None) is not None and (getattr(sharded, "model_options", None) or {}).get("pipeline_parallel_executor") is not None:
        eff_tier = "tier2"
    elif getattr(sharded, "peer_offload_plan", None) is not None:
        eff_tier = "tier1"

    if eff_tier is not None:
        label = None
        if p is not None and isinstance(getattr(p, "extra_generation_params", None), dict):
            label = p.extra_generation_params.get("MultiGPU sharding")
        cached_template = _make_sharded_cache_template(sharded, eff_tier)
        _set_active_shard_state(orig_unet, {
            "sig": sig,
            "patcher": cached_template,
            "eff_tier": eff_tier,
            "infotext_label": label,
        }, extra_anchor=sharded)
        _log_multigpu_vram_summary(eff_tier, shard_devices)
    return sharded


def apply_te_sharding(clip, family=None):
    """Apply configured MultiGPU sharding (PP or TP) to a text encoder CLIP wrapper when available."""
    if clip is None or not is_available():
        return clip
    try:
        from modules import shared
        raw_mode = getattr(shared.opts, "multigpu_te_shard_mode", "Off")
    except Exception:
        raw_mode = "Off"
    mode = normalize_te_shard_mode(raw_mode)
    if mode == "off":
        return clip

    patcher = getattr(clip, "patcher", None)
    primary = getattr(patcher, "load_device", None) if patcher is not None else active_primary_device()
    if primary is None or getattr(primary, "type", None) == "cpu":
        return clip
    devices = resolve_shard_devices(primary_device=primary)
    if len(devices) < 2:
        return clip

    is_win = sys.platform == "win32"
    cpu_offload_mode = resolve_cpu_offload_mode()
    max_vram_list = resolve_max_vram_per_gpu_list(devices)
    allow_tp_post_overflow_fallback = False
    if mode == "auto":
        p2p_ok = all(can_p2p(a, b) for a in devices for b in devices if a != b)
        candidates = ("tp", "pp") if (_is_nccl_available(is_win) and p2p_ok) else ("pp", "tp")
    else:
        candidates = (mode,)

    if "tp" in candidates and cpu_offload_mode != "off":
        fallback_tp, fb_reason = _should_fallback_from_tp(clip, devices, p=None, role="text_encoder")
        if fallback_tp:
            logger.warning(
                "MultiGPU TE: Tensor Parallel cannot stay resident on GPUs (%s); "
                "automatically falling back to Pipeline Parallel with CPU offload.",
                fb_reason,
            )
            candidates = ("pp",)
        elif mode == "tp":
            candidates = ("tp", "pp")
            allow_tp_post_overflow_fallback = True

    backend_map = {
        "pp": (("modules_forge.pp_text_encoders", "modules_forge.pipeline_parallel"), ("apply_te_pipeline_parallel", "apply_te_sharding", "apply_te")),
        "tp": (("modules_forge.tp_sharding",), ("apply_te_tensor_parallel", "apply_te_sharding", "apply_te")),
    }
    orig_clip = clip
    classic_clip = None
    tp_overflowed = False
    for cand in candidates:
        if cand == "pp" and allow_tp_post_overflow_fallback and not tp_overflowed:
            break
        mod_names, fn_names = backend_map[cand]
        for mod_name in mod_names:
            try:
                mod = importlib.import_module(mod_name)
            except ImportError:
                continue
            apply_fn = next((getattr(mod, fn, None) for fn in fn_names if callable(getattr(mod, fn, None))), None)
            if apply_fn is None:
                continue
            if cand == "tp":
                target_clip = classic_clip if classic_clip is not None else orig_clip
                target_patcher = getattr(target_clip, "patcher", None)
                if target_patcher is not None and callable(getattr(target_patcher, "is_dynamic", None)) and target_patcher.is_dynamic():
                    classic_patcher = ensure_classic_patcher_for_sharding(target_patcher)
                    if classic_patcher is not target_patcher:
                        target_clip = target_clip.clone() if callable(getattr(target_clip, "clone", None)) else copy.copy(target_clip)
                        target_clip.patcher = classic_patcher
                        if hasattr(target_clip, "cond_stage_model"):
                            target_clip.cond_stage_model = classic_patcher.model
                    classic_clip = target_clip
            else:
                # Preserve Dynamic VRAM on orig_clip for TE PP so hybrid_vbar stays available
                # on overflow; apply_te_pipeline_parallel converts to classic delegate when it fits.
                target_clip = orig_clip
            call_kwargs: dict[str, Any] = {"family": family}
            try:
                sig = inspect.signature(apply_fn)
                has_var_kw = any(
                    param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
                )
                if cand == "pp":
                    if "reserve_bytes" in sig.parameters or has_var_kw:
                        call_kwargs["reserve_bytes"] = vram_pool_reserve_bytes()
                    if "max_vram_per_gpu_bytes" in sig.parameters or has_var_kw:
                        call_kwargs["max_vram_per_gpu_bytes"] = max_vram_list
                    if "cpu_offload_mode" in sig.parameters or has_var_kw:
                        call_kwargs["cpu_offload_mode"] = cpu_offload_mode
                if cand == "tp" and ("balance_mode" in sig.parameters or has_var_kw):
                    b_mode, c_weights = _resolve_tp_balance_and_weights(num_devices=len(devices))
                    call_kwargs["balance_mode"] = b_mode
                    if c_weights is not None and ("device_weights" in sig.parameters or has_var_kw):
                        call_kwargs["device_weights"] = c_weights
            except (TypeError, ValueError):
                pass
            if cand == "tp":
                supports_te = getattr(mod, "supports_tp_text_encoder", None)
                if callable(supports_te):
                    try:
                        if not supports_te(target_clip):
                            if mode == "auto":
                                continue
                            return orig_clip
                    except Exception:
                        if mode == "auto":
                            continue
                        return orig_clip
            sharded = apply_fn(target_clip, devices, **call_kwargs)
            if sharded is None or (mode == "auto" and sharded is target_clip):
                if mode == "auto":
                    continue
                return orig_clip
            if cand == "tp" and cpu_offload_mode != "off":
                post_ovf, post_reason = _tp_plan_exceeds_budgets(
                    getattr(getattr(sharded, "patcher", None), "tp_plan", None),
                    devices,
                    p=None,
                    role="text_encoder",
                )
                if post_ovf:
                    unshard_fn = getattr(mod, "unshard_tp_model", None)
                    if callable(unshard_fn):
                        try:
                            unshard_fn(sharded)
                        except Exception:
                            pass
                    logger.warning(
                        "MultiGPU TE: Tensor Parallel cannot stay resident on GPUs (%s); "
                        "automatically falling back to Pipeline Parallel with CPU offload.",
                        post_reason,
                    )
                    tp_overflowed = True
                    break
            _log_multigpu_vram_summary(f"te_{cand}", devices)
            return sharded
    logger.info("MultiGPU: Text Encoder %s sharding backend is not yet available; continuing without TE sharding.", mode)
    return orig_clip


def infotext_devices(sd_model) -> dict[str, str]:
    """Return non-default per-component device overrides and sharding modes for generation infotext."""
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
    if is_available():
        shard_mode = normalize_shard_mode(getattr(shared.opts, "multigpu_shard_mode", "Off"))
        if shard_mode != "off":
            out["MultiGPU shard mode"] = shard_mode
        te_shard_mode = normalize_te_shard_mode(getattr(shared.opts, "multigpu_te_shard_mode", "Off"))
        if te_shard_mode != "off":
            out["MultiGPU TE shard mode"] = te_shard_mode
    return out


def load_settings() -> dict[str, Any]:
    """Return device/offloading load-setting fields whenever >= 1 GPU is visible."""
    if not has_gpu():
        return {}
    from modules import shared

    out: dict[str, Any] = {
        "primary_device": str(active_primary_device()),
        "sd_unet_device": normalize_device_option(getattr(shared.opts, "sd_unet_device", "Default")),
        "sd_text_encoder_device": normalize_device_option(getattr(shared.opts, "sd_text_encoder_device", "Default")),
        "sd_vae_device": normalize_device_option(getattr(shared.opts, "sd_vae_device", "Default")),
    }
    if is_available():
        shard_mode = normalize_shard_mode(getattr(shared.opts, "multigpu_shard_mode", "Off"))
        if shard_mode != "off":
            out["multigpu_shard_mode"] = shard_mode
        te_shard_mode = normalize_te_shard_mode(getattr(shared.opts, "multigpu_te_shard_mode", "Off"))
        if te_shard_mode != "off":
            out["multigpu_te_shard_mode"] = te_shard_mode
            out["multigpu_shard_devices"] = normalize_shard_devices_option(
                getattr(shared.opts, "multigpu_shard_devices", "Auto (All GPUs)")
            )
            out["multigpu_cpu_offload_mode"] = normalize_cpu_offload_mode(
                getattr(shared.opts, "multigpu_cpu_offload_mode", "Auto (Overflow to CPU)")
            )
            out["multigpu_max_vram_per_gpu_gb"] = normalize_max_vram_per_gpu_option(
                getattr(shared.opts, "multigpu_max_vram_per_gpu_gb", "")
            )
            if te_shard_mode in ("tp", "auto"):
                out["multigpu_tp_balance"] = normalize_tp_balance_setting(
                    getattr(shared.opts, "multigpu_tp_balance", "Auto (Proportional / Asymmetric)")
                )
            if te_shard_mode in ("pp", "auto"):
                out["multigpu_vram_pool_reserve_mb"] = normalize_vram_pool_reserve_mb(
                    getattr(shared.opts, "multigpu_vram_pool_reserve_mb", 512)
                )
    return out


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
                if key in DEVICE_OPTION_KEYS and isinstance(cur_val, str) and choices and cur_val not in choices:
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
