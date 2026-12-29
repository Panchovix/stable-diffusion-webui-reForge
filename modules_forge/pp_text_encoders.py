"""Tier 2 Pipeline Parallelism planner and lifecycle helpers for standalone LLM Text Encoders.

Supports the four standalone LLM text encoder backbones in reForge:
- ``Llama2_`` (Qwen3, Qwen3-VL 2B-32B, Qwen2.5-VL, Mistral-24B, Ministral-3B, Gemma2/3, Llama, Ovis2.5)
- ``Qwen35Transformer`` (Qwen3.5 0.8B-27B hybrid 3:1 GatedDeltaNet / GatedAttention, optional MTP/DFlash)
- ``Gemma4Transformer`` (Gemma4 E2B/E4B/12B/31B with per-layer inputs, double-wide MLPs, and KV sharing)
- ``MuseGlimmerModel`` (Muse Glimmer with sliding-window ring KV and optional DFlash)

All planning runs cleanly without initializing CUDA (safe under ``CUDA_VISIBLE_DEVICES=""``).
"""

from __future__ import annotations

import copy
import dataclasses
import importlib
import inspect
import logging
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn as nn

import comfy.model_management
from comfy.patcher_extension import CallbacksMP

logger = logging.getLogger(__name__)

DEFAULT_RESERVE_BYTES = 512 * 1024 * 1024
TE_PP_CALLBACK_KEY = "te_pipeline_parallel"

_BACKBONE_PRELUDE_ATTRS = (
    "embed_tokens",
    "embed_tokens_per_layer",
    "per_layer_model_projection",
    "per_layer_projection_norm",
)

_BACKBONE_PRELUDE_BUFFERS = (
    "_global_inv_freq",
    "_sliding_inv_freq",
)

_BACKBONE_EPILOGUE_ATTRS = (
    "norm",
    "lm_head",
)

_BACKBONE_EPILOGUE_BUFFERS = (
    "_suppress_tokens",
)

_WRAPPER_PRELUDE_ATTRS = (
    "visual",
    "vision_model",
    "audio_model",
    "audio_tower",
    "multi_modal_projector",
    "audio_projector",
    "vision_projector",
    "mm_projector",
    "projector",
)

_WRAPPER_EPILOGUE_ATTRS = (
    "mtp",
    "dflash",
    "lm_head",
)


# ---------------------------------------------------------------------------
# PPShardPlan & partition_blocks_by_bytes (lazy import with local fallback)
# ---------------------------------------------------------------------------


@dataclass
class _FallbackPPShardPlan:
    stage_devices: list[torch.device]
    stage_ranges: list[tuple[int, int]]
    module_device_map: dict[str, torch.device]
    device_bytes: dict[torch.device, int]
    family: str = "te"
    prelude_modules: list[str] = field(default_factory=list)
    epilogue_modules: list[str] = field(default_factory=list)
    hybrid_vbar: bool = False
    device_budgets: dict[torch.device, int] = field(default_factory=dict)
    stage_budgets: list[int] = field(default_factory=list)

    def device_for(self, module_name: str, default: torch.device | None = None) -> torch.device:
        name = module_name or ""
        while True:
            dev = self.module_device_map.get(name)
            if dev is not None:
                return dev
            if "." not in name:
                break
            name = name.rsplit(".", 1)[0]
        if default is not None:
            return default
        return self.stage_devices[0]

    def stage_index_for(self, block_idx: int) -> int:
        for idx, (start, end) in enumerate(self.stage_ranges):
            if start <= block_idx < end:
                return idx
        raise IndexError(f"Block index {block_idx} out of range for stage_ranges={self.stage_ranges}")

    def active_devices(self) -> list[torch.device]:
        return list(self.stage_devices)


def _fallback_partition_blocks_by_bytes(
    block_bytes: list[int],
    stage_devices: list[torch.device],
    free_budgets: list[int],
    prelude_bytes: int = 0,
    epilogue_bytes: int = 0,
    flops_weights: list[float] | None = None,
) -> list[tuple[int, int]]:
    num_stages = len(stage_devices)
    num_blocks = len(block_bytes)
    if num_stages == 0:
        return []
    if num_stages == 1:
        return [(0, num_blocks)]
    if num_blocks == 0:
        return [(0, 0)] * num_stages

    weights_b = [max(0, int(b)) for b in block_bytes]
    total_blk = sum(weights_b)

    fixed = [0] * num_stages
    fixed[0] += max(0, int(prelude_bytes))
    fixed[-1] += max(0, int(epilogue_bytes))

    rem = [max(0, int(b) - f) for b, f in zip(free_budgets, fixed)]
    total_rem = sum(rem)

    if total_blk == 0:
        # Degenerate zero-byte blocks (e.g. empty stubs): split evenly by block count.
        weights_b = [1] * num_blocks
        total_blk = num_blocks

    if total_rem <= 0:
        targets = [total_blk / num_stages] * num_stages
    elif (
        flops_weights is not None
        and len(flops_weights) == num_stages
        and sum(max(0.0, float(w)) for w in flops_weights) > 0.0
        and total_blk <= 0.85 * total_rem
    ):
        fw = [max(0.0, float(w)) for w in flops_weights]
        fw_sum = sum(fw)
        raw_targets = [min(float(rem[k]), (fw[k] / fw_sum) * total_blk) for k in range(num_stages)]
        rt_sum = sum(raw_targets)
        if rt_sum > 0:
            scale = total_blk / rt_sum
            targets = [t * scale for t in raw_targets]
        else:
            targets = [(rem[k] / total_rem) * total_blk for k in range(num_stages)]
    else:
        targets = [(rem[k] / total_rem) * total_blk for k in range(num_stages)]

    prefix = [0] * (num_blocks + 1)
    for i, b in enumerate(weights_b):
        prefix[i + 1] = prefix[i] + b

    ranges: list[tuple[int, int]] = []
    prev = 0
    cum_target = 0.0
    enforce_non_empty = num_blocks >= num_stages
    for k in range(num_stages - 1):
        cum_target += targets[k]
        min_idx = (prev + 1) if enforce_non_empty else prev
        max_idx = (num_blocks - (num_stages - 1 - k)) if enforce_non_empty else num_blocks
        best_idx = min_idx
        best_err = abs(prefix[min_idx] - cum_target)
        for idx in range(min_idx + 1, max_idx + 1):
            err = abs(prefix[idx] - cum_target)
            if err < best_err:
                best_err = err
                best_idx = idx
        ranges.append((prev, best_idx))
        prev = best_idx
    ranges.append((prev, num_blocks))
    return ranges


def _resolve_pp_primitives():
    """Lazily import PPShardPlan and partition_blocks_by_bytes from pipeline_parallel with clean fallback."""
    plan_cls = _FallbackPPShardPlan
    part_fn = _fallback_partition_blocks_by_bytes
    try:
        mod = importlib.import_module("modules_forge.pipeline_parallel")
        cand_plan = getattr(mod, "PPShardPlan", None)
        cand_part = getattr(mod, "partition_blocks_by_bytes", None)
        if cand_plan is not None:
            plan_cls = cand_plan
        if callable(cand_part):
            part_fn = cand_part
    except ImportError:
        pass
    return plan_cls, part_fn


def _construct_plan(plan_cls, **kwargs):
    """Instantiate *plan_cls* passing only fields/parameters it accepts."""
    if dataclasses.is_dataclass(plan_cls):
        valid = {f.name for f in dataclasses.fields(plan_cls)}
        filtered = {k: v for k, v in kwargs.items() if k in valid}
        return plan_cls(**filtered)
    try:
        sig = inspect.signature(plan_cls)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_kw:
            return plan_cls(**kwargs)
        filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
        return plan_cls(**filtered)
    except (TypeError, ValueError):
        return plan_cls(**kwargs)


# ---------------------------------------------------------------------------
# TE Backbone Discovery
# ---------------------------------------------------------------------------


def _te_backbone_classes() -> tuple[type, ...]:
    classes: list[type] = []
    # Check Qwen35Transformer before Llama2_ (Qwen35Transformer subclasses Llama2_).
    for mod_name, cls_name in (
        ("comfy.text_encoders.qwen35", "Qwen35Transformer"),
        ("comfy.text_encoders.gemma4", "Gemma4Transformer"),
        ("comfy.text_encoders.muse_glimmer", "MuseGlimmerModel"),
        ("comfy.text_encoders.llama", "Llama2_"),
    ):
        try:
            mod = importlib.import_module(mod_name)
            cls = getattr(mod, cls_name, None)
            if isinstance(cls, type):
                classes.append(cls)
        except Exception:
            continue
    return tuple(classes)


def _unwrap_root_module(clip_or_model: Any) -> nn.Module | None:
    if clip_or_model is None:
        return None
    if isinstance(clip_or_model, nn.Module):
        return clip_or_model
    patcher = getattr(clip_or_model, "patcher", None)
    if patcher is not None:
        pmodel = getattr(patcher, "model", None)
        if isinstance(pmodel, nn.Module):
            return pmodel
    csm = getattr(clip_or_model, "cond_stage_model", None)
    if isinstance(csm, nn.Module):
        return csm
    inner = getattr(clip_or_model, "model", None)
    if isinstance(inner, nn.Module):
        return inner
    return None


def _is_unsupported_te_backbone(mod: nn.Module) -> bool:
    """Return True for custom-looped or composite TE backbones (e.g. ACE Music FlashLM) incompatible with TE PP."""
    return type(mod).__name__ in ("FlashLM", "AceMusicFlashTextEncoder") or callable(getattr(mod, "generate_stage", None))


def _find_te_backbone(clip_or_model: Any) -> tuple[nn.Module | None, str, nn.Module | None]:
    """Locate the first supported standalone LLM TE backbone inside *clip_or_model*."""
    root = _unwrap_root_module(clip_or_model)
    if root is None:
        return (None, "", None)
    if _is_unsupported_te_backbone(root):
        return (root, "", None)
    classes = _te_backbone_classes()
    if not classes:
        return (root, "", None)
    found: tuple[str, nn.Module] | None = None
    for name, mod in root.named_modules():
        if _is_unsupported_te_backbone(mod):
            return (root, "", None)
        if found is None and isinstance(mod, classes) and isinstance(getattr(mod, "layers", None), nn.ModuleList) and len(mod.layers) > 0:
            found = (name, mod)
    if found is not None:
        return (root, found[0], found[1])
    return (root, "", None)


def _find_parent_module(root: nn.Module, path: str) -> tuple[str, nn.Module | None]:
    if not path:
        return ("", None)
    parent_path = path.rsplit(".", 1)[0] if "." in path else ""
    if not parent_path:
        return ("", root)
    cur: nn.Module | None = root
    for part in parent_path.split("."):
        cur = getattr(cur, part, None)
        if not isinstance(cur, nn.Module):
            return ("", None)
    return (parent_path, cur)


def _join_path(prefix: str, child: str) -> str:
    if not prefix:
        return child
    if not child:
        return prefix
    return f"{prefix}.{child}"


def _normalize_devices(stage_devices: list[torch.device | str]) -> list[torch.device]:
    out: list[torch.device] = []
    seen = set()
    for d in stage_devices or ():
        if d is None:
            continue
        dev = torch.device(d) if isinstance(d, str) else d
        if dev not in seen:
            seen.add(dev)
            out.append(dev)
    return out


def detect_te_family(clip_or_model: Any) -> str | None:
    """Return canonical TE backbone family ('qwen35' | 'gemma4' | 'muse_glimmer' | 'llama') or None."""
    _root, _prefix, backbone = _find_te_backbone(clip_or_model)
    if backbone is None:
        return None
    cls_name = type(backbone).__name__
    if cls_name == "Qwen35Transformer":
        return "qwen35"
    if cls_name == "Gemma4Transformer":
        return "gemma4"
    if cls_name == "MuseGlimmerModel":
        return "muse_glimmer"
    layers = getattr(backbone, "layers", None)
    if isinstance(layers, nn.ModuleList) and len(layers) > 0 and all(
        hasattr(layer, "self_attn") and hasattr(layer, "mlp") for layer in layers
    ):
        return "llama"
    return None


def supports_pp_text_encoder(clip_or_model: Any) -> bool:
    """Return True if *clip_or_model* wraps a supported standalone LLM Text Encoder backbone."""
    return detect_te_family(clip_or_model) is not None


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------


def _resolve_te_device_cap(cap_spec: Any, device: torch.device, idx: int) -> int | None:
    if cap_spec is None:
        return None
    if isinstance(cap_spec, int):
        return cap_spec if cap_spec > 0 else None
    if isinstance(cap_spec, dict):
        val = cap_spec.get(device)
        if val is None:
            val = cap_spec.get(str(device))
        return int(val) if (val is not None and int(val) > 0) else None
    if isinstance(cap_spec, (list, tuple)):
        if not cap_spec:
            return None
        val = cap_spec[0] if len(cap_spec) == 1 else (cap_spec[idx] if 0 <= idx < len(cap_spec) else None)
        return int(val) if (val is not None and int(val) > 0) else None
    return None


def _query_free_budgets(
    stage_devices: list[torch.device],
    total_model_bytes: int,
    reserve_bytes: int,
    free_memory_fn: Callable[[torch.device], int] | None,
    max_vram_per_gpu_bytes: Any = None,
) -> tuple[list[int], dict[torch.device, int], bool]:
    budgets: list[int] = []
    device_budgets: dict[torch.device, int] = {}
    any_known = False
    all_known = True
    any_explicit_cap = False
    cuda_ready = bool(torch.cuda.is_initialized() and torch.cuda.is_available())
    gfm = comfy.model_management.get_free_memory
    is_real_gfm = (
        getattr(gfm, "__module__", None) == "comfy.model_management"
        and getattr(gfm, "__name__", None) == "get_free_memory"
    )
    fallback_free = max(total_model_bytes * 2, 16 * 1024 ** 3)

    for idx, dev in enumerate(stage_devices):
        cap = _resolve_te_device_cap(max_vram_per_gpu_bytes, dev, idx)
        dev_known = False
        usable = fallback_free
        if free_memory_fn is not None:
            usable = max(0, int(free_memory_fn(dev)) - reserve_bytes)
            dev_known = True
        elif not is_real_gfm:
            try:
                usable = max(0, int(gfm(dev)) - reserve_bytes)
                dev_known = True
            except Exception:
                usable = fallback_free
                dev_known = False
        elif dev.type == "cuda":
            if cuda_ready:
                try:
                    usable = max(0, int(gfm(dev)) - reserve_bytes)
                    dev_known = True
                except Exception:
                    usable = fallback_free
                    dev_known = False
        else:
            try:
                usable = max(0, int(gfm(dev)) - reserve_bytes)
                dev_known = True
            except Exception:
                usable = fallback_free
                dev_known = False

        if cap is not None:
            any_explicit_cap = True
            usable = min(usable, cap) if dev_known else cap
            dev_known = True

        budgets.append(usable)
        if dev_known:
            any_known = True
            device_budgets[dev] = usable
        else:
            all_known = False

    known = bool(any_known and (all_known or any_explicit_cap))
    return budgets, device_budgets, known


def build_te_pp_plan(
    model: Any,
    stage_devices: list[torch.device],
    *,
    reserve_bytes: int | None = DEFAULT_RESERVE_BYTES,
    free_memory_fn: Callable[[torch.device], int] | None = None,
    max_vram_per_gpu_bytes: Any = None,
    cpu_offload_mode: str = "auto",
):
    """Build a byte-weighted Pipeline Parallel shard plan for a standalone LLM Text Encoder.

    - Measures each transformer block via ``comfy.model_management.module_size(u)``.
    - Pins ``embed_tokens``, multimodal towers/projectors (``visual``, ``vision_model``,
      ``audio_model``, ``audio_tower``, ``multi_modal_projector``, ``audio_projector``),
      and Gemma4 per-layer input modules (``embed_tokens_per_layer``,
      ``per_layer_model_projection``, ``per_layer_projection_norm``) on ``d_0``.
    - Pins ``norm``, ``lm_head``, ``_suppress_tokens``, and optional ``mtp`` / ``dflash``
      on ``d_{K-1}``.
    - Maps every Gemma4 per-block buffer ``layer_scalar`` to its owning block's stage device.
    """
    devices = _normalize_devices(stage_devices)
    if not devices:
        raise ValueError("build_te_pp_plan requires at least one stage device")

    root, backbone_prefix, backbone = _find_te_backbone(model)
    if root is None or backbone is None:
        raise ValueError("build_te_pp_plan: unsupported text encoder (no Llama2_/Qwen35/Gemma4/MuseGlimmer backbone found)")

    wrapper_prefix, wrapper = _find_parent_module(root, backbone_prefix)
    d_0 = devices[0]
    d_last = devices[-1]

    module_device_map: dict[str, torch.device] = {}
    prelude_modules: list[str] = []
    epilogue_modules: list[str] = []
    seen_mod_ids: set[int] = {id(backbone), id(backbone.layers)}
    prelude_bytes = 0
    epilogue_bytes = 0

    def _pin_prelude_mod(path: str, mod: nn.Module) -> None:
        nonlocal prelude_bytes
        if not isinstance(mod, nn.Module) or id(mod) in seen_mod_ids:
            return
        seen_mod_ids.add(id(mod))
        prelude_modules.append(path)
        module_device_map[path] = d_0
        prelude_bytes += int(comfy.model_management.module_size(mod))

    def _pin_epilogue_mod(path: str, mod: nn.Module) -> None:
        nonlocal epilogue_bytes
        if not isinstance(mod, nn.Module) or id(mod) in seen_mod_ids:
            return
        seen_mod_ids.add(id(mod))
        epilogue_modules.append(path)
        module_device_map[path] = d_last
        epilogue_bytes += int(comfy.model_management.module_size(mod))

    # 1. Backbone prelude modules & buffers (d_0)
    for attr in _BACKBONE_PRELUDE_ATTRS:
        sub = getattr(backbone, attr, None)
        if isinstance(sub, nn.Module):
            _pin_prelude_mod(_join_path(backbone_prefix, attr), sub)

    backbone_buffers = getattr(backbone, "_buffers", {})
    for buf_name in _BACKBONE_PRELUDE_BUFFERS:
        buf = backbone_buffers.get(buf_name)
        if isinstance(buf, torch.Tensor):
            bpath = _join_path(backbone_prefix, buf_name)
            module_device_map[bpath] = d_0
            prelude_bytes += int(buf.nbytes)

    # 2. Backbone epilogue modules & buffers (d_{K-1})
    for attr in _BACKBONE_EPILOGUE_ATTRS:
        sub = getattr(backbone, attr, None)
        if isinstance(sub, nn.Module):
            _pin_epilogue_mod(_join_path(backbone_prefix, attr), sub)

    for buf_name in _BACKBONE_EPILOGUE_BUFFERS:
        buf = backbone_buffers.get(buf_name)
        if isinstance(buf, torch.Tensor):
            bpath = _join_path(backbone_prefix, buf_name)
            epilogue_modules.append(bpath)
            module_device_map[bpath] = d_last
            epilogue_bytes += int(buf.nbytes)

    # 3. Any remaining direct child of backbone (outside layers) pins on d_0
    for child_name, child_mod in backbone.named_children():
        if child_name == "layers":
            continue
        _pin_prelude_mod(_join_path(backbone_prefix, child_name), child_mod)

    # 4. Wrapper siblings (visual/vision_model/audio_tower/projectors -> d_0; mtp/dflash -> d_{K-1})
    if wrapper is not None:
        for attr in _WRAPPER_EPILOGUE_ATTRS:
            sub = getattr(wrapper, attr, None)
            if isinstance(sub, nn.Module):
                _pin_epilogue_mod(_join_path(wrapper_prefix, attr), sub)
        for attr in _WRAPPER_PRELUDE_ATTRS:
            sub = getattr(wrapper, attr, None)
            if isinstance(sub, nn.Module):
                _pin_prelude_mod(_join_path(wrapper_prefix, attr), sub)

    # 5. Walk ancestor chain from root -> backbone_prefix; pin non-ancestor siblings (e.g.
    # LTXAVTEModel.text_embedding_projection, connectors, auxiliary CLIPs) on d_0.
    if backbone_prefix:
        parts = backbone_prefix.split(".")
        cur_mod = root
        cur_prefix = ""
        for part in parts:
            for child_name, child_mod in cur_mod.named_children():
                if child_name == part:
                    continue
                _pin_prelude_mod(_join_path(cur_prefix, child_name), child_mod)
            cur_mod = getattr(cur_mod, part)
            cur_prefix = _join_path(cur_prefix, part)

    # 6. Byte-weighted partitioning of transformer blocks
    block_bytes = [int(comfy.model_management.module_size(layer)) for layer in backbone.layers]
    total_model_bytes = prelude_bytes + sum(block_bytes) + epilogue_bytes

    eff_reserve = DEFAULT_RESERVE_BYTES if reserve_bytes is None else max(0, int(reserve_bytes))
    free_budgets, device_budgets, known_budgets = _query_free_budgets(
        devices,
        total_model_bytes,
        eff_reserve,
        free_memory_fn,
        max_vram_per_gpu_bytes=max_vram_per_gpu_bytes,
    )

    plan_cls, partition_fn = _resolve_pp_primitives()
    stage_ranges = partition_fn(
        block_bytes,
        devices,
        free_budgets,
        prelude_bytes=prelude_bytes,
        epilogue_bytes=epilogue_bytes,
    )

    device_bytes: dict[torch.device, int] = {d: 0 for d in devices}
    stage_bytes: list[int] = [0] * len(devices)
    device_bytes[d_0] += prelude_bytes
    device_bytes[d_last] += epilogue_bytes
    stage_bytes[0] += prelude_bytes
    stage_bytes[-1] += epilogue_bytes

    for stage_idx, (start, end) in enumerate(stage_ranges):
        dev = devices[stage_idx]
        for layer_idx in range(start, end):
            lpath = _join_path(backbone_prefix, f"layers.{layer_idx}")
            module_device_map[lpath] = dev
            layer_mod = backbone.layers[layer_idx]
            if "layer_scalar" in getattr(layer_mod, "_buffers", {}):
                module_device_map[f"{lpath}.layer_scalar"] = dev
            device_bytes[dev] += block_bytes[layer_idx]
            stage_bytes[stage_idx] += block_bytes[layer_idx]

    per_stage_overflow = any(stage_bytes[k] > free_budgets[k] for k in range(len(devices)))
    eff_offload = str(cpu_offload_mode or "auto").strip().lower()
    if eff_offload == "off":
        hybrid_vbar = False
    elif eff_offload == "force_hybrid":
        hybrid_vbar = True
    else:
        hybrid_vbar = bool(known_budgets and (total_model_bytes > sum(free_budgets) or per_stage_overflow))

    return _construct_plan(
        plan_cls,
        stage_devices=list(devices),
        stage_ranges=list(stage_ranges),
        module_device_map=module_device_map,
        device_bytes=device_bytes,
        family="te",
        prelude_modules=prelude_modules,
        epilogue_modules=epilogue_modules,
        hybrid_vbar=hybrid_vbar,
        device_budgets=device_budgets,
        stage_budgets=list(free_budgets) if known_budgets else [],
    )


# ---------------------------------------------------------------------------
# Buffer placement & runtime application / restoration
# ---------------------------------------------------------------------------


def _can_move_to_device(target_device: torch.device) -> bool:
    if target_device.type == "cpu":
        return True
    if target_device.type == "cuda":
        return bool(torch.cuda.is_initialized() and torch.cuda.is_available())
    return False


def sync_te_pp_buffers(model: Any, plan: Any) -> None:
    """Move non-leaf TE buffers (Gemma4 ``layer_scalar``, ``_suppress_tokens``, inv_freq) to planned devices."""
    root, backbone_prefix, backbone = _find_te_backbone(model)
    if root is None or backbone is None or plan is None:
        return

    # Per-block non-leaf buffers (e.g. Gemma4 TransformerBlockGemma4.layer_scalar)
    for idx, layer in enumerate(backbone.layers):
        lpath = _join_path(backbone_prefix, f"layers.{idx}")
        buffers = getattr(layer, "_buffers", {})
        for buf_name, buf in list(buffers.items()):
            if not isinstance(buf, torch.Tensor) or buf.device.type == "meta":
                continue
            target_dev = plan.device_for(f"{lpath}.{buf_name}", default=plan.device_for(lpath))
            if target_dev is not None and buf.device != target_dev and _can_move_to_device(target_dev):
                layer._buffers[buf_name] = buf.to(target_dev)

    # Backbone-level buffers (_suppress_tokens on d_{K-1}, _global_inv_freq / _sliding_inv_freq on d_0)
    b_buffers = getattr(backbone, "_buffers", {})
    for buf_name, buf in list(b_buffers.items()):
        if not isinstance(buf, torch.Tensor) or buf.device.type == "meta":
            continue
        bpath = _join_path(backbone_prefix, buf_name)
        target_dev = plan.device_for(bpath, default=plan.stage_devices[0])
        if target_dev is not None and buf.device != target_dev and _can_move_to_device(target_dev):
            backbone._buffers[buf_name] = buf.to(target_dev)


def _layer_devices_from_plan(num_layers: int, plan: Any) -> list[torch.device]:
    layer_devices: list[torch.device] = [plan.stage_devices[0]] * num_layers
    for stage_idx, (start, end) in enumerate(plan.stage_ranges):
        dev = plan.stage_devices[stage_idx]
        for i in range(start, min(end, num_layers)):
            layer_devices[i] = dev
    return layer_devices


def _make_on_load_buffer_sync(plan: Any):
    def _on_te_pp_load(patcher, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False):
        sync_te_pp_buffers(patcher, plan)

    _on_te_pp_load._is_te_pp_buffer_sync = True
    return _on_te_pp_load


def apply_te_pipeline_parallel(
    clip: Any,
    stage_devices: list[torch.device],
    *,
    reserve_bytes: int | None = None,
    family: Any = None,
    free_memory_fn: Callable[[torch.device], int] | None = None,
    max_vram_per_gpu_bytes: Any = None,
    cpu_offload_mode: str | None = None,
):
    """Apply Tier 2 Pipeline Parallelism to a standalone LLM Text Encoder CLIP wrapper.

    Returns ``None`` when *clip* is unsupported or fewer than 2 stage devices are supplied
    so callers such as ``multigpu.apply_te_sharding`` in ``auto`` mode fall back cleanly.
    """
    del family  # Backbone discovery inspects actual nn.Module classes directly.
    if clip is None:
        return None
    devices = _normalize_devices(stage_devices)
    if len(devices) < 2:
        return None
    _root, _prefix, orig_backbone = _find_te_backbone(clip)
    if orig_backbone is None or detect_te_family(clip) is None or len(getattr(orig_backbone, "layers", ())) < 2:
        return None

    # Lazily install MultiGPU runtime hooks when TE PP activates.
    for _mod_name in ("modules_forge.comfy_multigpu_patcher", "modules_forge.multigpu_prefetch"):
        try:
            _mod = importlib.import_module(_mod_name)
            _install = getattr(_mod, "install", None)
            if callable(_install):
                _install()
        except ImportError:
            pass

    # Clone CLIP wrapper cleanly so caller's original wrapper is not mutated directly.
    if callable(getattr(clip, "clone", None)):
        new_clip = clip.clone()
    else:
        new_clip = copy.copy(clip)
        if getattr(clip, "patcher", None) is not None and callable(getattr(clip.patcher, "clone", None)):
            new_clip.patcher = clip.patcher.clone()

    if reserve_bytes is None:
        try:
            from modules_forge import multigpu
            eff_reserve = int(multigpu.vram_pool_reserve_bytes())
        except Exception:
            eff_reserve = DEFAULT_RESERVE_BYTES
    else:
        eff_reserve = max(0, int(reserve_bytes))

    eff_caps = max_vram_per_gpu_bytes
    if eff_caps is None:
        try:
            from modules_forge import multigpu
            eff_caps = multigpu.resolve_max_vram_per_gpu_list(devices)
        except Exception:
            eff_caps = None

    if cpu_offload_mode is None:
        try:
            from modules_forge import multigpu
            eff_offload = multigpu.resolve_cpu_offload_mode()
        except Exception:
            eff_offload = "auto"
    else:
        eff_offload = str(cpu_offload_mode).strip().lower()

    plan = build_te_pp_plan(
        new_clip,
        devices,
        reserve_bytes=eff_reserve,
        free_memory_fn=free_memory_fn,
        max_vram_per_gpu_bytes=eff_caps,
        cpu_offload_mode=eff_offload,
    )

    patcher = getattr(new_clip, "patcher", None)
    if patcher is not None and callable(getattr(patcher, "is_dynamic", None)) and patcher.is_dynamic() and not plan.hybrid_vbar:
        try:
            from modules_forge import multigpu
            classic_patcher = multigpu.ensure_classic_patcher_for_sharding(patcher)
            if classic_patcher is not patcher:
                new_clip.patcher = classic_patcher
                if hasattr(new_clip, "cond_stage_model"):
                    new_clip.cond_stage_model = classic_patcher.model
                patcher = classic_patcher
        except Exception as exc:
            logger.debug("MultiGPU TE PP: classic patcher conversion skipped (%s).", exc)

    _new_root, _new_prefix, backbone = _find_te_backbone(new_clip)
    if backbone is None:
        return None

    layer_devices = _layer_devices_from_plan(len(backbone.layers), plan)
    from modules_forge import pp_te_runtime

    pp_te_runtime.attach_te_pp_runtime(
        new_clip,
        layer_devices,
        entry_device=plan.stage_devices[0],
        epilogue_device=plan.stage_devices[-1],
        plan=plan,
    )

    if patcher is not None:
        patcher.shard_plan = plan
        patcher.load_device = plan.stage_devices[0]
        if isinstance(getattr(patcher, "model_options", None), dict):
            patcher.model_options["pipeline_parallel_plan"] = plan
        # Replace any prior TE PP buffer-sync callback cleanly via ModelPatcher callback API.
        sync_cb = _make_on_load_buffer_sync(plan)
        if callable(getattr(patcher, "remove_callbacks_with_key", None)) and callable(getattr(patcher, "add_callback_with_key", None)):
            patcher.remove_callbacks_with_key(CallbacksMP.ON_LOAD, TE_PP_CALLBACK_KEY)
            patcher.add_callback_with_key(CallbacksMP.ON_LOAD, TE_PP_CALLBACK_KEY, sync_cb)
        else:
            callbacks = getattr(patcher, "callbacks", None)
            if isinstance(callbacks, dict):
                callbacks.setdefault(CallbacksMP.ON_LOAD, {})[TE_PP_CALLBACK_KEY] = [sync_cb]

    sync_te_pp_buffers(new_clip, plan)
    logger.info(
        "MultiGPU TE PP (%s): %d layers partitioned across %d device(s): %s",
        detect_te_family(new_clip) or "te",
        len(backbone.layers),
        len(plan.stage_devices),
        ", ".join(f"{d} [{s}:{e}]" for d, (s, e) in zip(plan.stage_devices, plan.stage_ranges)),
    )
    return new_clip


def unshard_te_pipeline_parallel(clip: Any) -> None:
    """Restore a Pipeline Parallel text encoder CLIP wrapper / patcher / module to unsharded state."""
    if clip is None:
        return

    _root, _prefix, backbone = _find_te_backbone(clip)
    if backbone is not None:
        from modules_forge import pp_te_runtime

        pp_te_runtime.detach_te_pp_runtime(clip)

    patcher = getattr(clip, "patcher", None)
    if patcher is None and hasattr(clip, "shard_plan") and hasattr(clip, "model_options"):
        patcher = clip

    if patcher is not None:
        patcher.shard_plan = None
        if isinstance(getattr(patcher, "model_options", None), dict):
            patcher.model_options.pop("pipeline_parallel_plan", None)
        if callable(getattr(patcher, "remove_callbacks_with_key", None)):
            patcher.remove_callbacks_with_key(CallbacksMP.ON_LOAD, TE_PP_CALLBACK_KEY)
        else:
            callbacks = getattr(patcher, "callbacks", None)
            if isinstance(callbacks, dict):
                on_load = callbacks.get(CallbacksMP.ON_LOAD)
                if isinstance(on_load, dict):
                    on_load.pop(TE_PP_CALLBACK_KEY, None)
        # Restore buffers to offload_device if safe (never initializing CUDA).
        offload_dev = getattr(patcher, "offload_device", None)
        if backbone is not None and offload_dev is not None and _can_move_to_device(offload_dev):
            for layer in backbone.layers:
                for buf_name, buf in list(getattr(layer, "_buffers", {}).items()):
                    if isinstance(buf, torch.Tensor) and buf.device.type != "meta" and buf.device != offload_dev:
                        layer._buffers[buf_name] = buf.to(offload_dev)
            for buf_name, buf in list(getattr(backbone, "_buffers", {}).items()):
                if isinstance(buf, torch.Tensor) and buf.device.type != "meta" and buf.device != offload_dev:
                    backbone._buffers[buf_name] = buf.to(offload_dev)


__all__ = [
    "DEFAULT_RESERVE_BYTES",
    "detect_te_family",
    "supports_pp_text_encoder",
    "build_te_pp_plan",
    "sync_te_pp_buffers",
    "apply_te_pipeline_parallel",
    "unshard_te_pipeline_parallel",
]
