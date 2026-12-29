"""Tier 1 Virtual VRAM / Inter-GPU Offload Pool for reForge.

Parks overflow model blocks in secondary peer GPUs while keeping the resident
prefix on the compute GPU (preserving AIMDO VBAR / CUDA Graphs on the prefix),
and streams overflow blocks into a 2-slot ping-pong `uint8` ring buffer on the
compute GPU with asynchronous `N+1` peer-to-peer lookahead.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import logging
import os
import threading
import types
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn as nn

import comfy.lora
import comfy.memory_management
import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.utils
from comfy.patcher_extension import CallbacksMP, WrappersMP
from comfy.quant_ops import QuantizedTensor

logger = logging.getLogger(__name__)

TINY_MODULE_THRESHOLD_BYTES: int = 16 * 1024
DEFAULT_RESERVE_BYTES: int = 512 * 1024 * 1024
VRAM_POOL_CALLBACK_KEY: str = "vram_pool_tier1"

_PINNED_PRIMARY_PARAM_NAMES: frozenset[str] = frozenset({
    "input_scale",
    "pre_quant_scale",
    "scale_shift_table",
})

_PINNED_PRIMARY_MODULE_TOKENS: tuple[str, ...] = (
    "input_scale",
    "pre_quant_scale",
    "scale_shift_table",
)

_SDNQ_MODULE_SIDECHANNEL_ATTRS: tuple[str, ...] = (
    "_sdnq_sidechannel_loras",
    "sdnq_sidechannel_loras",
    "_sdnq_sidechannel",
    "sidechannel_loras",
)

_DimensionBackup = collections.namedtuple("Dimension", ["weight", "inplace_update"])

_ACTIVE_RINGS_LOCK = threading.Lock()
_ACTIVE_RINGS: "weakref.WeakSet[PeerPrefetchRing]" = weakref.WeakSet()

_PEER_OPS_HOOKS_LOCK = threading.Lock()
_PEER_OPS_HOOKS_INSTALLED: bool = False
_ORIG_CAST_BIAS_WEIGHT = None
_ORIG_COMBINED_LINEAR_PREPARE = None


def install_peer_ops_hooks() -> None:
    """Lazily wrap ``comfy.ops.cast_bias_weight`` and ``comfy.ops.CombinedLinear.prepare`` for Tier 1."""
    global _PEER_OPS_HOOKS_INSTALLED
    global _ORIG_CAST_BIAS_WEIGHT
    global _ORIG_COMBINED_LINEAR_PREPARE

    if _PEER_OPS_HOOKS_INSTALLED:
        return
    with _PEER_OPS_HOOKS_LOCK:
        if _PEER_OPS_HOOKS_INSTALLED:
            return

        orig_cast = comfy.ops.cast_bias_weight
        orig_prepare = comfy.ops.CombinedLinear.prepare
        _ORIG_CAST_BIAS_WEIGHT = orig_cast
        _ORIG_COMBINED_LINEAR_PREPARE = orig_prepare

        @functools.wraps(orig_cast)
        def _peer_cast_bias_weight(
            s,
            input=None,
            dtype=None,
            device=None,
            bias_dtype=None,
            offloadable=False,
            compute_dtype=None,
            want_requant=False,
        ):
            peer_prefetched = getattr(s, "_peer_prefetched", None)
            if peer_prefetched is not None and not hasattr(s, "_v"):
                eff_dtype = dtype
                eff_bias_dtype = bias_dtype
                eff_device = device
                if input is not None:
                    if eff_dtype is None:
                        eff_dtype = input.dtype
                    if eff_bias_dtype is None:
                        eff_bias_dtype = eff_dtype
                    if eff_device is None:
                        eff_device = input.device
                if eff_device is None or peer_prefetched[0] is None or peer_prefetched[0].device == eff_device:
                    non_blocking = comfy.model_management.device_supports_non_blocking(eff_device)
                    weight, bias = peer_prefetched
                    weight_has_function = len(s.weight_function) > 0
                    bias_has_function = len(s.bias_function) > 0
                    if bias is None and s.bias is not None:
                        bias = (
                            s.bias
                            if (eff_device is None or s.bias.device == eff_device)
                            else comfy.model_management.cast_to(
                                s.bias,
                                None,
                                eff_device,
                                non_blocking=non_blocking,
                                copy=bias_has_function,
                            )
                        )
                    if bias is not None:
                        bias = bias.to(dtype=eff_bias_dtype, copy=bias_has_function)
                        for f in s.bias_function:
                            bias = f(bias)
                    if weight is not None and (weight_has_function or weight.dtype != eff_dtype):
                        weight = (
                            weight.to(dtype=eff_dtype)
                            if isinstance(weight, QuantizedTensor)
                            else weight.to(dtype=eff_dtype, copy=weight_has_function)
                        )
                        if isinstance(weight, QuantizedTensor):
                            weight = weight.dequantize()
                        for f in s.weight_function:
                            weight = f(weight)
                    return (weight, bias, (None, None, None)) if offloadable else (weight, bias)
            return orig_cast(
                s,
                input=input,
                dtype=dtype,
                device=device,
                bias_dtype=bias_dtype,
                offloadable=offloadable,
                compute_dtype=compute_dtype,
                want_requant=want_requant,
            )

        @functools.wraps(orig_prepare)
        def _peer_combined_linear_prepare(self, device):
            if any(
                getattr(m, "_peer_source_device", None) is not None or not hasattr(m, "_v")
                for m in self.linears
            ):
                return
            return orig_prepare(self, device)

        comfy.ops.cast_bias_weight = _peer_cast_bias_weight
        comfy.ops.CombinedLinear.prepare = _peer_combined_linear_prepare
        _PEER_OPS_HOOKS_INSTALLED = True


def _ensure_tier1_hooks() -> None:
    from modules_forge import comfy_multigpu_patcher, multigpu_prefetch

    comfy_multigpu_patcher.install()
    multigpu_prefetch.install()
    install_peer_ops_hooks()

_NORM_TYPES: tuple[type[nn.Module], ...] = tuple(
    t
    for t in (
        nn.LayerNorm,
        nn.GroupNorm,
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
        getattr(nn, "RMSNorm", None),
    )
    if t is not None
)

_EMBED_TYPES: tuple[type[nn.Module], ...] = (nn.Embedding, nn.EmbeddingBag)
_COMPUTE_LAYER_TYPES: tuple[type[nn.Module], ...] = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)


def _normalize_device(device: torch.device | str | None) -> torch.device | None:
    if device is None:
        return None
    if isinstance(device, torch.device):
        return device
    return torch.device(device)


def _is_ggml_tensor(tensor: Any) -> bool:
    if not isinstance(tensor, torch.Tensor):
        return False
    if isinstance(tensor, QuantizedTensor):
        return False
    return getattr(tensor, "tensor_type", None) is not None and hasattr(tensor, "tensor_shape")


def _get_ggml_tensor_cls():
    from modules_forge.gguf.ops import GGMLTensor

    return GGMLTensor


def _unwrap_ggml_raw(tensor: torch.Tensor) -> torch.Tensor:
    return torch.Tensor.as_subclass(tensor, torch.Tensor)


def _is_meta_tensor(tensor: Any) -> bool:
    if tensor is None:
        return False
    if isinstance(tensor, QuantizedTensor):
        return bool(getattr(tensor._qdata, "is_meta", False))
    return bool(getattr(tensor, "is_meta", False))


def _has_file_slice(tensor: Any) -> bool:
    if tensor is None or not isinstance(tensor, torch.Tensor):
        return False
    target = tensor._qdata if isinstance(tensor, QuantizedTensor) else tensor
    try:
        storage = target.untyped_storage()
    except Exception:
        return False
    return getattr(storage, "_comfy_tensor_file_slice", None) is not None


def _tensor_nbytes(tensor: Any) -> int:
    if tensor is None or not isinstance(tensor, torch.Tensor):
        return 0
    if isinstance(tensor, QuantizedTensor):
        total = int(tensor._qdata.numel() * tensor._qdata.element_size())
        params = getattr(tensor, "_params", None)
        if params is not None:
            for f in dataclasses.fields(params):
                v = getattr(params, f.name, None)
                if isinstance(v, torch.Tensor):
                    total += int(v.numel() * v.element_size())
        return total
    if _is_ggml_tensor(tensor):
        raw = _unwrap_ggml_raw(tensor)
        return int(raw.numel() * raw.element_size())
    return int(tensor.numel() * tensor.element_size())


def _aligned_size_for_tensors(tensors: list[Any]) -> int:
    unwrapped: list[Any] = []
    for t in tensors:
        if t is None:
            unwrapped.append(None)
        elif _is_ggml_tensor(t):
            unwrapped.append(_unwrap_ggml_raw(t))
        else:
            unwrapped.append(t)
    return int(comfy.memory_management.vram_aligned_size(unwrapped))


def _module_weight_bias_tensors(module: nn.Module) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    w = getattr(module, "weight", None)
    b = getattr(module, "bias", None)
    if not isinstance(w, torch.Tensor):
        w = None
    if not isinstance(b, torch.Tensor):
        b = None
    return w, b


def _module_weight_bias_bytes(module: nn.Module) -> int:
    w, b = _module_weight_bias_tensors(module)
    return _tensor_nbytes(w) + _tensor_nbytes(b)


def _module_aligned_bytes(module: nn.Module) -> int:
    w, b = _module_weight_bias_tensors(module)
    if w is None and b is None:
        return 0
    return _aligned_size_for_tensors([w, b])


def _is_pinned_primary_module(module_name: str, module: nn.Module) -> bool:
    """Return True if *module* must remain pinned on compute_device (never offloaded to peer)."""
    if isinstance(module, comfy.ops.WritableWeight):
        return True

    w, b = _module_weight_bias_tensors(module)
    if w is None and b is None:
        return True

    if isinstance(module, _NORM_TYPES) or isinstance(module, _EMBED_TYPES):
        return True

    cls_low = type(module).__name__.lower()
    if not isinstance(module, _COMPUTE_LAYER_TYPES):
        if "norm" in cls_low or "embed" in cls_low:
            return True

    low_name = (module_name or "").lower()
    if low_name:
        last_seg = low_name.rsplit(".", 1)[-1]
        if last_seg in _PINNED_PRIMARY_PARAM_NAMES:
            return True
        if any(tok in low_name for tok in _PINNED_PRIMARY_MODULE_TOKENS):
            return True

    if _module_weight_bias_bytes(module) <= TINY_MODULE_THRESHOLD_BYTES:
        return True

    return False


def _default_free_memory(device: torch.device) -> int:
    if device.type == "cuda" and not (torch.cuda.is_initialized() and torch.cuda.is_available()):
        return 0
    try:
        return int(comfy.model_management.get_free_memory(device))
    except Exception:
        return 0


def _default_can_p2p(src: torch.device, dst: torch.device) -> bool:
    try:
        from modules_forge import multigpu

        return bool(multigpu.can_p2p(src, dst))
    except Exception:
        return False


def _code_references_name(code_obj: types.CodeType, target: str) -> bool:
    if target in code_obj.co_names:
        return True
    for const in code_obj.co_consts:
        if isinstance(const, types.CodeType) and _code_references_name(const, target):
            return True
    return False


def _code_references_var_or_name(code_obj: types.CodeType, target: str) -> bool:
    if target in code_obj.co_varnames or target in code_obj.co_names or target in code_obj.co_freevars:
        return True
    for const in code_obj.co_consts:
        if isinstance(const, types.CodeType) and _code_references_var_or_name(const, target):
            return True
    return False


def _model_uses_prefetch_queue(model: Any) -> bool:
    """Detect whether *model* drives `make_prefetch_queue` with `transformer_options`."""
    if model is None:
        return False
    candidates = [model]
    dm = getattr(model, "diffusion_model", None)
    if dm is not None and dm is not model:
        candidates.append(dm)
    seen_classes: set[type] = set()
    for obj in candidates:
        for cls in type(obj).__mro__:
            if cls in seen_classes or cls in (object, nn.Module):
                continue
            seen_classes.add(cls)
            for attr_val in cls.__dict__.values():
                fn = attr_val
                if isinstance(fn, (staticmethod, classmethod)):
                    fn = fn.__func__
                code = getattr(fn, "__code__", None)
                if (
                    isinstance(code, types.CodeType)
                    and _code_references_name(code, "make_prefetch_queue")
                    and _code_references_var_or_name(code, "transformer_options")
                ):
                    return True
    return False


def _block_key(block: Any) -> int | tuple[int, ...]:
    if isinstance(block, nn.Module):
        return id(block)
    if isinstance(block, (list, tuple)):
        return tuple(id(m) for m in block if isinstance(m, nn.Module))
    return id(block)


def _iter_block_roots(block: Any):
    if isinstance(block, nn.Module):
        yield block
    elif isinstance(block, (list, tuple)):
        for m in block:
            if isinstance(m, nn.Module):
                yield m


def _strip_asym_decode_lut(tensor: torch.Tensor) -> torch.Tensor:
    if isinstance(tensor, QuantizedTensor):
        params = getattr(tensor, "_params", None)
        if params is not None and hasattr(params, "decode_lut") and getattr(params, "decode_lut", None) is not None:
            new_params = dataclasses.replace(params, decode_lut=None)
            return tensor._copy_with(params=new_params, clone_params=False)
    return tensor


def _allocate_empty_like_on_device(template: torch.Tensor, device: torch.device) -> torch.Tensor:
    if isinstance(template, QuantizedTensor):
        clean_template = _strip_asym_decode_lut(template)
        empty_qdata = torch.empty(
            clean_template._qdata.shape,
            dtype=clean_template._qdata.dtype,
            device=device,
        )
        params = clean_template._params
        tensor_fields = set(params._tensor_fields())
        kwargs: dict[str, Any] = {}
        for f in dataclasses.fields(params):
            val = getattr(params, f.name)
            if f.name in tensor_fields and isinstance(val, torch.Tensor):
                kwargs[f.name] = torch.empty(val.shape, dtype=val.dtype, device=device)
            else:
                kwargs[f.name] = val
        dst_params = type(params)(**kwargs)
        return QuantizedTensor(empty_qdata, clean_template._layout_cls, dst_params)
    if _is_ggml_tensor(template):
        raw = _unwrap_ggml_raw(template)
        dst_raw = torch.empty(raw.shape, dtype=raw.dtype, device=device)
        ggml_cls = _get_ggml_tensor_cls()
        return ggml_cls(
            dst_raw,
            tensor_type=template.tensor_type,
            tensor_shape=template.tensor_shape,
            patches=list(getattr(template, "patches", [])),
        )
    return torch.empty(template.shape, dtype=template.dtype, device=device)


def _materialize_file_slice_to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor | None:
    if not _has_file_slice(tensor):
        return None
    if _is_ggml_tensor(tensor):
        raw = _unwrap_ggml_raw(tensor)
        dst_raw = torch.empty(raw.shape, dtype=raw.dtype, device=device)
        ok = comfy.memory_management.read_tensor_file_slice_into(raw, dst_raw)
        if not ok:
            return None
        ggml_cls = _get_ggml_tensor_cls()
        return ggml_cls(
            dst_raw,
            tensor_type=tensor.tensor_type,
            tensor_shape=tensor.tensor_shape,
            patches=list(getattr(tensor, "patches", [])),
        )
    dst = _allocate_empty_like_on_device(tensor, device)
    ok = comfy.memory_management.read_tensor_file_slice_into(tensor, dst)
    if not ok:
        return None
    return dst


def _clone_tensor_safe(tensor: torch.Tensor) -> torch.Tensor:
    if _is_ggml_tensor(tensor):
        raw = _unwrap_ggml_raw(tensor).clone()
        ggml_cls = _get_ggml_tensor_cls()
        return ggml_cls(
            raw,
            tensor_type=tensor.tensor_type,
            tensor_shape=tensor.tensor_shape,
            patches=list(getattr(tensor, "patches", [])),
        )
    return tensor.clone()


# ---------------------------------------------------------------------------
# 1. VirtualVRAMConfig
# ---------------------------------------------------------------------------


def _resolve_device_cap(
    cap_spec: Any,
    device: torch.device,
    idx: int,
) -> int | None:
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


@dataclass
class VirtualVRAMConfig:
    """Configuration for Tier 1 Virtual VRAM inter-GPU offload pooling."""

    compute_device: torch.device
    pool_devices: list[torch.device]
    reserve_bytes: int = DEFAULT_RESERVE_BYTES
    primary_headroom_bytes: int = 0
    p2p_only: bool = False
    max_vram_per_gpu_bytes: Any = None
    cpu_offload_mode: str = "auto"

    def __post_init__(self) -> None:
        self.compute_device = _normalize_device(self.compute_device)
        if self.compute_device is None:
            raise ValueError("VirtualVRAMConfig.compute_device cannot be None")
        deduped: list[torch.device] = []
        seen: set[torch.device] = {self.compute_device}
        for dev in self.pool_devices or ():
            ndev = _normalize_device(dev)
            if ndev is None or ndev.type == "cpu" or ndev in seen:
                continue
            seen.add(ndev)
            deduped.append(ndev)
        self.pool_devices = deduped
        self.reserve_bytes = max(0, int(self.reserve_bytes))
        self.primary_headroom_bytes = max(0, int(self.primary_headroom_bytes))
        self.p2p_only = bool(self.p2p_only)
        self.cpu_offload_mode = str(self.cpu_offload_mode or "auto").strip().lower()


# ---------------------------------------------------------------------------
# 2. PeerOffloadPlan
# ---------------------------------------------------------------------------


@dataclass
class PeerOffloadPlan:
    """Placement plan produced by `InterGPUOffloadPlanner.build_plan`."""

    compute_device: torch.device
    pool_devices: list[torch.device]
    primary_budget_bytes: int
    block_device_map: dict[nn.Module, torch.device] = field(default_factory=dict)
    module_device_map: dict[str, torch.device] = field(default_factory=dict)
    overflow_blocks: list[nn.Module] = field(default_factory=list)
    device_bytes: dict[torch.device, int] = field(default_factory=dict)
    ring_slot_bytes: int = 0
    cpu_spill_modules: set[str] = field(default_factory=set, repr=False)
    _module_obj_device_map: dict[int, torch.device] = field(default_factory=dict, repr=False)
    _block_peer_leaves: dict[int, list[nn.Module]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.compute_device = _normalize_device(self.compute_device)
        self.pool_devices = [
            _normalize_device(d) for d in self.pool_devices if _normalize_device(d) is not None
        ]
        # Normalize block_device_map & module_device_map values if strings were passed.
        for blk, dev in list(self.block_device_map.items()):
            ndev = _normalize_device(dev)
            if ndev is not None:
                self.block_device_map[blk] = ndev
        for name, dev in list(self.module_device_map.items()):
            ndev = _normalize_device(dev)
            if ndev is not None:
                self.module_device_map[name] = ndev
        norm_bytes: dict[torch.device, int] = {}
        for dev, val in self.device_bytes.items():
            ndev = _normalize_device(dev)
            if ndev is not None:
                norm_bytes[ndev] = norm_bytes.get(ndev, 0) + int(val)
        self.device_bytes = norm_bytes

    def active_devices(
        self,
        live_loaded_by_device: dict[torch.device, int] | None = None,
    ) -> list[torch.device]:
        """Return `[compute_device]` plus peer GPUs with live (> 0) or planned (> 0) residency."""
        devices: list[torch.device] = [self.compute_device]
        seen: set[torch.device] = {self.compute_device}

        if live_loaded_by_device is not None:
            live_map: dict[torch.device, int] = {}
            for k, v in live_loaded_by_device.items():
                dk = _normalize_device(k)
                if dk is not None:
                    live_map[dk] = int(v or 0)
            candidates = list(self.pool_devices) + [d for d in live_map if d not in seen]
            for dev in candidates:
                if dev is None or dev.type == "cpu" or dev in seen:
                    continue
                if live_map.get(dev, 0) > 0:
                    seen.add(dev)
                    devices.append(dev)
            return devices

        candidates = list(self.pool_devices) + [d for d in self.device_bytes if d not in seen]
        for dev in candidates:
            if dev is None or dev.type == "cpu" or dev in seen:
                continue
            if self.device_bytes.get(dev, 0) > 0:
                seen.add(dev)
                devices.append(dev)
        return devices

    def peer_device_for(
        self,
        module_name: str,
        module: nn.Module | None = None,
    ) -> torch.device | None:
        """Return non-CPU peer GPU device if *module_name*/*module* is parked on a peer, else None."""
        dev = self.module_device_map.get(module_name)
        if dev is None and module is not None:
            dev = self._module_obj_device_map.get(id(module))
        if dev is None or dev.type == "cpu" or dev == self.compute_device:
            return None
        return dev

    def is_cpu_spill(self, module_name: str) -> bool:
        """Return True if *module_name* exceeded all GPU budgets and spills to CPU."""
        if module_name in self.cpu_spill_modules:
            return True
        dev = self.module_device_map.get(module_name)
        return dev is not None and dev.type == "cpu"


# ---------------------------------------------------------------------------
# 3. InterGPUOffloadPlanner
# ---------------------------------------------------------------------------


class InterGPUOffloadPlanner:
    """Execution-ordered block discovery and proportional inter-GPU offload planner."""

    @staticmethod
    def _extract_module_sequence(obj: Any) -> list[nn.Module]:
        if obj is None:
            return []
        if isinstance(obj, (nn.ModuleList, nn.Sequential, list, tuple)):
            return [m for m in obj if isinstance(m, nn.Module)]
        return []

    @classmethod
    def _extract_blocks_from_container(cls, container: nn.Module) -> list[nn.Module]:
        # 1. Dual + single stream DiTs (Flux / Chroma / SD3)
        double_blocks = cls._extract_module_sequence(getattr(container, "double_blocks", None))
        single_blocks = cls._extract_module_sequence(getattr(container, "single_blocks", None))
        if double_blocks or single_blocks:
            return double_blocks + single_blocks

        joint_blocks = cls._extract_module_sequence(getattr(container, "joint_blocks", None))
        if joint_blocks:
            return joint_blocks + single_blocks

        # 2. UNetModel / SDXL: input_blocks + [middle_block] + output_blocks
        input_blocks = cls._extract_module_sequence(getattr(container, "input_blocks", None))
        output_blocks = cls._extract_module_sequence(getattr(container, "output_blocks", None))
        if input_blocks or output_blocks:
            middle = getattr(container, "middle_block", None)
            mid_list = [middle] if isinstance(middle, nn.Module) else []
            return input_blocks + mid_list + output_blocks

        # 3. Standard DiT / Transformer / Text Encoder block stacks
        for attr in ("transformer_blocks", "blocks", "layers", "h", "layer", "block"):
            seq = cls._extract_module_sequence(getattr(container, attr, None))
            if seq:
                return seq

        return []

    @classmethod
    def discover_ordered_blocks(cls, model: nn.Module) -> list[nn.Module]:
        """Extract execution-ordered blocks from *model* deterministically."""
        if model is None:
            return []

        # Priority 1: explicit get_dynamic_vram__units() on model or diffusion_model
        for target in (model, getattr(model, "diffusion_model", None)):
            if target is None:
                continue
            get_units = getattr(target, "get_dynamic_vram__units", None)
            if callable(get_units):
                try:
                    raw_units = get_units()
                except Exception:
                    raw_units = None
                if raw_units is not None:
                    flattened: list[nn.Module] = []
                    seen_ids: set[int] = set()
                    groups = (
                        (raw_units[0], raw_units[1])
                        if isinstance(raw_units, tuple) and len(raw_units) == 2
                        and isinstance(raw_units[0], (list, tuple))
                        and isinstance(raw_units[1], (list, tuple))
                        else (raw_units,)
                    )
                    for group in groups:
                        if not isinstance(group, (list, tuple)):
                            group = (group,)
                        for unit in group:
                            for m in _iter_block_roots(unit):
                                mid = id(m)
                                if mid not in seen_ids:
                                    seen_ids.add(mid)
                                    flattened.append(m)
                    if flattened:
                        return flattened

        # Priority 2: deterministic attribute walk across diffusion & text-encoder containers
        root = getattr(model, "diffusion_model", None)
        if not isinstance(root, nn.Module):
            root = model

        containers: list[nn.Module] = []
        visited_containers: set[int] = set()

        def _enqueue(obj: Any) -> None:
            if isinstance(obj, nn.Module) and id(obj) not in visited_containers:
                visited_containers.add(id(obj))
                containers.append(obj)

        _enqueue(root)
        if model is not root:
            _enqueue(model)
        # Common text-encoder / wrapper sub-containers
        queue_idx = 0
        while queue_idx < len(containers):
            cur = containers[queue_idx]
            queue_idx += 1
            blocks = cls._extract_blocks_from_container(cur)
            if blocks:
                deduped: list[nn.Module] = []
                seen_ids = set()
                for b in blocks:
                    bid = id(b)
                    if bid not in seen_ids:
                        seen_ids.add(bid)
                        deduped.append(b)
                return deduped
            for sub_attr in ("model", "transformer", "text_model", "encoder", "decoder", "cond_stage_model"):
                _enqueue(getattr(cur, sub_attr, None))

        # Fallback: direct nn.Sequential / nn.ModuleList root
        if isinstance(root, (nn.Sequential, nn.ModuleList)):
            return [m for m in root if isinstance(m, nn.Module)]

        return []

    @classmethod
    def _collect_block_leaves(
        cls,
        model: nn.Module,
        blocks: list[nn.Module],
    ) -> tuple[list[list[tuple[str, nn.Module, int, int]]], int]:
        """Collect offloadable leaves per block and total bytes of pinned/non-block weights."""
        if not hasattr(model, "named_modules"):
            dm = getattr(model, "diffusion_model", None)
            if isinstance(dm, nn.Module):
                name_by_id = {id(m): (f"diffusion_model.{n}" if n else "diffusion_model") for n, m in dm.named_modules()}
                walk_root = dm
            else:
                return ([[] for _ in blocks], 0)
        else:
            name_by_id = {id(m): n for n, m in model.named_modules()}
            walk_root = model
        block_leaves: list[list[tuple[str, nn.Module, int, int]]] = []
        offloadable_module_ids: set[int] = set()

        for block in blocks:
            leaves: list[tuple[str, nn.Module, int, int]] = []
            for m in block.modules():
                mid = id(m)
                if mid in offloadable_module_ids:
                    continue
                # Skip container modules that only wrap child parameters unless they own weight/bias directly.
                direct_params = dict(m.named_parameters(recurse=False))
                has_direct_wb = ("weight" in direct_params) or ("bias" in direct_params)
                if not has_direct_wb:
                    w, b = _module_weight_bias_tensors(m)
                    if w is None and b is None:
                        continue
                    # Ignore wrapper modules whose weight/bias attribute is aliased from a child.
                    if any(
                        m is not sub and (getattr(sub, "weight", None) is w or (b is not None and getattr(sub, "bias", None) is b))
                        for sub in m.children()
                    ):
                        continue
                m_name = name_by_id.get(mid, "")
                if _is_pinned_primary_module(m_name, m):
                    continue
                wb_bytes = _module_weight_bias_bytes(m)
                if wb_bytes <= 0:
                    continue
                aligned_bytes = _module_aligned_bytes(m)
                offloadable_module_ids.add(mid)
                leaves.append((m_name, m, wb_bytes, aligned_bytes))
            block_leaves.append(leaves)

        # Compute bytes of all weights/buffers that stay pinned on compute_device.
        pinned_bytes = 0
        seen_param_ids: set[int] = set()
        for _m_name, m in walk_root.named_modules():
            mid = id(m)
            for p_name, param in m.named_parameters(recurse=False):
                if param is None or id(param) in seen_param_ids:
                    continue
                seen_param_ids.add(id(param))
                if mid in offloadable_module_ids and p_name in ("weight", "bias"):
                    continue
                pinned_bytes += _tensor_nbytes(param)
            for _b_name, buf in m.named_buffers(recurse=False):
                if buf is None or id(buf) in seen_param_ids:
                    continue
                seen_param_ids.add(id(buf))
                pinned_bytes += _tensor_nbytes(buf)

        return block_leaves, pinned_bytes

    @classmethod
    def build_plan(
        cls,
        patcher: Any,
        config: VirtualVRAMConfig,
        *,
        free_memory_fn: Callable[[torch.device], int] | None = None,
        can_p2p_fn: Callable[[torch.device, torch.device], bool] | None = None,
        extra_primary_reserved_bytes: int = 0,
        max_vram_per_gpu_bytes: Any = None,
        cpu_offload_mode: str | None = None,
    ) -> PeerOffloadPlan:
        """Build an execution-ordered, P2P-tiered, proportional `PeerOffloadPlan`."""
        model = getattr(patcher, "model", patcher)
        compute_device = config.compute_device
        pool_devices = list(config.pool_devices)
        extra_reserved = max(0, int(extra_primary_reserved_bytes))
        eff_caps = max_vram_per_gpu_bytes if max_vram_per_gpu_bytes is not None else config.max_vram_per_gpu_bytes
        eff_offload = str(cpu_offload_mode if cpu_offload_mode is not None else config.cpu_offload_mode or "auto").strip().lower()

        p2p_fn = can_p2p_fn if can_p2p_fn is not None else _default_can_p2p
        gfm = comfy.model_management.get_free_memory
        is_real_gfm = (
            getattr(gfm, "__module__", None) == "comfy.model_management"
            and getattr(gfm, "__name__", None) == "get_free_memory"
        )
        cuda_ready = bool(torch.cuda.is_initialized() and torch.cuda.is_available())

        def _query_free(dev: torch.device) -> tuple[int, bool]:
            if free_memory_fn is not None:
                return max(0, int(free_memory_fn(dev))), True
            if not is_real_gfm:
                try:
                    return max(0, int(gfm(dev))), True
                except Exception:
                    return 0, False
            if dev.type == "cuda" and not cuda_ready:
                return 0, False
            try:
                return max(0, int(gfm(dev))), True
            except Exception:
                return 0, False

        free_primary, primary_free_known = _query_free(compute_device)
        if free_memory_fn is None:
            cap_raw = os.environ.get("REFORGE_VRAM_POOL_PRIMARY_CAP_MB", "").strip()
            if cap_raw:
                try:
                    cap_mb = float(cap_raw)
                    if cap_mb > 0:
                        cap_env_b = int(cap_mb * 1024 * 1024)
                        free_primary = min(free_primary, cap_env_b) if primary_free_known else cap_env_b
                        primary_free_known = True
                except ValueError:
                    pass
        primary_cap = _resolve_device_cap(eff_caps, compute_device, 0)

        # Writable models always stay on primary VBAR (never offloaded to peer GPUs).
        if model is None or getattr(model, "comfy_writable", False):
            total = _tensor_nbytes(model) if isinstance(model, torch.Tensor) else 0
            if primary_free_known:
                budget = max(0, free_primary - config.primary_headroom_bytes - extra_reserved - config.reserve_bytes)
                if primary_cap is not None:
                    budget = min(budget, primary_cap)
            elif primary_cap is not None:
                budget = max(0, primary_cap)
            else:
                budget = 0
            return PeerOffloadPlan(
                compute_device=compute_device,
                pool_devices=pool_devices,
                primary_budget_bytes=budget,
                device_bytes={compute_device: total},
                ring_slot_bytes=0,
            )

        blocks = cls.discover_ordered_blocks(model)
        block_leaves, pinned_bytes = cls._collect_block_leaves(model, blocks)

        block_weight_bytes = [sum(entry[2] for entry in leaves) for leaves in block_leaves]
        block_aligned_bytes = [sum(entry[3] for entry in leaves) for leaves in block_leaves]
        total_block_bytes = sum(block_weight_bytes)
        total_model_bytes = pinned_bytes + total_block_bytes

        max_block_aligned = max(block_aligned_bytes, default=0)
        if primary_free_known:
            no_ring_primary_budget = max(
                0,
                free_primary - config.primary_headroom_bytes - extra_reserved - config.reserve_bytes,
            )
            if primary_cap is not None:
                no_ring_primary_budget = min(no_ring_primary_budget, primary_cap)
        elif primary_cap is not None:
            no_ring_primary_budget = max(0, primary_cap)
        else:
            no_ring_primary_budget = 0

        # If the entire model already fits comfortably on compute_device without offloading,
        # skip creating a ring buffer or moving any blocks.
        if not blocks or (total_model_bytes <= no_ring_primary_budget and eff_offload != "force_hybrid"):
            return PeerOffloadPlan(
                compute_device=compute_device,
                pool_devices=pool_devices,
                primary_budget_bytes=no_ring_primary_budget,
                block_device_map={},
                module_device_map={},
                overflow_blocks=[],
                device_bytes={compute_device: total_model_bytes},
                ring_slot_bytes=0,
            )

        # Reserve 2-slot ping-pong ring + headroom + extra + reserve on compute_device.
        ring_slot_bytes = max_block_aligned
        if primary_free_known:
            primary_budget = max(
                0,
                free_primary
                - 2 * ring_slot_bytes
                - config.primary_headroom_bytes
                - extra_reserved
                - config.reserve_bytes,
            )
            if primary_cap is not None:
                primary_budget = min(primary_budget, primary_cap)
        elif primary_cap is not None:
            primary_budget = max(0, primary_cap)
        else:
            primary_budget = 0

        # 1. Fill compute_device with contiguous prefix blocks 0..M-1 (zero transfer cost).
        primary_used = pinned_bytes
        prefix_end = 0
        while prefix_end < len(blocks):
            b_sz = block_weight_bytes[prefix_end]
            if b_sz == 0:
                prefix_end += 1
                continue
            if primary_used + b_sz <= primary_budget:
                primary_used += b_sz
                prefix_end += 1
            else:
                break

        # 2. Rank peer pool devices into Tier P0 (P2P enabled) before Tier P1 (non-P2P/host-staged).
        peer_cap_by_dev: dict[torch.device, int | None] = {
            dev: _resolve_device_cap(eff_caps, dev, pos)
            for pos, dev in enumerate(pool_devices, start=1)
        }
        tier_p0: list[torch.device] = []
        tier_p1: list[torch.device] = []
        for dev in pool_devices:
            if p2p_fn(compute_device, dev):
                tier_p0.append(dev)
            elif not config.p2p_only:
                tier_p1.append(dev)

        tiers = [t for t in (tier_p0, tier_p1) if t]

        free_by_peer: dict[torch.device, int] = {}
        for tier in tiers:
            for dev in tier:
                raw_peer_free, peer_known = _query_free(dev)
                peer_cap = peer_cap_by_dev.get(dev)
                if peer_known:
                    usable_peer = max(0, raw_peer_free - config.reserve_bytes)
                    if peer_cap is not None:
                        usable_peer = min(usable_peer, peer_cap)
                elif peer_cap is not None:
                    usable_peer = max(0, peer_cap)
                else:
                    usable_peer = 0
                free_by_peer[dev] = usable_peer

        block_device_map: dict[nn.Module, torch.device] = {}
        module_device_map: dict[str, torch.device] = {}
        module_obj_device_map: dict[int, torch.device] = {}
        block_peer_leaves: dict[int, list[nn.Module]] = {}
        overflow_blocks: list[nn.Module] = []
        cpu_spill_modules: set[str] = set()
        device_bytes: dict[torch.device, int] = {compute_device: primary_used}

        cursor = prefix_end

        # 3. Within each tier, distribute overflow blocks proportionally to usable free VRAM B_k
        #    rounded strictly to whole-block boundaries.
        for tier in tiers:
            if cursor >= len(blocks):
                break
            usable_tier = [(dev, free_by_peer[dev]) for dev in tier if free_by_peer[dev] > 0]
            if not usable_tier:
                continue

            for idx, (dev, cap) in enumerate(usable_tier):
                if cursor >= len(blocks):
                    break
                rem_overflow = sum(block_weight_bytes[cursor:])
                if rem_overflow <= 0:
                    break
                rem_cap_sum = sum(c for _, c in usable_tier[idx:])
                later_cap_sum = rem_cap_sum - cap

                if idx == len(usable_tier) - 1:
                    target_k = float(cap)
                else:
                    min_needed = max(0, rem_overflow - later_cap_sum)
                    prop_target = rem_overflow * (cap / rem_cap_sum) if rem_cap_sum > 0 else 0.0
                    target_k = float(min(cap, max(min_needed, prop_target)))

                dev_used = 0
                while cursor < len(blocks):
                    b_sz = block_weight_bytes[cursor]
                    if b_sz == 0:
                        cursor += 1
                        continue
                    if dev_used + b_sz > cap:
                        break
                    if idx < len(usable_tier) - 1 and dev_used + b_sz > target_k:
                        # Round to nearest whole-block boundary without exceeding cap.
                        overshoot = (dev_used + b_sz) - target_k
                        undershoot = target_k - dev_used
                        if overshoot >= undershoot:
                            break

                    blk = blocks[cursor]
                    leaves = block_leaves[cursor]
                    block_device_map[blk] = dev
                    overflow_blocks.append(blk)
                    leaf_mods: list[nn.Module] = []
                    for m_name, m_obj, _m_bytes, _m_aligned in leaves:
                        if m_name:
                            module_device_map[m_name] = dev
                        module_obj_device_map[id(m_obj)] = dev
                        leaf_mods.append(m_obj)
                    block_peer_leaves[id(blk)] = leaf_mods
                    dev_used += b_sz
                    cursor += 1

                if dev_used > 0:
                    device_bytes[dev] = device_bytes.get(dev, 0) + dev_used

        # 4. Spill any blocks P..N-1 exceeding sum(B_0..B_K) to CPU.
        cpu_dev = torch.device("cpu")
        cpu_spill_bytes = 0
        while cursor < len(blocks):
            b_sz = block_weight_bytes[cursor]
            if b_sz > 0:
                blk = blocks[cursor]
                block_device_map[blk] = cpu_dev
                for m_name, _m_obj, _m_bytes, _m_aligned in block_leaves[cursor]:
                    if m_name:
                        cpu_spill_modules.add(m_name)
                cpu_spill_bytes += b_sz
            cursor += 1

        if cpu_spill_bytes > 0:
            device_bytes[cpu_dev] = cpu_spill_bytes

        # If no blocks were placed on any peer GPU (all overflow spilled to CPU), no ring is needed.
        effective_ring_slot_bytes = ring_slot_bytes if overflow_blocks else 0

        return PeerOffloadPlan(
            compute_device=compute_device,
            pool_devices=pool_devices,
            primary_budget_bytes=primary_budget,
            block_device_map=block_device_map,
            module_device_map=module_device_map,
            overflow_blocks=overflow_blocks,
            device_bytes=device_bytes,
            ring_slot_bytes=effective_ring_slot_bytes,
            cpu_spill_modules=cpu_spill_modules,
            _module_obj_device_map=module_obj_device_map,
            _block_peer_leaves=block_peer_leaves,
        )


# ---------------------------------------------------------------------------
# 4. PeerPrefetchRing
# ---------------------------------------------------------------------------


class PeerPrefetchRing:
    """2-slot ping-pong `uint8` ring buffer on `compute_device` for peer-offloaded blocks."""

    def __init__(
        self,
        plan: PeerOffloadPlan,
        compute_device: torch.device | None = None,
        *,
        slot_bytes: int | None = None,
    ) -> None:
        _ensure_tier1_hooks()
        self.plan = plan
        self.compute_device = _normalize_device(compute_device) if compute_device is not None else plan.compute_device
        self.slot_bytes = int(slot_bytes) if slot_bytes is not None else int(plan.ring_slot_bytes)

        self.slots: list[torch.Tensor] = []
        self.copy_streams: list[Any] = [None, None]
        self.ready_events: list[Any] = [None, None]
        self.done_events: list[Any] = [None, None]
        self._slot_done_recorded: list[bool] = [False, False]

        self._peer_block_ids: set[int] = {id(b) for b in plan.overflow_blocks}
        self._plan_peer_module_ids: set[int] = set(plan._module_obj_device_map.keys())

        # Maps (block_key, slot_idx) -> (fingerprint, list[(leaf, w_dst_raw, w_bound, b_dst_raw, b_bound, w_is_ggml, b_is_ggml)])
        self._slot_views: dict[tuple[Any, int], tuple[tuple[Any, ...], list[tuple[Any, ...]]]] = {}
        self._inflight: dict[Any, int] = {}
        self._slot_owner: list[Any] = [None, None]
        self._next_slot: int = 0
        self._active_leaves: dict[Any, list[nn.Module]] = {}
        self._active_depth: dict[Any, int] = {}

        with _ACTIVE_RINGS_LOCK:
            _ACTIVE_RINGS.add(self)

    @property
    def allocated(self) -> bool:
        return len(self.slots) == 2

    def _collect_peer_leaves(self, block: Any) -> list[nn.Module]:
        leaves: list[nn.Module] = []
        seen: set[int] = set()
        for root in _iter_block_roots(block):
            planned = self.plan._block_peer_leaves.get(id(root))
            if planned:
                for m in planned:
                    mid = id(m)
                    if mid in seen:
                        continue
                    w, b = _module_weight_bias_tensors(m)
                    if w is None and b is None:
                        continue
                    seen.add(mid)
                    leaves.append(m)
                continue
            root_leaves: list[nn.Module] = []
            for m in root.modules():
                mid = id(m)
                if mid in seen:
                    continue
                if getattr(m, "_peer_source_device", None) is not None or mid in self._plan_peer_module_ids:
                    w, b = _module_weight_bias_tensors(m)
                    if w is None and b is None:
                        continue
                    root_leaves.append(m)
            if not root_leaves and id(root) in self._peer_block_ids:
                # Fallback for manually constructed PeerOffloadPlan in tests without _block_peer_leaves.
                for m in root.modules():
                    mid = id(m)
                    if mid in seen:
                        continue
                    if isinstance(m, _NORM_TYPES) or isinstance(m, _EMBED_TYPES) or isinstance(m, comfy.ops.WritableWeight):
                        continue
                    direct_params = dict(m.named_parameters(recurse=False))
                    if "weight" not in direct_params and "bias" not in direct_params:
                        w, b = _module_weight_bias_tensors(m)
                        if w is None and b is None:
                            continue
                        if any(
                            m is not sub and (getattr(sub, "weight", None) is w or (b is not None and getattr(sub, "bias", None) is b))
                            for sub in m.children()
                        ):
                            continue
                    w, b = _module_weight_bias_tensors(m)
                    if w is None and b is None:
                        continue
                    root_leaves.append(m)
            for m in root_leaves:
                seen.add(id(m))
                leaves.append(m)
        return leaves

    def is_peer_block(self, block: Any) -> bool:
        if block is None:
            return False
        for root in _iter_block_roots(block):
            if id(root) in self._peer_block_ids:
                return True
            if root in self.plan.block_device_map:
                dev = self.plan.block_device_map[root]
                if dev is not None and dev.type != "cpu" and dev != self.compute_device:
                    return True
            for m in root.modules():
                if getattr(m, "_peer_source_device", None) is not None:
                    return True
        return False

    def _compute_required_slot_bytes(self) -> int:
        max_bytes = max(0, int(self.slot_bytes))
        for blk in self.plan.overflow_blocks:
            leaves = self._collect_peer_leaves(blk)
            tensors: list[Any] = []
            for m in leaves:
                w, b = _module_weight_bias_tensors(m)
                tensors.append(w)
                tensors.append(b)
            if tensors:
                needed = _aligned_size_for_tensors(tensors)
                if needed > max_bytes:
                    max_bytes = needed
        return max_bytes

    def allocate(self) -> None:
        """Allocate the 2 ping-pong `uint8` ring slots (and CUDA streams/events on CUDA)."""
        needed = self._compute_required_slot_bytes()
        if len(self.slots) == 2 and self.slots[0].numel() >= needed and self.slots[0].device == self.compute_device:
            return
        if needed <= 0:
            return

        self.slot_bytes = needed
        self.slots = [
            torch.empty((needed,), dtype=torch.uint8, device=self.compute_device)
            for _ in range(2)
        ]

        if self.compute_device.type == "cuda":
            self.copy_streams = [torch.cuda.Stream(device=self.compute_device) for _ in range(2)]
            self.ready_events = [torch.cuda.Event() for _ in range(2)]
            self.done_events = [torch.cuda.Event() for _ in range(2)]
        else:
            self.copy_streams = [None, None]
            self.ready_events = [None, None]
            self.done_events = [None, None]

        self._slot_done_recorded = [False, False]
        self._slot_views.clear()
        self._inflight.clear()
        self._slot_owner = [None, None]
        self._next_slot = 0

        with _ACTIVE_RINGS_LOCK:
            _ACTIVE_RINGS.add(self)

    def _ensure_slot_capacity(self, needed: int) -> None:
        if len(self.slots) != 2:
            self.slot_bytes = max(self.slot_bytes, needed)
            self.allocate()
            return
        if needed <= self.slots[0].numel():
            return
        if self.compute_device.type == "cuda":
            for s in self.copy_streams:
                if s is not None:
                    s.synchronize()
            torch.cuda.synchronize(self.compute_device)
        self.slot_bytes = needed
        self.slots = [
            torch.empty((needed,), dtype=torch.uint8, device=self.compute_device)
            for _ in range(2)
        ]
        self._slot_views.clear()
        self._inflight.clear()
        self._slot_owner = [None, None]
        self._slot_done_recorded = [False, False]

    def _carve_views(self, block: Any, bkey: Any, slot_idx: int) -> list[tuple[Any, ...]]:
        leaves = self._collect_peer_leaves(block)
        if not leaves:
            return []

        fingerprint_parts: list[Any] = []
        templates: list[Any] = []
        meta: list[tuple[bool, Any]] = []  # (is_ggml, ggml_meta_tuple_or_None)

        for m in leaves:
            w, b = _module_weight_bias_tensors(m)
            for t in (w, b):
                if t is None:
                    fingerprint_parts.append(None)
                    templates.append(None)
                    meta.append((False, None))
                elif _is_ggml_tensor(t):
                    raw = _unwrap_ggml_raw(t)
                    patches = getattr(t, "patches", [])
                    fingerprint_parts.append(("ggml", id(t), raw.shape, raw.dtype, t.tensor_type, t.tensor_shape, len(patches)))
                    templates.append(raw)
                    meta.append((True, (t.tensor_type, t.tensor_shape, patches)))
                elif isinstance(t, QuantizedTensor):
                    fingerprint_parts.append(("qt", id(t), t._layout_cls, t._qdata.shape, t._qdata.dtype, t._params.orig_dtype))
                    templates.append(t)
                    meta.append((False, None))
                else:
                    fingerprint_parts.append(("plain", id(t), t.shape, t.dtype))
                    templates.append(t)
                    meta.append((False, None))

        fingerprint = tuple(fingerprint_parts)
        cache_key = (bkey, slot_idx)
        cached = self._slot_views.get(cache_key)
        if cached is not None and cached[0] == fingerprint:
            return cached[1]

        needed = int(comfy.memory_management.vram_aligned_size(templates))
        self._ensure_slot_capacity(needed)
        slot_buf = self.slots[slot_idx]
        views = comfy.memory_management.interpret_gathered_like(templates, slot_buf)

        ggml_cls = None
        carved: list[tuple[Any, ...]] = []
        for idx, m in enumerate(leaves):
            w_idx = 2 * idx
            b_idx = 2 * idx + 1
            w_view_raw = views[w_idx]
            b_view_raw = views[b_idx]
            w_is_ggml, w_gmeta = meta[w_idx]
            b_is_ggml, b_gmeta = meta[b_idx]

            if w_is_ggml and w_view_raw is not None:
                if ggml_cls is None:
                    ggml_cls = _get_ggml_tensor_cls()
                w_bound = ggml_cls(
                    w_view_raw,
                    tensor_type=w_gmeta[0],
                    tensor_shape=w_gmeta[1],
                    patches=w_gmeta[2],
                )
            else:
                w_bound = w_view_raw

            if b_is_ggml and b_view_raw is not None:
                if ggml_cls is None:
                    ggml_cls = _get_ggml_tensor_cls()
                b_bound = ggml_cls(
                    b_view_raw,
                    tensor_type=b_gmeta[0],
                    tensor_shape=b_gmeta[1],
                    patches=b_gmeta[2],
                )
            else:
                b_bound = b_view_raw

            carved.append((m, w_view_raw, w_bound, b_view_raw, b_bound, w_is_ggml, b_is_ggml))

        self._slot_views[cache_key] = (fingerprint, carved)
        return carved

    def _enqueue_copy(self, block: Any, bkey: Any, slot_idx: int) -> None:
        if len(self.slots) != 2:
            self.allocate()
        if len(self.slots) != 2:
            return

        carved = self._carve_views(block, bkey, slot_idx)
        prev_owner = self._slot_owner[slot_idx]
        if prev_owner is not None and prev_owner != bkey:
            self._inflight.pop(prev_owner, None)

        is_cuda = self.compute_device.type == "cuda"
        non_blocking = is_cuda
        copy_stream = self.copy_streams[slot_idx]
        ready_event = self.ready_events[slot_idx]
        done_event = self.done_events[slot_idx]

        def _do_copies() -> None:
            for m, w_dst_raw, _w_bound, b_dst_raw, _b_bound, w_is_ggml, b_is_ggml in carved:
                w_src, b_src = _module_weight_bias_tensors(m)
                if w_dst_raw is not None and w_src is not None:
                    src = _unwrap_ggml_raw(w_src) if w_is_ggml else w_src
                    w_dst_raw.copy_(src, non_blocking=non_blocking)
                if b_dst_raw is not None and b_src is not None:
                    src = _unwrap_ggml_raw(b_src) if b_is_ggml else b_src
                    b_dst_raw.copy_(src, non_blocking=non_blocking)

        if is_cuda and copy_stream is not None:
            if done_event is not None and self._slot_done_recorded[slot_idx]:
                copy_stream.wait_event(done_event)
            with torch.cuda.stream(copy_stream):
                _do_copies()
            if ready_event is not None:
                ready_event.record(copy_stream)
        else:
            _do_copies()

        self._inflight[bkey] = slot_idx
        self._slot_owner[slot_idx] = bkey

    def prefetch_block(self, block: Any) -> None:
        """Enqueue *block* into the next available ring slot."""
        if not self.is_peer_block(block):
            return
        if len(self.slots) != 2:
            self.allocate()
        bkey = _block_key(block)
        if bkey in self._inflight:
            return
        slot_idx = self._next_slot
        if self._slot_owner[slot_idx] is not None and self._slot_owner[1 - slot_idx] is None:
            slot_idx = 1 - slot_idx
        self._enqueue_copy(block, bkey, slot_idx)
        self._next_slot = 1 - slot_idx

    def enter_block(self, block: Any, next_block: Any | None = None) -> None:
        """Await *block*'s ring slot, bind `_peer_prefetched`, and launch `N+1` lookahead."""
        if not self.is_peer_block(block):
            if next_block is not None and self.is_peer_block(next_block):
                self.prefetch_block(next_block)
            return

        if len(self.slots) != 2:
            self.allocate()
        if len(self.slots) != 2:
            return

        bkey = _block_key(block)
        if bkey in self._active_depth:
            self._active_depth[bkey] += 1
            return

        if bkey not in self._inflight:
            self.prefetch_block(block)

        slot_idx = self._inflight.get(bkey)
        if slot_idx is None:
            return

        if self.compute_device.type == "cuda":
            compute_stream = comfy.model_management.current_stream(self.compute_device)
            ready_event = self.ready_events[slot_idx]
            if compute_stream is not None and ready_event is not None:
                compute_stream.wait_event(ready_event)

        carved = self._carve_views(block, bkey, slot_idx)
        bound_leaves: list[nn.Module] = []
        for m, _w_dst_raw, w_bound, _b_dst_raw, b_bound, _w_is_ggml, _b_is_ggml in carved:
            m._peer_prefetched = (w_bound, b_bound)
            bound_leaves.append(m)

        self._active_leaves[bkey] = bound_leaves
        self._active_depth[bkey] = 1

        # Immediately launch async N+1 lookahead onto the opposite slot.
        if next_block is not None and self.is_peer_block(next_block):
            next_key = _block_key(next_block)
            if next_key != bkey and next_key not in self._inflight:
                other_slot = 1 - slot_idx
                self._enqueue_copy(next_block, next_key, other_slot)
                self._next_slot = slot_idx

    def exit_block(self, block: Any) -> None:
        """Record slot completion on compute stream and clear `_peer_prefetched`."""
        if block is None:
            return
        bkey = _block_key(block)
        depth = self._active_depth.get(bkey, 0)
        if depth > 1:
            self._active_depth[bkey] = depth - 1
            return
        self._active_depth.pop(bkey, None)

        leaves = self._active_leaves.pop(bkey, ())
        for m in leaves:
            m.__dict__.pop("_peer_prefetched", None)

        slot_idx = self._inflight.pop(bkey, None)
        if slot_idx is not None:
            if self.compute_device.type == "cuda":
                compute_stream = comfy.model_management.current_stream(self.compute_device)
                done_event = self.done_events[slot_idx]
                if compute_stream is not None and done_event is not None:
                    done_event.record(compute_stream)
                    self._slot_done_recorded[slot_idx] = True
            if self._slot_owner[slot_idx] == bkey:
                self._slot_owner[slot_idx] = None

    def release(self) -> None:
        """Clear any active `_peer_prefetched` markers and free ring buffers/streams/events."""
        for leaves in list(self._active_leaves.values()):
            for m in leaves:
                m.__dict__.pop("_peer_prefetched", None)
        self._active_leaves.clear()
        self._active_depth.clear()

        # Defensive sweep over all planned overflow blocks for any leftover markers.
        for blk in self.plan.overflow_blocks:
            for m in blk.modules():
                if "_peer_prefetched" in m.__dict__:
                    m.__dict__.pop("_peer_prefetched", None)

        if self.compute_device.type == "cuda":
            for s in self.copy_streams:
                if s is not None:
                    try:
                        s.synchronize()
                    except Exception:
                        pass

        self.slots.clear()
        self.copy_streams = [None, None]
        self.ready_events = [None, None]
        self.done_events = [None, None]
        self._slot_done_recorded = [False, False]
        self._slot_views.clear()
        self._inflight.clear()
        self._slot_owner = [None, None]
        self._next_slot = 0


# ---------------------------------------------------------------------------
# 5. PeerBlockPrefetchController
# ---------------------------------------------------------------------------


class PeerBlockPrefetchController:
    """Forward pre/post hook driver for models without `make_prefetch_queue`."""

    def __init__(
        self,
        ring: PeerPrefetchRing,
        blocks: list[nn.Module] | None = None,
    ) -> None:
        self.ring = ring
        self.blocks: list[nn.Module] = list(blocks) if blocks is not None else list(ring.plan.overflow_blocks)
        self._handles: list[Any] = []
        self._attached: bool = False

    @property
    def attached(self) -> bool:
        return self._attached

    def attach(self) -> "PeerBlockPrefetchController":
        if self._attached:
            return self
        total = len(self.blocks)
        for idx, block in enumerate(self.blocks):
            next_block = self.blocks[idx + 1] if idx + 1 < total else None

            def _pre_hook(_mod, _inp, _blk=block, _nxt=next_block):
                self.ring.enter_block(_blk, next_block=_nxt)

            def _post_hook(_mod, _inp, _out, _blk=block):
                self.ring.exit_block(_blk)

            self._handles.append(block.register_forward_pre_hook(_pre_hook))
            self._handles.append(block.register_forward_hook(_post_hook))
        self._attached = True
        return self

    def detach(self) -> None:
        for handle in self._handles:
            try:
                handle.remove()
            except Exception:
                pass
        self._handles.clear()
        self._attached = False


# ---------------------------------------------------------------------------
# 6. park_module_on_peer
# ---------------------------------------------------------------------------


def _clear_vbar_handles(module: nn.Module) -> None:
    if hasattr(module, "_v"):
        try:
            import comfy_aimdo.model_vbar

            if getattr(module, "_v_signature", None) is not None:
                comfy_aimdo.model_vbar.vbar_unpin(module._v)
        except Exception:
            pass
    for attr in ("_v", "_v_block", "_v_signature", "_v_weight", "_v_bias", "_v_relayout", "_prefetch"):
        module.__dict__.pop(attr, None)


def _strip_lowvram_patches(fns: list[Any] | None) -> list[Any]:
    if not fns:
        return []
    return [f for f in fns if not getattr(f, "is_lowvram_patch", False)]


def park_module_on_peer(
    patcher: Any,
    module_name: str,
    module: nn.Module,
    params: dict[str, Any],
    peer_device: torch.device,
    compute_device: torch.device,
) -> int:
    """Park *module*'s weight/bias on *peer_device*, baking static LoRAs once on *compute_device*.

    Keeps tiny/extra non-(weight, bias) parameters (e.g. `input_scale`, `pre_quant_scale`)
    on *compute_device*, clears VBAR handles and `AsymW4A8Int8Layout.decode_lut`, records
    originals in `patcher.peer_backup`, and updates `model_loaded_weight_memory_per_device`.
    """
    _ensure_tier1_hooks()
    model = patcher.model
    if getattr(model, "comfy_writable", False) or isinstance(module, comfy.ops.WritableWeight):
        return 0

    peer_dev = _normalize_device(peer_device)
    compute_dev = _normalize_device(compute_device)
    if peer_dev is None or compute_dev is None:
        return 0

    if not hasattr(patcher, "peer_backup") or patcher.peer_backup is None:
        patcher.peer_backup = {}
    per_dev = getattr(model, "model_loaded_weight_memory_per_device", None)
    if not isinstance(per_dev, dict):
        per_dev = {}
        model.model_loaded_weight_memory_per_device = per_dev

    _clear_vbar_handles(module)

    # 1. Keep tiny / extra non-(weight, bias) params (input_scale, pre_quant_scale, etc.) on compute_device.
    for param_name, param_val in (params or {}).items():
        if param_name in ("weight", "bias") or param_val is None:
            continue
        key = comfy.model_patcher.key_param_name_to_key(module_name, param_name)
        cur_val = getattr(module, param_name, param_val)
        if _is_meta_tensor(cur_val):
            mat = _materialize_file_slice_to_device(cur_val, compute_dev)
            if mat is None:
                comfy.ops.materialize_meta_param(module, [param_name])
                cur_val = getattr(module, param_name)
            else:
                cur_val = mat
        model_dtype = getattr(module, param_name + "_comfy_model_dtype", None)
        if isinstance(cur_val, torch.Tensor):
            if key not in patcher.backup and (cur_val.device != compute_dev or (model_dtype is not None and cur_val.dtype != model_dtype)):
                patcher.backup[key] = _DimensionBackup(cur_val, False)
            if cur_val.device != compute_dev or (model_dtype is not None and cur_val.dtype != model_dtype):
                moved = cur_val.to(device=compute_dev, dtype=model_dtype)
                comfy.utils.set_attr_param(model, key, moved)
                nbytes_extra = _tensor_nbytes(moved)
                model.model_loaded_weight_memory = getattr(model, "model_loaded_weight_memory", 0) + nbytes_extra
                per_dev[compute_dev] = per_dev.get(compute_dev, 0) + nbytes_extra

    # 2. Park "weight" and "bias" onto peer_device (with static LoRA baking once on compute_device).
    patches = getattr(patcher, "patches", {}) or {}
    weight_wrappers = getattr(patcher, "weight_wrapper_patches", {}) or {}
    total_parked_bytes = 0

    for param_key in ("weight", "bias"):
        cur_param = (params or {}).get(param_key, getattr(module, param_key, None))
        if cur_param is None or not isinstance(cur_param, torch.Tensor):
            continue

        key = comfy.model_patcher.key_param_name_to_key(module_name, param_key)

        # Idempotent backup handling: always preserve the pristine pre-park orig_weight.
        prev_backup = patcher.peer_backup.get(key)
        if prev_backup is not None:
            from modules_forge.comfy_multigpu_patcher import _unpack_peer_backup_entry

            orig_weight, old_dev, old_bytes = _unpack_peer_backup_entry(prev_backup)
            if old_dev is not None and old_bytes:
                per_dev[old_dev] = max(0, per_dev.get(old_dev, 0) - int(old_bytes))
        else:
            orig_weight = cur_param

        has_static_patch = key in patches and bool(patches[key])
        is_ggml = _is_ggml_tensor(orig_weight)
        parked_tensor: torch.Tensor

        if _is_meta_tensor(orig_weight):
            if has_static_patch and not is_ggml:
                # Materialize file-backed meta tensor directly onto compute_device, bake LoRA once, move to peer.
                mat = _materialize_file_slice_to_device(orig_weight, compute_dev)
                if mat is None:
                    comfy.utils.set_attr_param(model, key, orig_weight)
                    comfy.ops.materialize_meta_param(module, [param_key])
                    mat = getattr(module, param_key)
                else:
                    comfy.utils.set_attr_param(model, key, mat)
                try:
                    patched = _bake_static_patch_on_compute(patcher, key, mat, compute_dev)
                except BaseException:
                    comfy.utils.set_attr_param(model, key, orig_weight)
                    raise
                parked_tensor = patched
            else:
                # Materialize file-backed meta tensor directly onto peer_device (zero host RAM copy).
                mat = _materialize_file_slice_to_device(orig_weight, peer_dev)
                if mat is None:
                    comfy.utils.set_attr_param(model, key, orig_weight)
                    comfy.ops.materialize_meta_param(module, [param_key])
                    mat = getattr(module, param_key)
                parked_tensor = mat
        elif has_static_patch and not is_ggml:
            # Ensure module holds pristine orig_weight before patch_weight_to_device reads it.
            if getattr(module, param_key, None) is not orig_weight:
                comfy.utils.set_attr_param(model, key, orig_weight)
            parked_tensor = _bake_static_patch_on_compute(patcher, key, orig_weight, compute_dev)
        else:
            parked_tensor = orig_weight

        # Apply model dtype cast for plain tensors when requested and unpatched.
        if not isinstance(parked_tensor, QuantizedTensor) and not _is_ggml_tensor(parked_tensor):
            model_dtype = getattr(module, param_key + "_comfy_model_dtype", None)
            if model_dtype is not None and parked_tensor.dtype != model_dtype:
                parked_tensor = parked_tensor.to(dtype=model_dtype)

        # Clear AsymW4A8Int8Layout cached CUDA LUT before moving to peer device.
        parked_tensor = _strip_asym_decode_lut(parked_tensor)

        # Move/copy to peer_device (cloning if already on peer_dev and aliasing orig_weight).
        if parked_tensor.device != peer_dev:
            parked_tensor = parked_tensor.to(device=peer_dev)
        elif parked_tensor is orig_weight:
            parked_tensor = _clone_tensor_safe(parked_tensor)

        nbytes = _tensor_nbytes(parked_tensor)
        patcher.peer_backup[key] = (orig_weight, peer_dev, nbytes)
        comfy.utils.set_attr_param(model, key, parked_tensor)

        # Clear per-step LowVramPatch for statically baked weights (zero per-step LoRA overhead).
        if not is_ggml:
            setattr(module, param_key + "_lowvram_function", None)
            existing_fns = _strip_lowvram_patches(getattr(module, param_key + "_function", []))
            if key in weight_wrappers:
                for wf in weight_wrappers[key]:
                    if wf not in existing_fns:
                        existing_fns.append(wf)
            setattr(module, param_key + "_function", existing_fns)
        else:
            # For quantized GGML weights, keep patches attached on GGMLTensor for dequant-time apply.
            if has_static_patch:
                existing_ggml_patches = list(getattr(parked_tensor, "patches", []))
                existing_ggml_patches.append((patches[key], key))
                parked_tensor.patches = existing_ggml_patches

        total_parked_bytes += nbytes

    if total_parked_bytes > 0:
        module._peer_source_device = peer_dev
        module.comfy_cast_weights = True
        per_dev[peer_dev] = per_dev.get(peer_dev, 0) + total_parked_bytes

    return total_parked_bytes


def _bake_static_patch_on_compute(
    patcher: Any,
    key: str,
    base_weight: torch.Tensor,
    compute_device: torch.device,
) -> torch.Tensor:
    """Bake `patcher.patches[key]` once on *compute_device* without mutating backups."""
    if callable(getattr(patcher, "patch_weight_to_device", None)):
        return patcher.patch_weight_to_device(key, device_to=compute_device, return_weight=True)

    # Fallback for minimal mock patchers without patch_weight_to_device.
    temp_dtype = comfy.model_management.lora_compute_dtype(compute_device)
    temp_w = comfy.model_management.cast_to_device(base_weight, compute_device, temp_dtype, copy=True)
    if isinstance(temp_w, QuantizedTensor):
        temp_w = temp_w.dequantize()
    out_w = comfy.lora.calculate_weight(patcher.patches[key], temp_w, key)
    if isinstance(base_weight, QuantizedTensor):
        return base_weight.requantize_from_float(
            out_w,
            scale="recalculate",
            stochastic_rounding=comfy.utils.string_to_seed(key),
        )
    return comfy.float.stochastic_rounding(out_w, base_weight.dtype, seed=comfy.utils.string_to_seed(key))


# ---------------------------------------------------------------------------
# 7. prestage_sdnq_sidechannel
# ---------------------------------------------------------------------------


def _stage_sidechannel_entries(
    entries: list[tuple[Any, ...]],
    compute_device: torch.device,
) -> tuple[list[tuple[Any, ...]], int]:
    non_blocking = compute_device.type == "cuda"
    staged_entries: list[tuple[Any, ...]] = []
    staged_bytes = 0
    for entry in entries:
        if not isinstance(entry, tuple) or len(entry) < 2:
            staged_entries.append(entry)
            continue
        up, down = entry[0], entry[1]
        rest = entry[2:]
        if isinstance(up, torch.Tensor):
            if up.device != compute_device:
                up = up.to(device=compute_device, non_blocking=non_blocking)
            staged_bytes += _tensor_nbytes(up)
        if isinstance(down, torch.Tensor):
            if down.device != compute_device:
                down = down.to(device=compute_device, non_blocking=non_blocking)
            staged_bytes += _tensor_nbytes(down)
        staged_entries.append((up, down, *rest))
    return staged_entries, staged_bytes


def prestage_sdnq_sidechannel(
    model: nn.Module | Any,
    compute_device: torch.device,
) -> int:
    """Pre-stage SDNQ Tier 1 side-channel LoRA `(up, down)` tensors onto *compute_device*."""
    dev = _normalize_device(compute_device)
    if model is None or dev is None:
        return 0

    staged_bytes = 0
    visited_states: set[int] = set()

    # 1. Check ModelPatcher attachment (`sdnq_sidechannel_loras` -> `_SDNQSideChannelState.entries`).
    patcher = None
    if hasattr(model, "get_attachment"):
        patcher = model
        inner_model = getattr(model, "model", None)
    else:
        inner_model = model
        patcher = getattr(model, "current_patcher", None)

    if patcher is not None and callable(getattr(patcher, "get_attachment", None)):
        try:
            from modules_forge import sdnq_ops

            att_key = getattr(sdnq_ops, "SIDECHANNEL_ATTACHMENT_KEY", "sdnq_sidechannel_loras")
        except Exception:
            att_key = "sdnq_sidechannel_loras"
        state = patcher.get_attachment(att_key)
        entries_map = getattr(state, "entries", None)
        if isinstance(entries_map, dict) and id(entries_map) not in visited_states:
            visited_states.add(id(entries_map))
            for k, pair_list in list(entries_map.items()):
                if not pair_list:
                    continue
                new_list, nbytes = _stage_sidechannel_entries(pair_list, dev)
                entries_map[k] = new_list
                staged_bytes += nbytes

    # 2. Scan module hierarchy for any module-level SDNQ side-channel attributes.
    if isinstance(inner_model, nn.Module):
        for mod in inner_model.modules():
            for attr in _SDNQ_MODULE_SIDECHANNEL_ATTRS:
                val = getattr(mod, attr, None)
                if val is None or id(val) in visited_states:
                    continue
                if isinstance(val, dict):
                    visited_states.add(id(val))
                    for k, pair_list in list(val.items()):
                        if isinstance(pair_list, (list, tuple)) and pair_list:
                            new_list, nbytes = _stage_sidechannel_entries(list(pair_list), dev)
                            val[k] = new_list
                            staged_bytes += nbytes
                elif isinstance(val, (list, tuple)) and val:
                    visited_states.add(id(val))
                    new_list, nbytes = _stage_sidechannel_entries(list(val), dev)
                    setattr(mod, attr, new_list if isinstance(val, list) else tuple(new_list))
                    staged_bytes += nbytes

    return staged_bytes


# ---------------------------------------------------------------------------
# 8. apply_vram_pool
# ---------------------------------------------------------------------------


def _prefetch_peer_pool_sampler_wrapper(executor, *args, **kwargs):
    """WrappersMP.SAMPLER_SAMPLE wrapper propagating prefetch_peer_pool into sampling extra_args."""
    guider = args[0] if len(args) >= 1 else kwargs.get("model_wrap")
    extra_args = args[2] if len(args) >= 3 else kwargs.get("extra_args")
    patcher = getattr(guider, "model_patcher", None)
    patcher_opts = getattr(patcher, "model_options", None)
    patcher_to = patcher_opts.get("transformer_options") if isinstance(patcher_opts, dict) else None
    ring = patcher_to.get("prefetch_peer_pool") if isinstance(patcher_to, dict) else None
    if ring is None or not isinstance(extra_args, dict):
        return executor(*args, **kwargs)

    model_options = extra_args.get("model_options")
    if not isinstance(model_options, dict):
        return executor(*args, **kwargs)
    to_opts = model_options.setdefault("transformer_options", {})
    had_prev = "prefetch_peer_pool" in to_opts
    prev_val = to_opts.get("prefetch_peer_pool")
    to_opts["prefetch_peer_pool"] = ring
    try:
        return executor(*args, **kwargs)
    finally:
        if had_prev:
            to_opts["prefetch_peer_pool"] = prev_val
        else:
            to_opts.pop("prefetch_peer_pool", None)


def register_prefetch_peer_pool_wrapper(patcher: Any) -> None:
    """Register the WrappersMP.SAMPLER_SAMPLE wrapper propagating prefetch_peer_pool during sampling."""
    if patcher is None:
        return
    if callable(getattr(patcher, "remove_wrappers_with_key", None)):
        patcher.remove_wrappers_with_key(WrappersMP.SAMPLER_SAMPLE, VRAM_POOL_CALLBACK_KEY)
    if callable(getattr(patcher, "add_wrapper_with_key", None)):
        patcher.add_wrapper_with_key(
            WrappersMP.SAMPLER_SAMPLE,
            VRAM_POOL_CALLBACK_KEY,
            _prefetch_peer_pool_sampler_wrapper,
        )


def _log_post_sample_vram(cur_patcher: Any, fallback_plan: Any = None) -> None:
    try:
        active_plan = getattr(cur_patcher, "peer_offload_plan", None) or fallback_plan
        active_devs = None
        if active_plan is not None and callable(getattr(active_plan, "active_devices", None)):
            active_devs = active_plan.active_devices()
        if active_devs and len(active_devs) >= 2:
            from modules_forge import multigpu as _mg

            _mg._log_multigpu_vram_summary("post_sample", active_devs)
    except Exception:
        pass


def _cleanup_patcher_runtime(cur_patcher: Any) -> None:
    runtime = getattr(cur_patcher, "_vram_pool_runtime", None)
    if runtime is not None:
        ring, controller = runtime
        cur_patcher._vram_pool_runtime = None
        if controller is not None:
            controller.detach()
        if ring is not None:
            ring.release()
    opts = getattr(cur_patcher, "model_options", None)
    if isinstance(opts, dict):
        to = opts.get("transformer_options")
        if isinstance(to, dict):
            to.pop("prefetch_peer_pool", None)


def unshard_vram_pool(patcher: Any) -> None:
    """Cleanly restore a Tier 1 Virtual VRAM Pool patcher back to single-GPU / unpooled state."""
    if patcher is None:
        return
    _cleanup_patcher_runtime(patcher)
    if callable(getattr(patcher, "remove_callbacks_with_key", None)):
        patcher.remove_callbacks_with_key(CallbacksMP.ON_PRE_RUN, VRAM_POOL_CALLBACK_KEY)
        patcher.remove_callbacks_with_key(CallbacksMP.ON_CLEANUP, VRAM_POOL_CALLBACK_KEY)
        patcher.remove_callbacks_with_key(CallbacksMP.ON_DETACH, VRAM_POOL_CALLBACK_KEY)
    if callable(getattr(patcher, "remove_wrappers_with_key", None)):
        patcher.remove_wrappers_with_key(WrappersMP.SAMPLER_SAMPLE, VRAM_POOL_CALLBACK_KEY)
    if callable(getattr(patcher, "restore_peer_backups", None)):
        patcher.restore_peer_backups()
    if hasattr(patcher, "peer_offload_plan"):
        patcher.peer_offload_plan = None


def apply_vram_pool(
    patcher: Any,
    pool_devices: list[torch.device],
    *,
    reserve_bytes: int | None = None,
    p: Any = None,
    extra_primary_reserved_bytes: int = 0,
    primary_headroom_bytes: int = 0,
    p2p_only: bool = False,
    free_memory_fn: Callable[[torch.device], int] | None = None,
    can_p2p_fn: Callable[[torch.device, torch.device], bool] | None = None,
    max_vram_per_gpu_bytes: Any = None,
    cpu_offload_mode: str | None = None,
):
    """Attach a Tier 1 Virtual VRAM `PeerOffloadPlan` and lifecycle callbacks to a cloned *patcher*."""
    if patcher is None:
        return None
    from modules_forge import comfy_multigpu_patcher

    comfy_multigpu_patcher.install()

    compute_device = _normalize_device(getattr(patcher, "load_device", None))
    if compute_device is None:
        compute_device = comfy.model_management.get_torch_device()

    # Exclude any devices already reserved by MultiGPU CFG Split clones.
    excluded: set[torch.device] = set()
    if callable(getattr(patcher, "get_additional_models_with_key", None)):
        for clone in patcher.get_additional_models_with_key("multigpu") or ():
            cdev = _normalize_device(getattr(clone, "load_device", None))
            if cdev is not None and cdev != compute_device:
                excluded.add(cdev)

    filtered_peers = [
        d
        for d in (_normalize_device(x) for x in (pool_devices or ()))
        if d is not None and d.type != "cpu" and d != compute_device and d not in excluded
    ]
    if not filtered_peers:
        return patcher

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

            eff_caps = multigpu.resolve_max_vram_per_gpu_list([compute_device] + filtered_peers, p=p)
        except Exception:
            eff_caps = None

    if cpu_offload_mode is None:
        try:
            from modules_forge import multigpu

            eff_offload = multigpu.resolve_cpu_offload_mode(p=p)
        except Exception:
            eff_offload = "auto"
    else:
        eff_offload = str(cpu_offload_mode).strip().lower()

    # Discount co-loaded additional models (e.g., ControlNets) living on compute_device.
    co_loaded_extra = 0
    if extra_primary_reserved_bytes == 0 and callable(getattr(patcher, "get_additional_models", None)):
        mgpu_ids = {
            id(c)
            for c in (
                patcher.get_additional_models_with_key("multigpu") or ()
                if callable(getattr(patcher, "get_additional_models_with_key", None))
                else ()
            )
        }
        for add_m in patcher.get_additional_models() or ():
            if id(add_m) in mgpu_ids:
                continue
            if _normalize_device(getattr(add_m, "load_device", None)) == compute_device:
                size_fn = getattr(add_m, "model_size", None)
                if callable(size_fn):
                    try:
                        co_loaded_extra += max(0, int(size_fn()))
                    except Exception:
                        pass

    total_extra = max(0, int(extra_primary_reserved_bytes)) + co_loaded_extra

    config = VirtualVRAMConfig(
        compute_device=compute_device,
        pool_devices=filtered_peers,
        reserve_bytes=eff_reserve,
        primary_headroom_bytes=primary_headroom_bytes,
        p2p_only=p2p_only,
        max_vram_per_gpu_bytes=eff_caps,
        cpu_offload_mode=eff_offload,
    )
    plan = InterGPUOffloadPlanner.build_plan(
        patcher,
        config,
        free_memory_fn=free_memory_fn,
        can_p2p_fn=can_p2p_fn,
        extra_primary_reserved_bytes=total_extra,
    )

    if not plan.overflow_blocks and not plan.cpu_spill_modules:
        return patcher

    _ensure_tier1_hooks()

    cloned = patcher.clone()
    cloned.peer_offload_plan = plan

    uses_prefetch_queue = _model_uses_prefetch_queue(cloned.model)

    def _on_pre_run(cur_patcher: Any) -> None:
        _cleanup_patcher_runtime(cur_patcher)
        active_plan = getattr(cur_patcher, "peer_offload_plan", None) or plan
        if active_plan.overflow_blocks:
            ring = PeerPrefetchRing(active_plan, compute_device=active_plan.compute_device)
            ring.allocate()
            to = cur_patcher.model_options.setdefault("transformer_options", {})
            to["prefetch_peer_pool"] = ring

            controller = None
            if not uses_prefetch_queue:
                controller = PeerBlockPrefetchController(ring, active_plan.overflow_blocks).attach()

            cur_patcher._vram_pool_runtime = (ring, controller)
        prestage_sdnq_sidechannel(cur_patcher, active_plan.compute_device)

    def _on_cleanup(cur_patcher: Any) -> None:
        _log_post_sample_vram(cur_patcher, plan)
        _cleanup_patcher_runtime(cur_patcher)

    def _on_detach(cur_patcher: Any, _unpatch_all: bool = True) -> None:
        _cleanup_patcher_runtime(cur_patcher)

    if callable(getattr(cloned, "remove_callbacks_with_key", None)):
        cloned.remove_callbacks_with_key(CallbacksMP.ON_PRE_RUN, VRAM_POOL_CALLBACK_KEY)
        cloned.remove_callbacks_with_key(CallbacksMP.ON_CLEANUP, VRAM_POOL_CALLBACK_KEY)
        cloned.remove_callbacks_with_key(CallbacksMP.ON_DETACH, VRAM_POOL_CALLBACK_KEY)

    cloned.add_callback_with_key(CallbacksMP.ON_PRE_RUN, VRAM_POOL_CALLBACK_KEY, _on_pre_run)
    cloned.add_callback_with_key(CallbacksMP.ON_CLEANUP, VRAM_POOL_CALLBACK_KEY, _on_cleanup)
    cloned.add_callback_with_key(CallbacksMP.ON_DETACH, VRAM_POOL_CALLBACK_KEY, _on_detach)
    register_prefetch_peer_pool_wrapper(cloned)

    logger.info(
        "Virtual VRAM Pool (Tier 1): primary=%s budget=%.1f MiB, overflow_blocks=%d across %s, ring_slot=%.1f MiB",
        plan.compute_device,
        plan.primary_budget_bytes / (1024 * 1024),
        len(plan.overflow_blocks),
        [str(d) for d in plan.active_devices() if d != plan.compute_device],
        plan.ring_slot_bytes / (1024 * 1024),
    )
    return cloned


# ---------------------------------------------------------------------------
# 9. release_all_rings
# ---------------------------------------------------------------------------


def release_all_rings() -> None:
    """Release all live `PeerPrefetchRing` instances cleanly."""
    with _ACTIVE_RINGS_LOCK:
        rings = list(_ACTIVE_RINGS)
    for ring in rings:
        try:
            ring.release()
        except Exception as exc:
            logger.debug("Virtual VRAM Pool: error releasing ring: %s", exc)


__all__ = [
    "TINY_MODULE_THRESHOLD_BYTES",
    "DEFAULT_RESERVE_BYTES",
    "VRAM_POOL_CALLBACK_KEY",
    "VirtualVRAMConfig",
    "PeerOffloadPlan",
    "InterGPUOffloadPlanner",
    "PeerPrefetchRing",
    "PeerBlockPrefetchController",
    "install_peer_ops_hooks",
    "register_prefetch_peer_pool_wrapper",
    "park_module_on_peer",
    "prestage_sdnq_sidechannel",
    "apply_vram_pool",
    "unshard_vram_pool",
    "release_all_rings",
]
