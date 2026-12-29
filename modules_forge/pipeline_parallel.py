"""Tier 2 Pipeline Parallelism (PP) Core Engine, 1F1B Executor, and Diffusion Stage Adapters.

Provides byte-weighted block partitioning across heterogeneous GPUs, per-device static tensor
caching, sharded reference KV storage for MOSS, zero-host-sync 1F1B microbatch execution over
persistent worker threads, and stage adapters for all major reForge diffusion families.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import inspect
import itertools
import logging
import queue
import threading
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn as nn

import comfy.conds
import comfy.hooks
import comfy.ldm.common_dit
import comfy.model_management
import comfy.model_prefetch
import comfy.multigpu
import comfy.patcher_extension
import comfy.samplers
import comfy.utils
from comfy.patcher_extension import CallbacksMP, WrapperExecutor, WrappersMP
from modules_forge.multigpu_prefetch import disable_malloc_graph_on_thread

logger = logging.getLogger(__name__)

DEFAULT_RESERVE_BYTES: int = 512 * 1024 * 1024
PP_CALLBACK_KEY: str = "pipeline_parallel_tier2"
_PP_EXECUTOR_ID_COUNTER = itertools.count(1)

_WAN_SUPPORTED_CLASSES: frozenset[str] = frozenset({
    "WanModel",
    "VaceWanModel",
    "WanModel_S2V",
    "HumoWanModel",
    "CameraWanModel",
    "SCAILWanModel",
    "SCAIL2WanModel",
})


# ---------------------------------------------------------------------------
# Low-level device & CUDA safety helpers (zero live GPU init)
# ---------------------------------------------------------------------------


def _normalize_device(device: torch.device | str | None) -> torch.device | None:
    if device is None:
        return None
    if isinstance(device, torch.device):
        return device
    return torch.device(device)


def _cuda_ready(device: torch.device | None) -> bool:
    return (
        device is not None
        and getattr(device, "type", None) == "cuda"
        and torch.cuda.is_initialized()
        and torch.cuda.is_available()
    )


def _default_free_memory(device: torch.device) -> int:
    if getattr(device, "type", None) == "cuda" and not _cuda_ready(device):
        return 0
    try:
        return int(comfy.model_management.get_free_memory(device))
    except Exception:
        return 0


def _module_bytes(module: nn.Module | None) -> int:
    if module is None:
        return 0
    try:
        return int(comfy.model_management.module_size(module))
    except Exception:
        total = 0
        for t in module.state_dict().values():
            if isinstance(t, torch.Tensor):
                total += int(t.nbytes)
        return total


def _param_bytes(param: Any) -> int:
    if isinstance(param, torch.Tensor):
        return int(param.nbytes)
    return 0


def _extract_diffusion_model(model_or_patcher: Any) -> nn.Module | None:
    if model_or_patcher is None:
        return None
    m = model_or_patcher
    if hasattr(m, "model") and isinstance(getattr(m, "model"), nn.Module):
        m = m.model
    if hasattr(m, "diffusion_model") and isinstance(getattr(m, "diffusion_model"), nn.Module):
        m = m.diffusion_model
    if isinstance(m, nn.Module):
        return m
    return None


def _get_diffusion_prefix(model_or_patcher: Any, dm: nn.Module) -> str:
    root = getattr(model_or_patcher, "model", model_or_patcher)
    if root is not None and getattr(root, "diffusion_model", None) is dm:
        return "diffusion_model."
    return ""


# ---------------------------------------------------------------------------
# 1. PPShardPlan
# ---------------------------------------------------------------------------


@dataclass
class PPShardPlan:
    """Contiguous pipeline-parallel placement plan across ordered stage devices."""

    stage_devices: list[torch.device]
    stage_ranges: list[tuple[int, int]]
    module_device_map: dict[str, torch.device]
    device_bytes: dict[torch.device, int]
    family: str
    prelude_modules: list[str] = field(default_factory=list)
    epilogue_modules: list[str] = field(default_factory=list)
    hybrid_vbar: bool = False
    device_budgets: dict[torch.device, int] = field(default_factory=dict)
    stage_budgets: list[int] = field(default_factory=list)

    # Optional structural metadata for controlnet scattering & stage adapters.
    block_prefixes: list[str] = field(default_factory=list)
    control_input_block_offset: int = 0
    control_output_block_offset: int = 0
    control_middle_block_index: int | None = None
    unet_num_input_blocks: int = 0
    unet_has_middle_block: bool = False
    unet_num_output_blocks: int = 0

    def __post_init__(self) -> None:
        self.stage_devices = [_normalize_device(d) for d in self.stage_devices]
        self.stage_ranges = [(int(s), int(e)) for s, e in self.stage_ranges]
        self.module_device_map = {
            str(k): _normalize_device(v)
            for k, v in self.module_device_map.items()
        }
        norm_bytes: dict[torch.device, int] = {}
        for dev, nbytes in self.device_bytes.items():
            ndev = _normalize_device(dev)
            norm_bytes[ndev] = norm_bytes.get(ndev, 0) + int(nbytes)
        self.device_bytes = norm_bytes
        norm_budgets: dict[torch.device, int] = {}
        for dev, nbytes in self.device_budgets.items():
            if nbytes is None:
                continue
            ndev = _normalize_device(dev)
            if ndev is not None:
                norm_budgets[ndev] = max(0, int(nbytes))
        self.device_budgets = norm_budgets
        self.stage_budgets = [max(0, int(b)) for b in self.stage_budgets]
        self.prelude_modules = list(self.prelude_modules)
        self.epilogue_modules = list(self.epilogue_modules)
        self.hybrid_vbar = bool(self.hybrid_vbar)

    def _lookup_prefix(self, name: str) -> torch.device | None:
        if not name:
            return self.module_device_map.get("")
        cur = name
        while True:
            hit = self.module_device_map.get(cur)
            if hit is not None:
                return hit
            dot = cur.rfind(".")
            if dot < 0:
                return None
            cur = cur[:dot]

    def device_for(self, module_name: str, default: torch.device | None = None) -> torch.device:
        """Resolve the owning stage device for *module_name* by walking its prefix hierarchy."""
        name = str(module_name or "")
        hit = self._lookup_prefix(name)
        if hit is not None:
            return hit

        # Handle lookups both with and without a leading "diffusion_model." prefix.
        dm_prefix = "diffusion_model."
        if name.startswith(dm_prefix):
            hit = self._lookup_prefix(name[len(dm_prefix):])
            if hit is not None:
                return hit
        elif name:
            hit = self._lookup_prefix(dm_prefix + name)
            if hit is not None:
                return hit

        if default is not None:
            return _normalize_device(default)
        if self.stage_devices:
            return self.stage_devices[0]
        return torch.device("cpu")

    def stage_index_for(self, block_idx: int) -> int:
        """Return stage index ``k`` whose range ``[start, end)`` owns *block_idx*."""
        idx = int(block_idx)
        for k, (start, end) in enumerate(self.stage_ranges):
            if start <= idx < end:
                return k
        raise IndexError(f"block_idx {idx} is out of bounds for stage_ranges {self.stage_ranges}")

    def active_devices(self) -> list[torch.device]:
        """Return ordered list of stage devices in this shard plan."""
        return list(self.stage_devices)


# ---------------------------------------------------------------------------
# 2. Byte-weighted partitioner
# ---------------------------------------------------------------------------


def _waterfill_targets(
    total_bytes: float,
    raw_weights: list[float],
    caps: list[float],
) -> list[float]:
    """Compute per-stage target bytes capped by *caps* while conserving *total_bytes*."""
    k_stages = len(raw_weights)
    w_sum = sum(max(0.0, float(w)) for w in raw_weights)
    weights = [
        (max(0.0, float(w)) / w_sum) if w_sum > 0.0 else (1.0 / k_stages)
        for w in raw_weights
    ]
    targets = [0.0] * k_stages
    remaining = float(total_bytes)
    active = list(range(k_stages))

    while active and remaining > 1e-6:
        act_w = sum(weights[i] for i in active)
        next_active: list[int] = []
        capped_any = False
        for i in active:
            share = remaining * (weights[i] / act_w if act_w > 0.0 else 1.0 / len(active))
            headroom = max(0.0, caps[i] - targets[i])
            if share >= headroom - 1e-6:
                targets[i] = caps[i]
                remaining -= headroom
                capped_any = True
            else:
                next_active.append(i)
        if not capped_any:
            for i in active:
                share = remaining * (weights[i] / act_w if act_w > 0.0 else 1.0 / len(active))
                targets[i] += share
            remaining = 0.0
            break
        active = next_active

    if remaining > 1e-6:
        # All stages hit caps; distribute overflow proportionally to weights.
        for i in range(k_stages):
            targets[i] += remaining * weights[i]
    return targets


def _greedy_contiguous_partition(
    values: list[float],
    targets: list[float],
) -> list[tuple[int, int]]:
    """O(N) fallback contiguous partitioner for very large block counts (N > 256)."""
    n = len(values)
    k = len(targets)
    ranges: list[tuple[int, int]] = []
    start = 0
    cum_target = 0.0
    cum_actual = 0.0
    for stage in range(k):
        remaining_stages = k - 1 - stage
        if stage == k - 1:
            ranges.append((start, n))
            break
        cum_target += targets[stage]
        min_end = start + 1
        max_end = n - remaining_stages
        end = min_end
        running = cum_actual + values[start]
        best_end = end
        best_err = abs(running - cum_target)
        while end < max_end:
            nxt = running + values[end]
            err = abs(nxt - cum_target)
            if err <= best_err:
                best_err = err
                best_end = end + 1
            elif nxt > cum_target:
                break
            running = nxt
            end += 1
        ranges.append((start, best_end))
        cum_actual += sum(values[start:best_end])
        start = best_end
    return ranges


def partition_blocks_by_bytes(
    block_bytes: list[int],
    stage_devices: list[torch.device],
    free_budgets: list[int],
    prelude_bytes: int = 0,
    epilogue_bytes: int = 0,
    flops_weights: list[float] | None = None,
) -> list[tuple[int, int]]:
    """Partition *N* heterogeneous blocks contiguously across *K* stages.

    Pins *prelude_bytes* on ``d_0`` and *epilogue_bytes* on ``d_{K-1}``.
    - Capacity-bound (``sum(block_bytes) > 0.85 * sum(R_k)`` or ``flops_weights is None``):
      targets proportional to remaining free budget ``R_k / sum(R)``.
    - Throughput-bound under 1F1B (``flops_weights`` provided with ample VRAM):
      targets ``min(R_k, flops_weight_k * sum(block_bytes))`` with water-filling so
      capped stages redistribute excess to uncapped peers.

    Always returns *K* contiguous slices covering ``[0, N)``, with no empty stages
    whenever ``N >= K``.
    """
    k = len(stage_devices)
    if k <= 0:
        raise ValueError("stage_devices must contain at least one device")
    if len(free_budgets) != k:
        raise ValueError(f"free_budgets length ({len(free_budgets)}) != stage_devices length ({k})")
    if flops_weights is not None and len(flops_weights) != k:
        raise ValueError(f"flops_weights length ({len(flops_weights)}) != stage_devices length ({k})")

    n = len(block_bytes)
    if k == 1:
        return [(0, n)]
    if n == 0:
        return [(0, 0) for _ in range(k)]
    if n < k:
        return [(i, i + 1) if i < n else (n, n) for i in range(k)]

    weights_bytes = [max(0, int(b)) for b in block_bytes]
    total_blocks = sum(weights_bytes)

    fixed = [0] * k
    fixed[0] += max(0, int(prelude_bytes))
    fixed[k - 1] += max(0, int(epilogue_bytes))
    budgets = [max(0, int(b)) for b in free_budgets]
    rem_budgets = [max(0, budgets[i] - fixed[i]) for i in range(k)]
    sum_r = sum(rem_budgets)

    # Degenerate zero-byte blocks (e.g. unit-test stubs without parameters): split by count.
    if total_blocks == 0:
        unit_vals = [1.0] * n
        if flops_weights is not None and sum(max(0.0, float(w)) for w in flops_weights) > 0:
            w_raw = [max(0.0, float(w)) for w in flops_weights]
        elif sum_r > 0:
            w_raw = [float(r) for r in rem_budgets]
        else:
            w_raw = [1.0] * k
        w_sum = sum(w_raw) or 1.0
        targets_cnt = [n * (w / w_sum) for w in w_raw]
        return _greedy_contiguous_partition(unit_vals, targets_cnt)

    # Determine capacity-bound vs throughput-bound target bytes per stage.
    capacity_bound = (
        flops_weights is None
        or sum_r == 0
        or float(total_blocks) > 0.85 * float(sum_r)
    )
    if capacity_bound:
        if sum_r > 0:
            targets = [float(total_blocks) * (float(r) / float(sum_r)) for r in rem_budgets]
        else:
            sum_b = sum(budgets)
            if sum_b > 0:
                targets = [float(total_blocks) * (float(b) / float(sum_b)) for b in budgets]
            else:
                targets = [float(total_blocks) / float(k)] * k
    else:
        targets = _waterfill_targets(
            float(total_blocks),
            [max(0.0, float(w)) for w in flops_weights],
            [float(r) for r in rem_budgets],
        )

    if n > 256:
        return _greedy_contiguous_partition([float(b) for b in weights_bytes], targets)

    # Exact DP over contiguous cuts 0 = c_0 < c_1 < ... < c_K = N.
    # Primary objective (when a zero-overflow fit can exist): minimize total bytes exceeding R_k.
    # Secondary objective: minimize sum of squared deviations from targets[k].
    enforce_caps = sum_r >= total_blocks
    prefix = [0] * (n + 1)
    for idx, b in enumerate(weights_bytes):
        prefix[idx + 1] = prefix[idx] + b

    inf = (float("inf"), float("inf"))
    # dp[s][i] = best (overflow_bytes, sq_err) covering blocks [0, i) using stages 0..s.
    dp: list[list[tuple[float, float]]] = [[inf] * (n + 1) for _ in range(k)]
    parent: list[list[int]] = [[-1] * (n + 1) for _ in range(k)]

    # Base case: stage 0 covers [0, i) for i in 1 .. n - (k - 1)
    for i in range(1, n - (k - 1) + 1):
        seg = prefix[i]
        ov = float(max(0, seg - rem_budgets[0])) if enforce_caps else 0.0
        err = (float(seg) - targets[0]) ** 2
        dp[0][i] = (ov, err)
        parent[0][i] = 0

    for s in range(1, k):
        min_i = s + 1
        max_i = n - (k - 1 - s)
        cap_s = rem_budgets[s]
        tgt_s = targets[s]
        prev_dp = dp[s - 1]
        cur_dp = dp[s]
        cur_parent = parent[s]
        for i in range(min_i, max_i + 1):
            best = inf
            best_j = -1
            # Stage s covers [j, i) where j >= s
            for j in range(s, i):
                prev_ov, prev_err = prev_dp[j]
                if prev_ov == float("inf"):
                    continue
                seg = prefix[i] - prefix[j]
                ov = prev_ov + (float(max(0, seg - cap_s)) if enforce_caps else 0.0)
                err = prev_err + (float(seg) - tgt_s) ** 2
                cand = (ov, err)
                if cand < best:
                    best = cand
                    best_j = j
            cur_dp[i] = best
            cur_parent[i] = best_j

    cuts = [n]
    cur = n
    for s in range(k - 1, 0, -1):
        cur = parent[s][cur]
        cuts.append(cur)
    cuts.append(0)
    cuts.reverse()

    return [(cuts[s], cuts[s + 1]) for s in range(k)]


# ---------------------------------------------------------------------------
# 3. ShardedRefKV (non-tensor wrapper for MOSSImage)
# ---------------------------------------------------------------------------


class ShardedRefKV:
    """Non-tensor wrapper storing per-stage MOSS reference KV caches on each owning GPU.

    Intentionally does NOT expose a ``.dtype`` attribute so ``BaseModel._apply_model``'s
    ``convert_tensor`` never drags remote stage KV caches back to ``d_0``.
    """

    def __init__(
        self,
        per_stage: dict[int, torch.Tensor],
        stage_ranges: list[tuple[int, int]] | None = None,
    ):
        self.per_stage: dict[int, torch.Tensor] = {int(k): v for k, v in per_stage.items()}
        self.stage_ranges: list[tuple[int, int]] = list(stage_ranges) if stage_ranges is not None else []
        first = next(iter(self.per_stage.values()), None)
        if first is not None and first.ndim >= 4:
            self.batch_size: int = int(first.shape[0])
            self.num_ref_tokens: int = int(first.shape[3])
        else:
            self.batch_size = 0
            self.num_ref_tokens = 0
        self.num_layers: int = sum(
            int(t.shape[1]) for t in self.per_stage.values() if isinstance(t, torch.Tensor) and t.ndim >= 2
        )

    def for_stage(self, stage_idx: int, batch_size: int | None = None) -> torch.Tensor | None:
        kv = self.per_stage.get(int(stage_idx))
        if kv is None:
            return None
        if batch_size is not None and kv.shape[0] != batch_size:
            if kv.shape[0] == 1:
                return kv.expand(batch_size, -1, -1, -1, -1)
            return comfy.utils.repeat_to_batch_size(kv, batch_size)
        return kv

    def for_layer(
        self,
        stage_idx: int,
        local_layer_idx: int,
        batch_size: int | None = None,
    ) -> torch.Tensor | None:
        kv = self.for_stage(stage_idx, batch_size=batch_size)
        if kv is None:
            return None
        return kv[:, local_layer_idx]

    def devices(self) -> list[torch.device]:
        return [self.per_stage[k].device for k in sorted(self.per_stage.keys())]

    def to_single_tensor(self, device: torch.device | str | None = None) -> torch.Tensor:
        ordered = [self.per_stage[k] for k in sorted(self.per_stage.keys())]
        if not ordered:
            raise ValueError("ShardedRefKV is empty")
        dst = _normalize_device(device) if device is not None else ordered[0].device
        return torch.cat([t.to(dst) for t in ordered], dim=1)

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, ShardedRefKV):
            return False
        if self.per_stage.keys() != other.per_stage.keys():
            return False
        for k, v in self.per_stage.items():
            ov = other.per_stage[k]
            if v.device != ov.device or not torch.equal(v, ov):
                return False
        return True


# ---------------------------------------------------------------------------
# 4. Payload movement helpers (CompressedTimestep, GuideAttentionMask, TorusLayout)
# ---------------------------------------------------------------------------


def _is_guide_attention_mask(obj: Any) -> bool:
    return (
        obj is not None
        and not isinstance(obj, torch.Tensor)
        and hasattr(obj, "noisy_mask")
        and hasattr(obj, "tracked_mask")
        and hasattr(obj, "guide_start")
        and hasattr(obj, "tracked_count")
    )


def _is_compressed_timestep(obj: Any) -> bool:
    return (
        obj is not None
        and not isinstance(obj, torch.Tensor)
        and hasattr(obj, "data")
        and hasattr(obj, "patches_per_frame")
        and hasattr(obj, "num_frames")
        and hasattr(obj, "expand_for_computation")
    )


def _is_torus_layout(obj: Any) -> bool:
    return (
        isinstance(obj, tuple)
        and hasattr(obj, "_fields")
        and hasattr(obj, "_replace")
        and "rope" in getattr(obj, "_fields", ())
        and "grids" in getattr(obj, "_fields", ())
    )


def _move_tensor(
    tensor: torch.Tensor,
    device: torch.device,
    *,
    non_blocking: bool = True,
    record_stream: Any = None,
    tensor_cache: "DeviceTensorCache | None" = None,
) -> torch.Tensor:
    if tensor.device == device:
        return tensor
    if tensor_cache is not None:
        return tensor_cache.get_tensor(
            tensor,
            device,
            non_blocking=non_blocking,
            record_stream=record_stream,
        )
    moved = tensor.to(device, non_blocking=non_blocking)
    if record_stream is not None and tensor.is_cuda:
        tensor.record_stream(record_stream)
    return moved


def _move_payload_to_device(
    obj: Any,
    device: torch.device,
    *,
    non_blocking: bool = True,
    record_stream: Any = None,
    tensor_cache: "DeviceTensorCache | None" = None,
) -> Any:
    """Recursively move tensors and special reForge wrappers onto *device*.

    Preserves ``CompressedTimestep`` compression (moves ``.data`` without expanding),
    moves ``GuideAttentionMask``'s ``noisy_mask`` and ``tracked_mask`` cleanly,
    mirrors ``TorusLayout.rope``, moves dataclass fields (e.g. ``ModulationOut``),
    and leaves ``ShardedRefKV`` untouched on its per-stage devices.
    """
    if obj is None or isinstance(obj, (int, float, bool, str, bytes)):
        return obj
    if isinstance(obj, ShardedRefKV):
        return obj
    if isinstance(obj, torch.Tensor):
        return _move_tensor(
            obj,
            device,
            non_blocking=non_blocking,
            record_stream=record_stream,
            tensor_cache=tensor_cache,
        )
    if _is_compressed_timestep(obj):
        src_data = obj.data
        if isinstance(src_data, torch.Tensor) and src_data.device == device:
            return obj
        moved_data = _move_tensor(
            src_data,
            device,
            non_blocking=non_blocking,
            record_stream=record_stream,
            tensor_cache=tensor_cache,
        )
        clone = object.__new__(type(obj))
        clone.data = moved_data
        clone.batch_size = obj.batch_size
        clone.num_frames = obj.num_frames
        clone.patches_per_frame = obj.patches_per_frame
        clone.feature_dim = obj.feature_dim
        return clone
    if _is_guide_attention_mask(obj):
        nm = obj.noisy_mask
        tm = obj.tracked_mask
        nm_same = (not isinstance(nm, torch.Tensor)) or nm.device == device
        tm_same = (not isinstance(tm, torch.Tensor)) or tm.device == device
        if nm_same and tm_same:
            return obj
        clone = object.__new__(type(obj))
        clone.guide_start = obj.guide_start
        clone.tracked_count = obj.tracked_count
        clone.noisy_mask = (
            _move_tensor(nm, device, non_blocking=non_blocking, record_stream=record_stream, tensor_cache=tensor_cache)
            if isinstance(nm, torch.Tensor)
            else nm
        )
        clone.tracked_mask = (
            _move_tensor(tm, device, non_blocking=non_blocking, record_stream=record_stream, tensor_cache=tensor_cache)
            if isinstance(tm, torch.Tensor)
            else tm
        )
        return clone
    if _is_torus_layout(obj):
        moved_rope = _move_payload_to_device(
            obj.rope,
            device,
            non_blocking=non_blocking,
            record_stream=record_stream,
            tensor_cache=tensor_cache,
        )
        return obj._replace(rope=moved_rope)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        kwargs = {
            f.name: _move_payload_to_device(
                getattr(obj, f.name),
                device,
                non_blocking=non_blocking,
                record_stream=record_stream,
                tensor_cache=tensor_cache,
            )
            for f in dataclasses.fields(obj)
        }
        return type(obj)(**kwargs)
    if isinstance(obj, tuple):
        moved_items = [
            _move_payload_to_device(
                v,
                device,
                non_blocking=non_blocking,
                record_stream=record_stream,
                tensor_cache=tensor_cache,
            )
            for v in obj
        ]
        if hasattr(obj, "_fields"):
            return type(obj)(*moved_items)
        return tuple(moved_items)
    if isinstance(obj, list):
        return [
            _move_payload_to_device(
                v,
                device,
                non_blocking=non_blocking,
                record_stream=record_stream,
                tensor_cache=tensor_cache,
            )
            for v in obj
        ]
    if isinstance(obj, dict):
        return {
            k: _move_payload_to_device(
                v,
                device,
                non_blocking=non_blocking,
                record_stream=record_stream,
                tensor_cache=tensor_cache,
            )
            for k, v in obj.items()
        }
    return obj


def _record_payload_stream(obj: Any, stream: Any) -> None:
    """Record *stream* on every CUDA tensor inside *obj* matching *stream*'s device."""
    if stream is None or obj is None or isinstance(obj, (int, float, bool, str, bytes)):
        return
    if isinstance(obj, ShardedRefKV):
        return
    if isinstance(obj, torch.Tensor):
        if obj.is_cuda:
            s_dev = getattr(stream, "device", None)
            if s_dev is None or obj.device == s_dev:
                obj.record_stream(stream)
        return
    if _is_compressed_timestep(obj):
        _record_payload_stream(obj.data, stream)
        return
    if _is_guide_attention_mask(obj):
        _record_payload_stream(obj.noisy_mask, stream)
        _record_payload_stream(obj.tracked_mask, stream)
        return
    if _is_torus_layout(obj):
        _record_payload_stream(obj.rope, stream)
        return
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            _record_payload_stream(getattr(obj, f.name), stream)
        return
    if isinstance(obj, (tuple, list)):
        for v in obj:
            _record_payload_stream(v, stream)
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _record_payload_stream(v, stream)


# ---------------------------------------------------------------------------
# 5. DeviceTensorCache
# ---------------------------------------------------------------------------


class DeviceTensorCache:
    """Thread-safe per-device cache for static step tensors (RoPE, TorusLayout, context).

    Keys on ``(id(tensor), data_ptr, shape, dtype, _version, src_device, target_device)``
    with weakref identity verification so freed/reused addresses or in-place mutations
    can never serve stale cached tensors.
    """

    def __init__(self, max_entries: int = 512):
        self._max_entries = max(16, int(max_entries))
        self._lock = threading.Lock()
        self._cache: "collections.OrderedDict[tuple[Any, ...], tuple[Any, torch.Tensor]]" = collections.OrderedDict()

    @staticmethod
    def _make_key(tensor: torch.Tensor, target_device: torch.device) -> tuple[Any, ...]:
        try:
            ptr = int(tensor.data_ptr())
        except Exception:
            ptr = 0
        try:
            ver = int(getattr(tensor, "_version", 0))
        except Exception:
            ver = 0
        return (
            id(tensor),
            ptr,
            tuple(tensor.shape),
            tensor.dtype,
            ver,
            str(tensor.device),
            str(target_device),
        )

    def get_tensor(
        self,
        tensor: torch.Tensor | None,
        target_device: torch.device,
        *,
        non_blocking: bool = True,
        record_stream: Any = None,
    ) -> torch.Tensor | None:
        if tensor is None:
            return None
        dst = _normalize_device(target_device)
        if tensor.device == dst:
            return tensor

        key = self._make_key(tensor, dst)
        with self._lock:
            entry = self._cache.get(key)
            if entry is not None:
                src_ref, cached = entry
                if src_ref is not None and src_ref() is tensor:
                    self._cache.move_to_end(key)
                    if record_stream is not None and tensor.is_cuda:
                        tensor.record_stream(record_stream)
                    return cached
                self._cache.pop(key, None)

        moved = tensor.to(dst, non_blocking=non_blocking)
        if record_stream is not None and tensor.is_cuda:
            tensor.record_stream(record_stream)
        try:
            src_ref = weakref.ref(tensor)
        except TypeError:
            src_ref = None

        if src_ref is not None:
            with self._lock:
                self._cache[key] = (src_ref, moved)
                self._cache.move_to_end(key)
                while len(self._cache) > self._max_entries:
                    self._cache.popitem(last=False)
        return moved

    def get_nested(
        self,
        obj: Any,
        target_device: torch.device,
        *,
        non_blocking: bool = True,
        record_stream: Any = None,
    ) -> Any:
        dst = _normalize_device(target_device)
        return _move_payload_to_device(
            obj,
            dst,
            non_blocking=non_blocking,
            record_stream=record_stream,
            tensor_cache=self,
        )

    def get_torus_layout(
        self,
        layout: Any,
        target_device: torch.device,
        *,
        non_blocking: bool = True,
        record_stream: Any = None,
    ) -> Any:
        if layout is None or not _is_torus_layout(layout):
            return layout
        dst = _normalize_device(target_device)
        moved_rope = self.get_nested(
            layout.rope,
            dst,
            non_blocking=non_blocking,
            record_stream=record_stream,
        )
        return layout._replace(rope=moved_rope)

    def _wrap_attn_patch(self, fn: Callable, target_device: torch.device, non_blocking: bool) -> Callable:
        cache = self

        def _wrapped(*args, **kwargs):
            res = fn(*args, **kwargs)
            dev = args[0].device if (args and isinstance(args[0], torch.Tensor)) else target_device
            if isinstance(res, dict):
                changed = False
                out = {}
                for k, v in res.items():
                    if isinstance(v, torch.Tensor) and v.device != dev:
                        out[k] = cache.get_tensor(v, dev, non_blocking=non_blocking)
                        changed = True
                    else:
                        out[k] = v
                return out if changed else res
            if isinstance(res, torch.Tensor) and res.device != dev:
                return res.to(dev, non_blocking=non_blocking)
            return res

        return _wrapped

    def get_transformer_options(
        self,
        transformer_options: dict[str, Any] | None,
        target_device: torch.device,
        *,
        non_blocking: bool = True,
        record_stream: Any = None,
    ) -> dict[str, Any]:
        """Return a shallow-copied ``transformer_options`` dict safe for *target_device*.

        Mirrors any ``TorusLayout.rope`` tensors onto *target_device* and wraps ``attn1_patch``
        / ``attn2_patch`` closures (e.g. MultiDiffusion ``_anima_attn``) so returned ``pe``
        tensors are cached on *target_device*.
        """
        dst = _normalize_device(target_device)
        copied = dict(transformer_options) if transformer_options is not None else {}

        torus = copied.get("torus")
        if isinstance(torus, (list, tuple)) and torus:
            moved_torus = [
                self.get_torus_layout(item, dst, non_blocking=non_blocking, record_stream=record_stream)
                for item in torus
            ]
            copied["torus"] = tuple(moved_torus) if isinstance(torus, tuple) else moved_torus

        patches = copied.get("patches")
        if isinstance(patches, dict) and ("attn1_patch" in patches or "attn2_patch" in patches):
            new_patches = dict(patches)
            for pname in ("attn1_patch", "attn2_patch"):
                plist = new_patches.get(pname)
                if isinstance(plist, (list, tuple)) and plist:
                    wrapped = [
                        self._wrap_attn_patch(fn, dst, non_blocking) if callable(fn) else fn
                        for fn in plist
                    ]
                    new_patches[pname] = wrapped
            copied["patches"] = new_patches

        return copied

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)


# ---------------------------------------------------------------------------
# 6. Family Detection & Support Predicates
# ---------------------------------------------------------------------------


def detect_diffusion_family(diffusion_model: Any) -> str | None:
    """Detect the reForge diffusion model family name for Pipeline Parallelism, or None."""
    dm = _extract_diffusion_model(diffusion_model)
    if dm is None:
        return None

    cls_name = type(dm).__name__
    mro_names = [c.__name__ for c in type(dm).__mro__]

    # Reject ControlNet wrappers that subclass base diffusion models (e.g. ControlNetFlux).
    if any("ControlNet" in n for n in mro_names):
        return None

    if "MOSSImage" in mro_names and hasattr(dm, "layers") and hasattr(dm, "video_embedder"):
        return "moss"
    if "Flux3" in mro_names and hasattr(dm, "single_blocks") and hasattr(dm, "final_layer"):
        return "flux3"
    if "Flux" in mro_names and hasattr(dm, "double_blocks") and hasattr(dm, "single_blocks"):
        return "flux"
    if ("QwenImage21Transformer2DModel" in mro_names or "QwenImage21" in mro_names) and hasattr(dm, "transformer_blocks"):
        return "qwen_image21"
    if "QwenImageTransformer2DModel" in mro_names and hasattr(dm, "transformer_blocks"):
        return "qwen_image"
    if "SingleStreamDiT" in mro_names and hasattr(dm, "blocks") and hasattr(dm, "txtfusion"):
        return "krea2"
    if ("Anima" in mro_names or "MiniTrainDIT" in mro_names) and hasattr(dm, "blocks") and hasattr(dm, "x_embedder"):
        return "anima"
    if cls_name in _WAN_SUPPORTED_CLASSES and hasattr(dm, "blocks") and hasattr(dm, "head"):
        return "wan"
    if "LTXAVModel" in mro_names and hasattr(dm, "transformer_blocks"):
        return "ltxav"
    if "LTXVModel" in mro_names and hasattr(dm, "transformer_blocks"):
        return "ltxv"
    if ("Ideogram4Transformer2DModel" in mro_names or "Ideogram4Transformer" in mro_names) and hasattr(dm, "layers") and hasattr(dm, "final_layer"):
        return "ideogram4"
    if "MiniMaxH3ImageModel" in mro_names and hasattr(dm, "blocks") and hasattr(dm, "final_layer"):
        return "minimax_h3_image"
    if "MiniMaxH3Model" in mro_names and hasattr(dm, "blocks") and hasattr(dm, "final_layer"):
        return "minimax_h3"
    if "AceMusicFlashDiT" in mro_names and hasattr(dm, "layers") and hasattr(dm, "flow_head"):
        return "ace_music_flash"
    if "UNetModel" in mro_names and hasattr(dm, "input_blocks") and hasattr(dm, "output_blocks"):
        return "unet"
    return None


def supports_pp_diffusion(model_or_patcher: Any) -> bool:
    """Return True if *model_or_patcher* is a supported PP diffusion model."""
    return detect_diffusion_family(model_or_patcher) is not None


def supports_model(model_or_patcher: Any, *, family: Any = None) -> bool:
    """Alias for ``supports_pp_diffusion`` used by ``modules_forge.multigpu``."""
    if supports_pp_diffusion(model_or_patcher):
        return True
    if model_or_patcher is None and family is not None:
        fam_str = (
            family
            if isinstance(family, str)
            else (getattr(family, "cls", None) or getattr(family, "name", None) or type(family).__name__)
        )
        low = str(fam_str or "").strip().lower()
        return any(
            tok in low
            for tok in (
                "moss", "flux", "qwenimage", "qwen_image", "krea2", "anima", "wan", "ltx",
                "ideogram4", "minimax_h3", "minimaxh3", "acemusicflash", "ace_music_flash",
                "sdxl", "sd15", "unet",
            )
        )
    return False


# ---------------------------------------------------------------------------
# 7. Plan Builder (build_diffusion_pp_plan)
# ---------------------------------------------------------------------------


def _collect_family_layout(dm: nn.Module, family: str) -> dict[str, Any]:
    """Inspect *dm* and return ordered blocks, co-located extras, prelude, and epilogue paths."""
    blocks: list[tuple[str, nn.Module]] = []
    colocated: dict[int, list[tuple[str, nn.Module]]] = {}
    prelude_names: list[str] = []
    epilogue_names: list[str] = []
    extra_meta: dict[str, Any] = {
        "control_input_block_offset": 0,
        "control_output_block_offset": 0,
        "control_middle_block_index": None,
        "unet_num_input_blocks": 0,
        "unet_has_middle_block": False,
        "unet_num_output_blocks": 0,
        "single_mod_block_idx": None,
    }

    def _add_if_present(target: list[str], attr_name: str) -> None:
        val = getattr(dm, attr_name, None)
        if isinstance(val, (nn.Module, nn.Parameter)):
            target.append(attr_name)

    if family == "moss":
        blocks = [(f"layers.{i}", blk) for i, blk in enumerate(dm.layers)]
        for name in ("video_embedder", "text_embedder", "time_embedding", "shared_block_modulation"):
            _add_if_present(prelude_names, name)
        for name in ("final_norm_video", "final_linear_video", "video_head_modulation"):
            _add_if_present(epilogue_names, name)

    elif family == "flux":
        n_double = len(dm.double_blocks)
        n_single = len(dm.single_blocks)
        blocks = (
            [(f"double_blocks.{i}", blk) for i, blk in enumerate(dm.double_blocks)]
            + [(f"single_blocks.{j}", blk) for j, blk in enumerate(dm.single_blocks)]
        )
        for name in (
            "pe_embedder",
            "img_in",
            "time_in",
            "vector_in",
            "guidance_in",
            "txt_in",
            "txt_norm",
            "double_stream_modulation_img",
            "double_stream_modulation_txt",
        ):
            _add_if_present(prelude_names, name)
        if getattr(dm, "single_stream_modulation", None) is not None:
            if n_single > 0:
                colocated.setdefault(n_double, []).append(("single_stream_modulation", dm.single_stream_modulation))
                extra_meta["single_mod_block_idx"] = n_double
            else:
                prelude_names.append("single_stream_modulation")
        _add_if_present(epilogue_names, "final_layer")
        extra_meta["control_input_block_offset"] = 0
        extra_meta["control_output_block_offset"] = n_double

    elif family == "flux3":
        early_img = dm.content_mode_blocks["image"] if (hasattr(dm, "content_mode_blocks") and "image" in dm.content_mode_blocks) else []
        blocks = (
            [(f"content_mode_blocks.image.{i}", blk) for i, blk in enumerate(early_img)]
            + [(f"single_blocks.{j}", blk) for j, blk in enumerate(dm.single_blocks)]
        )
        for name in (
            "pe_embedder",
            "emb_in",
            "txt_in",
            "time_in",
            "ref_time_in",
            "early_stream_modulations",
            "single_stream_modulations",
            "txt_mode_blocks",
        ):
            _add_if_present(prelude_names, name)
        if hasattr(dm, "content_mode_blocks") and "image_cond" in dm.content_mode_blocks:
            prelude_names.append("content_mode_blocks.image_cond")
        _add_if_present(epilogue_names, "final_layer")

    elif family == "qwen_image":
        blocks = [(f"transformer_blocks.{i}", blk) for i, blk in enumerate(dm.transformer_blocks)]
        for name in ("pe_embedder", "time_text_embed", "txt_norm", "img_in", "txt_in"):
            _add_if_present(prelude_names, name)
        for name in ("norm_out", "proj_out"):
            _add_if_present(epilogue_names, name)
        extra_meta["control_input_block_offset"] = 0

    elif family == "qwen_image21":
        blocks = [(f"transformer_blocks.{i}", blk) for i, blk in enumerate(dm.transformer_blocks)]
        for name in ("pe_embedder", "time_text_embed", "txt_in", "img_in", "target_embeddings", "modulation"):
            _add_if_present(prelude_names, name)
        for name in ("norm_out", "proj_out"):
            _add_if_present(epilogue_names, name)

    elif family == "krea2":
        blocks = [(f"blocks.{i}", blk) for i, blk in enumerate(dm.blocks)]
        for name in ("pe_embedder", "first", "tmlp", "txtfusion", "txtmlp", "tproj"):
            _add_if_present(prelude_names, name)
        _add_if_present(epilogue_names, "last")

    elif family == "anima":
        blocks = [(f"blocks.{i}", blk) for i, blk in enumerate(dm.blocks)]
        for name in ("llm_adapter", "pos_embedder", "extra_pos_embedder", "t_embedder", "x_embedder", "t_embedding_norm"):
            _add_if_present(prelude_names, name)
        _add_if_present(epilogue_names, "final_layer")

    elif family == "wan":
        blocks = [(f"blocks.{i}", blk) for i, blk in enumerate(dm.blocks)]
        for name in (
            "patch_embedding",
            "text_embedding",
            "time_embedding",
            "time_projection",
            "rope_embedder",
            "img_emb",
            "ref_conv",
            "vace_patch_embedding",
            "control_adapter",
            "trainable_cond_mask",
            "casual_audio_encoder",
            "cond_encoder",
            "frame_packer",
            "audio_proj",
            "patch_embedding_pose",
            "patch_embedding_mask",
        ):
            _add_if_present(prelude_names, name)
        _add_if_present(epilogue_names, "head")

        # Co-locate VaceWanModel vace_blocks[ii] with matching parent block blocks[i].
        vace_blocks = getattr(dm, "vace_blocks", None)
        vace_map = getattr(dm, "vace_layers_mapping", None)
        if vace_blocks is not None and isinstance(vace_map, dict):
            for base_i, vace_ii in vace_map.items():
                if 0 <= base_i < len(blocks) and 0 <= vace_ii < len(vace_blocks):
                    colocated.setdefault(base_i, []).append((f"vace_blocks.{vace_ii}", vace_blocks[vace_ii]))

        # Co-locate WanModel_S2V audio_injector submodules with their injected_block_id.
        audio_inj = getattr(dm, "audio_injector", None)
        inj_map = getattr(audio_inj, "injected_block_id", None) if audio_inj is not None else None
        if audio_inj is not None and isinstance(inj_map, dict):
            sub_lists = (
                "injector",
                "injector_pre_norm_feat",
                "injector_pre_norm_vec",
                "injector_adain_layers",
                "injector_adain_output_layers",
            )
            for block_id, aid in inj_map.items():
                if not (0 <= block_id < len(blocks)):
                    continue
                for list_attr in sub_lists:
                    mlist = getattr(audio_inj, list_attr, None)
                    if mlist is not None and 0 <= aid < len(mlist):
                        colocated.setdefault(block_id, []).append(
                            (f"audio_injector.{list_attr}.{aid}", mlist[aid])
                        )

    elif family in ("ltxav", "ltxv"):
        blocks = [(f"transformer_blocks.{i}", blk) for i, blk in enumerate(dm.transformer_blocks)]
        for name in (
            "patchify_proj",
            "adaln_single",
            "prompt_adaln_single",
            "caption_projection",
            "keyframes_abs_pos_embedding",
            "patchifier",
            "audio_patchify_proj",
            "audio_adaln_single",
            "audio_prompt_adaln_single",
            "av_ca_video_scale_shift_adaln_single",
            "av_ca_a2v_gate_adaln_single",
            "av_ca_audio_scale_shift_adaln_single",
            "av_ca_v2a_gate_adaln_single",
            "audio_caption_projection",
            "audio_embeddings_connector",
            "video_embeddings_connector",
            "a_patchifier",
        ):
            _add_if_present(prelude_names, name)
        for name in (
            "norm_out",
            "proj_out",
            "scale_shift_table",
            "audio_norm_out",
            "audio_proj_out",
            "audio_scale_shift_table",
        ):
            _add_if_present(epilogue_names, name)

    elif family == "ideogram4":
        blocks = [(f"layers.{i}", blk) for i, blk in enumerate(dm.layers)]
        for name in (
            "input_proj",
            "llm_cond_norm",
            "llm_cond_proj",
            "t_embedding",
            "adaln_proj",
            "embed_image_indicator",
            "ref_latent_proj",
            "reference_latent_indicator",
        ):
            _add_if_present(prelude_names, name)
        _add_if_present(epilogue_names, "final_layer")

    elif family in ("minimax_h3_image", "minimax_h3"):
        blocks = [(f"blocks.{i}", blk) for i, blk in enumerate(dm.blocks)]
        for name in (
            "video_patch_proj",
            "audio_patch_proj",
            "condition_proj",
            "time_embedder",
            "token_refiner",
            "rope",
        ):
            _add_if_present(prelude_names, name)
        if isinstance(getattr(dm, "adaln_t_table", None), torch.Tensor):
            prelude_names.append("adaln_t_table")
        _add_if_present(epilogue_names, "final_layer")

    elif family == "ace_music_flash":
        blocks = [(f"layers.{i}", blk) for i, blk in enumerate(dm.layers)]
        for name in (
            "target_proj",
            "src_proj",
            "proj_in",
            "prompt_proj",
            "lyric_proj",
            "t_embed",
            "embeddings",
            "vocal_ref_encoder",
        ):
            _add_if_present(prelude_names, name)
        if isinstance(getattr(dm, "silence_latents", None), torch.Tensor):
            prelude_names.append("silence_latents")
        for name in ("final_norm", "proj_out", "flow_head"):
            _add_if_present(epilogue_names, name)

    elif family == "unet":
        n_in = len(dm.input_blocks)
        has_mid = dm.middle_block is not None
        n_out = len(dm.output_blocks)
        blocks = [(f"input_blocks.{i}", blk) for i, blk in enumerate(dm.input_blocks)]
        if has_mid:
            blocks.append(("middle_block", dm.middle_block))
        blocks.extend([(f"output_blocks.{j}", blk) for j, blk in enumerate(dm.output_blocks)])
        for name in ("time_embed", "label_emb"):
            _add_if_present(prelude_names, name)
        for name in ("out", "id_predictor", "heatmap_head"):
            _add_if_present(epilogue_names, name)
        extra_meta["unet_num_input_blocks"] = n_in
        extra_meta["unet_has_middle_block"] = has_mid
        extra_meta["unet_num_output_blocks"] = n_out
        extra_meta["control_input_block_offset"] = 0
        extra_meta["control_middle_block_index"] = n_in if has_mid else None
        extra_meta["control_output_block_offset"] = n_in + (1 if has_mid else 0)

    else:
        raise ValueError(f"Unsupported diffusion PP family: {family!r}")

    return {
        "blocks": blocks,
        "colocated": colocated,
        "prelude_names": prelude_names,
        "epilogue_names": epilogue_names,
        "extra_meta": extra_meta,
    }


def _resolve_attr_size(dm: nn.Module, path: str) -> int:
    cur: Any = dm
    for part in path.split("."):
        if isinstance(cur, nn.ModuleList) and part.isdigit():
            cur = cur[int(part)]
        elif isinstance(cur, nn.ModuleDict) and part in cur:
            cur = cur[part]
        else:
            cur = getattr(cur, part, None)
        if cur is None:
            return 0
    if isinstance(cur, nn.Module):
        return _module_bytes(cur)
    if isinstance(cur, torch.Tensor):
        return _param_bytes(cur)
    return 0


def _resolve_pp_device_cap(cap_spec: Any, device: torch.device, idx: int) -> int | None:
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


def _query_pp_free_budgets(
    devices: list[torch.device],
    total_model_bytes: int,
    reserve_bytes: int,
    free_memory_fn: Callable[[torch.device], int] | None,
    max_vram_per_gpu_bytes: Any = None,
) -> tuple[list[int], dict[torch.device, int], bool]:
    res_b = max(0, int(reserve_bytes))
    fallback_free = max(total_model_bytes * 2, 16 * 1024 ** 3)
    gfm = comfy.model_management.get_free_memory
    is_real_gfm = (
        getattr(gfm, "__module__", None) == "comfy.model_management"
        and getattr(gfm, "__name__", None) == "get_free_memory"
    )
    free_budgets: list[int] = []
    device_budgets: dict[torch.device, int] = {}
    any_known = False
    all_known = True
    any_explicit_cap = False

    for idx, d in enumerate(devices):
        cap = _resolve_pp_device_cap(max_vram_per_gpu_bytes, d, idx)
        dev_known = False
        usable = fallback_free
        if free_memory_fn is not None:
            usable = max(0, int(free_memory_fn(d)) - res_b)
            dev_known = True
        elif not is_real_gfm:
            try:
                usable = max(0, int(gfm(d)) - res_b)
                dev_known = True
            except Exception:
                usable = fallback_free
                dev_known = False
        elif d.type == "cuda":
            if _cuda_ready(d):
                try:
                    usable = max(0, int(gfm(d)) - res_b)
                    dev_known = True
                except Exception:
                    usable = fallback_free
                    dev_known = False
        else:
            try:
                usable = max(0, int(gfm(d)) - res_b)
                dev_known = True
            except Exception:
                usable = fallback_free
                dev_known = False

        if cap is not None:
            any_explicit_cap = True
            usable = min(usable, cap) if dev_known else cap
            dev_known = True

        free_budgets.append(usable)
        if dev_known:
            any_known = True
            device_budgets[d] = usable
        else:
            all_known = False

    known_budgets = bool(any_known and (all_known or any_explicit_cap))
    return free_budgets, device_budgets, known_budgets


def build_diffusion_pp_plan(
    patcher: Any,
    stage_devices: list[torch.device],
    *,
    reserve_bytes: int = DEFAULT_RESERVE_BYTES,
    free_memory_fn: Callable[[torch.device], int] | None = None,
    flops_weights: list[float] | None = None,
    max_vram_per_gpu_bytes: Any = None,
    cpu_offload_mode: str = "auto",
) -> PPShardPlan:
    """Build a byte-weighted ``PPShardPlan`` for a supported reForge diffusion model."""
    dm = _extract_diffusion_model(patcher)
    if dm is None:
        raise ValueError("Cannot build PPShardPlan: no diffusion_model found")
    family = detect_diffusion_family(dm)
    if family is None:
        raise ValueError(f"Unsupported diffusion model for Pipeline Parallelism: {type(dm).__name__}")

    devices = [_normalize_device(d) for d in stage_devices]
    if not devices:
        raise ValueError("stage_devices must be non-empty")

    prefix = _get_diffusion_prefix(patcher, dm)
    layout = _collect_family_layout(dm, family)
    blocks: list[tuple[str, nn.Module]] = layout["blocks"]
    colocated: dict[int, list[tuple[str, nn.Module]]] = layout["colocated"]
    prelude_rel: list[str] = layout["prelude_names"]
    epilogue_rel: list[str] = layout["epilogue_names"]
    extra_meta: dict[str, Any] = layout["extra_meta"]

    # Track already-accounted top-level child modules so any unanticipated child defaults to d_0.
    accounted_tops: set[str] = set()
    for path, _ in blocks:
        accounted_tops.add(path.split(".")[0])
    for items in colocated.values():
        for path, _ in items:
            accounted_tops.add(path.split(".")[0])
    for path in prelude_rel:
        accounted_tops.add(path.split(".")[0])
    for path in epilogue_rel:
        accounted_tops.add(path.split(".")[0])

    for child_name, _ in dm.named_children():
        if child_name not in accounted_tops:
            prelude_rel.append(child_name)
            accounted_tops.add(child_name)

    prelude_bytes = sum(_resolve_attr_size(dm, p) for p in prelude_rel)
    epilogue_bytes = sum(_resolve_attr_size(dm, p) for p in epilogue_rel)

    block_bytes: list[int] = []
    for idx, (_, blk) in enumerate(blocks):
        b_sz = _module_bytes(blk)
        for _, co_mod in colocated.get(idx, ()):
            b_sz += _module_bytes(co_mod)
        block_bytes.append(b_sz)

    est_total_bytes = max(prelude_bytes + sum(block_bytes) + epilogue_bytes, _module_bytes(dm))
    free_budgets, device_budgets, known_budgets = _query_pp_free_budgets(
        devices,
        est_total_bytes,
        reserve_bytes,
        free_memory_fn,
        max_vram_per_gpu_bytes=max_vram_per_gpu_bytes,
    )

    stage_ranges = partition_blocks_by_bytes(
        block_bytes=block_bytes,
        stage_devices=devices,
        free_budgets=free_budgets,
        prelude_bytes=prelude_bytes,
        epilogue_bytes=epilogue_bytes,
        flops_weights=flops_weights,
    )

    module_device_map: dict[str, torch.device] = {}
    device_bytes: dict[torch.device, int] = {d: 0 for d in devices}
    stage_bytes: list[int] = [0] * len(devices)

    d_first = devices[0]
    d_last = devices[-1]

    prelude_full: list[str] = []
    for rel in prelude_rel:
        full = prefix + rel
        prelude_full.append(full)
        module_device_map[full] = d_first
    device_bytes[d_first] = device_bytes.get(d_first, 0) + prelude_bytes
    stage_bytes[0] += prelude_bytes

    epilogue_full: list[str] = []
    for rel in epilogue_rel:
        full = prefix + rel
        epilogue_full.append(full)
        module_device_map[full] = d_last
    device_bytes[d_last] = device_bytes.get(d_last, 0) + epilogue_bytes
    stage_bytes[-1] += epilogue_bytes

    block_prefixes: list[str] = []
    for stage_k, (start, end) in enumerate(stage_ranges):
        dev_k = devices[stage_k]
        for idx in range(start, end):
            rel_path, _ = blocks[idx]
            full_path = prefix + rel_path
            block_prefixes.append(full_path)
            module_device_map[full_path] = dev_k
            for co_rel, _ in colocated.get(idx, ()):
                module_device_map[prefix + co_rel] = dev_k
            device_bytes[dev_k] = device_bytes.get(dev_k, 0) + block_bytes[idx]
            stage_bytes[stage_k] += block_bytes[idx]

    total_model_bytes = max(sum(device_bytes.values()), _module_bytes(dm))
    total_free_budget = sum(free_budgets)
    per_stage_overflow = any(stage_bytes[k] > free_budgets[k] for k in range(len(devices)))
    eff_offload = str(cpu_offload_mode or "auto").strip().lower()
    if eff_offload == "off":
        hybrid_vbar = False
    elif eff_offload == "force_hybrid":
        hybrid_vbar = True
    else:
        hybrid_vbar = bool(known_budgets and (total_model_bytes > total_free_budget or per_stage_overflow))

    return PPShardPlan(
        stage_devices=devices,
        stage_ranges=stage_ranges,
        module_device_map=module_device_map,
        device_bytes=device_bytes,
        family=family,
        prelude_modules=prelude_full,
        epilogue_modules=epilogue_full,
        hybrid_vbar=hybrid_vbar,
        device_budgets=device_budgets,
        stage_budgets=list(free_budgets) if known_budgets else [],
        block_prefixes=block_prefixes,
        control_input_block_offset=extra_meta["control_input_block_offset"],
        control_output_block_offset=extra_meta["control_output_block_offset"],
        control_middle_block_index=extra_meta["control_middle_block_index"],
        unet_num_input_blocks=extra_meta["unet_num_input_blocks"],
        unet_has_middle_block=extra_meta["unet_has_middle_block"],
        unet_num_output_blocks=extra_meta["unet_num_output_blocks"],
    )


# ---------------------------------------------------------------------------
# 8. PipelineStageModule
# ---------------------------------------------------------------------------


class PipelineStageModule(nn.Module):
    """``nn.Module`` wrapper for pipeline stage *k* so ``torch.compile`` compiles per shard."""

    def __init__(
        self,
        stage_idx: int,
        device: torch.device,
        stage_range: tuple[int, int],
        stage_fn: Callable[[dict[str, Any]], dict[str, Any]],
        *,
        family: str = "",
        is_first: bool = False,
        is_last: bool = False,
    ):
        super().__init__()
        self.stage_idx = int(stage_idx)
        self.device = _normalize_device(device)
        self.stage_range = (int(stage_range[0]), int(stage_range[1]))
        self._stage_fn = stage_fn
        self.family = str(family)
        self.is_first = bool(is_first)
        self.is_last = bool(is_last)

    @property
    def stage_device(self) -> torch.device:
        return self.device

    def forward(self, state: dict[str, Any]) -> dict[str, Any]:
        return self._stage_fn(state)


# ---------------------------------------------------------------------------
# 9. DiffusionStageAdapter & All 10 Family Adapters
# ---------------------------------------------------------------------------


class DiffusionStageAdapter:
    """Base adapter decomposing a diffusion model into prelude, per-stage blocks, and epilogue."""

    family: str = ""
    dynamic_state_keys: tuple[str, ...] = ()
    static_state_keys: tuple[str, ...] = ()

    def __init__(self, diffusion_model: nn.Module, plan: PPShardPlan):
        self.model = diffusion_model
        self.plan = plan

    def prepare_stage_input(
        self,
        x: Any,
        timestep: Any,
        kwargs: dict[str, Any],
        device: torch.device,
        tensor_cache: DeviceTensorCache,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def run_blocks(
        self,
        stage_idx: int,
        state: dict[str, Any],
        device: torch.device,
        tensor_cache: DeviceTensorCache,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def finalize_output(
        self,
        state: dict[str, Any],
        device: torch.device,
        tensor_cache: DeviceTensorCache,
    ) -> Any:
        raise NotImplementedError

    def transfer_state(
        self,
        state: dict[str, Any],
        src_stage: int,
        dst_stage: int,
        dst_device: torch.device,
        tensor_cache: DeviceTensorCache,
        *,
        non_blocking: bool = True,
        src_stream: Any = None,
    ) -> dict[str, Any]:
        """Move boundary state from *src_stage* to *dst_stage* on *dst_device*."""
        del src_stage, dst_stage
        next_state = dict(state)
        next_state.pop("_p2p_stream", None)

        for key in self.dynamic_state_keys:
            if key in next_state and next_state[key] is not None:
                next_state[key] = _move_payload_to_device(
                    next_state[key],
                    dst_device,
                    non_blocking=non_blocking,
                    record_stream=src_stream,
                )

        for key in self.static_state_keys:
            if key in next_state and next_state[key] is not None:
                next_state[key] = tensor_cache.get_nested(
                    next_state[key],
                    dst_device,
                    non_blocking=non_blocking,
                    record_stream=src_stream,
                )

        if "transformer_options" in next_state:
            next_state["transformer_options"] = tensor_cache.get_transformer_options(
                next_state["transformer_options"],
                dst_device,
                non_blocking=non_blocking,
                record_stream=src_stream,
            )
        return next_state


# ---- Family 1: MOSSImage ----


class MOSSStageAdapter(DiffusionStageAdapter):
    family = "moss"
    dynamic_state_keys = ("x", "vec", "mod", "ref", "mask", "pe")
    static_state_keys = ()

    def preprocess_refs_sharded(
        self,
        refs: list[torch.Tensor],
        transformer_options: dict[str, Any] | None = None,
    ) -> ShardedRefKV:
        """Run ``MOSSImage.preprocess_refs`` once across PP stages, keeping ``ref_kv[k]`` on ``d_k``."""
        from comfy.ldm.flux.layers import timestep_embedding

        model = self.model
        plan = self.plan
        d0 = plan.stage_devices[0]
        topts_base = dict(transformer_options or {})

        refs_d0 = [r.to(d0) if r.device != d0 else r for r in refs]
        batch = max(ref.shape[0] for ref in refs_d0)
        x = torch.cat(
            [
                model.video_embedder(
                    comfy.utils.repeat_to_batch_size(ref, batch).flatten(2).transpose(1, 2)
                )
                for ref in refs_d0
            ],
            dim=1,
        )
        pe = model.rope(0, 0, 0, d0, topts_base, [ref.shape[-2:] for ref in refs_d0])
        vec = model.time_embedding(timestep_embedding(torch.zeros(1, device=d0), 256).to(x.dtype))
        mod = model.shared_block_modulation(vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)

        per_stage: dict[int, torch.Tensor] = {}
        local_cache = DeviceTensorCache()
        for stage_k, (start, end) in enumerate(plan.stage_ranges):
            dk = plan.stage_devices[stage_k]
            x_k = x.to(dk) if x.device != dk else x
            mod_k = _move_payload_to_device(mod, dk, non_blocking=False)
            pe_k = local_cache.get_tensor(pe, dk, non_blocking=False)
            topts_k = local_cache.get_transformer_options(topts_base, dk, non_blocking=False)
            kv_k = x_k.new_empty((x_k.shape[0], end - start, 2) + x_k.shape[1:])
            for local_i, i in enumerate(range(start, end)):
                x_k = model.layers[i](x_k, mod_k, pe_k, topts_k, kv_out=kv_k[:, local_i])
            per_stage[stage_k] = kv_k
            x = x_k
        return ShardedRefKV(per_stage=per_stage, stage_ranges=list(plan.stage_ranges))

    def _ensure_sharded_ref_kv(self, ref_kv: Any) -> tuple[ShardedRefKV | None, int]:
        if ref_kv is None:
            return None, 0
        if isinstance(ref_kv, ShardedRefKV):
            return ref_kv, ref_kv.num_ref_tokens
        # Monolithic tensor (B, num_layers, 2, ref_tokens, dim): shard across stage devices once.
        per_stage: dict[int, torch.Tensor] = {}
        for stage_k, (start, end) in enumerate(self.plan.stage_ranges):
            dk = self.plan.stage_devices[stage_k]
            per_stage[stage_k] = ref_kv[:, start:end].to(dk, non_blocking=(dk.type == "cuda"))
        sharded = ShardedRefKV(per_stage=per_stage, stage_ranges=list(self.plan.stage_ranges))
        return sharded, sharded.num_ref_tokens

    def prepare_stage_input(self, x, timestep, kwargs, device, tensor_cache):
        import comfy.ldm.modules.torus as torus_mod
        from comfy.ldm.flux.layers import timestep_embedding

        model = self.model
        context = kwargs.get("context")
        transformer_options = dict(kwargs.get("transformer_options") or {})
        ref_latents = list(kwargs.get("ref_latents") or [])
        ref_latents_method = kwargs.get("ref_latents_method", None)
        ref_kv = kwargs.get("ref_kv", None)
        context_attention_bias = kwargs.get("context_attention_bias", None)

        x = x.to(device) if x.device != device else x
        timestep = timestep.to(device) if isinstance(timestep, torch.Tensor) and timestep.device != device else timestep
        context = context.to(device) if isinstance(context, torch.Tensor) and context.device != device else context
        if context_attention_bias is not None and context_attention_bias.device != device:
            context_attention_bias = context_attention_bias.to(device)
        ref_latents = [r.to(device) if r.device != device else r for r in ref_latents]

        B, _, H, W = x.shape
        dtype = x.dtype
        text_len = context.shape[1]

        if len(ref_latents) > 0 and ref_latents_method not in ("index", "index_timestep_zero"):
            ref_kv = self.preprocess_refs_sharded(ref_latents, transformer_options)
            ref_latents = []

        sharded_ref_kv, ref_kv_tokens = self._ensure_sharded_ref_kv(ref_kv)
        refs = [comfy.utils.repeat_to_batch_size(ref, B) for ref in ref_latents]
        f_offset = (
            -text_len
            if (len(refs) > 0 or sharded_ref_kv is not None) and ref_latents_method != "index_timestep_zero_text_start"
            else 0
        )
        pe = model.rope(H, W, text_len, device, transformer_options, [ref.shape[-2:] for ref in refs], f_offset)

        vec = model.time_embedding(timestep_embedding(timestep, 256).to(dtype))
        mod = model.shared_block_modulation(vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
        ref = None
        if len(refs) > 0 and ref_latents_method != "index":
            ref_vec = model.time_embedding(timestep_embedding(torch.zeros_like(timestep), 256).to(dtype))
            ref = (
                H * W + text_len,
                model.shared_block_modulation(ref_vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1),
            )

        mask = text_mask = None
        if context_attention_bias is not None:
            text_mask = context_attention_bias[:, None, None]
            pad_right = sum(r.shape[-2] * r.shape[-1] for r in refs) + ref_kv_tokens
            mask = torch.nn.functional.pad(context_attention_bias, (H * W, pad_right))[:, None, None]

        txt = model.text_embedder(context, pe[:, H * W : H * W + text_len], transformer_options, text_mask)
        tiling = transformer_options.get("seamless_tiling")
        if tiling:
            grids = [(0, 1)]
            if all(transformer_options.get("rope_options", {}).get(axis, 1.0) == 1.0 for axis in ("scale_y", "scale_x")):
                grids += torus_mod.torus_refs(H * W + text_len, [r.shape[-2:] for r in refs], (H, W))
            n_total = H * W + text_len + sum(r.shape[-2] * r.shape[-1] for r in refs) + ref_kv_tokens
            transformer_options["torus"] = [
                torus_mod.torus_layout(
                    n_total,
                    grids,
                    [(H * W, H * W + text_len)],
                    (1, H, W),
                    tiling,
                    pe[0, : H * W, 0],
                    split_half=True,
                )
            ]

        seq_x = torch.cat(
            [model.video_embedder(x.flatten(2).transpose(1, 2)), txt]
            + [model.video_embedder(r.flatten(2).transpose(1, 2)) for r in refs],
            dim=1,
        )

        return {
            "x": seq_x,
            "vec": vec,
            "mod": mod,
            "pe": pe,
            "ref": ref,
            "ref_kv": sharded_ref_kv,
            "mask": mask,
            "transformer_options": transformer_options,
            "B": B,
            "H": H,
            "W": W,
        }

    def run_blocks(self, stage_idx, state, device, tensor_cache):
        model = self.model
        start, end = self.plan.stage_ranges[stage_idx]
        x = state["x"]
        vec = state["vec"]
        mod = state["mod"]
        pe = state["pe"]
        ref = state["ref"]
        sharded_ref_kv: ShardedRefKV | None = state["ref_kv"]
        mask = state["mask"]
        B = state["B"]
        topts = tensor_cache.get_transformer_options(state["transformer_options"], device)

        blocks_replace = topts.get("patches_replace", {}).get("dit", {})
        topts["total_blocks"] = len(model.layers)
        topts["block_type"] = "single"

        kv_stage = sharded_ref_kv.for_stage(stage_idx, batch_size=B) if sharded_ref_kv is not None else None
        for local_i, i in enumerate(range(start, end)):
            topts["block_index"] = i
            block = model.layers[i]
            kv_i = None if kv_stage is None else kv_stage[:, local_i]
            if ("single_block", i) in blocks_replace:
                def block_wrap(args, _blk=block, _kv=kv_i):
                    return {
                        "img": _blk(
                            args["img"],
                            args["mod"],
                            args["pe"],
                            args["transformer_options"],
                            ref,
                            _kv,
                            mask=mask,
                        )
                    }
                x = blocks_replace[("single_block", i)](
                    {"img": x, "vec": vec, "mod": mod, "pe": pe, "transformer_options": topts},
                    {"original_block": block_wrap},
                )["img"]
            else:
                x = block(x, mod, pe, topts, ref, kv_i, mask=mask)

        out_state = dict(state)
        out_state["x"] = x
        out_state["transformer_options"] = topts
        return out_state

    def finalize_output(self, state, device, tensor_cache):
        from comfy.ldm.moss_image.model import modulated_rms_norm

        del device, tensor_cache
        model = self.model
        x = state["x"]
        vec = state["vec"]
        B, H, W = state["B"], state["H"], state["W"]
        head_shift, head_scale = model.video_head_modulation(vec).unflatten(-1, (2, -1)).unsqueeze(2).unbind(1)
        out = model.final_linear_video(modulated_rms_norm(x[:, : H * W], model.final_norm_video, head_scale, head_shift))
        return out.transpose(1, 2).reshape(B, model.latent_channels, H, W)


# ---- Family 2: Flux ----


class FluxStageAdapter(DiffusionStageAdapter):
    family = "flux"
    dynamic_state_keys = ("img", "txt", "vec", "vec_orig", "img_full", "token_keep_bg", "token_keep_target", "sigma_tk", "pe")
    static_state_keys = ("attn_mask",)

    def prepare_stage_input(self, x, timestep, kwargs, device, tensor_cache):
        from einops import rearrange  # noqa: F401
        from comfy.ldm.flux.layers import timestep_embedding
        from comfy.ldm.flux.model import invert_slices, views_to_grid
        from comfy.ldm.modules.torus import torus_layout

        model = self.model
        context = kwargs.get("context")
        y = kwargs.get("y", None)
        guidance = kwargs.get("guidance", None)
        ref_latents = kwargs.get("ref_latents", None)
        control = kwargs.get("control", None)
        transformer_options = dict(kwargs.get("transformer_options") or {})
        attn_mask = kwargs.get("attention_mask", kwargs.get("attn_mask", None))

        x = x.to(device) if x.device != device else x
        timestep = timestep.to(device) if isinstance(timestep, torch.Tensor) and timestep.device != device else timestep
        context = context.to(device) if isinstance(context, torch.Tensor) and context.device != device else context
        if y is not None and y.device != device:
            y = y.to(device)
        if guidance is not None and guidance.device != device:
            guidance = guidance.to(device)
        if ref_latents is not None:
            ref_latents = [r.to(device) if r.device != device else r for r in ref_latents]

        patch_size = model.patch_size
        view_grid = kwargs.get("view_grid", None)
        h_view = w_view = h_tile = w_tile = None
        if view_grid is not None:
            n = len(view_grid)
            if x.shape[0] % n:
                raise ValueError(f"view_grid: the latent batch ({x.shape[0]}) must hold all {n} views of each sample.")
            h_view, w_view = x.shape[-2:]
            x = comfy.ldm.common_dit.pad_to_patch_size(x, (patch_size, patch_size))
            h_tile, w_tile = x.shape[-2:]
            x = views_to_grid(x, view_grid)
            timestep, context = timestep[::n], context[::n]
            y = y[::n] if y is not None else None
            guidance = guidance[::n] if guidance is not None else None
            ref_latents = [r[::n] for r in ref_latents] if ref_latents is not None else None

        bs, _, h_orig, w_orig = x.shape
        h_len = (h_orig + (patch_size // 2)) // patch_size
        w_len = (w_orig + (patch_size // 2)) // patch_size
        img, img_ids = model.process_img(x, transformer_options=transformer_options)

        token_keep = kwargs.get("token_keep", None)
        img_full = token_keep_target = token_keep_bg = sigma_tk = None
        if token_keep is not None:
            token_keep_target = token_keep["target"]
            token_keep_bg = token_keep["background"]
            img_full = img
            img, img_ids = img[:, token_keep_target], img_ids[:, token_keep_target]
            transformer_options["chunk_tokens"] = True
            sigma_tk = timestep[:bs].float()[:, None, None]

        img_tokens = img.shape[1]
        grids = [0]
        timestep_zero_index = None
        if ref_latents is not None:
            ref_num_tokens = []
            h = 0
            w = 0
            index = 0
            ref_latents_method = kwargs.get("ref_latents_method", model.params.default_ref_method)
            timestep_zero = ref_latents_method == "index_timestep_zero"
            reference_views = kwargs.get("reference_views", None)
            view_index = None
            for i, ref in enumerate(ref_latents):
                view = reference_views[i] if reference_views is not None and i < len(reference_views) else None
                ref_keep = token_keep["refs"][i] if token_keep is not None and i < len(token_keep["refs"]) else None
                if ref_latents_method in ("index", "index_timestep_zero"):
                    if view is None or view_index is None:
                        index += model.params.ref_index_scale
                    h_offset = 0
                    w_offset = 0
                elif ref_latents_method == "uxo":
                    index = 0
                    h_offset = h_len * patch_size + h
                    w_offset = w_len * patch_size + w
                    h += ref.shape[-2]
                    w += ref.shape[-1]
                else:
                    index = 1
                    h_offset = 0
                    w_offset = 0
                    if ref.shape[-2] + h > ref.shape[-1] + w:
                        w_offset = w
                    else:
                        h_offset = h
                    h = max(h, ref.shape[-2] + h_offset)
                    w = max(w, ref.shape[-1] + w_offset)

                if view is not None:
                    view_index = index
                    h_offset, w_offset = view_grid[view][0] * h_tile, view_grid[view][1] * w_tile
                if ref.shape[-2:] == x.shape[-2:] and h_offset == 0 and w_offset == 0:
                    grids.append(img.shape[1])
                kontext, kontext_ids = model.process_img(
                    ref, index=index, h_offset=h_offset, w_offset=w_offset, transformer_options=transformer_options
                )
                if ref_keep is not None:
                    kontext, kontext_ids = kontext[:, ref_keep], kontext_ids[:, ref_keep]
                img = torch.cat([img, kontext], dim=1)
                img_ids = torch.cat([img_ids, kontext_ids], dim=1)
                ref_num_tokens.append(kontext.shape[1])
            if timestep_zero and index > 0:
                timestep = torch.cat([timestep, timestep * 0], dim=0)
                timestep_zero_index = [[img_tokens, img_ids.shape[1]]]
            transformer_options["reference_image_num_tokens"] = ref_num_tokens

        txt_ids = torch.zeros((bs, context.shape[1], len(model.params.axes_dim)), device=device, dtype=torch.float32)
        if len(model.params.txt_ids_dims) > 0:
            for i in model.params.txt_ids_dims:
                txt_ids[:, :, i] = torch.linspace(0, context.shape[1] - 1, steps=context.shape[1], device=device, dtype=torch.float32)

        tiling = transformer_options.get("seamless_tiling")
        if tiling and token_keep is None:
            txt_len_t = context.shape[1]
            transformer_options["torus"] = [
                torus_layout(
                    txt_len_t + img.shape[1],
                    [(txt_len_t + g, 1) for g in grids],
                    [(0, txt_len_t)],
                    (1, h_len, w_len),
                    tiling,
                    model.pe_embedder(img_ids[:1, :img_tokens])[0, 0],
                )
            ]

        # forward_orig prelude
        patches = transformer_options.get("patches", {})
        img = model.img_in(img)
        vec = model.time_in(timestep_embedding(timestep, 256).to(img.dtype))
        if model.params.guidance_embed and guidance is not None:
            vec = vec + model.guidance_in(timestep_embedding(guidance, 256).to(img.dtype))
        if model.vector_in is not None:
            if y is None:
                y = torch.zeros((img.shape[0], model.params.vec_in_dim), device=img.device, dtype=img.dtype)
            vec = vec + model.vector_in(y[:, : model.params.vec_in_dim])

        txt = context
        if model.txt_norm is not None:
            txt = model.txt_norm(txt)
        txt = model.txt_in(txt)

        if "post_input" in patches:
            for p_fn in patches["post_input"]:
                out = p_fn({"img": img, "txt": txt, "img_ids": img_ids, "txt_ids": txt_ids, "transformer_options": transformer_options})
                img = out["img"]
                txt = out["txt"]
                img_ids = out["img_ids"]
                txt_ids = out["txt_ids"]

        if img_ids is not None:
            ids = torch.cat((txt_ids, img_ids), dim=1)
            pe = model.pe_embedder(ids)
        else:
            pe = None

        vec_orig = vec
        txt_vec = vec
        modulation_dims = None
        if timestep_zero_index is not None:
            modulation_dims = []
            batch = vec.shape[0] // 2
            vec_orig = vec_orig.reshape(2, batch, vec.shape[1]).movedim(0, 1)
            invert = invert_slices(timestep_zero_index, img.shape[1])
            for s in invert:
                modulation_dims.append((s[0], s[1], 0))
            for s in timestep_zero_index:
                modulation_dims.append((s[0], s[1], 1))
            txt_vec = vec[:batch]

        if model.params.global_modulation:
            vec = (model.double_stream_modulation_img(vec_orig), model.double_stream_modulation_txt(txt_vec))

        return {
            "img": img,
            "txt": txt,
            "vec": vec,
            "vec_orig": vec_orig,
            "pe": pe,
            "attn_mask": attn_mask,
            "control": control,
            "transformer_options": transformer_options,
            "txt_len": txt.shape[1],
            "img_tokens": img_tokens,
            "h_len": h_len,
            "w_len": w_len,
            "h_orig": h_orig,
            "w_orig": w_orig,
            "view_grid": view_grid,
            "h_tile": h_tile,
            "w_tile": w_tile,
            "h_view": h_view,
            "w_view": w_view,
            "has_token_keep": token_keep is not None,
            "img_full": img_full,
            "token_keep_target": token_keep_target,
            "token_keep_bg": token_keep_bg,
            "sigma_tk": sigma_tk,
            "timestep_zero_index": timestep_zero_index,
            "modulation_dims": modulation_dims,
            "did_transition": False,
        }

    def run_blocks(self, stage_idx, state, device, tensor_cache):
        model = self.model
        start, end = self.plan.stage_ranges[stage_idx]
        n_double = len(model.double_blocks)
        n_single = len(model.single_blocks)

        img = state["img"]
        txt = state["txt"]
        vec = state["vec"]
        vec_orig = state["vec_orig"]
        pe = state["pe"]
        attn_mask = state["attn_mask"]
        control = state["control"]
        txt_len = state["txt_len"]
        timestep_zero_index = state["timestep_zero_index"]
        modulation_dims = state["modulation_dims"]
        did_transition = state["did_transition"]
        topts = tensor_cache.get_transformer_options(state["transformer_options"], device)
        blocks_replace = topts.get("patches_replace", {}).get("dit", {})

        # Double-stream blocks
        double_end = min(end, n_double)
        if start < double_end:
            extra_kwargs_double = {"modulation_dims_img": modulation_dims} if timestep_zero_index is not None else {}
            topts["total_blocks"] = n_double
            topts["block_type"] = "double"
            for i in range(start, double_end):
                block = model.double_blocks[i]
                topts["block_index"] = i
                if ("double_block", i) in blocks_replace:
                    def block_wrap(args, _blk=block):
                        out = {}
                        out["img"], out["txt"] = _blk(
                            img=args["img"],
                            txt=args["txt"],
                            vec=args["vec"],
                            pe=args["pe"],
                            attn_mask=args.get("attn_mask"),
                            transformer_options=args.get("transformer_options"),
                            **extra_kwargs_double,
                        )
                        return out
                    out = blocks_replace[("double_block", i)](
                        {
                            "img": img,
                            "txt": txt,
                            "vec": vec,
                            "pe": pe,
                            "attn_mask": attn_mask,
                            "transformer_options": topts,
                        },
                        {"original_block": block_wrap},
                    )
                    txt = out["txt"]
                    img = out["img"]
                else:
                    img, txt = block(
                        img=img,
                        txt=txt,
                        vec=vec,
                        pe=pe,
                        attn_mask=attn_mask,
                        transformer_options=topts,
                        **extra_kwargs_double,
                    )

                if control is not None:
                    control_i = control.get("input")
                    if control_i is not None and i < len(control_i):
                        add = control_i[i]
                        if add is not None:
                            if add.device != img.device:
                                add = add.to(img.device, non_blocking=(img.device.type == "cuda"))
                            img[:, : add.shape[1]] += add

        # Double -> Single transition on the stage owning single_blocks[0]
        if not did_transition and end > n_double:
            if img.dtype == torch.float16:
                img = torch.nan_to_num(img, nan=0.0, posinf=65504, neginf=-65504)
            img = torch.cat((txt, img), 1)
            txt = None
            if model.params.global_modulation:
                vec, _ = model.single_stream_modulation(vec_orig)
            did_transition = True

        # Single-stream blocks
        single_start = max(start, n_double)
        if single_start < end:
            extra_kwargs_single: dict[str, Any] = {}
            if timestep_zero_index is not None:
                modulation_dims_combined = [
                    (0 if x[0] == 0 else x[0] + txt_len, x[1] + txt_len, x[2])
                    for x in modulation_dims
                ]
                extra_kwargs_single["modulation_dims"] = modulation_dims_combined

            topts["total_blocks"] = n_single
            topts["block_type"] = "single"
            topts["img_slice"] = [txt_len, img.shape[1]]
            for idx in range(single_start, end):
                j = idx - n_double
                block = model.single_blocks[j]
                topts["block_index"] = j
                if ("single_block", j) in blocks_replace:
                    def block_wrap(args, _blk=block):
                        return {
                            "img": _blk(
                                args["img"],
                                vec=args["vec"],
                                pe=args["pe"],
                                attn_mask=args.get("attn_mask"),
                                transformer_options=args.get("transformer_options"),
                                **extra_kwargs_single,
                            )
                        }
                    out = blocks_replace[("single_block", j)](
                        {
                            "img": img,
                            "vec": vec,
                            "pe": pe,
                            "attn_mask": attn_mask,
                            "transformer_options": topts,
                        },
                        {"original_block": block_wrap},
                    )
                    img = out["img"]
                else:
                    img = block(
                        img,
                        vec=vec,
                        pe=pe,
                        attn_mask=attn_mask,
                        transformer_options=topts,
                        **extra_kwargs_single,
                    )

                if control is not None:
                    control_o = control.get("output")
                    if control_o is not None and j < len(control_o):
                        add = control_o[j]
                        if add is not None:
                            if add.device != img.device:
                                add = add.to(img.device, non_blocking=(img.device.type == "cuda"))
                            img[:, txt_len : txt_len + add.shape[1], ...] += add

        out_state = dict(state)
        out_state["img"] = img
        out_state["txt"] = txt
        out_state["vec"] = vec
        out_state["did_transition"] = did_transition
        out_state["transformer_options"] = topts
        return out_state

    def finalize_output(self, state, device, tensor_cache):
        from einops import rearrange
        from comfy.ldm.flux.model import grid_to_views

        del device, tensor_cache
        model = self.model
        img = state["img"]
        vec_orig = state["vec_orig"]
        txt_len = state["txt_len"]
        if state["did_transition"]:
            img = img[:, txt_len:, ...]
        elif img.dtype == torch.float16:
            img = torch.nan_to_num(img, nan=0.0, posinf=65504, neginf=-65504)

        extra_kwargs = {"modulation_dims": state["modulation_dims"]} if state["timestep_zero_index"] is not None else {}
        out = model.final_layer(img, vec_orig, **extra_kwargs)
        out = out[:, : state["img_tokens"]]
        if state["has_token_keep"]:
            full = state["img_full"].float().sub_(state["token_keep_bg"]).div_(state["sigma_tk"]).to(out.dtype)
            full[:, state["token_keep_target"]] = out
            out = full
        out = rearrange(
            out,
            "b (h w) (c ph pw) -> b c (h ph) (w pw)",
            h=state["h_len"],
            w=state["w_len"],
            ph=model.patch_size,
            pw=model.patch_size,
        )[:, :, : state["h_orig"], : state["w_orig"]]
        if state["view_grid"] is not None:
            out = grid_to_views(out, state["view_grid"], state["h_tile"], state["w_tile"])[
                :, :, : state["h_view"], : state["w_view"]
            ]
        return out


# ---- Family 3: Flux3 ----


class Flux3StageAdapter(DiffusionStageAdapter):
    family = "flux3"
    dynamic_state_keys = ("x", "img", "tail_parts", "early", "spans", "vec_img", "pe")
    static_state_keys = ()

    def prepare_stage_input(self, x, timestep, kwargs, device, tensor_cache):
        from comfy.ldm.flux.layers import timestep_embedding
        from comfy.ldm.modules.torus import torus_layout, torus_refs

        model = self.model
        context = kwargs.get("context", None)
        ref_latents = kwargs.get("ref_latents", None)
        transformer_options = dict(kwargs.get("transformer_options") or {})
        txt_states = kwargs.get("txt_states", None)
        ref_states = kwargs.get("ref_states", None)
        ref_shapes = kwargs.get("ref_shapes", None)

        x = x.to(device) if x.device != device else x
        timestep = timestep.to(device) if isinstance(timestep, torch.Tensor) and timestep.device != device else timestep
        if context is not None and context.device != device:
            context = context.to(device)
        if ref_latents is not None:
            ref_latents = [r.to(device) if r.device != device else r for r in ref_latents]
        if txt_states is not None and txt_states.device != device:
            txt_states = txt_states.to(device)
        if ref_states is not None and ref_states.device != device:
            ref_states = ref_states.to(device)

        B, _, H, W = x.shape
        dtype = x.dtype
        vec_target = None
        if model.flow_map:
            sample_sigmas = transformer_options["sample_sigmas"]
            i = int((sample_sigmas - timestep[0]).abs().argmin())
            target = sample_sigmas[min(i + 1, sample_sigmas.shape[0] - 1)]
            vec_target = model.ref_time_in(timestep_embedding(target.reshape(1).to(device=device, dtype=dtype), 256))

        if txt_states is None:
            txt_states, ref_states = model.preprocess_conds(context, ref_latents, vec_target, transformer_options)
            ref_shapes = [ref.shape[-2:] for ref in ref_latents] if ref_latents else None

        vec = model.time_in(timestep_embedding(torch.cat([timestep, timestep.new_zeros(1)]).to(dtype), 256))
        if vec_target is not None:
            vec = vec + vec_target
        vec_img, vec_zero = vec[:-1], vec[-1:]
        early = model.early_stream_modulations["image"](vec_img)[0]

        img = model.emb_in["image"](x.flatten(2).transpose(1, 2))
        parts = [(img, "image", model.image_ids(H, W, 0, device))]
        if ref_states is not None:
            parts.append((ref_states, "image_cond", model.ref_ids(ref_shapes, device)))
        parts.append((txt_states, "txt", model.text_ids(txt_states.shape[1], device)))
        pe = model.rope(torch.cat([ids for _, _, ids in parts]))
        spans, start = [], 0
        for tokens, mode, _ in parts:
            spans.append((start, start + tokens.shape[1], model.single_stream_modulations[mode](vec_img if mode == "image" else vec_zero)[0]))
            start += tokens.shape[1]

        tiling = transformer_options.get("seamless_tiling")
        if tiling:
            grids = [(0, 1)] + torus_refs(H * W, ref_shapes or (), (H, W))
            transformer_options["torus"] = [
                torus_layout(H * W, [(0, 1)], [], (1, H, W), tiling, pe[0, : H * W, 0]),
                torus_layout(start, grids, [spans[-1][:2]], (1, H, W), tiling, pe[0, : H * W, 0]),
            ]

        n_early = len(model.content_mode_blocks["image"]) if (hasattr(model, "content_mode_blocks") and "image" in model.content_mode_blocks) else 0
        tail_parts = [tokens for tokens, _, _ in parts[1:]]
        if n_early == 0:
            seq_x = torch.cat([img] + tail_parts, dim=1)
            img = None
            tail_parts = None
            did_concat = True
        else:
            seq_x = None
            did_concat = False

        return {
            "x": seq_x,
            "img": img,
            "tail_parts": tail_parts,
            "early": early,
            "spans": spans,
            "pe": pe,
            "vec_img": vec_img,
            "transformer_options": transformer_options,
            "B": B,
            "H": H,
            "W": W,
            "did_concat": did_concat,
        }

    def run_blocks(self, stage_idx, state, device, tensor_cache):
        model = self.model
        start, end = self.plan.stage_ranges[stage_idx]
        early_blocks = model.content_mode_blocks["image"] if (hasattr(model, "content_mode_blocks") and "image" in model.content_mode_blocks) else []
        n_early = len(early_blocks)
        n_single = len(model.single_blocks)

        seq_x = state["x"]
        img = state["img"]
        tail_parts = state["tail_parts"]
        early = state["early"]
        spans = state["spans"]
        pe = state["pe"]
        H, W = state["H"], state["W"]
        did_concat = state["did_concat"]
        topts = tensor_cache.get_transformer_options(state["transformer_options"], device)

        early_end = min(end, n_early)
        for idx in range(start, early_end):
            img = early_blocks[idx](img, [(0, H * W, early)], pe[:, : H * W], topts)

        if not did_concat and end > n_early:
            seq_x = torch.cat([img] + tail_parts, dim=1)
            img = None
            tail_parts = None
            did_concat = True

        single_start = max(start, n_early)
        if single_start < end:
            topts["total_blocks"] = n_single
            topts["block_type"] = "single"
            for idx in range(single_start, end):
                j = idx - n_early
                topts["block_index"] = j
                seq_x = model.single_blocks[j](seq_x, spans, pe, topts)

        out_state = dict(state)
        out_state["x"] = seq_x
        out_state["img"] = img
        out_state["tail_parts"] = tail_parts
        out_state["did_concat"] = did_concat
        out_state["transformer_options"] = topts
        return out_state

    def finalize_output(self, state, device, tensor_cache):
        del device, tensor_cache
        model = self.model
        seq_x = state["x"]
        if not state["did_concat"]:
            seq_x = torch.cat([state["img"]] + state["tail_parts"], dim=1)
        B, H, W = state["B"], state["H"], state["W"]
        out = model.final_layer["image"](seq_x[:, : H * W], state["vec_img"])
        return out.transpose(1, 2).reshape(B, model.in_channels, H, W)


# ---- Family 4: QwenImageTransformer2DModel ----


class QwenImageStageAdapter(DiffusionStageAdapter):
    family = "qwen_image"
    dynamic_state_keys = (
        "hidden_states",
        "encoder_hidden_states",
        "temb",
        "x_for_patch",
        "image_rotary_emb",
        "encoder_hidden_states_mask",
    )
    static_state_keys = ()

    def prepare_stage_input(self, x, timestep, kwargs, device, tensor_cache):
        from comfy.ldm.modules.torus import torus_layout

        model = self.model
        context = kwargs.get("context")
        attention_mask = kwargs.get("attention_mask", None)
        ref_latents = kwargs.get("ref_latents", None)
        additional_t_cond = kwargs.get("additional_t_cond", None)
        transformer_options = dict(kwargs.get("transformer_options") or {})
        control = kwargs.get("control", None)

        x = x.to(device) if x.device != device else x
        timestep = timestep.to(device) if isinstance(timestep, torch.Tensor) and timestep.device != device else timestep
        context = context.to(device) if isinstance(context, torch.Tensor) and context.device != device else context
        if attention_mask is not None and attention_mask.device != device:
            attention_mask = attention_mask.to(device)
        if ref_latents is not None:
            ref_latents = [r.to(device) if r.device != device else r for r in ref_latents]
        if additional_t_cond is not None and additional_t_cond.device != device:
            additional_t_cond = additional_t_cond.to(device)

        encoder_hidden_states = context
        encoder_hidden_states_mask = attention_mask
        if encoder_hidden_states_mask is not None and not torch.is_floating_point(encoder_hidden_states_mask):
            encoder_hidden_states_mask = (encoder_hidden_states_mask - 1).to(x.dtype) * torch.finfo(x.dtype).max

        hidden_states, img_ids, orig_shape = model.process_img(x)
        num_embeds = hidden_states.shape[1]
        grids = [(0, orig_shape[-3])]

        timestep_zero_index = None
        if ref_latents is not None:
            ref_num_tokens = []
            h = 0
            w = 0
            index = 0
            ref_method = kwargs.get("ref_latents_method", model.default_ref_method)
            index_ref_method = (ref_method == "index") or (ref_method == "index_timestep_zero")
            negative_ref_method = ref_method == "negative_index"
            timestep_zero = ref_method == "index_timestep_zero"
            for ref in ref_latents:
                if index_ref_method:
                    index += 1
                    h_offset = 0
                    w_offset = 0
                elif negative_ref_method:
                    index -= 1
                    h_offset = 0
                    w_offset = 0
                else:
                    index = 1
                    h_offset = 0
                    w_offset = 0
                    if ref.shape[-2] + h > ref.shape[-1] + w:
                        w_offset = w
                    else:
                        h_offset = h
                    h = max(h, ref.shape[-2] + h_offset)
                    w = max(w, ref.shape[-1] + w_offset)

                if ref.shape[-2:] == x.shape[-2:] and h_offset == 0 and w_offset == 0:
                    grids.append((hidden_states.shape[1], ref.shape[-3]))
                kontext, kontext_ids, _ = model.process_img(ref, index=index, h_offset=h_offset, w_offset=w_offset)
                hidden_states = torch.cat([hidden_states, kontext], dim=1)
                img_ids = torch.cat([img_ids, kontext_ids], dim=1)
                ref_num_tokens.append(kontext.shape[1])
            if timestep_zero and index > 0:
                timestep = torch.cat([timestep, timestep * 0], dim=0)
                timestep_zero_index = num_embeds
            transformer_options["reference_image_num_tokens"] = ref_num_tokens

        txt_start = round(
            max(
                ((x.shape[-1] + (model.patch_size // 2)) // model.patch_size) // 2,
                ((x.shape[-2] + (model.patch_size // 2)) // model.patch_size) // 2,
            )
        )
        txt_ids = torch.arange(txt_start, txt_start + context.shape[1], device=device).reshape(1, -1, 1).repeat(x.shape[0], 1, 3)

        hidden_states = model.img_in(hidden_states)
        encoder_hidden_states = model.txt_norm(encoder_hidden_states)
        encoder_hidden_states = model.txt_in(encoder_hidden_states)
        temb = model.time_text_embed(timestep, hidden_states, additional_t_cond)

        patches = transformer_options.get("patches", {})
        if "post_input" in patches:
            for p_fn in patches["post_input"]:
                out = p_fn(
                    {
                        "img": hidden_states,
                        "txt": encoder_hidden_states,
                        "img_ids": img_ids,
                        "txt_ids": txt_ids,
                        "transformer_options": transformer_options,
                    }
                )
                hidden_states = out["img"]
                encoder_hidden_states = out["txt"]
                img_ids = out["img_ids"]
                txt_ids = out["txt_ids"]

        tiling = transformer_options.get("seamless_tiling")
        if tiling:
            seq_txt = encoder_hidden_states.shape[1]
            h_len, w_len = orig_shape[-2] // 2, orig_shape[-1] // 2
            transformer_options["torus"] = [
                torus_layout(
                    seq_txt + img_ids.shape[1],
                    [(seq_txt + s, f) for s, f in grids],
                    [(0, seq_txt)],
                    (orig_shape[-3], h_len, w_len),
                    tiling,
                    model.pe_embedder(img_ids[:1, : h_len * w_len])[0, 0],
                )
            ]

        ids = torch.cat((txt_ids, img_ids), dim=1)
        image_rotary_emb = model.pe_embedder(ids).to(x.dtype).contiguous()

        has_double_patches = bool(patches.get("double_block"))
        return {
            "hidden_states": hidden_states,
            "encoder_hidden_states": encoder_hidden_states,
            "encoder_hidden_states_mask": encoder_hidden_states_mask,
            "temb": temb,
            "image_rotary_emb": image_rotary_emb,
            "timestep_zero_index": timestep_zero_index,
            "control": control,
            "transformer_options": transformer_options,
            "orig_shape": tuple(orig_shape),
            "num_embeds": num_embeds,
            "x_hw": (x.shape[-2], x.shape[-1]),
            "x_for_patch": x if has_double_patches else None,
        }

    def run_blocks(self, stage_idx, state, device, tensor_cache):
        model = self.model
        start, end = self.plan.stage_ranges[stage_idx]
        hidden_states = state["hidden_states"]
        encoder_hidden_states = state["encoder_hidden_states"]
        encoder_hidden_states_mask = state["encoder_hidden_states_mask"]
        temb = state["temb"]
        image_rotary_emb = state["image_rotary_emb"]
        timestep_zero_index = state["timestep_zero_index"]
        control = state["control"]
        x_for_patch = state["x_for_patch"]
        topts = tensor_cache.get_transformer_options(state["transformer_options"], device)

        patches = topts.get("patches", {})
        blocks_replace = topts.get("patches_replace", {}).get("dit", {})
        topts["total_blocks"] = len(model.transformer_blocks)
        topts["block_type"] = "double"

        for i in range(start, end):
            block = model.transformer_blocks[i]
            topts["block_index"] = i
            if ("double_block", i) in blocks_replace:
                def block_wrap(args, _blk=block):
                    out = {}
                    out["txt"], out["img"] = _blk(
                        hidden_states=args["img"],
                        encoder_hidden_states=args["txt"],
                        encoder_hidden_states_mask=encoder_hidden_states_mask,
                        temb=args["vec"],
                        image_rotary_emb=args["pe"],
                        timestep_zero_index=timestep_zero_index,
                        transformer_options=args["transformer_options"],
                    )
                    return out
                out = blocks_replace[("double_block", i)](
                    {
                        "img": hidden_states,
                        "txt": encoder_hidden_states,
                        "vec": temb,
                        "pe": image_rotary_emb,
                        "transformer_options": topts,
                    },
                    {"original_block": block_wrap},
                )
                hidden_states = out["img"]
                encoder_hidden_states = out["txt"]
            else:
                encoder_hidden_states, hidden_states = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_hidden_states_mask=encoder_hidden_states_mask,
                    temb=temb,
                    image_rotary_emb=image_rotary_emb,
                    timestep_zero_index=timestep_zero_index,
                    transformer_options=topts,
                )

            if "double_block" in patches:
                for p_fn in patches["double_block"]:
                    out = p_fn(
                        {
                            "img": hidden_states,
                            "txt": encoder_hidden_states,
                            "x": x_for_patch,
                            "block_index": i,
                            "transformer_options": topts,
                        }
                    )
                    hidden_states = out["img"]
                    encoder_hidden_states = out["txt"]

            if control is not None:
                control_i = control.get("input")
                if control_i is not None and i < len(control_i):
                    add = control_i[i]
                    if add is not None:
                        if add.device != hidden_states.device:
                            add = add.to(hidden_states.device, non_blocking=(hidden_states.device.type == "cuda"))
                        hidden_states[:, : add.shape[1]] += add

        out_state = dict(state)
        out_state["hidden_states"] = hidden_states
        out_state["encoder_hidden_states"] = encoder_hidden_states
        out_state["transformer_options"] = topts
        return out_state

    def finalize_output(self, state, device, tensor_cache):
        del device, tensor_cache
        model = self.model
        hidden_states = state["hidden_states"]
        temb = state["temb"]
        if state["timestep_zero_index"] is not None:
            temb = temb.chunk(2, dim=0)[0]
        hidden_states = model.norm_out(hidden_states, temb)
        hidden_states = model.proj_out(hidden_states)

        orig_shape = state["orig_shape"]
        num_embeds = state["num_embeds"]
        xh, xw = state["x_hw"]
        hidden_states = hidden_states[:, :num_embeds].view(
            orig_shape[0],
            orig_shape[-3],
            orig_shape[-2] // 2,
            orig_shape[-1] // 2,
            orig_shape[1],
            2,
            2,
        )
        hidden_states = hidden_states.permute(0, 4, 1, 2, 5, 3, 6)
        return hidden_states.reshape(orig_shape)[:, :, :, :xh, :xw]


# ---- Family 5: QwenImage21Transformer2DModel ----


class QwenImage21StageAdapter(DiffusionStageAdapter):
    family = "qwen_image21"
    dynamic_state_keys = ("hidden_states", "prefix_states", "temb", "mod", "x_for_patch", "pe", "prefix_pe", "segments")
    static_state_keys = ()

    def prepare_stage_input(self, x, timestep, kwargs, device, tensor_cache):
        from comfy.ldm.modules.torus import torus_layout
        from comfy.ldm.qwen_image21.model import PrefixCache, _split_rows, prefix_cache_key

        model = self.model
        context = kwargs.get("context")
        ref_latents = list(kwargs.get("ref_latents") or [])
        image_slots = list(kwargs.get("image_slots") or [])
        transformer_options = dict(kwargs.get("transformer_options") or {})
        prefix_cache_map = kwargs.get("prefix_cache", None)

        x = x.to(device) if x.device != device else x
        timestep = timestep.to(device) if isinstance(timestep, torch.Tensor) and timestep.device != device else timestep
        context = context.to(device) if isinstance(context, torch.Tensor) and context.device != device else context
        ref_latents = [r.to(device) if r.device != device else r for r in ref_latents]

        B = x.shape[0]
        H, W = x.shape[-2:]
        x_spatial_shape = tuple(x.shape[2:])
        dtype = x.dtype

        hidden_states, pe, segments = model.build_sequence(x, context, ref_latents, image_slots)
        prefix_len = hidden_states.shape[1] - H * W * (x.shape[2] if x.ndim == 5 else 1)
        patches = transformer_options.get("patches", {})
        for p_fn in patches.get("post_input", []):
            out = p_fn({"img": hidden_states, "pe": pe, "transformer_options": transformer_options})
            hidden_states, pe = out["img"], out.get("pe", pe)

        t = ((timestep * 1000).to(dtype) / 1000).to(dtype)
        temb = model.time_text_embed(torch.cat([t, t.new_zeros(1)]), dtype)
        scale1, gate1, scale2, gate2 = model.modulation(temb).chunk(4, dim=-1)
        mod = (
            _split_rows(scale1),
            _split_rows(gate1.tanh()),
            _split_rows(scale2),
            _split_rows(gate2.tanh()),
            torch.zeros_like(scale1[:1, None]),
        )

        tiling = transformer_options.get("seamless_tiling")
        if tiling:
            image_starts = [s for s, _, m in segments if m is None]
            targets = x.shape[2] if x.ndim == 5 else 1
            grids = [(prefix_len, targets)] + [
                (s, 1) for s, ref in zip(image_starts, ref_latents) if ref.shape[-2:] == (H, W)
            ]
            texts = [(s, e) for s, e, m in segments if m is not None]
            transformer_options["torus"] = [
                torus_layout(
                    hidden_states.shape[1],
                    grids,
                    texts,
                    (targets, H, W),
                    tiling,
                    pe[0, prefix_len : prefix_len + H * W, 0],
                    q_start=prefix_len,
                )
            ]

        cache = None
        cached = False
        cache_key = None
        prefix_states = None
        prefix_pe = None
        if prefix_len > 0 and model.can_cache_prefix(transformer_options):
            cache_key = prefix_cache_key(x, context, ref_latents, image_slots)
            if isinstance(prefix_cache_map, dict) and device in prefix_cache_map:
                cache = PrefixCache(prefix_cache_map[device])
                cached = cache.filled(cache_key)
                for slot in cache.slots:
                    for layer in slot:
                        layer.read_before_write = cached
        if cached:
            hidden_states, pe, prefix_len = hidden_states[:, prefix_len:], pe[:, prefix_len:], 0
        elif cache is not None:
            prefix_states, hidden_states = hidden_states[:, :prefix_len], hidden_states[:, prefix_len:]
            prefix_pe, pe = pe[:, :prefix_len], pe[:, prefix_len:]
            prefix_len = 0

        has_single_patches = bool(patches.get("single_block"))
        return {
            "hidden_states": hidden_states,
            "prefix_states": prefix_states,
            "prefix_pe": prefix_pe,
            "pe": pe,
            "segments": segments,
            "temb": temb,
            "mod": mod,
            "prefix_len": prefix_len,
            "prefix_cache_obj": cache,
            "prefix_cache_map": prefix_cache_map,
            "prefix_cache_key": cache_key,
            "prefix_cached": cached,
            "transformer_options": transformer_options,
            "B": B,
            "dtype": dtype,
            "x_spatial_shape": x_spatial_shape,
            "x_for_patch": x if has_single_patches else None,
        }

    def run_blocks(self, stage_idx, state, device, tensor_cache):
        from comfy.ldm.qwen_image21.model import PrefixCache, block_causal_attention, prefix_cached_attention

        model = self.model
        start, end = self.plan.stage_ranges[stage_idx]
        hidden_states = state["hidden_states"]
        prefix_states = state["prefix_states"]
        prefix_pe = state["prefix_pe"]
        pe = state["pe"]
        segments = state["segments"]
        temb = state["temb"]
        mod = state["mod"]
        prefix_len = state["prefix_len"]
        cache = state["prefix_cache_obj"]
        prefix_cache_map = state.get("prefix_cache_map")
        if isinstance(prefix_cache_map, dict) and device in prefix_cache_map and cache is not None:
            cache = PrefixCache(prefix_cache_map[device])
        cached = state["prefix_cached"]
        B = state["B"]
        dtype = state["dtype"]
        x_for_patch = state["x_for_patch"]
        topts = tensor_cache.get_transformer_options(state["transformer_options"], device)

        patches = topts.get("patches", {})
        blocks_replace = topts.get("patches_replace", {}).get("dit", {})
        topts["total_blocks"] = len(model.transformer_blocks)
        topts["block_type"] = "single"

        for i in range(start, end):
            block = model.transformer_blocks[i]
            topts["block_index"] = i
            ctx = cache.layer(i, device, write=not cached) if isinstance(cache, PrefixCache) else contextlib.nullcontext()
            with ctx:
                if cache is not None:
                    if not cached:
                        prefix_attn = block_causal_attention(segments[:-1], topts, cache, i, prefix_states.shape[1])
                        prefix_states = block(prefix_states, mod, prefix_pe, prefix_attn, prefix_states.shape[1], topts)
                    prefix_k, prefix_v = cache.take(i, device, dtype, B).unbind(1)
                    attn_fn = prefix_cached_attention(prefix_k, prefix_v, topts)
                else:
                    attn_fn = block_causal_attention(segments, topts, None, i, prefix_len)

                if ("single_block", i) in blocks_replace:
                    def block_wrap(args, _blk=block, _afn=attn_fn):
                        return {"img": _blk(args["img"], mod, args["pe"], _afn, prefix_len, args["transformer_options"])}
                    block_args = {
                        "img": hidden_states,
                        "vec": temb,
                        "pe": pe,
                        "mod": mod,
                        "attn_fn": attn_fn,
                        "prefix_len": prefix_len,
                        "transformer_options": topts,
                    }
                    hidden_states = blocks_replace[("single_block", i)](block_args, {"original_block": block_wrap})["img"]
                else:
                    hidden_states = block(hidden_states, mod, pe, attn_fn, prefix_len, topts)

                for p_fn in patches.get("single_block", []):
                    hidden_states = p_fn({"img": hidden_states, "x": x_for_patch, "block_index": i, "transformer_options": topts})["img"]

        out_state = dict(state)
        out_state["hidden_states"] = hidden_states
        out_state["prefix_states"] = prefix_states
        out_state["transformer_options"] = topts
        return out_state

    def finalize_output(self, state, device, tensor_cache):
        from comfy.ldm.qwen_image21.model import PrefixCache

        del device, tensor_cache
        model = self.model
        cache = state["prefix_cache_obj"]
        if isinstance(cache, PrefixCache) and not state["prefix_cached"] and state["prefix_cache_key"] is not None:
            cache.finish(state["prefix_cache_key"])
        hidden_states = state["hidden_states"]
        prefix_len = state["prefix_len"]
        output = model.norm_out(hidden_states[:, prefix_len:], state["temb"][:-1])
        output = model.proj_out(output)
        return output.transpose(1, 2).reshape(state["B"], model.out_channels, *state["x_spatial_shape"])


# ---- Family 6: SingleStreamDiT (Krea 2) ----


class Krea2StageAdapter(DiffusionStageAdapter):
    family = "krea2"
    dynamic_state_keys = ("combined", "tvec", "t", "freqs")
    static_state_keys = ()

    def prepare_stage_input(self, x, timestep, kwargs, device, tensor_cache):
        from comfy.ldm.flux.layers import timestep_embedding
        from comfy.ldm.modules.torus import torus_layout

        model = self.model
        context = kwargs.get("context")
        ref_latents = kwargs.get("ref_latents", None)
        transformer_options = dict(kwargs.get("transformer_options") or {})

        x = x.to(device) if x.device != device else x
        timestep = timestep.to(device) if isinstance(timestep, torch.Tensor) and timestep.device != device else timestep
        context = context.to(device) if isinstance(context, torch.Tensor) and context.device != device else context
        if ref_latents is not None:
            ref_latents = [r.to(device) if r.device != device else r for r in ref_latents]

        temporal = x.ndim == 5
        b5 = t5 = None
        if temporal:
            b5, c5, t5, h5, w5 = x.shape
            x = x.reshape(b5 * t5, c5, h5, w5)
        bs, _, h_orig, w_orig = x.shape

        context = model._unpack_context(context)
        img, imgpos, h_, w_ = model.process_img(x)
        img_tokens = img.shape[1]
        grids = [0]
        timestep_zero_index = None
        ref_method = kwargs.get("ref_latents_method", model.default_ref_method)
        if ref_method is not None and ref_latents is not None and len(ref_latents) > 0:
            ref_tokens = []
            ref_pos = []
            ref_num_tokens = []
            for index, ref in enumerate(ref_latents, 1):
                if ref.ndim == 5:
                    rb, rc, rt, rh5, rw5 = ref.shape
                    ref = ref.reshape(rb * rt, rc, rh5, rw5)
                ref = comfy.utils.repeat_to_batch_size(ref, bs)
                kontext, kontext_ids, ref_h, ref_w = model.process_img(ref, index=index)
                if (ref_h, ref_w) == (h_, w_):
                    grids.append(img_tokens + sum(ref_num_tokens))
                ref_tokens.append(kontext)
                ref_pos.append(kontext_ids)
                ref_num_tokens.append(kontext.shape[1])
            img = torch.cat([img] + ref_tokens, dim=1)
            imgpos = torch.cat([imgpos] + ref_pos, dim=1)
            if ref_method == "index_timestep_zero":
                timestep_zero_index = img_tokens
            transformer_options["reference_image_num_tokens"] = ref_num_tokens

        img = model.first(img)
        t = model.tmlp(timestep_embedding(timestep, model.tdim).unsqueeze(1).to(img.dtype))
        tvec = model.tproj(t)
        if timestep_zero_index is not None:
            t0 = model.tmlp(timestep_embedding(torch.zeros_like(timestep), model.tdim).unsqueeze(1).to(img.dtype))
            tvec = torch.cat((tvec, model.tproj(t0)), dim=0)

        context = model.txtfusion(context, mask=None, transformer_options=transformer_options)
        context = model.txtmlp(context)

        txtlen = context.shape[1]
        txtpos = torch.zeros(bs, txtlen, 3, device=device, dtype=torch.float32)

        patches = transformer_options.get("patches", {})
        if "post_input" in patches:
            for p_fn in patches["post_input"]:
                out = p_fn({"img": img, "txt": context, "img_ids": imgpos, "txt_ids": txtpos, "transformer_options": transformer_options})
                img, context = out["img"], out["txt"]
                imgpos, txtpos = out["img_ids"], out["txt_ids"]

        combined = torch.cat((context, img), dim=1)
        if timestep_zero_index is not None:
            timestep_zero_index += txtlen

        pos = torch.cat((txtpos, imgpos), dim=1)
        freqs = model.pe_embedder(pos)

        tiling = transformer_options.get("seamless_tiling")
        if tiling:
            transformer_options["torus"] = [
                torus_layout(
                    freqs.shape[2],
                    [(txtlen + g, 1) for g in grids],
                    [(0, txtlen)],
                    (1, h_, w_),
                    tiling,
                    freqs[0, 0, txtlen : txtlen + h_ * w_],
                )
            ]

        return {
            "combined": combined,
            "tvec": tvec,
            "t": t,
            "freqs": freqs,
            "timestep_zero_index": timestep_zero_index,
            "transformer_options": transformer_options,
            "txtlen": txtlen,
            "img_tokens": img_tokens,
            "h_": h_,
            "w_": w_,
            "h_orig": h_orig,
            "w_orig": w_orig,
            "temporal": temporal,
            "b5": b5,
            "t5": t5,
        }

    def run_blocks(self, stage_idx, state, device, tensor_cache):
        model = self.model
        start, end = self.plan.stage_ranges[stage_idx]
        combined = state["combined"]
        tvec = state["tvec"]
        freqs = state["freqs"]
        timestep_zero_index = state["timestep_zero_index"]
        topts = tensor_cache.get_transformer_options(state["transformer_options"], device)

        topts["total_blocks"] = len(model.blocks)
        topts["block_type"] = "single"
        topts["img_slice"] = [state["txtlen"], combined.shape[1]]

        for i in range(start, end):
            topts["block_index"] = i
            combined = model.blocks[i](
                combined,
                tvec,
                freqs,
                None,
                timestep_zero_index=timestep_zero_index,
                transformer_options=topts,
            )

        out_state = dict(state)
        out_state["combined"] = combined
        out_state["transformer_options"] = topts
        return out_state

    def finalize_output(self, state, device, tensor_cache):
        from einops import rearrange

        del device, tensor_cache
        model = self.model
        final = model.last(state["combined"], state["t"])
        txtlen = state["txtlen"]
        out = final[:, txtlen : txtlen + state["img_tokens"], :]
        out = rearrange(
            out,
            "b (h w) (c ph pw) -> b c (h ph) (w pw)",
            h=state["h_"],
            w=state["w_"],
            ph=model.patch,
            pw=model.patch,
            c=model.channels,
        )
        out = out[:, :, : state["h_orig"], : state["w_orig"]]
        if state["temporal"]:
            out = out.reshape(state["b5"], state["t5"], model.channels, state["h_orig"], state["w_orig"]).movedim(1, 2)
        return out


# ---- Family 7: Anima / MiniTrainDIT ----


class AnimaStageAdapter(DiffusionStageAdapter):
    family = "anima"
    dynamic_state_keys = (
        "x_B_T_H_W_D",
        "t_embedding_B_T_D",
        "adaln_lora_B_T_3D",
        "crossattn_emb",
        "rope_emb_L_1_1_D",
        "extra_per_block_pos_emb",
    )
    static_state_keys = ()

    def prepare_stage_input(self, x, timestep, kwargs, device, tensor_cache):
        model = self.model
        context = kwargs.get("context")
        fps = kwargs.get("fps", None)
        padding_mask = kwargs.get("padding_mask", None)
        transformer_options = dict(kwargs.get("transformer_options") or {})

        x = x.to(device) if x.device != device else x
        timestep = timestep.to(device) if isinstance(timestep, torch.Tensor) and timestep.device != device else timestep
        context = context.to(device) if isinstance(context, torch.Tensor) and context.device != device else context

        t5xxl_ids = kwargs.get("t5xxl_ids", None)
        if t5xxl_ids is not None and hasattr(model, "preprocess_text_embeds"):
            t5xxl_ids = t5xxl_ids.to(device) if t5xxl_ids.device != device else t5xxl_ids
            t5xxl_weights = kwargs.get("t5xxl_weights", None)
            if t5xxl_weights is not None and t5xxl_weights.device != device:
                t5xxl_weights = t5xxl_weights.to(device)
            context = model.preprocess_text_embeds(context, t5xxl_ids, t5xxl_weights=t5xxl_weights)

        orig_shape = list(x.shape)
        x_padded = comfy.ldm.common_dit.pad_to_patch_size(
            x, (model.patch_temporal, model.patch_spatial, model.patch_spatial)
        )
        x_B_T_H_W_D, rope_emb_L_1_1_D, extra_pos_emb = model.prepare_embedded_sequence(
            x_padded, fps=fps, padding_mask=padding_mask
        )

        timesteps_B_T = timestep.unsqueeze(1) if timestep.ndim == 1 else timestep
        t_embedding_B_T_D, adaln_lora_B_T_3D = model.t_embedder[1](
            model.t_embedder[0](timesteps_B_T).to(x_B_T_H_W_D.dtype)
        )
        t_embedding_B_T_D = model.t_embedding_norm(t_embedding_B_T_D)

        patches = transformer_options.get("patches", {})
        if "post_input" in patches:
            transformer_options["model_patch_data"] = {}
            for p_fn in patches["post_input"]:
                out = p_fn({"img": x_B_T_H_W_D, "x": x_padded, "transformer_options": transformer_options})
                x_B_T_H_W_D = out["img"]

        rope_4d = rope_emb_L_1_1_D.unsqueeze(1).unsqueeze(0) if rope_emb_L_1_1_D is not None else None
        if x_B_T_H_W_D.dtype == torch.float16:
            x_B_T_H_W_D = x_B_T_H_W_D.float()

        return {
            "x_B_T_H_W_D": x_B_T_H_W_D,
            "t_embedding_B_T_D": t_embedding_B_T_D,
            "adaln_lora_B_T_3D": adaln_lora_B_T_3D,
            "crossattn_emb": context,
            "crossattn_dtype": context.dtype,
            "rope_emb_L_1_1_D": rope_4d,
            "extra_per_block_pos_emb": extra_pos_emb,
            "transformer_options": transformer_options,
            "orig_shape": orig_shape,
        }

    def run_blocks(self, stage_idx, state, device, tensor_cache):
        model = self.model
        start, end = self.plan.stage_ranges[stage_idx]
        x_B_T_H_W_D = state["x_B_T_H_W_D"]
        t_embedding_B_T_D = state["t_embedding_B_T_D"]
        adaln_lora_B_T_3D = state["adaln_lora_B_T_3D"]
        crossattn_emb = state["crossattn_emb"]
        rope_emb = state["rope_emb_L_1_1_D"]
        extra_pos_emb = state["extra_per_block_pos_emb"]
        topts = tensor_cache.get_transformer_options(state["transformer_options"], device)

        for block_index in range(start, end):
            topts["block_index"] = block_index
            x_B_T_H_W_D = model.blocks[block_index](
                x_B_T_H_W_D,
                t_embedding_B_T_D,
                crossattn_emb,
                rope_emb_L_1_1_D=rope_emb,
                adaln_lora_B_T_3D=adaln_lora_B_T_3D,
                extra_per_block_pos_emb=extra_pos_emb,
                transformer_options=topts,
            )

        out_state = dict(state)
        out_state["x_B_T_H_W_D"] = x_B_T_H_W_D
        out_state["transformer_options"] = topts
        return out_state

    def finalize_output(self, state, device, tensor_cache):
        del device, tensor_cache
        model = self.model
        orig_shape = state["orig_shape"]
        x_out = model.final_layer(
            state["x_B_T_H_W_D"].to(state["crossattn_dtype"]),
            state["t_embedding_B_T_D"],
            adaln_lora_B_T_3D=state["adaln_lora_B_T_3D"],
        )
        return model.unpatchify(x_out)[:, :, : orig_shape[-3], : orig_shape[-2], : orig_shape[-1]]


# ---- Family 8: WanModel (+ VACE / S2V / Humo / Camera / SCAIL) ----


class WanStageAdapter(DiffusionStageAdapter):
    family = "wan"
    dynamic_state_keys = (
        "x",
        "e0",
        "e",
        "c",
        "x_orig",
        "x_for_patch",
        "context",
        "context_vace",
        "audio_emb",
        "audio_emb_global",
        "audio",
        "freqs",
    )
    static_state_keys = ("vace_strength",)

    def prepare_stage_input(self, x, timestep, kwargs, device, tensor_cache):
        from comfy.ldm.wan.model import sinusoidal_embedding_1d

        model = self.model
        context = kwargs.get("context")
        clip_fea = kwargs.get("clip_fea", None)
        time_dim_concat = kwargs.get("time_dim_concat", None)
        transformer_options = dict(kwargs.get("transformer_options") or {})

        x = x.to(device) if x.device != device else x
        timestep = timestep.to(device) if isinstance(timestep, torch.Tensor) and timestep.device != device else timestep
        context = context.to(device) if isinstance(context, torch.Tensor) and context.device != device else context
        if clip_fea is not None and clip_fea.device != device:
            clip_fea = clip_fea.to(device)

        is_vace = hasattr(model, "vace_blocks") and hasattr(model, "vace_layers_mapping")
        is_s2v = hasattr(model, "audio_injector") and hasattr(model, "casual_audio_encoder")
        is_humo = hasattr(model, "audio_proj")
        is_camera = hasattr(model, "control_adapter")
        is_scail = hasattr(model, "patch_embedding_pose")

        bs, _, orig_t, orig_h, orig_w = x.shape
        x = comfy.ldm.common_dit.pad_to_patch_size(x, model.patch_size)
        t_len = orig_t
        if time_dim_concat is not None:
            time_dim_concat = comfy.ldm.common_dit.pad_to_patch_size(time_dim_concat.to(device), model.patch_size)
            x = torch.cat([x, time_dim_concat], dim=2)
            t_len = x.shape[2]

        pose_latents = kwargs.get("pose_latents", None)
        ref_mask_latents = kwargs.get("ref_mask_latents", None)
        sam_latents = kwargs.get("sam_latents", None)
        reference_latent = kwargs.get("reference_latent", None)
        ref_mask_flag = kwargs.get("ref_mask_flag", None)

        if is_scail:
            if pose_latents is not None:
                pose_latents = comfy.ldm.common_dit.pad_to_patch_size(pose_latents.to(device), model.patch_size)
            if ref_mask_latents is not None:
                ref_mask_latents = comfy.ldm.common_dit.pad_to_patch_size(ref_mask_latents.to(device), model.patch_size)
            if sam_latents is not None:
                sam_latents = comfy.ldm.common_dit.pad_to_patch_size(sam_latents.to(device), model.patch_size)
            if reference_latent is not None:
                reference_latent = comfy.ldm.common_dit.pad_to_patch_size(reference_latent.to(device), model.patch_size)
                t_len += reference_latent.shape[2]
            freqs = model.rope_encode(
                t_len,
                orig_h,
                orig_w,
                device=device,
                dtype=x.dtype,
                transformer_options=transformer_options,
                pose_latents=pose_latents,
                reference_latent=reference_latent,
                ref_mask_flag=ref_mask_flag,
            )
        else:
            if getattr(model, "ref_conv", None) is not None and reference_latent is not None:
                t_len += 1
            freqs = model.rope_encode(t_len, orig_h, orig_w, device=device, dtype=x.dtype, transformer_options=transformer_options)

        context_latents = kwargs.get("context_latents", None)
        if context_latents is not None and not is_scail:
            context_latents = [comfy.ldm.common_dit.pad_to_patch_size(lat.to(device), model.patch_size) for lat in context_latents]
            for i, lat in enumerate(context_latents):
                freqs = torch.cat(
                    [
                        freqs,
                        model.rope_encode(
                            lat.shape[-3],
                            lat.shape[-2],
                            lat.shape[-1],
                            device=device,
                            dtype=x.dtype,
                            transformer_options=transformer_options,
                            source_id=i + 1,
                        ),
                    ],
                    dim=1,
                )

        # Variant-specific prelude
        x_input = x
        img_offset = 0
        main_len = None
        full_ref_len = 0
        scail_pose_seq_len = 0
        scail_ref_t = 0
        context_img_len = None
        c_list = None
        x_orig = None
        vace_strength = kwargs.get("vace_strength", None)
        context_vace = None
        audio_emb = None
        audio_emb_global = None
        seq_len = None
        audio = None

        if is_vace:
            x = model.patch_embedding(x.float()).to(x.dtype)
            grid_sizes = x.shape[2:]
            transformer_options["grid_sizes"] = grid_sizes
            x = x.flatten(2).transpose(1, 2)
            e = model.time_embedding(sinusoidal_embedding_1d(model.freq_dim, timestep).to(dtype=x[0].dtype))
            e0 = model.time_projection(e).unflatten(1, (6, model.dim))
            context = model.text_embedding(context)
            if clip_fea is not None:
                if model.img_emb is not None:
                    context = torch.concat([model.img_emb(clip_fea), context], dim=1)
                context_img_len = clip_fea.shape[-2]
            context_vace = context if context_img_len is None else context[:, context_img_len:]
            vace_context = kwargs.get("vace_context", None)
            if vace_context is not None:
                vace_context = vace_context.to(device)
                v_orig_shape = list(vace_context.shape)
                vace_flat = vace_context.movedim(0, 1).reshape([-1] + v_orig_shape[2:])
                c = model.vace_patch_embedding(vace_flat.float()).to(vace_context.dtype)
                c = c.flatten(2).transpose(1, 2)
                c_list = list(c.split(v_orig_shape[0], dim=0))
                x_orig = x

        elif is_s2v:
            audio_embed = kwargs.get("audio_embed", None)
            if audio_embed is not None:
                num_embeds = x.shape[-3] * 4
                audio_emb_global, audio_emb = model.casual_audio_encoder(audio_embed.to(device)[:, :, :, :num_embeds])
            bs_s, _, time_s, _, _ = x.shape
            x = model.patch_embedding(x.float()).to(x.dtype)
            control_video = kwargs.get("control_video", None)
            if control_video is not None:
                x = x + model.cond_encoder(control_video.to(device))
            t_cur = timestep.unsqueeze(1).repeat(1, x.shape[2]) if timestep.ndim == 1 else timestep
            grid_sizes = x.shape[2:]
            x = x.flatten(2).transpose(1, 2)
            seq_len = x.size(1)
            cond_mask_weight = comfy.model_management.cast_to(
                model.trainable_cond_mask.weight, dtype=x.dtype, device=x.device
            ).unsqueeze(1).unsqueeze(1)
            x = x + cond_mask_weight[0]
            if reference_latent is not None:
                ref_lat = reference_latent.to(device)
                ref = model.patch_embedding(ref_lat.float()).to(x.dtype).flatten(2).transpose(1, 2)
                freqs_ref = model.rope_encode(ref_lat.shape[-3], ref_lat.shape[-2], ref_lat.shape[-1], t_start=max(30, time_s + 9), device=device, dtype=x.dtype)
                x = torch.cat([x, ref + cond_mask_weight[1]], dim=1)
                freqs = torch.cat([freqs, freqs_ref], dim=1)
                t_cur = torch.cat([t_cur, torch.zeros((t_cur.shape[0], ref_lat.shape[-3]), device=device, dtype=t_cur.dtype)], dim=1)
            reference_motion = kwargs.get("reference_motion", None)
            if reference_motion is not None:
                motion_encoded, freqs_motion = model.frame_packer(reference_motion.to(device), model)
                x = torch.cat([x, motion_encoded + cond_mask_weight[2]], dim=1)
                freqs = torch.cat([freqs, freqs_motion], dim=1)
                t_cur = torch.repeat_interleave(t_cur, 2, dim=1)
                t_cur = torch.cat([t_cur, torch.zeros((t_cur.shape[0], 3), device=device, dtype=t_cur.dtype)], dim=1)
            e = model.time_embedding(sinusoidal_embedding_1d(model.freq_dim, t_cur.flatten()).to(dtype=x[0].dtype))
            e = e.reshape(t_cur.shape[0], -1, e.shape[-1])
            e0 = model.time_projection(e).unflatten(2, (6, model.dim))
            context = model.text_embedding(context)

        elif is_humo:
            bs_h, _, time_h, _, _ = x.shape
            x = model.patch_embedding(x.float()).to(x.dtype)
            grid_sizes = x.shape[2:]
            x = x.flatten(2).transpose(1, 2)
            e = model.time_embedding(sinusoidal_embedding_1d(model.freq_dim, timestep.flatten()).to(dtype=x[0].dtype))
            e = e.reshape(timestep.shape[0], -1, e.shape[-1])
            e0 = model.time_projection(e).unflatten(2, (6, model.dim))
            if reference_latent is not None:
                ref_lat = reference_latent.to(device)
                ref = model.patch_embedding(ref_lat.float()).to(x.dtype).flatten(2).transpose(1, 2)
                freqs_ref = model.rope_encode(ref_lat.shape[-3], ref_lat.shape[-2], ref_lat.shape[-1], t_start=time_h, device=device, dtype=x.dtype)
                x = torch.cat([x, ref], dim=1)
                freqs = torch.cat([freqs, freqs_ref], dim=1)
            context = model.text_embedding(context)
            audio_embed = kwargs.get("audio_embed", None)
            if audio_embed is not None:
                audio_embed = audio_embed.to(device)
                if reference_latent is not None:
                    zero_pad = torch.zeros(audio_embed.shape[0], reference_latent.shape[-3], *audio_embed.shape[2:], device=device, dtype=audio_embed.dtype)
                    audio_embed = torch.cat([audio_embed, zero_pad], dim=1)
                audio = model.audio_proj(audio_embed).permute(0, 3, 1, 2).flatten(2).transpose(1, 2)

        elif is_scail:
            if reference_latent is not None:
                x = torch.cat((reference_latent, x), dim=2)
                scail_ref_t = reference_latent.shape[2]
                img_offset = (
                    (reference_latent.shape[2] // model.patch_size[0])
                    * (reference_latent.shape[3] // model.patch_size[1])
                    * (reference_latent.shape[4] // model.patch_size[2])
                )
            x = model.patch_embedding(x.float()).to(x.dtype)
            if ref_mask_latents is not None:
                x = x + model.patch_embedding_mask(ref_mask_latents.float()).to(x.dtype)
            grid_sizes = x.shape[2:]
            transformer_options["grid_sizes"] = grid_sizes
            x = x.flatten(2).transpose(1, 2)
            if pose_latents is not None:
                scail_x = model.patch_embedding_pose(pose_latents.float()).to(x.dtype)
                if sam_latents is not None:
                    scail_x = scail_x + model.patch_embedding_mask(sam_latents.float()).to(x.dtype)
                scail_x = scail_x.flatten(2).transpose(1, 2)
                scail_pose_seq_len = scail_x.shape[1]
                x = torch.cat([x, scail_x], dim=1)
            e = model.time_embedding(sinusoidal_embedding_1d(model.freq_dim, timestep.flatten()).to(dtype=x[0].dtype))
            e = e.reshape(timestep.shape[0], -1, e.shape[-1])
            e0 = model.time_projection(e).unflatten(2, (6, model.dim))
            context = model.text_embedding(context)
            if clip_fea is not None:
                if model.img_emb is not None:
                    context = torch.cat([model.img_emb(clip_fea), context], dim=1)
                context_img_len = clip_fea.shape[-2]

        else:
            # Standard WanModel or CameraWanModel
            x = model.patch_embedding(x.float()).to(x.dtype)
            camera_conditions = kwargs.get("camera_conditions", None)
            if is_camera and model.control_adapter is not None and camera_conditions is not None:
                x = x + model.control_adapter(camera_conditions.to(device)).to(x.dtype)
            grid_sizes = x.shape[2:]
            transformer_options["grid_sizes"] = grid_sizes
            x = x.flatten(2).transpose(1, 2)
            if is_camera:
                e = model.time_embedding(sinusoidal_embedding_1d(model.freq_dim, timestep).to(dtype=x[0].dtype))
                e0 = model.time_projection(e).unflatten(1, (6, model.dim))
            else:
                e = model.time_embedding(sinusoidal_embedding_1d(model.freq_dim, timestep.flatten()).to(dtype=x[0].dtype))
                e = e.reshape(timestep.shape[0], -1, e.shape[-1])
                e0 = model.time_projection(e).unflatten(2, (6, model.dim))
            if getattr(model, "ref_conv", None) is not None and reference_latent is not None:
                full_ref = model.ref_conv(reference_latent.to(device)).flatten(2).transpose(1, 2)
                x = torch.concat((full_ref, x), dim=1)
                img_offset = full_ref.shape[1]
                full_ref_len = full_ref.shape[1]
            main_len = x.shape[1]
            if context_latents is not None:
                for lat in context_latents:
                    cl = model.patch_embedding(lat.float().to(device)).to(x.dtype).flatten(2).transpose(1, 2)
                    x = torch.cat([x, cl], dim=1)
            context = model.text_embedding(context)
            if clip_fea is not None:
                if model.img_emb is not None:
                    context = torch.concat([model.img_emb(clip_fea), context], dim=1)
                context_img_len = clip_fea.shape[-2]

        has_double_patches = bool(transformer_options.get("patches", {}).get("double_block"))
        return {
            "x": x,
            "e": e,
            "e0": e0,
            "freqs": freqs,
            "context": context,
            "context_img_len": context_img_len,
            "context_vace": context_vace,
            "c": c_list,
            "x_orig": x_orig,
            "vace_strength": vace_strength,
            "audio_emb": audio_emb,
            "audio_emb_global": audio_emb_global,
            "seq_len": seq_len,
            "audio": audio,
            "is_vace": is_vace,
            "is_s2v": is_s2v,
            "is_humo": is_humo,
            "is_scail": is_scail,
            "grid_sizes": grid_sizes,
            "img_offset": img_offset,
            "main_len": main_len,
            "has_context_latents": context_latents is not None and not is_scail,
            "full_ref_len": full_ref_len,
            "scail_pose_seq_len": scail_pose_seq_len,
            "scail_ref_t": scail_ref_t,
            "orig_thw": (orig_t, orig_h, orig_w),
            "transformer_options": transformer_options,
            "x_for_patch": x_input if has_double_patches else None,
        }

    def run_blocks(self, stage_idx, state, device, tensor_cache):
        model = self.model
        start, end = self.plan.stage_ranges[stage_idx]
        x = state["x"]
        e = state["e"]
        e0 = state["e0"]
        freqs = state["freqs"]
        context = state["context"]
        context_img_len = state["context_img_len"]
        c_list = state["c"]
        x_orig = state["x_orig"]
        context_vace = state["context_vace"]
        vace_strength = state["vace_strength"]
        audio_emb = state["audio_emb"]
        audio_emb_global = state["audio_emb_global"]
        seq_len = state["seq_len"]
        audio = state["audio"]
        is_vace = state["is_vace"]
        is_s2v = state["is_s2v"]
        is_humo = state["is_humo"]
        img_offset = state["img_offset"]
        x_for_patch = state["x_for_patch"]
        topts = tensor_cache.get_transformer_options(state["transformer_options"], device)

        patches = topts.get("patches", {})
        blocks_replace = topts.get("patches_replace", {}).get("dit", {})
        topts["total_blocks"] = len(model.blocks)
        topts["block_type"] = "double"

        for i in range(start, end):
            block = model.blocks[i]
            topts["block_index"] = i
            if ("double_block", i) in blocks_replace:
                def block_wrap(args, _blk=block):
                    kw: dict[str, Any] = {
                        "context": args["txt"],
                        "e": args["vec"],
                        "freqs": args["pe"],
                        "transformer_options": args["transformer_options"],
                    }
                    if not is_s2v:
                        kw["context_img_len"] = context_img_len
                    if is_humo:
                        kw["audio"] = audio
                    return {"img": _blk(args["img"], **kw)}
                out = blocks_replace[("double_block", i)](
                    {"img": x, "txt": context, "vec": e0, "pe": freqs, "transformer_options": topts},
                    {"original_block": block_wrap},
                )
                x = out["img"]
            else:
                if is_humo:
                    x = block(x, e=e0, freqs=freqs, context=context, context_img_len=context_img_len, audio=audio, transformer_options=topts)
                elif is_s2v:
                    x = block(x, e=e0, freqs=freqs, context=context, transformer_options=topts)
                else:
                    x = block(x, e=e0, freqs=freqs, context=context, context_img_len=context_img_len, transformer_options=topts)

            if "double_block" in patches:
                for p_fn in patches["double_block"]:
                    out = p_fn({"img": x, "x": x_for_patch, "vec": e, "block_index": i, "img_offset": img_offset, "transformer_options": topts})
                    x = out["img"]

            if is_vace and c_list is not None:
                ii = model.vace_layers_mapping.get(i, None)
                if ii is not None:
                    for iii in range(len(c_list)):
                        c_skip, c_list[iii] = model.vace_blocks[ii](
                            c_list[iii],
                            x=x_orig,
                            e=e0,
                            freqs=freqs,
                            context=context_vace,
                            context_img_len=None,
                            transformer_options=topts,
                        )
                        x = x + c_skip * vace_strength[iii]

            if is_s2v and audio_emb is not None:
                x = model.audio_injector(x, i, audio_emb, audio_emb_global, seq_len)

        out_state = dict(state)
        out_state["x"] = x
        out_state["c"] = c_list
        out_state["transformer_options"] = topts
        return out_state

    def finalize_output(self, state, device, tensor_cache):
        del device, tensor_cache
        model = self.model
        x = model.head(state["x"], state["e"])
        if state["has_context_latents"] and state["main_len"] is not None:
            x = x[:, : state["main_len"]]
        if state["full_ref_len"] > 0:
            x = x[:, state["full_ref_len"] :]
        if state["scail_pose_seq_len"] > 0:
            x = x[:, : -state["scail_pose_seq_len"]]
        x = model.unpatchify(x, state["grid_sizes"])
        if state["is_scail"] and state["scail_ref_t"] > 0:
            x = x[:, :, state["scail_ref_t"] :]
        orig_t, orig_h, orig_w = state["orig_thw"]
        return x[:, :, :orig_t, :orig_h, :orig_w]


# ---- Family 9a & 9b: LTXAVModel and LTXVModel ----


class LTXVStageAdapter(DiffusionStageAdapter):
    family = "ltxv"
    dynamic_state_keys = (
        "x",
        "embedded_timestep",
        "context",
        "timestep",
        "prompt_timestep",
        "attention_mask",
        "pe",
        "self_attention_mask",
        "output_kwargs",
    )
    static_state_keys = ()

    def prepare_stage_input(self, x, timestep, kwargs, device, tensor_cache):
        model = self.model
        context = kwargs.get("context")
        attention_mask = kwargs.get("attention_mask", None)
        frame_rate = kwargs.get("frame_rate", 25)
        transformer_options = dict(kwargs.get("transformer_options") or {})
        keyframe_idxs = kwargs.get("keyframe_idxs", None)
        denoise_mask = kwargs.get("denoise_mask", None)

        if isinstance(x, list):
            x = [t.to(device) if t.device != device else t for t in x]
            input_dtype = x[0].dtype
            batch_size = x[0].shape[0]
        else:
            x = x.to(device) if x.device != device else x
            input_dtype = x.dtype
            batch_size = x.shape[0]

        if isinstance(timestep, (tuple, list)):
            timestep = tuple(t.to(device) if isinstance(t, torch.Tensor) and t.device != device else t for t in timestep)
        elif isinstance(timestep, torch.Tensor) and timestep.device != device:
            timestep = timestep.to(device)
        if isinstance(context, torch.Tensor) and context.device != device:
            context = context.to(device)
        if isinstance(attention_mask, torch.Tensor) and attention_mask.device != device:
            attention_mask = attention_mask.to(device)
        if isinstance(keyframe_idxs, torch.Tensor) and keyframe_idxs.device != device:
            keyframe_idxs = keyframe_idxs.to(device)
        if isinstance(denoise_mask, torch.Tensor) and denoise_mask.device != device:
            denoise_mask = denoise_mask.to(device)

        extra_kw = {
            k: v
            for k, v in kwargs.items()
            if k not in ("context", "attention_mask", "frame_rate", "transformer_options", "keyframe_idxs", "denoise_mask")
        }
        if self.family == "ltxav":
            if isinstance(timestep, (tuple, list)) and len(timestep) == 2:
                v_ts, a_ts = timestep
                extra_kw.setdefault("a_timestep", a_ts)
                timestep = v_ts
            elif "a_timestep" not in extra_kw:
                extra_kw["a_timestep"] = timestep
            elif isinstance(extra_kw["a_timestep"], torch.Tensor) and extra_kw["a_timestep"].device != device:
                extra_kw["a_timestep"] = extra_kw["a_timestep"].to(device)

        merged_args = {**transformer_options, **extra_kw}
        x_proc, pixel_coords, additional_args = model._process_input(x, keyframe_idxs, denoise_mask, **merged_args)
        merged_args.update(additional_args)

        ts_proc, embedded_timestep, prompt_timestep = model._prepare_timestep(timestep, batch_size, input_dtype, **merged_args)
        merged_args["prompt_timestep"] = prompt_timestep
        ctx_proc, attn_mask = model._prepare_context(context, batch_size, x_proc, attention_mask)
        attn_mask = model._prepare_attention_mask(attn_mask, input_dtype)
        pe = model._prepare_positional_embeddings(pixel_coords, frame_rate, input_dtype)
        self_attention_mask = model._build_guide_self_attention_mask(x_proc, transformer_options, merged_args)

        output_kwargs = {
            k: merged_args[k]
            for k in ("orig_shape", "orig_patchified_shape", "grid_mask", "ref_audio_seq_len", "av_orig_shape")
            if k in merged_args
        }
        return {
            "x": x_proc,
            "context": ctx_proc,
            "attention_mask": attn_mask,
            "timestep": ts_proc,
            "embedded_timestep": embedded_timestep,
            "pe": pe,
            "self_attention_mask": self_attention_mask,
            "prompt_timestep": prompt_timestep,
            "keyframe_idxs": keyframe_idxs,
            "output_kwargs": output_kwargs,
            "transformer_options": transformer_options,
        }

    def run_blocks(self, stage_idx, state, device, tensor_cache):
        model = self.model
        start, end = self.plan.stage_ranges[stage_idx]
        x = state["x"]
        context = state["context"]
        attention_mask = state["attention_mask"]
        timestep = state["timestep"]
        pe = state["pe"]
        self_attention_mask = state["self_attention_mask"]
        prompt_timestep = state["prompt_timestep"]
        topts = tensor_cache.get_transformer_options(state["transformer_options"], device)
        blocks_replace = topts.get("patches_replace", {}).get("dit", {})

        for i in range(start, end):
            block = model.transformer_blocks[i]
            if ("double_block", i) in blocks_replace:
                def block_wrap(args, _blk=block):
                    return {
                        "img": _blk(
                            args["img"],
                            context=args["txt"],
                            attention_mask=args["attention_mask"],
                            timestep=args["vec"],
                            pe=args["pe"],
                            transformer_options=args["transformer_options"],
                            self_attention_mask=args.get("self_attention_mask"),
                            prompt_timestep=args.get("prompt_timestep"),
                        )
                    }
                out = blocks_replace[("double_block", i)](
                    {
                        "img": x,
                        "txt": context,
                        "attention_mask": attention_mask,
                        "vec": timestep,
                        "pe": pe,
                        "transformer_options": topts,
                        "self_attention_mask": self_attention_mask,
                        "prompt_timestep": prompt_timestep,
                    },
                    {"original_block": block_wrap},
                )
                x = out["img"]
            else:
                x = block(
                    x,
                    context=context,
                    attention_mask=attention_mask,
                    timestep=timestep,
                    pe=pe,
                    transformer_options=topts,
                    self_attention_mask=self_attention_mask,
                    prompt_timestep=prompt_timestep,
                )

        out_state = dict(state)
        out_state["x"] = x
        out_state["transformer_options"] = topts
        return out_state

    def finalize_output(self, state, device, tensor_cache):
        del device, tensor_cache
        return self.model._process_output(
            state["x"],
            state["embedded_timestep"],
            state["keyframe_idxs"],
            **state["output_kwargs"],
        )


class LTXAVStageAdapter(LTXVStageAdapter):
    family = "ltxav"

    def run_blocks(self, stage_idx, state, device, tensor_cache):
        model = self.model
        start, end = self.plan.stage_ranges[stage_idx]
        vx, ax = state["x"][0], state["x"][1]
        v_context, a_context = state["context"][0], state["context"][1]
        attention_mask = state["attention_mask"]
        ts = state["timestep"]
        v_timestep, a_timestep = ts[0], ts[1]
        cross_ts = ts[2]
        if len(cross_ts) == 4:
            (
                av_ca_audio_scale_shift_timestep,
                av_ca_video_scale_shift_timestep,
                av_ca_a2v_gate_noise_timestep,
                av_ca_v2a_gate_noise_timestep,
            ) = cross_ts
        else:
            av_ca_audio_scale_shift_timestep = None
            av_ca_video_scale_shift_timestep = None
            av_ca_a2v_gate_noise_timestep = None
            av_ca_v2a_gate_noise_timestep = None
        v_prompt_timestep, a_prompt_timestep = ts[3], ts[4]
        v_pe, av_cross_video_freq_cis = state["pe"][0]
        a_pe, av_cross_audio_freq_cis = state["pe"][1]
        self_attention_mask = state["self_attention_mask"]

        topts = tensor_cache.get_transformer_options(state["transformer_options"], device)
        blocks_replace = topts.get("patches_replace", {}).get("dit", {})
        stg_self_attn_blocks = topts.get("stg_self_attn_blocks", ())

        for i in range(start, end):
            block = model.transformer_blocks[i]
            block_topts = {**topts, "stg_skip_self_attn": True} if i in stg_self_attn_blocks else topts
            if ("double_block", i) in blocks_replace:
                def block_wrap(args, _blk=block):
                    return {
                        "img": _blk(
                            args["img"],
                            v_context=args["v_context"],
                            a_context=args["a_context"],
                            attention_mask=args["attention_mask"],
                            v_timestep=args["v_timestep"],
                            a_timestep=args["a_timestep"],
                            v_pe=args["v_pe"],
                            a_pe=args["a_pe"],
                            v_cross_pe=args["v_cross_pe"],
                            a_cross_pe=args["a_cross_pe"],
                            v_cross_scale_shift_timestep=args["v_cross_scale_shift_timestep"],
                            a_cross_scale_shift_timestep=args["a_cross_scale_shift_timestep"],
                            v_cross_gate_timestep=args["v_cross_gate_timestep"],
                            a_cross_gate_timestep=args["a_cross_gate_timestep"],
                            transformer_options=args["transformer_options"],
                            self_attention_mask=args.get("self_attention_mask"),
                            v_prompt_timestep=args.get("v_prompt_timestep"),
                            a_prompt_timestep=args.get("a_prompt_timestep"),
                        )
                    }
                out = blocks_replace[("double_block", i)](
                    {
                        "img": (vx, ax),
                        "v_context": v_context,
                        "a_context": a_context,
                        "attention_mask": attention_mask,
                        "v_timestep": v_timestep,
                        "a_timestep": a_timestep,
                        "v_pe": v_pe,
                        "a_pe": a_pe,
                        "v_cross_pe": av_cross_video_freq_cis,
                        "a_cross_pe": av_cross_audio_freq_cis,
                        "v_cross_scale_shift_timestep": av_ca_video_scale_shift_timestep,
                        "a_cross_scale_shift_timestep": av_ca_audio_scale_shift_timestep,
                        "v_cross_gate_timestep": av_ca_a2v_gate_noise_timestep,
                        "a_cross_gate_timestep": av_ca_v2a_gate_noise_timestep,
                        "transformer_options": block_topts,
                        "self_attention_mask": self_attention_mask,
                        "v_prompt_timestep": v_prompt_timestep,
                        "a_prompt_timestep": a_prompt_timestep,
                    },
                    {"original_block": block_wrap},
                )
                vx, ax = out["img"]
            else:
                vx, ax = block(
                    (vx, ax),
                    v_context=v_context,
                    a_context=a_context,
                    attention_mask=attention_mask,
                    v_timestep=v_timestep,
                    a_timestep=a_timestep,
                    v_pe=v_pe,
                    a_pe=a_pe,
                    v_cross_pe=av_cross_video_freq_cis,
                    a_cross_pe=av_cross_audio_freq_cis,
                    v_cross_scale_shift_timestep=av_ca_video_scale_shift_timestep,
                    a_cross_scale_shift_timestep=av_ca_audio_scale_shift_timestep,
                    v_cross_gate_timestep=av_ca_a2v_gate_noise_timestep,
                    a_cross_gate_timestep=av_ca_v2a_gate_noise_timestep,
                    transformer_options=block_topts,
                    self_attention_mask=self_attention_mask,
                    v_prompt_timestep=v_prompt_timestep,
                    a_prompt_timestep=a_prompt_timestep,
                )

        out_state = dict(state)
        out_state["x"] = [vx, ax]
        out_state["transformer_options"] = topts
        return out_state


# ---- Family 10: UNetModel (SDXL / SD1.5 / SD2) ----


def _unet_apply_control_device_safe(h: torch.Tensor, control: dict[str, Any] | None, name: str) -> torch.Tensor:
    if control is not None and name in control and len(control[name]) > 0:
        ctrl = control[name].pop()
        if ctrl is not None:
            if isinstance(ctrl, torch.Tensor) and ctrl.device != h.device:
                ctrl = ctrl.to(h.device, non_blocking=(h.device.type == "cuda"))
            try:
                h = h + ctrl
            except Exception:
                logger.warning("UNet PP: control could not be applied %s %s", h.shape, getattr(ctrl, "shape", None))
    return h


class UNetStageAdapter(DiffusionStageAdapter):
    """Sequential UNet PP adapter with direct async P2P skip transfers and microbatch isolation."""

    family = "unet"
    dynamic_state_keys = ("h", "emb", "x_for_mid", "y_for_mid", "ts_for_mid")
    static_state_keys = ("context", "time_context", "image_only_indicator")

    def prepare_stage_input(self, x, timestep, kwargs, device, tensor_cache):
        from comfy.ldm.modules.diffusionmodules.util import timestep_embedding

        model = self.model
        context = kwargs.get("context", None)
        y = kwargs.get("y", None)
        control = kwargs.get("control", None)
        # Always shallow-copy transformer_options per microbatch so transformer_index & block never race!
        transformer_options = dict(kwargs.get("transformer_options") or {})
        transformer_options["original_shape"] = list(x.shape)
        transformer_options["transformer_index"] = 0
        transformer_patches = transformer_options.get("patches", {})

        num_video_frames = kwargs.get("num_video_frames", model.default_num_video_frames)
        image_only_indicator = kwargs.get("image_only_indicator", None)
        time_context = kwargs.get("time_context", None)

        x = x.to(device) if x.device != device else x
        timestep = timestep.to(device) if isinstance(timestep, torch.Tensor) and timestep.device != device else timestep
        if context is not None and context.device != device:
            context = context.to(device)
        if y is not None and y.device != device:
            y = y.to(device)
        if time_context is not None and time_context.device != device:
            time_context = time_context.to(device)
        if image_only_indicator is not None and image_only_indicator.device != device:
            image_only_indicator = image_only_indicator.to(device)

        assert (y is not None) == (
            model.num_classes is not None
        ), "must specify y if and only if the model is class-conditional"

        t_emb = timestep_embedding(timestep, model.model_channels, repeat_only=False).to(x.dtype)
        emb = model.time_embed(t_emb)
        if "emb_patch" in transformer_patches:
            for p_fn in transformer_patches["emb_patch"]:
                emb = p_fn(emb, model.model_channels, transformer_options)
        if model.num_classes is not None:
            assert y.shape[0] == x.shape[0]
            emb = emb + model.label_emb(y)

        # Shallow-copy control lists per microbatch because apply_control pops from them.
        ctrl_copy = None
        if control is not None:
            ctrl_copy = {k: list(v) if isinstance(v, (list, tuple)) else v for k, v in control.items()}

        has_mid_patch = "middle_block_after_patch" in transformer_patches
        return {
            "h": x,
            "emb": emb,
            "context": context,
            "control": ctrl_copy,
            "transformer_options": transformer_options,
            "time_context": time_context,
            "num_video_frames": num_video_frames,
            "image_only_indicator": image_only_indicator,
            "x_dtype": x.dtype,
            "skip_slots": {},
            "skip_shapes": {},
            "x_for_mid": x if has_mid_patch else None,
            "y_for_mid": y if has_mid_patch else None,
            "ts_for_mid": timestep if has_mid_patch else None,
        }

    def run_blocks(self, stage_idx, state, device, tensor_cache):
        from comfy.ldm.modules.diffusionmodules.openaimodel import forward_timestep_embed

        model = self.model
        plan = self.plan
        start, end = plan.stage_ranges[stage_idx]
        n_in = plan.unet_num_input_blocks
        has_mid = plan.unet_has_middle_block
        n_out = plan.unet_num_output_blocks
        out_offset = n_in + (1 if has_mid else 0)

        h = state["h"]
        emb = state["emb"]
        context = state["context"]
        control = state["control"]
        time_context = state["time_context"]
        num_video_frames = state["num_video_frames"]
        image_only_indicator = state["image_only_indicator"]
        skip_slots: dict[int, tuple[torch.Tensor, Any]] = state["skip_slots"]
        skip_shapes: dict[int, tuple[int, ...]] = state["skip_shapes"]
        p2p_stream = state.get("_p2p_stream", None)

        topts = tensor_cache.get_transformer_options(state["transformer_options"], device)
        transformer_patches = topts.get("patches", {})
        is_cuda_dev = _cuda_ready(device)

        for idx in range(start, end):
            if idx < n_in:
                topts["block"] = ("input", idx)
                h = forward_timestep_embed(
                    model.input_blocks[idx],
                    h,
                    emb,
                    context,
                    topts,
                    time_context=time_context,
                    num_video_frames=num_video_frames,
                    image_only_indicator=image_only_indicator,
                )
                h = _unet_apply_control_device_safe(h, control, "input")
                if "input_block_patch" in transformer_patches:
                    for p_fn in transformer_patches["input_block_patch"]:
                        h = p_fn(h, topts)

                skip_shapes[idx] = tuple(h.shape)
                mirror_out_j = n_in - 1 - idx
                if 0 <= mirror_out_j < n_out:
                    consumer_dev = plan.stage_devices[plan.stage_index_for(out_offset + mirror_out_j)]
                else:
                    consumer_dev = device

                # Immediate async P2P copy of skip h directly to mirror output_block's device.
                if consumer_dev == device:
                    skip_slots[idx] = (h, None)
                elif is_cuda_dev and p2p_stream is not None and not torch.compiler.is_compiling():
                    done_ev = torch.cuda.Event()
                    done_ev.record(torch.cuda.current_stream(device))
                    p2p_stream.wait_event(done_ev)
                    with torch.cuda.stream(p2p_stream):
                        h_dst = h.to(consumer_dev, non_blocking=True)
                    h.record_stream(p2p_stream)
                    skip_ev = torch.cuda.Event()
                    skip_ev.record(p2p_stream)
                    skip_slots[idx] = (h_dst, skip_ev)
                else:
                    skip_slots[idx] = (h.to(consumer_dev, non_blocking=is_cuda_dev), None)

                if "input_block_patch_after_skip" in transformer_patches:
                    for p_fn in transformer_patches["input_block_patch_after_skip"]:
                        h = p_fn(h, topts)

            elif has_mid and idx == n_in:
                topts["block"] = ("middle", 0)
                if model.middle_block is not None:
                    h = forward_timestep_embed(
                        model.middle_block,
                        h,
                        emb,
                        context,
                        topts,
                        time_context=time_context,
                        num_video_frames=num_video_frames,
                        image_only_indicator=image_only_indicator,
                    )
                h = _unet_apply_control_device_safe(h, control, "middle")
                if "middle_block_after_patch" in transformer_patches:
                    for p_fn in transformer_patches["middle_block_after_patch"]:
                        out = p_fn(
                            {
                                "h": h,
                                "x": state["x_for_mid"],
                                "emb": emb,
                                "context": context,
                                "y": state["y_for_mid"],
                                "timesteps": state["ts_for_mid"],
                                "transformer_options": topts,
                            }
                        )
                        h = out["h"]

            else:
                j = idx - out_offset
                topts["block"] = ("output", j)
                src_idx = n_in - 1 - j
                hsp, skip_ev = skip_slots.pop(src_idx)
                if skip_ev is not None and is_cuda_dev:
                    cur_stream = torch.cuda.current_stream(device)
                    cur_stream.wait_event(skip_ev)
                    if hsp is not None and hsp.is_cuda:
                        hsp.record_stream(cur_stream)
                if hsp is not None and hsp.device != device:
                    hsp = hsp.to(device, non_blocking=is_cuda_dev)
                hsp = _unet_apply_control_device_safe(hsp, control, "output")
                if "output_block_patch" in transformer_patches:
                    for p_fn in transformer_patches["output_block_patch"]:
                        h, hsp = p_fn(h, hsp, topts)
                if hsp is not None:
                    h = torch.cat([h, hsp], dim=1)
                    del hsp
                output_shape = skip_shapes.get(src_idx - 1) if src_idx > 0 else None
                h = forward_timestep_embed(
                    model.output_blocks[j],
                    h,
                    emb,
                    context,
                    topts,
                    output_shape,
                    time_context=time_context,
                    num_video_frames=num_video_frames,
                    image_only_indicator=image_only_indicator,
                )

        out_state = dict(state)
        out_state["h"] = h
        out_state["transformer_options"] = topts
        return out_state

    def finalize_output(self, state, device, tensor_cache):
        del device, tensor_cache
        model = self.model
        h = state["h"].type(state["x_dtype"])
        if model.predict_codebook_ids:
            return model.id_predictor(h)
        return model.out(h)


# ---- Family 11: Ideogram4Transformer2DModel / Ideogram4Transformer ----


class Ideogram4StageAdapter(DiffusionStageAdapter):
    family = "ideogram4"
    dynamic_state_keys = ("h", "adaln_input", "freqs_cis", "attn_mask")
    static_state_keys = ()

    def prepare_stage_input(self, x, timestep, kwargs, device, tensor_cache):
        import torch.nn.functional as F
        from comfy.ldm.ideogram4.model import (
            ASSISTANT_PROMPT_TOKENS,
            IMAGE_POSITION_OFFSET,
            SEQUENCE_PADDING_INDICATOR,
            _split_half_rope_matrix,
        )
        from comfy.ldm.modules.torus import torus_layout
        from comfy.text_encoders.llama import precompute_freqs_cis

        del tensor_cache
        model = self.model
        context = kwargs.get("context", None)
        attention_mask = kwargs.get("attention_mask", None)
        ref_latents = kwargs.get("ref_latents", None)
        transformer_options = dict(kwargs.get("transformer_options") or {})

        x = x.to(device) if x.device != device else x
        timestep = timestep.to(device) if isinstance(timestep, torch.Tensor) and timestep.device != device else timestep
        if isinstance(context, torch.Tensor) and context.device != device:
            context = context.to(device)
        if isinstance(attention_mask, torch.Tensor) and attention_mask.device != device:
            attention_mask = attention_mask.to(device)
        if ref_latents is not None:
            ref_latents = [r.to(device) if isinstance(r, torch.Tensor) and r.device != device else r for r in ref_latents]

        gh, gw = x.shape[-2:]
        timesteps = 1.0 - timestep
        if not ref_latents or model.ref_latent_proj is None:
            ref_latents = None

        positions = []
        L_text = 0
        if context is not None:
            if ref_latents is not None:
                context = context[:, :-ASSISTANT_PROMPT_TOKENS]
                if attention_mask is not None:
                    attention_mask = attention_mask[:, :-ASSISTANT_PROMPT_TOKENS]
            L_text = context.shape[1]
            positions.append(torch.arange(L_text, device=device).view(-1, 1).expand(L_text, 3))

        ref_tokens = None
        if ref_latents is not None:
            ref_token_list = []
            start = L_text
            for ref in ref_latents:
                tokens, rh, rw = model._ref_to_tokens(ref)
                ref_token_list.append(tokens)
                positions.append(model._grid_position_ids(rh, rw, start, device))
                start += max(rh, rw) + 1
            ref_tokens = torch.cat(ref_token_list, dim=1)

        positions.append(model._grid_position_ids(gh, gw, IMAGE_POSITION_OFFSET, device))
        position_ids = torch.cat(positions)
        img_tokens = model._img_to_tokens(x)

        B, L_img, _ = img_tokens.shape
        t_cond = model.t_embedding(timesteps, dtype=img_tokens.dtype)
        if timesteps.dim() == 1:
            t_cond = t_cond.unsqueeze(1)
        adaln_input = F.silu(model.adaln_proj(t_cond))

        parts = []
        llm_features = context
        text_mask = attention_mask
        if llm_features is not None:
            if text_mask is None:
                parts.append(model.llm_cond_proj(model.llm_cond_norm(llm_features)))
            else:
                text_mask = text_mask.to(llm_features.dtype).unsqueeze(-1)
                parts.append(model.llm_cond_proj(model.llm_cond_norm(llm_features * text_mask)) * text_mask)
        if ref_tokens is not None:
            parts.append(model.ref_latent_proj(ref_tokens))
        parts.append(model.input_proj(img_tokens))
        h = torch.cat(parts, dim=1)
        del parts
        L_cond = h.shape[1] - L_img

        is_image = torch.zeros(h.shape[1], dtype=torch.long, device=device)
        is_image[L_cond:] = 1
        h = h + model.embed_image_indicator(is_image, out_dtype=h.dtype)
        if model.reference_latent_indicator is not None:
            is_ref = torch.zeros(h.shape[1], dtype=torch.long, device=device)
            is_ref[L_text:L_cond] = 1
            h = h + model.reference_latent_indicator(is_ref, out_dtype=h.dtype)

        freqs_cis = precompute_freqs_cis(
            model.head_dim,
            position_ids.transpose(0, 1),
            model.rope_theta,
            rope_dims=model.mrope_section,
            interleaved_mrope=True,
            device=device,
        )
        freqs_cis = _split_half_rope_matrix(freqs_cis)

        tiling = transformer_options.get("seamless_tiling")
        if tiling:
            texts = [(0, L_text)] if ref_tokens is None else []
            transformer_options["torus"] = [
                torus_layout(
                    h.shape[1],
                    [(L_cond, 1)],
                    texts,
                    (1,) + (gh, gw),
                    tiling,
                    freqs_cis[0, L_cond:, 0],
                    split_half=True,
                )
            ]

        attn_mask = None
        if text_mask is not None:
            segment_ids = torch.ones(B, h.shape[1], dtype=torch.long, device=device)
            segment_ids[:, :L_text][text_mask[..., 0] == 0] = SEQUENCE_PADDING_INDICATOR
            attn_mask = (segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)).unsqueeze(1)
            attn_mask = torch.zeros_like(attn_mask, dtype=h.dtype).masked_fill_(~attn_mask, -torch.finfo(h.dtype).max)

        return {
            "h": h,
            "adaln_input": adaln_input,
            "freqs_cis": freqs_cis,
            "attn_mask": attn_mask,
            "L_cond": L_cond,
            "gh": gh,
            "gw": gw,
            "transformer_options": transformer_options,
        }

    def run_blocks(self, stage_idx, state, device, tensor_cache):
        model = self.model
        start, end = self.plan.stage_ranges[stage_idx]
        h = state["h"]
        attn_mask = state["attn_mask"]
        freqs_cis = state["freqs_cis"]
        adaln_input = state["adaln_input"]
        topts = tensor_cache.get_transformer_options(state["transformer_options"], device)

        for i in range(start, end):
            topts["block_index"] = i
            h = model.layers[i](h, attn_mask, freqs_cis, adaln_input, transformer_options=topts)

        out_state = dict(state)
        out_state["h"] = h
        out_state["transformer_options"] = topts
        return out_state

    def finalize_output(self, state, device, tensor_cache):
        del device, tensor_cache
        model = self.model
        out = model.final_layer(state["h"][:, state["L_cond"] :], state["adaln_input"])
        return -model._tokens_to_img(out, state["gh"], state["gw"])


# ---- Family 12: MiniMaxH3ImageModel / MiniMaxH3Model ----


class MiniMaxH3StageAdapter(DiffusionStageAdapter):
    family = "minimax_h3"
    dynamic_state_keys = ("h", "t_emb", "rope_freqs", "mod_segments")
    static_state_keys = ()

    def prepare_stage_input(self, x, timestep, kwargs, device, tensor_cache):
        from comfy.ldm.minimax.model import (
            AUDIO_COND_TIMESTEP,
            SEG_TAG,
            VISUAL_COND_TIMESTEP,
            PackedLayout,
            _tag_runs,
            mask_row_values,
            rope_rotation_table,
            time_shift_sigma,
        )
        from comfy.ldm.modules.torus import torus_layout

        del tensor_cache
        model = self.model
        context = kwargs.get("context")
        payload = kwargs.get("minimax_payload") or {}
        transformer_options = dict(kwargs.get("transformer_options") or {})
        denoise_mask = kwargs.get("denoise_mask", None)
        audio_denoise_mask = kwargs.get("audio_denoise_mask", None)

        is_image = self.family == "minimax_h3_image" or type(model).__name__ == "MiniMaxH3ImageModel"
        if is_image:
            video_x = x
            audio_x = None
        else:
            video_x, audio_x = x[0], x[1]

        video_x = video_x.to(device) if video_x.device != device else video_x
        if audio_x is not None and audio_x.device != device:
            audio_x = audio_x.to(device)
        timestep = timestep.to(device) if isinstance(timestep, torch.Tensor) and timestep.device != device else timestep
        if isinstance(context, torch.Tensor) and context.device != device:
            context = context.to(device)
        if isinstance(denoise_mask, torch.Tensor) and denoise_mask.device != device:
            denoise_mask = denoise_mask.to(device)
        if isinstance(audio_denoise_mask, torch.Tensor) and audio_denoise_mask.device != device:
            audio_denoise_mask = audio_denoise_mask.to(device)

        video_dtype = video_x.dtype
        audio_dtype = audio_x.dtype if audio_x is not None else None
        orig_t, orig_h, orig_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        video_x = comfy.ldm.common_dit.pad_to_patch_size(video_x, model.patch_size)
        if video_x.shape[0] != 1:
            raise ValueError("MiniMax H3 supports batch size 1")

        dtype = context.dtype
        latent_t, lat_h, lat_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        audio_t = audio_x.shape[-1] if audio_x is not None else 0
        text_len = context.shape[1]

        layout = payload.get("layout")
        if layout is None or layout.signature != (text_len, latent_t, lat_h, lat_w, audio_t):
            layout = PackedLayout(
                text_len,
                latent_t,
                lat_h,
                lat_w,
                audio_t,
                keyframes=None if is_image else payload.get("keyframes"),
                refs=payload.get("refs"),
            )
        transformer_options["minimax_h3_layout"] = layout

        text_tags = payload.get("text_token_tags")
        mod_segments: list[tuple[int, int, Any]] = []
        shift_v = None
        shift_a = None

        if is_image:
            sigma_v = float(timestep.flatten()[0]) / 1000.0
            t = 1.0 - sigma_v
            seg_t = {"text": t, "video": t, "ref_img": max(t, VISUAL_COND_TIMESTEP)}
            unique_t = sorted({seg_t[k] for _, _, k in layout.segments})
            t_row = {v: i for i, v in enumerate(unique_t)}
            for a, b, kind in layout.segments:
                row_base = t_row[seg_t[kind]] * 3
                if kind == "text" and text_tags is not None:
                    mod_segments.extend(_tag_runs(a, b, row_base, text_tags))
                else:
                    mod_segments.append((a, b, row_base + SEG_TAG[kind]))
            va, vb, _ = layout.segments[-1]
            video_seg: tuple[int, int, Any] = (va, vb, t_row[t])
            audio_seg: tuple[int, int, Any] | None = None
        else:
            shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", model.sigma_shift_video))
            shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", model.sigma_shift_audio))
            sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
            t_v = float(1.0 - sigma_v)
            t_a = float(1.0 - time_shift_sigma(sigma_v, shift_v, shift_a))

            vis_aug = float(payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP))
            aud_aug = float(payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP))
            seg_t = {
                "text": t_v,
                "video": t_v,
                "audio": t_a,
                "cond": max(t_v, vis_aug),
                "ref_img": max(t_v, vis_aug),
                "cond_audio": max(t_a, aud_aug),
                "ref_audio": max(t_a, aud_aug),
            }

            t_pin_v = max(t_v, VISUAL_COND_TIMESTEP)
            t_pin_a = max(t_a, AUDIO_COND_TIMESTEP)
            video_rows_t = None
            audio_rows_t = None
            if denoise_mask is not None:
                m = mask_row_values(denoise_mask[0, 0].to(torch.float32), latent_t, lat_h, lat_w)
                if m is not None:
                    rows_t = (1.0 - m * sigma_v.to(m.device)).clamp(max=t_pin_v)
                    if rows_t.unique().numel() == 1:
                        seg_t["video"] = float(rows_t[0])
                    else:
                        video_rows_t = rows_t
            if audio_denoise_mask is not None:
                m = audio_denoise_mask[0, 0].to(torch.float32).reshape(-1)
                if not bool((m >= 1.0 - 1e-3).all()):
                    sigma_a = 1.0 - t_a
                    rows_t = (1.0 - m * sigma_a).clamp(max=t_pin_a)
                    if rows_t.unique().numel() == 1:
                        seg_t["audio"] = float(rows_t[0])
                    else:
                        audio_rows_t = rows_t

            unique_t = sorted(
                {t_v, t_a}
                | {seg_t[k] for _, _, k in layout.segments}
                | (set(video_rows_t.unique().tolist()) if video_rows_t is not None else set())
                | (set(audio_rows_t.unique().tolist()) if audio_rows_t is not None else set())
            )
            t_row = {v: i for i, v in enumerate(unique_t)}

            def rows_to_mod_index(rows_t, tag):
                levels = rows_t.unique()
                base = torch.tensor(
                    [t_row[v] * 3 + tag for v in levels.tolist()],
                    dtype=torch.long,
                    device=rows_t.device,
                )
                return base[torch.searchsorted(levels, rows_t)]

            for a, b, kind in layout.segments:
                row_base = t_row[seg_t[kind]] * 3
                if kind == "text" and text_tags is not None:
                    mod_segments.extend(_tag_runs(a, b, row_base, text_tags))
                elif kind == "video" and video_rows_t is not None:
                    mod_segments.append((a, b, rows_to_mod_index(video_rows_t, SEG_TAG[kind])))
                elif kind == "audio" and audio_rows_t is not None:
                    mod_segments.append((a, b, rows_to_mod_index(audio_rows_t, SEG_TAG[kind])))
                else:
                    mod_segments.append((a, b, row_base + SEG_TAG[kind]))

            va, vb, _ = next(s for s in layout.segments if s[2] == "video")
            aa, ab, _ = next(s for s in layout.segments if s[2] == "audio")
            if video_rows_t is not None:
                video_seg = (va, vb, rows_to_mod_index(video_rows_t, 0) // 3)
            else:
                video_seg = (va, vb, t_row[seg_t["video"]])
            if audio_rows_t is not None:
                audio_seg = (aa, ab, rows_to_mod_index(audio_rows_t, 0) // 3)
            else:
                audio_seg = (aa, ab, t_row[seg_t["audio"]])

        h = model._embed_and_pack(video_x, audio_x, context, layout, payload, transformer_options)
        t_emb = model._time_embedding(unique_t, device, dtype)
        angles = model.rope_freqs(layout.position_ids, device)
        rope_freqs = rope_rotation_table(angles, h.dtype)

        tiling = transformer_options.get("seamless_tiling")
        if tiling:
            _, lt_sig, lh_sig, lw_sig, _ = layout.signature
            va_t, vb_t, _ = layout.segments[-1]
            n = (vb_t - va_t) // lt_sig
            frame = layout.position_ids[va_t : va_t + n, 1:]
            grids = [(va_t, lt_sig)] + [
                (a, (b - a) // n)
                for a, b, k in layout.segments[:-1]
                if k in ("cond", "ref_img")
                and (b - a) % n == 0
                and torch.equal(layout.position_ids[a:b, 1:], frame.repeat((b - a) // n, 1))
            ]
            texts = [(a, b) for a, b, k in layout.segments if k in ("text", "audio", "cond_audio", "ref_audio")]
            frame_pe = rope_rotation_table(angles[va_t : va_t + n], torch.float32)[0, :, 0]
            transformer_options = {
                **transformer_options,
                "torus": [
                    torus_layout(
                        layout.seq_len,
                        grids,
                        texts,
                        (lt_sig, lh_sig // model.patch_size[1], lw_sig // model.patch_size[2]),
                        tiling,
                        frame_pe,
                        split_half=True,
                    )
                ],
            }

        return {
            "h": h,
            "t_emb": t_emb,
            "rope_freqs": rope_freqs,
            "mod_segments": mod_segments,
            "layout": layout,
            "is_image": is_image,
            "video_seg": video_seg,
            "audio_seg": audio_seg,
            "sigma_v": sigma_v,
            "shift_v": shift_v,
            "shift_a": shift_a,
            "latent_t": latent_t,
            "lat_h": lat_h,
            "lat_w": lat_w,
            "orig_t": orig_t,
            "orig_h": orig_h,
            "orig_w": orig_w,
            "video_dtype": video_dtype,
            "audio_dtype": audio_dtype,
            "transformer_options": transformer_options,
        }

    def run_blocks(self, stage_idx, state, device, tensor_cache):
        model = self.model
        start, end = self.plan.stage_ranges[stage_idx]
        h = state["h"]
        t_emb = state["t_emb"]
        mod_segments = state["mod_segments"]
        rope_freqs = state["rope_freqs"]
        layout = state["layout"]
        topts = tensor_cache.get_transformer_options(state["transformer_options"], device)
        blocks_replace = topts.get("patches_replace", {}).get("dit", {})

        for i in range(start, end):
            block = model.blocks[i]
            topts["block_index"] = i
            if ("double_block", i) in blocks_replace:
                def block_wrap(args, _blk=block):
                    return {
                        "img": _blk(
                            args["img"],
                            args["t_emb"],
                            args["mod_segments"],
                            args["rope_freqs"],
                            transformer_options=args["transformer_options"],
                            attention=args.get("attention"),
                        )
                    }
                h = blocks_replace[("double_block", i)](
                    {
                        "img": h,
                        "t_emb": t_emb,
                        "mod_segments": mod_segments,
                        "rope_freqs": rope_freqs,
                        "layout": layout,
                        "transformer_options": topts,
                    },
                    {"original_block": block_wrap},
                )["img"]
            else:
                h = block(h, t_emb, mod_segments, rope_freqs, transformer_options=topts)

        out_state = dict(state)
        out_state["h"] = h
        out_state["transformer_options"] = topts
        return out_state

    def finalize_output(self, state, device, tensor_cache):
        from comfy.ldm.minimax.model import pdd_grid, unpack_audio, unpatchify_video

        del tensor_cache
        model = self.model
        h = state["h"]
        t_emb = state["t_emb"]
        video_seg = state["video_seg"]
        if isinstance(video_seg[2], torch.Tensor) and video_seg[2].device != device:
            video_seg = (video_seg[0], video_seg[1], video_seg[2].to(device))
        audio_seg = state["audio_seg"]
        if audio_seg is not None and isinstance(audio_seg[2], torch.Tensor) and audio_seg[2].device != device:
            audio_seg = (audio_seg[0], audio_seg[1], audio_seg[2].to(device))

        topts = state["transformer_options"]
        sample_sigmas = topts.get("sample_sigmas")
        sigma_v = state["sigma_v"]
        if isinstance(sigma_v, torch.Tensor) and isinstance(sample_sigmas, torch.Tensor) and sigma_v.device != sample_sigmas.device:
            sigma_v = sigma_v.to(sample_sigmas.device)

        if state["is_image"]:
            (v,) = model.final_layer(h, t_emb, video_seg, None, sigma_v, sample_sigmas, (model.pdd_sigmas,))
            out = unpatchify_video(
                v,
                state["latent_t"],
                state["lat_h"] // 2,
                state["lat_w"] // 2,
                model.latents_dim,
                model.patch_size,
            )
            return -out[:, :, :, : state["orig_h"], : state["orig_w"]].to(state["video_dtype"])

        grids = (
            pdd_grid(model.final_layer.pdd_steps, state["shift_v"]),
            pdd_grid(model.final_layer.pdd_steps, state["shift_a"]),
        )
        v, a = model.final_layer(h, t_emb, video_seg, audio_seg, sigma_v, sample_sigmas, grids)
        video_out = unpatchify_video(
            v,
            state["latent_t"],
            state["lat_h"] // 2,
            state["lat_w"] // 2,
            model.latents_dim,
            model.patch_size,
        )[:, :, : state["orig_t"], : state["orig_h"], : state["orig_w"]]
        audio_out = unpack_audio(a)
        return [-video_out.to(state["video_dtype"]), -audio_out.to(state["audio_dtype"])]


# ---- Family 13: AceMusicFlashDiT ----


class AceMusicFlashStageAdapter(DiffusionStageAdapter):
    family = "ace_music_flash"
    dynamic_state_keys = ("h", "freqs")
    static_state_keys = ()

    def prepare_stage_input(self, x, timestep, kwargs, device, tensor_cache):
        from comfy.ldm.ace.music_flash import rotary_positions
        from comfy.ldm.modules.diffusionmodules.util import timestep_embedding

        del tensor_cache
        model = self.model
        context = kwargs.get("context")
        fixed = kwargs.get("fixed")
        music = kwargs.get("music")
        transformer_options = dict(kwargs.get("transformer_options") or {})

        x = x.to(device) if x.device != device else x
        timestep = timestep.to(device) if isinstance(timestep, torch.Tensor) and timestep.device != device else timestep
        if isinstance(context, torch.Tensor) and context.device != device:
            context = context.to(device)
        if isinstance(fixed, torch.Tensor) and fixed.device != device:
            fixed = fixed.to(device)
        if isinstance(music, torch.Tensor) and music.device != device:
            music = music.to(device)

        audio = x.transpose(1, 2)
        if audio.shape[1] % 2:
            tail = model.silence_latents[:, audio.shape[1] % model.silence_latents.shape[1] :][:, :1]
            if tail.device != device:
                tail = tail.to(device)
            audio = torch.cat(
                (audio, comfy.ops.cast_to_input(tail, audio, copy=False).expand(x.shape[0], -1, -1)),
                dim=1,
            )
        audio = model.proj_in(torch.cat((model.target_proj(audio), fixed), dim=-1)) + music
        time = model.t_embed.mlp(timestep_embedding(timestep, 256).to(x.dtype))
        h = torch.cat((context, time[:, None], audio), dim=1)
        audio_start = context.shape[1] + 1
        freqs = rotary_positions(h.shape[1], device)

        return {
            "h": h,
            "freqs": freqs,
            "audio_start": audio_start,
            "orig_len": int(x.shape[-1]),
            "transformer_options": transformer_options,
        }

    def run_blocks(self, stage_idx, state, device, tensor_cache):
        from comfy.ldm.modules.attention import optimized_attention

        del device, tensor_cache
        model = self.model
        start, end = self.plan.stage_ranges[stage_idx]
        h = state["h"]
        freqs = state["freqs"]
        audio_start = state["audio_start"]

        for i in range(start, end):
            layer = model.layers[i]
            reverse = i % 4 == 1
            if i >= 18:
                h = layer(h, freqs, audio_start, reverse)
            elif reverse:
                h = layer(h.flip([1]), freqs_cis=freqs, optimized_attention=optimized_attention)[0].flip([1])
            else:
                h, _ = layer(h, freqs_cis=freqs, optimized_attention=optimized_attention)

        out_state = dict(state)
        out_state["h"] = h
        return out_state

    def finalize_output(self, state, device, tensor_cache):
        del device, tensor_cache
        model = self.model
        audio_start = state["audio_start"]
        orig_len = state["orig_len"]
        return model.flow_head(
            model.proj_out(model.final_norm(state["h"][:, audio_start : audio_start + orig_len]))
        ).transpose(1, 2)


_ADAPTER_REGISTRY: dict[str, type[DiffusionStageAdapter]] = {
    "moss": MOSSStageAdapter,
    "flux": FluxStageAdapter,
    "flux3": Flux3StageAdapter,
    "qwen_image": QwenImageStageAdapter,
    "qwen_image21": QwenImage21StageAdapter,
    "krea2": Krea2StageAdapter,
    "anima": AnimaStageAdapter,
    "wan": WanStageAdapter,
    "ltxav": LTXAVStageAdapter,
    "ltxv": LTXVStageAdapter,
    "unet": UNetStageAdapter,
    "ideogram4": Ideogram4StageAdapter,
    "minimax_h3_image": MiniMaxH3StageAdapter,
    "minimax_h3": MiniMaxH3StageAdapter,
    "ace_music_flash": AceMusicFlashStageAdapter,
}


def build_stage_adapter(diffusion_model: nn.Module, plan: PPShardPlan) -> DiffusionStageAdapter:
    cls = _ADAPTER_REGISTRY.get(plan.family)
    if cls is None:
        raise ValueError(f"No DiffusionStageAdapter registered for family {plan.family!r}")
    return cls(diffusion_model, plan)


# ---------------------------------------------------------------------------
# 10. Lightweight CPU/Stage Worker Pool & PPExecutor (1F1B Engine)
# ---------------------------------------------------------------------------


class _StageWorkerPool:
    """Lightweight per-stage thread pool for CPU/non-unique-device execution (zero CUDA init)."""

    def __init__(self, num_stages: int):
        self._num_stages = int(num_stages)
        self._work_qs: list[queue.Queue] = []
        self._result_qs: list[queue.Queue] = []
        self._threads: list[threading.Thread] = []
        for idx in range(self._num_stages):
            wq: queue.Queue = queue.Queue()
            rq: queue.Queue = queue.Queue()
            self._work_qs.append(wq)
            self._result_qs.append(rq)
            t = threading.Thread(
                target=self._loop,
                args=(wq, rq),
                name=f"pp-stage-{idx}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    @staticmethod
    def _loop(wq: queue.Queue, rq: queue.Queue) -> None:
        while True:
            item = wq.get()
            if item is None:
                return
            fn, args, kwargs = item
            try:
                res = fn(*args, **kwargs)
                rq.put((res, None))
            except BaseException as exc:
                rq.put((None, exc))

    def submit_stage(self, stage_idx: int, fn: Callable, *args, **kwargs) -> None:
        self._work_qs[stage_idx].put((fn, args, kwargs))

    def get_result_stage(self, stage_idx: int) -> tuple[Any, BaseException | None]:
        return self._result_qs[stage_idx].get()

    def shutdown(self) -> None:
        for wq in self._work_qs:
            wq.put(None)
        for t in self._threads:
            t.join(timeout=5.0)


_DONE_SENTINEL = object()
_ERROR_SENTINEL = object()


def _extract_entry_device(x: Any, fallback: torch.device) -> torch.device:
    if isinstance(x, torch.Tensor):
        return x.device
    if isinstance(x, (list, tuple)) and x and isinstance(x[0], torch.Tensor):
        return x[0].device
    return fallback


def _unpack_microbatch_dict(mb: dict[str, Any]) -> tuple[Any, Any, dict[str, Any]]:
    x = mb["x"] if "x" in mb else mb["input"]
    timestep = mb.get("timestep")
    if "kwargs" in mb and isinstance(mb["kwargs"], dict):
        kw = dict(mb["kwargs"])
    elif "c" in mb and isinstance(mb["c"], dict):
        kw = dict(mb["c"])
    else:
        kw = {
            k: v
            for k, v in mb.items()
            if k not in ("x", "input", "timestep", "cond_or_uncond", "meta", "base_model")
        }
    return x, timestep, kw


def _extract_base_model(apply_fn: Any) -> Any | None:
    if apply_fn is None:
        return None
    cand = getattr(apply_fn, "__self__", apply_fn)
    if (
        hasattr(cand, "model_sampling")
        and hasattr(cand, "diffusion_model")
        and callable(getattr(cand, "get_dtype_inference", None))
    ):
        return cand
    return None


def _base_model_pre(base_model: Any, x: Any, t: Any, kw: dict[str, Any]) -> tuple[Any, Any, dict[str, Any], dict[str, Any]]:
    """Replicate ``BaseModel._apply_model`` pre-processing without dragging ``ShardedRefKV``."""
    from comfy.model_base import convert_tensor

    kw = dict(kw)
    c_concat = kw.pop("c_concat", None)
    c_crossattn = kw.pop("c_crossattn", kw.pop("context", None))
    control = kw.pop("control", None)
    transformer_options = dict(kw.pop("transformer_options", None) or {})

    sigma = t
    xc = base_model.model_sampling.calculate_input(sigma, x)
    if c_concat is not None:
        xc = torch.cat([xc] + [comfy.model_management.cast_to_device(c_concat, xc.device, xc.dtype)], dim=1)

    context = c_crossattn
    if type(base_model).__name__ == "LongCatImage":
        rope_opts = dict(transformer_options.get("rope_options", {}))
        pe_len = float(context.shape[1]) if isinstance(context, torch.Tensor) and context.ndim >= 2 else 512.0
        rope_opts.setdefault("shift_t", 1.0)
        rope_opts.setdefault("shift_y", pe_len)
        rope_opts.setdefault("shift_x", pe_len)
        transformer_options["rope_options"] = rope_opts

    dtype = base_model.get_dtype_inference()
    xc = xc.to(dtype)
    device = xc.device
    t_proc = base_model.model_sampling.timestep(t).float()
    if context is not None:
        context = comfy.model_management.cast_to_device(context, device, dtype)

    extra_conds: dict[str, Any] = {}
    for o, extra in kw.items():
        if hasattr(extra, "dtype"):
            extra = convert_tensor(extra, dtype, device)
        elif isinstance(extra, list):
            extra = [convert_tensor(ext, dtype, device) for ext in extra]
        extra_conds[o] = extra

    t_proc = base_model.process_timestep(t_proc, x=x, **extra_conds)
    if "latent_shapes" in extra_conds:
        xc = comfy.utils.unpack_latents(xc, extra_conds.pop("latent_shapes"))

    patcher = getattr(base_model, "current_patcher", None)
    transformer_options["prefetch_dynamic_vbars"] = bool(patcher is not None and patcher.is_dynamic())

    dm_kwargs = {
        "context": context,
        "control": control,
        "transformer_options": transformer_options,
        **extra_conds,
    }
    post_meta = {"sigma": sigma, "orig_x": x}
    return xc, t_proc, dm_kwargs, post_meta


def _base_model_post(base_model: Any, model_output: Any, post_meta: dict[str, Any]) -> torch.Tensor:
    if not torch.is_tensor(model_output) and len(model_output) > 1:
        model_output, _ = comfy.utils.pack_latents(model_output)
    return base_model.model_sampling.calculate_denoised(
        post_meta["sigma"], model_output.float(), post_meta["orig_x"]
    )


class PPExecutor:
    """1F1B Pipeline Parallelism executor with zero-host-sync CUDA event handoffs."""

    def __init__(
        self,
        plan: PPShardPlan,
        adapter: DiffusionStageAdapter,
        *,
        queue_maxsize: int = 2,
    ):
        self.plan = plan
        self.adapter = adapter
        self.queue_maxsize = max(1, int(queue_maxsize))
        self.tensor_cache = DeviceTensorCache()
        self.compiled_stages: dict[int, Callable[[dict[str, Any]], dict[str, Any]]] = {}
        self.thread_pool: Any = None
        self._owns_pool: bool = False
        self._uses_multigpu_pool: bool = False
        self.p2p_streams: dict[int, Any] = {}
        self._pool_lock = threading.Lock()
        self._exec_lock = threading.Lock()
        self._instance_id: int = next(_PP_EXECUTOR_ID_COUNTER)
        self._session_gen: int = 0

        num_stages = len(plan.stage_devices)
        self.stages: list[PipelineStageModule] = []
        for k in range(num_stages):
            dev_k = plan.stage_devices[k]
            rng_k = plan.stage_ranges[k]

            def _make_stage_fn(stage_idx: int, stage_dev: torch.device):
                def _run(state: dict[str, Any]) -> dict[str, Any]:
                    return self.adapter.run_blocks(stage_idx, state, stage_dev, self.tensor_cache)
                return _run

            self.stages.append(
                PipelineStageModule(
                    stage_idx=k,
                    device=dev_k,
                    stage_range=rng_k,
                    stage_fn=_make_stage_fn(k, dev_k),
                    family=plan.family,
                    is_first=(k == 0),
                    is_last=(k == num_stages - 1),
                )
            )

    def claim_session(self, patcher: Any) -> int:
        """Transfer active session ownership of this shared executor to *patcher*."""
        with self._pool_lock:
            self._session_gen += 1
            gen = self._session_gen
        if patcher is not None:
            tokens = getattr(patcher, "_pp_session_tokens", None)
            if not isinstance(tokens, dict):
                tokens = {}
                try:
                    patcher._pp_session_tokens = tokens
                except Exception:
                    pass
            if isinstance(tokens, dict):
                tokens[self._instance_id] = gen
        return gen

    def is_session_owner(self, patcher: Any) -> bool:
        """Return True iff *patcher* owns the currently active session of this executor."""
        with self._pool_lock:
            cur_gen = self._session_gen
        if cur_gen == 0:
            return True
        if patcher is None:
            return False
        tokens = getattr(patcher, "_pp_session_tokens", None)
        if not isinstance(tokens, dict):
            return False
        return tokens.get(self._instance_id) == cur_gen

    def start_pool(self, existing_pool: Any = None) -> None:
        """Start (or attach) persistent per-stage worker threads and CUDA P2P streams (idempotent)."""
        with self._pool_lock:
            devices = self.plan.stage_devices
            k = len(devices)
            all_distinct_cuda = (
                k >= 1
                and len(set(devices)) == k
                and all(_cuda_ready(d) for d in devices)
            )

            if self.thread_pool is not None:
                if existing_pool is None or existing_pool is self.thread_pool:
                    return
                if self._owns_pool:
                    self.thread_pool.shutdown()
                self.thread_pool = None
                self._owns_pool = False

            if all_distinct_cuda:
                if (
                    existing_pool is not None
                    and hasattr(existing_pool, "submit")
                    and hasattr(existing_pool, "get_result")
                    and hasattr(existing_pool, "devices")
                    and all(d in existing_pool.devices for d in devices)
                ):
                    self.thread_pool = existing_pool
                    self._owns_pool = False
                    self._uses_multigpu_pool = True
                else:
                    self.thread_pool = comfy.multigpu.MultiGPUThreadPool(list(devices))
                    self._owns_pool = True
                    self._uses_multigpu_pool = True

                self.p2p_streams = {
                    idx: torch.cuda.Stream(device=dev)
                    for idx, dev in enumerate(devices)
                }
            else:
                # Lightweight CPU/test worker threads — never calls torch.cuda.set_device!
                self.thread_pool = _StageWorkerPool(k)
                self._owns_pool = True
                self._uses_multigpu_pool = False
                self.p2p_streams = {idx: None for idx in range(k)}

    def stop_pool(self) -> None:
        """Stop owned worker threads and release P2P stream / tensor cache state (idempotent)."""
        with self._pool_lock:
            if self.thread_pool is not None and self._owns_pool:
                try:
                    self.thread_pool.shutdown()
                except Exception as exc:
                    logger.debug("PPExecutor: error shutting down thread pool: %s", exc)
            self.thread_pool = None
            self._owns_pool = False
            self._uses_multigpu_pool = False
            self.p2p_streams.clear()
            self.tensor_cache.clear()

    def set_compiled_stage(self, stage_idx: int, compiled_fn: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        idx = int(stage_idx)
        if not (0 <= idx < len(self.stages)):
            raise IndexError(f"stage_idx {idx} out of range [0, {len(self.stages)})")
        self.compiled_stages[idx] = compiled_fn

    def clear_compiled_stages(self) -> None:
        self.compiled_stages.clear()

    def _submit_stage(self, stage_idx: int, fn: Callable, *args, **kwargs) -> None:
        if self._uses_multigpu_pool:
            self.thread_pool.submit(self.plan.stage_devices[stage_idx], fn, *args, **kwargs)
        else:
            self.thread_pool.submit_stage(stage_idx, fn, *args, **kwargs)

    def _get_result_stage(self, stage_idx: int) -> tuple[Any, BaseException | None]:
        if self._uses_multigpu_pool:
            return self.thread_pool.get_result(self.plan.stage_devices[stage_idx])
        return self.thread_pool.get_result_stage(stage_idx)

    def run_microbatches(
        self,
        microbatches: list[dict[str, Any]],
        *,
        apply_fn: Callable | None = None,
    ) -> list[Any]:
        """Execute *microbatches* through the K stages in 1F1B overlap (K submits/step).

        Returns outputs ordered by microbatch index ``0..M-1`` on each microbatch's entry device.
        """
        num_mb = len(microbatches)
        if num_mb == 0:
            return []

        base_model = _extract_base_model(apply_fn)
        if apply_fn is not None and base_model is None:
            # Custom non-BaseModel wrapper callable (e.g., model_function_wrapper or test hook).
            return [apply_fn(mb) for mb in microbatches]

        if self.thread_pool is None:
            self.start_pool()

        # Prepare raw microbatch tuples (and optional BaseModel pre/post metadata).
        prepared_inputs: list[tuple[int, Any, Any, dict[str, Any], torch.device]] = []
        post_metas: list[dict[str, Any] | None] = [None] * num_mb
        default_entry = self.plan.stage_devices[0]
        for m_idx, mb in enumerate(microbatches):
            x_raw, t_raw, kw_raw = _unpack_microbatch_dict(mb)
            entry_dev = _extract_entry_device(x_raw, default_entry)
            if base_model is not None:
                xc, t_proc, dm_kw, pmeta = _base_model_pre(base_model, x_raw, t_raw, kw_raw)
                post_metas[m_idx] = pmeta
                if dm_kw.get("control") is not None:
                    dm_kw["control"] = scatter_control_residuals(dm_kw["control"], self.plan)
                prepared_inputs.append((m_idx, xc, t_proc, dm_kw, entry_dev))
            else:
                if kw_raw.get("control") is not None:
                    kw_raw["control"] = scatter_control_residuals(kw_raw["control"], self.plan)
                prepared_inputs.append((m_idx, x_raw, t_raw, kw_raw, entry_dev))

        caller_inference = torch.is_inference_mode_enabled()
        caller_grad = torch.is_grad_enabled()

        with self._exec_lock:
            k_stages = len(self.plan.stage_devices)
            stage_qs: list[queue.Queue] = [queue.Queue(maxsize=self.queue_maxsize) for _ in range(k_stages)]
            out_q: queue.Queue = queue.Queue()

            abort_event = threading.Event()
            err_lock = threading.Lock()
            first_error: list[BaseException | None] = [None]

            def _record_error(exc: BaseException) -> None:
                with err_lock:
                    if first_error[0] is None:
                        first_error[0] = exc
                abort_event.set()

            def _put_or_abort(q: queue.Queue, item: Any) -> bool:
                while not abort_event.is_set():
                    try:
                        q.put(item, timeout=0.01)
                        return True
                    except queue.Full:
                        continue
                return False

            def _force_push_error(q: queue.Queue, exc: BaseException) -> None:
                token = (_ERROR_SENTINEL, exc)
                try:
                    q.put_nowait(token)
                    return
                except queue.Full:
                    pass
                # Drain one stale item if downstream queue is full so error sentinel is delivered.
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(token)
                except queue.Full:
                    pass

            def _stage_loop(stage_idx: int) -> None:
                in_q = stage_qs[stage_idx]
                next_q = stage_qs[stage_idx + 1] if stage_idx + 1 < k_stages else out_q
                stage_dev = self.plan.stage_devices[stage_idx]
                next_dev = self.plan.stage_devices[stage_idx + 1] if stage_idx + 1 < k_stages else None
                is_cuda = _cuda_ready(stage_dev)
                p2p_stream = self.p2p_streams.get(stage_idx) if is_cuda else None
                stage_fn = self.compiled_stages.get(stage_idx, self.stages[stage_idx])

                grad_ctx = (
                    torch.inference_mode(True)
                    if caller_inference
                    else torch.set_grad_enabled(caller_grad)
                )
                mg_ctx = disable_malloc_graph_on_thread()
                with grad_ctx, mg_ctx:
                    try:
                        while True:
                            if abort_event.is_set():
                                return
                            try:
                                item = in_q.get(timeout=0.01)
                            except queue.Empty:
                                continue

                            if item is _DONE_SENTINEL:
                                if not abort_event.is_set():
                                    _put_or_abort(next_q, _DONE_SENTINEL)
                                return

                            if isinstance(item, tuple) and len(item) == 2 and item[0] is _ERROR_SENTINEL:
                                _force_push_error(next_q, item[1])
                                return

                            m_idx, payload, xfer_ev, m_entry_dev = item

                            if is_cuda and xfer_ev is not None:
                                dst_compute_stream = torch.cuda.current_stream(stage_dev)
                                dst_compute_stream.wait_event(xfer_ev)
                                _record_payload_stream(payload, dst_compute_stream)

                            if stage_idx == 0:
                                x_in, t_in, kw_in = payload
                                state = self.adapter.prepare_stage_input(
                                    x_in, t_in, kw_in, stage_dev, self.tensor_cache
                                )
                            else:
                                state = payload

                            if p2p_stream is not None:
                                state["_p2p_stream"] = p2p_stream

                            state = stage_fn(state)

                            if stage_idx + 1 < k_stages:
                                assert next_dev is not None
                                if is_cuda and p2p_stream is not None and next_dev != stage_dev:
                                    done_ev = torch.cuda.Event()
                                    done_ev.record(torch.cuda.current_stream(stage_dev))
                                    p2p_stream.wait_event(done_ev)
                                    with torch.cuda.stream(p2p_stream):
                                        next_payload = self.adapter.transfer_state(
                                            state,
                                            stage_idx,
                                            stage_idx + 1,
                                            next_dev,
                                            self.tensor_cache,
                                            non_blocking=True,
                                            src_stream=p2p_stream,
                                        )
                                    next_ev = torch.cuda.Event()
                                    next_ev.record(p2p_stream)
                                else:
                                    next_payload = self.adapter.transfer_state(
                                        state,
                                        stage_idx,
                                        stage_idx + 1,
                                        next_dev,
                                        self.tensor_cache,
                                        non_blocking=False,
                                    )
                                    next_ev = None

                                if not _put_or_abort(next_q, (m_idx, next_payload, next_ev, m_entry_dev)):
                                    return
                            else:
                                out_val = self.adapter.finalize_output(state, stage_dev, self.tensor_cache)
                                if is_cuda and p2p_stream is not None and m_entry_dev != stage_dev:
                                    done_ev = torch.cuda.Event()
                                    done_ev.record(torch.cuda.current_stream(stage_dev))
                                    p2p_stream.wait_event(done_ev)
                                    with torch.cuda.stream(p2p_stream):
                                        out_entry = _move_payload_to_device(
                                            out_val,
                                            m_entry_dev,
                                            non_blocking=True,
                                            record_stream=p2p_stream,
                                        )
                                    out_ev = torch.cuda.Event()
                                    out_ev.record(p2p_stream)
                                else:
                                    out_entry = _move_payload_to_device(out_val, m_entry_dev, non_blocking=False)
                                    out_ev = None
                                out_q.put((m_idx, out_entry, out_ev, m_entry_dev))
                    except BaseException as exc:
                        _record_error(exc)
                        _force_push_error(next_q, exc)
                        raise

            # Submit exactly K stage loops (1 per stage/GPU — NOT per block or per microbatch).
            for stage_idx in range(k_stages):
                self._submit_stage(stage_idx, _stage_loop, stage_idx)

            # Feed all M microbatches into stage 0 queue (non-blocking w.r.t. downstream abort).
            for m_idx, x_in, t_in, kw_in, entry_dev in prepared_inputs:
                if not _put_or_abort(stage_qs[0], (m_idx, (x_in, t_in, kw_in), None, entry_dev)):
                    break
            if not abort_event.is_set():
                _put_or_abort(stage_qs[0], _DONE_SENTINEL)

            # Collect M outputs from final stage while checking for errors.
            results: list[Any] = [None] * num_mb
            collected = 0
            while collected < num_mb:
                if abort_event.is_set() and out_q.empty():
                    break
                try:
                    out_item = out_q.get(timeout=0.01)
                except queue.Empty:
                    continue
                if out_item is _DONE_SENTINEL:
                    break
                if isinstance(out_item, tuple) and len(out_item) == 2 and out_item[0] is _ERROR_SENTINEL:
                    _record_error(out_item[1])
                    break
                m_idx, out_val, out_ev, m_entry_dev = out_item
                if out_ev is not None and _cuda_ready(m_entry_dev):
                    entry_compute_stream = torch.cuda.current_stream(m_entry_dev)
                    entry_compute_stream.wait_event(out_ev)
                    _record_payload_stream(out_val, entry_compute_stream)
                results[m_idx] = out_val
                collected += 1

            # Wait for all K stage worker submissions to finish cleanly (never leak a running worker).
            worker_exc: BaseException | None = None
            for stage_idx in range(k_stages):
                _, exc = self._get_result_stage(stage_idx)
                if exc is not None and worker_exc is None:
                    worker_exc = exc

            final_exc = first_error[0] if first_error[0] is not None else worker_exc
            if final_exc is not None:
                raise final_exc

        if base_model is not None:
            return [
                _base_model_post(base_model, results[m_idx], post_metas[m_idx])
                for m_idx in range(num_mb)
            ]
        return results

    def run_single(self, x: Any, timestep: Any, **kwargs: Any) -> Any:
        """Execute a single diffusion forward pass as an M=1 microbatch."""
        outputs = self.run_microbatches([{"x": x, "timestep": timestep, "kwargs": kwargs}])
        return outputs[0]


# ---------------------------------------------------------------------------
# 11. ControlNet Residual Scattering
# ---------------------------------------------------------------------------


def scatter_control_residuals(
    control_dict: dict[str, Any] | None,
    plan: PPShardPlan,
    stream: Any = None,
) -> dict[str, Any] | None:
    """Move non-``None`` residual tensors in ``control_dict['input'|'output'|'middle']``
    to the stage device owning each block. Returns a shallow copy without mutating inputs.
    """
    if control_dict is None:
        return None
    if not isinstance(control_dict, dict):
        return control_dict

    total_blocks = plan.stage_ranges[-1][1] if plan.stage_ranges else 0

    def _dev_for_block(global_idx: int) -> torch.device:
        if total_blocks <= 0:
            return plan.stage_devices[0]
        clamped = max(0, min(int(global_idx), total_blocks - 1))
        return plan.stage_devices[plan.stage_index_for(clamped)]

    def _move_ctrl(tensor: Any, target_dev: torch.device) -> Any:
        if tensor is None or not isinstance(tensor, torch.Tensor):
            return tensor
        if tensor.device == target_dev:
            return tensor
        use_cuda = _cuda_ready(target_dev)
        if stream is not None and use_cuda:
            with torch.cuda.stream(stream):
                return tensor.to(target_dev, non_blocking=True)
        return tensor.to(target_dev, non_blocking=use_cuda)

    out = dict(control_dict)
    is_unet = plan.family == "unet"

    if "input" in control_dict and isinstance(control_dict["input"], (list, tuple)):
        items = control_dict["input"]
        length = len(items)
        moved_in = []
        for idx, item in enumerate(items):
            # UNet pops from the tail of control['input'] (LIFO); DiTs index forward (0..L-1).
            local_block = (length - 1 - idx) if is_unet else idx
            target_dev = _dev_for_block(plan.control_input_block_offset + local_block)
            moved_in.append(_move_ctrl(item, target_dev))
        out["input"] = tuple(moved_in) if isinstance(items, tuple) else moved_in

    if "middle" in control_dict and control_dict["middle"] is not None:
        mid_val = control_dict["middle"]
        mid_idx = plan.control_middle_block_index
        mid_dev = _dev_for_block(mid_idx) if mid_idx is not None else plan.stage_devices[0]
        if isinstance(mid_val, (list, tuple)):
            moved_mid = [_move_ctrl(item, mid_dev) for item in mid_val]
            out["middle"] = tuple(moved_mid) if isinstance(mid_val, tuple) else moved_mid
        else:
            out["middle"] = _move_ctrl(mid_val, mid_dev)

    if "output" in control_dict and isinstance(control_dict["output"], (list, tuple)):
        items = control_dict["output"]
        length = len(items)
        moved_out = []
        for idx, item in enumerate(items):
            local_block = (length - 1 - idx) if is_unet else idx
            target_dev = _dev_for_block(plan.control_output_block_offset + local_block)
            moved_out.append(_move_ctrl(item, target_dev))
        out["output"] = tuple(moved_out) if isinstance(items, tuple) else moved_out

    return out


# ---------------------------------------------------------------------------
# 11b. Pipeline Parallel calc_cond_batch & Main-Thread Cache Gates
# ---------------------------------------------------------------------------


def _pp_easycache_check_microbatch(holder: Any, x_input: Any, transformer_options: dict):
    """Main-thread PP gate check for EasyCacheHolder (must be called with cond microbatch first).

    Returns ``(hit, cached_output, commit_state)``.
    """
    from modules_forge.comfy_recipes.easycache import _extract_tensor

    x, ax = _extract_tensor(x_input, holder.output_channels)
    sigmas = transformer_options["sigmas"]
    uuids = transformer_options["uuids"]
    if sigmas is not None and holder.is_past_end_timestep(sigmas):
        return False, None, {"bypass": True}
    has_first_cond_uuid = holder.has_first_cond_uuid(uuids)
    next_x_prev = x
    input_change = None
    do_easycache = holder.should_do_easycache(sigmas)
    if do_easycache:
        holder.check_metadata(x)
        can_apply_cache_diff = holder.can_apply_cache_diff(uuids)
        if holder.skip_current_step and can_apply_cache_diff:
            if holder.verbose:
                logging.info(
                    f"EasyCache [verbose] - was marked to skip this step by {holder.first_cond_uuid}. Present uuids: {uuids}"
                )
            result = holder.apply_cache_diff(x.clone(), uuids)
            if ax is not None:
                result_audio = holder.apply_cache_diff(ax.clone(), uuids, is_audio=True)
                return True, [result, result_audio], None
            return True, result, None
        if holder.initial_step:
            holder.first_cond_uuid = uuids[0]
            has_first_cond_uuid = holder.has_first_cond_uuid(uuids)
            holder.initial_step = False
        if has_first_cond_uuid:
            if holder.has_x_prev_subsampled():
                input_change = (holder.subsample(x, uuids, clone=False) - holder.x_prev_subsampled).flatten().abs().mean()
            if holder.has_output_prev_norm() and holder.has_relative_transformation_rate():
                approx_output_change_rate = (holder.relative_transformation_rate * input_change) / holder.output_prev_norm
                holder.cumulative_change_rate += approx_output_change_rate
                if holder.cumulative_change_rate < holder.reuse_threshold and can_apply_cache_diff:
                    if holder.verbose:
                        logging.info(
                            f"EasyCache [verbose] - skipping step; cumulative_change_rate: {holder.cumulative_change_rate}, reuse_threshold: {holder.reuse_threshold}"
                        )
                    holder.skip_current_step = True
                    result = holder.apply_cache_diff(x.clone(), uuids)
                    if ax is not None:
                        result_audio = holder.apply_cache_diff(ax.clone(), uuids, is_audio=True)
                        return True, [result, result_audio], None
                    return True, result, None
                else:
                    if holder.verbose:
                        logging.info(
                            f"EasyCache [verbose] - NOT skipping step; cumulative_change_rate: {holder.cumulative_change_rate}, reuse_threshold: {holder.reuse_threshold}"
                        )
                    holder.cumulative_change_rate = 0.0
    state = {
        "bypass": False,
        "has_first_cond_uuid": has_first_cond_uuid,
        "next_x_prev": next_x_prev,
        "ax": ax,
        "input_change": input_change,
        "uuids": list(uuids),
    }
    return False, None, state


def _pp_easycache_commit_microbatch(holder: Any, full_output: Any, state: dict | None):
    """Main-thread post-wave EasyCacheHolder state update for a computed microbatch."""
    if state is None or state.get("bypass"):
        return full_output
    from modules_forge.comfy_recipes.easycache import _extract_tensor

    uuids = state["uuids"]
    has_first_cond_uuid = state["has_first_cond_uuid"]
    next_x_prev = state["next_x_prev"]
    ax = state["ax"]
    input_change = state["input_change"]
    output, audio_output = _extract_tensor(full_output, holder.output_channels)
    if has_first_cond_uuid and holder.has_output_prev_norm():
        output_change = (holder.subsample(output, uuids, clone=False) - holder.output_prev_subsampled).flatten().abs().mean()
        if holder.verbose:
            output_change_rate = output_change / holder.output_prev_norm
            holder.output_change_rates.append(output_change_rate.item())
        if holder.has_relative_transformation_rate():
            approx_output_change_rate = (holder.relative_transformation_rate * input_change) / holder.output_prev_norm
            holder.approx_output_change_rates.append(approx_output_change_rate.item())
            if holder.verbose:
                logging.info(f"EasyCache [verbose] - approx_output_change_rate: {approx_output_change_rate}")
        if input_change is not None:
            holder.relative_transformation_rate = output_change / input_change
        if holder.verbose:
            logging.info(f"EasyCache [verbose] - output_change_rate: {output_change_rate}")
    holder.update_cache_diff(output, next_x_prev, uuids)
    if audio_output is not None:
        holder.update_cache_diff(audio_output, ax, uuids, is_audio=True)
    if has_first_cond_uuid:
        holder.x_prev_subsampled = holder.subsample(next_x_prev, uuids)
        holder.output_prev_subsampled = holder.subsample(output, uuids)
        holder.output_prev_norm = output.flatten().abs().mean()
        if holder.verbose:
            logging.info(f"EasyCache [verbose] - x_prev_subsampled: {holder.x_prev_subsampled.shape}")
    return full_output


def _pp_forecast_check_microbatch(holder: Any, x_input: Any, transformer_options: dict):
    """Main-thread PP gate check for ForecastCacheHolder (must evaluate cond/ref_key first).

    Returns ``(hit, forecast_output, commit_state)``.
    """
    step = holder.step_position(transformer_options["sigmas"][0].item())
    window = transformer_options.get("context_window")
    keys = [
        holder.pass_key((uuid, None if window is None else tuple(window.index_list)))
        for uuid in transformer_options["uuids"]
    ]
    streams = x_input if isinstance(x_input, list) else [x_input]
    rows = list(zip(*(s.chunk(len(keys)) for s in streams)))
    full = holder.is_full_step(step, keys, rows)
    if full or not all(holder.is_fresh(k) for k in keys):
        return False, None, {"step": step, "keys": keys, "rows": rows, "full": full}
    holder.forecast_calls += 1
    forecast = [torch.cat(d) for d in zip(*(holder.forecast(k, step, x) for k, x in zip(keys, rows)))]
    return True, (forecast if len(forecast) > 1 else forecast[0]), None


def _pp_forecast_commit_microbatch(holder: Any, output: Any, state: dict | None):
    """Main-thread post-wave ForecastCacheHolder state update for a computed microbatch."""
    if state is None:
        return output
    holder.real_calls += 1
    if state["full"]:
        step = state["step"]
        keys = state["keys"]
        rows = state["rows"]
        holder.begin_full_step(int(step + 1e-4))
        outputs = output if isinstance(output, list) else [output]
        for k, d, x in zip(keys, zip(*(o.chunk(len(keys)) for o in outputs)), rows):
            holder.observe(k, step, d, x)
        holder.update_rate(keys)
    return output


def _strip_pp_handled_diff_wrappers(
    diff_topts: dict,
    *,
    strip_easycache: bool = False,
    strip_forecast: bool = False,
) -> dict:
    """Return a shallow copy of *diff_topts* with PP-handled EasyCache/ForecastCache wrappers stripped."""
    if not (strip_easycache or strip_forecast) or not isinstance(diff_topts, dict):
        return diff_topts
    wrappers = diff_topts.get("wrappers")
    if not isinstance(wrappers, dict):
        return diff_topts
    dm_wrappers = wrappers.get(WrappersMP.DIFFUSION_MODEL)
    if not isinstance(dm_wrappers, dict):
        return diff_topts

    from modules_forge.comfy_recipes import easycache as easycache_recipes

    strip_keys: set[str] = set()
    strip_fns: set[Any] = set()
    if strip_easycache:
        strip_keys.add("easycache")
        strip_fns.add(easycache_recipes.easycache_forward_wrapper)
    if strip_forecast:
        strip_keys.add("forecast_cache")
        strip_fns.add(easycache_recipes.forecast_forward_wrapper)

    new_dm: dict[Any, Any] = {}
    changed = False
    for k, fn_list in dm_wrappers.items():
        if k in strip_keys:
            changed = True
            continue
        if isinstance(fn_list, list):
            kept = [fn for fn in fn_list if fn not in strip_fns]
            if len(kept) != len(fn_list):
                changed = True
            if kept:
                new_dm[k] = kept
        else:
            new_dm[k] = fn_list

    if not changed:
        return diff_topts
    new_wrappers = dict(wrappers)
    new_wrappers[WrappersMP.DIFFUSION_MODEL] = new_dm
    new_topts = dict(diff_topts)
    new_topts["wrappers"] = new_wrappers
    return new_topts


def _pp_slice_cond_sample(cond_dict: dict, sample_idx: int, batch_size: int):
    """Slice a processed conditioning dict to single sample ``[sample_idx:sample_idx+1]``, or return None if unsplittable."""
    sliced = {}
    for k, obj in cond_dict.items():
        if isinstance(obj, comfy.conds.CONDConstant):
            sliced[k] = obj
        elif isinstance(obj, comfy.conds.CONDList):
            new_list = []
            for item in obj.cond:
                if torch.is_tensor(item) and item.ndim >= 1:
                    if item.shape[0] == batch_size:
                        new_list.append(item[sample_idx:sample_idx + 1])
                    elif item.shape[0] == 1:
                        new_list.append(item)
                    else:
                        return None
                else:
                    new_list.append(item)
            sliced[k] = obj._copy_with(new_list)
        elif hasattr(obj, "cond") and hasattr(obj, "_copy_with"):
            val = obj.cond
            if torch.is_tensor(val) and val.ndim >= 1:
                if val.shape[0] == batch_size:
                    sliced[k] = obj._copy_with(val[sample_idx:sample_idx + 1])
                elif val.shape[0] == 1:
                    sliced[k] = obj
                else:
                    return None
            else:
                sliced[k] = obj
        else:
            return None
    return sliced


def _pp_can_split_control(control, batch_size: int) -> bool:
    if control is None:
        return True
    cur = control
    while cur is not None:
        hint = getattr(cur, "cond_hint_original", None)
        if torch.is_tensor(hint) and hint.ndim >= 1 and hint.shape[0] > 1 and hint.shape[0] == batch_size:
            return False
        cur = getattr(cur, "previous_controlnet", None)
    return True


def _pp_preprocess_apply_model(model: Any, x: torch.Tensor, t: torch.Tensor, c: dict):
    """Mirror BaseModel._apply_model preprocessing on entry device for main-thread cache gates."""
    c_kwargs = dict(c)
    c_concat = c_kwargs.pop("c_concat", None)
    c_crossattn = c_kwargs.pop("c_crossattn", None)
    control = c_kwargs.pop("control", None)
    transformer_options = dict(c_kwargs.pop("transformer_options", {}) or {})

    if type(model).__name__ == "LongCatImage":
        rope_opts = dict(transformer_options.get("rope_options", {}))
        pe_len = float(c_crossattn.shape[1]) if c_crossattn is not None else 512.0
        rope_opts.setdefault("shift_t", 1.0)
        rope_opts.setdefault("shift_y", pe_len)
        rope_opts.setdefault("shift_x", pe_len)
        transformer_options["rope_options"] = rope_opts

    sigma = t
    xc = model.model_sampling.calculate_input(sigma, x)
    if c_concat is not None:
        xc = torch.cat([xc] + [comfy.model_management.cast_to_device(c_concat, xc.device, xc.dtype)], dim=1)

    context = c_crossattn
    dtype = model.get_dtype_inference()
    xc = xc.to(dtype)
    device = xc.device
    t_proc = model.model_sampling.timestep(t).float()
    if context is not None:
        context = comfy.model_management.cast_to_device(context, device, dtype)

    def _conv(val):
        if hasattr(val, "dtype"):
            if val.dtype != torch.int and val.dtype != torch.long:
                return comfy.model_management.cast_to_device(val, device, dtype)
            return comfy.model_management.cast_to_device(val, device, None)
        return val

    extra_conds = {}
    for o, extra in c_kwargs.items():
        if hasattr(extra, "dtype"):
            extra = _conv(extra)
        elif isinstance(extra, list):
            extra = [_conv(ext) for ext in extra]
        extra_conds[o] = extra

    t_proc = model.process_timestep(t_proc, x=x, **extra_conds)
    if "latent_shapes" in extra_conds:
        xc = comfy.utils.unpack_latents(xc, extra_conds.pop("latent_shapes"))

    patcher = getattr(model, "current_patcher", None)
    transformer_options["prefetch_dynamic_vbars"] = patcher is not None and patcher.is_dynamic()
    diff_kwargs = {
        "context": context,
        "control": control,
        "transformer_options": transformer_options,
        **extra_conds,
    }
    return xc, t_proc, diff_kwargs, sigma, x


def _pp_postprocess_apply_model(model: Any, model_output: Any, sigma: torch.Tensor, x_orig: torch.Tensor):
    if not torch.is_tensor(model_output) and len(model_output) > 1:
        model_output, _ = comfy.utils.pack_latents(model_output)
    return model.model_sampling.calculate_denoised(sigma, model_output.float(), x_orig)


def _calc_cond_batch_pp(
    model: Any,
    conds: list[list[dict]],
    x_in: torch.Tensor,
    timestep: torch.Tensor,
    model_options: dict[str, Any],
):
    """Pipeline Parallelism 1F1B microbatching counterpart to ``comfy.samplers._calc_cond_batch``.

    Keeps ``cond`` (index 0) ordered FIRST so main-thread cache gates (EasyCache,
    ForecastCache ``ref_key``, Spectrum) stay deterministic, splits CFG / batch /
    MultiDiffusion tiles into microbatches for 1F1B stage overlap under ``"auto"``
    or ``"force_split"``, runs ControlNet on ``d_0`` and scatters residuals per stage,
    dispatches non-cached microbatches in a single 1F1B wave via ``PPExecutor``,
    and commits post-step cache updates sequentially on the main thread.
    """
    from modules_forge.comfy_recipes.easycache import EasyCacheHolder, ForecastCacheHolder

    executor = model_options["pipeline_parallel_executor"]
    patcher = getattr(model, "current_patcher", None)
    plan = (
        model_options.get("pipeline_parallel_plan")
        or getattr(executor, "plan", None)
        or (getattr(patcher, "shard_plan", None) if patcher is not None else None)
    )
    microbatch_mode = str(model_options.get("pipeline_parallel_microbatch", "auto") or "auto").strip().lower()
    output_device = x_in.device
    stage_devices = list(getattr(plan, "stage_devices", None) or ()) if plan is not None else []
    entry_device = stage_devices[0] if stage_devices else output_device

    out_conds = [None] * len(conds)
    out_counts = [None] * len(conds)
    hooked_to_run: dict[comfy.hooks.HookGroup, list[tuple[tuple, int]]] = {}
    default_conds = []
    has_default_conds = False

    for i in range(len(conds)):
        cond = conds[i]
        default_c = []
        if cond is not None:
            for x in cond:
                if "default" in x:
                    default_c.append(x)
                    has_default_conds = True
                    continue
                p = comfy.samplers.get_area_and_mult(x, x_in, timestep)
                if p is None:
                    continue
                if p.hooks is not None:
                    model.current_patcher.prepare_hook_patches_current_keyframe(timestep, p.hooks, model_options)
                hooked_to_run.setdefault(p.hooks, list())
                hooked_to_run[p.hooks] += [(p, i)]
        default_conds.append(default_c)

    if has_default_conds:
        comfy.samplers.finalize_default_conds(model, hooked_to_run, default_conds, x_in, timestep, model_options)

    model.current_patcher.prepare_state(timestep, model_options)

    mfw = model_options.get("model_function_wrapper")
    spectrum_wrapper = (
        mfw
        if (
            callable(mfw)
            and getattr(mfw, "is_spectrum_wrapper", False)
            and callable(getattr(mfw, "pp_check_microbatch", None))
        )
        else None
    )
    custom_mfw = (
        getattr(spectrum_wrapper, "pp_previous_wrapper", None)
        if spectrum_wrapper is not None
        else (mfw if callable(mfw) else None)
    )

    for hooks, to_run in hooked_to_run.items():
        if not to_run:
            continue
        # Stable sort so cond (index 0) ALWAYS precedes uncond (index 1) and extra conds.
        ordered_run = sorted(to_run, key=lambda item: item[1])

        mb_records = []
        # For small Conv2d UNets (SD1.5/SD2/SDXL) under "auto", keep batched [cond, uncond]
        # grouping (sequential cond batching) for higher cuDNN throughput and ZTSNR FP16 parity;
        # "force_split" still forces 1F1B B=1 splitting when explicitly requested.
        use_sequential_batching = (
            microbatch_mode == "sequential"
            or (microbatch_mode == "auto" and getattr(plan, "family", None) == "unet")
        )
        if use_sequential_batching:
            pending = list(ordered_run)
            while pending:
                first = pending[0]
                first_shape = first[0][0].shape
                cand_indices = [idx for idx in range(len(pending)) if comfy.samplers.can_concat_cond(pending[idx][0], first[0])]
                # Preserve cond-first order inside the concatenated chunk.
                to_batch = cand_indices[:1]
                free_memory = model.current_patcher.get_free_memory(entry_device)
                for div in range(1, len(cand_indices) + 1):
                    batch_amount = cand_indices[: max(1, len(cand_indices) // div)]
                    input_shape = [len(batch_amount) * first_shape[0]] + list(first_shape)[1:]
                    cond_shapes = collections.defaultdict(list)
                    for tt in batch_amount:
                        for k, v in pending[tt][0].conditioning.items():
                            cond_shapes[k].append(v.size())
                    if model.memory_required(input_shape, cond_shapes=cond_shapes) * 1.5 < free_memory:
                        to_batch = batch_amount
                        break
                selected = [pending[idx] for idx in to_batch]
                for idx in reversed(to_batch):
                    pending.pop(idx)
                mb_records.append({
                    "input_x": torch.cat([o[0].input_x for o in selected]),
                    "mult": [o[0].mult for o in selected],
                    "conds_list": [o[0].conditioning for o in selected],
                    "area": [o[0].area for o in selected],
                    "cond_or_uncond": [o[1] for o in selected],
                    "uuids": [o[0].uuid for o in selected],
                    "control": selected[-1][0].control,
                    "patches": selected[-1][0].patches,
                    "batch_chunks": len(selected),
                    "batch_slice": None,
                    "timestep": torch.cat([timestep] * len(selected)),
                    "sigmas": timestep,
                })
        else:
            # "auto" or "force_split": intentionally keep cond/uncond/tiles separate
            # and split batch_size >= 2 into individual microbatches for 1F1B overlap.
            for p_obj, cond_index in ordered_run:
                in_x = p_obj.input_x
                bsz = in_x.shape[0] if (torch.is_tensor(in_x) and not getattr(in_x, "is_nested", False) and in_x.ndim >= 1) else 1
                did_split = False
                if bsz >= 2 and _pp_can_split_control(p_obj.control, bsz):
                    per_sample_conds = [_pp_slice_cond_sample(p_obj.conditioning, b, bsz) for b in range(bsz)]
                    if all(sc is not None for sc in per_sample_conds):
                        for b in range(bsz):
                            m_val = p_obj.mult[b:b + 1] if (torch.is_tensor(p_obj.mult) and p_obj.mult.ndim >= 1 and p_obj.mult.shape[0] == bsz) else p_obj.mult
                            t_val = timestep[b:b + 1] if (torch.is_tensor(timestep) and timestep.ndim >= 1 and timestep.shape[0] == bsz) else timestep
                            sample_uuid = (p_obj.uuid, b)
                            mb_records.append({
                                "input_x": in_x[b:b + 1],
                                "mult": [m_val],
                                "conds_list": [per_sample_conds[b]],
                                "area": [p_obj.area],
                                "cond_or_uncond": [cond_index],
                                "uuids": [sample_uuid],
                                "control": p_obj.control,
                                "patches": p_obj.patches,
                                "batch_chunks": 1,
                                "batch_slice": slice(b, b + 1),
                                "timestep": t_val,
                                "sigmas": t_val,
                            })
                        did_split = True
                if not did_split:
                    mb_records.append({
                        "input_x": in_x,
                        "mult": [p_obj.mult],
                        "conds_list": [p_obj.conditioning],
                        "area": [p_obj.area],
                        "cond_or_uncond": [cond_index],
                        "uuids": [p_obj.uuid],
                        "control": p_obj.control,
                        "patches": p_obj.patches,
                        "batch_chunks": 1,
                        "batch_slice": None,
                        "timestep": timestep,
                        "sigmas": timestep,
                    })

        if spectrum_wrapper is not None and callable(getattr(spectrum_wrapper, "pp_set_active_microbatches", None)):
            spectrum_wrapper.pp_set_active_microbatches(len(mb_records))

        base_hook_topts = model.current_patcher.apply_hooks(hooks=hooks)
        base_model_topts = model_options.get("transformer_options")

        # Prepare per-microbatch inputs, transformer_options, and ControlNet residuals on d_0.
        has_diff_cache = False
        for rec in mb_records:
            mb_x = rec["input_x"]
            mb_t = rec["timestep"]
            if mb_x.device != entry_device:
                mb_x = mb_x.to(entry_device)
            if torch.is_tensor(mb_t) and mb_t.device != entry_device:
                mb_t = mb_t.to(entry_device)
            mb_c = comfy.samplers.cond_cat(rec["conds_list"], device=entry_device if entry_device != output_device else None)

            topts = comfy.patcher_extension.copy_nested_dicts(base_hook_topts) if isinstance(base_hook_topts, dict) else {}
            if base_model_topts is not None:
                topts = comfy.patcher_extension.merge_nested_dicts(topts, base_model_topts, copy_dict1=False)
            if rec["patches"] is not None:
                topts["patches"] = comfy.patcher_extension.merge_nested_dicts(
                    topts.get("patches", {}),
                    rec["patches"],
                )
            topts["cond_or_uncond"] = rec["cond_or_uncond"][:]
            topts["uuids"] = rec["uuids"][:]
            topts["sigmas"] = rec["sigmas"].to(entry_device) if (torch.is_tensor(rec["sigmas"]) and rec["sigmas"].device != entry_device) else rec["sigmas"]

            mb_c["transformer_options"] = topts

            if rec["control"] is not None:
                ctrl = rec["control"].get_control(mb_x, mb_t, mb_c, rec["batch_chunks"], topts)
                if ctrl is not None and plan is not None:
                    ctrl = scatter_control_residuals(ctrl, plan)
                mb_c["control"] = ctrl

            ec = topts.get("easycache")
            fc = topts.get("forecast_cache")
            ec_ok = isinstance(ec, EasyCacheHolder) or callable(getattr(ec, "pp_check_microbatch", None))
            fc_ok = isinstance(fc, ForecastCacheHolder) or callable(getattr(fc, "pp_check_microbatch", None))
            if ec_ok or fc_ok:
                has_diff_cache = True

            rec["prepared_x"] = mb_x
            rec["prepared_t"] = mb_t
            rec["prepared_c"] = mb_c
            rec["ec_holder"] = ec if ec_ok else None
            rec["fc_holder"] = fc if fc_ok else None

        use_raw_diff_wave = bool(
            has_diff_cache
            and hasattr(model, "model_sampling")
            and custom_mfw is None
        )

        # Evaluate main-thread cache gates synchronously (cond FIRST!) before launching 1F1B wave.
        mb_outputs = [None] * len(mb_records)
        wave_entries = []

        for rec_idx, rec in enumerate(mb_records):
            mb_x = rec["prepared_x"]
            mb_t = rec["prepared_t"]
            mb_c = rec["prepared_c"]

            spec_state = None
            if spectrum_wrapper is not None:
                spec_args = {
                    "input": mb_x,
                    "timestep": mb_t,
                    "c": mb_c,
                    "cond_or_uncond": rec["cond_or_uncond"],
                }
                spec_hit, spec_out, spec_state = spectrum_wrapper.pp_check_microbatch(
                    model.apply_model,
                    spec_args,
                    active_microbatches=len(mb_records),
                )
                if spec_hit:
                    mb_outputs[rec_idx] = spec_out
                    continue

            if custom_mfw is not None:
                out = custom_mfw(
                    model.apply_model,
                    {
                        "input": mb_x,
                        "timestep": mb_t,
                        "c": mb_c,
                        "cond_or_uncond": rec["cond_or_uncond"],
                    },
                )
                if spectrum_wrapper is not None:
                    out = spectrum_wrapper.pp_commit_microbatch(out, spec_state)
                mb_outputs[rec_idx] = out
                continue

            if use_raw_diff_wave:
                xc, t_proc, diff_kwargs, sigma, x_orig = _pp_preprocess_apply_model(model, mb_x, mb_t, mb_c)
                diff_topts = diff_kwargs["transformer_options"]
                ec_holder = rec["ec_holder"]
                fc_holder = rec["fc_holder"]
                ec_state = None
                fc_state = None
                strip_ec = False
                strip_fc = False

                if ec_holder is not None:
                    if callable(getattr(ec_holder, "pp_check_microbatch", None)):
                        ec_hit, ec_out, ec_state = ec_holder.pp_check_microbatch(xc, diff_topts)
                    else:
                        ec_hit, ec_out, ec_state = _pp_easycache_check_microbatch(ec_holder, xc, diff_topts)
                    if ec_hit:
                        denoised = _pp_postprocess_apply_model(model, ec_out, sigma, x_orig)
                        if spectrum_wrapper is not None:
                            denoised = spectrum_wrapper.pp_commit_microbatch(denoised, spec_state)
                        mb_outputs[rec_idx] = denoised
                        continue
                    strip_ec = True

                if fc_holder is not None:
                    if callable(getattr(fc_holder, "pp_check_microbatch", None)):
                        fc_hit, fc_out, fc_state = fc_holder.pp_check_microbatch(xc, diff_topts)
                    else:
                        fc_hit, fc_out, fc_state = _pp_forecast_check_microbatch(fc_holder, xc, diff_topts)
                    if fc_hit:
                        if ec_holder is not None:
                            if callable(getattr(ec_holder, "pp_commit_microbatch", None)):
                                ec_holder.pp_commit_microbatch(fc_out, ec_state)
                            else:
                                _pp_easycache_commit_microbatch(ec_holder, fc_out, ec_state)
                        denoised = _pp_postprocess_apply_model(model, fc_out, sigma, x_orig)
                        if spectrum_wrapper is not None:
                            denoised = spectrum_wrapper.pp_commit_microbatch(denoised, spec_state)
                        mb_outputs[rec_idx] = denoised
                        continue
                    strip_fc = True

                if strip_ec or strip_fc:
                    diff_kwargs["transformer_options"] = _strip_pp_handled_diff_wrappers(
                        diff_topts,
                        strip_easycache=strip_ec,
                        strip_forecast=strip_fc,
                    )

                wave_entries.append((
                    rec_idx,
                    {"x": xc, "timestep": t_proc, "kwargs": diff_kwargs},
                    {
                        "mode": "raw",
                        "sigma": sigma,
                        "x_orig": x_orig,
                        "ec_holder": ec_holder,
                        "ec_state": ec_state,
                        "fc_holder": fc_holder,
                        "fc_state": fc_state,
                        "spec_state": spec_state,
                    },
                ))
            else:
                wave_entries.append((
                    rec_idx,
                    {
                        "input": mb_x,
                        "x": mb_x,
                        "timestep": mb_t,
                        "c": mb_c,
                        "kwargs": mb_c,
                    },
                    {"mode": "apply", "spec_state": spec_state},
                ))

        # Dispatch all non-cached microbatches as a single 1F1B wave.
        if wave_entries:
            wave_payloads = [entry[1] for entry in wave_entries]
            wave_results = executor.run_microbatches(
                wave_payloads,
                apply_fn=None if use_raw_diff_wave else model.apply_model,
            )
            # Commit post-step cache updates sequentially on main thread (cond-first order).
            for (rec_idx, _payload, meta), wave_out in zip(wave_entries, wave_results):
                if meta["mode"] == "raw":
                    if meta["fc_holder"] is not None:
                        if callable(getattr(meta["fc_holder"], "pp_commit_microbatch", None)):
                            wave_out = meta["fc_holder"].pp_commit_microbatch(wave_out, meta["fc_state"])
                        else:
                            wave_out = _pp_forecast_commit_microbatch(meta["fc_holder"], wave_out, meta["fc_state"])
                    if meta["ec_holder"] is not None:
                        if callable(getattr(meta["ec_holder"], "pp_commit_microbatch", None)):
                            wave_out = meta["ec_holder"].pp_commit_microbatch(wave_out, meta["ec_state"])
                        else:
                            wave_out = _pp_easycache_commit_microbatch(meta["ec_holder"], wave_out, meta["ec_state"])
                    denoised = _pp_postprocess_apply_model(model, wave_out, meta["sigma"], meta["x_orig"])
                else:
                    denoised = wave_out
                if spectrum_wrapper is not None:
                    denoised = spectrum_wrapper.pp_commit_microbatch(denoised, meta["spec_state"])
                mb_outputs[rec_idx] = denoised

        # Aggregate microbatch results onto output_device identically to _calc_cond_batch.
        for rec, out_tensor in zip(mb_records, mb_outputs):
            if out_tensor.device != output_device:
                out_tensor = out_tensor.to(output_device)
            output = out_tensor.chunk(rec["batch_chunks"])
            bs = rec["batch_slice"]
            for o in range(rec["batch_chunks"]):
                cond_index = rec["cond_or_uncond"][o]
                a = rec["area"][o]
                m = rec["mult"][o]
                if out_conds[cond_index] is None:
                    out_conds[cond_index] = torch.zeros_like(x_in)
                    out_counts[cond_index] = x_in.new_full((), 1e-37)
                if (torch.is_tensor(m) or bs is not None) and out_counts[cond_index].ndim == 0:
                    out_counts[cond_index] = out_counts[cond_index].expand_as(x_in).clone()
                out_c = out_conds[cond_index]
                out_cts = out_counts[cond_index]
                if bs is not None:
                    out_c = out_c[bs]
                    out_cts = out_cts[bs]
                if a is not None:
                    dims = len(a) // 2
                    for d_idx in range(dims):
                        out_c = out_c.narrow(d_idx + 2, a[d_idx + dims], a[d_idx])
                        out_cts = out_cts.narrow(d_idx + 2, a[d_idx + dims], a[d_idx])
                out_c += output[o] * m
                out_cts += m
        del mb_outputs

    for i in range(len(out_conds)):
        if out_conds[i] is None:
            out_conds[i] = torch.zeros_like(x_in)
        else:
            out_conds[i] /= out_counts[i]

    return out_conds


def _pp_calc_cond_batch_wrapper(executor, model, conds, x_in, timestep, model_options):
    """Order-independent WrappersMP.CALC_COND_BATCH dispatcher for Pipeline Parallelism."""
    if (
        isinstance(model_options, dict)
        and "multigpu_clones" not in model_options
        and model_options.get("pipeline_parallel_executor") is not None
    ):
        return WrapperExecutor.new_executor(
            _calc_cond_batch_pp,
            executor.wrappers,
            idx=executor.idx + 1,
        ).execute(model, conds, x_in, timestep, model_options)
    return executor(model, conds, x_in, timestep, model_options)


# ---------------------------------------------------------------------------
# 12. apply_pipeline_parallel & unshard_diffusion_model
# ---------------------------------------------------------------------------


def _install_direct_forward_wrappers(dm: nn.Module, plan: PPShardPlan, executor: PPExecutor) -> None:
    """Wrap ``dm._forward`` (and ``MOSSImage.preprocess_refs``) for transparent M=1 calls."""
    if type(dm).__name__ == "AceMusicFlashDiT" and not hasattr(dm, "_forward"):
        from modules_forge import comfy_multigpu_patcher

        comfy_multigpu_patcher.ensure_ace_music_flash_wrapper_hook()
    existing = getattr(dm, "_pp_restore_state", None)
    if existing is not None:
        # Already wrapped; refresh executor/plan while preserving original methods.
        orig_forward = existing["orig_forward"]
    else:
        had_inst_fwd = "_forward" in dm.__dict__
        orig_forward = dm._forward
        had_inst_refs = "preprocess_refs" in dm.__dict__
        orig_refs = getattr(dm, "preprocess_refs", None)
        dm._pp_restore_state = {
            "had_instance_forward": had_inst_fwd,
            "orig_forward": orig_forward,
            "had_instance_preprocess_refs": had_inst_refs,
            "orig_preprocess_refs": orig_refs,
        }

    orig_sig = inspect.signature(orig_forward)

    def _pp_forward_wrapper(*args, **kwargs):
        bound = orig_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        kw: dict[str, Any] = {}
        for name, val in bound.arguments.items():
            param = orig_sig.parameters[name]
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                kw.update(val)
            else:
                kw[name] = val
        x_arg = kw.pop("x")
        if "timestep" in kw:
            t_arg = kw.pop("timestep")
        elif "timesteps" in kw:
            t_arg = kw.pop("timesteps")
        else:
            t_arg = None
        with comfy.model_prefetch.pause_malloc_graph():
            return executor.run_single(x_arg, t_arg, **kw)

    dm._forward = _pp_forward_wrapper

    if plan.family == "moss" and isinstance(executor.adapter, MOSSStageAdapter):
        def _pp_preprocess_refs(refs, transformer_options={}):
            return executor.adapter.preprocess_refs_sharded(refs, transformer_options=transformer_options)
        dm.preprocess_refs = _pp_preprocess_refs


def _restore_direct_forward_wrappers(dm: nn.Module | None) -> None:
    if dm is None:
        return
    restore_state = getattr(dm, "_pp_restore_state", None)
    if restore_state is None:
        return
    if restore_state["had_instance_forward"]:
        dm._forward = restore_state["orig_forward"]
    elif "_forward" in dm.__dict__:
        del dm.__dict__["_forward"]

    if restore_state["orig_preprocess_refs"] is not None:
        if restore_state["had_instance_preprocess_refs"]:
            dm.preprocess_refs = restore_state["orig_preprocess_refs"]
        elif "preprocess_refs" in dm.__dict__:
            del dm.__dict__["preprocess_refs"]

    del dm._pp_restore_state


def apply_pipeline_parallel(
    patcher: Any,
    stage_devices: list[torch.device],
    *,
    reserve_bytes: int | None = None,
    p: Any = None,
    microbatch_mode: str = "auto",
    free_memory_fn: Callable[[torch.device], int] | None = None,
    flops_weights: list[float] | None = None,
    max_vram_per_gpu_bytes: Any = None,
    cpu_offload_mode: str | None = None,
):
    """Attach a Tier 2 Pipeline Parallelism plan, 1F1B executor, and lifecycle hooks to a cloned patcher."""
    if patcher is None:
        return None
    from modules_forge import comfy_multigpu_patcher, multigpu_prefetch

    comfy_multigpu_patcher.install()
    comfy_multigpu_patcher.ensure_ace_music_flash_wrapper_hook()
    multigpu_prefetch.install()

    if not supports_pp_diffusion(patcher):
        return None

    devices = [_normalize_device(d) for d in (stage_devices or ())]
    if not devices:
        return None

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
            eff_caps = multigpu.resolve_max_vram_per_gpu_list(devices, p=p)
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

    eff_mb_mode = microbatch_mode
    if p is not None:
        raw_mb = getattr(p, "multigpu_pp_microbatch", None)
        if raw_mb is not None:
            try:
                from modules_forge import multigpu
                eff_mb_mode = multigpu.normalize_pp_microbatch(raw_mb)
            except Exception:
                eff_mb_mode = str(raw_mb)

    plan = build_diffusion_pp_plan(
        patcher,
        devices,
        reserve_bytes=eff_reserve,
        free_memory_fn=free_memory_fn,
        flops_weights=flops_weights,
        max_vram_per_gpu_bytes=eff_caps,
        cpu_offload_mode=eff_offload,
    )

    target_patcher = patcher
    if not plan.hybrid_vbar and callable(getattr(patcher, "is_dynamic", None)) and patcher.is_dynamic():
        try:
            from modules_forge import multigpu
            target_patcher = multigpu.ensure_classic_patcher_for_sharding(patcher)
        except Exception as exc:
            logger.warning("Pipeline Parallel: switching from DynamicVRAM failed (%s); using hybrid_vbar=True.", exc)
            plan.hybrid_vbar = True

    cloned = target_patcher.clone()
    if hasattr(target_patcher, "attention_kernel"):
        cloned.attention_kernel = target_patcher.attention_kernel
    dm = _extract_diffusion_model(cloned)
    adapter = build_stage_adapter(dm, plan)
    executor = PPExecutor(plan, adapter)
    executor.claim_session(cloned)

    cloned.shard_plan = plan
    cloned.model_options["pipeline_parallel_plan"] = plan
    cloned.model_options["pipeline_parallel_executor"] = executor
    cloned.model_options["pipeline_parallel_microbatch"] = eff_mb_mode

    _install_direct_forward_wrappers(dm, plan, executor)

    def _on_pre_run(cur_patcher: Any) -> None:
        cur_exec = cur_patcher.model_options.get("pipeline_parallel_executor") or executor
        cur_plan = getattr(cur_patcher, "shard_plan", None) or plan
        cur_dm = _extract_diffusion_model(cur_patcher)
        if callable(getattr(cur_exec, "claim_session", None)):
            cur_exec.claim_session(cur_patcher)
        if cur_dm is not None:
            _install_direct_forward_wrappers(cur_dm, cur_plan, cur_exec)
        cur_exec.start_pool()

    def _on_cleanup(cur_patcher: Any) -> None:
        cur_exec = cur_patcher.model_options.get("pipeline_parallel_executor") or executor
        if callable(getattr(cur_exec, "is_session_owner", None)) and not cur_exec.is_session_owner(cur_patcher):
            return
        try:
            cur_plan = getattr(cur_patcher, "shard_plan", None) or plan
            active_devs = (
                cur_plan.active_devices()
                if (cur_plan is not None and callable(getattr(cur_plan, "active_devices", None)))
                else None
            )
            if active_devs and len(active_devs) >= 2:
                from modules_forge import multigpu as _mg

                _mg._log_multigpu_vram_summary("post_sample", active_devs)
        except Exception:
            pass
        cur_exec.stop_pool()

    def _on_detach(cur_patcher: Any, unpatch_all: bool = True) -> None:
        cur_exec = cur_patcher.model_options.get("pipeline_parallel_executor") or executor
        if not unpatch_all and callable(getattr(cur_exec, "is_session_owner", None)) and not cur_exec.is_session_owner(cur_patcher):
            return
        cur_exec.stop_pool()

    if callable(getattr(cloned, "remove_callbacks_with_key", None)):
        cloned.remove_callbacks_with_key(CallbacksMP.ON_PRE_RUN, PP_CALLBACK_KEY)
        cloned.remove_callbacks_with_key(CallbacksMP.ON_CLEANUP, PP_CALLBACK_KEY)
        cloned.remove_callbacks_with_key(CallbacksMP.ON_DETACH, PP_CALLBACK_KEY)

    if callable(getattr(cloned, "add_callback_with_key", None)):
        cloned.add_callback_with_key(CallbacksMP.ON_PRE_RUN, PP_CALLBACK_KEY, _on_pre_run)
        cloned.add_callback_with_key(CallbacksMP.ON_CLEANUP, PP_CALLBACK_KEY, _on_cleanup)
        cloned.add_callback_with_key(CallbacksMP.ON_DETACH, PP_CALLBACK_KEY, _on_detach)

    if callable(getattr(cloned, "remove_wrappers_with_key", None)):
        cloned.remove_wrappers_with_key(WrappersMP.CALC_COND_BATCH, PP_CALLBACK_KEY)
    if callable(getattr(cloned, "add_wrapper_with_key", None)):
        cloned.add_wrapper_with_key(WrappersMP.CALC_COND_BATCH, PP_CALLBACK_KEY, _pp_calc_cond_batch_wrapper)

    logger.info(
        "Pipeline Parallel (Tier 2): family=%s stages=%s ranges=%s hybrid_vbar=%s microbatch=%s",
        plan.family,
        [str(d) for d in plan.stage_devices],
        plan.stage_ranges,
        plan.hybrid_vbar,
        eff_mb_mode,
    )
    return cloned


def unshard_diffusion_model(patcher: Any) -> None:
    """Cleanly restore a PP-sharded diffusion *patcher* back to unsharded state."""
    if patcher is None:
        return

    opts = getattr(patcher, "model_options", None)
    executor = None
    if isinstance(opts, dict):
        executor = opts.pop("pipeline_parallel_executor", None)
        opts.pop("pipeline_parallel_plan", None)
        opts.pop("pipeline_parallel_microbatch", None)

    if executor is not None:
        executor.stop_pool()
        executor.clear_compiled_stages()

    if callable(getattr(patcher, "remove_callbacks_with_key", None)):
        patcher.remove_callbacks_with_key(CallbacksMP.ON_PRE_RUN, PP_CALLBACK_KEY)
        patcher.remove_callbacks_with_key(CallbacksMP.ON_CLEANUP, PP_CALLBACK_KEY)
        patcher.remove_callbacks_with_key(CallbacksMP.ON_DETACH, PP_CALLBACK_KEY)

    if callable(getattr(patcher, "remove_wrappers_with_key", None)):
        patcher.remove_wrappers_with_key(WrappersMP.CALC_COND_BATCH, PP_CALLBACK_KEY)

    dm = _extract_diffusion_model(patcher)
    _restore_direct_forward_wrappers(dm)

    old_plan = getattr(patcher, "shard_plan", None)
    if hasattr(patcher, "shard_plan"):
        patcher.shard_plan = None

    # Move only weights parked on secondary GPU devices back to primary load device when safe
    # (never pull CPU-offloaded/pinned lowvram tensors onto GPU via dm.to(), and offload to CPU
    # instead of spiking primary CUDA VRAM when hybrid/lowvram is active or free VRAM is tight).
    if dm is not None and old_plan is not None:
        primary_dev = _normalize_device(getattr(patcher, "load_device", None))
        if primary_dev is None and old_plan.stage_devices:
            primary_dev = old_plan.stage_devices[0]
        can_move = primary_dev is not None and (primary_dev.type != "cuda" or _cuda_ready(primary_dev))
        if can_move:
            target_dev = primary_dev
            if primary_dev.type == "cuda":
                secondary_bytes = 0
                for mod in dm.modules():
                    for param in mod._parameters.values():
                        if param is not None and not getattr(param, "is_meta", False):
                            if param.device.type == "cuda" and param.device != primary_dev:
                                secondary_bytes += param.numel() * param.element_size()
                    for buf in mod._buffers.values():
                        if buf is not None and not getattr(buf, "is_meta", False):
                            if buf.device.type == "cuda" and buf.device != primary_dev:
                                secondary_bytes += buf.numel() * buf.element_size()
                if secondary_bytes > 0:
                    inner_model = getattr(patcher, "model", None)
                    try:
                        free_primary = int(comfy.model_management.get_free_memory(primary_dev))
                    except Exception:
                        free_primary = 0
                    need_cpu_offload = (
                        bool(getattr(old_plan, "hybrid_vbar", False))
                        or bool(getattr(inner_model, "model_lowvram", False))
                        or secondary_bytes > free_primary
                    )
                    if need_cpu_offload:
                        offload_dev = _normalize_device(getattr(patcher, "offload_device", None)) or torch.device("cpu")
                        is_dyn = callable(getattr(patcher, "is_dynamic", None)) and patcher.is_dynamic()
                        if callable(getattr(patcher, "unpatch_model", None)) and not is_dyn:
                            patcher.unpatch_model(offload_dev, unpatch_weights=True)
                            return
                        target_dev = offload_dev

            moved_any = False
            with torch.no_grad():
                for mod in dm.modules():
                    for p_name, param in list(mod._parameters.items()):
                        if param is None or getattr(param, "is_meta", False):
                            continue
                        if param.device != target_dev and (target_dev.type == "cpu" or param.device.type == target_dev.type):
                            if target_dev.type == "cpu" and param.device.type != "cuda":
                                continue
                            param.data = param.data.to(target_dev)
                            moved_any = True
                    for b_name, buf in list(mod._buffers.items()):
                        if buf is None or getattr(buf, "is_meta", False):
                            continue
                        if buf.device != target_dev and (target_dev.type == "cpu" or buf.device.type == target_dev.type):
                            if target_dev.type == "cpu" and buf.device.type != "cuda":
                                continue
                            mod._buffers[b_name] = buf.to(target_dev)
                            moved_any = True
            if moved_any:
                inner_model = getattr(patcher, "model", None)
                per_dev = getattr(inner_model, "model_loaded_weight_memory_per_device", None)
                if isinstance(per_dev, dict):
                    if target_dev == primary_dev:
                        total = sum(per_dev.values())
                        per_dev.clear()
                        if total > 0:
                            per_dev[primary_dev] = total
                    else:
                        for d_key in list(per_dev.keys()):
                            if getattr(d_key, "type", None) == "cuda" and d_key != primary_dev:
                                per_dev.pop(d_key, None)


__all__ = [
    "DEFAULT_RESERVE_BYTES",
    "PP_CALLBACK_KEY",
    "PPShardPlan",
    "ShardedRefKV",
    "DeviceTensorCache",
    "PipelineStageModule",
    "DiffusionStageAdapter",
    "MOSSStageAdapter",
    "FluxStageAdapter",
    "Flux3StageAdapter",
    "QwenImageStageAdapter",
    "QwenImage21StageAdapter",
    "Krea2StageAdapter",
    "AnimaStageAdapter",
    "WanStageAdapter",
    "LTXVStageAdapter",
    "LTXAVStageAdapter",
    "UNetStageAdapter",
    "Ideogram4StageAdapter",
    "MiniMaxH3StageAdapter",
    "AceMusicFlashStageAdapter",
    "PPExecutor",
    "partition_blocks_by_bytes",
    "detect_diffusion_family",
    "supports_pp_diffusion",
    "supports_model",
    "build_diffusion_pp_plan",
    "build_stage_adapter",
    "scatter_control_residuals",
    "apply_pipeline_parallel",
    "unshard_diffusion_model",
    "_move_payload_to_device",
]
