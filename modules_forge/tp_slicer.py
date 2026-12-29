"""Tier 3 Tensor Parallelism Planner, Zero-Dequantization Weight Slicer, and Patch Slicer.

Provides:
- `TPPartition`: Per-rank head, KV-head (sharded or replicated), and FFN partition plan.
- `TPPlanner`: Alignment resolution and symmetric / asymmetric (heterogeneous GPU) TP
  partitioning with GQA divisibility, MQA/GQA KV replication, and `% 256` / `% 128` alignment.
- `TPWeightSlicer`: Zero-dequantization ColumnParallel / RowParallel / fused de-interleaving
  weight & bias slicer for Dense BF16/FP16/FP32, FP8 (`TensorCoreFP8*Layout`),
  `int8_convrot` (`TensorWiseINT8Layout`), `convrot_w4a4` (`TensorCoreConvRotW4A4Layout`),
  `w3a8`/`w4a8`/`w5a8`/`w6a8` (`AsymW4A8Int8Layout`, bit-planar + transposed `correction`),
  `NVFP4` (`TensorCoreNVFP4Layout`), `MXFP8` (`TensorCoreMXFP8Layout`), `GGUF` (`GGMLTensor`),
  and `SDNQ` (`SDNQLayout`).
- `TPPatchSlicer`: LoRA, DoRA (including RowParallel exact global-norm folding), fused-projection
  `offset` remapping, `diff`/`diff_b`/`set`, LoHa/LoKr CPU delta materialization, and SDNQ
  side-channel slicing.

All operations are pure tensor/CPU-safe and perform zero live GPU / CUDA / NVML queries.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Iterable

import torch


# ---------------------------------------------------------------------------
# Alignment constants & format classifiers
# ---------------------------------------------------------------------------

_GGUF_K_256_FORMATS: frozenset[str] = frozenset({
    "q2_k",
    "q3_k",
    "q4_k",
    "q5_k",
    "q6_k",
    "q8_k",
    "iq1_s",
    "iq1_m",
    "iq2_xxs",
    "iq2_xs",
    "iq2_s",
    "iq3_xxs",
    "iq3_s",
    "iq4_xs",
})

_GGUF_LEGACY_32_FORMATS: frozenset[str] = frozenset({
    "q4_0",
    "q4_1",
    "q5_0",
    "q5_1",
    "q8_0",
    "q8_1",
    "iq4_nl",
})

_CONVROT_256_TOKENS: tuple[str, ...] = (
    "convrot",
    "w3a8",
    "w4a8",
    "w5a8",
    "w6a8",
    "asymw4a8",
    "hadamard",
)

_FP8_LAYOUT_NAMES: frozenset[str] = frozenset({
    "TensorCoreFP8Layout",
    "TensorCoreFP8E4M3Layout",
    "TensorCoreFP8E5M2Layout",
})


def _normalize_parallel(parallel: str) -> str:
    s = str(parallel).strip().lower()
    if s in ("col", "column", "column_parallel", "0"):
        return "col"
    if s in ("row", "row_parallel", "1"):
        return "row"
    raise ValueError(f"Unsupported parallel mode {parallel!r}; expected 'col' or 'row'")


def _is_quantized_tensor(obj: Any) -> bool:
    if not isinstance(obj, torch.Tensor):
        return False
    return hasattr(obj, "_qdata") and hasattr(obj, "_layout_cls") and hasattr(obj, "_params")


def _is_ggml_tensor(obj: Any) -> bool:
    if not isinstance(obj, torch.Tensor):
        return False
    return hasattr(obj, "tensor_type") and hasattr(obj, "tensor_shape")


def _unwrap_plain_tensor(t: torch.Tensor) -> torch.Tensor:
    """Return a plain detached tensor view for non-quantized / non-GGML tensors."""
    if isinstance(t, torch.nn.Parameter):
        return t.data.detach()
    return t.detach()


def _divisors_descending(n: int) -> list[int]:
    if n <= 1:
        return [1]
    small: list[int] = []
    large: list[int] = []
    limit = int(math.isqrt(n))
    for d in range(1, limit + 1):
        if n % d == 0:
            small.append(d)
            other = n // d
            if other != d:
                large.append(other)
    return large + list(reversed(small))


def _ranges_from_splits(splits: list[int]) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    cursor = 0
    for s in splits:
        ranges.append((cursor, cursor + s))
        cursor += s
    return ranges


def _apportion_quanta(total_quanta: int, weights: list[float], min_each: int = 1) -> list[int]:
    """Apportion `total_quanta` integer units across ranks proportionally to `weights`.

    Uses Hamilton (largest-remainder) apportionment while guaranteeing every rank gets
    at least `min_each` quanta and `sum(alloc) == total_quanta`.
    """
    k = len(weights)
    if k == 0:
        raise ValueError("weights must be non-empty")
    if total_quanta < min_each * k:
        raise ValueError(
            f"Cannot apportion total_quanta={total_quanta} across {k} ranks with min_each={min_each}"
        )
    if k == 1:
        return [total_quanta]

    w_sum = sum(weights)
    ideals = [total_quanta * (w / w_sum) for w in weights]
    alloc = [max(min_each, int(math.floor(x))) for x in ideals]

    cur = sum(alloc)
    if cur < total_quanta:
        rem = total_quanta - cur
        order = sorted(
            range(k),
            key=lambda i: (ideals[i] - alloc[i], weights[i], -i),
            reverse=True,
        )
        for idx in order[:rem]:
            alloc[idx] += 1
    elif cur > total_quanta:
        excess = cur - total_quanta
        while excess > 0:
            candidates = [i for i in range(k) if alloc[i] > min_each]
            candidates.sort(key=lambda i: (ideals[i] - alloc[i], -weights[i], i))
            alloc[candidates[0]] -= 1
            excess -= 1

    return alloc


# ---------------------------------------------------------------------------
# 1. TPPartition & TPPlanner
# ---------------------------------------------------------------------------


@dataclass
class TPPartition:
    """Per-rank Tensor Parallelism partition plan (supports both uniform and asymmetric TP)."""

    devices: list[torch.device]
    world_size: int
    head_dim: int
    head_splits: list[int]
    head_ranges: list[tuple[int, int]]
    kv_splits: list[int]
    kv_ranges: list[tuple[int, int]]
    kv_replicated: bool
    ffn_splits: list[int]
    ffn_ranges: list[tuple[int, int]]
    alignment: int

    def hidden_ranges(self) -> list[tuple[int, int]]:
        """Return global hidden-channel `[c0, c1)` slices for Q / O projections."""
        return [(h0 * self.head_dim, h1 * self.head_dim) for h0, h1 in self.head_ranges]

    def hidden_splits(self) -> list[int]:
        """Return local hidden-channel widths `H_r * head_dim` per rank."""
        return [h * self.head_dim for h in self.head_splits]

    def kv_hidden_ranges(self, kv_head_dim: int | None = None) -> list[tuple[int, int]]:
        """Return global KV-channel `[c0, c1)` slices per rank."""
        d = self.head_dim if kv_head_dim is None else int(kv_head_dim)
        return [(k0 * d, k1 * d) for k0, k1 in self.kv_ranges]


class TPPlanner:
    """Computes aligned, GQA-valid, symmetric or asymmetric TP partitions."""

    @staticmethod
    def _alignment_for_single(fmt: Any) -> int:
        if fmt is None:
            return 1

        # Handle live QuantizedTensor or GGMLTensor objects gracefully if passed.
        if _is_quantized_tensor(fmt):
            layout_name = str(getattr(fmt, "_layout_cls", ""))
            params = getattr(fmt, "_params", None)
            if layout_name == "TensorWiseINT8Layout":
                if getattr(params, "convrot", False):
                    return int(getattr(params, "convrot_groupsize", 256) or 256)
                return 16
            if layout_name in ("AsymW4A8Int8Layout", "TensorCoreConvRotW4A4Layout"):
                return int(getattr(params, "convrot_groupsize", 256) or 256)
            if layout_name in ("TensorCoreNVFP4Layout", "TensorCoreMXFP8Layout"):
                return 128
            if layout_name in _FP8_LAYOUT_NAMES:
                return 16
            if layout_name == "SDNQLayout":
                deq = getattr(params, "dequantizer", None)
                if deq is None:
                    return 1
                gs = int(getattr(deq, "group_size", 0) or 0)
                gs = gs if gs > 0 else 1
                had = (
                    int(getattr(deq, "hadamard_group_size", 256) or 256)
                    if getattr(deq, "use_hadamard", False)
                    else 1
                )
                pack_a = (
                    8 // math.gcd(8, int(getattr(deq, "num_bits", 8) or 8))
                    if getattr(deq, "is_packed", False)
                    else 1
                )
                return math.lcm(gs, had, pack_a)
            return TPPlanner._alignment_for_single(layout_name)

        if _is_ggml_tensor(fmt):
            qtype = getattr(fmt, "tensor_type", None)
            if qtype is not None:
                try:
                    import gguf

                    if qtype in gguf.GGML_QUANT_SIZES:
                        return int(gguf.GGML_QUANT_SIZES[qtype][0])
                except Exception:
                    pass
                return TPPlanner._alignment_for_single(getattr(qtype, "name", str(qtype)))
            return 1

        # Enum-like GGMLQuantizationType
        if hasattr(fmt, "name") and not isinstance(fmt, str):
            try:
                import gguf

                if fmt in gguf.GGML_QUANT_SIZES:
                    return int(gguf.GGML_QUANT_SIZES[fmt][0])
            except Exception:
                pass
            fmt = fmt.name

        text = str(fmt).strip().lower()
        if not text:
            return 1

        # 256-aligned formats: ConvRot layouts & GGUF K-quants
        if any(tok in text for tok in _CONVROT_256_TOKENS):
            return 256
        if text in _GGUF_K_256_FORMATS:
            return 256
        for kfmt in _GGUF_K_256_FORMATS:
            if kfmt in text:
                return 256

        # 128-aligned formats: NVFP4 / MXFP8 (must precede generic fp8 check!)
        if "nvfp4" in text or "mxfp8" in text:
            return 128

        # 32-aligned formats: GGUF legacy quants
        if text in _GGUF_LEGACY_32_FORMATS:
            return 32
        for lfmt in _GGUF_LEGACY_32_FORMATS:
            if lfmt in text:
                return 32

        # Dynamic lookup in gguf.GGML_QUANT_SIZES for any other GGUF type name
        try:
            import gguf

            upper = text.upper()
            if hasattr(gguf.GGMLQuantizationType, upper):
                qtype = getattr(gguf.GGMLQuantizationType, upper)
                if qtype in gguf.GGML_QUANT_SIZES:
                    bs = int(gguf.GGML_QUANT_SIZES[qtype][0])
                    if bs > 1:
                        return bs
        except Exception:
            pass

        # 16-aligned formats: FP8
        if "fp8" in text or "float8" in text:
            return 16

        return 1

    @classmethod
    def required_alignment(cls, quant_formats: Iterable[Any]) -> int:
        """Return the minimum channel alignment required across `quant_formats`.

        Returns:
            256 for any ConvRot or GGUF K-quant format;
            128 for NVFP4 / MXFP8;
            32 for GGUF legacy quants (Q4_0..Q8_0, IQ4_NL);
            16 for FP8;
            1 otherwise (dense BF16/FP16/FP32 or empty).
        """
        if quant_formats is None:
            return 1
        if isinstance(quant_formats, (str, torch.Tensor)):
            quant_formats = (quant_formats,)
        req = 1
        for fmt in quant_formats:
            a = cls._alignment_for_single(fmt)
            if a > req:
                req = a
        return req

    @staticmethod
    def detect_quant_formats(module: torch.nn.Module) -> set[str]:
        """Inspect a module tree and return canonical quantization format tags (CPU-safe)."""
        found: set[str] = set()
        if module is None:
            return found
        for sub in module.modules():
            w = getattr(sub, "weight", None)
            if w is None:
                continue
            if _is_quantized_tensor(w):
                layout = str(getattr(w, "_layout_cls", ""))
                params = getattr(w, "_params", None)
                if layout == "TensorWiseINT8Layout":
                    if getattr(params, "convrot", False):
                        found.add("int8_convrot")
                    else:
                        found.add("int8_tensorwise")
                elif layout == "TensorCoreConvRotW4A4Layout":
                    found.add("convrot_w4a4")
                elif layout == "AsymW4A8Int8Layout":
                    found.add("asym_w4a8_int8")
                elif layout == "TensorCoreNVFP4Layout":
                    found.add("nvfp4")
                elif layout == "TensorCoreMXFP8Layout":
                    found.add("mxfp8")
                elif layout in _FP8_LAYOUT_NAMES:
                    found.add("float8_e4m3fn" if "E5M2" not in layout else "float8_e5m2")
                elif layout == "SDNQLayout":
                    deq = getattr(params, "dequantizer", None)
                    if deq is not None and getattr(deq, "use_hadamard", False):
                        found.add("sdnq_hadamard")
                    else:
                        found.add("sdnq")
                elif layout:
                    found.add(layout)
            elif _is_ggml_tensor(w):
                qtype = getattr(w, "tensor_type", None)
                if qtype is not None:
                    found.add(getattr(qtype, "name", str(qtype)))
        return found

    @staticmethod
    def _try_partition_heads(
        *,
        world_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        weights: list[float],
        align: int,
    ) -> tuple[list[int], list[tuple[int, int]], list[int], list[tuple[int, int]], bool] | None:
        """Try to partition Q and KV heads across `world_size` ranks with `H_r * head_dim % align == 0`.

        Returns `(head_splits, head_ranges, kv_splits, kv_ranges, kv_replicated)` or `None`
        if no valid partition exists at alignment `align`.
        """
        gqa_ratio = num_heads // num_kv_heads
        head_quantum = align // math.gcd(align, head_dim)

        # Case 1: Normal GQA / MHA sharding without KV replication (num_kv_heads >= world_size).
        if num_kv_heads >= world_size:
            kv_quantum = align // math.gcd(align, gqa_ratio * head_dim)
            if num_kv_heads % kv_quantum == 0 and (num_kv_heads // kv_quantum) >= world_size:
                total_kv_quanta = num_kv_heads // kv_quantum
                kv_quanta_splits = _apportion_quanta(total_kv_quanta, weights, min_each=1)
                kv_splits = [q * kv_quantum for q in kv_quanta_splits]
                kv_ranges = _ranges_from_splits(kv_splits)
                head_splits = [kv * gqa_ratio for kv in kv_splits]
                head_ranges = _ranges_from_splits(head_splits)
                return head_splits, head_ranges, kv_splits, kv_ranges, False

        # Case 2: MQA (num_kv_heads == 1) -> replicate the single KV head across all ranks.
        if num_kv_heads == 1:
            if num_heads % head_quantum == 0 and (num_heads // head_quantum) >= world_size:
                total_h_quanta = num_heads // head_quantum
                h_quanta_splits = _apportion_quanta(total_h_quanta, weights, min_each=1)
                head_splits = [q * head_quantum for q in h_quanta_splits]
                head_ranges = _ranges_from_splits(head_splits)
                kv_splits = [1] * world_size
                kv_ranges = [(0, 1)] * world_size
                return head_splits, head_ranges, kv_splits, kv_ranges, world_size > 1
            return None

        # Case 3: Small-KV GQA replication (1 < num_kv_heads < world_size, or normal GQA couldn't
        # satisfy kv_quantum because num_kv_heads < world_size * kv_quantum).
        # Group ranks into contiguous buckets, one bucket per KV head (when world_size >= num_kv_heads),
        # so every rank's Q heads come from a single owning KV head (exact local GQA repeat_interleave!).
        if world_size > num_kv_heads and gqa_ratio % head_quantum == 0:
            quanta_per_kv = gqa_ratio // head_quantum
            # Assign how many ranks share each KV head (proportional to rank weights, >= 1, <= quanta_per_kv).
            # Walk contiguous partitions of ranks into `num_kv_heads` buckets minimizing max per-rank Q load
            # relative to weight. For typical K <= 16 this exact DP is microseconds.
            if world_size <= num_kv_heads * quanta_per_kv:
                # DP over (kv_idx, rank_end) minimizing sum of squared load/weight imbalances.
                inf = float("inf")
                w_total = sum(weights)
                ideal_q_per_rank = [num_heads * (w / w_total) for w in weights]

                dp = [[inf] * (world_size + 1) for _ in range(num_kv_heads + 1)]
                back: list[list[int]] = [[-1] * (world_size + 1) for _ in range(num_kv_heads + 1)]
                bucket_alloc: dict[tuple[int, int], list[int]] = {}
                dp[0][0] = 0.0

                for kv_i in range(1, num_kv_heads + 1):
                    min_r_end = kv_i
                    max_r_end = world_size - (num_kv_heads - kv_i)
                    for r_end in range(min_r_end, max_r_end + 1):
                        lo_prev = max(kv_i - 1, r_end - quanta_per_kv)
                        hi_prev = r_end - 1
                        for r_start in range(lo_prev, hi_prev + 1):
                            if dp[kv_i - 1][r_start] == inf:
                                continue
                            sub_w = weights[r_start:r_end]
                            q_alloc = _apportion_quanta(quanta_per_kv, sub_w, min_each=1)
                            h_alloc = [q * head_quantum for q in q_alloc]
                            cost = sum(
                                (h_alloc[j] - ideal_q_per_rank[r_start + j]) ** 2
                                for j in range(r_end - r_start)
                            )
                            cand = dp[kv_i - 1][r_start] + cost
                            if cand < dp[kv_i][r_end]:
                                dp[kv_i][r_end] = cand
                                back[kv_i][r_end] = r_start
                                bucket_alloc[(kv_i, r_end)] = h_alloc

                if dp[num_kv_heads][world_size] < inf:
                    head_splits = [0] * world_size
                    kv_splits = [1] * world_size
                    kv_ranges: list[tuple[int, int]] = [(0, 0)] * world_size
                    r_end = world_size
                    for kv_i in range(num_kv_heads, 0, -1):
                        r_start = back[kv_i][r_end]
                        h_alloc = bucket_alloc[(kv_i, r_end)]
                        for j, r in enumerate(range(r_start, r_end)):
                            head_splits[r] = h_alloc[j]
                            kv_ranges[r] = (kv_i - 1, kv_i)
                        r_end = r_start
                    head_ranges = _ranges_from_splits(head_splits)
                    return head_splits, head_ranges, kv_splits, kv_ranges, True

        return None

    @classmethod
    def plan_partition(
        cls,
        devices: list[torch.device],
        *,
        num_heads: int,
        head_dim: int,
        ffn_dim: int,
        num_kv_heads: int | None = None,
        balance_mode: str = "auto",
        device_weights: list[float] | None = None,
        quant_formats: Iterable[Any] = (),
        alignment: int | None = None,
    ) -> TPPartition:
        """Compute a `TPPartition` across `devices` supporting uniform and asymmetric TP.

        Guarantees:
        - `sum(head_splits) == num_heads` and `sum(ffn_splits) == ffn_dim`
        - Every rank gets at least 1 head and positive FFN slice
        - GQA divisibility (`H_r = g * KV_r`) when `num_kv_heads >= world_size`, or exact
          single-KV-head replication mapping when `world_size > num_kv_heads`
        - Channel alignment `H_r * head_dim % A == 0` and `F_r % A == 0` at the largest valid
          divisor `A` of the required/requested alignment.
        """
        dev_list = [torch.device(d) for d in devices]
        world_size = len(dev_list)
        if world_size < 1:
            raise ValueError("devices must contain at least 1 device")
        if num_heads < 1 or head_dim < 1 or ffn_dim < 1:
            raise ValueError(
                f"Invalid transformer dims: num_heads={num_heads}, head_dim={head_dim}, ffn_dim={ffn_dim}"
            )
        if world_size > num_heads:
            raise ValueError(f"world_size={world_size} exceeds num_heads={num_heads}")
        if world_size > ffn_dim:
            raise ValueError(f"world_size={world_size} exceeds ffn_dim={ffn_dim}")

        kv_heads = num_heads if num_kv_heads is None else int(num_kv_heads)
        if kv_heads < 1 or num_heads % kv_heads != 0:
            raise ValueError(
                f"num_heads={num_heads} must be a positive multiple of num_kv_heads={kv_heads}"
            )

        mode = str(balance_mode or "auto").strip().lower()
        if mode == "uniform" or device_weights is None:
            weights = [1.0] * world_size
        else:
            if len(device_weights) != world_size:
                raise ValueError(
                    f"len(device_weights)={len(device_weights)} must equal world_size={world_size}"
                )
            weights = [float(w) for w in device_weights]
            if any(w <= 0.0 or not math.isfinite(w) for w in weights):
                raise ValueError(f"device_weights must be finite positive numbers, got {device_weights}")

        hidden_dim = num_heads * head_dim
        min_dim = min(hidden_dim, ffn_dim)

        if alignment is not None:
            target_align = max(1, int(alignment))
        else:
            req = cls.required_alignment(quant_formats)
            if req > 1:
                target_align = req
            else:
                target_align = 16 if min_dim >= 16 else 1

        chosen_align = 1
        head_result = None
        ffn_splits: list[int] | None = None

        for cand in _divisors_descending(target_align):
            if ffn_dim % cand != 0 or (ffn_dim // cand) < world_size:
                continue
            res = cls._try_partition_heads(
                world_size=world_size,
                num_heads=num_heads,
                num_kv_heads=kv_heads,
                head_dim=head_dim,
                weights=weights,
                align=cand,
            )
            if res is None:
                continue
            chosen_align = cand
            head_result = res
            ffn_quanta = _apportion_quanta(ffn_dim // cand, weights, min_each=1)
            ffn_splits = [q * cand for q in ffn_quanta]
            break

        if head_result is None or ffn_splits is None:
            raise ValueError(
                f"Unable to partition heads={num_heads}, kv_heads={kv_heads}, head_dim={head_dim}, "
                f"ffn_dim={ffn_dim} across world_size={world_size}"
            )

        head_splits, head_ranges, kv_splits, kv_ranges, kv_replicated = head_result
        ffn_ranges = _ranges_from_splits(ffn_splits)

        return TPPartition(
            devices=dev_list,
            world_size=world_size,
            head_dim=head_dim,
            head_splits=head_splits,
            head_ranges=head_ranges,
            kv_splits=kv_splits,
            kv_ranges=kv_ranges,
            kv_replicated=kv_replicated,
            ffn_splits=ffn_splits,
            ffn_ranges=ffn_ranges,
            alignment=chosen_align,
        )


# ---------------------------------------------------------------------------
# 2. TPWeightSlicer (Zero-Dequantization Slicing for ALL Quantization Formats)
# ---------------------------------------------------------------------------


def _validate_segments(segments: list[tuple[int, int]], dim_size: int, axis_name: str) -> list[tuple[int, int]]:
    if not segments:
        raise ValueError("segments must be non-empty")
    out: list[tuple[int, int]] = []
    for seg in segments:
        s, e = int(seg[0]), int(seg[1])
        if s < 0 or e <= s or e > dim_size:
            raise ValueError(f"Invalid {axis_name} slice ({s}, {e}) for dim size {dim_size}")
        out.append((s, e))
    return out


class TPWeightSlicer:
    """Zero-dequantization weight & bias slicer for Dense, FP8, INT8 ConvRot, W4A4 ConvRot,
    AsymW4A8Int8 (w3/4/5/6a8), NVFP4, MXFP8, GGUF (`GGMLTensor`), and SDNQ (`SDNQLayout`).
    """

    @classmethod
    def slice_weight(
        cls,
        weight: torch.Tensor,
        *,
        axis: int,
        start: int,
        end: int,
    ) -> torch.Tensor:
        """Slice a 2D weight matrix along `axis=0` (ColumnParallel) or `axis=1` (RowParallel)."""
        if axis not in (0, 1):
            raise ValueError(f"axis must be 0 or 1, got {axis}")
        return cls._slice_segments(weight, axis=axis, segments=[(int(start), int(end))])

    @staticmethod
    def slice_bias(
        bias: torch.Tensor | None,
        *,
        parallel: str,
        start: int,
        end: int,
        rank: int,
    ) -> torch.Tensor | None:
        """Slice a 1D bias tensor: Col slices `[start:end]`; Row keeps bias ONLY on `rank == 0`."""
        if bias is None:
            return None
        mode = _normalize_parallel(parallel)
        if mode == "col":
            if _is_ggml_tensor(bias):
                raw = bias.as_subclass(torch.Tensor)
                sliced = torch.Tensor.clone(raw[start:end]).contiguous()
                return type(bias)(
                    sliced,
                    tensor_type=getattr(bias, "tensor_type", None),
                    tensor_shape=torch.Size((end - start,)),
                )
            return _unwrap_plain_tensor(bias)[start:end].contiguous()
        # RowParallel: keep bias strictly on rank 0 to avoid multiplying bias by world_size after AR.
        if rank == 0:
            if _is_ggml_tensor(bias):
                raw = bias.as_subclass(torch.Tensor)
                cloned = torch.Tensor.clone(raw).contiguous()
                return type(bias)(
                    cloned,
                    tensor_type=getattr(bias, "tensor_type", None),
                    tensor_shape=getattr(bias, "tensor_shape", cloned.shape),
                )
            return _unwrap_plain_tensor(bias).clone().contiguous()
        return None

    @staticmethod
    def slice_pre_quant_scale(
        pre_quant_scale: torch.Tensor | None,
        *,
        parallel: str,
        start: int = 0,
        end: int = 0,
        segments: list[tuple[int, int]] | None = None,
    ) -> torch.Tensor | None:
        """Slice optional AWQ/NVFP4 `pre_quant_scale [K]`: replicate on Col, slice `[k0:k1]` on Row."""
        if pre_quant_scale is None:
            return None
        pqs = _unwrap_plain_tensor(pre_quant_scale)
        mode = _normalize_parallel(parallel)
        if mode == "col":
            return pqs.clone().contiguous()
        if segments is not None:
            segs = _validate_segments(segments, pqs.shape[0], "pre_quant_scale")
            if len(segs) == 1:
                s, e = segs[0]
                return pqs[s:e].contiguous()
            return torch.cat([pqs[s:e] for s, e in segs], dim=0).contiguous()
        return pqs[start:end].contiguous()

    @classmethod
    def slice_fused_col(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        segments: list[tuple[int, int]],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """De-interleave and slice a fused ColumnParallel projection (e.g. `[Q|K|V]`, `[gate|up]`)."""
        sliced_w = cls._slice_segments(weight, axis=0, segments=segments)
        if bias is None:
            sliced_b = None
        else:
            b = _unwrap_plain_tensor(bias) if not _is_ggml_tensor(bias) else bias.as_subclass(torch.Tensor)
            segs = _validate_segments(segments, b.shape[0], "bias")
            if len(segs) == 1:
                sliced_b = cls.slice_bias(bias, parallel="col", start=segs[0][0], end=segs[0][1], rank=0)
            else:
                cat_b = torch.cat([torch.Tensor.clone(b[s:e]) for s, e in segs], dim=0).contiguous()
                if _is_ggml_tensor(bias):
                    sliced_b = type(bias)(
                        cat_b,
                        tensor_type=getattr(bias, "tensor_type", None),
                        tensor_shape=torch.Size((cat_b.shape[0],)),
                    )
                else:
                    sliced_b = cat_b
        return sliced_w, sliced_b

    @classmethod
    def slice_fused_row(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        segments: list[tuple[int, int]],
        rank: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """De-interleave and slice a fused RowParallel projection (e.g. Flux `SingleStreamBlock.linear2`)."""
        sliced_w = cls._slice_segments(weight, axis=1, segments=segments)
        sliced_b = cls.slice_bias(bias, parallel="row", start=0, end=0, rank=rank)
        return sliced_w, sliced_b

    # -----------------------------------------------------------------------
    # Internal format-specific zero-dequant slicers
    # -----------------------------------------------------------------------

    @classmethod
    def _slice_segments(
        cls,
        weight: torch.Tensor,
        *,
        axis: int,
        segments: list[tuple[int, int]],
    ) -> torch.Tensor:
        if _is_quantized_tensor(weight):
            return cls._slice_quantized(weight, axis=axis, segments=segments)
        if _is_ggml_tensor(weight):
            return cls._slice_ggml(weight, axis=axis, segments=segments)
        return cls._slice_dense(weight, axis=axis, segments=segments)

    @staticmethod
    def _slice_dense(
        weight: torch.Tensor,
        *,
        axis: int,
        segments: list[tuple[int, int]],
    ) -> torch.Tensor:
        w = _unwrap_plain_tensor(weight)
        segs = _validate_segments(segments, w.shape[axis], f"axis={axis}")
        if len(segs) == 1:
            s, e = segs[0]
            return (w[s:e] if axis == 0 else w[:, s:e]).contiguous()
        parts = [w[s:e] if axis == 0 else w[:, s:e] for s, e in segs]
        return torch.cat(parts, dim=axis).contiguous()

    @classmethod
    def _slice_quantized(
        cls,
        weight: Any,
        *,
        axis: int,
        segments: list[tuple[int, int]],
    ) -> Any:
        layout_name = str(weight._layout_cls)
        if layout_name in _FP8_LAYOUT_NAMES:
            return cls._slice_fp8(weight, axis=axis, segments=segments)
        if layout_name == "TensorWiseINT8Layout":
            return cls._slice_int8(weight, axis=axis, segments=segments)
        if layout_name == "TensorCoreConvRotW4A4Layout":
            return cls._slice_convrot_w4a4(weight, axis=axis, segments=segments)
        if layout_name == "AsymW4A8Int8Layout":
            return cls._slice_asym_w4a8(weight, axis=axis, segments=segments)
        if layout_name == "TensorCoreNVFP4Layout":
            return cls._slice_nvfp4(weight, axis=axis, segments=segments)
        if layout_name == "TensorCoreMXFP8Layout":
            return cls._slice_mxfp8(weight, axis=axis, segments=segments)
        if layout_name == "SDNQLayout":
            return cls._slice_sdnq(weight, axis=axis, segments=segments)
        raise NotImplementedError(f"TPWeightSlicer does not support quantized layout {layout_name!r}")

    @staticmethod
    def _slice_fp8(weight: Any, *, axis: int, segments: list[tuple[int, int]]) -> Any:
        from comfy_kitchen.tensor.base import QuantizedTensor

        params = weight._params
        n, k = params.orig_shape
        segs = _validate_segments(segments, n if axis == 0 else k, f"FP8 axis={axis}")
        qdata = weight._qdata
        if len(segs) == 1:
            s, e = segs[0]
            new_qdata = (qdata[s:e, :] if axis == 0 else qdata[:, s:e]).contiguous()
        else:
            new_qdata = torch.cat(
                [qdata[s:e, :] if axis == 0 else qdata[:, s:e] for s, e in segs],
                dim=axis,
            ).contiguous()
        new_shape = (new_qdata.shape[0], k) if axis == 0 else (n, new_qdata.shape[1])
        new_params = dataclasses.replace(params, orig_shape=new_shape)
        return QuantizedTensor(new_qdata, weight._layout_cls, new_params)

    @staticmethod
    def _slice_int8(weight: Any, *, axis: int, segments: list[tuple[int, int]]) -> Any:
        from comfy_kitchen.tensor.base import QuantizedTensor

        params = weight._params
        if getattr(params, "transposed", False):
            raise ValueError("Cannot TP-slice a logically transposed TensorWiseINT8Layout weight")
        n, k = params.orig_shape
        segs = _validate_segments(segments, n if axis == 0 else k, f"INT8 axis={axis}")

        # Untile to row-major if HIP big-tile layout was applied.
        if getattr(params, "tiled", False):
            qdata = weight.layout_cls.get_plain_tensors(weight)[0]
        else:
            qdata = weight._qdata

        convrot = bool(getattr(params, "convrot", False))
        gs = int(getattr(params, "convrot_groupsize", 256))
        scale = params.scale
        is_per_channel = scale.ndim >= 1 and scale.shape[0] == n

        if axis == 0:
            if len(segs) == 1:
                s, e = segs[0]
                new_qdata = qdata[s:e, :].contiguous()
                new_scale = scale[s:e].contiguous() if is_per_channel else scale
            else:
                new_qdata = torch.cat([qdata[s:e, :] for s, e in segs], dim=0).contiguous()
                new_scale = (
                    torch.cat([scale[s:e] for s, e in segs], dim=0).contiguous()
                    if is_per_channel
                    else scale
                )
            new_shape = (new_qdata.shape[0], k)
        else:
            if convrot:
                for s, e in segs:
                    if s % gs != 0 or e % gs != 0:
                        raise ValueError(
                            f"RowParallel slice ({s}, {e}) of convrot INT8 weight must align with "
                            f"convrot_groupsize={gs}"
                        )
            if len(segs) == 1:
                s, e = segs[0]
                new_qdata = qdata[:, s:e].contiguous()
            else:
                new_qdata = torch.cat([qdata[:, s:e] for s, e in segs], dim=1).contiguous()
            # Per-channel scale [N, 1] (or scalar) is shared unchanged across RowParallel ranks.
            new_scale = scale
            new_shape = (n, new_qdata.shape[1])

        new_params = dataclasses.replace(
            params,
            scale=new_scale,
            orig_shape=new_shape,
            tiled=False,
        )
        return QuantizedTensor(new_qdata, weight._layout_cls, new_params)

    @staticmethod
    def _slice_convrot_w4a4(weight: Any, *, axis: int, segments: list[tuple[int, int]]) -> Any:
        from comfy_kitchen.tensor.base import QuantizedTensor

        params = weight._params
        if getattr(params, "transposed", False):
            raise ValueError("Cannot TP-slice a logically transposed TensorCoreConvRotW4A4Layout weight")
        n, k = params.orig_shape
        segs = _validate_segments(segments, n if axis == 0 else k, f"ConvRotW4A4 axis={axis}")
        qdata = weight._qdata
        scale = params.scale  # 1D rowwise (N,) fp32
        gs = int(getattr(params, "convrot_groupsize", 256))
        qgs = int(getattr(params, "quant_group_size", 64))
        req = math.lcm(gs, qgs, 2)

        if axis == 0:
            if len(segs) == 1:
                s, e = segs[0]
                new_qdata = qdata[s:e, :].contiguous()
                new_scale = scale[s:e].contiguous()
            else:
                new_qdata = torch.cat([qdata[s:e, :] for s, e in segs], dim=0).contiguous()
                new_scale = torch.cat([scale[s:e] for s, e in segs], dim=0).contiguous()
            new_shape = (new_qdata.shape[0], k)
        else:
            for s, e in segs:
                if s % req != 0 or e % req != 0:
                    raise ValueError(
                        f"RowParallel slice ({s}, {e}) of ConvRot W4A4 weight must align with "
                        f"lcm(convrot_groupsize={gs}, quant_group_size={qgs})={req}"
                    )
            if len(segs) == 1:
                s, e = segs[0]
                new_qdata = qdata[:, s // 2 : e // 2].contiguous()
            else:
                new_qdata = torch.cat([qdata[:, s // 2 : e // 2] for s, e in segs], dim=1).contiguous()
            # Share full 1D rowwise scale (N,)!
            new_scale = scale
            new_shape = (n, new_qdata.shape[1] * 2)

        new_params = dataclasses.replace(params, scale=new_scale, orig_shape=new_shape)
        return QuantizedTensor(new_qdata, weight._layout_cls, new_params)

    @staticmethod
    def _slice_asym_w4a8(weight: Any, *, axis: int, segments: list[tuple[int, int]]) -> Any:
        from comfy_kitchen.tensor.base import QuantizedTensor
        from comfy_kitchen.tensor.w4a8_packed import resolve_mma_codebook, unpack_w4a8_mma_weight

        params = weight._params
        if getattr(params, "transposed", False):
            raise ValueError("Cannot TP-slice a logically transposed AsymW4A8Int8Layout weight")
        n, k = params.orig_shape
        segs = _validate_segments(segments, n if axis == 0 else k, f"AsymW4A8 axis={axis}")

        qdata = weight._qdata
        s_rel = params.scale
        s_channel = params.s_channel
        correction = params.correction  # shape (groups, N) when present!
        codebook = params.codebook
        gs = int(params.group_size)
        convrot_gs = int(params.convrot_groupsize)

        # Slice in canonical bit-planar layout (unpack first if already MMA-packed).
        if getattr(params, "mma_packed", False):
            qdata, s_rel = unpack_w4a8_mma_weight(qdata, n, k)
            codebook = resolve_mma_codebook(qdata, k, codebook)

        bits = (qdata.shape[1] * 8) // k
        if bits not in (3, 4, 5, 6) or qdata.shape[1] * 8 != k * bits:
            raise ValueError(
                f"Invalid AsymW4A8 packed row width {qdata.shape[1]} for K={k}"
            )

        if axis == 0:
            if len(segs) == 1:
                s, e = segs[0]
                new_qdata = qdata[s:e, :].contiguous()
                new_s_rel = s_rel[s:e, :].contiguous()
                new_s_ch = s_channel[s:e].contiguous()
                # CRITICAL: correction has transposed shape (groups, N) -> slice dim 1!
                new_corr = correction[:, s:e].contiguous() if correction is not None else None
            else:
                new_qdata = torch.cat([qdata[s:e, :] for s, e in segs], dim=0).contiguous()
                new_s_rel = torch.cat([s_rel[s:e, :] for s, e in segs], dim=0).contiguous()
                new_s_ch = torch.cat([s_channel[s:e] for s, e in segs], dim=0).contiguous()
                new_corr = (
                    torch.cat([correction[:, s:e] for s, e in segs], dim=1).contiguous()
                    if correction is not None
                    else None
                )
            new_shape = (new_qdata.shape[0], k)
        else:
            plane_align = 32 if bits == 6 else (64 if bits in (3, 5) else 16)
            req = math.lcm(convrot_gs, gs, plane_align)
            for s, e in segs:
                if s % req != 0 or e % req != 0:
                    raise ValueError(
                        f"RowParallel slice ({s}, {e}) of w{bits}a8 weight must align with {req}"
                    )

            # Bit-planar geometry along dim=1:
            # bits=4: single nibble plane [N, K//2]
            # bits=6: [nibble (K//2) | 2-bit top (K//4)]
            # bits=5: [nibble (K//2) | 1-bit top (K//8)]
            # bits=3: [2-bit low (K//4) | 1-bit top (K//8)]
            # When concatenating multiple segments, concatenate each bit-plane separately first!
            if bits == 4:
                plane0 = [qdata[:, s // 2 : e // 2] for s, e in segs]
                new_qdata = (plane0[0] if len(plane0) == 1 else torch.cat(plane0, dim=1)).contiguous()
            elif bits == 6:
                p0_off = k // 2
                plane0 = [qdata[:, s // 2 : e // 2] for s, e in segs]
                plane1 = [qdata[:, p0_off + s // 4 : p0_off + e // 4] for s, e in segs]
                new_qdata = torch.cat(plane0 + plane1, dim=1).contiguous()
            elif bits == 5:
                p0_off = k // 2
                plane0 = [qdata[:, s // 2 : e // 2] for s, e in segs]
                plane1 = [qdata[:, p0_off + s // 8 : p0_off + e // 8] for s, e in segs]
                new_qdata = torch.cat(plane0 + plane1, dim=1).contiguous()
            else:  # bits == 3
                p0_off = k // 4
                plane0 = [qdata[:, s // 4 : e // 4] for s, e in segs]
                plane1 = [qdata[:, p0_off + s // 8 : p0_off + e // 8] for s, e in segs]
                new_qdata = torch.cat(plane0 + plane1, dim=1).contiguous()

            if len(segs) == 1:
                s, e = segs[0]
                g0, g1 = s // gs, e // gs
                new_s_rel = s_rel[:, g0:g1].contiguous()
                # CRITICAL: correction has transposed shape (groups, N) -> slice dim 0!
                new_corr = correction[g0:g1, :].contiguous() if correction is not None else None
            else:
                new_s_rel = torch.cat([s_rel[:, s // gs : e // gs] for s, e in segs], dim=1).contiguous()
                new_corr = (
                    torch.cat([correction[s // gs : e // gs, :] for s, e in segs], dim=0).contiguous()
                    if correction is not None
                    else None
                )
            new_s_ch = s_channel
            new_k = sum(e - s for s, e in segs)
            new_shape = (n, new_k)

        new_params = dataclasses.replace(
            params,
            scale=new_s_rel,
            s_channel=new_s_ch,
            correction=new_corr,
            codebook=codebook,
            orig_shape=new_shape,
            mma_packed=False,
            decode_lut=None,
        )
        return QuantizedTensor(new_qdata, weight._layout_cls, new_params)

    @staticmethod
    def _slice_nvfp4(weight: Any, *, axis: int, segments: list[tuple[int, int]]) -> Any:
        from comfy_kitchen.float_utils import from_blocked, roundup, to_blocked
        from comfy_kitchen.tensor.base import QuantizedTensor

        params = weight._params
        if getattr(params, "transposed", False):
            raise ValueError("Cannot TP-slice a logically transposed TensorCoreNVFP4Layout weight")
        n, k = params.orig_shape
        segs = _validate_segments(segments, n if axis == 0 else k, f"NVFP4 axis={axis}")
        qdata = weight._qdata  # (N_pad, K_pad // 2) uint8
        n_pad, k_half = qdata.shape
        k_pad = k_half * 2
        blk_k = 16
        block_scale = params.block_scale

        if axis == 0:
            if len(segs) == 1:
                s, e = segs[0]
                new_n = e - s
                raw_q = qdata[s:e, :]
            else:
                new_n = sum(e - s for s, e in segs)
                raw_q = torch.cat([qdata[s:e, :] for s, e in segs], dim=0)

            new_n_pad = roundup(new_n, 16)
            if new_n_pad != new_n:
                raw_q = torch.nn.functional.pad(raw_q, (0, 0, 0, new_n_pad - new_n))
            new_qdata = raw_q.contiguous()

            # Fast direct slice when single Col segment has n0, n1 aligned to 128-row swizzle tiles.
            if (
                len(segs) == 1
                and segs[0][0] % 128 == 0
                and segs[0][1] % 128 == 0
                and segs[0][1] <= n_pad
                and block_scale.ndim == 2
            ):
                s, e = segs[0]
                new_block_scale = block_scale[s:e, :].contiguous()
            else:
                unswizzled = from_blocked(block_scale, num_rows=n_pad, num_cols=k_pad // blk_k)
                if len(segs) == 1:
                    s, e = segs[0]
                    sliced_bs = unswizzled[s:e, :]
                else:
                    sliced_bs = torch.cat([unswizzled[s:e, :] for s, e in segs], dim=0)
                if new_n_pad != new_n:
                    sliced_bs = torch.nn.functional.pad(sliced_bs, (0, 0, 0, new_n_pad - new_n))
                new_block_scale = to_blocked(sliced_bs, flatten=False).contiguous()
            new_shape = (new_n, k)
        else:
            for s, e in segs:
                if s % blk_k != 0 or (e % blk_k != 0 and e != k):
                    raise ValueError(
                        f"RowParallel slice ({s}, {e}) of NVFP4 weight must align with block_size={blk_k}"
                    )
            new_k = sum(e - s for s, e in segs)
            unswizzled = from_blocked(block_scale, num_rows=n_pad, num_cols=k_pad // blk_k)
            q_parts = []
            bs_parts = []
            for s, e in segs:
                e_pad = roundup(e, blk_k)
                q_parts.append(qdata[:, s // 2 : e_pad // 2])
                bs_parts.append(unswizzled[:, s // blk_k : e_pad // blk_k])
            new_qdata = (q_parts[0] if len(q_parts) == 1 else torch.cat(q_parts, dim=1)).contiguous()
            sliced_bs = bs_parts[0] if len(bs_parts) == 1 else torch.cat(bs_parts, dim=1)
            new_block_scale = to_blocked(sliced_bs, flatten=False).contiguous()
            new_shape = (n, new_k)

        new_params = dataclasses.replace(
            params,
            block_scale=new_block_scale,
            orig_shape=new_shape,
        )
        return QuantizedTensor(new_qdata, weight._layout_cls, new_params)

    @staticmethod
    def _slice_mxfp8(weight: Any, *, axis: int, segments: list[tuple[int, int]]) -> Any:
        from comfy_kitchen.float_utils import from_blocked, roundup, to_blocked
        from comfy_kitchen.tensor.base import QuantizedTensor

        params = weight._params
        if getattr(params, "transposed", False):
            raise ValueError("Cannot TP-slice a logically transposed TensorCoreMXFP8Layout weight")
        n, k = params.orig_shape
        segs = _validate_segments(segments, n if axis == 0 else k, f"MXFP8 axis={axis}")
        qdata = weight._qdata  # (N_pad, K_pad) float8_e4m3fn
        n_pad, k_pad = qdata.shape
        blk_k = 32
        scale_dtype = params.scale.dtype
        scale_u8 = params.scale.view(torch.uint8)

        if axis == 0:
            if len(segs) == 1:
                s, e = segs[0]
                new_n = e - s
                raw_q = qdata[s:e, :]
            else:
                new_n = sum(e - s for s, e in segs)
                raw_q = torch.cat([qdata[s:e, :] for s, e in segs], dim=0)

            new_n_pad = roundup(new_n, 32)
            if new_n_pad != new_n:
                raw_q = torch.nn.functional.pad(
                    raw_q.view(torch.uint8), (0, 0, 0, new_n_pad - new_n)
                ).view(qdata.dtype)
            new_qdata = raw_q.contiguous()

            # Fast direct slice when single Col segment has n0, n1 aligned to 128-row swizzle tiles.
            if (
                len(segs) == 1
                and segs[0][0] % 128 == 0
                and segs[0][1] % 128 == 0
                and segs[0][1] <= n_pad
                and scale_u8.ndim == 2
            ):
                s, e = segs[0]
                new_scale = scale_u8[s:e, :].contiguous().view(scale_dtype)
            else:
                unswizzled = from_blocked(scale_u8, num_rows=n_pad, num_cols=k_pad // blk_k)
                if len(segs) == 1:
                    s, e = segs[0]
                    sliced_bs = unswizzled[s:e, :]
                else:
                    sliced_bs = torch.cat([unswizzled[s:e, :] for s, e in segs], dim=0)
                if new_n_pad != new_n:
                    sliced_bs = torch.nn.functional.pad(sliced_bs, (0, 0, 0, new_n_pad - new_n))
                new_scale = to_blocked(sliced_bs, flatten=False).contiguous().view(scale_dtype)
            new_shape = (new_n, k)
        else:
            for s, e in segs:
                if s % blk_k != 0 or (e % blk_k != 0 and e != k):
                    raise ValueError(
                        f"RowParallel slice ({s}, {e}) of MXFP8 weight must align with block_size={blk_k}"
                    )
            new_k = sum(e - s for s, e in segs)
            unswizzled = from_blocked(scale_u8, num_rows=n_pad, num_cols=k_pad // blk_k)
            q_parts = []
            bs_parts = []
            for s, e in segs:
                e_pad = roundup(e, blk_k)
                q_parts.append(qdata[:, s:e_pad])
                bs_parts.append(unswizzled[:, s // blk_k : e_pad // blk_k])
            new_qdata = (q_parts[0] if len(q_parts) == 1 else torch.cat(q_parts, dim=1)).contiguous()
            sliced_bs = bs_parts[0] if len(bs_parts) == 1 else torch.cat(bs_parts, dim=1)
            new_scale = to_blocked(sliced_bs, flatten=False).contiguous().view(scale_dtype)
            new_shape = (n, new_k)

        new_params = dataclasses.replace(params, scale=new_scale, orig_shape=new_shape)
        return QuantizedTensor(new_qdata, weight._layout_cls, new_params)

    @staticmethod
    def _slice_ggml(weight: Any, *, axis: int, segments: list[tuple[int, int]]) -> Any:
        import gguf

        qtype = getattr(weight, "tensor_type", None)
        orig_shape = tuple(getattr(weight, "tensor_shape", weight.as_subclass(torch.Tensor).shape))
        if len(orig_shape) != 2:
            raise ValueError(f"Expected 2D GGMLTensor weight, got shape {orig_shape}")
        n, k = orig_shape
        segs = _validate_segments(segments, n if axis == 0 else k, f"GGUF axis={axis}")

        # NEVER call GGMLTensor.clone() (which returns `self`); slice plain base Tensor storage!
        raw = weight.as_subclass(torch.Tensor)

        if qtype in (None, gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            raw_2d = raw.reshape(n, k)
            if len(segs) == 1:
                s, e = segs[0]
                sliced = torch.Tensor.clone(raw_2d[s:e, :] if axis == 0 else raw_2d[:, s:e]).contiguous()
            else:
                sliced = torch.cat(
                    [torch.Tensor.clone(raw_2d[s:e, :] if axis == 0 else raw_2d[:, s:e]) for s, e in segs],
                    dim=axis,
                ).contiguous()
            new_shape = torch.Size(sliced.shape)
            return type(weight)(sliced, tensor_type=qtype, tensor_shape=new_shape)

        if qtype not in gguf.GGML_QUANT_SIZES:
            raise ValueError(f"Unsupported GGUF quantization type: {qtype!r}")
        block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
        if k % block_size != 0:
            raise ValueError(f"GGUF weight K={k} is not divisible by block_size={block_size}")
        row_bytes = (k // block_size) * type_size
        raw_2d = raw.view(torch.uint8).reshape(n, row_bytes)

        if axis == 0:
            if len(segs) == 1:
                s, e = segs[0]
                sliced_raw = torch.Tensor.clone(raw_2d[s:e, :]).contiguous()
            else:
                sliced_raw = torch.cat([torch.Tensor.clone(raw_2d[s:e, :]) for s, e in segs], dim=0).contiguous()
            new_shape = torch.Size((sliced_raw.shape[0], k))
        else:
            for s, e in segs:
                if s % block_size != 0 or e % block_size != 0:
                    raise ValueError(
                        f"RowParallel slice ({s}, {e}) of GGUF {getattr(qtype, 'name', qtype)} "
                        f"must align with block_size={block_size}"
                    )
            if len(segs) == 1:
                s, e = segs[0]
                b0, b1 = (s // block_size) * type_size, (e // block_size) * type_size
                sliced_raw = torch.Tensor.clone(raw_2d[:, b0:b1]).contiguous()
            else:
                sliced_raw = torch.cat(
                    [
                        torch.Tensor.clone(raw_2d[:, (s // block_size) * type_size : (e // block_size) * type_size])
                        for s, e in segs
                    ],
                    dim=1,
                ).contiguous()
            new_k = sum(e - s for s, e in segs)
            new_shape = torch.Size((n, new_k))

        return type(weight)(sliced_raw, tensor_type=qtype, tensor_shape=new_shape)

    @classmethod
    def _slice_sdnq(cls, weight: Any, *, axis: int, segments: list[tuple[int, int]]) -> Any:
        from comfy_kitchen.tensor.base import QuantizedTensor

        params = weight._params
        deq = getattr(params, "dequantizer", None)
        orig_shape = tuple(params.orig_shape)
        if len(orig_shape) != 2:
            raise ValueError(f"Expected 2D SDNQLayout weight, got shape {orig_shape}")
        n, k = orig_shape
        segs = _validate_segments(segments, n if axis == 0 else k, f"SDNQ axis={axis}")

        if deq is None:
            raise ValueError("SDNQLayout slicing requires params.dequantizer")

        # Determine whether zero-dequantization slicing is valid.
        has_double_quant = any(
            getattr(params, f, None) is not None
            for f in ("scale_2", "scale_zero_point", "zero_point_scale", "zero_point_2")
        )
        use_codebook = bool(getattr(deq, "use_codebook", False))
        is_packed = bool(getattr(deq, "is_packed", False))
        is_integer = bool(getattr(deq, "is_integer", True))
        num_bits = int(getattr(deq, "num_bits", 8) or 8)
        raw_gs = int(getattr(deq, "group_size", -1) or -1)
        gs = raw_gs if raw_gs > 0 else 1
        use_hadamard = bool(getattr(deq, "use_hadamard", False))
        had_gs = int(getattr(deq, "hadamard_group_size", 256) or 256) if use_hadamard else 1
        use_qmm = bool(getattr(deq, "use_quantized_matmul", False))
        re_quant_mm = bool(getattr(deq, "re_quantize_for_matmul", False))
        transpose_weights = bool(
            getattr(deq, "transpose_weights", use_qmm and not re_quant_mm and not is_packed)
        )
        logical_transposed = bool(getattr(params, "transposed", False))

        pack_elems = (8 // math.gcd(8, num_bits)) if is_packed else 1
        pack_bytes = (num_bits // math.gcd(8, num_bits)) if is_packed else 1
        k_req = math.lcm(gs, had_gs, pack_elems if is_packed else 1)

        can_zero_dequant = (
            not has_double_quant
            and not use_codebook
            and not logical_transposed
            and (not is_packed or (is_integer and num_bits <= 8 and k % pack_elems == 0))
            and (not (is_packed and transpose_weights))
        )
        if can_zero_dequant and axis == 1:
            for s, e in segs:
                if s % k_req != 0 or e % k_req != 0:
                    can_zero_dequant = False
                    break
        if can_zero_dequant and is_packed:
            expected_packed_numel = n * (k // pack_elems) * pack_bytes
            if weight._qdata.numel() != expected_packed_numel:
                can_zero_dequant = False

        if not can_zero_dequant:
            # Clean fallback: dequantize to BF16/orig_dtype, slice dense tensor, and requantize.
            dense = weight.dequantize()
            sliced_dense = cls._slice_dense(dense, axis=axis, segments=segs)
            target_dtype = params.orig_dtype
            try:
                from modules_forge import sdnq_quant

                if sdnq_quant.is_available():
                    deq_fp32 = (
                        params.scale_2.dtype == torch.float32
                        if params.scale_2 is not None
                        else params.scale.dtype == torch.float32
                    )
                    can_had = bool(use_hadamard and sliced_dense.shape[1] % max(1, had_gs) == 0)
                    qdata_fb, params_fb = weight.layout_cls.quantize(
                        sliced_dense.to(dtype=target_dtype),
                        layer_class_name=getattr(deq, "layer_class_name", "Linear") or "Linear",
                        weights_dtype=getattr(deq, "weights_dtype", "int8"),
                        group_size=raw_gs if raw_gs > 0 else 0,
                        hadamard_group_size=int(getattr(deq, "hadamard_group_size", 256) or 256),
                        svd_rank=int(getattr(deq, "svd_rank", 32) or 32),
                        svd_steps=int(getattr(deq, "svd_steps", 8) or 8),
                        use_svd=(params.svd_up is not None and params.svd_down is not None),
                        use_hadamard=can_had,
                        use_codebook=use_codebook,
                        use_quantized_matmul=use_qmm,
                        quantized_matmul_dtype=getattr(deq, "quantized_matmul_dtype", None),
                        dequantize_fp32=deq_fp32,
                    )
                    return QuantizedTensor(qdata_fb, weight._layout_cls, params_fb)
            except Exception:
                pass
            return sliced_dense.to(dtype=target_dtype)

        # --- Zero-dequantization SDNQ slicing ---
        qdata = weight._qdata
        scale = params.scale
        zp = params.zero_point
        svd_up = params.svd_up
        svd_down = params.svd_down

        new_n = sum(e - s for s, e in segs) if axis == 0 else n
        new_k = k if axis == 0 else sum(e - s for s, e in segs)
        grouped = raw_gs > 0 and (scale.ndim == 3)
        num_groups = (k // raw_gs) if grouped else 1
        new_num_groups = (new_k // raw_gs) if grouped else 1

        if transpose_weights:
            # Unpacked qmm layout: qdata [K, N], scale [1, N], zp [1, N]
            if axis == 0:
                new_qdata = (
                    qdata[:, segs[0][0] : segs[0][1]]
                    if len(segs) == 1
                    else torch.cat([qdata[:, s:e] for s, e in segs], dim=1)
                ).contiguous()
                new_scale = (
                    scale[:, segs[0][0] : segs[0][1]]
                    if len(segs) == 1
                    else torch.cat([scale[:, s:e] for s, e in segs], dim=1)
                ).contiguous()
                new_zp = (
                    None
                    if zp is None
                    else (
                        zp[:, segs[0][0] : segs[0][1]]
                        if len(segs) == 1
                        else torch.cat([zp[:, s:e] for s, e in segs], dim=1)
                    ).contiguous()
                )
            else:
                new_qdata = (
                    qdata[segs[0][0] : segs[0][1], :]
                    if len(segs) == 1
                    else torch.cat([qdata[s:e, :] for s, e in segs], dim=0)
                ).contiguous()
                new_scale = scale.clone().contiguous()
                new_zp = zp.clone().contiguous() if zp is not None else None
            new_qws = torch.Size((new_k, new_n))
        elif is_packed:
            orig_ndim = qdata.ndim
            last_dim = qdata.shape[-1] if orig_ndim > 1 else None
            q3 = qdata.reshape(n, k // pack_elems, pack_bytes)
            if axis == 0:
                q3_s = (
                    q3[segs[0][0] : segs[0][1], :, :]
                    if len(segs) == 1
                    else torch.cat([q3[s:e, :, :] for s, e in segs], dim=0)
                ).contiguous()
            else:
                q3_s = (
                    q3[:, segs[0][0] // pack_elems : segs[0][1] // pack_elems, :]
                    if len(segs) == 1
                    else torch.cat(
                        [q3[:, s // pack_elems : e // pack_elems, :] for s, e in segs],
                        dim=1,
                    )
                ).contiguous()
            new_qdata = (
                q3_s.reshape(-1).contiguous()
                if orig_ndim == 1
                else q3_s.reshape(-1, last_dim).contiguous()
            )
            new_qws = (
                torch.Size((new_n, new_num_groups, raw_gs))
                if grouped
                else torch.Size((new_n, new_k))
            )
        else:
            # Unpacked non-transposed: qdata is [N, K] or [N, G, gs]
            if grouped:
                if axis == 0:
                    new_qdata = (
                        qdata[segs[0][0] : segs[0][1], :, :]
                        if len(segs) == 1
                        else torch.cat([qdata[s:e, :, :] for s, e in segs], dim=0)
                    ).contiguous()
                else:
                    new_qdata = (
                        qdata[:, segs[0][0] // raw_gs : segs[0][1] // raw_gs, :]
                        if len(segs) == 1
                        else torch.cat(
                            [qdata[:, s // raw_gs : e // raw_gs, :] for s, e in segs],
                            dim=1,
                        )
                    ).contiguous()
                new_qws = torch.Size((new_n, new_num_groups, raw_gs))
            else:
                if axis == 0:
                    new_qdata = (
                        qdata[segs[0][0] : segs[0][1], :]
                        if len(segs) == 1
                        else torch.cat([qdata[s:e, :] for s, e in segs], dim=0)
                    ).contiguous()
                else:
                    new_qdata = (
                        qdata[:, segs[0][0] : segs[0][1]]
                        if len(segs) == 1
                        else torch.cat([qdata[:, s:e] for s, e in segs], dim=1)
                    ).contiguous()
                new_qws = torch.Size((new_n, new_k))

        # Slice scale & zero_point for non-transposed layouts.
        if not transpose_weights:
            if grouped:
                if axis == 0:
                    new_scale = (
                        scale[segs[0][0] : segs[0][1], :, :]
                        if len(segs) == 1
                        else torch.cat([scale[s:e, :, :] for s, e in segs], dim=0)
                    ).contiguous()
                    new_zp = (
                        None
                        if zp is None
                        else (
                            zp[segs[0][0] : segs[0][1], :, :]
                            if len(segs) == 1
                            else torch.cat([zp[s:e, :, :] for s, e in segs], dim=0)
                        ).contiguous()
                    )
                else:
                    new_scale = (
                        scale[:, segs[0][0] // raw_gs : segs[0][1] // raw_gs, :]
                        if len(segs) == 1
                        else torch.cat(
                            [scale[:, s // raw_gs : e // raw_gs, :] for s, e in segs],
                            dim=1,
                        )
                    ).contiguous()
                    new_zp = (
                        None
                        if zp is None
                        else (
                            zp[:, segs[0][0] // raw_gs : segs[0][1] // raw_gs, :]
                            if len(segs) == 1
                            else torch.cat(
                                [zp[:, s // raw_gs : e // raw_gs, :] for s, e in segs],
                                dim=1,
                            )
                        ).contiguous()
                    )
            else:
                if axis == 0:
                    new_scale = (
                        scale[segs[0][0] : segs[0][1]]
                        if len(segs) == 1
                        else torch.cat([scale[s:e] for s, e in segs], dim=0)
                    ).contiguous()
                    new_zp = (
                        None
                        if zp is None
                        else (
                            zp[segs[0][0] : segs[0][1]]
                            if len(segs) == 1
                            else torch.cat([zp[s:e] for s, e in segs], dim=0)
                        ).contiguous()
                    )
                else:
                    # Per-row scale [N, 1] & zp [N, 1] shared across RowParallel ranks.
                    new_scale = scale.clone().contiguous()
                    new_zp = zp.clone().contiguous() if zp is not None else None

        # Slice optional SVD factors:
        # Standard: svd_up [N, R], svd_down [R, K]
        # Under use_quantized_matmul: svd_up [R, N], svd_down [K, R]
        new_svd_up = None
        new_svd_down = None
        if svd_up is not None and svd_down is not None:
            if use_qmm:
                if axis == 0:
                    new_svd_up = (
                        svd_up[:, segs[0][0] : segs[0][1]]
                        if len(segs) == 1
                        else torch.cat([svd_up[:, s:e] for s, e in segs], dim=1)
                    ).contiguous()
                    new_svd_down = svd_down.clone().contiguous()
                else:
                    new_svd_up = svd_up.clone().contiguous()
                    new_svd_down = (
                        svd_down[segs[0][0] : segs[0][1], :]
                        if len(segs) == 1
                        else torch.cat([svd_down[s:e, :] for s, e in segs], dim=0)
                    ).contiguous()
            else:
                if axis == 0:
                    new_svd_up = (
                        svd_up[segs[0][0] : segs[0][1], :]
                        if len(segs) == 1
                        else torch.cat([svd_up[s:e, :] for s, e in segs], dim=0)
                    ).contiguous()
                    new_svd_down = svd_down.clone().contiguous()
                else:
                    new_svd_up = svd_up.clone().contiguous()
                    new_svd_down = (
                        svd_down[:, segs[0][0] : segs[0][1]]
                        if len(segs) == 1
                        else torch.cat([svd_down[:, s:e] for s, e in segs], dim=1)
                    ).contiguous()

        new_deq = copy.copy(deq)
        new_deq.original_shape = torch.Size((new_n, new_k))
        if getattr(new_deq, "original_stride", None) is not None:
            new_deq.original_stride = [new_k, 1]
        if getattr(new_deq, "result_shape", None) is not None:
            new_deq.result_shape = torch.Size((new_n, new_k))
        new_deq.quantized_weight_shape = new_qws
        new_deq.quantized_scale_shape = new_scale.shape
        new_deq.quantized_zero_point_shape = new_zp.shape if new_zp is not None else None

        new_params = dataclasses.replace(
            params,
            scale=new_scale,
            zero_point=new_zp,
            svd_up=new_svd_up,
            svd_down=new_svd_down,
            orig_shape=(new_n, new_k),
            dequantizer=new_deq,
        )
        return QuantizedTensor(new_qdata, weight._layout_cls, new_params)


# ---------------------------------------------------------------------------
# 3. TPPatchSlicer (LoRA / DoRA / diff / set / LoHa / LoKr / SDNQ sidechannel)
# ---------------------------------------------------------------------------


def _dequantize_base_to_float(base_weight: torch.Tensor) -> tuple[torch.Tensor, torch.dtype]:
    """Return `(dense_float32_cpu_or_same, logical_dtype)` for norm/delta calculations."""
    if _is_quantized_tensor(base_weight):
        dq = base_weight.dequantize()
        return dq.detach().float(), dq.dtype
    if _is_ggml_tensor(base_weight):
        from modules_forge.gguf.dequant import dequantize_tensor

        dq = dequantize_tensor(base_weight, dtype=torch.float32)
        return dq.detach().float(), torch.float32
    plain = _unwrap_plain_tensor(base_weight)
    return plain.float(), plain.dtype


def _slice_tensor_by_hits(
    tensor: torch.Tensor,
    dim: int,
    hits: list[tuple[tuple[int, int], tuple[int, int]]],
    total_local: int,
) -> tuple[torch.Tensor, tuple[int, int, int] | None]:
    """Slice `tensor` along `dim` according to `hits=[(patch_slice, local_slice), ...]`.

    Returns `(sliced_tensor, new_offset)` where `new_offset` is `None` when the sliced
    tensor covers the entire local axis `[0, total_local)`.
    """
    min_loc = hits[0][1][0]
    max_loc = hits[-1][1][1]
    span = max_loc - min_loc
    hit_sum = sum(l1 - l0 for _, (l0, l1) in hits)

    if hit_sum == span:
        # Contiguous local span: zero-pad-free direct slice / concat.
        parts = [tensor.narrow(dim, p0, p1 - p0) for (p0, p1), _ in hits]
        out = (parts[0] if len(parts) == 1 else torch.cat(parts, dim=dim)).contiguous()
    else:
        # Sparse non-contiguous local hits: fill gaps with zeros so 0*x contributes nothing.
        shape = list(tensor.shape)
        shape[dim] = span
        out = torch.zeros(shape, dtype=tensor.dtype, device=tensor.device)
        for (p0, p1), (l0, l1) in hits:
            out.narrow(dim, l0 - min_loc, l1 - l0).copy_(tensor.narrow(dim, p0, p1 - p0))

    if min_loc == 0 and max_loc == total_local:
        return out, None
    return out, (dim, min_loc, span)


def _infer_adapter_shape(adapter: Any, base_weight: torch.Tensor | None, offset: tuple[int, int, int] | None) -> tuple[int, ...]:
    if base_weight is not None:
        shape = list(base_weight.shape)
        if offset is not None:
            shape[offset[0]] = offset[2]
        return tuple(shape)

    name = getattr(adapter, "name", "")
    weights = getattr(adapter, "weights", ())
    if name == "loha" and len(weights) >= 7:
        w1a, w1b, _alpha, _w2a, _w2b, t1, _t2 = weights[:7]
        if t1 is not None:
            return (w1a.shape[0], w1b.shape[1], *t1.shape[2:])
        return (w1a.shape[0], w1b.shape[1])
    if name == "lokr" and len(weights) >= 8:
        w1, w2, _alpha, w1_a, w1_b, w2_a, w2_b, t2 = weights[:8]
        s1 = tuple(w1.shape) if w1 is not None else (w1_a.shape[0], w1_b.shape[1])
        if w2 is not None:
            s2 = tuple(w2.shape)
        elif t2 is None:
            s2 = (w2_a.shape[0], w2_b.shape[1])
        else:
            s2 = (w2_a.shape[0], w2_b.shape[1], *t2.shape[2:])
        return (s1[0] * s2[0], s1[1] * s2[1], *s2[2:])
    if name == "lora" and len(weights) >= 2:
        return (weights[0].shape[0], weights[1].shape[1])
    raise ValueError(f"Cannot infer target shape for adapter {type(adapter).__name__}; pass base_weight")


class TPPatchSlicer:
    """Slices LoRA / DoRA / diff / set / LoHa / LoKr / SDNQ side-channel patches per TP rank."""

    @staticmethod
    def remap_fused_offset(
        offset: tuple[int, int, int] | None,
        segments: list[tuple[int, int]],
    ) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        """Map a global `offset=(dim, off, length)` against rank `r`'s de-interleaved `segments`.

        Args:
            offset: Optional `(dim, off, length)` targeting global coordinates `[off, off + length)`,
                or `None` when the patch covers the entire global axis.
            segments: Rank `r`'s global intervals `[(g0, g1), ...]` concatenated in order to form
                the local weight axis `[0, sum(g1 - g0))`.

        Returns:
            List of `(patch_slice, local_slice)` pairs where `patch_slice = (p0, p1)` indexes into
            the patch tensor along `dim`, and `local_slice = (l0, l1)` indexes into rank `r`'s
            local weight along `dim`.
        """
        if not segments:
            return []

        hits: list[tuple[tuple[int, int], tuple[int, int]]] = []
        local_cursor = 0

        if offset is None:
            for g0, g1 in segments:
                seg_len = g1 - g0
                if seg_len > 0:
                    hits.append(((g0, g1), (local_cursor, local_cursor + seg_len)))
                    local_cursor += seg_len
            return hits

        _dim, off, length = int(offset[0]), int(offset[1]), int(offset[2])
        p_global_start = off
        p_global_end = off + length

        for g0, g1 in segments:
            seg_len = g1 - g0
            inter_start = max(g0, p_global_start)
            inter_end = min(g1, p_global_end)
            if inter_end > inter_start:
                patch_slice = (inter_start - p_global_start, inter_end - p_global_start)
                local_slice = (
                    local_cursor + (inter_start - g0),
                    local_cursor + (inter_end - g0),
                )
                hits.append((patch_slice, local_slice))
            local_cursor += seg_len

        return hits

    @staticmethod
    def slice_sdnq_sidechannel(
        up: torch.Tensor,
        down: torch.Tensor,
        scale: Any,
        *,
        parallel: str,
        start: int,
        end: int,
        fused_segments: list[tuple[int, int]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Any]:
        """Slice an SDNQ Tier-1 side-channel LoRA `(up, down, scale)` for a TP rank.

        - ColumnParallel: slices `up[n0:n1, :]` (or fused segments) and replicates `down`.
        - RowParallel: replicates `up` and slices `down[:, k0:k1]` (applied BEFORE `tp_all_reduce`
          in `RowParallelLinear`, requiring zero extra communication).
        """
        mode = _normalize_parallel(parallel)
        up_t = _unwrap_plain_tensor(up)
        down_t = _unwrap_plain_tensor(down)
        segs = fused_segments if fused_segments is not None else [(int(start), int(end))]

        if mode == "col":
            segs = _validate_segments(segs, up_t.shape[0], "sdnq_sidechannel col")
            if len(segs) == 1:
                s, e = segs[0]
                new_up = up_t[s:e].contiguous()
            else:
                new_up = torch.cat([up_t[s:e] for s, e in segs], dim=0).contiguous()
            new_down = down_t.clone().contiguous()
            return (new_up, new_down, scale)

        segs = _validate_segments(segs, down_t.shape[1], "sdnq_sidechannel row")
        new_up = up_t.clone().contiguous()
        if len(segs) == 1:
            s, e = segs[0]
            new_down = down_t[:, s:e].contiguous()
        else:
            new_down = torch.cat([down_t[:, s:e] for s, e in segs], dim=1).contiguous()
        return (new_up, new_down, scale)

    @classmethod
    def _slice_lora_weights_tuple(
        cls,
        weights_tuple: tuple,
        *,
        mode: str,
        segs: list[tuple[int, int]],
        offset: tuple[int, int, int] | None,
        strength: float,
        strength_model: float,
        function: Any,
        base_weight: torch.Tensor | None,
    ) -> tuple[tuple, tuple[int, int, int] | None] | None:
        up, down, alpha, mid, dora_scale, reshape = weights_tuple
        up_t = _unwrap_plain_tensor(up)
        down_t = _unwrap_plain_tensor(down)
        total_local = sum(e - s for s, e in segs)

        if mode == "col":
            # ColumnParallel slices output axis (dim 0 -> lora_up).
            if offset is not None and offset[0] == 0:
                hits = cls.remap_fused_offset(offset, segs)
                if not hits:
                    return None
                new_up, new_offset = _slice_tensor_by_hits(up_t, 0, hits, total_local)
            else:
                hits = cls.remap_fused_offset(None, segs)
                new_up, _ = _slice_tensor_by_hits(up_t, 0, hits, total_local)
                new_offset = offset

            new_down = down_t.clone().contiguous()
            new_dora = None
            if dora_scale is not None:
                ds = _unwrap_plain_tensor(dora_scale)
                if ds.shape[0] == up_t.shape[0]:
                    # Output-axis DoRA scale: slices identically to lora_up!
                    if offset is not None and offset[0] == 0:
                        dora_hits = cls.remap_fused_offset(offset, segs)
                        new_dora, _ = _slice_tensor_by_hits(ds, 0, dora_hits, total_local)
                    else:
                        dora_hits = cls.remap_fused_offset(None, segs)
                        new_dora, _ = _slice_tensor_by_hits(ds, 0, dora_hits, total_local)
                else:
                    new_dora = ds.clone().contiguous()

            new_reshape = None
            if reshape is not None:
                new_reshape = list(reshape)
                new_reshape[0] = new_up.shape[0]
            return (new_up, new_down, alpha, mid, new_dora, new_reshape), new_offset

        # RowParallel slices input axis (dim 1 -> lora_down).
        if offset is not None and offset[0] == 1:
            hits = cls.remap_fused_offset(offset, segs)
            if not hits:
                return None
            new_down, new_offset = _slice_tensor_by_hits(down_t, 1, hits, total_local)
        else:
            hits = cls.remap_fused_offset(None, segs)
            new_down, _ = _slice_tensor_by_hits(down_t, 1, hits, total_local)
            new_offset = offset

        new_up = up_t.clone().contiguous()
        new_dora = None
        if dora_scale is not None:
            ds = _unwrap_plain_tensor(dora_scale)
            wd_on_output_axis = ds.shape[0] == up_t.shape[0]
            if not wd_on_output_axis:
                # Input-axis DoRA scale: each column has all N rows intact -> direct slice!
                if offset is not None and offset[0] == 1:
                    dora_hits = cls.remap_fused_offset(offset, segs)
                    new_dora, _ = _slice_tensor_by_hits(ds, 1 if ds.ndim > 1 else 0, dora_hits, total_local)
                else:
                    dora_hits = cls.remap_fused_offset(None, segs)
                    new_dora, _ = _slice_tensor_by_hits(ds, 1 if ds.ndim > 1 else 0, dora_hits, total_local)
            else:
                # Output-axis RowParallel DoRA: fold exact global row norm onto rank r!
                # ComfyUI's `weight_decompose` computes:
                #   weight_norm = ||weight||_2 + eps(weight.dtype)
                #   weight_calc = (weight + func(alpha * lora_diff)) * (dora_scale / weight_norm)
                #   out = weight + strength * (weight_calc - weight)
                # Replacing `dora_scale` on rank r by:
                #   dora_scale_r = dora_scale * ((||W_r||_2 + eps) / (||W_global||_2 + eps))
                # cancels the local norm inside `weight_decompose`, yielding the exact column
                # slice of the global DoRA-patched weight with zero extra communication!
                if base_weight is None:
                    raise ValueError(
                        "RowParallel DoRA slicing requires `base_weight` to compute exact global row norms"
                    )
                w_global_f32, w_logical_dtype = _dequantize_base_to_float(base_weight)
                if offset is not None:
                    w_global_f32 = w_global_f32.narrow(offset[0], offset[1], offset[2])
                if strength_model != 1.0:
                    w_global_f32 = w_global_f32 * strength_model

                # Extract rank r's exact column slice of the same target base weight.
                if offset is not None and offset[0] == 1:
                    local_w_f32, _ = _slice_tensor_by_hits(w_global_f32, 1, hits, total_local)
                else:
                    local_w_f32 = (
                        w_global_f32[:, segs[0][0] : segs[0][1]]
                        if len(segs) == 1
                        else torch.cat([w_global_f32[:, s:e] for s, e in segs], dim=1)
                    )

                eps = torch.finfo(w_logical_dtype).eps
                global_norm = (
                    w_global_f32.to(w_logical_dtype)
                    .reshape(w_global_f32.shape[0], -1)
                    .norm(dim=1, keepdim=True)
                    + eps
                ).float()
                local_norm = (
                    local_w_f32.to(w_logical_dtype)
                    .reshape(local_w_f32.shape[0], -1)
                    .norm(dim=1, keepdim=True)
                    + eps
                ).float()
                ratio = (local_norm / global_norm).reshape(ds.shape)
                # Keep float32 precision so ratio * dora_scale survives dividing by local_norm.
                new_dora = (ds.float() * ratio.to(device=ds.device)).contiguous()

        new_reshape = None
        if reshape is not None:
            new_reshape = list(reshape)
            new_reshape[1] = new_down.shape[1]
        return (new_up, new_down, alpha, mid, new_dora, new_reshape), new_offset

    @classmethod
    def _slice_dense_diff_or_set(
        cls,
        tensor: torch.Tensor,
        *,
        mode: str,
        rank: int,
        segs: list[tuple[int, int]],
        offset: tuple[int, int, int] | None,
    ) -> tuple[torch.Tensor, tuple[int, int, int] | None] | None:
        t = _unwrap_plain_tensor(tensor)
        total_local = sum(e - s for s, e in segs)

        # 1D tensor (e.g. diff_b bias diff): Col slices dim 0; Row keeps on rank 0 ONLY!
        if t.ndim == 1:
            if mode == "row":
                if rank == 0:
                    return t.clone().contiguous(), offset
                return None
            if offset is not None and offset[0] == 0:
                hits = cls.remap_fused_offset(offset, segs)
                if not hits:
                    return None
                return _slice_tensor_by_hits(t, 0, hits, total_local)
            hits = cls.remap_fused_offset(None, segs)
            sliced, _ = _slice_tensor_by_hits(t, 0, hits, total_local)
            return sliced, offset

        # 2D+ tensor: Col slices dim 0, Row slices dim 1.
        axis = 0 if mode == "col" else 1
        if offset is not None and offset[0] == axis:
            hits = cls.remap_fused_offset(offset, segs)
            if not hits:
                return None
            return _slice_tensor_by_hits(t, axis, hits, total_local)
        hits = cls.remap_fused_offset(None, segs)
        sliced, _ = _slice_tensor_by_hits(t, axis, hits, total_local)
        return sliced, offset

    @classmethod
    def slice_lora_patch(
        cls,
        patch_entry: Any,
        *,
        parallel: str,
        start: int,
        end: int,
        rank: int,
        fused_segments: list[tuple[int, int]] | None = None,
        base_weight: torch.Tensor | None = None,
    ) -> Any:
        """Slice a ComfyUI patch entry or raw LoRA weight tuple for rank `rank`.

        Supports:
        - 5-tuple `(strength, payload, strength_model, offset, function)` where `payload` is:
          * `LoRAAdapter` (incl. DoRA and fused-projection `offset` remapping)
          * `LoHaAdapter` / `LoKrAdapter` / any `WeightAdapterBase` (CPU delta materialization -> `diff`)
          * `("diff", (tensor, ...))` or `(tensor,)` (incl. 1D `diff_b` rank-0 bias rule)
          * `("set", (tensor,))`
          * `("lora", (up, down, alpha, mid, dora_scale, reshape))`
        - Raw 6-tuple `(up, down, alpha, mid, dora_scale, reshape)`
        - Bare `WeightAdapterBase` instance

        Returns `None` when the patch has no overlap with this rank (e.g. a fused-projection
        offset targeting another segment, or a RowParallel `diff_b` on `rank > 0`).
        """
        mode = _normalize_parallel(parallel)
        segs = (
            [(int(s), int(e)) for s, e in fused_segments]
            if fused_segments is not None
            else [(int(start), int(end))]
        )

        # Case 1: Raw 6-tuple `(up, down, alpha, mid, dora_scale, reshape)`
        if (
            isinstance(patch_entry, tuple)
            and len(patch_entry) == 6
            and isinstance(patch_entry[0], torch.Tensor)
            and isinstance(patch_entry[1], torch.Tensor)
        ):
            res = cls._slice_lora_weights_tuple(
                patch_entry,
                mode=mode,
                segs=segs,
                offset=None,
                strength=1.0,
                strength_model=1.0,
                function=None,
                base_weight=base_weight,
            )
            return None if res is None else res[0]

        # Case 2: Bare WeightAdapterBase (non-5-tuple)
        from comfy.weight_adapter.base import WeightAdapterBase
        from comfy.weight_adapter.lora import LoRAAdapter

        if isinstance(patch_entry, WeightAdapterBase):
            wrapped = cls.slice_lora_patch(
                (1.0, patch_entry, 1.0, None, None),
                parallel=parallel,
                start=start,
                end=end,
                rank=rank,
                fused_segments=fused_segments,
                base_weight=base_weight,
            )
            return None if wrapped is None else wrapped[1]

        # Case 3: Standard ComfyUI 5-tuple `(strength, payload, strength_model, offset, function)`
        if not (isinstance(patch_entry, tuple) and len(patch_entry) == 5):
            raise TypeError(
                f"Expected 5-tuple patch entry, 6-tuple LoRA weights, or WeightAdapterBase; "
                f"got {type(patch_entry).__name__}"
            )

        strength, payload, strength_model, offset, function = patch_entry

        # 3a. Standard LoRAAdapter
        if isinstance(payload, LoRAAdapter):
            res = cls._slice_lora_weights_tuple(
                payload.weights,
                mode=mode,
                segs=segs,
                offset=offset,
                strength=strength,
                strength_model=strength_model,
                function=function,
                base_weight=base_weight,
            )
            if res is None:
                return None
            new_weights, new_offset = res
            new_adapter = type(payload)(set(payload.loaded_keys), new_weights)
            return (strength, new_adapter, strength_model, new_offset, function)

        # 3b. LoHa / LoKr / other WeightAdapterBase -> materialize delta on CPU and slice as `diff`!
        if isinstance(payload, WeightAdapterBase):
            target_shape = _infer_adapter_shape(payload, base_weight, offset)
            has_dora = (
                isinstance(payload.weights, (tuple, list))
                and len(payload.weights) > 0
                and payload.weights[-1] is not None
                and isinstance(payload.weights[-1], torch.Tensor)
                and getattr(payload, "name", "") in ("loha", "lokr")
            )
            fn = (lambda a: a) if function is None else function

            if has_dora and base_weight is not None:
                w_global_f32, _ = _dequantize_base_to_float(base_weight)
                w_target = w_global_f32.cpu()
                if offset is not None:
                    w_target = w_target.narrow(offset[0], offset[1], offset[2])
                if strength_model != 1.0:
                    w_target = w_target * strength_model
                w_patched = payload.calculate_weight(
                    w_target.clone(),
                    key="",
                    strength=strength,
                    strength_model=strength_model,
                    offset=None,
                    function=fn,
                    intermediate_dtype=torch.float32,
                )
                delta = (w_patched - w_target).contiguous()
                res = cls._slice_dense_diff_or_set(
                    delta, mode=mode, rank=rank, segs=segs, offset=offset
                )
                if res is None:
                    return None
                sliced_delta, new_offset = res
                return (1.0, ("diff", (sliced_delta,)), strength_model, new_offset, None)

            zeros = torch.zeros(target_shape, dtype=torch.float32, device="cpu")
            delta = payload.calculate_weight(
                zeros,
                key="",
                strength=1.0,
                strength_model=1.0,
                offset=None,
                function=lambda a: a,
                intermediate_dtype=torch.float32,
            )
            res = cls._slice_dense_diff_or_set(
                delta, mode=mode, rank=rank, segs=segs, offset=offset
            )
            if res is None:
                return None
            sliced_delta, new_offset = res
            return (strength, ("diff", (sliced_delta,)), strength_model, new_offset, function)

        # 3c. Tuple payloads: `("diff", (t, ...))`, `("set", (t,))`, `("lora", (...))`, `(t,)`
        if isinstance(payload, tuple):
            if len(payload) == 1 and isinstance(payload[0], torch.Tensor):
                res = cls._slice_dense_diff_or_set(
                    payload[0], mode=mode, rank=rank, segs=segs, offset=offset
                )
                if res is None:
                    return None
                sliced_t, new_offset = res
                return (strength, (sliced_t,), strength_model, new_offset, function)

            if len(payload) == 2 and isinstance(payload[0], str):
                ptype, pdata = payload
                if ptype == "lora":
                    res = cls._slice_lora_weights_tuple(
                        pdata,
                        mode=mode,
                        segs=segs,
                        offset=offset,
                        strength=strength,
                        strength_model=strength_model,
                        function=function,
                        base_weight=base_weight,
                    )
                    if res is None:
                        return None
                    new_weights, new_offset = res
                    return (strength, ("lora", new_weights), strength_model, new_offset, function)

                if ptype in ("diff", "set"):
                    t = pdata[0]
                    res = cls._slice_dense_diff_or_set(
                        t, mode=mode, rank=rank, segs=segs, offset=offset
                    )
                    if res is None:
                        return None
                    sliced_t, new_offset = res
                    new_pdata = (sliced_t,) + tuple(pdata[1:])
                    return (strength, (ptype, new_pdata), strength_model, new_offset, function)

        raise TypeError(f"Unsupported patch payload type: {type(payload).__name__}")

    @classmethod
    def slice_patch_list(
        cls,
        patches: list[Any],
        *,
        parallel: str,
        start: int,
        end: int,
        rank: int,
        fused_segments: list[tuple[int, int]] | None = None,
        base_weight: torch.Tensor | None = None,
    ) -> list[Any]:
        """Slice every entry in a patch list for rank `rank`, omitting non-overlapping entries."""
        out: list[Any] = []
        for entry in patches:
            sliced = cls.slice_lora_patch(
                entry,
                parallel=parallel,
                start=start,
                end=end,
                rank=rank,
                fused_segments=fused_segments,
                base_weight=base_weight,
            )
            if sliced is not None:
                out.append(sliced)
        return out


__all__ = [
    "TPPartition",
    "TPPlanner",
    "TPWeightSlicer",
    "TPPatchSlicer",
]
