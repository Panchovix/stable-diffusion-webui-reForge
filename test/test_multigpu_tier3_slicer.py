"""CPU-only unit tests for MultiGPU Tier 3 TP Planner, Zero-Dequantization Weight Slicer,
and LoRA/Patch Slicer (`modules_forge/tp_slicer.py`).

All tests run strictly without live GPU queries (`CUDA_VISIBLE_DEVICES=""`).
Runnable both via pytest (Python 3.14) and directly via `python -B test/test_multigpu_tier3_slicer.py` (Python 3.12).

Covers:
1. `TPPlanner.required_alignment` across ConvRot, GGUF K-quants, NVFP4/MXFP8, GGUF legacy, FP8, dense.
2. `TPPlanner.plan_partition` symmetric & asymmetric 2:1 / 3:1 (MOSS 10B, Flux/Qwen-Image, Krea 2 GQA,
   Gemma4-12B MQA KV=1 replication, MuseGlimmer KV=2@K=4 replication, miniature-dim fallback,
   and end-to-end attention equivalence under KV replication).
3. `TPWeightSlicer` zero-dequantization Col & Row slicing + numerical equivalence across:
   - Dense BF16/FP32 + rank-0 RowParallel bias rule
   - FP8 (`TensorCoreFP8E4M3Layout`, `TensorCoreFP8E5M2Layout`)
   - `int8_convrot` (`TensorWiseINT8Layout`, `convrot=True, convrot_groupsize=256`, Hadamard invariance)
   - `convrot_w4a4` (`TensorCoreConvRotW4A4Layout`, 1D rowwise scale)
   - `AsymW4A8Int8Layout` (`w3a8`, `w4a8` sym & asym w/ transposed `correction`, `w5a8`, `w6a8`)
   - `NVFP4` (`TensorCoreNVFP4Layout`) & `MXFP8` (`TensorCoreMXFP8Layout`) swizzled `block_scale` + `pre_quant_scale`
   - `GGUF` (`GGMLTensor` for `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`, `IQ4_XS`, `F16`)
   - `SDNQ` (`SDNQLayout`: synthetic layout on all Python versions + real `sdnq` when installed)
4. Fused de-interleaving (`slice_fused_col` for `[Q|K|V]`, `[gate|up]`, Qwen3.5 `[q_h|gate_h]`;
   `slice_fused_row` for Flux `SingleStreamBlock.linear2` `[attn|mlp]` on dense, `int8_convrot`, and `w6a8`).
5. `TPPatchSlicer`: Col & Row LoRA equivalence, fused-projection `offset` remapping (MOSS `qkv`,
   Flux `linear1`), RowParallel DoRA global-norm folding, SDNQ side-channel pre-AR equivalence,
   `diff`/`diff_b`/`set` rank-0 bias rule, and LoHa/LoKr CPU delta materialization.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _ensure_cpu_comfy_args() -> None:
    import comfy.cli_args

    comfy.cli_args.args.cpu = True


_ensure_cpu_comfy_args()

import comfy.lora  # noqa: E402
from comfy.quant_ops import QuantizedTensor  # noqa: E402
from comfy.weight_adapter.loha import LoHaAdapter  # noqa: E402
from comfy.weight_adapter.lokr import LoKrAdapter  # noqa: E402
from comfy.weight_adapter.lora import LoRAAdapter  # noqa: E402
from modules_forge.tp_slicer import (  # noqa: E402
    TPPartition,
    TPPatchSlicer,
    TPPlanner,
    TPWeightSlicer,
)


def _randn(shape, dtype=torch.float32, seed=42, scale=0.25) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(dtype)


def _assert_raises(exc_type, fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def _make_valid_gguf_k_tensor(shape: tuple[int, int], qtype_name: str, seed: int = 77):
    """Build a valid finite GGMLTensor for K-quant / IQ4_XS formats (no NaNs/Infs in fp16 scales)."""
    import gguf
    from modules_forge.gguf.ops import GGMLTensor

    qtype = getattr(gguf.GGMLQuantizationType, qtype_name)
    block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
    n, k = shape
    assert k % block_size == 0
    n_blocks_per_row = k // block_size
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Fill raw block payload with deterministic bytes, then stamp clean finite fp16 scale headers.
    blocks = torch.randint(0, 256, (n, n_blocks_per_row, type_size), generator=g, dtype=torch.uint8)
    d_vals = (torch.rand((n, n_blocks_per_row, 1), generator=g, dtype=torch.float32) * 0.05 + 0.01).to(torch.float16)
    d_bytes = d_vals.view(torch.uint8)
    dmin_vals = (torch.rand((n, n_blocks_per_row, 1), generator=g, dtype=torch.float32) * 0.02).to(torch.float16)
    dmin_bytes = dmin_vals.view(torch.uint8)

    if qtype_name in ("Q4_K", "Q5_K"):
        # Layout: d (2B), dmin (2B), scales (12B), ...
        blocks[:, :, 0:2] = d_bytes
        blocks[:, :, 2:4] = dmin_bytes
    elif qtype_name == "Q6_K":
        # Layout: ql (128B), qh (64B), scales (16B), d (2B)
        blocks[:, :, -2:] = d_bytes
    elif qtype_name == "IQ4_XS":
        # Layout: d (2B), scales_h (2B), scales_l (4B), qs (128B)
        blocks[:, :, 0:2] = d_bytes
    elif qtype_name == "Q2_K":
        # Layout: scales (16B), qs (64B), d (2B), dmin (2B)
        blocks[:, :, -4:-2] = d_bytes
        blocks[:, :, -2:] = dmin_bytes
    elif qtype_name == "Q3_K":
        # Layout: hmask (32B), qs (64B), scales (12B), d (2B)
        blocks[:, :, -2:] = d_bytes

    raw = blocks.reshape(n, n_blocks_per_row * type_size).contiguous()
    return GGMLTensor(raw, tensor_type=qtype, tensor_shape=torch.Size(shape))


# ---------------------------------------------------------------------------
# 1. TPPlanner tests (alignment, symmetric, asymmetric, GQA, MQA replication)
# ---------------------------------------------------------------------------


def test_tp_planner_required_alignment():
    # ConvRot & GGUF K-quants -> 256
    for fmt in (
        "int8_convrot",
        "convrot_w4a4",
        "w3a8",
        "w4a8",
        "w5a8",
        "w6a8",
        "w3a8_int8",
        "asym_w4a8_int8",
        "w5a8_int8",
        "w6a8_int8",
        "AsymW4A8Int8Layout",
        "TensorCoreConvRotW4A4Layout",
        "TensorWiseINT8Layout(convrot=True)",
        "Q2_K",
        "Q3_K",
        "Q4_K",
        "Q5_K",
        "Q6_K",
        "IQ4_XS",
    ):
        assert TPPlanner.required_alignment([fmt]) == 256, f"Expected 256 for {fmt}"

    # NVFP4 / MXFP8 -> 128
    for fmt in ("nvfp4", "NVFP4", "mxfp8", "MXFP8", "TensorCoreNVFP4Layout", "TensorCoreMXFP8Layout"):
        assert TPPlanner.required_alignment([fmt]) == 128, f"Expected 128 for {fmt}"

    # GGUF legacy -> 32
    for fmt in ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "IQ4_NL"):
        assert TPPlanner.required_alignment([fmt]) == 32, f"Expected 32 for {fmt}"

    # FP8 -> 16
    for fmt in (
        "fp8",
        "float8_e4m3fn",
        "float8_e5m2",
        "TensorCoreFP8Layout",
        "TensorCoreFP8E4M3Layout",
        "TensorCoreFP8E5M2Layout",
    ):
        assert TPPlanner.required_alignment([fmt]) == 16, f"Expected 16 for {fmt}"

    # Dense / empty -> 1
    assert TPPlanner.required_alignment(()) == 1
    assert TPPlanner.required_alignment(["bf16", "fp16", "fp32"]) == 1

    # Mixed formats take max
    assert TPPlanner.required_alignment(["bf16", "fp8", "nvfp4"]) == 128
    assert TPPlanner.required_alignment(["fp8", "Q4_0"]) == 32
    assert TPPlanner.required_alignment(["nvfp4", "int8_convrot"]) == 256

    # Live QuantizedTensor inspection
    w = _randn((64, 256), dtype=torch.bfloat16)
    qt_cr = QuantizedTensor.from_float(w, "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256)
    qt_plain = QuantizedTensor.from_float(w, "TensorWiseINT8Layout", per_channel=True, convrot=False)
    assert TPPlanner.required_alignment([qt_cr]) == 256
    assert TPPlanner.required_alignment([qt_plain]) == 16


def test_tp_planner_symmetric_and_asymmetric_models():
    devs2 = [torch.device("cpu"), torch.device("cpu")]
    devs4 = [torch.device("cpu")] * 4

    # 1. MOSS 10B (H=32, d_h=128, F=12288) 3:1 (96GB PRO 6000 + 32GB RTX 5090)
    p_moss_31 = TPPlanner.plan_partition(
        devs2,
        num_heads=32,
        head_dim=128,
        ffn_dim=12288,
        balance_mode="auto",
        device_weights=[96.0, 32.0],
        quant_formats=("int8_convrot",),
    )
    assert isinstance(p_moss_31, TPPartition)
    assert p_moss_31.alignment == 256
    assert p_moss_31.head_splits == [24, 8]
    assert p_moss_31.head_ranges == [(0, 24), (24, 32)]
    assert p_moss_31.hidden_ranges() == [(0, 3072), (3072, 4096)]
    assert p_moss_31.ffn_splits == [9216, 3072]
    assert p_moss_31.ffn_ranges == [(0, 9216), (9216, 12288)]
    assert p_moss_31.kv_splits == [24, 8]
    assert not p_moss_31.kv_replicated
    for h_r, f_r in zip(p_moss_31.head_splits, p_moss_31.ffn_splits):
        assert (h_r * 128) % 256 == 0 and f_r % 256 == 0

    # 2. MOSS 10B (H=32, d_h=128, F=12288) 2:1 (32GB RTX 5090 + 16GB RTX 5080)
    p_moss_21 = TPPlanner.plan_partition(
        devs2,
        num_heads=32,
        head_dim=128,
        ffn_dim=12288,
        balance_mode="auto",
        device_weights=[32.0, 16.0],
        quant_formats=("int8_convrot",),
    )
    assert p_moss_21.alignment == 256
    assert p_moss_21.head_splits == [22, 10]
    assert p_moss_21.hidden_ranges() == [(0, 2816), (2816, 4096)]
    assert p_moss_21.ffn_splits == [8192, 4096]
    for h_r, f_r in zip(p_moss_21.head_splits, p_moss_21.ffn_splits):
        assert (h_r * 128) % 256 == 0 and f_r % 256 == 0

    # 3. Flux / Qwen-Image (H=24, d_h=128, F=12288) 2:1
    p_flux_21 = TPPlanner.plan_partition(
        devs2,
        num_heads=24,
        head_dim=128,
        ffn_dim=12288,
        balance_mode="auto",
        device_weights=[2.0, 1.0],
        quant_formats=("w4a8",),
    )
    assert p_flux_21.alignment == 256
    assert p_flux_21.head_splits == [16, 8]
    assert p_flux_21.ffn_splits == [8192, 4096]
    assert all((h * 128) % 256 == 0 for h in p_flux_21.head_splits)
    assert all(f % 256 == 0 for f in p_flux_21.ffn_splits)

    # 4. Krea 2 (H=48, KV=12, d_h=128, F=16384) 2:1 (GQA g=4)
    p_krea_21 = TPPlanner.plan_partition(
        devs2,
        num_heads=48,
        num_kv_heads=12,
        head_dim=128,
        ffn_dim=16384,
        balance_mode="auto",
        device_weights=[2.0, 1.0],
        quant_formats=("int8_convrot",),
    )
    assert p_krea_21.alignment == 256
    assert p_krea_21.head_splits == [32, 16]
    assert p_krea_21.kv_splits == [8, 4]
    assert p_krea_21.kv_ranges == [(0, 8), (8, 12)]
    assert not p_krea_21.kv_replicated
    # Hamilton apportionment at A=256: 64 * 2/3 = 42.667 -> 43*256=11008, 21*256=5376 (strictly closest to 2:1).
    assert p_krea_21.ffn_splits == [11008, 5376]
    assert sum(p_krea_21.ffn_splits) == 16384
    assert all(f % 256 == 0 for f in p_krea_21.ffn_splits)
    assert all((h * 128) % 256 == 0 for h in p_krea_21.head_splits)

    # 5. Uniform mode ignores asymmetric weights
    p_unif = TPPlanner.plan_partition(
        devs4,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        ffn_dim=12288,
        balance_mode="uniform",
        device_weights=[96.0, 32.0, 16.0, 16.0],
        quant_formats=("int8_convrot",),
    )
    assert p_unif.head_splits == [8, 8, 8, 8]
    assert p_unif.kv_splits == [2, 2, 2, 2]
    assert p_unif.ffn_splits == [3072, 3072, 3072, 3072]
    assert not p_unif.kv_replicated

    # 6. Miniature test dimensions fall back gracefully
    p_tiny = TPPlanner.plan_partition(
        devs2,
        num_heads=4,
        head_dim=2,
        ffn_dim=8,
        balance_mode="uniform",
    )
    assert p_tiny.alignment == 1
    assert p_tiny.head_splits == [2, 2]
    assert p_tiny.ffn_splits == [4, 4]

    p_small_cr = TPPlanner.plan_partition(
        devs2,
        num_heads=8,
        head_dim=16,
        ffn_dim=64,
        balance_mode="auto",
        device_weights=[3.0, 1.0],
        quant_formats=("int8_convrot",),
    )
    assert p_small_cr.alignment == 32  # largest divisor of 256 allowing >=2 FFN chunks
    assert p_small_cr.ffn_splits == [32, 32] or sum(p_small_cr.ffn_splits) == 64
    assert sum(p_small_cr.head_splits) == 8


def test_tp_planner_mqa_and_gqa_kv_replication_and_attention_parity():
    devs4 = [torch.device("cpu")] * 4

    # 1. Gemma4-12B MQA (H=16, KV=1, d_h=512, F=15360) at K=4
    p_gemma = TPPlanner.plan_partition(
        devs4,
        num_heads=16,
        num_kv_heads=1,
        head_dim=512,
        ffn_dim=15360,
        balance_mode="uniform",
        quant_formats=("int8_convrot",),
    )
    assert p_gemma.kv_replicated is True
    assert p_gemma.head_splits == [4, 4, 4, 4]
    assert p_gemma.kv_splits == [1, 1, 1, 1]
    assert p_gemma.kv_ranges == [(0, 1), (0, 1), (0, 1), (0, 1)]
    assert p_gemma.ffn_splits == [3840, 3840, 3840, 3840]
    assert p_gemma.alignment == 256

    # 2. MuseGlimmer GQA (H=16, KV=2, d_h=128, F=8192) at K=4 (uniform & asymmetric)
    p_muse = TPPlanner.plan_partition(
        devs4,
        num_heads=16,
        num_kv_heads=2,
        head_dim=128,
        ffn_dim=8192,
        balance_mode="uniform",
        quant_formats=("int8_convrot",),
    )
    assert p_muse.kv_replicated is True
    assert p_muse.head_splits == [4, 4, 4, 4]
    assert p_muse.kv_splits == [1, 1, 1, 1]
    assert p_muse.kv_ranges == [(0, 1), (0, 1), (1, 2), (1, 2)]

    p_muse_asym = TPPlanner.plan_partition(
        devs4,
        num_heads=16,
        num_kv_heads=2,
        head_dim=128,
        ffn_dim=8192,
        balance_mode="auto",
        device_weights=[3.0, 1.0, 1.0, 1.0],
        quant_formats=("int8_convrot",),
    )
    assert p_muse_asym.kv_replicated is True
    assert p_muse_asym.head_splits == [8, 4, 2, 2]
    assert p_muse_asym.kv_ranges == [(0, 1), (1, 2), (1, 2), (1, 2)]
    assert all((h * 128) % 256 == 0 for h in p_muse_asym.head_splits)

    # 3. End-to-end GQA/MQA attention numerical parity for BOTH KV=1 and KV=2 at K=4!
    for num_heads, num_kv_heads, weights in [
        (8, 1, [1.0, 1.0, 1.0, 1.0]),
        (8, 2, [1.0, 1.0, 1.0, 1.0]),
        (16, 2, [3.0, 1.0, 1.0, 1.0]),
    ]:
        head_dim = 16
        dim = num_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        part = TPPlanner.plan_partition(
            devs4,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            ffn_dim=dim * 2,
            balance_mode="auto",
            device_weights=weights,
            alignment=16,
        )
        assert part.kv_replicated is True

        x = _randn((2, 6, dim), dtype=torch.float32, seed=11)
        wq = _randn((dim, dim), dtype=torch.float32, seed=12)
        wk = _randn((kv_dim, dim), dtype=torch.float32, seed=13)
        wv = _randn((kv_dim, dim), dtype=torch.float32, seed=14)
        wo = _randn((dim, dim), dtype=torch.float32, seed=15)
        bo = _randn((dim,), dtype=torch.float32, seed=16)

        # Full unsharded GQA attention
        q = F.linear(x, wq).view(2, 6, num_heads, head_dim).transpose(1, 2)
        k = F.linear(x, wk).view(2, 6, num_kv_heads, head_dim).transpose(1, 2)
        v = F.linear(x, wv).view(2, 6, num_kv_heads, head_dim).transpose(1, 2)
        rep = num_heads // num_kv_heads
        k_exp = k.repeat_interleave(rep, dim=1)
        v_exp = v.repeat_interleave(rep, dim=1)
        attn_full = F.scaled_dot_product_attention(q, k_exp, v_exp).transpose(1, 2).reshape(2, 6, dim)
        ref = F.linear(attn_full, wo, bo)

        # Sharded 4-rank TP attention + RowParallel o_proj
        partials = []
        for r in range(4):
            h0, h1 = part.hidden_ranges()[r]
            kv0, kv1 = part.kv_hidden_ranges()[r]
            h_r = part.head_splits[r]
            kv_r = part.kv_splits[r]
            wq_r = TPWeightSlicer.slice_weight(wq, axis=0, start=h0, end=h1)
            wk_r = TPWeightSlicer.slice_weight(wk, axis=0, start=kv0, end=kv1)
            wv_r = TPWeightSlicer.slice_weight(wv, axis=0, start=kv0, end=kv1)
            wo_r = TPWeightSlicer.slice_weight(wo, axis=1, start=h0, end=h1)
            bo_r = TPWeightSlicer.slice_bias(bo, parallel="row", start=0, end=0, rank=r)

            q_r = F.linear(x, wq_r).view(2, 6, h_r, head_dim).transpose(1, 2)
            k_r = F.linear(x, wk_r).view(2, 6, kv_r, head_dim).transpose(1, 2)
            v_r = F.linear(x, wv_r).view(2, 6, kv_r, head_dim).transpose(1, 2)
            k_r_exp = k_r.repeat_interleave(h_r // kv_r, dim=1)
            v_r_exp = v_r.repeat_interleave(h_r // kv_r, dim=1)
            attn_r = F.scaled_dot_product_attention(q_r, k_r_exp, v_r_exp).transpose(1, 2).reshape(2, 6, h1 - h0)
            partials.append(F.linear(attn_r, wo_r, bo_r))

        tp_out = sum(partials)
        torch.testing.assert_close(tp_out, ref, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 2. TPWeightSlicer tests across ALL quantization formats
# ---------------------------------------------------------------------------


def _verify_col_row_equivalence(
    w_full,
    bias,
    x,
    col_ranges: list[tuple[int, int]],
    row_ranges: list[tuple[int, int]],
    *,
    dequant_fn,
    atol: float = 1e-4,
    rtol: float = 1e-4,
    check_native_linear: bool = False,
    native_row_atol: float = 0.25,
    native_row_rtol: float = 0.15,
):
    """Shared numerical verifier for ColumnParallel and RowParallel sliced weights."""
    w_ref = dequant_fn(w_full).to(x.dtype)
    b_ref = bias.to(x.dtype) if bias is not None else None
    y_ref = F.linear(x, w_ref, b_ref)

    # ColumnParallel
    col_outs = []
    col_native_outs = []
    for r, (n0, n1) in enumerate(col_ranges):
        w_r = TPWeightSlicer.slice_weight(w_full, axis=0, start=n0, end=n1)
        b_r = TPWeightSlicer.slice_bias(bias, parallel="col", start=n0, end=n1, rank=r)
        assert tuple(w_r.shape) == (n1 - n0, w_full.shape[1])
        w_r_dq = dequant_fn(w_r).to(x.dtype)
        torch.testing.assert_close(w_r_dq, w_ref[n0:n1, :], atol=atol, rtol=rtol)
        col_outs.append(F.linear(x, w_r_dq, b_r.to(x.dtype) if b_r is not None else None))
        if check_native_linear:
            col_native_outs.append(F.linear(x, w_r, b_r))
    torch.testing.assert_close(torch.cat(col_outs, dim=-1), y_ref, atol=atol, rtol=rtol)
    if check_native_linear:
        y_native_ref = F.linear(x, w_full, bias)
        torch.testing.assert_close(torch.cat(col_native_outs, dim=-1), y_native_ref, atol=atol, rtol=rtol)

    # RowParallel
    row_outs = []
    row_native_outs = []
    for r, (k0, k1) in enumerate(row_ranges):
        w_r = TPWeightSlicer.slice_weight(w_full, axis=1, start=k0, end=k1)
        b_r = TPWeightSlicer.slice_bias(bias, parallel="row", start=k0, end=k1, rank=r)
        if r == 0:
            assert (b_r is None) == (bias is None)
        else:
            assert b_r is None
        assert tuple(w_r.shape) == (w_full.shape[0], k1 - k0)
        w_r_dq = dequant_fn(w_r).to(x.dtype)
        torch.testing.assert_close(w_r_dq, w_ref[:, k0:k1], atol=atol, rtol=rtol)
        x_r = x[..., k0:k1].contiguous()
        row_outs.append(F.linear(x_r, w_r_dq, b_r.to(x.dtype) if b_r is not None else None))
        if check_native_linear:
            row_native_outs.append(F.linear(x_r, w_r, b_r))
    torch.testing.assert_close(sum(row_outs), y_ref, atol=atol, rtol=rtol)
    if check_native_linear:
        y_native_ref = F.linear(x, w_full, bias)
        torch.testing.assert_close(sum(row_native_outs), y_native_ref, atol=native_row_atol, rtol=native_row_rtol)


def test_slice_dense_bf16_fp32_and_bias_rules():
    for dtype, atol, rtol in [(torch.float32, 1e-5, 1e-5), (torch.bfloat16, 2e-2, 2e-2)]:
        w = _randn((96, 128), dtype=dtype, seed=101)
        w_orig_clone = w.clone()
        b = _randn((96,), dtype=dtype, seed=102)
        x = _randn((3, 5, 128), dtype=dtype, seed=103)

        # Asymmetric 2:1 splits (64/32 on Col, 96/32 on Row)
        _verify_col_row_equivalence(
            w, b, x,
            col_ranges=[(0, 64), (64, 96)],
            row_ranges=[(0, 96), (96, 128)],
            dequant_fn=lambda t: t,
            atol=atol,
            rtol=rtol,
        )
        # Original weight untouched
        torch.testing.assert_close(w, w_orig_clone, atol=0.0, rtol=0.0)


def test_slice_fp8_layouts():
    w_bf16 = _randn((128, 256), dtype=torch.bfloat16, seed=201)
    b = _randn((128,), dtype=torch.bfloat16, seed=202)
    x = _randn((4, 256), dtype=torch.bfloat16, seed=203)

    for layout in ("TensorCoreFP8E4M3Layout", "TensorCoreFP8E5M2Layout", "TensorCoreFP8Layout"):
        qt = QuantizedTensor.from_float(w_bf16, layout)
        w_col = TPWeightSlicer.slice_weight(qt, axis=0, start=0, end=80)
        assert isinstance(w_col, QuantizedTensor) and w_col._layout_cls == layout
        assert w_col._params.scale is qt._params.scale

        _verify_col_row_equivalence(
            qt, b, x,
            col_ranges=[(0, 80), (80, 128)],
            row_ranges=[(0, 160), (160, 256)],
            dequant_fn=lambda t: t.dequantize(),
            atol=3e-2,
            rtol=3e-2,
        )


def test_slice_int8_convrot_hadamard_invariance():
    w_bf16 = _randn((128, 768), dtype=torch.bfloat16, seed=301)
    b = _randn((128,), dtype=torch.bfloat16, seed=302)
    x = _randn((4, 768), dtype=torch.bfloat16, seed=303)

    # 1. ConvRot INT8 (per_channel=True, convrot=True, convrot_groupsize=256)
    qt = QuantizedTensor.from_float(
        w_bf16, "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256
    )
    w_row0 = TPWeightSlicer.slice_weight(qt, axis=1, start=0, end=512)
    assert isinstance(w_row0, QuantizedTensor)
    assert w_row0._layout_cls == "TensorWiseINT8Layout"
    assert w_row0._params.convrot is True
    assert w_row0._params.scale is qt._params.scale  # shared full [N, 1] scale!
    assert tuple(w_row0._params.scale.shape) == (128, 1)

    # Asymmetric 2:1 split (512 + 256 = 768, both % 256 == 0)
    _verify_col_row_equivalence(
        qt, b, x,
        col_ranges=[(0, 80), (80, 128)],
        row_ranges=[(0, 512), (512, 768)],
        dequant_fn=lambda t: t.dequantize(),
        atol=3e-2,
        rtol=3e-2,
        check_native_linear=True,
        native_row_atol=0.15,
        native_row_rtol=0.10,
    )

    # Exact dequant weight check in float32 (proves Hadamard block-diagonal invariance!)
    w_full_dq = qt.dequantize().float()
    w_r0_dq = TPWeightSlicer.slice_weight(qt, axis=1, start=0, end=512).dequantize().float()
    w_r1_dq = TPWeightSlicer.slice_weight(qt, axis=1, start=512, end=768).dequantize().float()
    torch.testing.assert_close(w_r0_dq, w_full_dq[:, :512], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(w_r1_dq, w_full_dq[:, 512:], atol=1e-4, rtol=1e-4)

    # Misaligned Row slice MUST raise ValueError
    _assert_raises(ValueError, TPWeightSlicer.slice_weight, qt, axis=1, start=0, end=128)
    _assert_raises(ValueError, TPWeightSlicer.slice_weight, qt, axis=1, start=128, end=384)

    # 2. Non-convrot per-channel AND tensorwise INT8
    for per_ch in (True, False):
        qt_plain = QuantizedTensor.from_float(w_bf16, "TensorWiseINT8Layout", per_channel=per_ch, convrot=False)
        _verify_col_row_equivalence(
            qt_plain, b, x,
            col_ranges=[(0, 64), (64, 128)],
            row_ranges=[(0, 320), (320, 768)],  # non-256 allowed when convrot=False
            dequant_fn=lambda t: t.dequantize(),
            atol=3e-2,
            rtol=3e-2,
        )


def test_slice_convrot_w4a4_1d_scale():
    w_bf16 = _randn((128, 768), dtype=torch.bfloat16, seed=401)
    b = _randn((128,), dtype=torch.bfloat16, seed=402)
    x = _randn((4, 768), dtype=torch.bfloat16, seed=403)

    qt = QuantizedTensor.from_float(w_bf16, "TensorCoreConvRotW4A4Layout", convrot_groupsize=256)
    assert qt._params.scale.ndim == 1 and tuple(qt._params.scale.shape) == (128,)

    # Verify 1D scale sliced on Col and shared on Row
    w_col = TPWeightSlicer.slice_weight(qt, axis=0, start=0, end=96)
    assert isinstance(w_col, QuantizedTensor)
    assert w_col._params.scale.ndim == 1 and tuple(w_col._params.scale.shape) == (96,)

    w_row = TPWeightSlicer.slice_weight(qt, axis=1, start=0, end=512)
    assert isinstance(w_row, QuantizedTensor)
    assert w_row._params.scale is qt._params.scale  # shared 1D (N,) scale!
    assert tuple(w_row._qdata.shape) == (128, 256)  # 512 // 2

    _verify_col_row_equivalence(
        qt, b, x,
        col_ranges=[(0, 96), (96, 128)],
        row_ranges=[(0, 512), (512, 768)],
        dequant_fn=lambda t: t.dequantize(),
        atol=3e-2,
        rtol=3e-2,
        check_native_linear=True,
        native_row_atol=1.5,
        native_row_rtol=0.35,
    )

    # Exact dequant weight invariance
    w_full_dq = qt.dequantize().float()
    torch.testing.assert_close(w_row.dequantize().float(), w_full_dq[:, :512], atol=1e-4, rtol=1e-4)

    # Misaligned Row slice MUST raise ValueError
    _assert_raises(ValueError, TPWeightSlicer.slice_weight, qt, axis=1, start=0, end=128)


def test_slice_asym_w4a8_all_bitwidths_and_transposed_correction():
    w_bf16 = _randn((128, 768), dtype=torch.bfloat16, seed=501)
    b = _randn((128,), dtype=torch.bfloat16, seed=502)
    x = _randn((4, 768), dtype=torch.bfloat16, seed=503)

    configs = [
        ("w3a8", 3, True, True),
        ("w4a8_sym", 4, True, True),
        ("w4a8_asym_corr", 4, False, False),  # exercises transposed correction (groups, N)!
        ("w5a8", 5, True, False),
        ("w6a8", 6, True, False),
    ]
    for label, bits, sym, cb in configs:
        qt = QuantizedTensor.from_float(
            w_bf16,
            "AsymW4A8Int8Layout",
            bits=bits,
            symmetric=sym,
            codebook=cb,
            group_size=16,
            convrot_groupsize=256,
        )
        # Verify transposed correction shape when asymmetric
        if not sym:
            assert qt._params.correction is not None
            assert tuple(qt._params.correction.shape) == (768 // 16, 128)
            w_c = TPWeightSlicer.slice_weight(qt, axis=0, start=0, end=80)
            assert tuple(w_c._params.correction.shape) == (768 // 16, 80)
            w_r = TPWeightSlicer.slice_weight(qt, axis=1, start=0, end=512)
            assert tuple(w_r._params.correction.shape) == (512 // 16, 128)
            assert w_r._params.s_channel is qt._params.s_channel

        _verify_col_row_equivalence(
            qt, b, x,
            col_ranges=[(0, 80), (80, 128)],
            row_ranges=[(0, 512), (512, 768)],
            dequant_fn=lambda t: t.dequantize(),
            atol=3e-2,
            rtol=3e-2,
            check_native_linear=True,
            native_row_atol=0.25,
            native_row_rtol=0.15,
        )

        # Exact dequant weight check (proves bit-plane slicing & transposed correction are exact!)
        w_full_dq = qt.dequantize().float()
        w_r0 = TPWeightSlicer.slice_weight(qt, axis=1, start=0, end=512)
        w_r1 = TPWeightSlicer.slice_weight(qt, axis=1, start=512, end=768)
        assert isinstance(w_r0, QuantizedTensor) and w_r0._layout_cls == "AsymW4A8Int8Layout"
        torch.testing.assert_close(w_r0.dequantize().float(), w_full_dq[:, :512], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(w_r1.dequantize().float(), w_full_dq[:, 512:], atol=1e-4, rtol=1e-4)

        # Multi-segment fused Row slicing (e.g. Flux SingleStreamBlock.linear2) re-merges bit-planes!
        segs_row = [(0, 256), (512, 768)]
        w_fused_r, b_fused_r = TPWeightSlicer.slice_fused_row(qt, b, segments=segs_row, rank=0)
        assert isinstance(w_fused_r, QuantizedTensor)
        expected_fused = torch.cat([w_full_dq[:, 0:256], w_full_dq[:, 512:768]], dim=1)
        torch.testing.assert_close(w_fused_r.dequantize().float(), expected_fused, atol=1e-4, rtol=1e-4)
        assert b_fused_r is not None

        # Multi-segment fused Col slicing
        segs_col = [(0, 32), (64, 96)]
        w_fused_c, b_fused_c = TPWeightSlicer.slice_fused_col(qt, b, segments=segs_col)
        expected_fused_c = torch.cat([w_full_dq[0:32, :], w_full_dq[64:96, :]], dim=0)
        torch.testing.assert_close(w_fused_c.dequantize().float(), expected_fused_c, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(b_fused_c, torch.cat([b[0:32], b[64:96]], dim=0), atol=0.0, rtol=0.0)

        # Misaligned Row slice MUST raise ValueError
        _assert_raises(ValueError, TPWeightSlicer.slice_weight, qt, axis=1, start=0, end=128)


def test_slice_nvfp4_and_mxfp8_swizzled_block_scales_and_pre_quant_scale():
    w_bf16 = _randn((256, 512), dtype=torch.bfloat16, seed=601)
    b = _randn((256,), dtype=torch.bfloat16, seed=602)
    x = _randn((4, 512), dtype=torch.bfloat16, seed=603)
    pqs = torch.rand((512,), dtype=torch.bfloat16) * 0.5 + 0.5

    for layout_name in ("TensorCoreNVFP4Layout", "TensorCoreMXFP8Layout"):
        qt = QuantizedTensor.from_float(w_bf16, layout_name)
        w_full_dq = qt.dequantize().float()

        # 1. Fast direct Col slice (n0, n1 % 128 == 0)
        w_c0 = TPWeightSlicer.slice_weight(qt, axis=0, start=0, end=128)
        w_c1 = TPWeightSlicer.slice_weight(qt, axis=0, start=128, end=256)
        assert isinstance(w_c0, QuantizedTensor) and w_c0._layout_cls == layout_name
        torch.testing.assert_close(w_c0.dequantize().float(), w_full_dq[:128, :], atol=0.0, rtol=0.0)
        torch.testing.assert_close(w_c1.dequantize().float(), w_full_dq[128:, :], atol=0.0, rtol=0.0)

        # 2. Non-128-aligned Col (unswizzle -> slice -> reswizzle) AND asymmetric Row (384 / 128)
        _verify_col_row_equivalence(
            qt, b, x,
            col_ranges=[(0, 64), (64, 256)],
            row_ranges=[(0, 384), (384, 512)],
            dequant_fn=lambda t: t.dequantize(),
            atol=3e-2,
            rtol=3e-2,
        )

        # Exact bit-for-bit dequant check on Row slices
        w_r0 = TPWeightSlicer.slice_weight(qt, axis=1, start=0, end=384)
        w_r1 = TPWeightSlicer.slice_weight(qt, axis=1, start=384, end=512)
        torch.testing.assert_close(w_r0.dequantize().float(), w_full_dq[:, :384], atol=0.0, rtol=0.0)
        torch.testing.assert_close(w_r1.dequantize().float(), w_full_dq[:, 384:], atol=0.0, rtol=0.0)

        # 3. Fused Col & Fused Row on swizzled block scales
        w_fc, _ = TPWeightSlicer.slice_fused_col(qt, b, segments=[(0, 48), (128, 176)])
        torch.testing.assert_close(
            w_fc.dequantize().float(),
            torch.cat([w_full_dq[0:48, :], w_full_dq[128:176, :]], dim=0),
            atol=0.0,
            rtol=0.0,
        )
        w_fr, _ = TPWeightSlicer.slice_fused_row(qt, b, segments=[(0, 128), (256, 384)], rank=0)
        torch.testing.assert_close(
            w_fr.dequantize().float(),
            torch.cat([w_full_dq[:, 0:128], w_full_dq[:, 256:384]], dim=1),
            atol=0.0,
            rtol=0.0,
        )

        # 4. Optional `pre_quant_scale [K]` (replicated on Col, sliced on Row)
        pqs_col = TPWeightSlicer.slice_pre_quant_scale(pqs, parallel="col", start=0, end=128)
        torch.testing.assert_close(pqs_col, pqs, atol=0.0, rtol=0.0)
        ref_pqs = F.linear(x * pqs, w_full_dq.to(x.dtype), b)
        partials = []
        for r, (k0, k1) in enumerate([(0, 384), (384, 512)]):
            w_r = TPWeightSlicer.slice_weight(qt, axis=1, start=k0, end=k1)
            b_r = TPWeightSlicer.slice_bias(b, parallel="row", start=k0, end=k1, rank=r)
            pqs_r = TPWeightSlicer.slice_pre_quant_scale(pqs, parallel="row", start=k0, end=k1)
            partials.append(F.linear(x[:, k0:k1] * pqs_r, w_r.dequantize().to(x.dtype), b_r))
        torch.testing.assert_close(sum(partials), ref_pqs, atol=3e-2, rtol=3e-2)


def test_slice_gguf_ggml_tensor():
    import gguf
    from modules_forge.gguf.dequant import dequantize_tensor
    from modules_forge.gguf.ops import GGMLTensor

    w_fp32 = _randn((64, 512), dtype=torch.float32, seed=701)
    b = _randn((64,), dtype=torch.float32, seed=702)
    x = _randn((3, 512), dtype=torch.float32, seed=703)

    # 1. Real quantized Q4_0 & Q8_0 (block_size=32)
    for qname in ("Q4_0", "Q8_0"):
        qtype = getattr(gguf.GGMLQuantizationType, qname)
        qbytes = gguf.quants.quantize(w_fp32.numpy(), qtype)
        gt = GGMLTensor(torch.from_numpy(qbytes.copy()), tensor_type=qtype, tensor_shape=torch.Size(w_fp32.shape))

        # Verify zero-dequant + distinct cloned storage (never GGMLTensor.clone() -> self!)
        gt_col = TPWeightSlicer.slice_weight(gt, axis=0, start=0, end=40)
        assert isinstance(gt_col, GGMLTensor)
        assert gt_col is not gt
        assert gt_col.data_ptr() != gt.data_ptr()
        assert tuple(gt_col.shape) == (40, 512)

        _verify_col_row_equivalence(
            gt, b, x,
            col_ranges=[(0, 40), (40, 64)],
            row_ranges=[(0, 320), (320, 512)],
            dequant_fn=lambda t: dequantize_tensor(t, dtype=torch.float32),
            atol=1e-5,
            rtol=1e-5,
        )
        # Misaligned Row slice (not multiple of 32) raises ValueError
        _assert_raises(ValueError, TPWeightSlicer.slice_weight, gt, axis=1, start=0, end=16)

    # 2. K-quants & IQ4_XS (block_size=256): Q4_K, Q6_K, IQ4_XS
    for qname in ("Q4_K", "Q6_K", "IQ4_XS"):
        gt_k = _make_valid_gguf_k_tensor((64, 512), qname, seed=710)
        dq_full = dequantize_tensor(gt_k, dtype=torch.float32)
        # Bit-exact dequantized slice verification
        torch.testing.assert_close(
            dequantize_tensor(TPWeightSlicer.slice_weight(gt_k, axis=1, start=0, end=256), dtype=torch.float32),
            dq_full[:, :256],
            atol=0.0,
            rtol=0.0,
        )
        _verify_col_row_equivalence(
            gt_k, b, x,
            col_ranges=[(0, 40), (40, 64)],
            row_ranges=[(0, 256), (256, 512)],
            dequant_fn=lambda t: dequantize_tensor(t, dtype=torch.float32),
            atol=1e-4,
            rtol=1e-4,
        )
        # Fused Col & Row slicing on Q4_K / Q6_K
        gt_fc, _ = TPWeightSlicer.slice_fused_col(gt_k, b, segments=[(0, 16), (32, 48)])
        torch.testing.assert_close(
            dequantize_tensor(gt_fc, dtype=torch.float32),
            torch.cat([dq_full[0:16, :], dq_full[32:48, :]], dim=0),
            atol=0.0,
            rtol=0.0,
        )
        gt_fr, _ = TPWeightSlicer.slice_fused_row(gt_k, b, segments=[(256, 512), (0, 256)], rank=0)
        torch.testing.assert_close(
            dequantize_tensor(gt_fr, dtype=torch.float32),
            torch.cat([dq_full[:, 256:512], dq_full[:, 0:256]], dim=1),
            atol=0.0,
            rtol=0.0,
        )
        # Misaligned Row slice (not multiple of 256) raises ValueError
        _assert_raises(ValueError, TPWeightSlicer.slice_weight, gt_k, axis=1, start=0, end=128)

    # 3. F16 torch-compatible GGMLTensor
    gt_f16 = GGMLTensor(w_fp32.half().clone(), tensor_type=gguf.GGMLQuantizationType.F16, tensor_shape=torch.Size(w_fp32.shape))
    _verify_col_row_equivalence(
        gt_f16, b, x,
        col_ranges=[(0, 32), (32, 64)],
        row_ranges=[(0, 256), (256, 512)],
        dequant_fn=lambda t: dequantize_tensor(t, dtype=torch.float32),
        atol=1e-4,
        rtol=1e-4,
    )


def test_slice_sdnq_synthetic_and_real():
    from modules_forge import sdnq_quant

    layout_cls = sdnq_quant.ensure_layout_registered()

    # --- Part A: Synthetic SDNQLayout (always runs on BOTH Py3.14 & Py3.12 without `sdnq`!) ---
    @dataclass
    class _SynthSDNQDequantizer:
        original_shape: torch.Size
        result_shape: torch.Size | None
        quantized_weight_shape: torch.Size
        quantized_scale_shape: torch.Size
        quantized_zero_point_shape: torch.Size | None
        weights_dtype: str = "uint4"
        num_bits: int = 4
        is_packed: bool = True
        is_integer: bool = True
        group_size: int = 64
        hadamard_group_size: int = 64
        use_hadamard: bool = False
        use_codebook: bool = False
        use_quantized_matmul: bool = False
        re_quantize_for_matmul: bool = False
        transpose_weights: bool = False
        result_dtype: torch.dtype = torch.float32
        original_stride: list[int] | None = None

        def __call__(self, weight, scale, zero_point=None, svd_up=None, svd_down=None, dtype=None, **kwargs):
            n, k = self.original_shape
            if self.is_packed:
                lo = (weight & 0x0F).to(torch.float32)
                hi = ((weight >> 4) & 0x0F).to(torch.float32)
                unpacked = torch.stack([lo, hi], dim=-1).reshape(self.quantized_weight_shape)
            else:
                unpacked = weight.to(torch.float32)
                if self.transpose_weights:
                    res = (unpacked * scale).t()
                    if zero_point is not None:
                        res = res + zero_point.t()
                    if svd_up is not None and svd_down is not None:
                        res = res + (svd_up.t() @ svd_down.t())
                    return res.to(dtype or self.result_dtype)
            res = unpacked * scale
            if zero_point is not None:
                res = res + zero_point
            res = res.reshape(n, k)
            if svd_up is not None and svd_down is not None:
                res = res + (svd_up @ svd_down)
            return res.to(dtype or self.result_dtype)

    n, k, gs, r_svd = 64, 256, 64, 4
    g = torch.Generator(device="cpu").manual_seed(801)
    u4_vals = torch.randint(0, 16, (n, k // gs, gs), generator=g, dtype=torch.uint8)
    packed = (u4_vals.reshape(-1, 2)[:, 0] | (u4_vals.reshape(-1, 2)[:, 1] << 4)).contiguous()
    scale = (torch.rand((n, k // gs, 1), generator=g) * 0.1 + 0.01)
    zp = (torch.randn((n, k // gs, 1), generator=g) * 0.05)
    svd_up = _randn((n, r_svd), dtype=torch.float32, seed=802)
    svd_down = _randn((r_svd, k), dtype=torch.float32, seed=803)
    deq = _SynthSDNQDequantizer(
        original_shape=torch.Size((n, k)),
        result_shape=torch.Size((n, k)),
        quantized_weight_shape=torch.Size((n, k // gs, gs)),
        quantized_scale_shape=scale.shape,
        quantized_zero_point_shape=zp.shape,
        original_stride=[k, 1],
    )
    params = layout_cls.Params(
        scale=scale,
        orig_dtype=torch.float32,
        orig_shape=(n, k),
        dequantizer=deq,
        zero_point=zp,
        svd_up=svd_up,
        svd_down=svd_down,
    )
    qt_synth = QuantizedTensor(packed, "SDNQLayout", params)
    b = _randn((n,), dtype=torch.float32, seed=804)
    x = _randn((3, k), dtype=torch.float32, seed=805)

    # Zero-dequant Col & Row on synthetic packed uint4+zp+svd SDNQ!
    w_row0 = TPWeightSlicer.slice_weight(qt_synth, axis=1, start=0, end=128)
    assert isinstance(w_row0, QuantizedTensor) and w_row0._layout_cls == "SDNQLayout"
    assert tuple(w_row0._params.svd_down.shape) == (r_svd, 128)
    assert tuple(w_row0._params.scale.shape) == (n, 2, 1)

    _verify_col_row_equivalence(
        qt_synth, b, x,
        col_ranges=[(0, 40), (40, 64)],
        row_ranges=[(0, 128), (128, 256)],
        dequant_fn=lambda t: t.dequantize(),
        atol=1e-5,
        rtol=1e-5,
    )

    # Also test synthetic `transpose_weights=True` (unpacked qmm layout: qdata [K, N], scale [1, N])
    q_t = torch.randint(-120, 120, (k, n), generator=g, dtype=torch.int8)
    s_t = torch.rand((1, n), generator=g) * 0.05 + 0.01
    deq_t = _SynthSDNQDequantizer(
        original_shape=torch.Size((n, k)),
        result_shape=None,
        quantized_weight_shape=torch.Size((k, n)),
        quantized_scale_shape=s_t.shape,
        quantized_zero_point_shape=None,
        weights_dtype="int8",
        num_bits=8,
        is_packed=False,
        group_size=-1,
        use_quantized_matmul=True,
        re_quantize_for_matmul=False,
        transpose_weights=True,
    )
    qt_synth_t = QuantizedTensor(
        q_t,
        "SDNQLayout",
        layout_cls.Params(
            scale=s_t,
            orig_dtype=torch.float32,
            orig_shape=(n, k),
            dequantizer=deq_t,
            svd_up=svd_up.t().contiguous(),
            svd_down=svd_down.t().contiguous(),
        ),
    )
    _verify_col_row_equivalence(
        qt_synth_t, b, x,
        col_ranges=[(0, 40), (40, 64)],
        row_ranges=[(0, 128), (128, 256)],
        dequant_fn=lambda t: t.dequantize(),
        atol=1e-5,
        rtol=1e-5,
    )

    # --- Part B: Real `sdnq` package tests (when installed, e.g. Py3.14) ---
    if sdnq_quant.is_available():
        sdnq_quant.import_sdnq(device="cpu", allow_compile=False)
        w_bf16 = _randn((64, 256), dtype=torch.bfloat16, seed=810)
        b_bf16 = _randn((64,), dtype=torch.bfloat16, seed=811)
        x_bf16 = _randn((3, 256), dtype=torch.bfloat16, seed=812)

        for wdt, gs_cfg, use_svd, use_had in [
            ("int8", 0, True, False),
            ("int8", 64, True, True),
            ("uint4", 64, True, True),
            ("int4", 64, False, False),
            ("uint2", 64, False, False),
            ("uint3", 64, False, False),
        ]:
            cfg = sdnq_quant.SDNQRuntimeConfig(
                weights_dtype=wdt,
                group_size=gs_cfg,
                use_svd=use_svd,
                svd_rank=4,
                svd_steps=2,
                use_hadamard=use_had,
                hadamard_group_size=64,
                quantize_on_gpu=False,
            )
            qt_real = sdnq_quant.quantize_weight_tensor(w_bf16, cfg, quant_device="cpu", return_device="cpu")
            # Zero-dequant check: aligned Col & Row splits
            w_r0 = TPWeightSlicer.slice_weight(qt_real, axis=1, start=0, end=128)
            assert isinstance(w_r0, QuantizedTensor) and w_r0._layout_cls == "SDNQLayout"
            _verify_col_row_equivalence(
                qt_real, b_bf16, x_bf16,
                col_ranges=[(0, 40), (40, 64)],
                row_ranges=[(0, 128), (128, 256)],
                dequant_fn=lambda t: t.dequantize(),
                atol=3e-2,
                rtol=3e-2,
            )

        # Fallback path check: misaligned Row slice (k_r=32 < gs=128) cleanly dequantizes -> slices -> requantizes!
        cfg_fb = sdnq_quant.SDNQRuntimeConfig(
            weights_dtype="uint4", group_size=128, use_svd=False, use_hadamard=False, quantize_on_gpu=False
        )
        qt_fb = sdnq_quant.quantize_weight_tensor(w_bf16, cfg_fb, quant_device="cpu", return_device="cpu")
        sliced_fb = TPWeightSlicer.slice_weight(qt_fb, axis=1, start=0, end=32)
        assert isinstance(sliced_fb, QuantizedTensor) and sliced_fb._layout_cls == "SDNQLayout"
        assert tuple(sliced_fb.shape) == (64, 32)
        torch.testing.assert_close(
            sliced_fb.dequantize().float(),
            qt_fb.dequantize().float()[:, :32],
            atol=0.15,
            rtol=0.15,
        )


# ---------------------------------------------------------------------------
# 3. Fused de-interleaving tests ([Q|K|V], [gate|up], Flux linear1/linear2, Qwen3.5)
# ---------------------------------------------------------------------------


def test_fused_deinterleaving_qkv_gate_up_flux_linear2_qwen35():
    # 1. MOSS / Flux fused [Q|K|V] + [gate|up] on Dense BF16 AND int8_convrot
    dim = 512  # 4 heads x 128
    mlp = 1024
    x = _randn((2, 6, dim), dtype=torch.bfloat16, seed=901)

    w_qkv_dense = _randn((3 * dim, dim), dtype=torch.bfloat16, seed=902)
    b_qkv_dense = _randn((3 * dim,), dtype=torch.bfloat16, seed=903)
    w_qkv_i8 = QuantizedTensor.from_float(
        w_qkv_dense, "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256
    )

    for w_qkv, b_qkv in [(w_qkv_dense, b_qkv_dense), (w_qkv_i8, b_qkv_dense)]:
        w_ref = w_qkv.dequantize() if isinstance(w_qkv, QuantizedTensor) else w_qkv
        y_full = F.linear(x, w_ref, b_qkv)
        q_full, k_full, v_full = y_full.split(dim, dim=-1)

        # Asymmetric split: rank 0 owns 384 (3 heads), rank 1 owns 128 (1 head)
        qs, ks, vs = [], [], []
        for h0, h1 in [(0, 384), (384, 512)]:
            segs = [(h0, h1), (dim + h0, dim + h1), (2 * dim + h0, 2 * dim + h1)]
            w_r, b_r = TPWeightSlicer.slice_fused_col(w_qkv, b_qkv, segments=segs)
            if isinstance(w_qkv, QuantizedTensor):
                assert isinstance(w_r, QuantizedTensor)
            w_r_dq = w_r.dequantize() if isinstance(w_r, QuantizedTensor) else w_r
            y_r = F.linear(x, w_r_dq, b_r)
            qr, kr, vr = y_r.split(h1 - h0, dim=-1)
            qs.append(qr)
            ks.append(kr)
            vs.append(vr)

        torch.testing.assert_close(torch.cat(qs, dim=-1), q_full, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(torch.cat(ks, dim=-1), k_full, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(torch.cat(vs, dim=-1), v_full, atol=2e-2, rtol=2e-2)

    # 2. Flux SingleStreamBlock: linear1=[Q|K|V|mlp] (Col) + linear2=[attn|mlp] (Row) -> 1 AR!
    # Both Dense BF16 AND int8_convrot (all segments aligned to 256!)
    w_lin1_dense = _randn((3 * dim + mlp, dim), dtype=torch.bfloat16, seed=910)
    b_lin1_dense = _randn((3 * dim + mlp,), dtype=torch.bfloat16, seed=911)
    w_lin2_dense = _randn((dim, dim + mlp), dtype=torch.bfloat16, seed=912)
    b_lin2_dense = _randn((dim,), dtype=torch.bfloat16, seed=913)

    w_lin1_i8 = QuantizedTensor.from_float(
        w_lin1_dense, "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256
    )
    w_lin2_i8 = QuantizedTensor.from_float(
        w_lin2_dense, "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256
    )

    for w1, b1, w2, b2 in [
        (w_lin1_dense, b_lin1_dense, w_lin2_dense, b_lin2_dense),
        (w_lin1_i8, b_lin1_dense, w_lin2_i8, b_lin2_dense),
    ]:
        w1_dq = w1.dequantize() if isinstance(w1, QuantizedTensor) else w1
        w2_dq = w2.dequantize() if isinstance(w2, QuantizedTensor) else w2

        # Unsharded SingleStreamBlock forward
        qkv_mlp = F.linear(x, w1_dq, b1)
        q_f, k_f, v_f, mlp_f = qkv_mlp.split([dim, dim, dim, mlp], dim=-1)
        q_f = q_f.view(2, 6, 4, 128).transpose(1, 2)
        k_f = k_f.view(2, 6, 4, 128).transpose(1, 2)
        v_f = v_f.view(2, 6, 4, 128).transpose(1, 2)
        attn_f = F.scaled_dot_product_attention(q_f, k_f, v_f).transpose(1, 2).reshape(2, 6, dim)
        mlp_act_f = F.gelu(mlp_f, approximate="tanh")
        ref_out = F.linear(torch.cat([attn_f, mlp_act_f], dim=-1), w2_dq, b2)

        # Sharded 2-rank TP SingleStreamBlock (256 attn + 768 mlp on rank 0; 256 attn + 256 mlp on rank 1!)
        # All segments % 256 == 0!
        rank_specs = [((0, 256), (0, 768)), ((256, 512), (768, 1024))]
        partials = []
        for r, ((a0, a1), (m0, m1)) in enumerate(rank_specs):
            segs1 = [(a0, a1), (dim + a0, dim + a1), (2 * dim + a0, 2 * dim + a1), (3 * dim + m0, 3 * dim + m1)]
            segs2 = [(a0, a1), (dim + m0, dim + m1)]
            w1_r, b1_r = TPWeightSlicer.slice_fused_col(w1, b1, segments=segs1)
            w2_r, b2_r = TPWeightSlicer.slice_fused_row(w2, b2, segments=segs2, rank=r)
            if isinstance(w2, QuantizedTensor):
                assert isinstance(w2_r, QuantizedTensor)
            w1_r_dq = w1_r.dequantize() if isinstance(w1_r, QuantizedTensor) else w1_r
            w2_r_dq = w2_r.dequantize() if isinstance(w2_r, QuantizedTensor) else w2_r

            # Exact dequantized fused weight parity (proves Hadamard invariance on slice_fused_row!)
            torch.testing.assert_close(
                w2_r_dq.float(),
                torch.cat([w2_dq[:, a0:a1], w2_dq[:, dim + m0 : dim + m1]], dim=1).float(),
                atol=1e-4,
                rtol=1e-4,
            )

            y1_r = F.linear(x, w1_r_dq, b1_r)
            da, dm = a1 - a0, m1 - m0
            q_r, k_r, v_r, mlp_r = y1_r.split([da, da, da, dm], dim=-1)
            h_r = da // 128
            q_r = q_r.view(2, 6, h_r, 128).transpose(1, 2)
            k_r = k_r.view(2, 6, h_r, 128).transpose(1, 2)
            v_r = v_r.view(2, 6, h_r, 128).transpose(1, 2)
            attn_r = F.scaled_dot_product_attention(q_r, k_r, v_r).transpose(1, 2).reshape(2, 6, da)
            mlp_act_r = F.gelu(mlp_r, approximate="tanh")
            partials.append(F.linear(torch.cat([attn_r, mlp_act_r], dim=-1), w2_r_dq, b2_r))

        torch.testing.assert_close(sum(partials), ref_out, atol=8e-2, rtol=5e-2)

        # Also verify fp32 end-to-end SingleStreamBlock exactness (zero bf16 ULP noise)
        qkv_mlp_32 = F.linear(x.float(), w1_dq.float(), b1.float())
        qf32, kf32, vf32, mf32 = qkv_mlp_32.split([dim, dim, dim, mlp], dim=-1)
        attn_f32 = F.scaled_dot_product_attention(
            qf32.view(2, 6, 4, 128).transpose(1, 2),
            kf32.view(2, 6, 4, 128).transpose(1, 2),
            vf32.view(2, 6, 4, 128).transpose(1, 2),
        ).transpose(1, 2).reshape(2, 6, dim)
        ref_out_32 = F.linear(torch.cat([attn_f32, F.gelu(mf32, approximate="tanh")], dim=-1), w2_dq.float(), b2.float())
        partials_32 = []
        for r, ((a0, a1), (m0, m1)) in enumerate(rank_specs):
            segs1 = [(a0, a1), (dim + a0, dim + a1), (2 * dim + a0, 2 * dim + a1), (3 * dim + m0, 3 * dim + m1)]
            segs2 = [(a0, a1), (dim + m0, dim + m1)]
            w1_r, b1_r = TPWeightSlicer.slice_fused_col(w1, b1, segments=segs1)
            w2_r, b2_r = TPWeightSlicer.slice_fused_row(w2, b2, segments=segs2, rank=r)
            w1_r32 = (w1_r.dequantize() if isinstance(w1_r, QuantizedTensor) else w1_r).float()
            w2_r32 = (w2_r.dequantize() if isinstance(w2_r, QuantizedTensor) else w2_r).float()
            y1_r32 = F.linear(x.float(), w1_r32, b1_r.float())
            da, dm = a1 - a0, m1 - m0
            qr, kr, vr, mr = y1_r32.split([da, da, da, dm], dim=-1)
            h_r = da // 128
            attn_r32 = F.scaled_dot_product_attention(
                qr.view(2, 6, h_r, 128).transpose(1, 2),
                kr.view(2, 6, h_r, 128).transpose(1, 2),
                vr.view(2, 6, h_r, 128).transpose(1, 2),
            ).transpose(1, 2).reshape(2, 6, da)
            partials_32.append(F.linear(torch.cat([attn_r32, F.gelu(mr, approximate="tanh")], dim=-1), w2_r32, b2_r.float() if b2_r is not None else None))
        torch.testing.assert_close(sum(partials_32), ref_out_32, atol=1e-4, rtol=1e-4)

    # 3. Qwen2.1 [gate|up] + SwiGLU local equivalence
    w_gu = _randn((2 * mlp, dim), dtype=torch.float32, seed=920)
    w_down = _randn((dim, mlp), dtype=torch.float32, seed=921)
    x_f32 = x.float()
    gu_full = F.linear(x_f32, w_gu)
    g_f, u_f = gu_full.split(mlp, dim=-1)
    swiglu_ref = F.linear(F.silu(g_f) * u_f, w_down)

    partials = []
    for r, (m0, m1) in enumerate([(0, 768), (768, 1024)]):
        w_gu_r, _ = TPWeightSlicer.slice_fused_col(w_gu, None, segments=[(m0, m1), (mlp + m0, mlp + m1)])
        w_d_r = TPWeightSlicer.slice_weight(w_down, axis=1, start=m0, end=m1)
        g_r, u_r = F.linear(x_f32, w_gu_r).split(m1 - m0, dim=-1)
        partials.append(F.linear(F.silu(g_r) * u_r, w_d_r))
    torch.testing.assert_close(sum(partials), swiglu_ref, atol=1e-5, rtol=1e-5)

    # 4. Qwen3.5 interleaved per-head [q_h|gate_h] (2 * head_dim per head)
    num_heads, hd = 4, 32
    w_qg = _randn((num_heads * 2 * hd, dim), dtype=torch.float32, seed=930)
    qg_full = F.linear(x_f32, w_qg).view(2, 6, num_heads, 2, hd)
    q_ref, gate_ref = qg_full[..., 0, :], qg_full[..., 1, :]
    q_parts, gate_parts = [], []
    for h0, h1 in [(0, 3), (3, 4)]:
        w_r, _ = TPWeightSlicer.slice_fused_col(w_qg, None, segments=[(h0 * 2 * hd, h1 * 2 * hd)])
        qg_r = F.linear(x_f32, w_r).view(2, 6, h1 - h0, 2, hd)
        q_parts.append(qg_r[..., 0, :])
        gate_parts.append(qg_r[..., 1, :])
    torch.testing.assert_close(torch.cat(q_parts, dim=2), q_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat(gate_parts, dim=2), gate_ref, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 4. TPPatchSlicer tests (LoRA, offset remap, DoRA, SDNQ side-channel, diff, LoHa/LoKr)
# ---------------------------------------------------------------------------


def test_patch_slicer_lora_col_row_and_fused_offsets():
    # 1. Standard LoRA Col & Row equivalence (5-tuple AND raw 6-tuple)
    n, k, r_lora = 128, 256, 8
    w = _randn((n, k), dtype=torch.float32, seed=1001)
    x = _randn((3, k), dtype=torch.float32, seed=1002)
    up = _randn((n, r_lora), dtype=torch.float32, seed=1003)
    down = _randn((r_lora, k), dtype=torch.float32, seed=1004)
    alpha = 16.0
    adapter = LoRAAdapter({"u", "d"}, (up, down, alpha, None, None, None))
    patch_entry = (0.8, adapter, 0.95, None, None)

    w_patched_full = comfy.lora.calculate_weight([patch_entry], w.clone(), "layer.weight")
    y_ref = F.linear(x, w_patched_full)

    # ColumnParallel asymmetric [80, 48]
    col_outs = []
    for r, (n0, n1) in enumerate([(0, 80), (80, 128)]):
        w_r = TPWeightSlicer.slice_weight(w, axis=0, start=n0, end=n1)
        p_r = TPPatchSlicer.slice_lora_patch(patch_entry, parallel="col", start=n0, end=n1, rank=r)
        w_r_p = comfy.lora.calculate_weight([p_r], w_r.clone(), "layer.weight")
        col_outs.append(F.linear(x, w_r_p))
    torch.testing.assert_close(torch.cat(col_outs, dim=-1), y_ref, atol=1e-5, rtol=1e-5)

    # RowParallel asymmetric [192, 64] -> ZERO extra communication!
    row_outs = []
    for r, (k0, k1) in enumerate([(0, 192), (192, 256)]):
        w_r = TPWeightSlicer.slice_weight(w, axis=1, start=k0, end=k1)
        p_r = TPPatchSlicer.slice_lora_patch(patch_entry, parallel="row", start=k0, end=k1, rank=r)
        w_r_p = comfy.lora.calculate_weight([p_r], w_r.clone(), "layer.weight")
        row_outs.append(F.linear(x[:, k0:k1], w_r_p))
    torch.testing.assert_close(sum(row_outs), y_ref, atol=1e-5, rtol=1e-5)

    # Raw 6-tuple format
    raw_col = TPPatchSlicer.slice_lora_patch((up, down, alpha, None, None, None), parallel="col", start=0, end=80, rank=0)
    assert isinstance(raw_col, tuple) and len(raw_col) == 6
    assert tuple(raw_col[0].shape) == (80, r_lora) and tuple(raw_col[1].shape) == (r_lora, k)

    # 2. Fused-projection offset remapping: MOSS `qkv` (separate Q, K, V LoRAs)
    dim = 128
    w_qkv = _randn((3 * dim, dim), dtype=torch.float32, seed=1010)
    x_qkv = _randn((2, dim), dtype=torch.float32, seed=1011)
    qkv_patches = []
    for i, off in enumerate((0, dim, 2 * dim)):
        u_i = _randn((dim, 4), dtype=torch.float32, seed=1020 + i)
        d_i = _randn((4, dim), dtype=torch.float32, seed=1030 + i)
        qkv_patches.append((0.7 + 0.1 * i, LoRAAdapter({"u", "d"}, (u_i, d_i, 8.0, None, None, None)), 1.0, (0, off, dim), None))

    w_qkv_full = comfy.lora.calculate_weight(qkv_patches, w_qkv.clone(), "qkv.weight")
    q_ref, k_ref, v_ref = F.linear(x_qkv, w_qkv_full).split(dim, dim=-1)

    qs, ks, vs = [], [], []
    for r, (h0, h1) in enumerate([(0, 80), (80, 128)]):
        segs = [(h0, h1), (dim + h0, dim + h1), (2 * dim + h0, 2 * dim + h1)]
        # Verify remap_fused_offset directly on K offset (0, 128, 128)
        hits_k = TPPatchSlicer.remap_fused_offset((0, dim, dim), segs)
        assert hits_k == [((h0, h1), (h1 - h0, 2 * (h1 - h0)))]

        w_r, _ = TPWeightSlicer.slice_fused_col(w_qkv, None, segments=segs)
        p_list_r = TPPatchSlicer.slice_patch_list(
            qkv_patches, parallel="col", start=0, end=0, rank=r, fused_segments=segs
        )
        assert len(p_list_r) == 3
        w_r_p = comfy.lora.calculate_weight(p_list_r, w_r.clone(), "qkv.weight")
        qr, kr, vr = F.linear(x_qkv, w_r_p).split(h1 - h0, dim=-1)
        qs.append(qr)
        ks.append(kr)
        vs.append(vr)

    torch.testing.assert_close(torch.cat(qs, dim=-1), q_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat(ks, dim=-1), k_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat(vs, dim=-1), v_ref, atol=1e-5, rtol=1e-5)

    # 3. Flux `SingleStreamBlock.linear1` with `linear1_qkv` offset=(0, 0, 3*dim) + mlp-only offset
    mlp = 256
    w_lin1 = _randn((3 * dim + mlp, dim), dtype=torch.float32, seed=1040)
    u_qkv = _randn((3 * dim, 4), dtype=torch.float32, seed=1041)
    d_qkv = _randn((4, dim), dtype=torch.float32, seed=1042)
    p_lin1_qkv = (0.9, LoRAAdapter({"u", "d"}, (u_qkv, d_qkv, 4.0, None, None, None)), 1.0, (0, 0, 3 * dim), None)

    w_lin1_full = comfy.lora.calculate_weight([p_lin1_qkv], w_lin1.clone(), "linear1.weight")
    qf, kf, vf, mf = F.linear(x_qkv, w_lin1_full).split([dim, dim, dim, mlp], dim=-1)

    qs, ks, vs, ms = [], [], [], []
    for r, ((a0, a1), (m0, m1)) in enumerate([((0, 64), (0, 128)), ((64, 128), (128, 256))]):
        segs = [(a0, a1), (dim + a0, dim + a1), (2 * dim + a0, 2 * dim + a1), (3 * dim + m0, 3 * dim + m1)]
        hits = TPPatchSlicer.remap_fused_offset((0, 0, 3 * dim), segs)
        assert len(hits) == 3  # hits Q, K, V; skips mlp segment!
        w_r, _ = TPWeightSlicer.slice_fused_col(w_lin1, None, segments=segs)
        p_r = TPPatchSlicer.slice_lora_patch(p_lin1_qkv, parallel="col", start=0, end=0, rank=r, fused_segments=segs)
        assert p_r is not None and p_r[3] == (0, 0, 3 * (a1 - a0))
        w_r_p = comfy.lora.calculate_weight([p_r], w_r.clone(), "linear1.weight")
        qr, kr, vr, mr = F.linear(x_qkv, w_r_p).split([a1 - a0, a1 - a0, a1 - a0, m1 - m0], dim=-1)
        qs.append(qr)
        ks.append(kr)
        vs.append(vr)
        ms.append(mr)

    torch.testing.assert_close(torch.cat(qs, dim=-1), qf, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat(ks, dim=-1), kf, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat(vs, dim=-1), vf, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat(ms, dim=-1), mf, atol=1e-5, rtol=1e-5)

    # Non-overlapping offset returns None!
    p_non_overlap = (1.0, LoRAAdapter({"u", "d"}, (_randn((64, 4)), _randn((4, dim)), 4.0, None, None, None)), 1.0, (0, 0, 64), None)
    assert TPPatchSlicer.slice_lora_patch(p_non_overlap, parallel="col", start=64, end=128, rank=1) is None


def test_patch_slicer_dora_col_and_row_global_norm():
    n, k, r_lora = 96, 512, 8
    w_f32 = _randn((n, k), dtype=torch.float32, seed=1101)
    x_f32 = _randn((3, k), dtype=torch.float32, seed=1102)
    up = _randn((n, r_lora), dtype=torch.float32, seed=1103)
    down = _randn((r_lora, k), dtype=torch.float32, seed=1104)
    dora_scale = torch.rand((n, 1), dtype=torch.float32) * 1.5 + 0.5
    adapter = LoRAAdapter({"u", "d", "ds"}, (up, down, 16.0, None, dora_scale, None))

    for strength, strength_model in [(1.0, 1.0), (0.75, 0.9)]:
        patch = (strength, adapter, strength_model, None, None)
        w_full = comfy.lora.calculate_weight([patch], w_f32.clone(), "w")
        y_ref = F.linear(x_f32, w_full)

        # ColumnParallel DoRA: direct slice of dora_scale[n0:n1]
        col_outs = []
        for r, (n0, n1) in enumerate([(0, 64), (64, 96)]):
            w_r = TPWeightSlicer.slice_weight(w_f32, axis=0, start=n0, end=n1)
            p_r = TPPatchSlicer.slice_lora_patch(patch, parallel="col", start=n0, end=n1, rank=r)
            w_r_p = comfy.lora.calculate_weight([p_r], w_r.clone(), "w")
            col_outs.append(F.linear(x_f32, w_r_p))
        torch.testing.assert_close(torch.cat(col_outs, dim=-1), y_ref, atol=1e-5, rtol=1e-5)

        # RowParallel DoRA: exact global row-norm folding onto each rank!
        row_outs = []
        for r, (k0, k1) in enumerate([(0, 384), (384, 512)]):
            w_r = TPWeightSlicer.slice_weight(w_f32, axis=1, start=k0, end=k1)
            p_r = TPPatchSlicer.slice_lora_patch(
                patch, parallel="row", start=k0, end=k1, rank=r, base_weight=w_f32
            )
            w_r_p = comfy.lora.calculate_weight([p_r], w_r.clone(), "w")
            row_outs.append(F.linear(x_f32[:, k0:k1], w_r_p))
        torch.testing.assert_close(sum(row_outs), y_ref, atol=1e-5, rtol=1e-5)

    # RowParallel DoRA also works with quantized base_weight (e.g. int8_convrot)
    qt_i8 = QuantizedTensor.from_float(
        w_f32.to(torch.bfloat16), "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256
    )
    w_dq = qt_i8.dequantize()
    patch_q = (0.85, adapter, 1.0, None, None)
    y_ref_q = F.linear(x_f32.to(torch.bfloat16), comfy.lora.calculate_weight([patch_q], w_dq.clone(), "w"))
    row_outs_q = []
    for r, (k0, k1) in enumerate([(0, 256), (256, 512)]):
        w_r_dq = TPWeightSlicer.slice_weight(qt_i8, axis=1, start=k0, end=k1).dequantize()
        p_r = TPPatchSlicer.slice_lora_patch(
            patch_q, parallel="row", start=k0, end=k1, rank=r, base_weight=qt_i8
        )
        w_r_p = comfy.lora.calculate_weight([p_r], w_r_dq.clone(), "w")
        row_outs_q.append(F.linear(x_f32[:, k0:k1].to(torch.bfloat16), w_r_p))
    torch.testing.assert_close(sum(row_outs_q), y_ref_q, atol=4e-2, rtol=4e-2)

    # RowParallel DoRA without base_weight raises ValueError
    _assert_raises(
        ValueError,
        TPPatchSlicer.slice_lora_patch,
        (1.0, adapter, 1.0, None, None),
        parallel="row",
        start=0,
        end=256,
        rank=0,
        base_weight=None,
    )


def test_patch_slicer_sdnq_sidechannel_diff_set_loha_lokr():
    n, k, r_rank = 64, 128, 6
    w = _randn((n, k), dtype=torch.float32, seed=1201)
    b = _randn((n,), dtype=torch.float32, seed=1202)
    x = _randn((4, k), dtype=torch.float32, seed=1203)

    # 1. SDNQ side-channel LoRA (applied BEFORE all-reduce in RowParallelLinear!)
    up = _randn((n, r_rank), dtype=torch.float32, seed=1204)
    down = _randn((r_rank, k), dtype=torch.float32, seed=1205)
    sc_scale = 1.5
    ref_sc = F.linear(x, w, b) + sc_scale * F.linear(F.linear(x, down), up)

    # Col
    col_outs = []
    for r, (n0, n1) in enumerate([(0, 40), (40, 64)]):
        w_r = TPWeightSlicer.slice_weight(w, axis=0, start=n0, end=n1)
        b_r = TPWeightSlicer.slice_bias(b, parallel="col", start=n0, end=n1, rank=r)
        up_r, down_r, s_r = TPPatchSlicer.slice_sdnq_sidechannel(up, down, sc_scale, parallel="col", start=n0, end=n1)
        col_outs.append(F.linear(x, w_r, b_r) + s_r * F.linear(F.linear(x, down_r), up_r))
    torch.testing.assert_close(torch.cat(col_outs, dim=-1), ref_sc, atol=1e-5, rtol=1e-5)

    # Row (pre-AR local side-channel delta -> sum across ranks == exact global output!)
    row_outs = []
    for r, (k0, k1) in enumerate([(0, 96), (96, 128)]):
        w_r = TPWeightSlicer.slice_weight(w, axis=1, start=k0, end=k1)
        b_r = TPWeightSlicer.slice_bias(b, parallel="row", start=k0, end=k1, rank=r)
        up_r, down_r, s_r = TPPatchSlicer.slice_sdnq_sidechannel(up, down, sc_scale, parallel="row", start=k0, end=k1)
        x_r = x[:, k0:k1]
        local_out = F.linear(x_r, w_r, b_r) + s_r * F.linear(F.linear(x_r, down_r), up_r)
        row_outs.append(local_out)
    torch.testing.assert_close(sum(row_outs), ref_sc, atol=1e-5, rtol=1e-5)

    # 2. `diff`, `set`, and 1D `diff_b` rank-0 bias rule
    diff_w = _randn((n, k), dtype=torch.float32, seed=1210)
    diff_b = _randn((n,), dtype=torch.float32, seed=1211)
    p_diff_w = (0.6, ("diff", (diff_w,)), 1.0, None, None)
    p_diff_b = (0.6, ("diff", (diff_b,)), 1.0, None, None)
    p_set_w = (1.0, ("set", (_randn((n, k), dtype=torch.float32, seed=1212),)), 1.0, None, None)

    # RowParallel diff_b: kept on rank 0, None on rank > 0!
    b_p0 = TPPatchSlicer.slice_lora_patch(p_diff_b, parallel="row", start=0, end=96, rank=0)
    b_p1 = TPPatchSlicer.slice_lora_patch(p_diff_b, parallel="row", start=96, end=128, rank=1)
    assert b_p0 is not None and b_p1 is None
    torch.testing.assert_close(b_p0[1][1][0], diff_b, atol=0.0, rtol=0.0)

    # ColParallel diff_b slices [n0:n1]
    bc_p0 = TPPatchSlicer.slice_lora_patch(p_diff_b, parallel="col", start=0, end=40, rank=0)
    bc_p1 = TPPatchSlicer.slice_lora_patch(p_diff_b, parallel="col", start=40, end=64, rank=1)
    torch.testing.assert_close(torch.cat([bc_p0[1][1][0], bc_p1[1][1][0]], dim=0), diff_b, atol=0.0, rtol=0.0)

    # End-to-end diff_w + diff_b RowParallel equivalence
    w_full_d = comfy.lora.calculate_weight([p_diff_w], w.clone(), "w")
    b_full_d = comfy.lora.calculate_weight([p_diff_b], b.clone(), "b")
    ref_diff = F.linear(x, w_full_d, b_full_d)
    partials = []
    for r, (k0, k1) in enumerate([(0, 96), (96, 128)]):
        w_r = TPWeightSlicer.slice_weight(w, axis=1, start=k0, end=k1)
        b_r = TPWeightSlicer.slice_bias(b, parallel="row", start=k0, end=k1, rank=r)
        pw_r = TPPatchSlicer.slice_lora_patch(p_diff_w, parallel="row", start=k0, end=k1, rank=r)
        pb_r = TPPatchSlicer.slice_lora_patch(p_diff_b, parallel="row", start=k0, end=k1, rank=r)
        w_r = comfy.lora.calculate_weight([pw_r], w_r.clone(), "w")
        if b_r is not None and pb_r is not None:
            b_r = comfy.lora.calculate_weight([pb_r], b_r.clone(), "b")
        partials.append(F.linear(x[:, k0:k1], w_r, b_r))
    torch.testing.assert_close(sum(partials), ref_diff, atol=1e-5, rtol=1e-5)

    # `set` RowParallel equivalence
    ref_set = F.linear(x, comfy.lora.calculate_weight([p_set_w], w.clone(), "w"))
    set_partials = []
    for r, (k0, k1) in enumerate([(0, 64), (64, 128)]):
        w_r = TPWeightSlicer.slice_weight(w, axis=1, start=k0, end=k1)
        ps_r = TPPatchSlicer.slice_lora_patch(p_set_w, parallel="row", start=k0, end=k1, rank=r)
        set_partials.append(F.linear(x[:, k0:k1], comfy.lora.calculate_weight([ps_r], w_r.clone(), "w")))
    torch.testing.assert_close(sum(set_partials), ref_set, atol=1e-5, rtol=1e-5)

    # 3. LoHaAdapter CPU delta materialization -> sliced `diff`
    loha = LoHaAdapter(
        {"w1a", "w1b", "w2a", "w2b"},
        (
            _randn((n, 4), seed=1220),
            _randn((4, k), seed=1221),
            8.0,
            _randn((n, 4), seed=1222),
            _randn((4, k), seed=1223),
            None,
            None,
            None,
        ),
    )
    p_loha = (0.7, loha, 1.0, None, None)
    ref_loha = F.linear(x, comfy.lora.calculate_weight([p_loha], w.clone(), "w"))
    loha_row = []
    for r, (k0, k1) in enumerate([(0, 80), (80, 128)]):
        w_r = TPWeightSlicer.slice_weight(w, axis=1, start=k0, end=k1)
        p_r = TPPatchSlicer.slice_lora_patch(p_loha, parallel="row", start=k0, end=k1, rank=r, base_weight=w)
        assert p_r[1][0] == "diff"
        loha_row.append(F.linear(x[:, k0:k1], comfy.lora.calculate_weight([p_r], w_r.clone(), "w")))
    torch.testing.assert_close(sum(loha_row), ref_loha, atol=1e-5, rtol=1e-5)

    # 4. LoKrAdapter CPU delta materialization -> sliced `diff`
    lokr = LoKrAdapter(
        {"w1", "w2a", "w2b"},
        (
            _randn((8, 8), seed=1230),
            None,
            4.0,
            None,
            None,
            _randn((8, 4), seed=1231),
            _randn((4, 16), seed=1232),
            None,
            None,
        ),
    )
    p_lokr = (0.8, lokr, 1.0, None, None)
    ref_lokr = F.linear(x, comfy.lora.calculate_weight([p_lokr], w.clone(), "w"))
    lokr_col = []
    for r, (n0, n1) in enumerate([(0, 40), (40, 64)]):
        w_r = TPWeightSlicer.slice_weight(w, axis=0, start=n0, end=n1)
        p_r = TPPatchSlicer.slice_lora_patch(p_lokr, parallel="col", start=n0, end=n1, rank=r, base_weight=w)
        assert p_r[1][0] == "diff"
        lokr_col.append(F.linear(x, comfy.lora.calculate_weight([p_r], w_r.clone(), "w")))
    torch.testing.assert_close(torch.cat(lokr_col, dim=-1), ref_lokr, atol=1e-5, rtol=1e-5)

    # Verify ZERO live CUDA initialization across the entire suite!
    assert not torch.cuda.is_initialized()


def test_lazy_tp_linear_input_act_hook_and_dynamo_fullgraph():
    """Verify lazy comfy.ops.linear_input_act hook dispatches TP layers and traces cleanly with torch.compile(fullgraph=True)."""
    import comfy.ops
    from modules_forge import tp_sharding

    base_col = comfy.ops.disable_weight_init.Linear(16, 8, bias=True, dtype=torch.float32)
    with torch.no_grad():
        base_col.weight.copy_(_randn((8, 16), seed=2101))
        base_col.bias.copy_(_randn((8,), seed=2102))

    base_row = comfy.ops.disable_weight_init.Linear(8, 16, bias=True, dtype=torch.float32)
    with torch.no_grad():
        base_row.weight.copy_(_randn((16, 8), seed=2103))
        base_row.bias.copy_(_randn((16,), seed=2104))

    plain_lin = comfy.ops.disable_weight_init.Linear(16, 8, bias=True, dtype=torch.float32)
    with torch.no_grad():
        plain_lin.weight.copy_(base_col.weight)
        plain_lin.bias.copy_(base_col.bias)

    # Constructing _TPParallelLinearBase lazily installs the comfy.ops.linear_input_act hook.
    col_tp = tp_sharding.ColumnParallelLinear(base_col, group_id=0, rank=0, world_size=2, slice_start=0, slice_end=8)
    row_tp = tp_sharding.RowParallelLinear(
        base_row, group_id=0, rank=0, world_size=2, slice_start=0, slice_end=8, skip_all_reduce=True
    )
    assert getattr(comfy.ops.linear_input_act, "_tp_wrapped", False) is True
    # Idempotent re-install preserves exact wrapper object.
    wrapped_fn = comfy.ops.linear_input_act
    tp_sharding._install_tp_linear_input_act()
    assert comfy.ops.linear_input_act is wrapped_fn

    x = _randn((2, 4, 16), seed=2105)
    residual = _randn((2, 4, 16), seed=2106)
    res_scale = torch.full((1,), 0.5, dtype=torch.float32)

    # Eager parity for TP ColumnParallelLinear, TP RowParallelLinear (skip_all_reduce), and plain Linear
    out_col = comfy.ops.linear_input_act(col_tp, x, "gelu_tanh")
    out_plain = comfy.ops.linear_input_act(plain_lin, x, "gelu_tanh")
    ref_col = F.linear(F.gelu(x, approximate="tanh"), base_col.weight, base_col.bias)
    torch.testing.assert_close(out_col, ref_col, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_plain, ref_col, atol=1e-5, rtol=1e-5)

    out_row = comfy.ops.linear_input_act(row_tp, out_col, "gelu_tanh", residual=residual, residual_scale=res_scale)
    ref_row = residual + F.linear(F.gelu(out_col, approximate="tanh"), base_row.weight, base_row.bias) * res_scale
    torch.testing.assert_close(out_row, ref_row, atol=1e-5, rtol=1e-5)

    # TorchDynamo fullgraph=True trace on CPU (backend="eager") must succeed with zero graph breaks!
    class _FusedTPModule(torch.nn.Module):
        def __init__(self, col_m, row_m, plain_m):
            super().__init__()
            self.col_m = col_m
            self.row_m = row_m
            self.plain_m = plain_m

        def forward(self, inp, res, scale):
            h = comfy.ops.linear_input_act(self.col_m, inp, "gelu_tanh")
            h_plain = comfy.ops.linear_input_act(self.plain_m, inp, "gelu_tanh")
            return comfy.ops.linear_input_act(self.row_m, h + h_plain, "gelu_tanh", residual=res, residual_scale=scale)

    mod = _FusedTPModule(col_tp, row_tp, plain_lin)
    ref_mod = mod(x, residual, res_scale)
    compiled = torch.compile(mod, backend="eager", fullgraph=True)
    out_compiled = compiled(x, residual, res_scale)
    torch.testing.assert_close(out_compiled, ref_mod, atol=1e-5, rtol=1e-5)
    assert not torch.cuda.is_initialized()


def test_detect_tp_te_family_rejects_flash_lm_and_hybrid_subclasses():
    """Verify FlashLM and unknown hybrid Qwen35Transformer subclasses are rejected cleanly by TP TE detection."""
    import types
    from comfy.text_encoders.llama import Llama2_
    from comfy.text_encoders.qwen35 import Qwen35Transformer
    from modules_forge import tp_sharding

    class _LinearAttnBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_attn = torch.nn.Linear(4, 4, bias=False)
            self.mlp = torch.nn.Linear(4, 4, bias=False)

    class _StdLlamaBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = torch.nn.Linear(4, 4, bias=False)
            self.mlp = torch.nn.Linear(4, 4, bias=False)

    class FlashLM(Qwen35Transformer):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.layers = torch.nn.ModuleList([_LinearAttnBlock(), _StdLlamaBlock()])

        def generate_stage(self, *args, **kwargs):
            return []

    class _HybridUnnamedSubclass(Qwen35Transformer):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.layers = torch.nn.ModuleList([_LinearAttnBlock(), _StdLlamaBlock()])

    def _make_real_qwen35():
        q = Qwen35Transformer.__new__(Qwen35Transformer)
        torch.nn.Module.__init__(q)
        q.layers = torch.nn.ModuleList([_LinearAttnBlock()])
        return q

    class _PlainLlama(Llama2_):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.layers = torch.nn.ModuleList([_StdLlamaBlock(), _StdLlamaBlock()])

    class _CompositeAceTE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm = FlashLM()
            # Even with a real Qwen35Transformer sibling sub-tower, composite FlashLM TE must be rejected.
            self.prompt_encoder = _make_real_qwen35()

    devs = [torch.device("cpu"), torch.device("cpu")]

    # 1. Direct FlashLM subclass of Qwen35Transformer -> rejected cleanly (None, no AttributeError)
    flash_clip = types.SimpleNamespace(cond_stage_model=FlashLM(), patcher=None)
    assert tp_sharding.detect_tp_te_family(flash_clip) is None
    assert tp_sharding.supports_tp_text_encoder(flash_clip) is False
    assert tp_sharding.apply_te_tensor_parallel(flash_clip, devs, force_comm_backend="cpu_thread") is None

    # 2. Composite AceMusicFlashTextEncoder-like module with FlashLM + real Qwen35Transformer -> rejected cleanly
    comp_clip = types.SimpleNamespace(cond_stage_model=_CompositeAceTE(), patcher=None)
    assert tp_sharding.detect_tp_te_family(comp_clip) is None
    assert tp_sharding.apply_te_tensor_parallel(comp_clip, devs, force_comm_backend="cpu_thread") is None

    # 3. Unknown hybrid subclass without generate_stage -> must NOT fall through to "llama"
    hybrid_clip = types.SimpleNamespace(cond_stage_model=_HybridUnnamedSubclass(), patcher=None)
    assert tp_sharding.detect_tp_te_family(hybrid_clip) is None
    assert tp_sharding.apply_te_tensor_parallel(hybrid_clip, devs, force_comm_backend="cpu_thread") is None

    # 4. Standalone real Qwen35Transformer and standard Llama2_ subclass -> still detected cleanly
    qwen35_clip = types.SimpleNamespace(cond_stage_model=_make_real_qwen35(), patcher=None)
    assert tp_sharding.detect_tp_te_family(qwen35_clip) == "qwen35"
    llama_clip = types.SimpleNamespace(cond_stage_model=_PlainLlama(), patcher=None)
    assert tp_sharding.detect_tp_te_family(llama_clip) == "llama"
    assert not torch.cuda.is_initialized()


# ---------------------------------------------------------------------------
# Direct runner for Python 3.12 (without pytest)
# ---------------------------------------------------------------------------


_ALL_TESTS = [
    test_tp_planner_required_alignment,
    test_tp_planner_symmetric_and_asymmetric_models,
    test_tp_planner_mqa_and_gqa_kv_replication_and_attention_parity,
    test_slice_dense_bf16_fp32_and_bias_rules,
    test_slice_fp8_layouts,
    test_slice_int8_convrot_hadamard_invariance,
    test_slice_convrot_w4a4_1d_scale,
    test_slice_asym_w4a8_all_bitwidths_and_transposed_correction,
    test_slice_nvfp4_and_mxfp8_swizzled_block_scales_and_pre_quant_scale,
    test_slice_gguf_ggml_tensor,
    test_slice_sdnq_synthetic_and_real,
    test_fused_deinterleaving_qkv_gate_up_flux_linear2_qwen35,
    test_patch_slicer_lora_col_row_and_fused_offsets,
    test_patch_slicer_dora_col_and_row_global_norm,
    test_patch_slicer_sdnq_sidechannel_diff_set_loha_lokr,
    test_lazy_tp_linear_input_act_hook_and_dynamo_fullgraph,
    test_detect_tp_te_family_rejects_flash_lm_and_hybrid_subclasses,
]


if __name__ == "__main__":
    passed = 0
    for fn in _ALL_TESTS:
        fn()
        passed += 1
        print(f"PASS {fn.__name__}")
    print(f"All {passed}/{len(_ALL_TESTS)} Tier 3 TP slicer tests passed.")
