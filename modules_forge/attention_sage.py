import functools
import importlib
import importlib.util
import logging
import os

import torch
import torch.nn.functional as F

import comfy.ldm.modules.attention as comfy_attention


def available():
    return importlib.util.find_spec("sageattention") is not None


@functools.cache
def _sage_kernel(device):
    from sageattention import (
        sageattn,
        sageattn_qk_int8_pv_fp16_cuda,
        sageattn_qk_int8_pv_fp16_triton,
        sageattn_qk_int8_pv_fp8_cuda,
        sageattn_qk_int8_pv_fp8_cuda_sm90,
    )
    major, minor = torch.cuda.get_device_capability(device)
    arch = major * 10 + minor
    if arch in (120, 121):
        return functools.partial(sageattn_qk_int8_pv_fp8_cuda, qk_quant_gran="per_warp", pv_accum_dtype="fp32+fp16")
    if arch == 89:
        return functools.partial(sageattn_qk_int8_pv_fp8_cuda, pv_accum_dtype="fp32+fp16")
    if arch == 90:
        return functools.partial(sageattn_qk_int8_pv_fp8_cuda_sm90, pv_accum_dtype="fp32+fp32")
    if arch == 86:
        return sageattn_qk_int8_pv_fp16_triton
    if arch == 80:
        return functools.partial(sageattn_qk_int8_pv_fp16_cuda, pv_accum_dtype="fp32")
    return sageattn


@torch.library.custom_op("reforge::sageattn", mutates_args=())
def _sageattn_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, tensor_layout: str) -> torch.Tensor:
    out = _sage_kernel(q.device)(q, k, v, tensor_layout=tensor_layout, is_causal=False)
    return out if out.is_contiguous() else out.contiguous()


@_sageattn_op.register_fake
def _sageattn_fake(q, k, v, tensor_layout):
    return q.new_empty((*q.shape[:-1], v.shape[-1]))


@torch.library.custom_op("reforge::sage_per_channel_fp8", mutates_args=())
def _sage_per_channel_fp8_op(
    v: torch.Tensor, tensor_layout: str, scale_max: float
) -> tuple[torch.Tensor, torch.Tensor]:
    from sageattention import _fused

    if v.stride(-1) != 1:
        v = v.contiguous()
    _tl = 0 if tensor_layout == "NHD" else 1
    if tensor_layout == "HND":
        b, h_kv, kv_len, head_dim = v.shape
        padded_len = (kv_len + 63) // 64 * 64
        v_tp = torch.empty((b, h_kv, head_dim, padded_len), dtype=v.dtype, device=v.device)
    else:
        b, kv_len, h_kv, head_dim = v.shape
        padded_len = (kv_len + 63) // 64 * 64
        v_tp = torch.empty((b, head_dim, h_kv, padded_len), dtype=v.dtype, device=v.device)
    _fused.transpose_pad_permute_cuda(v, v_tp, _tl)
    v_fp8 = torch.empty(v_tp.shape, dtype=torch.float8_e4m3fn, device=v.device)
    v_scale = torch.empty((b, h_kv, head_dim), dtype=torch.float32, device=v.device)
    _fused.scale_fuse_quant_cuda(v_tp, v_fp8, v_scale, kv_len, scale_max, _tl)
    return v_fp8, v_scale


@_sage_per_channel_fp8_op.register_fake
def _sage_per_channel_fp8_fake(v, tensor_layout, scale_max):
    if tensor_layout == "HND":
        b, h_kv, kv_len, head_dim = v.shape
        padded_len = (kv_len + 63) // 64 * 64
        shape = (b, h_kv, head_dim, padded_len)
    else:
        b, kv_len, h_kv, head_dim = v.shape
        padded_len = (kv_len + 63) // 64 * 64
        shape = (b, head_dim, h_kv, padded_len)
    return (
        torch.empty(shape, dtype=torch.float8_e4m3fn, device=v.device),
        torch.empty((b, h_kv, head_dim), dtype=torch.float32, device=v.device),
    )


@torch.library.custom_op("reforge::sage_per_warp_int8", mutates_args=())
def _sage_per_warp_int8_op(
    q: torch.Tensor,
    k: torch.Tensor,
    km: torch.Tensor | None,
    blkq: int,
    warpq: int,
    blkk: int,
    tensor_layout: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from sageattention import _fused

    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    _tl = 0 if tensor_layout == "NHD" else 1
    if tensor_layout == "HND":
        b, h_qo, qo_len, _ = q.shape
        _, h_kv, kv_len, _ = k.shape
    else:
        b, qo_len, h_qo, _ = q.shape
        _, kv_len, h_kv, _ = k.shape
    q_int8 = torch.empty(q.shape, dtype=torch.int8, device=q.device)
    k_int8 = torch.empty(k.shape, dtype=torch.int8, device=k.device)
    q_scale = torch.empty(
        (b, h_qo, ((qo_len + blkq - 1) // blkq) * (blkq // warpq)),
        device=q.device,
        dtype=torch.float32,
    )
    k_scale = torch.empty((b, h_kv, (kv_len + blkk - 1) // blkk), device=q.device, dtype=torch.float32)
    _fused.quant_per_warp_int8_cuda(q, q_int8, q_scale, blkq, warpq, _tl)
    if km is not None:
        km_sq = km.squeeze(1) if _tl == 0 else km.squeeze(2)
        _fused.quant_per_block_int8_fuse_sub_mean_cuda(k, km_sq, k_int8, k_scale, blkk, _tl)
    else:
        _fused.quant_per_block_int8_cuda(k, k_int8, k_scale, blkk, _tl)
    return q_int8, q_scale, k_int8, k_scale


@_sage_per_warp_int8_op.register_fake
def _sage_per_warp_int8_fake(q, k, km, blkq, warpq, blkk, tensor_layout):
    if tensor_layout == "HND":
        b, h_qo, qo_len, _ = q.shape
        _, h_kv, kv_len, _ = k.shape
    else:
        b, qo_len, h_qo, _ = q.shape
        _, kv_len, h_kv, _ = k.shape
    return (
        torch.empty(q.shape, dtype=torch.int8, device=q.device),
        torch.empty(
            (b, h_qo, ((qo_len + blkq - 1) // blkq) * (blkq // warpq)),
            device=q.device,
            dtype=torch.float32,
        ),
        torch.empty(k.shape, dtype=torch.int8, device=k.device),
        torch.empty((b, h_kv, (kv_len + blkk - 1) // blkk), device=q.device, dtype=torch.float32),
    )


_FINE_OPS: dict[str, tuple] = {}


@functools.cache
def _probe_fine_compile_arch(arch: int) -> str:
    try:
        if arch in (120, 121):
            fused = importlib.import_module("sageattention._fused")
            sm89 = importlib.import_module("sageattention.sm89_compile")
            attn_op = getattr(sm89, "qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf", None)
            needed = (
                "transpose_pad_permute_cuda",
                "scale_fuse_quant_cuda",
                "quant_per_warp_int8_cuda",
                "quant_per_block_int8_fuse_sub_mean_cuda",
            )
            if attn_op is not None and all(hasattr(fused, n) for n in needed):
                _FINE_OPS["sm120_fp8"] = (attn_op, None)
                return "sm120_fp8"
        elif arch == 89:
            fused = importlib.import_module("sageattention._fused")
            sm89 = importlib.import_module("sageattention.sm89_compile")
            qpt = importlib.import_module("sageattention.triton.quant_per_thread")
            attn_op = getattr(sm89, "qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf", None)
            pt_fn = getattr(qpt, "per_thread_int8", None)
            if attn_op is not None and pt_fn is not None and hasattr(fused, "transpose_pad_permute_cuda") and hasattr(fused, "scale_fuse_quant_cuda"):
                _FINE_OPS["sm89_fp8"] = (attn_op, pt_fn)
                return "sm89_fp8"
        elif arch == 90:
            fused = importlib.import_module("sageattention._fused")
            sm90 = importlib.import_module("sageattention.sm90_compile")
            qpt = importlib.import_module("sageattention.triton.quant_per_thread")
            attn_op = getattr(sm90, "qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf", None)
            pt_fn = getattr(qpt, "per_thread_int8", None)
            if attn_op is not None and pt_fn is not None and hasattr(fused, "transpose_pad_permute_cuda") and hasattr(fused, "scale_fuse_quant_cuda"):
                _FINE_OPS["sm90_fp8"] = (attn_op, pt_fn)
                return "sm90_fp8"
        elif arch == 80:
            sm80 = importlib.import_module("sageattention.sm80_compile")
            qpt = importlib.import_module("sageattention.triton.quant_per_thread")
            attn_op = getattr(sm80, "qk_int8_sv_f16_accum_f32_attn", None)
            pt_fn = getattr(qpt, "per_thread_int8", None)
            if attn_op is not None and pt_fn is not None:
                _FINE_OPS["sm80_fp16"] = (attn_op, pt_fn)
                return "sm80_fp16"
    except Exception:
        return ""
    return ""


@torch.compiler.assume_constant_result
def _fine_compile_enabled() -> bool:
    val = os.environ.get("REFORGE_SAGE_FINE_COMPILE", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


@torch.compiler.assume_constant_result
def _fine_compile_kind(device: torch.device) -> str:
    if device.type != "cuda" or not _fine_compile_enabled():
        return ""
    major, minor = torch.cuda.get_device_capability(device)
    return _probe_fine_compile_arch(major * 10 + minor)


def _sage2_fine_compile(
    kind: str, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, tensor_layout: str
) -> torch.Tensor:
    """Fine-grained traceable SageAttention 2 path for torch.compile.

    Exposes smooth_k mean/sub, head-dim padding, and Triton per-thread quant to Inductor
    instead of hiding the full sageattn call behind a single coarse opaque custom op.
    """
    attn_op, per_thread_fn = _FINE_OPS[kind]
    _tl = 0 if tensor_layout == "NHD" else 1
    head_dim_og = q.size(-1)
    if head_dim_og < 64:
        pad = 64 - head_dim_og
        q = F.pad(q, (0, pad))
        k = F.pad(k, (0, pad))
        v = F.pad(v, (0, pad))
    elif 64 < head_dim_og < 128:
        pad = 128 - head_dim_og
        q = F.pad(q, (0, pad))
        k = F.pad(k, (0, pad))
        v = F.pad(v, (0, pad))

    sm_scale = head_dim_og ** -0.5
    seq_dim = 1 if _tl == 0 else 2
    km = k.mean(dim=seq_dim, keepdim=True)

    if kind == "sm120_fp8":
        q_int8, q_scale, k_int8, k_scale = torch.ops.reforge.sage_per_warp_int8(
            q, k, km, 128, 32, 64, tensor_layout
        )
        qk_gran = 2
    else:
        q_int8, q_scale, k_int8, k_scale = per_thread_fn(
            q, k, km, tensor_layout=tensor_layout, BLKQ=128, WARPQ=32, BLKK=64, WARPK=64
        )
        qk_gran = 3

    o = torch.empty(q.size(), dtype=q.dtype, device=q.device)
    if kind == "sm80_fp16":
        v_fp16 = v.to(torch.float16)
        attn_op(q_int8, k_int8, v_fp16, o, q_scale, k_scale, _tl, 0, qk_gran, sm_scale, 0)
    else:
        scale_max = 448.0 if kind == "sm90_fp8" else 2.25
        v_fp8, v_scale = torch.ops.reforge.sage_per_channel_fp8(v, tensor_layout, scale_max)
        attn_op(q_int8, k_int8, v_fp8, o, q_scale, k_scale, v_scale, _tl, 0, qk_gran, sm_scale, 0)

    if head_dim_og != q.size(-1):
        o = o[..., :head_dim_og]
    return o


def _sage_fallback(q, k, v, heads, mask, tensor_layout, skip_output_reshape, **kwargs):
    if tensor_layout == "NHD":
        q, k, v = map(lambda t: t.transpose(1, 2), (q, k, v))
    return comfy_attention.attention_pytorch(q, k, v, heads, mask=mask, skip_reshape=True, skip_output_reshape=skip_output_reshape, **kwargs)


_kernel_error_logged = False


def _log_kernel_error(e):
    # once per process, the fallback itself stays per call because the error can depend on the shapes
    global _kernel_error_logged
    if not _kernel_error_logged:
        _kernel_error_logged = True
        logging.error("Error running sage attention: {}, using pytorch attention instead.".format(e))


def _is_cuda(t: torch.Tensor) -> bool:
    return t.device.type == "cuda"


@torch.compiler.assume_constant_result
def _zero_v_mode() -> str:
    mode = os.environ.get("REFORGE_SAGE_ZERO_V_MODE", "eps").strip().lower()
    return mode if mode in ("safe", "eps", "off") else "eps"


def _guard_zero_v(v: torch.Tensor, tensor_layout: str):
    # per_channel_fp8 in sageattention (SM89/90/120) computes scale = max(|v|) / scale_max
    # and divides v / scale, yielding 0/0 = NaN on channels that are all zero along seq_kv
    # (for example SDXL cross-attention when force_zero_embeddings zeroes an empty negative prompt).
    seq_dim = 1 if tensor_layout == "NHD" else 2
    v_zero = (v == 0).all(dim=seq_dim, keepdim=True)
    v_safe = v.masked_fill(v_zero, 1)
    return v_safe, v_zero


def _guard_zero_v_eps(v: torch.Tensor, tensor_layout: str):
    # Default mode (REFORGE_SAGE_ZERO_V_MODE=eps): replaces all-zero v channels with 1e-4
    # (normal in fp16/bf16 so per_channel_fp8 scale > 0 and no NaN) without touching the
    # full-resolution [B, H, L_q, D] attention output tensor (saves a full output read+write
    # per cross-attention layer in both eager and torch.compile).
    seq_dim = 1 if tensor_layout == "NHD" else 2
    v_zero = (v == 0).all(dim=seq_dim, keepdim=True)
    return v.masked_fill(v_zero, 1e-4), None


def attention_sage_reforge(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    if not _is_cuda(q) or kwargs.get("scale") is not None or kwargs.get("enable_gqa") or kwargs.get("low_precision_attention") is False:
        return comfy_attention.attention_pytorch(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

    if skip_reshape:
        b, _, _, dim_head = q.shape
        if not skip_output_reshape and q.stride(1) < q.stride(2):
            # Inputs arrived as NHD-strided views transposed to (B, H, S, D) (e.g. Anima/Flux/Wan/Lumina/Qwen).
            # View-transposing back to (B, S, H, D) restores NHD contiguity and lets Sage2 write NHD output
            # directly so the final reshape(b, -1, heads * dim_head) is a zero-copy view.
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            tensor_layout = "NHD"
        else:
            tensor_layout = "HND"
    else:
        b, _, dim_head = q.shape
        dim_head //= heads
        q, k, v = map(lambda t: t.view(b, -1, heads, dim_head), (q, k, v))
        tensor_layout = "NHD"

    if mask is not None or dim_head > 128 or q.dtype not in (torch.float16, torch.bfloat16):
        return _sage_fallback(q, k, v, heads, mask, tensor_layout, skip_output_reshape, attn_precision=attn_precision, **kwargs)

    seq_dim = 1 if tensor_layout == "NHD" else 2
    # Only cross-attention (seq_q != seq_kv) or single-token KV can carry all-zero conditioning
    # channels (e.g. SDXL force_zero_embeddings). Self-attention and joint MMDiT attention mix
    # projected image/video latents along seq_kv, so skipping the guard avoids 5 extra kernels
    # and two full-tensor copies per self-attention block in eager mode.
    if q.shape[seq_dim] != v.shape[seq_dim] or v.shape[seq_dim] <= 1:
        zero_v_mode = _zero_v_mode()
        if zero_v_mode == "safe":
            v_in, v_zero = _guard_zero_v(v, tensor_layout)
        elif zero_v_mode == "eps":
            v_in, v_zero = _guard_zero_v_eps(v, tensor_layout)
        else:
            v_in, v_zero = v, None
    else:
        v_in, v_zero = v, None

    compiling = torch.compiler.is_compiling()
    if compiling:
        fine_kind = _fine_compile_kind(q.device)
        if fine_kind:
            out = _sage2_fine_compile(fine_kind, q, k, v_in, tensor_layout)
        else:
            out = torch.ops.reforge.sageattn(q, k, v_in, tensor_layout)
    else:
        try:
            out = _sage_kernel(q.device)(q, k, v_in, tensor_layout=tensor_layout, is_causal=False)
        except Exception as e:
            _log_kernel_error(e)
            return _sage_fallback(q, k, v, heads, mask, tensor_layout, skip_output_reshape, attn_precision=attn_precision, **kwargs)
    if v_zero is not None:
        if compiling:
            out = torch.where(v_zero, out.new_zeros(()), out)
        else:
            out.masked_fill_(v_zero, 0)
    if tensor_layout == "HND":
        if not skip_output_reshape:
            out = out.transpose(1, 2).reshape(b, -1, heads * dim_head)
    else:
        if skip_output_reshape:
            out = out.transpose(1, 2)
        else:
            out = out.reshape(b, -1, heads * dim_head)
    return out


def register():
    if "sage_reforge" not in comfy_attention.REGISTERED_ATTENTION_FUNCTIONS:
        comfy_attention.register_attention_function("sage_reforge", attention_sage_reforge)
