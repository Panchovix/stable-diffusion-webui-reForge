import functools
import importlib.util
import logging
import os

import torch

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
    return _sage_kernel(q.device)(q, k, v, tensor_layout=tensor_layout, is_causal=False).contiguous()


@_sageattn_op.register_fake
def _sageattn_fake(q, k, v, tensor_layout):
    return q.new_empty((*q.shape[:-1], v.shape[-1]))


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
    mode = os.environ.get("REFORGE_SAGE_ZERO_V_MODE", "safe").strip().lower()
    return mode if mode in ("safe", "eps", "off") else "safe"


def _guard_zero_v(v: torch.Tensor, tensor_layout: str):
    # per_channel_fp8 in sageattention (SM89/90/120) computes scale = max(|v|) / scale_max
    # and divides v / scale, yielding 0/0 = NaN on channels that are all zero along seq_kv
    # (for example SDXL cross-attention when force_zero_embeddings zeroes an empty negative prompt).
    seq_dim = 1 if tensor_layout == "NHD" else 2
    v_zero = (v == 0).all(dim=seq_dim, keepdim=True)
    v_safe = v.masked_fill(v_zero, 1)
    return v_safe, v_zero


def _guard_zero_v_eps(v: torch.Tensor, tensor_layout: str):
    # Opt-in A/B mode (REFORGE_SAGE_ZERO_V_MODE=eps): replaces all-zero v channels with 1e-4
    # (normal in fp16/bf16 so per_channel_fp8 scale > 0 and no NaN) without touching the
    # full-resolution [B, H, L_q, D] attention output tensor.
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
