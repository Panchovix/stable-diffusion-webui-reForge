import functools
import importlib
import logging
import os

import torch
import torch.nn.functional as F

import comfy.ldm.modules.attention as comfy_attention


@functools.cache
def function(device):
    if not comfy_attention.SAGE_ATTENTION3_IS_AVAILABLE:
        logging.warning("Sage attention 3 requested but the sageattn3 package is not available, using the default attention")
        return None
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] not in (10, 12):
        logging.warning("Sage attention 3 requested but it needs a Blackwell GPU, using the default attention")
        return None
    return attention_sage3_reforge


def attention_sage3_reforge(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    # the sageattn3 kernels take head sizes 64 and 128 only, and ComfyUI's sage 3 repeats k and v for GQA and ignores scale and low_precision_attention
    dim_head = q.shape[-1] if skip_reshape else q.shape[-1] // heads
    if dim_head not in (64, 128) or kwargs.get("scale") is not None or kwargs.get("enable_gqa") or kwargs.get("low_precision_attention") is False:
        return comfy_attention.attention_pytorch(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
    return comfy_attention.attention3_sage(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)


@functools.cache
def _kernel():
    from sageattn3 import sageattn3_blackwell
    return sageattn3_blackwell


_kernel_error_logged = False
_SAGE3_API: dict = {}


@functools.cache
def _probe_fine_api() -> bool:
    try:
        api = importlib.import_module("sageattn3.api")
        names = (
            "blockscaled_fp4_attn",
            "scale_and_quant_fp4",
            "scale_and_quant_fp4_permute",
            "scale_and_quant_fp4_transpose",
            "triton_group_mean",
        )
        funcs = {n: getattr(api, n, None) for n in names}
        if all(funcs.values()):
            _SAGE3_API.update(funcs)
            return True
    except Exception:
        return False
    return False


@torch.compiler.assume_constant_result
def _fine_compile_enabled() -> bool:
    val = os.environ.get("REFORGE_SAGE3_FINE_COMPILE", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


@torch.compiler.assume_constant_result
def _fine_compile_ready(device: torch.device) -> bool:
    return device.type == "cuda" and _fine_compile_enabled() and _probe_fine_api()


@torch.library.custom_op("reforge::sage3_fp4_core", mutates_args=())
def _sage3_fp4_core(
    q_pad: torch.Tensor,
    k_pad: torch.Tensor,
    v_pad: torch.Tensor,
    delta_s: torch.Tensor,
    kl: int,
    is_causal: bool,
    per_block_mean: bool,
) -> torch.Tensor:
    global _kernel_error_logged
    try:
        if not _SAGE3_API:
            _probe_fine_api()
        is_bf16 = q_pad.dtype == torch.bfloat16
        q_c = q_pad if q_pad.is_contiguous() else q_pad.contiguous()
        k_c = k_pad if k_pad.is_contiguous() else k_pad.contiguous()
        v_c = v_pad if v_pad.is_contiguous() else v_pad.contiguous()
        ds_c = delta_s if delta_s.is_contiguous() else delta_s.contiguous()
        qlist = _SAGE3_API["scale_and_quant_fp4"](q_c)
        klist = _SAGE3_API["scale_and_quant_fp4_permute"](k_c)
        vlist = _SAGE3_API["scale_and_quant_fp4_transpose"](v_c)
        out = _SAGE3_API["blockscaled_fp4_attn"](
            qlist, klist, vlist, ds_c, kl, is_causal, per_block_mean, is_bf16
        )[0]
    except Exception as e:
        if not _kernel_error_logged:
            _kernel_error_logged = True
            logging.error("Error running SageAttention3: %s, falling back to pytorch attention.", e)
        out = F.scaled_dot_product_attention(
            q_pad, k_pad[:, :, :kl, :], v_pad[:, :, :kl, :], is_causal=is_causal
        )
    return out if (out.is_contiguous() and out.shape == q_pad.shape) else out.contiguous()


@_sage3_fp4_core.register_fake
def _sage3_fp4_core_fake(q_pad, k_pad, v_pad, delta_s, kl, is_causal, per_block_mean):
    return q_pad.new_empty(q_pad.shape)


def _pad_128(x: torch.Tensor) -> torch.Tensor:
    seq_len = x.size(2)
    pad_len = (128 - seq_len % 128) % 128
    if pad_len == 0:
        return x.contiguous()
    return F.pad(x, (0, 0, 0, pad_len), value=0).contiguous()


def _sage3_fine_blackwell(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = False,
    per_block_mean: bool = True,
) -> torch.Tensor:
    """Fine-grained traceable SageAttention 3 path for torch.compile.

    Traces preprocess_qkv (out-of-place k mean subtraction, pad_128, triton_group_mean,
    delta_s matmul) and output length slicing directly in Inductor while wrapping only
    the FP4 CUDA quantization + attention kernel in reforge::sage3_fp4_core.
    """
    if q.size(-1) >= 256:
        return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
    ql = q.size(2)
    kl = k.size(2)
    # Out-of-place subtraction avoids mutating caller k and eliminates the k.clone() copy.
    k = k - k.mean(dim=-2, keepdim=True)
    q_p = _pad_128(q)
    k_p = _pad_128(k)
    v_p = _pad_128(v)
    if per_block_mean:
        q_p, qm = _SAGE3_API["triton_group_mean"](q_p)
    else:
        qm = q_p.mean(dim=-2, keepdim=True)
        q_p = q_p - qm
    delta_s = torch.matmul(qm, k_p.transpose(-2, -1)).to(torch.float32).contiguous()
    out = torch.ops.reforge.sage3_fp4_core(q_p, k_p, v_p, delta_s, kl, is_causal, per_block_mean)
    if out.size(2) != ql:
        out = out[:, :, :ql, :]
    return out


@torch.library.custom_op("reforge::sageattn3", mutates_args=())
def _sageattn3_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    global _kernel_error_logged
    try:
        # sageattn3_blackwell mutates k in-place (k -= k.mean(...)).
        # If k is non-contiguous (e.g. permuted view from skip_reshape=False), .contiguous()
        # creates the single copy needed without double-cloning; otherwise clone to avoid mutating caller k.
        k_in = k.contiguous() if not k.is_contiguous() else k.clone()
        out = _kernel()(q, k_in, v, is_causal=False)
    except Exception as e:
        if not _kernel_error_logged:
            _kernel_error_logged = True
            logging.error("Error running SageAttention3: %s, falling back to pytorch attention.", e)
        out = F.scaled_dot_product_attention(q, k, v)
    return out if out.is_contiguous() else out.contiguous()


@_sageattn3_op.register_fake
def _sageattn3_fake(q, k, v):
    return q.new_empty((*q.shape[:-1], v.shape[-1]))


def _sageattn3_blackwell(q, k, v, attn_mask=None, is_causal=False, per_block_mean=True, **kwargs):
    if torch.compiler.is_compiling():
        if attn_mask is None and not kwargs and _fine_compile_ready(q.device):
            return _sage3_fine_blackwell(q, k, v, is_causal=is_causal, per_block_mean=per_block_mean)
        return torch.ops.reforge.sageattn3(q, k, v)
    if attn_mask is not None or not per_block_mean or kwargs:
        return _kernel()(q, k, v, attn_mask=attn_mask, is_causal=is_causal, per_block_mean=per_block_mean, **kwargs)
    return _kernel()(q, k, v, is_causal=is_causal)


def compile_through_op():
    comfy_attention.sageattn3_blackwell = _sageattn3_blackwell
