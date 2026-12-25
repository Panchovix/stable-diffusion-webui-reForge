import functools
import logging

import torch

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
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    return out.contiguous()


@_sageattn3_op.register_fake
def _sageattn3_fake(q, k, v):
    return q.new_empty((*q.shape[:-1], v.shape[-1]))


def _sageattn3_blackwell(q, k, v, is_causal=False):
    if torch.compiler.is_compiling():
        return torch.ops.reforge.sageattn3(q, k, v)
    return _kernel()(q, k, v, is_causal=is_causal)


def compile_through_op():
    comfy_attention.sageattn3_blackwell = _sageattn3_blackwell
