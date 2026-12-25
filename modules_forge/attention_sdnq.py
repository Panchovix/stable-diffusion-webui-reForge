import importlib.util
import logging
import os

import torch


MIN_HEAD_DIM = 32
MIN_HEAD_DIM_FP16 = 16
MAX_HEAD_DIM = 256

_DTYPE_ALIASES = {
    "int8": "int8",
    "float8_e4m3fn": "float8_e4m3fn",
    "fp8": "float8_e4m3fn",
    "float16": "float16",
    "fp16": "float16",
}

_DYNAMO_CONFIG_KEYS = (
    "recompile_limit",
    "cache_size_limit",
    "accumulated_recompile_limit",
    "accumulated_cache_size_limit",
)

_cached_kernel = None
_logged_error_keys: set[tuple[str, str]] = set()


def _has_package(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def available() -> tuple[bool, str | None]:
    """Check whether sdnq and triton are installed without importing either package or probing GPUs."""
    has_sdnq = _has_package("sdnq")
    has_triton = _has_package("triton")
    if has_sdnq and has_triton:
        return True, None
    if not has_sdnq and not has_triton:
        return False, "sdnq and triton packages are not installed"
    if not has_sdnq:
        return False, "sdnq package is not installed"
    return False, "triton package is not installed"


def _is_cuda(t: torch.Tensor) -> bool:
    return t.device.type == "cuda"


def _attn_options() -> tuple[str, bool, bool]:
    try:
        from modules import shared
        opts = getattr(shared, "opts", None)
    except Exception:
        opts = None
    if opts is None:
        return "int8", True, False
    raw_dtype = getattr(opts, "sdnq_attn_dtype", "int8")
    if isinstance(raw_dtype, str):
        matmul_dtype = _DTYPE_ALIASES.get(raw_dtype.strip().lower(), "int8")
    else:
        matmul_dtype = "int8"
    smooth_k = bool(getattr(opts, "sdnq_attn_smooth_k", True))
    use_hadamard = bool(getattr(opts, "sdnq_attn_hadamard", False))
    return matmul_dtype, smooth_k, use_hadamard


def _safe_import_sdnq(device="cpu", allow_compile: bool = False):
    """Lazily import sdnq via sdnq_quant.import_sdnq when available, or with equivalent env hygiene."""
    try:
        from modules_forge import sdnq_quant
        import_fn = getattr(sdnq_quant, "import_sdnq", None)
    except Exception:
        import_fn = None
    if callable(import_fn):
        return import_fn(device=device, allow_compile=allow_compile)

    device_str = "cpu" if device is None else str(device)
    os.environ.setdefault("SDNQ_REGISTER_TRANSFORMERS", "0")
    os.environ.setdefault("SDNQ_REGISTER_DIFFUSERS", "0")
    if "SDNQ_DEVICE" not in os.environ:
        os.environ["SDNQ_DEVICE"] = "cpu" if device_str.startswith("cpu") else device_str
    if "SDNQ_USE_TORCH_COMPILE" not in os.environ:
        if not allow_compile or device_str.startswith("cpu"):
            os.environ["SDNQ_USE_TORCH_COMPILE"] = "0"

    dynamo_cfg = getattr(getattr(torch, "_dynamo", None), "config", None)
    saved = {}
    if dynamo_cfg is not None:
        for key in _DYNAMO_CONFIG_KEYS:
            if hasattr(dynamo_cfg, key):
                saved[key] = getattr(dynamo_cfg, key)
    # Upstream sdnq/common.py evaluates torch.cuda.is_available() eagerly as the
    # default arg to os.environ.get("SDNQ_DEVICE", ...) even when SDNQ_DEVICE="cpu".
    mask_cuda = device_str.startswith("cpu")
    orig_cuda_is_available = torch.cuda.is_available if mask_cuda else None
    if mask_cuda:
        torch.cuda.is_available = lambda: False
    try:
        import sdnq
        return sdnq
    finally:
        if mask_cuda and orig_cuda_is_available is not None:
            torch.cuda.is_available = orig_cuda_is_available
        if dynamo_cfg is not None:
            for key, val in saved.items():
                setattr(dynamo_cfg, key, val)


def _ensure_triton_allocator(device=None):
    if torch.compiler.is_compiling():
        return
    try:
        from modules_forge import sdnq_quant
        fn = getattr(sdnq_quant, "ensure_triton_allocator", None)
        if callable(fn):
            fn(device)
            return
    except Exception:
        pass
    if device is not None and str(device).lower().startswith("cpu"):
        return
    try:
        import triton
        from triton.runtime import _allocation
        if isinstance(_allocation._allocator.get(), _allocation.NullAllocator) and hasattr(triton, "set_allocator"):
            triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8, device="cuda"))
    except Exception:
        pass


def _sdnq_kernel(device=None):
    global _cached_kernel
    if device is not None:
        _ensure_triton_allocator(device)
    if _cached_kernel is not None:
        return _cached_kernel
    dev_arg = "cpu" if device is None else str(device)
    _safe_import_sdnq(device=dev_arg, allow_compile=False)
    from sdnq.kernels.triton_atten import sdnq_triton_atten
    _cached_kernel = sdnq_triton_atten
    return _cached_kernel


def _log_kernel_error(e: Exception, matmul_dtype: str = ""):
    # once per (dtype, error_type) so a failing dtype doesn't spam or mask another dtype's error
    key = (str(matmul_dtype), type(e).__name__)
    if key not in _logged_error_keys:
        _logged_error_keys.add(key)
        logging.error("Error running sdnq attention (%s): %s, using pytorch attention instead.", matmul_dtype or "default", e)


def _fallback_pytorch(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    import comfy.ldm.modules.attention as comfy_attention
    return comfy_attention.attention_pytorch(
        q,
        k,
        v,
        heads,
        mask=mask,
        attn_precision=attn_precision,
        skip_reshape=skip_reshape,
        skip_output_reshape=skip_output_reshape,
        **kwargs,
    )


def _normalize_mask(mask, device, batch: int, q_heads: int, q_len: int, k_len: int):
    if mask is None:
        return True, None
    if not isinstance(mask, torch.Tensor):
        return False, None
    if mask.device != device or mask.dtype not in (torch.bool, torch.float16, torch.bfloat16, torch.float32):
        return False, None
    if mask.ndim == 2:
        attn_mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.ndim == 3:
        # ComfyUI 3D masks are (B, Q, K); insert the heads axis to match attention_pytorch
        # (sdnq.get_attn_inputs unsqueezes dim 0, which would misplace B into heads).
        attn_mask = mask.unsqueeze(1)
    elif mask.ndim == 4:
        attn_mask = mask
    else:
        return False, None
    mz, mh, mqn, mkn = attn_mask.shape
    if mz not in (1, batch) or mh not in (1, q_heads) or mqn not in (1, q_len) or mkn not in (1, k_len):
        return False, None
    return True, attn_mask


def attention_sdnq_reforge(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    if (
        not _is_cuda(q)
        or k.device != q.device
        or v.device != q.device
        or q.dtype not in (torch.float16, torch.bfloat16)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or q.requires_grad
        or k.requires_grad
        or v.requires_grad
        or kwargs.get("low_precision_attention") is False
    ):
        return _fallback_pytorch(
            q, k, v, heads,
            mask=mask, attn_precision=attn_precision,
            skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
            **kwargs,
        )

    matmul_dtype, smooth_k, use_hadamard = _attn_options()
    min_dim = MIN_HEAD_DIM_FP16 if matmul_dtype == "float16" else MIN_HEAD_DIM
    enable_gqa = bool(kwargs.get("enable_gqa", False))

    if skip_reshape:
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            return _fallback_pytorch(
                q, k, v, heads,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                **kwargs,
            )
        b, q_heads, q_len, dim_head = q.shape
        kb, k_heads, k_len, k_dim_head = k.shape
        vb, v_heads, v_len, v_dim_head = v.shape
        if (
            b <= 0 or kb != b or vb != b
            or q_len <= 0 or k_len <= 0 or v_len != k_len
            or q_heads <= 0 or k_heads <= 0 or v_heads <= 0
            or dim_head != k_dim_head
            or dim_head < min_dim or dim_head > MAX_HEAD_DIM
            or v_dim_head < min_dim or v_dim_head > MAX_HEAD_DIM
        ):
            return _fallback_pytorch(
                q, k, v, heads,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                **kwargs,
            )
        if enable_gqa:
            if q_heads % k_heads != 0 or q_heads % v_heads != 0:
                return _fallback_pytorch(
                    q, k, v, heads,
                    mask=mask, attn_precision=attn_precision,
                    skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                    **kwargs,
                )
        elif k_heads != q_heads or v_heads != q_heads:
            return _fallback_pytorch(
                q, k, v, heads,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                **kwargs,
            )
        q_hnd, k_hnd, v_hnd = q, k, v
    else:
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3 or heads <= 0 or q.shape[-1] % heads != 0:
            return _fallback_pytorch(
                q, k, v, heads,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                **kwargs,
            )
        b, q_len, inner_dim = q.shape
        k_len = k.shape[1]
        v_len = v.shape[1]
        dim_head = inner_dim // heads
        if (
            b <= 0 or k.shape[0] != b or v.shape[0] != b
            or q_len <= 0 or k_len <= 0 or v_len != k_len
            or dim_head < min_dim or dim_head > MAX_HEAD_DIM
            or k.shape[-1] % dim_head != 0 or v.shape[-1] % dim_head != 0
        ):
            return _fallback_pytorch(
                q, k, v, heads,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                **kwargs,
            )
        q_heads = heads
        k_heads = k.shape[-1] // dim_head
        v_heads = v.shape[-1] // dim_head
        if enable_gqa:
            if k_heads <= 0 or v_heads <= 0 or q_heads % k_heads != 0 or q_heads % v_heads != 0:
                return _fallback_pytorch(
                    q, k, v, heads,
                    mask=mask, attn_precision=attn_precision,
                    skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                    **kwargs,
                )
        elif k_heads != q_heads or v_heads != q_heads:
            return _fallback_pytorch(
                q, k, v, heads,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                **kwargs,
            )
        v_dim_head = dim_head
        q_hnd = q.reshape(b, q_len, q_heads, dim_head).transpose(1, 2)
        k_hnd = k.reshape(b, k_len, k_heads, dim_head).transpose(1, 2)
        v_hnd = v.reshape(b, v_len, v_heads, dim_head).transpose(1, 2)

    mask_ok, attn_mask = _normalize_mask(mask, q.device, b, q_heads, q_len, k_len)
    if not mask_ok:
        return _fallback_pytorch(
            q, k, v, heads,
            mask=mask, attn_precision=attn_precision,
            skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
            **kwargs,
        )

    scale = kwargs.get("scale", None)
    if torch.compiler.is_compiling():
        kernel = _sdnq_kernel(q.device)
        out = kernel(
            q_hnd,
            k_hnd,
            v_hnd,
            attn_mask=attn_mask,
            is_causal=False,
            scale=scale,
            enable_gqa=enable_gqa,
            smooth_k=smooth_k,
            use_hadamard=use_hadamard,
            matmul_dtype=matmul_dtype,
        )
    else:
        try:
            _ensure_triton_allocator(q.device)
            kernel = _sdnq_kernel(q.device)
            out = kernel(
                q_hnd,
                k_hnd,
                v_hnd,
                attn_mask=attn_mask,
                is_causal=False,
                scale=scale,
                enable_gqa=enable_gqa,
                smooth_k=smooth_k,
                use_hadamard=use_hadamard,
                matmul_dtype=matmul_dtype,
            )
        except torch.OutOfMemoryError:
            raise
        except Exception as e:
            _log_kernel_error(e, matmul_dtype=matmul_dtype)
            return _fallback_pytorch(
                q, k, v, heads,
                mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                **kwargs,
            )

    if not skip_output_reshape:
        out = out.transpose(1, 2).reshape(b, q_len, q_heads * v_dim_head)
    return out


def function(device=None):
    """Return the ComfyUI-compatible SDNQ attention callable when sdnq + triton are installed, else None."""
    ok, _reason = available()
    if not ok:
        return None
    if device is not None and not str(device).lower().startswith("cpu"):
        _ensure_triton_allocator(device)
    return attention_sdnq_reforge


def register():
    import comfy.ldm.modules.attention as comfy_attention
    if "sdnq_reforge" not in comfy_attention.REGISTERED_ATTENTION_FUNCTIONS:
        comfy_attention.register_attention_function("sdnq_reforge", attention_sdnq_reforge)
