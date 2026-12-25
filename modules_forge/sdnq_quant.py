"""Core SDNQ (SD.Next Quantization) engine for reForge.

Provides lazy, side-effect-safe `sdnq` importing, runtime configuration and cache
signatures, the `SDNQLayout` `comfy_kitchen.tensor.QuantizedLayout` integration
(AIMDO VBAR + ModelPatcher + quantized matmul + geometry-preserving requantize),
and on-the-fly state_dict quantization for diffusion models and text encoders.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import importlib
import importlib.util
import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

OPTION_NAME = "sdnq"

SETTINGS_KEYS: tuple[str, ...] = (
    "sdnq_weights_dtype",
    "sdnq_quantized_matmul",
    "sdnq_weights_dtype_te",
    "sdnq_use_svd",
    "sdnq_svd_rank",
    "sdnq_svd_steps",
    "sdnq_quantize_on_gpu",
    "sdnq_group_size",
    "sdnq_use_hadamard",
    "sdnq_hadamard_group_size",
    "sdnq_use_codebook",
    "sdnq_use_dynamic_quantization",
    "sdnq_dynamic_loss_threshold",
    "sdnq_dequantize_fp32",
    "sdnq_lora_mode",
    "sdnq_modules_to_not_convert",
    "sdnq_quantize_conv_layers",
    "sdnq_quantize_embedding_layers",
)

_DEFAULT_MIN_NUMEL = 16384
_DEFAULT_MIN_CHANNEL = 32
_QUANTIZED_MATMUL_MIN_TOKENS = 32

_OPTIONAL_TENSOR_FIELDS: tuple[str, ...] = (
    "scale_2",
    "scale_zero_point",
    "zero_point",
    "zero_point_scale",
    "zero_point_2",
    "svd_up",
    "svd_down",
)

_DYNAMO_LIMIT_ATTRS: tuple[str, ...] = (
    "recompile_limit",
    "cache_size_limit",
    "accumulated_recompile_limit",
    "accumulated_cache_size_limit",
)

# Combined skip tokens from int8_convrot._SKIP_TOKENS + sdnq.common.common_skip_keys
# + sensitive LLM/TE heads. Defined statically so importing this module never imports sdnq.
_SKIP_TOKENS: tuple[str, ...] = (
    # int8_convrot sensitive tokens
    "final_layer",
    "final_linear",
    "proj_out",
    "norm_out",
    "embed",
    "emb_in",
    "emb_layers",
    "label_emb",
    "adaln",
    "modulation",
    "time_in",
    "txt_in",
    "img_in",
    "vector_in",
    "guidance_in",
    "ref_time_in",
    "ref_latent",
    "input_proj",
    "llm_cond",
    "llm_adapter",
    # sdnq.common.common_skip_keys (normalized)
    "time_embed",
    "context_embedder",
    "condition_embedder",
    "x_embedder",
    "t_embedder",
    "timestep_embedder",
    "target_timestep_embedder",
    "y_embedder",
    "proj_in",
    "vid_in",
    "emb_out",
    "txt_out",
    "img_out",
    "vid_out",
    "multi_modal_projector",
    "time_text_embed",
    "patch_embedding",
    "patch_embed",
    "patch_emb",
    # TE / LLM heads & token tables
    "lm_head",
    "embed_tokens",
)

# Segment-exact skip names to avoid substring false positives on short identifiers.
_SKIP_SEGMENTS: frozenset[str] = frozenset({
    "wte",
    "conv_in",
    "conv_out",
})

# Exact key suffixes for non-linear 2D weights (e.g., T5 tied token embedding `shared.weight`).
_SKIP_EXACT_WEIGHT_SUFFIXES: tuple[str, ...] = (
    "shared.weight",
)

_IMPORT_LOCK = threading.RLock()
_LAYOUT_LOCK = threading.RLock()
_SDNQ_MODULE: Any = None
_SDNQ_LAYOUT_CLS: Any = None


def is_available() -> bool:
    """Return True if the `sdnq` package is importable, without importing it."""
    try:
        return importlib.util.find_spec("sdnq") is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def _is_cpu_device(device) -> bool:
    if device is None:
        return False
    if isinstance(device, torch.device):
        return device.type == "cpu"
    text = str(device).strip().lower()
    return text == "cpu" or text.startswith("cpu:")


def _normalize_import_device(device) -> str:
    if device is None or _is_cpu_device(device):
        return "cpu"
    try:
        dev = torch.device(device)
    except Exception:
        return "cpu"
    if dev.type == "cpu":
        return "cpu"
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            return "cpu"
        return str(dev)
    return str(dev)


def _triton_cuda_allocator(size: int, align: int, stream: int | None):
    del align, stream
    return torch.empty(size, dtype=torch.int8, device="cuda")


def ensure_triton_allocator(device=None) -> None:
    """Ensure the active thread/context has a Triton runtime allocator for TMA/scratch kernels.

    Triton 3.x stores `_allocator` in a `ContextVar`, so worker threads (FastAPI/Gradio/main_thread)
    start with `NullAllocator` until configured in that thread. Must not be called while
    `torch.compiler.is_compiling()` is True because `triton.set_allocator` triggers a graph break.
    """
    if torch.compiler.is_compiling():
        return
    if device is not None and _is_cpu_device(device):
        return
    try:
        import triton
    except ImportError:
        return
    set_alloc = getattr(triton, "set_allocator", None)
    if set_alloc is None:
        return
    try:
        from triton.runtime import _allocation
        cur = _allocation._allocator.get()
        if not isinstance(cur, _allocation.NullAllocator):
            return
    except Exception:
        pass
    set_alloc(_triton_cuda_allocator)


def import_sdnq(device="cpu", allow_compile: bool = False):
    """Lazily import `sdnq` without mutating global torch._dynamo limits or touching GPUs on CPU.

    Sets `SDNQ_REGISTER_TRANSFORMERS=0`, `SDNQ_REGISTER_DIFFUSERS=0`, explicit `SDNQ_DEVICE`,
    and `SDNQ_USE_TORCH_COMPILE="0"` when `not allow_compile` or on CPU, while snapshotting
    and restoring `torch._dynamo.config` limits around the import. Also stubs
    `torch.cuda.is_available` during CPU import because upstream `sdnq.common` evaluates
    the fallback argument of `os.environ.get("SDNQ_DEVICE", ...)` eagerly.
    """
    global _SDNQ_MODULE

    with _IMPORT_LOCK:
        target_dev = _normalize_import_device(device)
        is_cpu = target_dev == "cpu"

        os.environ["SDNQ_REGISTER_TRANSFORMERS"] = "0"
        os.environ["SDNQ_REGISTER_DIFFUSERS"] = "0"
        os.environ["SDNQ_DEVICE"] = target_dev
        os.environ.setdefault("SDNQ_USE_OPENVINO_MM", "0")
        if not allow_compile or is_cpu:
            os.environ["SDNQ_USE_TORCH_COMPILE"] = "0"

        if "sdnq" in sys.modules:
            _SDNQ_MODULE = sys.modules["sdnq"]
            if not is_cpu:
                ensure_triton_allocator(target_dev)
            return _SDNQ_MODULE

        dynamo_cfg = getattr(getattr(torch, "_dynamo", None), "config", None)
        saved_limits: dict[str, Any] = {}
        if dynamo_cfg is not None:
            for attr in _DYNAMO_LIMIT_ATTRS:
                if hasattr(dynamo_cfg, attr):
                    saved_limits[attr] = getattr(dynamo_cfg, attr)

        saved_cuda_is_available = None
        if is_cpu:
            saved_cuda_is_available = torch.cuda.is_available
            torch.cuda.is_available = lambda: False  # type: ignore[assignment]

        try:
            mod = importlib.import_module("sdnq")
            _SDNQ_MODULE = mod
            if not is_cpu:
                ensure_triton_allocator(target_dev)
            return mod
        finally:
            if saved_cuda_is_available is not None:
                torch.cuda.is_available = saved_cuda_is_available  # type: ignore[assignment]
            if dynamo_cfg is not None:
                for attr, value in saved_limits.items():
                    try:
                        setattr(dynamo_cfg, attr, value)
                    except Exception:
                        pass


def _parse_skip_list(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (list, tuple, set)):
        items = [str(x).strip() for x in raw]
    else:
        items = [part.strip() for part in re.split(r"[,;\n\r]+", str(raw))]
    return tuple(x for x in items if x)


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _resolve_matmul_setting(raw: Any, force_cpu: bool) -> tuple[bool, str | None]:
    if force_cpu:
        return False, None
    if isinstance(raw, bool):
        return (True, None) if raw else (False, None)
    val = str(raw if raw is not None else "disabled").strip().lower()
    if val in ("", "disabled", "none", "false", "off", "0"):
        return False, None
    if val in ("auto", "true", "on", "1"):
        return True, None
    return True, val


@dataclass(frozen=True)
class SDNQRuntimeConfig:
    """Resolved, hashable runtime configuration for SDNQ quantization."""

    role: str = "diffusion"
    weights_dtype: str = "int8"
    use_quantized_matmul: bool = False
    quantized_matmul_dtype: str | None = None
    use_svd: bool = False
    svd_rank: int = 32
    svd_steps: int = 8
    quantize_on_gpu: bool = True
    group_size: int = 0
    use_hadamard: bool = False
    hadamard_group_size: int = 256
    use_codebook: bool = False
    use_dynamic_quantization: bool = False
    dynamic_loss_threshold: float | None = None
    dequantize_fp32: bool = True
    lora_mode: str = "auto"
    modules_to_not_convert: tuple[str, ...] = ()
    quantize_conv_layers: bool = False
    quantize_embedding_layers: bool = False


def _shared_opts():
    try:
        from modules import shared
        return getattr(shared, "opts", None)
    except Exception:
        return None


def _opt(opts: Any, key: str, default: Any) -> Any:
    if opts is None:
        return default
    val = getattr(opts, key, default)
    return default if val is None else val


def get_config(role: str = "diffusion", load_device=None) -> SDNQRuntimeConfig:
    """Read SDNQ settings from `shared.opts` safely, enforcing CPU constraints when needed."""
    opts = _shared_opts()
    is_cpu = _is_cpu_device(load_device)

    base_dtype = str(_opt(opts, "sdnq_weights_dtype", "int8")).strip() or "int8"
    if role == "text_encoder":
        te_raw = str(_opt(opts, "sdnq_weights_dtype_te", "Same as model")).strip()
        if not te_raw or te_raw.lower() in ("same as model", "same", "auto"):
            weights_dtype = base_dtype
        else:
            weights_dtype = te_raw
    else:
        weights_dtype = base_dtype

    use_qmm, qmm_dtype = _resolve_matmul_setting(
        _opt(opts, "sdnq_quantized_matmul", "disabled"),
        force_cpu=is_cpu,
    )

    quantize_on_gpu = False if is_cpu else bool(_opt(opts, "sdnq_quantize_on_gpu", True))
    use_svd = bool(_opt(opts, "sdnq_use_svd", False))
    svd_rank = max(1, _safe_int(_opt(opts, "sdnq_svd_rank", 32), 32))
    svd_steps = max(1, _safe_int(_opt(opts, "sdnq_svd_steps", 8), 8))
    group_size = _safe_int(_opt(opts, "sdnq_group_size", 0), 0)
    use_hadamard = bool(_opt(opts, "sdnq_use_hadamard", False))
    hadamard_group_size = max(4, _safe_int(_opt(opts, "sdnq_hadamard_group_size", 256), 256))
    use_codebook = bool(_opt(opts, "sdnq_use_codebook", False))
    use_dynamic = bool(_opt(opts, "sdnq_use_dynamic_quantization", False))

    raw_thresh = _safe_float(_opt(opts, "sdnq_dynamic_loss_threshold", -1.0), -1.0)
    dynamic_loss_threshold = None if raw_thresh < 0 else raw_thresh

    dequantize_fp32 = bool(_opt(opts, "sdnq_dequantize_fp32", True))
    lora_mode = str(_opt(opts, "sdnq_lora_mode", "auto")).strip().lower() or "auto"
    if lora_mode not in ("auto", "sidechannel", "requantize"):
        lora_mode = "auto"

    modules_to_not_convert = _parse_skip_list(_opt(opts, "sdnq_modules_to_not_convert", ""))
    quantize_conv_layers = bool(_opt(opts, "sdnq_quantize_conv_layers", False))
    quantize_embedding_layers = bool(_opt(opts, "sdnq_quantize_embedding_layers", False))

    return SDNQRuntimeConfig(
        role=role,
        weights_dtype=weights_dtype,
        use_quantized_matmul=use_qmm,
        quantized_matmul_dtype=qmm_dtype,
        use_svd=use_svd,
        svd_rank=svd_rank,
        svd_steps=svd_steps,
        quantize_on_gpu=quantize_on_gpu,
        group_size=group_size,
        use_hadamard=use_hadamard,
        hadamard_group_size=hadamard_group_size,
        use_codebook=use_codebook,
        use_dynamic_quantization=use_dynamic,
        dynamic_loss_threshold=dynamic_loss_threshold,
        dequantize_fp32=dequantize_fp32,
        lora_mode=lora_mode,
        modules_to_not_convert=modules_to_not_convert,
        quantize_conv_layers=quantize_conv_layers,
        quantize_embedding_layers=quantize_embedding_layers,
    )


def _active_role_option(role: str) -> str:
    opts = _shared_opts()
    key = "sd_text_encoder_dtype" if role == "text_encoder" else "sd_unet_dtype"
    return str(_opt(opts, key, "Automatic"))


def config_signature(role: str = "diffusion", load_device=None) -> tuple | None:
    """Return a hashable signature of active SDNQ settings for `role`, or `None` if SDNQ is inactive."""
    if _active_role_option(role) != OPTION_NAME:
        return None
    cfg = get_config(role=role, load_device=load_device)
    if role == "text_encoder":
        return (
            cfg.role,
            cfg.weights_dtype,
            cfg.use_quantized_matmul,
            cfg.quantized_matmul_dtype,
            cfg.use_svd,
            cfg.svd_rank,
            cfg.svd_steps,
            cfg.group_size,
            cfg.use_hadamard,
            cfg.hadamard_group_size,
            cfg.use_codebook,
            cfg.use_dynamic_quantization,
            cfg.dynamic_loss_threshold,
            cfg.dequantize_fp32,
            cfg.modules_to_not_convert,
            cfg.quantize_embedding_layers,
        )
    return (
        cfg.role,
        cfg.weights_dtype,
        cfg.use_quantized_matmul,
        cfg.quantized_matmul_dtype,
        cfg.use_svd,
        cfg.svd_rank,
        cfg.svd_steps,
        cfg.group_size,
        cfg.use_hadamard,
        cfg.hadamard_group_size,
        cfg.use_codebook,
        cfg.use_dynamic_quantization,
        cfg.dynamic_loss_threshold,
        cfg.dequantize_fp32,
        cfg.modules_to_not_convert,
        cfg.quantize_conv_layers,
        cfg.quantize_embedding_layers,
    )


def resolve_option(sd, metadata, load_device, filename: str = "", role: str = "diffusion") -> bool:
    """Validate whether SDNQ applies to this load, printing a clear Notice and returning False otherwise."""
    from modules_forge import role_loader

    opt_name = "sd_text_encoder_dtype" if role == "text_encoder" else "sd_unet_dtype"
    name = os.path.basename(filename) if filename else "model"

    if not is_available():
        print(
            f"Notice: {opt_name} {OPTION_NAME} is requested for {name}, "
            "but the 'sdnq' package is not installed: loading in Automatic instead, the setting keeps its value"
        )
        return False

    if role_loader.quantized(sd, metadata):
        print(
            f"Notice: {opt_name} {OPTION_NAME} does not apply to {name}: "
            "its weights are quantized and keep their format"
        )
        return False

    cfg = get_config(role=role, load_device=load_device)
    try:
        sdnq = import_sdnq(device=load_device if load_device is not None else "cpu", allow_compile=False)
    except Exception as exc:
        print(
            f"Notice: {opt_name} {OPTION_NAME} failed to import 'sdnq' ({exc}): "
            "loading in Automatic instead, the setting keeps its value"
        )
        return False

    if cfg.weights_dtype not in sdnq.common.accepted_weight_dtypes:
        print(
            f"Notice: {opt_name} {OPTION_NAME} has unsupported weights dtype {cfg.weights_dtype!r} for {name}: "
            "loading in Automatic instead, the setting keeps its value"
        )
        return False

    if cfg.use_quantized_matmul and cfg.quantized_matmul_dtype is not None:
        if cfg.quantized_matmul_dtype not in sdnq.common.accepted_matmul_dtypes:
            print(
                f"Notice: {opt_name} {OPTION_NAME} has unsupported quantized matmul dtype "
                f"{cfg.quantized_matmul_dtype!r} for {name}: loading in Automatic instead, the setting keeps its value"
            )
            return False

    return True


def _is_quantized_tensor(obj: Any) -> bool:
    qops = sys.modules.get("comfy.quant_ops")
    if qops is None:
        return False
    qt_cls = getattr(qops, "QuantizedTensor", None)
    return qt_cls is not None and isinstance(obj, qt_cls)


def _is_sdnq_quantized_tensor(obj: Any) -> bool:
    return _is_quantized_tensor(obj) and getattr(obj, "_layout_cls", None) == "SDNQLayout"


def _params_to_sdnq_dict(qdata: torch.Tensor, params: Any) -> dict[str, Any]:
    return {
        "weight": qdata,
        "scale": params.scale,
        "scale_2": params.scale_2,
        "scale_zero_point": params.scale_zero_point,
        "zero_point": params.zero_point,
        "zero_point_scale": params.zero_point_scale,
        "zero_point_2": params.zero_point_2,
        "svd_up": params.svd_up,
        "svd_down": params.svd_down,
    }


def _match_user_skip_pattern(key: str, patterns: tuple[str, ...]) -> bool:
    if not patterns:
        return False
    segments = key.split(".")
    key_no_weight = key[:-7] if key.endswith(".weight") else key
    segments_no_weight = key_no_weight.split(".")
    for pat in patterns:
        if not pat:
            continue
        if pat.startswith("."):
            prefix = pat[1:]
            if key.startswith(prefix) or key_no_weight.startswith(prefix):
                return True
            continue
        if "*" in pat or "?" in pat:
            if fnmatch.fnmatchcase(key, pat) or fnmatch.fnmatchcase(key_no_weight, pat):
                return True
            continue
        if (
            key == pat
            or key_no_weight == pat
            or pat in segments
            or pat in segments_no_weight
            or pat in key
        ):
            return True
    return False


def _matches_builtin_skip(rel_key: str) -> bool:
    low = rel_key.lower()
    if any(low == sfx or low.endswith("." + sfx) for sfx in _SKIP_EXACT_WEIGHT_SUFFIXES):
        return True
    if any(tok in low for tok in _SKIP_TOKENS):
        return True
    segments = low[:-7].split(".") if low.endswith(".weight") else low.split(".")
    if any(seg in _SKIP_SEGMENTS for seg in segments):
        return True
    return False


def should_quantize_key(
    rel_key: str,
    tensor: Any,
    config: SDNQRuntimeConfig | None = None,
    *,
    layer_class_name: str = "Linear",
    full_key: str | None = None,
) -> bool:
    """Return True if `rel_key` and `tensor` are eligible for SDNQ quantization."""
    if not (rel_key == "weight" or rel_key.endswith(".weight")):
        return False
    if not isinstance(tensor, torch.Tensor):
        return False
    if _is_quantized_tensor(tensor):
        return False
    if getattr(tensor, "is_meta", False) or hasattr(tensor, "tensor_type"):
        return False
    if tensor.dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        return False

    if layer_class_name == "Linear":
        if tensor.ndim != 2:
            return False
        if tensor.numel() < _DEFAULT_MIN_NUMEL:
            return False
        if tensor.shape[0] < _DEFAULT_MIN_CHANNEL or tensor.shape[1] < _DEFAULT_MIN_CHANNEL:
            return False
        if _matches_builtin_skip(rel_key):
            return False
    elif layer_class_name == "Conv2d":
        if tensor.ndim != 4:
            return False
        if tensor.numel() < _DEFAULT_MIN_NUMEL:
            return False
        if tensor.shape[0] < _DEFAULT_MIN_CHANNEL or tensor.shape[1] < _DEFAULT_MIN_CHANNEL:
            return False
        if _matches_builtin_skip(rel_key):
            return False
    elif layer_class_name == "Embedding":
        if tensor.ndim != 2:
            return False
        if tensor.numel() < _DEFAULT_MIN_NUMEL:
            return False
        if tensor.shape[-1] < _DEFAULT_MIN_CHANNEL:
            return False
    else:
        return False

    if config is not None and config.modules_to_not_convert:
        if _match_user_skip_pattern(rel_key, config.modules_to_not_convert):
            return False
        if full_key is not None and full_key != rel_key:
            if _match_user_skip_pattern(full_key, config.modules_to_not_convert):
                return False

    return True


def _effective_codebook(sdnq_mod: Any, weights_dtype: str, use_codebook: bool, use_dynamic: bool) -> bool:
    if not use_codebook or use_dynamic:
        return use_codebook
    dt_info = sdnq_mod.common.dtype_dict.get(weights_dtype)
    if dt_info is None or not (dt_info["is_integer"] and dt_info["is_unsigned"]):
        return False
    return True


def _pack_sdnq_result(
    deq: Any,
    weight_data: dict[str, Any],
    orig_dtype: torch.dtype,
    orig_shape: tuple[int, ...],
    *,
    target_device: torch.device | str | None = "cpu",
    transposed: bool = False,
):
    layout_cls = ensure_layout_registered()

    def _clean(t: Any) -> torch.Tensor | None:
        if t is None or not isinstance(t, torch.Tensor):
            return None
        t = t.detach()
        if target_device is not None:
            t = t.to(device=target_device, copy=True)
        return t.contiguous()

    qdata = _clean(weight_data["weight"])
    scale = _clean(weight_data["scale"])
    assert qdata is not None and scale is not None

    params = layout_cls.Params(
        scale=scale,
        orig_dtype=orig_dtype,
        orig_shape=orig_shape,
        dequantizer=deq,
        quant_format=OPTION_NAME,
        scale_2=_clean(weight_data.get("scale_2")),
        scale_zero_point=_clean(weight_data.get("scale_zero_point")),
        zero_point=_clean(weight_data.get("zero_point")),
        zero_point_scale=_clean(weight_data.get("zero_point_scale")),
        zero_point_2=_clean(weight_data.get("zero_point_2")),
        svd_up=_clean(weight_data.get("svd_up")),
        svd_down=_clean(weight_data.get("svd_down")),
        transposed=transposed,
    )
    return qdata, params


def ensure_layout_registered():
    """Lazily define and register `SDNQLayout`, its aten handlers, and `QUANT_ALGOS['sdnq']`."""
    global _SDNQ_LAYOUT_CLS
    if _SDNQ_LAYOUT_CLS is not None:
        return _SDNQ_LAYOUT_CLS

    with _LAYOUT_LOCK:
        if _SDNQ_LAYOUT_CLS is not None:
            return _SDNQ_LAYOUT_CLS

        from comfy.quant_ops import (
            QUANT_ALGOS,
            QuantizedLayout,
            QuantizedTensor,
            _CK_AVAILABLE,
            register_layout_class,
            register_layout_op,
        )

        if _CK_AVAILABLE:
            from comfy_kitchen.tensor.base import BaseLayoutParams, dequantize_args
        else:
            @dataclass(frozen=True)
            class BaseLayoutParams:  # type: ignore[no-redef]
                scale: torch.Tensor
                orig_dtype: torch.dtype
                orig_shape: tuple[int, ...]

                def _tensor_fields(self) -> list[str]:
                    return ["scale"]

            def dequantize_args(args):  # type: ignore[no-redef]
                return args

        class SDNQLayout(QuantizedLayout):
            """Comfy Kitchen `QuantizedLayout` wrapping arbitrary SDNQ-quantized weights."""

            MIN_SM_VERSION = None

            @dataclass(frozen=True)
            class Params(BaseLayoutParams):
                """Frozen layout parameters for SDNQ weights.

                Dynamically reports only active (non-None) tensor fields via `_tensor_fields()`
                so `to_device`, `clone`, `copy_from`, and AIMDO VBAR packing stream every
                active auxiliary tensor cleanly.
                """

                dequantizer: Any = None
                quant_format: str = OPTION_NAME
                scale_2: torch.Tensor | None = None
                scale_zero_point: torch.Tensor | None = None
                zero_point: torch.Tensor | None = None
                zero_point_scale: torch.Tensor | None = None
                zero_point_2: torch.Tensor | None = None
                svd_up: torch.Tensor | None = None
                svd_down: torch.Tensor | None = None
                transposed: bool = False

                def _tensor_fields(self) -> list[str]:
                    fields = ["scale"]
                    for name in _OPTIONAL_TENSOR_FIELDS:
                        if isinstance(getattr(self, name, None), torch.Tensor):
                            fields.append(name)
                    return fields

                def copy_from(self, src: "SDNQLayout.Params", non_blocking: bool = False) -> None:
                    active = set(self._tensor_fields())
                    for field in dataclasses.fields(self):
                        if field.name == "orig_dtype":
                            continue
                        src_val = getattr(src, field.name)
                        if field.name in active:
                            getattr(self, field.name).copy_(src_val, non_blocking=non_blocking)
                        else:
                            object.__setattr__(self, field.name, src_val)

            @classmethod
            def _requantize_tensors(
                cls,
                float_weight: torch.Tensor,
                orig_params: "SDNQLayout.Params",
                seed: int = 0,
            ) -> tuple[torch.Tensor, "SDNQLayout.Params"]:
                """Requantize `float_weight` preserving exact `orig_params` geometry and active fields."""
                del seed
                deq = orig_params.dequantizer
                if deq is None:
                    raise ValueError("SDNQLayout requantize requires orig_params.dequantizer")

                device = float_weight.device
                import_sdnq(device=device, allow_compile=False)
                from sdnq.quantizer import sdnq_quantize_layer_weight

                is_transposed = bool(getattr(orig_params, "transposed", False))
                w_in = float_weight.t().contiguous() if (is_transposed and float_weight.ndim == 2) else float_weight

                has_svd = orig_params.svd_up is not None and orig_params.svd_down is not None
                if orig_params.scale_2 is not None:
                    dequantize_fp32 = orig_params.scale_2.dtype == torch.float32
                else:
                    dequantize_fp32 = orig_params.scale.dtype == torch.float32

                result_dtype = deq.result_dtype if deq.result_dtype is not None else orig_params.orig_dtype

                with torch.inference_mode(False), torch.no_grad():
                    new_deq, wd = sdnq_quantize_layer_weight(
                        w_in.detach(),
                        layer_class_name=deq.layer_class_name,
                        weights_dtype=deq.weights_dtype,
                        scale_dtype=deq.scale_dtype,
                        zero_point_dtype=deq.zero_point_dtype,
                        quantized_matmul_dtype=deq.quantized_matmul_dtype,
                        group_size=deq.group_size,
                        hadamard_group_size=deq.hadamard_group_size,
                        svd_rank=deq.svd_rank,
                        svd_steps=deq.svd_steps,
                        codebook_steps=deq.codebook_steps,
                        use_svd=has_svd,
                        use_hadamard=deq.use_hadamard,
                        use_codebook=deq.use_codebook,
                        use_codebook_scale=deq.use_codebook_scale,
                        use_quantized_matmul=deq.use_quantized_matmul,
                        use_stochastic_rounding=deq.use_stochastic_rounding,
                        dequantize_fp32=dequantize_fp32,
                        torch_dtype=result_dtype,
                    )

                qdata = wd["weight"].detach().to(device=device).contiguous()
                scale = wd["scale"].detach().to(device=device, dtype=orig_params.scale.dtype).contiguous()

                aligned_optional: dict[str, torch.Tensor | None] = {}
                for name in _OPTIONAL_TENSOR_FIELDS:
                    orig_t = getattr(orig_params, name, None)
                    if orig_t is None:
                        aligned_optional[name] = None
                        continue
                    new_t = wd.get(name, None)
                    if new_t is None:
                        new_t = torch.zeros(orig_t.shape, dtype=orig_t.dtype, device=device)
                    else:
                        new_t = new_t.detach().to(device=device, dtype=orig_t.dtype).contiguous()
                    aligned_optional[name] = new_t

                new_params = cls.Params(
                    scale=scale,
                    orig_dtype=orig_params.orig_dtype,
                    orig_shape=orig_params.orig_shape,
                    dequantizer=new_deq,
                    quant_format=orig_params.quant_format,
                    transposed=is_transposed,
                    **aligned_optional,
                )
                return qdata, new_params

            @classmethod
            def requantize_from_float(
                cls,
                float_weight: torch.Tensor,
                orig_params: "SDNQLayout.Params",
                seed: int = 0,
            ) -> QuantizedTensor:
                """Fast geometry-preserving requantization returning a VBAR-compatible `QuantizedTensor`."""
                qdata, params = cls._requantize_tensors(float_weight, orig_params, seed=seed)
                return QuantizedTensor(qdata, "SDNQLayout", params)

            @classmethod
            def quantize(
                cls,
                tensor: torch.Tensor,
                *,
                orig_params: "SDNQLayout.Params | None" = None,
                config: SDNQRuntimeConfig | None = None,
                layer_class_name: str = "Linear",
                scale: Any = None,
                stochastic_rounding: int | None = 0,
                inplace_ops: bool = False,
                **kwargs,
            ) -> tuple[torch.Tensor, "SDNQLayout.Params"]:
                """Quantize a float tensor (or requantize matching `orig_params` for VBAR/ModelPatcher)."""
                del scale, inplace_ops
                if orig_params is not None:
                    return cls._requantize_tensors(tensor, orig_params, seed=stochastic_rounding or 0)

                device = tensor.device
                sdnq = import_sdnq(device=device, allow_compile=False)
                from sdnq.quantizer import sdnq_quantize_layer_weight

                if config is None:
                    weights_dtype = kwargs.pop("weights_dtype", "int8")
                    use_qmm = bool(kwargs.pop("use_quantized_matmul", False))
                    if device.type == "cpu":
                        use_qmm = False
                    qmm_dtype = kwargs.pop("quantized_matmul_dtype", None) if use_qmm else None
                    use_codebook = _effective_codebook(sdnq, weights_dtype, bool(kwargs.pop("use_codebook", False)), False)
                    q_kwargs = dict(
                        layer_class_name=layer_class_name,
                        weights_dtype=weights_dtype,
                        quantized_matmul_dtype=qmm_dtype,
                        group_size=kwargs.pop("group_size", 0),
                        hadamard_group_size=kwargs.pop("hadamard_group_size", 256),
                        svd_rank=kwargs.pop("svd_rank", 32),
                        svd_steps=kwargs.pop("svd_steps", 8),
                        use_svd=bool(kwargs.pop("use_svd", False)),
                        use_hadamard=bool(kwargs.pop("use_hadamard", False)),
                        use_codebook=use_codebook,
                        use_quantized_matmul=use_qmm,
                        dequantize_fp32=bool(kwargs.pop("dequantize_fp32", True)),
                        torch_dtype=tensor.dtype,
                    )
                else:
                    use_qmm = False if device.type == "cpu" else config.use_quantized_matmul
                    use_codebook = _effective_codebook(sdnq, config.weights_dtype, config.use_codebook, False)
                    q_kwargs = dict(
                        layer_class_name=layer_class_name,
                        weights_dtype=config.weights_dtype,
                        quantized_matmul_dtype=config.quantized_matmul_dtype if use_qmm else None,
                        group_size=config.group_size,
                        hadamard_group_size=config.hadamard_group_size,
                        svd_rank=config.svd_rank,
                        svd_steps=config.svd_steps,
                        use_svd=config.use_svd,
                        use_hadamard=config.use_hadamard,
                        use_codebook=use_codebook,
                        use_quantized_matmul=use_qmm,
                        dequantize_fp32=config.dequantize_fp32,
                        torch_dtype=tensor.dtype,
                    )

                with torch.inference_mode(False), torch.no_grad():
                    deq, wd = sdnq_quantize_layer_weight(tensor.detach(), **q_kwargs)
                    return _pack_sdnq_result(
                        deq,
                        wd,
                        orig_dtype=tensor.dtype,
                        orig_shape=tuple(tensor.shape),
                        target_device=device,
                    )

            @classmethod
            def dequantize(
                cls,
                qdata: torch.Tensor,
                params: "SDNQLayout.Params",
                dtype: torch.dtype | None = None,
            ) -> torch.Tensor:
                """Dequantize SDNQ storage tensors back to dense floating-point weight."""
                deq = params.dequantizer
                if deq is None:
                    raise ValueError("SDNQLayout.dequantize requires params.dequantizer")
                target_dtype = dtype if dtype is not None else params.orig_dtype
                return deq(
                    weight=qdata,
                    scale=params.scale,
                    scale_2=params.scale_2,
                    scale_zero_point=params.scale_zero_point,
                    zero_point=params.zero_point,
                    zero_point_scale=params.zero_point_scale,
                    zero_point_2=params.zero_point_2,
                    svd_up=params.svd_up,
                    svd_down=params.svd_down,
                    skip_quantized_matmul=deq.use_quantized_matmul,
                    skip_compile=bool(torch.compiler.is_compiling()),
                    dtype=target_dtype,
                )

            @classmethod
            def get_plain_tensors(cls, qtensor: QuantizedTensor) -> tuple[torch.Tensor, ...]:
                params = qtensor._params
                tensors: list[torch.Tensor] = [qtensor._qdata]
                for field_name in params._tensor_fields():
                    tensors.append(getattr(params, field_name))
                return tuple(tensors)

            @classmethod
            def state_dict_tensors(cls, qdata: torch.Tensor, params: "SDNQLayout.Params") -> dict[str, torch.Tensor]:
                out: dict[str, torch.Tensor] = {"": qdata}
                for field_name in params._tensor_fields():
                    out[f"_{field_name}"] = getattr(params, field_name)
                return out

            @classmethod
            def requantize_kwargs(cls, qtensor: QuantizedTensor) -> dict[str, Any]:
                return {"orig_params": qtensor._params}

            @classmethod
            def supports_fast_matmul(cls) -> bool:
                return True

        def _sdnq_linear_dispatch(
            input_tensor: torch.Tensor,
            weight: QuantizedTensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if isinstance(input_tensor, QuantizedTensor):
                input_tensor = input_tensor.dequantize()

            params = weight._params
            deq = params.dequantizer
            is_compiling = bool(torch.compiler.is_compiling())

            tokens = (
                (input_tensor.numel() // input_tensor.shape[-1])
                if input_tensor.ndim >= 1 and input_tensor.shape[-1] > 0
                else 0
            )
            if (
                deq is not None
                and deq.use_quantized_matmul
                and input_tensor.is_cuda
                and input_tensor.ndim >= 2
                and tokens >= _QUANTIZED_MATMUL_MIN_TOKENS
            ):
                if not is_compiling:
                    ensure_triton_allocator(input_tensor.device)
                sdnq_params = _params_to_sdnq_dict(weight._qdata, params)
                if deq.re_quantize_for_matmul:
                    requant = deq.re_quantize_matmul(**sdnq_params, skip_compile=is_compiling)
                    if deq.is_integer_matmul and deq.is_unsigned_matmul:
                        mm_weight, mm_scale, mm_zero_point = requant
                    else:
                        mm_weight, mm_scale = requant
                        mm_zero_point = None
                    q_weight_shape = None
                else:
                    mm_weight = weight._qdata
                    mm_scale = params.scale
                    mm_zero_point = params.zero_point
                    q_weight_shape = deq.quantized_weight_shape if deq.is_packed else None

                hadamard = None
                if deq.use_hadamard:
                    from sdnq.quant_utils import get_hadamard
                    hadamard = get_hadamard(deq.hadamard_group_size, dtype=input_tensor.dtype, device=input_tensor.device)

                if deq.is_integer_matmul:
                    if deq.is_unsigned_matmul:
                        from sdnq.layers.linear.linear_uint8 import uint8_matmul
                        return uint8_matmul(
                            input_tensor,
                            mm_weight,
                            mm_scale,
                            mm_zero_point,
                            bias=bias,
                            svd_up=params.svd_up,
                            svd_down=params.svd_down,
                            hadamard=hadamard,
                            quantized_weight_shape=q_weight_shape,
                            weights_dtype=deq.weights_dtype,
                        )
                    from sdnq.layers.linear.linear_int8 import int8_matmul
                    return int8_matmul(
                        input_tensor,
                        mm_weight,
                        mm_scale,
                        bias=bias,
                        svd_up=params.svd_up,
                        svd_down=params.svd_down,
                        zero_point=mm_zero_point,
                        hadamard=hadamard,
                        quantized_weight_shape=q_weight_shape,
                        weights_dtype=deq.weights_dtype,
                    )

                if deq.num_bits_matmul == 8:
                    from sdnq.layers.linear.linear_fp8 import fp8_matmul
                    return fp8_matmul(
                        input_tensor,
                        mm_weight,
                        mm_scale,
                        bias=bias,
                        svd_up=params.svd_up,
                        svd_down=params.svd_down,
                        hadamard=hadamard,
                        quantized_weight_shape=q_weight_shape,
                        weights_dtype=deq.weights_dtype,
                    )

                from sdnq.layers.linear.linear_fp16 import fp16_matmul
                return fp16_matmul(
                    input_tensor,
                    mm_weight,
                    mm_scale,
                    bias=bias,
                    svd_up=params.svd_up,
                    svd_down=params.svd_down,
                    hadamard=hadamard,
                    quantized_weight_shape=q_weight_shape,
                    weights_dtype=deq.weights_dtype,
                )

            w = SDNQLayout.dequantize(weight._qdata, params, dtype=input_tensor.dtype)
            return F.linear(input_tensor, w, bias)

        if _CK_AVAILABLE:
            import comfy_kitchen.tensor.base as _ck_base

            # Expose clean module-level qualnames so torch._inductor's AOTAutogradCache
            # can pickle SDNQLayout.Params without raising PicklingError on <locals>.
            SDNQLayout.__qualname__ = "SDNQLayout"
            SDNQLayout.Params.__qualname__ = "SDNQLayout.Params"
            globals()["SDNQLayout"] = SDNQLayout

            register_layout_class("SDNQLayout", SDNQLayout)

            # PyTorch Parameter.data and Module._save_to_state_dict trigger aten.detach.default;
            # comfy_kitchen's default _handle_detach clones _params into temporary tensors (breaking
            # comfy.utils.copy_to_param on unpatch) and constructs the returned wrapper in the
            # caller's inference_mode (crashing with "Cannot set version_counter for inference
            # tensor" when an ordinary QuantizedTensor is detached inside torch.inference_mode(True)).
            # Preserve storage-aliasing detach and match qt.is_inference() for SDNQLayout only.
            _orig_detach = _ck_base._DISPATCH_TABLE.get(torch.ops.aten.detach.default)
            if _orig_detach is not None and not getattr(_orig_detach, "_sdnq_detach_patched", False):
                def _sdnq_aware_detach(qt, args, kwargs):
                    if isinstance(qt, QuantizedTensor) and qt._layout_cls == "SDNQLayout":
                        def _do_detach():
                            params = qt._params
                            tfields = params._tensor_fields()
                            if any(getattr(params, f).requires_grad for f in tfields):
                                detached_params = dataclasses.replace(
                                    params,
                                    **{f: getattr(params, f).detach() for f in tfields},
                                )
                            else:
                                detached_params = params
                            return qt._copy_with(
                                qdata=qt._qdata.detach(),
                                params=detached_params,
                                clone_params=False,
                            )

                        if not torch.compiler.is_compiling() and torch.is_inference_mode_enabled() != qt.is_inference():
                            with torch.inference_mode(qt.is_inference()):
                                return _do_detach()
                        return _do_detach()
                    return _orig_detach(qt, args, kwargs)

                _sdnq_aware_detach._sdnq_detach_patched = True
                _ck_base._DISPATCH_TABLE[torch.ops.aten.detach.default] = _sdnq_aware_detach

            @register_layout_op(torch.ops.aten.t.default, SDNQLayout)
            def _handle_sdnq_transpose(qt, args, kwargs):
                input_tensor = args[0]
                if not isinstance(input_tensor, QuantizedTensor):
                    return torch.ops.aten.t.default(*args, **kwargs)
                old = input_tensor._params
                if len(old.orig_shape) != 2:
                    return input_tensor.dequantize().t()
                new_params = dataclasses.replace(
                    old,
                    orig_shape=(old.orig_shape[1], old.orig_shape[0]),
                    transposed=not old.transposed,
                )
                return QuantizedTensor(input_tensor._qdata, "SDNQLayout", new_params)

            @register_layout_op(torch.ops.aten.linear.default, SDNQLayout)
            def _handle_sdnq_linear(qt, args, kwargs):
                input_tensor = args[0]
                weight = args[1]
                bias = args[2] if len(args) > 2 else None
                if not isinstance(weight, QuantizedTensor) or weight._layout_cls != "SDNQLayout":
                    return F.linear(*dequantize_args(args), **dequantize_args(kwargs))
                if getattr(weight._params, "transposed", False):
                    return F.linear(*dequantize_args(args), **dequantize_args(kwargs))
                return _sdnq_linear_dispatch(input_tensor, weight, bias=bias)

            @register_layout_op(torch.ops.aten.mm.default, SDNQLayout)
            def _handle_sdnq_mm(qt, args, kwargs):
                input_tensor = args[0]
                weight = args[1]
                if (
                    isinstance(weight, QuantizedTensor)
                    and weight._layout_cls == "SDNQLayout"
                    and getattr(weight._params, "transposed", False)
                ):
                    return _sdnq_linear_dispatch(input_tensor, weight, bias=None)
                return torch.mm(*dequantize_args(args), **dequantize_args(kwargs))

            @register_layout_op(torch.ops.aten.addmm.default, SDNQLayout)
            def _handle_sdnq_addmm(qt, args, kwargs):
                bias = args[0]
                input_tensor = args[1]
                weight = args[2]
                beta = kwargs.get("beta", 1)
                alpha = kwargs.get("alpha", 1)
                if (
                    beta == 1
                    and alpha == 1
                    and isinstance(weight, QuantizedTensor)
                    and weight._layout_cls == "SDNQLayout"
                    and getattr(weight._params, "transposed", False)
                ):
                    return _sdnq_linear_dispatch(input_tensor, weight, bias=bias)
                return torch.addmm(*dequantize_args(args), **dequantize_args(kwargs))

        QUANT_ALGOS[OPTION_NAME] = {
            "storage_t": torch.uint8,
            "parameters": set(),
            "comfy_tensor_layout": "SDNQLayout",
            "quantize_input": False,
        }

        SDNQLayout.__qualname__ = "SDNQLayout"
        SDNQLayout.Params.__qualname__ = "SDNQLayout.Params"
        _SDNQ_LAYOUT_CLS = SDNQLayout
        globals()["SDNQLayout"] = SDNQLayout
        return SDNQLayout


def __getattr__(name: str):
    if name == "SDNQLayout":
        return ensure_layout_registered()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _quantize_single_weight(
    weight: torch.Tensor,
    config: SDNQRuntimeConfig,
    *,
    layer_class_name: str = "Linear",
    quant_device: torch.device | str = "cpu",
    return_device: torch.device | str | None = "cpu",
    param_name: str = "",
    force_no_qmm: bool = False,
):
    ensure_layout_registered()
    from comfy.quant_ops import QuantizedTensor

    qdev = torch.device(quant_device)
    sdnq = import_sdnq(device=qdev, allow_compile=False)
    from sdnq.quantizer import sdnq_quantize_layer_weight, sdnq_quantize_layer_weight_dynamic

    orig_dtype = weight.dtype
    orig_shape = tuple(weight.shape)
    use_qmm = False if (force_no_qmm or (qdev.type == "cpu" and not config.use_quantized_matmul)) else config.use_quantized_matmul
    use_codebook = _effective_codebook(sdnq, config.weights_dtype, config.use_codebook, config.use_dynamic_quantization)

    common_kwargs = dict(
        layer_class_name=layer_class_name,
        weights_dtype=config.weights_dtype,
        quantized_matmul_dtype=config.quantized_matmul_dtype if use_qmm else None,
        group_size=config.group_size,
        hadamard_group_size=config.hadamard_group_size,
        svd_rank=config.svd_rank,
        svd_steps=config.svd_steps,
        use_svd=config.use_svd,
        use_hadamard=config.use_hadamard,
        use_codebook=use_codebook,
        use_quantized_matmul=use_qmm,
        dequantize_fp32=config.dequantize_fp32,
        param_name=param_name,
        torch_dtype=orig_dtype,
    )

    with torch.inference_mode(False), torch.no_grad():
        w_dev = weight.detach().to(device=qdev)
        if config.use_dynamic_quantization:
            order: Any = None
            if config.weights_dtype not in sdnq.common.weights_dtype_order_default:
                if config.weights_dtype in sdnq.common.weights_dtype_order_full:
                    order = "full"
                else:
                    order = [config.weights_dtype]
            res = sdnq_quantize_layer_weight_dynamic(
                w_dev,
                dynamic_loss_threshold=config.dynamic_loss_threshold,
                weights_dtype_order=order,
                **common_kwargs,
            )
            if res is None:
                return None
            deq, wd = res
        else:
            deq, wd = sdnq_quantize_layer_weight(w_dev, **common_kwargs)

        qdata, params = _pack_sdnq_result(
            deq,
            wd,
            orig_dtype=orig_dtype,
            orig_shape=orig_shape,
            target_device=return_device,
        )
        return QuantizedTensor(qdata, "SDNQLayout", params)


def quantize_weight_tensor(
    weight: torch.Tensor,
    config: SDNQRuntimeConfig | None = None,
    *,
    layer_class_name: str = "Linear",
    quant_device: torch.device | str = "cpu",
    return_device: torch.device | str | None = "cpu",
    param_name: str = "",
    force_no_qmm: bool = False,
):
    """Quantize a single float weight tensor into an `SDNQLayout` `QuantizedTensor`."""
    if config is None:
        config = get_config(load_device=quant_device)
    return _quantize_single_weight(
        weight,
        config,
        layer_class_name=layer_class_name,
        quant_device=quant_device,
        return_device=return_device,
        param_name=param_name,
        force_no_qmm=force_no_qmm,
    )


def quantize_state_dict(
    sd: dict,
    metadata,
    load_device,
    filename: str = "",
    role: str = "diffusion",
    *,
    unet_prefix: str | None = None,
    allow_cpu_quant: bool = True,
) -> dict:
    """Return a shallow-copied state_dict with eligible 2D linear weights quantized via SDNQ.

    Runs outside `torch.inference_mode` so output tensors are ordinary non-inference tensors
    compatible with `torch.compile`, AIMDO VBAR, and `ModelPatcher`.
    """
    from modules_forge import role_loader

    if not is_available() or role_loader.quantized(sd, metadata):
        return sd

    layout_cls = ensure_layout_registered()
    cfg = get_config(role=role, load_device=load_device)
    dev = torch.device(load_device) if load_device is not None else torch.device("cpu")
    if cfg.quantize_on_gpu and dev.type == "cuda" and torch.cuda.is_available():
        quant_device = dev
    elif allow_cpu_quant:
        quant_device = torch.device("cpu")
    else:
        return sd

    sdnq = import_sdnq(device=quant_device, allow_compile=False)
    name = os.path.basename(filename) if filename else "model"
    if cfg.weights_dtype not in sdnq.common.accepted_weight_dtypes:
        print(
            f"Notice: SDNQ unsupported weights dtype {cfg.weights_dtype!r} for {name}: "
            "keeping original weights"
        )
        return sd

    if cfg.use_codebook and not cfg.use_dynamic_quantization:
        dt_info = sdnq.common.dtype_dict[cfg.weights_dtype]
        if not (dt_info["is_integer"] and dt_info["is_unsigned"]):
            print(
                f"Notice: SDNQ use_codebook requires an unsigned integer dtype (got {cfg.weights_dtype}); "
                "disabling codebook for this load"
            )

    if unet_prefix is not None:
        prefix = unet_prefix
    elif role == "diffusion":
        import comfy.model_detection as model_detection
        prefix = model_detection.unet_prefix_from_state_dict(sd)
        if prefix and not any(k.startswith(prefix) for k in sd):
            prefix = ""
    else:
        prefix = ""

    t0 = time.perf_counter()
    out_sd = dict(sd)
    q_count = 0
    total_2d = 0
    orig_bytes = 0
    new_bytes = 0

    with torch.inference_mode(False), torch.no_grad():
        for key in list(sd.keys()):
            if prefix and not key.startswith(prefix):
                continue
            w = sd[key]
            rel_key = key[len(prefix):] if prefix else key
            if rel_key.endswith(".weight") and isinstance(w, torch.Tensor) and w.ndim == 2:
                total_2d += 1
            if not should_quantize_key(rel_key, w, cfg, layer_class_name="Linear", full_key=key):
                continue

            qt = _quantize_single_weight(
                w,
                cfg,
                layer_class_name="Linear",
                quant_device=quant_device,
                return_device="cpu",
                param_name=rel_key,
            )
            if qt is None:
                continue

            out_sd[key] = qt
            q_count += 1
            orig_bytes += w.element_size() * w.nelement()
            new_bytes += sum(t.element_size() * t.nelement() for t in layout_cls.get_plain_tensors(qt))

    if quant_device.type == "cuda":
        torch.cuda.empty_cache()

    if q_count == 0:
        print(
            f"Notice: SDNQ ({role}) found no eligible 2D linear layers in {name}: "
            "keeping original weights"
        )
        return sd

    elapsed = time.perf_counter() - t0
    print(
        f"[{OPTION_NAME}] Quantized {q_count}/{total_2d} 2D {role} layers as {cfg.weights_dtype} "
        f"({orig_bytes / 1e9:.2f} GB -> {new_bytes / 1e9:.2f} GB) "
        f"on {quant_device} in {elapsed:.2f}s"
    )
    return out_sd


def load_settings() -> dict[str, Any]:
    """Return recorded SDNQ load-time signatures for model cache validation.

    Returns an empty dict when neither diffusion nor text encoder uses SDNQ so existing
    non-SDNQ `load_settings` snapshots remain unchanged.
    """
    out: dict[str, Any] = {}
    diff_sig = config_signature("diffusion")
    if diff_sig is not None:
        out["sdnq_diffusion_sig"] = diff_sig
    te_sig = config_signature("text_encoder")
    if te_sig is not None:
        out["sdnq_te_sig"] = te_sig
    return out


def load_settings_changed(recorded: dict[str, Any] | None) -> str | None:
    """Return a reason string if active SDNQ load settings differ from `recorded`, else None."""
    if not isinstance(recorded, dict):
        return None
    cur_diff = config_signature("diffusion")
    rec_diff = recorded.get("sdnq_diffusion_sig")
    if cur_diff != rec_diff and (cur_diff is not None or rec_diff is not None):
        return "SDNQ diffusion quantization settings changed"
    cur_te = config_signature("text_encoder")
    rec_te = recorded.get("sdnq_te_sig")
    if cur_te != rec_te and (cur_te is not None or rec_te is not None):
        return "SDNQ text encoder quantization settings changed"
    return None


def _iter_sdnq_weights(module: Any):
    if module is None:
        return
    w = getattr(module, "weight", None)
    if _is_sdnq_quantized_tensor(w):
        yield w
        return
    modules_fn = getattr(module, "modules", None)
    if callable(modules_fn):
        for sub in modules_fn():
            sw = getattr(sub, "weight", None)
            if _is_sdnq_quantized_tensor(sw):
                yield sw


def format_quant_mode(module: Any) -> tuple[str, str] | None:
    """Return `(format_label, mode_label)` for SDNQ layers in `module`, or `None` if none exist."""
    dtypes: dict[str, int] = {}
    has_svd = False
    has_hadamard = False
    has_codebook = False
    qmm_dtypes: set[str] = set()

    found = False
    for qt in _iter_sdnq_weights(module):
        found = True
        params = qt._params
        deq = getattr(params, "dequantizer", None)
        if deq is not None:
            dtypes[deq.weights_dtype] = int(getattr(deq, "num_bits", 8) or 8)
            if getattr(deq, "use_hadamard", False):
                has_hadamard = True
            if getattr(deq, "use_codebook", False):
                has_codebook = True
            if getattr(deq, "use_quantized_matmul", False):
                qmm_dtypes.add(str(getattr(deq, "quantized_matmul_dtype", None) or "auto"))
        if getattr(params, "svd_up", None) is not None:
            has_svd = True

    if not found:
        return None

    ordered_dtypes = [dt for dt, _ in sorted(dtypes.items(), key=lambda kv: (kv[1], kv[0]))]
    if len(ordered_dtypes) == 0:
        base = "sdnq"
    elif len(ordered_dtypes) == 1:
        base = f"sdnq {ordered_dtypes[0]}"
    elif len(ordered_dtypes) <= 3:
        base = f"sdnq dynamic({'/'.join(ordered_dtypes)})"
    else:
        base = f"sdnq dynamic({ordered_dtypes[0]}..{ordered_dtypes[-1]})"

    tags: list[str] = []
    if has_svd:
        tags.append("svd")
    if has_hadamard:
        tags.append("hadamard")
    if has_codebook:
        tags.append("codebook")
    if tags:
        base = f"{base}+{'+'.join(tags)}"

    if qmm_dtypes:
        mode = f"qmm({'/'.join(sorted(qmm_dtypes))})"
    else:
        mode = "dequant"
    return (base, mode)


def has_quantized_matmul_layers(unet: Any) -> bool:
    """Return True if any module under `unet` holds an SDNQ weight with quantized matmul enabled."""
    if unet is None:
        return False
    root = getattr(unet, "model", unet)
    diff = getattr(root, "diffusion_model", None)
    target = diff if diff is not None else root
    for qt in _iter_sdnq_weights(target):
        deq = getattr(qt._params, "dequantizer", None)
        if deq is not None and getattr(deq, "use_quantized_matmul", False):
            return True
    return False
