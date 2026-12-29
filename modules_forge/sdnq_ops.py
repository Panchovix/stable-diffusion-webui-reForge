"""SDNQ custom operations and Tier 1 lossless LoRA side-channel for reForge.

Provides:
- `make_sdnq_ops(config=None, base_ops=None)`: `SDNQOps` subclassing ComfyUI's
  `mixed_precision_ops` (or custom `base_ops` such as `GGMLOps`) with deferred-allocation
  `Linear`, Tier 1 lossless LoRA side-channel execution, VBAR/inplace `set_weight`, and
  Phase 2A `Conv2d` / `Embedding` on-the-fly SDNQ quantization.
- `attach_sidechannel_loras`, `clear_sidechannel_loras`, `get_sidechannel_loras`,
  `sidechannel_key_count`, `sidechannel_context`, `should_use_sidechannel`.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
from typing import Any

import torch
import torch.nn.functional as F

from modules_forge import sdnq_quant

SIDECHANNEL_ATTACHMENT_KEY = "sdnq_sidechannel_loras"
SIDECHANNEL_WRAPPER_KEY = "sdnq_sidechannel_loras"

_ACTIVE_SIDECHANNEL: contextvars.ContextVar[dict[str, list[tuple]] | None] = contextvars.ContextVar(
    "_ACTIVE_SIDECHANNEL",
    default=None,
)


def _normalize_sidechannel_pair(entry: tuple) -> tuple[torch.Tensor, torch.Tensor, float]:
    if len(entry) == 2:
        up, down = entry
        alpha_scale = 1.0
    elif len(entry) == 3:
        up, down, raw_scale = entry
        if raw_scale is None:
            alpha_scale = 1.0
        elif isinstance(raw_scale, torch.Tensor):
            alpha_scale = float(raw_scale.item())
        else:
            alpha_scale = float(raw_scale)
    else:
        raise ValueError(f"Expected side-channel LoRA tuple of len 2 or 3, got len {len(entry)}")
    if down.ndim == 4 and down.shape[2:] == (1, 1):
        down = down.reshape(down.shape[0], down.shape[1])
    if up.ndim == 4 and up.shape[2:] == (1, 1):
        up = up.reshape(up.shape[0], up.shape[1])
    return up, down, alpha_scale


def _apply_sidechannel_delta(
    x: torch.Tensor,
    base_out: torch.Tensor,
    entries: list[tuple],
) -> torch.Tensor:
    out = base_out
    dev = x.device
    dtype = x.dtype
    for entry in entries:
        up, down, scale = _normalize_sidechannel_pair(entry)
        if scale == 0.0:
            continue
        if down.device == dev and down.dtype == dtype:
            down_t = down
        elif down.device == dev:
            down_t = down.to(dtype=dtype)
        else:
            down_t = down.to(device=dev, dtype=dtype, non_blocking=dev.type == "cuda")
        if up.device == dev and up.dtype == dtype:
            up_t = up
        elif up.device == dev:
            up_t = up.to(dtype=dtype)
        else:
            up_t = up.to(device=dev, dtype=dtype, non_blocking=dev.type == "cuda")
        delta = F.linear(F.linear(x, down_t), up_t)
        if scale != 1.0:
            delta = delta * scale
        if delta.dtype != out.dtype:
            delta = delta.to(dtype=out.dtype)
        out = out + delta
    return out


@contextlib.contextmanager
def sidechannel_context(sidechannel_map: dict[str, list[tuple]] | None):
    """Activate `sidechannel_map` for `SDNQOps.Linear.forward` within the current context."""
    if not sidechannel_map:
        yield
        return
    prev = _ACTIVE_SIDECHANNEL.get()
    if prev:
        merged: dict[str, list[tuple]] = {k: list(v) for k, v in prev.items()}
        for k, pairs in sidechannel_map.items():
            if pairs:
                merged.setdefault(k, []).extend(pairs)
    else:
        merged = sidechannel_map
    token = _ACTIVE_SIDECHANNEL.set(merged)
    try:
        yield
    finally:
        _ACTIVE_SIDECHANNEL.reset(token)


class _SDNQSideChannelState:
    """Immutable copy-on-write container for side-channel LoRA entries on a ModelPatcher."""

    __slots__ = ("entries",)

    def __init__(self, entries: dict[str, list[tuple]] | None = None):
        self.entries: dict[str, list[tuple]] = {
            k: list(v) for k, v in (entries or {}).items() if v
        }

    def on_model_patcher_clone(self) -> "_SDNQSideChannelState":
        return _SDNQSideChannelState(self.entries)

    def with_added(self, sidechannel_map: dict[str, list[tuple]]) -> "_SDNQSideChannelState":
        merged: dict[str, list[tuple]] = {k: list(v) for k, v in self.entries.items()}
        for k, pairs in sidechannel_map.items():
            if not pairs:
                continue
            merged.setdefault(k, []).extend(pairs)
        return _SDNQSideChannelState(merged)

    def is_empty(self) -> bool:
        return not bool(self.entries)

    def key_count(self) -> int:
        return sum(len(v) for v in self.entries.values())


class _SideChannelApplyWrapper:
    """`WrappersMP.APPLY_MODEL` wrapper activating Tier 1 side-channel LoRAs."""

    def __init__(self, state: _SDNQSideChannelState):
        self.state = state

    def __deepcopy__(self, memo):
        return self

    def __call__(self, executor, *args, **kwargs):
        with sidechannel_context(self.state.entries):
            return executor(*args, **kwargs)


class _SideChannelMethodPatch:
    """`ModelPatcher.object_patches` wrapper for CLIP `encode_token_weights` / `generate`."""

    def __init__(self, orig_method, state: _SDNQSideChannelState):
        self._sdnq_orig_method = orig_method
        self._sdnq_state = state

    def __deepcopy__(self, memo):
        return self

    def __call__(self, *args, **kwargs):
        with sidechannel_context(self._sdnq_state.entries):
            return self._sdnq_orig_method(*args, **kwargs)


def _unwrap_patcher(target: Any):
    if target is None:
        return None
    if hasattr(target, "add_wrapper_with_key") and hasattr(target, "set_attachments"):
        return target
    inner = getattr(target, "patcher", None)
    if inner is not None and hasattr(inner, "add_wrapper_with_key"):
        return inner
    return target


def _index_full_weight_keys(model: torch.nn.Module | None) -> None:
    if model is None or not hasattr(model, "named_modules"):
        return
    for name, mod in model.named_modules():
        if hasattr(mod, "_sdnq_full_weight_key"):
            full_key = f"{name}.weight" if name else "weight"
            if mod._sdnq_full_weight_key != full_key:
                mod._sdnq_full_weight_key = full_key


def _resolve_original_method(patcher: Any, method_name: str):
    existing_patch = getattr(patcher, "object_patches", {}).get(method_name)
    if isinstance(existing_patch, _SideChannelMethodPatch):
        return existing_patch._sdnq_orig_method
    backup = getattr(patcher, "object_patches_backup", {}).get(method_name)
    if backup is not None and not isinstance(backup, _SideChannelMethodPatch):
        return backup
    current = getattr(patcher.model, method_name, None)
    if isinstance(current, _SideChannelMethodPatch):
        return current._sdnq_orig_method
    return current


def attach_sidechannel_loras(patcher: Any, sidechannel_map: dict[str, list[tuple]]) -> Any:
    """Attach (stacking onto any existing entries) Tier 1 side-channel LoRAs onto `patcher`.

    Clone-safe (copy-on-write immutable state), MultiGPU-safe, and works for both
    diffusion `ModelPatcher` (`WrappersMP.APPLY_MODEL`) and CLIP `ModelPatcher`
    (`encode_token_weights` / `generate` object patches) without mutating base weights
    or monkey-patching `module.forward`.
    """
    from comfy.patcher_extension import WrappersMP

    p = _unwrap_patcher(patcher)
    if p is None or not sidechannel_map:
        return patcher

    normalized: dict[str, list[tuple]] = {}
    for k, pairs in sidechannel_map.items():
        if not pairs:
            continue
        normalized[k] = [_normalize_sidechannel_pair(pair) for pair in pairs]
    if not normalized:
        return patcher

    _index_full_weight_keys(getattr(p, "model", None))

    old_state = p.get_attachment(SIDECHANNEL_ATTACHMENT_KEY) if hasattr(p, "get_attachment") else None
    if isinstance(old_state, _SDNQSideChannelState):
        new_state = old_state.with_added(normalized)
    else:
        new_state = _SDNQSideChannelState(normalized)

    if hasattr(p, "set_attachments"):
        p.set_attachments(SIDECHANNEL_ATTACHMENT_KEY, new_state)

    if hasattr(p, "remove_wrappers_with_key") and hasattr(p, "add_wrapper_with_key"):
        p.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, SIDECHANNEL_WRAPPER_KEY)
        p.add_wrapper_with_key(
            WrappersMP.APPLY_MODEL,
            SIDECHANNEL_WRAPPER_KEY,
            _SideChannelApplyWrapper(new_state),
        )

    model = getattr(p, "model", None)
    if model is not None and hasattr(p, "add_object_patch"):
        for method_name in ("encode_token_weights", "generate"):
            if hasattr(model, method_name):
                orig = _resolve_original_method(p, method_name)
                if orig is not None:
                    p.add_object_patch(method_name, _SideChannelMethodPatch(orig, new_state))

    return patcher


def clear_sidechannel_loras(patcher: Any) -> Any:
    """Remove all Tier 1 side-channel LoRAs from `patcher` without affecting clones."""
    from comfy.patcher_extension import WrappersMP

    p = _unwrap_patcher(patcher)
    if p is None:
        return patcher

    if hasattr(p, "remove_attachments"):
        p.remove_attachments(SIDECHANNEL_ATTACHMENT_KEY)
    if hasattr(p, "remove_wrappers_with_key"):
        p.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, SIDECHANNEL_WRAPPER_KEY)

    obj_patches = getattr(p, "object_patches", None)
    obj_backup = getattr(p, "object_patches_backup", None)
    model = getattr(p, "model", None)
    for method_name in ("encode_token_weights", "generate"):
        if isinstance(obj_patches, dict) and isinstance(obj_patches.get(method_name), _SideChannelMethodPatch):
            obj_patches.pop(method_name, None)
        if model is not None and isinstance(getattr(model, method_name, None), _SideChannelMethodPatch):
            if isinstance(obj_backup, dict) and method_name in obj_backup:
                setattr(model, method_name, obj_backup.pop(method_name))
            else:
                setattr(model, method_name, getattr(model, method_name)._sdnq_orig_method)

    return patcher


def get_sidechannel_loras(patcher: Any) -> dict[str, list[tuple]]:
    """Return a shallow copy of the side-channel LoRA map attached to `patcher`."""
    p = _unwrap_patcher(patcher)
    if p is None or not hasattr(p, "get_attachment"):
        return {}
    state = p.get_attachment(SIDECHANNEL_ATTACHMENT_KEY)
    if isinstance(state, _SDNQSideChannelState):
        return {k: list(v) for k, v in state.entries.items()}
    return {}


def sidechannel_key_count(patcher: Any) -> int:
    """Return total number of side-channel LoRA entries attached to `patcher`."""
    p = _unwrap_patcher(patcher)
    if p is None or not hasattr(p, "get_attachment"):
        return 0
    state = p.get_attachment(SIDECHANNEL_ATTACHMENT_KEY)
    return state.key_count() if isinstance(state, _SDNQSideChannelState) else 0


def should_use_sidechannel(module: Any, lora_mode: str = "auto") -> bool:
    """Return True if a standard LoRA targeting `module` should use Tier 1 side-channel.

    Returns True when `module` holds a 2D `SDNQLayout` `QuantizedTensor` weight (not Conv/Embedding)
    and either `lora_mode == "sidechannel"` or (`lora_mode == "auto"` and SDNQ weight bits < 8).
    """
    if module is None:
        return False
    if isinstance(module, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d, torch.nn.Embedding)):
        return False
    weight = getattr(module, "weight", None)
    if not sdnq_quant._is_sdnq_quantized_tensor(weight):
        return False
    if len(weight.shape) != 2:
        return False

    mode = str(lora_mode or "auto").strip().lower()
    if mode == "requantize":
        return False
    if mode == "sidechannel":
        return True
    deq = getattr(weight._params, "dequantizer", None)
    num_bits = int(getattr(deq, "num_bits", 8) or 8)
    return num_bits < 8


def _can_inplace_copy_weight(old_w: Any, new_w: Any) -> bool:
    from comfy.quant_ops import QuantizedTensor

    if old_w is None or new_w is None:
        return False
    if old_w.shape != new_w.shape:
        return False
    if isinstance(old_w, QuantizedTensor) != isinstance(new_w, QuantizedTensor):
        return False
    if isinstance(old_w, QuantizedTensor):
        return (
            old_w._layout_cls == new_w._layout_cls
            and old_w._qdata.shape == new_w._qdata.shape
            and old_w._qdata.dtype == new_w._qdata.dtype
            and old_w._params._tensor_fields() == new_w._params._tensor_fields()
        )
    return old_w.dtype == new_w.dtype


def _sdnq_set_weight(module: torch.nn.Module, weight: torch.Tensor, inplace_update: bool = False, seed=None, return_weight: bool = False):
    from comfy.quant_ops import QuantizedTensor

    cur_w = getattr(module, "weight", None)
    if isinstance(cur_w, QuantizedTensor) and cur_w._layout_cls == "SDNQLayout":
        new_weight = cur_w.requantize_from_float(
            weight,
            scale="recalculate",
            stochastic_rounding=seed or 0,
            inplace_ops=True,
        ).to(cur_w.dtype)
    elif getattr(module, "layout_type", None) is not None and isinstance(cur_w, QuantizedTensor):
        new_weight = cur_w.requantize_from_float(
            weight,
            scale="recalculate",
            stochastic_rounding=seed or 0,
            inplace_ops=True,
        ).to(cur_w.dtype)
    else:
        target_dtype = cur_w.dtype if cur_w is not None else weight.dtype
        new_weight = weight.to(target_dtype)

    if return_weight:
        return new_weight

    if inplace_update and _can_inplace_copy_weight(cur_w, new_weight):
        cur_w.copy_(new_weight)
    else:
        module.weight = torch.nn.Parameter(new_weight, requires_grad=False)
    return None


def _resolve_layer_quant_device(config: sdnq_quant.SDNQRuntimeConfig, weight: torch.Tensor) -> torch.device:
    if not config.quantize_on_gpu:
        return torch.device("cpu")
    if weight.device.type == "cuda":
        return weight.device
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def make_sdnq_ops(config: sdnq_quant.SDNQRuntimeConfig | None = None, base_ops=None):
    """Build an `SDNQOps` operations class compatible with ComfyUI loaders, AIMDO VBAR, and `GGMLOps`."""
    import comfy.ops
    from comfy.quant_ops import QuantizedTensor

    sdnq_quant.ensure_layout_registered()
    cfg = config if config is not None else sdnq_quant.get_config()
    parent_ops = (
        base_ops
        if base_ops is not None
        else comfy.ops.mixed_precision_ops(
            quant_config={},
            compute_dtype=torch.bfloat16,
            full_precision_mm=False,
            disabled=[],
        )
    )

    class SDNQOps(parent_ops):
        _sdnq_config = cfg

        class Linear(parent_ops.Linear):
            comfy_cast_weights = True

            def __init__(self, in_features: int, out_features: int, bias: bool = True, device=None, dtype=None):
                torch.nn.Module.__init__(self)
                self.in_features = in_features
                self.out_features = out_features
                self._orig_shape = (out_features, in_features)
                self.factory_kwargs = {"device": device, "dtype": dtype}
                self.weight = None
                self.bias = None
                self.comfy_need_lazy_init_bias = bias
                self.weight_comfy_model_dtype = dtype
                self.bias_comfy_model_dtype = dtype
                self.tensor_class = None
                self.quant_format = None
                self.layout_type = None
                self._full_precision_mm = False
                self._full_precision_mm_config = False
                self._sdnq_weight_key: str | None = None
                self._sdnq_full_weight_key: str | None = None

            def reset_parameters(self):
                return None

            def _apply(self, fn, recurse=True):
                return comfy.ops._quantized_apply(self, fn, recurse)

            def convert_weight(self, weight, inplace=False, **kwargs):
                if isinstance(weight, QuantizedTensor):
                    return weight.dequantize()
                return weight

            def _bind_bias(self, state_dict, prefix, assign, missing_keys, ref_device, ref_dtype):
                bias_key = f"{prefix}bias"
                if bias_key in state_dict and state_dict[bias_key] is not None:
                    b = state_dict[bias_key]
                    if not assign:
                        b = b.clone()
                    self.bias = torch.nn.Parameter(b, requires_grad=False)
                elif self.comfy_need_lazy_init_bias:
                    missing_keys.append(bias_key)
                    self.bias = torch.nn.Parameter(
                        torch.zeros(self.out_features, device=ref_device, dtype=ref_dtype),
                        requires_grad=False,
                    )
                else:
                    self.bias = None

            def _load_from_state_dict(
                self,
                state_dict,
                prefix,
                local_metadata,
                strict,
                missing_keys,
                unexpected_keys,
                error_msgs,
            ):
                weight_key = f"{prefix}weight"
                bias_key = f"{prefix}bias"
                self._sdnq_weight_key = weight_key
                assign = bool((local_metadata or {}).get("assign_to_params_buffers", False))
                w = state_dict.get(weight_key, None)
                b = state_dict.get(bias_key, None)

                # Direct binding for SDNQ QuantizedTensor weights (works for assign=True and assign=False).
                if isinstance(w, QuantizedTensor) and w._layout_cls == "SDNQLayout":
                    if not assign:
                        w = w.clone()
                    self.weight = torch.nn.Parameter(w, requires_grad=False)
                    deq = getattr(w._params, "dequantizer", None)
                    self.quant_format = getattr(w._params, "quant_format", sdnq_quant.OPTION_NAME) or sdnq_quant.OPTION_NAME
                    self.layout_type = "SDNQLayout"
                    use_qmm = bool(getattr(deq, "use_quantized_matmul", False))
                    self._full_precision_mm = not use_qmm
                    self._full_precision_mm_config = not use_qmm
                    self._bind_bias(state_dict, prefix, assign, missing_keys, w.device, w.dtype)
                    prefix_len = len(prefix)
                    for k in state_dict:
                        rel = k[prefix_len:]
                        if rel not in ("weight", "bias"):
                            unexpected_keys.append(k)
                    return

                # Delegate GGUF (`tensor_type`) and Comfy native quantized checkpoints cleanly to parent.
                if (
                    hasattr(w, "tensor_type")
                    or hasattr(b, "tensor_type")
                    or f"{prefix}comfy_quant" in state_dict
                    or isinstance(w, QuantizedTensor)
                ):
                    if self.factory_kwargs.get("dtype") is None:
                        fallback_dt = w.dtype if isinstance(w, torch.Tensor) else torch.bfloat16
                        self.factory_kwargs = dict(self.factory_kwargs, dtype=fallback_dt)
                    return super()._load_from_state_dict(
                        state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
                    )

                # Plain floating-point weight (skipped sensitive layer): preserve native dtype cleanly.
                self.quant_format = None
                self.layout_type = None
                self._full_precision_mm = False
                self._full_precision_mm_config = False
                if w is None:
                    missing_keys.append(weight_key)
                    dev = self.factory_kwargs.get("device")
                    if dev is not None and str(dev) == "meta":
                        dev = None
                    dt = self.weight_comfy_model_dtype or torch.float32
                    self.weight = torch.nn.Parameter(
                        torch.zeros((self.out_features, self.in_features), device=dev, dtype=dt),
                        requires_grad=False,
                    )
                    self._bind_bias(state_dict, prefix, assign, missing_keys, self.weight.device, self.weight.dtype)
                    return

                if not assign:
                    w = w.clone()
                target_dev = self.factory_kwargs.get("device")
                if target_dev is not None and str(target_dev) != "meta" and w.device != torch.device(target_dev):
                    w = w.to(device=target_dev)
                self.weight = torch.nn.Parameter(w, requires_grad=False)
                self._bind_bias(state_dict, prefix, assign, missing_keys, w.device, w.dtype)
                prefix_len = len(prefix)
                for k in state_dict:
                    rel = k[prefix_len:]
                    if rel not in ("weight", "bias"):
                        unexpected_keys.append(k)

            def state_dict(self, *args, destination=None, prefix="", **kwargs):
                # Keep QuantizedTensor directly so logical shape (out, in) is preserved for
                # comfy.lora fused-QKV slicing while .nbytes still reports compressed storage size.
                if isinstance(self.weight, QuantizedTensor) and self.weight._layout_cls == "SDNQLayout":
                    return torch.nn.Module.state_dict(self, *args, destination=destination, prefix=prefix, **kwargs)
                return super().state_dict(*args, destination=destination, prefix=prefix, **kwargs)

            def set_weight(self, weight, inplace_update=False, seed=None, return_weight=False, **kwargs):
                return _sdnq_set_weight(
                    self,
                    weight,
                    inplace_update=inplace_update,
                    seed=seed,
                    return_weight=return_weight,
                )

            def forward(self, input, *args, **kwargs):
                dev = getattr(input, "device", None)
                ctx = contextlib.nullcontext()
                if dev is not None and dev.type == "cuda":
                    import comfy.model_management
                    ctx = comfy.model_management.cuda_device_context(dev)
                with ctx:
                    if dev is not None and dev.type == "cuda":
                        sdnq_quant.ensure_triton_allocator(dev)
                    output = super().forward(input, *args, **kwargs)
                    sc = _ACTIVE_SIDECHANNEL.get()
                    if sc:
                        entries = None
                        full_key = self._sdnq_full_weight_key
                        if full_key is not None:
                            entries = sc.get(full_key)
                        if entries is None and self._sdnq_weight_key is not None:
                            entries = sc.get(self._sdnq_weight_key)
                        if entries:
                            output = _apply_sidechannel_delta(input, output, entries)
                    return output

        class Conv2d(parent_ops.Conv2d):
            comfy_cast_weights = True

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.quant_format = None
                self.layout_type = None
                self._full_precision_mm = False
                self._full_precision_mm_config = False

            def _apply(self, fn, recurse=True):
                return comfy.ops._quantized_apply(self, fn, recurse)

            def convert_weight(self, weight, inplace=False, **kwargs):
                if isinstance(weight, QuantizedTensor):
                    return weight.dequantize()
                return weight

            def set_weight(self, weight, inplace_update=False, seed=None, return_weight=False, **kwargs):
                return _sdnq_set_weight(
                    self,
                    weight,
                    inplace_update=inplace_update,
                    seed=seed,
                    return_weight=return_weight,
                )

            def _bind_conv_bias(self, state_dict, prefix, assign, missing_keys):
                bias_key = f"{prefix}bias"
                if bias_key in state_dict and state_dict[bias_key] is not None:
                    b = state_dict[bias_key]
                    if not assign:
                        b = b.clone()
                    self.bias = torch.nn.Parameter(b, requires_grad=False)
                elif self.bias is not None:
                    missing_keys.append(bias_key)

            def _load_from_state_dict(
                self,
                state_dict,
                prefix,
                local_metadata,
                strict,
                missing_keys,
                unexpected_keys,
                error_msgs,
            ):
                weight_key = f"{prefix}weight"
                assign = bool((local_metadata or {}).get("assign_to_params_buffers", False))
                w = state_dict.get(weight_key, None)

                # Strictly guard against ConvTranspose2d ambiguity.
                is_pure_conv2d = isinstance(self, torch.nn.Conv2d) and not isinstance(self, torch.nn.ConvTranspose2d)

                if is_pure_conv2d and isinstance(w, QuantizedTensor) and w._layout_cls == "SDNQLayout":
                    if not assign:
                        w = w.clone()
                    self.weight = torch.nn.Parameter(w, requires_grad=False)
                    self.quant_format = getattr(w._params, "quant_format", sdnq_quant.OPTION_NAME) or sdnq_quant.OPTION_NAME
                    self.layout_type = "SDNQLayout"
                    self._full_precision_mm = True
                    self._full_precision_mm_config = True
                    self._bind_conv_bias(state_dict, prefix, assign, missing_keys)
                    prefix_len = len(prefix)
                    for k in state_dict:
                        if k[prefix_len:] not in ("weight", "bias"):
                            unexpected_keys.append(k)
                    return

                if (
                    is_pure_conv2d
                    and cfg.quantize_conv_layers
                    and sdnq_quant.is_available()
                    and f"{prefix}comfy_quant" not in state_dict
                    and isinstance(w, torch.Tensor)
                    and sdnq_quant.should_quantize_key(weight_key, w, cfg, layer_class_name="Conv2d", full_key=weight_key)
                ):
                    qdev = _resolve_layer_quant_device(cfg, w)
                    try:
                        qt = sdnq_quant.quantize_weight_tensor(
                            w,
                            cfg,
                            layer_class_name="Conv2d",
                            quant_device=qdev,
                            return_device=w.device,
                            param_name=weight_key,
                            force_no_qmm=True,
                        )
                    except Exception as exc:
                        logging.warning("SDNQ Conv2d quantization skipped for %s: %s", weight_key, exc)
                        qt = None

                    if qt is not None:
                        self.weight = torch.nn.Parameter(qt, requires_grad=False)
                        self.quant_format = sdnq_quant.OPTION_NAME
                        self.layout_type = "SDNQLayout"
                        self._full_precision_mm = True
                        self._full_precision_mm_config = True
                        self._bind_conv_bias(state_dict, prefix, assign, missing_keys)
                        prefix_len = len(prefix)
                        for k in state_dict:
                            if k[prefix_len:] not in ("weight", "bias"):
                                unexpected_keys.append(k)
                        return

                self.quant_format = None
                self.layout_type = None
                return super()._load_from_state_dict(
                    state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
                )

            def forward_comfy_cast_weights(self, input):
                with comfy.ops.CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                    if isinstance(weight, QuantizedTensor):
                        weight = weight.to(dtype=input.dtype).dequantize()
                    return self._conv_forward(input, weight, bias)

            def forward(self, *args, **kwargs):
                comfy.ops.run_every_op()
                if (
                    isinstance(self.weight, QuantizedTensor)
                    or self.comfy_cast_weights
                    or len(self.weight_function) > 0
                    or len(self.bias_function) > 0
                ):
                    return self.forward_comfy_cast_weights(*args, **kwargs)
                return super().forward(*args, **kwargs)

        class Embedding(parent_ops.Embedding):
            comfy_cast_weights = True

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.quant_format = None
                self.layout_type = None
                self._full_precision_mm = False
                self._full_precision_mm_config = False

            def _apply(self, fn, recurse=True):
                return comfy.ops._quantized_apply(self, fn, recurse)

            def convert_weight(self, weight, inplace=False, **kwargs):
                if isinstance(weight, QuantizedTensor):
                    return weight.dequantize()
                return weight

            def set_weight(self, weight, inplace_update=False, seed=None, return_weight=False, **kwargs):
                return _sdnq_set_weight(
                    self,
                    weight,
                    inplace_update=inplace_update,
                    seed=seed,
                    return_weight=return_weight,
                )

            def _load_from_state_dict(
                self,
                state_dict,
                prefix,
                local_metadata,
                strict,
                missing_keys,
                unexpected_keys,
                error_msgs,
            ):
                weight_key = f"{prefix}weight"
                assign = bool((local_metadata or {}).get("assign_to_params_buffers", False))
                w = state_dict.get(weight_key, None)

                if isinstance(w, QuantizedTensor) and w._layout_cls == "SDNQLayout":
                    if not assign:
                        w = w.clone()
                    self.weight = torch.nn.Parameter(w, requires_grad=False)
                    self.quant_format = getattr(w._params, "quant_format", sdnq_quant.OPTION_NAME) or sdnq_quant.OPTION_NAME
                    self.layout_type = "SDNQLayout"
                    self._full_precision_mm = True
                    self._full_precision_mm_config = True
                    prefix_len = len(prefix)
                    for k in state_dict:
                        if k[prefix_len:] != "weight":
                            unexpected_keys.append(k)
                    return

                if (
                    cfg.quantize_embedding_layers
                    and sdnq_quant.is_available()
                    and f"{prefix}comfy_quant" not in state_dict
                    and isinstance(w, torch.Tensor)
                    and sdnq_quant.should_quantize_key(weight_key, w, cfg, layer_class_name="Embedding", full_key=weight_key)
                ):
                    qdev = _resolve_layer_quant_device(cfg, w)
                    try:
                        qt = sdnq_quant.quantize_weight_tensor(
                            w,
                            cfg,
                            layer_class_name="Embedding",
                            quant_device=qdev,
                            return_device=w.device,
                            param_name=weight_key,
                            force_no_qmm=True,
                        )
                    except Exception as exc:
                        logging.warning("SDNQ Embedding quantization skipped for %s: %s", weight_key, exc)
                        qt = None

                    if qt is not None:
                        self.weight = torch.nn.Parameter(qt, requires_grad=False)
                        self.quant_format = sdnq_quant.OPTION_NAME
                        self.layout_type = "SDNQLayout"
                        self._full_precision_mm = True
                        self._full_precision_mm_config = True
                        prefix_len = len(prefix)
                        for k in state_dict:
                            if k[prefix_len:] != "weight":
                                unexpected_keys.append(k)
                        return

                self.quant_format = None
                self.layout_type = None
                return super()._load_from_state_dict(
                    state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
                )

            def state_dict(self, *args, destination=None, prefix="", **kwargs):
                if isinstance(self.weight, QuantizedTensor) and self.weight._layout_cls == "SDNQLayout":
                    return torch.nn.Module.state_dict(self, *args, destination=destination, prefix=prefix, **kwargs)
                return super().state_dict(*args, destination=destination, prefix=prefix, **kwargs)

            def host_rows(self, input, out_dtype=None):
                if isinstance(self.weight, QuantizedTensor) and self.weight._layout_cls == "SDNQLayout":
                    return self.forward_comfy_cast_weights(input, out_dtype=out_dtype)
                return super().host_rows(input, out_dtype=out_dtype)

            def forward_comfy_cast_weights(self, input, out_dtype=None):
                if isinstance(self.weight, QuantizedTensor) and self.weight._layout_cls == "SDNQLayout":
                    target_dtype = out_dtype if out_dtype is not None else self.weight._params.orig_dtype
                    with comfy.ops.CastBiasWeightContext(
                        self,
                        device=input.device,
                        dtype=self.weight.dtype,
                        offloadable=True,
                    ) as (weight, _bias):
                        if isinstance(weight, QuantizedTensor):
                            w = weight.to(dtype=target_dtype).dequantize()
                        else:
                            w = weight.to(dtype=target_dtype)
                        out = F.embedding(
                            input,
                            w,
                            self.padding_idx,
                            self.max_norm,
                            self.norm_type,
                            self.scale_grad_by_freq,
                            self.sparse,
                        )
                    return out.to(dtype=target_dtype)
                return super().forward_comfy_cast_weights(input, out_dtype=out_dtype)

            def forward(self, *args, **kwargs):
                comfy.ops.run_every_op()
                if (
                    isinstance(self.weight, QuantizedTensor)
                    or self.comfy_cast_weights
                    or len(self.weight_function) > 0
                    or len(self.bias_function) > 0
                ):
                    return self.forward_comfy_cast_weights(*args, **kwargs)
                return super().forward(*args, **kwargs)

    return SDNQOps
