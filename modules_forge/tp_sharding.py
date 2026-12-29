"""Tier 3 Single-Process Tensor Parallelism (TP) & Asymmetric TP model sharding.

Provides:
- Core TP layers: ``ColumnParallelLinear``, ``RowParallelLinear`` (preserving
  ``comfy.ops.linear_input_act`` for fused ``situ``/``swiglu``/``gelu_tanh`` and
  pre-AR SDNQ side-channel LoRA), ``TPShardedRMSNorm``, and ``tp_sharded_qk_rms_norm``.
- Family detection: ``supports_tp_diffusion``, ``supports_tp_text_encoder``,
  ``supports_model`` covering 9 diffusion DiT families (``MOSSImage``, ``Flux``,
  ``Flux3``, ``QwenImageTransformer2DModel``, ``QwenImage21Transformer2DModel``,
  ``SingleStreamDiT`` / Krea 2, ``Anima`` / ``MiniTrainDIT``, ``WanModel``,
  ``LTXVModel`` / ``LTXAVModel``; explicitly rejecting Conv2d/SDXL ``UNetModel``)
  and 4 standalone LLM text encoder families (``Llama2_``, ``Qwen35Transformer``,
  ``Gemma4Transformer``, ``MuseGlimmerModel``).
- Non-destructive ``TPModelWrapper`` & ``TPTextEncoderWrapper`` building ``K``
  isolated rank shards via skeleton deepcopy + ``TPWeightSlicer`` / ``TPPatchSlicer``
  without ever mutating pristine original weights, executing whole-forward lockstep
  (1 submit/step across ``K`` persistent worker threads with step-boundary interrupt
  checking and deadlock-free error propagation).
- Entrypoints: ``apply_tensor_parallel``, ``apply_te_tensor_parallel``,
  ``unshard_tp_model``.
"""

from __future__ import annotations

import collections
import contextlib
import copy
import dataclasses
import functools
import importlib
import itertools
import logging
import math
import queue
import threading
import types
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import torch
import torch.nn as nn

import comfy.float
import comfy.lora
import comfy.model_management
import comfy.model_prefetch
import comfy.multigpu
import comfy.ops
import comfy.patcher_extension
import comfy.utils
from comfy.patcher_extension import CallbacksMP, WrappersMP
from comfy.quant_ops import QuantizedTensor
from modules_forge import tp_comm, tp_slicer

logger = logging.getLogger(__name__)

TP_CALLBACK_KEY: str = "tensor_parallel_tier3"

_WAN_TP_CLASSES: frozenset[str] = frozenset({
    "WanModel",
    "VaceWanModel",
    "WanModel_S2V",
    "HumoWanModel",
    "CameraWanModel",
    "SCAILWanModel",
    "SCAIL2WanModel",
})

_TP_SUPPORTED_NAME_TOKENS: tuple[str, ...] = (
    "moss",
    "flux",
    "chroma",
    "qwenimage",
    "qwen_image",
    "krea2",
    "singlestreamdit",
    "anima",
    "minitraindit",
    "cosmospredict2",
    "wan",
    "ltx",
    "ideogram4",
    "minimax_h3",
    "minimaxh3",
    "llama",
    "qwen35",
    "gemma4",
    "museglimmer",
)

_TP_REJECTED_NAME_TOKENS: tuple[str, ...] = (
    "unet",
    "sdxl",
    "sd15",
    "sd20",
    "controlnet",
)


# ---------------------------------------------------------------------------
# Low-Level Device, CUDA Safety, & Slicing Helpers (strictly zero CUDA init)
# ---------------------------------------------------------------------------


def _normalize_device(device: torch.device | str | None) -> torch.device | None:
    if device is None:
        return None
    if isinstance(device, torch.device):
        return device
    return torch.device(device)


def _normalize_devices(devices: Iterable[torch.device | str]) -> list[torch.device]:
    return [_normalize_device(d) for d in (devices or ()) if d is not None]


def _cuda_ready(device: torch.device | None) -> bool:
    return (
        device is not None
        and getattr(device, "type", None) == "cuda"
        and torch.cuda.is_initialized()
        and torch.cuda.is_available()
    )


def _can_move_to_device(device: torch.device | None) -> bool:
    if device is None:
        return False
    if device.type == "cpu":
        return True
    if device.type == "cuda":
        return _cuda_ready(device)
    return True


def _module_nbytes(module: nn.Module | None) -> int:
    if module is None:
        return 0
    try:
        return int(comfy.model_management.module_size(module))
    except Exception:
        total = 0
        seen: set[int] = set()
        for t in list(module.parameters()) + list(module.buffers()):
            if t is None or id(t) in seen:
                continue
            seen.add(id(t))
            total += _tensor_nbytes(t)
        return total


def _tensor_nbytes(tensor: Any) -> int:
    if tensor is None:
        return 0
    if hasattr(tensor, "_qdata"):
        total = int(tensor._qdata.numel() * tensor._qdata.element_size())
        params = getattr(tensor, "_params", None)
        if params is not None:
            for v in vars(params).values():
                if isinstance(v, torch.Tensor):
                    total += int(v.numel() * v.element_size())
        return total
    if hasattr(tensor, "nbytes"):
        return int(tensor.nbytes)
    if hasattr(tensor, "numel") and hasattr(tensor, "element_size"):
        return int(tensor.numel() * tensor.element_size())
    return 0


def _is_ggml_tensor(t: Any) -> bool:
    return isinstance(t, torch.Tensor) and hasattr(t, "tensor_type") and hasattr(t, "tensor_shape")


def _clone_tensor_safe(t: torch.Tensor) -> torch.Tensor:
    """Clone a plain, QuantizedTensor, or GGMLTensor without aliasing storage."""
    if _is_ggml_tensor(t):
        from modules_forge.gguf.ops import GGMLTensor

        raw = torch.Tensor.clone(t.data)
        return GGMLTensor(
            raw,
            tensor_type=getattr(t, "tensor_type", None),
            tensor_shape=getattr(t, "tensor_shape", raw.shape),
            patches=list(getattr(t, "patches", [])),
        )
    if isinstance(t, QuantizedTensor):
        qdata = t._qdata.detach().clone()
        params = t._params
        cloned_fields = {
            k: v.detach().clone()
            for k, v in vars(params).items()
            if isinstance(v, torch.Tensor)
        }
        if dataclasses.is_dataclass(params):
            new_params = dataclasses.replace(params, **cloned_fields)
        else:
            new_params = copy.copy(params)
            for k, v in cloned_fields.items():
                setattr(new_params, k, v)
        return QuantizedTensor(qdata, t._layout_cls, new_params)
    return t.detach().clone()


def _move_tensor_safe(t: torch.Tensor, target_dev: torch.device, *, force_clone_same_dev: bool = False) -> torch.Tensor:
    if getattr(t, "is_meta", False):
        return t
    if t.device == target_dev:
        return _clone_tensor_safe(t) if force_clone_same_dev else t
    return t.to(target_dev)


@contextlib.contextmanager
def _match_grad_mode(inference_enabled: bool, grad_enabled: bool):
    if inference_enabled:
        with torch.inference_mode(True):
            yield
    else:
        with torch.inference_mode(False), torch.set_grad_enabled(grad_enabled):
            yield


def _extract_diffusion_model(model_or_patcher: Any) -> nn.Module | None:
    if model_or_patcher is None:
        return None
    m = model_or_patcher
    if hasattr(m, "model") and isinstance(getattr(m, "model"), nn.Module):
        m = m.model
    if hasattr(m, "diffusion_model") and isinstance(getattr(m, "diffusion_model"), nn.Module):
        m = m.diffusion_model
    if getattr(m, "_is_tp_wrapper", False) and isinstance(getattr(m, "orig_model", None), nn.Module):
        m = m.orig_model
    if isinstance(m, nn.Module):
        return m
    return None


def _get_diffusion_prefix(model_or_patcher: Any, dm: nn.Module) -> str:
    root = getattr(model_or_patcher, "model", model_or_patcher)
    cur_dm = getattr(root, "diffusion_model", None) if root is not None else None
    if cur_dm is dm or (getattr(cur_dm, "_is_tp_wrapper", False) and getattr(cur_dm, "orig_model", None) is dm):
        return "diffusion_model."
    return ""


def _unwrap_te_root(clip_or_model: Any) -> nn.Module | None:
    if clip_or_model is None:
        return None
    if isinstance(clip_or_model, nn.Module):
        return clip_or_model
    patcher = getattr(clip_or_model, "patcher", None)
    if patcher is not None and isinstance(getattr(patcher, "model", None), nn.Module):
        return patcher.model
    csm = getattr(clip_or_model, "cond_stage_model", None)
    if isinstance(csm, nn.Module):
        return csm
    inner = getattr(clip_or_model, "model", None)
    if isinstance(inner, nn.Module):
        return inner
    return None


def _te_backbone_classes() -> tuple[type, ...]:
    classes: list[type] = []
    # Check Qwen35Transformer before Llama2_ (Qwen35Transformer subclasses Llama2_).
    for mod_name, cls_name in (
        ("comfy.text_encoders.qwen35", "Qwen35Transformer"),
        ("comfy.text_encoders.gemma4", "Gemma4Transformer"),
        ("comfy.text_encoders.muse_glimmer", "MuseGlimmerModel"),
        ("comfy.text_encoders.llama", "Llama2_"),
    ):
        try:
            mod = importlib.import_module(mod_name)
            cls = getattr(mod, cls_name, None)
            if isinstance(cls, type):
                classes.append(cls)
        except Exception:
            continue
    return tuple(classes)


def _is_unsupported_te_backbone(mod: Any) -> bool:
    cls_name = type(mod).__name__
    return cls_name in ("FlashLM", "AceMusicFlashTextEncoder") or hasattr(mod, "generate_stage")


def _find_te_backbone(clip_or_model: Any) -> tuple[nn.Module | None, str, nn.Module | None]:
    """Locate the first supported standalone LLM TE backbone inside *clip_or_model*."""
    root = _unwrap_te_root(clip_or_model)
    if root is None:
        return (None, "", None)
    if _is_unsupported_te_backbone(root):
        return (root, "", None)
    classes = _te_backbone_classes()
    if not classes:
        return (root, "", None)
    for name, mod in root.named_modules():
        target = mod.orig_model if getattr(mod, "_is_tp_wrapper", False) else mod
        if _is_unsupported_te_backbone(target):
            return (root, "", None)
        if isinstance(target, classes) and isinstance(getattr(target, "layers", None), nn.ModuleList) and len(target.layers) > 0:
            return (root, name, target)
    return (root, "", None)


def _find_parent_and_attr(root: nn.Module, path: str) -> tuple[nn.Module | None, str]:
    if not path:
        return (None, "")
    if "." not in path:
        return (root, path)
    parent_path, attr = path.rsplit(".", 1)
    cur: Any = root
    for part in parent_path.split("."):
        cur = getattr(cur, part, None)
        if cur is None:
            return (None, "")
    return (cur, attr)


def _collect_quant_formats(root: nn.Module) -> list[str]:
    formats: set[str] = set()
    for mod in root.modules():
        qf = getattr(mod, "quant_format", None)
        if qf:
            formats.add(str(qf))
        lt = getattr(mod, "layout_type", None)
        if lt:
            formats.add(str(lt))
        w = getattr(mod, "weight", None)
        if isinstance(w, QuantizedTensor):
            formats.add(str(w._layout_cls))
            params = getattr(w, "_params", None)
            if params is not None and getattr(params, "convrot", False):
                formats.add("int8_convrot")
        elif _is_ggml_tensor(w):
            tt = getattr(w, "tensor_type", None)
            if tt is not None:
                formats.add(getattr(tt, "name", str(tt)))
    return sorted(formats)


def _infer_device_weights(devices: list[torch.device], balance_mode: str, device_weights: list[float] | None) -> list[float]:
    k = len(devices)
    if k == 0:
        return []
    if device_weights is not None:
        if len(device_weights) != k:
            raise ValueError(f"device_weights length ({len(device_weights)}) != len(devices) ({k})")
        return [max(1e-6, float(w)) for w in device_weights]
    if str(balance_mode or "auto").strip().lower() == "uniform":
        return [1.0] * k

    # Auto proportional weights: query VRAM safely ONLY when CUDA is already initialized.
    weights: list[float] = []
    for dev in devices:
        if dev.type == "cuda" and _cuda_ready(dev):
            try:
                props = torch.cuda.get_device_properties(dev)
                total = float(getattr(props, "total_memory", 0) or 0)
                if total > 0:
                    weights.append(total)
                    continue
            except Exception:
                pass
        weights.append(1.0)
    if len(set(weights)) <= 1:
        return [1.0] * k
    return weights


def _apply_sdnq_sidechannel_delta(
    x: torch.Tensor,
    base_out: torch.Tensor,
    entries: list[tuple[torch.Tensor, torch.Tensor, float]],
) -> torch.Tensor:
    if not entries:
        return base_out
    from modules_forge import sdnq_ops

    return sdnq_ops._apply_sidechannel_delta(x, base_out, entries)


# ---------------------------------------------------------------------------
# 1. Core TP Layers
# ---------------------------------------------------------------------------


_TP_LINEAR_INPUT_ACT_INSTALLED: bool = False


def _install_tp_linear_input_act() -> None:
    """Lazily wrap comfy.ops.linear_input_act once when Tier 3 TP activates."""
    global _TP_LINEAR_INPUT_ACT_INSTALLED
    if _TP_LINEAR_INPUT_ACT_INSTALLED:
        return
    orig = comfy.ops.linear_input_act
    if getattr(orig, "_tp_wrapped", False):
        _TP_LINEAR_INPUT_ACT_INSTALLED = True
        return

    @functools.wraps(orig)
    def _tp_linear_input_act(
        linear,
        x,
        input_act,
        act_weight=None,
        act_eps=0.0,
        residual=None,
        residual_scale=None,
    ):
        if getattr(linear, "_tp_linear_input_act", False):
            return linear.linear_input_act(x, input_act, act_weight, act_eps, residual, residual_scale)
        return orig(linear, x, input_act, act_weight, act_eps, residual, residual_scale)

    _tp_linear_input_act._tp_wrapped = True
    comfy.ops.linear_input_act = _tp_linear_input_act
    _TP_LINEAR_INPUT_ACT_INSTALLED = True


def _ensure_tp_runtime_hooks() -> None:
    from modules_forge import comfy_multigpu_patcher, multigpu_prefetch

    comfy_multigpu_patcher.install()
    multigpu_prefetch.install()
    _install_tp_linear_input_act()


class _TPParallelLinearBase(nn.Module):
    """Shared attribute/cast delegation base for ``ColumnParallelLinear`` & ``RowParallelLinear``."""

    _tp_linear_input_act: bool = True

    def __init__(
        self,
        linear: nn.Module,
        *,
        group_id: int,
        rank: int,
        world_size: int,
        slice_start: int = 0,
        slice_end: int = 0,
        fused_segments: list[tuple[int, int]] | None = None,
        sdnq_sidechannel: list[tuple[torch.Tensor, torch.Tensor, float]] | None = None,
    ):
        super().__init__()
        if not _TP_LINEAR_INPUT_ACT_INSTALLED:
            _install_tp_linear_input_act()
        self.linear = linear
        self.group_id = int(group_id)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.slice_start = int(slice_start)
        self.slice_end = int(slice_end)
        self.fused_segments = list(fused_segments) if fused_segments is not None else None
        self.sdnq_sidechannel: list[tuple[torch.Tensor, torch.Tensor, float]] = list(sdnq_sidechannel or ())

    @property
    def weight(self):
        return getattr(self.linear, "weight", None)

    @property
    def bias(self):
        return getattr(self.linear, "bias", None)

    @property
    def in_features(self) -> int:
        return int(getattr(self.linear, "in_features", self.weight.shape[1] if self.weight is not None else 0))

    @property
    def out_features(self) -> int:
        return int(getattr(self.linear, "out_features", self.weight.shape[0] if self.weight is not None else 0))

    @property
    def comfy_cast_weights(self) -> bool:
        return bool(getattr(self.linear, "comfy_cast_weights", False))

    @property
    def comfy_force_forward(self) -> bool:
        return bool(getattr(self.linear, "comfy_force_forward", False))

    @property
    def weight_function(self):
        return getattr(self.linear, "weight_function", [])

    @property
    def bias_function(self):
        return getattr(self.linear, "bias_function", [])

    @property
    def weight_lowvram_function(self):
        return getattr(self.linear, "weight_lowvram_function", None)

    @property
    def bias_lowvram_function(self):
        return getattr(self.linear, "bias_lowvram_function", None)

    def cast_bias_weight(self, *args, **kwargs):
        return self.linear.cast_bias_weight(*args, **kwargs)

    @property
    def quant_format(self):
        return getattr(self.linear, "quant_format", None)

    @property
    def layout_type(self):
        return getattr(self.linear, "layout_type", None)

    @property
    def _full_precision_mm(self) -> bool:
        return bool(getattr(self.linear, "_full_precision_mm", False))


class ColumnParallelLinear(_TPParallelLinearBase):
    """Column-parallel linear layer: replicated input ``x``, output sliced along ``dim=-1``."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        if self.sdnq_sidechannel:
            out = _apply_sdnq_sidechannel_delta(x, out, self.sdnq_sidechannel)
        return out

    def linear_input_act(
        self,
        x: torch.Tensor,
        input_act: str | None,
        act_weight: Any = None,
        act_eps: float = 0.0,
        residual: torch.Tensor | None = None,
        residual_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = comfy.ops.linear_input_act(
            self.linear,
            x,
            input_act,
            act_weight=act_weight,
            act_eps=act_eps,
            residual=residual,
            residual_scale=residual_scale,
        )
        if self.sdnq_sidechannel:
            act_x = comfy.ops._eager_input_act(x, input_act, act_weight, act_eps)
            out = _apply_sdnq_sidechannel_delta(act_x, out, self.sdnq_sidechannel)
        return out


class RowParallelLinear(_TPParallelLinearBase):
    """Row-parallel linear layer: sharded input ``x_r``, reduced output via ``tp_all_reduce``.

    - Applies any rank-local SDNQ side-channel LoRA delta BEFORE ``tp_all_reduce``
      (exact math, zero extra communication).
    - Supports ``skip_all_reduce=True`` for coalesced dual-stream reductions (Flux
      ``DoubleStreamBlock``, Qwen-Image) and parallel attention+MLP (Flux3).
    - Implements ``linear_input_act(...)`` so fused ``situ`` (MOSS), ``swiglu``
      (Qwen2.1 / Flux3 / Llama2), and ``gelu_tanh`` (Wan / LTX) execute locally on
      each rank's shard before ``tp_all_reduce``.
    """

    def __init__(
        self,
        linear: nn.Module,
        *,
        group_id: int,
        rank: int,
        world_size: int,
        slice_start: int = 0,
        slice_end: int = 0,
        fused_segments: list[tuple[int, int]] | None = None,
        skip_all_reduce: bool = False,
        residual_is_partial: bool = False,
        sdnq_sidechannel: list[tuple[torch.Tensor, torch.Tensor, float]] | None = None,
    ):
        super().__init__(
            linear,
            group_id=group_id,
            rank=rank,
            world_size=world_size,
            slice_start=slice_start,
            slice_end=slice_end,
            fused_segments=fused_segments,
            sdnq_sidechannel=sdnq_sidechannel,
        )
        self.skip_all_reduce: bool = bool(skip_all_reduce)
        self.residual_is_partial: bool = bool(residual_is_partial)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        if self.sdnq_sidechannel:
            out = _apply_sdnq_sidechannel_delta(x, out, self.sdnq_sidechannel)
        if not self.skip_all_reduce:
            out = tp_comm.tp_all_reduce(out, self.group_id, self.rank)
        return out

    def linear_input_act(
        self,
        x: torch.Tensor,
        input_act: str | None,
        act_weight: Any = None,
        act_eps: float = 0.0,
        residual: torch.Tensor | None = None,
        residual_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if residual is not None and self.residual_is_partial:
            if self.sdnq_sidechannel:
                out = comfy.ops.linear_input_act(
                    self.linear,
                    x,
                    input_act,
                    act_weight=act_weight,
                    act_eps=act_eps,
                    residual=None,
                    residual_scale=None,
                )
                act_x = comfy.ops._eager_input_act(x, input_act, act_weight, act_eps)
                out = _apply_sdnq_sidechannel_delta(act_x, out, self.sdnq_sidechannel)
                out = comfy.ops._linear_residual(out, residual, residual_scale)
            else:
                out = comfy.ops.linear_input_act(
                    self.linear,
                    x,
                    input_act,
                    act_weight=act_weight,
                    act_eps=act_eps,
                    residual=residual,
                    residual_scale=residual_scale,
                )
            if not self.skip_all_reduce:
                out = tp_comm.tp_all_reduce(out, self.group_id, self.rank)
            return out

        out = comfy.ops.linear_input_act(
            self.linear,
            x,
            input_act,
            act_weight=act_weight,
            act_eps=act_eps,
            residual=None,
            residual_scale=None,
        )
        if self.sdnq_sidechannel:
            act_x = comfy.ops._eager_input_act(x, input_act, act_weight, act_eps)
            out = _apply_sdnq_sidechannel_delta(act_x, out, self.sdnq_sidechannel)
        if not self.skip_all_reduce:
            out = tp_comm.tp_all_reduce(out, self.group_id, self.rank)
        if residual is not None:
            out = comfy.ops._linear_residual(out, residual, residual_scale)
        return out


class TPShardedRMSNorm(nn.Module):
    """Exact Tensor-Parallel RMSNorm over a feature dimension sharded across ranks.

    Used for full-dim QK-norm in Wan 2.1/2.2 (``norm_q``/``norm_k``) and LTXV/LTXAV
    (``q_norm``/``k_norm``). Computes local partial sum-of-squares in FP32, reduces via
    ``tp_all_reduce``, divides by ``sqrt(global_ss / full_dim + eps)``, and scales by
    rank-local ``weight_r``.
    """

    def __init__(
        self,
        full_dim: int,
        weight: torch.Tensor | None,
        *,
        eps: float | None = 1e-6,
        group_id: int,
        rank: int,
        add: bool = False,
    ):
        super().__init__()
        self.full_dim = int(full_dim)
        self.eps = eps
        self.group_id = int(group_id)
        self.rank = int(rank)
        self.add = bool(add)
        if weight is not None:
            self.weight = nn.Parameter(_clone_tensor_safe(weight), requires_grad=False)
        else:
            self.register_parameter("weight", None)

    def _effective_eps(self, dtype: torch.dtype) -> float:
        if self.eps is not None:
            return float(self.eps)
        return float(torch.finfo(torch.float64 if dtype == torch.float64 else torch.float32).eps)

    def _apply_scale(self, normed: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        out = normed.to(target_dtype)
        if self.weight is not None:
            w = comfy.model_management.cast_to(self.weight, dtype=target_dtype, device=out.device)
            if self.add:
                w = w + 1.0
            out = out * w
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        local_ss = x_f.pow(2).sum(dim=-1, keepdim=True)
        global_ss = tp_comm.tp_all_reduce(local_ss, self.group_id, self.rank)
        inv_rms = torch.rsqrt(global_ss / float(self.full_dim) + self._effective_eps(x.dtype))
        return self._apply_scale(x_f * inv_rms, x.dtype)


def tp_sharded_qk_rms_norm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: nn.Module,
    k_norm: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Coalesced Q+K sharded RMSNorm using a single tiny FP32 collective.

    - When ``q.shape[:-1] == k.shape[:-1]`` (self-attention), packs ``[s_q_r, s_k_r]``
      into ``(B, L, 2)`` FP32 for 1 tiny ``tp_all_reduce``.
    - When sequence lengths differ (cross-attention), concatenates flattened
      ``[s_q_r, s_k_r]`` along dim 0 for 1 tiny ``tp_all_reduce``.
    - Falls back cleanly when either norm is ``nn.Identity`` or non-sharded.
    """
    if not (isinstance(q_norm, TPShardedRMSNorm) and isinstance(k_norm, TPShardedRMSNorm)):
        return q_norm(q), k_norm(k)

    q_f = q.float()
    k_f = k.float()
    sq = q_f.pow(2).sum(dim=-1, keepdim=True)
    sk = k_f.pow(2).sum(dim=-1, keepdim=True)

    if q.shape[:-1] == k.shape[:-1]:
        packed = torch.cat((sq, sk), dim=-1)  # (..., 2) FP32
        reduced = tp_comm.tp_all_reduce(packed, q_norm.group_id, q_norm.rank)
        global_sq = reduced[..., 0:1]
        global_sk = reduced[..., 1:2]
    else:
        n_q = sq.numel()
        packed = torch.cat((sq.reshape(-1, 1), sk.reshape(-1, 1)), dim=0)
        reduced = tp_comm.tp_all_reduce(packed, q_norm.group_id, q_norm.rank)
        global_sq = reduced[:n_q].reshape(sq.shape)
        global_sk = reduced[n_q:].reshape(sk.shape)

    inv_q = torch.rsqrt(global_sq / float(q_norm.full_dim) + q_norm._effective_eps(q.dtype))
    inv_k = torch.rsqrt(global_sk / float(k_norm.full_dim) + k_norm._effective_eps(k.dtype))
    return q_norm._apply_scale(q_f * inv_q, q.dtype), k_norm._apply_scale(k_f * inv_k, k.dtype)


# ---------------------------------------------------------------------------
# 2. Family Detection & Support Predicates
# ---------------------------------------------------------------------------


def detect_tp_diffusion_family(model_or_patcher: Any) -> str | None:
    """Detect supported Tier 3 TP diffusion DiT family name, or None (rejects UNetModel)."""
    dm = _extract_diffusion_model(model_or_patcher)
    if dm is None:
        return None

    cls_name = type(dm).__name__
    mro_names = [c.__name__ for c in type(dm).__mro__]

    # Explicitly reject Conv2d / SDXL UNetModel and ControlNet wrappers.
    if any("ControlNet" in n or n == "UNetModel" for n in mro_names):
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
    if cls_name in _WAN_TP_CLASSES and hasattr(dm, "blocks") and hasattr(dm, "head"):
        return "wan"
    if "LTXAVModel" in mro_names and hasattr(dm, "transformer_blocks"):
        return "ltxav"
    if "LTXVModel" in mro_names and hasattr(dm, "transformer_blocks"):
        return "ltxv"
    if ("Ideogram4Transformer2DModel" in mro_names or "Ideogram4Transformer" in mro_names) and hasattr(dm, "layers") and hasattr(dm, "final_layer"):
        return "ideogram4"
    if ("MiniMaxH3ImageModel" in mro_names or "MiniMaxH3Model" in mro_names) and hasattr(dm, "blocks") and hasattr(dm, "final_layer"):
        return "minimax_h3"
    return None


def detect_tp_te_family(clip_or_model: Any) -> str | None:
    """Return canonical standalone LLM TE family ('qwen35' | 'gemma4' | 'muse_glimmer' | 'llama') or None."""
    _root, _prefix, backbone = _find_te_backbone(clip_or_model)
    if backbone is None or _is_unsupported_te_backbone(backbone):
        return None
    cls_name = type(backbone).__name__
    if cls_name == "Qwen35Transformer":
        return "qwen35"
    if cls_name == "Gemma4Transformer":
        return "gemma4"
    if cls_name == "MuseGlimmerModel":
        return "muse_glimmer"
    layers = getattr(backbone, "layers", None)
    if layers and all(hasattr(layer, "self_attn") and hasattr(layer, "mlp") for layer in layers):
        return "llama"
    return None


def supports_tp_diffusion(model_or_patcher: Any) -> bool:
    """Return True if *model_or_patcher* is a supported Tier 3 TP diffusion DiT model."""
    return detect_tp_diffusion_family(model_or_patcher) is not None


def supports_tp_text_encoder(clip_or_model: Any) -> bool:
    """Return True if *clip_or_model* wraps a supported standalone LLM TE backbone."""
    return detect_tp_te_family(clip_or_model) is not None


def supports_model(model_or_patcher: Any, *, family: Any = None) -> bool:
    """Unified TP support check used by ``modules_forge.multigpu`` (returns False for UNetModel)."""
    if model_or_patcher is not None:
        if supports_tp_diffusion(model_or_patcher) or supports_tp_text_encoder(model_or_patcher):
            return True
        return False
    if family is not None:
        fam_str = (
            family
            if isinstance(family, str)
            else (getattr(family, "cls", None) or getattr(family, "name", None) or type(family).__name__)
        )
        low = str(fam_str or "").strip().lower()
        if any(tok in low for tok in _TP_REJECTED_NAME_TOKENS):
            return False
        return any(tok in low for tok in _TP_SUPPORTED_NAME_TOKENS)
    return False


# ---------------------------------------------------------------------------
# 3. Non-Destructive Skeleton Cloning, Slicing, & LoRA Application
# ---------------------------------------------------------------------------


def _clone_module_skeleton(root: nn.Module) -> tuple[nn.Module, set[int]]:
    """Deepcopy the module hierarchy without duplicating underlying parameter/buffer tensors.

    Returns ``(skeleton, orig_tensor_ids)`` so every sharded layer slices directly from
    pristine tensors without allocating ``K`` full unsharded weight copies in host RAM.
    """
    memo: dict[int, Any] = {}
    orig_tensor_ids: set[int] = set()
    for mod in root.modules():
        for p in mod._parameters.values():
            if p is not None:
                memo[id(p)] = p
                orig_tensor_ids.add(id(p))
        for b in mod._buffers.values():
            if b is not None:
                memo[id(b)] = b
                orig_tensor_ids.add(id(b))
    skeleton = copy.deepcopy(root, memo)
    # Drop transient caches so shards never share mutable cache entries across threads.
    for mod in skeleton.modules():
        if hasattr(mod, "_rope_cache"):
            mod._rope_cache = None
    return skeleton, orig_tensor_ids


def _clone_linear_shell(orig_linear: nn.Module, in_features: int, out_features: int) -> nn.Module:
    """Create a fresh shallow clone of *orig_linear* preserving its exact class and quant metadata."""
    new_lin = copy.copy(orig_linear)
    new_lin._parameters = collections.OrderedDict()
    new_lin._buffers = collections.OrderedDict()
    new_lin._modules = collections.OrderedDict()
    new_lin._backward_hooks = collections.OrderedDict()
    new_lin._backward_pre_hooks = collections.OrderedDict()
    new_lin._forward_hooks = collections.OrderedDict()
    new_lin._forward_hooks_with_kwargs = collections.OrderedDict()
    new_lin._forward_hooks_always_called = collections.OrderedDict()
    new_lin._forward_pre_hooks = collections.OrderedDict()
    new_lin._forward_pre_hooks_with_kwargs = collections.OrderedDict()
    new_lin._state_dict_hooks = collections.OrderedDict()
    new_lin._state_dict_pre_hooks = collections.OrderedDict()
    new_lin._load_state_dict_pre_hooks = collections.OrderedDict()
    new_lin._load_state_dict_post_hooks = collections.OrderedDict()
    # Some ops subclasses (e.g. GGMLOps.Linear) set weight/bias=None directly in __dict__.
    new_lin.__dict__.pop("weight", None)
    new_lin.__dict__.pop("bias", None)
    new_lin.in_features = int(in_features)
    new_lin.out_features = int(out_features)
    if hasattr(new_lin, "_orig_shape"):
        new_lin._orig_shape = (int(out_features), int(in_features))
    if hasattr(new_lin, "weight_function"):
        new_lin.weight_function = []
    if hasattr(new_lin, "bias_function"):
        new_lin.bias_function = []
    if hasattr(new_lin, "weight_lowvram_function"):
        new_lin.weight_lowvram_function = None
    if hasattr(new_lin, "bias_lowvram_function"):
        new_lin.bias_lowvram_function = None
    if hasattr(new_lin, "_combined_linear"):
        new_lin._combined_linear = None
    for stale in ("_v", "_v_block", "_v_signature", "_v_weight", "_v_bias", "_prefetch", "_peer_source_device", "_peer_prefetched"):
        new_lin.__dict__.pop(stale, None)
    # Clear SDNQ global lookup keys so unsliced global _ACTIVE_SIDECHANNEL never collides with TP-sliced layers.
    if hasattr(new_lin, "_sdnq_weight_key"):
        new_lin._sdnq_weight_key = None
    if hasattr(new_lin, "_sdnq_full_weight_key"):
        new_lin._sdnq_full_weight_key = None
    return new_lin


def _lookup_key_entries(mapping: dict[str, list[Any]] | None, key_candidates: list[str]) -> tuple[str | None, list[Any]]:
    if not mapping:
        return (None, [])
    for k in key_candidates:
        entries = mapping.get(k)
        if entries:
            return (k, list(entries))
    return (None, [])


def _apply_patches_to_sliced_tensor(
    sliced_tensor: torch.Tensor,
    sliced_patches: list[Any],
    key: str,
    linear_shell: nn.Module,
) -> torch.Tensor:
    if not sliced_patches:
        return sliced_tensor
    if _is_ggml_tensor(sliced_tensor):
        from modules_forge.gguf.ops import GGMLTensor

        patches_copy = list(getattr(sliced_tensor, "patches", []))
        patches_copy.append((sliced_patches, key))
        return GGMLTensor(
            torch.Tensor.clone(sliced_tensor.data),
            tensor_type=sliced_tensor.tensor_type,
            tensor_shape=sliced_tensor.tensor_shape,
            patches=patches_copy,
        )
    if isinstance(sliced_tensor, QuantizedTensor):
        convert_fn = getattr(linear_shell, "convert_weight", None)
        w_float = convert_fn(sliced_tensor) if callable(convert_fn) else sliced_tensor.dequantize()
        w_patched = comfy.lora.calculate_weight(sliced_patches, w_float.to(torch.float32, copy=True), key)
        seed = comfy.utils.string_to_seed(key)
        return sliced_tensor.requantize_from_float(
            w_patched,
            scale="recalculate",
            stochastic_rounding=seed,
        ).to(sliced_tensor.dtype)

    orig_dtype = sliced_tensor.dtype
    w_patched = comfy.lora.calculate_weight(sliced_patches, sliced_tensor.to(torch.float32, copy=True), key)
    if orig_dtype in (torch.float16, torch.bfloat16):
        return comfy.float.stochastic_rounding(w_patched, orig_dtype, seed=comfy.utils.string_to_seed(key))
    return w_patched.to(orig_dtype)


def _slice_sdnq_entries(
    raw_entries: list[tuple],
    *,
    parallel: str,
    start: int | None = None,
    end: int | None = None,
    segments: list[tuple[int, int]] | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor, float]]:
    if not raw_entries:
        return []
    from modules_forge import sdnq_ops

    sliced_out: list[tuple[torch.Tensor, torch.Tensor, float]] = []
    for entry in raw_entries:
        up, down, scale = sdnq_ops._normalize_sidechannel_pair(entry)
        if segments is not None:
            if parallel == "col":
                ups = []
                d_rep = None
                s_val = scale
                for g0, g1 in segments:
                    u_i, d_i, s_i = tp_slicer.TPPatchSlicer.slice_sdnq_sidechannel(
                        up, down, scale, parallel="col", start=g0, end=g1
                    )
                    ups.append(u_i)
                    d_rep = d_i
                    s_val = s_i
                sliced_out.append((torch.cat(ups, dim=0).contiguous(), d_rep, s_val))
            else:
                downs = []
                u_rep = None
                s_val = scale
                for g0, g1 in segments:
                    u_i, d_i, s_i = tp_slicer.TPPatchSlicer.slice_sdnq_sidechannel(
                        up, down, scale, parallel="row", start=g0, end=g1
                    )
                    downs.append(d_i)
                    u_rep = u_i
                    s_val = s_i
                sliced_out.append((u_rep, torch.cat(downs, dim=1).contiguous(), s_val))
        else:
            u_s, d_s, s_s = tp_slicer.TPPatchSlicer.slice_sdnq_sidechannel(
                up, down, scale, parallel=parallel, start=int(start), end=int(end)
            )
            sliced_out.append((u_s, d_s, s_s))
    return sliced_out


@dataclass
class _ShardBuildCtx:
    rank: int
    world_size: int
    group_id: int
    prefix: str
    patches: dict[str, list[Any]]
    sdnq_sidechannel: dict[str, list[tuple]]
    sharded_mod_paths: set[str] = field(default_factory=set)


def _key_candidates(ctx: _ShardBuildCtx, rel_mod_path: str, param_name: str) -> list[str]:
    base = f"{rel_mod_path}.{param_name}" if rel_mod_path else param_name
    cands = []
    if ctx.prefix:
        cands.append(f"{ctx.prefix}{base}")
    cands.append(base)
    return cands


def _slice_linear_module(
    orig_linear: nn.Module,
    rel_path: str,
    ctx: _ShardBuildCtx,
    *,
    parallel: str,
    start: int | None = None,
    end: int | None = None,
    segments: list[tuple[int, int]] | None = None,
    skip_all_reduce: bool = False,
    residual_is_partial: bool = False,
) -> ColumnParallelLinear | RowParallelLinear:
    """Slice *orig_linear* non-destructively via ``TPWeightSlicer`` & ``TPPatchSlicer``."""
    ctx.sharded_mod_paths.add(rel_path)
    orig_w = orig_linear.weight
    orig_b = getattr(orig_linear, "bias", None)

    if segments is not None:
        if parallel == "col":
            new_w, new_b = tp_slicer.TPWeightSlicer.slice_fused_col(orig_w, orig_b, segments=segments)
            eff_start = segments[0][0]
            eff_end = segments[-1][1]
        elif parallel == "row":
            new_w, new_b = tp_slicer.TPWeightSlicer.slice_fused_row(orig_w, orig_b, segments=segments, rank=ctx.rank)
            eff_start = segments[0][0]
            eff_end = segments[-1][1]
        else:
            raise ValueError(f"Unknown parallel mode: {parallel!r}")
    else:
        assert start is not None and end is not None
        axis = 0 if parallel == "col" else 1
        new_w = tp_slicer.TPWeightSlicer.slice_weight(orig_w, axis=axis, start=int(start), end=int(end))
        new_b = tp_slicer.TPWeightSlicer.slice_bias(
            orig_b, parallel=parallel, start=int(start), end=int(end), rank=ctx.rank
        )
        eff_start = int(start)
        eff_end = int(end)

    new_out, new_in = int(new_w.shape[0]), int(new_w.shape[1])
    shell = _clone_linear_shell(orig_linear, in_features=new_in, out_features=new_out)

    # Apply LoRA patches targeting weight via TPPatchSlicer.
    w_key, w_patches = _lookup_key_entries(ctx.patches, _key_candidates(ctx, rel_path, "weight"))
    if w_patches:
        sliced_w_patches: list[Any] = []
        for entry in w_patches:
            res = tp_slicer.TPPatchSlicer.slice_lora_patch(
                entry,
                parallel=parallel,
                start=eff_start,
                end=eff_end,
                rank=ctx.rank,
                fused_segments=segments,
                base_weight=orig_w,
            )
            if res is None:
                continue
            if isinstance(res, list):
                sliced_w_patches.extend(res)
            else:
                sliced_w_patches.append(res)
        if sliced_w_patches:
            new_w = _apply_patches_to_sliced_tensor(new_w, sliced_w_patches, w_key or f"{rel_path}.weight", shell)

    # Apply LoRA patches targeting bias (Col sliced; Row rank 0 only).
    if new_b is not None:
        b_key, b_patches = _lookup_key_entries(ctx.patches, _key_candidates(ctx, rel_path, "bias"))
        if b_patches:
            sliced_b_patches: list[Any] = []
            for entry in b_patches:
                res = tp_slicer.TPPatchSlicer.slice_lora_patch(
                    entry,
                    parallel=parallel,
                    start=eff_start,
                    end=eff_end,
                    rank=ctx.rank,
                    fused_segments=segments,
                    base_weight=orig_b,
                )
                if res is None:
                    continue
                if isinstance(res, list):
                    sliced_b_patches.extend(res)
                else:
                    sliced_b_patches.append(res)
            if sliced_b_patches:
                new_b = _apply_patches_to_sliced_tensor(new_b, sliced_b_patches, b_key or f"{rel_path}.bias", shell)

    shell.register_parameter("weight", nn.Parameter(new_w, requires_grad=False))
    if new_b is not None:
        shell.register_parameter("bias", nn.Parameter(new_b, requires_grad=False))
    else:
        shell.register_parameter("bias", None)

    # Copy any auxiliary quantized-linear parameters (input_scale, AWQ pre_quant_scale).
    for pname, pval in orig_linear._parameters.items():
        if pname in ("weight", "bias") or pval is None:
            continue
        if pname == "pre_quant_scale" and parallel == "row" and pval.ndim == 1:
            if segments is not None:
                p_sliced = torch.cat([pval.data[s:e] for s, e in segments], dim=0).contiguous()
            else:
                p_sliced = pval.data[eff_start:eff_end].contiguous()
            shell.register_parameter(pname, nn.Parameter(p_sliced, requires_grad=False))
        else:
            shell.register_parameter(pname, nn.Parameter(_clone_tensor_safe(pval), requires_grad=False))
    for bname, bval in orig_linear._buffers.items():
        if bval is not None:
            shell.register_buffer(bname, _clone_tensor_safe(bval))

    # Slice SDNQ Tier 1 side-channel LoRA entries if attached to this layer.
    _sc_key, raw_sc = _lookup_key_entries(ctx.sdnq_sidechannel, _key_candidates(ctx, rel_path, "weight"))
    sc_entries = _slice_sdnq_entries(
        raw_sc,
        parallel=parallel,
        start=start,
        end=end,
        segments=segments,
    )

    if parallel == "col":
        return ColumnParallelLinear(
            shell,
            group_id=ctx.group_id,
            rank=ctx.rank,
            world_size=ctx.world_size,
            slice_start=eff_start,
            slice_end=eff_end,
            fused_segments=segments,
            sdnq_sidechannel=sc_entries,
        )
    return RowParallelLinear(
        shell,
        group_id=ctx.group_id,
        rank=ctx.rank,
        world_size=ctx.world_size,
        slice_start=eff_start,
        slice_end=eff_end,
        fused_segments=segments,
        skip_all_reduce=skip_all_reduce,
        residual_is_partial=residual_is_partial,
        sdnq_sidechannel=sc_entries,
    )


def _slice_sharded_rmsnorm(
    orig_norm: nn.Module,
    rel_path: str,
    ctx: _ShardBuildCtx,
    *,
    full_dim: int,
    start: int,
    end: int,
) -> nn.Module:
    if isinstance(orig_norm, nn.Identity):
        return orig_norm
    ctx.sharded_mod_paths.add(rel_path)
    orig_w = getattr(orig_norm, "weight", None)
    sliced_w = orig_w.data[start:end].contiguous() if orig_w is not None else None
    eps = getattr(orig_norm, "eps", 1e-6)
    add = bool(getattr(orig_norm, "add", False))
    return TPShardedRMSNorm(
        full_dim=full_dim,
        weight=sliced_w,
        eps=eps,
        group_id=ctx.group_id,
        rank=ctx.rank,
        add=add,
    )


def _slice_depthwise_conv1d(
    orig_conv: nn.Module,
    rel_path: str,
    ctx: _ShardBuildCtx,
    *,
    segments: list[tuple[int, int]],
) -> nn.Module:
    """Slice a depthwise Conv1d (weight ``[C, 1, K]``, ``groups == C``) along channel segments."""
    ctx.sharded_mod_paths.add(rel_path)
    orig_w = orig_conv.weight
    orig_b = getattr(orig_conv, "bias", None)
    new_w = torch.cat([orig_w.data[s:e] for s, e in segments], dim=0).contiguous()
    new_b = torch.cat([orig_b.data[s:e] for s, e in segments], dim=0).contiguous() if orig_b is not None else None
    new_c = int(new_w.shape[0])

    shell = copy.copy(orig_conv)
    shell._parameters = collections.OrderedDict()
    shell._buffers = collections.OrderedDict()
    shell._modules = collections.OrderedDict()
    shell.in_channels = new_c
    shell.out_channels = new_c
    shell.groups = new_c
    if hasattr(shell, "weight_function"):
        shell.weight_function = []
    if hasattr(shell, "bias_function"):
        shell.bias_function = []
    shell.register_parameter("weight", nn.Parameter(new_w, requires_grad=False))
    if new_b is not None:
        shell.register_parameter("bias", nn.Parameter(new_b, requires_grad=False))
    else:
        shell.register_parameter("bias", None)
    return shell


def _apply_replicated_patches(shard: nn.Module, ctx: _ShardBuildCtx) -> None:
    """Apply LoRA patches targeting non-sharded (replicated) modules on a cloned parameter."""
    if not ctx.patches:
        return
    for mod_name, mod in shard.named_modules():
        if mod_name in ctx.sharded_mod_paths or isinstance(mod, (_TPParallelLinearBase, TPShardedRMSNorm)):
            continue
        if any(mod_name.startswith(p + ".") for p in ctx.sharded_mod_paths):
            continue
        for param_name in ("weight", "bias"):
            p = mod._parameters.get(param_name)
            if p is None:
                continue
            k, entries = _lookup_key_entries(ctx.patches, _key_candidates(ctx, mod_name, param_name))
            if not entries:
                continue
            cloned_p = _clone_tensor_safe(p)
            patched = _apply_patches_to_sliced_tensor(cloned_p, entries, k or f"{mod_name}.{param_name}", mod)
            mod.register_parameter(param_name, nn.Parameter(patched, requires_grad=False))


def _isolate_and_move_shard(
    shard: nn.Module,
    target_device: torch.device,
    orig_tensor_ids: set[int],
    *,
    move_to_target: bool = True,
) -> None:
    """Ensure no parameter/buffer aliases *orig_model* and optionally move to *target_device*."""
    can_move = move_to_target and _can_move_to_device(target_device)
    for mod in shard.modules():
        for pname, p in list(mod._parameters.items()):
            if p is None:
                continue
            aliased = id(p) in orig_tensor_ids
            if can_move:
                moved = _move_tensor_safe(p, target_device, force_clone_same_dev=aliased)
            elif aliased:
                moved = _clone_tensor_safe(p)
            else:
                continue
            if moved is not p:
                mod.register_parameter(pname, nn.Parameter(moved, requires_grad=False))
        for bname, b in list(mod._buffers.items()):
            if b is None:
                continue
            aliased = id(b) in orig_tensor_ids
            if can_move:
                moved = _move_tensor_safe(b, target_device, force_clone_same_dev=aliased)
            elif aliased:
                moved = _clone_tensor_safe(b)
            else:
                continue
            if moved is not b:
                mod._buffers[bname] = moved
        if isinstance(mod, _TPParallelLinearBase) and mod.sdnq_sidechannel and can_move:
            moved_sc = []
            for up, down, scale in mod.sdnq_sidechannel:
                moved_sc.append((_move_tensor_safe(up, target_device), _move_tensor_safe(down, target_device), scale))
            mod.sdnq_sidechannel = moved_sc


# ---------------------------------------------------------------------------
# 4. Diffusion Family Sharding Specs (9 Families)
# ---------------------------------------------------------------------------


def _shard_moss_rank(
    shard: nn.Module,
    part: tp_slicer.TPPartition,
    ctx: _ShardBuildCtx,
) -> None:
    r = ctx.rank
    h0, h1 = part.head_ranges[r]
    H_r = h1 - h0
    d_h = part.head_dim
    d0, d1 = h0 * d_h, h1 * d_h
    full_dim = sum(part.head_splits) * d_h
    f0, f1 = part.ffn_ranges[r]
    full_ffn = sum(part.ffn_splits)
    local_dim = d1 - d0

    for i, block in enumerate(shard.layers):
        bpath = f"layers.{i}"
        block.num_heads = H_r
        if block.fused_qkv:
            qkv_segs = [(d0, d1), (full_dim + d0, full_dim + d1), (2 * full_dim + d0, 2 * full_dim + d1)]
            block.proj["qkv"] = _slice_linear_module(
                block.proj["qkv"], f"{bpath}.proj.qkv", ctx, parallel="col", segments=qkv_segs
            )
        else:
            for name in ("q", "k", "v"):
                block.proj[name] = _slice_linear_module(
                    block.proj[name], f"{bpath}.proj.{name}", ctx, parallel="col", start=d0, end=d1
                )
        block.proj["o"] = _slice_linear_module(
            block.proj["o"], f"{bpath}.proj.o", ctx, parallel="row", start=d0, end=d1
        )
        ug_segs = [(f0, f1), (full_ffn + f0, full_ffn + f1)]
        block.proj["ffn_up_gate"] = _slice_linear_module(
            block.proj["ffn_up_gate"], f"{bpath}.proj.ffn_up_gate", ctx, parallel="col", segments=ug_segs
        )
        block.proj["ffn_down"] = _slice_linear_module(
            block.proj["ffn_down"], f"{bpath}.proj.ffn_down", ctx, parallel="row", start=f0, end=f1
        )

    # Shard TextEmbedder blocks when they match the main geometry.
    te = getattr(shard, "text_embedder", None)
    if te is not None and hasattr(te, "blocks"):
        for i, tb in enumerate(te.blocks):
            if getattr(tb, "num_heads", None) == sum(part.head_splits) and tb.ffn_down.in_features == full_ffn:
                tpath = f"text_embedder.blocks.{i}"
                tb.num_heads = H_r
                qkv_segs = [(d0, d1), (full_dim + d0, full_dim + d1), (2 * full_dim + d0, 2 * full_dim + d1)]
                tb.qkv = _slice_linear_module(tb.qkv, f"{tpath}.qkv", ctx, parallel="col", segments=qkv_segs)
                tb.proj = _slice_linear_module(tb.proj, f"{tpath}.proj", ctx, parallel="row", start=d0, end=d1)
                tb.ffn_gate = _slice_linear_module(tb.ffn_gate, f"{tpath}.ffn_gate", ctx, parallel="col", start=f0, end=f1)
                tb.ffn_up = _slice_linear_module(tb.ffn_up, f"{tpath}.ffn_up", ctx, parallel="col", start=f0, end=f1)
                tb.ffn_down = _slice_linear_module(tb.ffn_down, f"{tpath}.ffn_down", ctx, parallel="row", start=f0, end=f1)

    # Patch preprocess_refs on this rank shard so kv allocates local_dim (H_r * head_dim).
    from comfy.ldm.flux.layers import timestep_embedding as _flux_te

    def _tp_preprocess_refs(self_m, refs, transformer_options={}):
        batch = max(ref.shape[0] for ref in refs)
        x = torch.cat(
            [self_m.video_embedder(comfy.utils.repeat_to_batch_size(ref, batch).flatten(2).transpose(1, 2)) for ref in refs],
            dim=1,
        )
        pe = self_m.rope(0, 0, 0, x.device, transformer_options, [ref.shape[-2:] for ref in refs])
        vec = self_m.time_embedding(_flux_te(torch.zeros(1, device=x.device), 256).to(x.dtype))
        mod = self_m.shared_block_modulation(vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
        kv = x.new_empty((x.shape[0], len(self_m.layers), 2, x.shape[1], local_dim))
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(self_m.layers), x.device, transformer_options)
        for idx, blk in enumerate(self_m.layers):
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, blk, x.dtype)
            x = blk(x, mod, pe, transformer_options, kv_out=kv[:, idx])
        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, None)
        return kv

    shard.preprocess_refs = types.MethodType(_tp_preprocess_refs, shard)


def _patch_flux_double_block_forward(block: nn.Module, group_id: int, rank: int) -> None:
    """Coalesce Flux DoubleStreamBlock img+txt output projections (AR #1) and MLPs (AR #2) -> 2 AR/block."""
    from comfy.ldm.flux.layers import (
        CHUNK_TOKENS,
        add_modulated,
        chunk_tokens,
        modulated_norm,
    )
    from comfy.ldm.flux.math import attention as flux_attention
    from comfy.ldm.modules.attention import AttentionTensorContainer

    def _tp_double_forward(
        self_b,
        img: torch.Tensor,
        txt: torch.Tensor,
        vec: Any,
        pe: torch.Tensor,
        attn_mask=None,
        modulation_dims_img=None,
        modulation_dims_txt=None,
        transformer_options={},
    ):
        if self_b.modulation:
            img_mod1, img_mod2 = self_b.img_mod(vec)
            txt_mod1, txt_mod2 = self_b.txt_mod(vec)
        else:
            (img_mod1, img_mod2), (txt_mod1, txt_mod2) = vec

        transformer_patches = transformer_options.get("patches", {})
        extra_options = transformer_options.copy()

        chunked = chunk_tokens(img, transformer_options, modulation_dims_img)
        if chunked and "attn1_patch" not in transformer_patches:
            n_txt = txt.shape[1]
            qkv = img.new_empty((img.shape[0], n_txt + img.shape[1], 3 * self_b.hidden_size))
            qkv[:, :n_txt] = self_b.txt_attn.qkv(
                modulated_norm(txt, self_b.txt_norm1, txt_mod1.scale, txt_mod1.shift, modulation_dims_txt)
            )
            for s in range(0, img.shape[1], CHUNK_TOKENS):
                qkv[:, n_txt + s : n_txt + s + CHUNK_TOKENS] = self_b.img_attn.qkv(
                    modulated_norm(img[:, s : s + CHUNK_TOKENS], self_b.img_norm1, img_mod1.scale, img_mod1.shift)
                )
            q, k, v = qkv.view(qkv.shape[0], qkv.shape[1], 3, self_b.num_heads, -1).permute(2, 0, 3, 1, 4)
            del qkv
            self_b.txt_attn.norm.norm_rope_(q[:, :, :n_txt], k[:, :, :n_txt], pe[:, :, :n_txt])
            self_b.img_attn.norm.norm_rope_(q[:, :, n_txt:], k[:, :, n_txt:], pe[:, :, n_txt:])
            pe = None
        else:
            img_modulated = modulated_norm(img, self_b.img_norm1, img_mod1.scale, img_mod1.shift, modulation_dims_img)
            img_qkv = self_b.img_attn.qkv(img_modulated)
            del img_modulated
            img_q, img_k, img_v = img_qkv.view(img_qkv.shape[0], img_qkv.shape[1], 3, self_b.num_heads, -1).permute(2, 0, 3, 1, 4)
            del img_qkv
            img_q, img_k = self_b.img_attn.norm(img_q, img_k, img_v)

            txt_modulated = modulated_norm(txt, self_b.txt_norm1, txt_mod1.scale, txt_mod1.shift, modulation_dims_txt)
            txt_qkv = self_b.txt_attn.qkv(txt_modulated)
            del txt_modulated
            txt_q, txt_k, txt_v = txt_qkv.view(txt_qkv.shape[0], txt_qkv.shape[1], 3, self_b.num_heads, -1).permute(2, 0, 3, 1, 4)
            del txt_qkv
            txt_q, txt_k = self_b.txt_attn.norm(txt_q, txt_k, txt_v)

            q = torch.cat((txt_q, img_q), dim=2)
            del txt_q, img_q
            k = torch.cat((txt_k, img_k), dim=2)
            del txt_k, img_k
            v = torch.cat((txt_v, img_v), dim=2)
            del txt_v, img_v

        extra_options["img_slice"] = [txt.shape[1], q.shape[2]]
        if "attn1_patch" in transformer_patches:
            for p_fn in transformer_patches["attn1_patch"]:
                out = p_fn(q, k, v, pe=pe, attn_mask=attn_mask, extra_options=extra_options)
                q, k, v, pe, attn_mask = out.get("q", q), out.get("k", k), out.get("v", v), out.get("pe", pe), out.get("attn_mask", attn_mask)

        q, k, v = AttentionTensorContainer(q), AttentionTensorContainer(k), AttentionTensorContainer(v)
        attn = flux_attention(q, k, v, pe=pe, mask=attn_mask, transformer_options=transformer_options, preferred_attention=self_b.comfy_attention)
        del q, k, v

        if "attn1_output_patch" in transformer_patches:
            for p_fn in transformer_patches["attn1_output_patch"]:
                attn = p_fn(attn, extra_options)

        n_txt = txt.shape[1]
        txt_attn, img_attn = attn[:, :n_txt], attn[:, n_txt:]

        # AR #1: coalesce img_attn.proj and txt_attn.proj (both skip_all_reduce=True).
        img_proj = self_b.img_attn.proj(img_attn)
        txt_proj = self_b.txt_attn.proj(txt_attn)
        del img_attn, txt_attn
        proj_cat = tp_comm.tp_all_reduce(torch.cat((txt_proj, img_proj), dim=1), group_id, rank)
        txt_proj, img_proj = proj_cat[:, :n_txt], proj_cat[:, n_txt:]

        img = add_modulated(img, img_proj, img_mod1.gate, modulation_dims_img)
        txt = add_modulated(txt, txt_proj, txt_mod1.gate, modulation_dims_txt)
        del img_proj, txt_proj, proj_cat

        # AR #2: coalesce img_mlp and txt_mlp (both down-projections skip_all_reduce=True).
        img_mlp_in = modulated_norm(img, self_b.img_norm2, img_mod2.scale, img_mod2.shift, modulation_dims_img)
        if chunked:
            img_mlp_out = img.new_empty(img.shape)
            for s in range(0, img.shape[1], CHUNK_TOKENS):
                img_mlp_out[:, s : s + CHUNK_TOKENS] = self_b.img_mlp(img_mlp_in[:, s : s + CHUNK_TOKENS])
        else:
            img_mlp_out = self_b.img_mlp(img_mlp_in)
        del img_mlp_in
        txt_mlp_out = self_b.txt_mlp(
            modulated_norm(txt, self_b.txt_norm2, txt_mod2.scale, txt_mod2.shift, modulation_dims_txt)
        )
        mlp_cat = tp_comm.tp_all_reduce(torch.cat((txt_mlp_out, img_mlp_out), dim=1), group_id, rank)
        txt_mlp_out, img_mlp_out = mlp_cat[:, :n_txt], mlp_cat[:, n_txt:]

        img = add_modulated(img, img_mlp_out, img_mod2.gate, modulation_dims_img)
        txt = add_modulated(txt, txt_mlp_out, txt_mod2.gate, modulation_dims_txt)

        if txt.dtype == torch.float16:
            txt = torch.nan_to_num(txt, nan=0.0, posinf=65504, neginf=-65504)
        return img, txt

    block.forward = types.MethodType(_tp_double_forward, block)


def _patch_flux_single_block_chunked_safe(block: nn.Module) -> None:
    """Fix chunked output buffer width on Flux SingleStreamBlock (attn is D_r, linear2 outputs full D)."""
    orig_forward = type(block).forward

    def _tp_single_forward(self_b, x, vec, pe, attn_mask=None, modulation_dims=None, transformer_options={}):
        if transformer_options.get("chunk_tokens"):
            # Run without in-place overwrite into narrow attn buffer.
            safe_topts = dict(transformer_options)
            safe_topts["chunk_tokens"] = False
            return orig_forward(self_b, x, vec, pe, attn_mask=attn_mask, modulation_dims=modulation_dims, transformer_options=safe_topts)
        return orig_forward(self_b, x, vec, pe, attn_mask=attn_mask, modulation_dims=modulation_dims, transformer_options=transformer_options)

    block.forward = types.MethodType(_tp_single_forward, block)


def _shard_flux_mlp(mlp: nn.Module, path: str, ctx: _ShardBuildCtx, f0: int, f1: int, full_ffn: int, *, skip_ar: bool) -> None:
    if hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj") and hasattr(mlp, "down_proj"):
        # YakMLP
        mlp.intermediate_size = f1 - f0
        mlp.gate_proj = _slice_linear_module(mlp.gate_proj, f"{path}.gate_proj", ctx, parallel="col", start=f0, end=f1)
        mlp.up_proj = _slice_linear_module(mlp.up_proj, f"{path}.up_proj", ctx, parallel="col", start=f0, end=f1)
        mlp.down_proj = _slice_linear_module(
            mlp.down_proj, f"{path}.down_proj", ctx, parallel="row", start=f0, end=f1, skip_all_reduce=skip_ar
        )
    else:
        # nn.Sequential([Linear, Act, Linear]) — handles GELU and Flux.2 mlp_silu_act (2*F).
        lin0 = mlp[0]
        if lin0.out_features == 2 * full_ffn:
            segs = [(f0, f1), (full_ffn + f0, full_ffn + f1)]
            mlp[0] = _slice_linear_module(lin0, f"{path}.0", ctx, parallel="col", segments=segs)
        else:
            mlp[0] = _slice_linear_module(lin0, f"{path}.0", ctx, parallel="col", start=f0, end=f1)
        mlp[2] = _slice_linear_module(
            mlp[2], f"{path}.2", ctx, parallel="row", start=f0, end=f1, skip_all_reduce=skip_ar
        )


def _shard_flux_rank(
    shard: nn.Module,
    part: tp_slicer.TPPartition,
    ctx: _ShardBuildCtx,
) -> None:
    r = ctx.rank
    h0, h1 = part.head_ranges[r]
    H_r = h1 - h0
    d_h = part.head_dim
    d0, d1 = h0 * d_h, h1 * d_h
    D_r = d1 - d0
    full_dim = sum(part.head_splits) * d_h
    f0, f1 = part.ffn_ranges[r]
    F_r = f1 - f0
    full_ffn = sum(part.ffn_splits)

    qkv_segs = [(d0, d1), (full_dim + d0, full_dim + d1), (2 * full_dim + d0, 2 * full_dim + d1)]

    for i, block in enumerate(shard.double_blocks):
        bpath = f"double_blocks.{i}"
        block.num_heads = H_r
        block.hidden_size = D_r
        block.img_attn.num_heads = H_r
        block.txt_attn.num_heads = H_r

        block.img_attn.qkv = _slice_linear_module(
            block.img_attn.qkv, f"{bpath}.img_attn.qkv", ctx, parallel="col", segments=qkv_segs
        )
        block.txt_attn.qkv = _slice_linear_module(
            block.txt_attn.qkv, f"{bpath}.txt_attn.qkv", ctx, parallel="col", segments=qkv_segs
        )
        block.img_attn.proj = _slice_linear_module(
            block.img_attn.proj, f"{bpath}.img_attn.proj", ctx, parallel="row", start=d0, end=d1, skip_all_reduce=True
        )
        block.txt_attn.proj = _slice_linear_module(
            block.txt_attn.proj, f"{bpath}.txt_attn.proj", ctx, parallel="row", start=d0, end=d1, skip_all_reduce=True
        )
        _shard_flux_mlp(block.img_mlp, f"{bpath}.img_mlp", ctx, f0, f1, full_ffn, skip_ar=True)
        _shard_flux_mlp(block.txt_mlp, f"{bpath}.txt_mlp", ctx, f0, f1, full_ffn, skip_ar=True)
        _patch_flux_double_block_forward(block, ctx.group_id, r)

    for i, block in enumerate(shard.single_blocks):
        bpath = f"single_blocks.{i}"
        full_mlp_first = int(block.mlp_hidden_dim_first)
        mlp_mult = max(1, full_mlp_first // full_ffn)
        block.num_heads = H_r
        block.hidden_size = D_r
        block.hidden_dim = D_r
        block.mlp_hidden_dim = F_r
        block.mlp_hidden_dim_first = F_r * mlp_mult

        mlp_segs = [(3 * full_dim + m * full_ffn + f0, 3 * full_dim + m * full_ffn + f1) for m in range(mlp_mult)]
        lin1_segs = qkv_segs + mlp_segs
        lin2_segs = [(d0, d1), (full_dim + f0, full_dim + f1)]

        block.linear1 = _slice_linear_module(
            block.linear1, f"{bpath}.linear1", ctx, parallel="col", segments=lin1_segs
        )
        block.linear2 = _slice_linear_module(
            block.linear2, f"{bpath}.linear2", ctx, parallel="row", segments=lin2_segs, skip_all_reduce=False
        )
        _patch_flux_single_block_chunked_safe(block)


def _shard_flux3_block(
    block: nn.Module,
    bpath: str,
    part: tp_slicer.TPPartition,
    ctx: _ShardBuildCtx,
) -> None:
    r = ctx.rank
    h0, h1 = part.head_ranges[r]
    H_r = h1 - h0
    d_h = part.head_dim
    d0, d1 = h0 * d_h, h1 * d_h
    full_dim = sum(part.head_splits) * d_h
    f0, f1 = part.ffn_ranges[r]
    full_ffn = sum(part.ffn_splits)

    block.num_heads = H_r
    if getattr(block, "fused_qkv", False):
        qkv_segs = [(d0, d1), (full_dim + d0, full_dim + d1), (2 * full_dim + d0, 2 * full_dim + d1)]
        block.qkv = _slice_linear_module(block.qkv, f"{bpath}.qkv", ctx, parallel="col", segments=qkv_segs)
    else:
        block.q_proj = _slice_linear_module(block.q_proj, f"{bpath}.q_proj", ctx, parallel="col", start=d0, end=d1)
        block.k_proj = _slice_linear_module(block.k_proj, f"{bpath}.k_proj", ctx, parallel="col", start=d0, end=d1)
        block.v_proj = _slice_linear_module(block.v_proj, f"{bpath}.v_proj", ctx, parallel="col", start=d0, end=d1)

    mlp_segs = [(f0, f1), (full_ffn + f0, full_ffn + f1)]
    block.mlp_in = _slice_linear_module(block.mlp_in, f"{bpath}.mlp_in", ctx, parallel="col", segments=mlp_segs)
    # Parallel attn_out + mlp_out combined locally before ONE all-reduce -> 1 AR per Flux3 block!
    block.attn_out = _slice_linear_module(
        block.attn_out, f"{bpath}.attn_out", ctx, parallel="row", start=d0, end=d1, skip_all_reduce=True
    )
    block.mlp_out = _slice_linear_module(
        block.mlp_out,
        f"{bpath}.mlp_out",
        ctx,
        parallel="row",
        start=f0,
        end=f1,
        skip_all_reduce=False,
        residual_is_partial=True,
    )


def _shard_flux3_rank(
    shard: nn.Module,
    part: tp_slicer.TPPartition,
    ctx: _ShardBuildCtx,
) -> None:
    if hasattr(shard, "content_mode_blocks"):
        for mode, blks in shard.content_mode_blocks.items():
            for i, blk in enumerate(blks):
                _shard_flux3_block(blk, f"content_mode_blocks.{mode}.{i}", part, ctx)
    if hasattr(shard, "txt_mode_blocks"):
        for i, blk in enumerate(shard.txt_mode_blocks):
            _shard_flux3_block(blk, f"txt_mode_blocks.{i}", part, ctx)
    for i, blk in enumerate(shard.single_blocks):
        _shard_flux3_block(blk, f"single_blocks.{i}", part, ctx)


def _patch_qwen_image_block_forward(block: nn.Module, group_id: int, rank: int) -> None:
    """Coalesce QwenImage attention output (AR #1) and img+txt MLP (AR #2) -> 2 AR/block."""
    orig_attn_fwd = type(block.attn).forward

    def _tp_attn_forward(self_a, hidden_states, encoder_hidden_states=None, *args, **kwargs):
        img_out, txt_out = orig_attn_fwd(self_a, hidden_states, encoder_hidden_states, *args, **kwargs)
        n_img = img_out.shape[1]
        cat = tp_comm.tp_all_reduce(torch.cat((img_out, txt_out), dim=1), group_id, rank)
        return cat[:, :n_img], cat[:, n_img:]

    block.attn.forward = types.MethodType(_tp_attn_forward, block.attn)

    def _tp_block_forward(
        self_b,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_mask: torch.Tensor,
        temb: torch.Tensor,
        image_rotary_emb=None,
        timestep_zero_index=None,
        transformer_options={},
    ):
        img_mod_params = self_b.img_mod(temb)
        if timestep_zero_index is not None:
            temb = temb.chunk(2, dim=0)[0]
        txt_mod_params = self_b.txt_mod(temb)
        img_mod1, img_mod2 = img_mod_params.chunk(2, dim=-1)
        txt_mod1, txt_mod2 = txt_mod_params.chunk(2, dim=-1)

        img_modulated, img_gate1 = self_b._modulate(self_b.img_norm1(hidden_states), img_mod1, timestep_zero_index)
        del img_mod1
        txt_modulated, txt_gate1 = self_b._modulate(self_b.txt_norm1(encoder_hidden_states), txt_mod1)
        del txt_mod1

        # AR #1 occurs inside _tp_attn_forward (coalesced img+txt).
        img_attn_output, txt_attn_output = self_b.attn(
            hidden_states=img_modulated,
            encoder_hidden_states=txt_modulated,
            encoder_hidden_states_mask=encoder_hidden_states_mask,
            image_rotary_emb=image_rotary_emb,
            transformer_options=transformer_options,
        )
        del img_modulated, txt_modulated

        hidden_states = self_b._apply_gate(img_attn_output, hidden_states, img_gate1, timestep_zero_index)
        encoder_hidden_states = encoder_hidden_states + txt_gate1 * txt_attn_output
        del img_attn_output, txt_attn_output, img_gate1, txt_gate1

        # AR #2: coalesce img_mlp and txt_mlp (both skip_all_reduce=True).
        img_modulated2, img_gate2 = self_b._modulate(self_b.img_norm2(hidden_states), img_mod2, timestep_zero_index)
        txt_modulated2, txt_gate2 = self_b._modulate(self_b.txt_norm2(encoder_hidden_states), txt_mod2)
        img_mlp_out = self_b.img_mlp(img_modulated2)
        txt_mlp_out = self_b.txt_mlp(txt_modulated2)
        n_img = img_mlp_out.shape[1]
        mlp_cat = tp_comm.tp_all_reduce(torch.cat((img_mlp_out, txt_mlp_out), dim=1), group_id, rank)
        img_mlp_out, txt_mlp_out = mlp_cat[:, :n_img], mlp_cat[:, n_img:]

        hidden_states = self_b._apply_gate(img_mlp_out, hidden_states, img_gate2, timestep_zero_index)
        encoder_hidden_states = torch.addcmul(encoder_hidden_states, txt_gate2, txt_mlp_out)
        return encoder_hidden_states, hidden_states

    block.forward = types.MethodType(_tp_block_forward, block)


def _shard_qwen_image_rank(
    shard: nn.Module,
    part: tp_slicer.TPPartition,
    ctx: _ShardBuildCtx,
) -> None:
    r = ctx.rank
    h0, h1 = part.head_ranges[r]
    H_r = h1 - h0
    d_h = part.head_dim
    d0, d1 = h0 * d_h, h1 * d_h
    D_r = d1 - d0
    f0, f1 = part.ffn_ranges[r]

    for i, block in enumerate(shard.transformer_blocks):
        bpath = f"transformer_blocks.{i}"
        attn = block.attn
        attn.heads = H_r
        attn.inner_dim = D_r
        attn.inner_kv_dim = D_r
        for proj_name in ("to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj"):
            setattr(
                attn,
                proj_name,
                _slice_linear_module(getattr(attn, proj_name), f"{bpath}.attn.{proj_name}", ctx, parallel="col", start=d0, end=d1),
            )
        attn.to_out[0] = _slice_linear_module(
            attn.to_out[0], f"{bpath}.attn.to_out.0", ctx, parallel="row", start=d0, end=d1, skip_all_reduce=True
        )
        attn.to_add_out = _slice_linear_module(
            attn.to_add_out, f"{bpath}.attn.to_add_out", ctx, parallel="row", start=d0, end=d1, skip_all_reduce=True
        )
        for mlp_name in ("img_mlp", "txt_mlp"):
            mlp = getattr(block, mlp_name)
            mlp.net[0].proj = _slice_linear_module(
                mlp.net[0].proj, f"{bpath}.{mlp_name}.net.0.proj", ctx, parallel="col", start=f0, end=f1
            )
            mlp.net[2] = _slice_linear_module(
                mlp.net[2], f"{bpath}.{mlp_name}.net.2", ctx, parallel="row", start=f0, end=f1, skip_all_reduce=True
            )
        _patch_qwen_image_block_forward(block, ctx.group_id, r)


def _shard_qwen_image21_rank(
    shard: nn.Module,
    part: tp_slicer.TPPartition,
    ctx: _ShardBuildCtx,
) -> None:
    r = ctx.rank
    h0, h1 = part.head_ranges[r]
    H_r = h1 - h0
    d_h = part.head_dim
    d0, d1 = h0 * d_h, h1 * d_h
    f0, f1 = part.ffn_ranges[r]
    full_ffn = sum(part.ffn_splits)

    for i, block in enumerate(shard.transformer_blocks):
        bpath = f"transformer_blocks.{i}"
        attn = block.attn
        attn.heads = H_r
        for proj_name in ("to_q", "to_k", "to_v"):
            setattr(
                attn,
                proj_name,
                _slice_linear_module(getattr(attn, proj_name), f"{bpath}.attn.{proj_name}", ctx, parallel="col", start=d0, end=d1),
            )
        attn.to_out[0] = _slice_linear_module(
            attn.to_out[0], f"{bpath}.attn.to_out.0", ctx, parallel="row", start=d0, end=d1, skip_all_reduce=False
        )

        mlp = block.img_mlp
        if getattr(mlp, "fused", False):
            gu_segs = [(f0, f1), (full_ffn + f0, full_ffn + f1)]
            mlp.gate_up = _slice_linear_module(mlp.gate_up, f"{bpath}.img_mlp.gate_up", ctx, parallel="col", segments=gu_segs)
        else:
            mlp.proj = _slice_linear_module(mlp.proj, f"{bpath}.img_mlp.proj", ctx, parallel="col", start=f0, end=f1)
            mlp.gate_layer = _slice_linear_module(
                mlp.gate_layer, f"{bpath}.img_mlp.gate_layer", ctx, parallel="col", start=f0, end=f1
            )
        mlp.out = _slice_linear_module(mlp.out, f"{bpath}.img_mlp.out", ctx, parallel="row", start=f0, end=f1, skip_all_reduce=False)


def _shard_krea2_rank(
    shard: nn.Module,
    part: tp_slicer.TPPartition,
    ctx: _ShardBuildCtx,
) -> None:
    r = ctx.rank
    h0, h1 = part.head_ranges[r]
    H_r = h1 - h0
    kv0, kv1 = part.kv_ranges[r]
    KV_r = kv1 - kv0
    d_h = part.head_dim
    d0, d1 = h0 * d_h, h1 * d_h
    kd0, kd1 = kv0 * d_h, kv1 * d_h
    f0, f1 = part.ffn_ranges[r]

    for i, block in enumerate(shard.blocks):
        bpath = f"blocks.{i}"
        attn = block.attn
        attn.heads = H_r
        attn.kvheads = KV_r
        attn.wq = _slice_linear_module(attn.wq, f"{bpath}.attn.wq", ctx, parallel="col", start=d0, end=d1)
        attn.wk = _slice_linear_module(attn.wk, f"{bpath}.attn.wk", ctx, parallel="col", start=kd0, end=kd1)
        attn.wv = _slice_linear_module(attn.wv, f"{bpath}.attn.wv", ctx, parallel="col", start=kd0, end=kd1)
        # CRITICAL: Krea 2 per-head output gate matches wq's exact [h0*d_h : h1*d_h] slice!
        attn.gate = _slice_linear_module(attn.gate, f"{bpath}.attn.gate", ctx, parallel="col", start=d0, end=d1)
        attn.wo = _slice_linear_module(attn.wo, f"{bpath}.attn.wo", ctx, parallel="row", start=d0, end=d1, skip_all_reduce=False)

        mlp = block.mlp
        if hasattr(mlp, "gate") and hasattr(mlp, "up") and hasattr(mlp, "down"):
            mlp.gate = _slice_linear_module(mlp.gate, f"{bpath}.mlp.gate", ctx, parallel="col", start=f0, end=f1)
            mlp.up = _slice_linear_module(mlp.up, f"{bpath}.mlp.up", ctx, parallel="col", start=f0, end=f1)
            mlp.down = _slice_linear_module(mlp.down, f"{bpath}.mlp.down", ctx, parallel="row", start=f0, end=f1, skip_all_reduce=False)
        elif hasattr(mlp, "w1") and hasattr(mlp, "w3") and hasattr(mlp, "w2"):
            mlp.w1 = _slice_linear_module(mlp.w1, f"{bpath}.mlp.w1", ctx, parallel="col", start=f0, end=f1)
            mlp.w3 = _slice_linear_module(mlp.w3, f"{bpath}.mlp.w3", ctx, parallel="col", start=f0, end=f1)
            mlp.w2 = _slice_linear_module(mlp.w2, f"{bpath}.mlp.w2", ctx, parallel="row", start=f0, end=f1, skip_all_reduce=False)


def _shard_anima_rank(
    shard: nn.Module,
    part: tp_slicer.TPPartition,
    ctx: _ShardBuildCtx,
) -> None:
    r = ctx.rank
    h0, h1 = part.head_ranges[r]
    H_r = h1 - h0
    d_h = part.head_dim
    d0, d1 = h0 * d_h, h1 * d_h
    D_r = d1 - d0
    f0, f1 = part.ffn_ranges[r]

    for i, block in enumerate(shard.blocks):
        bpath = f"blocks.{i}"
        for attn_name in ("self_attn", "cross_attn"):
            attn = getattr(block, attn_name)
            attn.n_heads = H_r
            attn._inner_dim = D_r
            attn.q_proj = _slice_linear_module(attn.q_proj, f"{bpath}.{attn_name}.q_proj", ctx, parallel="col", start=d0, end=d1)
            attn.k_proj = _slice_linear_module(attn.k_proj, f"{bpath}.{attn_name}.k_proj", ctx, parallel="col", start=d0, end=d1)
            attn.v_proj = _slice_linear_module(attn.v_proj, f"{bpath}.{attn_name}.v_proj", ctx, parallel="col", start=d0, end=d1)
            attn.output_proj = _slice_linear_module(
                attn.output_proj, f"{bpath}.{attn_name}.output_proj", ctx, parallel="row", start=d0, end=d1, skip_all_reduce=False
            )
        block.mlp.layer1 = _slice_linear_module(block.mlp.layer1, f"{bpath}.mlp.layer1", ctx, parallel="col", start=f0, end=f1)
        block.mlp.layer2 = _slice_linear_module(
            block.mlp.layer2, f"{bpath}.mlp.layer2", ctx, parallel="row", start=f0, end=f1, skip_all_reduce=False
        )


def _patch_wan_attn_forward(attn: nn.Module) -> None:
    """Use coalesced ``tp_sharded_qk_rms_norm`` (1 tiny collective) on Wan self/cross attention."""
    from comfy.ldm.flux.math import apply_rope1
    from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
    from comfy.ldm.wan.model import WanI2VCrossAttention, WanT2VCrossAttention

    if isinstance(attn, WanI2VCrossAttention):
        def _tp_wan_i2v_forward(self_a, x, context, context_img_len, transformer_options={}):
            context_img = context[:, :context_img_len]
            context = context[:, context_img_len:]
            q_raw = self_a.q(x)
            k_raw = self_a.k(context)
            q, k = tp_sharded_qk_rms_norm(q_raw, k_raw, self_a.norm_q, self_a.norm_k)
            k_img = AttentionTensorContainer(self_a.norm_k_img(self_a.k_img(context_img)))
            v_img = AttentionTensorContainer(self_a.v_img(context_img))
            img_x = optimized_attention(
                AttentionTensorContainer(q),
                k_img,
                v_img,
                heads=self_a.num_heads,
                preferred_attention=self_a.comfy_attention,
                transformer_options=transformer_options,
                low_precision_attention=False,
            )
            del k_img, v_img
            x_out = optimized_attention(
                AttentionTensorContainer(q),
                AttentionTensorContainer(k),
                AttentionTensorContainer(self_a.v(context)),
                heads=self_a.num_heads,
                preferred_attention=self_a.comfy_attention,
                transformer_options=transformer_options,
            )
            return self_a.o(x_out + img_x)

        attn.forward = types.MethodType(_tp_wan_i2v_forward, attn)
    elif isinstance(attn, WanT2VCrossAttention):
        def _tp_wan_t2v_forward(self_a, x, context, transformer_options={}, **kwargs):
            q, k = tp_sharded_qk_rms_norm(self_a.q(x), self_a.k(context), self_a.norm_q, self_a.norm_k)
            v = self_a.v(context)
            out = optimized_attention(
                AttentionTensorContainer(q),
                AttentionTensorContainer(k),
                AttentionTensorContainer(v),
                heads=self_a.num_heads,
                preferred_attention=self_a.comfy_attention,
                transformer_options=transformer_options,
            )
            return self_a.o(out)

        attn.forward = types.MethodType(_tp_wan_t2v_forward, attn)
    else:
        def _tp_wan_self_forward(self_a, x, freqs, transformer_options={}):
            patches = transformer_options.get("patches", {})
            b, s, n, d = *x.shape[:2], self_a.num_heads, self_a.head_dim
            q, k = tp_sharded_qk_rms_norm(self_a.q(x), self_a.k(x), self_a.norm_q, self_a.norm_k)
            q = apply_rope1(q.view(b, s, n, d), freqs)
            k = apply_rope1(k.view(b, s, n, d), freqs)
            if patches.get("attn1_patch"):
                q_patch, k_patch = q, k
            out = optimized_attention(
                AttentionTensorContainer(q.view(b, s, n * d)),
                AttentionTensorContainer(k.view(b, s, n * d)),
                AttentionTensorContainer(self_a.v(x).view(b, s, n * d)),
                heads=self_a.num_heads,
                preferred_attention=self_a.comfy_attention,
                transformer_options=transformer_options,
            )
            if "attn1_patch" in patches:
                for p_fn in patches["attn1_patch"]:
                    out = p_fn({"x": out, "q": q_patch, "k": k_patch, "transformer_options": transformer_options})
            return self_a.o(out)

        attn.forward = types.MethodType(_tp_wan_self_forward, attn)


def _shard_wan_block(block: nn.Module, bpath: str, part: tp_slicer.TPPartition, ctx: _ShardBuildCtx) -> None:
    r = ctx.rank
    h0, h1 = part.head_ranges[r]
    H_r = h1 - h0
    d_h = part.head_dim
    d0, d1 = h0 * d_h, h1 * d_h
    D_r = d1 - d0
    full_dim = sum(part.head_splits) * d_h
    f0, f1 = part.ffn_ranges[r]

    block.num_heads = H_r
    for attn_name in ("self_attn", "cross_attn"):
        attn = getattr(block, attn_name)
        attn.num_heads = H_r
        attn.dim = D_r
        attn.q = _slice_linear_module(attn.q, f"{bpath}.{attn_name}.q", ctx, parallel="col", start=d0, end=d1)
        attn.k = _slice_linear_module(attn.k, f"{bpath}.{attn_name}.k", ctx, parallel="col", start=d0, end=d1)
        attn.v = _slice_linear_module(attn.v, f"{bpath}.{attn_name}.v", ctx, parallel="col", start=d0, end=d1)
        attn.o = _slice_linear_module(attn.o, f"{bpath}.{attn_name}.o", ctx, parallel="row", start=d0, end=d1, skip_all_reduce=False)
        attn.norm_q = _slice_sharded_rmsnorm(attn.norm_q, f"{bpath}.{attn_name}.norm_q", ctx, full_dim=full_dim, start=d0, end=d1)
        attn.norm_k = _slice_sharded_rmsnorm(attn.norm_k, f"{bpath}.{attn_name}.norm_k", ctx, full_dim=full_dim, start=d0, end=d1)
        if hasattr(attn, "k_img"):
            attn.k_img = _slice_linear_module(attn.k_img, f"{bpath}.{attn_name}.k_img", ctx, parallel="col", start=d0, end=d1)
            attn.v_img = _slice_linear_module(attn.v_img, f"{bpath}.{attn_name}.v_img", ctx, parallel="col", start=d0, end=d1)
            attn.norm_k_img = _slice_sharded_rmsnorm(
                attn.norm_k_img, f"{bpath}.{attn_name}.norm_k_img", ctx, full_dim=full_dim, start=d0, end=d1
            )
        _patch_wan_attn_forward(attn)

    block.ffn[0] = _slice_linear_module(block.ffn[0], f"{bpath}.ffn.0", ctx, parallel="col", start=f0, end=f1)
    block.ffn[2] = _slice_linear_module(block.ffn[2], f"{bpath}.ffn.2", ctx, parallel="row", start=f0, end=f1, skip_all_reduce=False)


def _shard_wan_rank(
    shard: nn.Module,
    part: tp_slicer.TPPartition,
    ctx: _ShardBuildCtx,
) -> None:
    for i, block in enumerate(shard.blocks):
        _shard_wan_block(block, f"blocks.{i}", part, ctx)
    vace_blocks = getattr(shard, "vace_blocks", None)
    if vace_blocks is not None:
        for i, block in enumerate(vace_blocks):
            _shard_wan_block(block, f"vace_blocks.{i}", part, ctx)


def _slice_ltx_pe(pe: Any, h0: int, h1: int, full_heads: int) -> Any:
    if pe is None:
        return None
    rot_mat, split_pe = pe
    if torch.is_tensor(rot_mat) and rot_mat.ndim >= 3 and rot_mat.shape[2] == full_heads:
        return (rot_mat[:, :, h0:h1], split_pe)
    return pe


def _shard_ltx_cross_attn(
    attn: nn.Module,
    apath: str,
    part: tp_slicer.TPPartition,
    ctx: _ShardBuildCtx,
) -> None:
    from comfy.ldm.lightricks.model import (
        GuideAttentionMask,
        _attention_with_guide_mask,
        apply_rotary_emb,
        apply_rotary_emb_qk,
    )
    from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

    r = ctx.rank
    h0, h1 = part.head_ranges[r]
    H_r = h1 - h0
    full_heads = sum(part.head_splits)
    d_h = int(attn.dim_head)
    d0, d1 = h0 * d_h, h1 * d_h
    full_inner = full_heads * d_h

    attn.heads = H_r
    attn.to_q = _slice_linear_module(attn.to_q, f"{apath}.to_q", ctx, parallel="col", start=d0, end=d1)
    attn.to_k = _slice_linear_module(attn.to_k, f"{apath}.to_k", ctx, parallel="col", start=d0, end=d1)
    attn.to_v = _slice_linear_module(attn.to_v, f"{apath}.to_v", ctx, parallel="col", start=d0, end=d1)
    attn.q_norm = _slice_sharded_rmsnorm(attn.q_norm, f"{apath}.q_norm", ctx, full_dim=full_inner, start=d0, end=d1)
    attn.k_norm = _slice_sharded_rmsnorm(attn.k_norm, f"{apath}.k_norm", ctx, full_dim=full_inner, start=d0, end=d1)
    # CRITICAL: LTXAV per-head gate logits sliced [h0:h1] matching local heads.
    if getattr(attn, "to_gate_logits", None) is not None:
        attn.to_gate_logits = _slice_linear_module(
            attn.to_gate_logits, f"{apath}.to_gate_logits", ctx, parallel="col", start=h0, end=h1
        )
    attn.to_out[0] = _slice_linear_module(
        attn.to_out[0], f"{apath}.to_out.0", ctx, parallel="row", start=d0, end=d1, skip_all_reduce=False
    )

    def _tp_ltx_attn_forward(self_a, x, context=None, mask=None, pe=None, k_pe=None, transformer_options={}):
        self_attn = context is None
        q = self_a.to_q(x)
        ctx_in = x if context is None else context
        k = self_a.to_k(ctx_in)
        v = self_a.to_v(ctx_in)

        if self_attn and transformer_options.get("stg_skip_self_attn", False):
            out = v
        else:
            q, k = tp_sharded_qk_rms_norm(q, k, self_a.q_norm, self_a.k_norm)
            if pe is not None:
                pe_local = _slice_ltx_pe(pe, h0, h1, full_heads)
                k_pe_local = _slice_ltx_pe(k_pe, h0, h1, full_heads) if k_pe is not None else None
                if k_pe_local is None and q.shape == k.shape:
                    q, k = apply_rotary_emb_qk(q, k, pe_local)
                else:
                    q = apply_rotary_emb(q, pe_local)
                    k = apply_rotary_emb(k, pe_local if k_pe_local is None else k_pe_local)

            if isinstance(mask, GuideAttentionMask):
                out = _attention_with_guide_mask(
                    q, k, v, self_a.heads, mask,
                    attn_precision=self_a.attn_precision,
                    transformer_options=transformer_options,
                    preferred_attention=self_a.comfy_attention,
                )
            else:
                out = optimized_attention(
                    AttentionTensorContainer(q),
                    AttentionTensorContainer(k),
                    AttentionTensorContainer(v),
                    self_a.heads,
                    mask=mask,
                    attn_precision=self_a.attn_precision,
                    transformer_options=transformer_options,
                    preferred_attention=self_a.comfy_attention,
                )

        if self_a.to_gate_logits is not None:
            gate_logits = self_a.to_gate_logits(x)
            b, t, _ = out.shape
            out = out.view(b, t, self_a.heads, self_a.dim_head)
            gates = 2.0 * torch.sigmoid(gate_logits)
            out = (out * gates.unsqueeze(-1)).view(b, t, self_a.heads * self_a.dim_head)

        return self_a.to_out(out)

    attn.forward = types.MethodType(_tp_ltx_attn_forward, attn)


def _shard_ltx_ff(ff: nn.Module, fpath: str, part: tp_slicer.TPPartition, ctx: _ShardBuildCtx) -> None:
    f0, f1 = part.ffn_ranges[ctx.rank]
    ff.net[0].proj = _slice_linear_module(ff.net[0].proj, f"{fpath}.net.0.proj", ctx, parallel="col", start=f0, end=f1)
    ff.net[2] = _slice_linear_module(ff.net[2], f"{fpath}.net.2", ctx, parallel="row", start=f0, end=f1, skip_all_reduce=False)


def _shard_ltx_rank(
    shard: nn.Module,
    v_part: tp_slicer.TPPartition,
    a_part: tp_slicer.TPPartition | None,
    ctx: _ShardBuildCtx,
) -> None:
    for i, block in enumerate(shard.transformer_blocks):
        bpath = f"transformer_blocks.{i}"
        _shard_ltx_cross_attn(block.attn1, f"{bpath}.attn1", v_part, ctx)
        _shard_ltx_cross_attn(block.attn2, f"{bpath}.attn2", v_part, ctx)
        _shard_ltx_ff(block.ff, f"{bpath}.ff", v_part, ctx)
        if a_part is not None and hasattr(block, "audio_attn1"):
            _shard_ltx_cross_attn(block.audio_attn1, f"{bpath}.audio_attn1", a_part, ctx)
            _shard_ltx_cross_attn(block.audio_attn2, f"{bpath}.audio_attn2", a_part, ctx)
            _shard_ltx_cross_attn(block.audio_to_video_attn, f"{bpath}.audio_to_video_attn", a_part, ctx)
            _shard_ltx_cross_attn(block.video_to_audio_attn, f"{bpath}.video_to_audio_attn", a_part, ctx)
            _shard_ltx_ff(block.audio_ff, f"{bpath}.audio_ff", a_part, ctx)


def _shard_ideogram4_rank(
    shard: nn.Module,
    part: tp_slicer.TPPartition,
    ctx: _ShardBuildCtx,
) -> None:
    r = ctx.rank
    h0, h1 = part.head_ranges[r]
    H_r = h1 - h0
    d_h = part.head_dim
    d0, d1 = h0 * d_h, h1 * d_h
    full_inner = sum(part.head_splits) * d_h
    f0, f1 = part.ffn_ranges[r]

    qkv_segs = [(d0, d1), (full_inner + d0, full_inner + d1), (2 * full_inner + d0, 2 * full_inner + d1)]
    for i, layer in enumerate(shard.layers):
        lpath = f"layers.{i}"
        attn = layer.attention
        attn.num_heads = H_r
        attn.hidden_size = H_r * d_h
        attn.qkv = _slice_linear_module(
            attn.qkv, f"{lpath}.attention.qkv", ctx, parallel="col", segments=qkv_segs
        )
        # Keep norm_q and norm_k replicated (head_dim).
        attn.o = _slice_linear_module(
            attn.o, f"{lpath}.attention.o", ctx, parallel="row", start=d0, end=d1, skip_all_reduce=False
        )
        ff = layer.feed_forward
        ff.w1 = _slice_linear_module(ff.w1, f"{lpath}.feed_forward.w1", ctx, parallel="col", start=f0, end=f1)
        ff.w3 = _slice_linear_module(ff.w3, f"{lpath}.feed_forward.w3", ctx, parallel="col", start=f0, end=f1)
        ff.w2 = _slice_linear_module(
            ff.w2, f"{lpath}.feed_forward.w2", ctx, parallel="row", start=f0, end=f1, skip_all_reduce=False
        )


def _shard_minimax_h3_rank(
    shard: nn.Module,
    part: tp_slicer.TPPartition,
    ctx: _ShardBuildCtx,
) -> None:
    r = ctx.rank
    h0, h1 = part.head_ranges[r]
    H_r = h1 - h0
    d_h = part.head_dim
    d0, d1 = h0 * d_h, h1 * d_h
    full_inner = sum(part.head_splits) * d_h
    f0, f1 = part.ffn_ranges[r]
    full_ffn = sum(part.ffn_splits)

    qkv_segs = [(d0, d1), (full_inner + d0, full_inner + d1), (2 * full_inner + d0, 2 * full_inner + d1)]
    fc1_segs = [(f0, f1), (full_ffn + f0, full_ffn + f1)]
    for i, block in enumerate(shard.blocks):
        bpath = f"blocks.{i}"
        attn = block.attn
        attn.heads = H_r
        attn.qkv_proj = _slice_linear_module(
            attn.qkv_proj, f"{bpath}.attn.qkv_proj", ctx, parallel="col", segments=qkv_segs
        )
        # Keep q_norm and k_norm replicated (head_dim).
        attn.out_proj = _slice_linear_module(
            attn.out_proj, f"{bpath}.attn.out_proj", ctx, parallel="row", start=d0, end=d1, skip_all_reduce=False
        )
        if getattr(attn, "to_gate_compress", None) is not None:
            attn.to_gate_compress = _slice_linear_module(
                attn.to_gate_compress, f"{bpath}.attn.to_gate_compress", ctx, parallel="col", start=d0, end=d1
            )
        mlp = block.mlp
        mlp.fc1 = _slice_linear_module(
            mlp.fc1, f"{bpath}.mlp.fc1", ctx, parallel="col", segments=fc1_segs
        )
        mlp.fc2 = _slice_linear_module(
            mlp.fc2, f"{bpath}.mlp.fc2", ctx, parallel="row", start=f0, end=f1, skip_all_reduce=False
        )
    # token_refiner stays replicated on all ranks (TPModelWrapper.preprocess_text_embeds delegates to shards[0]).


# ---------------------------------------------------------------------------
# 5. Standalone LLM Text Encoder Family Sharding Specs (4 Families)
# ---------------------------------------------------------------------------


def _shard_llama_mlp(mlp: nn.Module, mpath: str, part: tp_slicer.TPPartition, ctx: _ShardBuildCtx) -> None:
    f0, f1 = part.ffn_ranges[ctx.rank]
    full_ffn = sum(part.ffn_splits)
    if getattr(mlp, "merged_mlp", False):
        gu_segs = [(f0, f1), (full_ffn + f0, full_ffn + f1)]
        mlp.gate_up_proj = _slice_linear_module(mlp.gate_up_proj, f"{mpath}.gate_up_proj", ctx, parallel="col", segments=gu_segs)
    else:
        mlp.gate_proj = _slice_linear_module(mlp.gate_proj, f"{mpath}.gate_proj", ctx, parallel="col", start=f0, end=f1)
        mlp.up_proj = _slice_linear_module(mlp.up_proj, f"{mpath}.up_proj", ctx, parallel="col", start=f0, end=f1)
        if hasattr(mlp, "combined_gate_up"):
            mlp.combined_gate_up = comfy.ops.CombinedLinear((mlp.gate_proj.linear, mlp.up_proj.linear))
    mlp.down_proj = _slice_linear_module(
        mlp.down_proj, f"{mpath}.down_proj", ctx, parallel="row", start=f0, end=f1, skip_all_reduce=False
    )


def _shard_llama_rank(
    shard: nn.Module,
    part: tp_slicer.TPPartition,
    ctx: _ShardBuildCtx,
) -> None:
    r = ctx.rank
    h0, h1 = part.head_ranges[r]
    H_r = h1 - h0
    kv0, kv1 = part.kv_ranges[r]
    KV_r = kv1 - kv0
    d_h = part.head_dim
    d0, d1 = h0 * d_h, h1 * d_h
    kd0, kd1 = kv0 * d_h, kv1 * d_h
    full_inner = sum(part.head_splits) * d_h
    full_kv = int(shard.config.num_key_value_heads) * d_h

    shard.config = copy.copy(shard.config)
    shard.config.num_attention_heads = H_r
    shard.config.num_key_value_heads = KV_r
    shard.graph_dynamic_vbar_blocks = False
    shard.prefetch_dynamic_vbars = False

    for i, layer in enumerate(shard.layers):
        lpath = f"layers.{i}"
        attn = layer.self_attn
        attn.num_heads = H_r
        attn.num_kv_heads = KV_r
        attn.inner_size = H_r * d_h
        attn.kv_size = KV_r * d_h
        if getattr(attn, "merged_qkv", False):
            qkv_segs = [
                (d0, d1),
                (full_inner + kd0, full_inner + kd1),
                (full_inner + full_kv + kd0, full_inner + full_kv + kd1),
            ]
            attn.qkv_proj = _slice_linear_module(attn.qkv_proj, f"{lpath}.self_attn.qkv_proj", ctx, parallel="col", segments=qkv_segs)
        else:
            attn.q_proj = _slice_linear_module(attn.q_proj, f"{lpath}.self_attn.q_proj", ctx, parallel="col", start=d0, end=d1)
            attn.k_proj = _slice_linear_module(attn.k_proj, f"{lpath}.self_attn.k_proj", ctx, parallel="col", start=kd0, end=kd1)
            attn.v_proj = _slice_linear_module(attn.v_proj, f"{lpath}.self_attn.v_proj", ctx, parallel="col", start=kd0, end=kd1)
            if hasattr(attn, "combined_qkv"):
                attn.combined_qkv = comfy.ops.CombinedLinear((attn.q_proj.linear, attn.k_proj.linear, attn.v_proj.linear))
        attn.o_proj = _slice_linear_module(
            attn.o_proj, f"{lpath}.self_attn.o_proj", ctx, parallel="row", start=d0, end=d1, skip_all_reduce=False
        )
        _shard_llama_mlp(layer.mlp, f"{lpath}.mlp", part, ctx)


def _shard_qwen35_rank(
    shard: nn.Module,
    full_part: tp_slicer.TPPartition,
    lin_part: tp_slicer.TPPartition | None,
    ctx: _ShardBuildCtx,
) -> None:
    r = ctx.rank
    fh0, fh1 = full_part.head_ranges[r]
    fH_r = fh1 - fh0
    fkv0, fkv1 = full_part.kv_ranges[r]
    fKV_r = fkv1 - fkv0
    fd_h = full_part.head_dim

    shard.config = copy.copy(shard.config)
    shard.config.num_attention_heads = fH_r
    shard.config.num_key_value_heads = fKV_r
    shard.graph_dynamic_vbar_blocks = False
    shard.prefetch_dynamic_vbars = False

    if lin_part is not None:
        v0, v1 = lin_part.head_ranges[r]
        V_r = v1 - v0
        k0, k1 = lin_part.kv_ranges[r]
        K_r = k1 - k0
        shard.config.linear_num_value_heads = V_r
        shard.config.linear_num_key_heads = K_r

    for i, layer in enumerate(shard.layers):
        lpath = f"layers.{i}"
        if getattr(layer, "layer_type", None) == "linear_attention" and hasattr(layer, "linear_attn"):
            assert lin_part is not None
            gdn = layer.linear_attn
            v0, v1 = lin_part.head_ranges[r]
            V_r = v1 - v0
            k0, k1 = lin_part.kv_ranges[r]
            K_r = k1 - k0
            kd = int(gdn.key_head_dim)
            vd = int(gdn.value_head_dim)
            full_key_dim = int(gdn.key_dim)
            kd0, kd1 = k0 * kd, k1 * kd
            vd0, vd1 = v0 * vd, v1 * vd

            qkv_segs = [
                (kd0, kd1),
                (full_key_dim + kd0, full_key_dim + kd1),
                (2 * full_key_dim + vd0, 2 * full_key_dim + vd1),
            ]
            gdn.num_key_heads = K_r
            gdn.num_value_heads = V_r
            gdn.key_dim = kd1 - kd0
            gdn.value_dim = vd1 - vd0

            gdn.in_proj_qkv = _slice_linear_module(
                gdn.in_proj_qkv, f"{lpath}.linear_attn.in_proj_qkv", ctx, parallel="col", segments=qkv_segs
            )
            gdn.conv1d = _slice_depthwise_conv1d(gdn.conv1d, f"{lpath}.linear_attn.conv1d", ctx, segments=qkv_segs)
            gdn.in_proj_z = _slice_linear_module(
                gdn.in_proj_z, f"{lpath}.linear_attn.in_proj_z", ctx, parallel="col", start=vd0, end=vd1
            )
            gdn.combined_qkvz = comfy.ops.CombinedLinear((gdn.in_proj_qkv.linear, gdn.in_proj_z.linear))
            gdn.in_proj_a = _slice_linear_module(
                gdn.in_proj_a, f"{lpath}.linear_attn.in_proj_a", ctx, parallel="col", start=v0, end=v1
            )
            gdn.in_proj_b = _slice_linear_module(
                gdn.in_proj_b, f"{lpath}.linear_attn.in_proj_b", ctx, parallel="col", start=v0, end=v1
            )
            gdn.dt_bias = nn.Parameter(gdn.dt_bias.data[v0:v1].contiguous(), requires_grad=False)
            gdn.A_log = nn.Parameter(gdn.A_log.data[v0:v1].contiguous(), requires_grad=False)
            gdn.out_proj = _slice_linear_module(
                gdn.out_proj, f"{lpath}.linear_attn.out_proj", ctx, parallel="row", start=vd0, end=vd1, skip_all_reduce=False
            )
        else:
            attn = layer.self_attn
            attn.num_heads = fH_r
            attn.num_kv_heads = fKV_r
            attn.inner_size = fH_r * fd_h
            # CRITICAL: GatedAttention.q_proj interleaves [q_h | gate_h] per head -> contiguous [h0*2*d : h1*2*d]!
            attn.q_proj = _slice_linear_module(
                attn.q_proj, f"{lpath}.self_attn.q_proj", ctx, parallel="col", start=fh0 * 2 * fd_h, end=fh1 * 2 * fd_h
            )
            attn.k_proj = _slice_linear_module(
                attn.k_proj, f"{lpath}.self_attn.k_proj", ctx, parallel="col", start=fkv0 * fd_h, end=fkv1 * fd_h
            )
            attn.v_proj = _slice_linear_module(
                attn.v_proj, f"{lpath}.self_attn.v_proj", ctx, parallel="col", start=fkv0 * fd_h, end=fkv1 * fd_h
            )
            attn.combined_qkv = comfy.ops.CombinedLinear((attn.q_proj.linear, attn.k_proj.linear, attn.v_proj.linear))
            attn.o_proj = _slice_linear_module(
                attn.o_proj, f"{lpath}.self_attn.o_proj", ctx, parallel="row", start=fh0 * fd_h, end=fh1 * fd_h, skip_all_reduce=False
            )
        _shard_llama_mlp(layer.mlp, f"{lpath}.mlp", full_part, ctx)


def _shard_gemma4_rank(
    shard: nn.Module,
    layer_parts: list[tp_slicer.TPPartition],
    ctx: _ShardBuildCtx,
) -> None:
    r = ctx.rank
    shard.config = copy.copy(shard.config)
    shard.graph_dynamic_vbar_blocks = False
    shard.prefetch_dynamic_vbars = False

    # Update config head counts for KV cache initialization on this rank.
    sliding_part = next((p for blk, p in zip(shard.layers, layer_parts) if getattr(blk, "sliding_attention", False)), None)
    global_part = next((p for blk, p in zip(shard.layers, layer_parts) if not getattr(blk, "sliding_attention", False)), None)
    ref_part = sliding_part or global_part or layer_parts[0]
    shard.config.num_attention_heads = ref_part.head_splits[r]
    shard.config.num_key_value_heads = (sliding_part or ref_part).kv_splits[r]
    if global_part is not None and shard.config.num_global_key_value_heads is not None:
        shard.config.num_global_key_value_heads = global_part.kv_splits[r]

    for i, (layer, part) in enumerate(zip(shard.layers, layer_parts)):
        lpath = f"layers.{i}"
        h0, h1 = part.head_ranges[r]
        H_r = h1 - h0
        kv0, kv1 = part.kv_ranges[r]
        KV_r = kv1 - kv0
        d_h = part.head_dim
        d0, d1 = h0 * d_h, h1 * d_h
        kd0, kd1 = kv0 * d_h, kv1 * d_h

        attn = layer.self_attn
        attn.num_heads = H_r
        attn.num_kv_heads = KV_r
        attn.inner_size = H_r * d_h
        attn.q_proj = _slice_linear_module(attn.q_proj, f"{lpath}.self_attn.q_proj", ctx, parallel="col", start=d0, end=d1)
        attn.k_proj = _slice_linear_module(attn.k_proj, f"{lpath}.self_attn.k_proj", ctx, parallel="col", start=kd0, end=kd1)
        if attn.v_proj is not None:
            attn.v_proj = _slice_linear_module(attn.v_proj, f"{lpath}.self_attn.v_proj", ctx, parallel="col", start=kd0, end=kd1)
        attn.o_proj = _slice_linear_module(
            attn.o_proj, f"{lpath}.self_attn.o_proj", ctx, parallel="row", start=d0, end=d1, skip_all_reduce=False
        )
        _shard_llama_mlp(layer.mlp, f"{lpath}.mlp", part, ctx)


def _shard_muse_glimmer_rank(
    shard: nn.Module,
    part: tp_slicer.TPPartition,
    ctx: _ShardBuildCtx,
) -> None:
    r = ctx.rank
    h0, h1 = part.head_ranges[r]
    H_r = h1 - h0
    kv0, kv1 = part.kv_ranges[r]
    KV_r = kv1 - kv0
    d_h = part.head_dim
    d0, d1 = h0 * d_h, h1 * d_h
    kd0, kd1 = kv0 * d_h, kv1 * d_h

    shard.config = copy.copy(shard.config)
    shard.config.num_attention_heads = H_r
    shard.config.num_key_value_heads = KV_r
    shard.graph_dynamic_vbar_blocks = False
    shard.prefetch_dynamic_vbars = False

    for i, layer in enumerate(shard.layers):
        lpath = f"layers.{i}"
        attn = layer.self_attn
        attn.config = shard.config
        attn.inner = H_r * d_h
        attn.kv = KV_r * d_h
        attn.q_proj = _slice_linear_module(attn.q_proj, f"{lpath}.self_attn.q_proj", ctx, parallel="col", start=d0, end=d1)
        attn.k_proj = _slice_linear_module(attn.k_proj, f"{lpath}.self_attn.k_proj", ctx, parallel="col", start=kd0, end=kd1)
        attn.v_proj = _slice_linear_module(attn.v_proj, f"{lpath}.self_attn.v_proj", ctx, parallel="col", start=kd0, end=kd1)
        attn.gate_proj = _slice_linear_module(attn.gate_proj, f"{lpath}.self_attn.gate_proj", ctx, parallel="col", start=d0, end=d1)
        attn.combined_qkvg = comfy.ops.CombinedLinear(
            (attn.q_proj.linear, attn.k_proj.linear, attn.v_proj.linear, attn.gate_proj.linear)
        )
        attn.o_proj = _slice_linear_module(
            attn.o_proj, f"{lpath}.self_attn.o_proj", ctx, parallel="row", start=d0, end=d1, skip_all_reduce=False
        )
        _shard_llama_mlp(layer.mlp, f"{lpath}.mlp", part, ctx)


# ---------------------------------------------------------------------------
# 6. Plan Metadata, Sharded Payload Wrappers, & Rank Worker Pool
# ---------------------------------------------------------------------------


@dataclass
class TPPlan:
    """Tensor Parallel placement and partition plan attached to ``ModelPatcher.tp_plan``."""

    devices: list[torch.device]
    world_size: int
    family: str
    partition: tp_slicer.TPPartition
    device_bytes: dict[torch.device, int] = field(default_factory=dict)
    balance_mode: str = "auto"
    backend: str = "cpu_thread"
    extra_partitions: dict[str, Any] = field(default_factory=dict)

    def active_devices(self) -> list[torch.device]:
        return list(self.devices)


class TPShardedRefKV:
    """Non-tensor wrapper storing per-rank sharded MOSS ``ref_kv`` tensors.

    Intentionally lacks ``.dtype`` / ``.to`` so ``BaseModel._apply_model`` and
    ``TPGroup.broadcast_payload`` pass it through untouched without dragging rank
    ``1..K-1`` reference KVs onto ``devices[0]``.
    """

    def __init__(self, per_rank: list[torch.Tensor]):
        self.per_rank: list[torch.Tensor] = list(per_rank)

    def __len__(self) -> int:
        return len(self.per_rank)


class _TPLayerCacheProxy:
    """Per-layer proxy returned when iterating a ``TPShardedKVCache`` (e.g. ``Qwen35.prefill``)."""

    def __init__(self, per_rank_layer_caches: list[Any]):
        self._caches = per_rank_layer_caches

    @property
    def position(self):
        c0 = self._caches[0]
        if hasattr(c0, "position"):
            return c0.position
        return getattr(c0, "ctl", None)

    def __getattr__(self, name: str):
        return getattr(self._caches[0], name)

    def set_verification_tree(self, tree) -> None:
        base_tree = getattr(tree, "_root", tree) if tree is not None else None
        for kv in self._caches:
            if not hasattr(kv, "set_verification_tree"):
                continue
            if base_tree is None:
                kv.set_verification_tree(None)
                continue
            dev = None
            if hasattr(kv, "ctl") and torch.is_tensor(kv.ctl):
                dev = kv.ctl.device
            elif hasattr(kv, "position") and torch.is_tensor(kv.position):
                dev = kv.position.device
            kv.set_verification_tree(base_tree.for_device(dev) if (dev is not None and hasattr(base_tree, "for_device")) else base_tree)


class TPShardedKVCache:
    """Non-tensor wrapper holding per-rank sharded LLM KV / DeltaNet caches."""

    def __init__(self, per_rank: list[Any]):
        self.per_rank: list[Any] = list(per_rank)

    def _rank_list(self, rank: int):
        item = self.per_rank[rank]
        if hasattr(item, "caches"):
            return item.caches
        return item

    @property
    def caches(self):
        return self

    def __len__(self) -> int:
        if not self.per_rank:
            return 0
        first = self._rank_list(0)
        return len(first) if hasattr(first, "__len__") else 0

    def __getitem__(self, idx):
        return _TPLayerCacheProxy([self._rank_list(r)[idx] for r in range(len(self.per_rank))])

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def load(self, state, device):
        if state is None:
            return self
        loaded = []
        for item in self.per_rank:
            if hasattr(item, "load"):
                loaded.append(item.load(state, device))
            else:
                loaded.append(item)
        return TPShardedKVCache(loaded)

    def checkpoint_state(self):
        return [
            item.checkpoint_state() if hasattr(item, "checkpoint_state") else None
            for item in self.per_rank
        ]

    def restore_state(self, state):
        if not state:
            return
        for item, saved in zip(self.per_rank, state):
            if saved is not None and hasattr(item, "restore_state"):
                item.restore_state(saved)

    def set_verification_tree(self, tree) -> None:
        for rank_caches in self.per_rank:
            if hasattr(rank_caches, "set_verification_tree"):
                rank_caches.set_verification_tree(tree)
            elif isinstance(rank_caches, (list, tuple)):
                for kv in rank_caches:
                    if hasattr(kv, "set_verification_tree"):
                        kv.set_verification_tree(tree)


class _TPRankWorkerPool:
    """Persistent 1-thread-per-rank worker pool supporting identical devices (e.g. CPU testing)."""

    def __init__(self, devices: list[torch.device]):
        self.devices: list[torch.device] = list(devices)
        self.world_size: int = len(self.devices)
        self._work_queues: list[queue.Queue] = []
        self._result_queues: list[queue.Queue] = []
        self._workers: list[threading.Thread] = []
        self._closed: bool = False

        for rank, dev in enumerate(self.devices):
            wq: queue.Queue = queue.Queue()
            rq: queue.Queue = queue.Queue()
            self._work_queues.append(wq)
            self._result_queues.append(rq)
            t = threading.Thread(
                target=self._worker_loop,
                args=(rank, dev, wq, rq),
                name=f"reforge-tp-rank-{rank}",
                daemon=True,
            )
            t.start()
            self._workers.append(t)

    def _worker_loop(self, rank: int, device: torch.device, work_q: queue.Queue, result_q: queue.Queue) -> None:
        if device.type != "cpu" and _can_move_to_device(device):
            try:
                comfy.model_management.set_torch_device(device)
            except Exception as exc:
                logger.error("TP worker rank %d failed to set device %s: %s", rank, device, exc)
                while True:
                    item = work_q.get()
                    if item is None:
                        return
                    result_q.put((None, exc))
            try:
                from modules_forge.sdnq_quant import ensure_triton_allocator

                ensure_triton_allocator(device)
            except Exception:
                pass
        try:
            while True:
                item = work_q.get()
                if item is None:
                    break
                fn, args, kwargs = item
                try:
                    res = fn(*args, **kwargs)
                    result_q.put((res, None))
                except BaseException as exc:
                    result_q.put((None, exc))
        finally:
            try:
                comfy.model_prefetch.cleanup_malloc_graph()
            except Exception:
                pass

    def submit_rank(self, rank: int, fn: Callable, *args, **kwargs) -> None:
        self._work_queues[rank].put((fn, args, kwargs))

    def get_result_rank(self, rank: int) -> tuple[Any, BaseException | None]:
        return self._result_queues[rank].get()

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        for wq in self._work_queues:
            wq.put(None)
        for t in self._workers:
            t.join(timeout=5.0)


def _abort_comm_barriers(tp_group: tp_comm.TPGroup) -> None:
    comm = getattr(tp_group, "comm", None)
    if comm is None:
        return
    for attr in (
        "_entry_barrier",
        "_done_barrier",
        "_step_barrier",
        "_sum_barrier",
        "_reduce_barrier",
        "_exit_barrier",
        "_init_barrier",
        "_init_exit_barrier",
        "_destroy_entry_barrier",
        "_destroy_exit_barrier",
    ):
        barrier = getattr(comm, attr, None)
        if barrier is not None and hasattr(barrier, "abort"):
            try:
                barrier.abort()
            except Exception:
                pass


def _clone_payload_tensors(obj: Any) -> Any:
    """Recursively clone tensors in *obj* so ranks sharing a device (e.g. CPU) never race on in-place ops."""
    if torch.is_tensor(obj):
        return obj.clone()
    if isinstance(obj, tuple):
        return tuple(_clone_payload_tensors(v) for v in obj)
    if isinstance(obj, list):
        return [_clone_payload_tensors(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _clone_payload_tensors(v) for k, v in obj.items()}
    return obj


class _TPRankModule(nn.Module):
    """Thin per-rank callable module compiled independently by ``torch_compile.apply_tp_ranks``."""

    _is_tp_shard: bool = True

    def __init__(self, shard: nn.Module, family: str):
        super().__init__()
        self.shard = shard
        self.family = family

    def forward(self, *args, **kwargs):
        if self.family == "anima":
            t5xxl_ids = kwargs.pop("t5xxl_ids", None)
            if t5xxl_ids is not None and hasattr(self.shard, "preprocess_text_embeds"):
                t5xxl_weights = kwargs.pop("t5xxl_weights", None)
                if len(args) >= 3:
                    ctx = self.shard.preprocess_text_embeds(args[2], t5xxl_ids, t5xxl_weights=t5xxl_weights)
                    args = (args[0], args[1], ctx, *args[3:])
                elif "context" in kwargs:
                    kwargs["context"] = self.shard.preprocess_text_embeds(
                        kwargs["context"], t5xxl_ids, t5xxl_weights=t5xxl_weights
                    )
        elif self.family == "ltxav":
            if len(args) >= 2:
                ts = args[1]
                if isinstance(ts, (tuple, list)) and len(ts) == 2:
                    kwargs["a_timestep"] = ts[1]
                    args = (args[0], ts[0], *args[2:])
                elif "a_timestep" not in kwargs:
                    kwargs["a_timestep"] = ts
            elif "timestep" in kwargs:
                ts = kwargs["timestep"]
                if isinstance(ts, (tuple, list)) and len(ts) == 2:
                    kwargs["timestep"] = ts[0]
                    kwargs["a_timestep"] = ts[1]
                elif "a_timestep" not in kwargs:
                    kwargs["a_timestep"] = ts

        if self.family == "minimax_h3" and getattr(self.shard, "audio_latents_dim", None) is not None:
            # Preserve MiniMaxH3Model.forward audio_scale / denoise_mask handling without double-running WrappersMP.
            if "transformer_options" in kwargs:
                topts = kwargs["transformer_options"]
                if isinstance(topts, dict) and "wrappers" in topts:
                    clean_topts = dict(topts)
                    wrappers = dict(topts["wrappers"])
                    wrappers.pop(WrappersMP.DIFFUSION_MODEL, None)
                    clean_topts["wrappers"] = wrappers
                    kwargs = dict(kwargs)
                    kwargs["transformer_options"] = clean_topts
            elif len(args) >= 4 and isinstance(args[3], dict) and "wrappers" in args[3]:
                topts = args[3]
                clean_topts = dict(topts)
                wrappers = dict(topts["wrappers"])
                wrappers.pop(WrappersMP.DIFFUSION_MODEL, None)
                clean_topts["wrappers"] = wrappers
                args = (*args[:3], clean_topts, *args[4:])
            return self.shard(*args, **kwargs)

        inner_fwd = getattr(self.shard, "_forward", None)
        if callable(inner_fwd):
            return inner_fwd(*args, **kwargs)
        return self.shard(*args, **kwargs)


# ---------------------------------------------------------------------------
# 7. TPModelWrapper & TPTextEncoderWrapper
# ---------------------------------------------------------------------------


class TPModelWrapper(nn.Module):
    """Single-process Tensor Parallel wrapper over ``K`` isolated rank shard modules.

    - Stores ``orig_model`` and ``shards`` outside PyTorch's submodule registry so
      ``model.to(device)`` never drags rank ``1..K-1`` onto ``cuda:0`` and never mutates
      the pristine original weights.
    - Runs ``WrappersMP.DIFFUSION_MODEL`` (EasyCache / ForecastCache / Spectrum) once
      on the main thread before dispatching whole-forward lockstep execution (1 submit/step).
    - Checks ``throw_exception_if_processing_interrupted()`` ONCE at step entry before
      launching lockstep so Cancel never deadlocks an active NCCL/barrier collective.
    """

    _is_tp_wrapper: bool = True
    _instance_id_counter = itertools.count(1)

    def __init__(
        self,
        orig_model: nn.Module,
        shards: list[nn.Module],
        tp_group: tp_comm.TPGroup,
        tp_plan: TPPlan,
        *,
        target_owner: Any = None,
        target_attr: str = "diffusion_model",
    ):
        super().__init__()
        # Store outside nn.Module._modules so .to() / .modules() never collapse rank shards onto 1 GPU.
        object.__setattr__(self, "orig_model", orig_model)
        object.__setattr__(self, "shards", list(shards))
        object.__setattr__(self, "rank_modules", [_TPRankModule(s, tp_plan.family) for s in shards])
        object.__setattr__(self, "tp_group", tp_group)
        object.__setattr__(self, "tp_plan", tp_plan)
        object.__setattr__(self, "devices", list(tp_group.devices))
        object.__setattr__(self, "world_size", int(tp_group.world_size))
        object.__setattr__(self, "family", tp_plan.family)
        object.__setattr__(self, "compiled_runners", [None] * tp_group.world_size)
        object.__setattr__(self, "_target_owner", target_owner)
        object.__setattr__(self, "_target_attr", target_attr)
        object.__setattr__(self, "_pool", None)
        object.__setattr__(self, "_use_multigpu_pool", False)
        object.__setattr__(self, "_pool_started", False)
        object.__setattr__(self, "_pool_lock", threading.RLock())
        object.__setattr__(self, "_instance_id", next(TPModelWrapper._instance_id_counter))
        object.__setattr__(self, "_session_gen", 0)
        object.__setattr__(self, "_loaded_bytes_by_device", dict(tp_plan.device_bytes))
        object.__setattr__(self, "step_submit_count", 0)

    def __deepcopy__(self, memo):
        return self

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name not in ("orig_model", "shards"):
                shards = self.__dict__.get("shards")
                if shards and hasattr(shards[0], name):
                    return getattr(shards[0], name)
            orig = self.__dict__.get("orig_model")
            if orig is not None and name != "orig_model":
                return getattr(orig, name)
            raise

    @property
    def is_pool_started(self) -> bool:
        return bool(self._pool_started)

    def device_bytes(self) -> dict[torch.device, int]:
        return dict(self.tp_plan.device_bytes)

    def loaded_size_by_device(self) -> dict[torch.device, int]:
        return dict(self._loaded_bytes_by_device)

    def get_rank_module(self, rank: int) -> nn.Module:
        return self.rank_modules[int(rank)]

    def set_compiled_rank(self, rank: int, runner: Callable | None) -> None:
        self.compiled_runners[int(rank)] = runner

    def clear_compiled_ranks(self) -> None:
        for r in range(len(self.compiled_runners)):
            self.compiled_runners[r] = None

    def release_shards(self) -> None:
        """Permanently drop GPU shard references and break wrapper cycles on unshard/teardown.

        Called only from ``unshard_tp_model`` (never from ``offload_shards`` or ``detach``),
        preserving offload/reload while guaranteeing full GPU VRAM release on teardown.
        """
        self.stop_pool()
        self.clear_compiled_ranks()
        self.restore_target()
        shards = self.__dict__.get("shards")
        if isinstance(shards, list):
            shards.clear()
        rank_modules = self.__dict__.get("rank_modules")
        if isinstance(rank_modules, list):
            for rm in rank_modules:
                rm_mods = rm.__dict__.get("_modules") if hasattr(rm, "__dict__") else None
                if isinstance(rm_mods, dict):
                    rm_mods.pop("shard", None)
                if hasattr(rm, "__dict__"):
                    rm.__dict__.pop("shard", None)
            rank_modules.clear()
        compiled_runners = self.__dict__.get("compiled_runners")
        if isinstance(compiled_runners, list):
            compiled_runners.clear()
        loaded_bytes = self.__dict__.get("_loaded_bytes_by_device")
        if isinstance(loaded_bytes, dict):
            loaded_bytes.clear()
        object.__setattr__(self, "_target_owner", None)
        object.__setattr__(self, "_target_attr", "")

    def claim_session(self, patcher: Any) -> int:
        """Transfer active session ownership of this shared TP wrapper to *patcher*."""
        with self._pool_lock:
            gen = int(self._session_gen) + 1
            object.__setattr__(self, "_session_gen", gen)
        if patcher is not None:
            tokens = getattr(patcher, "_tp_session_tokens", None)
            if not isinstance(tokens, dict):
                tokens = {}
                try:
                    patcher._tp_session_tokens = tokens
                except Exception:
                    pass
            if isinstance(tokens, dict):
                tokens[self._instance_id] = gen
        return gen

    def is_session_owner(self, patcher: Any) -> bool:
        """Return True iff *patcher* owns the currently active session of this TP wrapper."""
        with self._pool_lock:
            cur_gen = int(self._session_gen)
        if cur_gen == 0:
            return True
        if patcher is None:
            return False
        tokens = getattr(patcher, "_tp_session_tokens", None)
        if not isinstance(tokens, dict):
            return False
        return tokens.get(self._instance_id) == cur_gen

    def install_target(self) -> None:
        owner = self._target_owner
        attr = self._target_attr
        if owner is not None and attr:
            setattr(owner, attr, self)

    def restore_target(self) -> None:
        owner = self._target_owner
        attr = self._target_attr
        if owner is not None and attr and getattr(owner, attr, None) is self:
            try:
                setattr(owner, attr, self.orig_model)
            except TypeError:
                # Interpreter shutdown can clear torch.nn.parameter globals used by nn.Module.__setattr__.
                mods = owner.__dict__.get("_modules") if hasattr(owner, "__dict__") else None
                if isinstance(mods, dict) and attr in mods:
                    mods[attr] = self.orig_model
                elif hasattr(owner, "__dict__"):
                    owner.__dict__[attr] = self.orig_model

    def load_shards_to_devices(self) -> dict[torch.device, int]:
        per_dev: dict[torch.device, int] = {}
        for r, (shard, dev) in enumerate(zip(self.shards, self.devices)):
            if _can_move_to_device(dev):
                _isolate_and_move_shard(shard, dev, set(), move_to_target=True)
            nbytes = _module_nbytes(shard)
            per_dev[dev] = per_dev.get(dev, 0) + nbytes
        self._loaded_bytes_by_device = dict(per_dev)
        self.tp_plan.device_bytes = dict(per_dev)
        return dict(per_dev)

    def offload_shards(self, offload_device: torch.device | None = None) -> None:
        self.stop_pool()
        target = _normalize_device(offload_device) if offload_device is not None else torch.device("cpu")
        if target is not None and _can_move_to_device(target):
            for shard in self.shards:
                _isolate_and_move_shard(shard, target, set(), move_to_target=True)
        self._loaded_bytes_by_device = {}

    def start_pool(self) -> None:
        with self._pool_lock:
            if self._pool_started and self._pool is not None:
                return
            if self.tp_group.is_shutdown:
                # Re-create dedicated group transparently after an earlier abort/shutdown.
                new_group = tp_comm.create_tp_group(self.devices, force_backend=self.tp_group.backend)
                self._rebind_group_id(new_group)

            distinct_cuda = (
                self.tp_group.backend != "cpu_thread"
                and len(set(self.devices)) == self.world_size
                and all(d.type == "cuda" for d in self.devices)
                and all(_cuda_ready(d) for d in self.devices)
            )
            if distinct_cuda:
                self._pool = comfy.multigpu.MultiGPUThreadPool(self.devices)
                self._use_multigpu_pool = True
            else:
                self._pool = _TPRankWorkerPool(self.devices)
                self._use_multigpu_pool = False

            # Initialize NCCL / comm resources in parallel across all K worker threads.
            for r in range(self.world_size):
                self.submit_rank(r, self.tp_group.init_rank_on_thread, r)
            first_err: BaseException | None = None
            for r in range(self.world_size):
                _, err = self.get_rank_result(r)
                if err is not None and first_err is None:
                    first_err = err
            if first_err is not None:
                self._pool.shutdown()
                self._pool = None
                self._pool_started = False
                raise first_err
            self._pool_started = True

    def _rebind_group_id(self, new_group: tp_comm.TPGroup) -> None:
        object.__setattr__(self, "tp_group", new_group)
        gid = new_group.group_id
        for shard in self.shards:
            for mod in shard.modules():
                if isinstance(mod, (_TPParallelLinearBase, TPShardedRMSNorm)):
                    mod.group_id = gid

    def stop_pool(self) -> None:
        with self._pool_lock:
            if not self._pool_started or self._pool is None:
                return
            pool = self._pool
            use_mgpu = self._use_multigpu_pool
            try:
                if not self.tp_group.is_shutdown:
                    for r in range(self.world_size):
                        if use_mgpu:
                            pool.submit(self.devices[r], self.tp_group.destroy_rank_on_thread, r)
                        else:
                            pool.submit_rank(r, self.tp_group.destroy_rank_on_thread, r)
                    for r in range(self.world_size):
                        if use_mgpu:
                            pool.get_result(self.devices[r])
                        else:
                            pool.get_result_rank(r)
            except Exception as exc:
                logger.debug("TPModelWrapper.stop_pool comm destroy warning: %s", exc)
            finally:
                try:
                    pool.shutdown()
                finally:
                    self._pool = None
                    self._pool_started = False

    def submit_rank(self, rank: int, fn: Callable, *args, **kwargs) -> None:
        if self._pool is None:
            raise RuntimeError("TP worker pool is not started")
        if self._use_multigpu_pool:
            self._pool.submit(self.devices[rank], fn, *args, **kwargs)
        else:
            self._pool.submit_rank(rank, fn, *args, **kwargs)

    def get_rank_result(self, rank: int) -> tuple[Any, BaseException | None]:
        if self._pool is None:
            raise RuntimeError("TP worker pool is not started")
        if self._use_multigpu_pool:
            return self._pool.get_result(self.devices[rank])
        return self._pool.get_result_rank(rank)

    def _dispatch_lockstep(self, fn_per_rank: Callable[[int], Any]) -> list[Any]:
        """Run *fn_per_rank(r)* concurrently across all K worker threads (1 submit/step)."""
        # Step-boundary interrupt check BEFORE launching lockstep collectives (prevents NCCL deadlock!).
        comfy.model_management.throw_exception_if_processing_interrupted()
        if not self._pool_started:
            self.start_pool()

        inf_enabled = torch.is_inference_mode_enabled()
        grad_enabled = torch.is_grad_enabled()

        def _worker_task(rank: int):
            try:
                from modules_forge.multigpu_prefetch import disable_malloc_graph_on_thread

                with _match_grad_mode(inf_enabled, grad_enabled), disable_malloc_graph_on_thread():
                    with tp_comm.tp_lockstep_context(self.tp_group, rank):
                        return fn_per_rank(rank)
            except BaseException:
                _abort_comm_barriers(self.tp_group)
                raise

        for r in range(self.world_size):
            self.submit_rank(r, _worker_task, r)
        self.step_submit_count += 1

        results: list[Any] = [None] * self.world_size
        first_err: BaseException | None = None
        for r in range(self.world_size):
            val, err = self.get_rank_result(r)
            if err is not None and first_err is None:
                first_err = err
            results[r] = val

        if first_err is not None:
            # Barriers may have been aborted on failure; reset group cleanly for future calls.
            try:
                self.tp_group.shutdown()
            except Exception:
                pass
            raise first_err
        return results

    def _prepare_rank_inputs(self, args: tuple, kwargs: dict[str, Any]) -> tuple[list[tuple], list[dict[str, Any]]]:
        # Handle MOSS ref_kv cleanly: TPShardedRefKV passes rank r's local slice; full ref_kv slices per rank.
        raw_ref_kv = kwargs.get("ref_kv", None)
        clean_kwargs = kwargs
        per_rank_ref_kv: list[Any] | None = None
        if raw_ref_kv is not None:
            clean_kwargs = dict(kwargs)
            clean_kwargs.pop("ref_kv", None)
            if isinstance(raw_ref_kv, TPShardedRefKV):
                per_rank_ref_kv = list(raw_ref_kv.per_rank)
            elif torch.is_tensor(raw_ref_kv) and self.family == "moss":
                d_h = self.tp_plan.partition.head_dim
                per_rank_ref_kv = []
                for r in range(self.world_size):
                    h0, h1 = self.tp_plan.partition.head_ranges[r]
                    sl = raw_ref_kv[..., h0 * d_h : h1 * d_h].contiguous()
                    if _can_move_to_device(self.devices[r]) and sl.device != self.devices[r]:
                        sl = sl.to(self.devices[r], non_blocking=self.devices[r].type == "cuda")
                    per_rank_ref_kv.append(sl)

        # Broadcast small step inputs once to devices[0..K-1].
        broadcasted = self.tp_group.broadcast_payload((args, clean_kwargs), src_rank=0)
        if len(set(self.devices)) < self.world_size:
            broadcasted = [_clone_payload_tensors(b) for b in broadcasted]
        rank_args = [b[0] for b in broadcasted]
        rank_kwargs = [b[1] for b in broadcasted]
        if per_rank_ref_kv is not None:
            for r in range(self.world_size):
                rank_kwargs[r]["ref_kv"] = per_rank_ref_kv[r]
        return rank_args, rank_kwargs

    def _tp_execute(self, *args, **kwargs):
        rank_args, rank_kwargs = self._prepare_rank_inputs(args, kwargs)

        def _run_rank(r: int):
            runner = self.compiled_runners[r]
            if runner is not None:
                return runner(*rank_args[r], **rank_kwargs[r])
            return self.rank_modules[r](*rank_args[r], **rank_kwargs[r])

        outputs = self._dispatch_lockstep(_run_rank)
        return outputs[0]

    def forward(self, *args, **kwargs):
        transformer_options = kwargs.get("transformer_options")
        if not isinstance(transformer_options, dict):
            transformer_options = {}
        wrappers = comfy.patcher_extension.get_all_wrappers(WrappersMP.DIFFUSION_MODEL, transformer_options)
        if wrappers:
            return comfy.patcher_extension.WrapperExecutor.new_class_executor(
                self._tp_execute,
                self,
                wrappers,
            ).execute(*args, **kwargs)
        return self._tp_execute(*args, **kwargs)

    def _forward(self, *args, **kwargs):
        return self._tp_execute(*args, **kwargs)

    def preprocess_text_embeds(self, *args, **kwargs):
        """Run replicated text-embed adapters (Anima llm_adapter, LTXV/LTXAV) on shards[0]'s device."""
        shard0 = self.shards[0]
        shard0_dev = self.devices[0]

        def _first_tensor_device(obj):
            if torch.is_tensor(obj):
                return obj.device
            if isinstance(obj, (list, tuple)):
                for item in obj:
                    d = _first_tensor_device(item)
                    if d is not None:
                        return d
            elif isinstance(obj, dict):
                for item in obj.values():
                    d = _first_tensor_device(item)
                    if d is not None:
                        return d
            return None

        caller_dev = _first_tensor_device(args) or _first_tensor_device(kwargs)

        if _can_move_to_device(shard0_dev) and shard0_dev.type != "cpu":
            has_cpu_weight = any(
                t.device.type == "cpu" and not getattr(t, "is_meta", False)
                for t in list(shard0.parameters()) + list(shard0.buffers())
            )
            if has_cpu_weight:
                self.load_shards_to_devices()

        actual_dev = shard0_dev
        for t in list(shard0.parameters()) + list(shard0.buffers()):
            if not getattr(t, "is_meta", False):
                actual_dev = t.device
                break

        def _move_obj(obj, dst):
            if torch.is_tensor(obj):
                return obj.to(dst) if obj.device != dst else obj
            if isinstance(obj, tuple):
                return tuple(_move_obj(v, dst) for v in obj)
            if isinstance(obj, list):
                return [_move_obj(v, dst) for v in obj]
            if isinstance(obj, dict):
                return {k: _move_obj(v, dst) for k, v in obj.items()}
            return obj

        m_args = _move_obj(args, actual_dev)
        m_kwargs = _move_obj(kwargs, actual_dev)
        out = shard0.preprocess_text_embeds(*m_args, **m_kwargs)
        if caller_dev is not None and caller_dev != actual_dev:
            out = _move_obj(out, caller_dev)
        return out

    def preprocess_refs(self, refs, transformer_options={}) -> TPShardedRefKV:
        """MOSSImage sharded reference KV precomputation in lockstep across all K ranks."""
        broadcasted = self.tp_group.broadcast_payload((refs, transformer_options), src_rank=0)
        if len(set(self.devices)) < self.world_size:
            broadcasted = [_clone_payload_tensors(b) for b in broadcasted]
        outputs = self._dispatch_lockstep(lambda r: self.shards[r].preprocess_refs(broadcasted[r][0], broadcasted[r][1]))
        return TPShardedRefKV(outputs)

    def preprocess_conds(self, context, ref_latents=None, vec_target=None, transformer_options={}):
        """Flux3 early conditioning blocks in lockstep across all K ranks."""
        broadcasted = self.tp_group.broadcast_payload((context, ref_latents, vec_target, transformer_options), src_rank=0)
        if len(set(self.devices)) < self.world_size:
            broadcasted = [_clone_payload_tensors(b) for b in broadcasted]
        outputs = self._dispatch_lockstep(
            lambda r: self.shards[r].preprocess_conds(
                broadcasted[r][0], broadcasted[r][1], broadcasted[r][2], broadcasted[r][3]
            )
        )
        return outputs[0]


class TPTextEncoderWrapper(TPModelWrapper):
    """Single-process Tensor Parallel wrapper for standalone LLM Text Encoder backbones.

    Supports both ``encode_token_weights`` (prefill + ``intermediate_output``) and
    autoregressive ``.generate()`` with rank-local ``TPShardedKVCache``.
    """

    def __init__(
        self,
        orig_model: nn.Module,
        shards: list[nn.Module],
        tp_group: tp_comm.TPGroup,
        tp_plan: TPPlan,
        *,
        target_owner: Any = None,
        target_attr: str = "model",
        wrapper_parent: Any = None,
    ):
        super().__init__(
            orig_model,
            shards,
            tp_group,
            tp_plan,
            target_owner=target_owner,
            target_attr=target_attr,
        )
        object.__setattr__(self, "_wrapper_parent", wrapper_parent)
        object.__setattr__(self, "_orig_parent_init_kv_cache", None)
        object.__setattr__(self, "_had_inst_parent_init_kv_cache", False)
        object.__setattr__(self, "_tp_parent_init_kv_bound", None)
        object.__setattr__(self, "graph_dynamic_vbar_blocks", False)
        object.__setattr__(self, "prefetch_dynamic_vbars", False)

    @property
    def embed_tokens(self):
        return self.shards[0].embed_tokens

    @property
    def norm(self):
        return getattr(self.shards[0], "norm", None)

    @property
    def lm_head(self):
        if hasattr(self.shards[0], "lm_head"):
            return self.shards[0].lm_head
        raise AttributeError("lm_head")

    @property
    def config(self):
        return self.orig_model.config

    def init_kv_cache(self, batch, capacity, device, dtype):
        caches = []
        for r, shard in enumerate(self.shards):
            dev_r = self.devices[r] if _can_move_to_device(self.devices[r]) else device
            caches.append(shard.init_kv_cache(batch, capacity, dev_r, dtype))
        return TPShardedKVCache(caches)

    def get_past_len(self, past_key_values):
        if isinstance(past_key_values, TPShardedKVCache):
            return self.shards[0].get_past_len(past_key_values._rank_list(0))
        return self.shards[0].get_past_len(past_key_values)

    def install_target(self) -> None:
        super().install_target()
        parent = self._wrapper_parent
        bound = self._tp_parent_init_kv_bound
        if parent is not None and bound is not None:
            parent.init_kv_cache = bound

    def restore_target(self) -> None:
        super().restore_target()
        parent = self._wrapper_parent
        if parent is not None and self._orig_parent_init_kv_cache is not None:
            if self._had_inst_parent_init_kv_cache:
                parent.init_kv_cache = self._orig_parent_init_kv_cache
            elif "init_kv_cache" in parent.__dict__:
                del parent.__dict__["init_kv_cache"]

    def release_shards(self) -> None:
        super().release_shards()
        object.__setattr__(self, "_wrapper_parent", None)
        object.__setattr__(self, "_orig_parent_init_kv_cache", None)
        object.__setattr__(self, "_had_inst_parent_init_kv_cache", False)
        object.__setattr__(self, "_tp_parent_init_kv_bound", None)

    def forward(self, *args, **kwargs):
        raw_pkv = kwargs.get("past_key_values", None)
        clean_kwargs = kwargs
        sharded_pkv: list[Any] | None = None
        want_wrap_pkv = False

        if raw_pkv is not None:
            clean_kwargs = dict(kwargs)
            clean_kwargs.pop("past_key_values", None)
            want_wrap_pkv = True
            if isinstance(raw_pkv, TPShardedKVCache):
                sharded_pkv = [raw_pkv._rank_list(r) for r in range(self.world_size)]
            elif isinstance(raw_pkv, (list, tuple)) and len(raw_pkv) == 0:
                sharded_pkv = [[] for _ in range(self.world_size)]
            else:
                sharded_pkv = [raw_pkv for _ in range(self.world_size)]

        broadcasted = self.tp_group.broadcast_payload((args, clean_kwargs), src_rank=0)
        if len(set(self.devices)) < self.world_size:
            broadcasted = [_clone_payload_tensors(b) for b in broadcasted]
        rank_args = [b[0] for b in broadcasted]
        rank_kwargs = [b[1] for b in broadcasted]
        if sharded_pkv is not None:
            for r in range(self.world_size):
                rank_kwargs[r]["past_key_values"] = sharded_pkv[r]

        outputs = self._dispatch_lockstep(lambda r: self.shards[r](*rank_args[r], **rank_kwargs[r]))
        out0 = outputs[0]
        if want_wrap_pkv and isinstance(out0, tuple) and len(out0) == 3:
            per_rank_next_kv = [o[2] for o in outputs]
            return (out0[0], out0[1], TPShardedKVCache(per_rank_next_kv))
        return out0


# ---------------------------------------------------------------------------
# 8. Planner + Builder Orchestration
# ---------------------------------------------------------------------------


class _TPUnsupportedPlanError(RuntimeError):
    """Raised internally when a model's quantization alignment cannot satisfy TP slicing."""


def _check_asym_w4a8_alignment(root: nn.Module, part: tp_slicer.TPPartition) -> str | None:
    """Return an error reason if any AsymW4A8Int8Layout weight cannot align with *part*."""
    req = 1
    for mod in root.modules():
        w = getattr(mod, "weight", None)
        if not isinstance(w, QuantizedTensor) or str(getattr(w, "_layout_cls", "")) != "AsymW4A8Int8Layout":
            continue
        params = getattr(w, "_params", None)
        if params is None:
            continue
        if getattr(params, "transposed", False):
            return "transposed AsymW4A8Int8Layout weight cannot be TP-sliced"
        convrot_gs = int(getattr(params, "convrot_groupsize", 256) or 256)
        gs = int(getattr(params, "group_size", 16) or 16)
        qdata = w._qdata
        _n, k = params.orig_shape
        plane_align = 64
        if not getattr(params, "mma_packed", False) and qdata.ndim == 2 and k > 0:
            if qdata.shape[1] * 8 == k * 4:
                plane_align = 16
            elif qdata.shape[1] * 8 == k * 6:
                plane_align = 32
        mod_req = math.lcm(convrot_gs, gs, plane_align)
        if mod_req > req:
            req = mod_req
    if req > 1:
        for lo, hi in part.hidden_ranges():
            if lo % req != 0 or hi % req != 0:
                return f"AsymW4A8Int8Layout attention split ({lo}, {hi}) not aligned to {req}"
        for lo, hi in part.ffn_ranges:
            if lo % req != 0 or hi % req != 0:
                return f"AsymW4A8Int8Layout FFN split ({lo}, {hi}) not aligned to {req}"
    return None


def _build_diffusion_tp_shards(
    dm: nn.Module,
    family: str,
    devices: list[torch.device],
    tp_group: tp_comm.TPGroup,
    *,
    balance_mode: str,
    device_weights: list[float] | None,
    prefix: str,
    patches: dict[str, list[Any]],
    sdnq_sidechannel: dict[str, list[tuple]],
) -> tuple[list[nn.Module], TPPlan]:
    q_formats = _collect_quant_formats(dm)
    weights = _infer_device_weights(devices, balance_mode, device_weights)

    def _plan(num_heads: int, head_dim: int, ffn_dim: int, num_kv_heads: int | None = None) -> tp_slicer.TPPartition:
        return tp_slicer.TPPlanner.plan_partition(
            devices,
            num_heads=num_heads,
            head_dim=head_dim,
            ffn_dim=ffn_dim,
            num_kv_heads=num_kv_heads,
            balance_mode=balance_mode,
            device_weights=weights,
            quant_formats=q_formats,
        )

    extra_parts: dict[str, Any] = {}
    if family == "moss":
        b0 = dm.layers[0]
        num_heads = int(b0.num_heads)
        dim = int(b0.proj["o"].out_features)
        head_dim = dim // num_heads
        ffn_dim = int(b0.proj["ffn_down"].in_features)
        part = _plan(num_heads, head_dim, ffn_dim)
    elif family == "flux":
        num_heads = int(dm.num_heads)
        dim = int(dm.hidden_size)
        head_dim = dim // num_heads
        if len(dm.double_blocks) > 0:
            mlp = dm.double_blocks[0].img_mlp
            ffn_dim = int(mlp.intermediate_size if hasattr(mlp, "intermediate_size") else mlp[2].in_features)
        else:
            ffn_dim = int(dm.single_blocks[0].mlp_hidden_dim)
        part = _plan(num_heads, head_dim, ffn_dim)
    elif family == "flux3":
        b0 = dm.single_blocks[0]
        num_heads = int(b0.num_heads)
        dim = int(b0.attn_out.out_features)
        head_dim = dim // num_heads
        ffn_dim = int(b0.mlp_out.in_features)
        part = _plan(num_heads, head_dim, ffn_dim)
    elif family == "qwen_image":
        b0 = dm.transformer_blocks[0]
        num_heads = int(b0.attn.heads)
        head_dim = int(b0.attn.dim_head)
        ffn_dim = int(b0.img_mlp.net[2].in_features)
        part = _plan(num_heads, head_dim, ffn_dim)
    elif family == "qwen_image21":
        b0 = dm.transformer_blocks[0]
        num_heads = int(b0.attn.heads)
        head_dim = int(b0.attn.to_q.out_features) // num_heads
        ffn_dim = int(b0.img_mlp.out.in_features)
        part = _plan(num_heads, head_dim, ffn_dim)
    elif family == "krea2":
        b0 = dm.blocks[0]
        num_heads = int(b0.attn.heads)
        num_kv_heads = int(b0.attn.kvheads)
        head_dim = int(b0.attn.headdim)
        ffn_dim = int(b0.mlp.down.in_features if hasattr(b0.mlp, "down") else b0.mlp.w2.in_features)
        part = _plan(num_heads, head_dim, ffn_dim, num_kv_heads=num_kv_heads)
    elif family == "anima":
        b0 = dm.blocks[0]
        num_heads = int(b0.self_attn.n_heads)
        head_dim = int(b0.self_attn.head_dim)
        ffn_dim = int(b0.mlp.layer2.in_features)
        part = _plan(num_heads, head_dim, ffn_dim)
    elif family == "wan":
        num_heads = int(dm.num_heads)
        dim = int(dm.dim)
        head_dim = dim // num_heads
        ffn_dim = int(dm.ffn_dim)
        part = _plan(num_heads, head_dim, ffn_dim)
    elif family in ("ltxv", "ltxav"):
        b0 = dm.transformer_blocks[0]
        v_heads = int(dm.num_attention_heads)
        vd_head = int(dm.attention_head_dim)
        v_ffn = int(b0.ff.net[2].in_features)
        part = _plan(v_heads, vd_head, v_ffn)
        if family == "ltxav":
            a_heads = int(dm.audio_num_attention_heads)
            ad_head = int(dm.audio_attention_head_dim)
            a_ffn = int(b0.audio_ff.net[2].in_features)
            extra_parts["audio"] = _plan(a_heads, ad_head, a_ffn)
    elif family == "ideogram4":
        b0 = dm.layers[0]
        num_heads = int(b0.attention.num_heads)
        head_dim = int(b0.attention.head_dim)
        ffn_dim = int(b0.feed_forward.w1.out_features)
        part = _plan(num_heads, head_dim, ffn_dim, num_kv_heads=num_heads)
    elif family == "minimax_h3":
        b0 = dm.blocks[0]
        num_heads = int(b0.attn.heads)
        head_dim = int(b0.attn.head_dim)
        ffn_dim = int(b0.mlp.fc2.in_features)
        part = _plan(num_heads, head_dim, ffn_dim, num_kv_heads=num_heads)
    else:
        raise ValueError(f"Unsupported TP diffusion family: {family!r}")

    w4a8_err = _check_asym_w4a8_alignment(dm, part)
    if w4a8_err is not None:
        raise _TPUnsupportedPlanError(w4a8_err)

    shards: list[nn.Module] = []
    device_bytes: dict[torch.device, int] = {}
    with torch.no_grad():
        for r, dev_r in enumerate(devices):
            shard, orig_ids = _clone_module_skeleton(dm)
            ctx = _ShardBuildCtx(
                rank=r,
                world_size=len(devices),
                group_id=tp_group.group_id,
                prefix=prefix,
                patches=patches,
                sdnq_sidechannel=sdnq_sidechannel,
            )
            if family == "moss":
                _shard_moss_rank(shard, part, ctx)
            elif family == "flux":
                _shard_flux_rank(shard, part, ctx)
            elif family == "flux3":
                _shard_flux3_rank(shard, part, ctx)
            elif family == "qwen_image":
                _shard_qwen_image_rank(shard, part, ctx)
            elif family == "qwen_image21":
                _shard_qwen_image21_rank(shard, part, ctx)
            elif family == "krea2":
                _shard_krea2_rank(shard, part, ctx)
            elif family == "anima":
                _shard_anima_rank(shard, part, ctx)
            elif family == "wan":
                _shard_wan_rank(shard, part, ctx)
            elif family in ("ltxv", "ltxav"):
                _shard_ltx_rank(shard, part, extra_parts.get("audio"), ctx)
            elif family == "ideogram4":
                _shard_ideogram4_rank(shard, part, ctx)
            elif family == "minimax_h3":
                _shard_minimax_h3_rank(shard, part, ctx)

            _apply_replicated_patches(shard, ctx)
            _isolate_and_move_shard(shard, dev_r, orig_ids, move_to_target=True)
            shard._is_tp_shard = True
            if hasattr(shard, "graph_dynamic_vbar_blocks"):
                shard.graph_dynamic_vbar_blocks = False
            if hasattr(shard, "prefetch_dynamic_vbars"):
                shard.prefetch_dynamic_vbars = False
            shards.append(shard)
            device_bytes[dev_r] = device_bytes.get(dev_r, 0) + _module_nbytes(shard)

    plan = TPPlan(
        devices=list(devices),
        world_size=len(devices),
        family=family,
        partition=part,
        device_bytes=device_bytes,
        balance_mode=balance_mode,
        backend=tp_group.backend,
        extra_partitions=extra_parts,
    )
    return shards, plan


def _build_te_tp_shards(
    backbone: nn.Module,
    family: str,
    devices: list[torch.device],
    tp_group: tp_comm.TPGroup,
    *,
    balance_mode: str,
    device_weights: list[float] | None,
    prefix: str,
    patches: dict[str, list[Any]],
    sdnq_sidechannel: dict[str, list[tuple]],
) -> tuple[list[nn.Module], TPPlan]:
    q_formats = _collect_quant_formats(backbone)
    weights = _infer_device_weights(devices, balance_mode, device_weights)

    def _plan(num_heads: int, head_dim: int, ffn_dim: int, num_kv_heads: int | None = None) -> tp_slicer.TPPartition:
        return tp_slicer.TPPlanner.plan_partition(
            devices,
            num_heads=num_heads,
            head_dim=head_dim,
            ffn_dim=ffn_dim,
            num_kv_heads=num_kv_heads,
            balance_mode=balance_mode,
            device_weights=weights,
            quant_formats=q_formats,
        )

    cfg = backbone.config
    extra_parts: dict[str, Any] = {}
    if family == "llama":
        part = _plan(int(cfg.num_attention_heads), int(cfg.head_dim), int(cfg.intermediate_size), num_kv_heads=int(cfg.num_key_value_heads))
    elif family == "qwen35":
        part = _plan(int(cfg.num_attention_heads), int(cfg.head_dim), int(cfg.intermediate_size), num_kv_heads=int(cfg.num_key_value_heads))
        has_lin = any(getattr(layer, "layer_type", None) == "linear_attention" for layer in backbone.layers)
        if has_lin:
            extra_parts["linear_attn"] = _plan(
                int(cfg.linear_num_value_heads),
                int(cfg.linear_value_head_dim),
                int(cfg.intermediate_size),
                num_kv_heads=int(cfg.linear_num_key_heads),
            )
    elif family == "gemma4":
        part_cache: dict[tuple[int, int, int, int], tp_slicer.TPPartition] = {}
        layer_parts: list[tp_slicer.TPPartition] = []
        for layer in backbone.layers:
            attn = layer.self_attn
            ffn_dim = int(layer.mlp.down_proj.in_features)
            key = (int(attn.num_heads), int(attn.num_kv_heads), int(attn.head_dim), ffn_dim)
            if key not in part_cache:
                part_cache[key] = _plan(key[0], key[2], key[3], num_kv_heads=key[1])
            layer_parts.append(part_cache[key])
        part = layer_parts[0]
        extra_parts["layer_parts"] = layer_parts
    elif family == "muse_glimmer":
        part = _plan(int(cfg.num_attention_heads), int(cfg.head_dim), int(cfg.intermediate_size), num_kv_heads=int(cfg.num_key_value_heads))
    else:
        raise ValueError(f"Unsupported TP TE family: {family!r}")

    w4a8_err = _check_asym_w4a8_alignment(backbone, part)
    if w4a8_err is not None:
        raise _TPUnsupportedPlanError(w4a8_err)

    shards: list[nn.Module] = []
    device_bytes: dict[torch.device, int] = {}
    with torch.no_grad():
        for r, dev_r in enumerate(devices):
            shard, orig_ids = _clone_module_skeleton(backbone)
            ctx = _ShardBuildCtx(
                rank=r,
                world_size=len(devices),
                group_id=tp_group.group_id,
                prefix=prefix,
                patches=patches,
                sdnq_sidechannel=sdnq_sidechannel,
            )
            if family == "llama":
                _shard_llama_rank(shard, part, ctx)
            elif family == "qwen35":
                _shard_qwen35_rank(shard, part, extra_parts.get("linear_attn"), ctx)
            elif family == "gemma4":
                _shard_gemma4_rank(shard, extra_parts["layer_parts"], ctx)
            elif family == "muse_glimmer":
                _shard_muse_glimmer_rank(shard, part, ctx)

            _apply_replicated_patches(shard, ctx)
            _isolate_and_move_shard(shard, dev_r, orig_ids, move_to_target=True)
            shard._is_tp_shard = True
            if hasattr(shard, "graph_dynamic_vbar_blocks"):
                shard.graph_dynamic_vbar_blocks = False
            if hasattr(shard, "prefetch_dynamic_vbars"):
                shard.prefetch_dynamic_vbars = False
            shards.append(shard)
            device_bytes[dev_r] = device_bytes.get(dev_r, 0) + _module_nbytes(shard)

    plan = TPPlan(
        devices=list(devices),
        world_size=len(devices),
        family=family,
        partition=part,
        device_bytes=device_bytes,
        balance_mode=balance_mode,
        backend=tp_group.backend,
        extra_partitions=extra_parts,
    )
    return shards, plan


# ---------------------------------------------------------------------------
# 9. Public Entrypoints: apply_tensor_parallel, apply_te_tensor_parallel, unshard_tp_model
# ---------------------------------------------------------------------------


def _extract_sdnq_sidechannel(patcher: Any) -> dict[str, list[tuple]]:
    if patcher is None:
        return {}
    try:
        from modules_forge import sdnq_ops

        return sdnq_ops.get_sidechannel_loras(patcher)
    except Exception:
        return {}


def _attach_tp_lifecycle_callbacks(patcher: Any, wrapper: TPModelWrapper) -> None:
    def _on_pre_run(cur_patcher: Any) -> None:
        w = getattr(cur_patcher, "tp_wrapper", None) or (getattr(cur_patcher, "model_options", None) or {}).get("tp_wrapper") or wrapper
        if callable(getattr(w, "claim_session", None)):
            w.claim_session(cur_patcher)
        w.install_target()
        w.start_pool()

    def _on_cleanup(cur_patcher: Any) -> None:
        w = getattr(cur_patcher, "tp_wrapper", None) or (getattr(cur_patcher, "model_options", None) or {}).get("tp_wrapper") or wrapper
        if callable(getattr(w, "is_session_owner", None)) and not w.is_session_owner(cur_patcher):
            return
        try:
            plan = getattr(cur_patcher, "tp_plan", None) or getattr(w, "plan", None)
            active_devs = None
            if plan is not None and callable(getattr(plan, "active_devices", None)):
                active_devs = plan.active_devices()
            if not active_devs:
                active_devs = getattr(w, "devices", None)
            if active_devs and len(active_devs) >= 2:
                from modules_forge import multigpu as _mg

                _mg._log_multigpu_vram_summary("post_sample", active_devs)
        except Exception:
            pass
        w.stop_pool()

    def _on_detach(cur_patcher: Any, unpatch_all: bool = True) -> None:
        w = getattr(cur_patcher, "tp_wrapper", None) or (getattr(cur_patcher, "model_options", None) or {}).get("tp_wrapper") or wrapper
        if not unpatch_all and callable(getattr(w, "is_session_owner", None)) and not w.is_session_owner(cur_patcher):
            return
        w.stop_pool()
        w.restore_target()

    if callable(getattr(patcher, "remove_callbacks_with_key", None)):
        patcher.remove_callbacks_with_key(CallbacksMP.ON_PRE_RUN, TP_CALLBACK_KEY)
        patcher.remove_callbacks_with_key(CallbacksMP.ON_CLEANUP, TP_CALLBACK_KEY)
        patcher.remove_callbacks_with_key(CallbacksMP.ON_DETACH, TP_CALLBACK_KEY)

    if callable(getattr(patcher, "add_callback_with_key", None)):
        patcher.add_callback_with_key(CallbacksMP.ON_PRE_RUN, TP_CALLBACK_KEY, _on_pre_run)
        patcher.add_callback_with_key(CallbacksMP.ON_CLEANUP, TP_CALLBACK_KEY, _on_cleanup)
        patcher.add_callback_with_key(CallbacksMP.ON_DETACH, TP_CALLBACK_KEY, _on_detach)


def apply_tensor_parallel(
    patcher: Any,
    devices: list[torch.device],
    *,
    balance_mode: str = "auto",
    device_weights: list[float] | None = None,
    force_comm_backend: str | None = None,
    p: Any = None,
):
    """Shard a supported diffusion DiT *patcher* across *devices* using Tier 3 Tensor Parallelism.

    Returns a cloned ``ModelPatcher`` wired with ``tp_wrapper`` and ``tp_plan``, or
    ``None`` if unsupported or fewer than 2 devices are provided. Never mutates the
    original pristine ``diffusion_model`` weights.
    """
    if patcher is None:
        return None
    norm_devices = _normalize_devices(devices)
    if len(norm_devices) < 2:
        return None
    family = detect_tp_diffusion_family(patcher)
    if family is None:
        return None
    _ensure_tp_runtime_hooks()

    eff_balance = balance_mode
    if p is not None and getattr(p, "multigpu_tp_balance", None) is not None:
        try:
            from modules_forge import multigpu

            eff_balance = multigpu.normalize_tp_balance(getattr(p, "multigpu_tp_balance"))
        except Exception:
            eff_balance = str(getattr(p, "multigpu_tp_balance"))

    target_patcher = patcher
    if callable(getattr(patcher, "is_dynamic", None)) and patcher.is_dynamic():
        from modules_forge import multigpu

        target_patcher = multigpu.ensure_classic_patcher_for_sharding(patcher)

    cloned = target_patcher.clone() if callable(getattr(target_patcher, "clone", None)) else copy.copy(target_patcher)
    if hasattr(target_patcher, "attention_kernel"):
        cloned.attention_kernel = target_patcher.attention_kernel
    dm = _extract_diffusion_model(cloned)
    if dm is None:
        return None

    prefix = _get_diffusion_prefix(cloned, dm)
    patches = dict(getattr(cloned, "patches", None) or {})
    sdnq_sc = _extract_sdnq_sidechannel(cloned)
    tp_group = tp_comm.create_tp_group(norm_devices, force_backend=force_comm_backend)

    try:
        shards, plan = _build_diffusion_tp_shards(
            dm,
            family,
            norm_devices,
            tp_group,
            balance_mode=eff_balance,
            device_weights=device_weights,
            prefix=prefix,
            patches=patches,
            sdnq_sidechannel=sdnq_sc,
        )
    except _TPUnsupportedPlanError as exc:
        tp_group.shutdown()
        logger.warning("Tensor Parallel (Tier 3) skipped for %s: %s", family, exc)
        return None

    owner = getattr(cloned, "model", None)
    has_dm_attr = owner is not None and hasattr(owner, "diffusion_model")
    wrapper = TPModelWrapper(
        dm,
        shards,
        tp_group,
        plan,
        target_owner=owner if has_dm_attr else None,
        target_attr="diffusion_model" if has_dm_attr else "",
    )

    cloned.tp_wrapper = wrapper
    cloned.tp_plan = plan
    cloned.shard_plan = None
    cloned.load_device = norm_devices[0]
    wrapper.claim_session(cloned)
    if isinstance(getattr(cloned, "model_options", None), dict):
        cloned.model_options["tp_wrapper"] = wrapper
        cloned.model_options["tp_plan"] = plan

    if has_dm_attr:
        if callable(getattr(cloned, "add_object_patch", None)):
            cloned.add_object_patch("diffusion_model", wrapper)
        if isinstance(getattr(cloned, "object_patches_backup", None), dict):
            cloned.object_patches_backup.setdefault("diffusion_model", dm)
        owner.diffusion_model = wrapper
    elif isinstance(cloned, nn.Module):
        return wrapper

    _attach_tp_lifecycle_callbacks(cloned, wrapper)

    logger.info(
        "Tensor Parallel (Tier 3): family=%s backend=%s devices=%s heads=%s ffn=%s",
        family,
        tp_group.backend,
        [str(d) for d in norm_devices],
        plan.partition.head_splits,
        plan.partition.ffn_splits,
    )
    return cloned


def apply_te_tensor_parallel(
    clip: Any,
    devices: list[torch.device],
    *,
    balance_mode: str = "auto",
    device_weights: list[float] | None = None,
    force_comm_backend: str | None = None,
    family: Any = None,
):
    """Shard a standalone LLM Text Encoder CLIP wrapper across *devices* using Tier 3 TP.

    Returns a cloned CLIP wrapper wired with ``TPTextEncoderWrapper``, or ``None`` if
    unsupported (allowing ``multigpu.apply_te_sharding`` in ``auto`` mode to fall back
    cleanly to Pipeline Parallelism).
    """
    del family
    if clip is None:
        return None
    norm_devices = _normalize_devices(devices)
    if len(norm_devices) < 2:
        return None

    te_family = detect_tp_te_family(clip)
    if te_family is None:
        return None
    _ensure_tp_runtime_hooks()

    if callable(getattr(clip, "clone", None)):
        new_clip = clip.clone()
    else:
        new_clip = copy.copy(clip)
        if getattr(clip, "patcher", None) is not None and callable(getattr(clip.patcher, "clone", None)):
            new_clip.patcher = clip.patcher.clone()

    patcher = getattr(new_clip, "patcher", None)
    if patcher is not None and callable(getattr(patcher, "is_dynamic", None)) and patcher.is_dynamic():
        from modules_forge import multigpu

        classic_patcher = multigpu.ensure_classic_patcher_for_sharding(patcher)
        if classic_patcher is not patcher:
            new_clip.patcher = classic_patcher
            if hasattr(new_clip, "cond_stage_model"):
                new_clip.cond_stage_model = classic_patcher.model
            patcher = classic_patcher

    root, backbone_path, backbone = _find_te_backbone(new_clip)
    if root is None or backbone is None:
        return None

    parent_mod, attr_name = _find_parent_and_attr(root, backbone_path)
    prefix = f"{backbone_path}." if backbone_path else ""
    patches = dict(getattr(patcher, "patches", None) or {}) if patcher is not None else {}
    sdnq_sc = _extract_sdnq_sidechannel(patcher)
    tp_group = tp_comm.create_tp_group(norm_devices, force_backend=force_comm_backend)

    try:
        shards, plan = _build_te_tp_shards(
            backbone,
            te_family,
            norm_devices,
            tp_group,
            balance_mode=balance_mode,
            device_weights=device_weights,
            prefix=prefix,
            patches=patches,
            sdnq_sidechannel=sdnq_sc,
        )
    except _TPUnsupportedPlanError as exc:
        tp_group.shutdown()
        logger.warning("Tensor Parallel TE (Tier 3) skipped for %s: %s", te_family, exc)
        return None

    wrapper = TPTextEncoderWrapper(
        backbone,
        shards,
        tp_group,
        plan,
        target_owner=parent_mod,
        target_attr=attr_name,
        wrapper_parent=parent_mod,
    )

    if parent_mod is not None and attr_name:
        if patcher is not None and callable(getattr(patcher, "add_object_patch", None)):
            patcher.add_object_patch(backbone_path, wrapper)
        if patcher is not None and isinstance(getattr(patcher, "object_patches_backup", None), dict):
            patcher.object_patches_backup.setdefault(backbone_path, backbone)
        setattr(parent_mod, attr_name, wrapper)

        # Wrap wrapper-level init_kv_cache (Gemma4Base / Qwen35 / MuseGlimmer) so .generate() allocates per-rank caches.
        if hasattr(parent_mod, "init_kv_cache") and type(parent_mod).init_kv_cache is not object:
            had_inst = "init_kv_cache" in parent_mod.__dict__
            orig_init_kv = parent_mod.init_kv_cache
            object.__setattr__(wrapper, "_had_inst_parent_init_kv_cache", had_inst)
            object.__setattr__(wrapper, "_orig_parent_init_kv_cache", orig_init_kv)

            def _tp_parent_init_kv(self_p, batch, max_cache_len, device, execution_dtype, *a, **kw):
                per_rank = []
                saved = getattr(self_p, attr_name)
                try:
                    for r, shard_r in enumerate(wrapper.shards):
                        setattr(self_p, attr_name, shard_r)
                        dev_r = wrapper.devices[r] if _can_move_to_device(wrapper.devices[r]) else device
                        kv_obj = orig_init_kv(batch, max_cache_len, dev_r, execution_dtype, *a, **kw)
                        # Under TP, rank caches live directly on dev_r (not single-device dynamic model_state).
                        # Detaching WritableWeight meta storage lets kv.cast(dev_r) use the live dev_r buffers.
                        kv_list = kv_obj.caches if hasattr(kv_obj, "caches") else (kv_obj if isinstance(kv_obj, (list, tuple)) else [])
                        for kv in kv_list:
                            if hasattr(kv, "state_tensors"):
                                for _k, (owner_obj, attr_n) in kv.state_tensors().items():
                                    cur_t = getattr(owner_obj, attr_n, None)
                                    if torch.is_tensor(cur_t) and cur_t.is_meta:
                                        setattr(owner_obj, attr_n, torch.zeros(cur_t.shape, dtype=cur_t.dtype, device=dev_r))
                            if getattr(kv, "storage", None) is not None:
                                kv.storage = None
                        per_rank.append(kv_obj)
                finally:
                    setattr(self_p, attr_name, saved)
                return TPShardedKVCache(per_rank)

            bound_init_kv = types.MethodType(_tp_parent_init_kv, parent_mod)
            object.__setattr__(wrapper, "_tp_parent_init_kv_bound", bound_init_kv)
            parent_mod.init_kv_cache = bound_init_kv

    if patcher is not None:
        patcher.tp_wrapper = wrapper
        patcher.tp_plan = plan
        patcher.shard_plan = None
        patcher.load_device = norm_devices[0]
        wrapper.claim_session(patcher)
        if isinstance(getattr(patcher, "model_options", None), dict):
            patcher.model_options["tp_wrapper"] = wrapper
            patcher.model_options["tp_plan"] = plan
        _attach_tp_lifecycle_callbacks(patcher, wrapper)
    elif isinstance(new_clip, nn.Module) and not backbone_path:
        return wrapper

    logger.info(
        "Tensor Parallel TE (Tier 3): family=%s backend=%s devices=%s heads=%s kv=%s ffn=%s",
        te_family,
        tp_group.backend,
        [str(d) for d in norm_devices],
        plan.partition.head_splits,
        plan.partition.kv_splits,
        plan.partition.ffn_splits,
    )
    return new_clip


def unshard_tp_model(patcher: Any) -> None:
    """Tear down a Tier 3 TP wrapper, worker pool, and comms cleanly and restore original unsharded model."""
    if patcher is None:
        return

    # Support passing a CLIP wrapper, ModelPatcher, or TPModelWrapper directly.
    target = getattr(patcher, "patcher", None) if not hasattr(patcher, "tp_wrapper") else patcher
    if target is None:
        target = patcher

    wrapper = getattr(target, "tp_wrapper", None)
    opts = getattr(target, "model_options", None)
    if wrapper is None and isinstance(opts, dict):
        wrapper = opts.get("tp_wrapper")
    if wrapper is None and getattr(target, "_is_tp_wrapper", False):
        wrapper = target
    if wrapper is None:
        obj_patches_probe = getattr(target, "object_patches", None)
        if isinstance(obj_patches_probe, dict):
            for val in obj_patches_probe.values():
                if getattr(val, "_is_tp_wrapper", False):
                    wrapper = val
                    break

    if wrapper is not None:
        wrapper.stop_pool()
        if getattr(wrapper, "tp_group", None) is not None:
            try:
                wrapper.tp_group.shutdown()
            except Exception:
                pass
        if callable(getattr(wrapper, "release_shards", None)):
            wrapper.release_shards()
        else:
            wrapper.clear_compiled_ranks()
            wrapper.restore_target()

    if isinstance(opts, dict):
        opts.pop("tp_wrapper", None)
        opts.pop("tp_plan", None)
        prev_compile = opts.pop("_torch_compile_tp_ranks", None)
        if prev_compile is not None and callable(getattr(prev_compile, "clear", None)):
            prev_compile.clear()

    if callable(getattr(target, "remove_callbacks_with_key", None)):
        target.remove_callbacks_with_key(CallbacksMP.ON_PRE_RUN, TP_CALLBACK_KEY)
        target.remove_callbacks_with_key(CallbacksMP.ON_CLEANUP, TP_CALLBACK_KEY)
        target.remove_callbacks_with_key(CallbacksMP.ON_DETACH, TP_CALLBACK_KEY)

    obj_patches = getattr(target, "object_patches", None)
    obj_backup = getattr(target, "object_patches_backup", None)
    if isinstance(obj_patches, dict) and wrapper is not None:
        for k in [key for key, val in obj_patches.items() if val is wrapper or getattr(val, "_is_tp_wrapper", False)]:
            obj_patches.pop(k, None)
            if isinstance(obj_backup, dict):
                obj_backup.pop(k, None)

    if hasattr(target, "tp_wrapper"):
        target.tp_wrapper = None
    if hasattr(target, "tp_plan"):
        target.tp_plan = None
    if patcher is not target:
        if hasattr(patcher, "tp_wrapper"):
            patcher.tp_wrapper = None
        if hasattr(patcher, "tp_plan"):
            patcher.tp_plan = None

    inner_model = getattr(target, "model", None)
    if inner_model is not None:
        if getattr(inner_model, "_loaded_tp_wrapper", None) is wrapper:
            inner_model._loaded_tp_wrapper = None
            inner_model._loaded_tp_plan = None
        per_dev = getattr(inner_model, "model_loaded_weight_memory_per_device", None)
        if isinstance(per_dev, dict) and wrapper is not None:
            per_dev.clear()
        if hasattr(inner_model, "model_loaded_weight_memory") and wrapper is not None:
            inner_model.model_loaded_weight_memory = 0


__all__ = [
    "TP_CALLBACK_KEY",
    "ColumnParallelLinear",
    "RowParallelLinear",
    "TPShardedRMSNorm",
    "tp_sharded_qk_rms_norm",
    "TPPlan",
    "TPShardedRefKV",
    "TPShardedKVCache",
    "TPModelWrapper",
    "TPTextEncoderWrapper",
    "detect_tp_diffusion_family",
    "detect_tp_te_family",
    "supports_tp_diffusion",
    "supports_tp_text_encoder",
    "supports_model",
    "apply_tensor_parallel",
    "apply_te_tensor_parallel",
    "unshard_tp_model",
]
