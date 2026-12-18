# Native loader for MOSSFET VAEs (FLUX.2 / MOSS-Image AutoencoderKL with deeper decoder).
# Adapted from https://huggingface.co/wertz6969/MOSSFET/blob/main/comfyui_mossfet.py
# Keeps vendored comfy/ untouched and preserves FLUX.2 packing, BN, fused_norm,
# tiling, reflective padding, and dynamic VRAM management.

import logging
import re

import torch
from torch import nn

import comfy.diffusers_convert
import comfy.model_management
import comfy.sd
from comfy.ldm.modules.diffusionmodules.model import ResnetBlock

_LOG = logging.getLogger(__name__)

_BASE_DEPTH = 3
_NUM_STAGES = 4
_DIFFUSERS_RESNET_RE = re.compile(r"decoder\.up_blocks\.([0-3])\.resnets\.(0|[1-9][0-9]*)\.(.+)")
_LDM_RESNET_RE = re.compile(r"decoder\.up\.([0-3])\.block\.([0-2])\.(.+)")
_REQUIRED_KEYS = (
    "bn.running_mean",
    "bn.running_var",
    "decoder.conv_in.weight",
    "post_quant_conv.weight",
)


def _entry_shape(val):
    if hasattr(val, "shape"):
        return tuple(val.shape)
    if isinstance(val, dict):
        shape = val.get("shape")
        return tuple(shape) if shape is not None else None
    return None


def is_mossfet_vae(sd_or_header) -> bool:
    """Return True if a state dict or safetensors header represents a MOSSFET FLUX.2 VAE."""
    if not isinstance(sd_or_header, dict):
        return False
    for key in _REQUIRED_KEYS:
        if key not in sd_or_header:
            return False
    conv_in_shape = _entry_shape(sd_or_header["decoder.conv_in.weight"])
    if conv_in_shape is None or len(conv_in_shape) != 4:
        return False
    for key in sd_or_header:
        match = _DIFFUSERS_RESNET_RE.fullmatch(key)
        if match is not None and int(match.group(2)) >= _BASE_DEPTH:
            return True
    return False


class _ResnetTail(nn.ModuleList):
    """Run the final stock ResnetBlock and all extra MOSSFET blocks before upsampling."""

    @property
    def out_channels(self):
        return self[-1].out_channels

    def forward(self, x, *args, **kwargs):
        for block in self:
            x = block(x, *args, **kwargs)
        return x


def split_weights(sd: dict):
    """Split a MOSSFET VAE state dict into LDM base weights, per-stage extra weights, and depths."""
    base = {}
    extra = [{} for _ in range(_NUM_STAGES)]
    indices = [set() for _ in range(_NUM_STAGES)]

    for key, tensor in sd.items():
        match = _DIFFUSERS_RESNET_RE.fullmatch(key)
        if match is not None:
            stage = int(match.group(1))
            block = int(match.group(2))
            indices[stage].add(block)
            if block >= _BASE_DEPTH:
                extra[stage][f"{block - _BASE_DEPTH}.{match.group(3)}"] = tensor
                continue
        else:
            ldm_match = _LDM_RESNET_RE.fullmatch(key)
            if ldm_match is not None:
                # Support pre-converted base weights paired with unconverted Diffusers extra blocks.
                stage = (_NUM_STAGES - 1) - int(ldm_match.group(1))
                block = int(ldm_match.group(2))
                indices[stage].add(block)
        base[key] = tensor

    depths = tuple(len(ids) for ids in indices)
    for stage, ids in enumerate(indices):
        if ids != set(range(len(ids))) or len(ids) < _BASE_DEPTH:
            raise ValueError(
                f"Incomplete MOSSFET VAE decoder at stage {stage}: expected contiguous residual "
                f"block indices starting at 0 (at least {_BASE_DEPTH}), found {sorted(ids)}."
            )
    if sum(depth - _BASE_DEPTH for depth in depths) <= 0:
        raise ValueError("Expected at least one extra MOSSFET decoder residual block (resnets.3+).")

    if "decoder.up_blocks.0.resnets.0.norm1.weight" in base:
        converted = comfy.diffusers_convert.convert_vae_state_dict(base)
        if len(converted) != len(base):
            raise ValueError("Failed to convert MOSSFET base FLUX.2 VAE state dict from Diffusers format.")
    else:
        converted = base

    missing_required = [k for k in _REQUIRED_KEYS if k not in converted]
    if missing_required:
        raise ValueError(f"Incomplete MOSSFET FLUX.2 VAE: missing required keys {missing_required}.")

    return converted, extra, depths


def build_vae(sd: dict, device=None, dtype=None, metadata=None) -> comfy.sd.VAE:
    """Build a full-depth MOSSFET VAE wrapped in ComfyUI's standard FLUX.2 VAE."""
    base, extra, depths = split_weights(sd)
    vae = comfy.sd.VAE(sd=base, device=device, dtype=dtype, metadata=metadata)
    vae.throw_exception_if_invalid()

    expected = set(vae.get_sd().keys())
    actual = set(base.keys())
    if expected != actual:
        raise ValueError(
            f"Incomplete MOSSFET VAE base weights. Missing {sorted(expected - actual)}, "
            f"unexpected {sorted(actual - expected)}."
        )

    decoder = getattr(vae.first_stage_model, "decoder", None)
    up_levels = getattr(decoder, "up", None)
    if up_levels is None or len(up_levels) != _NUM_STAGES:
        raise ValueError("Unexpected FLUX.2 decoder layout in ComfyUI.")

    is_dynamic = bool(getattr(vae, "patcher", None) is not None and vae.patcher.is_dynamic())

    # ComfyUI indexes decoder.up in reverse order relative to Diffusers decoder.up_blocks.
    for level, state, depth in zip(reversed(up_levels), extra, depths, strict=True):
        if len(level.block) != _BASE_DEPTH:
            raise ValueError(
                f"Unexpected FLUX.2 decoder stage depth {len(level.block)} (expected {_BASE_DEPTH})."
            )
        extra_count = depth - _BASE_DEPTH
        if extra_count <= 0:
            continue
        last = level.block[-1]
        blocks = nn.ModuleList(
            ResnetBlock(
                in_channels=last.out_channels,
                temb_channels=0,
                fused_norm=getattr(last, "fused_norm", False),
            )
            for _ in range(extra_count)
        ).to(vae.vae_dtype)
        comfy.model_management.archive_model_dtypes(blocks)
        blocks.load_state_dict(state, strict=True, assign=is_dynamic)
        if not is_dynamic:
            blocks.to(vae.vae_dtype)
        blocks.requires_grad_(False)
        level.block[-1] = _ResnetTail([last, *blocks]).eval()

    vae.first_stage_model.requires_grad_(False)
    vae.size = None
    total_size = vae.model_size()
    if getattr(vae, "patcher", None) is not None:
        vae.patcher.size = total_size

    extra_total = sum(d - _BASE_DEPTH for d in depths)
    msg = (
        f"MOSSFET VAE loaded: {len(sd)} tensors, {sum(depths)} decoder residual blocks "
        f"{list(depths)} (+{extra_total} extra), device={vae.device}, dtype={vae.vae_dtype}"
    )
    _LOG.info(msg)
    print(msg)
    return vae
