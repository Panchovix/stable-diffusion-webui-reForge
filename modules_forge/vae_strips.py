# Pure-PyTorch horizontal strip decoder with RAM activation offload for
# batch-normalized 2D AutoencoderKL VAEs (including deeper decoders with
# ModuleList residual tails). Preserves exact full-image GroupNorm statistics
# and bottleneck self-attention without 2D tile color/saturation shifts.

import contextlib
import functools
import logging
import math
import threading

import torch

import comfy.model_management as model_management
import comfy.model_prefetch
import comfy.ops
import comfy.sd
from comfy.ldm.models.autoencoder import AutoencodingEngineLegacy
from comfy.ldm.modules.diffusionmodules.model import (
    Decoder,
    conv_carry_causal_3d,
    fused_norm_served,
    interpolate_up,
    nonlinearity,
)

_LOG = logging.getLogger(__name__)

DEFAULT_STRIP_HEIGHT = 128
MIN_STRIP_HEIGHT = 16
MAX_STRIP_HEIGHT = 1024

_STRIP_HOOK_STATE = threading.local()


def _strip_hook_bypassed() -> bool:
    return bool(getattr(_STRIP_HOOK_STATE, "bypass", False))


@contextlib.contextmanager
def _bypass_strip_hook():
    prev = _strip_hook_bypassed()
    _STRIP_HOOK_STATE.bypass = True
    try:
        yield
    finally:
        _STRIP_HOOK_STATE.bypass = prev


def strip_decode_mode() -> str:
    try:
        from modules import shared

        mode = getattr(shared.opts, "vae_strip_decode", "Automatic")
        if mode in ("Automatic", "Enabled", "Disabled"):
            return mode
    except Exception:
        pass
    return "Automatic"


def strip_decode_height() -> int:
    try:
        from modules import shared

        value = int(getattr(shared.opts, "vae_strip_height", DEFAULT_STRIP_HEIGHT))
        return max(MIN_STRIP_HEIGHT, min(MAX_STRIP_HEIGHT, value))
    except Exception:
        return DEFAULT_STRIP_HEIGHT


def supports_strip_decode(vae) -> bool:
    """Return True when vae is a 2D batch-normalized AutoencoderKL suitable for strip decoding."""
    model = getattr(vae, "first_stage_model", None)
    if (
        not isinstance(model, AutoencodingEngineLegacy)
        or getattr(model, "bn", None) is None
        or not isinstance(getattr(model, "decoder", None), Decoder)
    ):
        return False
    ps = getattr(model, "ps", None)
    if not isinstance(ps, (tuple, list)) or len(ps) != 2 or ps[0] < 1 or ps[1] < 1:
        return False
    decoder = model.decoder
    if getattr(decoder, "carried", False):
        return False
    for up in getattr(decoder, "up", ()):
        if len(getattr(up, "attn", ())) > 0:
            return False
    return True


def _get_strip_model_and_channels(vae):
    if not supports_strip_decode(vae):
        raise ValueError("VAE strip decoding requires a 2D batch-normalized AutoencoderKL.")
    model = vae.first_stage_model
    return model, model.decoder.ch


def _resnet_blocks(up):
    for block in up.block:
        # Deeper decoder extensions group extra blocks in a ModuleList in the final slot.
        if isinstance(block, torch.nn.ModuleList):
            yield from block
        else:
            yield block


def _conv_pad_h(conv) -> int:
    pad = getattr(conv, "padding", 0)
    if isinstance(pad, tuple):
        return int(pad[0])
    if isinstance(pad, int):
        return pad
    return 0


@contextlib.contextmanager
def _norm_weight_bias(norm, device, dtype):
    if hasattr(norm, "weight_function"):
        with comfy.ops.CastBiasWeightContext(
            norm,
            device=device,
            dtype=dtype,
            bias_dtype=dtype,
            offloadable=True,
        ) as (weight, bias):
            yield weight, bias
    else:
        weight = norm.weight.to(device=device, dtype=dtype) if norm.weight is not None else None
        bias = norm.bias.to(device=device, dtype=dtype) if norm.bias is not None else None
        yield weight, bias


def _run_upsample_strip(up_module, strip):
    scale_factor = up_module.scale_factor
    if isinstance(scale_factor, (int, float)):
        scale_factor = (scale_factor,) * (strip.ndim - 2)
    out = interpolate_up(strip, scale_factor)
    if getattr(up_module, "with_conv", False):
        out = up_module.conv(out)
    return out


def _make_strip_ops(strip_height, device, storage_device):
    def apply(x, operation, halo=0, scale=1, residual=None):
        height = x.shape[-2]
        step = max(1, strip_height // scale)
        out = residual
        for start in range(0, height, step):
            end = min(height, start + step)
            first = max(0, start - halo)
            strip = x[..., first:min(height, end + halo), :].to(device)
            strip = operation(strip).narrow(-2, (start - first) * scale, (end - start) * scale)
            if out is None:
                out = torch.empty(
                    (*strip.shape[:-2], height * scale, strip.shape[-1]),
                    device=storage_device,
                    dtype=strip.dtype,
                    memory_format=torch.channels_last,
                )
            dest = out[..., start * scale:end * scale, :]
            if residual is None:
                dest.copy_(strip)
            else:
                dest.add_(strip.to(storage_device))
        return out

    def normalized_conv(x, norm, activation, conv):
        height = x.shape[-2]
        if height <= strip_height:
            return apply(x, lambda strip: conv(activation(norm(strip))))

        # Accumulate exact full-image GroupNorm moments over disjoint rows (Chan/Welford merge).
        mean = 0.0
        variance_sum = 0.0
        for start in range(0, height, strip_height):
            end = min(height, start + strip_height)
            rows = end - start
            strip = x[..., start:end, :].to(device).float()
            variance, strip_mean = torch.var_mean(
                strip.unflatten(1, (norm.num_groups, -1)),
                dim=(2, 3, 4),
                correction=0,
            )
            delta = strip_mean - mean
            mean = mean + delta * (rows / end)
            variance_sum = variance_sum + variance * rows + delta.square() * (start * rows / end)
            del strip

        channels_per_group = x.shape[1] // norm.num_groups
        mean = mean.repeat_interleave(channels_per_group, dim=1)
        inv_std = (variance_sum / height + norm.eps).rsqrt().repeat_interleave(channels_per_group, dim=1)
        with _norm_weight_bias(norm, device=device, dtype=x.dtype) as (weight, bias):
            if weight is not None:
                scale = inv_std * weight.float()
            else:
                scale = inv_std
            if bias is not None:
                offset = torch.addcmul(bias.float(), scale, mean, value=-1)
            else:
                offset = -(scale * mean)
        scale = scale[..., None, None]
        offset = offset[..., None, None]

        def decode_strip(strip):
            normalized = torch.addcmul(offset, strip.float(), scale).to(strip.dtype)
            return conv(activation(normalized))

        return apply(x, decode_strip, halo=_conv_pad_h(conv))

    def run_resnet_block(x, block):
        residual = x
        h = normalized_conv(x, block.norm1, block.swish, block.conv1)
        h = normalized_conv(h, block.norm2, block.swish, block.conv2)
        if block.in_channels == block.out_channels:
            h.add_(residual)
        elif getattr(block, "use_conv_shortcut", False):
            h = apply(residual, block.conv_shortcut, halo=_conv_pad_h(block.conv_shortcut), residual=h)
        else:
            h = apply(residual, block.nin_shortcut, residual=h)
        return h

    return apply, normalized_conv, run_resnet_block


def _forward_strips(decoder, h, strip_height, device):
    storage_device = h.device
    apply, normalized_conv, run_resnet_block = _make_strip_ops(strip_height, device, storage_device)

    for i_level in reversed(range(decoder.num_resolutions)):
        up = decoder.up[i_level]
        for block in _resnet_blocks(up):
            h = run_resnet_block(h, block)
        if i_level != 0:
            up_mod = up.upsample
            halo = _conv_pad_h(up_mod.conv) if getattr(up_mod, "with_conv", False) else 0
            h = apply(h, lambda strip, m=up_mod: _run_upsample_strip(m, strip), halo=halo, scale=2)

    h = normalized_conv(h, decoder.norm_out, nonlinearity, decoder.conv_out)
    return h.tanh_() if decoder.tanh_out else h


def _decode_autoencoder_strips(model, z, strip_height, strip_device):
    s = torch.sqrt(
        model_management.cast_to(model.bn.running_var.view(1, -1, 1, 1), dtype=z.dtype, device=z.device)
        + model.bn_eps
    )
    m = model_management.cast_to(model.bn.running_mean.view(1, -1, 1, 1), dtype=z.dtype, device=z.device)
    z = z * s + m

    batch, channels, height, width = z.shape
    pi, pj = model.ps
    z = (
        z.reshape(batch, channels // (pi * pj), pi, pj, height, width)
        .permute(0, 1, 4, 2, 5, 3)
        .reshape(batch, channels // (pi * pj), height * pi, width * pj)
    )
    z = model.post_quant_conv(z)

    decoder = model.decoder
    device = z.device
    h = conv_carry_causal_3d([z], decoder.conv_in)

    # Run bottleneck blocks in pure PyTorch strips (single pass when <= strip_height)
    # while keeping mid.attn_1 over the full 1/8-resolution bottleneck.
    _, _, run_mid_block = _make_strip_ops(strip_height, device, device)
    h = run_mid_block(h, decoder.mid.block_1)
    h = decoder.mid.attn_1(h)
    h = run_mid_block(h, decoder.mid.block_2)

    h = h.to(device=strip_device, memory_format=torch.channels_last)
    return _forward_strips(decoder, h, strip_height, device)


def decode_strips_nchw(vae, samples, strip_height=None, offload_activations=True):
    """Decode a 4D latent batch into a processed BCHW image tensor using row strips."""
    from modules_forge import forge_memory

    vae.throw_exception_if_invalid()
    model, strip_decode_channels = _get_strip_model_and_channels(vae)
    if samples.ndim != 4 or samples.shape[1] != vae.latent_channels:
        raise ValueError(f"VAE strip decoding requires a 4D latent with {vae.latent_channels} channels.")

    if strip_height is None:
        strip_height = strip_decode_height()
    strip_height = int(strip_height)
    if strip_height < 1:
        raise ValueError("Strip height must be positive.")

    batch, channels, height, width = samples.shape
    ratio = vae.upscale_ratio
    # Bottleneck attention still runs over the full image at 1/8 output resolution.
    working_height = min(height, max(math.ceil(strip_height / ratio), math.ceil(height / 8)))
    memory_used = vae.memory_used_decode((1, channels, working_height, width), vae.vae_dtype)
    if fused_norm_served(vae.device, vae.vae_dtype):
        # Pure-PyTorch strips allocate an unfused normalization workspace for one strip.
        memory_used *= 4
    storage_device = torch.device("cpu") if offload_activations else vae.device
    if storage_device == vae.device:
        memory_used += (
            4
            * strip_decode_channels
            * height
            * width
            * (ratio ** 2)
            * model_management.dtype_size(vae.vae_dtype)
        )

    with forge_memory.match_inference_mode(vae), model_management.cuda_device_context(vae.device):
        with comfy.model_prefetch.pause_malloc_graph():
            vae.prepare_decode(samples.shape, memory_required=memory_used)
            images = torch.empty(
                (batch, vae.output_channels, height * ratio, width * ratio),
                device=vae.output_device,
                dtype=vae.vae_output_dtype(),
            )
        for i in range(batch):
            latent = samples[i:i + 1].to(device=vae.device, dtype=vae.vae_dtype)
            decoded = _decode_autoencoder_strips(
                model,
                latent,
                strip_height=strip_height,
                strip_device=storage_device,
            )
            images[i:i + 1].copy_(decoded)
            del decoded
        return vae.process_output(images)


def decode_strips(vae, samples, strip_height=None, offload_activations=True):
    """Decode a 4D latent batch into a processed BHWC image tensor using row strips."""
    return decode_strips_nchw(
        vae,
        samples,
        strip_height=strip_height,
        offload_activations=offload_activations,
    ).movedim(1, -1)


def decode_with_strips(vae, samples_in, strip_height=None, offload_activations=True):
    """Full VAE.decode()-compatible strip decode including seamless pad/crop and OOM strip halving."""
    vae.throw_exception_if_invalid()
    samples = samples_in
    if vae.latent_dim == 2 and samples.ndim == 5:
        samples = samples[:, :, 0]
    samples = vae.seamless_pad(samples, (-2, -1), 1)
    pixel_samples = _decode_strips_nchw_with_oom_retry(
        vae,
        samples,
        strip_height=strip_height,
        offload_activations=offload_activations,
    )
    pixel_samples = pixel_samples.to(vae.output_device).movedim(1, -1)
    return vae.seamless_crop(pixel_samples, (-3, -2), vae.spacial_compression_decode())


def decode_with_strips_or_tiled(
    vae,
    samples_in,
    *,
    tile_x=None,
    tile_y=None,
    overlap=None,
    strip_height=None,
    offload_activations=True,
):
    """Decode with RAM-offloaded strips and fall back once to 2D tiled decode if even MIN_STRIP_HEIGHT OOMs."""
    try:
        return decode_with_strips(
            vae,
            samples_in,
            strip_height=strip_height,
            offload_activations=offload_activations,
        )
    except Exception as exc:
        model_management.raise_non_oom(exc)
        _LOG.warning(
            "VAE strip decoding ran out of memory even at strip_height=%d; falling back to 2D tiled decode",
            MIN_STRIP_HEIGHT,
        )
    # Run cache release and fallback outside the except block so the exception
    # traceback does not retain local tensors from the last failed strip attempt.
    model_management.soft_empty_cache()
    with _bypass_strip_hook():
        return vae.decode_tiled(
            samples_in,
            tile_x=tile_x,
            tile_y=tile_y,
            overlap=overlap,
        )


def _decode_strips_nchw_with_oom_retry(vae, samples, strip_height=None, offload_activations=True):
    height = strip_decode_height() if strip_height is None else max(MIN_STRIP_HEIGHT, int(strip_height))
    while True:
        try:
            return decode_strips_nchw(
                vae,
                samples,
                strip_height=height,
                offload_activations=offload_activations,
            )
        except Exception as exc:
            model_management.raise_non_oom(exc)
            if height <= MIN_STRIP_HEIGHT:
                raise
            next_height = max(MIN_STRIP_HEIGHT, height // 2)
            _LOG.warning(
                "VAE strip decode ran out of memory at strip_height=%d; retrying with strip_height=%d",
                height,
                next_height,
            )
        model_management.soft_empty_cache()
        height = next_height


def install_strip_decode_hook():
    """Hook comfy.sd.VAE so 2D tiled/OOM fallback (or explicit Enabled mode) uses RAM-offloaded strip decoding."""
    vae_cls = comfy.sd.VAE

    if not getattr(vae_cls.decode_tiled_, "_reforge_strip_decode_hook", False):
        orig_decode_tiled_ = vae_cls.decode_tiled_

        @functools.wraps(orig_decode_tiled_)
        def _decode_tiled_with_strips(self, samples, tile_x=64, tile_y=64, overlap=16):
            if (
                not _strip_hook_bypassed()
                and strip_decode_mode() != "Disabled"
                and supports_strip_decode(self)
                and isinstance(samples, torch.Tensor)
                and samples.ndim == 4
                and samples.shape[1] == self.latent_channels
            ):
                height = strip_decode_height()
                _LOG.info(
                    "Using VAE strip decoding with RAM activation offload (strip_height=%d) instead of 2D tiled decode",
                    height,
                )
                try:
                    return _decode_strips_nchw_with_oom_retry(
                        self,
                        samples,
                        strip_height=height,
                        offload_activations=True,
                    )
                except Exception as exc:
                    model_management.raise_non_oom(exc)
                    _LOG.warning(
                        "VAE strip decoding ran out of memory even at strip_height=%d; falling back to 2D tiled decode",
                        MIN_STRIP_HEIGHT,
                    )
                model_management.soft_empty_cache()
            return orig_decode_tiled_(self, samples, tile_x=tile_x, tile_y=tile_y, overlap=overlap)

        _decode_tiled_with_strips._reforge_strip_decode_hook = True
        _decode_tiled_with_strips._orig_decode_tiled_ = orig_decode_tiled_
        vae_cls.decode_tiled_ = _decode_tiled_with_strips

    if not getattr(vae_cls.decode, "_reforge_strip_decode_hook", False):
        orig_decode = vae_cls.decode

        @functools.wraps(orig_decode)
        def _decode_with_optional_strips(self, samples_in, vae_options={}):
            if (
                not _strip_hook_bypassed()
                and strip_decode_mode() == "Enabled"
                and not vae_options
                and supports_strip_decode(self)
                and isinstance(samples_in, torch.Tensor)
            ):
                samples = samples_in
                if self.latent_dim == 2 and samples.ndim == 5:
                    samples = samples[:, :, 0]
                if samples.ndim == 4 and samples.shape[1] == self.latent_channels:
                    height = strip_decode_height()
                    try:
                        return decode_with_strips(
                            self,
                            samples_in,
                            strip_height=height,
                            offload_activations=True,
                        )
                    except Exception as exc:
                        model_management.raise_non_oom(exc)
                        _LOG.warning(
                            "VAE strip decoding ran out of memory even at strip_height=%d; falling back to standard decode",
                            MIN_STRIP_HEIGHT,
                        )
                    model_management.soft_empty_cache()
                    with _bypass_strip_hook():
                        return orig_decode(self, samples_in, vae_options=vae_options)
            return orig_decode(self, samples_in, vae_options=vae_options)

        _decode_with_optional_strips._reforge_strip_decode_hook = True
        _decode_with_optional_strips._orig_decode = orig_decode
        vae_cls.decode = _decode_with_optional_strips
