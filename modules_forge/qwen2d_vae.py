# Adapted from https://github.com/Anzhc/anzhc-qwen2d-comfyui/blob/main/qwen2d_arch.py

import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.sd
import comfy.storage

ops = comfy.ops.disable_weight_init

_QWEN2D_REQUIRED_KEYS = (
    "decoder.conv_in.weight",
    "decoder.mid_block.attentions.0.to_qkv.weight",
    "decoder.norm_out.gamma",
    "post_quant_conv.weight",
)


def _slice_attention_vae(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    r1 = torch.zeros_like(k, device=q.device)
    scale = int(q.shape[-1]) ** (-0.5)

    mem_free_total = max(1, comfy.model_management.get_free_memory(q.device))
    tensor_size = q.shape[0] * q.shape[1] * k.shape[2] * q.element_size()
    modifier = 3 if q.element_size() == 2 else 2.5
    mem_required = tensor_size * modifier
    steps = 1

    if mem_required > mem_free_total:
        steps = 2 ** (math.ceil(math.log2(mem_required / mem_free_total)))

    if comfy.model_management.is_device_mps(q.device):
        elements = q.shape[0] * q.shape[1] * k.shape[2]
        max_elements = 2**31 - 1
        if elements > max_elements:
            steps = max(steps, 2 ** math.ceil(math.log2(elements / max_elements)))

    while True:
        try:
            slice_size = math.ceil(q.shape[1] / steps)
            for i in range(0, q.shape[1], slice_size):
                end = i + slice_size
                s1 = torch.bmm(q[:, i:end], k) * scale
                s2 = F.softmax(s1, dim=2).permute(0, 2, 1)
                del s1
                r1[:, :, i:end] = torch.bmm(v, s2)
                del s2
            break
        except Exception as e:
            if not (isinstance(e, comfy.model_management.OOM_EXCEPTION) or "INT_MAX" in str(e)):
                raise
            if steps > 128:
                raise
            logging.warning("Qwen2D VAE attention out of memory; retrying sliced attention with %d steps.", steps * 2)
            comfy.model_management.soft_empty_cache()
            steps *= 2

    return r1


def _ensure_vae_view_layout(t: torch.Tensor) -> torch.Tensor:
    # model.py's xformers_attention / pytorch_attention use .view(B, [1,] C, -1), which works on
    # NCHW slices (including .chunk(3, dim=1)) without copying, but fails on channels_last tensors.
    _, _, h, w = t.shape
    if t.stride(3) == 1 and (w == 1 or t.stride(2) == w) and (h == 1 or t.stride(1) == h * w):
        return t
    return t.contiguous()


def _attention_vae_2d(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_fn=None) -> torch.Tensor:
    if attn_fn is None:
        from comfy.ldm.modules.diffusionmodules.model import vae_attention
        attn_fn = vae_attention()
    q, k, v = _ensure_vae_view_layout(q), _ensure_vae_view_layout(k), _ensure_vae_view_layout(v)
    return attn_fn(q, k, v)


class QwenImageRMSNorm2D(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones((dim, 1, 1)), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=1) * self.scale * self.gamma.to(x)


class QwenImageResample2D(nn.Module):
    def __init__(self, dim: int, mode: str):
        super().__init__()
        if mode == "upsample2d":
            self.resample = nn.Sequential(
                nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                ops.Conv2d(dim, dim // 2, 3, padding=1),
            )
        elif mode == "downsample2d":
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                ops.Conv2d(dim, dim, 3, stride=(2, 2)),
            )
        else:
            self.resample = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resample(x)


class QwenImageResidualBlock2D(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = QwenImageRMSNorm2D(in_dim)
        self.conv1 = ops.Conv2d(in_dim, out_dim, 3, padding=1)
        self.norm2 = QwenImageRMSNorm2D(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = ops.Conv2d(out_dim, out_dim, 3, padding=1)
        self.conv_shortcut = ops.Conv2d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_shortcut(x)
        x = F.silu(self.norm1(x))
        x = self.conv1(x)
        x = F.silu(self.norm2(x))
        x = self.dropout(x)
        x = self.conv2(x)
        return x + h


class QwenImageAttentionBlock2D(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = QwenImageRMSNorm2D(dim)
        self.to_qkv = ops.Conv2d(dim, dim * 3, 1)
        self.proj = ops.Conv2d(dim, dim, 1)
        from comfy.ldm.modules.diffusionmodules.model import vae_attention
        self.optimized_attention = vae_attention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.norm(x)
        q, k, v = self.to_qkv(x).chunk(3, dim=1)
        x = _attention_vae_2d(q, k, v, attn_fn=self.optimized_attention)
        x = self.proj(x)
        return x + identity


class QwenImageMidBlock2D(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0, num_layers: int = 1):
        super().__init__()
        resnets = [QwenImageResidualBlock2D(dim, dim, dropout)]
        attentions = []
        for _ in range(num_layers):
            attentions.append(QwenImageAttentionBlock2D(dim))
            resnets.append(QwenImageResidualBlock2D(dim, dim, dropout))
        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.resnets[0](x)
        for attn, resnet in zip(self.attentions, self.resnets[1:]):
            x = attn(x)
            x = resnet(x)
        return x


class QwenImageUpBlock2D(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_res_blocks: int, dropout: float = 0.0, upsample_mode: str = None):
        super().__init__()
        resnets = []
        current_dim = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(QwenImageResidualBlock2D(current_dim, out_dim, dropout))
            current_dim = out_dim
        self.resnets = nn.ModuleList(resnets)
        self.upsamplers = None
        if upsample_mode is not None:
            self.upsamplers = nn.ModuleList([QwenImageResample2D(out_dim, mode=upsample_mode)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            x = resnet(x)
        if self.upsamplers is not None:
            x = self.upsamplers[0](x)
        return x


class QwenImageEncoder2D(nn.Module):
    def __init__(self, dim=96, z_dim=32, input_channels=3, dim_mult=(1, 2, 4, 4), num_res_blocks=2, attn_scales=(), dropout=0.0):
        super().__init__()
        self.dim_mult = list(dim_mult)
        self.attn_scales = list(attn_scales)

        dims = [dim * multiplier for multiplier in [1] + self.dim_mult]
        scale = 1.0

        self.conv_in = ops.Conv2d(input_channels, dims[0], 3, padding=1)
        self.down_blocks = nn.ModuleList([])
        out_dim = dims[0]
        for index, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            for _ in range(num_res_blocks):
                self.down_blocks.append(QwenImageResidualBlock2D(in_dim, out_dim, dropout))
                if scale in self.attn_scales:
                    self.down_blocks.append(QwenImageAttentionBlock2D(out_dim))
                in_dim = out_dim
            if index != len(self.dim_mult) - 1:
                self.down_blocks.append(QwenImageResample2D(out_dim, mode="downsample2d"))
                scale /= 2.0

        self.mid_block = QwenImageMidBlock2D(out_dim, dropout, num_layers=1)
        self.norm_out = QwenImageRMSNorm2D(out_dim)
        self.conv_out = ops.Conv2d(out_dim, z_dim, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(x)
        for layer in self.down_blocks:
            x = layer(x)
        x = self.mid_block(x)
        x = F.silu(self.norm_out(x))
        return self.conv_out(x)


class QwenImageDecoder2D(nn.Module):
    def __init__(self, dim=96, z_dim=16, output_channels=3, dim_mult=(1, 2, 4, 4), num_res_blocks=2, dropout=0.0):
        super().__init__()
        self.dim_mult = list(dim_mult)

        dims = [dim * multiplier for multiplier in [self.dim_mult[-1]] + self.dim_mult[::-1]]

        self.conv_in = ops.Conv2d(z_dim, dims[0], 3, padding=1)
        self.mid_block = QwenImageMidBlock2D(dims[0], dropout, num_layers=1)

        self.up_blocks = nn.ModuleList([])
        out_dim = dims[0]
        for index, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            if index > 0:
                in_dim = in_dim // 2
            upsample_mode = "upsample2d" if index != len(self.dim_mult) - 1 else None
            self.up_blocks.append(
                QwenImageUpBlock2D(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    num_res_blocks=num_res_blocks,
                    dropout=dropout,
                    upsample_mode=upsample_mode,
                )
            )

        self.norm_out = QwenImageRMSNorm2D(out_dim)
        self.conv_out = ops.Conv2d(out_dim, output_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(x)
        x = self.mid_block(x)
        for up_block in self.up_blocks:
            x = up_block(x)
        x = F.silu(self.norm_out(x))
        return self.conv_out(x)


class Qwen2DVAE(nn.Module):
    def __init__(
        self,
        base_dim=96,
        z_dim=16,
        dim_mult=(1, 2, 4, 4),
        num_res_blocks=2,
        attn_scales=(),
        image_channels=3,
        dropout=0.0,
    ):
        super().__init__()
        self.base_dim = base_dim
        self.z_dim = z_dim
        self.dim_mult = list(dim_mult)
        self.num_res_blocks = num_res_blocks
        self.attn_scales = list(attn_scales)

        self.encoder = QwenImageEncoder2D(
            dim=base_dim,
            z_dim=z_dim * 2,
            input_channels=image_channels,
            dim_mult=self.dim_mult,
            num_res_blocks=num_res_blocks,
            attn_scales=self.attn_scales,
            dropout=dropout,
        )
        self.quant_conv = ops.Conv2d(z_dim * 2, z_dim * 2, 1)
        self.post_quant_conv = ops.Conv2d(z_dim, z_dim, 1)
        self.decoder = QwenImageDecoder2D(
            dim=base_dim,
            z_dim=z_dim,
            output_channels=image_channels,
            dim_mult=self.dim_mult,
            num_res_blocks=num_res_blocks,
            dropout=dropout,
        )

    def _flatten_frames(self, x: torch.Tensor):
        if x.ndim == 4:
            return x, None
        if x.ndim != 5:
            raise ValueError(f"Unsupported Qwen2D VAE input shape: {tuple(x.shape)}")
        batch, channels, frames, height, width = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
        return x, (batch, frames)

    def _restore_frames(self, x: torch.Tensor, frame_info) -> torch.Tensor:
        if frame_info is None:
            return x
        batch, frames = frame_info
        channels, height, width = x.shape[1:]
        return x.reshape(batch, frames, channels, height, width).permute(0, 2, 1, 3, 4)

    def encode(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        x, frame_info = self._flatten_frames(x)
        moments = self.quant_conv(self.encoder(x))
        mu, _ = moments.chunk(2, dim=1)
        return self._restore_frames(mu, frame_info)

    def decode(self, z: torch.Tensor, **kwargs) -> torch.Tensor:
        z, frame_info = self._flatten_frames(z)
        out = self.decoder(self.post_quant_conv(z))
        out = torch.clamp(out, min=-1.0, max=1.0)
        return self._restore_frames(out, frame_info)


def _entry_shape(val):
    if hasattr(val, "shape"):
        return tuple(val.shape)
    if isinstance(val, dict):
        shape = val.get("shape")
        return tuple(shape) if shape is not None else None
    return None


def is_qwen2d_vae(sd_or_header) -> bool:
    if not isinstance(sd_or_header, dict):
        return False
    for key in _QWEN2D_REQUIRED_KEYS:
        if key not in sd_or_header:
            return False
    conv_in_shape = _entry_shape(sd_or_header["decoder.conv_in.weight"])
    return conv_in_shape is not None and len(conv_in_shape) == 4


def _infer_dim(sd: dict, key: str, default: int) -> int:
    val = sd.get(key)
    shape = _entry_shape(val) if val is not None else None
    return int(shape[0]) if shape and len(shape) >= 1 else default


def build_vae(sd, device=None, dtype=None, metadata=None) -> comfy.sd.VAE:
    fast_disk = comfy.storage.state_dict_fast_disk(sd)
    base_dim = _infer_dim(sd, "decoder.norm_out.gamma", 96)
    z_dim = _infer_dim(sd, "post_quant_conv.weight", 16)
    output_channels = _infer_dim(sd, "decoder.conv_out.weight", 3)

    vae = comfy.sd.VAE(no_init=True)
    vae.first_stage_model = Qwen2DVAE(
        base_dim=base_dim,
        z_dim=z_dim,
        image_channels=output_channels,
    ).eval()
    vae.latent_dim = 3
    vae.latent_channels = z_dim
    vae.output_channels = output_channels
    vae.conv_out_channels = output_channels
    vae.pad_channel_value = 1.0
    vae.upscale_ratio = (lambda a: a, 8, 8)
    vae.upscale_index_formula = (1, 8, 8)
    vae.downscale_ratio = (lambda a: a, 8, 8)
    vae.downscale_index_formula = (1, 8, 8)
    vae.process_input = lambda image: image * 2.0 - 1.0
    vae.process_output = lambda image: image.add_(1.0).div_(2.0).clamp_(0.0, 1.0)
    vae.working_dtypes = [torch.bfloat16, torch.float16, torch.float32]
    vae.disable_offload = False
    vae.not_video = False
    vae.size = None
    vae.extra_1d_channel = None
    vae.crop_input = True
    vae.handles_tiling = False
    vae.format_encoded = None
    vae.audio_sample_rate = 44100
    vae.memory_used_encode = lambda shape, dt: (
        1500 * (shape[2] if len(shape) == 5 else 1) * shape[-2] * shape[-1]
    ) * comfy.model_management.dtype_size(dt)
    vae.memory_used_decode = lambda shape, dt: (
        2200 * (shape[2] if len(shape) == 5 else 1) * shape[-2] * shape[-1] * 64
    ) * comfy.model_management.dtype_size(dt)

    if device is None:
        device = comfy.model_management.vae_device()
    vae.device = device
    offload_device = comfy.model_management.vae_offload_device()
    if dtype is None:
        dtype = comfy.model_management.vae_dtype(vae.device, vae.working_dtypes)
    vae.vae_dtype = dtype
    vae.first_stage_model.to(vae.vae_dtype)
    comfy.model_management.archive_model_dtypes(vae.first_stage_model)
    vae.output_device = comfy.model_management.intermediate_device()

    vae.patcher = comfy.model_patcher.CoreModelPatcher(
        vae.first_stage_model,
        load_device=vae.device,
        offload_device=offload_device,
        fast_disk=fast_disk,
    )
    vae.first_stage_model.current_patcher = vae.patcher

    m, u = vae.first_stage_model.load_state_dict(sd, strict=False, assign=vae.patcher.is_dynamic())
    if not vae.patcher.is_dynamic():
        vae.first_stage_model.to(vae.vae_dtype)
    vae.first_stage_model.requires_grad_(False)
    if len(m) > 0:
        logging.warning("Missing Qwen2D VAE keys %s", m)
    if len(u) > 0:
        logging.debug("Leftover Qwen2D VAE keys %s", u)

    logging.info("Qwen2D VAE load device: %s, offload device: %s, dtype: %s", vae.device, offload_device, vae.vae_dtype)
    vae.model_size()
    return vae
