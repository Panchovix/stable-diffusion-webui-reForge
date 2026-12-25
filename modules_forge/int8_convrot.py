"""On-the-fly load-time per-channel ConvRot INT8 weight quantization for diffusion models.

Converts eligible 2D linear weights in a diffusion model state_dict into native ComfyUI
`int8_tensorwise` + `convrot=True` entries (`weight`, `weight_scale`, `comfy_quant`)
before model instantiation so ComfyUI's `mixed_precision_ops`, `ModelPatcher`, Dynamic
VRAM (`aimdo`), LoRA patching, and `torch.compile` all operate natively with ~50% weight
VRAM and native INT8 tensor-core GEMMs.
"""

from __future__ import annotations

import json
import os
import time

import torch

OPTION_NAME = "int8_convrot"
CONVROT_GROUPSIZE = 256
_MIN_OUT_FEATURES = 256

_COMFY_QUANT_BYTES = json.dumps(
    {
        "format": "int8_tensorwise",
        "convrot": True,
        "convrot_groupsize": CONVROT_GROUPSIZE,
    }
).encode("utf-8")

# Sensitive non-block layers kept in their native floating-point dtype to match
# upstream ComfyUI int8_convrot checkpoints and preserve quality.
_SKIP_TOKENS = (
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
)


def supported_device(device) -> tuple[bool, str | None]:
    """Return (supported, reason) for native ConvRot INT8 compute on `device`."""
    try:
        from comfy_kitchen.tensor import TensorWiseINT8Layout  # noqa: F401
    except Exception:
        return False, "comfy_kitchen TensorWiseINT8Layout is unavailable"

    import comfy.model_management as model_management

    if not model_management.supports_int8_compute(device):
        return False, "device does not support native INT8 compute"

    if device is None:
        return False, "no target device"

    dev = torch.device(device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            return False, "CUDA is not available"
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        cap = torch.cuda.get_device_capability(idx)
        if cap < (7, 5):
            return False, f"requires SM 7.5+ GPU, found sm{cap[0]}{cap[1]}"
        try:
            import comfy_kitchen.backends.cuda as ck_cuda

            fn = getattr(ck_cuda, "_cuda_device_is_nvidia_16_series", None)
            if callable(fn) and fn(idx):
                return False, "GTX 16 series lacks INT8 tensor cores"
        except Exception:
            pass
    return True, None


def resolve_option(sd, metadata, load_device, filename: str = "") -> bool:
    """Validate whether `sd_unet_dtype == 'int8_convrot'` applies to this load."""
    from modules_forge import role_loader

    name = os.path.basename(filename) if filename else "model"
    if role_loader.quantized(sd, metadata):
        print(
            f"Notice: sd_unet_dtype {OPTION_NAME} does not apply to {name}: "
            "its weights are quantized and keep their format"
        )
        return False
    ok, reason = supported_device(load_device)
    if not ok:
        print(
            f"Notice: sd_unet_dtype {OPTION_NAME} is not supported on {load_device} ({reason}): "
            "loading in Automatic instead, the setting keeps its value"
        )
        return False
    return True


def should_quantize_key(rel_key: str, tensor) -> bool:
    """Return True if `rel_key` (relative to diffusion model prefix) should be quantized."""
    if not rel_key.endswith(".weight"):
        return False
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2:
        return False
    if getattr(tensor, "is_meta", False) or hasattr(tensor, "tensor_type"):
        return False
    if tensor.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    from comfy.quant_ops import QuantizedTensor

    if isinstance(tensor, QuantizedTensor):
        return False
    n, k = tensor.shape
    if k % CONVROT_GROUPSIZE != 0 or n < _MIN_OUT_FEATURES:
        return False
    low = rel_key.lower()
    if any(tok in low for tok in _SKIP_TOKENS):
        return False
    return True


def quantize_state_dict(
    sd: dict,
    metadata,
    load_device,
    filename: str = "",
    *,
    allow_cpu_quant: bool = False,
) -> dict:
    """Return a shallow-copied state_dict with eligible diffusion linear weights quantized to ConvRot INT8.

    Leaves CLIP/VAE keys (outside the diffusion model prefix), non-2D weights, sensitive
    input/output/modulation layers, already-quantized files, and diffusers-layout files intact.
    """
    import comfy.model_detection as model_detection
    from comfy_kitchen.tensor import TensorWiseINT8Layout
    from modules_forge import role_loader

    if role_loader.quantized(sd, metadata):
        return sd

    name = os.path.basename(filename) if filename else "model"
    prefix = model_detection.unet_prefix_from_state_dict(sd)
    temp_sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)} if prefix else sd
    if not temp_sd:
        prefix = ""
        temp_sd = sd
    if model_detection.model_config_from_unet(temp_sd, "", metadata=metadata) is None:
        print(
            f"Notice: sd_unet_dtype {OPTION_NAME} does not apply to {name}: "
            "diffusers-layout weights are kept in their original dtype"
        )
        return sd

    dev = torch.device(load_device) if load_device is not None else torch.device("cpu")
    if dev.type == "cuda" and torch.cuda.is_available():
        quant_device = dev
        fp32_target = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif allow_cpu_quant:
        quant_device = torch.device("cpu")
        fp32_target = torch.bfloat16
    else:
        return sd

    t0 = time.perf_counter()
    out_sd = dict(sd)
    comfy_quant_proto = torch.tensor(list(_COMFY_QUANT_BYTES), dtype=torch.uint8)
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
            if not should_quantize_key(rel_key, w):
                continue

            in_dtype = fp32_target if w.dtype == torch.float32 else w.dtype
            w_dev = w.to(device=quant_device, dtype=in_dtype)
            qdata, params = TensorWiseINT8Layout.quantize(
                w_dev,
                per_channel=True,
                convrot=True,
                convrot_groupsize=CONVROT_GROUPSIZE,
            )
            qdata_cpu = qdata.detach().to(device="cpu", copy=True)
            scale_cpu = params.scale.detach().to(device="cpu", dtype=torch.float32, copy=True)
            del w_dev, qdata, params

            layer_prefix = key[:-6]
            out_sd[key] = qdata_cpu
            out_sd[f"{layer_prefix}weight_scale"] = scale_cpu
            out_sd[f"{layer_prefix}comfy_quant"] = comfy_quant_proto.clone()

            q_count += 1
            orig_bytes += w.element_size() * w.nelement()
            new_bytes += (
                qdata_cpu.element_size() * qdata_cpu.nelement()
                + scale_cpu.element_size() * scale_cpu.nelement()
            )

    if quant_device.type == "cuda":
        torch.cuda.empty_cache()

    if q_count == 0:
        print(
            f"Notice: sd_unet_dtype {OPTION_NAME} found no eligible 2D linear layers in {name}: "
            "keeping original weights"
        )
        return sd

    elapsed = time.perf_counter() - t0
    print(
        f"[{OPTION_NAME}] Quantized {q_count}/{total_2d} 2D layers "
        f"({orig_bytes / 1e9:.2f} GB -> {new_bytes / 1e9:.2f} GB) "
        f"on {quant_device} in {elapsed:.2f}s"
    )
    return out_sd
