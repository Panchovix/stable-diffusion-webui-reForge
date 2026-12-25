# SDNQ Quantization in reForge

reForge supports optional load-time weight quantization and quantized FlashAttention powered by [Disty0/sdnq](https://github.com/Disty0/sdnq) (SD.Next Quantization Engine).

## Optional Installation

`sdnq` is an optional pure-Python + PyTorch + Triton dependency (no C++/CUDA extensions to compile). Because `sdnq` is distributed under **GPL-3.0**, it is not vendored or installed automatically by reForge.

Install `sdnq` (`>= 0.3.2`) into your reForge virtual environment without modifying pinned torch/gradio/protobuf versions:

```bash
# From GitHub HEAD (0.3.2+)
pip install --no-deps git+https://github.com/Disty0/sdnq.git

# Or with uv
uv pip install --no-deps git+https://github.com/Disty0/sdnq.git

# Once 0.3.2+ is published on PyPI:
# pip install --no-deps "sdnq>=0.3.2"
```

Note: Do not install `sdnq==0.3.1` from PyPI, as `0.3.2` moves diffusers/transformers/accelerate to optional extras and includes PyTorch 2.15+ / Triton fixes. When `sdnq` is not installed, selecting `"sdnq"` logs a notice and falls back gracefully without crashing.

## Enabling SDNQ

### Diffusion Models and Text Encoders

1. Open **Settings -> Optimizations**:
   - Set **Diffusion model dtype** (`sd_unet_dtype`) to `sdnq` to quantize eligible diffusion model weights (DiT and classic UNet) on the fly at load time.
   - Set **Text Encoder dtype** (`sd_text_encoder_dtype`) to `sdnq` to quantize eligible text encoder weights (CLIP, T5, Qwen, Llama, Gemma, Mistral, etc.) on the fly.
2. Tune parameters in **Settings -> SDNQ Quantization**:
   - **Basic**: `SDNQ weights dtype` (default `int8`, custom SDNQ dtype strings accepted), `SDNQ quantized matmul` (`disabled`, `auto`, `int8`, `uint8`, `float8_e4m3fn`, `float16`), `SDNQ text encoder weights dtype` (`Same as model` or an independent dtype), `SDNQ use SVDQuant low-rank residual` + `SDNQ SVD rank`, and `SDNQ quantize weights on GPU`.
   - **Advanced**: `SDNQ group size`, `SDNQ use Hadamard rotation` + `SDNQ Hadamard group size`, `SDNQ use Lloyd-Max codebook`, `SDNQ dynamic per-layer precision` + `SDNQ dynamic quantization loss threshold`, `SDNQ SVD power-iteration steps`, `SDNQ dequantize in FP32`, `SDNQ LoRA mode`, `SDNQ quantize Conv2d layers`, `SDNQ quantize Embedding layers`, and `SDNQ modules to not convert`.

Already-quantized checkpoints (`comfy_quant`, `scaled_fp8`, `_quantization_metadata`, and GGUF files) keep their native format and are never double-quantized. On classic single-file checkpoints, diffusion quantization scopes strictly to the UNet prefix, leaving bundled VAE and CLIP weights untouched unless `sd_text_encoder_dtype` is also `sdnq`. Active weight formats are reported in the console and PNG infotext under `Weights format`.

### LoRA Application Modes

Controlled by **Settings -> SDNQ Quantization -> SDNQ LoRA mode**:

- `auto` (default): Uses the lossless **Tier 1 side-channel** (`base(x) + up(down(x))`) for standard factorable LoRAs targeting `< 8-bit` SDNQ layers (preserving small LoRA deltas without requantization loss), and **Tier 2 requantization** (`dequantize -> merge -> requantize`) for `>= 8-bit` layers.
- `sidechannel`: Forces lossless Tier 1 side-channel on all eligible SDNQ linear layers for standard LoRAs.
- `requantize`: Always applies LoRAs through ComfyUI weight patching + SDNQ requantization.

Non-factorable adapters (DoRA, OFT/BOFT, LoHa, LoKr), fused QKV slice patches, and step-scheduled LoRA hooks automatically pass through Tier 2.

### `torch.compile`

- Eager-dequant SDNQ (`SDNQ quantized matmul = disabled`) compiles normally with `torch.compile`.
- Triton quantized matmul (`SDNQ quantized matmul != disabled`) currently skips outer `torch.compile` with a warning and runs eager.

### SDNQ Triton Quantized FlashAttention

SDNQ's optional Triton quantized attention kernel (`sdnq_triton_atten`) is wired independently from weight quantization:

- Set **Settings -> Optimizations -> Attention kernel** (`attention_kernel`) to `sdnq`.
- Configure **SDNQ attention dtype** (`int8`, `float8_e4m3fn`, `float16`), **Smooth-K**, and **Hadamard rotation** under **Settings -> SDNQ Quantization**.
- Unsupported shapes, dtypes, masks, CPU tensors, or missing `sdnq`/`triton` fall back transparently to PyTorch SDPA.

## License Note

[Disty0/sdnq](https://github.com/Disty0/sdnq) is an external, optional dependency licensed under **GNU General Public License v3.0 (GPL-3.0-only)**. reForge only imports `sdnq` lazily when an SDNQ option is selected and functions normally without it installed.
