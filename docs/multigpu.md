# MultiGPU in reForge

reForge provides a built-in, single-process MultiGPU engine covering per-component device placement, CFG work-splitting, and three VRAM aggregation / sharding tiers for both diffusion models and standalone LLM text encoders.

All modes run inside the single WebUI Python process (no `torchrun` or multi-process launcher required) and add zero overhead when MultiGPU sharding is `Off`.

---

## Requirements & Hardware

### GPU Visibility & CLI Flags

MultiGPU controls activate automatically based on the GPUs visible to PyTorch:

- **1 GPU visible:** **Settings -> Offloading / MultiGPU / Devices** exposes per-component CPU offloading (`Diffusion model device`, `Text Encoder device`, `VAE device`) and the optional top bar toggle.
- **2+ GPUs visible:** Full MultiGPU controls appear (`Primary GPU`, `MultiGPU CFG Split`, `MultiGPU VRAM sharding mode`, `MultiGPU sharding devices`, `MultiGPU Text Encoder sharding`, `Pipeline Parallel microbatching`, `Tensor Parallel GPU balance`, `Virtual VRAM peer reserve (MB)`, `MultiGPU CPU offload mode`, and `MultiGPU max VRAM per GPU (GB)`).
- **0 GPUs / `--always-cpu`:** The section is hidden completely.

Relevant startup flags:

- `--cuda-device <IDS>`: Limits visible CUDA devices via `CUDA_VISIBLE_DEVICES` (e.g., `--cuda-device 0,1` or `--cuda-device all`). Do **not** pass a single index like `--cuda-device 0` if you want to use MultiGPU.
- `--default-device <ID>`: Sets the startup primary GPU while keeping all other visible GPUs available for MultiGPU placement, CFG Split, VRAM sharding, and runtime Primary GPU switching.

### Linux vs Windows Collective Backends

All MultiGPU tiers work on both Linux and Windows, with transport selected automatically without initializing CUDA prematurely:

| Platform / Topology | Tier 1 (Virtual VRAM Pool) & Tier 2 (Pipeline Parallel) | Tier 3 (Tensor Parallel) Collective Backend |
|---|---|---|
| **Linux + NVIDIA CUDA (NCCL + P2P)** | Direct CUDA P2P copies (`cudaMemcpyPeerAsync`) between GPUs | **`nccl`** (`TPNCCLComm`): In-process `torch.cuda.nccl` communicators across persistent worker threads (GIL released in C++). Fastest option; selected by `Auto` when eligible. |
| **Linux without P2P** | Host-staged pinned copies across GPUs | **`nccl`** (NCCL handles host-staged/SHM transport internally). |
| **Windows / non-NCCL with CUDA P2P** | Direct CUDA P2P copies | **`cuda_p2p`** (`TPP2PComm`): Persistent per-rank staging buffers, CUDA events, and barriers (`K=2` full-duplex exchange; `K>2` chunked Ring Reduce-Scatter + All-Gather). |
| **Windows / non-NCCL without P2P** | Host-staged pinned copies | **`cuda_host`** (`TPHostStagedComm`): Persistent pinned host staging buffers, CPU reduction, and async H2D copy. |

You can inspect visible GPUs, active `[Primary]`, and pairwise CUDA P2P status (`P2P: direct (N/N pairs)`, `P2P: partial`, or `P2P: unavailable (host-staged)`) in the status header of **Settings -> Offloading / MultiGPU / Devices**.

### Symmetric vs Asymmetric VRAM & Mixed GPU Generations

- **Symmetric GPUs** (e.g., `2× 24 GB`, `2× 96 GB`): Equal memory and compute give the best parallel speedup in Tier 2 PP (1F1B), Tier 3 TP, and CFG Split.
- **Asymmetric / Mismatched GPUs** (e.g., `32 GB + 16 GB`, `24 GB + 12 GB`):
  - **Tier 1** fills the primary GPU up to its free budget minus reserve, then spills remaining blocks onto peer GPUs in order.
  - **Tier 2 PP** partitions model layers by byte size proportionally to each GPU's available VRAM budget (`free - reserve`).
  - **Tier 3 TP** defaults to `Auto (Proportional / Asymmetric)`, allocating attention heads and FFN width proportionally to each GPU's VRAM capacity (or to a custom ratio such as `2:1` or `3:1`). This prevents the smaller/slower GPU from throttling the faster GPU.
- **Mixed GPU architectures** (e.g., Ada + Blackwell or Ampere + Ada): reForge computes a lowest-common-denominator compute dtype across participating GPUs when a model's native weight dtype is not supported directly on every GPU in the group.

---

## Settings Reference

All controls live in **Settings -> Offloading / MultiGPU / Devices**. You can also show a collapsible quick bar above the main UI tabs by enabling **Show Offloading / MultiGPU / Devices bar at top of UI** (`multigpu_show_bar`, hidden by default; click **Hide bar** inside it anytime to hide it again). The quick bar exposes the primary device/sharding dropdowns (`sd_primary_gpu`, `sd_unet_device`, `sd_text_encoder_device`, `sd_vae_device`, `multigpu_cfg_split`, `multigpu_shard_mode`, `multigpu_te_shard_mode`) that are not already pinned to Quicksettings.

| UI Label | Config Key | Default | Choices / Range | Visibility |
|---|---|---|---|---|
| **Show Offloading / MultiGPU / Devices bar at top of UI** | `multigpu_show_bar` | `False` | Checkbox | 1+ GPU |
| **Primary GPU** | `sd_primary_gpu` | `Default` | `Default`, `gpu:0 - ...`, `gpu:1 - ...` | 2+ GPUs |
| **Diffusion model device** | `sd_unet_device` | `Default` | `Default`, `CPU`, `gpu:0 - ...`, ... | 1+ GPU |
| **Text Encoder device** | `sd_text_encoder_device` | `Default` | `Default`, `CPU`, `gpu:0 - ...`, ... | 1+ GPU |
| **VAE device** | `sd_vae_device` | `Default` | `Default`, `CPU`, `gpu:0 - ...`, ... | 1+ GPU |
| **MultiGPU CFG Split** | `multigpu_cfg_split` | `Off` | `Off`, `2 GPUs`, ..., `N GPUs` | 2+ GPUs |
| **MultiGPU VRAM sharding mode** | `multigpu_shard_mode` | `Off` | `Off`, `Auto (Overflow + Speed)`, `Auto (Overflow Only)`, `Virtual VRAM Pool (Tier 1)`, `Pipeline Parallel (Tier 2)`, `Tensor Parallel (Tier 3)` | 2+ GPUs |
| **MultiGPU sharding devices** | `multigpu_shard_devices` | `Auto (All GPUs)` | Textbox: `Auto (All GPUs)` or comma-separated list (e.g. `gpu:0,gpu:1,gpu:2`) | 2+ GPUs |
| **MultiGPU Text Encoder sharding** | `multigpu_te_shard_mode` | `Off` | `Off`, `Auto`, `Pipeline Parallel`, `Tensor Parallel` | 2+ GPUs |
| **Pipeline Parallel microbatching** | `multigpu_pp_microbatch` | `Auto (1F1B CFG/Batch/Tiles)` | `Auto (1F1B CFG/Batch/Tiles)`, `Force Split`, `Sequential (VRAM only)` | 2+ GPUs |
| **Tensor Parallel GPU balance** | `multigpu_tp_balance` | `Auto (Proportional / Asymmetric)` | `Auto (Proportional / Asymmetric)`, `Uniform`, or custom ratio (e.g. `2:1`, `3:1`) | 2+ GPUs |
| **Virtual VRAM peer reserve (MB)** | `multigpu_vram_pool_reserve_mb` | `512` | Slider: `128` to `8192` (step `64`) | 2+ GPUs |
| **MultiGPU CPU offload mode** | `multigpu_cpu_offload_mode` | `Auto (Overflow to CPU)` | `Auto (Overflow to CPU)`, `Off (GPUs Only)`, `Force Hybrid (GPUs + CPU Budget)` | 2+ GPUs |
| **MultiGPU max VRAM per GPU (GB)** | `multigpu_max_vram_per_gpu_gb` | `""` | Textbox: empty/`0` = auto, single number (e.g. `12`), or comma-separated (e.g. `20,10`) | 2+ GPUs |

Non-default device placements and active MultiGPU modes are recorded automatically in PNG generation infotext (`Model device`, `Text encoder device`, `VAE device`, `MultiGPU CFG split`, `MultiGPU sharding`, `MultiGPU shard mode`, `MultiGPU TE shard mode`).

---

## Modes Explained

### Per-Component Placement

Use **Diffusion model device**, **Text Encoder device**, and **VAE device** to assign components to different GPUs or offload them to `CPU` (for example, keeping a diffusion checkpoint on `gpu:0` while running a heavy LLM text encoder and VAE on `gpu:1`).

- Changing **Primary GPU** (`sd_primary_gpu`) unloads active VRAM, updates the primary device, and reloads the active checkpoint.
- Changing component devices between GPUs (or GPU -> CPU) hot-retargets the loaded patchers without a full disk reload. Moving a component back from `CPU` to a GPU under DynamicVRAM automatically triggers a clean checkpoint reload.
- `VAE device` is ignored when `VAE dtype` is set to `cpu` or `--vae-in-cpu` is active.

### MultiGPU CFG Split

**MultiGPU CFG Split** (`multigpu_cfg_split`) creates deepclones of the diffusion model on `2..N` GPUs and dispatches independent conditioning work (`CFG > 1` positive/negative passes, `batch_size > 1`, and `AND` prompts) concurrently across a persistent `MultiGPUThreadPool`.

- **VRAM requirement:** Every participating GPU must be able to hold a copy of the diffusion model (weights are replicated, not sharded).
- **Combining with VRAM sharding (3+ GPUs):** GPUs already claimed by CFG Split deepclones are automatically excluded from `Auto (All GPUs)` sharding device resolution so CFG Split and sharding never collide.

### Tier 1 — Virtual VRAM Pool

Select **`Virtual VRAM Pool (Tier 1)`** to pool peer GPU memory as fast overflow storage while executing all compute on the primary GPU:

- Keeps the resident model prefix on the primary GPU (preserving DynamicVRAM / AIMDO VBAR handles and CUDA Graphs on the prefix).
- Parks overflow blocks on secondary peer GPUs up to each peer's available budget (`free - reserve`).
- Streams overflow blocks into a 2-slot ping-pong `uint8` ring buffer on the primary GPU with asynchronous `N+1` lookahead prefetching.
- **Bit-exact output:** Because computation stays on the primary GPU, Tier 1 produces bit-identical images and audio (`PSNR = inf`, `SSIM = 1.0000`) compared to single-GPU execution.
- **When to use:** Models without a dedicated PP/TP adapter, workflows requiring exact bit-for-bit reproducibility, or slight VRAM overflow where you prefer peer VRAM over system RAM paging.

### Tier 2 — Pipeline Parallelism (PP)

Select **`Pipeline Parallel (Tier 2)`** to partition sequential model blocks across GPUs into contiguous pipeline stages:

- **Byte-weighted partitioning:** Measures each transformer/UNet block and assigns contiguous stages proportionally to each GPU's free VRAM budget (`free - reserve`).
- **Low communication volume:** Only compact intermediate activations transfer across stage boundaries (never model weights), using persistent per-stage worker threads and asynchronous CUDA streams.
- **1F1B Microbatching** (`multigpu_pp_microbatch`):
  - **`Auto (1F1B CFG/Batch/Tiles)`** (default): Splits `CFG > 1` (`cond`/`uncond`), `batch_size >= 2`, and MultiDiffusion tiles into microbatches that overlap across stages (always ordering `cond` first so EasyCache / ForecastCache / Spectrum gates stay deterministic). For classic Conv2d UNets (`SD1.5`/`SD2`/`SDXL`), `Auto` keeps `[cond, uncond]` batched together for higher cuDNN throughput and FP16 ZTSNR parity.
  - **`Force Split`**: Forces `B=1` microbatch splitting even on classic UNets.
  - **`Sequential (VRAM only)`**: Keeps standard batched execution without microbatch splitting (useful when maximizing VRAM efficiency or single-batch cuDNN speed).
- **Text Encoder PP** (`multigpu_te_shard_mode = Pipeline Parallel`): Splits standalone LLM text encoder layers across GPUs by byte budget with full KV-cache and quantized checkpoint support.
- **When to use:** `CFG > 1`, `batch_size > 1`, tiled diffusion, classic UNets (`SD1.5`/`SD2`/`SDXL`), `ACE Music v1 Flash`, or Windows setups without NCCL.

### Tier 3 — Tensor Parallelism (TP)

Select **`Tensor Parallel (Tier 3)`** to shard attention projections (Q/K/V/O, including GQA/MQA KV-head replication when `num_kv_heads` is small) and FFN layers across GPUs in lockstep:

- **Zero-dequantization slicing:** Slices Dense (`FP32`/`BF16`/`FP16`), `FP8`, `INT8 ConvRot`, `W4A4 ConvRot`, `AsymW4A8Int8` (`w3/4/5/6a8`), `NVFP4`, `MXFP8`, `GGUF` (`GGMLTensor`), and `SDNQ` (`SDNQLayout`) weights directly without inflating full float32 copies in RAM.
- **Symmetric and asymmetric proportional splits** (`multigpu_tp_balance`):
  - **`Auto (Proportional / Asymmetric)`** (default): Infers per-GPU weights from total VRAM capacity and splits heads/FFN channels proportionally (for example, `2:1` on `32 GB + 16 GB` assigns `[16, 8]` heads on a 24-head model).
  - **`Uniform`**: Forces equal `1:1:...:1` splits across all GPUs.
  - **Custom ratios**: Enter a ratio like `2:1`, `3:1`, or `2:1:1` (matching the number of sharded GPUs) to tune compute balance manually.
- **Text Encoder TP** (`multigpu_te_shard_mode = Tensor Parallel`): Applies TP sharding to large standalone LLM text encoders (`Qwen3/Qwen3-VL`, `Qwen3.5`, `Gemma 4`, `Mistral`, `Llama`, `MuseGlimmer`).
- **Automatic fallback chain:** If a model family (such as Conv2d UNet or `ACE Music v1 Flash`) or a quantization alignment constraint (`AsymW4A8Int8` group alignment) declines Tier 3 TP, reForge automatically downgrades `Tier 3 -> Tier 2 PP -> Tier 1 Pool`.
- **When to use:** Large DiT checkpoints (`MOSS-Image`, `Krea 2`, `Ideogram 4.6`, `Flux`, `MiniMax H3`, `Wan`, `LTX`) on Linux with NCCL + P2P — especially distilled `CFG = 1`, `batch = 1` models and heavy VRAM overflow workloads.

### MultiGPU + CPU Offload (Hybrid Overflow)

When a model exceeds the combined usable VRAM of all selected GPUs (or when you want to cap model VRAM per GPU for co-loaded text encoders, VAEs, or display headroom), reForge transparently spills only the remaining weights to CPU RAM instead of OOMing:

- **`MultiGPU CPU offload mode`** (`multigpu_cpu_offload_mode`):
  - **`Auto (Overflow to CPU)`** (default): Fills each selected GPU up to its usable VRAM budget (`free - reserve`, optionally capped by `multigpu_max_vram_per_gpu_gb`) and automatically spills any overflow to CPU RAM — via Tier 1 `cpu_spill`, Tier 2 PP `hybrid_vbar` (DynamicVRAM), or classic per-GPU `lowvram` fallback. If Tier 3 TP (diffusion or Text Encoder) cannot keep full shards resident within combined or per-GPU usable VRAM, reForge logs the reason and automatically falls back to Tier 2 PP (`hybrid_vbar`) or Tier 1 (`cpu_spill`).
  - **`Off (GPUs Only)`**: Keeps strictly GPU-only placement without forcing `hybrid_vbar` or auto-falling back from TP to CPU-spilling tiers.
  - **`Force Hybrid (GPUs + CPU Budget)`**: Keeps DynamicVRAM `hybrid_vbar` / per-GPU budget enforcement active with CPU offload even when the model would otherwise fit completely on GPUs (ideal alongside an explicit per-GPU VRAM cap).
- **`MultiGPU max VRAM per GPU (GB)`** (`multigpu_max_vram_per_gpu_gb`):
  - Empty or `0`: Automatic usable VRAM (`free - reserve`) per GPU.
  - Single value (e.g., `12`): Caps usable model VRAM on every participating GPU to `12 GiB`.
  - Comma-separated values (e.g., `20,10` or `20,0`): Sets asymmetric per-GPU caps in GiB matching `multigpu_shard_devices` order (`0` leaves that GPU uncapped).
- **DynamicVRAM (`hybrid_vbar`) & Classic (`--disable-dynamic-vram`) per-GPU budgets:**
  - Under **DynamicVRAM**, Tier 2 PP and TE PP preserve `ModelPatcherDynamic` when `hybrid_vbar` is active, attach an independent AIMDO `ModelVBAR` per stage GPU, and apply `set_watermark_limit(device_budget)` on each stage GPU so every GPU strictly stays within its VRAM budget and pages overflow cleanly to CPU RAM. When the model fits completely on GPUs under `Auto`, PP still converts to a classic non-dynamic delegate for maximum speed.
  - Under **classic loading** (`--disable-dynamic-vram` or classic patchers), PP tracks loaded weight memory per stage GPU (`shard_mem_per_dev[gpu]`) against each GPU's own budget and spills only the excess layers of overflowing GPUs to CPU (`lowvram_weight`), leaving GPUs whose stages fit 100% resident.

---

## Auto Mode Decision Rules

### Diffusion Auto (`Auto (Overflow Only)` vs `Auto (Overflow + Speed)`)

1. **Overflow check (`Auto (Overflow Only)` only):** If `model_bytes + vram_pool_reserve_bytes <= free_primary_bytes`, sharding stays **`Off`** so models that fit on the primary GPU run at full single-GPU speed with zero multi-GPU overhead.
2. **Tier selection** (when using `Auto (Overflow + Speed)`, or when `Auto (Overflow Only)` detects overflow):
   - **Tier 3 Tensor Parallel** is selected when **all** of the following hold:
     - Platform is not Windows (`sys.platform != "win32"`)
     - In-process NCCL is available
     - Every pair of selected GPUs supports direct CUDA P2P
     - `CFG <= 1.0`, `batch_size == 1`, and Tiled Diffusion (`MultiDiffusion`) is not active
     - The diffusion model family supports Tier 3 TP
   - **Tier 2 Pipeline Parallel** is selected otherwise if the diffusion model family supports PP.
   - **Tier 1 Virtual VRAM Pool** is selected as the universal fallback for all other architectures.

### Text Encoder Auto (`multigpu_te_shard_mode = Auto`)

- On **Linux with NCCL and full pairwise P2P**: attempts **Tensor Parallel** first, falling back to **Pipeline Parallel** if the encoder declines TP.
- On **Windows or without full P2P**: attempts **Pipeline Parallel** first, falling back to **Tensor Parallel**.
- Unsupported encoders (classic CLIP-L/G, T5, and composite/custom-loop encoders like `ACE Music v1 Flash`'s `FlashLM`) are skipped cleanly and remain on the configured `Text Encoder device`.

---

## Model Family Support Matrix

### Diffusion Models

| Family | Tier 1 Pool | Tier 2 PP | Tier 3 TP | CFG Split | Notes |
|---|:---:|:---:|:---:|:---:|---|
| **MOSS-Image** | Yes | Yes | Yes | Yes | PP includes `ShardedRefKV` for reference image editing |
| **Flux / Flux 2 / Chroma / Flux 3** | Yes | Yes | Yes | Yes | Full double-block + single-block PP & TP support |
| **Krea 2** (`SingleStreamDiT`) | Yes | Yes | Yes | Yes | Verified live on 16 GB overflow + `torch.compile` |
| **Ideogram 4.6** | Yes | Yes | Yes | Yes | Verified live on 16 GB overflow + `Qwen3-VL 8B` TE PP/TP |
| **Anima** (`MiniTrainDIT`) | Yes | Yes | Yes | Yes | Verified live on symmetric and asymmetric pairs |
| **MiniMax H3 / MiniMax H3 Image** | Yes | Yes | Yes | Yes | `AsymW4A8Int8` alignment checked automatically (clean fallback to PP if misaligned) |
| **Qwen-Image / Qwen-Image 2.1** | Yes | Yes | Yes | Yes | Full transformer block PP & TP adapters |
| **Wan 2.1 / 2.2** (`Wan`, `Vace`, `S2V`, `HuMo`, `Camera`, `SCAIL`, `SCAIL 2`) | Yes | Yes | Yes | Yes | All 7 Wan model variants supported |
| **LTXV / LTX 2.5** (`LTXAV`) | Yes | Yes | Yes | Yes | Video and audio-video transformer adapters |
| **ACE Music v1 Flash** | Yes | Yes | Fallback -> PP | Yes | DiT supports PP; `FlashLM` TE stays unsharded cleanly |
| **SD1.5 / SD2 / SDXL** (`UNetModel`) | Yes | Yes | Fallback -> PP | Yes | PP `Auto` keeps `[cond, uncond]` batched for cuDNN/ZTSNR parity |
| **Other families** (`SD3`, `Lumina`, `HiDream`, `Hunyuan`, `Stable Audio`, `ACE-Step`, `MiniMax Music 3`, `YuE2`) | Yes | Fallback -> Pool | Fallback -> Pool | Yes | Universal Tier 1 block offloading works on any architecture |

### Standalone LLM Text Encoders (`multigpu_te_shard_mode`)

| Text Encoder Backbone | Examples | TE Pipeline Parallel | TE Tensor Parallel |
|---|---|:---:|:---:|
| **`Llama2_`** | `Qwen3`, `Qwen3-VL 2B–32B`, `Qwen2.5-VL`, `Mistral-24B`, `Ministral-3B`, `Gemma 2/3`, `Llama`, `Ovis 2.5` | Yes | Yes |
| **`Qwen35Transformer`** | `Qwen 3.5 0.8B–27B` (hybrid GatedDeltaNet / GatedAttention, optional MTP/DFlash) | Yes | Yes |
| **`Gemma4Transformer`** | `Gemma 4` | Yes | Yes |
| **`MuseGlimmerModel`** | MuseGlimmer | Yes | Yes |
| **CLIP-L/G, T5, `FlashLM`** | Classic CLIP, T5-XXL, `ACE Music v1 Flash` LM | Skipped cleanly | Skipped cleanly |

---

## Compatibility Notes

- **`torch.compile`**:
  - **Tier 2 PP:** Automatically replaces monolithic `CompiledApplyModel` with **per-stage compilation** (`PipelineStageModule` compiled independently on each stage's worker thread).
  - **Tier 3 TP:** Automatically replaces monolithic compilation with **per-rank compilation** using the functional `reforge::tp_all_reduce` custom op (`register_fake` registered for zero graph breaks). Verified live on `Krea 2 BF16` Tier 3 TP + `torch.compile(lite)` and `Flux-3072 DiT`. On TP backends that do not support CUDA Graphs (e.g., `cuda_host`), `triton.cudagraphs` is automatically disabled with a warning.
- **EasyCache / ForecastCache / Spectrum**:
  - Supported on both **Tier 2 PP** (cache gates execute deterministically on the main thread with `cond` strictly ordered first before launching 1F1B waves) and **Tier 3 TP** (evaluated once on the main thread prior to lockstep execution).
- **LoRAs & Quantized Formats (`FP8`, `INT8 ConvRot`, `AsymW4A8`, `GGUF`, `SDNQ`)**:
  - **Tier 1 Pool:** Bakes static LoRA patches once on the compute GPU before parking weights on peers, and prestages SDNQ side-channel deltas on the compute GPU.
  - **Tier 2 PP:** Supports standard LoRAs, LoRA hooks, and ControlNet (ControlNet executes on stage 0 and scatters residuals to target stages).
  - **Tier 3 TP:** Slices LoRA/DoRA/LoHa/LoKr patches and SDNQ side-channel deltas per rank without duplicating full weights in RAM; GGUF `GGMLTensor` patches stay attached per shard.
- **DynamicVRAM (AIMDO) vs Classic Loading**:
  - **Tier 1 Pool** works directly with DynamicVRAM enabled (preserving VBAR handles and `--fast diffusion_graphs` on the resident primary prefix, with primary watermark budgeting and automatic CPU spill when all peer GPUs are full).
  - **Tier 2 PP** and **TE PP** keep DynamicVRAM active with per-GPU `hybrid_vbar` watermarks whenever the model overflows combined/per-GPU VRAM or `Force Hybrid` is selected, and automatically hot-switch to a classic non-dynamic patcher delegate when the model fits completely across GPUs (zero speed regression).
  - **Tier 3 TP** and **TE TP** hot-switch to a classic non-dynamic patcher delegate when shards fit on GPUs, and automatically fall back to Tier 2 PP (`hybrid_vbar`) or Tier 1 (`cpu_spill`) on overflow when CPU offload is enabled (`Auto` or `Force Hybrid`). Turning sharding back to `Off` restores normal single-GPU behavior.
- **Interrupt / Cancel Safety**:
  - Under Tier 3 TP, interrupt checks are evaluated at step entry and deferred during active NCCL/barrier collectives so cancelling mid-generation will not deadlock.
- **`--fast cublas_ops`**:
  - reForge automatically installs bootstrap guards around `cublas_ops` `batch == 1` FP16 GEMV dispatch so SDXL 2-GPU CFG Split (and single-GPU `CFG=1`) remain parity-safe.

---

## Troubleshooting & VRAM Logs

### Reading MultiGPU VRAM Logs

Whenever 2+ GPU sharding activates on CUDA, reForge prints per-GPU memory summaries at attach (`tier1`, `tier2`, `tier3`, `te_pp`, `te_tp`) and after sampling (`post_sample`):

```text
MultiGPU VRAM summary (tier3): cuda:0: alloc=16.37GiB peak=25.55GiB used=21.83/31.42GiB | cuda:1: alloc=8.75GiB peak=14.08GiB used=9.70/15.53GiB
MultiGPU VRAM summary (post_sample): cuda:0: alloc=16.38GiB peak=25.55GiB used=22.69/31.42GiB | cuda:1: alloc=8.75GiB peak=14.08GiB used=10.25/15.53GiB
```

- `alloc`: Current PyTorch allocated tensor memory on that GPU.
- `peak`: Peak PyTorch allocation recorded on that GPU.
- `used/total`: Driver-reported memory in use (including CUDA context, AIMDO VBAR pages, and other processes) out of total VRAM. Under Tier 1 + DynamicVRAM, `cuda:0` may report low `alloc` while `used` reflects VBAR-resident blocks, and `cuda:1` `alloc` reports the peer-parked overflow weights.

### Common Issues

- **MultiGPU options are missing from Settings:** Verify at least 2 GPUs are visible to PyTorch. Make sure you did not pass `--cuda-device 0` (use `--default-device 0` or `--cuda-device 0,1` instead) or `--always-cpu`.
- **`Auto` picks Tier 2 PP instead of Tier 3 TP:** Expected on Windows (no NCCL), when P2P is unavailable (`P2P: unavailable (host-staged)` in Settings), or when `CFG > 1`, `batch_size > 1`, or Tiled Diffusion is active. You can still force `Tensor Parallel (Tier 3)` manually.
- **OOM when loading both a large diffusion model and a large LLM Text Encoder:** Enable **MultiGPU Text Encoder sharding** (`Auto`, `Pipeline Parallel`, or `Tensor Parallel`), raise **Virtual VRAM peer reserve (MB)** (e.g., `1024`–`2048 MB`) if display/compositor apps consume VRAM on GPU 0, or offload the VAE to another GPU / `CPU`.
- **Small visual/pixel differences vs 1-GPU:** Floating-point reduction order differs across GPUs under PP/TP (especially with BF16/FP8/INT8/W4A8 ops), typically yielding `PSNR 26–45 dB` and `SSIM 0.98–0.9997`. Use **Virtual VRAM Pool (Tier 1)** when bit-exact parity (`PSNR = inf`, `SSIM = 1.0000`) is required.
- **Suboptimal speed on mismatched GPUs in Tier 3 TP:** Keep **Tensor Parallel GPU balance** on `Auto (Proportional / Asymmetric)` or supply a custom compute ratio (e.g., `2:1`) rather than `Uniform`.
- **`P2P: unavailable (host-staged)` on Linux:** Check BIOS settings (Above 4G Decoding, Resizable BAR, PCIe ACS) and GPU PCIe topology. Without P2P, **Tier 2 Pipeline Parallel** typically outperforms Tier 3 TP due to lower PCIe transfer volume.

---

## Verified Benchmarks

All numbers below were measured live on real hardware through the WebUI API and direct microbenchmarks.

### 1. Real Single-GPU VRAM Overflow (`RTX 5080 16 GB` Alone vs `RTX 5080 16 GB + RTX 5090 32 GB`)

Direct resident load test on `RTX 5080` (`15.53 GiB` total VRAM, no artificial cap):

| Model | Checkpoint Size | RTX 5080 VRAM | Resident Load Result | Loaded Before OOM |
|---|---:|---:|---|---:|
| `krea2_turbo_bf16` | 24.48 GiB | 15.53 GiB | **CUDA OOM** | 15.18 GiB (`243/430` tensors) |
| `ideogram_4.6_bf16` | 17.29 GiB | 15.53 GiB | **CUDA OOM** | 15.17 GiB (`409/461` tensors) |

End-to-end WebUI generation (`Krea 2`: 8 steps, CFG 1; `Ideogram 4.6`: 12 steps, CFG 1, optional `Qwen3-VL 8B INT8` TE sharding):

| Model | Mode | Wall (s) | Δ% Wall vs 16 GB | it/s | Δ% it/s vs 16 GB | GPU0 `5080` used / alloc (GiB) | GPU1 `5090` used / alloc (GiB) | PSNR (dB) | SSIM |
|---|---|---:|---:|---:|---:|---|---|---:|---:|
| Krea 2 BF16 | Single-GPU DynamicVRAM (`5080`) | 9.54 | — | 0.93 | — | 12.80 / 0.00 | — | inf | 1.0000 |
| Krea 2 BF16 | `Auto (Overflow Only)` -> Tier 3 TP | **4.40** | **-53.9%** | **1.90** | **+105.2%** | 14.00 / 8.76 | 17.92 / 16.37 | 33.31 | 0.9971 |
| Krea 2 BF16 | Tier 1 Virtual VRAM Pool | 9.75 | +2.1% | 0.92 | -1.0% | 14.04 / 1.62 | 17.22 / 16.17 | **inf** | **1.0000** |
| Krea 2 BF16 | Tier 2 Pipeline Parallel | 5.55 | -41.8% | 1.48 | +59.8% | 11.75 / 6.90 | 18.67 / 16.98 | 35.09 | 0.9981 |
| Krea 2 BF16 | Tier 3 Tensor Parallel | **4.38** | **-54.1%** | **1.90** | **+105.2%** | 10.30 / 8.76 | 18.00 / 16.37 | 33.31 | 0.9971 |
| Ideogram 4.6 BF16 | Single-GPU DynamicVRAM (`5080`) | 10.20 | — | 1.25 | — | 13.27 / 0.00 | — | inf | 1.0000 |
| Ideogram 4.6 BF16 | `Auto (Overflow Only)` -> Tier 3 TP | **5.16** | **-49.4%** | **2.64** | **+111.2%** | 13.76 / 6.52 | 13.72 / 11.95 | 32.24 | 0.9954 |
| Ideogram 4.6 BF16 | Tier 1 Virtual VRAM Pool | 10.61 | +4.0% | 1.32 | +5.6% | 14.72 / 0.99 | 11.55 / 10.34 | **inf** | **1.0000** |
| Ideogram 4.6 BF16 | Tier 2 PP + `Qwen3-VL 8B` TE PP | 6.50 | -36.3% | 2.08 | +66.4% | 11.22 / 9.11 | 18.84 / 16.90 | 34.41 | 0.9972 |
| Ideogram 4.6 BF16 | Tier 3 TP + `Qwen3-VL 8B` TE TP | **5.32** | **-47.8%** | **2.64** | **+111.2%** | 11.75 / 9.90 | 19.51 / 17.37 | 32.30 | 0.9955 |

### 2. Multi-Family Verification & Feature Matrix (`RTX 5090 32 GB + RTX 5080 16 GB`)

Includes models exceeding 32 GB combined (`MiniMax H3 Image W4A8` 12 GiB + `Qwen3-VL 32B INT8` 26 GiB), `torch.compile(lite)`, EasyCache, audio generation, and 2-GPU CFG Split:

| Model | Case / Feature | Wall (s) | Speed | GPU0 `5090` used / alloc (GiB) | GPU1 `5080` used / alloc (GiB) | Parity vs 1-GPU |
|---|---|---:|---:|---|---|---|
| Krea 2 BF16 (24.5 GiB, 8 steps) | 1-GPU `Off` (`5090`) | 4.39 | 1.88 it/s | — | — | Reference (`inf` / `1.0000`) |
| Krea 2 BF16 | Tier 1 Pool | 6.89 | 1.32 it/s | 30.97 / 1.62 | 14.94 / 14.55 | **`PSNR=inf` / `SSIM=1.0000`** |
| Krea 2 BF16 | Tier 2 PP | 5.97 | 1.56 it/s | 21.30 / 15.80 | 9.21 / 8.09 | `36.24 dB` / `0.9985` |
| Krea 2 BF16 | Tier 3 TP (`Auto` 2:1) | **4.34** | **1.90 it/s** | 21.87 / 16.38 | 9.86 / 8.75 | `37.51 dB` / `0.9989` |
| Krea 2 BF16 | Tier 3 TP + `torch.compile(lite)` (warm) | 4.38 | 1.88 it/s | 22.69 / 16.38 | 10.25 / 8.75 | Verified, 0 graph breaks |
| MiniMax H3 W4A8 + `Qwen3-VL 32B` (6 steps) | Tier 2 PP + TE PP (37.0 GiB combined) | 0.86 | 7.89 it/s | 27.63 / 25.36 | 12.58 / 11.60 | `28.20 dB` / `0.9906` |
| MiniMax H3 W4A8 + `Qwen3-VL 32B` | Tier 2 PP + TE PP + EasyCache | 39.25 (cold load) | 7.30 it/s | 26.49 / 25.36 | 12.37 / 11.60 | Verified, 0 errors |
| MiniMax H3 W4A8 + `Qwen3-VL 32B` | Tier 3 TP + TE TP (38.9 GiB peak combined) | 13.21 | 8.15 it/s | 26.06 / 24.80 (attach) | 14.90 / 14.08 (attach) | Verified, clean TE reload |
| Ideogram 4.6 BF16 + `Qwen3-VL 8B` (12 steps) | Tier 2 PP + TE PP | 6.58 | 2.03 it/s | 20.42 / 17.85 | 9.91 / 8.16 | `41.27 dB` / `0.9995` |
| Ideogram 4.6 BF16 + `Qwen3-VL 8B` | Tier 3 TP + TE TP | 5.26 | 2.64 it/s | 19.85 / 17.38 | 11.62 / 9.89 | `40.46 dB` / `0.9994` |
| ACE Music v1 Flash INT8 (Audio 48 kHz, 15 steps) | Tier 1 Pool | 3.07 | 16.83 step/s | — | — | **`SNR=inf` / `r=1.00000`** |
| ACE Music v1 Flash INT8 | Tier 2 PP (and Tier 3 -> Tier 2 fallback) | 3.26 | 13.81 step/s | 9.11 / 0.93 | 2.04 / 0.49 | `SNR=25.38 dB` / `r=0.99855` |
| SDXL FP16 (CFG > 1, `--fast cublas_ops`) | 2-GPU CFG Split (warm) | 1.13 | 8.14 it/s | — | — | `39.12 dB` / `0.9984` vs 1-GPU |

### 3. Asymmetric TP (`Auto 2:1`) vs Uniform TP (`1:1`) on `RTX 5090 32 GB + RTX 5080 16 GB`

Direct microbenchmark (`Flux-3072 DiT`, 1024×1024, NCCL):

| Mode | Head Split | GPU0 `5090` (GiB) | GPU1 `5080` (GiB) | ms/step | Speedup vs Uniform | Δ% ms/step | PSNR / SSIM |
|---|---|---:|---:|---:|---:|---:|---|
| Tier 3 TP (`Uniform` 1:1) | `[12, 12]` | 3.96 | 3.98 | 29.45 | 1.00× | — | `56.33 dB` / `0.9999` |
| Tier 3 TP (`Auto` 2:1) | `[16, 8]` | 4.65 | 3.24 | **22.73** | **1.30×** | **-22.8%** | `56.38 dB` / `0.9999` |

### 4. Symmetric 2-GPU Verification (`2× RTX PRO 6000 Blackwell Max-Q 96 GB`)

Measured through the WebUI API with `--use-sage-attention --fast fp8_matrix_mult cublas_ops diffusion_graphs --cuda-malloc` across all 7 model families:

| Model | Case | Steps | CFG | Wall (s) | Δ% Wall | Speed | Δ% Speed | GPU0 alloc / used (GiB) | GPU1 alloc / used (GiB) | Parity vs 1-GPU |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| Anima | `Off` (1-GPU baseline) | 8 | 4.0 | 1.04 | — | 9.01 it/s | — | — | — | Reference (`inf` / `1.0000`) |
| Anima | Tier 2 PP | 8 | 4.0 | **0.83** | **-20.2%** | **10.98 it/s** | **+21.9%** | 2.09 / 8.89 | 1.81 / 2.97 | `30.52 dB` / `0.9940` |
| Anima | Tier 3 TP | 8 | 4.0 | 1.14 | +9.6% | 7.90 it/s | -12.3% | 2.26 / 9.14 | 2.26 / 3.76 | `27.97 dB` / `0.9893` |
| MOSS-Image + Qwen 9B | `Off` (1-GPU baseline) | 8 | 4.0 | 2.65 | — | 3.14 it/s | — | — | — | Reference (`inf` / `1.0000`) |
| MOSS-Image + Qwen 9B | Tier 2 PP + TE PP | 8 | 4.0 | **2.46** | **-7.2%** | 3.31 it/s | +5.4% | 14.20 / 16.18 | 13.26 / 14.98 | **`inf` / `1.0000`** |
| MOSS-Image + Qwen 9B | Tier 3 TP + TE TP | 8 | 4.0 | 2.47 | -6.8% | **3.75 it/s** | **+19.4%** | 15.07 / 17.31 | 15.07 / 17.15 | `26.67 dB` / `0.9825` |
| Krea 2 BF16 | `Off` (1-GPU baseline) | 8 | 1.0 | 3.05 | — | 2.73 it/s | — | — | — | Reference (`inf` / `1.0000`) |
| Krea 2 BF16 | Tier 1 Pool (fits on 96 GB) | 8 | 1.0 | 3.07 | +0.7% | 2.72 it/s | -0.4% | — | — | **`inf` / `1.0000`** |
| Krea 2 BF16 | Tier 2 PP | 8 | 1.0 | 3.02 | -1.0% | 3.12 it/s | +14.3% | 10.14 / 40.99 | 13.75 / 16.19 | **`inf` / `1.0000`** |
| Krea 2 BF16 | Tier 3 TP | 8 | 1.0 | **2.20** | **-27.9%** | **3.82 it/s** | **+39.9%** | 12.57 / 43.29 | 12.56 / 15.00 | `31.99 dB` / `0.9961` |
| Krea 2 BF16 | Tier 3 TP + `torch.compile(lite)` (warm) | 8 | 1.0 | **2.23** | **-26.9%** | **3.76 it/s** | **+37.7%** | 12.57 / 19.52 | 12.56 / 15.13 | `31.99 dB` / `0.9961` |
| MiniMax H3 W4A8 + `Qwen3-VL 32B` | `Off` (1-GPU baseline) | 6 | 1.0 | 0.68 | — | 10.21 it/s | — | — | — | Reference (`inf` / `1.0000`) |
| MiniMax H3 W4A8 + `Qwen3-VL 32B` | Tier 2 PP + TE PP | 6 | 1.0 | 0.69 | +1.5% | 10.11 it/s | -1.0% | 20.30 / 23.55 | 16.66 / 18.95 | **`inf` / `1.0000`** |
| MiniMax H3 W4A8 + `Qwen3-VL 32B` | Tier 2 PP + TE PP + EasyCache | 8 | 3.0 | 1.30 | — | 6.61 it/s | — | 20.30 / 23.55 | 16.66 / 19.01 | Verified (`std=78.2`) |
| MiniMax H3 W4A8 + `Qwen3-VL 32B` | Tier 3 TP + TE TP | 6 | 1.0 | 0.85 | +25.0% | **11.48 it/s** | **+12.4%** | 19.44 / 23.22 | 19.44 / 22.24 | `22.77 dB` / `0.9667` |
| Ideogram 4.6 BF16 + `Qwen3-VL 8B` | `Off` (1-GPU baseline) | 8 | 1.0 | 2.24 | — | 4.37 it/s | — | — | — | Reference (`inf` / `1.0000`) |
| Ideogram 4.6 BF16 + `Qwen3-VL 8B` | Tier 2 PP + TE PP | 8 | 1.0 | 2.23 | -0.5% | 4.35 it/s | -0.5% | 13.81 / 17.53 | 12.19 / 15.40 | **`inf` / `1.0000`** |
| Ideogram 4.6 BF16 + `Qwen3-VL 8B` | Tier 3 TP + TE TP | 8 | 1.0 | **1.94** | **-13.4%** | **5.52 it/s** | **+26.3%** | 13.64 / 17.36 | 13.63 / 17.13 | `32.98 dB` / `0.9964` |
| ACE Music v1 Flash INT8 | `Off` (1-GPU baseline) | 15 | 1.0 | 2.85 | — | 17.14 step/s | — | — | — | Reference (`SNR=inf`, `r=1.00000`) |
| ACE Music v1 Flash INT8 | Tier 2 PP (`FlashLM` TE=TP fallback OK) | 15 | 1.0 | 3.15 | +10.4% | 14.24 step/s | -16.9% | 5.09 / 6.75 | 0.65 / 1.83 | 48 kHz stereo OK (autoreg `FlashLM` plan drift) |
| SDXL FP16 (`--fast cublas_ops`) | `Off` teardown (1-GPU) | 8 | 6.0 | 0.71 | — | 14.18 it/s | — | — | — | `43.34 dB` / `0.9994` vs CFG Split |
| SDXL FP16 (`--fast cublas_ops`) | 2-GPU CFG Split | 8 | 6.0 | 1.39 | +96.8% | 7.39 it/s | -47.9% | — | — | `43.34 dB` / `0.9994` |
| SDXL FP16 (`--fast cublas_ops`) | 1-GPU `CFG=1` (`cublas_ops` guard) | 8 | 1.0 | 0.67 | — | 15.21 it/s | — | — | — | Verified (`std=41.7`, guard OK) |

*Note:* Direct `Flux-3072 DiT` (1024×1024) microbenchmark on `2× RTX PRO 6000 Blackwell Max-Q` reaches **12.73 ms/step (`1.32×`, `-24.3%`)** with Tier 3 NCCL TP + `torch.compile` vs **16.81 ms/step** on 1 GPU (`PSNR = 54.45 dB`, `SSIM = 0.9999`), and `SDXL-UNet` Tier 2 PP with per-stage `torch.compile` reaches **6.79 ms/step (`1.15×`, `-12.8%`)** vs **7.79 ms/step** on 1 GPU (`PSNR = 61.36 dB`, `SSIM = 1.0000`).

### 5. Single-GPU Regression A/B (`RTX PRO 6000 Blackwell Max-Q 96 GB`, MultiGPU `Off`)

A/B comparison between the pre-MultiGPU baseline and the MultiGPU-enabled build on a single GPU with MultiGPU set to `Off` (`--use-sage-attention --fast fp8_matrix_mult cublas_ops diffusion_graphs --cuda-malloc`):

| Model | Steps | Baseline Wall (s) | Current Wall (s) | Δ% Wall | Baseline Speed | Current Speed | Δ% Speed | Parity | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| SDXL FP16 | 8 | 0.71 | 0.70 | -0.6% | 14.21 it/s | 14.33 it/s | +0.8% | **`PSNR=inf` / `SSIM=1.0000`** | OK |
| Anima | 8 | 1.02 | 1.02 | +0.6% | 9.06 it/s | 9.06 it/s | +0.0% | **`PSNR=inf` / `SSIM=1.0000`** | OK |
| MOSS-Image | 8 | 2.66 | 2.68 | +0.6% | 3.14 it/s | 3.13 it/s | -0.3% | **`PSNR=inf` / `SSIM=1.0000`** | OK |
| Krea 2 BF16 | 8 | 3.03 | 3.04 | +0.1% | 2.76 it/s | 2.74 it/s | -0.7% | **`PSNR=inf` / `SSIM=1.0000`** | OK |
| MiniMax H3 Image W4A8 | 6 | 0.72 | 0.70 | -2.2% | 10.24 it/s | 10.23 it/s | -0.1% | **`PSNR=inf` / `SSIM=1.0000`** | OK |
| Ideogram 4.6 BF16 | 8 | 2.22 | 2.22 | +0.0% | 4.36 it/s | 4.36 it/s | +0.0% | **`PSNR=inf` / `SSIM=1.0000`** | OK |
| ACE Music v1 Flash INT8 | 15 | 2.92 | 2.85 | -2.3% | 16.86 step/s | 17.47 step/s | +3.6% | **`SNR=inf` / `r=1.00000`** | OK |

**7/7 verified models bit-identical with zero single-GPU regressions (`-0.7%` to `+3.6%` speed variance).**
