# Stable Diffusion WebUI Forge/reForge

Stable Diffusion WebUI Forge/reForge is a platform on top of [Stable Diffusion WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui) (based on [Gradio](https://www.gradio.app/)) to make development easier, optimize resource management, speed up inference, and study experimental features.

The name "Forge" is inspired from "Minecraft Forge". This project is aimed at becoming SD WebUI's Forge.

ReForge will have some work and is WIP to update to latest samplers, model supports and more.

# Gradio 6 & Extension Compatibility

`main` and `dev` now run on **Gradio 6.33.0**, delivering much faster UI startup and rendering, lower input latency, and updated components across `txt2media`, `img2img`, `Video`, `Audio`, `3D`, `Extras`, and large galleries. Existing Gradio 4 installs (`main`/`dev` since 12-07-26) upgrade automatically on `git pull` and the next launcher startup (installs coming from `main-pre-newbackend` on Gradio 3.41.2 should use a fresh venv; see [docs/advanced_install.md](docs/advanced_install.md)).

Because Gradio 6 changes Svelte 5 DOM structure, removes legacy `gr.Box` / `.style()` APIs, and mounts inactive tabs lazily, **some older unported third-party extensions may stop working or need updates**:
- **[Gradio 6 support discussion](https://github.com/Panchovix/stable-diffusion-webui-reForge/discussions/510)** — request extensions you would like updated or ported, or report extension compatibility issues.
- **[Ported and built-in extensions](#ported-and-built-in-extensions)** — forks and built-in features updated for reForge and Gradio 6.
- **[Tested extensions compatibility table](docs/gradio6_extensions.md)** — full list of tested extensions that work out of the box, require a ported fork, or are currently incompatible.

# Showcase

| `txt2media` — Anima | `txt2media` — MOSS-Image |
| :---: | :---: |
| ![Anima in txt2media](docs/showcase/anima.webp) | ![MOSS-Image in txt2media](docs/showcase/moss.webp) |
| `anima-base-v1.0` · 1024×1024 · Euler / Simple · 30 steps · CFG 4 | `moss_image_sft_bf16` · 1024×1024 · ER SDE / Simple · 25 steps · CFG 2.5 |

| `Video` tab — MiniMax H3 | `Audio` tab — MiniMax Music 3 |
| :---: | :---: |
| ![MiniMax H3 in Video tab](docs/showcase/minimax_h3_video.webp) | ![MiniMax Music 3 in Audio tab](docs/showcase/minimax_music3_audio.webp) |
| `minimax_h3_fl2va_pruned_bf16` · 768×448 · 39 frames @ 24 fps · DPM++ 2M · 20 steps · Shift 12 | `minimax_music3_dit_fp16` · 20 s FLAC + waveform · Euler / Simple · 30 steps · CFG 1.7 |

| `Extras` tab — Depth & Geometry | `3D` tab — Hunyuan3D |
| :---: | :---: |
| ![Depth & Geometry in Extras tab](docs/showcase/extras_depth_geometry.webp) | ![Hunyuan3D in 3D tab](docs/showcase/hunyuan3d_3d.webp) |
| `depth_anything_3_mono_large` · Depth Anything 3 · `depth_colored` · Resolution 504 | `hunyuan3d-dit-v2-mini_fp16` · Surface Nets · Octree 128 · 15 steps · CFG 5.5 |

More examples (`SDXL v-pred`, `SDXL Rectified Flow`, `Krea 2`, `MiniMax H3 Image`, Family accordions, Video HTML5 player, Audio controls, and Presets editor): [docs/examples/README.md](docs/examples/README.md).

# Installing reForge

### (Suggested) Clean install.

You need Python 3.12 (recommended; 3.11 to 3.15 are supported, though 3.15 currently requires compiling 3 libraries manually from source — see [docs/advanced_install.md](docs/advanced_install.md)), and Git.

```bash
git clone https://github.com/Panchovix/stable-diffusion-webui-reForge.git
cd stable-diffusion-webui-reForge
git checkout main
```
`git checkout main` is the stable branch, `git checkout dev` is the development branch and `git checkout main-pre-newbackend` gives the previous backend. Then run `webui-user.bat` (Windows) or `./webui.sh` (Linux; first edit `webui-user.sh` to uncomment and adjust the lines for your folders, paths and settings).

main and dev run on Gradio 6.33.0, main-pre-newbackend on Gradio 3.41.2. Existing Gradio 4 installs (main or dev since 12-07-26) upgrade automatically in place on the next startup after git pull; an install that comes from main before 12-07-26 or from main-pre-newbackend needs a new venv: see [docs/advanced_install.md](docs/advanced_install.md).

When you want to update:
```bash
cd stable-diffusion-webui-reForge
git pull
```

Other Python versions, the torch build the launcher installs, older GPUs, CUDA 11, xformers, DirectML and Intel Arc: see [docs/advanced_install.md](docs/advanced_install.md).

Optional faster installs with [uv](https://docs.astral.sh/uv/): install `uv` on your `PATH`, then set `export USE_UV=1` in `webui-user.sh` (Linux/macOS), `set USE_UV=1` in `webui-user.bat` (Windows), or add `--use-uv` to `COMMANDLINE_ARGS`. Venv creation (`uv venv --seed`) and package installs will use `uv` and fall back to `venv`/`pip` automatically if `uv` is unavailable or an extension uses a pip-only flag (see [docs/advanced_install.md](docs/advanced_install.md#using-uv)).

Optional: with the `nvidia-vfx` package (0.2.0.0 or later, a CUDA 13 torch, an RTX GPU and the driver NVIDIA asks for) installed in the venv, RTX Video Super Resolution appears among the upscalers, also for the frames of a video. An older `nvidia-vfx` is ignored with a warning in the log. It is not verified yet.

Optional: with [Disty0/sdnq](https://github.com/Disty0/sdnq) (`0.3.2+`, GPL-3.0, pure Python + Triton) installed in the venv (`pip install --no-deps git+https://github.com/Disty0/sdnq.git`), `sdnq` becomes available for on-the-fly diffusion and text encoder weight quantization (`Settings -> SDNQ Quantization`, `sd_unet_dtype`/`sd_text_encoder_dtype = sdnq`) and Triton quantized FlashAttention (`attention_kernel = sdnq`). See [docs/sdnq.md](docs/sdnq.md).

# MultiGPU: Use multiple GPUs to load bigger models, Pipeline Parallelism and Tensor Parallelism

reForge includes built-in, in-process MultiGPU support to **aggregate VRAM across 2 or more GPUs** (identical or mismatched VRAM) and **accelerate generation** without multi-process launchers. Load diffusion models and large LLM text encoders bigger than a single GPU's VRAM directly into combined GPU memory instead of paging over system RAM, or split compute across GPUs for higher throughput.

### Quick start

Launch with your target GPUs visible (avoid restricting to a single card with `--cuda-device 0`; use `--default-device 0` to choose the primary GPU while keeping the rest visible, or `--cuda-device 0,1` for a specific subset). Configure everything in **Settings -> Offloading / MultiGPU / Devices** (or enable **Show Offloading / MultiGPU / Devices bar at top of UI** for a collapsible quick bar above the tabs):

| Setting | What it does |
|---|---|
| **MultiGPU VRAM sharding mode** (`multigpu_shard_mode`) | **`Auto (Overflow Only)`** keeps single-GPU speed when a model fits and automatically shards on overflow; **`Auto (Overflow + Speed)`** always uses multiple GPUs. You can also select **`Virtual VRAM Pool (Tier 1)`** (bit-exact peer overflow offload), **`Pipeline Parallel (Tier 2)`** (byte-weighted layer split + 1F1B microbatching across CFG/batch/tiles), or **`Tensor Parallel (Tier 3)`** (intra-layer head/FFN sharding with automatic proportional asymmetric splitting, e.g. `2:1`). |
| **MultiGPU Text Encoder sharding** (`multigpu_te_shard_mode`) | Shards large standalone LLM text encoders (`Qwen3` / `Qwen3-VL` up to 32B, `Qwen3.5`, `Gemma 4`, `Mistral`, `Llama`, `MuseGlimmer`) across GPUs via **`Auto`**, **`Pipeline Parallel`**, or **`Tensor Parallel`**. |
| **MultiGPU CFG Split** (`multigpu_cfg_split`) | Replicates the diffusion model across `2..N` GPUs to evaluate `CFG > 1`, batches, and `AND` prompts concurrently when each GPU can hold the model. |
| **Per-component placement** (`sd_primary_gpu`, `sd_unet_device`, `sd_text_encoder_device`, `sd_vae_device`) | Assign Diffusion model, Text Encoder, and VAE independently to separate GPUs or `CPU`, and switch **Primary GPU** at runtime. |

### Verified highlights

- **Exceeding single-GPU VRAM (`RTX 5080 16 GB` + `RTX 5090 32 GB`, natural overflow):**
  - `Krea 2 BF16` (**24.5 GiB**, OOMs resident on 16 GB) runs fully resident across both GPUs (`8.76 GiB` + `16.37 GiB`) via `Auto (Overflow Only)` (Tier 3 TP) at **1.90 it/s (4.40 s)** vs **0.93 it/s (9.54 s)** with single-GPU DynamicVRAM (**+105% it/s, -54% wall time**).
  - `Ideogram 4.6 BF16` (**17.3 GiB**, OOMs resident on 16 GB) jumps from **1.25 it/s (10.20 s)** on 16 GB DynamicVRAM to **2.64 it/s (5.16 s)** (**+111% it/s, -49% wall time**), and keeps **27.3 GiB** combined resident with `Qwen3-VL 8B INT8` TE sharding.
  - `MiniMax H3 Image (W4A8)` + `Qwen3-VL 32B (INT8)` keeps **37.0–38.9 GiB** combined resident across `RTX 5090 + RTX 5080` (exceeding a single 32 GB GPU).
- **Symmetric 2-GPU scaling (`2× RTX PRO 6000 Blackwell Max-Q 96 GB`):** `Krea 2 BF16` Tier 3 TP reaches **+39.9% it/s** (`3.82` vs `2.73 it/s`; **+37.7%** with `torch.compile(lite)`), `Ideogram 4.6 BF16` Tier 3 TP + TE TP reaches **+26.3% it/s** (`5.52` vs `4.37 it/s`), `Anima` Tier 2 PP reaches **+21.9% it/s** (`10.98` vs `9.01 it/s`), `MOSS-Image + Qwen 9B` Tier 3 TP + TE TP reaches **+19.4% it/s** (`3.75` vs `3.14 it/s`), and `MiniMax H3 + Qwen3-VL 32B` Tier 3 TP + TE TP reaches **+12.4% it/s** (`11.48` vs `10.21 it/s`).
- **Asymmetric GPU balance (`RTX 5090 32 GB` + `RTX 5080 16 GB`):** Proportional `Auto` (`2:1`) Tensor Parallel head/FFN splitting is **1.30× faster** (`22.73` vs `29.45 ms/step`, `-22.8%`) than uniform `1:1` TP.
- **Zero single-GPU regression:** Setting MultiGPU to `Off` runs the verbatim single-GPU path (`7/7` image and audio families bit-identical at `PSNR = inf`, `SSIM = 1.0000`, audio `r = 1.00000`, speed delta `-0.7%` to `+3.6%`).

Full setup guide, Auto mode rules, model family support matrix, compatibility (`torch.compile`, EasyCache, LoRAs, DynamicVRAM), troubleshooting, and complete benchmark tables: **[docs/multigpu.md](docs/multigpu.md)**.

# Backend: comfy/

reForge runs on the ComfyUI backend. `comfy/` and `node_helpers.py` are synced from ComfyUI at the commit named in `comfy_upstream.txt`, under the GPL-3.0 (full text in `LICENSE-ComfyUI`, also listed in `html/licenses.html`), plus a small tracked series of performance patches in `patches/comfy/`.

- Every local modification to `comfy/` is stored as a reproducible unified patch in `patches/comfy/` (registered with exact order and target paths in `patches/comfy/manifest.json`) and verified bit-for-bit by `tools/comfy_sync.py check --clone` (untracked hand edits, missing patches, or out-of-scope diffs fail the check, and `sync` preflights and publishes transactionally). Everything else reForge needs on top of the backend lives in `modules_forge/`: the bootstrap that translates the reForge flags into `comfy/cli_args.py` flags, the loader, the model families, sage attention and the sampler overlay.
- `ldm_patched.*` is kept only as a compatibility alias for third-party extensions (`modules_forge/compat/ldm_patched_alias.py`). It returns the same `comfy` module objects, logs a warning once per module and will be removed.
- What third-party extensions read to recognize reForge, the A1111 hooks each sampling route fires and the file name LoRA patches carry: [docs/extensions_contract.md](docs/extensions_contract.md).
- The backend is synced with ComfyUI from the repository side, in periodic reviews. How, and the few runtime patches reForge applies on the `comfy` namespace: [docs/backend_sync.md](docs/backend_sync.md).
- MultiGPU runtime hooks live in `modules_forge/` (leaving nearly all of `comfy/` verbatim upstream, with zero overhead on single-GPU runs); see [docs/multigpu.md](docs/multigpu.md) for settings, CPU offloading, and multi-GPU sharding.

# Model families

Besides SD1, SD2 and SDXL checkpoints, reForge generates natively with the model families below. They sample with ComfyUI's samplers, schedulers and node bodies from `comfy/`, and for the cases listed in `CHANGELOG.md` the images are identical, bit for bit, to ComfyUI at the commit in `comfy_upstream.txt`. `AND` follows the A1111 formula and differs from ComfyUI only by the order of the floating point operations. In the UI, the main generation tab is labeled `txt2media` (the API endpoint remains `txt2img`), dedicated `Video` and `Audio` tabs provide filtered model selection, video conditioning modes, and audio recipe panels, a standalone `3D` tab runs `Hunyuan3D`, `TRELLIS.2`, `Tripo Splat`, and `SV3D` with interactive `gr.Model3D` preview, and `Extras` / `ControlNet` host native vision, depth/geometry, object detection, segmentation, and diffusion super-resolution pipelines.

| Family | What works |
|---|---|
| MOSS-Image | txt2img, img2img, inpaint, hires fix, LoRA, prompt enhancer, edit with up to three reference images |
| Anima | txt2img, img2img, inpaint, hires fix, LoRA, emphasis, prompt editing, alternation |
| MiniMax H3 | text to video with audio, first and last frame, reference to video (with unlimited image, video and audio references in the Video tab) |
| MiniMax H3 Image | txt2img |
| LTX 2.5 | text to video with audio in one or two stages (`stage_sigmas` in the API), image to video with a first frame, first and last frame |
| Krea2 | txt2img, hires fix, LoRA, style reference with up to three reference images |
| Flux2 (Klein 4B) | txt2img, LoRA, bf16 and GGUF diffusion models |
| Ideogram 4.6 | txt2img, multi-reference edit with diff snapback, Magic Prompt LoRA enhancer, BF16 and INT8 ConvRot |
| Wan 2.2 14B | text to video and image to video (`wan_i2v`), dual high/low noise expert handoff (`Low-noise expert`, `Expert boundary`, `Expert split`, `Low-noise CFG`), and per-expert `<lora:...:expert=high\|low\|both>` |
| Wan Fun Control | text to video with a control video, with or without a first frame, Wan 2.1 and 2.2 5B |
| Wan Fun Camera | text to video with a camera pose, a first frame and camera recipe parameters, Wan 2.1 and 2.2 |
| Wan 2.2 S2V | speech to video from an audio, a reference image and optional control video |
| HuMo | video from text, a reference image and audio |
| Wan Animate and Animate 2 | character animation from a reference image, a pose video, a face video, a background video and a character mask |
| SCAIL and SCAIL 2 | character animation from a pose video and a reference image |
| Stable Audio Open and 3 | text to audio and music, duration from the request, `sa_conditioning`, LCM and the DPM++ SDE samplers as in ComfyUI |
| ACE-Step 1.0 | text to music from tags and lyrics, lyrics strength and the tonemap on or off |
| ACE-Step 1.5 | text to music from tags and lyrics, batches, bpm, time signature, language, key and audio codes (LM sampling parameters in API `recipes`) |
| ACE Music v1 Flash | text to music from a caption and lyrics, optional YAML plan and ABC score, recipe parameters, the language model sets the length |
| MiniMax Music 3 | text to music from a caption and lyrics, recipe parameters, the text encoder sets the length |
| YuE2 | text to music from a style and lyrics, recipe parameters, the language model sets the length |

Files by role, variants, recipes, what is verified and the limits: [docs/model_families.md](docs/model_families.md). The other model classes the backend knows: [docs/supported_models.md](docs/supported_models.md).

# reForge-comfy backend

reForge backend removes all WebUI's codes related to resource management and reworked everything. Previous A1111 CMD flags (`--lowvram`, `--medvram`, `--medvram-sdxl`, `--precision`, `--no-half-vae`, `--upcast-sampling`, `--device-id`, `--use-cpu`, `--xformers-flash-attention`) are removed from the backend and kept only as no-op migration warnings pointing to their active ComfyUI-backed equivalents (`--no-half` only keeps classic upscalers in fp32).

Without any cmd flag, reForge can run SDXL with 4GB vram and SD1.5 with 2GB vram.

The flags below are defined in `modules_forge/args_parser.py` and `modules/cmd_args.py`. `modules_forge/bootstrap.py` translates most of them into `comfy/cli_args.py` flags and prints the result at startup as `reforge_comfy backend args:`.

**Some flags that you may still pay attention to:** 

1. `--disable-dynamic-vram` (**changed default**). Dynamic VRAM (ComfyUI's comfy-aimdo) is on by default on Nvidia, as in ComfyUI: model weights are paged into VRAM on demand while a model runs and evicted when VRAM runs short, so a model larger than the VRAM runs without the estimates of the classic loading. This flag goes back to the classic loading by estimates. `--always-gpu`, `--always-high-vram`, `--always-no-vram` and `--always-cpu` also use the classic loading, AMD needs ROCm 7.14 or later and torch 2.8 or later is needed. `--always-low-vram` has no effect with dynamic VRAM, as `--lowvram` in ComfyUI. `--torch-compile` turns dynamic VRAM off.

2. `--always-offload-from-vram` (This flag will make things **slower** but less risky). Unloads models from VRAM to RAM after use instead of keeping them there (`--disable-smart-memory` in the backend). This can be useful if you use multiple software together and want reForge to use less VRAM and give some VRAM to other software, or when you are using some old extensions that will compete vram with reForge, or (very rarely) when you get OOM.

3. `--cuda-malloc` (This flag will make things **faster** but more risky). This will ask pytorch to use *cudaMallocAsync* for tensor malloc (skipped on GPUs known not to support it). The real speed up is often small, and many users reported that the async malloc crashes the program, so it is not the default. Users need to enable this cmd flag at their own risk.

4. `--disable-pinned-memory` (**changed default**). Pinned memory is on by default on Nvidia and AMD, as in ComfyUI: the backend keeps offloaded weights in pinned (page-locked) RAM, which moves them to the GPU faster. Pinned memory cannot be swapped out, so on systems with little RAM it can run out, and this flag turns it off. `--pin-shared-memory` is kept and does nothing.

5. `--disable-async-offload` (**changed default**). Weights are offloaded asynchronously, on two streams, while the GPU computes, on by default on Nvidia and AMD as in ComfyUI. This flag turns it off, and `--async-offload` asks for the two streams.

`--disable-dynamic-vram --disable-pinned-memory --disable-async-offload` gives the memory behavior reForge had before these defaults changed.

Some extra flags that can help with performance or save VRAM, or more, depending of your needs:

(attention, only one of `--attention-*`, `--use-sage-attention`, `--use-sage-attention3`, `--use-flash-attention` and `--use-ck-attention` at a time)

    --xformers
        Use xformers. The launcher installs it, see docs/advanced_install.md. Without this flag xformers is disabled.
    --use-sage-attention
        Use SageAttention, from https://github.com/thu-ml/SageAttention, on the diffusion model. On Windows x86_64 (CUDA 12/13, torch >= 2.10), the launcher automatically installs `triton-windows` and the prebuilt ABI3 `sageattention` wheel (see docs/advanced_install.md); on Linux install `sageattention` separately. Without it the default attention is used.
    --use-sage-attention3
        Use SageAttention 3. Needs the sageattn3 package and a Blackwell GPU, otherwise the default attention is used with a warning.
    --use-flash-attention
        Use FlashAttention. On Windows and Linux x86_64 with the default torch 2.15+cu134 (Python 3.11-3.15), the launcher automatically installs the prebuilt `flash-attn` wheel (see docs/advanced_install.md). Startup stops without `flash-attn`.
    --use-ck-attention
        Use Comfy Kitchen INT8 attention on the diffusion model via the comfy-kitchen package on NVIDIA (SM75+) or AMD HIP, otherwise the default attention is used with a warning.
    --attention-split
        Use the split cross attention optimization.
    --attention-quad
        Use the sub-quadratic cross attention optimization.
    --attention-pytorch
        Use PyTorch's scaled dot product attention.
    --force-upcast-attention
        Force enable attention upcasting.
    --dont-upcast-attention
        Disable all upcasting of attention. Should be unnecessary except for debugging.

(performance)

    --fast [fp16_accumulation fp8_matrix_mult cublas_ops autotune diffusion_graphs]
        Enable untested optimizations that can lower quality. With no arguments it enables all of them.
    --allow-fp16-accumulation
        Enable FP16 accumulation in cuBLAS operations (same as --fast fp16_accumulation).
    --torch-compile
        Compile the diffusion model with torch.compile. The --torch-compile-* flags tune it. Every model family compiles, a family without a verified compile window logs a notice on load. Turns dynamic VRAM off, with --enable-dynamic-vram the model runs without compiling.
    --torch-compile-backend
        Backend for torch.compile (`inductor` or `cudagraphs`). `cudagraphs` is not used with sage attention.
    --torch-compile-mode
        Compilation mode for the inductor backend (`default`, `lite`, `reduce-overhead`, `max-autotune`, `max-autotune-no-cudagraphs`).
    --torch-compile-cudagraphs
        Enable CUDA graphs in the inductor backend (ignored with sage attention).
    --torch-compile-static
        Compile with static shapes: no dimension is marked dynamic and dynamic=False, so every new resolution, batch size or prompt length compiles again. Faster kernels, more recompilations.
    --torch-compile-emulate-precision-casts
        Keep the low precision casts of the model in every family so the compiled model rounds to bf16 or fp16 where eager does (by default follows the family, on for Flux.2 Klein only).
    --torch-compile-no-emulate-precision-casts
        Let inductor fuse across low precision casts in every family, Flux.2 Klein included (cannot be combined with --torch-compile-emulate-precision-casts).
    --force-channels-last
        Force channels last format when inferencing the models.
    --cuda-device
        Set the CUDA device IDs this instance will use (single ID like '0', comma-separated IDs like '0,1', or 'all'). Other devices are hidden from CUDA_VISIBLE_DEVICES.
    --default-device
        Set the ID of the primary GPU while leaving all other visible GPUs available for MultiGPU placement, CFG Split, and runtime Primary GPU switching.

(VRAM related)

    --disable-dynamic-vram
        Turn dynamic VRAM off and load models by estimates (the classic loading).
    --enable-dynamic-vram
        Turn dynamic VRAM on where it is not on by default.
    --vram-headroom
        VRAM in GB that dynamic VRAM keeps free on top of its default, counting the VRAM of other software. 0 by default.
    --fast-disk
        Dynamic VRAM loads and offloads weights from the disk instead of unpinned RAM. Can be faster with fast NVMe disks.
    --disable-fast-disk
        Turn the disk-backed loading off. Overrides --fast-disk.
    --disable-comfy-compiler
        Turn off the Comfy model compiler of dynamic VRAM, including its CUDA graphs.
    --disable-nvml-pressure
        Measure the dynamic VRAM pressure with CUDA instead of NVML. NVML is only used on Windows: on Linux dynamic VRAM always measures with CUDA and this flag does nothing.
    --disable-pinned-memory
        Turn pinned memory off (on by default on Nvidia and AMD).
    --disable-async-offload
        Turn async weight offload off (on by default on Nvidia and AMD, two streams).
    --always-gpu
        Store and run everything (text encoders/CLIP models, etc... on the GPU). Uses the classic loading.
    --always-high-vram
        By default models will be unloaded to CPU memory after being used. This option keeps them in GPU memory. Uses the classic loading.
    --always-low-vram
        Split the unet in parts to use less vram. No effect with dynamic VRAM, use it with --disable-dynamic-vram.
    --always-no-vram
        When lowvram isn't enough. Uses the classic loading.
    --always-cpu
        To use the CPU for everything (slow).
    --reserve-vram
        Amount of VRAM in GB to leave for the OS and other software. With dynamic VRAM it is the VRAM dynamic VRAM keeps free, as in ComfyUI.

(float point type)

    --all-in-fp32
    --all-in-fp16
    --unet-in-bf16
    --unet-in-fp16
    --fp32-unet
    --fp64-unet
    --unet-in-fp8-e4m3fn
    --unet-in-fp8-e5m2
    --fp8_e8m0fnu-unet
    --vae-in-fp16
    --vae-in-fp32
    --vae-in-bf16
    --vae-in-cpu
    --clip-in-fp8-e4m3fn
    --clip-in-fp8-e5m2
    --clip-in-fp16
    --clip-in-fp32
    --bf16-text-enc

(model folders, for the model families)

    --diffusion-models-dir
        Extra folders with diffusion models, besides models/diffusion_models and models/unet.
    --text-encoders-dir
        Extra folders with text encoders, besides models/text_encoders, models/text_encoder and models/clip.
    --vae-dir
        Extra folder with VAE files, besides models/VAE and models/vae.
    --model-patches-dir
        Extra folders with model patches, for the model index and ControlNet units.

(other)

    --use-ipex
        Use Intel XPU as the torch device and install the PyTorch XPU build.
    --use-uv
        Use uv for faster venv creation and package installs when available (can also be enabled via USE_UV=1, disabled via USE_UV=0, or pointed to a custom binary with UV_BIN).
    --pytorch-deterministic
        Make pytorch use slower deterministic algorithms when it can. This might not make images deterministic in all cases.

(ignored with a warning, kept so old command lines still start)

    --directml (use the main-pre-newbackend branch for DirectML)
    --disable-ipex-hijack
    --cuda-stream
    --always-normal-vram
    --nightly-builds
    --lowvram, --medvram, --medvram-sdxl (A1111 flags, dynamic VRAM already offloads what does not fit)
    --pin-shared-memory (pinned memory is on by default)
    --no-half-vae (use --vae-in-fp32 or the VAE dtype setting)
    --precision (use --all-in-fp32, --all-in-fp16, or component dtype flags/settings)
    --upcast-sampling (precision upcasting is handled automatically by the ComfyUI backend)
    --device-id (use --cuda-device to isolate GPUs or --default-device to choose the primary GPU while keeping MultiGPU visible)
    --use-cpu (use --always-cpu to run on CPU)
    --xformers-flash-attention (use --use-flash-attention or the Attention kernel setting)

# Ported and built-in extensions

These are forks of A1111 and Forge Neo extensions updated to work on reForge and native model families, along with extensions built directly into the core codebase.

| Fork / Built-in | Original extension | What it covers |
|---|---|---|
| [ADetailer-reForge](https://github.com/Panchovix/ADetailer-reForge) | [ADetailer Neo](https://github.com/Haoming02/ADetailer-Neo) by Haoming02, a rewrite of [ADetailer](https://github.com/Bing-su/adetailer) by Bing-su | ADetailer Neo on reForge, with detector classes for every YOLO model and the API arguments of Bing-su's ADetailer. It also repaints Anima and MOSS Image through the native inpaint. Supports sequential masks, optional color matching and checkpoint restoration between tabs. |
| [sd-regional-boxes-reforge](https://github.com/Panchovix/sd-regional-boxes-reforge) | [Regional Boxes](https://github.com/eduardoabreu81/sd-regional-boxes-neo) | MOSS-Image layout prompts with Dynamic Prompts and marks on the first Qwen-Image 2.1 reference. |
| [sd-reforge-snapref](https://github.com/Panchovix/sd-reforge-snapref) | [ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef) | Unified SnapRef reference-image extension for MOSS-Image (`SnapRef-Moss v4` FP32/FP8 with optional `isnetis.onnx` background matting and `Artist embeddings` coexistence) and Anima (`SnapRef v3`/`v2`/`v1` on 28-block Base and 40-block 2.9B) in a single `2×2` Gradio 6 accordion (`Character`, `Character & Style`, `Style`, `Mix`, and `Separate characters`). |
| [sd-reforge-refrain](https://github.com/Panchovix/sd-reforge-refrain) | [ArcAnima/Refrain](https://github.com/ArcAnima/Refrain) | Variable-depth looped DiT extension for [0ppxnhximxr/Refrain](https://huggingface.co/0ppxnhximxr/Refrain) (`BF16`/`FP8`, `1`/`2`/`3` passes = 28/40/52 blocks) in a `Refrain` Gradio 6 accordion across `txt2media` and `img2img`, with up to 8 reference cards (`A`–`H`), `Text only`/`Character & Style`/`Character`/`Style`/`Mix` modes, two-character spatial routing, `Qwen3 0.6B`/`Qwen Image VAE` reuse, CUDA graph `Speed` and memory modes, and PNG Info round-trip. |
| [sd-reforge-magi2](https://github.com/Panchovix/sd-reforge-magi2) | [alisson-anjos/MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) / [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2) | Standalone `MAGI-2` Gradio 6 tab for Sand AI's 482B MoE joint video + 44.1 kHz stereo audio model (`QTIP 2-bit`, `W4A8`, `EntroPack`) with zero mandatory `pip install`, Single-GPU + RAM streaming, novel per-head Multi-GPU placement (**MoE Head-Parallel**, **Layer Pipeline**, **Peer VRAM Pool**, **Dedicated Aux GPU**, **Persistent DiT Pool**), T2V/I2V/R2V (`wan2.2_vae.safetensors` reuse), DMD2 LoRAs, Refiner, and RIFE 4.25 (strictly Non-Commercial under MAGI License v1.0). |
| [sd-reforge-irodori-tts](https://github.com/Panchovix/sd-reforge-irodori-tts) | [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS) | Standalone `Irodori TTS` Gradio 6 tab for Irodori-TTS v5 (1.19B RF-DiT) with zero mandatory `pip install` (vendored inference-only DACVAE + PyAV/scipy shims), zero-shot voice cloning without reference transcripts, Voice/Style captions, inline `[...]` and `<tag>` JS autocomplete, Continuation, MeanFlow 4-step, Blackwell SM12x `MXFP8`, `VelocityGraphs` CUDA graphs, WAV/FLAC export, and automatic `comfy.model_management` VRAM eviction. |
| [stable-diffusion-webui-daam-reforge](https://github.com/Panchovix/stable-diffusion-webui-daam-reforge) | [DAAM](https://github.com/FallenIncursio/stable-diffusion-webui-daam) | Attention heatmaps for Anima and MOSS-Image. Enable sample saving and use full-frame denoising. |
| [sdwebui-nai-api-reforge](https://github.com/Panchovix/sdwebui-nai-api-reforge) | [sdwebui-nai-api](https://github.com/Metachs/sdwebui-nai-api) by Metachs | NovelAI generation through its API with the newer NovelAI models (V4 and V5), references that work on Gradio 6 and through the API, and the key kept out of `config.json` |
| [sd-forge-couple-reforge](https://github.com/Panchovix/sd-forge-couple-reforge) | [sd-forge-couple](https://github.com/Haoming02/sd-forge-couple) by Haoming02 | Forge Couple on SD1.5 and SDXL as before, and on Anima and Krea2 through the native path (Basic, Mask, Advanced with Global Effect, hires fix, and Tile mode), updated for Gradio 6 |
| [sd-forge-negpip-reforge](https://github.com/Panchovix/sd-forge-negpip-reforge) | [sd-forge-negpip](https://github.com/Haoming02/sd-forge-negpip) by Haoming02 (based on [sd-webui-negpip](https://github.com/hako-mikan/sd-webui-negpip) by hako-mikan) | Negative Prompt in Prompt (`(concept:-1.0)`) on SD1.5, SD2, and SDXL (including `batch_size > 1` row-isolated sampling), and on native Anima (2B & 3.8B Dual Semantic Connector) at full SageAttention speed, standing down cleanly on other DiT families to coexist side-by-side with [neo-krea2-negpip](https://github.com/aoleg/neo-krea2-negpip) |
| [sd-webui-lora-block-weight-reforge](https://github.com/Panchovix/sd-webui-lora-block-weight-reforge) | [sd-webui-lora-block-weight](https://github.com/hako-mikan/sd-webui-lora-block-weight) by hako-mikan | LoRA block weights on SD1.5, SD2 and SDXL as before, and on the native families Anima, MOSS Image, Krea2 and Flux, updated for Gradio 6 |
| [sd-webui-regional-prompter-reforge](https://github.com/Panchovix/sd-webui-regional-prompter-reforge) | [sd-webui-regional-prompter](https://github.com/hako-mikan/sd-webui-regional-prompter) by hako-mikan | Regional Prompter on SD1.5 and SDXL as before, and its Attention and Latent modes on Anima, MOSS Image and Krea2, updated for Gradio 6 |
| [sd-webui-supermerger-reforge](https://github.com/Panchovix/sd-webui-supermerger-reforge) | [sd-webui-supermerger](https://github.com/hako-mikan/sd-webui-supermerger) by hako-mikan | Checkpoint, DiT (`Anima`, `MOSS-Image`, `Flux`, `Krea2`, `Z-Image`), and LoRA merging, block weights, XYZ plot, and in-memory merge loading updated for reForge and Gradio 6 |
| [sd-infinity-grid-generator-script-reforge](https://github.com/Panchovix/sd-infinity-grid-generator-script-reforge) | [sd-infinity-grid-generator-script](https://github.com/mcmonkeyprojects/sd-infinity-grid-generator-script) by mcmonkeyprojects | Multi-axis interactive HTML comparison grids updated for Gradio 6, native image families (`Anima`, `MOSS Image`, `Flux`, `Krea2`, etc.), native parameters (`Schedule type`, `Shift`, `Variant`, `Mu by resolution`, `Text Encoder`, `UNet dtype`, `Attention kernel`, `Refiner *`), and dynamic import of all `X/Y/Z plot` axes |
| [Stable-Diffusion-Webui-Civitai-Helper](https://github.com/Panchovix/Stable-Diffusion-Webui-Civitai-Helper) | [Stable-Diffusion-Webui-Civitai-Helper](https://github.com/zixaphir/Stable-Diffusion-Webui-Civitai-Helper) by zixaphir | Adds `Video` and `Audio` tab support for trigger words, preview prompts, lazy Extra Networks containers, and Gradio 6 UI fixes on the default `master` branch (`feat/video-audio-tabs` tracks upstream [PR #158](https://github.com/zixaphir/Stable-Diffusion-Webui-Civitai-Helper/pull/158)) |
| [sd-webui-cads-reforge](https://github.com/Panchovix/sd-webui-cads-reforge) | [sd-webui-cads](https://github.com/v0xie/sd-webui-cads) by v0xie | Condition-Annealed Diffusion Sampling across UNet, DiT, Flow, Video, and Audio models through ComfyUI `model_function_wrapper`, with per-sample `float32` rescaling, target selector, and Gradio 6 support |
| [sd-webui-ranbooru-reforge](https://github.com/Panchovix/sd-webui-ranbooru-reforge) | [sd-webui-ranbooru](https://github.com/Inzaniak/sd-webui-ranbooru) by Inzaniak | Random booru tag injector updated for Gradio 6, Dynamic Prompts coexistence (`sorting_priority = 50` in `process()`), `[ranbooru]` / `[ranbooru:<category>]` placeholders, insert position selector, Danbooru/AIBooru/e621 tag category checkboxes, word-boundary attribute filters (`Hair & Eyes`, `Body & Physique`, `Clothing`, `Background`), isolated `requests-cache` session, and safe Gelbooru credentials (`do_not_save_to_config`) |
| [reForge-RES4LYF](https://github.com/Panchovix/reForge-RES4LYF) | [RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF) by ClownsharkBatwing | Runge-Kutta, exponential integrator, implicit solvers (`RES 2S`/`2M`/`3S`/`5S`/`6S`, `DEIS`, etc.), SDE noise generators, and custom schedulers (`Bong Tangent`, `Beta 57`, `Simple Exponential`, `Tan`) across classic UNet and native DiT/Video/Audio families, with curated defaults + Settings unlock for 100+ additional samplers and schedulers (AGPL-3.0 + upstream non-commercial service restriction) |
| [stable-diffusion-webui-images-browser-reforge](https://github.com/Panchovix/stable-diffusion-webui-images-browser-reforge) | [stable-diffusion-webui-images-browser](https://github.com/AlUlkesh/stable-diffusion-webui-images-browser) by AlUlkesh | Image and video gallery browser optimized for Gradio 6 and large libraries (`10k–100k+` files), with single-RPC thumbnail selection and page turns, `mtime`-validated directory listing cache, page-first header-only + background EXIF indexing, persistent SQLite no-EXIF cache, `Video`/`Audio` output folders, and localized Gradio 6 gallery navigation |
| [sd-webui-reforge-tagger](https://github.com/Panchovix/sd-webui-reforge-tagger) | Built for reForge (Gradio 6) | Image tagger tab with native PyTorch support (zero extra required packages) for WD EVA02 2026 Canary (`ashen-sensored/wd-eva02-tagger-2026-canary`), PixAI Tagger v1.0 (`pixai-labs/pixai-tagger-v1.0`, local Apache-2.0 `ViTDetCls`), SmilingWolf WD v3, and AnimeTIMM, plus optional ONNX legacy/local taggers, OpenAI-compatible HTTP VLM mixing, per-category and `Clothing`/`Camera Angle`/`Pose` sub-group thresholds, batch tagging, direct send to `txt2img`/`img2img`/`inpaint`, presets, and `/tagger/v1/*` API |
| [sd-dynamic-prompts-reforge](https://github.com/Panchovix/sd-dynamic-prompts-reforge) | [sd-dynamic-prompts](https://github.com/adieyal/sd-dynamic-prompts) by adieyal | Dynamic Prompts and Wildcards Manager updated for Gradio 6 and `transformers 5.x` (`dynamicprompts` / `send2trash` version bounds, async `Wildcards Manager` tree loading, and Gradio 6 tab detection) |
| [sd-webui-infinite-image-browsing-reforge](https://github.com/Panchovix/sd-webui-infinite-image-browsing-reforge) | [sd-webui-infinite-image-browsing](https://github.com/zanllp/sd-webui-infinite-image-browsing) by zanllp | Infinite Image Browsing synced with upstream and updated for Gradio 6 (`Send to Video` / `Send to Audio` / `Send to txt2media`, MP4/FLAC/WAV/MP3 generation metadata reading, short video thumbnails, `av>=14`, and lazy tab `iframe` remounting) |
| [sd-webui-moar-generate-reforge](https://github.com/Panchovix/sd-webui-moar-generate-reforge) | [sd-webui-moar-generate](https://github.com/Haoming02/sd-webui-moar-generate) by Haoming02 | Extra generate buttons updated for Gradio 6 radio state handling and lazy `#tab_settings` mounting |
| [sd-webui-prompt-format](https://github.com/Panchovix/sd-webui-prompt-format) | [sd-webui-prompt-format](https://github.com/Haoming02/sd-webui-prompt-format) by Haoming02 | Prompt formatting controls updated for Gradio 6 lazy `#tab_settings` mounting and hidden helper row |
| [sd-webui-prompt-all-in-one-reforge](https://github.com/Panchovix/sd-webui-prompt-all-in-one-reforge) | [sd-webui-prompt-all-in-one](https://github.com/Physton/sd-webui-prompt-all-in-one) by Physton | Interactive prompt tag editor, group tag palettes, history, favorites, and translation updated for Gradio 6 lazy tab mounting (`txt2media`, `img2img`, `Video`, and `Audio`), Svelte 5 infotext paste popup, `Load on Generation` deferred token counting, reForge LoRA metadata, and hardened backend endpoints |
| [a1111-sd-webui-tagcomplete-reforge](https://github.com/Panchovix/a1111-sd-webui-tagcomplete-reforge) | [a1111-sd-webui-tagcomplete](https://github.com/DominikDoom/a1111-sd-webui-tagcomplete) by DominikDoom | Tag, wildcard, embedding, and LoRA autocomplete updated for Gradio 6 prompt containers and unclipped popups across `txt2media`, `img2img`, `Video`, and `Audio`, with fixed keystroke debounce, multi-directory LoRA indexing, `Load on Generation` checkpoint sync, and hardened `/tacapi/v1/*` routes |
| [sd-webui-tabs-extension-reforge](https://github.com/Panchovix/sd-webui-tabs-extension-reforge) | [sd-webui-tabs-extension](https://github.com/Haoming02/sd-webui-tabs-extension) by Haoming02 | Replaces extension accordions with a compact tabs layout across `txt2media` and lazy-mounted `img2img`, updated for Gradio 6 `visible="hidden"` helpers, `window.opts` settings loading, `gradio_expand` accordion hydration, `InputAccordion` checkbox decoupling, Svelte-safe selectable `Scripts` mounting, and `Reload UI` resets |
| [stable-diffusion-webui-auto-tls-https-reforge](https://github.com/Panchovix/stable-diffusion-webui-auto-tls-https-reforge) | [stable-diffusion-webui-auto-tls-https](https://github.com/papuSpartan/stable-diffusion-webui-auto-tls-https) by papuSpartan | Automatic self-signed HTTPS migrated from `certipie` to `cryptography` with SANs and `SSL_CERT_FILE` for Gradio 6 `httpx` self-checks |
| Built-in (`MultiDiffusion Integrated`) | [Tiled Diffusion](https://github.com/pkuliyi2015/multidiffusion-upscaler-for-automatic1111) | Set **Tile Batch Size** in txt2img or img2img. Use **Hires pass only** to keep the first pass intact and apply tiles to Hires or gallery upscaling. |
| Built-in (`LoRA Control`) | [sd-webui-loractl](https://github.com/cheald/sd-webui-loractl) by cheald (preliminary Forge work by @1rre) | Dynamic LoRA step schedules built in (`<lora:name:0@0,1@1>` and `<lora:name:[0@0,1@1]>`), also on native families ([docs/extensions_contract.md](docs/extensions_contract.md#lora-step-schedules)). Disable external `sd_webui_loractl_reforge_y` if installed |
| Built-in (`Classic UNet Tweaks`) | `FreeU`, `SelfAttentionGuidance`, `HyperTile`, `Kohya HRFix`, and `LatentModifier` | Consolidated classic UNet and latent modifiers grouped under a single accordion (`FreeU` step range, `SAG`, `HyperTile`, `Kohya HRFix`, and `LatentModifier`) |
| Built-in (`CFG & Guidance`) | `Mahiro CFG`, `RescaleCFG`, `APG & Guidance Limiter`, `DynamicThresholding`, ComfyUI `SkipLayerGuidanceDiT` / `NormalizedAttentionGuidance`, and `Advanced Model Sampling` | Consolidated CFG, guidance, and sampling controls grouped under a single tabbed accordion across UNet, DiT, Flow, Video, and Audio models |

The default branch of each fork already points to the Gradio 6 reForge version (`reforge` on most `-reforge` repos, `main` on `sd-reforge-snapref`, `sd-reforge-refrain`, `sd-reforge-magi2`, `sd-reforge-irodori-tts`, `sd-webui-reforge-tagger`, `sd-dynamic-prompts-reforge`, `sd-webui-infinite-image-browsing-reforge`, `sd-webui-moar-generate-reforge`, and `sd-webui-prompt-format`, and `master` on `Stable-Diffusion-Webui-Civitai-Helper` and `stable-diffusion-webui-auto-tls-https-reforge`), so `git clone` and Install from URL in Extensions work directly. Built-in features require no installation. If an original unported extension is already installed alongside its fork, disable it in Extensions.

See [docs/gradio6_extensions.md](docs/gradio6_extensions.md) for the full Gradio 6 compatibility table (working third-party extensions, ported forks, and known incompatibilities), [Gradio 6 support discussion](https://github.com/Panchovix/stable-diffusion-webui-reForge/discussions/510) to request or report extensions, and [docs/extensions_contract.md](docs/extensions_contract.md#verified-extensions) for extension hooks and native family verification details.

# Branches

* main: Main branch. Since 12-07-26 it carries the new backend (ComfyUI backend), and now runs on Gradio 6.33.0, merged from dev.
* dev: Development branch. Changes land here first and then go to main.
* main-pre-newbackend: main as it was until 12-07-26, on the previous backend (`ldm_patched`) and Gradio 3.41.2. It is kept as it was for installs and extensions that still need the old backend.
