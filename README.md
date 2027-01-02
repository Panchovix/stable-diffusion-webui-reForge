# Stable Diffusion WebUI reForge

reForge is a [Forge](https://github.com/lllyasviel/stable-diffusion-webui-forge) fork built on [AUTOMATIC1111's Stable Diffusion WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui). Generate images, video, audio and 3D assets in a **Gradio 6** interface. Use classic SD 1.x, SD 2.x and SDXL checkpoints or load newer models with separate diffusion, text encoder and VAE files.

**[Open the reForge Wiki](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki)** · [Install](#installing-reforge) · [Showcase](#showcase) · [Model families](#model-families) · [Extensions](#ported-and-built-in-extensions) · [Changelog](CHANGELOG.md)

## Installing reForge

Install Git and Python 3.12, then run the following commands in a terminal.

```bash
git clone https://github.com/Panchovix/stable-diffusion-webui-reForge.git
cd stable-diffusion-webui-reForge
git checkout main
```

| Platform | Start the WebUI |
| --- | --- |
| Windows | Run `webui-user.bat`. |
| Linux | Adjust paths and settings in `webui-user.sh` if needed, then run `./webui.sh`. |

To update, run `git pull` inside the reForge folder and restart the launcher. Current releases use **Gradio 6.33.0**. Existing Gradio 4 installations on the ComfyUI backend upgrade in place. If you are migrating from the previous backend, [create a separate virtual environment](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/Branches).

## Documentation

| I want to… | Wiki guides |
| --- | --- |
| Install or upgrade | [Installation and troubleshooting](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/Installation) · [Using uv](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/Installation#using-uv) · [Choose a branch](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/Branches) |
| Set up models | [Checkpoint and model folders](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/Launch-options#model-directories) · [Files and recipes](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/Model-families) · [Supported models](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/Supported-models) · [Examples](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/Examples) |
| Manage memory and performance | [MultiGPU](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/MultiGPU) · [Benchmarks](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/MultiGPU-benchmarks) · [SDNQ](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/SDNQ) · [Launch options](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/Launch-options) |
| Install or develop extensions | [Gradio 6 compatibility](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/Extensions) · [Extension development](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/Extension-development) |
| Understand the backend | [ComfyUI integration](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/Backend) · [Backend sync](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/Backend-sync) |

Edit the [versioned guides](docs) in this repository. Changes on `main` [sync to the Wiki](https://github.com/Panchovix/stable-diffusion-webui-reForge/actions/workflows/sync_wiki.yml) automatically.

## Showcase

| `txt2media` · Anima | `txt2media` · MOSS-Image |
| :---: | :---: |
| ![Anima in txt2media](docs/showcase/anima.webp) | ![MOSS-Image in txt2media](docs/showcase/moss.webp) |
| `anima-base-v1.0` · 1024×1024 · Euler / Simple · 30 steps · CFG 4 | `moss_image_sft_bf16` · 1024×1024 · ER SDE / Simple · 25 steps · CFG 2.5 |

| `Video` tab — MiniMax H3 | `Audio` tab — MiniMax Music 3 |
| :---: | :---: |
| ![MiniMax H3 in Video tab](docs/showcase/minimax_h3_video.webp) | ![MiniMax Music 3 in Audio tab](docs/showcase/minimax_music3_audio.webp) |
| `minimax_h3_fl2va_pruned_bf16` · 768×448 · 39 frames @ 24 fps · DPM++ 2M · 20 steps · Shift 12 | `minimax_music3_dit_fp16` · 12 s FLAC + waveform · Euler / Simple · 30 steps · CFG 1.7 |

| `Extras` tab — Depth & Geometry | `3D` tab — Hunyuan3D |
| :---: | :---: |
| ![Depth & Geometry in Extras tab](docs/showcase/extras_depth_geometry.webp) | ![Hunyuan3D in 3D tab](docs/showcase/hunyuan3d_3d.webp) |
| `depth_anything_3_mono_large` · Depth Anything 3 · `depth_colored` · Resolution 504 | `hunyuan3d-dit-v2-mini_fp16` · Surface Nets · Octree 128 · 15 steps · CFG 5.5 |

[See more screenshots, model settings and workflows in the gallery](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/Examples).

## Model families

Use **txt2media** for images (`/sdapi/v1/txt2img` in the API), **img2img** for edits, and the **Video**, **Audio** and **3D** tabs for their respective models. **Extras** and **ControlNet** include vision, depth, segmentation and super-resolution tools.

[Find the files and settings for your model](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/Model-families) · [Check which models have been verified](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/Supported-models)

<details>
<summary>Show the image, video and audio family summary</summary>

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

</details>

## Ported and built-in extensions

Start with the [Gradio 6 compatibility table](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/Extensions). Install a port from its repository URL in **Extensions → Install from URL**. The default branch of each listed fork targets reForge. Disable the original extension if you install its port. Built-in features are ready to use.

Some older extensions need changes for Gradio 6 and tabs that mount on first use. [Request a port or report a compatibility issue in discussion #510](https://github.com/Panchovix/stable-diffusion-webui-reForge/discussions/510).

<details>
<summary>Show the fork directory, original projects and built-in features</summary>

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
| Built-in (`LoRA Control`) | [sd-webui-loractl](https://github.com/cheald/sd-webui-loractl) by cheald (preliminary Forge work by @1rre) | Dynamic LoRA step schedules built in (`<lora:name:0@0,1@1>` and `<lora:name:[0@0,1@1]>`), also on native families ([LoRA step schedules](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/Extension-development#lora-step-schedules)). Disable external `sd_webui_loractl_reforge_y` if installed |
| Built-in (`Classic UNet Tweaks`) | `FreeU`, `SelfAttentionGuidance`, `HyperTile`, `Kohya HRFix`, and `LatentModifier` | Consolidated classic UNet and latent modifiers grouped under a single accordion (`FreeU` step range, `SAG`, `HyperTile`, `Kohya HRFix`, and `LatentModifier`) |
| Built-in (`CFG & Guidance`) | `Mahiro CFG`, `RescaleCFG`, `APG & Guidance Limiter`, `DynamicThresholding`, ComfyUI `SkipLayerGuidanceDiT` / `NormalizedAttentionGuidance`, and `Advanced Model Sampling` | Consolidated CFG, guidance, and sampling controls grouped under a single tabbed accordion across UNet, DiT, Flow, Video, and Audio models |

</details>
