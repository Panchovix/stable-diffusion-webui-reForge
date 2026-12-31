# Gradio 6 Extension Compatibility

`main` and `dev` run on **Gradio 6.33.0**. This page lists the extensions tested on Gradio 6, which forks are ready to install, and which unported upstream repositories currently have compatibility issues.

- **Community thread & requests:** [Gradio 6 support discussion](https://github.com/Panchovix/stable-diffusion-webui-reForge/discussions/510)
- **Ported & built-in summary:** [README — Ported and built-in extensions](../README.md#ported-and-built-in-extensions)

## What changed for extensions in Gradio 6

- `gr.Box` and `.style(...)` were removed in Gradio 6 (`gr.Group` replaces `gr.Box`).
- Inactive tabs (`#tab_settings`, `#tab_img2img`, extension tabs) are mounted lazily in Svelte 5 when opened, so frontend scripts should hook `onUiTabChange` / `onElementMounted` / `MutationObserver` rather than assuming every tab's DOM exists during `onUiLoaded`.
- Active tab selectors use `[role="tab"][aria-selected="true"]` instead of legacy `.tab-nav button.selected` or `#tabs > .tabitem[id^=tab_]`.
- Hidden controls that JavaScript must still query in the DOM should use `visible="hidden"` (Gradio 6 omits `visible=False` components from the DOM).
- [Extension installers](extensions_contract.md#installation) inherit `PIP_CONSTRAINT` and `UV_CONSTRAINT` to preserve core pins and installed PyTorch builds.

## Ported extensions for reForge & Gradio 6

| Extension | Branch | Upstream | Gradio 6 status & notes |
|---|---|---|---|
| [ADetailer-reForge](https://github.com/Panchovix/ADetailer-reForge) | `reforge` | [ADetailer Neo](https://github.com/Haoming02/ADetailer-Neo) / [ADetailer](https://github.com/Bing-su/adetailer) | Working on Gradio 6, SD1.5/SDXL and native families (`Anima`, `MOSS Image`). Supports sequential masks, optional color matching and checkpoint restoration between tabs. |
| [sd-regional-boxes-reforge](https://github.com/Panchovix/sd-regional-boxes-reforge) | `reforge` | [Regional Boxes](https://github.com/eduardoabreu81/sd-regional-boxes-neo) | MOSS-Image layout prompts with Dynamic Prompts and marks on the first Qwen-Image 2.1 reference. |
| [sd-reforge-snapref](https://github.com/Panchovix/sd-reforge-snapref) | `main` | [ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef) | Working; unified `2×2` Gradio 6 accordion for MOSS-Image (`SnapRef-Moss v4` FP32/FP8 with optional `isnetis.onnx` matting and `Artist embeddings` coexistence) and Anima (`SnapRef v3`/`v2`/`v1` on 28-block Base and 40-block 2.9B). |
| [sd-reforge-refrain](https://github.com/Panchovix/sd-reforge-refrain) | `main` | [ArcAnima/Refrain](https://github.com/ArcAnima/Refrain) | Working; Gradio 6 `Refrain` accordion in `txt2media` and `img2img` for [0ppxnhximxr/Refrain](https://huggingface.co/0ppxnhximxr/Refrain) (`BF16`/`FP8`, `1`/`2`/`3` passes), up to 8 reference cards (`A`–`H`), two-character spatial routing, `Qwen3 0.6B`/`Qwen Image VAE` reuse, CUDA graph `Speed` mode, and PNG Info round-trip. |
| [stable-diffusion-webui-daam-reforge](https://github.com/Panchovix/stable-diffusion-webui-daam-reforge) | `reforge` | [DAAM](https://github.com/FallenIncursio/stable-diffusion-webui-daam) | Attention heatmaps for Anima and MOSS-Image. Enable sample saving and use full-frame denoising. |
| [sd-forge-couple-reforge](https://github.com/Panchovix/sd-forge-couple-reforge) | `reforge` | [sd-forge-couple](https://github.com/Haoming02/sd-forge-couple) | Working; supports SD1.5, SDXL, Anima, and Krea2 regional attention (`Basic`, `Mask`, `Advanced` with `Global Effect`, Hires. fix, and `Tile` mode) on Gradio 6. |
| [sd-forge-negpip-reforge](https://github.com/Panchovix/sd-forge-negpip-reforge) | `reforge` | [sd-forge-negpip](https://github.com/Haoming02/sd-forge-negpip) | Working; supports SD1.5/SD2, SDXL (including `batch_size > 1`), and native Anima (`2B` & `3.8B`), and coexists side-by-side with `neo-krea2-negpip`. |
| [sd-webui-lora-block-weight-reforge](https://github.com/Panchovix/sd-webui-lora-block-weight-reforge) | `reforge` | [sd-webui-lora-block-weight](https://github.com/hako-mikan/sd-webui-lora-block-weight) | Working; updated for Gradio 6 lazy accordion mount, structural reForge detection (no `f1` version dependency), per-component occurrence/alias matching, and DynamicVRAM scheduled `start=`/`stop=` weights. |
| [sd-webui-regional-prompter-reforge](https://github.com/Panchovix/sd-webui-regional-prompter-reforge) | `reforge` | [sd-webui-regional-prompter](https://github.com/hako-mikan/sd-webui-regional-prompter) | Working; updated for Gradio 6 `ImageEditor`, `CheckboxGroup` defaults, structural reForge detection (no `f1` version dependency), and lazy accordion mount. |
| [sd-webui-supermerger-reforge](https://github.com/Panchovix/sd-webui-supermerger-reforge) | `reforge` | [sd-webui-supermerger](https://github.com/hako-mikan/sd-webui-supermerger) | Working; ported for reForge and Gradio 6 with structural reForge detection, ComfyUI/reForge weight loading and DiT merging (Anima, MOSS-Image, Flux, Krea2, Z-Image), multi-dir `--ckpt-dir`/`--lora-dir` support, and unpinned `diffusers`. |
| [Stable-Diffusion-Webui-Civitai-Helper](https://github.com/Panchovix/Stable-Diffusion-Webui-Civitai-Helper) | `master` | [Stable-Diffusion-Webui-Civitai-Helper](https://github.com/zixaphir/Stable-Diffusion-Webui-Civitai-Helper) | Working; `master` includes `Video`/`Audio` tab support and Gradio 6 UI/JS updates (`gr.Group`, lazy tab binding). |
| [stable-diffusion-webui-images-browser-reforge](https://github.com/Panchovix/stable-diffusion-webui-images-browser-reforge) | `reforge` | [stable-diffusion-webui-images-browser](https://github.com/AlUlkesh/stable-diffusion-webui-images-browser) | Working; optimized for large galleries (`10k–100k+` files) and updated for Gradio 6 `Group`, tabs, and gallery selectors. |
| [sd-dynamic-prompts-reforge](https://github.com/Panchovix/sd-dynamic-prompts-reforge) | `main` | [sd-dynamic-prompts](https://github.com/adieyal/sd-dynamic-prompts) | Working; updated dependency bounds (`dynamicprompts` / `send2trash`) for `transformers 5.x`, independent combinatorial batches with aligned seeds, async `Wildcards Manager` loading, and Gradio 6 tab detection. |
| [sd-webui-infinite-image-browsing-reforge](https://github.com/Panchovix/sd-webui-infinite-image-browsing-reforge) | `main` | [sd-webui-infinite-image-browsing](https://github.com/zanllp/sd-webui-infinite-image-browsing) | Working; synced with upstream IIB, `Send to Video` / `Send to Audio` / `Send to txt2media`, MP4/FLAC/WAV/MP3 generation metadata reading, short video thumbnails, `av>=14`, and Gradio 6 lazy tab `iframe` remounting. |
| [sd-webui-moar-generate-reforge](https://github.com/Panchovix/sd-webui-moar-generate-reforge) | `main` | [sd-webui-moar-generate](https://github.com/Haoming02/sd-webui-moar-generate) | Working; updated for Gradio 6 radio state detection and lazy `#tab_settings` mounting. |
| [sd-webui-prompt-format](https://github.com/Panchovix/sd-webui-prompt-format) | `main` | [sd-webui-prompt-format](https://github.com/Haoming02/sd-webui-prompt-format) | Working; updated for Gradio 6 lazy `#tab_settings` mounting and hidden helper row. |
| [sd-webui-prompt-all-in-one-reforge](https://github.com/Panchovix/sd-webui-prompt-all-in-one-reforge) | `reforge` | [sd-webui-prompt-all-in-one](https://github.com/Physton/sd-webui-prompt-all-in-one) | Working; updated Vue 3 frontend for Gradio 6 lazy tab mounting (`<Teleport>` slots across `txt2media`, `img2img`, `Video`, and `Audio`), Svelte 5 infotext paste popup, light/dark theme sync, `Load on Generation` deferred token counting, and hardened `/physton_prompt/*` API routes. |
| [a1111-sd-webui-tagcomplete-reforge](https://github.com/Panchovix/a1111-sd-webui-tagcomplete-reforge) | `reforge` | [a1111-sd-webui-tagcomplete](https://github.com/DominikDoom/a1111-sd-webui-tagcomplete) | Working; fixes Gradio 6 prompt textarea selectors and `.gradio-textbox` popup overflow clipping across `txt2media`, `img2img`, `Video`, and `Audio`, restores keystroke debounce, supports multi-directory `--lora-dir`, syncs `Load on Generation` checkpoints, and hardens `/tacapi/v1/*`. |
| [sd-simple-dimension-preset-reforge](https://github.com/Panchovix/sd-simple-dimension-preset-reforge) | `reforge` | [sd-simple-dimension-preset](https://github.com/gutris1/sd-simple-dimension-preset) | Working; mounts resolution preset controls across `txt2media`, `img2img`, and `Video` via `onElementMounted` with zero extra `gradio_config` components, syncs Svelte 5 `gr.Slider` values, replaces external `esm.sh` CodeMirror with an offline modal editor, and persists `simple-preset.txt` atomically. |
| [sd-webui-tabs-extension-reforge](https://github.com/Panchovix/sd-webui-tabs-extension-reforge) | `reforge` | [sd-webui-tabs-extension](https://github.com/Haoming02/sd-webui-tabs-extension) | Working; replaces extension accordions with a compact tabs layout, updated for Gradio 6 `visible="hidden"` helper controls, `window.opts` settings loading, lazy `img2img` and `gradio_expand` accordion hydration, `InputAccordion` checkbox decoupling, Svelte-safe selectable `Scripts` mount/unmount, and `Reload UI` resets. |
| [stable-diffusion-webui-auto-tls-https-reforge](https://github.com/Panchovix/stable-diffusion-webui-auto-tls-https-reforge) | `master` | [stable-diffusion-webui-auto-tls-https](https://github.com/papuSpartan/stable-diffusion-webui-auto-tls-https) | Working; migrated from `certipie` to `cryptography` with self-signed CA, SANs, and `SSL_CERT_FILE` for Gradio 6 `httpx` self-checks. |
| [sd-webui-reforge-tagger](https://github.com/Panchovix/sd-webui-reforge-tagger) | `main` | Built for reForge | Working; native PyTorch support for WD EVA02 2026 Canary, PixAI v1.0, WD v3, AnimeTIMM, optional ONNX, and VLM mixing. |
| [reForge-RES4LYF](https://github.com/Panchovix/reForge-RES4LYF) | `reforge` | [RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF) | Working; classic UNet and native DiT/Video/Audio samplers and schedulers. |
| [reForge-Drama3](https://github.com/Panchovix/reForge-Drama3) | `reforge` | [ComfyUI-Drama3](https://github.com/PedroMarinhoDev/ComfyUI-Drama3) | Working. |
| [reForge-Sigmas_merge](https://github.com/Panchovix/reForge-Sigmas_merge) | `main` | Built for reForge | Working. |
| [sd-infinity-grid-generator-script-reforge](https://github.com/Panchovix/sd-infinity-grid-generator-script-reforge) | `reforge` | [sd-infinity-grid-generator-script](https://github.com/mcmonkeyprojects/sd-infinity-grid-generator-script) | Working. |
| [sd-webui-cads-reforge](https://github.com/Panchovix/sd-webui-cads-reforge) | `reforge` | [sd-webui-cads](https://github.com/v0xie/sd-webui-cads) | Working. |
| [sdwebui-nai-api-reforge](https://github.com/Panchovix/sdwebui-nai-api-reforge) | `reforge` | [sdwebui-nai-api](https://github.com/Metachs/sdwebui-nai-api) | Working. |
| [sd-webui-ranbooru-reforge](https://github.com/Panchovix/sd-webui-ranbooru-reforge) | `reforge` | [sd-webui-ranbooru](https://github.com/Inzaniak/sd-webui-ranbooru) | Working. |

## Built-in extensions (verified on Gradio 6)

| Built-in extension | Status | Notes |
|---|---|---|
| ControlNet Integrated | Working | Verified across `txt2media`, `img2img`, and `Video` tabs. |
| ForgeCanvas | Working | `img2img`, `Inpaint`, and `Inpaint sketch` canvas tools verified on Gradio 6. |
| MultiDiffusion Integrated | Working | Set **Tile Batch Size** in txt2img or img2img. Use **Hires pass only** to keep the first pass intact and apply tiles to Hires or gallery upscaling. |
| LoRA Control | Working | Dynamic LoRA step schedules (`<lora:name:0@0,1@1>`). Disable external `sd_webui_loractl_reforge_y` if installed. |
| Classic UNet Tweaks | Working | `FreeU`, `SelfAttentionGuidance`, `HyperTile`, `Kohya HRFix`, and `LatentModifier`. |
| CFG & Guidance | Working | `Mahiro CFG`, `RescaleCFG`, `APG & Guidance Limiter`, `DynamicThresholding`, `SLG`/`NAG`, and `Advanced Model Sampling`. |
| Soft Inpainting | Working | Built-in inpaint blending controls. |
| Seed Variance Enhancer | Working | Built-in seed variance accordion. |

## Tested third-party upstream extensions

### Working out of the box

| Extension | Status | Notes |
|---|---|---|
| [neo-krea2-negpip](https://github.com/aoleg/neo-krea2-negpip) | Working | Built-in reForge & Gradio 6 `NegPiP (DiT)` support for `Krea 2`, `MOSS-Image` (including `MOSS-TARD`), `MiniMax-H3-Image`, and `Ideogram 4` / `4.6`; coexists side-by-side with `sd-forge-negpip-reforge`. |
| [sd-perturbed-attention](https://github.com/pamparamm/sd-perturbed-attention) | Working | `PAG`, `SEG`, and `SWG` accordions work via core compatibility shims. |
| [sd-refdrop](https://github.com/tocantrell/sd-refdrop) | Working | Loads cleanly in `txt2media` and `img2img`. |
| [sdweb-merge-block-weighted-gui](https://github.com/bbc-mc/sdweb-merge-block-weighted-gui) | Working | `Merge Block Weighted` tab loads and operates cleanly. |
| [sd-webui-cd-tuner](https://github.com/hako-mikan/sd-webui-cd-tuner) | Working | `CD Tuner` accordion works in `txt2media` and `img2img`. |
| [sd_webui_stealth_pnginfo](https://github.com/ashen-sensored/sd_webui_stealth_pnginfo) | Working | Loads cleanly and integrates with `Send to img2img`. |
| [Stable-Diffusion-WebUI-Image-Filters](https://github.com/Zuellni/Stable-Diffusion-WebUI-Image-Filters) | Working (requires `pilgram`) | UI components are compatible with Gradio 6 once `pilgram` is installed in the venv. |

### Incompatible in upstream repository (use ported fork or workaround)

| Upstream extension | Issue on Gradio 6 | Recommended replacement / workaround |
|---|---|---|
| [adieyal/sd-dynamic-prompts](https://github.com/adieyal/sd-dynamic-prompts) | Older `dynamicprompts` pip constraint conflicts with `transformers 5.x`, and `dynamic_prompting.js` uses legacy `#tabs > .tabitem` selectors. | Use [Panchovix/sd-dynamic-prompts-reforge](https://github.com/Panchovix/sd-dynamic-prompts-reforge) (`main`). |
| [zanllp/sd-webui-infinite-image-browsing](https://github.com/zanllp/sd-webui-infinite-image-browsing) | `requirements.txt` pins older `av`, and `javascript/index.js` breaks when Gradio 6 unmounts/remounts inactive tabs. | Use [Panchovix/sd-webui-infinite-image-browsing-reforge](https://github.com/Panchovix/sd-webui-infinite-image-browsing-reforge) (`main`). |
| [papuSpartan/stable-diffusion-webui-auto-tls-https](https://github.com/papuSpartan/stable-diffusion-webui-auto-tls-https) | Legacy `certipie` import and missing `SSL_CERT_FILE` break Gradio 6 `httpx` self-checks and `uvicorn` startup. | Use [Panchovix/stable-diffusion-webui-auto-tls-https-reforge](https://github.com/Panchovix/stable-diffusion-webui-auto-tls-https-reforge) (`master`). |
| [Haoming02/sd-webui-moar-generate](https://github.com/Haoming02/sd-webui-moar-generate) | Throws `TypeError` reading `#setting_moar_*` before `#tab_settings` is mounted and queries legacy `label.selected` radios. | Use [Panchovix/sd-webui-moar-generate-reforge](https://github.com/Panchovix/sd-webui-moar-generate-reforge) (`main`). |
| [Haoming02/sd-webui-prompt-format](https://github.com/Haoming02/sd-webui-prompt-format) | Throws `TypeError` reading `#setting_pf_*` in `pf_configs.js` before `#tab_settings` is mounted lazily. | Use [Panchovix/sd-webui-prompt-format](https://github.com/Panchovix/sd-webui-prompt-format) (`main`). |
| [Physton/sd-webui-prompt-all-in-one](https://github.com/Physton/sd-webui-prompt-all-in-one) | Throws `TypeError` reading `#img2img_prompt` in `App.vue` before `#tab_img2img` is mounted lazily, breaks Svelte 5 `#paste` delegation, and stalls waiting for lazy Extra Networks DOM cards. | Use [Panchovix/sd-webui-prompt-all-in-one-reforge](https://github.com/Panchovix/sd-webui-prompt-all-in-one-reforge) (`reforge`). |
| [DominikDoom/a1111-sd-webui-tagcomplete](https://github.com/DominikDoom/a1111-sd-webui-tagcomplete) | Direct-child `#txt2img_prompt > label > textarea` selectors fail to match Gradio 6 `<label><div class="input-container"><textarea>`, `.gradio-textbox` clips `.autocompleteParent`, and list-valued `--lora-dir` disables LoRA indexing. | Use [Panchovix/a1111-sd-webui-tagcomplete-reforge](https://github.com/Panchovix/a1111-sd-webui-tagcomplete-reforge) (`reforge`). |
| [gutris1/sd-simple-dimension-preset](https://github.com/gutris1/sd-simple-dimension-preset) | Relies on removed Gradio 3 `.codemirror-wrapper` / `.gradio-container > .main` / `#tab_txt2img[style*='display: block']` DOM nodes and remote `esm.sh/@codemirror/view` dynamic imports. | Use [Panchovix/sd-simple-dimension-preset-reforge](https://github.com/Panchovix/sd-simple-dimension-preset-reforge) (`reforge`). |
| [Haoming02/sd-forge-negpip](https://github.com/Haoming02/sd-forge-negpip) | Top-level `from backend.nn.anima import SelfCrossAttention` raises `ModuleNotFoundError` at startup on reForge, and Anima path only hooks Forge Neo's `backend.*`. | Use [Panchovix/sd-forge-negpip-reforge](https://github.com/Panchovix/sd-forge-negpip-reforge) (`reforge`). |
| [Haoming02/sd-webui-tabs-extension](https://github.com/Haoming02/sd-webui-tabs-extension) | Hidden `visible=False` helper controls are omitted from the Gradio 6 DOM, lazy `#tab_img2img` and `#tab_settings` throw `TypeError` at boot, closed accordions stay unhydrated, and moved selectable script groups fail to unmount in Svelte 5. | Use [Panchovix/sd-webui-tabs-extension-reforge](https://github.com/Panchovix/sd-webui-tabs-extension-reforge) (`reforge`). |
| [muerrilla/stable-diffusion-NPW](https://github.com/muerrilla/stable-diffusion-NPW) | Python script works, but `javascript/setup.js` throws `TypeError` on missing `.icon`/`.open` nodes and lazy `#tab_img2img`. | Guard DOM lookups in `javascript/setup.js` with optional chaining (`?.`) and re-run on `onUiTabChange` / `onAfterUiUpdate`. |
