# Stable Diffusion WebUI Forge/reForge

Stable Diffusion WebUI Forge/reForge is a platform on top of [Stable Diffusion WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui) (based on [Gradio](https://www.gradio.app/)) to make development easier, optimize resource management, speed up inference, and study experimental features.

The name "Forge" is inspired from "Minecraft Forge". This project is aimed at becoming SD WebUI's Forge.

ReForge will have some work and is WIP to update to latest samplers, model supports and more.

# Branches

* main: Main branch.
* dev: Development branch. Changes land here first and then go to main.
* dev-gradio4: Gradio 4 port. It will be merged step by step until it reaches main.

# Installing reForge

### (Suggested) Clean install.

You need Python 3.12 (recommended) or 3.11, and Git.

```bash
git clone https://github.com/Panchovix/stable-diffusion-webui-reForge.git
cd stable-diffusion-webui-reForge
git checkout main
```
`git checkout main` is the stable branch, `git checkout dev` is this development branch. Then run `webui-user.bat` (Windows) or `webui-user.sh` (Linux: first uncomment and adjust the lines for your folders, paths and settings).

When you want to update:
```bash
cd stable-diffusion-webui-reForge
git pull
```

Other Python versions, the torch build the launcher installs, older GPUs, CUDA 11, xformers, DirectML and Intel Arc: see [docs/advanced_install.md](docs/advanced_install.md).

# Backend: comfy/

reForge runs on the ComfyUI backend. `comfy/` and `node_helpers.py` are a verbatim copy of ComfyUI at the commit named in `comfy_upstream.txt`, under the GPL-3.0 (full text in `LICENSE-ComfyUI`, also listed in `html/licenses.html`).

- Nothing under `comfy/` or `node_helpers.py` is edited by hand. What reForge needs on top of the backend lives in `modules_forge/`: the bootstrap that translates the reForge flags into `comfy/cli_args.py` flags, the loader, the model families, sage attention and the sampler overlay.
- `ldm_patched.*` is kept only as a compatibility alias for third-party extensions (`modules_forge/compat/ldm_patched_alias.py`). It returns the same `comfy` module objects, logs a warning once per module and will be removed.
- The backend is synced with ComfyUI from the repository side, in periodic reviews. How, and the few runtime patches reForge applies on the `comfy` namespace: [docs/backend_sync.md](docs/backend_sync.md).

# Model families

Besides SD1, SD2 and SDXL checkpoints, reForge generates natively with the model families below. They sample with ComfyUI's samplers, schedulers and node bodies from `comfy/`, and for the cases listed in `CHANGELOG.md` the images are identical, bit for bit, to ComfyUI at the commit in `comfy_upstream.txt`. `AND` follows the A1111 formula and differs from ComfyUI only by the order of the floating point operations.

MOSS-Image and Anima generate and are verified against ComfyUI. Next in the list are MiniMax H3 (video with audio), LTX 2.5 (video) and Krea2 (image), not available in this branch yet. For the other models the backend knows, see [docs/supported_models.md](docs/supported_models.md).

- **Files by role.** A family ships as separate files: the diffusion model (DiT) goes in `models/diffusion_models` (or `models/unet`), the text encoder in `models/text_encoders` (or `models/text_encoder`, `models/clip`) and the VAE in `models/VAE` (or `models/vae`). `--diffusion-models-dir`, `--text-encoders-dir` and `--vae-dir` add folders. The diffusion models appear in the checkpoint list with their family as a suffix, and the family is detected from the weights.
- **Automatic choice.** With the Text Encoder and VAE settings on `Automatic`, reForge loads the file with the name of the checkpoint or else the file the family names in the table. With a family loaded, those settings only list files that fit it. A file that does not fit is replaced by one that does, with a notice, and a missing role stops the load with a message that names the file to add.
- **UI.** The Family accordion shows the variant, the shift and a "Family defaults" button. Families with recipes that take images show three reference image slots, and families with a prompt enhancer show an "Enhance prompt" button. The sampler and schedule lists only offer what the family takes, sizes step by the multiple the family needs, and options that do not apply are hidden or marked.
- **API.** `/sdapi/v1/txt2img` and `/sdapi/v1/img2img` take `variant`, `recipes`, `shift`, `reference_images` and `prompt` as a list with one prompt per image. Roles are chosen with `sd_model_checkpoint`, `sd_text_encoder` and `sd_vae` in `override_settings`. An unknown checkpoint, text encoder, VAE or variant returns 422 with the reason.
- **Infotext.** It records `Family`, `Variant`, `Text encoder`, `Sampling mode`, `Text route` and `Weights format`, and pasting it back restores the checkpoint, the text encoder, the variant and the shift. Batches take their noise from one seed as in ComfyUI: images of a batch share `Seed` and add `Noise index`, instead of A1111's one seed per image.
- **Limits for every family.** Extensions that need UNet blocks (FreeU, SAG, HyperTile, Kohya HRFix, ControlNet, ToMe), 4D latents (MultiDiffusion) or discrete timesteps (Latent Modifier, Dynamic Thresholding, APG) are skipped with a notice. Hires fix runs on the loaded model and the hires checkpoint does not apply. Inpaint keeps the original masked content, so latent noise and latent nothing do not apply. `--torch-compile` runs these families in eager mode.

| Family | Files by role | Variants | What works | Recipes | Known limits |
|---|---|---|---|---|---|
| MOSS-Image | DiT in `models/diffusion_models`, text encoder `qwen3.5_9b_bf16` in `models/text_encoders`, VAE `flux2-vae_small` in `models/VAE` | none, the DiT loads in fp8 with the Diffusion model dtype setting | txt2img, img2img, inpaint, hires fix, batches, LoRA, `AND`, edit with up to three reference images, prompt enhancer. Defaults 25 steps, CFG 2.5, er_sde, Simple, sides multiple of 16 | `slg` (skip layer guidance, on by default), `edit` (the LoRA layouts of ComfyUI's MOSS-Image edit node, `Moss-Image-Edit` by default), `enhancer` | the prompt reaches the encoder as written, so A1111 emphasis and prompt editing do not apply. The prompt enhancer has no system prompt by default |
| Anima | DiT in `models/diffusion_models`, text encoder `qwen_3_06b_base` in `models/text_encoders`, VAE `qwen_image_vae` in `models/VAE` | `turbo` (detected from the file name, defaults 8 steps and CFG 1), the 2.9B preview loads as Anima, the DiT loads in fp8 with the Diffusion model dtype setting | txt2img, img2img, inpaint, hires fix, batches, LoRA, emphasis `(word:1.2)`, prompt editing `[a:b:0.5]`, alternation `[a\|b]`, `AND` with weights, `BREAK` as text. Defaults 30 steps, CFG 4, Euler, Simple, sides multiple of 16 | none | Anima 3.8B (`anima_v2_connector`) is not supported yet, its load stops with that message |

# reForge-comfy backend

reForge backend removes all WebUI's codes related to resource management and reworked everything. All previous CMD flags like `medvram, lowvram, medvram-sdxl, precision full, no half, no half vae, attention_xxx, upcast unet`, ... are all **REMOVED**. Adding these flags will not cause error but they will not do anything to the backend now (`--no-half` only keeps the upscalers in fp32).

Without any cmd flag, reForge can run SDXL with 4GB vram and SD1.5 with 2GB vram.

The flags below are defined in `modules_forge/args_parser.py` and `modules/cmd_args.py`. `modules_forge/bootstrap.py` translates most of them into `comfy/cli_args.py` flags and prints the result at startup as `reforge_comfy backend args:`.

**Some flags that you may still pay attention to:** 

1. `--always-offload-from-vram` (This flag will make things **slower** but less risky). Unloads models from VRAM to RAM after use instead of keeping them there (`--disable-smart-memory` in the backend). This can be useful if you use multiple software together and want reForge to use less VRAM and give some VRAM to other software, or when you are using some old extensions that will compete vram with reForge, or (very rarely) when you get OOM.

2. `--cuda-malloc` (This flag will make things **faster** but more risky). This will ask pytorch to use *cudaMallocAsync* for tensor malloc (skipped on GPUs known not to support it). The real speed up is often small, and many users reported that the async malloc crashes the program, so it is not the default. Users need to enable this cmd flag at their own risk.

3. `--pin-shared-memory` (This flag will make things **faster** but more risky). Lets the backend keep offloaded weights in pinned (page-locked) RAM, which moves them to the GPU faster. Without this flag reForge disables pinned memory. Pinned memory cannot be swapped out, so on systems with little RAM it can run out.

4. `--async-offload`. Offloads weights asynchronously, on two streams, while the GPU computes. Off by default in reForge.

Some extra flags that can help with performance or save VRAM, or more, depending of your needs:

(attention, only one of `--attention-*`, `--use-sage-attention`, `--use-sage-attention3` and `--use-flash-attention` at a time)

    --xformers
        Use xformers. The launcher installs it, see docs/advanced_install.md. Without this flag xformers is disabled.
    --use-sage-attention
        Use SageAttention, from https://github.com/thu-ml/SageAttention, on the diffusion model. Install the sageattention package in the venv separately, without it the default attention is used.
    --use-sage-attention3
        Use SageAttention 3. Needs the sageattn3 package and a Blackwell GPU, otherwise the default attention is used with a warning.
    --use-flash-attention
        Use FlashAttention. Needs the flash-attn package, startup stops without it.
    --attention-split
        Use the split cross attention optimization.
    --attention-quad
        Use the sub-quadratic cross attention optimization.
    --attention-pytorch
        Use PyTorch's scaled dot product attention.
    --force-upcast-attention
        Force enable attention upcasting.
    --disable-attention-upcast
        Disable all upcasting of attention. Should be unnecessary except for debugging.

(performance)

    --fast [fp16_accumulation fp8_matrix_mult cublas_ops]
        Enable untested optimizations that can lower quality. With no arguments it enables all of them.
    --allow-fp16-accumulation
        Enable FP16 accumulation in cuBLAS operations (same as --fast fp16_accumulation).
    --torch-compile
        Compile the diffusion model with torch.compile. The --torch-compile-* flags tune it. The model families above run in eager mode.
    --force-channels-last
        Force channels last format when inferencing the models.
    --cuda-device
        Set the id of the cuda device this instance will use.

(VRAM related)

    --always-gpu
        Store and run everything (text encoders/CLIP models, etc... on the GPU).
    --always-high-vram
        By default models will be unloaded to CPU memory after being used. This option keeps them in GPU memory.
    --always-low-vram
        Split the unet in parts to use less vram.
    --always-no-vram
        When lowvram isn't enough.
    --always-cpu
        To use the CPU for everything (slow).
    --reserve-vram
        Amount of VRAM in GB to leave for the OS and other software.

(float point type)

    --all-in-fp32
    --all-in-fp16
    --unet-in-bf16
    --unet-in-fp16
    --unet-in-fp8-e4m3fn
    --unet-in-fp8-e5m2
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

(other)

    --pytorch-deterministic
        Make pytorch use slower deterministic algorithms when it can. This might not make images deterministic in all cases.

(ignored with a warning, kept so old command lines still start)

    --directml (use the lts branch for DirectML)
    --disable-ipex-hijack
    --cuda-stream
    --always-normal-vram
    --nightly-builds

# Lora ctl (Control)

I've added this repo adapted for reforge.

This wouldn't be possible to do without the original ones!

Huge credits to cheald for Lora ctl (Control). Link for the reforge extension is: https://github.com/Panchovix/sd_webui_loractl_reforge_y.git

Many thanks to @1rre for his work for preliminary working version for lora control!

You can see how to use them on their respective repos

https://github.com/cheald/sd-webui-loractl

## Moved built-it extensions to separate repos

Since the UI got really cluttered with built it extensions, I have removed some of them and made them separate repos. You can install them by the extension installer on the UI or doing `git clone repo.git` replacing `repo.git` with the following links, in the extensions folder.

* RAUNet-MSW-MSA (HiDiffusion): https://github.com/Panchovix/reforge_jankhidiffusion.git
* Skimmed CFG: https://github.com/Panchovix/reForge-SkimmedCFG.git
* Forge Style Align: https://github.com/Panchovix/sd_forge_stylealign.git
* reForge Sigmas Merge: https://github.com/Panchovix/reForge-Sigmas_merge.git
* Differential Diffusion: https://github.com/Panchovix/reForge-DifferentialDiffusion.git
* Auomatic CFG: https://github.com/Panchovix/reForge-AutomaticCFG.git
* reForge_Advanced_CLIP_Text_Encode (not working yet): https://github.com/Panchovix/reForge_Advanced_CLIP_Text_Encode.git
* Hunyuan-DiT-for-webUI-main: https://github.com/Panchovix/Hunyuan-DiT-for-webUI-main.git
* PixArt-Sigma-for-webUI-main: https://github.com/Panchovix/PixArt-Sigma-for-webUI-main.git
* StableCascade-for-webUI-main: https://github.com/Panchovix/StableCascade-for-webUI-main.git
* StableDiffusion3-for-webUI-main: https://github.com/Panchovix/StableDiffusion3-for-webUI-main.git

# Last "Old" Forge commit (https://github.com/lllyasviel/stable-diffusion-webui-forge/commit/bfee03d8d9415a925616f40ede030fe7a51cbcfd) before forge2.
