## reForge: model families on the ComfyUI backend

### Offloading, MultiGPU, and runtime GPU selection:
* Added `--default-device <int>` to pick the primary GPU while keeping all other visible GPUs accessible, and extended `--cuda-device` to accept comma-separated device indices (`0,1`) or `all` in addition to a single index for `CUDA_VISIBLE_DEVICES` isolation.
* Added per-component device placement (`sd_unet_device`, `sd_text_encoder_device`, `sd_vae_device`) with CPU offloading across Diffusion UNet/DiT, Text Encoder, and VAE (`cached_patcher_init` hot-retargeting outside `torch.inference_mode()`), active whenever at least one GPU is visible, plus infotext recording (`Model device`, `Text encoder device`, `VAE device`).
* Added MultiGPU CFG Split (`multigpu_cfg_split`) using ComfyUI's `create_multigpu_deepclones` and `MultiGPUThreadPool` to distribute CFG > 1, batches, and `AND` across visible GPUs on both native and classic A1111 sampling paths.
* Added runtime Primary GPU switching (`sd_primary_gpu`) through the collapsible `Offloading / MultiGPU / Devices` top bar, Quicksettings, Settings, or API (`sd_primary_gpu`), unloading VRAM, switching the active CUDA/XPU device, and reloading the active checkpoint.
* Kept `Primary GPU` and `MultiGPU CFG Split` visible only when 2+ GPUs are visible (`multigpu.is_available()`), kept everything hidden in `--always-cpu` / 0-GPU mode, and hid the top bar by default (`multigpu_show_bar=False` in Settings, toggleable anytime or permanently hidden via `Hide bar`) on Gradio 4.40.0.

### 3D asset and multi-view generation:
* Added a standalone, extension-isolated `3D` tab (`tab_3d`, without `ScriptRunner`, `#3d_prompt`, or `#3d_extra_tabs`) with `gr.Model3D` interactive preview, send-to-3D buttons across txt2media, img2img, Video, Extras, and PNG Info, `Saving media` directory routing (`outdir_3d_samples`), and `GET /sdapi/v1/3d/models` / `POST /sdapi/v1/3d/run` API endpoints.
* Implemented native 3D and multi-view engines (`Hunyuan3D` 2.0, 2.0-mini, and 2.1 single-view/multi-view shape meshes, `TRELLIS.2` structure/shape/cascade + vertex-painted PBR meshes, `TripoSplat` binary 3D Gaussian Splatting `.ply`, and `SV3D` 360-degree orbit `.mp4`), pure-PyTorch/NumPy Surface Nets and glTF 2.0 `.glb` serialization, and standalone `clip_vision` safetensors header detection (DINOv3, DINOv2, and CLIP Vision) in `model_index`.

### Upscaling and diffusion super-resolution:
* Registered extension upscaler subclasses (`SwinIR`, `ScuNET`, and third-party `Upscaler` subclasses) in `modelloader.load_upscalers()` and added automatic `bfloat16` to `float32` fallback inside `upscaler_utils.tiled_upscale_2`.
* Added native diffusion super-resolution engines (`SeedVR2` image and video with RGBA alpha preservation and `lab`/`wavelet`/`adain` color correction, `SD x4 Upscaler`, `PiD`, `WAN22 RelayVSR`, `HunyuanVideo 1.5 SR Distilled`, and `SUPIR`), `Extras` postprocessing accordions, `model_index` detection for `hunyuan15_latent_upsampler` and `supir`, and `GET /sdapi/v1/upscale/models` / `POST /sdapi/v1/upscale/run` endpoints.

### Vision, depth, detection, segmentation, and FlowRVS:
* Added native support for non-generative vision, geometry, detection, and segmentation tools (`BiRefNet`, `DepthAnything3`, `MoGe` v1/v2/v3, `LotusD`, `RT_DETR_v4`, `SAM3`/`SAM31`, and `SAM3DBody`) via `Extras` postprocessing accordions, ControlNet preprocessors (`depth_anything_3`, `depth_moge2`, `normal_moge2`, `depth_lotus`, `openpose_sam3d_body`, `normal_sam3d_body`, `depth_sam3d_body`), and `GET /sdapi/v1/vision/models` / `POST /sdapi/v1/vision/run` (#95).
* Added folder roots and CLI flags `--geometry-estimation-dir`, `--detection-dir`, and `--background-removal-dir`, keeping non-generative weights filtered out of checkpoint/DiT selectors.
* Enabled `WAN21_FlowRVS` (`FlowRVS on Wan 2.1`) in the Video tab using `wan21_flow_rvs_mask_vae_bf16` and input `control_video`.

### Settings, CLI cleanup, and media export:
* Removed obsolete hypernetwork, `sd_unet`, dead CLI flags (keeping `--gfpgan-dir` and `--auto-launch` aliases, `--scunet-models-path`/`--swinir-models-path` wiring, `--verbose` loglevel, `--oneapi-device-selector`, and migration warnings for legacy flags), and 14 dead Settings while grouping classic-only SD1/SD2/SDXL options cleanly.
* Added `fp8_e4m3fn_fast` (`sd_unet_dtype`), `sd_text_encoder_dtype`, `sd_vae_dtype`, `dynamic_vram`, `vram_headroom`, `fast_features`, `no_hashing`, `skip_load_model_at_start`, `upcast_attn`, unified `disable_mmap_load_safetensors`, `unload_sd_during_upscale`, `lora_in_memory_limit` LRU cache, ControlNet settings wiring, and `reForge Sampler Parameters` scheduler wiring.
* Added media export settings (`video_codec` H.264/H.265, `video_crf`, `audio_format` FLAC/WAV/MP3, `media_save_preview_png`, `outdir_video_samples`, `outdir_audio_samples`, `extra_options_video`, `extra_options_audio`, `family_auto_apply_defaults`, and `video_upscaler_default`).
* Recovered NaN/Inf detection (`devices.test_for_nans`) with `auto_vae_precision` / `auto_vae_precision_bfloat16` VAE retry across image, video, and audio decode paths, fixed SDXL `v-pred` detection and `cached_patcher_init`, and added `.safetensors` metadata detection and UI badge for SDXL `v-pred`/`ztsnr`/`Flow`.
* Added DynamicThresholding `[DynThres]` X/Y/Z plot axes (#214) and expanded `Prompts from file or textbox` overrides (`--sampler_name`, `--scheduler`/`--schedule_type`, `--enable_hr`, `--hr_*`, booleans, styles) (#466).
* Added native Flux.1 Fill (`FluxInpaint`) inpainting conditioning via `InpaintModelConditioning` (#322) and fixed DynamicVRAM VAE dtype and CPU offload switching (`vae_nan`, `sd_vae`, and API `CHECKPOINT_LOAD_OPTIONS`).
* Expanded the built-in `Refiner` accordion, REST API fields (`refiner_cfg_scale`, `refiner_sampler`, `refiner_scheduler`), infotext, `sampling_host`/`native_pipeline`/`KDiffusionSampler`, and `X/Y/Z plot` with mid-generation Refiner `CFG scale`, `Sampler`, and `Schedule type` switching without requiring a second checkpoint (#218).

Families other than SD1, SD2 and SDXL run natively on the ComfyUI backend, with separate files in `models/diffusion_models`, `models/text_encoders` and `models/VAE`.

Native family batches take their noise from one seed (infotext adds `Noise index`), and extensions that do not fit are skipped as `No effect on this family`.

### Families:
* MOSS-Image generates natively as `[MOSSImage]` (txt2img, img2img, inpaint, hires fix, batches, LoRA) with `qwen3.5_9b_bf16` and `flux2-vae_small`.
* MOSS-Image text encoder and VAE can be swapped in the Text Encoder and VAE settings, which list only files that fit the family.
* MOSS-Image defaults: 25 steps, CFG 2.5, er_sde, Simple ("Family defaults" puts them back), width and height rounded up to multiples of 16.
* MOSS-Image takes the prompt as written: no A1111 emphasis or prompt editing, `AND` splits weighted parts and `BREAK` stays in the text.
* MOSS-Image skip layer guidance is on by default (layer 22, first half of the steps), `"recipes": {"slg": false}` turns it off in the API.
* MOSS-Image edit: up to three reference images (`reference_images` in the API) plus the edit LoRA via `<lora:...>`, layout set with `recipes.edit`.
* MOSS-Image "Enhance prompt" (or `"recipes": {"enhancer": true}`) rewrites the prompt with its text encoder, keeps `<lora:...>` tags, infotext adds `Prompt enhancer`.
* MOSS-Image diffusion model can load in fp8 via `sd_unet_dtype`, quantized files keep their format and the infotext records `Weights format`.
* MOSS-Image is bit identical to ComfyUI in txt2img (Euler, Euler a, er_sde), img2img and edit, inpaint pastes the original back outside the mask as A1111 does.
* Anima runs natively as `[Anima]` (txt2img, img2img, inpaint, hires fix, batches, LoRA, fp8) with `qwen_3_06b_base` and `qwen_image_vae`, and the 2.9B preview.
* Anima defaults: 30 steps, CFG 4, Euler, Simple, sides multiple of 16, `turbo` variant (file name, Variant list or `variant`) Family defaults 8 steps, CFG 1.
* Anima supports A1111 emphasis, prompt editing, alternation and weighted `AND`, `BREAK` passes as text and the infotext adds `Prompt editing: sigma`.
* Anima is bit identical to ComfyUI in txt2img (Euler, Euler a, er_sde), turbo, batch of two, emphasis and img2img, inpaint pastes the original back outside the mask.
* Anima 3.8B runs natively with bundled Semantic Connector v2 auto-activation (plus standalone v1/v2 adapters in `models/text_encoders`) using auxiliary `qwen35_4b.safetensors`, UI `Semantic connector` / strength / negative controls inside `Family`, and `recipes.anima_qwen35`.
* MiniMax H3 generates video with audio natively as `[MiniMaxH3]` (text, first and last frame, 1 frame still, reference to video), audio VAE in `sd_audio_vae`.
* MiniMax H3 defaults: 20 steps, CFG 1, res_multistep, Simple, 24 fps, 124 frames (17k+5 rule), sides multiple of 32, other values round up with a notice.
* MiniMax H3 variant comes from the file name (`ref2va` for reference to video, `fl2va` or neither for the rest) or the Variant list and `variant`.
* New Video accordion in txt2img and img2img sets Frames, FPS, First frame and Last frame (`frames`, `fps`, `first_frame`, `last_frame` in the API).
* MiniMax H3 reference to video takes `reference_images`, `reference_videos`, `reference_video_audios` and `reference_audios` in the API, or 3 UI image slots.
* MiniMax H3 "Shift (video and audio)" in the Family accordion (12 by default, `shift` in the API) sets the video shift, `recipes.shift_av` sets both.
* MiniMax H3 saves an mp4 (h264 + AAC) next to the first frame PNG, plays it under the gallery and returns it in `videos` in the API response.
* MiniMax H3 makes one video per batch (larger batches run as batch count) and needs an integer seed (`-1` for random).
* MiniMax H3 Image generates txt2img natively as `[MiniMaxH3Image]` (w4a8 supported), needs `config` metadata in its file, reference images not wired yet.
* MiniMax H3 Image defaults: 6 steps, CFG 1, Euler, Simple, sides multiple of 32, batch size 1 (larger runs as batch count), no shift.
* MiniMax H3 is bit identical to ComfyUI in the latents and first frame of every supported mode, MiniMax H3 Image in txt2img with the w4a8 file.
* Not supported yet for MiniMax H3: frame index guides, UI controls for reference videos and audios, and hires fix, img2img or inpaint for video.
* MiniMax H3 at CFG above 1 encodes the negative prompt as text, where ComfyUI's graphs have none or zero it out.
* MiniMax H3 Fun control works with `--torch-compile`.
* LTX 2.5 generates video with audio natively as `[LTXAV]` (text, image, first and last frame to video), needs `config` metadata in its file.
* LTX 2.5 latent upscaler comes from `models/latent_upscale_models`, chosen in `sd_latent_upscaler`.
* LTX 2.5 defaults: 8 steps, CFG 1, Euler a, 24 fps, 121 frames (8k+1 rule), sides multiple of 64, other values round up with a notice.
* LTX 2.5 variant (file name, Variant list or `variant`): `distilled` or neither samples in two stages, `dev` in one with video CFG 3 and audio CFG 7.
* Distilled two stage video uses fixed family sigmas (Steps does not apply), `"recipes": {"lt_stages": 1}` runs one stage and `stage_sigmas` sets them.
* LTX 2.5 image to video uses the First frame, first and last frame runs in one stage with Euler a instead of the chosen sampler, a Last frame alone is left out.
* LTX 2.5 writes the same mp4 as MiniMax H3 (48 kHz audio), with the first frame in the gallery and `videos` in the API response.
* The LTX 2.5 prompt reaches the text encoder as written, `AND` uses the A1111 formula (with dev's two CFG scales the parts are averaged by weight, with a notice).
* LTX 2.5 is bit identical to ComfyUI in the latents and first frame of every mode with the distilled nvfp4 file, and of dev with the int8 and bf16 files.
* LTX 2.5 audio decode is not bit deterministic between runs, and the text encoder unloads when the diffusion model does not fit next to it.
* Not supported yet for LTX 2.5: dev two stage LoRA recipe, UI stage controls, 1 frame stills, hires fix, img2img, inpaint and mixed prompts in a batch.
* Known limitation: LTX 2.5 first and last frame to video fails with `--xformers`, PyTorch attention (the default) works.
* Video upscale (MiniMax H3, LTX 2.5) in the Video accordion: Upscaler (hires fix list), Upscale by 1 to 4 (default 2), API `video_upscaler`, `video_upscale_by` (1 to 8).
* Video upscale: an unknown `video_upscaler` name returns 422, and at Upscale by 1 a model upscaler still runs, so a 1x model can clean the video.
* Video upscale infotext adds `Video upscaler` and `Video upscale by` only when the upscale ran, and 1 frame stills are not upscaled.
* Optional RTX Video Super Resolution upscaler (`RTX VSR` modes) with the `nvidia-vfx` package 0.2.0.0 or later on a CUDA device.
* Hires fix, img2img and inpaint on a MiniMax H3 or LTX 2.5 video stop before sampling with a message, a 1 frame still image is not stopped.
* Krea2 generates natively (txt2img, hires fix, LoRA, style reference) as `[Krea2]`: `krea2_turbo_nvfp4`, `krea2_turbo_bf16` or `krea2_raw_bf16`.
* Krea2 loads from `models/diffusion_models`, the text encoder `qwen3vl_4b_fp8_scaled` from `models/text_encoders` and `qwen_image_vae` from `models/VAE`.
* Krea2 variants come from the file name or the Variant list (`variant` in the API): `turbo` (also the fallback) and `raw`, sizes are multiples of 16.
* Krea2 Turbo defaults to 8 steps, CFG 1, Euler, Simple and mu 1.15, Raw to 52 steps and CFG 4.5, and "Family defaults" puts back those of the variant.
* Krea2 Raw takes the mu from the image size instead of Shift ("Mu by resolution", `mu_by_resolution` in the API, off for a manual mu), infotext `Mu` if not 1.15.
* Hires fix with Krea2 Raw samples the second pass at the mu of its own size and records `Hires Mu`.
* The prompt reaches the Krea2 text encoder as written, as with MOSS-Image.
* Krea2 style reference, on by default in every variant: up to three Reference images in txt2img and img2img (`reference_images`), with `<lora:krea2_style_reference:1>`.
* Krea2 style reference method set by `recipes.style_ref`, and `"qwen_edit_plus": null` ignores the reference images with a notice.
* Krea2 Raw runs the turbo LoRA `<lora:krea2_turbo_lora_rank_64_bf16:1>` with 8 steps, CFG 1 and `mu_by_resolution: false`, or the `turbo` Variant in the UI.
* Krea2 matches ComfyUI bit for bit in txt2img (Turbo and Raw), style reference and the turbo LoRA on Raw.
* Krea2 known limits: with reference images and CFG above 1 the negative prompt is encoded with them (ComfyUI zeroes it), and hires fix is not verified.
* Flux2 generates natively (txt2img, LoRA) with bf16 and GGUF weights of Flux.2 Klein 4B as `[Flux2]`, with `qwen_3_4b` and `flux2-vae_small` or `flux2vae`.
* Flux2 has no family defaults or Automatic files: pick the text encoder and VAE in Settings or `override_settings`, and use 4 steps and CFG 1 for Klein 4B.
* LoRA applies with its tag in the prompt to the bf16 and GGUF weights of Flux2.
* Flux2 matches ComfyUI bit for bit (ComfyUI-GGUF for GGUF files), also with LoRA, and repeated runs give the same image.
* Not verified yet for Flux2: img2img, inpaint, hires fix, ControlNet, Klein 9B and Flux.2 dev.
* Other image classes of ComfyUI (Chroma, PixArt, Qwen-Image, SD3, HiDream-I1, Flux.3 and more) get a label and Automatic text encoder and VAE files.
* Pixel space classes (Z-Image pixel space, PixelDiT, Chroma Radiance, SenseNova U1.5) load without a VAE file.
* Text encoders of two to four files load from a folder in `models/text_encoders`, listed as `TE: <folder> (L+G)`, `(L+G+T5)` or `(L+G+T5+Llama)`.
* Three-file text encoder folders load only for SD3 and four-file ones only for HiDream-I1, and the infotext lists every file and pastes back.
* HiDream-O1 files with the text encoder and VAE inside, as `hidream_o1_image_dev_fp8_scaled`, load as checkpoints.
* Flux.3 gets Automatic files (`qwen3vl_4b_fp8_scaled`, `flux2-vae_small`) and defaults Euler, Simple, mu ln(16), 16 steps, CFG 1 (`klein-base`: 50 steps, CFG 4).
* New `smoke_verified` flag for classes that match ComfyUI bit for bit in a short txt2img: 32 image classes pass, status in `docs/supported_models.md`.
* Video and audio classes get the same hints, a single `umt5_xxl` file loads as Wan's text encoder, and frame counts follow each latent format (4k+1 for Wan).
* The six audio families generate in txt2img and stop with a message in img2img and inpaint, and ACE-Step 1.0 now samples as audio, not as an image.
* 11 video classes (Wan 2.2, Wan VACE, HunyuanVideo, Mochi 1, LTX-Video and more) are `smoke_verified`, matching ComfyUI bit for bit.
* Native video families decode the whole video and tile only when VRAM runs out, LTX 2.5 keeps the tiled decode of its template.
* Classes that cannot run from a prompt (SAM 3, Depth Anything 3, Hunyuan3D, SeedVR2 and more) refuse to load, and "List diffusion models as checkpoints" leaves them out.
* SD3 and SD3.5 single-file checkpoints with the text encoders inside now load instead of being rejected, and SD3 is `smoke_verified`.
* Hunyuan-DiT 1.0, SenseNova U1.5, Flux.3 and HiDream-O1 are `smoke_verified`, HiDream-O1 loads as a checkpoint and no longer reuses the previous K/V cache.
* At CFG 1 the negative prompt has no effect on the native families, as in ComfyUI.
* On the native families, `AND` with weights not adding up to 1 averages the parts by weight at CFG 1 or with a CFG function (RescaleCFG, LTX 2.5 dev), with a notice.
* Advanced Model Sampling on a native family applies only modes with its timestep scale, others are skipped with a notice (all on MiniMax H3 and LTX 2.5).
* A diffusion model listed as a checkpoint gets a sha256 hash on its first load (minutes on large files), `--no-hashing` skips it.
* PixArt-alpha and PixArt-sigma fail with `ZeroDivisionError` when width plus height is 520 px or less, as in ComfyUI.
* `--use-sage-attention` and `--use-sage-attention3` apply to the diffusion model of every family, with default attention where sage cannot run.
* xformers and flash attention on a native family fall back to pytorch attention with one notice when the kernel fails.
* New `Attention kernel` setting (Settings, Optimizations): Automatic, pytorch, xformers, flash, sage or sage3, falling back to Automatic with a notice if unavailable.
* Changing `Attention kernel` reloads the model, and the infotext records `Attention` only when the kernel is not the backend default.
* One A1111 `--opt-*` attention flag reaches the backend if no other flag picks it, the rest, `--disable-opt-split-attention` and `--sub-quad-*` warn and are ignored.
* Settings `torch.compile`, `torch.compile mode` and `Run the compiled model eager for this generation` apply at the next generation without a restart.
* Turning `torch.compile` on reloads a model loaded without compile support, infotext `Compile` records the mode, `eager (<reason>)` or `<mode>, partly eager (<reason>)`.
* Flash attention with torch.compile works on Krea2 and Flux.2 Klein.
* The inductor cache moves to `cache/inductor-2` (old `cache/inductor` can be deleted), one set by `TORCHINDUCTOR_CACHE_DIR` does not move and must be cleared by hand.
* More torch.compile settings: backend, CUDA graphs, static shapes, inductor options and five inductor modes, with `lite` (closest to eager, `--torch-compile-mode lite`).
* The infotext `Compile` appends ` cudagraphs` or ` static` when used, for example `max-autotune-no-cudagraphs static`.
* torch.compile `emulate_precision_casts` (flags, Settings) rounds like eager, default only for Flux.2 Klein (compile verified), infotext `Compile: default emulate`
* `TORCHINDUCTOR_EMULATE_PRECISION_CASTS` no longer decides it, and with it on Triton uses the CUDA toolkit libdevice (`TRITON_LIBDEVICE_PATH` picks the file)
* A1111 CFG callbacks and `conditioning_modifiers` now run on the native families, and `on_cfg_denoised`, which never fired, fires on both routes
* LoRA patches carry the file name so LoRA Block Weight matches several LoRAs, and reForge detection strings are in `docs/extensions_contract.md`
* Wan Fun Control 2.1 (optional first frame) and Wan 2.2 Fun Control 5B (first reference image) generate natively from `control_video`
* Wan Fun Control 2.1 defaults to 16 fps, 50 steps, CFG 6, Euler and Simple, and a video recipe takes batch size 1 and no prompt editing
* Infotext `Wan recipe` records the recipe arguments, which paste back into `recipes` of an API request
* New optional Model parts: audio encoder (`models/audio_encoders`, `sd_audio_encoder`) and CLIP vision (`models/clip_vision`, `sd_clip_vision`, unused yet)
* New API fields for video recipes: `control_video`, `pose_video`, `face_video`, `background_video`, `character_mask` and `camera_pose`
* A bad base64 or `camera_pose` is a 422, an unreadable video stops with the field name, a field the recipe does not take is left out with a notice
* Wan Fun Camera 2.1 and 2.2 (low noise expert only) generate natively from `camera_pose` (Static by default) and a first frame, infotext `Camera pose` (pastes back)
* Wan Fun Camera takes `speed`, `fx`, `fy`, `cx` and `cy` as recipe arguments and defaults to 16 fps, 50 steps, CFG 6, Euler and Simple
* Wan 2.2 S2V and HuMo (reference image, S2V also `control_video`) and WanDancer (first frame, untested on real music) generate natively from `reference_audios`
* With Euler and Simple, S2V defaults to 16 fps, 40 steps, CFG 4.5, HuMo to 25 fps, 30 steps, CFG 6 and WanDancer to 30 fps, 25 steps, CFG 5
* WanDancer takes `video_frames` (the frames of the request by default) and `audio_inject_scale` as recipe arguments
* S2V and HuMo load `wav2vec2_large_english_fp16` and `whisper_large_v3_fp16` on Automatic (infotext `Audio encoder`), without one they run without audio
* Wan 2.2 Animate, Wan Animate 2, SCAIL and SCAIL 2 generate natively from a reference image and `pose_video` (one segment), SCAIL 2 nvfp4/mxfp8 on Blackwell
* Animate also takes `face_video`, `background_video` and `character_mask`, all four default to 4k+1 frames at 16 fps, SCAIL sides in steps of 32
* With a pose window narrower than 0 to 1, Animate 2 and SCAIL stop a prompt with `AND` with an error
* `character_mask` is read like ComfyUI: 1 minus the alpha when the alpha varies, else the luminance of each frame
* Control, pose, face and background videos, character mask, camera pose and reference audios are API only for now: the UI has no control for them yet
* Wan Animate and Animate 2 need preprocessed pose and face videos: reForge runs no pose or face detection
* Audio families generate natively from txt2img: a flac per sample (`audios` in the API) and a 1024x256 waveform image, img2img and inpaint unsupported
* Audio families get `duration` and `lyrics` (API and Audio accordion), skip hires fix and refuse prompt editing and `AND`
* Audio infotext writes `Duration`, `Audio duration`, `Sample rate` and `Lyrics` instead of `Size`, and Duration and Lyrics paste back
* Family hint `negative_cond: 'zero'` zeroes the negative (ACE-Step 1.0 and 1.5, MiniMax Music 3, YuE2), so the negative prompt is ignored with a notice
* Native families get LCM, Gradient Estimation CFG++, SEEDS 2/3 DP, SA-Solver(-Pece), DPM++ SDE CFG++ and Euler A2
* With them all 13 samplers of the Forge Neo extension `sd_forge_neo_extra_samplers` are on every family, SD1, SD2 and SDXL keep their samplers and pixels
* The API and pasted infotext take ComfyUI and Forge Neo sampler aliases, which gave the default sampler before
* Native sampling resizes latents made for another temporal ratio as ComfyUI's KSampler does
* Native DPM++ SDE, 2M SDE and 3M SDE use ComfyUI's Brownian noise: new samples per seed in the native mode of SD1, SD2 and SDXL, default mode unchanged
* Hidden option `--dump-native-audio <folder>` saves each native audio sample as safetensors (`waveform`, `sample_rate`)
* Stable Audio Open generates audio natively with `t5-base`, defaults 50 steps, CFG 4.98, DPM++ 3M SDE, Exponential and 47.6 s
* Optional `sa_conditioning` recipe sets `seconds_start` and `seconds_total`, infotext `Audio conditioning recipe`, which pastes back
* Stable Audio 3 generates audio natively with `t5gemma_b_b_ul2`, defaults 8 steps, CFG 1, LCM, Simple and 120 s
* ACE-Step 1.0 generates music natively from tags (the prompt), `lyrics` and `lyrics_strength`, with the `ace_tonemap` CFG recipe on by default
* ACE-Step 1.0 defaults to 50 steps, CFG 5, Euler, Simple, shift 5 and 120 s
* ACE-Step 1.5 generates music natively (`ace15_encode` takes `bpm`, `timesignature`, `language`, `keyscale`), defaults 8 steps, CFG 1 and 120 s
* ACE-Step 1.5 text encoder is a folder of two Qwen3 files in `models/text_encoders`, chosen in the Text Encoder setting
* MiniMax Music 3 generates music natively from a caption and `lyrics` and may end the song early, `minimax_music_encode` cannot be turned off
* MiniMax Music 3 defaults to 30 steps, CFG 1.7, Euler, Simple and 60 s
* YuE2 generates songs natively from a style and `lyrics` (ABC score in `abc`), without ABC planning or audio cover, `yue2_encode` cannot be turned off
* YuE2 defaults to 32 steps, CFG 1, DPM2, SGM Uniform and 120 s
* ACE-Step 1.0/1.5, MiniMax Music 3 and YuE2 infotext `Audio encode recipe` (ACE-Step 1.0 also `Audio CFG recipe`) pastes back into API `recipes`
* Wan 2.2 14B generates natively (T2V and I2V via `wan_i2v` with `first_frame`) using dual-expert sampling (`Low-noise expert`, `Expert split` `sigma`/`step`, `Expert boundary`, `Low-noise CFG`) and unloads the high-noise expert between stages.
* LoRAs accept `:expert=high|low|both` to route UNet patches to a single expert or both during dual-expert sampling.
* Wan 2.2 14B matches ComfyUI bit for bit on GPU in single T2V, dual-expert sigma-handoff T2V, 4-step LightX2V dual T2V and 4-step LightX2V dual I2V.

### Video, audio and dependencies:
* PyAV reads API reference images and first/last frames like ComfyUI, every frame of animated files, so JPEG, WebP and grayscale PNG now match (MOSS-Image edits too).
* Gradio temp files go to `tmp/gradio` in the data dir, cleared of `.png`, `.mp4` and `.flac` at startup, and a user-set `GRADIO_TEMP_DIR` is left as is.
* PyAV is a requirement (`av` 18.1.1 on Python 3.11, 19.0.2 from 3.12) for video and audio files.
* comfy-kitchen is required at startup: if missing, the launcher stops and prints `pip install comfy-kitchen==0.2.42`.
* Models loaded by role are built in inference mode, fixing `Cannot set version_counter for inference tensor` on partly unloaded quantized text encoders.
* `transformers` in `requirements.txt` is aligned to 4.57.6.

### Dynamic VRAM:
* ComfyUI's dynamic VRAM is on by default on Nvidia and AMD ROCm 7.14+, so models larger than VRAM run (torch < 2.8 needs `--enable-dynamic-vram`).
* `--disable-dynamic-vram`, `--always-gpu`, `--always-high-vram`, `--always-no-vram` and the CPU keep classic loading, and `--always-low-vram` only applies there.
* `--disable-dynamic-vram --always-low-vram` matches ComfyUI `--lowvram` (partial loads, text encoder on CPU), and LTX 2.5 does not fit 16 GB on that path.
* Pinned memory and async offload are on by default (`--disable-pinned-memory`, `--disable-async-offload`, `--async-offload`), `--pin-shared-memory` only warns.
* New flags: `--vram-headroom`, `--enable-dynamic-vram`, `--fast-disk`, `--disable-fast-disk`, `--disable-comfy-compiler` and `--disable-nvml-pressure`.
* With dynamic VRAM, `--reserve-vram` is the VRAM it keeps free for other software, as in ComfyUI.
* On Linux dynamic VRAM reads VRAM pressure through CUDA, not NVML, so `--disable-nvml-pressure` only matters on Windows.
* Each generation stage frees dynamic loading buffers when it ends (also on failure), and pinned memory is freed when free RAM drops under 10%.
* With dynamic VRAM, `--always-offload-from-vram` unloads all models after each generation.
* Switching or reloading checkpoints unloads the old model first, fixing "Unload checkpoint" failing with `'NoneType' object has no attribute 'encoder'`.
* That failure also hit without dynamic VRAM when the previous checkpoint had a LoRA, and a failed unload of all models no longer breaks later generations.
* The first checkpoint loaded at startup is no longer kept in memory after a checkpoint switch, and extensions get `main_thread.run_detached`.
* `--torch-compile` turns dynamic VRAM off, and with `--enable-dynamic-vram` too the model runs uncompiled and logs why.
* With dynamic VRAM, a VAE chosen by file is built as a new VAE and the checkpoint VAE is kept to switch back.
* With dynamic VRAM, SD1, SD2 and SDXL text encoder embeddings are cast like ComfyUI, and the SDXL pooled projection keeps its LoRA patches.
* SD1, SD2 and SDXL text encoders no longer register their token embedding twice, which dynamic VRAM put in VRAM (about 150 MB on fp32 SD1.5, 200 MB on SDXL).
* With dynamic VRAM, fp32 text encoders keep layer norms and position embeddings in fp32 like ComfyUI, so fp32 SD1.5 renders slightly differently.
* A1111 `--lowvram`, `--medvram` and `--medvram-sdxl` now print the ignored flag warning.
* For extension authors: `UnetPatcher.from_model_patcher` returns a `DynamicUnetPatcher` for dynamically loaded models, with patches applied at cast time.
* With dynamic VRAM, image-conditioned generations, LoRAs and fp8 models give different pixels (same as ComfyUI), `--disable-dynamic-vram` restores the old ones.

### Quantized and GGUF files:
* GGUF diffusion models in `models/diffusion_models` load by role, stay quantized and show their class, e.g. `flux-2-klein-4b-Q4_K_M.gguf [Flux2]`.
* GGUF text encoders load by role and appear in the Text Encoder setting, qwen3 only (e.g. `Qwen3-0.6B-Base-Q8_0` for Anima), other architectures stop.
* LoRA applies to GGUF weights as in ComfyUI-GGUF, at a time cost on every step.
* GGUF models always load with the classic model patcher, even with dynamic VRAM on.
* `Weights format` shows the GGUF type, e.g. `DiT float32 gguf Q4_K_M emulated`, and the Diffusion model dtype setting does not apply to GGUF.
* GGUF VAEs, unrecognized GGUF files and GGUF diffusion models of A1111 checkpoint families stop with the file name and reason.
* The `gguf` package (0.19.0) is a requirement, loaded only for GGUF files, with a `pip install gguf==0.19.0` hint if missing.
* Text encoders whose quantized layers dequantize to encode (int8, fp8, nvfp4, GGUF) print a notice when they load.
* LoRA on quantized diffusion weights (fp8 scaled, int8, nvfp4) partly offloaded by classic loading applies every forward like ComfyUI, costing time per step.
* NF4 or SVDQuant files loaded as text encoder or VAE stop with the name of the format.
* For extension authors: `UnetPatcher.from_model_patcher` returns a `GGUFUnetPatcher` for GGUF diffusion models, with LoRA patches applied in the forward.

### Zero Terminal SNR and advanced model sampling:
* Zero terminal SNR is applied once on checkpoints with the `ztsnr` key (NoobAI), changing most images, `use_old_ztsnr_double_rescale` restores old seeds.
* With advanced model sampling Discrete on, its Zero SNR checkbox alone decides zsnr, over the noise schedule and the checkpoint `ztsnr` key, like ComfyUI.
* `sigma_max` schedules (Karras, Exponential) on ztsnr now warn.
* `ztsnr_pristine_sigma_max` (off) starts `sigma_max` schedules of A1111 samplers at about 14.6 instead of 4518.8, infotext `ztsnr pristine sigma max: True`.
* Advanced model sampling adds `img_to_img`, `img_to_img_flow`, `edm`, `cosmos_rflow` and an "Aura Flow Sampling Type" radio (`flow`, `img_to_img_velocity`).
* The Aura Flow type is an optional 17th script argument (16-argument requests use `flow`), and the infotext records `aura_flow_sampling` only when not `flow`.

### ControlNet:
* Native families run ControlNet through ComfyUI in first pass and hires fix; unfit units are skipped and listed in `No effect on this family`.
* On native families the control mode is hidden; API control mode, advanced weighting or an unsupported unit mask give a notice and do not apply.
* Model patches load from `models/model_patches` (`--model-patches-dir`) as unit models: Anima LLLite, Z-Image Fun and MiniMax H3 Fun; skipped on SD1, SD2 and SDXL.
* SD1.5 and SDXL ControlNets (`cldm` files and Control-LoRA) load through ComfyUI's loader; IP-Adapter, InstantID and ControlLLLite keep their own paths.
* A unit's model list hides ControlNets of another class than the loaded checkpoint and follows checkpoint changes; the API still accepts every file.
* LTX 2.5 takes no ControlNet: first pass units are skipped with a notice.
* SD1, SD2 and SDXL union ControlNets take `union_control_type` (UI or API), saved as `Union Control Type` unless `Unknown`; invalid API values disable the units.
* Diff ControlNets load with the UNet of the loaded checkpoint, as ComfyUI's DiffControlNetLoader does.
* A unit mask reaches the inpaint ControlNets of native families (Qwen-Image InstantX Inpainting, Flux AliMama inpainting beta).
* The union type reaches Flux InstantX union ControlNets with a mode embedder; other native ControlNets ignore it with a console notice.
* Flux InstantX Union Pro 2.0, Flux AliMama inpaint, Z-Image Fun and Anima LLLite with canny now match ComfyUI exactly (Anima canny images change).
* Qwen-Image 2.1 takes the Qwen-Image 2.1 Fun ControlNet as a model patch.
* Known issue: on Flux.1 or Flux2, setting the text encoder back to Automatic fails with `needs a text encoder`; pick a text encoder file or another checkpoint.

### Fixes and API:
* A1111 ancestral and SDE samplers (`Euler a`, `DPM2 a`, `DPM++ 2S a`, `DPM++ SDE`, `DPM++ 2M SDE`, `DPM++ 3M SDE`, plus `Euler a Comfy`) now use ComfyUI `CONST`/Rectified-Flow-aware samplers when `model_sampling` is `CONST` (such as SDXL Rectified Flow via Advanced Model Sampling).
* Fixed SageAttention producing NaN/black images on SM89/90/120 (eager and torch.compile) when any V channel is all zero, such as SDXL with an empty negative prompt.
* Fixed broken ControlNet preprocessors (pidinet, uniformer, normalbae, depth_anything_v2); insightface, mediapipe and others load on demand (#269).
* Added ComfyUI EasyCache and LazyCache in Settings > Optimizations, with API fields and infotext, `Off` by default (#449).
* `<lora:...>` takes `schedule=`, `start`, `end` and `mask` for per-step LoRA scheduling and spatial masking through ComfyUI hooks (#199).
* `<lora:...>` takes loractl (`0@0,1@1`, `te=`, `unet=`, `hr=`, `hrte=`, `hrunet=`) and Forge Neo (`[0@0,1@1]`) step schedules, alias `<loractl:...>`.
* LoRA step schedules are written as `Lora schedule` in infotext; hooked LoRAs now apply in `nativo` sampling modes.
* With dynamic VRAM, reused classic UNet delegates for hooked LoRAs restore any leftover hook weights and release cleanly on unload.
* With dynamic VRAM, text encoders with LoRA patches round cold casts to the VBAR dtype so outputs no longer depend on prior generations.
* Unloading specific checkpoints now runs full teardown, cached checkpoints keep external VAE state without asserting, and checkpoints without an embedded VAE accept external VAEs cleanly.
* Spandrel upscalers stay cached on CPU (`maxsize=2`), read `prefer_fp16_upscalers` dynamically, and offload back to CPU immediately after upscaling.
* Cached upscalers load and offload outside `torch.inference_mode` so reusing a Hires fix upscaler in Extras no longer hits version-counter errors.
* Face restoration models now offload back to CPU by default after processing (and on checkpoint unload) without lazy-loading unused helpers or leaving inference tensors.
* Optional `composite_tiles_on_gpu` setting (off by default) to composite upscaler tiles with feathered overlap blending on the GPU before CPU conversion.
* Hypernetwork activation now skips loading unused weights into VRAM and logs a one-time notice instead.
* Fixed conditioning cache reset length, Karras/Polyexponential scheduler imports, SMEA RNG hijack, refiner compile/hook lifecycle, and meta/offloaded embedding init.
* Fixed Gradio 4 Send to tab switching, Copy image sequencing, Extra Options loading, hidden txt2media/img2img tab wiring, and txt2img upscale default selection.
* Fixed Gradio 4 aspect-ratio overlay number inputs, id-based tab switching, keyboard shortcut and mobile null-guards, and obsolete CSS rules.
* Fixed soft-inpainting overlay mask list crash, ScuNET PSNR downloads, SwinIR compile cache and CPU offload, Fooocus inpaint batch/unpatch switching, and MultiDiffusion 1-channel T2IAdapter.
* Fixed legacy preprocessor resolution sliders, recolor intensity mode, LoRA/ControlNet attribute guards, NeverOOM log typo, and CFG modifier collision warnings.
* Fixed webui.sh/bat launcher scripts, macOS/ROCm/NPU torch defaults, launch_utils version check and Python 3.13 CFLAGS, torch/xformers version floors, and requirements.txt.
* Fixed comfy_sync nofam-regex AST parsing, cross-platform role_oracle RAM check, test_extras endpoints, GitHub Actions CI workflows, and README/docs.
* ODE samplers now advance the step progress bar and show live previews (#409).
* Added OFTv2 and legacy OFT diag LoRA support and fixed BOFT Conv2d patching (#219).
* Qwen-Image gets the `qwen_edit`, `qwen_edit_plus` and `style_ref` recipes for reference image editing (#430).
* `OPENCLIP_PACKAGE` now defaults to `open-clip-torch==2.30.0` from PyPI (#324).
* Added `/controlnet/render_openpose_json` to render OpenPose human and animal JSON to PNG (#439).
* Union ControlNet inpainting zeros masked pixels and picks the `repaint` type automatically with `Unknown` (#257).
* Added ComfyUI Perp-Neg recipes and the `AND_PERP` prompt syntax (#327).
* SDXL can load separate `clip_l` and `clip_g` text encoders (`TE: A + TE: B`), saved to and restored from infotext (#455).
* Negative prompts support `AND` composition with weighted subprompts (#161).
* In-memory merged models stay loaded until the checkpoint changes or a refiner swaps (#270).
* Added the `reload_checkpoint_only_when_changed` setting and `--only-reload-changed-checkpoint` flag to skip redundant reloads (#385).
* IP-Adapter fixes for `target_blocks`, legacy CLIP vision outputs, legacy FaceID inputs and InsightFace error messages (#386, #321).
* ControlNet cycles batch tensors when scripts raise `n_iter` after preprocessing (#392).
* ControlNet `external_code` exposes `find_cn_script`, `get_all_units_from` and related unit helpers (#106).
* Infotext with Save comments keeps applied styles, multi-batch prompts and script prompt edits (#474).
* Random Resolution keeps custom text, accepts `;`, newline and `x` separators, defaults to `[512, 1536]` and warns when no entry fits (#313).
* Kohya HRFix Integrated restores all its settings from pasted infotext (#488).
* Switching to a refiner re-applies scripts such as Advanced Model Sampling, ControlNet and IP-Adapter, which changes refiner outputs (#335).
* Seeds stay deterministic with `randn_source` `NV` on Brownian tree samplers (#350).
* Reference ControlNet preprocessors handle CFG++ and others that disable the CFG=1 optimization (#120).
* Fooocus inpaint patches now work with Dynamic VRAM (#293).
* `reflective_padding_vae_sd` applies reflect padding to the VAE and restores it when disabled (#422).
* `--skip-load-model-at-start` is honored at startup (#181).
* `/sdapi/v1/reload-checkpoint` reloads the checkpoint weights onto the device (#489).
* Leaked model entries are dropped after one warning instead of forcing garbage collection on every generation (#458).
* LoRAs with no matching keys are skipped and listed in `No effect on this family`; LoRA cards show and search their trained family.
* A LoRA not found is skipped with `Networks not found: <names>` instead of failing the request.
* API settings that fail to apply, such as a checkpoint that does not load, now return the error.
* `override_settings` applies `sd_text_encoder`, `sd_vae`, `sd_audio_vae` and `sd_latent_upscaler` before the checkpoint loads; unknown names return 422.
* With "List diffusion models as checkpoints" on, the Checkpoints page shows previews and folder buttons for diffusion model folders (#502).
* Fixed quantized (int8 convrot) text encoders failing with `Cannot swap t1` when dynamic VRAM is off (#503).
* With several checkpoints loaded, switching back reloads one whose `sd_unet_dtype` or text encoder setting changed and applies the VAE setting again (#504).
* `models/upscale_models` loads any upscaler spandrel detects, tiling in Settings > Upscaling; CodeFormer and SRFormer load again; mismatched architectures warn.
* `/sdapi/v1/extensions` lists git-installed extensions again instead of failing with 500.
* Images with real transparency, such as NovelAI V5 backgrounds, stay transparent when saved with stealth infotext.
* `--skip-load-model-at-start` works with the UI: the first generation loads the checkpoint.
* torch.compile: extensions can request eager mode through `transformer_options["eager_reason"]`, recorded in infotext.
* Hires fix on native families sets `p.is_hr_pass` during the hires pass so extensions can tell the passes apart.
* A native checkpoint without a text encoder inside, such as Stable Audio Open, loads its family's (`t5-base`) on Automatic instead of the first file listed, and an explicit one that does not fit gives a notice.
* Zero-strength UNet LoRAs (`:0` or `unet=0`) no longer register patches on `unet.patches`, keeping quantized NVFP4 outputs bit-identical to unpatched runs while preserving TE-only patching.
* Third-party script notices in `modules_forge/feature_gate.py` are now scoped per extension and model family so verified extensions no longer warn on Anima, MOSS-Image and Krea2.
* Removed dead legacy modules (`sd_hijack_optimizations`, `sub_quadratic_attention`, `xlmr*`, `sd_hijack_{open_clip,unet,xlmr}`, `{mac,npu,xpu}_specific`, `uni_pc/sampler.py`, `sd_samplers_compvis.py`), PEP-420 shadowed annotator copies, unused vendored/root/template files, and dead helper functions.
* Fixed duplicate `DAT_tile` and `dpm_solver_group` (`other_advanced_samplers_group`) keys in Settings and `--force-enable-xformers` guard in `modules/import_hook.py`.

### UI:
* Renamed the checkpoint selector label from "Stable Diffusion checkpoint" to "Diffusion checkpoint".
* Fixed Extra Networks search, sort, refresh controls and tree folder filtering disappearing after adding the Video and Audio tabs (#506).
* LoRA scanning no longer keeps embedded `ssmd_cover_images` in memory or `cache.json`, and Extra Networks refresh keeps sort/filter (#135).
* Added a `Process order` selector to the img2img `Batch` tab (`img2img_batch_process_order`): name, modified or creation time (#300).
* Added `img2img_scale_round_to_16` setting to round `Resize by` dimensions to multiples of 16 (#179).
* Hiding `Settings` or `Checkpoint Merger` through `hidden_tabs` no longer breaks tab switching and galleries (#301).
* Send to img2img copies image dimensions reliably, expands the sliders for images over 2048 px, and Send to buttons switch tabs after taking the gallery image (#208).
* Repeated txt2img gallery upscale now scales cumulatively and keeps unsaved batch thumbnails (#141, #485).
* `Alt+Left/Right` prompt moves respect delimiters, line breaks, `BREAK`/`AND` and balanced brackets (#337).
* Added `Always show all embeddings on the Textual Inversion page` (`textual_inversion_show_all`) setting (#230).
* LoRA Edit Metadata keeps the saved `Stable Diffusion version`, matches casing like `ponyXL` and adds `Pony7` (#424).
* FreeU Integrated adds `Start step`/`End step` sliders, X/Y/Z plot axes and infotext restore (#362).
* X/Y/Z plot adds native family axes (`Shift`, `Variant`, `Mu by resolution`, `Text Encoder`, `UNet dtype`, `Attention kernel`) with `family_controls` override protection, plus `(AMS)` Advanced Model Sampling axes.
* The ControlNet Control Type filter sets `union_control_type` on Union units and keeps union models listed and selected when the type changes (#142, #257).
* The UI runs on Gradio 4.40.0 with pydantic 2, the same versions as Forge Neo: install into a new venv (see `docs/advanced_install.md`).
* The layout stays that of Gradio 3 with the same element ids, apart from the canvases, and sliders, margins and a few details are drawn by Gradio 4.
* The API on pydantic 2: decimals for integer fields, numbers for text fields and `alwayson_scripts: []` get a 422, and errors use pydantic 2 messages.
* The API accepts `width: "64.0"`, and `fps`, `duration` and `video_upscale_by` from an `infotext` come back in `parameters` as numbers.
* `/sdapi/v1/options` swaps the `canvas_*` options for the new canvas and `SPANDREL_tile` settings, and `cmd-flags` lists the new flags.
* A compatibility layer keeps Gradio 3 code of the webui and extensions working on Gradio 4 (`source`, `_js`, `gr.Box`, `update()`), from Forge Neo and Forge.
* No stray `modules/ui_components.pyi` file is left in the install folder anymore.
* Gradio 4 fixes for the UI components, settings hints and the img2img Resize by preview without a scale (from dev-gradio4 by Shinon).
* The webui's own JavaScript and CSS load with `--data-dir` outside the install folder.
* txt2img and img2img from the UI give the same pixels and infotext as the API, and an empty Override settings means no override (from dev-gradio4 by Shinon).
* Output galleries show no upload area, and save, zip, send to, the folder button and the image viewer use the selected image (from dev-gradio4 by Shinon).
* Extras and PNG info match the API and Gradio 3, and Send to fills every field the infotext has, leaving the others as they are (from dev-gradio4 by Shinon).
* Extra networks cards, tree view, search, metadata editor and Save/Replace preview work on Gradio 4, and an empty gallery gives a message (from dev-gradio4 by Shinon).
* Settings Apply, quicksettings, Defaults, Reload UI, Extensions Backup/Restore and Checkpoint Merger errors work as on Gradio 3.
* Dropdowns whose list changes at runtime (checkpoint, VAE, sampler, styles, ControlNet models and more) keep values not in their list.
* Sketch, Inpaint and Inpaint sketch use ForgeCanvas (ported from Forge Neo and Forge) with its own upload, paste, zoom, pan, undo/redo and brush controls.
* Generate after removing a canvas picture stops with the same error as the img2img tab without a picture.
* Inpaint, sketch and inpaint sketch give the same pixels as the API and the Gradio 3 editors, and img2img scripts get their arguments as from the API.
* `img2img` and `img2img_function` take a strokes layer after each canvas image and drop `inpaint_color_sketch_orig`: positional callers need the new order.
* A Forge Canvas settings page and an optional high contrast inpaint brush are added, and `canvas-zoom-and-pan` with its Canvas Hotkeys settings is removed.
* ControlNet units use ForgeCanvas for the input image, preview and mask with the same element ids, also for Photopea and OpenPose (ported from Forge Neo).
* ControlNet units from the UI match the API and Gradio 3, and the unit tool buttons, presets and preprocessor sliders work on Gradio 4.
* The ControlNet webcam buttons are removed: Gradio 4 has no webcam source for them.
* Family accordions and Model parts behave as on Gradio 3, and the video/audio outputs show only when a generation has video or audio.
* Built-in extensions keep their API and their Gradio 3 behavior on Gradio 4.
* The SVD and Z123 tabs (Stable Video Diffusion and Stable Zero123) are removed, as in Forge Neo, and stay in the main-pre-newbackend branch.
* The txt2img tab is shown as txt2media, since it also makes video and audio, and its ids, the API and saved tab settings keep working.
* New hidden `--dump-mask <dir>` and `--dump-controlnet <dir>` options save the img2img and ControlNet inputs and masks as PNG.
* Added `tools/ui_inventory.py` to list and `--diff` the UI components of a running server or a saved `/config`.
* UI and API generations share one queue as on Gradio 3, Interrupt and Skip only cut the running task, and Restore progress works.
* `--no-gradio-queue` has no effect on Gradio 4 and says so, and the queue is set up with 64 concurrent jobs per event so queued tasks show in `/internal/progress`.
* Checkpoint, Text Encoder and VAE quicksettings show the progress overlay again, so a second pick waits instead of flipping checkpoints.
* `--gradio-auth` and `--gradio-auth-path` ask for a login on Gradio 4 (the API stays open, use `--api-auth`), and Add user name to infotext uses the logged-in user.
* `--subpath sd` serves the UI and the API under `/sd`, also without a reverse proxy.
* The progress bar, live preview, tooltips, bracket checker, mobile layout and login form work on Gradio 4 as on Gradio 3.
* New Video and Audio tabs after img2img (ids `video` and `audio`) generate with the loaded video or audio model and refuse a model of another kind with a message.
* MiniMax H3 and LTX 2.5 (video with audio) run in the Video tab, the Video and Audio accordions of txt2media and img2img stay as they were.
* The Video and Audio tabs have runners of their own: ControlNet and Dynamic Prompts show in Video, Dynamic Prompts in Audio, and scripts opt in with `media_tabs`.
* The Video tab takes the first and last frame as files, which reach the model as bytes like in the API, and its Upscale by goes from 1 to 8 as `video_upscale_by`.
* The Audio tab sets the BPM, time signature, key and scale, language and audio codes of ACE-Step 1.5 (`recipes.ace15_encode` in the API), pasted back from the infotext.
* The Video and Audio tabs show the video or audio of their own generation, and paste, styles, Extra Networks, Generate forever and Restore progress work in them.
* Paste, Send to and the generation info follow the tabs by id, so they keep working with hidden, reordered or renamed tabs.
* The Video and Audio tabs decide by script class before making an instance: a script not marked for them gets none, and Dynamic Prompts shows there as a copy of its txt2img instance, so its callbacks, prompt file and wildcards stay as with txt2img and img2img alone.
* The Video and Audio tabs fill their Extra Networks cards when one of their pages is first opened, so a page load carries only the cards of txt2media and img2img.
* The ControlNet units of the Video tab refresh their model list and Control Mode when the checkpoint changes, as in txt2media.
* The Video and Audio tabs check the kind and set the family fields of the checkpoint they run with, also when an override (a pasted Model hash) changes it or no model is loaded yet (`--skip-load-model-at-start`).
* The Video tab refuses a family or variant that takes reference images (MiniMax H3 ref2va, Wan S2V, HuMo, Animate, SCAIL, Wan 2.2 Fun Control), which it has no slots for, and points to txt2media.
* A Variant of another family in a Video or Audio tab (pasted from an infotext) is refused with the message of the API instead of being dropped.
* The player of the Video and Audio tabs shows the video or audio of the item selected in the gallery, so every item of a batch plays there.
* A Video or Audio tab hidden in Settings is not built, so txt2media and img2img keep refreshing their family controls and the page carries nothing of it.
* The Video and Audio tabs have their own model selector filtered by kind, synced with quicksettings and showing a banner when the loaded model is for another tab.
* Outputs of the Video and Audio tabs stay isolated from global `media.latest`, include the multi-file download list, and save media cleanly to `outdir_save`.
* The Video tab adds a Mode selector (Text, Image, First & last frame, unlimited References, Control, Camera, Voice, and Animate), raw binary file inputs with previews, and generic recipe controls with infotext paste.
* The Audio tab adds generic recipe accordions (`sa_conditioning`, `ace_encode`, `ace_tonemap`, `minimax_music_encode`, `yue2_encode`) with optional/required toggles, shared label isolation, and full infotext round-trip while keeping ACE-Step 1.5 musical controls intact.
* Fixed Audio tab pruning in `family_controls._prune_unrendered`, `/sdapi/v1/options` checkpoint option ordering in `Api.set_config`, and incompatible `sd_vae` setting fallback on NativeModel checkpoints.
* Extended `family_ui.latent_input()` to detect 1D audio and 3D video VAE safetensors headers so incompatible `sd_vae` settings fall back safely on classical SD1.5/SDXL checkpoints.
* Skipped `before_component`/`after_component` callbacks in `modules/gradio_extensions.py` for `render=False` shadow instances created outside `gr.Blocks` during runtime `gr.update()` calls.
* Updated `README.md` and `docs/model_families.md` for the Video and Audio tabs, modes, and recipe accordions.
* Added reForge v2.0.0 release metadata (`forge_version.release`, footer link, and sysinfo `Release`) while preserving `f1`/`1.10.1` extension compatibility.
* Added user-defined model and sampling presets (`presets.json`) with quick-apply bar and a Presets manager tab.
* Fixed prompt token counting (`sd_hijack.get_prompt_lengths`) for ComfyUI/audio tokenizers that include scalar or dict metadata (`MiniMax Music 3`, `YuE2`, `ACE-Step 1.5`).
* Improved row spacing and button alignment in the Presets editor tab (`style.css`, `presets_editor.py`).
* Added WebP showcase and example galleries to `README.md` (`docs/showcase/`, `docs/examples/`).
* Added per-tab extension opt-in for `Video` and `Audio` tabs (`More extensions (opt-in)` panel and `media_tab_extra_scripts_video` / `media_tab_extra_scripts_audio` options).
* Added Send to (`img2img`, `inpaint`, `extras`) buttons under the Video tab gallery so generated still frames or video previews can be sent straight to image workflows.
* Video tab `Frames` input now keeps `minimum=1` so families with frame offset > 1 (such as MiniMax H3) can generate 1-frame still images from the UI.

## reForge: sampling host, schedule linker, recipes and torch.compile

A1111 samplers run inside ComfyUI's sampler and `--torch-compile` works on reforge_comfy, default SD1, SD2 and SDXL keep images, seeds and infotexts unless noted.

### Sampling host:
* A1111 samplers (k-diffusion, overlay, Alter, DDIM, PLMS, UniPC) now run inside ComfyUI's sampler, images, seeds and infotexts unchanged.
* Removed the `sd_sampling` setting ("ldm patched (Comfy)" mode, old configs warn at startup): SDE samplers and DPM++ 2M differ from that mode, DPM2 and DPM fast work.
* Samplers outside the A1111 loop no longer use the last A1111 generation's noise generator, so their noise changes.
* Overlay samplers get their settings as arguments instead of reading `shared.opts`, no change in the WebUI.
* The native mode (ComfyUI batch noise, integer seed, stages) has no UI yet, two stages on one model are not bit exact with one stage, as in ComfyUI.

### Checkpoints:
* Re-activating a loaded checkpoint now unloads extras beyond "Maximum number of checkpoints loaded at the same time" (e.g. after a refiner).
* A torn-down checkpoint is released immediately, with the sampler's references to it, instead of at garbage collection.

### Schedule linker:
* The Zero Terminal SNR rescale is always computed in fp32 on CPU, also in the first generation after loading a checkpoint, no image changes.
* The SD1/SD2 A1111 schedule table is always built on the sampling device, some images with the Automatic scheduler change (worst about 21 dB).
* Code reading `unet.model.model_sampling` misses the Zero Terminal SNR rescale on the first ztsnr generation, use `unet.get_model_object('model_sampling')`.
* Samplers no longer move the model's `alphas_cumprod` between devices.
* After a Zero Terminal SNR generation, SD1/SD2 without it give the same image with the Alter samplers (SA-Solver included) as on a fresh load.
* Non-discrete advanced model sampling with Sigmas_merge and the Alter samplers no longer depends on load state or the previous generation.
* SD1/SD2 refiners with DDIM, PLMS or UniPC no longer need a previous base run with a timestep sampler (failed on GPU before).
* An extension writing the model's `model_sampling` in place logs a warning with Zero Terminal SNR (once per change) and generation continues.
* img2img and inpaint with ztsnr keep the table without the Zero Terminal SNR override, NoobAI rescales once, `sigma_max` anchoring warns with an opt-in setting.
* APG, LatentModifier and DynThres still assume timesteps from 0 to 999.

### Recipes (extensions derived from ComfyUI nodes):
* Advanced model sampling follows the ComfyUI node: LCM Zero SNR matches, discrete uses one table in hires too (Alter in fp64), SD3 flow, EDM, Continuous V images change.
* Advanced model sampling Discrete on a zsnr checkpoint (NoobAI) applies Zero SNR once when checked and builds without zsnr when unchecked, as in ComfyUI.
* Removed `reForge-advanced_model_sampling_backported` (covered by `reForge-advanced_model_sampling`), Lotus dropped from advanced model sampling.
* RescaleCFG runs after advanced model sampling and takes the flow branch on flow models (images change), UI and infotext list advanced model sampling first.
* RescaleCFG, Mahiro, FreeU, HyperTile, SAG, Kohya downscale, ToMe and PhotoMaker run the pinned ComfyUI node code.
* `ldm_patched.contrib.nodes_*` keeps the node classes but no longer re-exports their imports (`torch`, `math`, `einsum` and similar).
* PhotoMaker builds its ID encoder again (failed with `KeyError: 'model_type'`) and its conditioning reaches the UNet.
* MultiDiffusion no longer leaves its options on the shared model.

### Hooks and ControlNet readers:
* The `UnetPatcher` hooks for `alphas_cumprod`, block, block inner and ControlNet conditioning modifiers and the ControlNet model function wrapper act again.
* reference_adain, reference_adain+attn, tile_colorfix and tile_colorfix+sharp now take effect, reference_only uses per-image indices with batch larger than 1.
* InstantID acts with its ControlNet, and next to a Control-LoRA runs without the face embeddings instead of failing.
* ControlNet reads advanced weights again, applies the A1111 inpaint mask to units without an image, canny/MLSD use soft projection in hires.
* Unlike Forge, unit conditioning modifiers skip earlier networks of the chain, list-form `advanced_weighting` (IP-Adapter) has no effect on ControlNet.
* All ControlNet kinds ComfyUI recognizes (cldm, diffusers, Control-LoRA, T2I adapter, Stable Cascade, DiT) load through its loader.
* Known limitation: SpotDiffusion still fails with a 500 on `store.sigmas`.

### Ports from main:
* "Prefer Prompt" and "Prefer ControlNet" work again from the UI and the API (#500).
* With the A1111 inpaint mask and a unit without its own image, each iteration uses its own mask rows, batch count 3+ no longer fails (#500).
* Union ControlNets (xinsir) in diffusers format load with their union layers (#499).
* With "Prefer to load Upscaler in half precision", DAT/HAT models that fail in bf16 switch to fp32 once with a warning (#498).
* Preprocessors with their own model (`normalbae`, `inpaint_only+lama`) no longer fail with a `TypeError` about `current_device` on first use (#501).
* DPM2 always runs the A1111 code, so the DPM2 fix is not needed, and the ControlNet readers above cover the `ldm_patched` side (#498, #500).

### torch.compile:
* `--torch-compile` works again: applying, changing or removing a LoRA does not recompile, and hires does not recompile for each size.
* `--torch-compile-mode` and inductor flags are passed as inductor options; CUDA graphs need `--torch-compile-cudagraphs` and are never used with sage attention.
* The recompile limit is 64 per frame, and the inductor cache lives in `cache/inductor` in the data dir unless `TORCHINDUCTOR_CACHE_DIR` is set.
* The model runs uncompiled, with a warning, with block modifiers (reference, tile_colorfix), lowvram partial loading, weight wrapper patches or W4A8 weights.
* Sage attention runs as a custom op under `--torch-compile`, so it does not break the graph.
* Per-step `transformer_options` keys no longer cause recompiles; SAG and IP-Adapter keep the cond/uncond order of the first compilation.
* Latent height, width, frames and audio length are dynamic per family layout; a model that specializes one (Wan frames) recompiles instead of failing.
* `--torch-compile-static` uses static shapes (log ends `, static shapes`): 2-3 % faster on MiniMax H3/Anima, recompiles per resolution, batch, unpadded prompt length.
* Anima compiles once per latent shape (about 1 minute cold) with no graph breaks; images are close to but not bit-identical to eager, and LoRA applies as in eager.
* `--torch-compile` compiles every family loaded by roles; unverified ones log a notice asking for reports (`torch_compile_unverified_families` removed).
* A compile window counts as verified when compile stays as close to eager as an eager control that only swaps the attention kernel.
* Compile windows verified for Anima, MiniMax H3, LTX 2.5, Krea2 and MOSS-Image (close to, not bit-identical to eager); MiniMax H3 Image has none yet.
* The Flux.2 Klein compile window is not verified (5 to 10 dB further from eager than a kernel change, GGUF the most); it still compiles with the notice.
* Warm compile speed against eager with `default`: LTX 2.5 +55 to +67 %, Anima about +10 %, MiniMax H3 +3 %, Krea2 about +11 %, SDXL about 2 %.
* A new graph compiles cold in about 15 to 45 s (SDXL 10 s with the inductor cache); each new shape or model change compiles the first time it runs.
* Known limitation: quantized checkpoints (nvfp4, fp8 scaled, int8) recompile every time they are loaded again; bf16 checkpoints reuse their graph.
* Dynamic shapes change results once when a second shape recompiles, then stay reproducible; `--torch-compile-static` is reproducible from the first generation.
* `max-autotune-no-cudagraphs` is not faster than `default` on any family and moves further from eager in some cases; `default` is the recommended mode.
* Known limitation: Krea2 and Flux.2 Klein fail with `--use-flash-attention` plus `--torch-compile`; use PyTorch attention (the default) or xformers.
* Fixed compiled families failing every generation with `Inference tensors do not track version counter` (seen on Anima).
* Fixed `Cannot set version_counter for inference tensor` when a compiled model with quantized weights is unloaded or offloaded during a generation.
* Sage attention (`--use-sage-attention`, `--use-sage-attention3`) applies to the diffusion model of every family.
* With `--torch-compile-cudagraphs` and no sage, CUDA graphs are on in every inductor mode; no family loaded by roles was measured with them.
* Known limitation: a checkpoint loaded mid-generation (refiner, hires checkpoint) or MultiDiffusion with a ControlNet VAE can recompile once per weight state.
* Known limitation: HyperTile, SAG and FreeU recompile under compile (HyperTile also breaks the graph), below the recompile limit; IP-Adapter not measured.
* `max-autotune` with `--torch-compile-cudagraphs` (no sage) is verified on GPU: about 5 minutes per shape with an empty cache, under 30 s warm.
* PyTorch attention, xformers (as fast as PyTorch), sage attention 2 and 3 and FlashAttention 2 compile; `--use-flash-attention` means FlashAttention 2.
* `--attention-split` and `--attention-quad` are not supported under compile: the model runs uncompiled and logs a warning once.
* `--use-sage-attention3` uses SageAttention 3 (Blackwell); layers it cannot take use PyTorch attention (all SD1.5, with errors); hires past 1024 tokens recompiles once.
* xformers is opt-in with `--xformers` (or `--force-enable-xformers`) as in A1111; xformers 0.0.36+ (`mslk`) is detected, and the VAE keeps PyTorch attention.

### For extension authors:
* `k_diff/k_diffusion/external.py` is removed (A1111 denoiser classes moved to `modules_forge/sampling_link.py`); `k_diffusion` keeps only `sampling` and `utils`.
* `UnetPatcher.compile_model` and the dead `forge_sample` are removed.
* Every step, the wrappers and callbacks of the current UNet are merged into `transformer_options`.
* In DDIM, PLMS and UniPC, `transformer_options["sample_sigmas"]` carries integer timesteps, not sigmas.
* Overlay samplers and reForge schedulers take settings as kwargs with no `shared.opts` fallback, so calls without them can fail; see `sampler_kwargs`/`scheduler_kwargs`.

## reForge: reforge_comfy backend

The backend moves from the `ldm_patched` fork to `comfy/`, a verbatim copy of ComfyUI 026ed501, the A1111 samplers and the 36 overlay samplers keep their code.

### Behavior changes:
* Conds carry a stable `uuid` during a generation, and ControlNet with a refiner no longer stays attached after sampling, also after an error.
* Installs `transformers` 4.57.6, `huggingface_hub` 0.36.2, `comfy-kitchen` and `comfy-aimdo`, extensions that pin an older `transformers` may conflict.
* Pinned memory, async weight offload and dynamic VRAM follow the ComfyUI defaults, `--pin-shared-memory` does nothing.
* `--cuda-stream`, `--always-normal-vram`, `--disable-ipex-hijack`, `--nightly-builds` and `--directml` print a warning and do nothing.
* `--fast` alone enables fp16_accumulation, fp8_matrix_mult and cublas_ops (not autotune), `--allow-fp16-accumulation` means `--fast fp16_accumulation`.
* `--use-sage-attention3` selects SageAttention 3 for the UNet.
* `--torch-compile` compiles on the new backend.
* The `[LORA] Loaded ...` log line is gone.
* The unused `extra_weight_calculators['fooocus']` is removed.
* `safer_set_attr` is removed, errors in `set_attr` are now raised.
* `import ldm_patched.*` works via an alias that warns once, parts the new backend does not have fail to import.
* `ldm_patched.pfn`, `contrib.external`, `modules.args_parser`, `modules.checkpoint_pickle` and `_ATTN_PRECISION` no longer import.
* A foreign `comfy` package on `sys.path` stops startup with a message.
* `ModelPatcher.clone` shares the objects inside `transformer_options` with its clones, two IP-Adapter units still give the same result.
* A checkpoint without a detectable UNet, or without CLIP and no separate text encoder, fails with a readable error.
* "Comfy" samplers and non-overlay ones now run ComfyUI's code, images for a seed can change (the noise still comes from the WebUI seed).
* The non-overlay ones are lms, dpm_2, dpmpp_2m, dpm_fast, dpm_adaptive, ddpm, er_sde, res_multistep*, sa_solver*, seeds_2/3, gradient_estimation*, exp_heun_2_x0*.
* Weighted `AND` (`edit_strength`) is no longer bit exact, and changes to `args["input"]` made by a pre-CFG function are no longer propagated.
* With the CFG hooks, `post_cfg` functions get `cond_denoised` extrapolated by the `AND` weights, not the weighted average (only the builtin Mahiro reads it).
* `--use-sage-attention` applies only to the UNet: IP-Adapter, reference, SAG and extensions calling `optimized_attention` directly use PyTorch attention.
* `SDXL_flux2` diffusers checkpoints are no longer detected, and its latent scale and shift leave the VAE, so `vae.encode` alone returns unscaled latents.
* The text encoder selector also lists standalone CLIP files, a text encoder from another model family fails with a readable error.
* "FP8 weight" and "Cache FP16 weight for LoRA" become "Diffusion model dtype" (Automatic, fp16, bf16, fp8_e4m3fn, fp8_e5m2).
* Old infotexts with "FP8 weight" are ignored, new ones write "Weights format".
* A checkpoint with an unknown quantization format fails with a readable error.
* A LoRA on fp8 weights with partial offload now runs dequantized.
* Zero terminal SNR with the advanced model sampling script in Flux mode no longer fails.
* `--use-ipex` installs the PyTorch XPU build (torch 2.15.0+xpu) and runs on Intel GPUs through the native XPU support, not yet tested on Intel hardware.
* With a CUDA 12.6 torch (GPUs older than Turing), comfy-kitchen warns at startup that its kernels need CUDA 13.0 and runs in eager mode.
* Python 3.15 is not supported: Gradio 4.40.0 blocks it.


## 1.10.1

### Bug Fixes:
* fix image upscale on cpu ([#16275](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16275))


## 1.10.0

### Features:
* A lot of performance improvements (see below in Performance section)
* Stable Diffusion 3 support ([#16030](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16030), [#16164](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16164), [#16212](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16212))
  * Recommended Euler sampler; DDIM and other timestamp samplers currently not supported
  * T5 text model is disabled by default, enable it in settings
* New schedulers:
  * Align Your Steps ([#15751](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15751))
  * KL Optimal ([#15608](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15608))
  * Normal ([#16149](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16149))
  * DDIM ([#16149](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16149))
  * Simple ([#16142](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16142))
  * Beta ([#16235](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16235))
* New sampler: DDIM CFG++ ([#16035](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16035))

### Minor:
* Option to skip CFG on early steps ([#15607](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15607))
* Add --models-dir option ([#15742](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15742))
* Allow mobile users to open context menu by using two fingers press ([#15682](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15682))
* Infotext: add Lora name as TI hashes for bundled Textual Inversion ([#15679](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15679))
* Check model's hash after downloading it to prevent corruped downloads ([#15602](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15602))
* More extension tag filtering options ([#15627](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15627))
* When saving AVIF, use JPEG's quality setting ([#15610](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15610))
* Add filename pattern: `[basename]` ([#15978](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15978))
* Add option to enable clip skip for clip L on SDXL ([#15992](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15992))
* Option to prevent screen sleep during generation ([#16001](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16001))
* ToggleLivePriview button in image viewer ([#16065](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16065))
* Remove ui flashing on reloading and fast scrollong ([#16153](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16153))
* option to disable save button log.csv ([#16242](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16242))

### Extensions and API:
* Add process_before_every_sampling hook ([#15984](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15984))
* Return HTTP 400 instead of 404 on invalid sampler error ([#16140](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16140))

### Performance:
* [Performance 1/6] use_checkpoint = False ([#15803](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15803))
* [Performance 2/6] Replace einops.rearrange with torch native ops ([#15804](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15804))
* [Performance 4/6] Precompute is_sdxl_inpaint flag ([#15806](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15806))
* [Performance 5/6] Prevent unnecessary extra networks bias backup ([#15816](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15816))
* [Performance 6/6] Add --precision half option to avoid casting during inference ([#15820](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15820))
* [Performance] LDM optimization patches ([#15824](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15824))
* [Performance] Keep sigmas on CPU ([#15823](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15823))
* Check for nans in unet only once, after all steps have been completed
* Added pption to run torch profiler for image generation

### Bug Fixes:
* Fix for grids without comprehensive infotexts ([#15958](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15958))
* feat: lora partial update precede full update ([#15943](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15943))
* Fix bug where file extension had an extra '.' under some circumstances ([#15893](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15893))
* Fix corrupt model initial load loop ([#15600](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15600))
* Allow old sampler names in API ([#15656](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15656))
* more old sampler scheduler compatibility ([#15681](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15681))
* Fix Hypertile xyz ([#15831](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15831))
* XYZ CSV skipinitialspace ([#15832](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15832))
* fix soft inpainting on mps and xpu, torch_utils.float64 ([#15815](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15815))
* fix extention update when not on main branch ([#15797](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15797))
* update pickle safe filenames
* use relative path for webui-assets css ([#15757](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15757))
* When creating a virtual environment, upgrade pip in webui.bat/webui.sh ([#15750](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15750))
* Fix AttributeError ([#15738](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15738))
* use script_path for webui root in launch_utils ([#15705](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15705))
* fix extra batch mode P Transparency ([#15664](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15664))
* use gradio theme colors in css ([#15680](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15680))
* Fix dragging text within prompt input ([#15657](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15657))
* Add correct mimetype for .mjs files ([#15654](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15654))
* QOL Items - handle metadata issues more cleanly for SD models, Loras and embeddings ([#15632](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15632))
* replace wsl-open with wslpath and explorer.exe ([#15968](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15968))
* Fix SDXL Inpaint ([#15976](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15976))
* multi size grid ([#15988](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15988))
* fix Replace preview ([#16118](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16118))
* Possible fix of wrong scale in weight decomposition ([#16151](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16151))
* Ensure use of python from venv on Mac and Linux ([#16116](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16116))
* Prioritize python3.10 over python3 if both are available on Linux and Mac (with fallback) ([#16092](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16092))
* stoping generation extras ([#16085](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16085))
* Fix SD2 loading ([#16078](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16078), [#16079](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16079))
* fix infotext Lora hashes for hires fix different lora ([#16062](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16062))
* Fix sampler scheduler autocorrection warning ([#16054](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16054))
* fix ui flashing on reloading and fast scrollong ([#16153](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16153))
* fix upscale logic ([#16239](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16239))
* [bug] do not break progressbar on non-job actions (add wrap_gradio_call_no_job) ([#16202](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16202))
* fix OSError: cannot write mode P as JPEG ([#16194](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16194))

### Other:
* fix changelog #15883 -> #15882 ([#15907](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15907))
* ReloadUI backgroundColor --background-fill-primary ([#15864](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15864))
* Use different torch versions for Intel and ARM Macs ([#15851](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15851))
* XYZ override rework ([#15836](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15836))
* scroll extensions table on overflow ([#15830](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15830))
* img2img batch upload method ([#15817](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15817))
* chore: sync v1.8.0 packages according to changelog ([#15783](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15783))
* Add AVIF MIME type support to mimetype definitions ([#15739](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15739))
* Update imageviewer.js ([#15730](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15730))
* no-referrer ([#15641](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15641))
* .gitignore trace.json ([#15980](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15980))
* Bump spandrel to 0.3.4 ([#16144](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16144))
* Defunct --max-batch-count ([#16119](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16119))
* docs: update bug_report.yml ([#16102](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16102))
* Maintaining Project Compatibility for Python 3.9 Users Without Upgrade Requirements. ([#16088](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16088), [#16169](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16169), [#16192](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16192))
* Update torch for ARM Macs to 2.3.1 ([#16059](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16059))
* remove deprecated setting dont_fix_second_order_samplers_schedule ([#16061](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16061))
* chore: fix typos ([#16060](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16060))
* shlex.join launch args in console log ([#16170](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16170))
* activate venv .bat ([#16231](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16231))
* add ids to the resize tabs in img2img ([#16218](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16218))
* update installation guide linux ([#16178](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16178))
* Robust sysinfo ([#16173](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16173))
* do not send image size on paste inpaint ([#16180](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16180))
* Fix noisy DS_Store files for MacOS ([#16166](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/16166))


## 1.9.4

### Bug Fixes:
*  pin setuptools version to fix the startup error ([#15882](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15882)) 

## 1.9.3

### Bug Fixes:
*  fix get_crop_region_v2 ([#15594](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15594)) 

## 1.9.2

### Extensions and API:
* restore 1.8.0-style naming of scripts

## 1.9.1

### Minor:
* Add avif support ([#15582](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15582))
* Add filename patterns: `[sampler_scheduler]` and `[scheduler]` ([#15581](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15581))

### Extensions and API:
* undo adding scripts to sys.modules
* Add schedulers API endpoint ([#15577](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15577))
* Remove API upscaling factor limits ([#15560](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15560))

### Bug Fixes:
* Fix images do not match / Coordinate 'right' is less than 'left' ([#15534](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15534))
* fix: remove_callbacks_for_function should also remove from the ordered map ([#15533](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15533))
* fix x1 upscalers ([#15555](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15555))
* Fix cls.__module__ value in extension script ([#15532](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15532))
* fix typo in function call (eror -> error) ([#15531](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15531))

### Other:
* Hide 'No Image data blocks found.' message ([#15567](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15567))
* Allow webui.sh to be runnable from arbitrary directories containing a .git file ([#15561](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15561))
* Compatibility with Debian 11, Fedora 34+ and openSUSE 15.4+ ([#15544](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15544))
* numpy DeprecationWarning product -> prod ([#15547](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15547))
* get_crop_region_v2 ([#15583](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15583), [#15587](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15587))


## 1.9.0

### Features:
* Make refiner switchover based on model timesteps instead of sampling steps ([#14978](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14978))
* add an option to have old-style directory view instead of tree view; stylistic changes for extra network sorting/search controls
* add UI for reordering callbacks, support for specifying callback order in extension metadata ([#15205](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15205))
* Sgm uniform scheduler for SDXL-Lightning models ([#15325](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15325))
* Scheduler selection in main UI ([#15333](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15333), [#15361](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15361), [#15394](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15394))

### Minor:
* "open images directory" button now opens the actual dir ([#14947](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14947))
* Support inference with LyCORIS BOFT networks ([#14871](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14871), [#14973](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14973))
* make extra network card description plaintext by default, with an option to re-enable HTML as it was
* resize handle for extra networks ([#15041](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15041))
* cmd args: `--unix-filenames-sanitization` and `--filenames-max-length` ([#15031](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15031))
* show extra networks parameters in HTML table rather than raw JSON ([#15131](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15131))
* Add DoRA (weight-decompose) support for LoRA/LoHa/LoKr ([#15160](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15160), [#15283](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15283))
* Add '--no-prompt-history' cmd args for disable last generation prompt history ([#15189](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15189))
* update preview on Replace Preview ([#15201](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15201))
* only fetch updates for extensions' active git branches ([#15233](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15233))
* put upscale postprocessing UI into an accordion ([#15223](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15223))
* Support dragdrop for URLs to read infotext ([#15262](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15262))
* use diskcache library for caching ([#15287](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15287), [#15299](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15299))
* Allow PNG-RGBA for Extras Tab ([#15334](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15334))
* Support cover images embedded in safetensors metadata ([#15319](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15319))
* faster interrupt when using NN upscale ([#15380](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15380))
* Extras upscaler: an input field to limit maximul side length for the output image ([#15293](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15293), [#15415](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15415), [#15417](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15417), [#15425](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15425))
* add an option to hide postprocessing options in Extras tab

### Extensions and API:
* ResizeHandleRow - allow overriden column scale parametr ([#15004](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15004))
* call script_callbacks.ui_settings_callback earlier; fix extra-options-section built-in extension killing the ui if using a setting that doesn't exist
* make it possible to use zoom.js outside webui context ([#15286](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15286), [#15288](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15288))
* allow variants for extension name in metadata.ini ([#15290](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15290))
* make reloading UI scripts optional when doing Reload UI, and off by default
* put request: gr.Request at start of img2img function similar to txt2img
* open_folder as util ([#15442](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15442))
* make it possible to import extensions' script files as `import scripts.<filename>` ([#15423](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15423))

### Performance:
* performance optimization for extra networks HTML pages
* optimization for extra networks filtering
* optimization for extra networks sorting

### Bug Fixes:
* prevent escape button causing an interrupt when no generation has been made yet
* [bug] avoid doble upscaling in inpaint ([#14966](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14966))
* possible fix for reload button not appearing in some cases for extra networks.
* fix: the `split_threshold` parameter does not work when running Split oversized images ([#15006](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15006))
* Fix resize-handle visability for vertical layout (mobile) ([#15010](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15010))
* register_tmp_file also for mtime ([#15012](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15012))
* Protect alphas_cumprod during refiner switchover ([#14979](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14979))
* Fix EXIF orientation in API image loading ([#15062](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15062))
* Only override emphasis if actually used in prompt ([#15141](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15141))
* Fix emphasis infotext missing from `params.txt` ([#15142](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15142))
* fix extract_style_text_from_prompt #15132 ([#15135](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15135))
* Fix Soft Inpaint for AnimateDiff ([#15148](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15148))
* edit-attention: deselect surrounding whitespace ([#15178](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15178))
* chore: fix font not loaded ([#15183](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15183))
* use natural sort in extra networks when ordering by path
* Fix built-in lora system bugs caused by torch.nn.MultiheadAttention ([#15190](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15190))
* Avoid error from None in get_learned_conditioning ([#15191](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15191))
* Add entry to MassFileLister after writing metadata ([#15199](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15199))
* fix issue with Styles when Hires prompt is used ([#15269](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15269), [#15276](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15276))
* Strip comments from hires fix prompt ([#15263](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15263))
* Make imageviewer event listeners browser consistent ([#15261](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15261))
* Fix AttributeError in OFT when trying to get MultiheadAttention weight ([#15260](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15260))
* Add missing .mean() back ([#15239](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15239))
* fix "Restore progress" button ([#15221](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15221))
* fix ui-config for InputAccordion [custom_script_source] ([#15231](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15231))
* handle 0 wheel deltaY ([#15268](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15268))
* prevent alt menu for firefox ([#15267](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15267))
* fix: fix syntax errors ([#15179](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15179))
* restore outputs path ([#15307](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15307))
* Escape btn_copy_path filename ([#15316](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15316))
* Fix extra networks buttons when filename contains an apostrophe ([#15331](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15331))
* escape brackets in lora random prompt generator ([#15343](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15343))
* fix: Python version check for PyTorch installation compatibility ([#15390](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15390))
* fix typo in call_queue.py ([#15386](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15386))
* fix: when find already_loaded model, remove loaded by array index ([#15382](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15382))
* minor bug fix of sd model memory management ([#15350](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15350))
* Fix CodeFormer weight ([#15414](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15414))
* Fix: Remove script callbacks in ordered_callbacks_map ([#15428](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15428))
* fix limited file write (thanks, Sylwia)
* Fix extra-single-image API not doing upscale failed ([#15465](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15465))
* error handling paste_field callables ([#15470](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15470))

### Hardware:
* Add training support and change lspci for Ascend NPU ([#14981](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14981))
* Update to ROCm5.7 and PyTorch ([#14820](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14820))
* Better workaround for Navi1, removing --pre for Navi3 ([#15224](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15224))
* Ascend NPU wiki page ([#15228](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15228))

### Other:
* Update comment for Pad prompt/negative prompt v0 to add a warning about truncation, make it override the v1 implementation
* support resizable columns for touch (tablets) ([#15002](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15002))
* Fix #14591 using translated content to do categories mapping ([#14995](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14995))
* Use `absolute` path for normalized filepath ([#15035](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15035))
* resizeHandle handle double tap ([#15065](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15065))
* --dat-models-path cmd flag ([#15039](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15039))
* Add a direct link to the binary release ([#15059](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15059))
* upscaler_utils: Reduce logging ([#15084](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15084))
* Fix various typos with crate-ci/typos ([#15116](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15116))
* fix_jpeg_live_preview ([#15102](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15102))
* [alternative fix] can't load webui if selected wrong extra option in ui ([#15121](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15121))
* Error handling for unsupported transparency ([#14958](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14958))
* Add model description to searched terms ([#15198](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15198))
* bump action version ([#15272](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15272))
* PEP 604 annotations ([#15259](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15259))
* Automatically Set the Scale by value when user selects an Upscale Model ([#15244](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15244))
* move postprocessing-for-training into builtin extensions ([#15222](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15222))
* type hinting in shared.py ([#15211](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15211))
* update ruff to 0.3.3
* Update pytorch lightning utilities ([#15310](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15310))
* Add Size as an XYZ Grid option ([#15354](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15354))
* Use HF_ENDPOINT variable for HuggingFace domain with default ([#15443](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15443))
* re-add update_file_entry ([#15446](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15446))
* create_infotext allow index and callable, re-work Hires prompt infotext ([#15460](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15460))
* update restricted_opts to include more options for --hide-ui-dir-config ([#15492](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15492))


## 1.8.0

### Features:
* Update torch to version 2.1.2
* Soft Inpainting ([#14208](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14208))
* FP8 support ([#14031](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14031), [#14327](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14327))
* Support for SDXL-Inpaint Model ([#14390](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14390))
* Use Spandrel for upscaling and face restoration architectures ([#14425](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14425), [#14467](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14467), [#14473](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14473), [#14474](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14474), [#14477](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14477), [#14476](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14476), [#14484](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14484), [#14500](https://github.com/AUTOMATIC1111/stable-difusion-webui/pull/14500), [#14501](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14501), [#14504](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14504), [#14524](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14524), [#14809](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14809))
* Automatic backwards version compatibility (when loading infotexts from old images with program version specified, will add compatibility settings)
* Implement zero terminal SNR noise schedule option (**[SEED BREAKING CHANGE](https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Seed-breaking-changes#180-dev-170-225-2024-01-01---zero-terminal-snr-noise-schedule-option)**, [#14145](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14145), [#14979](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14979))
* Add a [✨] button to run hires fix on selected image in the gallery (with help from [#14598](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14598), [#14626](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14626), [#14728](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14728))
* [Separate assets repository](https://github.com/AUTOMATIC1111/stable-diffusion-webui-assets); serve fonts locally rather than from google's servers
* Official LCM Sampler Support ([#14583](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14583))
* Add support for DAT upscaler models ([#14690](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14690), [#15039](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15039))
* Extra Networks Tree View ([#14588](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14588), [#14900](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14900))
* NPU Support ([#14801](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14801))
* Prompt comments support

### Minor:
* Allow pasting in WIDTHxHEIGHT strings into the width/height fields ([#14296](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14296))
* add option: Live preview in full page image viewer ([#14230](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14230), [#14307](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14307))
* Add keyboard shortcuts for generate/skip/interrupt ([#14269](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14269))
* Better TCMALLOC support on different platforms ([#14227](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14227), [#14883](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14883), [#14910](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14910))
* Lora not found warning ([#14464](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14464))
* Adding negative prompts to Loras in extra networks ([#14475](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14475))
* xyz_grid: allow varying the seed along an axis separate from axis options ([#12180](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12180))
* option to convert VAE to bfloat16 (implementation of [#9295](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/9295))
* Better IPEX support ([#14229](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14229), [#14353](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14353), [#14559](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14559), [#14562](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14562), [#14597](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14597))
* Option to interrupt after current generation rather than immediately ([#13653](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13653), [#14659](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14659))
* Fullscreen Preview control fading/disable ([#14291](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14291))
* Finer settings freezing control ([#13789](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13789))
* Increase Upscaler Limits ([#14589](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14589))
* Adjust brush size with hotkeys ([#14638](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14638))
* Add checkpoint info to csv log file when saving images ([#14663](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14663))
* Make more columns resizable ([#14740](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14740), [#14884](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14884))
* Add an option to not overlay original image for inpainting for #14727
* Add Pad conds v0 option to support same generation with DDIM as before 1.6.0
* Add "Interrupting..." placeholder.
* Button for refresh extensions list ([#14857](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14857))
* Add an option to disable normalization after calculating emphasis. ([#14874](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14874))
* When counting tokens, also include enabled styles (can be disabled in settings to revert to previous behavior)
* Configuration for the [📂] button for image gallery ([#14947](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14947))
* Support inference with LyCORIS BOFT networks ([#14871](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14871), [#14973](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14973))
* support resizable columns for touch (tablets) ([#15002](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15002))

### Extensions and API:
* Removed packages from requirements: basicsr, gfpgan, realesrgan; as well as their dependencies: absl-py, addict, beautifulsoup4, future, gdown, grpcio, importlib-metadata, lmdb, lpips, Markdown, platformdirs, PySocks, soupsieve, tb-nightly, tensorboard-data-server, tomli, Werkzeug, yapf, zipp, soupsieve
* Enable task ids for API ([#14314](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14314))
* add override_settings support for infotext API
* rename generation_parameters_copypaste module to infotext_utils
* prevent crash due to Script __init__ exception ([#14407](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14407))
* Bump numpy to 1.26.2 ([#14471](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14471))
* Add utility to inspect a model's dtype/device ([#14478](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14478))
* Implement general forward method for all method in built-in lora ext ([#14547](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14547))
* Execute model_loaded_callback after moving to target device ([#14563](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14563))
* Add self to CFGDenoiserParams ([#14573](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14573))
* Allow TLS with API only mode (--nowebui) ([#14593](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14593))
* New callback: postprocess_image_after_composite ([#14657](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14657))
* modules/api/api.py: add api endpoint to refresh embeddings list ([#14715](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14715))
* set_named_arg ([#14773](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14773))
* add before_token_counter callback and use it for prompt comments
* ResizeHandleRow - allow overridden column scale parameter ([#15004](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15004))

### Performance:
* Massive performance improvement for extra networks directories with a huge number of files in them in an attempt to tackle #14507 ([#14528](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14528))
* Reduce unnecessary re-indexing extra networks directory ([#14512](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14512))
* Avoid unnecessary `isfile`/`exists` calls ([#14527](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14527))

### Bug Fixes:
* fix multiple bugs related to styles multi-file support ([#14203](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14203), [#14276](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14276), [#14707](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14707))
* Lora fixes ([#14300](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14300), [#14237](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14237), [#14546](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14546), [#14726](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14726))
* Re-add setting lost as part of e294e46 ([#14266](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14266))
* fix extras caption BLIP ([#14330](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14330))
* include infotext into saved init image for img2img ([#14452](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14452))
* xyz grid handle axis_type is None ([#14394](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14394))
* Update Added (Fixed) IPV6 Functionality When there is No Webui Argument Passed webui.py ([#14354](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14354))
* fix API thread safe issues of txt2img and img2img ([#14421](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14421))
* handle selectable script_index is None ([#14487](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14487))
* handle config.json failed to load ([#14525](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14525), [#14767](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14767))
* paste infotext cast int as float ([#14523](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14523))
* Ensure GRADIO_ANALYTICS_ENABLED is set early enough ([#14537](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14537))
* Fix logging configuration again ([#14538](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14538))
* Handle CondFunc exception when resolving attributes ([#14560](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14560))
* Fix extras big batch crashes ([#14699](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14699))
* Fix using wrong model caused by alias ([#14655](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14655))
* Add # to the invalid_filename_chars list ([#14640](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14640))
* Fix extension check for requirements ([#14639](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14639))
* Fix tab indexes are reset after restart UI ([#14637](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14637))
* Fix nested manual cast ([#14689](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14689))
* Keep postprocessing upscale selected tab after restart ([#14702](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14702))
* XYZ grid: filter out blank vals when axis is int or float type (like int axis seed) ([#14754](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14754))
* fix CLIP Interrogator topN regex ([#14775](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14775))
* Fix dtype error in MHA layer/change dtype checking mechanism for manual cast ([#14791](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14791))
* catch load style.csv error ([#14814](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14814))
* fix error when editing extra networks card
* fix extra networks metadata failing to work properly when you create the .json file with metadata for the first time.
* util.walk_files extensions case insensitive ([#14879](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14879))
* if extensions page not loaded, prevent apply ([#14873](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14873))
* call the right function for token counter in img2img
* Fix the bugs that search/reload will disappear when using other ExtraNetworks extensions ([#14939](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14939))
* Gracefully handle mtime read exception from cache ([#14933](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14933))
* Only trigger interrupt on `Esc` when interrupt button visible ([#14932](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14932))
* Disable prompt token counters option actually disables token counting rather than just hiding results.
* avoid double upscaling in inpaint ([#14966](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14966))
* Fix #14591 using translated content to do categories mapping ([#14995](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14995))
* fix: the `split_threshold` parameter does not work when running Split oversized images ([#15006](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15006))
* Fix resize-handle for mobile ([#15010](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15010), [#15065](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15065))

### Other:
* Assign id for "extra_options". Replace numeric field with slider. ([#14270](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14270))
* change state dict comparison to ref compare ([#14216](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14216))
* Bump torch-rocm to 5.6/5.7 ([#14293](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14293))
* Base output path off data path ([#14446](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14446))
* reorder training preprocessing modules in extras tab ([#14367](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14367))
* Remove `cleanup_models` code ([#14472](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14472))
* only rewrite ui-config when there is change ([#14352](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14352))
* Fix lint issue from 501993eb ([#14495](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14495))
* Update README.md ([#14548](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14548))
* hires button, fix seeds ()
* Logging: set formatter correctly for fallback logger too ([#14618](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14618))
* Read generation info from infotexts rather than json for internal needs (save, extract seed from generated pic) ([#14645](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14645))
* improve get_crop_region ([#14709](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14709))
* Bump safetensors' version to 0.4.2 ([#14782](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14782))
* add tooltip create_submit_box ([#14803](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14803))
* extensions tab table row hover highlight ([#14885](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14885))
* Always add timestamp to displayed image ([#14890](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14890))
* Added core.filemode=false so doesn't track changes in file permission… ([#14930](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14930))
* Normalize command-line argument paths ([#14934](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14934), [#15035](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15035))
* Use original App Title in progress bar ([#14916](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14916))
* register_tmp_file also for mtime ([#15012](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/15012))

## 1.7.0

### Features:
* settings tab rework: add search field, add categories, split UI settings page into many
* add altdiffusion-m18 support ([#13364](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13364))
* support inference with LyCORIS GLora networks ([#13610](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13610))
* add lora-embedding bundle system ([#13568](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13568))
* option to move prompt from top row into generation parameters
* add support for SSD-1B ([#13865](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13865))
* support inference with OFT networks ([#13692](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13692))
* script metadata and DAG sorting mechanism ([#13944](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13944))
* support HyperTile optimization ([#13948](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13948))
* add support for SD 2.1 Turbo ([#14170](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14170))
* remove Train->Preprocessing tab and put all its functionality into Extras tab
* initial IPEX support for Intel Arc GPU ([#14171](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14171))

### Minor:
* allow reading model hash from images in img2img batch mode ([#12767](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12767))
* add option to align with sgm repo's sampling implementation ([#12818](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12818))
* extra field for lora metadata viewer: `ss_output_name` ([#12838](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12838))
* add action in settings page to calculate all SD checkpoint hashes ([#12909](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12909))
* add button to copy prompt to style editor ([#12975](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12975))
* add --skip-load-model-at-start option ([#13253](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13253))
* write infotext to gif images
* read infotext from gif images ([#13068](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13068))
* allow configuring the initial state of InputAccordion in ui-config.json ([#13189](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13189))
* allow editing whitespace delimiters for ctrl+up/ctrl+down prompt editing ([#13444](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13444))
* prevent accidentally closing popup dialogs ([#13480](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13480))
* added option to play notification sound or not ([#13631](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13631))
* show the preview image in the full screen image viewer if available ([#13459](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13459))
* support for webui.settings.bat ([#13638](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13638))
* add an option to not print stack traces on ctrl+c
* start/restart generation by Ctrl (Alt) + Enter ([#13644](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13644))
* update prompts_from_file script to allow concatenating entries with the general prompt ([#13733](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13733))
* added a visible checkbox to input accordion
* added an option to hide all txt2img/img2img parameters in an accordion ([#13826](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13826))
* added 'Path' sorting option for Extra network cards ([#13968](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13968))
* enable prompt hotkeys in style editor ([#13931](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13931))
* option to show batch img2img results in UI ([#14009](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14009))
* infotext updates: add option to disregard certain infotext fields, add option to not include VAE in infotext, add explanation to infotext settings page, move some options to infotext settings page
* add FP32 fallback support on sd_vae_approx ([#14046](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14046))
* support XYZ scripts / split hires path from unet ([#14126](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14126))
* allow use of multiple styles csv files ([#14125](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14125))
* make extra network card description plaintext by default, with an option (Treat card description as HTML) to re-enable HTML as it was (originally by [#13241](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13241))

### Extensions and API:
* update gradio to 3.41.2
* support installed extensions list api ([#12774](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12774))
* update pnginfo API to return dict with parsed values
* add noisy latent to `ExtraNoiseParams` for callback ([#12856](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12856))
* show extension datetime in UTC ([#12864](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12864), [#12865](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12865), [#13281](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13281))
* add an option to choose how to combine hires fix and refiner
* include program version in info response. ([#13135](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13135))
* sd_unet support for SDXL
* patch DDPM.register_betas so that users can put given_betas in model yaml ([#13276](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13276))
* xyz_grid: add prepare ([#13266](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13266))
* allow multiple localization files with same language in extensions ([#13077](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13077))
* add onEdit function for js and rework token-counter.js to use it
* fix the key error exception when processing override_settings keys ([#13567](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13567))
* ability for extensions to return custom data via api in response.images ([#13463](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13463))
* call state.jobnext() before postproces*() ([#13762](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13762))
* add option to set notification sound volume ([#13884](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13884))
* update Ruff to 0.1.6 ([#14059](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14059))
* add Block component creation callback ([#14119](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14119))
* catch uncaught exception with ui creation scripts ([#14120](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14120))
* use extension name for determining an extension is installed in the index ([#14063](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14063))
* update is_installed() from launch_utils.py to fix reinstalling already installed packages ([#14192](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14192))

### Bug Fixes:
* fix pix2pix producing bad results
* fix defaults settings page breaking when any of main UI tabs are hidden
* fix error that causes some extra networks to be disabled if both <lora:> and <lyco:> are present in the prompt
* fix for Reload UI function: if you reload UI on one tab, other opened tabs will no longer stop working
* prevent duplicate resize handler ([#12795](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12795))
* small typo: vae resolve bug ([#12797](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12797))
* hide broken image crop tool ([#12792](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12792))
* don't show hidden samplers in dropdown for XYZ script ([#12780](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12780))
* fix style editing dialog breaking if it's opened in both img2img and txt2img tabs
* hide --gradio-auth and --api-auth values from /internal/sysinfo report
* add missing infotext for RNG in options ([#12819](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12819))
* fix notification not playing when built-in webui tab is inactive ([#12834](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12834))
* honor `--skip-install` for extension installers ([#12832](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12832))
* don't print blank stdout in extension installers ([#12833](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12833), [#12855](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12855))
* get progressbar to display correctly in extensions tab
* keep order in list of checkpoints when loading model that doesn't have a checksum
* fix inpainting models in txt2img creating black pictures
* fix generation params regex ([#12876](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12876))
* fix batch img2img output dir with script ([#12926](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12926))
* fix #13080 - Hypernetwork/TI preview generation ([#13084](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13084))
* fix bug with sigma min/max overrides. ([#12995](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12995))
* more accurate check for enabling cuDNN benchmark on 16XX cards ([#12924](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12924))
* don't use multicond parser for negative prompt counter ([#13118](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13118))
* fix data-sort-name containing spaces ([#13412](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13412))
* update card on correct tab when editing metadata ([#13411](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13411))
* fix viewing/editing metadata when filename contains an apostrophe ([#13395](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13395))
* fix: --sd_model in "Prompts from file or textbox" script is not working ([#13302](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13302))
* better Support for Portable Git ([#13231](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13231))
* fix issues when webui_dir is not work_dir ([#13210](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13210))
* fix: lora-bias-backup don't reset cache ([#13178](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13178))
* account for customizable extra network separators whyen removing extra network text from the prompt ([#12877](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12877))
* re fix batch img2img output dir with script ([#13170](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13170))
* fix `--ckpt-dir` path separator and option use `short name` for checkpoint dropdown ([#13139](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13139))
* consolidated allowed preview formats, Fix extra network `.gif` not woking as preview ([#13121](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13121))
* fix venv_dir=- environment variable not working as expected on linux ([#13469](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13469))
* repair unload sd checkpoint button
* edit-attention fixes ([#13533](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13533))
* fix bug when using --gfpgan-models-path ([#13718](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13718))
* properly apply sort order for extra network cards when selected from dropdown
* fixes generation restart not working for some users when 'Ctrl+Enter' is pressed ([#13962](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13962))
* thread safe extra network list_items ([#13014](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13014))
* fix not able to exit metadata popup when pop up is too big ([#14156](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14156))
* fix auto focal point crop for opencv >= 4.8 ([#14121](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14121))
* make 'use-cpu all' actually apply to 'all' ([#14131](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14131))
* extras tab batch: actually use original filename
* make webui not crash when running with --disable-all-extensions option

### Other:
* non-local condition ([#12814](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12814))
* fix minor typos ([#12827](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12827))
* remove xformers Python version check ([#12842](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12842))
* style: file-metadata word-break ([#12837](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12837))
* revert SGM noise multiplier change for img2img because it breaks hires fix
* do not change quicksettings dropdown option when value returned is `None` ([#12854](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12854))
* [RC 1.6.0 - zoom is partly hidden] Update style.css ([#12839](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12839))
* chore: change extension time format ([#12851](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12851))
* WEBUI.SH - Use torch 2.1.0 release candidate for Navi 3 ([#12929](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12929))
* add Fallback at images.read_info_from_image if exif data was invalid ([#13028](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13028))
* update cmd arg description ([#12986](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12986))
* fix: update shared.opts.data when add_option ([#12957](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12957), [#13213](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13213))
* restore missing tooltips ([#12976](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12976))
* use default dropdown padding on mobile ([#12880](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12880))
* put enable console prompts option into settings from commandline args ([#13119](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13119))
* fix some deprecated types ([#12846](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12846))
* bump to torchsde==0.2.6 ([#13418](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13418))
* update dragdrop.js ([#13372](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13372))
* use orderdict as lru cache:opt/bug ([#13313](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13313))
* XYZ if not include sub grids do not save sub grid ([#13282](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13282))
* initialize state.time_start befroe state.job_count ([#13229](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13229))
* fix fieldname regex ([#13458](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13458))
* change denoising_strength default to None. ([#13466](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13466))
* fix regression ([#13475](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13475))
* fix IndexError ([#13630](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13630))
* fix: checkpoints_loaded:{checkpoint:state_dict}, model.load_state_dict issue in dict value empty ([#13535](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13535))
* update bug_report.yml ([#12991](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12991))
* requirements_versions httpx==0.24.1 ([#13839](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13839))
* fix parenthesis auto selection ([#13829](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13829))
* fix #13796 ([#13797](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13797))
* corrected a typo in `modules/cmd_args.py` ([#13855](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13855))
* feat: fix randn found element of type float at pos 2 ([#14004](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14004))
* adds tqdm handler to logging_config.py for progress bar integration ([#13996](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13996))
* hotfix: call shared.state.end() after postprocessing done ([#13977](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13977))
* fix dependency address patch 1 ([#13929](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13929))
* save sysinfo as .json ([#14035](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14035))
* move exception_records related methods to errors.py ([#14084](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14084))
* compatibility ([#13936](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13936))
* json.dump(ensure_ascii=False) ([#14108](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14108))
* dir buttons start with / so only the correct dir will be shown and no… ([#13957](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13957))
* alternate implementation for unet forward replacement that does not depend on hijack being applied
* re-add `keyedit_delimiters_whitespace` setting lost as part of commit e294e46 ([#14178](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14178))
* fix `save_samples` being checked early when saving masked composite ([#14177](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14177))
* slight optimization for mask and mask_composite ([#14181](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14181))
* add import_hook hack to work around basicsr/torchvision incompatibility ([#14186](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14186))

## 1.6.1

### Bug Fixes:
 * fix an error causing the webui to fail to start ([#13839](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13839))

## 1.6.0

### Features:
 * refiner support [#12371](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12371)
 * add NV option for Random number generator source setting, which allows to generate same pictures on CPU/AMD/Mac as on NVidia videocards
 * add style editor dialog
 * hires fix: add an option to use a different checkpoint for second pass ([#12181](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12181))
 * option to keep multiple loaded models in memory ([#12227](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12227))
 * new samplers: Restart, DPM++ 2M SDE Exponential, DPM++ 2M SDE Heun, DPM++ 2M SDE Heun Karras, DPM++ 2M SDE Heun Exponential, DPM++ 3M SDE, DPM++ 3M SDE Karras, DPM++ 3M SDE Exponential ([#12300](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12300), [#12519](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12519), [#12542](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12542))
 * rework DDIM, PLMS, UniPC to use CFG denoiser same as in k-diffusion samplers:
   * makes all of them work with img2img
   * makes prompt composition possible (AND)
   * makes them available for SDXL
 * always show extra networks tabs in the UI ([#11808](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/11808))
 * use less RAM when creating models ([#11958](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/11958), [#12599](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12599))
 * textual inversion inference support for SDXL
 * extra networks UI: show metadata for SD checkpoints
 * checkpoint merger: add metadata support 
 * prompt editing and attention: add support for whitespace after the number ([ red : green : 0.5 ]) (seed breaking change) ([#12177](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12177))
 * VAE: allow selecting own VAE for each checkpoint (in user metadata editor)
 * VAE: add selected VAE to infotext
 * options in main UI: add own separate setting for txt2img and img2img, correctly read values from pasted infotext, add setting for column count ([#12551](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12551))
 * add resize handle to txt2img and img2img tabs, allowing to change the amount of horizontable space given to generation parameters and resulting image gallery ([#12687](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12687), [#12723](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12723))
 * change default behavior for batching cond/uncond -- now it's on by default, and is disabled by an UI setting (Optimizatios -> Batch cond/uncond) - if you are on lowvram/medvram and are getting OOM exceptions, you will need to enable it
 * show current position in queue and make it so that requests are processed in the order of arrival ([#12707](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12707))
 * add `--medvram-sdxl` flag that only enables `--medvram` for SDXL models
 * prompt editing timeline has separate range for first pass and hires-fix pass (seed breaking change) ([#12457](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12457))

### Minor:
 * img2img batch: RAM savings, VRAM savings, .tif, .tiff in img2img batch ([#12120](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12120), [#12514](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12514), [#12515](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12515))
 * postprocessing/extras: RAM savings ([#12479](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12479))
 * XYZ: in the axis labels, remove pathnames from model filenames
 * XYZ: support hires sampler ([#12298](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12298))
 * XYZ: new option: use text inputs instead of dropdowns ([#12491](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12491))
 * add gradio version warning
 * sort list of VAE checkpoints ([#12297](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12297))
 * use transparent white for mask in inpainting, along with an option to select the color ([#12326](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12326))
 * move some settings to their own section: img2img, VAE
 * add checkbox to show/hide dirs for extra networks
 * Add TAESD(or more) options for all the VAE encode/decode operation ([#12311](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12311))
 * gradio theme cache, new gradio themes, along with explanation that the user can input his own values ([#12346](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12346), [#12355](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12355))
 * sampler fixes/tweaks: s_tmax, s_churn, s_noise, s_tmax ([#12354](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12354), [#12356](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12356), [#12357](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12357), [#12358](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12358), [#12375](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12375), [#12521](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12521))
 * update README.md with correct instructions for Linux installation ([#12352](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12352))
 * option to not save incomplete images, on by default ([#12338](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12338))
 * enable cond cache by default
 * git autofix for repos that are corrupted ([#12230](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12230))
 * allow to open images in new browser tab by middle mouse button ([#12379](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12379))
 * automatically open webui in browser when running "locally" ([#12254](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12254))
 * put commonly used samplers on top, make DPM++ 2M Karras the default choice
 * zoom and pan: option to auto-expand a wide image, improved integration ([#12413](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12413), [#12727](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12727))
 * option to cache Lora networks in memory
 * rework hires fix UI to use accordion
 * face restoration and tiling moved to settings - use "Options in main UI" setting if you want them back
 * change quicksettings items to have variable width
 * Lora: add Norm module, add support for bias ([#12503](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12503))
 * Lora: output warnings in UI rather than fail for unfitting loras; switch to logging for error output in console
 * support search and display of hashes for all extra network items ([#12510](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12510))
 * add extra noise param for img2img operations ([#12564](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12564))
 * support for Lora with bias ([#12584](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12584))
 * make interrupt quicker ([#12634](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12634))
 * configurable gallery height ([#12648](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12648))
 * make results column sticky ([#12645](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12645))
 * more hash filename patterns ([#12639](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12639))
 * make image viewer actually fit the whole page ([#12635](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12635))
 * make progress bar work independently from live preview display which results in it being updated a lot more often
 * forbid Full live preview method for medvram and add a setting to undo the forbidding
 * make it possible to localize tooltips and placeholders
 * add option to align with sgm repo's sampling implementation ([#12818](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12818))
 * Restore faces and Tiling generation parameters have been moved to settings out of main UI
   * if you want to put them back into main UI, use `Options in main UI` setting on the UI page.

### Extensions and API:
 * gradio 3.41.2
 * also bump versions for packages: transformers, GitPython, accelerate, scikit-image, timm, tomesd
 * support tooltip kwarg for gradio elements: gr.Textbox(label='hello', tooltip='world')
 * properly clear the total console progressbar when using txt2img and img2img from API
 * add cmd_arg --disable-extra-extensions and --disable-all-extensions ([#12294](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12294))
 * shared.py and webui.py split into many files
 * add --loglevel commandline argument for logging
 * add a custom UI element that combines accordion and checkbox
 * avoid importing gradio in tests because it spams warnings
 * put infotext label for setting into OptionInfo definition rather than in a separate list
 * make `StableDiffusionProcessingImg2Img.mask_blur` a property, make more inline with PIL `GaussianBlur` ([#12470](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12470))
 * option to make scripts UI without gr.Group
 * add a way for scripts to register a callback for before/after just a single component's creation
 * use dataclass for StableDiffusionProcessing
 * store patches for Lora in a specialized module instead of inside torch
 * support http/https URLs in API ([#12663](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12663), [#12698](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12698))
 * add extra noise callback ([#12616](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12616))
 * dump current stack traces when exiting with SIGINT
 * add type annotations for extra fields of shared.sd_model

### Bug Fixes:
 * Don't crash if out of local storage quota for javascriot localStorage
 * XYZ plot do not fail if an exception occurs
 * fix missing TI hash in infotext if generation uses both negative and positive TI ([#12269](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12269))
 * localization fixes ([#12307](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12307))
 * fix sdxl model invalid configuration after the hijack
 * correctly toggle extras checkbox for infotext paste ([#12304](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12304))
 * open raw sysinfo link in new page ([#12318](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12318))
 * prompt parser: Account for empty field in alternating words syntax ([#12319](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12319))
 * add tab and carriage return to invalid filename chars ([#12327](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12327))
 * fix api only Lora not working ([#12387](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12387))
 * fix options in main UI misbehaving when there's just one element
 * make it possible to use a sampler from infotext even if it's hidden in the dropdown
 * fix styles missing from the prompt in infotext when making a grid of batch of multiplie images
 * prevent bogus progress output in console when calculating hires fix dimensions
 * fix --use-textbox-seed
 * fix broken `Lora/Networks: use old method` option ([#12466](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12466))
 * properly return `None` for VAE hash when using `--no-hashing` ([#12463](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12463))
 * MPS/macOS fixes and optimizations ([#12526](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12526))
 * add second_order to samplers that mistakenly didn't have it
 * when refreshing cards in extra networks UI, do not discard user's custom resolution
 * fix processing error that happens if batch_size is not a multiple of how many prompts/negative prompts there are ([#12509](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12509))
 * fix inpaint upload for alpha masks ([#12588](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12588))
 * fix exception when image sizes are not integers ([#12586](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12586))
 * fix incorrect TAESD Latent scale ([#12596](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12596))
 * auto add data-dir to gradio-allowed-path ([#12603](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12603))
 * fix exception if extensuions dir is missing ([#12607](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12607))
 * fix issues with api model-refresh and vae-refresh ([#12638](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12638))
 * fix img2img background color for transparent images option not being used ([#12633](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12633))
 * attempt to resolve NaN issue with unstable VAEs in fp32 mk2 ([#12630](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12630))
 * implement missing undo hijack for SDXL
 * fix xyz swap axes ([#12684](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12684))
 * fix errors in backup/restore tab if any of config files are broken ([#12689](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12689))
 * fix SD VAE switch error after model reuse ([#12685](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12685))
 * fix trying to create images too large for the chosen format ([#12667](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12667))
 * create Gradio temp directory if necessary ([#12717](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12717))
 * prevent possible cache loss if exiting as it's being written by using an atomic operation to replace the cache with the new version
 * set devices.dtype_unet correctly
 * run RealESRGAN on GPU for non-CUDA devices ([#12737](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12737))
 * prevent extra network buttons being obscured by description for very small card sizes ([#12745](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12745))
 * fix error that causes some extra networks to be disabled if both <lora:> and <lyco:> are present in the prompt
 * fix defaults settings page breaking when any of main UI tabs are hidden
 * fix incorrect save/display of new values in Defaults page in settings
 * fix for Reload UI function: if you reload UI on one tab, other opened tabs will no longer stop working
 * fix an error that prevents VAE being reloaded after an option change if a VAE near the checkpoint exists ([#12797](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12737))
 * hide broken image crop tool ([#12792](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12737))
 * don't show hidden samplers in dropdown for XYZ script ([#12780](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12737))
 * fix style editing dialog breaking if it's opened in both img2img and txt2img tabs
 * fix a bug allowing users to bypass gradio and API authentication (reported by vysecurity) 
 * fix notification not playing when built-in webui tab is inactive ([#12834](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12834))
 * honor `--skip-install` for extension installers ([#12832](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12832))
 * don't print blank stdout in extension installers ([#12833](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12832), [#12855](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12855))
 * do not change quicksettings dropdown option when value returned is `None` ([#12854](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12854))
 * get progressbar to display correctly in extensions tab


## 1.5.2

### Bug Fixes:
 * fix memory leak when generation fails
 * update doggettx cross attention optimization to not use an unreasonable amount of memory in some edge cases -- suggestion by MorkTheOrk


## 1.5.1

### Minor:
 * support parsing text encoder blocks in some new LoRAs
 * delete scale checker script due to user demand

### Extensions and API:
 * add postprocess_batch_list script callback

### Bug Fixes:
 * fix TI training for SD1
 * fix reload altclip model error
 * prepend the pythonpath instead of overriding it
 * fix typo in SD_WEBUI_RESTARTING
 * if txt2img/img2img raises an exception, finally call state.end()
 * fix composable diffusion weight parsing
 * restyle Startup profile for black users
 * fix webui not launching with --nowebui
 * catch exception for non git extensions
 * fix some options missing from /sdapi/v1/options
 * fix for extension update status always saying "unknown"
 * fix display of extra network cards that have `<>` in the name
 * update lora extension to work with python 3.8


## 1.5.0

### Features:
 * SD XL support
 * user metadata system for custom networks
 * extended Lora metadata editor: set activation text, default weight, view tags, training info
 * Lora extension rework to include other types of networks (all that were previously handled by LyCORIS extension)
 * show github stars for extensions
 * img2img batch mode can read extra stuff from png info
 * img2img batch works with subdirectories
 * hotkeys to move prompt elements: alt+left/right
 * restyle time taken/VRAM display
 * add textual inversion hashes to infotext
 * optimization: cache git extension repo information
 * move generate button next to the generated picture for mobile clients
 * hide cards for networks of incompatible Stable Diffusion version in Lora extra networks interface
 * skip installing packages with pip if they all are already installed - startup speedup of about 2 seconds

### Minor:
 * checkbox to check/uncheck all extensions in the Installed tab
 * add gradio user to infotext and to filename patterns
 * allow gif for extra network previews
 * add options to change colors in grid
 * use natural sort for items in extra networks
 * Mac: use empty_cache() from torch 2 to clear VRAM
 * added automatic support for installing the right libraries for Navi3 (AMD)
 * add option SWIN_torch_compile to accelerate SwinIR upscale
 * suppress printing TI embedding info at start to console by default
 * speedup extra networks listing
 * added `[none]` filename token.
 * removed thumbs extra networks view mode (use settings tab to change width/height/scale to get thumbs)
 * add always_discard_next_to_last_sigma option to XYZ plot
 * automatically switch to 32-bit float VAE if the generated picture has NaNs without the need for `--no-half-vae` commandline flag.
 
### Extensions and API:
 * api endpoints: /sdapi/v1/server-kill, /sdapi/v1/server-restart, /sdapi/v1/server-stop
 * allow Script to have custom metaclass
 * add model exists status check /sdapi/v1/options
 * rename --add-stop-route to --api-server-stop
 * add `before_hr` script callback
 * add callback `after_extra_networks_activate`
 * disable rich exception output in console for API by default, use WEBUI_RICH_EXCEPTIONS env var to enable
 * return http 404 when thumb file not found
 * allow replacing extensions index with environment variable
 
### Bug Fixes:
 * fix for catch errors when retrieving extension index #11290
 * fix very slow loading speed of .safetensors files when reading from network drives
 * API cache cleanup
 * fix UnicodeEncodeError when writing to file CLIP Interrogator batch mode
 * fix warning of 'has_mps' deprecated from PyTorch
 * fix problem with extra network saving images as previews losing generation info
 * fix throwing exception when trying to resize image with I;16 mode
 * fix for #11534: canvas zoom and pan extension hijacking shortcut keys
 * fixed launch script to be runnable from any directory
 * don't add "Seed Resize: -1x-1" to API image metadata
 * correctly remove end parenthesis with ctrl+up/down
 * fixing --subpath on newer gradio version
 * fix: check fill size none zero when resize  (fixes #11425)
 * use submit and blur for quick settings textbox
 * save img2img batch with images.save_image()
 * prevent running preload.py for disabled extensions
 * fix: previously, model name was added together with directory name to infotext and to [model_name] filename pattern; directory name is now not included


## 1.4.1

### Bug Fixes:
 * add queue lock for refresh-checkpoints

## 1.4.0

### Features:
 * zoom controls for inpainting
 * run basic torch calculation at startup in parallel to reduce the performance impact of first generation
 * option to pad prompt/neg prompt to be same length
 * remove taming_transformers dependency
 * custom k-diffusion scheduler settings
 * add an option to show selected settings in main txt2img/img2img UI
 * sysinfo tab in settings
 * infer styles from prompts when pasting params into the UI
 * an option to control the behavior of the above

### Minor:
 * bump Gradio to 3.32.0
 * bump xformers to 0.0.20
 * Add option to disable token counters
 * tooltip fixes & optimizations
 * make it possible to configure filename for the zip download
 * `[vae_filename]` pattern for filenames
 * Revert discarding penultimate sigma for DPM-Solver++(2M) SDE
 * change UI reorder setting to multiselect
 * read version info form CHANGELOG.md if git version info is not available
 * link footer API to Wiki when API is not active
 * persistent conds cache (opt-in optimization)
 
### Extensions:
 * After installing extensions, webui properly restarts the process rather than reloads the UI 
 * Added VAE listing to web API. Via: /sdapi/v1/sd-vae
 * custom unet support
 * Add onAfterUiUpdate callback
 * refactor EmbeddingDatabase.register_embedding() to allow unregistering
 * add before_process callback for scripts
 * add ability for alwayson scripts to specify section and let user reorder those sections
 
### Bug Fixes:
 * Fix dragging text to prompt
 * fix incorrect quoting for infotext values with colon in them
 * fix "hires. fix" prompt sharing same labels with txt2img_prompt
 * Fix s_min_uncond default type int
 * Fix for #10643 (Inpainting mask sometimes not working)
 * fix bad styling for thumbs view in extra networks #10639
 * fix for empty list of optimizations #10605
 * small fixes to prepare_tcmalloc for Debian/Ubuntu compatibility
 * fix --ui-debug-mode exit
 * patch GitPython to not use leaky persistent processes
 * fix duplicate Cross attention optimization after UI reload
 * torch.cuda.is_available() check for SdOptimizationXformers
 * fix hires fix using wrong conds in second pass if using Loras.
 * handle exception when parsing generation parameters from png info
 * fix upcast attention dtype error
 * forcing Torch Version to 1.13.1 for RX 5000 series GPUs
 * split mask blur into X and Y components, patch Outpainting MK2 accordingly
 * don't die when a LoRA is a broken symlink
 * allow activation of Generate Forever during generation


## 1.3.2

### Bug Fixes:
 * fix files served out of tmp directory even if they are saved to disk
 * fix postprocessing overwriting parameters

## 1.3.1

### Features:
 * revert default cross attention optimization to Doggettx

### Bug Fixes:
 * fix bug: LoRA don't apply on dropdown list sd_lora
 * fix png info always added even if setting is not enabled
 * fix some fields not applying in xyz plot
 * fix "hires. fix" prompt sharing same labels with txt2img_prompt
 * fix lora hashes not being added properly to infotex if there is only one lora
 * fix --use-cpu failing to work properly at startup
 * make --disable-opt-split-attention command line option work again

## 1.3.0

### Features:
 * add UI to edit defaults
 * token merging (via dbolya/tomesd)
 * settings tab rework: add a lot of additional explanations and links
 * load extensions' Git metadata in parallel to loading the main program to save a ton of time during startup
 * update extensions table: show branch, show date in separate column, and show version from tags if available
 * TAESD - another option for cheap live previews
 * allow choosing sampler and prompts for second pass of hires fix - hidden by default, enabled in settings
 * calculate hashes for Lora
 * add lora hashes to infotext
 * when pasting infotext, use infotext's lora hashes to find local loras for `<lora:xxx:1>` entries whose hashes match loras the user has
 * select cross attention optimization from UI

### Minor:
 * bump Gradio to 3.31.0
 * bump PyTorch to 2.0.1 for macOS and Linux AMD
 * allow setting defaults for elements in extensions' tabs
 * allow selecting file type for live previews
 * show "Loading..." for extra networks when displaying for the first time
 * suppress ENSD infotext for samplers that don't use it
 * clientside optimizations
 * add options to show/hide hidden files and dirs in extra networks, and to not list models/files in hidden directories
 * allow whitespace in styles.csv
 * add option to reorder tabs
 * move some functionality (swap resolution and set seed to -1) to client
 * option to specify editor height for img2img
 * button to copy image resolution into img2img width/height sliders
 * switch from pyngrok to ngrok-py
 * lazy-load images in extra networks UI
 * set "Navigate image viewer with gamepad" option to false by default, by request
 * change upscalers to download models into user-specified directory (from commandline args) rather than the default models/<...>
 * allow hiding buttons in ui-config.json

### Extensions:
 * add /sdapi/v1/script-info api
 * use Ruff to lint Python code
 * use ESlint to lint Javascript code
 * add/modify CFG callbacks for Self-Attention Guidance extension
 * add command and endpoint for graceful server stopping
 * add some locals (prompts/seeds/etc) from processing function into the Processing class as fields
 * rework quoting for infotext items that have commas in them to use JSON (should be backwards compatible except for cases where it didn't work previously)
 * add /sdapi/v1/refresh-loras api checkpoint post request
 * tests overhaul

### Bug Fixes:
 * fix an issue preventing the program from starting if the user specifies a bad Gradio theme
 * fix broken prompts from file script
 * fix symlink scanning for extra networks
 * fix --data-dir ignored when launching via webui-user.bat COMMANDLINE_ARGS
 * allow web UI to be ran fully offline
 * fix inability to run with --freeze-settings
 * fix inability to merge checkpoint without adding metadata
 * fix extra networks' save preview image not adding infotext for jpeg/webm
 * remove blinking effect from text in hires fix and scale resolution preview
 * make links to `http://<...>.git` extensions work in the extension tab
 * fix bug with webui hanging at startup due to hanging git process


## 1.2.1

### Features:
 * add an option to always refer to LoRA by filenames

### Bug Fixes:
 * never refer to LoRA by an alias if multiple LoRAs have same alias or the alias is called none
 * fix upscalers disappearing after the user reloads UI
 * allow bf16 in safe unpickler (resolves problems with loading some LoRAs)
 * allow web UI to be ran fully offline
 * fix localizations not working
 * fix error for LoRAs: `'LatentDiffusion' object has no attribute 'lora_layer_mapping'`

## 1.2.0

### Features:
 * do not wait for Stable Diffusion model to load at startup
 * add filename patterns: `[denoising]`
 * directory hiding for extra networks: dirs starting with `.` will hide their cards on extra network tabs unless specifically searched for
 * LoRA: for the `<...>` text in prompt, use name of LoRA that is in the metadata of the file, if present, instead of filename (both can be used to activate LoRA)
 * LoRA: read infotext params from kohya-ss's extension parameters if they are present and if his extension is not active
 * LoRA: fix some LoRAs not working (ones that have 3x3 convolution layer)
 * LoRA: add an option to use old method of applying LoRAs (producing same results as with kohya-ss)
 * add version to infotext, footer and console output when starting
 * add links to wiki for filename pattern settings
 * add extended info for quicksettings setting and use multiselect input instead of a text field

### Minor:
 * bump Gradio to 3.29.0
 * bump PyTorch to 2.0.1
 * `--subpath` option for gradio for use with reverse proxy
 * Linux/macOS: use existing virtualenv if already active (the VIRTUAL_ENV environment variable)
 * do not apply localizations if there are none (possible frontend optimization)
 * add extra `None` option for VAE in XYZ plot
 * print error to console when batch processing in img2img fails
 * create HTML for extra network pages only on demand
 * allow directories starting with `.` to still list their models for LoRA, checkpoints, etc
 * put infotext options into their own category in settings tab
 * do not show licenses page when user selects Show all pages in settings

### Extensions:
 * tooltip localization support
 * add API method to get LoRA models with prompt

### Bug Fixes:
 * re-add `/docs` endpoint
 * fix gamepad navigation
 * make the lightbox fullscreen image function properly
 * fix squished thumbnails in extras tab
 * keep "search" filter for extra networks when user refreshes the tab (previously it showed everything after you refreshed)
 * fix webui showing the same image if you configure the generation to always save results into same file
 * fix bug with upscalers not working properly
 * fix MPS on PyTorch 2.0.1, Intel Macs
 * make it so that custom context menu from contextMenu.js only disappears after user's click, ignoring non-user click events
 * prevent Reload UI button/link from reloading the page when it's not yet ready
 * fix prompts from file script failing to read contents from a drag/drop file


## 1.1.1
### Bug Fixes:
 * fix an error that prevents running webui on PyTorch<2.0 without --disable-safe-unpickle

## 1.1.0
### Features:
 * switch to PyTorch 2.0.0 (except for AMD GPUs)
 * visual improvements to custom code scripts
 * add filename patterns: `[clip_skip]`, `[hasprompt<>]`, `[batch_number]`, `[generation_number]`
 * add support for saving init images in img2img, and record their hashes in infotext for reproducibility
 * automatically select current word when adjusting weight with ctrl+up/down
 * add dropdowns for X/Y/Z plot
 * add setting: Stable Diffusion/Random number generator source: makes it possible to make images generated from a given manual seed consistent across different GPUs
 * support Gradio's theme API
 * use TCMalloc on Linux by default; possible fix for memory leaks
 * add optimization option to remove negative conditioning at low sigma values #9177
 * embed model merge metadata in .safetensors file
 * extension settings backup/restore feature #9169
 * add "resize by" and "resize to" tabs to img2img
 * add option "keep original size" to textual inversion images preprocess
 * image viewer scrolling via analog stick
 * button to restore the progress from session lost / tab reload

### Minor:
 * bump Gradio to 3.28.1
 * change "scale to" to sliders in Extras tab
 * add labels to tool buttons to make it possible to hide them
 * add tiled inference support for ScuNET
 * add branch support for extension installation
 * change Linux installation script to install into current directory rather than `/home/username`
 * sort textual inversion embeddings by name (case-insensitive)
 * allow styles.csv to be symlinked or mounted in docker
 * remove the "do not add watermark to images" option
 * make selected tab configurable with UI config
 * make the extra networks UI fixed height and scrollable
 * add `disable_tls_verify` arg for use with self-signed certs

### Extensions:
 * add reload callback
 * add `is_hr_pass` field for processing

### Bug Fixes:
 * fix broken batch image processing on 'Extras/Batch Process' tab
 * add "None" option to extra networks dropdowns
 * fix FileExistsError for CLIP Interrogator
 * fix /sdapi/v1/txt2img endpoint not working on Linux #9319
 * fix disappearing live previews and progressbar during slow tasks
 * fix fullscreen image view not working properly in some cases
 * prevent alwayson_scripts args param resizing script_arg list when they are inserted in it
 * fix prompt schedule for second order samplers
 * fix image mask/composite for weird resolutions #9628
 * use correct images for previews when using AND (see #9491)
 * one broken image in img2img batch won't stop all processing
 * fix image orientation bug in train/preprocess
 * fix Ngrok recreating tunnels every reload
 * fix `--realesrgan-models-path` and `--ldsr-models-path` not working
 * fix `--skip-install` not working
 * use SAMPLE file format in Outpainting Mk2 & Poorman
 * do not fail all LoRAs if some have failed to load when making a picture

## 1.0.0
  * everything
  