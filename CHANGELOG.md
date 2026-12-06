## reForge: model families on the ComfyUI backend

Model families other than SD1, SD2 and SDXL generate natively on the ComfyUI backend. Their diffusion model, text encoder and VAE are separate files loaded by role (`models/diffusion_models`, `models/text_encoders`, `models/VAE`), the family is detected from the weights, and sampling runs ComfyUI's samplers, schedulers and node bodies from the pinned `comfy/`. The UI shows the controls of the loaded family and hides or marks the options that do not apply, and the API takes the family settings as typed fields. For the cases listed under each family the images are identical, bit for bit, to ComfyUI at the commit in `comfy_upstream.txt`. The exception is `AND`, which follows the A1111 formula and differs from ComfyUI only by the order of the floating point operations (the same image to the eye, not bit exact). SD1, SD2 and SDXL keep the A1111 path and their images.

Batches of a native family follow ComfyUI's seeds, not A1111's: the whole batch takes its noise from one seed, so every image of a batch has the same `Seed` and the infotext adds `Noise index`, its position in the batch. A1111 uses one seed per image. Extensions that need UNet blocks (FreeU, SAG, HyperTile, Kohya HRFix, ToMe), 4D latents (MultiDiffusion) or discrete timesteps (Latent Modifier, Dynamic Thresholding, APG) are skipped with a notice and listed in the infotext as `No effect on this family`, and so are the ControlNet units whose model does not fit the family (see ControlNet below). With `--torch-compile` every family compiles, and the log marks with a notice the ones whose compile window is not verified (see torch.compile below).

### Families:
* MOSS-Image generates natively from the UI and the API: txt2img, img2img, inpaint, hires fix, batches (also with one prompt per image) and LoRA. It loads the diffusion model from `models/diffusion_models`, shown in the checkpoint list as `[MOSSImage]`, the text encoder `qwen3.5_9b_bf16` from `models/text_encoders` and the VAE `flux2-vae_small` from `models/VAE`. Other files can be chosen in the Text Encoder and VAE settings, which only list files that fit the family.
* MOSS-Image defaults: 25 steps, CFG 2.5, er_sde, Simple, and "Family defaults" puts them back. Width and height are multiples of 16, other sizes run rounded up with a notice.
* The prompt reaches the MOSS-Image text encoder as written: A1111 emphasis and prompt editing do not apply, with a notice. `AND` splits the prompt into weighted parts as in A1111, and `BREAK` stays in the text.
* MOSS-Image has skip layer guidance as a recipe, on by default (single layer 22, first half of the steps). In the API `"recipes": {"slg": false}` turns it off and an object sets its arguments.
* MOSS-Image edits with reference images: up to three reference images in txt2img and img2img, or `reference_images` in the API, go through ComfyUI's MOSS-Image edit encode. Load the edit LoRA with its `<lora:...>` tag. `recipes.edit` selects the LoRA layout among the ones of ComfyUI's MOSS-Image edit node, `Moss-Image-Edit` by default.
* MOSS-Image has a prompt enhancer: the "Enhance prompt" button rewrites the prompt with the MOSS-Image text encoder (ComfyUI's text generation, with Max tokens and a seed), keeps the `<lora:...>` tags and writes `Prompt enhancer` and `Original prompt` to the infotext. It has no system prompt by default. In the API, `"recipes": {"enhancer": true}` enhances the prompt before generating.
* The MOSS-Image diffusion model can load in fp8 through the Diffusion model dtype setting (`sd_unet_dtype`). Quantized files keep their format. The infotext records the format of each part as `Weights format`.
* MOSS-Image is identical to ComfyUI bit for bit in txt2img with Euler, Euler a and er_sde (with and without skip layer guidance), img2img and edit with a reference image. Inpaint samples the same latent as ComfyUI, and the saved image pastes the original back outside the mask, as A1111 does.
* Anima generates natively with prompt editing, `AND` and `BREAK`: txt2img, img2img, inpaint, hires fix, batches (also with one prompt per image) and LoRA. It loads the diffusion model from `models/diffusion_models`, shown in the checkpoint list as `[Anima]`, the text encoder `qwen_3_06b_base` from `models/text_encoders` and the VAE `qwen_image_vae` from `models/VAE`. The 2.9B preview loads and generates the same way, and the diffusion model can load in fp8 through the Diffusion model dtype setting.
* Anima defaults: 30 steps, CFG 4, Euler, Simple. The `turbo` variant is detected from the file name, or chosen in the Variant list or with `variant` in the API, and its "Family defaults" are 8 steps and CFG 1. Width and height are multiples of 16.
* The Anima text encoder takes weights, so the A1111 prompt syntax applies: emphasis such as `(word:1.2)`, prompt editing such as `[a:b:0.5]` and alternation `[a|b]`, which switch the conditioning at the same steps as A1111, and `AND` with weights (`a :1.2 AND b :0.8`) with the A1111 formula. `BREAK` reaches the encoder as text, because it only splits prompts for CLIP, with a notice. The infotext adds `Prompt editing: sigma` when the prompt changes during sampling.
* Anima is identical to ComfyUI bit for bit in txt2img with Euler, Euler a and er_sde, the turbo variant, a batch of two, emphasis and img2img. Inpaint samples the same latent as ComfyUI, and the saved image pastes the original back outside the mask, as A1111 does.
* Anima 3.8B (`anima_v2_connector`) is not supported yet: loading it stops with the message `Anima 3.8B (anima_v2_connector) is not supported yet`.
* MiniMax H3 generates video with audio natively from the UI and the API: text to video with audio, first and last frame, a still image when Frames is 1, and reference to video. It loads the diffusion model from `models/diffusion_models`, shown in the checkpoint list as `[MiniMaxH3]`, the text encoder `qwen3vl_32b_minimax_h3_int8_convrot` from `models/text_encoders`, and the video VAE `minimax_h3_video_vae_fp16` and the audio VAE `minimax_h3_audio_vae_fp32` from `models/VAE`. The audio VAE is chosen in the Audio VAE setting (`sd_audio_vae`), shown in the Model parts accordion while the family is loaded, and on `Automatic` it loads the file the family names.
* MiniMax H3 defaults: 20 steps, CFG 1, res_multistep, Simple and 24 fps. Frames follow the 17k+5 rule (5, 22, 39 and so on), other counts run rounded up with a notice, and when the model loads the Video accordion takes 124 frames, 5 seconds at 24 fps rounded up by the rule. Width and height are multiples of 32, other sizes run rounded up with a notice. "Family defaults" puts back the steps, the CFG and the shift.
* MiniMax H3 variants are detected from the file name of the diffusion model: `ref2va` runs reference to video, and `fl2va`, or a name with neither, runs text to video and first and last frame. The Variant list or `variant` in the API chooses one by hand.
* The Video accordion, in txt2img and img2img, sets Frames, FPS, First frame and Last frame, and shows the duration with the rounding of the rule (or that 1 frame makes a still image). In the API they are `frames`, `fps`, `first_frame` and `last_frame`. The first and last frames go into ComfyUI's MiniMax H3 image to video. In a still image they are left out with a notice.
* MiniMax H3 reference to video, with a `ref2va` diffusion model, goes through ComfyUI's MiniMax H3 reference to video with the files sent to the API: `reference_images`, `reference_videos` (frames read like ComfyUI's LoadVideo, at their own frame rate), `reference_video_audios` (the soundtrack of the video at the same position, `null` for none) and `reference_audios`, all as base64 files. In txt2img and img2img the Reference images accordion shows three slots while the ref2va variant is chosen or detected from the file name, and the filled slots reach it as `reference_images`. A file PyAV cannot read stops before the encode with its field and position, for example `reference_videos[0]: No video stream found in the file.`
* MiniMax H3 shift: the Family accordion shows "Shift (video and audio)", 12 by default. It sets the video shift through the family's dual shift (ComfyUI's MiniMax H3 sigma shift), keeps the audio shift at 3, and the infotext records `Shift`. `shift` in the API does the same, and `"recipes": {"shift_av": {"shift_video": 12, "shift_audio": 3}}` sets both.
* MiniMax H3 writes an mp4 with h264 video (CRF 18, yuv420p) and AAC audio trimmed to the video length as ComfyUI does, with the infotext in its `comment` metadata. With image saving on it goes next to the PNG of the first frame with the same name, and from the UI without saving it goes to a temporary file. The first frame is the image in the gallery and in the PNG, a video player under the gallery plays the mp4 with its sound, and the infotext adds `Frames`, `FPS` and `Audio VAE`. The API response adds `videos`, one item per video with the base64 mp4 in `data`, `mime`, `fps`, `frames` and `sample_rate`.
* MiniMax H3 makes one video per batch: a larger batch size runs as batch count with a notice, each video with its own seed as in A1111's batch count. It needs an integer seed: `-1` picks a random one, and `"seed": null` in the API stops with `MiniMax H3 needs an integer seed, -1 for a random one: the request has none`.
* MiniMax H3 Image generates images natively from the UI and the API: txt2img with the diffusion model shown as `[MiniMaxH3Image]`, the same text encoder and the VAE `minimax_h3_image_vae_fp16`. ComfyUI's MiniMax H3 image conditioning (`image_pdd`) is on by default, and the model samples over the PDD sigma grid read from the `config` metadata of the diffusion model file. A file without that metadata stops at load with `MiniMax H3 Image needs the config metadata of its diffusion model, which this file does not have`. The w4a8 file loads with its int8 layers and the comfy-kitchen int8 attention its blocks declare. Defaults: 6 steps, CFG 1, Euler, Simple, sides multiple of 32 and batch size 1 (a larger batch runs as batch count). It takes no shift, and reference images (edit) are not wired yet.
* MiniMax H3 is identical to ComfyUI bit for bit in the latents of both streams, video and audio, and in the first frame, for a still image, text to video with audio, first frame, first and last frame and reference to video. MiniMax H3 Image is identical in txt2img with the w4a8 file. The frames and the audio of the mp4 are lossy h264 and AAC encodes of those same frames and waveform.
* Not supported yet for MiniMax H3: guides anchored at a frame index (ComfyUI's MiniMaxH3AddGuide), UI controls for reference videos and audios (they go through the API), and hires fix, img2img or inpaint for video. The verified cases use CFG 1: with a higher CFG the negative prompt is encoded as text, where ComfyUI's graphs have none or zero it out. The first load of the 32B int8 text encoder takes several minutes. On a 96 GB GPU the fl2va diffusion model, the text encoder and both VAEs stay resident afterwards, so the next generations do not load them again.
* MiniMax H3: the Fun control video is encoded outside the compiled graph, and the control blocks run outside it as well because the control weights can be comfy_kitchen quantized, so the control case works with torch.compile. Verified on the GPU on 4 December: the Fun control case completes in both passes, identical between them, at 32.6 dB per frame against eager with pytorch attention and 29.3 dB with sage attention, above its floor of 26 dB.
* LTX 2.5 generates video with audio natively from the UI and the API: text to video with audio in one or two stages, image to video, and first and last frame to video. It loads the diffusion model from `models/diffusion_models`, shown in the checkpoint list as `[LTXAV]`, the text encoder `gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot` from `models/text_encoders`, the video VAE `ltx-2.5-video-vae-bf16` and the audio VAE `ltx-2.5-audio-vae-bf16` from `models/VAE`, and the latent upscaler `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0` from `models/latent_upscale_models`. The latent upscaler is chosen in the Latent upscaler setting (`sd_latent_upscaler`), shown in the Model parts accordion next to the audio VAE while the family is loaded, and loads at its first use, so a one stage video runs without it. Notices and the Family accordion call the family LTX-2. A diffusion model without its `config` metadata stops at load with `LTX-2 needs the config metadata of its diffusion model, which this file does not have`.
* LTX 2.5 defaults: 8 steps, CFG 1, Euler a and 24 fps. Frames follow the 8k+1 rule (9, 17, 25 and so on), other counts run rounded up with a notice, and when the model loads the Video accordion takes 121 frames, 5 seconds at 24 fps rounded up by the rule. Width and height are multiples of 64, other sizes run rounded up with a notice. "Family defaults" puts back the steps and the CFG.
* LTX 2.5 variants are detected from the file name of the diffusion model. `distilled`, or a name with neither, samples in two stages with ComfyUI's LTXV dual CFG guider (`lt_dual_cfg`) and CFG for video and audio, 1 by default. `dev` samples in one stage with ComfyUI's LTXV scheduler (`lt_scheduler`) and the same guider: CFG, 3 by default, is the video CFG and the audio CFG stays at 7, set with `"recipes": {"lt_dual_cfg": {"audio_cfg": 7}}`. The Variant list or `variant` in the API chooses one by hand.
* Two stage text to video, the default of distilled, chains ComfyUI's nodes as its two stage LTX graph does: the first stage samples at half the width and height, the latent upscaler (ComfyUI's LTXV latent upsampler) doubles the video latent, and the second stage samples at full size with noise from seed 42. Each stage takes its manual sigmas (ComfyUI's ManualSigmas, `manual_sigmas`) from the family, 8 steps and then 3 from sigma 0.85, so the Steps slider does not apply and a value other than 8 gives a notice. `"recipes": {"lt_stages": 1}` in the API samples in one stage at full size with the sigmas of the first stage. `stage_sigmas` in the API sets the sigmas of each stage, one text in the ManualSigmas format or one list of numbers per stage. A bare number in it returns 422, and a stage with fewer than 2 sigmas or a number of lists other than the number of stages stops with the reason. With dev it does not apply, with a notice.
* Image to video and first and last frame to video take the First frame and Last frame of the Video accordion, or `first_frame` and `last_frame` in the API. A first frame alone runs image to video in two stages: the image is scaled to 1536 on its longer side, goes through ComfyUI's LTXV preprocess (an h264 encode at CRF 18) and enters through ComfyUI's LTXV image to video in place, with strength 0.7 in the first stage and 1 in the second. A first and a last frame run in one stage through ComfyUI's LTXV add guide at strength 0.7 on the first and the last frame, with Euler a at eta 0 in place of the sampler of the request, and the guides are cropped from the latent before the decode. A last frame alone is left out with a notice.
* LTX 2.5 decodes the video with ComfyUI's tiled VAE decode (tiles of 512 with an overlap of 64, 64 frames with a temporal overlap of 16) and the audio with ComfyUI's LTXV audio VAE decode at 48 kHz, without normalizing it. It writes the same mp4 as MiniMax H3, h264 video and AAC audio with the infotext in its metadata, with the first frame in the gallery and the PNG, and `videos` in the API response with `sample_rate` 48000.
* The prompt reaches the LTX 2.5 text encoder as written, as with MOSS-Image, and `AND` weighs its parts with the A1111 formula in each stage. With the two CFG scales of dev the guider brings its own CFG function, and the parts are averaged by their weights with a notice.
* LTX 2.5 is identical to ComfyUI bit for bit in the latents of both streams, video and audio, and in the first frame, for text to video with audio in one and two stages, image to video and first and last frame with the distilled nvfp4 file, and for dev with the int8 and the bf16 files. The frames and the audio of the mp4 are lossy h264 and AAC encodes of the decoded frames and waveform.
* Known conditions for LTX 2.5: ComfyUI's LTX audio VAE decode, which reForge runs as it is, is not deterministic bit for bit, so two runs on the same GPU give the same latents and frames and a waveform that differs in the last bits. Memory follows ComfyUI's model management: the text encoder loads and encodes the prompt, it is unloaded when the diffusion model does not fit next to it, and then the diffusion model loads and samples.
* Not supported yet for LTX 2.5: the two stage dev recipe of Lightricks with the distilled LoRA (dev samples in one stage, as ComfyUI's dev graph), UI controls for the number of stages and `stage_sigmas` (they go through the API), and a still image with 1 frame, hires fix, img2img or inpaint for video, which do not sample in stages and are not verified. The stages take one prompt per batch: a batch with different prompts stops with `LTX-2 samples in stages with one prompt per batch`. The infotext does not record the stages, `stage_sigmas` or the eta 0 of first and last frame, which it shows as Euler a.
* Known limitation: LTX 2.5 first and last frame to video fails with `--xformers`: Triton does not compile the split-K kernel of `mslk` that xformers 0.0.36 picks for those shapes (`CompilationError`, seen with mslk 1.4.0, Triton 3.9.0 and torch 2.15). It does not depend on `--torch-compile`. PyTorch attention, the default, runs it.
* Video upscale for MiniMax H3 and LTX 2.5: the Video accordion has an Upscaler list, with the upscalers of hires fix, and Upscale by (1 to 4, 2 by default), `video_upscaler` and `video_upscale_by` in the API (`video_upscale_by` goes from 1 to 8, the bound of ComfyUI's ImageScaleBy, a request that names an upscaler without a factor takes 2, and a name that is not in `/sdapi/v1/upscalers` returns 422 before the generation). It runs on the decoded frames of each video before the mp4 is written, as ComfyUI's graphs chain ImageUpscaleWithModel and ImageScaleBy after the VAE decode: a spandrel model (ESRGAN, RealESRGAN, DAT, HAT and the other model upscalers) runs ImageUpscaleWithModel (tiles of 512 with an overlap of 32, halved when VRAM runs out, and before each chunk of frames the VRAM that ImageUpscaleWithModel estimates for it is freed) and then ImageScaleBy with lanczos to the factor when it is not the scale of the model, Lanczos and Nearest run ImageScaleBy, and other upscalers run frame by frame through their own upscale. At Upscale by 1 a model still runs, so a 1x model (denoise, deJPEG) cleans the video at its size, while Lanczos and Nearest do nothing. The audio goes into the mp4 unchanged, and the gallery and the PNG show frame 0 of the upscaled video. The infotext adds `Video upscaler` and `Video upscale by` only when the upscale ran: a still image with 1 frame is not upscaled, and a generation that is interrupted or skipped before or during the upscale keeps the decoded frames and records neither. Pasting the parameters of a video without them sets Upscaler back to None and Upscale by to 2. The frames go through in chunks of 8 and are kept as uint8, so RAM holds the upscaled video once (121 frames of 1280x720 are about 1.3 GB at 2x and about 21 GB at 8x). A side that the factor makes odd is rounded down to even, as the yuv420p of the mp4 needs. In the tests on CPU, with a stand-in spandrel model, the frames are identical bit for bit to ComfyUI's ImageUpscaleWithModel followed by ImageScaleBy, and Lanczos and Nearest to ImageScaleBy. It is not verified yet on GPU or with the files of real upscalers.
* RTX Video Super Resolution is an optional upscaler, in the upscaler lists and for the frames of a video: with the `nvidia-vfx` package (0.2.0.0 or later, NVIDIA Maxine Video Effects, which needs a CUDA 13 torch, an RTX GPU and the driver NVIDIA asks for) installed in the venv and a CUDA backend device, it lists one upscaler per quality mode of the package, the list of Comfy-Org's RTX Video Super Resolution node: `RTX VSR BICUBIC` (bicubic without AI), `LOW` to `ULTRA`, and the `DENOISE_*`, `DEBLUR_*`, `HIGHBITRATE_*` and `STREAMING_*` modes. It makes the calls of that node: the output size rounded to a multiple of 8, denoise and deblur at the input size (for the frames of a video with Upscale by 1), 8-bit RGB and strength 1. As the node opens the effect for each run, the effect is loaded for one image or one video, kept while its frames go through, and closed when it is done. Without the package, or when the backend device is not CUDA (`--always-cpu` included), nothing is listed. An older `nvidia-vfx` is ignored with one warning in the log naming the version found and 0.2.0.0, as 0.1.0.1 gives black output on Linux. It is not verified yet: it has not run on a GPU with `nvidia-vfx` installed.
* Hires fix, img2img and inpaint on a video of MiniMax H3 or LTX 2.5, which are not supported, stop before sampling with a message such as `LTX-2 does not run hires fix, img2img or inpaint on a video: the request asks for hires fix with 121 frames, 1 frame makes a still image`. Before, nothing stopped them. A still image with 1 frame is not stopped.
* Krea2 generates natively from the UI and the API: txt2img, hires fix, LoRA and style reference. It loads the diffusion model from `models/diffusion_models`, shown in the checkpoint list as `[Krea2]`: the Turbo files `krea2_turbo_nvfp4` and `krea2_turbo_bf16` and the Raw file `krea2_raw_bf16`. It loads the Qwen3-VL 4B text encoder `qwen3vl_4b_fp8_scaled` from `models/text_encoders` with ComfyUI's Krea2 text encoder type, and the Qwen Image VAE `qwen_image_vae` from `models/VAE`. Notices call the family Krea 2.
* Krea2 variants are detected from the file name of the diffusion model: `turbo` and `raw`. The Variant list or `variant` in the API chooses one by hand, and a name with neither runs with the Turbo settings. Turbo defaults: 8 steps, CFG 1, Euler, Simple and a fixed mu of 1.15, the one of the model class. Raw defaults: 52 steps and CFG 4.5, with the mu by resolution. "Family defaults" puts back the defaults of the variant. Width and height are multiples of 16.
* Krea2 Raw takes its mu from the image size with the formula of upstream Krea 2: mu grows in a straight line with the number of 16x16 pixel tokens of the image, from 0.5 at 256x256 to 1.15 at 1280x1280, and follows the same line outside that range, so 512x512 gives 0.58125 and 1024x1024 gives 0.90625. It applies through ComfyUI's ModelSamplingFlux with that mu as both shifts. The Family accordion shows a "Mu by resolution" checkbox, checked with Raw and hidden with Turbo, and `mu_by_resolution` in the API does the same. While it is on, the mu of the size replaces the Shift slider, with a notice when the shift sent differs from it and from 1.15. To set a mu by hand, turn it off. `mu_by_resolution: true` with Turbo does not apply, with a notice. The infotext records `Mu` when it differs from 1.15.
* Hires fix with Krea2 Raw samples the second pass at the mu by resolution of its own size and adds `Hires Mu` to the infotext, while `Mu` keeps the one of the first pass. A script that replaces the model sampling keeps it in the second pass too. With Turbo or with `mu_by_resolution: false` both passes keep the same mu.
* The prompt reaches the Krea2 text encoder as written, as with MOSS-Image.
* Krea2 style reference: up to three reference images in the Reference images slots of txt2img and img2img, or `reference_images` in the API, go through ComfyUI's Qwen image edit plus encode (TextEncodeQwenImageEditPlus, `qwen_edit_plus`) and then ComfyUI's reference latents method (FluxKontextMultiReferenceLatentMethod, `style_ref`) at `index_timestep_zero`, both on by default in every variant. Load the style LoRA with its tag, `<lora:krea2_style_reference:1>`. `"recipes": {"style_ref": "index"}` chooses another method among the ones of the node, `"style_ref": null` keeps the reference latents with no method, and `"qwen_edit_plus": null` ignores the reference images with a notice. Without reference images the prompt is encoded as plain text.
* Krea2 Raw with the turbo LoRA: `<lora:krea2_turbo_lora_rank_64_bf16:1>` in the prompt of a Raw diffusion model, with 8 steps, CFG 1 and `mu_by_resolution: false` in the request, samples as ComfyUI's graph with the LoRA on the Raw model. In the UI, the `turbo` variant in the Variant list and "Family defaults" give those settings.
* Krea2 is identical to ComfyUI bit for bit in txt2img with the Turbo nvfp4 file at 512x512 and 1024x1024, the Turbo bf16 file and the Raw bf16 file with the mu by resolution, style reference with one reference image and the style LoRA on the Turbo nvfp4 file, and the turbo LoRA on Raw.
* Known conditions for Krea2: with reference images and a CFG above 1, as Raw has by default, the negative prompt is encoded with the reference images and the method, where ComfyUI's graph zeroes it out with ConditioningZeroOut. No verified case covers it, because the style reference case runs at CFG 1. The hires mu comes from the size of the latent the second pass samples, after the crop of A1111, and no verified case covers hires fix. The Raw hint declares the turbo LoRA with the Turbo settings as `recipe_lora`, data that nothing reads yet: the tag alone leaves Raw at 52 steps, CFG 4.5 and the mu by resolution, so the request or the Variant list sets them. A reference latents method that is not one of the node choices stops before the encode with `recipe style_ref: reference_latents_method takes one of offset, index, uxo/uno, index_timestep_zero, index_timestep_zero_isolated, index_timestep_zero_text_start, not 'index_timestep_zer0'`.
* Flux2 generates natively from the UI and the API with bf16 and GGUF weights: txt2img and LoRA, verified with Flux.2 Klein 4B. It loads the diffusion model from `models/diffusion_models`, shown in the checkpoint list as `[Flux2]`: `flux-2-klein-4b` in bf16 and `flux-2-klein-4b-Q4_K_M.gguf`. It loads the Qwen3 4B text encoder `qwen_3_4b` from `models/text_encoders` with ComfyUI's Flux.2 text encoder type, and the Flux.2 VAE `flux2-vae_small` from `models/VAE`. The canonical `flux2vae` has the same structure.
* Flux2 has no hints: no family defaults, variants or recipes, and no file named for the Automatic choice, so the Text Encoder and VAE settings, or `sd_text_encoder` and `sd_vae` in `override_settings`, choose the text encoder and the VAE. Klein 4B is distilled and is verified at 4 steps and CFG 1, set in the request.
* LoRA applies with its tag in the prompt to the bf16 and the GGUF weights of Flux2, verified with `flux2-klein-4b-lora-old-gods`.
* Flux2 is identical to ComfyUI bit for bit, with ComfyUI-GGUF for the GGUF file, in txt2img with the Klein 4B bf16 and Q4_K_M files and with the LoRA on the Q4_K_M file. Two runs on the same GPU give the same image in those three cases.
* Not verified yet for Flux2: img2img, inpaint, hires fix and ControlNet, and Klein 9B and Flux.2 dev, which take another text encoder.
* Image classes of the pinned ComfyUI that have no verification window get hints in `modules_forge/family_hints.py`. The `CLIPTYPE` table names ComfyUI's text encoder type for every image class whose text encoder ComfyUI builds by type: Chroma and Chroma Radiance, PixArt-alpha and PixArt-sigma, LongCat-Image, PixelDiT, Ideogram 4, Boogu, Mage-Flow, JoyImage, Qwen-Image, Qwen-Image 2.1, Fibo 2, Flux.3 and the HunyuanImage 2.1 refiner, which read one file differently by type, and SD3, HiDream-I1, Hunyuan-DiT, Kandinsky 5 image, NewBie on Lumina 2 and Stable Cascade, which read several files. Their hints give a label, the kind `image` for Qwen-Image, JoyImage, Ming-Image, Cosmos Predict2 text to image and the HunyuanImage 2.1 refiner (their latent format is a video one), and the text encoder and VAE files the Automatic choice takes, named as ComfyUI distributes them (`ae` for the Flux.1 VAE). The text encoder check of the role loader expects the encoder the type builds for the HunyuanImage 2.1 refiner (HunyuanImage's), and for `Lumina2` either Lumina 2's (one Gemma 2 2B file) or NewBie's (two files). They have no defaults, variants or recipes, except the defaults and variant of Flux.3.
* Pixel space classes (Z-Image pixel space, PixelDiT, Chroma Radiance, SenseNova U1.5) load by role without a VAE file: the role loader builds the pixel space VAE of ComfyUI's VAELoader.
* Text encoders of two, three or four files load from a folder in `models/text_encoders` that holds those files, as ComfyUI's Dual, Triple and Quadruple CLIP loaders: two for Flux.1, Kandinsky 5 image and NewBie, three for SD3 (`clip_l`, `clip_g` and `t5xxl`) and four for HiDream-I1 (`clip_l`, `clip_g`, `t5xxl` and `llama`). A GGUF text encoder in the folder counts as one of its files, as the `llama` of HiDream-I1. The Text Encoder setting lists such a folder as one choice, `TE: <folder> (L+G)`, `(L+G+T5)` or `(L+G+T5+Llama)` by the number of files. ComfyUI builds three files as SD3's encoder and four as HiDream-I1's whatever the type, so three files for a class other than SD3 or four for one other than HiDream-I1 stop with an error before loading. The infotext writes every file of the folder, joined by `+`, and pasting it back chooses the folder again.
* A HiDream-O1 file whose text encoder and VAE live inside its diffusion model, as `hidream_o1_image_dev_fp8_scaled`, is a checkpoint: it loads whole as in ComfyUI's checkpoint loader, without a text encoder or VAE file.
* Flux.3 names the files the Automatic choice takes, the text encoder `qwen3vl_4b_fp8_scaled` and the VAE `flux2-vae_small`, and has the defaults of the official Klein templates: Euler, Simple and mu ln(16), with 16 steps and CFG 1 for the distilled Klein and 50 steps and CFG 4 for the `base` variant, chosen by `klein-base` in the file name.
* New descriptor flag `smoke_verified`. It turns true for a class only after its smoke window: a short txt2img by role at a tiny size against ComfyUI with the same files. 28 image classes passed it with latents identical bit for bit to ComfyUI: Chroma, Chroma Radiance, LongCat-Image, PixelDiT, Ideogram 4, Mage-Flow, Qwen-Image 2.1, Qwen-Image, HunyuanImage 2.1, Cosmos Predict2 text to image, Ming-Image, OmniGen2, Lens, ERNIE-Image, Z-Image pixel space, Z-Image, Boogu Image Edit, JoyImage Edit, Fibo 2, Flux.1 dev, Kandinsky 5 image, NewBie on Lumina Image 2.0, AuraFlow, Flux.1 schnell, Hunyuan-DiT, PixArt-sigma, PixArt-alpha and Stable Diffusion 3.5 Medium. The others stay loads, not verified. A CPU test checks, from the headers and without loading weights, that their files on disk are detected as their class and that their text encoder files load as the encoder the family expects with the type of the hints, and it builds Flux.2 Klein and Z-Image on the meta device. `docs/supported_models.md` gives the status of each class and explains the flag.
* Video and audio classes of the pinned ComfyUI that have no verification window get the same hints. The `CLIPTYPE` table adds the WAN type for every Wan class (Wan 2.1, Wan 2.2 5B and 14B, VACE, Fun Control and Camera, speech to video, HuMo, Animate, SCAIL, WanDancer and the causal Wan), so a single `umt5_xxl` file loads Wan's text encoder instead of Mochi's, and the types of HunyuanVideo, HunyuanVideo 1.5, Kandinsky 5 video, LTX-Video, Mochi, CogVideoX, PAN 2, ACE-Step, MiniMax Music 3 and YuE2. Their hints give a label and the text encoder and VAE files the Automatic choice takes. Frames follow the rule of their latent format (4k+1 for Wan and HunyuanVideo, 6k+1 for Mochi, 8k+1 for Cosmos and LTX-Video), without a frame rate.
* The six audio families, Stable Audio Open, Stable Audio 3, ACE-Step 1.0 and 1.5, MiniMax Music 3 and YuE2, generate in txt2img and stop the same way in img2img and inpaint, with `native pipeline not implemented yet for audio models (<label>, <class>)` before the text encoder runs and before the init image goes through their VAE. ACE-Step 1.0, whose latent format is 2D, gets the kind `audio` by hint and samples as audio instead of as an image.
* 11 video classes passed their smoke window, a short video by role at a tiny size against ComfyUI, with latents identical bit for bit to ComfyUI: Wan 2.2 5B, Wan 2.2 14B, the causal Wan 2.1, Wan VACE, HunyuanVideo, HunyuanVideo 1.5, Kandinsky 5 video, Cosmos 1 text to video, Mochi 1, PAN 2 and LTX-Video. Their frames come from a lossy h264 encode. The other video classes keep `smoke_verified` false. In that window the audio classes, which had no pipeline yet, stopped with their message on the GPU as in the CPU test, which also checks from the headers that the files on disk are detected as their class and that their text encoder files load as the encoder the family expects with the type of the hints (for LTX-Video, the LTX-Video tokenizer).
* The native video families decode the whole video like ComfyUI's VAE Decode node and tile only when VRAM runs out, with ComfyUI's own fallback. LTX 2.5 keeps the tiled decode of its template: tiles of 512 px with an overlap of 64 px, 64 frames with a temporal overlap of 16. The smoke windows compared latents only, so the decoded frames have not been compared against ComfyUI yet, at the smoke sizes or above 512 px, and wait for a window.
* Classes of the pinned ComfyUI that the native path cannot run from a prompt are excluded explicitly: SAM 3 and SAM 3.1 (segmentation), RT-DETR v4 (object detection), Depth Anything 3 and Lotus (depth and normals), TRELLIS.2, Hunyuan3D 2.0, 2.1 and 2.0 mini and TripoSplat (3D), SV3D (multi-view), SeedVR2 (restoration), the Stable Diffusion x4 upscaler, RelayVSR on Wan 2.2 and HunyuanVideo 1.5 super-resolution (they need an input image, video or low resolution latent), FlowRVS on Wan 2.1 (video segmentation) and PiD (a decoder for the latent of another model). Their hints give a label, the kind `other` and the reason. With "List diffusion models as checkpoints" on, their files are left out of the checkpoint list, from `models/Stable-diffusion` too. Loading one of their files stops before reading the weights with `<file>: <label> (<class>): <what it is>, which reForge does not load`. A CPU test checks the reason for every class, the rejection and the checkpoint list with a TripoSplat header written by the test, and the rejection of the files of these classes on disk. SVD and Stable Zero123, which also need an input image, are not excluded: their tabs load them as before.
* SD3 and SD3.5 single-file checkpoints with the text encoders inside load whole through ComfyUI's checkpoint loader instead of being rejected. Before, the A1111 loader stopped them with `SD3 and other DiT checkpoints are not supported`, left over from the old reForge. The smoke window with Stable Diffusion 3.5 Medium passed and SD3 is marked `smoke_verified`.
* Smoke test of the image and video classes with files on hand: 28 image classes and 11 video classes generate at 64x64 (PixArt at 512x512) with latents identical to ComfyUI 026ed501 and are marked `smoke_verified` in the hints. The four audio classes tested stopped with a readable error, before the audio pipeline existed, and the 3D and depth checkpoints tested stay out of the checkpoint list like the other rejected classes.
* The smoke window of 4 December adds Hunyuan-DiT 1.0, SenseNova U1.5 (also with a LoRA) and Flux.3 (Klein int8 and bf16): their five cases generate identical bit for bit to ComfyUI and the three classes are marked `smoke_verified`. HiDream-O1 now loads as a checkpoint: its text encoder only tokenizes and has no parameters, which stopped the load with `IndexError: list index out of range`, and the Weights format leaves it out. The prompt K/V cache of its transformer is cleared at the start of every generation, so a repeated generation no longer reuses the K/V of the previous one. With that its generation was verified on 4 December, identical bit for bit to ComfyUI in both passes, and HiDream-O1 is marked `smoke_verified`.
* At CFG 1 ComfyUI's sampler does not evaluate the negative prompt, and the native families do the same: with CFG 1 (for LTX 2.5, video and audio CFG both 1), the default of Anima turbo, Krea2 Turbo, MiniMax H3, MiniMax H3 Image and LTX 2.5 distilled, the negative prompt has no effect.
* `AND` with weights that do not add up to 1 needs the negative prompt for the A1111 formula. At CFG 1, and when a CFG function replaces the formula (RescaleCFG, or the dual CFG of LTX 2.5 dev), the native families average the parts by their weights instead, with the notice `<family> averages the AND parts by their weights at CFG 1, which leaves the negative prompt out: the weights add up to <sum>` or `<family> averages the AND parts by their weights: a CFG function replaces the A1111 formula`.
* Advanced Model Sampling on a native family overrides the shift or mu only with a mode whose timestep scale is the one of the model class: Aura Flow or Flux on Anima and MOSS-Image (scale 1), SD3 on SD3 (scale 1000). Another mode is skipped with a notice such as `Advanced Model Sampling in SD3 mode has no effect on Anima: it would scale the timestep by 1000 and Anima uses 1, use the Aura Flow mode. Skipped`. The discrete and EDM modes are skipped on flow models, and every mode is skipped on MiniMax H3 and LTX 2.5, whose video and audio shifts it would replace.
* A diffusion model listed as a checkpoint is hashed like a checkpoint: its first load computes the sha256 of the whole file and caches it, which takes minutes on files of tens of GB. `--no-hashing` skips the hash, and the infotext then has no `Model hash`.
* PixArt-alpha and PixArt-sigma fail with `ZeroDivisionError` when width plus height is 520 px or less (256x256, for example), in reForge as in ComfyUI: the `base_size` of ComfyUI's PixArt rounds to 0 at those sizes. 512x512 runs.
* `--use-sage-attention` and `--use-sage-attention3` apply per model to the diffusion model of every family, loaded from a checkpoint or by role, through ComfyUI's per-model attention override, so the VAE and the text encoders keep the default attention. Before, only the UNet of a single-file checkpoint got sage and a family loaded by role never did. Inside the model, calls with an attention mask, grouped-query attention or a dtype other than fp16 and bf16 run the default attention with both flags, so OmniGen2 and Boogu (grouped-query attention) and Lens (it always passes a mask) stay on the default attention. With `--use-sage-attention` a head size above 128 also runs the default attention, so AuraFlow and Ideogram 4 (head size 256) stay on it. With `--use-sage-attention3` only head sizes 64 and 128 run sage 3, so AuraFlow, Ideogram 4, Lumina 2 and NewBie (96), the pixel blocks of PixelDiT (72) and the SD 1.5 UNet run the default attention, and ComfyUI's sage 3 also leaves sequences of 1024 tokens or fewer on it. PixArt, Hunyuan-DiT and ERNIE do not pass the override to their attention, so they get no override and a notice. A sage kernel error runs that call on the default attention. reForge logs it once, except with `--use-sage-attention3` without compile, where ComfyUI logs every failing call. With `--torch-compile` CUDA graphs are turned off only when the model has the sage override or the backend attention is sage, as on the SD UNet. Verified on the GPU on 4 December on Anima, MOSS-Image, MiniMax H3, LTX 2.5, Krea2 and Flux.2 Klein: every generated image has `Attention: sage` in the infotext, sage against pytorch eager gives a median of 24.2 dB on Anima, 33.2 on MOSS-Image, 22.3 on MiniMax H3, 20.9 on LTX 2.5, 28.3 on Krea2 and 32.1 on Flux.2 Klein, at most about 8 dB below xformers (Flux.2 Klein), and compile on sage behaves as compile on pytorch, with the same graph breaks.
* xformers and flash attention on a native family fall back to the default (pytorch) attention when the kernel raises, with one notice per model such as `Error running xformers attention: <error>, using pytorch attention instead.`, as LTX 2.5 first and last frame to video with `--xformers`, which failed with a Triton `CompilationError` from xformers. After the first error the model runs the default attention without retrying the kernel. It applies to the backend attention (`--xformers`, `--use-flash-attention`) and to the `Attention kernel` setting, a checkpoint that picks the attention of its layers (comfy_kitchen int8 or sol) keeps it with the backend attention and gets no fallback, the model keeps xformers or flash as its kernel, so the infotext does not change, and under torch.compile the kernel runs without the fallback as before. The SD UNet keeps its attention without the fallback. An out of memory error inside the kernel propagates and does not move the model to the default attention. Verified on the GPU on 4 December on LTX 2.5 first and last frame with `--xformers`: the Triton kernel of xformers 0.0.36 fails at the first step (`Block pointers have been removed in favor of the tensor descriptor API`), the notice is logged once, the model stays on the default attention and both passes are identical, without an HTTP 500.
* The setting `Attention kernel` (Settings, Optimizations) picks the attention of the diffusion model (UNet or DiT) per model: Automatic, pytorch, xformers, flash, sage or sage3. The VAE and the text encoders keep the default attention. Automatic follows the command line flags, another choice wins over `--use-sage-attention` and `--use-sage-attention3`. A kernel that is not available (xformers or flash not registered by ComfyUI, the sageattention package missing, sage3 without the sageattn3 package or a Blackwell GPU) falls back to Automatic with the notice `Attention kernel flash is not available, following the command line flags`, once per process. ComfyUI registers xformers only when reForge runs with `--xformers`, so without it the xformers choice falls back with a notice that says so. PixArt, Hunyuan-DiT and ERNIE keep the default attention with the notice naming the requested kernel. The kernel in use goes to the infotext as `Attention` when it is not the backend default (pytorch on NVIDIA, sub_quad on CPU), so images made with the default attention keep their infotext. Changing the setting reloads the model, and a cached checkpoint loaded with another value reloads when it becomes active again. With `--torch-compile` CUDA graphs are turned off only for the sage and sage3 kernels, a pytorch or xformers override keeps them, and the model runs eager when the kernel recorded on it is split or sub_quad, whichever flag chose it. The A1111 attention flags are no longer a silent no-op: `--opt-sdp-attention` and `--opt-sdp-no-mem-attention` pass `--use-pytorch-cross-attention` to the backend, `--opt-split-attention`, `--opt-split-attention-v1` and `--opt-split-attention-invokeai` pass `--use-split-cross-attention`, `--opt-sub-quad-attention` passes `--use-quad-cross-attention`. The backend takes a single attention flag, so only one is passed, in the A1111 order of preference (`--opt-split-attention`, `--opt-sdp-no-mem-attention`, `--opt-sdp-attention`, `--opt-sub-quad-attention`, `--opt-split-attention-v1`, `--opt-split-attention-invokeai`), and none when `--xformers`, `--attention-split`, `--attention-quad`, `--attention-pytorch` or `--use-flash-attention` already chooses the attention. The A1111 flags left out are ignored with a notice. Also `--disable-opt-split-attention`, `--sub-quad-q-chunk-size`, `--sub-quad-kv-chunk-size` and `--sub-quad-chunk-threshold` are ignored with a notice. Verified on the GPU on 4 December on SDXL and Anima: pytorch gives the same image and hash as Automatic, without `Attention`, sage and flash change the image and write `Attention: sage` and `Attention: flash`, each change reloads the model, and xformers without `--xformers` falls back with its notice.
* Three settings in Settings, Optimizations drive torch.compile without a restart, applied at the next generation. Nothing compiles at load: before each batch, after the model reload and before the LoRA clone, the base UNet patcher gets the compile wrapper, loses it or gets a new one, and its clones inherit it. `torch.compile` (Command line, on, off) compiles the diffusion model from the next generation, Command line follows `--torch-compile`. Off removes the wrapper without reloading and logs `torch.compile: off in Settings, the model runs eager` once. `torch.compile mode` (Command line, default, max-autotune-no-cudagraphs, reduce-overhead) picks the mode of the inductor backend, Command line follows `--torch-compile-mode`, and CUDA graphs stay off without `--torch-compile-cudagraphs` as with the flag. A new mode replaces the wrapper with a new lazy torch.compile without reloading, logs `torch.compile: <mode> from the next step`, and the first generation with it compiles. A model compiles without a reload only when it was loaded with compile support: classic (not dynamic VRAM) with ordinary weights. A family loaded by roles is built with ordinary weights and without dynamic VRAM only when compile is on at load, so eager loads do not change. A single-file checkpoint follows the same rule: with compile on at load its UNet loads without dynamic VRAM and with ordinary weights, also when it loads during a generation (refiner, hires checkpoint), and its text encoder and VAE load as without compile. Turning `torch.compile` on (or Command line with `--torch-compile`) reloads the active model once when it was loaded without compile support, and that load skips dynamic VRAM also when the server runs it. A cached checkpoint reloads on the same rule when it becomes active again, and a model with compile support never reloads for these settings. Without compile support the log says `torch.compile is on in Settings but this model was loaded without compile support (dynamic VRAM or weights built for eager): reload it to compile` and the model runs eager. A model with compile support moves its weights outside inference mode also while the wrapper is off, so turning compile off and on again does not break its ordinary weights. `Run the compiled model eager for this generation` runs the eager code of a compiled model while it is on, without recompiling or reloading. When the diffusion model is compiled the infotext records `Compile` with the mode (`cudagraphs` with that backend), `eager (<reason>)` when every call of the batch ran without compile (this setting, block modifiers, a partially loaded model or weight wrapper patches), or `<mode>, partly eager (<reason>)` when only some did, as a hires pass that runs partially loaded. params.txt, written before the first step, follows the eager setting of the generation. A model that runs without the wrapper adds nothing, so its infotext does not change. Verified on the GPU on 4 December on Anima, with a classic server (settings check 12 of 12) and with dynamic VRAM (8 of 8).
* Flash attention with torch.compile works on Krea2 and Flux.2 Klein: reForge registers a fake kernel for `comfy::flash_attn` that keeps the strides of q (upstream PR #15044 pending), the inductor cache moves to `cache/inductor-2` and the old `cache/inductor` can be deleted, a cache set with `TORCHINDUCTOR_CACHE_DIR` does not move and has to be cleared. Verified on the GPU on 4 December in mode `default`: no `AssertionError`, Flux.2 Klein gives the same images with flash as with xformers (29.5 and 31.2 dB against eager, measured before `emulate_precision_casts`), and Krea2 stays at a median of 31.0 dB against eager, within the range xformers gives under compile (median 30.0 dB).
* More torch.compile settings in Settings, Optimizations, applied at the next generation without a reload, each Command line follows its flag: `torch.compile backend` (inductor or cudagraphs), `torch.compile mode` with the five inductor modes of torch 2.15 (default, lite, reduce-overhead, max-autotune, max-autotune-no-cudagraphs), `torch.compile CUDA graphs` (on, off, CUDA graphs of inductor in any mode, reduce-overhead and max-autotune use theirs only with it on), `torch.compile static shapes` (on, off) and `torch.compile inductor options` (epilogue_fusion, max_autotune, fallback_random, shape_padding, trace.enabled, trace.graph_diagram), which are enabled in addition to the `--torch-compile-*` flags. `lite`, also `--torch-compile-mode lite`, keeps most ops eager and skips the inductor passes: the numerics closest to eager, with little speedup. A torch without lite compiles with default and a warning. A change of any of them rebuilds the compile wrapper at the next generation. The sage guard does not change: with sage attention inductor turns CUDA graphs off with the same warning, which names the Settings radio when that turned them on or off, and the cudagraphs backend runs eager, also dropping a wrapper compiled before the switch. The infotext `Compile` appends ` cudagraphs` when an inductor mode runs with CUDA graphs and ` static` with static shapes, for example `max-autotune-no-cudagraphs static`. Verified on the GPU on 4 December on Anima with a classic server: settings check 20 of 20, and `lite` is identical bit for bit to eager on Anima and on the three Flux.2 Klein cases.
* torch.compile can keep the rounding points of eager: with the inductor option `emulate_precision_casts` the compiled model rounds to bf16 or fp16 where eager does instead of fusing across those casts in fp32. By default it follows the family, in every mode of the inductor backend: on for Flux.2 Klein (the `compile_emulate_precision_casts` hint in `modules_forge/family_hints.py`) and off for the rest. Measured on the GPU on 4 December against eager, it brings Flux.2 Klein about 6 dB closer with bf16 and 10 dB with GGUF Q4_K_M weights (mode `default`: bf16 35.5 to 41.8 dB, GGUF 31.5 to 41.2 dB, GGUF with a LoRA 39.7 to 39.6 dB, mode `max-autotune-no-cudagraphs`: bf16 39.8 to 43.4 dB, GGUF 34.1 to 42.7 dB) at the same speed (the same it/s as `default` without it, within run to run noise). In mode `default` it does not help the other families: Anima goes from a median of 27 to 25 dB, with turbo and hires 5 to 6 dB worse, and MOSS-Image is even, though it is about 2 dB better with it in `max-autotune-no-cudagraphs`. `--torch-compile-emulate-precision-casts` turns it on in every family and `--torch-compile-no-emulate-precision-casts` turns it off in every family, Flux.2 Klein included, faster in theory with numerics that drift from eager. The two flags cannot be combined. The setting `torch.compile emulate precision casts` (Command line, Automatic, on, off) does the same from Settings at the next generation without a reload: Automatic follows the family, Command line follows the flags and is Automatic without them, and a change of the value a model resolves to rebuilds its compile wrapper. The infotext adds ` emulate` to `Compile` when the model compiled with it, for example `Compile: default emulate`. The option is always passed explicitly, so `TORCHINDUCTOR_EMULATE_PRECISION_CASTS` no longer decides it. With it on, torch also points Triton at the libdevice of the CUDA toolkit (found through `CUDA_HOME`, `nvcc` on the PATH or `/usr/local/cuda`), so pow and erf match eager, and the Flux.2 Klein measurement ran with a toolkit. Without one Triton keeps its bundled libdevice, which can differ by one ULP in pow and erf, and reForge hides torch's warning about it. `TRITON_LIBDEVICE_PATH` picks the file. A compile with the option off, also Automatic on a family without the hint, restores Triton's bundled libdevice in a running server, unless the server started with `TRITON_LIBDEVICE_PATH`, so it compiles as a server that never turned the option on. With the cudagraphs backend the option does not apply and a change does not rebuild the wrapper. Flux.2 Klein is now `compile_verified` and compiles without the unverified notice.
* The A1111 CFG callbacks and `conditioning_modifiers` now run on the native families too: `on_cfg_denoiser`, the `conditioning_modifiers` of the model options (same 8 argument signature), the guider's `predict_noise`, `on_cfg_denoised` and `on_cfg_after_cfg`, in the order of the A1111 route, through a `PREDICT_NOISE` wrapper of the guider that also covers the recipe guiders (the dual CFG of LTX 2.5). On the native route `text_cond` and `text_uncond` are the guider's comfy conds (lists of cond dicts), not A1111 tensors, as `c` and `uc` of `process_before_every_sampling` already were, and `params.denoiser` exposes `step`, `steps`, `total_steps`, `p` and `inner_model`, with `step` counting model evaluations and `total_steps` doubled for second order samplers as on the A1111 route. With no callback and no modifier registered the wrapper only calls `predict_noise` and the latent is unchanged.
* `on_cfg_denoised` now fires on both routes, after `sampling_function` on the A1111 route and after `predict_noise` on the native one, with the denoised after CFG, and an `x` the callback sets replaces it. Before, no route fired it (Regional Prompter registers it in Latent mode).
* LoRA patches carry the LoRA file name: `UnetPatcher.add_patches` takes `filename` and `online_mode` as in Forge Neo and stores the file name as the 6th element of the new patch tuples, which ComfyUI does not read, and the Lora extension's `load_lora_for_models` passes the file name instead of handing it to ComfyUI as `lora_metadata`. LoRA Block Weight can then match the patches of several LoRAs to their files instead of their order. The strings extensions use to detect reForge (`git_tag()`, `versions_html()`, `forge_version.version`) and the hooks of each route are documented in `docs/extensions_contract.md`, and a test fails if a detection string changes.
* Wan Fun Control generates natively through the new video conditioning recipes, ComfyUI's nodes copied as they are: `wan_fun_control` (WanFunControlToVideo) is on by default for Wan Fun Control 2.1 and takes the control video and the first frame, and `wan22_fun_control` (Wan22FunControlToVideo) runs for the `fun_control` variant of Wan 2.2 5B, the class Wan 2.2 Fun Control 5B loads as, detected from the file name, and takes the control video and the first reference image. The recipe writes its values into the positive and the negative prompt once after the encode and gives the latent that is sampled, so a video with it takes a batch size of 1 and no prompt editing, both refused with an error. A latent trim the recipe returns runs as ComfyUI's TrimVideoLatent before the decode. The infotext records the recipe as `Wan recipe` with its arguments that differ from the node defaults, and an API request with that infotext gets them back in `recipes`. Wan Fun Control 2.1 defaults to 16 fps, 50 steps, CFG 6, Euler and Simple. Wan 2.1 Fun Control, with the control video alone and with a first frame, and Wan 2.2 Fun Control 5B with the `fun_control` variant are identical to ComfyUI bit for bit.
* New optional roles: a CLIP vision model from `models/clip_vision` (setting `sd_clip_vision`) loaded as ComfyUI's CLIPVisionLoader, and an audio encoder from `models/audio_encoders` (setting `sd_audio_encoder`) loaded as ComfyUI's AudioEncoderLoader. Automatic loads the one the family names, none when it names none. A family that declares them shows them in Model parts, and the request sets them in `override_settings` before its checkpoint loads. The audio encoder role is verified on the GPU with Wan 2.2 S2V and HuMo. No family declares a CLIP vision model yet and no recipe uses one.
* Typed API fields for the video conditioning recipes: `control_video`, `pose_video`, `face_video` and `background_video` (base64 video files read like ComfyUI's LoadVideo), `character_mask` (a base64 video or image) and `camera_pose` (one of the camera poses of ComfyUI's WanCameraEmbedding, another value is a 422). Bad base64 is a 422 with the field name, a file PyAV cannot read stops with the field name before the recipe runs, and a field the recipe of the family does not take is left out with a notice. Verified on the GPU: `control_video`, `pose_video`, `face_video`, `background_video`, `character_mask` and `camera_pose` are exercised by the Fun Control, Fun Camera, Animate, Animate 2 and SCAIL cases, which are identical to ComfyUI bit for bit.
* Wan Fun Camera 2.1 and 2.2 generate natively through the video conditioning recipe `wan_camera`, on by default: ComfyUI's WanCameraEmbedding and WanCameraImageToVideo copied as they are, the embedding given to WanCameraImageToVideo as `camera_conditions` as the template wires them. `camera_pose` comes from the API field (Static when the request leaves it out), `speed`, `fx`, `fy`, `cx` and `cy` are recipe arguments, and the first frame goes to `start_image`. The infotext records `Camera pose` when it is not Static, and an API request with that infotext gets it back. Wan 2.2 Fun Camera runs with the low noise expert only: the native path samples one diffusion model, so the high and low noise pair of the template is not supported. Both default to 16 fps, 50 steps, CFG 6, Euler and Simple, as Wan Fun Control. Wan 2.1 Fun Camera, with the Pan Left pose and with a pose from the scalar arguments, and Wan 2.2 Fun Camera low noise with Zoom In are identical to ComfyUI bit for bit, with `Camera pose` in the infotext.
* Wan 2.2 S2V, HuMo and WanDancer generate natively through the video conditioning recipes `wan_s2v`, `wan_humo` and `wan_dancer`, on by default, ComfyUI's nodes copied as they are. `wan_s2v` runs AudioEncoderEncode into WanSoundImageToVideo and `wan_humo` AudioEncoderEncode into WanHuMoImageToVideo, with the first reference audio of the request read like ComfyUI's LoadAudio, the audio encoder of its role and the first reference image, and the control video for S2V. `wan_dancer` runs WanDancerEncodeAudio, which reads the audio itself with no audio encoder, into WanDancerVideo, with the first frame as its start image and `video_frames` (by default the frames of the request) and `audio_inject_scale` as recipe arguments. No node changes the length of the video: the frames of the request set it, and WanDancer derives the fps the model gets from the length of the audio and `video_frames`. Without an audio encoder S2V and HuMo run without audio, and a reference audio is left out with a notice. S2V defaults to 16 fps, 40 steps and CFG 4.5, HuMo to 25 fps, 30 steps and CFG 6 and WanDancer to 30 fps, 25 steps and CFG 5, all with Euler and Simple. Wan 2.2 S2V and HuMo are identical to ComfyUI bit for bit. WanDancer gives the same output as ComfyUI with the test case, all NaN with a 1 s test audio at 160x256 with the global fp8 file, and is not verified with real music.
* The audio encoder role has a default file: the hints of Wan 2.2 S2V and HuMo declare it, `wav2vec2_large_english_fp16` and `whisper_large_v3_fp16`, Automatic loads that file from `models/audio_encoders`, or none with a notice when it is not there, and Model parts and the infotext show it. A video conditioning recipe that takes the audio encoder gets the loaded one as it gets the VAE. The recipe functions of reForge that chain copied nodes (`wan_camera_image_to_video`, `wan_s2v`, `wan_humo` and `wan_dancer`) are in `tools/comfy_contract.json` as entries of kind `local`, with the hash of their source and the copies they call: `tools/recipes_check.py` fails when the source changes, when a call is not a copy in the contract or is not made, or when the entry is also registered as a copy, and `tools/comfy_sync.py check` counts them in its summary. Verified on the GPU: with the audio encoder on Automatic, S2V and HuMo load `wav2vec2_large_english_fp16.safetensors` and `whisper_large_v3_fp16.safetensors`, and the infotext shows them as `Audio encoder`.
* Wan 2.2 Animate, Wan Animate 2, SCAIL and SCAIL 2 generate natively through the video conditioning recipes `wan_animate` (WanAnimateToVideo), `wan_animate2` (WanAnimate2ToVideo) and `wan_scail` (WanSCAILToVideo, for SCAIL 2 too), ComfyUI's nodes copied as they are, each on by default for its classes. They take the first reference image of the request and `pose_video`, Animate also `face_video`, `background_video` and `character_mask`. One segment: no `continue_motion`, `previous_frames`, clip vision, Animate 2 cache, second pose prompt of Animate 2 (the positive prompt takes its place, as in the node) or SCAIL 2 identity masks. The node scalars are recipe arguments with the node defaults: `continue_motion_max_frames` and `video_frame_offset` for Animate, `pose_strength`, `pose_start_percent`, `pose_end_percent`, `reference_image_strength` and `video_frame_offset` for Animate 2, `replacement_mode`, `pose_strength`, `pose_start`, `pose_end`, `previous_frame_count` and `video_frame_offset` for SCAIL. Animate and Animate 2 return the latent frame of the reference as `trim_latent`, cut like TrimVideoLatent before the decode, so the video has the frames of the request. A pose window narrower than 0 to 1 splits each cond in sampling ranges as the nodes do: a prompt with AND refuses it with an error. The four classes default to 4k+1 frames at 16 fps, Euler and Simple, SCAIL and SCAIL 2 to sides in steps of 32, and the SCAIL 2 weights in nvfp4 and mxfp8 run natively on a Blackwell GPU. The recipe functions `wan_animate_to_video`, `wan_animate2_to_video` and `wan_scail_to_video` are in `tools/comfy_contract.json` as entries of kind `local` that call the copied node bodies. Wan 2.2 Animate, Wan Animate 2, SCAIL and SCAIL 2 are identical to ComfyUI bit for bit in 9 cases.
* `character_mask` is read as a mask: 1 minus the alpha channel, as the MASK of ComfyUI's LoadImage, when the alpha varies over the file, else the luminance of each frame as LoadVideo reads it, with the ITU-R 601 weights. An alpha with one value, as in an opaque file or a palette PNG without transparency, holds no mask and gives the luminance. A single image is repeated over the frames by WanAnimateToVideo. `modules_forge.media.read_video` returns the alpha channel with `with_alpha`. Verified on the GPU through the Animate cases, identical to ComfyUI bit for bit, with an 8 bit mask with a constant alpha read by its luminance.
* Wan Fun Control generates video natively from the API: text to video with a control video, `control_video` in the API, with or without a first frame, with Wan Fun Control 2.1 and Wan 2.2 Fun Control 5B. Wan 2.1 runs the `wan_fun_control` recipe (ComfyUI's WanFunControlToVideo) with the control video and the first frame, and Wan 2.2 5B runs `wan22_fun_control` (Wan22FunControlToVideo) through its `fun_control` variant, detected from the file name, with the control video and the first reference image. Wan Fun Control 2.1 defaults to 16 fps, 50 steps, CFG 6, Euler and Simple. Wan Fun Control is identical to ComfyUI bit for bit in Wan 2.1 Fun Control with the control video alone and with a first frame, and in Wan 2.2 Fun Control 5B with the `fun_control` variant. The control video, pose video, face video, background video, character mask, camera pose and reference audios are API fields: the UI has no control for them yet, it provides the prompt, the first frame and the reference images.
* Wan Fun Camera generates video natively from the API: text to video with a camera pose, `camera_pose` in the API (Static when the request leaves it out), and a first frame, with Wan 2.1 Fun Camera and the low noise expert of Wan 2.2 Fun Camera. It runs the `wan_camera` recipe, ComfyUI's WanCameraEmbedding into WanCameraImageToVideo, with `speed`, `fx`, `fy`, `cx` and `cy` as recipe arguments, and the infotext records `Camera pose`. Both default to 16 fps, 50 steps, CFG 6, Euler and Simple. Wan Fun Camera is identical to ComfyUI bit for bit in Wan 2.1 Fun Camera with the Pan Left pose and with a pose from the scalar arguments, and in Wan 2.2 Fun Camera low noise with Zoom In.
* Wan 2.2 S2V generates video natively from the API: speech to video from the first reference audio, `reference_audios` in the API, and the first reference image, and it also takes `control_video`. It runs the `wan_s2v` recipe, ComfyUI's AudioEncoderEncode into WanSoundImageToVideo, with the audio encoder `wav2vec2_large_english_fp16` that Automatic loads from `models/audio_encoders`. Wan 2.2 S2V defaults to 16 fps, 40 steps, CFG 4.5, Euler and Simple. Wan 2.2 S2V is identical to ComfyUI bit for bit in speech to video with a reference audio and a reference image.
* HuMo generates video natively from the API: video from text, the first reference image and the first reference audio, `reference_audios` in the API. It runs the `wan_humo` recipe, ComfyUI's AudioEncoderEncode into WanHuMoImageToVideo, with the audio encoder `whisper_large_v3_fp16` that Automatic loads from `models/audio_encoders`. HuMo defaults to 25 fps, 30 steps, CFG 6, Euler and Simple. HuMo is identical to ComfyUI bit for bit in video from text, a reference image and audio.
* Wan Animate and Animate 2 generate character animation natively from the API: from the first reference image and `pose_video`, Animate also with `face_video`, `background_video` and `character_mask`. They run the `wan_animate` and `wan_animate2` recipes, ComfyUI's WanAnimateToVideo and WanAnimate2ToVideo, in one segment, with the node scalars as recipe arguments with the node defaults. The pose and face videos come preprocessed: reForge runs no pose or face detection. Both default to 4k+1 frames at 16 fps, Euler and Simple. Wan Animate and Animate 2 are identical to ComfyUI bit for bit in Animate with a reference image, a pose video, a face video and a character mask, also with CFG and without the face video, and in Animate 2, also with its scalars.
* SCAIL and SCAIL 2 generate character animation natively from the API: from `pose_video` and the first reference image. They run the `wan_scail` recipe, ComfyUI's WanSCAILToVideo, in one segment and without the SCAIL 2 identity masks, with the node scalars as recipe arguments with the node defaults. Both default to 4k+1 frames at 16 fps, Euler and Simple, with sides in steps of 32, and the SCAIL 2 weights in nvfp4 and mxfp8 run natively on a Blackwell GPU. SCAIL and SCAIL 2 are identical to ComfyUI bit for bit in SCAIL, also with its scalars, and in SCAIL 2, also with the replacement mode.
* Audio families can generate natively from txt2img once their hints declare an `audio_latent` recipe, a copy of the empty latent node of the family, which takes the duration in seconds and the batch size and no width or height. The main VAE of the family decodes the audio with ComfyUI's VAEDecodeAudio, and each sample gives a flac file with the infotext, saved next to its image and sent in `audios` by the API, and a waveform image of 1024x256 that goes to the gallery and the PNG like any image: the min and max of the channel mean per column, drawn without antialiasing, the same bytes for the same audio. Scripts see 1024x256 as the size. Audio classes whose hints declare none still stop before the text encoder, and img2img and inpaint of an audio family stop with the same message. Verified on the GPU: the six audio families decode a waveform identical to ComfyUI bit for bit, and the full regression of SD1, SD2, SDXL and the native families before them did not change.
* New API fields `duration` (seconds above 0, the duration of the family defaults without it) and `lyrics` (text) for the audio families, and an Audio accordion with Duration and Lyrics, shown only for them, with the width and height sliders hidden. The infotext of an audio family writes `Duration` when the request sets it, `Audio duration` (the length of the decoded audio in seconds with two decimals), `Sample rate` and `Lyrics` (quoted on one line), and no `Size`. Duration and Lyrics paste back. Hires fix on an audio family is skipped with a notice and listed in `No effect on this family`. An audio family encodes the prompt as one text: prompt editing and `AND` stop with an error before the text encoder runs, and `BREAK` stays in the text. Verified on the GPU through the API: `duration` and `lyrics` in the audio cases, identical to ComfyUI bit for bit, with `Duration`, `Audio duration`, `Sample rate` and `Lyrics` in the infotext. The Audio accordion of the UI was not among the cases.
* A family hint can declare `negative_cond: 'zero'`: the negative is the prompt conditioning zeroed by ComfyUI's ConditioningZeroOut, copied as it is, and the negative prompt is not encoded. A negative prompt that is not empty gets a notice and `No effect on this family: Negative prompt` in the infotext. ACE-Step 1.0, ACE-Step 1.5, MiniMax Music 3 and YuE2 declare it. Verified on the GPU: ACE-Step 1.0, ACE-Step 1.5, MiniMax Music 3 and YuE2 are identical to ComfyUI bit for bit with the zeroed negative.
* LCM is offered to the native families, as `lcm` of ComfyUI's sampler list. Before, it was left out with the A1111 timestep samplers. Verified on the GPU: Stable Audio 3 with LCM is identical to ComfyUI bit for bit.
* Gradient Estimation CFG++, SEEDS 2 DP, SEEDS 3 DP, SA-Solver, SA-Solver-Pece, DPM++ SDE CFG++ and Euler A2 are offered to the native families, the first five as ComfyUI's `gradient_estimation_cfg_pp`, `seeds_2`, `seeds_3`, `sa_solver` and `sa_solver_pece`, and the last two, which ComfyUI does not have, as reForge's own samplers with their settings. With them the 13 samplers of the Forge Neo extension `sd_forge_neo_extra_samplers` are on every family. The API and pasted infotext also take a sampler by its aliases, among them the ComfyUI names and the Forge Neo labels (SEEDS 2, SA Solver, Res Multistep A), where an alias gave the default sampler before. SD1, SD2 and SDXL keep their samplers and pixels.
* The native sampling passes the `downscale_ratio_temporal` of an empty latent node to ComfyUI's `fix_empty_latent_channels` as ComfyUI's KSampler does, once per sub-batch, so a latent made for another temporal ratio is resized in time as in ComfyUI. Latents without it sample as before. Verified on the GPU: Stable Audio 3, whose latent goes from 64 to 256 channels this way, is identical to ComfyUI bit for bit.
* The native DPM++ SDE, DPM++ 2M SDE and DPM++ 3M SDE samplers now draw the Brownian noise of ComfyUI. A1111 replaces torchsde's noise function at import with the WebUI's `randn_source` generator (GPU by default) for its own SDE samplers and their seeds, which also reached the native route, so these three samplers gave other samples than ComfyUI's KSampler with the same seed (Stable Audio Open with DPM++ 3M SDE and Exponential, PSNR 9.7 dB against ComfyUI, while Euler and LCM matched bit for bit). The native route now samples with torchsde's own CPU generator, as ComfyUI does, and the WebUI samplers of SD1, SD2 and SDXL keep A1111's noise and seeds. Verified on the GPU: Stable Audio Open with DPM++ 3M SDE and Exponential is now identical to ComfyUI bit for bit. Also verified on the GPU in the native sampling mode of SD1.5 (`v1-5-pruned-emaonly`) and SDXL (NoobAI-XL v-pred with ztsnr) with DPM++ 2M SDE and the Automatic schedule, 8 steps and CFG 5: identical to ComfyUI bit for bit. So in the native sampling mode (`sampling_host_mode` native) of SD1, SD2 and SDXL, DPM++ SDE, DPM++ 2M SDE and DPM++ 3M SDE now give other samples than before with the same seed, those of ComfyUI, while the WebUI samplers of the default mode do not change.
* Hidden option `--dump-native-audio <folder>`: each audio sample of a native family is also saved there as safetensors with the float waveform `[channels, samples]` (`waveform`) and the sample rate (`sample_rate`), named `native_audio-<position in the request>-<seed>.safetensors`, for comparisons without the loss of the flac. Without it nothing is written. Verified on the GPU: the waveforms of the audio cases compared against ComfyUI are the ones it saved.
* Stable Audio Open generates audio natively from txt2img, with the text encoder `t5-base` that Automatic loads from `models/text_encoders` by its hints and the negative prompt encoded as text. Its `sa_latent` recipe, ComfyUI's EmptyLatentAudio copied as it is, makes the latent from the duration of the request. The optional `sa_conditioning` recipe, ComfyUI's ConditioningStableAudio copied as it is and off by default, sets `seconds_start` (0 by default) and `seconds_total` (by default the seconds of the latent) on the positive and the negative before sampling, and the infotext records it as `Audio conditioning recipe` with the arguments of the request, `seconds_start` only when it is not 0, which paste back. Stable Audio Open defaults to 50 steps, CFG 4.98, DPM++ 3M SDE (ComfyUI's `dpmpp_3m_sde`: the sampler of ComfyUI's audio example without its GPU noise) and Exponential, and 47.6 seconds. Verified on the GPU: Stable Audio Open 1.0 with `t5-base` is identical to ComfyUI bit for bit in the final latent and the decoded waveform, 10 s, two runs, with 50 steps, CFG 4.98, DPM++ 3M SDE and Exponential, and also with Euler and Simple and with CFG 1.
* Stable Audio 3 generates audio natively from txt2img, with the text encoder `t5gemma_b_b_ul2` that Automatic loads from `models/text_encoders` by its hints and the negative prompt encoded as text. It runs the same `sa_latent` recipe, and as in ComfyUI `fix_empty_latent_channels` turns its 64 channels at the temporal ratio 2048 into the 256 channels and half the length of the Stable Audio 3 latent. Stable Audio 3 defaults to 8 steps, CFG 1, LCM and Simple, as ComfyUI's Stable Audio 3 blueprint, and 120 seconds, the duration of the small music model card. Verified on the GPU: Stable Audio 3 small music with `t5gemma_b_b_ul2` is identical to ComfyUI bit for bit in the final latent and the decoded waveform, 10 s, two runs, with 8 steps, CFG 1, LCM and Simple.
* ACE-Step 1.0 generates music natively from txt2img and the API. The `ace_encode` recipe runs ComfyUI's TextEncodeAceStepAudio with the prompt as the tags, `lyrics` as the lyrics and `lyrics_strength` as its argument, 1.0 by default, `ace_latent` makes the `[B, 8, 16, T]` latent of EmptyAceStepLatentAudio from `duration`, and `ace_tonemap`, on by default, applies ComfyUI's LatentOperationTonemapReinhard to the CFG of the model through LatentApplyOperationCFG, with `multiplier` as its argument, and `"ace_tonemap": null` turns it off. The negative is the zeroed prompt, ComfyUI's ConditioningZeroOut, so the negative prompt is ignored with a notice, and the MusicDCAE VAE of the checkpoint decodes the audio at 44100 Hz. ACE-Step defaults to the official ACE-Step workflow of ComfyUI: 50 steps, CFG 5, Euler and Simple, shift 5 and 120 s. The infotext records `Audio encode recipe`, with its arguments that differ from the defaults, and `Audio CFG recipe`, and an API request with that infotext gets them back in `recipes`. img2img and inpaint stop as for the other audio families. Verified on the GPU: identical to ComfyUI bit for bit in the final latent and the decoded waveform, 10 s, two runs, with tags alone, with lyrics, with `lyrics_strength` 0.5 and with the tonemap off, at 30 steps, CFG 5, Euler, Simple and shift 5.
* ACE-Step 1.5 generates music natively from txt2img and the API. The `ace15_encode` recipe runs ComfyUI's TextEncodeAceStepAudio15 with the prompt as the tags, `lyrics` as the lyrics, `duration` as its duration and the seed of the request, the first of the batch as in the sampling, as the seed of its language model, and a batch of one prompt encodes once, as ComfyUI's single text encode node does. Its arguments are `bpm`, `timesignature` (`2`, `3`, `4` or `6`, as text), `language`, `keyscale`, `generate_audio_codes`, `cfg_scale`, `temperature`, `top_p`, `top_k` and `min_p`, with the node defaults (for `timesignature` and `keyscale`, which have none, the first option of the node: `2` and `C major`), and a value outside the choices of the node is an error. The seed and the duration are not recipe arguments: an audio encode recipe whose function takes `seed` or `duration` gets them from the request, and a duration that is not above 0 stops before the text encoder runs. `ace15_latent` makes the `[B, 64, T]` latent of EmptyAceStep15LatentAudio from the same duration, with its temporal ratio 1764, and `seconds` given to it without a duration is also the duration of the encode. The negative is the zeroed prompt, ComfyUI's ConditioningZeroOut, so the negative prompt is ignored with a notice, and the VAE `ace_1.5_vae` decodes the audio at 48000 Hz. The text encoder is the folder of its two Qwen3 files in `models/text_encoders`, for example `TE: ace15_qwen_06b_17b (L+G)` with `qwen_0.6b_ace15` and `qwen_1.7b_ace15`, chosen in the Text Encoder setting and loaded with ComfyUI's `ace` type. ACE-Step 1.5 defaults to ComfyUI's Text to Audio (ACE-Step 1.5) blueprint: 8 steps, CFG 1, Euler and Simple and 120 s, and its ModelSamplingAuraFlow shift 3 is the one of the class. The infotext records `Audio encode recipe`, with its arguments that differ from the defaults, and an API request with that infotext gets them back in `recipes`. img2img and inpaint stop as for the other audio families. Verified on the GPU with ACE-Step 1.5 turbo: identical to ComfyUI bit for bit in the final latent and the decoded waveform, 10 s, two runs, without and with audio codes, with `bpm`, `timesignature`, `language` and `keyscale` set and in a batch of two, at 8 steps, CFG 1, Euler and Simple.
* MiniMax Music 3 generates music natively from txt2img and the API, with the text encoder `minimax_music3_text_encoder_pruned_int8_convrot` that Automatic loads from `models/text_encoders` with the MiniMax type of its hints and the VAE `minimax_music3_dav`. The `minimax_music_encode` recipe runs ComfyUI's MiniMaxMusic3TextEncode with the prompt as the caption, `lyrics` as the lyrics, `duration` as `max_duration` and the seed of the request for its language model, the seed the sampling also takes, and with `cfg_scale` 1.7 and `top_k` 50 as its arguments, the values of ComfyUI's MiniMax Music 3 blueprint. The language model can end the song before `max_duration`, and as in ComfyUI the seconds it returns, not the duration of the request, make the latent of `minimax_music_latent`, EmptyMiniMaxMusic3LatentAudio, so `Audio duration` gives the length it chose. The native path gives an audio encode recipe the seed and the duration of the request when it takes them, and the seconds it returns go to the audio latent recipe in place of the duration. The negative is the zeroed prompt, ComfyUI's ConditioningZeroOut, which zeroes its `conditioning_scale` too, so the negative prompt is ignored with a notice, and the audio decodes at 44100 Hz without tiles. MiniMax Music 3 defaults to the blueprint: 30 steps, CFG 1.7, Euler and Simple, and 60 s. The infotext records `Audio encode recipe` with its arguments that differ from the defaults, and an API request with that infotext gets them back in `recipes`. `minimax_music_encode` cannot be turned off: a request that sets it to null or false stops with an error before the text encoder runs, since the model needs the `conditioning_scale` the node adds. img2img and inpaint stop as for the other audio families. Verified on the GPU: identical to ComfyUI bit for bit in the final latent and the decoded waveform, with a `duration` of 10 s, two runs, with a caption and with a caption and lyrics, at 30 steps, CFG 1.7, Euler and Simple.
* YuE2 generates songs natively from txt2img and the API, with the text encoder and the VAE of its checkpoint, which Automatic takes. The `yue2_encode` recipe runs ComfyUI's YuE2GenerateMusic with the prompt as the style, `lyrics` as the lyrics, `duration` as `max_duration` and the seed of the request for its language model, the seed the sampling also takes, and with `mode` (`full` or `melody`), `temperature` 1.0, `top_p` 0.95, `top_k` 100, `repetition_penalty` 1.2 and `abc` (empty), the defaults of the node, and `cfg_scale` (null) as its arguments. An empty `abc` turns the ABC mode of the node off, and a null `cfg_scale` takes the value the node gives a graph that leaves it out, 1.01 without ABC and 1.0 with it, while the widget of the node starts at 1.0. The ABC planning of ComfyUI's YuE2 blueprint, YuE2GenerateABC, does not run: an ABC score goes in `abc`. The language model can end the song before `max_duration`, and as in ComfyUI the seconds of the music tokens it made, not the duration of the request, make the latent of `yue2_latent`, EmptyYuE2LatentAudio, so `Audio duration` gives the length it chose. The prompt reaches the text encoder as written. The negative is the zeroed prompt, ComfyUI's ConditioningZeroOut, so the negative prompt is ignored with a notice, and the Oobleck VAE decodes the audio at 48000 Hz. YuE2 defaults to the blueprint without its ABC planning: 32 steps, CFG 1, DPM2 and SGM Uniform, and 120 s. The infotext records `Audio encode recipe` with its arguments that differ from the defaults, and an API request with that infotext gets them back in `recipes`. `yue2_encode` cannot be turned off: a request that sets it to null or false stops with an error before the text encoder runs. img2img and inpaint stop as for the other audio families, and the cover from a reference audio is not supported. Verified on the GPU with YuE2 3B int8: identical to ComfyUI bit for bit in the final latent and the decoded waveform, with a `duration` of 10 s, two runs, with a style and with a style and lyrics, at 32 steps, CFG 1, DPM2 and SGM Uniform.

### Video, audio and dependencies:
* Reference images and first and last frames sent to the API are read through PyAV like ComfyUI's LoadImage, with every frame of an animated file. With JPEG, WebP and grayscale PNG the tensor changes and now matches ComfyUI, which also applies to the MOSS-Image edit references. RGB, RGBA and palette PNG do not change. Images from the UI and from an `http(s)://` URL are still read with Pillow.
* The Gradio temporary folder is `tmp/gradio` under the data dir unless `GRADIO_TEMP_DIR` is set, and its `.png`, `.mp4` and `.flac` files are removed at every startup. A `GRADIO_TEMP_DIR` set by the user is left as it is.
* PyAV is a requirement: `av` 18.1.1 on Python 3.11 and 19.0.2 from Python 3.12. It writes and reads the video and audio files, and SVD no longer installs imageio at runtime.
* comfy-kitchen is required at startup: when it is missing the launcher stops and prints the `pip install comfy-kitchen==0.2.42` command.
* Models loaded by role (diffusion model, text encoder, VAE and audio VAE) are built in inference mode, as ComfyUI does, so a quantized text encoder partly unloaded for lack of VRAM reloads instead of failing with `Cannot set version_counter for inference tensor`.
* `transformers` in `requirements.txt` is aligned to 4.57.6, the version in `requirements_versions.txt`.

### Dynamic VRAM:
* ComfyUI's dynamic VRAM (comfy-aimdo) is on by default on Nvidia, as in ComfyUI. Model weights are paged into VRAM on demand while a model runs and evicted when VRAM runs short, so a model larger than the VRAM runs without the estimates of the classic loading. This covers the diffusion model, the text encoder and most VAEs, of checkpoints and of the families loaded by role. `--disable-dynamic-vram` goes back to the classic loading by estimates. `--always-gpu`, `--always-high-vram`, `--always-no-vram` and the CPU keep the classic loading, as in ComfyUI. AMD needs ROCm 7.14 or later, and torch older than 2.8 keeps the classic loading with a warning unless `--enable-dynamic-vram` is given.
* `--always-low-vram` has no effect with dynamic VRAM, as `--lowvram` in ComfyUI: it applies with `--disable-dynamic-vram`.
* With `--disable-dynamic-vram --always-low-vram` the backend is in ComfyUI's low VRAM state: large diffusion models load partially and the text encoder runs on the CPU, as ComfyUI does with `--lowvram`, so a quantized text encoder runs emulated (`emulated` in `Weights format`). The outputs differ from a full load and from dynamic VRAM, and they are reproducible. Measured on 3 December with about 14 GiB left for the models, LTX 2.5 still reached a VRAM peak of 17.8 GiB while the other families stayed at 15 GiB or less, so LTX 2.5 does not fit a 16 GB GPU on this path. With dynamic VRAM, the default, the same budget set with `--vram-headroom` kept LTX 2.5, MiniMax H3, MOSS-Image and Krea2 at about 14.8 GiB with the same outputs as a full load, except the prompt enhancer of MOSS-Image, whose rewritten prompt changed.
* Pinned memory and async weight offload on two streams follow the ComfyUI defaults, on with Nvidia and AMD. `--disable-pinned-memory` and `--disable-async-offload` turn them off, `--async-offload` asks for the two streams and `--pin-shared-memory` does nothing and warns. `--disable-dynamic-vram --disable-pinned-memory --disable-async-offload` gives the memory behavior of the previous release.
* New flags passed to the backend: `--vram-headroom` (GB of VRAM that dynamic VRAM keeps free on top of its default, counting the VRAM of other software), `--enable-dynamic-vram`, `--fast-disk` and `--disable-fast-disk` (dynamic loading and offload from the disk instead of unpinned RAM), `--disable-comfy-compiler` and `--disable-nvml-pressure`. With dynamic VRAM, `--reserve-vram` is the VRAM it keeps free for other software, as in ComfyUI.
* On Linux dynamic VRAM measures the VRAM pressure with CUDA, inside its own process, and does not use NVML. `--disable-nvml-pressure` only changes something on Windows.
* As ComfyUI does after each node, the end of each stage of a generation (text encoding, each sampling pass or stage, VAE encode and decode, audio decode and each recipe) releases the prefetch queues, the cast buffers and the VBAR watermarks, also when the stage fails. During a generation the models it uses keep their pinned memory longest, and pinned memory is freed when the free RAM falls under 10% of the RAM (2 to 10 GB), as with the ComfyUI RAM cache.
* With dynamic VRAM, `--always-offload-from-vram` also unloads all models at the end of each generation, as ComfyUI does after each prompt with `--disable-smart-memory`.
* A checkpoint that is torn down, when switching checkpoints or on a forced reload, first unloads its diffusion model, text encoder and VAE from the backend, which puts back the weights they hold aside, and only then is taken apart. Before, "Unload checkpoint" after a checkpoint switch could fail with `'NoneType' object has no attribute 'encoder'` and leave every later generation failing until a restart, with dynamic VRAM and also without it when the previous checkpoint had a LoRA. If unloading all models fails anyway, the models it already unloaded leave the list of loaded models instead of breaking the next generations.
* The first checkpoint loaded at startup is no longer kept alive by the main thread queue. Its finished task stayed in the queue for the whole session, so after a checkpoint switch tore that model down, the patchers of its diffusion model, text encoder and VAE stayed among the models loaded in the backend until the next full unload. For extension authors: `main_thread.run_detached` queues a task whose result nobody waits for, and `main_thread.async_run` does not change.
* `--torch-compile` turns dynamic VRAM off, because torch.compile does not compile a dynamically loaded model. With `--enable-dynamic-vram` as well, the model runs without compiling and logs why.
* A VAE chosen by file for a checkpoint loaded with dynamic VRAM is built as a new VAE instead of being loaded into the checkpoint VAE, and the checkpoint VAE is kept to switch back.
* With dynamic VRAM the SD1, SD2 and SDXL text encoders no longer move their embeddings to the GPU at the dtype of the file: the token embeddings and the SDXL pooled projection go through the cast of the dynamic loading to the text encoder dtype, as in ComfyUI, and the pooled projection keeps the LoRA patches of its layer.
* The SD1, SD2 and SDXL text encoders no longer register their token embedding twice. The wrapper that applies textual inversion embeddings registered the table it wraps as a weight of its own, which dynamic VRAM loaded whole into VRAM without using it (about 150 MB with an fp32 SD1.5 checkpoint and 200 MB with SDXL). Its `weight` now reads the table of the wrapped embedding.
* With dynamic VRAM, fp32 text encoders keep their layer norms and position embeddings in fp32 as in ComfyUI, so fp32 SD1.5 checkpoints such as v1-5-pruned-emaonly render slightly differently than on the classic path, which rounded the whole text encoder to fp16 at load. fp16 checkpoints such as SDXL are unchanged.
* The A1111 `--lowvram`, `--medvram` and `--medvram-sdxl` print the warning of the other ignored flags.
* The bit for bit comparisons with ComfyUI listed above were made with dynamic VRAM, pinned memory and async offload off in reForge and in ComfyUI. The smoke test of the 28 image and 11 video classes and the final reference run of this release ran with dynamic VRAM on, the default.
* For extension authors: `UnetPatcher.from_model_patcher` returns a `DynamicUnetPatcher`, a `UnetPatcher` that is also a `ModelPatcherDynamic`, for a dynamically loaded diffusion model. Patches on it apply when its weights are cast, not in place.
* With dynamic VRAM, which is the default, generations that condition on an image (style or edit references, the first or last frame of a video), generations with a LoRA and models stored in fp8 give different pixels than the classic path. The difference is numeric, not a defect: ComfyUI with dynamic VRAM gives exactly the same outputs as reForge with it, and ComfyUI without it gives exactly what the classic path gives. Text-only SDXL and bf16 generations are unchanged. `--disable-dynamic-vram` brings back the classic outputs when an old seed has to be reproduced exactly.

### Quantized and GGUF files:
* GGUF diffusion models load by role. A `.gguf` file in `models/diffusion_models` is detected from the original shapes in its header and shown in the checkpoint list with its class when its family is native, for example `flux-2-klein-4b-Q4_K_M.gguf [Flux2]`. Its weights stay quantized in memory and are dequantized in each forward to the compute dtype, with the operations of ComfyUI-GGUF on ComfyUI's manual cast layers. A GGUF file has no ComfyUI oracle: it is compared against its bf16 file, which it does not match bit for bit.
* GGUF text encoders with llama.cpp names load by role too. The qwen3 architecture is supported, for example `Qwen3-0.6B-Base-Q8_0` as the Anima text encoder, and `.gguf` files appear in the Text Encoder setting for the families whose encoder they match. Other text architectures stop with the name of the architecture and of the file.
* LoRA applies to GGUF weights as in ComfyUI-GGUF: the patch is computed on the dequantized weight in every forward, so it costs time at every step instead of once at load.
* GGUF models always load with the classic model patcher, also when dynamic VRAM is on, which prints a notice once.
* `Weights format` in the infotext and the console adds the GGUF type of each part as emulated, for example `DiT float32 gguf Q4_K_M emulated` or `TE float32 gguf Q8_0 emulated`. The Diffusion model dtype setting does not apply to a GGUF file, with the notice of quantized files.
* GGUF VAEs, a GGUF file whose tensors match no model of the pinned ComfyUI and a GGUF diffusion model of a family that loads as an A1111 checkpoint stop with the file name and the reason.
* The `gguf` package is a requirement, 0.19.0 in `requirements_versions.txt`. It is imported only when a GGUF file loads, and without it the load stops with the `pip install gguf==0.19.0` command.
* A text encoder whose quantized layers dequantize their weights to encode (int8, fp8, nvfp4 or GGUF) prints a notice naming the formats when it loads. The quantized layers of a diffusion model never trigger it.
* A LoRA on the quantized weights (fp8 scaled, int8, nvfp4) of a diffusion model that the classic loading keeps partly offloaded is applied to the dequantized weight in every forward, as in ComfyUI, so it costs time at every step. With dynamic VRAM, LoRA patches always apply when the weights are cast (see Dynamic VRAM).
* Text encoders and VAEs loaded by role are checked like checkpoints, so an NF4 or SVDQuant file in those roles stops with the name of the format.
* For extension authors: `UnetPatcher.from_model_patcher` returns a `GGUFUnetPatcher` for a GGUF diffusion model. LoRA patches on its GGUF weights hang on the tensors and apply in the forward.

### Zero Terminal SNR and advanced model sampling:
* On checkpoints that already carry zero terminal SNR in their config (the `ztsnr` key, such as NoobAI) the rescale is applied once, as ComfyUI does, instead of a second time on top of the config. Most NoobAI images change (8 to 57 dB in the test battery). The new setting "Rescale to zero terminal SNR again on checkpoints that already carry it (ztsnr key), as before. For reproducing old seeds." in Compatibility (`use_old_ztsnr_double_rescale`) gives the previous images bit for bit. V-prediction checkpoints without ztsnr do not change: v-prediction and zero terminal SNR are independent.
* Advanced model sampling Discrete with Zero SNR unchecked on a checkpoint that carries zsnr (NoobAI) builds the schedule without zsnr, as ComfyUI's ModelSamplingDiscrete node does. With advanced model sampling Discrete on, its Zero SNR checkbox decides alone, over the "Zero Terminal SNR" noise schedule and the `ztsnr` key of the checkpoint. None of the advanced model sampling cases of the test battery changed.
* Karras, Exponential and the other schedules that start from `sigma_max` still start, by default, at the `sigma_max` of the zero terminal SNR table (about 4518.8), which is why DPM++ 2M Karras on NoobAI gives a washed-out image, and now each generation logs a warning and adds it to the comments of the UI. The new setting "Start schedules anchored on sigma max from the table without zero terminal SNR" in Sampler parameters (`ztsnr_pristine_sigma_max`, off by default) starts them at the `sigma_max` of the table before the rescale (about 14.6), for the A1111 samplers only, and writes `ztsnr pristine sigma max: True` to the infotext.
* Advanced model sampling offers the sampling types of the pinned ComfyUI nodes it did not have: `img_to_img` and `img_to_img_flow` in Discrete and `edm` and `cosmos_rflow` in Continuous EDM, at the end of their radios, and a new "Aura Flow Sampling Type" radio with `flow` and `img_to_img_velocity`, sent as the 17th argument of the script. The first 16 arguments do not change, a request with 16 arguments samples Aura Flow as `flow`, and the infotext records `aura_flow_sampling` only when it is not `flow`.

### ControlNet:
* The native families take ControlNet units through ComfyUI's loader (`comfy.controlnet.load_controlnet_state_dict`) and ComfyUI's ControlNetApplyAdvanced, on the positive and the negative prompt, in the first pass and in hires fix as each unit allows. A unit whose model does not fit (no model, a file that is not a ControlNet of the class, or a preprocessor that patches the UNet such as reference or tile_colorfix) is skipped with `ControlNet <model> has no effect on <family>: <reason>. Skipped` and listed in `No effect on this family`. ComfyUI's object has one strength: the control mode radio is hidden on a native family, and a control mode or advanced weighting sent to the API, or a unit mask on a ControlNet that takes none, give a notice and do not apply.
* Model patches load from `models/model_patches` (or `--model-patches-dir`) with ComfyUI's ModelPatchLoader and apply with ComfyUI's nodes, chosen as the model of a ControlNet unit: Anima LLLite (AnimaLLLiteApply), the Z-Image Fun ControlNet union (ZImageFunControlnet) and the MiniMax H3 Fun ControlNet union (MiniMaxH3FunControlNetApply). On SD1, SD2 and SDXL a model patch unit is skipped with a notice before its file loads.
* Verified on the GPU: Anima with LLLite is identical bit for bit to ComfyUI, and MiniMax H3 with H3 Fun gives latents identical to ComfyUI in both streams. The Qwen-Image InstantX union ControlNet is now verified against ComfyUI, Z-Image Fun is identical to ComfyUI bit for bit (see the ControlNet entries below), and no SD3, SD3.5 or Hunyuan-DiT ControlNet was tested.
* SD1.5 and SDXL ControlNets (`cldm` files and Control-LoRA) load through ComfyUI's loader, and the ControlNet builder of the fork is removed (see Hooks and ControlNet readers below for every kind the loader takes). The readers of the previous release (advanced weights, the unit mask, Prefer Prompt and Prefer ControlNet, the soft projection in hires) act on ComfyUI's objects. In the test battery no SD1.5 or SDXL ControlNet image changed. IP-Adapter, InstantID and ControlLLLite keep their own paths.
* The model list of a unit shows the files whose class, detected from the file, matches the loaded checkpoint, also with the All type, and it follows the checkpoint when it changes. On SD1.5 and SDXL this hides the files of the other class (with SDXL loaded, the SD1.5 ControlNets), and files without a detectable class keep the rule by name. `/controlnet/model_list` and a model named in the API still take every file.
* LTX 2.5, which samples in stages, takes no ControlNet: a unit for the first pass is skipped with `ControlNet has no effect on the stages of LTX-2. Skipped`.
* The union type of a ControlNet unit reaches the model on SD1, SD2 and SDXL. Before, the hidden Union Control Type of the UI, which the Control Type filter sets, stayed in the UI and a union ControlNet (xinsir union and promax for SDXL) always ran with no type. The unit carries it as `union_control_type`, from the UI and in the API unit (`OpenPose`, `Depth`, `Soft Edge`, `Hard Edge`, `Normal Map`, `Segmentation`, `Tile`, `Inpaint` or `Unknown`), and the copy of the ControlNet that the unit samples with gets it as ComfyUI's SetUnionControlNetType sets it, with the number of `comfy.cldm.control_types`. `Unknown`, the default, is automatic (`[]`, the type the union ran with before) and leaves every other ControlNet as it was. The Control Type filter of the UI sets the type on every unit: on a ControlNet that is not union it does not apply, the console says so and the infotext of the unit stays as it was. The infotext writes `Union Control Type` only where a union ControlNet takes a type other than `Unknown`, and pasting it restores it. Any other value in the API is an error that the console reports with the list of values, and the ControlNet units of that request do not apply. Verified on the GPU: the SD regression battery is identical to the reference, the SD1.5 ControlNet cases with the type on automatic included. With the SDXL files `controlnet++_union_sdxl` (Hard Edge and automatic), `controlnet++_union_sdxl_promax` (Tile and automatic), `diffusers_xl_depth_full`, `control-lora-canny-rank128` and `t2i-adapter-canny-sdxl-1.0-fp16`, each case gives the same image in two runs and changes the image against the generation without ControlNet, Hard Edge and Tile give an image different from the one of the automatic type by a distance comparable to the one ComfyUI shows between the same graphs, and a union unit with weight 0 gives pixels identical to the generation without ControlNet.
* A Diff ControlNet (a file with the `difference` key) loads with the UNet of the loaded checkpoint, as ComfyUI's DiffControlNetLoader does, which adds the checkpoint weights to the ControlNet's. The weights are the checkpoint's without the LoRAs of the prompt. Before, it loaded without a model and ComfyUI's loader warned that it would very likely not work. After a checkpoint change the cached Diff ControlNet loads again with the new checkpoint. Not verified on the GPU yet, and no Diff ControlNet file was tested.
* A unit mask reaches the inpaint ControlNets of the native families, those ComfyUI's loader marks with `concat_mask` (the Qwen-Image InstantX and Flux InstantX files with 68 input channels, such as Qwen-Image InstantX Inpainting and the Flux AliMama inpainting beta): the unit goes through ComfyUI's ControlNetInpaintingAliMamaApply, which blanks the masked area of the control image and passes the inverted mask as `extra_concat`. Before, the mask gave a notice and the ControlNet ran with a mask of ones. With an Inpaint preprocessor (inpaint_global_harmonious or inpaint_noobai_xl) the node takes the image and the mask from before the preprocessor, which would fill the masked area with -1 and drop the mask, and inpaint_only and inpaint_only+lama patch the UNet and are skipped as before. A unit without a mask goes through ControlNetApplyAdvanced as before, a mask on any other ControlNet still gives the notice, and on a model patch the notice says that its recipe passes no mask. Verified on the GPU with the Qwen-Image InstantX inpaint ControlNet: with the unit mask and without it the latents are identical to ComfyUI bit for bit. The Flux AliMama inpaint ControlNet is identical to ComfyUI bit for bit with and without the mask, see the entry on the memory layout of the control image.
* The union type of a unit reaches the union ControlNets of the native families, the Flux InstantX files with `controlnet_mode_embedder`, which ComfyUI's ControlNetFlux reads as `control_type`: the copy the unit samples with gets it as SetUnionControlNetType sets it, `[]` with `Unknown`, and the infotext keeps `Union Control Type`. On any other ControlNet or model patch of a native family the type does not apply, the console says so, the infotext leaves it out and the ControlNet samples as before. The Qwen-Image InstantX union and Flux Union Pro 2.0 files have no mode embedder and take no type. Verified on the GPU with the Qwen-Image InstantX union ControlNet, identical to ComfyUI bit for bit, also with the unit weight at 0. No Flux file with the mode embedder was tested. The Flux InstantX Union Pro 2.0 and AliMama inpaint ControlNets and the Z-Image Fun Control patch are identical to ComfyUI bit for bit once the control image reaches the recipes in the memory layout of ComfyUI's LoadImage, see the entry below.
* The control image reaches the native ControlNet and model patch recipes with the memory layout of ComfyUI's LoadImage, a contiguous B H W C tensor. Before, it arrived as a view of the N C H W tensor the extension batches, and after the recipe's `movedim` the Flux VAE encoded it as a plain N C H W tensor, which makes cuDNN pick other convolution kernels than ComfyUI's channels last layout: the encoded control image differed from ComfyUI's (PSNR 47 dB) and the Flux InstantX and AliMama ControlNets and Z-Image Fun were not bit-identical. The Wan VAE encode was not affected. Verified on the GPU: with this layout the Flux InstantX Union Pro 2.0 and AliMama inpaint ControlNets and Z-Image Fun are identical to ComfyUI bit for bit, and the Qwen-Image InstantX ControlNets stay identical. As a result, Anima with LLLite and the server's canny preprocessor now gives a different result than before, and the new result is identical bit for bit to ComfyUI with the same canny image loaded through LoadImage. Anima LLLite without a preprocessor was already identical and stays so.
* Qwen-Image 2.1 takes the Qwen-Image 2.1 Fun ControlNet as a model patch, the recipe `qwen21_fun` with ComfyUI's QwenImageDiffsynthControlnet, found by the keys ModelPatchLoader tests for it (`control_img_in.weight` and `control_blocks.0.img_mlp.out.weight`). No Qwen-Image 2.1 Fun file was tested. Not verified on the GPU yet.
* Known issue: with Flux.1 or Flux2 loaded, setting the text encoder role back to Automatic fails with `needs a text encoder` because those families have no default text encoder file. Choose a text encoder file or load another checkpoint first.

### Fixes and API:
* Fixed broken ControlNet preprocessors and missing pure-Python fallbacks: replaced `basicsr.utils.img2tensor` in `pidinet` (`scribble_pidinet`, `softedge_pidinet`, `softedge_pidisafe`), added a pure-Python `addict.Dict` fallback and optional `yapf` formatting in `uniformer` (`seg_ufade20k`), initialized `get_dtype()` on `Preprocessor.setup_model_patcher` (and float scaling before device/dtype cast in `normalbae`), delegated `normal_bae_variant` with its resolution slider to `normalbae`, registered `depth_anything_v2` in `install.py` using `importlib.metadata` instead of deprecated `pkg_resources`, and moved optional package imports (`depth_anything`, `depth_anything_v2`, `fvcore` in `seg_ofade20k`/`seg_ofcoco`, and external binary wheels such as `insightface` and `mediapipe`, including missing `mp.solutions` on `mediapipe>=0.10.30`) to on-demand loading with actionable error messages (#269).
* Added ComfyUI `easycache` and `lazycache` recipes (`EasyCache` and `LazyCache`), Settings options under Optimizations, API fields (`easycache_mode`, `easycache_reuse_threshold`, `easycache_start_percent`, `easycache_end_percent`, `easycache_verbose`, and `recipes`), and infotext restoration across native and A1111 paths, defaulting to `Off` (#449).
* Added `modules_forge/lora_hooks.py` and `<lora:...>` `schedule=w@pct,...`, `w@pct`, `start`, `end` and `mask` parameters for per-step LoRA scheduling and diffusion-model spatial masking through ComfyUI hooks, where schedule percentages map to the full `[0, 1]` model timestep range so img2img and hires fix traverse only the keyframes within their denoising sigma window, and under dynamic VRAM a hooked LoRA keeps a classic copy of the diffusion model across hooked generations (logging its size on first use, with both copies able to stay resident in VRAM when free memory allows, and casting AIMDO-lazy weights on classic delegate/compile copies to their archived model dtypes outside `inference_mode`) and releases it on the next generation without hooks or when changing checkpoints (#199).
* `<lora:...>` weights follow the sampling steps with the syntax of loractl (`<lora:name:0@0,1@1>`, `;` and `~`, absolute steps above 1, `te=`, `unet=`, `hr=`, `hrte=` and `hrunet=`) and of Forge Neo (`<lora:name:[0@0,1@1]>`), interpolated at every step through a ComfyUI hook whose strength `on_cfg_denoiser` sets from `params.denoiser.steps_done`, on SD1, SD2, SDXL and the native families. The text encoder takes the weight at step 0, a constant schedule loads as a static LoRA, the positional `w@t` form now follows loractl instead of the timestep keyframes of `schedule=`, the infotext adds `Lora schedule`, and `<loractl:...>` is an alias. LoRAs with hooks also apply with the `nativo` sampling host modes, which dropped them. Not verified on the GPU yet.
* ODE samplers now advance the step progress bar across schedule milestones instead of showing `0/1` and pass the denoised prediction to live previews (#409).
* Added `OFTv2Adapter` (`.oft_R.weight` with optional `scaled_oft`) and legacy `OFTDiagAdapter` (`.oft_diag`), applied `.rescale` for 3D `.oft_blocks`, and fixed unconstrained (`alpha=None`) and 2D-rescaled Conv2d BOFT patching (#219).
* Wired `qwen_edit` (`TextEncodeQwenImageEdit`), `qwen_edit_plus`, and `style_ref` recipes and edit variants on `QwenImage` for reference image editing (#430).
* `launch_utils.prepare_environment` now defaults `OPENCLIP_PACKAGE` to `open-clip-torch==2.30.0` from PyPI instead of the legacy GitHub archive (#324).
* Added `/controlnet/render_openpose_json` endpoint to render OpenPose human and animal JSON payloads to base64 PNGs (#439).
* Union ControlNet inpainting now zeros masked pixels to `0.0` (`[0, 1]` range) and selects the `repaint` (`[7]`) union type automatically when `Unknown` is selected (#257).
* Added ComfyUI `perpneg` recipes (`perp_neg`, `perp_neg_patch`, `Guider_PerpNeg`, `perp_neg_guider`) and `AND_PERP` prompt syntax, where clause weights set the unsigned Perp-Neg scale and multiple clauses join under the largest scale (#327).
* SDXL now supports loading separate `clip_l` and `clip_g` text encoders from folder pairs or `TE: A + TE: B` combinations, including selective extraction from checkpoints, writing `Text encoder` to infotext when not `Automatic`, and infotext restoration (#455).
* Negative prompts now support `AND` prompt composition with weighted subprompts across base, hires, A1111 and native-AB paths (#161).
* In-memory merged models assigned to `shared.sd_model` are preserved across generation until the selected checkpoint changes or a refiner swaps (#270).
* Added `reload_checkpoint_only_when_changed` setting and `--only-reload-changed-checkpoint` flag to skip redundant checkpoint reloads before generation (#385).
* `IPAdapterPatcher` fixes the trailing comma on `target_blocks = None` and supports legacy CLIP vision `image_embeds` / `hidden_states` outputs without mutating preprocessor dicts (#386).
* `IPAdapterPatcher` now accepts legacy `FaceIdPlusInput` and tensor FaceID inputs, and fixes the undefined variable in `InsightFaceModel.run_model` messages (#321).
* ControlNet now slices batch tensors cyclically when downstream scripts increase `n_iter` after preprocessing (#392).
* ControlNet `external_code` now exposes `find_cn_script`, `get_all_units_from`, `get_single_unit_from`, `get_all_units_in_processing` and `update_cn_script_in_processing` with numpy/PIL/base64 image normalization (#106).
* Infotext with Save comments enabled now preserves applied styles, multi-batch prompts and downstream script prompt edits without mutating batch prompt lists (#474).
* Random Resolution now preserves custom resolution text, accepts semicolon/newline and `x` separators, widens default bounds to `[512, 1536]`, warns instead of silently falling back when bounds filter all entries, and handles models without `.is_sdxl` (#313).
* Kohya HRFix Integrated now registers `infotext_fields` so pasting infotext restores all eight settings (#488).
* Switching to a refiner checkpoint now runs `process_before_every_sampling`, re-applies token merging and schedule patches, and updates `sampler.unet` even when both models are cached, so scripts acting in `process_before_every_sampling` such as Advanced Model Sampling, ControlNet, and IP-Adapter now also apply to the refiner and change outputs relative to previous versions when combined with a refiner (#335).
* `manual_seed` now also seeds the global `torch` RNG when `randn_source` is `NV`, keeping samplers such as `BatchedBrownianTree` deterministic (#350).
* Reference ControlNet preprocessors record only the conditional pass and skip CFG sampler hooks when `disable_cfg1_optimization` is set, such as under CFG++ (#120).
* Fooocus inpaint weight patches now go through a `WeightAdapterBase` adapter so ComfyUI `calculate_weight` and Dynamic VRAM prefetching apply them (#293).
* `reflective_padding_vae_sd` now sets `reflect` padding on padded `Conv2d` layers when loading, switching or running a VAE, and restores the original mode when disabled (#422).
* `--skip-load-model-at-start` is honored during startup initialization instead of enqueueing an immediate checkpoint load (#181).
* `/sdapi/v1/reload-checkpoint` reloads the checkpoint weights and moves its active patchers to the device (#489).
* `cleanup_models_gc` drops dead leaked entries from `current_loaded_models` after warning once, avoiding repeated `gc.collect()` runs on every generation (#458).
* A LoRA whose keys match nothing in the loaded model is skipped with `LoRA <name> has no matching keys for <family>: skipped` and listed in `No effect on this family`. On a native family the console prints how many keys of each LoRA match. The LoRA cards show the family the LoRA was trained for, from `ss_base_model_version` or `modelspec.architecture` in its metadata, and the search finds it.
* A LoRA named in the prompt that is not found is skipped with `Networks not found: <names>` in the console instead of failing the request.
* A setting that fails to apply through the API, such as a checkpoint that does not load, returns the error instead of being ignored, and an exception in a task of the main thread reaches its caller.
* `override_settings` sets `sd_text_encoder`, `sd_vae`, `sd_audio_vae` and `sd_latent_upscaler` before the checkpoint of the request loads, so a family without hints such as Flux2 loads with the roles of the request and not of the previous model. With the checkpoint already loaded, a different `sd_text_encoder` reloads the text encoder, and it goes back when the request restores its settings. A role or a checkpoint that does not exist returns 422 with the name and where to put the file.
* With "List diffusion models as checkpoints" on, the Checkpoints page serves the previews of the diffusion model folders, gives their subfolders folder buttons and saves previews next to them, also for a folder created after startup (#502).
* The memory cleanup after a model load no longer leaves weak references on the weights, which made a quantized text encoder (int8 convrot) fail to load with `Cannot swap t1 because it has weakref associated with it` when dynamic VRAM was off (#503, not verified on the GPU).
* With "Maximum number of checkpoints loaded at the same time" above 1, switching back to a checkpoint that stayed loaded reloads it when the Diffusion model dtype (`sd_unet_dtype`) or the text encoder setting changed since it was loaded, instead of reusing the weights of the old setting, and the VAE setting is applied to it again (#504).
* `models/upscale_models` (the ComfyUI folder, `--upscale-models-path`) loads any upscaler architecture that spandrel and spandrel-extra-arches detect, also those without a folder of their own: ATD, CRAFT, DCTLSA, DITN, DRCT, IPT, MMRealSR, MoESR, MoSR, RealCUGAN, RGT, SAFMN, SAFMN-BCIE, SwiftSRGAN, AdaCode and FeMaSR. Its tile size and overlap are in Settings > Upscaling. CodeFormer and SRFormer load again: the spandrel extra architectures were never installed, so spandrel rejected them with `UnsupportedModelError`. A model of another architecture than the one its loader expects loads with a warning in the log, as in A1111. Checked on CPU through `/sdapi/v1/extra-single-image` with SPAN, DAT and SRFormer from `models/upscale_models` and CodeFormer.
* `/sdapi/v1/extensions` lists the extensions installed with git again: GitPython gives their commit date as an int, which pydantic 2 refused for the `commit_date` string of the response, so the route answered 500. `commit_date` is still a string with the commit timestamp, as on Gradio 3.
* Saving an image with a real alpha channel, such as the transparent background of NovelAI V5, keeps it: with the stealth infotext in Alpha mode (the default) the info goes into the RGB bits of that image instead of making it opaque, so the saved file and the image the API returns stay transparent. Images without transparency are saved as before. Not verified on the GPU yet.
* `--skip-load-model-at-start` works with the UI: the server starts without loading a checkpoint, also when an extension reads `shared.sd_model` while the UI is built, and the first generation loads it, also one made through NAI API. A script that fails before sampling, such as NAI API without a key, does not load it. Not verified on the GPU yet.
* torch.compile: an extension that swaps modules during the call of a native family can ask for eager mode by leaving its name in `model_options["transformer_options"]["eager_reason"]` of its clone of the UNet. The compiled model then runs eager while the key is set, with the same warning as for the block modifiers, and the infotext records the reason. Not verified on the GPU yet.
* Hires fix on the native families sets `p.is_hr_pass` while the hires pass samples and puts it back to `False` after it, also when the pass fails, as the A1111 route does, so an extension can tell the two passes apart. `before_hr` is still not called and `process_before_every_sampling` still runs once per generation. Not verified on the GPU yet.

### UI:
* LoRA scanning no longer keeps embedded `ssmd_cover_images` base64 payloads in memory or `cache.json`, reading cover images on demand and preserving active sort/filter controls across Extra Networks refresh (#135).
* Added a `Process order` selector to the img2img `Batch` tab and `img2img_batch_process_order` setting supporting natural name, modified time and creation time ordering (#300).
* Added `img2img_scale_round_to_16` setting to round `Resize by` target dimensions and their UI preview to multiples of 16 pixels (#179).
* Hiding the `Settings` or `Checkpoint Merger` tab through `hidden_tabs` no longer leaves unrendered components in `demo.load()` or breaks tab switching and galleries (#301).
* Send to img2img now copies image dimensions reliably and expands slider bounds for images larger than 2048 px, and Send to buttons chain tab switching after gallery extraction (#208).
* Clicking the txt2img gallery upscale button repeatedly now scales cumulatively from the selected image dimensions and preserves unsaved batch thumbnails in the gallery (#141, #485).
* Moving prompt elements with `Alt+Left/Right` now respects configured delimiters, line breaks, `BREAK`/`AND` boundaries and balanced brackets without splitting nested groups (#337).
* Added `Always show all embeddings on the Textual Inversion page` (`textual_inversion_show_all`) setting to list skipped embeddings from other model versions (#230).
* LoRA Edit Metadata now displays the saved `Stable Diffusion version` from user metadata instead of overwriting it with the autodetected base version, matches casing such as `ponyXL`, and adds `Pony7` (#424).
* FreeU Integrated now includes `Start step` and `End step` sliders, X/Y/Z plot axes and infotext restoration (#362).
* ControlNet UI now wires the Control Type filter to `union_control_type` so selecting a control type updates Union ControlNet units, keeps union models in the filtered model list, and preserves an already selected union model when changing types (#142, #257).
* The UI runs on Gradio 4.40.0 with the versions Forge Neo uses: gradio_client 1.2.0, gradio_rangeslider 0.0.8, FastAPI 0.127.1, Starlette 0.50.0, pydantic 2.10.6 with pydantic-core 2.27.2, python-multipart 0.0.22 and tomlkit 0.12.0, in `requirements_versions.txt` and `requirements.txt`. Gradio 3.41.2 and the pydantic 1.10.27 pin leave, httpx stays at 0.24.1 and no other version changes. The startup version check expects Gradio 4.40.0. Start it with a new venv (delete the `venv` folder of the install, or set `venv_dir` in `webui-user.sh` or `VENV_DIR` in `webui-user.bat` to a new folder) and let the launcher install `requirements_versions.txt` into it: this version was checked on new venvs, and updating a Gradio 3.41.2 venv in place was not tested. See `docs/advanced_install.md`.
* The layout stays that of Gradio 3, with `style.css` only following the Gradio 4 page structure, and the controls keep their element ids, labels, values and choices except where these notes say otherwise (the canvases, the ControlNet webcam buttons, the canvas settings). What looks different is drawn by Gradio 4 itself: sliders, margins, the border of the selected thumbnail, the clear button of the styles multiselect and the background of the gallery preview.
* The API keeps its routes, fields and results on pydantic 2: the same routes, fields, types, defaults and required fields in `/openapi.json` (pydantic 2 only writes `Optional` and enums differently), the same keys and JSON types in the responses of txt2img, img2img, options, cmd-flags, samplers, schedulers, models, progress and PNG info, and the same pixels. Fields that pydantic 1 made optional through a `None` default are `Optional` with that default, so `null` is still accepted for `script_name`, `init_images`, `mask`, `force_task_id` and `infotext`, unknown keys are still ignored, sampler options and text settings still take numbers as text, `/sdapi/v1/options` still returns the defaults of unset options with their own type, and the error responses of HTTP exceptions keep their empty `errors` field. What changes in the JSON: a decimal number for an integer field (`steps: 2.5`) or a number for a text field gets a 422 where pydantic 1 converted it, validation errors carry the pydantic 2 messages and the rejected `input`, `alwayson_scripts: []` gets a 422 where pydantic 1 took it as an empty object, an integer written as text with a zero decimal (`width: "64.0"`) is accepted, and with an `infotext` in the request, `fps`, `duration` and `video_upscale_by` set from it come back in `parameters` as numbers, as the schema says, where pydantic 1 returned them as text.
* `/sdapi/v1/options` drops the 12 `canvas_*` options of canvas-zoom-and-pan and lists the 7 canvas options and the two tile settings of `models/upscale_models` (`SPANDREL_tile` and `SPANDREL_tile_overlap`), and `/sdapi/v1/cmd-flags` lists `dump_mask`, `dump_controlnet` and `upscale_models_path`. Apart from the pydantic 2 changes above, no other route, request or response changes.
* `modules/gradio_extensions.py` keeps the Gradio 3 code of the webui and of extensions working on Gradio 4: an argument a component no longer takes is dropped with a warning, `source` becomes `sources`, `_js` becomes `js` (also in `.then()`), `gr.Box` is `gr.Group`, the per-component `update` methods are `gr.update`, the webui tooltip and css classes are kept, and the startup check of the local URL retries five times with a long timeout instead of giving up after a few seconds. Textbox, TextArea, HTML and Markdown start at an empty string as in Gradio 3 instead of `None`, so scripts and the API defaults of script arguments still get `""`, except a textbox class with its own value conversion, like the hidden fields of ForgeCanvas, which keeps the `None` of Gradio 4. A `gr.Number` without a precision gives a float as in Gradio 3. It replaces `modules/gradio_extensons.py`, which no extension imports. `ui_tempdir.py` still writes the images shown in the UI with their PNG info, Gradio 4 serves them from where they were saved instead of copying them to its cache, and `tmp/gradio` is still cleaned at startup. Gradio 4 shim, ui_components and ui_tempdir ported from Forge Neo (Haoming02) and Forge (lllyasviel).
* Extensions that call `update()` on a component instance, as on Gradio 3, work again: `modules/gradio_extensions.py` sets the per-component `update` as a static method, so the instance is no longer passed as the `elem_id`.
* `modules/gradio_extensions.py` blocks the `.pyi` files Gradio 4 writes next to the webui components before `modules/ui_components.py` defines them, so a process that imports it first no longer leaves `modules/ui_components.pyi` in the install folder.
* Gradio 4 fixes: Gradio components are `Component` instead of `IOComponent` (also in ControlNet), `ui_components.py` keeps the signature of the Gradio component in `ToolButton`, the form rows and the dropdowns and builds `InputAccordion` as a function over `InputAccordionImpl` (repeated ids still get a suffix), a `gr.State` setting stays a state, the settings hints find their label in Gradio 4, and the size preview of img2img Resize by no longer fails without a scale (based on the Gradio 4 work in dev-gradio4 by Shinon). The unused `modules_forge/gradio_compile.py` is removed.
* The webui's own JavaScript and CSS (`script.js`, `javascript/`, `style.css` and those of `extensions-builtin`) load with `--data-dir` outside the install folder: the install folder is added to Gradio's `allowed_paths` after the `--gradio-allowed-path` entries. Gradio 3 served it because it was the working directory, Gradio 4 only serves `allowed_paths`. Files outside the install folder and the allowed paths still get a 403.
* txt2img and img2img (its img2img tab) generate from the UI with the same pixels and infotext as `/sdapi/v1/txt2img` and `/sdapi/v1/img2img` with the same parameters, checked on CPU with SDXL and SD1.5 at 64x64, also with a variation seed. The hidden component that takes the task id, the img2img tab and the gallery index from the page is a hidden textbox, as in Forge Neo (a label only takes label data and failed with an error 500 on Gradio 4), and img2img, interrogate, the size detection of img2img and the gallery upscale button read those values as numbers. The submit functions of txt2img, img2img, extras and the checkpoint merger send back only their inputs: Gradio 4 also passes them the outputs, and sending those back put every value after a `gr.State` input one place off. An empty "Override settings", which Gradio 4 sends as `None`, means no override. The upscale button of the txt2img gallery takes the gallery index the page sends as text (from dev-gradio4 by Shinon).
* The output galleries of txt2img, img2img and extras take `type="pil"`, as in Forge Neo, and are not interactive, so they show no upload area. Save and zip write the selected image, and the zip with it, to the save folder with the usual file names, send to img2img, inpaint and extras take the selected image, the folder button opens the subfolder of the selected image, and the full page image viewer opens when the gallery image is clicked, as on Gradio 3. The row of gallery buttons is centered. Their icons are named symbols (from dev-gradio4 by Shinon).
* Extras gives from the UI the same pixels as `/sdapi/v1/extra-single-image` with the same parameters, checked on CPU with Lanczos x2 on SDXL and SD1.5 images, and its hidden task id component is a textbox, as in txt2img (based on the Gradio 4 work in dev-gradio4 by Shinon). The source image of extras and of PNG info is 240 px high, as on Gradio 3. PNG info shows the same text as `/sdapi/v1/png-info`, and Send to txt2img and Send to img2img set every field to the same value as on Gradio 3, the image and its size included, checked on CPU through the UI functions with SDXL and SD1.5 images and with the infotext of every native family (family, VAE and text encoder, recipe arguments, duration and lyrics). A field the infotext does not have is left as it is with `gr.skip()`, as in Forge Neo. A misspelled name in the send to code is fixed (from dev-gradio4 by Shinon).
* Extra networks: a card adds its network to the prompt, the tree view shows and hides, a folder of the tree and the search filter the cards, the metadata editor saves the description, Replace preview saves the selected gallery image next to the network file, and Save preview and Replace preview with an empty gallery say there is no image to save (Gradio 4 gives `None` for an empty gallery). The metadata editor and the style editor keep their background and the file table of the metadata editor its row lines. Tree items carry the name of their file (from dev-gradio4 by Shinon).
* Settings: Apply writes `config.json` and `/sdapi/v1/options` shows the change, quicksettings change the options, Defaults > View changes lists the changed defaults, the help texts of the settings shown as dropdowns are there, and `ui-config.json` is written with the same keys and values as on Gradio 3. Reload UI comes back with the new value, and it hides the page instead of replacing it, because Gradio 4 logged an error for every component taken out of the page while it still updated them. The Backup/Restore tab of Extensions takes the answer of its confirm dialog in a hidden checkbox, so a cancelled restore says Cancelled, and the Checkpoint Merger shows the error of a merge without models as on Gradio 3.
* The dropdowns whose list changes while the UI is open keep a value that is not in their list (`allow_custom_value`), as Gradio 3 did, where Gradio 4 shows it blank: checkpoint, SD Unet, Text Encoder, VAE, hypernetwork and localization, sampler and schedule type of txt2img and img2img, checkpoint, sampler and schedule type of hires fix, styles, the Variant list of the Family accordion, the Audio VAE, Latent upscaler, CLIP vision and Audio encoder settings, also shown in Model parts, Add network to prompt of Lora, the checkpoint lists of the SVD and Z123 tabs, and the model list of the ControlNet units, which keeps the picked model when the checkpoint changes to another family.
* Sketch, Inpaint and Inpaint sketch of img2img draw with ForgeCanvas (`modules_forge/forge_canvas/`), the canvas of Forge kept up in Forge Neo, in place of the Gradio 3 image editors that Gradio 4 no longer has. The image and a layer with the strokes go to the server in two hidden fields of each canvas, and the canvas brings its own upload, drag and drop, paste, zoom, pan, undo, redo, brush width, opacity and softness, maximize and remove. Inpaint upload keeps its two image inputs and the img2img tab its image input. The copy buttons between the img2img tabs, send to inpaint, interrogate, the size detection and the aspect ratio frame work with the canvases. The remove button of a canvas also empties its hidden image field, so Generate after removing the picture stops with the same error as the img2img tab without a picture: this one line makes `canvas.js` differ from the one of Forge Neo, which has the same bug. ForgeCanvas ported from Forge Neo (Haoming02) and Forge (lllyasviel).
* Inpaint, sketch and inpaint sketch give the same pixels and infotext as `/sdapi/v1/img2img` with the same image and mask, and the same pixels as the Gradio 3 editors with the same input, checked on CPU with SDXL and SD1.5 at 64x64 with the canvas fields filled in directly. The inpaint mask is the alpha of the strokes layer above 128, the same mask the Gradio 3 editor gave through `create_binary_mask`. Sketch draws the layer over the image in RGB, as the color sketch editor did. Inpaint sketch takes every painted pixel of the layer as the mask and then goes on as before, with the mask transparency and the blur over the original image. The img2img scripts with arguments (img2img alternative test, outpainting mk2, poor man's outpainting and X/Y/Z plot) get their values in the same order from the UI as from the API.
* `img2img` and `img2img_function` take the strokes layer of each canvas right after its image (`sketch_fg`, `init_img_with_mask_fg`, `inpaint_color_sketch_fg`), and `inpaint_color_sketch_orig`, the original image of inpaint sketch, leaves, so a caller that passes their arguments by position needs the new order. Script arguments keep their positions.
* Canvas settings: a Forge Canvas page (height of canvases that do not set their own, toolbar always visible, fixed brush size, plain background and its color), and in img2img a high contrast brush for the inpaint mask, off by default so the inpaint mask brush color is used as before, and the transparency of that brush. The canvases of img2img keep the height of the image editor setting. `canvas-zoom-and-pan` and its Canvas Hotkeys settings are removed, since ForgeCanvas has its own zoom, and so is `javascript/imageMaskFix.js`, which resized the canvas of the Gradio 3 inpaint editor.
* ControlNet units take their input image, preprocessor preview and mask in ForgeCanvas, as in Forge Neo, with the same element ids, in the same Single Image tab next to Batch Folder, Batch Upload and Multi-Inputs. The unit gets the image and mask pair the Gradio 3 sketch tool gave: the canvas picture in RGB and the alpha of the strokes layer as the mask, drawn on the input image or on the Use Mask canvas. The preview, Use Mask, Create New Canvas, send dimensions, Upload independent control image, the OpenPose editor and Photopea read and write the canvases. The canvases take the height of the Forge Canvas setting. Edit and Close of the preview sit on the preview canvas, and the row of the Open New Canvas and send dimensions buttons keeps the Gradio 3 layout. ControlNet on ForgeCanvas ported from Forge Neo (Haoming02).
* ControlNet units from the UI give the same pixels and infotext as `alwayson_scripts` in the API, and the same as on Gradio 3 with the same input, checked on CPU with SD1.5 at 64x64 and canny: with an image, with a mask on the Use Mask canvas or drawn on the input image, with other control and resize modes, with two units, in img2img and with the preview as input. The image and the mask the preprocessor gets are the ones of the API pixel for pixel, and the preview button gives the same image as `/controlnet/detect` with the same module and resolution. The tool buttons of a unit keep their id, icon and classes and no longer fail when an event updates them (Gradio 4 builds the button again from its arguments), so the preprocessor resolution and thresholds show after picking a preprocessor, and presets save, apply, reset and delete as on Gradio 3. Batch Upload and Multi-Inputs pass the unit the same file items as Gradio 3. The badge of active units, the green header, the control type and the thumbnails of a folded unit read the canvases.
* The webcam buttons of the ControlNet units are removed, as in Forge Neo and dev-gradio4: Gradio 4 has no webcam source for this image.
* The family accordions of txt2img and img2img (Family, Reference images, Prompt enhancer, Video and Audio) and Model parts get, after a change in quicksettings and on page load, the same visibility, labels, choices and values as on Gradio 3, checked on CPU with SDXL and SD1.5 loaded and, with no weights loaded, with the descriptors of Anima (base and turbo), MOSS-Image, Krea 2, MiniMax H3, LTX 2.5 (distilled and dev), Stable Audio 3, ACE-Step and Flux.2 in place of the model. Pasting Duration and Lyrics from the infotext sets the same values as on Gradio 3. The video and audio outputs stay hidden until a generation from the UI has video or audio, then show its mp4 and its flac or wav, served by Gradio 4 from a copy in its temp folder under the data dir with the same bytes, and hide again for an image result or another generation. Checked on CPU with small files handed to the same function a generation uses, and on the GPU with a Stable Audio 3 generation and a one-frame MiniMax H3 video from the UI, whose samples and frames are the same as from the API.
* The built-in extensions give from the UI the same pixels and infotext as `alwayson_scripts` in the API, and the same as on Gradio 3, checked on CPU with SD1.5: FreeU, HyperTile, SelfAttentionGuidance, Kohya HRFix (also with hires fix), Mahiro CFG, APG and the guidance limiter, DynamicThresholding, LatentModifier, RescaleCFG, Advanced Model Sampling and MultiDiffusion, and FreeU in img2img and Soft inpainting in inpaint. `/sdapi/v1/scripts` and `/sdapi/v1/script-info` list the same scripts with the same arguments. Kohya HRFix keeps its accordion with checkbox and radios, without the input accordion and dropdowns of the dev-gradio4 version. The SVD and Z123 tabs and the ControlNet example (`--show-controlnet-example`) take `sources=["upload"]` for their input image in place of the Gradio 3 `source`, Generate in SVD and Z123 passes every control, the image included, to the checkpoint loader, the conditioning and the sampler in the same order as on Gradio 3, checked on CPU without a model, and the refresh button of Z123 gives its checkpoint list again: it passed the function in place of the list, which emptied the list on Gradio 3.
* Two hidden options write, as PNG files, what processing gets, to compare the UI with the API: `--dump-mask <dir>` the initial image and the mask of img2img, and `--dump-controlnet <dir>` of the ControlNet extension the image and the mask the preprocessor of each unit gets. `/sdapi/v1/cmd-flags` lists them. Without them nothing is written.
* `tools/ui_inventory.py` lists the components of a running server (`--url`) or of a saved `/config` (`--config`) by tab and accordion (type, label, value, choices, visibility) with the events that wire them, and gives the same list for the same UI on Gradio 3 and Gradio 4: form wrappers are left out, and renamed blocks, empty texts, Gradio 4 defaults, automatic event names and the targets of load events are normalized. `--diff` compares two lists or saved `/config` files, and `--declared` takes files of expected differences and can be repeated. Component updates go through `gr.update`, the form Gradio 4 keeps, instead of the per-component `update` methods that Gradio 4 removed.
* Checked in a headless Chromium on Gradio 4, with the same steps on Gradio 3 where they exist: txt2img and img2img with reuse seed, send to img2img, the hires fix size preview and the gallery upscale button, the gallery buttons and the image viewer, PNG info and generating with the pasted parameters, extras, extra networks, the style editor, the checkpoint merger, the extensions table, settings and Reload UI, drawing a mask with the mouse on the inpaint canvas and copying between the img2img tabs, the accordion of every built-in extension, prompt-bracket-checker, mobile, the family accordions with a family descriptor in place of the model, and ControlNet units with their preview, mask, Photopea and OpenPose (both served locally by the test), presets, Batch Folder, Batch Upload and Multi-Inputs, and the model list following the family when the checkpoint changes. On Gradio 4 the only console errors are the missing Wake Lock of the headless browser, the Gradio 4 client closing its own `/queue/data` stream, its heartbeat request aborted when a page reloads, and those of Reload UI while the server restarts (the page polling `/internal/ping`, which answers 404 for a moment after the server opens again, and the client reporting that its stream was cut).
* Generations from the Gradio 4 UI share the queue as on Gradio 3: two generations from two browser sessions and one from `/sdapi/v1/txt2img` started at the same time run one after the other and give the same images as one by one, and `/internal/progress` shows each task in queue, then active with no other task active, then completed, checked on CPU with SD1.5 at 64x64 and 8 steps against Gradio 3 and on the GPU with SDXL at 512x512. Interrupt and Skip cut only the task that is generating, and the queued tasks finish with their own image. The live preview comes in `/internal/progress` as a data URI with a growing id. Restore progress from a new page waits for the running task and gives back its gallery and infotext, and a task whose results were dropped gives the Couldn't restore progress message with the other outputs left as they are (`gr.update()` and `gr.skip()` are the same value in Gradio 4.40, so `restore_progress` keeps `gr.update()`).
* `--no-gradio-queue` has no effect on Gradio 4 and says so at startup. Gradio 4 sends every event of the page through its queue, and when `queue()` was not called it gave every event a concurrency limit of 1, so a second generation waited in the Gradio queue without showing up in `/internal/progress` (Waiting... instead of In queue). The queue is now set up with 64 concurrent jobs per event in every case.
* The checkpoint, Text Encoder and VAE quicksettings show the progress overlay again while their change runs, as on Gradio 3. Without it, a second checkpoint picked while the first change was running made Gradio 4 write each value back and fire the change again, so the checkpoint went back and forth between the two while the page was open, the page could end on another checkpoint than the server, and the handlers that read the loaded model during the switch logged TypeErrors. With the overlay the second pick waits until the first change has finished.
* `--gradio-auth` and `--gradio-auth-path` ask for a login on Gradio 4 as on Gradio 3: the page shows the login form, `/config`, `/file=` and the queue answer 401 without the session cookie, a wrong password is refused, and `/sdapi/v1/*` and `/internal/*` stay open as before (`--api-auth` covers the API). With Add user name to infotext the name of the logged in user goes to the infotext as on Gradio 3. `--subpath sd` serves the UI and the API under `/sd`, also without a reverse proxy, with the same components and the same API results as without it. Gradio 3 served them only behind a proxy that removes the prefix.
* `javascript/progressbar.js`, `hints.js`, `ui_settings_hints.js`, `mobile` and `prompt-bracket-checker` need no further change for Gradio 4. Checked in a headless Chromium on Gradio 4 and with the same steps on Gradio 3: the progress bar with its percentage and ETA, the live preview in the gallery, Interrupt with its Interrupting... placeholder (shown within 50 ms of the click on both), Skip, Restore progress after reloading the page and with dropped results, the tooltips of buttons and labels, the comments of the settings and the quicksettings list table, the Generate button under the results at 390 px, the bracket checker, the login form, and the UI under `--subpath` with its progress requests under the prefix. On the login page the webui scripts get a 401 until the login, as on Gradio 3.

## reForge: sampling host, schedule linker, recipes and torch.compile

The A1111 sampling loop keeps its code (`CFGDenoiser`, the `k_diff` and overlay samplers, prompt editing, `AND`, the callbacks) and now runs inside ComfyUI's real `CFGGuider.sample`, with `comfy/` still a verbatim copy of the pin. Schedule tables, the Zero Terminal SNR rescale and `alphas_cumprod` come from one place, on a device chosen by rule and never by where the model happens to be loaded. The extensions derived from ComfyUI nodes are rebuilt as copies of the pinned node bodies, the five `UnetPatcher` hooks that had no reader act again, and `--torch-compile` works on the reforge_comfy backend. With the default options, SD1, SD2 and SDXL keep their images, seeds and infotexts except where a line below says otherwise.

### Sampling host:
* The A1111 samplers (the k-diffusion names, the 36 overlay samplers, the Alter samplers, DDIM, PLMS and UniPC) sample inside `CFGGuider.sample` through an A1111 sampler and an already prepared `prepare_sampling` wrapper. Images, seeds and infotexts do not change.
* The "ldm patched (Comfy)" value of the `sd_sampling` setting is removed, and with it the setting. A1111 sampler names always run the A1111 implementation. A saved config that still selects that mode prints a warning at startup. Compared with the A1111 path, Euler, Euler a, Heun, DPM2 a and img2img with Euler a give the same image, the SDE samplers and DPM++ 2M differ slightly on SD1.5 (38 to 56 dB), and DPM++ SDE, DPM++ 2M SDE Heun and DPM++ 3M SDE give a different image on SDXL (13 to 22 dB). DPM2 and DPM fast, which failed with a `TypeError` in that mode, work.
* `TorchHijack` is installed only around the A1111 sampling loop. Samplers that call `torch.randn_like` outside that loop (SVD, Zero123, `sample_ar_video`, or Euler with `s_churn` through `comfy.sample`) no longer draw from the generator of the last A1111 generation, so their noise changes.
* SVD and Zero123 sample through the native host, ComfyUI's `CFGGuider` and `KSAMPLER` without changes. Their sigmas are computed on a CPU copy of `model_sampling` instead of wherever it lives, which can change the last bit. They write `shared.state` (step and current latent) and still ignore Interrupt and Skip, as before. An unknown sampler or scheduler name raises a `ValueError` instead of falling back to `euler` or `simple`.
* Overlay and scheduler settings are passed to the overlay samplers as keyword arguments by the A1111 layer instead of being read from `shared.opts` inside each function. In the WebUI nothing changes.
* The native mode (batch noise as in ComfyUI, integer seed, N-D and nested latents, stages) has no UI in this release. Two stages on the same model are not bit exact with one stage, because of the `process_latent_out`/`process_latent_in` round trip between them, the same as chained `KSamplerAdvanced` nodes in ComfyUI.

### Checkpoints:
* With "Maximum number of checkpoints loaded at the same time", re-activating a checkpoint that is already loaded also unloads the extra ones. Before, going back from a limit of 2 to 1 (for example after a refiner) left two checkpoints loaded.
* A checkpoint that is torn down is released at that point, together with the references the sampler kept to it, instead of whenever the garbage collector runs.

### Schedule linker:
* The Zero Terminal SNR rescale is computed on the CPU in fp32 and its `log` on the sampling device, always, also in the first generation after loading a checkpoint (NoobAI, or the "Zero Terminal SNR" option). In the test battery no image changed.
* On SD1 and SD2 the A1111 schedule table is always built on the sampling device, even if DDIM, PLMS or UniPC did not run before. With the Automatic scheduler some images change: 17 SD1/SD2 cases of the test battery, the worst at about 21 dB.
* The per-generation Zero Terminal SNR rescale is an object patch on the sampling clone instead of a write into the model. Third-party code that reads `unet.model.model_sampling` before loading sees, in the first generation after loading a ztsnr checkpoint, the table without that rescale. `unet.get_model_object('model_sampling')` returns the patched one, and the builtin extensions use it.
* Schedule tables and `alphas_cumprod` are served by the generation context, so samplers no longer move the model's `alphas_cumprod` between devices.
* The initial noise goes through `model_sampling.noise_scaling`. Images do not change.
* After a generation with Zero Terminal SNR, SD1 and SD2 without it give the same image with the Alter samplers (SA-Solver and SA-Solver-Pece included) as with the model freshly loaded.
* Non-discrete advanced model sampling (Continuous V, EDM and the flow modes) with Sigmas_merge and the Alter samplers: the table no longer depends on whether the model was loaded or on the previous generation.
* A SD1 or SD2 refiner with DDIM, PLMS or UniPC no longer depends on that model having run before as base with a timestep sampler. On GPU it failed if it had not.
* If an extension writes the model's `model_sampling` in place, generations with Zero Terminal SNR log a warning (once per change, with the previous and the new hash) and continue.
* Kept on purpose until the next stage: img2img and inpaint with a ztsnr checkpoint still use the table without the Zero Terminal SNR override, NoobAI still applies the ztsnr rescale twice (as in `main`), and Karras, Exponential and the other schedules that anchor on `sigma_max` still anchor on the rescaled `sigma_max` (about 4518 instead of 14.6), which is why DPM++ 2M Karras on NoobAI with ztsnr gives a washed-out image, as before and similar to ComfyUI. Superseded in the model families release: NoobAI applies the rescale once and the `sigma_max` anchor gets a warning and an opt-in setting (see Zero Terminal SNR and advanced model sampling there), while img2img and inpaint keep the table without the override.
* APG, LatentModifier and DynThres still assume timesteps from 0 to 999.

### Recipes (extensions derived from ComfyUI nodes):
* Advanced model sampling is rebuilt on a copy of the pinned ComfyUI node, with the linker and `noise_scaling` replacing its sampler patches. Flow tables no longer go through `exp(log)` and are built on a fixed device (SD3 cases at about 43 dB). In discrete mode the same table is used in the first pass and in hires. LCM with Zero SNR matches ComfyUI, and the Alter samplers with discrete mode run in fp64. EDM (Playground) and Continuous V use the sigma range of advanced model sampling in the first pass too, so their images change (13 and 22 dB in the test battery).
* Advanced model sampling Discrete with Zero SNR checked on a checkpoint that already has zsnr (NoobAI) applies the rescale once instead of twice, as in ComfyUI. With Zero SNR unchecked on such a checkpoint the schedule is built without zsnr, as in ComfyUI. Changed in the model families release: before it, Zero SNR unchecked kept the zsnr of the config, unlike ComfyUI.
* The `reForge-advanced_model_sampling_backported` extension is removed. `reForge-advanced_model_sampling` covers it. Lotus is no longer in advanced model sampling (the UI did not offer it and the pin does not have it).
* RescaleCFG runs after advanced model sampling. On a flow model it takes the flow branch instead of the eps/v conversion, so its images change (same subject, different lighting, 14 dB in the test battery). The UI, `args_from` and the infotext list advanced model sampling first.
* RescaleCFG, Mahiro and the frozen nodes (FreeU, HyperTile, SAG, Kohya downscale, ToMe, PhotoMaker, SVD and Zero123 nodes) run copies of the pinned node bodies, whose upstream hash `tools/comfy_sync.py check` watches. `ldm_patched.contrib.nodes_*` keeps the node classes and their helpers, but no longer re-exports what those modules imported (`randint`, `rearrange`, `einsum`, `torch`, `math` and similar).
* PhotoMaker builds its ID encoder again (it failed with `KeyError: 'model_type'`), and its conditioning reaches the UNet (verified on CPU only).
* MultiDiffusion clones the UNet before writing its options, so they no longer stay on the shared model.

### Hooks and ControlNet readers:
* The five `UnetPatcher` hooks that had no reader act again: `alphas_cumprod` modifiers, block modifiers, block inner modifiers, and the ControlNet conditioning modifiers and model function wrapper.
* reference_adain and reference_adain+attn go from doing nothing to acting, and so do tile_colorfix and tile_colorfix+sharp (verified on CPU only). reference_only with a batch larger than 1 uses per-image indices (batch larger than 1 verified on CPU only).
* InstantID acts with its ControlNet (verified on CPU only). Next to a Control-LoRA, that unit runs without the face embeddings instead of failing.
* ControlNet reads the advanced weights written by the unit script again, as Forge did. The A1111 inpaint mask is applied to the control when the unit has no image of its own, and in the hires pass canny and MLSD use the soft projection.
* Two differences from Forge: the conditioning modifiers of a unit are not passed on to the earlier networks of the chain, and `advanced_weighting` in list form (the IP-Adapter one) has no effect on ControlNet.
* Every ControlNet kind that ComfyUI's loader recognizes (cldm in the original and diffusers layouts, Control-LoRA, T2I adapter, Stable Cascade and the DiT ControlNets) loads through `comfy.controlnet.load_controlnet_state_dict`. The ControlNet builder of the fork, kept while the GPU runs compared both paths, is removed. A file the loader does not recognize still goes to the T2I adapter loader, as before.
* Known limitation: SpotDiffusion still fails with a 500 on `store.sigmas`, as it did before this release.

### Ports from main:
* "Prefer Prompt" and "Prefer ControlNet" act again, from the UI and from the API (#500). They had no effect on either path, in `dev` or in `main`, because the unit carries `control_mode` as an enum and the script compared it with its `.value`.
* With the A1111 inpaint mask and a unit without an image of its own, each iteration uses its own rows of the mask (#500). With a batch count of 3 or more it no longer fails with a size error (verified on CPU only).
* Union ControlNets (xinsir) in diffusers format load with their union layers (#499, verified on CPU only).
* With "Prefer to load Upscaler in half precision", a DAT or HAT model that does not run in bf16 switches to fp32 once, with a warning in the log, instead of failing (#498).
* Preprocessors with their own model that build a `ModelPatcher` in `setup_model_patcher` (`normalbae`, `inpaint_only+lama`) no longer fail with a `TypeError` about `current_device` the first time they are used (#501).
* The DPM2 fix of #498 is not needed here: DPM2 always runs the A1111 implementation since the "ldm patched (Comfy)" mode is gone. The `ldm_patched` side of #500 is covered by the ControlNet readers above.

### torch.compile:
* `--torch-compile` works again, which replaces the notice of the previous release. The diffusion model is compiled through an `APPLY_MODEL` wrapper on the UNet patcher, LoRA is merged into the weights outside the graph, and loading, LoRA and sampling use the same grad mode, so applying, changing or removing a LoRA does not recompile. Height and width are dynamic, so hires does not recompile for each size. Verified on GPU on SDXL: six LoRA changes in a row (apply, a second LoRA, both, a different weight, a LoRA with diffusers key names, and removing it) run with no recompilation, and a hires pass from 1024 to 1536 does not recompile.
* `--torch-compile-mode` and the inductor flags (`--torch-compile-max-autotune`, `--torch-compile-epilogue-fusion` and the rest) are passed as inductor options. CUDA graphs stay off unless `--torch-compile-cudagraphs` is given: `reduce-overhead` and `max-autotune` alone run without them and log why. CUDA graphs are never used with sage attention: with inductor they are turned off with a warning, and the `cudagraphs` backend runs without compiling.
* The recompile limit is 64 per frame, and the inductor cache lives under `cache/inductor` in the data dir unless `TORCHINDUCTOR_CACHE_DIR` is set.
* The model runs without compiling, with a warning, while block modifiers are set (reference and tile_colorfix), while it is partially loaded (lowvram), while weight wrapper patches are set, or when it has W4A8 weights.
* Sage attention is wrapped as a custom op, so it does not break the graph. The op is registered only with `--torch-compile`.
* The guards on the four per-step keys of `transformer_options` (`sample_sigmas`, `cond_or_uncond`, `uuids` and `sigmas`) are all dropped, including the tensor guards (dtype and shape of `transformer_options['sigmas']`) and the content guards of `cond_or_uncond`. Shape and dtype guards are kept only for the model inputs. A patch that reads the order of cond and uncond inside the graph (SAG, IP-Adapter) keeps the order of the first compilation.
* The SD path (the UNet loaded by `load_model_for_a1111`) marks height and width of its 4D latents as hard dynamic dims (`mark_dynamic`). The families loaded by roles get soft marks (`maybe_mark_dynamic`) that follow their latent layout: an image family marks height and width of its 4D latent (of its 5D latent when the format is 3D), a video family marks frames, height and width of its 5D latent, and an audio-video family, which receives the list of latents the pin unpacks, marks each element: frames, height and width of the video latent and the time of the audio latent (axis 2 of the `[B, C, T, F]` audio latent of LTX-2, axis 3 of the `[B, C, 2, T]` audio latent of MiniMax H3). With a soft mark, a model that specializes one of those dims recompiles instead of failing (Wan specializes the frames in its RoPE). An input with another number of dimensions compiles with static shapes.
* `--torch-compile-static` compiles with static shapes: no dimension of the latent is marked dynamic and torch.compile runs with `dynamic=False`, so each new resolution, batch size or prompt length compiles again. The kernels are specialized for each shape and can run faster, at the cost of more recompilations. With the flag, the `torch.compile:` line of the log ends with `, static shapes`. Measured on the GPU on 3 December, it samples 2 % faster on MiniMax H3 (median 7.19 against 7.04 it/s) and 3 % faster on Anima (40.3 against 39.1 it/s), at the cost of one compilation per prompt length where the text encoder does not pad to a fixed length: MiniMax H3 compiled 16 graphs, about 7 seconds per new length, where the dynamic shapes compiled none again. Anima's text encoder pads to a fixed length, so it recompiles only with very long prompts (300 words), in both modes.
* Anima compiles with `--torch-compile` (inductor `default` and `max-autotune-no-cudagraphs`, with the PyTorch, xformers and flash attention of the backend). Its compilation is deterministic, has no graph breaks and happens once per latent shape, about 1 minute with an empty inductor cache on an RTX PRO 6000 and reused from the inductor cache after that. Its images stay within the band that any change of attention kernel produces in bf16 for this family (median about 27 dB PSNR against eager, img2img and inpaint above 40 dB), so they are not bit-identical to eager. LoRA applies as in eager.
* `--torch-compile` compiles every family loaded by roles, not only the ones with a verified compile window. `compile_verified` in `modules_forge/family_hints.py` stays as documentation of the families whose compile window was measured against eager, and the hidden option `torch_compile_unverified_families` is gone. Loading a family without a verified compile window logs `Notice: <family> compiles without a verified compile window, report problems with torch.compile on this family`, so the log of a report shows when the family was not measured under compile.
* A compile window is verified when compile moves no further from eager than an eager control that only changes the attention kernel (xformers against PyTorch attention) on the same cases. For Anima and MOSS-Image each case has a floor 3 dB under the lowest case of the control (20 dB at least) and the median stays within 2 dB of the control. For MiniMax H3, LTX 2.5 and Krea2 each case has a floor 6 dB under the same case of the control and the median of the differences per case is -2 dB or more. Audio has no floor per case, because the eager control already decorrelates the track: its median SNR stays at most 3 dB under the control. `compile_verified` follows the `default` mode.
* MiniMax H3, LTX 2.5 and Krea2 compile windows are verified. As with Anima, their images are not bit-identical to eager and stay within the band of an eager control that changes the attention kernel on the same cases (median PSNR against eager, measured on 3 December): MiniMax H3 22.4 dB with `default` (control 22.9 dB) and 22.1 dB with `max-autotune-no-cudagraphs`, LTX 2.5 20.7 dB with `default` (control 17.8 dB), and Krea2 28.4 dB with `default` (control 29.1 dB) and 29.4 dB with `max-autotune-no-cudagraphs`. MiniMax H3 Image has no compile window yet.
* The MOSS-Image compile window is verified: median 34.1 dB PSNR against eager with `default`, against 35.8 dB of the eager control that changes the attention kernel. The edit case with a reference image moves 4 dB further from eager than a change of kernel (24.3 against 28.6 dB) and stays within the rule. `max-autotune-no-cudagraphs` moves further from eager on break-literal (see below).
* Flux.2 Klein compile window measured on 3 December and not verified: the eager control that changes the attention kernel stays at 40 dB PSNR against eager, while compile moves to 31 to 40 dB depending on the weights and mode (bf16 35.5 dB and GGUF Q4_K_M 31.5 dB with `default`, 39.8 and 34.1 with `max-autotune-no-cudagraphs`, 29.5 and 31.2 with xformers), 5 to 10 dB further than a change of kernel, deterministic between runs. The family still compiles with `--torch-compile` and logs the unverified notice. GGUF weights move the most.
* Sampling speed with a warm compile against eager, inductor `default`, on an RTX PRO 6000 on 3 December (8 steps with CFG):
  * LTX 2.5: 3.8-4.0 to 5.9-6.3 it/s, +55 to +67 %.
  * Anima: 21-65 to 24-73 it/s depending on the case, +6 to +15 %, median about +10 %.
  * MiniMax H3: 4.4-7.0 to 4.5-7.1 it/s, +1 to +9 %, median +3 %.
  * Krea2: 3.8-12.0 to 4.7-13.3 it/s on the four cases measured warm (Turbo at 8 steps and Raw at 12 steps), +10 to +21 %, median about +11 %.
  * SDXL at 1024x1024: 1.76 to 1.72 s per image, about 2 %.
* A new graph compiles cold in about 44 s on Anima, 15 s on MiniMax H3 and 25 s on LTX 2.5, and on SDXL in 10 s with the inductor cache and 36 to 45 s without it. Each new shape (resolution, batch size, hires steps, a model change) compiles the first time it runs. Compile with xformers is as fast as with PyTorch attention.
* Known limitation: switching between checkpoints of the same family, a quantized checkpoint (nvfp4, fp8 scaled, int8) compiles again every time it is loaded again, because its mixed precision operations are a class created on each load (`comfy.ops.mixed_precision_ops`) and the guards of torch.compile compare the type of the modules. A bf16 checkpoint loaded again reuses its graph. Measured on Krea2 on 3 December alternating the Turbo nvfp4 and the Raw bf16 files: the Turbo file compiled again on every reload (about 40 s), the Raw file did not.
* With the dynamic shapes of the default, the first generation of each shape runs the graph specialized to that shape, and when another shape triggers the dynamic recompilation the numerics change once: about 27 dB PSNR between the first generation and a repeat with the same seed, the same magnitude as a change of attention kernel. From then on every generation is reproducible. With `--torch-compile-static` a seed is reproducible from the first generation. Measured on MiniMax H3 and Anima on 3 December.
* `max-autotune-no-cudagraphs` is not faster than `default` on any family, and it moves further from eager in one case per family: Anima t2i-turbo 21.9 dB against 29.6 dB of the eager control, MOSS-Image break-literal 29.3 against 39.0 dB, LTX 2.5 i2v 15.0 against 24.1 dB. The recommended mode is `default`.
* Known limitation: Krea2 and Flux.2 Klein with `--use-flash-attention` and `--torch-compile` fail with `AssertionError: expected size 1536==1536, stride 128==3072 at dim=1; expected size 24==24, stride 196608==128 at dim=2. Error in op: torch.ops.comfy.flash_attn.default` (sizes from Flux.2 Klein, Krea2 fails the same way). The fake kernel of ComfyUI's flash attention custom op does not reproduce the strides of the real output for the layout of these families, and upstream has not changed it as of 3 December. Use PyTorch attention (the default) or xformers.
* A family that compiles is built with ordinary weights (its text encoder and VAE stay in inference mode). Its weights built in inference mode and moved to the GPU outside inference mode, as a compiled model is loaded, became neither inference nor ordinary tensors and failed every generation with `Inference tensors do not track version counter`, seen on Anima before its compile window.
* A compiled model with quantized weights (fp8 scaled, int8 or nvfp4) can be unloaded or offloaded by the backend during a generation, as when the text encoder or the VAE needs its memory. Before, that failed with `Cannot set version_counter for inference tensor` since the compiled models of the previous release.
* Sage attention (`--use-sage-attention` and `--use-sage-attention3`) applies to the SD UNet path only, so a family loaded by roles compiles with the attention the backend has (PyTorch, xformers or flash), and its CUDA graphs are not turned off because of sage. Superseded in the model families release, where sage applies to the diffusion model of every family.
* With `--torch-compile-cudagraphs` and no sage attention on the model, CUDA graphs are on in every inductor mode, `default` and `max-autotune-no-cudagraphs` included, because the flag adds `triton.cudagraphs` to the options of the mode. Only `max-autotune` with the flag is verified on the GPU, on SDXL (see the previous release), and no family loaded by roles was measured with CUDA graphs.
* Known limitation: a checkpoint loaded during the generation (refiner, hires checkpoint, or a checkpoint change in the loop) keeps inference weights when its UNet is created on the device it samples on: on CPU, with `--always-high-vram` (or shared memory), or when ComfyUI creates it on the GPU because there is more free VRAM than free RAM and the model fits. Then there is one recompilation per weight state, not one per LoRA change. The same happens when MultiDiffusion with a ControlNet that brings a VAE reloads the UNet. With a refiner and LoRA there can be one more compilation.
* Known limitation: HyperTile, SAG and FreeU recompile under compile. On SDXL at 1024 px, the first generation with HyperTile adds 20 recompilations and 4 graph breaks (HyperTile picks its tiles with `torch.randint(...).item()`), SAG adds 2 recompilations and FreeU 1, with every attention mode. None reaches the recompile limit. Against the same attention without compile, HyperTile gives 29 dB with PyTorch attention and 23 dB with sage attention 2, SAG 35 and 32 dB, and FreeU 36 and 26 dB, while plain generations stay at about 36 and 31 dB. IP-Adapter was not measured under compile.
* `max-autotune` with `--torch-compile-cudagraphs` (without sage) is verified on GPU: CUDA graphs are recorded and replayed, no image comes out constant and no CUDA graph output is overwritten. The first compilation of each shape with an empty inductor cache takes about 5 minutes (autotuning plus recording the CUDA graph), and under 30 seconds once the cache is warm.
* Attention under compile, measured on SDXL against the same attention without compile: PyTorch attention (median 36 dB), xformers 0.0.36 (38 dB), sage attention 2 (31 dB) and sage attention 3 (30 dB) compile without graph breaks of their own, and FlashAttention 2 (`flash-attn` 2.8.3) compiles in a short test. FlashAttention 3 is for Hopper and does not run on Blackwell, so `--use-flash-attention` means FlashAttention 2.
* Split and sub-quadratic attention are not supported under compile: their variable-size chunks made dynamo recompile until its limit (159 recompilations on a short SDXL test) and then fall back to eager anyway. With `--attention-split` or `--attention-quad` the model now runs without compiling and a warning is logged once.
* `--use-sage-attention3` selects SageAttention 3 (Blackwell only, the `sageattn3` package) for the UNet, the same way `--use-sage-attention` selects sage attention 2, instead of printing a warning and doing nothing. Layers the kernel does not take (sequences of 1024 tokens or less, heads other than 64 and 128, masks) use PyTorch attention, so SD1.5 runs entirely on PyTorch attention and logs an error per call, and SDXL at 1024 px uses it only on its largest level. Its FP4 quantization moves images about 3 dB further from PyTorch attention than sage attention 2 (median 26 dB against 29 dB on the same SDXL images). Under compile it runs as a custom op, never with CUDA graphs, and a hires pass that crosses the 1024 token threshold recompiles once.
* xformers is opt-in with `--xformers` (or `--force-enable-xformers`), as in A1111: without the flag PyTorch attention stays the default even if xformers is installed. Before, the backend picked an xformers build with its own C++ library by itself. xformers 0.0.36 and later, whose kernels come from the `mslk` package and which have no C++ library of their own, are detected through `xformers.ops` when the flag is given. The UNet then uses xformers and the VAE keeps PyTorch attention, because the `mslk` kernel does not run the single 512-wide head of the VAE. Against PyTorch attention the images differ slightly (median 38 dB, lowest 30 dB on the same SDXL images).
* This replaces the earlier torch.compile work that patched `ldm_patched` and was never published: the `apply_model` wrapper, the recompile limit and the inductor cache are redone in `modules_forge/torch_compile.py`, and the sage custom op in `modules_forge/attention_sage.py` on top of abdd8a7e. The `requires_grad` change and the API middleware fix of that work are already in `dev`.

### For extension authors:
* `k_diff/k_diffusion/external.py` is removed. The A1111 schedule table classes (`CompVisDenoiser`, `CompVisVDenoiser` and the rest) live in `modules_forge/sampling_link.py`. The k-diffusion training scaffolding (`augmentation`, `config`, `evaluation`, `gns`, `layers`, `models`, `train.py` and the configs) is removed, and `k_diffusion` keeps `sampling` and `utils`.
* `UnetPatcher.compile_model` and the dead `forge_sample` are removed.
* Every step, the wrappers and callbacks of the current UNet are merged into `transformer_options`.
* In DDIM, PLMS and UniPC, `transformer_options["sample_sigmas"]` carries integer timesteps, not sigmas.
* The overlay samplers (`modules_forge/samplers_extra.py`) and the reForge schedulers (`modules_forge/schedulers_extra.py`) no longer read `shared.opts`. Each option is a keyword argument named after its setting (for example `euler_og_s_churn` or `reforge_karras_rho`) with a default of `None`, and there is no fallback to `shared.opts`. Code that calls one of these functions directly without them gets `None`: `sample_euler` and `get_sigmas_karras`, among others, fail with a `TypeError`, and `get_ancestral_step` without `eta` adds no ancestral noise. Where a function also takes its own `eta` or `s_noise`, that argument still wins. `modules_forge.sampler_options.sampler_kwargs(func)` and `scheduler_kwargs(scheduler_name)` return the current settings as these keyword arguments.

## reForge: reforge_comfy backend

The backend moves from the `ldm_patched` fork to `comfy/`, a verbatim copy of ComfyUI 026ed501 (see the Backend section of the README). The A1111 sampler names and the 36 samplers of the reForge overlay keep their previous code.

### Behavior changes:
* Every cond carries a stable `uuid` during a generation, and the current patcher (the refiner's after a switch) is cleaned up when sampling ends, also after an error. ControlNet with a refiner no longer stays attached.
* `transformers` 4.57.6 and `huggingface_hub` 0.36.2, and `comfy-kitchen` and `comfy-aimdo` are installed. Extensions that pin an older `transformers` may conflict.
* Pinned memory, async weight offload and dynamic VRAM are off by default, unlike ComfyUI. `--pin-shared-memory` and `--async-offload` turn the first two on. Superseded in the model families release: they follow the ComfyUI defaults and `--pin-shared-memory` does nothing (see Dynamic VRAM there).
* `--cuda-stream`, `--use-sage-attention3`, `--always-normal-vram`, `--disable-ipex-hijack`, `--nightly-builds` and `--directml` print a warning and do nothing. `--fast` without arguments enables `fp16_accumulation`, `fp8_matrix_mult` and `cublas_ops` (not `autotune`), and `--allow-fp16-accumulation` is passed as `--fast fp16_accumulation`. Superseded in the sampling host release for `--use-sage-attention3`, which selects SageAttention 3 for the UNet.
* `--torch-compile` prints a notice that compilation is not available on the reforge_comfy backend yet and runs without compiling. Superseded in the sampling host release: `--torch-compile` compiles.
* The `[LORA] Loaded ...` print of the old backend is gone.
* `extra_weight_calculators['fooocus']`, already unused, is removed.
* `safer_set_attr` is removed: an error in `set_attr` is raised instead of being swallowed.
* `import ldm_patched.*` from an extension still works through a compatibility alias that warns once per module. `ldm_patched.pfn`, `contrib.external`, `modules.args_parser`, `modules.checkpoint_pickle`, `_ATTN_PRECISION` and anything the new backend does not have fail to import.
* A foreign `comfy` package on `sys.path` stops the startup with a message.
* `ModelPatcher.clone` copies the lists and dicts of `model_options` but not the objects inside `transformer_options`: those objects (such as the IP-Adapter attention patch) are shared between a patcher and its clones. Two IP-Adapter units in one generation give the same result as before.
* A checkpoint without a detectable UNet, or without CLIP and without a separate text encoder, fails to load with a readable error.
* The "Comfy" sampler names and the alternative samplers outside the overlay (`lms`, `dpm_2`, `dpmpp_2m`, `dpm_fast`, `dpm_adaptive`, `ddpm`, `er_sde`, `res_multistep*`, `sa_solver*`, `seeds_2/3`, `gradient_estimation*`, `exp_heun_2_x0*`) run the ComfyUI implementation and their seeds can change. The noise still comes from the WebUI seed.
* `edit_strength` (weighted `AND`) is computed with a different floating point order, so it is not bit exact, and a change to `args["input"]` made by a pre-CFG function is no longer propagated.
* With the CFG hooks, `post_cfg` functions now receive `cond_denoised` already extrapolated by the `AND` weights instead of the weighted average (only the builtin Mahiro extension reads it).
* With `--use-sage-attention` only the UNet uses sage. IP-Adapter, reference, SAG and extensions that call `optimized_attention` directly get PyTorch attention, so their images change without an error.
* `SDXL_flux2` checkpoints in diffusers format are no longer detected. Its latent scale and shift move from the VAE to `process_in`/`process_out`: code that calls `vae.encode` and then `process_in` gets the same latents, code that uses `vae.encode` alone gets unscaled latents.
* The text encoder selector also lists standalone CLIP files, loaded through `comfy.sd.load_clip`. A text encoder from another model family fails with a readable error.
* The "FP8 weight" and "Cache FP16 weight for LoRA" options are replaced by "Diffusion model dtype" (Automatic, fp16, bf16, fp8_e4m3fn, fp8_e5m2). Old infotexts with "FP8 weight" are read and ignored, new ones write "Weights format". A checkpoint with an unknown quantization format fails with a readable error. With a LoRA on fp8 weights and partial offload, the computation runs dequantized.
* Zero terminal SNR with the advanced model sampling script in Flux mode no longer fails.
* `--use-ipex` stops the launcher with a message that points to the `main` branch.
* With a CUDA 12.6 torch (GPUs older than Turing), comfy-kitchen warns on every startup that its kernels need CUDA 13.0 and runs in eager mode.
* Python 3.15 is not supported: Gradio 3.41.2 blocks it.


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
  