# Supported models

The model classes the backend registers in `comfy.supported_models.models`, in detection order, at the ComfyUI commit in `comfy_upstream.txt` (116 classes). reForge adds one more at startup, `SDXL_flux2` (SDXL with a 32-channel Flux.2 latent, `modules_forge/families.py`), which takes the A1111 path.

What each status means:

- **A1111 path**: SD1, SD2 and SDXL checkpoints and their variants run on the classic A1111 path. `modules_forge/families.py` picks it for subclasses of `SD15`, `SDXL` and `SDXLRefiner` and for `SD20` itself, so other classes built on SD2 (unCLIP, the x4 upscaler, Lotus) are not on it.
- **generates natively, verified against ComfyUI**: the families in the README table. They have defaults, variants and recipes in `modules_forge/family_hints.py`, and the cases listed in `CHANGELOG.md` are identical to ComfyUI. A family without them also counts as verified when its outputs match ComfyUI with the text encoder and VAE picked by hand (Flux.2).
- **loads, not verified**: the backend detects them from the weights. reForge lists their diffusion models as checkpoints (setting "List diffusion models as checkpoints", on by default), loads them from one checkpoint or by role (diffusion model, text encoder and VAE) and samples them on the same native path as the verified families, without family defaults, variants or recipes, except `WAN22_WanDancer`, whose recipe gives the same output as ComfyUI with the test case and whose defaults and output are not verified. Nothing checks the result. A separate text encoder loads with the text encoder type `modules_forge/family_hints.py` names for the class (its `CLIPTYPE` table, which covers every image class whose text encoder ComfyUI picks by type) or with ComfyUI's default type, and the hints of the image classes name the label, the kind when the latent format says video for an image model, and the text encoder and VAE files the Automatic choice takes. The load can still stop with an error or the images can be wrong. Video models get the Video accordion with the frame rule of their latent format, and the video comes out as an mp4 by the same path as the verified families, without audio and without verification.
- **loads, smoke-verified**: the classes whose `smoke_verified` flag in `modules_forge/family_hints.py` is true. The flag is set only after the class passed its smoke window: a short txt2img by role (as a checkpoint for HiDream-O1, which has no separate parts) at a tiny size and with few steps (a short video for video models, and for audio models, before their pipeline existed, the stop before sampling), on the GPU, against ComfyUI with the same files, without a `Traceback` and without constant images or frozen videos. It says the class loads and samples on the native path, not that its defaults, variants or recipes are right. The smoke windows ran on 3 and 4 December: 33 image classes and 11 video classes have the flag and show the status `loads, smoke-verified` in the table below.
- **dedicated tool path**: models whose `kind` in `modules_forge/family_hints.py` is `other` (vision, depth/geometry, object detection, segmentation, diffusion super-resolution, restoration, and 3D / multi-view). They are excluded from the main diffusion checkpoint selector (`txt2media`/`img2img`) and cannot be loaded as prompt-driven checkpoints, running instead through their dedicated pipelines (`Extras` postprocessing accordions, `ControlNet` preprocessors, `Video` tab, or the standalone `3D` tab) and REST APIs (`/sdapi/v1/vision/*`, `/sdapi/v1/upscale/*`, `/sdapi/v1/3d/*`), alongside standalone non-ComfyUI models such as `BiRefNet`, `MoGe` v1/v2/v3, `SAM3D Body`, `SUPIR`, `SwinIR`, and `ScuNET`.
- **not supported**: img2img and inpaint of the audio models. The seven audio families, Stable Audio Open, Stable Audio 3, ACE-Step 1.0 (`ACEStep`), ACE-Step 1.5 (`ACEStep15`), ACE Music v1 Flash (`AceMusicFlash`), MiniMax Music 3 (`MiniMaxMusic3`) and YuE2 (`YuE2`), generate natively in txt2img and stop in img2img and inpaint before sampling with "native pipeline not implemented yet for audio models (<label>, <class>)" (the hints give them kind `audio`, also to ACE-Step 1.0, whose latent format is 2D). `SVD_img2vid` and `Stable_Zero123` also need an input image and are not excluded from loading, though their dedicated legacy SVD and Zero123 tabs only exist on `main-pre-newbackend`.


Wan Fun Control (`WAN21_FunControl2V`) generates through the video conditioning recipe `wan_fun_control`, ComfyUI's WanFunControlToVideo, on by default: it takes `control_video` and the first frame from the API and writes them into the positive and the negative prompt. The Wan 2.2 Fun Control 5B file detects as `WAN22_T2V`, and its `fun_control` variant, detected from the file name, runs `wan22_fun_control`, ComfyUI's Wan22FunControlToVideo, with `control_video` and the first reference image. Both recipes are identical to ComfyUI bit for bit on the GPU.

Wan Fun Camera 2.1 and 2.2 (`WAN21_Camera`, `WAN22_Camera`) generate through the video conditioning recipe `wan_camera`, on by default: ComfyUI's WanCameraEmbedding turns `camera_pose` from the API (Static when the request leaves it out) and the recipe arguments `speed`, `fx`, `fy`, `cx` and `cy` into the camera embedding, and ComfyUI's WanCameraImageToVideo writes it, with the first frame, into the positive and the negative prompt. ComfyUI's template runs Wan 2.2 Fun Camera as a pair of experts, high noise then low noise, each with its own model: the native path samples one diffusion model, so only the low noise expert is supported and it samples the whole schedule alone. The recipe is identical to ComfyUI bit for bit on the GPU, with Wan 2.1 and with the Wan 2.2 low noise expert.

Wan 2.2 S2V (`WAN22_S2V`) and HuMo (`WAN21_HuMo`) generate through the video conditioning recipes `wan_s2v` and `wan_humo`, on by default: ComfyUI's AudioEncoderEncode encodes the first of `reference_audios` from the API with the audio encoder of the role, the file their hints name (`wav2vec2_large_english_fp16` and `whisper_large_v3_fp16`, loaded on Automatic from `models/audio_encoders`), and ComfyUI's WanSoundImageToVideo or WanHuMoImageToVideo writes it, with the first reference image and, for S2V, `control_video`, into the positive and the negative prompt. Without an audio encoder they run without audio. WanDancer (`WAN22_WanDancer`) generates through `wan_dancer`: ComfyUI's WanDancerEncodeAudio reads the audio itself, with no audio encoder, and derives the fps the model gets from the length of the audio and `video_frames` (by default the frames of the request), and ComfyUI's WanDancerVideo writes it, with the first frame, into both prompts. The frames of the request set the length of the video in the three. `wan_s2v` and `wan_humo` are identical to ComfyUI bit for bit on the GPU. `wan_dancer` gives the same output as ComfyUI with the test case, all NaN with a 1 s test audio, and is not verified with real music.

Wan 2.2 Animate (`WAN22_Animate`), Wan Animate 2 (`WAN_Animate2`), SCAIL and SCAIL 2 (`WAN21_SCAIL`, `WAN21_SCAIL2`) generate through the video conditioning recipes `wan_animate`, `wan_animate2` and `wan_scail`, ComfyUI's WanAnimateToVideo, WanAnimate2ToVideo and WanSCAILToVideo, each on by default for its classes. They take the first reference image of the request as the reference image and `pose_video` from the API, Animate also `face_video`, `background_video` and `character_mask` (an image or a video read as a mask: 1 minus its alpha channel when the alpha varies over the file, else the luminance of each frame, so an opaque file or a palette PNG without transparency gives its luminance). The pose and face videos come preprocessed: reForge runs no pose or face detection. They run one segment, without `continue_motion`, `previous_frames`, clip vision, the second pose prompt of Animate 2 (the positive prompt takes its place, as in the node), the Animate 2 cache or the SCAIL 2 identity masks. Animate and Animate 2 cut the latent frame of the reference before the decode, so the video has the frames of the request. SCAIL takes sides in steps of 32. The SCAIL 2 weights of ComfyUI are nvfp4 and mxfp8, which run natively on a Blackwell GPU (compute capability 10 or higher). The recipes are identical to ComfyUI bit for bit on the GPU.

`--torch-compile` compiles every class that generates natively or loads, whatever its status. The status does not cover compile: the families whose compile window was measured against eager are marked `compile_verified` in `modules_forge/family_hints.py` and listed in [model_families.md](model_families.md), the others compile with a notice in the log and nothing checks the result under compile.

How the classes without hints for every part load by role:

- Pixel space classes (`ZImagePixelSpace`, `PixelDiTT2I`, `ChromaRadiance`, `SenseNovaU15`) sample RGB pixels: loaded by role they take no VAE file, as the `pixel_space` choice of ComfyUI's VAELoader.
- Classes whose text encoder is two, three or four files load it from a folder in `models/text_encoders` that holds exactly those `.safetensors` files, or a GGUF text encoder for one of them, chosen in the Text Encoder setting, as ComfyUI's Dual, Triple and Quadruple CLIP loaders. Two files: Flux.1 with `clip_l` and `t5xxl`, Kandinsky 5 image and video with Qwen2.5-VL 7B and `clip_l`, NewBie on `Lumina2` with `gemma_3_4b` and `jina_clip_v2`, HunyuanVideo with `llava_llama3` and `clip_l`, HunyuanVideo 1.5 with Qwen2.5-VL 7B and `byt5_small_glyphxl`, ACE-Step 1.5 with its two Qwen3 files. Three files: SD3 with `clip_l`, `clip_g` and `t5xxl`. Four files: HiDream-I1 with `clip_l`, `clip_g`, `t5xxl` and `llama`. ComfyUI builds three files only as SD3's encoder and four only as HiDream-I1's, so another class stops with an error. One file alone loads a different encoder, or only that part of it.
- HiDream-O1, also a pixel space class, runs its text encoder inside the diffusion model: its single file is indexed as a checkpoint and loads whole, without a text encoder or VAE file.

| Class | What it is | Status in reForge |
|---|---|---|
| `LotusD` | Lotus, depth and normal estimation on SD2 | Extras (Depth & Geometry) and ControlNet (`depth_lotus`), GPU-verified (excluded from checkpoint list) |
| `Stable_Zero123` | Stable Zero123, new views of an object from one image | loads, not verified |
| `SD15_instructpix2pix` | InstructPix2Pix on SD1.5, image editing | A1111 path |
| `SD15` | Stable Diffusion 1.x, image | A1111 path |
| `SD20` | Stable Diffusion 2.x, image | A1111 path |
| `SD21UnclipL` | Stable Diffusion 2.1 unCLIP (CLIP-L), image variations | loads, not verified |
| `SD21UnclipH` | Stable Diffusion 2.1 unCLIP (OpenCLIP-H), image variations | loads, not verified |
| `SDXL_instructpix2pix` | SDXL instruct editing model, image editing | A1111 path |
| `SDXLRefiner` | SDXL refiner, image | A1111 path |
| `SDXL` | SDXL, image | A1111 path |
| `SSD1B` | Segmind SSD-1B, distilled SDXL, image | A1111 path |
| `KOALA_700M` | KOALA 700M, distilled SDXL, image | A1111 path |
| `KOALA_1B` | KOALA 1B, distilled SDXL, image | A1111 path |
| `Segmind_Vega` | Segmind Vega, distilled SDXL, image | A1111 path |
| `SD_X4Upscaler` | Stable Diffusion x4 upscaler, image upscaling | Extras (Diffusion Upscale) and `/sdapi/v1/upscale/run`, GPU-verified (excluded from checkpoint list) |
| `Stable_Cascade_C` | Stable Cascade stage C (prior), image | loads, not verified |
| `Stable_Cascade_B` | Stable Cascade stage B, image | loads, not verified |
| `SV3D_u` | SV3D, orbit views of an object from one image | 3D tab (`SV3D` multi-view orbit `.mp4`) and `/sdapi/v1/3d/run`, CPU-verified (excluded from checkpoint list) |
| `SV3D_p` | SV3D with camera poses, orbit views of an object from one image | 3D tab (`SV3D` multi-view orbit `.mp4`) and `/sdapi/v1/3d/run`, CPU-verified (excluded from checkpoint list) |
| `SD3` | Stable Diffusion 3 and 3.5, image | loads, smoke-verified |
| `StableAudio3` | Stable Audio 3, audio from text through its `sa_latent` recipe | generates natively, verified against ComfyUI |
| `StableAudio` | Stable Audio Open, audio from text through its `sa_latent` recipe, with `seconds_start` and `seconds_total` through `sa_conditioning`, off by default | generates natively, verified against ComfyUI |
| `AuraFlow` | AuraFlow, image | loads, smoke-verified |
| `PixArtAlpha` | PixArt-alpha, image | loads, smoke-verified (fails with `ZeroDivisionError` when width plus height is 520 px or less (256x256, for example), as in ComfyUI: tested at 512x512) |
| `PixArtSigma` | PixArt-sigma, image | loads, smoke-verified (fails with `ZeroDivisionError` when width plus height is 520 px or less (256x256, for example), as in ComfyUI: tested at 512x512) |
| `HunyuanDiT` | Hunyuan-DiT, image | loads, smoke-verified |
| `HunyuanDiT1` | Hunyuan-DiT 1.0, image | loads, smoke-verified |
| `FluxInpaint` | Flux.1 Fill, inpainting | loads, smoke-verified (inpaint via `InpaintModelConditioning`) |
| `Flux` | Flux.1 dev, image | loads, smoke-verified |
| `LongCatImage` | LongCat-Image, image | loads, smoke-verified |
| `FluxSchnell` | Flux.1 schnell, image | loads, smoke-verified |
| `GenmoMochi` | Mochi 1, video | loads, smoke-verified |
| `LTXV` | LTX-Video, video | loads, smoke-verified |
| `LTXAV` | LTX-2 (LTX 2.5 files), video with audio | generates natively, verified against ComfyUI |
| `MiniMaxH3` | MiniMax H3, video with audio | generates natively, verified against ComfyUI |
| `MiniMaxH3Image` | MiniMax H3 Image, image | generates natively, verified against ComfyUI |
| `HunyuanVideo15_SR_Distilled` | HunyuanVideo 1.5 super-resolution, video | Video super-resolution via `sr_tools` and `/sdapi/v1/upscale/run`, GPU-verified (excluded from checkpoint list) |
| `HunyuanVideo15` | HunyuanVideo 1.5, video | loads, smoke-verified |
| `HunyuanImage21Refiner` | HunyuanImage 2.1 refiner, image | loads, not verified |
| `HunyuanImage21` | HunyuanImage 2.1, image | loads, smoke-verified |
| `HunyuanVideoSkyreelsI2V` | SkyReels image to video on HunyuanVideo, video | loads, not verified |
| `HunyuanVideoI2V` | HunyuanVideo image to video, video | loads, not verified |
| `HunyuanVideo` | HunyuanVideo, video | loads, smoke-verified |
| `CosmosT2V` | Cosmos 1 text to video, video | loads, smoke-verified |
| `CosmosI2V` | Cosmos 1 image to video, video | loads, not verified |
| `CosmosT2IPredict2` | Cosmos Predict2 text to image, image | loads, smoke-verified |
| `CosmosI2VPredict2` | Cosmos Predict2 image to video, video | loads, not verified |
| `ZImagePixelSpace` | Z-Image in pixel space, image | loads, smoke-verified |
| `MingImage` | Ming-Image, image | loads, smoke-verified |
| `ZImage` | Z-Image, image | loads, smoke-verified |
| `PiD` | PiD, pixel diffusion decoder that turns the latent of another model into a 4x image | Extras (Pixel Diffusion 4x) and `/sdapi/v1/upscale/run`, GPU-verified (excluded from checkpoint list) |
| `PixelDiTT2I` | PixelDiT, image in pixel space | loads, smoke-verified |
| `Lumina2` | Lumina Image 2.0 and NewBie, image | loads, smoke-verified |
| `WAN22_T2V` | Wan 2.2 5B, video, and Wan 2.2 Fun Control 5B as its `fun_control` variant | loads, smoke-verified |
| `WAN21_CausalAR_T2V` | Wan 2.1 causal (frame by frame) text to video, video | loads, smoke-verified |
| `WAN21_T2V` | Wan 2.1 and 2.2 14B text to video and image to video (`i2v` variant via `wan_i2v`, dual high/low noise expert handoff), video | generates natively, verified against ComfyUI (Wan 2.2 14B T2V, dual-expert sigma/step LoRA, and I2V) |
| `WAN21_I2V` | Wan 2.1 image to video (`wan_i2v`, dual high/low noise expert handoff), video | loads, dual-expert and `wan_i2v` wired (Wan 2.2 14B I2V detects as `WAN21_T2V` and is verified) |
| `WAN21_FunControl2V` | Wan Fun Control, video from a control video and a first frame through its `wan_fun_control` recipe | generates natively, verified against ComfyUI |
| `WAN21_Vace` | Wan VACE, video | loads, smoke-verified |
| `WAN21_Camera` | Wan 2.1 Fun Camera, video from a camera pose and a first frame through its `wan_camera` recipe | generates natively, verified against ComfyUI |
| `WAN22_Camera` | Wan 2.2 Fun Camera, video from a camera pose and a first frame through its `wan_camera` recipe, low noise expert only | generates natively, verified against ComfyUI |
| `WAN22_S2V` | Wan 2.2 speech to video, video from an audio, a reference image and a control video through its `wan_s2v` recipe | generates natively, verified against ComfyUI |
| `WAN21_HuMo` | HuMo on Wan 2.1, video from text, image and audio through its `wan_humo` recipe | generates natively, verified against ComfyUI |
| `WAN22_Animate` | Wan 2.2 Animate, video from a reference image, a pose video and a face video through its `wan_animate` recipe | generates natively, verified against ComfyUI |
| `WAN_Animate2` | Wan Animate 2, character animation from a reference image and a pose video through its `wan_animate2` recipe | generates natively, verified against ComfyUI |
| `WAN21_FlowRVS` | FlowRVS on Wan 2.1, video segmentation | Video tab (FlowRVS video segmentation) and `/sdapi/v1/vision/run`, GPU-verified (excluded from checkpoint list) |
| `WAN21_SCAIL` | SCAIL on Wan 2.1, character animation from a pose and a reference through its `wan_scail` recipe, video | generates natively, verified against ComfyUI |
| `WAN21_SCAIL2` | SCAIL 2 on Wan 2.1, character animation from a pose and a reference through its `wan_scail` recipe without identity masks, video, nvfp4 and mxfp8 native on a Blackwell GPU | generates natively, verified against ComfyUI |
| `WAN22_RelayVSR` | RelayVSR on Wan 2.2, video super-resolution | Video super-resolution via `sr_tools` and `/sdapi/v1/upscale/run`, GPU-verified (excluded from checkpoint list) |
| `WAN22_WanDancer` | WanDancer on Wan 2.2, dance video from music and a first frame through its `wan_dancer` recipe | loads, recipe matches ComfyUI, output not verified (NaN on both sides with the 1 s test audio) |
| `Hunyuan3Dv2mini` | Hunyuan3D 2.0 mini, 3D shape | 3D tab (`Hunyuan3D` `.glb`) and `/sdapi/v1/3d/run`, GPU-verified (excluded from checkpoint list) |
| `Hunyuan3Dv2` | Hunyuan3D 2.0, 3D shape | 3D tab (`Hunyuan3D` `.glb`) and `/sdapi/v1/3d/run`, GPU-verified (excluded from checkpoint list) |
| `Hunyuan3Dv2_1` | Hunyuan3D 2.1, 3D shape | 3D tab (`Hunyuan3D` `.glb`) and `/sdapi/v1/3d/run`, GPU-verified (excluded from checkpoint list) |
| `TripoSplat` | TripoSplat, 3D Gaussian splats | 3D tab (`Tripo Splat` 3DGS `.ply`) and `/sdapi/v1/3d/run`, GPU-verified (excluded from checkpoint list) |
| `HiDream` | HiDream-I1, image | loads, not verified |
| `HiDreamO1` | HiDream-O1, image in pixel space | loads, smoke-verified |
| `SenseNovaU15` | SenseNova U1.5, image in pixel space | loads, smoke-verified (also with a LoRA) |
| `Chroma` | Chroma, image | loads, smoke-verified |
| `SeedVR2` | SeedVR2, video and image restoration | Extras (Restoration & Upscale SeedVR2) and `/sdapi/v1/upscale/run`, GPU-verified (excluded from checkpoint list) |
| `ChromaRadiance` | Chroma Radiance, image in pixel space | loads, smoke-verified |
| `ACEStep` | ACE-Step 1.0, music from tags and lyrics through its `ace_encode`, `ace_latent` and `ace_tonemap` recipes, audio | generates natively, verified against ComfyUI |
| `ACEStep15` | ACE-Step 1.5, music from tags, lyrics and its music metadata through its `ace15_encode` and `ace15_latent` recipes, audio | generates natively, verified against ComfyUI |
| `AceMusicFlash` | ACE Music v1 Flash, music from a caption, lyrics and optional YAML plan / ABC score through its `ace_flash_encode` and `ace_flash_latent` recipes, audio | generates natively, verified against ComfyUI |
| `MiniMaxMusic3` | MiniMax Music 3, music from a caption and lyrics through its `minimax_music_encode` and `minimax_music_latent` recipes, audio | generates natively, verified against ComfyUI |
| `YuE2` | YuE2, songs from a style and lyrics through its `yue2_encode` and `yue2_latent` recipes, audio | generates natively, verified against ComfyUI |
| `Omnigen2` | OmniGen2, image | loads, smoke-verified |
| `Boogu` | Boogu Image Edit, image editing | loads, smoke-verified |
| `MageFlow` | Mage-Flow, image | loads, smoke-verified |
| `QwenImage` | Qwen-Image, image | loads, smoke-verified |
| `QwenImage21` | Qwen-Image 2.1, image | accepts up to 16 reference images via `qwen21_edit`. Reference resolution defaults to 1024, with 0 preserving input sizes rounded to 32 pixels. Width and height still set the output size. |
| `JoyImage` | JoyImage Edit, image editing | loads, smoke-verified |
| `Ideogram46` | Ideogram 4.6, image and multi-reference editing with diff snapback and Magic Prompt LoRA | generates natively (BF16 and INT8 ConvRot) |
| `Ideogram4` | Ideogram 4, image | loads, smoke-verified |
| `Krea2` | Krea 2, image | generates natively, verified against ComfyUI |
| `MOSSImage` | MOSS-Image, image | generates natively, verified against ComfyUI |
| `Fibo2` | Fibo 2, image editing (also the RMBG 3 background removal files) | loads, smoke-verified |
| `PAN2` | PAN 2, video | loads, smoke-verified |
| `Flux2` | Flux.2, image | generates natively, verified against ComfyUI |
| `Flux3` | Flux.3, image | loads, smoke-verified (Klein int8 and bf16) |
| `Lens` | Lens, image | loads, smoke-verified |
| `KandinskyImageSR` | Kandinsky ImageSR 2.0, image super-resolution | not supported (rejected at load: super-resolution) |
| `Kandinsky5Image` | Kandinsky 5 image, image | loads, smoke-verified |
| `Kandinsky5` | Kandinsky 5 video, video | loads, smoke-verified |
| `Anima` | Anima, image | generates natively, verified against ComfyUI |
| `RT_DETR_v4` | RT-DETR v4, object detection | Extras (Object Detection) and `/sdapi/v1/vision/run`, GPU-verified (excluded from checkpoint list) |
| `ErnieImage` | ERNIE-Image, image | loads, smoke-verified |
| `SAM3` | SAM 3, segmentation | Extras (Segmentation) and `/sdapi/v1/vision/run`, GPU-verified (excluded from checkpoint list) |
| `SAM31` | SAM 3.1, segmentation | Extras (Segmentation) and `/sdapi/v1/vision/run`, GPU-verified (excluded from checkpoint list) |
| `CogVideoX_Inpaint` | CogVideoX inpaint, video | loads, not verified |
| `CogVideoX_I2V` | CogVideoX image to video, video | loads, not verified |
| `CogVideoX_T2V` | CogVideoX text to video, video | loads, not verified |
| `SVD_img2vid` | Stable Video Diffusion, image to video | loads, not verified |
| `Trellis2` | TRELLIS.2, 3D | 3D tab (`TRELLIS.2` textured `.glb`) and `/sdapi/v1/3d/run`, GPU-verified (excluded from checkpoint list) |
| `Direct3DV3_1_1` | Direct3D v3 1.1, 3D shape | not supported (rejected at load: 3D) |
| `Direct3DV3` | Direct3D v3, 3D shape | not supported (rejected at load: 3D) |
| `DepthAnything3` | Depth Anything 3, depth estimation | Extras (Depth & Geometry) and ControlNet (`depth_anything_3`), GPU-verified (excluded from checkpoint list) |
