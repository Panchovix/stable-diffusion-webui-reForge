# Supported models

The model classes the backend registers in `comfy.supported_models.models`, in detection order, at the ComfyUI commit in `comfy_upstream.txt` (111 classes). reForge adds one more at startup, `SDXL_flux2` (SDXL with a 32-channel Flux.2 latent, `modules_forge/families.py`), which takes the A1111 path.

What each status means:

- **A1111 path**: SD1, SD2 and SDXL checkpoints and their variants run on the classic A1111 path. `modules_forge/families.py` picks it for subclasses of `SD15`, `SDXL` and `SDXLRefiner` and for `SD20` itself, so other classes built on SD2 (unCLIP, the x4 upscaler, Lotus) are not on it.
- **generates natively, verified against ComfyUI**: the families in the README table. They have defaults, variants and recipes in `modules_forge/family_hints.py`, and the cases listed in `CHANGELOG.md` are identical to ComfyUI. A family without them also counts as verified when its outputs match ComfyUI with the text encoder and VAE picked by hand (Flux.2).
- **next in line, not available yet**: hints for them exist in `modules_forge/family_hints.py`, but they are not available in this branch yet.
- **loads, not verified**: the backend detects them from the weights. reForge lists their diffusion models as checkpoints (setting "List diffusion models as checkpoints", on by default), loads them from one checkpoint or by role (diffusion model, text encoder and VAE) and samples them on the same native path as the verified families, without family defaults, variants or recipes. Nothing checks the result: a separate text encoder loads with ComfyUI's default text encoder type unless `modules_forge/family_hints.py` names one (it does for Flux, Flux.2 and HunyuanImage 2.1), so the load can stop with an error or the images can be wrong. Video models get the Video accordion with the frame rule of their latent format, and the video comes out as an mp4 by the same path as the verified families, without audio and without verification.
- **not supported**: audio and 3D shape models (the native path stops on 1D latents with "native pipeline not implemented yet", even though the WebUI has video and audio outputs for the families that make them), and the classes `modules_forge/family_hints.py` marks as `other`: detection, segmentation, depth, 3D, restoration and multi-view models. They are still detected from the weights, nothing rejects them before generation.

| Class | What it is | Status in reForge |
|---|---|---|
| `LotusD` | Lotus, depth and normal estimation on SD2 | not supported |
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
| `SD_X4Upscaler` | Stable Diffusion x4 upscaler, image upscaling | loads, not verified |
| `Stable_Cascade_C` | Stable Cascade stage C (prior), image | loads, not verified |
| `Stable_Cascade_B` | Stable Cascade stage B, image | loads, not verified |
| `SV3D_u` | SV3D, orbit views of an object from one image | not supported |
| `SV3D_p` | SV3D with camera poses, orbit views of an object from one image | not supported |
| `SD3` | Stable Diffusion 3 and 3.5, image | loads, not verified |
| `StableAudio3` | Stable Audio, audio | not supported |
| `StableAudio` | Stable Audio Open, audio | not supported |
| `AuraFlow` | AuraFlow, image | loads, not verified |
| `PixArtAlpha` | PixArt-alpha, image | loads, not verified |
| `PixArtSigma` | PixArt-sigma, image | loads, not verified |
| `HunyuanDiT` | Hunyuan-DiT, image | loads, not verified |
| `HunyuanDiT1` | Hunyuan-DiT 1.0, image | loads, not verified |
| `FluxInpaint` | Flux.1 Fill, inpainting | loads, not verified |
| `Flux` | Flux.1 dev, image | loads, not verified |
| `LongCatImage` | LongCat-Image, image | loads, not verified |
| `FluxSchnell` | Flux.1 schnell, image | loads, not verified |
| `GenmoMochi` | Mochi 1, video | loads, not verified |
| `LTXV` | LTX-Video, video | loads, not verified |
| `LTXAV` | LTX-2 (LTX 2.5 files), video with audio | generates natively, verified against ComfyUI |
| `MiniMaxH3` | MiniMax H3, video with audio | generates natively, verified against ComfyUI |
| `MiniMaxH3Image` | MiniMax H3 Image, image | generates natively, verified against ComfyUI |
| `HunyuanVideo15_SR_Distilled` | HunyuanVideo 1.5 super-resolution, video | loads, not verified |
| `HunyuanVideo15` | HunyuanVideo 1.5, video | loads, not verified |
| `HunyuanImage21Refiner` | HunyuanImage 2.1 refiner, image | loads, not verified |
| `HunyuanImage21` | HunyuanImage 2.1, image | loads, not verified |
| `HunyuanVideoSkyreelsI2V` | SkyReels image to video on HunyuanVideo, video | loads, not verified |
| `HunyuanVideoI2V` | HunyuanVideo image to video, video | loads, not verified |
| `HunyuanVideo` | HunyuanVideo, video | loads, not verified |
| `CosmosT2V` | Cosmos 1 text to video, video | loads, not verified |
| `CosmosI2V` | Cosmos 1 image to video, video | loads, not verified |
| `CosmosT2IPredict2` | Cosmos Predict2 text to image, image | loads, not verified |
| `CosmosI2VPredict2` | Cosmos Predict2 image to video, video | loads, not verified |
| `ZImagePixelSpace` | Z-Image in pixel space, image | loads, not verified |
| `MingImage` | MingImage | loads, not verified |
| `ZImage` | Z-Image, image | loads, not verified |
| `PiD` | PiD | loads, not verified |
| `PixelDiTT2I` | PixelDiTT2I | loads, not verified |
| `Lumina2` | Lumina Image 2.0, image | loads, not verified |
| `WAN22_T2V` | Wan 2.2 5B, video | loads, not verified |
| `WAN21_CausalAR_T2V` | WAN21_CausalAR_T2V | loads, not verified |
| `WAN21_T2V` | Wan 2.1 and 2.2 14B text to video, video | loads, not verified |
| `WAN21_I2V` | Wan 2.1 and 2.2 14B image to video, video | loads, not verified |
| `WAN21_FunControl2V` | Wan Fun Control, video | loads, not verified |
| `WAN21_Vace` | Wan VACE, video | loads, not verified |
| `WAN21_Camera` | Wan 2.1 Fun Camera, video | loads, not verified |
| `WAN22_Camera` | Wan 2.2 Fun Camera, video | loads, not verified |
| `WAN22_S2V` | Wan 2.2 speech to video, video | loads, not verified |
| `WAN21_HuMo` | WAN21_HuMo | loads, not verified |
| `WAN22_Animate` | Wan 2.2 Animate, video | loads, not verified |
| `WAN_Animate2` | WAN_Animate2 | loads, not verified |
| `WAN21_FlowRVS` | WAN21_FlowRVS | loads, not verified |
| `WAN21_SCAIL` | WAN21_SCAIL | loads, not verified |
| `WAN21_SCAIL2` | WAN21_SCAIL2 | loads, not verified |
| `WAN22_RelayVSR` | WAN22_RelayVSR | loads, not verified |
| `WAN22_WanDancer` | WAN22_WanDancer | loads, not verified |
| `Hunyuan3Dv2mini` | Hunyuan3D 2.0 mini, 3D shape | not supported |
| `Hunyuan3Dv2` | Hunyuan3D 2.0, 3D shape | not supported |
| `Hunyuan3Dv2_1` | Hunyuan3D 2.1, 3D shape | not supported |
| `TripoSplat` | TripoSplat | not supported |
| `HiDream` | HiDream-I1, image | loads, not verified |
| `HiDreamO1` | HiDreamO1 | loads, not verified |
| `SenseNovaU15` | SenseNovaU15 | loads, not verified |
| `Chroma` | Chroma, image | loads, not verified |
| `SeedVR2` | SeedVR2, video and image restoration | not supported |
| `ChromaRadiance` | Chroma Radiance, image in pixel space | loads, not verified |
| `ACEStep` | ACE-Step, audio | not supported |
| `ACEStep15` | ACE-Step 1.5, audio | not supported |
| `MiniMaxMusic3` | MiniMaxMusic3 | not supported |
| `YuE2` | YuE2 | not supported |
| `Omnigen2` | OmniGen2, image | loads, not verified |
| `Boogu` | Boogu | loads, not verified |
| `MageFlow` | MageFlow | loads, not verified |
| `QwenImage` | Qwen-Image, image | loads, not verified |
| `QwenImage21` | QwenImage21 | loads, not verified |
| `JoyImage` | JoyImage | loads, not verified |
| `Ideogram4` | Ideogram4 | loads, not verified |
| `Krea2` | Krea 2, image | generates natively, verified against ComfyUI |
| `MOSSImage` | MOSS-Image, image | generates natively, verified against ComfyUI |
| `Fibo2` | Fibo2 | loads, not verified |
| `PAN2` | PAN2 | loads, not verified |
| `Flux2` | Flux.2, image | generates natively, verified against ComfyUI |
| `Flux3` | Flux3 | loads, not verified |
| `Lens` | Lens | loads, not verified |
| `Kandinsky5Image` | Kandinsky 5 image, image | loads, not verified |
| `Kandinsky5` | Kandinsky 5 video, video | loads, not verified |
| `Anima` | Anima, image | generates natively, verified against ComfyUI |
| `RT_DETR_v4` | RT-DETR v4, object detection | not supported |
| `ErnieImage` | ErnieImage | loads, not verified |
| `SAM3` | SAM 3, segmentation | not supported |
| `SAM31` | SAM 3.1, segmentation | not supported |
| `CogVideoX_Inpaint` | CogVideoX inpaint, video | loads, not verified |
| `CogVideoX_I2V` | CogVideoX image to video, video | loads, not verified |
| `CogVideoX_T2V` | CogVideoX text to video, video | loads, not verified |
| `SVD_img2vid` | Stable Video Diffusion, image to video | loads, not verified |
| `Trellis2` | TRELLIS.2, 3D | not supported |
| `DepthAnything3` | Depth Anything 3, depth estimation | not supported |
