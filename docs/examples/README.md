# reForge v2.0.0 Examples Gallery

Additional dark-theme UI captures scaled from `3840x2160` (`3840x4148` for full-page captures) with real GPU generations on reForge. Featured showcase images (`Anima`, `MOSS-Image`, `MiniMax H3 Video`, and `MiniMax Music 3`) are in the [main README](../../README.md#showcase).

## SDXL v-pred & Rectified Flow

| `NoobAI-XL v-pred` (`txt2media`) | `NoobAI-XL v-pred` (full page) |
| :---: | :---: |
| ![NoobAI-XL v-pred](noobai_vpred.webp) | ![NoobAI-XL v-pred full page](noobai_vpred_full.webp) |
| `NoobAI-XL-Vpred-v1.0+v29b-v2-perpendicular-cyberfixv4_alt_v2` · 1024×1024 · Euler a / Automatic · 28 steps · CFG 5.0 | Full `txt2media` layout with parameters and extension accordions |

| `ChenkinNoob-XL v0.3 Rectified Flow` | `AMS SD3 Shift 3.0` (`ChenkinNoob RF`) |
| :---: | :---: |
| ![ChenkinNoob-XL v0.3 RF](noobai_flow.webp) | ![ChenkinNoob-XL v0.3 RF AMS](noobai_flow_ams.webp) |
| `ChenkinNoob-XL-v0.3-Rectified-Flow` · 1024×1024 · Euler / Simple · 28 steps · CFG 4.0 · AMS SD3 Shift 3.0 | Advanced Model Sampling for reForge set to `SD3` (`Shift 3.0`) |

| `Mugen SDXL Flux2VAE RF` | `AMS SD3 Shift 4.5` (`Mugen RF`) |
| :---: | :---: |
| ![Mugen SDXL Flux2VAE RF](mugen_flow.webp) | ![Mugen SDXL Flux2VAE RF AMS](mugen_flow_ams.webp) |
| `Mugen_SDXL_F2vae1` · 1024×1024 · Euler / Simple · 28 steps · CFG 4.5 · AMS SD3 Shift 4.5 | Advanced Model Sampling for reForge set to `SD3` (`Shift 4.5`) |

## Native Image Families & Controls

| `Anima` — `Family` accordion | `MOSS-Image` — `Family` accordion |
| :---: | :---: |
| ![Anima Family accordion](anima_family.webp) | ![MOSS-Image Family accordion](moss_family.webp) |
| `anima-base-v1.0` · Family defaults (`Shift 3`, `qwen_3_06b_base`) | `moss_image_sft_bf16` · Family defaults (`Shift 5`, `qwen3.5_9b_bf16`) |

| `Krea 2` turbo NVFP4 (`txt2media`) | `Krea 2` — `Family` accordion |
| :---: | :---: |
| ![Krea 2 txt2media](krea2.webp) | ![Krea 2 Family accordion](krea2_family.webp) |
| `krea2_turbo_nvfp4` · 1024×1024 · Euler / Simple · 8 steps · CFG 1 | Variant `turbo` · Family defaults (`Shift 1.15`, `qwen3vl_4b_fp8_scaled`) |

| `MiniMax H3 Image` W4A8 (`txt2media`) | `MiniMax H3 Image` (full page) |
| :---: | :---: |
| ![MiniMax H3 Image](minimax_h3_image.webp) | ![MiniMax H3 Image full page](minimax_h3_image_full.webp) |
| `minimax_h3_image_pruned_w4a8` · 1024×1024 · Euler / Simple · 6 steps · CFG 1.0 | Full page with infotext (`qwen3vl_32b_minimax_h3_int8_convrot`) |

## Video & Audio Detail Views

| `Video` tab — `MiniMax H3` HTML5 player | `Audio` tab — `MiniMax Music 3` controls |
| :---: | :---: |
| ![MiniMax H3 HTML5 player](minimax_h3_video_player.webp) | ![MiniMax Music 3 Family and Audio controls](minimax_music3_audio_controls.webp) |
| `minimax_h3_fl2va_pruned_bf16` · 768×448 · 39 frames @ 24 fps · `fl2va` (`minimax_h3_audio_vae_fp32`) | `minimax_music3_dit_fp16` · 20.0 s (`44100 Hz`), `Lyrics`, and `minimax_music_encode` recipe |

## Model controls

**Load on Generation** is the default. Picking a checkpoint updates the controls for its model family
right away. To load weights immediately, select **Load when selected (instant)** in Quicksettings.
An existing choice is preserved.

The **Text Encoder** list shows standalone encoders and bundles by default. Enable
**Settings → Diffusion models → Show checkpoints in the Text Encoder list** to pick a compatible
encoder from a full checkpoint. Existing selections remain available with this option off.

Collapsed panels stay above expanded panels. **Reference images** and **Prompt enhancer** start
collapsed. The browser remembers each tab's panel layout. Use **Settings → Defaults → Apply**
to save the current layout with your other defaults. Changing **Model family accordion display**
overrides the remembered state of the main family panel.

## Presets Editor

Selecting a **Preset** in Quicksettings applies its saved fields to the chosen tabs immediately.
**None** clears the active name and leaves the current controls unchanged. Reloading the UI restores
the selected name without reapplying the preset.

Use the gear beside **Preset** to edit the selection, reapply it, refresh the list, or **Save current tab**.
That action captures the current generation tab and model settings. Enter a name to save a copy or
leave the field blank to overwrite the selection. **Save** and **Save & Apply** use the editor fields instead.

The **Presets** tab can browse, edit, duplicate, rename, and delete any saved preset independently
of the active one. Use **Apply to UI** there to activate the selected preset.

| `Presets` tab — Quick editor & JSON preview |
| :---: |
| ![Presets Editor tab](presets_editor.webp) |
| Preset manager with row spacing polish and saved JSON preview (`reforge_presets_editor`) |

[Back to main README](../../README.md)
