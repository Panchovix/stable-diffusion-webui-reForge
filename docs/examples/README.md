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

## Extension panels and defaults

The browser remembers open and closed extension panels separately on txt2media, img2img,
Video and Audio, including nested panels. Restoring a panel leaves the extension's enable
switch alone. Sending PNG Info to a generation tab can change the switch and parameters
while preserving the panel layout you chose.

Use **Settings → Defaults → View changes** to see which values will be saved. **Apply**
writes those changes and your panel preferences to the UI configuration for the next
startup. This includes supported controls such as dropdown selections, sliders and
checkboxes. Some extensions exclude controls or manage their own settings. ADetailer
offers its own **Enable "UI Defaults" integration** setting.

## Tab layout

In **Settings → Tabs**, drag a row or use the arrows to change the order of the main tabs.
Uncheck a tab to hide it. Choose **Apply settings**, then **Reload UI**. **Default order** restores
the normal order and **Show all** makes hidden tabs visible again. Settings stays available
for recovery. Hiding a tab changes navigation only. It does not disable extensions or API routes.

## Spectrum Integrated

Open **Spectrum Integrated** in txt2media, img2img or Video and enable it for the current job.
The extension estimates some denoiser outputs from earlier evaluations. It trades accuracy for
fewer model calls. It starts disabled. **Warmup Steps** and **Stop Caching Step** set the part
of each pass in which prediction is allowed. A short run can finish without any predictions.
Negative prompt skipping and a positive minimum sigma for negative guidance bypass Spectrum.

**Spectrum presets** are stored in `spectrum-presets.json` under the data directory, separate from
the main presets. The numeric fields follow the [Forge Neo implementation](https://github.com/Haoming02/sd-webui-forge-classic/tree/76586f6a/extensions-builtin/sd_forge_spectrum)
and its [Spectrum forecaster](https://github.com/ruwwww/comfyui-spectrum-sdxl).

## Presets Editor

Selecting a **Preset** in Quicksettings applies its saved fields to the chosen tabs immediately.
**None** clears the active name and leaves the current controls unchanged. Reloading the UI restores
the selected name without reapplying the preset.

Open the gear beside **Preset** or go to **Settings → Presets**. Both views share one editor,
including unsaved changes. Choose **Preset to edit** to browse without changing the active preset.
**Save** writes the form to disk. **Apply saved** loads the saved profile into the generation
controls and **Save & Apply** does both. **Refresh** reloads the selected profile from disk.

**Save from tab** captures the current generation tab and model settings. In Settings, choose
the source under **Capture from**. Enter a name to save a copy or leave the name blank to overwrite
the edited profile. Saving a copy leaves the active selection unchanged.

**HR denoise** in **Hires. fix** sets the second pass in txt2media. **img2img denoise** in
**Sampling & dimensions** sets img2img separately. Both accept values from 0 to 1. Blank fields
leave the corresponding control unchanged. Older presets with a single denoise value still apply
it to both tabs until you edit them.

The checkpoint determines which Shift, Mu and Zero Terminal SNR controls appear. With no recognized
checkpoint, **Model type** lets you display these controls without selecting or loading weights.
The preset name is independent of the model. Native Hires uses the base checkpoint. Classic models
can select another checkpoint for the second pass.

Choose **Use same** to inherit the first pass explicitly. Zero for HR steps, CFG or Shift also
inherits the first pass. Set both resize dimensions to zero to use HR scale. **Hires prompts**
lets you override the second pass or explicitly reuse the first pass prompts. Capturing txt2media
with Hires enabled includes its second-pass prompts in the local preset file.

The **Presets** tab can browse, edit, duplicate, rename, and delete any saved preset independently
of the active one. Use **Apply to UI** there to activate the selected preset.

| `Presets` tab — Quick editor & JSON preview |
| :---: |
| ![Presets Editor tab](presets_editor.webp) |
| Preset manager with row spacing polish and saved JSON preview (`reforge_presets_editor`) |

[Back to main README](../../README.md)
