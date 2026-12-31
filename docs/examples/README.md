# reForge examples on Gradio 6

These screenshots show **Gradio 6.33.0** in dark mode. The galleries contain real generation results. Select an image to inspect its controls at full size.

[Showcase](../../README.md#showcase) · [Model files and recipes](../model_families.md) · [Presets editor](#presets-editor)

## SDXL v-pred & Rectified Flow

| `NoobAI-XL v-pred` (`txt2media`) | `NoobAI-XL v-pred` (full page) |
| :---: | :---: |
| ![NoobAI-XL v-pred](noobai_vpred.webp) | ![NoobAI-XL v-pred full page](noobai_vpred_full.webp) |
| `NoobAI-XL-Vpred-v1.0+v29b-v2-perpendicular-cyberfixv4_alt_v2` · 1024×1024 · Euler a / Automatic · 28 steps · CFG 5.0 | Full `txt2media` layout with parameters and extension accordions |

### SDXL Flow without Advanced Model Sampling

When reForge recognizes an SDXL Rectified Flow checkpoint, **Shift (flow)** appears beside **CFG Scale** in txt2media and img2img. Leave **Advanced Model Sampling** off to use that control. **Family defaults** restores the detected value. A positive Shift stored in the checkpoint takes priority over the defaults shown here.

| ChenkinNoob XL v0.3 · Shift 3 | Mugen SDXL Flux2VAE · Shift 4.5 |
| :---: | :---: |
| ![ChenkinNoob with Shift 3 beside CFG Scale](noobai_flow.webp) | ![Mugen with Shift 4.5 beside CFG Scale](mugen_flow.webp) |
| `ChenkinNoob-XL-v0.3-Rectified-Flow` · 1024×1024 · Euler / Simple · 28 steps · CFG 4 | `Mugen_SDXL_F2vae1` · 1024×1024 · Euler / Simple · 28 steps · CFG 4.5 |

In **Hires. fix**, set **Hires Shift** to zero to inherit the first pass. This Mugen example uses 4.5 for the base image and 2.25 for the second pass, with Latent at 1.25×, eight Hires steps and denoising strength 0.35.

![Mugen with separate Shift controls for the base image and Hires](mugen_flow_hires.webp)

<details>
<summary>Model detection and manual overrides</summary>

Some SDXL exports identify their prediction type as `epsilon` even when trained for Flow. reForge checks the SDXL tensor shapes and uses the model title or recognizable release names as additional hints. A 32-channel VAE alone cannot identify Flow. Renaming a checkpoint can remove a hint.

If a Flow model is missed, place a YAML file beside it with the same base name (for example, `custom.yaml` for `custom.safetensors`). If the YAML already exists, edit only the appropriate field. Reload the checkpoint after changing it.

```yaml
model:
  params:
    parameterization: flow
```

Use `eps` or `v` to correct a misclassification. For a temporary override, enable **CFG & Guidance → Advanced Model Sampling**, select **SD3** and set its Shift. This takes priority over the controls beside CFG.

| ChenkinNoob · manual SD3 override | Mugen · manual SD3 override |
| :---: | :---: |
| ![Advanced Model Sampling at Shift 3](noobai_flow_ams.webp) | ![Advanced Model Sampling at Shift 4.5](mugen_flow_ams.webp) |

</details>

## Native Image Families & Controls

| Anima · Shift beside CFG Scale | MOSS-Image · Shift beside CFG Scale |
| :---: | :---: |
| ![Anima model settings and Shift next to CFG Scale](anima_family.webp) | ![MOSS-Image model settings and Shift next to CFG Scale](moss_family.webp) |
| `anima-base-v1.0` · Family defaults (`Shift 3`, `qwen_3_06b_base`) | `moss_image_sft_bf16` · Family defaults (`Shift 5`, `qwen3.5_9b_bf16`) |

| `Krea 2` turbo NVFP4 (`txt2media`) | Krea 2 · Turbo variant and Mu |
| :---: | :---: |
| ![Krea 2 txt2media](krea2.webp) | ![Krea 2 Turbo and Mu next to CFG Scale](krea2_family.webp) |
| `krea2_turbo_nvfp4` · 1024×1024 · Euler / Simple · 8 steps · CFG 1 | Variant `turbo` · Family defaults (`Mu 1.15`, `qwen3vl_4b_fp8_scaled`) |

| `MiniMax H3 Image` W4A8 (`txt2media`) | `MiniMax H3 Image` (full page) |
| :---: | :---: |
| ![MiniMax H3 Image](minimax_h3_image.webp) | ![MiniMax H3 Image full page](minimax_h3_image_full.webp) |
| `minimax_h3_image_pruned_w4a8` · 1024×1024 · Euler / Simple · 6 steps · CFG 1.0 | Full page with infotext (`qwen3vl_32b_minimax_h3_int8_convrot`) |

MiniMax H3 Image uses the checkpoint's fixed sampling schedule. Its base and Hires controls omit Shift. MiniMax H3 Video still supports **Shift (video and audio)**.

## Video & Audio Detail Views

| Video · MiniMax H3 player | Audio · MiniMax Music 3 controls |
| :---: | :---: |
| ![MiniMax H3 HTML5 player](minimax_h3_video_player.webp) | ![MiniMax Music 3 Family and Audio controls](minimax_music3_audio_controls.webp) |
| `minimax_h3_fl2va_pruned_bf16` · 768×448 · 39 frames @ 24 fps · `fl2va` (`minimax_h3_audio_vae_fp32`) | `minimax_music3_dit_fp16` · 12 s at 44.1 kHz · Euler / Simple · 30 steps · CFG 1.7 |

With **Load on Generation**, **Pending load** clears when the selected checkpoint finishes loading and the generation completes. If you select a different model during the run, the banner reflects the new selection.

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

| Presets · Anima profile with separate denoise settings |
| :---: |
| ![Preset editor with Hires denoise, img2img denoise and stored JSON](presets_editor.webp) |
| **Sampling & dimensions** · img2img denoise 0.55 · **Hires. fix** · HR denoise 0.35, scale 1.5, 12 steps |

[Back to main README](../../README.md)
