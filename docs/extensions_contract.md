# Extension contract

What third-party extensions read to recognize reForge, which A1111 hooks each sampling route fires and with what types, the file name that LoRA patches carry, and what an extension needs to know about Gradio 4. `test/test_extensions_contract.py` fails if a detection string changes, `test/test_extension_hooks.py` covers the hooks and the LoRA patches on the CPU.

## Detection

| Value | Today | Read by | Comparison |
|---|---|---|---|
| `modules.launch_utils.git_tag()` | `'f' + forge_version.version + '-' + git_tag_a1111()`, so it starts with `f1` | LoRA Block Weight, Regional Prompter, SuperMerger | `git_tag()[0:2] == "f1"` (Forge is `f2`, Forge Neo starts with `neo`) |
| `modules.ui.versions_html()` | contains `reForge`, from the version link to `github.com/Panchovix/stable-diffusion-webui-reForge` | NegPiP | `"reForge" in versions_html()` |
| `modules_forge.forge_version.version` | `1.0.0v2-v1.10.1RC` | IC-Light | `"1.10.1" in version`, otherwise it takes the WebUI for Forge Classic |
| `import modules_forge.forge_version` | importable | Detail Daemon, IC-Light | the import succeeds (Detail Daemon then runs its Forge mode) |

There is no top-level `backend` package. IC-Light imports `backend.shared` first to recognize Forge and Forge Neo. NegPiP imports `ldm.modules.attention` first, which the `ldm/modules/attention.py` shim of reForge lets through, and only tries `backend.diffusion_engine.base` when that import fails: without the shim it would set both `classic` and `reforge`. Changing the version string, the format of `git_tag()`, the link in `versions_html()`, removing the `ldm` shim or adding a `backend` package changes what these extensions run.

## Hooks by sampling route

SD1, SD2 and SDXL sample on the A1111 route, `CFGDenoiser.forward` in `modules/sd_samplers_cfg_denoiser.py`. The other model families sample on the native route, `sample_native` in `modules_forge/sampling_host.py`, with `comfy.samplers.CFGGuider` or the guider of a recipe (the dual CFG of LTX 2.5, for example). On the native route the CFG hooks run in a `PREDICT_NOISE` wrapper of the guider (key `reforge_hooks`), so they also cover the guiders of the recipes.

| Hook | A1111 route | Native route |
|---|---|---|
| `process_before_every_sampling(p, x, noise, c, uc)` | before the first pass and before hires fix, `c` is a `MulticondLearnedConditioning`, `uc` is a `list[list[ScheduledPromptConditioning]]` as in A1111 or a `MulticondLearnedConditioning` when the negative prompt has `AND` | once per generation, before the recipes, `c` and `uc` are comfy conds (lists of `[tensor, dict]`), `x` and `noise` are the empty or init latent |
| `on_cfg_denoiser` | every model call, before the conditioning_modifiers | every `predict_noise` of the guider, before the conditioning_modifiers |
| `model_options['conditioning_modifiers']` | `(model, x, sigma, uncond, cond, cond_scale, model_options, seed)` on the patched conds | same signature on the conds of the guider, the changes hold for that `predict_noise` only. The dual CFG guider of LTX 2.5 sets its own scales, so a `cond_scale` a modifier returns has no effect there |
| `on_cfg_denoised` | after `sampling_function` | after `predict_noise` |
| `on_cfg_after_cfg` | last, after the inpaint mask blend, its `x` replaces the denoised | last, its `x` replaces the denoised. The inpaint mask blend runs after it, in comfy's `KSamplerX0Inpaint`, so it sees the unblended denoised |
| `process_before_every_step`, `on_mask_blend` | yes | no |

With no callback registered and no conditioning_modifiers the native wrapper only calls `predict_noise`: the latent is the one without the wrapper.

What the CFG callbacks get on the native route:

- `CFGDenoiserParams.text_cond` and `text_uncond` are shallow copies of the processed conds of the guider, lists of comfy cond dicts (`cross_attn`, `model_conds`, ...), not A1111 tensors or `DictWithShape`. An extension that reads `.shape` on them fails on a native family, the error is reported by `script_callbacks` and the generation goes on. Replacing an item of the list holds for that `predict_noise` only, as the conds the A1111 route rebuilds at every step, but a change inside a cond dict stays for the rest of the sampling. `image_cond` is `None`.
- If `on_cfg_denoiser` replaces `x`, `sigma`, `text_cond` or `text_uncond`, the new values are the ones sampled, as on the A1111 route.
- `params.denoiser` is a `NativeDenoiser`: `step` counts the `predict_noise` calls (the model evaluations), `steps` is the number of steps of the sigmas and `total_steps` doubles it for the samplers with the `second_order` option (Heun, DPM2, DPM2 a, DPM++ 2S a, DPM++ SDE), as `SamplerData.total_steps` on the A1111 route. A sampler a recipe passes as an object keeps `total_steps` equal to `steps`. `p` is the processing object (`None` when `sample_native` is called without it) and `inner_model` the comfy model of the guider.
- `sampling_step` is 0 for the first step and then the index of the last step the sampler reported, the value of `shared.state.sampling_step` on the A1111 route, and `total_sampling_steps` is the number of steps of the sigmas.
- `CFGDenoisedParams.x` is the output of `predict_noise` (after CFG), its `inner_model` the comfy model. On the A1111 route it is the output of `sampling_function`, also after CFG, and `inner_model` the k-diffusion wrapper of the model. On both routes an `x` the callback sets replaces the denoised.
- Samplers with several model evaluations per step (Heun, DPM2) fire the callbacks more than once per step, as on the A1111 route.

## LoRA patches and their file name

`UnetPatcher.add_patches(patches, strength_patch=1.0, strength_model=1.0, *, filename=None, online_mode=None)` takes the signature of Forge Neo. With a `filename`, each patch tuple it adds gets it as a 6th element: `(strength_patch, patch, strength_model, offset, function, filename)`. The weight code of ComfyUI reads only the first five, so the weights do not change, with dynamic VRAM and with GGUF as well. One ComfyUI export unpacks exactly five: `create_bypass_injections_from_patches` in `comfy/weight_adapter/bypass.py` raises on a tagged tuple. Nothing in reForge calls it, and the bypass LoRA loader does not read `patches`. `online_mode=True` prints once that reForge has no on-the-fly LoRA and the patches apply as usual.

`networks.load_lora_for_models(model, clip, lora, strength_model, strength_clip, filename=None)` in `extensions-builtin/Lora/networks.py` calls `comfy.sd.load_lora_for_models` without `lora_metadata` and puts `filename` on the new tuples of the UNet and of the CLIP patcher. `load_networks` passes the path of the LoRA file. An extension that wraps it with a 6th argument (LoRA Block Weight) gets the file name in the tuples and can tell the patches of several LoRAs apart.

A `<lora:...>` tag that uses `schedule`, `start`, `end`, `w@pct` or `mask` attaches through `comfy.hooks.create_hook_lora` (`modules_forge/lora_hooks.py`) instead of `add_patches`. Its weights live in `hook_patches` as 5-element tuples without a file name, while `patches` stays empty (apart from text encoder weights loaded through `load_networks` when no `mask` is set), so extensions that filter `patches` by file name such as LoRA Block Weight do not filter hooked LoRAs. Schedule percentages (`w@pct`, `schedule=w@pct,...`, `start` and `end`) map to the `[0, 1]` timestep range of `model_sampling` through `HookKeyframe`, so passes that start below `sigma_max` such as img2img and hires fix evaluate only the keyframes whose `start_percent` falls within their denoising sigma window. With dynamic VRAM on, a `<lora:...>` tag with `start`, `end`, `schedule`, `w@pct` or `mask` loads a non-dynamic copy of the diffusion model on first use, logs its size in GiB once, and reuses that copy across consecutive hooked generations (when enough VRAM is free, both the dynamic model and the classic delegate can stay resident in VRAM until memory is needed), releasing it on the first generation without hooks or when the checkpoint is unloaded. With a refiner and `sd_checkpoints_limit == 1`, hooked generations under dynamic VRAM reload each checkpoint's classic UNet on every switch between base and refiner. While dynamic VRAM uses the delegate, `sd_model.model.diffusion_model` still points to the dynamic model whereas `forge_objects.unet` carries the classic delegate, so A1111 extensions that patch modules directly on `sd_model.model.diffusion_model` do not reach the delegate.

## Gradio 4

The UI runs on Gradio 4.40.0 (gradio_client 1.2.0), so `importlib.metadata.version("gradio")` gives `4.40.0` and an extension that picks its code by the Gradio version takes its Gradio 4 branch: Forge Couple its Forge Neo code, with a ForgeCanvas for its mask, and Regional Prompter a `gr.ImageEditor` in its Mask tab.

`modules/gradio_extensions.py` patches Gradio at startup so that most Gradio 3 code of an extension still builds:

- The per-component `update` methods are gone in Gradio 4: `gr.Textbox.update(...)` and the like are `gr.update(...)`, the form to write. In 4.40 `gr.update()` and `gr.skip()` are the same value. Called on the class or on an instance (`self.textbox.update(value=...)`), as Gradio 3 code does, they give the same update: the instance is not passed as the `elem_id`.
- `source="upload"` becomes `sources=["upload"]`, and `_js=` becomes `js=` in events and in `.then()`. Write `sources` and `js`.
- An argument a Gradio 4 component does not take is dropped with a `GradioDeprecationWarning` (`unexpected argument for <Component>: <name>`). The `tool`, `brush_color` and `brush_radius` of the Gradio 3 image editors go this way, so a `gr.Image` no longer draws.
- `gr.Box` is `gr.Group`. `IOComponent` no longer exists, use `gr.components.Component`.
- `tooltip=` and the `gradio-<block>` css classes that the webui JavaScript reads are kept, and the `before_component` and `after_component` callbacks still run for every component and block.
- Textbox, TextArea, HTML and Markdown created without a value start at `""` as in Gradio 3, not at `None` (a subclass with its own `postprocess` keeps `None`), and a `gr.Number` without `precision` gives a float as in Gradio 3.
- `InputAccordion` in `modules/ui_components.py` is a function that builds an `InputAccordionImpl`: check a component with `isinstance(x, InputAccordionImpl)`.

Drawing: the webui draws with ForgeCanvas (`modules_forge/forge_canvas/canvas.py`, from Forge and Forge Neo), not with `gr.ImageEditor`. `ForgeCanvas(...)` gives `.block`, the canvas (a `gr.HTML`), and two hidden fields, `.background` (the image) and `.foreground` (a layer with the strokes, transparent elsewhere). Both are PNG data URLs that reach Python as RGBA PIL images, or as RGBA `uint8` arrays with `numpy=True`, so pass both as event inputs. A mask is the alpha of the foreground (inpaint takes the alpha above 128). ForgeCanvas has no events of its own: listen to the `change` of its fields. The Sketch, Inpaint and Inpaint sketch tabs of img2img and the ControlNet units use it.

Events:

- Every event of the page goes through the Gradio queue, `--no-gradio-queue` has no effect. The queue runs up to 64 jobs per event (`default_concurrency_limit=64`), and generation is still serialized by `modules.call_queue.queue_lock`.
- A JavaScript function on an event with a Python function gets its inputs followed by the values of its outputs, and has to return one value per input. With more values the Gradio 4 client logs `Too many arguments provided for the endpoint`, and when a `gr.State` is among the inputs every value after it lands one place off. `create_submit_args(args, outputCount)` in `javascript/ui.js` drops the outputs.
- A hidden component that takes values from JavaScript (a task id, a tab index) has to accept them: a `gr.Label` only takes label data and fails with an error 500. The webui uses a hidden `gr.Textbox`, where numbers arrive as text, and a hidden `gr.Checkbox` for the answer of a confirm dialog, which as text would always be true.
- A component that is an input of an event is interactive in Gradio 4, so an output gallery needs `interactive=False`. Gallery items arrive as (image, caption) pairs, which `modules.infotext_utils.image_from_url_text` reads, and an empty gallery as `None`.
- A dropdown whose choices change while the page is open needs `allow_custom_value=True` to keep a value that is not in its choices: Gradio 4 shows it blank otherwise.

Files: `/file=` serves only Gradio's own temporary files, the images the webui saved and shows in the UI (`modules/ui_tempdir.py` registers the path they were saved at, also in the output folder), and the files under `allowed_paths`: the install folder, the data dir (the default of `--gradio-allowed-path`), the other `--gradio-allowed-path` entries and the ForgeCanvas folder. Gradio 3 also served its working directory. The `extensions` folder of the data dir and `extensions-builtin` are inside those.

API: the API models are pydantic 2 (2.10.6), and so is a model an extension declares.

Old names: `modules.generation_parameters_copypaste` is still an alias of `modules.infotext_utils`, so an extension that imports the old name keeps loading. Forge Neo removed that alias.

Install: an extension copied into `extensions/` runs its `install.py` on the next start, which installs its requirements with pip. Start with `--skip-install` to review them first. That flag skips every pip install of the start, and the extension then loads without its requirements, so a missing package shows up as an error when its scripts load.

## Verified extensions

These extensions were verified on the GPU on SD1.5 and SDXL through the API, each at a fixed commit, while the UI still ran on Gradio 3.41.2: two passes of the same request give the same image (a = b) and the extension has the expected effect.

| Extension | Commit | Notes |
|---|---|---|
| Forge Couple (`sd-forge-couple`) | `c7884e8` | |
| Regional Prompter (`sd-webui-regional-prompter`) | `9d6c1f4` | Attention and Latent modes. Latent has an effect because `on_cfg_denoised` fires |
| LoRA Block Weight (`sd-webui-lora-block-weight`) | `d9a20b0` | with two LoRAs the block weights follow each file, through the file name in the patches |
| NegPiP (`sd-webui-negpip`) | `97140e4` | |
| steer-cfg attention guidance (`sd-steer-cfg-attention-guidance`) | `de87a39` | |
| Detail Daemon (`sd-webui-detail-daemon`) | `1947999` | |

With the neutral settings of each extension the image is identical to the one without it, except Forge Couple with a single region covering the whole image, which is not an exact identity by design. These extensions are not verified on the native families.

IC-Light (`sd-forge-ic-light` `18e51f2`) does not load: it imports `rembg`, which the venv does not ship, and its `patch_weight.py` replaces `comfy.lora.calculate_weight` with a wrapper that takes no keyword arguments while ComfyUI calls it with `intermediate_dtype=`, so it would break every LoRA of the session even with `rembg` installed.

Regional Prompter keeps state after its generation that NegPiP reads (`rpscript.hooked`), so a NegPiP generation on SD1.5 right after a Regional Prompter one can differ from the same request on a fresh server. This is an interaction between the two extensions, not of reForge: they behave the same on A1111 and Forge Neo.

## Extensions checked on reForge

These extensions were checked on the CPU with the UI on Gradio 4.40.0, each at a fixed commit, on SD1.5 through the API: the extension loads without errors, its accordion is in the UI and its scripts in `/sdapi/v1/scripts`, and a generation with its default arguments gives the same image as on Gradio 3.41.2.

The extensions from Tag Autocomplete on were checked later in the same way, without the comparison with Gradio 3.41.2: they load, their UI works in a headless browser and they generate through the API with their own arguments.

| Extension | Commit | Checked | Notes |
|---|---|---|---|
| Forge Couple (`sd-forge-couple`) | `c7884e8` | Loads and generates through the API on Gradio 4 (CPU, 2026-12-06) | takes its Forge Neo code, and its mask is a ForgeCanvas. A drawn mask was not checked |
| Regional Prompter (`sd-webui-regional-prompter`) | `9d6c1f4` | Loads and generates through the API on Gradio 4 (CPU, 2026-12-06) | its Mask tab uses a `gr.ImageEditor`, which needs WebGL in the browser: without WebGL the whole page stops responding. Its `Disable ImageEditor` setting (`regprp_regional_prompter_disable_iamgeeditor`) uses a `gr.Image` instead |
| LoRA Block Weight (`sd-webui-lora-block-weight`) | `d9a20b0` | Loads and generates through the API on Gradio 4 (CPU, 2026-12-06) | its accordion is on by default, so it runs on every request that does not send its arguments, and after each generation it unpatches the model, which the next generation patches again (the effect on the GPU was not checked) |
| NegPiP (`sd-webui-negpip`) | `97140e4` | Loads and generates through the API on Gradio 4 (CPU, 2026-12-06) | its checkbox starts at `false`, where Gradio 3 gave `null` |
| steer-cfg attention guidance (`sd-steer-cfg-attention-guidance`) | `de87a39` | Loads and generates through the API on Gradio 4 (CPU, 2026-12-06) | |
| Detail Daemon (`sd-webui-detail-daemon`) | `1947999` | Loads and generates through the API on Gradio 4 (CPU, 2026-12-06) | its plots are WebP on Gradio 4 |
| IC-Light (`sd-forge-ic-light`) | `18e51f2` | Loads and generates through the API on Gradio 4 (CPU, 2026-12-06) | needs `rembg`, which the webui does not install, and the IC-Light models. Without the models it loads and leaves the image unchanged. Its LoRA wrapper is described above |
| Sigmas Merge (`reForge-Sigmas_merge`) | no git repository | Loads and generates through the API on Gradio 4 (CPU, 2026-12-06) | |
| Tag Autocomplete (`a1111-sd-webui-tagcomplete`) | `2706e30` | Loads and generates through the API on Gradio 4 (CPU, 2026-12-06) | writes the paths of the data dir to `tmp/` of the install folder: with two servers of one install folder and different data dirs, the page of one asks for the files of the other and gets 403 |
| Prompt Format (`sd-webui-prompt-format`) | `e3aa93f` | Loads and generates through the API on Gradio 4 (CPU, 2026-12-06) | JavaScript only: it formats the prompt in the UI, a request to the API is not formatted |
| Civitai Helper (`Stable-Diffusion-Webui-Civitai-Helper`, zixaphir) | `93ca8af` | Loads and generates through the API on Gradio 4 (CPU, 2026-12-06) | its scan asks civitai.com and writes `.civitai.info`, `.json` and preview files next to the models. Its image metadata part needs `backend.args` of Forge and stays off |
| Dynamic Prompts (`sd-dynamic-prompts`, abzaloff) | `3e62452` | Loads and generates through the API on Gradio 4 (CPU, 2026-12-06) | needs `dynamicprompts` 0.31.0 and `send2trash` 2.1.0, which its `install.py` installs. Magic Prompt was not checked |
| Infinite Image Browsing (`sd-webui-infinite-image-browsing`) | `b7ea2a8` | Loads and generates through the API on Gradio 4 (CPU, 2026-12-06) | writes `iib.db`, its log and its backups in its own folder. Its page asks api.github.com for the latest version, and its file API reads any folder of the machine unless its access control is set, as upstream |
| WD14 Tagger (`stable-diffusion-webui-wd14-tagger`, otacoo fork for Forge Neo) | `8950a6c` | Loads and generates through the API on Gradio 4 (CPU, 2026-12-06) | the ONNX interrogators run on onnxruntime. The DeepDanbooru ones need `tensorflow`, which its `install.py` and its first use install with pip: start with `--skip-install` to load it without them |
| NAI API (`sdwebui-nai-api`) | `02950aa` | Loads on Gradio 4 (CPU, 2026-12-06) | its accordion and settings load, and with Enable off the image is unchanged. Generation through NovelAI was not checked, it needs a key. Gradio 4 drops some arguments of its components with a warning |
| loractl (`sd_webui_loractl_reforge_y`) | `64cc270` | Loads and generates through the API on Gradio 4 (CPU, 2026-12-06) | takes its own syntax, `<lora:name:0@0,1@0.5>`, and switches the weight at those steps one step late instead of interpolating. The Forge Neo syntax `<lora:name:[...]>` is not read and the LoRA is skipped. It has no effect on the native families |
| ADetailer (`adetailer`, Bing-su) | `3a599f5` | Loads and generates through the API on Gradio 4 (CPU, 2026-12-06) | checked with a local patch that picks the classes of YOLO detectors by comma. Without network it logs that its Hugging Face models failed to load and uses those in `models/adetailer`. Not checked on the native families |
