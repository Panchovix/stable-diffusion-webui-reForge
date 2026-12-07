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

With no callback registered and no conditioning_modifiers the native wrapper only calls `predict_noise`: the latent is the one without the wrapper. The `on_cfg_denoiser` of the LoRA step schedules (`lora_hooks.on_cfg_denoiser`, registered by the built-in Lora extension) counts only when the generation has a LoRA with a step schedule.

What the CFG callbacks get on the native route:

- `CFGDenoiserParams.text_cond` and `text_uncond` are shallow copies of the processed conds of the guider, lists of comfy cond dicts (`cross_attn`, `model_conds`, ...), not A1111 tensors or `DictWithShape`. An extension that reads `.shape` on them fails on a native family, the error is reported by `script_callbacks` and the generation goes on. Replacing an item of the list holds for that `predict_noise` only, as the conds the A1111 route rebuilds at every step, but a change inside a cond dict stays for the rest of the sampling. `image_cond` is `None`.
- If `on_cfg_denoiser` replaces `x`, `sigma`, `text_cond` or `text_uncond`, the new values are the ones sampled, as on the A1111 route.
- `params.denoiser` is a `NativeDenoiser`: `step` counts the `predict_noise` calls (the model evaluations), `steps` is the number of steps of the sigmas and `total_steps` doubles it for the samplers with the `second_order` option (Heun, DPM2, DPM2 a, DPM++ 2S a, DPM++ SDE), as `SamplerData.total_steps` on the A1111 route. A sampler a recipe passes as an object keeps `total_steps` equal to `steps`. `p` is the processing object (`None` when `sample_native` is called without it) and `inner_model` the comfy model of the guider.
- `sampling_step` is 0 for the first step and then the index of the last step the sampler reported, the value of `shared.state.sampling_step` on the A1111 route, and `total_sampling_steps` is the number of steps of the sigmas.
- `params.denoiser.steps_done`, on both routes, counts the steps the sampler reported in the current sampling call: it is the index of the step being sampled, without the lag of `sampling_step`. The samplers report a step after its first model evaluation, so the second evaluation of Heun, DPM2, DPM++ 2S a or DPM++ SDE already sees the next step.
- `CFGDenoisedParams.x` is the output of `predict_noise` (after CFG), its `inner_model` the comfy model. On the A1111 route it is the output of `sampling_function`, also after CFG, and `inner_model` the k-diffusion wrapper of the model. On both routes an `x` the callback sets replaces the denoised.
- Samplers with several model evaluations per step (Heun, DPM2) fire the callbacks more than once per step, as on the A1111 route.

## DiT hooks on the native route

The native families run the diffusion models of ComfyUI (`comfy/ldm/`), and each one reads a different set of the hooks of `transformer_options`. What an extension can hook on Anima, MOSS-Image and Krea2:

| Hook | Anima (`comfy/ldm/cosmos/predict2.py`, `comfy/ldm/anima/model.py`) | MOSS-Image (`comfy/ldm/moss_image/model.py`) | Krea2 (`comfy/ldm/krea2/model.py`) |
|---|---|---|---|
| `patches_replace` | no | `patches_replace["dit"][("single_block", i)]` | no |
| `attn1_patch` / `attn2_patch` | yes, on the input side: it gets `q_input=x` and `k_input=v_input=context` before the projections and returns a dict `{q, k, v, pe}` | no | `attn1_patch` after the projection and the QK norm, it can return an `attn_mask`. Only inside the blocks (`block_index` set), not in the text fusion |
| `attn1_output_patch` / `attn2_output_patch` | no | no | `attn1_output_patch` |
| `mlp_patch`, `post_input` | yes | no | `post_input` |
| `WrappersMP.DIFFUSION_MODEL` wrapper | `MiniTrainDIT.forward` | yes | yes |
| `optimized_attention_override` | every attention of the DiT goes through `optimized_attention(..., transformer_options=...)`. The `llm_adapter` calls `F.scaled_dot_product_attention` directly | yes, in `attention()`, with the mask of the text bias | yes |
| `attn_op` per instance | `Attention.__init__` sets `self.attn_op` and `compute_attention` calls it as an attribute, so it can be swapped per module | does not apply | does not apply |
| Text and image | separate cross attention, `cross_attn(x, crossattn_emb)`, the self attention sees only the image | joint attention, image first and text after it | joint attention, text first, `transformer_options["img_slice"]` gives the image range |
| Context the DiT gets | the text has already gone through the `llm_adapter` (`extra_conds` in `comfy/model_base.py`) and is padded to 512 tokens: `c_crossattn` is `(B, max(512, L), 1024)`, the text axis is 1 | `c_crossattn` `(B, L, 4096)` and `context_attention_bias` when the prompt has weights | `c_crossattn` `(B, L, layers * dim)`, unpacked in `_unpack_context` |

Forge Neo moves the Anima `llm_adapter` into the text encoder, so its Anima context has one more unit axis than in reForge: code written for Neo that squeezes or indexes the text axis of Anima has to take axis 1 here.

Detection: `p.sd_model.family.name` is the class name of the ComfyUI model config (`Anima`, `MOSSImage`, `Krea2`, `ZImage`, `Lumina2`, `Flux`, ...), the same names Forge Neo uses for its engines, and `p.sd_model.family.arch` is `'dit'` for a DiT and `'unet'` for a UNet (`modules_forge/families.py`). `getattr(getattr(model, "family", None), "name", None) or type(model).__name__` gives the same answer on reForge and the type name on A1111, Forge and Forge Neo.

Extra texts: `prompt_route.encode(clip, prompt_route.route(sd_model), text)` (`modules_forge/prompt_route.py`, with `clip = sd_model.forge_objects.clip`) encodes a text with the same route as the prompt and returns ComfyUI conditioning, `[[tensor, extras]]`. For Anima `extras` carries `t5xxl_ids` and `t5xxl_weights`.

Where to install the hooks: in `process_before_every_sampling`, which runs once per generation on the native route, put a clone of `p.sd_model.forge_objects.unet` with the hooks back in `p.sd_model.forge_objects.unet`. The first pass and hires fix sample with that `unet`. `forge_objects` is rebuilt at the start of every batch from `forge_objects_original` and `forge_objects_after_applying_lora` (`modules/processing.py`), so a clone with its own wrappers or `model_options` does not need to be undone: it is dropped with the batch. Wrappers survive the `clone()` of the recipes and of the native ControlNet.

Hires fix: the native route does not call `before_hr` and does not run `process_before_every_sampling` again for the hires pass. `p.is_hr_pass` is `True` while the native hires pass samples and `False` before and after it, also when it fails, as on the A1111 route, so a hook can tell the two passes apart. The latent size the hook sees is the one of the pass.

`sampler_calc_cond_batch_function` has a single owner on the native route: the skip layer guidance recipe of MOSS-Image (`modules_forge/comfy_recipes/slg.py`) sets it, and a second one replaces the first. An extension that needs to change the batched model calls adds a `WrappersMP.CALC_COND_BATCH` wrapper (`comfy/patcher_extension.py`) instead.

torch.compile: an extension that changes modules during the call (swapping `attn_op`, for example) leaves its name in `model_options["transformer_options"]["eager_reason"]` of its clone of the `unet`. While that key holds a text the compiled model runs eager, with the same warning as for the block modifiers (`torch.compile: <reason>, running without torch.compile until that changes`), and the infotext of the images records `eager (<reason>)`, or `<mode>, partly eager (<reason>)` when only some calls of the batch ran eager (`eager_reason` in `modules_forge/torch_compile.py`). The key goes away with the clone at the next batch.

## LoRA patches and their file name

`UnetPatcher.add_patches(patches, strength_patch=1.0, strength_model=1.0, *, filename=None, online_mode=None)` takes the signature of Forge Neo. With a `filename`, each patch tuple it adds gets it as a 6th element: `(strength_patch, patch, strength_model, offset, function, filename)`. The weight code of ComfyUI reads only the first five, so the weights do not change, with dynamic VRAM and with GGUF as well. One ComfyUI export unpacks exactly five: `create_bypass_injections_from_patches` in `comfy/weight_adapter/bypass.py` raises on a tagged tuple. Nothing in reForge calls it, and the bypass LoRA loader does not read `patches`. `online_mode=True` prints once that reForge has no on-the-fly LoRA and the patches apply as usual.

`networks.load_lora_for_models(model, clip, lora, strength_model, strength_clip, filename=None)` in `extensions-builtin/Lora/networks.py` calls `comfy.sd.load_lora_for_models` without `lora_metadata` and puts `filename` on the new tuples of the UNet and of the CLIP patcher. `load_networks` passes the path of the LoRA file. An extension that wraps it with a 6th argument (LoRA Block Weight) gets the file name in the tuples and can tell the patches of several LoRAs apart.

A `<lora:...>` tag that uses `schedule`, `start`, `end` or `mask`, or a step schedule of its diffusion model weight (next section), attaches through `comfy.hooks.create_hook_lora` (`modules_forge/lora_hooks.py`) instead of `add_patches`. Its weights live in `hook_patches` as 5-element tuples without a file name, while `patches` stays empty (apart from text encoder weights loaded through `load_networks` when no `mask` is set), so extensions that filter `patches` by file name such as LoRA Block Weight do not filter hooked LoRAs. The percentages of `schedule=w@pct,...`, `start` and `end` map to the `[0, 1]` timestep range of `model_sampling` through `HookKeyframe`, so passes that start below `sigma_max` such as img2img and hires fix evaluate only the keyframes whose `start_percent` falls within their denoising sigma window. With dynamic VRAM on, a `<lora:...>` tag with `start`, `end`, `schedule`, `mask` or a step schedule loads a non-dynamic copy of the diffusion model on first use, logs its size in GiB once, and reuses that copy across consecutive hooked generations (when enough VRAM is free, both the dynamic model and the classic delegate can stay resident in VRAM until memory is needed), releasing it on the first generation without hooks or when the checkpoint is unloaded. With a refiner and `sd_checkpoints_limit == 1`, hooked generations under dynamic VRAM reload each checkpoint's classic UNet on every switch between base and refiner. While dynamic VRAM uses the delegate, `sd_model.model.diffusion_model` still points to the dynamic model whereas `forge_objects.unet` carries the classic delegate, so A1111 extensions that patch modules directly on `sd_model.model.diffusion_model` do not reach the delegate. With the `nativo` and `nativo-ab` sampling host modes the hooked LoRAs go on the conds, as on the native families.

## LoRA step schedules

The weight of a `<lora:...>` tag can follow the sampling steps, written as in the loractl extension or as in Forge Neo:

- loractl: points `w@t` separated by `,` or `;`, with `@` or `~` between the weight and its position: `<lora:name:0@0,1@1>`, `<lora:name:1@0;0.5@0.6>`, `<lora:name:0~0,1~4>`. While every `t` is at most 1 it is a fraction of the steps, x = step / (steps - 2) as in loractl, so `0@0,1@1` reaches 1 at the step before the last. When the last `t` is above 1 every `t` is an absolute step. A point without `@t` takes t = 1, as in loractl, which however reads only the first number when the first point has no `@`.
- Forge Neo: the points in brackets, `<lora:name:[0@0,1@1]>`, with x = step / steps as in Forge Neo, so at 8 steps `[0@0,1@1]` ends at 0.875.

Both interpolate linearly between the points and keep the first and the last weight outside them. Forge Neo fails before a first point with t above 0, where `<lora:name:0.5@0.3,1@1>` keeps 0.5.

A schedule can stand in any weight of the tag, with the cascade of loractl: the first value is the text encoder weight (`te=` replaces it) and the second the diffusion model weight (`unet=` replaces it), which otherwise takes the text encoder one, `hr=` sets both weights of the hires fix pass, which otherwise take the first pass ones, and `hrte=` and `hrunet=` set each of them. `<lora:name:0.8:0.5>` keeps its A1111 meaning, and `<loractl:...>` is an alias of `<lora:...>`.

- Step: the weight of a model evaluation is w(step, steps), with step the `steps_done` of `on_cfg_denoiser` (the steps the sampler reported, see above) and steps its `total_sampling_steps`, the steps of the pass (the denoising window in img2img and hires fix), on the A1111 route and on the native route alike. loractl and Forge Neo read `sampling_step`, which lags one step: their curves reach each weight one step later. The second evaluation of Heun, DPM2, DPM++ 2S a and DPM++ SDE takes the weight of the next step.
- Text encoder: the prompt is encoded once, so it takes the weight of its schedule at step 0, w(0), as a static LoRA through `load_networks`, also with the Forge Neo syntax (Forge Neo leaves the text encoder at 0: `<lora:name:0:[0@0,1@1]>` does the same). With `mask=` the text encoder is skipped, as before.
- Diffusion model: a schedule goes through a hook with a `StepScheduleKeyframeGroup` whose strength `on_cfg_denoiser` sets before each model evaluation. Each new weight makes ComfyUI patch the weights of that LoRA again (restore them and compute the new ones in fp32), so a ramp costs one repatch per step: about 0.7 s per change on the CPU for an SD1.5 LoRA on 192 modules, more than a 64x64 step. A constant stretch costs nothing. On the GPU a change cost about 70 ms on SD1.5, 1 s on SDXL and 0.9 s on Anima, so a ramp of 20 steps on SDXL took 21 s against 2.7 s for the static LoRA.
- A constant schedule (`1@0,1@1`, `[0.8]`) is its number and loads as a static LoRA, the same as `<lora:name:1>` on every device: the hooks compute in fp32 and the static patch in the LoRA compute dtype of the device.
- Hires fix: on SD1, SD2 and SDXL the hires pass activates the LoRA again with `hr=`, `hrte=` and `hrunet=`, and a schedule runs over the steps of that pass. The hires text encoder takes `hrte` only when the hires prompt is encoded in the hires pass. When it is encoded with the first pass, the default with the same checkpoint, it takes `te`, as in loractl. The native families run the hires pass with the first pass schedule over the hires steps, without `hr=`.
- Each sampling call starts the schedule again: the stages of a native recipe and the refiner of the `nativo` sampling host mode.
- `schedule=`, `start=` and `end=` keep their timestep keyframes. With a schedule in a weight they are ignored and a notice says so. The positional `w@t` form went through those keyframes before.
- Infotext: the tag stays in the prompt, `Lora hashes` lists the LoRA and `Lora schedule` gives the diffusion model schedule of each LoRA (`name=0@0,1@1`, and `name hr=...` when the hires one differs). Pasting the infotext does not read it: the schedule comes back with the tag in the prompt.
- LoRA Block Weight does not see the diffusion model part of a LoRA with a schedule, as with any hooked LoRA.
- The loractl extension (`sd-webui-loractl` and `sd_webui_loractl_reforge_y`), while its Dynamic Lora Weights are enabled, replaces the lora extra network and rewrites every tag to weight 1 before the built-in schedules read it, and reloads the LoRA at each step itself. Enabling it once also registers its own network as the `loractl` alias and leaves it there until a restart, also after it is turned off, so `<loractl:...>` tags stop reaching the built-in and their LoRA is dropped (`<lora:...>` keeps working). The console says so at startup when it is enabled. Disable the extension in Extensions when using the built-in schedules.

## Video and Audio tabs

The Video and Audio tabs (ids `video` and `audio`, `modules.scripts.MEDIA_TABS`) have runners of their own, `modules.scripts.scripts_video` and `scripts_audio`, built as txt2img: the scripts there get `is_img2img` `False`, `is_txt2img` `True` and `tabname` `video` or `audio`, and `show(False)` decides between always visible and the Script dropdown. A script shows in a media tab only when it is marked for it, so the UIs written for txt2img and img2img stay out of these tabs. The runner of a media tab decides by class, before it makes any instance:

- `media_tabs = ('video',)`, `('audio',)` or `('video', 'audio')` on the `Script` class marks it (a single string is one tab, the names are lowercase). The tab makes an instance of its own, so `__init__` runs once more for each media tab the script shows in, and never for the others. `media_tabs = ()` keeps a script out of the media tabs.
- Without it, `modules.scripts.MEDIA_SCRIPTS` decides by the lowercase title of the script's txt2img instance (fnmatch patterns), for the extensions known to act on the video or audio families that do not know these tabs. The media tab takes a shallow copy of that txt2img instance and does not run `__init__` again, so an extension that registers callbacks or keeps itself in a global from `__init__`, and counts on two instances per build, keeps its two. The copy shares with the txt2img instance what `__init__` made (Dynamic Prompts its prompt writer and wildcard manager).
- An error while deciding (a `media_tabs` that is not a tuple of names, a failing `title()`) is reported in the console and leaves the script out of that tab, as an error in `__init__` does.
- A hidden Video or Audio tab (Settings, Hidden UI tabs) is not built: its runner stays empty and none of its scripts gets an instance or a `ui()` call.

| Script | Video | Audio | How | Why |
|---|---|---|---|---|
| Sampler, Seed, Family (built in) | yes | yes | `media_tabs` | the controls of the tab |
| Comments (built in) | yes | yes | `media_tabs` | it strips the comments of the prompts, whatever the family |
| ControlNet (built in) | yes | no | `media_tabs` | the model patches of the video families (MiniMax H3 Fun); no audio family takes a ControlNet |
| Dynamic Prompts (`sd-dynamic-prompts`) | yes | yes | `MEDIA_SCRIPTS`, copy | it rewrites the prompts; in combinatorial mode or with a max generations it also sets the batch count, so each prompt is a whole video or audio |

Left out until they are checked on a video or audio family: the scripts that the native families gate by capability (`modules_forge/feature_gate.py`: FreeU, SAG, HyperTile, Kohya HRFix and MultiDiffusion need UNet blocks or 4D latents, which no video or audio family has, Latent Modifier, Dynamic Thresholding and APG need discrete timesteps), Advanced Model Sampling, RescaleCFG, Mahiro CFG, Never OOM, NegPiP (no effect on the native families), LoRA Block Weight, the image region and detailer extensions (Regional Prompter, Forge Couple, ADetailer), the Refiner, and the selectable scripts (X/Y/Z plot, Prompts from file and the rest), which build image grids or loops.

Element ids in a media tab take the tab as prefix also for the scripts whose `show` differs between txt2img and img2img: `script_video_<title>_<item>` from `Script.elem_id` and `video_<item>` from `ScriptBuiltinUI.elem_id`. ControlNet takes `<tab>_generate`, `<tab>_width` and `<tab>_height` of a media tab, and registers the callbacks of its units in that tab once the tab has them, with the refresh of their model list when the checkpoint changes (`settings_json`, made before the media tabs): there is no hires fix option.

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

These extensions were verified on the GPU with the UI on Gradio 4.40.0, through the API, each at a fixed commit: two passes of the same request give the same image (a = b), the extension has the expected effect, and the server log has no errors. The forks are the `reforge` branch of each (Ported extensions in the README). Turned off, Forge Couple, Regional Prompter, LoRA Block Weight, NegPiP and NAI API leave the image unchanged.

| Extension | Commit | Families | Notes |
|---|---|---|---|
| ADetailer (`ADetailer-reForge`, port of ADetailer Neo) | `76d27a6` | SD1.5, SDXL, Anima, MOSS Image | SD1.5: the face detector, the Anzhc model with detector classes, MediaPipe and a separate checkpoint with its VAE, with no downloads. SDXL at 1024: the face detector, also with a separate VAE. Anima and MOSS Image repaint through the native inpaint |
| NAI API (`sdwebui-nai-api-reforge`) | `e7411b1` | none (NovelAI generates) | loads, its UI builds and with Enable off the image is unchanged (checked at `21d07c3`, `e7411b1` merges upstream `8e672be` on top and loaded without errors in the later checks). The GPU checks send no request to NovelAI: generation through NovelAI was checked on the CPU with a few real requests while porting it |
| Forge Couple (`sd-forge-couple-reforge`) | `850845e` | SD1.5, SDXL, Anima | SD1.5 and SDXL give the images of upstream `c7884e8`, with the regions of Basic, Mask and inverted Mask on their side. Anima: Basic, Mask, inverted Mask, Advanced with one region over the whole image, a batch of 2, Anima turbo at CFG 1 and hires fix. With torch.compile it runs eager (`Compile: eager (Forge Couple)`) and gives the eager image |
| Regional Prompter (`sd-webui-regional-prompter-reforge`) | `cfa7947` | SD1.5, SDXL, Anima, MOSS Image, Krea2 | SD1.5 and SDXL give the images of upstream `9d6c1f4` (BREAK, and Matrix columns in Attention mode). Anima: Attention, Latent, Mask, and hires fix in Attention and Latent, with the regions on their side, and the next generation without it gives the base image. MOSS Image: Attention and Latent, and skip layer guidance still acts. Krea2 (nvfp4): Attention and Latent. Off it gives the base image on the three families. With torch.compile on Anima it runs eager (`Compile: eager (Regional Prompter)`) and gives the eager image |
| LoRA Block Weight (`sd-webui-lora-block-weight-reforge`) | `1d72d0a` | SD1.5, SDXL, Anima, MOSS Image, Krea2 | block weights checked at `c2596a3`: SD1.5 and SDXL give the images of upstream `d9a20b0`, and the infotext keeps `lbw=` in the prompt and `Lora hashes`. On the native families 61 ones give the whole LoRA and 61 zeros the image without it (also on Krea2 nvfp4), and two halves differ. A LoRA with `start=` gives the same image with LBW on and off, since reForge schedules it with hooks. `1d72d0a` reads the tag keys whole and leaves LoRAs with a step schedule to reForge: in the checks of the built-in step schedules those tags ran with LBW on without errors. With its checkbox on each generation rebuilds the patched model, about 0.7 to 0.9 s more on Anima, MOSS Image and Krea2. Flux was not checked |
| NegPiP (`sd-webui-negpip`, hako-mikan) | `97140e4` | SD1.5, SDXL | `(wooden table:-1.0)` with NegPiP differs from the same prompt without it. NegPiP does not act on the native families, where the native negative weight does: on Anima `(dog:-1.0)` differs from the base and from `(dog:-0.0)`, a = b. There is no fork |
| loractl (built in, `extensions-builtin/Lora`) | built in | SD1.5, SDXL, Anima | steps and ramps in both syntaxes with the expected weight at each step, a constant schedule gives the static LoRA, pasting the infotext restores the schedule, `te=` and `unet=`, and `hr=` with hires fix. See LoRA step schedules above |

With Gradio 3.41.2, the upstream Forge Couple (`c7884e8`), Regional Prompter (`9d6c1f4`), LoRA Block Weight (`d9a20b0`), NegPiP (`97140e4`), steer-cfg attention guidance (`de87a39`) and Detail Daemon (`1947999`) were verified on the GPU on SD1.5 and SDXL. steer-cfg attention guidance and Detail Daemon were not verified again on the GPU with Gradio 4.

IC-Light (`sd-forge-ic-light` `18e51f2`) does not load: it imports `rembg`, which the venv does not ship, and its `patch_weight.py` replaces `comfy.lora.calculate_weight` with a wrapper that takes no keyword arguments while ComfyUI calls it with `intermediate_dtype=`, so it would break every LoRA of the session even with `rembg` installed.

Regional Prompter keeps state after its generation that NegPiP reads (`rpscript.hooked`), so a NegPiP generation on SD1.5 right after a Regional Prompter one can differ from the same request on a fresh server. This is an interaction between the two extensions, not of reForge: they behave the same on A1111 and Forge Neo.

## Extensions checked on reForge

These extensions were checked on the CPU with the UI on Gradio 4.40.0, each at a fixed commit, on SD1.5 through the API: the extension loads without errors, its accordion is in the UI and its scripts in `/sdapi/v1/scripts`, and a generation with its default arguments gives the same image as on Gradio 3.41.2.

The extensions from Tag Autocomplete on were checked later in the same way, without the comparison with Gradio 3.41.2: they load, their UI works in a headless browser and they generate through the API with their own arguments.

The rows of Forge Couple, Regional Prompter, LoRA Block Weight, ADetailer and NAI API now give the forks that replace the original extensions, checked on the CPU in the same way and on the GPU (Verified extensions above), and loractl is built in.

| Extension | Commit | Checked | Notes |
|---|---|---|---|
| Forge Couple (`sd-forge-couple-reforge`, fork of `sd-forge-couple`) | `850845e` | Loads and generates through the API on Gradio 4 (CPU, 2026-12-07) | takes its Forge Neo code, and its mask is a ForgeCanvas. A drawn mask was not checked. On SD1.5 and SDXL it gives the images of upstream `c7884e8` |
| Regional Prompter (`sd-webui-regional-prompter-reforge`, fork of `sd-webui-regional-prompter`) | `cfa7947` | Loads and generates through the API on Gradio 4 (CPU, 2026-12-07) | its Mask tab uses a `gr.ImageEditor`, which needs WebGL in the browser: without WebGL the whole page stops responding. Its `Disable ImageEditor` setting (`regprp_regional_prompter_disable_iamgeeditor`) uses a `gr.Image` instead. Upstream `9d6c1f4` keeps its `on_cfg_denoiser` callback after it ran and logs an error on every later Anima generation, the fork does not |
| LoRA Block Weight (`sd-webui-lora-block-weight-reforge`, fork of `sd-webui-lora-block-weight`) | `1d72d0a` | Loads and generates through the API on Gradio 4 (CPU, 2026-12-07) | its accordion is on by default, so it runs on every request that does not send its arguments. After each generation the fork clears only the LoRA hash instead of unpatching the model, and the next generation rebuilds the patched model (its cost on the GPU is above). LoRAs that reForge applies with hooks (`start=`, `end=`, `schedule=`, `mask=`) or with a step schedule are left to reForge, with a notice on the console |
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
| NAI API (`sdwebui-nai-api-reforge`, fork of `sdwebui-nai-api`) | `e7411b1` | Loads on Gradio 4 (CPU, 2026-12-06) | its accordion and settings load, and with Enable off the image is unchanged. Its components take the Gradio 4 arguments, so Gradio 4 no longer drops some of them with a warning. The key is read from `NAI_API_KEY` or a key file and never written to `config.json`. Generation through NovelAI was checked with a few real requests |
| loractl (built in, `extensions-builtin/Lora`) | built in | Built in, verified on the GPU (2026-12-07) | reads the syntaxes of loractl and Forge Neo (LoRA step schedules above). The external extension `sd_webui_loractl_reforge_y` (`64cc270`) is no longer needed and should be disabled: while its Dynamic Lora Weights are enabled it rewrites the weights before the built-in, and once enabled it takes the `loractl` alias until a restart. It switched the weight at its steps one step late instead of interpolating, skipped the LoRA with the Forge Neo syntax and had no effect on the native families |
| ADetailer (`ADetailer-reForge`, port of ADetailer Neo by Haoming02, from Bing-su's `adetailer`) | `76d27a6` | Loads and generates through the API on Gradio 4 (CPU, 2026-12-06) | picks the classes of YOLO detectors by comma, as numbers or names, and its API also takes the arguments of Bing-su's ADetailer. It downloads only the missing detectors, and none with `HF_HUB_OFFLINE` or `YOLO_OFFLINE`, using those in `models/adetailer`. Its API defaults are those of ADetailer Neo (see its README). Verified on the native families above |
