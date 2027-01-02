# Launch options

The defaults work for most installations. If a checkpoint is missing, start with [model directories](#model-directories). To move an existing setup to reForge, check [legacy flags](#legacy-flags) before reusing its launch command.

[Model folders](#model-directories) · [Drives and shares](#external-drives-and-network-shares) · [Startup](#startup-and-updates) · [Web UI](#web-ui) · [API and network](#api-and-network) · [Other options](#other-options)

[Memory](#memory) · [GPUs](#device-selection) · [Attention](#attention) · [Performance](#performance) · [Precision](#precision) · [Compatibility](#compatibility-options) · [Legacy flags](#legacy-flags) · [Removed options](#removed-options)

## Using launch options

* **Windows** · Edit `COMMANDLINE_ARGS` in `webui-user.bat` before `call webui.bat`. Run that batch file.
* **Linux** · Export `COMMANDLINE_ARGS` in `webui-user.sh` and run `./webui.sh`.
* **Both platforms** · Preserve the arguments you already use, quote paths containing spaces and restart the launcher. The `reforge_comfy backend args:` line shows options translated for the backend. Options handled by the Web UI or the launcher can be absent from that line.

Replace uppercase placeholders with your values. Brackets mark optional arguments and `...` means you can supply more values. Flags without a placeholder are switches. Use one spelling when a row lists aliases. For example, `--autolaunch` and `--auto-launch` have the same effect.

Run `python launch.py --help` with your environment active for the core parser's help. Built-in extensions register extra arguments later, including `--lora-dir`. This page covers the core and the included extensions. Third-party extensions can register their own options.

## Model directories

**For SD 1.x, SD 2.x, SDXL or Illustrious, use `--ckpt-dir`.** It also works for a folder shared with native diffusion models. Use `--diffusion-models-dir` for a dedicated folder of native models such as Anima, Krea 2, MOSS-Image or FLUX.

For example, if one folder contains these three weights, the checkpoint selector shows the following results with the default settings.

| How you add the folder | Illustrious XL | Anima | Krea 2 |
| --- | --- | --- | --- |
| Additional checkpoints directories (`--ckpt-dir`) | Yes | Yes | Yes |
| Additional diffusion models directories (`--diffusion-models-dir`) | No | Yes | Yes |

In the UI, open **Settings → Extra model directories → Additional checkpoints directories**. Enter one folder per line and click **Apply settings**. These paths supplement the defaults and launch options. For a dedicated native folder, use **Additional diffusion models directories** and keep **Settings → Diffusion models → List diffusion models as checkpoints** enabled (the default).

### External drives and network shares

Append the lines for your platform after any existing `COMMANDLINE_ARGS` assignment. Adapt the paths, quote each one separately and restart reForge. Options marked `DIR [DIR ...]` accept several paths together or repeated flags.

On Windows, add this line before `call webui.bat` in `webui-user.bat`. It scans a local folder and a mapped drive.

```bat
set COMMANDLINE_ARGS=%COMMANDLINE_ARGS% --ckpt-dir "D:/AI Models/Checkpoints" "Z:/Checkpoints"
```

For a Windows network share (UNC), replace `"Z:/Checkpoints"` with `"//nas/models/Checkpoints"`. Forward slashes keep the launcher from treating backslashes as escapes. In Settings you can enter `\\nas\models\Checkpoints` directly. The account running reForge needs access to the share.

On Linux, mount the disk or SMB/Samba share first. In `webui-user.sh`, use its local mount path. The model scanner skips `smb://` URLs.

```bash
export COMMANDLINE_ARGS="${COMMANDLINE_ARGS:-} --ckpt-dir '/mnt/ssd/AI Models' --ckpt-dir '/mnt/nas/checkpoints'"
export COMMANDLINE_ARGS="$COMMANDLINE_ARGS --diffusion-models-dir '/mnt/nas/diffusion_models'"
```

If a disk or share goes offline, reconnect it and click **Refresh** beside the directory status in **Settings → Extra model directories**. This checks the paths again and rescans the catalogs.

### Model search paths

Here `models/` means the active models root. Use [`--models-dir`](#base-directories-and-individual-files) to relocate that entire tree. See [Model families](model_families.md) for the files each family needs.

| Option | Effect |
| --- | --- |
| `--ckpt-dir` `DIR [DIR ...]` | Adds checkpoint folders alongside `models/Stable-diffusion`. The classic scan picks up `.ckpt` and `.safetensors` files. The native model index also scans these folders. |
| `--diffusion-models-dir` `DIR [DIR ...]` | Adds native diffusion model folders (including DiTs) alongside `models/diffusion_models` and `models/unet`. Only recognized native families appear in the checkpoint list through this option. |
| `--text-encoders-dir` `DIR [DIR ...]` | Adds separate text encoders alongside `models/text_encoders`. The native index also checks `models/text_encoder` and `models/clip`. |
| `--vae-dir` `DIR [DIR ...]` | Adds VAE folders alongside `models/VAE`. The native index also checks `models/vae`. |
| `--lora-dir` `DIR [DIR ...]` | Sets the built-in LoRA browser’s search folders. Include `models/Lora` explicitly to keep scanning the default, or add folders through **Additional LoRA directories** in Settings. |
| `--lyco-dir-backcompat` `DIR` | Compatibility option for LoRA previews, default `models/LyCORIS`. Use `--lora-dir` to index the networks themselves. |
| `--model-patches-dir` `DIR [DIR ...]` | Adds patches for the model index and ControlNet units alongside `models/model_patches`. |
| `--controlnet-dir` `DIR` | Sets the primary ControlNet model folder, default `models/ControlNet`. Add another location under **Settings → ControlNet**. |
| `--controlnet-preprocessor-models-dir` `DIR` | Sets the parent folder for annotator models, default `models/ControlNetPreprocessor`. The annotator path in **Settings → ControlNet** takes priority after restart. |
| `--geometry-estimation-dir` `DIR [DIR ...]` | Adds geometry models such as DA3 and MoGe alongside `models/geometry_estimation`. |
| `--detection-dir` `DIR [DIR ...]` | Adds detection and pose models alongside `models/detection`. |
| `--background-removal-dir` `DIR [DIR ...]` | Adds background removal models such as BiRefNet alongside `models/background_removal`. |

### Base directories and individual files

| Option | Effect |
| --- | --- |
| `--data-dir` `DIR` | Sets the base for settings, extensions, embeddings, outputs and the default models root. Defaults to the reForge installation directory. |
| `--models-dir` `DIR` | Replaces the default `<data-dir>/models` root. For example, `--models-dir "D:/AI"` looks for classic checkpoints in `D:/AI/Stable-diffusion`. Use `--ckpt-dir "D:/AI"` if the checkpoints sit directly in `D:/AI`. |
| `--ckpt` `FILE` | Adds and selects one checkpoint file. Loading follows the checkpoint load mode. |
| `--vae-path` `FILE` | Gives one VAE file priority over automatic selection, checkpoint preferences and the VAE setting. |
| `--forge-ref-a1111-home` `DIR` | Reuses existing checkpoint, VAE, embedding, LoRA, ControlNet and annotator folders from an AUTOMATIC1111 checkout. Skips missing folders and paths already specified with the corresponding flag. |
| `--embeddings-dir` `DIR` | Sets the textual inversion embeddings folder, default `<data-dir>/embeddings`. |
| `--textual-inversion-templates-dir` `DIR` | Sets the textual inversion template folder, default `textual_inversion_templates` under the installation directory. |
| `--localizations-dir` `DIR` | Sets the UI translation folder, default `localizations` under the installation directory. |
| `--clip-models-path` `DIR` | Sets the CLIP download cache for Interrogate. Use `--text-encoders-dir` for generation. |

### Face restoration and upscalers

| Option | Effect |
| --- | --- |
| `--codeformer-models-path` `DIR` | Sets the CodeFormer face restoration folder, default `models/Codeformer`. |
| `--gfpgan-models-path` or `--gfpgan-dir` `DIR` | Sets the GFPGAN face restoration folder, default `models/GFPGAN`. |
| `--esrgan-models-path` `DIR` | Sets the ESRGAN folder, default `models/ESRGAN`. |
| `--realesrgan-models-path` `DIR` | Sets the search and download folder for enabled RealESRGAN models, default `models/RealESRGAN`. |
| `--dat-models-path` `DIR` | Sets the DAT model folder, default `models/DAT`. |
| `--upscale-models-path` `DIR` | Adds a folder for image upscalers supported by Spandrel alongside `models/upscale_models`. |
| `--scunet-models-path` `DIR` | Sets the built-in ScuNET model folder, default `models/ScuNET`. |
| `--swinir-models-path` `DIR` | Sets the built-in SwinIR model folder, default `models/SwinIR`. |

## Startup and updates

| Option | Effect |
| --- | --- |
| `--use-uv` | Use [uv for installation](advanced_install.md#using-uv) when available, with a fallback to venv and pip. `USE_UV=1` enables it and `USE_UV=0` overrides the flag. Set `UV_BIN` to select the executable. |
| `--reinstall-torch` | Run the configured Torch and torchvision install command even if both packages are present. The installer may keep matching versions. |
| `--reinstall-xformers` | With `--xformers`, reinstall xFormers even if present. The default package requires Torch 2.15.x. Set `XFORMERS_PACKAGE` for another compatible build. |
| `--skip-install` | Skip routine dependency installs and extension installers. The separate Torch install can still run if Torch or torchvision is missing or you requested a reinstall. |
| `--skip-python-version-check` | Suppress the launcher's Python version warning. |
| `--skip-torch-cuda-test` | Skip the launcher's PyTorch availability test for CUDA or Intel XPU. For CPU inference, also select `--always-cpu`. |
| `--skip-version-check` | Skip the later startup checks for Torch, xFormers and Gradio versions. |
| `--update-check` | Compare the local Git commit with reForge's `main` branch on GitHub and report the result. Leaves the checkout unchanged. |
| `--update-all-extensions` | Run `git pull --autostash` recursively in Git repositories under `extensions`, including disabled extensions. This changes local checkouts. |
| `--skip-prepare-environment` | Skip the Python launcher's preparation step, including package installs, Python and GPU checks and both update options. The shell or batch launcher still handles its virtual environment. |

### Extension loading

| Option | Effect |
| --- | --- |
| `--disable-extra-extensions` | Run only enabled built-in extensions. The launcher skips installers for both built-in and external extensions. |
| `--disable-all-extensions` | Disable all active extensions and skip their installers. Built-in `preload.py` files still run to register arguments. |

### Diagnostics

| Option | Effect |
| --- | --- |
| `--log-startup` | Print startup stages and timings as they run. |
| `--loglevel` `LEVEL` | Set the log level to `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`. Takes precedence over `--verbose` and `SD_WEBUI_LOG_LEVEL`. The backend defaults to `INFO`. |
| `--verbose` `[LEVEL]` | Set the log level to `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`. The flag alone selects `DEBUG`. An explicit `--loglevel` takes priority. |
| `--controlnet-loglevel` `LEVEL` | Set logging for built-in ControlNet and legacy preprocessors. Use the same uppercase levels as above. Defaults to `INFO`. |
| `--disable-console-progressbars` | Hide the extra `Total progress` console bar. Individual progress bars can still appear. |
| `--dump-sysinfo` | Write a timestamped `sysinfo-*.json` in the working directory and exit before environment preparation. Review it before sharing. It can include paths, settings and extension details. |
| `--test-server` | Enable the API for tests, use the bundled empty checkpoint unless `--ckpt` is supplied and disable NaN checks. Test setup runs after environment preparation, so pass `--skip-torch-cuda-test` explicitly if needed. |

## Web UI

| Option | Effect |
| --- | --- |
| `--autolaunch`, `--auto-launch` | Open the default browser on initial launch, including in remote mode. The default **Local** setting opens it only for local launches. |
| `--theme` `MODE` | Request `light` or `dark` through Gradio's `__theme` URL parameter. |
| `--use-textbox-seed` | Start the Seed field blank instead of `-1`. Both select a random seed. Text and long numbers work with or without this flag. |
| `--styles-file` `PATH` | Load prompt styles from a CSV file or a quoted filename pattern such as `"styles/*.csv"`. Repeat for more files. Supplying a path replaces the default `styles.csv` in the data directory. |
| `--ui-debug-mode` | Start a reduced UI for development. Load scripts and Lanczos while skipping normal model discovery, initial checkpoint loading and other initialization steps. |
| `--gradio-debug` | Pass `debug=True` to Gradio when launching the UI. |

### Settings and directories

| Option | Effect |
| --- | --- |
| `--ui-settings-file` `PATH` | Read and save application settings, including extension preferences. Defaults to `config.json` in the data directory. |
| `--ui-config-file` `PATH` | Read and save UI component defaults, including control values and visibility. Defaults to `ui-config.json` in the data directory. |
| `--freeze-settings` | Block changes to application settings and prevent saving them. |
| `--freeze-settings-in-sections` `IDS` | Lock comma-separated section IDs such as `saving-images,upscaling`. See [shared_options.py](https://github.com/Panchovix/stable-diffusion-webui-reForge/blob/main/modules/shared_options.py) for IDs. |
| `--freeze-specific-settings` `KEYS` | Lock comma-separated setting keys such as `samples_save,samples_format` from `config.json`. |
| `--hide-ui-dir-config` | Hide directory controls, restrict path settings and disable server-directory batch processing in img2img and Extras. Also blocks restoring the last prompt from `params.txt`. |

## API and network

The Web UI and the REST API have separate authentication settings. Configure each service you expose. Keep credentials out of logs and screenshots. For local API-only use, set `--nowebui --server-name 127.0.0.1` to bind explicitly to IPv4 loopback.

| Option | Effect |
| --- | --- |
| `--api` | Serve the reForge REST API alongside the Web UI on the same port. |
| `--nowebui` | Run the REST API alone with Uvicorn. Implies API mode and skips the Gradio server. |
| `--port` `NUMBER` | Set the server port. Gradio normally uses `7860` if available. API-only mode defaults to `7861`. |
| `--listen` | Bind to `0.0.0.0` on all IPv4 interfaces unless `--server-name` overrides it. |
| `--server-name` `HOST` | Bind to a specific hostname or IP address. Without either bind option reForge passes `None` to the server. |
| `--subpath` `PATH` | Set the root path for a reverse proxy. Omit the leading slash, for example `--subpath reforge` sets `/reforge`. |
| `--timeout-keep-alive` `SECONDS` | Set Uvicorn's idle keep-alive timeout in API-only mode. Defaults to `30` seconds. |
| `--api-log` | Log requests under `/sdapi`, including the client, method, path, response status and elapsed time. |
| `--api-server-stop` | Register the `server-stop`, `server-restart` and `server-kill` POST routes under `/sdapi/v1/`. Only the Web UI loop handles stop. Restart requires launcher support. Kill exits immediately. |

### Access and sharing

| Option | Effect |
| --- | --- |
| `--gradio-auth` `USER:PASSWORD` | Require a Gradio login. Separate multiple pairs with commas. |
| `--gradio-auth-path` `FILE` | Read additional Gradio logins from a UTF-8 file, one `USER:PASSWORD` pair per line or separated by commas. Keep this file outside served directories. |
| `--api-auth` `USER:PASSWORD` | Require HTTP Basic authentication on reForge API routes. Separate multiple pairs with commas and no spaces. |
| `--share` | Request a public Gradio share link for the Web UI. |
| `--ngrok` `TOKEN` | Open an ngrok tunnel to `127.0.0.1` on the specified port or `7860`. Also accepts `TOKEN:USER:PASSWORD` for tunnel authentication. Set `--port` explicitly in API-only mode. |
| `--ngrok-options` `JSON` | Pass a JSON object to ngrok as one argument. To request the token from the environment, use `{"authtoken_from_env":true}` and supply a placeholder value to `--ngrok` to start the tunnel. |
| `--gradio-allowed-path` `PATH` | Add a file or directory that Gradio may serve. Repeat to add more. Gradio already receives the checkout, data, extension and configured output directories. |
| `--enable-insecure-extension-access` | Re-enable extension management actions such as installation and updates when using `--listen`, `--share`, `--ngrok` or any `--server-name`. Use only with trusted users. |
| `--allow-code` | Enable the **Custom code** script, which runs submitted Python in the reForge process. Keep this off on shared servers. |

### TLS and CORS

| Option | Effect |
| --- | --- |
| `--tls-keyfile` `FILE` | Supply the TLS private key for Gradio or the API-only server. Pair with `--tls-certfile`. |
| `--tls-certfile` `FILE` | Supply the TLS certificate matching `--tls-keyfile`. |
| `--disable-tls-verify` | Pass `ssl_verify=False` to Gradio for a self-signed certificate. Applies only to the Gradio launch. |
| `--cors-allow-origins` `ORIGINS` | Allow cross-origin requests from a comma-separated list of origins without spaces. Include the scheme and port where applicable. |
| `--cors-allow-origins-regex` `REGEX` | Allow origins matching a single regular expression. Can be combined with the explicit origin list. |

## Other options

### Checkpoint loading

| Option | Effect |
| --- | --- |
| `--no-download-sd-model` | Skip the automatic starter download when the model catalog is empty. Normally this is Anima and its components, or NoobAI XL if **List diffusion models as checkpoints** is off. Other downloads can still run. |
| `--skip-load-model-at-start` | Skip the initial checkpoint load even in instant mode. The default **Load on Generation** mode already defers loading. |
| `--only-reload-changed-checkpoint` | Reuse the loaded checkpoint on Generate when its selection and load settings are unchanged. Equivalent to **Only reload checkpoint on generate when changed**. |
| `--no-hashing` | Skip new SHA-256 calculations for checkpoints and LoRAs. Cached hashes remain available. |
| `--disable-safe-unpickle` | Skip reForge's pickle validation in loaders that use `modules.safe`. Use only with files you trust. |

### Filenames and prompt history

| Option | Effect |
| --- | --- |
| `--filenames-max-length` `NUMBER` | Limit each sanitized filename part to this many characters, default `128`. A combined filename can be longer. |
| `--unix-filenames-sanitization` | Replace only `/` in the invalid-character filter. Other cleanup and length limits still apply. Filenames may be incompatible with Windows. |
| `--no-prompt-history` | Skip writing the last generation to `params.txt` and restoring it from that file. Existing files and image metadata are unaffected. |

## Memory

Dynamic VRAM loads weights on demand and evicts them as needed. Automatic selection requires PyTorch 2.8 or later, a working `comfy-aimdo` installation and a supported NVIDIA or AMD GPU. AMD also requires ROCm 7.14 or later. Check the `dynamic vram` value in the startup log. Small configurations have run SDXL with 4 GB of VRAM and SD 1.5 with 2 GB. Requirements vary with the model, resolution, batch size and extensions.

| Option | Effect |
| --- | --- |
| `--disable-dynamic-vram` | Use the classic loader, which estimates how much of a model will fit. |
| `--enable-dynamic-vram` | Request Dynamic VRAM even when automatic hardware or PyTorch checks would skip it. This takes priority over `--disable-dynamic-vram` and `--torch-compile` on GPU. If device initialization fails, reForge falls back to classic loading. |
| `--vram-headroom` `GB` | Ask Dynamic VRAM to keep this much extra memory free, accounting for other applications. Accepts decimals. Defaults to 0 unless changed in Settings. |
| `--reserve-vram` `GB` | Override the backend's allowance for the OS and other applications. Accepts decimals. The default is 400 MiB, or 600 MiB on Windows and 700 MiB on Windows GPUs over 15 GiB. |
| `--always-offload-from-vram`, `--disable-smart-memory` | Both map to the backend's `--disable-smart-memory`. Offload unused models more aggressively to share VRAM with other applications. Dynamic VRAM also unloads models after generation. Reloads can take longer. The parser only accepts `--disable-smart-memory` when you omit the classic modes below. |
| `--disable-pinned-memory` | Reduce pressure on system RAM. Pinned memory speeds up transfers but cannot be swapped out. It is normally enabled on discrete NVIDIA and AMD GPUs. |
| `--async-offload` | Request two streams for asynchronous weight transfers, the default on NVIDIA and AMD. This switch takes no stream count. |
| `--disable-async-offload` | Turn off asynchronous weight transfers, overriding `--async-offload`. |
| `--fast-disk` | Force disk-backed Dynamic VRAM loading and offloading in preference to unpinned RAM. Try this with fast NVMe storage. By default the backend checks the storage device. |
| `--disable-fast-disk` | Turn off the fast disk policy, overriding detection and `--fast-disk`. |
| `--disable-comfy-compiler` | Disable the Dynamic VRAM model compiler and its CUDA graphs. The separate `torch.compile` controls are under [Performance](#performance). |
| `--disable-nvml-pressure` | Measure Dynamic VRAM pressure with CUDA on Windows. Linux already uses CUDA. |
| `--cuda-malloc` | Request PyTorch's `cudaMallocAsync` allocator on supported builds. An allocator already selected in `PYTORCH_CUDA_ALLOC_CONF` takes priority. Speedups can be small. Remove this flag if you encounter instability. |

### Classic memory modes

Choose at most one. GPU-only, high VRAM, no VRAM and CPU modes normally select classic loading. Leave `--enable-dynamic-vram` off when requesting a classic GPU mode.

| Option | Effect |
| --- | --- |
| `--always-gpu` | Keep the diffusion model, text encoders, VAE and intermediate tensors on the GPU. Requires enough VRAM for the full workload. |
| `--always-high-vram` | Keep the diffusion model in GPU memory between uses. Text encoders and the VAE can still offload to RAM. |
| `--always-low-vram` | Run text encoders on CPU and load diffusion weights as space permits. Pair with `--disable-dynamic-vram` because this mode has no effect while Dynamic VRAM is active. |
| `--always-no-vram` | Keep a minimal share of weights on the GPU. Try this if low VRAM mode still runs out of memory. |
| `--always-cpu` | Run inference on CPU. For a CPU-only installation, [skip the launcher CUDA check as well](advanced_install.md#cpu-use-and-pytorch-dependencies). |

To reproduce the earlier memory defaults, use this combination.

```text
--disable-dynamic-vram --disable-pinned-memory --disable-async-offload
```

### Memory mapping

| Option | Effect |
| --- | --- |
| `--lowram` | Let compatible checkpoint loaders load weights directly onto the active device. This can reduce system RAM use and raise peak VRAM use. Dynamic VRAM has its own loading path for safetensors. |
| `--mmap-torch-files` | Pass `mmap=True` to the Comfy backend's PyTorch file loader for compatible files such as `.ckpt` and `.pt`. |
| `--disable-mmap` | Avoid memory mapping in the main safetensors checkpoint loader. Try this if loading is unusually slow. Some Dynamic VRAM loaders still map files. |

## Device selection

| Option | Effect |
| --- | --- |
| `--cuda-device` `IDS` | Limit device visibility to one ID such as `0` or a comma-separated list such as `0,1`. Use `all` to keep the current visibility. The launcher sets the CUDA, HIP and Ascend visibility variables for explicit IDs. |
| `--default-device` `INDEX` | Choose the primary CUDA or XPU device by its zero-based index among visible devices. Overrides the saved Primary GPU and keeps the others available for [MultiGPU](multigpu.md), CFG Split and runtime switching. An out-of-range index stops startup. |
| `--oneapi-device-selector` `SELECTOR` | Set `ONEAPI_DEVICE_SELECTOR` before importing PyTorch to restrict the devices available through oneAPI. |
| `--use-ipex` | Use the Intel XPU PyTorch build when installing PyTorch and check XPU availability at launch. To switch an existing CUDA installation, use `--reinstall-torch` once. See [Intel Arc](advanced_install.md#intel-arc-xpu-and-directml). |

For example, `--cuda-device 2,3 --default-device 1` makes the second visible GPU (physical ID 3) primary.

## Attention

To select an attention implementation, choose at most one of the seven flags below. Leave **Attention kernel** on **Automatic** to follow the command line. A supported choice in Settings can override the diffusion model's kernel. SageAttention, SageAttention 3 and Comfy Kitchen apply to the diffusion model only, so the startup log can still show the backend default. See [installation and wheels](advanced_install.md).

| Option | Effect |
| --- | --- |
| `--attention-pytorch` | Use PyTorch scaled dot product attention (SDPA). This also disables xFormers in the backend. |
| `--attention-split` | Split cross attention into smaller chunks to reduce peak memory. xFormers takes priority when active. |
| `--attention-quad` | Use sub-quadratic cross attention with automatic chunk sizing. xFormers takes priority when active. |
| `--use-sage-attention` | Request [SageAttention](https://github.com/thu-ml/SageAttention). On Windows x86-64 the launcher can install a wheel for CUDA 12 or 13 and PyTorch 2.10 or later. It also installs Triton on supported builds. Install SageAttention separately on Linux. Falls back to default attention if unavailable. |
| `--use-sage-attention3` | Request SageAttention 3. Requires `sageattn3` and a Blackwell GPU. Falls back with a warning if unavailable. |
| `--use-flash-attention` | Request FlashAttention. The launcher can install `flash-attn` on Windows and Linux x86-64 with the default PyTorch 2.15 and CUDA 13.4 build. Startup stops if the package cannot be imported. |
| `--use-ck-attention` | Request Comfy Kitchen INT8 attention on NVIDIA SM75 or newer, or on supported AMD HIP hardware. Falls back to default attention with a notice if unavailable. |

### xFormers and upcasting

| Option | Effect |
| --- | --- |
| `--xformers` | Request xFormers and ask the launcher to install it if needed. The default package requires PyTorch 2.15. |
| `--force-enable-xformers` | Request an existing xFormers installation. The backend still checks availability. Only `--xformers` triggers automatic installation. |
| `--disable-xformers` | Disable xFormers in the backend even if requested. This is the default unless you enable xFormers. |
| `--force-upcast-attention` | Upcast FP16 attention to FP32 on supported paths. Try this to troubleshoot black images. |
| `--dont-upcast-attention` | Disable attention upcasting, including the Settings override. Mutually exclusive with `--force-upcast-attention`. |

### Earlier attention options

These options still select a backend. An explicit split, sub-quadratic, PyTorch, FlashAttention or xFormers request takes priority over these older preferences.

| Option | Effect |
| --- | --- |
| `--opt-split-attention`, `--opt-split-attention-v1`, `--opt-split-attention-invokeai` | All select the same split attention as `--attention-split`. |
| `--opt-sub-quad-attention` | Selects the same sub-quadratic attention as `--attention-quad`. |
| `--opt-sdp-attention`, `--opt-sdp-no-mem-attention` | Both select `--attention-pytorch`. PyTorch can still use memory-efficient kernels with either spelling. |

## Performance

| Option | Effect |
| --- | --- |
| `--fast` `[FEATURE ...]` | Enable experimental optimizations. With no values, reForge enables `fp16_accumulation`, `fp8_matrix_mult` and `cublas_ops`. Supply a space-separated list to select features explicitly. The command line overrides the saved feature list. Output quality may change. |
| `--allow-fp16-accumulation` | Add `fp16_accumulation` to the selected features. Allows FP16 accumulation in supported matrix multiplications. |
| `--force-channels-last` | Request channels-last memory layout for diffusion model inference. |
| `--pytorch-deterministic` | Ask PyTorch to use deterministic algorithms where available and warn when unavailable. This can slow generation and results can still vary. |

For example, `--fast fp8_matrix_mult cublas_ops` requests accelerated matrix multiplication for eligible FP8 weights and cuBLAS operations for eligible FP16 layers. Two more features require explicit selection. `autotune` enables cuDNN benchmarking. `diffusion_graphs` requests CUDA graphs for the Dynamic VRAM compiler and requires `cudaMallocAsync`. reForge tries to enable that allocator automatically when you request graphs without `autotune`. It skips diffusion graphs if the allocator is unavailable.

### torch.compile

Keep the corresponding Settings controls on **Command line** to use these flags. Enable compilation before tuning it. The first generation includes compilation time. Dynamically loaded models run in eager mode, and partially loaded models can also fall back to eager execution.

| Option | Effect |
| --- | --- |
| `--torch-compile` | Compile the diffusion model. This normally disables Dynamic VRAM. reForge logs a notice for unverified model families. |
| `--torch-compile-backend` `BACKEND` | Choose `inductor` (default) or `cudagraphs`. With SageAttention or SageAttention 3, the `cudagraphs` backend leaves the model in eager mode. |
| `--torch-compile-mode` `MODE` | Inductor uses `default` unless you choose `lite`, `reduce-overhead`, `max-autotune` or `max-autotune-no-cudagraphs`. Unsupported presets fall back to `default`. |
| `--torch-compile-static` | Compile static shapes. New image dimensions, batch sizes or prompt lengths can trigger recompilation. |
| `--torch-compile-cudagraphs` | Enable CUDA graphs in Inductor. Graphs stay off by default even in modes that normally enable them. SageAttention and SageAttention 3 disable them. |
| `--torch-compile-emulate-precision-casts` | Preserve eager FP16 or BF16 rounding points in Inductor for every family. Automatic selection enables this for Flux.2, including Klein. |
| `--torch-compile-no-emulate-precision-casts` | Allow Inductor to fuse across low precision casts for all families. Results can drift from eager execution. Choose only one cast policy. |

### Additional Inductor options

These flags add to the Inductor options selected in Settings.

| Option | Effect |
| --- | --- |
| `--torch-compile-max-autotune` | Benchmark candidate kernels during compilation to choose faster implementations. This increases compilation time. |
| `--torch-compile-epilogue-fusion` | Allow Inductor to fuse operations following a template kernel into that kernel. Requires maximum autotuning. |
| `--torch-compile-fallback-random` | Use PyTorch's eager random operations when debugging differences between compiled and eager results. |
| `--torch-compile-shape-padding` | Allow Inductor to pad matrix dimensions for better hardware alignment. |
| `--torch-compile-trace` | Enable Inductor debug tracing during compilation. |
| `--torch-compile-graph-diagram` | Request a graph diagram in the Inductor trace. Use with `--torch-compile-trace`. |

## Precision

Choose at most one dtype per group. Leave component settings on **Automatic** to follow the checkpoint, model family and launch flags. Quantized files can retain their own format. The compute dtype can differ from the storage dtype. Check memory use and image quality after changing precision. See also [SDNQ quantization](sdnq.md) for diffusion models and text encoders.

### Global precision and diagnostics

| Option | Effect |
| --- | --- |
| `--all-in-fp32` | Prefer FP32 by disabling automatic FP16 and BF16 selection. Components with explicit dtype choices can still use other formats. |
| `--all-in-fp16` | Prefer FP16 and set the diffusion model's FP16 flag. Avoid combining this with a different diffusion dtype. |
| `--supports-fp8-compute` | Treat the accelerator as capable of FP8 computation. Use only if detection is wrong. Unsupported hardware can fail at runtime. |
| `--disable-nan-check` | Skip NaN and infinity checks on sampled latents and decoded output. This also skips automatic VAE precision retries and can hide invalid results. |

### Diffusion model

| Option | Effect |
| --- | --- |
| `--unet-in-bf16` | Request BF16 weights for the diffusion model. |
| `--unet-in-fp16` | Request FP16 weights. |
| `--fp32-unet` | Request FP32 weights. This uses twice the storage of FP16. |
| `--fp64-unet` | Request FP64 weights for testing. This uses four times the storage of FP16. |
| `--unet-in-fp8-e4m3fn` | Request FP8 E4M3FN weight storage. |
| `--unet-in-fp8-e5m2` | Request FP8 E5M2 weight storage. |
| `--fp8_e8m0fnu-unet` | Request FP8 E8M0FNU weight storage. Requires a PyTorch build that exposes this dtype. |

### VAE

| Option | Effect |
| --- | --- |
| `--vae-in-fp16` | Request FP16. Some VAEs can produce black images at this precision. |
| `--vae-in-fp32` | Request FP32. Try this if FP16 decoding produces black images or NaNs. |
| `--vae-in-bf16` | Request BF16 on supported devices. |
| `--vae-in-cpu` | Run the VAE on CPU to free GPU memory. Device selection is independent of the VAE dtype switches. |

### Text encoder

| Option | Effect |
| --- | --- |
| `--clip-in-fp8-e4m3fn` | Request FP8 E4M3FN text encoder weights. |
| `--clip-in-fp8-e5m2` | Request FP8 E5M2 text encoder weights. |
| `--clip-in-fp16` | Request FP16 text encoder weights. |
| `--clip-in-fp32` | Request FP32 text encoder weights. |
| `--bf16-text-enc` | Request BF16 text encoder weights. |

## Compatibility options

Older AUTOMATIC1111 commands can include the [attention aliases](#earlier-attention-options) and [LyCORIS preview directory](#model-search-paths). They still have an effect. The following public switch is accepted but has no effect.

| Option | Effect |
| --- | --- |
| `--no-gradio-queue` | reForge warns at startup and keeps the Gradio queue enabled. Remove this switch. |

## Legacy flags

These older switches are accepted for migration and hidden from `--help`. They have no effect on the current ComfyUI backend. Remove them from existing launch commands. A warning at startup may suggest a replacement. The working AUTOMATIC1111 attention aliases are listed under [Attention](#attention).

| Earlier option | What to use now |
| --- | --- |
| `--lowvram`, `--medvram`, `--medvram-sdxl` | Dynamic VRAM already offloads weights that do not fit. For the classic loader try `--disable-dynamic-vram --always-low-vram`. |
| `--always-normal-vram` | Leave the memory mode unset for automatic selection. |
| `--pin-shared-memory` | Pinning is normally enabled on supported GPUs. Use `--disable-pinned-memory` to disable it. |
| `--cuda-stream` | See `--async-offload` and `--disable-async-offload` for transfers. |
| `--no-half-vae` | Use `--vae-in-fp32` or set VAE dtype in Settings. |
| `--precision` `MODE` | Choose `--all-in-fp32`, `--all-in-fp16` or the [component dtype options](#precision). |
| `--upcast-sampling` | The backend manages sampling precision automatically. |
| `--device-id` `ID` | Use `--cuda-device` for visibility or `--default-device` for primary GPU selection. |
| `--use-cpu` `MODULE [MODULE ...]` | Use `--always-cpu` for CPU inference or `--vae-in-cpu` for the VAE. |
| `--xformers-flash-attention` | Use `--use-flash-attention` or the Attention kernel setting. |
| `--disable-opt-split-attention` | Omit split attention flags or explicitly select `--attention-pytorch`. |
| `--sub-quad-q-chunk-size`, `--sub-quad-kv-chunk-size`, `--sub-quad-chunk-threshold` | The backend determines sub-quadratic chunk sizes automatically. |
| `--directml` `[DEVICE]` | DirectML requires the [legacy branch](https://github.com/Panchovix/stable-diffusion-webui-reForge/wiki/Branches). |
| `--disable-ipex-hijack` | Remove this switch. Intel XPU installation uses `--use-ipex`. |
| `--nightly-builds` | Follow the [installation guide](advanced_install.md) to select a specific build. |

### Removed options

The standalone `--no-half` option was removed. A parser may still accept it as an abbreviation of the ignored `--no-half-vae` option. Use the [precision settings](#precision) instead. Other removed switches include `--gradio-queue`, `--always-batch-cond-uncond`, `--config`, `--extra-model-paths-config` and `--disable-cuda-malloc`. See the [removed option checks](https://github.com/Panchovix/stable-diffusion-webui-reForge/blob/main/test/test_cli_flags_cleanup.py) for the longer list.

## Internal diagnostics

These hidden arguments write intermediate data for development. Use a private output directory with enough free space.

| Option | Effect |
| --- | --- |
| `--dump-mask` `DIR` | Save the img2img input and its mask for inspection. |
| `--dump-controlnet` `DIR` | Save the image and mask received by each ControlNet preprocessor. |
| `--dump-native-audio` `DIR` | Save the floating-point waveform of native audio outputs as safetensors. |

## Launcher controls

The Python launcher handles `--help` before extension preloads. It also checks for `--exit` at the end of environment preparation. This can install packages or run requested updates before exiting. Combining it with `--skip-prepare-environment` skips that check.

On Linux, `-f` is a switch for `webui.sh` itself that permits launching as root. Use a regular user account for normal operation.

## Where options are defined

The [backend parser](https://github.com/Panchovix/stable-diffusion-webui-reForge/blob/main/modules_forge/args_parser.py) and [Web UI parser](https://github.com/Panchovix/stable-diffusion-webui-reForge/blob/main/modules/cmd_args.py) share the same argument list. Built-in extensions add options through `preload.py`. [Bootstrap](https://github.com/Panchovix/stable-diffusion-webui-reForge/blob/main/modules_forge/bootstrap.py) translates relevant options to [ComfyUI arguments](https://github.com/Panchovix/stable-diffusion-webui-reForge/blob/main/comfy/cli_args.py).
