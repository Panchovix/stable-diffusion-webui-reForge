# Advanced install

What the launcher (`modules/launch_utils.py`) installs and how to change it. For the basic install, see the README.

## Python

- 3.12 is recommended, 3.11 also works. Outside 3.11 to 3.15 the launcher prints a warning (it does not stop), `--skip-python-version-check` hides it.
- 3.13 and 3.14 are supported on Linux and Windows using NumPy 2 (`numpy==2.3.5`, `pillow==11.3.0`, `blendmodes==2025`, `scikit-image==0.26.0` on 3.14). On Linux, the launcher sets `CFLAGS=-Wno-error=incompatible-pointer-types` for any extension that compiles older C code.
- 3.15 support is experimental (`numpy==2.5.5`, `pillow==13.0.0`, `blendmodes==2025`): the launcher prints a startup notice because official `cp315` wheels are not yet published on PyPI for three libraries, so users on 3.15 currently need to compile them manually from source into the venv:
  - `kornia-rs` (Rust + `maturin build --release --no-default-features` with `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1`).
  - `onnxruntime-gpu` (CMake + CUDA/cuDNN, used by extensions such as ADetailer, ControlNet preprocessors, RemBG, and InsightFace).
  - `scikit-image` (`0.26.0` built from source with Cython and Meson, or alternatively install the pre-release wheel with `pip install --pre scikit-image==0.27.0rc1`).
  - Optional CUDA acceleration packages (`cublas-ops`, `sageattention`, `sageattn3`, `flash-attn`) also require source builds on 3.15 until `cp315` wheels exist, and proprietary `nvidia-vfx` has no `cp315` wheel yet.
- Windows 7 is not supported: Python 3.11 does not run on it.

## Gradio and the venv

- The UI runs on Gradio 6.33.0 with gradio_client 2.7.2, FastAPI 0.168.0, Starlette 1.10.0, pydantic 2.14.4 with pydantic-core 2.50.5, tomlkit 0.14.0, httpx 0.29.0, huggingface_hub 2.7.0, transformers 5.27.1, safetensors 0.8.0, and diffusers 0.43.0, pinned in `requirements_versions.txt` (`gradio_rangeslider` for Gradio 6 is vendored under `modules_forge/packages/gradio_rangeslider`).
- On every start the launcher compares each pinned version of `requirements_versions.txt` with the installed one and runs `pip install -r requirements_versions.txt` when one differs. `--skip-install` skips that install.
- Existing Gradio 4.40.0 venvs (`main` / `dev` since 12-07-26) upgrade in place automatically on startup after `git pull`: `modules/launch_utils.py` removes legacy PyPI `gradio_rangeslider` (0.0.8, which pinned `gradio<5.0`) when installed and upgrades all pinned packages in `requirements_versions.txt` to Gradio 6.33.0 (`PIP_CONSTRAINT` also prevents extension `install.py` scripts from downgrading core versions). Installs coming from `main-pre-newbackend` (Gradio 3.41.2), or users switching back and forth between `main-pre-newbackend` and `main`/`dev`, should use a separate venv (`venv_dir` in `webui-user.sh` or `VENV_DIR` in `webui-user.bat`).
- At startup the version check prints a warning when the installed Gradio is not 6.33.0 (`--skip-version-check` hides it).

## torch

The launcher installs torch only when torch or torchvision are missing, or with `--reinstall-torch`. By default it runs:

    pip install torch==2.15.0 torchvision==0.29.2 --extra-index-url https://download.pytorch.org/whl/cu134

- The reforge_comfy backend needs torch 2.7 or newer (the minimum ComfyUI states at the commit in `comfy_upstream.txt`).
- The optimized CUDA kernels of comfy-kitchen need a CUDA 13.0 (cu130) or newer build. With an older CUDA build they are disabled and a warning is printed on every startup.
- NVIDIA GPUs older than the RTX 20 / GTX 16 series (Maxwell, Pascal, Volta): when every GPU reported by `nvidia-smi` has a compute capability below 7.5, and neither `TORCH_COMMAND` nor `TORCH_INDEX_URL` is set, the launcher installs `torch==2.14.1 torchvision==0.29.1` from the cu126 index instead, the last build that supports them. On that build the default xformers package is skipped (see below) and the comfy-kitchen CUDA kernels are disabled with the warning above.

## xformers

The launcher installs xformers only with `--xformers` (`--reinstall-xformers` installs it again). The default package is `xformers==0.0.36 mslk==1.4.0` from the cu134 index, installed with `--no-deps`, and it needs torch 2.15. With any other installed torch it is skipped with a message, unless `XFORMERS_PACKAGE` is set. Without `--xformers` (or `--force-enable-xformers`, which uses an installed xformers without installing it) the backend runs with xformers disabled.

## Triton on Windows and attention wheels

- **Triton on Windows (`triton-windows`)**: PyTorch Windows wheels do not bundle Triton (unlike Linux wheels, which pull `triton` automatically). On Windows (excluding `--use-ipex`, `--always-cpu`, and `+cpu`/`+xpu` torch builds), the launcher automatically installs `triton-windows` matched to the installed PyTorch (`triton-windows>=3.9.0,<3.10` for torch 2.15 on Python 3.11–3.15 using PyPI's `cp311`/`cp312-abi3` wheels, or `triton-windows>=3.8.0,<3.9` for legacy torch 2.14 on Python 3.11–3.14). This enables SageAttention, `torch.compile` (Inductor), SDNQ Triton kernels, and `UnlockedFP32Linear` out of the box without installing Visual Studio. Set `TRITON_WINDOWS_PACKAGE` to override the spec, or `TRITON_WINDOWS_PACKAGE=0` to disable automatic installation.
- **SageAttention 2 (`--use-sage-attention`)**: when `--use-sage-attention` is passed and `sageattention` is not yet installed, on Windows x86_64 with PyTorch >= 2.10 (`cu13*` or `cu12*`) the launcher automatically installs the reproducible ABI3 / libtorch-stable-ABI wheel (`v2.2.0-windows.post6`) from `woct0rdho/SageAttention` (supports Python 3.11–3.15, SM 80/89/90/120, and head dim 256). On Linux, no prebuilt `torch 2.15 + cu134` wheel exists yet: compile from `thu-ml/SageAttention` or set `SAGEATTENTION_PACKAGE` (alternatively, `--use-ck-attention` is built in via `comfy-kitchen`).
- **FlashAttention 2 (`--use-flash-attention`)**: when `--use-flash-attention` is passed and `flash_attn` is not yet installed, on Windows and Linux x86_64 with the default `torch 2.15 + cu134` (Python 3.11–3.15) the launcher automatically installs the matching `flash-attn 2.8.3` wheel from `mjun0812/flash-attention-prebuild-wheels` (`v1.6.1` on Windows, `v1.5.0` `manylinux_2_28` on Linux). Set `FLASH_ATTN_PACKAGE` to install a different build.
- **SageAttention 3 (`--use-sage-attention3`)**: no reliable `torch 2.15 + cu134` prebuilt wheel exists yet; Blackwell users need to compile `sageattention3_blackwell/` from `thu-ml/SageAttention`.

## Another torch build (CUDA 11, older drivers)

Two environment variables change the torch install. Set them in `webui-user.bat` (`set NAME=value`) or `webui-user.sh` (`export NAME="value"`), and add `--reinstall-torch` if torch is already installed.

- `TORCH_INDEX_URL` replaces only the index of the default command: the version stays torch 2.15.0, so it only helps when that index has a 2.15.0 build.
- `TORCH_COMMAND` replaces the whole command. The launcher runs it as `python -m <TORCH_COMMAND>`, so it starts with `pip install`. For CUDA 11.8, or a driver too old for CUDA 13, use a cu118 or cu126 build of torch 2.7 or newer, for example:

      pip install torch==2.7.1 torchvision==0.22.1 --extra-index-url https://download.pytorch.org/whl/cu118

Setting either variable also turns off the automatic choice for GPUs older than Turing. With such a build:

- xformers is skipped unless `XFORMERS_PACKAGE` names a build that matches that torch.
- The comfy-kitchen CUDA kernels are disabled and the warning is printed on every startup, because the build is older than CUDA 13.0.

## CPU use and PyTorch dependencies

To run on CPU, pass `--always-cpu --skip-torch-cuda-test`. The first flag selects the CPU for inference. The second skips the launcher's GPU check. These flags leave the installed wheels in place. For a CPU-only installation, select CPU wheels when setting up the environment. To switch an existing environment, use the explicit `TORCH_COMMAND` and `--reinstall-torch` route above with a matching set of wheels.

After PyTorch selection, dependency installs through `launch.run_pip` and [extension installers](extensions_contract.md#installation) preserve the installed versions of `torch`, `torchvision` and `torchaudio`, including CPU, CUDA and other build tags. An incompatible dependency fails resolution. Choose a compatible extension release or change the PyTorch build yourself. Packages that are absent, such as optional `torchaudio`, remain available for installation when required.

## Intel Arc (XPU) and DirectML

`--use-ipex` installs the PyTorch XPU build (`torch 2.15.0+xpu` from https://download.pytorch.org/whl/xpu, set `TORCH_INDEX_URL` or `TORCH_COMMAND` to change it) and the backend runs on the Intel GPU through the native XPU support of PyTorch, without intel-extension-for-pytorch. A venv that already has a CUDA torch needs `--reinstall-torch` once. It has not been tested on Intel hardware yet: if something fails, please open an issue with the console log.

DirectML is not supported by the reforge_comfy backend: use the `main-pre-newbackend` branch (`git checkout main-pre-newbackend`). `--directml` is ignored with a warning.

## Using uv

Optional opt-in support for [uv](https://docs.astral.sh/uv/) speeds up initial virtual environment creation and package installation without changing default `venv`/`pip` behavior for existing installs.

- **Enable**: install `uv` on your `PATH`, then either set `export USE_UV=1` in `webui-user.sh` (`set USE_UV=1` in `webui-user.bat`) or add `--use-uv` to `COMMANDLINE_ARGS` / CLI arguments. Accepted truthy values for `USE_UV` are `1`, `true`, `yes`, and `on`.
- **Force standard pip/venv**: set `USE_UV=0` (`false`, `no`, or `off`) to disable `uv` even if `--use-uv` is present in `COMMANDLINE_ARGS`.
- **Custom binary**: set `UV_BIN` (or `UV`) to point to a specific `uv` executable if it is not on `PATH`.
- **Venv creation**: when creating a new venv, `webui.sh` and `webui.bat` run `uv venv --python <python> --seed <venv_dir>`. The `--seed` flag keeps `pip` installed inside the venv so third-party extensions that invoke `python -m pip` directly keep working.
- **Package installs and fallback**: `modules/launch_utils.py` routes `TORCH_COMMAND` (`pip ...`), core requirements, and extension `run_pip()` calls through `uv pip --python <venv_python>`, strips pip-only `--prefer-binary`, translates `-I`/`--ignore-installed` to `--reinstall`, adds `--index-strategy unsafe-best-match` when `--extra-index-url` is used (so CUDA wheels resolve across PyPI and PyTorch indexes), and forwards `PIP_CONSTRAINT` into `UV_CONSTRAINT`. If `uv` is missing, a pip subcommand is unsupported by `uv pip`, or an extension passes a pip-only flag that `uv pip` rejects, the launcher logs a warning and falls back to `python -m pip` automatically.

## Old `repositories/` folders

The launcher no longer clones or reads `repositories/stable-diffusion-stability-ai`, `generative-models`, `k-diffusion`, `BLIP` or `stable-diffusion-webui-assets`: what is still needed ships with the repository, and those five folders left by an older install can be deleted. Other folders under `repositories/` were created by extensions and still belong to them.
