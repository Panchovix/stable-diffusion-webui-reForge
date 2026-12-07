# Advanced install

What the launcher (`modules/launch_utils.py`) installs and how to change it. For the basic install, see the README.

## Python

- 3.12 is recommended, 3.11 also works. Outside 3.11 to 3.14 the launcher prints a warning (it does not stop), `--skip-python-version-check` hides it.
- On Linux, 3.13 and 3.14 also work, but numpy 1.26.4 (and pillow 10.4.0 on 3.14) have no wheels for them and are built from source, so you need gcc and the Python development headers. On 3.13 and 3.14 the launcher sets `CFLAGS=-Wno-error=incompatible-pointer-types` for that build.
- 3.15 is not supported yet: Gradio 4.40.0 needs pillow older than 11, and numpy stays at 1.26.4 (scipy for 3.15 needs numpy 2).
- Windows 7 is not supported: Python 3.11 does not run on it.

## Gradio and the venv

- The UI runs on Gradio 4.40.0 with gradio_client 1.2.0, gradio_rangeslider 0.0.8, FastAPI 0.127.1, Starlette 0.50.0, pydantic 2.10.6 with pydantic-core 2.27.2, python-multipart 0.0.22 and tomlkit 0.12.0, pinned in `requirements_versions.txt`. httpx stays at 0.24.1.
- On every start the launcher compares each pinned version of `requirements_versions.txt` with the installed one and runs `pip install -r requirements_versions.txt` when one differs. `--skip-install` skips that install.
- For an install that ran on Gradio 3.41.2 (main before 12-07-26, main-pre-newbackend, or dev before the move to Gradio 4), use a new venv. Delete the `venv` folder of the install, or set `venv_dir` in `webui-user.sh` or `VENV_DIR` in `webui-user.bat` to a new folder, and run `webui-user.bat` (Windows) or `./webui.sh` (Linux) again. This version was checked on new venvs, updating a Gradio 3.41.2 venv in place was not tested.
- At startup the version check prints a warning when the installed Gradio 4 is not 4.40.0 (`--skip-version-check` hides it), for example when an extension installs another Gradio. A Gradio 3.41.2 venv started with `--skip-install` does not get that far: startup stops with `ModuleNotFoundError: No module named 'gradio.component_meta'`.

## torch

The launcher installs torch only when torch or torchvision are missing, or with `--reinstall-torch`. By default it runs:

    pip install torch==2.15.0 torchvision==0.29.2 --extra-index-url https://download.pytorch.org/whl/cu134

- The reforge_comfy backend needs torch 2.7 or newer (the minimum ComfyUI states at the commit in `comfy_upstream.txt`).
- The optimized CUDA kernels of comfy-kitchen need a CUDA 13.0 (cu130) or newer build. With an older CUDA build they are disabled and a warning is printed on every startup.
- NVIDIA GPUs older than the RTX 20 / GTX 16 series (Maxwell, Pascal, Volta): when every GPU reported by `nvidia-smi` has a compute capability below 7.5, and neither `TORCH_COMMAND` nor `TORCH_INDEX_URL` is set, the launcher installs `torch==2.14.1 torchvision==0.29.1` from the cu126 index instead, the last build that supports them. On that build the default xformers package is skipped (see below) and the comfy-kitchen CUDA kernels are disabled with the warning above.

## xformers

The launcher installs xformers only with `--xformers` (`--reinstall-xformers` installs it again). The default package is `xformers==0.0.36 mslk==1.4.0` from the cu134 index, installed with `--no-deps`, and it needs torch 2.15. With any other installed torch it is skipped with a message, unless `XFORMERS_PACKAGE` is set. Without `--xformers` (or `--force-enable-xformers`, which uses an installed xformers without installing it) the backend runs with xformers disabled.

## Another torch build (CUDA 11, older drivers)

Two environment variables change the torch install. Set them in `webui-user.bat` (`set NAME=value`) or `webui-user.sh` (`export NAME="value"`), and add `--reinstall-torch` if torch is already installed.

- `TORCH_INDEX_URL` replaces only the index of the default command: the version stays torch 2.15.0, so it only helps when that index has a 2.15.0 build.
- `TORCH_COMMAND` replaces the whole command. The launcher runs it as `python -m <TORCH_COMMAND>`, so it starts with `pip install`. For CUDA 11.8, or a driver too old for CUDA 13, use a cu118 or cu126 build of torch 2.7 or newer, for example:

      pip install torch==2.7.1 torchvision==0.22.1 --extra-index-url https://download.pytorch.org/whl/cu118

Setting either variable also turns off the automatic choice for GPUs older than Turing. With such a build:

- xformers is skipped unless `XFORMERS_PACKAGE` names a build that matches that torch.
- The comfy-kitchen CUDA kernels are disabled and the warning is printed on every startup, because the build is older than CUDA 13.0.

## Intel Arc (XPU) and DirectML

`--use-ipex` installs the PyTorch XPU build (`torch 2.15.0+xpu` from https://download.pytorch.org/whl/xpu, set `TORCH_INDEX_URL` or `TORCH_COMMAND` to change it) and the backend runs on the Intel GPU through the native XPU support of PyTorch, without intel-extension-for-pytorch. A venv that already has a CUDA torch needs `--reinstall-torch` once. It has not been tested on Intel hardware yet: if something fails, please open an issue with the console log.

DirectML is not supported by the reforge_comfy backend: use the `main-pre-newbackend` branch (`git checkout main-pre-newbackend`). `--directml` is ignored with a warning.

## Old `repositories/` folders

The launcher no longer clones or reads `repositories/stable-diffusion-stability-ai`, `generative-models`, `k-diffusion`, `BLIP` or `stable-diffusion-webui-assets`: what is still needed ships with the repository, and those five folders left by an older install can be deleted. Other folders under `repositories/` were created by extensions and still belong to them.
