**Recommended setup** · Use Git, Python 3.12 and the [main branch](@repo/tree/main). If you already have an installation, see [updating reForge](#updating-reforge).

## First install

```bash
git clone @repo.git
cd stable-diffusion-webui-reForge
git checkout main
```

* **Windows** · Run `webui-user.bat`. You can edit this file to set the Python path or launch options.
* **Linux** · Adjust the paths and options you need in `webui-user.sh`, then run `./webui.sh`.

The launcher creates the environment and installs packages. When it prints a local URL, open it in your browser. Use the [model family guide](@wiki/Model-families) to place your checkpoint, text encoder and VAE. For visual examples see the [gallery](@wiki/Examples).

## Updating reForge

Stop the WebUI. In your reForge checkout, run `git pull --ff-only` and start the launcher again. To switch between the classic and current backend, check [branches and environments](@wiki/Branches) first.

[Python](#python) · [Gradio and the venv](#gradio-and-the-venv) · [PyTorch](#torch) · [CPU](#cpu-use-and-pytorch-dependencies) · [Intel Arc and DirectML](#intel-arc-xpu-and-directml) · [uv](#using-uv)

<!-- content -->

## Optional features

* [SDNQ](@wiki/SDNQ) offers load-time weight quantization and quantized attention.
* RTX Video Super Resolution appears in the upscaler list, including for video frames, with `nvidia-vfx` 0.2.0.0 or later in the environment, a CUDA 13 build of PyTorch, an RTX GPU and a compatible NVIDIA driver. Older packages are ignored with a warning.
* [Launch options](@wiki/Launch-options) covers the full command line, including [checkpoint and model folders](@wiki/Launch-options#model-directories), memory, device selection, attention and the API.
