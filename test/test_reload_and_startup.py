import importlib
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def reload_checks():
    import torch
    from comfy.model_patcher import ModelPatcher
    from modules import sd_models
    from modules.api.api import Api

    checks = {}
    cpu = torch.device("cpu")
    unet = ModelPatcher(torch.nn.Linear(2, 2), cpu, cpu)
    clip_patcher = ModelPatcher(torch.nn.Linear(2, 2), cpu, cpu)
    vae_patcher = ModelPatcher(torch.nn.Linear(2, 2), cpu, cpu)
    audio_patcher = ModelPatcher(torch.nn.Linear(2, 2), cpu, cpu)
    model = types.SimpleNamespace(
        forge_objects=types.SimpleNamespace(
            unet=unet,
            clip=types.SimpleNamespace(patcher=clip_patcher),
            vae=types.SimpleNamespace(patcher=vae_patcher),
            audio_vae=types.SimpleNamespace(patcher=audio_patcher),
        )
    )

    loaded = []
    with mock.patch.object(sd_models.model_management, "load_models_gpu", lambda patchers: loaded.extend(patchers)):
        sd_models.send_model_to_device(None)
        sd_models.send_model_to_device(types.SimpleNamespace())
        sd_models.send_model_to_device(model)
    checks["send_model_to_device passes ModelPatcher objects from unet, clip, vae and audio_vae to load_models_gpu"] = (
        loaded == [unet, clip_patcher, vae_patcher, audio_patcher]
    )

    calls = []
    reloaded_model = types.SimpleNamespace(name="reloaded")

    def fake_reload():
        calls.append("reload")
        sd_models.model_data.sd_model = reloaded_model

    def fake_send(m):
        calls.append(("send", m))

    api = Api.__new__(Api)
    with mock.patch.object(sd_models.model_data, "sd_model", None), \
            mock.patch.object(sd_models, "reload_model_weights", fake_reload), \
            mock.patch.object(sd_models, "send_model_to_device", fake_send):
        result = api.reloadapi()
    checks["Api.reloadapi reloads the checkpoint weights and then sends model_data.sd_model to device"] = (
        result == {} and calls == ["reload", ("send", reloaded_model)]
    )
    return checks


def startup_checks():
    from modules import (
        extensions,
        extra_networks,
        initialize,
        initialize_util,
        localization,
        modelloader,
        scripts,
        sd_models,
        sd_samplers,
        sd_unet,
        sd_vae,
        shared,
        shared_items,
        textual_inversion,
        ui_extra_networks,
    )
    from modules_forge import main_thread

    checks = {}
    queued = []
    noop = lambda *a, **kw: None
    with mock.patch.object(sd_samplers, "set_samplers", noop), \
            mock.patch.object(extensions, "list_extensions", noop), \
            mock.patch.object(initialize_util, "restore_config_state_file", noop), \
            mock.patch.object(sd_models, "list_models", noop), \
            mock.patch.object(localization, "list_localizations", noop), \
            mock.patch.object(scripts, "load_scripts", noop), \
            mock.patch.object(modelloader, "load_upscalers", noop), \
            mock.patch.object(sd_vae, "refresh_vae_list", noop), \
            mock.patch.object(textual_inversion.textual_inversion, "list_textual_inversion_templates", noop), \
            mock.patch.object(sd_unet, "list_unets", noop), \
            mock.patch.object(shared_items, "reload_hypernetworks", noop), \
            mock.patch.object(ui_extra_networks, "initialize", noop), \
            mock.patch.object(ui_extra_networks, "register_default_pages", noop), \
            mock.patch.object(extra_networks, "initialize", noop), \
            mock.patch.object(extra_networks, "register_default_extra_networks", noop), \
            mock.patch.object(main_thread, "run_detached", lambda fn, *a, **kw: queued.append(fn)):
        with mock.patch.object(shared.cmd_opts, "skip_load_model_at_start", True), \
                mock.patch.object(shared.cmd_opts, "ui_debug_mode", False):
            initialize.initialize_rest(reload_script_modules=False)
        skipped = list(queued)
        queued.clear()
        with mock.patch.object(shared.cmd_opts, "skip_load_model_at_start", False), \
                mock.patch.object(shared.cmd_opts, "ui_debug_mode", False):
            initialize.initialize_rest(reload_script_modules=False)
        enqueued = list(queued)

    checks["initialize_rest skips main_thread.run_detached(get_sd_model) when skip_load_model_at_start is True and enqueues it when False"] = (
        skipped == [] and enqueued == [sd_models.model_data.get_sd_model]
    )
    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = {**reload_checks(), **startup_checks()}
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_reload_and_startup():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
