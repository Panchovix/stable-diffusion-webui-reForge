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


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = reload_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_reload_and_startup():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
