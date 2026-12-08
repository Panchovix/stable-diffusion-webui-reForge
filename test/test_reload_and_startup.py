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
        sd_vae,
        shared,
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
            mock.patch.object(ui_extra_networks, "initialize", noop), \
            mock.patch.object(ui_extra_networks, "register_default_pages", noop), \
            mock.patch.object(extra_networks, "initialize", noop), \
            mock.patch.object(extra_networks, "register_default_extra_networks", noop), \
            mock.patch.object(main_thread, "run_detached", lambda fn, *a, **kw: queued.append(fn)):
        with mock.patch.object(shared.cmd_opts, "skip_load_model_at_start", True), \
                mock.patch.dict(shared.opts.data, {"skip_load_model_at_start": False}), \
                mock.patch.object(shared.cmd_opts, "ui_debug_mode", False):
            initialize.initialize_rest(reload_script_modules=False)
        skipped = list(queued)
        queued.clear()
        with mock.patch.object(shared.cmd_opts, "skip_load_model_at_start", False), \
                mock.patch.dict(shared.opts.data, {"skip_load_model_at_start": True}), \
                mock.patch.object(shared.cmd_opts, "ui_debug_mode", False):
            initialize.initialize_rest(reload_script_modules=False)
        opts_skipped = list(queued)
        queued.clear()
        with mock.patch.object(shared.cmd_opts, "skip_load_model_at_start", False), \
                mock.patch.dict(shared.opts.data, {"skip_load_model_at_start": False}), \
                mock.patch.object(shared.cmd_opts, "ui_debug_mode", False):
            initialize.initialize_rest(reload_script_modules=False)
        enqueued = list(queued)

    checks["initialize_rest skips main_thread.run_detached(get_sd_model) when skip_load_model_at_start is True (cmd_opts or opts) and enqueues it when False"] = (
        skipped == [] and opts_skipped == [] and enqueued == [sd_models.model_data.get_sd_model]
    )
    return checks


def reload_if_changed_checks():
    from modules import cmd_args, sd_hijack, sd_models, shared

    parsed_default, _ = cmd_args.parser.parse_known_args([])
    parsed_flag, _ = cmd_args.parser.parse_known_args(["--only-reload-changed-checkpoint"])

    reloads = []
    base_model = types.SimpleNamespace(name="base", filename="/models/base.safetensors")
    refiner_model = types.SimpleNamespace(name="refiner", filename="/models/refiner.safetensors")
    dummy_db = types.SimpleNamespace(expected_shape=768, get_expected_shape=lambda: 768)

    def fake_reload(sd_model=None, info=None, forced_reload=False):
        reloads.append((sd_model, info))
        return base_model

    checks = {}
    checks["--only-reload-changed-checkpoint CLI flag defaults to False and parses True"] = (
        parsed_default.only_reload_changed_checkpoint is False
        and parsed_flag.only_reload_changed_checkpoint is True
        and "reload_checkpoint_only_when_changed" in shared.opts.data_labels
    )

    with mock.patch.object(sd_hijack.model_hijack, "embedding_db", dummy_db), \
            mock.patch.object(sd_models, "reload_model_weights", fake_reload), \
            mock.patch.object(sd_models, "load_settings_changed", lambda m: None), \
            mock.patch.object(sd_models.model_data, "loaded_sd_models", [base_model]), \
            mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": "base.safetensors", "reload_checkpoint_only_when_changed": False}), \
            mock.patch.object(shared.cmd_opts, "only_reload_changed_checkpoint", False):
        sd_models.model_data.set_sd_model(base_model)
        reloads.clear()
        sd_models.reload_model_weights_if_changed()
        off_calls = len(reloads)

        with mock.patch.dict(shared.opts.data, {"reload_checkpoint_only_when_changed": True}):
            reloads.clear()
            ret_opt = sd_models.reload_model_weights_if_changed()
            opt_calls = len(reloads)

        with mock.patch.object(shared.cmd_opts, "only_reload_changed_checkpoint", True):
            reloads.clear()
            ret_flag = sd_models.reload_model_weights_if_changed()
            flag_calls = len(reloads)

            with mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": "other.safetensors"}):
                reloads.clear()
                sd_models.reload_model_weights_if_changed()
                ckpt_changed_calls = len(reloads)

            with mock.patch.object(sd_models, "load_settings_changed", lambda m: "dtype changed"):
                reloads.clear()
                sd_models.reload_model_weights_if_changed()
                settings_changed_calls = len(reloads)

            with sd_models.SkipWritingToConfig():
                sd_models.model_data.set_sd_model(refiner_model)
            reloads.clear()
            sd_models.reload_model_weights_if_changed()
            refiner_calls = len(reloads)

        sd_models.model_data.set_sd_model(None)

    checks["reload_model_weights_if_changed skips reload only when enabled and checkpoint, settings and refiner state are unchanged"] = (
        off_calls == 1
        and opt_calls == 0
        and ret_opt is base_model
        and flag_calls == 0
        and ret_flag is base_model
        and ckpt_changed_calls == 1
        and settings_changed_calls == 1
        and refiner_calls == 1
    )

    merged_model = types.SimpleNamespace(name="merged", filename="/models/merged.safetensors")
    with mock.patch.object(sd_hijack.model_hijack, "embedding_db", dummy_db), \
            mock.patch.object(sd_models, "reload_model_weights", fake_reload), \
            mock.patch.object(sd_models, "load_settings_changed", lambda m: None), \
            mock.patch.object(sd_models.model_data, "loaded_sd_models", [base_model]), \
            mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": "base.safetensors", "reload_checkpoint_only_when_changed": False}), \
            mock.patch.object(shared.cmd_opts, "only_reload_changed_checkpoint", False):
        shared.sd_model = merged_model
        reloads.clear()
        preserved = sd_models.reload_model_weights_if_changed()
        preserved_calls = len(reloads)

        with mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": "other.safetensors"}):
            reloads.clear()
            sd_models.reload_model_weights_if_changed()
            after_switch_calls = len(reloads)

        sd_models.model_data.set_sd_model(None)

    checks["in-memory merged model assigned to shared.sd_model is preserved with default settings until sd_model_checkpoint changes"] = (
        preserved is merged_model
        and preserved_calls == 0
        and after_switch_calls == 1
    )

    import inspect
    from modules import launch_utils

    src = inspect.getsource(launch_utils.prepare_environment)
    with open(os.path.join(ROOT, "requirements_versions.txt"), encoding="utf-8") as f:
        reqs = [line.strip() for line in f if line.strip().startswith("open-clip-torch")]
    checks["launch_utils.prepare_environment defaults OPENCLIP_PACKAGE to open-clip-torch==2.30.0 matching requirements_versions.txt"] = (
        reqs == ["open-clip-torch==2.30.0"]
        and "os.environ.get('OPENCLIP_PACKAGE', \"open-clip-torch==2.30.0\")" in src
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
        checks = {**reload_checks(), **startup_checks(), **reload_if_changed_checks()}
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_reload_and_startup():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
