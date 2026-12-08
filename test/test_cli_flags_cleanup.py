import contextlib
import importlib
import importlib.util
import io
import logging
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@contextlib.contextmanager
def warnings_logged():
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logging.getLogger().addHandler(handler)
    try:
        yield records
    finally:
        logging.getLogger().removeHandler(handler)


def load_module(name, *rel_parts):
    path = os.path.join(ROOT, *rel_parts)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parses_cleanly(parser, argv):
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            return parser.parse_args(argv), True
        except SystemExit:
            return None, False


def run_checks():
    import comfy.model_management as model_management
    from modules import cmd_args, modelloader, sd_models, shared, upscaler
    from modules_forge import args_parser, bootstrap, forge_memory
    from modules_forge.nodes_frozen import latent_visualization

    checks = {}
    parser = cmd_args.parser

    # 1. Removed flags raise SystemExit
    removed_cmd_args = [
        "--max-batch-count",
        "--always-batch-cond-uncond",
        "--unload-gfpgan",
        "--ngrok-region",
        "--deepdanbooru",
        "--show-negative-prompt",
        "--gradio-img2img-tool",
        "--gradio-inpaint-tool",
        "--gradio-queue",
        "--add-stop-route",
        "--do-not-download-clip",
        "--config",
        "--gfpgan-model",
        "--no-progressbar-hiding",
        "--disable-model-loading-ram-optimization",
        "--administrator",
        "--no-half",
        "--enable-console-prompts",
        "--hypernetwork-dir",
    ]
    removed_args_parser = [
        "--enable-cors-header",
        "--max-upload-size",
        "--extra-model-paths-config",
        "--output-directory",
        "--temp-directory",
        "--input-directory",
        "--disable-auto-launch",
        "--cache-classic",
        "--cache-lru",
        "--default-hashing-function",
        "--disable-cuda-malloc",
        "--dont-print-server",
        "--quick-test-for-ci",
        "--disable-server-log",
        "--debug-mode",
        "--is-windows-embedded-python",
        "--disable-server-info",
        "--disable-metadata",
        "--disable-all-custom-nodes",
        "--multi-user",
        "--log-stdout",
        "--preview-method",
        "--preview-size",
        "--disable-attention-upcast",
    ]
    removed_builtin = ["--controlnet-tracemalloc"]
    all_removed = removed_cmd_args + removed_args_parser + removed_builtin
    registered = [flag for flag in all_removed if flag in parser._option_string_actions]
    # Note: argparse default allow_abbrev=True lets "--no-half" match "--no-half-vae" prefix; check all others raise SystemExit.
    rejected = [flag for flag in all_removed if flag != "--no-half" and parses_cleanly(parser, [flag])[1]]
    checks["removed flags raise SystemExit on parse_args"] = (
        registered == []
        and rejected == []
        and not hasattr(parser.parse_args([]), "no_half")
        and not hasattr(parser.parse_args([]), "hypernetwork_dir")
        and not hasattr(cmd_args, "sd_default_config")
        and not hasattr(args_parser.args, "debug_mode")
        and not hasattr(args_parser.args, "is_windows_embedded_python")
    )

    # 2. Latent visualization fallback defaults without --preview-size / --preview-method
    checks["latent_visualization falls back cleanly without preview CLI flags"] = (
        latent_visualization.MAX_PREVIEW_RESOLUTION == 512
        and latent_visualization.get_previewer("cpu", None) is None
    )

    # 3. Kept flags and aliases (--gfpgan-dir -> gfpgan_models_path, --auto-launch -> autolaunch)
    kept_ns, kept_ok = parses_cleanly(
        parser,
        [
            "--disable-nan-check",
            "--lowram",
            "--textual-inversion-templates-dir", "/tmp/ti",
            "--no-download-sd-model",
            "--opt-split-attention",
        ],
    )
    gfpgan_alias_ns, gfpgan_ok = parses_cleanly(parser, ["--gfpgan-dir", "/tmp/custom_gfpgan"])
    autolaunch_alias_ns, autolaunch_ok = parses_cleanly(parser, ["--auto-launch"])
    help_text = parser.format_help()
    suppressed_flags = [
        "--no-half-vae",
        "--precision",
        "--upcast-sampling",
        "--xformers-flash-attention",
        "--use-cpu",
        "--device-id",
        "--medvram",
        "--medvram-sdxl",
        "--lowvram",
        "--disable-opt-split-attention",
        "--sub-quad-q-chunk-size",
        "--sub-quad-kv-chunk-size",
        "--sub-quad-chunk-threshold",
        "--always-normal-vram",
        "--cuda-stream",
        "--directml",
        "--disable-ipex-hijack",
        "--pin-shared-memory",
        "--nightly-builds",
    ]
    checks["kept flags remain active, aliases route cleanly, and migration flags are suppressed from --help"] = (
        kept_ok
        and kept_ns.disable_nan_check is True
        and kept_ns.lowram is True
        and kept_ns.no_download_sd_model is True
        and kept_ns.opt_split_attention is True
        and gfpgan_ok
        and gfpgan_alias_ns.gfpgan_models_path == os.path.abspath("/tmp/custom_gfpgan")
        and not hasattr(gfpgan_alias_ns, "gfpgan_dir")
        and autolaunch_ok
        and autolaunch_alias_ns.autolaunch is True
        and not hasattr(autolaunch_alias_ns, "auto_launch")
        and "--lowram" in help_text
        and "--opt-split-attention" in help_text
        and all(flag not in help_text for flag in suppressed_flags)
    )

    # 4. --verbose defaults to None and console_log_level / launch_utils respect it
    default_ns, _ = parses_cleanly(parser, [])
    verbose_default_ns, _ = parses_cleanly(parser, ["--verbose"])
    verbose_warn_ns, _ = parses_cleanly(parser, ["--verbose", "WARNING"])
    with mock.patch.dict(os.environ, {"SD_WEBUI_LOG_LEVEL": "error"}):
        lvl_from_env = bootstrap.console_log_level(default_ns)
        lvl_from_verbose = bootstrap.console_log_level(verbose_warn_ns)
        lvl_from_loglevel = bootstrap.console_log_level(types.SimpleNamespace(loglevel="critical", verbose="DEBUG"))
    with mock.patch.dict(os.environ, {"SD_WEBUI_LOG_LEVEL": ""}):
        lvl_verbose_default = bootstrap.console_log_level(verbose_default_ns)
        lvl_fallback_info = bootstrap.console_log_level(default_ns)

    launch_script_verbose = (
        "import sys, unittest.mock as m; "
        "sys.argv = ['launch.py', '--verbose']; "
        "from modules import logging_config; "
        "calls = []; "
        "m.patch.object(logging_config, 'setup_logging', lambda lvl: calls.append(lvl)).start(); "
        "import modules.launch_utils; "
        "print(calls[0])"
    )
    launch_script_none = launch_script_verbose.replace("'--verbose'", "'--skip-prepare-environment'")
    launch_v = subprocess.run([sys.executable, "-B", "-c", launch_script_verbose], cwd=ROOT, capture_output=True, text=True)
    launch_n = subprocess.run([sys.executable, "-B", "-c", launch_script_none], cwd=ROOT, capture_output=True, text=True)
    checks["--verbose defaults to None and sets log level in console_log_level and launch_utils"] = (
        default_ns.verbose is None
        and verbose_default_ns.verbose == "DEBUG"
        and verbose_warn_ns.verbose == "WARNING"
        and (lvl_from_env, lvl_from_verbose, lvl_from_loglevel, lvl_verbose_default, lvl_fallback_info)
        == ("ERROR", "WARNING", "CRITICAL", "DEBUG", "INFO")
        and launch_v.returncode == 0
        and launch_v.stdout.strip().splitlines()[-1:] == ["DEBUG"]
        and launch_n.returncode == 0
        and launch_n.stdout.strip().splitlines()[-1:] == ["None"]
    )

    # 5. ONEAPI_DEVICE_SELECTOR set by bootstrap.initialize()
    with tempfile.TemporaryDirectory() as oneapi_data:
        oneapi_script = (
            "import os, sys; "
            f"sys.path.insert(0, {ROOT!r}); "
            f"sys.argv = ['launch.py', '--always-cpu', '--skip-torch-cuda-test', '--data-dir', {oneapi_data!r}, '--oneapi-device-selector', 'level_zero:0']; "
            "from modules_forge import bootstrap; "
            "bootstrap.initialize(); "
            "print(os.environ.get('ONEAPI_DEVICE_SELECTOR'))"
        )
        oneapi_proc = subprocess.run(
            [sys.executable, "-I", "-B", "-c", oneapi_script],
            cwd=ROOT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            capture_output=True,
            text=True,
        )
    checks["bootstrap.initialize sets ONEAPI_DEVICE_SELECTOR when --oneapi-device-selector is passed"] = (
        oneapi_proc.returncode == 0
        and oneapi_proc.stdout.strip().splitlines()[-1:] == ["level_zero:0"]
    )

    # 6. All 6 new IGNORED migration warnings fire when passed and stay silent when omitted
    def run_translate(*flags):
        ns = parser.parse_args(list(flags))
        with warnings_logged() as records:
            argv = bootstrap.translate(ns, cpu=False)
        return argv, [r.getMessage() for r in records if r.levelno == logging.WARNING]

    default_argv, default_notes = run_translate()
    migration_cases = [
        (["--no-half-vae"], "--no-half-vae", "--vae-in-fp32"),
        (["--precision", "half"], "--precision", "--all-in-fp32"),
        (["--precision", "full"], "--precision", "--all-in-fp16"),
        (["--upcast-sampling"], "--upcast-sampling", "automatically"),
        (["--xformers-flash-attention"], "--xformers-flash-attention", "--use-flash-attention"),
        (["--use-cpu", "all"], "--use-cpu", "--always-cpu"),
        (["--device-id", "1"], "--device-id", "--cuda-device"),
    ]
    migration_ok = default_argv == [["--disable-xformers"]] and default_notes == []
    for cli_flags, expected_flag, expected_hint in migration_cases:
        argv, notes = run_translate(*cli_flags)
        if not (
            argv == default_argv
            and len(notes) == 1
            and f"{expected_flag} has no effect on the reforge_comfy backend and is ignored" in notes[0]
            and expected_hint in notes[0]
        ):
            migration_ok = False
    checks["6 new IGNORED migration flags warn when passed, stay silent by default, and disable_attention_upcast is gone"] = (
        migration_ok
        and all(name != "disable_attention_upcast" for name, _ in bootstrap.FLAGS)
        and run_translate("--dont-upcast-attention") == ([["--dont-upcast-attention"], ["--disable-xformers"]], [])
    )

    # 7. webui-macos-env.sh, shared_options enable_console_prompts, ScuNET & SwinIR
    with open(os.path.join(ROOT, "webui-macos-env.sh"), encoding="utf-8") as f:
        macos_env = f.read()
    scunet_mod = load_module("test_scunet_cli", "extensions-builtin", "ScuNET", "scripts", "scunet_model.py")
    swinir_mod = load_module("test_swinir_cli", "extensions-builtin", "SwinIR", "scripts", "swinir_model.py")

    captured_cmd_paths = []

    def fake_load_models(model_path, model_url=None, command_path=None, ext_filter=None, **kw):
        captured_cmd_paths.append((model_path, command_path))
        return []

    with mock.patch.object(modelloader, "load_models", side_effect=fake_load_models), \
            mock.patch.object(shared.cmd_opts, "scunet_models_path", "/tmp/scunet_cli", create=True), \
            mock.patch.object(shared.cmd_opts, "swinir_models_path", "/tmp/swinir_cli", create=True):
        scu_cli = scunet_mod.UpscalerScuNET(None)
        scu_explicit = scunet_mod.UpscalerScuNET("/tmp/scunet_explicit")
        swin_cli = swinir_mod.UpscalerSwinIR(None)
        swin_explicit = swinir_mod.UpscalerSwinIR("/tmp/swinir_explicit")

    checks["macos env, shared_options enable_console_prompts, and ScuNET/SwinIR cmd_opts paths work"] = (
        "--vae-in-fp32" in macos_env
        and "--upcast-sampling" not in macos_env
        and "--no-half-vae" not in macos_env
        and shared.opts.data_labels["enable_console_prompts"].default is False
        and not hasattr(shared.cmd_opts, "enable_console_prompts")
        and scu_cli.user_path == "/tmp/scunet_cli"
        and scu_explicit.user_path == "/tmp/scunet_explicit"
        and swin_cli.user_path == "/tmp/swinir_cli"
        and swin_explicit.user_path == "/tmp/swinir_explicit"
        and [cp for _, cp in captured_cmd_paths] == ["/tmp/scunet_cli", "/tmp/scunet_explicit", "/tmp/swinir_cli", "/tmp/swinir_explicit"]
    )

    # 8. modules/upscaler.py: self.half reads prefer_fp16_upscalers; unload_sd_during_upscale uses comfy.model_management
    with mock.patch.dict(shared.opts.data, {"prefer_fp16_upscalers": False}):
        half_false = upscaler.UpscalerLanczos().half
    with mock.patch.dict(shared.opts.data, {"prefer_fp16_upscalers": True}):
        half_true = upscaler.UpscalerLanczos().half

    events = []
    dummy_sd_model = types.SimpleNamespace(to=lambda dev: events.append(("sd_model.to", dev)))

    class RecordingUpscaler(upscaler.Upscaler):
        def load_model(self, path):
            pass

        def do_upscale(self, img, selected_model):
            events.append("do_upscale")
            return img

    rec_ups = RecordingUpscaler(False)
    img = Image.new("RGB", (8, 8))
    with mock.patch.object(sd_models.model_data, "sd_model", dummy_sd_model), \
            mock.patch.object(model_management, "unload_all_models", lambda: events.append("unload_all_models")), \
            mock.patch.object(forge_memory, "drop_unloaded_models", lambda: events.append("drop_unloaded_models")), \
            mock.patch.object(model_management, "soft_empty_cache", lambda: events.append("soft_empty_cache")):
        with mock.patch.dict(shared.opts.data, {"unload_sd_during_upscale": True}):
            rec_ups.upscale(img, 1)
        events_on = list(events)
        events.clear()
        with mock.patch.dict(shared.opts.data, {"unload_sd_during_upscale": False}):
            rec_ups.upscale(img, 1)
        events_off = list(events)

    checks["upscaler.half tracks prefer_fp16_upscalers and unload_sd_during_upscale uses comfy.model_management"] = (
        half_false is False
        and half_true is True
        and events_on == ["unload_all_models", "drop_unloaded_models", "soft_empty_cache", "do_upscale"]
        and events_off == ["do_upscale"]
    )

    failed = [name for name, ok in checks.items() if not ok]
    for name, ok in checks.items():
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
    return len(failed)


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        failed = run_checks()
    if failed:
        print("FAILED:", failed)
        return 1
    print("OK")
    return 0


def test_cli_flags_cleanup():
    proc = subprocess.run(
        [sys.executable, "-I", "-B", __file__],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0 and proc.stdout.strip().splitlines()[-1:] == ["OK"], proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
