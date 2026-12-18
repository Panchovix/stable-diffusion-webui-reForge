import contextlib
import importlib
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_random_res_module():
    path = os.path.join(ROOT, "extensions-builtin", "sd_webui_random_resolutions", "scripts", "random_res_script.py")
    spec = importlib.util.spec_from_file_location("random_res_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def random_res_checks(tmpdir):
    import gradio as gr
    from modules import scripts

    mod = load_random_res_module()
    checks = {}

    checks["parse_resolutions_text parses semicolon/newline and comma/x separators and ignores trailing delimiters"] = (
        mod.parse_resolutions_text("768,1280;512,512;") == [(768, 1280), (512, 512)]
        and mod.parse_resolutions_text("1024x1024\n832 x 1216") == [(1024, 1024), (832, 1216)]
        and mod.parse_resolutions_text("") == []
    )

    invalid_raised = []
    for bad in ("1024", "0,512", "-512,512", "abc,512"):
        try:
            mod.parse_resolutions_text(bad)
            invalid_raised.append(False)
        except ValueError:
            invalid_raised.append(True)
    checks["parse_resolutions_text rejects malformed or non-positive resolution entries"] = all(invalid_raised)

    from modules import paths

    data_root = os.path.join(tmpdir, "data_root")
    script_root = os.path.join(tmpdir, "script_root")
    os.makedirs(data_root, exist_ok=True)
    os.makedirs(script_root, exist_ok=True)

    with mock.patch.object(paths, "data_path", data_root), mock.patch.object(scripts, "basedir", lambda: script_root):
        script = mod.Script()
        with gr.Blocks():
            controls = script.ui(is_img2img=False)

    checks["__init__ stores config under paths.data_path without writing eagerly to script_path or data_path"] = (
        script.config_dir == os.path.join(data_root, "random_res_config")
        and not os.path.exists(os.path.join(script_root, "random_res_config"))
        and not os.path.exists(os.path.join(data_root, "random_res_config"))
    )

    # Read-only legacy fallback from script_path when data_path has no saved config yet
    legacy_dir = os.path.join(script_root, "random_res_config")
    os.makedirs(legacy_dir, exist_ok=True)
    with open(os.path.join(legacy_dir, "sdxl_resolutions.json"), "w", encoding="utf-8") as f:
        f.write("[[896, 1152]]")
    with mock.patch.object(paths, "data_path", data_root), mock.patch.object(scripts, "basedir", lambda: script_root):
        script_legacy = mod.Script()
        checks["legacy script_path config is read-only fallback when data_path has no file yet"] = (
            script_legacy.sdxl_resolutions == [[896, 1152]]
            and not os.path.exists(os.path.join(data_root, "random_res_config"))
        )
        script_legacy.save_resolutions(True, [(1024, 1024)])
        checks["save_resolutions writes lazily to paths.data_path and leaves script_path untouched"] = (
            os.path.exists(os.path.join(data_root, "random_res_config", "sdxl_resolutions.json"))
            and open(os.path.join(legacy_dir, "sdxl_resolutions.json"), "r", encoding="utf-8").read() == "[[896, 1152]]"
        )

    is_enabled, model_type, current_resolutions, weight_mode, min_dim, max_dim = controls
    checks["ui defaults use min_dim=512, max_dim=1536 and pre-populate current_resolutions"] = (
        min_dim.value == 512
        and max_dim.value == 1536
        and current_resolutions.value == ";".join(f"{w},{h}" for w, h in script.sdxl_resolutions)
    )

    preserved = script.on_enable_change(True, "SDXL", "768,1280")
    populated = script.on_enable_change(True, "SD 1.5", "   ")
    checks["on_enable_change preserves non-empty custom text and populates defaults only when empty"] = (
        isinstance(preserved, dict)
        and preserved.get("value") is None
        and populated == ";".join(f"{w},{h}" for w, h in script.sd15_resolutions)
    )

    def make_p(sd_model):
        return types.SimpleNamespace(
            sd_model=sd_model,
            seeds=[1234],
            subseeds=[0],
            subseed_strength=0.0,
            seed_resize_from_h=0,
            seed_resize_from_w=0,
            width=512,
            height=512,
            enable_hr=False,
            rng=None,
        )

    p_custom = make_p(types.SimpleNamespace(is_sdxl=True))
    out_custom = io.StringIO()
    with contextlib.redirect_stdout(out_custom):
        script.before_process_batch(p_custom, True, "SDXL", "640,640;1536,1024;", "Equal Weights", 832, 1216)
    checks["before_process_batch respects custom resolutions outside [832, 1216] with warning instead of silent default fallback"] = (
        (p_custom.width, p_custom.height) in [(640, 640), (1536, 1024)]
        and "Warning:" in out_custom.getvalue()
    )

    sd15_text = ";".join(f"{w},{h}" for w, h in script.default_sd15_res)
    sd15_kept = [
        (w, h)
        for w, h in mod.parse_resolutions_text(sd15_text)
        if min_dim.value <= min(w, h) and max(w, h) <= max_dim.value
    ]
    p_sd15 = make_p(types.SimpleNamespace(is_sdxl=False))
    with contextlib.redirect_stdout(io.StringIO()):
        script.before_process_batch(p_sd15, True, "SD 1.5", sd15_text, "Equal Weights", min_dim.value, max_dim.value)
    checks["SD 1.5 defaults stay intact under default [512, 1536] bounds"] = (
        sd15_kept == script.default_sd15_res
        and (p_sd15.width, p_sd15.height) in script.default_sd15_res
    )

    p_native = make_p(types.SimpleNamespace())
    with contextlib.redirect_stdout(io.StringIO()):
        script.before_process_batch(p_native, True, "SD 1.5", "", "Equal Weights", 512, 1536)
    checks["before_process_batch handles native models lacking is_sdxl without crashing"] = (
        (p_native.width, p_native.height) in script.default_sd15_res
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
        checks = random_res_checks(data)
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_random_resolutions():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
