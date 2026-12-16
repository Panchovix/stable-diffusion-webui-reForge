import importlib
import importlib.util
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_kohya_module():
    path = os.path.join(ROOT, "extensions-builtin", "sd_forge_classic_unet_tweaks", "scripts", "classic_unet_tweaks.py")
    spec = importlib.util.spec_from_file_location("classic_unet_tweaks", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def kohya_infotext_checks():
    import gradio as gr
    from modules import infotext_utils

    mod = load_kohya_module()
    script = mod.ClassicUnetTweaksForForge()
    with gr.Blocks():
        all_components = script.ui()
    components = all_components[15:23]

    infotext = (
        "masterpiece, best quality\n"
        "Steps: 20, Sampler: Euler a, CFG scale: 7, Seed: 12345, Size: 1024x1024, "
        "kohya_hrfix_enabled: True, "
        "kohya_hrfix_block_number: 4, "
        "kohya_hrfix_downscale_factor: 1.75, "
        "kohya_hrfix_start_percent: 0.1, "
        "kohya_hrfix_end_percent: 0.45, "
        "kohya_hrfix_downscale_after_skip: False, "
        "kohya_hrfix_downscale_method: bilinear, "
        "kohya_hrfix_upscale_method: bislerp"
    )
    params = infotext_utils.parse_generation_parameters(infotext, skip_fields=[])

    restored = {}
    for output, key in script.kohya_infotext_fields:
        raw_val = key(params) if callable(key) else params.get(key)
        valtype = type(output.value)
        if valtype == bool and raw_val == "False":
            val = False
        elif valtype == int:
            val = int(float(raw_val))
        else:
            val = valtype(raw_val)
        label = output.label
        restored[label] = val

    checks = {}
    checks["infotext_fields covers all 8 UI controls and restores all 8 kohya_hrfix_* types and values"] = (
        len(script.kohya_infotext_fields) == len(components) == 8
        and [comp for comp, _ in script.kohya_infotext_fields] == list(components)
        and restored == {
            "Enable Kohya HRFix": True,
            "Block Number": 4,
            "Downscale Factor": 1.75,
            "Start Percent": 0.1,
            "End Percent": 0.45,
            "Downscale After Skip": False,
            "Downscale Method": "bilinear",
            "Upscale Method": "bislerp",
        }
    )

    missing_params = infotext_utils.parse_generation_parameters(
        "prompt\nSteps: 20, Sampler: Euler a, CFG scale: 7, Seed: 1, Size: 512x512",
        skip_fields=[],
    )
    enabled_key = script.kohya_infotext_fields[0][1]
    checks["enabled infotext lambda returns False when kohya_hrfix_enabled is absent"] = (
        enabled_key(missing_params) is False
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
        checks = kohya_infotext_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_kohya_infotext():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
