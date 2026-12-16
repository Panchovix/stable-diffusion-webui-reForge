"""Generic CPU test verifying unique UiLoadsave customscript/ keys across all built-in scripts."""

from __future__ import annotations

import collections
import contextlib
import importlib
import io
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# X/Y/Z plot intentionally pairs a Textbox and a Dropdown under the same axis label.
WHITELISTED_CUSTOMSCRIPT_DUPLICATES = {
    "customscript/xyz_grid.py/txt2img/X values/value": ("Textbox", "Dropdown"),
    "customscript/xyz_grid.py/txt2img/Y values/value": ("Textbox", "Dropdown"),
    "customscript/xyz_grid.py/txt2img/Z values/value": ("Textbox", "Dropdown"),
    "customscript/xyz_grid.py/img2img/X values/value": ("Textbox", "Dropdown"),
    "customscript/xyz_grid.py/img2img/Y values/value": ("Textbox", "Dropdown"),
    "customscript/xyz_grid.py/img2img/Z values/value": ("Textbox", "Dropdown"),
}


def run_checks() -> dict[str, bool]:
    import gradio as gr
    from modules import extensions, modelloader, scripts, ui, ui_loadsave
    from modules.ui_components import InputAccordionImpl

    checks: dict[str, bool] = {}

    extensions.list_extensions()
    modelloader.load_upscalers()
    scripts.load_scripts()

    value_types = (gr.Slider, gr.Radio, gr.Checkbox, gr.Textbox, gr.Number, gr.Dropdown, InputAccordionImpl)

    def _build_and_collect():
        seen = collections.defaultdict(list)
        comps = {}
        orig_add = ui_loadsave.UiLoadsave.add_component

        def _spy_add(self, path, x):
            src = getattr(x, "custom_script_source", None)
            if src is not None and not getattr(x, "do_not_save_to_config", False) and type(x) in value_types:
                key = f"customscript/{src}/{path}/value"
                seen[key].append((type(x).__name__, getattr(x, "label", None), getattr(x, "elem_id", None)))
                comps[key] = x
            orig_add(self, path, x)

        ui_loadsave.UiLoadsave.add_component = _spy_add
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                ui.create_ui()
        finally:
            ui_loadsave.UiLoadsave.add_component = orig_add
        return seen, comps

    seen_first, comps_first = _build_and_collect()
    # Second create_ui reads back the persisted ui-config.json written during the first pass.
    _, comps_second = _build_and_collect()

    unexpected_dups = {
        k: v for k, v in sorted(seen_first.items())
        if len(v) > 1 and tuple(item[0] for item in v) != WHITELISTED_CUSTOMSCRIPT_DUPLICATES.get(k)
    }
    if unexpected_dups:
        for k, v in unexpected_dups.items():
            print(f"DUPLICATE UI-CONFIG KEY: {k} -> {v}", file=sys.stderr)

    seen_sources = {k.split("/")[1] for k in seen_first}
    expected_sources = {
        "cfg_guidance.py",
        "classic_unet_tweaks.py",
        "postprocessing_sr_tools.py",
        "postprocessing_vision_tools.py",
    }
    checks["all built-in scripts and extensions register unique UiLoadsave customscript/ keys"] = (
        expected_sources <= seen_sources and not unexpected_dups
    )

    # Verify Extras SR and Vision controls keep distinct defaults & slider ranges after ui-config.json round-trip
    seedvr2_steps = comps_second.get("customscript/postprocessing_sr_tools.py/extras/SeedVR2 Steps/value")
    sdx4_steps = comps_second.get("customscript/postprocessing_sr_tools.py/extras/SD x4 Steps/value")
    sdx4_cfg = comps_second.get("customscript/postprocessing_sr_tools.py/extras/SD x4 CFG/value")
    sdx4_neg = comps_second.get("customscript/postprocessing_sr_tools.py/extras/SD x4 Negative prompt/value")
    pid_steps = comps_second.get("customscript/postprocessing_sr_tools.py/extras/PiD Steps/value")
    supir_steps = comps_second.get("customscript/postprocessing_sr_tools.py/extras/SUPIR Steps/value")
    supir_cfg = comps_second.get("customscript/postprocessing_sr_tools.py/extras/SUPIR CFG/value")
    supir_neg = comps_second.get("customscript/postprocessing_sr_tools.py/extras/SUPIR Negative prompt/value")
    birefnet_mode = comps_second.get("customscript/postprocessing_vision_tools.py/extras/BiRefNet Output mode/value")
    sam3_mode = comps_second.get("customscript/postprocessing_vision_tools.py/extras/SAM 3 Output mode/value")

    checks["Extras SR and Vision scripts preserve distinct defaults and slider bounds across ui-config.json round-trip"] = (
        seedvr2_steps is not None and (seedvr2_steps.value, seedvr2_steps.minimum, seedvr2_steps.maximum) == (1, 1, 4)
        and sdx4_steps is not None and (sdx4_steps.value, sdx4_steps.minimum, sdx4_steps.maximum) == (20, 1, 50)
        and sdx4_cfg is not None and sdx4_cfg.value == 7.0
        and sdx4_neg is not None and sdx4_neg.value == ""
        and pid_steps is not None and (pid_steps.value, pid_steps.minimum, pid_steps.maximum) == (4, 1, 16)
        and supir_steps is not None and (supir_steps.value, supir_steps.minimum, supir_steps.maximum) == (20, 5, 50)
        and supir_cfg is not None and supir_cfg.value == 5.0
        and supir_neg is not None and supir_neg.value == "lowres, blurry, ugly"
        and birefnet_mode is not None and birefnet_mode.value == "rgba"
        and sam3_mode is not None and sam3_mode.value == "cutout"
    )

    return checks


def main() -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as td:
        sys.argv = [
            os.path.join(ROOT, "launch.py"),
            "--always-cpu",
            "--skip-prepare-environment",
            "--data-dir",
            td,
            "--no-download-sd-model",
            "--disable-extra-extensions",
        ]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_checks()

    for name, ok in checks.items():
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_ui_config_unique_keys():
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
