import contextlib
import importlib
import io
import os
import subprocess
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CN_ROOT = os.path.join(ROOT, "extensions-builtin", "sd_forge_controlnet")
for p in (ROOT, CN_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)


def _block_fns(demo):
    fns = getattr(demo, "fns", [])
    return list(fns.values()) if isinstance(fns, dict) else list(fns)


def run_checks():
    import gradio as gr
    from modules import scripts
    from modules_forge.shared import supported_preprocessors
    from modules_forge.supported_preprocessor import Preprocessor
    from lib_controlnet import external_code, infotext as cn_infotext
    from lib_controlnet.enums import (
        ControlNetUnionControlType as UnionType,
        HiResFixOption,
    )

    ControlMode = external_code.ControlMode
    ResizeMode = external_code.ResizeMode
    ControlNetUnit = external_code.ControlNetUnit

    # 1. control_mode_from_value: enum names, UI values, legacy aliases, ints, fallback warnings, TypeError
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert external_code.control_mode_from_value("ControlMode.BALANCED") is ControlMode.BALANCED
        assert external_code.control_mode_from_value("ControlMode.PROMPT") is ControlMode.PROMPT
        assert external_code.control_mode_from_value("ControlMode.CONTROL") is ControlMode.CONTROL

        assert external_code.control_mode_from_value("Balanced") is ControlMode.BALANCED
        assert external_code.control_mode_from_value("Prefer Prompt") is ControlMode.PROMPT
        assert external_code.control_mode_from_value("Prefer ControlNet") is ControlMode.CONTROL

        assert external_code.control_mode_from_value("My prompt is more important") is ControlMode.PROMPT
        assert external_code.control_mode_from_value("ControlNet is more important") is ControlMode.CONTROL

        assert external_code.control_mode_from_value(0) is ControlMode.BALANCED
        assert external_code.control_mode_from_value(1) is ControlMode.PROMPT
        assert external_code.control_mode_from_value(2) is ControlMode.CONTROL

        assert external_code.control_mode_from_value(ControlMode.BALANCED) is ControlMode.BALANCED
        assert external_code.control_mode_from_value(ControlMode.PROMPT) is ControlMode.PROMPT
        assert external_code.control_mode_from_value(ControlMode.CONTROL) is ControlMode.CONTROL
    assert out.getvalue() == "", f"Unexpected stdout on valid control_mode inputs: {out.getvalue()!r}"

    for bad in ("ControlMode.INVALID", "totally invalid"):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert external_code.control_mode_from_value(bad) is ControlMode.BALANCED
        assert "Unrecognized ControlMode string value" in buf.getvalue(), (bad, buf.getvalue())

    for bad_type in (1.5, None, ["Balanced"]):
        raised = False
        try:
            external_code.control_mode_from_value(bad_type)
        except TypeError:
            raised = True
        assert raised, f"Expected TypeError for {bad_type!r}"

    # 2. serialize_unit -> parse_unit round-trip and UI-label parsing
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        for mode in (ControlMode.BALANCED, ControlMode.PROMPT, ControlMode.CONTROL):
            unit = ControlNetUnit(
                enabled=True,
                module="canny",
                model="m [1]",
                weight=1.0,
                resize_mode=ResizeMode.OUTER_FIT,
                control_mode=mode,
                hr_option=HiResFixOption.HIGH_RES_ONLY,
                union_control_type=UnionType.HARD_EDGE,
            )
            serialized = cn_infotext.serialize_unit(unit)
            parsed = cn_infotext.parse_unit(serialized)
            assert parsed.control_mode is mode
            assert parsed.resize_mode is ResizeMode.OUTER_FIT
            assert parsed.hr_option is HiResFixOption.HIGH_RES_ONLY
            assert parsed.union_control_type is UnionType.HARD_EDGE

        ui_preset_text = (
            "Module: canny, Model: m [1], Weight: 1.0, Resize Mode: Crop and Resize, "
            "Guidance Start: 0.0, Guidance End: 1.0, Pixel Perfect: False, "
            "Control Mode: Prefer Prompt, Hr Option: Low res only"
        )
        parsed_ui = cn_infotext.parse_unit(ui_preset_text)
        assert parsed_ui.resize_mode is ResizeMode.INNER_FIT
        assert parsed_ui.control_mode is ControlMode.PROMPT
        assert parsed_ui.hr_option is HiResFixOption.LOW_RES_ONLY
        assert parsed_ui.union_control_type is UnionType.UNKNOWN
    assert out.getvalue() == "", f"Unexpected stdout on parse_unit: {out.getvalue()!r}"

    # 3. Infotext.on_infotext_pasted emits UI strings and ControlNetUnit.from_dict restores Enums
    pasted = {
        "ControlNet 0": cn_infotext.serialize_unit(
            ControlNetUnit(
                enabled=True,
                module="canny",
                model="m [1]",
                resize_mode=ResizeMode.OUTER_FIT,
                control_mode=ControlMode.PROMPT,
                hr_option=HiResFixOption.HIGH_RES_ONLY,
                union_control_type=UnionType.HARD_EDGE,
            )
        ),
        "ControlNet 1": cn_infotext.serialize_unit(
            ControlNetUnit(
                enabled=True,
                module="canny",
                model="m [1]",
            )
        ),
    }
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cn_infotext.Infotext.on_infotext_pasted("", pasted)
        assert pasted["ControlNet 0 control_mode"] == "Prefer Prompt"
        assert pasted["ControlNet 0 resize_mode"] == "Resize and Fill"
        assert pasted["ControlNet 0 hr_option"] == "High res only"
        assert pasted["ControlNet 0 union_control_type"] == "Hard Edge"

        assert pasted["ControlNet 1 control_mode"] == "Balanced"
        assert pasted["ControlNet 1 resize_mode"] == "Crop and Resize"
        assert pasted["ControlNet 1 hr_option"] == "Both"
        assert pasted["ControlNet 1 union_control_type"] == "Unknown"

        restored_0 = ControlNetUnit.from_dict({
            field: pasted[f"ControlNet 0 {field}"]
            for field in ControlNetUnit.infotext_fields()
        })
        assert restored_0.control_mode is ControlMode.PROMPT
        assert restored_0.resize_mode is ResizeMode.OUTER_FIT
        assert restored_0.hr_option is HiResFixOption.HIGH_RES_ONLY
        assert restored_0.union_control_type is UnionType.HARD_EDGE

        restored_1 = ControlNetUnit.from_dict({
            field: pasted[f"ControlNet 1 {field}"]
            for field in ControlNetUnit.infotext_fields()
        })
        assert restored_1.control_mode is ControlMode.BALANCED
        assert restored_1.resize_mode is ResizeMode.INNER_FIT
        assert restored_1.hr_option is HiResFixOption.BOTH
        assert restored_1.union_control_type is UnionType.UNKNOWN
    assert out.getvalue() == "", f"Unexpected stdout on infotext paste round-trip: {out.getvalue()!r}"

    # 4. ControlNetPresetUI apply_preset / init_with_ui_states / update_reset_button
    orig_basedir = scripts.current_basedir
    orig_presets = None
    cn_preset = None
    added_canny = False
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            scripts.current_basedir = tmpdir
            if "canny" not in supported_preprocessors:
                class _DummyCannyPreprocessor(Preprocessor):
                    def __init__(self):
                        super().__init__()
                        self.name = "canny"
                        self.tags = ["Canny"]

                supported_preprocessors["canny"] = _DummyCannyPreprocessor()
                added_canny = True

            importlib.import_module("modules.gradio_extensions")
            cn_preset = importlib.import_module("lib_controlnet.controlnet_ui.preset")
            assert cn_preset.ControlNetPresetUI.preset_directory == os.path.join(tmpdir, "presets")
            orig_presets = cn_preset.ControlNetPresetUI.presets.copy()

            preset_name = "_test_enum_preset"
            cn_preset.ControlNetPresetUI.presets[preset_name] = (
                "Module: canny, Model: m [1], Weight: 1.0, Resize Mode: ResizeMode.OUTER_FIT, "
                "Guidance Start: 0.0, Guidance End: 1.0, Pixel Perfect: False, "
                "Control Mode: ControlMode.PROMPT, Hr Option: HiResFixOption.LOW_RES_ONLY"
            )

            with gr.Blocks() as demo:
                preset_ui = cn_preset.ControlNetPresetUI("test_cn")
                control_type = gr.Radio(choices=["All", "Canny"], value="All")
                ui_comps = [gr.State(None) for _ in ControlNetUnit.infotext_fields()]
                uigroup = types.SimpleNamespace(
                    prevent_next_n_module_update=0,
                    prevent_next_n_slider_value_update=0,
                )
                preset_ui.register_callbacks(uigroup, control_type, *ui_comps)

            fns = _block_fns(demo)
            apply_preset = next(bf.fn for bf in fns if getattr(bf.fn, "__name__", "") == "apply_preset")
            update_reset_button = next(bf.fn for bf in fns if getattr(bf.fn, "__name__", "") == "update_reset_button")

            fields = list(ControlNetUnit.infotext_fields())
            idx = {name: i for i, name in enumerate(fields)}
            default_unit = ControlNetUnit()
            initial_ui_states = [
                "None",
                default_unit.model,
                default_unit.weight,
                default_unit.resize_mode.value,
                default_unit.processor_res,
                default_unit.threshold_a,
                default_unit.threshold_b,
                default_unit.guidance_start,
                default_unit.guidance_end,
                default_unit.pixel_perfect,
                default_unit.control_mode.value,
                default_unit.hr_option.value,
                default_unit.union_control_type.value,
            ]

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                res = apply_preset(preset_name, "All", *initial_ui_states)
            assert out.getvalue() == "", f"Unexpected stdout on apply_preset: {out.getvalue()!r}"

            delete_upd, control_type_upd, *field_upds = res
            assert delete_upd["visible"] is True
            assert control_type_upd["value"] == "Canny"
            assert field_upds[idx["control_mode"]]["value"] == "Prefer Prompt"
            assert field_upds[idx["resize_mode"]]["value"] == "Resize and Fill"
            assert field_upds[idx["hr_option"]]["value"] == "Low res only"
            assert field_upds[idx["union_control_type"]]["value"] == "Unknown"

            applied_ui_states = [
                field_upds[i]["value"]
                for i in range(len(fields))
            ]
            # Verify hidden -1 params and empty union_control_type string work cleanly and skip redundant updates
            applied_ui_states[idx["processor_res"]] = 512
            applied_ui_states[idx["threshold_a"]] = 100
            applied_ui_states[idx["threshold_b"]] = 200
            applied_ui_states[idx["union_control_type"]] = ""

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                same_res = apply_preset(preset_name, "Canny", *applied_ui_states)
                reset_upd = update_reset_button(preset_name, *applied_ui_states)
            assert out.getvalue() == "", f"Unexpected stdout on preset comparison: {out.getvalue()!r}"
            assert same_res[0]["visible"] is False
            assert all(u == gr.skip() for u in same_res[1:])
            assert reset_upd["visible"] is False

            # Changing UI control_mode triggers reset button visibility cleanly
            modified_states = list(applied_ui_states)
            modified_states[idx["control_mode"]] = "Prefer ControlNet"
            diff_reset_upd = update_reset_button(preset_name, *modified_states)
            assert diff_reset_upd["visible"] is True
    finally:
        scripts.current_basedir = orig_basedir
        if cn_preset is not None and orig_presets is not None:
            cn_preset.ControlNetPresetUI.presets = orig_presets
        if added_canny:
            supported_preprocessors.pop("canny", None)

    print("test_controlnet_enum_parsing: ALL PASSED")


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data]
        from modules_forge import bootstrap

        bootstrap.initialize()
        from modules import shared_init

        shared_init.initialize()
        importlib.import_module("modules.processing")
        run_checks()
    return 0


def test_controlnet_enum_parsing():
    proc = subprocess.run(
        [sys.executable, "-I", "-B", __file__],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
