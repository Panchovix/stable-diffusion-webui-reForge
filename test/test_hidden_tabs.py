import importlib
import os
import subprocess
import sys
import tempfile
from unittest import mock

import gradio as gr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_and_check_demo(quicksettings_list, hide_merger=False, precreate_text_settings=True):
    from modules import scripts, shared, ui_loadsave, ui_settings
    from modules_forge import family_controls, family_ui

    family_controls.reset()
    loadsave = ui_loadsave.UiLoadsave(shared.cmd_opts.ui_config_file)
    settings = ui_settings.UiSettings()
    settings.register_settings()

    dummy_scripts = type("DummyScripts", (), {"callback_names": [], "scripts": []})()
    with mock.patch.object(scripts, "scripts_txt2img", dummy_scripts), \
         mock.patch.object(scripts, "scripts_img2img", dummy_scripts), \
         mock.patch.object(scripts, "scripts_postproc", dummy_scripts), \
         mock.patch.dict(shared.opts.data, {
        "quicksettings_list": quicksettings_list,
        "hidden_tabs": ["Settings", "Checkpoint Merger"] if hide_merger else ["Settings"],
    }):
        dummy_component = gr.Label(visible=False)
        settings.create_ui(loadsave, dummy_component)

        with gr.Blocks(analytics_enabled=False) as demo:
            settings.add_quicksettings()
            if precreate_text_settings:
                settings.text_settings = gr.Textbox(
                    elem_id="settings_json", value=lambda: shared.opts.dumpjson(), visible=False
                )
                family_controls.model_parts(settings)

            # Intentionally skip settings.interface.render() to simulate "Settings" in hidden_tabs
            settings.add_functionality(demo)

            role_keys = [
                key for key in ("sd_text_encoder", "sd_vae")
                if key in settings.component_dict and getattr(settings.component_dict[key], "_id", None) in demo.blocks
            ]
            if role_keys:
                settings.text_settings.change(
                    fn=lambda: family_ui.role_choices(role_keys),
                    inputs=[],
                    outputs=[settings.component_dict[key] for key in role_keys],
                )
            if precreate_text_settings:
                settings.text_settings.change(
                    fn=family_controls.refresh,
                    inputs=family_controls.inputs(),
                    outputs=family_controls.outputs(),
                    show_progress=False,
                )
                demo.load(
                    fn=family_controls.refresh,
                    inputs=family_controls.inputs(),
                    outputs=family_controls.outputs(),
                )

    assert settings.submit._id not in demo.blocks, "settings.interface leaked into demo.blocks"
    cfg = demo.get_config_file()
    comp_ids = {c["id"] for c in cfg["components"]}
    missing = []
    for dep in cfg["dependencies"]:
        for cid in dep.get("inputs", []) + dep.get("outputs", []):
            if cid not in comp_ids:
                missing.append(cid)
    has_settings_json = any(
        c.get("props", {}).get("elem_id") == "settings_json" for c in cfg["components"]
    )
    family_controls.reset()
    return cfg, missing, has_settings_json


def run_checks():
    checks = {}

    _, missing_default, has_json_default = build_and_check_demo(["sd_model_checkpoint"])
    checks["hidden Settings with quicksettings compiles config with no missing dependency IDs and keeps #settings_json"] = (
        missing_default == [] and has_json_default
    )

    _, missing_empty, has_json_empty = build_and_check_demo([])
    checks["hidden Settings with empty quicksettings_list compiles config with no missing dependency IDs and keeps #settings_json"] = (
        missing_empty == [] and has_json_empty
    )

    _, missing_both, has_json_both = build_and_check_demo([], hide_merger=True)
    checks["hidden Settings and Checkpoint Merger compiles cleanly"] = (
        missing_both == [] and has_json_both
    )

    _, missing_fallback, has_json_fallback = build_and_check_demo([], precreate_text_settings=False)
    checks["add_functionality fallback creates #settings_json in demo when not precreated"] = (
        missing_fallback == [] and has_json_fallback
    )

    from modules import modelloader, scripts, shared, ui
    modelloader.load_upscalers()
    scripts.load_scripts()
    with mock.patch.dict(shared.opts.data, {
        "quicksettings_list": ["sd_model_checkpoint"],
        "hidden_tabs": ["Settings", "Checkpoint Merger"],
    }):
        real_demo = ui.create_ui()
    real_cfg = real_demo.get_config_file()
    real_ids = {c["id"] for c in real_cfg["components"]}
    real_missing = [
        cid for dep in real_cfg["dependencies"]
        for cid in dep.get("inputs", []) + dep.get("outputs", [])
        if cid not in real_ids
    ]
    real_has_json = any(
        c.get("props", {}).get("elem_id") == "settings_json" for c in real_cfg["components"]
    )
    real_has_rev = any(
        c.get("props", {}).get("elem_id") == "model_revision_token" for c in real_cfg["components"]
    )
    checks["real ui.create_ui() with hidden Settings and Checkpoint Merger compiles with missing == [] and #settings_json"] = (
        real_missing == [] and real_has_json and real_has_rev
    )

    from modules_forge import family_controls
    for hidden in (["Video", "Audio"], ["Audio"], ["Video"], ["txt2media", "Video", "Presets"], ["img2img", "Audio", "Extras"]):
        # a new build of the UI takes new scripts, as Reload UI
        scripts.load_scripts()
        with mock.patch.dict(shared.opts.data, {"hidden_tabs": hidden, "ui_tab_order": ["img2img", "Settings", "txt2img"]}):
            media_demo = ui.create_ui()
        media_cfg = media_demo.get_config_file()
        media_ids = {c["id"] for c in media_cfg["components"]}
        media_missing = [
            cid for dep in media_cfg["dependencies"]
            for cid in dep.get("inputs", []) + dep.get("outputs", [])
            if cid not in media_ids
        ]
        elems = {c.get("props", {}).get("elem_id") for c in media_cfg["components"]}
        refresh = [x for x in family_controls.inputs() + family_controls.outputs() if x._id not in media_demo.blocks]
        shown = [tab for tab in ("video", "audio") if f"tab_{tab}" in elems]
        tab_keys_ok = all((tab in family_controls.tabs) == (tab in shown) for tab in ("video", "audio"))
        checks[f"real ui.create_ui() with hidden {' and '.join(hidden)} compiles with missing == [], the family refresh has only rendered components"] = (
            media_missing == [] and refresh == [] and tab_keys_ok
            and all((f"tab_{tab}" not in elems and f"hidden_{tab}_components" in elems)
                    for tab, label in (("txt2img", "txt2media"), ("img2img", "img2img")) if label in hidden)
            and "reforge_tab_layout" in elems
            and shown == [x.lower() for x in ("Video", "Audio") if x not in hidden]
            and shared.tab_names[2:4] == ["Video", "Audio"]
        )

    failed = [name for name, ok in checks.items() if not ok]
    for name, ok in checks.items():
        print(f"{'ok' if ok else 'FAIL'}  {name}")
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


def test_hidden_tabs():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
