"""Tests for quicksettings_show_presets_bar toggle (True/False) and preset UI wiring."""
import importlib
import importlib.util
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

import gradio as gr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _missing_ids(blocks):
    cfg = blocks.get_config_file()
    comp_ids = {c["id"] for c in cfg["components"]}
    missing = [
        cid for dep in cfg["dependencies"]
        for cid in dep.get("inputs", []) + dep.get("outputs", [])
        if cid not in comp_ids
    ]
    return cfg, missing


def _layout_ids(node):
    yield node["id"]
    for child in node.get("children", []):
        yield from _layout_ids(child)


def _find_layout_node(node, target_id):
    if node.get("id") == target_id:
        return node
    for child in node.get("children", []):
        found = _find_layout_node(child, target_id)
        if found is not None:
            return found
    return None


def _load_presets_editor_module():
    pe_path = os.path.join(ROOT, "extensions-builtin", "reforge_presets_editor", "scripts", "presets_editor.py")
    pe_spec = importlib.util.spec_from_file_location("test_bar_toggle_presets_editor", pe_path)
    mod = importlib.util.module_from_spec(pe_spec)
    pe_spec.loader.exec_module(mod)
    return mod


def run_checks():
    from modules import extensions, modelloader, scripts, shared, ui, ui_loadsave, ui_settings
    from modules_forge import family_controls, user_presets

    checks = {}

    # 1. Option registration, default, section, reload hint, and component type
    opt_info = shared.opts.data_labels.get("quicksettings_show_presets_bar")
    with gr.Blocks(analytics_enabled=False):
        opt_comp = ui_settings.create_setting_component("quicksettings_show_presets_bar")
    checks["quicksettings_show_presets_bar option defaults to True in User interface section and requires Reload UI"] = (
        opt_info is not None
        and opt_info.default is True
        and shared.opts.quicksettings_show_presets_bar is True
        and opt_info.section == ("ui", "User interface")
        and "requires Reload UI" in (opt_info.comment_after or "")
        and isinstance(opt_comp, gr.Checkbox)
        and opt_comp.value is True
        and opt_comp.elem_id == "setting_quicksettings_show_presets_bar"
    )

    # 2. Direct UiSettings.add_quicksettings() behavior for True vs False (including empty quicksettings_list + accordion)
    def _build_quicksettings_only(show_bar, qs_list, accordion="Off"):
        user_presets.reset()
        ls = ui_loadsave.UiLoadsave(shared.cmd_opts.ui_config_file)
        s = ui_settings.UiSettings()
        dummy_scripts = type("DummyScripts", (), {"callback_names": [], "scripts": []})()
        with mock.patch.object(scripts, "scripts_txt2img", dummy_scripts), \
             mock.patch.object(scripts, "scripts_img2img", dummy_scripts), \
             mock.patch.object(scripts, "scripts_postproc", dummy_scripts), \
             mock.patch.dict(shared.opts.data, {
                 "quicksettings_show_presets_bar": show_bar,
                 "quicksettings_list": qs_list,
                 "quicksettings_accordion": accordion,
             }):
            s.create_ui(ls, gr.Label(visible=False))
            with gr.Blocks(analytics_enabled=False) as demo:
                s.add_quicksettings()
        cfg, missing = _missing_ids(demo)
        elems = {c.get("props", {}).get("elem_id") for c in cfg["components"]}
        return demo, cfg, missing, elems, user_presets.quickbar

    demo_qs_on, _cfg_on, miss_on, elems_on, qb_on = _build_quicksettings_only(True, ["sd_model_checkpoint"])
    demo_qs_off, _cfg_off, miss_off, elems_off, qb_off = _build_quicksettings_only(False, ["sd_model_checkpoint"])
    _demo_empty, _cfg_empty, miss_empty, elems_empty, qb_empty = _build_quicksettings_only(False, [], accordion="Opened")
    checks["add_quicksettings renders preset bar when True and omits it cleanly when False"] = (
        miss_on == [] and miss_off == [] and miss_empty == []
        and {"reforge_presets_bar", "reforge_preset_select", "reforge_preset_edit_btn", "setting_sd_model_checkpoint"} <= elems_on
        and qb_on is not None and qb_on.dropdown._id in demo_qs_on.blocks
        and "reforge_presets_bar" not in elems_off
        and "reforge_preset_select" not in elems_off
        and "reforge_preset_edit_btn" not in elems_off
        and "setting_sd_model_checkpoint" in elems_off
        and qb_off is None
        and "reforge_presets_bar" not in elems_empty
        and "quicksettings" in elems_empty
        and "quicksettings_panel" in elems_empty
        and qb_empty is None
    )

    # 3. Full ui.create_ui() with quicksettings_show_presets_bar=True (default)
    modelloader.load_upscalers()
    extensions.list_extensions()
    scripts.load_scripts()
    with mock.patch.dict(shared.opts.data, {
        "quicksettings_show_presets_bar": True,
        "quicksettings_list": ["sd_model_checkpoint", "sd_vae"],
        "hidden_tabs": [],
    }):
        demo_on = ui.create_ui()
    cfg_on, missing_on = _missing_ids(demo_on)
    elems_full_on = {c.get("props", {}).get("elem_id") for c in cfg_on["components"]}
    qb_full_on = user_presets.quickbar
    checks["full ui.create_ui() with quicksettings_show_presets_bar=True keeps quick preset bar and zero missing IDs"] = (
        missing_on == []
        and {"reforge_presets_bar", "reforge_preset_select", "reforge_preset_edit_btn", "reforge_preset_inline_editor", "tab_presets"} <= elems_full_on
        and qb_full_on is not None
        and qb_full_on.dropdown is not None
        and qb_full_on.edit_btn is not None
    )

    # 4. Full ui.create_ui() with quicksettings_show_presets_bar=False
    user_presets.upsert_preset("HiddenBarPreset", {"steps": 33, "cfg_scale": 5.5, "width": 832, "height": 1216})
    scripts.load_scripts()
    with mock.patch.dict(shared.opts.data, {
        "quicksettings_show_presets_bar": False,
        "quicksettings_list": ["sd_model_checkpoint", "sd_vae"],
        "hidden_tabs": [],
    }):
        demo_off = ui.create_ui()
    cfg_off, missing_off = _missing_ids(demo_off)
    elems_full_off = {c.get("props", {}).get("elem_id") for c in cfg_off["components"]}
    qb_off = user_presets.quickbar
    ed_off = user_presets.editor
    qs_comp = next(c for c in demo_off.blocks.values() if getattr(c, "elem_id", None) == "quicksettings")
    qs_node = _find_layout_node(cfg_off["layout"], qs_comp._id)
    qs_child_elems = {
        getattr(demo_off.blocks[cid], "elem_id", None)
        for cid in _layout_ids(qs_node)
        if cid in demo_off.blocks
    }
    checks["full ui.create_ui() with quicksettings_show_presets_bar=False removes preset bar from Quicksettings while preserving Settings editor and Presets tab"] = (
        missing_off == []
        and "reforge_presets_bar" not in elems_full_off
        and "reforge_preset_select" not in elems_full_off
        and "reforge_preset_edit_btn" not in elems_full_off
        and "reforge_presets_bar" not in qs_child_elems
        and "setting_sd_model_checkpoint" in qs_child_elems
        and "setting_sd_vae" in qs_child_elems
        and "reforge_preset_inline_editor" in elems_full_off
        and "reforge_preset_inline_select" in elems_full_off
        and "tab_presets" in elems_full_off
        and "presets_editor_select" in elems_full_off
        and qb_off is not None
        and qb_off.row is None
        and qb_off.dropdown is None
        and qb_off.edit_btn is None
        and ed_off is not None
    )

    # 5. Execute wired callbacks on demo_off (Settings > Presets inline editor, Presets Manager tab, quick save, demo.load)
    deps_off = cfg_off["dependencies"]

    def _deps_for(comp, event=None):
        out = []
        for d in deps_off:
            for t in d.get("targets", []):
                if t[0] == comp._id and (event is None or t[1] == event):
                    out.append(d)
                    break
        return out

    # 5a. Boot demo.load hook syncs inline_select and editor.select cleanly without quick dropdown
    load_deps = [
        d for d in deps_off
        if any(len(t) >= 2 and t[1] == "load" for t in d.get("targets", []))
        and qb_off.inline_select._id in d.get("outputs", [])
        and ed_off.select._id in d.get("outputs", [])
    ]
    assert len(load_deps) == 1, f"expected 1 boot load dependency syncing presets, got {len(load_deps)}"
    inline_load_idx = load_deps[0]["outputs"].index(qb_off.inline_select._id)
    ed_load_idx = load_deps[0]["outputs"].index(ed_off.select._id)
    shared.opts.set("reForge_preset", "HiddenBarPreset", run_callbacks=False)
    load_res_named = demo_off.fns[load_deps[0]["id"]].fn()
    shared.opts.set("reForge_preset", user_presets.NONE_CHOICE, run_callbacks=False)
    load_res_none = demo_off.fns[load_deps[0]["id"]].fn()
    checks["boot demo.load syncs inline_select and editor.select cleanly when quickbar is hidden"] = (
        load_res_named[inline_load_idx]["value"] == "HiddenBarPreset"
        and load_res_named[ed_load_idx]["value"] == "HiddenBarPreset"
        and load_res_none[inline_load_idx]["value"] == "None"
        and load_res_none[ed_load_idx]["value"] == "None"
    )

    # 5b. Settings > Presets inline editor handlers (load_draft, save, save & apply, apply, quick save, refresh, delete, starters, clear, schedule)
    inline_select_deps = _deps_for(qb_off.inline_select, "change")
    inline_apply_s1 = _deps_for(qb_off.apply_btn, "click")
    inline_apply_s2 = [d for d in deps_off if inline_apply_s1 and d.get("trigger_after") == inline_apply_s1[0]["id"]]
    inline_apply_s3 = [d for d in deps_off if inline_apply_s2 and d.get("trigger_after") == inline_apply_s2[0]["id"]]
    inline_save_deps = _deps_for(qb_off.inline_save_btn, "click")
    inline_save_apply_deps = _deps_for(qb_off.inline_save_apply_btn, "click")
    inline_del_deps = _deps_for(qb_off.inline_delete_btn, "click")
    inline_starters_deps = _deps_for(qb_off.inline_starters_btn, "click")
    inline_quick_save_deps = _deps_for(qb_off.save_btn, "click")
    inline_refresh_deps = _deps_for(qb_off.refresh_btn, "click")
    inline_clear_prompts_deps = _deps_for(qb_off.inline_clear_prompts_btn, "click")
    inline_cfg_deps = _deps_for(qb_off.inline_cfg, "change")
    inline_ckpt_deps = _deps_for(qb_off.inline_checkpoint, "input")

    assert all(len(x) == 1 for x in (
        inline_select_deps, inline_apply_s1, inline_apply_s2, inline_apply_s3,
        inline_save_deps, inline_save_apply_deps, inline_del_deps, inline_starters_deps,
        inline_quick_save_deps, inline_refresh_deps, inline_clear_prompts_deps,
        inline_cfg_deps, inline_ckpt_deps,
    ))

    draft_loaded = demo_off.fns[inline_select_deps[0]["id"]].fn("HiddenBarPreset")
    form_args = [
        "InlineNoBarSaved", "", "", "", "Euler", "Simple", "27", "4.0", "", "", "960", "960", "",
        "Unchanged", "", "", "", "", "masterpiece", "blurry",
    ]
    res_inline_save = demo_off.fns[inline_save_deps[0]["id"]].fn("None", None, *form_args)
    saved_inline = user_presets.get_preset("InlineNoBarSaved")

    with mock.patch.dict(shared.opts.data, {
        "sd_model_checkpoint": "ui_ckpt.safetensors",
        "sd_text_encoder": "Automatic",
        "sd_vae": "Automatic",
        "reForge_preset": "None",
        "preset_quick_save_sync_tabs": True,
    }):
        res_ia1 = demo_off.fns[inline_apply_s1[0]["id"]].fn("InlineNoBarSaved")
        res_ia3 = demo_off.fns[inline_apply_s3[0]["id"]].fn(
            "InlineNoBarSaved", *([""] * (len(inline_apply_s3[0]["inputs"]) - 1))
        )
        active_after_inline_apply = shared.opts.reForge_preset
        n_cap = len(inline_quick_save_deps[0]["inputs"]) - 3
        res_qs = demo_off.fns[inline_quick_save_deps[0]["id"]].fn("QuickSaveNoBar", "None", "txt2img", *([None] * n_cap))
        res_ref = demo_off.fns[inline_refresh_deps[0]["id"]].fn("QuickSaveNoBar")
        res_starters = demo_off.fns[inline_starters_deps[0]["id"]].fn()
        res_del = demo_off.fns[inline_del_deps[0]["id"]].fn("InlineNoBarSaved", "InlineNoBarSaved")

    checks["Settings > Presets inline editor wiring (load, save, apply, quick save, refresh, starters, delete) works cleanly without quickbar"] = (
        draft_loaded[0] == "HiddenBarPreset"
        and draft_loaded[6] == "33"
        and len(res_inline_save) == len(inline_save_deps[0]["outputs"])
        and saved_inline is not None and saved_inline.get("steps") == 27
        and len(res_ia1) == len(inline_apply_s1[0]["outputs"])
        and len(res_ia3) == len(inline_apply_s3[0]["outputs"])
        and active_after_inline_apply == "InlineNoBarSaved"
        and len(res_qs) == len(inline_quick_save_deps[0]["outputs"])
        and user_presets.get_preset("QuickSaveNoBar") is not None
        and len(res_ref) == len(inline_refresh_deps[0]["outputs"])
        and len(res_starters) == len(inline_starters_deps[0]["outputs"])
        and len(res_del) == len(inline_del_deps[0]["outputs"])
        and user_presets.get_preset("InlineNoBarSaved") is None
        and demo_off.fns[inline_clear_prompts_deps[0]["id"]].fn() == ["", ""]
        and demo_off.fns[inline_cfg_deps[0]["id"]].fn("", "1.0")["visible"] is False
    )

    # 5c. Presets Manager tab handlers (apply, save, cross-sync to inline editor, rename, delete)
    ed_apply_s1 = _deps_for(ed_off.apply_btn, "click")
    ed_apply_s2 = [d for d in deps_off if ed_apply_s1 and d.get("trigger_after") == ed_apply_s1[0]["id"]]
    ed_apply_s3 = [d for d in deps_off if ed_apply_s2 and d.get("trigger_after") == ed_apply_s2[0]["id"]]
    ed_save_deps = _deps_for(ed_off.save_btn, "click")
    ed_sync_inline = [d for d in deps_off if ed_save_deps and d.get("trigger_after") == ed_save_deps[0]["id"]]
    ed_ren_deps = _deps_for(ed_off.ren_btn, "click")
    ed_del_deps = _deps_for(ed_off.del_btn, "click")
    ed_cap_deps = _deps_for(ed_off.capture_t2i_btn, "click")
    assert all(len(x) == 1 for x in (
        ed_apply_s1, ed_apply_s2, ed_apply_s3, ed_save_deps, ed_sync_inline, ed_ren_deps, ed_del_deps, ed_cap_deps
    ))

    with mock.patch.dict(shared.opts.data, {
        "sd_model_checkpoint": "ui_ckpt.safetensors",
        "sd_text_encoder": "Automatic",
        "sd_vae": "Automatic",
        "reForge_preset": "None",
    }):
        res_ea1 = demo_off.fns[ed_apply_s1[0]["id"]].fn("HiddenBarPreset")
        res_ea3 = demo_off.fns[ed_apply_s3[0]["id"]].fn(
            "HiddenBarPreset", *([""] * (len(ed_apply_s3[0]["inputs"]) - 1))
        )
        active_after_ed_apply = shared.opts.reForge_preset
        n_ed_fields = len(ed_off.form_fields)
        ed_vals = [""] * n_ed_fields
        ed_vals[5] = "41"
        ed_vals[12] = "Unchanged"
        ed_vals[-1] = list(user_presets.PRESET_TAB_UI_CHOICES)
        res_ed_save = demo_off.fns[ed_save_deps[0]["id"]].fn("None", None, "ManagerNoBar", *ed_vals)
        res_ed_ren = demo_off.fns[ed_ren_deps[0]["id"]].fn("ManagerNoBar", "ManagerNoBarRenamed")
        res_ed_del = demo_off.fns[ed_del_deps[0]["id"]].fn("ManagerNoBarRenamed")
        res_ed_cap = demo_off.fns[ed_cap_deps[0]["id"]].fn(*([None] * len(ed_cap_deps[0]["inputs"])))

    checks["Presets Manager tab (apply, save, rename, delete, capture, inline sync) works cleanly when quickbar is hidden"] = (
        len(res_ea1) == len(ed_apply_s1[0]["outputs"])
        and len(res_ea3) == len(ed_apply_s3[0]["outputs"])
        and active_after_ed_apply == "HiddenBarPreset"
        and len(res_ed_save) == len(ed_save_deps[0]["outputs"])
        and len(res_ed_ren) == len(ed_ren_deps[0]["outputs"])
        and len(res_ed_del) == len(ed_del_deps[0]["outputs"])
        and len(res_ed_cap) == len(ed_cap_deps[0]["outputs"])
        and user_presets.get_preset("ManagerNoBarRenamed") is None
    )

    # 6. Hidden Settings + Hidden Presets + empty quicksettings_list + quicksettings_show_presets_bar=False
    scripts.load_scripts()
    with mock.patch.dict(shared.opts.data, {
        "quicksettings_show_presets_bar": False,
        "quicksettings_list": [],
        "hidden_tabs": ["Settings", "Checkpoint Merger", "Presets"],
    }):
        demo_hidden = ui.create_ui()
    cfg_hidden, missing_hidden = _missing_ids(demo_hidden)
    elems_hidden = {c.get("props", {}).get("elem_id") for c in cfg_hidden["components"]}
    hidden_loads = [
        d for d in cfg_hidden["dependencies"]
        if any(len(t) >= 2 and t[1] == "load" for t in d.get("targets", []))
        and d.get("backend_fn")
        and demo_hidden.fns[d["id"]].fn is not None
    ]
    hidden_load_ok = len(hidden_loads) >= 1 and all(
        demo_hidden.fns[d["id"]].fn() is not None or True for d in hidden_loads
    )
    checks["ui.create_ui() with hidden Settings/Presets, empty quicksettings_list, and quicksettings_show_presets_bar=False compiles and runs load cleanly"] = (
        missing_hidden == []
        and "reforge_presets_bar" not in elems_hidden
        and "reforge_preset_select" not in elems_hidden
        and "reforge_preset_edit_btn" not in elems_hidden
        and hidden_load_ok
    )

    # 7. Isolated bind_demo() edge cases: (a) editor-only (quickbar is None), (b) quick dropdown only (no inline editor)
    pe_mod = _load_presets_editor_module()

    user_presets.reset()
    family_controls.reset()
    fake_s1 = types.SimpleNamespace(component_dict={}, text_settings=gr.Textbox(value="{}", visible=False))
    with gr.Blocks(analytics_enabled=False) as demo_ed_only:
        fake_s1.text_settings.render()
        family_controls.memo.state = gr.State(None)
        ed_only = pe_mod.PresetsEditorUI()
        ed_only.build().render()
        user_presets.register_editor(ed_only)
        user_presets.bind_tab("txt2img", {"steps": gr.Slider(value=20)})
        user_presets.bind_demo(demo_ed_only, fake_s1)
    cfg_eo, miss_eo = _missing_ids(demo_ed_only)
    eo_load = [d for d in cfg_eo["dependencies"] if any(len(t) >= 2 and t[1] == "load" for t in d.get("targets", []))]
    eo_load_val = demo_ed_only.fns[eo_load[0]["id"]].fn() if eo_load else None

    user_presets.reset()
    family_controls.reset()
    fake_s2 = types.SimpleNamespace(component_dict={}, text_settings=gr.Textbox(value="{}", visible=False))
    with gr.Blocks(analytics_enabled=False) as demo_dd_only:
        fake_s2.text_settings.render()
        family_controls.memo.state = gr.State(None)
        user_presets.create_quick_bar(with_editor=False)
        user_presets.bind_tab("txt2img", {"steps": gr.Slider(value=20)})
        user_presets.bind_demo(demo_dd_only, fake_s2)
    cfg_do, miss_do = _missing_ids(demo_dd_only)
    do_load = [d for d in cfg_do["dependencies"] if any(len(t) >= 2 and t[1] == "load" for t in d.get("targets", []))]
    do_load_val = demo_dd_only.fns[do_load[0]["id"]].fn() if do_load else None

    checks["isolated bind_demo() works with editor-only (quickbar=None) and dropdown-only (with_editor=False)"] = (
        miss_eo == []
        and len(eo_load) == 1
        and isinstance(eo_load_val, dict) and eo_load_val.get("__type__") == "update"
        and miss_do == []
        and len(do_load) == 1
        and isinstance(do_load_val, dict) and do_load_val.get("__type__") == "update"
    )

    user_presets.reset()
    family_controls.reset()
    return checks


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_user_presets_bar_toggle():
    result = subprocess.run(
        [sys.executable, "-I", "-B", __file__],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
