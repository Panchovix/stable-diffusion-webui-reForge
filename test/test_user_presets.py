import importlib
import json
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

import gradio as gr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks():
    from modules import extensions, modelloader, scripts, sd_models, shared, ui
    from modules_forge import user_presets

    checks = {}

    # 1. Option registration & default quicksettings preservation
    checks["reForge_preset option registered defaulting to 'None' without altering quicksettings_list default"] = (
        "reForge_preset" in shared.opts.data_labels
        and shared.opts.data_labels["reForge_preset"].default == "None"
        and getattr(shared.opts, "reForge_preset", None) == "None"
        and shared.opts.data_labels["quicksettings_list"].default == [
            "sd_model_checkpoint",
            "sd_text_encoder",
            "sd_vae",
            "CLIP_stop_at_last_layers",
        ]
    )

    # 2. --data-dir isolation, empty missing state, CRUD, rename, delete
    expected_path = os.path.join(shared.data_path, "presets.json")
    checks["presets_path() points to <data_path>/presets.json and missing file returns empty choices ['None']"] = (
        user_presets.presets_path() == expected_path
        and not os.path.exists(expected_path)
        and user_presets.load_presets() == {}
        and user_presets.list_preset_choices() == ["None"]
        and user_presets.get_preset("None") is None
    )

    with tempfile.TemporaryDirectory() as isolated_dir:
        iso_path = user_presets.presets_path(data_dir=isolated_dir)
        saved_anima = user_presets.upsert_preset(
            "Anima",
            {
                "checkpoint": "anima-preview2.safetensors [Anima]",
                "sd_text_encoder": "TE: qwen_3_06b_base",
                "sd_vae": "qwen_image_vae.safetensors",
                "sampler_name": "Euler",
                "scheduler": "Simple",
                "steps": 30,
                "cfg_scale": 4.0,
                "width": 1024,
                "height": 1024,
                "shift": 3.0,
            },
            data_dir=isolated_dir,
        )
        raw_disk = json.loads(open(iso_path, encoding="utf-8").read())
        checks["upsert_preset creates clean presets.json with only set fields (no forced missing keys)"] = (
            os.path.isfile(iso_path)
            and raw_disk["version"] == 1
            and "Anima" in raw_disk["presets"]
            and "enable_hr" not in saved_anima
            and "hr_upscaler" not in saved_anima
            and "prompt_prefix" not in saved_anima
            and user_presets.list_preset_choices(data_dir=isolated_dir) == ["None", "Anima"]
        )

        user_presets.upsert_preset("zeta", {"steps": 12}, data_dir=isolated_dir)
        user_presets.upsert_preset("Alpha", {"steps": 20}, data_dir=isolated_dir)
        checks["list_preset_choices sorts user presets case-insensitively after 'None'"] = (
            user_presets.list_preset_choices(data_dir=isolated_dir) == ["None", "Alpha", "Anima", "zeta"]
        )

        user_presets.rename_preset("Anima", "Anima-2B", data_dir=isolated_dir)
        checks["rename_preset moves entry cleanly without losing fields"] = (
            user_presets.get_preset("Anima", data_dir=isolated_dir) is None
            and (user_presets.get_preset("Anima-2B", data_dir=isolated_dir) or {}).get("steps") == 30
        )

        deleted = user_presets.delete_preset("Anima-2B", data_dir=isolated_dir)
        checks["delete_preset removes entry and returns False when missing"] = (
            deleted is True
            and user_presets.delete_preset("Anima-2B", data_dir=isolated_dir) is False
            and user_presets.get_preset("Anima-2B", data_dir=isolated_dir) is None
        )

    # 3. Default 'None' is a strict no-op
    with mock.patch.dict(shared.opts.data, {
        "sd_model_checkpoint": "keep_ckpt.safetensors",
        "sd_text_encoder": "keep_te",
        "sd_vae": "keep_vae",
        "reForge_preset": "Anima",
    }):
        noop_res = user_presets.apply_preset("None")
        checks["apply_preset('None') resets reForge_preset without touching model opts or UI updates"] = (
            noop_res["applied"] is False
            and noop_res["updates"] == {}
            and noop_res["tab_updates"] == {}
            and noop_res["opts_changed"] == {}
            and shared.opts.sd_model_checkpoint == "keep_ckpt.safetensors"
            and shared.opts.sd_text_encoder == "keep_te"
            and shared.opts.sd_vae == "keep_vae"
            and shared.opts.reForge_preset == "None"
        )

    # 4. Applying full preset, callback ordering, alias matching, partial preset, dual text_encoders, prefixes
    user_presets.upsert_preset(
        "Anima",
        {
            "checkpoint": "anima_2b",
            "sd_text_encoder": "TE: qwen_3_06b_base",
            "sd_vae": "qwen_image_vae.safetensors",
            "sampler_name": "ER SDE",
            "scheduler": "Simple",
            "steps": 30,
            "cfg_scale": 4.0,
            "width": 1024,
            "height": 1024,
            "batch_size": 2,
            "denoising_strength": 0.45,
            "shift": 3.0,
            "enable_hr": True,
            "hr_upscaler": "Latent",
            "hr_second_pass_steps": 10,
            "hr_scale": 1.5,
            "hr_cfg": 3.5,
            "hr_sampler_name": "Euler",
            "hr_scheduler": "Simple",
            "prompt_prefix": "masterpiece, ",
            "negative_prompt_prefix": "lowres, ",
        },
    )
    user_presets.upsert_preset("QuickSteps", {"sampler_name": "DPM++ 2M", "steps": 28})
    user_presets.upsert_preset(
        "SDXL-Dual",
        {
            "text_encoders": ["clip_l", "clip_g"],
            "sd_vae": "sdxl_vae.safetensors",
            "steps": 24,
        },
    )

    callback_log = []
    ckpt_info = types.SimpleNamespace(title="anima_2b.safetensors [Anima]", filename="/models/anima_2b.safetensors")

    with mock.patch.dict(shared.opts.data, {
        "sd_model_checkpoint": "old.safetensors",
        "sd_text_encoder": "Automatic",
        "sd_vae": "Automatic",
        "reForge_preset": "None",
    }), \
            mock.patch.object(sd_models, "checkpoints_list", {ckpt_info.title: ckpt_info}), \
            mock.patch.object(sd_models, "get_closet_checkpoint_match", side_effect=lambda s: ckpt_info if "anima" in s else None), \
            mock.patch.object(shared.opts.data_labels["sd_model_checkpoint"], "onchange", lambda: callback_log.append(("ckpt", shared.opts.sd_text_encoder, shared.opts.sd_vae))), \
            mock.patch.object(shared.opts.data_labels["sd_text_encoder"], "onchange", lambda: callback_log.append(("te", shared.opts.sd_text_encoder))), \
            mock.patch.object(shared.opts.data_labels["sd_vae"], "onchange", lambda: callback_log.append(("vae", shared.opts.sd_vae))):
        res_anima = user_presets.apply_preset(
            "Anima",
            current_prompts={("txt2img", "prompt"): "1girl", ("txt2img", "negative_prompt"): "Masterpiece, lowres, bad"},
        )
        checks["apply_preset('Anima') sets model opts with single reload after TE/VAE and builds tab updates"] = (
            res_anima["applied"] is True
            and callback_log == [("ckpt", "TE: qwen_3_06b_base", "qwen_image_vae.safetensors")]
            and shared.opts.sd_model_checkpoint == "anima_2b.safetensors [Anima]"
            and shared.opts.sd_text_encoder == "TE: qwen_3_06b_base"
            and shared.opts.sd_vae == "qwen_image_vae.safetensors"
            and shared.opts.reForge_preset == "Anima"
            and res_anima["updates"]["steps"] == 30
            and res_anima["updates"]["shift"] == 3.0
            and res_anima["updates"]["enable_hr"] is True
            and res_anima["tab_updates"]["txt2img"]["prompt"] == "masterpiece, 1girl"
            and res_anima["tab_updates"]["txt2img"]["enable_hr"] is True
            and "enable_hr" not in res_anima["tab_updates"]["img2img"]
            and res_anima["tab_updates"]["img2img"]["denoising_strength"] == 0.45
        )

        # Partial preset must NOT clobber model opts or unspecified fields
        callback_log.clear()
        res_quick = user_presets.apply_preset("QuickSteps", current_tab="txt2img")
        checks["partial preset updates only specified fields without clobbering model opts or missing keys"] = (
            res_quick["applied"] is True
            and callback_log == []
            and res_quick["opts_changed"] == {}
            and shared.opts.sd_model_checkpoint == "anima_2b.safetensors [Anima]"
            and set(res_quick["updates"].keys()) == {"sampler_name", "steps"}
            and res_quick["updates"] == {"sampler_name": "DPM++ 2M", "steps": 28}
        )

        # Dual text_encoders list + prefix dedup check
        res_dual = user_presets.apply_preset("SDXL-Dual")
        checks["text_encoders list resolves to ' + ' format and leaves checkpoint untouched"] = (
            res_dual["applied"] is True
            and shared.opts.sd_text_encoder == "clip_l + clip_g"
            and shared.opts.sd_vae == "sdxl_vae.safetensors"
            and shared.opts.sd_model_checkpoint == "anima_2b.safetensors [Anima]"
        )

        # Missing checkpoint warns cleanly without crashing
        user_presets.upsert_preset("MissingCkpt", {"checkpoint": "does_not_exist.safetensors", "steps": 15})
        res_missing = user_presets.apply_preset("MissingCkpt")
        checks["missing checkpoint logs warning without crashing or corrupting sd_model_checkpoint"] = (
            res_missing["applied"] is True
            and len(res_missing["warnings"]) == 1
            and "not found" in res_missing["warnings"][0]
            and shared.opts.sd_model_checkpoint == "anima_2b.safetensors [Anima]"
            and res_missing["updates"]["steps"] == 15
        )

    # Prefix idempotence check
    checks["apply_prompt_prefix does not duplicate an existing prefix"] = (
        user_presets.apply_prompt_prefix("masterpiece, 1girl", "masterpiece, ") == "masterpiece, 1girl"
        and user_presets.apply_prompt_prefix("", "masterpiece, ") == "masterpiece, "
        and user_presets.apply_prompt_prefix("1girl", "score_9") == "score_9 1girl"
    )

    # 5. capture_from_ui helper
    with mock.patch.dict(shared.opts.data, {
        "sd_model_checkpoint": "illustrious.safetensors",
        "sd_text_encoder": "Automatic",
        "sd_vae": "sdxl_vae.safetensors",
    }):
        captured_no_hr = user_presets.capture_from_ui(
            {
                "sampler_name": "Euler a",
                "scheduler": "Automatic",
                "steps": 28,
                "cfg_scale": 5.5,
                "width": 832,
                "height": 1216,
                "batch_size": 1,
                "shift": 0.0,
                "enable_hr": False,
                "hr_upscaler": "Latent",
                "hr_scale": 2.0,
            }
        )
        checks["capture_from_ui captures active models and omits zero shift and disabled hires sub-fields"] = (
            captured_no_hr["checkpoint"] == "illustrious.safetensors"
            and captured_no_hr["sd_text_encoder"] == "Automatic"
            and captured_no_hr["sd_vae"] == "sdxl_vae.safetensors"
            and captured_no_hr["enable_hr"] is False
            and "hr_upscaler" not in captured_no_hr
            and "hr_scale" not in captured_no_hr
            and "shift" not in captured_no_hr
            and captured_no_hr["steps"] == 28
        )

        captured_with_hr = user_presets.capture_from_ui(
            {
                "steps": 24,
                "shift": 3.0,
                "enable_hr": True,
                "hr_upscaler": "4x-UltraSharp",
                "hr_second_pass_steps": 12,
                "hr_scale": 1.5,
                "hr_resize_x": 0,
                "hr_cfg": 0.0,
            },
            include_models=False,
        )
        checks["capture_from_ui(include_models=False) keeps enabled hires & positive shift while omitting models"] = (
            "checkpoint" not in captured_with_hr
            and captured_with_hr["shift"] == 3.0
            and captured_with_hr["enable_hr"] is True
            and captured_with_hr["hr_upscaler"] == "4x-UltraSharp"
            and captured_with_hr["hr_second_pass_steps"] == 12
            and captured_with_hr["hr_scale"] == 1.5
            and "hr_resize_x" not in captured_with_hr
        )

    # 6. Corrupt / empty / bare-dict presets.json handling
    with tempfile.TemporaryDirectory() as bad_dir:
        bad_path = user_presets.presets_path(data_dir=bad_dir)
        for bad_content in ("", "   \n", "{corrupt json", "[1, 2, 3]", '"string"'):
            with open(bad_path, "w", encoding="utf-8") as f:
                f.write(bad_content)
            loaded = user_presets.load_presets(data_dir=bad_dir)
            assert loaded == {}, f"Expected empty dict for {bad_content!r}, got {loaded!r}"

        with open(bad_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "None": {"steps": 10},
                    "BareValid": {"steps": "22", "cfg_scale": "4.5", "bad_bool": "maybe"},
                    "BadTypes": {"steps": "nope", "width": -5, "sampler_name": "Euler"},
                    "NotADict": 123,
                },
                f,
            )
        recovered = user_presets.load_presets(data_dir=bad_dir)
        checks["load_presets handles corrupt/empty files, bare dict format, and malformed field types safely"] = (
            "None" not in recovered
            and "NotADict" not in recovered
            and recovered.get("BareValid") == {"steps": 22, "cfg_scale": 4.5}
            and recovered.get("BadTypes") == {"sampler_name": "Euler"}
        )

    # 7. Real ui.create_ui() integration, hidden tabs resilience, and Gradio callback execution
    modelloader.load_upscalers()
    extensions.list_extensions()
    scripts.load_scripts()

    def _missing_ids(blocks):
        cfg = blocks.get_config_file()
        comp_ids = {c["id"] for c in cfg["components"]}
        missing = [
            cid for dep in cfg["dependencies"]
            for cid in dep.get("inputs", []) + dep.get("outputs", [])
            if cid not in comp_ids
        ]
        return cfg, missing

    with mock.patch.dict(shared.opts.data, {
        "quicksettings_list": ["sd_model_checkpoint", "sd_text_encoder", "sd_vae"],
        "hidden_tabs": [],
    }):
        demo_full = ui.create_ui()
    cfg_full, missing_full = _missing_ids(demo_full)
    elem_ids = {c.get("props", {}).get("elem_id") for c in cfg_full["components"]}
    checks["real ui.create_ui() compiles cleanly with quickbar, Presets tab, and zero missing dependency IDs"] = (
        missing_full == []
        and "reforge_presets_bar" in elem_ids
        and "reforge_preset_select" in elem_ids
        and "tab_presets" in elem_ids
        and "presets_editor_select" in elem_ids
    )

    # Test real quickbar & editor callbacks wired in demo_full
    qb = user_presets.quickbar
    ed = user_presets.editor
    deps = cfg_full["dependencies"]
    apply_step1 = [d for d in deps if qb.apply_btn._id in [t[0] for t in d.get("targets", [])]]
    apply_step2 = [d for d in deps if apply_step1 and d.get("trigger_after") == apply_step1[0]["id"]]
    apply_step3 = [d for d in deps if apply_step2 and d.get("trigger_after") == apply_step2[0]["id"]]
    save_deps = [d for d in deps if qb.save_btn._id in [t[0] for t in d.get("targets", [])]]
    ed_capture_t2i = [d for d in deps if ed.capture_t2i_btn._id in [t[0] for t in d.get("targets", [])]]
    ed_save_deps = [d for d in deps if ed.save_btn._id in [t[0] for t in d.get("targets", [])]]

    checks["quickbar apply chain (3 steps) and save dependencies registered with valid Gradio 4 targets"] = (
        len(apply_step1) == 1
        and len(apply_step2) == 1
        and len(apply_step3) == 1
        and len(save_deps) == 1
        and len(ed_capture_t2i) == 1
        and len(ed_save_deps) == 1
    )

    # Execute actual Gradio callbacks for quickbar Apply ("QuickSteps"), Save, and Editor Capture+Save+New+Dup+Ren+Del
    with mock.patch.dict(shared.opts.data, {
        "sd_model_checkpoint": "ui_ckpt.safetensors",
        "sd_text_encoder": "Automatic",
        "sd_vae": "Automatic",
        "reForge_preset": "None",
    }):
        fn_step1 = demo_full.fns[apply_step1[0]["id"]].fn
        res_s1 = fn_step1("QuickSteps")
        fn_step3 = demo_full.fns[apply_step3[0]["id"]].fn
        res_s3 = fn_step3("QuickSteps", *([""] * (len(apply_step3[0]["inputs"]) - 1)))

        fn_save = demo_full.fns[save_deps[0]["id"]].fn
        n_cap = len(save_deps[0]["inputs"]) - 3
        res_save = fn_save("UiSaved", "None", "txt2img", *([None] * n_cap))

        fn_ed_cap = demo_full.fns[ed_capture_t2i[0]["id"]].fn
        res_ed_cap = fn_ed_cap(*([None] * len(ed_capture_t2i[0]["inputs"])))

        fn_ed_save = demo_full.fns[ed_save_deps[0]["id"]].fn
        ed_form_defaults = [""] * 12 + ["Unchanged"] + [""] * 10
        ed_form_defaults[5] = "32"
        ed_form_defaults[6] = "5.0"
        res_ed_save = fn_ed_save("None", "EditorCreated", *ed_form_defaults)

        ed_new_deps = [d for d in deps if ed.new_btn._id in [t[0] for t in d.get("targets", [])]]
        ed_dup_deps = [d for d in deps if ed.dup_btn._id in [t[0] for t in d.get("targets", [])]]
        ed_ren_deps = [d for d in deps if ed.ren_btn._id in [t[0] for t in d.get("targets", [])]]
        ed_del_deps = [d for d in deps if ed.del_btn._id in [t[0] for t in d.get("targets", [])]]
        res_ed_new = demo_full.fns[ed_new_deps[0]["id"]].fn("EditorNew", *ed_form_defaults)
        res_ed_dup = demo_full.fns[ed_dup_deps[0]["id"]].fn("EditorNew", "EditorDup")
        res_ed_ren = demo_full.fns[ed_ren_deps[0]["id"]].fn("EditorDup", "EditorRen")
        res_ed_del = demo_full.fns[ed_del_deps[0]["id"]].fn("EditorRen")

        checks["wired Gradio callbacks execute cleanly and match exact output counts"] = (
            len(res_s1) == len(apply_step1[0]["outputs"])
            and len(res_s3) == len(apply_step3[0]["outputs"])
            and len(res_save) == len(save_deps[0]["outputs"])
            and len(res_ed_cap) == len(ed_capture_t2i[0]["outputs"])
            and len(res_ed_save) == len(ed_save_deps[0]["outputs"])
            and len(res_ed_new) == len(ed_new_deps[0]["outputs"])
            and len(res_ed_dup) == len(ed_dup_deps[0]["outputs"])
            and len(res_ed_ren) == len(ed_ren_deps[0]["outputs"])
            and len(res_ed_del) == len(ed_del_deps[0]["outputs"])
            and user_presets.get_preset("UiSaved") is not None
            and user_presets.get_preset("UiSaved").get("checkpoint") == "ui_ckpt.safetensors"
            and user_presets.get_preset("EditorCreated") == {"steps": 32, "cfg_scale": 5.0}
            and user_presets.get_preset("EditorNew") == {"steps": 32, "cfg_scale": 5.0}
            and user_presets.get_preset("EditorDup") is None
            and user_presets.get_preset("EditorRen") is None
        )

    # Hidden tabs combinations:
    # (a) real ui.create_ui() in fresh subprocess with hidden Settings, Checkpoint Merger, Presets and empty quicksettings_list
    hidden_probe = """
import importlib, os, sys, tempfile
from unittest import mock
ROOT = os.path.abspath(".")
sys.path.insert(0, ROOT)
with tempfile.TemporaryDirectory() as data:
    sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data]
    from modules_forge import bootstrap; bootstrap.initialize()
    from modules import extensions, modelloader, scripts, shared, shared_init; shared_init.initialize()
    importlib.import_module("modules.processing")
    from modules import ui
    modelloader.load_upscalers(); extensions.list_extensions(); scripts.load_scripts()
    with mock.patch.dict(shared.opts.data, {"quicksettings_list": [], "hidden_tabs": ["Settings", "Checkpoint Merger", "Presets"]}):
        demo = ui.create_ui()
    cfg = demo.get_config_file()
    comp_ids = {c["id"] for c in cfg["components"]}
    missing = [cid for d in cfg["dependencies"] for cid in d.get("inputs", []) + d.get("outputs", []) if cid not in comp_ids]
    assert missing == [], f"missing: {missing}"
    print("HIDDEN_OK")
"""
    hidden_proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", hidden_probe],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    checks["ui.create_ui() with hidden Settings, Checkpoint Merger, Presets compiles with zero missing dependency IDs"] = (
        hidden_proc.returncode == 0 and hidden_proc.stdout.strip().splitlines()[-1:] == ["HIDDEN_OK"]
    )

    # (b) isolated user_presets.bind_demo() harness with hidden txt2img / img2img / Settings and quicksetting reForge_preset
    user_presets.reset()
    from modules import ui_settings
    from modules_forge import family_controls
    family_controls.reset()
    with gr.Blocks(analytics_enabled=False):
        un_steps = gr.Slider(value=20)
        un_prompt = gr.Textbox(value="")
        user_presets.bind_tab("txt2img", {"steps": un_steps, "prompt": un_prompt})

    fake_settings = types.SimpleNamespace(
        component_dict={"reForge_preset": None},
        text_settings=gr.Textbox(value="{}", visible=False),
    )
    with gr.Blocks(analytics_enabled=False) as demo_partial:
        fake_settings.text_settings.render()
        fake_settings.component_dict["reForge_preset"] = ui_settings.create_setting_component("reForge_preset")
        family_controls.memo.state = gr.State(None)
        user_presets.create_quick_bar()
        # Render editor tab only while txt2img stays unrendered (hidden)
        pe_path = os.path.join(ROOT, "extensions-builtin", "reforge_presets_editor", "scripts", "presets_editor.py")
        pe_spec = importlib.util.spec_from_file_location("test_presets_editor_mod", pe_path)
        _pe = importlib.util.module_from_spec(pe_spec)
        pe_spec.loader.exec_module(_pe)
        ed_partial = _pe.PresetsEditorUI()
        ed_iface = ed_partial.build()
        user_presets.register_editor(ed_partial)
        ed_iface.render()
        vis_steps = gr.Slider(value=20)
        user_presets.bind_tab("img2img", {"steps": vis_steps})
        user_presets.bind_demo(demo_partial, fake_settings)

    cfg_partial, m_partial = _missing_ids(demo_partial)
    cap_t2i_partial = [d for d in cfg_partial["dependencies"] if ed_partial.capture_t2i_btn._id in [t[0] for t in d.get("targets", [])]]
    cap_msg = demo_partial.fns[cap_t2i_partial[0]["id"]].fn() if cap_t2i_partial else None
    checks["user_presets.bind_demo() prunes hidden txt2img tab cleanly and handles capture fallback without error"] = (
        m_partial == []
        and "txt2img" not in user_presets.tabs
        and "img2img" in user_presets.tabs
        and len(cap_t2i_partial) == 1
        and isinstance(cap_msg, list) and len(cap_msg) == len(cap_t2i_partial[0]["outputs"])
        and "hidden" in cap_msg[0]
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


def test_user_presets():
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
