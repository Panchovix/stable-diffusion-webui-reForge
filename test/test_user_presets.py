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
            "sd_vae",
            "sd_text_encoder",
            "sd_checkpoint_load_mode",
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
            and captured_with_hr["hr_resize_x"] == 0 and captured_with_hr["hr_cfg"] == 0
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

    # 6b. Corrupt presets.json backup & refusal to overwrite on mutators, while empty/whitespace initializes cleanly
    corrupt_guard_ok = True
    for corrupt_payload in ("{corrupt json", "[1, 2, 3]", '{"version": 1, "presets": ["bad"]}'):
        with tempfile.TemporaryDirectory() as c_dir:
            c_path = user_presets.presets_path(data_dir=c_dir)
            with open(c_path, "w", encoding="utf-8") as f:
                f.write(corrupt_payload)
            if user_presets.load_presets(data_dir=c_dir) != {}:
                corrupt_guard_ok = False
            if user_presets.ensure_starter_presets(data_dir=c_dir, only_if_missing_file=True) != []:
                corrupt_guard_ok = False
            if any(".corrupt." in fn for fn in os.listdir(c_dir)):
                corrupt_guard_ok = False

            for mut_fn in (
                lambda: user_presets.upsert_preset("GuardTest", {"steps": 20}, data_dir=c_dir),
                lambda: user_presets.rename_preset("Anima", "Anima2", data_dir=c_dir),
                lambda: user_presets.delete_preset("Anima", data_dir=c_dir),
                lambda: user_presets.ensure_starter_presets(data_dir=c_dir, only_if_missing_file=False),
            ):
                raised = False
                try:
                    mut_fn()
                except RuntimeError:
                    raised = True
                if not raised:
                    corrupt_guard_ok = False
                with open(c_path, "r", encoding="utf-8") as f:
                    if f.read() != corrupt_payload:
                        corrupt_guard_ok = False

            baks = sorted(fn for fn in os.listdir(c_dir) if fn.startswith("presets.json.corrupt.") and fn.endswith(".bak"))
            if len(baks) != 4:
                corrupt_guard_ok = False
            for bak in baks:
                with open(os.path.join(c_dir, bak), "r", encoding="utf-8") as f:
                    if f.read() != corrupt_payload:
                        corrupt_guard_ok = False

    for empty_payload in ("", "   \n\t "):
        with tempfile.TemporaryDirectory() as e_dir:
            e_path = user_presets.presets_path(data_dir=e_dir)
            with open(e_path, "w", encoding="utf-8") as f:
                f.write(empty_payload)
            if user_presets.load_presets(data_dir=e_dir) != {}:
                corrupt_guard_ok = False
            user_presets.upsert_preset("Fresh", {"steps": 20}, data_dir=e_dir)
            added_starters = user_presets.ensure_starter_presets(data_dir=e_dir, only_if_missing_file=False)
            if any(".corrupt." in fn for fn in os.listdir(e_dir)):
                corrupt_guard_ok = False
            if user_presets.get_preset("Fresh", data_dir=e_dir) != {"steps": 20} or "Anima" not in added_starters:
                corrupt_guard_ok = False

    checks["mutators back up corrupt presets.json and refuse overwrite while empty/whitespace files initialize cleanly"] = corrupt_guard_ok

    # 6c. Wrapped presets.json with extra root key(s) preserves presets across load + upsert, while bare preset named 'presets' stays intact
    with tempfile.TemporaryDirectory() as extra_root_dir:
        extra_path = user_presets.presets_path(data_dir=extra_root_dir)
        with open(extra_path, "w", encoding="utf-8") as f:
            json.dump({"version": 1, "note": "x", "presets": {"KeepMe": {"steps": 28, "cfg_scale": 4.5}}}, f)
        loaded_extra = user_presets.load_presets(data_dir=extra_root_dir)
        user_presets.upsert_preset("Added", {"steps": 20}, data_dir=extra_root_dir)
        after_upsert_extra = user_presets.load_presets(data_dir=extra_root_dir)

        with open(extra_path, "w", encoding="utf-8") as f:
            json.dump({"note": "x", "presets": {"KeepNoVer": {"steps": 24}}}, f)
        loaded_nover = user_presets.load_presets(data_dir=extra_root_dir)
        user_presets.upsert_preset("Added2", {"steps": 18}, data_dir=extra_root_dir)
        after_upsert_nover = user_presets.load_presets(data_dir=extra_root_dir)

        with open(extra_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "Other": {"steps": 20},
                    "presets": {"steps": 15, "recipes": {"ideogram4_scheduler": {"mu": 1.5}}},
                },
                f,
            )
        loaded_bare_named_presets = user_presets.load_presets(data_dir=extra_root_dir)

    checks["wrapped presets.json with extra root key preserves existing presets across load and upsert without breaking bare 'presets' entry"] = (
        loaded_extra == {"KeepMe": {"steps": 28, "cfg_scale": 4.5}}
        and after_upsert_extra == {"KeepMe": {"steps": 28, "cfg_scale": 4.5}, "Added": {"steps": 20}}
        and loaded_nover == {"KeepNoVer": {"steps": 24}}
        and after_upsert_nover == {"KeepNoVer": {"steps": 24}, "Added2": {"steps": 18}}
        and loaded_bare_named_presets == {"Other": {"steps": 20}, "presets": {"steps": 15, "recipes": {"ideogram4_scheduler": {"mu": 1.5}}}}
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
        "quicksettings_list": ["reForge_preset", "sd_model_checkpoint", "sd_text_encoder", "sd_vae"],
        "hidden_tabs": [],
    }):
        demo_full = ui.create_ui()
    cfg_full, missing_full = _missing_ids(demo_full)
    elem_ids = {c.get("props", {}).get("elem_id") for c in cfg_full["components"]}
    checks["real ui.create_ui() compiles cleanly with quickbar, Presets tab, Video/Audio preset bindings, and zero missing dependency IDs"] = (
        missing_full == []
        and "reforge_presets_bar" in elem_ids
        and "reforge_preset_select" in elem_ids
        and "tab_presets" in elem_ids
        and "presets_editor_select" in elem_ids
        and "presets_editor_capture_video" in elem_ids
        and "presets_editor_capture_audio" in elem_ids
        and "presets_editor_target_tabs" in elem_ids
        and "reforge_preset_inline_target_tabs" in elem_ids
        and {"txt2img", "img2img", "video", "audio"} <= set(user_presets.tabs.keys())
    )

    # Test real quickbar & editor callbacks wired in demo_full
    qb = user_presets.quickbar
    ed = user_presets.editor
    deps = cfg_full["dependencies"]
    def layout_ids(node):
        yield node["id"]
        for child in node.get("children", []):
            yield from layout_ids(child)

    quicksettings = next(c for c in demo_full.blocks.values() if getattr(c, "elem_id", None) == "quicksettings")
    checkpoint = next(c for c in demo_full.blocks.values() if getattr(c, "elem_id", None) == "setting_sd_model_checkpoint")
    quick_layout = next(child for child in cfg_full["layout"]["children"] if child["id"] == quicksettings._id)
    row_ids = list(layout_ids(quick_layout))
    checks["Quicksettings starts with Preset and its gear, followed by checkpoint, with actions outside the row"] = (
        row_ids.index(qb.row._id) < row_ids.index(qb.dropdown._id) < row_ids.index(qb.edit_btn._id) < row_ids.index(checkpoint._id)
        and all(c._id not in row_ids for c in (qb.save_btn, qb.save_name, qb.apply_btn, qb.refresh_btn, qb.status, qb.inline_group))
        and all(getattr(demo_full.blocks[cid], "elem_id", None) != "setting_reForge_preset" for cid in row_ids)
        and qb.dropdown.label == "Preset" and qb.edit_btn.value == "⚙"
        and qb.edit_btn.webui_tooltip and qb.dropdown.do_not_save_to_config
        and sum(c.get("props", {}).get("elem_id") == "tab_presets" for c in cfg_full["components"]) == 1
    )

    def event_for(component, event):
        return next(d for d in deps if (component._id, event) in map(tuple, d.get("targets", [])))

    select_step1 = event_for(qb.dropdown, "input")
    manager_select = event_for(ed.select, "change")
    checks["Only user input on the quick selector applies a preset. Manager selection just loads fields"] = (
        select_step1["inputs"] == [qb.dropdown._id]
        and qb.dropdown._id in select_step1["outputs"]
        and manager_select["outputs"] == [field._id for field in ed.form_outputs()]
        and all(qb.dropdown._id not in d["outputs"] for d in deps if (qb.dropdown._id, "change") in map(tuple, d.get("targets", [])))
    )
    apply_step1 = [d for d in deps if qb.apply_btn._id in [t[0] for t in d.get("targets", [])]]
    apply_step2 = [d for d in deps if apply_step1 and d.get("trigger_after") == apply_step1[0]["id"]]
    apply_step3 = [d for d in deps if apply_step2 and d.get("trigger_after") == apply_step2[0]["id"]]
    save_deps = [d for d in deps if qb.save_btn._id in [t[0] for t in d.get("targets", [])]]
    ed_capture_t2i = [d for d in deps if ed.capture_t2i_btn._id in [t[0] for t in d.get("targets", [])]]
    ed_save_deps = [d for d in deps if ed.save_btn._id in [t[0] for t in d.get("targets", [])]]

    checks["quickbar apply chain (3 steps) and save dependencies registered with valid Gradio targets"] = (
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

        checks["Capture writes the draft without changing the active preset"] = (
            shared.opts.reForge_preset == "QuickSteps" and qb.inline_select._id in save_deps[0]["inputs"]
        )
        fn_step1("UiSaved")

        fn_ed_cap = demo_full.fns[ed_capture_t2i[0]["id"]].fn
        res_ed_cap = fn_ed_cap(*([None] * len(ed_capture_t2i[0]["inputs"])))

        fn_ed_save = demo_full.fns[ed_save_deps[0]["id"]].fn
        ed_form_defaults = [""] * 12 + ["Unchanged"] + [""] * 10
        ed_form_defaults[5] = "32"
        ed_form_defaults[6] = "5.0"
        res_ed_save = fn_ed_save("None", None, "EditorCreated", *ed_form_defaults)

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

        def output_for(dep, result, component):
            return result[dep["outputs"].index(component._id)]

        capture_values = [None] * n_cap
        steps_id = user_presets.tabs["img2img"]["steps"]._id
        capture_values[save_deps[0]["inputs"].index(steps_id) - 3] = 35
        manager_before = demo_full.fns[manager_select["id"]].fn("UiSaved")
        baseline = manager_before[-1]
        updated = fn_save("", "UiSaved", "img2img", *capture_values)
        snapshot = output_for(save_deps[0], updated, qb.baseline)
        synced = ed.receive_save(snapshot, "UiSaved", baseline, "", *baseline[2])
        dirty_fields = list(baseline[2])
        dirty_fields[5] = "42"
        untouched = ed.receive_save(snapshot, "UiSaved", baseline, "", *dirty_fields)
        stale_blocked = False
        try:
            fn_ed_save("UiSaved", baseline, "", *dirty_fields)
        except gr.Error as exc:
            stale_blocked = "changed since" in str(exc)
        checks["Capture syncs the clean manager, preserves an edited draft and blocks stale writes"] = (
            synced[5] == "35" and synced[-1][1]["steps"] == 35 and untouched == gr.skip() and stale_blocked
            and ed.receive_save(snapshot, "Another", baseline, "", *baseline[2]) == gr.skip()
            and user_presets.get_preset("UiSaved")["steps"] == 35
        )
        invalid = fn_save("", "UiSaved", "settings", *([None] * n_cap))
        refresh = event_for(qb.refresh_btn, "click")
        refreshed = demo_full.fns[refresh["id"]].fn("UiSaved")
        checks["Save current tab captures img2img, updates the open popup even on overwrite, and rejects non-generation tabs"] = (
            user_presets.get_preset("UiSaved").get("steps") == 35
            and output_for(save_deps[0], updated, qb.inline_fields[6]) == "35"
            and "preset-status-error" in output_for(save_deps[0], invalid, qb.status)
            and output_for(refresh, refreshed, qb.inline_fields[6]) == "35"
            and qb.baseline._id in save_deps[0]["outputs"]
        )

        # Hires fields travel through the popup, manager, Apply and both capture paths.
        hires_data = {
            "checkpoint": "Anima", "enable_hr": True, "hr_upscaler": "Latent", "hr_scale": 1.25,
            "hr_second_pass_steps": 6, "hr_resize_x": 0, "hr_resize_y": 0, "hr_cfg": 0.0,
            "hr_sampler_name": "Euler", "hr_scheduler": "Simple",
            "hr_denoising_strength": 0.28, "img2img_denoising_strength": 0.73,
            "shift": 3.0, "hr_shift": 4.25, "hr_prompt": "night sky", "hr_negative_prompt": "rain",
        }
        saved_hr = user_presets.upsert_preset("Independent", hires_data)
        hr_form = demo_full.fns[event_for(qb.inline_select, "change")["id"]].fn("Independent")
        hr_args = hr_form[-1][2]
        inline = user_presets._inline_form_to_payload(saved_hr, *hr_args[1:])
        hr_manager = demo_full.fns[manager_select["id"]].fn("Independent")
        manager = fn_ed_save("Independent", hr_manager[-1], "", *hr_manager[-1][2])
        checks["gear and Presets round-trip independent denoise, Hires sampling, resize, prompts and shift"] = (
            hires_data == saved_hr == inline == user_presets.get_preset("Independent")
            and len(manager) == len(ed_save_deps[0]["outputs"])
        )
        applied_hr = fn_step3("Independent", *([""] * (len(apply_step3[0]["inputs"]) - 1)))

        def applied(tab, field):
            return output_for(apply_step3[0], applied_hr, user_presets.tabs[tab][field])

        checks["Hires overrides reach txt2media, reveal the affected rows and keep independent img2img denoise"] = (
            applied("txt2img", "denoising_strength")["value"] == 0.28
            and applied("img2img", "denoising_strength")["value"] == 0.73
            and applied("txt2img", "hr_shift")["value"] == 4.25
            and applied("txt2img", "hr_sampler_container")["visible"]
            and applied("txt2img", "hr_prompts_container")["visible"]
            and applied("txt2img", "hr_scheduler")["value"] == "Simple"
            and applied("txt2img", "hr_prompt")["value"] == "night sky"
        )
        user_presets.upsert_preset("PartialHR", {"hr_denoising_strength": 0})
        user_presets.upsert_preset("PartialImg", {"img2img_denoising_strength": 1})
        user_presets.upsert_preset("LegacyStrength", {"denoising_strength": 0.48})
        def applied_tabs(name):
            return user_presets.apply_preset(name, apply_opts=False)["tab_updates"]

        checks["independent denoise accepts 0 and 1 and legacy presets keep both sliders"] = (
            applied_tabs("PartialHR") == {"txt2img": {"denoising_strength": 0.0}}
            and applied_tabs("PartialImg") == {"img2img": {"denoising_strength": 1.0}}
            and all(applied_tabs("LegacyStrength")[t]["denoising_strength"] == 0.48 for t in ("img2img", "txt2img"))
            and user_presets.normalize_preset({"hr_denoising_strength": 1.01, "img2img_denoising_strength": -1}) == {}
        )
        invalid = []
        for value in ("-0.01", "1.001", "nan", "inf", "abc"):
            bad = list(hr_args)
            bad[qb.inline_fields.index(qb.extra_fields["hr_denoising_strength"])] = value
            try:
                user_presets._inline_form_to_payload(None, *bad[1:])
            except gr.Error:
                invalid.append(value)
        checks["Hires denoise rejects non-finite and out-of-range edits"] = len(invalid) == 5

        # Use real component positions, not positions inferred from a fixed order.
        capture = [None] * n_cap
        with mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": "Anima"}):
            for field, value in {**hires_data, "denoising_strength": 0.39}.items():
                if field in user_presets.tabs["txt2img"]:
                    cid = user_presets.tabs["txt2img"][field]._id
                    capture[save_deps[0]["inputs"].index(cid) - 3] = value
            fn_save("", "Independent", "txt2img", *capture)
            stored = user_presets.get_preset("Independent")
        checks["Save from tab keeps the other denoise and captures explicit zero inheritance and Hires fields"] = (
            stored["hr_denoising_strength"] == 0.39 and stored["img2img_denoising_strength"] == 0.73
            and stored["hr_shift"] == 4.25 and stored["hr_resize_x"] == 0 and stored["hr_cfg"] == 0
            and stored["hr_prompt"] == "night sky"
        )
        def hr_mode_update(model_type, key, value):
            user_presets.upsert_preset("HRMode", {"model_type": model_type, key: value})
            out = fn_step3("HRMode", *([""] * (len(apply_step3[0]["inputs"]) - 1)))
            return output_for(apply_step3[0], out, user_presets.tabs["txt2img"][key])["value"]

        checks["Hires Mu and zero terminal SNR respect explicit settings and Use same"] = (
            hr_mode_update("Krea2", "hr_mu_by_resolution", True) == "Enabled"
            and hr_mode_update("Krea2", "hr_mu_by_resolution", False) == "Disabled"
            and hr_mode_update("v", "hr_ztsnr", "Use same") == "Use same"
            and hr_mode_update("v", "hr_ztsnr", False) == "Disabled"
        )
        for name in ("Independent", "PartialHR", "PartialImg", "LegacyStrength", "HRMode"):
            user_presets.delete_preset(name)

        # Quick Save syncs other target_tabs when updating the active preset (gated by preset_quick_save_sync_tabs)
        with mock.patch.dict(shared.opts.data, {
            "sd_model_checkpoint": "ui_ckpt.safetensors",
            "sd_text_encoder": "Automatic",
            "sd_vae": "Automatic",
            "reForge_preset": "SyncActive",
            "preset_quick_save_sync_tabs": True,
        }):
            user_presets.upsert_preset("SyncActive", {"steps": 20, "sampler_name": "Euler", "scheduler": "Simple"})
            qs_inputs = [None] * n_cap
            t2i_steps_id = user_presets.tabs["txt2img"]["steps"]._id
            t2i_samp_id = user_presets.tabs["txt2img"]["sampler_name"]._id
            t2i_sched_id = user_presets.tabs["txt2img"]["scheduler"]._id
            qs_inputs[save_deps[0]["inputs"].index(t2i_steps_id) - 3] = 28
            qs_inputs[save_deps[0]["inputs"].index(t2i_samp_id) - 3] = "ER SDE"
            qs_inputs[save_deps[0]["inputs"].index(t2i_sched_id) - 3] = "Flux2"

            out_sync_on = fn_save("", "SyncActive", "txt2img", *qs_inputs)
            i2i_steps_out = output_for(save_deps[0], out_sync_on, user_presets.tabs["img2img"]["steps"])
            i2i_samp_out = output_for(save_deps[0], out_sync_on, user_presets.tabs["img2img"]["sampler_name"])
            i2i_sched_out = output_for(save_deps[0], out_sync_on, user_presets.tabs["img2img"]["scheduler"])
            t2i_steps_out = output_for(save_deps[0], out_sync_on, user_presets.tabs["txt2img"]["steps"])

            shared.opts.data["preset_quick_save_sync_tabs"] = False
            out_sync_off = fn_save("", "SyncActive", "txt2img", *qs_inputs)
            i2i_steps_off = output_for(save_deps[0], out_sync_off, user_presets.tabs["img2img"]["steps"])

            shared.opts.data["preset_quick_save_sync_tabs"] = True
            out_other = fn_save("SyncOther", "SyncActive", "txt2img", *qs_inputs)
            i2i_steps_other = output_for(save_deps[0], out_other, user_presets.tabs["img2img"]["steps"])

            user_presets.upsert_preset("SyncActive", {"steps": 20, "target_tabs": ["txt2img"]})
            out_restricted = fn_save("", "SyncActive", "txt2img", *qs_inputs)
            i2i_steps_restricted = output_for(save_deps[0], out_restricted, user_presets.tabs["img2img"]["steps"])

        user_presets.delete_preset("SyncActive")
        user_presets.delete_preset("SyncOther")
        checks["quick_save syncs active preset updates to other target_tabs when preset_quick_save_sync_tabs is enabled"] = (
            isinstance(i2i_steps_out, dict) and i2i_steps_out.get("value") == 28
            and isinstance(i2i_samp_out, dict) and i2i_samp_out.get("value") == "ER SDE"
            and isinstance(i2i_sched_out, dict) and i2i_sched_out.get("value") == "Flux2"
            and t2i_steps_out == gr.skip()
            and i2i_steps_off == gr.skip()
            and i2i_steps_other == gr.skip()
            and i2i_steps_restricted == gr.skip()
        )

        checks["Manager save, new, duplicate, rename and delete keep a different preset active"] = (
            shared.opts.reForge_preset == "UiSaved"
            and all(
                output_for(dep, result, qb.dropdown)["value"] == "UiSaved" and output_for(dep, result, ed.select)["value"] == edited
                for (dep,), result, edited in (
                    (ed_save_deps, res_ed_save, "EditorCreated"), (ed_new_deps, res_ed_new, "EditorNew"),
                    (ed_dup_deps, res_ed_dup, "EditorDup"), (ed_ren_deps, res_ed_ren, "EditorRen"),
                    (ed_del_deps, res_ed_del, "None"),
                )
            )
        )

        from modules import shared_items
        with mock.patch.object(shared_items, "sd_text_encoder_items", return_value=["Automatic", "new-encoder"]):
            editor_form = demo_full.fns[manager_select["id"]].fn("EditorNew")
            open_popup = event_for(qb.edit_btn, "click")
            inline_form = demo_full.fns[open_popup["id"]].fn("UiSaved")
        checks["Both editors refresh text encoder choices when opened or when selecting a preset"] = (
            "new-encoder" in output_for(manager_select, editor_form, ed.te_comp)["choices"]
            and "new-encoder" in output_for(open_popup, inline_form, qb.inline_fields[2])["choices"]
            and shared.opts.reForge_preset == "UiSaved"
        )

        draft_change = event_for(qb.inline_select, "change")
        draft_form = demo_full.fns[draft_change["id"]].fn("EditorNew")
        save_draft = event_for(qb.inline_save_btn, "click")
        values = [v.get("value") if isinstance(v, dict) and v.get("__type__") == "update" else v for v in draft_form[:-2]]
        values[0], values[6] = "Edited", "31"
        draft_saved = demo_full.fns[save_draft["id"]].fn("EditorNew", draft_form[-1], *values)
        deleted_draft = event_for(qb.inline_delete_btn, "click")
        draft_removed = demo_full.fns[deleted_draft["id"]].fn("Edited", "Edited")
        checks["Gear and Settings share a separate preset selector. Save and Delete leave the active preset alone"] = (
            shared.opts.reForge_preset == "UiSaved"
            and save_draft["inputs"][0] == qb.inline_select._id
            and "value" not in output_for(save_draft, draft_saved, qb.dropdown)
            and output_for(save_draft, draft_saved, qb.inline_select)["value"] == "Edited"
            and output_for(deleted_draft, draft_removed, qb.dropdown)["value"] == "UiSaved"
            and user_presets.get_preset("Edited") is None
            and user_presets.get_preset("EditorNew")["steps"] == 32
        )
        selected = demo_full.fns[select_step1["id"]].fn("EditorNew")
        renamed = demo_full.fns[ed_ren_deps[0]["id"]].fn("EditorNew", "ActiveRenamed")
        deleted = demo_full.fns[ed_del_deps[0]["id"]].fn("ActiveRenamed")
        checks["Quick selection preserves the manager draft. Rename and delete of the active preset update the selector"] = (
            output_for(select_step1, selected, qb.dropdown)["value"] == "EditorNew"
            and "value" not in output_for(select_step1, selected, ed.select)
            and output_for(ed_ren_deps[0], renamed, qb.dropdown)["value"] == "ActiveRenamed"
            and output_for(ed_del_deps[0], deleted, qb.dropdown)["value"] == shared.opts.reForge_preset == "None"
        )

    # Verify inline UI handlers catch RuntimeError from corrupt presets.json cleanly and show status
    inline_save_deps = [d for d in deps if qb.inline_save_btn._id in [t[0] for t in d.get("targets", [])]]
    inline_del_deps = [d for d in deps if qb.inline_delete_btn._id in [t[0] for t in d.get("targets", [])]]
    inline_starters_deps = [d for d in deps if qb.inline_starters_btn._id in [t[0] for t in d.get("targets", [])]]
    with tempfile.TemporaryDirectory() as ui_corrupt_dir:
        corrupt_ui_file = os.path.join(ui_corrupt_dir, "presets.json")
        with open(corrupt_ui_file, "w", encoding="utf-8") as f:
            f.write("{corrupt inline")
        with mock.patch.object(user_presets, "presets_path", return_value=corrupt_ui_file):
            res_qs_err = demo_full.fns[save_deps[0]["id"]].fn("QuickCorrupt", "None", "txt2img", *([None] * n_cap))

            in_save_inputs = [getattr(demo_full.blocks[cid], "value", "") for cid in inline_save_deps[0]["inputs"]]
            in_save_inputs[0] = "None"
            in_save_inputs[1] = None
            in_save_inputs[2] = "InlineCorrupt"
            res_in_save_err = demo_full.fns[inline_save_deps[0]["id"]].fn(*in_save_inputs)

            res_in_del_err = demo_full.fns[inline_del_deps[0]["id"]].fn("InlineCorrupt", "InlineCorrupt")
            res_in_starters_err = demo_full.fns[inline_starters_deps[0]["id"]].fn()

        corrupt_ui_after = open(corrupt_ui_file, "r", encoding="utf-8").read()
        ui_baks = [fn for fn in os.listdir(ui_corrupt_dir) if fn.startswith("presets.json.corrupt.") and fn.endswith(".bak")]

    checks["inline UI handlers (quick_save, save_inline_preset, delete_inline_preset, add_starters_inline) handle corrupt RuntimeError via status"] = (
        len(res_qs_err) == len(save_deps[0]["outputs"])
        and "preset-status-error" in str(res_qs_err[-1])
        and len(res_in_save_err) == len(inline_save_deps[0]["outputs"])
        and "preset-status-error" in str(res_in_save_err[-1])
        and len(res_in_del_err) == len(inline_del_deps[0]["outputs"])
        and "preset-status-error" in str(res_in_del_err[-1])
        and len(res_in_starters_err) == len(inline_starters_deps[0]["outputs"])
        and "preset-status-error" in str(res_in_starters_err[-1])
        and corrupt_ui_after == "{corrupt inline"
        and len(ui_baks) == 4
    )

    # Verify Presets Editor tab handlers (_save/_new/_duplicate/_rename/_delete) raise gr.Error on corrupt presets.json / OSError
    ed_corrupt_errs = {}
    with tempfile.TemporaryDirectory() as ed_corrupt_dir:
        corrupt_ed_file = os.path.join(ed_corrupt_dir, "presets.json")
        with open(corrupt_ed_file, "w", encoding="utf-8") as f:
            f.write("{corrupt editor")
        with mock.patch.object(user_presets, "presets_path", return_value=corrupt_ed_file):
            for label, call in (
                ("save", lambda: demo_full.fns[ed_save_deps[0]["id"]].fn("None", None, "CorruptSave", *ed_form_defaults)),
                ("new", lambda: demo_full.fns[ed_new_deps[0]["id"]].fn("CorruptNew", *ed_form_defaults)),
                ("rename", lambda: demo_full.fns[ed_ren_deps[0]["id"]].fn("Anima", "Anima2")),
                ("delete", lambda: demo_full.fns[ed_del_deps[0]["id"]].fn("Anima")),
            ):
                try:
                    call()
                    ed_corrupt_errs[label] = ("none", "")
                except gr.Error as exc:
                    ed_corrupt_errs[label] = ("gr.Error", exc.message)
                except Exception as exc:
                    ed_corrupt_errs[label] = (type(exc).__name__, str(exc))

            with mock.patch.object(user_presets, "get_preset", side_effect=lambda n: {"steps": 20} if n == "Src" else None):
                try:
                    demo_full.fns[ed_dup_deps[0]["id"]].fn("Src", "Dst")
                    ed_corrupt_errs["duplicate"] = ("none", "")
                except gr.Error as exc:
                    ed_corrupt_errs["duplicate"] = ("gr.Error", exc.message)
                except Exception as exc:
                    ed_corrupt_errs["duplicate"] = (type(exc).__name__, str(exc))

        with mock.patch.object(user_presets, "upsert_preset", side_effect=OSError("disk full")):
            try:
                demo_full.fns[ed_save_deps[0]["id"]].fn("None", None, "IoErrSave", *ed_form_defaults)
                ed_corrupt_errs["save_oserror"] = ("none", "")
            except gr.Error as exc:
                ed_corrupt_errs["save_oserror"] = ("gr.Error", exc.message)
            except Exception as exc:
                ed_corrupt_errs["save_oserror"] = (type(exc).__name__, str(exc))

    checks["presets_editor handlers (_save/_new/_duplicate/_rename/_delete) raise gr.Error on corrupt presets.json and OSError"] = (
        len(ed_corrupt_errs) == 6
        and all(kind == "gr.Error" and "corrupt" in msg.lower() for k, (kind, msg) in ed_corrupt_errs.items() if k != "save_oserror")
        and ed_corrupt_errs.get("save_oserror") == ("gr.Error", "disk full")
    )
    live_tab_targets = [(t, f) for t, cmap in user_presets.tabs.items() for f in cmap.keys()]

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

    qs_warn_msgs = []
    qs_ui = ui_settings.UiSettings()
    with mock.patch.dict(shared.opts.data, {"samples_format": "png"}, clear=False), \
            mock.patch.object(shared.opts, "save", side_effect=OSError("disk readonly")), \
            mock.patch.object(ui_settings.errors, "display"), \
            mock.patch.object(gr, "Warning", side_effect=lambda msg, *a, **kw: qs_warn_msgs.append(str(msg))):
        qs_val, qs_json = qs_ui.run_settings_single("webp", "samples_format")
    checks["ui_settings.run_settings_single emits gr.Warning when saving config.json raises OSError"] = (
        isinstance(qs_val, dict) and qs_val.get("value") == "webp"
        and isinstance(qs_json, str)
        and len(qs_warn_msgs) == 1
        and "samples_format" in qs_warn_msgs[0]
        and "disk readonly" in qs_warn_msgs[0]
    )
    user_presets.reset()
    family_controls.reset()

    # 8. Dynamic model-specific schedule controls (SDXL eps/v-pred/Flow, Anima, Flux Mu/mu_by_resolution, Ideogram46 sigmas)
    #    in both Main UI (family_controls + sampling_link) and Presets (inline + Presets tab + clean pruning on model switch)
    import struct
    import torch
    import comfy.model_sampling
    from modules_forge import families, recipe_ui, sampling_link

    def _write_fake_st(path, keys=(), meta=None):
        hdr = {}
        if meta:
            hdr["__metadata__"] = meta
        for k in keys:
            hdr[k] = {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}
        raw_hdr = json.dumps(hdr).encode("utf-8")
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(raw_hdr)))
            f.write(raw_hdr)
            f.write(b"\x00\x00\x00\x00")

    with tempfile.TemporaryDirectory() as sched_tmp:
        st_eps = os.path.join(sched_tmp, "sdxl_normal_eps.safetensors")
        st_v_on = os.path.join(sched_tmp, "sdxl_vpred_ztsnr.safetensors")
        st_v_off = os.path.join(sched_tmp, "sdxl_vpred_noztsnr.safetensors")
        st_flow = os.path.join(sched_tmp, "sdxl_rectified_flow.safetensors")
        _write_fake_st(st_eps, keys=("model.diffusion_model.out.2.weight",), meta={"modelspec.prediction_type": "epsilon"})
        _write_fake_st(st_v_on, keys=("v_pred", "ztsnr"))
        _write_fake_st(st_v_off, keys=("v_pred",))
        _write_fake_st(st_flow, keys=("model.diffusion_model.out.2.weight",), meta={"modelspec.prediction_type": "flow", "flow_shift": "2.5"})

        alias_entries = {
            "sdxl_normal_eps.safetensors": types.SimpleNamespace(title="sdxl_normal_eps.safetensors", filename=st_eps, name="sdxl_normal_eps.safetensors"),
            "sdxl_vpred_ztsnr.safetensors": types.SimpleNamespace(title="sdxl_vpred_ztsnr.safetensors", filename=st_v_on, name="sdxl_vpred_ztsnr.safetensors"),
            "sdxl_vpred_noztsnr.safetensors": types.SimpleNamespace(title="sdxl_vpred_noztsnr.safetensors", filename=st_v_off, name="sdxl_vpred_noztsnr.safetensors"),
            "sdxl_rectified_flow.safetensors": types.SimpleNamespace(title="sdxl_rectified_flow.safetensors", filename=st_flow, name="sdxl_rectified_flow.safetensors"),
        }
        for entry in alias_entries.values():
            entry.short_title = entry.title
        with mock.patch.dict(sd_models.checkpoint_aliases, alias_entries), \
             mock.patch.dict(sd_models.checkpoints_list, alias_entries):
            cap_eps = user_presets.preset_sampling_capabilities("sdxl_normal_eps.safetensors")
            cap_von = user_presets.preset_sampling_capabilities("sdxl_vpred_ztsnr.safetensors")
            cap_voff = user_presets.preset_sampling_capabilities("sdxl_vpred_noztsnr.safetensors")
            cap_flow = user_presets.preset_sampling_capabilities("sdxl_rectified_flow.safetensors")
            cap_anima = user_presets.preset_sampling_capabilities("Anima")
            cap_krea = user_presets.preset_sampling_capabilities("Krea2")
            cap_i46 = user_presets.preset_sampling_capabilities("Ideogram46")
            cap_wan = user_presets.preset_sampling_capabilities("WAN21_T2V")
            cap_ltxav = user_presets.preset_sampling_capabilities("LTXAV")
            cap_mmh3 = user_presets.preset_sampling_capabilities("MiniMaxH3")
            cap_ace15 = user_presets.preset_sampling_capabilities("ACEStep15")
            cap_sa1 = user_presets.preset_sampling_capabilities("StableAudio")
            cap_cog = user_presets.preset_sampling_capabilities("CogVideoX_T2V")

            checks["header-only preset_sampling_capabilities detects image, video, and audio family schedule types"] = (
                cap_eps["known"] and not cap_eps["supports_shift"] and not cap_eps["supports_ztsnr"] and not cap_eps["supports_mu_by_resolution"] and cap_eps["sigmas_recipes"] == ()
                and cap_von["known"] and not cap_von["supports_shift"] and cap_von["supports_ztsnr"] and cap_von["ztsnr_default"] is True
                and cap_voff["known"] and not cap_voff["supports_shift"] and cap_voff["supports_ztsnr"] and cap_voff["ztsnr_default"] is False
                and cap_flow["known"] and cap_flow["supports_shift"] and cap_flow["shift_label"] == "Shift (flow)" and cap_flow["shift_default"] == 2.5 and not cap_flow["supports_ztsnr"]
                and cap_anima["known"] and cap_anima["supports_shift"] and cap_anima["shift_label"] == "Shift (flow)" and cap_anima["shift_default"] == 3.0
                and cap_krea["known"] and cap_krea["supports_shift"] and cap_krea["shift_label"] == "Mu (flux)" and cap_krea["supports_mu_by_resolution"]
                and cap_i46["known"] and not cap_i46["supports_shift"] and cap_i46["sigmas_recipes"] == ("ideogram4_scheduler",)
                and cap_wan["known"] and cap_wan["supports_shift"] and cap_wan["shift_label"] == "Shift (flow)" and cap_wan["shift_default"] == 8.0
                and cap_ltxav["known"] and cap_ltxav["supports_shift"] and cap_ltxav["shift_label"] == "Mu (flux)"
                and cap_mmh3["known"] and cap_mmh3["supports_shift"] and cap_mmh3["shift_label"] == "Shift (video and audio)"
                and cap_ace15["known"] and cap_ace15["supports_shift"] and cap_ace15["shift_label"] == "Shift (flow)" and cap_ace15["shift_default"] == 3.0
                and cap_sa1["known"] and not cap_sa1["supports_shift"]
                and cap_cog["known"] and not cap_cog["supports_shift"]
            )

            # Switching a preset from Anima / Krea2 / v-pred / Ideogram46 to normal SDXL hides & strips incompatible fields on Save
            u_eps = user_presets.schedule_widget_updates("sdxl_normal_eps.safetensors", keep_values=True)
            u_flow = user_presets.schedule_widget_updates("sdxl_rectified_flow.safetensors", keep_values=True)
            u_von = user_presets.schedule_widget_updates("sdxl_vpred_ztsnr.safetensors", keep_values=True)
            u_i46 = user_presets.schedule_widget_updates("Ideogram46", keep_values=True)
            checks["schedule_widget_updates hides extra fields on normal SDXL and shows exact fields for SDXL Flow, v-pred, and Ideogram46"] = (
                all(u["visible"] is False for u in u_eps)
                and u_flow[0]["visible"] is True and u_flow[0]["label"] == "Shift (flow)" and "2.5" in u_flow[0]["placeholder"] and all(u["visible"] is False for u in u_flow[1:])
                and u_von[0]["visible"] is False and u_von[1]["visible"] is False and u_von[2]["visible"] is True and "On" in u_von[2]["label"]
                and u_i46[0]["visible"] is False and u_i46[1]["visible"] is False and u_i46[2]["visible"] is False and len(u_i46[3:]) == 3 and all(u["visible"] is True for u in u_i46[3:])
            )

            existing_mixed = {
                "checkpoint": "Anima",
                "shift": 3.0,
                "mu_by_resolution": True,
                "ztsnr": False,
                "recipes": {"ideogram4_scheduler": {"mu": 1.6, "std": 2.1, "alpha": 0.3}},
            }
            # Inline form save after user changes dropdown to normal SDXL while stale values sit in hidden fields
            pruned_inline = user_presets._inline_form_to_payload(
                existing_mixed, "sdxl_normal_eps.safetensors", "", "", "DPM++ 2M", "Karras", "25", "6.0",
                "3.0", "", "1024", "1024", "", "Unchanged", "", "", "", "", "", "", "Enabled", "Disabled", "1.6", "2.1", "0.3",
            )
            # Presets tab _form_to_dict save after user changes dropdown to normal SDXL
            pe_path = os.path.join(ROOT, "extensions-builtin", "reforge_presets_editor", "scripts", "presets_editor.py")
            pe_spec = importlib.util.spec_from_file_location("test_pe_sched_mod", pe_path)
            _pe_mod = importlib.util.module_from_spec(pe_spec)
            pe_spec.loader.exec_module(_pe_mod)
            pruned_tab = _pe_mod._form_to_dict(
                "sdxl_normal_eps.safetensors", "", "", "DPM++ 2M", "Karras", "25", "6.0", "1024", "1024", "", "",
                "3.0", "Unchanged", "", "", "", "", "", "", "", "", "", "", "Enabled", "Disabled", "1.6", "2.1", "0.3",
                existing=existing_mixed,
            )
            saved_vpred = user_presets._inline_form_to_payload(
                None, "sdxl_vpred_ztsnr.safetensors", "", "", "Euler a", "Automatic", "28", "5.5",
                "3.0", "", "1024", "1024", "", "Unchanged", "", "", "", "", "", "", "Enabled", "Disabled", "1.6", "2.1", "0.3",
            )
            saved_i46 = user_presets._inline_form_to_payload(
                None, "Ideogram46", "", "", "Euler", "Simple", "12", "1.0",
                "3.0", "", "1024", "1024", "", "Unchanged", "", "", "", "", "", "", "Enabled", "Disabled", "1.5", "2.0", "0.3",
            )
            checks["changing preset model to normal SDXL, v-pred, or Ideogram46 strips incompatible schedule fields cleanly on Save"] = (
                "shift" not in pruned_inline and "mu_by_resolution" not in pruned_inline and "ztsnr" not in pruned_inline and "recipes" not in pruned_inline
                and "shift" not in pruned_tab and "mu_by_resolution" not in pruned_tab and "ztsnr" not in pruned_tab and "recipes" not in pruned_tab
                and saved_vpred.get("ztsnr") is False and "shift" not in saved_vpred and "mu_by_resolution" not in saved_vpred and "recipes" not in saved_vpred
                and saved_i46.get("recipes") == {"ideogram4_scheduler": {"mu": 1.5, "std": 2.0, "alpha": 0.3}} and "shift" not in saved_i46 and "ztsnr" not in saved_i46
            )

            def roundtrip_hr(ckpt, hint="Auto", **overrides):
                p = {"checkpoint": ckpt, "model_type": hint, "enable_hr": True,
                     "hr_shift": 2.5, "hr_mu_by_resolution": False, "hr_ztsnr": True, **overrides}
                inline_vals = user_presets._field_values(user_presets._inline_values_from_preset(p)[1:-1])
                inline = user_presets._inline_form_to_payload(None, *inline_vals)
                tab = _pe_mod._form_to_dict(*user_presets._field_values(_pe_mod._dict_to_form(p)[:-1]))
                assert inline == tab, (inline, tab)
                return tab

            hint = roundtrip_hr("", "Krea2")
            vp = roundtrip_hr("sdxl_vpred_ztsnr.safetensors", "Anima", hr_ztsnr="Use same")
            mixed = roundtrip_hr("sdxl_normal_eps.safetensors", hr_checkpoint_name="sdxl_vpred_noztsnr.safetensors")
            no_shift = roundtrip_hr("Ideogram46")
            native = roundtrip_hr("Anima", hr_checkpoint_name="sdxl_vpred_noztsnr.safetensors")
            checks["Hires type hints never select a checkpoint and only applicable second-pass fields survive"] = (
                hint == {"enable_hr": True, "model_type": "Krea2", "hr_shift": 2.5, "hr_mu_by_resolution": False}
                and vp == {"checkpoint": "sdxl_vpred_ztsnr.safetensors", "hr_ztsnr": "Use same", "enable_hr": True}
                and mixed["hr_ztsnr"] is True and "hr_shift" not in mixed
                and mixed["hr_checkpoint_name"] == "sdxl_vpred_noztsnr.safetensors"
                and no_shift == {"checkpoint": "Ideogram46", "enable_hr": True}
                and native == {"checkpoint": "Anima", "enable_hr": True, "hr_shift": 2.5}
            )

            # Verify apply_preset distributes ztsnr, mu_by_resolution, and sigmas recipe args into tab updates
            user_presets.upsert_preset("TestI46", saved_i46, data_dir=sched_tmp)
            user_presets.upsert_preset("TestVPred", saved_vpred, data_dir=sched_tmp)
            app_i46 = user_presets.apply_preset("TestI46", data_dir=sched_tmp, apply_opts=False)
            app_vp = user_presets.apply_preset("TestVPred", data_dir=sched_tmp, apply_opts=False)
            checks["apply_preset maps ztsnr and sigmas recipe parameters into tab updates"] = (
                app_vp["updates"].get("ztsnr") is False
                and app_i46["updates"].get(recipe_ui.enable_key("ideogram4_scheduler")) is True
                and app_i46["updates"].get(recipe_ui.input_key("ideogram4_scheduler", "mu")) == 1.5
                and app_i46["updates"].get(recipe_ui.input_key("ideogram4_scheduler", "std")) == 2.0
                and app_i46["updates"].get(recipe_ui.input_key("ideogram4_scheduler", "alpha")) == 0.3
            )

    # Verify main UI family_controls + sampling_link for SDXL Flow shift and SDXL v-pred ztSNR enable/disable
    import comfy.model_patcher
    import comfy.supported_models

    class _DummyFlowSampling(comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST):
        pass

    class _DummyVPredSampling(comfy.model_sampling.ModelSamplingDiscrete, comfy.model_sampling.V_PREDICTION):
        pass

    class _DummyBaseModel(torch.nn.Module):
        def __init__(self, model_config, model_sampling):
            super().__init__()
            self.model_config = model_config
            self.model_sampling = model_sampling
            self.model_options = {}

    class _DummySdModel:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    flow_ms = _DummyFlowSampling()
    flow_ms.set_parameters(shift=1.0, multiplier=1000)
    sdxl_cfg = comfy.supported_models.SDXL({"disable_unet_model_creation": True})
    flow_base = _DummyBaseModel(sdxl_cfg, flow_ms)
    flow_unet = comfy.model_patcher.ModelPatcher(flow_base, torch.device("cpu"), torch.device("cpu"))
    flow_sd_model = _DummySdModel(
        sd_checkpoint_info=types.SimpleNamespace(title="sdxl_flow.safetensors", filename="/tmp/sdxl_flow.safetensors"),
        sampling_info={"prediction": "flow", "ztsnr": False, "shift": 1.0, "advanced_needed": True},
        ztsnr=False,
        forge_objects=types.SimpleNamespace(unet=flow_unet),
        forge_objects_original=types.SimpleNamespace(unet=flow_unet),
    )

    p_flow = types.SimpleNamespace(sd_model=flow_sd_model, shift=None, extra_generation_params={})
    family_controls.setup_values(p_flow, {"shift": 2.75}, checkpoint=(flow_sd_model.sd_checkpoint_info, None, None))
    sampling_link.patch_unet(p_flow, hooks=False)
    patched_ms = p_flow.sd_model.forge_objects.unet.get_model_object("model_sampling")

    # v-pred with built-in zsnr=True disabled via p.ztsnr=False, and v-pred with zsnr=False enabled via p.ztsnr=True
    abar_orig = torch.linspace(0.999, 0.005, 1000, dtype=torch.float32)
    vp_cfg_on = comfy.supported_models.SDXL({"disable_unet_model_creation": True})
    vp_ms_on = _DummyVPredSampling(vp_cfg_on, zsnr=True)
    vp_unet_on = comfy.model_patcher.ModelPatcher(_DummyBaseModel(vp_cfg_on, vp_ms_on), torch.device("cpu"), torch.device("cpu"))
    vp_model_on = _DummySdModel(
        sd_checkpoint_info=types.SimpleNamespace(title="vpred_on.safetensors", filename="/tmp/vpred_on.safetensors"),
        sampling_info={"prediction": "v", "ztsnr": True, "shift": None, "advanced_needed": True},
        ztsnr=True,
        alphas_cumprod=abar_orig.clone(),
        forge_objects=types.SimpleNamespace(unet=vp_unet_on),
        forge_objects_original=types.SimpleNamespace(unet=vp_unet_on),
    )
    with mock.patch.object(sd_models.model_data, "loaded_sd_models", [vp_model_on]):
        p_off = types.SimpleNamespace(sd_model=vp_model_on, ztsnr=False, extra_generation_params={})
        with sampling_link.generation(p_off):
            sampling_link.patch_unet(p_off, hooks=False)
            ms_during_off = vp_model_on.forge_objects.unet.get_model_object("model_sampling")
            abar_during_off = vp_model_on.alphas_cumprod.clone()
            sig_max_off = float(ms_during_off.sigmas[-1])
        ms_after_off = vp_model_on.forge_objects.unet.get_model_object("model_sampling")

    vp_cfg_off = comfy.supported_models.SDXL({"disable_unet_model_creation": True})
    vp_ms_off = _DummyVPredSampling(vp_cfg_off, zsnr=False)
    vp_unet_off = comfy.model_patcher.ModelPatcher(_DummyBaseModel(vp_cfg_off, vp_ms_off), torch.device("cpu"), torch.device("cpu"))
    vp_model_off = _DummySdModel(
        sd_checkpoint_info=types.SimpleNamespace(title="vpred_off.safetensors", filename="/tmp/vpred_off.safetensors"),
        sampling_info={"prediction": "v", "ztsnr": False, "shift": None, "advanced_needed": True},
        ztsnr=False,
        alphas_cumprod=abar_orig.clone(),
        forge_objects=types.SimpleNamespace(unet=vp_unet_off),
        forge_objects_original=types.SimpleNamespace(unet=vp_unet_off),
    )
    with mock.patch.object(sd_models.model_data, "loaded_sd_models", [vp_model_off]):
        p_on = types.SimpleNamespace(sd_model=vp_model_off, ztsnr=True, extra_generation_params={})
        with sampling_link.generation(p_on):
            sampling_link.patch_unet(p_on, hooks=False)
            ms_during_on = vp_model_off.forge_objects.unet.get_model_object("model_sampling")
            abar_during_on = vp_model_off.alphas_cumprod.clone()
            sig_max_on = float(ms_during_on.sigmas[-1])

    checks["SDXL Flow p.shift and SDXL v-pred p.ztsnr True/False patch sigmas and alphas_cumprod and restore cleanly"] = (
        p_flow.shift == 2.75
        and getattr(patched_ms, "shift", None) == 2.75
        and p_flow.extra_generation_params.get("Shift") == 2.75
        and sig_max_off < 50.0
        and torch.allclose(abar_during_off, abar_orig)
        and p_off.extra_generation_params.get("Zero Terminal SNR") is False
        and ms_after_off is vp_ms_on
        and sig_max_on > 100.0
        and float(abar_during_on[-1]) < 1e-5
        and p_on.extra_generation_params.get("Zero Terminal SNR") is True
    )

    # 9. Per-preset target_tabs selection ("Apply to tabs", defaulting to all tabs checked)
    n_sigmas_fields = len(user_presets.sigmas_recipe_field_specs())
    with tempfile.TemporaryDirectory() as tabs_tmp:
        all_saved = user_presets.upsert_preset(
            "AllTabsDefault",
            {"steps": 26, "target_tabs": ["txt2media", "img2img", "Video", "Audio"]},
            data_dir=tabs_tmp,
        )
        txt_only_saved = user_presets.upsert_preset(
            "TxtOnly",
            {"steps": 30, "cfg_scale": 5.0, "denoising_strength": 0.4, "prompt_prefix": "hq, ", "target_tabs": ["txt2media"]},
            data_dir=tabs_tmp,
        )
        models_only_saved = user_presets.upsert_preset(
            "ModelsOnly",
            {"steps": 18, "target_tabs": []},
            data_dir=tabs_tmp,
        )
        res_txt_only = user_presets.apply_preset(
            "TxtOnly",
            data_dir=tabs_tmp,
            apply_opts=False,
            current_prompts={("txt2img", "prompt"): "cat", ("img2img", "prompt"): "dog"},
        )
        res_txt_on_i2i = user_presets.apply_preset("TxtOnly", current_tab="img2img", data_dir=tabs_tmp, apply_opts=False)
        res_models_only = user_presets.apply_preset("ModelsOnly", data_dir=tabs_tmp, apply_opts=False)

        checks["target_tabs defaults to all tabs (omitted on save), restricts tab_updates when subset/empty, and maps UI labels"] = (
            "target_tabs" not in all_saved
            and user_presets.target_tabs_to_ui_labels(all_saved) == ["txt2media", "img2img", "Video", "Audio"]
            and txt_only_saved.get("target_tabs") == ["txt2img"]
            and user_presets.target_tabs_to_ui_labels(txt_only_saved) == ["txt2media"]
            and models_only_saved.get("target_tabs") == []
            and user_presets.target_tabs_to_ui_labels(models_only_saved) == []
            and list(res_txt_only["tab_updates"].keys()) == ["txt2img"]
            and res_txt_only["tab_updates"]["txt2img"]["steps"] == 30
            and res_txt_only["tab_updates"]["txt2img"]["prompt"] == "hq, cat"
            and "img2img" not in res_txt_only["tab_updates"]
            and res_txt_on_i2i["tab_updates"] == {}
            and res_models_only["tab_updates"] == {}
        )

    # Verify Presets tab editor + live apply_controls_step respect target_tabs and clear restriction when all 4 re-checked
    pe_path_tabs = os.path.join(ROOT, "extensions-builtin", "reforge_presets_editor", "scripts", "presets_editor.py")
    pe_spec_tabs = importlib.util.spec_from_file_location("test_pe_tabs_mod", pe_path_tabs)
    _pe_tabs = importlib.util.module_from_spec(pe_spec_tabs)
    pe_spec_tabs.loader.exec_module(_pe_tabs)

    empty_form = _pe_tabs._empty_field_values()
    ed_args_subset = [""] * 12 + ["Unchanged"] + [""] * 10 + ["Unchanged", "Unchanged", *([""] * n_sigmas_fields), ["txt2media", "Video"]]
    ed_args_subset[5] = "34"
    dict_subset = _pe_tabs._form_to_dict(*ed_args_subset)
    form_subset = _pe_tabs._dict_to_form(dict_subset)
    ed_args_all = list(ed_args_subset[:-1]) + [["txt2media", "img2img", "Video", "Audio"]]
    dict_rechecked_all = _pe_tabs._form_to_dict(*ed_args_all, existing=dict_subset)

    user_presets.upsert_preset("LiveTxtOnly", {"steps": 42, "cfg_scale": 4.5, "target_tabs": ["txt2img"]})
    fn_live_step3 = demo_full.fns[apply_step3[0]["id"]].fn
    live_s3_out = fn_live_step3("LiveTxtOnly", *([""] * (len(apply_step3[0]["inputs"]) - 1)))
    touched_tabs = {
        t for (t, _f), upd in zip(live_tab_targets, live_s3_out[:len(live_tab_targets)], strict=True)
        if isinstance(upd, dict) and "value" in upd
    }
    checks["Presets editor form & live Gradio apply_controls_step honor target_tabs ticks and omit key when all 4 checked"] = (
        empty_form[-1] == ["txt2media", "img2img", "Video", "Audio"]
        and dict_subset == {"steps": 34, "target_tabs": ["txt2img", "video"]}
        and form_subset[-2] == ["txt2media", "Video"]
        and dict_rechecked_all == {"steps": 34}
        and touched_tabs == {"txt2img"}
        and "(txt2media)" in live_s3_out[-1]
    )
    user_presets.delete_preset("LiveTxtOnly")

    # 10. Family accordion display option (Open / Collapsed / Hidden) & accordions row equal_height=False alignment
    acc_row_props = {
        c.get("props", {}).get("elem_id"): c.get("props", {})
        for c in cfg_full["components"]
        if c.get("props", {}).get("elem_id") in {"txt2img_accordions", "img2img_accordions", "video_accordions", "audio_accordions"}
    }
    css_text = open(os.path.join(ROOT, "style.css"), encoding="utf-8").read()
    family_controls.reset()
    with mock.patch.dict(shared.opts.data, {"family_accordion_state": "Collapsed"}):
        with gr.Blocks(analytics_enabled=False):
            fc_w = gr.Slider(value=1024)
            fc_h = gr.Slider(value=1024)
            fc_cfg = gr.Slider(value=4.0)
            fc_neg = gr.Textbox(value="")
            fc_samp = gr.Dropdown(choices=["Euler"], value="Euler")
            fc_sched = gr.Dropdown(choices=["Simple"], value="Simple")
            fc_steps = gr.Slider(value=20)
            fc_c = family_controls.create(lambda s: f"fc_test_{s}", ("family",))
            family_controls.memo.state = gr.State(None)
            family_controls.bind_controls("txt2img", fc_c, fc_w, fc_h, fc_samp, fc_sched, fc_steps, fc_cfg, fc_neg)

        created_collapsed_open = fc_c.accordion.open
        fake_anima_fam = families.describe(comfy.supported_models.Anima)
        fake_anima_ms = _DummyFlowSampling()
        fake_anima_ms.set_parameters(shift=3.0, multiplier=1000)
        fake_anima_model = _DummySdModel(sd_checkpoint_info=types.SimpleNamespace(title="anima_acc.safetensors", filename="/tmp/anima_acc.safetensors"))
        fc_vals = [None] * len(family_controls.watched)
        with mock.patch.object(family_controls, "loaded", return_value=(fake_anima_model, fake_anima_fam, fake_anima_ms)):
            ref_collapsed_init = family_controls.refresh(None, *fc_vals)
            ref_collapsed_same = family_controls.refresh("anima_acc.safetensors", *fc_vals)
            shared.opts.data["family_accordion_state"] = "Hidden"
            ref_hidden = family_controls.refresh("anima_acc.safetensors", *fc_vals)
            shared.opts.data["family_accordion_state"] = "Open"
            ref_reopened = family_controls.refresh("anima_acc.safetensors", *fc_vals)
    family_controls.reset()

    checks["family_accordion_state supports Open/Collapsed/Hidden live while keeping shift active, and accordions rows disable equal_height stretch"] = (
        "family_accordion_state" in shared.opts.data_labels
        and shared.opts.data_labels["family_accordion_state"].default == "Open"
        and len(acc_row_props) == 4
        and all(p.get("equal_height") is False for p in acc_row_props.values())
        and "align-items: flex-start !important;" in css_text
        and created_collapsed_open is False
        and ref_collapsed_init[fc_c.accordion].get("visible") is True
        and ref_collapsed_init[fc_c.accordion].get("open") is False
        and "open" not in ref_collapsed_same[fc_c.accordion]
        and ref_hidden[fc_c.accordion].get("visible") is False
        and ref_hidden[fc_c.shift].get("visible") is True
        and ref_reopened[fc_c.accordion].get("visible") is True
        and ref_reopened[fc_c.accordion].get("open") is True
    )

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
