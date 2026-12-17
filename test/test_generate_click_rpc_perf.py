import importlib
import os
import subprocess
import sys
import tempfile
import traceback
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CN_ROOT = os.path.join(ROOT, "extensions-builtin", "sd_forge_controlnet")
PRE_ROOT = os.path.join(ROOT, "extensions-builtin", "forge_legacy_preprocessors")
ADETAILER_ROOT = os.path.join(os.path.dirname(ROOT), "ext-forks", "ADetailer-reForge")
ADETAILER_CHECK_COUNT = 9


def _block_fns(demo):
    fns = getattr(demo, "fns", [])
    return list(fns.values()) if isinstance(fns, dict) else list(fns)


def _check_controlnet():
    import gradio as gr
    import numpy as np
    from gradio.state_holder import SessionState
    from modules import scripts
    from lib_controlnet import external_code
    from lib_controlnet.enums import (
        ControlNetUnionControlType,
        HiResFixOption,
        InputMode,
    )
    from lib_controlnet.controlnet_ui.controlnet_ui_group import ControlNetUiGroup

    ControlNetUiGroup.reset()
    orig_basedir = scripts.current_basedir
    checks = {}

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            scripts.current_basedir = tmpdir
            default_unit = external_code.ControlNetUnit(
                enabled=False, module="None", model="None"
            )

            with gr.Blocks() as demo:
                t2i_btn = gr.Button("Generate", elem_id="txt2img_generate")
                i2i_btn = gr.Button("Generate", elem_id="img2img_generate")
                t2i_w = gr.Slider(64, 2048, value=512, elem_id="txt2img_width")
                t2i_h = gr.Slider(64, 2048, value=512, elem_id="txt2img_height")
                i2i_w = gr.Slider(64, 2048, value=512, elem_id="img2img_width")
                i2i_h = gr.Slider(64, 2048, value=512, elem_id="img2img_height")

                ControlNetUiGroup.a1111_context.txt2img_submit_button = t2i_btn
                ControlNetUiGroup.a1111_context.img2img_submit_button = i2i_btn
                ControlNetUiGroup.a1111_context.txt2img_w_slider = t2i_w
                ControlNetUiGroup.a1111_context.txt2img_h_slider = t2i_h
                ControlNetUiGroup.a1111_context.img2img_w_slider = i2i_w
                ControlNetUiGroup.a1111_context.img2img_h_slider = i2i_h

                t2i_group = ControlNetUiGroup(
                    is_img2img=False, default_unit=default_unit, photopea=None, tabname="txt2img"
                )
                t2i_unit = t2i_group.render("ControlNet-0", "txt2img_controlnet")

                i2i_group = ControlNetUiGroup(
                    is_img2img=True, default_unit=default_unit, photopea=None, tabname="img2img"
                )
                i2i_unit = i2i_group.render("ControlNet-0", "img2img_controlnet")

                ControlNetUiGroup.register_input_mode_sync([t2i_group, i2i_group])

            fns = _block_fns(demo)

            # 1) ZERO .click listeners wired onto txt2img/img2img submit buttons
            submit_clicks = [
                bf
                for bf in fns
                if any(
                    tid in (t2i_btn._id, i2i_btn._id) and ev == "click"
                    for tid, ev in bf.targets
                )
            ]
            checks["ControlNet wires zero .click listeners onto submit_button"] = (
                len(submit_clicks) == 0
            )

            # 2) render() still returns gr.State(ControlNetUnit)
            checks["ControlNet render() returns gr.State holding ControlNetUnit"] = (
                isinstance(t2i_unit, gr.State)
                and isinstance(t2i_unit.value, external_code.ControlNetUnit)
                and isinstance(i2i_unit, gr.State)
                and isinstance(i2i_unit.value, external_code.ControlNetUnit)
                and t2i_unit.value is not i2i_unit.value
            )

            # 3) Exactly 1 consolidated create_unit dependency per unit (instead of ~30)
            t2i_create = [
                bf
                for bf in fns
                if getattr(bf.fn, "__name__", "") == "create_unit"
                and bf.outputs == [t2i_unit]
            ]
            i2i_create = [
                bf
                for bf in fns
                if getattr(bf.fn, "__name__", "") == "create_unit"
                and bf.outputs == [i2i_unit]
            ]
            checks["ControlNet creates 1 consolidated create_unit dep per unit"] = (
                len(t2i_create) == 1 and len(i2i_create) == 1
            )

            bf_t2i = t2i_create[0]
            expected_t2i_trigger_ids = [
                t2i_group.input_mode._id,
                t2i_group.use_preview_as_input._id,
                t2i_group.batch_image_dir._id,
                t2i_group.batch_mask_dir._id,
                t2i_group.batch_input_gallery.input_gallery._id,
                t2i_group.batch_mask_gallery.input_gallery._id,
                t2i_group.multi_inputs_gallery.input_gallery._id,
                t2i_group.generated_image.background._id,
                t2i_group.mask_image.background._id,
                t2i_group.mask_image.foreground._id,
                t2i_group.hr_option._id,
                t2i_group.enabled._id,
                t2i_group.module._id,
                t2i_group.model._id,
                t2i_group.weight._id,
                t2i_group.image.background._id,
                t2i_group.image.foreground._id,
                t2i_group.resize_mode._id,
                t2i_group.processor_res._id,
                t2i_group.threshold_a._id,
                t2i_group.threshold_b._id,
                t2i_group.guidance_start._id,
                t2i_group.guidance_end._id,
                t2i_group.pixel_perfect._id,
                t2i_group.control_mode._id,
                t2i_group.advanced_weighting._id,
                t2i_group.ipa_block_weight._id,
                t2i_group.union_control_type._id,
                t2i_group.dummy_gradio_update_trigger._id,
            ]
            t2i_target_ids = [tid for tid, _ in bf_t2i.targets]
            t2i_target_events = {ev for _, ev in bf_t2i.targets}
            checks["ControlNet create_unit uses queue=False, show_progress=hidden, trigger_mode=always_last"] = (
                bf_t2i.queue is False
                and bf_t2i.show_progress == "hidden"
                and bf_t2i.trigger_mode == "always_last"
            )
            checks["ControlNet create_unit targets all 29 widgets on .change without duplicate IDs"] = (
                len(bf_t2i.targets) == len(expected_t2i_trigger_ids) == 29
                and set(t2i_target_ids) == set(expected_t2i_trigger_ids)
                and len(set(t2i_target_ids)) == len(t2i_target_ids)
                and t2i_target_events == {"change"}
            )

            # 4) Verify Gradio tracks input_mode gr.State changes when switching tabs
            batch_tab_dep = next(
                bf
                for bf in fns
                if any(tid == t2i_group.batch_tab._id and ev == "select" for tid, ev in bf.targets)
            )
            session_state = SessionState(demo)
            tracked_ids, _ = demo.get_state_ids_to_track(batch_tab_dep, session_state)
            checks["ControlNet tab select tracks input_mode gr.State changes for create_unit"] = (
                t2i_group.input_mode._id in tracked_ids
            )

            # 5) Functional create_unit check: edits, canvas RGBA image+mask, clear, gallery, programmatic paste/preset fields
            bg_rgba = np.zeros((16, 16, 4), dtype=np.uint8)
            bg_rgba[:, :, 0] = 200
            bg_rgba[:, :, 3] = 255
            fg_rgba = np.zeros((16, 16, 4), dtype=np.uint8)
            fg_rgba[4:8, 4:8, 3] = 180

            sample_args = [
                InputMode.MERGE,
                False,
                "/tmp/in",
                "/tmp/mask",
                [("/tmp/a.png", None)],
                [("/tmp/m.png", None)],
                [("/tmp/u1.png", None), ("/tmp/u2.png", None)],
                None,
                None,
                None,
                HiResFixOption.HIGH_RES_ONLY.value,
                True,
                "canny",
                "control_v11p_sd15_canny [abcd]",
                0.75,
                bg_rgba,
                fg_rgba,
                external_code.ResizeMode.OUTER_FIT.value,
                512,
                100.0,
                200.0,
                0.1,
                0.9,
                True,
                external_code.ControlMode.PROMPT.value,
                None,
                "1,1,1",
                ControlNetUnionControlType.HARD_EDGE.value,
            ]
            unit_obj = bf_t2i.fn(*sample_args)
            checks["ControlNet create_unit builds ControlNetUnit from edits, canvas, gallery, and pasted/preset values"] = (
                isinstance(unit_obj, external_code.ControlNetUnit)
                and unit_obj.enabled is True
                and unit_obj.input_mode is InputMode.MERGE
                and unit_obj.module == "canny"
                and unit_obj.model == "control_v11p_sd15_canny [abcd]"
                and unit_obj.weight == 0.75
                and unit_obj.processor_res == 512
                and unit_obj.threshold_a == 100.0
                and unit_obj.threshold_b == 200.0
                and unit_obj.guidance_start == 0.1
                and unit_obj.guidance_end == 0.9
                and unit_obj.pixel_perfect is True
                and unit_obj.resize_mode is external_code.ResizeMode.OUTER_FIT
                and unit_obj.control_mode is external_code.ControlMode.PROMPT
                and unit_obj.hr_option is HiResFixOption.HIGH_RES_ONLY
                and unit_obj.union_control_type is ControlNetUnionControlType.HARD_EDGE
                and unit_obj.ipa_block_weight == "1,1,1"
                and unit_obj.image is not None
                and unit_obj.image["image"].shape == (16, 16, 3)
                and int(unit_obj.image["image"][0, 0, 0]) == 200
                and int(unit_obj.image["mask"][5, 5, 0]) == 180
                and unit_obj.multi_inputs_gallery == [{"name": "/tmp/u1.png"}, {"name": "/tmp/u2.png"}]
            )

            # Canvas clear sets unit.image back to None
            cleared_args = list(sample_args)
            cleared_args[15] = None
            cleared_args[16] = None
            cleared_unit = bf_t2i.fn(*cleared_args)
            checks["ControlNet create_unit clears unit.image when canvas background is None"] = (
                cleared_unit.image is None
            )

            # 6) Consolidated register_clear_preview() dependency (1 per unit instead of 7/8)
            t2i_clear = [
                bf
                for bf in fns
                if getattr(bf.fn, "__name__", "") == "clear_preview"
                and bf.outputs == [t2i_group.use_preview_as_input, t2i_group.generated_image.background]
            ]
            i2i_clear = [
                bf
                for bf in fns
                if getattr(bf.fn, "__name__", "") == "clear_preview"
                and bf.outputs == [i2i_group.use_preview_as_input, i2i_group.generated_image.background]
            ]
            t2i_clear_expected = {
                (t2i_group.pixel_perfect._id, "change"),
                (t2i_group.module._id, "change"),
                (t2i_group.image.background._id, "change"),
                (t2i_group.image.foreground._id, "change"),
                (t2i_group.processor_res._id, "release"),
                (t2i_group.threshold_a._id, "release"),
                (t2i_group.threshold_b._id, "release"),
            }
            i2i_clear_expected = {
                (i2i_group.pixel_perfect._id, "change"),
                (i2i_group.module._id, "change"),
                (i2i_group.image.background._id, "change"),
                (i2i_group.image.foreground._id, "change"),
                (i2i_group.processor_res._id, "release"),
                (i2i_group.threshold_a._id, "release"),
                (i2i_group.threshold_b._id, "release"),
                (i2i_group.upload_independent_img_in_img2img._id, "change"),
            }
            checks["ControlNet register_clear_preview creates 1 consolidated dep per unit with expected targets"] = (
                len(t2i_clear) == 1
                and len(i2i_clear) == 1
                and set(t2i_clear[0].targets) == t2i_clear_expected
                and set(i2i_clear[0].targets) == i2i_clear_expected
                and t2i_clear[0].queue is False
                and t2i_clear[0].show_progress == "hidden"
                and t2i_clear[0].trigger_mode == "always_last"
            )
    finally:
        scripts.current_basedir = orig_basedir
        ControlNetUiGroup.reset()

    return checks


def _check_adetailer():
    import gradio as gr
    from gradio.state_holder import SessionState
    from modules.shared import opts

    if ADETAILER_ROOT not in sys.path:
        sys.path.insert(0, ADETAILER_ROOT)

    from lib_adetailer import ui as ad_ui
    from lib_adetailer.args import ALL_ARGS, ADetailerArgs

    checks = {}
    orig_ad_ui_defaults = opts.data.get("ad_ui_defaults", None)
    had_ad_ui_defaults = "ad_ui_defaults" in opts.data
    orig_attr_exists = hasattr(opts, "ad_ui_defaults")
    orig_attr_val = getattr(opts, "ad_ui_defaults", False)
    orig_range_slider = ad_ui.RangeSlider

    def _set_ad_ui_defaults(val: bool):
        opts.data["ad_ui_defaults"] = val
        setattr(opts, "ad_ui_defaults", val)

    try:
        # 1) Default opts.ad_ui_defaults = False, normal RangeSlider mode
        _set_ad_ui_defaults(False)
        with gr.Blocks() as demo:
            t2i_btn = gr.Button("Generate", elem_id="txt2img_generate")
            i2i_btn = gr.Button("Generate", elem_id="img2img_generate")
            info = ad_ui.WebuiInfo(
                ad_model_list=["face_yolov8n.pt", "hand_yolov8n.pt"],
                sampler_names=["Euler"],
                scheduler_names=["Automatic"],
                t2i_button=t2i_btn,
                i2i_button=i2i_btn,
                checkpoints_list=["ckptA.safetensors"],
                modules_list=["clip_l.safetensors"],
                vae_list=["Automatic", "None"],
            )
            t2i_state, _ = ad_ui._ui_group(n=0, is_img2img=False, webui_info=info)
            i2i_state, _ = ad_ui._ui_group(n=1, is_img2img=True, webui_info=info)

        fns = _block_fns(demo)

        # ZERO .click listeners onto target_button
        button_clicks = [
            bf
            for bf in fns
            if any(
                tid in (t2i_btn._id, i2i_btn._id) and ev == "click"
                for tid, ev in bf.targets
            )
        ]
        checks["ADetailer wires zero .click listeners onto target_button"] = (
            len(button_clicks) == 0
        )

        # Exactly 1 consolidated state-sync dependency per tab (instead of 41)
        t2i_sync = [
            bf
            for bf in fns
            if bf.fn is ad_ui.on_tab_change and bf.outputs == [t2i_state]
        ]
        i2i_sync = [
            bf
            for bf in fns
            if bf.fn is ad_ui.on_tab_change and bf.outputs == [i2i_state]
        ]
        legacy_per_widget = [
            bf
            for bf in fns
            if getattr(bf.fn, "func", None) is ad_ui.on_widget_change
        ]
        checks["ADetailer creates 1 consolidated on_tab_change dep per tab and 0 per-widget deps"] = (
            len(t2i_sync) == 1
            and len(i2i_sync) == 1
            and len(legacy_per_widget) == 0
        )

        bf_sync = t2i_sync[0]
        sync_target_ids = [tid for tid, _ in bf_sync.targets]
        sync_target_events = {ev for _, ev in bf_sync.targets}
        checks["ADetailer consolidated dep covers all ALL_ARGS widgets with queue=False, show_progress=hidden, trigger_mode=always_last"] = (
            len(bf_sync.targets) == len(ALL_ARGS.attrs)
            and len(set(sync_target_ids)) == len(ALL_ARGS.attrs)
            and sync_target_events == {"change"}
            and len(bf_sync.inputs) == len(ALL_ARGS.attrs) + 1
            and bf_sync.inputs[0] is t2i_state
            and bf_sync.queue is False
            and bf_sync.show_progress == "hidden"
            and bf_sync.trigger_mode == "always_last"
        )

        # do_not_save_to_config is preserved when ad_ui_defaults=False
        tab_widgets = bf_sync.inputs[1:]
        checks["ADetailer sets do_not_save_to_config=True on all tab widgets when ad_ui_defaults is False"] = (
            all(getattr(comp, "do_not_save_to_config", False) is True for comp in tab_widgets)
        )

        # Initial UI state carries () sentinel => is_api == False
        init_dict = t2i_state.value
        init_parsed = ADetailerArgs(**init_dict)
        checks["ADetailer state_init includes () sentinel making is_api=False for UI runs"] = (
            "is_api" in init_dict
            and type(init_dict["is_api"]) is tuple
            and init_dict["is_api"] == ()
            and init_parsed.is_api is False
        )

        # on_tab_change updates values cleanly on a fresh dict and preserves is_api=() sentinel
        new_values = [comp.value for comp in tab_widgets]
        model_idx = ALL_ARGS.attrs.index("ad_model")
        conf_idx = ALL_ARGS.attrs.index("ad_confidence")
        prompt_idx = ALL_ARGS.attrs.index("ad_prompt")
        new_values[model_idx] = "face_yolov8n.pt"
        new_values[conf_idx] = 0.65
        new_values[prompt_idx] = "detailed face"

        before_snapshot = dict(init_dict)
        updated_dict = ad_ui.on_tab_change(init_dict, *new_values)
        updated_parsed = ADetailerArgs(**updated_dict)
        checks["ADetailer on_tab_change updates all attrs on a fresh dict and preserves is_api=False"] = (
            updated_dict is not init_dict
            and init_dict == before_snapshot
            and updated_dict["is_api"] == ()
            and type(updated_dict["is_api"]) is tuple
            and updated_parsed.is_api is False
            and updated_parsed.ad_model == "face_yolov8n.pt"
            and updated_parsed.ad_confidence == 0.65
            and updated_parsed.ad_prompt == "detailed face"
        )

        # Backwards-compatible exports on_widget_change and on_generate keep working and preserve sentinel
        wc_dict = ad_ui.on_widget_change(init_dict, "hand_yolov8n.pt", attr="ad_model")
        gen_dict = ad_ui.on_generate(init_dict, *new_values)
        checks["ADetailer retains compatible on_widget_change and on_generate exports"] = (
            ADetailerArgs(**wc_dict).ad_model == "hand_yolov8n.pt"
            and ADetailerArgs(**wc_dict).is_api is False
            and ADetailerArgs(**gen_dict).ad_model == "face_yolov8n.pt"
            and ADetailerArgs(**gen_dict).is_api is False
        )

        # API dict inputs (no tuple sentinel, even with JSON-legal values) still yield is_api == True
        checks["ADetailer API dict inputs still evaluate to is_api=True"] = (
            ADetailerArgs(**{"ad_model": "face_yolov8n.pt"}).is_api is True
            and ADetailerArgs(**{"ad_model": "face_yolov8n.pt", "is_api": False}).is_api is True
            and ADetailerArgs(**{"ad_model": "face_yolov8n.pt", "is_api": []}).is_api is True
        )

        # 2) Fallback path when RangeSlider is None (uses guidance_sliders + gr.State)
        ad_ui.RangeSlider = None
        _set_ad_ui_defaults(True)
        with gr.Blocks() as demo_fallback:
            fb_btn = gr.Button("Generate", elem_id="txt2img_generate")
            fb_info = ad_ui.WebuiInfo(
                ad_model_list=["face_yolov8n.pt"],
                sampler_names=["Euler"],
                scheduler_names=["Automatic"],
                t2i_button=fb_btn,
                i2i_button=fb_btn,
                checkpoints_list=["ckptA.safetensors"],
                modules_list=[],
                vae_list=["Automatic"],
            )
            fb_state, _ = ad_ui._ui_group(n=0, is_img2img=False, webui_info=fb_info)

        fb_fns = _block_fns(demo_fallback)
        fb_sync = [bf for bf in fb_fns if bf.fn is ad_ui.on_tab_change and bf.outputs == [fb_state]]
        fb_widgets = fb_sync[0].inputs[1:]
        gse_idx = ALL_ARGS.attrs.index("ad_controlnet_guidance_start_end")
        gse_comp = fb_widgets[gse_idx]
        slider_to_gse_deps = [bf for bf in fb_fns if bf.outputs == [gse_comp]]
        fb_session = SessionState(demo_fallback)
        tracked_gse, _ = demo_fallback.get_state_ids_to_track(slider_to_gse_deps[0], fb_session)
        checks["ADetailer RangeSlider=None fallback wires guidance gr.State.change and tracks state updates"] = (
            len(fb_sync) == 1
            and isinstance(gse_comp, gr.State)
            and (gse_comp._id, "change") in fb_sync[0].targets
            and gse_comp._id in tracked_gse
            and not any(getattr(comp, "do_not_save_to_config", False) for comp in fb_widgets)
        )
    finally:
        ad_ui.RangeSlider = orig_range_slider
        if had_ad_ui_defaults:
            opts.data["ad_ui_defaults"] = orig_ad_ui_defaults
        else:
            opts.data.pop("ad_ui_defaults", None)
        if orig_attr_exists:
            setattr(opts, "ad_ui_defaults", orig_attr_val)
        elif hasattr(opts, "ad_ui_defaults"):
            delattr(opts, "ad_ui_defaults")

    return checks


def run_checks():
    paths = [ROOT, PRE_ROOT, CN_ROOT]
    adetailer_pkg_dir = os.path.join(ADETAILER_ROOT, "lib_adetailer")
    has_adetailer = os.path.isdir(adetailer_pkg_dir)
    if has_adetailer:
        paths.append(ADETAILER_ROOT)
    for path in paths:
        if path not in sys.path:
            sys.path.insert(0, path)

    importlib.import_module("modules.gradio_extensions")
    checks = {}
    try:
        try:
            checks.update(_check_controlnet())
        except Exception as exc:
            checks[f"ControlNet RPC checks: raised {type(exc).__name__}: {exc}"] = False
            traceback.print_exc()
        if has_adetailer:
            try:
                checks.update(_check_adetailer())
            except Exception as exc:
                checks[f"ADetailer RPC checks: raised {type(exc).__name__}: {exc}"] = False
                traceback.print_exc()
        else:
            print(f"SKIP ({ADETAILER_CHECK_COUNT} ADetailer checks omitted): missing {adetailer_pkg_dir}")
    finally:
        for name, ok in checks.items():
            print(f"{'ok  ' if ok else 'FAIL'} {name}")

    failed = [name for name, ok in checks.items() if not ok]
    return len(failed)


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [
            os.path.join(ROOT, "launch.py"),
            "--always-cpu",
            "--skip-torch-cuda-test",
            "--skip-prepare-environment",
            "--data-dir",
            data,
            "--no-download-sd-model",
        ]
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


def test_generate_click_rpc_perf():
    proc = subprocess.run(
        [sys.executable, "-I", "-B", __file__],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0 and proc.stdout.strip().splitlines()[-1:] == ["OK"], (
        proc.stdout + "\n" + proc.stderr
    )


if __name__ == "__main__":
    sys.exit(main())
