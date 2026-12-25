"""Optional UI, output and mask behavior without model weights."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def run_checks():
    import cv2
    import numpy as np
    from PIL import Image
    from modules import infotext_utils, processing, shared, shared_items, shared_state
    from modules_forge import family_controls

    for key in ("sd_modules_dropdown_use_short", "ctrl_enter_interrupt", "undo_redo", "no_spellcheck",
                "disable_modules_auto_swap", "video_player_loop", "img2img_inpaint_precise_mask", "use_live_previews_percent"):
        assert getattr(shared.opts, key) is False, key
    assert shared.opts.strip_whitespaces is True and shared.opts.sdxl_zero_neg is True
    assert shared.opts.video_profile == "Automatic" and shared.opts.video_player_auto is False and shared.opts.alpha_threshold == 0
    metadata = "Steps: 18, Sampler: Euler, CFG scale: 4, Seed: 123, Size: 640x384"
    text = "  first  \r\n\tsecond  \r\n\r\n  third  \r\n Negative prompt:   bad  \r\n  noisy  \r\n" + metadata + "\r\n\n"
    parsed = infotext_utils.parse_generation_parameters(text, [], extract_styles=False)
    assert parsed["Prompt"] == "first\nsecond\n\nthird" and parsed["Negative prompt"] == "bad\nnoisy"
    with patch.dict(shared.opts.data, strip_whitespaces=False):
        parsed = infotext_utils.parse_generation_parameters(text, [], extract_styles=False)
        assert parsed["Prompt"] == "  first  \n\tsecond  \n\n  third  "
        assert parsed["Negative prompt"] == "  bad  \n  noisy  " and parsed["Seed"] == "123"
        for separator, expected in [("", "bad"), (" ", "bad"), ("  ", " bad"), ("\t", "\tbad")]:
            raw = f"\n  cat\nNegative prompt:{separator}bad\n{metadata}"
            parsed = infotext_utils.parse_generation_parameters(raw, [], extract_styles=False)
            assert (parsed["Prompt"], parsed["Negative prompt"]) == ("\n  cat", expected)
        plain = "  {{example}}\n    indented\n\n"
        assert infotext_utils.parse_generation_parameters(plain, [], extract_styles=False)["Prompt"] == plain
        assert infotext_utils.parse_generation_parameters(metadata, [], extract_styles=False)["Prompt"] == ""
    print("PASS literal and trimmed prompts, negative delimiters, empty lines, CRLF and parameter parsing")

    assert shared.opts.quicksettings_accordion == "Off" and shared.opts.prompt_box_style == "Default"
    assert shared.opts.video_preset == "Automatic"
    assert shared.opts.reference_max_side == 0
    for key in ("txt2img_upscale_same_seed", "xyz_use_cost", "show_refiner"):
        assert getattr(shared.opts, key) is True, key
    for key in ("confirm_leave", "video_save_frames", "img2img_batch_use_original_name"):
        assert getattr(shared.opts, key) is False, key
    assert type(shared.opts.get_default("res_step")) is int and shared.opts.get_default("res_step") == 8
    assert type(shared.opts.res_step) is int and shared.opts.res_step == 8
    assert family_controls.resolution_step() == 8
    assert family_controls.resolution_step(SimpleNamespace(size_multiple=16)) == 16
    assert family_controls.resolution_step(SimpleNamespace(size_multiple=32)) == 32
    with patch.dict(shared.opts.data, res_step=32):
        assert family_controls.resolution_step(SimpleNamespace(size_multiple=16)) == 32
        assert family_controls.resolution_step(SimpleNamespace(size_multiple=64)) == 64
    with patch.dict(shared.opts.data, res_step="32"):
        assert family_controls.resolution_step(SimpleNamespace(size_multiple=16)) == 32

    import io, json as _json
    from contextlib import redirect_stderr
    from modules import options as _options, ui_settings as _ui_settings
    with tempfile.TemporaryDirectory() as _td:
        for raw_val, expected_val in [("Auto", 8), ("64", 64), (32, 32), ("invalid", 8)]:
            cfg_file = Path(_td) / "config.json"
            cfg_file.write_text(_json.dumps({"res_step": raw_val}), encoding="utf-8")
            o = _options.Options(shared.opts.data_labels, shared.opts.restricted_opts)
            buf = io.StringIO()
            with redirect_stderr(buf):
                o.load(str(cfg_file))
            assert type(o.res_step) is int and o.res_step == expected_val, (raw_val, o.res_step)
            assert "bad setting value: res_step" not in buf.getvalue(), buf.getvalue()
    import gradio as _gr
    with _gr.Blocks(analytics_enabled=False):
        rc = _ui_settings.create_setting_component("res_step")
    assert isinstance(rc, _gr.Radio) and type(rc.value) is int and rc.value == 8
    assert [v for _, v in rc.choices] == [8, 16, 32, 64, 128, 256], rc.choices

    items = ["Automatic", "None", "TE: sub/clip", "TE: alternate/clip", "TE: pack/uq", r"vae\ae", "TE: a/a + TE: b/b"]
    assert shared_items.module_choices(items) == items
    with patch.dict(shared.opts.data, sd_modules_dropdown_use_short=True):
        pairs = shared_items.module_choices(items)
        assert [value for _, value in pairs] == items
        assert [name for name, _ in pairs] == [*items[:4], "TE: uq", "ae", items[-1]]
    print("PASS defaults, family resolution and distinct TE/VAE values")

    params = {"VAE": "other.vae", "Text encoder": "TE: external", "Clip skip": "6"}
    with patch.dict(shared.opts.data, disable_modules_auto_swap=False):
        assert {"sd_vae", "sd_text_encoder"} <= {k for _, k, _ in infotext_utils.get_override_settings(params)}
    with patch.dict(shared.opts.data, disable_modules_auto_swap=True):
        assert {k for _, k, _ in infotext_utils.get_override_settings(params)} == {"CLIP_stop_at_last_layers"}
        assert infotext_utils.create_override_settings_dict(["VAE: manual.vae"])["sd_vae"] == "manual.vae"
    print("PASS ignore imported modules without blocking explicit overrides")

    with patch.dict(shared.opts.data, show_progress_every_n_steps=-1, use_live_previews_percent=False):
        assert shared_state.live_preview_interval(30) == -1
        shared.opts.data.update(use_live_previews_percent=True, show_progress_every_n_percent=.25, live_previews_enable=True)
        assert [shared_state.live_preview_interval(n) for n in (40, 12, 1, 0)] == [10, 3, 1, 1]
        state = shared_state.State()
        state.sampling_steps = 40
        with patch.object(shared, "parallel_processing_allowed", True), patch.object(state, "do_set_current_image") as draw:
            state.sampling_step = 9
            state.set_current_image()
            draw.assert_not_called()
            state.sampling_step = 10
            state.set_current_image()
            draw.assert_called_once()
            state.current_image_sampling_step = 10
            state.sampling_steps = 12
            state.sampling_step = 3
            state.set_current_image()
            assert draw.call_count == 2
            shared.opts.data["show_progress_every_n_percent"] = 1.
            state.sampling_step = 11
            state.set_current_image()
            assert draw.call_count == 2
            state.nextjob()
            assert draw.call_count == 3
    print("PASS per-pass preview interval, shorter Hires pass and end-only preview")

    p = SimpleNamespace(enable_hr=True, outpath_samples="regular", save_samples=lambda: True,
                        override_settings={"outdir_hires_samples": "hires", "save_images_before_highres_fix": True})
    with patch.object(processing.model_dirs, "validate_output_dir") as validate:
        processing._validate_processing_output_dirs(p)
        assert [args.args[0] for args in validate.call_args_list] == ["hires", "regular"]
    p.override_settings["outdir_hires_samples"] = ""
    assert processing._sample_output_dir(p) == "regular"
    p.override_settings["outdir_hires_samples"] = "hires"
    p.enable_hr = False
    assert processing._sample_output_dir(p) == "regular"
    print("PASS Hires output validation, fallback and regular paths")

    raw = np.zeros((64, 64), np.uint8)
    raw[10:40, 11:50] = 255
    mask = Image.fromarray(raw)
    old, none = processing._blur_inpaint_mask(mask, 3, 5, False)
    expected = cv2.GaussianBlur(cv2.GaussianBlur(raw, (17, 1), 3), (1, 27), 5)
    assert np.array_equal(np.asarray(old), expected) and none is None
    compat, precise = processing._blur_inpaint_mask(mask, 3, 5, True)
    reference = cv2.GaussianBlur(raw.astype(np.float32) / 255, (17, 27), 3, sigmaY=5)
    assert compat.mode == "L" and precise.dtype == np.float32
    np.testing.assert_allclose(precise, reference, atol=1e-6)
    for mode in (0, 1, 2, 3):
        resized = processing._resize_inpaint_alpha(precise, mode, (80, 72))
        assert resized.shape == (72, 80) and resized.dtype == np.float32 and 0 <= resized.min() <= resized.max() <= 1
    base = Image.new("RGB", (64, 64), (10, 20, 30))
    generated = Image.new("RGB", base.size, (220, 210, 200))
    overlay = Image.new("RGBA", base.size, (40, 40, 40, 255))
    overlay._reforge_precise_overlay = (base, precise)
    blended, original = processing.apply_overlay(generated, None, overlay)
    assert blended.getpixel((0, 0)) == base.getpixel((0, 0))
    assert blended.getpixel((26, 26)) == generated.getpixel((26, 26))
    assert original.tobytes() == generated.tobytes()
    external, _ = processing.apply_overlay(generated, None, overlay.copy())
    assert external.getpixel((26, 26)) == (40, 40, 40)
    print("PASS legacy pixels, FP32 blur, resize, blend and external overlay replacement")

    # Dynamic family dropdowns (allow_custom_value=True) restore saved UI defaults and survive initial refresh
    import json
    import gradio as gr
    from modules import ui_loadsave
    from modules_forge import families, family_controls

    with tempfile.TemporaryDirectory() as td:
        cfg_path = os.path.join(td, "ui-config.json")
        with open(cfg_path, "w", encoding="utf-8") as fh:
            json.dump({
                "customscript/family.py/txt2img/Variant/value": "Embeddings (artists)",
                "customscript/family.py/txt2img/Shift/value": 5.0,
                "customscript/family.py/txt2img/StrictDrop/value": "NotInChoices",
            }, fh)
        ls = ui_loadsave.UiLoadsave(cfg_path)
        with gr.Blocks():
            c_var = gr.Dropdown(label="Variant", choices=["None"], value="None", visible=False, allow_custom_value=True)
            c_var.custom_script_source = "family.py"
            c_shift = gr.Slider(label="Shift", minimum=0.0, maximum=100.0, step=0.01, value=0.0, visible=False)
            c_shift.custom_script_source = "family.py"
            c_strict = gr.Dropdown(label="StrictDrop", choices=["A", "B"], value="A", allow_custom_value=False)
            c_strict.custom_script_source = "family.py"
            ls.add_component("txt2img/Variant", c_var)
            ls.add_component("txt2img/Shift", c_shift)
            ls.add_component("txt2img/StrictDrop", c_strict)

        assert c_var.value == "Embeddings (artists)", f"expected restored Variant, got {c_var.value!r}"
        assert getattr(c_var, "_ui_config_restored", False) is True
        assert c_var.preprocess("Embeddings (artists)") == "Embeddings (artists)"
        assert c_shift.value == 5.0 and getattr(c_shift, "_ui_config_restored", False) is True
        assert c_strict.value == "A" and not getattr(c_strict, "_ui_config_restored", False)

        # Verify family_controls.refresh preserves saved Variant & Shift on initial load for MOSSImage,
        # falls back cleanly for incompatible families (Krea2), and still resets on mid-session checkpoint switches.
        saved_tabs = dict(family_controls.tabs)
        saved_watched = list(family_controls.watched)
        saved_state = family_controls.memo.state
        try:
            family_controls.reset()
            with gr.Blocks():
                family_controls.memo.state = gr.State(value=None)
                fc = family_controls.create(lambda s: f"t_{s}", ("family", "mosstard"), defer_guidance=False)
                w = gr.Slider(64, 2048, value=1024)
                h = gr.Slider(64, 2048, value=1024)
                s = gr.Dropdown(choices=["Euler"], value="Euler")
                sc = gr.Dropdown(choices=["Simple"], value="Simple")
                st = gr.Slider(1, 100, value=25)
                cfg = gr.Slider(1, 30, value=2.5)
                neg = gr.Textbox(value="")
                se = gr.Checkbox(value=False)
                # Simulate UiLoadsave restoring saved Variant & Shift onto the real family controls
                fc.variant.value = "Embeddings (artists)"
                fc.variant._ui_config_restored = True
                fc.shift.value = 5.0
                fc.shift._ui_config_restored = True
                family_controls.bind_controls("txt2img", fc, w, h, s, sc, st, cfg, neg, seed_extra=se)

            import comfy.model_sampling
            import comfy.supported_models
            by_name = {m.__name__: m for m in comfy.supported_models.models}
            moss_fam = families.describe(by_name["MOSSImage"])
            krea_fam = families.describe(by_name["Krea2"])
            moss_info = SimpleNamespace(filename="/tmp/moss_image_sft_bf16.safetensors", title="moss_image_sft_bf16.safetensors")
            krea_info = SimpleNamespace(filename="/tmp/krea2_turbo.safetensors", title="krea2_turbo.safetensors")
            moss_sampling = comfy.model_sampling.ModelSamplingDiscreteFlow()
            moss_sampling.set_parameters(shift=3.0, multiplier=1000.0)
            krea_sampling = comfy.model_sampling.ModelSamplingDiscreteFlow()
            krea_sampling.set_parameters(shift=1.15, multiplier=1.0)

            watched_vals = [getattr(comp, "value", None) for comp in family_controls.watched]

            # 1) Initial load on MOSSImage base preserves saved Variant="Embeddings (artists)" and Shift=5.0
            with patch.object(family_controls, "_resolve_active_checkpoint", return_value=(None, moss_info, moss_fam, moss_sampling)), \
                 patch.object(family_controls, "_mosstard_state", return_value=(True, ["Off", "kromoss.safetensors"], "Off")):
                out_init = family_controls.refresh(None, *watched_vals)
                out_init_ui = family_controls.refresh_ui(None, *watched_vals)
            assert out_init[fc.variant]["value"] == "Embeddings (artists)", out_init[fc.variant]
            assert out_init_ui[fc.variant]["value"] == "Embeddings (artists)", out_init_ui[fc.variant]
            assert "value" not in out_init[fc.shift], f"saved Shift should not be clobbered on initial load: {out_init[fc.shift]}"

            # 2) Alias ("mosstard") in ui-config resolves cleanly to canonical "Embeddings (artists)"
            fc.variant.value = "mosstard"
            watched_alias = [getattr(comp, "value", None) for comp in family_controls.watched]
            with patch.object(family_controls, "_resolve_active_checkpoint", return_value=(None, moss_info, moss_fam, moss_sampling)), \
                 patch.object(family_controls, "_mosstard_state", return_value=(True, ["Off"], "Off")):
                out_alias = family_controls.refresh(None, *watched_alias)
            assert out_alias[fc.variant]["value"] == "Embeddings (artists)", out_alias[fc.variant]

            # 3) Incompatible saved Variant ("Embeddings (artists)") falls back cleanly to auto-detected "turbo" on Krea2
            fc.variant.value = "Embeddings (artists)"
            watched_krea = [getattr(comp, "value", None) for comp in family_controls.watched]
            with patch.object(family_controls, "_resolve_active_checkpoint", return_value=(None, krea_info, krea_fam, krea_sampling)):
                out_krea_init = family_controls.refresh(None, *watched_krea)
            assert out_krea_init[fc.variant]["value"] == "turbo", out_krea_init[fc.variant]

            # 4) Mid-session checkpoint switch (is_initial=False, fresh=True) still resets Variant & Shift to new model defaults
            prev_state = out_init_ui[family_controls.memo.state]
            moss_info2 = SimpleNamespace(filename="/tmp/moss_image_v2.safetensors", title="moss_image_v2.safetensors")
            with patch.object(family_controls, "_resolve_active_checkpoint", return_value=(None, moss_info2, moss_fam, moss_sampling)), \
                 patch.object(family_controls, "_mosstard_state", return_value=(True, ["Off"], "Off")):
                out_switch = family_controls.refresh(prev_state, *watched_vals)
            assert out_switch[fc.variant]["value"] == "None", out_switch[fc.variant]
            assert out_switch[fc.shift]["value"] == 3.0, out_switch[fc.shift]
        finally:
            family_controls.reset()
            family_controls.tabs.update(saved_tabs)
            family_controls.watched.extend(saved_watched)
            family_controls.memo.state = saved_state
    print("PASS dynamic family dropdown ui-config restore and initial refresh preservation")


def test_ui_preferences():
    subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, check=True)


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [str(ROOT / "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        import modules.processing
        run_checks()
    print("OK")
