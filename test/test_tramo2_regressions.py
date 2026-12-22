import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def run_checks():
    import gradio as gr
    import numpy as np
    import torch
    from fastapi import HTTPException
    from PIL import Image

    from modules import (
        extensions,
        paths,
        scripts,
        sd_models,
        sd_samplers_common,
        sd_vae_approx,
        shared,
        shared_options,
        ui_components,
        ui_extensions,
        ui_extra_networks,
        ui_prompt_styles,
        ui_settings,
        ui_toprow,
    )
    from modules.api import api as api_mod
    from modules.processing_scripts import refiner as refiner_mod
    from modules.textual_inversion import textual_inversion as ti_mod
    from modules_forge import family_controls, media, user_presets

    cn_root = os.path.join(ROOT, "extensions-builtin", "sd_forge_controlnet")
    preproc_root = os.path.join(ROOT, "extensions-builtin", "forge_legacy_preprocessors")
    for ext_dir in (preproc_root, cn_root):
        if ext_dir not in sys.path:
            sys.path.insert(0, ext_dir)
    from lib_controlnet import enums as cn_enums
    from lib_controlnet import external_code as cn_ext
    from lib_controlnet import global_state as cn_gs
    from scripts import controlnet as cn_script_mod

    checks = {}

    # 1. get-single-card returns 404 for missing page/name without polluting page.items
    class DummyPage:
        name = "lora"
        def __init__(self):
            self.items = {}
        def create_item(self, name, enable_filter=False):
            return None
        def read_user_metadata(self, item, use_cache=False):
            raise AssertionError("should not read metadata for None item")
        def create_item_html(self, tabname, item, template):
            raise AssertionError("should not render None item")

    dummy_page = DummyPage()
    with mock.patch.object(ui_extra_networks, "extra_pages", [dummy_page]):
        st_page = st_item = None
        try:
            ui_extra_networks.get_single_card(page="missing_page", tabname="txt2img", name="x")
        except HTTPException as exc:
            st_page = exc.status_code
        try:
            ui_extra_networks.get_single_card(page="lora", tabname="txt2img", name="missing_item")
        except HTTPException as exc:
            st_item = exc.status_code
    checks["#1 get_single_card returns 404 on missing page/item without polluting page.items"] = (
        st_page == 404 and st_item == 404 and "missing_item" not in dummy_page.items
    )

    # 2. Corrupt video raises ValueError in media.read_video and 422 in /sdapi/v1/upscale/run
    read_vid_err = None
    try:
        media.read_video(io.BytesIO(b"not a valid video container at all"))
    except Exception as exc:
        read_vid_err = type(exc)
    corrupt_b64 = base64.b64encode(b"corrupt-video-bytes").decode("ascii")
    dummy_api = object.__new__(api_mod.Api)
    upscale_status = None
    try:
        dummy_api.upscale_run_api({"tool": "seedvr2", "video": corrupt_b64})
    except HTTPException as exc:
        upscale_status = exc.status_code
    # Also test invalid fps on image input
    png_buf = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(png_buf, format="PNG")
    img_b64 = base64.b64encode(png_buf.getvalue()).decode("ascii")
    fps_status = None
    try:
        dummy_api.upscale_run_api({"tool": "seedvr2", "image": img_b64, "fps": -5})
    except HTTPException as exc:
        fps_status = exc.status_code
    checks["#2 corrupt video and invalid fps return ValueError / HTTP 422"] = (
        read_vid_err is ValueError and upscale_status == 422 and fps_status == 422
    )

    # 4 & 5. ControlNet API image dict RGBA/mask, legacy input_image/mask, model without [hash], 422 on all-failed API units
    rgba_buf = io.BytesIO()
    Image.new("RGBA", (16, 16), (10, 20, 30, 128)).save(rgba_buf, format="PNG")
    rgba_b64 = base64.b64encode(rgba_buf.getvalue()).decode("ascii")
    mask_buf = io.BytesIO()
    Image.new("L", (16, 16), 255).save(mask_buf, format="PNG")
    mask_b64 = base64.b64encode(mask_buf.getvalue()).decode("ascii")

    u_dict = cn_ext.ControlNetUnit.from_dict({
        "enabled": True,
        "image": {"image": rgba_b64, "mask": mask_b64},
    })
    u_legacy = cn_ext.ControlNetUnit.from_dict({
        "enabled": True,
        "input_image": img_b64,
        "mask": mask_b64,
    })
    checks["#4/#5 ControlNetUnit.from_dict decodes image dict preserving RGBA/2D mask and legacy input_image/mask"] = (
        isinstance(u_dict.image, dict)
        and u_dict.image["image"].shape == (16, 16, 4)
        and u_dict.image["mask"].shape == (16, 16)
        and isinstance(u_legacy.image, dict)
        and u_legacy.image["image"].shape == (8, 8, 3)
        and u_legacy.image["mask"].shape == (16, 16)
    )

    fake_cn_map = {
        "None": None,
        "ioclab_sd15_recolor [12345678]": "/models/ControlNet/ioclab_sd15_recolor.safetensors",
        "dup_model [11111111]": "/models/ControlNet/a/dup_model.safetensors",
        "dup_model [22222222]": "/models/ControlNet/b/dup_model.safetensors",
    }
    with mock.patch.object(cn_gs, "controlnet_filename_dict", fake_cn_map):
        r_stem = cn_gs.resolve_controlnet_name("ioclab_sd15_recolor")
        r_file = cn_gs.resolve_controlnet_name("ioclab_sd15_recolor.safetensors")
        r_exact = cn_gs.resolve_controlnet_name("ioclab_sd15_recolor [12345678]")
        r_ambig = cn_gs.resolve_controlnet_name("dup_model")
        r_missing = cn_gs.resolve_controlnet_name("missing_cn")
    checks["#5 resolve_controlnet_name resolves unique stem/filename and leaves ambiguous/missing unchanged"] = (
        r_stem == "ioclab_sd15_recolor [12345678]"
        and r_file == "ioclab_sd15_recolor [12345678]"
        and r_exact == "ioclab_sd15_recolor [12345678]"
        and r_ambig == "dup_model"
        and r_missing == "missing_cn"
    )

    # Verify API all-failed -> HTTPException(422) propagates through ScriptRunner.process, while UI / mixed stay 200
    cn_script = cn_script_mod.ControlNetForForgeOfficial()
    cn_script.args_from = 0
    cn_script.args_to = 2
    bad_unit = cn_ext.ControlNetUnit(enabled=True, module="canny", model="nonexistent_model")
    good_unit = cn_ext.ControlNetUnit(enabled=True, module="none", model="None")

    runner = scripts.ScriptRunner()
    runner.alwayson_scripts = [cn_script]
    runner.ordered_callbacks = lambda method_name: [types.SimpleNamespace(callback=cn_script)] if method_name == "process" else []

    def make_dummy_p(is_api, units):
        return types.SimpleNamespace(
            is_api=is_api,
            sd_model=types.SimpleNamespace(),
            extra_generation_params={},
            script_args=list(units),
        )

    api_all_fail_status = None
    with mock.patch.object(cn_script_mod.native_pipeline, "applies", return_value=False), \
         mock.patch.object(cn_script, "patch_problem", return_value=None), \
         mock.patch.object(cn_script, "process_unit_after_click_generate", side_effect=FileNotFoundError("missing")):
        try:
            runner.process(make_dummy_p(True, [bad_unit]))
        except HTTPException as exc:
            api_all_fail_status = exc.status_code

    ui_all_fail_ok = True
    with mock.patch.object(cn_script_mod.native_pipeline, "applies", return_value=False), \
         mock.patch.object(cn_script, "patch_problem", return_value=None), \
         mock.patch.object(cn_script, "process_unit_after_click_generate", side_effect=FileNotFoundError("missing")):
        try:
            runner.process(make_dummy_p(False, [bad_unit]))
        except Exception:
            ui_all_fail_ok = False

    api_mixed_ok = True
    call_n = {"n": 0}
    def mixed_side_effect(*a, **kw):
        call_n["n"] += 1
        if call_n["n"] == 1:
            raise FileNotFoundError("missing")
    with mock.patch.object(cn_script_mod.native_pipeline, "applies", return_value=False), \
         mock.patch.object(cn_script, "patch_problem", return_value=None), \
         mock.patch.object(cn_script, "process_unit_after_click_generate", side_effect=mixed_side_effect):
        try:
            runner.process(make_dummy_p(True, [bad_unit, good_unit]))
        except Exception:
            api_mixed_ok = False

    checks["#5 ScriptRunner.process propagates 422 when all API ControlNet units fail, keeps mixed/UI non-fatal"] = (
        api_all_fail_status == 422 and ui_all_fail_ok and api_mixed_ok
    )

    # 6. InputAccordion preserves elem_classes + adds input-accordion-unlinked
    with gr.Blocks():
        acc = ui_components.InputAccordion(False, label="ControlNet Unit 0", elem_classes=["cnet-unit-enabled-accordion"], unlinked=True)
    checks["#6 InputAccordion preserves caller elem_classes and adds input-accordion-unlinked"] = (
        "input-accordion" in acc.accordion.elem_classes
        and "input-accordion-unlinked" in acc.accordion.elem_classes
        and "cnet-unit-enabled-accordion" in acc.accordion.elem_classes
    )

    # 7. Union ControlNet filtered by ControlNetUnionControlType (Blur in, Recolor/IP-Adapter/Sketch out)
    fake_names = [
        "None",
        "controlnet++_union_sdxl [11111111]",
        "ioclab_sd15_recolor [22222222]",
        "ip-adapter_sd15 [33333333]",
        "canny_sdxl [44444444]",
    ]
    def fake_preproc(tag):
        mapping = {
            "Recolor": {"recolor": types.SimpleNamespace(model_filename_filters=["recolor"])},
            "IP-Adapter": {"ip-adapter": types.SimpleNamespace(model_filename_filters=["ip-adapter"])},
            "Canny": {"canny": types.SimpleNamespace(model_filename_filters=["canny"])},
            "Blur": {"blur": types.SimpleNamespace(model_filename_filters=["blur"])},
            "Sketch": {"sketch": types.SimpleNamespace(model_filename_filters=["sketch"])},
        }
        return mapping.get(tag, {})
    with mock.patch.object(cn_gs, "controlnet_names", fake_names), \
         mock.patch.object(cn_gs, "fits_loaded_family", return_value=True), \
         mock.patch.object(cn_gs, "get_filtered_preprocessors", side_effect=fake_preproc), \
         mock.patch("modules_forge.native_pipeline.applies", return_value=False):
        recolor_list = cn_gs.get_filtered_controlnet_names("Recolor")
        ipa_list = cn_gs.get_filtered_controlnet_names("IP-Adapter")
        sketch_list = cn_gs.get_filtered_controlnet_names("Sketch")
        blur_list = cn_gs.get_filtered_controlnet_names("Blur")
        canny_list = cn_gs.get_filtered_controlnet_names("Canny")
    checks["#7 ControlNet union included for Canny/Blur and excluded for Recolor/IP-Adapter/Sketch"] = (
        "blur" in cn_enums.ControlNetUnionControlType.all_tags()
        and "sketch" not in cn_enums.ControlNetUnionControlType.all_tags()
        and "controlnet++_union_sdxl [11111111]" in canny_list
        and "controlnet++_union_sdxl [11111111]" in blur_list
        and "controlnet++_union_sdxl [11111111]" not in recolor_list
        and "controlnet++_union_sdxl [11111111]" not in ipa_list
        and "controlnet++_union_sdxl [11111111]" not in sketch_list
    )

    # 8. mu_and_hr_visible keeps hr_family_row visible for SDXL v-pred and SDXL Flow (including deferred mode)
    fake_vpred_info = types.SimpleNamespace(filename="/tmp/sdxl_vpred.safetensors", title="sdxl_vpred")
    with mock.patch.object(family_controls, "_resolve_active_checkpoint", return_value=(None, fake_vpred_info, None, None)), \
         mock.patch.object(family_controls, "classic_info_sampling", return_value={"kind": "v", "label": "SDXL v-pred"}):
        _, _, row_v = family_controls.mu_and_hr_visible("None", include_row=True)
    with mock.patch.object(family_controls, "_resolve_active_checkpoint", return_value=(None, fake_vpred_info, None, None)), \
         mock.patch.object(family_controls, "classic_info_sampling", return_value={"kind": "flow", "label": "SDXL Flow"}):
        _, _, row_flow = family_controls.mu_and_hr_visible("None", include_row=True)
    with mock.patch.object(family_controls, "_resolve_active_checkpoint", return_value=(None, fake_vpred_info, None, None)), \
         mock.patch.object(family_controls, "classic_info_sampling", return_value=None):
        _, _, row_eps = family_controls.mu_and_hr_visible("None", include_row=True)
    checks["#8 mu_and_hr_visible keeps hr_family_row visible for classic SDXL v-pred and flow"] = (
        row_v.get("visible") is True
        and row_flow.get("visible") is True
        and row_eps.get("visible") is False
    )

    # 10. Settings sections have unique elem_id ('ui' vs 'ui_live_previews') and defensive dedup works
    seen_sections = {}
    dup_sections = []
    for opt in shared_options.options_templates.values():
        sec = getattr(opt, "section", None)
        if not sec or sec[0] is None:
            continue
        sec_id, sec_label = sec
        if sec_id in seen_sections and seen_sections[sec_id] != sec_label:
            dup_sections.append((sec_id, seen_sections[sec_id], sec_label))
        seen_sections[sec_id] = sec_label
    checks["#10 shared_options has no duplicate section elem_ids and separates ui_live_previews"] = (
        not dup_sections
        and seen_sections.get("ui") == "User interface"
        and seen_sections.get("ui_live_previews") == "Live previews"
    )

    # 12. Textual Inversion refresh with shared.sd_model = None skips cleanly without AttributeError
    with tempfile.TemporaryDirectory() as emb_dir:
        emb_file = os.path.join(emb_dir, "dummy_ti.pt")
        torch.save({"string_to_param": {"*": torch.zeros((2, 768))}, "name": "dummy_ti"}, emb_file)
        db = ti_mod.EmbeddingDatabase()
        db.add_embedding_dir(emb_dir)
        reported = []
        with mock.patch.object(sd_models.model_data, "sd_model", None), \
             mock.patch.object(ti_mod.errors, "report", side_effect=lambda msg, **kw: reported.append(msg)):
            db.load_textual_inversion_embeddings(force_reload=True)
    checks["#12 EmbeddingDatabase refresh without loaded model skips cleanly with zero errors"] = (
        not reported and "dummy_ti" in db.skipped_embeddings and not db.word_embeddings
    )

    # 13. Extensions Available filters CheckboxGroup value against choices and preserves hidden tags without mutating index
    sample_index = {
        "tags": {"custom_only": "Custom Only"},
        "extensions": [
            {"name": "ExtA", "url": "https://example.com/a", "description": "A", "tags": ["custom_only"]},
            {"name": "ExtB", "url": "https://example.com/b", "description": "B", "tags": ["hidden_tag"]},
        ],
    }
    raw_bytes = json.dumps(sample_index).encode("utf-8")

    class FakeResp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return raw_bytes

    with mock.patch("urllib.request.urlopen", return_value=FakeResp()), \
         mock.patch.object(extensions, "extensions", [types.SimpleNamespace(name="b", remote="https://example.com/b")]):
        _, _, grp_upd, _, _ = ui_extensions.refresh_available_extensions(
            "https://example.com/index.json",
            ["ads", "localization", "installed"],
            "hide",
            "or",
            0,
        )
        orig_tags_keys = set(ui_extensions.available_extensions["tags"].keys())
    checks["#13 refresh_available_extensions filters value to choices, keeps hidden tags, and does not mutate tags dict"] = (
        "installed" in grp_upd["choices"]
        and "hidden_tag" in grp_upd["choices"]
        and "ads" not in grp_upd["value"]
        and "localization" not in grp_upd["value"]
        and grp_upd["value"] == ["installed"]
        and orig_tags_keys == {"custom_only"}
    )

    # 14. Git extension without origin remote reads commit/branch/version cleanly with zero traceback
    with tempfile.TemporaryDirectory() as git_tmp:
        subprocess.run(["git", "init", git_tmp], check=True, capture_output=True)
        subprocess.run(["git", "-C", git_tmp, "config", "user.name", "Test"], check=True)
        subprocess.run(["git", "-C", git_tmp, "config", "user.email", "test@example.com"], check=True)
        with open(os.path.join(git_tmp, "a.txt"), "w") as f:
            f.write("hi\n")
        subprocess.run(["git", "-C", git_tmp, "add", "a.txt"], check=True)
        subprocess.run(["git", "-C", git_tmp, "commit", "-m", "init"], check=True, capture_output=True)
        ext_obj = extensions.Extension(
            name="no_origin_ext",
            path=git_tmp,
            enabled=True,
            is_builtin=False,
            metadata=extensions.ExtensionMetadata(git_tmp, "no_origin_ext"),
        )
        git_errs = []
        with mock.patch.object(extensions.errors, "report", side_effect=lambda msg, **kw: git_errs.append(msg)):
            ext_obj.do_read_info_from_repo()
            ext_obj.check_updates()
    checks["#14 Extension without origin remote reads commit_hash/version/date without error"] = (
        not git_errs
        and ext_obj.remote is None
        and bool(ext_obj.commit_hash)
        and ext_obj.version == ext_obj.commit_hash[:8]
        and ext_obj.commit_date is not None
        and ext_obj.status == "unknown"
    )

    # 15. Prompt Styles cancel delete returns 3 gr.skip() values
    del_res = ui_prompt_styles.delete_style("")
    checks["#15 delete_style('') returns 3 gr.skip() outputs matching Gradio handler arity"] = (
        isinstance(del_res, tuple) and len(del_res) == 3 and all(isinstance(x, dict) and x.get("__type__") == "update" for x in del_res)
    )

    # 16. Toprow initializes token-counter-visible according to opts.disable_token_counters
    with gr.Blocks():
        with mock.patch.dict(shared.opts.data, {"disable_token_counters": False}):
            tr_on = ui_toprow.Toprow(is_img2img=False)
            tr_on.prompt = gr.Textbox()
            tr_on.negative_prompt = gr.Textbox()
            tr_on.create_tools_row()
        with mock.patch.dict(shared.opts.data, {"disable_token_counters": True}):
            tr_off = ui_toprow.Toprow(is_img2img=False)
            tr_off.prompt = gr.Textbox()
            tr_off.negative_prompt = gr.Textbox()
            tr_off.create_tools_row()
    checks["#16 Toprow sets initial token-counter-visible class based on disable_token_counters"] = (
        "token-counter-visible" in tr_on.token_counter.elem_classes
        and "token-counter-visible" not in tr_off.token_counter.elem_classes
    )

    # 17. Offline VAE-approx fallback to cheap_approximation + models/VAE-approx/model.pt present in repo
    repo_model_pt = os.path.join(ROOT, "models", "VAE-approx", "model.pt")
    dl_calls = {"n": 0}
    def fail_download(*a, **kw):
        dl_calls["n"] += 1
        raise OSError("offline")
    fake_sd15 = types.SimpleNamespace(is_sd3=False, is_sdxl=False, latent_channels=4)
    with tempfile.TemporaryDirectory() as empty_root, \
         mock.patch.object(sd_models.model_data, "sd_model", fake_sd15), \
         mock.patch.object(paths, "models_path", empty_root), \
         mock.patch.object(paths, "script_path", empty_root), \
         mock.patch.object(sd_vae_approx, "sd_vae_approx_models", {}), \
         mock.patch.object(sd_vae_approx, "_failed_models", set()), \
         mock.patch.object(sd_vae_approx, "download_model", side_effect=fail_download):
        m1 = sd_vae_approx.model()
        m2 = sd_vae_approx.model()
        sample = torch.zeros((1, 4, 8, 8))
        out_img = sd_samplers_common.samples_to_images_tensor(sample, approximation=1)
    checks["#17 model.pt exists in repo and offline sd_vae_approx memoizes failure + falls back to cheap_approximation"] = (
        os.path.isfile(repo_model_pt)
        and os.path.getsize(repo_model_pt) == 213777
        and m1 is None and m2 is None and dl_calls["n"] == 1
        and out_img.shape == (1, 3, 8, 8)
    )

    # Extra (a). alwayson_scripts validates dict entry and list/tuple args -> 422
    dummy_script = types.SimpleNamespace(alwayson=True, args_from=0, args_to=2)
    dummy_api2 = object.__new__(api_mod.Api)
    dummy_api2.get_script = lambda name, sr: dummy_script
    dummy_api2.default_script_arg_txt2img = [None, None]
    bad_args_status = bad_entry_status = None
    try:
        dummy_api2.init_script_args(
            types.SimpleNamespace(script_name=None, alwayson_scripts={"ControlNet": {"args": {"bad": 1}}}),
            [None, None],
            selectable_scripts=[],
            selectable_idx=[],
            script_runner=None,
        )
    except HTTPException as exc:
        bad_args_status = exc.status_code
    try:
        dummy_api2.init_script_args(
            types.SimpleNamespace(script_name=None, alwayson_scripts={"ControlNet": ["not-a-dict"]}),
            [None, None],
            selectable_scripts=[],
            selectable_idx=[],
            script_runner=None,
        )
    except HTTPException as exc:
        bad_entry_status = exc.status_code
    checks["Extra (a) alwayson_scripts non-dict entry or non-list args raise HTTP 422"] = (
        bad_args_status == 422 and bad_entry_status == 422
    )

    # Extra (b). ScriptRefiner uses unique elem_ids that do not collide with base txt2img_scheduler/txt2img_cfg_scale
    ref_script = refiner_mod.ScriptRefiner()
    ref_script.tabname = "txt2img"
    with gr.Blocks():
        _, _, _, r_samp, r_sched, r_cfg, r_loras = ref_script.ui(is_img2img=False)
    checks["Extra (b) ScriptRefiner uses unique refiner_* elem_ids"] = (
        r_samp.elem_id == "txt2img_refiner_sampler"
        and r_sched.elem_id == "txt2img_refiner_scheduler"
        and r_cfg.elem_id == "txt2img_refiner_cfg_scale"
        and r_loras.elem_id == "txt2img_refiner_loras"
    )

    failed = [k for k, v in checks.items() if not v]
    for k, v in checks.items():
        print(f"{'ok  ' if v else 'FAIL'} {k}")
    return len(failed)


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        import modules.processing  # noqa: F401 - initializes sd_samplers before sd_samplers_common
        rc = run_checks()
    if rc:
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
