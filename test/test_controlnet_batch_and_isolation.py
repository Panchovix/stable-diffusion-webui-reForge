"""Standalone CPU tests for ControlNet per-unit failure isolation and batch/gallery loading."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import logging
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CN_ROOT = os.path.join(ROOT, "extensions-builtin", "sd_forge_controlnet")
PRE_ROOT = os.path.join(ROOT, "extensions-builtin", "forge_legacy_preprocessors")


def _save_png(path: str, rgb: tuple[int, int, int], size: tuple[int, int] = (16, 16)) -> None:
    from PIL import Image

    Image.new("RGB", size, color=rgb).save(path, format="PNG")


class _ListHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def check_model_cache(checks, spec, cn_mod, shared):
    key = "control_net_model_cache_size"
    unit_count_key = "control_net_unit_count"
    checks["ControlNet model cache defaults to five"] = cn_mod.cached_controlnet_loader.cache_info().maxsize == 5

    with mock.patch.dict(shared.opts.data, {key: "0"}), mock.patch.dict(shared.opts.data_labels):
        disabled = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(disabled)
        disabled.on_ui_settings()
        setting = shared.opts.data_labels[key]
        slider = setting.component(value=shared.opts.data[key], **setting.component_args)
        checks["ControlNet cache slider offers integer values from 0 to 10 and explains restart and zero"] = (
            setting.default == 5
            and (slider.minimum, slider.maximum, slider.step, slider.precision) == (0, 10, 1, 0)
            and type(slider.value) is int and slider.value == 0
            and "requires restart" in setting.comment_after
            and "Set to 0" in setting.comment_after
            and shared.opts.data_labels[unit_count_key].component_args == {"minimum": 1, "maximum": 10, "step": 1}
        )

        with mock.patch.object(disabled.model_dirs, "ensure_file_volume_available"), \
             mock.patch.object(disabled.model_index, "control_file", return_value=None), \
             mock.patch.object(disabled, "try_load_supported_control_model", side_effect=lambda filename: object()) as load:
            first = disabled.load_control_model("a.safetensors", unet=None)
            second = disabled.load_control_model("a.safetensors", unet=None)
            checks["ControlNet cache at zero reloads the same file and retains no entries"] = (
                first is not second
                and load.call_args_list == [mock.call("a.safetensors")] * 2
                and disabled.cached_controlnet_loader.cache_info() == (0, 2, 0, 0)
            )

        shared.opts.set(key, 2)
        enabled = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(enabled)
        with mock.patch.object(enabled.model_dirs, "ensure_file_volume_available"), \
             mock.patch.object(enabled.model_index, "control_file", return_value=None), \
             mock.patch.object(enabled, "try_load_supported_control_model", side_effect=lambda filename: object()) as load:
            first = enabled.load_control_model("a.safetensors", unet=None)
            enabled.load_control_model("b.safetensors", unet=None)
            hit = enabled.load_control_model("a.safetensors", unet=None)
            enabled.load_control_model("c.safetensors", unet=None)
            enabled.load_control_model("b.safetensors", unet=None)
            checks["ControlNet cache size applies on import and positive sizes preserve LRU reuse"] = (
                disabled.cached_controlnet_loader.cache_info().maxsize == 0
                and hit is first
                and [call.args[0] for call in load.call_args_list] == ["a.safetensors", "b.safetensors", "c.safetensors", "b.safetensors"]
                and enabled.cached_controlnet_loader.cache_info() == (1, 4, 2, 2)
            )

    with mock.patch.dict(shared.opts.data, {key: None}):
        fallback = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fallback)
        checks["Invalid ControlNet configuration gives a valid startup cache and slider value"] = (
            fallback.cached_controlnet_loader.cache_info().maxsize == 5
            and type(shared.opts.data[key]) is int and shared.opts.data[key] == 5
        )

    normalize = cn_mod._normalize_model_cache_size
    invalid_values = (False, True, -1, 11, 1.5, float("inf"), float("nan"), "", "wrong", "1.5", [], {})
    checks["ControlNet cache normalizes legacy values and rejects invalid ones"] = (
        normalize(0.0) == 0 and normalize(" 10 ") == 10 and normalize(7.0) == 7
        and all(type(normalize(value)) is int and normalize(value) == 5 for value in invalid_values)
    )


def run_checks() -> dict[str, bool]:
    import numpy as np
    import torch
    from PIL import Image
    from modules import errors, shared
    from modules_forge import model_index, native_pipeline, supported_controlnet

    for p in (PRE_ROOT, CN_ROOT):
        if p not in sys.path:
            sys.path.insert(0, p)

    from lib_controlnet import external_code, global_state, infotext as cn_infotext, utils as cn_utils
    from lib_controlnet.controlnet_ui.controlnet_ui_group import A1111Context, ControlNetUiGroup
    from lib_controlnet.enums import InputMode

    cn_path = os.path.join(CN_ROOT, "scripts", "controlnet.py")
    spec = importlib.util.spec_from_file_location("cn_batch_isolation_script", cn_path)
    cn_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cn_mod)

    checks: dict[str, bool] = {}
    check_model_cache(checks, spec, cn_mod, shared)

    class DummyPrep:
        name = "dummy_prep"
        tags = ()
        do_not_need_model = True
        show_control_mode = False
        use_soft_projection_in_hr_fix = False
        corp_image_with_a1111_mask_when_in_img2img_inpaint_tab = False
        expand_mask_when_resize_and_fill = False
        fill_mask_with_one_when_resize_and_fill = False
        slider_resolution = types.SimpleNamespace(gradio_update_kwargs={"value": 512})
        slider_1 = types.SimpleNamespace(gradio_update_kwargs={"value": 100})
        slider_2 = types.SimpleNamespace(gradio_update_kwargs={"value": 200})

        def __call__(self, input_image, **kwargs):
            return input_image

        def process_after_running_preprocessors(self, **kwargs):
            pass

        def process_before_every_sampling(self, p, cond, mask, *args, **kwargs):
            return cond, mask

        def process_after_every_sampling(self, p, params, *args, **kwargs):
            pass

    class DummyModel:
        def __init__(self, name: str, union: bool = False):
            self.name = name
            self._union = union
            self.model_patcher = types.SimpleNamespace(concat_mask=False)

        def is_union(self) -> bool:
            return self._union

        def process_after_running_preprocessors(self, **kwargs):
            pass

        def process_before_every_sampling(self, p, cond, mask, *args, **kwargs):
            pass

        def process_after_every_sampling(self, p, params, *args, **kwargs):
            pass

    dummy_sd_model = types.SimpleNamespace(
        family=None,
        is_sdxl=False,
        forge_objects=types.SimpleNamespace(unet=types.SimpleNamespace(model=types.SimpleNamespace())),
    )

    def make_p():
        return types.SimpleNamespace(
            height=16,
            width=16,
            batch_size=1,
            n_iter=1,
            iteration=0,
            is_hr_pass=False,
            seed=42,
            subseed=0,
            subseed_strength=0.0,
            seed_resize_from_h=0,
            seed_resize_from_w=0,
            extra_result_images=[],
            extra_generation_params={},
            sd_model=dummy_sd_model,
        )

    # 1. Per-unit setup failure in process(): unit 0 fails, unit 1 runs across all hooks, infotext skips unit 0 and keeps unit 1 index
    cn_script = cn_mod.ControlNetForForgeOfficial()
    unit0 = external_code.ControlNetUnit(
        enabled=True,
        module="canny",
        model="plain0 [1]",
        union_control_type="Hard Edge",
    )
    unit1 = external_code.ControlNetUnit(
        enabled=True,
        module="canny",
        model="plain1 [2]",
        union_control_type="Hard Edge",
    )
    setup_seen = []
    before_seen = []
    post_seen = []

    def fake_setup(p, unit, params, *args, **kwargs):
        setup_seen.append(unit.model)
        if unit.model == "plain0 [1]":
            raise RuntimeError("unit 0 setup exploded")
        params.preprocessor = DummyPrep()
        params.model = DummyModel(unit.model, union=False)
        params.control_cond = torch.zeros((1, 3, 16, 16))
        params.control_cond_for_hr_fix = params.control_cond

    def fake_before(p, unit, params, *args, **kwargs):
        before_seen.append(unit.model)

    def fake_after(p, unit, params, pp, *args, **kwargs):
        post_seen.append(unit.model)

    p1 = make_p()
    err_buf1 = io.StringIO()
    with mock.patch.object(global_state, "controlnet_filename_dict", {"None": "none", "plain0 [1]": "/x/p0.safetensors", "plain1 [2]": "/x/p1.safetensors"}), \
         mock.patch.object(model_index, "control_file", return_value=None), \
         mock.patch.object(global_state, "get_preprocessor", return_value=DummyPrep()), \
         mock.patch.object(cn_script, "process_unit_after_click_generate", side_effect=fake_setup), \
         mock.patch.object(cn_script, "process_unit_before_every_sampling", side_effect=fake_before), \
         mock.patch.object(cn_script, "process_unit_after_every_sampling", side_effect=fake_after), \
         mock.patch.object(errors, "display", wraps=errors.display) as display_spy, \
         contextlib.redirect_stderr(err_buf1):
        cn_script.process(p1, unit0, unit1)
        cn_script.process_before_every_sampling(p1, unit0, unit1)
        cn_script.postprocess_batch_list(p1, types.SimpleNamespace(), unit0, unit1)

    expected_u1_infotext = cn_infotext.serialize_unit(
        external_code.ControlNetUnit(enabled=True, module="canny", model="plain1 [2]")
    )
    checks["unit 0 setup failure is isolated, infotext has only ControlNet 1, no KeyError across phases"] = (
        setup_seen == ["plain0 [1]", "plain1 [2]"]
        and 0 not in cn_script.current_params
        and 1 in cn_script.current_params
        and before_seen == ["plain1 [2]"]
        and post_seen == ["plain1 [2]"]
        and "ControlNet 0" not in p1.extra_generation_params
        and p1.extra_generation_params.get("ControlNet 1") == expected_u1_infotext
        and display_spy.call_count == 1
        and "ControlNet unit 0 setup" in err_buf1.getvalue()
    )

    # 2. Per-unit failure isolation during process_before_every_sampling() (SD + native) removes failed unit infotext & disables postprocess; postprocess failure is also isolated
    cn_script2 = cn_mod.ControlNetForForgeOfficial()
    u_a = external_code.ControlNetUnit(enabled=True, module="canny", model="m0 [1]")
    u_b = external_code.ControlNetUnit(enabled=True, module="canny", model="m1 [2]")

    def ok_setup(p, unit, params, *args, **kwargs):
        params.preprocessor = DummyPrep()
        params.model = DummyModel(unit.model, union=False)
        params.control_cond = torch.zeros((1, 3, 16, 16))
        params.control_cond_for_hr_fix = params.control_cond

    before_runs = []
    post_after_before_fail = []

    def fail0_before(p, unit, params, *args, **kwargs):
        if unit.model == "m0 [1]":
            raise RuntimeError("before sampling failed")
        before_runs.append(unit.model)

    def record_after(p, unit, params, pp, *args, **kwargs):
        post_after_before_fail.append(unit.model)

    p2 = make_p()
    err_buf2 = io.StringIO()
    with mock.patch.object(global_state, "controlnet_filename_dict", {"None": "none", "m0 [1]": "/x/m0.safetensors", "m1 [2]": "/x/m1.safetensors"}), \
         mock.patch.object(model_index, "control_file", return_value=None), \
         mock.patch.object(global_state, "get_preprocessor", return_value=DummyPrep()), \
         mock.patch.object(cn_script2, "process_unit_after_click_generate", side_effect=ok_setup), \
         mock.patch.object(cn_script2, "process_unit_before_every_sampling", side_effect=fail0_before), \
         mock.patch.object(cn_script2, "process_unit_after_every_sampling", side_effect=record_after), \
         contextlib.redirect_stderr(err_buf2):
        cn_script2.process(p2, u_a, u_b)
        had_cn0_before_sampling = "ControlNet 0" in p2.extra_generation_params
        cn_script2.process_before_every_sampling(p2, u_a, u_b)
        cn_script2.postprocess_batch_list(p2, types.SimpleNamespace(), u_a, u_b)

    cn_script_post = cn_mod.ControlNetForForgeOfficial()
    post_runs = []

    def fail0_after(p, unit, params, pp, *args, **kwargs):
        if unit.model == "m0 [1]":
            raise RuntimeError("postprocess failed")
        post_runs.append(unit.model)

    p_post = make_p()
    err_buf_post = io.StringIO()
    with mock.patch.object(global_state, "controlnet_filename_dict", {"None": "none", "m0 [1]": "/x/m0.safetensors", "m1 [2]": "/x/m1.safetensors"}), \
         mock.patch.object(model_index, "control_file", return_value=None), \
         mock.patch.object(global_state, "get_preprocessor", return_value=DummyPrep()), \
         mock.patch.object(cn_script_post, "process_unit_after_click_generate", side_effect=ok_setup), \
         mock.patch.object(cn_script_post, "process_unit_before_every_sampling", return_value=None), \
         mock.patch.object(cn_script_post, "process_unit_after_every_sampling", side_effect=fail0_after), \
         contextlib.redirect_stderr(err_buf_post):
        cn_script_post.process(p_post, u_a, u_b)
        cn_script_post.process_before_every_sampling(p_post, u_a, u_b)
        cn_script_post.postprocess_batch_list(p_post, types.SimpleNamespace(), u_a, u_b)

    native_runs = []
    native_p = make_p()
    native_p.extra_generation_params = {"ControlNet 0": "u0", "ControlNet 1": "u1"}
    native_p.sd_model = types.SimpleNamespace(
        family=types.SimpleNamespace(sampling_mode="native", label="Flux", name="flux", recipes=()),
        is_sdxl=False,
        forge_objects=dummy_sd_model.forge_objects,
    )
    cn_script_native = cn_mod.ControlNetForForgeOfficial()
    cn_script_native.current_params = {
        0: types.SimpleNamespace(model=DummyModel("m0 [1]"), preprocessor=DummyPrep()),
        1: types.SimpleNamespace(model=DummyModel("m1 [2]"), preprocessor=DummyPrep()),
    }

    def fail0_native(p, unit, params, *args, **kwargs):
        if unit.model == "m0 [1]":
            raise RuntimeError("native unit 0 exploded")
        native_runs.append(unit.model)
        return True

    err_buf_native = io.StringIO()
    with mock.patch.object(cn_script_native, "native_unit", side_effect=fail0_native), \
         contextlib.redirect_stderr(err_buf_native):
        cn_script_native.process_before_every_sampling(native_p, u_a, u_b)

    checks["unit 0 failure in before_sampling removes infotext, clears current_params[0], skips postprocess, and isolates sibling unit (SD + native)"] = (
        had_cn0_before_sampling
        and before_runs == ["m1 [2]"]
        and post_after_before_fail == ["m1 [2]"]
        and cn_script2.current_params.get(0) is None
        and "ControlNet 0" not in p2.extra_generation_params
        and "ControlNet 1" in p2.extra_generation_params
        and "ControlNet unit 0 before sampling" in err_buf2.getvalue()
        and native_runs == ["m1 [2]"]
        and cn_script_native.current_params.get(0) is None
        and "ControlNet 0" not in native_p.extra_generation_params
        and "ControlNet 1" in native_p.extra_generation_params
        and "ControlNet unit 0 before sampling" in err_buf_native.getvalue()
        and post_runs == ["m1 [2]"]
        and "ControlNet unit 0 postprocess" in err_buf_post.getvalue()
    )

    # 3. native_skip (reason is not None) sets current_params[0]=None, preserves infotext key order (ControlNet 0 before No effect on this family), strips union type, runs unit 1
    cn_script_skip = cn_mod.ControlNetForForgeOfficial()
    u_patch = external_code.ControlNetUnit(enabled=True, module="canny", model="lllite [1]", union_control_type="Hard Edge")
    u_plain = external_code.ControlNetUnit(enabled=True, module="canny", model="plain [2]")
    prep_needs_model = DummyPrep()
    prep_needs_model.do_not_need_model = False
    skip_before = []
    p_skip = make_p()
    out_skip = io.StringIO()
    with mock.patch.object(global_state, "controlnet_filename_dict", {"None": "none", "lllite [1]": "/x/lllite.safetensors", "plain [2]": "/x/plain.safetensors"}), \
         mock.patch.object(model_index, "control_file", side_effect=lambda fn: {"patch": "lllite"} if "lllite" in fn else None), \
         mock.patch.object(global_state, "get_preprocessor", return_value=prep_needs_model), \
         mock.patch.object(cn_script_skip, "process_unit_after_click_generate", side_effect=ok_setup), \
         mock.patch.object(cn_script_skip, "process_unit_before_every_sampling", side_effect=lambda p, u, pr, *a, **kw: skip_before.append(u.model)), \
         contextlib.redirect_stdout(out_skip):
        cn_script_skip.process(p_skip, u_patch, u_plain)
        cn_script_skip.process_before_every_sampling(p_skip, u_patch, u_plain)

    skip_param_keys = list(p_skip.extra_generation_params.keys())
    checks["native_skip preserves infotext key order (ControlNet 0 before No effect on this family), strips union type, runs unit 1"] = (
        cn_script_skip.current_params.get(0) is None
        and cn_script_skip.current_params.get(1) is not None
        and skip_before == ["plain [2]"]
        and p_skip.extra_generation_params.get("ControlNet 0") == cn_infotext.serialize_unit(external_code.ControlNetUnit(enabled=True, module="canny", model="lllite [1]"))
        and "ControlNet 1" in p_skip.extra_generation_params
        and "No effect on this family" in p_skip.extra_generation_params
        and skip_param_keys.index("ControlNet 0") < skip_param_keys.index("No effect on this family")
        and skip_param_keys.index("ControlNet 1") < skip_param_keys.index("No effect on this family")
    )

    # 3b. Failed unit during setup (e.g. missing model after preprocessor ran) does not leak a detect map into extra_result_images
    cn_script_dm = cn_mod.ControlNetForForgeOfficial()
    img_fail_arr = np.full((16, 16, 3), (220, 10, 10), dtype=np.uint8)
    img_ok_arr = np.full((16, 16, 3), (10, 220, 40), dtype=np.uint8)
    u_missing_model = external_code.ControlNetUnit(
        enabled=True,
        module="canny",
        model="None",
        image={"image": img_fail_arr, "mask": np.zeros_like(img_fail_arr)},
        save_detected_map=True,
    )
    u_valid_model = external_code.ControlNetUnit(
        enabled=True,
        module="canny",
        model="ok_model [1]",
        image={"image": img_ok_arr, "mask": np.zeros_like(img_ok_arr)},
        save_detected_map=True,
    )
    p_dm = make_p()
    err_buf_dm = io.StringIO()
    with mock.patch.object(global_state, "controlnet_filename_dict", {"None": "none", "ok_model [1]": "/x/ok.safetensors"}), \
         mock.patch.object(global_state, "get_controlnet_filename", return_value="/x/ok.safetensors"), \
         mock.patch.object(model_index, "control_file", return_value=None), \
         mock.patch.object(global_state, "get_preprocessor", return_value=prep_needs_model), \
         mock.patch.object(cn_mod, "load_control_model", return_value=DummyModel("ok_model [1]")), \
         contextlib.redirect_stderr(err_buf_dm):
        cn_script_dm.process(p_dm, u_missing_model, u_valid_model)

    checks["failed setup unit with missing model does not leak detect map into extra_result_images"] = (
        0 not in cn_script_dm.current_params
        and 1 in cn_script_dm.current_params
        and "ControlNet 0" not in p_dm.extra_generation_params
        and "ControlNet 1" in p_dm.extra_generation_params
        and len(p_dm.extra_result_images) == 1
        and tuple(p_dm.extra_result_images[0][0, 0].tolist()) == (10, 220, 40)
        and "ControlNet unit 0 setup" in err_buf_dm.getvalue()
    )

    # 3c. Multi-Inputs unit with unreadable/nonexistent/corrupt file in get_enabled_units / process is isolated so sibling valid unit still applies
    with tempfile.TemporaryDirectory() as td:
        missing_multi = os.path.join(td, "missing_multi.png")
        corrupt_multi = os.path.join(td, "corrupt_multi.png")
        with open(corrupt_multi, "wb") as f:
            f.write(b"not-a-valid-image")

        u_bad_merge_missing = external_code.ControlNetUnit(
            enabled=True,
            input_mode=InputMode.MERGE,
            multi_inputs_gallery=[{"name": missing_multi}],
            module="none",
            model="None",
        )
        u_bad_merge_corrupt = external_code.ControlNetUnit(
            enabled=True,
            input_mode=InputMode.MERGE,
            multi_inputs_gallery=[{"name": corrupt_multi}],
            module="none",
            model="None",
        )
        u_sibling = external_code.ControlNetUnit(
            enabled=True,
            input_mode=InputMode.SIMPLE,
            image={"image": img_ok_arr, "mask": np.zeros_like(img_ok_arr)},
            module="none",
            model="None",
        )

        cn_script_multi = cn_mod.ControlNetForForgeOfficial()
        multi_before = []
        multi_post = []
        p_multi = make_p()
        err_buf_multi = io.StringIO()
        with mock.patch.object(global_state, "get_preprocessor", return_value=DummyPrep()), \
             mock.patch.object(cn_script_multi, "process_unit_before_every_sampling", side_effect=lambda p, u, pr, *a, **kw: multi_before.append(u)), \
             mock.patch.object(cn_script_multi, "process_unit_after_every_sampling", side_effect=lambda p, u, pr, pp, *a, **kw: multi_post.append(u)), \
             contextlib.redirect_stderr(err_buf_multi):
            unfolded_enabled = cn_script_multi.get_enabled_units((u_bad_merge_missing, u_bad_merge_corrupt, u_sibling))
            cn_script_multi.process(p_multi, u_bad_merge_missing, u_bad_merge_corrupt, u_sibling)
            cn_script_multi.process_before_every_sampling(p_multi, u_bad_merge_missing, u_bad_merge_corrupt, u_sibling)
            cn_script_multi.postprocess_batch_list(p_multi, types.SimpleNamespace(), u_bad_merge_missing, u_bad_merge_corrupt, u_sibling)

        checks["multi-inputs unit with nonexistent or corrupt file is isolated in get_enabled_units and process while sibling unit applies"] = (
            len(unfolded_enabled) == 1
            and unfolded_enabled[0] is u_sibling
            and 0 in cn_script_multi.current_params
            and len(cn_script_multi.current_params) == 1
            and len(multi_before) == 1
            and multi_before[0] is u_sibling
            and len(multi_post) == 1
            and multi_post[0] is u_sibling
            and "ControlNet 0" in p_multi.extra_generation_params
            and "ControlNet 1" not in p_multi.extra_generation_params
            and "ControlNet unit 0 multi-inputs" in err_buf_multi.getvalue()
            and "ControlNet unit 1 multi-inputs" in err_buf_multi.getvalue()
        )

    # 3d. UI tab binding separates InputMode.BATCH (Batch Folder) and InputMode.BATCH_UPLOAD (Batch Upload)
    class _DummyTab:
        def __init__(self):
            self.fn = None
            self.outputs = None

        def select(self, fn=None, inputs=None, outputs=None, **kwargs):
            self.fn = fn
            self.outputs = outputs

    media_ctx = A1111Context()
    media_ctx.set_component(types.SimpleNamespace(elem_id="video_generate"))
    pending = not media_ctx.media_ready("video")
    media_ctx.set_component(types.SimpleNamespace(elem_id="video_width"))
    pending = pending and not media_ctx.media_ready("video")
    media_ctx.set_component(types.SimpleNamespace(elem_id="video_height"))
    checks["ControlNet waits for both video dimensions when UI sections are reordered"] = pending and media_ctx.media_ready("video")

    fake_ui_group = types.SimpleNamespace(
        upload_tab=_DummyTab(),
        batch_tab=_DummyTab(),
        batch_upload_tab=_DummyTab(),
        multi_inputs_upload_tab=_DummyTab(),
        input_mode="input_mode_state",
    )
    ControlNetUiGroup.register_input_mode_sync([fake_ui_group])
    checks["UI tab sync binds batch_tab to InputMode.BATCH and batch_upload_tab to InputMode.BATCH_UPLOAD"] = (
        fake_ui_group.upload_tab.fn() is InputMode.SIMPLE
        and fake_ui_group.batch_tab.fn() is InputMode.BATCH
        and fake_ui_group.batch_upload_tab.fn() is InputMode.BATCH_UPLOAD
        and fake_ui_group.multi_inputs_upload_tab.fn() is InputMode.MERGE
        and external_code.ControlNetUnit.from_dict({"input_mode": "batch_upload"}).input_mode is InputMode.BATCH_UPLOAD
    )

    # 4. Batch Upload (InputMode.BATCH_UPLOAD) vs Batch Folder (InputMode.BATCH) precedence and API fallback
    with tempfile.TemporaryDirectory() as td:
        folder_imgs = os.path.join(td, "folder_imgs")
        folder_masks = os.path.join(td, "folder_masks")
        os.makedirs(folder_imgs)
        os.makedirs(folder_masks)

        _save_png(os.path.join(folder_imgs, "f0.png"), (15, 25, 235))
        _save_png(os.path.join(folder_masks, "fm0.png"), (111, 111, 111))

        g_img0 = os.path.join(td, "g0.png")
        g_img1 = os.path.join(td, "g1.png")
        g_mask0 = os.path.join(td, "m0.png")
        g_mask1 = os.path.join(td, "m1.png")
        g_bad = os.path.join(td, "bad.png")
        _save_png(g_img0, (210, 30, 10))
        _save_png(g_img1, (20, 190, 40))
        _save_png(g_mask0, (255, 0, 0))
        _save_png(g_mask1, (0, 255, 0))
        with open(g_bad, "wb") as f:
            f.write(b"not-a-valid-png")

        prep = DummyPrep()

        # 4a. InputMode.BATCH with BOTH batch_image_dir (+ batch_mask_dir) AND leftover batch_input_gallery uses folder + folder masks
        u_folder_wins = external_code.ControlNetUnit(
            enabled=True,
            input_mode=InputMode.BATCH,
            batch_image_dir=folder_imgs,
            batch_mask_dir=folder_masks,
            batch_input_gallery=[{"name": g_img0}, {"name": g_img1}],
            batch_mask_gallery=[{"name": g_mask0}, {"name": g_mask1}],
            module="none",
            model="None",
        )
        folder_wins_list, _ = cn_script.get_input_data(make_p(), u_folder_wins, prep, 16, 16)

        # 4b. InputMode.BATCH_UPLOAD with BOTH batch_image_dir AND batch_input_gallery uses gallery + gallery masks
        u_upload_wins = external_code.ControlNetUnit(
            enabled=True,
            input_mode=InputMode.BATCH_UPLOAD,
            batch_image_dir=folder_imgs,
            batch_mask_dir=folder_masks,
            batch_input_gallery=[{"name": g_img0}, {"name": g_img1}],
            batch_mask_gallery=[{"name": g_mask0}, {"name": g_mask1}],
            module="none",
            model="None",
        )
        upload_wins_list, _ = cn_script.get_input_data(make_p(), u_upload_wins, prep, 16, 16)

        # 4c. API compatibility: InputMode.BATCH with empty batch_image_dir and batch_input_gallery still reads gallery
        u_gallery = external_code.ControlNetUnit(
            enabled=True,
            input_mode=InputMode.BATCH,
            batch_image_dir="",
            batch_mask_dir="",
            batch_input_gallery=[{"name": g_img0}, {"name": g_img1}],
            batch_mask_gallery=[{"name": g_mask0}, {"name": g_mask1}],
            module="none",
            model="None",
        )
        p_gal = make_p()
        p_gal.batch_size = 2
        input_list, _ = cn_script.get_input_data(p_gal, u_gallery, prep, 16, 16)
        params_gal = cn_mod.ControlNetCachedParameters()
        with mock.patch.object(global_state, "get_preprocessor", return_value=prep):
            cn_script.process_unit_after_click_generate(p_gal, u_gallery, params_gal)

        # 4d. Single mask broadcast + corrupt image skipped in gallery
        u_gallery_mixed = external_code.ControlNetUnit(
            enabled=True,
            input_mode=InputMode.BATCH_UPLOAD,
            batch_input_gallery=[{"name": g_img0}, {"name": g_bad}, {"name": g_img1}],
            batch_mask_gallery=[{"name": g_mask0}],
            module="none",
            model="None",
        )
        handler_gal = _ListHandler()
        cn_mod.logger.addHandler(handler_gal)
        try:
            mixed_list, _ = cn_script.get_input_data(make_p(), u_gallery_mixed, prep, 16, 16)
        finally:
            cn_mod.logger.removeHandler(handler_gal)

        # 4e. Single image with corrupt mask raises ValueError (no silent mask drop)
        u_gallery_corrupt_mask = external_code.ControlNetUnit(
            enabled=True,
            input_mode=InputMode.BATCH_UPLOAD,
            batch_input_gallery=[{"name": g_img0}],
            batch_mask_gallery=[{"name": g_bad}],
            module="none",
            model="None",
        )
        corrupt_mask_err = None
        try:
            cn_script.get_input_data(make_p(), u_gallery_corrupt_mask, prep, 16, 16)
        except Exception as exc:
            corrupt_mask_err = exc

        checks["Batch Folder vs Batch Upload precedence, API gallery fallback, broadcast, and single corrupt mask raises ValueError"] = (
            len(folder_wins_list) == 1
            and tuple(folder_wins_list[0][0][0, 0].tolist()) == (15, 25, 235)
            and tuple(folder_wins_list[0][1][0, 0].tolist()) == (111, 111, 111)
            and len(upload_wins_list) == 2
            and tuple(upload_wins_list[0][0][0, 0].tolist()) == (210, 30, 10)
            and tuple(upload_wins_list[1][0][0, 0].tolist()) == (20, 190, 40)
            and tuple(upload_wins_list[0][1][0, 0].tolist()) == (255, 0, 0)
            and tuple(upload_wins_list[1][1][0, 0].tolist()) == (0, 255, 0)
            and len(input_list) == 2
            and tuple(input_list[0][0][0, 0].tolist()) == (210, 30, 10)
            and tuple(input_list[1][0][0, 0].tolist()) == (20, 190, 40)
            and tuple(input_list[0][1][0, 0].tolist()) == (255, 0, 0)
            and tuple(input_list[1][1][0, 0].tolist()) == (0, 255, 0)
            and params_gal.control_cond.shape == (2, 3, 16, 16)
            and params_gal.control_mask.shape == (2, 1, 16, 16)
            and len(mixed_list) == 2
            and tuple(mixed_list[0][0][0, 0].tolist()) == (210, 30, 10)
            and tuple(mixed_list[1][0][0, 0].tolist()) == (20, 190, 40)
            and tuple(mixed_list[0][1][0, 0].tolist()) == (255, 0, 0)
            and tuple(mixed_list[1][1][0, 0].tolist()) == (255, 0, 0)
            and any(r.levelno == logging.WARNING and g_bad in r.getMessage() for r in handler_gal.records)
            and isinstance(corrupt_mask_err, ValueError)
        )

    # 4f. Corrupt mask in 3-image batch folder skips pair cleanly without misalignment; non-image files in mask dir filtered out; nonexistent batch_mask_dir raises FileNotFoundError
    with tempfile.TemporaryDirectory() as td:
        imgs3 = os.path.join(td, "imgs3")
        masks_corrupt = os.path.join(td, "masks_corrupt")
        masks_nonimg = os.path.join(td, "masks_nonimg")
        missing_masks = os.path.join(td, "does_not_exist_masks")
        os.makedirs(imgs3)
        os.makedirs(masks_corrupt)
        os.makedirs(masks_nonimg)

        _save_png(os.path.join(imgs3, "01_r.png"), (200, 10, 10))
        _save_png(os.path.join(imgs3, "02_g.png"), (10, 200, 10))
        _save_png(os.path.join(imgs3, "03_b.png"), (10, 10, 200))

        _save_png(os.path.join(masks_corrupt, "01_m0.png"), (50, 50, 50))
        with open(os.path.join(masks_corrupt, "02_m1_corrupt.png"), "wb") as f:
            f.write(b"corrupt-mask-bytes")
        _save_png(os.path.join(masks_corrupt, "03_m2.png"), (180, 180, 180))

        with open(os.path.join(masks_nonimg, "00_readme.txt"), "w", encoding="utf-8") as f:
            f.write("not a mask")
        with open(os.path.join(masks_nonimg, "Thumbs.db"), "wb") as f:
            f.write(b"thumbs")
        _save_png(os.path.join(masks_nonimg, "01_m0.png"), (40, 40, 40))
        _save_png(os.path.join(masks_nonimg, "02_m1.png"), (120, 120, 120))
        _save_png(os.path.join(masks_nonimg, "03_m2.png"), (220, 220, 220))

        imgs1 = os.path.join(td, "imgs1")
        masks1_corrupt = os.path.join(td, "masks1_corrupt")
        os.makedirs(imgs1)
        os.makedirs(masks1_corrupt)
        _save_png(os.path.join(imgs1, "01_r.png"), (200, 10, 10))
        with open(os.path.join(masks1_corrupt, "01_bad.png"), "wb") as f:
            f.write(b"corrupt-single-mask")

        u_corrupt_mid = external_code.ControlNetUnit(
            enabled=True,
            input_mode=InputMode.BATCH,
            batch_image_dir=imgs3,
            batch_mask_dir=masks_corrupt,
            module="none",
            model="None",
        )
        p_corrupt_mid = make_p()
        p_corrupt_mid.batch_size = 2
        corrupt_mid_list, _ = cn_script.get_input_data(p_corrupt_mid, u_corrupt_mid, DummyPrep(), 16, 16)
        params_corrupt_mid = cn_mod.ControlNetCachedParameters()
        with mock.patch.object(global_state, "get_preprocessor", return_value=DummyPrep()):
            cn_script.process_unit_after_click_generate(p_corrupt_mid, u_corrupt_mid, params_corrupt_mid)

        u_single_corrupt_mask_dir = external_code.ControlNetUnit(
            enabled=True,
            input_mode=InputMode.BATCH,
            batch_image_dir=imgs1,
            batch_mask_dir=masks1_corrupt,
            module="none",
            model="None",
        )
        single_corrupt_dir_err = None
        try:
            cn_script.get_input_data(make_p(), u_single_corrupt_mask_dir, DummyPrep(), 16, 16)
        except Exception as exc:
            single_corrupt_dir_err = exc

        u_nonimg_masks = external_code.ControlNetUnit(
            enabled=True,
            input_mode=InputMode.BATCH,
            batch_image_dir=imgs3,
            batch_mask_dir=masks_nonimg,
            module="none",
            model="None",
        )
        nonimg_mask_list, _ = cn_script.get_input_data(make_p(), u_nonimg_masks, DummyPrep(), 16, 16)

        u_missing_mask_dir = external_code.ControlNetUnit(
            enabled=True,
            input_mode=InputMode.BATCH,
            batch_image_dir=imgs3,
            batch_mask_dir=missing_masks,
            module="none",
            model="None",
        )
        missing_mask_dir_err = None
        try:
            cn_script.get_input_data(make_p(), u_missing_mask_dir, DummyPrep(), 16, 16)
        except Exception as exc:
            missing_mask_dir_err = exc

        # Verify nonexistent batch_mask_dir is isolated per unit in process() instead of silently running without masks
        cn_script_miss_mask = cn_mod.ControlNetForForgeOfficial()
        p_miss_mask = make_p()
        err_buf_miss_mask = io.StringIO()
        u_good_after_miss = external_code.ControlNetUnit(
            enabled=True,
            input_mode=InputMode.SIMPLE,
            image={"image": img_ok_arr, "mask": np.zeros_like(img_ok_arr)},
            module="none",
            model="None",
        )
        with mock.patch.object(global_state, "get_preprocessor", return_value=DummyPrep()), \
             contextlib.redirect_stderr(err_buf_miss_mask):
            cn_script_miss_mask.process(p_miss_mask, u_missing_mask_dir, u_good_after_miss)

        checks["corrupt mask skips pair without misalignment, non-image mask files filtered, nonexistent batch_mask_dir raises FileNotFoundError and is isolated"] = (
            len(corrupt_mid_list) == 2
            and tuple(corrupt_mid_list[0][0][0, 0].tolist()) == (200, 10, 10)
            and tuple(corrupt_mid_list[0][1][0, 0].tolist()) == (50, 50, 50)
            and tuple(corrupt_mid_list[1][0][0, 0].tolist()) == (10, 10, 200)
            and tuple(corrupt_mid_list[1][1][0, 0].tolist()) == (180, 180, 180)
            and params_corrupt_mid.control_cond.shape == (2, 3, 16, 16)
            and params_corrupt_mid.control_mask.shape == (2, 1, 16, 16)
            and isinstance(single_corrupt_dir_err, ValueError)
            and len(nonimg_mask_list) == 3
            and [tuple(pair[0][0, 0].tolist()) for pair in nonimg_mask_list] == [(200, 10, 10), (10, 200, 10), (10, 10, 200)]
            and [tuple(pair[1][0, 0].tolist()) for pair in nonimg_mask_list] == [(40, 40, 40), (120, 120, 120), (220, 220, 220)]
            and isinstance(missing_mask_dir_err, FileNotFoundError)
            and 0 not in cn_script_miss_mask.current_params
            and 1 in cn_script_miss_mask.current_params
            and "ControlNet 0" not in p_miss_mask.extra_generation_params
            and "ControlNet 1" in p_miss_mask.extra_generation_params
            and "ControlNet unit 0 setup" in err_buf_miss_mask.getvalue()
        )

    # 5. InputMode.BATCH with relative batch_image_dir/batch_mask_dir, listfiles called once for masks, corrupt skipped, empty mask dir safe, all-unreadable raises ValueError
    with tempfile.TemporaryDirectory() as td:
        img_sub = os.path.join(td, "rel_imgs")
        mask_sub = os.path.join(td, "rel_masks")
        empty_mask_sub = os.path.join(td, "empty_masks")
        bad_only_sub = os.path.join(td, "bad_only")
        os.makedirs(img_sub)
        os.makedirs(mask_sub)
        os.makedirs(empty_mask_sub)
        os.makedirs(bad_only_sub)

        _save_png(os.path.join(img_sub, "01_ok.png"), (120, 40, 200))
        with open(os.path.join(img_sub, "02_corrupt.png"), "wb") as f:
            f.write(b"corrupt-png-bytes")
        Image.new("RGB", (16, 16), color=(50, 160, 90)).save(os.path.join(img_sub, "03_ok.jpg"), format="JPEG")
        with open(os.path.join(img_sub, "notes.txt"), "w", encoding="utf-8") as f:
            f.write("ignore me")
        _save_png(os.path.join(mask_sub, "mask.png"), (200, 200, 200))
        with open(os.path.join(bad_only_sub, "broken.png"), "wb") as f:
            f.write(b"not-an-image")

        orig_cwd = os.getcwd()
        os.chdir(td)
        try:
            u_rel = external_code.ControlNetUnit(
                enabled=True,
                input_mode=InputMode.BATCH,
                batch_image_dir="rel_imgs",
                batch_mask_dir="rel_masks",
                module="none",
                model="None",
            )
            handler_rel = _ListHandler()
            cn_mod.logger.addHandler(handler_rel)
            with mock.patch.object(shared, "listfiles", wraps=shared.listfiles) as listfiles_spy:
                rel_list, _ = cn_script.get_input_data(make_p(), u_rel, DummyPrep(), 16, 16)
            cn_mod.logger.removeHandler(handler_rel)
            mask_list_calls = [c.args[0] for c in listfiles_spy.call_args_list if c.args[0] == "rel_masks"]

            # Empty batch_mask_dir should NOT raise IndexError
            u_empty_mask = external_code.ControlNetUnit(
                enabled=True,
                input_mode=InputMode.BATCH,
                batch_image_dir="rel_imgs",
                batch_mask_dir="empty_masks",
                module="none",
                model="None",
            )
            empty_mask_list, _ = cn_script.get_input_data(make_p(), u_empty_mask, DummyPrep(), 16, 16)

            # All unreadable batch dir raises ValueError (not ZeroDivisionError) in both get_input_data and process_unit_after_click_generate
            u_bad_dir = external_code.ControlNetUnit(
                enabled=True,
                input_mode=InputMode.BATCH,
                batch_image_dir="bad_only",
                batch_mask_dir="",
                module="none",
                model="None",
            )
            bad_dir_err = None
            try:
                with mock.patch.object(global_state, "get_preprocessor", return_value=DummyPrep()):
                    cn_script.process_unit_after_click_generate(
                        make_p(), u_bad_dir, cn_mod.ControlNetCachedParameters()
                    )
            except Exception as exc:
                bad_dir_err = exc

            # All unreadable gallery raises ValueError
            u_bad_gal = external_code.ControlNetUnit(
                enabled=True,
                input_mode=InputMode.BATCH_UPLOAD,
                batch_input_gallery=[{"name": os.path.join("bad_only", "broken.png")}],
                module="none",
                model="None",
            )
            bad_gal_err = None
            try:
                cn_script.get_input_data(make_p(), u_bad_gal, DummyPrep(), 16, 16)
            except Exception as exc:
                bad_gal_err = exc
        finally:
            os.chdir(orig_cwd)

        checks["relative batch dirs work without prefix duplication, mask listfiles called once, corrupt skipped, empty mask dir and all-unreadable guarded"] = (
            len(rel_list) == 2
            and tuple(rel_list[0][0][0, 0].tolist()) == (120, 40, 200)
            and tuple(rel_list[0][1][0, 0].tolist()) == (200, 200, 200)
            and tuple(rel_list[1][1][0, 0].tolist()) == (200, 200, 200)
            and len(mask_list_calls) == 1
            and any(r.levelno == logging.WARNING and "02_corrupt.png" in r.getMessage() for r in handler_rel.records)
            and len(empty_mask_list) == 2
            and all(m is None for _, m in empty_mask_list)
            and isinstance(bad_dir_err, ValueError)
            and isinstance(bad_gal_err, ValueError)
        )

    # 6. Direct InputMode.MERGE prioritizes multi_inputs_gallery over batch_input_gallery, falls back cleanly, and read_image guards missing/corrupt
    with tempfile.TemporaryDirectory() as td:
        ok_png = os.path.join(td, "ok.png")
        multi_png = os.path.join(td, "multi.png")
        bad_png = os.path.join(td, "corrupt.png")
        missing_png = os.path.join(td, "missing.png")
        _save_png(ok_png, (33, 66, 99))
        _save_png(multi_png, (177, 88, 44))
        with open(bad_png, "wb") as f:
            f.write(b"not-a-png")

        miss_err = None
        try:
            cn_utils.read_image(missing_png)
        except Exception as exc:
            miss_err = exc

        corrupt_err = None
        try:
            cn_utils.read_image(bad_png)
        except Exception as exc:
            corrupt_err = exc

        encoded = cn_utils.read_image(ok_png)
        from modules.api import api as mod_api

        decoded_arr = np.asarray(mod_api.decode_base64_to_image(encoded))

        u_merge_priority = external_code.ControlNetUnit(
            enabled=True,
            input_mode=InputMode.MERGE,
            multi_inputs_gallery=[{"name": multi_png}],
            batch_input_gallery=[{"name": ok_png}],
            batch_mask_gallery=[],
            module="none",
            model="None",
        )
        merge_priority_list, _ = cn_script.get_input_data(make_p(), u_merge_priority, DummyPrep(), 16, 16)

        u_merge_direct = external_code.ControlNetUnit(
            enabled=True,
            input_mode=InputMode.MERGE,
            batch_input_gallery=[{"name": bad_png}, {"name": ok_png}],
            batch_mask_gallery=[],
            module="none",
            model="None",
        )
        merge_list, _ = cn_script.get_input_data(make_p(), u_merge_direct, DummyPrep(), 16, 16)

        checks["read_image raises FileNotFoundError/ValueError on missing/corrupt and InputMode.MERGE prioritizes multi_inputs_gallery and guards cv2.imread"] = (
            isinstance(miss_err, FileNotFoundError)
            and isinstance(corrupt_err, ValueError)
            and tuple(decoded_arr[0, 0, :3].tolist()) == (33, 66, 99)
            and len(merge_priority_list) == 1
            and tuple(merge_priority_list[0][0][0, 0].tolist()) == (177, 88, 44)
            and len(merge_list) == 1
            and tuple(merge_list[0][0][0, 0].tolist()) == (33, 66, 99)
            and merge_list[0][1] is None
        )

    # 7. Batch Folder accepts .webp/.tif/.tiff and mixed .png+.webp masks 1:1, and warns when mask dir has only unsupported files
    with tempfile.TemporaryDirectory() as td:
        imgs3 = os.path.join(td, "imgs")
        masks_webp = os.path.join(td, "masks_webp")
        masks_tif = os.path.join(td, "masks_tif")
        masks_mixed = os.path.join(td, "masks_mixed")
        masks_gif_only = os.path.join(td, "masks_gif")
        for d in (imgs3, masks_webp, masks_tif, masks_mixed, masks_gif_only):
            os.makedirs(d)

        _save_png(os.path.join(imgs3, "01.png"), (200, 10, 10))
        _save_png(os.path.join(imgs3, "02.png"), (10, 200, 10))
        _save_png(os.path.join(imgs3, "03.png"), (10, 10, 200))

        for name, val in (("01.webp", 60), ("02.WEBP", 120), ("03.webp", 200)):
            Image.new("RGB", (16, 16), color=(val, val, val)).save(os.path.join(masks_webp, name), format="WEBP", lossless=True)
        for name, val in (("01.tif", 70), ("02.tiff", 140), ("03.TIF", 210)):
            Image.new("RGB", (16, 16), color=(val, val, val)).save(os.path.join(masks_tif, name), format="TIFF")
        _save_png(os.path.join(masks_mixed, "01.png"), (60, 60, 60))
        Image.new("RGB", (16, 16), color=(120, 120, 120)).save(os.path.join(masks_mixed, "02.webp"), format="WEBP", lossless=True)
        Image.new("RGB", (16, 16), color=(200, 200, 200)).save(os.path.join(masks_mixed, "03.jfif"), format="JPEG")
        Image.new("RGB", (16, 16), color=(90, 90, 90)).save(os.path.join(masks_gif_only, "01.gif"), format="GIF")

        u_webp = external_code.ControlNetUnit(enabled=True, input_mode=InputMode.BATCH, batch_image_dir=imgs3, batch_mask_dir=masks_webp, module="none", model="None")
        u_tif = external_code.ControlNetUnit(enabled=True, input_mode=InputMode.BATCH, batch_image_dir=imgs3, batch_mask_dir=masks_tif, module="none", model="None")
        u_mixed = external_code.ControlNetUnit(enabled=True, input_mode=InputMode.BATCH, batch_image_dir=imgs3, batch_mask_dir=masks_mixed, module="none", model="None")
        u_gif = external_code.ControlNetUnit(enabled=True, input_mode=InputMode.BATCH, batch_image_dir=imgs3, batch_mask_dir=masks_gif_only, module="none", model="None")

        webp_list, _ = cn_script.get_input_data(make_p(), u_webp, DummyPrep(), 16, 16)
        tif_list, _ = cn_script.get_input_data(make_p(), u_tif, DummyPrep(), 16, 16)
        mixed_mask_list, _ = cn_script.get_input_data(make_p(), u_mixed, DummyPrep(), 16, 16)

        handler_gif = _ListHandler()
        cn_mod.logger.addHandler(handler_gif)
        try:
            gif_list, _ = cn_script.get_input_data(make_p(), u_gif, DummyPrep(), 16, 16)
        finally:
            cn_mod.logger.removeHandler(handler_gif)

        checks["Batch Folder accepts .webp/.tif/.tiff and mixed masks 1:1 and warns on unsupported-only mask dir"] = (
            len(webp_list) == 3
            and [int(pair[1][0, 0, 0]) for pair in webp_list] == [60, 120, 200]
            and len(tif_list) == 3
            and [int(pair[1][0, 0, 0]) for pair in tif_list] == [70, 140, 210]
            and len(mixed_mask_list) == 3
            and [int(pair[1][0, 0, 0]) for pair in mixed_mask_list] == [60, 120, 200]
            and len(gif_list) == 3
            and all(pair[1] is None for pair in gif_list)
            and any(r.levelno == logging.WARNING and "no mask images" in r.getMessage() for r in handler_gif.records)
        )

    # 8. process() reuses cached enabled_units across hooks (Multi-Inputs file removed after process) and hires-only failure keeps already-applied unit active
    with tempfile.TemporaryDirectory() as td:
        multi_file = os.path.join(td, "multi_live.png")
        _save_png(multi_file, (90, 140, 190))
        u_multi_live = external_code.ControlNetUnit(
            enabled=True,
            input_mode=InputMode.MERGE,
            multi_inputs_gallery=[{"name": multi_file}],
            module="none",
            model="m_multi [1]",
            weight=1.0,
        )
        u_simple_live = external_code.ControlNetUnit(
            enabled=True,
            input_mode=InputMode.SIMPLE,
            image={"image": img_ok_arr, "mask": np.zeros_like(img_ok_arr)},
            module="none",
            model="m_simple [2]",
            weight=0.5,
        )
        cn_script_stable = cn_mod.ControlNetForForgeOfficial()
        p_stable = make_p()
        seen_before = []
        seen_post = []
        with mock.patch.object(global_state, "get_preprocessor", return_value=DummyPrep()), \
             mock.patch.object(cn_script_stable, "process_unit_after_click_generate", side_effect=ok_setup), \
             mock.patch.object(cn_script_stable, "process_unit_before_every_sampling", side_effect=lambda p, u, pr, *a, **kw: seen_before.append((u.model, u.weight, pr.model.name))), \
             mock.patch.object(cn_script_stable, "process_unit_after_every_sampling", side_effect=lambda p, u, pr, pp, *a, **kw: seen_post.append((u.model, u.weight, pr.model.name))):
            cn_script_stable.process(p_stable, u_multi_live, u_simple_live)
            os.remove(multi_file)
            cn_script_stable.process_before_every_sampling(p_stable, u_multi_live, u_simple_live)
            cn_script_stable.postprocess_batch_list(p_stable, None, u_multi_live, u_simple_live)
            cn_script_stable.postprocess(p_stable, None, u_multi_live, u_simple_live)

        # Hires-only failure preserves already-applied unit for next iteration
        cn_script_hr = cn_mod.ControlNetForForgeOfficial()
        p_hr = make_p()
        hr_calls = []
        call_num = {"n": 0}

        def fail_second_pass(p, u, pr, *a, **kw):
            if u.model == "m_hr [1]":
                call_num["n"] += 1
                if call_num["n"] == 2:
                    raise RuntimeError("hires-only boom")
            hr_calls.append((call_num["n"], u.model))

        u_hr_flaky = external_code.ControlNetUnit(enabled=True, module="none", model="m_hr [1]")
        u_hr_ok = external_code.ControlNetUnit(enabled=True, module="none", model="m_ok [2]")
        err_buf_hr = io.StringIO()
        with mock.patch.object(global_state, "get_preprocessor", return_value=DummyPrep()), \
             mock.patch.object(cn_script_hr, "process_unit_after_click_generate", side_effect=ok_setup), \
             mock.patch.object(cn_script_hr, "process_unit_before_every_sampling", side_effect=fail_second_pass), \
             contextlib.redirect_stderr(err_buf_hr):
            cn_script_hr.process(p_hr, u_hr_flaky, u_hr_ok)
            cn_script_hr.process_before_every_sampling(p_hr, u_hr_flaky, u_hr_ok)  # it0 base: ok -> applied=True
            cn_script_hr.process_before_every_sampling(p_hr, u_hr_flaky, u_hr_ok)  # it0 hires: raises
            cn_script_hr.process_before_every_sampling(p_hr, u_hr_flaky, u_hr_ok)  # it1 base: still active

        checks["cached enabled_units prevents Multi-Inputs index drift across hooks and hires-only failure keeps already-applied unit active"] = (
            seen_before == [("m_multi [1]", 1.0, "m_multi [1]"), ("m_simple [2]", 0.5, "m_simple [2]")]
            and seen_post == [("m_multi [1]", 1.0, "m_multi [1]"), ("m_simple [2]", 0.5, "m_simple [2]")]
            and cn_script_stable.enabled_units is None
            and hr_calls == [(1, "m_hr [1]"), (1, "m_ok [2]"), (2, "m_ok [2]"), (3, "m_hr [1]"), (3, "m_ok [2]")]
            and cn_script_hr.current_params.get(0) is not None
            and "ControlNet 0" in p_hr.extra_generation_params
        )

    # 6. bound_check_params preserves float defaults (reference_*, mlsd, normalmap_midas, mediapipe_face) and int defaults (canny, tile_colorfix)
    from modules_forge.supported_preprocessor import Preprocessor, PreprocessorParameter

    def _make_slider_prep(res_val, s1_kwargs, s2_kwargs):
        prep = Preprocessor()
        prep.slider_resolution = PreprocessorParameter(label="Resolution", value=res_val, minimum=64, maximum=2048, step=8, visible=True)
        prep.slider_1 = PreprocessorParameter(**s1_kwargs) if s1_kwargs is not None else PreprocessorParameter(visible=False)
        prep.slider_2 = PreprocessorParameter(**s2_kwargs) if s2_kwargs is not None else PreprocessorParameter(visible=False)
        return prep

    slider_preps = {
        "reference_only": _make_slider_prep(512, dict(label="Style Fidelity", value=0.5, minimum=0.0, maximum=1.0, step=0.01, visible=True), None),
        "reference_adain": _make_slider_prep(512, dict(label="Style Fidelity", value=0.5, minimum=0.0, maximum=1.0, step=0.01, visible=True), None),
        "reference_adain+attn": _make_slider_prep(512, dict(label="Style Fidelity", value=0.5, minimum=0.0, maximum=1.0, step=0.01, visible=True), None),
        "mlsd": _make_slider_prep(512, dict(label="Value Threshold", value=0.1, minimum=0.01, maximum=2.0, step=0.01, visible=True), dict(label="Distance Threshold", value=0.1, minimum=0.01, maximum=20.0, step=0.01, visible=True)),
        "normalmap_midas": _make_slider_prep(512, dict(label="Background Threshold", value=0.4, minimum=0.0, maximum=1.0, step=0.01, visible=True), None),
        "mediapipe_face": _make_slider_prep(512, dict(label="Max Faces", value=1, minimum=1, maximum=10, step=1, visible=True), dict(label="Min Confidence", value=0.5, minimum=0.01, maximum=1.0, step=0.01, visible=True)),
        "canny": _make_slider_prep(512, dict(label="Low Threshold", value=100, minimum=1, maximum=255, step=1, visible=True), dict(label="High Threshold", value=200, minimum=1, maximum=255, step=1, visible=True)),
        "tile_colorfix": _make_slider_prep(512, dict(label="Variation", value=8.0, minimum=3.0, maximum=32.0, step=1.0, visible=True), None),
    }

    with mock.patch.object(global_state, "get_preprocessor", side_effect=lambda name: slider_preps.get(name)):
        ref_units = {}
        for k in ("reference_only", "reference_adain", "reference_adain+attn"):
            u_omitted = external_code.ControlNetUnit(module=k)
            cn_mod.ControlNetForForgeOfficial.bound_check_params(u_omitted)
            u_zero = external_code.ControlNetUnit(module=k, threshold_a=0.0)
            cn_mod.ControlNetForForgeOfficial.bound_check_params(u_zero)
            u_explicit = external_code.ControlNetUnit(module=k, threshold_a=0.75)
            cn_mod.ControlNetForForgeOfficial.bound_check_params(u_explicit)
            ref_units[k] = (u_omitted.threshold_a, type(u_omitted.threshold_a), u_zero.threshold_a, u_explicit.threshold_a)

        u_mlsd = external_code.ControlNetUnit(module="mlsd")
        cn_mod.ControlNetForForgeOfficial.bound_check_params(u_mlsd)
        u_midas = external_code.ControlNetUnit(module="normalmap_midas")
        cn_mod.ControlNetForForgeOfficial.bound_check_params(u_midas)
        u_mp = external_code.ControlNetUnit(module="mediapipe_face")
        cn_mod.ControlNetForForgeOfficial.bound_check_params(u_mp)
        u_canny = external_code.ControlNetUnit(module="canny")
        cn_mod.ControlNetForForgeOfficial.bound_check_params(u_canny)
        u_tile = external_code.ControlNetUnit(module="tile_colorfix")
        cn_mod.ControlNetForForgeOfficial.bound_check_params(u_tile)

    checks["bound_check_params preserves float slider defaults without int truncation while keeping integer sliders as int"] = (
        all(ref_units[k] == (0.5, float, 0.0, 0.75) for k in ("reference_only", "reference_adain", "reference_adain+attn"))
        and (u_mlsd.threshold_a, u_mlsd.threshold_b) == (0.1, 0.1)
        and u_midas.threshold_a == 0.4
        and (u_mp.threshold_a, type(u_mp.threshold_a), u_mp.threshold_b, type(u_mp.threshold_b)) == (1, int, 0.5, float)
        and (u_canny.processor_res, type(u_canny.processor_res), u_canny.threshold_a, type(u_canny.threshold_a), u_canny.threshold_b, type(u_canny.threshold_b)) == (512, int, 100, int, 200, int)
        and (u_tile.threshold_a, type(u_tile.threshold_a)) == (8.0, float)
    )

    check_resolution_controls(checks, cn_mod)
    return checks


def check_resolution_controls(checks, cn_mod):
    import base64

    import numpy as np
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from PIL import Image

    importlib.import_module("scripts.legacy_preprocessors")
    from lib_controlnet import api, external_code, global_state, infotext
    from lib_controlnet.controlnet_ui.controlnet_ui_group import ControlNetUiGroup

    group = mock.MagicMock()
    group.openpose_editor.outputs.return_value = []
    group.openpose_editor.update.return_value = []
    ControlNetUiGroup.register_build_sliders(group)
    build = group.module.change.call_args.args[0]
    ControlNetUiGroup.register_run_annotator(group)
    preview = group.trigger_preprocessor.click.call_args.kwargs["fn"]
    standard = "lineart_standard (from white bg & black line)"
    resized = (
        "lineart_anime", "lineart_anime_denoise", "lineart_coarse", "lineart_realistic", standard,
        "scribble_pidinet", "softedge_pidinet", "softedge_pidisafe", "t2ia_sketch_pidi",
        "depth_anything", "depth_anything_v2", "depth_zoe", "instant_id_face_embedding",
        "instant_id_face_keypoints", "openpose_face", "openpose_faceonly", "openpose_hand",
        "seg_ofade20k", "seg_ofcoco", "shuffle",
    )
    for name in resized:
        slider = build(name, False)[0]
        assert slider["visible"] and slider["value"] == 512 and slider["step"] == 8, name
        assert build(name, True)[0]["visible"] is False, name
        for stale in (None, -1, 0, 0.5, 384):
            unit = external_code.ControlNetUnit(module=name, processor_res=stale)
            cn_mod.ControlNetForForgeOfficial.bound_check_params(unit)
            assert unit.processor_res == (384 if stale == 384 else 512), (name, stale)
    checks["resolution controls and unit defaults for legacy image preprocessors"] = True
    hidden = ("invert (from white bg & black line)", "inpaint_only+lama_variant",
              "reference_only_variant", "recolor_intensity_variant", "tile_resample_variant")
    checks["fixed-size and resolution-independent modules keep the slider hidden"] = all(
        not build(name, False)[0]["visible"] for name in hidden
    )

    restored = infotext.parse_unit("Module: lineart_anime, Processor Res: None")
    assert restored.processor_res == -1
    cn_mod.ControlNetForForgeOfficial.bound_check_params(restored)
    checks["missing preset resolution is resolved before processing"] = restored.processor_res == 512
    assert global_state.resolve_resolution(global_state.get_preprocessor(standard), 96) == 96

    # This preprocessor executes real resize and filtering without downloading weights.
    image = np.random.default_rng(0).integers(0, 256, (64, 96, 3), dtype=np.uint8)
    mode = external_code.ResizeMode.INNER_FIT
    for res, pixel_perfect, expected in [(0.5, False, 512), (96, False, 96), (0.5, True, 128)]:
        output = preview(image, None, standard, res, 1, 1, 192, 128, pixel_perfect, mode.value)[1]
        assert output.shape == (expected, expected * 3 // 2, 3)
    checks["preview uses a valid resolution and still respects Pixel Perfect"] = True
    checks["Pixel Perfect handles extreme Outer Fit aspect ratios without zero or default-size fallback"] = (
        external_code.pixel_perfect_resolution(np.zeros((1, 512, 3)), 128, 192, external_code.ResizeMode.OUTER_FIT) == 1
    )

    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    app = FastAPI()
    api.controlnet_api(None, app)
    with TestClient(app) as client:
        for res, expected in [(0, 512), (-1, 512), (96, 96)]:
            result = client.post("/controlnet/detect", json={
                "controlnet_module": standard, "controlnet_input_images": [encoded], "controlnet_processor_res": res,
            })
            assert result.status_code == 200
            with Image.open(io.BytesIO(base64.b64decode(result.json()["images"][0]))) as output:
                assert output.size == (expected * 3 // 2, expected)
    checks["detect API defaults invalid resolutions and preserves explicit sizes"] = True


def main() -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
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
        checks = run_checks()

    for name, ok in checks.items():
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_controlnet_batch_and_isolation():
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
