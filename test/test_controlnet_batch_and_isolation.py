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
    from lib_controlnet.enums import InputMode

    cn_path = os.path.join(CN_ROOT, "scripts", "controlnet.py")
    spec = importlib.util.spec_from_file_location("cn_batch_isolation_script", cn_path)
    cn_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cn_mod)

    checks: dict[str, bool] = {}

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
    checks["ext_controlnet#1: unit 0 setup failure is isolated, infotext has ONLY ControlNet 1, no KeyError across phases"] = (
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

    # 2. Per-unit failure isolation during process_before_every_sampling() and postprocess_batch_list() (SD + native)
    cn_script2 = cn_mod.ControlNetForForgeOfficial()
    u_a = external_code.ControlNetUnit(enabled=True, module="canny", model="m0 [1]")
    u_b = external_code.ControlNetUnit(enabled=True, module="canny", model="m1 [2]")

    def ok_setup(p, unit, params, *args, **kwargs):
        params.preprocessor = DummyPrep()
        params.model = DummyModel(unit.model, union=False)
        params.control_cond = torch.zeros((1, 3, 16, 16))
        params.control_cond_for_hr_fix = params.control_cond

    before_runs = []
    post_runs = []

    def fail0_before(p, unit, params, *args, **kwargs):
        if unit.model == "m0 [1]":
            raise RuntimeError("before sampling failed")
        before_runs.append(unit.model)

    def fail0_after(p, unit, params, pp, *args, **kwargs):
        if unit.model == "m0 [1]":
            raise RuntimeError("postprocess failed")
        post_runs.append(unit.model)

    p2 = make_p()
    err_buf2 = io.StringIO()
    with mock.patch.object(global_state, "controlnet_filename_dict", {"None": "none", "m0 [1]": "/x/m0.safetensors", "m1 [2]": "/x/m1.safetensors"}), \
         mock.patch.object(model_index, "control_file", return_value=None), \
         mock.patch.object(global_state, "get_preprocessor", return_value=DummyPrep()), \
         mock.patch.object(cn_script2, "process_unit_after_click_generate", side_effect=ok_setup), \
         mock.patch.object(cn_script2, "process_unit_before_every_sampling", side_effect=fail0_before), \
         mock.patch.object(cn_script2, "process_unit_after_every_sampling", side_effect=fail0_after), \
         contextlib.redirect_stderr(err_buf2):
        cn_script2.process(p2, u_a, u_b)
        cn_script2.process_before_every_sampling(p2, u_a, u_b)
        cn_script2.postprocess_batch_list(p2, types.SimpleNamespace(), u_a, u_b)

    native_runs = []
    native_p = make_p()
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

    checks["ext_controlnet#1: unit 0 failure in before_sampling/postprocess/native_unit does not block unit 1"] = (
        before_runs == ["m1 [2]"]
        and post_runs == ["m1 [2]"]
        and "ControlNet 0" in p2.extra_generation_params
        and "ControlNet 1" in p2.extra_generation_params
        and "ControlNet unit 0 before sampling" in err_buf2.getvalue()
        and "ControlNet unit 0 postprocess" in err_buf2.getvalue()
        and native_runs == ["m1 [2]"]
        and "ControlNet unit 0 before sampling" in err_buf_native.getvalue()
    )

    # 3. native_skip (reason is not None) still sets current_params[0]=None, preserves infotext for skipped unit, and runs unit 1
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

    checks["ext_controlnet#1: native_skip sets current_params[0]=None, strips union type on ControlNet 0, runs unit 1"] = (
        cn_script_skip.current_params.get(0) is None
        and cn_script_skip.current_params.get(1) is not None
        and skip_before == ["plain [2]"]
        and p_skip.extra_generation_params.get("ControlNet 0") == cn_infotext.serialize_unit(external_code.ControlNetUnit(enabled=True, module="canny", model="lllite [1]"))
        and "ControlNet 1" in p_skip.extra_generation_params
    )

    # 4. InputMode.BATCH with batch_input_gallery + batch_mask_gallery (Batch Upload tab path)
    with tempfile.TemporaryDirectory() as td:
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

        # 4a. 1:1 gallery + mask gallery with empty batch_image_dir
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
        prep = DummyPrep()
        input_list, _ = cn_script.get_input_data(p_gal, u_gallery, prep, 16, 16)
        params_gal = cn_mod.ControlNetCachedParameters()
        with mock.patch.object(global_state, "get_preprocessor", return_value=prep):
            cn_script.process_unit_after_click_generate(p_gal, u_gallery, params_gal)

        # 4b. Single mask broadcast + corrupt mask skipped + corrupt image skipped in gallery
        u_gallery_mixed = external_code.ControlNetUnit(
            enabled=True,
            input_mode=InputMode.BATCH,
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

        u_gallery_corrupt_mask = external_code.ControlNetUnit(
            enabled=True,
            input_mode=InputMode.BATCH,
            batch_input_gallery=[{"name": g_img0}],
            batch_mask_gallery=[{"name": g_bad}],
            module="none",
            model="None",
        )
        corrupt_mask_list, _ = cn_script.get_input_data(make_p(), u_gallery_corrupt_mask, prep, 16, 16)

        checks["ext_controlnet#2: InputMode.BATCH reads batch_input_gallery & batch_mask_gallery in RGB, broadcasts/skips corrupt safely"] = (
            len(input_list) == 2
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
            and len(corrupt_mask_list) == 1
            and corrupt_mask_list[0][1] is None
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
                input_mode=InputMode.BATCH,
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

        checks["ext_controlnet#2: relative batch dirs work without prefix duplication, mask listfiles called once, corrupt skipped, empty mask dir & all-unreadable guarded"] = (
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

    # 6. Direct InputMode.MERGE fallback in get_input_data & lib_controlnet/utils.py read_image guards
    with tempfile.TemporaryDirectory() as td:
        ok_png = os.path.join(td, "ok.png")
        bad_png = os.path.join(td, "corrupt.png")
        missing_png = os.path.join(td, "missing.png")
        _save_png(ok_png, (33, 66, 99))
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

        u_merge_direct = external_code.ControlNetUnit(
            enabled=True,
            input_mode=InputMode.MERGE,
            batch_input_gallery=[{"name": bad_png}, {"name": ok_png}],
            batch_mask_gallery=[],
            module="none",
            model="None",
        )
        merge_list, _ = cn_script.get_input_data(make_p(), u_merge_direct, DummyPrep(), 16, 16)

        checks["ext_controlnet#2: read_image raises FileNotFoundError/ValueError on missing/corrupt and InputMode.MERGE direct path guards cv2.imread"] = (
            isinstance(miss_err, FileNotFoundError)
            and isinstance(corrupt_err, ValueError)
            and tuple(decoded_arr[0, 0, :3].tolist()) == (33, 66, 99)
            and len(merge_list) == 1
            and tuple(merge_list[0][0][0, 0].tolist()) == (33, 66, 99)
            and merge_list[0][1] is None
        )

    return checks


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
