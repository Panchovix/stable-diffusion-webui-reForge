import importlib
import os
import subprocess
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CN_ROOT = os.path.join(ROOT, "extensions-builtin", "sd_forge_controlnet")


def external_code_checks():
    import numpy as np
    from PIL import Image

    if CN_ROOT not in sys.path:
        sys.path.insert(0, CN_ROOT)

    from lib_controlnet import external_code
    from modules import scripts

    checks = {}

    class DummyControlNetScript:
        args_from = 2
        args_to = 5

        def title(self):
            return "ControlNet"

    class OtherScript:
        args_from = 0
        args_to = 2

        def title(self):
            return "Other"

    runner = scripts.ScriptRunner()
    cn_script = DummyControlNetScript()
    runner.alwayson_scripts = [OtherScript(), cn_script]

    checks["find_cn_script locates ControlNet case-insensitively"] = (
        external_code.find_cn_script(runner) is cn_script
        and external_code.find_cn_script(None) is None
    )

    arr = np.full((16, 16, 3), 120, dtype=np.uint8)
    pil_img = Image.new("RGB", (16, 16), color=(10, 20, 30))
    dict_img = {"image": np.full((16, 16, 3), 200, dtype=np.uint8)}

    u0 = external_code.ControlNetUnit(enabled=True, image=arr)
    u1 = external_code.ControlNetUnit(enabled=True, image=pil_img)
    u2 = external_code.ControlNetUnit(enabled=False, image=dict_img)

    p = types.SimpleNamespace(
        scripts=runner,
        script_args=("x", "y", u0, u1, u2),
    )

    units = external_code.get_all_units_in_processing(p)
    checks["get_all_units_in_processing normalizes numpy, PIL and maskless dict images without mutating tuple"] = (
        len(units) == 3
        and isinstance(units[0].image, dict)
        and isinstance(units[0].image["image"], np.ndarray)
        and np.array_equal(units[0].image["image"], arr)
        and np.array_equal(units[0].image["mask"], np.zeros_like(arr))
        and isinstance(units[1].image, dict)
        and units[1].image["image"].dtype == np.uint8
        and units[1].image["image"].shape == (16, 16, 3)
        and np.array_equal(units[2].image["mask"], np.zeros_like(dict_img["image"]))
        and external_code.get_single_unit_from(p.script_args, 1).enabled is True
        and external_code.get_single_unit_from(p.script_args, 99) is None
    )

    new_u0 = external_code.ControlNetUnit(enabled=True, image=pil_img, weight=0.65)
    external_code.update_cn_script_in_processing(p, [new_u0])
    updated_units = external_code.get_all_units_in_processing(p)
    checks["update_cn_script_in_processing updates provided slots, preserves remaining slots and keeps tuple type"] = (
        isinstance(p.script_args, tuple)
        and updated_units[0].weight == 0.65
        and isinstance(updated_units[0].image["image"], np.ndarray)
        and updated_units[1].enabled is True
        and updated_units[2].enabled is False
    )

    p_short = types.SimpleNamespace(scripts=runner, script_args=())
    external_code.update_cn_script_in_processing(p_short, [external_code.ControlNetUnit(enabled=True, image=arr)])
    checks["update_cn_script_in_processing extends short/empty tuple script_args to args_to as list"] = (
        isinstance(p_short.script_args, list)
        and len(p_short.script_args) == 5
        and p_short.script_args[2].enabled is True
        and p_short.script_args[3].enabled is False
    )

    import base64
    import io

    rgba_buf = io.BytesIO()
    Image.new("RGBA", (8, 8), color=(10, 20, 30, 128)).save(rgba_buf, format="PNG")
    b64_rgba = base64.b64encode(rgba_buf.getvalue()).decode("ascii")
    from_dict_unit = external_code.to_processing_unit({"image": b64_rgba})
    from_obj_unit = external_code.to_processing_unit(external_code.ControlNetUnit(image=b64_rgba))
    checks["to_processing_unit decodes base64 RGBA identically for dict and ControlNetUnit"] = (
        np.array_equal(from_dict_unit.image["image"], from_obj_unit.image["image"])
        and np.array_equal(from_dict_unit.image["mask"], from_obj_unit.image["mask"])
    )

    import importlib.util
    import torch

    legacy_root = os.path.join(ROOT, "extensions-builtin", "forge_legacy_preprocessors")
    if legacy_root not in sys.path:
        sys.path.insert(0, legacy_root)
    cn_path = os.path.join(CN_ROOT, "scripts", "controlnet.py")
    spec = importlib.util.spec_from_file_location("cn_script_mod", cn_path)
    cn_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cn_mod)

    control_cond = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).reshape(2, 3, 4, 4)
    p_iter = types.SimpleNamespace(batch_size=2, iteration=0)
    sliced = []
    for it in range(3):
        p_iter.iteration = it
        sliced.append(cn_mod._slice_control_tensor(control_cond, p_iter))

    control_cond_3 = torch.arange(3 * 3 * 4 * 4, dtype=torch.float32).reshape(3, 3, 4, 4)
    p_iter_b2 = types.SimpleNamespace(batch_size=2, iteration=1)
    sliced_wrap = cn_mod._slice_control_tensor(control_cond_3, p_iter_b2)

    checks["_slice_control_tensor cycles control tensors across expanded n_iter iterations without IndexError"] = (
        len(sliced) == 3
        and all(torch.equal(s, control_cond) for s in sliced)
        and torch.equal(sliced_wrap, torch.stack([control_cond_3[2], control_cond_3[0]]))
        and cn_mod._slice_control_tensor(None, p_iter) is None
    )

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = external_code_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_controlnet_external_code():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
