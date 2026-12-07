import importlib
import importlib.util
import os
import subprocess
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CN_ROOT = os.path.join(ROOT, "extensions-builtin", "sd_forge_controlnet")
LEGACY_ROOT = os.path.join(ROOT, "extensions-builtin", "forge_legacy_preprocessors")
INPAINT_ROOT = os.path.join(ROOT, "extensions-builtin", "forge_preprocessor_inpaint")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def union_inpaint_checks():
    import torch
    from modules_forge.supported_controlnet import ControlNetPatcher

    for p in (CN_ROOT, LEGACY_ROOT, INPAINT_ROOT):
        if p not in sys.path:
            sys.path.insert(0, p)

    inpaint_mod = load_module("preprocessor_inpaint", os.path.join(INPAINT_ROOT, "scripts", "preprocessor_inpaint.py"))
    cn_mod = load_module("cn_script_mod", os.path.join(CN_ROOT, "scripts", "controlnet.py"))
    from lib_controlnet import external_code
    from lib_controlnet.enums import ControlNetUnionControlType

    checks = {}

    prep = inpaint_mod.PreprocessorInpaint()
    prep_only = inpaint_mod.PreprocessorInpaintOnly()
    checks["PreprocessorInpaint includes union and promax in model_filename_filters"] = (
        prep.model_filename_filters == ['inpaint', 'union', 'promax']
    )

    cond = torch.full((1, 3, 8, 8), 0.5, dtype=torch.float32)
    mask = torch.zeros((1, 1, 8, 8), dtype=torch.float32)
    mask[:, :, :4, :] = 1.0

    union_model = types.SimpleNamespace(is_union=lambda: True)
    plain_model = types.SimpleNamespace(is_union=lambda: False)

    out_union, out_union_mask = prep.process_before_every_sampling(None, cond, mask, params=types.SimpleNamespace(model=union_model))
    out_plain, out_plain_mask = prep.process_before_every_sampling(None, cond, mask, params=types.SimpleNamespace(model=plain_model))
    checks["PreprocessorInpaint fills masked pixels with 0.0 for union ControlNet and -1.0 for non-union"] = (
        out_union_mask is None
        and out_plain_mask is None
        and torch.allclose(out_union[:, :, :4, :], torch.zeros((1, 3, 4, 8)))
        and torch.allclose(out_union[:, :, 4:, :], torch.full((1, 3, 4, 8), 0.5))
        and torch.allclose(out_plain[:, :, :4, :], torch.full((1, 3, 4, 8), -1.0))
        and torch.allclose(out_plain[:, :, 4:, :], torch.full((1, 3, 4, 8), 0.5))
    )

    def make_fake_proc():
        fake_vae = types.SimpleNamespace(encode=lambda pixels: torch.zeros((1, 4, 1, 1), dtype=torch.float32))
        fake_unet = types.SimpleNamespace(
            model=types.SimpleNamespace(latent_format=types.SimpleNamespace(process_in=lambda x: x)),
            clone=lambda: types.SimpleNamespace(
                set_model_sampler_pre_cfg_function=lambda fn: None,
                set_model_sampler_post_cfg_function=lambda fn: None,
            ),
        )
        return types.SimpleNamespace(sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(vae=fake_vae, unet=fake_unet)))

    out_only_union, _ = prep_only.process_before_every_sampling(make_fake_proc(), cond, mask, params=types.SimpleNamespace(model=union_model))
    out_only_plain, _ = prep_only.process_before_every_sampling(make_fake_proc(), cond, mask, params=types.SimpleNamespace(model=plain_model))
    checks["PreprocessorInpaintOnly fills masked pixels with 0.0 for union ControlNet and -1.0 for non-union"] = (
        torch.allclose(out_only_union[:, :, :4, :], torch.zeros((1, 3, 4, 8)))
        and torch.allclose(out_only_plain[:, :, :4, :], torch.full((1, 3, 4, 8), -1.0))
    )

    class FakePatcher(ControlNetPatcher):
        def __init__(self, union_flag):
            self._union_flag = union_flag

        def is_union(self):
            return self._union_flag

    unit_unknown = external_code.ControlNetUnit(union_control_type=ControlNetUnionControlType.UNKNOWN)
    unit_depth = external_code.ControlNetUnit(union_control_type=ControlNetUnionControlType.DEPTH)

    ct_union_inpaint = cn_mod.ControlNetForForgeOfficial.union_control_type(unit_unknown, FakePatcher(True), prep)
    ct_union_plain_prep = cn_mod.ControlNetForForgeOfficial.union_control_type(unit_unknown, FakePatcher(True), types.SimpleNamespace(tags=['Canny']))
    ct_union_explicit = cn_mod.ControlNetForForgeOfficial.union_control_type(unit_depth, FakePatcher(True), prep)
    ct_non_union = cn_mod.ControlNetForForgeOfficial.union_control_type(unit_unknown, FakePatcher(False), prep)

    checks["union_control_type returns [7] (repaint) for UNKNOWN + Inpaint preprocessor on union ControlNet and None on non-union"] = (
        ct_union_inpaint == [7]
        and ct_union_plain_prep == []
        and len(ct_union_explicit) == 1 and ct_union_explicit != [7]
        and ct_non_union is None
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
        checks = union_inpaint_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_union_inpaint():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
