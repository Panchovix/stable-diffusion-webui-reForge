from copy import copy
import importlib.util
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_module(name, *rel_parts):
    path = os.path.join(ROOT, *rel_parts)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_checks():
    from modules import scripts, shared, shared_items
    from modules_forge import family_controls

    checks = {}

    xyz_mod = load_module("xyz_grid_tested", "scripts", "xyz_grid.py")
    expected_native_labels = [
        "Shift",
        "Variant",
        "Mu by resolution",
        "Text Encoder",
        "UNet dtype",
        "Attention kernel",
    ]
    axes_by_label = {ax.label: ax for ax in xyz_mod.axis_options}
    choices_ok = True
    for label in ("Mu by resolution", "Text Encoder", "UNet dtype", "Attention kernel"):
        vals = axes_by_label[label].choices()
        if not isinstance(vals, list) or len(vals) == 0:
            choices_ok = False
    checks["xyz_grid defines native Shift/Variant/Mu/TE/UNet dtype/Attention kernel axes with valid choices"] = (
        all(lbl in axes_by_label for lbl in expected_native_labels)
        and choices_ok
        and "Automatic" in axes_by_label["UNet dtype"].choices()
        and "sage" in axes_by_label["Attention kernel"].choices()
        and len(axes_by_label["Text Encoder"].choices()) == len(shared_items.sd_text_encoder_items())
    )

    # Verify per-cell isolation and setup_values override preservation
    parent_p = types.SimpleNamespace(shift=1.0, variant="turbo", mu_by_resolution=False, override_settings={})
    cell_a = copy(parent_p)
    cell_b = copy(parent_p)
    axes_by_label["Shift"].apply(cell_a, 3.5, [3.5, 5.0])
    axes_by_label["Variant"].apply(cell_a, "raw", ["raw"])
    axes_by_label["Mu by resolution"].apply(cell_b, "True", ["True"])

    fake_family = types.SimpleNamespace(
        kind="image",
        defaults={"mu_by_resolution": False},
        variants={"turbo": {}, "raw": {"defaults": {"mu_by_resolution": True}}},
        recipes={},
        features=(),
        reference_images=0,
        mu=True,
    )
    import comfy.model_sampling
    fake_sampling = comfy.model_sampling.ModelSamplingFlux()
    checkpoint = (types.SimpleNamespace(filename="/tmp/krea2_turbo.safetensors"), fake_family, fake_sampling)
    ui_values = {"variant": "turbo", "shift": 9.9, "mu_by_resolution": False}
    with mock.patch("modules_forge.family_ui.takes_references", return_value=False):
        family_controls.setup_values(cell_a, ui_values, checkpoint=checkpoint)
        family_controls.setup_values(cell_b, ui_values, checkpoint=checkpoint)
        plain_p = types.SimpleNamespace(shift=None, variant=None, mu_by_resolution=None)
        family_controls.setup_values(plain_p, ui_values, checkpoint=checkpoint)

    checks["family_controls.setup_values preserves XYZ shift/variant/mu overrides per cell without leaking across copies"] = (
        cell_a.shift == 3.5
        and cell_a.variant == "raw"
        and cell_a.mu_by_resolution is False
        and cell_b.shift == 9.9
        and cell_b.variant == "turbo"
        and cell_b.mu_by_resolution is True
        and plain_p.shift == 9.9
        and plain_p.variant == "turbo"
        and plain_p.mu_by_resolution is False
        and not hasattr(parent_p, "_xyz_family_overrides")
    )

    # Verify (AMS) axes register on xyz_grid.axis_options and override AMS without breaking positional args
    ams_mod = load_module(
        "ams_script_tested",
        "extensions-builtin",
        "reForge-advanced_model_sampling",
        "scripts",
        "advanced_model_sampling_script.py",
    )
    fake_script_entry = types.SimpleNamespace(
        script_class=type("DummyXYZ", (), {"__module__": "xyz_grid.py"}),
        module=xyz_mod,
    )
    orig_scripts_data = list(scripts.scripts_data)
    try:
        scripts.scripts_data[:] = [fake_script_entry]
        ams_mod.make_axis_on_xyz_grid()
        ams_mod.make_axis_on_xyz_grid()
    finally:
        scripts.scripts_data[:] = orig_scripts_data

    ams_axes = {ax.label: ax for ax in xyz_mod.axis_options if ax.label.startswith("(AMS)")}
    expected_ams = [
        "(AMS) Enabled",
        "(AMS) Sampling Mode",
        "(AMS) SD3 Shift",
        "(AMS) Aura Flow Shift",
        "(AMS) Discrete Sampling",
        "(AMS) Discrete Zero SNR",
    ]
    checks["AMS registers its 6 XYZ axes once without duplicates"] = (
        len(ams_axes) == len(expected_ams) and all(lbl in ams_axes for lbl in expected_ams)
    )

    from comfy.patcher_extension import WrapperExecutor
    import comfy.model_base
    from modules_forge.unet_patcher import UnetPatcher
    import torch

    base_ams_args = (False, "Discrete", "eps", False, "v_prediction", 120.0, 0.002, 500.0, 0.03, 2.0, 4.5, 1.73, 1.15, 0.5, 1024, 1024, "flow")
    cfg = types.SimpleNamespace(unet_config={}, sampling_settings={})

    class DummyInnerModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model_config = cfg
            self.model_sampling = comfy.model_base.model_sampling(cfg, comfy.model_base.ModelType.EPS)
            self.current_patcher = None

    dummy_inner = DummyInnerModel()
    base_unet = UnetPatcher(dummy_inner, torch.device("cpu"), torch.device("cpu"))
    script_inst = ams_mod.AdvancedModelSamplingScript()

    p_ams_a = types.SimpleNamespace(
        sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=base_unet.clone())),
        extra_generation_params={},
    )
    p_ams_b = copy(p_ams_a)
    p_ams_b.sd_model = types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=base_unet.clone()))
    p_ams_b.extra_generation_params = {}

    ams_axes["(AMS) Enabled"].apply(p_ams_a, "True", ["True"])
    ams_axes["(AMS) Sampling Mode"].apply(p_ams_a, "SD3", ["SD3"])
    ams_axes["(AMS) SD3 Shift"].apply(p_ams_a, 3.25, [3.25])
    script_inst.process(p_ams_a, *base_ams_args)
    script_inst.process_before_every_sampling(p_ams_a, *base_ams_args)

    ams_enabled_set = p_ams_a.advanced_model_sampling
    sd3_shift_set = p_ams_a.extra_generation_params.get("sd3_shift")

    # Ensure p_ams_b was unaffected by p_ams_a overrides
    script_inst.process(p_ams_b, *base_ams_args)
    script_inst.process_before_every_sampling(p_ams_b, *base_ams_args)

    checks["AMS XYZ axes override process() and process_before_every_sampling() per cell"] = (
        ams_enabled_set == ("SD3", False)
        and sd3_shift_set == 3.25
        and p_ams_b.advanced_model_sampling is None
        and "sd3_shift" not in p_ams_b.extra_generation_params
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
        from modules import processing  # noqa: F401
        checks = run_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_xyz_native_axes():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
