from copy import copy
import importlib.util
import os
import subprocess
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DYNTHRES_DIR = os.path.join(ROOT, "extensions-builtin", "sd_forge_cfg_guidance")


def load_module(name, *rel_parts):
    path = os.path.join(ROOT, *rel_parts)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_checks():
    from modules import script_callbacks, scripts
    from modules_forge.unet_patcher import UnetPatcher
    import comfy.model_base
    import torch

    checks = {}

    if DYNTHRES_DIR not in sys.path:
        sys.path.insert(0, DYNTHRES_DIR)

    xyz_mod = load_module("xyz_grid_dynthres_tested", "scripts", "xyz_grid.py")
    dyn_mod = load_module(
        "forge_dynthres_tested",
        "extensions-builtin",
        "sd_forge_cfg_guidance",
        "scripts",
        "cfg_guidance.py",
    )

    # 1. Callback registration & idempotent axis creation
    cb_list = script_callbacks.callback_map.get("callbacks_before_ui", [])
    cb_registered = any(getattr(cb, "callback", None) is dyn_mod.on_before_ui for cb in cb_list)

    fake_script_entry = types.SimpleNamespace(
        script_class=type("DummyXYZ", (), {"__module__": "xyz_grid.py"}),
        module=xyz_mod,
    )
    orig_scripts_data = list(scripts.scripts_data)
    try:
        scripts.scripts_data[:] = [fake_script_entry]
        dyn_mod._register_xyz_axes()
        dyn_mod._register_xyz_axes()
    finally:
        scripts.scripts_data[:] = orig_scripts_data

    dyn_axes = {ax.label: ax for ax in xyz_mod.axis_options if ax.label.startswith("[DynThres] ")}
    expected_specs = {
        "[DynThres] Enabled": (str, ["True", "False"]),
        "[DynThres] Simple Mode": (str, ["True", "False"]),
        "[DynThres] Mimic Scale": (float, None),
        "[DynThres] Threshold Percentile": (float, None),
        "[DynThres] Mimic Mode": (str, list(dyn_mod.MODE_DESCRIPTIONS.keys())),
        "[DynThres] Mimic Scale Min": (float, None),
        "[DynThres] CFG Mode": (str, list(dyn_mod.MODE_DESCRIPTIONS.keys())),
        "[DynThres] CFG Scale Min": (float, None),
        "[DynThres] Schedule Value": (float, None),
        "[DynThres] Separate Feature Channels": (str, ["enable", "disable"]),
        "[DynThres] Scaling Startpoint": (str, ["MEAN", "ZERO"]),
        "[DynThres] Variability Measure": (str, ["AD", "STD"]),
        "[DynThres] Interpolate Phi": (float, None),
    }

    specs_ok = len(dyn_axes) == 13 and all(lbl in dyn_axes for lbl in expected_specs)
    if specs_ok:
        for lbl, (expected_type, expected_choices) in expected_specs.items():
            ax = dyn_axes[lbl]
            if ax.type is not expected_type:
                specs_ok = False
                break
            if expected_choices is None:
                if ax.choices is not None:
                    specs_ok = False
                    break
            else:
                if ax.choices is None or ax.choices() != expected_choices:
                    specs_ok = False
                    break

    checks["registers all 13 [DynThres] XYZ axes via on_before_ui without duplicates"] = (
        cb_registered and specs_ok
    )

    # 2. Copy-on-write isolation across shallow-copied cells
    parent_p = types.SimpleNamespace()
    cell_a = copy(parent_p)
    cell_b = copy(parent_p)
    dyn_axes["[DynThres] Mimic Scale"].apply(cell_a, 12.0, [12.0])
    dyn_axes["[DynThres] Mimic Mode"].apply(cell_a, "Cosine Down", ["Cosine Down"])
    dyn_axes["[DynThres] Threshold Percentile"].apply(cell_b, 0.95, [0.95])
    checks["copy-on-write _set_xyz_value isolates cells from parent and siblings"] = (
        not hasattr(parent_p, "_dynthres_xyz")
        and cell_a._dynthres_xyz == {"mimic_scale": 12.0, "mimic_mode": "Cosine Down"}
        and cell_b._dynthres_xyz == {"threshold_percentile": 0.95}
    )

    # 3. Boolean parsing helper
    checks["_parse_bool handles bools and case-insensitive strings cleanly"] = (
        dyn_mod._parse_bool(True) is True
        and dyn_mod._parse_bool(False) is False
        and all(dyn_mod._parse_bool(v) is True for v in ("true", "True", "1", "yes", "on", " ON "))
        and all(dyn_mod._parse_bool(v) is False for v in ("false", "False", "0", "no", "off", ""))
    )

    # Setup dummy UNet patcher to test process_before_every_sampling end-to-end
    cfg = types.SimpleNamespace(unet_config={}, sampling_settings={})

    class DummyInnerModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model_config = cfg
            self.model_sampling = comfy.model_base.model_sampling(cfg, comfy.model_base.ModelType.EPS)
            self.current_patcher = None

    dummy_inner = DummyInnerModel()
    base_unet = UnetPatcher(dummy_inner, torch.device("cpu"), torch.device("cpu"))
    script_inst = dyn_mod.CfgGuidanceForForge()
    base_args = (False, True, 7.0, 1.0, "Constant", 0.0, "Constant", 0.0, 1.0, "enable", "MEAN", "AD", 1.0)

    def make_p():
        return types.SimpleNamespace(
            sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=base_unet.clone())),
            extra_generation_params={},
        )

    # 4. Disabled with no XYZ overrides stays a no-op
    p_off = make_p()
    orig_unet = p_off.sd_model.forge_objects.unet
    script_inst.apply_dynamic_thresholding(p_off, *base_args)
    checks["disabled without XYZ overrides is a no-op"] = (
        p_off.sd_model.forge_objects.unet is orig_unet
        and p_off.extra_generation_params == {}
    )

    # 5. Implicit enable when another axis is set and enabled is omitted
    p_imp_en = make_p()
    dyn_axes["[DynThres] Mimic Scale"].apply(p_imp_en, 11.5, [11.5])
    script_inst.apply_dynamic_thresholding(p_imp_en, *base_args)
    checks["non-enabled XYZ override implicitly enables DynThres in simple mode"] = (
        p_imp_en.extra_generation_params.get("dynthres_enabled") is True
        and p_imp_en.extra_generation_params.get("dynthres_simple_mode") is True
        and p_imp_en.extra_generation_params.get("dynthres_mimic_scale") == 11.5
        and "dynthres_mimic_mode" not in p_imp_en.extra_generation_params
        and "sampler_cfg_function" in p_imp_en.sd_model.forge_objects.unet.model_options
    )

    # 6. Explicit Enabled=False wins even when another axis is set
    p_exp_off = make_p()
    dyn_axes["[DynThres] Enabled"].apply(p_exp_off, "False", ["False"])
    dyn_axes["[DynThres] Mimic Scale"].apply(p_exp_off, 11.5, [11.5])
    script_inst.apply_dynamic_thresholding(p_exp_off, *base_args)
    checks["explicit Enabled=False suppresses implicit enable"] = (
        p_exp_off.extra_generation_params == {}
        and "sampler_cfg_function" not in p_exp_off.sd_model.forge_objects.unet.model_options
    )

    # 7. Advanced-only axis implicitly switches simple_mode=False when simple_mode not in xyz
    p_adv = make_p()
    dyn_axes["[DynThres] Mimic Mode"].apply(p_adv, "Cosine Down", ["Cosine Down"])
    dyn_axes["[DynThres] Mimic Scale Min"].apply(p_adv, 1.5, [1.5])
    dyn_axes["[DynThres] CFG Mode"].apply(p_adv, "Linear Up", ["Linear Up"])
    dyn_axes["[DynThres] CFG Scale Min"].apply(p_adv, 2.5, [2.5])
    dyn_axes["[DynThres] Schedule Value"].apply(p_adv, 3.0, [3.0])
    dyn_axes["[DynThres] Separate Feature Channels"].apply(p_adv, "disable", ["disable"])
    dyn_axes["[DynThres] Scaling Startpoint"].apply(p_adv, "ZERO", ["ZERO"])
    dyn_axes["[DynThres] Variability Measure"].apply(p_adv, "STD", ["STD"])
    dyn_axes["[DynThres] Interpolate Phi"].apply(p_adv, 0.75, [0.75])
    script_inst.apply_dynamic_thresholding(p_adv, *base_args)

    cfg_fn = p_adv.sd_model.forge_objects.unet.model_options.get("sampler_cfg_function")
    cfg_fn_ok = False
    if callable(cfg_fn):
        sample_tensor = torch.randn((1, 4, 8, 8))
        out = cfg_fn({
            "input": sample_tensor,
            "cond": torch.randn((1, 4, 8, 8)),
            "uncond": torch.randn((1, 4, 8, 8)),
            "cond_scale": 10.0,
            "sigma": torch.tensor([1.0]),
        })
        cfg_fn_ok = out.shape == sample_tensor.shape

    checks["advanced-only XYZ axes implicitly enable full mode and apply all fields"] = (
        p_adv.extra_generation_params == {
            "dynthres_enabled": True,
            "dynthres_simple_mode": False,
            "dynthres_mimic_scale": 7.0,
            "dynthres_threshold_percentile": 1.0,
            "dynthres_mimic_mode": "Cosine Down",
            "dynthres_mimic_scale_min": 1.5,
            "dynthres_cfg_mode": "Linear Up",
            "dynthres_cfg_scale_min": 2.5,
            "dynthres_sched_val": 3.0,
            "dynthres_separate_feature_channels": "disable",
            "dynthres_scaling_startpoint": "ZERO",
            "dynthres_variability_measure": "STD",
            "dynthres_interpolate_phi": 0.75,
        }
        and cfg_fn_ok
    )

    # 8. Explicit Simple Mode=True overrides implicit advanced switch
    p_exp_simple = make_p()
    dyn_axes["[DynThres] Simple Mode"].apply(p_exp_simple, "True", ["True"])
    dyn_axes["[DynThres] Mimic Mode"].apply(p_exp_simple, "Cosine Down", ["Cosine Down"])
    script_inst.apply_dynamic_thresholding(p_exp_simple, *base_args)
    checks["explicit Simple Mode=True stays in simple mode despite advanced axis"] = (
        p_exp_simple.extra_generation_params.get("dynthres_enabled") is True
        and p_exp_simple.extra_generation_params.get("dynthres_simple_mode") is True
        and "dynthres_mimic_mode" not in p_exp_simple.extra_generation_params
    )

    # 9. UI returns 56 total / 13 DynThres components and repeated hires pass stays idempotent on _dynthres_xyz
    import gradio as gr
    with gr.Blocks():
        ui_components = script_inst.ui()
    p_hr = make_p()
    dyn_axes["[DynThres] Threshold Percentile"].apply(p_hr, 0.9, [0.9])
    script_inst.apply_dynamic_thresholding(p_hr, *base_args)
    first_params = dict(p_hr.extra_generation_params)
    p_hr.sd_model.forge_objects.unet = base_unet.clone()
    script_inst.apply_dynamic_thresholding(p_hr, *base_args)
    checks["UI has 13 DynThres components and repeated sampling passes preserve overrides"] = (
        len(ui_components) == 56
        and len(ui_components[12:25]) == 13
        and p_hr.extra_generation_params == first_params
        and p_hr._dynthres_xyz == {"threshold_percentile": 0.9}
    )

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [
            os.path.join(ROOT, "launch.py"),
            "--always-cpu",
            "--skip-prepare-environment",
            "--data-dir",
            data,
            "--no-download-sd-model",
        ]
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


def test_dynthres_xyz():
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
