import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

import gradio as gr
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _load_module(name, path, extra_sys_path=None):
    if extra_sys_path and extra_sys_path not in sys.path:
        sys.path.insert(0, extra_sys_path)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_dummy_patcher(sampling_cls=None):
    import comfy.model_patcher
    import comfy.model_sampling

    if sampling_cls is None:
        sampling_cls = type("FlowCONST", (comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST), {})
    ms = sampling_cls()
    if isinstance(ms, comfy.model_sampling.ModelSamplingDiscreteFlow):
        ms.set_parameters(shift=3.0, multiplier=1.0)
    elif isinstance(ms, comfy.model_sampling.CONST):
        ms.sigma_min = 0.0
        ms.sigma_max = 1.0

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model_sampling = ms
            self.model_config = types.SimpleNamespace(unet_config={"model_channels": 320}, sampling_settings={})
            self.latent_format = types.SimpleNamespace(process_in=lambda x: x, process_out=lambda x: x)

    return comfy.model_patcher.ModelPatcher(
        _DummyModel(),
        load_device=torch.device("cpu"),
        offload_device=torch.device("cpu"),
    )


def test_torch_compile_builtin_and_hidden_settings():
    from modules import scripts, shared, shared_options

    keys = (
        "torch_compile",
        "torch_compile_mode",
        "torch_compile_backend",
        "torch_compile_cudagraphs",
        "torch_compile_static",
        "torch_compile_emulate_precision_casts",
        "torch_compile_options",
        "torch_compile_eager",
    )
    for k in keys:
        info = shared_options.options_templates[k]
        assert info.section == (None, "Hidden options"), f"{k} section={info.section}"

    mod = _load_module(
        "test_forge_torch_compile",
        os.path.join(ROOT, "extensions-builtin", "sd_forge_torch_compile", "scripts", "forge_torch_compile.py"),
    )
    script = mod.TorchCompileForForge()
    assert script.sorting_priority == 18
    assert script.title() == "torch.compile"
    assert script.show(False) is scripts.AlwaysVisible

    with gr.Blocks():
        controls = script.ui()
    assert len(controls) == 7
    assert isinstance(controls[0], gr.Dropdown)  # Mode (Off + compile modes)
    assert isinstance(controls[1], gr.Radio)     # Backend
    assert isinstance(controls[2], gr.Radio)     # Emulate precision casts
    assert isinstance(controls[3], gr.Checkbox)  # Static shapes
    assert isinstance(controls[4], gr.Checkbox)  # CUDA graphs
    assert isinstance(controls[5], gr.Checkbox)  # Run eager for this generation
    assert isinstance(controls[6], gr.CheckboxGroup)  # Inductor options
    assert all(getattr(c, "do_not_save_to_config", False) for c in controls)

    snapshot = {k: getattr(shared.opts, k) for k in keys}
    try:
        from modules_forge import args_parser

        # Start from clean Command line defaults (no --torch-compile flag)
        for k in keys[:6]:
            shared.opts.set(k, "Command line", run_callbacks=False)
        shared.opts.set("torch_compile_options", [], run_callbacks=False)
        shared.opts.set("torch_compile_eager", False, run_callbacks=False)

        cli_on = args_parser.parser.parse_known_args(["--torch-compile", "--torch-compile-mode", "max-autotune-no-cudagraphs", "--torch-compile-static"])[0]
        assert script._read_ui_tuple(cli_on) == ("max-autotune-no-cudagraphs", "inductor", "Auto", True, False, False, [])

        script._last_synced = script._read_ui_tuple()
        assert script._last_synced[0] == "Off"
        with mock.patch("modules.initialize_util.reload_model_for_compile_change") as reload_mock:
            # No-op when values match (keeps "Command line" untouched)
            script.process(None, *script._last_synced)
            assert reload_mock.call_count == 0
            assert shared.opts.torch_compile == "Command line"

            # Selecting a mode enables compile and sets mode + triggers reload; checkbox toggles static & eager
            new_vals = ("default", "inductor", "On", True, False, True, ["shape_padding"])
            script.process(None, *new_vals)
            assert shared.opts.torch_compile == "on"
            assert shared.opts.torch_compile_mode == "default"
            assert shared.opts.torch_compile_emulate_precision_casts == "on"
            assert shared.opts.torch_compile_static == "on"
            assert shared.opts.torch_compile_cudagraphs == "Command line"  # unchanged checkbox stays untouched
            assert shared.opts.torch_compile_eager is True
            assert shared.opts.torch_compile_options == ["shape_padding"]
            assert reload_mock.call_count == 1

            # Switching mode while staying compiled updates mode without unnecessary model reload
            script.process(None, "max-autotune-no-cudagraphs", "inductor", "Auto", True, False, False, ["shape_padding"])
            assert shared.opts.torch_compile == "on"
            assert shared.opts.torch_compile_mode == "max-autotune-no-cudagraphs"
            assert shared.opts.torch_compile_emulate_precision_casts == "Automatic"
            assert reload_mock.call_count == 1

            # Switching back to Off disables compile (preserves last mode) and triggers reload
            script.process(None, "Off", "inductor", "Auto", True, False, False, ["shape_padding"])
            assert shared.opts.torch_compile == "off"
            assert shared.opts.torch_compile_mode == "max-autotune-no-cudagraphs"
            assert reload_mock.call_count == 2

            # Reset to CLI defaults restores Command line across all keys without extra reload when already off
            refreshed, _ = script._reset_to_cli_defaults(save=False)
            assert refreshed == ("Off", "inductor", "Auto", False, False, False, [])
            assert all(getattr(shared.opts, k) == "Command line" for k in keys[:6])
            assert shared.opts.torch_compile_options == []
            assert shared.opts.torch_compile_eager is False
            assert reload_mock.call_count == 2
    finally:
        for k, v in snapshot.items():
            shared.opts.set(k, v, run_callbacks=False)


def test_sampler_and_scheduler_param_selectors():
    from modules import shared_options

    sched_sel = shared_options.options_templates["scheduler_params_selector"]
    assert sched_sel.section == ("scheduler-params", "Scheduler parameters")
    assert sched_sel.category_id == "sd"
    assert sched_sel.do_not_save is True
    reforge_sel = shared_options.options_templates["reforge_sampler_params_selector"]
    assert reforge_sel.section == ("reforge-sampler-params", "reForge Sampler Parameters")
    assert reforge_sel.category_id == "sd"
    assert reforge_sel.do_not_save is True

    # Ensure Custom Sampler Parameters, Scheduler parameters, and reForge Sampler Parameters stay distinct
    sections_seen = set()
    sched_keys = set()
    reforge_keys = set()
    for key, info in shared_options.options_templates.items():
        sec_id = info.section[0]
        if sec_id:
            sections_seen.add(sec_id)
        if sec_id == "scheduler-params" and key != "scheduler_params_selector":
            sched_keys.add(key)
        elif sec_id == "reforge-sampler-params" and key != "reforge_sampler_params_selector":
            reforge_keys.add(key)

    assert {"custom-sampler-params", "scheduler-params", "reforge-sampler-params"} <= sections_seen

    mapped_sched = {k for group in shared_options.SCHEDULER_PARAM_GROUPS.values() for k in group}
    mapped_reforge = {k for group in shared_options.REFORGE_SAMPLER_PARAM_GROUPS.values() for k in group}
    assert mapped_sched == sched_keys, f"Scheduler map mismatch: extra={mapped_sched - sched_keys}, missing={sched_keys - mapped_sched}"
    assert mapped_reforge == reforge_keys, f"reForge sampler map mismatch: extra={mapped_reforge - reforge_keys}, missing={reforge_keys - mapped_reforge}"

    from modules import scripts
    from modules.ui_settings import UiSettings

    settings_ui = UiSettings()
    dummy_scripts = types.SimpleNamespace(callback_names=[], scripts=[])
    with gr.Blocks():
        dummy_comp = gr.Textbox()
    with mock.patch.object(scripts, "scripts_txt2img", dummy_scripts), \
         mock.patch.object(scripts, "scripts_img2img", dummy_scripts), \
         mock.patch.object(scripts, "scripts_postproc", dummy_scripts):
        settings_ui.create_ui(loadsave=types.SimpleNamespace(create_ui=lambda: None), dummy_component=dummy_comp)
    assert "scheduler_params_selector" in settings_ui.component_dict
    assert "reforge_sampler_params_selector" in settings_ui.component_dict
    assert "torch_compile" not in settings_ui.component_dict
    assert any(
        "reforge_settings_param_groups" in str(getattr(c, "value", ""))
        for c in settings_ui.interface.blocks.values()
    )

    # Verify JSON mapping payload shape
    raw_groups = json.dumps({
        "setting_scheduler_params_selector": shared_options.SCHEDULER_PARAM_GROUPS,
        "setting_reforge_sampler_params_selector": shared_options.REFORGE_SAMPLER_PARAM_GROUPS,
    })
    parsed = json.loads(raw_groups)
    assert "Karras" in parsed["setting_scheduler_params_selector"]
    assert "Euler" in parsed["setting_reforge_sampler_params_selector"]


def test_classic_unet_tweaks_consolidation():
    import comfy.model_sampling
    from modules_forge import feature_gate

    removed = (
        "sd_forge_freeu",
        "sd_forge_sag",
        "sd_forge_hypertile",
        "sd_forge_kohya_hrfix",
        "sd_forge_latent_modifier",
    )
    for ext in removed:
        assert not os.path.exists(os.path.join(ROOT, "extensions-builtin", ext)), f"Old extension still present: {ext}"

    assert feature_gate.GATES["Classic UNet Tweaks"].enabled == (0, 7, 10, 15, 23, 27, 32, 40, 46)
    assert '"APG\'s now your CFG" and Guidance Limiter for reForge' not in feature_gate.GATES
    assert "DynamicThresholding (CFG-Fix) Integrated" not in feature_gate.GATES

    ext_root = os.path.join(ROOT, "extensions-builtin", "sd_forge_classic_unet_tweaks")
    mod = _load_module(
        "test_classic_unet_tweaks",
        os.path.join(ext_root, "scripts", "classic_unet_tweaks.py"),
        extra_sys_path=ext_root,
    )
    script = mod.ClassicUnetTweaksForForge()
    assert script.title() == "Classic UNet Tweaks"
    with gr.Blocks():
        controls = script.ui()
    assert len(controls) == 48
    unet_labels = [getattr(c, "label", None) for c in controls if getattr(c, "label", None)]
    assert len(unet_labels) == len(set(unet_labels)), f"Duplicate labels in Classic UNet Tweaks: {unet_labels}"
    for idx in feature_gate.GATES["Classic UNet Tweaks"].enabled:
        assert isinstance(controls[idx], gr.Checkbox), f"Index {idx} is not a Checkbox"

    discrete_cls = type("DiscreteEPS", (comfy.model_sampling.ModelSamplingDiscrete, comfy.model_sampling.EPS), {})
    p = types.SimpleNamespace(
        sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=_make_dummy_patcher(discrete_cls))),
        extra_generation_params={},
    )
    script.apply_freeu(p, True, 1.1, 1.2, 0.9, 0.2, 0.1, 0.8)
    assert p.extra_generation_params["freeu_enabled"] is True
    assert p.extra_generation_params["freeu_start"] == 0.1
    assert p.extra_generation_params["freeu_end"] == 0.8


def test_apg_flow_and_guidance_limiter():
    import comfy.model_sampling

    ext_root = os.path.join(ROOT, "extensions-builtin", "sd_forge_cfg_guidance")
    mod = _load_module(
        "test_nodes_apg",
        os.path.join(ext_root, "lib_cfg_guidance", "nodes_APGImYourCFGNow.py"),
        extra_sys_path=ext_root,
    )
    req = mod.APG_ImYourCFGNow.INPUT_TYPES()["required"]
    assert req["momentum"][1]["default"] == 0.0
    assert req["adaptive_momentum"][1]["default"] == 0.0
    assert req["norm_threshold"][1]["default"] == 5.0
    assert req["eta"][1]["default"] == 1.0

    dummy = _make_dummy_patcher()
    (patched,) = mod.APG_ImYourCFGNow().patch(dummy, momentum=0.0, adaptive_momentum=0.0, norm_threshold=0.0, eta=1.0)
    pre_cfg = patched.model_options["sampler_pre_cfg_function"][0]

    for shape in ((1, 16, 8, 8), (1, 16, 3, 8, 8)):
        for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 0.2)):
            torch.manual_seed(0)
            cond = torch.randn(shape, dtype=dtype)
            uncond = torch.randn(shape, dtype=dtype)
            cond_scale = 4.5
            out = pre_cfg({
                "conds_out": [cond, uncond],
                "sigma": torch.tensor([0.5]),
                "cond_scale": cond_scale,
                "model": patched.model,
            })
            cfg_reconstructed = uncond + (out[0] - uncond) * cond_scale
            expected_cfg = uncond + (cond - uncond) * cond_scale
            assert torch.allclose(cfg_reconstructed.float(), expected_cfg.float(), atol=tol), f"CFG mismatch for shape {shape}, dtype={dtype}"

    # Guidance limiter bypasses guidance outside [guidance_sigma_end, guidance_sigma_start]
    (limited,) = mod.APG_ImYourCFGNow().patch(
        dummy,
        momentum=-0.5,
        norm_threshold=2.0,
        eta=0.2,
        guidance_limiter=True,
        guidance_sigma_start=0.7,
        guidance_sigma_end=0.2,
    )
    lim_fn = limited.model_options["sampler_pre_cfg_function"][0]
    c = torch.ones((1, 4, 4, 4))
    u = torch.zeros((1, 4, 4, 4))
    bypassed = lim_fn({"conds_out": [c, u], "sigma": torch.tensor([0.9]), "cond_scale": 5.0, "model": limited.model})
    assert torch.allclose(bypassed[0], u + (c - u) / 5.0)


def test_dynamic_thresholding_flow_bf16():
    import comfy.model_sampling

    ext_root = os.path.join(ROOT, "extensions-builtin", "sd_forge_cfg_guidance")
    mod = _load_module(
        "test_dynthres_node",
        os.path.join(ext_root, "lib_cfg_guidance", "dynthres.py"),
        extra_sys_path=ext_root,
    )
    dummy = _make_dummy_patcher()
    (full_patched,) = mod.DynamicThresholdingComfyNode().patch(
        dummy, 7.0, 0.99, "Half Cosine Up", 1.0, "Half Cosine Down", 1.0, 1.0, "enable", "MEAN", "STD", 0.5
    )
    (simple_patched,) = mod.DynamicThresholdingSimpleComfyNode().patch(dummy, 7.0, 0.99)

    torch.manual_seed(42)
    x_in = torch.randn((1, 16, 16, 16), dtype=torch.bfloat16)
    cond = torch.randn((1, 16, 16, 16), dtype=torch.bfloat16) * 8.0
    uncond = torch.randn((1, 16, 16, 16), dtype=torch.bfloat16) * 2.0

    for name, fn in (
        ("full", full_patched.model_options["sampler_cfg_function"]),
        ("simple", simple_patched.model_options["sampler_cfg_function"]),
    ):
        res = fn({"input": x_in, "cond": cond, "uncond": uncond, "cond_scale": 9.0, "sigma": torch.tensor([0.6]), "model": dummy.model})
        assert torch.isfinite(res).all(), f"Non-finite output from {name} DynThresh"
        assert res.dtype == torch.bfloat16 or res.is_floating_point()


def test_dit_guidance_slg_and_nag():
    import comfy.model_sampling

    ext_root = os.path.join(ROOT, "extensions-builtin", "sd_forge_cfg_guidance")
    mod = _load_module(
        "test_forge_dit_guidance",
        os.path.join(ext_root, "scripts", "cfg_guidance.py"),
        extra_sys_path=ext_root,
    )
    script = mod.CfgGuidanceForForge()
    assert script.title() == "CFG & Guidance"
    assert script.sorting_priority == 15
    with gr.Blocks():
        controls = script.ui()
    assert len(controls) == 56
    assert len(script.infotext_fields) == 14

    # Full SLG patches post_cfg_function, Simple patches unet wrapper / blocks
    base = _make_dummy_patcher()
    full_slg = mod.apply_skip_layer_guidance_dit(base, double_layers="7, 8", single_layers="3", mode="Full (CFG+SLG)")
    assert "sampler_post_cfg_function" in full_slg.model_options

    simple_slg = mod.apply_skip_layer_guidance_dit(base, double_layers="7, 8", single_layers="3", mode="Simple (Uncond only)")
    assert simple_slg.model_options != base.model_options

    # NAG Guidance: cfg1 optimization disabled, img_slice honored, no input mutation, sigma gate respected
    nag = mod.apply_nag_guidance(base, nag_scale=5.0, nag_alpha=0.5, nag_tau=1.5, start_percent=0.0, end_percent=1.0)
    assert nag.model_options.get("disable_cfg1_optimization") is True
    nag_fn = nag.model_options["transformer_options"]["patches"]["attn1_output_patch"][0]

    raw = torch.tensor([
        [[1.0, -2.0], [0.5, 0.5], [10.0, 10.0]],
        [[-1.0, 2.0], [-0.5, 0.5], [10.0, 10.0]],
    ])
    raw_copy = raw.clone()
    out_plain = nag_fn(raw, {"cond_or_uncond": [0, 1]})
    assert torch.equal(raw, raw_copy), "NAG must not mutate input tensor in place"
    assert not torch.equal(out_plain[0], raw[0]), "Positive branch must be guided"
    assert torch.equal(out_plain[1], raw[1]), "Negative branch untouched when img_slice is None"

    out_sliced = nag_fn(raw, {"cond_or_uncond": [0, 1], "img_slice": (0, 2)})
    assert torch.equal(out_sliced[0, :2], out_sliced[1, :2]), "Both branches receive guided image slice when img_slice is set"
    assert torch.equal(out_sliced[:, 2:], raw[:, 2:]), "Text tokens outside img_slice remain untouched"

    nag_gated = mod.apply_nag_guidance(base, nag_scale=5.0, nag_alpha=0.5, nag_tau=1.5, start_percent=0.2, end_percent=0.5)
    nag_gated_fn = nag_gated.model_options["transformer_options"]["patches"]["attn1_output_patch"][0]
    out_outside = nag_gated_fn(raw, {"cond_or_uncond": [0, 1], "sigmas": torch.tensor([0.95])})
    assert torch.equal(out_outside, raw), "NAG sigma gate must skip outside [start_percent, end_percent]"


def test_cfg_guidance_consolidation_and_api_aliases():
    from fastapi import HTTPException
    from modules.api.api import ALWAYSON_SCRIPT_ALIASES, Api
    from modules_forge import feature_gate

    removed = (
        "mahiro_reforge",
        "reForge-RescaleCFG",
        "reForge-APGIsYourCFG",
        "sd_forge_dynamic_thresholding",
        "sd_forge_dit_guidance",
        "reForge-advanced_model_sampling",
    )
    for ext in removed:
        assert not os.path.exists(os.path.join(ROOT, "extensions-builtin", ext)), f"Old extension still present: {ext}"

    gate = feature_gate.GATES["CFG & Guidance"]
    assert gate.enabled == (39,) and gate.mode == 40

    ext_root = os.path.join(ROOT, "extensions-builtin", "sd_forge_cfg_guidance")
    mod = _load_module("test_cfg_guidance_full", os.path.join(ext_root, "scripts", "cfg_guidance.py"), extra_sys_path=ext_root)
    script = mod.CfgGuidanceForForge()
    with gr.Blocks():
        controls = script.ui()
    assert len(controls) == 56
    cfg_labels = [getattr(c, "label", None) for c in controls if getattr(c, "label", None)]
    assert len(cfg_labels) == len(set(cfg_labels)), f"Duplicate labels in CFG & Guidance: {cfg_labels}"
    from modules.ui_loadsave import UiLoadsave
    with tempfile.TemporaryDirectory() as td_cfg:
        ls = UiLoadsave(os.path.join(td_cfg, "ui-config.json"))
        for comp in controls:
            ls.add_component("customscript/cfg_guidance.py/txt2img/" + (getattr(comp, "label", None) or ""), comp)
        # SLG Start/End (idx 31, 32) and NAG Start/End (idx 37, 38) keep independent defaults
        assert controls[31].value == 0.01 and controls[32].value == 0.15
        assert controls[37].value == 0.0 and controls[38].value == 1.0
        assert controls[37].step == 0.01 and controls[38].step == 0.01
    assert isinstance(controls[39], gr.Checkbox)
    assert isinstance(controls[40], gr.Radio)

    defaults = [c.value for c in controls]
    # Disabled run is a no-op
    base_unet = _make_dummy_patcher()
    p_off = types.SimpleNamespace(sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=base_unet)), extra_generation_params={})
    script.process_before_every_sampling(p_off, *defaults)
    assert p_off.sd_model.forge_objects.unet is base_unet
    assert p_off.extra_generation_params == {}

    # Mahiro + Alternative RescaleCFG + APG + NAG + AMS apply cleanly through consolidated script
    active = list(defaults)
    active[0] = True
    active[1] = True
    active[2] = "Alternative"
    active[3] = 0.65
    active[4] = True
    active[33] = True
    active[39] = True
    active[40] = "SD3"
    active[49] = 3.5
    p_on = types.SimpleNamespace(sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=base_unet)), extra_generation_params={})
    script.process(p_on, *active)
    script.process_before_every_sampling(p_on, *active)
    assert p_on.advanced_model_sampling == ("SD3", True)
    assert p_on.extra_generation_params["mahiro_cfg_enabled"] is True
    assert p_on.extra_generation_params["rescale_cfg_version"] == "Alternative"
    assert p_on.extra_generation_params["apgisyourcfg_enabled"] is True
    assert p_on.extra_generation_params["nag_enabled"] is True
    assert p_on.extra_generation_params["sd3_shift"] == 3.5

    # API backward-compat aliases map legacy script names into consolidated argument slices
    classic_script = types.SimpleNamespace(title=lambda: "Classic UNet Tweaks", alwayson=True, args_from=1, args_to=49)
    cfg_script = types.SimpleNamespace(title=lambda: "CFG & Guidance", alwayson=True, args_from=49, args_to=105)
    runner = types.SimpleNamespace(scripts=[classic_script, cfg_script])
    api_inst = object.__new__(Api)
    default_args = [0] + [False] * 48 + list(defaults)
    req = types.SimpleNamespace(
        script_args=[],
        alwayson_scripts={
            "FreeU Integrated": {"args": [True, 1.25]},
            "Mahiro CFG for reForge": {"args": [True]},
            "RescaleCFG for reForge": {"args": [True, "Alternative", 0.5]},
            '"APG\'s now your CFG" and Guidance Limiter for reForge': {"args": [True]},
            "DynamicThresholding (CFG-Fix) Integrated": {"args": [True, True]},
            "DiT Guidance (SLG & NAG)": {"args": [True]},
            "Advanced Model Sampling for reForge": {"args": [True, "Aura Flow"]},
        },
    )
    resolved = api_inst.init_script_args(req, default_args, None, 0, runner)
    assert resolved[1] is True and resolved[2] == 1.25
    assert resolved[49 + 0] is True
    assert resolved[49 + 1:49 + 4] == [True, "Alternative", 0.5]
    assert resolved[49 + 4] is True
    assert resolved[49 + 12:49 + 14] == [True, True]
    assert resolved[49 + 25] is True
    assert resolved[49 + 39:49 + 41] == [True, "Aura Flow"]
    assert len(ALWAYSON_SCRIPT_ALIASES) == 11

    try:
        api_inst.init_script_args(types.SimpleNamespace(script_args=[], alwayson_scripts={"NonExistentScript": {"args": []}}), default_args, None, 0, runner)
        raise AssertionError("Unknown alwayson script must raise HTTPException")
    except HTTPException as exc:
        assert exc.status_code == 422


def test_rescale_cfg_no_false_notice_and_cfg_owner_cleanup():
    import comfy.model_sampling
    from modules_forge.unet_patcher import UnetPatcher

    def _make_unet_patcher():
        ms = type("DiscreteEPS", (comfy.model_sampling.ModelSamplingDiscrete, comfy.model_sampling.EPS), {})()

        class _Dummy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model_sampling = ms
                self.model_config = types.SimpleNamespace(unet_config={"model_channels": 320}, sampling_settings={})
                self.latent_format = types.SimpleNamespace(process_in=lambda x: x, process_out=lambda x: x)

        cpu = torch.device("cpu")
        return UnetPatcher(_Dummy(), load_device=cpu, offload_device=cpu)

    cfg_root = os.path.join(ROOT, "extensions-builtin", "sd_forge_cfg_guidance")
    cfg_mod = _load_module("test_cfg_guidance_owner", os.path.join(cfg_root, "scripts", "cfg_guidance.py"), extra_sys_path=cfg_root)
    cut_root = os.path.join(ROOT, "extensions-builtin", "sd_forge_classic_unet_tweaks")
    cut_mod = _load_module("test_cut_owner", os.path.join(cut_root, "scripts", "classic_unet_tweaks.py"), extra_sys_path=cut_root)

    cfg_script = cfg_mod.CfgGuidanceForForge()
    cut_script = cut_mod.ClassicUnetTweaksForForge()

    # 1. Normal non-flow RescaleCFG alone produces zero false self-override notice
    p_solo = types.SimpleNamespace(
        sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=_make_unet_patcher())),
        extra_generation_params={},
    )
    buf_solo = io.StringIO()
    with contextlib.redirect_stdout(buf_solo):
        cfg_script.apply_rescale_cfg(p_solo, enabled=True, version="Normal", multiplier=0.7)
    assert "overriding sampler_cfg_function" not in buf_solo.getvalue(), buf_solo.getvalue()
    assert p_solo.extra_generation_params == {
        "rescale_cfg_enabled": True,
        "rescale_cfg_version": "Normal",
        "rescale_cfg_multiplier": 0.7,
    }

    # 2. DynamicThresholding followed by Normal RescaleCFG prints one real collision notice (not self-override) and drops dynthres_* infotext keys
    p_dt_res = types.SimpleNamespace(
        sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=_make_unet_patcher())),
        extra_generation_params={},
    )
    buf_dt_res = io.StringIO()
    with contextlib.redirect_stdout(buf_dt_res):
        cfg_script.apply_dynamic_thresholding(
            p_dt_res,
            True, False, 7.0, 0.99, "Constant", 0.0, "Constant", 0.0, 1.0, "enable", "MEAN", "AD", 1.0,
        )
        cfg_script.apply_rescale_cfg(p_dt_res, enabled=True, version="Normal", multiplier=0.65)
    out_dt_res = buf_dt_res.getvalue()
    assert out_dt_res.count("overriding sampler_cfg_function") == 1, out_dt_res
    assert "safe_rescale_cfg" not in out_dt_res, out_dt_res
    assert "RescaleCFG replaced DynamicThresholding" in out_dt_res, out_dt_res
    assert all(not k.startswith("dynthres_") for k in p_dt_res.extra_generation_params), p_dt_res.extra_generation_params
    assert p_dt_res.extra_generation_params == {
        "rescale_cfg_enabled": True,
        "rescale_cfg_version": "Normal",
        "rescale_cfg_multiplier": 0.65,
    }

    # 3. LatentModifier followed by DynamicThresholding drops latent_modifier_* infotext keys
    p_lm_dt = types.SimpleNamespace(
        sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=_make_unet_patcher())),
        extra_generation_params={},
        seeds=[42],
    )
    buf_lm_dt = io.StringIO()
    with contextlib.redirect_stdout(buf_lm_dt):
        cut_script.apply_latent_modifier(
            p_lm_dt,
            True, 1.5, "anisotropic", "None",
            False, 0.0, "reinhard", 100.0, 0.0,
            False, "gaussian", "add", 0.0, 100, "subtract", 0.0, 0.0,
            False, 127, 0.0, "hard_clamp", 5.0, 0.0,
            False, "None",
        )
        assert "latent_modifier_sharpness_enabled" in p_lm_dt.extra_generation_params
        cfg_script.apply_dynamic_thresholding(
            p_lm_dt,
            True, True, 7.0, 0.99, "Constant", 0.0, "Constant", 0.0, 1.0, "enable", "MEAN", "AD", 1.0,
        )
    out_lm_dt = buf_lm_dt.getvalue()
    assert "DynamicThresholding replaced LatentModifier" in out_lm_dt, out_lm_dt
    assert all(not k.startswith("latent_modifier_") for k in p_lm_dt.extra_generation_params), p_lm_dt.extra_generation_params
    assert p_lm_dt.extra_generation_params["dynthres_enabled"] is True

    # 4. Shared helper deduplication + two-pass (hires / second batch) fresh-UNet simulation emits zero false pass-2 notices
    from modules_forge import sampling_link

    assert callable(sampling_link.claim_sampler_cfg_owner)
    assert not hasattr(cfg_mod, "_claim_sampler_cfg_owner")
    assert not hasattr(cut_mod, "_claim_sampler_cfg_owner")

    p_two_dt_res = types.SimpleNamespace(
        sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=_make_unet_patcher())),
        extra_generation_params={},
    )
    buf_p1 = io.StringIO()
    with contextlib.redirect_stdout(buf_p1):
        cfg_script.apply_dynamic_thresholding(
            p_two_dt_res,
            True, False, 7.0, 0.99, "Constant", 0.0, "Constant", 0.0, 1.0, "enable", "MEAN", "AD", 1.0,
        )
        cfg_script.apply_rescale_cfg(p_two_dt_res, enabled=True, version="Normal", multiplier=0.65)
    out_p1 = buf_p1.getvalue()

    # Simulate pass 2: UNet recreated fresh while p keeps extra_generation_params and _sampler_cfg_owner
    p_two_dt_res.sd_model.forge_objects.unet = _make_unet_patcher()
    buf_p2 = io.StringIO()
    with contextlib.redirect_stdout(buf_p2):
        cfg_script.apply_dynamic_thresholding(
            p_two_dt_res,
            True, False, 7.0, 0.99, "Constant", 0.0, "Constant", 0.0, 1.0, "enable", "MEAN", "AD", 1.0,
        )
        cfg_script.apply_rescale_cfg(p_two_dt_res, enabled=True, version="Normal", multiplier=0.65)
    out_p2 = buf_p2.getvalue()

    assert out_p1 == out_p2, f"Pass 1 vs Pass 2 notices diverged:\nP1:\n{out_p1}\nP2:\n{out_p2}"
    assert out_p2.count("as the active sampler_cfg_function modifier") == 1, out_p2
    assert "RescaleCFG replaced DynamicThresholding" in out_p2, out_p2
    assert "DynamicThresholding replaced RescaleCFG" not in out_p2, out_p2
    assert p_two_dt_res.extra_generation_params == {
        "rescale_cfg_enabled": True,
        "rescale_cfg_version": "Normal",
        "rescale_cfg_multiplier": 0.65,
    }
    assert p_two_dt_res.sd_model.forge_objects.unet.model_options["sampler_cfg_function"].__name__ == "safe_rescale_cfg"

    p_two_res_lm = types.SimpleNamespace(
        sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=_make_unet_patcher())),
        extra_generation_params={},
        seeds=[42],
    )
    buf_cross_p1 = io.StringIO()
    with contextlib.redirect_stdout(buf_cross_p1):
        cfg_script.apply_rescale_cfg(p_two_res_lm, enabled=True, version="Normal", multiplier=0.7)
        cut_script.apply_latent_modifier(
            p_two_res_lm,
            True, 1.5, "anisotropic", "None",
            False, 0.0, "reinhard", 100.0, 0.0,
            False, "gaussian", "add", 0.0, 100, "subtract", 0.0, 0.0,
            False, 127, 0.0, "hard_clamp", 5.0, 0.0,
            False, "None",
        )
    out_cross_p1 = buf_cross_p1.getvalue()

    p_two_res_lm.sd_model.forge_objects.unet = _make_unet_patcher()
    buf_cross_p2 = io.StringIO()
    with contextlib.redirect_stdout(buf_cross_p2):
        cfg_script.apply_rescale_cfg(p_two_res_lm, enabled=True, version="Normal", multiplier=0.7)
        cut_script.apply_latent_modifier(
            p_two_res_lm,
            True, 1.5, "anisotropic", "None",
            False, 0.0, "reinhard", 100.0, 0.0,
            False, "gaussian", "add", 0.0, 100, "subtract", 0.0, 0.0,
            False, 127, 0.0, "hard_clamp", 5.0, 0.0,
            False, "None",
        )
    out_cross_p2 = buf_cross_p2.getvalue()

    assert out_cross_p1 == out_cross_p2, f"Cross-extension Pass 1 vs Pass 2 diverged:\nP1:\n{out_cross_p1}\nP2:\n{out_cross_p2}"
    assert out_cross_p2.count("as the active sampler_cfg_function modifier") == 1, out_cross_p2
    assert "LatentModifier replaced RescaleCFG" in out_cross_p2, out_cross_p2
    assert "RescaleCFG replaced LatentModifier" not in out_cross_p2, out_cross_p2
    assert all(not k.startswith("rescale_cfg_") for k in p_two_res_lm.extra_generation_params), p_two_res_lm.extra_generation_params
    assert p_two_res_lm.extra_generation_params["latent_modifier_sharpness_enabled"] is True
    assert p_two_res_lm.sd_model.forge_objects.unet.model_options["sampler_cfg_function"].__name__ == "modify_latent"


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()

        tests = [
            test_torch_compile_builtin_and_hidden_settings,
            test_sampler_and_scheduler_param_selectors,
            test_classic_unet_tweaks_consolidation,
            test_apg_flow_and_guidance_limiter,
            test_dynamic_thresholding_flow_bf16,
            test_dit_guidance_slg_and_nag,
            test_cfg_guidance_consolidation_and_api_aliases,
            test_rescale_cfg_no_false_notice_and_cfg_owner_cleanup,
        ]
        for fn in tests:
            fn()
            print(f"PASS {fn.__name__}")
    print("OK")
    return 0


def test_block3_wave_a():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
