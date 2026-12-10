"""Standalone CPU regression tests for audit fixes across backend, extensions, security, and launcher."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

import torch
from fastapi import HTTPException

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_ext_module(name: str, rel_path: str):
    full_path = os.path.join(ROOT, rel_path)
    ext_root = os.path.dirname(os.path.dirname(full_path))
    if ext_root not in sys.path:
        sys.path.insert(0, ext_root)
    spec = importlib.util.spec_from_file_location(name, full_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_checks() -> dict[str, bool]:
    import comfy.model_sampling
    import comfy.nested_tensor
    from modules import launch_utils, paths_internal, processing, sd_models, sd_samplers, sd_vae, shared, ui_extra_networks
    from modules.api import api as api_module
    from modules_forge import (
        forge_memory,
        mesh_export,
        multigpu,
        patch_basic,
        samplers_extra,
        schedulers_extra,
        torch_compile,
        user_presets,
        vision_tools,
    )
    from scripts import prompts_from_file

    checks: dict[str, bool] = {}

    # 1. patch_basic is a safe non-destructive no-op
    with tempfile.TemporaryDirectory() as td:
        victim = os.path.join(td, "keep.safetensors")
        with open(victim, "wb") as f:
            f.write(b"not-a-valid-safetensors")
        patch_basic.patch_all_basics()
        checks["patch_basic does not rename or corrupt files on disk"] = (
            os.path.isfile(victim) and not os.path.exists(victim + ".corrupted")
        )

    # 2. cfg_guidance: NAG img_slice + SLG Simple fallback + AltRescaleCFG/RescaleCFG 3D/4D/5D/CONST/zero-std
    cfg_mod = _load_ext_module(
        "audit_cfg_guidance_script",
        "extensions-builtin/sd_forge_cfg_guidance/scripts/cfg_guidance.py",
    )
    alt_mod = _load_ext_module(
        "audit_alt_rescale_cfg",
        "extensions-builtin/sd_forge_cfg_guidance/lib_cfg_guidance/nodes_AltRescaleCFG.py",
    )

    # 2a. NAG with img_slice preserves ind_neg and applies across multiple positive chunks
    class _MockPatcher:
        def __init__(self, sampling_obj=None):
            self.model = types.SimpleNamespace(model_sampling=sampling_obj or comfy.model_sampling.ModelSamplingDiscrete())
            self.model_options = {}
            self.attn1_patch = None
            self.cfg_fn = None
            self.calc_fn = None

        def clone(self):
            return self

        def get_model_object(self, name):
            return getattr(self.model, name, None)

        def set_model_attn1_output_patch(self, fn):
            self.attn1_patch = fn

        def disable_model_cfg1_optimization(self):
            pass

        def set_model_sampler_cfg_function(self, fn):
            self.cfg_fn = fn
            self.model_options["sampler_cfg_function"] = fn

        def set_model_sampler_calc_cond_batch_function(self, fn):
            self.calc_fn = fn
            self.model_options["sampler_calc_cond_batch_function"] = fn

        def set_model_options_patch_replace(self, *a, **k):
            pass

    nag_patcher = _MockPatcher()
    cfg_mod.apply_nag_guidance(nag_patcher, nag_scale=3.0, nag_alpha=0.5, nag_tau=2.5)
    nag_cond_neg = torch.ones(2, 6, 8)
    nag_cond_pos_a = torch.full((2, 6, 8), 2.0)
    nag_cond_pos_b = torch.full((2, 6, 8), 3.0)
    nag_out = torch.cat([nag_cond_neg, nag_cond_pos_a, nag_cond_pos_b], dim=0)
    nag_res_plain = nag_patcher.attn1_patch(
        nag_out.clone(),
        {"cond_or_uncond": [1, 0, 0]},
    )
    nag_res_sliced = nag_patcher.attn1_patch(
        nag_out.clone(),
        {"cond_or_uncond": [1, 0, 0], "img_slice": (0, 4)},
    )
    checks["cfg_guidance NAG guides all positive chunks and preserves text tokens with img_slice"] = (
        torch.allclose(nag_res_plain[0:2], nag_cond_neg)
        and not torch.allclose(nag_res_plain[2:4], nag_cond_pos_a)
        and not torch.allclose(nag_res_plain[4:6], nag_cond_pos_b)
        and torch.allclose(nag_res_sliced[0:2, 0:4], nag_res_sliced[2:4, 0:4])
        and not torch.allclose(nag_res_sliced[2:4, 0:4], nag_cond_pos_a[:, 0:4])
        and not torch.allclose(nag_res_sliced[4:6, 0:4], nag_cond_pos_b[:, 0:4])
        and torch.allclose(nag_res_sliced[0:2, 4:6], nag_cond_neg[:, 4:6])
        and torch.allclose(nag_res_sliced[2:4, 4:6], nag_cond_pos_a[:, 4:6])
        and bool(torch.isfinite(nag_res_plain).all())
        and bool(torch.isfinite(nag_res_sliced).all())
    )

    # 2b. SLG Simple (Uncond only) wrapper handles len(conds) != 2 cleanly
    slg_patcher = _MockPatcher(comfy.model_sampling.ModelSamplingDiscreteFlow())
    slg_patcher = cfg_mod.apply_skip_layer_guidance_dit(
        slg_patcher,
        double_layers="7",
        single_layers="7",
        mode="Simple (Uncond only)",
    )
    fallback_called = []

    def _fake_calc_cond_batch(model, conds, x_in, timestep, model_options):
        fallback_called.append(len(conds))
        return [x_in for _ in conds]

    with mock.patch("comfy.samplers.calc_cond_batch", side_effect=_fake_calc_cond_batch):
        r1 = slg_patcher.calc_fn({"model": None, "conds": [torch.zeros(1, 4, 4, 4)], "input": torch.zeros(1, 4, 4, 4), "sigma": torch.tensor([0.5]), "model_options": {}})
        r3 = slg_patcher.calc_fn({"model": None, "conds": [torch.zeros(1, 4, 4, 4)] * 3, "input": torch.zeros(1, 4, 4, 4), "sigma": torch.tensor([0.5]), "model_options": {}})
    checks["cfg_guidance SLG Simple wrapper falls back cleanly when len(conds) != 2"] = (
        fallback_called == [1, 3] and len(r1) == 1 and len(r3) == 3
    )

    # 2c. AltRescaleCFG and RescaleCFG wrapper handle 3D/4D/5D, CONST flow, and zero-std
    const_sampling = comfy.model_sampling.ModelSamplingDiscreteFlow()
    eps_sampling = comfy.model_sampling.ModelSamplingDiscrete()
    alt_node = alt_mod.AltRescaleCFG()
    alt_ok = True
    for sampling_obj in (const_sampling, eps_sampling):
        mp = _MockPatcher(sampling_obj)
        (mp,) = alt_node.patch(mp, multiplier=0.7)
        for shape in ((1, 8, 16), (1, 4, 8, 8), (1, 4, 2, 8, 8)):
            zeros = torch.zeros(shape)
            rand_c = torch.randn(shape)
            rand_u = torch.randn(shape)
            sigma_t = torch.tensor([1.0])
            out_z = mp.cfg_fn({"input": zeros, "cond": zeros, "uncond": zeros, "cond_scale": 5.0, "cond_denoised": zeros, "uncond_denoised": zeros, "sigma": sigma_t})
            out_r = mp.cfg_fn({"input": rand_c, "cond": rand_c, "uncond": rand_u, "cond_scale": 5.0, "cond_denoised": rand_c, "uncond_denoised": rand_u, "sigma": sigma_t})
            if not (out_z.shape == shape and out_r.shape == shape and bool(torch.isfinite(out_z).all()) and bool(torch.isfinite(out_r).all())):
                alt_ok = False
    mp_res = _MockPatcher(eps_sampling)
    fake_p_res = types.SimpleNamespace(
        sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=mp_res)),
        extra_generation_params={},
    )
    cfg_mod.CfgGuidanceForForge().apply_rescale_cfg(fake_p_res, enabled=True, version="Normal", multiplier=0.7)
    mp_res = fake_p_res.sd_model.forge_objects.unet
    for shape in ((1, 8, 16), (1, 4, 8, 8), (1, 4, 2, 8, 8)):
        zeros = torch.zeros(shape)
        out_z = mp_res.cfg_fn({"input": zeros, "cond": zeros, "uncond": zeros, "cond_scale": 5.0, "cond_denoised": zeros, "uncond_denoised": zeros, "sigma": torch.tensor([1.0])})
        if not (out_z.shape == shape and bool(torch.isfinite(out_z).all())):
            alt_ok = False
    checks["AltRescaleCFG and RescaleCFG wrapper handle 3D/4D/5D, CONST flow, and zero-std cleanly"] = alt_ok

    # 3. MultiDiffusion: split_bboxes align snapping, 5D Global RoPE token count, SpotDiffusion seed=-1
    td_mod = _load_ext_module(
        "audit_tiled_diffusion",
        "extensions-builtin/sd_forge_multidiffusion/lib_multidiffusion/tiled_diffusion.py",
    )
    md_script_mod = _load_ext_module(
        "audit_forge_multidiffusion",
        "extensions-builtin/sd_forge_multidiffusion/scripts/forge_multidiffusion.py",
    )
    bboxes, _ = td_mod.split_bboxes(w=100, h=100, tile_w=32, tile_h=32, overlap=8, align=4)
    aligned_ok = bool(bboxes) and all(
        b.x % 4 == 0 and b.y % 4 == 0 and b.w % 4 == 0 and b.h % 4 == 0 for b in bboxes
    )
    # 5D RoPE token count check via _build_c_tile
    md_inst = td_mod.MultiDiffusion()
    md_inst.patch_size = 2
    md_inst.dit_global_rope = True
    md_inst.w = 8
    md_inst.h = 8
    md_inst.compression = 8
    x_in_5d = torch.zeros(1, 16, 2, 8, 8)
    x_tile_5d = torch.zeros(1, 16, 2, 4, 4)  # B=1, C=16, T=2, H=4, W=4 -> 2 * 2 * 2 = 8 tokens
    c_tile, _ = md_inst._build_c_tile(
        c_in={"transformer_options": {}},
        x_in=x_in_5d,
        x_tile=x_tile_5d,
        cond_or_uncond=[0],
        bboxes=[td_mod.BBox(2, 4, 4, 4)],
        batch_id=0,
        t_tile=torch.tensor([1.0]),
        shifts=None,
        shift_condition=None,
    )
    post_hooks = c_tile["transformer_options"]["patches"]["post_input"]
    img_ids = torch.zeros(1, 10, 3)  # 8 video tokens + 2 extra tokens
    hooked = post_hooks[-1]({"img_ids": img_ids})["img_ids"]
    # First 8 tokens (t_frames=2 * 2 * 2) get y+=4/2=2, x+=2/2=1; remaining 2 tokens stay 0
    rope_5d_ok = (
        bool(torch.allclose(hooked[0, :8, 1], torch.full((8,), 2.0)))
        and bool(torch.allclose(hooked[0, :8, 2], torch.full((8,), 1.0)))
        and bool(torch.allclose(hooked[0, 8:, 1:], torch.zeros(2, 2)))
    )
    spot_unet = _MockPatcher()
    spot_p = types.SimpleNamespace(
        seeds=[12345],
        seed=-1,
        sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=spot_unet)),
        extra_generation_params={},
    )
    with mock.patch.object(md_script_mod, "opTiledDiffusion", side_effect=lambda u, *a, **k: (u,)):
        md_script_mod.MultiDiffusionForForge().process_before_every_sampling(
            spot_p, True, "SpotDiffusion", 768, 768, 64, 4, "random", True
        )
    resolved_seed = spot_unet.model_options.get("tiled_diffusion_seed")
    checks["MultiDiffusion aligns split_bboxes, scales 5D RoPE by t_frames, and resolves SpotDiffusion seed=-1"] = (
        aligned_ok and rope_5d_ok and resolved_seed == 12345
    )

    # 4. user_presets: tuple unpack + preserve negative_prompt_prefix on CFG<=1 edit
    with mock.patch.object(user_presets, "resolve_checkpoint", return_value=("my_ckpt.safetensors", True)), \
         mock.patch.dict("modules.sd_models.checkpoint_aliases", {"my_ckpt.safetensors": types.SimpleNamespace(filename="/m/my_ckpt.safetensors")}), \
         mock.patch("modules_forge.family_controls.checkpoint_family", return_value=types.SimpleNamespace(name="Flux2")):
        fam = user_presets._resolve_preset_family("my_ckpt.safetensors")
    edit_payload = user_presets._inline_form_to_payload(
        {"cfg_scale": 1.0, "negative_prompt_prefix": "keep-this-neg"},
        "Automatic", "", "Automatic", "Euler", "Simple",
        4, 1.0, 0.0, 0.7, 1024, 1024, 1,
        "Inherit", "Latent", 1.5, 0, 0.0, "", "",
    )
    new_payload = user_presets._inline_form_to_payload(
        None,
        "Automatic", "", "Automatic", "Euler", "Simple",
        4, 1.0, 0.0, 0.7, 1024, 1024, 1,
        "Inherit", "Latent", 1.5, 0, 0.0, "", "",
    )
    checks["user_presets unpacks resolve_checkpoint tuple and preserves prev negative_prompt_prefix on CFG<=1 edit"] = (
        getattr(fam, "name", None) == "Flux2"
        and edit_payload.get("negative_prompt_prefix") == "keep-this-neg"
        and "negative_prompt_prefix" not in new_payload
    )

    # 5. IPAdapterPlus single weight application (no duplicate scaling block)
    for extra_ext in ("extensions-builtin/sd_forge_controlnet", "extensions-builtin/forge_legacy_preprocessors"):
        ext_dir = os.path.join(ROOT, extra_ext)
        if ext_dir not in sys.path:
            sys.path.insert(0, ext_dir)
    ipa_mod = _load_ext_module(
        "audit_ipadapter_plus",
        "extensions-builtin/sd_forge_ipadapter/lib_ipadapter/IPAdapterPlus.py",
    )
    ipa_src = inspect.getsource(ipa_mod.CrossAttentionPatch.__call__)
    checks["IPAdapterPlus removed duplicate weight-scaling block"] = (
        ipa_src.count("out_ip = out_ip * weight") == 1
        and ipa_src.count('elif weight_type == "advanced":') == 1
    )

    # 6. ControlNet xyz_grid_support, try_unfold_unit, preprocessor_tile B=2, preprocessor_inpaint mask=None
    xyz_cn = _load_ext_module(
        "audit_cn_xyz_grid",
        "extensions-builtin/sd_forge_controlnet/scripts/xyz_grid_support.py",
    )
    cn_utils = _load_ext_module(
        "audit_cn_utils",
        "extensions-builtin/sd_forge_controlnet/lib_controlnet/utils.py",
    )
    tile_mod = _load_ext_module(
        "audit_preprocessor_tile",
        "extensions-builtin/forge_preprocessor_tile/scripts/preprocessor_tile.py",
    )
    inpaint_mod = _load_ext_module(
        "audit_preprocessor_inpaint",
        "extensions-builtin/forge_preprocessor_inpaint/scripts/preprocessor_inpaint.py",
    )
    fake_xyz = types.SimpleNamespace(
        AxisOption=lambda *a, **k: types.SimpleNamespace(args=a, kwargs=k),
        axis_options=[],
    )
    xyz_cn.add_axis_options(fake_xyz)
    cn_opts_by_label = {o.args[0]: o for o in fake_xyz.axis_options}
    cn_models = cn_opts_by_label["[ControlNet] Model"].kwargs["choices"]()
    cn_preps = cn_opts_by_label["[ControlNet] Preprocessor"].kwargs["choices"]()
    disabled_merge = types.SimpleNamespace(enabled=False, multi_inputs_gallery=None, input_mode=cn_utils.InputMode.MERGE)
    empty_merge = types.SimpleNamespace(enabled=True, multi_inputs_gallery=None, input_mode=cn_utils.InputMode.MERGE)
    unfolded_disabled = cn_utils.try_unfold_unit(disabled_merge)
    unfolded_empty = cn_utils.try_unfold_unit(empty_merge)
    inpaint_mask = inpaint_mod._ensure_mask(torch.zeros(1, 4, 8, 8), None)
    tile_src = inspect.getsource(tile_mod)
    checks["ControlNet xyz_grid_support, try_unfold_unit, tile B>1/C>4, and inpaint mask=None work cleanly"] = (
        xyz_cn.import_error is False
        and isinstance(cn_models, list) and "None" in cn_models
        and isinstance(cn_preps, list) and "None" in cn_preps
        and unfolded_disabled == [disabled_merge]
        and unfolded_empty == []
        and inpaint_mask.shape == (1, 1, 8, 8)
        and "reshape(-1" in tile_src
    )

    # 7. classic_unet_tweaks _parse_bool works cleanly
    cut_mod = _load_ext_module(
        "audit_classic_unet_tweaks",
        "extensions-builtin/sd_forge_classic_unet_tweaks/scripts/classic_unet_tweaks.py",
    )
    checks["classic_unet_tweaks defines _parse_bool cleanly"] = (
        cut_mod._parse_bool("True") is True
        and cut_mod._parse_bool("1") is True
        and cut_mod._parse_bool("false") is False
        and cut_mod._parse_bool(None) is False
    )

    # 8. torch_compile._clone_output NestedTensor, multigpu CPU offload parent=None, forge_memory GC
    nt = comfy.nested_tensor.NestedTensor((torch.ones(1, 2), torch.zeros(1, 3)))
    nt_cloned = torch_compile._clone_output(nt)
    nt_ok = (
        isinstance(nt_cloned, comfy.nested_tensor.NestedTensor)
        and nt_cloned is not nt
        and all(a is not b and torch.equal(a, b) for a, b in zip(nt_cloned.tensors, nt.tensors))
    )

    class _FakeDynamicPatcher:
        def __init__(self):
            self.load_device = torch.device("cpu")
            self.offload_device = torch.device("cpu")
            self.parent = object()
            self.hook_backup = {"a": 1}
            self.size = 0
            self.model = torch.nn.Linear(4, 4)

        def is_dynamic(self):
            return True

        def clone(self, disable_dynamic=False):
            cloned = _FakeDynamicPatcher()
            cloned.parent = self
            cloned.hook_backup = dict(self.hook_backup)
            cloned.model = self.model
            return cloned

        def model_size(self):
            return 64

    fake_p_mgpu = _FakeDynamicPatcher()
    res_p_mgpu = multigpu._apply_patcher_device(fake_p_mgpu, torch.device("cpu"))
    mgpu_ok = res_p_mgpu.parent is None and res_p_mgpu.hook_backup == {} and res_p_mgpu.size == 80

    dead_lm = types.SimpleNamespace(model=None, real_model=lambda: None, model_unload=lambda *a, **k: None)
    live_lm = types.SimpleNamespace(model=object(), real_model=lambda: object(), model_unload=lambda *a, **k: None)
    import comfy.model_management as mm
    saved_loaded = list(mm.current_loaded_models)
    try:
        mm.current_loaded_models[:] = [dead_lm, live_lm]
        forge_memory.drop_unloaded_models()
        gc_ok = mm.current_loaded_models == [live_lm]
    finally:
        mm.current_loaded_models[:] = saved_loaded

    checks["torch_compile NestedTensor clone, multigpu CPU parent=None, and forge_memory drop_unloaded_models work"] = (
        nt_ok and mgpu_ok and gc_ok
    )

    # 9. samplers_extra.sample_custom signature filtering, refined_exp_s 1-step, schedulers_extra None defaults
    out_custom = samplers_extra.sample_custom(
        lambda x, s, **kw: x,
        torch.zeros(1, 4, 4, 4),
        torch.tensor([1.0, 0.0]),
        custom_sampler_name="dpmpp_2m_dy",
        custom_sampler_r=0.5,
        s_noise=1.0,
        s_dy_pow=1.0,
        unused_extra_kwarg=999,
    )
    out_exp1 = samplers_extra.sample_refined_exp_s(
        lambda x, s, **kw: x,
        torch.zeros(1, 4, 4, 4),
        torch.tensor([1.0, 0.0]),
        extra_args=None,
    )
    fake_ms = types.SimpleNamespace(sigma_min=torch.tensor(0.03), sigma_max=torch.tensor(14.6), timestep=lambda s: s * 100.0, sigma=lambda t: t / 100.0)
    sched_ok = True
    for fn_name in (
        "reforge_kl_optimal_scheduler",
        "reforge_normal_scheduler",
        "reforge_karras_scheduler",
        "reforge_exponential_scheduler",
        "reforge_sgm_uniform_scheduler",
        "reforge_simple_scheduler",
        "reforge_ddim_uniform_scheduler",
        "reforge_beta_scheduler",
        "reforge_linear_quadratic_scheduler",
        "reforge_align_your_steps_scheduler",
        "reforge_gits_scheduler",
    ):
        fn = getattr(schedulers_extra, fn_name, None)
        if fn is None:
            continue
        sig = inspect.signature(fn)
        kw = {}
        for pname, param in sig.parameters.items():
            if pname in ("model_sampling", "ms"):
                kw[pname] = fake_ms
            elif pname == "steps":
                kw[pname] = 4
            elif param.default is not inspect._empty:
                kw[pname] = None
        try:
            res_s = fn(**kw)
            if not isinstance(res_s, torch.Tensor) or res_s.numel() < 2:
                sched_ok = False
        except Exception:
            sched_ok = False
    checks["samplers_extra.sample_custom filters kwargs, refined_exp_s handles 1-step, schedulers_extra handles None"] = (
        out_custom.shape == (1, 4, 4, 4)
        and out_exp1.shape == (1, 4, 4, 4)
        and sched_ok
    )

    # 10. processing.py restores absent non-easycache override_settings without leaking into opts.data
    had_key = "CLIP_stop_at_last_layers" in shared.opts.data
    prev_val = shared.opts.data.pop("CLIP_stop_at_last_layers", None)
    try:
        p_ov = types.SimpleNamespace(
            scripts=None,
            override_settings={"CLIP_stop_at_last_layers": 3},
            override_settings_restore_afterwards=True,
        )
        seen_inside = []
        with mock.patch.object(sd_models, "reload_model_weights_if_changed", lambda *a, **k: None), \
             mock.patch.object(sd_samplers, "fix_p_invalid_sampler_and_scheduler", lambda *a, **k: None), \
             mock.patch.object(processing, "process_images_inner", lambda p: seen_inside.append(shared.opts.CLIP_stop_at_last_layers)):
            processing.process_images(p_ov)
        proc_ok = seen_inside == [3] and "CLIP_stop_at_last_layers" not in shared.opts.data
    finally:
        if had_key:
            shared.opts.data["CLIP_stop_at_last_layers"] = prev_val
        else:
            shared.opts.data.pop("CLIP_stop_at_last_layers", None)
    checks["processing.py restores absent non-easycache override_settings without leaking into opts.data"] = proc_ok

    # 11. Security & launcher checks
    # 11a. ui_extra_networks.fetch_file traversal -> 403
    fetch_status = None
    try:
        ui_extra_networks.fetch_file(filename="/etc/passwd")
    except HTTPException as exc:
        fetch_status = exc.status_code

    # 11b. mesh_export.validate_3d_api_outdir
    with tempfile.TemporaryDirectory() as td_out:
        sub_ok = os.path.join(td_out, "sub")
        with mock.patch.object(paths_internal, "default_output_dir", td_out), \
             mock.patch.object(shared.cmd_opts, "hide_ui_dir_config", False, create=True):
            valid_dir = mesh_export.validate_3d_api_outdir(sub_ok)
            try:
                mesh_export.validate_3d_api_outdir("/etc")
                trav_blocked = False
            except ValueError:
                trav_blocked = True
        with mock.patch.object(paths_internal, "default_output_dir", td_out), \
             mock.patch.object(shared.cmd_opts, "hide_ui_dir_config", True, create=True):
            try:
                mesh_export.validate_3d_api_outdir(sub_ok)
                hide_blocked = False
            except ValueError:
                hide_blocked = True
        outdir_ok = os.path.realpath(sub_ok) == valid_dir and trav_blocked and hide_blocked

    # 11c. vision_tools.ensure_allowed_model_file
    with tempfile.TemporaryDirectory() as td_mod, tempfile.TemporaryDirectory() as td_outside:
        allowed_f = os.path.join(td_mod, "ok.safetensors")
        outside_f = os.path.join(td_outside, "secret.bin")
        open(allowed_f, "wb").write(b"x")
        open(outside_f, "wb").write(b"y")
        with mock.patch.object(paths_internal, "models_path", td_mod):
            allow_ok = vision_tools.ensure_allowed_model_file(allowed_f) == allowed_f
            try:
                vision_tools.ensure_allowed_model_file(outside_f)
                deny_ok = False
            except ValueError:
                deny_ok = True
        model_guard_ok = allow_ok and deny_ok

    # 11d. prompts_from_file blocks --outpath_samples under hide_ui_dir_config
    with mock.patch.object(shared.cmd_opts, "hide_ui_dir_config", True, create=True):
        try:
            prompts_from_file.cmdargs("--outpath_samples /tmp/evil --prompt hi")
            pff_blocked = False
        except ValueError:
            pff_blocked = True

    # 11e. api.verify_url blocks loopback & IPv4-mapped IPv6
    ssrf_blocked = all(
        api_module.verify_url(bad_url) is False
        for bad_url in (
            "http://127.0.0.1/x.png",
            "http://[::1]/x.png",
            "http://[::ffff:127.0.0.1]/x.png",
            "http://169.254.169.254/latest/meta-data/",
        )
    )

    # 11f. launch_utils.requirements_met supports >=/< specifiers and unpinned packages
    with tempfile.TemporaryDirectory() as td_req:
        req_ok_f = os.path.join(td_req, "ok.txt")
        req_bad_f = os.path.join(td_req, "bad.txt")
        with open(req_ok_f, "w", encoding="utf-8") as f:
            f.write("packaging>=1.0,<999.0  # range\nrequests\nnonexistent-pkg==1.0; python_version < '2.0'\n")
        with open(req_bad_f, "w", encoding="utf-8") as f:
            f.write("packaging>=999.0\n")
        req_met_ok = launch_utils.requirements_met(req_ok_f) is True and launch_utils.requirements_met(req_bad_f) is False

    checks["Security guards (fetch_file 403, 3D outdir, model file path, prompts_from_file, SSRF) and requirements_met work"] = (
        fetch_status == 403
        and outdir_ok
        and model_guard_ok
        and pff_blocked
        and ssrf_blocked
        and req_met_ok
    )

    return checks


def main() -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as td:
        sys.argv = [
            os.path.join(ROOT, "launch.py"),
            "--always-cpu",
            "--skip-prepare-environment",
            "--data-dir",
            td,
            "--no-download-sd-model",
        ]
        importlib.import_module("modules.launch_utils")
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


def test_audit_fixes():
    proc = subprocess.run(
        [sys.executable, "-I", "-B", __file__],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0 and proc.stdout.strip().splitlines()[-1:] == ["OK"], proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
