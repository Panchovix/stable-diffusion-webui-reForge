import importlib
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

import gradio as gr
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks():
    from modules import processing, sd_models, sd_samplers, sd_samplers_cfg_denoiser, sd_samplers_common, sd_samplers_kdiffusion, shared
    from modules.processing_scripts.refiner import ScriptRefiner
    from modules_forge import native_pipeline, sampling_host

    checks = {}

    # 1. ScriptRefiner UI, infotext round-trip, and setup normalization (with & without checkpoint)
    sd_samplers.set_samplers()
    with gr.Blocks():
        ref_script = ScriptRefiner()
        controls = ref_script.ui(False)
    enable_c, ckpt_c, switch_c, samp_c, sched_c, cfg_c, loras_c = controls
    paste_map = {pf.api: pf[1] for pf in ref_script.infotext_fields if getattr(pf, "api", None)}
    sample_infotext = {
        "Refiner": "",
        "Refiner switch at": 0.6,
        "Refiner sampler": "DPM++ 2M",
        "Refiner schedule type": "Karras",
        "Refiner CFG scale": 3.5,
    }
    parsed = {
        (pf.api if getattr(pf, "api", None) else "enable"): (pf[1](sample_infotext) if callable(pf[1]) else sample_infotext.get(pf[1]))
        for pf in ref_script.infotext_fields
    }
    p_ui = types.SimpleNamespace()
    ref_script.setup(p_ui, True, "", 0.6, "DPM++ 2M", "Karras", 3.5)
    p_noop = types.SimpleNamespace()
    ref_script.setup(p_noop, True, "", 0.8, "Use same sampler", "Use same scheduler", 0.0)
    checks["ScriptRefiner UI exposes sampler/scheduler/cfg and setup normalizes overrides with or without ckpt"] = (
        len(controls) == 7
        and set(paste_map) == {"refiner_checkpoint", "refiner_switch_at", "refiner_sampler", "refiner_scheduler", "refiner_cfg_scale", "refiner_lora_replacement"}
        and parsed["enable"] is True
        and parsed["refiner_sampler"] == "DPM++ 2M"
        and parsed["refiner_scheduler"] == "Karras"
        and parsed["refiner_cfg_scale"] == 3.5
        and p_ui.refiner_checkpoint is None
        and p_ui.refiner_switch_at == 0.6
        and p_ui.refiner_sampler == "DPM++ 2M"
        and p_ui.refiner_scheduler == "Karras"
        and p_ui.refiner_cfg_scale == 3.5
        and all(getattr(p_noop, f) is None for f in ("refiner_checkpoint", "refiner_switch_at", "refiner_sampler", "refiner_scheduler", "refiner_cfg_scale"))
    )

    rules = "-*\nB+0.5"
    ref_script.setup(p_ui, True, "", 0.4, "Use same sampler", "Use same scheduler", 0.0, rules)
    checks["LoRA-only refiner runs without checkpoint, sampler or CFG changes"] = (
        p_ui.refiner_lora_replacement == rules and p_ui.refiner_switch_at == 0.4
        and paste_map["refiner_lora_replacement"]({"Refiner LoRA rules": rules}) == rules
    )
    ref_script.setup(p_ui, False, "", 0.4, "Use same sampler", "Use same scheduler", 0.0, rules)
    checks["disabled refiner ignores rules still in the editor"] = p_ui.refiner_switch_at is None and not p_ui.refiner_lora_replacement

    # Simulate an activation that mutates the target and then fails. The next
    # pass must see the original object references, tags, hashes and hooks.
    from modules import extra_networks
    from modules_forge import refiner_stage

    _, base_tags = extra_networks.parse_prompt("<lora:A:1>")
    _, hr_tags = extra_networks.parse_prompt("<lora:H:0.5>")
    catalog = types.SimpleNamespace(available_networks={"Default": types.SimpleNamespace()}, loaded_networks=["old"])
    original, baseline = object(), types.SimpleNamespace(shallow_copy=lambda: types.SimpleNamespace())
    model = types.SimpleNamespace(forge_objects=original, forge_objects_after_applying_lora=baseline, current_lora_hash="base")
    p_rules = types.SimpleNamespace(
        sd_model=model, disable_extra_networks=False, extra_network_data=base_tags, hr_extra_network_data=hr_tags,
        refiner_lora_replacement="H=B\n-Default", refiner_switch_at=0.5, is_hr_pass=True, c="original",
        extra_generation_params={"Lora hashes": "A: old"}, _lora_hook_specs=["base"],
    )
    refiner_stage.prepare(p_rules)
    def failing_activation(p, data):
        assert p._refiner_lora_active and data is p.hr_extra_network_data
        assert [entry.items for entry in data["lora"]] == [["B", "0.5"]]
        p.sd_model.current_lora_hash = "modified"
        p.sd_model.forge_objects_after_applying_lora = None
        p.extra_generation_params["Lora hashes"] = "B: refiner"
        p.c = "changed"
        p._lora_hook_specs = []
        catalog.loaded_networks.clear()
        raise RuntimeError("activation aborted")

    with mock.patch.dict(sys.modules, {"networks": catalog}), mock.patch.dict(shared.opts.data, sd_lora="Default"), \
            mock.patch.object(extra_networks, "activate", side_effect=failing_activation):
        try:
            with refiner_stage.sampling_pass(p_rules):
                refiner_stage.activate(p_rules)
        except RuntimeError as error:
            assert str(error) == "activation aborted"
        else:
            raise AssertionError("the activation exception must propagate")
    checks["refiner LoRA failure restores model, conditioning, tags, hash state and hooks"] = (
        model.current_lora_hash == "base" and model.forge_objects is original and model.forge_objects_after_applying_lora is baseline
        and p_rules.c == "original" and p_rules._lora_hook_specs == ["base"] and catalog.loaded_networks == ["old"]
        and p_rules.extra_network_data is base_tags and p_rules.hr_extra_network_data is hr_tags
        and p_rules.extra_generation_params["Lora hashes"] == "A: old" and not hasattr(p_rules, "_refiner_lora_stack")
        and not hasattr(p_rules, "_refiner_lora_active")
    )

    # 2. align_refiner_sigmas continuity & edge case
    tail = torch.tensor([10.0, 5.0, 1.0, 0.0], dtype=torch.float32)
    aligned = sd_samplers_common.align_refiner_sigmas(tail, torch.tensor(4.0))
    flat_tail = torch.tensor([0.0, 0.0], dtype=torch.float32)
    aligned_short = sd_samplers_common.align_refiner_sigmas(flat_tail, torch.tensor(2.0))
    checks["align_refiner_sigmas matches handoff sigma seamlessly and handles short tails"] = (
        torch.isclose(aligned[0], torch.tensor(4.0))
        and torch.isclose(aligned[1], torch.tensor(2.0))
        and torch.isclose(aligned[-1], torch.tensor(0.0))
        and torch.isclose(aligned_short[0], torch.tensor(2.0))
    )

    # 3. Classic CFG-only switch in apply_refiner + CFGDenoiser honors hires_fix_refiner_pass
    p_cfg = types.SimpleNamespace(
        refiner_switch_at=0.5,
        refiner_checkpoint_info=None,
        refiner_cfg_scale=2.5,
        refiner_sampler=None,
        refiner_scheduler=None,
        enable_hr=True,
        is_hr_pass=True,
        hr_cfg=7.0,
        extra_generation_params={},
    )
    fake_model = types.SimpleNamespace(sd_checkpoint_info="base_info", cond_stage_key="eps")
    denoiser = sd_samplers_cfg_denoiser.CFGDenoiser(types.SimpleNamespace())
    denoiser.p = p_cfg
    denoiser.total_steps = 10
    denoiser.inner_model_sigmas = torch.linspace(14.0, 0.0, 11)
    denoiser._inner = types.SimpleNamespace(sigmas=denoiser.inner_model_sigmas)
    orig_inner = type(denoiser).inner_model
    type(denoiser).inner_model = property(lambda self: self._inner)
    try:
        orig_hr_opt = getattr(shared.opts, "hires_fix_refiner_pass", "second pass")
        orig_by_steps = getattr(shared.opts, "refiner_switch_by_sample_steps", False)
        shared.opts.refiner_switch_by_sample_steps = True
        shared.opts.hires_fix_refiner_pass = "first pass"
        with mock.patch.object(sd_models.model_data, "sd_model", fake_model), mock.patch.object(sd_models, "reload_model_weights") as m_reload:
            denoiser.step = 6
            sw_blocked = sd_samplers_common.apply_refiner(denoiser, torch.zeros(1, 4, 8, 8))
            blocked_override = denoiser._refiner_cfg_scale
            shared.opts.hires_fix_refiner_pass = "second pass"
            sw_ret = sd_samplers_common.apply_refiner(denoiser, torch.zeros(1, 4, 8, 8))
            applied_override = denoiser._refiner_cfg_scale
        checks["Classic apply_refiner swaps CFG without reload_model_weights and obeys hires pass policy"] = (
            sw_blocked is False
            and blocked_override is None
            and sw_ret is False
            and applied_override == 2.5
            and denoiser._refiner_cfg_applied is True
            and m_reload.call_count == 0
            and p_cfg.extra_generation_params.get("Refiner CFG scale") == 2.5
        )
    finally:
        shared.opts.hires_fix_refiner_pass = orig_hr_opt
        shared.opts.refiner_switch_by_sample_steps = orig_by_steps
        type(denoiser).inner_model = orig_inner

    # 4. Classic KDiffusionSampler two-stage sampler/scheduler/CFG split (sample and sample_img2img)
    stage_calls = []

    class _FakeModelSampling:
        def noise_scaling(self, sigma, noise, latent):
            return noise + latent

    class _FakeUnet:
        def __init__(self):
            self.model_options = {}

        def get_model_object(self, name):
            assert name == "model_sampling"
            return _FakeModelSampling()

    fake_sigmas_table = torch.tensor([14.0, 10.0, 6.0, 3.0, 1.0, 0.0])
    fake_wrap = types.SimpleNamespace(
        sigmas=torch.tensor([0.1, 14.0]),
        log_sigmas=torch.log(torch.tensor([0.1, 14.0])),
        inner_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=_FakeUnet())),
        get_sigmas=lambda n: torch.linspace(14.0, 0.0, n + 1)[:-1].tolist() and torch.cat([torch.linspace(14.0, 0.1, n), torch.zeros(1)]),
    )
    fake_sd_model = types.SimpleNamespace(
        is_sdxl=True,
        sd_checkpoint_info=types.SimpleNamespace(short_title="base"),
        model=types.SimpleNamespace(conditioning_key="crossattn"),
        forge_objects=types.SimpleNamespace(unet=_FakeUnet()),
    )

    def fake_sample_a1111(sampler_obj, unet, x, sigmas, kwargs, *, seed):
        stage_calls.append({
            "funcname": sampler_obj.funcname,
            "scheduler_name": getattr(sampler_obj, "scheduler_name", None),
            "sigmas": sigmas.clone(),
            "cond_scale": sampler_obj.sampler_extra_args["cond_scale"],
            "refiner_cfg_override": getattr(sampler_obj.model_wrap_cfg, "_refiner_cfg_scale", None),
            "step_start": sampler_obj.model_wrap_cfg.step,
            "total_steps": sampler_obj.model_wrap_cfg.total_steps,
        })
        sampler_obj.callback_state({"i": 0, "x": x, "denoised": x})
        return x * 0.5

    p_kdiff = types.SimpleNamespace(
        steps=6,
        cfg_scale=7.0,
        hr_cfg=7.0,
        sampler_name="Euler",
        scheduler="Uniform",
        hr_scheduler=None,
        is_hr_pass=False,
        enable_hr=False,
        seed=42,
        seeds=[42],
        eta=None,
        s_min_uncond=0.0,
        s_churn=0.0,
        s_tmin=0.0,
        s_tmax=0.0,
        s_noise=1.0,
        refiner_checkpoint=None,
        refiner_checkpoint_info=None,
        refiner_switch_at=0.5,
        refiner_cfg_scale=3.0,
        refiner_sampler="DPM++ 2M",
        refiner_scheduler="Karras",
        denoising_strength=1.0,
        sampler_noise_scheduler_override=None,
        rng=types.SimpleNamespace(next=lambda: torch.zeros(1, 4, 8, 8)),
        scripts=types.SimpleNamespace(process_before_every_step=mock.MagicMock()),
        extra_generation_params={},
    )

    with mock.patch.object(sd_models.model_data, "sd_model", fake_sd_model), \
         mock.patch.object(sd_samplers_kdiffusion, "a1111_table", return_value=fake_wrap), \
         mock.patch.object(sd_samplers_kdiffusion, "lazy_table"), \
         mock.patch.object(sd_samplers_kdiffusion, "sampling_prepare"), \
         mock.patch.object(sd_samplers_kdiffusion, "sampling_cleanup"), \
         mock.patch.object(sd_samplers_kdiffusion, "sigma_max_anchor", side_effect=lambda p, mw, lbl, sm: sm), \
         mock.patch.object(sampling_host, "sample_a1111", side_effect=fake_sample_a1111):
        s_base = sd_samplers.create_sampler("Euler", fake_sd_model, scheduler="Uniform")
        res = s_base.sample(p_kdiff, torch.ones(1, 4, 8, 8), "c", "uc")
        img2img_res = s_base.sample_img2img(p_kdiff, torch.ones(1, 4, 8, 8), torch.ones(1, 4, 8, 8), "c", "uc")

    checks["KDiffusionSampler sample and sample_img2img split cleanly across sampler/scheduler/CFG"] = (
        res.shape == (1, 4, 8, 8)
        and img2img_res.shape == (1, 4, 8, 8)
        and len(stage_calls) == 4
        and stage_calls[0]["funcname"] == "sample_euler"
        and stage_calls[0]["cond_scale"] == 7.0
        and stage_calls[1]["funcname"] == "sample_dpmpp_2m"
        and stage_calls[1]["cond_scale"] == 3.0
        and stage_calls[1]["step_start"] == 3
        and torch.isclose(stage_calls[0]["sigmas"][-1], stage_calls[1]["sigmas"][0])
        and torch.isclose(stage_calls[2]["sigmas"][-1], stage_calls[3]["sigmas"][0])
        and p_kdiff.extra_generation_params.get("Schedule type") == "Uniform"
        and p_kdiff.extra_generation_params.get("Refiner sampler") == "DPM++ 2M"
        and p_kdiff.extra_generation_params.get("Refiner schedule type") == "Karras"
        and p_kdiff.extra_generation_params.get("Refiner CFG scale") == 3.0
    )

    # 5. sampling_host.sample_processing (nativo mode) two-stage split without ckpt change
    host_stages = []

    class _MockUnet:
        def __init__(self):
            self.model = types.SimpleNamespace(process_latent_out=lambda t: t)
            self.model_options = {}

        def get_model_object(self, name):
            return types.SimpleNamespace(sigma=lambda ts: ts)

    mock_sd_host = types.SimpleNamespace(
        sd_checkpoint_info=types.SimpleNamespace(short_title="base_host"),
        forge_objects=types.SimpleNamespace(unet=_MockUnet(), clip="clip", vae=types.SimpleNamespace(decode=lambda s: torch.zeros(1, 8, 8, 3))),
        forge_objects_after_applying_lora=types.SimpleNamespace(shallow_copy=lambda: mock_sd_host.forge_objects),
    )
    mock_sd_host.forge_objects.clip = types.SimpleNamespace(tokenize=lambda t: t, encode_from_tokens_scheduled=lambda t: [[torch.zeros(1, 1, 4), {}]])

    def capture_stages(stages_iter, latent, **kwargs):
        host_stages.extend(list(stages_iter))
        return latent

    p_host = types.SimpleNamespace(
        sd_model=mock_sd_host,
        steps=6,
        cfg_scale=6.5,
        batch_size=1,
        height=64,
        width=64,
        prompts=["a cat"],
        negative_prompts=[""],
        sampler_name="Euler",
        scheduler="Automatic",
        refiner_checkpoint_info=None,
        refiner_switch_at=0.5,
        refiner_cfg_scale=2.0,
        refiner_sampler="DPM++ 2M",
        refiner_scheduler="Karras",
        seed=1,
        seeds=[1],
        extra_generation_params={},
    )
    with mock.patch.object(sampling_host, "sample_stages", side_effect=capture_stages), \
         mock.patch("modules_forge.sampling_link.patch_unet"), \
         mock.patch("modules_forge.sampling_link.native_sigmas", side_effect=lambda ms, sch, st, dn, sampler=None, **_kw: torch.linspace(12.0, 0.0, st + 1) if sch != "karras" else torch.linspace(10.0, 0.0, st + 1) ** 2 / 10.0), \
         mock.patch("modules_forge.vae_nan.decode_with_nan_fallback", side_effect=lambda vae, fn, label="vae": fn()):
        sampling_host.sample_processing(p_host, "nativo")

    checks["sampling_host.sample_processing splits into 2 stages with refiner sampler/scheduler/CFG"] = (
        len(host_stages) == 2
        and host_stages[0].sampler == "euler"
        and host_stages[0].cfg == 6.5
        and host_stages[1].sampler == "dpmpp_2m"
        and host_stages[1].cfg == 2.0
        and torch.isclose(host_stages[0].sigmas[-1], host_stages[1].sigmas[0])
        and p_host.extra_generation_params.get("Refiner sampler") == "DPM++ 2M"
    )

    # 6. native_pipeline.sample two-stage swap when dual is None
    native_stages = []
    family_mock = types.SimpleNamespace(kind="image", label="Anima", cls="Anima", stages=None, defaults=None, variants=None, recipes=())
    p_native = types.SimpleNamespace(
        steps=6,
        cfg_scale=5.0,
        seed=9,
        seeds=[9],
        refiner_switch_at=0.5,
        refiner_cfg_scale=2.0,
        refiner_sampler="DPM++ 2M",
        refiner_scheduler="Karras",
        extra_generation_params={},
    )
    unet_nat = _MockUnet()
    with mock.patch.object(sampling_host, "sample_stages", side_effect=lambda stg, lat, **kw: (native_stages.extend(list(stg)), lat)[1]), \
         mock.patch("modules_forge.sampling_link.native_sigmas", side_effect=lambda ms, sch, st, dn, sampler=None, **_kw: torch.linspace(1.0, 0.0, st + 1) if sch != "karras" else torch.linspace(1.0, 0.0, st + 1) ** 2), \
         mock.patch.object(native_pipeline, "conditioned", return_value=([["pos", {}]], [["neg", {}]])), \
         mock.patch.object(native_pipeline, "controlled", side_effect=lambda p, u, pos, neg, rows, hires: (u, pos, neg)), \
         mock.patch.object(native_pipeline, "guider", return_value=None), \
         mock.patch.object(native_pipeline, "live_preview", return_value=None):
        native_pipeline.sample(p_native, family_mock, unet_nat, ([], []), torch.zeros(1, 16, 8, 8), 6, 5.0, "euler", "normal")

    checks["native_pipeline.sample emits 2 stages when refiner overrides are set"] = (
        len(native_stages) == 2
        and native_stages[0].sampler == "euler"
        and native_stages[0].cfg == 5.0
        and native_stages[1].sampler == "dpmpp_2m"
        and native_stages[1].cfg == 2.0
        and torch.isclose(native_stages[0].sigmas[-1], native_stages[1].sigmas[0])
        and p_native.extra_generation_params.get("Refiner CFG scale") == 2.0
    )

    # 7. xyz_grid exposes new Refiner axes
    xyz_spec = importlib.util.spec_from_file_location("xyz_grid_refiner_test", os.path.join(ROOT, "scripts", "xyz_grid.py"))
    xyz_mod = importlib.util.module_from_spec(xyz_spec)
    xyz_spec.loader.exec_module(xyz_mod)
    axes = {a.label: a for a in xyz_mod.axis_options}
    checks["xyz_grid exposes Refiner CFG scale, Refiner sampler, and Refiner schedule type axes"] = (
        "Refiner CFG scale" in axes
        and "Refiner sampler" in axes
        and "Refiner schedule type" in axes
        and "Use same sampler" in axes["Refiner sampler"].choices()
        and "Use same scheduler" in axes["Refiner schedule type"].choices()
    )

    # 8. Hires-pass _refiner_cfg_scale isolation across Stage 1 and Stage 2 in _run_with_refiner_split
    stage_calls.clear()
    p_hr = types.SimpleNamespace(
        steps=6,
        cfg_scale=6.0,
        hr_cfg=7.0,
        sampler_name="Euler",
        scheduler="Uniform",
        hr_scheduler="Uniform",
        is_hr_pass=True,
        enable_hr=True,
        seed=42,
        seeds=[42],
        eta=None,
        s_min_uncond=0.0,
        s_churn=0.0,
        s_tmin=0.0,
        s_tmax=0.0,
        s_noise=1.0,
        refiner_checkpoint=None,
        refiner_checkpoint_info=None,
        refiner_switch_at=0.5,
        refiner_cfg_scale=2.5,
        refiner_sampler="DPM++ 2M",
        refiner_scheduler="Karras",
        denoising_strength=1.0,
        sampler_noise_scheduler_override=None,
        rng=types.SimpleNamespace(next=lambda: torch.zeros(1, 4, 8, 8)),
        scripts=types.SimpleNamespace(process_before_every_step=mock.MagicMock()),
        extra_generation_params={"Schedule type": "Uniform"},
    )
    orig_hr_opt = getattr(shared.opts, "hires_fix_refiner_pass", "second pass")
    shared.opts.hires_fix_refiner_pass = "second pass"
    try:
        with mock.patch.object(sd_models.model_data, "sd_model", fake_sd_model), \
             mock.patch.object(sd_samplers_kdiffusion, "a1111_table", return_value=fake_wrap), \
             mock.patch.object(sd_samplers_kdiffusion, "lazy_table"), \
             mock.patch.object(sd_samplers_kdiffusion, "sampling_prepare"), \
             mock.patch.object(sd_samplers_kdiffusion, "sampling_cleanup"), \
             mock.patch.object(sd_samplers_kdiffusion, "sigma_max_anchor", side_effect=lambda p, mw, lbl, sm: sm), \
             mock.patch.object(sampling_host, "sample_a1111", side_effect=fake_sample_a1111):
            s_hr = sd_samplers.create_sampler("Euler", fake_sd_model, scheduler="Uniform")
            s_hr.sample(p_hr, torch.ones(1, 4, 8, 8), "c", "uc")
    finally:
        shared.opts.hires_fix_refiner_pass = orig_hr_opt

    checks["KDiffusionSampler hires pass isolates _refiner_cfg_scale to Stage 2 only"] = (
        len(stage_calls) == 2
        and stage_calls[0]["refiner_cfg_override"] is None
        and stage_calls[0]["cond_scale"] == 6.0
        and stage_calls[1]["refiner_cfg_override"] == 2.5
        and stage_calls[1]["cond_scale"] == 2.5
    )

    # 9. API request models expose top-level refiner fields
    from modules.api import models as api_models
    expected_refiner_fields = {"refiner_checkpoint", "refiner_switch_at", "refiner_cfg_scale", "refiner_sampler", "refiner_scheduler"}
    checks["API txt2img and img2img models expose refiner_cfg_scale, refiner_sampler, and refiner_scheduler"] = (
        expected_refiner_fields.issubset(api_models.StableDiffusionTxt2ImgProcessingAPI.model_fields)
        and expected_refiner_fields.issubset(api_models.StableDiffusionImg2ImgProcessingAPI.model_fields)
    )

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data_dir:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data_dir, "--no-download-sd-model"]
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


def test_refiner_advanced():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
