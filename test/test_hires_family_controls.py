import contextlib
import copy
import dataclasses
import importlib
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

import gradio as gr
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_module(name, *rel_parts):
    path = os.path.join(ROOT, *rel_parts)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_native_stubs():
    import comfy.model_base
    import comfy.model_patcher
    import comfy.supported_models
    from modules_forge import families

    by_name = {c.__name__: c for c in comfy.supported_models.models}
    family = {name: families.describe(cls) for name, cls in by_name.items()}
    calls = []

    class ToyDiT(torch.nn.Module):
        dtype = torch.float32

        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x, t, **kwargs):
            calls.append(round(float(t[0]), 6))
            return x * 0.0

    class ToyEncoder:
        def tokenize(self, text, **kwargs):
            return {"t": [text]}

        def encode_from_tokens_scheduled(self, tokens, **kwargs):
            return [[torch.zeros([1, 2, 4]), {}]]

    class LatentVAE:
        def decode(self, latent):
            return latent[:, :3].movedim(1, -1).clamp(-1, 1) * 0.5 + 0.5

        def encode(self, pixels):
            pooled = torch.nn.functional.avg_pool2d(pixels.movedim(-1, 1) * 2 - 1, 8)
            return pooled.repeat(1, 6, 1, 1)[:, :16].unsqueeze(2)

    def cpu_unet(name, model_type=comfy.model_base.ModelType.FLOW, settings=None):
        config = by_name[name]({"disable_unet_model_creation": True})
        if settings is not None:
            config.sampling_settings = dict(config.sampling_settings, **settings)
        model = comfy.model_base.BaseModel(config, model_type, device=torch.device("cpu"))
        model.diffusion_model = ToyDiT()
        return comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))

    def hires_p(name, hr_w, hr_h, model_type=comfy.model_base.ModelType.FLOW, filename=None, **fields):
        unet = cpu_unet(name, model_type=model_type)
        objects = types.SimpleNamespace(unet=unet, clip=ToyEncoder(), vae=LatentVAE())
        sd_model = types.SimpleNamespace(
            family=dataclasses.replace(family[name]),
            forge_objects=objects,
            forge_objects_original=types.SimpleNamespace(unet=unet.clone()),
            sd_checkpoint_info=types.SimpleNamespace(filename=filename or f"/x/{name.lower()}.safetensors"),
        )
        p = types.SimpleNamespace(
            sd_model=sd_model,
            prompts=["cat"],
            negative_prompts=["neg"],
            hr_prompts=["cat"],
            hr_negative_prompts=["neg"],
            seeds=[12345],
            steps=4,
            cfg_scale=4.0,
            sampler_name="Euler",
            scheduler="Simple",
            batch_size=1,
            width=32,
            height=32,
            scripts=None,
            extra_generation_params={},
            recipes=None,
            shift=None,
            mu_by_resolution=None,
            frames=None,
            enable_hr=True,
            denoising_strength=0.5,
            hr_upscale_to_x=hr_w,
            hr_upscale_to_y=hr_h,
            hr_second_pass_steps=3,
            hr_sampler_name=None,
            hr_scheduler=None,
            hr_cfg=0.0,
            hr_shift=None,
            hr_mu_by_resolution=None,
            hr_ztsnr=None,
            latent_scale_mode={"mode": "nearest-exact", "antialias": False},
            truncate_x=0,
            truncate_y=0,
        )
        for k, v in fields.items():
            setattr(p, k, v)
        return p

    return by_name, family, calls, cpu_unet, hires_p


def _run_native_checks(checks):
    import comfy.model_base
    import comfy.model_sampling
    import comfy.samplers
    from modules_forge import native_pipeline, role_loader, sampling_host
    from modules_forge.comfy_recipes import model_advanced

    by_name, family, calls, cpu_unet, hires_p = _make_native_stubs()

    # Gradio calls ScriptFamily.setup before the selected checkpoint is loaded.
    # A different model can still be resident during the first deferred request.
    from modules import sd_models, shared
    from modules.processing_scripts.family import ScriptFamily
    from modules_forge import family_controls
    script = ScriptFamily()
    script.family = types.SimpleNamespace(names=['shift', 'variant', 'mu_by_resolution'])
    prev = hires_p('Anima', 64, 64).sd_model
    for name, variant, value in [('MOSSImage', None, 4.25), ('Krea2', 'raw', 1.1), ('Anima', None, 3.25)]:
        choice = types.SimpleNamespace(filename=f'/models/{name}.safetensors', family=family[name])
        with mock.patch.object(sd_models.model_data, 'sd_model', prev if name != 'Anima' else None), \
                mock.patch.dict(sd_models.checkpoint_aliases, {name: choice}), \
                mock.patch.dict(shared.opts.data, {'sd_checkpoint_load_mode': sd_models.LOAD_MODE_DEFERRED, 'sd_model_checkpoint': name}):
            req = types.SimpleNamespace(override_settings={}, shift=None, mu_by_resolution=None, hr_shift=2.75)
            script.setup(req, value, variant, False)
            checks[f'first deferred {name} request retains manual base Shift/Mu and separate Hires Shift'] = (
                req.shift == value and req.hr_shift == 2.75 and (name != 'Krea2' or req.mu_by_resolution is False)
            )
    with mock.patch.object(family_controls, 'classic_header_sampling_info', return_value={'prediction': 'v', 'ztsnr': False}):
        stale = types.SimpleNamespace(sd_checkpoint_info=types.SimpleNamespace(filename='/old'), sampling_info={'prediction': 'flow', 'shift': 2.0})
        req = types.SimpleNamespace(sd_model=stale, shift=None, ztsnr=None)
        family_controls.setup_values(req, {'shift': 3.0, 'ztsnr': True}, (types.SimpleNamespace(filename='/new'), None, None))
        checks['deferred classic sampling uses the target header, not the prior checkpoint'] = req.shift is None and req.ztsnr is True

    def toy_generate(p):
        calls.clear()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            native_pipeline.generate(p)
        dedup = [t for i, t in enumerate(calls) if i == 0 or calls[i - 1] != t]
        return dedup, buf.getvalue().splitlines()

    def flow_sigmas(name, shift_val, steps, denoise=1.0):
        u = model_advanced.model_sampling_sd3(cpu_unet(name), shift_val, multiplier=1.0)
        return [round(float(s), 6) for s in comfy.samplers.KSampler(u, steps=steps, device="cpu", sampler="euler", scheduler="simple", denoise=denoise).sigmas[:-1]]

    from modules import sd_schedulers
    p_flux2 = hires_p("MOSSImage", 96, 64, scheduler="Flux2", hr_scheduler="flux2")
    actual, _ = toy_generate(p_flux2)
    base_grid = sd_schedulers.flux2_scheduler(4, 32, 32)
    hr_grid = sd_schedulers.flux2_scheduler(6, 96, 64)[-4:]
    checks["Flux2 uses the actual resolution and full denoise grid of each native pass"] = (
        actual == [round(float(s), 6) for grid in (base_grid, hr_grid) for s in grid[:-1]]
    )

    # 1. Native Anima & MOSSImage flow: base shift=3.0 (MOSS default 5.0) / 4.0 (Anima default 3.0) + hr_shift=6.0 vs inherit hr_shift=None
    p_moss_ovr = hires_p("MOSSImage", 64, 64, shift=3.0, hr_shift=6.0)
    seen_moss_ovr, _ = toy_generate(p_moss_ovr)

    p_moss_inh = hires_p("MOSSImage", 64, 64, shift=3.0, hr_shift=None)
    seen_moss_inh, _ = toy_generate(p_moss_inh)

    p_ovr = hires_p("Anima", 64, 64, shift=4.0, hr_shift=6.0)
    seen_ovr, _ = toy_generate(p_ovr)

    p_inh = hires_p("Anima", 64, 64, shift=4.0, hr_shift=None)
    seen_inh, _ = toy_generate(p_inh)

    p_bad_mu = hires_p("Anima", 64, 64, shift=4.0, hr_shift=6.0, hr_mu_by_resolution=True)
    seen_bad_mu, lines_bad_mu = toy_generate(p_bad_mu)

    p_bad_mu_false_ztsnr = hires_p("Anima", 64, 64, shift=4.0, hr_mu_by_resolution=False, hr_ztsnr=True)
    seen_bad_mu_false_ztsnr, lines_bad_mu_false_ztsnr = toy_generate(p_bad_mu_false_ztsnr)

    p_no_shift = hires_p("Anima", 64, 64, model_type=comfy.model_base.ModelType.EPS, hr_shift=5.0)
    _, lines_no_shift = toy_generate(p_no_shift)

    from PIL import Image
    p_firstpass = hires_p(
        "Anima", 64, 64, shift=4.0, hr_shift=6.0,
        firstpass_image=Image.new("RGB", (32, 32), (128, 128, 128)),
    )
    seen_firstpass, lines_firstpass = toy_generate(p_firstpass)

    checks["native Anima/MOSS flow: base shift + hr_shift=6.0 uses distinct sigmas and records both Shift and Hires Shift; hr_shift=None inherits cleanly"] = (
        len(seen_moss_ovr) == 7
        and seen_moss_ovr[:4] == flow_sigmas("MOSSImage", 3.0, 4, 1.0)
        and seen_moss_ovr[4:] == flow_sigmas("MOSSImage", 6.0, 3, 0.5)
        and p_moss_ovr.extra_generation_params.get("Shift") == 3.0
        and p_moss_ovr.extra_generation_params.get("Hires Shift") == 6.0
        and seen_moss_inh[:4] == flow_sigmas("MOSSImage", 3.0, 4, 1.0)
        and seen_moss_inh[4:] == flow_sigmas("MOSSImage", 3.0, 3, 0.5)
        and p_moss_inh.extra_generation_params.get("Shift") == 3.0
        and "Hires Shift" not in p_moss_inh.extra_generation_params
        and len(seen_ovr) == 7
        and seen_ovr[:4] == flow_sigmas("Anima", 4.0, 4, 1.0)
        and seen_ovr[4:] == flow_sigmas("Anima", 6.0, 3, 0.5)
        and seen_ovr[4:] != flow_sigmas("Anima", 4.0, 3, 0.5)
        and p_ovr.extra_generation_params.get("Shift") == 4.0
        and p_ovr.extra_generation_params.get("Hires Shift") == 6.0
        and seen_inh[:4] == flow_sigmas("Anima", 4.0, 4, 1.0)
        and seen_inh[4:] == flow_sigmas("Anima", 4.0, 3, 0.5)
        and p_inh.extra_generation_params.get("Shift") == 4.0
        and "Hires Shift" not in p_inh.extra_generation_params
        and seen_bad_mu[4:] == flow_sigmas("Anima", 6.0, 3, 0.5)
        and "Hires Mu by resolution" in (p_bad_mu.extra_generation_params.get("No effect on this family") or "")
        and any("does not support Mu by resolution" in ln for ln in lines_bad_mu)
        and seen_bad_mu_false_ztsnr[4:] == flow_sigmas("Anima", 4.0, 3, 0.5)
        and "Hires Mu by resolution" in (p_bad_mu_false_ztsnr.extra_generation_params.get("No effect on this family") or "")
        and "Hires Zero Terminal SNR" in (p_bad_mu_false_ztsnr.extra_generation_params.get("No effect on this family") or "")
        and any("does not support Mu by resolution" in ln for ln in lines_bad_mu_false_ztsnr)
        and any("does not use Zero Terminal SNR in hires fix" in ln for ln in lines_bad_mu_false_ztsnr)
        and "Hires Shift" not in p_bad_mu_false_ztsnr.extra_generation_params
        and "Hires Shift" in (p_no_shift.extra_generation_params.get("No effect on this family") or "")
        and any("takes no shift in hires fix" in ln for ln in lines_no_shift)
        and seen_firstpass == flow_sigmas("Anima", 6.0, 3, 0.5)
        and p_firstpass.extra_generation_params.get("Shift") == 4.0
        and p_firstpass.extra_generation_params.get("Hires Shift") == 6.0
        and not any("shift" in ln.lower() for ln in lines_firstpass)
    )

    # 2. Native Krea2 Raw (mu_by_resolution)
    raw_mu = family["Krea2"].variants["raw"]["mu_by_resolution"]
    first_mu = native_pipeline.resolution_mu(raw_mu, 32, 32)
    hires_mu = native_pipeline.resolution_mu(raw_mu, 64, 64)

    def flux_sigmas(mu_val, size, steps, denoise=1.0):
        u = model_advanced.model_sampling_flux(cpu_unet("Krea2", comfy.model_base.ModelType.FLUX), mu_val, mu_val, size, size)
        return [round(float(s), 6) for s in comfy.samplers.KSampler(u, steps=steps, device="cpu", sampler="euler", scheduler="simple", denoise=denoise).sigmas[:-1]]

    def run_krea2(**fields):
        p = hires_p("Krea2", 64, 64, model_type=comfy.model_base.ModelType.FLUX, filename="/x/krea2_raw_bf16.safetensors", **fields)
        seen, lines = toy_generate(p)
        return p, seen, lines

    p_def, seen_def, _ = run_krea2()
    p_hr_mu, seen_hr_mu, _ = run_krea2(hr_shift=1.25)
    p_hr_off, seen_hr_off, _ = run_krea2(hr_mu_by_resolution=False)
    p_hr_on, seen_hr_on, _ = run_krea2(mu_by_resolution=False, hr_mu_by_resolution=True)
    p_hr_both, seen_hr_both, lines_hr_both = run_krea2(hr_mu_by_resolution=True, hr_shift=1.25)

    checks["native Krea2 Raw: default auto Hires Mu, explicit hr_shift override, hr_mu_by_resolution=False disable, and base-off + hr_mu_by_resolution=True enable"] = (
        seen_def[:4] == flux_sigmas(first_mu, 32, 4, 1.0)
        and seen_def[4:] == flux_sigmas(hires_mu, 64, 3, 0.5)
        and (p_def.extra_generation_params.get("Mu"), p_def.extra_generation_params.get("Hires Mu")) == (first_mu, hires_mu)
        and "Hires Mu by resolution" not in p_def.extra_generation_params
        and seen_hr_mu[:4] == flux_sigmas(first_mu, 32, 4, 1.0)
        and seen_hr_mu[4:] == flux_sigmas(1.25, 64, 3, 0.5)
        and p_hr_mu.extra_generation_params.get("Hires Shift") == 1.25
        and "Hires Mu" not in p_hr_mu.extra_generation_params
        and "Hires Mu by resolution" not in p_hr_mu.extra_generation_params
        and seen_hr_off[:4] == flux_sigmas(first_mu, 32, 4, 1.0)
        and seen_hr_off[4:] == flux_sigmas(1.15, 64, 3, 0.5)
        and p_hr_off.extra_generation_params.get("Hires Shift") == 1.15
        and "Hires Mu" not in p_hr_off.extra_generation_params
        and p_hr_off.extra_generation_params.get("Hires Mu by resolution") is False
        and seen_hr_on[:4] == flux_sigmas(1.15, 32, 4, 1.0)
        and seen_hr_on[4:] == flux_sigmas(hires_mu, 64, 3, 0.5)
        and "Mu" not in p_hr_on.extra_generation_params
        and p_hr_on.extra_generation_params.get("Hires Mu") == hires_mu
        and p_hr_on.extra_generation_params.get("Hires Mu by resolution") is True
        and seen_hr_both[4:] == flux_sigmas(hires_mu, 64, 3, 0.5)
        and p_hr_both.extra_generation_params.get("Hires Mu") == hires_mu
        and p_hr_both.extra_generation_params.get("Hires Mu by resolution") is True
        and any("overrides Hires Shift" in ln for ln in lines_hr_both)
    )

    # 3. Native dual-expert: hr_shift patches BOTH high and low experts in Hires pass
    captured_stages = []
    orig_sample_stages = sampling_host.sample_stages

    def spy_sample_stages(stages, latent, **kwargs):
        captured_stages.append([(getattr(st.unet.get_model_object("model_sampling"), "shift", None), st.cfg) for st in stages])
        return latent

    p_dual = hires_p("Anima", 64, 64, shift=4.0, hr_shift=6.0, low_noise_expert="low_expert.safetensors", expert_boundary=0.5, expert_split="step")
    p_dual.sd_model.family = dataclasses.replace(p_dual.sd_model.family, dual_expert={"boundary": 0.5})
    low_u = cpu_unet("Anima")
    with mock.patch.object(role_loader, "load_dual_expert", return_value=("/m/low_expert.safetensors", low_u)), \
         mock.patch.object(sampling_host, "sample_stages", side_effect=spy_sample_stages):
        native_pipeline.generate(p_dual)

    checks["native dual-expert: hr_shift patches BOTH high-noise and low-noise experts in Hires pass"] = (
        len(captured_stages) == 2
        and [s for s, _ in captured_stages[0]] == [4.0, 4.0]
        and [s for s, _ in captured_stages[1]] == [6.0, 6.0]
        and p_dual.extra_generation_params.get("Shift") == 4.0
        and p_dual.extra_generation_params.get("Hires Shift") == 6.0
    )


def _run_classic_checks(checks):
    import comfy.model_base
    import comfy.model_patcher
    import comfy.model_sampling
    from modules import sd_models
    from modules_forge import sampling_link

    # 4. Classic A1111 flow checkpoint: base shift=2.0, hr_shift=5.0
    flow_cfg = types.SimpleNamespace(unet_config={}, sampling_settings={"shift": 1.0, "multiplier": 1000})

    class DummyFlowModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model_config = flow_cfg
            self.model_sampling = comfy.model_base.model_sampling(flow_cfg, comfy.model_base.ModelType.FLOW)
            self.current_patcher = None

    orig_flow_unet = comfy.model_patcher.ModelPatcher(DummyFlowModel(), torch.device("cpu"), torch.device("cpu"))
    fake_flow_sd = types.SimpleNamespace(
        forge_objects=types.SimpleNamespace(unet=orig_flow_unet.clone()),
        forge_objects_original=types.SimpleNamespace(unet=orig_flow_unet),
    )
    p_flow = types.SimpleNamespace(
        sd_model=fake_flow_sd,
        shift=2.0,
        hr_shift=5.0,
        is_hr_pass=False,
        extra_generation_params={},
        sampler=types.SimpleNamespace(model_wrap=types.SimpleNamespace(model_patcher=fake_flow_sd.forge_objects.unet)),
    )
    sampling_link.patch_unet(p_flow, hooks=False)
    base_ms_shift = fake_flow_sd.forge_objects.unet.get_model_object("model_sampling").shift
    base_wrap_shift = p_flow.sampler.model_wrap.model_patcher.get_model_object("model_sampling").shift

    # Simulate sample_hr_pass resetting forge_objects and setting is_hr_pass=True
    fake_flow_sd.forge_objects = types.SimpleNamespace(unet=orig_flow_unet.clone())
    p_flow.sampler = types.SimpleNamespace(model_wrap=types.SimpleNamespace(model_patcher=fake_flow_sd.forge_objects.unet))
    p_flow.is_hr_pass = True
    sampling_link.patch_unet(p_flow, hooks=False)
    hr_ms_shift = fake_flow_sd.forge_objects.unet.get_model_object("model_sampling").shift
    hr_wrap_shift = p_flow.sampler.model_wrap.model_patcher.get_model_object("model_sampling").shift

    # Inherit when hr_shift is None
    fake_flow_sd.forge_objects = types.SimpleNamespace(unet=orig_flow_unet.clone())
    p_flow_inh = types.SimpleNamespace(
        sd_model=fake_flow_sd,
        shift=2.0,
        hr_shift=None,
        is_hr_pass=True,
        extra_generation_params={"Shift": 2.0},
        sampler=types.SimpleNamespace(model_wrap=types.SimpleNamespace(model_patcher=fake_flow_sd.forge_objects.unet)),
    )
    sampling_link.patch_unet(p_flow_inh, hooks=False)
    inh_ms_shift = fake_flow_sd.forge_objects.unet.get_model_object("model_sampling").shift

    checks["classic A1111 flow: base patch_unet uses shift=2.0, hires patch_unet uses hr_shift=5.0, infotext keeps both Shift and Hires Shift"] = (
        base_ms_shift == 2.0
        and base_wrap_shift == 2.0
        and hr_ms_shift == 5.0
        and hr_wrap_shift == 5.0
        and p_flow.extra_generation_params.get("Shift") == 2.0
        and p_flow.extra_generation_params.get("Hires Shift") == 5.0
        and inh_ms_shift == 2.0
        and "Hires Shift" not in p_flow_inh.extra_generation_params
    )

    # 5. Classic A1111 v-pred checkpoint (hr_ztsnr)
    def make_vpred_model(builtin_ztsnr=False):
        vcfg = types.SimpleNamespace(unet_config={}, sampling_settings={"zsnr": builtin_ztsnr})

        class DummyVModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model_config = vcfg
                self.model_sampling = comfy.model_base.model_sampling(vcfg, comfy.model_base.ModelType.V_PREDICTION)
                self.current_patcher = None

        betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float32) ** 2
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        unet = comfy.model_patcher.ModelPatcher(DummyVModel(), torch.device("cpu"), torch.device("cpu"))

        class FakeVPredModel:
            pass

        model = FakeVPredModel()
        model.parameterization = "v"
        model.ztsnr = builtin_ztsnr
        model.alphas_cumprod = alphas_cumprod.clone()
        model.sd_checkpoint_info = types.SimpleNamespace(title="vpred.safetensors")
        model.forge_objects = types.SimpleNamespace(unet=unet.clone())
        model.forge_objects_original = types.SimpleNamespace(unet=unet)
        return model, alphas_cumprod

    # 5a. Standard v-pred: base ztsnr=False, hr_ztsnr=True
    m1, orig_ac1 = make_vpred_model(builtin_ztsnr=False)
    p1 = types.SimpleNamespace(sd_model=m1, ztsnr=False, hr_ztsnr=True, extra_generation_params={}, comments=[])
    orig_loaded = list(sd_models.model_data.loaded_sd_models)
    try:
        sd_models.model_data.loaded_sd_models = [m1]
        with sampling_link.generation(p1):
            base_tbl1 = sampling_link.a1111_table(m1)
            base_is_ztsnr1 = base_tbl1.sigma_max.item() > 1000.0
            base_anchor1 = getattr(base_tbl1, "ztsnr_anchor", None)
            with sampling_link.hr_generation(p1):
                hr_tbl1 = sampling_link.a1111_table(m1)
                hr_is_ztsnr1 = hr_tbl1.sigma_max.item() > 1000.0
                hr_anchor1 = getattr(hr_tbl1, "ztsnr_anchor", None)
                m1.forge_objects = types.SimpleNamespace(unet=m1.forge_objects_original.unet.clone())
                sampling_link.patch_unet(p1, hooks=False)
                hr_ms_max1 = m1.forge_objects.unet.get_model_object("model_sampling").sigmas[-1].item()
            after_hr_tbl1 = sampling_link.a1111_table(m1)
            after_hr_restored1 = torch.allclose(m1.alphas_cumprod, orig_ac1) and not hasattr(after_hr_tbl1, "ztsnr_anchor")
            after_hr_patch_removed1 = "model_sampling" not in m1.forge_objects.unet.object_patches
        post_gen_clean1 = (
            torch.allclose(m1.alphas_cumprod, orig_ac1)
            and id(p1) not in sampling_link._generations
            and id(m1) not in sampling_link._ztsnr_tables
            and id(p1) not in sampling_link._pristine_alphas
        )

        # 5b. Standard v-pred: base ztsnr=True, hr_ztsnr=False
        m2, orig_ac2 = make_vpred_model(builtin_ztsnr=False)
        p2 = types.SimpleNamespace(sd_model=m2, ztsnr=True, hr_ztsnr=False, extra_generation_params={}, comments=[])
        sd_models.model_data.loaded_sd_models = [m2]
        with sampling_link.generation(p2):
            base_tbl2 = sampling_link.a1111_table(m2)
            base_is_ztsnr2 = base_tbl2.sigma_max.item() > 1000.0 and hasattr(base_tbl2, "ztsnr_anchor")
            first_pass_ac2 = m2.alphas_cumprod.clone()
            with sampling_link.hr_generation(p2):
                hr_tbl2 = sampling_link.a1111_table(m2)
                hr_is_non_ztsnr2 = hr_tbl2.sigma_max.item() < 50.0 and not hasattr(hr_tbl2, "ztsnr_anchor")
                m2.forge_objects = types.SimpleNamespace(unet=m2.forge_objects_original.unet.clone())
                sampling_link.patch_unet(p2, hooks=False)
                hr_ms_max2 = m2.forge_objects.unet.get_model_object("model_sampling").sigmas[-1].item()
            after_hr_restored2 = torch.allclose(m2.alphas_cumprod, first_pass_ac2) and id(m2) in sampling_link._ztsnr_tables
        post_gen_clean2 = (
            torch.allclose(m2.alphas_cumprod, orig_ac2)
            and id(p2) not in sampling_link._generations
            and id(m2) not in sampling_link._ztsnr_tables
            and id(p2) not in sampling_link._pristine_alphas
        )

        # 5c. Builtin-ZTSNR v-pred: base ztsnr=True, hr_ztsnr=False AND base ztsnr=False, hr_ztsnr=True
        m3, orig_ac3 = make_vpred_model(builtin_ztsnr=True)
        p3 = types.SimpleNamespace(sd_model=m3, ztsnr=True, hr_ztsnr=False, extra_generation_params={}, comments=[])
        sd_models.model_data.loaded_sd_models = [m3]
        with sampling_link.generation(p3):
            with sampling_link.hr_generation(p3):
                hr_tbl3 = sampling_link.a1111_table(m3)
                m3.forge_objects = types.SimpleNamespace(unet=m3.forge_objects_original.unet.clone())
                sampling_link.patch_unet(p3, hooks=False)
                hr_ms3 = m3.forge_objects.unet.get_model_object("model_sampling")
                builtin_off_ok = (hr_tbl3.sigma_max.item() < 50.0 and not hasattr(hr_tbl3, "ztsnr_anchor") and hr_ms3.zsnr is False and hr_ms3.sigmas[-1].item() < 50.0)
        builtin_off_clean = torch.allclose(m3.alphas_cumprod, orig_ac3) and id(p3) not in sampling_link._generations

        m4, orig_ac4 = make_vpred_model(builtin_ztsnr=True)
        p4 = types.SimpleNamespace(sd_model=m4, ztsnr=False, hr_ztsnr=True, extra_generation_params={}, comments=[])
        sd_models.model_data.loaded_sd_models = [m4]
        with sampling_link.generation(p4):
            base_tbl4 = sampling_link.a1111_table(m4)
            with sampling_link.hr_generation(p4):
                hr_tbl4 = sampling_link.a1111_table(m4)
                m4.forge_objects = types.SimpleNamespace(unet=m4.forge_objects_original.unet.clone())
                sampling_link.patch_unet(p4, hooks=False)
                hr_ms4 = m4.forge_objects.unet.get_model_object("model_sampling")
                builtin_on_ok = (base_tbl4.sigma_max.item() < 50.0 and hr_tbl4.sigma_max.item() > 1000.0 and hasattr(hr_tbl4, "ztsnr_anchor") and hr_ms4.zsnr is True)
        builtin_on_clean = torch.allclose(m4.alphas_cumprod, orig_ac4) and id(p4) not in sampling_link._generations

        # 5d. Non-ztsnr discrete model with alphas_cumprod_modifier + hr_ztsnr=False
        m5, orig_ac5 = make_vpred_model(builtin_ztsnr=False)
        m5.parameterization = "eps"
        m5.forge_objects.unet.model_options["alphas_cumprod_modifiers"] = [lambda ac: ac * 0.5]
        m5.forge_objects_original.unet.model_options["alphas_cumprod_modifiers"] = [lambda ac: ac * 0.5]
        expected_ac5 = orig_ac5 * 0.5
        expected_sigmas5 = ((1.0 - expected_ac5) / expected_ac5) ** 0.5
        p5 = types.SimpleNamespace(sd_model=m5, ztsnr=False, hr_ztsnr=False, extra_generation_params={}, comments=[])
        sd_models.model_data.loaded_sd_models = [m5]
        with sampling_link.generation(p5):
            base_mod_ok = torch.allclose(m5.alphas_cumprod, expected_ac5)
            with sampling_link.hr_generation(p5):
                hr_ac_ok = torch.allclose(m5.alphas_cumprod, expected_ac5)
                m5.forge_objects = types.SimpleNamespace(unet=m5.forge_objects_original.unet.clone())
                sampling_link.patch_unet(p5, hooks=False)
                hr_ms5 = m5.forge_objects.unet.get_model_object("model_sampling")
                hr_sigmas_ok = torch.allclose(hr_ms5.sigmas.cpu(), expected_sigmas5)
            after_hr_mod_ok = (
                torch.allclose(m5.alphas_cumprod, expected_ac5)
                and "model_sampling" not in m5.forge_objects.unet.object_patches
            )
        mod_clean = (
            torch.allclose(m5.alphas_cumprod, orig_ac5)
            and id(p5) not in sampling_link._generations
            and id(p5) not in sampling_link._pristine_alphas
            and "model_sampling" not in m5.forge_objects.unet.object_patches
        )
    finally:
        sd_models.model_data.loaded_sd_models = orig_loaded

    checks["classic A1111 v-pred hr_ztsnr: False->True and True->False (standard & builtin ZTSNR) switch a1111_table + unet model_sampling and restore cleanly"] = (
        not base_is_ztsnr1
        and base_anchor1 is None
        and hr_is_ztsnr1
        and hr_anchor1 is not None
        and hr_ms_max1 > 1000.0
        and p1.extra_generation_params.get("Hires Zero Terminal SNR") is True
        and after_hr_restored1
        and after_hr_patch_removed1
        and post_gen_clean1
        and base_is_ztsnr2
        and hr_is_non_ztsnr2
        and hr_ms_max2 < 50.0
        and p2.extra_generation_params.get("Hires Zero Terminal SNR") is False
        and after_hr_restored2
        and post_gen_clean2
        and builtin_off_ok
        and builtin_off_clean
        and builtin_on_ok
        and builtin_on_clean
        and base_mod_ok
        and hr_ac_ok
        and hr_sigmas_ok
        and after_hr_mod_ok
        and mod_clean
    )


def _run_ui_api_xyz_prompt_checks(checks):
    import comfy.model_sampling
    import comfy.supported_models
    from modules import extensions, infotext_utils, modelloader, processing, scripts, sd_models, shared, txt2img, ui
    from modules.api import api, models
    from modules_forge import anima38b, families, family_controls

    # 6a. _hr_prompt_was_empty / _hr_negative_prompt_was_empty flags in setup_prompts()
    p_blank = processing.StableDiffusionProcessingTxt2Img(
        prompt="__cara__", negative_prompt="__neg__",
        enable_hr=True, hr_prompt="", hr_negative_prompt="",
    )
    p_blank.setup_prompts()

    p_same = processing.StableDiffusionProcessingTxt2Img(
        prompt="__cara__", negative_prompt="__neg__",
        enable_hr=True, hr_prompt="__cara__", hr_negative_prompt="__neg__",
    )
    p_same.setup_prompts()

    p_no_hr = processing.StableDiffusionProcessingTxt2Img(
        prompt="__cara__", negative_prompt="__neg__",
        enable_hr=False, hr_prompt="", hr_negative_prompt="",
    )
    p_no_hr.setup_prompts()

    checks["StableDiffusionProcessingTxt2Img.setup_prompts records _hr_prompt_was_empty and _hr_negative_prompt_was_empty before fallback"] = (
        p_blank._hr_prompt_was_empty is True
        and p_blank._hr_negative_prompt_was_empty is True
        and p_blank.hr_prompt == "__cara__"
        and p_blank.hr_negative_prompt == "__neg__"
        and p_same._hr_prompt_was_empty is False
        and p_same._hr_negative_prompt_was_empty is False
        and p_no_hr._hr_prompt_was_empty is False
        and p_no_hr._hr_negative_prompt_was_empty is False
    )

    # 6b. txt2img_create_processing normalization
    sd_models.model_data.was_loaded_at_least_once = True
    sd_models.model_data.sd_model = None
    req = types.SimpleNamespace(username="tester")
    p_norm_default = txt2img.txt2img_create_processing(
        "t1", req, "a cat", "", [], 1, 1, 7.0, 512, 512, True, 0.5, 2.0, "Latent",
        0, 0, 0, "Use same checkpoint", "Use same sampler", "Use same scheduler",
        "", "", 0.0, 0.0, "Use same", "Use same", [],
    )
    p_norm_set = txt2img.txt2img_create_processing(
        "t2", req, "a cat", "", [], 1, 1, 7.0, 512, 512, True, 0.5, 2.0, "Latent",
        0, 0, 0, "Use same checkpoint", "Use same sampler", "Use same scheduler",
        "", "", 0.0, 4.25, "Disabled", "Enabled", [],
    )
    checks["txt2img_create_processing normalizes hr_shift, hr_mu_by_resolution, hr_ztsnr cleanly"] = (
        p_norm_default.hr_shift is None
        and p_norm_default.hr_mu_by_resolution is None
        and p_norm_default.hr_ztsnr is None
        and p_norm_set.hr_shift == 4.25
        and p_norm_set.hr_mu_by_resolution is False
        and p_norm_set.hr_ztsnr is True
    )

    # 6c. Real ui.create_ui() + family_controls refresh, variant.change, PasteField, API apply_infotext
    extensions.list_extensions()
    modelloader.load_upscalers()
    scripts.load_scripts()
    sd_models.model_data.was_loaded_at_least_once = True
    sd_models.model_data.sd_model = None

    with contextlib.redirect_stdout(io.StringIO()):
        demo = ui.create_ui()

    cfg = demo.get_config_file()
    comp_ids = {c["id"] for c in cfg["components"]}
    missing = [cid for d in cfg["dependencies"] for cid in d.get("inputs", []) + d.get("outputs", []) if cid not in comp_ids]

    txt_tab = family_controls.tabs["txt2img"]
    txt_c = txt_tab.controls

    def parents(component):
        while component is not None:
            yield getattr(component, 'elem_id', None)
            component = getattr(component, 'parent', None)

    def in_cfg_row(name, tab):
        controls = tab.controls
        for comp in (tab.cfg, controls.shift, controls.mu_by_resolution, controls.ztsnr):
            if f"{name}_cfg_row" not in parents(comp):
                return False
            if sum(x["props"].get("elem_id") == comp.elem_id for x in cfg["components"]) != 1:
                return False
        return controls.names[:4] == ['variant', 'shift', 'mu_by_resolution', 'ztsnr']

    checks["Each tab renders one set of guidance inputs next to CFG in the original Family argument order"] = (
        all(in_cfg_row(name, tab) for name, tab in family_controls.tabs.items())
        and all("txt2img_hires_fix_row_cfg" in parents(comp) for comp in
                (txt_tab.hr_shift, txt_tab.hr_mu_by_resolution, txt_tab.hr_ztsnr))
    )
    watched_vals = lambda ov=None: [(ov or {}).get(comp, getattr(comp, "value", None)) for comp in family_controls.watched]

    by_name = {c.__name__: c for c in comfy.supported_models.models}

    def make_stub(cls_name, title, filename, sampling):
        fam = families.describe(by_name[cls_name])
        unet = types.SimpleNamespace(
            get_model_object=lambda k: sampling if k == "model_sampling" else None,
            model=types.SimpleNamespace(diffusion_model=types.SimpleNamespace()),
        )
        info = types.SimpleNamespace(title=title, name_for_extra=cls_name, filename=filename, family=fam)
        return types.SimpleNamespace(
            family=fam,
            sd_checkpoint_info=info,
            forge_objects=types.SimpleNamespace(unet=unet),
            forge_objects_original=types.SimpleNamespace(unet=unet),
        )

    flow_ms = comfy.model_sampling.ModelSamplingDiscreteFlow()
    flow_ms.set_parameters(shift=3.0, multiplier=1.0)
    anima_stub = make_stub("Anima", "anima.safetensors [1]", "/m/anima.safetensors", flow_ms)

    flux_ms = comfy.model_sampling.ModelSamplingFlux()
    krea2_stub = make_stub("Krea2", "krea2_raw.safetensors [2]", "/m/krea2_raw.safetensors", flux_ms)

    vpred_stub = types.SimpleNamespace(
        family=None,
        ztsnr=True,
        sampling_info={"prediction": "v", "ztsnr": True},
        sd_checkpoint_info=types.SimpleNamespace(title="noobai_vpred.safetensors [3]", filename="/m/noobai_vpred.safetensors"),
    )
    sdxl_stub = types.SimpleNamespace(
        family=None,
        sampling_info={"prediction": "eps", "ztsnr": False},
        sd_checkpoint_info=types.SimpleNamespace(title="sdxl_eps.safetensors [4]", filename="/m/sdxl_eps.safetensors"),
    )

    try:
        with mock.patch.object(anima38b, "find_adapters", return_value={}):
            sd_models.model_data.sd_model = anima_stub
            out_anima = family_controls.refresh(None, *watched_vals())
            st_anima = family_controls.refresh_ui(None, *watched_vals())[family_controls.memo.state]

            # Same checkpoint, load_mode changed -> fresh=False, value NOT reset!
            with mock.patch.dict(shared.opts.data, {"sd_checkpoint_load_mode": "Lazy"}):
                out_anima_same = family_controls.refresh(st_anima, *watched_vals())

            # Krea2 Raw
            sd_models.model_data.sd_model = krea2_stub
            out_krea = family_controls.refresh(st_anima, *watched_vals())
            st_krea = family_controls.refresh_ui(st_anima, *watched_vals())[family_controls.memo.state]

            # Variant change on Krea2: raw -> turbo -> raw
            var_raw_upd = family_controls.mu_and_hr_visible("raw", include_row=True)
            var_turbo_upd = family_controls.mu_and_hr_visible("turbo", include_row=True)
            dirty_krea = family_controls._collect_dirty_ids(st_krea["snap"])

            # Classic v-pred
            sd_models.model_data.sd_model = vpred_stub
            out_vpred = family_controls.refresh(st_krea, *watched_vals())
            st_vpred = family_controls.refresh_ui(st_krea, *watched_vals())[family_controls.memo.state]

            # Classic SDXL eps
            sd_models.model_data.sd_model = sdxl_stub
            out_sdxl = family_controls.refresh(st_vpred, *watched_vals())
    finally:
        sd_models.model_data.sd_model = None

    checks["family_controls.refresh toggles Hires family controls accurately for Anima, Krea2 Raw, classic v-pred, classic SDXL eps, and preserves edits across load_mode switches"] = (
        missing == []
        and txt_tab.hr_family_row is not None
        and txt_tab.hr_shift.do_not_save_to_config is True
        and txt_tab.hr_mu_by_resolution.do_not_save_to_config is True
        and txt_tab.hr_ztsnr.do_not_save_to_config is True
        # Anima
        and out_anima[txt_tab.hr_family_row].get("visible") is True
        and out_anima[txt_tab.hr_shift].get("visible") is True
        and out_anima[txt_tab.hr_shift].get("label") == "Hires Shift (flow) (0 = same)"
        and out_anima[txt_tab.hr_shift].get("value") == 0.0
        and out_anima[txt_tab.hr_mu_by_resolution].get("visible") is False
        and out_anima[txt_tab.hr_ztsnr].get("visible") is False
        # Same checkpoint load_mode switch preserves user values
        and "value" not in out_anima_same[txt_tab.hr_shift]
        and "value" not in out_anima_same[txt_tab.hr_mu_by_resolution]
        and "value" not in out_anima_same[txt_tab.hr_ztsnr]
        # Krea2 Raw
        and out_krea[txt_tab.hr_family_row].get("visible") is True
        and out_krea[txt_tab.hr_shift].get("visible") is True
        and out_krea[txt_tab.hr_shift].get("label") == "Hires Mu (flux) (0 = same)"
        and out_krea[txt_tab.hr_shift].get("value") == 0.0
        and out_krea[txt_tab.hr_mu_by_resolution].get("visible") is True
        and out_krea[txt_tab.hr_mu_by_resolution].get("value") == "Use same"
        and out_krea[txt_tab.hr_ztsnr].get("visible") is False
        # Variant change on Krea2
        and var_raw_upd[0].get("visible") is True
        and var_raw_upd[1].get("visible") is True
        and var_raw_upd[2].get("visible") is True
        and var_turbo_upd[0].get("visible") is False
        and var_turbo_upd[1].get("visible") is False
        and var_turbo_upd[2].get("visible") is True
        and txt_tab.hr_mu_by_resolution._id in dirty_krea
        and txt_tab.hr_family_row._id in dirty_krea
        # Classic v-pred
        and out_vpred[txt_tab.hr_family_row].get("visible") is True
        and out_vpred[txt_tab.hr_shift].get("visible") is False
        and out_vpred[txt_tab.hr_mu_by_resolution].get("visible") is False
        and out_vpred[txt_tab.hr_ztsnr].get("visible") is True
        and out_vpred[txt_tab.hr_ztsnr].get("value") == "Use same"
        # Classic SDXL eps
        and out_sdxl[txt_tab.hr_family_row].get("visible") is False
        and out_sdxl[txt_tab.hr_shift].get("visible") is False
        and out_sdxl[txt_tab.hr_mu_by_resolution].get("visible") is False
        and out_sdxl[txt_tab.hr_ztsnr].get("visible") is False
    )

    # 6d. PasteField + API apply_infotext round-trip
    txt_fields = {f.component: f for f in infotext_utils.paste_fields["txt2img"]["fields"]}
    f_hr_shift = txt_fields[txt_tab.hr_shift]
    f_hr_mu = txt_fields[txt_tab.hr_mu_by_resolution]
    f_hr_ztsnr = txt_fields[txt_tab.hr_ztsnr]

    info_shift = "a cat\nSteps: 20, Sampler: Euler, CFG scale: 7, Seed: 1, Size: 512x512, Hires Shift: 6.5, Hires Mu by resolution: True, Hires Zero Terminal SNR: False"
    info_mu = "a cat\nSteps: 20, Sampler: Euler, CFG scale: 7, Seed: 1, Size: 512x512, Hires Shift: 1.35, Hires Mu by resolution: False, Hires Zero Terminal SNR: True"
    info_auto_mu = "a cat\nSteps: 20, Sampler: Euler, CFG scale: 7, Seed: 1, Size: 512x512, Hires Mu: 1.4479166666666667"
    info_bare = "a cat\nSteps: 20, Sampler: Euler, CFG scale: 7, Seed: 1, Size: 512x512"

    p_params_shift = infotext_utils.parse_generation_parameters(info_shift)
    p_params_mu = infotext_utils.parse_generation_parameters(info_mu)
    p_params_auto_mu = infotext_utils.parse_generation_parameters(info_auto_mu)
    p_params_bare = infotext_utils.parse_generation_parameters(info_bare)

    req_shift = models.StableDiffusionTxt2ImgProcessingAPI(infotext=info_shift)
    api.Api.apply_infotext(None, req_shift, "txt2img")

    req_mu = models.StableDiffusionTxt2ImgProcessingAPI(infotext=info_mu)
    api.Api.apply_infotext(None, req_mu, "txt2img")

    req_auto_mu = models.StableDiffusionTxt2ImgProcessingAPI(infotext=info_auto_mu)
    api.Api.apply_infotext(None, req_auto_mu, "txt2img")

    req_bare = models.StableDiffusionTxt2ImgProcessingAPI(infotext=info_bare)
    api.Api.apply_infotext(None, req_bare, "txt2img")

    req_override = models.StableDiffusionTxt2ImgProcessingAPI(
        infotext=info_shift, hr_shift=2.25, hr_mu_by_resolution=False, hr_ztsnr=True,
    )
    api.Api.apply_infotext(None, req_override, "txt2img")

    read_pf = lambda f, d: f.function(d) if f.function else d.get(f.label)
    checks["PasteField and API apply_infotext round-trip Hires Shift, Hires Mu by resolution, Hires Zero Terminal SNR while auto Hires Mu leaves hr_shift=None"] = (
        f_hr_shift.api == "hr_shift"
        and f_hr_shift.label == "Hires Shift"
        and f_hr_shift.function is None
        and f_hr_mu.api is None
        and f_hr_ztsnr.api is None
        and read_pf(f_hr_shift, p_params_shift) == "6.5"
        and read_pf(f_hr_shift, p_params_mu) == "1.35"
        and read_pf(f_hr_shift, p_params_auto_mu) is None
        and read_pf(f_hr_shift, p_params_bare) is None
        and read_pf(f_hr_mu, p_params_shift) == "Enabled"
        and read_pf(f_hr_mu, p_params_mu) == "Disabled"
        and read_pf(f_hr_mu, p_params_bare) is None
        and read_pf(f_hr_ztsnr, p_params_shift) == "Disabled"
        and read_pf(f_hr_ztsnr, p_params_mu) == "Enabled"
        and read_pf(f_hr_ztsnr, p_params_bare) is None
        and (req_shift.hr_shift, req_shift.hr_mu_by_resolution, req_shift.hr_ztsnr) == (6.5, True, False)
        and (req_mu.hr_shift, req_mu.hr_mu_by_resolution, req_mu.hr_ztsnr) == (1.35, False, True)
        and (req_auto_mu.hr_shift, req_auto_mu.hr_mu_by_resolution, req_auto_mu.hr_ztsnr) == (None, None, None)
        and (req_bare.hr_shift, req_bare.hr_mu_by_resolution, req_bare.hr_ztsnr) == (None, None, None)
        and (req_override.hr_shift, req_override.hr_mu_by_resolution, req_override.hr_ztsnr) == (2.25, False, True)
    )

    # 6d-bis. Real FastAPI TestClient POST /sdapi/v1/txt2img with infotext + enable_hr on Krea2 & Anima
    # Verifies UI sentinel strings ("Use same sampler"/"Use same scheduler"/"Use same checkpoint") never leak to native_pipeline.check().
    import threading
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from modules_forge import feature_gate, main_thread, native_pipeline

    app_hr = FastAPI()
    api.Api(app_hr, threading.Lock())

    class _StopBeforeEncode(Exception):
        pass

    def _stop_encode(*_a, **_kw):
        raise _StopBeforeEncode()

    hr_probe_records = []

    def _visit_hr_p(p):
        rec = {
            "family": p.sd_model.family.name,
            "enable_hr": p.enable_hr,
            "hr_sampler_name": p.hr_sampler_name,
            "hr_scheduler": p.hr_scheduler,
            "hr_checkpoint_name": p.hr_checkpoint_name,
            "hr_shift": p.hr_shift,
        }
        with mock.patch.object(feature_gate, "check_video", _stop_encode):
            try:
                native_pipeline.generate(p)
                rec["result"] = "unexpected_return"
            except _StopBeforeEncode:
                rec["result"] = "ok"
            except ValueError as exc:
                rec["result"] = str(exc)
        hr_probe_records.append(rec)
        return types.SimpleNamespace(images=[], js=lambda: "{}")

    hr_infotext = (
        "a cat\nNegative prompt: blur\n"
        "Steps: 8, Sampler: Euler, Schedule type: Simple, CFG scale: 4, Seed: 7, Size: 512x512, "
        "Hires upscale: 1.5, Hires upscaler: Latent, Hires Mu: 0.7166666666666667"
    )
    hr_infotext_explicit = (
        "a cat\nNegative prompt: blur\n"
        "Steps: 8, Sampler: Euler, Schedule type: Simple, CFG scale: 4, Seed: 7, Size: 512x512, "
        "Hires upscale: 1.5, Hires upscaler: Latent, Hires sampler: Heun, Hires schedule type: Karras"
    )
    hr_cases = (
        ("omitted", {"infotext": hr_infotext}),
        ("only_sampler_null", {"infotext": hr_infotext, "hr_sampler_name": None}),
        ("only_scheduler_null", {"infotext": hr_infotext, "hr_scheduler": None}),
        ("both_null", {"infotext": hr_infotext, "hr_sampler_name": None, "hr_scheduler": None}),
        ("direct_sentinels", {"infotext": None, "hr_sampler_name": "Use same sampler", "hr_scheduler": "Use same scheduler", "hr_checkpoint_name": "Use same checkpoint"}),
        ("explicit_req", {"infotext": hr_infotext, "hr_sampler_name": "Heun", "hr_scheduler": "Karras"}),
        ("explicit_infotext", {"infotext": hr_infotext_explicit}),
        ("invalid_explicit", {"infotext": hr_infotext, "hr_sampler_name": "DefinitelyInvalidSampler"}),
        ("disabled", {"infotext": hr_infotext, "enable_hr": False}),
    )
    hr_api_ok = True
    try:
        with TestClient(app_hr) as client_hr, mock.patch.object(api, "process_images", _visit_hr_p), \
                mock.patch.object(main_thread, "run_and_wait_result", lambda fn, *a, **kw: fn(*a, **kw)):
            for fam_name in ("Krea2", "Anima"):
                fam_obj = families.describe(next(c for c in comfy.supported_models.models if c.__name__ == fam_name))
                sd_models.model_data.sd_model = types.SimpleNamespace(
                    family=fam_obj,
                    sd_checkpoint_info=types.SimpleNamespace(filename="/m/synth.safetensors", title="synth.safetensors"),
                )
                for case_name, overrides in hr_cases:
                    payload = {
                        "enable_hr": True,
                        "hr_scale": 2.0,
                        "sampler_name": "Euler",
                        "scheduler": "Simple",
                        "save_images": False,
                        "send_images": False,
                        **overrides,
                    }
                    resp = client_hr.post("/sdapi/v1/txt2img", json=payload)
                    if resp.status_code != 200 or not hr_probe_records:
                        hr_api_ok = False
                        continue
                    rec = hr_probe_records[-1]
                    params_out = resp.json().get("parameters") or {}
                    if case_name == "invalid_explicit":
                        if "DefinitelyInvalidSampler" not in rec["result"]:
                            hr_api_ok = False
                    elif case_name in ("explicit_req", "explicit_infotext"):
                        if rec["result"] != "ok" or (rec["hr_sampler_name"], rec["hr_scheduler"]) != ("Heun", "Karras"):
                            hr_api_ok = False
                    else:
                        if (
                            rec["result"] != "ok"
                            or rec["hr_sampler_name"] is not None
                            or rec["hr_scheduler"] is not None
                            or rec["hr_checkpoint_name"] is not None
                            or rec["hr_shift"] is not None
                        ):
                            hr_api_ok = False
                        if case_name in ("omitted", "only_sampler_null", "only_scheduler_null", "both_null"):
                            if params_out.get("hr_sampler_name") == "Use same sampler" or params_out.get("hr_scheduler") == "Use same scheduler":
                                hr_api_ok = False
    finally:
        sd_models.model_data.sd_model = None

    checks["POST /sdapi/v1/txt2img normalizes UI Hires sentinels on infotext and direct calls while preserving explicit overrides and rejecting invalid samplers"] = (
        hr_api_ok and len(hr_probe_records) == 2 * len(hr_cases)
    )

    with TestClient(app_hr) as client, mock.patch.object(api, "process_images", _visit_hr_p), \
            mock.patch.object(main_thread, "run_and_wait_result", lambda fn, *a, **kw: fn(*a, **kw)):
        sd_models.model_data.sd_model = anima_stub
        try:
            schedulers = client.get("/sdapi/v1/schedulers").json()
            result = client.post("/sdapi/v1/txt2img", json={
                "sampler_name": "Euler", "scheduler": "Flux2", "enable_hr": True,
                "hr_scheduler": "Flux2", "save_images": False, "send_images": False,
            })
            checks["Flux2 is listed by the native API and accepted in both txt2img passes"] = (
                any(s["name"] == "flux2" and s["label"] == "Flux2" for s in schedulers)
                and result.status_code == 200 and result.json()["parameters"]["scheduler"] == "Flux2"
                and hr_probe_records[-1]["hr_scheduler"] == "Flux2" and hr_probe_records[-1]["result"] == "ok"
            )
        finally:
            sd_models.model_data.sd_model = None

    # 6e. XYZ grid axes
    xyz_mod = load_module("xyz_grid_hr_tested", "scripts", "xyz_grid.py")
    axis_labels = [ax.label for ax in xyz_mod.axis_options]
    axes = {ax.label: ax for ax in xyz_mod.axis_options}
    p_xyz = types.SimpleNamespace(hr_shift=None, hr_mu_by_resolution=None, hr_ztsnr=None)
    axes["Hires Shift"].apply(p_xyz, 5.5, [5.5])
    axes["Hires Mu by resolution"].apply(p_xyz, "False", ["False", "True"])
    axes["Hires Zero Terminal SNR"].apply(p_xyz, "True", ["False", "True"])
    checks["xyz_grid defines txt2img axes for Hires Shift, Hires Mu by resolution, and Hires Zero Terminal SNR"] = (
        isinstance(axes["Hires Shift"], xyz_mod.AxisOptionTxt2Img)
        and isinstance(axes["Hires Mu by resolution"], xyz_mod.AxisOptionTxt2Img)
        and isinstance(axes["Hires Zero Terminal SNR"], xyz_mod.AxisOptionTxt2Img)
        and axes["Hires Mu by resolution"].choices() == ["False", "True"]
        and axes["Hires Zero Terminal SNR"].choices() == ["False", "True"]
        and axis_labels.index("Text Encoder") < axis_labels.index("UNet dtype") < axis_labels.index("Attention kernel") < axis_labels.index("Hires Shift") < axis_labels.index("Hires Mu by resolution") < axis_labels.index("Hires Zero Terminal SNR")
        and p_xyz.hr_shift == 5.5
        and p_xyz.hr_mu_by_resolution is False
        and p_xyz.hr_ztsnr is True
    )


def run_checks():
    checks = {}
    _run_native_checks(checks)
    _run_classic_checks(checks)
    _run_ui_api_xyz_prompt_checks(checks)
    return checks


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [
            os.path.join(ROOT, "launch.py"),
            "--always-cpu",
            "--skip-prepare-environment",
            "--data-dir",
            data,
            "--no-download-sd-model",
            "--disable-extra-extensions",
        ]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_checks()

    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_hires_family_controls():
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
