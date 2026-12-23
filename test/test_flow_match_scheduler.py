"""FlowMatch parity with Neo, dispatch and isolation on real CPU predictors."""

from contextlib import nullcontext
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import os
import sys
import tempfile

import torch


def run():
    from comfy.model_base import ModelType, model_sampling
    from k_diff.k_diffusion.sampling import sample_euler
    from modules import sd_models, sd_samplers, sd_samplers_kdiffusion, sd_samplers_timesteps, sd_schedulers, shared
    from modules_forge import forge_alter_samplers, native_pipeline, sampling_host, sampling_link

    def predictor(kind, shift=3):
        return model_sampling(SimpleNamespace(sampling_settings={"shift": shift}), kind)

    entry = sd_schedulers.schedulers_map["flow_match"]
    assert entry is sd_schedulers.schedulers_map["FlowMatch"]
    assert entry is sd_schedulers.schedulers_map["FlowMatchEulerDiscrete"]
    assert native_pipeline.scheduler_name("FlowMatchEulerDiscrete") == "flow_match"
    assert "FlowMatch" in native_pipeline.schedulers()
    assert "FlowMatch" in native_pipeline.schedulers(SimpleNamespace(cls="Flux2"))
    assert "FlowMatch" not in native_pipeline.schedulers(SimpleNamespace(cls="StableAudio"))
    assert "FlowMatch" not in native_pipeline.schedulers(SimpleNamespace(cls="MiniMaxH3"))
    assert "FlowMatch" not in native_pipeline.schedulers(SimpleNamespace(model_type="EPS"))
    assert "FlowMatch" not in native_pipeline.schedulers(SimpleNamespace(model_type="FLOW", flow_match=False))
    assert sd_samplers.get_scheduler_from_infotext(
        {"Sampler": "Euler", "Schedule type": "FlowMatchEulerDiscrete"}
    ) == "FlowMatch"
    assert sd_samplers.get_hr_scheduler_from_infotext(
        {"Sampler": "Euler", "Schedule type": "Simple", "Hires schedule type": "FlowMatchEulerDiscrete"}
    ) == "FlowMatch"

    flags = sd_schedulers.FLOW_MATCH_FLAGS
    empty = dict.fromkeys(flags, False)
    base = [1, 0.9003591, 0.7511211, 0.5029851, 0.008928572, 0]
    beta = [1, 0.8258882, 0.5044643, 0.1830404, 0.008928572, 0]
    karras = [1, 0.4003215, 0.1395991, 0.04037271, 0.008928572, 0]
    exponential = [1, 0.3073941, 0.0944911, 0.02904601, 0.008928572, 0]
    neutral = [1, 0.75025, 0.5005, 0.25075, 0.001, 0]
    flow = predictor(ModelType.FLOW)
    original_table = flow.sigmas.clone()
    with patch.dict(shared.opts.data, empty):
        for flag, values in zip((None, *flags), (base, beta, karras, exponential, neutral)):
            with patch.dict(shared.opts.data, {flag: True} if flag else {}):
                actual = entry.function(5, flow)
                torch.testing.assert_close(actual, torch.tensor(values), rtol=1e-6, atol=1e-7)
        for kind, n, curve, dynamic in product((ModelType.FLOW, ModelType.FLUX), (1, 2, 20, 200), (None, *flags[:-1]), (False, True)):
            with patch.dict(shared.opts.data, {**({curve: True} if curve else {}), flags[-1]: dynamic}):
                actual = entry.function(n, predictor(kind, 1.15 if kind == ModelType.FLUX else 3.0))
                assert actual.shape == (n + 1,) and actual.dtype == torch.float32
                assert actual[0] == 1 and actual[-1] == 0
                assert torch.isfinite(actual).all() and (actual[:-1] > actual[1:]).all()
        flux = predictor(ModelType.FLUX, 1.15)
        flux_table = flux.sigmas.clone()
        assert torch.equal(entry.function(20, flux), entry.function(20, predictor(ModelType.FLOW, 1.15)))
        assert flux.shift == 1.15 and torch.equal(flux.sigmas, flux_table)
        assert flow.shift == 3 and torch.equal(flow.sigmas, original_table)
        x = torch.ones((1, 4, 2, 2))
        assert torch.equal(sample_euler(lambda x, sigma: x, x, entry.function(5, flow), disable=True), x)
    print("PASS FlowMatch registry, Neo reference grids, raw Flux mu, and CPU Euler")

    resolver = sd_schedulers.resolve_flow_match_options
    with patch.dict(shared.opts.data, {**empty, "use_karras_sigmas": True, "use_dynamic_shifting": True}):
        assert resolver()["use_karras_sigmas"]
        assert resolver(SimpleNamespace(use_karras_sigmas=None))["use_karras_sigmas"]
        request = SimpleNamespace(use_beta_sigmas=True, hr_use_exponential_sigmas=True, hr_use_dynamic_shifting=False)
        assert resolver(request) == {**empty, "use_beta_sigmas": True, "use_dynamic_shifting": True}
        assert resolver(request, hires=True) == {**empty, "use_exponential_sigmas": True}
        request.hr_use_exponential_sigmas = None
        assert resolver(request, hires=True) == {**empty, "use_beta_sigmas": True}
        request.hr_use_beta_sigmas = False
        assert resolver(request, hires=True) == {**empty, "use_karras_sigmas": True}

    def rejects(message, fn, *args, **kwargs):
        try:
            fn(*args, **kwargs)
        except ValueError as exc:
            assert message in str(exc), str(exc)
        else:
            raise AssertionError(f"Expected error containing {message!r}")

    with patch.dict(shared.opts.data, empty):
        for value in (0, -2, 1.5, True):
            rejects("positive integer", entry.function, value, flow)
        for shift in (0.01, 0.54, 1.18, 1.32):
            for key in flags[:3]:
                with patch.dict(shared.opts.data, {key: True}):
                    grid = entry.function(20, predictor(ModelType.FLOW, shift))
                    assert grid[0] == 1 and grid[-1] == 0 and (grid[:-1] > grid[1:]).all()
        for shift in (0, -1, float("nan"), float("inf")):
            bad = predictor(ModelType.FLOW, 1.0)
            bad.shift = shift
            rejects("finite positive", entry.function, 2, bad)
        bad.shift = 1e12
        rejects("strictly descending", entry.function, 5, bad)
        for kind in (ModelType.EPS, ModelType.FLOW_AV, ModelType.FLOW_NOISY_LATENT):
            rejects("standard discrete Flow or Flux", entry.function, 5, predictor(kind))
        rejects("requires a boolean", resolver, SimpleNamespace(use_beta_sigmas="false"))
        rejects("allows only one", resolver, SimpleNamespace(use_beta_sigmas=True, use_exponential_sigmas=True))
        rejects("allows only one", resolver, SimpleNamespace(hr_use_karras_sigmas=True, hr_use_exponential_sigmas=True), hires=True)
        rejects("sampler that uses sigma schedules", sd_samplers_timesteps.CompVisSampler.get_timesteps,
                None, SimpleNamespace(scheduler="FlowMatch"), 5)
        with patch.dict(shared.opts.data, {"use_karras_sigmas": True, "use_exponential_sigmas": True}):
            rejects("allows only one", resolver)
    print("PASS boolean, compatibility and sigma validation")

    unet = SimpleNamespace(get_model_object=lambda _: flow, load_device="cpu")
    refiner = SimpleNamespace(get_model_object=lambda _: predictor(ModelType.FLOW, 7), load_device="cpu")
    model = SimpleNamespace(forge_objects=SimpleNamespace(unet=unet))
    sampler = SimpleNamespace(config=SimpleNamespace(options={}), unet=unet, model=model, scheduler_name="FlowMatch",
                              model_wrap=SimpleNamespace(inner_model=model, sigmas=flow.sigmas))
    p = SimpleNamespace(is_hr_pass=False, scheduler="FlowMatch", hr_scheduler=None, extra_generation_params={},
                        sampler_noise_scheduler_override=None, use_beta_sigmas=True, hr_use_exponential_sigmas=True)

    from modules_forge import flow_match
    assert tuple(flow_match.FLAGS) == tuple(flags)
    for name in ("DPM fast", "DPM adaptive", "DDIM", "PLMS", "UniPC", "Restart"):
        rejects("FlowMatch", flow_match.validate_sampler, name, 20)
    flow_match.validate_sampler("Restart", 19)
    flow_match.validate_sampler("Euler", 20)
    values = flow_match.exclusive({"use_karras_sigmas": True, "use_dynamic_shifting": True})
    assert values == {**empty, "use_karras_sigmas": True, "use_dynamic_shifting": True}
    parsed = SimpleNamespace(override_settings={}, hr_use_dynamic_shifting=None)
    fields = {"FlowMatch curve": "Beta", "FlowMatch mode": "Static",
              "Hires FlowMatch curve": "Karras", "Hires FlowMatch mode": "Neutral (mu = 0)"}
    flow_match.read_infotext(parsed, fields, {})
    assert resolver(parsed) == {**empty, "use_beta_sigmas": True}
    assert resolver(parsed, hires=True) == values
    parsed.use_exponential_sigmas = True
    parsed.use_beta_sigmas = False
    flow_match.read_infotext(parsed, fields, {"use_exponential_sigmas": True})
    assert resolver(parsed) == {**empty, "use_exponential_sigmas": True}
    flow_match.apply_selection(parsed, "", "Base", "Static")
    assert resolver(parsed) == empty
    with patch.dict(shared.opts.data, {**empty, "always_discard_next_to_last_sigma": False}):
        with patch.object(flow_match, "record_flow_match_options", wraps=flow_match.record_flow_match_options) as record:
            torch.testing.assert_close(sampling_link.pass_sigmas(unet, "flow_match", 5, 1, "euler", p=p), torch.tensor(beta))
            record.assert_called_once_with(p, {**empty, "use_beta_sigmas": True}, hires=False)
            assert p.extra_generation_params["FlowMatch curve"] == "Beta"
            assert p.extra_generation_params["FlowMatch mode"] == "Static"
            torch.testing.assert_close(sampling_link.pass_sigmas(unet, "flow_match", 5, 1, "euler", p=p, hires=True), torch.tensor(exponential))
            record.assert_called_with(p, {**empty, "use_exponential_sigmas": True}, hires=True)
            with patch.dict(shared.opts.data, {"use_beta_sigmas": True, "img2img_fix_steps": False}):
                sliced_base = entry.function(5, flow)
                actual = sampling_link.pass_sigmas(unet, "flow_match", 5, 0.5, "euler", p=p)
                assert torch.equal(actual, sliced_base[2:])
                full = entry.function(10, flow)
                with patch.dict(shared.opts.data, {"img2img_fix_steps": True}):
                    actual_fix = sampling_link.pass_sigmas(unet, "flow_match", 5, 0.5, "euler", p=p)
                assert torch.equal(actual_fix, full[-6:])
                actual_hr = sampling_link.pass_sigmas(unet, "flow_match", 5, 0.5, "euler", p=p, hires=True)
                with patch.dict(shared.opts.data, {"use_beta_sigmas": False, "use_exponential_sigmas": True}):
                    full_hr = entry.function(10, flow)
                assert torch.equal(actual_hr, full_hr[-6:])
                full = entry.function(6, flow)
                actual = sampling_link.pass_sigmas(unet, "flow_match", 5, 1, "uni_pc", p=p)
                assert torch.equal(actual, torch.cat([full[:-2], full[-1:]]))
                actual = sampling_link.pass_sigmas(refiner, "flow_match", 5, 1, "euler", p=p)
                assert torch.equal(actual, entry.function(5, refiner.get_model_object("model_sampling")))
                assert not torch.equal(actual, entry.function(5, flow))

            for cls in (sd_samplers_kdiffusion.KDiffusionSampler, forge_alter_samplers.AlterSampler):
                p.is_hr_pass = False
                torch.testing.assert_close(cls.get_sigmas(sampler, p, 5), torch.tensor(beta))
                p.is_hr_pass = True
                torch.testing.assert_close(cls.get_sigmas(sampler, p, 5), torch.tensor(exponential))
                sampler.config.options["discard_next_to_last_sigma"] = True
                with patch.dict(shared.opts.data, {"use_exponential_sigmas": True}):
                    full = entry.function(6, flow)
                assert torch.equal(cls.get_sigmas(sampler, p, 5), torch.cat([full[:-2], full[-1:]]))
                sampler.config.options.clear()
                p.is_hr_pass = False
                p.sampler_noise_scheduler_override = lambda n: torch.linspace(1, 0, n + 1)
                record.reset_mock()
                assert torch.equal(cls.get_sigmas(sampler, p, 5), torch.linspace(1, 0, 6))
                record.assert_not_called()
                p.sampler_noise_scheduler_override = None

            override = torch.tensor([1., 0.2, 0.])
            p.sampler_noise_scheduler_override = lambda n: override
            record.reset_mock()
            assert sampling_link.pass_sigmas(unet, "flow_match", 2, 1, "euler", p=p) is override
            record.assert_not_called()
            p.sampler_noise_scheduler_override = None

            # A family recipe supplies the sigma grid before the scheduler.
            plan = SimpleNamespace(stages=None, latent={})
            with patch.object(native_pipeline, "active", return_value=[("manual_sigmas", lambda steps: override, {})]), \
                 patch.object(native_pipeline, "recipe_infotext", return_value={}):
                assert native_pipeline.sample_sigmas(p, plan, unet, None, 2, "euler", "flow_match") is override
            record.assert_not_called()

            # Unrelated choices never read or validate these flags.
            normal = sampling_link.pass_sigmas(unet, "normal", 5, 1, "euler", p=p)
            p.use_beta_sigmas = "invalid"
            assert torch.equal(normal, sampling_link.pass_sigmas(unet, "normal", 5, 1, "euler", p=p))
            record.assert_not_called()

            # An Alter sampler reused by the refiner still carries the base scheduler.
            # Inspect the stages emitted by the real split without invoking a denoiser.
            p.use_beta_sigmas = True
            p.scheduler, p.refiner_scheduler = "Simple", "FlowMatch"
            p.refiner_switch_at, p.cfg_scale, p.seeds = 0.4, 5.0, [9]
            alter = object.__new__(forge_alter_samplers.AlterSampler)
            alter.__dict__.update(vars(sampler))
            alter.scheduler_name = p.scheduler
            alter.func = lambda x, sigmas: x
            alter.model_wrap_cfg = SimpleNamespace(mask=None, nmask=None)
            alter._sampling_func_for = lambda unet: nullcontext()
            alter._build_kdiffusion_kwargs = lambda *args, **kwargs: {}
            alter.launch_sampling = lambda steps, sample: sample()
            alter.callback_state = None
            alter.s_min_uncond = 0.0
            stages = []
            x = torch.zeros(1, 4, 2, 2)
            before = torch.linspace(1, 0, 6)

            def capture(sampler, unet, latent, sigmas, kwargs, *, seed):
                stages.append(sigmas)
                return latent

            with patch.object(sd_models.model_data, "sd_model", model), patch.object(sampling_host, "sample_a1111", capture):
                alter._run_with_refiner_split(p, unet, x, before, before, 5, 0, None, None, None, None)
            expected = torch.tensor(beta)[2:] * (before[2] / beta[2])
            torch.testing.assert_close(stages[1], expected)
            assert stages[0][-1] == stages[1][0]
            assert p.scheduler == alter.scheduler_name == "Simple"
    print("PASS classic, Alter and native dispatch, Hires, refiner handoff, denoise and override precedence")


def test_flow_match_scheduler():
    import subprocess

    result = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [str(root / "launch.py"), "--always-cpu", "--skip-prepare-environment",
                    "--no-download-sd-model", "--disable-extra-extensions", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        import modules.processing
        run()
        print("OK")
