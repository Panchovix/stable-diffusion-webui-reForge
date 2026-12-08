import importlib
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sd3_const_sampling(shift=3.0):
    import comfy.model_sampling

    class ModelSamplingSD3(comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST):
        pass

    ms = ModelSamplingSD3()
    ms.set_parameters(shift=shift, multiplier=1000)
    return ms


def _toy_patcher(model_sampling):
    return types.SimpleNamespace(
        get_model_object=lambda name: model_sampling if name == "model_sampling" else None,
        pre_run=lambda *a, **k: None,
        cleanup=lambda *a, **k: None,
    )


class _CallableToyModel:
    def __init__(self, ms, target):
        self.inner_model = types.SimpleNamespace(model_patcher=_toy_patcher(ms))
        self.target = target

    def __call__(self, x, sigma, **extra_args):
        return self.target.expand_as(x).clone()


def run_checks():
    import torch
    import comfy.model_sampling
    from comfy.k_diffusion import sampling as comfy_sampling
    from k_diff.k_diffusion import sampling as k_diff_sampling
    from modules import sd_models, sd_samplers, sd_samplers_kdiffusion
    from modules_forge import samplers_extra

    checks = {}
    discrete_ms = comfy.model_sampling.ModelSamplingDiscrete()
    const_ms = _sd3_const_sampling(shift=3.0)
    discrete_unet = _toy_patcher(discrete_ms)
    const_unet = _toy_patcher(const_ms)

    def make_sampler(funcname):
        sd_model = types.SimpleNamespace(
            model=types.SimpleNamespace(conditioning_key="crossattn"),
            parameterization="eps",
            alphas_cumprod=torch.linspace(0.999, 0.005, 1000),
            forge_objects=types.SimpleNamespace(unet=discrete_unet),
        )
        with mock.patch.object(sd_models.model_data, "sd_model", sd_model):
            return sd_samplers_kdiffusion.KDiffusionSampler(funcname, sd_model)

    cases = {
        "sample_euler_ancestral": comfy_sampling.sample_euler_ancestral_RF,
        "sample_dpm_2_ancestral": comfy_sampling.sample_dpm_2_ancestral_RF,
        "sample_dpmpp_2s_ancestral": comfy_sampling.sample_dpmpp_2s_ancestral_RF,
        "sample_dpmpp_sde": comfy_sampling.sample_dpmpp_sde,
        "sample_dpmpp_2m_sde": comfy_sampling.sample_dpmpp_2m_sde,
        "sample_dpmpp_3m_sde": comfy_sampling.sample_dpmpp_3m_sde,
    }
    resolve_ok = []
    for fname, expected_const_fn in cases.items():
        smp = make_sampler(fname)
        orig = getattr(k_diff_sampling, fname)
        resolve_ok.append(
            smp._resolve_sampling_func(discrete_unet) is orig
            and smp._resolve_sampling_func(const_unet) is expected_const_fn
        )
    checks["_resolve_sampling_func swaps k_diff ancestral/SDE to comfy RF/SDE only for CONST"] = all(resolve_ok)

    untouched_ok = []
    for fname in ("sample_euler", "sample_dpmpp_2m"):
        smp = make_sampler(fname)
        orig = getattr(k_diff_sampling, fname)
        untouched_ok.append(
            smp._resolve_sampling_func(discrete_unet) is orig
            and smp._resolve_sampling_func(const_unet) is orig
        )
    custom_fn = lambda *a, **k: None
    custom_smp = make_sampler(custom_fn)
    custom_smp.funcname = "sample_euler_ancestral"
    checks["Euler, DPM++ 2M, and non-k_diff callables stay untouched on CONST"] = (
        all(untouched_ok) and custom_smp._resolve_sampling_func(const_unet) is custom_fn
    )

    # Context manager restores self.func cleanly even on exception
    s_ctx = make_sampler("sample_dpmpp_2m_sde")
    orig_fn = s_ctx.func
    observed_inside = None
    try:
        with s_ctx._sampling_func_for(const_unet):
            observed_inside = s_ctx.func
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    checks["_sampling_func_for restores self.func after exception"] = (
        observed_inside is comfy_sampling.sample_dpmpp_2m_sde and s_ctx.func is orig_fn
    )

    # Full KDiffusionSampler.sample roundtrip swaps & restores func around launch_sampling
    s_run = make_sampler("sample_euler_ancestral")
    s_run.config = types.SimpleNamespace(options={})
    const_sd_model = types.SimpleNamespace(
        model=types.SimpleNamespace(conditioning_key="crossattn"),
        parameterization="eps",
        alphas_cumprod=torch.linspace(0.999, 0.005, 1000),
        forge_objects=types.SimpleNamespace(unet=const_unet),
    )
    s_run.model_wrap.inner_model = const_sd_model
    seen_funcs = []

    def fake_launch(steps, fn):
        seen_funcs.append(s_run.func)
        return torch.zeros([1, 4, 8, 8])

    fake_p = types.SimpleNamespace(
        steps=4,
        scheduler="Simple",
        hr_scheduler=None,
        is_hr_pass=False,
        sampler_noise_scheduler_override=None,
        extra_generation_params={},
        cfg_scale=4.0,
        seeds=[42],
        all_seeds=[42],
        iteration=0,
        batch_size=1,
        rng=types.SimpleNamespace(next=lambda: torch.randn([1, 4, 8, 8])),
        s_churn=0.0,
        s_tmin=0.0,
        s_tmax=float("inf"),
        s_noise=1.0,
        eta=1.0,
    )
    with (
        mock.patch.object(sd_models.model_data, "sd_model", const_sd_model),
        mock.patch.object(s_run, "launch_sampling", side_effect=fake_launch),
        mock.patch.object(sd_samplers_kdiffusion, "sampling_prepare"),
        mock.patch.object(sd_samplers_kdiffusion, "sampling_cleanup"),
    ):
        s_run.sample(fake_p, torch.randn([1, 4, 8, 8]), None, None, steps=4)
    checks["KDiffusionSampler.sample uses RF function during sampling and restores k_diff afterwards"] = (
        seen_funcs == [comfy_sampling.sample_euler_ancestral_RF]
        and s_run.func is k_diff_sampling.sample_euler_ancestral
    )

    # Functional CONST sampling convergence check for RF + SDE samplers and samplers_extra fix
    gen = torch.Generator().manual_seed(7)
    target = torch.randn([1, 4, 8, 8], generator=gen) * 1.5
    noise = torch.randn([1, 4, 8, 8], generator=gen)
    t_steps = torch.linspace(1.0, 0.0, 7)[:-1]
    sigmas = torch.cat([const_ms.sigma(t_steps * 1000.0), torch.zeros(1)])
    toy = _CallableToyModel(const_ms, target)
    x_init = const_ms.noise_scaling(sigmas[0], noise.clone(), torch.zeros_like(target))

    conv_ok = []
    for fn in (
        comfy_sampling.sample_euler_ancestral_RF,
        comfy_sampling.sample_dpmpp_sde,
        comfy_sampling.sample_dpmpp_2m_sde,
        comfy_sampling.sample_dpmpp_3m_sde,
        samplers_extra.sample_euler_ancestral,
    ):
        out = fn(toy, x_init.clone(), sigmas, extra_args={"seed": 123}, disable=True)
        finite = bool(torch.isfinite(out).all().item())
        std_val = float(out.std().item())
        mae = float((out - target).abs().mean().item())
        conv_ok.append(finite and std_val > 0.5 and mae < 0.25)
    checks["CONST RF/SDE samplers & samplers_extra.sample_euler_ancestral produce finite non-flat outputs close to target"] = all(conv_ok)
    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data]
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


def test_const_flow_samplers():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
