import importlib
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks():
    import torch
    import comfy.model_management
    import comfy.model_patcher
    import comfy.patcher_extension
    import comfy.sampler_helpers
    import comfy.samplers
    from modules.sd_samplers_common import InterruptedException
    from modules_forge import sampling_host

    calls = {"prepare": [], "executor": [], "comfy_prepare": [], "load": [], "func": [], "sampler_sample": []}

    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.latent_in = []
            self.latent_out = []

        def process_latent_in(self, latent):
            self.latent_in.append(latent)
            return latent * 2

        def process_latent_out(self, latent):
            self.latent_out.append(latent)
            return latent / 2

    class ToyDenoiser:
        pass

    class ToySampler:
        def __init__(self, func, x):
            self.func = func
            self.model_wrap_cfg = ToyDenoiser()
            self.sampler_extra_args = {"cond": "c", "uncond": "u", "cond_scale": 5.0}
            self.last_latent = x
            self.steps = []

        def callback_state(self, d):
            self.steps.append(d["i"])
            self.last_latent = d["denoised"]

    def toy_func(model, x, sigmas, extra_args=None, callback=None, disable=None, eta=None):
        calls["func"].append({"model": model, "x": x, "sigmas": sigmas, "extra_args": extra_args, "callback": callback, "disable": disable, "eta": eta})
        for i in range(len(sigmas) - 1):
            x = x * 0.5 + sigmas[i + 1]
            callback({"i": i, "x": x, "denoised": x})
            if eta == "interrupt":
                raise InterruptedException
        if eta == "recursion":
            raise RecursionError
        return x

    def recording_executor(*args, **kwargs):
        calls["executor"].append(args)
        raise AssertionError("prepare_sampling executor called")

    original_prepare = sampling_host.a1111_prepare_sampling

    def spy_prepare(executor, model, noise_shape, conds, **kwargs):
        result = original_prepare(recording_executor, model, noise_shape, conds, **kwargs)
        calls["prepare"].append((model, result))
        return result

    def comfy_prepare(*args, **kwargs):
        calls["comfy_prepare"].append(args)
        raise AssertionError("comfy _prepare_sampling called")

    sampling_host.a1111_prepare_sampling = spy_prepare
    comfy.sampler_helpers._prepare_sampling = comfy_prepare
    comfy.model_management.load_models_gpu = lambda *args, **kwargs: calls["load"].append(args)

    def seen_wrapper(executor, *args, **kwargs):
        calls["sampler_sample"].append((executor.class_obj, args[2].get("seed")))
        return executor(*args, **kwargs)

    def skipping_wrapper(executor, model_wrap, sigmas, extra_args, callback, noise, *args, **kwargs):
        return torch.zeros_like(noise)

    def new_unet(wrapper):
        unet = comfy.model_patcher.ModelPatcher(ToyModel(), torch.device("cpu"), torch.device("cpu"))
        comfy.patcher_extension.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, "test", wrapper, unet.model_options, is_model_options=True)
        return unet

    checks = {}
    torch.manual_seed(0)
    x = torch.randn(1, 4, 8, 8)
    sigmas = torch.tensor([14.6, 3.0, 0.0])
    unet = new_unet(seen_wrapper)
    wrappers_before = repr(unet.model_options)
    sampler = ToySampler(toy_func, x)
    result = sampling_host.sample_a1111(sampler, unet, x, sigmas, {"sigmas": sigmas, "eta": 1.0}, seed=12345)
    model = unet.model
    call = calls["func"][0]
    checks["process_latent_in not called with the zero latent"] = model.latent_in == []
    checks["result travels by the side channel"] = torch.equal(result, (x * 0.5 + 3.0) * 0.5) and len(model.latent_out) == 1 and torch.equal(model.latent_out[0], result)
    checks["prepare_sampling wrapper called once and returns (unet.model, conds, [])"] = len(calls["prepare"]) == 1 and calls["prepare"][0][0] is unet and calls["prepare"][0][1][0] is model and calls["prepare"][0][1][1] == {} and calls["prepare"][0][1][2] == []
    checks["prepare_sampling executor not called"] = calls["executor"] == [] and calls["comfy_prepare"] == [] and calls["load"] == []
    checks["seed reaches the guider but not the A1111 extra_args"] = calls["sampler_sample"][0][1] == 12345 and call["extra_args"] is sampler.sampler_extra_args and "seed" not in call["extra_args"] and "model_options" not in call["extra_args"]
    checks["func gets model_wrap_cfg, x, callback_state and kwargs"] = call["model"] is sampler.model_wrap_cfg and call["x"] is x and call["callback"] == sampler.callback_state and call["sigmas"] is sigmas and call["eta"] == 1.0 and call["disable"] is False and sampler.steps == [0, 1]
    checks["sample_sigmas taken from the guider model_options"] = torch.equal(sampler.model_wrap_cfg.sample_sigmas, sigmas)
    checks["A1111Sampler subclasses comfy.samplers.Sampler, one class per process"] = isinstance(calls["sampler_sample"][0][0], comfy.samplers.Sampler) and type(calls["sampler_sample"][0][0]).__name__ == "A1111Sampler" and sampling_host.a1111_sampler_class() is type(calls["sampler_sample"][0][0])
    checks["unet model_options left untouched"] = repr(unet.model_options) == wrappers_before and "prepare_sampling" not in unet.model_options["transformer_options"]["wrappers"]

    sampler = ToySampler(toy_func, x)
    result = sampling_host.sample_a1111(sampler, new_unet(seen_wrapper), x, sigmas, {"sigmas": sigmas, "eta": "interrupt"}, seed=1)
    checks["InterruptedException returns last_latent"] = result is sampler.last_latent and sampler.steps == [0] and torch.equal(result, x * 0.5 + 3.0)

    sampler = ToySampler(toy_func, x)
    result = sampling_host.sample_a1111(sampler, new_unet(seen_wrapper), x, sigmas, {"sigmas": sigmas, "eta": "recursion"}, seed=1)
    checks["RecursionError returns last_latent"] = result is sampler.last_latent and sampler.steps == [0, 1]

    calls["func"].clear()
    try:
        sampling_host.sample_a1111(ToySampler(toy_func, x), new_unet(skipping_wrapper), x, sigmas, {"sigmas": sigmas}, seed=1)
        skipped = False
    except RuntimeError:
        skipped = True
    checks["empty side channel raises"] = skipped and calls["func"] == []

    calls["prepare"].clear()
    sampler = ToySampler(toy_func, x)
    empty = sigmas[:0]
    result = sampling_host.sample_a1111(sampler, new_unet(seen_wrapper), x, empty, {"sigmas": empty}, seed=1)
    checks["empty table runs the function outside the guider"] = result is x and calls["prepare"] == [] and calls["func"][-1]["model"] is sampler.model_wrap_cfg and calls["func"][-1]["disable"] is False and not hasattr(sampler.model_wrap_cfg, "sample_sigmas")
    return checks


def run_guider_checks():
    import torch
    import comfy.model_base
    import comfy.model_patcher
    import comfy.patcher_extension
    import comfy.sample
    import comfy.samplers
    import comfy.supported_models
    from modules_forge import sampling_host

    class ToyDiT(torch.nn.Module):
        dtype = torch.float32

        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.5))

        def forward(self, x, t, context=None, **kwargs):
            return x * self.scale + context[:, 0, 0].reshape(-1, *[1] * (x.ndim - 1))

    def toy_unet(config=comfy.supported_models.SD15, model_type=comfy.model_base.ModelType.EPS):
        model = comfy.model_base.BaseModel(config({"disable_unet_model_creation": True}), model_type, device=torch.device("cpu"))
        model.diffusion_model = ToyDiT()
        return comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))

    seen = []

    class FakeGuider(comfy.samplers.CFGGuider):
        def sample(self, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
            seen.append(("sample", self, noise, latent_image, sampler, sigmas, seed, callback is not None))
            return latent_image + 1

    def factory(unet):
        guider = FakeGuider(unet)
        guider.set_conds(own, own)
        guider.set_cfg(7.0)
        seen.append(("factory", unet, guider))
        return guider

    checks = {}
    pos, neg, own = ([[torch.full([1, 2, 4], v), {}]] for v in (1.0, -1.0, 3.0))
    latent = torch.zeros([1, 4, 8, 8])
    sigmas = torch.tensor([14.6, 3.0, 0.0])
    unet = toy_unet()
    options_before = repr(unet.model_options)
    result = sampling_host.sample_native(unet, pos, neg, latent, seed=12345, sampler="euler", steps=2, sigmas=sigmas, cfg=5.0, guider=factory)
    sample = [x for x in seen if x[0] == "sample"]
    guider = seen[0][2]
    checks["a guider factory is called once with the unet and the sample of its guider is the one that runs"] = (
        [x[0] for x in seen] == ["factory", "sample"] and seen[0][1] is unet and sample[0][1] is guider and torch.equal(result, latent + 1)
        and torch.equal(sample[0][2], comfy.sample.prepare_noise(latent, 12345)) and sample[0][3] is latent and sample[0][5] is sigmas
        and sample[0][6] == 12345 and sample[0][7] and type(sample[0][4]).__name__ == "KSAMPLER")
    checks["the guider of a factory keeps its conds and cfg, sample_native does not set them"] = (
        guider.cfg == 7.0 and torch.equal(guider.original_conds["positive"][0]["cross_attn"], own[0][0]) and torch.equal(guider.original_conds["negative"][0]["cross_attn"], own[0][0]))
    wrappers = guider.model_options["transformer_options"]["wrappers"][comfy.patcher_extension.WrappersMP.PREPARE_SAMPLING]
    checks["the guider of a factory gets the prepare_sampling wrapper of sampling_host on a clone, the unet model_options untouched"] = (
        list(wrappers) == ["sampling_host"] and wrappers["sampling_host"] == [sampling_host.native_prepare_sampling] and repr(unet.model_options) == options_before)

    stage = sampling_host.Stage(unet, pos, neg, 5.0, "euler", sigmas)
    seen.clear()
    units = [toy_unet(), toy_unet()]
    staged = sampling_host.sample_stages([stage._replace(unet=units[0], guider=factory), stage._replace(unet=units[1], sigmas=sigmas[1:], guider=factory)], latent, seed=12345)
    checks["Stage takes a guider, None by default, and sample_stages hands it to sample_native with the unet of the stage"] = (
        stage.guider is None and stage.transform is None and [x[0] for x in seen] == ["factory", "sample", "factory", "sample"]
        and seen[0][1] is units[0] and seen[2][1] is units[1] and torch.equal(staged, latent + 2))

    def plain(unet):
        guider = comfy.samplers.CFGGuider(unet)
        guider.set_conds(pos, neg)
        guider.set_cfg(5.0)
        return guider

    noise = torch.randn([1, 4, 8, 8], generator=torch.Generator().manual_seed(1))
    runs = [sampling_host.sample_native(toy_unet(), pos, neg, latent, seed=12345, sampler=sampler, steps=2, sigmas=sigmas, cfg=5.0, noise=noise, guider=g)
            for sampler in ("euler", "euler_ancestral") for g in (None, plain)]
    checks["a factory of CFGGuider with the same conds and cfg gives the latent of sample_native without a guider"] = (
        torch.equal(runs[0], runs[1]) and torch.equal(runs[2], runs[3]) and not torch.equal(runs[0], runs[2]) and runs[0].abs().sum() > 0)
    return checks


def main():
    sys.path.insert(0, ROOT)
    importlib.import_module("modules_forge.sampling_host")
    lazy = "comfy.samplers" not in sys.modules
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = {"importing sampling_host does not load comfy.samplers": lazy}
        checks.update(run_guider_checks())
        checks.update(run_checks())
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_a1111_sampler_inside_cfg_guider():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
