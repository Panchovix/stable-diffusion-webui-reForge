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

        def get_writable_model(self, *args):
            return None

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
    import comfy.nested_tensor
    import comfy.supported_models
    from modules_forge import sampling_host
    from modules_forge.comfy_recipes import lt_guider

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

    passes, cfgs = [], []
    original_batch, original_cfg = comfy.samplers.calc_cond_batch, comfy.samplers.cfg_function

    def spy_batch(model, conds, x, timestep, model_options):
        options = model_options.get("transformer_options", {})
        passes.append(tuple(c is not None for c in conds) + tuple(sorted(k for k in ("stg_self_attn_blocks", "a2v_cross_attn", "v2a_cross_attn") if k in options)))
        if "stg_self_attn_blocks" in options:
            passes[-1] += (options["stg_self_attn_blocks"],)
        return original_batch(model, conds, x, timestep, model_options)

    def spy_cfg(model, cond_pred, uncond_pred, cond_scale, x, timestep, model_options={}, **kwargs):
        result = original_cfg(model, cond_pred, uncond_pred, cond_scale, x, timestep, model_options=model_options, **kwargs)
        cfgs.append((cond_pred, uncond_pred, x, result, model_options.get("disable_cfg1_optimization", False), "sampler_cfg_function" in model_options))
        return result

    video, audio = torch.zeros([1, 128, 2, 2, 2]), torch.zeros([1, 8, 5, 16])
    v = video[0].numel()

    def av(guider=None, cfg=1.0, latent=None, unet=None):
        passes.clear()
        cfgs.clear()
        latent = comfy.nested_tensor.NestedTensor([video, audio]) if latent is None else latent
        unet = toy_unet(comfy.supported_models.LTXAV, comfy.model_base.ModelType.FLUX) if unet is None else unet
        out = sampling_host.sample_native(unet, pos, neg, latent, seed=12345, sampler="euler_ancestral", steps=3, scheduler="simple", cfg=cfg, guider=guider)
        return torch.cat([t.flatten() for t in out.unbind()]) if out.is_nested else out, list(passes), list(cfgs)

    def dual(video_cfg, audio_cfg):
        return lambda unet: lt_guider.dual_cfg_guider(unet, pos, neg, video_cfg, audio_cfg)

    comfy.samplers.calc_cond_batch, comfy.samplers.cfg_function = spy_batch, spy_cfg
    try:
        built = dual(3.0, 7.0)(toy_unet())
        one, one_passes, _ = av(dual(1.0, 1.0))
        plain_one, plain_one_passes, _ = av(cfg=1.0)
        three, three_passes, _ = av(dual(3.0, 3.0))
        plain_three, plain_three_passes, _ = av(cfg=3.0)
        _, split_passes, split = av(dual(3.0, 7.0))
        _, low_passes, low = av(dual(1.0, 7.0))
        flat_latent = torch.zeros([1, 128, 2, 2, 2])
        flat_dual = av(dual(3.0, 7.0), latent=flat_latent)
        flat_three = av(cfg=3.0, latent=flat_latent)
        stg_unet = lt_guider.spatio_temporal_guidance(toy_unet(comfy.supported_models.LTXAV, comfy.model_base.ModelType.FLUX), 1.0, "29", 0.0, 1.0)
        _, stg_passes, _ = av(dual(3.0, 7.0), unet=stg_unet)
        modality_unet = lt_guider.modality_guidance(toy_unet(comfy.supported_models.LTXAV, comfy.model_base.ModelType.FLUX), 3.0, 0.0, 1.0)
        _, modality_passes, _ = av(dual(3.0, 7.0), unet=modality_unet)
        _, modality_off_passes, _ = av(dual(3.0, 7.0), unet=lt_guider.modality_guidance(toy_unet(comfy.supported_models.LTXAV, comfy.model_base.ModelType.FLUX), 1.0, 0.0, 1.0))
    finally:
        comfy.samplers.calc_cond_batch, comfy.samplers.cfg_function = original_batch, original_cfg

    def scaled(record, video_cfg, audio_cfg):
        cond, uncond, _, result, _, _ = record
        expected = torch.cat([(uncond + (cond - uncond) * video_cfg)[..., :v], (uncond + (cond - uncond) * audio_cfg)[..., v:]], dim=-1)
        return torch.allclose(result, expected, rtol=1e-5, atol=1e-5)

    checks["LTXVDualCFGGuider recipe: the Guider_LTXAVDualCFG of the pin with the conds, video_cfg, audio_cfg and the larger one as cfg"] = (
        type(built) is lt_guider.Guider_LTXAVDualCFG and isinstance(built, comfy.samplers.CFGGuider) and (built.video_cfg, built.audio_cfg, built.cfg) == (3.0, 7.0, 7.0)
        and torch.equal(built.original_conds["positive"][0]["cross_attn"], pos[0][0]) and torch.equal(built.original_conds["negative"][0]["cross_attn"], neg[0][0]))
    checks["dual CFG at 1 and 1 without STG on the nested AV latent: the latent of CFGGuider at CFG 1, the cond pass only"] = (
        torch.equal(one, plain_one) and one_passes == plain_one_passes == [(True, False)] * 3 and one.abs().sum() > 0)
    checks["dual CFG at 3 and 3: the pin falls back to CFGGuider at 3, same latent, a cond and an uncond pass every step"] = (
        torch.equal(three, plain_three) and three_passes == plain_three_passes == [(True, True)] * 3 and not torch.equal(three, one))
    checks["dual CFG at 3 and 7: cond and uncond every step through its cfg function, the video part of the packed latent at 3 and the audio part at 7"] = (
        split_passes == [(True, True)] * 3 and len(split) == 3 and all(r[2].shape[-1] == v + audio[0].numel() and r[4] and r[5] and scaled(r, 3.0, 7.0) for r in split))
    checks["dual CFG at 1 and 7: the uncond pass still runs, the video part is the cond prediction and the audio part at 7"] = (
        low_passes == [(True, True)] * 3 and all(r[4] and scaled(r, 1.0, 7.0) for r in low))
    checks["dual CFG at 3 and 7 on a latent that is not nested runs as CFGGuider at the video scale, as in the pin"] = (
        torch.equal(flat_dual[0], flat_three[0]) and flat_dual[1] == flat_three[1] == [(True, True)] * 3 and not any(r[5] for r in flat_dual[2]))
    checks["STG recipe at 1 on block 29: one more cond pass every step with stg_self_attn_blocks {29}, modality at 3 one with the a2v and v2a cross attention off, at 1 none"] = (
        stg_passes == [(True, True), (True, "stg_self_attn_blocks", frozenset({29}))] * 3
        and modality_passes == [(True, True), (True, "a2v_cross_attn", "v2a_cross_attn")] * 3 and modality_off_passes == [(True, True)] * 3)
    return checks


def run_sde_noise_checks():
    import torch
    import comfy.model_base
    import comfy.model_patcher
    import comfy.samplers
    import comfy.supported_models
    import torchsde._brownian.brownian_interval
    from k_diff.k_diffusion import sampling as k_diff_sampling
    from modules_forge import sampling_host

    brownian_interval = torchsde._brownian.brownian_interval
    checks = {
        "torchsde's own noise function is kept before A1111 replaces it": (
            brownian_interval._randn_torchsde.__module__ == "torchsde._brownian.brownian_interval"
            and brownian_interval._randn.__module__ == "modules.sd_samplers_common"),
    }

    calls = []
    torchsde_randn, a1111_randn = brownian_interval._randn_torchsde, brownian_interval._randn

    def spy(name, func):
        def randn(size, dtype, device, seed):
            calls.append(name)
            return func(size, dtype, device, seed)
        return randn

    class ToyDiT(torch.nn.Module):
        dtype = torch.float32

        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.5))

        def forward(self, x, t, context=None, **kwargs):
            return x * self.scale

    def toy_unet():
        model = comfy.model_base.BaseModel(comfy.supported_models.SD15({"disable_unet_model_creation": True}), comfy.model_base.ModelType.EPS, device=torch.device("cpu"))
        model.diffusion_model = ToyDiT()
        return comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))

    class FailingGuider(comfy.samplers.CFGGuider):
        def sample(self, *args, **kwargs):
            calls.append(brownian_interval._randn)
            raise RuntimeError("sampling failed")

    class ToyDenoiser:
        pass

    class ToySampler:
        def __init__(self, x):
            self.model_wrap_cfg = ToyDenoiser()
            self.sampler_extra_args = {}
            self.last_latent = x

        def callback_state(self, d):
            self.last_latent = d["denoised"]

        @staticmethod
        def func(model, x, sigmas, extra_args=None, callback=None, disable=None):
            noise_sampler = k_diff_sampling.BrownianTreeNoiseSampler(x, sigmas[sigmas > 0].min(), sigmas.max(), seed=1)
            x = x + noise_sampler(sigmas[0], sigmas[1])
            callback({"i": 0, "x": x, "denoised": x})
            return x

    pos, neg = ([[torch.full([1, 2, 4], v), {}]] for v in (1.0, -1.0))
    latent = torch.zeros([1, 4, 8, 8])
    sigmas = torch.tensor([14.6, 3.0, 0.0])
    a1111_spy = spy("a1111", a1111_randn)
    brownian_interval._randn_torchsde, brownian_interval._randn = spy("torchsde", torchsde_randn), a1111_spy
    try:
        result = sampling_host.sample_native(toy_unet(), pos, neg, latent, seed=12345, sampler="dpmpp_3m_sde", steps=2, sigmas=sigmas, cfg=5.0)
        checks["the native DPM++ 3M SDE draws its Brownian noise from torchsde's own function, and A1111's is back afterwards"] = (
            len(calls) > 0 and set(calls) == {"torchsde"} and brownian_interval._randn is a1111_spy and torch.isfinite(result).all().item())

        calls.clear()
        try:
            sampling_host.sample_native(toy_unet(), pos, neg, latent, seed=12345, sampler="dpmpp_3m_sde", steps=2, sigmas=sigmas, cfg=5.0, guider=FailingGuider)
            raised = False
        except RuntimeError:
            raised = True
        checks["A1111's noise function is back after a native sampling that raises"] = (
            raised and len(calls) == 1 and calls[0] is brownian_interval._randn_torchsde and brownian_interval._randn is a1111_spy)

        calls.clear()
        x = torch.zeros([1, 4, 8, 8])
        sampling_host.sample_a1111(ToySampler(x), toy_unet(), x, sigmas, {"sigmas": sigmas}, seed=12345)
        checks["the A1111 samplers keep A1111's noise function"] = len(calls) > 0 and set(calls) == {"a1111"} and brownian_interval._randn is a1111_spy

        import comfy.nested_tensor
        import comfy.sample
        from comfy.k_diffusion import sampling as comfy_sampling
        from modules_forge import samplers_extra

        orig_refs = (
            comfy_sampling.default_noise_sampler,
            comfy_sampling.BrownianTreeNoiseSampler,
            samplers_extra.default_noise_sampler,
            samplers_extra.BrownianTreeNoiseSampler,
        )
        batch_lat = torch.zeros([3, 4, 8, 8])
        batch_seeds = [500, 501, 502]
        bn = sampling_host.prepare_batch_noise(batch_lat, 500, batch_seeds)
        nested_lat = comfy.nested_tensor.NestedTensor([torch.zeros([2, 8, 2, 2]), torch.zeros([2, 4, 3])])
        nested_bn = sampling_host.prepare_batch_noise(nested_lat, 500, [500, 501])
        nested_s0 = comfy.sample.prepare_noise(comfy.nested_tensor.NestedTensor([torch.zeros([1, 8, 2, 2]), torch.zeros([1, 4, 3])]), 500)
        nested_s1 = comfy.sample.prepare_noise(comfy.nested_tensor.NestedTensor([torch.zeros([1, 8, 2, 2]), torch.zeros([1, 4, 3])]), 501)
        b_sde = sampling_host.sample_native(toy_unet(), pos, neg, batch_lat, seed=500, seeds=batch_seeds, sampler="dpmpp_2m_sde", steps=2, sigmas=sigmas, cfg=5.0)
        b_anc = sampling_host.sample_native(toy_unet(), pos, neg, batch_lat, seed=500, seeds=batch_seeds, sampler="euler_a2", steps=2, sigmas=sigmas, cfg=5.0)
        s_sde = [sampling_host.sample_native(toy_unet(), pos, neg, batch_lat[i:i + 1], seed=s, sampler="dpmpp_2m_sde", steps=2, sigmas=sigmas, cfg=5.0) for i, s in enumerate(batch_seeds)]
        s_anc = [sampling_host.sample_native(toy_unet(), pos, neg, batch_lat[i:i + 1], seed=s, sampler="euler_a2", steps=2, sigmas=sigmas, cfg=5.0) for i, s in enumerate(batch_seeds)]
        try:
            sampling_host.sample_native(toy_unet(), pos, neg, batch_lat, seed=500, seeds=batch_seeds, sampler="dpmpp_2m_sde", steps=2, sigmas=sigmas, cfg=5.0, guider=FailingGuider)
            raised_batch = False
        except RuntimeError:
            raised_batch = True
        after_refs = (
            comfy_sampling.default_noise_sampler,
            comfy_sampling.BrownianTreeNoiseSampler,
            samplers_extra.default_noise_sampler,
            samplers_extra.BrownianTreeNoiseSampler,
        )
        checks["prepare_batch_noise and comfy_sde_noise(seeds) match standalone per-seed runs for flat/nested latents and restore noise samplers afterwards"] = (
            all(torch.equal(bn[i:i + 1], comfy.sample.prepare_noise(batch_lat[i:i + 1], s)) for i, s in enumerate(batch_seeds))
            and all(torch.equal(nested_bn.unbind()[k][0:1], nested_s0.unbind()[k]) and torch.equal(nested_bn.unbind()[k][1:2], nested_s1.unbind()[k]) for k in (0, 1))
            and all(torch.equal(b_sde[i:i + 1], s_sde[i]) and torch.equal(b_anc[i:i + 1], s_anc[i]) for i in range(3))
            and raised_batch
            and orig_refs == after_refs
        )
    finally:
        brownian_interval._randn_torchsde, brownian_interval._randn = torchsde_randn, a1111_randn
    return checks


def run_native_sampler_checks():
    import torch
    import comfy.model_base
    import comfy.model_patcher
    import comfy.samplers
    import comfy.supported_models
    from modules import sd_samplers
    from modules_forge import native_pipeline, sampler_options, sampling_host

    # the samplers of sd_forge_neo_extra_samplers: reForge label, ComfyUI or reForge name on the native route, Forge Neo label
    extra = {
        "Gradient Estimation": ("gradient_estimation", "Gradient Estimation"),
        "Gradient Estimation CFG++": ("gradient_estimation_cfg_pp", "Gradient Estimation CFG++"),
        "SEEDS 2 DP": ("seeds_2", "SEEDS 2"),
        "SEEDS 3 DP": ("seeds_3", "SEEDS 3"),
        "SA-Solver": ("sa_solver", "SA Solver"),
        "SA-Solver-Pece": ("sa_solver_pece", "SA Solver PECE"),
        "DPM++ SDE CFG++": ("dpmpp_sde_cfg_pp", "DPM++ SDE CFG++"),
        "EXP Heun 2 x0": ("exp_heun_2_x0", "EXP Heun 2 x0"),
        "EXP Heun 2 x0 SDE": ("exp_heun_2_x0_sde", "EXP Heun 2 x0 SDE"),
        "RES Multistep CFG++": ("res_multistep_cfg_pp", "Res Multistep CFG++"),
        "RES Multistep Ancestral": ("res_multistep_ancestral", "Res Multistep A"),
        "RES Multistep Ancestral CFG++": ("res_multistep_ancestral_cfg_pp", "Res Multistep A CFG++"),
        "Euler A2": ("euler_a2", "Euler A2"),
    }
    offered = native_pipeline.samplers()
    objects = {label: sampling_host.native_sampler_object(name) for label, (name, neo) in extra.items()}
    checks = {
        "the 13 extra samplers are offered to the native families": all(label in offered for label in extra),
        "each one reaches a ComfyUI sampler, or a reForge one where ComfyUI has none": all(
            native_pipeline.sampler_name(label) == name and (name in comfy.samplers.KSAMPLER_NAMES or name in sampling_host.NATIVE_EXTRA_SAMPLERS)
            for label, (name, neo) in extra.items()),
        "each one builds a KSAMPLER whose function exists": all(isinstance(x, comfy.samplers.KSAMPLER) and callable(x.sampler_function) for x in objects.values()),
        "Euler A2 and DPM++ SDE CFG++ take their settings on the native route": (
            objects["Euler A2"].extra_options == sampler_options.sampler_kwargs(objects["Euler A2"].sampler_function) != {}
            and objects["DPM++ SDE CFG++"].extra_options == sampler_options.sampler_kwargs(objects["DPM++ SDE CFG++"].sampler_function) != {}),
        "the ComfyUI and Forge Neo names give the reForge label to the API and the infotext": all(
            sd_samplers.get_sampler_and_scheduler(x, None)[0] == label for label, (name, neo) in extra.items() for x in (label, name, neo)),
        "the labels of the other samplers keep their sampler": all(sd_samplers.get_sampler_and_scheduler(x.name, None)[0] == x.name for x in sd_samplers.all_samplers),
        "an alias with a schedule type, in the name or apart, gives the reForge label and the schedule type": (
            sd_samplers.get_sampler_and_scheduler("SEEDS 2 Karras", None) == ("SEEDS 2 DP", "Karras")
            and sd_samplers.get_sampler_and_scheduler("seeds_2", "Karras") == ("SEEDS 2 DP", "Karras")
            and sd_samplers.get_sampler_and_scheduler("Euler a", "Automatic") == ("Euler a", "Automatic")
            and sd_samplers.get_sampler_and_scheduler("k_euler", "Automatic") == ("Euler", "Automatic")),
    }

    class ToyDiT(torch.nn.Module):
        dtype = torch.float32

        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.5))

        def forward(self, x, t, context=None, **kwargs):
            return x * self.scale

    def toy_unet():
        model = comfy.model_base.BaseModel(comfy.supported_models.SD15({"disable_unet_model_creation": True}), comfy.model_base.ModelType.EPS, device=torch.device("cpu"))
        model.diffusion_model = ToyDiT()
        return comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))

    pos, neg = ([[torch.full([1, 2, 4], v), {}]] for v in (1.0, -1.0))
    sigmas = torch.tensor([0.9, 0.5, 0.0])
    finite = {name: torch.isfinite(sampling_host.sample_native(toy_unet(), pos, neg, torch.zeros([1, 4, 8, 8]), seed=12345, sampler=name, steps=2, sigmas=sigmas, cfg=5.0)).all().item()
              for name in sampling_host.NATIVE_EXTRA_SAMPLERS}
    checks["euler_a2 and dpmpp_sde_cfg_pp sample on the native route"] = all(finite.values())

    comfy_added = {
        "AB3": "ab3",
        "CFG++ UD10 AB": "cfgpp_ud10_ab",
        "DPM++ SDE GPU": "dpmpp_sde_gpu",
        "DPM++ 2M SDE GPU": "dpmpp_2m_sde_gpu",
        "DPM++ 2M SDE Heun GPU": "dpmpp_2m_sde_heun_gpu",
        "DPM++ 3M SDE GPU": "dpmpp_3m_sde_gpu",
        "UniPC Comfy": "uni_pc",
        "UniPC BH2": "uni_pc_bh2",
    }
    offered_names = {native_pipeline.sampler_name(x) for x in offered}
    checks["all ComfyUI SAMPLER_NAMES except ddim alias are exposed on the native route"] = (
        set(comfy.samplers.SAMPLER_NAMES) - offered_names == {"ddim"}
        and all(label in offered and native_pipeline.sampler_name(label) == cname for label, cname in comfy_added.items())
        and all(sd_samplers.get_sampler_and_scheduler(x, None)[0] == label for label, cname in comfy_added.items() for x in (label, cname))
        and sampling_host.second_order("dpmpp_sde_gpu")
    )
    sigmas4 = torch.tensor([1.0, 0.7, 0.4, 0.15, 0.0])
    added_finite = {
        cname: torch.isfinite(sampling_host.sample_native(toy_unet(), pos, neg, torch.zeros([1, 4, 8, 8]), seed=12345, sampler=cname, steps=4, sigmas=sigmas4, cfg=5.0)).all().item()
        for cname in comfy_added.values()
    }
    checks["AB3, CFG++ UD10 AB, DPM++ * SDE GPU, UniPC Comfy and UniPC BH2 sample on the native route"] = all(added_finite.values())

    import types
    from modules_forge import forge_alter_samplers, samplers_extra, sampling_link
    u = toy_unet()
    classic_model = types.SimpleNamespace(is_sdxl=False, forge_objects=types.SimpleNamespace(unet=u), model=u.model)
    unipc_stub = types.SimpleNamespace(
        config=sd_samplers.all_samplers_map["UniPC Comfy"],
        sampler_name="uni_pc",
        scheduler_name="Normal",
        model=classic_model,
        unet=u,
    )
    unipc_sigmas = forge_alter_samplers.AlterSampler.get_sigmas(unipc_stub, types.SimpleNamespace(scheduler="Normal"), 6)
    unipc_ref = sampling_link.native_sigmas(u.get_model_object("model_sampling"), "normal", 6, sampler="uni_pc")
    checks["UniPC Comfy on AlterSampler discards penultimate sigma like ComfyUI"] = torch.allclose(unipc_sigmas, unipc_ref, atol=1e-5)

    class ToyCFGDenoiser:
        def __init__(self, unet):
            self.inner_model = types.SimpleNamespace(model_patcher=unet)

        def __call__(self, x, sigma, **kwargs):
            return x * 0.5

    toy_denoiser = ToyCFGDenoiser(u)
    sde_gpu_ok = []
    for fn in (samplers_extra.sample_dpmpp_sde_gpu, samplers_extra.sample_dpmpp_2m_sde_gpu, samplers_extra.sample_dpmpp_2m_sde_heun_gpu, samplers_extra.sample_dpmpp_3m_sde_gpu, samplers_extra.sample_unipc, samplers_extra.sample_unipc_bh2):
        out = fn(toy_denoiser, torch.randn([1, 4, 8, 8]), sigmas4.clone(), extra_args={"seed": 12345}, disable=True)
        sde_gpu_ok.append(torch.isfinite(out).all().item())
    checks["DPM++ * SDE GPU and UniPC wrappers run cleanly on AlterSampler route"] = all(sde_gpu_ok)
    return checks


def run_processing_hook_checks():
    import types
    import torch
    import comfy.model_sampling
    from modules_forge import lora_hooks, sampling_host, sampling_link

    sys.path.insert(0, os.path.join(ROOT, "test"))
    import test_lora_hooks as toy

    class ModelSampling(comfy.model_sampling.ModelSamplingDiscrete, comfy.model_sampling.EPS):
        pass

    def objects():
        base, unet = toy.make_toy_base_model()
        base.model_sampling = ModelSampling(types.SimpleNamespace(sampling_settings={}))
        clip = types.SimpleNamespace(tokenize=lambda text: text, encode_from_tokens_scheduled=lambda text: [[torch.full([1, 2, 4], 1.0 if text else -1.0), {}]])
        made = types.SimpleNamespace(unet=unet, clip=clip, vae=types.SimpleNamespace(decode=lambda samples: samples.movedim(1, -1)))
        made.shallow_copy = lambda: types.SimpleNamespace(**vars(made))
        return made

    def processing(specs):
        p = types.SimpleNamespace(sd_model=types.SimpleNamespace(forge_objects=None, forge_objects_after_applying_lora=objects()), enable_hr=False, init_latent=None,
                                  batch_size=1, height=32, width=32, prompts=["a"], negative_prompts=[""], sampler_name="Euler", scheduler="Automatic", steps=4,
                                  refiner_checkpoint_info=None, cfg_scale=5.0, seed=1, seeds=[1], extra_generation_params={}, _lora_hook_specs=specs)
        return torch.stack(list(sampling_host.sample_processing(p, "nativo")))

    def native(specs):
        unet = objects().unet
        p = types.SimpleNamespace(_lora_hook_specs=specs, height=32, width=32)
        pos, neg = lora_hooks.apply_hooks_to_comfy_conds(p, [[torch.full([1, 2, 4], 1.0), {}]], [[torch.full([1, 2, 4], -1.0), {}]])
        sigmas = sampling_link.native_sigmas(unet.get_model_object("model_sampling"), "normal", 4, sampler="euler")
        return sampling_host.sample_native(unet, pos, neg, torch.zeros([1, 4, 4, 4]), seed=1, sampler="euler", steps=4, sigmas=sigmas, cfg=5.0, p=p)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "identity.safetensors")
        toy.save_identity_lora(path)

        def spec(**kwargs):
            return lora_hooks.LoraHookSpec(name="identity", filename=path, hook_group=lora_hooks.build_lora_hook_group(path, 1.0, 0.0), **kwargs)

        plain, hooked, masked = processing([]), processing([spec()]), processing([spec(mask_spec="left")])
        return {
            "sampling_host_mode nativo: a LoRA hook acts, as the native families hang it on the conds": not torch.equal(plain, hooked) and not torch.equal(hooked, masked),
            "sampling_host_mode nativo: same latent as sample_native with apply_hooks_to_comfy_conds, with and without mask=": (
                torch.equal(hooked, native([spec()])) and torch.equal(masked, native([spec(mask_spec="left")])) and torch.equal(plain, native([]))),
        }


def run_parallel_rows_multigpu_checks():
    import torch
    import comfy.conds
    from modules_forge import sampling_host

    seen = []

    def fake_executor(model, conds, x_in, timestep, model_options):
        seen.append((int(x_in.shape[0]), [float(c["cross_attn"].mean()) for c in (conds[0] or [])]))
        return [torch.full_like(x_in, sum(float(c["cross_attn"].mean()) for c in side)) if side else None for side in conds]

    x_in = torch.zeros((2, 4, 4, 4))
    t_in = torch.tensor([10.0, 20.0])
    opts = {"multigpu_clones": [object()]}

    # has_rows=True must STILL split _batch_row conds even when multigpu_clones is present (clasica#2)
    cond_rows = [
        {
            "cross_attn": torch.full((1, 2, 4), 3.0),
            "model_conds": {"c_crossattn": comfy.conds.CONDCrossAttn(torch.full((1, 2, 4), 3.0))},
            "_batch_row": 0,
        },
        {
            "cross_attn": torch.full((1, 2, 4), 7.0),
            "model_conds": {"c_crossattn": comfy.conds.CONDCrossAttn(torch.full((1, 2, 4), 7.0))},
            "_batch_row": 1,
        },
    ]
    out_split = sampling_host.parallel_rows_calc_cond_batch(fake_executor, None, [cond_rows, None], x_in, t_in, opts)
    split_calls = list(seen)

    seen.clear()
    cond_shared = [
        {
            "cross_attn": torch.full((2, 2, 4), 5.0),
            "model_conds": {"c_crossattn": comfy.conds.CONDCrossAttn(torch.full((2, 2, 4), 5.0))},
        }
    ]
    out_unsplit = sampling_host.parallel_rows_calc_cond_batch(fake_executor, None, [cond_shared, None], x_in, t_in, opts)
    unsplit_calls = list(seen)

    return {
        "clasica#2: parallel_rows_calc_cond_batch splits _batch_row conds even when multigpu_clones is in model_options": (
            split_calls == [(1, [3.0]), (1, [7.0])]
            and torch.equal(out_split[0][0:1], torch.full((1, 4, 4, 4), 3.0))
            and torch.equal(out_split[0][1:2], torch.full((1, 4, 4, 4), 7.0))
            and out_split[1] is None
        ),
        "clasica#2: parallel_rows_calc_cond_batch passes through unsplit with multigpu_clones when has_rows=False": (
            unsplit_calls == [(2, [5.0])]
            and torch.equal(out_unsplit[0], torch.full((2, 4, 4, 4), 5.0))
        ),
    }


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
        checks.update(run_sde_noise_checks())
        checks.update(run_native_sampler_checks())
        checks.update(run_processing_hook_checks())
        checks.update(run_parallel_rows_multigpu_checks())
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
