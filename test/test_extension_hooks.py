import contextlib
import importlib
import inspect
import io
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def toy_model_factory():
    import torch
    import comfy.model_base
    import comfy.supported_models

    class ToyDiT(torch.nn.Module):
        dtype = torch.float32

        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.5))

        def forward(self, x, t, context=None, **kwargs):
            return x * self.scale + context[:, 0, 0].reshape(-1, *[1] * (x.ndim - 1))

    def toy_model(config=comfy.supported_models.SD15, model_type=comfy.model_base.ModelType.EPS):
        model = comfy.model_base.BaseModel(config({"disable_unet_model_creation": True}), model_type, device=torch.device("cpu"))
        model.diffusion_model = ToyDiT()
        return model

    return toy_model


def node(**children):
    import torch

    module = torch.nn.Module()
    for name, child in children.items():
        module.add_module(name, child)
    return module


def native_checks():
    import torch
    import comfy.model_base
    import comfy.model_patcher
    import comfy.nested_tensor
    import comfy.patcher_extension
    import comfy.samplers
    import comfy.supported_models
    from modules import script_callbacks
    from modules_forge import sampling_host
    from modules_forge.comfy_recipes import lt_guider

    toy_model = toy_model_factory()
    cpu = torch.device("cpu")
    created = []

    class Recorded(sampling_host.NativeDenoiser):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

    add_wrapper = comfy.patcher_extension.add_wrapper_with_key

    def without_hooks(wrapper_type, key, *args, **kwargs):
        if key != "reforge_hooks":
            add_wrapper(wrapper_type, key, *args, **kwargs)

    pos, neg = ([[torch.full([1, 2, 4], v), {}]] for v in (1.0, -1.0))
    latent = torch.zeros([1, 4, 8, 8])
    noise = torch.randn([1, 4, 8, 8], generator=torch.Generator().manual_seed(1))
    sigmas = torch.tensor([14.6, 6.0, 3.0, 0.0])
    av_latent = comfy.nested_tensor.NestedTensor([torch.zeros([1, 128, 2, 2, 2]), torch.zeros([1, 8, 5, 16])])

    def toy_unet(*args):
        return comfy.model_patcher.ModelPatcher(toy_model(*args), cpu, cpu)

    def ltx_unet():
        return toy_unet(comfy.supported_models.LTXAV, comfy.model_base.ModelType.FLUX)

    def run(hooks=True, unet=None, **kwargs):
        options = dict(seed=12345, sampler="euler", steps=len(sigmas) - 1, sigmas=sigmas, cfg=5.0, noise=noise)
        options.update(kwargs)
        created.clear()
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(sampling_host, "NativeDenoiser", Recorded))
            if not hooks:
                stack.enter_context(mock.patch.object(comfy.patcher_extension, "add_wrapper_with_key", without_hooks))
            out = sampling_host.sample_native(toy_unet() if unet is None else unet, pos, neg, options.pop("latent", latent), **options)
        flat = torch.cat([t.flatten() for t in out.unbind()]) if out.is_nested else out
        return flat, created[0]

    checks = {}
    same = {}
    for sampler in ("euler", "euler_ancestral", "heun"):
        (hooked, denoiser), (plain, unhooked) = run(sampler=sampler), run(sampler=sampler, hooks=False)
        same[sampler] = torch.equal(hooked, plain) and hooked.abs().sum() > 0 and denoiser.step > 0 and unhooked.step == 0
    checks["no callback and no conditioning_modifiers: the reforge_hooks wrapper of CFGGuider runs every predict_noise and gives the latent without the wrapper, euler, euler_ancestral and heun"] = (
        all(same.values()) and run()[1].step == 3)
    checks["total_steps of params.denoiser doubles the steps for the samplers with the second_order option of the A1111 table, a sampler object keeps the steps"] = (
        {name for name in comfy.samplers.SAMPLER_NAMES if sampling_host.second_order(name)} == {"heun", "dpm_2", "dpm_2_ancestral", "dpmpp_2s_ancestral", "dpmpp_sde", "dpmpp_sde_gpu"}
        and [(d.steps, d.total_steps) for d in (run(sampler=name)[1] for name in ("euler", "heun"))] == [(3, 3), (3, 6)]
        and (lambda d: (d.steps, d.total_steps))(run(sampler=comfy.samplers.sampler_object("heun"))[1]) == (3, 3))

    def dual(unet):
        return lt_guider.dual_cfg_guider(unet, pos, neg, 3.0, 7.0)

    (hooked, denoiser), (plain, _) = (run(hooks=hooks, unet=ltx_unet(), latent=av_latent, noise=None, sigmas=None, steps=3, scheduler="simple", sampler="euler_ancestral", guider=dual)
                                      for hooks in (True, False))
    checks["no callback: the wrapper also covers a recipe guider (Guider_LTXAVDualCFG at 3 and 7 on a nested AV latent), same latent as without the wrapper"] = (
        torch.equal(hooked, plain) and hooked.abs().sum() > 0 and denoiser.step == 3)

    spy_log, log = [], []
    original_sampling_function = comfy.samplers.sampling_function

    def spy(model, x, timestep, uncond, cond, cond_scale, model_options={}, seed=None):
        out = original_sampling_function(model, x, timestep, uncond, cond, cond_scale, model_options=model_options, seed=seed)
        spy_log.append(types.SimpleNamespace(x=x, timestep=timestep, uncond=uncond, cond=cond, cond_scale=cond_scale, out=out))
        log.append("executor")
        return out

    seen = {"denoiser": [], "denoised": [], "after": [], "modifier": []}

    def on_denoiser(params):
        log.append("denoiser")
        params.x = params.x.clone()
        params.sigma = params.sigma * 1.0
        seen["denoiser"].append(types.SimpleNamespace(**vars(params), step=params.denoiser.step, steps=params.denoiser.steps, total_steps=params.denoiser.total_steps,
                                                      p=params.denoiser.p, inner_model=params.denoiser.inner_model))

    def on_denoised(params):
        log.append("denoised")
        seen["denoised"].append(types.SimpleNamespace(**vars(params)))

    def on_after(params):
        log.append("after")
        seen["after"].append(types.SimpleNamespace(**vars(params)))

    def modifier(model, x, sigma, uncond, cond, cond_scale, model_options, seed):
        log.append("modifier")
        seen["modifier"].append(types.SimpleNamespace(model=model, x=x, sigma=sigma, uncond=uncond, cond=cond, cond_scale=cond_scale, seed=seed))
        return model, x, sigma, uncond, cond, cond_scale, model_options, seed

    def registered(*callbacks, modifiers=()):
        script_callbacks.clear_callbacks()
        log.clear()
        spy_log.clear()
        for value in seen.values():
            value.clear()
        for register, callback in callbacks:
            register(callback)
        unet = toy_unet()
        if modifiers:
            unet.model_options["conditioning_modifiers"] = list(modifiers)
        return unet

    marker = object()
    all_hooks = ((script_callbacks.on_cfg_denoiser, on_denoiser), (script_callbacks.on_cfg_denoised, on_denoised), (script_callbacks.on_cfg_after_cfg, on_after))
    try:
        with mock.patch.object(comfy.samplers, "sampling_function", spy):
            out, denoiser = run(unet=registered(*all_hooks, modifiers=[modifier]), p=marker)
            first = seen["denoiser"]
            checks["order of every predict_noise as in CFGDenoiser.forward: on_cfg_denoiser, conditioning_modifiers, predict_noise of the guider, on_cfg_denoised, on_cfg_after_cfg"] = (
                log == ["denoiser", "modifier", "executor", "denoised", "after"] * 3)
            checks["params of on_cfg_denoiser: sampling_step 0, 0, 1 as shared.state.sampling_step on the A1111 route, total_sampling_steps the 3 steps of the sigmas, image_cond None"] = (
                [(s.sampling_step, s.total_sampling_steps) for s in first] == [(0, 3), (0, 3), (1, 3)] and all(s.image_cond is None for s in first))
            checks["params.denoiser with euler: step counts the predict_noise calls, steps and total_steps the steps of the sigmas, p from sample_native, inner_model the comfy model of the guider"] = (
                [(s.step, s.steps, s.total_steps) for s in first] == [(0, 3, 3), (1, 3, 3), (2, 3, 3)] and all(s.p is marker for s in first)
                and all(isinstance(s.inner_model, comfy.model_base.BaseModel) for s in first) and denoiser.step == 3)
            checks["text_cond and text_uncond are the processed conds of the guider, lists of comfy cond dicts"] = all(
                isinstance(s.text_cond, list) and isinstance(s.text_uncond, list) and "model_conds" in s.text_cond[0] and torch.equal(s.text_cond[0]["cross_attn"], pos[0][0])
                and torch.equal(s.text_uncond[0]["cross_attn"], neg[0][0]) for s in first)
            checks["x and sigma set by on_cfg_denoiser reach the modifiers and predict_noise, the modifiers get the conds of the guider, its cfg and model"] = all(
                m.x is s.x and m.sigma is s.sigma and e.x is s.x and e.timestep is s.sigma and m.cond is s.text_cond and m.uncond is s.text_uncond and m.cond_scale == 5.0
                and m.model is s.inner_model and m.seed == 12345 for s, m, e in zip(first, seen["modifier"], spy_log))
            checks["on_cfg_denoised gets the output of predict_noise, the step counters and the comfy model, on_cfg_after_cfg its x"] = all(
                d.x is e.out and a.x is e.out and (d.sampling_step, d.total_sampling_steps) == (s.sampling_step, 3) and d.inner_model is s.inner_model
                and (a.sampling_step, a.total_sampling_steps) == (s.sampling_step, 3) for s, d, a, e in zip(first, seen["denoised"], seen["after"], spy_log))

            def swap(model, x, sigma, uncond, cond, cond_scale, model_options, seed):
                seen["modifier"].append(types.SimpleNamespace(uncond=uncond, cond=cond, cond_scale=cond_scale))
                return model, x, sigma, cond, uncond, 2.0, model_options, seed

            run(unet=registered(all_hooks[0], modifiers=[swap]))
            first = seen["denoiser"]
            checks["a modifier that swaps the conds and sets the cfg changes them for its predict_noise only, the next step sees the conds and cfg of the guider again"] = (
                all(e.cond is s.text_uncond and e.uncond is s.text_cond and e.cond_scale == 2.0 for s, e in zip(first, spy_log))
                and all(m.cond_scale == 5.0 and m.cond is s.text_cond for s, m in zip(first, seen["modifier"]))
                and all(sampling_host.same_conds(s.text_cond, first[0].text_cond) for s in first) and len(spy_log) == 3)

            run(unet=registered(all_hooks[0]), sampler="heun")
            checks["params.denoiser with heun: step counts the 5 model evaluations and total_steps is 6, as SamplerData.total_steps of the A1111 route"] = (
                [(s.step, s.steps, s.total_steps) for s in seen["denoiser"]] == [(i, 3, 6) for i in range(5)])

            def swap_in_place(params):
                seen["denoiser"].append(types.SimpleNamespace(cond=params.text_cond[0], uncond=params.text_uncond[0]))
                if len(seen["denoiser"]) == 1:
                    params.text_cond[0], params.text_uncond[0] = params.text_uncond[0], params.text_cond[0]

            run(unet=registered((script_callbacks.on_cfg_denoiser, swap_in_place)))
            first = seen["denoiser"]
            checks["an in-place edit of text_cond and text_uncond in on_cfg_denoiser holds for that predict_noise only, as on the A1111 route"] = (
                spy_log[0].cond[0] is first[0].uncond and spy_log[0].uncond[0] is first[0].cond
                and all(s.cond is first[0].cond and s.uncond is first[0].uncond and e.cond[0] is s.cond for s, e in zip(first[1:], spy_log[1:])) and len(spy_log) == 3)

        def cfg_one(model, x, sigma, uncond, cond, cond_scale, model_options, seed):
            return model, x, sigma, uncond, cond, 1.0, model_options, seed

        modified, _ = run(unet=registered(modifiers=[cfg_one]))
        checks["a conditioning_modifier alone runs on the native route: cfg 1 from the modifier gives the latent of cfg 1"] = torch.equal(modified, run(cfg=1.0)[0]) and not torch.equal(modified, run()[0])

        def zero_denoised(params):
            params.x = torch.zeros_like(params.x)

        def record_after(params):
            seen["after"].append(params.x.abs().sum().item())

        run(unet=registered((script_callbacks.on_cfg_denoised, zero_denoised), (script_callbacks.on_cfg_after_cfg, record_after)))
        adopted = seen["after"] == [0.0] * 3

        def zero_after(params):
            params.x = torch.zeros_like(params.x)

        reported = []
        run(unet=registered((script_callbacks.on_cfg_after_cfg, zero_after)), callback=lambda step, x0, x, total: reported.append(x0.abs().sum().item()))
        checks["the x that on_cfg_denoised sets reaches on_cfg_after_cfg, the x of on_cfg_after_cfg replaces the denoised the sampler gets"] = adopted and reported == [0.0] * 3
    finally:
        script_callbacks.clear_callbacks()
    return checks


def a1111_checks():
    import torch
    from modules import prompt_parser, script_callbacks, sd_models, sd_samplers_cfg_denoiser, shared
    from modules_forge.unet_patcher import UnetPatcher

    cpu = torch.device("cpu")
    unet = UnetPatcher(toy_model_factory()(), cpu, cpu)
    unet.pre_run()
    wrap = types.SimpleNamespace(inner_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=unet)))

    class Denoiser(sd_samplers_cfg_denoiser.CFGDenoiser):
        @property
        def inner_model(self):
            return wrap

    def forward():
        denoiser = Denoiser(types.SimpleNamespace(sampler_extra_args={}, last_latent=None))
        denoiser.p = types.SimpleNamespace(is_hr_pass=False, seeds=[1], scripts=None, extra_generation_params={}, refiner_switch_at=None, refiner_checkpoint_info=None)
        denoiser.steps = denoiser.total_steps = 3
        return denoiser(x, sigma, uncond, cond, 5.0, 0.0, None)

    scheduled = prompt_parser.ScheduledPromptConditioning
    cond = prompt_parser.MulticondLearnedConditioning((1,), [[prompt_parser.ComposableScheduledPromptConditioning([scheduled(10, torch.full([2, 4], 1.0))])]])
    uncond = [[scheduled(10, torch.full([2, 4], -1.0))]]
    x = torch.randn([1, 4, 8, 8], generator=torch.Generator().manual_seed(2))
    sigma = torch.tensor([6.0])
    outputs, log, seen = [], [], []
    original = sd_samplers_cfg_denoiser.sampling_function

    def spy(*args, **kwargs):
        outputs.append(original(*args, **kwargs))
        log.append("sampling_function")
        return outputs[-1]

    def on_denoised(params):
        log.append("denoised")
        seen.append(types.SimpleNamespace(**vars(params)))

    def zero(params):
        params.x = torch.zeros_like(params.x)

    checks = {}
    model = types.SimpleNamespace(cond_stage_key="crossattn", sd_checkpoint_info=None)
    with mock.patch.object(sd_models.model_data, "sd_model", model), mock.patch.object(sd_models.model_data, "was_loaded_at_least_once", True), \
            mock.patch.object(sd_samplers_cfg_denoiser, "sampling_function", spy):
        script_callbacks.clear_callbacks()
        try:
            shared.state.sampling_step, shared.state.sampling_steps = 1, 3
            plain = forward()
            checks["A1111 route without callbacks: the denoised of CFGDenoiser.forward is the output of sampling_function, unchanged"] = (
                len(outputs) == 1 and torch.equal(plain, outputs[0]) and plain.abs().sum() > 0)
            script_callbacks.on_cfg_denoiser(lambda params: log.append("denoiser"))
            script_callbacks.on_cfg_denoised(on_denoised)
            script_callbacks.on_cfg_after_cfg(lambda params: log.append("after"))
            log.clear()
            recorded = forward()
            checks["A1111 route: on_cfg_denoised fires after sampling_function and before on_cfg_after_cfg, with its output, the step counters of shared.state and inner_model"] = (
                log == ["denoiser", "sampling_function", "denoised", "after"] and seen[0].x is outputs[-1] and torch.equal(recorded, plain)
                and (seen[0].sampling_step, seen[0].total_sampling_steps) == (1, 3) and seen[0].inner_model is wrap)
            script_callbacks.on_cfg_denoised(zero)
            checks["A1111 route: the x that on_cfg_denoised sets replaces the denoised"] = torch.equal(forward(), torch.zeros_like(plain))
        finally:
            script_callbacks.clear_callbacks()
    return checks


def patch_checks():
    import torch
    import comfy.lora
    import comfy.model_patcher
    import comfy_aimdo.host_buffer
    from modules_forge import unet_patcher
    from modules_forge.gguf import patcher as gguf_patcher
    from modules_forge.gguf.ops import move_patch_to_device

    cpu = torch.device("cpu")
    key = "diffusion_model.proj.weight"
    generator = torch.Generator().manual_seed(3)
    a, b = torch.randn(4, 4, generator=generator), torch.randn(4, 4, generator=generator)

    def root(gguf=False):
        module = node(diffusion_model=node(proj=torch.nn.Linear(4, 4)))
        if gguf:
            module.diffusion_model.gguf_type = "Q8_0"
        return module

    checks = {}
    results = {}
    with mock.patch.object(comfy_aimdo.host_buffer, "HostBuffer", lambda *args: object()):
        patchers = {
            "classic": comfy.model_patcher.ModelPatcher(root(), cpu, cpu),
            "dynamic": comfy.model_patcher.ModelPatcherDynamic(root(), torch.device("cuda", 0), cpu),
            "gguf": comfy.model_patcher.ModelPatcher(root(gguf=True), cpu, cpu),
        }
        for name, patcher in patchers.items():
            patcher = unet_patcher.UnetPatcher.from_model_patcher(patcher)
            keys = patcher.add_patches({key: (a,), "missing.weight": (a,)}, 0.5, filename="a.safetensors")
            clone = patcher.clone()
            clone.add_patches({key: (b,)}, 1.0, filename="b.safetensors")
            clone.add_patches({key: (b,)}, 0.25)
            base = patcher.model.diffusion_model.proj.weight.detach().clone()
            stripped = [p[:5] for p in clone.patches[key]]
            expected = comfy.lora.calculate_weight(stripped, base.clone(), key)
            results[name] = types.SimpleNamespace(
                type=type(patcher), keys=keys, own=patcher.patches[key], patches=clone.patches[key], expected=expected,
                weight=comfy.lora.calculate_weight(clone.patches[key], base.clone(), key),
                lowvram=comfy.model_patcher.LowVramPatch(key, clone.patches)(base.clone()),
                gguf=comfy.lora.calculate_weight(move_patch_to_device(clone.patches[key], cpu), base.clone(), key),
                shape=comfy.lora.calculate_shape(clone.patches[key], base, key), clone_tags=[p[5:] for p in clone.clone().patches[key]])

    checks["UnetPatcher.add_patches over a classic, a dynamic and a GGUF patcher: the classes of from_model_patcher"] = (
        results["classic"].type is unet_patcher.UnetPatcher and results["dynamic"].type is unet_patcher.DynamicUnetPatcher and results["gguf"].type is gguf_patcher.GGUFUnetPatcher)
    checks["add_patches(filename=) appends the file name as the 6th element of the new tuples only, without filename the tuple keeps its 5 elements, the keys it returns as comfy"] = all(
        r.keys == [key] and r.own == [(0.5, (a,), 1.0, None, None, "a.safetensors")]
        and [p[0] for p in r.patches] == [0.5, 1.0, 0.25] and [p[2:] for p in r.patches] == [(1.0, None, None, "a.safetensors"), (1.0, None, None, "b.safetensors"), (1.0, None, None)]
        and r.clone_tags == [("a.safetensors",), ("b.safetensors",), ()] for r in results.values())
    checks["the 6th element changes nothing for comfy: calculate_weight, LowVramPatch of dynamic VRAM, the GGUF move_patch_to_device path and calculate_shape"] = all(
        torch.equal(r.weight, r.expected) and torch.equal(r.lowvram, r.expected) and torch.equal(r.gguf, r.expected) and r.shape == torch.Size([4, 4])
        and not torch.equal(r.expected, torch.zeros_like(r.expected)) for r in results.values())

    out = io.StringIO()
    patcher = unet_patcher.UnetPatcher(root(), cpu, cpu)
    with contextlib.redirect_stdout(out):
        patcher.add_patches({key: (a,)}, online_mode=True)
        patcher.add_patches({key: (a,)}, online_mode=True, filename="c.safetensors")
        patcher.add_patches({key: (a,)}, online_mode=False)
    checks["online_mode=True prints once that reForge has no online LoRA and the patches still apply"] = (
        out.getvalue().count("Notice: reForge has no online") == 1 and len(patcher.patches[key]) == 3 and patcher.patches[key][1][5] == "c.safetensors")
    return checks


def networks_checks():
    import torch
    import comfy.lora
    import comfy.model_patcher
    from modules_forge.unet_patcher import UnetPatcher
    sys.path.insert(0, os.path.join(ROOT, "extensions-builtin", "Lora"))
    import networks

    cpu = torch.device("cpu")
    unet_key, clip_key = "diffusion_model.proj.weight", "clip_l.transformer.text_model.encoder.layers.0.mlp.fc1.weight"
    model = node(diffusion_model=node(proj=torch.nn.Linear(4, 4)))
    model.model_config = types.SimpleNamespace(unet_config={})
    text = node(clip_l=node(transformer=node(text_model=node(encoder=node(layers=torch.nn.ModuleList([node(mlp=node(fc1=torch.nn.Linear(4, 4)))]))))))

    class Clip:
        def __init__(self, patcher):
            self.patcher = patcher
            self.cond_stage_model = patcher.model

        def clone(self):
            return Clip(self.patcher.clone())

        def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
            return self.patcher.add_patches(patches, strength_patch, strength_model)

    generator = torch.Generator().manual_seed(4)

    def lora():
        tensors = {}
        for prefix in ("lora_unet_proj", "lora_te_text_model_encoder_layers_0_mlp_fc1"):
            tensors[prefix + ".lora_up.weight"] = torch.randn(4, 2, generator=generator)
            tensors[prefix + ".lora_down.weight"] = torch.randn(2, 4, generator=generator)
        return tensors

    first, second = lora(), lora()
    unet, clip = UnetPatcher(model, cpu, cpu), Clip(comfy.model_patcher.ModelPatcher(text, cpu, cpu))
    original = networks.load_lora_for_models

    def lora_block_weight(model, clip, lora, strength_model, strength_clip, filename="default"):
        # the wrapper of LoRA Block Weight: the 6th argument goes on positionally
        return original(model, clip, lora, strength_model, strength_clip, filename)

    unet_a, clip_a = networks.load_lora_for_models(unet, clip, first, 1.0, 0.5, filename="/loras/a.safetensors")
    unet_b, clip_b = lora_block_weight(unet_a, clip_a, second, 0.8, 0.3, filename="/loras/b.safetensors")
    weight = model.diffusion_model.proj.weight.detach()
    expected = weight + first["lora_unet_proj.lora_up.weight"] @ first["lora_unet_proj.lora_down.weight"] + 0.8 * second["lora_unet_proj.lora_up.weight"] @ second["lora_unet_proj.lora_down.weight"]
    checks = {
        "networks.load_lora_for_models(filename=): comfy's load_lora_for_models without lora_metadata, the new tuples of the UNet and the CLIP get the file name": (
            [p[5:] for p in unet_b.patches[unet_key]] == [("/loras/a.safetensors",), ("/loras/b.safetensors",)]
            and [p[5:] for p in clip_b.patcher.patches[clip_key]] == [("/loras/a.safetensors",), ("/loras/b.safetensors",)]
            and [p[0] for p in clip_b.patcher.patches[clip_key]] == [0.5, 0.3] and [p[0] for p in unet_b.patches[unet_key]] == [1.0, 0.8]
            and all("lora_metadata" not in x.attachments for x in (unet_a, unet_b, clip_a.patcher, clip_b.patcher))
            and len(unet.patches) == 0 and [p[5:] for p in unet_a.patches[unet_key]] == [("/loras/a.safetensors",)]),
        "networks.load_lora_for_models: the weight with the two tagged LoRAs is W + B A of each with its strength": torch.allclose(
            comfy.lora.calculate_weight(unet_b.patches[unet_key], weight.clone(), unet_key), expected, atol=1e-5),
        "networks.load_lora_for_models without filename leaves the 5 elements of comfy": all(len(p) == 5 for p in networks.load_lora_for_models(unet, None, first, 1.0, 0)[0].patches[unet_key]),
        "load_networks passes the file name of the LoRA as filename": "lora_sd, strength_model, strength_clip, filename=filename)" in inspect.getsource(networks.load_networks),
    }
    return checks


def refiner_checks():
    import torch
    from modules import processing, sd_models, sd_samplers_cfg_denoiser, sd_samplers_common, shared
    from modules_forge import torch_compile
    from modules_forge.forge_loader import ForgeSD
    from modules_forge.unet_patcher import UnetPatcher

    cpu = torch.device("cpu")

    def make_model(name):
        base = toy_model_factory()()
        unet = UnetPatcher(base, cpu, cpu)
        objects = ForgeSD(unet, None, None, None)
        info = types.SimpleNamespace(short_title=name)
        return types.SimpleNamespace(
            sd_checkpoint_info=info,
            forge_objects=objects,
            forge_objects_after_applying_lora=objects.shallow_copy(),
            forge_objects_original=objects.shallow_copy(),
            is_sdxl=False,
        )

    base_model = make_model("base")
    refiner_model = make_model("refiner")
    x = torch.randn((1, 4, 4, 4), generator=torch.Generator().manual_seed(9))
    x_before = x.clone()
    seen = {}

    class MockScripts:
        def process_before_every_sampling(self, p, x, noise, c, uc):
            seen["hook_args"] = (p, x, noise, c, uc)
            patched = p.sd_model.forge_objects.unet.clone()
            patched.test_marker = "patched_on_refiner"
            p.sd_model.forge_objects.unet = patched
            seen["patched_unet"] = patched
            p.modified_noise = torch.ones_like(x)

    sampler = types.SimpleNamespace(
        sampler_extra_args={},
        last_latent=None,
        model_wrap=types.SimpleNamespace(inner_model=base_model),
        model=base_model,
        unet=base_model.forge_objects.unet,
    )

    class Denoiser(sd_samplers_cfg_denoiser.CFGDenoiser):
        @property
        def inner_model(self):
            return types.SimpleNamespace(inner_model=sd_models.model_data.get_sd_model())

    denoiser = Denoiser(sampler)
    denoiser.step = 2
    denoiser.total_steps = 4

    c_val, uc_val = [["cond"]], [["uncond"]]
    p = types.SimpleNamespace(
        sd_model=base_model,
        refiner_switch_at=0.5,
        refiner_checkpoint_info=refiner_model.sd_checkpoint_info,
        enable_hr=False,
        is_hr_pass=False,
        disable_extra_networks=True,
        extra_network_data={},
        extra_generation_params={},
        scripts=MockScripts(),
        modified_noise=None,
        get_token_merging_ratio=lambda for_hr=False: 0.0,
        setup_conds=lambda: seen.setdefault("setup_conds", True),
        get_conds=lambda: (c_val, uc_val),
    )
    denoiser.p = p

    def fake_reload(info=None, **kwargs):
        sd_models.model_data.sd_model = refiner_model
        p.sd_model = refiner_model

    prepared = []

    with mock.patch.object(sd_models.model_data, "sd_model", base_model), \
            mock.patch.object(sd_models.model_data, "loaded_sd_models", [base_model, refiner_model]), \
            mock.patch.object(sd_models, "reload_model_weights", fake_reload), \
            mock.patch.object(sd_samplers_common, "sampling_cleanup", lambda unet: seen.setdefault("cleaned", unet)), \
            mock.patch.object(sd_samplers_common, "sampling_prepare", lambda unet, x=None: prepared.append((unet, x))), \
            mock.patch.object(torch_compile, "reconcile", lambda *a, **kw: None), \
            mock.patch.object(processing, "apply_token_merging", lambda m, ratio: seen.setdefault("tome", (m, ratio))), \
            mock.patch.dict(shared.opts.data, {"refiner_switch_by_sample_steps": True}):
        switched = sd_samplers_common.apply_refiner(denoiser, x)

    patched_unet = seen.get("patched_unet")

    import importlib.util
    cn_root = os.path.join(ROOT, "extensions-builtin", "sd_forge_controlnet")
    ipa_root = os.path.join(ROOT, "extensions-builtin", "sd_forge_ipadapter")
    legacy_root = os.path.join(ROOT, "extensions-builtin", "forge_legacy_preprocessors")
    for ext_dir in (cn_root, ipa_root, legacy_root):
        if ext_dir not in sys.path:
            sys.path.insert(0, ext_dir)

    cn_spec = importlib.util.spec_from_file_location("cn_script_refiner_test", os.path.join(cn_root, "scripts", "controlnet.py"))
    cn_mod = importlib.util.module_from_spec(cn_spec)
    cn_spec.loader.exec_module(cn_mod)

    ipa_spec = importlib.util.spec_from_file_location("ipa_script_refiner_test", os.path.join(ipa_root, "scripts", "forge_ipadapter.py"))
    ipa_mod = importlib.util.module_from_spec(ipa_spec)
    ipa_spec.loader.exec_module(ipa_mod)

    class DummySDXLBase(type(toy_model_factory()())):
        pass

    class DummySDXLRefiner(type(toy_model_factory()())):
        pass

    def make_typed_model(name, cls):
        base = cls.__new__(cls)
        base.__dict__.update(toy_model_factory()().__dict__)
        unet = UnetPatcher(base, cpu, cpu)
        objects = ForgeSD(unet, None, None, None)
        return types.SimpleNamespace(
            sd_checkpoint_info=types.SimpleNamespace(short_title=name),
            forge_objects=objects,
            forge_objects_after_applying_lora=objects.shallow_copy(),
            forge_objects_original=objects.shallow_copy(),
            is_sdxl=True,
        )

    sdxl_base = make_typed_model("sdxl_base", DummySDXLBase)
    sdxl_base_same = make_typed_model("sdxl_base_same", DummySDXLBase)
    sdxl_refiner = make_typed_model("sdxl_refiner", DummySDXLRefiner)

    cn_script = cn_mod.ControlNetForForgeOfficial()
    cn_calls = []

    class DummyPrep:
        name = "dummy_prep"
        use_soft_projection_in_hr_fix = False

        def process_before_every_sampling(self, proc, cond, mask, *a, **kw):
            return cond, mask

    class DummyCNModel:
        def process_before_every_sampling(self, proc, cond, mask, *a, **kw):
            cn_calls.append(proc.sd_model.sd_checkpoint_info.short_title)

    cn_params = cn_mod.ControlNetCachedParameters()
    cn_params.preprocessor = DummyPrep()
    cn_params.model = DummyCNModel()
    cn_params.unet_model_class = DummySDXLBase
    cn_params.control_cond = torch.zeros((1, 3, 4, 4))
    cn_params.control_mask = None
    cn_unit = cn_mod.ControlNetUnit(enabled=True, model="cn_model")

    p_cn_same = types.SimpleNamespace(sd_model=sdxl_base_same, is_hr_pass=False, batch_size=1, iteration=0)
    cn_script.process_unit_before_every_sampling(p_cn_same, cn_unit, cn_params)

    p_cn_diff = types.SimpleNamespace(sd_model=sdxl_refiner, is_hr_pass=False, batch_size=1, iteration=0)
    cn_script.process_unit_before_every_sampling(p_cn_diff, cn_unit, cn_params)

    ipa_patcher = ipa_mod.IPAdapterPatcher({"image_proj": {}, "ip_adapter": {"k": torch.zeros(1)}}, "ip-adapter.safetensors")
    ipa_patcher.strength = 0.8
    ipa_patcher.start_percent = 0.0
    ipa_patcher.end_percent = 1.0
    ipa_patcher.positive_advanced_weighting = None
    ipa_patcher.process_after_running_preprocessors(types.SimpleNamespace(sd_model=sdxl_base), None)

    ipa_calls = []
    def fake_ipadapter_apply(**kw):
        ipa_calls.append(kw["model"])
        return (kw["model"],)

    p_ipa_same = types.SimpleNamespace(sd_model=sdxl_base_same)
    p_ipa_diff = types.SimpleNamespace(sd_model=sdxl_refiner)
    with mock.patch.object(ipa_mod, "opIPAdapterApply", side_effect=fake_ipadapter_apply):
        ipa_patcher.process_before_every_sampling(p_ipa_same, {"embeds": torch.zeros(1)}, None)
        ipa_patcher.process_before_every_sampling(p_ipa_diff, {"embeds": torch.zeros(1)}, None)

    return {
        "apply_refiner runs process_before_every_sampling, updates sampler.unet and sampling_prepare even with both models cached, and clears modified_noise without overwriting x": (
            switched is True
            and patched_unet is not None
            and prepared == [(patched_unet, x)]
            and sampler.unet is patched_unet
            and sampler.model is refiner_model
            and sampler.model_wrap.inner_model is refiner_model
            and p.modified_noise is None
            and torch.equal(x, x_before)
            and seen.get("hook_args") == (p, x, x, c_val, uc_val)
            and seen.get("setup_conds") is True
            and seen.get("tome") == (refiner_model, 0.0)
        ),
        "ControlNet and IP-Adapter run on matching refiner UNet class and skip with notice on mismatched UNet class": (
            cn_calls == ["sdxl_base_same"]
            and not hasattr(p_cn_same, "native_notices")
            and getattr(p_cn_diff, "native_notices", set()) == {"ControlNet cn_model: loaded for DummySDXLBase, skipped on sdxl_refiner"}
            and len(ipa_calls) == 1
            and not hasattr(p_ipa_same, "native_notices")
            and getattr(p_ipa_diff, "native_notices", set()) == {"IP-Adapter ip-adapter.safetensors: loaded for DummySDXLBase, skipped on sdxl_refiner"}
        ),
    }


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = {}
        checks.update(native_checks())
        checks.update(a1111_checks())
        checks.update(patch_checks())
        checks.update(networks_checks())
        checks.update(refiner_checks())
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_extension_hooks():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
