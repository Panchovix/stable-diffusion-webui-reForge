import importlib
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cheald_calculate_weight(m, step, max_steps, step_offset=2):
    # calculate_weight of cheald/sd-webui-loractl, loractl/lib/utils.py
    if isinstance(m, list):
        if m[1][-1] <= 1.0:
            if max_steps > 0:
                step = (step) / (max_steps - step_offset)
            else:
                step = 1.0
        else:
            step = step
        v = np.interp(step, m[1], m[0])
        return v
    else:
        return m


def neo_parse_schedule(syntax):
    # LoRAControl._parse_schedule of Forge Neo, extensions-builtin/sd_forge_lora_schedule/scripts/control.py:33
    return [tuple(map(float, chunk.split("@"))) for chunk in syntax.split(",")]


def neo_weight(schedule, t):
    # the loop of LoRAControl.adjust_lora of Forge Neo, extensions-builtin/sd_forge_lora_schedule/scripts/control.py:78-88
    if schedule[-1][1] <= t:
        w = schedule[-1][0]
    else:
        for i in range(len(schedule) - 1):
            w1, t1 = schedule[i]
            w2, t2 = schedule[i + 1]

            if t1 <= t < t2:
                ratio = (t - t1) / (t2 - t1)
                w = w1 + (w2 - w1) * ratio
                break
    return w


def parser_checks():
    from modules.extra_networks import ExtraNetworkParams, parse_prompt
    from modules_forge import lora_hooks

    def cheald(value):
        value = lora_hooks.parse_weight(value) if isinstance(value, str) else value
        return [list(value.ws), list(value.ts)] if isinstance(value, lora_hooks.StepCurve) else value

    def at(value, step, total):
        value = lora_hooks.parse_weight(value)
        return value.weight(step, total) if isinstance(value, lora_hooks.StepCurve) else value

    def weights(tag):
        return {k: cheald(v) for k, v in lora_hooks.resolve_weights(ExtraNetworkParams(tag.split(":"))).items()}

    def tag(text):
        return parse_prompt(text)[1]["lora"][0]

    def pass_weights(text, hr=False):
        te, unet = lora_hooks.pass_weights(tag(text), hr)
        return te, cheald(unet)

    checks = {}
    # test/tests.py of cheald/sd-webui-loractl
    checks["loractl vectors: sorted_positions, with ',' and ';'"] = (
        cheald("1") == 1.0
        and cheald("1@0,0.5@3,1@6") == [[1.0, 0.5, 1.0], [0.0, 3.0, 6.0]]
        and cheald("0.5@3,1@6,1@0") == [[1.0, 0.5, 1.0], [0.0, 3.0, 6.0]]
        and cheald("0.5@0,0.5@0.5,0@1") == [[0.5, 0.5, 0.0], [0.0, 0.5, 1.0]]
        and cheald("1@0;0.5@3;1@6") == [[1.0, 0.5, 1.0], [0.0, 3.0, 6.0]])
    checks["loractl vectors: calculate_weight of a bare weight, absolute steps and an implicit step 0"] = (
        [at("1.0", s, 30) for s in (0, 15, 30)] == [1.0, 1.0, 1.0]
        and [at("0.75@0;0.5@3;1@6", s, 30) for s in (0, 3, 6, 9)] == [0.75, 0.5, 1.0, 1.0]
        and [at("0.5@5,1.0@10", s, 30) for s in (0, 5, 8, 15)] == [0.5, 0.5, 0.8, 1.0])
    curve = [[0.5, 1.0], [0.0, 1.0]]
    checks["loractl vectors: params_to_weights, te cascades to unet and hires, unet=, hr=, hrte="] = (
        weights("loraname:1.0") == {"te": 1.0, "unet": 1.0, "hrte": 1.0, "hrunet": 1.0}
        and weights("loraname:0.5@0,1@1:hr=0.6") == {"te": curve, "unet": curve, "hrte": 0.6, "hrunet": 0.6}
        and weights("loraname:te=0.5@0,1@1") == {"te": curve, "unet": curve, "hrte": curve, "hrunet": curve}
        and weights("loraname:unet=0.5@0,1@1") == {"te": 1.0, "unet": curve, "hrte": 1.0, "hrunet": curve}
        and weights("loraname:unet=0.5@0,1@1:hrte=0.5") == {"te": 1.0, "unet": curve, "hrte": 0.5, "hrunet": curve}
        and weights("loraname:hr=0.6:hrte=0.5") == {"te": 1.0, "unet": 1.0, "hrte": 0.5, "hrunet": 0.6}
        and weights("loraname:0.8@0.15,0@0.3:hr=0") == {"te": [[0.8, 0.0], [0.15, 0.3]], "unet": [[0.8, 0.0], [0.15, 0.3]], "hrte": 0.0, "hrunet": 0.0})

    fractions = ("0@0,1@1", "1@0,0@1", "0@0,1@0.5", "0.2@0.3,1@0.6,0.4@0.9", "1~0;0~0.75")
    checks["fraction curves follow calculate_weight of loractl, x = step / (steps - 2), at every step of 4, 8, 20 and 30 steps"] = all(
        at(text, s, n) == cheald_calculate_weight(cheald(text), s, n) for text in fractions for n in (4, 8, 20, 30) for s in range(n))
    checks["0@0,1@1 at 8 steps: 0, 1/6, ..., 5/6, 1, 1"] = [at("0@0,1@1", s, 8) for s in range(8)] == [float(np.interp(s / 6, [0, 1], [0, 1])) for s in range(6)] + [1.0, 1.0]
    checks["'~' marks the step as '@', a last t above 1 makes every t an absolute step"] = (
        cheald("0~0,1~4") == cheald("0@0,1@4") == [[0.0, 1.0], [0.0, 4.0]]
        and [at("0~0,1~4", s, 8) for s in range(8)] == [0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0]
        and [at("0@0.5,1@10", s, 30) for s in (0, 5, 10, 20)] == [0.0, float(np.interp(5, [0.5, 10], [0, 1])), 1.0, 1.0])

    neo_curves = ("[0@0,1@1]", "[1@0,0@1]", "[1@0,0@0.25]", "[0@0,0.5@0.5,1@1]", "[1@0, 0.2@0.6, 0.9@0.9]")
    checks["Forge Neo [w@t,...]: the loop of control.py with t = step / steps, at every step of 1, 8, 20 and 30 steps"] = all(
        math.isclose(at(text, s, n), neo_weight(neo_parse_schedule(text[1:-1].replace(" ", "")), s / n), rel_tol=0, abs_tol=1e-12)
        for text in neo_curves for n in (1, 8, 20, 30) for s in range(n))
    try:
        neo_weight(neo_parse_schedule("0.5@0.3,1@1"), 0.1)
        neo_raises = False
    except UnboundLocalError:
        neo_raises = True
    checks["a first point after t = 0 holds its weight before it, where Forge Neo raises and #199 used 0"] = (
        neo_raises and at("[0.5@0.3,1@1]", 0, 10) == 0.5 and at("0.5@0.3,1@1", 0, 10) == 0.5)
    checks["a point without @t takes t = 1 as in loractl, the points sort by t"] = cheald("1,0@0.5") == [[0.0, 1.0], [0.5, 1.0]] and cheald("[1@1,0@0]") == [[0.0, 1.0], [0.0, 1.0]]
    malformed = []
    for text in ("", "[]", "0@0@1", "0@0,a@1", "[0@0,1@1"):
        try:
            lora_hooks.parse_weight(text)
        except ValueError:
            malformed.append(text)
    checks["empty and malformed weights raise ValueError"] = len(malformed) == 5
    checks["the curves print in their syntax"] = (
        str(lora_hooks.parse_weight("0@0;1@1")) == "0@0,1@1" and str(lora_hooks.parse_weight("[0@0, 1@1]")) == "[0@0,1@1]"
        and str(lora_hooks.parse_weight("0.5~0.3,1")) == "0.5@0.3,1@1")

    steps = {text: lora_hooks.has_step_weights(tag(text)) for text in (
        "<lora:x:0.8>", "<lora:x:0.8:0.5>", "<lora:x:1:start=0.5>", "<lora:x:0.8:te=0.5:dyn=4>",
        "<lora:x:0@0,1@1>", "<lora:x:[0@0,1@1]>", "<lora:x:0.8:0@0,1@1>", "<lora:x:0.8:unet=0~0,1~4>", "<lora:x:0.8:hr=0.5>", "<lora:x:hrunet=0.5>")}
    checks["a tag takes the step schedules with @, ~ or [ in a weight or with hr=, hrte= or hrunet=, the A1111 tags do not"] = (
        [v for v in steps.values()] == [False] * 4 + [True] * 6)
    ramp, neo = [[0.0, 1.0], [0.0, 1.0]], lora_hooks.parse_weight("[0@0,1@1]")
    checks["te and unet of each pass: the text encoder takes w(0) of a curve, a constant curve is its number"] = (
        pass_weights("<lora:x:0.8:0.5>") == (0.8, 0.5)
        and pass_weights("<lora:x:0@0,1@1>") == (0.0, ramp)
        and lora_hooks.pass_weights(tag("<lora:x:[0@0,1@1]>")) == (0.0, neo)
        and pass_weights("<lora:x:0.8:[0@0,1@1]>") == (0.8, ramp)
        and pass_weights("<lora:x:1:unet=0@0,1@1>") == (1.0, ramp)
        and pass_weights("<lora:x:te=0.5@0,1@1>") == (0.5, [[0.5, 1.0], [0.0, 1.0]])
        and [pass_weights(x) for x in ("<lora:x:1@0,1@1>", "<lora:x:0.8@0,0.8@1>", "<lora:x:[1@0,1@1]>", "<lora:x:[0.8]>")] == [(1.0, 1.0), (0.8, 0.8), (1.0, 1.0), (0.8, 0.8)]
        and [pass_weights("<lora:x:1:hr=0@0,1@1>", hr) for hr in (False, True)] == [(1.0, 1.0), (0.0, ramp)]
        and [pass_weights("<lora:x:0.8:hr=0.5>", hr) for hr in (False, True)] == [(0.8, 0.8), (0.5, 0.5)]
        and pass_weights("<lora:x:unet=0@0,1@1:hrte=0.5>", True) == (0.5, ramp))
    return checks


def toy_unet(weight=None):
    import torch
    import comfy.model_base
    import comfy.supported_models
    from modules_forge.unet_patcher import UnetPatcher

    class ToyDiT(torch.nn.Module):
        dtype = torch.float32

        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Conv2d(4, 4, 1, bias=False)
            with torch.no_grad():
                self.proj.weight.copy_(torch.zeros(4, 4, 1, 1) if weight is None else weight)

        def forward(self, x, t, context=None, **kwargs):
            self.seen.append(float(self.proj.weight[0, 0, 0, 0]))
            return self.proj(x) + context[:, 0, 0].reshape(-1, *[1] * (x.ndim - 1))

    cpu = torch.device("cpu")
    model = comfy.model_base.BaseModel(comfy.supported_models.SD15({"disable_unet_model_creation": True}), comfy.model_base.ModelType.EPS, device=cpu)
    model.diffusion_model = ToyDiT()
    model.diffusion_model.seen = []
    return UnetPatcher(model, cpu, cpu)


def save_lora(path, up, down):
    import safetensors.torch
    import torch

    safetensors.torch.save_file({"lora_unet_proj.lora_down.weight": down, "lora_unet_proj.lora_up.weight": up, "lora_unet_proj.alpha": torch.tensor(float(down.shape[0]))}, path)


def native_route(unet, specs, sampler="euler", steps=8):
    import torch
    import types
    from modules_forge import lora_hooks, sampling_host, sampling_link

    p = types.SimpleNamespace(_lora_hook_specs=specs, height=64, width=64)
    pos, neg = lora_hooks.apply_hooks_to_comfy_conds(p, [[torch.full([1, 2, 4], 1.0), {}]], [[torch.full([1, 2, 4], -1.0), {}]])
    sigmas = sampling_link.native_sigmas(unet.get_model_object("model_sampling"), "normal", steps, sampler=sampler)
    return sampling_host.sample_native(unet, pos, neg, torch.zeros([1, 4, 8, 8]), seed=7, sampler=sampler, steps=steps, sigmas=sigmas, cfg=5.0, p=p)


def processing_route(unet, specs, sampler="euler", steps=8):
    import types
    import torch
    from modules_forge import sampling_host

    clip = types.SimpleNamespace(tokenize=lambda text: text, encode_from_tokens_scheduled=lambda text: [[torch.full([1, 2, 4], 1.0 if text else -1.0), {}]])
    objects = types.SimpleNamespace(unet=unet, clip=clip, vae=types.SimpleNamespace(decode=lambda samples: samples.movedim(1, -1)))
    objects.shallow_copy = lambda: types.SimpleNamespace(**vars(objects))
    p = types.SimpleNamespace(sd_model=types.SimpleNamespace(forge_objects=None, forge_objects_after_applying_lora=objects), enable_hr=False, init_latent=None,
                              batch_size=1, height=64, width=64, prompts=["a"], negative_prompts=[""], sampler_name={"euler": "Euler", "heun": "Heun"}[sampler],
                              scheduler="Automatic", steps=steps, refiner_checkpoint_info=None, cfg_scale=5.0, seed=7, seeds=[7], extra_generation_params={},
                              _lora_hook_specs=specs)
    return torch.stack(list(sampling_host.sample_processing(p, "nativo")))


def a1111_route(unet, specs, sampler="euler", steps=8):
    import types
    import torch
    from unittest import mock
    from comfy.k_diffusion import sampling as k_sampling
    from modules import prompt_parser, sd_models, sd_samplers_cfg_denoiser, sd_samplers_common
    from modules_forge import forge_sampler, lora_hooks, sampling_host, sampling_link

    unet = lora_hooks.install_on_unet(unet, specs)
    wrap = types.SimpleNamespace(inner_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=unet)))

    class Denoiser(sd_samplers_cfg_denoiser.CFGDenoiser):
        @property
        def inner_model(self):
            return wrap

    p = types.SimpleNamespace(is_hr_pass=False, seeds=[7], scripts=None, extra_generation_params={}, refiner_switch_at=None, refiner_checkpoint_info=None,
                              rng=None, _lora_hook_specs=specs)
    scheduled = prompt_parser.ScheduledPromptConditioning
    cond = prompt_parser.MulticondLearnedConditioning((1,), [[prompt_parser.ComposableScheduledPromptConditioning([scheduled(steps, torch.full([2, 4], 1.0))])]])
    sigmas = sampling_link.native_sigmas(unet.get_model_object("model_sampling"), "normal", steps, sampler=sampler)
    x = torch.randn([1, 4, 8, 8], generator=torch.Generator().manual_seed(7)) * sigmas[0]
    model = types.SimpleNamespace(cond_stage_key="crossattn", sd_checkpoint_info=None, model=types.SimpleNamespace())
    with mock.patch.object(sd_models.model_data, "sd_model", model), mock.patch.object(sd_models.model_data, "was_loaded_at_least_once", True):
        a1111 = sd_samplers_common.Sampler(getattr(k_sampling, "sample_" + sampler))
        a1111.config, a1111.p, a1111.model_wrap = types.SimpleNamespace(total_steps=lambda n: n), p, wrap
        a1111.model_wrap_cfg = Denoiser(a1111)
        a1111.model_wrap_cfg.p = p
        a1111.sampler_extra_args = {"cond": cond, "uncond": [[scheduled(steps, torch.full([2, 4], -1.0))]], "cond_scale": 5.0, "s_min_uncond": 0.0, "image_cond": None}
        forge_sampler.sampling_prepare(unet, x)
        try:
            return a1111.launch_sampling(steps, lambda: sampling_host.sample_a1111(a1111, unet, x, sigmas, {"sigmas": sigmas}, seed=7))
        finally:
            forge_sampler.sampling_cleanup(unet)


def mechanism_checks():
    import types
    from unittest import mock
    import torch
    import comfy.lora
    from modules import script_callbacks
    from modules_forge import lora_hooks

    checks = {}
    curve = lora_hooks.parse_weight("0@0,1@1")
    group = lora_hooks.StepScheduleKeyframeGroup(curve)
    reported = [group.prepare_current_keyframe(None, {})]
    group.set_step(0, 8)
    reported.append(group.prepare_current_keyframe(None, {}))
    group.set_step(3, 8)
    reported += [group.prepare_current_keyframe(None, {}), group.prepare_current_keyframe(None, {}), group.strength]
    group.reset()
    clone = group.clone()
    checks["StepScheduleKeyframeGroup: strength is the weight of the step, one change reported per new weight, reset goes back to w(0), clone keeps the class and the curve"] = (
        reported == [True, False, True, False, 0.5] and group.strength == 0.0 and group.prepare_current_keyframe(None, {})
        and type(clone) is lora_hooks.StepScheduleKeyframeGroup and clone.curve is curve)

    with tempfile.TemporaryDirectory() as tmp:
        identity, rnd = os.path.join(tmp, "identity.safetensors"), os.path.join(tmp, "random.safetensors")
        save_lora(identity, torch.eye(4).view(4, 4, 1, 1), torch.eye(4).view(4, 4, 1, 1))
        g = torch.Generator().manual_seed(0)
        save_lora(rnd, torch.randn(4, 2, 1, 1, generator=g), torch.randn(2, 4, 1, 1, generator=g))
        base_weight = torch.randn(4, 4, 1, 1, generator=torch.Generator().manual_seed(1))

        def spec(path, text):
            return lora_hooks.LoraHookSpec(name=os.path.basename(path), filename=path,
                                           hook_group=lora_hooks.build_lora_hook_group(path, 1.0, 0.0, curve=lora_hooks.parse_weight(text)))

        def static(route, strength):
            unet = toy_unet(base_weight).clone()
            unet.add_patches(comfy.lora.load_lora(lora_hooks.load_lora_state_dict(rnd), comfy.lora.model_lora_keys_unet(unet.model, {})), strength)
            return route(unet, [])

        steps_seen = []
        script_callbacks.clear_callbacks()
        try:
            plain = native_route(toy_unet(base_weight), [])
            script_callbacks.on_cfg_denoiser(lora_hooks.on_cfg_denoiser)
            checks["native route: on_cfg_denoiser of the schedules registered without a LoRA schedule gives the latent without callbacks"] = torch.equal(plain, native_route(toy_unet(base_weight), []))
            keyframed = lora_hooks.LoraHookSpec(name="keyframed", filename=rnd, hook_group=lora_hooks.build_lora_hook_group(rnd, 1.0, 0.0, keyframes=[(0.0, 1.0), (0.5, 0.5)]))
            fired = []
            with mock.patch.object(script_callbacks, "cfg_denoiser_callback", side_effect=lambda params: fired.append(params.denoiser.steps_done)):
                for specs in ([], [keyframed], [spec(rnd, "0@0,1@1")]):
                    fired.append(None)
                    native_route(toy_unet(base_weight), specs)
            checks["native route: with only on_cfg_denoiser of the schedules registered the wrapper keeps the path without callbacks unless a LoRA has a step schedule"] = (
                fired == [None, None, None, 0, 1, 2, 3, 4, 5, 6, 7])
            script_callbacks.on_cfg_denoiser(lambda params: steps_seen.append((params.sampling_step, params.denoiser.steps_done)))

            for route_name, route in (("native", native_route), ("A1111", a1111_route), ("sampling_host_mode nativo", processing_route)):
                seen, restored = {}, True
                for text in ("0@0,1@1", "[0@0,1@1]", "1@0,0@1", "0.5@0.3,1@1", "0~0,1~4"):
                    for sampler in ("euler", "heun"):
                        unet = toy_unet()
                        steps_seen.clear()
                        route(unet, [spec(identity, text)], sampler)
                        seen[text, sampler] = (unet.model.diffusion_model.seen, list(steps_seen))
                        restored = restored and not unet.model.diffusion_model.proj.weight.any()
                # the patched weight is fp32
                ws = {text: [torch.tensor(lora_hooks.parse_weight(text).weight(s, 8)).float().item() for s in range(8)] for text, _ in seen}
                euler = [0, 1, 2, 3, 4, 5, 6, 7]
                heun = [0] + [s for s in range(1, 8) for _ in (0, 1)]
                checks[f"{route_name} route: the forward sees w(s, steps) with s the steps the sampler reported, every model evaluation of euler and of heun, whose second evaluation follows the report"] = all(
                    got == [ws[text][s] for s in (euler if sampler == "euler" else heun)] for (text, sampler), (got, _) in seen.items())
                checks[f"{route_name} route: steps_done of params.denoiser is the step being sampled, sampling_step lags one step behind it"] = (
                    seen["0@0,1@1", "euler"][1] == [(0, 0)] + [(s - 1, s) for s in range(1, 8)]
                    and seen["0@0,1@1", "heun"][1] == [(0, 0)] + [(s - 1, s) for s in range(1, 8) for _ in (0, 1)])
                checks[f"{route_name} route: the weights of the model are back to the base after sampling"] = restored
                hooked = {w: route(toy_unet(base_weight), [spec(rnd, f"{w}@0,{w}@1")]) for w in (1.0, 0.8)}
                checks[f"{route_name} route: a constant curve through the hooks gives the latent of the same LoRA through add_patches, 1.0 and 0.8"] = all(
                    torch.equal(hooked[w], static(route, w)) for w in hooked) and not torch.equal(hooked[1.0], hooked[0.8])
                up, down, once = (route(toy_unet(base_weight), [spec(rnd, text)]) for text in ("0@0,1@1", "1@0,0@1", "0@0,1@1"))
                checks[f"{route_name} route: a ramp up differs from the static LoRA and from the ramp down, and repeats"] = (
                    not torch.equal(up, hooked[1.0]) and not torch.equal(up, down) and torch.equal(up, once))
            checks["sampling_host_mode nativo: the latent of the native route with a curve"] = torch.equal(
                processing_route(toy_unet(base_weight), [spec(rnd, "0@0,1@1")]), native_route(toy_unet(base_weight), [spec(rnd, "0@0,1@1")]))
        finally:
            script_callbacks.clear_callbacks()
    return checks


def activate_checks():
    import types
    import torch
    from unittest import mock
    from modules import extra_networks, infotext_utils, sd_models, shared
    from modules_forge import lora_hooks

    lora_ext = os.path.join(ROOT, "extensions-builtin", "Lora")
    if lora_ext not in sys.path:
        sys.path.insert(0, lora_ext)
    import extra_networks_lora
    import network
    import networks

    checks = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "x.safetensors")
        save_lora(path, torch.eye(4).view(4, 4, 1, 1), torch.eye(4).view(4, 4, 1, 1))
        on_disk = network.NetworkOnDisk("x", path)
        on_disk.read_hash()
        available = {"x": on_disk}
        sd_model = types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=toy_unet(), clip=None), lora_matched_keys={})
        ext = extra_networks_lora.ExtraNetworkLora()

        def activate(text, p=None, hr=False):
            if p is None:
                p = types.SimpleNamespace(all_prompts=[f"a cat {text}"], steps=8, hr_second_pass_steps=4, sd_model=sd_model, extra_generation_params={}, comments={})
                p.comment = lambda message: p.comments.__setitem__(message, 1)
            p.is_hr_pass, p.loaded = hr, []
            with mock.patch.dict(networks.available_networks, available, clear=True), \
                    mock.patch.dict(networks.available_network_aliases, available, clear=True), \
                    mock.patch.object(networks, "load_networks", lambda *args: p.loaded.append(tuple(list(x) for x in args))), \
                    mock.patch.object(sd_models.model_data, "sd_model", sd_model), \
                    mock.patch.dict(shared.opts.data, {"sd_lora": "None", "lora_add_hashes_to_infotext": True}):
                ext.activate(p, extra_networks.parse_prompts(p.all_prompts)[1]["lora"])
            return p

        def summary(p):
            specs = [(str(s.hook_group.hooks[0].hook_keyframe.curve) if isinstance(s.hook_group.hooks[0].hook_keyframe, lora_hooks.StepScheduleKeyframeGroup)
                      else [(k.start_percent, k.strength) for k in s.hook_group.hooks[0].hook_keyframe.keyframes], s.hook_group.hooks[0]._strength_model, s.mask_spec)
                     for s in p._lora_hook_specs]
            return p.loaded[0], specs, p.extra_generation_params.get("Lora schedule")

        x = ["x"]
        unchanged = {
            "<lora:x:0.8>": ((x, [0.8], [0.8], [None]), [], None),
            "<lora:x:0.8:0.5>": ((x, [0.8], [0.5], [None]), [], None),
            "<lora:x:0.8:te=0.5:dyn=4>": ((x, [0.5], [0.5], [4]), [], None),
            "<lora:x:1:start=0.5>": ((x, [1.0], [0.0], [None]), [([(0.0, 0.0), (0.5, 1.0)], 1.0, None)], None),
            "<lora:x:0.8:schedule=0@0,1@0.5>": ((x, [0.8], [0.0], [None]), [([(0.0, 0.0), (0.5, 1.0)], 0.8, None)], None),
            "<lora:x:0.8:start=0.25:end=0.75:mask=left>": (([], [], [], []), [([(0.0, 0.0), (0.25, 1.0), (0.75, 0.0)], 0.8, "left")], None),
            # the #199 cases of the GPU checks
            "<lora:x:0.8:start=0.5>": ((x, [0.8], [0.0], [None]), [([(0.0, 0.0), (0.5, 1.0)], 0.8, None)], None),
            "<lora:x:0.8:end=0.5>": ((x, [0.8], [0.0], [None]), [([(0.0, 1.0), (0.5, 0.0)], 0.8, None)], None),
            "<lora:x:1:schedule=0.8@0.0,0.0@0.5>": ((x, [1.0], [0.0], [None]), [([(0.0, 0.8), (0.5, 0.0)], 1.0, None)], None),
            "<lora:x:0.8:mask=left:uncond=true>": (([], [], [], []), [([], 0.8, "left")], None),
        }
        checks["static tags and the schedule=, start=, end= and mask= tags of #199 load as before, without a step schedule"] = all(
            summary(activate(text)) == expected for text, expected in unchanged.items())
        scheduled = {
            "<lora:x:0@0,1@1>": (([], [], [], []), [("0@0,1@1", 1.0, None)], "x=0@0,1@1"),
            "<lora:x:[0@0, 1@1]>": (([], [], [], []), [("[0@0,1@1]", 1.0, None)], "x=[0@0,1@1]"),
            "<lora:x:0.8:0@0,1@1>": ((x, [0.8], [0.0], [None]), [("0@0,1@1", 1.0, None)], "x=0@0,1@1"),
            "<lora:x:1:unet=0~0,1~4>": ((x, [1.0], [0.0], [None]), [("0@0,1@4", 1.0, None)], "x=0@0,1@4"),
            "<lora:x:0.5@0,1@1:te=1>": ((x, [1.0], [1.0], [None]), [], None),
            "<lora:x:0@0,1@1:mask=left>": (([], [], [], []), [("0@0,1@1", 1.0, "left")], "x=0@0,1@1"),
            "<lora:x:1@0,1@1>": ((x, [1.0], [1.0], [None]), [], None),
            "<lora:x:[0.8@0,0.8@1]>": ((x, [0.8], [0.8], [None]), [], None),
            "<lora:x:1@0,1@1:start=0.5>": ((x, [1.0], [0.0], [None]), [([(0.0, 0.0), (0.5, 1.0)], 1.0, None)], None),
        }
        checks["curves: a hook with the curve of the diffusion model, the text encoder static at w(0) or te, a constant curve loads as its number"] = all(
            summary(activate(text)) == expected for text, expected in scheduled.items())
        replaced = activate("<lora:x:0@0,1@1:start=0.5>")
        checks["a curve with start= says that it replaces it"] = summary(replaced)[1] == [("0@0,1@1", 1.0, None)] and replaced.comments == {"LoRA x: its step weights replace schedule=, start= and end=": 1}

        hires = {}
        for text in ("<lora:x:0.8:hr=0.5>", "<lora:x:1:hr=0@0,1@1>", "<lora:x:0@0,1@1>", "<lora:x:0@0,1@1:hr=1@0,0@1>"):
            first = activate(text)
            hires[text] = (summary(first), summary(activate(text, first, hr=True)))
        checks["hires fix: the second activate takes hr= for both weights, so its text encoder is w(0) of the hr curve, and Lora schedule adds the hires curve when it differs"] = hires == {
            "<lora:x:0.8:hr=0.5>": (((x, [0.8], [0.8], [None]), [], None), ((x, [0.5], [0.5], [None]), [], None)),
            "<lora:x:1:hr=0@0,1@1>": (((x, [1.0], [1.0], [None]), [], None), (([], [], [], []), [("0@0,1@1", 1.0, None)], "x hr=0@0,1@1")),
            "<lora:x:0@0,1@1>": ((([], [], [], []), [("0@0,1@1", 1.0, None)], "x=0@0,1@1"), (([], [], [], []), [("0@0,1@1", 1.0, None)], "x=0@0,1@1")),
            "<lora:x:0@0,1@1:hr=1@0,0@1>": ((([], [], [], []), [("0@0,1@1", 1.0, None)], "x=0@0,1@1"), ((x, [1.0], [0.0], [None]), [("1@0,0@1", 1.0, None)], "x=0@0,1@1; x hr=1@0,0@1")),
        }

        neo = activate("<lora:x:[0@0,1@1]>")
        fields = {"Steps": 8, "Lora hashes": neo.extra_generation_params["Lora hashes"], "Lora schedule": "x=0@0,1@1; x hr=[1@0,0@1]", "Version": "f1"}
        text = "a cat <lora:x:[0@0,1@1]>\nSteps: 8, Lora hashes: {}, Lora schedule: {}, Version: f1".format(*(infotext_utils.quote(fields[k]) for k in ("Lora hashes", "Lora schedule")))
        pasted = infotext_utils.parse_generation_parameters(text)
        without = infotext_utils.parse_generation_parameters(text.replace(f", Lora schedule: {infotext_utils.quote(fields['Lora schedule'])}", ""))
        checks["infotext: a Forge Neo tag lists its hash, Lora schedule pastes back as written and leaves the other fields as without it"] = (
            neo.extra_generation_params["Lora hashes"] == f"x: {on_disk.shorthash}" and pasted["Lora schedule"] == fields["Lora schedule"]
            and pasted["Prompt"] == "a cat <lora:x:[0@0,1@1]>" and {k: v for k, v in pasted.items() if k != "Lora schedule"} == without)
    return checks


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = parser_checks()
        checks.update(mechanism_checks())
        checks.update(activate_checks())
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_lora_schedule():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
