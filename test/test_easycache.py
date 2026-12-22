import importlib
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFYUI_CLONE_DIR = "/var/tmp/sd-refs/comfyui-head"


def make_toy_base_model(kind="dit", channels=4):
    import comfy.conds
    import comfy.latent_formats
    import comfy.model_base
    import comfy.model_patcher
    import comfy.model_sampling

    call_count = [0]

    class ToyDiff(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(0.05), requires_grad=False)
            self.dtype = torch.float32

        def _forward(self, x, timesteps, context=None, transformer_options={}, **kwargs):
            call_count[0] += 1
            t_factor = float(timesteps.flatten()[0].item()) * 0.01
            if isinstance(x, list):
                return [x[0] * self.scale + t_factor, x[1] * self.scale - t_factor]
            return x * self.scale + t_factor

        def forward(self, x, timesteps, context=None, transformer_options={}, **kwargs):
            import comfy.patcher_extension
            return comfy.patcher_extension.WrapperExecutor.new_class_executor(
                self._forward,
                self,
                comfy.patcher_extension.get_all_wrappers(
                    comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, transformer_options
                ),
            ).execute(x, timesteps, context=context, transformer_options=transformer_options, **kwargs)

    class ToyConfig:
        unet_config = {"model_channels": channels}
        manual_cast_dtype = None
        sampling_settings = {}

        def custom_operations(self):
            return None

    class ToyBaseModel(comfy.model_base.BaseModel):
        def __init__(self):
            nn.Module.__init__(self)
            self.diffusion_model = ToyDiff()
            self.model_config = ToyConfig()
            self.model_type = comfy.model_base.ModelType.EPS
            self.model_sampling = type(
                "ToySampling",
                (comfy.model_sampling.ModelSamplingDiscrete, comfy.model_sampling.EPS),
                {},
            )()
            self.latent_format = comfy.latent_formats.SD15()
            self.memory_usage_factor = 1.0
            self.memory_usage_factor_conds = ()
            self.manual_cast_dtype = None
            self.device = torch.device("cpu")
            self.current_patcher = None
            self.concat_keys = ()
            self.adm_channels = 0

        def extra_conds(self, **kwargs):
            cross_attn = kwargs.get("cross_attn", None)
            if cross_attn is not None:
                return {"c_crossattn": comfy.conds.CONDCrossAttn(cross_attn)}
            return {}

    base = ToyBaseModel()
    from modules_forge.unet_patcher import UnetPatcher
    mp = comfy.model_patcher.ModelPatcher(base, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    patcher = UnetPatcher.from_model_patcher(mp)
    return base, patcher, call_count


def run_checks():
    import comfy.patcher_extension
    import comfy.samplers
    from modules import infotext_utils, processing, prompt_parser, sd_models, sd_samplers_cfg_denoiser, shared
    from modules.api import api as api_mod, models as api_models
    from modules_forge import easycache_option, families, family_hints, native_pipeline, sampling_host, sampling_link
    from modules_forge.comfy_recipes import easycache as easycache_recipes

    checks = {}

    # 1. Contract, AST check, family_hints, and families untouched
    import json
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import recipes_check

    easycache_py = os.path.join(ROOT, "modules_forge", "comfy_recipes", "easycache.py")
    first_line = open(easycache_py, encoding="utf-8").readline().strip()
    contract_path = os.path.join(ROOT, "tools", "comfy_contract.json")
    contract_recipes = json.load(open(contract_path, encoding="utf-8"))["recipes"]
    expected_copies = [
        "easycache._extract_tensor",
        "easycache.easycache_forward_wrapper",
        "easycache.lazycache_predict_noise_wrapper",
        "easycache.easycache_calc_cond_batch_wrapper",
        "easycache.easycache_sample_wrapper",
        "easycache.EasyCacheHolder",
        "easycache.easycache_node",
        "easycache.LazyCacheHolder",
        "easycache.lazycache_node",
        "easycache.forecast_forward_wrapper",
        "easycache.forecast_predict_noise_wrapper",
        "easycache.forecast_sampler_wrapper",
        "easycache.forecast_sample_wrapper",
        "easycache.ForecastCacheHolder",
        "easycache.forecast_cache_node",
    ]
    local_ok = all(
        level == "ok"
        for level, _ in recipes_check.verify_local(contract_recipes, os.path.join(ROOT, "modules_forge", "comfy_recipes"))
    )
    checks["contract registers 15 easycache/forecast_cache copies (local_delta=null) + 3 local funcs without runtime comfy_api or changing families"] = (
        first_line == "from __future__ import annotations"
        and "comfy_api" not in sys.modules
        and all(k in contract_recipes and contract_recipes[k].get("local_delta") is None for k in expected_copies)
        and contract_recipes.get("easycache.easycache", {}).get("kind") == "local"
        and contract_recipes.get("easycache.lazycache", {}).get("kind") == "local"
        and contract_recipes.get("easycache.forecast_cache", {}).get("kind") == "local"
        and local_ok
        and family_hints.RECIPES["easycache"]["universal"] is True
        and family_hints.RECIPES["lazycache"]["universal"] is True
        and family_hints.RECIPES["forecast_cache"]["universal"] is True
        and all(
            "easycache" not in h.get("recipes", ())
            and "lazycache" not in h.get("recipes", ())
            and "forecast_cache" not in h.get("recipes", ())
            for h in family_hints.HINTS.values()
        )
    )

    clone_dir = COMFYUI_CLONE_DIR
    upstream_parity_count = len(expected_copies)
    if os.path.isdir(clone_dir):
        saved_git_env = {k: os.environ.get(k) for k in ("GIT_CONFIG_COUNT", "GIT_CONFIG_KEY_0", "GIT_CONFIG_VALUE_0")}
        os.environ["GIT_CONFIG_COUNT"] = "1"
        os.environ["GIT_CONFIG_KEY_0"] = "safe.directory"
        os.environ["GIT_CONFIG_VALUE_0"] = "*"
        try:
            clone_problems = sum(
                level != "ok"
                for level, _ in recipes_check.verify(clone_dir, {k: v for k, v in contract_recipes.items() if k.startswith("easycache.")})
            )
        finally:
            for k, v in saved_git_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        checks[f"upstream ComfyUI easycache recipe parity ({upstream_parity_count} copies verified against comfyui-head)"] = (
            clone_problems == 0
        )
    else:
        checks["upstream ComfyUI easycache recipe parity"] = (
            "SKIP",
            f"SKIP ({upstream_parity_count} upstream parity checks omitted): comfyui-head not found at {clone_dir}",
        )

    # Helper to run native sampling with various latent shapes (4D DiT, 5D video, AV list)
    sigmas_8 = torch.tensor([14.0, 10.0, 7.0, 5.0, 3.0, 2.0, 1.0, 0.5, 0.0])

    def run_native(latent_fn, opts_override=None, p_attrs=None, p_recipes=None):
        _, unet, calls = make_toy_base_model()
        fam = types.SimpleNamespace(name="TestFam", cls="TestFam", label="TestFam", kind="image", sampling_mode="native", recipes=(), defaults={}, variants={}, roles={})
        sd_m = types.SimpleNamespace(family=fam, forge_objects=types.SimpleNamespace(unet=unet))
        p = types.SimpleNamespace(
            sd_model=sd_m,
            recipes=p_recipes,
            extra_generation_params={},
            native_notices=set(),
            **(p_attrs or {}),
        )
        pos = [[torch.zeros(1, 2, 4), {}]]
        neg = [[torch.zeros(1, 2, 4), {}]]
        with mock.patch.dict(shared.opts.data, opts_override or {}):
            patched_unet = native_pipeline.recipes(p, fam, unet)
            out = sampling_host.sample_native(
                patched_unet,
                pos,
                neg,
                latent_fn(),
                seed=42,
                sampler="euler",
                steps=len(sigmas_8) - 1,
                sigmas=sigmas_8,
                cfg=3.0,
                p=p,
            )
        return out, calls[0], patched_unet, p

    # 2. Off by default on native route is bit-identical and writes no infotext
    lat4 = lambda: torch.zeros(1, 4, 16, 16)
    base_raw_unet = make_toy_base_model()
    out_plain = sampling_host.sample_native(
        base_raw_unet[1],
        [[torch.zeros(1, 2, 4), {}]],
        [[torch.zeros(1, 2, 4), {}]],
        lat4(),
        seed=42,
        sampler="euler",
        steps=len(sigmas_8) - 1,
        sigmas=sigmas_8,
        cfg=3.0,
    )
    out_off, calls_off, unet_off, p_off = run_native(lat4, opts_override={"easycache_mode": "Off"})
    checks["native Off mode produces bit-identical output, same eval count, and empty infotext"] = (
        torch.equal(out_off, out_plain)
        and calls_off == base_raw_unet[2][0]
        and p_off.extra_generation_params == {}
        and "easycache" not in unet_off.model_options.get("transformer_options", {})
    )

    # 3. EasyCache & LazyCache on native route (4D DiT, 5D video, AV list) + reset + opts / p / recipes
    ec_opts = {
        "easycache_mode": "EasyCache",
        "easycache_reuse_threshold": 2.9,
        "easycache_start_percent": 0.0,
        "easycache_end_percent": 1.0,
        "easycache_verbose": False,
    }
    lc_opts = dict(ec_opts, easycache_mode="LazyCache")
    fc_opts = dict(ec_opts, easycache_mode="ForecastCache", easycache_max_skip=2)

    out_ec_4d, calls_ec_4d, unet_ec_4d, p_ec_4d = run_native(lat4, opts_override=ec_opts)
    out_lc_4d, calls_lc_4d, unet_lc_4d, p_lc_4d = run_native(lat4, opts_override=lc_opts)
    out_fc_4d, calls_fc_4d, unet_fc_4d, p_fc_4d = run_native(lat4, opts_override=fc_opts)
    holder_ec = unet_ec_4d.model_options["transformer_options"]["easycache"]
    holder_lc = unet_lc_4d.model_options["transformer_options"]["easycache"]
    holder_fc = unet_fc_4d.model_options["transformer_options"]["forecast_cache"]

    lat5 = lambda: torch.zeros(1, 4, 3, 16, 16)
    _, calls_5d_off, _, _ = run_native(lat5, opts_override={"easycache_mode": "Off"})
    _, calls_5d_ec, _, _ = run_native(lat5, opts_override=ec_opts)
    _, calls_5d_fc, _, _ = run_native(lat5, opts_override=fc_opts)

    import comfy.nested_tensor
    lat_av = lambda: comfy.nested_tensor.NestedTensor([torch.zeros(1, 4, 16, 16), torch.zeros(1, 4, 8)])
    _, calls_av_off, _, _ = run_native(lat_av, opts_override={"easycache_mode": "Off"})
    _, calls_av_ec, _, _ = run_native(lat_av, opts_override=ec_opts)
    _, calls_av_fc, _, _ = run_native(lat_av, opts_override=fc_opts)

    _, calls_p_ec, _, p_req_ec = run_native(
        lat4,
        opts_override={"easycache_mode": "Off"},
        p_attrs={"easycache_mode": "EasyCache", "easycache_reuse_threshold": 2.9, "easycache_start_percent": 0.0, "easycache_end_percent": 1.0},
    )
    _, calls_rec_ec, _, p_rec_ec = run_native(
        lat4,
        opts_override={"easycache_mode": "Off"},
        p_recipes={"easycache": {"reuse_threshold": 2.9, "start_percent": 0.0, "end_percent": 1.0}},
    )
    _, calls_rec_lc, _, p_rec_lc = run_native(
        lat4,
        opts_override={"easycache_mode": "Off"},
        p_recipes={"lazycache": True},
    )
    _, calls_rec_fc, _, p_rec_fc = run_native(
        lat4,
        opts_override={"easycache_mode": "Off"},
        p_recipes={"forecast_cache": {"reuse_threshold": 2.9, "start_percent": 0.0, "end_percent": 1.0, "max_skip": 2}},
    )

    checks["native EasyCache, LazyCache, and ForecastCache skip steps on 4D, 5D, and AV latents, reset state, and work via opts, p, and p.recipes"] = (
        calls_ec_4d < calls_off
        and calls_lc_4d < calls_off
        and calls_fc_4d < calls_off
        and calls_5d_ec < calls_5d_off
        and calls_5d_fc < calls_5d_off
        and calls_av_ec < calls_av_off
        and calls_av_fc < calls_av_off
        and calls_p_ec == calls_ec_4d
        and calls_rec_ec == calls_ec_4d
        and calls_rec_lc <= calls_off
        and calls_rec_fc == calls_fc_4d
        and holder_ec.x_prev_subsampled is None
        and holder_ec.uuid_cache_diffs == {}
        and holder_lc.x_prev_subsampled is None
        and holder_lc.cache_diff is None
        and holder_fc.history == {}
        and holder_fc.fit == {}
        and p_ec_4d.extra_generation_params.get("EasyCache mode") == "EasyCache"
        and p_lc_4d.extra_generation_params.get("EasyCache mode") == "LazyCache"
        and p_fc_4d.extra_generation_params.get("EasyCache mode") == "ForecastCache"
        and p_fc_4d.extra_generation_params.get("ForecastCache max skip") == 2
        and p_req_ec.extra_generation_params.get("EasyCache mode") == "EasyCache"
        and p_rec_ec.extra_generation_params.get("Cache recipe") == "easycache"
        and p_rec_lc.extra_generation_params.get("Cache recipe") == "lazycache"
        and p_rec_fc.extra_generation_params.get("Cache recipe") == "forecast_cache"
    )

    # 4. A1111 route (Off, EasyCache, LazyCache via sampling_link.patch_unet + sampling_host.sample_a1111 + CFGDenoiser.forward)
    def run_a1111(mode_cfg=None, opts_override=None, s_min_uncond=0.0):
        _, base_unet, calls = make_toy_base_model()
        sd_m = types.SimpleNamespace(
            family=None,
            cond_stage_key="txt",
            cond_stage_model_empty_prompt=torch.zeros(1, 2, 4),
            forge_objects=types.SimpleNamespace(unet=base_unet),
            forge_objects_original=types.SimpleNamespace(unet=base_unet),
            forge_objects_after_applying_lora=types.SimpleNamespace(unet=base_unet),
        )
        p = types.SimpleNamespace(
            sd_model=sd_m,
            seeds=[12345],
            extra_generation_params={},
            native_notices=set(),
            is_hr_pass=False,
            refiner_switch_at=None,
            refiner_checkpoint_info=None,
            prompt="a cat",
            negative_prompt="lowres",
            **(mode_cfg or {}),
        )
        cond_tensor = torch.zeros(1, 2, 4)
        sched_c = prompt_parser.ScheduledPromptConditioning(end_at_step=20, cond=cond_tensor)
        c_cond = prompt_parser.MulticondLearnedConditioning(
            batch=[[prompt_parser.ComposableScheduledPromptConditioning(schedules=[sched_c], weight=1.0)]],
            shape=(1,),
        )
        uc_cond = [sched_c]

        class DummyInner(nn.Module):
            def __init__(self, inner, patcher):
                super().__init__()
                self.inner_model = inner
                self.model_patcher = patcher

        class DummyCfg(sd_samplers_cfg_denoiser.CFGDenoiser):
            @property
            def inner_model(self):
                return self.model_wrap

        def sampler_func(model_wrap_cfg, x, extra_args=None, disable=False, callback=None):
            for i in range(len(sigmas_8) - 1):
                s_in = x.new_ones([x.shape[0]]) * sigmas_8[i]
                model_wrap_cfg.step = i
                d = model_wrap_cfg(
                    x,
                    s_in,
                    uncond=[uc_cond],
                    cond=c_cond,
                    cond_scale=7.0,
                    s_min_uncond=s_min_uncond,
                    image_cond=None,
                )
                x = x + (d - x) * 0.1
            return x

        sampler_obj = types.SimpleNamespace(
            func=sampler_func,
            sampler_extra_args={},
            callback_state=lambda *a, **kw: None,
            last_latent=None,
        )
        cfg_denoiser = DummyCfg(sampler_obj)
        cfg_denoiser.p = p
        cfg_denoiser.total_steps = len(sigmas_8) - 1
        cfg_denoiser.model_wrap = DummyInner(sd_m, base_unet)
        sampler_obj.model_wrap_cfg = cfg_denoiser
        sampler_obj.model_wrap = cfg_denoiser.model_wrap
        p.sampler = sampler_obj

        a1111_opts = {
            "easycache_mode": "Off",
            "skip_early_cond": 0,
            "pad_cond_uncond": False,
            "pad_cond_uncond_v0": False,
            "epsilon_scaling_enabled": False,
            "sd_noise_schedule": "Automatic",
            "sampling_host_mode": "a1111",
        }
        if opts_override:
            a1111_opts.update(opts_override)

        exec_calls = []
        orig_new_cls = comfy.patcher_extension.WrapperExecutor.new_class_executor
        orig_new_plain = comfy.patcher_extension.WrapperExecutor.new_executor

        def spy_new_cls(fn, class_obj, wrappers, *a, **kw):
            exec_calls.append(("class", getattr(fn, "__name__", ""), class_obj, len(wrappers)))
            return orig_new_cls(fn, class_obj, wrappers, *a, **kw)

        def spy_new_plain(fn, wrappers, *a, **kw):
            exec_calls.append(("plain", getattr(fn, "__name__", ""), None, len(wrappers)))
            return orig_new_plain(fn, wrappers, *a, **kw)

        with mock.patch.object(sd_models.model_data, "sd_model", sd_m), \
             mock.patch.object(comfy.patcher_extension.WrapperExecutor, "new_class_executor", side_effect=spy_new_cls), \
             mock.patch.object(comfy.patcher_extension.WrapperExecutor, "new_executor", side_effect=spy_new_plain), \
             mock.patch.dict(shared.opts.data, a1111_opts):
            sampling_link.patch_unet(p)
            active_unet = sd_m.forge_objects.unet
            pre_holder = active_unet.model_options.get("transformer_options", {}).get("easycache")
            pre_keys = set(active_unet.model_options.get("transformer_options", {}).keys())
            out = sampling_host.sample_a1111(sampler_obj, active_unet, torch.zeros(1, 4, 16, 16), sigmas_8, {}, seed=12345)
            post_holder = active_unet.model_options.get("transformer_options", {}).get("easycache")
            post_keys = set(active_unet.model_options.get("transformer_options", {}).keys())
        return {
            "out": out,
            "calls": calls[0],
            "info": p.extra_generation_params,
            "same_holder": pre_holder is post_holder,
            "restored": pre_keys == post_keys,
            "base_unet": base_unet,
            "active_unet": active_unet,
            "model_patcher": sampler_obj.model_wrap.model_patcher,
            "exec_calls": exec_calls,
            "p": p,
            "denoiser": cfg_denoiser,
        }

    a_off = run_a1111({})
    a_off2 = run_a1111({"easycache_mode": "Off"})
    a_ec = run_a1111({
        "easycache_mode": "EasyCache",
        "easycache_reuse_threshold": 2.9,
        "easycache_start_percent": 0.0,
        "easycache_end_percent": 1.0,
    })
    a_lc = run_a1111({
        "easycache_mode": "LazyCache",
        "easycache_reuse_threshold": 2.9,
        "easycache_start_percent": 0.0,
        "easycache_end_percent": 1.0,
    })
    a_fc = run_a1111({
        "easycache_mode": "ForecastCache",
        "easycache_reuse_threshold": 2.9,
        "easycache_start_percent": 0.0,
        "easycache_end_percent": 1.0,
        "easycache_max_skip": 2,
    })

    # Verify Off really invokes apply_to_unet -> identity, leaves wrappers empty, skips PREDICT_NOISE executor, and preserves full evals
    _, probe_unet, _ = make_toy_base_model()
    with mock.patch.dict(shared.opts.data, {"easycache_mode": "Off"}):
        off_applied = easycache_option.apply_to_unet(a_off["p"], probe_unet)
    predict_exec_off = [c for c in a_off["exec_calls"] if c[1] == "_predict_noise"]
    predict_exec_lc = [c for c in a_lc["exec_calls"] if c[1] == "_predict_noise"]

    checks["A1111 Off matches baseline bit-for-bit, leaves unet/model_patcher/wrappers untouched with no PREDICT_NOISE executor, and EasyCache/LazyCache/ForecastCache skip steps cleanly"] = (
        off_applied is probe_unet
        and a_off["active_unet"] is a_off["base_unet"]
        and a_off["model_patcher"] is a_off["base_unet"]
        and "easycache" not in a_off["base_unet"].model_options.get("transformer_options", {})
        and "forecast_cache" not in a_off["base_unet"].model_options.get("transformer_options", {})
        and a_off["base_unet"].wrappers == {}
        and predict_exec_off == []
        and a_off["calls"] == len(sigmas_8) - 1
        and torch.equal(a_off["out"], a_off2["out"])
        and a_off["calls"] == a_off2["calls"]
        and a_off["info"] == a_off2["info"] == {}
        and a_off["restored"]
        and a_ec["active_unet"] is not a_ec["base_unet"]
        and a_ec["model_patcher"] is a_ec["active_unet"]
        and a_ec["model_patcher"] is not a_ec["base_unet"]
        and a_ec["calls"] < a_off["calls"]
        and a_lc["calls"] < a_off["calls"]
        and a_fc["calls"] < a_off["calls"]
        and len(predict_exec_lc) > 0
        and all(c[0] == "class" and c[2] is a_lc["denoiser"] for c in predict_exec_lc)
        and a_ec["same_holder"] and a_ec["restored"]
        and a_lc["same_holder"] and a_lc["restored"]
        and a_fc["restored"]
        and a_ec["info"].get("EasyCache mode") == "EasyCache"
        and a_lc["info"].get("EasyCache mode") == "LazyCache"
        and a_fc["info"].get("EasyCache mode") == "ForecastCache"
        and a_fc["info"].get("ForecastCache max skip") == 2
    )

    # 4b. skip_uncond with LazyCache in CFGDenoiser (must pass uncond=None, cond_scale=1.0, and class_obj is denoiser)
    captured_sf = []
    orig_sf = sd_samplers_cfg_denoiser.sampling_function

    def spy_sf(model, x_in, sigma_in, uncond, cond, cond_scale, model_options, seed):
        captured_sf.append((uncond, cond_scale))
        return orig_sf(model, x_in, sigma_in, uncond, cond, cond_scale, model_options, seed)

    with mock.patch.object(sd_samplers_cfg_denoiser, "sampling_function", side_effect=spy_sf):
        a_skip = run_a1111(
            {
                "easycache_mode": "LazyCache",
                "easycache_reuse_threshold": 2.9,
                "easycache_start_percent": 0.0,
                "easycache_end_percent": 1.0,
            },
            opts_override={"s_min_uncond": 1e9, "s_min_uncond_all": True},
        )
    skip_execs = [c for c in a_skip["exec_calls"] if c[1] == "_predict_noise"]
    checks["LazyCache under CFGDenoiser preserves skip_uncond (uncond=None, cond_scale=1.0) and class_obj is denoiser"] = (
        len(captured_sf) > 0
        and all(u is None and s == 1.0 for u, s in captured_sf)
        and len(skip_execs) > 0
        and all(c[0] == "class" and c[2] is a_skip["denoiser"] for c in skip_execs)
    )

    # 4c. Precedence: recipes vs Settings, M2 (recipes on A1111), M3 (false disables Settings), M4 (both together), M1 (refiner switch)
    out_prec, calls_prec_val, unet_prec, p_prec = run_native(
        lat4,
        opts_override={"easycache_mode": "LazyCache", "easycache_reuse_threshold": 2.9},
        p_recipes={"easycache": {"reuse_threshold": 2.9, "start_percent": 0.0, "end_percent": 1.0}},
    )
    outer_keys_prec = list(unet_prec.wrappers.get(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, {}).keys())

    _, calls_m3_nat, unet_m3_nat, p_m3_nat = run_native(
        lat4,
        opts_override={"easycache_mode": "EasyCache", "easycache_reuse_threshold": 2.9},
        p_recipes={"easycache": False},
    )
    a_m3 = run_a1111(
        {"recipes": {"easycache": False}},
        opts_override={"easycache_mode": "EasyCache", "easycache_reuse_threshold": 2.9},
    )
    a_m2 = run_a1111(
        {"recipes": {"easycache": {"reuse_threshold": 10.0, "start_percent": 0.0, "end_percent": 1.0}}},
        opts_override={"easycache_mode": "Off"},
    )
    _, calls_m4_nat, unet_m4_nat, p_m4_nat = run_native(
        lat4,
        opts_override={"easycache_mode": "Off"},
        p_recipes={"easycache": True, "lazycache": True},
    )
    a_m4 = run_a1111(
        {"recipes": {"easycache": True, "lazycache": True}},
        opts_override={"easycache_mode": "Off"},
    )

    _, refiner_base, _ = make_toy_base_model()
    refiner_sd = types.SimpleNamespace(
        family=None,
        forge_objects=types.SimpleNamespace(unet=refiner_base),
    )
    p_ref = types.SimpleNamespace(
        sd_model=refiner_sd,
        native_notices=set(),
        extra_generation_params={},
    )
    with mock.patch.dict(shared.opts.data, {"easycache_mode": "EasyCache", "easycache_reuse_threshold": 2.9}):
        sampling_link.patch_unet(p_ref, is_refiner=True)

    checks["recipes beat Settings (no double cache), recipes false turns Settings off, A1111 recipes work, both recipes together use easycache safely, and refiner skips cache with Notice"] = (
        isinstance(unet_prec.model_options["transformer_options"]["easycache"], easycache_recipes.EasyCacheHolder)
        and outer_keys_prec == ["easycache"]
        and not unet_prec.wrappers.get(comfy.patcher_extension.WrappersMP.PREDICT_NOISE)
        and "EasyCache mode" not in p_prec.extra_generation_params
        and p_prec.extra_generation_params.get("Cache recipe") == "easycache"
        and calls_m3_nat == calls_off
        and unet_m3_nat.wrappers == {}
        and p_m3_nat.extra_generation_params == {}
        and a_m3["active_unet"] is a_m3["base_unet"]
        and a_m3["calls"] == a_off["calls"]
        and a_m3["info"] == {}
        and a_m2["calls"] < a_off["calls"]
        and a_m2["info"].get("Cache recipe") == "easycache"
        and isinstance(unet_m4_nat.model_options["transformer_options"]["easycache"], easycache_recipes.EasyCacheHolder)
        and any("cannot run together" in msg for msg in p_m4_nat.native_notices)
        and isinstance(a_m4["active_unet"].model_options["transformer_options"]["easycache"], easycache_recipes.EasyCacheHolder)
        and any("cannot run together" in msg for msg in a_m4["p"].native_notices)
        and refiner_sd.forge_objects.unet is refiner_base
        and refiner_base.wrappers == {}
        and "easycache" not in refiner_base.model_options.get("transformer_options", {})
        and any("refiner" in msg for msg in p_ref.native_notices)
    )

    # 4d. I1: process_images restores override_settings even when config.json has no easycache_* keys
    import json as _json
    from modules import sd_samplers

    with tempfile.TemporaryDirectory() as cfg_dir:
        cfg_path = os.path.join(cfg_dir, "config.json")
        with open(cfg_path, "w", encoding="utf-8") as fh:
            _json.dump({}, fh)

        saved_opts_data = dict(shared.opts.data)
        try:
            shared.opts.load(cfg_path)
            observed_inside = {}

            def fake_inner(proc_p):
                observed_inside["mode"] = shared.opts.easycache_mode
                observed_inside["threshold"] = shared.opts.easycache_reuse_threshold
                return types.SimpleNamespace(images=[])

            p_ov = types.SimpleNamespace(
                scripts=None,
                override_settings={"easycache_mode": "EasyCache", "easycache_reuse_threshold": 1.5},
                override_settings_restore_afterwards=True,
                sd_model=None,
            )
            with mock.patch.object(sd_models, "reload_model_weights_if_changed"), \
                 mock.patch.object(sd_samplers, "fix_p_invalid_sampler_and_scheduler"), \
                 mock.patch.object(processing, "process_images_inner", side_effect=fake_inner):
                processing.process_images(p_ov)

            shared.opts.save(cfg_path)
            saved_json = _json.load(open(cfg_path, encoding="utf-8"))
            restored_mode = shared.opts.easycache_mode
            restored_threshold = shared.opts.easycache_reuse_threshold
            leaked_keys = [k for k in easycache_option.OPTION_KEYS if k in shared.opts.data or k in saved_json]
        finally:
            shared.opts.data.clear()
            shared.opts.data.update(saved_opts_data)

    checks["I1 process_images restores absent easycache_* override_settings without leaking them into opts.data or config.json"] = (
        observed_inside.get("mode") == "EasyCache"
        and observed_inside.get("threshold") == 1.5
        and restored_mode == "Off"
        and restored_threshold == 0.2
        and leaked_keys == []
    )

    # 5. API models, validation, and infotext round-trip
    ec_fields = (
        "easycache_mode",
        "easycache_reuse_threshold",
        "easycache_start_percent",
        "easycache_end_percent",
        "easycache_max_skip",
        "easycache_verbose",
    )
    fields_ok = all(
        f in api_models.StableDiffusionTxt2ImgProcessingAPI.model_fields
        and f in api_models.StableDiffusionImg2ImgProcessingAPI.model_fields
        for f in ec_fields
    )

    pydantic_errors = 0
    for bad in (
        {"easycache_mode": "Bogus"},
        {"easycache_reuse_threshold": -0.1},
        {"easycache_reuse_threshold": 3.5},
        {"easycache_start_percent": 1.5},
        {"easycache_end_percent": -0.2},
        {"easycache_max_skip": 0},
        {"easycache_max_skip": 101},
    ):
        try:
            api_models.StableDiffusionTxt2ImgProcessingAPI(**bad)
        except Exception:
            pydantic_errors += 1

    resolve_errors = 0
    for bad_attr in (
        {"easycache_mode": "Bogus"},
        {"easycache_mode": "EasyCache", "easycache_reuse_threshold": 3.5},
        {"easycache_mode": "EasyCache", "easycache_start_percent": -0.1},
        {"easycache_mode": "EasyCache", "easycache_end_percent": 1.2},
        {"easycache_mode": "ForecastCache", "easycache_max_skip": 0},
        {"easycache_mode": "ForecastCache", "easycache_max_skip": True},
    ):
        try:
            with mock.patch.dict(shared.opts.data, {"easycache_mode": "Off"}):
                easycache_option.resolve(types.SimpleNamespace(**bad_attr))
        except ValueError:
            resolve_errors += 1

    dummy_api = api_mod.Api.__new__(api_mod.Api)
    saved_paste_fields = dict(infotext_utils.paste_fields)
    try:
        infotext_utils.paste_fields.setdefault("txt2img", {"fields": []})
        req_opts = api_models.StableDiffusionTxt2ImgProcessingAPI(
            infotext=(
                "a cat\n"
                "Steps: 20, Sampler: Euler, CFG scale: 7, Seed: 1, Size: 512x512, "
                "EasyCache mode: ForecastCache, EasyCache reuse threshold: 0.35, "
                "EasyCache start percent: 0.2, EasyCache end percent: 0.9, ForecastCache max skip: 3, EasyCache verbose: True"
            )
        )
        with mock.patch.dict(shared.opts.data, {
            "easycache_mode": "Off",
            "easycache_reuse_threshold": 0.2,
            "easycache_start_percent": 0.15,
            "easycache_end_percent": 0.95,
            "easycache_max_skip": 2,
            "easycache_verbose": False,
        }):
            dummy_api.apply_infotext(req_opts, "txt2img")

        req_rec = api_models.StableDiffusionTxt2ImgProcessingAPI(
            infotext=(
                "a cat\n"
                "Steps: 20, Sampler: Euler, CFG scale: 7, Seed: 1, Size: 512x512, "
                "Cache recipe: forecast_cache, Cache recipe arguments: \"{\\\"reuse_threshold\\\": 0.25, \\\"max_skip\\\": 4}\""
            )
        )
        dummy_api.apply_infotext(req_rec, "txt2img")
    finally:
        infotext_utils.paste_fields.clear()
        infotext_utils.paste_fields.update(saved_paste_fields)

    checks["API models validate EasyCache/ForecastCache bounds and Api.apply_infotext restores override_settings and Cache recipe"] = (
        fields_ok
        and pydantic_errors == 7
        and resolve_errors == 6
        and req_opts.override_settings.get("easycache_mode") == "ForecastCache"
        and req_opts.override_settings.get("easycache_reuse_threshold") == 0.35
        and req_opts.override_settings.get("easycache_start_percent") == 0.2
        and req_opts.override_settings.get("easycache_end_percent") == 0.9
        and req_opts.override_settings.get("easycache_max_skip") == 3
        and req_opts.override_settings.get("easycache_verbose") is True
        and req_rec.recipes == {"forecast_cache": {"reuse_threshold": 0.25, "max_skip": 4}}
    )

    failed = []
    for name, outcome in checks.items():
        if isinstance(outcome, tuple) and len(outcome) == 2 and outcome[0] == "SKIP":
            print(outcome[1])
        else:
            ok = bool(outcome)
            if not ok:
                failed.append(name)
            print(f"{'ok' if ok else 'FAIL'}  {name}")
    return len(failed)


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
        failed = run_checks()
    if failed:
        print("FAILED:", failed)
        return 1
    print("OK")
    return 0


def test_easycache():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
