import contextlib
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import types

import gradio as gr
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_module(name, path, extra_sys_path=None):
    if extra_sys_path and extra_sys_path not in sys.path:
        sys.path.insert(0, extra_sys_path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_patcher(compression=8, patch_size=1):
    import comfy.model_patcher
    import comfy.model_sampling

    ms_cls = type("FlowCONST", (comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST), {})
    ms = ms_cls()
    ms.set_parameters(shift=3.0, multiplier=1.0)

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model_sampling = ms
            self.model_type = "FLOW"
            self.latent_format = types.SimpleNamespace(spacial_downscale_ratio=compression)
            self.diffusion_model = types.SimpleNamespace(patch_size=patch_size)

    return comfy.model_patcher.ModelPatcher(
        _DummyModel(),
        load_device=torch.device("cpu"),
        offload_device=torch.device("cpu"),
    )


def test_tiled_diffusion_flux2_global_rope_and_bf16():
    ext_root = os.path.join(ROOT, "extensions-builtin", "sd_forge_multidiffusion")
    td_mod = _load_module("test_td_flux2", os.path.join(ext_root, "lib_multidiffusion", "tiled_diffusion.py"), ext_root)

    patcher = _make_patcher(compression=16, patch_size=2)
    td = td_mod.TiledDiffusion()
    (patched,) = td.apply(patcher, "Mixture of Diffusers", 256, 256, 64, 2)
    assert td.impl.compression == 16
    assert td.impl.patch_size == 2
    assert td.impl.tile_width == 16
    assert td.impl.tile_height == 16
    assert td.impl.tile_overlap == 4

    wrapper = patched.model_options["model_function_wrapper"]
    post_input_offsets = []

    def fake_model(x, t, **c):
        post_inputs = c["transformer_options"]["patches"]["post_input"]
        tb = x.shape[0]
        # 16x16 latent with patch_size=2 -> 8x8=64 image tokens + 4 ref tokens
        img_ids = torch.zeros((tb, 64 + 4, 3), dtype=torch.float32)
        img_ids_orig = img_ids.clone()
        out = post_inputs[-1]({"img_ids": img_ids})
        assert torch.equal(img_ids, img_ids_orig), "RoPE post_input must not mutate incoming img_ids"
        # Ref tokens beyond 64 stay untouched
        assert torch.equal(out["img_ids"][:, 64:, :], img_ids_orig[:, 64:, :])
        post_input_offsets.append(
            [(float(out["img_ids"][b, 0, 1]), float(out["img_ids"][b, 0, 2])) for b in range(tb)]
        )
        return x + 0.5

    torch.manual_seed(0)
    x_bf16 = torch.randn((1, 128, 24, 24), dtype=torch.bfloat16)
    res = wrapper(
        fake_model,
        {"input": x_bf16, "timestep": torch.tensor([0.5]), "c": {"c_crossattn": torch.ones((1, 16, 64), dtype=torch.bfloat16), "transformer_options": {}}, "cond_or_uncond": [0]},
    )
    assert res.shape == x_bf16.shape
    assert res.dtype == torch.bfloat16
    assert torch.isfinite(res).all()
    assert torch.allclose(res.float(), (x_bf16 + 0.5).float(), atol=2e-2)
    # 24x24 latent with 16x16 tiles, overlap 4 -> x,y in {0, 8}, token offsets in {0, 4}
    flat_offsets = {pt for batch in post_input_offsets for pt in batch}
    assert flat_offsets == {(0.0, 0.0), (0.0, 4.0), (4.0, 0.0), (4.0, 4.0)}, f"Unexpected RoPE offsets: {flat_offsets}"


def test_tiled_diffusion_5d_and_c_concat_bugfix():
    ext_root = os.path.join(ROOT, "extensions-builtin", "sd_forge_multidiffusion")
    td_mod = _load_module("test_td_5d", os.path.join(ext_root, "lib_multidiffusion", "tiled_diffusion.py"), ext_root)

    patcher = _make_patcher(compression=8, patch_size=2)
    (patched,) = td_mod.TiledDiffusion().apply(patcher, "MultiDiffusion", 64, 64, 16, 2)
    wrapper = patched.model_options["model_function_wrapper"]

    seen_concat_shapes = []

    def fake_model(x, t, **c):
        seen_concat_shapes.append(tuple(c["c_concat"].shape))
        return x + 1.0

    x_5d = torch.randn((2, 16, 2, 16, 16), dtype=torch.bfloat16)
    c_cat = torch.randn((2, 4, 2, 16, 16), dtype=torch.bfloat16)
    res = wrapper(
        fake_model,
        {"input": x_5d, "timestep": torch.tensor([0.8, 0.8]), "c": {"c_concat": c_cat, "transformer_options": {}}, "cond_or_uncond": [0, 1]},
    )
    assert res.shape == x_5d.shape and res.dtype == torch.bfloat16
    assert torch.allclose(res.float(), (x_5d + 1.0).float(), atol=2e-2)
    # Each batch has <=2 tiles * N=2 -> first dim <=4, spatial (8, 8)
    assert all(s[1:] == (4, 2, 8, 8) for s in seen_concat_shapes), seen_concat_shapes


def test_spot_diffusion_without_store_sigmas():
    ext_root = os.path.join(ROOT, "extensions-builtin", "sd_forge_multidiffusion")
    td_mod = _load_module("test_td_spot", os.path.join(ext_root, "lib_multidiffusion", "tiled_diffusion.py"), ext_root)
    td_mod.store.__dict__.clear()

    patcher = _make_patcher(compression=8, patch_size=1)
    patcher.model_options["tiled_diffusion_shift_method"] = "fibonacci"
    patcher.model_options["tiled_diffusion_seed"] = 123
    (patched,) = td_mod.TiledDiffusion().apply(patcher, "SpotDiffusion", 64, 64, 0, 2)
    wrapper = patched.model_options["model_function_wrapper"]

    def fake_model(x, t, **c):
        return x + 2.0

    sigmas = torch.tensor([1.0, 0.7, 0.4, 0.0])
    x_5d = torch.randn((1, 16, 2, 16, 16), dtype=torch.float32)
    for s in (1.0, 0.7):
        res = wrapper(
            fake_model,
            {"input": x_5d, "timestep": torch.tensor([s]), "c": {"transformer_options": {"sample_sigmas": sigmas}}, "cond_or_uncond": [0]},
        )
        assert torch.allclose(res, x_5d + 2.0, atol=1e-5)


def test_controlnet_fallback_wrapper_chaining_and_script_ui():
    ext_root = os.path.join(ROOT, "extensions-builtin", "sd_forge_multidiffusion")
    td_mod = _load_module("test_td_chain", os.path.join(ext_root, "lib_multidiffusion", "tiled_diffusion.py"), ext_root)
    script_mod = _load_module("test_td_script", os.path.join(ext_root, "scripts", "forge_multidiffusion.py"), ext_root)

    # 1. Pre-existing wrapper chaining + ControlNet get_control fallback + 3D pass-through
    base = _make_patcher(compression=8, patch_size=1)
    prev_calls = []

    def prev_wrapper(model_fn, args):
        prev_calls.append(tuple(args["input"].shape))
        return model_fn(args["input"], args["timestep"], **args["c"])

    base.set_model_unet_function_wrapper(prev_wrapper)
    (chained,) = td_mod.TiledDiffusion().apply(base, "MultiDiffusion", 64, 64, 0, 2)
    wrapper = chained.model_options["model_function_wrapper"]

    class DummyControl:
        def __init__(self):
            self.cond_hint = None
            self.compression_ratio = 2
            self.vae = None
            self.latent_format = None
            self.device = torch.device("cpu")
            self.manual_cast_dtype = torch.float32
            self.control_model = None
            self.cond_hint_original = torch.ones((1, 3, 32, 32), dtype=torch.float32)
            self.upscale_algorithm = "bilinear"
            self.previous_controlnet = None
            self.get_control_calls = 0

        def get_control(self, x_noisy, t, cond, batched_number, transformer_options):
            self.get_control_calls += 1
            return {"input": [torch.ones((x_noisy.shape[0], 4, x_noisy.shape[-2], x_noisy.shape[-1]))]}

    ctrl = DummyControl()
    x_4d = torch.zeros((1, 4, 16, 16))
    wrapper(
        lambda x, t, **c: x,
        {"input": x_4d, "timestep": torch.tensor([0.5]), "c": {"control": ctrl, "transformer_options": {}}, "cond_or_uncond": [0]},
    )
    assert len(prev_calls) >= 2 and ctrl.get_control_calls >= 2

    # 3D audio latent passes through safely without error
    audio_3d = torch.ones((1, 64, 32))
    out_audio = wrapper(
        lambda x, t, **c: x * 3.0,
        {"input": audio_3d, "timestep": torch.tensor([0.5]), "c": {"transformer_options": {}}, "cond_or_uncond": [0]},
    )
    assert torch.equal(out_audio, audio_3d * 3.0)

    # Precomputed dict ControlNet output slicing
    ctrl_dict = {"input": [torch.randn((1, 4, 8, 8))]}
    seen_sliced = []
    wrapper(
        lambda x, t, **c: seen_sliced.append(tuple(c["control"]["input"][0].shape)) or x,
        {"input": x_4d, "timestep": torch.tensor([0.5]), "c": {"control": ctrl_dict, "transformer_options": {}}, "cond_or_uncond": [0]},
    )
    assert seen_sliced and seen_sliced[0][2:] == (4, 4)

    # 2. MultiDiffusionForForge 9-arg UI + infotext + 7/8-arg compat + per-tab DiT Global RoPE default
    script = script_mod.MultiDiffusionForForge()
    script_img = script_mod.MultiDiffusionForForge()
    script_img.is_img2img = True
    with gr.Blocks():
        controls = script.ui(is_img2img=False)
        controls_img = script_img.ui(is_img2img=True)
    assert len(controls) == 9
    assert len(script.infotext_fields) == 9
    assert controls[7].value is True
    assert controls_img[7].value is False
    assert script.infotext_fields[7].function({}) is True
    assert script.infotext_fields[7].function({"multidiffusion_dit_global_rope": "False"}) is False
    assert script_img.infotext_fields[7].function({}) is False
    assert script_img.infotext_fields[7].function({"multidiffusion_dit_global_rope": "True"}) is True

    p7 = types.SimpleNamespace(sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=base.clone())), extra_generation_params={})
    script.process_before_every_sampling(p7, True, "MultiDiffusion", 512, 512, 64, 2, "random")
    assert p7.extra_generation_params["multidiffusion_dit_global_rope"] is True

    p8 = types.SimpleNamespace(sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=base.clone())), extra_generation_params={})
    script.process_before_every_sampling(p8, True, "MultiDiffusion", 512, 512, 64, 2, "random", False)
    assert p8.extra_generation_params["multidiffusion_dit_global_rope"] is False

    img7 = types.SimpleNamespace(sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=base.clone())), extra_generation_params={})
    script_img.process_before_every_sampling(img7, True, "MultiDiffusion", 512, 512, 64, 2, "random")
    assert img7.extra_generation_params["multidiffusion_dit_global_rope"] is False
    assert img7.sd_model.forge_objects.unet.model_options["tiled_diffusion_dit_global_rope"] is False

    script.is_img2img = True
    img = types.SimpleNamespace(sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=base.clone())), extra_generation_params={})
    script.process_before_every_sampling(img, True, "MultiDiffusion", 512, 512, 64, 2, "random", True, "Hires pass only")
    assert img.extra_generation_params['multidiffusion_enabled']
    assert img.extra_generation_params["multidiffusion_dit_global_rope"] is True
    assert "multidiffusion_apply_to" not in img.extra_generation_params


def test_multidiffusion_passes_and_gallery():
    from modules import scripts
    ext = os.path.join(ROOT, "extensions-builtin", "sd_forge_multidiffusion")
    mod = _load_module("test_md_passes", os.path.join(ext, "scripts", "forge_multidiffusion.py"), ext)
    md = mod.MultiDiffusionForForge()
    md.args_from, md.args_to = 0, 9
    class Job(types.SimpleNamespace):
        pass

    def run(mode, gallery=False, native=True, hr=False):
        base = _make_patcher()
        upstream = []
        def previous(fn, args):
            upstream.append(len(args["input"]))
            return fn(args["input"], args["timestep"], **args["c"])
        base.set_model_unet_function_wrapper(previous)
        family = types.SimpleNamespace(sampling_mode="native" if native else "legacy")
        job = Job(sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=base), family=family),
                  script_args=(True, "Mixture of Diffusers", 64, 64, 0, 4, "random", False, mode),
                  extra_generation_params={}, is_hr_pass=hr, enable_hr=True)
        unexpected = []
        other = types.SimpleNamespace(args_from=0, args_to=0, process_before_every_sampling=lambda *a, **kw: unexpected.append(True))
        runner = types.SimpleNamespace(ordered_scripts=lambda _: [other, md])
        scripts.ScriptRunner.process_before_every_sampling(runner, job, native_gallery=gallery)
        assert bool(unexpected) != gallery
        wrapper = job.sd_model.forge_objects.unet.model_options['model_function_wrapper']
        x = torch.randn(1, 16, 1, 16, 16)
        for phase in ([True] if gallery else [False, True] if native else [hr]):
            job.is_hr_pass = phase
            use = mode == "Both passes" or phase == (mode == "Hires pass only")
            y = wrapper(lambda t, sigma, **c: t, dict(input=x, timestep=torch.ones(1), c={}, cond_or_uncond=[0]))
            assert torch.allclose(x, y)
            assert upstream == ([4] if use else [1]), (mode, phase, upstream)
            upstream.clear()
        if job.extra_generation_params:
            assert job.extra_generation_params["multidiffusion_apply_to"] == mode

    for mode in mod.PASSES:
        run(mode)
        run(mode, gallery=True)
        run(mode, native=False)
        run(mode, native=False, hr=True)


def test_sampling_hook_rejects_invalid_requests():
    from unittest.mock import Mock, patch

    from starlette.exceptions import HTTPException
    from modules import scripts

    job = types.SimpleNamespace(script_args=())
    reject = HTTPException(status_code=422, detail="Conflicting references")
    first = types.SimpleNamespace(filename="sample.py", args_from=0, args_to=0, supports_native_gallery=True,
                                  process_before_every_sampling=Mock(side_effect=reject))
    last = types.SimpleNamespace(args_from=0, args_to=0, process_before_every_sampling=Mock())
    runner = types.SimpleNamespace(ordered_scripts=lambda _: [first, last])
    for gallery in (True, False):
        try:
            scripts.ScriptRunner.process_before_every_sampling(runner, job, native_gallery=gallery)
        except HTTPException as exc:
            assert exc is reject
        else:
            raise AssertionError("An explicit rejection must stop sampling")
    last.process_before_every_sampling.assert_not_called()
    first.process_before_every_sampling.side_effect = ValueError("ordinary extension failure")
    with patch.object(scripts.errors, "report") as report:
        scripts.ScriptRunner.process_before_every_sampling(runner, job)
        report.assert_called_once()
    last.process_before_every_sampling.assert_called_once_with(job)


def test_anima_global_positions():
    from comfy.ldm.anima.model import Anima
    from comfy.ldm.cosmos.position_embedding import VideoRopePosition3DEmb
    ext = os.path.join(ROOT, "extensions-builtin", "sd_forge_multidiffusion")
    td = _load_module("test_anima_grid", os.path.join(ext, "lib_multidiffusion", "tiled_diffusion.py"), ext)
    base = _make_patcher()
    model = Anima.__new__(Anima)
    torch.nn.Module.__init__(model)
    model.patch_spatial = 2
    model.pos_embedder = VideoRopePosition3DEmb(head_dim=64, len_h=24, len_w=24, len_t=1)
    base.model.diffusion_model = model
    full = model.pos_embedder.generate_embeddings((1, 1, 14, 18, 1), device="cpu").reshape(14, 18, 32, 2, 2)
    for method in ("MultiDiffusion", "Mixture of Diffusers"):
        patched, = td.TiledDiffusion().apply(base, method, 128, 128, 32, 4)
        wrapper = patched.model_options['model_function_wrapper']
        assert wrapper.patch_size == 2
        x = torch.randn(2, 16, 1, 28, 36)
        captured = []
        def forward(tile, sigma, **c):
            hook = c["transformer_options"]["patches"]["attn1_patch"][0]
            captured.append(hook(None, None, None)["pe"])
            return tile
        wrapper(forward, dict(input=x, timestep=torch.ones(2), c={}, cond_or_uncond=[0, 1]))
        assert len(captured) == len(wrapper.batched_bboxes) == 2
        for pos, boxes in zip(captured, wrapper.batched_bboxes):
            for i, box in enumerate(boxes):
                assert box.y % 2 == box.x % 2 == 0
                y, x0 = box.y // 2, box.x // 2
                expected = full[y:y+8, x0:x0+8].reshape(1, 64, 1, 32, 2, 2)
                torch.testing.assert_close(pos[2*i:2*i+2], expected.expand(2, -1, -1, -1, -1, -1))

        # One axis shorter than the tile, or the last row/column ending on
        # an odd edge. Padded Q/K must always have one rotary per token.
        for height, width in [(15, 36), (36, 15), (29, 36), (36, 29)]:
            captured.clear()
            x = torch.randn(2, 16, 1, height, width)
            wrapper(forward, dict(input=x, timestep=torch.ones(2), c={}, cond_or_uncond=[0, 1]))
            rows, cols = (height + 1) // 2, (width + 1) // 2
            full_grid = model.pos_embedder.generate_embeddings((1, 1, rows, cols, 1), device="cpu").reshape(rows, cols, 32, 2, 2)
            assert len(captured) == len(wrapper.batched_bboxes) > 0
            for pos, boxes in zip(captured, wrapper.batched_bboxes):
                for i, box in enumerate(boxes):
                    h, w = (box.h + 1) // 2, (box.w + 1) // 2
                    y, x0 = box.y // 2, box.x // 2
                    expected = full_grid[y:y+h, x0:x0+w].reshape(1, h*w, 1, 32, 2, 2)
                    torch.testing.assert_close(pos[2*i:2*i+2], expected.expand(2, -1, -1, -1, -1, -1))


def test_tiled_diffusion_easycache_and_forecast_cache_isolation():
    import uuid
    import comfy.latent_formats
    import comfy.model_base
    import comfy.model_patcher
    import comfy.model_sampling
    import comfy.patcher_extension
    from modules_forge.comfy_recipes import easycache as ec_mod

    ext_root = os.path.join(ROOT, "extensions-builtin", "sd_forge_multidiffusion")
    td_mod = _load_module("test_td_ec", os.path.join(ext_root, "lib_multidiffusion", "tiled_diffusion.py"), ext_root)

    class _QuadModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dtype = torch.float32
            self.patch_size = 1
            self.calls = 0

        def _forward(self, x, timesteps, context=None, transformer_options={}, **kwargs):
            self.calls += 1
            return -0.05 * x

        def forward(self, x, timesteps, context=None, transformer_options={}, **kwargs):
            return comfy.patcher_extension.WrapperExecutor.new_class_executor(
                self._forward,
                self,
                comfy.patcher_extension.get_all_wrappers(
                    comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, transformer_options
                ),
            ).execute(x, timesteps, context=context, transformer_options=transformer_options, **kwargs)

    def _make_flow_patcher():
        ms_cls = type("FlowCONST", (comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST), {})
        ms = ms_cls()
        ms.set_parameters(shift=5.0, multiplier=1.0)

        class _Base(comfy.model_base.BaseModel):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.diffusion_model = _QuadModel()
                self.model_config = types.SimpleNamespace(unet_config={}, manual_cast_dtype=None, sampling_settings={})
                self.model_type = comfy.model_base.ModelType.FLOW
                self.model_sampling = ms
                self.latent_format = comfy.latent_formats.Flux2()
                self.memory_usage_factor = 1.0
                self.memory_usage_factor_conds = ()
                self.manual_cast_dtype = None
                self.device = torch.device("cpu")
                self.current_patcher = None
                self.concat_keys = ()
                self.adm_channels = 0

        return comfy.model_patcher.ModelPatcher(
            _Base(), load_device=torch.device("cpu"), offload_device=torch.device("cpu")
        )

    sigmas = torch.linspace(0.95, 0.1, 6)
    for method in ("MultiDiffusion", "Mixture of Diffusers", "SpotDiffusion"):
        ref_out = None
        for tile_bs in (1, 2, 4):
            mp = _make_flow_patcher()
            mp = ec_mod.easycache(mp, reuse_threshold=0.2, start_percent=0.0, end_percent=1.0, verbose=False)
            (mp,) = td_mod.TiledDiffusion().apply(mp, method, 256, 256, 64, tile_bs)
            holder = mp.model_options["transformer_options"]["easycache"]
            holder.prepare_timesteps(mp.model.model_sampling)
            wrapper = mp.model_options["model_function_wrapper"]

            # N=4 (p.batch_size=2 x cond+uncond) with sharply distinct quadrant values
            x = torch.zeros(4, 128, 28, 28)
            x[:, :, :14, :14] = 1.0
            x[:, :, :14, 14:] = 2.0
            x[:, :, 14:, :14] = 3.0
            x[:, :, 14:, 14:] = 100.0
            u_pos, u_neg = uuid.uuid4(), uuid.uuid4()
            dm_key = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
            orig_dm_keys = set(mp.wrappers.get(dm_key, {}).keys())

            for s_idx in range(5):
                holder.skip_current_step = False
                t = sigmas[s_idx : s_idx + 1].expand(4)
                to = dict(mp.model_options["transformer_options"])
                to["wrappers"] = mp.wrappers
                to["sigmas"] = t
                to["sample_sigmas"] = sigmas
                to["uuids"] = [u_pos, u_neg]
                to["cond_or_uncond"] = [0, 1]
                out = wrapper(
                    lambda x_in, t_in, **c: mp.model.diffusion_model(x_in, t_in, **c),
                    {"input": x, "timestep": t, "c": {"transformer_options": to}, "cond_or_uncond": [0, 1]},
                )
                assert set(mp.wrappers.get(dm_key, {}).keys()) == orig_dm_keys
                q0_err = (out[:, :, 2, 2] - (-0.05 * x[:, :, 2, 2])).abs().max().item()
                q3_err = (out[:, :, 25, 25] - (-0.05 * x[:, :, 25, 25])).abs().max().item()
                assert q0_err < 0.05, f"{method} tile_bs={tile_bs}: Q0 cross-tile bleed {q0_err}"
                assert q3_err < 0.5, f"{method} tile_bs={tile_bs}: Q3 error {q3_err}"
                x = x + 0.01 * out

            if method == "SpotDiffusion":
                assert holder.total_steps_skipped == 0
                assert len(holder.uuid_cache_diffs) == 0
            else:
                assert holder.total_steps_skipped > 0
                assert len(holder.uuid_cache_diffs) == 8  # 4 tiles x (cond + uncond)
                if ref_out is None:
                    ref_out = x
                else:
                    torch.testing.assert_close(x, ref_out, atol=1e-4, rtol=1e-4)

    # ForecastCache with MultiDiffusion (unique tile keys) and SpotDiffusion (bypassed)
    sigmas_fc = torch.linspace(0.95, 0.05, 10)
    for method in ("MultiDiffusion", "SpotDiffusion"):
        mp = _make_flow_patcher()
        mp = ec_mod.forecast_cache(mp, reuse_threshold=0.5, start_percent=0.0, end_percent=1.0, max_skip=2)
        (mp,) = td_mod.TiledDiffusion().apply(mp, method, 256, 256, 64, 4)
        cache = mp.model_options["transformer_options"]["forecast_cache"]
        cache.prepare(sigmas_fc, mp.model.model_sampling)
        wrapper = mp.model_options["model_function_wrapper"]
        x = torch.zeros(1, 128, 28, 28)
        x[:, :, :14, :14] = 1.0
        x[:, :, 14:, 14:] = 100.0
        u = uuid.uuid4()
        for s_idx in range(8):
            cache.passes = {}
            t = sigmas_fc[s_idx : s_idx + 1]
            to = dict(mp.model_options["transformer_options"])
            to["wrappers"] = mp.wrappers
            to["sigmas"] = t
            to["sample_sigmas"] = sigmas_fc
            to["uuids"] = [u]
            to["cond_or_uncond"] = [0]
            out = wrapper(
                lambda x_in, t_in, **c: mp.model.diffusion_model(x_in, t_in, **c),
                {"input": x, "timestep": t, "c": {"transformer_options": to}, "cond_or_uncond": [0]},
            )
            q0_err = abs(out[0, 0, 2, 2].item() - (-0.05 * x[0, 0, 2, 2].item()))
            assert q0_err < 0.05, f"ForecastCache {method}: q0_err={q0_err}"
            x = x + 0.01 * out
        if method == "SpotDiffusion":
            assert cache.forecast_calls == 0 and len(cache.history) == 0
        else:
            assert cache.forecast_calls > 0 and len(cache.history) == 4


def test_feature_gate_spatial_2d_and_cads():
    from modules import paths_internal
    from modules_forge import feature_gate

    builtin_file = os.path.join(paths_internal.extensions_builtin_dir, "sd_forge_multidiffusion", "scripts", "forge_multidiffusion.py")
    third_party_file = os.path.join(paths_internal.extensions_dir, "sd-webui-cads-reforge", "scripts", "cads.py")

    def make_script(title, args_from, args_to, filename):
        cls = type("S", (), {"process": lambda *a: None})
        return types.SimpleNamespace(title=lambda: title, args_from=args_from, args_to=args_to, filename=filename, __class__=cls)

    class _DummyScript:
        def process(self):
            pass

    md_script = make_script("MultiDiffusion Integrated", 0, 8, builtin_file)
    cads_script = _DummyScript()
    cads_script.title = lambda: "CADS"
    cads_script.args_from = 8
    cads_script.args_to = 16
    cads_script.filename = third_party_file

    def run_gate(fam):
        p = types.SimpleNamespace(
            sd_model=types.SimpleNamespace(family=fam),
            script_args=(True, "MultiDiffusion", 768, 768, 64, 4, "random", True, True, 0.6, 0.9, 0.25, 1.0, True, False, "Both (crossattn + pooled)"),
            extra_generation_params={},
            get_token_merging_ratio=lambda: 0.0,
        )
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            feature_gate.apply(p, [md_script, cads_script])
        return p, out.getvalue().splitlines()

    moss_4d = types.SimpleNamespace(name="MOSSImage", label="MOSS-Image", sampling_mode="native", caps={"latent_dims": 4, "nested": False}, verified=False)
    anima_5d = types.SimpleNamespace(name="Anima", label="Anima", sampling_mode="native", caps={"latent_dims": 5, "nested": False}, verified=False)
    audio_3d = types.SimpleNamespace(name="StableAudio1", label="Stable Audio", sampling_mode="native", caps={"latent_dims": 3, "nested": False}, verified=False)
    ltx_av = types.SimpleNamespace(name="LTXAV", label="LTX-AV", sampling_mode="native", caps={"latent_dims": 5, "nested": True}, verified=False)

    for ok_fam in (moss_4d, anima_5d):
        p_ok, lines_ok = run_gate(ok_fam)
        assert p_ok.script_args[0] is True, f"MultiDiffusion skipped unexpectedly on {ok_fam.name}"
        assert lines_ok == [], f"Unexpected gate notice on {ok_fam.name}: {lines_ok}"

    for skip_fam in (audio_3d, ltx_av):
        p_skip, lines_skip = run_gate(skip_fam)
        assert p_skip.script_args[0] is False, f"MultiDiffusion should be skipped on {skip_fam.name}"
        assert any("4D or 5D non-nested latents" in ln for ln in lines_skip), lines_skip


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

        tests = [
            test_tiled_diffusion_flux2_global_rope_and_bf16,
            test_tiled_diffusion_5d_and_c_concat_bugfix,
            test_spot_diffusion_without_store_sigmas,
            test_controlnet_fallback_wrapper_chaining_and_script_ui,
            test_multidiffusion_passes_and_gallery,
            test_sampling_hook_rejects_invalid_requests,
            test_anima_global_positions,
            test_tiled_diffusion_easycache_and_forecast_cache_isolation,
            test_feature_gate_spatial_2d_and_cads,
        ]
        for fn in tests:
            fn()
            print(f"PASS {fn.__name__}")
    print("OK")
    return 0


def test_block3_wave_b():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
