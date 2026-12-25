"""CPU unit & regression tests for Phase 3 flow, caching, memory, upscaler, VAE I/O, and inpaint optimizations."""

from __future__ import annotations

import importlib
import importlib.util
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import uuid
from unittest import mock

import numpy as np
import safetensors.torch
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_module(name: str, *rel_parts: str):
    path = os.path.join(ROOT, *rel_parts)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_checks() -> dict[str, bool]:
    import comfy.conds
    import comfy.model_management as model_management
    import comfy.samplers as comfy_samplers
    import comfy.sd as comfy_sd
    from modules import (
        devices,
        images,
        masking,
        modelloader,
        processing,
        prompt_parser,
        script_callbacks,
        scripts,
        sd_models,
        sd_samplers_cfg_denoiser,
        shared,
        upscaler,
        upscaler_utils,
    )
    from modules_forge import forge_memory, native_pipeline, role_loader, sampling_host, vae_nan
    from scripts import postprocessing_upscale

    checks: dict[str, bool] = {}

    # ------------------------------------------------------------------
    # 1. Native conditioning cache + Hires reuse + safe CFG=1.0 skip + SDXL cached_params
    # ------------------------------------------------------------------
    native_pipeline.clear_cond_cache()

    class _FakeClip:
        def __init__(self):
            self.calls = []
            self.patcher = types.SimpleNamespace(patches_uuid="u1")
            self.cond_stage_model = object()

        def tokenize(self, text):
            return {"t": [[(1, 1.0)]], "text": text}

        def encode_from_tokens_scheduled(self, tokens):
            self.calls.append(tokens["text"])
            val = float(len(tokens["text"]))
            return [[torch.full((1, 2, 4), val), {"pooled_output": torch.ones((1, 4))}]]

    fake_clip = _FakeClip()
    fake_unet = types.SimpleNamespace(model_options={})
    fake_family = types.SimpleNamespace(
        cls="Anima",
        kind="image",
        label="Anima",
        name="Anima",
        negative_cond=None,
        text_route="weighted",
        guider=None,
        recipes={},
        size_multiple=8,
        latent={"spatial": 8},
        decode_tiled=None,
        stages=None,
        variants=None,
        defaults=None,
    )
    fake_sd_model = types.SimpleNamespace(
        family=fake_family,
        filename="/tmp/fake_anima.safetensors",
        forge_objects=types.SimpleNamespace(clip=fake_clip, unet=fake_unet, vae=None),
    )

    def _make_native_p(**overrides):
        base = dict(
            sd_model=fake_sd_model,
            extra_generation_params={},
            is_hr_pass=False,
            cfg_scale=5.0,
            hr_cfg=0.0,
            steps=20,
            hr_second_pass_steps=10,
            prompts=["a cat"],
            negative_prompts=["bad"],
            hr_prompts=["a cat"],
            hr_negative_prompts=["bad"],
            scripts=None,
            script_args=(),
            extra_network_data={},
            hr_extra_network_data={},
            hr_checkpoint_info=None,
            refiner_cfg_scale=None,
            refiner_sampler=None,
            refiner_scheduler=None,
            seeds=[1],
            subseeds=[1],
            subseed_strength=0.0,
            width=64,
            height=64,
            hr_upscale_to_x=64,
            hr_upscale_to_y=64,
            hr_upscaler="Lanczos",
            denoising_strength=0.5,
            sampler_name="Euler",
            scheduler="Automatic",
            hr_sampler_name=None,
            hr_scheduler=None,
            latent_scale_mode=None,
            truncate_x=0,
            truncate_y=0,
            save_samples=lambda: False,
            firstpass_image=None,
        )
        base.update(overrides)
        return types.SimpleNamespace(**base)

    prev_persist = shared.opts.data.get("persistent_cond_cache", True)
    try:
        shared.opts.data["persistent_cond_cache"] = True
        p1 = _make_native_p()
        with mock.patch.object(native_pipeline, "edit_references", return_value=None):
            s1 = native_pipeline.conds(p1, fake_clip, "a cat", "bad", 20, cfg=5.0, unet=fake_unet)
            # Mutate returned extra dict (like prompt_route.set_ranges) to verify isolation
            s1[0][0][0][1][0][1]["timestep_start"] = 0.5
            s2 = native_pipeline.conds(p1, fake_clip, "a cat", "bad", 30, cfg=5.0, unet=fake_unet)
            cache_hit_ok = (
                len(fake_clip.calls) == 2  # only pos + neg once, 2nd call (different steps, no schedule) hit cache
                and "timestep_start" not in s2[0][0][0][1][0][1]
            )
            # LoRA / patcher uuid and current_lora_hash invalidation
            fake_clip.patcher.patches_uuid = "u2"
            native_pipeline.conds(p1, fake_clip, "a cat", "bad", 20, cfg=5.0, unet=fake_unet)
            uuid_inval_ok = len(fake_clip.calls) == 4
            fake_sd_model.current_lora_hash = "[['loraA.safetensors', 0.8, 0.8]]"
            native_pipeline.conds(p1, fake_clip, "a cat", "bad", 20, cfg=5.0, unet=fake_unet)
            lora_hash_inval_ok = len(fake_clip.calls) == 6
            fake_sd_model.current_lora_hash = ""

            # CFG == 1.0 skips negative TE when safe
            fake_clip.calls.clear()
            native_pipeline.clear_cond_cache()
            p_cfg1 = _make_native_p(cfg_scale=1.0)
            s_cfg1 = native_pipeline.conds(p_cfg1, fake_clip, "a dog", "neg text", 20, cfg=1.0, unet=fake_unet)
            cfg1_skip_ok = len(fake_clip.calls) == 1 and fake_clip.calls == ["a dog"] and len(s_cfg1[1]) == 1

            # CFG == 1.0 does NOT skip negative when disable_cfg1_optimization or enabled guidance script present
            fake_clip.calls.clear()
            native_pipeline.clear_cond_cache()
            unet_pag = types.SimpleNamespace(model_options={"disable_cfg1_optimization": True})
            native_pipeline.conds(p_cfg1, fake_clip, "a dog", "neg text", 20, cfg=1.0, unet=unet_pag)
            cfg1_guard_mopts_ok = len(fake_clip.calls) == 2

            class _FakePAGScript:
                args_from = 0
                args_to = 2

            fake_clip.calls.clear()
            native_pipeline.clear_cond_cache()
            p_pag = _make_native_p(
                cfg_scale=1.0,
                scripts=types.SimpleNamespace(alwayson_scripts=[_FakePAGScript()], scripts=[]),
                script_args=[True, 1.5],
            )
            native_pipeline.conds(p_pag, fake_clip, "a dog", "neg text", 20, cfg=1.0, unet=fake_unet)
            cfg1_guard_script_ok = len(fake_clip.calls) == 2

            # Persistent cache disabled forces re-encode
            shared.opts.data["persistent_cond_cache"] = False
            fake_clip.calls.clear()
            native_pipeline.clear_cond_cache()
            native_pipeline.conds(p1, fake_clip, "a fox", "bad", 20, cfg=5.0, unet=fake_unet)
            native_pipeline.conds(p1, fake_clip, "a fox", "bad", 20, cfg=5.0, unet=fake_unet)
            disable_cache_ok = len(fake_clip.calls) == 4
            shared.opts.data["persistent_cond_cache"] = True

            # Hires reuses base_scheduled without calling conds() when prompts match
            fake_clip.calls.clear()
            native_pipeline.clear_cond_cache()
            p_hr = _make_native_p(
                prompts=["a bird"],
                negative_prompts=["ugly"],
                hr_prompts=["a bird"],
                hr_negative_prompts=["ugly"],
            )
            base_sched = [native_pipeline.conds(p_hr, fake_clip, "a bird", "ugly", 20, cfg=5.0, unet=fake_unet)]
            assert len(fake_clip.calls) == 2
            captured_sched = []
            with mock.patch.object(native_pipeline, "upscale", return_value=torch.zeros(1, 4, 8, 8)), \
                    mock.patch.object(native_pipeline, "passes", side_effect=lambda *a, **kw: (captured_sched.append(a[5]), a[3])[1]), \
                    mock.patch.object(native_pipeline, "conds", side_effect=AssertionError("hires should reuse base_scheduled")):
                native_pipeline.hires(
                    p_hr, fake_family, fake_unet, fake_sd_model.forge_objects, torch.zeros(1, 4, 8, 8),
                    base_ms=types.SimpleNamespace(), base_scheduled=base_sched, base_groups=[[0]],
                    base_prompts=["a bird"], base_neg=["ugly"], base_cfg=5.0, base_steps=20,
                )
            # And when hr_prompts differs, hires DOES re-encode via conds()
            p_hr_diff = _make_native_p(
                prompts=["a bird"],
                negative_prompts=["ugly"],
                hr_prompts=["a different owl"],
                hr_negative_prompts=["ugly"],
            )
            with mock.patch.object(native_pipeline, "upscale", return_value=torch.zeros(1, 4, 8, 8)), \
                    mock.patch.object(native_pipeline, "passes", side_effect=lambda *a, **kw: a[3]):
                native_pipeline.hires(
                    p_hr_diff, fake_family, fake_unet, fake_sd_model.forge_objects, torch.zeros(1, 4, 8, 8),
                    base_ms=types.SimpleNamespace(), base_scheduled=base_sched, base_groups=[[0]],
                    base_prompts=["a bird"], base_neg=["ugly"], base_cfg=5.0, base_steps=20,
                )
            hires_reuse_ok = len(captured_sched) == 1 and len(fake_clip.calls) == 4 and "a different owl" in fake_clip.calls
    finally:
        shared.opts.data["persistent_cond_cache"] = prev_persist
        native_pipeline.clear_cond_cache()

    checks["native cond cache hits, isolates mutations, invalidates on patch/opt changes, guards CFG=1, and reuses base conds in hires"] = (
        cache_hit_ok and uuid_inval_ok and lora_hash_inval_ok and cfg1_skip_ok and cfg1_guard_mopts_ok and cfg1_guard_script_ok and disable_cache_ok and hires_reuse_ok
    )

    # SDXL cached_params uses prompt_parser AST (not raw '[' substring) and keeps uc/hr_uc populated at cfg=1.0
    has_sched = processing.StableDiffusionProcessing._prompt_has_schedule
    ast_sched_ok = (
        not has_sched("plain prompt")
        and not has_sched("a [deemphasized] subject")
        and not has_sched(r"escaped \[a:b:0.5\] text")
        and has_sched("a [cat:dog:0.5] morph")
        and has_sched("a [cat|dog] alternate")
        and has_sched("a [cat:dog:50] late switch")
    )
    dummy_proc = object.__new__(processing.StableDiffusionProcessing)
    dummy_proc.width = 1024
    dummy_proc.height = 1024
    fake_sdxl_model = types.SimpleNamespace(
        sd_checkpoint_info="ckptA",
        is_sdxl=True,
        cond_stage_key="txt",
        cond_stage_model=object(),
        forge_objects=types.SimpleNamespace(unet=types.SimpleNamespace(model_options={})),
        get_learned_conditioning=lambda texts: torch.ones((len(texts), 77, 4), dtype=torch.float32),
    )
    orig_sd_m = sd_models.model_data.sd_model
    orig_was_loaded = sd_models.model_data.was_loaded_at_least_once
    sd_models.model_data.sd_model = fake_sdxl_model
    sd_models.model_data.was_loaded_at_least_once = True
    try:
        plain_a = dummy_proc.cached_params(prompt_parser.SdConditioning(["a [soft] cat"], width=1024, height=1024), 20, {}, hires_steps=None)
        plain_b = dummy_proc.cached_params(prompt_parser.SdConditioning(["a [soft] cat"], width=1024, height=1024), 20, {}, hires_steps=10)
        sched_a = dummy_proc.cached_params(prompt_parser.SdConditioning(["a [cat:dog:0.5]"], width=1024, height=1024), 20, {}, hires_steps=None)
        sched_b = dummy_proc.cached_params(prompt_parser.SdConditioning(["a [cat:dog:0.5]"], width=1024, height=1024), 20, {}, hires_steps=10)
        p_cfg1_t2i = processing.StableDiffusionProcessingTxt2Img(
            sd_model=fake_sdxl_model,
            prompt="a cat",
            negative_prompt="lowres",
            cfg_scale=1.0,
            enable_hr=True,
            steps=10,
            sampler_name="Euler",
        )
        p_cfg1_t2i.prompts = ["a cat"]
        p_cfg1_t2i.negative_prompts = ["lowres"]
        p_cfg1_t2i.hr_prompts = ["a cat"]
        p_cfg1_t2i.hr_negative_prompts = ["lowres"]
        p_cfg1_t2i.hr_upscale_to_x = 1024
        p_cfg1_t2i.hr_upscale_to_y = 1024
        p_cfg1_t2i.extra_network_data = {}
        p_cfg1_t2i.hr_extra_network_data = {}
        p_cfg1_t2i.firstpass_steps = 10
        with mock.patch.object(sd_models, "select_checkpoint", return_value="ckptB"):
            p_cfg1_t2i.setup_conds()
            p_cfg1_t2i.calculate_hr_conds()
        sdxl_uc_populated_ok = p_cfg1_t2i.uc is not None and p_cfg1_t2i.hr_uc is not None
    finally:
        sd_models.model_data.sd_model = orig_sd_m
        sd_models.model_data.was_loaded_at_least_once = orig_was_loaded

    checks["SDXL cached_params uses prompt_parser AST schedule detection and preserves uc/hr_uc at cfg=1.0"] = (
        ast_sched_ok and plain_a == plain_b and sched_a != sched_b and sdxl_uc_populated_ok
    )

    # ------------------------------------------------------------------
    # 2. Pressure-gated devices.torch_gc() & lock-free interrupt fast-path
    # ------------------------------------------------------------------
    with mock.patch.object(model_management, "soft_empty_cache") as mock_soft_gc, \
            mock.patch.object(model_management, "cpu_mode", return_value=False), \
            mock.patch.object(model_management, "get_torch_device", return_value=torch.device("cuda", 0)), \
            mock.patch.object(model_management, "get_total_memory", return_value=24 * 1024**3):
        with mock.patch.object(model_management, "vram_state", model_management.VRAMState.HIGH_VRAM):
            devices.torch_gc()
            hi_skipped = mock_soft_gc.call_count == 0
            devices.torch_gc(force=True)
            hi_forced = mock_soft_gc.call_count == 1
        with mock.patch.object(model_management, "vram_state", model_management.VRAMState.NORMAL_VRAM):
            with mock.patch.object(model_management, "get_free_memory", return_value=10 * 1024**3):
                devices.torch_gc()
                norm_plenty_skipped = mock_soft_gc.call_count == 1
            with mock.patch.object(model_management, "get_free_memory", return_value=1 * 1024**3):
                devices.torch_gc()
                norm_pressure_flushed = mock_soft_gc.call_count == 2

    # Lock-free interrupt fast-path
    class _SpyLock:
        def __init__(self):
            self.enters = 0

        def __enter__(self):
            self.enters += 1

        def __exit__(self, *a):
            pass

    spy_lock = _SpyLock()
    orig_lock = model_management.interrupt_processing_mutex
    orig_flag = model_management.interrupt_processing
    try:
        model_management.interrupt_processing_mutex = spy_lock
        model_management.interrupt_processing = False
        model_management.throw_exception_if_processing_interrupted()
        lock_free_ok = spy_lock.enters == 0
        model_management.interrupt_processing = True
        raised_int = False
        try:
            model_management.throw_exception_if_processing_interrupted()
        except model_management.InterruptProcessingException:
            raised_int = True
        locked_raise_ok = raised_int and spy_lock.enters == 1 and model_management.interrupt_processing is False
    finally:
        model_management.interrupt_processing_mutex = orig_lock
        model_management.interrupt_processing = orig_flag

    checks["pressure-gated devices.torch_gc and lock-free throw_exception_if_processing_interrupted work cleanly"] = (
        hi_skipped and hi_forced and norm_plenty_skipped and norm_pressure_flushed and lock_free_ok and locked_raise_ok
    )

    # ------------------------------------------------------------------
    # 3. sd_models.load_model warm fast-path + role_loader cache + streaming safe_open
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as td:
        st_path = os.path.join(td, "warm.safetensors")
        t_ref = {"w": torch.arange(12, dtype=torch.float32).reshape(3, 4)}
        safetensors.torch.save_file(t_ref, st_path)

        loaded_obj = types.SimpleNamespace(
            filename=st_path,
            sd_checkpoint_info=types.SimpleNamespace(filename=st_path, title="warm.safetensors"),
            load_settings={"vae_file": None},
        )
        ckpt_info = types.SimpleNamespace(filename=st_path, title="warm.safetensors", short_title="warm", sha256="0" * 64, is_safetensors=True)
        with mock.patch.object(sd_models.model_data, "loaded_sd_models", [loaded_obj]), \
                mock.patch.object(sd_models.model_data, "sd_model", loaded_obj), \
                mock.patch.object(sd_models.model_data, "set_sd_model", lambda m, already_loaded=False: None), \
                mock.patch.object(sd_models, "load_settings_changed", return_value=None), \
                mock.patch.object(sd_models.sd_vae, "resolve_vae", return_value=types.SimpleNamespace(vae=None)), \
                mock.patch.object(sd_models.model_dirs, "ensure_file_volume_available", side_effect=AssertionError("should not probe disk on warm load")), \
                mock.patch.object(sd_models.role_loader, "reject", side_effect=AssertionError("should not call reject on warm load")):
            res_warm = sd_models.load_model(ckpt_info)
        warm_fast_ok = res_warm is loaded_obj

        # role_loader.rejection caches by (abspath, mtime_ns, size) and invalidates on file change
        role_loader.clear_rejection_cache()
        with mock.patch.object(role_loader, "_rejection_uncached", wraps=role_loader._rejection_uncached) as spy_rej, \
                mock.patch("modules.model_dirs.ensure_file_volume_available"):
            r1 = role_loader.rejection(st_path)
            r2 = role_loader.rejection(st_path)
            cache_rej_ok = r1 is None and r2 is None and spy_rej.call_count == 1
            # Modify file size & mtime -> must re-scan
            safetensors.torch.save_file({"w": torch.zeros(4, 4, dtype=torch.float32), "b": torch.ones(4)}, st_path)
            st_now = os.stat(st_path)
            os.utime(st_path, ns=(st_now.st_atime_ns, st_now.st_mtime_ns + 1_000_000))
            role_loader.rejection(st_path)
            inval_rej_ok = spy_rej.call_count == 2

        # read_state_dict streaming safe_open under disable_mmap=True
        prev_dm = shared.opts.data.get("disable_mmap_load_safetensors", False)
        try:
            shared.opts.data["disable_mmap_load_safetensors"] = True
            safetensors.torch.save_file(t_ref, st_path)
            with mock.patch("modules.model_dirs.ensure_file_volume_available"):
                sd_loaded = sd_models.read_state_dict(st_path, map_location="cpu")
            stream_open_ok = "w" in sd_loaded and torch.equal(sd_loaded["w"], t_ref["w"])
        finally:
            shared.opts.data["disable_mmap_load_safetensors"] = prev_dm

    checks["sd_models.load_model avoids warm disk opens, role_loader caches by mtime/size, and disable_mmap streams via safe_open"] = (
        warm_fast_ok and cache_rej_ok and inval_rej_ok and stream_open_ok
    )

    # ------------------------------------------------------------------
    # 4. Spandrel BF16 guard across real architectures + SwinIR/ScuNET + Extras cache key
    # ------------------------------------------------------------------
    from spandrel.architectures.ATD.__arch.atd_arch import ATD
    from spandrel.architectures.DAT.__arch.DAT import DAT
    from spandrel.architectures.DRCT.__arch.drct_arch import DRCT
    from spandrel.architectures.GRL.__arch.grl import GRL
    from spandrel.architectures.HAT.__arch.HAT import HAT
    from spandrel.architectures.SCUNet.__arch.SCUNet import SCUNet
    from spandrel.architectures.Swin2SR.__arch.Swin2SR import Swin2SR
    from spandrel.architectures.SwinIR.__arch.SwinIR import SwinIR
    from spandrel_extra_arches.architectures.SRFormer.__arch.SRFormer import SRFormer

    bf16_arches = {
        "ATD": ATD(img_size=32, in_chans=3, embed_dim=24, depths=(2,), num_heads=(2,), window_size=4, category_size=8, num_tokens=8, reducted_dim=4, convffn_kernel_size=3, mlp_ratio=2.0, upscale=2, img_range=1.0, upsampler="pixelshuffle"),
        "DAT": DAT(img_size=32, in_chans=3, embed_dim=24, split_size=[4, 4], depth=[2], num_heads=[2], expansion_factor=2.0, upscale=2, img_range=1.0, resi_connection="1conv", upsampler="pixelshuffle"),
        "DRCT": DRCT(img_size=32, in_chans=3, embed_dim=24, depths=(2,), num_heads=(2,), window_size=4, mlp_ratio=2.0, upscale=2, img_range=1.0, upsampler="pixelshuffle"),
        "HAT": HAT(img_size=32, in_chans=3, embed_dim=24, depths=(2,), num_heads=(2,), window_size=4, compress_ratio=3, squeeze_factor=4, mlp_ratio=2.0, upscale=2, img_range=1.0, upsampler="pixelshuffle"),
        "SwinIR": SwinIR(img_size=32, in_chans=3, embed_dim=24, depths=(2,), num_heads=(2,), window_size=4, mlp_ratio=2.0, upscale=2, img_range=1.0, upsampler="pixelshuffle"),
        "Swin2SR": Swin2SR(img_size=32, in_chans=3, embed_dim=24, depths=(2,), num_heads=(2,), window_size=4, mlp_ratio=2.0, upscale=2, img_range=1.0, upsampler="pixelshuffle"),
        "SRFormer": SRFormer(img_size=32, in_chans=3, embed_dim=24, depths=(2,), num_heads=(2,), window_size=4, mlp_ratio=2.0, upscale=2, img_range=1.0, upsampler="pixelshuffle"),
        "GRL": GRL(img_size=32, in_channels=3, embed_dim=24, depths=(2,), num_heads_window=(2,), num_heads_stripe=(2,), window_size=4, stripe_size=[4, 8], mlp_ratio=2.0, upscale=2, upsampler="pixelshuffle"),
        "SCUNet": SCUNet(in_nc=3, config=[1, 1, 1, 1, 1, 1, 1], dim=64, input_resolution=64),
    }
    x_bf16 = torch.randn(1, 3, 24, 24, dtype=torch.bfloat16)
    x_bf16_64 = torch.randn(1, 3, 64, 64, dtype=torch.bfloat16)
    all_bf16_ok = True
    for arch_name, mod in bf16_arches.items():
        mod = mod.eval().to(torch.bfloat16)
        inp = x_bf16_64 if arch_name == "SCUNet" else x_bf16
        out = upscaler_utils._run_upscaler_tensor(mod, inp)
        param_dt = next(mod.parameters()).dtype
        if out.dtype != torch.bfloat16 or param_dt != torch.bfloat16 or torch.get_default_dtype() != torch.float32:
            print(f"BF16 FAIL on {arch_name}: out={out.dtype}, param={param_dt}, default={torch.get_default_dtype()}")
            all_bf16_ok = False
    checks["Spandrel ATD/DAT/DRCT/HAT/SwinIR/Swin2SR/SRFormer/GRL/SCUNet run natively in BF16 without FP32 downgrade"] = all_bf16_ok

    # Extras cache key: no getdata(), skips when cache <= 0, hits & differentiates when > 0
    postprocessing_upscale.upscale_cache.clear()
    script_up = postprocessing_upscale.ScriptPostprocessingUpscale()
    up_calls = []

    class _FakeScaler:
        def upscale(self, img, scale, data_path):
            up_calls.append(img.size)
            return img.resize((int(img.width * scale), int(img.height * scale)))

    fake_up = types.SimpleNamespace(name="FakeUp", data_path=None, scaler=_FakeScaler())
    img_a = Image.new("RGB", (16, 16), (10, 20, 30))
    img_b = Image.new("RGB", (16, 16), (40, 50, 60))
    prev_max_cache = shared.opts.data.get("upscaling_max_images_in_cache", 5)
    try:
        shared.opts.data["upscaling_max_images_in_cache"] = 0
        with mock.patch.object(Image.Image, "getdata", side_effect=AssertionError("must not call getdata()")):
            script_up.upscale(img_a, {}, fake_up, 0, 2.0, 0, 0, 0, False)
            script_up.upscale(img_a, {}, fake_up, 0, 2.0, 0, 0, 0, False)
        cache_off_ok = len(up_calls) == 2 and len(postprocessing_upscale.upscale_cache) == 0

        up_calls.clear()
        shared.opts.data["upscaling_max_images_in_cache"] = 2
        with mock.patch.object(Image.Image, "getdata", side_effect=AssertionError("must not call getdata()")):
            r_a1 = script_up.upscale(img_a, {}, fake_up, 0, 2.0, 0, 0, 0, False)
            r_a2 = script_up.upscale(img_a, {}, fake_up, 0, 2.0, 0, 0, 0, False)
            r_b = script_up.upscale(img_b, {}, fake_up, 0, 2.0, 0, 0, 0, False)
        cache_on_ok = len(up_calls) == 2 and r_a1 is r_a2 and r_b is not r_a1
    finally:
        shared.opts.data["upscaling_max_images_in_cache"] = prev_max_cache
        postprocessing_upscale.upscale_cache.clear()

    # torch_bgr_to_pil_image consume=True matches baseline
    bgr_t = torch.rand(1, 3, 16, 20, dtype=torch.float32)
    pil_copy = upscaler_utils.torch_bgr_to_pil_image(bgr_t.clone(), consume=False)
    pil_consume = upscaler_utils.torch_bgr_to_pil_image(bgr_t.clone(), consume=True)
    bgr_pil_ok = pil_copy.tobytes() == pil_consume.tobytes()

    checks["Extras upscale cache skips getdata() and disabled cache, and in-place torch_bgr_to_pil_image matches exactly"] = (
        cache_off_ok and cache_on_ok and bgr_pil_ok
    )

    # ------------------------------------------------------------------
    # 5. Single img2img B=4 encode, batched 2D native encode, direct GPU Hires tensor path, comfy/sd single-batch decode, batched vae_nan
    # ------------------------------------------------------------------
    # 5a. img2img single image with batch_size=4 encodes ONCE for both SDXL and native
    encode_shapes_sdxl = []
    encode_shapes_native = []
    fake_i2i_sdxl = types.SimpleNamespace(
        init_images=[Image.new("RGB", (64, 64), (120, 80, 40))],
        image_mask=None,
        latent_mask=None,
        scripts=None,
        resize_mode=0,
        width=64,
        height=64,
        batch_size=4,
        denoising_strength=0.75,
        sampler_name="Euler",
        mask_blur=0,
        mask_blur_x=0,
        mask_blur_y=0,
        inpainting_mask_invert=0,
        inpainting_fill=1,
        inpaint_full_res=False,
        inpaint_full_res_padding=0,
        mask_round=True,
        image_cfg_scale=None,
        overlay_images=None,
        color_corrections=None,
        paste_to=None,
        mask_for_overlay=None,
        mask=None,
        nmask=None,
        extra_generation_params={},
        sd_model=types.SimpleNamespace(cond_stage_key="txt", family=fake_family),
        sampler=types.SimpleNamespace(
            conditioning_key="crossattn",
            model_wrap=types.SimpleNamespace(inner_model=types.SimpleNamespace(is_sdxl_inpaint=False)),
        ),
        img2img_image_conditioning=lambda src, lat, m, r: torch.zeros(lat.shape[0], 5, 1, 1),
    )
    orig_sd_m2 = sd_models.model_data.sd_model
    sd_models.model_data.sd_model = fake_i2i_sdxl.sd_model
    try:
        with mock.patch.object(native_pipeline, "applies", return_value=False), \
                mock.patch.object(processing.sd_samplers, "create_sampler", return_value=fake_i2i_sdxl.sampler), \
                mock.patch.object(processing, "images_tensor_to_samples", side_effect=lambda im, *a: (encode_shapes_sdxl.append(tuple(im.shape)), torch.arange(im.shape[0] * 4 * 8 * 8, dtype=torch.float32).reshape(im.shape[0], 4, 8, 8))[1]), \
                mock.patch.object(devices, "torch_gc"):
            processing.StableDiffusionProcessingImg2Img.init(fake_i2i_sdxl, ["p"] * 4, [1, 2, 3, 4], [1, 2, 3, 4])
        sdxl_single_enc_ok = (
            encode_shapes_sdxl == [(1, 3, 64, 64)]
            and tuple(fake_i2i_sdxl.init_latent.shape) == (4, 4, 8, 8)
            and torch.equal(fake_i2i_sdxl.init_latent[0], fake_i2i_sdxl.init_latent[3])
        )

        fake_i2i_nat = types.SimpleNamespace(**{**fake_i2i_sdxl.__dict__, "overlay_images": None, "color_corrections": None})
        with mock.patch.object(native_pipeline, "applies", return_value=True), \
                mock.patch.object(native_pipeline, "fit", return_value=(64, 64, None)), \
                mock.patch.object(native_pipeline, "init_latent", side_effect=lambda p_, im, m: (encode_shapes_native.append(tuple(im.shape)), torch.ones(im.shape[0], 16, 8, 8))[1]):
            processing.StableDiffusionProcessingImg2Img.init(fake_i2i_nat, ["p"] * 4, [1, 2, 3, 4], [1, 2, 3, 4])
        native_single_enc_ok = (
            encode_shapes_native == [(1, 3, 64, 64)]
            and tuple(fake_i2i_nat.init_latent.shape) == (4, 16, 8, 8)
        )
    finally:
        sd_models.model_data.sd_model = orig_sd_m2

    # 5b. native_pipeline.encode batches 2D VAEs and loops 3D video VAEs
    enc2d_calls, enc3d_calls = [], []
    vae_2d = types.SimpleNamespace(latent_dim=2, not_video=True, first_stage_model=None, encode=lambda x: (enc2d_calls.append(tuple(x.shape)), torch.zeros(x.shape[0], 4, 4, 4))[1])
    vae_3d = types.SimpleNamespace(latent_dim=3, not_video=False, first_stage_model=None, encode=lambda x: (enc3d_calls.append(tuple(x.shape)), torch.zeros(x.shape[0], 16, 1, 4, 4))[1])
    native_pipeline.encode(vae_2d, torch.zeros(4, 3, 32, 32))
    native_pipeline.encode(vae_3d, torch.zeros(3, 3, 32, 32))
    batched_enc_ok = enc2d_calls == [(4, 32, 32, 3)] and enc3d_calls == [(1, 32, 32, 3)] * 3

    # 5c. Direct tensor Hires path avoids PIL/resize_image for single-tile Spandrel when save_images_before_highres_fix=False,
    # and never runs dense FP32 Lanczos-3 matmuls on CPU tensors (returns None -> fast Pillow C-SIMD fallback).
    lanczos_cpu_none = upscaler_utils.upscale_tensor_rgb(torch.full((2, 3, 16, 16), 0.5), 32, 32, upscaler_name="Lanczos") is None
    # Spandrel direct tensor path through native_pipeline.upscale (UpscalerPLKSR mock in shared.sd_upscalers)
    class _FakeSpandrelMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(1), requires_grad=False)
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return F.interpolate(x, scale_factor=2, mode="nearest")

    class UpscalerPLKSR:
        def __init__(self, m):
            self._m = m

        def load_model(self, path):
            return self._m

    sp_mod = _FakeSpandrelMod()
    fake_sp_entry = types.SimpleNamespace(name="FakePLKSR_2x", data_path="/tmp/fake.pth", scaler=UpscalerPLKSR(sp_mod))
    fake_hr_sp = _make_native_p(hr_upscale_to_x=32, hr_upscale_to_y=32, hr_upscaler="FakePLKSR_2x")
    enc_sp_shapes = []
    with mock.patch.object(shared, "sd_upscalers", [fake_sp_entry]), \
            mock.patch.object(devices, "device_esrgan", torch.device("cpu")), \
            mock.patch("modules_forge.forge_util.prepare_free_memory"), \
            mock.patch.object(native_pipeline, "decode", side_effect=lambda v, z: torch.full((z.shape[0], 16, 16, 3), 0.5)), \
            mock.patch.object(native_pipeline, "encode", side_effect=lambda v, px: (enc_sp_shapes.append(tuple(px.shape)), torch.zeros(px.shape[0], 4, 4, 4))[1]), \
            mock.patch.object(images, "resize_image", side_effect=AssertionError("Spandrel direct tensor path should not call PIL resize_image")):
        hr_sp_out = native_pipeline.upscale(fake_hr_sp, fake_family, vae_2d, torch.zeros(2, 4, 2, 2))
    direct_hires_ok = (
        lanczos_cpu_none
        and enc_sp_shapes == [(2, 3, 32, 32)]
        and tuple(hr_sp_out.shape) == (2, 4, 4, 4)
        and sp_mod.calls >= 2
    )

    # 5d. comfy/sd.py VAE.decode skips double torch.empty allocation on single-chunk batch, keeps multi-chunk working
    fake_comfy_vae = object.__new__(comfy_sd.VAE)
    fake_comfy_vae.device = torch.device("cpu")
    fake_comfy_vae.output_device = torch.device("cpu")
    fake_comfy_vae.vae_dtype = torch.float32
    fake_comfy_vae.disable_offload = False
    fake_comfy_vae.latent_dim = 2
    fake_comfy_vae.extra_1d_channel = None
    fake_comfy_vae.throw_exception_if_invalid = lambda: None
    fake_comfy_vae.seamless_pad = lambda x, *a: x
    fake_comfy_vae.seamless_crop = lambda x, *a: x
    fake_comfy_vae.spacial_compression_decode = lambda: 8
    fake_comfy_vae.vae_output_dtype = lambda: torch.float32
    fake_comfy_vae.memory_used_decode = lambda shape, dt: 100
    fake_comfy_vae.process_output = lambda x: x
    fake_comfy_vae.patcher = types.SimpleNamespace(get_free_memory=lambda dev: 1000)
    fake_comfy_vae.first_stage_model = types.SimpleNamespace(
        decode=lambda s, **kw: torch.ones((s.shape[0], 3, s.shape[2] * 2, s.shape[3] * 2), dtype=torch.float32) * 0.25
    )
    orig_empty = torch.empty
    empty_calls = []

    def _spy_empty(*args, **kwargs):
        empty_calls.append(args)
        return orig_empty(*args, **kwargs)

    with mock.patch.object(model_management, "load_models_gpu"), \
            mock.patch.object(torch, "empty", side_effect=_spy_empty):
        dec_single = fake_comfy_vae.decode(torch.zeros(2, 4, 4, 4))
    single_no_double_alloc_ok = len(empty_calls) == 0 and tuple(dec_single.shape) == (2, 8, 8, 3)

    # Multi-chunk path (free_memory = 100 -> batch_number = 1 for B = 2)
    fake_comfy_vae.patcher = types.SimpleNamespace(get_free_memory=lambda dev: 100)
    with mock.patch.object(model_management, "load_models_gpu"):
        dec_multi = fake_comfy_vae.decode(torch.zeros(2, 4, 4, 4))
    multi_chunk_ok = tuple(dec_multi.shape) == (2, 8, 8, 3) and torch.equal(dec_single, dec_multi)

    # 5e. native_pipeline._decode_rows(exact_parity=True) batches vae_nan check once across B=4 rows
    nan_checks = []
    fake_dec_vae = types.SimpleNamespace(first_stage_model=None, decode=lambda z: torch.full((z.shape[0], 8, 8, 3), 0.5))
    with mock.patch.object(vae_nan, "is_finite_output", side_effect=lambda x: (nan_checks.append(tuple(x.shape)), True)[1]):
        out_par = native_pipeline._decode_rows(fake_dec_vae, torch.zeros(4, 4, 2, 2), exact_parity=True)
    batched_nan_ok = nan_checks == [(4, 8, 8, 3)] and tuple(out_par.shape) == (4, 8, 8, 3)

    checks["single img2img B=4 encode, batched 2D encode, direct GPU Hires, zero double-alloc decode, and batched vae_nan work"] = (
        sdxl_single_enc_ok and native_single_enc_ok and batched_enc_ok and direct_hires_ok and single_no_double_alloc_ok and multi_chunk_ok and batched_nan_ok
    )

    # ------------------------------------------------------------------
    # 6. masking.fill equivalence, 1-ch latmask + torch.lerp, KSamplerX0Inpaint lerp,
    #    CFGDenoiser no-clone & cached model_options, parallel_rows cache, forge_memory cache,
    #    get_next_sequence_number mtime cache, preview factor cache
    # ------------------------------------------------------------------
    # 6a. masking.fill pyramid equivalence vs exact reference
    ys_g, xs_g = np.meshgrid(np.linspace(0, 255, 256), np.linspace(0, 255, 256), indexing="ij")
    src_arr = np.stack([xs_g, ys_g, 255 - xs_g], axis=-1).astype(np.uint8)
    src_img = Image.fromarray(src_arr, "RGB")
    m_arr = np.zeros((256, 256), dtype=np.uint8)
    m_arr[80:176, 80:176] = 255
    m_img = Image.fromarray(m_arr, "L")

    def _ref_fill(img, mask):
        im_mod = Image.new("RGBA", img.size)
        im_masked = Image.new("RGBa", img.size)
        im_masked.paste(img.convert("RGBA").convert("RGBa"), mask=ImageOps.invert(mask.convert("L")))
        im_masked = im_masked.convert("RGBa")
        for r, reps in [(256, 1), (64, 1), (16, 2), (4, 4), (2, 2), (0, 1)]:
            b = im_masked.filter(ImageFilter.GaussianBlur(r)).convert("RGBA")
            for _ in range(reps):
                im_mod.alpha_composite(b)
        return im_mod.convert("RGB")

    ref_fill_arr = np.asarray(_ref_fill(src_img, m_img), dtype=np.float32)
    fast_fill_arr = np.asarray(masking.fill(src_img, m_img), dtype=np.float32)
    fill_mae = float(np.abs(ref_fill_arr - fast_fill_arr).mean())
    fill_ok = fill_mae < 3.0 and fast_fill_arr.shape == ref_fill_arr.shape

    # 6b. 1-channel 'L' latmask in processing.py
    fake_inpaint = types.SimpleNamespace(**{**fake_i2i_sdxl.__dict__, "batch_size": 1, "image_mask": m_img, "overlay_images": None, "color_corrections": None})
    orig_sd_m3 = sd_models.model_data.sd_model
    sd_models.model_data.sd_model = fake_inpaint.sd_model
    try:
        with mock.patch.object(native_pipeline, "applies", return_value=False), \
                mock.patch.object(processing.sd_samplers, "create_sampler", return_value=fake_inpaint.sampler), \
                mock.patch.object(processing, "images_tensor_to_samples", return_value=torch.zeros(1, 4, 8, 8)), \
                mock.patch.object(devices, "torch_gc"):
            processing.StableDiffusionProcessingImg2Img.init(fake_inpaint, ["p"], [1], [1])
    finally:
        sd_models.model_data.sd_model = orig_sd_m3
    latmask_1ch_ok = tuple(fake_inpaint.nmask.shape) == (1, 8, 8) and tuple(fake_inpaint.mask.shape) == (1, 8, 8)

    # 6c. KSamplerX0Inpaint torch.lerp numeric equivalence
    inner_im = types.SimpleNamespace(
        scale_latent_inpaint=lambda x, sigma, noise, latent_image, denoise_mask: latent_image + noise * sigma
    )
    inpaint_sampler = comfy_samplers.KSamplerX0Inpaint(
        types.SimpleNamespace(inner_model=inner_im, __call__=None),
        torch.tensor([1.0, 0.0]),
    )
    inpaint_sampler.inner_model = types.SimpleNamespace(inner_model=inner_im)
    # Callable wrapper
    class _DummyInner:
        inner_model = inner_im

        def __call__(self, x, sigma, model_options={}, seed=None):
            return x * 0.8 + 0.1

    inpaint_sampler.inner_model = _DummyInner()
    inpaint_sampler.noise = torch.randn(2, 4, 8, 8)
    inpaint_sampler.latent_image = torch.randn(2, 4, 8, 8)
    x_in = torch.randn(2, 4, 8, 8)
    dm = torch.rand(2, 1, 8, 8)
    sigma = torch.tensor(0.5)
    got_inpaint = inpaint_sampler(x_in, sigma, dm)
    scaled_ref = inner_im.scale_latent_inpaint(x_in, sigma, inpaint_sampler.noise, inpaint_sampler.latent_image, dm)
    x_ref = x_in * dm + scaled_ref * (1.0 - dm)
    out_ref = (x_ref * 0.8 + 0.1) * dm + inpaint_sampler.latent_image * (1.0 - dm)
    inpaint_lerp_ok = torch.allclose(got_inpaint, out_ref, atol=1e-5)

    # 6d. CFGDenoiser.combine_denoised returns x_out directly (no clone)
    denoiser = sd_samplers_cfg_denoiser.CFGDenoiser(sampler=None)
    t_out = torch.randn(2, 4, 8, 8)
    no_clone_ok = denoiser.combine_denoised(t_out, None, None, 7.0) is t_out

    # 6e. parallel_rows_calc_cond_batch uses pass-scoped is-identity cache (no global leak, no id() ABA)
    u_base = uuid.uuid4()
    c_tensor = torch.arange(16, dtype=torch.float32).reshape(2, 2, 4)
    conds_in = [[{
        "uuid": u_base,
        "model_conds": {"c_crossattn": comfy.conds.CONDRegular(c_tensor)},
    }]]
    seen_uuids = []
    seen_vals = []

    def _fake_exec(model, c_row, xr, tr, mo):
        seen_uuids.append(c_row[0][0]["uuid"])
        seen_vals.append(float(c_row[0][0]["model_conds"]["c_crossattn"].cond.sum().item()))
        return [xr + 1.0]

    x_batch = torch.randn(2, 4, 4, 4)
    ts_batch = torch.tensor([0.5, 0.5])
    import comfy.model_patcher
    row_cache = sampling_host.RowCondsPassCache()
    pass_mo = {"_reforge_row_conds_cache": row_cache}
    with mock.patch.object(sampling_host, "_row_uuid", wraps=sampling_host._row_uuid) as spy_uuid:
        # Must survive create_model_options_clone (copy_nested_dicts) across steps!
        r_step1 = sampling_host.parallel_rows_calc_cond_batch(_fake_exec, None, conds_in, x_batch, ts_batch, comfy.model_patcher.create_model_options_clone(pass_mo))
        r_step2 = sampling_host.parallel_rows_calc_cond_batch(_fake_exec, None, conds_in, x_batch, ts_batch, comfy.model_patcher.create_model_options_clone(pass_mo))
        # Distinct cond object with same uuid MUST miss cache (strict `is` identity, zero ABA)
        c_tensor_new = torch.full((2, 2, 4), 7.0)
        conds_in_2 = [[{
            "uuid": u_base,
            "model_conds": {"c_crossattn": comfy.conds.CONDRegular(c_tensor_new)},
        }]]
        sampling_host.parallel_rows_calc_cond_batch(_fake_exec, None, conds_in_2, x_batch, ts_batch, comfy.model_patcher.create_model_options_clone(pass_mo))
    # Without pass cache in model_options or active sample_native scope, zero tensors retained globally
    assert not hasattr(sampling_host, "_ROW_CONDS_CACHE")
    parallel_rows_ok = (
        torch.equal(r_step1[0], x_batch + 1.0)
        and torch.equal(r_step2[0], x_batch + 1.0)
        and spy_uuid.call_count == 2  # step 1 missed, step 2 hit, conds_in_2 missed
        and seen_uuids[0] == seen_uuids[2]
        and seen_uuids[1] == seen_uuids[3]
        and seen_uuids[0] != seen_uuids[1]
        and seen_vals[-1] == 56.0
    )

    # 6e-bis. Verifier #26 regressions:
    # (1) KSamplerX0Inpaint uses live `is` identity (not bare id()), (2) native cond cache skips edit_latents & teardown clears it,
    # (3) read_state_dict passes exact multi-GPU device string `str(dev_obj)` (e.g. "cuda:2"),
    # (4) upscale_tensor_rgb honors composite_tiles_on_gpu=False by accumulating on CPU (0 extra VRAM),
    # (5) inference-tensor `.add(1.0).mul_(0.5).clamp_(0.0, 1.0)` succeeds outside InferenceMode.
    dm2 = torch.full_like(dm, 0.25)
    got_inpaint_2 = inpaint_sampler(x_in, sigma, dm2)
    inpaint_is_ok = inpaint_sampler._cached_src_mask is dm2 and not torch.equal(got_inpaint, got_inpaint_2)

    # Native cond cache skips caching when edit_latents non-empty (no data_ptr ABA) + complete_model_teardown clears cache
    fake_clip.calls.clear()
    native_pipeline.clear_cond_cache()
    p_edit = _make_native_p(_edit_reference_latents=[torch.ones(1, 4, 4, 4)])
    with mock.patch.object(native_pipeline, "edit_references", return_value=[torch.ones(1, 4, 4, 4)]):
        native_pipeline.conds(p_edit, fake_clip, "edit prompt", "bad", 20, cfg=5.0, unet=fake_unet)
        native_pipeline.conds(p_edit, fake_clip, "edit prompt", "bad", 20, cfg=5.0, unet=fake_unet)
    edit_no_cache_ok = len(fake_clip.calls) == 4 and len(native_pipeline._NATIVE_COND_CACHE) == 0

    # Populate cache then verify complete_model_teardown clears it
    with mock.patch.object(native_pipeline, "edit_references", return_value=None):
        native_pipeline.conds(_make_native_p(), fake_clip, "teardown prompt", "bad", 20, cfg=5.0, unet=fake_unet)
    had_cached_before_td = len(native_pipeline._NATIVE_COND_CACHE) > 0
    sd_models.complete_model_teardown(types.SimpleNamespace())
    teardown_clears_ok = had_cached_before_td and len(native_pipeline._NATIVE_COND_CACHE) == 0

    # Multi-GPU device string in read_state_dict(disable_mmap=True)
    safe_open_devices = []

    class _FakeSafeOpen:
        def __init__(self, path, framework=None, device=None):
            safe_open_devices.append(device)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def keys(self):
            return ["k"]

        def get_tensor(self, k):
            return types.SimpleNamespace(to=lambda device=None, copy=False: torch.zeros(1))

    prev_dm2 = shared.opts.data.get("disable_mmap_load_safetensors", False)
    try:
        shared.opts.data["disable_mmap_load_safetensors"] = True
        with mock.patch("modules.model_dirs.ensure_file_volume_available"), \
                mock.patch("modules_forge.vae_nan.sync_disable_mmap"), \
                mock.patch.object(safetensors, "safe_open", side_effect=_FakeSafeOpen):
            sd_models.read_state_dict("/tmp/fake.safetensors", map_location=torch.device("cuda", 2))
    finally:
        shared.opts.data["disable_mmap_load_safetensors"] = prev_dm2
    multigpu_dev_ok = safe_open_devices == ["cuda:2"]

    # upscale_tensor_rgb P4-B #44 fix:
    # - multi-tile with composite_tiles_on_gpu=False -> returns None immediately (fast SIMD PIL fallback, 0 extra VRAM, no CPU FP32 matmul)
    # - single-tile with composite_tiles_on_gpu=False -> runs tensor path (composite_device=None)
    # - multi-tile with composite_tiles_on_gpu=True -> runs tensor path on GPU (composite_device=None)
    # - never runs resize_lanczos3_tensor on CPU tensors (returns None when CPU resize needed)
    seen_comp_devs = []
    orig_utt = upscaler_utils.upscale_tensor_tiles

    def _spy_utt(*args, **kwargs):
        seen_comp_devs.append(kwargs.get("composite_device"))
        return orig_utt(*args, **kwargs)

    prev_gpu_comp = shared.opts.data.get("composite_tiles_on_gpu", False)
    prev_tile = shared.opts.data.get("PLKSR_tile", 512)
    try:
        shared.opts.data["PLKSR_tile"] = 16
        with mock.patch.object(shared, "sd_upscalers", [fake_sp_entry]), \
                mock.patch.object(devices, "device_esrgan", torch.device("cpu")), \
                mock.patch("modules_forge.forge_util.prepare_free_memory"), \
                mock.patch.object(upscaler_utils, "upscale_tensor_tiles", side_effect=_spy_utt), \
                mock.patch.object(upscaler_utils, "resize_lanczos3_tensor", side_effect=AssertionError("resize_lanczos3_tensor must not run on CPU")):
            shared.opts.data["composite_tiles_on_gpu"] = False
            # Multi-tile (32 > 16) with composite_tiles_on_gpu=False -> returns None without calling upscale_tensor_tiles
            res_mt_false = upscaler_utils.upscale_tensor_rgb(torch.full((1, 3, 32, 32), 0.5), 64, 64, upscaler_name="FakePLKSR_2x")
            # Single-tile (16 <= 16) with composite_tiles_on_gpu=False -> runs (exact 32x32, no resize needed)
            res_st_false = upscaler_utils.upscale_tensor_rgb(torch.full((1, 3, 16, 16), 0.5), 32, 32, upscaler_name="FakePLKSR_2x")
            # Single-tile needing Lanczos resize on CPU (32 != 24) -> returns None (no CPU Lanczos matmul!)
            res_cpu_resize = upscaler_utils.upscale_tensor_rgb(torch.full((1, 3, 16, 16), 0.5), 24, 24, upscaler_name="FakePLKSR_2x")
            # Multi-tile (32 > 16) with composite_tiles_on_gpu=True -> runs with composite_device=None
            shared.opts.data["composite_tiles_on_gpu"] = True
            res_mt_true = upscaler_utils.upscale_tensor_rgb(torch.full((1, 3, 32, 32), 0.5), 64, 64, upscaler_name="FakePLKSR_2x")
    finally:
        shared.opts.data["composite_tiles_on_gpu"] = prev_gpu_comp
        shared.opts.data["PLKSR_tile"] = prev_tile
    comp_budget_ok = (
        res_mt_false is None
        and res_st_false is not None and tuple(res_st_false.shape) == (1, 3, 32, 32)
        and res_cpu_resize is None
        and res_mt_true is not None and tuple(res_mt_true.shape) == (1, 3, 64, 64)
        and seen_comp_devs == [None, None, None]
    )

    # apply_overlay keep_original=False skips redundant full-frame copy & putalpha overlay matches RGBa paste
    base_rgb = Image.fromarray(np.random.default_rng(7).integers(0, 256, (64, 64, 3), dtype=np.uint8))
    den_rgb = Image.fromarray(np.random.default_rng(8).integers(0, 256, (64, 64, 3), dtype=np.uint8))
    msk_l = Image.fromarray(np.linspace(0, 255, 64, dtype=np.uint8)[None, :].repeat(64, axis=0), "L")
    inv_l = ImageOps.invert(msk_l)
    ov_ref_m = Image.new("RGBa", (64, 64))
    ov_ref_m.paste(base_rgb.convert("RGBA").convert("RGBa"), mask=inv_l)
    ov_ref = ov_ref_m.convert("RGBA")
    ov_put = base_rgb.convert("RGBA")
    ov_put.putalpha(inv_l)
    out_ov_ref, orig_kept = processing.apply_overlay(den_rgb, None, ov_ref, keep_original=True)
    out_ov_put, orig_skipped = processing.apply_overlay(den_rgb, None, ov_put, keep_original=False)
    out_none_skip, orig_none_skip = processing.apply_overlay(den_rgb, None, None, keep_original=False)
    ov_diff_max = int(np.abs(np.asarray(out_ov_ref, dtype=np.int16) - np.asarray(out_ov_put, dtype=np.int16)).max())
    overlay_opt_ok = (
        orig_kept is not None
        and orig_skipped is None
        and out_none_skip is den_rgb and orig_none_skip is den_rgb
        and ov_diff_max <= 1
    )

    # Inference tensor out-of-place `.add(1.0).mul_(0.5).clamp_(0.0, 1.0)` outside InferenceMode
    with torch.inference_mode():
        inf_t = torch.zeros(1, 3, 8, 8)
    norm_t = inf_t.add(1.0).mul_(0.5).clamp_(0.0, 1.0)
    inf_add_ok = (not norm_t.is_inference()) and float(norm_t.mean().item()) == 0.5

    verifier_fixes_ok = inpaint_is_ok and edit_no_cache_ok and teardown_clears_ok and multigpu_dev_ok and comp_budget_ok and overlay_opt_ok and inf_add_ok

    # 6f. forge_memory versioned cache: handles mixed modules safely + invalidates cleanly
    class _MixedMod(nn.Module):
        def __init__(self):
            super().__init__()
            with torch.inference_mode(True):
                self.inf_p = nn.Parameter(torch.ones(2), requires_grad=False)
            self.ord_p = nn.Parameter(torch.ones(2), requires_grad=False)

    mixed_mod = _MixedMod()
    forge_memory.invalidate_param_mode_cache()
    # First param is inference, second is ordinary -> MUST NOT early-exit on first param!
    mixed_ok = (not forge_memory.module_is_inference(mixed_mod)) and forge_memory._has_ordinary_params(mixed_mod)
    # Second call hits cache without walking parameters()
    with mock.patch.object(mixed_mod, "parameters", side_effect=AssertionError("should hit cache")):
        cached_fm_ok = (not forge_memory.module_is_inference(mixed_mod)) and forge_memory._has_ordinary_params(mixed_mod)
    # Replace ordinary param with inference param + invalidate -> now pure inference!
    with torch.inference_mode(True):
        mixed_mod.ord_p = nn.Parameter(torch.ones(2), requires_grad=False)
    forge_memory.invalidate_param_mode_cache(mixed_mod)
    inval_fm_ok = forge_memory.module_is_inference(mixed_mod) and (not forge_memory._has_ordinary_params(mixed_mod))

    # 6g. images.get_next_sequence_number mtime cache + invalidation
    images.clear_sequence_number_cache()
    with tempfile.TemporaryDirectory() as seq_dir:
        with mock.patch.object(os, "listdir", wraps=os.listdir) as spy_ld:
            n0 = images.get_next_sequence_number(seq_dir, "")
            n0_cached = images.get_next_sequence_number(seq_dir, "")
            seq_hit_ok = n0 == 0 and n0_cached == 0 and spy_ld.call_count == 1
            open(os.path.join(seq_dir, "00000-test.png"), "wb").close()
            st_d = os.stat(seq_dir)
            os.utime(seq_dir, ns=(st_d.st_atime_ns, st_d.st_mtime_ns + 1_000_000))
            n1 = images.get_next_sequence_number(seq_dir, "")
            n1_cached = images.get_next_sequence_number(seq_dir, "")
            seq_inval_ok = n1 == 1 and n1_cached == 1 and spy_ld.call_count == 2

    # 6h. native_pipeline.preview_images caches (factors, bias) on CPU cleanly
    native_pipeline._PREVIEW_FACTOR_CACHE.clear()
    lf = types.SimpleNamespace(
        latent_rgb_factors=[[0.1, 0.2, 0.3], [0.2, 0.1, 0.4], [0.3, 0.4, 0.1], [0.1, 0.1, 0.2]],
        latent_rgb_factors_bias=[0.0, 0.0, 0.0],
        latent_rgb_factors_reshape=None,
    )
    x0_prev = torch.randn(2, 4, 8, 8)
    imgs_p1 = native_pipeline.preview_images(x0_prev, lf)
    cache_size_1 = len(native_pipeline._PREVIEW_FACTOR_CACHE)
    imgs_p2 = native_pipeline.preview_images(x0_prev, lf)
    preview_ok = len(imgs_p1) == 2 and len(imgs_p2) == 2 and cache_size_1 == 1 and imgs_p1[0].tobytes() == imgs_p2[0].tobytes()

    checks["masking.fill equivalence, 1ch latmask, lerp inpaint, CFGDenoiser/parallel_rows/forge_memory/seqnum/preview caches work"] = (
        fill_ok and latmask_1ch_ok and inpaint_lerp_ok and no_clone_ok and parallel_rows_ok and verifier_fixes_ok
        and mixed_ok and cached_fm_ok and inval_fm_ok and seq_hit_ok and seq_inval_ok and preview_ok
    )

    return checks


def main() -> int:
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model"]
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


def test_perf_flows():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + "\n" + result.stderr


if __name__ == "__main__":
    sys.exit(main())
