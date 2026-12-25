"""CPU tests for SwinIR/ScuNET upscaler loading and diffusion super-resolution engines."""

from __future__ import annotations

import base64
import fractions
import importlib
import importlib.util
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import types
from unittest import mock

import av
import gradio as gr
import numpy as np
import torch
from fastapi import HTTPException
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _write_safetensors(path: str, shapes: dict[str, list[int]], metadata: dict[str, str] | None = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    offset = 0
    for name, shape in shapes.items():
        size = 2
        for dim in shape:
            size *= dim
        header[name] = {"dtype": "F16", "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    data = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(data)) + data + bytes(offset))


def _pil_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_test_mp4_b64(n_frames: int = 3, w: int = 32, h: int = 32) -> str:
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=fractions.Fraction(8, 1))
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        for idx in range(n_frames):
            arr = np.full((h, w, 3), 40 + idx * 50, dtype=np.uint8)
            for pkt in stream.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_checks() -> dict[str, bool]:
    import comfy.cli_args
    comfy.cli_args.args.cpu = True

    from modules import cmd_args, modelloader, scripts_postprocessing, shared
    from modules.api import api as api_module
    from modules.upscaler import Upscaler
    from modules_forge import model_index, sr_tools
    from scripts import postprocessing_sr_tools

    checks: dict[str, bool] = {}

    # 1. SwinIR and ScuNET extension discovery + --swinir-models-path / --scunet-models-path wiring
    for name, rel in (
        ("swinir_model", "extensions-builtin/SwinIR/scripts/swinir_model.py"),
        ("scunet_model", "extensions-builtin/ScuNET/scripts/scunet_model.py"),
    ):
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)

    class _BrokenExtUpscaler(Upscaler):
        def __init__(self, dirname=None):
            raise RuntimeError("boom during init")

        def do_upscale(self, img, selected_model):
            return img

        def load_model(self, path):
            return None

    with tempfile.TemporaryDirectory() as td:
        swin_dir = os.path.join(td, "custom_swinir")
        scun_dir = os.path.join(td, "custom_scunet")
        os.makedirs(swin_dir)
        os.makedirs(scun_dir)
        open(os.path.join(swin_dir, "SwinIR_Custom_Test.pth"), "wb").write(b"x")
        open(os.path.join(scun_dir, "ScuNET_Custom_Test.pth"), "wb").write(b"x")

        with mock.patch.object(shared.cmd_opts, "swinir_models_path", swin_dir, create=True), \
             mock.patch.object(shared.cmd_opts, "scunet_models_path", scun_dir, create=True):
            modelloader.load_upscalers()
            names = [s.name for s in shared.sd_upscalers]
            checks["modelloader discovers SwinIR/ScuNET custom CLI dirs and survives broken extension"] = (
                "SwinIR_Custom_Test" in names
                and "ScuNET_Custom_Test" in names
                and "Lanczos" in names
            )
    del _BrokenExtUpscaler

    # 2. model_index.scan for hunyuan15_latent_upsampler & supir + non-gen SR classes excluded
    with tempfile.TemporaryDirectory() as td:
        u720 = os.path.join(td, "latent_upscale_models", "hy15_720.safetensors")
        u1080 = os.path.join(td, "latent_upscale_models", "hy15_1080.safetensors")
        supir_a = os.path.join(td, "model_patches", "supir_a.safetensors")
        supir_b = os.path.join(td, "model_patches", "supir_b.safetensors")

        _write_safetensors(u720, {"blocks.0.block.0.conv.weight": [64, 64, 3, 3, 3], "in_conv.conv.weight": [64, 32, 3, 3, 3]})
        _write_safetensors(u1080, {"up.0.block.0.conv1.conv.weight": [64, 64, 3, 3, 3]})
        _write_safetensors(supir_a, {"model.control_model.input_hint_block.0.weight": [32, 4, 3, 3]})
        _write_safetensors(supir_b, {"control_model.input_hint_block.0.weight": [32, 4, 3, 3]})

        s720 = model_index.scan(u720)
        s1080 = model_index.scan(u1080)
        sa = model_index.scan(supir_a)
        sb = model_index.scan(supir_b)
        checks["model_index.scan detects hunyuan15_latent_upsampler (720p/1080p) and SUPIR prefixes"] = (
            s720.get("role") == "upscaler" and s720.get("tool") == "hunyuan15_latent_upsampler"
            and s1080.get("role") == "upscaler" and s1080.get("tool") == "hunyuan15_latent_upsampler"
            and sa.get("role") == "model_patch" and sa.get("tool") == "supir"
            and sb.get("role") == "model_patch" and sb.get("tool") == "supir"
        )

    fake_sr_entries = {
        "1": {"role": "diffusion_model", "cls": "SeedVR2", "file": "/m/seedvr2.safetensors"},
        "2": {"role": "checkpoint", "cls": "SD_X4Upscaler", "file": "/m/x4.safetensors"},
        "3": {"role": "diffusion_model", "cls": "WAN22_RelayVSR", "file": "/m/relay.safetensors"},
        "4": {"role": "diffusion_model", "cls": "PiD", "file": "/m/pid.safetensors"},
        "5": {"role": "diffusion_model", "cls": "HunyuanVideo15_SR_Distilled", "file": "/m/hy15.safetensors"},
        "6": {"role": "upscaler", "tool": "hunyuan15_latent_upsampler", "file": "/m/hy15_up.safetensors"},
        "7": {"role": "model_patch", "tool": "supir", "file": "/m/supir.safetensors"},
    }
    with mock.patch.object(model_index, "index", return_value=fake_sr_entries):
        dmodels = model_index.diffusion_models()
        listed_hy = sr_tools.list_sr_models("hunyuan15_latent_upsampler")
        listed_supir = sr_tools.list_sr_models("supir")
        checks["SR classes excluded from diffusion_models and indexed via list_sr_models"] = (
            dmodels == []
            and listed_hy == [("hy15_up.safetensors", "/m/hy15_up.safetensors")]
            and listed_supir == [("supir.safetensors", "/m/supir.safetensors")]
        )

    # 3. Mocked SR engine unit tests (all under no_grad)
    sample_rgb = Image.new("RGB", (32, 32), (100, 140, 180))
    sample_rgba = Image.new("RGBA", (32, 32), (100, 140, 180, 128))
    grad_seen = []

    def _mock_sample(model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, **kw):
        grad_seen.append(torch.is_grad_enabled())
        return torch.full_like(latent_image, 0.4)

    # 3a. SeedVR2 image, RGBA alpha preservation, and video
    fake_seedvr_diff = types.SimpleNamespace(
        positive_conditioning=torch.zeros(58, 5120),
        negative_conditioning=torch.zeros(58, 5120),
    )
    fake_seedvr_vae = types.SimpleNamespace(
        encode=lambda px: torch.zeros(1, 16, 1 if px.shape[0] == 1 else 2, px.shape[1] // 8, px.shape[2] // 8),
        decode=lambda s: torch.full((1, 1 if s.shape[2] == 1 else 5, s.shape[3] * 8, s.shape[4] * 8, 3), 0.5),
    )
    fake_seedvr_bundle = {
        "model": types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=fake_seedvr_diff)),
        "vae": fake_seedvr_vae,
    }
    with mock.patch.object(sr_tools, "resolve_sr_model", return_value="/m/seedvr2.safetensors"), \
         mock.patch.object(sr_tools, "_resolve_vae_path", return_value="/m/seedvr2_vae.safetensors"), \
         mock.patch("modules_forge.vision_tools.get_cached_tool_model", return_value=fake_seedvr_bundle), \
         mock.patch("comfy.sample.prepare_noise", return_value=torch.zeros(1, 16, 1, 8, 8)), \
         mock.patch("comfy.sample.sample", side_effect=_mock_sample), \
         mock.patch("comfy.model_management.intermediate_device", return_value=torch.device("cpu")), \
         mock.patch("modules_forge.dynamic_vram.after_stage"):
        p_rgba, t_rgba, info_s1 = sr_tools.run_seedvr2([sample_rgba], scale=2.0, color_correction="none")
        p_vid, t_vid, info_s5 = sr_tools.run_seedvr2(torch.zeros(5, 32, 32, 3), scale=2.0, color_correction="adain")
        checks["run_seedvr2 handles RGBA image preservation and multi-frame video cleanly"] = (
            len(p_rgba) == 1 and p_rgba[0].mode == "RGBA" and p_rgba[0].size == (64, 64)
            and tuple(t_vid.shape) == (5, 64, 64, 3) and len(p_vid) == 5 and info_s5["frames"] == 5
        )

    # 3b. SD x4 Upscaler
    fake_sdx4_clip = types.SimpleNamespace(
        tokenize=lambda txt: [txt],
        encode_from_tokens_scheduled=lambda tok: [[torch.zeros(1, 77, 1024), {}]],
    )
    fake_sdx4_vae = types.SimpleNamespace(decode=lambda s: torch.full((s.shape[0], s.shape[2] * 8, s.shape[3] * 8, 3), 0.5))
    fake_sdx4_bundle = {"model": types.SimpleNamespace(), "clip": fake_sdx4_clip, "vae": fake_sdx4_vae}
    with mock.patch.object(sr_tools, "resolve_sr_model", return_value="/m/x4-upscaler-ema.safetensors"), \
         mock.patch("modules_forge.vision_tools.get_cached_tool_model", return_value=fake_sdx4_bundle), \
         mock.patch("comfy.sample.prepare_noise", return_value=torch.zeros(1, 4, 32, 32)), \
         mock.patch("comfy.sample.sample", side_effect=_mock_sample), \
         mock.patch("comfy.model_management.intermediate_device", return_value=torch.device("cpu")), \
         mock.patch("modules_forge.dynamic_vram.after_stage"):
        p_x4, info_x4 = sr_tools.run_sd_x4_upscaler([sample_rgb], scale_ratio=4.0, steps=4)
        checks["run_sd_x4_upscaler generates scaled output cleanly"] = (
            len(p_x4) == 1 and p_x4[0].size == (256, 256) and info_x4["size"] == [128, 128]
        )

    # 3c. PiD
    fake_pid_diff = types.SimpleNamespace(lq_proj=types.SimpleNamespace(sr_scale=4, latent_spatial_down_factor=8))
    fake_pid_bundle = {
        "model": types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=fake_pid_diff)),
        "vae": types.SimpleNamespace(encode=lambda px: torch.zeros(px.shape[0], 16, px.shape[1] // 8, px.shape[2] // 8)),
        "clip": fake_sdx4_clip,
        "pixel_vae": types.SimpleNamespace(decode=lambda s: s.movedim(1, -1).clamp(0.0, 1.0)),
    }
    with mock.patch.object(sr_tools, "resolve_sr_model", return_value="/m/pid.safetensors"), \
         mock.patch.object(sr_tools, "_resolve_vae_path", return_value="/m/ae.safetensors"), \
         mock.patch.object(sr_tools, "_resolve_te_paths", return_value=["/m/gemma2.safetensors"]), \
         mock.patch("modules_forge.vision_tools.get_cached_tool_model", return_value=fake_pid_bundle), \
         mock.patch("comfy.sample.prepare_noise", return_value=torch.zeros(1, 3, 128, 128)), \
         mock.patch("comfy.sample.sample", side_effect=_mock_sample), \
         mock.patch("comfy.model_management.intermediate_device", return_value=torch.device("cpu")), \
         mock.patch("modules_forge.dynamic_vram.after_stage"):
        p_pid, info_pid = sr_tools.run_pid([sample_rgb], latent_format="flux", steps=4)
        checks["run_pid computes pixel-space target size and decodes"] = (
            len(p_pid) == 1 and p_pid[0].size == (128, 128) and info_pid["size"] == [128, 128]
        )

    # 3d. RelayVSR (explicitly test metadata passed into comfy.sd.VAE and vae_options passed to decode)
    vae_meta_seen = []
    decode_opts_seen = []

    class _FakeFlashVAE:
        def __init__(self, sd=None, metadata=None, **kw):
            vae_meta_seen.append(metadata)
            self.first_stage_model = types.SimpleNamespace(upscale_factor=2)

        def throw_exception_if_invalid(self):
            return None

        def decode(self, samples, vae_options=None):
            decode_opts_seen.append(vae_options or {})
            lq = vae_options["lq_images"]
            return torch.full((1, lq.shape[0], lq.shape[1] * 2, lq.shape[2] * 2, 3), 0.5)

    with mock.patch.object(sr_tools, "resolve_sr_model", return_value="/m/relayvsr.safetensors"), \
         mock.patch.object(sr_tools, "_resolve_vae_path", return_value="/m/relayvsr_flash_x2.safetensors"), \
         mock.patch.object(sr_tools, "_load_diffusion_only", return_value=types.SimpleNamespace(
             model=types.SimpleNamespace(diffusion_model=types.SimpleNamespace(
                 latent_stride=8,
                 positive_conditioning=torch.zeros(512, 4096),
             ))
         )), \
         mock.patch("comfy.utils.load_torch_file", return_value=({}, {"config": '{"upscale_factor": 2}'})), \
         mock.patch("comfy.sd.VAE", side_effect=_FakeFlashVAE), \
         mock.patch("modules.sd_vae.apply_vae_reflective_padding"), \
         mock.patch("comfy.sample.prepare_noise", return_value=torch.zeros(1, 48, 1, 2, 2)), \
         mock.patch("comfy.sample.sample", side_effect=_mock_sample), \
         mock.patch("comfy.model_management.intermediate_device", return_value=torch.device("cpu")), \
         mock.patch("modules_forge.dynamic_vram.after_stage"), \
         mock.patch("modules_forge.vision_tools._LOADED_TOOL", {"key": None, "obj": None, "patchers": ()}):
        p_rel, t_rel, info_rel = sr_tools.run_relayvsr(torch.zeros(4, 32, 32, 3), detail=1.1)
        checks["run_relayvsr passes VAE metadata and forwards lq_images + detail to decode"] = (
            vae_meta_seen == [{"config": '{"upscale_factor": 2}'}]
            and len(decode_opts_seen) == 1
            and "lq_images" in decode_opts_seen[0]
            and decode_opts_seen[0]["detail"] == 1.1
            and tuple(t_rel.shape) == (4, 64, 64, 3)
            and info_rel["upscale_factor"] == 2
        )

    # 3e. HunyuanVideo 1.5 SR
    fake_hy_bundle = {
        "model": types.SimpleNamespace(),
        "upscaler": types.SimpleNamespace(
            model=torch.nn.Conv2d(32, 32, 1),
            resample_latent=lambda lat: torch.zeros(1, 32, 1, 4, 4),
        ),
        "vae": types.SimpleNamespace(
            encode=lambda px: torch.zeros(1, 32, 1, px.shape[1] // 16, px.shape[2] // 16),
            decode=lambda s: torch.full((1, 4, s.shape[3] * 16, s.shape[4] * 16, 3), 0.5),
        ),
        "clip": fake_sdx4_clip,
    }
    with mock.patch.object(sr_tools, "resolve_sr_model", side_effect=lambda t, p=None: f"/m/{t}.safetensors"), \
         mock.patch.object(sr_tools, "_resolve_vae_path", return_value="/m/hy15_vae.safetensors"), \
         mock.patch.object(sr_tools, "_resolve_te_paths", return_value=["/m/qwen.safetensors", "/m/byt5.safetensors"]), \
         mock.patch("modules_forge.vision_tools.get_cached_tool_model", return_value=fake_hy_bundle), \
         mock.patch("comfy.sample.prepare_noise", return_value=torch.zeros(1, 32, 1, 4, 4)), \
         mock.patch("comfy.sample.sample", side_effect=_mock_sample), \
         mock.patch("comfy.model_management.intermediate_device", return_value=torch.device("cpu")), \
         mock.patch("modules_forge.dynamic_vram.after_stage"):
        p_hy, t_hy, info_hy = sr_tools.run_hunyuan15_sr(torch.zeros(4, 32, 32, 3), scale=2.0)
        checks["run_hunyuan15_sr resamples latent and decodes upscaled frames"] = (
            tuple(t_hy.shape) == (4, 64, 64, 3) and len(p_hy) == 4 and info_hy["size"] == [64, 64]
        )

    # 3f. SUPIR apply_supir_patch + run_supir
    patches_set = []

    class _FakeModel:
        def clone(self):
            return self

        def get_model_object(self, name):
            return types.SimpleNamespace(process_in=lambda x: x, process_out=lambda x: x)

        def set_model_patch(self, val, key):
            patches_set.append(key)

        def set_model_output_block_patch(self, val):
            patches_set.append("output_block_patch")

        def set_model_sampler_post_cfg_function(self, fn):
            patches_set.append("post_cfg_function")

    fake_supir_patch = types.SimpleNamespace(
        model=types.SimpleNamespace(project_modules=torch.nn.ModuleList(), denoise_encoder_sd=None)
    )
    fake_supir_vae = types.SimpleNamespace(
        patcher=types.SimpleNamespace(clone=lambda: types.SimpleNamespace(add_patches=lambda *a, **kw: None)),
        encode=lambda px: torch.zeros(1, 4, px.shape[1] // 8, px.shape[2] // 8),
        decode=lambda s: torch.full((1, s.shape[2] * 8, s.shape[3] * 8, 3), 0.5),
    )
    patched_ret, hint_lat = sr_tools.apply_supir_patch(_FakeModel(), fake_supir_patch, fake_supir_vae, torch.zeros(1, 64, 64, 3), restore_cfg=4.0)
    fake_supir_bundle = {"model": _FakeModel(), "clip": fake_sdx4_clip, "vae": fake_supir_vae, "patch": fake_supir_patch}
    with mock.patch.object(sr_tools, "resolve_sr_model", return_value="/m/supir.safetensors"), \
         mock.patch.object(sr_tools, "_resolve_supir_base_checkpoint", return_value="/m/sdxl.safetensors"), \
         mock.patch("modules_forge.vision_tools.get_cached_tool_model", return_value=fake_supir_bundle), \
         mock.patch("comfy.sample.prepare_noise", return_value=torch.zeros(1, 4, 8, 8)), \
         mock.patch("comfy.sample.sample", side_effect=_mock_sample), \
         mock.patch("comfy.model_management.intermediate_device", return_value=torch.device("cpu")), \
         mock.patch("modules_forge.dynamic_vram.after_stage"):
        p_supir, info_supir = sr_tools.run_supir([sample_rgb], scale=2.0)
        checks["apply_supir_patch registers SUPIR hooks + post_cfg and runs under no_grad"] = (
            "middle_block_after_patch" in patches_set
            and "output_block_patch" in patches_set
            and "post_cfg_function" in patches_set
            and len(p_supir) == 1 and p_supir[0].size == (64, 64)
            and info_supir["base_checkpoint"] == "sdxl.safetensors"
            and bool(grad_seen) and all(not g for g in grad_seen)
        )

    # 3g. medios#3: _resolve_supir_base_checkpoint skips SD1.5/Flux to pick SDXL and raises FileNotFoundError when none exist
    from modules import sd_models

    supir_ckpts_mixed = {
        "sd15.safetensors": types.SimpleNamespace(filename="/m/sd15.safetensors"),
        "flux.safetensors": types.SimpleNamespace(filename="/m/flux.safetensors"),
        "sdxl.safetensors": types.SimpleNamespace(filename="/m/sdxl.safetensors"),
    }
    supir_index_mixed = {
        os.path.realpath("/m/sd15.safetensors"): {"role": "checkpoint", "cls": "SD15"},
        os.path.realpath("/m/flux.safetensors"): {"role": "checkpoint", "cls": "Flux"},
        os.path.realpath("/m/sdxl.safetensors"): {"role": "checkpoint", "cls": "SDXL"},
    }
    supir_ckpts_no_sdxl = {
        "sd15.safetensors": types.SimpleNamespace(filename="/m/sd15.safetensors"),
        "flux.safetensors": types.SimpleNamespace(filename="/m/flux.safetensors"),
    }
    supir_index_no_sdxl = {
        os.path.realpath("/m/sd15.safetensors"): {"role": "checkpoint", "cls": "SD15"},
        os.path.realpath("/m/flux.safetensors"): {"role": "checkpoint", "cls": "Flux"},
    }
    with mock.patch.object(sd_models, "checkpoints_list", supir_ckpts_mixed), \
         mock.patch.object(model_index, "index", return_value=supir_index_mixed):
        picked_sdxl = sr_tools._resolve_supir_base_checkpoint()
        picked_sdxl_auto = sr_tools._resolve_supir_base_checkpoint("Automatic")
    try:
        with mock.patch.object(sd_models, "checkpoints_list", supir_ckpts_no_sdxl), \
             mock.patch.object(model_index, "index", return_value=supir_index_no_sdxl):
            sr_tools._resolve_supir_base_checkpoint()
            supir_no_sdxl_err = None
    except FileNotFoundError as exc:
        supir_no_sdxl_err = str(exc)
    checks["_resolve_supir_base_checkpoint selects SDXL over SD1.5/Flux and raises FileNotFoundError without SDXL"] = (
        picked_sdxl == "/m/sdxl.safetensors"
        and picked_sdxl_auto == "/m/sdxl.safetensors"
        and supir_no_sdxl_err == "SUPIR requires a standard epsilon-prediction SDXL base checkpoint in models/Stable-diffusion"
    )

    # 3h. SUPIR Automatic rejects Playground-style EDM & v-pred SDXL headers and prefers currently loaded compatible SDXL
    with tempfile.TemporaryDirectory() as td_supir:
        p_edm = os.path.join(td_supir, "playground_v25_edm.safetensors")
        p_vpred_key = os.path.join(td_supir, "sdxl_vpred_key.safetensors")
        p_vpred_meta = os.path.join(td_supir, "sdxl_vpred_meta.safetensors")
        p_eps_a = os.path.join(td_supir, "sdxl_eps_a.safetensors")
        p_eps_b = os.path.join(td_supir, "sdxl_eps_b.safetensors")

        _write_safetensors(p_edm, {"edm_mean": [1], "edm_std": [1], "model.diffusion_model.input_blocks.0.0.weight": [4, 4, 3, 3]})
        _write_safetensors(p_vpred_key, {"v_pred": [1], "model.diffusion_model.input_blocks.0.0.weight": [4, 4, 3, 3]})
        _write_safetensors(
            p_vpred_meta,
            {"model.diffusion_model.input_blocks.0.0.weight": [4, 4, 3, 3]},
            metadata={"modelspec.prediction_type": "v_prediction"},
        )
        _write_safetensors(p_eps_a, {"model.diffusion_model.input_blocks.0.0.weight": [4, 4, 3, 3]})
        _write_safetensors(p_eps_b, {"model.diffusion_model.input_blocks.0.0.weight": [4, 4, 3, 3]})

        all_sdxl_paths = [p_edm, p_vpred_key, p_vpred_meta, p_eps_a, p_eps_b]
        supir_ckpts_headers = {os.path.basename(fp): types.SimpleNamespace(filename=fp) for fp in all_sdxl_paths}
        supir_index_headers = {os.path.realpath(fp): {"role": "checkpoint", "cls": "SDXL"} for fp in all_sdxl_paths}

        with mock.patch.object(sd_models, "checkpoints_list", supir_ckpts_headers), \
             mock.patch.object(model_index, "index", return_value=supir_index_headers):
            with mock.patch.object(sd_models.model_data, "sd_model", None):
                picked_eps_default = sr_tools._resolve_supir_base_checkpoint("Automatic")
            loaded_eps_b = types.SimpleNamespace(sd_checkpoint_info=types.SimpleNamespace(filename=p_eps_b))
            with mock.patch.object(sd_models.model_data, "sd_model", loaded_eps_b):
                picked_loaded_eps = sr_tools._resolve_supir_base_checkpoint("Automatic")
            loaded_edm = types.SimpleNamespace(sd_checkpoint_info=types.SimpleNamespace(filename=p_edm))
            with mock.patch.object(sd_models.model_data, "sd_model", loaded_edm):
                picked_skipping_loaded_edm = sr_tools._resolve_supir_base_checkpoint("Automatic")

        incompat_paths = [p_edm, p_vpred_key, p_vpred_meta]
        supir_ckpts_incompat = {os.path.basename(fp): types.SimpleNamespace(filename=fp) for fp in incompat_paths}
        supir_index_incompat = {os.path.realpath(fp): {"role": "checkpoint", "cls": "SDXL"} for fp in incompat_paths}
        try:
            with mock.patch.object(sd_models, "checkpoints_list", supir_ckpts_incompat), \
                 mock.patch.object(model_index, "index", return_value=supir_index_incompat), \
                 mock.patch.object(sd_models.model_data, "sd_model", None):
                sr_tools._resolve_supir_base_checkpoint("Automatic")
                incompat_only_err = None
        except FileNotFoundError as exc:
            incompat_only_err = str(exc)

    checks["_resolve_supir_base_checkpoint skips EDM and v-pred SDXL headers and prefers currently loaded compatible SDXL"] = (
        picked_eps_default == p_eps_a
        and picked_loaded_eps == p_eps_b
        and picked_skipping_loaded_edm == p_eps_a
        and incompat_only_err == "SUPIR requires a standard epsilon-prediction SDXL base checkpoint in models/Stable-diffusion"
    )

    # 4. Extras UI classes
    ext_classes = (
        postprocessing_sr_tools.ScriptPostprocessingSeedVR2,
        postprocessing_sr_tools.ScriptPostprocessingSDX4Upscaler,
        postprocessing_sr_tools.ScriptPostprocessingPiD,
        postprocessing_sr_tools.ScriptPostprocessingSUPIR,
    )
    with gr.Blocks():
        ui_maps = {cls.__name__: cls().ui() for cls in ext_classes}

    pp_noop = scripts_postprocessing.PostprocessedImage(sample_rgb)
    for cls in ext_classes:
        cls().process(pp_noop, enable=False)

    pp_active = scripts_postprocessing.PostprocessedImage(sample_rgb)
    scaled_pil = Image.new("RGB", (64, 64), (10, 20, 30))
    with mock.patch.object(sr_tools, "run_seedvr2", return_value=([scaled_pil], torch.zeros(1, 64, 64, 3), {"model": "s.safetensors", "size": [64, 64]})), \
         mock.patch.object(sr_tools, "run_sd_x4_upscaler", return_value=([scaled_pil], {"model": "x4.safetensors", "size": [64, 64]})), \
         mock.patch.object(sr_tools, "run_pid", return_value=([scaled_pil], {"model": "pid.safetensors", "size": [64, 64]})), \
         mock.patch.object(sr_tools, "run_supir", return_value=([scaled_pil], {"model": "supir.safetensors", "size": [64, 64]})):
        for cls in ext_classes:
            cls().process(pp_active, enable=True)

    checks["all 4 Extras SR scripts build UI, no-op when disabled, and populate string pp.info"] = (
        all("enable" in m for m in ui_maps.values())
        and pp_noop.image is sample_rgb and not pp_noop.info
        and pp_active.image is scaled_pil
        and all(isinstance(v, str) for v in pp_active.info.values())
    )

    # 5. REST API upscale_models_api & upscale_run_api (image + video MP4 round-trip + invalid 422)
    api_inst = api_module.Api.__new__(api_module.Api)
    api_inst.queue_lock = threading.Lock()
    img_b64 = _pil_b64(sample_rgb)
    vid_b64 = _encode_test_mp4_b64(n_frames=3, w=32, h=32)

    with mock.patch.object(sr_tools, "list_sr_models", side_effect=lambda t: [(f"{t}.safetensors", f"/m/{t}.safetensors")]):
        cat_resp = api_inst.upscale_models_api()
    with mock.patch.object(sr_tools, "run_pid", return_value=([scaled_pil], {"model": "pid.safetensors", "size": [64, 64]})):
        img_resp = api_inst.upscale_run_api({"tool": "pid", "image": img_b64})
    with mock.patch.object(sr_tools, "run_relayvsr", return_value=([scaled_pil] * 3, torch.full((3, 64, 64, 3), 0.5), {"model": "relay.safetensors", "frames": 3, "size": [64, 64]})):
        vid_resp = api_inst.upscale_run_api({"tool": "relayvsr", "video": vid_b64})
    try:
        api_inst.upscale_run_api({"tool": "bad_sr", "image": img_b64})
        bad_raised = False
    except HTTPException as exc:
        bad_raised = exc.status_code == 422

    dec_frames = 0
    if vid_resp.get("video"):
        with av.open(io.BytesIO(base64.b64decode(vid_resp["video"]))) as container:
            dec_frames = sum(1 for _ in container.decode(container.streams.video[0]))

    from modules import sd_vae, upscaler_utils

    class _Bf16FailFloatOk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.weight.dtype == torch.bfloat16:
                raise RuntimeError("expected scalar type Float but found BFloat16")
            return x.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)

    bf16_img = Image.new("RGB", (16, 16), (90, 120, 150))
    m_tiled = _Bf16FailFloatOk().bfloat16()
    out_tiled = upscaler_utils.upscale_2(bf16_img, m_tiled, tile_size=8, tile_overlap=2, scale=2, desc="test-bf16-tiled")
    m_notile = _Bf16FailFloatOk().bfloat16()
    out_notile = upscaler_utils.upscale_2(bf16_img, m_notile, tile_size=0, tile_overlap=0, scale=2, desc="test-bf16-notile")
    checks["tiled_upscale_2 falls back from bfloat16 to float32 cleanly (tiled and untiled)"] = (
        out_tiled.size == (32, 32) and m_tiled.weight.dtype == torch.float32
        and out_notile.size == (32, 32) and m_notile.weight.dtype == torch.float32
    )

    flux_entries = {
        "a": {"role": "vae", "file": "/m/VAE/sdxl_vae.safetensors", "path": "/m/VAE/sdxl_vae.safetensors"},
        "b": {"role": "vae", "file": "/m/VAE/ming_image_vae_bf16.safetensors", "path": "/m/VAE/ming_image_vae_bf16.safetensors"},
        "c": {"role": "vae", "file": "/m/VAE/flux2-vae_small.safetensors", "path": "/m/VAE/flux2-vae_small.safetensors"},
        "d": {"role": "vae", "file": "/m/VAE/ae.safetensors", "path": "/m/TE/flux_vae.safetensors"},
    }
    only_4ch_entries = {k: flux_entries[k] for k in ("a", "b", "c")}
    flux_tokens = ("ae.safetensors", "flux_vae", "flux1")
    flux_exclude = ("flux2", "wan", "hunyuan", "seedvr", "relay", "qwen", "mochi", "ace", "ltx")
    with mock.patch.object(sd_vae, "vae_dict", {
        "sdxl_vae": "/m/VAE/sdxl_vae.safetensors",
        "ming_image_vae_bf16": "/m/VAE/ming_image_vae_bf16.safetensors",
        "ae": "/m/TE/flux_vae.safetensors",
    }):
        with mock.patch.object(model_index, "index", return_value=flux_entries):
            picked_flux_vae = sr_tools._resolve_vae_path(tokens=flux_tokens, exclude=flux_exclude)
        try:
            with mock.patch.object(model_index, "index", return_value=only_4ch_entries), mock.patch.object(
                sd_vae, "vae_dict", {"sdxl_vae": "/m/VAE/sdxl_vae.safetensors"}
            ):
                sr_tools._resolve_vae_path(tokens=flux_tokens, exclude=flux_exclude)
                missing_flux_raised = False
        except FileNotFoundError:
            missing_flux_raised = True

    checks["_resolve_vae_path matches exact filename ae.safetensors without matching *vae.safetensors"] = (
        picked_flux_vae == "/m/TE/flux_vae.safetensors" and missing_flux_raised
    )

    checks["REST API upscale_models_api and upscale_run_api handle images, MP4 round-trip, and 422"] = (
        set(cat_resp.keys()) == {"seedvr2", "sd_x4_upscaler", "relayvsr", "pid", "hunyuan15_sr", "hunyuan15_latent_upsampler", "supir"}
        and img_resp["video"] is None and len(img_resp["image"]) > 16
        and isinstance(vid_resp["video"], str) and dec_frames == 3
        and bad_raised
    )
    return checks


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        sys.argv = [sys.argv[0], "--always-cpu", "--skip-prepare-environment", "--data-dir", td]
        if ROOT not in sys.path:
            sys.path.insert(0, ROOT)
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_checks()

    for name, ok in checks.items():
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_sr_upscaling():
    proc = subprocess.run(
        [sys.executable, "-B", __file__],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0 and proc.stdout.strip().splitlines()[-1:] == ["OK"], proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
