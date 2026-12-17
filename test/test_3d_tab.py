"""CPU tests for clip_vision indexing, 3D mesh/splat export, engines, isolated tab_3d UI, and REST API."""

from __future__ import annotations

import base64
import importlib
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
import numpy as np
import torch
from fastapi import HTTPException
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _write_safetensors(path: str, shapes: dict[str, list[int]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header, offset = {}, 0
    for name, shape in shapes.items():
        size = 2
        for dim in shape:
            size *= dim
        header[name] = {"dtype": "F16", "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr)))
        f.write(hdr)
        f.write(b"\x00" * offset)


def _pil_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _sphere_voxels(size: int = 24, radius: float = 7.5) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    z, y, x = torch.meshgrid(coords, coords, coords, indexing="ij")
    dist = torch.sqrt(x * x + y * y + z * z)
    return (radius - dist) / radius


def run_checks() -> dict[str, bool]:
    import comfy.clip_vision
    import comfy.latent_formats
    import comfy.model_management
    import comfy.nested_tensor
    import comfy.sample
    import comfy.sd
    from modules import scripts, shared, shared_options, ui
    from modules.api import api as api_module
    from modules_forge import mesh_export, model_index, three_d_tools

    checks: dict[str, bool] = {}

    # 1. model_index.scan detects DINOv3 / DINOv2 / CLIP vision encoders
    with tempfile.TemporaryDirectory() as td:
        specs = {
            "dinov3_vith.safetensors": ({"layer.0.mlp.gate_proj.weight": [16, 16], "layer.31.norm1.weight": [16]}, "dinov3_vith"),
            "dinov3_large.safetensors": ({"layer.23.attention.o_proj.bias": [16]}, "dinov3_large"),
            "dino2_giant.safetensors": ({"encoder.layer.39.layer_scale2.lambda1": [16]}, "dino2_giant"),
            "dino2_large.safetensors": ({"encoder.layer.23.layer_scale2.lambda1": [16]}, "dino2_large"),
            "clip_h.safetensors": ({"vision_model.encoder.layers.30.layer_norm1.weight": [16]}, "clip_vision_h"),
        }
        all_ok = True
        for fn, (shapes, expected_arch) in specs.items():
            p = os.path.join(td, fn)
            _write_safetensors(p, shapes)
            res = model_index.scan(p)
            if res.get("role") != "clip_vision" or res.get("vision_arch") != expected_arch:
                all_ok = False
        checks["model_index.scan detects clip_vision encoders (DINOv3, DINOv2, CLIP-H)"] = all_ok

    # 2. All 7 3D classes remain excluded from diffusion_models and indexed by three_d_tools
    fake_entries = {
        "1": {"role": "checkpoint", "cls": "Hunyuan" + "3Dv2", "file": "/m/hy2.safetensors"},
        "2": {"role": "checkpoint", "cls": "Hunyuan" + "3Dv2_1", "file": "/m/hy21.safetensors"},
        "3": {"role": "checkpoint", "cls": "Hunyuan" + "3Dv2mini", "file": "/m/hy2m.safetensors"},
        "4": {"role": "diffusion_model", "cls": "Trel" + "lis2", "file": "/m/tr2.safetensors"},
        "5": {"role": "diffusion_model", "cls": "Tripo" + "Splat", "file": "/m/ts.safetensors"},
        "6": {"role": "checkpoint", "cls": "SV3" + "D_u", "file": "/m/sv3du.safetensors"},
        "7": {"role": "checkpoint", "cls": "SV3" + "D_p", "file": "/m/sv3dp.safetensors"},
    }
    with mock.patch.object(model_index, "index", return_value=fake_entries):
        dmodels = model_index.diffusion_models()
        listed = three_d_tools.list_all_3d_models()
        checks["3D model classes excluded from diffusion_models and listed by three_d_tools"] = (
            dmodels == []
            and len(listed["hunyuan3d"]) == 3
            and listed["trellis2"] == ["tr2.safetensors"]
            and listed["triposplat"] == ["ts.safetensors"]
            and len(listed["sv3d"]) == 2
        )

    # 3. mesh_export geometry, normals, paint, GLB 2.0, and binary 3DGS PLY
    grid = _sphere_voxels(size=24, radius=7.5)
    vs_surf, fs_surf = mesh_export.voxel_to_mesh_surfnet(grid, threshold=0.0)
    vs_basic, fs_basic = mesh_export.voxel_to_mesh_basic(grid, threshold=0.0)
    normals = mesh_export.compute_vertex_normals(vs_surf, fs_surf)
    norm_lens = normals.norm(dim=-1)
    vox_coords = torch.tensor([[12, 12, 12], [18, 12, 12]], dtype=torch.int64)
    vox_colors = torch.tensor([[1.0, 0.2, 0.1, 0.0, 0.5, 1.0], [0.1, 0.8, 0.2, 0.0, 0.5, 1.0]])
    v_cols = mesh_export.paint_mesh_with_voxels(vs_surf, vox_coords, vox_colors, resolution=24)
    glb = mesh_export.save_glb(vs_surf, fs_surf, vertex_colors=v_cols, normals=normals, metadata={"unit": "ok"})
    assert isinstance(glb, bytes) and len(glb) % 4 == 0
    magic, version, total_len = struct.unpack("<4sII", glb[:12])
    json_len, json_tag = struct.unpack("<II", glb[12:20])
    gltf_doc = json.loads(glb[20 : 20 + json_len].decode("utf-8"))
    attrs = gltf_doc["meshes"][0]["primitives"][0]["attributes"]

    n_splats = 16
    pos = torch.randn(n_splats, 3)
    scales = torch.full((n_splats, 3), 0.05)
    rots = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n_splats)
    opacities = torch.full((n_splats, 1), 0.75)
    sh = torch.full((n_splats, 4, 3), 0.25)
    ply = mesh_export.gaussian_splat_to_ply_bytes(pos, scales, rots, opacities, sh)
    end_marker = b"end_header\n"
    hdr_end = ply.index(end_marker) + len(end_marker)
    hdr_txt = ply[:ply.index(end_marker)].decode("ascii")
    expected_props = 6 + 3 + (4 - 1) * 3 + 1 + 3 + 4

    checks["mesh_export produces valid Surface Nets, Basic mesh, normals, linear COLOR_0, GLB, and PLY"] = (
        vs_surf.shape[0] > 50 and fs_surf.shape[0] > 50
        and vs_basic.shape[0] > 50 and fs_basic.shape[0] > 50
        and bool(torch.all((norm_lens > 0.99) & (norm_lens < 1.01)))
        and v_cols.shape == (vs_surf.shape[0], 3) and float(v_cols.min()) >= 0.0 and float(v_cols.max()) <= 1.0
        and magic == b"glTF" and version == 2 and total_len == len(glb) and json_tag == 0x4E4F534A
        and {"POSITION", "COLOR_0", "NORMAL"} <= set(attrs.keys())
        and "element vertex 16\n" in hdr_txt
        and len(ply) - hdr_end == n_splats * expected_props * 4
    )

    # 4. Mocked 3D engines under no_grad writing artifacts to outdir_3d_samples
    sample_rgb = Image.new("RGB", (64, 64), (180, 70, 50))
    grad_seen: list[bool] = []
    sphere = _sphere_voxels(size=20, radius=6.0).unsqueeze(0)

    def _mock_sample(model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, **kw):
        grad_seen.append(torch.is_grad_enabled())
        return latent_image

    with tempfile.TemporaryDirectory() as td_out, mock.patch.dict(shared.opts.data, {"outdir_3d_samples": td_out, "outdir_samples": ""}):
        # 4a. Hunyuan3D single view + multi-view depth=21 auto latent_resolution
        lat_shapes: list[int] = []
        hy_vae = types.SimpleNamespace(decode=lambda lat, vae_options=None: sphere)
        hy_cv = types.SimpleNamespace(encode_image=lambda im: types.SimpleNamespace(last_hidden_state=torch.ones(1, 8, 16)))

        def _hy_sample(model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, **kw):
            grad_seen.append(torch.is_grad_enabled())
            lat_shapes.append(int(latent_image.shape[-1]))
            return torch.zeros_like(latent_image)

        hy_patcher = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=types.SimpleNamespace(depth=21)))
        with mock.patch.object(three_d_tools, "resolve_3d_model", return_value="/m/hy.safetensors"), mock.patch.object(
            comfy.sd, "load_checkpoint_guess_config", return_value=(hy_patcher, None, hy_vae, hy_cv)
        ), mock.patch.object(comfy.sample, "prepare_noise", side_effect=lambda x, s: x), mock.patch.object(
            comfy.sample, "sample", side_effect=_hy_sample
        ):
            import modules_forge.vision_tools as vt
            vt.unload_vision_models()
            hy_path, hy_bytes, _, hy_info = three_d_tools.run_hunyuan3d(
                sample_rgb,
                views={"left": sample_rgb, "back": sample_rgb},
                steps=2,
                octree_resolution=20,
                threshold=0.0,
            )

        # 4b. TRELLIS.2 Structure -> Shape -> 1024 cascade -> Texture
        fake_ss_grid = _sphere_voxels(size=32, radius=8.0).unsqueeze(0).unsqueeze(1)
        fake_sub = types.SimpleNamespace(feats=torch.ones(8, 32), coords=torch.zeros(8, 4, dtype=torch.int32))
        tr_shape_vae = types.SimpleNamespace(
            vae_dtype=torch.float32,
            prepare_decode=lambda shape: 1,
            first_stage_model=types.SimpleNamespace(
                decode_structure=lambda x: fake_ss_grid,
                upsample_shape=lambda slat, upsample_times=4: torch.tensor([[0, 2, 2, 2], [0, 3, 2, 2]], dtype=torch.int32),
                decode_shape_slat=lambda slat, res: ([(vs_surf, fs_surf)], [fake_sub]),
            ),
        )
        tr_tex_vae = types.SimpleNamespace(
            vae_dtype=torch.float32,
            prepare_decode=lambda shape: 1,
            first_stage_model=types.SimpleNamespace(
                decode_tex_slat=lambda slat, subs: types.SimpleNamespace(
                    coords=torch.tensor([[0, 5, 5, 5], [0, 10, 10, 10]], dtype=torch.int32),
                    feats=torch.tensor([[0.9, 0.2, 0.2, 0.0, 0.5, 1.0], [0.2, 0.7, 0.9, 0.0, 0.5, 1.0]]),
                )
            ),
        )
        tr_cv = types.SimpleNamespace(
            patcher=None,
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.5, 0.5, 0.5],
            model=lambda x, skip_norm_elementwise=True: (torch.ones(x.shape[0], 10, 16),),
        )
        tr_patcher = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=types.SimpleNamespace(init_txt_model=True)))
        with mock.patch.object(three_d_tools, "resolve_3d_model", return_value="/m/tr2.safetensors"), mock.patch(
            "modules_forge.sr_tools._resolve_vae_path", side_effect=["/m/shape_vae.safetensors", "/m/tex_vae.safetensors"]
        ), mock.patch.object(three_d_tools, "_resolve_clip_vision_path", return_value="/m/dino3l.safetensors"), mock.patch(
            "modules_forge.sr_tools._load_diffusion_only", return_value=tr_patcher
        ), mock.patch(
            "modules_forge.sr_tools._load_vae_with_metadata", side_effect=[tr_shape_vae, tr_tex_vae]
        ), mock.patch("comfy.clip_vision.load", return_value=tr_cv), mock.patch(
            "comfy.model_management.load_model_gpu", lambda *a, **k: None
        ), mock.patch.object(comfy.sample, "prepare_noise", side_effect=lambda x, s: x), mock.patch.object(
            comfy.sample, "sample", side_effect=_mock_sample
        ):
            vt.unload_vision_models()
            tr_path, tr_bytes, _, tr_info = three_d_tools.run_trellis2(
                sample_rgb, resolution=1024, generate_texture=True, steps=2, auto_remove_bg=False
            )

        # 4c. TripoSplat
        class _FakeGauss:
            def render_tensors(self):
                return pos, scales, rots, opacities, sh

        ts_splat_vae = types.SimpleNamespace(
            patcher=None,
            device=torch.device("cpu"),
            vae_dtype=torch.float32,
            first_stage_model=types.SimpleNamespace(
                gaussians_per_point=32,
                gs=types.SimpleNamespace(model_channels=32),
                decode=lambda lat, num_gaussians=32768, generator=None: [_FakeGauss()],
            ),
        )
        ts_ref_vae = types.SimpleNamespace(encode=lambda im: torch.zeros(1, 128, 8, 8))
        ts_cv = types.SimpleNamespace(
            patcher=None,
            load_device=torch.device("cpu"),
            model=lambda pixel_values=None: (torch.ones(1, 12, 16),),
        )
        with mock.patch.object(three_d_tools, "resolve_3d_model", return_value="/m/ts.safetensors"), mock.patch(
            "modules_forge.sr_tools._resolve_vae_path", side_effect=["/m/ts_vae.safetensors", "/m/flux2_vae.safetensors"]
        ), mock.patch.object(three_d_tools, "_resolve_clip_vision_path", return_value="/m/dino3h.safetensors"), mock.patch(
            "modules_forge.sr_tools._load_diffusion_only", return_value=types.SimpleNamespace()
        ), mock.patch(
            "modules_forge.sr_tools._load_vae_with_metadata", side_effect=[ts_splat_vae, ts_ref_vae]
        ), mock.patch("comfy.clip_vision.load", return_value=ts_cv), mock.patch(
            "comfy.model_management.load_model_gpu", lambda *a, **k: None
        ), mock.patch(
            "comfy.model_management.load_models_gpu", lambda *a, **k: None
        ), mock.patch.object(comfy.sample, "prepare_noise", side_effect=lambda x, s: x), mock.patch.object(
            comfy.sample, "sample", side_effect=_mock_sample
        ):
            vt.unload_vision_models()
            ts_path, ts_bytes, _, ts_info = three_d_tools.run_triposplat(
                sample_rgb, num_gaussians=32768, steps=2, auto_remove_bg=False
            )

        # 4d. SV3D orbit MP4 + VideoTriangleCFGGuidance patch
        cfg_fns: list = []

        class _SvPatcher:
            def clone(self):
                return self

            def set_model_sampler_cfg_function(self, fn):
                cfg_fns.append(fn)

        sv_vae = types.SimpleNamespace(
            encode=lambda im: torch.zeros(1, 4, 8, 8),
            decode=lambda lat: torch.full((lat.shape[0], 64, 64, 3), 0.45),
        )
        sv_cv = types.SimpleNamespace(encode_image=lambda im: types.SimpleNamespace(image_embeds=torch.ones(1, 1024)))
        with mock.patch.object(three_d_tools, "resolve_3d_model", return_value="/m/sv3d.safetensors"), mock.patch.object(
            comfy.sd, "load_checkpoint_guess_config", return_value=(_SvPatcher(), None, sv_vae, sv_cv)
        ), mock.patch.object(comfy.sample, "prepare_noise", side_effect=lambda x, s: x), mock.patch.object(
            comfy.sample, "sample", side_effect=_mock_sample
        ):
            vt.unload_vision_models()
            sv_path, sv_bytes, _, sv_info = three_d_tools.run_sv3d(
                sample_rgb, width=64, height=64, video_frames=4, cfg=3.0, min_cfg=1.0, steps=2
            )

        with av.open(io.BytesIO(sv_bytes)) as container:
            sv_decoded = sum(1 for _ in container.decode(container.streams.video[0]))

        checks["all 4 mocked 3D engines run under no_grad and write GLB/PLY/MP4 to outdir_3d_samples"] = (
            bool(grad_seen) and not any(grad_seen)
            and lat_shapes == [4096]
            and os.path.isfile(hy_path) and hy_path.startswith(td_out) and hy_bytes[:4] == b"glTF"
            and os.path.isfile(tr_path) and tr_info["textured"] is True and tr_info["resolution"] == 1024 and tr_bytes[:4] == b"glTF"
            and os.path.isfile(ts_path) and ts_bytes.startswith(b"ply\n") and ts_info["gaussians"] == n_splats
            and os.path.isfile(sv_path) and sv_decoded == 4 and len(cfg_fns) == 1
        )

    # 4e. medios#1: A1111 <-> Comfy sampler/scheduler translation (strictly KSampler, never NATIVE_EXTRA_SAMPLERS)
    import comfy.samplers
    from modules_forge import sampling_host

    ks_samplers = set(comfy.samplers.KSampler.SAMPLERS)
    ks_schedulers = set(comfy.samplers.KSampler.SCHEDULERS)
    extra_only = set(sampling_host.NATIVE_EXTRA_SAMPLERS) - ks_samplers
    sampler_map_ok = (
        three_d_tools.resolve_comfy_sampler("euler") == "euler"
        and three_d_tools.resolve_comfy_sampler("Euler") == "euler"
        and three_d_tools.resolve_comfy_sampler("DPM++ 2M") == "dpmpp_2m"
        and three_d_tools.resolve_comfy_sampler("dpmpp_2m") == "dpmpp_2m"
        and three_d_tools.resolve_comfy_sampler("DPM++ 2M SDE") == "dpmpp_2m_sde"
        and three_d_tools.resolve_comfy_sampler("Euler a") == "euler_ancestral"
        and three_d_tools.resolve_comfy_sampler("Euler A2") == "euler"
        and three_d_tools.resolve_comfy_sampler("DPM++ SDE CFG++") == "euler"
        and all(three_d_tools.resolve_comfy_sampler(name) in ks_samplers and three_d_tools.resolve_comfy_sampler(name) not in extra_only for name in extra_only)
        and three_d_tools.resolve_comfy_sampler("NonExistentSampler") == "euler"
    )
    scheduler_map_ok = (
        three_d_tools.resolve_comfy_scheduler("simple") == "simple"
        and three_d_tools.resolve_comfy_scheduler("Simple") == "simple"
        and three_d_tools.resolve_comfy_scheduler("karras") == "karras"
        and three_d_tools.resolve_comfy_scheduler("Karras") == "karras"
        and three_d_tools.resolve_comfy_scheduler("SGM Uniform") == "sgm_uniform"
        and three_d_tools.resolve_comfy_scheduler("Automatic") == "normal"
        and three_d_tools.resolve_comfy_scheduler("Align Your Steps") == "simple"
        and three_d_tools.resolve_comfy_scheduler("NonExistentScheduler") == "simple"
    )

    seen_sample_args: list[tuple[str, str]] = []

    def _recording_sample(model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, **kw):
        seen_sample_args.append((sampler_name, scheduler))
        return torch.zeros_like(latent_image)

    with tempfile.TemporaryDirectory() as td_out, mock.patch.dict(shared.opts.data, {"outdir_3d_samples": td_out, "outdir_samples": ""}):
        with mock.patch.object(three_d_tools, "resolve_3d_model", return_value="/m/hy.safetensors"), mock.patch.object(
            comfy.sd, "load_checkpoint_guess_config", return_value=(hy_patcher, None, hy_vae, hy_cv)
        ), mock.patch.object(comfy.sample, "prepare_noise", side_effect=lambda x, s: x), mock.patch.object(
            comfy.sample, "sample", side_effect=_recording_sample
        ):
            vt.unload_vision_models()
            _, _, _, hy_info_4e = three_d_tools.run_hunyuan3d(
                sample_rgb, steps=2, octree_resolution=20, threshold=0.0,
                sampler_name="DPM++ 2M", scheduler="Karras",
            )
        with mock.patch.object(three_d_tools, "resolve_3d_model", return_value="/m/sv3d.safetensors"), mock.patch.object(
            comfy.sd, "load_checkpoint_guess_config", return_value=(_SvPatcher(), None, sv_vae, sv_cv)
        ), mock.patch.object(comfy.sample, "prepare_noise", side_effect=lambda x, s: x), mock.patch.object(
            comfy.sample, "sample", side_effect=_recording_sample
        ):
            vt.unload_vision_models()
            _, _, _, sv_info_4e = three_d_tools.run_sv3d(
                sample_rgb, width=64, height=64, video_frames=4, cfg=3.0, min_cfg=1.0, steps=2,
                sampler_name="DPM++ 2M SDE", scheduler="Automatic",
            )
    checks["medios#1: A1111 sampler/scheduler names translate strictly to ComfyUI KSampler names"] = (
        sampler_map_ok and scheduler_map_ok
        and seen_sample_args == [("dpmpp_2m", "karras"), ("dpmpp_2m_sde", "normal")]
    )

    def _raises_value_error(fn, *args, **kwargs):
        try:
            fn(*args, **kwargs)
            return False
        except ValueError:
            return True

    checks["validate_comfy_sampler/scheduler reject unknown names and 3D info dicts record resolved sampler_name and scheduler"] = (
        three_d_tools.validate_comfy_sampler(None) == "euler"
        and three_d_tools.validate_comfy_sampler("   ") == "euler"
        and three_d_tools.validate_comfy_sampler("DPM++ 2M") == "dpmpp_2m"
        and _raises_value_error(three_d_tools.validate_comfy_sampler, "NonExistentSampler")
        and _raises_value_error(three_d_tools.validate_comfy_sampler, "Euler A2")
        and three_d_tools.validate_comfy_scheduler(None) == "simple"
        and three_d_tools.validate_comfy_scheduler("  ", default="karras") == "karras"
        and three_d_tools.validate_comfy_scheduler("Karras") == "karras"
        and three_d_tools.validate_comfy_scheduler("Automatic") == "normal"
        and _raises_value_error(three_d_tools.validate_comfy_scheduler, "NonExistentScheduler")
        and _raises_value_error(three_d_tools.validate_comfy_scheduler, "Align Your Steps")
        and hy_info.get("sampler_name") == "euler" and hy_info.get("scheduler") == "simple"
        and tr_info.get("sampler_name") == "euler" and tr_info.get("scheduler") == "simple"
        and ts_info.get("sampler_name") == "euler" and ts_info.get("scheduler") == "simple"
        and sv_info.get("sampler_name") == "euler" and sv_info.get("scheduler") == "karras"
        and hy_info_4e.get("sampler_name") == "dpmpp_2m" and hy_info_4e.get("scheduler") == "karras"
        and sv_info_4e.get("sampler_name") == "dpmpp_2m_sde" and sv_info_4e.get("scheduler") == "normal"
    )

    # 4f. medios#2: BiRefNet auto_remove_bg runs BEFORE loading 3D model so _LOADED_TOOL retains the 3D model
    birefnet_calls: list[tuple[str, bool]] = []

    def _mock_birefnet(imgs, model_path=None, output_mode="rgba", *, keep_cached=True):
        birefnet_calls.append((output_mode, keep_cached))
        if keep_cached:
            vt.get_cached_tool_model("birefnet", "/m/birefnet.safetensors", lambda p: types.SimpleNamespace(patcher=None))
        mask_img = Image.new("L", imgs[0].size, 255)
        return ([imgs[0]], [mask_img], {"model": "birefnet.safetensors"})

    with tempfile.TemporaryDirectory() as td_out, mock.patch.dict(shared.opts.data, {"outdir_3d_samples": td_out, "outdir_samples": ""}), mock.patch.object(
        vt, "run_birefnet", side_effect=_mock_birefnet
    ):
        with mock.patch.object(three_d_tools, "resolve_3d_model", return_value="/m/hy.safetensors"), mock.patch.object(
            comfy.sd, "load_checkpoint_guess_config", return_value=(hy_patcher, None, hy_vae, hy_cv)
        ), mock.patch.object(comfy.sample, "prepare_noise", side_effect=lambda x, s: x), mock.patch.object(
            comfy.sample, "sample", side_effect=_hy_sample
        ):
            vt.unload_vision_models()
            three_d_tools.run_hunyuan3d(
                sample_rgb,
                views={"left": sample_rgb, "back": sample_rgb, "right": sample_rgb},
                steps=2,
                octree_resolution=20,
                threshold=0.0,
                auto_remove_bg=True,
            )
            hy_loaded_key = (vt._LOADED_TOOL.get("key") or (None,))[0]

        with mock.patch.object(three_d_tools, "resolve_3d_model", return_value="/m/tr2.safetensors"), mock.patch(
            "modules_forge.sr_tools._resolve_vae_path", side_effect=["/m/shape_vae.safetensors", "/m/tex_vae.safetensors"]
        ), mock.patch.object(three_d_tools, "_resolve_clip_vision_path", return_value="/m/dino3l.safetensors"), mock.patch(
            "modules_forge.sr_tools._load_diffusion_only", return_value=tr_patcher
        ), mock.patch(
            "modules_forge.sr_tools._load_vae_with_metadata", side_effect=[tr_shape_vae, tr_tex_vae]
        ), mock.patch("comfy.clip_vision.load", return_value=tr_cv), mock.patch(
            "comfy.model_management.load_model_gpu", lambda *a, **k: None
        ), mock.patch.object(comfy.sample, "prepare_noise", side_effect=lambda x, s: x), mock.patch.object(
            comfy.sample, "sample", side_effect=_mock_sample
        ):
            three_d_tools.run_trellis2(
                sample_rgb, resolution=512, generate_texture=True, steps=2, auto_remove_bg=True
            )
            tr_loaded_key = (vt._LOADED_TOOL.get("key") or (None,))[0]

        with mock.patch.object(three_d_tools, "resolve_3d_model", return_value="/m/ts.safetensors"), mock.patch(
            "modules_forge.sr_tools._resolve_vae_path", side_effect=["/m/ts_vae.safetensors", "/m/flux2_vae.safetensors"]
        ), mock.patch.object(three_d_tools, "_resolve_clip_vision_path", return_value="/m/dino3h.safetensors"), mock.patch(
            "modules_forge.sr_tools._load_diffusion_only", return_value=types.SimpleNamespace()
        ), mock.patch(
            "modules_forge.sr_tools._load_vae_with_metadata", side_effect=[ts_splat_vae, ts_ref_vae]
        ), mock.patch("comfy.clip_vision.load", return_value=ts_cv), mock.patch(
            "comfy.model_management.load_model_gpu", lambda *a, **k: None
        ), mock.patch(
            "comfy.model_management.load_models_gpu", lambda *a, **k: None
        ), mock.patch.object(comfy.sample, "prepare_noise", side_effect=lambda x, s: x), mock.patch.object(
            comfy.sample, "sample", side_effect=_mock_sample
        ):
            three_d_tools.run_triposplat(
                sample_rgb, num_gaussians=32768, steps=2, auto_remove_bg=True
            )
            ts_loaded_key = (vt._LOADED_TOOL.get("key") or (None,))[0]

    checks["medios#2: BiRefNet auto_remove_bg runs before caching 3D model so _LOADED_TOOL retains hunyuan3d/trellis2/triposplat"] = (
        len(birefnet_calls) == 6
        and all(kc is False for _, kc in birefnet_calls)
        and hy_loaded_key == "hunyuan3d"
        and tr_loaded_key == "trellis2"
        and ts_loaded_key == "triposplat"
    )

    # 4g. Transient BiRefNet keeps cached 3D model across consecutive & mixed runs without eviction
    from modules_forge import forge_memory

    hy_loads: list[str] = []
    bg_loads: list[str] = []
    bg_patchers: list[object] = []
    bg_unloads: list[object] = []

    def _counting_hy_load(p, **kw):
        hy_loads.append(p)
        return (hy_patcher, None, hy_vae, hy_cv)

    def _counting_bg_load(p):
        bg_loads.append(p)
        sentinel_patcher = object()
        bg_patchers.append(sentinel_patcher)
        return types.SimpleNamespace(
            patcher=sentinel_patcher,
            encode_image=lambda t: torch.ones((t.shape[0], t.shape[1], t.shape[2]), dtype=torch.float32),
        )

    def _recording_unload(patcher):
        bg_unloads.append(patcher)

    with tempfile.TemporaryDirectory() as td_out, mock.patch.dict(shared.opts.data, {"outdir_3d_samples": td_out, "outdir_samples": ""}), \
         mock.patch.object(three_d_tools, "resolve_3d_model", return_value="/m/hy.safetensors"), \
         mock.patch.object(vt, "resolve_tool_model", return_value="/m/birefnet.safetensors"), \
         mock.patch.object(vt, "_load_birefnet", side_effect=_counting_bg_load), \
         mock.patch.object(forge_memory, "unload_patcher", side_effect=_recording_unload), \
         mock.patch.object(comfy.sd, "load_checkpoint_guess_config", side_effect=_counting_hy_load), \
         mock.patch.object(comfy.sample, "prepare_noise", side_effect=lambda x, s: x), \
         mock.patch.object(comfy.sample, "sample", side_effect=_hy_sample):
        vt.unload_vision_models()
        bg_unloads.clear()
        empty_before = not vt.has_cached_models()
        for _ in range(3):
            three_d_tools.run_hunyuan3d(
                sample_rgb, steps=2, octree_resolution=20, threshold=0.0, auto_remove_bg=True
            )
        consec_ok = (
            len(hy_loads) == 1
            and len(bg_loads) == 3
            and bg_unloads == bg_patchers
            and (vt._LOADED_TOOL.get("key") or (None,))[0] == "hunyuan3d"
            and vt.has_cached_models() is True
        )
        vt.unload_vision_models()
        unloaded_after_consec = vt.has_cached_models() is False

        hy_loads.clear()
        bg_loads.clear()
        bg_patchers.clear()
        bg_unloads.clear()
        for auto_bg in (False, True, False, True):
            three_d_tools.run_hunyuan3d(
                sample_rgb, steps=2, octree_resolution=20, threshold=0.0, auto_remove_bg=auto_bg
            )
        mixed_ok = (
            len(hy_loads) == 1
            and len(bg_loads) == 2
            and bg_unloads == bg_patchers
            and (vt._LOADED_TOOL.get("key") or (None,))[0] == "hunyuan3d"
            and vt.has_cached_models() is True
        )
        vt.unload_vision_models()
        unloaded_after_mixed = vt.has_cached_models() is False

    checks["transient BiRefNet keeps 3D model cached across 3 consecutive and mixed auto_remove_bg runs and has_cached_models tracks state"] = (
        empty_before and consec_ok and unloaded_after_consec and mixed_ok and unloaded_after_mixed
    )

    # 5. Real UI build: tab_3d isolated without ScriptRunner/#3d_prompt/#3d_extra_tabs + send_to_3d
    demo = ui.create_ui()
    cfg = demo.get_config_file()
    comps = cfg["components"]
    elems = {c.get("props", {}).get("elem_id") for c in comps}
    comp_by_elem = {c.get("props", {}).get("elem_id"): c["id"] for c in comps if c.get("props", {}).get("elem_id")}
    comp_props = {c.get("props", {}).get("elem_id"): c.get("props", {}) for c in comps if c.get("props", {}).get("elem_id")}
    deps = cfg["dependencies"]
    expected_sends = {"txt2img_send_to_3d", "img2img_send_to_3d", "video_send_to_3d", "extras_send_to_3d"}
    sends_ok = all(
        elem in comp_by_elem
        and any(d.get("targets") == [(comp_by_elem[elem], "click")] for d in deps)
        and any("switch_to_3d" in (d.get("js") or "") for d in deps if d.get("trigger_after") is not None)
        for elem in expected_sends
    )

    sampler_raw = comp_props["threed_sampler"].get("choices") or []
    scheduler_raw = comp_props["threed_scheduler"].get("choices") or []
    sampler_labels = [c[0] if isinstance(c, (tuple, list)) else c for c in sampler_raw]
    sampler_vals = [c[1] if isinstance(c, (tuple, list)) else c for c in sampler_raw]
    scheduler_labels = [c[0] if isinstance(c, (tuple, list)) else c for c in scheduler_raw]
    scheduler_vals = [c[1] if isinstance(c, (tuple, list)) else c for c in scheduler_raw]

    pipe_dep = next(d for d in deps if d.get("targets") == [(comp_by_elem["threed_pipeline"], "change")])
    sched_out_idx = pipe_dep["outputs"].index(comp_by_elem["threed_scheduler"])
    pipe_fn = demo.fns[pipe_dep["id"]].fn
    sv3d_sched = pipe_fn("sv3d")[sched_out_idx]["value"]
    hy_sched = pipe_fn("hunyuan3d")[sched_out_idx]["value"]
    tr_sched = pipe_fn("trellis2")[sched_out_idx]["value"]
    sp_sched = pipe_fn("triposplat")[sched_out_idx]["value"]

    sampler_mapped = [three_d_tools._map_comfy_sampler(v) for v in sampler_vals]
    scheduler_mapped = [three_d_tools._map_comfy_scheduler(v) for v in scheduler_vals]

    checks["medios#1: ui_3d builds deduplicated Comfy sampler/scheduler choices and updates scheduler to karras on SV3D"] = (
        len(sampler_vals) == len(set(sampler_vals))
        and len(sampler_labels) == len(set(sampler_labels))
        and len(sampler_mapped) == len(set(sampler_mapped))
        and all(m in ks_samplers for m in sampler_mapped)
        and not ({"euler", "Euler"} <= set(sampler_labels))
        and not ({"Euler A2", "DPM++ SDE CFG++", "Restart", "Euler Dy"} & set(sampler_labels))
        and len(scheduler_vals) == len(set(scheduler_vals))
        and len(scheduler_labels) == len(set(scheduler_labels))
        and len(scheduler_mapped) == len(set(scheduler_mapped))
        and all(m in ks_schedulers for m in scheduler_mapped)
        and not ({"simple", "Simple"} <= set(scheduler_labels))
        and three_d_tools._map_comfy_sampler(comp_props["threed_sampler"].get("value")) == "euler"
        and three_d_tools._map_comfy_scheduler(comp_props["threed_scheduler"].get("value")) == "simple"
        and three_d_tools._map_comfy_scheduler(sv3d_sched) == "karras"
        and tuple(three_d_tools._map_comfy_scheduler(x) for x in (hy_sched, tr_sched, sp_sched)) == ("simple", "simple", "simple")
    )

    simple_choice = scheduler_vals[0]
    karras_choice = next(c for c in scheduler_vals if three_d_tools._map_comfy_scheduler(c) == "karras")
    user_sched_choice = next(
        (c for c in scheduler_vals if three_d_tools._map_comfy_scheduler(c) == "exponential"),
        next(c for c in scheduler_vals if c not in (simple_choice, karras_choice)),
    )
    sw_to_sv3d_default = pipe_fn("sv3d", simple_choice)[sched_out_idx]
    sw_to_hy_default = pipe_fn("hunyuan3d", karras_choice)[sched_out_idx]
    sw_to_sv3d_user = pipe_fn("sv3d", user_sched_choice)[sched_out_idx]
    sw_to_hy_user = pipe_fn("hunyuan3d", user_sched_choice)[sched_out_idx]
    sw_to_tr_user = pipe_fn("trellis2", user_sched_choice)[sched_out_idx]
    sw_to_sp_user = pipe_fn("triposplat", user_sched_choice)[sched_out_idx]
    checks["ui_3d _on_pipeline_change preserves user-chosen non-default scheduler while toggling Simple <-> Karras for sv3d"] = (
        pipe_dep["inputs"] == [comp_by_elem["threed_pipeline"], comp_by_elem["threed_scheduler"]]
        and sw_to_sv3d_default.get("value") == karras_choice
        and sw_to_hy_default.get("value") == simple_choice
        and "value" not in sw_to_sv3d_user
        and "value" not in sw_to_hy_user
        and "value" not in sw_to_tr_user
        and "value" not in sw_to_sp_user
    )
    checks["real ui.create_ui builds isolated tab_3d with gr.Model3D, send_to_3d, and outdir_3d_samples"] = (
        {"tab_3d", "threed_model3d", "threed_video", "threed_image", "threed_generate"} <= elems
        and not {"3d_prompt", "3d_extra_tabs"} & elems
        and "3d" not in scripts.MEDIA_TABS
        and shared.tab_names[4:6] == ["Extras", "3D"]
        and sends_ok
        and "outdir_3d_samples" in shared_options.options_templates
        and hasattr(shared.opts, "outdir_3d_samples")
        and "outdir_3d_samples" in shared_options.restricted_opts
    )

    # 6. REST API /sdapi/v1/3d/models and /sdapi/v1/3d/run
    api_inst = api_module.Api.__new__(api_module.Api)
    api_inst.queue_lock = threading.Lock()
    img_b64 = _pil_b64(sample_rgb)
    with mock.patch.object(three_d_tools, "list_3d_models", side_effect=lambda t: [(f"{t}.safetensors", f"/m/{t}.safetensors")]):
        cat = api_inst.threed_models_api()
    with mock.patch.object(three_d_tools, "run_hunyuan3d", return_value=("/tmp/a.glb", b"glTF1234", sample_rgb, {"tool": "hunyuan3d"})):
        r_glb = api_inst.threed_run_api({"tool": "hunyuan3d", "image": img_b64})
    with mock.patch.object(three_d_tools, "run_triposplat", return_value=("/tmp/a.ply", b"ply\n1234", sample_rgb, {"tool": "triposplat"})):
        r_ply = api_inst.threed_run_api({"tool": "triposplat", "image": img_b64})
    with mock.patch.object(three_d_tools, "run_sv3d", return_value=("/tmp/a.mp4", b"ftypmp42", sample_rgb, {"tool": "sv3d"})):
        r_mp4 = api_inst.threed_run_api({"tool": "sv3d", "image": img_b64})

    try:
        api_inst.threed_run_api({"tool": "unknown_3d", "image": img_b64})
        bad_tool = False
    except HTTPException as exc:
        bad_tool = exc.status_code == 422

    try:
        api_inst.threed_run_api({"tool": "hunyuan3d"})
        missing_img = False
    except HTTPException as exc:
        missing_img = exc.status_code == 422

    try:
        with mock.patch.object(three_d_tools, "run_trellis2", side_effect=FileNotFoundError("no weights")):
            api_inst.threed_run_api({"tool": "trellis2", "image": img_b64})
        missing_w = False
    except HTTPException as exc:
        missing_w = exc.status_code == 404

    checks["REST API threed_models_api and threed_run_api handle glb/ply/mp4 and 422/404 errors"] = (
        set(cat.keys()) == {"hunyuan3d", "trellis2", "triposplat", "sv3d"}
        and r_glb["format"] == "glb" and base64.b64decode(r_glb["data"]) == b"glTF1234" and len(r_glb["preview_image"]) > 16
        and r_ply["format"] == "ply" and base64.b64decode(r_ply["data"]) == b"ply\n1234"
        and r_mp4["format"] == "mp4" and base64.b64decode(r_mp4["data"]) == b"ftypmp42"
        and bad_tool and missing_img and missing_w
    )

    from fastapi import FastAPI
    from fastapi.responses import Response
    from starlette.testclient import TestClient
    from modules import initialize_util

    mw_app = FastAPI()
    ply_bytes = b"ply\n" + (b"x" * 2048)
    splat_bytes = b"SPLAT" + (b"z" * 2048)
    json_bytes = b'{"ok": "' + (b"y" * 2048) + b'"}'

    @mw_app.get("/file={file_path:path}")
    def _serve_file(file_path: str):
        payload = splat_bytes if file_path.endswith(".splat") else ply_bytes
        return Response(content=payload, media_type="application/octet-stream")

    @mw_app.get("/large.json")
    def _serve_json():
        return Response(content=json_bytes, media_type="application/json")

    with mock.patch.object(initialize_util, "configure_cors_middleware"):
        initialize_util.setup_middleware(mw_app)

    mw_client = TestClient(mw_app)
    r_ply_asset = mw_client.get("/file=/tmp/sample%20mesh.ply", headers={"Accept-Encoding": "gzip"})
    r_splat_asset = mw_client.get("/file=/tmp/sample.splat", headers={"Accept-Encoding": "gzip"})
    r_json_asset = mw_client.get("/large.json", headers={"Accept-Encoding": "gzip"})
    checks["GZipMiddleware bypasses binary 3D/media files preserving exact Content-Length while compressing JSON"] = (
        r_ply_asset.status_code == 200
        and "content-encoding" not in r_ply_asset.headers
        and int(r_ply_asset.headers["content-length"]) == len(ply_bytes)
        and r_ply_asset.content == ply_bytes
        and r_splat_asset.status_code == 200
        and "content-encoding" not in r_splat_asset.headers
        and int(r_splat_asset.headers["content-length"]) == len(splat_bytes)
        and r_splat_asset.content == splat_bytes
        and r_json_asset.status_code == 200
        and r_json_asset.headers.get("content-encoding") == "gzip"
    )
    return checks


def main() -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as td:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", td, "--no-download-sd-model"]
        importlib.import_module("modules.launch_utils")
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        from modules import initialize, sd_models
        sd_models.model_data.was_loaded_at_least_once = True
        initialize.initialize()
        checks = run_checks()

    for name, ok in checks.items():
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_3d_tab():
    proc = subprocess.run(
        [sys.executable, "-I", "-B", __file__],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0 and proc.stdout.strip().splitlines()[-1:] == ["OK"], proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
