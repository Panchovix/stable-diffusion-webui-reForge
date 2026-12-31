"""CPU checks for Phase 5A: model_index, SAM3DBody shim, vision engines, FlowRVS, ControlNet, Extras, and REST API."""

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
    data = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(data)) + data + bytes(offset))


def _pil_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_checks() -> dict[str, bool]:
    import comfy.cli_args
    assert comfy.cli_args.args.cpu, "Vision tests must initialize the backend in CPU mode"

    from comfy.ldm.sam3d_body.model.model import SAM3DBody
    from comfy_extras.mediapipe.face_landmarker import FaceLandmarker
    from comfy_extras.pose.keypoint_draw import KeypointDraw
    from comfy_extras.sam3d_body import face_expression, rasterizer, utils as sam3d_utils
    from comfy_extras.sam3d_body.export import capsules, glb_shared, openpose_2d
    from modules import cmd_args, scripts_postprocessing, shared
    from modules.api import api as api_module
    from modules_forge import families, family_hints, model_index, native_pipeline, sam3d_body_tools, vision_tools
    from modules_forge.shared import supported_preprocessors
    from scripts import postprocessing_vision_tools

    checks: dict[str, bool] = {}

    # 1. Folders, CLI flags, synthetic non-gen detection, exclusion from diffusion_models(), WAN21_FlowRVS active
    expected_folders = ("geometry_estimation", "detection", "background_removal")
    checks["model_index exposes extended 5A folders and flags"] = (
        all(f in model_index.FOLDERS for f in expected_folders)
        and all(f in model_index.FLAGS for f in expected_folders)
        and all(
            cmd_args.parser.get_default(f"{f}_dir") is not None or f"--{f.replace('_', '-')}-dir" in cmd_args.parser._option_string_actions
            for f in expected_folders
        )
    )

    with tempfile.TemporaryDirectory() as td:
        birefnet_p = os.path.join(td, "background_removal", "birefnet_test.safetensors")
        birefnet_v2_p = os.path.join(td, "background_removal", "birefnet_v2_test.safetensors")
        moge_v1_p = os.path.join(td, "geometry_estimation", "moge_v1_test.safetensors")
        moge_v2_p = os.path.join(td, "geometry_estimation", "moge_v2_test.safetensors")
        moge_v3_p = os.path.join(td, "geometry_estimation", "moge_v3_test.safetensors")
        sam3d_p = os.path.join(td, "detection", "sam3d_body_test.safetensors")

        _write_safetensors(birefnet_p, {"bb.layers.1.blocks.0.attn.relative_position_index": [1, 49, 49]})
        _write_safetensors(birefnet_v2_p, {"decoder.pyramid_necks.0.weight": [64, 64, 1, 1]})
        _write_safetensors(moge_v1_p, {"head.projects.0.weight": [1, 1], "backbone.blocks.0.attn.qkv.weight": [3, 1]})
        _write_safetensors(moge_v2_p, {"points_head.projects.0.weight": [1, 1], "encoder.backbone.blocks.0.attn.qkv.weight": [3, 1]})
        _write_safetensors(moge_v3_p, {"scale_head.2.weight": [1, 1], "backbone.encoder.layer.0.attention.attention.query.weight": [1, 1]})
        _write_safetensors(sam3d_p, {"ray_cond_emb.norm.weight": [1], "ray_cond_emb_hand.conv.weight": [1, 1, 1, 1]})

        s_biref = model_index.scan(birefnet_p)
        s_biref_v2 = model_index.scan(birefnet_v2_p)
        s_m1 = model_index.scan(moge_v1_p)
        s_m2 = model_index.scan(moge_v2_p)
        s_m3 = model_index.scan(moge_v3_p)
        s_s3d = model_index.scan(sam3d_p)
        checks["model_index.scan detects birefnet, birefnet_v2, moge v1/v2/v3, and sam3d_body"] = (
            s_biref.get("role") == "background_removal" and s_biref.get("tool") == "birefnet"
            and s_biref_v2.get("role") == "background_removal" and s_biref_v2.get("tool") == "birefnet"
            and all(s.get("role") == "geometry_estimation" and s.get("tool") == "moge" for s in (s_m1, s_m2, s_m3))
            and s_s3d.get("role") == "detection" and s_s3d.get("tool") == "sam3d_body"
        )

    fake_entries = {
        "a": {"role": "background_removal", "tool": "birefnet", "file": "/x/birefnet.safetensors"},
        "b": {"role": "geometry_estimation", "tool": "moge", "file": "/x/moge2.safetensors"},
        "c": {"role": "detection", "tool": "sam3d_body", "file": "/x/sam3d.safetensors"},
        "d": {"role": "diffusion", "cls": "DepthAnything3", "kind": "other", "file": "/x/da3.safetensors"},
        "e": {"role": "checkpoint", "cls": "SAM31", "kind": "other", "file": "/x/sam31.safetensors"},
        "f": {"role": "diffusion", "cls": "WAN21_FlowRVS", "kind": "video", "file": "/x/wan_flow_rvs.safetensors"},
    }
    with mock.patch.object(model_index, "index", return_value=fake_entries):
        dmodels = model_index.diffusion_models()
        checks["non-generative vision weights excluded from diffusion_models while WAN21_FlowRVS stays"] = (
            len(dmodels) == 1 and dmodels[0].get("cls") == "WAN21_FlowRVS"
        )

    import comfy.supported_models
    by_name = {cls.__name__: cls for cls in comfy.supported_models.models}
    flow_fam = families.describe(by_name["WAN21_FlowRVS"]) if "WAN21_FlowRVS" in by_name else None
    checks["WAN21_FlowRVS active video family with WAN CLIP type and no shift default"] = (
        flow_fam is not None
        and flow_fam.kind == "video"
        and flow_fam.rejected is None
        and family_hints.CLIPTYPE.get("WAN21_FlowRVS") == "WAN"
        and "shift" not in (flow_fam.defaults or {})
        and "wan_flow_rvs" in (flow_fam.recipes or ())
        and callable(native_pipeline.recipe("wan_flow_rvs"))
    )

    # 2. SAM3DBody + comfy_extras shim imports
    checks["SAM3DBody and comfy_extras shim import cleanly on CPU"] = (
        SAM3DBody is not None
        and FaceLandmarker is not None
        and KeypointDraw is not None
        and hasattr(rasterizer, "render_pose_data_torch")
        and hasattr(capsules, "render_pose_data_capsules")
        and hasattr(openpose_2d, "render_pose_data_openpose")
        and hasattr(sam3d_utils, "run_batched_frames")
        and hasattr(glb_shared, "openpose_render_keypoints")
        and hasattr(face_expression, "arkit_to_expr_params")
    )

    # 3. Mocked engines + wan_flow_rvs_encode + 1-ch images() broadcast
    sample_pil = Image.new("RGB", (64, 64), (120, 80, 40))

    with mock.patch.object(vision_tools, "resolve_tool_model", return_value="/tmp/biref.safetensors"), \
         mock.patch.object(vision_tools, "get_cached_tool_model", return_value=types.SimpleNamespace(
             encode_image=lambda t: torch.full((t.shape[0], t.shape[1], t.shape[2]), 0.75)
         )), \
         mock.patch("modules_forge.dynamic_vram.after_stage"):
        p_rgba, masks, info_b = vision_tools.run_birefnet([sample_pil], output_mode="rgba")
        checks["run_birefnet returns RGBA cutout and mask"] = (
            len(p_rgba) == 1 and p_rgba[0].mode == "RGBA" and len(masks) == 1 and info_b["model"] == "biref.safetensors"
        )

    class _FakeDA3Diff:
        dtype = torch.float32

        def __call__(self, x):
            return {
                "depth": torch.linspace(0.0, 1.0, x.shape[-2] * x.shape[-1]).reshape(1, x.shape[-2], x.shape[-1]),
                "depth_conf": torch.ones(1, x.shape[-2], x.shape[-1]),
                "sky": torch.zeros(1, x.shape[-2], x.shape[-1]),
            }

    fake_da3_patcher = types.SimpleNamespace(
        model=types.SimpleNamespace(diffusion_model=_FakeDA3Diff())
    )
    with mock.patch.object(vision_tools, "resolve_tool_model", return_value="/tmp/da3.safetensors"), \
         mock.patch.object(vision_tools, "get_cached_tool_model", return_value=fake_da3_patcher), \
         mock.patch("comfy.model_management.load_model_gpu"), \
         mock.patch("comfy.model_management.get_torch_device", return_value=torch.device("cpu")), \
         mock.patch("modules_forge.dynamic_vram.after_stage"):
        p_da3, info_da3 = vision_tools.run_depth_anything_3([sample_pil], resolution=140, apply_sky_clip=True)
        checks["run_depth_anything_3 returns sized depth PIL and metadata"] = (
            len(p_da3) == 1 and p_da3[0].size == (64, 64) and info_da3["has_sky"] and info_da3["has_confidence"]
        )

    fake_moge = types.SimpleNamespace(
        version="v2",
        infer=lambda bchw, **kw: {
            "depth": torch.ones(bchw.shape[0], bchw.shape[2], bchw.shape[3]),
            "normal": torch.zeros(bchw.shape[0], bchw.shape[2], bchw.shape[3], 3),
            "intrinsics": torch.eye(3).unsqueeze(0).expand(bchw.shape[0], -1, -1),
            "mask": torch.ones(bchw.shape[0], bchw.shape[2], bchw.shape[3], dtype=torch.bool),
        },
    )
    with mock.patch.object(vision_tools, "resolve_tool_model", return_value="/tmp/moge.safetensors"), \
         mock.patch.object(vision_tools, "get_cached_tool_model", return_value=fake_moge), \
         mock.patch("modules_forge.dynamic_vram.after_stage"):
        p_moge_d, info_md = vision_tools.run_moge([sample_pil], output="depth")
        p_moge_n, info_mn = vision_tools.run_moge([sample_pil], output="normal_directx")
        checks["run_moge handles depth and normals"] = (
            p_moge_d[0].size == (64, 64) and p_moge_n[0].size == (64, 64) and info_mn["has_normal_head"]
        )

    fake_lotus_vae = types.SimpleNamespace(
        encode=lambda x: torch.zeros(x.shape[0], 4, x.shape[1] // 8, x.shape[2] // 8),
        decode=lambda s: torch.full((s.shape[0], s.shape[2] * 8, s.shape[3] * 8, 3), 0.5),
    )
    with mock.patch.object(vision_tools, "resolve_tool_model", return_value="/tmp/lotus.safetensors"), \
         mock.patch.object(vision_tools, "get_cached_tool_model", return_value=types.SimpleNamespace()), \
         mock.patch.object(vision_tools, "_get_lotus_vae", return_value=(fake_lotus_vae, "vae.pt")), \
         mock.patch("comfy.sample.prepare_empty_noise", return_value=torch.zeros(1, 4, 16, 16)), \
         mock.patch("comfy.sample.sample", return_value=torch.zeros(1, 4, 16, 16)), \
         mock.patch("modules_forge.dynamic_vram.after_stage"):
        p_lotus, info_l = vision_tools.run_lotus([sample_pil], resolution=128)
        checks["run_lotus decodes depth at original image size"] = (
            len(p_lotus) == 1 and p_lotus[0].size == (64, 64) and info_l["vae"] == "vae.pt"
        )

    fake_rt_patcher = types.SimpleNamespace(
        model=types.SimpleNamespace(
            diffusion_model=lambda x, wh: [
                {
                    "boxes": torch.tensor([[5.0, 6.0, 45.0, 56.0]]),
                    "labels": torch.tensor([0]),
                    "scores": torch.tensor([0.92]),
                }
                for _ in range(x.shape[0])
            ]
        )
    )
    with mock.patch.object(vision_tools, "resolve_tool_model", return_value="/tmp/rtdetr.safetensors"), \
         mock.patch.object(vision_tools, "get_cached_tool_model", return_value=fake_rt_patcher), \
         mock.patch("comfy.model_management.load_model_gpu"), \
         mock.patch("modules_forge.dynamic_vram.after_stage"):
        p_rt, b_rt, info_rt = vision_tools.run_rtdetr([sample_pil], threshold=0.5, class_name="person")
        checks["run_rtdetr returns annotated PIL and person bbox"] = (
            len(p_rt) == 1 and len(b_rt[0]) == 1 and b_rt[0][0]["label"] == "person" and info_rt["total_detections"] == 1
        )

    class _FakeSAM3Diff(torch.nn.Module):
        def __call__(self, frame, **kw):
            return {
                "boxes": [torch.tensor([[4.0, 4.0, 40.0, 50.0]])],
                "scores": [torch.tensor([3.0])],
                "masks": [torch.ones(1, 32, 32)],
            }

        def forward_segment(self, frame, **kw):
            return torch.ones(1, 1, 32, 32)

    fake_sam3_bundle = {
        "model": types.SimpleNamespace(model=types.SimpleNamespace(get_dtype=lambda: torch.float32, diffusion_model=_FakeSAM3Diff())),
        "clip": types.SimpleNamespace(
            tokenize=lambda text: [text],
            encode_from_tokens_scheduled=lambda toks: [[torch.zeros(1, 4, 8), {}]],
        ),
    }
    with mock.patch.object(vision_tools, "resolve_tool_model", return_value="/tmp/sam3.safetensors"), \
         mock.patch.object(vision_tools, "get_cached_tool_model", return_value=fake_sam3_bundle), \
         mock.patch("comfy.model_management.load_model_gpu"), \
         mock.patch("comfy.model_management.get_torch_device", return_value=torch.device("cpu")), \
         mock.patch("modules_forge.dynamic_vram.after_stage"):
        p_sam, ex_sam, b_sam, info_sam = vision_tools.run_sam3_detect([sample_pil], prompt="person", output_mode="cutout")
        checks["run_sam3_detect returns cutout, extra mask, and boxes"] = (
            p_sam[0].mode == "RGBA" and len(ex_sam) == 1 and len(b_sam[0]) == 1 and info_sam["objects_per_frame"] == [1]
        )

    fake_sam3d_inner = types.SimpleNamespace(
        image_size=256,
        head_pose=types.SimpleNamespace(faces_np=lambda: np.array([[0, 1, 2]], dtype=np.int32)),
        memory_used_forward=lambda n, h: 1024,
    )
    fake_sam3d_patcher = types.SimpleNamespace(model=fake_sam3d_inner)
    fake_person = {"pred_keypoints_2d": np.zeros((70, 2), dtype=np.float32)}
    def _mock_run_batched_frames(*args, **kwargs):
        assert not torch.is_grad_enabled(), "run_sam3d_body must run under torch.no_grad()"
        return [[fake_person]]

    with mock.patch.object(vision_tools, "resolve_tool_model", return_value="/tmp/sam3d.safetensors"), \
         mock.patch.object(vision_tools, "get_cached_tool_model", return_value=fake_sam3d_patcher), \
         mock.patch("comfy.model_management.load_models_gpu"), \
         mock.patch("comfy.model_management.intermediate_device", return_value=torch.device("cpu")), \
         mock.patch("comfy.model_management.intermediate_dtype", return_value=torch.float32), \
         mock.patch("comfy_extras.sam3d_body.utils.compute_canonical_colors", return_value=np.zeros((1, 3), dtype=np.float32)), \
         mock.patch("comfy_extras.sam3d_body.utils.compute_hand_vert_mask", return_value=np.zeros(1, dtype=bool)), \
         mock.patch("comfy_extras.sam3d_body.utils.run_batched_frames", side_effect=_mock_run_batched_frames), \
         mock.patch("comfy_extras.sam3d_body.export.openpose_2d.render_pose_data_openpose", return_value=torch.ones(64, 64, 3)), \
         mock.patch("comfy_extras.sam3d_body.export.openpose_2d._pack_dwpose_134", return_value=(np.zeros((134, 2), dtype=np.float32), np.ones(134, dtype=np.float32))), \
         mock.patch("modules_forge.dynamic_vram.after_stage"):
        p_s3d, info_s3d = sam3d_body_tools.run_sam3d_body([sample_pil], render_style="openpose_2d")
        checks["run_sam3d_body renders openpose_2d and emits openpose_json"] = (
            len(p_s3d) == 1
            and p_s3d[0].size == (64, 64)
            and "openpose_json" in info_s3d
            and len(info_s3d["openpose_json"]) == 1
            and len(info_s3d["openpose_json"][0]["people"]) == 1
        )

    fake_wan_vae = types.SimpleNamespace(encode=lambda frames: torch.ones(1, 16, 2, frames.shape[1] // 8, frames.shape[2] // 8))
    pos, neg, out_lat = vision_tools.wan_flow_rvs_encode(
        [["p"]], [["n"]], fake_wan_vae, 64, 64, 5, control_video=torch.zeros(2, 32, 32, 3)
    )
    checks["wan_flow_rvs_encode pads frames and produces samples dict"] = (
        pos == [["p"]] and neg == [["n"]] and tuple(out_lat["samples"].shape) == (1, 16, 2, 8, 8)
    )

    with mock.patch("modules_forge.video_upscale.videos", return_value=(None, False)):
        gray_img = torch.full((1, 8, 8, 1), 0.5)
        b_img = native_pipeline.images(types.SimpleNamespace(sd_model=None), gray_img)
        checks["native_pipeline.images broadcasts 1-ch outputs to 3-ch RGB"] = (
            tuple(b_img.shape) == (1, 3, 8, 8)
        )

    # 4. ControlNet preprocessors (load extension script if not loaded yet)
    pp_script = os.path.join(
        ROOT, "extensions-builtin", "forge_preprocessor_comfy_vision", "scripts", "preprocessor_comfy_vision.py"
    )
    spec = importlib.util.spec_from_file_location("preprocessor_comfy_vision", pp_script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    expected_pps = (
        "depth_anything_3",
        "depth_moge2",
        "normal_moge2",
        "depth_lotus",
        "openpose_sam3d_body",
        "normal_sam3d_body",
        "depth_sam3d_body",
    )
    arr_in = np.zeros((48, 64, 3), dtype=np.uint8)
    fake_pil_out = Image.new("RGB", (64, 48), (10, 20, 30))
    poses_captured = []
    with mock.patch.object(vision_tools, "run_depth_anything_3", return_value=([fake_pil_out], {})), \
         mock.patch.object(vision_tools, "run_moge", return_value=([fake_pil_out], {})), \
         mock.patch.object(vision_tools, "run_lotus", return_value=([fake_pil_out], {})), \
         mock.patch.object(
             sam3d_body_tools,
             "run_sam3d_body",
             return_value=([fake_pil_out], {"openpose_json": [{"people": [{"pose_keypoints_2d": [1.0, 2.0, 1.0]}]}]}),
         ):
        pp_ok = all(name in supported_preprocessors for name in expected_pps)
        for name in expected_pps:
            out_np = supported_preprocessors[name](
                arr_in, 504, json_pose_callback=poses_captured.append if name == "openpose_sam3d_body" else None
            )
            pp_ok = pp_ok and isinstance(out_np, np.ndarray) and out_np.shape == (48, 64, 3) and out_np.dtype == np.uint8
        checks["all 7 ControlNet preprocessors registered, run cleanly, and emit openpose JSON"] = (
            pp_ok and len(poses_captured) == 1 and "people" in poses_captured[0]
        )

    # 5. All 5 Extras ScriptPostprocessing classes (disabled no-op + enabled mocked + RT-DETR chaining)
    ext_classes = (
        postprocessing_vision_tools.ScriptPostprocessingBackgroundRemoval,
        postprocessing_vision_tools.ScriptPostprocessingDetection,
        postprocessing_vision_tools.ScriptPostprocessingDepthGeometry,
        postprocessing_vision_tools.ScriptPostprocessingSAM3,
        postprocessing_vision_tools.ScriptPostprocessingSAM3DBody,
    )
    import gradio as gr
    with gr.Blocks():
        ui_maps = {cls.__name__: cls().ui() for cls in ext_classes}

    pp_noop = scripts_postprocessing.PostprocessedImage(sample_pil)
    for cls in ext_classes:
        cls().process(pp_noop, enable=False)

    pp_chain = scripts_postprocessing.PostprocessedImage(sample_pil)
    chained_boxes = [{"x": 10.0, "y": 10.0, "width": 30.0, "height": 40.0, "label": "person", "score": 0.9}]
    sam3d_seen_boxes = []

    def _mock_sam3d(imgs, bboxes=None, **kw):
        sam3d_seen_boxes.append(bboxes)
        return ([Image.new("RGB", (64, 64), (50, 60, 70))], {"model": "sam3d.safetensors", "total_persons": 1})

    with mock.patch.object(vision_tools, "run_birefnet", return_value=([Image.new("RGBA", (64, 64))], [sample_pil], {"model": "b.safetensors", "output_mode": "rgba"})), \
         mock.patch.object(vision_tools, "run_rtdetr", return_value=([sample_pil], [chained_boxes], {"model": "rt.safetensors", "total_detections": 1})), \
         mock.patch.object(vision_tools, "run_depth_anything_3", return_value=([sample_pil], {"model": "da3.safetensors"})), \
         mock.patch.object(vision_tools, "run_sam3_detect", return_value=([sample_pil], [sample_pil], [chained_boxes], {"model": "sam3.safetensors", "objects_per_frame": [1]})), \
         mock.patch.object(sam3d_body_tools, "run_sam3d_body", side_effect=_mock_sam3d):
        postprocessing_vision_tools.ScriptPostprocessingBackgroundRemoval().process(pp_chain, enable=True, also_save_mask=True)
        postprocessing_vision_tools.ScriptPostprocessingDetection().process(pp_chain, enable=True)
        postprocessing_vision_tools.ScriptPostprocessingDepthGeometry().process(pp_chain, enable=True)
        postprocessing_vision_tools.ScriptPostprocessingSAM3().process(pp_chain, enable=True, prompt="person", use_rtdetr_bboxes=True)
        postprocessing_vision_tools.ScriptPostprocessingSAM3DBody().process(pp_chain, enable=True, use_rtdetr_bboxes=True)

    checks["all 5 Extras scripts build UI, no-op when disabled, and chain RT-DETR boxes"] = (
        all("enable" in m for m in ui_maps.values())
        and pp_noop.image is sample_pil and not pp_noop.info
        and len(pp_chain.extra_images) == 2
        and sam3d_seen_boxes == [chained_boxes]
    )

    # 6. REST API vision_models_api and vision_run_api
    api_inst = api_module.Api.__new__(api_module.Api)
    api_inst.queue_lock = threading.Lock()
    b64_in = _pil_b64(sample_pil)

    with mock.patch.object(vision_tools, "list_tool_models", side_effect=lambda t: [(f"{t}.safetensors", f"/m/{t}.safetensors")]):
        models_resp = api_inst.vision_models_api()
    with mock.patch.object(vision_tools, "run_rtdetr", return_value=([sample_pil], [chained_boxes], {"model": "rt.safetensors", "bboxes": [chained_boxes]})):
        run_resp = api_inst.vision_run_api({"tool": "rtdetr", "image": b64_in, "class_name": "person"})
    try:
        api_inst.vision_run_api({"tool": "unknown_tool", "image": b64_in})
        bad_tool_raised = False
    except HTTPException as exc:
        bad_tool_raised = exc.status_code == 422

    checks["REST API vision_models_api and vision_run_api behave cleanly"] = (
        set(models_resp.keys()) == {"birefnet", "depth_anything_3", "moge", "lotus", "rtdetr", "sam3", "sam3d_body"}
        and isinstance(run_resp.get("image"), str) and len(run_resp["image"]) > 16
        and run_resp["info"]["bboxes"] == [chained_boxes]
        and bad_tool_raised
    )
    return checks


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        sys.argv = [sys.argv[0], "--always-cpu", "--data-dir", td]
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


def test_phase5a_vision():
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
