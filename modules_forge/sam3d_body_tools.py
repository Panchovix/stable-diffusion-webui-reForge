"""SAM3D Body inference and rendering helpers for ControlNet, Extras, and API."""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np
import torch
from PIL import Image

from modules_forge import vision_tools


def _per_frame_bboxes_from_detections(bboxes, batch_size: int):
    if isinstance(bboxes, dict):
        norm = [[bboxes]]
    elif not bboxes:
        return None
    elif isinstance(bboxes[0], dict):
        norm = [bboxes]
    else:
        norm = list(bboxes)
    if len(norm) == 1:
        norm = norm * batch_size
    norm = (norm + [[]] * batch_size)[:batch_size]
    out = []
    for frame in norm:
        if frame:
            boxes = torch.tensor(
                [[d["x"], d["y"], d["x"] + d["width"], d["y"] + d["height"]] for d in frame],
                dtype=torch.float32,
            )
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
        out.append(boxes)
    return out


def load_sam3d_body(path: str):
    """Load a SAM3D Body safetensors checkpoint wrapped in CoreModelPatcher."""
    import comfy.model_management
    import comfy.model_patcher
    import comfy.ops
    import comfy.utils
    from comfy.ldm.sam3d_body.model.model import SAM3DBody
    from modules_forge import vae_nan

    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"SAM3D Body model not found: {path}")

    vae_nan.sync_disable_mmap()
    sd = comfy.utils.load_torch_file(path, safe_load=True)
    sd = {k.replace(".layers.0.0.", ".layers.0."): v for k, v in sd.items()}

    load_device = comfy.model_management.get_torch_device()
    weight_dtype = comfy.utils.weight_dtype(sd)
    torch_dtype = comfy.model_management.unet_dtype(
        device=load_device,
        model_params=-1,
        weight_dtype=weight_dtype,
    )
    manual_cast_dtype = comfy.model_management.unet_manual_cast(torch_dtype, load_device)

    quant_config = comfy.utils.detect_layer_quantization(sd, "")
    if quant_config is not None:
        operations = comfy.ops.mixed_precision_ops(quant_config, torch_dtype)
        logging.info("SAM3D-Body: detected mixed precision quantization, using MixedPrecisionOps")
    else:
        operations = comfy.ops.pick_operations(
            torch_dtype,
            manual_cast_dtype,
            load_device=load_device,
            disable_fast_fp8=True,
        )

    model = SAM3DBody(dtype=torch_dtype, operations=operations)
    sd.pop("hand_cls_embed.weight", None)
    sd.pop("hand_cls_embed.bias", None)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"SAM3D-Body checkpoint key mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )

    model.eval()
    model.backbone_dtype = torch_dtype
    return comfy.model_patcher.CoreModelPatcher(
        model,
        load_device=load_device,
        offload_device=comfy.model_management.unet_offload_device(),
        size=comfy.model_management.module_size(model),
    )


@torch.no_grad()
def _apply_face_expressions(sam3d_patcher, mhr_pose_data: dict, image: torch.Tensor) -> dict:
    from comfy_extras.sam3d_body import face_expression as fx
    import comfy.model_management

    comfy.model_management.load_model_gpu(sam3d_patcher)
    inner = sam3d_patcher.model
    frames = mhr_pose_data["frames"]
    batch = len(frames)
    if batch == 0 or not hasattr(inner, "face_landmarker"):
        return mhr_pose_data

    img_np = (image * 255.0).clamp(0.0, 255.0).to(torch.uint8).cpu().numpy()
    new_frames = [[dict(p) for p in f] for f in frames]
    max_persons = max((len(f) for f in new_frames), default=0)
    per_person_coefs = [[None] * batch for _ in range(max_persons)]
    n_total_frames_with_persons = 0
    crop_factor = 1.2
    h0, w0 = img_np.shape[1], img_np.shape[2]
    min_bbox_px = 32.0 * max(h0, w0) / (192.0 * 0.20)
    use_per_person_crops = any(
        (p["bbox"][3] - p["bbox"][1]) < min_bbox_px
        for persons in new_frames
        for p in persons
    )

    for fi in range(batch):
        persons = new_frames[fi]
        if not persons:
            continue
        n_total_frames_with_persons += 1
        img_fi = img_np[min(fi, img_np.shape[0] - 1)]
        person_bboxes = [np.asarray(p["bbox"], dtype=np.float32) for p in persons]
        h_img, w_img = img_fi.shape[:2]

        if use_per_person_crops:
            for pid, pb in enumerate(person_bboxes):
                if pid >= max_persons:
                    continue
                cr = fx.head_crop_from_keypoints(
                    persons[pid].get("pred_keypoints_2d"),
                    crop_factor,
                    w_img,
                    h_img,
                )
                if cr is None:
                    cr = fx.head_region_crop(pb, crop_factor, w_img, h_img)
                faces = fx.detect_faces_in_crop(inner, img_fi, cr, num_faces=1)
                if not faces:
                    continue
                pcx, pcy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
                best = min(
                    faces,
                    key=lambda f: (0.5 * (f["bbox_xyxy"][0] + f["bbox_xyxy"][2]) - pcx) ** 2
                    + (0.5 * (f["bbox_xyxy"][1] + f["bbox_xyxy"][3]) - pcy) ** 2,
                )
                per_person_coefs[pid][fi] = best["blendshapes"]
        else:
            faces = inner.face_landmarker.detect_batch([img_fi], num_faces=max(1, len(persons)))[0]
            if faces:
                assignment = fx.assign_faces_to_persons([f["bbox_xyxy"] for f in faces], person_bboxes)
                for pid, face_idx in enumerate(assignment):
                    if face_idx is None or pid >= max_persons:
                        continue
                    per_person_coefs[pid][fi] = faces[face_idx]["blendshapes"]

    if n_total_frames_with_persons >= 30:
        for pid in range(max_persons):
            per_person_coefs[pid] = fx.subtract_per_clip_baseline(per_person_coefs[pid], percentile=5.0)
    for pid in range(max_persons):
        per_person_coefs[pid] = fx.smooth_blendshape_series(per_person_coefs[pid], window=7)
        per_person_coefs[pid] = fx.fill_detection_gaps(per_person_coefs[pid], method="interpolate", max_gap=12)

    n_written = 0
    for fi in range(batch):
        for pid, p in enumerate(new_frames[fi]):
            if pid >= max_persons:
                continue
            coefs = per_person_coefs[pid][fi]
            if coefs is None:
                continue
            p["expr_params"] = fx.arkit_to_expr_params(
                coefs,
                strength=1.0,
                mouth_strength=1.0,
                eye_strength=2.0,
                brow_strength=2.0,
                input_threshold=0.02,
            ).astype(np.float32)
            n_written += 1

    if n_written > 0:
        fx.regenerate_mesh_from_params(inner, new_frames)

    out_pose = dict(mhr_pose_data)
    out_pose["frames"] = new_frames
    return out_pose


_MESH_SHADERS = {
    "mesh_default": "default",
    "mesh_normals": "normals",
    "mesh_rainbow": "rainbow",
    "mesh_depth": "depth",
}


def _pose_data_to_openpose_json(
    pose_data: dict[str, Any],
    frame_idx: int,
    w: int,
    h: int,
    include_hands: bool = True,
) -> dict[str, Any]:
    """Convert SAM3D Body frame detections to ControlNet-compatible OpenPose JSON."""
    from comfy_extras.sam3d_body.export.openpose_2d import _pack_dwpose_134

    def _pack_slice(kp: np.ndarray, scores: np.ndarray, start: int, end: int) -> list[float] | None:
        if not np.any(scores[start:end] > 0):
            return None
        out: list[float] = []
        for idx in range(start, end):
            s = float(scores[idx])
            if s > 0:
                out.extend((float(kp[idx, 0]), float(kp[idx, 1]), s))
            else:
                out.extend((0.0, 0.0, 0.0))
        return out

    frames = pose_data.get("frames") or []
    persons = frames[frame_idx] if frame_idx < len(frames) else []
    people = []
    for person in persons:
        kp, scores = _pack_dwpose_134(
            person,
            pose_data,
            include_body=True,
            include_hands=bool(include_hands),
            H=int(h),
            W=int(w),
        )
        people.append({
            "pose_keypoints_2d": _pack_slice(kp, scores, 0, 18),
            "face_keypoints_2d": None,
            "hand_left_keypoints_2d": _pack_slice(kp, scores, 113, 134) if include_hands else None,
            "hand_right_keypoints_2d": _pack_slice(kp, scores, 92, 113) if include_hands else None,
        })
    return {
        "people": people,
        "canvas_width": int(w),
        "canvas_height": int(h),
    }


@torch.no_grad()
@vision_tools.guard_active_tool
def run_sam3d_body(
    images,
    model_path: str | None = None,
    bboxes=None,
    run_hand_refinement: bool = True,
    apply_face_expression: bool = False,
    fov: float = 0.0,
    render_style: str = "mesh_default",
    composite_background: bool = False,
    batch_size: int = 64,
) -> tuple[list[Image.Image], dict[str, Any]]:
    """Run SAM3D Body prediction and render mesh, skeleton, silhouette, or normals."""
    import comfy.model_management
    from comfy_extras.sam3d_body.export.capsules import render_pose_data_capsules
    from comfy_extras.sam3d_body.export.openpose_2d import render_pose_data_openpose
    from comfy_extras.sam3d_body.rasterizer import render_pose_data_torch as render_pose_data
    from comfy_extras.sam3d_body.utils import (
        cam_int_from_fov,
        compute_canonical_colors,
        compute_hand_vert_mask,
        image_to_uint8,
        run_batched_frames,
    )
    from modules_forge import dynamic_vram, vision_tools

    resolved = vision_tools.resolve_tool_model("sam3d_body", model_path)
    img_tensor = vision_tools.coerce_image_tensor(images)
    b, h, w, _ = img_tensor.shape

    patcher = vision_tools.get_cached_tool_model("sam3d_body", resolved, load_sam3d_body)
    try:
        inner = patcher.model
        image_size = inner.image_size

        per_frame_bboxes = _per_frame_bboxes_from_detections(bboxes, b) if bboxes else None
        if per_frame_bboxes is None:
            full_frame = torch.tensor([[0.0, 0.0, float(w), float(h)]], dtype=torch.float32)
            per_frame_bboxes = [full_frame.clone() for _ in range(b)]

        inference_type = "full" if run_hand_refinement else "body"
        cam_int = cam_int_from_fov(int(h), int(w), float(fov))

        frames_rgb = [
            None if per_frame_bboxes[i].shape[0] == 0 else image_to_uint8(img_tensor[i])
            for i in range(b)
        ]
        frames_out = [[] for _ in range(b)]
        frames_by_count: dict[int, list[int]] = {}
        for idx, frame in enumerate(frames_rgb):
            cnt = int(per_frame_bboxes[idx].shape[0])
            if frame is not None and cnt > 0:
                frames_by_count.setdefault(cnt, []).append(idx)

        max_chunk_crops = max(
            (min(len(idxs), max(1, int(batch_size) // cnt)) * cnt for cnt, idxs in frames_by_count.items()),
            default=1,
        )
        mem_req = inner.memory_used_forward(max_chunk_crops, run_hand_refinement)
        comfy.model_management.load_models_gpu([patcher], memory_required=mem_req)

        for idxs in frames_by_count.values():
            grouped_out = run_batched_frames(
                inner,
                [frames_rgb[i] for i in idxs],
                [per_frame_bboxes[i] for i in idxs],
                None,
                image_size,
                inference_type,
                cam_int=cam_int,
                pbar=None,
                crops_per_chunk=int(batch_size),
            )
            for idx, out in zip(idxs, grouped_out):
                frames_out[idx] = out

        pose_data = {
            "frames": frames_out,
            "faces": inner.head_pose.faces_np(),
            "image_size": (int(h), int(w)),
            "canonical_colors": compute_canonical_colors(inner),
            "hand_vert_mask": compute_hand_vert_mask(inner),
        }
        if apply_face_expression:
            pose_data = _apply_face_expressions(patcher, pose_data, img_tensor)

        out_device = comfy.model_management.intermediate_device()
        out_dtype = comfy.model_management.intermediate_dtype()
        bg_t = img_tensor.to(device=out_device, dtype=torch.float32) if composite_background else None

        style = str(render_style or "mesh_default")
        if style == "silhouette":
            composite = "silhouette"
        elif bg_t is not None:
            composite = "over"
        else:
            composite = "mesh_only"

        render_cache: dict[str, Any] = {}
        rendered = []
        for f in range(b):
            bg_f = None if bg_t is None else bg_t[min(f, bg_t.shape[0] - 1)]
            if style == "openpose_2d":
                img = render_pose_data_openpose(
                    pose_data,
                    frame_idx=f,
                    W=w,
                    H=h,
                    background=bg_f,
                    composite=composite,
                    marker_radius_px=4,
                    stick_width_px=4,
                    limb_alpha=0.6,
                    include_hands=run_hand_refinement,
                    face_style="full" if apply_face_expression else "disabled",
                    hand_color_style="dwpose",
                    person_brightness_falloff=0.6,
                )
            elif style == "openpose_3d":
                img = render_pose_data_capsules(
                    pose_data,
                    frame_idx=f,
                    W=w,
                    H=h,
                    background=bg_f,
                    composite=composite,
                    radius_m=0.015,
                    include_hands=run_hand_refinement,
                    palette="openpose",
                    flat_shade=True,
                    person_brightness_falloff=0.6,
                )
            elif style == "scail":
                img = render_pose_data_capsules(
                    pose_data,
                    frame_idx=f,
                    W=w,
                    H=h,
                    background=bg_f,
                    composite=composite,
                    radius_m=0.030,
                    include_hands=False,
                    palette="scail",
                    person_brightness_falloff=0.6,
                )
                if run_hand_refinement or apply_face_expression:
                    img = render_pose_data_openpose(
                        pose_data,
                        frame_idx=f,
                        W=w,
                        H=h,
                        background=img,
                        composite="over",
                        include_body=False,
                        include_hands=run_hand_refinement,
                        face_style="full" if apply_face_expression else "disabled",
                        marker_radius_px=4,
                        stick_width_px=4,
                        face_marker_radius_px=1,
                        hand_color_style="dwpose",
                        person_brightness_falloff=0.6,
                    )
            else:
                shader_preset = _MESH_SHADERS.get(style, "default")
                if style not in _MESH_SHADERS and style != "silhouette":
                    raise ValueError(f"Unknown SAM3D render style: {style!r}")
                img = render_pose_data(
                    pose_data,
                    frame_idx=f,
                    W=w,
                    H=h,
                    background=bg_f,
                    composite=composite,
                    opacity=1.0,
                    shader_preset=shader_preset,
                    rainbow_tilt_x_deg=0.0,
                    rainbow_tilt_z_deg=-35.0,
                    person_brightness_falloff=0.6,
                    cache=render_cache,
                )
            rendered.append(img.to(device=out_device, dtype=out_dtype))

        out_tensor = torch.stack(rendered, dim=0)
        pil_list = vision_tools.tensor_to_pil_list(out_tensor)
        counts = [len(f) for f in pose_data["frames"]]
        info = {
            "model": os.path.basename(resolved),
            "render_style": style,
            "persons_per_frame": counts,
            "total_persons": sum(counts),
        }
        if style == "openpose_2d":
            info["openpose_json"] = [
                _pose_data_to_openpose_json(pose_data, f, w, h, include_hands=run_hand_refinement)
                for f in range(b)
            ]
        return pil_list, info
    finally:
        dynamic_vram.after_stage()
