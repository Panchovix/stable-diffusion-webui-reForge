"""Extras postprocessing scripts for Phase 5A vision, depth, detection, segmentation, and SAM3D Body."""

from __future__ import annotations

import json

import gradio as gr

from modules import scripts_postprocessing
from modules.ui_components import FormRow, InputAccordion


def _model_choices(*tools: str) -> list[str]:
    from modules_forge import vision_tools

    seen: dict[str, None] = {"Automatic": None}
    for tool in tools:
        try:
            for name, _ in vision_tools.list_tool_models(tool):
                seen.setdefault(name, None)
        except Exception:
            pass
    return list(seen.keys())


class ScriptPostprocessingBackgroundRemoval(scripts_postprocessing.ScriptPostprocessing):
    name = "Background Removal (BiRefNet)"
    order = 1050

    def ui(self):
        choices = _model_choices("birefnet")
        with InputAccordion(False, label=self.name, elem_id=self.elem_id("enabled")) as enable:
            with FormRow():
                model_name = gr.Dropdown(
                    label="BiRefNet Model",
                    choices=choices,
                    value="Automatic",
                    allow_custom_value=True,
                    elem_id=self.elem_id("model"),
                )
                output_mode = gr.Dropdown(
                    label="BiRefNet Output mode",
                    choices=["rgba", "mask"],
                    value="rgba",
                    elem_id=self.elem_id("output_mode"),
                )
                also_save_mask = gr.Checkbox(
                    label="Also output mask copy",
                    value=False,
                    elem_id=self.elem_id("also_save_mask"),
                )
        return {
            "enable": enable,
            "model_name": model_name,
            "output_mode": output_mode,
            "also_save_mask": also_save_mask,
        }

    def process(self, pp: scripts_postprocessing.PostprocessedImage, enable=False, model_name="Automatic", output_mode="rgba", also_save_mask=False):
        if not enable:
            return
        from modules_forge import vision_tools

        primary, mask_pils, info = vision_tools.run_birefnet(
            [pp.image],
            model_path=None if model_name == "Automatic" else model_name,
            output_mode=output_mode,
        )
        pp.image = primary[0]
        if output_mode == "rgba" and also_save_mask and mask_pils:
            pp.extra_images.append(pp.create_copy(mask_pils[0], nametags=["mask"], disable_processing=True))
        pp.info["BiRefNet model"] = info["model"]
        pp.info["BiRefNet mode"] = info["output_mode"]


class ScriptPostprocessingDetection(scripts_postprocessing.ScriptPostprocessing):
    name = "Object Detection (RT-DETR)"
    order = 1060

    def ui(self):
        choices = _model_choices("rtdetr")
        with InputAccordion(False, label=self.name, elem_id=self.elem_id("enabled")) as enable:
            with FormRow():
                model_name = gr.Dropdown(
                    label="RT-DETR Model",
                    choices=choices,
                    value="Automatic",
                    allow_custom_value=True,
                    elem_id=self.elem_id("model"),
                )
                class_name = gr.Textbox(
                    label="Class filter",
                    value="all",
                    elem_id=self.elem_id("class_name"),
                )
            with FormRow():
                threshold = gr.Slider(
                    minimum=0.05, maximum=0.95, step=0.01, value=0.5, label="Confidence threshold",
                    elem_id=self.elem_id("threshold"),
                )
                max_detections = gr.Slider(
                    minimum=1, maximum=100, step=1, value=20, label="Max detections",
                    elem_id=self.elem_id("max_detections"),
                )
                draw_boxes = gr.Checkbox(
                    label="Draw boxes on image", value=True, elem_id=self.elem_id("draw_boxes"),
                )
        return {
            "enable": enable,
            "model_name": model_name,
            "threshold": threshold,
            "class_name": class_name,
            "max_detections": max_detections,
            "draw_boxes": draw_boxes,
        }

    def process(self, pp: scripts_postprocessing.PostprocessedImage, enable=False, model_name="Automatic", threshold=0.5, class_name="all", max_detections=20, draw_boxes=True):
        if not enable:
            return
        from modules_forge import vision_tools

        pils, bboxes_per_frame, info = vision_tools.run_rtdetr(
            [pp.image],
            model_path=None if model_name == "Automatic" else model_name,
            threshold=float(threshold),
            class_name=(class_name or "all").strip(),
            max_detections=int(max_detections),
            draw=bool(draw_boxes),
        )
        pp.shared.rtdetr_bboxes = bboxes_per_frame[0]
        if draw_boxes:
            pp.image = pils[0]
        pp.info["RT-DETR model"] = info["model"]
        pp.info["RT-DETR detections"] = info["total_detections"]


class ScriptPostprocessingDepthGeometry(scripts_postprocessing.ScriptPostprocessing):
    name = "Depth & Geometry (DA3 / MoGe2 / Lotus)"
    order = 1070

    def ui(self):
        choices = _model_choices("depth_anything_3", "moge", "lotus")
        with InputAccordion(False, label=self.name, elem_id=self.elem_id("enabled")) as enable:
            with FormRow():
                backend = gr.Dropdown(
                    label="Backend",
                    choices=["Depth Anything 3", "MoGe 2", "Lotus"],
                    value="Depth Anything 3",
                    elem_id=self.elem_id("backend"),
                )
                model_name = gr.Dropdown(
                    label="Depth & Geometry Model",
                    choices=choices,
                    value="Automatic",
                    allow_custom_value=True,
                    elem_id=self.elem_id("model"),
                )
                output = gr.Dropdown(
                    label="Output",
                    choices=["depth", "depth_colored", "normal_directx", "normal_opengl", "sky_mask", "confidence", "mask"],
                    value="depth",
                    elem_id=self.elem_id("output"),
                )
            with FormRow():
                resolution = gr.Slider(
                    minimum=140, maximum=2048, step=14, value=504, label="Resolution (DA3 / Lotus)",
                    elem_id=self.elem_id("resolution"),
                )
                resolution_level = gr.Slider(
                    minimum=0, maximum=9, step=1, value=9, label="Resolution level (MoGe 2)",
                    elem_id=self.elem_id("resolution_level"),
                )
                apply_sky_clip = gr.Checkbox(
                    label="Apply sky clip (DA3)", value=False, elem_id=self.elem_id("apply_sky_clip"),
                )
        return {
            "enable": enable,
            "backend": backend,
            "model_name": model_name,
            "output": output,
            "resolution": resolution,
            "resolution_level": resolution_level,
            "apply_sky_clip": apply_sky_clip,
        }

    def process(self, pp: scripts_postprocessing.PostprocessedImage, enable=False, backend="Depth Anything 3", model_name="Automatic", output="depth", resolution=504, resolution_level=9, apply_sky_clip=False):
        if not enable:
            return
        from modules_forge import vision_tools

        req_model = None if model_name == "Automatic" else model_name
        if backend == "MoGe 2":
            moge_out = output if output in ("depth", "depth_colored", "normal_directx", "normal_opengl", "mask") else "depth"
            pils, info = vision_tools.run_moge(
                [pp.image],
                model_path=req_model,
                resolution_level=int(resolution_level),
                output=moge_out,
            )
        elif backend == "Lotus":
            pils, info = vision_tools.run_lotus(
                [pp.image],
                model_path=req_model,
                resolution=int(resolution),
            )
        else:
            da3_out = output if output in ("depth", "depth_colored", "sky_mask", "confidence") else "depth"
            pils, info = vision_tools.run_depth_anything_3(
                [pp.image],
                model_path=req_model,
                resolution=int(resolution),
                output=da3_out,
                apply_sky_clip=bool(apply_sky_clip),
            )
        pp.image = pils[0]
        pp.info["DepthGeometry"] = f"{backend}:{info['model']}"


class ScriptPostprocessingSAM3(scripts_postprocessing.ScriptPostprocessing):
    name = "Segmentation (SAM 3)"
    order = 1080

    def ui(self):
        choices = _model_choices("sam3")
        with InputAccordion(False, label=self.name, elem_id=self.elem_id("enabled")) as enable:
            with FormRow():
                model_name = gr.Dropdown(
                    label="SAM 3 Model",
                    choices=choices,
                    value="Automatic",
                    allow_custom_value=True,
                    elem_id=self.elem_id("model"),
                )
                prompt = gr.Textbox(
                    label="Text prompt",
                    value="",
                    placeholder="e.g. person, car, dog",
                    elem_id=self.elem_id("prompt"),
                )
                output_mode = gr.Dropdown(
                    label="SAM 3 Output mode",
                    choices=["cutout", "mask", "overlay", "individual_masks"],
                    value="cutout",
                    elem_id=self.elem_id("output_mode"),
                )
            with FormRow():
                threshold = gr.Slider(
                    minimum=0.05, maximum=0.95, step=0.01, value=0.5, label="Threshold",
                    elem_id=self.elem_id("threshold"),
                )
                refine_iterations = gr.Slider(
                    minimum=0, maximum=5, step=1, value=2, label="Refine iterations",
                    elem_id=self.elem_id("refine_iterations"),
                )
                use_rtdetr_bboxes = gr.Checkbox(
                    label="Use RT-DETR detections if available", value=True,
                    elem_id=self.elem_id("use_rtdetr_bboxes"),
                )
            with FormRow():
                positive_coords = gr.Textbox(
                    label='Positive coords JSON (optional, e.g. [{"x": 100, "y": 100}])',
                    value="",
                    elem_id=self.elem_id("positive_coords"),
                )
                negative_coords = gr.Textbox(
                    label="Negative coords JSON (optional)",
                    value="",
                    elem_id=self.elem_id("negative_coords"),
                )
        return {
            "enable": enable,
            "model_name": model_name,
            "prompt": prompt,
            "output_mode": output_mode,
            "threshold": threshold,
            "refine_iterations": refine_iterations,
            "use_rtdetr_bboxes": use_rtdetr_bboxes,
            "positive_coords": positive_coords,
            "negative_coords": negative_coords,
        }

    def process(self, pp: scripts_postprocessing.PostprocessedImage, enable=False, model_name="Automatic", prompt="", output_mode="cutout", threshold=0.5, refine_iterations=2, use_rtdetr_bboxes=True, positive_coords="", negative_coords=""):
        if not enable:
            return
        from modules_forge import vision_tools

        bboxes = getattr(pp.shared, "rtdetr_bboxes", None) if use_rtdetr_bboxes else None
        primary, extra_pils, _, info = vision_tools.run_sam3_detect(
            [pp.image],
            model_path=None if model_name == "Automatic" else model_name,
            prompt=prompt or "",
            bboxes=bboxes,
            positive_coords=positive_coords or None,
            negative_coords=negative_coords or None,
            threshold=float(threshold),
            refine_iterations=int(refine_iterations),
            individual_masks=(output_mode == "individual_masks"),
            output_mode=output_mode,
        )
        pp.image = primary[0]
        for extra_img in extra_pils:
            pp.extra_images.append(pp.create_copy(extra_img, nametags=["sam3-extra"], disable_processing=True))
        pp.info["SAM3 model"] = info["model"]
        pp.info["SAM3 objects"] = json.dumps(info["objects_per_frame"])


class ScriptPostprocessingSAM3DBody(scripts_postprocessing.ScriptPostprocessing):
    name = "Human Mesh & Pose (SAM3D Body)"
    order = 1090

    def ui(self):
        choices = _model_choices("sam3d_body")
        with InputAccordion(False, label=self.name, elem_id=self.elem_id("enabled")) as enable:
            with FormRow():
                model_name = gr.Dropdown(
                    label="SAM3D Body Model",
                    choices=choices,
                    value="Automatic",
                    allow_custom_value=True,
                    elem_id=self.elem_id("model"),
                )
                render_style = gr.Dropdown(
                    label="Render style",
                    choices=["mesh_default", "mesh_normals", "mesh_rainbow", "mesh_depth", "silhouette", "openpose_2d", "openpose_3d", "scail"],
                    value="mesh_default",
                    elem_id=self.elem_id("render_style"),
                )
                fov = gr.Slider(
                    minimum=0, maximum=120, step=1, value=0, label="Camera FOV deg (0=auto)",
                    elem_id=self.elem_id("fov"),
                )
            with FormRow():
                use_rtdetr_bboxes = gr.Checkbox(
                    label="Use RT-DETR person detections if available", value=True,
                    elem_id=self.elem_id("use_rtdetr_bboxes"),
                )
                run_hand_refinement = gr.Checkbox(
                    label="Hand refinement", value=True, elem_id=self.elem_id("run_hand_refinement"),
                )
                apply_face_expression = gr.Checkbox(
                    label="Apply face expression", value=False, elem_id=self.elem_id("apply_face_expression"),
                )
                composite_background = gr.Checkbox(
                    label="Composite over input", value=False, elem_id=self.elem_id("composite_background"),
                )
        return {
            "enable": enable,
            "model_name": model_name,
            "render_style": render_style,
            "fov": fov,
            "use_rtdetr_bboxes": use_rtdetr_bboxes,
            "run_hand_refinement": run_hand_refinement,
            "apply_face_expression": apply_face_expression,
            "composite_background": composite_background,
        }

    def process(self, pp: scripts_postprocessing.PostprocessedImage, enable=False, model_name="Automatic", render_style="mesh_default", fov=0, use_rtdetr_bboxes=True, run_hand_refinement=True, apply_face_expression=False, composite_background=False):
        if not enable:
            return
        from modules_forge import sam3d_body_tools

        raw_bboxes = getattr(pp.shared, "rtdetr_bboxes", None) if use_rtdetr_bboxes else None
        bboxes = None
        if raw_bboxes:
            person_boxes = [b for b in raw_bboxes if b.get("label") == "person"]
            bboxes = person_boxes if person_boxes else raw_bboxes

        pils, info = sam3d_body_tools.run_sam3d_body(
            [pp.image],
            model_path=None if model_name == "Automatic" else model_name,
            bboxes=bboxes,
            run_hand_refinement=bool(run_hand_refinement),
            apply_face_expression=bool(apply_face_expression),
            fov=float(fov),
            render_style=render_style,
            composite_background=bool(composite_background),
        )
        pp.image = pils[0]
        pp.info["SAM3DBody model"] = info["model"]
        pp.info["SAM3DBody persons"] = info["total_persons"]
