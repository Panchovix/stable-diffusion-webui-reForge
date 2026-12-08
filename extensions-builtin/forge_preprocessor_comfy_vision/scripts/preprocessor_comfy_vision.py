"""ControlNet preprocessors backed by Phase 5A ComfyUI vision engines."""

from __future__ import annotations

import numpy as np
from PIL import Image

from modules_forge.shared import add_supported_preprocessor
from modules_forge.supported_preprocessor import Preprocessor, PreprocessorParameter


def _pil_to_hwc_uint8(pil_img: Image.Image, target_shape: tuple[int, ...]) -> np.ndarray:
    h, w = int(target_shape[0]), int(target_shape[1])
    rgb = pil_img.convert("RGB")
    if rgb.size != (w, h):
        rgb = rgb.resize((w, h), Image.Resampling.BILINEAR)
    return np.asarray(rgb, dtype=np.uint8)


class _VisionPreprocessor(Preprocessor):
    def __init__(self, name: str, tags: list[str], filters: list[str]):
        super().__init__()
        self.name = name
        self.tags = tags
        self.model_filename_filters = filters
        self.slider_1 = PreprocessorParameter(visible=False)
        self.slider_2 = PreprocessorParameter(visible=False)
        self.slider_3 = PreprocessorParameter(visible=False)
        self.show_control_mode = True
        self.do_not_need_model = False
        self.sorting_priority = 110


class PreprocessorDepthAnything3(_VisionPreprocessor):
    def __init__(self):
        super().__init__("depth_anything_3", ["Depth"], ["depth"])
        self.slider_resolution = PreprocessorParameter(
            label="Resolution", minimum=140, maximum=2520, value=504, step=14, visible=True
        )
        self.slider_1 = PreprocessorParameter(
            label="Sky clip (0=off, 1=on)", minimum=0, maximum=1, value=0, step=1, visible=True
        )

    def __call__(self, input_image, resolution, slider_1=None, slider_2=None, slider_3=None, **kwargs):
        from modules_forge import vision_tools

        res = int(resolution or 504)
        sky_clip = bool(slider_1 is not None and float(slider_1) >= 0.5)
        pils, _ = vision_tools.run_depth_anything_3(
            [input_image],
            resolution=res,
            output="depth",
            apply_sky_clip=sky_clip,
        )
        return _pil_to_hwc_uint8(pils[0], input_image.shape)


class PreprocessorDepthMoGe2(_VisionPreprocessor):
    def __init__(self):
        super().__init__("depth_moge2", ["Depth"], ["depth"])
        self.slider_resolution = PreprocessorParameter(visible=False)
        self.slider_1 = PreprocessorParameter(
            label="Resolution level", minimum=0, maximum=9, value=9, step=1, visible=True
        )
        self.slider_2 = PreprocessorParameter(
            label="FOV X deg (0=auto)", minimum=0, maximum=150, value=0, step=1, visible=True
        )

    def __call__(self, input_image, resolution, slider_1=None, slider_2=None, slider_3=None, **kwargs):
        from modules_forge import vision_tools

        res_level = 9 if slider_1 is None else int(slider_1)
        fov = 0.0 if slider_2 is None else float(slider_2)
        pils, _ = vision_tools.run_moge(
            [input_image],
            resolution_level=res_level,
            fov_x_degrees=fov,
            output="depth",
        )
        return _pil_to_hwc_uint8(pils[0], input_image.shape)


class PreprocessorNormalMoGe2(_VisionPreprocessor):
    def __init__(self):
        super().__init__("normal_moge2", ["NormalMap"], ["normal"])
        self.slider_resolution = PreprocessorParameter(visible=False)
        self.slider_1 = PreprocessorParameter(
            label="Resolution level", minimum=0, maximum=9, value=9, step=1, visible=True
        )
        self.slider_2 = PreprocessorParameter(
            label="Convention (0=DirectX, 1=OpenGL)", minimum=0, maximum=1, value=0, step=1, visible=True
        )

    def __call__(self, input_image, resolution, slider_1=None, slider_2=None, slider_3=None, **kwargs):
        from modules_forge import vision_tools

        res_level = 9 if slider_1 is None else int(slider_1)
        opengl = bool(slider_2 is not None and float(slider_2) >= 0.5)
        pils, _ = vision_tools.run_moge(
            [input_image],
            resolution_level=res_level,
            output="normal_opengl" if opengl else "normal_directx",
        )
        return _pil_to_hwc_uint8(pils[0], input_image.shape)


class PreprocessorDepthLotus(_VisionPreprocessor):
    def __init__(self):
        super().__init__("depth_lotus", ["Depth"], ["depth"])
        self.slider_resolution = PreprocessorParameter(
            label="Resolution", minimum=128, maximum=2048, value=768, step=64, visible=True
        )

    def __call__(self, input_image, resolution, slider_1=None, slider_2=None, slider_3=None, **kwargs):
        from modules_forge import vision_tools

        pils, _ = vision_tools.run_lotus([input_image], resolution=int(resolution or 768))
        return _pil_to_hwc_uint8(pils[0], input_image.shape)


class PreprocessorOpenPoseSAM3DBody(_VisionPreprocessor):
    def __init__(self):
        super().__init__("openpose_sam3d_body", ["OpenPose"], ["openpose"])
        self.slider_resolution = PreprocessorParameter(visible=False)
        self.slider_1 = PreprocessorParameter(
            label="Hand refinement (0=off, 1=on)", minimum=0, maximum=1, value=1, step=1, visible=True
        )
        self.slider_2 = PreprocessorParameter(
            label="Face expression (0=off, 1=on)", minimum=0, maximum=1, value=0, step=1, visible=True
        )

    def __call__(self, input_image, resolution, slider_1=None, slider_2=None, slider_3=None, **kwargs):
        from modules_forge import sam3d_body_tools

        hands = True if slider_1 is None else float(slider_1) >= 0.5
        face = bool(slider_2 is not None and float(slider_2) >= 0.5)
        pils, info = sam3d_body_tools.run_sam3d_body(
            [input_image],
            run_hand_refinement=hands,
            apply_face_expression=face,
            render_style="openpose_2d",
        )
        json_cb = kwargs.get("json_pose_callback")
        if callable(json_cb):
            poses = info.get("openpose_json") or [{"people": []}]
            json_cb(poses[0])
        return _pil_to_hwc_uint8(pils[0], input_image.shape)


class PreprocessorNormalSAM3DBody(_VisionPreprocessor):
    def __init__(self):
        super().__init__("normal_sam3d_body", ["NormalMap"], ["normal"])
        self.slider_resolution = PreprocessorParameter(visible=False)
        self.slider_1 = PreprocessorParameter(
            label="Hand refinement (0=off, 1=on)", minimum=0, maximum=1, value=1, step=1, visible=True
        )

    def __call__(self, input_image, resolution, slider_1=None, slider_2=None, slider_3=None, **kwargs):
        from modules_forge import sam3d_body_tools

        hands = True if slider_1 is None else float(slider_1) >= 0.5
        pils, _ = sam3d_body_tools.run_sam3d_body(
            [input_image],
            run_hand_refinement=hands,
            render_style="mesh_normals",
        )
        return _pil_to_hwc_uint8(pils[0], input_image.shape)


class PreprocessorDepthSAM3DBody(_VisionPreprocessor):
    def __init__(self):
        super().__init__("depth_sam3d_body", ["Depth"], ["depth"])
        self.slider_resolution = PreprocessorParameter(visible=False)
        self.slider_1 = PreprocessorParameter(
            label="Hand refinement (0=off, 1=on)", minimum=0, maximum=1, value=1, step=1, visible=True
        )

    def __call__(self, input_image, resolution, slider_1=None, slider_2=None, slider_3=None, **kwargs):
        from modules_forge import sam3d_body_tools

        hands = True if slider_1 is None else float(slider_1) >= 0.5
        pils, _ = sam3d_body_tools.run_sam3d_body(
            [input_image],
            run_hand_refinement=hands,
            render_style="mesh_depth",
        )
        return _pil_to_hwc_uint8(pils[0], input_image.shape)


for _cls in (
    PreprocessorDepthAnything3,
    PreprocessorDepthMoGe2,
    PreprocessorNormalMoGe2,
    PreprocessorDepthLotus,
    PreprocessorOpenPoseSAM3DBody,
    PreprocessorNormalSAM3DBody,
    PreprocessorDepthSAM3DBody,
):
    add_supported_preprocessor(_cls())
