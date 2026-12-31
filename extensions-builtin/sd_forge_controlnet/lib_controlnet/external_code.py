import copy
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Union, Dict, TypedDict, Any
import numpy as np
from PIL import Image
from modules import shared
from lib_controlnet.logging import logger
from lib_controlnet.enums import InputMode, HiResFixOption
from modules.api import api

from lib_controlnet.enums import (
    InputMode,
    HiResFixOption,
    ControlNetUnionControlType,
)


def get_api_version() -> int:
    return 2


class ControlMode(Enum):
    """
    The improved guess mode.
    """

    BALANCED = "Balanced"
    PROMPT = "Prefer Prompt"
    CONTROL = "Prefer ControlNet"


class BatchOption(Enum):
    DEFAULT = "All ControlNet units for all images in a batch"
    SEPARATE = "Each ControlNet unit for each image in a batch"


class ResizeMode(Enum):
    """
    Resize modes for ControlNet input images.
    """

    RESIZE = "Just Resize"
    INNER_FIT = "Crop and Resize"
    OUTER_FIT = "Resize and Fill"

    def int_value(self):
        if self == ResizeMode.RESIZE:
            return 0
        elif self == ResizeMode.INNER_FIT:
            return 1
        elif self == ResizeMode.OUTER_FIT:
            return 2
        assert False, "NOTREACHED"


resize_mode_aliases = {
    'Inner Fit (Scale to Fit)': 'Crop and Resize',
    'Outer Fit (Shrink to Fit)': 'Resize and Fill',
    'Scale to Fit (Inner Fit)': 'Crop and Resize',
    'Envelope (Outer Fit)': 'Resize and Fill',
}

ipa_block_weight_presets = {
    "Default"               : "1, 1, 1, 1, 1.0, 1, 1, 1, 1, 1, 1",
    "Style"                 : "0, 0, 1, 0, 0.0, 0, 1, 0, 0, 0, 0",
    "Style (Strong)"        : "1, 1, 1, 0, 0.0, 0, 1, 1, 1, 1, 1",
    "Composition"           : "0, 0, 0, 0, 0.0, 1, 0, 0, 0, 0, 0", 
    "Composition (Strong)"  : "0, 0, 0, 1, 0.0, 1, 0, 0, 0, 0, 0", 
    "Style+Composition"     : "0, 0, 1, 1, 0.0, 1, 1, 0, 0, 0, 0", 
    "Custom"                : "",
}


def resize_mode_from_value(value: Union[str, int, ResizeMode]) -> ResizeMode:
    if isinstance(value, str):
        if value.startswith("ResizeMode."):
            _, field = value.split(".")
            return getattr(ResizeMode, field)
        return ResizeMode(resize_mode_aliases.get(value, value))
    elif isinstance(value, int):
        assert value >= 0
        if value == 3:  # 'Just Resize (Latent upscale)'
            return ResizeMode.RESIZE
        try:
            return list(ResizeMode)[value]
        except IndexError:
            print(f'Unrecognized ResizeMode int value {value}. Fall back to RESIZE.')
            return ResizeMode.RESIZE
    elif isinstance(value, ResizeMode):
        return value
    else:
        raise TypeError(f"ResizeMode value must be str, int, or ResizeMode, not {type(value)}")


control_mode_aliases = {
    "My prompt is more important": ControlMode.PROMPT.value,
    "ControlNet is more important": ControlMode.CONTROL.value,
}


def control_mode_from_value(value: Union[str, int, ControlMode]) -> ControlMode:
    if isinstance(value, str):
        if value.startswith("ControlMode."):
            member = ControlMode.__members__.get(value.split(".", 1)[1])
            if member is not None:
                return member
        try:
            normalized = control_mode_aliases.get(value, value)
            return ControlMode(normalized)
        except ValueError:
            print(f'Unrecognized ControlMode string value "{value}". Fall back to BALANCED.')
            return ControlMode.BALANCED
    elif isinstance(value, int):
        try:
            return [e for e in ControlMode][value]
        except IndexError:
            print(f'Unrecognized ControlMode int value {value}. Fall back to BALANCED.')
            return ControlMode.BALANCED
    elif isinstance(value, ControlMode):
        return value
    else:
        raise TypeError(f"ControlMode value must be str, int, or ControlMode, not {type(value)}")


def union_control_type_from_value(value: Union[str, ControlNetUnionControlType]) -> ControlNetUnionControlType:
    if isinstance(value, ControlNetUnionControlType):
        return value
    if isinstance(value, str):
        if value.startswith("ControlNetUnionControlType."):
            member = ControlNetUnionControlType.__members__.get(value.split(".", 1)[1])
            if member is not None:
                return member
        try:
            return ControlNetUnionControlType(value)
        except ValueError:
            raise ValueError(f'union_control_type must be one of {", ".join(e.value for e in ControlNetUnionControlType)}, not "{value}"') from None
    raise TypeError(f"ControlNetUnionControlType value must be str or ControlNetUnionControlType, not {type(value)}")


def visualize_inpaint_mask(img):
    if img.ndim == 3 and img.shape[2] == 4:
        result = img.copy()
        mask = result[:, :, 3]
        mask = 255 - mask // 2
        result[:, :, 3] = mask
        return np.ascontiguousarray(result.copy())
    return img


def pixel_perfect_resolution(
        image: np.ndarray,
        target_H: int,
        target_W: int,
        resize_mode: ResizeMode,
) -> int:
    """
    Calculate the estimated resolution for resizing an image while preserving aspect ratio.

    The function first calculates scaling factors for height and width of the image based on the target
    height and width. Then, based on the chosen resize mode, it either takes the smaller or the larger
    scaling factor to estimate the new resolution.

    If the resize mode is OUTER_FIT, the function uses the smaller scaling factor, ensuring the whole image
    fits within the target dimensions, potentially leaving some empty space.

    If the resize mode is not OUTER_FIT, the function uses the larger scaling factor, ensuring the target
    dimensions are fully filled, potentially cropping the image.

    After calculating the estimated resolution, the function prints some debugging information.

    Args:
        image (np.ndarray): A 3D numpy array representing an image. The dimensions represent [height, width, channels].
        target_H (int): The target height for the image.
        target_W (int): The target width for the image.
        resize_mode (ResizeMode): The mode for resizing.

    Returns:
        int: The estimated resolution after resizing.
    """
    raw_H, raw_W, _ = image.shape

    k0 = float(target_H) / float(raw_H)
    k1 = float(target_W) / float(raw_W)

    if resize_mode == ResizeMode.OUTER_FIT:
        estimation = min(k0, k1) * float(min(raw_H, raw_W))
    else:
        estimation = max(k0, k1) * float(min(raw_H, raw_W))

    logger.debug(f"Pixel Perfect Computation:")
    logger.debug(f"resize_mode = {resize_mode}")
    logger.debug(f"raw_H = {raw_H}")
    logger.debug(f"raw_W = {raw_W}")
    logger.debug(f"target_H = {target_H}")
    logger.debug(f"target_W = {target_W}")
    logger.debug(f"estimation = {estimation}")

    # Outer Fit may shrink the short side below half a pixel. Keep the
    # computed size instead of triggering the manual resolution fallback.
    return max(1, int(np.round(estimation)))


class GradioImageMaskPair(TypedDict):
    """Represents the dict object from Gradio's image component if `tool="sketch"`
    is specified.
    {
        "image": np.ndarray,
        "mask": np.ndarray,
    }
    """
    image: np.ndarray
    mask: np.ndarray


@dataclass
class ControlNetUnit:
    """Represents an entire ControlNet processing unit.

    To add a new field to this class
    ## If the new field can be specified on UI, you need to
    - Add a new field of the same name in constructor of `ControlNetUiGroup`
    - Initialize the new `ControlNetUiGroup` field in `ControlNetUiGroup.render`
      as a Gradio `Component`.
    - Add the new `ControlNetUiGroup` field to `unit_args` in
      `ControlNetUiGroup.render`. The order of parameters matters.

    ## If the new field needs to appear in infotext, you need to
    - Add a new item in `ControlNetUnit.infotext_fields`.
    API-only fields cannot appear in infotext.
    """
    # Following fields should only be used in the UI.
    # ====== Start of UI only fields ======
    # Specifies the input mode for the unit, defaulting to a simple mode.
    input_mode: InputMode = InputMode.SIMPLE
    # Determines whether to use the preview image as input; defaults to False.
    use_preview_as_input: bool = False
    # Directory path for batch processing of images.
    batch_image_dir: str = ''
    # Directory path for batch processing of masks.
    batch_mask_dir: str = ''
    # Optional list of gallery images for batch input; defaults to None.
    batch_input_gallery: Optional[List[str]] = None
    # Optional list of gallery masks for batch processing; defaults to None.
    batch_mask_gallery: Optional[List[str]] = None
    # Optional list of gallery images for multi-inputs; defaults to None.
    multi_inputs_gallery: Optional[List[str]] = None
    # Holds the preview image as a NumPy array; defaults to None.
    generated_image: Optional[np.ndarray] = None
    # ====== End of UI only fields ======

    # Following fields are used in both the API and the UI.
    # Holds the mask image; defaults to None.
    mask_image: Optional[GradioImageMaskPair] = None
    # Specifies how this unit should be applied in each pass of high-resolution fix.
    # Ignored if high-resolution fix is not enabled.
    hr_option: HiResFixOption = HiResFixOption.BOTH
    # Indicates whether the unit is enabled; defaults to True.
    enabled: bool = True
    # Name of the module being used; defaults to "None".
    module: str = "None"
    # Name of the model being used; defaults to "None".
    model: str = "None"
    # Weight of the unit in the overall processing; defaults to 1.0.
    weight: float = 1.0
    # Optional image for input; defaults to None.
    image: Optional[GradioImageMaskPair] = None
    # Specifies the mode of image resizing; defaults to inner fit.
    resize_mode: ResizeMode = ResizeMode.INNER_FIT
    # Resolution for processing by the unit; defaults to -1 (unspecified).
    processor_res: int = -1
    # Threshold A for processing; defaults to -1 (unspecified).
    threshold_a: float = -1
    # Threshold B for processing; defaults to -1 (unspecified).
    threshold_b: float = -1
    # Start value for guidance; defaults to 0.0.
    guidance_start: float = 0.0
    # End value for guidance; defaults to 1.0.
    guidance_end: float = 1.0
    # Enables pixel-perfect processing; defaults to False.
    pixel_perfect: bool = False
    # Control mode for the unit; defaults to balanced.
    control_mode: ControlMode = ControlMode.BALANCED
    # Weight for each layer of ControlNet params.
    # For ControlNet:
    # - SD1.5: 13 weights (4 encoder block * 3 + 1 middle block)
    # - SDXL: 10 weights (3 encoder block * 3 + 1 middle block)
    # For T2IAdapter
    # - SD1.5: 5 weights (4 encoder block + 1 middle block)
    # - SDXL: 4 weights (3 encoder block + 1 middle block)
    # For IPAdapter
    # - SD15: 16 (6 input blocks + 9 output blocks + 1 middle block)
    # - SDXL: 11 weights (4 input blocks + 6 output blocks + 1 middle block)
    # Note1: Setting advanced weighting will disable `soft_injection`, i.e.
    # It is recommended to set ControlMode = BALANCED when using `advanced_weighting`.
    # Note2: The field `weight` is still used in some places, e.g. reference_only,
    # even advanced_weighting is set.
    advanced_weighting: Optional[List[float]] = None
    ipa_block_weight: Optional[str] = None
    # Control type of a union ControlNet (xinsir union and promax); Unknown leaves it automatic.
    union_control_type: ControlNetUnionControlType = ControlNetUnionControlType.UNKNOWN

    # Following fields should only be used in the API.
    # ====== Start of API only fields ======
    # Whether to save the detected map for this unit; defaults to True.
    save_detected_map: bool = True
    # ====== End of API only fields ======

    @staticmethod
    def infotext_fields():
        """Fields that should be included in infotext.
        You should define a Gradio element with exact same name in ControlNetUiGroup
        as well, so that infotext can wire the value to correct field when pasting
        infotext.
        """
        return (
            "module",
            "model",
            "weight",
            "resize_mode",
            "processor_res",
            "threshold_a",
            "threshold_b",
            "guidance_start",
            "guidance_end",
            "pixel_perfect",
            "control_mode",
            "hr_option",
            "union_control_type",
        )

    @staticmethod
    def from_dict(d: Dict) -> "ControlNetUnit":
        """Create ControlNetUnit from dict. This is primarily used to convert
        API json dict to ControlNetUnit."""
        data = dict(d)
        # Older infotexts can contain the literal "Processor Res: None".
        # Leave the default sentinel in place before hydrating a numeric slider.
        if data.get("processor_res") in (None, "None"):
            data.pop("processor_res", None)
        if data.get("image") is None and data.get("input_image") is not None:
            data["image"] = data["input_image"]
        if data.get("mask_image") is None and data.get("mask") is not None:
            data["mask_image"] = data["mask"]
        unit = ControlNetUnit(
            **{k: v for k, v in data.items() if k in vars(ControlNetUnit)}
        )
        _decode_base64_fields(unit)
        # Convert strings to enums.
        unit.input_mode = InputMode(unit.input_mode)
        unit.hr_option = HiResFixOption.from_value(unit.hr_option)
        unit.resize_mode = resize_mode_from_value(unit.resize_mode)
        unit.control_mode = control_mode_from_value(unit.control_mode)
        unit.union_control_type = union_control_type_from_value(unit.union_control_type)
        return unit


# Backward Compatible
UiControlNetUnit = ControlNetUnit


def _decode_unit_image_value(val):
    if isinstance(val, str):
        return np.array(api.decode_base64_to_image(val)).astype('uint8')
    if isinstance(val, Image.Image):
        return np.array(val).astype('uint8')
    if isinstance(val, np.ndarray):
        return val.astype('uint8', copy=False) if val.dtype != np.uint8 else val
    return val


def _decode_base64_fields(unit: ControlNetUnit) -> None:
    if isinstance(unit.image, str):
        img = _decode_unit_image_value(unit.image)
        unit.image = {
            "image": img,
            "mask": np.zeros_like(img),
        }
    elif isinstance(unit.image, dict):
        raw_img = _decode_unit_image_value(unit.image.get("image"))
        raw_mask = _decode_unit_image_value(unit.image.get("mask"))
        if raw_img is None and raw_mask is None:
            unit.image = None
        else:
            if raw_img is None:
                raw_img = np.zeros_like(raw_mask)
            if raw_mask is None:
                raw_mask = np.zeros_like(raw_img)
            unit.image = {
                "image": raw_img,
                "mask": raw_mask,
            }
    if isinstance(unit.mask_image, str):
        mask = _decode_unit_image_value(unit.mask_image)
        if unit.image is not None:
            # Attach mask on image if ControlNet has input image.
            assert isinstance(unit.image, dict)
            unit.image["mask"] = mask
            unit.mask_image = None
        else:
            # Otherwise, wire to standalone mask.
            # This happens in img2img when using A1111 img2img input.
            unit.mask_image = {
                "image": mask,
                "mask": np.zeros_like(mask),
            }
    elif isinstance(unit.mask_image, dict):
        raw_img = _decode_unit_image_value(unit.mask_image.get("image"))
        raw_mask = _decode_unit_image_value(unit.mask_image.get("mask"))
        if raw_img is None and raw_mask is None:
            unit.mask_image = None
        else:
            if raw_img is None:
                raw_img = np.zeros_like(raw_mask)
            if raw_mask is None:
                raw_mask = np.zeros_like(raw_img)
            unit.mask_image = {
                "image": raw_img,
                "mask": raw_mask,
            }


def to_base64_nparray(encoding: str):
    """
    Convert a base64 image into the image type the extension uses
    """

    return np.array(api.decode_base64_to_image(encoding)).astype('uint8')


def get_max_models_num():
    """
    Fetch the maximum number of allowed ControlNet models.
    """

    max_models_num = shared.opts.data.get("control_net_unit_count", 3)
    return max_models_num

def _image_to_array(img) -> np.ndarray:
    if isinstance(img, Image.Image):
        return np.asarray(img.convert("RGB"), dtype=np.uint8)
    if isinstance(img, str):
        return np.asarray(api.decode_base64_to_image(img).convert("RGB"), dtype=np.uint8)
    if isinstance(img, np.ndarray):
        return img.astype(np.uint8, copy=False)
    raise TypeError(f"Unsupported ControlNet image type: {type(img).__name__}")


def normalize_cn_unit_image(img):
    if img is None:
        return None
    if isinstance(img, dict):
        image = img.get("image")
        mask = img.get("mask")
        if image is not None:
            image = _image_to_array(image)
        if mask is not None:
            mask = _image_to_array(mask)
        elif image is not None:
            mask = np.zeros_like(image)
        return {"image": image, "mask": mask}
    arr = _image_to_array(img)
    return {"image": arr, "mask": np.zeros_like(arr)}


def to_processing_unit(unit: Union[Dict[str, Any], ControlNetUnit]) -> ControlNetUnit:
    """
    Convert different types to processing unit.
    Backward Compatible
    """

    if isinstance(unit, dict):
        unit = ControlNetUnit.from_dict(unit)
    else:
        _decode_base64_fields(unit)
    if unit.image is not None:
        unit.image = normalize_cn_unit_image(unit.image)
    if unit.mask_image is not None:
        unit.mask_image = normalize_cn_unit_image(unit.mask_image)

    return unit


def find_cn_script(script_runner):
    if script_runner is None:
        return None
    for s in getattr(script_runner, "alwayson_scripts", []):
        if s.title().lower() == "controlnet":
            return s
    return None


def get_all_units_from(script_args) -> List[ControlNetUnit]:
    units = []
    for arg in script_args or []:
        if isinstance(arg, ControlNetUnit) or (
            isinstance(arg, dict) and ("module" in arg or "model" in arg or "enabled" in arg)
        ):
            units.append(to_processing_unit(copy.copy(arg)))
    return units


def get_single_unit_from(script_args, index: int = 0) -> Optional[ControlNetUnit]:
    units = get_all_units_from(script_args)
    if 0 <= index < len(units):
        return units[index]
    return None


def get_all_units_in_processing(p) -> List[ControlNetUnit]:
    cn_script = find_cn_script(getattr(p, "scripts", None))
    if cn_script is None:
        return []
    script_args = getattr(p, "script_args", None)
    if not script_args or len(script_args) < cn_script.args_to:
        return []
    return [to_processing_unit(copy.copy(u)) for u in script_args[cn_script.args_from:cn_script.args_to]]


def update_cn_script_in_processing(p, cn_units: List[ControlNetUnit], **_kwargs):
    cn_script = find_cn_script(getattr(p, "scripts", None))
    if cn_script is None:
        return
    orig_args = getattr(p, "script_args", None)
    was_tuple = isinstance(orig_args, tuple) and len(orig_args) > 0
    script_args = list(orig_args or [])
    while len(script_args) < cn_script.args_to:
        script_args.append(ControlNetUnit(enabled=False))

    slot_count = cn_script.args_to - cn_script.args_from
    existing = script_args[cn_script.args_from:cn_script.args_to]
    updated = []
    for idx in range(slot_count):
        if idx < len(cn_units):
            updated.append(to_processing_unit(copy.copy(cn_units[idx])))
        elif idx < len(existing):
            updated.append(existing[idx])
        else:
            updated.append(ControlNetUnit(enabled=False))

    script_args[cn_script.args_from:cn_script.args_to] = updated
    p.script_args = tuple(script_args) if was_tuple else script_args
