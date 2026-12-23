import os
import re
from typing import Dict, Optional, Tuple, List, Union

import cv2
import torch

import modules.scripts as scripts
from modules import model_dirs, shared, shared_items, script_callbacks, masking, images, errors
from modules.ui_components import InputAccordion
from modules.api.api import decode_base64_to_image
import gradio as gr
import time

from lib_controlnet import global_state, external_code
from lib_controlnet.external_code import ControlNetUnit, InputMode
from lib_controlnet.utils import (
    align_dim_latent,
    set_numpy_seed,
    crop_and_resize_image,
    prepare_mask,
    judge_image_type,
    try_unfold_unit,
)
from lib_controlnet.controlnet_ui.controlnet_ui_group import ControlNetUiGroup
from lib_controlnet.controlnet_ui.photopea import Photopea
from lib_controlnet.logging import logger
from modules.processing import StableDiffusionProcessingImg2Img, StableDiffusionProcessingTxt2Img, \
    StableDiffusionProcessing
from lib_controlnet.infotext import Infotext, field_to_displaytext
from modules_forge.forge_util import HWC3, numpy_to_pytorch
from lib_controlnet.enums import HiResFixOption, ControlNetUnionControlType
from lib_controlnet.api import controlnet_api

import numpy as np
import functools

from PIL import Image
from modules_forge.shared import try_load_supported_control_model
from modules_forge import model_index, native_pipeline
from modules_forge.supported_controlnet import ControlModelPatcher, ControlNetPatcher, ModelPatchPatcher
from modules_forge.comfy_recipes import model_patch
from comfy.cldm.control_types import UNION_CONTROLNET_TYPES

def _save_detected_maps(p, module, maps):
    """Save only preprocessor outputs, never the input masks or pass-through images."""
    if not maps or not module or module.casefold() == "none" or not p.save_samples():
        return
    folder = model_dirs.normalize_config_path(shared.opts.data.get("control_net_detectedmap_dir") or "detected_maps")
    if not folder or model_dirs.is_foreign_or_uri_path(folder):
        raise ValueError("Set a local or mounted directory for ControlNet detection maps.")
    if not os.path.isabs(folder):
        if folder == os.pardir or folder.startswith(os.pardir + os.sep):
            raise ValueError("Relative detection map directories must stay under the samples folder.")
        base = model_dirs.validate_output_dir(p.outpath_samples, label="samples output").normalized
        folder = os.path.join(base, folder)
    module_dir = re.sub(r"[^\w.-]+", "_", module).strip("_.") or "controlnet"
    target = model_dirs.validate_output_dir(os.path.join(folder, module_dir), label="ControlNet maps", create=True).normalized
    for img, hires in maps:
        images.save_image(Image.fromarray(img), target, "hires" if hires else "base", extension="png",
                          short_filename=True, no_prompt=True, save_to_dirs=False)


# Gradio 3.32 bug fix
import tempfile

gradio_tempfile_path = os.path.join(tempfile.gettempdir(), 'gradio')
os.makedirs(gradio_tempfile_path, exist_ok=True)

global_state.update_controlnet_filenames()


def _slice_control_tensor(tensor, p):
    if not isinstance(tensor, torch.Tensor):
        return tensor
    if tensor.shape[0] == 0:
        return tensor
    start = p.iteration * p.batch_size
    end = start + p.batch_size
    if end <= tensor.shape[0]:
        return tensor[start:end]
    indices = [(start + j) % tensor.shape[0] for j in range(p.batch_size)]
    return tensor[indices]

# the union type of a unit as the name SetUnionControlNetType takes
UNION_TYPE_NAMES = {
    ControlNetUnionControlType.OPENPOSE: "openpose",
    ControlNetUnionControlType.DEPTH: "depth",
    ControlNetUnionControlType.SOFT_EDGE: "hed/pidi/scribble/ted",
    ControlNetUnionControlType.HARD_EDGE: "canny/lineart/anime_lineart/mlsd",
    ControlNetUnionControlType.NORMAL_MAP: "normal",
    ControlNetUnionControlType.SEGMENTATION: "segment",
    ControlNetUnionControlType.TILE: "tile",
    ControlNetUnionControlType.INPAINT: "repaint",
}


MODEL_CACHE_SIZE_OPTION = "control_net_model_cache_size"
MODEL_CACHE_SIZE_DEFAULT = 5
MODEL_CACHE_SIZE_MAX = 10


def _normalize_model_cache_size(value):
    if isinstance(value, str):
        try:
            value = int(value)
        except ValueError:
            return MODEL_CACHE_SIZE_DEFAULT
    elif isinstance(value, float) and value.is_integer():
        value = int(value)
    if type(value) is int and 0 <= value <= MODEL_CACHE_SIZE_MAX:
        return value
    return MODEL_CACHE_SIZE_DEFAULT


_model_cache_size = _normalize_model_cache_size(shared.opts.data.get(MODEL_CACHE_SIZE_OPTION))
if MODEL_CACHE_SIZE_OPTION in shared.opts.data:
    # Use the same valid integer for the startup cache and the Settings slider.
    shared.opts.data[MODEL_CACHE_SIZE_OPTION] = _model_cache_size


@functools.lru_cache(maxsize=_model_cache_size)
def cached_controlnet_loader(filename):
    patch = (model_index.control_file(filename) or {}).get('patch')
    if patch is not None:
        try:
            loaded_patch = model_patch.load_model_patch(filename)
        except (NameError, UnboundLocalError) as exc:
            raise ValueError(f"Unsupported model_patch checkpoint for reForge: {os.path.basename(filename)}") from exc
        return ModelPatchPatcher(loaded_patch, patch)
    return try_load_supported_control_model(filename)


def dump_unit_input(p, image_list):
    # --dump-controlnet: the image and the mask the preprocessor of each unit gets, as PNG, numbered by generation and
    # by unit in the order the units run
    folder = getattr(shared.cmd_opts, 'dump_controlnet', None)
    if not folder:
        return
    os.makedirs(folder, exist_ok=True)
    if getattr(p, 'controlnet_dump', None) is None:
        p.controlnet_dump = [len({name[:5] for name in os.listdir(folder) if name.endswith('.png')}), 0]
    index, unit = p.controlnet_dump
    p.controlnet_dump[1] += 1
    for j, (image, mask) in enumerate(image_list):
        stem = f'{index:05}-{unit}' if len(image_list) == 1 else f'{index:05}-{unit}-{j}'
        Image.fromarray(image).save(os.path.join(folder, f'{stem}-image.png'))
        if mask is not None:
            Image.fromarray(mask).save(os.path.join(folder, f'{stem}-mask.png'))


def load_control_model(filename, unet):
    model_dirs.ensure_file_volume_available(filename, label="ControlNet", fresh=True)
    model = cached_controlnet_loader(filename)
    if isinstance(model, ControlNetPatcher) and model.diff_base_changed(unet):
        # the cache keys by file name, and a Diff ControlNet holds the weights of the checkpoint it loaded with
        cached_controlnet_loader.cache_clear()
        model_dirs.ensure_file_volume_available(filename, label="ControlNet", fresh=True)
        model = cached_controlnet_loader(filename)
    return model


class ControlNetCachedParameters:
    def __init__(self):
        self.preprocessor = None
        self.model = None
        self.control_cond = None
        self.control_cond_for_hr_fix = None
        self.control_mask = None
        self.control_mask_for_hr_fix = None
        self.advanced_weighting = None
        self.unet_model_class = None


class ControlNetForForgeOfficial(scripts.Script):
    sorting_priority = 10
    # the model patches of the video families (MiniMax H3 Fun), no audio family takes a ControlNet
    media_tabs = ("video",)

    def title(self):
        return "ControlNet"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        infotext = Infotext()
        ui_groups = []
        controls = []
        max_models = shared.opts.data.get("control_net_unit_count", 3)
        gen_type = "img2img" if is_img2img else self.tabname if self.tabname in scripts.MEDIA_TABS else "txt2img"
        elem_id_tabname = gen_type + "_controlnet"
        default_unit = ControlNetUnit(enabled=False, module="None", model="None")
        with gr.Group(elem_id=elem_id_tabname):
            with gr.Accordion(f"ControlNet Integrated", open=False, elem_id="controlnet",
                              elem_classes=["controlnet"]):
                photopea = (
                    Photopea()
                    if not shared.opts.data.get("controlnet_disable_photopea_edit", False)
                    else None
                )
                with gr.Row(elem_id=elem_id_tabname + "_accordions", elem_classes="accordions"):
                    for i in range(max_models):
                        with InputAccordion(
                            value=False,
                            label=f"ControlNet Unit {i}",
                            elem_classes=["cnet-unit-enabled-accordion"],  # Class on accordion
                            unlinked=True,
                        ) as unit_accordion:
                            group = ControlNetUiGroup(
                                is_img2img,
                                default_unit,
                                photopea,
                                tabname=gen_type,
                                unit_accordion=unit_accordion,
                            )
                            ui_groups.append(group)
                            controls.append(group.render(f"ControlNet-{i}", elem_id_tabname))

        for i, ui_group in enumerate(ui_groups):
            infotext.register_unit(i, ui_group)
        if shared.opts.data.get("control_net_sync_field_args", True):
            self.infotext_fields = infotext.infotext_fields
            self.paste_field_names = infotext.paste_field_names
        return tuple(controls)

    def get_enabled_units(self, units):
        # Parse dict from API calls.
        units = [
            ControlNetUnit.from_dict(unit) if isinstance(unit, dict) else unit
            for unit in units
        ]
        units = [unit for unit in units if unit is not None]
        assert all(isinstance(unit, ControlNetUnit) for unit in units)
        enabled_units = []
        for i, unit in enumerate(units):
            try:
                # Unfolds multi-inputs units.
                unfolded = try_unfold_unit(unit)
            except Exception as e:
                errors.display(e, f"ControlNet unit {i} multi-inputs")
                continue
            enabled_units.extend(
                simple_unit for simple_unit in unfolded if simple_unit.enabled
            )
        return enabled_units

    @staticmethod
    def try_crop_image_with_a1111_mask(
            p: StableDiffusionProcessing,
            unit: ControlNetUnit,
            input_image: np.ndarray,
            resize_mode: external_code.ResizeMode,
            preprocessor
    ) -> np.ndarray:
        a1111_mask_image: Optional[Image.Image] = getattr(p, "image_mask", None)
        is_only_masked_inpaint = (
                issubclass(type(p), StableDiffusionProcessingImg2Img) and
                p.inpaint_full_res and
                a1111_mask_image is not None
        )
        if (
                preprocessor.corp_image_with_a1111_mask_when_in_img2img_inpaint_tab
                and is_only_masked_inpaint
        ):
            logger.info("Crop input image based on A1111 mask.")
            input_image = [input_image[:, :, i] for i in range(input_image.shape[2])]
            input_image = [Image.fromarray(x) for x in input_image]

            mask = prepare_mask(a1111_mask_image, p)

            crop_region = masking.get_crop_region(np.array(mask), p.inpaint_full_res_padding)
            crop_region = masking.expand_crop_region(crop_region, p.width, p.height, mask.width, mask.height)

            input_image = [
                images.resize_image(resize_mode.int_value(), i, mask.width, mask.height)
                for i in input_image
            ]

            input_image = [x.crop(crop_region) for x in input_image]
            input_image = [
                images.resize_image(external_code.ResizeMode.OUTER_FIT.int_value(), x, p.width, p.height)
                for x in input_image
            ]

            input_image = [np.asarray(x)[:, :, 0] for x in input_image]
            input_image = np.stack(input_image, axis=2)
        return input_image

    @staticmethod
    def _gallery_paths(gallery) -> List[str]:
        paths = []
        for item in gallery or []:
            path = item.get('name') if isinstance(item, dict) else item
            if path:
                paths.append(path)
        return paths

    @staticmethod
    def _read_bgr_as_rgb(path: str, kind: str = "image") -> Optional[np.ndarray]:
        raw = cv2.imread(path) if path else None
        if raw is None:
            logger.warning(f"Failed to read ControlNet {kind}: {path}")
            return None
        if raw.ndim == 2:
            raw = HWC3(raw)
        elif raw.shape[2] >= 3:
            raw = raw[:, :, :3][:, :, ::-1]
        return np.ascontiguousarray(raw).copy()

    def _load_batch_pairs(self, image_paths: List[str], mask_paths: List[str]) -> List[List[Optional[np.ndarray]]]:
        image_list = []
        for idx, img_path in enumerate(image_paths):
            logger.info(f'Try to read image: {img_path}')
            img = self._read_bgr_as_rgb(img_path, kind="image")
            if img is None:
                continue
            mask = None
            if mask_paths:
                mask_path = mask_paths[idx] if len(mask_paths) >= len(image_paths) else mask_paths[0]
                mask = self._read_bgr_as_rgb(mask_path, kind="mask")
                if mask is None:
                    continue
            image_list.append([img, mask])
        if not image_list:
            raise ValueError("ControlNet batch input produced no readable images.")
        return image_list

    def get_input_data(self, p, unit, preprocessor, h, w):
        logger.info(f'ControlNet Input Mode: {unit.input_mode}')
        image_list = []
        resize_mode = unit.resize_mode

        if unit.input_mode == InputMode.MERGE:
            image_paths = self._gallery_paths(
                getattr(unit, "multi_inputs_gallery", None)
                or getattr(unit, "batch_input_gallery", None)
            )
            mask_paths = self._gallery_paths(getattr(unit, "batch_mask_gallery", None))
            image_list = self._load_batch_pairs(image_paths, mask_paths)
        elif unit.input_mode in (InputMode.BATCH, InputMode.BATCH_UPLOAD):
            if unit.input_mode == InputMode.BATCH_UPLOAD or (
                not unit.batch_image_dir and getattr(unit, "batch_input_gallery", None)
            ):
                image_paths = self._gallery_paths(getattr(unit, "batch_input_gallery", None))
                mask_paths = self._gallery_paths(getattr(unit, "batch_mask_gallery", None))
                image_list = self._load_batch_pairs(image_paths, mask_paths)
            else:
                image_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
                if not unit.batch_image_dir:
                    raise ValueError("ControlNet batch input is enabled, but no batch images or directory were provided.")
                batch_image_files = shared.listfiles(unit.batch_image_dir)
                for batch_modifier in getattr(unit, 'batch_modifiers', []):
                    batch_image_files = batch_modifier(batch_image_files, p)
                image_paths = [
                    path for path in batch_image_files
                    if path.lower().endswith(image_extensions)
                ]
                mask_paths = []
                if unit.batch_mask_dir:
                    mask_extensions = (
                        '.bmp', '.dib', '.jpeg', '.jpg', '.jpe', '.jfif', '.jp2',
                        '.png', '.webp', '.avif', '.pbm', '.pgm', '.ppm', '.pxm',
                        '.pnm', '.pfm', '.sr', '.ras', '.tif', '.tiff', '.exr',
                        '.hdr', '.pic',
                    )
                    mask_files = shared.listfiles(unit.batch_mask_dir)
                    mask_paths = [
                        path for path in mask_files
                        if path.lower().endswith(mask_extensions)
                    ]
                    if mask_files and not mask_paths:
                        logger.warning(f"ControlNet batch mask directory has no mask images, the unit runs without masks: {unit.batch_mask_dir}")
                image_list = self._load_batch_pairs(image_paths, mask_paths)
        else:
            a1111_i2i_image = getattr(p, "init_images", [None])[0]
            a1111_i2i_mask = getattr(p, "image_mask", None)

            using_a1111_data = False

            if unit.use_preview_as_input and unit.generated_image is not None:
                image = unit.generated_image
            elif unit.image is None:
                if a1111_i2i_image is None:
                    image = None
                else:
                    raw_resize = getattr(p, "resize_mode", None)
                    if raw_resize is not None:
                        resize_mode = external_code.resize_mode_from_value(raw_resize)
                    image = HWC3(np.asarray(a1111_i2i_image))
                    using_a1111_data = True
            elif (unit.image['image'] < 5).all() and (unit.image['mask'] > 5).any():
                image = unit.image['mask']
            else:
                image = unit.image['image']

            if not isinstance(image, np.ndarray):
                raise ValueError("controlnet is enabled but no input image is given")

            image = HWC3(image)

            if using_a1111_data and a1111_i2i_mask is not None:
                mask = HWC3(np.asarray(a1111_i2i_mask)) if a1111_i2i_mask is not None else None
            elif unit.mask_image is not None and (unit.mask_image['image'] > 5).any():
                mask = unit.mask_image['image']
            elif unit.mask_image is not None and (unit.mask_image['mask'] > 5).any():
                mask = unit.mask_image['mask']
            elif unit.image is not None and (unit.image['mask'] > 5).any():
                mask = unit.image['mask']
            else:
                mask = None

            image = self.try_crop_image_with_a1111_mask(p, unit, image, resize_mode, preprocessor)

            if mask is not None:
                mask = cv2.resize(HWC3(mask), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
                mask = self.try_crop_image_with_a1111_mask(p, unit, mask, resize_mode, preprocessor)

            image_list = [[image, mask]]

        if resize_mode == external_code.ResizeMode.OUTER_FIT and preprocessor.expand_mask_when_resize_and_fill:
            new_image_list = []
            for input_image, input_mask in image_list:
                if input_mask is None:
                    input_mask = np.zeros_like(input_image)
                input_mask = crop_and_resize_image(
                    input_mask,
                    external_code.ResizeMode.OUTER_FIT, h, w,
                    fill_border_with_255=True,
                )
                input_image = crop_and_resize_image(
                    input_image,
                    external_code.ResizeMode.OUTER_FIT, h, w,
                    fill_border_with_255=False,
                )
                new_image_list.append((input_image, input_mask))
            image_list = new_image_list

        dump_unit_input(p, image_list)
        return image_list, resize_mode

    @staticmethod
    def get_target_dimensions(p: StableDiffusionProcessing) -> Tuple[int, int, int, int]:
        """Returns (h, w, hr_h, hr_w)."""
        # a native family samples at the sides rounded up to its multiple
        multiple = (p.sd_model.family.size_multiple or 1) if native_pipeline.applies(p.sd_model) else None
        align = align_dim_latent if multiple is None else lambda side: -(-side // multiple) * multiple
        h = align(p.height)
        w = align(p.width)

        high_res_fix = (
                isinstance(p, StableDiffusionProcessingTxt2Img)
                and getattr(p, 'enable_hr', False)
        )
        if high_res_fix:
            if p.hr_resize_x == 0 and p.hr_resize_y == 0:
                hr_y = int(p.height * p.hr_scale)
                hr_x = int(p.width * p.hr_scale)
            else:
                hr_y, hr_x = p.hr_resize_y, p.hr_resize_x
            hr_y = align(hr_y)
            hr_x = align(hr_x)
        else:
            hr_y = h
            hr_x = w

        return h, w, hr_y, hr_x

    @torch.no_grad()
    def process_unit_after_click_generate(self,
                                          p: StableDiffusionProcessing,
                                          unit: ControlNetUnit,
                                          params: ControlNetCachedParameters,
                                          *args, **kwargs):

        h, w, hr_y, hr_x = self.get_target_dimensions(p)

        has_high_res_fix = (
                isinstance(p, StableDiffusionProcessingTxt2Img)
                and getattr(p, 'enable_hr', False)
        )

        if unit.use_preview_as_input:
            unit.module = 'None'

        preprocessor = global_state.get_preprocessor(unit.module)

        input_list, resize_mode = self.get_input_data(p, unit, preprocessor, h, w)
        preprocessor_outputs = []
        control_masks = []
        preprocessor_output_is_image = False
        preprocessor_output = None

        def optional_tqdm(iterable, use_tqdm):
            from tqdm import tqdm
            return tqdm(iterable) if use_tqdm else iterable

        for input_image, input_mask in optional_tqdm(input_list, len(input_list) > 1):
            # Outpaint fix for ControlNet inpaint.
            # Outpaint should have the expanded outpaint area masked.
            if resize_mode == external_code.ResizeMode.OUTER_FIT and "Inpaint" in preprocessor.tags:
                if input_mask is None:
                    input_mask = np.zeros_like(input_image)
                input_mask = crop_and_resize_image(
                    input_mask,
                    external_code.ResizeMode.OUTER_FIT, h, w,
                    fill_border_with_255=True,
                )
                input_image = crop_and_resize_image(
                    input_image,
                    external_code.ResizeMode.OUTER_FIT, h, w,
                    fill_border_with_255=False,
                )
            if unit.pixel_perfect:
                unit.processor_res = external_code.pixel_perfect_resolution(
                    input_image,
                    target_H=h,
                    target_W=w,
                    resize_mode=resize_mode,
                )

            seed = set_numpy_seed(p)
            logger.debug(f"Use numpy seed {seed}.")
            logger.info(f"Using preprocessor: {unit.module}")
            logger.info(f'preprocessor resolution = {unit.processor_res}')

            preprocessor_output = preprocessor(
                input_image=input_image,
                input_mask=input_mask,
                resolution=unit.processor_res,
                slider_1=unit.threshold_a,
                slider_2=unit.threshold_b,
            )

            preprocessor_outputs.append(preprocessor_output)

            preprocessor_output_is_image = judge_image_type(preprocessor_output)

            if input_mask is not None:
                control_masks.append(input_mask)

            if len(input_list) > 1 and not preprocessor_output_is_image:
                logger.info('Batch wise input only support controlnet, control-lora, and t2i adapters!')
                break

        if has_high_res_fix:
            hr_option = unit.hr_option
        else:
            hr_option = HiResFixOption.BOTH

        alignment_indices = [i % len(preprocessor_outputs) for i in range(p.batch_size * p.n_iter)]
        staged_extra_result_images = []
        detection_maps = []

        def attach_extra_result_image(img: np.ndarray, is_high_res: bool = False, *, detector=False):
            enabled = hr_option.high_res_enabled if is_high_res else hr_option.low_res_enabled
            if not (enabled and unit.save_detected_map):
                return
            if not shared.opts.data.get("control_net_no_detectmap", False):
                staged_extra_result_images.append(img)
            if detector and shared.opts.data.get("control_net_detectmap_autosaving", False):
                # A 1x Hires pass can produce the exact same map as the base pass.
                if is_high_res and detection_maps and not detection_maps[-1][1] and np.array_equal(img, detection_maps[-1][0]):
                    return
                detection_maps.append((img, is_high_res))

        if preprocessor_output_is_image:
            params.control_cond = []
            params.control_cond_for_hr_fix = []

            for preprocessor_output in preprocessor_outputs:
                control_cond = crop_and_resize_image(preprocessor_output, resize_mode, h, w)
                attach_extra_result_image(external_code.visualize_inpaint_mask(control_cond), detector=True)
                params.control_cond.append(numpy_to_pytorch(control_cond).movedim(-1, 1))

            params.control_cond = torch.cat(params.control_cond, dim=0)[alignment_indices].contiguous()

            if has_high_res_fix:
                for preprocessor_output in preprocessor_outputs:
                    control_cond_for_hr_fix = crop_and_resize_image(preprocessor_output, resize_mode, hr_y, hr_x)
                    attach_extra_result_image(external_code.visualize_inpaint_mask(control_cond_for_hr_fix), is_high_res=True, detector=True)
                    params.control_cond_for_hr_fix.append(numpy_to_pytorch(control_cond_for_hr_fix).movedim(-1, 1))
                params.control_cond_for_hr_fix = torch.cat(params.control_cond_for_hr_fix, dim=0)[alignment_indices].contiguous()
            else:
                params.control_cond_for_hr_fix = params.control_cond
        else:
            params.control_cond = preprocessor_output
            params.control_cond_for_hr_fix = preprocessor_output
            attach_extra_result_image(input_image)

        if len(control_masks) > 0:
            params.control_mask = []
            params.control_mask_for_hr_fix = []
            mask_alignment_indices = [i % len(control_masks) for i in range(p.batch_size * p.n_iter)]

            for input_mask in control_masks:
                fill_border = preprocessor.fill_mask_with_one_when_resize_and_fill
                control_mask = crop_and_resize_image(input_mask, resize_mode, h, w, fill_border)
                attach_extra_result_image(control_mask)
                control_mask = numpy_to_pytorch(control_mask).movedim(-1, 1)[:, :1]
                params.control_mask.append(control_mask)

                if has_high_res_fix:
                    control_mask_for_hr_fix = crop_and_resize_image(input_mask, resize_mode, hr_y, hr_x, fill_border)
                    attach_extra_result_image(control_mask_for_hr_fix, is_high_res=True)
                    control_mask_for_hr_fix = numpy_to_pytorch(control_mask_for_hr_fix).movedim(-1, 1)[:, :1]
                    params.control_mask_for_hr_fix.append(control_mask_for_hr_fix)

            params.control_mask = torch.cat(params.control_mask, dim=0)[mask_alignment_indices].contiguous()
            if has_high_res_fix:
                params.control_mask_for_hr_fix = torch.cat(params.control_mask_for_hr_fix, dim=0)[mask_alignment_indices].contiguous()
            else:
                params.control_mask_for_hr_fix = params.control_mask

        if preprocessor.do_not_need_model:
            model_filename = 'Not Needed'
            params.model = ControlModelPatcher()
        else:
            assert unit.model != 'None', 'You have not selected any control model!'
            model_filename = global_state.get_controlnet_filename(unit.model)
            params.model = load_control_model(model_filename, p.sd_model.forge_objects.unet)
            assert params.model is not None, logger.error(f"Recognizing Control Model failed: {model_filename}")

        params.preprocessor = preprocessor
        unet_inner = getattr(getattr(getattr(getattr(p, 'sd_model', None), 'forge_objects', None), 'unet', None), 'model', None)
        params.unet_model_class = type(unet_inner) if unet_inner is not None else None

        params.preprocessor.process_after_running_preprocessors(process=p, params=params, **kwargs)
        params.model.process_after_running_preprocessors(process=p, params=params, **kwargs)
        p.extra_result_images.extend(staged_extra_result_images)
        if detection_maps:
            try:
                _save_detected_maps(p, unit.module, detection_maps)
            except (OSError, ValueError) as exc:
                logger.warning("Could not save ControlNet detection maps: %s", exc)
                gr.Warning("Could not save ControlNet detection maps. Check the configured output directory.")

        logger.info(f"Current ControlNet {type(params.model).__name__}: {model_filename}")
        return

    @torch.no_grad()
    def process_unit_before_every_sampling(self,
                                           p: StableDiffusionProcessing,
                                           unit: ControlNetUnit,
                                           params: ControlNetCachedParameters,
                                           *args, **kwargs):

        unet_inner = getattr(getattr(getattr(getattr(p, 'sd_model', None), 'forge_objects', None), 'unet', None), 'model', None)
        current_unet_class = type(unet_inner) if unet_inner is not None else None
        if params.unet_model_class is not None and current_unet_class is not None and current_unet_class is not params.unet_model_class:
            target = getattr(getattr(p.sd_model, 'sd_checkpoint_info', None), 'short_title', current_unet_class.__name__)
            native_pipeline.notice(p, f'ControlNet {unit.model}: loaded for {params.unet_model_class.__name__}, skipped on {target}')
            return

        is_hr_pass = getattr(p, 'is_hr_pass', False)

        has_high_res_fix = (
                isinstance(p, StableDiffusionProcessingTxt2Img)
                and getattr(p, 'enable_hr', False)
        )

        if has_high_res_fix:
            hr_option = unit.hr_option
        else:
            hr_option = HiResFixOption.BOTH

        if has_high_res_fix and is_hr_pass and (not hr_option.high_res_enabled):
            logger.info(f"ControlNet Skipped High-res pass.")
            return

        if has_high_res_fix and (not is_hr_pass) and (not hr_option.low_res_enabled):
            logger.info(f"ControlNet Skipped Low-res pass.")
            return

        if is_hr_pass:
            cond = _slice_control_tensor(params.control_cond_for_hr_fix, p)
            # The mask has a row for every image of the job (batch_size * n_iter), as cond has:
            # this iteration gets its own rows.
            mask = _slice_control_tensor(params.control_mask_for_hr_fix, p)
        else:
            cond = _slice_control_tensor(params.control_cond, p)
            mask = _slice_control_tensor(params.control_mask, p)

        kwargs.update(dict(
            unit=unit,
            params=params,
            cond_original=cond.clone() if isinstance(cond, torch.Tensor) else cond,
            mask_original=mask.clone() if isinstance(mask, torch.Tensor) else mask,
        ))

        params.model.strength = float(unit.weight)
        params.model.start_percent = float(unit.guidance_start)
        params.model.end_percent = float(unit.guidance_end)
        params.model.positive_advanced_weighting = None
        params.model.negative_advanced_weighting = None
        params.model.advanced_frame_weighting = None
        params.model.advanced_sigma_weighting = None
        params.model.target_blocks = unit.ipa_block_weight
        params.model.control_type = self.union_control_type(unit, params.model, params.preprocessor)

        soft_weighting = {
            'input': [0.09941396206337118, 0.12050177219802567, 0.14606275417942507, 0.17704576264172736,
                      0.214600924414215,
                      0.26012233262329093, 0.3152997971191405, 0.3821815722656249, 0.4632503906249999, 0.561515625,
                      0.6806249999999999, 0.825],
            'middle': [0.561515625] if getattr(p.sd_model, 'is_sdxl', False) else [1.0],
            'output': [0.09941396206337118, 0.12050177219802567, 0.14606275417942507, 0.17704576264172736,
                       0.214600924414215,
                       0.26012233262329093, 0.3152997971191405, 0.3821815722656249, 0.4632503906249999, 0.561515625,
                       0.6806249999999999, 0.825]
        }

        zero_weighting = {
            'input': [0.0] * 12,
            'middle': [0.0],
            'output': [0.0] * 12
        }

        # The unit's mode is an enum by now (external_code.to_processing_unit); a string from elsewhere still counts.
        if getattr(params.preprocessor, 'show_control_mode', True):
            if unit.control_mode in (external_code.ControlMode.CONTROL, external_code.ControlMode.CONTROL.value):
                params.model.positive_advanced_weighting = soft_weighting.copy()
                params.model.negative_advanced_weighting = zero_weighting.copy()

            if unit.control_mode in (external_code.ControlMode.PROMPT, external_code.ControlMode.PROMPT.value):
                params.model.positive_advanced_weighting = soft_weighting.copy()
                params.model.negative_advanced_weighting = soft_weighting.copy()

        if is_hr_pass and params.preprocessor.use_soft_projection_in_hr_fix:
            params.model.positive_advanced_weighting = soft_weighting.copy()
            params.model.negative_advanced_weighting = soft_weighting.copy()

        if unit.advanced_weighting is not None:
            if params.model.positive_advanced_weighting is None:
                logger.warn("advanced_weighting overwrite control_mode")
            params.model.positive_advanced_weighting = unit.advanced_weighting

        model_process_start_time = time.perf_counter()
        cond, mask = params.preprocessor.process_before_every_sampling(p, cond, mask, *args, **kwargs)
        model_process_end_time =  time.perf_counter() - model_process_start_time
        logger.debug(f"CN Preprocessor {params.preprocessor.name}: {model_process_end_time:.2f}s.")

        params.model.advanced_mask_weighting = mask
        model_process_start_time = time.perf_counter()

        params.model.process_before_every_sampling(p, cond, mask, *args, **kwargs)
        model_process_end_time =  time.perf_counter() - model_process_start_time
        logger.debug(f"CN Model {type(params.model).__name__}: {model_process_end_time:.2f}s.")

        logger.info(f"ControlNet Method {params.preprocessor.name} patched.")
        return

    @staticmethod
    def union_control_type(unit: ControlNetUnit, model, preprocessor=None) -> Optional[List[int]]:
        # the control_type of SetUnionControlNetType, [] for automatic; None leaves a ControlNet that is not union as it is
        if not (isinstance(model, ControlNetPatcher) and model.is_union()):
            return None
        union_type = external_code.union_control_type_from_value(unit.union_control_type)
        if union_type == ControlNetUnionControlType.UNKNOWN:
            if preprocessor is not None and 'Inpaint' in getattr(preprocessor, 'tags', ()):
                return [UNION_CONTROLNET_TYPES['repaint']]
            return []
        return [UNION_CONTROLNET_TYPES[UNION_TYPE_NAMES[union_type]]]

    def drop_unused_union_types(self, p, units: List[ControlNetUnit]) -> None:
        # The Control Type filter of the UI sets a union type on every unit. Where no union ControlNet takes it, the
        # console says so and the infotext of the unit stays as it is without the type.
        native = native_pipeline.applies(p.sd_model)
        for i, unit in enumerate(units):
            union_type = external_code.union_control_type_from_value(unit.union_control_type)
            params = self.current_params.get(i)
            if union_type == ControlNetUnionControlType.UNKNOWN or (params is not None and self.union_control_type(unit, params.model, params.preprocessor) is not None):
                continue
            if params is not None:
                where = f'on {native_pipeline.label(p.sd_model.family)}' if native else 'is not a union ControlNet'
                logger.info(f'ControlNet {unit.model} {where}: the union control type {union_type.value} does not apply')
            key = Infotext.unit_prefix(i)
            if key in p.extra_generation_params:
                p.extra_generation_params[key] = p.extra_generation_params[key].replace(f', {field_to_displaytext("union_control_type")}: {unit.union_control_type}', '')

    @staticmethod
    def native_problem(p, unit: ControlNetUnit, preprocessor) -> Optional[str]:
        label = native_pipeline.label(p.sd_model.family)
        if preprocessor is not None and preprocessor.do_not_need_model:
            return f'the {preprocessor.name} preprocessor patches the UNet'
        if unit.model == 'None':
            return 'no control model is selected'
        filename = global_state.get_controlnet_filename(unit.model)
        found = model_index.control_file(filename) or {}
        if found.get('patch') is not None:
            return None if found['patch'] in p.sd_model.family.recipes else f'{os.path.basename(filename)} is a model patch {label} has no recipe for'
        if found.get('control') is None or not model_index.same_model(found.get('family'), p.sd_model.family.cls):
            return f'{os.path.basename(filename)} is not a ControlNet the pinned loader takes for {label}'
        return None

    @staticmethod
    def patch_problem(unit: ControlNetUnit, preprocessor) -> Optional[str]:
        # a model patch has its recipe only on a native family: on SD the unit is skipped before the file loads
        filename = global_state.controlnet_filename_dict.get(unit.model)
        if unit.model == 'None' or filename is None or preprocessor is None or preprocessor.do_not_need_model:
            return None
        if (model_index.control_file(filename) or {}).get('patch') is not None:
            return f'{os.path.basename(filename)} is a model patch, it applies only on a native family'
        return None

    @staticmethod
    def native_skip(p, unit: ControlNetUnit, reason: str, label: Optional[str] = None) -> None:
        native_pipeline.notice(p, f'ControlNet {unit.model if unit.model != "None" else unit.module} has no effect on {label or native_pipeline.label(p.sd_model.family)}: {reason}. Skipped')
        skipped = p.extra_generation_params.get('No effect on this family')
        if 'ControlNet' not in (skipped or '').split(', '):
            p.extra_generation_params['No effect on this family'] = 'ControlNet' if not skipped else f'{skipped}, ControlNet'

    @torch.no_grad()
    def native_unit(self, p, unit: ControlNetUnit, params: ControlNetCachedParameters, *args, **kwargs):
        # the native pipeline hangs the control on its conds in each pass, from what is kept on p here
        has_high_res_fix = isinstance(p, StableDiffusionProcessingTxt2Img) and getattr(p, 'enable_hr', False)
        hr_option = unit.hr_option if has_high_res_fix else HiResFixOption.BOTH
        # an inpaint ControlNet (Qwen InstantX inpaint, Flux AliMama) takes the unit mask as ControlNetInpaintingAliMamaApply
        concat_mask = getattr(params.model.model_patcher, 'concat_mask', False)
        images, masks = [], []
        for cond, mask in ((params.control_cond, params.control_mask), (params.control_cond_for_hr_fix, params.control_mask_for_hr_fix)):
            cond = _slice_control_tensor(cond, p)
            mask = _slice_control_tensor(mask, p)
            unet, reason, before = p.sd_model.forge_objects.unet, None, (cond, mask)
            try:
                cond, mask = params.preprocessor.process_before_every_sampling(p, cond, mask, *args, **dict(kwargs, unit=unit, params=params, cond_original=cond.clone() if isinstance(cond, torch.Tensor) else cond, mask_original=mask.clone() if isinstance(mask, torch.Tensor) else mask))
            except Exception as e:
                reason = f'the {params.preprocessor.name} preprocessor fails on it ({type(e).__name__}: {e})'
            if p.sd_model.forge_objects.unet is not unet:
                reason = f'the {params.preprocessor.name} preprocessor patches the UNet'
            if reason is not None:
                p.sd_model.forge_objects.unet = unet
                self.native_skip(p, unit, reason)
                return False
            if concat_mask and 'Inpaint' in getattr(params.preprocessor, 'tags', ()):
                # the inpaint recipe blanks the image and concats the mask itself, an Inpaint preprocessor fills the mask with -1 and drops it
                cond, mask = before
            images.append(cond)
            # the MASK of ComfyUI, B H W
            masks.append(mask[:, 0] if isinstance(mask, torch.Tensor) and concat_mask else None)
            if mask is not None and not concat_mask:
                why = 'the recipe of the model patch passes no mask' if getattr(params.model, 'recipe', None) is not None else 'the control has no mask'
                native_pipeline.notice(p, f'ControlNet {unit.model} on {native_pipeline.label(p.sd_model.family)}: the unit mask does not apply, {why}')
        if unit.control_mode not in (external_code.ControlMode.BALANCED, external_code.ControlMode.BALANCED.value) or unit.advanced_weighting is not None:
            native_pipeline.notice(p, f'ControlNet {unit.model} on {native_pipeline.label(p.sd_model.family)}: the control has one strength for every block, the control mode and advanced weighting do not apply')
        p.native_controlnets.append(dict(control=params.model.model_patcher, patch=getattr(params.model, 'recipe', None), image=images[0], image_hr=images[1], strength=float(unit.weight),
                                         start=float(unit.guidance_start), end=float(unit.guidance_end), first=hr_option.low_res_enabled, hires=hr_option.high_res_enabled,
                                         mask=masks[0], mask_hr=masks[1], control_type=self.union_control_type(unit, params.model, params.preprocessor)))
        logger.info(f"ControlNet Method {params.preprocessor.name} hung on the native conds.")
        return True

    @staticmethod
    def _slider_default(slider, fallback):
        kwargs = getattr(slider, 'gradio_update_kwargs', None) or {}
        value = kwargs.get('value', fallback)
        if value is None:
            value = fallback
        step = kwargs.get('step', None)
        if isinstance(value, int) and not isinstance(value, bool) and (step is None or (isinstance(step, int) and not isinstance(step, bool))):
            return int(value)
        return float(value)

    @staticmethod
    def bound_check_params(unit: ControlNetUnit) -> None:
        """
        Checks and corrects negative parameters in ControlNetUnit 'unit'.
        Parameters 'processor_res', 'threshold_a', 'threshold_b' are reset to
        their default values if negative.

        Args:
            unit (ControlNetUnit): The ControlNetUnit instance to check.
        """
        preprocessor = global_state.get_preprocessor(unit.module)
        if preprocessor is None and isinstance(unit.module, str) and unit.module.lower() == "none":
            unit.module = "None"
            preprocessor = global_state.get_preprocessor(unit.module)
        if preprocessor is None:
            return

        if unit.processor_res < 0:
            res_val = preprocessor.slider_resolution.gradio_update_kwargs.get('value', 512)
            unit.processor_res = int(512 if res_val is None else res_val)

        if unit.threshold_a < 0:
            unit.threshold_a = ControlNetForForgeOfficial._slider_default(preprocessor.slider_1, 1.0)

        if unit.threshold_b < 0:
            unit.threshold_b = ControlNetForForgeOfficial._slider_default(preprocessor.slider_2, 1.0)

        return

    @torch.no_grad()
    def process_unit_after_every_sampling(self,
                                          p: StableDiffusionProcessing,
                                          unit: ControlNetUnit,
                                          params: ControlNetCachedParameters,
                                          *args, **kwargs):

        params.preprocessor.process_after_every_sampling(p, params, *args, **kwargs)
        params.model.process_after_every_sampling(p, params, *args, **kwargs)
        return

    @torch.no_grad()
    def process(self, p, *args, **kwargs):
        self.current_params, self.enabled_units = {}, None
        self.enabled_units = enabled_units = self.get_enabled_units(args)
        for unit in enabled_units:
            if unit.model and unit.model != "None":
                unit.model = global_state.resolve_controlnet_name(unit.model)
        Infotext.write_infotext(enabled_units, p)
        applied_count = 0
        skipped_count = 0
        unit_errors = []
        for i, unit in enumerate(enabled_units):
            try:
                self.bound_check_params(unit)
                preprocessor = global_state.get_preprocessor(unit.module)
                if native_pipeline.applies(p.sd_model):
                    reason, label = self.native_problem(p, unit, preprocessor), None
                else:
                    reason, label = self.patch_problem(unit, preprocessor), global_state.loaded_model_class() or 'this model'
                if reason is not None:
                    self.native_skip(p, unit, reason, label)
                    self.current_params[i] = None
                    skipped_count += 1
                    continue
                params = ControlNetCachedParameters()
                self.process_unit_after_click_generate(p, unit, params, *args, **kwargs)
                self.current_params[i] = params
                applied_count += 1
            except Exception as e:
                errors.display(e, f"ControlNet unit {i} setup")
                p.extra_generation_params.pop(Infotext.unit_prefix(i), None)
                unit_errors.append(f"unit {i}: {e}")
                continue
        if enabled_units and applied_count == 0 and skipped_count == 0 and unit_errors and getattr(p, "is_api", False):
            from fastapi import HTTPException
            raise HTTPException(
                status_code=422,
                detail="All enabled ControlNet units failed: " + "; ".join(unit_errors),
            )
        self.drop_unused_union_types(p, enabled_units)
        return

    @torch.no_grad()
    def process_before_every_sampling(self, p, *args, **kwargs):
        native = native_pipeline.applies(p.sd_model)
        if native:
            p.native_controlnets = []
        current_params = getattr(self, "current_params", {})
        for i, unit in enumerate(getattr(self, "enabled_units", None) or self.get_enabled_units(args)):
            params = current_params.get(i)
            if params is None:
                continue
            try:
                if native:
                    if not self.native_unit(p, unit, params, *args, **kwargs):
                        current_params[i] = None
                    continue
                self.process_unit_before_every_sampling(p, unit, params, *args, **kwargs)
                params.applied = True
            except Exception as e:
                errors.display(e, f"ControlNet unit {i} before sampling")
                if not getattr(params, "applied", False):
                    current_params[i] = None
                    p.extra_generation_params.pop(Infotext.unit_prefix(i), None)
                continue
        return

    @torch.no_grad()
    def postprocess_batch_list(self, p, pp, *args, **kwargs):
        current_params = getattr(self, "current_params", {})
        for i, unit in enumerate(getattr(self, "enabled_units", None) or self.get_enabled_units(args)):
            params = current_params.get(i)
            if params is None:
                continue
            try:
                self.process_unit_after_every_sampling(p, unit, params, pp, *args, **kwargs)
            except Exception as e:
                errors.display(e, f"ControlNet unit {i} postprocess")
                continue
        return

    def postprocess(self, p, processed, *args):
        self.current_params, self.enabled_units = {}, None
        return


def on_ui_settings():
    section = ('control_net', "ControlNet")
    shared.opts.add_option("control_net_models_path", shared.OptionInfo(
        "", "Extra path to scan for ControlNet models (e.g. training output directory)",
        onchange=shared_items.refresh_extra_role_dirs, section=section))
    shared.opts.add_option("control_net_modules_path", shared.OptionInfo(
        "",
        "Path to directory containing annotator model directories (requires restart, overrides corresponding command line flag)",
        section=section))
    shared.opts.add_option("control_net_unit_count", shared.OptionInfo(
        3, "Multi-ControlNet: ControlNet unit number (requires restart)", gr.Slider,
        {"minimum": 1, "maximum": 10, "step": 1}, section=section))
    shared.opts.add_option(MODEL_CACHE_SIZE_OPTION, shared.OptionInfo(
        MODEL_CACHE_SIZE_DEFAULT, "Model cache size", gr.Slider,
        {"minimum": 0, "maximum": MODEL_CACHE_SIZE_MAX, "step": 1, "precision": 0}, section=section)
        .info("Set to 0 to disable the ControlNet model cache.").needs_restart())
    shared.opts.add_option("control_net_detectmap_autosaving", shared.OptionInfo(
        False, "Save ControlNet detection maps to disk", section=section).info("Save maps separately for units with Save detected map enabled, even when hidden in the gallery. Requires image saving."))
    shared.opts.add_option("control_net_detectedmap_dir", shared.OptionInfo(
        "detected_maps", "Detection map output directory", component_args=shared.hide_dirs, section=section).info("Absolute path or a folder relative to the samples output directory."))
    shared.opts.add_option("control_net_no_detectmap", shared.OptionInfo(
        False, "Do not append detectmap to output", gr.Checkbox, {"interactive": True}, section=section))
    shared.opts.add_option("control_net_sync_field_args", shared.OptionInfo(
        True, "Paste ControlNet parameters in infotext", gr.Checkbox, {"interactive": True}, section=section))
    shared.opts.add_option("controlnet_disable_openpose_edit", shared.OptionInfo(
        False, "Disable openpose edit", gr.Checkbox, {"interactive": True}, section=section))
    shared.opts.add_option("controlnet_disable_photopea_edit", shared.OptionInfo(
        False, "Disable photopea edit", gr.Checkbox, {"interactive": True}, section=section))
    shared.opts.add_option("controlnet_photopea_warning", shared.OptionInfo(
        True, "Photopea popup warning", gr.Checkbox, {"interactive": True}, section=section))
    shared.opts.add_option("controlnet_input_thumbnail", shared.OptionInfo(
        True, "Input image thumbnail on unit header", gr.Checkbox, {"interactive": True}, section=section))


script_callbacks.on_ui_settings(on_ui_settings)
script_callbacks.on_infotext_pasted(Infotext.on_infotext_pasted)
script_callbacks.on_after_component(ControlNetUiGroup.on_after_component)
script_callbacks.on_before_reload(ControlNetUiGroup.reset)
script_callbacks.on_app_started(controlnet_api)
