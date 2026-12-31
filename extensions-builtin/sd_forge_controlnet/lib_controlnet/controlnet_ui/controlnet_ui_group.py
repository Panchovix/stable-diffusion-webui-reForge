import os        
import json
import gradio as gr
from copy import copy
from typing import List, Optional, Union, Callable, Dict, Tuple, Literal
from dataclasses import dataclass, field
import numpy as np

from lib_controlnet.utils import read_image, judge_image_type
from lib_controlnet import (
    global_state,
    external_code,
)
from lib_controlnet.external_code import ControlNetUnit
from lib_controlnet.logging import logger
from lib_controlnet.controlnet_ui.openpose_editor import OpenposeEditor
from lib_controlnet.controlnet_ui.preset import ControlNetPresetUI
from lib_controlnet.controlnet_ui.tool_button import ToolButton
from lib_controlnet.controlnet_ui.photopea import Photopea
from lib_controlnet.controlnet_ui.multi_inputs_gallery import MultiInputsGallery, gallery_files
from lib_controlnet.enums import InputMode, HiResFixOption
from modules import shared, script_callbacks, scripts
from modules.ui_components import FormRow
from modules_forge.forge_util import HWC3
from modules_forge.forge_canvas.canvas import ForgeCanvas
from lib_controlnet.enums import (
    InputMode,
    HiResFixOption,
    ControlNetUnionControlType,
)


def canvas_image(background):
    """The background of a ForgeCanvas in RGB, as gr.Image gave it."""
    return None if background is None else np.ascontiguousarray(background[:, :, :3])


def canvas_image_and_mask(background, foreground):
    """The {image, mask} pair gr.Image(tool="sketch") gave in Gradio 3: the background in RGB and the alpha of the
    strokes layer in three channels."""
    image = canvas_image(background)
    if image is None:
        return None
    if foreground is None:
        return {"image": image, "mask": np.zeros_like(image)}
    return {"image": image, "mask": np.ascontiguousarray(np.repeat(foreground[:, :, 3:4], 3, axis=2))}


MEDIA_IDS = {f"{tab}_{name}" for tab in scripts.MEDIA_TABS for name in ("generate", "width", "height")}


@dataclass
class A1111Context:
    """Contains all components from A1111."""

    img2img_batch_input_dir: Optional[gr.components.Component] = None
    img2img_batch_output_dir: Optional[gr.components.Component] = None
    txt2img_submit_button: Optional[gr.components.Component] = None
    img2img_submit_button: Optional[gr.components.Component] = None

    # Slider controls from A1111 WebUI.
    txt2img_w_slider: Optional[gr.components.Component] = None
    txt2img_h_slider: Optional[gr.components.Component] = None
    img2img_w_slider: Optional[gr.components.Component] = None
    img2img_h_slider: Optional[gr.components.Component] = None

    img2img_img2img_tab: Optional[gr.components.Component] = None
    img2img_img2img_sketch_tab: Optional[gr.components.Component] = None
    img2img_batch_tab: Optional[gr.components.Component] = None
    img2img_inpaint_tab: Optional[gr.components.Component] = None
    img2img_inpaint_sketch_tab: Optional[gr.components.Component] = None
    img2img_inpaint_upload_tab: Optional[gr.components.Component] = None

    img2img_inpaint_area: Optional[gr.components.Component] = None
    txt2img_enable_hr: Optional[gr.components.Component] = None

    # <tab>_generate, <tab>_width and <tab>_height of the media tabs, by elem_id
    media_components: Dict[str, gr.components.Component] = field(default_factory=dict)

    @property
    def img2img_inpaint_tabs(self) -> Tuple[gr.components.Component]:
        return (
            self.img2img_inpaint_tab,
            self.img2img_inpaint_sketch_tab,
            self.img2img_inpaint_upload_tab,
        )

    @property
    def img2img_non_inpaint_tabs(self) -> Tuple[gr.components.Component]:
        return (
            self.img2img_img2img_tab,
            self.img2img_img2img_sketch_tab,
            self.img2img_batch_tab,
        )

    @property
    def ui_initialized(self) -> bool:
        optional_components = {
            # Optional components are only available after A1111 v1.7.0.
            "img2img_img2img_tab": "img2img_img2img_tab",
            "img2img_img2img_sketch_tab": "img2img_img2img_sketch_tab",
            "img2img_batch_tab": "img2img_batch_tab",
            "img2img_inpaint_tab": "img2img_inpaint_tab",
            "img2img_inpaint_sketch_tab": "img2img_inpaint_sketch_tab",
            "img2img_inpaint_upload_tab": "img2img_inpaint_upload_tab",
        }
        return all(
            c
            for name, c in vars(self).items()
            if name not in optional_components.values() and name != "media_components"
        )

    def media_ready(self, tabname: str) -> bool:
        # Custom section order can place Scripts before Dimensions. The
        # video annotator needs both sliders before binding its inputs.
        required = ("generate", "width", "height") if tabname == "video" else ("generate",)
        return all(f"{tabname}_{name}" in self.media_components for name in required)

    def set_component(self, component: gr.components.Component):
        id_mapping = {
            "img2img_batch_input_dir": "img2img_batch_input_dir",
            "img2img_batch_output_dir": "img2img_batch_output_dir",
            "txt2img_generate": "txt2img_submit_button",
            "img2img_generate": "img2img_submit_button",
            "txt2img_width": "txt2img_w_slider",
            "txt2img_height": "txt2img_h_slider",
            "img2img_width": "img2img_w_slider",
            "img2img_height": "img2img_h_slider",
            "img2img_img2img_tab": "img2img_img2img_tab",
            "img2img_img2img_sketch_tab": "img2img_img2img_sketch_tab",
            "img2img_batch_tab": "img2img_batch_tab",
            "img2img_inpaint_tab": "img2img_inpaint_tab",
            "img2img_inpaint_sketch_tab": "img2img_inpaint_sketch_tab",
            "img2img_inpaint_upload_tab": "img2img_inpaint_upload_tab",
            "img2img_inpaint_full_res": "img2img_inpaint_area",
            "txt2img_hr-checkbox": "txt2img_enable_hr",
        }
        elem_id = getattr(component, "elem_id", None)
        if elem_id in MEDIA_IDS:
            self.media_components.setdefault(elem_id, component)
            return
        # Do not set component if it has already been set.
        # https://github.com/Mikubill/sd-webui-controlnet/issues/2587
        if elem_id in id_mapping and getattr(self, id_mapping[elem_id]) is None:
            setattr(self, id_mapping[elem_id], component)
            logger.debug(f"Setting {elem_id}.")
            logger.debug(
                f"A1111 initialized {sum(c is not None for c in vars(self).values())}/{len(vars(self).keys())}."
            )


class ControlNetUiGroup(object):
    refresh_symbol = "\U0001f504"  # 🔄
    switch_values_symbol = "\U000021C5"  # ⇅
    tossup_symbol = "\u2934"
    trigger_symbol = "\U0001F4A5"  # 💥
    open_symbol = "\U0001F4DD"  # 📝

    tooltips = {
        "🔄": "Refresh",
        "\u2934": "Send dimensions to stable diffusion",
        "💥": "Run preprocessor",
        "📝": "Open new canvas",
    }

    global_batch_input_dir = gr.Textbox(
        label="Controlnet input directory",
        placeholder="Leave empty to use input directory",
        **shared.hide_dirs,
        elem_id="controlnet_batch_input_dir",
    )
    a1111_context = A1111Context()
    # All ControlNetUiGroup instances created.
    all_ui_groups: List["ControlNetUiGroup"] = []
    settings_json: Optional[gr.components.Component] = None
    model_revision_trigger: Optional[gr.components.Component] = None

    @property
    def media(self) -> bool:
        return self.tabname in scripts.MEDIA_TABS

    @property
    def width_slider(self):
        if self.media:
            return ControlNetUiGroup.a1111_context.media_components.get(f"{self.tabname}_width")
        if self.is_img2img:
            return ControlNetUiGroup.a1111_context.img2img_w_slider
        else:
            return ControlNetUiGroup.a1111_context.txt2img_w_slider

    @property
    def height_slider(self):
        if self.media:
            return ControlNetUiGroup.a1111_context.media_components.get(f"{self.tabname}_height")
        if self.is_img2img:
            return ControlNetUiGroup.a1111_context.img2img_h_slider
        else:
            return ControlNetUiGroup.a1111_context.txt2img_h_slider

    @property
    def submit_button(self):
        if self.media:
            return ControlNetUiGroup.a1111_context.media_components.get(f"{self.tabname}_generate")
        if self.is_img2img:
            return ControlNetUiGroup.a1111_context.img2img_submit_button
        else:
            return ControlNetUiGroup.a1111_context.txt2img_submit_button

    def __init__(
        self,
        is_img2img: bool,
        default_unit: external_code.ControlNetUnit,
        photopea: Optional[Photopea] = None,
        tabname: Optional[str] = None,
        unit_accordion=None,
    ):
        # Whether callbacks have been registered.
        self.callbacks_registered: bool = False
        # Whether the render method on this object has been called.
        self.ui_initialized: bool = False

        self.is_img2img = is_img2img
        # txt2img, img2img or a media tab, which is txt2img-like
        self.tabname = tabname or ("img2img" if is_img2img else "txt2img")
        self.default_unit = default_unit
        self.photopea = photopea
        self.unit_accordion = unit_accordion

        # Note: All gradio elements declared in `render` will be defined as member variable.
        # Update counter to trigger a force update of ControlNetUnit.
        # dummy_gradio_update_trigger is useful when a field with no event subscriber available changes.
        # e.g. gr.Gallery, gr.State, etc. After an update to gr.State / gr.Gallery, please increment
        # this counter to trigger a sync update of ControlNetUnit.
        self.dummy_gradio_update_trigger = None
        self.enabled = None
        self.upload_tab = None
        self.image = None
        self.generated_image_group = None
        self.generated_image = None
        self.mask_image_group = None
        self.mask_image = None
        self.batch_tab = None
        self.batch_image_dir = None
        self.batch_upload_tab = None
        self.batch_input_gallery = None
        self.batch_mask_gallery = None
        self.multi_inputs_upload_tab = None
        self.create_canvas = None
        self.canvas_width = None
        self.canvas_height = None
        self.canvas_create_button = None
        self.canvas_cancel_button = None
        self.open_new_canvas_button = None
        self.send_dimen_button = None
        self.pixel_perfect = None
        self.preprocessor_preview = None
        self.mask_upload = None
        self.type_filter = None
        self.module = None
        self.trigger_preprocessor = None
        self.model = None
        self.refresh_models = None
        self.weight = None
        self.guidance_start = None
        self.guidance_end = None
        self.advanced = None
        self.processor_res = None
        self.threshold_a = None
        self.threshold_b = None
        self.control_mode = None
        self.resize_mode = None
        self.use_preview_as_input = None
        self.openpose_editor = None
        self.preset_panel = None
        self.upload_independent_img_in_img2img = None
        self.image_upload_panel = None
        self.save_detected_map = None
        self.input_mode = gr.State(InputMode.SIMPLE)
        self.hr_option = None
        self.ipa_block_weight = None
        self.ipa_block_weight_selector = None
        self.ipa_block_weight_save_button = None                                                  
        self.batch_image_dir_state = None
        self.output_dir_state = None
        self.advanced_weighting = gr.State(None)
        self.union_control_type = None

        # Internal states for UI state pasting.
        self.prevent_next_n_module_update = 0
        self.prevent_next_n_slider_value_update = 0

        ControlNetUiGroup.all_ui_groups.append(self)

    def render(self, tabname: str, elem_id_tabname: str) -> None:
        """The pure HTML structure of a single ControlNetUnit. Calling this
        function will populate `self` with all gradio element declared
        in local scope.

        Args:
            tabname:
            elem_id_tabname:

        Returns:
            None
        """
        self.dummy_gradio_update_trigger = gr.Number(value=0, visible=False)
        self.openpose_editor = OpenposeEditor()

        with gr.Group(visible=not self.is_img2img) as self.image_upload_panel:
            self.save_detected_map = gr.Checkbox(value=True, visible=False)
            with gr.Tabs():
                with gr.Tab(label="Single Image") as self.upload_tab:
                    with gr.Row(elem_classes=["cnet-image-row"], equal_height=True):
                        with gr.Group(elem_classes=["cnet-input-image-group"]):
                            self.image = ForgeCanvas(
                                elem_id=f"{elem_id_tabname}_{tabname}_input_image",
                                elem_classes=["cnet-image"],
                                contrast_scribbles=shared.opts.img2img_inpaint_mask_high_contrast,
                                scribble_color=shared.opts.img2img_inpaint_mask_brush_color,
                                scribble_color_fixed=True,
                                scribble_alpha=shared.opts.img2img_inpaint_mask_scribble_alpha,
                                scribble_alpha_fixed=True,
                                scribble_softness_fixed=True,
                                numpy=True,
                            )
                            self.openpose_editor.render_upload()

                        with gr.Group(
                            visible=False, elem_classes=["cnet-generated-image-group"]
                        ) as self.generated_image_group:
                            self.generated_image = ForgeCanvas(
                                elem_id=f"{elem_id_tabname}_{tabname}_generated_image",
                                elem_classes=["cnet-image"],
                                no_upload=True,
                                no_scribbles=True,
                                numpy=True,
                            )

                            with gr.Group(
                                elem_classes=["cnet-generated-image-control-group"]
                            ):
                                if self.photopea:
                                    self.photopea.render_child_trigger()
                                self.openpose_editor.render_edit()
                                preview_check_elem_id = f"{elem_id_tabname}_{tabname}_controlnet_preprocessor_preview_checkbox"
                                preview_close_button_js = f"document.querySelector('#{preview_check_elem_id} input[type=\\'checkbox\\']').click();"
                                gr.HTML(
                                    value=f"""<a title="Close Preview" onclick="{preview_close_button_js}">Close</a>""",
                                    visible=True,
                                    elem_classes=["cnet-close-preview"],
                                )

                        with gr.Group(
                            visible=False, elem_classes=["cnet-mask-image-group"]
                        ) as self.mask_image_group:
                            self.mask_image = ForgeCanvas(
                                elem_id=f"{elem_id_tabname}_{tabname}_mask_image",
                                elem_classes=["cnet-mask-image"],
                                scribble_color="#FFFFFF",
                                scribble_color_fixed=True,
                                scribble_alpha_fixed=True,
                                scribble_softness_fixed=True,
                                numpy=True,
                            )

                with gr.Tab(label="Batch Folder") as self.batch_tab:
                    with gr.Row():
                        self.batch_image_dir = gr.Textbox(
                            label="Input Directory",
                            placeholder="Input directory path to the control images.",
                            elem_id=f"{elem_id_tabname}_{tabname}_batch_image_dir",
                        )
                        self.batch_mask_dir = gr.Textbox(
                            label="Mask Directory",
                            placeholder="Mask directory path to the control images.",
                            elem_id=f"{elem_id_tabname}_{tabname}_batch_mask_dir",
                            visible=False,
                        )

                with gr.Tab(label="Batch Upload") as self.batch_upload_tab:
                    with gr.Row():
                        self.batch_input_gallery = MultiInputsGallery()
                        self.batch_mask_gallery = MultiInputsGallery(
                            visible=False,
                            elem_classes=["cnet-mask-gallery-group"]
                        )

                with gr.Tab(label="Multi-Inputs") as self.multi_inputs_upload_tab:
                    with gr.Row():
                        self.multi_inputs_gallery = MultiInputsGallery()

            if self.photopea:
                self.photopea.attach_photopea_output(self.generated_image.background)

            with gr.Accordion(
                label="Open New Canvas", visible=False
            ) as self.create_canvas:
                self.canvas_width = gr.Slider(
                    label="New Canvas Width",
                    minimum=256,
                    maximum=1024,
                    value=512,
                    step=64,
                    elem_id=f"{elem_id_tabname}_{tabname}_controlnet_canvas_width",
                )
                self.canvas_height = gr.Slider(
                    label="New Canvas Height",
                    minimum=256,
                    maximum=1024,
                    value=512,
                    step=64,
                    elem_id=f"{elem_id_tabname}_{tabname}_controlnet_canvas_height",
                )
                with gr.Row():
                    self.canvas_create_button = gr.Button(
                        value="Create New Canvas",
                        elem_id=f"{elem_id_tabname}_{tabname}_controlnet_canvas_create_button",
                    )
                    self.canvas_cancel_button = gr.Button(
                        value="Cancel",
                        elem_id=f"{elem_id_tabname}_{tabname}_controlnet_canvas_cancel_button",
                    )

            with gr.Row(elem_classes="controlnet_image_controls"):
                gr.HTML(
                    value="<p>Set the preprocessor to [invert] If your image has white background and black lines.</p>",
                    elem_classes="controlnet_invert_warning",
                )
                self.open_new_canvas_button = ToolButton(
                    value=ControlNetUiGroup.open_symbol,
                    elem_id=f"{elem_id_tabname}_{tabname}_controlnet_open_new_canvas_button",
                    tooltip=ControlNetUiGroup.tooltips[ControlNetUiGroup.open_symbol],
                )
                self.send_dimen_button = ToolButton(
                    value=ControlNetUiGroup.tossup_symbol,
                    elem_id=f"{elem_id_tabname}_{tabname}_controlnet_send_dimen_button",
                    tooltip=ControlNetUiGroup.tooltips[ControlNetUiGroup.tossup_symbol],
                )

        with FormRow(elem_classes=["controlnet_main_options"]):
            self.enabled = gr.Checkbox(
                label="Enable",
                value=self.default_unit.enabled,
                elem_id=f"{elem_id_tabname}_{tabname}_controlnet_enable_checkbox",
                elem_classes=["cnet-unit-enabled"],
            )
            self.pixel_perfect = gr.Checkbox(
                label="Pixel Perfect",
                value=self.default_unit.pixel_perfect,
                elem_id=f"{elem_id_tabname}_{tabname}_controlnet_pixel_perfect_checkbox",
            )
            self.preprocessor_preview = gr.Checkbox(
                label="Allow Preview",
                value=False,
                elem_classes=["cnet-allow-preview"],
                elem_id=preview_check_elem_id,
                visible=not self.is_img2img,
            )
            self.mask_upload = gr.Checkbox(
                label="Use Mask",
                value=False,
                elem_classes=["cnet-mask-upload"],
                elem_id=f"{elem_id_tabname}_{tabname}_controlnet_mask_upload_checkbox",
                visible=not self.is_img2img,
            )
            self.use_preview_as_input = gr.Checkbox(
                label="Preview as Input",
                value=False,
                elem_classes=["cnet-preview-as-input"],
                visible=False,
            )

        with gr.Row(elem_classes="controlnet_img2img_options"):
            if self.is_img2img:
                self.upload_independent_img_in_img2img = gr.Checkbox(
                    label="Upload independent control image",
                    value=False,
                    elem_id=f"{elem_id_tabname}_{tabname}_controlnet_same_img2img_checkbox",
                    elem_classes=["cnet-unit-same_img2img"],
                )
            else:
                self.upload_independent_img_in_img2img = None

        with gr.Row():
            self.union_control_type = gr.Textbox(
                label="Union Control Type",
                value=ControlNetUnionControlType.UNKNOWN.value,
                visible=False,
            )

        with gr.Row(elem_classes=["controlnet_control_type", "controlnet_row"]):
            self.type_filter = gr.Radio(
                global_state.get_all_preprocessor_tags(),
                label=f"Control Type",
                value="All",
                elem_id=f"{elem_id_tabname}_{tabname}_controlnet_type_filter_radio",
                elem_classes="controlnet_control_type_filter_group",
            )

        with gr.Row(elem_classes=["controlnet_preprocessor_model", "controlnet_row"]):
            self.module = gr.Dropdown(
                global_state.get_all_preprocessor_names(),
                label=f"Preprocessor",
                value=self.default_unit.module,
                elem_id=f"{elem_id_tabname}_{tabname}_controlnet_preprocessor_dropdown",
            )
            self.trigger_preprocessor = ToolButton(
                value=ControlNetUiGroup.trigger_symbol,
                visible=not self.is_img2img,
                elem_id=f"{elem_id_tabname}_{tabname}_controlnet_trigger_preprocessor",
                elem_classes=["cnet-run-preprocessor"],
                tooltip=ControlNetUiGroup.tooltips[ControlNetUiGroup.trigger_symbol],
            )
            # the choices follow the family of the loaded checkpoint, the picked model can fall out of them
            self.model = gr.Dropdown(
                global_state.get_family_controlnet_names(),
                label=f"Model",
                value=self.default_unit.model,
                elem_id=f"{elem_id_tabname}_{tabname}_controlnet_model_dropdown",
                allow_custom_value=True,
            )
            self.refresh_models = ToolButton(
                value=ControlNetUiGroup.refresh_symbol,
                elem_id=f"{elem_id_tabname}_{tabname}_controlnet_refresh_models",
                tooltip=ControlNetUiGroup.tooltips[ControlNetUiGroup.refresh_symbol],
            )

        with gr.Row(elem_classes=["controlnet_weight_steps", "controlnet_row"]):
            self.weight = gr.Slider(
                label=f"Control Weight",
                value=self.default_unit.weight,
                minimum=0.0,
                maximum=2.0,
                step=0.05,
                elem_id=f"{elem_id_tabname}_{tabname}_controlnet_control_weight_slider",
                elem_classes="controlnet_control_weight_slider",
            )
            self.guidance_start = gr.Slider(
                label="Starting Control Step",
                value=self.default_unit.guidance_start,
                minimum=0.0,
                maximum=1.0,
                interactive=True,
                elem_id=f"{elem_id_tabname}_{tabname}_controlnet_start_control_step_slider",
                elem_classes="controlnet_start_control_step_slider",
            )
            self.guidance_end = gr.Slider(
                label="Ending Control Step",
                value=self.default_unit.guidance_end,
                minimum=0.0,
                maximum=1.0,
                interactive=True,
                elem_id=f"{elem_id_tabname}_{tabname}_controlnet_ending_control_step_slider",
                elem_classes="controlnet_ending_control_step_slider",
            )

        # advanced options
        with gr.Column(visible=False) as self.advanced:
            self.processor_res = gr.Slider(
                label="Preprocessor resolution",
                value=self.default_unit.processor_res,
                minimum=64,
                maximum=2048,
                visible=False,
                interactive=True,
                elem_id=f"{elem_id_tabname}_{tabname}_controlnet_preprocessor_resolution_slider",
            )
            self.threshold_a = gr.Slider(
                label="Threshold A",
                value=self.default_unit.threshold_a,
                minimum=64,
                maximum=1024,
                visible=False,
                interactive=True,
                elem_id=f"{elem_id_tabname}_{tabname}_controlnet_threshold_A_slider",
            )
            self.threshold_b = gr.Slider(
                label="Threshold B",
                value=self.default_unit.threshold_b,
                minimum=64,
                maximum=1024,
                visible=False,
                interactive=True,
                elem_id=f"{elem_id_tabname}_{tabname}_controlnet_threshold_B_slider",
            )

        with gr.Row(elem_classes=["controlnet_extra_control", "controlnet_row"]):
            self.control_mode = gr.Radio(
                choices=[e.value for e in external_code.ControlMode],
                value=self.default_unit.control_mode.value,
                label="Control Mode",
                elem_id=f"{elem_id_tabname}_{tabname}_controlnet_control_mode_radio",
                elem_classes="controlnet_control_mode_radio",
            )
            self.ipa_block_weight_selector = gr.Dropdown(
                choices=list(external_code.ipa_block_weight_presets.keys()),
                label="[SDXL] IP-A Block Weights",
                value=list(external_code.ipa_block_weight_presets.keys())[0],
                elem_id=f"{elem_id_tabname}_{tabname}_ipa_block_weight",
                allow_custom_value=False,
                visible=False,
            )
            self.ipa_block_weight = gr.Textbox(
                label="Weights",
                visible=False,
                value="",
                placeholder="Preset or custom 11XL weights, e.g.: 0,0,0,0, 0.5, 1,1,1,1,1,1",
            )
            self.ipa_block_weight_save_button = ToolButton(
                value="\U0001f4be",
                elem_classes=["cnet-ipa-preset-save"],
                tooltip="Save Custom Preset",
                visible=False,
            )                                               
            
        IPA_CW_PATH = os.path.join("tmp", "ipa_custom_block_weight.txt")
        def toggle_ipa_controlls(choice):
            if choice == "IP-Adapter":
                return gr.update(visible=True)
            else:
                return gr.update(visible=False)
                
        def handle_dropdown_selection(alias):
            if "Custom" not in alias:
                return external_code.ipa_block_weight_presets.get(alias, "")
            else:
                if os.path.exists(IPA_CW_PATH):
                    with open(IPA_CW_PATH, "r") as file:
                        return file.readline().strip()
                else:
                    return ""
                    
        def fn_save_ipa_custom(value):
            os.makedirs(os.path.dirname(IPA_CW_PATH), exist_ok=True)
            with open(IPA_CW_PATH, "w") as file:
                file.write(value)
            return gr.update(value=list(external_code.ipa_block_weight_presets.keys())[-1])
                
        self.type_filter.change(toggle_ipa_controlls, inputs=self.type_filter, outputs=self.ipa_block_weight)
        self.type_filter.change(toggle_ipa_controlls, inputs=self.type_filter, outputs=self.ipa_block_weight_selector)
        self.type_filter.change(toggle_ipa_controlls, inputs=self.type_filter, outputs=self.ipa_block_weight_save_button)                                                                                                                    
        self.ipa_block_weight_selector.change(handle_dropdown_selection,inputs=self.ipa_block_weight_selector,outputs=self.ipa_block_weight)
        self.ipa_block_weight_save_button.click(
            fn=fn_save_ipa_custom,
            inputs=self.ipa_block_weight,
            outputs=self.ipa_block_weight_selector,
            show_progress=False,
        )
            
        self.resize_mode = gr.Radio(
            choices=[e.value for e in external_code.ResizeMode],
            value=self.default_unit.resize_mode.value,
            label="Resize Mode",
            elem_id=f"{elem_id_tabname}_{tabname}_controlnet_resize_mode_radio",
            elem_classes="controlnet_resize_mode_radio",
            visible=not self.is_img2img,
        )

        self.hr_option = gr.Radio(
            choices=[e.value for e in HiResFixOption],
            value=self.default_unit.hr_option.value,
            label="Hires-Fix Option",
            elem_id=f"{elem_id_tabname}_{tabname}_controlnet_hr_option_radio",
            elem_classes="controlnet_hr_option_radio",
            visible=False,
        )
        
        # self.loopback = gr.Checkbox(
        #     label="[Batch Loopback] Automatically send generated images to this ControlNet unit in batch generation",
        #     value=self.default_unit.loopback,
        #     elem_id=f"{elem_id_tabname}_{tabname}_controlnet_automatically_send_generated_images_checkbox",
        #     elem_classes="controlnet_loopback_checkbox",
        #     visible=False,
        # )

        self.preset_panel = ControlNetPresetUI(
            id_prefix=f"{elem_id_tabname}_{tabname}_"
        )

        self.batch_image_dir_state = gr.State("")
        self.output_dir_state = gr.State("")
        unit_args = (
            self.input_mode,
            self.use_preview_as_input,
            self.batch_image_dir,
            self.batch_mask_dir,
            self.batch_input_gallery.input_gallery,
            self.batch_mask_gallery.input_gallery,
            self.multi_inputs_gallery.input_gallery,
            self.generated_image.background,
            self.mask_image.background,
            self.mask_image.foreground,
            self.hr_option,
            self.enabled,
            self.module,
            self.model,
            self.weight,
            self.image.background,
            self.image.foreground,
            self.resize_mode,
            self.processor_res,
            self.threshold_a,
            self.threshold_b,
            self.guidance_start,
            self.guidance_end,
            self.pixel_perfect,
            self.control_mode,
            self.advanced_weighting,
            self.ipa_block_weight,
            self.union_control_type,
        )

        # the field of ControlNetUnit each input fills, in the order of unit_args: the strokes layer of a canvas follows
        # its background
        unit_keys = list(vars(ControlNetUnit()).keys())
        for key in ("mask_image", "image"):
            unit_keys.insert(unit_keys.index(key) + 1, f"{key}_layer")

        unit = gr.State(self.default_unit)
        def create_unit(*args):
            values = dict(zip(unit_keys, args))
            values["generated_image"] = canvas_image(values["generated_image"])
            for key in ("mask_image", "image"):
                values[key] = canvas_image_and_mask(values[key], values.pop(f"{key}_layer"))
            for key in ("batch_input_gallery", "batch_mask_gallery", "multi_inputs_gallery"):
                values[key] = gallery_files(values[key])
            return ControlNetUnit.from_dict(values)

        unit_triggers = []
        for comp in unit_args + (self.dummy_gradio_update_trigger,):
            if comp is None:
                continue
            if hasattr(comp, "change"):
                unit_triggers.append(comp.change)
            elif hasattr(comp, "edit"):
                unit_triggers.append(comp.edit)
            elif hasattr(comp, "click"):
                unit_triggers.append(comp.click)
            elif isinstance(comp, gr.Slider) and hasattr(comp, "release"):
                unit_triggers.append(comp.release)

        if unit_triggers:
            gr.on(
                triggers=unit_triggers,
                fn=create_unit,
                inputs=list(unit_args),
                outputs=unit,
                queue=False,
                show_progress="hidden",
                trigger_mode="always_last",
            )

        if self.unit_accordion is not None and self.enabled is not None:
            def _sync_accordion_to_enabled(acc_val, enabled_val, current_unit):
                target = bool(acc_val)
                if bool(enabled_val) == target and getattr(current_unit, "enabled", None) == target:
                    return gr.skip(), gr.skip()
                updated_unit = copy(current_unit) if isinstance(current_unit, ControlNetUnit) else current_unit
                if isinstance(updated_unit, ControlNetUnit):
                    updated_unit.enabled = target
                return gr.update(value=target), updated_unit

            def _sync_enabled_to_accordion(enabled_val, acc_val):
                target = bool(enabled_val)
                if bool(acc_val) == target:
                    return gr.skip()
                return gr.update(value=target)

            self.unit_accordion.change(
                fn=_sync_accordion_to_enabled,
                inputs=[self.unit_accordion, self.enabled, unit],
                outputs=[self.enabled, unit],
                queue=False,
                show_progress="hidden",
            )
            self.enabled.change(
                fn=_sync_enabled_to_accordion,
                inputs=[self.enabled, self.unit_accordion],
                outputs=[self.unit_accordion],
                queue=False,
                show_progress="hidden",
            )

        self.register_core_callbacks()
        self.ui_initialized = True
        return unit

    def register_send_dimensions(self):
        """Register event handler for send dimension button."""

        def send_dimensions(image):
            def closesteight(num):
                rem = num % 8
                if rem <= 4:
                    return round(num - rem)
                else:
                    return round(num + (8 - rem))

            if image is not None:
                return closesteight(image.shape[1]), closesteight(image.shape[0])
            else:
                return gr.update(), gr.update()

        self.send_dimen_button.click(
            fn=send_dimensions,
            inputs=[self.image.background],
            outputs=[self.width_slider, self.height_slider],
            show_progress=False,
        )

    def register_refresh_all_models(self):
        def refresh_all_models():
            global_state.update_controlnet_filenames()
            return gr.update(
                choices=global_state.get_family_controlnet_names(),
            )

        self.refresh_models.click(
            refresh_all_models,
            outputs=[self.model],
            show_progress=False,
        )

    @staticmethod
    def model_changed(type_filter: str, module: str):
        from modules import sd_models
        from modules_forge import native_pipeline
        preprocessor = global_state.get_preprocessor(module)
        native = native_pipeline.applies(sd_models.model_data.sd_model)
        if preprocessor is not None and not preprocessor.show_control_mode:
            cm_update = gr.update(visible=False, value=external_code.ControlMode.BALANCED.value)
        else:
            cm_update = gr.update(visible=preprocessor is not None and not native)
        return (
            gr.update(choices=global_state.get_filtered_controlnet_names(type_filter)),
            cm_update,
        )

    def register_model_changed(self, settings_json):
        # the settings JSON changes once a checkpoint picked in the quicksettings has loaded
        settings_json.change(
            ControlNetUiGroup.model_changed,
            inputs=[self.type_filter, self.module],
            outputs=[self.model, self.control_mode],
            show_progress=False,
        )

    @staticmethod
    def _active_model_trigger():
        import gradio.context
        root = gradio.context.Context.root_block
        blocks = getattr(root, "blocks", None)
        rev = ControlNetUiGroup.model_revision_trigger
        sj = ControlNetUiGroup.settings_json
        if blocks is not None and sj is not None and getattr(sj, "_id", None) in blocks and (rev is None or getattr(rev, "_id", None) not in blocks):
            return sj
        return rev if rev is not None else sj

    @staticmethod
    def register_all_model_changed(groups, trigger):
        pending = [g for g in groups if not getattr(g, "_model_changed_registered", False)]
        if not pending or trigger is None:
            return
        if len(pending) == 1 and hasattr(pending[0], "register_model_changed"):
            pending[0].register_model_changed(trigger)
            pending[0]._model_changed_registered = True
            return
        inputs = []
        outputs = []
        for g in pending:
            inputs.extend([g.type_filter, g.module])
            outputs.extend([g.model, g.control_mode])
            g._model_changed_registered = True

        def all_models_changed(*args):
            out = []
            for i in range(0, len(args), 2):
                m_upd, cm_upd = ControlNetUiGroup.model_changed(args[i], args[i + 1])
                out.extend([m_upd, cm_upd])
            return tuple(out)

        trigger.change(
            all_models_changed,
            inputs=inputs,
            outputs=outputs,
            show_progress=False,
        )

    def register_build_sliders(self):
        def build_sliders(module: str, pp: bool):

            logger.debug(
                f"Prevent update slider value: {self.prevent_next_n_slider_value_update}"
            )
            logger.debug(f"Build slider for module: {module} - {pp}")

            preprocessor = global_state.get_preprocessor(module)
            from modules import sd_models
            from modules_forge import native_pipeline
            # the control of a native family has one strength for every block: no control modes
            native = native_pipeline.applies(sd_models.model_data.sd_model)

            slider_resolution_kwargs = preprocessor.slider_resolution.gradio_update_kwargs.copy()

            if pp:
                slider_resolution_kwargs['visible'] = False

            if not preprocessor.show_control_mode:
                cm_update = gr.update(visible=False, value=external_code.ControlMode.BALANCED.value)
            else:
                cm_update = gr.update(visible=not native)
            grs = [
                gr.update(**slider_resolution_kwargs),
                gr.update(**preprocessor.slider_1.gradio_update_kwargs.copy()),
                gr.update(**preprocessor.slider_2.gradio_update_kwargs.copy()),
                gr.update(visible=True),
                gr.update(visible=not preprocessor.do_not_need_model),
                gr.update(visible=not preprocessor.do_not_need_model),
                cm_update,
            ]

            return grs

        inputs = [
            self.module,
            self.pixel_perfect,
        ]
        outputs = [
            self.processor_res,
            self.threshold_a,
            self.threshold_b,
            self.advanced,
            self.model,
            self.refresh_models,
            self.control_mode,
        ]
        self.module.change(
            build_sliders, inputs=inputs, outputs=outputs, show_progress=False
        )
        self.pixel_perfect.change(
            build_sliders, inputs=inputs, outputs=outputs, show_progress=False
        )

        def filter_selected(k: str, current_model: str = "None"):
            logger.debug(f"Prevent update {self.prevent_next_n_module_update}")
            logger.debug(f"Switch to control type {k}")

            filtered_preprocessor_list = global_state.get_filtered_preprocessor_names(k)
            filtered_controlnet_names = global_state.get_filtered_controlnet_names(k)
            default_preprocessor = filtered_preprocessor_list[0]
            default_controlnet_name = filtered_controlnet_names[0]

            if k != 'All':
                if len(filtered_preprocessor_list) > 1:
                    default_preprocessor = filtered_preprocessor_list[1]
                if len(filtered_controlnet_names) > 1:
                    non_union = [x for x in filtered_controlnet_names[1:] if 'union' not in x.lower()]
                    default_controlnet_name = (non_union or filtered_controlnet_names[1:])[0]

            chosen_model = (
                current_model
                if k != 'All'
                and current_model
                and 'union' in current_model.lower()
                and current_model in filtered_controlnet_names
                else default_controlnet_name
            )

            if self.prevent_next_n_module_update > 0:
                self.prevent_next_n_module_update -= 1
                return [
                    gr.update(choices=filtered_preprocessor_list),
                    gr.update(choices=filtered_controlnet_names),
                ]
            else:
                return [
                    gr.update(
                        value=default_preprocessor, choices=filtered_preprocessor_list
                    ),
                    gr.update(
                        value=chosen_model, choices=filtered_controlnet_names
                    ),
                ]

        self.type_filter.change(
            fn=filter_selected,
            inputs=[self.type_filter, self.model],
            outputs=[self.module, self.model],
            show_progress=False,
        )

    def register_union_control_type(self):
        def filter_selected(k: str):
            control_type = ControlNetUnionControlType.from_str(k)
            logger.debug(f"Switch to union control type {control_type}")
            return gr.update(value=control_type.value)

        self.type_filter.change(
            fn=filter_selected,
            inputs=[self.type_filter],
            outputs=[self.union_control_type],
            show_progress=False,
        )

    def register_run_annotator(self):
        def run_annotator(background, foreground, module, pres, pthr_a, pthr_b, t2i_w, t2i_h, pp, rm):
            image = canvas_image_and_mask(background, foreground)
            if image is None:
                return (
                    gr.update(visible=True),
                    None,
                    gr.update(),
                    *self.openpose_editor.update(""),
                )

            img = HWC3(image["image"])
            mask = HWC3(image["mask"])

            if not (mask > 5).any():
                mask = None

            preprocessor = global_state.get_preprocessor(module)

            if pp:
                pres = external_code.pixel_perfect_resolution(
                    img,
                    target_H=t2i_h,
                    target_W=t2i_w,
                    resize_mode=external_code.resize_mode_from_value(rm),
                )

            class JsonAcceptor:
                def __init__(self) -> None:
                    self.value = ""

                def accept(self, json_dict: dict) -> None:
                    self.value = json.dumps(json_dict)

            json_acceptor = JsonAcceptor()

            pres = global_state.resolve_resolution(preprocessor, pres)
            logger.info(f"Preview Resolution = {pres}")

            def is_openpose(module: str):
                return "openpose" in module

            # Only openpose preprocessor returns a JSON output, pass json_acceptor
            # only when a JSON output is expected. This will make preprocessor cache
            # work for all other preprocessors other than openpose ones. JSON acceptor
            # instance are different every call, which means cache will never take
            # effect.
            # TODO: Maybe we should let `preprocessor` return a Dict to alleviate this issue?
            # This requires changing all callsites though.
            result = preprocessor(
                input_image=img,
                resolution=pres,
                slider_1=pthr_a,
                slider_2=pthr_b,
                input_mask=mask,
                json_pose_callback=json_acceptor.accept
                if is_openpose(module)
                else None,
            )

            is_image = judge_image_type(result)

            if not is_image:
                result = img

            result = external_code.visualize_inpaint_mask(result)
            return (
                # `generated_image` canvas and its background
                gr.update(visible=True),
                result,
                # preprocessor_preview
                gr.update(value=True),
                # openpose editor
                *self.openpose_editor.update(json_acceptor.value),
            )

        self.trigger_preprocessor.click(
            fn=run_annotator,
            inputs=[
                self.image.background,
                self.image.foreground,
                self.module,
                self.processor_res,
                self.threshold_a,
                self.threshold_b,
                self.width_slider,
                self.height_slider,
                self.pixel_perfect,
                self.resize_mode,
            ],
            outputs=[
                self.generated_image.block,
                self.generated_image.background,
                self.preprocessor_preview,
                *self.openpose_editor.outputs(),
            ],
        )

    def register_shift_preview(self):
        def shift_preview(is_on):
            return (
                # generated_image
                gr.update() if is_on else gr.update(value=None),
                # generated_image_group
                gr.update(visible=is_on),
                # use_preview_as_input,
                gr.update(visible=False),  # Now this is automatically managed
                # download_pose_link
                gr.update() if is_on else gr.update(value=None),
                # modal edit button
                gr.update() if is_on else gr.update(visible=False),
            )

        self.preprocessor_preview.change(
            fn=shift_preview,
            inputs=[self.preprocessor_preview],
            outputs=[
                self.generated_image.background,
                self.generated_image_group,
                self.use_preview_as_input,
                self.openpose_editor.download_link,
                self.openpose_editor.modal,
            ],
            show_progress=False,
        )

    def register_create_canvas(self):
        self.open_new_canvas_button.click(
            lambda: gr.update(visible=True),
            inputs=None,
            outputs=self.create_canvas,
            show_progress=False,
        )
        self.canvas_cancel_button.click(
            lambda: gr.update(visible=False),
            inputs=None,
            outputs=self.create_canvas,
            show_progress=False,
        )

        def fn_canvas(h, w):
            return np.zeros(shape=(h, w, 3), dtype=np.uint8), gr.update(
                visible=False
            )

        self.canvas_create_button.click(
            fn=fn_canvas,
            inputs=[self.canvas_height, self.canvas_width],
            outputs=[self.image.background, self.create_canvas],
            show_progress=False,
        )

    def register_img2img_same_input(self):
        def fn_same_checked(x):
            return [
                gr.update(value=None),
                gr.update(value=None),
                gr.update(value=False, visible=x),
            ] + [gr.update(visible=x)] * 3

        self.upload_independent_img_in_img2img.change(
            fn_same_checked,
            inputs=self.upload_independent_img_in_img2img,
            outputs=[
                self.image.background,
                self.batch_image_dir,
                self.preprocessor_preview,
                self.image_upload_panel,
                self.trigger_preprocessor,
                self.resize_mode,
            ],
            show_progress=False,
        )

    def register_shift_crop_input_image(self):
        return

    def register_shift_hr_options(self):
        ControlNetUiGroup.a1111_context.txt2img_enable_hr.change(
            fn=lambda checked: gr.update(visible=checked),
            inputs=[ControlNetUiGroup.a1111_context.txt2img_enable_hr],
            outputs=[self.hr_option],
            show_progress=False,
        )

    def register_shift_upload_mask(self):
        """Controls whether the upload mask input should be visible."""
        def on_checkbox_click(checked: bool, canvas_height: int, canvas_width: int):
            if not checked:
                # Clear mask inputs if unchecked.
                return (
                    # Single mask upload.
                    gr.update(visible=False),
                    gr.update(value=None),
                    # Batch mask upload dir.
                    gr.update(value=None, visible=False),
                    # Multi mask upload gallery.
                    gr.update(visible=False),
                    gr.update(value=None)
                )
            else:
                # Init an empty canvas the same size as the generation target.
                empty_canvas = np.zeros(shape=(canvas_height, canvas_width, 3), dtype=np.uint8)
                return (
                    # Single mask upload.
                    gr.update(visible=True),
                    gr.update(value=empty_canvas),
                    # Batch mask upload dir.
                    gr.update(visible=True),
                    # Multi mask upload gallery.
                    gr.update(visible=True),
                    gr.update(),
                )

        self.mask_upload.change(
            fn=on_checkbox_click,
            inputs=[self.mask_upload, self.height_slider, self.width_slider],
            outputs=[
                self.mask_image_group,
                self.mask_image.background,
                self.batch_mask_dir,
                self.batch_mask_gallery.group,
                self.batch_mask_gallery.input_gallery,
            ],
            show_progress=False,
        )

        if self.upload_independent_img_in_img2img is not None:
            self.upload_independent_img_in_img2img.change(
                fn=lambda checked: (
                    # Uncheck `upload_mask` when not using independent input.
                    gr.update(visible=False, value=False)
                    if not checked
                    else gr.update(visible=True)
                ),
                inputs=[self.upload_independent_img_in_img2img],
                outputs=[self.mask_upload],
                show_progress=False,
            )

    def register_sync_batch_dir(self):
        def determine_batch_dir(batch_dir, fallback_dir, fallback_fallback_dir):
            if batch_dir:
                return batch_dir
            elif fallback_dir:
                return fallback_dir
            else:
                return fallback_fallback_dir

        batch_dirs = [
            self.batch_image_dir,
            ControlNetUiGroup.global_batch_input_dir,
            ControlNetUiGroup.a1111_context.img2img_batch_input_dir,
        ]
        for batch_dir_comp in batch_dirs:
            subscriber = getattr(batch_dir_comp, "blur", None)
            if subscriber is None:
                continue
            subscriber(
                fn=determine_batch_dir,
                inputs=batch_dirs,
                outputs=[self.batch_image_dir_state],
                queue=False,
            )

        ControlNetUiGroup.a1111_context.img2img_batch_output_dir.blur(
            fn=lambda a: a,
            inputs=[ControlNetUiGroup.a1111_context.img2img_batch_output_dir],
            outputs=[self.output_dir_state],
            queue=False,
        )

    def register_clear_preview(self):
        def clear_preview(x):
            if x:
                logger.info("Preview as input is cancelled.")
            return gr.update(value=False), gr.update(value=None)

        triggers = []
        for comp in (
            self.pixel_perfect,
            self.module,
            self.image.background,
            self.image.foreground,
            self.processor_res,
            self.threshold_a,
            self.threshold_b,
            self.upload_independent_img_in_img2img,
        ):
            if comp is None:
                continue
            if hasattr(comp, "edit"):
                triggers.append(comp.edit)
            elif hasattr(comp, "click"):
                triggers.append(comp.click)
            elif isinstance(comp, gr.Slider) and hasattr(comp, "release"):
                triggers.append(comp.release)
            elif hasattr(comp, "change"):
                triggers.append(comp.change)
            if hasattr(comp, "clear"):
                triggers.append(comp.clear)

        if triggers:
            gr.on(
                triggers=triggers,
                fn=clear_preview,
                inputs=self.use_preview_as_input,
                outputs=[self.use_preview_as_input, self.generated_image.background],
                queue=False,
                show_progress="hidden",
                trigger_mode="always_last",
            )

    def register_multi_images_upload(self):
        """Register callbacks on merge tab multiple images upload."""
        trigger_dict = dict(
            fn=lambda n: gr.update(value=n + 1),
            inputs=[self.dummy_gradio_update_trigger],
            outputs=[self.dummy_gradio_update_trigger],
        )
        self.batch_input_gallery.register_callbacks(change_trigger=trigger_dict)
        self.batch_mask_gallery.register_callbacks(change_trigger=trigger_dict)
        self.multi_inputs_gallery.register_callbacks(change_trigger=trigger_dict)

    def register_core_callbacks(self):
        """Register core callbacks that only involves gradio components defined
        within this ui group."""
        self.register_refresh_all_models()
        self.register_build_sliders()
        self.register_shift_preview()
        self.register_create_canvas()
        self.register_clear_preview()
        self.register_multi_images_upload()
        self.register_union_control_type()
        self.openpose_editor.register_callbacks(
            self.generated_image.background,
            self.use_preview_as_input,
            self.model,
        )
        assert self.type_filter is not None
        self.preset_panel.register_callbacks(
            self,
            self.type_filter,
            *[
                getattr(self, key)
                for key in external_code.ControlNetUnit.infotext_fields()
            ],
        )
        if self.is_img2img:
            self.register_img2img_same_input()

    def register_callbacks(self):
        """Register callbacks that involves A1111 context gradio components."""
        # Prevent infinite recursion.
        if self.callbacks_registered:
            return

        self.callbacks_registered = True
        if self.width_slider is not None and self.height_slider is not None:
            self.register_send_dimensions()
        self.register_run_annotator()
        self.register_sync_batch_dir()
        self.register_shift_upload_mask()
        if self.is_img2img:
            self.register_shift_crop_input_image()
        elif not self.media:
            self.register_shift_hr_options()

    @staticmethod
    def register_input_mode_sync(ui_groups: List["ControlNetUiGroup"]):
        """
        - ui_group.input_mode should be updated when user switch tabs.
        - Loopback checkbox should only be visible if at least one ControlNet unit
        is set to batch mode.

        Argument:
            ui_groups: All ControlNetUiGroup instances defined in current Script context.

        Returns:
            None
        """
        if not ui_groups:
            return

        for ui_group in ui_groups:
            batch_fn = lambda: InputMode.BATCH
            batch_upload_fn = lambda: InputMode.BATCH_UPLOAD
            simple_fn = lambda: InputMode.SIMPLE
            merge_fn = lambda: InputMode.MERGE
            for input_tab, fn in (
                (ui_group.upload_tab, simple_fn),
                (ui_group.batch_tab, batch_fn),
                (ui_group.batch_upload_tab, batch_upload_fn),
                (ui_group.multi_inputs_upload_tab, merge_fn),
            ):
                # Sync input_mode.
                input_tab.select(
                    fn=fn,
                    inputs=[],
                    outputs=[ui_group.input_mode],
                    show_progress=False,
                )

    @staticmethod
    def reset():
        ControlNetUiGroup.a1111_context = A1111Context()
        ControlNetUiGroup.all_ui_groups = []
        ControlNetUiGroup.settings_json = None
        ControlNetUiGroup.model_revision_trigger = None

    @staticmethod
    def try_register_all_callbacks():
        # All A1111 components ControlNet units care about are all registered.
        if not ControlNetUiGroup.a1111_context.ui_initialized:
            return
        unit_count = shared.opts.data.get("control_net_unit_count", 3)
        all_unit_count = unit_count * 2  # txt2img + img2img.
        groups = [g for g in ControlNetUiGroup.all_ui_groups if getattr(g, "tabname", None) not in scripts.MEDIA_TABS]
        if (
            all_unit_count == len(groups)
            and all(
                g.ui_initialized and (not g.callbacks_registered)
                for g in groups
            )
        ):
            for ui_group in groups:
                ui_group.register_callbacks()

            ControlNetUiGroup.register_input_mode_sync(
                [g for g in groups if g.is_img2img]
            )
            ControlNetUiGroup.register_input_mode_sync(
                [g for g in groups if not g.is_img2img]
            )
            trigger = ControlNetUiGroup._active_model_trigger()
            if trigger is not None:
                ControlNetUiGroup.register_all_model_changed(groups, trigger)
            logger.info("ControlNet UI callback registered.")

        # the units of a media tab, built after img2img, once that tab has its own components
        for tabname in scripts.MEDIA_TABS:
            groups = [g for g in ControlNetUiGroup.all_ui_groups if getattr(g, "tabname", None) == tabname]
            if (
                groups
                and ControlNetUiGroup.a1111_context.media_ready(tabname)
                and unit_count == len(groups)
                and all(g.ui_initialized and (not g.callbacks_registered) for g in groups)
            ):
                for ui_group in groups:
                    ui_group.register_callbacks()
                trigger = ControlNetUiGroup._active_model_trigger()
                if trigger is not None:
                    ControlNetUiGroup.register_all_model_changed(groups, trigger)
                ControlNetUiGroup.register_input_mode_sync(groups)
                logger.info(f"ControlNet UI callback registered for the {tabname} tab.")

    @staticmethod
    def on_after_component(component, **_kwargs):
        """Register the A1111 component."""
        if getattr(component, "elem_id", None) == "img2img_batch_inpaint_mask_dir":
            ControlNetUiGroup.global_batch_input_dir.render()
            return

        ControlNetUiGroup.a1111_context.set_component(component)
        ControlNetUiGroup.try_register_all_callbacks()
        elem_id = getattr(component, "elem_id", None)
        if elem_id == "model_revision_token":
            ControlNetUiGroup.model_revision_trigger = component
            ControlNetUiGroup.register_all_model_changed(ControlNetUiGroup.all_ui_groups, component)
        elif elem_id == "settings_json":
            ControlNetUiGroup.settings_json = component
            if ControlNetUiGroup._active_model_trigger() is component:
                ControlNetUiGroup.register_all_model_changed(ControlNetUiGroup.all_ui_groups, component)
