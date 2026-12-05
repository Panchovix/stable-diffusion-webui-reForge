import os
import weakref
from comfy.controlnet import load_t2i_adapter, load_controlnet_state_dict
from modules_forge.controlnet import apply_controlnet_advanced
from modules_forge.shared import add_supported_control_model
from modules_forge import model_index


class ControlModelPatcher:
    @staticmethod
    def try_build_from_state_dict(state_dict, ckpt_path):
        return None

    def __init__(self, model_patcher=None):
        self.model_patcher = model_patcher
        self.strength = 1.0
        self.start_percent = 0.0
        self.end_percent = 1.0
        self.positive_advanced_weighting = None
        self.negative_advanced_weighting = None
        self.advanced_frame_weighting = None
        self.advanced_sigma_weighting = None
        self.advanced_mask_weighting = None

    def process_after_running_preprocessors(self, process, params, *args, **kwargs):
        return

    def process_before_every_sampling(self, process, cond, mask, *args, **kwargs):
        return

    def process_after_every_sampling(self, process, params, *args, **kwargs):
        return

class ControlNetPatcher(ControlModelPatcher):
    @staticmethod
    def try_build_from_state_dict(controlnet_data, ckpt_path):
        kind = model_index.control_kind(controlnet_data)
        if kind is not None:
            # comfy.controlnet.load_controlnet takes the global average pooling from the name the same way
            filename = os.path.splitext(ckpt_path)[0]
            # a Diff ControlNet adds the weights of the loaded checkpoint, without LoRAs, to its own, as DiffControlNetLoader does
            model = None
            if 'difference' in controlnet_data:
                from modules import shared
                model = shared.sd_model.forge_objects_original.unet
            control = load_controlnet_state_dict(controlnet_data, model=model, model_options={'global_average_pooling': True} if filename.endswith(("_shuffle", "_shuffle_fp16")) else {})
            if control is None:
                return None
            if getattr(control, 'control_model', None) is not None:
                # the InstantID modifier of IPAdapterPlus.py finds its ControlNet by this name
                control.control_model.model_file_name = os.path.basename(ckpt_path)
            patcher = ControlNetPatcher(control)
            if model is not None:
                patcher.diff_base = weakref.ref(model.model)
            return patcher

        net = load_t2i_adapter(controlnet_data)
        if net is None:
            return None
        return ControlNetPatcher(net)

    def __init__(self, model_patcher):
        super().__init__(model_patcher)
        self.strength = 1.0
        self.start_percent = 0.0
        self.end_percent = 1.0
        self.positive_advanced_weighting = None
        self.negative_advanced_weighting = None
        self.advanced_frame_weighting = None
        self.advanced_sigma_weighting = None
        self.advanced_mask_weighting = None
        self.control_type = None
        self.diff_base = None

    def diff_base_changed(self, unet):
        # a Diff ControlNet holds the weights of the UNet it loaded with
        return self.diff_base is not None and self.diff_base() is not unet.model

    def is_union(self):
        # a union cldm (xinsir union and promax) has the task embedding that control_type indexes, a union Flux InstantX
        # ControlNet the mode embedder
        control_model = getattr(self.model_patcher, 'control_model', None)
        return getattr(control_model, 'task_embedding', None) is not None or getattr(control_model, 'controlnet_mode_embedder', None) is not None

    def process_before_every_sampling(self, process, cond, mask, *args, **kwargs):
        unet = process.sd_model.forge_objects.unet
        unet = apply_controlnet_advanced(
            unet=unet,
            controlnet=self.model_patcher,
            image_bchw=cond,
            strength=self.strength,
            start_percent=self.start_percent,
            end_percent=self.end_percent,
            positive_advanced_weighting=self.positive_advanced_weighting,
            negative_advanced_weighting=self.negative_advanced_weighting,
            advanced_frame_weighting=self.advanced_frame_weighting,
            advanced_sigma_weighting=self.advanced_sigma_weighting,
            advanced_mask_weighting=self.advanced_mask_weighting,
            control_type=self.control_type
        )
        process.sd_model.forge_objects.unet = unet
        return

    def process_after_every_sampling(self, process, params, *args, **kwargs):
        return

    def process_after_running_preprocessors(self, process, params, *args, **kwargs):
        return
    
add_supported_control_model(ControlNetPatcher)


class ModelPatchPatcher(ControlModelPatcher):
    # a model patch of comfy_recipes.model_patch: the native pipeline applies it to the model with its recipe
    def __init__(self, model_patcher, recipe):
        super().__init__(model_patcher)
        self.recipe = recipe

    def process_before_every_sampling(self, process, cond, mask, *args, **kwargs):
        raise ValueError(f'a model patch of the {self.recipe} recipe applies only on a native family')
