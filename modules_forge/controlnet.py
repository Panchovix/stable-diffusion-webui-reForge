import torch

from modules_forge import block_modifiers


def apply_controlnet_advanced(
        unet,
        controlnet,
        image_bchw,
        strength,
        start_percent,
        end_percent,
        positive_advanced_weighting=None,
        negative_advanced_weighting=None,
        advanced_frame_weighting=None,
        advanced_sigma_weighting=None,
        advanced_mask_weighting=None
):
    """

    # positive_advanced_weighting or negative_advanced_weighting

    Unet has input, middle, output blocks, and we can give different weights to each layers in all blocks.
    Below is an example for stronger control in middle block.
    This is helpful for some high-res fix passes.

        positive_advanced_weighting = {
            'input': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
            'middle': [1.0],
            'output': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
        }
        negative_advanced_weighting = {
            'input': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
            'middle': [1.0],
            'output': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
        }

    # advanced_frame_weighting

    The advanced_frame_weighting is a weight applied to each image in a batch.
    The length of this list must be same with batch size
    For example, if batch size is 5, you can use advanced_frame_weighting = [0, 0.25, 0.5, 0.75, 1.0]
    If you view the 5 images as 5 frames in a video, this will lead to progressively stronger control over time.

    # advanced_sigma_weighting

    The advanced_sigma_weighting allows you to dynamically compute control
    weights given diffusion timestep (sigma).
    For example below code can softly make beginning steps stronger than ending steps.

        sigma_max = unet.model.model_sampling.sigma_max
        sigma_min = unet.model.model_sampling.sigma_min
        advanced_sigma_weighting = lambda s: (s - sigma_min) / (sigma_max - sigma_min)

    # advanced_mask_weighting

    A mask can be applied to control signals.
    This should be a tensor with shape B 1 H W where the H and W can be arbitrary.
    This mask will be resized automatically to match the shape of all injection layers.

    """

    cnet = controlnet.copy().set_cond_hint(image_bchw, strength, (start_percent, end_percent))
    cnet.positive_advanced_weighting = positive_advanced_weighting
    cnet.negative_advanced_weighting = negative_advanced_weighting
    cnet.advanced_frame_weighting = advanced_frame_weighting
    cnet.advanced_sigma_weighting = advanced_sigma_weighting
    if advanced_mask_weighting is not None:
        assert isinstance(advanced_mask_weighting, torch.Tensor)
        B, C, H, W = advanced_mask_weighting.shape
        assert B > 0 and C == 1 and H > 0 and W > 0
    cnet.advanced_mask_weighting = advanced_mask_weighting
    m = unet.clone()
    m.add_patched_controlnet(HookedControl(cnet))
    return m


def merge_previous_control(out, control_prev):
    if control_prev is not None:
        for x in ['input', 'middle', 'output']:
            o = out[x]
            for i in range(len(control_prev[x])):
                prev_val = control_prev[x][i]
                if i >= len(o):
                    o.append(prev_val)
                elif prev_val is not None:
                    if o[i] is None:
                        o[i] = prev_val
                    else:
                        o[i] = prev_val + o[i]
    return out


class ControlModelFunction:
    def __init__(self, wrapper, model, inner_model):
        self.wrapper = wrapper
        self.model = model
        self.inner_model = inner_model
        self.dtype = inner_model.dtype

    def __call__(self, x, hint, timesteps, context, y=None, **kwargs):
        return self.wrapper(x=x, hint=hint, timesteps=timesteps, context=context, y=y, model=self.model, inner_model=self.inner_model, **kwargs)


class HookedControl:
    def __init__(self, control):
        self.control = control
        self.previous_controlnet = None

    def __getattr__(self, name):
        if name == 'control':
            raise AttributeError(name)
        return getattr(self.control, name)

    def set_previous_controlnet(self, controlnet):
        self.previous_controlnet = controlnet
        return self

    def pre_run(self, model, percent_to_timestep_function):
        self.control.pre_run(model, percent_to_timestep_function)

    def cleanup(self):
        self.control.cleanup()

    def get_models(self):
        previous = [] if self.previous_controlnet is None else self.previous_controlnet.get_models()
        return previous + self.control.get_models()

    def inference_memory_requirements(self, dtype):
        previous = 0 if self.previous_controlnet is None else self.previous_controlnet.inference_memory_requirements(dtype)
        return previous + self.control.inference_memory_requirements(dtype)

    def get_control(self, x_noisy, t, cond, batched_number, transformer_options):
        control_prev = None
        if self.previous_controlnet is not None:
            control_prev = self.previous_controlnet.get_control(x_noisy, t, cond, batched_number, transformer_options)

        transformer_options = dict(transformer_options)
        block_modifiers.cond_marks(transformer_options)
        cond = dict(cond, transformer_options=transformer_options)
        for modifier in transformer_options.get('controlnet_conditioning_modifiers', []):
            x_noisy, t, cond, batched_number = modifier(self.control, x_noisy, t, cond, batched_number)

        wrapper = transformer_options.get('controlnet_model_function_wrapper', None)
        inner_model = getattr(self.control, 'control_model', None)
        if wrapper is not None and inner_model is not None:
            self.control.control_model = ControlModelFunction(wrapper, self.control, inner_model)
        try:
            control = self.control.get_control(x_noisy, t, cond, batched_number, transformer_options)
        finally:
            if wrapper is not None and inner_model is not None:
                self.control.control_model = inner_model

        if control is None:
            return control_prev
        return merge_previous_control(control, control_prev)
