# https://github.com/mcmonkeyprojects/sd-dynamic-thresholding

import comfy.model_sampling
from lib_dynamic_thresholding.dynthres_core import DynThresh


def _normalized_step(model_sampling, sigma, max_steps=1000):
    sigma_val = float(sigma[0].item()) if hasattr(sigma, "item") else float(sigma[0])
    if isinstance(model_sampling, comfy.model_sampling.CONST):
        s_min = float(getattr(model_sampling, "sigma_min", 0.0))
        s_max = float(getattr(model_sampling, "sigma_max", 1.0))
        span = max(s_max - s_min, 1e-8)
        frac = max(0.0, min(1.0, 1.0 - (sigma_val - s_min) / span))
    else:
        time_step = float(model_sampling.timestep(sigma)[0].item())
        frac = max(0.0, min(1.0, (999.0 - time_step) / 999.0))
    return frac * (max_steps - 1)


class DynamicThresholdingComfyNode:

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "mimic_scale": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 100.0, "step": 0.5}),
                "threshold_percentile": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "mimic_mode": (DynThresh.Modes, ),
                "mimic_scale_min": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100.0, "step": 0.5}),
                "cfg_mode": (DynThresh.Modes, ),
                "cfg_scale_min": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100.0, "step": 0.5}),
                "sched_val": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.01}),
                "separate_feature_channels": (["enable", "disable"], ),
                "scaling_startpoint": (DynThresh.Startpoints, ),
                "variability_measure": (DynThresh.Variabilities, ),
                "interpolate_phi": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "advanced/mcmonkey"

    def patch(self, model, mimic_scale, threshold_percentile, mimic_mode, mimic_scale_min, cfg_mode, cfg_scale_min, sched_val, separate_feature_channels, scaling_startpoint, variability_measure, interpolate_phi):
        dynamic_thresh = DynThresh(mimic_scale, threshold_percentile, mimic_mode, mimic_scale_min, cfg_mode, cfg_scale_min, sched_val, 0, 999, separate_feature_channels == "enable", scaling_startpoint, variability_measure, interpolate_phi)

        def sampler_dyn_thresh(args):
            input = args["input"]
            cond = input - args["cond"]
            uncond = input - args["uncond"]
            cond_scale = args["cond_scale"]
            ms = args["model"].model_sampling if hasattr(args.get("model"), "model_sampling") else model.model.model_sampling
            dynamic_thresh.step = _normalized_step(ms, args["sigma"])

            if cond_scale == mimic_scale and mimic_mode == "Constant" and cfg_mode == "Constant":
                return input - (uncond + (cond - uncond) * cond_scale)
            return input - dynamic_thresh.dynthresh(cond, uncond, cond_scale, None)

        m = model.clone()
        m.set_model_sampler_cfg_function(sampler_dyn_thresh)
        return (m, )


class DynamicThresholdingSimpleComfyNode:

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "mimic_scale": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 100.0, "step": 0.5}),
                "threshold_percentile": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "advanced/mcmonkey"

    def patch(self, model, mimic_scale, threshold_percentile):
        dynamic_thresh = DynThresh(mimic_scale, threshold_percentile, "Constant", 0, "Constant", 0, 0, 0, 999, False, "MEAN", "AD", 1)

        def sampler_dyn_thresh(args):
            input = args["input"]
            cond = input - args["cond"]
            uncond = input - args["uncond"]
            cond_scale = args["cond_scale"]
            ms = args["model"].model_sampling if hasattr(args.get("model"), "model_sampling") else model.model.model_sampling
            dynamic_thresh.step = _normalized_step(ms, args["sigma"])

            if cond_scale == mimic_scale:
                return input - (uncond + (cond - uncond) * cond_scale)
            return input - dynamic_thresh.dynthresh(cond, uncond, cond_scale, None)

        m = model.clone()
        m.set_model_sampler_cfg_function(sampler_dyn_thresh)
        return (m, )
