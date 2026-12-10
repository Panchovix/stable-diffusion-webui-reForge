import comfy.model_base
import comfy.model_sampling
import torch

class AltRescaleCFG:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": { "model": ("MODEL",),
                              "multiplier": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.01}),
                              }}
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"

    CATEGORY = "advanced/model"

    def patch(self, model, multiplier):
        model_sampling = model.get_model_object("model_sampling")
        is_flow = isinstance(model_sampling, comfy.model_sampling.CONST)

        def rescale_cfg(args):
            x_orig = args["input"]
            cond_scale = args["cond_scale"]

            if is_flow:
                x_0_cond = args["cond_denoised"]
                x_0_uncond = args["uncond_denoised"]
                x_0_cfg = x_0_uncond + cond_scale * (x_0_cond - x_0_uncond)
                dims = tuple(range(1, x_0_cond.ndim))
                ro_pos = torch.std(x_0_cond, dim=dims, keepdim=True)
                ro_cfg = torch.std(x_0_cfg, dim=dims, keepdim=True).clamp(min=1e-8)
                ratio = ro_pos / ro_cfg
                x_0_rescaled = x_0_cfg * ratio
                weight = multiplier * (1.0 - ratio ** 2)
                x_0_final = weight * x_0_rescaled + (1.0 - weight) * x_0_cfg
                return x_orig - x_0_final

            cond = args["cond"]
            uncond = args["uncond"]
            sigma = args["sigma"]
            sigma = sigma.view(sigma.shape[:1] + (1,) * (cond.ndim - 1))

            #rescale cfg has to be done on v-pred model output
            x = x_orig / (sigma * sigma + 1.0)
            cond = ((x - (x_orig - cond)) * (sigma ** 2 + 1.0) ** 0.5) / (sigma)
            uncond = ((x - (x_orig - uncond)) * (sigma ** 2 + 1.0) ** 0.5) / (sigma)

            #rescalecfg
            x_cfg = uncond + cond_scale * (cond - uncond)
            dims = tuple(range(1, cond.ndim))
            ro_pos = torch.std(cond, dim=dims, keepdim=True)
            ro_cfg = torch.std(x_cfg, dim=dims, keepdim=True).clamp(min=1e-8)

            ratio = ro_pos / ro_cfg
            x_rescaled = x_cfg * ratio # ro_rescaled = ro_pos when mult is 1, but we only need this behavior when ro_cfg >>> ro_pos
            weight = multiplier * (1.0 - ratio ** 2)
            x_final = weight * x_rescaled + (1.0 - weight) * x_cfg

            return x_orig - (x - x_final * sigma / (sigma * sigma + 1.0) ** 0.5)

        m = model.clone()
        m.set_model_sampler_cfg_function(rescale_cfg)
        return (m, )

NODE_CLASS_MAPPINGS = {
    "AltRescaleCFG": AltRescaleCFG,
}