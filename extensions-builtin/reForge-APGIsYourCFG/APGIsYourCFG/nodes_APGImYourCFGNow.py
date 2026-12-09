import torch
import comfy.model_sampling


def project(v0: torch.Tensor, v1: torch.Tensor):
    dtype = v0.dtype
    dims = tuple(range(1, v1.ndim)) or (-1,)
    v1_norm = torch.nn.functional.normalize(v1.float(), dim=dims)
    v0_f = v0.float()
    v0_parallel = (v0_f * v1_norm).sum(dim=dims, keepdim=True) * v1_norm
    v0_orthogonal = v0_f - v0_parallel
    return v0_parallel.to(dtype), v0_orthogonal.to(dtype)


class MomentumBuffer:
    def __init__(self, momentum: float):
        self.momentum = momentum
        self.running_average = 0

    def update(self, update_value: torch.Tensor):
        if not torch.is_tensor(self.running_average):
            self.running_average = update_value
        else:
            self.running_average = update_value + self.momentum * self.running_average


def _sigma_progress(model_sampling, sigma: torch.Tensor) -> float:
    sigma_val = float(sigma[0].item()) if torch.is_tensor(sigma) else float(sigma)
    if isinstance(model_sampling, comfy.model_sampling.CONST):
        s_min = float(getattr(model_sampling, "sigma_min", 0.0))
        s_max = float(getattr(model_sampling, "sigma_max", 1.0))
        span = max(s_max - s_min, 1e-8)
        return max(0.0, min(1.0, 1.0 - (sigma_val - s_min) / span))
    t = float(model_sampling.timestep(sigma)[0].item())
    return max(0.0, min(1.0, (999.0 - t) / 999.0))


def normalized_guidance(
    pred_cond: torch.Tensor,
    pred_uncond: torch.Tensor,
    guidance_scale: float,
    momentum_buffer: MomentumBuffer = None,
    eta: float = 1.0,
    norm_threshold: float = 0.0,
):
    diff = pred_cond - pred_uncond
    if momentum_buffer is not None:
        momentum_buffer.update(diff)
        diff = momentum_buffer.running_average
    if norm_threshold > 0:
        dims = tuple(range(1, diff.ndim)) or (-1,)
        diff_norm = diff.float().norm(p=2, dim=dims, keepdim=True).clamp_min(1e-8)
        scale_factor = torch.minimum(torch.ones_like(diff_norm), norm_threshold / diff_norm).to(diff.dtype)
        diff = diff * scale_factor
    diff_parallel, diff_orthogonal = project(diff, pred_cond)
    normalized_update = diff_orthogonal + eta * diff_parallel
    return pred_cond + (guidance_scale - 1.0) * normalized_update


class APG_ImYourCFGNow:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "momentum": ("FLOAT", {"default": 0.0, "min": -5.0, "max": 1.0, "step": 0.01, "round": 0.001}),
                "adaptive_momentum": ("FLOAT", {"default": 0.0, "min": -2.5, "max": 2.5, "step": 0.001, "round": 0.001}),
                "norm_threshold": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 50.0, "step": 0.1, "round": 0.01}),
                "eta": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01, "round": 0.01}),
                "guidance_limiter": ("BOOLEAN", {"default": False}),
                "guidance_sigma_start": ("FLOAT", {"default": 5.42, "min": -1.0, "max": 10000.0, "step": 0.01, "round": False}),
                "guidance_sigma_end": ("FLOAT", {"default": 0.28, "min": -1.0, "max": 10000.0, "step": 0.01, "round": False}),
                "print_data": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model/sampling/custom"

    def patch(
        self,
        model,
        momentum: float = 0.0,
        adaptive_momentum: float = 0.0,
        norm_threshold: float = 5.0,
        eta: float = 1.0,
        guidance_limiter: bool = False,
        guidance_sigma_start: float = 5.42,
        guidance_sigma_end: float = 0.28,
        print_data: bool = False,
        apply_apg: bool = True,
    ):
        running_avg = 0
        prev_sigma = None

        def pre_cfg_function(args):
            nonlocal running_avg, prev_sigma

            conds_out = args["conds_out"]
            if len(conds_out) == 1:
                return conds_out

            cond = conds_out[0]
            uncond = conds_out[1]
            sigma = args["sigma"]
            sigma_val = float(sigma[0].item()) if torch.is_tensor(sigma) else float(sigma[0])
            cond_scale = float(args["cond_scale"])

            if guidance_limiter:
                if (guidance_sigma_start >= 0 and sigma_val > guidance_sigma_start) or (
                    guidance_sigma_end >= 0 and sigma_val <= guidance_sigma_end
                ):
                    if print_data:
                        print(f" guidance limiter active (sigma: {sigma_val})")
                    if abs(cond_scale) > 1e-6:
                        bypass_cond = uncond + (cond - uncond) / cond_scale
                    else:
                        bypass_cond = uncond
                    return [bypass_cond, uncond] + list(conds_out[2:])

            if not apply_apg:
                return conds_out

            if (
                prev_sigma is not None and sigma_val > prev_sigma
            ) or (
                torch.is_tensor(running_avg) and running_avg.shape != cond.shape
            ):
                running_avg = 0
            prev_sigma = sigma_val

            guidance = cond - uncond

            eff_momentum = momentum
            if momentum != 0 and adaptive_momentum > 0:
                progress = _sigma_progress(args["model"].model_sampling, sigma) * 1000.0
                if momentum < 0:
                    eff_momentum = min(0.0, momentum + (-momentum) * (adaptive_momentum ** 4) * progress)
                else:
                    eff_momentum = max(0.0, momentum - momentum * (adaptive_momentum ** 4) * progress)

            if eff_momentum != 0:
                if not torch.is_tensor(running_avg):
                    running_avg = guidance
                else:
                    running_avg = eff_momentum * running_avg + guidance
                guidance = running_avg

            if norm_threshold > 0:
                dims = tuple(range(1, guidance.ndim)) or (-1,)
                guidance_norm = guidance.float().norm(p=2, dim=dims, keepdim=True).clamp_min(1e-8)
                scale = torch.minimum(torch.ones_like(guidance_norm), norm_threshold / guidance_norm).to(guidance.dtype)
                guidance = guidance * scale

            guidance_parallel, guidance_orthogonal = project(guidance, cond)
            modified_guidance = guidance_orthogonal + eta * guidance_parallel

            if abs(cond_scale) > 1e-6:
                modified_cond = uncond + ((cond - uncond) + (cond_scale - 1.0) * modified_guidance) / cond_scale
            else:
                modified_cond = uncond + modified_guidance

            return [modified_cond, uncond] + list(conds_out[2:])

        m = model.clone()
        m.set_model_sampler_pre_cfg_function(pre_cfg_function)
        return (m,)


NODE_CLASS_MAPPINGS = {
    "APG_ImYourCFGNow": APG_ImYourCFGNow,
}
