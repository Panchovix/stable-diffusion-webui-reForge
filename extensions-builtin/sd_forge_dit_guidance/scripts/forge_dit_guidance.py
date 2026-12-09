import re

import gradio as gr
import torch

import comfy.model_patcher
import comfy.samplers
from modules import scripts
from modules.infotext_utils import PasteField
from modules_forge.comfy_recipes import slg as slg_recipes


def _parse_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes", "on")


def apply_skip_layer_guidance_dit(
    unet,
    double_layers="",
    single_layers="",
    scale=3.0,
    start_percent=0.01,
    end_percent=0.15,
    rescaling_scale=0.0,
    mode="Full (CFG+SLG)",
):
    double_ids = [int(i) for i in re.findall(r"\d+", str(double_layers or ""))]
    single_ids = [int(i) for i in re.findall(r"\d+", str(single_layers or ""))]
    if not double_ids and not single_ids:
        return unet

    if mode == "Simple (Uncond only)":
        return slg_recipes.skip_layer_guidance_dit_simple(
            unet,
            start_percent=float(start_percent),
            end_percent=float(end_percent),
            double_layers=str(double_layers or ""),
            single_layers=str(single_layers or ""),
        )

    def skip(args, extra_args):
        return args

    model_sampling = unet.get_model_object("model_sampling")
    sigma_start = float(model_sampling.percent_to_sigma(float(start_percent)))
    sigma_end = float(model_sampling.percent_to_sigma(float(end_percent)))

    def post_cfg_function(args):
        model = args["model"]
        cond_pred = args["cond_denoised"]
        cond = args["cond"]
        cfg_result = args["denoised"]
        sigma = args["sigma"]
        x = args["input"]
        model_options = args["model_options"].copy()

        for layer in double_ids:
            model_options = comfy.model_patcher.set_model_options_patch_replace(
                model_options, skip, "dit", "double_block", layer
            )
        for layer in single_ids:
            model_options = comfy.model_patcher.set_model_options_patch_replace(
                model_options, skip, "dit", "single_block", layer
            )

        sigma_val = float(sigma[0].item()) if torch.is_tensor(sigma) else float(sigma[0])
        if scale > 0 and sigma_end <= sigma_val <= sigma_start:
            (slg_out,) = comfy.samplers.calc_cond_batch(model, [cond], x, sigma, model_options)
            cfg_result = cfg_result + (cond_pred - slg_out) * float(scale)
            if rescaling_scale != 0:
                factor = cond_pred.std() / cfg_result.std().clamp_min(1e-8)
                factor = float(rescaling_scale) * factor + (1.0 - float(rescaling_scale))
                cfg_result = cfg_result * factor

        return cfg_result

    m = unet.clone()
    m.set_model_sampler_post_cfg_function(post_cfg_function)
    return m


def apply_nag_guidance(
    unet,
    nag_scale=5.0,
    nag_alpha=0.5,
    nag_tau=1.5,
    start_percent=0.0,
    end_percent=1.0,
):
    m = unet.clone()
    use_sigma_gate = float(start_percent) > 0.0 or float(end_percent) < 1.0
    if use_sigma_gate:
        ms = m.get_model_object("model_sampling")
        sigma_start = float(ms.percent_to_sigma(float(start_percent))) if float(start_percent) > 0.0 else float("inf")
        sigma_end = float(ms.percent_to_sigma(float(end_percent))) if float(end_percent) < 1.0 else 0.0
    else:
        sigma_start = float("inf")
        sigma_end = 0.0

    def nag_attention_output_patch(out, extra_options):
        cond_or_uncond = extra_options.get("cond_or_uncond", None)
        if cond_or_uncond is None or not (1 in cond_or_uncond and 0 in cond_or_uncond):
            return out

        if use_sigma_gate:
            sigmas = extra_options.get("sigmas", None)
            if sigmas is not None and len(sigmas) > 0:
                sigma_val = float(sigmas[0].item()) if torch.is_tensor(sigmas) else float(sigmas[0])
                if sigma_val > sigma_start or sigma_val < sigma_end:
                    return out

        img_slice = extra_options.get("img_slice", None)
        orig_out = out.clone()
        target = orig_out[:, img_slice[0]:img_slice[1]] if img_slice is not None else orig_out

        batch_size = target.shape[0]
        half_size = batch_size // len(cond_or_uncond)
        if half_size <= 0:
            return out

        ind_neg = cond_or_uncond.index(1)
        ind_pos = cond_or_uncond.index(0)
        z_pos = target[half_size * ind_pos:half_size * (ind_pos + 1)]
        z_neg = target[half_size * ind_neg:half_size * (ind_neg + 1)]

        guided = z_pos * float(nag_scale) - z_neg * (float(nag_scale) - 1.0)
        eps = 1e-6
        norm_pos = torch.norm(z_pos.float(), p=1, dim=-1, keepdim=True).clamp_min(eps)
        norm_guided = torch.norm(guided.float(), p=1, dim=-1, keepdim=True).clamp_min(eps)

        ratio = norm_guided / norm_pos
        scale_factor = (torch.minimum(ratio, torch.full_like(ratio, float(nag_tau))) / ratio).to(guided.dtype)
        guided_normalized = guided * scale_factor
        z_final = guided_normalized * float(nag_alpha) + z_pos * (1.0 - float(nag_alpha))

        if img_slice is not None:
            orig_out[half_size * ind_neg:half_size * (ind_neg + 1), img_slice[0]:img_slice[1]] = z_final
            orig_out[half_size * ind_pos:half_size * (ind_pos + 1), img_slice[0]:img_slice[1]] = z_final
            return orig_out

        orig_out[half_size * ind_pos:half_size * (ind_pos + 1)] = z_final
        return orig_out

    m.set_model_attn1_output_patch(nag_attention_output_patch)
    m.disable_model_cfg1_optimization()
    return m


class DitGuidanceForForge(scripts.Script):
    sorting_priority = 15.2

    def title(self):
        return "DiT Guidance (SLG & NAG)"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, *args, **kwargs):
        with gr.Accordion(open=False, label=self.title()):
            with gr.Tabs():
                with gr.Tab("Skip Layer Guidance (SLG)"):
                    with gr.Row():
                        slg_enabled = gr.Checkbox(label="Enabled", value=False)
                        slg_mode = gr.Radio(
                            label="Mode",
                            choices=["Full (CFG+SLG)", "Simple (Uncond only)"],
                            value="Full (CFG+SLG)",
                        )
                    with gr.Row():
                        slg_double_layers = gr.Textbox(label="Double layers", value="7, 8, 9")
                        slg_single_layers = gr.Textbox(label="Single layers", value="7, 8, 9")
                    with gr.Row():
                        slg_scale = gr.Slider(label="Scale", minimum=0.0, maximum=10.0, step=0.1, value=3.0)
                        slg_rescaling_scale = gr.Slider(label="Rescaling scale", minimum=0.0, maximum=10.0, step=0.01, value=0.0)
                    with gr.Row():
                        slg_start_percent = gr.Slider(label="Start percent", minimum=0.0, maximum=1.0, step=0.001, value=0.01)
                        slg_end_percent = gr.Slider(label="End percent", minimum=0.0, maximum=1.0, step=0.001, value=0.15)

                with gr.Tab("Normalized Attention Guidance (NAG)"):
                    nag_enabled = gr.Checkbox(label="Enabled", value=False)
                    with gr.Row():
                        nag_scale = gr.Slider(label="NAG Scale", minimum=0.0, maximum=50.0, step=0.1, value=5.0)
                        nag_alpha = gr.Slider(label="NAG Alpha", minimum=0.0, maximum=1.0, step=0.01, value=0.5)
                        nag_tau = gr.Slider(label="NAG Tau", minimum=1.0, maximum=10.0, step=0.01, value=1.5)
                    with gr.Row():
                        nag_start_percent = gr.Slider(label="Start percent", minimum=0.0, maximum=1.0, step=0.01, value=0.0)
                        nag_end_percent = gr.Slider(label="End percent", minimum=0.0, maximum=1.0, step=0.01, value=1.0)

        self.infotext_fields = [
            PasteField(slg_enabled, lambda d: _parse_bool(d.get("slg_enabled", False))),
            PasteField(slg_mode, lambda d: d.get("slg_mode", "Full (CFG+SLG)")),
            PasteField(slg_double_layers, lambda d: d.get("slg_double_layers", "7, 8, 9")),
            PasteField(slg_single_layers, lambda d: d.get("slg_single_layers", "7, 8, 9")),
            PasteField(slg_scale, "slg_scale"),
            PasteField(slg_rescaling_scale, lambda d: float(d.get("slg_rescaling_scale", 0.0))),
            PasteField(slg_start_percent, lambda d: float(d.get("slg_start_percent", 0.01))),
            PasteField(slg_end_percent, lambda d: float(d.get("slg_end_percent", 0.15))),
            PasteField(nag_enabled, lambda d: _parse_bool(d.get("nag_enabled", False))),
            PasteField(nag_scale, "nag_scale"),
            PasteField(nag_alpha, "nag_alpha"),
            PasteField(nag_tau, "nag_tau"),
            PasteField(nag_start_percent, lambda d: float(d.get("nag_start_percent", 0.0))),
            PasteField(nag_end_percent, lambda d: float(d.get("nag_end_percent", 1.0))),
        ]

        return (
            slg_enabled,
            slg_mode,
            slg_double_layers,
            slg_single_layers,
            slg_scale,
            slg_rescaling_scale,
            slg_start_percent,
            slg_end_percent,
            nag_enabled,
            nag_scale,
            nag_alpha,
            nag_tau,
            nag_start_percent,
            nag_end_percent,
        )

    def process_before_every_sampling(self, p, *script_args, **kwargs):
        if len(script_args) < 13:
            return
        (
            slg_enabled,
            slg_mode,
            slg_double_layers,
            slg_single_layers,
            slg_scale,
            slg_rescaling_scale,
            slg_start_percent,
            slg_end_percent,
            nag_enabled,
            nag_scale,
            nag_alpha,
            nag_tau,
            nag_start_percent,
            nag_end_percent,
        ) = script_args[:14]

        slg_enabled = _parse_bool(slg_enabled)
        nag_enabled = _parse_bool(nag_enabled)
        if not slg_enabled and not nag_enabled:
            return

        unet = p.sd_model.forge_objects.unet
        if slg_enabled:
            unet = apply_skip_layer_guidance_dit(
                unet,
                double_layers=slg_double_layers,
                single_layers=slg_single_layers,
                scale=float(slg_scale),
                start_percent=float(slg_start_percent),
                end_percent=float(slg_end_percent),
                rescaling_scale=float(slg_rescaling_scale),
                mode=slg_mode,
            )
            p.extra_generation_params.update({
                "slg_enabled": True,
                "slg_mode": slg_mode,
                "slg_double_layers": str(slg_double_layers),
                "slg_single_layers": str(slg_single_layers),
                "slg_scale": float(slg_scale),
                "slg_rescaling_scale": float(slg_rescaling_scale),
                "slg_start_percent": float(slg_start_percent),
                "slg_end_percent": float(slg_end_percent),
            })

        if nag_enabled:
            unet = apply_nag_guidance(
                unet,
                nag_scale=float(nag_scale),
                nag_alpha=float(nag_alpha),
                nag_tau=float(nag_tau),
                start_percent=float(nag_start_percent),
                end_percent=float(nag_end_percent),
            )
            p.extra_generation_params.update({
                "nag_enabled": True,
                "nag_scale": float(nag_scale),
                "nag_alpha": float(nag_alpha),
                "nag_tau": float(nag_tau),
                "nag_start_percent": float(nag_start_percent),
                "nag_end_percent": float(nag_end_percent),
            })

        p.sd_model.forge_objects.unet = unet
