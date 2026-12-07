import gradio as gr
import torch

import sys
import traceback

from typing import Any
from functools import partial

from modules import script_callbacks, scripts
from modules.infotext_utils import PasteField
from modules_forge.comfy_recipes import freelunch


# def Fourier_filter(x, threshold, scale):
#     x_freq = torch.fft.fftn(x.float(), dim=(-2, -1))
#     x_freq = torch.fft.fftshift(x_freq, dim=(-2, -1))
#     B, C, H, W = x_freq.shape
#     mask = torch.ones((B, C, H, W), device=x.device)
#     crow, ccol = H // 2, W //2
#     mask[..., crow - threshold:crow + threshold, ccol - threshold:ccol + threshold] = scale
#     x_freq = x_freq * mask
#     x_freq = torch.fft.ifftshift(x_freq, dim=(-2, -1))
#     x_filtered = torch.fft.ifftn(x_freq, dim=(-2, -1)).real
#     return x_filtered.to(x.dtype)
#
#
# def set_freeu_v2_patch(model, b1, b2, s1, s2):
#     model_channels = model.model.model_config.unet_config["model_channels"]
#     scale_dict = {model_channels * 4: (b1, s1), model_channels * 2: (b2, s2)}
#
#     def output_block_patch(h, hsp, *args, **kwargs):
#         scale = scale_dict.get(h.shape[1], None)
#         if scale is not None:
#             hidden_mean = h.mean(1).unsqueeze(1)
#             B = hidden_mean.shape[0]
#             hidden_max, _ = torch.max(hidden_mean.view(B, -1), dim=-1, keepdim=True)
#             hidden_min, _ = torch.min(hidden_mean.view(B, -1), dim=-1, keepdim=True)
#             hidden_mean = (hidden_mean - hidden_min.unsqueeze(2).unsqueeze(3)) / \
#                           (hidden_max - hidden_min).unsqueeze(2).unsqueeze(3)
#             h[:, :h.shape[1] // 2] = h[:, :h.shape[1] // 2] * ((scale[0] - 1) * hidden_mean + 1)
#             hsp = Fourier_filter(hsp, threshold=1, scale=scale[1])
#         return h, hsp
#
#     m = model.clone()
#     m.set_model_output_block_patch(output_block_patch)
#     return m


class FreeUForForge(scripts.Script):
    sorting_priority = 12

    def title(self):
        return "FreeU Integrated"

    def show(self, is_img2img):
        # make this extension visible in both txt2img and img2img tab.
        return scripts.AlwaysVisible

    def ui(self, *args, **kwargs):
        with gr.Accordion(open=False, label=self.title()):
            freeu_enabled = gr.Checkbox(label='Enabled', value=False)
            freeu_b1 = gr.Slider(label='B1', minimum=0, maximum=2, step=0.01, value=1.01)
            freeu_b2 = gr.Slider(label='B2', minimum=0, maximum=2, step=0.01, value=1.02)
            freeu_s1 = gr.Slider(label='S1', minimum=0, maximum=4, step=0.01, value=0.99)
            freeu_s2 = gr.Slider(label='S2', minimum=0, maximum=4, step=0.01, value=0.95)
            with gr.Row():
                freeu_start = gr.Slider(label='Start step', minimum=0.0, maximum=1.0, step=0.01, value=0.0)
                freeu_end = gr.Slider(label='End step', minimum=0.0, maximum=1.0, step=0.01, value=1.0)

        self.infotext_fields = [
            PasteField(freeu_enabled, lambda d: str(d.get("freeu_enabled", "False")) == "True"),
            PasteField(freeu_b1, "freeu_b1"),
            PasteField(freeu_b2, "freeu_b2"),
            PasteField(freeu_s1, "freeu_s1"),
            PasteField(freeu_s2, "freeu_s2"),
            PasteField(freeu_start, lambda d: float(d.get("freeu_start", 0.0))),
            PasteField(freeu_end, lambda d: float(d.get("freeu_end", 1.0))),
        ]

        return freeu_enabled, freeu_b1, freeu_b2, freeu_s1, freeu_s2, freeu_start, freeu_end

    def process_before_every_sampling(self, p, *script_args, **kwargs):
        # This will be called before every sampling.
        # If you use highres fix, this will be called twice.

        freeu_enabled, freeu_b1, freeu_b2, freeu_s1, freeu_s2 = script_args[:5]
        freeu_start = float(script_args[5]) if len(script_args) > 5 else 0.0
        freeu_end = float(script_args[6]) if len(script_args) > 6 else 1.0

        xyz = getattr(p, "_freeu_xyz", {})
        if "freeu_enabled" in xyz:
            freeu_enabled = xyz["freeu_enabled"] == "True"
        if "freeu_b1" in xyz:
            freeu_b1 = xyz["freeu_b1"]
        if "freeu_b2" in xyz:
            freeu_b2 = xyz["freeu_b2"]
        if "freeu_s1" in xyz:
            freeu_s1 = xyz["freeu_s1"]
        if "freeu_s2" in xyz:
            freeu_s2 = xyz["freeu_s2"]
        if "freeu_start" in xyz:
            freeu_start = float(xyz["freeu_start"])
        if "freeu_end" in xyz:
            freeu_end = float(xyz["freeu_end"])

        if not freeu_enabled or freeu_start >= freeu_end:
            return

        unet = p.sd_model.forge_objects.unet

        # unet = set_freeu_v2_patch(unet, freeu_b1, freeu_b2, freeu_s1, freeu_s2)
        unet = freelunch.freeu_v2(unet, freeu_b1, freeu_b2, freeu_s1, freeu_s2)

        if freeu_start > 0.0 or freeu_end < 1.0:
            ms = unet.get_model_object("model_sampling")
            sigma_start = float(ms.percent_to_sigma(freeu_start)) if freeu_start > 0.0 else float("inf")
            sigma_end = float(ms.percent_to_sigma(freeu_end)) if freeu_end < 1.0 else 0.0
            output_patches = unet.model_options["transformer_options"]["patches"]["output_block_patch"]
            inner_patch = output_patches[-1]

            def gated_output_block_patch(h, hsp, extra_options):
                sigmas = extra_options.get("sigmas", None)
                if sigmas is not None:
                    sigma = float(sigmas[0].item()) if torch.is_tensor(sigmas) else float(sigmas[0])
                    if sigma > sigma_start or sigma < sigma_end:
                        return h, hsp
                return inner_patch(h, hsp, extra_options)

            output_patches[-1] = gated_output_block_patch

        p.sd_model.forge_objects.unet = unet

        # Below codes will add some logs to the texts below the image outputs on UI.
        # The extra_generation_params does not influence results.
        params = dict(
            freeu_enabled=freeu_enabled,
            freeu_b1=freeu_b1,
            freeu_b2=freeu_b2,
            freeu_s1=freeu_s1,
            freeu_s2=freeu_s2,
        )
        if freeu_start > 0.0:
            params["freeu_start"] = freeu_start
        if freeu_end < 1.0:
            params["freeu_end"] = freeu_end
        p.extra_generation_params.update(params)

        return

def set_value(p, x: Any, xs: Any, *, field: str):
    if not hasattr(p, "_freeu_xyz"):
        p._freeu_xyz = {}
    p._freeu_xyz[field] = x

def make_axis_on_xyz_grid():
    xyz_grid = None
    for script in scripts.scripts_data:
        if script.script_class.__module__ == "xyz_grid.py":
            xyz_grid = script.module
            break

    if xyz_grid is None:
        return

    axis = [
        xyz_grid.AxisOption(
            "FreeU Enabled",
            str,
            partial(set_value, field="freeu_enabled"),
            choices=lambda: ["True", "False"]
        ),
        xyz_grid.AxisOption(
            "FreeU B1",
            float,
            partial(set_value, field="freeu_b1"),
        ),
        xyz_grid.AxisOption(
            "FreeU B2",
            float,
            partial(set_value, field="freeu_b2"),
        ),
        xyz_grid.AxisOption(
            "FreeU S1",
            float,
            partial(set_value, field="freeu_s1"),
        ),
        xyz_grid.AxisOption(
            "FreeU S2",
            float,
            partial(set_value, field="freeu_s2"),
        ),
        xyz_grid.AxisOption(
            "FreeU Start Step",
            float,
            partial(set_value, field="freeu_start"),
        ),
        xyz_grid.AxisOption(
            "FreeU End Step",
            float,
            partial(set_value, field="freeu_end"),
        ),
    ]

    if not any(x.label.startswith("FreeU") for x in xyz_grid.axis_options):
        xyz_grid.axis_options.extend(axis)

def on_before_ui():
    try:
        make_axis_on_xyz_grid()
    except Exception:
        error = traceback.format_exc()
        print(
            f"[-] FreeU Integrated: xyz_grid error:\n{error}",
            file=sys.stderr,
        )

script_callbacks.on_before_ui(on_before_ui)
