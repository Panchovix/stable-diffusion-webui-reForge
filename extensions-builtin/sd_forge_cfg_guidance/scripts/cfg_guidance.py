from functools import partial
import json
import logging
import os
import re
import sys
import traceback
from typing import Any

import gradio as gr
import torch

import comfy.model_patcher
import comfy.samplers
from modules import script_callbacks, scripts, shared
from modules.infotext_utils import PasteField
from modules_forge.comfy_recipes import mahiro, model_advanced, slg as slg_recipes

_EXT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _EXT_ROOT not in sys.path:
    sys.path.insert(0, _EXT_ROOT)

from lib_cfg_guidance.dynthres import DynamicThresholdingComfyNode, DynamicThresholdingSimpleComfyNode  # noqa: E402
from lib_cfg_guidance.nodes_AltRescaleCFG import AltRescaleCFG  # noqa: E402
from lib_cfg_guidance.nodes_APGImYourCFGNow import APG_ImYourCFGNow  # noqa: E402

opDynamicThresholdingNode = DynamicThresholdingComfyNode().patch
opDynamicThresholdingSimpleNode = DynamicThresholdingSimpleComfyNode().patch

MISSING = object()
VALID_SAMPLING_MODES = ("Discrete", "Continuous EDM", "Continuous V", "Stable Cascade", "SD3", "Aura Flow", "Flux")

_ADVANCED_ONLY_FIELDS = frozenset({
    "mimic_mode",
    "mimic_scale_min",
    "cfg_mode",
    "cfg_scale_min",
    "sched_val",
    "separate_feature_channels",
    "scaling_startpoint",
    "variability_measure",
    "interpolate_phi",
})

MODE_DESCRIPTIONS = {
    "Constant": "No change over time",
    "Linear Down": "Linearly decreases from start to end",
    "Cosine Down": "Decreases following a cosine curve",
    "Half Cosine Down": "Similar to Cosine Down but with different curve shape",
    "Linear Up": "Linearly increases from start to end",
    "Cosine Up": "Increases following a cosine curve",
    "Half Cosine Up": "Similar to Cosine Up but with different curve shape",
    "Power Up": "Increases following a power curve (affected by Sched Val)",
    "Power Down": "Decreases following a power curve (affected by Sched Val)",
    "Linear Repeating": "Oscillates linearly (frequency controlled by Sched Val)",
    "Cosine Repeating": "Oscillates in a cosine pattern (frequency controlled by Sched Val)",
    "Sawtooth": "Creates a repeating sawtooth pattern (frequency controlled by Sched Val)",
}


def _parse_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes", "on")


def _claim_sampler_cfg_owner(p, owner_name, written_keys, had_existing_cfg_fn=False):
    prev = getattr(p, "_sampler_cfg_owner", None)
    if prev is not None:
        prev_owner, prev_keys = prev
        if prev_owner != owner_name and (had_existing_cfg_fn or any(k in p.extra_generation_params for k in prev_keys)):
            for k in prev_keys:
                p.extra_generation_params.pop(k, None)
            print(f"Notice: {owner_name} replaced {prev_owner} as the active sampler_cfg_function modifier; dropped {prev_owner} infotext parameters")
    p._sampler_cfg_owner = (owner_name, tuple(written_keys))


def _set_mahiro_xyz(p, x: Any, xs: Any, *, field: str):
    p._mahiro_xyz = {**(getattr(p, "_mahiro_xyz", None) or {}), field: x}


def _set_rescale_xyz(p, x: Any, xs: Any, *, field: str):
    p._rescale_xyz = {**(getattr(p, "_rescale_xyz", None) or {}), field: x}


def _set_apg_xyz(p, x: Any, xs: Any, *, field: str):
    p._apg_xyz = {**(getattr(p, "_apg_xyz", None) or {}), field: x}


def _set_xyz_value(p, x, xs, *, field):
    p._dynthres_xyz = {**(getattr(p, "_dynthres_xyz", None) or {}), field: x}


def _set_ams_xyz(p, x: Any, xs: Any, *, field: str):
    p._ams_xyz = {**(getattr(p, "_ams_xyz", None) or {}), field: x}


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
        m = slg_recipes.skip_layer_guidance_dit_simple(
            unet,
            start_percent=float(start_percent),
            end_percent=float(end_percent),
            double_layers=str(double_layers or ""),
            single_layers=str(single_layers or ""),
        )
        orig_calc = m.model_options.get("sampler_calc_cond_batch_function")
        if orig_calc is not None:
            def safe_slg_calc_cond_batch(args, _orig=orig_calc):
                conds = args["conds"]
                if len(conds) != 2:
                    return comfy.samplers.calc_cond_batch(
                        args["model"], conds, args["input"], args["sigma"], args["model_options"]
                    )
                return _orig(args)
            m.set_model_sampler_calc_cond_batch_function(safe_slg_calc_cond_batch)
        return m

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

        if 0 not in cond_or_uncond or 1 not in cond_or_uncond:
            return out

        ind_neg = cond_or_uncond.index(1)
        z_neg = target[half_size * ind_neg:half_size * (ind_neg + 1)]
        eps = 1e-6

        first_z_final = None
        for ind_pos, cond_flag in enumerate(cond_or_uncond):
            if cond_flag != 0:
                continue
            z_pos = target[half_size * ind_pos:half_size * (ind_pos + 1)]
            guided = z_pos * float(nag_scale) - z_neg * (float(nag_scale) - 1.0)
            norm_pos = torch.norm(z_pos.float(), p=1, dim=-1, keepdim=True).clamp_min(eps)
            norm_guided = torch.norm(guided.float(), p=1, dim=-1, keepdim=True).clamp_min(eps)

            ratio = norm_guided / norm_pos
            scale_factor = (torch.minimum(ratio, torch.full_like(ratio, float(nag_tau))) / ratio).to(guided.dtype)
            guided_normalized = guided * scale_factor
            z_final = guided_normalized * float(nag_alpha) + z_pos * (1.0 - float(nag_alpha))
            if first_z_final is None:
                first_z_final = z_final

            if img_slice is not None:
                orig_out[half_size * ind_pos:half_size * (ind_pos + 1), img_slice[0]:img_slice[1]] = z_final
            else:
                orig_out[half_size * ind_pos:half_size * (ind_pos + 1)] = z_final

        if img_slice is not None and first_z_final is not None:
            orig_out[half_size * ind_neg:half_size * (ind_neg + 1), img_slice[0]:img_slice[1]] = first_z_final

        return orig_out

    m.set_model_attn1_output_patch(nag_attention_output_patch)
    m.disable_model_cfg1_optimization()
    return m


class CfgGuidanceForForge(scripts.Script):
    sorting_priority = 15

    def __init__(self):
        self.mahiro_enabled = False
        self.rescale_enabled = False
        self.rescale_multiplier = 0.7
        self.rescale_version = "Normal"
        self.apg_enabled = False
        self.apg_moment = 0.0
        self.apg_adaptive_moment = 0.0
        self.apg_norm_thr = 5.0
        self.apg_eta = 1.0
        self.guidance_limiter_enabled = False
        self.guidance_sigma_start = 5.42
        self.guidance_sigma_end = 0.28
        self.ams_enabled = False
        self.sampling_mode = "Discrete"
        self.discrete_sampling = "v_prediction"
        self.discrete_zsnr = True
        self.continuous_edm_sampling = "v_prediction"
        self.continuous_edm_sigma_max = 120.0
        self.continuous_edm_sigma_min = 0.002
        self.continuous_v_sigma_max = 500.0
        self.continuous_v_sigma_min = 0.03
        self.stable_cascade_shift = 2.0
        self.sd3_shift = 4.5
        self.aura_flow_shift = 1.73
        self.aura_flow_sampling = "flow"
        self.flux_max_shift = 1.15
        self.flux_base_shift = 0.5
        self.flux_width = 1024
        self.flux_height = 1024

    def title(self):
        return "CFG & Guidance"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def _read_ui_config(self):
        ui_config_path = getattr(getattr(shared, "cmd_opts", None), "ui_config_file", None)
        if not ui_config_path:
            return {}
        try:
            with open(ui_config_path, "r", encoding="utf8") as file:
                loaded = json.load(file)
                return loaded if isinstance(loaded, dict) else {}
        except Exception as e:
            logging.debug(f"[CFG & Guidance] Could not read ui-config file: {e}")
            return {}

    def _ui_config_value(self, tabname, label, default=MISSING):
        ui_config = self._read_ui_config()
        for source in (os.path.basename(__file__), "advanced_model_sampling_script.py"):
            key = f"customscript/{source}/{tabname}/{label}/value"
            if key in ui_config:
                return ui_config[key]
        return default

    def _coerce_float(self, value, default):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _saved_mode(self, tabname):
        mode = self._ui_config_value(tabname, "Sampling Mode", self.sampling_mode)
        return mode if mode in VALID_SAMPLING_MODES else self.sampling_mode

    def _saved_mode_value(self, tabname, initial_mode, mode_name, new_label, legacy_label, default):
        saved_new_value = self._ui_config_value(tabname, new_label, MISSING)
        if saved_new_value is not MISSING:
            return self._coerce_float(saved_new_value, default)
        if initial_mode == mode_name:
            saved_legacy_value = self._ui_config_value(tabname, legacy_label, MISSING)
            if saved_legacy_value is not MISSING:
                coerced = self._coerce_float(saved_legacy_value, default)
                if mode_name in ("SD3", "Aura Flow") and abs(coerced - 2.0) < 1e-9:
                    return default
                return coerced
        return default

    def ui(self, *args, **kwargs):
        is_img2img = bool(args[0]) if args else bool(kwargs.get("is_img2img", False))
        tabname = "img2img" if is_img2img else "txt2img"
        initial_mode = self._saved_mode(tabname)

        continuous_edm_sigma_max_value = self._saved_mode_value(
            tabname, initial_mode, "Continuous EDM", "Sigma Max (Continuous EDM)", "Sigma Max", self.continuous_edm_sigma_max
        )
        continuous_edm_sigma_min_value = self._saved_mode_value(
            tabname, initial_mode, "Continuous EDM", "Sigma Min (Continuous EDM)", "Sigma Min", self.continuous_edm_sigma_min
        )
        continuous_v_sigma_max_value = self._saved_mode_value(
            tabname, initial_mode, "Continuous V", "Sigma Max (Continuous V)", "Sigma Max", self.continuous_v_sigma_max
        )
        continuous_v_sigma_min_value = self._saved_mode_value(
            tabname, initial_mode, "Continuous V", "Sigma Min (Continuous V)", "Sigma Min", self.continuous_v_sigma_min
        )
        stable_cascade_shift_value = self._saved_mode_value(
            tabname, initial_mode, "Stable Cascade", "Shift (Stable Cascade)", "Shift", self.stable_cascade_shift
        )
        sd3_shift_value = self._saved_mode_value(
            tabname, initial_mode, "SD3", "Shift (SD3)", "Shift", self.sd3_shift
        )
        aura_flow_shift_value = self._saved_mode_value(
            tabname, initial_mode, "Aura Flow", "Shift (Aura Flow)", "Shift", self.aura_flow_shift
        )

        with gr.Accordion(open=False, label=self.title()):
            with gr.Tabs():
                with gr.Tab("Mahiro CFG"):
                    gr.HTML("<p><i>Toggle Mahiro CFG guidance function.</i></p>")
                    mahiro_enabled = gr.Checkbox(label="Enable Mahiro CFG", value=self.mahiro_enabled)

                with gr.Tab("RescaleCFG"):
                    gr.HTML("<p><i>Adjust the settings for RescaleCFG.</i></p>")
                    rescale_enabled = gr.Checkbox(label="Enable RescaleCFG", value=self.rescale_enabled)
                    rescale_version = gr.Dropdown(
                        label="RescaleCFG Version",
                        choices=["Normal", "Alternative"],
                        value=self.rescale_version,
                    )
                    rescale_multiplier = gr.Slider(
                        label="RescaleCFG Multiplier",
                        minimum=0.0,
                        maximum=1.0,
                        step=0.01,
                        value=self.rescale_multiplier,
                    )

                with gr.Tab("APG & Guidance Limiter"):
                    gr.HTML("<p><b>APG Settings</b></p>")
                    apg_enabled = gr.Checkbox(label="Enable APG", value=self.apg_enabled)
                    with gr.Group(visible=True):
                        apg_momentum = gr.Slider(label="APG Momentum", minimum=-5.0, maximum=1.0, step=0.01, value=self.apg_moment)
                        apg_adaptive_momentum = gr.Slider(label="APG Adaptive Momentum", minimum=-2.5, maximum=2.5, step=0.01, value=self.apg_adaptive_moment)
                        apg_norm_thr = gr.Slider(label="APG Norm Threshold", minimum=0.0, maximum=50.0, step=0.1, value=self.apg_norm_thr)
                        apg_eta = gr.Slider(label="APG Eta", minimum=-10.0, maximum=10.0, step=0.01, value=self.apg_eta)
                    gr.HTML("<br><p><b>Guidance Limiter Settings</b></p>")
                    guidance_limiter_enabled = gr.Checkbox(label="Enable Guidance Limiter", value=self.guidance_limiter_enabled)
                    with gr.Group(visible=True):
                        guidance_sigma_start = gr.Slider(label="Guidance Sigma Start", minimum=-1.0, maximum=10000.0, step=0.01, value=self.guidance_sigma_start)
                        guidance_sigma_end = gr.Slider(label="Guidance Sigma End", minimum=-1.0, maximum=10000.0, step=0.01, value=self.guidance_sigma_end)

                with gr.Tab("DynamicThresholding (CFG-Fix)"):
                    with gr.Row():
                        dt_enabled = gr.Checkbox(
                            label="Enable Dynamic Thresholding",
                            value=False,
                            info="Enable Dynamic Thresholding for the current generation",
                        )
                        dt_simple_mode = gr.Checkbox(
                            label="Simple Mode",
                            value=False,
                            info="Use simplified settings with only essential controls. Recommended for beginners",
                        )
                    with gr.Group(visible=True) as simple_controls:
                        dt_mimic_scale = gr.Slider(
                            label="Mimic Scale",
                            minimum=0.0,
                            maximum=100.0,
                            step=0.5,
                            value=7.0,
                            info="Base CFG scale that the algorithm tries to mimic. Higher values = stronger prompt adherence",
                        )
                        dt_threshold_percentile = gr.Slider(
                            label="Threshold Percentile",
                            minimum=0.0,
                            maximum=1.0,
                            step=0.01,
                            value=1.0,
                            info="Percentage of strongest signals to consider. Lower values = more aggressive thresholding",
                        )
                    with gr.Group(visible=True) as advanced_controls:
                        dt_mimic_mode = gr.Radio(
                            label="Mimic Mode",
                            choices=list(MODE_DESCRIPTIONS.keys()),
                            value="Constant",
                            info="Controls how the mimic scale changes during generation",
                        )
                        dt_mimic_scale_min = gr.Slider(
                            label="Mimic Scale Min",
                            minimum=0.0,
                            maximum=100.0,
                            step=0.5,
                            value=0.0,
                            info="Minimum value for mimic scale when using non-constant modes",
                        )
                        dt_cfg_mode = gr.Radio(
                            label="CFG Mode",
                            choices=list(MODE_DESCRIPTIONS.keys()),
                            value="Constant",
                            info="Controls how the CFG scale changes during generation",
                        )
                        dt_cfg_scale_min = gr.Slider(
                            label="CFG Scale Min",
                            minimum=0.0,
                            maximum=100.0,
                            step=0.5,
                            value=0.0,
                            info="Minimum value for CFG scale when using non-constant modes",
                        )
                        dt_sched_val = gr.Slider(
                            label="Schedule Value",
                            minimum=0.0,
                            maximum=100.0,
                            step=0.01,
                            value=1.0,
                            info="Controls power curve steepness or repetition frequency in applicable modes",
                        )
                        dt_separate_feature_channels = gr.Radio(
                            label="Separate Feature Channels",
                            choices=["enable", "disable"],
                            value="enable",
                            info="Apply thresholding separately to each feature channel. Can preserve fine details but increases processing time",
                        )
                        dt_scaling_startpoint = gr.Radio(
                            label="Scaling Startpoint",
                            choices=["MEAN", "ZERO"],
                            value="MEAN",
                            info="MEAN: Use mean value as center point (recommended)\nZERO: Use zero as center point",
                        )
                        dt_variability_measure = gr.Radio(
                            label="Variability Measure",
                            choices=["AD", "STD"],
                            value="AD",
                            info="AD: Absolute Deviation (more robust to outliers)\nSTD: Standard Deviation (more sensitive to extremes)",
                        )
                        dt_interpolate_phi = gr.Slider(
                            label="Interpolate Phi",
                            minimum=0.0,
                            maximum=1.0,
                            step=0.01,
                            value=1.0,
                            info="Blend between dynamic thresholding (1.0) and standard CFG (0.0)",
                        )
                        mode_description = gr.Markdown(value="", visible=True)

                        def update_mode_description(mimic_mode_val, cfg_mode_val):
                            description = f"### Mode Descriptions\n\n**Mimic Mode**: {MODE_DESCRIPTIONS[mimic_mode_val]}\n\n"
                            description += f"**CFG Mode**: {MODE_DESCRIPTIONS[cfg_mode_val]}"
                            return description

                        dt_mimic_mode.change(
                            fn=update_mode_description,
                            inputs=[dt_mimic_mode, dt_cfg_mode],
                            outputs=[mode_description],
                            queue=False,
                            show_progress=False,
                        )
                        dt_cfg_mode.change(
                            fn=update_mode_description,
                            inputs=[dt_mimic_mode, dt_cfg_mode],
                            outputs=[mode_description],
                            queue=False,
                            show_progress=False,
                        )

                    def update_dt_visibility(simple):
                        return gr.update(visible=True), gr.update(visible=not simple)

                    dt_simple_mode.change(
                        fn=update_dt_visibility,
                        inputs=[dt_simple_mode],
                        outputs=[simple_controls, advanced_controls],
                        queue=False,
                        show_progress=False,
                    )

                with gr.Tab("DiT Guidance (SLG & NAG)"):
                    with gr.Tabs():
                        with gr.Tab("Skip Layer Guidance (SLG)"):
                            with gr.Row():
                                slg_enabled = gr.Checkbox(label="Enable Skip Layer Guidance", value=False)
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
                                slg_start_percent = gr.Slider(label="SLG Start percent", minimum=0.0, maximum=1.0, step=0.001, value=0.01)
                                slg_end_percent = gr.Slider(label="SLG End percent", minimum=0.0, maximum=1.0, step=0.001, value=0.15)

                        with gr.Tab("Normalized Attention Guidance (NAG)"):
                            nag_enabled = gr.Checkbox(label="Enable Normalized Attention Guidance", value=False)
                            with gr.Row():
                                nag_scale = gr.Slider(label="NAG Scale", minimum=0.0, maximum=50.0, step=0.1, value=5.0)
                                nag_alpha = gr.Slider(label="NAG Alpha", minimum=0.0, maximum=1.0, step=0.01, value=0.5)
                                nag_tau = gr.Slider(label="NAG Tau", minimum=1.0, maximum=10.0, step=0.01, value=1.5)
                            with gr.Row():
                                nag_start_percent = gr.Slider(label="NAG Start percent", minimum=0.0, maximum=1.0, step=0.01, value=0.0)
                                nag_end_percent = gr.Slider(label="NAG End percent", minimum=0.0, maximum=1.0, step=0.01, value=1.0)

                with gr.Tab("Advanced Model Sampling"):
                    gr.HTML("<p><i>Adjust the settings for Advanced Model Sampling.</i></p>")
                    ams_enabled = gr.Checkbox(label="Enable Advanced Model Sampling", value=self.ams_enabled)
                    ams_sampling_mode = gr.Radio(
                        list(VALID_SAMPLING_MODES),
                        label="Sampling Mode",
                        value=initial_mode,
                    )
                    with gr.Group(visible=(initial_mode == "Discrete")) as discrete_group:
                        ams_discrete_sampling = gr.Radio(
                            ["eps", "v_prediction", "lcm", "x0", "img_to_img", "img_to_img_flow"],
                            label="Discrete Sampling Type",
                            value=self.discrete_sampling,
                        )
                        ams_discrete_zsnr = gr.Checkbox(label="Zero SNR", value=self.discrete_zsnr)
                    with gr.Group(visible=(initial_mode == "Continuous EDM")) as continuous_edm_group:
                        ams_continuous_edm_sampling = gr.Radio(
                            ["v_prediction", "edm_playground_v2.5", "eps", "edm", "cosmos_rflow"],
                            label="Continuous EDM Sampling Type",
                            value=self.continuous_edm_sampling,
                        )
                        ams_continuous_edm_sigma_max = gr.Slider(label="Sigma Max (Continuous EDM)", minimum=0.0, maximum=1000.0, step=0.001, value=continuous_edm_sigma_max_value)
                        ams_continuous_edm_sigma_min = gr.Slider(label="Sigma Min (Continuous EDM)", minimum=0.0, maximum=1000.0, step=0.001, value=continuous_edm_sigma_min_value)
                    with gr.Group(visible=(initial_mode == "Continuous V")) as continuous_v_group:
                        ams_continuous_v_sigma_max = gr.Slider(label="Sigma Max (Continuous V)", minimum=0.0, maximum=1000.0, step=0.001, value=continuous_v_sigma_max_value)
                        ams_continuous_v_sigma_min = gr.Slider(label="Sigma Min (Continuous V)", minimum=0.0, maximum=1000.0, step=0.001, value=continuous_v_sigma_min_value)
                    with gr.Group(visible=(initial_mode == "Stable Cascade")) as stable_cascade_group:
                        ams_stable_cascade_shift = gr.Slider(label="Shift (Stable Cascade)", minimum=0.0, maximum=100.0, step=0.01, value=stable_cascade_shift_value)
                    with gr.Group(visible=(initial_mode == "SD3")) as sd3_group:
                        ams_sd3_shift = gr.Slider(label="Shift (SD3)", minimum=0.0, maximum=100.0, step=0.01, value=sd3_shift_value)
                    with gr.Group(visible=(initial_mode == "Aura Flow")) as aura_flow_group:
                        ams_aura_flow_shift = gr.Slider(label="Shift (Aura Flow)", minimum=0.0, maximum=100.0, step=0.01, value=aura_flow_shift_value)
                        ams_aura_flow_sampling = gr.Radio(["flow", "img_to_img_velocity"], label="Aura Flow Sampling Type", value=self.aura_flow_sampling)
                    with gr.Group(visible=(initial_mode == "Flux")) as flux_group:
                        ams_flux_max_shift = gr.Slider(label="Max Shift", minimum=0.0, maximum=100.0, step=0.01, value=self.flux_max_shift)
                        ams_flux_base_shift = gr.Slider(label="Base Shift", minimum=0.0, maximum=100.0, step=0.01, value=self.flux_base_shift)
                        ams_flux_width = gr.Slider(label="Width", minimum=16, maximum=8192, step=8, value=self.flux_width)
                        ams_flux_height = gr.Slider(label="Height", minimum=16, maximum=8192, step=8, value=self.flux_height)

                    def update_ams_visibility(mode):
                        return (
                            gr.update(visible=(mode == "Discrete")),
                            gr.update(visible=(mode == "Continuous EDM")),
                            gr.update(visible=(mode == "Continuous V")),
                            gr.update(visible=(mode == "Stable Cascade")),
                            gr.update(visible=(mode == "SD3")),
                            gr.update(visible=(mode == "Aura Flow")),
                            gr.update(visible=(mode == "Flux")),
                        )

                    ams_sampling_mode.change(
                        update_ams_visibility,
                        inputs=[ams_sampling_mode],
                        outputs=[discrete_group, continuous_edm_group, continuous_v_group, stable_cascade_group, sd3_group, aura_flow_group, flux_group],
                        queue=False,
                        show_progress=False,
                    )

        self.dit_infotext_fields = [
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
        self.infotext_fields = list(self.dit_infotext_fields)

        return (
            mahiro_enabled,
            rescale_enabled, rescale_version, rescale_multiplier,
            apg_enabled, apg_momentum, apg_adaptive_momentum, apg_norm_thr, apg_eta,
            guidance_limiter_enabled, guidance_sigma_start, guidance_sigma_end,
            dt_enabled, dt_simple_mode, dt_mimic_scale, dt_threshold_percentile,
            dt_mimic_mode, dt_mimic_scale_min, dt_cfg_mode, dt_cfg_scale_min,
            dt_sched_val, dt_separate_feature_channels, dt_scaling_startpoint,
            dt_variability_measure, dt_interpolate_phi,
            slg_enabled, slg_mode, slg_double_layers, slg_single_layers,
            slg_scale, slg_rescaling_scale, slg_start_percent, slg_end_percent,
            nag_enabled, nag_scale, nag_alpha, nag_tau, nag_start_percent, nag_end_percent,
            ams_enabled, ams_sampling_mode, ams_discrete_sampling, ams_discrete_zsnr,
            ams_continuous_edm_sampling, ams_continuous_edm_sigma_max, ams_continuous_edm_sigma_min,
            ams_continuous_v_sigma_max, ams_continuous_v_sigma_min, ams_stable_cascade_shift,
            ams_sd3_shift, ams_aura_flow_shift, ams_flux_max_shift, ams_flux_base_shift,
            ams_flux_width, ams_flux_height, ams_aura_flow_sampling,
        )

    def process_ams(self, p, *args):
        xyz = getattr(p, "_ams_xyz", {})
        enabled = len(args) >= 16 and _parse_bool(args[0])
        if "enabled" in xyz:
            enabled = _parse_bool(xyz["enabled"])
        mode = xyz.get("sampling_mode", args[1] if len(args) >= 16 else self.sampling_mode)
        zsnr = _parse_bool(args[3]) if len(args) >= 16 else self.discrete_zsnr
        if "discrete_zsnr" in xyz:
            zsnr = _parse_bool(xyz["discrete_zsnr"])
        p.advanced_model_sampling = (mode, zsnr) if enabled else None

    def process(self, p, *script_args, **kwargs):
        if len(script_args) >= 55:
            self.process_ams(p, *script_args[39:56])

    def apply_ams(self, p, *args):
        if len(args) < 16:
            return
        (
            enabled, sampling_mode, discrete_sampling, discrete_zsnr, continuous_edm_sampling,
            continuous_edm_sigma_max, continuous_edm_sigma_min, continuous_v_sigma_max, continuous_v_sigma_min,
            stable_cascade_shift, sd3_shift, aura_flow_shift, flux_max_shift, flux_base_shift,
            flux_width, flux_height,
        ) = args[:16]
        aura_flow_sampling = args[16] if len(args) > 16 else "flow"

        xyz = getattr(p, "_ams_xyz", {})
        enabled = _parse_bool(xyz["enabled"]) if "enabled" in xyz else _parse_bool(enabled)
        if "sampling_mode" in xyz:
            sampling_mode = xyz["sampling_mode"]
        if "discrete_sampling" in xyz:
            discrete_sampling = xyz["discrete_sampling"]
        discrete_zsnr = _parse_bool(xyz["discrete_zsnr"]) if "discrete_zsnr" in xyz else _parse_bool(discrete_zsnr)
        if "continuous_edm_sampling" in xyz:
            continuous_edm_sampling = xyz["continuous_edm_sampling"]

        vals = {
            "continuous_edm_sigma_max": float(xyz.get("continuous_edm_sigma_max", continuous_edm_sigma_max)),
            "continuous_edm_sigma_min": float(xyz.get("continuous_edm_sigma_min", continuous_edm_sigma_min)),
            "continuous_v_sigma_max": float(xyz.get("continuous_v_sigma_max", continuous_v_sigma_max)),
            "continuous_v_sigma_min": float(xyz.get("continuous_v_sigma_min", continuous_v_sigma_min)),
            "stable_cascade_shift": float(xyz.get("stable_cascade_shift", stable_cascade_shift)),
            "sd3_shift": float(xyz.get("sd3_shift", sd3_shift)),
            "aura_flow_shift": float(xyz.get("aura_flow_shift", aura_flow_shift)),
        }

        if not enabled:
            return

        unet = p.sd_model.forge_objects.unet.clone()
        if sampling_mode == "Discrete":
            unet = model_advanced.model_sampling_discrete(unet, discrete_sampling, discrete_zsnr)
        elif sampling_mode == "Continuous EDM":
            unet = model_advanced.model_sampling_continuous_edm(unet, continuous_edm_sampling, vals["continuous_edm_sigma_max"], vals["continuous_edm_sigma_min"])
        elif sampling_mode == "Continuous V":
            unet = model_advanced.model_sampling_continuous_v(unet, "v_prediction", vals["continuous_v_sigma_max"], vals["continuous_v_sigma_min"])
        elif sampling_mode == "Stable Cascade":
            unet = model_advanced.model_sampling_stable_cascade(unet, vals["stable_cascade_shift"])
        elif sampling_mode == "SD3":
            unet = model_advanced.model_sampling_sd3(unet, vals["sd3_shift"])
        elif sampling_mode == "Aura Flow":
            unet = model_advanced.model_sampling_aura_flow(unet, vals["aura_flow_shift"], aura_flow_sampling)
        elif sampling_mode == "Flux":
            unet = model_advanced.model_sampling_flux(unet, float(flux_max_shift), float(flux_base_shift), float(flux_width), float(flux_height))

        p.sd_model.forge_objects.unet = unet
        p.extra_generation_params.update({
            "advanced_sampling_enabled": True,
            "advanced_sampling_mode": sampling_mode,
            "discrete_sampling": discrete_sampling if sampling_mode == "Discrete" else None,
            "discrete_zsnr": discrete_zsnr if sampling_mode == "Discrete" else None,
            "continuous_edm_sampling": continuous_edm_sampling if sampling_mode == "Continuous EDM" else None,
            "continuous_edm_sigma_max": vals["continuous_edm_sigma_max"] if sampling_mode == "Continuous EDM" else None,
            "continuous_edm_sigma_min": vals["continuous_edm_sigma_min"] if sampling_mode == "Continuous EDM" else None,
            "continuous_v_sigma_max": vals["continuous_v_sigma_max"] if sampling_mode == "Continuous V" else None,
            "continuous_v_sigma_min": vals["continuous_v_sigma_min"] if sampling_mode == "Continuous V" else None,
            "stable_cascade_shift": vals["stable_cascade_shift"] if sampling_mode == "Stable Cascade" else None,
            "sd3_shift": vals["sd3_shift"] if sampling_mode == "SD3" else None,
            "aura_flow_shift": vals["aura_flow_shift"] if sampling_mode == "Aura Flow" else None,
            "aura_flow_sampling": aura_flow_sampling if sampling_mode == "Aura Flow" and aura_flow_sampling != "flow" else None,
            "flux_max_shift": flux_max_shift if sampling_mode == "Flux" else None,
            "flux_base_shift": flux_base_shift if sampling_mode == "Flux" else None,
            "flux_width": flux_width if sampling_mode == "Flux" else None,
            "flux_height": flux_height if sampling_mode == "Flux" else None,
        })

    def apply_dynamic_thresholding(self, p, *script_args):
        if len(script_args) < 13:
            return
        (
            enabled, simple_mode, mimic_scale, threshold_percentile, mimic_mode, mimic_scale_min,
            cfg_mode, cfg_scale_min, sched_val, separate_feature_channels, scaling_startpoint,
            variability_measure, interpolate_phi,
        ) = script_args[:13]

        params = {
            "enabled": enabled,
            "simple_mode": simple_mode,
            "mimic_scale": mimic_scale,
            "threshold_percentile": threshold_percentile,
            "mimic_mode": mimic_mode,
            "mimic_scale_min": mimic_scale_min,
            "cfg_mode": cfg_mode,
            "cfg_scale_min": cfg_scale_min,
            "sched_val": sched_val,
            "separate_feature_channels": separate_feature_channels,
            "scaling_startpoint": scaling_startpoint,
            "variability_measure": variability_measure,
            "interpolate_phi": interpolate_phi,
        }

        xyz = getattr(p, "_dynthres_xyz", None) or {}
        if xyz:
            params.update(xyz)
            if "enabled" not in xyz and any(k != "enabled" for k in xyz):
                params["enabled"] = True
            if "simple_mode" not in xyz and any(k in _ADVANCED_ONLY_FIELDS for k in xyz):
                params["simple_mode"] = False

        enabled = _parse_bool(params["enabled"])
        simple_mode = _parse_bool(params["simple_mode"])
        if not enabled:
            return

        mimic_scale = float(params["mimic_scale"])
        threshold_percentile = float(params["threshold_percentile"])
        mimic_mode = params["mimic_mode"]
        mimic_scale_min = float(params["mimic_scale_min"])
        cfg_mode = params["cfg_mode"]
        cfg_scale_min = float(params["cfg_scale_min"])
        sched_val = float(params["sched_val"])
        separate_feature_channels = params["separate_feature_channels"]
        scaling_startpoint = params["scaling_startpoint"]
        variability_measure = params["variability_measure"]
        interpolate_phi = float(params["interpolate_phi"])

        unet = p.sd_model.forge_objects.unet
        had_existing_cfg_fn = unet.model_options.get("sampler_cfg_function") is not None
        if simple_mode:
            unet = opDynamicThresholdingSimpleNode(unet, mimic_scale, threshold_percentile)[0]
        else:
            unet = opDynamicThresholdingNode(
                unet, mimic_scale, threshold_percentile, mimic_mode, mimic_scale_min,
                cfg_mode, cfg_scale_min, sched_val, separate_feature_channels,
                scaling_startpoint, variability_measure, interpolate_phi,
            )[0]

        p.sd_model.forge_objects.unet = unet
        extra_params = {
            "dynthres_enabled": True,
            "dynthres_simple_mode": simple_mode,
            "dynthres_mimic_scale": mimic_scale,
            "dynthres_threshold_percentile": threshold_percentile,
        }
        if not simple_mode:
            extra_params.update({
                "dynthres_mimic_mode": mimic_mode,
                "dynthres_mimic_scale_min": mimic_scale_min,
                "dynthres_cfg_mode": cfg_mode,
                "dynthres_cfg_scale_min": cfg_scale_min,
                "dynthres_sched_val": sched_val,
                "dynthres_separate_feature_channels": separate_feature_channels,
                "dynthres_scaling_startpoint": scaling_startpoint,
                "dynthres_variability_measure": variability_measure,
                "dynthres_interpolate_phi": interpolate_phi,
            })
        _claim_sampler_cfg_owner(p, "DynamicThresholding", extra_params.keys(), had_existing_cfg_fn)
        p.extra_generation_params.update(extra_params)

    def apply_rescale_cfg(self, p, enabled=False, version="Normal", multiplier=0.7):
        xyz = getattr(p, "_rescale_xyz", {})
        enabled = _parse_bool(xyz["enabled"]) if "enabled" in xyz else _parse_bool(enabled)
        if "version" in xyz:
            version = xyz["version"]
        if "multiplier" in xyz:
            multiplier = float(xyz["multiplier"])

        if not enabled:
            return

        unet = p.sd_model.forge_objects.unet.clone()
        had_existing_cfg_fn = unet.model_options.get("sampler_cfg_function") is not None
        multiplier = float(multiplier)
        if version == "Alternative":
            unet = AltRescaleCFG().patch(unet, multiplier)[0]
        else:
            unet = model_advanced.rescale_cfg(unet, multiplier)
            is_flow = isinstance(unet.get_model_object("model_sampling"), comfy.model_sampling.CONST)
            orig_rescale = unet.model_options.get("sampler_cfg_function")
            if not is_flow and orig_rescale is not None:
                def safe_rescale_cfg(args):
                    cond = args["cond"]
                    if cond.ndim == 4:
                        out = orig_rescale(args)
                        if torch.isfinite(out).all():
                            return out
                    uncond = args["uncond"]
                    cond_scale = args["cond_scale"]
                    sigma = args["sigma"]
                    sigma = sigma.view(sigma.shape[:1] + (1,) * (cond.ndim - 1))
                    x_orig = args["input"]
                    x = x_orig / (sigma * sigma + 1.0)
                    cond_v = ((x - (x_orig - cond)) * (sigma ** 2 + 1.0) ** 0.5) / sigma
                    uncond_v = ((x - (x_orig - uncond)) * (sigma ** 2 + 1.0) ** 0.5) / sigma
                    x_cfg = uncond_v + cond_scale * (cond_v - uncond_v)
                    dims = tuple(range(1, cond_v.ndim))
                    ro_pos = torch.std(cond_v, dim=dims, keepdim=True)
                    ro_cfg = torch.std(x_cfg, dim=dims, keepdim=True).clamp(min=1e-8)
                    x_rescaled = x_cfg * (ro_pos / ro_cfg)
                    x_final = multiplier * x_rescaled + (1.0 - multiplier) * x_cfg
                    return x_orig - (x - x_final * sigma / (sigma * sigma + 1.0) ** 0.5)
                unet.model_options.pop("sampler_cfg_function", None)
                unet.set_model_sampler_cfg_function(safe_rescale_cfg)
        p.sd_model.forge_objects.unet = unet
        extra_params = {
            "rescale_cfg_enabled": True,
            "rescale_cfg_version": version,
            "rescale_cfg_multiplier": multiplier,
        }
        _claim_sampler_cfg_owner(p, "RescaleCFG", extra_params.keys(), had_existing_cfg_fn)
        p.extra_generation_params.update(extra_params)

    def apply_apg(self, p, *args):
        if len(args) < 8:
            return
        (
            apg_enabled, apg_moment, apg_adaptive_moment, apg_norm_thr, apg_eta,
            guidance_limiter_enabled, guidance_sigma_start, guidance_sigma_end,
        ) = args[:8]

        xyz = getattr(p, "_apg_xyz", {})
        apg_enabled = _parse_bool(xyz["apg_enabled"]) if "apg_enabled" in xyz else _parse_bool(apg_enabled)
        if "apg_moment" in xyz:
            apg_moment = float(xyz["apg_moment"])
        if "apg_adaptive_moment" in xyz:
            apg_adaptive_moment = float(xyz["apg_adaptive_moment"])
        if "apg_norm_thr" in xyz:
            apg_norm_thr = float(xyz["apg_norm_thr"])
        if "apg_eta" in xyz:
            apg_eta = float(xyz["apg_eta"])
        guidance_limiter_enabled = (
            _parse_bool(xyz["guidance_limiter_enabled"])
            if "guidance_limiter_enabled" in xyz
            else _parse_bool(guidance_limiter_enabled)
        )
        if "guidance_sigma_start" in xyz:
            guidance_sigma_start = float(xyz["guidance_sigma_start"])
        if "guidance_sigma_end" in xyz:
            guidance_sigma_end = float(xyz["guidance_sigma_end"])

        if not apg_enabled and not guidance_limiter_enabled:
            return

        patch_params = {
            "apply_apg": bool(apg_enabled),
            "momentum": float(apg_moment) if apg_enabled else 0.0,
            "adaptive_momentum": float(apg_adaptive_moment) if apg_enabled else 0.0,
            "norm_threshold": float(apg_norm_thr) if apg_enabled else 0.0,
            "eta": float(apg_eta) if apg_enabled else 1.0,
            "guidance_limiter": bool(guidance_limiter_enabled),
            "guidance_sigma_start": float(guidance_sigma_start) if guidance_limiter_enabled else -1,
            "guidance_sigma_end": float(guidance_sigma_end) if guidance_limiter_enabled else -1,
        }
        unet = p.sd_model.forge_objects.unet.clone()
        unet = APG_ImYourCFGNow().patch(unet, **patch_params)[0]
        p.sd_model.forge_objects.unet = unet

        params = {}
        if apg_enabled:
            params.update({
                "apgisyourcfg_enabled": True,
                "apgisyourcfg_momentum": float(apg_moment),
                "apgisyourcfg_adaptive_momentum": float(apg_adaptive_moment),
                "apgisyourcfg_norm_thr": float(apg_norm_thr),
                "apgisyourcfg_eta": float(apg_eta),
            })
        if guidance_limiter_enabled:
            params.update({
                "guidance_limiter_enabled": True,
                "guidance_sigma_start": float(guidance_sigma_start),
                "guidance_sigma_end": float(guidance_sigma_end),
            })
        p.extra_generation_params.update(params)

    def apply_mahiro(self, p, enabled=False):
        xyz = getattr(p, "_mahiro_xyz", {})
        enabled = _parse_bool(xyz["enabled"]) if "enabled" in xyz else _parse_bool(enabled)
        if not enabled:
            return
        unet = p.sd_model.forge_objects.unet.clone()
        unet = mahiro.mahiro(unet)
        p.sd_model.forge_objects.unet = unet
        p.extra_generation_params.update({"mahiro_cfg_enabled": True})

    def apply_dit_guidance(self, p, *script_args):
        if len(script_args) < 13:
            return
        (
            slg_enabled, slg_mode, slg_double_layers, slg_single_layers,
            slg_scale, slg_rescaling_scale, slg_start_percent, slg_end_percent,
            nag_enabled, nag_scale, nag_alpha, nag_tau, nag_start_percent,
            *rest,
        ) = script_args
        nag_end_percent = rest[0] if rest else 1.0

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

    def process_before_every_sampling(self, p, *script_args, **kwargs):
        if len(script_args) < 55:
            return
        # Update model_sampling first so sigma-gated guidance (SLG/NAG/APG/DynThres) uses the target schedule.
        self.apply_ams(p, *script_args[39:56])
        self.apply_dynamic_thresholding(p, *script_args[12:25])
        self.apply_rescale_cfg(p, *script_args[1:4])
        self.apply_apg(p, *script_args[4:12])
        self.apply_mahiro(p, *script_args[0:1])
        self.apply_dit_guidance(p, *script_args[25:39])


def _find_xyz_grid():
    for script in scripts.scripts_data:
        script_cls = getattr(script, "script_class", None)
        if script_cls is not None and script_cls.__module__ == "xyz_grid.py":
            return script.module
    return None


def _register_xyz_axes():
    xyz_grid = _find_xyz_grid()
    if xyz_grid is None:
        return
    if any(opt.label.startswith("[DynThres] ") for opt in xyz_grid.axis_options):
        return

    xyz_grid.axis_options.extend([
        xyz_grid.AxisOption("[DynThres] Enabled", str, partial(_set_xyz_value, field="enabled"), choices=lambda: ["True", "False"]),
        xyz_grid.AxisOption("[DynThres] Simple Mode", str, partial(_set_xyz_value, field="simple_mode"), choices=lambda: ["True", "False"]),
        xyz_grid.AxisOption("[DynThres] Mimic Scale", float, partial(_set_xyz_value, field="mimic_scale")),
        xyz_grid.AxisOption("[DynThres] Threshold Percentile", float, partial(_set_xyz_value, field="threshold_percentile")),
        xyz_grid.AxisOption("[DynThres] Mimic Mode", str, partial(_set_xyz_value, field="mimic_mode"), choices=lambda: list(MODE_DESCRIPTIONS.keys())),
        xyz_grid.AxisOption("[DynThres] Mimic Scale Min", float, partial(_set_xyz_value, field="mimic_scale_min")),
        xyz_grid.AxisOption("[DynThres] CFG Mode", str, partial(_set_xyz_value, field="cfg_mode"), choices=lambda: list(MODE_DESCRIPTIONS.keys())),
        xyz_grid.AxisOption("[DynThres] CFG Scale Min", float, partial(_set_xyz_value, field="cfg_scale_min")),
        xyz_grid.AxisOption("[DynThres] Schedule Value", float, partial(_set_xyz_value, field="sched_val")),
        xyz_grid.AxisOption("[DynThres] Separate Feature Channels", str, partial(_set_xyz_value, field="separate_feature_channels"), choices=lambda: ["enable", "disable"]),
        xyz_grid.AxisOption("[DynThres] Scaling Startpoint", str, partial(_set_xyz_value, field="scaling_startpoint"), choices=lambda: ["MEAN", "ZERO"]),
        xyz_grid.AxisOption("[DynThres] Variability Measure", str, partial(_set_xyz_value, field="variability_measure"), choices=lambda: ["AD", "STD"]),
        xyz_grid.AxisOption("[DynThres] Interpolate Phi", float, partial(_set_xyz_value, field="interpolate_phi")),
    ])


def make_axis_on_xyz_grid():
    xyz_grid = _find_xyz_grid()
    if xyz_grid is None:
        return

    if not any(x.label.startswith("(Mahiro CFG)") for x in xyz_grid.axis_options):
        xyz_grid.axis_options.append(
            xyz_grid.AxisOption("(Mahiro CFG) Enabled", str, partial(_set_mahiro_xyz, field="enabled"), choices=lambda: ["True", "False"])
        )

    if not any(x.label.startswith("(RescaleCFG)") for x in xyz_grid.axis_options):
        xyz_grid.axis_options.extend([
            xyz_grid.AxisOption("(RescaleCFG) Enabled", str, partial(_set_rescale_xyz, field="enabled"), choices=lambda: ["True", "False"]),
            xyz_grid.AxisOption("(RescaleCFG) Version", str, partial(_set_rescale_xyz, field="version"), choices=lambda: ["Normal", "Alternative"]),
            xyz_grid.AxisOption("(RescaleCFG) Multiplier", float, partial(_set_rescale_xyz, field="multiplier")),
        ])

    if not any(x.label.startswith("(APG)") for x in xyz_grid.axis_options):
        xyz_grid.axis_options.extend([
            xyz_grid.AxisOption("(APG) APG Enabled", str, partial(_set_apg_xyz, field="apg_enabled"), choices=lambda: ["True", "False"]),
            xyz_grid.AxisOption("(APG) APG Momentum", float, partial(_set_apg_xyz, field="apg_moment")),
            xyz_grid.AxisOption("(APG) APG Adaptive Momentum", float, partial(_set_apg_xyz, field="apg_adaptive_moment")),
            xyz_grid.AxisOption("(APG) APG Norm Threshold", float, partial(_set_apg_xyz, field="apg_norm_thr")),
            xyz_grid.AxisOption("(APG) APG Eta", float, partial(_set_apg_xyz, field="apg_eta")),
            xyz_grid.AxisOption("(APG) Guidance Limiter Enabled", str, partial(_set_apg_xyz, field="guidance_limiter_enabled"), choices=lambda: ["True", "False"]),
            xyz_grid.AxisOption("(APG) Guidance Sigma Start", float, partial(_set_apg_xyz, field="guidance_sigma_start")),
            xyz_grid.AxisOption("(APG) Guidance Sigma End", float, partial(_set_apg_xyz, field="guidance_sigma_end")),
        ])

    _register_xyz_axes()

    if not any(x.label.startswith("(AMS)") for x in xyz_grid.axis_options):
        xyz_grid.axis_options.extend([
            xyz_grid.AxisOption("(AMS) Enabled", str, partial(_set_ams_xyz, field="enabled"), choices=lambda: ["True", "False"]),
            xyz_grid.AxisOption("(AMS) Sampling Mode", str, partial(_set_ams_xyz, field="sampling_mode"), choices=lambda: list(VALID_SAMPLING_MODES)),
            xyz_grid.AxisOption("(AMS) SD3 Shift", float, partial(_set_ams_xyz, field="sd3_shift")),
            xyz_grid.AxisOption("(AMS) Aura Flow Shift", float, partial(_set_ams_xyz, field="aura_flow_shift")),
            xyz_grid.AxisOption("(AMS) Discrete Sampling", str, partial(_set_ams_xyz, field="discrete_sampling"), choices=lambda: ["eps", "v_prediction", "lcm", "x0", "img_to_img", "img_to_img_flow"]),
            xyz_grid.AxisOption("(AMS) Discrete Zero SNR", str, partial(_set_ams_xyz, field="discrete_zsnr"), choices=lambda: ["True", "False"]),
        ])


def on_before_ui():
    try:
        make_axis_on_xyz_grid()
    except Exception:
        print(f"[-] CFG & Guidance: xyz_grid error:\n{traceback.format_exc()}", file=sys.stderr)


script_callbacks.on_before_ui(on_before_ui)
