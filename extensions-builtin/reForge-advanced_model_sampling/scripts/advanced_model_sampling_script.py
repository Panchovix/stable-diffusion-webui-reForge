import logging
import json
import os
import traceback
from functools import partial
from typing import Any
import gradio as gr
from modules import scripts, script_callbacks, shared
from modules.shared import opts
from modules_forge.comfy_recipes import model_advanced
#checkpoint 1

MISSING = object()
VALID_SAMPLING_MODES = ("Discrete", "Continuous EDM", "Continuous V", "Stable Cascade", "SD3", "Aura Flow", "Flux")

class AdvancedModelSamplingScript(scripts.Script):
    def __init__(self):
        self.enabled = False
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

    sorting_priority = 15

    def title(self):
        return "Advanced Model Sampling for reForge"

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
            logging.debug(f"[Advanced Sampling] Could not read ui-config file: {e}")
            return {}

    def _ui_config_value(self, tabname, label, default=MISSING):
        ui_config = self._read_ui_config()
        script_source = os.path.basename(__file__)
        key = f"customscript/{script_source}/{tabname}/{label}/value"
        return ui_config.get(key, default)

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

        # Backward-compat path: only map legacy duplicated labels for the currently active mode.
        if initial_mode == mode_name:
            saved_legacy_value = self._ui_config_value(tabname, legacy_label, MISSING)
            if saved_legacy_value is not MISSING:
                coerced_legacy_value = self._coerce_float(saved_legacy_value, default)

                # Legacy "Shift" often contains stale Stable Cascade default (2.0) due old key collision.
                # Avoid re-applying that stale value for SD3/Aura Flow; prefer current defaults in that case.
                if mode_name in ("SD3", "Aura Flow") and abs(coerced_legacy_value - 2.0) < 1e-9:
                    return default

                return coerced_legacy_value

        return default

    def ui(self, *args, **kwargs):
        is_img2img = bool(args[0]) if args else bool(kwargs.get("is_img2img", False))
        tabname = "img2img" if is_img2img else "txt2img"
        initial_mode = self._saved_mode(tabname)

        continuous_edm_sigma_max_value = self._saved_mode_value(
            tabname, initial_mode, "Continuous EDM",
            "Sigma Max (Continuous EDM)", "Sigma Max", self.continuous_edm_sigma_max
        )
        continuous_edm_sigma_min_value = self._saved_mode_value(
            tabname, initial_mode, "Continuous EDM",
            "Sigma Min (Continuous EDM)", "Sigma Min", self.continuous_edm_sigma_min
        )
        continuous_v_sigma_max_value = self._saved_mode_value(
            tabname, initial_mode, "Continuous V",
            "Sigma Max (Continuous V)", "Sigma Max", self.continuous_v_sigma_max
        )
        continuous_v_sigma_min_value = self._saved_mode_value(
            tabname, initial_mode, "Continuous V",
            "Sigma Min (Continuous V)", "Sigma Min", self.continuous_v_sigma_min
        )
        stable_cascade_shift_value = self._saved_mode_value(
            tabname, initial_mode, "Stable Cascade",
            "Shift (Stable Cascade)", "Shift", self.stable_cascade_shift
        )
        sd3_shift_value = self._saved_mode_value(
            tabname, initial_mode, "SD3",
            "Shift (SD3)", "Shift", self.sd3_shift
        )
        aura_flow_shift_value = self._saved_mode_value(
            tabname, initial_mode, "Aura Flow",
            "Shift (Aura Flow)", "Shift", self.aura_flow_shift
        )

        with gr.Accordion(open=False, label=self.title()):
            gr.HTML("<p><i>Adjust the settings for Advanced Model Sampling.</i></p>")

            enabled = gr.Checkbox(label="Enable Advanced Model Sampling", value=self.enabled)

            sampling_mode = gr.Radio(
                list(VALID_SAMPLING_MODES),
                label="Sampling Mode",
                value=initial_mode
            )

            with gr.Group(visible=(initial_mode == "Discrete")) as discrete_group:
                discrete_sampling = gr.Radio(
                    ["eps", "v_prediction", "lcm", "x0", "img_to_img", "img_to_img_flow"],
                    label="Discrete Sampling Type",
                    value=self.discrete_sampling
                )
                discrete_zsnr = gr.Checkbox(label="Zero SNR", value=self.discrete_zsnr)

            with gr.Group(visible=(initial_mode == "Continuous EDM")) as continuous_edm_group:
                continuous_edm_sampling = gr.Radio(
                    ["v_prediction", "edm_playground_v2.5", "eps", "edm", "cosmos_rflow"],
                    label="Continuous EDM Sampling Type",
                    value=self.continuous_edm_sampling
                )
                continuous_edm_sigma_max = gr.Slider(label="Sigma Max (Continuous EDM)", minimum=0.0, maximum=1000.0, step=0.001, value=continuous_edm_sigma_max_value)
                continuous_edm_sigma_min = gr.Slider(label="Sigma Min (Continuous EDM)", minimum=0.0, maximum=1000.0, step=0.001, value=continuous_edm_sigma_min_value)

            with gr.Group(visible=(initial_mode == "Continuous V")) as continuous_v_group:
                continuous_v_sigma_max = gr.Slider(label="Sigma Max (Continuous V)", minimum=0.0, maximum=1000.0, step=0.001, value=continuous_v_sigma_max_value)
                continuous_v_sigma_min = gr.Slider(label="Sigma Min (Continuous V)", minimum=0.0, maximum=1000.0, step=0.001, value=continuous_v_sigma_min_value)

            with gr.Group(visible=(initial_mode == "Stable Cascade")) as stable_cascade_group:
                stable_cascade_shift = gr.Slider(label="Shift (Stable Cascade)", minimum=0.0, maximum=100.0, step=0.01, value=stable_cascade_shift_value)

            with gr.Group(visible=(initial_mode == "SD3")) as sd3_group:
                sd3_shift = gr.Slider(label="Shift (SD3)", minimum=0.0, maximum=100.0, step=0.01, value=sd3_shift_value)

            with gr.Group(visible=(initial_mode == "Aura Flow")) as aura_flow_group:
                aura_flow_shift = gr.Slider(label="Shift (Aura Flow)", minimum=0.0, maximum=100.0, step=0.01, value=aura_flow_shift_value)
                aura_flow_sampling = gr.Radio(["flow", "img_to_img_velocity"], label="Aura Flow Sampling Type", value=self.aura_flow_sampling)

            with gr.Group(visible=(initial_mode == "Flux")) as flux_group:
                flux_max_shift = gr.Slider(label="Max Shift", minimum=0.0, maximum=100.0, step=0.01, value=self.flux_max_shift)
                flux_base_shift = gr.Slider(label="Base Shift", minimum=0.0, maximum=100.0, step=0.01, value=self.flux_base_shift)
                flux_width = gr.Slider(label="Width", minimum=16, maximum=8192, step=8, value=self.flux_width)
                flux_height = gr.Slider(label="Height", minimum=16, maximum=8192, step=8, value=self.flux_height)

            def update_visibility(mode):
                return (
                    gr.update(visible=(mode == "Discrete")),
                    gr.update(visible=(mode == "Continuous EDM")),
                    gr.update(visible=(mode == "Continuous V")),
                    gr.update(visible=(mode == "Stable Cascade")),
                    gr.update(visible=(mode == "SD3")),
                    gr.update(visible=(mode == "Aura Flow")),
                    gr.update(visible=(mode == "Flux"))
                )

            sampling_mode.change(
                update_visibility,
                inputs=[sampling_mode],
                outputs=[discrete_group, continuous_edm_group, continuous_v_group, stable_cascade_group, sd3_group, aura_flow_group, flux_group]
            )

        return (enabled, sampling_mode, discrete_sampling, discrete_zsnr, continuous_edm_sampling, continuous_edm_sigma_max, continuous_edm_sigma_min,
                continuous_v_sigma_max, continuous_v_sigma_min, stable_cascade_shift, sd3_shift, aura_flow_shift,
                flux_max_shift, flux_base_shift, flux_width, flux_height, aura_flow_sampling)

    def process(self, p, *args):
        xyz = getattr(p, "_ams_xyz", {})
        enabled = len(args) >= 16 and bool(args[0])
        if "enabled" in xyz:
            enabled = str(xyz["enabled"]).strip().lower() in ("true", "1", "yes", "on")
        mode = xyz.get("sampling_mode", args[1] if len(args) >= 16 else self.sampling_mode)
        zsnr = args[3] if len(args) >= 16 else self.discrete_zsnr
        if "discrete_zsnr" in xyz:
            zsnr = str(xyz["discrete_zsnr"]).strip().lower() in ("true", "1", "yes", "on")
        p.advanced_model_sampling = (mode, zsnr) if enabled else None

    def process_before_every_sampling(self, p, *args, **kwargs):
        if len(args) >= 16:
            (self.enabled, self.sampling_mode, self.discrete_sampling, self.discrete_zsnr, self.continuous_edm_sampling,
             self.continuous_edm_sigma_max, self.continuous_edm_sigma_min, self.continuous_v_sigma_max, self.continuous_v_sigma_min,
             self.stable_cascade_shift, self.sd3_shift, self.aura_flow_shift, self.flux_max_shift, self.flux_base_shift,
             self.flux_width, self.flux_height) = args[:16]
            # the 17th argument came later: a request with 16 samples Aura Flow as flow
            self.aura_flow_sampling = args[16] if len(args) > 16 else "flow"
        else:
            logging.warning("Not enough arguments provided to process_before_every_sampling")
            return

        xyz = getattr(p, "_ams_xyz", {})
        if "enabled" in xyz:
            self.enabled = str(xyz["enabled"]).strip().lower() in ("true", "1", "yes", "on")
        if "sampling_mode" in xyz:
            self.sampling_mode = xyz["sampling_mode"]
        if "discrete_sampling" in xyz:
            self.discrete_sampling = xyz["discrete_sampling"]
        if "discrete_zsnr" in xyz:
            self.discrete_zsnr = str(xyz["discrete_zsnr"]).strip().lower() in ("true", "1", "yes", "on")
        if "continuous_edm_sampling" in xyz:
            self.continuous_edm_sampling = xyz["continuous_edm_sampling"]
        for attr in (
            "continuous_edm_sigma_max",
            "continuous_edm_sigma_min",
            "continuous_v_sigma_max",
            "continuous_v_sigma_min",
            "stable_cascade_shift",
            "sd3_shift",
            "aura_flow_shift",
        ):
            if attr in xyz:
                setattr(self, attr, float(xyz[attr]))

        if not self.enabled:
            return

        unet = p.sd_model.forge_objects.unet.clone()

        # Debug: Print original model info
        original_model_sampling = getattr(unet.model, 'model_sampling', None)
        if original_model_sampling:
            logging.info(f"[Advanced Sampling Debug] Original model_sampling type: {type(original_model_sampling).__name__}")
            logging.info(f"[Advanced Sampling Debug] Original sigma_min: {getattr(original_model_sampling, 'sigma_min', 'N/A')}")
            logging.info(f"[Advanced Sampling Debug] Original sigma_max: {getattr(original_model_sampling, 'sigma_max', 'N/A')}")
            logging.info(f"[Advanced Sampling Debug] Model config: {type(unet.model.model_config).__name__ if hasattr(unet.model, 'model_config') else 'No model_config'}")

        # Debug: Print model type detection
        model_type = getattr(unet.model.model_config, 'unet_config', {}) if hasattr(unet.model, 'model_config') else {}
        logging.info(f"[Advanced Sampling Debug] UNet config keys: {list(model_type.keys()) if model_type else 'No unet_config'}")

        if self.sampling_mode == "Discrete":
            unet = model_advanced.model_sampling_discrete(unet, self.discrete_sampling, bool(self.discrete_zsnr))
        elif self.sampling_mode == "Continuous EDM":
            unet = model_advanced.model_sampling_continuous_edm(unet, self.continuous_edm_sampling, self.continuous_edm_sigma_max, self.continuous_edm_sigma_min)
        elif self.sampling_mode == "Continuous V":
            unet = model_advanced.model_sampling_continuous_v(unet, "v_prediction", self.continuous_v_sigma_max, self.continuous_v_sigma_min)
        elif self.sampling_mode == "Stable Cascade":
            unet = model_advanced.model_sampling_stable_cascade(unet, self.stable_cascade_shift)
        elif self.sampling_mode == "SD3":
            logging.info(f"[Advanced Sampling Debug] Applying SD3 sampling with shift={self.sd3_shift}")
            unet = model_advanced.model_sampling_sd3(unet, self.sd3_shift)
        elif self.sampling_mode == "Aura Flow":
            unet = model_advanced.model_sampling_aura_flow(unet, self.aura_flow_shift, self.aura_flow_sampling)
        elif self.sampling_mode == "Flux":
            unet = model_advanced.model_sampling_flux(unet, self.flux_max_shift, self.flux_base_shift, self.flux_width, self.flux_height)

        p.sd_model.forge_objects.unet = unet

        p.extra_generation_params.update({
            "advanced_sampling_enabled": self.enabled,
            "advanced_sampling_mode": self.sampling_mode,
            "discrete_sampling": self.discrete_sampling if self.sampling_mode == "Discrete" else None,
            "discrete_zsnr": self.discrete_zsnr if self.sampling_mode == "Discrete" else None,
            "continuous_edm_sampling": self.continuous_edm_sampling if self.sampling_mode == "Continuous EDM" else None,
            "continuous_edm_sigma_max": self.continuous_edm_sigma_max if self.sampling_mode == "Continuous EDM" else None,
            "continuous_edm_sigma_min": self.continuous_edm_sigma_min if self.sampling_mode == "Continuous EDM" else None,
            "continuous_v_sigma_max": self.continuous_v_sigma_max if self.sampling_mode == "Continuous V" else None,
            "continuous_v_sigma_min": self.continuous_v_sigma_min if self.sampling_mode == "Continuous V" else None,
            "stable_cascade_shift": self.stable_cascade_shift if self.sampling_mode == "Stable Cascade" else None,
            "sd3_shift": self.sd3_shift if self.sampling_mode == "SD3" else None,
            "aura_flow_shift": self.aura_flow_shift if self.sampling_mode == "Aura Flow" else None,
            "aura_flow_sampling": self.aura_flow_sampling if self.sampling_mode == "Aura Flow" and self.aura_flow_sampling != "flow" else None,
            "flux_max_shift": self.flux_max_shift if self.sampling_mode == "Flux" else None,
            "flux_base_shift": self.flux_base_shift if self.sampling_mode == "Flux" else None,
            "flux_width": self.flux_width if self.sampling_mode == "Flux" else None,
            "flux_height": self.flux_height if self.sampling_mode == "Flux" else None,
        })

        logging.debug(f"Advanced Model Sampling: Enabled: {self.enabled}, Mode: {self.sampling_mode}")

        return


def set_xyz_value(p, x: Any, xs: Any, *, field: str):
    p._ams_xyz = {**getattr(p, "_ams_xyz", {}), field: x}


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
            "(AMS) Enabled",
            str,
            partial(set_xyz_value, field="enabled"),
            choices=lambda: ["True", "False"],
        ),
        xyz_grid.AxisOption(
            "(AMS) Sampling Mode",
            str,
            partial(set_xyz_value, field="sampling_mode"),
            choices=lambda: list(VALID_SAMPLING_MODES),
        ),
        xyz_grid.AxisOption(
            "(AMS) SD3 Shift",
            float,
            partial(set_xyz_value, field="sd3_shift"),
        ),
        xyz_grid.AxisOption(
            "(AMS) Aura Flow Shift",
            float,
            partial(set_xyz_value, field="aura_flow_shift"),
        ),
        xyz_grid.AxisOption(
            "(AMS) Discrete Sampling",
            str,
            partial(set_xyz_value, field="discrete_sampling"),
            choices=lambda: ["eps", "v_prediction", "lcm", "x0", "img_to_img", "img_to_img_flow"],
        ),
        xyz_grid.AxisOption(
            "(AMS) Discrete Zero SNR",
            str,
            partial(set_xyz_value, field="discrete_zsnr"),
            choices=lambda: ["True", "False"],
        ),
    ]

    if not any(x.label.startswith("(AMS)") for x in xyz_grid.axis_options):
        xyz_grid.axis_options.extend(axis)


def on_before_ui():
    try:
        make_axis_on_xyz_grid()
    except Exception:
        logging.error(f"[-] Advanced Model Sampling: xyz_grid error:\n{traceback.format_exc()}")


script_callbacks.on_before_ui(on_before_ui)
