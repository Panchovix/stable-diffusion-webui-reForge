"""Extras postprocessing scripts for diffusion super-resolution and restoration."""

from __future__ import annotations

import gradio as gr

from modules import scripts_postprocessing
from modules.ui_components import FormRow, InputAccordion


def _sr_model_choices(tool: str) -> list[str]:
    from modules_forge import sr_tools

    seen: dict[str, None] = {"Automatic": None}
    try:
        for name, _ in sr_tools.list_sr_models(tool):
            seen.setdefault(name, None)
    except Exception:
        pass
    return list(seen.keys())


class ScriptPostprocessingSeedVR2(scripts_postprocessing.ScriptPostprocessing):
    name = "Restoration & Upscale (SeedVR2)"
    order = 1095

    def ui(self):
        choices = _sr_model_choices("seedvr2")
        with InputAccordion(False, label=self.name, elem_id=self.elem_id("enabled")) as enable:
            with FormRow():
                model_name = gr.Dropdown(
                    label="SeedVR2 Model", choices=choices, value="Automatic", allow_custom_value=True, elem_id=self.elem_id("model")
                )
                color_correction = gr.Dropdown(
                    label="Color correction", choices=["lab", "wavelet", "adain", "none"], value="lab", elem_id=self.elem_id("color")
                )
            with FormRow():
                scale = gr.Slider(
                    minimum=1.0, maximum=4.0, step=0.25, value=2.0, label="Scale factor", elem_id=self.elem_id("scale")
                )
                max_resolution = gr.Slider(
                    minimum=0, maximum=4096, step=64, value=0, label="Max resolution (0=unlimited)", elem_id=self.elem_id("max_res")
                )
                steps = gr.Slider(
                    minimum=1, maximum=4, step=1, value=1, label="SeedVR2 Steps", elem_id=self.elem_id("steps")
                )
                seed = gr.Number(
                    label="SeedVR2 Seed", value=42, precision=0, elem_id=self.elem_id("seed")
                )
        return {
            "enable": enable,
            "model_name": model_name,
            "color_correction": color_correction,
            "scale": scale,
            "max_resolution": max_resolution,
            "steps": steps,
            "seed": seed,
        }

    def process(self, pp: scripts_postprocessing.PostprocessedImage, enable=False, model_name="Automatic", color_correction="lab", scale=2.0, max_resolution=0, steps=1, seed=42):
        if not enable:
            return
        from modules_forge import sr_tools

        pils, _, info = sr_tools.run_seedvr2(
            [pp.image],
            model_path=None if model_name == "Automatic" else model_name,
            scale=float(scale),
            max_resolution=int(max_resolution),
            color_correction=str(color_correction),
            steps=int(steps),
            seed=int(seed or 42),
        )
        pp.image = pils[0]
        pp.info["SeedVR2 model"] = info["model"]
        pp.info["SeedVR2 size"] = f"{info['size'][0]}x{info['size'][1]}"


class ScriptPostprocessingSDX4Upscaler(scripts_postprocessing.ScriptPostprocessing):
    name = "Diffusion Upscale (SD x4 Upscaler)"
    order = 1096

    def ui(self):
        choices = _sr_model_choices("sd_x4_upscaler")
        with InputAccordion(False, label=self.name, elem_id=self.elem_id("enabled")) as enable:
            with FormRow():
                model_name = gr.Dropdown(
                    label="SD x4 Model", choices=choices, value="Automatic", allow_custom_value=True, elem_id=self.elem_id("model")
                )
                scale_ratio = gr.Slider(
                    minimum=1.0, maximum=4.0, step=0.25, value=4.0, label="Scale ratio", elem_id=self.elem_id("scale")
                )
                noise_augmentation = gr.Slider(
                    minimum=0.0, maximum=1.0, step=0.01, value=0.0, label="Noise augmentation", elem_id=self.elem_id("noise_aug")
                )
            with FormRow():
                prompt = gr.Textbox(label="SD x4 Prompt", value="", elem_id=self.elem_id("prompt"))
                negative_prompt = gr.Textbox(label="SD x4 Negative prompt", value="", elem_id=self.elem_id("neg_prompt"))
            with FormRow():
                steps = gr.Slider(minimum=1, maximum=50, step=1, value=20, label="SD x4 Steps", elem_id=self.elem_id("steps"))
                cfg = gr.Slider(minimum=1.0, maximum=15.0, step=0.5, value=7.0, label="SD x4 CFG", elem_id=self.elem_id("cfg"))
                seed = gr.Number(label="SD x4 Seed", value=42, precision=0, elem_id=self.elem_id("seed"))
        return {
            "enable": enable,
            "model_name": model_name,
            "scale_ratio": scale_ratio,
            "noise_augmentation": noise_augmentation,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "steps": steps,
            "cfg": cfg,
            "seed": seed,
        }

    def process(self, pp: scripts_postprocessing.PostprocessedImage, enable=False, model_name="Automatic", scale_ratio=4.0, noise_augmentation=0.0, prompt="", negative_prompt="", steps=20, cfg=7.0, seed=42):
        if not enable:
            return
        from modules_forge import sr_tools

        pils, info = sr_tools.run_sd_x4_upscaler(
            [pp.image],
            model_path=None if model_name == "Automatic" else model_name,
            prompt=prompt or "",
            negative_prompt=negative_prompt or "",
            scale_ratio=float(scale_ratio),
            noise_augmentation=float(noise_augmentation),
            steps=int(steps),
            cfg=float(cfg),
            seed=int(seed or 42),
        )
        pp.image = pils[0]
        pp.info["SDx4 model"] = info["model"]
        pp.info["SDx4 size"] = f"{info['size'][0]}x{info['size'][1]}"


class ScriptPostprocessingPiD(scripts_postprocessing.ScriptPostprocessing):
    name = "Pixel Diffusion 4x (PiD)"
    order = 1097

    def ui(self):
        choices = _sr_model_choices("pid")
        with InputAccordion(False, label=self.name, elem_id=self.elem_id("enabled")) as enable:
            with FormRow():
                model_name = gr.Dropdown(
                    label="PiD Model", choices=choices, value="Automatic", allow_custom_value=True, elem_id=self.elem_id("model")
                )
                latent_format = gr.Dropdown(
                    label="Encoder latent format", choices=["flux", "sd3", "sdxl", "qwenimage"], value="flux", elem_id=self.elem_id("fmt")
                )
                degrade_sigma = gr.Slider(
                    minimum=0.0, maximum=1.0, step=0.01, value=0.0, label="Degrade sigma", elem_id=self.elem_id("sigma")
                )
            with FormRow():
                prompt = gr.Textbox(label="PiD Prompt", value="", elem_id=self.elem_id("prompt"))
                steps = gr.Slider(minimum=1, maximum=16, step=1, value=4, label="PiD Steps", elem_id=self.elem_id("steps"))
                seed = gr.Number(label="PiD Seed", value=42, precision=0, elem_id=self.elem_id("seed"))
        return {
            "enable": enable,
            "model_name": model_name,
            "latent_format": latent_format,
            "degrade_sigma": degrade_sigma,
            "prompt": prompt,
            "steps": steps,
            "seed": seed,
        }

    def process(self, pp: scripts_postprocessing.PostprocessedImage, enable=False, model_name="Automatic", latent_format="flux", degrade_sigma=0.0, prompt="", steps=4, seed=42):
        if not enable:
            return
        from modules_forge import sr_tools

        pils, info = sr_tools.run_pid(
            [pp.image],
            model_path=None if model_name == "Automatic" else model_name,
            prompt=prompt or "",
            latent_format=latent_format,
            degrade_sigma=float(degrade_sigma),
            steps=int(steps),
            seed=int(seed or 42),
        )
        pp.image = pils[0]
        pp.info["PiD model"] = info["model"]
        pp.info["PiD size"] = f"{info['size'][0]}x{info['size'][1]}"


class ScriptPostprocessingSUPIR(scripts_postprocessing.ScriptPostprocessing):
    name = "Restoration & Upscale (SUPIR)"
    order = 1098

    def ui(self):
        choices = _sr_model_choices("supir")
        with InputAccordion(False, label=self.name, elem_id=self.elem_id("enabled")) as enable:
            with FormRow():
                model_name = gr.Dropdown(
                    label="SUPIR patch", choices=choices, value="Automatic", allow_custom_value=True, elem_id=self.elem_id("model")
                )
                scale = gr.Slider(
                    minimum=1.0, maximum=4.0, step=0.25, value=2.0, label="Scale", elem_id=self.elem_id("scale")
                )
                restore_cfg = gr.Slider(
                    minimum=0.0, maximum=10.0, step=0.1, value=4.0, label="Restore CFG", elem_id=self.elem_id("restore_cfg")
                )
            with FormRow():
                strength_start = gr.Slider(
                    minimum=0.0, maximum=2.0, step=0.05, value=1.0, label="Strength start", elem_id=self.elem_id("s_start")
                )
                strength_end = gr.Slider(
                    minimum=0.0, maximum=2.0, step=0.05, value=1.0, label="Strength end", elem_id=self.elem_id("s_end")
                )
                steps = gr.Slider(minimum=5, maximum=50, step=1, value=20, label="SUPIR Steps", elem_id=self.elem_id("steps"))
                cfg = gr.Slider(minimum=1.0, maximum=15.0, step=0.5, value=5.0, label="SUPIR CFG", elem_id=self.elem_id("cfg"))
                seed = gr.Number(label="SUPIR Seed", value=42, precision=0, elem_id=self.elem_id("seed"))
            with FormRow():
                prompt = gr.Textbox(label="SUPIR Prompt", value="", elem_id=self.elem_id("prompt"))
                negative_prompt = gr.Textbox(label="SUPIR Negative prompt", value="lowres, blurry, ugly", elem_id=self.elem_id("neg_prompt"))
        return {
            "enable": enable,
            "model_name": model_name,
            "scale": scale,
            "restore_cfg": restore_cfg,
            "strength_start": strength_start,
            "strength_end": strength_end,
            "steps": steps,
            "cfg": cfg,
            "seed": seed,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
        }

    def process(self, pp: scripts_postprocessing.PostprocessedImage, enable=False, model_name="Automatic", scale=2.0, restore_cfg=4.0, strength_start=1.0, strength_end=1.0, steps=20, cfg=5.0, seed=42, prompt="", negative_prompt="lowres, blurry, ugly"):
        if not enable:
            return
        from modules_forge import sr_tools

        pils, info = sr_tools.run_supir(
            [pp.image],
            model_path=None if model_name == "Automatic" else model_name,
            prompt=prompt or "",
            negative_prompt=negative_prompt or "",
            scale=float(scale),
            strength_start=float(strength_start),
            strength_end=float(strength_end),
            restore_cfg=float(restore_cfg),
            steps=int(steps),
            cfg=float(cfg),
            seed=int(seed or 42),
        )
        pp.image = pils[0]
        pp.info["SUPIR patch"] = info["model"]
        pp.info["SUPIR size"] = f"{info['size'][0]}x{info['size'][1]}"
