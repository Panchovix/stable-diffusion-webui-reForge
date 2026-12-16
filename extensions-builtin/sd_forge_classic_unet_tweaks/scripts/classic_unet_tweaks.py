from functools import partial
import os
import sys
import traceback
from typing import Any

import gradio as gr
import torch

from modules import script_callbacks, scripts
from modules.infotext_utils import PasteField
from modules_forge.comfy_recipes import freelunch, hypertile, model_downscale, sag

_EXT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _EXT_ROOT not in sys.path:
    sys.path.insert(0, _EXT_ROOT)

from lib_classic_unet.sampler_mega_modifier import ModelSamplerLatentMegaModifier  # noqa: E402

opModelSamplerLatentMegaModifier = ModelSamplerLatentMegaModifier().mega_modify


def _parse_bool(val: Any) -> bool:
    return str(val).strip().lower() in ("true", "1", "yes")


def _claim_sampler_cfg_owner(p, owner_name, written_keys, had_existing_cfg_fn=False):
    prev = getattr(p, "_sampler_cfg_owner", None)
    if prev is not None:
        prev_owner, prev_keys = prev
        if prev_owner != owner_name and (had_existing_cfg_fn or any(k in p.extra_generation_params for k in prev_keys)):
            for k in prev_keys:
                p.extra_generation_params.pop(k, None)
            print(f"Notice: {owner_name} replaced {prev_owner} as the active sampler_cfg_function modifier; dropped {prev_owner} infotext parameters")
    p._sampler_cfg_owner = (owner_name, tuple(written_keys))


def _set_freeu_xyz(p, x: Any, xs: Any, *, field: str):
    if not hasattr(p, "_freeu_xyz"):
        p._freeu_xyz = {}
    p._freeu_xyz[field] = x


set_value = _set_freeu_xyz


def _set_lm_xyz(p, x: Any, xs: Any, *, field: str):
    if not hasattr(p, "_latent_modifier_xyz"):
        p._latent_modifier_xyz = {}
    p._latent_modifier_xyz[field] = x


class ClassicUnetTweaksForForge(scripts.Script):
    sorting_priority = 12

    def title(self):
        return "Classic UNet Tweaks"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, *args, **kwargs):
        upscale_methods = ["bicubic", "nearest-exact", "bilinear", "area", "bislerp"]
        with gr.Accordion(open=False, label=self.title()):
            with gr.Tabs():
                with gr.Tab("FreeU"):
                    freeu_enabled = gr.Checkbox(label="Enable FreeU", value=False)
                    freeu_b1 = gr.Slider(label="B1", minimum=0, maximum=2, step=0.01, value=1.01)
                    freeu_b2 = gr.Slider(label="B2", minimum=0, maximum=2, step=0.01, value=1.02)
                    freeu_s1 = gr.Slider(label="S1", minimum=0, maximum=4, step=0.01, value=0.99)
                    freeu_s2 = gr.Slider(label="S2", minimum=0, maximum=4, step=0.01, value=0.95)
                    with gr.Row():
                        freeu_start = gr.Slider(label="Start step", minimum=0.0, maximum=1.0, step=0.01, value=0.0)
                        freeu_end = gr.Slider(label="End step", minimum=0.0, maximum=1.0, step=0.01, value=1.0)

                with gr.Tab("SelfAttentionGuidance (SAG)"):
                    sag_enabled = gr.Checkbox(label="Enable SAG", value=False)
                    sag_scale = gr.Slider(label="Scale", minimum=-2.0, maximum=5.0, step=0.01, value=0.5)
                    sag_blur_sigma = gr.Slider(label="Blur Sigma", minimum=0.0, maximum=10.0, step=0.01, value=2.0)

                with gr.Tab("HyperTile"):
                    hypertile_enabled = gr.Checkbox(label="Enable HyperTile", value=False)
                    hypertile_tile_size = gr.Slider(label="Tile Size", minimum=1, maximum=2048, step=1, value=256)
                    hypertile_swap_size = gr.Slider(label="Swap Size", minimum=1, maximum=128, step=1, value=2)
                    hypertile_max_depth = gr.Slider(label="Max Depth", minimum=0, maximum=10, step=1, value=0)
                    hypertile_scale_depth = gr.Checkbox(label="Scale Depth", value=False)

                with gr.Tab("Kohya HRFix"):
                    kohya_enabled = gr.Checkbox(label="Enable Kohya HRFix", value=False)
                    kohya_block_number = gr.Slider(label="Block Number", value=3, minimum=1, maximum=32, step=1)
                    kohya_downscale_factor = gr.Slider(label="Downscale Factor", value=2.0, minimum=0.1, maximum=9.0, step=0.001)
                    kohya_start_percent = gr.Slider(label="Start Percent", value=0.0, minimum=0.0, maximum=1.0, step=0.001)
                    kohya_end_percent = gr.Slider(label="End Percent", value=0.35, minimum=0.0, maximum=1.0, step=0.001)
                    kohya_downscale_after_skip = gr.Checkbox(label="Downscale After Skip", value=True)
                    kohya_downscale_method = gr.Radio(label="Downscale Method", choices=upscale_methods, value=upscale_methods[0])
                    kohya_upscale_method = gr.Radio(label="Upscale Method", choices=upscale_methods, value=upscale_methods[0])

                with gr.Tab("LatentModifier"):
                    with gr.Tabs():
                        with gr.Tab("Sharpness & Detail"):
                            sharpness_enabled = gr.Checkbox(label="Enable Sharpness Controls", value=False)
                            with gr.Group(visible=True):
                                sharpness_multiplier = gr.Slider(label="Sharpness Multiplier", minimum=-100.0, maximum=100.0, step=0.1, value=0.0)
                                sharpness_method = gr.Radio(label="Sharpness Method", choices=["anisotropic", "joint-anisotropic", "gaussian", "cas"], value="anisotropic")
                                affect_uncond = gr.Radio(label="Apply to Unconditional", choices=["None", "Sharpness"], value="None", info="Whether to apply sharpness to the unconditional branch")

                        with gr.Tab("Tone & Contrast"):
                            tone_enabled = gr.Checkbox(label="Enable Tone Controls", value=False)
                            with gr.Group(visible=True):
                                tonemap_multiplier = gr.Slider(label="Tonemap Multiplier", minimum=0.0, maximum=100.0, step=0.01, value=0.0)
                                tonemap_method = gr.Radio(
                                    label="Tonemap Method",
                                    choices=["reinhard", "reinhard_perchannel", "arctan", "quantile", "gated", "cfg-mimic", "spatial-norm"],
                                    value="reinhard",
                                )
                                tonemap_percentile = gr.Slider(label="Tonemap Percentile", minimum=0.0, maximum=100.0, step=0.005, value=100.0)
                                contrast_multiplier = gr.Slider(label="Contrast Multiplier", minimum=-100.0, maximum=100.0, step=0.1, value=0.0)

                        with gr.Tab("Noise & Combat"):
                            noise_enabled = gr.Checkbox(label="Enable Noise & Combat Controls", value=False)
                            with gr.Group(visible=True):
                                extra_noise_type = gr.Radio(label="Extra Noise Type", choices=["gaussian", "uniform", "perlin", "pink", "green", "pyramid"], value="gaussian")
                                extra_noise_method = gr.Radio(
                                    label="Extra Noise Method",
                                    choices=["add", "add_scaled", "speckle", "cads", "cads_rescaled", "cads_speckle", "cads_speckle_rescaled"],
                                    value="add",
                                )
                                extra_noise_multiplier = gr.Slider(label="Extra Noise Multiplier", minimum=0.0, maximum=100.0, step=0.1, value=0.0)
                                extra_noise_lowpass = gr.Slider(label="Extra Noise Lowpass", minimum=0, maximum=1000, step=1, value=100)
                                combat_method = gr.Radio(label="Combat Method", choices=["subtract", "subtract_channels", "subtract_median", "sharpen"], value="subtract")
                                combat_cfg_drift = gr.Slider(label="Combat Cfg Drift", minimum=-10.0, maximum=10.0, step=0.01, value=0.0)
                                rescale_cfg_phi = gr.Slider(label="Rescale Cfg Phi", minimum=-10.0, maximum=10.0, step=0.01, value=0.0)

                        with gr.Tab("Advanced Processing"):
                            advanced_enabled = gr.Checkbox(label="Enable Advanced Processing", value=False)
                            with gr.Group(visible=True):
                                divisive_norm_size = gr.Slider(label="Divisive Norm Size", minimum=1, maximum=255, step=1, value=127)
                                divisive_norm_multiplier = gr.Slider(label="Divisive Norm Multiplier", minimum=0.0, maximum=1.0, step=0.01, value=0.0)
                                spectral_mod_mode = gr.Radio(label="Spectral Mod Mode", choices=["hard_clamp", "soft_clamp"], value="hard_clamp")
                                spectral_mod_percentile = gr.Slider(label="Spectral Mod Percentile", minimum=0.0, maximum=50.0, step=0.01, value=5.0)
                                spectral_mod_multiplier = gr.Slider(label="Spectral Mod Multiplier", minimum=-15.0, maximum=15.0, step=0.01, value=0.0)

                        with gr.Tab("Dynamic CFG"):
                            dynamic_enabled = gr.Checkbox(label="Enable Dynamic CFG", value=False)
                            with gr.Group(visible=True):
                                dyn_cfg_augmentation = gr.Radio(label="Dyn Cfg Augmentation", choices=["None", "dyncfg-halfcosine", "dyncfg-halfcosine-mimic"], value="None")

        self.freeu_infotext_fields = [
            PasteField(freeu_enabled, lambda d: str(d.get("freeu_enabled", "False")) == "True"),
            PasteField(freeu_b1, "freeu_b1"),
            PasteField(freeu_b2, "freeu_b2"),
            PasteField(freeu_s1, "freeu_s1"),
            PasteField(freeu_s2, "freeu_s2"),
            PasteField(freeu_start, lambda d: float(d.get("freeu_start", 0.0))),
            PasteField(freeu_end, lambda d: float(d.get("freeu_end", 1.0))),
        ]
        self.sag_infotext_fields = [
            (sag_enabled, lambda d: str(d.get("sag_enabled", False)).lower() == "true"),
            (sag_scale, "sag_scale"),
            (sag_blur_sigma, "sag_blur_sigma"),
        ]
        self.hypertile_infotext_fields = [
            (hypertile_enabled, lambda d: str(d.get("HyperTile_enabled", False)).lower() == "true"),
            (hypertile_tile_size, "HyperTile_tile_size"),
            (hypertile_swap_size, "HyperTile_swap_size"),
            (hypertile_max_depth, "HyperTile_max_depth"),
            (hypertile_scale_depth, "HyperTile_scale_depth"),
        ]
        self.kohya_infotext_fields = [
            (kohya_enabled, lambda d: str(d.get("kohya_hrfix_enabled", False)).lower() == "true"),
            (kohya_block_number, "kohya_hrfix_block_number"),
            (kohya_downscale_factor, "kohya_hrfix_downscale_factor"),
            (kohya_start_percent, "kohya_hrfix_start_percent"),
            (kohya_end_percent, "kohya_hrfix_end_percent"),
            (kohya_downscale_after_skip, "kohya_hrfix_downscale_after_skip"),
            (kohya_downscale_method, "kohya_hrfix_downscale_method"),
            (kohya_upscale_method, "kohya_hrfix_upscale_method"),
        ]
        self.latent_modifier_infotext_fields = [
            PasteField(sharpness_enabled, lambda d: _parse_bool(d.get("latent_modifier_sharpness_enabled")) or ("latent_modifier_sharpness_multiplier" in d)),
            PasteField(tone_enabled, lambda d: _parse_bool(d.get("latent_modifier_tone_enabled")) or any(k in d for k in ("latent_modifier_tonemap_multiplier", "latent_modifier_contrast_multiplier"))),
            PasteField(noise_enabled, lambda d: _parse_bool(d.get("latent_modifier_noise_enabled")) or any(k in d for k in ("latent_modifier_combat_method", "latent_modifier_extra_noise_multiplier", "latent_modifier_rescale_cfg_phi"))),
            PasteField(advanced_enabled, lambda d: _parse_bool(d.get("latent_modifier_advanced_enabled")) or any(k in d for k in ("latent_modifier_divisive_norm_multiplier", "latent_modifier_spectral_mod_multiplier"))),
            PasteField(dynamic_enabled, lambda d: _parse_bool(d.get("latent_modifier_dynamic_enabled")) or ("latent_modifier_dyn_cfg_augmentation" in d)),
            PasteField(sharpness_multiplier, "latent_modifier_sharpness_multiplier", api="latent_modifier_sharpness_multiplier"),
            PasteField(sharpness_method, "latent_modifier_sharpness_method", api="latent_modifier_sharpness_method"),
            PasteField(tonemap_multiplier, "latent_modifier_tonemap_multiplier", api="latent_modifier_tonemap_multiplier"),
            PasteField(tonemap_method, "latent_modifier_tonemap_method", api="latent_modifier_tonemap_method"),
            PasteField(tonemap_percentile, "latent_modifier_tonemap_percentile", api="latent_modifier_tonemap_percentile"),
            PasteField(contrast_multiplier, "latent_modifier_contrast_multiplier", api="latent_modifier_contrast_multiplier"),
            PasteField(combat_method, "latent_modifier_combat_method", api="latent_modifier_combat_method"),
            PasteField(combat_cfg_drift, "latent_modifier_combat_cfg_drift", api="latent_modifier_combat_cfg_drift"),
            PasteField(rescale_cfg_phi, "latent_modifier_rescale_cfg_phi", api="latent_modifier_rescale_cfg_phi"),
            PasteField(extra_noise_type, "latent_modifier_extra_noise_type", api="latent_modifier_extra_noise_type"),
            PasteField(extra_noise_method, "latent_modifier_extra_noise_method", api="latent_modifier_extra_noise_method"),
            PasteField(extra_noise_multiplier, "latent_modifier_extra_noise_multiplier", api="latent_modifier_extra_noise_multiplier"),
            PasteField(extra_noise_lowpass, "latent_modifier_extra_noise_lowpass", api="latent_modifier_extra_noise_lowpass"),
            PasteField(divisive_norm_size, "latent_modifier_divisive_norm_size", api="latent_modifier_divisive_norm_size"),
            PasteField(divisive_norm_multiplier, "latent_modifier_divisive_norm_multiplier", api="latent_modifier_divisive_norm_multiplier"),
            PasteField(spectral_mod_mode, "latent_modifier_spectral_mod_mode", api="latent_modifier_spectral_mod_mode"),
            PasteField(spectral_mod_percentile, "latent_modifier_spectral_mod_percentile", api="latent_modifier_spectral_mod_percentile"),
            PasteField(spectral_mod_multiplier, "latent_modifier_spectral_mod_multiplier", api="latent_modifier_spectral_mod_multiplier"),
            PasteField(affect_uncond, "latent_modifier_affect_uncond", api="latent_modifier_affect_uncond"),
            PasteField(dyn_cfg_augmentation, "latent_modifier_dyn_cfg_augmentation", api="latent_modifier_dyn_cfg_augmentation"),
        ]
        self.infotext_fields = [
            *self.freeu_infotext_fields,
            *self.sag_infotext_fields,
            *self.hypertile_infotext_fields,
            *self.kohya_infotext_fields,
            *self.latent_modifier_infotext_fields,
        ]
        self.paste_field_names = [field.api for field in self.latent_modifier_infotext_fields]

        return (
            freeu_enabled, freeu_b1, freeu_b2, freeu_s1, freeu_s2, freeu_start, freeu_end,
            sag_enabled, sag_scale, sag_blur_sigma,
            hypertile_enabled, hypertile_tile_size, hypertile_swap_size, hypertile_max_depth, hypertile_scale_depth,
            kohya_enabled, kohya_block_number, kohya_downscale_factor, kohya_start_percent, kohya_end_percent,
            kohya_downscale_after_skip, kohya_downscale_method, kohya_upscale_method,
            sharpness_enabled, sharpness_multiplier, sharpness_method, affect_uncond,
            tone_enabled, tonemap_multiplier, tonemap_method, tonemap_percentile, contrast_multiplier,
            noise_enabled, extra_noise_type, extra_noise_method, extra_noise_multiplier, extra_noise_lowpass,
            combat_method, combat_cfg_drift, rescale_cfg_phi,
            advanced_enabled, divisive_norm_size, divisive_norm_multiplier,
            spectral_mod_mode, spectral_mod_percentile, spectral_mod_multiplier,
            dynamic_enabled, dyn_cfg_augmentation,
        )

    def apply_freeu(self, p, freeu_enabled, freeu_b1, freeu_b2, freeu_s1, freeu_s2, freeu_start=0.0, freeu_end=1.0):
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

        freeu_start = float(freeu_start)
        freeu_end = float(freeu_end)
        if not freeu_enabled or freeu_start >= freeu_end:
            return

        unet = freelunch.freeu_v2(p.sd_model.forge_objects.unet, freeu_b1, freeu_b2, freeu_s1, freeu_s2)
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
        params = dict(freeu_enabled=freeu_enabled, freeu_b1=freeu_b1, freeu_b2=freeu_b2, freeu_s1=freeu_s1, freeu_s2=freeu_s2)
        if freeu_start > 0.0:
            params["freeu_start"] = freeu_start
        if freeu_end < 1.0:
            params["freeu_end"] = freeu_end
        p.extra_generation_params.update(params)

    def apply_sag(self, p, enabled, scale, blur_sigma):
        if not enabled:
            return
        p.sd_model.forge_objects.unet = sag.self_attention_guidance(p.sd_model.forge_objects.unet, scale, blur_sigma)
        p.extra_generation_params.update(dict(sag_enabled=enabled, sag_scale=scale, sag_blur_sigma=blur_sigma))

    def apply_hypertile(self, p, enabled, tile_size, swap_size, max_depth, scale_depth):
        if not enabled:
            return
        tile_size, swap_size, max_depth = int(tile_size), int(swap_size), int(max_depth)
        p.sd_model.forge_objects.unet = hypertile.hypertile(p.sd_model.forge_objects.unet, tile_size, swap_size, max_depth, scale_depth)
        p.extra_generation_params.update(dict(
            HyperTile_enabled=enabled,
            HyperTile_tile_size=tile_size,
            HyperTile_swap_size=swap_size,
            HyperTile_max_depth=max_depth,
            HyperTile_scale_depth=scale_depth,
        ))

    def apply_kohya_hrfix(self, p, enabled, block_number, downscale_factor, start_percent, end_percent, downscale_after_skip, downscale_method, upscale_method):
        if not enabled:
            return
        block_number = int(block_number)
        p.sd_model.forge_objects.unet = model_downscale.patch_model_add_downscale(
            p.sd_model.forge_objects.unet,
            block_number,
            downscale_factor,
            start_percent,
            end_percent,
            downscale_after_skip,
            downscale_method,
            upscale_method,
        )
        p.extra_generation_params.update(dict(
            kohya_hrfix_enabled=enabled,
            kohya_hrfix_block_number=block_number,
            kohya_hrfix_downscale_factor=downscale_factor,
            kohya_hrfix_start_percent=start_percent,
            kohya_hrfix_end_percent=end_percent,
            kohya_hrfix_downscale_after_skip=downscale_after_skip,
            kohya_hrfix_downscale_method=downscale_method,
            kohya_hrfix_upscale_method=upscale_method,
        ))

    def apply_latent_modifier(self, p, *lm_args):
        (
            sharpness_enabled, sharpness_multiplier, sharpness_method, affect_uncond,
            tone_enabled, tonemap_multiplier, tonemap_method, tonemap_percentile, contrast_multiplier,
            noise_enabled, extra_noise_type, extra_noise_method, extra_noise_multiplier, extra_noise_lowpass,
            combat_method, combat_cfg_drift, rescale_cfg_phi,
            advanced_enabled, divisive_norm_size, divisive_norm_multiplier,
            spectral_mod_mode, spectral_mod_percentile, spectral_mod_multiplier,
            dynamic_enabled, dyn_cfg_augmentation,
        ) = lm_args

        xyz = getattr(p, "_latent_modifier_xyz", {})
        if "sharpness_enabled" in xyz:
            sharpness_enabled = xyz["sharpness_enabled"] == "True"
        if "sharpness_multiplier" in xyz:
            sharpness_multiplier = float(xyz["sharpness_multiplier"])
        if "sharpness_method" in xyz:
            sharpness_method = xyz["sharpness_method"]
        if "affect_uncond" in xyz:
            affect_uncond = xyz["affect_uncond"]

        if "tone_enabled" in xyz:
            tone_enabled = xyz["tone_enabled"] == "True"
        if "tonemap_multiplier" in xyz:
            tonemap_multiplier = float(xyz["tonemap_multiplier"])
        if "tonemap_method" in xyz:
            tonemap_method = xyz["tonemap_method"]
        if "tonemap_percentile" in xyz:
            tonemap_percentile = float(xyz["tonemap_percentile"])
        if "contrast_multiplier" in xyz:
            contrast_multiplier = float(xyz["contrast_multiplier"])

        if "noise_enabled" in xyz:
            noise_enabled = xyz["noise_enabled"] == "True"
        if "extra_noise_type" in xyz:
            extra_noise_type = xyz["extra_noise_type"]
        if "extra_noise_method" in xyz:
            extra_noise_method = xyz["extra_noise_method"]
        if "extra_noise_multiplier" in xyz:
            extra_noise_multiplier = float(xyz["extra_noise_multiplier"])
        if "extra_noise_lowpass" in xyz:
            extra_noise_lowpass = int(xyz["extra_noise_lowpass"])
        if "combat_method" in xyz:
            combat_method = xyz["combat_method"]
        if "combat_cfg_drift" in xyz:
            combat_cfg_drift = float(xyz["combat_cfg_drift"])
        if "rescale_cfg_phi" in xyz:
            rescale_cfg_phi = float(xyz["rescale_cfg_phi"])

        if "advanced_enabled" in xyz:
            advanced_enabled = xyz["advanced_enabled"] == "True"
        if "divisive_norm_size" in xyz:
            divisive_norm_size = int(xyz["divisive_norm_size"])
        if "divisive_norm_multiplier" in xyz:
            divisive_norm_multiplier = float(xyz["divisive_norm_multiplier"])
        if "spectral_mod_mode" in xyz:
            spectral_mod_mode = xyz["spectral_mod_mode"]
        if "spectral_mod_percentile" in xyz:
            spectral_mod_percentile = float(xyz["spectral_mod_percentile"])
        if "spectral_mod_multiplier" in xyz:
            spectral_mod_multiplier = float(xyz["spectral_mod_multiplier"])

        if "dynamic_enabled" in xyz:
            dynamic_enabled = xyz["dynamic_enabled"] == "True"
        if "dyn_cfg_augmentation" in xyz:
            dyn_cfg_augmentation = xyz["dyn_cfg_augmentation"]

        if not any([sharpness_enabled, tone_enabled, noise_enabled, advanced_enabled, dynamic_enabled]):
            return

        seeds = getattr(p, "seeds", None) or [getattr(p, "seed", 0)]
        had_existing_cfg_fn = p.sd_model.forge_objects.unet.model_options.get("sampler_cfg_function") is not None
        p.sd_model.forge_objects.unet = opModelSamplerLatentMegaModifier(
            p.sd_model.forge_objects.unet,
            sharpness_multiplier if sharpness_enabled else 0.0,
            sharpness_method,
            tonemap_multiplier if tone_enabled else 0.0,
            tonemap_method,
            tonemap_percentile if tone_enabled else 100.0,
            contrast_multiplier if tone_enabled else 0.0,
            combat_method,
            combat_cfg_drift if noise_enabled else 0.0,
            rescale_cfg_phi if noise_enabled else 0.0,
            extra_noise_type,
            extra_noise_method,
            extra_noise_multiplier if noise_enabled else 0.0,
            extra_noise_lowpass if noise_enabled else 100,
            divisive_norm_size if advanced_enabled else 127,
            divisive_norm_multiplier if advanced_enabled else 0.0,
            spectral_mod_mode,
            spectral_mod_percentile if advanced_enabled else 5.0,
            spectral_mod_multiplier if advanced_enabled else 0.0,
            affect_uncond if sharpness_enabled else "None",
            dyn_cfg_augmentation if dynamic_enabled else "None",
            seed=seeds[0],
        )[0]

        extra_params = {}
        if sharpness_enabled:
            extra_params.update({
                "latent_modifier_sharpness_enabled": True,
                "latent_modifier_sharpness_multiplier": sharpness_multiplier,
                "latent_modifier_sharpness_method": sharpness_method,
                "latent_modifier_affect_uncond": affect_uncond,
            })
        if tone_enabled:
            extra_params.update({
                "latent_modifier_tone_enabled": True,
                "latent_modifier_tonemap_multiplier": tonemap_multiplier,
                "latent_modifier_tonemap_method": tonemap_method,
                "latent_modifier_tonemap_percentile": tonemap_percentile,
                "latent_modifier_contrast_multiplier": contrast_multiplier,
            })
        if noise_enabled:
            extra_params.update({
                "latent_modifier_noise_enabled": True,
                "latent_modifier_combat_method": combat_method,
                "latent_modifier_combat_cfg_drift": combat_cfg_drift,
                "latent_modifier_rescale_cfg_phi": rescale_cfg_phi,
                "latent_modifier_extra_noise_type": extra_noise_type,
                "latent_modifier_extra_noise_method": extra_noise_method,
                "latent_modifier_extra_noise_multiplier": extra_noise_multiplier,
                "latent_modifier_extra_noise_lowpass": extra_noise_lowpass,
            })
        if advanced_enabled:
            extra_params.update({
                "latent_modifier_advanced_enabled": True,
                "latent_modifier_divisive_norm_size": divisive_norm_size,
                "latent_modifier_divisive_norm_multiplier": divisive_norm_multiplier,
                "latent_modifier_spectral_mod_mode": spectral_mod_mode,
                "latent_modifier_spectral_mod_percentile": spectral_mod_percentile,
                "latent_modifier_spectral_mod_multiplier": spectral_mod_multiplier,
            })
        if dynamic_enabled:
            extra_params.update({
                "latent_modifier_dynamic_enabled": True,
                "latent_modifier_dyn_cfg_augmentation": dyn_cfg_augmentation,
            })
        _claim_sampler_cfg_owner(p, "LatentModifier", extra_params.keys(), had_existing_cfg_fn)
        p.extra_generation_params.update(extra_params)

    def process_before_every_sampling(self, p, *script_args, **kwargs):
        if len(script_args) < 48:
            return
        self.apply_freeu(p, *script_args[0:7])
        self.apply_sag(p, *script_args[7:10])
        self.apply_hypertile(p, *script_args[10:15])
        self.apply_kohya_hrfix(p, *script_args[15:23])
        self.apply_latent_modifier(p, *script_args[23:48])


def make_axis_on_xyz_grid():
    xyz_grid = None
    for script in scripts.scripts_data:
        if script.script_class.__module__ == "xyz_grid.py":
            xyz_grid = script.module
            break

    if xyz_grid is None:
        return

    freeu_axes = [
        xyz_grid.AxisOption("FreeU Enabled", str, partial(_set_freeu_xyz, field="freeu_enabled"), choices=lambda: ["True", "False"]),
        xyz_grid.AxisOption("FreeU B1", float, partial(_set_freeu_xyz, field="freeu_b1")),
        xyz_grid.AxisOption("FreeU B2", float, partial(_set_freeu_xyz, field="freeu_b2")),
        xyz_grid.AxisOption("FreeU S1", float, partial(_set_freeu_xyz, field="freeu_s1")),
        xyz_grid.AxisOption("FreeU S2", float, partial(_set_freeu_xyz, field="freeu_s2")),
        xyz_grid.AxisOption("FreeU Start Step", float, partial(_set_freeu_xyz, field="freeu_start")),
        xyz_grid.AxisOption("FreeU End Step", float, partial(_set_freeu_xyz, field="freeu_end")),
    ]
    if not any(x.label.startswith("FreeU") for x in xyz_grid.axis_options):
        xyz_grid.axis_options.extend(freeu_axes)

    lm_axes = [
        xyz_grid.AxisOption("(Latent) Sharpness Enabled", str, partial(_set_lm_xyz, field="sharpness_enabled"), choices=lambda: ["True", "False"]),
        xyz_grid.AxisOption("(Latent) Sharpness Multiplier", float, partial(_set_lm_xyz, field="sharpness_multiplier")),
        xyz_grid.AxisOption("(Latent) Sharpness Method", str, partial(_set_lm_xyz, field="sharpness_method"), choices=lambda: ["anisotropic", "joint-anisotropic", "gaussian", "cas"]),
        xyz_grid.AxisOption("(Latent) Affect Uncond", str, partial(_set_lm_xyz, field="affect_uncond"), choices=lambda: ["None", "Sharpness"]),
        xyz_grid.AxisOption("(Latent) Tone Enabled", str, partial(_set_lm_xyz, field="tone_enabled"), choices=lambda: ["True", "False"]),
        xyz_grid.AxisOption("(Latent) Tonemap Multiplier", float, partial(_set_lm_xyz, field="tonemap_multiplier")),
        xyz_grid.AxisOption("(Latent) Tonemap Method", str, partial(_set_lm_xyz, field="tonemap_method"), choices=lambda: ["reinhard", "reinhard_perchannel", "arctan", "quantile", "gated", "cfg-mimic", "spatial-norm"]),
        xyz_grid.AxisOption("(Latent) Tonemap Percentile", float, partial(_set_lm_xyz, field="tonemap_percentile")),
        xyz_grid.AxisOption("(Latent) Contrast Multiplier", float, partial(_set_lm_xyz, field="contrast_multiplier")),
        xyz_grid.AxisOption("(Latent) Noise Enabled", str, partial(_set_lm_xyz, field="noise_enabled"), choices=lambda: ["True", "False"]),
        xyz_grid.AxisOption("(Latent) Extra Noise Type", str, partial(_set_lm_xyz, field="extra_noise_type"), choices=lambda: ["gaussian", "uniform", "perlin", "pink", "green", "pyramid"]),
        xyz_grid.AxisOption("(Latent) Extra Noise Method", str, partial(_set_lm_xyz, field="extra_noise_method"), choices=lambda: ["add", "add_scaled", "speckle", "cads", "cads_rescaled", "cads_speckle", "cads_speckle_rescaled"]),
        xyz_grid.AxisOption("(Latent) Extra Noise Multiplier", float, partial(_set_lm_xyz, field="extra_noise_multiplier")),
        xyz_grid.AxisOption("(Latent) Extra Noise Lowpass", int, partial(_set_lm_xyz, field="extra_noise_lowpass")),
        xyz_grid.AxisOption("(Latent) Combat Method", str, partial(_set_lm_xyz, field="combat_method"), choices=lambda: ["subtract", "subtract_channels", "subtract_median", "sharpen"]),
        xyz_grid.AxisOption("(Latent) Combat CFG Drift", float, partial(_set_lm_xyz, field="combat_cfg_drift")),
        xyz_grid.AxisOption("(Latent) Rescale CFG Phi", float, partial(_set_lm_xyz, field="rescale_cfg_phi")),
        xyz_grid.AxisOption("(Latent) Advanced Enabled", str, partial(_set_lm_xyz, field="advanced_enabled"), choices=lambda: ["True", "False"]),
        xyz_grid.AxisOption("(Latent) Divisive Norm Size", int, partial(_set_lm_xyz, field="divisive_norm_size")),
        xyz_grid.AxisOption("(Latent) Divisive Norm Multiplier", float, partial(_set_lm_xyz, field="divisive_norm_multiplier")),
        xyz_grid.AxisOption("(Latent) Spectral Mod Mode", str, partial(_set_lm_xyz, field="spectral_mod_mode"), choices=lambda: ["hard_clamp", "soft_clamp"]),
        xyz_grid.AxisOption("(Latent) Spectral Mod Percentile", float, partial(_set_lm_xyz, field="spectral_mod_percentile")),
        xyz_grid.AxisOption("(Latent) Spectral Mod Multiplier", float, partial(_set_lm_xyz, field="spectral_mod_multiplier")),
        xyz_grid.AxisOption("(Latent) Dynamic Enabled", str, partial(_set_lm_xyz, field="dynamic_enabled"), choices=lambda: ["True", "False"]),
        xyz_grid.AxisOption("(Latent) Dyn CFG Augmentation", str, partial(_set_lm_xyz, field="dyn_cfg_augmentation"), choices=lambda: ["None", "dyncfg-halfcosine", "dyncfg-halfcosine-mimic"]),
    ]
    if not any(x.label.startswith("(Latent)") for x in xyz_grid.axis_options):
        xyz_grid.axis_options.extend(lm_axes)


def on_before_ui():
    try:
        make_axis_on_xyz_grid()
    except Exception:
        print(f"[-] Classic UNet Tweaks: xyz_grid error:\n{traceback.format_exc()}", file=sys.stderr)


script_callbacks.on_before_ui(on_before_ui)
