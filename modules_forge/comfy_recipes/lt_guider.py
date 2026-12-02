# Recipes from ComfyUI comfy_extras/nodes_lt.py at 026ed501 (LTXVSpatioTemporalGuidance, lines 1096-1147,
# LTXVModalityGuidance, lines 1150-1206, Guider_LTXAVDualCFG, lines 1209-1250, and LTXVDualCFGGuider, lines 1253-1276).
# The guider class is copied as it is. Each recipe is the node method named above it without the node layer: the STG and
# modality ones take the unet and return the patched clone, the dual CFG one returns the guider with its conds and
# scales, the factory that sample_native(guider=...) takes once the unet is bound.
# tools/comfy_contract.json keeps the hash of every upstream body.
import math
import re

import comfy.samplers


# LTXVSpatioTemporalGuidance.execute
def spatio_temporal_guidance(unet, scale, blocks, start_percent, end_percent):
    block_set = frozenset(int(b) for b in re.findall(r"\d+", blocks))

    m = unet.clone()
    model_sampling = m.get_model_object("model_sampling")
    sigma_start = model_sampling.percent_to_sigma(start_percent)
    sigma_end = model_sampling.percent_to_sigma(end_percent)

    def post_cfg_function(args):
        if scale == 0 or not block_set:
            return args["denoised"]

        sigma_ = args["sigma"][0].item()
        if sigma_ > sigma_start or sigma_ < sigma_end:
            return args["denoised"]

        cond_pred = args["cond_denoised"]
        cond = args["cond"]
        cfg_result = args["denoised"]
        x = args["input"]

        model_options = args["model_options"].copy()
        transformer_options = model_options.get("transformer_options", {}).copy()
        transformer_options["stg_self_attn_blocks"] = block_set
        model_options["transformer_options"] = transformer_options

        (perturbed,) = comfy.samplers.calc_cond_batch(args["model"], [cond], x, args["sigma"], model_options)

        return cfg_result + (cond_pred - perturbed) * scale

    m.set_model_sampler_post_cfg_function(post_cfg_function)
    return m


# LTXVModalityGuidance.execute
def modality_guidance(unet, modality_scale, start_percent, end_percent):
    m = unet.clone()
    model_sampling = m.get_model_object("model_sampling")
    sigma_start = model_sampling.percent_to_sigma(start_percent)
    sigma_end = model_sampling.percent_to_sigma(end_percent)

    def post_cfg_function(args):
        if math.isclose(modality_scale, 1.0):
            return args["denoised"]

        sigma_ = args["sigma"][0].item()
        if sigma_ > sigma_start or sigma_ < sigma_end:
            return args["denoised"]

        cond_pred = args["cond_denoised"]
        cond = args["cond"]
        cfg_result = args["denoised"]
        x = args["input"]

        # Extra pass with audio-video cross-attention severed (both directions)
        model_options = args["model_options"].copy()
        transformer_options = model_options.get("transformer_options", {}).copy()
        transformer_options["a2v_cross_attn"] = False
        transformer_options["v2a_cross_attn"] = False
        model_options["transformer_options"] = transformer_options

        (mod_pred,) = comfy.samplers.calc_cond_batch(
            args["model"], [cond], x, args["sigma"], model_options
        )

        # (modality_scale - 1) * (cond - uncond_modality), per the reference guider.
        return cfg_result + (cond_pred - mod_pred) * (modality_scale - 1.0)

    m.set_model_sampler_post_cfg_function(post_cfg_function)
    return m


class Guider_LTXAVDualCFG(comfy.samplers.CFGGuider):
    """CFG guider that applies separate guidance scales to the video and audio
    modalities of a packed LTXV-AV latent.
    """

    def set_conds(self, positive, negative):
        self.inner_set_conds({"positive": positive, "negative": negative})

    def set_cfg(self, video_cfg, audio_cfg):
        self.video_cfg = video_cfg
        self.audio_cfg = audio_cfg
        self.cfg = max(video_cfg, audio_cfg)

    def sample(self, noise, latent_image, *args, **kwargs):
        # Capture the video/audio split from the nested latent before it is packed.
        self._v_numel = None
        if getattr(latent_image, "is_nested", False):
            parts = latent_image.unbind()
            if len(parts) >= 2:
                self._v_numel = math.prod(parts[0].shape[1:])
        return super().sample(noise, latent_image, *args, **kwargs)

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        v = getattr(self, "_v_numel", None)
        if v is None or math.isclose(self.video_cfg, self.audio_cfg):
            # Not an AV latent, or equal scales: fall back to standard single-CFG.
            self.cfg = self.video_cfg
            return super().predict_noise(x, timestep, model_options, seed)

        video_cfg, audio_cfg = self.video_cfg, self.audio_cfg

        def dual_cfg(args):
            # Noise-space: cond = x - cond_pred, uncond = x - uncond_pred; the
            # returned tensor is subtracted from x by cfg_function.
            cond, uncond = args["cond"], args["uncond"]
            out = uncond + (cond - uncond) * video_cfg
            out[..., v:] = uncond[..., v:] + (cond[..., v:] - uncond[..., v:]) * audio_cfg
            return out

        # disable_cfg1_optimization so the uncond pass always runs even if one of the two scales is 1.0.
        model_options = {**model_options, "sampler_cfg_function": dual_cfg, "disable_cfg1_optimization": True}
        return super().predict_noise(x, timestep, model_options, seed)


# LTXVDualCFGGuider.execute
def dual_cfg_guider(unet, positive, negative, video_cfg, audio_cfg):
    guider = Guider_LTXAVDualCFG(unet)
    guider.set_conds(positive, negative)
    guider.set_cfg(video_cfg, audio_cfg)
    return guider
