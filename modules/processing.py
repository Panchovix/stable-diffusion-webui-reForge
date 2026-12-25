from __future__ import annotations
from modules.shared import opts
import contextlib
import json
import logging
import math
import os
import sys
import hashlib
from dataclasses import dataclass, field

import torch
import numpy as np
from PIL import Image, ImageOps
import random
import cv2
from skimage import exposure
from typing import Any

import modules.sd_hijack
from modules import devices, prompt_parser, masking, sd_samplers, lowvram, infotext_utils, extra_networks, sd_vae_approx, scripts, sd_samplers_common, errors, rng, profiling, model_dirs
from modules.rng import slerp # noqa: F401
from modules.sd_hijack import model_hijack
from modules.sd_samplers_common import images_tensor_to_samples, decode_first_stage, approximation_indexes
from modules.shared import opts, cmd_opts, state
import modules.processing_scripts.comments as comments_parser
import modules.shared as shared
import modules.paths as paths
import modules.face_restoration
import modules.images as images
import modules.styles
import modules.sd_models as sd_models
import modules.sd_vae as sd_vae

from einops import repeat, rearrange
from blendmodes.blend import blendLayers, BlendType
from modules_forge import refiner_stage
from modules.sd_models import apply_token_merging
from modules_forge.forge_util import apply_circular_forge
from modules_forge import args_parser, attention_kernel, dynamic_vram, media, multigpu, native_pipeline, sampling_host, sampling_link, torch_compile, vae_nan


# some of those options should not be changed at all because they would break the model, so I removed them from options.
opt_C = 4
opt_f = 8


def setup_color_correction(image):
    logging.info("Calibrating color correction.")
    correction_target = cv2.cvtColor(np.asarray(image.copy()), cv2.COLOR_RGB2LAB)
    return correction_target


def apply_color_correction(correction, original_image):
    logging.info("Applying color correction.")
    image = Image.fromarray(cv2.cvtColor(exposure.match_histograms(
        cv2.cvtColor(
            np.asarray(original_image),
            cv2.COLOR_RGB2LAB
        ),
        correction,
        channel_axis=2
    ), cv2.COLOR_LAB2RGB).astype("uint8"))

    image = blendLayers(image, original_image, BlendType.LUMINOSITY)

    return image.convert('RGB')


def uncrop(image, dest_size, paste_loc):
    x, y, w, h = paste_loc
    base_image = Image.new('RGBA', dest_size)
    image = images.resize_image(1, image, w, h)
    base_image.paste(image, (x, y))
    image = base_image

    return image


def _blur_inpaint_mask(mask, blur_x, blur_y, precise):
    """Keep both blur passes in float when requested, but expose a PIL L mask to scripts."""
    if not precise and blur_x <= 0 and blur_y <= 0:
        return mask, None
    data = np.asarray(mask, dtype=np.float32) / 255.0 if precise else np.asarray(mask)
    for radius, horizontal in ((blur_x, True), (blur_y, False)):
        if radius > 0:
            size = 2 * int(2.5 * radius + 0.5) + 1
            data = cv2.GaussianBlur(data, (size, 1) if horizontal else (1, size), radius)
    if precise:
        return Image.fromarray(np.rint(data * 255).clip(0, 255).astype(np.uint8)), data
    return Image.fromarray(data), None


def _resize_inpaint_alpha(alpha, mode, size):
    if size == (alpha.shape[1], alpha.shape[0]):
        return alpha
    resized = images.resize_image(mode, Image.fromarray(alpha), *size)
    return np.clip(np.asarray(resized, dtype=np.float32), 0, 1)


def apply_overlay(image, paste_loc, overlay, *, keep_original: bool = True):
    if overlay is None:
        return image, (image.copy() if keep_original else image)

    if paste_loc is not None:
        image = uncrop(image, (overlay.width, overlay.height), paste_loc)

    original_denoised_image = image.copy() if keep_original else None

    # A replacement overlay supplied by e.g. Soft Inpainting remains authoritative.
    precise = getattr(overlay, "_reforge_precise_overlay", None)
    if precise is not None:
        source, alpha = precise
        base = np.asarray(source, dtype=np.float32)
        result = np.asarray(image.convert("RGB"), dtype=np.float32)
        if "A" in image.getbands():
            alpha = alpha * (np.asarray(image.getchannel("A"), dtype=np.float32) / 255.0)
        result -= base
        result *= alpha[:, :, None]
        result += base
        return Image.fromarray(np.rint(result).clip(0, 255).astype(np.uint8)), original_denoised_image

    if image.mode != 'RGBA':
        image = image.convert('RGBA')
    image.alpha_composite(overlay)
    image = image.convert('RGB')

    return image, original_denoised_image

def create_binary_mask(image, round=True):
    if image.mode == 'RGBA' and image.getextrema()[-1] != (255, 255):
        if round:
            image = image.split()[-1].convert("L").point(lambda x: 255 if x > 128 else 0)
        else:
            image = image.split()[-1].convert("L")
    else:
        image = image.convert('L')
    return image

def txt2img_image_conditioning(sd_model, x, width, height):
    if sd_model.model.conditioning_key in {'hybrid', 'concat'}: # Inpainting models

        # The "masked-image" in this case will just be all 0.5 since the entire image is masked.
        image_conditioning = torch.ones(x.shape[0], 3, height, width, device=x.device) * 0.5
        image_conditioning = images_tensor_to_samples(image_conditioning, approximation_indexes.get(opts.sd_vae_encode_method))

        # Add the fake full 1s mask to the first dimension.
        image_conditioning = torch.nn.functional.pad(image_conditioning, (0, 0, 0, 0, 1, 0), value=1.0)
        image_conditioning = image_conditioning.to(x.dtype)

        return image_conditioning

    else:
        if sd_model.is_sdxl_inpaint:
            # The "masked-image" in this case will just be all 0.5 since the entire image is masked.
            image_conditioning = torch.ones(x.shape[0], 3, height, width, device=x.device) * 0.5
            image_conditioning = images_tensor_to_samples(image_conditioning,
                                                            approximation_indexes.get(opts.sd_vae_encode_method))

            # Add the fake full 1s mask to the first dimension.
            image_conditioning = torch.nn.functional.pad(image_conditioning, (0, 0, 0, 0, 1, 0), value=1.0)
            image_conditioning = image_conditioning.to(x.dtype)

            return image_conditioning

        # Dummy zero conditioning if we're not using inpainting or unclip models.
        # Still takes up a bit of memory, but no encoder call.
        # Pretty sure we can just make this a 1x1 image since its not going to be used besides its batch size.
        return x.new_zeros(x.shape[0], 5, 1, 1, dtype=x.dtype, device=x.device)


def negative_cond_function(negative_prompts):
    if any(prompt_parser.re_AND.search(p) for p in negative_prompts):
        return prompt_parser.get_negative_multicond_learned_conditioning
    return prompt_parser.get_learned_conditioning


@dataclass(repr=False)
class StableDiffusionProcessing:
    sd_model: object = None
    outpath_samples: str = None
    outpath_grids: str = None
    prompt: str | list = ""
    prompt_for_display: str = None
    negative_prompt: str = ""
    styles: list[str] = None
    seed: int = -1
    subseed: int = -1
    subseed_strength: float = 0
    seed_resize_from_h: int = -1
    seed_resize_from_w: int = -1
    seed_enable_extras: bool = True
    sampler_name: str = None
    scheduler: str = None
    batch_size: int = 1
    n_iter: int = 1
    steps: int = 50
    cfg_scale: float = 7.0
    width: int = 512
    height: int = 512
    restore_faces: bool = None
    tiling: bool = None
    do_not_save_samples: bool = False
    do_not_save_grid: bool = False
    extra_generation_params: dict[str, Any] = None
    overlay_images: list = None
    eta: float = None
    do_not_reload_embeddings: bool = False
    denoising_strength: float = None
    s_min_uncond: float = None
    s_churn: float = None
    s_tmax: float = None
    s_tmin: float = None
    s_noise: float = None
    override_settings: dict[str, Any] = None
    override_settings_restore_afterwards: bool = True
    sampler_index: int = None
    refiner_checkpoint: str = None
    refiner_switch_at: float = None
    refiner_cfg_scale: float = None
    refiner_sampler: str = None
    refiner_scheduler: str = None
    refiner_lora_replacement: str = None
    token_merging_ratio = 0
    token_merging_ratio_hr = 0
    disable_extra_networks: bool = False
    firstpass_image: Image = None
    variant: str = None
    recipes: dict = None
    shift: float = None
    use_beta_sigmas: bool = None
    use_karras_sigmas: bool = None
    use_exponential_sigmas: bool = None
    use_dynamic_shifting: bool = None
    easycache_mode: str = None
    easycache_reuse_threshold: float = None
    easycache_start_percent: float = None
    easycache_end_percent: float = None
    easycache_max_skip: int = None
    easycache_verbose: bool = None
    low_noise_expert: str = None
    expert_boundary: float = None
    expert_split: str = None
    low_noise_cfg: float = None
    mu_by_resolution: bool = None
    ztsnr: bool = None
    frames: int = None
    fps: float = None
    video_upscaler: str = None
    video_upscale_by: float = None
    first_frame: str = None
    last_frame: str = None
    reference_images: list = None
    reference_videos: list = None
    reference_video_audios: list = None
    reference_audios: list = None
    stage_sigmas: list = None
    control_video: str = None
    pose_video: str = None
    face_video: str = None
    background_video: str = None
    character_mask: str = None
    camera_pose: str = None
    duration: float = None
    lyrics: str = ''

    scripts_value: scripts.ScriptRunner = field(default=None, init=False)
    script_args_value: list = field(default=None, init=False)
    scripts_setup_complete: bool = field(default=False, init=False)

    cached_uc = [None, None, None]
    cached_c = [None, None, None]

    comments: dict = None
    sampler: sd_samplers_common.Sampler | None = field(default=None, init=False)
    is_using_inpainting_conditioning: bool = field(default=False, init=False)
    paste_to: tuple | None = field(default=None, init=False)

    is_hr_pass: bool = field(default=False, init=False)

    c: tuple = field(default=None, init=False)
    uc: tuple = field(default=None, init=False)

    rng: rng.ImageRNG | None = field(default=None, init=False)
    step_multiplier: int = field(default=1, init=False)
    color_corrections: list = field(default=None, init=False)

    all_prompts: list = field(default=None, init=False)
    all_negative_prompts: list = field(default=None, init=False)
    all_seeds: list = field(default=None, init=False)
    all_subseeds: list = field(default=None, init=False)
    iteration: int = field(default=0, init=False)
    main_prompt: str = field(default=None, init=False)
    main_negative_prompt: str = field(default=None, init=False)

    prompts: list = field(default=None, init=False)
    negative_prompts: list = field(default=None, init=False)
    seeds: list = field(default=None, init=False)
    subseeds: list = field(default=None, init=False)
    extra_network_data: dict = field(default=None, init=False)

    user: str = field(default=None, init=False)

    sd_model_name: str = field(default=None, init=False)
    sd_model_hash: str = field(default=None, init=False)
    sd_vae_name: str = field(default=None, init=False)
    sd_vae_hash: str = field(default=None, init=False)

    is_api: bool = field(default=False, init=False)

    latents_after_sampling = []
    pixels_after_sampling = []
    dynamic_clip_skip_schedule: list | None = field(default=None, init=False)
    dynamic_clip_skip_sets: dict | None = field(default=None, init=False)

    def __post_init__(self):
        if self.sampler_index is not None:
            print("sampler_index argument for StableDiffusionProcessing does not do anything; use sampler_name", file=sys.stderr)

        self.comments = {}

        if self.styles is None:
            self.styles = []

        self.sampler_noise_scheduler_override = None

        self.extra_generation_params = self.extra_generation_params or {}
        self.override_settings = self.override_settings or {}
        self.script_args = self.script_args or {}

        self.refiner_checkpoint_info = None

        if not self.seed_enable_extras:
            self.subseed = -1
            self.subseed_strength = 0
            self.seed_resize_from_h = 0
            self.seed_resize_from_w = 0

        self.cached_uc = StableDiffusionProcessing.cached_uc
        self.cached_c = StableDiffusionProcessing.cached_c
        self.cached_perp_uc = [None, None]

        self.dynamic_clip_skip_schedule = None
        self.dynamic_clip_skip_sets = None

        self.extra_result_images = []
        self.latents_after_sampling = []
        self.pixels_after_sampling = []
        self.modified_noise = None

    def fill_fields_from_opts(self):
        self.s_min_uncond = self.s_min_uncond if self.s_min_uncond is not None else opts.s_min_uncond
        self.s_churn = self.s_churn if self.s_churn is not None else opts.s_churn
        self.s_tmin = self.s_tmin if self.s_tmin is not None else opts.s_tmin
        self.s_tmax = (self.s_tmax if self.s_tmax is not None else opts.s_tmax) or float('inf')
        self.s_noise = self.s_noise if self.s_noise is not None else opts.s_noise

    @property
    def sd_model(self):
        return shared.sd_model

    @sd_model.setter
    def sd_model(self, value):
        pass

    @property
    def scripts(self):
        return self.scripts_value

    @scripts.setter
    def scripts(self, value):
        self.scripts_value = value

        if self.scripts_value and self.script_args_value and not self.scripts_setup_complete:
            self.setup_scripts()

    @property
    def script_args(self):
        return self.script_args_value

    @script_args.setter
    def script_args(self, value):
        self.script_args_value = value

        if self.scripts_value and self.script_args_value and not self.scripts_setup_complete:
            self.setup_scripts()

    def setup_scripts(self):
        self.scripts_setup_complete = True

        self.scripts.setup_scrips(self, is_ui=not self.is_api)

    def comment(self, text):
        self.comments[text] = 1

    def txt2img_image_conditioning(self, x, width=None, height=None):
        self.is_using_inpainting_conditioning = self.sd_model.model.conditioning_key in {'hybrid', 'concat'}

        return txt2img_image_conditioning(self.sd_model, x, width or self.width, height or self.height)

    def edit_image_conditioning(self, source_image):
        conditioning_image = shared.sd_model.encode_first_stage(source_image).mode()

        return conditioning_image

    def inpainting_image_conditioning(self, source_image, latent_image, image_mask=None, round_image_mask=True):
        self.is_using_inpainting_conditioning = True

        # Handle the different mask inputs
        if image_mask is not None:
            if torch.is_tensor(image_mask):
                conditioning_mask = image_mask
            else:
                conditioning_mask = np.array(image_mask.convert("L"))
                conditioning_mask = conditioning_mask.astype(np.float32) / 255.0
                conditioning_mask = torch.from_numpy(conditioning_mask[None, None])

                if round_image_mask:
                    # Caller is requesting a discretized mask as input, so we round to either 1.0 or 0.0
                    conditioning_mask = torch.round(conditioning_mask)

        else:
            conditioning_mask = source_image.new_ones(1, 1, *source_image.shape[-2:])

        # Create another latent image, this time with a masked version of the original input.
        # Smoothly interpolate between the masked and unmasked latent conditioning image using a parameter.
        conditioning_mask = conditioning_mask.to(device=source_image.device, dtype=source_image.dtype)
        conditioning_image = torch.lerp(
            source_image,
            source_image * (1.0 - conditioning_mask),
            getattr(self, "inpainting_mask_weight", shared.opts.inpainting_mask_weight)
        )

        # Encode the new masked image using first stage of network.
        conditioning_image = self.sd_model.get_first_stage_encoding(self.sd_model.encode_first_stage(conditioning_image))

        # Create the concatenated conditioning tensor to be fed to `c_concat`
        conditioning_mask = torch.nn.functional.interpolate(conditioning_mask, size=latent_image.shape[-2:])
        conditioning_mask = conditioning_mask.expand(conditioning_image.shape[0], -1, -1, -1)
        image_conditioning = torch.cat([conditioning_mask, conditioning_image], dim=1)
        image_conditioning = image_conditioning.to(shared.device).type(self.sd_model.dtype)

        return image_conditioning

    def img2img_image_conditioning(self, source_image, latent_image, image_mask=None, round_image_mask=True):
        source_image = devices.cond_cast_float(source_image)

        if self.sd_model.cond_stage_key == "edit":
            return self.edit_image_conditioning(source_image)

        if self.sampler.conditioning_key in {'hybrid', 'concat'}:
            return self.inpainting_image_conditioning(source_image, latent_image, image_mask=image_mask, round_image_mask=round_image_mask)

        if self.sampler.model_wrap.inner_model.is_sdxl_inpaint:
            return self.inpainting_image_conditioning(source_image, latent_image, image_mask=image_mask)

        # Dummy zero conditioning if we're not using inpainting or depth model.
        return latent_image.new_zeros(latent_image.shape[0], 5, 1, 1)

    def init(self, all_prompts, all_seeds, all_subseeds):
        pass

    def sample(self, conditioning, unconditional_conditioning, seeds, subseeds, subseed_strength, prompts):
        raise NotImplementedError()

    def close(self):
        self.sampler = None
        self._klein_init_reference = None
        self._init_reference = None
        self.c = None
        self.uc = None
        if not opts.persistent_cond_cache:
            StableDiffusionProcessing.cached_c = [None, None, None]
            StableDiffusionProcessing.cached_uc = [None, None, None]
            native_pipeline.clear_cond_cache()

    def get_token_merging_ratio(self, for_hr=False):
        if for_hr:
            return self.token_merging_ratio_hr or opts.token_merging_ratio_hr or self.token_merging_ratio or opts.token_merging_ratio

        return self.token_merging_ratio or opts.token_merging_ratio

    def setup_prompts(self):
        if isinstance(self.prompt,list):
            self.all_prompts = self.prompt
        elif isinstance(self.negative_prompt, list):
            self.all_prompts = [self.prompt] * len(self.negative_prompt)
        else:
            self.all_prompts = self.batch_size * self.n_iter * [self.prompt]

        if isinstance(self.negative_prompt, list):
            self.all_negative_prompts = self.negative_prompt
        else:
            self.all_negative_prompts = [self.negative_prompt] * len(self.all_prompts)

        if len(self.all_prompts) != len(self.all_negative_prompts):
            raise RuntimeError(f"Received a different number of prompts ({len(self.all_prompts)}) and negative prompts ({len(self.all_negative_prompts)})")

        self.all_prompts = [shared.prompt_styles.apply_styles_to_prompt(x, self.styles) for x in self.all_prompts]
        self.all_negative_prompts = [shared.prompt_styles.apply_negative_styles_to_prompt(x, self.styles) for x in self.all_negative_prompts]

        self.main_prompt = self.all_prompts[0]
        self.main_negative_prompt = self.all_negative_prompts[0]

    @staticmethod
    def _prompt_has_schedule(prompt_text: str) -> bool:
        if not prompt_text or "[" not in prompt_text:
            return False
        try:
            tree = prompt_parser.schedule_parser.parse(prompt_text)
        except Exception:
            return (
                prompt_parser.get_learned_conditioning_prompt_schedules([prompt_text], 10) != [[[10, prompt_text]]]
                or prompt_parser.get_learned_conditioning_prompt_schedules([prompt_text], 20) != [[[20, prompt_text]]]
            )
        return any(sub.data in ("scheduled", "alternate") for sub in tree.iter_subtrees())

    @classmethod
    def _prompts_have_schedule(cls, required_prompts) -> bool:
        return any(cls._prompt_has_schedule(pr) for pr in required_prompts if isinstance(pr, str))

    def _can_skip_uncond_at_cfg1(self, cfg_scale, *, is_hr: bool = False) -> bool:
        """Return True ONLY when CFG==1.0 and no script/patch/refiner/perp_neg requires uncond."""
        from modules import script_callbacks, sd_samplers_common
        if cfg_scale is None:
            return False
        try:
            if not math.isclose(float(cfg_scale), 1.0):
                return False
        except (TypeError, ValueError):
            return False
        if getattr(self, "perp_neg_scale", 0.0) or getattr(self, "hr_perp_neg_scale", 0.0):
            return False
        sd_model = self.sd_model or shared.sd_model
        if sd_model is not None and getattr(sd_model, "cond_stage_key", None) == "edit":
            return False
        ref_cfg, _, _ = sd_samplers_common.get_refiner_overrides(self)
        if ref_cfg is not None and not math.isclose(float(ref_cfg), 1.0):
            return False
        forge_objs = getattr(sd_model, "forge_objects", None) if sd_model is not None else None
        unet = getattr(forge_objs, "unet", None) if forge_objs is not None else None
        mopts = getattr(unet, "model_options", None) if unet is not None else None
        if isinstance(mopts, dict):
            if mopts.get("disable_cfg1_optimization"):
                return False
            for key in ("sampler_cfg_function", "sampler_pre_cfg_function", "sampler_post_cfg_function", "conditioning_modifiers"):
                if mopts.get(key):
                    return False
        cb_map = getattr(script_callbacks, "callback_map", None) or {}
        if cb_map.get("callbacks_cfg_denoiser") or cb_map.get("callbacks_after_cfg"):
            return False
        runner = getattr(self, "scripts", None)
        if runner is not None:
            s_args = getattr(self, "script_args", None) or ()
            candidates = list(getattr(runner, "alwayson_scripts", None) or ()) + list(getattr(runner, "scripts", None) or ())
            for sc in candidates:
                cls_name = type(sc).__name__.lower()
                mod_name = getattr(type(sc), "__module__", "").lower()
                needs_guard = any(
                    tok in cls_name or tok in mod_name
                    for tok in ("cfg", "guidance", "pag", "sag", "slg", "perp", "reference", "controlnet", "mahiro", "apg", "nag", "dynthres", "classic_unet")
                )
                if not needs_guard:
                    fn = getattr(type(sc), "process_before_every_sampling", None)
                    base_fn = getattr(scripts.Script, "process_before_every_sampling", None)
                    needs_guard = fn is not None and fn is not base_fn
                if not needs_guard:
                    continue
                a_from = getattr(sc, "args_from", None)
                a_to = getattr(sc, "args_to", None)
                if isinstance(a_from, int) and isinstance(a_to, int) and a_from < a_to and s_args:
                    slice_args = s_args[a_from:a_to]
                    if any(
                        (isinstance(v, bool) and v)
                        or getattr(v, "enabled", False)
                        or (isinstance(v, dict) and v.get("enabled"))
                        for v in slice_args
                    ):
                        return False
                elif a_from is None or a_to is None:
                    return False
        return True

    def cached_params(self, required_prompts, steps, extra_network_data, hires_steps=None, use_old_scheduling=False):
        """Returns parameters that invalidate the cond cache if changed"""

        has_schedule = self._prompts_have_schedule(required_prompts)
        is_sdxl = bool(getattr(shared.sd_model, "is_sdxl", False))
        cond_w = getattr(required_prompts, "width", self.width) if is_sdxl else None
        cond_h = getattr(required_prompts, "height", self.height) if is_sdxl else None
        return (
            required_prompts,
            steps if has_schedule else None,
            hires_steps if has_schedule else None,
            use_old_scheduling if has_schedule else None,
            opts.CLIP_stop_at_last_layers,
            opts.dynamic_clip_skip_enabled,
            opts.dynamic_clip_skip_start,
            opts.dynamic_clip_skip_use_schedule,
            opts.dynamic_clip_skip_schedule_values,
            shared.sd_model.sd_checkpoint_info,
            extra_network_data,
            opts.sdxl_crop_left,
            opts.sdxl_crop_top,
            opts.sdxl_zero_neg if is_sdxl else None,
            cond_w,
            cond_h,
            opts.sd_unet_dtype,
            opts.emphasis,
            opts.use_old_emphasis_implementation,
            getattr(opts, "sd_text_encoder", "Automatic"),
            id(getattr(shared.sd_model, "cond_stage_model", None)),
        )

    def _minimal_clip_skip(self):
        model = self.sd_model or shared.sd_model
        cond_model = getattr(model, "cond_stage_model", None) if model is not None else None
        return getattr(cond_model, "minimal_clip_skip", 1)

    def _build_dynamic_clip_skip_schedule(self, total_steps, start):
        schedule = []
        current = int(start)
        for _ in range(total_steps):
            schedule.append(current)
            if current > 2:
                current -= 1
            if current < 2:
                current = 2
        return schedule

    def _parse_dynamic_schedule(self, total_steps, minimal_clip_skip):
        raw = opts.dynamic_clip_skip_schedule_values or ""
        parts = [p.strip() for p in raw.replace(";", ",").split(",") if p.strip() != ""]
        values = []
        for p in parts:
            try:
                v = int(float(p))
                v = max(v, 2, minimal_clip_skip)
                v = min(v, 12)
                values.append(v)
            except Exception:
                continue

        if not values:
            return None

        schedule = []
        for i in range(total_steps):
            idx = min(i, len(values) - 1)
            schedule.append(values[idx])
        return schedule

    def get_conds_with_caching(self, function, required_prompts, steps, caches, extra_network_data, hires_steps=None):
        """
        Returns the result of calling function(shared.sd_model, required_prompts, steps)
        using a cache to store the result if the same arguments have been used before.

        cache is an array containing two elements. The first element is a tuple
        representing the previously used arguments, or None if no arguments
        have been used before. The second element is where the previously
        computed result is stored.

        caches is a list with items described above.
        """

        if shared.opts.use_old_scheduling:
            old_schedules = prompt_parser.get_learned_conditioning_prompt_schedules(required_prompts, steps, hires_steps, False)
            new_schedules = prompt_parser.get_learned_conditioning_prompt_schedules(required_prompts, steps, hires_steps, True)
            if old_schedules != new_schedules:
                self.extra_generation_params["Old prompt editing timelines"] = True

        cached_params = self.cached_params(required_prompts, steps, extra_network_data, hires_steps, shared.opts.use_old_scheduling)

        for cache in caches:
            if cache[0] is not None and cached_params == cache[0]:
                if len(cache) > 2:
                    modules.sd_hijack.model_hijack.extra_generation_params.update(cache[2])
                return cache[1]

        cache = caches[0]

        with devices.autocast():
            cache[1] = function(shared.sd_model, required_prompts, steps, hires_steps, shared.opts.use_old_scheduling)
            if len(cache) > 2:
                cache[2] = modules.sd_hijack.model_hijack.extra_generation_params

        cache[0] = cached_params
        return cache[1]

    def _prepare_perp_neg(self, prompts, width, height, steps, caches, extra_network_data, total_steps=None, is_hr=False):
        cleaned_prompts, perp_clauses, has_perp = prompt_parser.extract_perp_neg_clauses(prompts)
        if not has_perp:
            return prompts, None, 0.0
        cleaned = prompt_parser.SdConditioning(cleaned_prompts, copy_from=prompts)
        perp_texts = [", ".join(text for text, _ in clauses) if clauses else "" for clauses in perp_clauses]
        perp_conds = prompt_parser.SdConditioning(perp_texts, width=width, height=height, is_negative_prompt=True)
        perp_uc = self.get_conds_with_caching(prompt_parser.get_multicond_learned_conditioning, perp_conds, steps, caches, extra_network_data, total_steps)
        neg_scale = max((scale for clauses in perp_clauses for _, scale in clauses), default=0.0)
        if not is_hr or "Perp-Neg scale" not in self.extra_generation_params:
            self.extra_generation_params["Perp-Neg scale"] = neg_scale
        return cleaned, perp_uc, neg_scale

    def setup_conds(self):
        prompts = prompt_parser.SdConditioning(self.prompts, width=self.width, height=self.height)
        negative_prompts = prompt_parser.SdConditioning(self.negative_prompts, width=self.width, height=self.height, is_negative_prompt=True)

        sampler_config = sd_samplers.find_sampler_config(self.sampler_name)
        total_steps = sampler_config.total_steps(self.steps) if sampler_config else self.steps
        prompts, self.perp_uc, self.perp_neg_scale = self._prepare_perp_neg(prompts, self.width, self.height, total_steps, [self.cached_perp_uc], self.extra_network_data)
        self.step_multiplier = total_steps // self.steps
        self.firstpass_steps = total_steps

        self.dynamic_clip_skip_schedule = None
        self.dynamic_clip_skip_sets = None

        if opts.dynamic_clip_skip_enabled:
            minimal_clip_skip = self._minimal_clip_skip()
            schedule = None
            custom_schedule_used = False

            if opts.dynamic_clip_skip_use_schedule:
                schedule = self._parse_dynamic_schedule(total_steps, minimal_clip_skip)
                custom_schedule_used = schedule is not None

            if schedule is None:
                start_clip_skip = max(int(opts.dynamic_clip_skip_start), 2, minimal_clip_skip)
                start_clip_skip = min(start_clip_skip, 12)
                schedule = self._build_dynamic_clip_skip_schedule(total_steps, start_clip_skip)
            else:
                start_clip_skip = schedule[0] if schedule else max(int(opts.dynamic_clip_skip_start), 2, minimal_clip_skip)

            unique_clip_skips = list(dict.fromkeys(schedule))

            original_clip_skip = opts.CLIP_stop_at_last_layers
            cond_sets = {}
            try:
                for clip_skip in unique_clip_skips:
                    opts.CLIP_stop_at_last_layers = clip_skip
                    uc = self.get_conds_with_caching(negative_cond_function(negative_prompts), negative_prompts, total_steps, [self.cached_uc], self.extra_network_data)
                    c = self.get_conds_with_caching(prompt_parser.get_multicond_learned_conditioning, prompts, total_steps, [self.cached_c], self.extra_network_data)
                    cond_sets[clip_skip] = (c, uc)
            finally:
                opts.CLIP_stop_at_last_layers = original_clip_skip

            self.dynamic_clip_skip_schedule = schedule
            self.dynamic_clip_skip_sets = cond_sets

            selected_clip_skip = schedule[0] if len(schedule) > 0 else original_clip_skip
            selected_clip_skip = selected_clip_skip if selected_clip_skip in cond_sets else original_clip_skip
            if selected_clip_skip in cond_sets:
                self.c, self.uc = cond_sets[selected_clip_skip]
            else:
                self.uc = self.get_conds_with_caching(negative_cond_function(negative_prompts), negative_prompts, total_steps, [self.cached_uc], self.extra_network_data)
                self.c = self.get_conds_with_caching(prompt_parser.get_multicond_learned_conditioning, prompts, total_steps, [self.cached_c], self.extra_network_data)

            self.clip_skip = start_clip_skip
            if custom_schedule_used:
                self.extra_generation_params["Dynamic clip skip schedule"] = opts.dynamic_clip_skip_schedule_values or ",".join(map(str, schedule))
            else:
                self.extra_generation_params["Dynamic clip skip"] = f"{start_clip_skip}->2"
                self.extra_generation_params["Dynamic clip skip start"] = start_clip_skip
        else:
            if self._can_skip_uncond_at_cfg1(self.cfg_scale, is_hr=False):
                self.uc = None
            else:
                self.uc = self.get_conds_with_caching(negative_cond_function(negative_prompts), negative_prompts, total_steps, [self.cached_uc], self.extra_network_data)
            self.c = self.get_conds_with_caching(prompt_parser.get_multicond_learned_conditioning, prompts, total_steps, [self.cached_c], self.extra_network_data)
            self.clip_skip = opts.CLIP_stop_at_last_layers

    def get_conds(self):
        return self.c, self.uc

    def parse_extra_network_prompts(self):
        self.prompts, self.extra_network_data = native_pipeline.parse_prompts(self.sd_model, self.prompts)

    def save_samples(self) -> bool:
        """Returns whether generated images need to be written to disk"""
        return opts.samples_save and not self.do_not_save_samples and (opts.save_incomplete_images or not state.interrupted and not state.skipped)


class Processed:
    def __init__(self, p: StableDiffusionProcessing, images_list, seed=-1, info="", subseed=None, all_prompts=None, all_negative_prompts=None, all_seeds=None, all_subseeds=None, index_of_first_image=0, infotexts=None, comments="", extra_images_list=[], media=None):
        self.images = images_list
        self.extra_images = extra_images_list
        self.media = media or []
        self.prompt = p.prompt
        self.negative_prompt = p.negative_prompt
        self.seed = seed
        self.subseed = subseed
        self.subseed_strength = p.subseed_strength
        self.info = info
        self.comments = "".join(f"{comment}\n" for comment in p.comments)
        self.width = p.width
        self.height = p.height
        self.sampler_name = p.sampler_name
        self.cfg_scale = p.cfg_scale
        self.image_cfg_scale = getattr(p, 'image_cfg_scale', None)
        self.steps = p.steps
        self.batch_size = p.batch_size
        self.restore_faces = p.restore_faces
        self.face_restoration_model = opts.face_restoration_model if p.restore_faces else None
        self.sd_model_name = p.sd_model_name
        self.sd_model_hash = p.sd_model_hash
        self.sd_vae_name = p.sd_vae_name
        self.sd_vae_hash = p.sd_vae_hash
        self.seed_resize_from_w = p.seed_resize_from_w
        self.seed_resize_from_h = p.seed_resize_from_h
        self.denoising_strength = getattr(p, 'denoising_strength', None)
        self.extra_generation_params = p.extra_generation_params
        self.index_of_first_image = index_of_first_image
        self.styles = p.styles
        self.job_timestamp = state.job_timestamp
        self.clip_skip = opts.CLIP_stop_at_last_layers
        self.token_merging_ratio = p.token_merging_ratio
        self.token_merging_ratio_hr = p.token_merging_ratio_hr

        self.eta = p.eta
        self.s_churn = p.s_churn
        self.s_tmin = p.s_tmin
        self.s_tmax = p.s_tmax
        self.s_noise = p.s_noise
        self.s_min_uncond = p.s_min_uncond
        self.sampler_noise_scheduler_override = p.sampler_noise_scheduler_override
        self.prompt = self.prompt if not isinstance(self.prompt, list) else self.prompt[0]
        self.negative_prompt = self.negative_prompt if not isinstance(self.negative_prompt, list) else self.negative_prompt[0]
        self.seed = int(self.seed if not isinstance(self.seed, list) else self.seed[0]) if self.seed is not None else -1
        self.subseed = int(self.subseed if not isinstance(self.subseed, list) else self.subseed[0]) if self.subseed is not None else -1
        self.is_using_inpainting_conditioning = p.is_using_inpainting_conditioning

        self.all_prompts = all_prompts or p.all_prompts or [self.prompt]
        self.all_negative_prompts = all_negative_prompts or p.all_negative_prompts or [self.negative_prompt]
        self.all_seeds = all_seeds or p.all_seeds or [self.seed]
        self.all_subseeds = all_subseeds or p.all_subseeds or [self.subseed]
        self.infotexts = infotexts or [info] * len(images_list)
        self.version = program_version()

    def js(self):
        obj = {
            "prompt": self.all_prompts[0],
            "all_prompts": self.all_prompts,
            "negative_prompt": self.all_negative_prompts[0],
            "all_negative_prompts": self.all_negative_prompts,
            "seed": self.seed,
            "all_seeds": self.all_seeds,
            "subseed": self.subseed,
            "all_subseeds": self.all_subseeds,
            "subseed_strength": self.subseed_strength,
            "width": self.width,
            "height": self.height,
            "sampler_name": self.sampler_name,
            "cfg_scale": self.cfg_scale,
            "steps": self.steps,
            "batch_size": self.batch_size,
            "restore_faces": self.restore_faces,
            "face_restoration_model": self.face_restoration_model,
            "sd_model_name": self.sd_model_name,
            "sd_model_hash": self.sd_model_hash,
            "sd_vae_name": self.sd_vae_name,
            "sd_vae_hash": self.sd_vae_hash,
            "seed_resize_from_w": self.seed_resize_from_w,
            "seed_resize_from_h": self.seed_resize_from_h,
            "denoising_strength": self.denoising_strength,
            "extra_generation_params": self.extra_generation_params,
            "index_of_first_image": self.index_of_first_image,
            "infotexts": self.infotexts,
            "styles": self.styles,
            "job_timestamp": self.job_timestamp,
            "clip_skip": self.clip_skip,
            "is_using_inpainting_conditioning": self.is_using_inpainting_conditioning,
            "version": self.version,
        }

        return json.dumps(obj, default=lambda o: None)

    def infotext(self, p: StableDiffusionProcessing, index):
        return create_infotext(p, self.all_prompts, self.all_seeds, self.all_subseeds, comments=[], position_in_batch=index % self.batch_size, iteration=index // self.batch_size)

    def get_token_merging_ratio(self, for_hr=False):
        return self.token_merging_ratio_hr if for_hr else self.token_merging_ratio


def create_random_tensors(shape, seeds, subseeds=None, subseed_strength=0.0, seed_resize_from_h=0, seed_resize_from_w=0, p=None):
    g = rng.ImageRNG(shape, seeds, subseeds=subseeds, subseed_strength=subseed_strength, seed_resize_from_h=seed_resize_from_h, seed_resize_from_w=seed_resize_from_w)
    return g.next()


class DecodedSamples(list):
    already_decoded = True


def decode_latent_batch(model, batch, target_device=None, check_for_nans=False):
    samples = DecodedSamples()
    if getattr(shared.opts, 'batch_seed_exact_parity', True) and isinstance(batch, torch.Tensor) and batch.shape[0] > 1:
        for i in range(batch.shape[0]):
            samples.append(decode_first_stage(model, batch[i:i + 1]).to(target_device)[0])
        return samples
    samples_pytorch = decode_first_stage(model, batch).to(target_device)

    for x in samples_pytorch:
        samples.append(x)

    return samples


def get_fixed_seed(seed):
    if seed == '' or seed is None:
        seed = -1
    elif isinstance(seed, str):
        try:
            seed = int(seed)
        except Exception:
            seed = -1

    if seed == -1:
        return int(random.randrange(4294967294))

    return seed


def fix_seed(p):
    p.seed = get_fixed_seed(p.seed)
    p.subseed = get_fixed_seed(p.subseed)


def program_version():
    import launch

    res = launch.git_tag()
    if res == "<none>":
        res = None

    return res


def _non_native_text_encoder_infotext(sd_model):
    if native_pipeline.applies(sd_model):
        return None
    selected = getattr(opts, "sd_text_encoder", "Automatic")
    if not selected or selected in ("Automatic", "None"):
        return None
    if not getattr(sd_model, "_separate_te_loaded", False):
        return None
    from modules import sd_text_encoder
    te_info = getattr(sd_text_encoder.current_text_encoder_option, "te_info", None)
    if te_info is None or not getattr(te_info, "filename", None):
        return None
    return sd_text_encoder.infotext_name(te_info)


def create_infotext(p, all_prompts, all_seeds, all_subseeds, comments=None, iteration=0, position_in_batch=0, use_main_prompt=False, index=None, all_negative_prompts=None, batch_offset=0):
    """
    this function is used to generate the infotext that is stored in the generated images, it's contains the parameters that are required to generate the imagee
    Args:
        p: StableDiffusionProcessing
        all_prompts: list[str]
        all_seeds: list[int]
        all_subseeds: list[int]
        comments: list[str]
        iteration: int
        position_in_batch: int
        use_main_prompt: bool
        index: int
        all_negative_prompts: list[str]

    Returns: str

    Extra generation params
    p.extra_generation_params dictionary allows for additional parameters to be added to the infotext
    this can be use by the base webui or extensions.
    To add a new entry, add a new key value pair, the dictionary key will be used as the key of the parameter in the infotext
    the value generation_params can be defined as:
        - str | None
        - List[str|None]
        - callable func(**kwargs) -> str | None

    When defined as a string, it will be used as without extra processing; this is this most common use case.

    Defining as a list allows for parameter that changes across images in the job, for example, the 'Seed' parameter.
    The list should have the same length as the total number of images in the entire job.

    Defining as a callable function allows parameter cannot be generated earlier or when extra logic is required.
    For example 'Hires prompt', due to reasons the hr_prompt might be changed by process in the pipeline or extensions
    and may vary across different images, defining as a static string or list would not work.

    The function takes locals() as **kwargs, as such will have access to variables like 'p' and 'index'.
    the base signature of the function should be:
        func(**kwargs) -> str | None
    optionally it can have additional arguments that will be used in the function:
        func(p, index, **kwargs) -> str | None
    note: for better future compatibility even though this function will have access to all variables in the locals(),
        it is recommended to only use the arguments present in the function signature of create_infotext.
    For actual implementation examples, see StableDiffusionProcessingTxt2Img.init > get_hr_prompt.
    """

    if use_main_prompt:
        index = 0
    elif index is None:
        index = position_in_batch + iteration * p.batch_size

    if all_negative_prompts is None:
        all_negative_prompts = p.all_negative_prompts

    clip_skip = getattr(p, 'clip_skip', opts.CLIP_stop_at_last_layers)
    enable_hr = getattr(p, 'enable_hr', False)
    token_merging_ratio = p.get_token_merging_ratio()
    token_merging_ratio_hr = p.get_token_merging_ratio(for_hr=True)
    merging = (token_merging_ratio > 0 or (enable_hr and token_merging_ratio_hr > 0)) and not native_pipeline.applies(p.sd_model)

    prompt_text = p.main_prompt if use_main_prompt else all_prompts[index]
    negative_prompt = p.main_negative_prompt if use_main_prompt else all_negative_prompts[index]

    uses_ensd = opts.eta_noise_seed_delta != 0
    if uses_ensd:
        uses_ensd = sd_samplers_common.is_sampler_using_eta_noise_seed_delta(p)

    generation_params = {
        "Steps": p.steps,
        "Sampler": p.sampler_name,
        "Schedule type": p.scheduler,
        "CFG scale": p.cfg_scale,
        "Image CFG scale": getattr(p, 'image_cfg_scale', None),
        "Seed": p.all_seeds[0] if use_main_prompt else all_seeds[index],
        "Face restoration": opts.face_restoration_model if p.restore_faces else None,
        "Size": f"{p.width}x{p.height}",
        "Model hash": p.sd_model_hash if opts.add_model_hash_to_info else None,
        "Model": p.sd_model_name if opts.add_model_name_to_info else None,
        **(native_pipeline.infotext(p) if native_pipeline.applies(p.sd_model) else {"Text encoder": _non_native_text_encoder_infotext(p.sd_model)}),
        "Weights format": getattr(p.sd_model, "weights_info", {}).get("text"),
        "Attention": attention_kernel.infotext(p.sd_model),
        "Compile": torch_compile.infotext(p.sd_model),
        **multigpu.infotext_devices(p.sd_model),
        "VAE hash": p.sd_vae_hash if opts.add_vae_hash_to_info else None,
        "VAE": p.sd_vae_name if opts.add_vae_name_to_info else None,
        **({} if "reflective vae padding" in p.extra_generation_params else {
            "reflective vae padding": "Enabled" if sd_vae.is_vae_reflective_padding_active(p.sd_model) else None,
        }),
        "Variation seed": (None if p.subseed_strength == 0 else (p.all_subseeds[0] if use_main_prompt else all_subseeds[index])),
        "Variation seed strength": (None if p.subseed_strength == 0 else p.subseed_strength),
        "Seed resize from": (None if p.seed_resize_from_w <= 0 or p.seed_resize_from_h <= 0 else f"{p.seed_resize_from_w}x{p.seed_resize_from_h}"),
        "Denoising strength": p.extra_generation_params.get("Denoising strength"),
        "Conditional mask weight": getattr(p, "inpainting_mask_weight", shared.opts.inpainting_mask_weight) if p.is_using_inpainting_conditioning else None,
        "Clip skip": None if clip_skip <= 1 else clip_skip,
        "ENSD": opts.eta_noise_seed_delta if uses_ensd else None,
        "SDXL zero negative": "False" if not opts.sdxl_zero_neg and getattr(p.sd_model, "is_sdxl", False) and not negative_prompt else None,
        "Token merging ratio": None if token_merging_ratio == 0 else token_merging_ratio,
        "Token merging ratio hr": None if not enable_hr or token_merging_ratio_hr == 0 else token_merging_ratio_hr,
        "Token merging stride": opts.token_merging_stride if merging and opts.token_merging_stride != 2 else None,
        "Token merging downsample": opts.token_merging_downsample if merging and opts.token_merging_downsample != 1 else None,
        "Token merging fixed anchors": True if merging and opts.token_merging_no_rand else None,
        "Init image hash": getattr(p, 'init_img_hash', None),
        "RNG": opts.randn_source if opts.randn_source != "GPU" else None,
        "Tiling": "True" if p.tiling else None,
        **p.extra_generation_params,
        "Version": program_version() if opts.add_version_to_infotext else None,
        "User": p.user if opts.add_user_name_to_info else None,
    }

    for key, value in generation_params.items():
        try:
            if isinstance(value, list):
                generation_params[key] = value[index]
            elif callable(value):
                generation_params[key] = value(**locals())
        except Exception:
            errors.report(f'Error creating infotext for key "{key}"', exc_info=True)
            generation_params[key] = None

    generation_params_text = ", ".join([k if k == v else f'{k}: {infotext_utils.quote(v)}' for k, v in generation_params.items() if v is not None])

    negative_prompt_text = f"\nNegative prompt: {negative_prompt}" if negative_prompt else ""

    text = f"{prompt_text}{negative_prompt_text}\n{generation_params_text}"
    return text.strip() if opts.strip_whitespaces else text


role_options = ('sd_text_encoder', 'sd_vae', 'sd_audio_vae', 'sd_latent_upscaler', 'sd_clip_vision', 'sd_audio_encoder')


def _effective_processing_opt(p, key: str):
    overrides = getattr(p, "override_settings", None)
    if isinstance(overrides, dict) and key in overrides:
        return overrides[key]
    return getattr(opts, key, None)


def save_before_highres_fix(p, image, index, seed, prompt):
    """Keep first-pass images in the original samples directory, even with a separate Hires output."""
    info = create_infotext(p, p.all_prompts, p.all_seeds, p.all_subseeds, [], iteration=p.iteration, position_in_batch=index)
    images.save_image(image, p.outpath_samples, "", seed, prompt, opts.samples_format, info=info, p=p, suffix="-before-highres-fix")


def _sample_output_dir(p):
    if getattr(p, "enable_hr", False):
        hires = _effective_processing_opt(p, "outdir_hires_samples")
        if hires and hires.strip():
            return hires
    return getattr(p, "outpath_samples", None)


def _validate_processing_output_dirs(p) -> None:
    """Validate enabled output directories before model loading or sampling."""
    overrides = getattr(p, "override_settings", None)
    if isinstance(overrides, dict) and "samples_save" in overrides:
        save_samples_enabled = (
            bool(overrides["samples_save"])
            and not bool(getattr(p, "do_not_save_samples", False))
            and (bool(_effective_processing_opt(p, "save_incomplete_images")) or (not state.interrupted and not state.skipped))
        )
    else:
        save_samples_fn = getattr(p, "save_samples", None)
        save_samples_enabled = bool(save_samples_fn()) if callable(save_samples_fn) else False

    outpath_samples = _sample_output_dir(p)
    if save_samples_enabled and outpath_samples:
        model_dirs.validate_output_dir(outpath_samples, label="samples output", create=False)
        original = getattr(p, "outpath_samples", None)
        if original and original != outpath_samples and _effective_processing_opt(p, "save_images_before_highres_fix"):
            model_dirs.validate_output_dir(original, label="first pass output", create=False)

    grid_save = bool(_effective_processing_opt(p, "grid_save"))
    grid_only_if_multiple = bool(_effective_processing_opt(p, "grid_only_if_multiple"))
    do_not_save_grid = bool(getattr(p, "do_not_save_grid", False))
    batch_size = int(getattr(p, "batch_size", 1) or 1)
    n_iter = int(getattr(p, "n_iter", 1) or 1)
    outpath_grids = getattr(p, "outpath_grids", None)
    if grid_save and not do_not_save_grid and (batch_size * n_iter > 1 or not grid_only_if_multiple) and outpath_grids:
        model_dirs.validate_output_dir(outpath_grids, label="grid output", create=False)

    save_init_img = bool(_effective_processing_opt(p, "save_init_img"))
    outdir_init_images = _effective_processing_opt(p, "outdir_init_images")
    if getattr(p, "init_images", None) and save_init_img and outdir_init_images:
        model_dirs.validate_output_dir(outdir_init_images, label="init image output", create=False)

    if isinstance(p, StableDiffusionProcessingImg2Img):
        dump_folder = getattr(shared.cmd_opts, "dump_mask", None)
        if dump_folder:
            model_dirs.validate_output_dir(dump_folder, label="mask dump", create=False)


def process_images(p: StableDiffusionProcessing) -> Processed:
    if p.scripts is not None:
        p.scripts.before_process(p)

    _validate_processing_output_dirs(p)

    from modules_forge import easycache_option
    multigpu.sync_thread_device()
    absent_override_opts = {k for k in p.override_settings.keys() if k not in opts.data}
    stored_opts = {
        k: opts.data[k] if k in opts.data else opts.get_default(k)
        for k in p.override_settings.keys()
        if k in opts.data or k in opts.data_labels or k == "sampling_host_mode" or k in easycache_option.OPTION_KEYS or k in multigpu.OPTION_KEYS
    }
    text_encoder_reloaded = False
    load_opts_reloaded = False
    vae_dtype_reloaded = False
    primary_override_applied = False

    try:
        if 'sd_primary_gpu' in p.override_settings:
            opts.set('sd_primary_gpu', p.override_settings['sd_primary_gpu'], is_api=True, run_callbacks=False)
            multigpu.apply_primary_device(p.override_settings['sd_primary_gpu'])
            primary_override_applied = True

        # if no checkpoint override or the override checkpoint can't be found, remove override entry and load opts checkpoint
        # and if after running refiner, the refiner model is not unloaded - webui swaps back to main model here, if model over is present it will be reloaded afterwards
        checkpoint = sd_models.checkpoint_aliases.get(p.override_settings.get('sd_model_checkpoint'))
        if checkpoint is None:
            p.override_settings.pop('sd_model_checkpoint', None)
            # with --skip-load-model-at-start the first load waits for process_images_inner, a script that replaces it may not need a model
            if sd_models.model_data.sd_model is not None or not (cmd_opts.skip_load_model_at_start or getattr(opts, 'skip_load_model_at_start', False)) or p.override_settings:
                sd_models.reload_model_weights_if_changed()

        # a checkpoint that loads now reads its roles from opts, so they are set before it and its load resolves the VAE
        fresh = checkpoint is not None and all(m.filename != checkpoint.filename for m in sd_models.model_data.loaded_sd_models)
        early = [
            k for k in (
                *role_options,
                'sd_unet_device', 'sd_text_encoder_device', 'sd_vae_device',
                'sd_unet_dtype', 'sd_text_encoder_dtype', 'sd_vae_dtype', 'attention_kernel', 'torch_compile',
            )
            if k in p.override_settings
        ] if fresh else []
        text_encoder = opts.sd_text_encoder
        prev_unet_dtype = getattr(opts, 'sd_unet_dtype', 'Automatic')
        prev_te_dtype = getattr(opts, 'sd_text_encoder_dtype', 'Automatic')
        prev_vae_dtype = getattr(opts, 'sd_vae_dtype', 'Automatic')
        prev_attn_kernel = getattr(opts, 'attention_kernel', 'Automatic')
        prev_compile = getattr(opts, 'torch_compile', 'Command line')
        for k in early:
            opts.set(k, p.override_settings[k], is_api=True, run_callbacks=False)

        for k, v in p.override_settings.items():
            if k in early or (primary_override_applied and k == 'sd_primary_gpu'):
                continue

            opts.set(k, v, is_api=True, run_callbacks=False)

            if k == 'sd_model_checkpoint':
                prev_active = sd_models.model_data.sd_model
                prev_cached = next(
                    (m for m in sd_models.model_data.loaded_sd_models if m.filename == checkpoint.filename),
                    None,
                )
                sd_models.reload_model_weights()
                cur_model = sd_models.model_data.sd_model
                if cur_model is not None and cur_model is not prev_cached:
                    # The freshly loaded checkpoint already picked up load options set so far.
                    if prev_cached is prev_active and getattr(opts, 'sd_vae_dtype', 'Automatic') != prev_vae_dtype:
                        vae_dtype_reloaded = True
                    text_encoder = opts.sd_text_encoder
                    prev_unet_dtype = getattr(opts, 'sd_unet_dtype', 'Automatic')
                    prev_te_dtype = getattr(opts, 'sd_text_encoder_dtype', 'Automatic')
                    prev_vae_dtype = getattr(opts, 'sd_vae_dtype', 'Automatic')
                    prev_attn_kernel = getattr(opts, 'attention_kernel', 'Automatic')
                    prev_compile = getattr(opts, 'torch_compile', 'Command line')

            if k == 'sd_vae':
                sd_vae.reload_vae_weights()

            if k == 'reflective_padding_vae_sd':
                sd_vae.refresh_vae_reflective_padding()

        if not fresh:
            if (
                getattr(opts, 'sd_unet_dtype', 'Automatic') != prev_unet_dtype
                or getattr(opts, 'sd_text_encoder_dtype', 'Automatic') != prev_te_dtype
                or getattr(opts, 'attention_kernel', 'Automatic') != prev_attn_kernel
            ):
                from modules import initialize_util
                initialize_util.reload_loaded_model_weights()
                load_opts_reloaded = sd_models.model_data.sd_model is not None
            else:
                if getattr(opts, 'torch_compile', 'Command line') != prev_compile:
                    from modules import initialize_util
                    _prev_model = sd_models.model_data.sd_model
                    initialize_util.reload_model_for_compile_change()
                    load_opts_reloaded = sd_models.model_data.sd_model is not _prev_model and sd_models.model_data.sd_model is not None
                if not load_opts_reloaded and opts.sd_text_encoder != text_encoder:
                    from modules import initialize_util
                    initialize_util.reload_model_for_text_encoder_change()
                    text_encoder_reloaded = True
            if not load_opts_reloaded and getattr(opts, 'sd_vae_dtype', 'Automatic') != prev_vae_dtype and sd_models.model_data.sd_model is not None:
                sd_vae.reload_vae_dtype()
                vae_dtype_reloaded = True

        # backwards compatibility, fix sampler and scheduler if invalid
        sd_samplers.fix_p_invalid_sampler_and_scheduler(p)

        with profiling.Profiler(), dynamic_vram.generation():
            res = process_images_inner(p)

    finally:
        # restore opts to original state
        if p.override_settings_restore_afterwards:
            for k, v in stored_opts.items():
                if k in absent_override_opts:
                    opts.data.pop(k, None)
                else:
                    setattr(opts, k, v)

                if k == 'sd_vae' and sd_models.model_data.sd_model is not None and any(x is sd_models.model_data.sd_model for x in sd_models.model_data.loaded_sd_models):
                    sd_vae.reload_vae_weights()

                if k == 'reflective_padding_vae_sd':
                    sd_vae.refresh_vae_reflective_padding()

            if (text_encoder_reloaded and 'sd_text_encoder' in stored_opts) or load_opts_reloaded:
                sd_models.reload_model_weights(forced_reload=True)
            elif vae_dtype_reloaded and 'sd_vae_dtype' in stored_opts and sd_models.model_data.sd_model is not None:
                sd_vae.reload_vae_dtype()
            if 'sd_primary_gpu' in stored_opts:
                multigpu.apply_primary_device(stored_opts['sd_primary_gpu'])
            elif any(k in stored_opts for k in ('sd_unet_device', 'sd_text_encoder_device', 'sd_vae_device')):
                multigpu.apply_component_devices(sd_models.model_data.sd_model)

    return res


def process_images_inner(p: StableDiffusionProcessing) -> Processed:
    """this is the main loop that both txt2img and img2img use; it calls func_init once inside all the scopes and func_sample once per batch"""

    if isinstance(p.prompt, list):
        assert(len(p.prompt) > 0)
    else:
        assert p.prompt is not None

    seed = get_fixed_seed(p.seed)
    subseed = get_fixed_seed(p.subseed)

    if p.restore_faces is None:
        p.restore_faces = opts.face_restoration

    if p.tiling is None:
        p.tiling = opts.tiling

    if p.refiner_checkpoint not in (None, "", "None", "none"):
        p.refiner_checkpoint_info = sd_models.get_closet_checkpoint_match(p.refiner_checkpoint)
        if p.refiner_checkpoint_info is None:
            raise Exception(f'Could not find checkpoint with name {p.refiner_checkpoint}')

    if sd_models.model_data.sd_model is None:
        sd_models.reload_model_weights()

    refiner_stage.prepare(p)

    if hasattr(shared.sd_model, 'fix_dimensions'):
        p.width, p.height = shared.sd_model.fix_dimensions(p.width, p.height)

    p.sd_model_name = shared.sd_model.sd_checkpoint_info.name_for_extra
    p.sd_model_hash = shared.sd_model.sd_model_hash
    p.sd_vae_name = sd_vae.get_loaded_vae_name()
    p.sd_vae_hash = sd_vae.get_loaded_vae_hash()

    apply_circular_forge(p.sd_model, p.tiling)
    modules.sd_hijack.model_hijack.clear_comments()

    p.fill_fields_from_opts()
    native_pipeline.limit_batch(p)
    p.setup_prompts()

    if isinstance(seed, list):
        p.all_seeds = seed
    else:
        p.all_seeds = [int(seed) + (x if p.subseed_strength == 0 else 0) for x in range(len(p.all_prompts))]

    if isinstance(subseed, list):
        p.all_subseeds = subseed
    else:
        p.all_subseeds = [int(subseed) + x for x in range(len(p.all_prompts))]

    if os.path.exists(cmd_opts.embeddings_dir) and not p.do_not_reload_embeddings:
        model_hijack.embedding_db.load_textual_inversion_embeddings()

    if p.scripts is not None:
        p.scripts.process(p)

    infotexts = []
    output_images = []
    media_results = []
    with torch.inference_mode():
        with devices.autocast():
            p.init(p.all_prompts, p.all_seeds, p.all_subseeds)

            # for OSX, loading the model during sampling changes the generated picture, so it is loaded here
            if shared.opts.live_previews_enable and opts.show_progress_type == "Approx NN" and not native_pipeline.applies(p.sd_model):
                sd_vae_approx.model()

            vae_nan.sync_upcast_attn()

        if state.job_count == -1:
            state.job_count = p.n_iter

        def main_infotext():
            orig_main_prompt = p.main_prompt
            orig_main_negative_prompt = p.main_negative_prompt
            try:
                if shared.opts.enable_prompt_comments_def:
                    unstripped_main = getattr(p, 'unstripped_main_prompt', None)
                    if unstripped_main is not None and (getattr(p, 'stripped_main_prompt_snapshot', None) is None or p.main_prompt == p.stripped_main_prompt_snapshot):
                        p.main_prompt = unstripped_main
                    unstripped_neg = getattr(p, 'unstripped_main_negative_prompt', None)
                    if unstripped_neg is not None and (getattr(p, 'stripped_main_negative_prompt_snapshot', None) is None or p.main_negative_prompt == p.stripped_main_negative_prompt_snapshot):
                        p.main_negative_prompt = unstripped_neg
                else:
                    p.main_prompt = comments_parser.strip_comments(p.main_prompt)
                    p.main_negative_prompt = comments_parser.strip_comments(p.main_negative_prompt)
                return create_infotext(
                    p,
                    p.all_prompts,
                    p.all_seeds,
                    p.all_subseeds,
                    use_main_prompt=True,
                    all_negative_prompts=p.all_negative_prompts,
                )
            finally:
                p.main_prompt = orig_main_prompt
                p.main_negative_prompt = orig_main_negative_prompt

        for n in range(p.n_iter):
            p.iteration = n

            if state.skipped:
                state.skipped = False

            if state.interrupted or state.stopping_generation:
                break

            sd_models.reload_model_weights_if_changed()  # model can be changed for example by refiner
            multigpu.apply_component_devices(p.sd_model)
            # on the base patcher, before extra_networks clones it for the LoRA
            torch_compile.reconcile(p.sd_model, args_parser.args)

            p.sd_model.forge_objects = p.sd_model.forge_objects_original.shallow_copy()
            p.prompts = p.all_prompts[n * p.batch_size:(n + 1) * p.batch_size]
            p.negative_prompts = p.all_negative_prompts[n * p.batch_size:(n + 1) * p.batch_size]
            p.seeds = p.all_seeds[n * p.batch_size:(n + 1) * p.batch_size]
            p.subseeds = p.all_subseeds[n * p.batch_size:(n + 1) * p.batch_size]

            latent_channels = getattr(shared.sd_model, 'latent_channels', opt_C)
            p.rng = rng.ImageRNG((latent_channels, p.height // opt_f, p.width // opt_f), p.seeds, subseeds=p.subseeds, subseed_strength=p.subseed_strength, seed_resize_from_h=p.seed_resize_from_h, seed_resize_from_w=p.seed_resize_from_w)

            if p.scripts is not None:
                p.scripts.before_process_batch(p, batch_number=n, prompts=p.prompts, seeds=p.seeds, subseeds=p.subseeds)

            if len(p.prompts) == 0:
                break

            p.parse_extra_network_prompts()

            if not p.disable_extra_networks:
                extra_networks.activate(p, p.extra_network_data)

            p.sd_model.forge_objects = p.sd_model.forge_objects_after_applying_lora.shallow_copy()
            dynamic_vram.track(p.sd_model.forge_objects)
            torch_compile.new_batch(p.sd_model)

            if p.scripts is not None:
                p.scripts.process_batch(p, batch_number=n, prompts=p.prompts, seeds=p.seeds, subseeds=p.subseeds)

            native = native_pipeline.applies(p.sd_model)
            if not native:
                p.setup_conds()
                dynamic_vram.after_stage()

            p.extra_generation_params.update(model_hijack.extra_generation_params)

            # params.txt should be saved after scripts.process_batch, since the
            # infotext could be modified by that callback
            # Example: a wildcard processed by process_batch sets an extra model
            # strength, which is saved as "Model Strength: 1.0" in the infotext
            if n == 0 and not cmd_opts.no_prompt_history:
                with open(os.path.join(paths.data_path, "params.txt"), "w", encoding="utf8") as file:
                    processed = Processed(p, [])
                    file.write(processed.infotext(p, 0))

            for comment in model_hijack.comments:
                p.comment(comment)

            if p.n_iter > 1:
                shared.state.job = f"Batch {n+1} out of {p.n_iter}"

            with sampling_link.generation(p) if not native else contextlib.nullcontext():
                if native:
                    samples_ddim = native_pipeline.generate(p)
                elif opts.sampling_host_mode == "a1111":
                    samples_ddim = p.sample(conditioning=p.c, unconditional_conditioning=p.uc, seeds=p.seeds, subseeds=p.subseeds, subseed_strength=p.subseed_strength, prompts=p.prompts)
                else:
                    with refiner_stage.sampling_pass(p):
                        samples_ddim = sampling_host.sample_processing(p, opts.sampling_host_mode)
            if not native:
                dynamic_vram.after_stage()

            if samples_ddim is None and getattr(p, "txt2img_upscale", False) and (state.interrupted or state.skipped):
                break
            if samples_ddim is not None:
                for x_sample in samples_ddim:
                    p.latents_after_sampling.append(x_sample)
            else:
                print("Warning: samples_ddim is None. Skipping latent processing.")

            if p.scripts is not None:
                ps = scripts.PostSampleArgs(samples_ddim)
                p.scripts.post_sample(p, ps)
                samples_ddim = ps.samples

            has_batch_postprocess = False
            if p.scripts is not None:
                base_pb = getattr(scripts.Script, "postprocess_batch", None)
                base_pbl = getattr(scripts.Script, "postprocess_batch_list", None)
                active_scripts = list(getattr(p.scripts, "alwayson_scripts", None) or ()) + list(getattr(p.scripts, "scripts", None) or ())
                has_batch_postprocess = any(
                    (getattr(type(sc), "postprocess_batch", None) is not base_pb)
                    or (getattr(type(sc), "postprocess_batch_list", None) is not base_pbl)
                    for sc in active_scripts
                )

            if getattr(samples_ddim, 'already_decoded', False):
                x_samples_ddim = samples_ddim
            else:
                devices.test_for_nans(samples_ddim, "unet")

                if opts.sd_vae_decode_method != 'Full':
                    p.extra_generation_params['VAE Decoder'] = opts.sd_vae_decode_method
                decode_target = shared.device if (not has_batch_postprocess and getattr(shared.device, "type", "cpu") != "cpu") else devices.cpu
                x_samples_ddim = decode_latent_batch(p.sd_model, samples_ddim, target_device=decode_target, check_for_nans=True)
                dynamic_vram.after_stage()

            x_samples_ddim = torch.stack(x_samples_ddim).float() if isinstance(x_samples_ddim, list) else x_samples_ddim.float()
            if opts.sampling_host_mode != "nativo" and not native:
                x_samples_ddim = x_samples_ddim.add(1.0).mul_(0.5).clamp_(0.0, 1.0)

            del samples_ddim

            devices.torch_gc()

            state.nextjob()

            if p.scripts is not None:
                if has_batch_postprocess:
                    p.scripts.postprocess_batch(p, x_samples_ddim, batch_number=n)

                p.prompts = p.all_prompts[n * p.batch_size:(n + 1) * p.batch_size]
                p.negative_prompts = p.all_negative_prompts[n * p.batch_size:(n + 1) * p.batch_size]

                if has_batch_postprocess:
                    batch_params = scripts.PostprocessBatchListArgs(list(x_samples_ddim))
                    p.scripts.postprocess_batch_list(p, batch_params, batch_number=n)
                    x_samples_ddim = batch_params.images

            x_samples_uint8_np = None
            if not has_batch_postprocess and isinstance(x_samples_ddim, torch.Tensor) and x_samples_ddim.ndim == 4:
                x_samples_uint8_np = (
                    x_samples_ddim.clamp(0.0, 1.0)
                    .mul_(255.0)
                    .to(torch.uint8)
                    .permute(0, 2, 3, 1)
                    .contiguous()
                    .cpu()
                    .numpy()
                )

            def _restore_commented_prompts(batch_prompts, all_prompts_fallback, unstripped, snapshot, batch_offset):
                restored = list(batch_prompts)
                for j in range(len(restored)):
                    global_idx = batch_offset + j
                    if unstripped is not None and snapshot is not None:
                        if global_idx < len(unstripped) and global_idx < len(snapshot) and restored[j] == snapshot[global_idx]:
                            restored[j] = unstripped[global_idx]
                    elif all_prompts_fallback is not None and global_idx < len(all_prompts_fallback):
                        restored[j] = all_prompts_fallback[global_idx]
                return restored

            def infotext(index=0):
                if shared.opts.enable_prompt_comments_def:
                    batch_offset = n * p.batch_size
                    commented_prompts = _restore_commented_prompts(
                        p.prompts,
                        getattr(p, 'all_prompts', None),
                        getattr(p, 'unstripped_all_prompts', None),
                        getattr(p, 'stripped_all_prompts_snapshot', None),
                        batch_offset,
                    )
                    commented_negative_prompts = _restore_commented_prompts(
                        p.negative_prompts,
                        getattr(p, 'all_negative_prompts', None),
                        getattr(p, 'unstripped_all_negative_prompts', None),
                        getattr(p, 'stripped_all_negative_prompts_snapshot', None),
                        batch_offset,
                    )
                    return create_infotext(p, commented_prompts, p.seeds, p.subseeds, use_main_prompt=False, index=index, all_negative_prompts=commented_negative_prompts, batch_offset=n * p.batch_size)
                else:
                    clean_prompts = [comments_parser.strip_comments(prompt) for prompt in p.prompts]
                    clean_negative_prompts = [comments_parser.strip_comments(negative_prompt) for negative_prompt in p.negative_prompts]
                    return create_infotext(p, clean_prompts, p.seeds, p.subseeds, use_main_prompt=False, index=index, all_negative_prompts=clean_negative_prompts, batch_offset=n * p.batch_size)

            save_samples = p.save_samples()
            sample_dir = _sample_output_dir(p)

            for i, x_sample in enumerate(x_samples_ddim):
                p.batch_index = i

                if x_samples_uint8_np is not None:
                    x_sample = x_samples_uint8_np[i]
                else:
                    x_sample = 255. * np.moveaxis(x_sample.cpu().numpy(), 0, 2)
                    x_sample = x_sample.astype(np.uint8)

                if p.restore_faces:
                    if save_samples and opts.save_images_before_face_restoration:
                        images.save_image(Image.fromarray(x_sample), sample_dir, "", p.seeds[i], p.prompts[i], opts.samples_format, info=infotext(i), p=p, suffix="-before-face-restoration")

                    devices.torch_gc()

                    x_sample = modules.face_restoration.restore_faces(x_sample)
                    devices.torch_gc()

                image = Image.fromarray(x_sample)

                if p.scripts is not None:
                    pp = scripts.PostprocessImageArgs(image)
                    p.scripts.postprocess_image(p, pp)
                    image = pp.image

                mask_for_overlay = getattr(p, "mask_for_overlay", None)

                if not shared.opts.overlay_inpaint:
                    overlay_image = None
                elif getattr(p, "overlay_images", None) is not None and i < len(p.overlay_images):
                    overlay_image = p.overlay_images[i]
                else:
                    overlay_image = None

                if p.scripts is not None:
                    ppmo = scripts.PostProcessMaskOverlayArgs(i, mask_for_overlay, overlay_image)
                    p.scripts.postprocess_maskoverlay(p, ppmo)
                    mask_for_overlay, overlay_image = ppmo.mask_for_overlay, ppmo.overlay_image

                if p.color_corrections is not None and i < len(p.color_corrections):
                    if save_samples and opts.save_images_before_color_correction:
                        image_without_cc, _ = apply_overlay(image, p.paste_to, overlay_image, keep_original=False)
                        images.save_image(image_without_cc, sample_dir, "", p.seeds[i], p.prompts[i], opts.samples_format, info=infotext(i), p=p, suffix="-before-color-correction")
                    image = apply_color_correction(p.color_corrections[i], image)

                # If the intention is to show the output from the model
                # that is being composited over the original image,
                # we need to keep the original image around
                # and use it in the composite step.
                need_orig_denoised = mask_for_overlay is not None and (opts.return_mask_composite or opts.save_mask_composite)
                image, original_denoised_image = apply_overlay(image, p.paste_to, overlay_image, keep_original=need_orig_denoised)

                p.pixels_after_sampling.append(image)

                if p.scripts is not None:
                    pp = scripts.PostprocessImageArgs(image)
                    p.scripts.postprocess_image_after_composite(p, pp)
                    image = pp.image

                frames = getattr(p, 'native_frames', None) or []
                sounds = getattr(p, 'native_audio', None) or []
                has_media = i < len(frames) or i < len(sounds)
                save_preview_png = save_samples and (not has_media or getattr(opts, 'media_save_preview_png', True))
                if save_preview_png:
                    images.save_image(image, sample_dir, "", p.seeds[i], p.prompts[i], opts.samples_format, info=infotext(i), p=p)

                text = infotext(i)
                infotexts.append(text)
                if opts.enable_pnginfo:
                    image.info["parameters"] = text
                output_images.append(image)
                if save_samples:
                    saved_arg = getattr(image, 'already_saved_as', None) if save_preview_png else f"{media.next_sample_stem(p, image, p.seeds[i], p.prompts[i])}.png"
                else:
                    saved_arg = None
                media_results += native_pipeline.media(p, i, text, saved_arg)

                if mask_for_overlay is not None:
                    if opts.return_mask or opts.save_mask:
                        image_mask = mask_for_overlay.convert('RGB')
                        if save_samples and opts.save_mask:
                            images.save_image(image_mask, sample_dir, "", p.seeds[i], p.prompts[i], opts.samples_format, info=infotext(i), p=p, suffix="-mask")
                        if opts.return_mask:
                            output_images.append(image_mask)

                    if opts.return_mask_composite or opts.save_mask_composite:
                        image_mask_composite = Image.composite(original_denoised_image.convert('RGBA').convert('RGBa'), Image.new('RGBa', image.size), images.resize_image(2, mask_for_overlay, image.width, image.height).convert('L')).convert('RGBA')
                        if save_samples and opts.save_mask_composite:
                            images.save_image(image_mask_composite, sample_dir, "", p.seeds[i], p.prompts[i], opts.samples_format, info=infotext(i), p=p, suffix="-mask-composite")
                        if opts.return_mask_composite:
                            output_images.append(image_mask_composite)

            del x_samples_ddim
            x_samples_uint8_np = None

        if not infotexts:
            infotexts.append(Processed(p, []).infotext(p, 0))

        p.color_corrections = None

        index_of_first_image = 0
        unwanted_grid_because_of_img_count = len(output_images) < 2 and opts.grid_only_if_multiple
        if (opts.return_grid or opts.grid_save) and not p.do_not_save_grid and not unwanted_grid_because_of_img_count:
            grid = images.image_grid(output_images, p.batch_size)

            if opts.return_grid:
                text = main_infotext()
                infotexts.insert(0, text)
                if opts.enable_pnginfo:
                    grid.info["parameters"] = text
                output_images.insert(0, grid)
                index_of_first_image = 1
            if opts.grid_save:
                images.save_image(grid, p.outpath_grids, "grid", p.all_seeds[0], p.all_prompts[0], opts.grid_format, info=main_infotext(), short_filename=not opts.grid_extended_filename, p=p, grid=True)

    if not p.disable_extra_networks and p.extra_network_data:
        extra_networks.deactivate(p, p.extra_network_data)

    res = Processed(
        p,
        images_list=output_images,
        seed=p.all_seeds[0],
        info=infotexts[0],
        subseed=p.all_subseeds[0],
        index_of_first_image=index_of_first_image,
        infotexts=infotexts,
        extra_images_list=p.extra_result_images,
        media=media_results,
    )
    media.remember(p, res)

    if p.scripts is not None:
        p.scripts.postprocess(p, res)

    return res


def old_hires_fix_first_pass_dimensions(width, height):
    """old algorithm for auto-calculating first pass size"""

    desired_pixel_count = 512 * 512
    actual_pixel_count = width * height
    scale = math.sqrt(desired_pixel_count / actual_pixel_count)
    width = math.ceil(scale * width / 64) * 64
    height = math.ceil(scale * height / 64) * 64

    return width, height


@dataclass(repr=False)
class StableDiffusionProcessingTxt2Img(StableDiffusionProcessing):
    enable_hr: bool = False
    denoising_strength: float = 0.75
    firstphase_width: int = 0
    firstphase_height: int = 0
    hr_scale: float = 2.0
    hr_upscaler: str = None
    hr_second_pass_steps: int = 0
    hr_resize_x: int = 0
    hr_resize_y: int = 0
    hr_checkpoint_name: str = None
    hr_sampler_name: str = None
    hr_scheduler: str = None
    hr_prompt: str = ''
    hr_negative_prompt: str = ''
    hr_cfg: float = 1.0
    hr_shift: float = None
    hr_use_beta_sigmas: bool = None
    hr_use_karras_sigmas: bool = None
    hr_use_exponential_sigmas: bool = None
    hr_use_dynamic_shifting: bool = None
    hr_mu_by_resolution: bool = None
    hr_ztsnr: bool = None
    force_task_id: str = None

    cached_hr_uc = [None, None, None]
    cached_hr_c = [None, None, None]

    hr_checkpoint_info: dict = field(default=None, init=False)
    hr_upscale_to_x: int = field(default=0, init=False)
    hr_upscale_to_y: int = field(default=0, init=False)
    truncate_x: int = field(default=0, init=False)
    truncate_y: int = field(default=0, init=False)
    applied_old_hires_behavior_to: tuple = field(default=None, init=False)
    latent_scale_mode: dict = field(default=None, init=False)
    hr_c: tuple | None = field(default=None, init=False)
    hr_uc: tuple | None = field(default=None, init=False)
    all_hr_prompts: list = field(default=None, init=False)
    all_hr_negative_prompts: list = field(default=None, init=False)
    hr_prompts: list = field(default=None, init=False)
    hr_negative_prompts: list = field(default=None, init=False)
    hr_extra_network_data: list = field(default=None, init=False)
    _hr_prompt_was_empty: bool = field(default=False, init=False)
    _hr_negative_prompt_was_empty: bool = field(default=False, init=False)

    def __post_init__(self):
        super().__post_init__()

        if self.firstphase_width != 0 or self.firstphase_height != 0:
            self.hr_upscale_to_x = self.width
            self.hr_upscale_to_y = self.height
            self.width = self.firstphase_width
            self.height = self.firstphase_height

        self.cached_hr_uc = StableDiffusionProcessingTxt2Img.cached_hr_uc
        self.cached_hr_c = StableDiffusionProcessingTxt2Img.cached_hr_c
        self.cached_hr_perp_uc = [None, None]
        self.hr_perp_uc = None
        self.hr_perp_neg_scale = 0.0

    def calculate_target_resolution(self):
        if opts.use_old_hires_fix_width_height and self.applied_old_hires_behavior_to != (self.width, self.height):
            self.hr_resize_x = self.width
            self.hr_resize_y = self.height
            self.hr_upscale_to_x = self.width
            self.hr_upscale_to_y = self.height

            self.width, self.height = old_hires_fix_first_pass_dimensions(self.width, self.height)
            self.applied_old_hires_behavior_to = (self.width, self.height)

        if self.hr_resize_x == 0 and self.hr_resize_y == 0:
            self.extra_generation_params["Hires upscale"] = self.hr_scale
            self.hr_upscale_to_x = int(self.width * self.hr_scale)
            self.hr_upscale_to_y = int(self.height * self.hr_scale)
        else:
            self.extra_generation_params["Hires resize"] = f"{self.hr_resize_x}x{self.hr_resize_y}"

            if self.hr_resize_y == 0:
                self.hr_upscale_to_x = self.hr_resize_x
                self.hr_upscale_to_y = self.hr_resize_x * self.height // self.width
            elif self.hr_resize_x == 0:
                self.hr_upscale_to_x = self.hr_resize_y * self.width // self.height
                self.hr_upscale_to_y = self.hr_resize_y
            else:
                target_w = self.hr_resize_x
                target_h = self.hr_resize_y
                src_ratio = self.width / self.height
                dst_ratio = self.hr_resize_x / self.hr_resize_y

                if src_ratio < dst_ratio:
                    self.hr_upscale_to_x = self.hr_resize_x
                    self.hr_upscale_to_y = self.hr_resize_x * self.height // self.width
                else:
                    self.hr_upscale_to_x = self.hr_resize_y * self.width // self.height
                    self.hr_upscale_to_y = self.hr_resize_y

                self.truncate_x = (self.hr_upscale_to_x - target_w) // opt_f
                self.truncate_y = (self.hr_upscale_to_y - target_h) // opt_f

    def init(self, all_prompts, all_seeds, all_subseeds):
        if self.enable_hr:
            self.extra_generation_params["Denoising strength"] = self.denoising_strength

            if self.hr_checkpoint_name and self.hr_checkpoint_name != 'Use same checkpoint':
                self.hr_checkpoint_info = sd_models.get_closet_checkpoint_match(self.hr_checkpoint_name)

                if self.hr_checkpoint_info is None:
                    raise Exception(f'Could not find checkpoint with name {self.hr_checkpoint_name}')

                self.extra_generation_params["Hires checkpoint"] = self.hr_checkpoint_info.short_title

            if self.hr_sampler_name is not None and self.hr_sampler_name != self.sampler_name:
                self.extra_generation_params["Hires sampler"] = self.hr_sampler_name

            def get_hr_prompt(p, index, prompt_text, use_main_prompt=False, **kwargs):
                if use_main_prompt:
                    hr_prompt = getattr(p, 'unstripped_hr_main_prompt', None) if shared.opts.enable_prompt_comments_def else None
                    if hr_prompt is not None and getattr(p, 'stripped_hr_main_prompt_snapshot', None) is not None and getattr(p, 'hr_main_prompt', None) != p.stripped_hr_main_prompt_snapshot:
                        hr_prompt = None
                    has_unstripped = hr_prompt is not None
                    if hr_prompt is None:
                        hr_prompt = getattr(p, 'hr_main_prompt', None)
                    if hr_prompt is None:
                        hr_prompt = p.all_hr_prompts[index]
                    if not shared.opts.enable_prompt_comments_def:
                        hr_prompt = comments_parser.strip_comments(hr_prompt)
                        target_prompt = comments_parser.strip_comments(prompt_text)
                    elif has_unstripped or getattr(p, 'unstripped_main_prompt', None) is None:
                        target_prompt = prompt_text
                    else:
                        target_prompt = comments_parser.strip_comments(prompt_text)
                    return hr_prompt if hr_prompt != target_prompt else None
                hr_prompt = p.all_hr_prompts[kwargs.get("batch_offset", 0) + index]
                return hr_prompt if hr_prompt != (comments_parser.strip_comments(prompt_text) if shared.opts.enable_prompt_comments_def else prompt_text) else None

            def get_hr_negative_prompt(p, index, negative_prompt, use_main_prompt=False, **kwargs):
                if use_main_prompt:
                    hr_negative_prompt = getattr(p, 'unstripped_hr_main_negative_prompt', None) if shared.opts.enable_prompt_comments_def else None
                    if hr_negative_prompt is not None and getattr(p, 'stripped_hr_main_negative_prompt_snapshot', None) is not None and getattr(p, 'hr_main_negative_prompt', None) != p.stripped_hr_main_negative_prompt_snapshot:
                        hr_negative_prompt = None
                    has_unstripped = hr_negative_prompt is not None
                    if hr_negative_prompt is None:
                        hr_negative_prompt = getattr(p, 'hr_main_negative_prompt', None)
                    if hr_negative_prompt is None:
                        hr_negative_prompt = p.all_hr_negative_prompts[index]
                    if not shared.opts.enable_prompt_comments_def:
                        hr_negative_prompt = comments_parser.strip_comments(hr_negative_prompt)
                        target_neg = comments_parser.strip_comments(negative_prompt)
                    elif has_unstripped or getattr(p, 'unstripped_main_negative_prompt', None) is None:
                        target_neg = negative_prompt
                    else:
                        target_neg = comments_parser.strip_comments(negative_prompt)
                    return hr_negative_prompt if hr_negative_prompt != target_neg else None
                hr_negative_prompt = p.all_hr_negative_prompts[kwargs.get("batch_offset", 0) + index]
                return hr_negative_prompt if hr_negative_prompt != (comments_parser.strip_comments(negative_prompt) if shared.opts.enable_prompt_comments_def else negative_prompt) else None

            self.extra_generation_params["Hires prompt"] = get_hr_prompt
            self.extra_generation_params["Hires negative prompt"] = get_hr_negative_prompt

            self.extra_generation_params["Hires CFG Scale"] = self.hr_cfg

            if self.hr_scheduler is None:
                self.hr_scheduler = self.scheduler
            # Native and Alter samplers also need the override on PNG round-trips.
            self.extra_generation_params["Hires schedule type"] = self.hr_scheduler if self.hr_scheduler != self.scheduler else None

            self.latent_scale_mode = shared.latent_upscale_modes.get(self.hr_upscaler, None) if self.hr_upscaler is not None else shared.latent_upscale_modes.get(shared.latent_upscale_default_mode, "nearest")
            if self.enable_hr and self.latent_scale_mode is None:
                if not any(x.name == self.hr_upscaler for x in shared.sd_upscalers):
                    raise Exception(f"could not find upscaler named {self.hr_upscaler}")

            self.calculate_target_resolution()

            if not state.processing_has_refined_job_count:
                if state.job_count == -1:
                    state.job_count = self.n_iter
                if getattr(self, 'txt2img_upscale', False):
                    total_steps = (self.hr_second_pass_steps or self.steps) * state.job_count
                else:
                    total_steps = (self.steps + (self.hr_second_pass_steps or self.steps)) * state.job_count
                    state.job_count *= 2
                shared.total_tqdm.updateTotal(total_steps)
                state.processing_has_refined_job_count = True

            if self.hr_second_pass_steps:
                self.extra_generation_params["Hires steps"] = self.hr_second_pass_steps

            if self.hr_upscaler is not None:
                self.extra_generation_params["Hires upscaler"] = self.hr_upscaler

    def sample(self, conditioning, unconditional_conditioning, seeds, subseeds, subseed_strength, prompts):
        self.sampler = sd_samplers.create_sampler(self.sampler_name, self.sd_model)

        if self.firstpass_image is not None and self.enable_hr:
            # here we don't need to generate image, we just take self.firstpass_image and prepare it for hires fix

            if self.latent_scale_mode is None:
                image = np.array(self.firstpass_image).astype(np.float32) / 255.0 * 2.0 - 1.0
                image = np.moveaxis(image, 2, 0)

                samples = None
                decoded_samples = torch.asarray(np.expand_dims(image, 0))

            else:
                image = np.array(self.firstpass_image).astype(np.float32) / 255.0
                image = np.moveaxis(image, 2, 0)
                image = torch.from_numpy(np.expand_dims(image, axis=0))
                image = image.to(shared.device, dtype=torch.float32)

                if opts.sd_vae_encode_method != 'Full':
                    self.extra_generation_params['VAE Encoder'] = opts.sd_vae_encode_method

                samples = images_tensor_to_samples(image, approximation_indexes.get(opts.sd_vae_encode_method), self.sd_model)
                dynamic_vram.after_stage()
                decoded_samples = None
                devices.torch_gc()

        else:
            # here we generate an image normally

            x = self.rng.next()

            self.sd_model.forge_objects = self.sd_model.forge_objects_after_applying_lora.shallow_copy()
            apply_token_merging(self.sd_model, self.get_token_merging_ratio())
            sampling_link.patch_unet(self)

            if self.scripts is not None:
                self.scripts.process_before_every_sampling(self,
                                                        x=x,
                                                        noise=x,
                                                        c=conditioning,
                                                        uc=unconditional_conditioning)

            if self.modified_noise is not None:
                x = self.modified_noise
                self.modified_noise = None

            with refiner_stage.sampling_pass(self):
                samples = self.sampler.sample(self, x, conditioning, unconditional_conditioning, image_conditioning=self.txt2img_image_conditioning(x))
            del x

            if not self.enable_hr:
                return samples

            dynamic_vram.after_stage()
            devices.torch_gc()

            if self.latent_scale_mode is None:
                save_before_hr = self.save_samples() and opts.save_images_before_highres_fix
                decode_dev = devices.cpu if save_before_hr else shared.device
                decoded_samples = torch.stack(decode_latent_batch(self.sd_model, samples, target_device=decode_dev, check_for_nans=True)).to(dtype=torch.float32)
                dynamic_vram.after_stage()
            else:
                decoded_samples = None

        self.sampler = None
        if self.hr_checkpoint_info is not None or self.sd_model is not sd_models.model_data.sd_model:
            with sd_models.SkipWritingToConfig():
                sd_models.reload_model_weights(info=self.hr_checkpoint_info)
        torch_compile.reconcile(self.sd_model, args_parser.args)

        return self.sample_hr_pass(samples, decoded_samples, seeds, subseeds, subseed_strength, prompts)

    def sample_hr_pass(self, samples, decoded_samples, seeds, subseeds, subseed_strength, prompts):
        if shared.state.interrupted:
            return samples

        self.is_hr_pass = True
        target_width = self.hr_upscale_to_x
        target_height = self.hr_upscale_to_y

        def gallery_batch(tensor):
            # An upscale has one source image but one noise sample per seed.
            # Resize and encode once, then materialize independent batch rows.
            if self.firstpass_image is not None and len(seeds) > 1 and tensor.shape[0] == 1:
                return tensor.expand(len(seeds), *tensor.shape[1:]).contiguous()
            return tensor

        def save_intermediate(image, index):
            """saves image before applying hires fix, if enabled in options; takes as an argument either an image or batch with latent space images"""

            if not self.save_samples() or not opts.save_images_before_highres_fix:
                return

            if not isinstance(image, Image.Image):
                image = sd_samplers.sample_to_image(image, index, approximation=0)

            save_before_highres_fix(self, image, index, seeds[index], prompts[index])

        img2img_sampler_name = self.hr_sampler_name or self.sampler_name

        try:
            with sampling_link.hr_generation(self):
                self.sampler = sd_samplers.create_sampler(img2img_sampler_name, self.sd_model)

                if self.latent_scale_mode is not None:
                    for i in range(samples.shape[0]):
                        save_intermediate(samples, i)

                    samples = torch.nn.functional.interpolate(samples, size=(target_height // opt_f, target_width // opt_f), mode=self.latent_scale_mode["mode"], antialias=self.latent_scale_mode["antialias"])

                    samples = gallery_batch(samples)

                    # Avoid making the inpainting conditioning unless necessary as
                    # this does need some extra compute to decode / encode the image again.
                    if getattr(self, "inpainting_mask_weight", shared.opts.inpainting_mask_weight) < 1.0:
                        image_conditioning = self.img2img_image_conditioning(decode_first_stage(self.sd_model, samples), samples)
                    else:
                        image_conditioning = self.txt2img_image_conditioning(samples)
                else:
                    from modules import upscaler_utils

                    lowres_samples = torch.clamp((decoded_samples + 1.0) / 2.0, min=0.0, max=1.0)
                    save_before_hr = self.save_samples() and opts.save_images_before_highres_fix

                    upscaled_tensor = None
                    if not save_before_hr and self.firstpass_image is None and (
                        lowres_samples.device.type != "cpu" or upscaler_utils.is_spandrel_tensor_upscaler(self.hr_upscaler)
                    ):
                        upscaled_tensor = upscaler_utils.upscale_tensor_rgb(
                            lowres_samples,
                            target_width,
                            target_height,
                            upscaler_name=self.hr_upscaler,
                        )

                    if upscaled_tensor is not None:
                        decoded_samples = upscaled_tensor.to(shared.device, dtype=torch.float32)
                    else:
                        lowres_u8 = lowres_samples.mul(255.0).clamp_(0.0, 255.0).to(dtype=torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
                        batch_u8 = []
                        with upscaler_utils.upscaler_session():
                            for i, x_u8 in enumerate(lowres_u8):
                                image = Image.fromarray(x_u8)

                                save_intermediate(image, i)

                                image = images.resize_image(0, image, target_width, target_height, upscaler_name=self.hr_upscaler)
                                batch_u8.append(np.array(image if image.mode == 'RGB' else image.convert('RGB')))

                        decoded_samples = torch.from_numpy(np.stack(batch_u8, axis=0)).to(device=shared.device).permute(0, 3, 1, 2).float().div_(255.0)

                    if opts.sd_vae_encode_method != 'Full':
                        self.extra_generation_params['VAE Encoder'] = opts.sd_vae_encode_method
                    samples = images_tensor_to_samples(decoded_samples, approximation_indexes.get(opts.sd_vae_encode_method))

                    samples = gallery_batch(samples)
                    image_conditioning = self.img2img_image_conditioning(gallery_batch(decoded_samples), samples)

                dynamic_vram.after_stage()
                if self.firstpass_image is None:
                    shared.state.nextjob()

                samples = samples[:, :, self.truncate_y//2:samples.shape[2]-(self.truncate_y+1)//2, self.truncate_x//2:samples.shape[3]-(self.truncate_x+1)//2]

                self.rng = rng.ImageRNG(samples.shape[1:], self.seeds, subseeds=self.subseeds, subseed_strength=self.subseed_strength, seed_resize_from_h=self.seed_resize_from_h, seed_resize_from_w=self.seed_resize_from_w)
                noise = self.rng.next()

                # GC now before running the next img2img to prevent running out of memory
                devices.torch_gc()

                if not self.disable_extra_networks:
                    with devices.autocast():
                        extra_networks.activate(self, self.hr_extra_network_data)

                encode_conds = self.hr_c is None
                with devices.autocast():
                    self.calculate_hr_conds()
                if encode_conds:
                    dynamic_vram.after_stage()

                self.sd_model.forge_objects = self.sd_model.forge_objects_after_applying_lora.shallow_copy()
                apply_token_merging(self.sd_model, self.get_token_merging_ratio(for_hr=True))
                sampling_link.patch_unet(self)

                if self.scripts is not None:
                    self.scripts.before_hr(self)
                    self.scripts.process_before_every_sampling(
                        p=self,
                        x=samples,
                        noise=noise,
                        c=self.hr_c,
                        uc=self.hr_uc,
                    )

                if self.modified_noise is not None:
                    noise = self.modified_noise
                    self.modified_noise = None

                with refiner_stage.sampling_pass(self):
                    samples = self.sampler.sample_img2img(self, samples, noise, self.hr_c, self.hr_uc, steps=self.hr_second_pass_steps or self.steps, image_conditioning=image_conditioning)
                dynamic_vram.after_stage()

                self.sampler = None
                devices.torch_gc()

                decoded_samples = decode_latent_batch(self.sd_model, samples, target_device=devices.cpu, check_for_nans=True)

        finally:
            self.is_hr_pass = False
        return decoded_samples

    def close(self):
        super().close()
        self.hr_c = None
        self.hr_uc = None
        self.hr_perp_uc = None
        self.hr_perp_neg_scale = 0.0
        if not opts.persistent_cond_cache:
            StableDiffusionProcessingTxt2Img.cached_hr_uc = [None, None, None]
            StableDiffusionProcessingTxt2Img.cached_hr_c = [None, None, None]

    def setup_prompts(self):
        super().setup_prompts()

        if not self.enable_hr:
            return

        self._hr_prompt_was_empty = (self.hr_prompt == '')
        self._hr_negative_prompt_was_empty = (self.hr_negative_prompt == '')

        if self.hr_prompt == '':
            self.hr_prompt = self.prompt

        if self.hr_negative_prompt == '':
            self.hr_negative_prompt = self.negative_prompt

        if isinstance(self.hr_prompt, list):
            self.all_hr_prompts = self.hr_prompt
        else:
            self.all_hr_prompts = self.batch_size * self.n_iter * [self.hr_prompt]

        if isinstance(self.hr_negative_prompt, list):
            self.all_hr_negative_prompts = self.hr_negative_prompt
        else:
            self.all_hr_negative_prompts = self.batch_size * self.n_iter * [self.hr_negative_prompt]

        self.all_hr_prompts = [shared.prompt_styles.apply_styles_to_prompt(x, self.styles) for x in self.all_hr_prompts]
        self.all_hr_negative_prompts = [shared.prompt_styles.apply_negative_styles_to_prompt(x, self.styles) for x in self.all_hr_negative_prompts]

        self.hr_main_prompt = self.all_hr_prompts[0]
        self.hr_main_negative_prompt = self.all_hr_negative_prompts[0]

    def calculate_hr_conds(self):
        if self.hr_c is not None:
            return

        hr_prompts = prompt_parser.SdConditioning(self.hr_prompts, width=self.hr_upscale_to_x, height=self.hr_upscale_to_y)
        hr_negative_prompts = prompt_parser.SdConditioning(self.hr_negative_prompts, width=self.hr_upscale_to_x, height=self.hr_upscale_to_y, is_negative_prompt=True)

        sampler_config = sd_samplers.find_sampler_config(self.hr_sampler_name or self.sampler_name)
        steps = self.hr_second_pass_steps or self.steps
        total_steps = sampler_config.total_steps(steps) if sampler_config else steps
        hr_prompts, self.hr_perp_uc, self.hr_perp_neg_scale = self._prepare_perp_neg(hr_prompts, self.hr_upscale_to_x, self.hr_upscale_to_y, self.firstpass_steps, [self.cached_hr_perp_uc, self.cached_perp_uc], self.hr_extra_network_data, total_steps, is_hr=True)

        if self.enable_hr:
            if self.hr_cfg < 0 or (self.hr_cfg == 0 and self.cfg_scale == 0):
                self.hr_uc = None
                print('Skipping unconditional conditioning (HR pass) due to negative HR CFG or zero CFG scales. Negative Prompts are ignored.')
                actual_hr_cfg = 0  # For metadata purposes
            elif self.hr_cfg == 0:
                self.hr_cfg = self.cfg_scale
                actual_hr_cfg = self.cfg_scale
                if self._can_skip_uncond_at_cfg1(actual_hr_cfg, is_hr=True):
                    self.hr_uc = None
                else:
                    self.hr_uc = self.get_conds_with_caching(negative_cond_function(hr_negative_prompts), hr_negative_prompts, self.firstpass_steps, [self.cached_hr_uc, self.cached_uc], self.hr_extra_network_data, total_steps)
            else:
                actual_hr_cfg = self.hr_cfg
                if self._can_skip_uncond_at_cfg1(actual_hr_cfg, is_hr=True):
                    self.hr_uc = None
                else:
                    self.hr_uc = self.get_conds_with_caching(negative_cond_function(hr_negative_prompts), hr_negative_prompts, self.firstpass_steps, [self.cached_hr_uc, self.cached_uc], self.hr_extra_network_data, total_steps)

            if self.extra_generation_params.get("Hires CFG Scale", None) == 0:
                self.extra_generation_params["Hires CFG Scale"] = actual_hr_cfg

        self.hr_c = self.get_conds_with_caching(prompt_parser.get_multicond_learned_conditioning, hr_prompts, self.firstpass_steps, [self.cached_hr_c, self.cached_c], self.hr_extra_network_data, total_steps)

    def setup_conds(self):
        if self.is_hr_pass:
            # if we are in hr pass right now, the call is being made from the refiner, and we don't need to setup firstpass cons or switch model
            self.hr_c = None
            self.calculate_hr_conds()
            return

        super().setup_conds()
        if getattr(self, "_refiner_lora_active", False):
            # Do not precompute Hires with the first pass's refiner CLIP.
            return

        self.hr_uc = None
        self.hr_c = None
        self.hr_perp_uc = None
        self.hr_perp_neg_scale = 0.0

        if self.enable_hr and self.hr_checkpoint_info is None:
            if shared.opts.hires_fix_use_firstpass_conds:
                self.calculate_hr_conds()

            elif shared.sd_model.sd_checkpoint_info == sd_models.select_checkpoint():  # if in lowvram mode, we need to calculate conds right away, before the cond NN is unloaded
                with devices.autocast():
                    extra_networks.activate(self, self.hr_extra_network_data)

                self.calculate_hr_conds()

                with devices.autocast():
                    extra_networks.activate(self, self.extra_network_data)

    def get_conds(self):
        if self.is_hr_pass:
            return self.hr_c, self.hr_uc

        return super().get_conds()

    def parse_extra_network_prompts(self):
        res = super().parse_extra_network_prompts()

        if self.enable_hr:
            self.hr_prompts = self.all_hr_prompts[self.iteration * self.batch_size:(self.iteration + 1) * self.batch_size]
            self.hr_negative_prompts = self.all_hr_negative_prompts[self.iteration * self.batch_size:(self.iteration + 1) * self.batch_size]

            self.hr_prompts, self.hr_extra_network_data = native_pipeline.parse_prompts(self.sd_model, self.hr_prompts)

        return res


def dump_mask(p):
    # --dump-mask: the initial image and the mask that img2img processing starts from
    folder = getattr(shared.cmd_opts, 'dump_mask', None)
    if not folder:
        return
    folder = model_dirs.validate_output_dir(folder, label="mask dump", create=True).normalized
    index = len([name for name in os.listdir(folder) if name.endswith('-init.png')])
    if p.init_images and isinstance(p.init_images[0], Image.Image):
        p.init_images[0].save(os.path.join(folder, f'{index:05}-init.png'))
    if isinstance(p.image_mask, Image.Image):
        p.image_mask.save(os.path.join(folder, f'{index:05}-mask.png'))


@dataclass(repr=False)
class StableDiffusionProcessingImg2Img(StableDiffusionProcessing):
    init_images: list = None
    resize_mode: int = 0
    denoising_strength: float = 0.75
    image_cfg_scale: float = None
    mask: Any = None
    mask_blur_x: int = 4
    mask_blur_y: int = 4
    mask_blur: int = None
    mask_round: bool = True
    inpainting_fill: int = 0
    inpaint_full_res: bool = True
    inpaint_full_res_padding: int = 0
    inpainting_mask_invert: int = 0
    initial_noise_multiplier: float = None
    latent_mask: Image = None
    force_task_id: str = None

    image_mask: Any = field(default=None, init=False)

    nmask: torch.Tensor = field(default=None, init=False)
    image_conditioning: torch.Tensor = field(default=None, init=False)
    init_img_hash: str = field(default=None, init=False)
    mask_for_overlay: Image = field(default=None, init=False)
    init_latent: torch.Tensor = field(default=None, init=False)

    def __post_init__(self):
        super().__post_init__()

        self.image_mask = self.mask
        self.mask = None
        self.initial_noise_multiplier = opts.initial_noise_multiplier if self.initial_noise_multiplier is None else self.initial_noise_multiplier

    @property
    def mask_blur(self):
        if self.mask_blur_x == self.mask_blur_y:
            return self.mask_blur_x
        return None

    @mask_blur.setter
    def mask_blur(self, value):
        if isinstance(value, int):
            self.mask_blur_x = value
            self.mask_blur_y = value

    def init(self, all_prompts, all_seeds, all_subseeds):
        dump_mask(self)
        self.extra_generation_params["Denoising strength"] = self.denoising_strength

        self.image_cfg_scale: float = self.image_cfg_scale if shared.sd_model.cond_stage_key == "edit" else None

        if native_pipeline.applies(self.sd_model):
            native_pipeline.fit(self, self.sd_model.family)
        else:
            self.sampler = sd_samplers.create_sampler(self.sampler_name, self.sd_model)
        crop_region = None

        image_mask = self.image_mask

        if image_mask is not None:
            # image_mask is passed in as RGBA by Gradio to support alpha masks,
            # but we still want to support binary masks.
            image_mask = create_binary_mask(image_mask, round=self.mask_round)

            if self.inpainting_mask_invert:
                image_mask = ImageOps.invert(image_mask)
                self.extra_generation_params["Mask mode"] = "Inpaint not masked"

            precise = getattr(opts, "img2img_inpaint_precise_mask", False)
            image_mask, overlay_alpha = _blur_inpaint_mask(image_mask, self.mask_blur_x, self.mask_blur_y, precise)
            if precise:
                self.extra_generation_params["High precision mask"] = True

            if self.mask_blur_x > 0 or self.mask_blur_y > 0:
                self.extra_generation_params["Mask blur"] = self.mask_blur

            if self.inpaint_full_res:
                self.mask_for_overlay = image_mask
                mask = image_mask.convert('L')
                crop_region = masking.get_crop_region_v2(mask, self.inpaint_full_res_padding)
                if crop_region:
                    crop_region = masking.expand_crop_region(crop_region, self.width, self.height, mask.width, mask.height)
                    x1, y1, x2, y2 = crop_region
                    mask = mask.crop(crop_region)
                    image_mask = images.resize_image(2, mask, self.width, self.height)
                    self.paste_to = (x1, y1, x2-x1, y2-y1)
                    self.extra_generation_params["Inpaint area"] = "Only masked"
                    self.extra_generation_params["Masked area padding"] = self.inpaint_full_res_padding
                else:
                    crop_region = None
                    image_mask = None
                    self.mask_for_overlay = None
                    self.inpaint_full_res = False
                    massage = 'Unable to perform "Inpaint Only mask" because mask is blank, switch to img2img mode.'
                    model_hijack.comments.append(massage)
                    logging.info(massage)
            else:
                image_mask = images.resize_image(self.resize_mode, image_mask, self.width, self.height)
                if overlay_alpha is not None:
                    overlay_alpha = _resize_inpaint_alpha(overlay_alpha, self.resize_mode, (self.width, self.height))
                    # Match reForge's existing whole-picture mask strength.
                    overlay_alpha = np.minimum(overlay_alpha * 2, 1.0)
                    self.mask_for_overlay = Image.fromarray(np.rint(overlay_alpha * 255).astype(np.uint8))
                else:
                    np_mask = np.array(image_mask)
                    np_mask = np.clip((np_mask.astype(np.float32)) * 2, 0, 255).astype(np.uint8)
                    self.mask_for_overlay = Image.fromarray(np_mask)

            self.overlay_images = []

        latent_mask = self.latent_mask if self.latent_mask is not None else image_mask

        if self.scripts is not None:
            self.scripts.before_process_init_images(self, dict(crop_region=crop_region, image_mask=image_mask))

        add_color_corrections = opts.img2img_color_correction and self.color_corrections is None
        if add_color_corrections:
            self.color_corrections = []
        imgs = []
        for img in self.init_images:

            # Save init image
            if opts.save_init_img:
                self.init_img_hash = hashlib.md5(img.tobytes()).hexdigest()
                images.save_image(img, path=opts.outdir_init_images, basename=None, forced_filename=self.init_img_hash, save_to_dirs=False, existing_info=img.info)

            image = images.flatten(img, opts.img2img_background_color)

            if crop_region is None and self.resize_mode != 3:
                image = images.resize_image(self.resize_mode, image, self.width, self.height)

            if image_mask is not None:
                if self.mask_for_overlay.size != (image.width, image.height):
                    self.mask_for_overlay = images.resize_image(self.resize_mode, self.mask_for_overlay, image.width, image.height)
                mask_l = self.mask_for_overlay if self.mask_for_overlay.mode == 'L' else self.mask_for_overlay.convert('L')
                overlay = image.convert('RGBA')
                overlay.putalpha(ImageOps.invert(mask_l))
                if overlay_alpha is not None:
                    alpha = _resize_inpaint_alpha(overlay_alpha, self.resize_mode, image.size)
                    overlay._reforge_precise_overlay = (image.convert("RGB"), alpha)
                self.overlay_images.append(overlay)

            # crop_region is not None if we are doing inpaint full res
            if crop_region is not None:
                image = image.crop(crop_region)
                image = images.resize_image(2, image, self.width, self.height)

            if image_mask is not None:
                if self.inpainting_fill != 1:
                    image = masking.fill(image, latent_mask)

                    if self.inpainting_fill == 0:
                        self.extra_generation_params["Masked content"] = 'fill'

            if add_color_corrections:
                self.color_corrections.append(setup_color_correction(image))

            imgs.append(np.array(image if image.mode == 'RGB' else image.convert('RGB')))

        single_input_repeated = False
        if len(imgs) == 1:
            # Encode once for deterministic VAEs and expand to batch_size afterwards instead of repeating B identical copies.
            single_input_repeated = self.batch_size > 1
            batch_images = np.expand_dims(imgs[0], axis=0)
            if self.overlay_images is not None:
                self.overlay_images = self.overlay_images * self.batch_size

            if self.color_corrections is not None and len(self.color_corrections) == 1:
                self.color_corrections = self.color_corrections * self.batch_size

        elif len(imgs) <= self.batch_size:
            self.batch_size = len(imgs)
            batch_images = np.stack(imgs, axis=0)
        else:
            raise RuntimeError(f"bad number of images passed: {len(imgs)}; expecting {self.batch_size} or less")

        image = torch.from_numpy(batch_images).to(device=shared.device).permute(0, 3, 1, 2).float().div_(255.0)

        if native_pipeline.applies(self.sd_model):
            self.init_latent = native_pipeline.init_latent(self, image, latent_mask if image_mask is not None else None)
            if single_input_repeated and self.init_latent.shape[0] == 1:
                self.init_latent = self.init_latent.expand(self.batch_size, *self.init_latent.shape[1:]).contiguous()
            return

        if opts.sd_vae_encode_method != 'Full':
            self.extra_generation_params['VAE Encoder'] = opts.sd_vae_encode_method

        self.init_latent = images_tensor_to_samples(image, approximation_indexes.get(opts.sd_vae_encode_method), self.sd_model)
        if single_input_repeated and self.init_latent.shape[0] == 1:
            self.init_latent = self.init_latent.expand(self.batch_size, *self.init_latent.shape[1:]).contiguous()
        dynamic_vram.after_stage()
        devices.torch_gc()

        if self.resize_mode == 3:
            self.init_latent = torch.nn.functional.interpolate(self.init_latent, size=(self.height // opt_f, self.width // opt_f), mode="bilinear")

        if image_mask is not None:
            init_mask = latent_mask
            latmask_l = init_mask.convert('L').resize((self.init_latent.shape[3], self.init_latent.shape[2]))
            latmask = np.asarray(latmask_l, dtype=np.float32) * (1.0 / 255.0)
            if self.mask_round:
                latmask = np.around(latmask)
            latmask_t = torch.from_numpy(latmask).unsqueeze(0).to(device=shared.device, dtype=devices.dtype)

            self.nmask = latmask_t
            self.mask = 1.0 - latmask_t

            # this needs to be fixed to be done in sample() using actual seeds for batches
            if self.inpainting_fill == 2:
                self.init_latent = torch.lerp(self.init_latent, create_random_tensors(self.init_latent.shape[1:], all_seeds[0:self.init_latent.shape[0]]).to(device=self.init_latent.device, dtype=self.init_latent.dtype), self.nmask.to(dtype=self.init_latent.dtype))
                self.extra_generation_params["Masked content"] = 'latent noise'

            elif self.inpainting_fill == 3:
                self.init_latent = self.init_latent * self.mask.to(dtype=self.init_latent.dtype)
                self.extra_generation_params["Masked content"] = 'latent nothing'

        cond_source_image = (image.expand(self.batch_size, *image.shape[1:]) if single_input_repeated else image) * 2 - 1
        self.image_conditioning = self.img2img_image_conditioning(cond_source_image, self.init_latent, image_mask, self.mask_round)

    def sample(self, conditioning, unconditional_conditioning, seeds, subseeds, subseed_strength, prompts):
        x = self.rng.next()

        if self.initial_noise_multiplier != 1.0:
            self.extra_generation_params["Noise multiplier"] = self.initial_noise_multiplier
            x *= self.initial_noise_multiplier

        self.sd_model.forge_objects = self.sd_model.forge_objects_after_applying_lora.shallow_copy()
        apply_token_merging(self.sd_model, self.get_token_merging_ratio())
        sampling_link.patch_unet(self)

        if self.scripts is not None:
            self.scripts.process_before_every_sampling(self,
                                                    x=self.init_latent,
                                                    noise=x,
                                                    c=conditioning,
                                                    uc=unconditional_conditioning)

        if self.modified_noise is not None:
            x = self.modified_noise
            self.modified_noise = None

        with refiner_stage.sampling_pass(self):
            samples = self.sampler.sample_img2img(self, self.init_latent, x, conditioning, unconditional_conditioning, image_conditioning=self.image_conditioning)

        if self.mask is not None:
            init_lat = self.init_latent.to(device=samples.device, dtype=samples.dtype)
            nmask_t = self.nmask.to(device=samples.device, dtype=samples.dtype)
            mask_t = self.mask.to(device=samples.device, dtype=samples.dtype)
            blended_samples = torch.lerp(init_lat, samples, nmask_t)

            if self.scripts is not None:
                mba = scripts.MaskBlendArgs(samples, nmask_t, init_lat, mask_t, blended_samples)
                self.scripts.on_mask_blend(self, mba)
                blended_samples = mba.blended_latent

            samples = blended_samples

        del x
        devices.torch_gc()

        return samples

    def get_token_merging_ratio(self, for_hr=False):
        return self.token_merging_ratio or ("token_merging_ratio" in self.override_settings and opts.token_merging_ratio) or opts.token_merging_ratio_img2img or opts.token_merging_ratio

