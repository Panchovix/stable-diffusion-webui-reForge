import contextlib
import io
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

import numpy
import safetensors.torch
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_wan_toy_model(weight_value, *, cfg_cls=None, in_dim=16, out_dim=16):
    import comfy.conds
    import comfy.latent_formats
    import comfy.model_base
    import comfy.model_patcher
    import comfy.model_sampling
    import comfy.supported_models

    if cfg_cls is None:
        cfg_cls = comfy.supported_models.WAN21_T2V

    class ToyWanDiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(16, 16, bias=False)
            with torch.no_grad():
                self.proj.weight.copy_(torch.eye(16) * float(weight_value))
            self.dtype = torch.float32

        def forward(self, x, timesteps, context=None, **kwargs):
            shift = context[:, 0, 0].reshape(-1, *[1] * (x.ndim - 1)) if context is not None else 0.0
            return self.proj(x.movedim(1, -1)).movedim(-1, 1) + shift * 0.05

    cfg = cfg_cls({"disable_unet_model_creation": True})
    cfg.unet_config = {"in_dim": in_dim, "out_dim": out_dim, "image_model": "wan2.1"}
    cfg.sampling_settings = {"shift": 5.0}

    class ToyWanModel(comfy.model_base.BaseModel):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.diffusion_model = ToyWanDiT()
            self.model_config = cfg
            self.model_type = comfy.model_base.ModelType.FLOW
            self.model_sampling = type(
                "ToyWanSampling",
                (comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST),
                {},
            )(self.model_config)
            self.latent_format = comfy.latent_formats.Wan21()
            self.memory_usage_factor = 1.0
            self.memory_usage_factor_conds = ()
            self.manual_cast_dtype = None
            self.device = torch.device("cpu")
            self.current_patcher = None
            self.concat_keys = ("concat_latent_image", "concat_mask")
            self.adm_channels = 0

        def apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
            out = self.diffusion_model(x, t, context=c_crossattn)
            if c_concat is not None:
                out = out + c_concat[:, :16].mean() * 0.01
            return out

        def extra_conds(self, **kwargs):
            conds = {}
            if kwargs.get("cross_attn") is not None:
                conds["c_crossattn"] = comfy.conds.CONDCrossAttn(kwargs["cross_attn"])
            if kwargs.get("concat_latent_image") is not None:
                conds["c_concat"] = comfy.conds.CONDNoiseShape(kwargs["concat_latent_image"])
            return conds

    base = ToyWanModel()
    patcher = comfy.model_patcher.ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
    return base, patcher


def save_wan_proj_lora(path, scale):
    down = torch.eye(16)
    up = torch.eye(16) * float(scale)
    safetensors.torch.save_file(
        {
            "lora_unet_proj.lora_down.weight": down,
            "lora_unet_proj.lora_up.weight": up,
            "lora_unet_proj.alpha": torch.tensor(16.0),
        },
        path,
    )


def run_checks():
    lora_ext = os.path.join(ROOT, "extensions-builtin", "Lora")
    if lora_ext not in sys.path:
        sys.path.insert(0, lora_ext)

    import extra_networks_lora
    import networks
    import comfy.model_management
    import comfy.sample
    import comfy.supported_models
    from modules import extra_networks, infotext_utils, sd_models, shared
    from modules.api import models as api_models
    from modules_forge import families, family_controls, family_hints, family_ui, forge_loader, forge_memory, native_pipeline, role_loader, sampling_host, sampling_link
    from modules_forge.comfy_recipes import wan

    by_name = {cls.__name__: cls for cls in comfy.supported_models.models}
    t2v_family = families.describe(by_name["WAN21_T2V"])
    i2v_family = families.describe(by_name["WAN21_I2V"])
    cam22_family = families.describe(by_name["WAN22_Camera"])
    minimax_family = families.describe(by_name["MiniMaxH3"])
    sd15_family = families.describe(by_name["SD15"])

    checks = {}

    class ToyWanVAE:
        def __init__(self):
            self.calls = []
            self.latent_channels = 16
            self.latent_dim = 3

        def encode(self, pixels):
            self.calls.append(tuple(pixels.shape))
            t = ((pixels.shape[0] - 1) // 4) + 1
            return pixels[:t, ::8, ::8, :1].permute(3, 0, 1, 2).unsqueeze(0).repeat(1, 16, 1, 1, 1)

        def decode(self, samples):
            return torch.zeros([samples.shape[0], 1, samples.shape[-2] * 8, samples.shape[-1] * 8, 3])

    class ToyWanEncoder:
        def __init__(self):
            import comfy.model_patcher
            self.cond_stage_model = torch.nn.Module()
            self.patcher = comfy.model_patcher.ModelPatcher(self.cond_stage_model, torch.device("cpu"), torch.device("cpu"))

        def clone(self):
            return self

        def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
            return self.patcher.add_patches(patches, strength_patch, strength_model)

        def encode_from_tokens_scheduled(self, tokens):
            val = 1.0 if "pos" in tokens["text"] else -0.5
            return [[torch.full([1, 2, 4], val), {}]]

        def tokenize(self, text):
            return {"a": [[(1, 1.5 if "reforge:1.5" in text else 1.0)]], "text": text}

    # F2: WanImageToVideo recipe, hints, VIDEO_COND_MODES, and auto-activation
    pos = [[torch.ones([1, 2, 4]), {}]]
    neg = [[torch.zeros([1, 2, 4]), {}]]
    vae = ToyWanVAE()
    start_img = torch.rand([1, 32, 48, 3])
    pad_img = torch.full([1, 32, 48, 3], 0.75)
    clip_out = {"last_hidden_state": torch.ones([1, 2, 4])}

    no_img = wan.wan_image_to_video(pos, neg, vae, 64, 48, 17, 2)
    with_img = wan.wan_image_to_video(pos, neg, vae, 64, 48, 17, 1, start_image=start_img, clip_vision_output=clip_out)
    with_pad = wan.wan_image_to_video(pos, neg, vae, 64, 48, 17, 1, start_image=start_img, ref_pad_image=pad_img)
    checks["F2: wan_image_to_video produces [B,16,(L-1)//4+1,H//8,W//8] latent, mask (0 on frame 0, 1 on rest), ref_pad fill, and clip_vision_output"] = (
        list(no_img[2]["samples"].shape) == [2, 16, 5, 6, 8]
        and "concat_latent_image" not in no_img[0][0][1]
        and list(with_img[0][0][1]["concat_latent_image"].shape) == [1, 16, 5, 6, 8]
        and list(with_img[0][0][1]["concat_mask"].shape) == [1, 1, 5, 6, 8]
        and torch.all(with_img[0][0][1]["concat_mask"][:, :, :1] == 0.0)
        and torch.all(with_img[0][0][1]["concat_mask"][:, :, 1:] == 1.0)
        and torch.allclose(with_img[0][0][1]["concat_latent_image"][0, :, 1:], torch.full([16, 4, 6, 8], 0.5))
        and torch.allclose(with_pad[0][0][1]["concat_latent_image"][0, :, 1:], torch.full([16, 4, 6, 8], 0.75))
        and with_img[0][0][1]["clip_vision_output"] is clip_out
        and with_img[1][0][1]["clip_vision_output"] is clip_out
    )

    img_pil = Image.fromarray(numpy.full((48, 64, 3), 180, dtype=numpy.uint8))
    p_plain = types.SimpleNamespace(width=64, height=48, frames=17, first_frame=None, recipes=None)
    p_first = types.SimpleNamespace(width=64, height=48, frames=17, first_frame=img_pil, recipes=None)
    p_opt_out = types.SimpleNamespace(width=64, height=48, frames=17, first_frame=img_pil, recipes={"wan_i2v": False})
    vc_plain = native_pipeline.video_cond(p_plain, t2v_family)
    vc_first = native_pipeline.video_cond(p_first, t2v_family)
    vc_opt_out = native_pipeline.video_cond(p_opt_out, t2v_family)
    checks["F2: wan_i2v hints, variant detection, VIDEO_COND_MODES, and first_frame auto-activation on WAN21_T2V"] = (
        family_hints.RECIPES["wan_i2v"]["function"] == "wan.wan_image_to_video"
        and family_ui.VIDEO_COND_MODES["wan_i2v"] == "Image"
        and t2v_family.dual_expert == {"boundary": 0.875}
        and i2v_family.dual_expert == {"boundary": 0.900}
        and cam22_family.dual_expert == {"boundary": 0.875}
        and family_controls.detect_variant(t2v_family, "/m/wan2.2_i2v_high_noise_14B_fp8.safetensors") == "i2v"
        and family_ui.video_capabilities(t2v_family, "i2v")["modes"] == ("Text", "Image")
        and family_ui.video_capabilities(i2v_family)["modes"] == ("Text", "Image")
        and vc_plain is None
        and vc_first is not None and vc_first[0] == "wan_i2v"
        and vc_opt_out is None
    )

    # F1: split_expert_sigmas
    high_base, high_patcher = make_wan_toy_model(0.25)
    low_base, low_patcher = make_wan_toy_model(-0.35)
    sigmas = sampling_link.native_sigmas(high_patcher.get_model_object("model_sampling"), "simple", 20, 1.0, sampler="euler")
    s_high, s_low, idx = native_pipeline.split_expert_sigmas(sigmas, 0.875, "sigma")
    step_h, step_l, step_idx = native_pipeline.split_expert_sigmas(sigmas[:5], 0.5, "step")
    zero_h, zero_l, zero_idx = native_pipeline.split_expert_sigmas(sigmas, 0.0, "sigma")
    one_h, one_l, one_idx = native_pipeline.split_expert_sigmas(sigmas, 1.0, "sigma")
    low_denoise_h, low_denoise_l, _ = native_pipeline.split_expert_sigmas(sigmas[idx:], 0.875, "sigma")
    bad_err = []
    for args in ((sigmas, 0.5, "other"), (sigmas, 1.5, "sigma")):
        try:
            native_pipeline.split_expert_sigmas(*args)
        except ValueError as e:
            bad_err.append(str(e))
    checks["F1: split_expert_sigmas splits flow sigmas on boundary, step fraction, edge bounds 0/1, low denoise, and rejects bad inputs"] = (
        idx > 0 and s_high is not None and s_low is not None
        and float(s_high[-1]) == float(s_low[0]) <= 0.875
        and all(float(s) > 0.875 for s in s_high[:-1])
        and (len(s_high) - 1) + (len(s_low) - 1) == len(sigmas) - 1 == 20
        and len(step_h) - 1 == step_idx == 2 and len(step_l) - 1 == 2
        and zero_l is None and len(zero_h) == len(sigmas)
        and one_h is None and len(one_l) == len(sigmas)
        and low_denoise_h is None and len(low_denoise_l) == len(sigmas[idx:])
        and len(bad_err) == 2
    )

    # F1: validation & caching in role_loader.load_dual_expert + forge_memory.unload_patcher
    def make_sd_model(family=t2v_family, high_u=None, filename="/models/wan_high.safetensors"):
        hu = high_u or high_patcher.clone()
        clip_obj = ToyWanEncoder()
        vae_obj = ToyWanVAE()
        return types.SimpleNamespace(
            family=family,
            sd_checkpoint_info=types.SimpleNamespace(title=os.path.basename(filename), filename=filename),
            forge_objects=forge_loader.ForgeSD(hu, clip_obj, vae_obj, None),
            forge_objects_original=forge_loader.ForgeSD(hu, clip_obj, vae_obj, None),
            forge_objects_after_applying_lora=forge_loader.ForgeSD(hu, clip_obj, vae_obj, None),
            current_lora_hash=None,
            lora_matched_keys={},
        )

    def make_p(sd_model, prompt="pos dog", **overrides):
        base_kwargs = dict(
            sd_model=sd_model,
            prompts=[prompt],
            negative_prompts=["neg cat"],
            all_prompts=[prompt],
            all_negative_prompts=["neg cat"],
            seeds=[42],
            all_seeds=[42],
            steps=6,
            cfg_scale=5.0,
            width=64,
            height=48,
            batch_size=1,
            sampler_name="Euler",
            scheduler="Simple",
            frames=17,
            fps=16.0,
            scripts=None,
            extra_generation_params={},
            enable_hr=False,
        )
        base_kwargs.update(overrides)
        return types.SimpleNamespace(**base_kwargs)

    with tempfile.TemporaryDirectory() as tmp:
        low_path = os.path.join(tmp, "wan2.2_t2v_low_noise_14B.safetensors")
        wrong_cls_path = os.path.join(tmp, "sd15_other.safetensors")
        wrong_dim_path = os.path.join(tmp, "wan_36dim.safetensors")
        for fpath in (low_path, wrong_cls_path, wrong_dim_path):
            safetensors.torch.save_file({"dummy": torch.zeros(1)}, fpath)

        load_count = 0
        fake_loaders = {
            low_path: lambda: low_patcher.clone(),
            wrong_cls_path: lambda: make_wan_toy_model(0.1, cfg_cls=comfy.supported_models.SD15)[1],
            wrong_dim_path: lambda: make_wan_toy_model(0.1, in_dim=36, out_dim=16)[1],
        }

        def fake_load_dm(sd, metadata, filename, options, classic=False):
            nonlocal load_count
            load_count += 1
            return fake_loaders[filename]()

        fake_index = {
            low_path: {"role": "diffusion_model", "cls": "WAN21_T2V", "file": low_path, "path": os.path.realpath(low_path)},
            wrong_cls_path: {"role": "diffusion_model", "cls": "SD15", "file": wrong_cls_path, "path": os.path.realpath(wrong_cls_path)},
            wrong_dim_path: {"role": "diffusion_model", "cls": "WAN21_T2V", "file": wrong_dim_path, "path": os.path.realpath(wrong_dim_path)},
        }

        sd_host = make_sd_model()
        with (
            mock.patch.object(role_loader.model_index, "index", return_value=fake_index),
            mock.patch.object(role_loader, "load_diffusion_model", side_effect=fake_load_dm),
            mock.patch.object(comfy.utils, "load_torch_file", return_value=({}, {})),
        ):
            r1_path, r1_patcher = role_loader.load_dual_expert(sd_host, "wan2.2_t2v_low_noise_14B.safetensors", t2v_family, "Automatic")
            r2_path, r2_patcher = role_loader.load_dual_expert(sd_host, "wan2.2_t2v_low_noise_14B", t2v_family, "Automatic")
            cache_hits_ok = (load_count == 1)
            cached_present = (sd_host._dual_expert_cache is not None)
            mismatch_errs = []
            for bad_name in ("sd15_other.safetensors", "wan_36dim.safetensors", "does_not_exist.safetensors"):
                try:
                    role_loader.load_dual_expert(sd_host, bad_name, t2v_family, "Automatic")
                except ValueError as e:
                    mismatch_errs.append(str(e))
            role_loader.load_dual_expert(sd_host, "wan2.2_t2v_low_noise_14B.safetensors", t2v_family, "Automatic")
            forge_memory.unload_models_of(sd_host)
            cached_cleared = (sd_host._dual_expert_cache is None)

        checks["F1: load_dual_expert caches repeating hits, resolves by stem/name, rejects class/dim mismatches & missing files, and unloads cleanly"] = (
            r1_path == r2_path == low_path
            and r1_patcher is not r2_patcher
            and cache_hits_ok
            and len(mismatch_errs) == 3
            and "SD15" in mismatch_errs[0]
            and "36" in mismatch_errs[1]
            and "not found" in mismatch_errs[2]
            and cached_present
            and cached_cleared
        )

    # F1: CPU bit-exact parity vs sequential 2-stage sampling + dynamic high unload between stages + single-expert zero regression
    sigmas6 = sampling_link.native_sigmas(high_patcher.get_model_object("model_sampling"), "simple", 6, 1.0, sampler="euler")
    s6_high, s6_low, _ = native_pipeline.split_expert_sigmas(sigmas6, 0.875, "sigma")
    step6_h, step6_l, _ = native_pipeline.split_expert_sigmas(sigmas6, 0.5, "step")
    latent_empty = torch.zeros([1, 16, 5, 6, 8])
    pos_c = [[torch.full([1, 2, 4], 1.0), {}]]
    neg_c = [[torch.full([1, 2, 4], -0.5), {}]]

    def seq_reference(h_u, l_u, sh, sl, l_cfg, pos_cond=pos_c, neg_cond=neg_c, lat=latent_empty):
        lat1 = sampling_host.sample_native(h_u, pos_cond, neg_cond, lat, seed=42, sampler="euler", steps=len(sh) - 1, sigmas=sh, cfg=5.0)
        return sampling_host.sample_native(l_u, pos_cond, neg_cond, lat1, seed=42, sampler="euler", steps=len(sl) - 1, sigmas=sl, cfg=l_cfg, noise=torch.zeros_like(lat1))

    ref_single = sampling_host.sample_native(high_patcher.clone(), pos_c, neg_c, latent_empty, seed=42, sampler="euler", steps=6, sigmas=sigmas6, cfg=5.0)
    ref_same_cfg = seq_reference(high_patcher.clone(), low_patcher.clone(), s6_high, s6_low, 5.0)
    ref_diff_cfg = seq_reference(high_patcher.clone(), low_patcher.clone(), s6_high, s6_low, 2.0)
    ref_step_split = seq_reference(high_patcher.clone(), low_patcher.clone(), step6_h, step6_l, 3.0)

    def run_pipeline_latents(p_obj, low_factory=None):
        orig_decode = native_pipeline.decode
        orig_images = native_pipeline.images
        captured = {}

        def grab_decode(vae_obj, samples, tiled=None):
            captured["samples"] = samples.clone()
            return torch.zeros([1, 17, 48, 64, 3])

        native_pipeline.decode = grab_decode
        native_pipeline.images = lambda p_, pix: [Image.new("RGB", (64, 48))]
        try:
            ctx = (
                mock.patch.object(role_loader, "load_dual_expert", side_effect=lambda sd, nm, fam, dt: ("/models/low_expert.safetensors", low_factory()))
                if low_factory is not None else contextlib.nullcontext()
            )
            with ctx, contextlib.redirect_stdout(io.StringIO()):
                native_pipeline.generate(p_obj)
        finally:
            native_pipeline.decode = orig_decode
            native_pipeline.images = orig_images
        return captured["samples"]

    p_single = make_p(make_sd_model())
    out_single = run_pipeline_latents(p_single)
    info_single = native_pipeline.infotext(p_single)

    p_same = make_p(make_sd_model(), low_noise_expert="low_expert.safetensors", expert_boundary=0.875, expert_split="sigma")
    out_same = run_pipeline_latents(p_same, lambda: low_patcher.clone())
    info_same = native_pipeline.infotext(p_same)

    p_diff = make_p(make_sd_model(), low_noise_expert="low_expert.safetensors", expert_boundary=0.875, expert_split="sigma", low_noise_cfg=2.0)
    out_diff = run_pipeline_latents(p_diff, lambda: low_patcher.clone())
    info_diff = native_pipeline.infotext(p_diff)

    p_step = make_p(make_sd_model(), low_noise_expert="low_expert.safetensors", expert_boundary=0.5, expert_split="step", low_noise_cfg=3.0)
    out_step = run_pipeline_latents(p_step, lambda: low_patcher.clone())

    p_i2v_dual = make_p(make_sd_model(), first_frame=img_pil, low_noise_expert="low_expert.safetensors", expert_boundary=0.900, expert_split="sigma", low_noise_cfg=1.5)
    out_i2v_dual = run_pipeline_latents(p_i2v_dual, lambda: low_patcher.clone())
    s6_i2v_h, s6_i2v_l, _ = native_pipeline.split_expert_sigmas(sigmas6, 0.900, "sigma")
    direct_i2v_pos, direct_i2v_neg, direct_i2v_lat = wan.wan_image_to_video(pos_c, neg_c, ToyWanVAE(), 64, 48, 17, 1, start_image=native_pipeline.picture(img_pil))
    ref_i2v_dual = seq_reference(high_patcher.clone(), low_patcher.clone(), s6_i2v_h, s6_i2v_l, 1.5, pos_cond=direct_i2v_pos, neg_cond=direct_i2v_neg, lat=direct_i2v_lat["samples"])

    checks["F1: bit-exact CPU parity for single-expert None, dual same-CFG, dual distinct-CFG, step split, and I2V+dual, plus infotext keys"] = (
        torch.equal(out_single, ref_single)
        and "Low-noise expert" not in info_single
        and torch.equal(out_same, ref_same_cfg)
        and not torch.equal(out_same, ref_single)
        and info_same.get("Low-noise expert") == "low_expert.safetensors"
        and info_same.get("Expert boundary") == 0.875
        and info_same.get("Expert split") == "sigma"
        and "Low-noise CFG" not in info_same
        and torch.equal(out_diff, ref_diff_cfg)
        and not torch.equal(out_diff, out_same)
        and info_diff.get("Low-noise CFG") == 2.0
        and torch.equal(out_step, ref_step_split)
        and torch.equal(out_i2v_dual, ref_i2v_dual)
    )

    # F1: dynamic high-expert unload check (for_dynamic=False before Stage 1 loads low expert)
    fake_dyn_model = types.SimpleNamespace(
        model=high_base,
        is_dynamic=lambda: True,
        loaded_size=lambda: 1000,
    )
    fake_loaded_entry = types.SimpleNamespace(
        model=fake_dyn_model,
        device=torch.device("cpu"),
        real_model=lambda: high_base,
        currently_used=True,
        is_dead=lambda: False,
        model_offloaded_memory=lambda: 0,
        model_memory=lambda: 1000,
        model_unload=lambda mem: True,
    )
    unload_events = []
    saved_loaded = list(comfy.model_management.current_loaded_models)
    comfy.model_management.current_loaded_models[:] = [fake_loaded_entry]

    def spy_free(mem, dev, keep_loaded=[], for_dynamic=False, **kw):
        unload_events.append(("free_memory", for_dynamic, fake_loaded_entry in keep_loaded))
        if not for_dynamic and fake_loaded_entry not in keep_loaded:
            comfy.model_management.current_loaded_models[:] = [m for m in comfy.model_management.current_loaded_models if m in keep_loaded]
        return []

    def spy_sample_native(u, *args, **kwargs):
        unload_events.append(("sample_stage", u.model.diffusion_model is low_base.diffusion_model, fake_loaded_entry in comfy.model_management.current_loaded_models))
        return torch.zeros([1, 16, 5, 6, 8])

    try:
        with (
            mock.patch.object(comfy.model_management, "free_memory", side_effect=spy_free),
            mock.patch.object(sampling_host, "sample_native", side_effect=spy_sample_native),
            mock.patch.object(role_loader, "load_dual_expert", return_value=("/models/low.safetensors", low_patcher.clone())),
        ):
            p_dyn = make_p(make_sd_model(), low_noise_expert="low.safetensors")
            run_pipeline_latents(p_dyn)
    finally:
        comfy.model_management.current_loaded_models[:] = saved_loaded

    checks["F1: Stage 0 dynamic high_unet is explicitly unloaded (for_dynamic=False) BEFORE Stage 1 sample_native runs"] = (
        unload_events == [
            ("sample_stage", False, True),
            ("free_memory", False, False),
            ("sample_stage", True, False),
        ]
    )

    # F1: API schema + request_error + UI refresh & PasteField infotext round-trip
    api_req = api_models.StableDiffusionTxt2ImgProcessingAPI(
        prompt="a", low_noise_expert="low.safetensors", expert_boundary=0.875, expert_split="step", low_noise_cfg=1.5
    )
    bad_api = 0
    for kw in ({"expert_boundary": 1.2}, {"expert_split": "unknown"}):
        try:
            api_models.StableDiffusionTxt2ImgProcessingAPI(prompt="a", **kw)
        except Exception:
            bad_api += 1

    with mock.patch.object(role_loader, "resolve_dual_expert", return_value=None):
        req_err = family_controls.request_error(types.SimpleNamespace(override_settings={}, batch_size=1, n_iter=1, prompt="a", variant=None, video_upscaler=None, low_noise_expert="missing.safetensors"))
    with mock.patch.object(role_loader, "resolve_dual_expert", return_value="/m/low.safetensors"):
        req_ok = family_controls.request_error(types.SimpleNamespace(override_settings={}, batch_size=1, n_iter=1, prompt="a", variant=None, video_upscaler=None, low_noise_expert="low.safetensors"))

    import gradio as gr
    family_controls.reset()
    with gr.Blocks():
        txt_fam = family_controls.create(lambda x: f"test_txt_{x}")
        video_fam = family_controls.create(lambda x: f"test_vid_{x}", family_controls.TAB_SECTIONS["video"], media_tab=True)
        for tname, ctrls, kinds in (("test_txt", txt_fam, None), ("test_vid", video_fam, family_controls.VIDEO_KINDS)):
            w, h = gr.Slider(elem_id=f"{tname}_w"), gr.Slider(elem_id=f"{tname}_h")
            smp, sch = gr.Dropdown(choices=["Euler"], value="Euler"), gr.Dropdown(choices=["Simple"], value="Simple")
            stp, cfg_s, neg_b = gr.Slider(), gr.Slider(), gr.Textbox()
            family_controls.bind_controls(tname, ctrls, w, h, smp, sch, stp, cfg_s, neg_b, kinds=kinds)
    values_vec = [None] * len(family_controls.watched)
    saved_sd = sd_models.model_data.sd_model
    try:
        sd_models.model_data.sd_model = types.SimpleNamespace(
            family=t2v_family,
            sd_checkpoint_info=types.SimpleNamespace(title="high.safetensors [0]", filename="/m/high.safetensors"),
            forge_objects_original=types.SimpleNamespace(unet=types.SimpleNamespace(get_model_object=lambda k: None)),
        )
        fake_idx = {
            "/m/high.safetensors": {"role": "diffusion_model", "cls": "WAN21_T2V", "file": "/m/high.safetensors"},
            "/m/low.safetensors": {"role": "diffusion_model", "cls": "WAN21_T2V", "file": "/m/low.safetensors"},
            "/m/other.safetensors": {"role": "diffusion_model", "cls": "SD15", "file": "/m/other.safetensors"},
        }
        with mock.patch.object(role_loader.model_index, "index", return_value=fake_idx):
            out_wan = family_controls.refresh(None, *values_vec)
        sd_models.model_data.sd_model = types.SimpleNamespace(
            family=minimax_family,
            sd_checkpoint_info=types.SimpleNamespace(title="h3.safetensors [0]", filename="/m/h3.safetensors"),
            forge_objects_original=types.SimpleNamespace(unet=types.SimpleNamespace(get_model_object=lambda k: None)),
        )
        out_minimax = family_controls.refresh(None, *values_vec)
    finally:
        sd_models.model_data.sd_model = saved_sd
        family_controls.reset()

    pasted_params = infotext_utils.parse_generation_parameters(
        "cat\nSteps: 6, Sampler: Euler, Seed: 42, Size: 64x48, Low-noise expert: low.safetensors, Expert boundary: 0.9, Expert split: step, Low-noise CFG: 2.5"
    )
    pasted_vals = {}
    for pf in video_fam.paste_fields:
        if pf.api in ("low_noise_expert", "expert_split", "expert_boundary", "low_noise_cfg"):
            pasted_vals[pf.api] = pf.function(pasted_params) if callable(pf.function) else pasted_params.get(pf.label)

    checks["F1: API FAMILY_FIELDS, request_error, refresh visibility/choices filtering, and PasteField infotext round-trip"] = (
        api_req.low_noise_expert == "low.safetensors" and api_req.expert_split == "step" and bad_api == 2
        and req_err is not None and "missing.safetensors" in req_err and req_ok is None
        and out_wan[txt_fam.low_noise_expert]["visible"] is True
        and out_wan[video_fam.low_noise_expert]["visible"] is True
        and out_wan[video_fam.low_noise_expert]["choices"] == ["None", "low.safetensors"]
        and out_wan[video_fam.expert_boundary]["value"] == 0.875
        and out_minimax[video_fam.low_noise_expert]["visible"] is False
        and pasted_vals == {"low_noise_expert": "low.safetensors", "expert_split": "step", "expert_boundary": "0.9", "low_noise_cfg": "2.5"}
    )

    # F3: Per-expert LoRA routing, hashes, warnings, hooks, and CPU bit-exact parity
    lora_net = extra_networks_lora.ExtraNetworkLora()
    with tempfile.TemporaryDirectory() as ltmp:
        lora_h_path = os.path.join(ltmp, "wan_high_lora.safetensors")
        lora_l_path = os.path.join(ltmp, "wan_low_lora.safetensors")
        save_wan_proj_lora(lora_h_path, 0.4)
        save_wan_proj_lora(lora_l_path, -0.6)

        disk_entries = {}
        for nm, lp, sh in (("wan_high_lora", lora_h_path, "aaaa1111"), ("wan_low_lora", lora_l_path, "bbbb2222")):
            d = types.SimpleNamespace(name=nm, alias=nm, filename=lp, shorthash=sh, read_hash=lambda: sh)
            disk_entries[nm] = d

        # 1) Invalid expert value raises + 2) Static expert=high + expert=low end-to-end vs manual 2-stage reference + Lora hashes + no spurious unmatched warning
        sd_lora = make_sd_model()
        saved_global_sd = sd_models.model_data.sd_model
        try:
            with mock.patch.dict(shared.opts.data, {"sd_lora": "None", "lora_add_hashes_to_infotext": True}):
                bad_exp_err = None
                try:
                    lora_net.activate(make_p(make_sd_model()), [extra_networks.ExtraNetworkParams(["wan_high_lora", "1.0", "expert=mid"])])
                except ValueError as e:
                    bad_exp_err = str(e)

                sd_models.model_data.sd_model = sd_lora

                with (
                    mock.patch.dict(networks.available_networks, disk_entries, clear=True),
                    mock.patch.dict(networks.available_network_aliases, disk_entries, clear=True),
                    mock.patch.object(extra_networks_lora, "_resolve_network_on_disk", side_effect=lambda nm: disk_entries.get(nm)),
                ):
                    p_exp = make_p(
                        sd_lora,
                        prompt="pos <lora:wan_high_lora:1.0:expert=high> <lora:wan_low_lora:1.0:expert=low>",
                        low_noise_expert="low_expert.safetensors",
                        expert_boundary=0.875,
                        expert_split="sigma",
                    )
                    params_list = [
                        extra_networks.ExtraNetworkParams(["wan_high_lora", "1.0", "expert=high"]),
                        extra_networks.ExtraNetworkParams(["wan_low_lora", "1.0", "expert=low"]),
                    ]
                    act_buf = io.StringIO()
                    with contextlib.redirect_stdout(act_buf):
                        lora_net.activate(p_exp, params_list)
                    sd_lora.forge_objects = sd_lora.forge_objects_after_applying_lora.shallow_copy()
                    out_exp = run_pipeline_latents(p_exp, lambda: low_patcher.clone())

                    # Single-expert fallback warning when expert=low has no low_noise_expert
                    sd_single_low = make_sd_model()
                    sd_models.model_data.sd_model = sd_single_low
                    p_single_low = make_p(sd_single_low, prompt="pos <lora:wan_low_lora:1.0:expert=low>")
                    lora_net.activate(p_single_low, [extra_networks.ExtraNetworkParams(["wan_low_lora", "1.0", "expert=low"])])
                    sd_single_low.forge_objects = sd_single_low.forge_objects_after_applying_lora.shallow_copy()
                    warn_buf = io.StringIO()
                    orig_dec, orig_img = native_pipeline.decode, native_pipeline.images
                    native_pipeline.decode = lambda *a, **kw: torch.zeros([1, 17, 48, 64, 3])
                    native_pipeline.images = lambda *a, **kw: [Image.new("RGB", (64, 48))]
                    try:
                        with contextlib.redirect_stdout(warn_buf):
                            native_pipeline.generate(p_single_low)
                    finally:
                        native_pipeline.decode, native_pipeline.images = orig_dec, orig_img

                    # Hooked LoRA expert routing + independent HookGroup instances for expert=both
                    sd_hooks = make_sd_model()
                    sd_models.model_data.sd_model = sd_hooks
                    p_hooks = make_p(sd_hooks, prompt="pos")
                    lora_net.activate(
                        p_hooks,
                        [
                            extra_networks.ExtraNetworkParams(["wan_high_lora", "0.5", "start=0.2", "expert=high"]),
                            extra_networks.ExtraNetworkParams(["wan_low_lora", "0.7", "start=0.2", "expert=low"]),
                            extra_networks.ExtraNetworkParams(["wan_high_lora", "0.3", "start=0.1", "expert=both"]),
                        ],
                    )
        finally:
            sd_models.model_data.sd_model = saved_global_sd

        h_ref, _ = networks.load_lora_for_models(high_patcher.clone(), None, safetensors.torch.load_file(lora_h_path), 1.0, 0.0, filename=lora_h_path)
        l_ref, _ = networks.load_lora_for_models(low_patcher.clone(), None, safetensors.torch.load_file(lora_l_path), 1.0, 0.0, filename=lora_l_path)
        ref_exp = seq_reference(h_ref, l_ref, s6_high, s6_low, 5.0)

        high_hook_names = [s.name for s in p_hooks._lora_hook_specs]
        low_hook_names = [s.name for s in p_hooks._low_expert_hook_specs]
        both_high_hg = p_hooks._lora_hook_specs[-1].hook_group
        both_low_hg = p_hooks._low_expert_hook_specs[-1].hook_group

        checks["F3: expert=high|low|both routing, bad value error, Lora hashes, no spurious warning, single-expert notice, independent both hooks, and bit-exact 2-stage LoRA parity"] = (
            bad_exp_err is not None and "expert must be 'high', 'low', or 'both'" in bad_exp_err
            and len(sd_lora.forge_objects.unet.patches) == 1
            and len(p_exp._low_expert_loras) == 1
            and "No effect on this family" not in p_exp.extra_generation_params
            and p_exp.extra_generation_params.get("Lora hashes") == "wan_high_lora: aaaa1111, wan_low_lora: bbbb2222"
            and torch.equal(out_exp, ref_exp)
            and not torch.equal(out_exp, out_same)
            and "targets expert=low, but no Low-noise expert is selected" in warn_buf.getvalue()
            and high_hook_names == ["wan_high_lora", "wan_high_lora"]
            and low_hook_names == ["wan_low_lora", "wan_high_lora"]
            and both_high_hg is not both_low_hg
        )

    # nativas#1: (a) load_dual_expert applies apply_attention_override & invalidates cache on attention_kernel.option() change
    from modules_forge import attention_kernel

    with tempfile.TemporaryDirectory() as attn_tmp:
        attn_low_path = os.path.join(attn_tmp, "wan2.2_t2v_low_noise_attn.safetensors")
        safetensors.torch.save_file({"dummy": torch.zeros(1)}, attn_low_path)
        attn_idx = {
            attn_low_path: {"role": "diffusion_model", "cls": "WAN21_T2V", "file": attn_low_path, "path": os.path.realpath(attn_low_path)},
        }
        attn_loads = []
        attn_overrides = []
        orig_apply_attn = forge_loader.apply_attention_override

        def spy_apply_attn(u):
            attn_overrides.append(u)
            return orig_apply_attn(u)

        def fake_load_attn_dm(sd, metadata, filename, options, classic=False):
            attn_loads.append(filename)
            return low_patcher.clone()

        sd_attn = make_sd_model()
        expected_auto_kernel = attention_kernel.global_name()
        with (
            mock.patch.object(role_loader.model_index, "index", return_value=attn_idx),
            mock.patch.object(role_loader, "load_diffusion_model", side_effect=fake_load_attn_dm),
            mock.patch.object(comfy.utils, "load_torch_file", return_value=({}, {})),
            mock.patch.object(forge_loader, "apply_attention_override", side_effect=spy_apply_attn),
            mock.patch.dict(shared.opts.data, {"attention_kernel": "Automatic"}),
        ):
            _, p_auto_1 = role_loader.load_dual_expert(sd_attn, "wan2.2_t2v_low_noise_attn", t2v_family, "Automatic")
            _, p_auto_2 = role_loader.load_dual_expert(sd_attn, "wan2.2_t2v_low_noise_attn", t2v_family, "Automatic")
            shared.opts.data["attention_kernel"] = "pytorch"
            _, p_pt = role_loader.load_dual_expert(sd_attn, "wan2.2_t2v_low_noise_attn", t2v_family, "Automatic")

        pt_ovr = p_pt.model_options.get("transformer_options", {}).get("optimized_attention_override")
        checks["nativas#1a: load_dual_expert applies apply_attention_override and invalidates cache when attention_kernel.option() changes"] = (
            len(attn_loads) == 2
            and len(attn_overrides) == 2
            and attn_overrides[0].attention_kernel == expected_auto_kernel
            and attn_overrides[1].attention_kernel == "pytorch"
            and sd_attn._dual_expert_cache[1].attention_kernel == "pytorch"
            and "optimized_attention_override" not in p_auto_1.model_options.get("transformer_options", {})
            and "optimized_attention_override" not in p_auto_2.model_options.get("transformer_options", {})
            and callable(pt_ovr)
        )

    # nativas#1: (b) prepare_low_expert propagates script patches cleanly without leaking LoRAs, optimized_attention_override, or compile/easycache wrappers
    import comfy.patcher_extension
    from modules_forge import torch_compile

    script_calls = []

    def script_cfg_fn(args):
        script_calls.append("cfg")
        return args["cond_denoised"] * 0.9

    def script_post_cfg_fn(args):
        script_calls.append("post_cfg")
        return args["denoised"]

    def script_apply_wrapper(executor, *args, **kwargs):
        script_calls.append("apply_wrapper")
        return executor(*args, **kwargs)

    def script_outer_wrapper(executor, *args, **kwargs):
        script_calls.append("outer_wrapper")
        return executor(*args, **kwargs)

    def script_cb(patcher, *args):
        pass

    high_attn_override = object()
    low_attn_override = object()

    sd_prop = make_sd_model()
    high_u = sd_prop.forge_objects.unet
    high_u.patches["fake.lora.weight"] = [("lora", object(), 1.0)]
    high_u.model_options["reforge_lora_hook_specs"] = [object()]
    high_u.model_options["transformer_options"]["optimized_attention_override"] = high_attn_override
    high_u.model_options["transformer_options"]["lazycache"] = object()
    high_u.set_model_patch("attn_patch_obj", "attn1_patch")
    high_u.set_model_sampler_cfg_function(script_cfg_fn)
    high_u.set_model_sampler_post_cfg_function(script_post_cfg_fn)
    high_u.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, "custom_script", script_apply_wrapper)
    high_u.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, torch_compile.COMPILE_KEY, lambda ex, *a, **kw: ex(*a, **kw))
    high_u.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, "custom_outer", script_outer_wrapper)
    high_u.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, "lazycache", lambda ex, *a, **kw: ex(*a, **kw))
    high_u.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_PRE_RUN, "custom_cb", script_cb)
    high_u.set_attachments("custom_att", "att_val")
    high_u.add_object_patch("custom_obj_patch", 123)

    low_seed_u = low_patcher.clone()
    low_seed_u.model_options["transformer_options"]["optimized_attention_override"] = low_attn_override

    class FakeScripts:
        def process_before_every_sampling(self, p, **kw):
            u = p.sd_model.forge_objects.unet.clone()
            u.model_options["transformer_options"].setdefault("patches", {}).setdefault("from_before_sampling", []).append("patch_bs")
            p.sd_model.forge_objects.unet = u

    p_prop = make_p(
        sd_prop,
        low_noise_expert="low_expert.safetensors",
        expert_boundary=0.875,
        expert_split="sigma",
        easycache_mode="EasyCache",
        easycache_reuse_threshold=0.2,
        easycache_start_percent=0.15,
        easycache_end_percent=0.95,
        easycache_verbose=False,
        scripts=FakeScripts(),
    )
    captured_stage_unets = []
    orig_sample_stages = sampling_host.sample_stages

    def spy_sample_stages(stages, *args, **kwargs):
        stages_list = list(stages)
        captured_stage_unets.extend([s.unet for s in stages_list])
        return orig_sample_stages(stages_list, *args, **kwargs)

    orig_dec_2, orig_img_2 = native_pipeline.decode, native_pipeline.images
    native_pipeline.decode = lambda *a, **kw: torch.zeros([1, 17, 48, 64, 3])
    native_pipeline.images = lambda *a, **kw: [Image.new("RGB", (64, 48))]
    try:
        with (
            mock.patch.object(role_loader, "load_dual_expert", side_effect=lambda sd, nm, fam, dt: ("/models/low.safetensors", low_seed_u.clone())),
            mock.patch.object(sampling_host, "sample_stages", side_effect=spy_sample_stages),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            native_pipeline.generate(p_prop)
    finally:
        native_pipeline.decode, native_pipeline.images = orig_dec_2, orig_img_2

    high_stage_u, low_final = captured_stage_unets[0], captured_stage_unets[-1]
    low_to = low_final.model_options.get("transformer_options", {})
    high_ec_holder = high_stage_u.model_options.get("transformer_options", {}).get("easycache")
    low_ec_holder = low_to.get("easycache")
    low_apply_wrappers = low_final.wrappers.get(comfy.patcher_extension.WrappersMP.APPLY_MODEL, {})
    low_outer_wrappers = low_final.wrappers.get(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, {})
    checks["nativas#1b: prepare_low_expert propagates script patches to low expert without leaking LoRAs, optimized_attention_override, or compile/easycache"] = (
        low_final.model_options.get("sampler_cfg_function") is script_cfg_fn
        and low_final.model_options.get("sampler_post_cfg_function") == [script_post_cfg_fn]
        and low_to.get("patches", {}).get("attn1_patch") == ["attn_patch_obj"]
        and low_to.get("patches", {}).get("from_before_sampling") == ["patch_bs"]
        and "custom_script" in low_apply_wrappers
        and torch_compile.COMPILE_KEY not in low_apply_wrappers
        and "custom_outer" in low_outer_wrappers
        and "lazycache" not in low_outer_wrappers
        and "lazycache" not in low_to
        and "custom_cb" in low_final.callbacks.get(comfy.patcher_extension.CallbacksMP.ON_PRE_RUN, {})
        and low_final.attachments.get("custom_att") == "att_val"
        and low_final.object_patches.get("custom_obj_patch") == 123
        and low_final.patches == {}
        and "reforge_lora_hook_specs" not in low_final.model_options
        and low_to.get("optimized_attention_override") is low_attn_override
        and high_ec_holder is not None
        and low_ec_holder is not None
        and low_ec_holder is not high_ec_holder
        and len(low_outer_wrappers.get("easycache", [])) == 1
        and all(k in script_calls for k in ("cfg", "post_cfg", "outer_wrapper"))
    )

    # nativas#1c: object_patches blocks diffusion_model.* and bound high-model methods, propagates AMS model_sampling only when replaced by script, and does not accumulate patches across consecutive runs
    high_guard = high_patcher.clone()
    low_guard = low_patcher.clone()
    unrelated_helper = types.SimpleNamespace(fn=lambda x: x)

    class _UnrelatedObj:
        def helper(self):
            return "ok"

    unrelated_bound = _UnrelatedObj().helper
    high_guard.add_object_patch("diffusion_model", object())
    high_guard.add_object_patch("diffusion_model.proj", object())
    high_guard.add_object_patch("bound_high_model", high_guard.model.apply_model)
    high_guard.add_object_patch("bound_high_submod", high_guard.model.diffusion_model.proj.forward)
    high_guard.add_object_patch("safe_bound", unrelated_bound)
    high_guard.add_object_patch("safe_val", unrelated_helper)
    high_guard.add_object_patch("model_sampling", object())
    native_pipeline._propagate_script_patches(high_guard, low_guard, propagate_model_sampling=False)
    guard_blocked_ok = (
        "diffusion_model" not in low_guard.object_patches
        and "diffusion_model.proj" not in low_guard.object_patches
        and "bound_high_model" not in low_guard.object_patches
        and "bound_high_submod" not in low_guard.object_patches
        and "model_sampling" not in low_guard.object_patches
        and low_guard.object_patches.get("safe_bound") == unrelated_bound
        and low_guard.object_patches.get("safe_val") is unrelated_helper
    )

    low_guard_ms = low_patcher.clone()
    native_pipeline._propagate_script_patches(high_guard, low_guard_ms, propagate_model_sampling=True)
    guard_ms_ok = low_guard_ms.object_patches.get("model_sampling") is high_guard.object_patches["model_sampling"]

    # End-to-end AMS propagation vs shift-only + 2 consecutive generations without patch accumulation
    ams_ms_obj = type(
        "FakeAMSSampling",
        (comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST),
        {},
    )(high_patcher.model.model_config)
    ams_ms_obj.set_parameters(shift=9.0, multiplier=1000)

    class _CloneOnlyScripts:
        def process_before_every_sampling(self, p, **kw):
            u = p.sd_model.forge_objects.unet.clone()
            u.set_model_sampler_post_cfg_function(script_post_cfg_fn)
            u.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, "gen_wrap", script_apply_wrapper)
            p.sd_model.forge_objects.unet = u

    class _AMSScripts:
        def process_before_every_sampling(self, p, **kw):
            u = p.sd_model.forge_objects.unet.clone()
            u.add_object_patch("model_sampling", ams_ms_obj)
            p.sd_model.forge_objects.unet = u

    base_low_cached = low_patcher.clone()
    sd_ams = make_sd_model()
    orig_high_fo = sd_ams.forge_objects
    captured_runs = []

    def spy_stages_ams(stages, *args, **kwargs):
        stages_list = list(stages)
        captured_runs.append((stages_list[0].unet, stages_list[-1].unet))
        return orig_sample_stages(stages_list, *args, **kwargs)

    orig_dec_3, orig_img_3 = native_pipeline.decode, native_pipeline.images
    native_pipeline.decode = lambda *a, **kw: torch.zeros([1, 17, 48, 64, 3])
    native_pipeline.images = lambda *a, **kw: [Image.new("RGB", (64, 48))]
    try:
        with (
            mock.patch.object(role_loader, "load_dual_expert", side_effect=lambda sd, nm, fam, dt: ("/models/low.safetensors", base_low_cached.clone())),
            mock.patch.object(sampling_host, "sample_stages", side_effect=spy_stages_ams),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            # Run 1 (shift=7.0, no AMS script replacement)
            sd_ams.forge_objects = orig_high_fo.shallow_copy()
            p_run1 = make_p(sd_ams, low_noise_expert="low_expert.safetensors", shift=7.0, scripts=_CloneOnlyScripts())
            native_pipeline.generate(p_run1)

            # Run 2 (consecutive generation with same cached base_low_cached)
            sd_ams.forge_objects = orig_high_fo.shallow_copy()
            p_run2 = make_p(sd_ams, low_noise_expert="low_expert.safetensors", shift=7.0, scripts=_CloneOnlyScripts())
            native_pipeline.generate(p_run2)

            # Run 3 (shift=7.0 + AMS script replaces model_sampling)
            sd_ams.forge_objects = orig_high_fo.shallow_copy()
            p_run3 = make_p(sd_ams, low_noise_expert="low_expert.safetensors", shift=7.0, scripts=_AMSScripts())
            native_pipeline.generate(p_run3)
    finally:
        native_pipeline.decode, native_pipeline.images = orig_dec_3, orig_img_3

    (hi_r1, lo_r1), (hi_r2, lo_r2), (hi_r3, lo_r3) = captured_runs
    ms_shift_separate_ok = (
        lo_r1.object_patches.get("model_sampling") is not None
        and lo_r1.object_patches.get("model_sampling") is not hi_r1.object_patches.get("model_sampling")
        and getattr(lo_r1.get_model_object("model_sampling"), "shift", None) == 7.0
    )
    ms_ams_propagated_ok = (
        hi_r3.object_patches.get("model_sampling") is ams_ms_obj
        and lo_r3.object_patches.get("model_sampling") is ams_ms_obj
    )
    no_accum_ok = (
        len(lo_r1.model_options.get("sampler_post_cfg_function", [])) == 1
        and len(lo_r2.model_options.get("sampler_post_cfg_function", [])) == 1
        and len(lo_r1.wrappers.get(comfy.patcher_extension.WrappersMP.APPLY_MODEL, {}).get("gen_wrap", [])) == 1
        and len(lo_r2.wrappers.get(comfy.patcher_extension.WrappersMP.APPLY_MODEL, {}).get("gen_wrap", [])) == 1
        and base_low_cached.object_patches == {}
        and base_low_cached.wrappers == {}
        and base_low_cached.model_options.get("sampler_post_cfg_function") is None
    )
    checks["nativas#1c: _propagate_script_patches blocks diffusion_model.*/bound high-model methods, propagates AMS model_sampling only on script replacement, and avoids patch accumulation across consecutive runs"] = (
        guard_blocked_ok and guard_ms_ok and ms_shift_separate_ok and ms_ams_propagated_ok and no_accum_ok
    )

    failed = [name for name, ok in checks.items() if not ok]
    for name, ok in checks.items():
        print(f"{'ok' if ok else 'FAIL'}  {name}")
    return len(failed)


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        import importlib
        importlib.import_module("modules.processing")
        failed = run_checks()
    if failed:
        print("FAILED:", failed)
        return 1
    print("OK")
    return 0


def test_wan_dual_expert():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
