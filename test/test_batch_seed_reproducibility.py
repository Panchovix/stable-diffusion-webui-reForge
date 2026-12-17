import contextlib
import dataclasses
import importlib
import io
import math
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_batch_seed_reproducibility_checks():
    import torch
    import torch.nn.functional as F
    import comfy.model_base
    import comfy.model_patcher
    import comfy.supported_models
    from PIL import Image
    from modules import processing, prompt_parser, sd_models, sd_samplers, sd_schedulers, shared
    from modules_forge import families, native_pipeline, sampling_host

    checks = {}
    by_name = {cls.__name__: cls for cls in comfy.supported_models.models}

    class CrossAttnSyntheticBackbone(torch.nn.Module):
        """Mini backbone with real Conv/GroupNorm, SDPA cross-attention, and batch>max_b drift trap."""
        dtype = torch.float32

        def __init__(self, in_channels, ctx_dim, adm_dim=0, seed=17):
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            self.in_channels = in_channels
            self.hidden = 16
            self.q_proj = torch.nn.Linear(in_channels, self.hidden, bias=False)
            self.k_proj = torch.nn.Linear(ctx_dim, self.hidden, bias=False)
            self.v_proj = torch.nn.Linear(ctx_dim, self.hidden, bias=False)
            self.out_proj = torch.nn.Linear(self.hidden, in_channels, bias=True)
            self.conv = torch.nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
            groups = 4 if in_channels % 4 == 0 else 1
            self.norm = torch.nn.GroupNorm(groups, in_channels)
            self.adm_proj = torch.nn.Linear(adm_dim, in_channels) if adm_dim > 0 else None
            for p in self.parameters():
                p.data.copy_(torch.randn(p.shape, generator=g) * 0.15)
            self.seen_batch_sizes = []
            self.seen_ctx_lens = []

        def forward(self, x, timesteps, context=None, y=None, attention_mask=None, **kwargs):
            self.seen_batch_sizes.append(int(x.shape[0]))
            if context is not None:
                self.seen_ctx_lens.append(int(context.shape[1]))
            is_5d = x.ndim == 5
            if is_5d:
                b, c, t_dim, h, w = x.shape
                x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t_dim, c, h, w)
            else:
                b, c, h, w = x.shape
                t_dim = 1
                x2d = x

            feat = self.conv(self.norm(x2d))
            tokens = feat.flatten(2).transpose(1, 2)  # [B*T, HW, C]
            if context is not None:
                ctx = context.float()
                if t_dim > 1:
                    ctx = ctx.repeat_interleave(t_dim, dim=0)
                q = self.q_proj(tokens)
                k = self.k_proj(ctx)
                v = self.v_proj(ctx)
                scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hidden)
                if attention_mask is not None and attention_mask.ndim == 2:
                    m = attention_mask
                    if t_dim > 1:
                        m = m.repeat_interleave(t_dim, dim=0)
                    scores = scores.masked_fill(m[:, None, :] == 0, -1e9)
                attn = torch.matmul(F.softmax(scores, dim=-1), v)
                delta = self.out_proj(attn).transpose(1, 2).reshape(b * t_dim, c, h, w)
                feat = feat + delta

            if self.adm_proj is not None and y is not None:
                adm = self.adm_proj(y.float()).view(b, c, 1, 1)
                if t_dim > 1:
                    adm = adm.repeat_interleave(t_dim, dim=0)
                feat = feat + adm

            t_scale = timesteps.float().view(b, *([1] * (feat.ndim - 1)))
            if t_dim > 1:
                t_scale = t_scale.repeat_interleave(t_dim, dim=0)
            out2d = x2d * 0.35 + feat * (0.25 / (1.0 + t_scale.abs()))
            out = out2d.reshape(b, t_dim, c, h, w).permute(0, 2, 1, 3, 4) if is_5d else out2d
            return out

    class SyntheticVAE:
        def __init__(self, in_channels, spatial_scale=8, seed=29):
            g = torch.Generator().manual_seed(seed)
            self.in_channels = in_channels
            self.spatial_scale = spatial_scale
            self.conv = torch.nn.Conv2d(in_channels, 3, kernel_size=3, padding=1)
            for p in self.conv.parameters():
                p.data.copy_(torch.randn(p.shape, generator=g) * 0.2)
            self.decode_batches = []
            self.encode_batches = []

        def spacial_compression_decode(self):
            return self.spatial_scale

        def temporal_compression_decode(self):
            return 4

        @torch.no_grad()
        def decode(self, latent):
            self.decode_batches.append(int(latent.shape[0]))
            is_5d = latent.ndim == 5
            x2d = latent[:, :, 0] if is_5d else latent
            rgb = torch.sigmoid(self.conv(x2d.float()))
            # Simulate CUDA cuDNN batch-dependent reduction drift if ever called with B > 1!
            if latent.shape[0] > 1:
                rgb = rgb + 0.125
            up = F.interpolate(rgb, scale_factor=self.spatial_scale, mode="nearest")
            out = up.movedim(1, -1)
            return out.unsqueeze(1) if is_5d and latent.shape[2] > 1 else out

        @torch.no_grad()
        def encode(self, pixels):
            self.encode_batches.append(int(pixels.shape[0]))
            chw = pixels.float().movedim(-1, 1)
            pooled = F.avg_pool2d(chw * 2.0 - 1.0, self.spatial_scale)
            reps = (self.in_channels + 2) // 3
            lat = pooled.repeat(1, reps, 1, 1)[:, :self.in_channels]
            return lat

    class VariableLenClip:
        """Deterministic variable-length token encoder where token length scales with word count."""
        def __init__(self, ctx_dim=32):
            self.ctx_dim = ctx_dim

        def tokenize(self, text, **kwargs):
            return text

        def encode_from_tokens_scheduled(self, text):
            words = str(text).split() or ["empty"]
            seq_len = max(3, len(words) * 2 + 1)
            vals = []
            for pos in range(seq_len):
                w = words[pos % len(words)]
                base = sum((idx + 1) * ord(ch) for idx, ch in enumerate(w))
                g = torch.Generator().manual_seed((base * 131 + pos * 17) % (2 ** 31 - 1))
                vals.append(torch.randn(self.ctx_dim, generator=g))
            tensor = torch.stack(vals, dim=0).unsqueeze(0)  # [1, seq_len, ctx_dim]
            return [[tensor, {}]]

    # =========================================================================
    # 1. Native Pipeline Families: Anima, Krea2, MOSSImage
    # =========================================================================
    native_specs = {
        "Anima": comfy.model_base.ModelType.FLOW,
        "Krea2": comfy.model_base.ModelType.FLUX,
        "MOSSImage": comfy.model_base.ModelType.FLOW,
    }

    def make_native_unet(family_name):
        mtype = native_specs[family_name]
        cfg = by_name[family_name]({"disable_unet_model_creation": True})
        in_ch = cfg.latent_format.latent_channels
        model = comfy.model_base.BaseModel(cfg, mtype, device=torch.device("cpu"))
        model.diffusion_model = CrossAttnSyntheticBackbone(in_ch, ctx_dim=32, seed=41 + in_ch)
        return comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))

    def run_native_family_case(family_name, prompts, negatives, seeds, sampler_label, enable_hr=False):
        fam = dataclasses.replace(families.describe(by_name[family_name]))
        in_ch = by_name[family_name].latent_format.latent_channels
        sp_scale = fam.latent["spatial"]
        unet = make_native_unet(family_name)
        backbone = unet.model.diffusion_model
        vae = SyntheticVAE(in_ch, spatial_scale=sp_scale, seed=73 + in_ch)
        clip = VariableLenClip(ctx_dim=32)
        objects = types.SimpleNamespace(unet=unet, clip=clip, vae=vae)

        preview_shapes = []
        orig_live_preview = native_pipeline.live_preview

        def spy_live_preview(p_arg, fam_arg, unet_arg):
            inner = orig_live_preview(p_arg, fam_arg, unet_arg)

            def wrapped(x0):
                preview_shapes.append(int(x0.shape[0]))
                return inner(x0)

            return wrapped

        p = types.SimpleNamespace(
            sd_model=types.SimpleNamespace(
                family=fam,
                forge_objects=objects,
                sd_checkpoint_info=types.SimpleNamespace(filename=f"{family_name.lower()}_test.safetensors"),
            ),
            prompts=list(prompts),
            negative_prompts=list(negatives),
            seeds=list(seeds),
            seed=seeds[0],
            steps=3,
            cfg_scale=3.5,
            sampler_name=sampler_label,
            scheduler="Simple",
            batch_size=len(prompts),
            width=32,
            height=32,
            scripts=None,
            extra_generation_params={},
            recipes=None,
            shift=None,
            frames=None,
            enable_hr=enable_hr,
            hr_upscale_to_x=48,
            hr_upscale_to_y=48,
            hr_upscaler="None",
            latent_scale_mode=None,
            hr_second_pass_steps=2,
            hr_cfg=3.5,
            hr_prompts=list(prompts),
            hr_negative_prompts=list(negatives),
            hr_sampler_name=None,
            hr_scheduler=None,
            denoising_strength=0.55,
            truncate_x=0,
            truncate_y=0,
            is_hr_pass=False,
        )

        with mock.patch.object(native_pipeline, "live_preview", spy_live_preview), \
                contextlib.redirect_stdout(io.StringIO()):
            imgs = native_pipeline.generate(p)

        return torch.stack(list(imgs), dim=0), backbone, vae, preview_shapes

    native_samplers = ("Euler", "EXP Heun 2 x0 SDE", "Euler a", "DPM++ 2M SDE")
    for fam_name in ("Anima", "Krea2", "MOSSImage"):
        fam_parity_ok = True
        fam_max_apply_b = 0
        fam_preview_ok = True
        fam_vae_b1_ok = True
        for s_label in native_samplers:
            for prompt_pair, neg_pair in (
                (["a fluffy cat on a windowsill", "a fluffy cat on a windowsill"], ["blurry", "blurry"]),
                (["cat", "majestic snow mountain landscape with golden sunset clouds"], ["lowres", "ugly deformed blurry noisy"]),
            ):
                b2_imgs, backbone_b2, vae_b2, prev_b2 = run_native_family_case(
                    fam_name, prompt_pair, neg_pair, [100, 101], s_label
                )
                s0_imgs, _, _, _ = run_native_family_case(
                    fam_name, [prompt_pair[0]], [neg_pair[0]], [100], s_label
                )
                s1_imgs, _, _, _ = run_native_family_case(
                    fam_name, [prompt_pair[1]], [neg_pair[1]], [101], s_label
                )
                err0 = float((b2_imgs[0] - s0_imgs[0]).abs().max().item())
                err1 = float((b2_imgs[1] - s1_imgs[0]).abs().max().item())
                if max(err0, err1) >= 1e-6:
                    fam_parity_ok = False
                if backbone_b2.seen_batch_sizes:
                    fam_max_apply_b = max(fam_max_apply_b, max(backbone_b2.seen_batch_sizes))
                if not prev_b2 or any(b != 2 for b in prev_b2):
                    fam_preview_ok = False
                if vae_b2.decode_batches != [1, 1]:
                    fam_vae_b1_ok = False

        checks[f"{fam_name}: B=2 matches standalone B=1 (< 1e-6) across Euler, EXP Heun 2 x0 SDE, Euler a, DPM++ 2M SDE (identical & distinct prompts)"] = fam_parity_ok
        checks[f"{fam_name}: inner apply_model never receives cat_x.shape[0] > 2 while step preview receives x0.shape[0] == 2 simultaneously"] = (
            0 < fam_max_apply_b <= 2 and fam_preview_ok
        )
        checks[f"{fam_name}: VAE.decode executes with B=1 per sample even when all batch prompts are identical"] = fam_vae_b1_ok

    # Also verify pixel hires upscale (mode=None) decodes B=1 per sample on B=2
    hr_b2, hr_bb, hr_vae, hr_prev = run_native_family_case(
        "Krea2", ["cat", "cat"], ["bad", "bad"], [100, 101], "Euler", enable_hr=True
    )
    hr_s0, _, _, _ = run_native_family_case(
        "Krea2", ["cat"], ["bad"], [100], "Euler", enable_hr=True
    )
    hr_s1, _, _, _ = run_native_family_case(
        "Krea2", ["cat"], ["bad"], [101], "Euler", enable_hr=True
    )
    checks["Krea2 hires pixel upscale: B=2 matches standalone B=1 (< 1e-6) and all VAE.decode calls use B=1"] = (
        float((hr_b2[0] - hr_s0[0]).abs().max().item()) < 1e-6
        and float((hr_b2[1] - hr_s1[0]).abs().max().item()) < 1e-6
        and hr_vae.decode_batches == [1, 1, 1, 1]
        and max(hr_bb.seen_batch_sizes) <= 2
        and all(b == 2 for b in hr_prev)
    )

    # =========================================================================
    # 2. SDXL (A1111 Classic Route & Nativo Route)
    # =========================================================================
    class SyntheticSDXLClip:
        """Encodes prompts into 77-token chunks (77, 154, 231) + 2816-d ADM vector (1280-d for Comfy encode_from_tokens_scheduled)."""
        def __init__(self, ctx_dim=64):
            self.ctx_dim = ctx_dim

        def _chunk_count(self, text):
            n_words = len(str(text).split())
            if n_words > 20:
                return 3
            if n_words > 8:
                return 2
            return 1

        def encode_single(self, text, adm_dim=2816):
            chunks = self._chunk_count(text)
            seq_len = 77 * chunks
            s = str(text)
            h_val = sum((i + 1) * ord(c) for i, c in enumerate(s)) + 19
            g = torch.Generator().manual_seed(h_val % (2 ** 31 - 1))
            crossattn = torch.randn((seq_len, self.ctx_dim), generator=g)
            vector = torch.randn((adm_dim,), generator=g)
            return crossattn, vector

        def tokenize(self, text):
            return text

        def encode_from_tokens_scheduled(self, text):
            ca, vec1280 = self.encode_single(text, adm_dim=1280)
            return [[ca.unsqueeze(0), {"pooled_output": vec1280.unsqueeze(0)}]]

    sdxl_clip = SyntheticSDXLClip(ctx_dim=64)

    def make_sdxl_env():
        cfg = comfy.supported_models.SDXL({"disable_unet_model_creation": True})
        base = comfy.model_base.SDXL(cfg, device=torch.device("cpu"))
        backbone = CrossAttnSyntheticBackbone(in_channels=4, ctx_dim=64, adm_dim=2816, seed=99)
        base.diffusion_model = backbone
        unet = comfy.model_patcher.ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        unet.controlnet_linked_list = None
        unet.extra_concat_condition = None
        unet.extra_preserved_memory_during_sampling = 0
        unet.extra_model_patchers_during_sampling = []
        unet.list_controlnets = lambda: []
        vae = SyntheticVAE(in_channels=4, spatial_scale=8, seed=123)

        class FakeSDXLModel:
            is_sdxl = True
            is_sdxl_inpaint = False
            is_ssd = False
            is_sd2 = False
            is_sd1 = False
            is_sd3 = False
            lowvram = False
            parameterization = "eps"
            cond_stage_key = "txt"

            def __init__(self):
                self.alphas_cumprod = (1.0 / (1.0 + base.model_sampling.sigmas.float() ** 2)).clone()
                self.betas = (1.0 - self.alphas_cumprod / torch.cat([torch.ones(1), self.alphas_cumprod[:-1]])).clamp(0, 0.999)
                self.model = types.SimpleNamespace(conditioning_key="crossattn")
                empty_ca, empty_vec = sdxl_clip.encode_single("")
                self.cond_stage_model_empty_prompt = empty_ca[:77].unsqueeze(0)
                fo = types.SimpleNamespace(unet=unet, clip=sdxl_clip, vae=vae)
                fo.shallow_copy = lambda: types.SimpleNamespace(unet=fo.unet, clip=fo.clip, vae=fo.vae, shallow_copy=fo.shallow_copy)
                self.forge_objects = fo
                self.forge_objects_original = fo
                self.forge_objects_after_applying_lora = fo
                self.sd_checkpoint_info = types.SimpleNamespace(
                    title="sdxl_synth", short_title="sdxl_synth", name_for_extra="sdxl_synth", model_name="sdxl_synth", shorthash="abcdef0123"
                )
                self.sd_model_hash = "abcdef0123"
                self.decode_first_stage_batches = []

            def get_learned_conditioning(self, texts):
                encoded = [sdxl_clip.encode_single(t, adm_dim=2816) for t in texts]
                max_len = max(ca.shape[0] for ca, _ in encoded)
                cas = []
                for ca, _ in encoded:
                    if ca.shape[0] < max_len:
                        ca = ca.repeat(max_len // ca.shape[0], 1)
                    cas.append(ca)
                return prompt_parser.DictWithShape({
                    "crossattn": torch.stack(cas, dim=0),
                    "vector": torch.stack([v for _, v in encoded], dim=0),
                })

            def decode_first_stage(self, x):
                self.decode_first_stage_batches.append(int(x.shape[0]))
                bhwc = vae.decode(x)
                return bhwc.movedim(-1, 1) * 2.0 - 1.0

        return FakeSDXLModel(), backbone, vae

    def run_sdxl_a1111(prompts, negatives, seeds, sampler_label, scheduler_label="Normal", steps=3):
        sd_model, backbone, vae = make_sdxl_env()
        p = processing.StableDiffusionProcessingTxt2Img(
            sd_model=sd_model,
            prompt=list(prompts),
            negative_prompt=list(negatives),
            seed=seeds[0],
            batch_size=len(prompts),
            n_iter=1,
            steps=steps,
            cfg_scale=5.0,
            sampler_name=sampler_label,
            scheduler=scheduler_label,
            width=32,
            height=32,
        )
        p.prompts = list(prompts)
        p.negative_prompts = list(negatives)
        p.seeds = list(seeds)
        p.subseeds = [s + 1000 for s in seeds]
        p.all_prompts = list(prompts)
        p.all_negative_prompts = list(negatives)
        p.all_seeds = list(seeds)
        p.all_subseeds = list(p.subseeds)
        p.iteration = 0
        p.is_hr_pass = False
        p.scripts = None
        p.s_churn = 0.0
        p.s_tmin = 0.0
        p.s_tmax = float("inf")
        p.s_noise = 1.0

        step_batch_shapes = []

        with mock.patch.object(sd_models.model_data, "sd_model", sd_model), \
                mock.patch.object(sd_models.model_data, "was_loaded_at_least_once", True), \
                mock.patch.dict(shared.opts.data, {
                    "sd_vae_decode_method": "Full",
                    "pad_cond_uncond": False,
                    "pad_cond_uncond_v0": False,
                    "randn_source": "CPU",
                    "eta_ancestral": 1.0,
                }):
            from modules import rng
            p.setup_conds()
            p.rng = rng.ImageRNG(
                (4, p.height // 8, p.width // 8),
                p.seeds,
                subseeds=p.subseeds,
                subseed_strength=0.0,
            )
            x = p.rng.next()
            sampler = sd_samplers.create_sampler(p.sampler_name, sd_model)
            p.sampler = sampler
            orig_cb = sampler.callback_state

            def spy_cb(d):
                denoised = d.get("denoised")
                if isinstance(denoised, torch.Tensor):
                    step_batch_shapes.append(int(denoised.shape[0]))
                return orig_cb(d)

            sampler.callback_state = spy_cb
            latents = sampler.sample(p, x, p.c, p.uc, steps=p.steps, image_conditioning=p.txt2img_image_conditioning(x))
            decoded = processing.decode_latent_batch(sd_model, latents, target_device=torch.device("cpu"))

        return torch.stack(list(decoded), dim=0), latents, backbone, sd_model, step_batch_shapes

    # 2a. SDXL mixed chunk lengths (77 vs 154 tokens) & heterogeneous AND weights
    short_77 = "cinematic portrait of an astronaut"
    long_154 = " ".join(f"detailed_token_{i}" for i in range(12))  # > 8 words -> 154 tokens
    neg_77 = "blurry lowres"
    neg_154 = " ".join(f"bad_artifact_{i}" for i in range(11))  # > 8 words -> 154 tokens

    b2_mix, _, bb_mix, m_mix, cb_mix = run_sdxl_a1111([short_77, long_154], [neg_77, neg_154], [100, 101], "Euler")
    s0_mix, _, bb_s0, _, _ = run_sdxl_a1111([short_77], [neg_77], [100], "Euler")
    s1_mix, _, bb_s1, _, _ = run_sdxl_a1111([long_154], [neg_154], [101], "Euler")

    checks["SDXL a1111 mixed 77 vs 154 token chunks (pos & neg): Row 0 & Row 1 match standalone B=1 (< 1e-6) with zero padding corruption"] = (
        float((b2_mix[0] - s0_mix[0]).abs().max().item()) < 1e-6
        and float((b2_mix[1] - s1_mix[0]).abs().max().item()) < 1e-6
        and max(bb_mix.seen_batch_sizes) <= 2
        and 77 in bb_mix.seen_ctx_lens and 154 in bb_mix.seen_ctx_lens
        and bb_s0.seen_ctx_lens == [77] * len(bb_s0.seen_ctx_lens)
        and all(b == 2 for b in cb_mix) and len(cb_mix) == 3
        and m_mix.decode_first_stage_batches == [1, 1]
    )

    and_p0 = f"{short_77} :1.5 AND glowing nebula :0.5"
    and_p1 = f"{long_154} :0.8"
    b2_and, _, bb_and, m_and, cb_and = run_sdxl_a1111([and_p0, and_p1], [neg_77, neg_77], [100, 101], "Euler")
    s0_and, _, bb_and0, _, _ = run_sdxl_a1111([and_p0], [neg_77], [100], "Euler")
    s1_and, _, bb_and1, _, _ = run_sdxl_a1111([and_p1], [neg_77], [101], "Euler")
    checks["SDXL a1111 heterogeneous AND subprompts & weights across batch rows: B=2 matches standalone B=1 (< 1e-6)"] = (
        float((b2_and[0] - s0_and[0]).abs().max().item()) < 1e-6
        and float((b2_and[1] - s1_and[0]).abs().max().item()) < 1e-6
        and max(bb_and.seen_batch_sizes) == max(max(bb_and0.seen_batch_sizes), max(bb_and1.seen_batch_sizes)) == 3
        and all(b == 2 for b in cb_and)
        and m_and.decode_first_stage_batches == [1, 1]
    )

    # 2b. All 8 BrownianTree AlterSamplers + EXP Heun 2 x0 SDE + Euler + Euler a + DPM++ 2M SDE on SDXL
    sdxl_samplers_to_test = (
        "DPM++ SDE Comfy",
        "DPM++ 2M SDE Comfy",
        "DPM++ 3M SDE Comfy",
        "DPM++ SDE CFG++",
        "DPM++ 3M SDE CFG++",
        "DPM++ 3M SDE DY",
        "DPM++ SDE Classic",
        "DPM++ 2M SDE Turbo",
        "EXP Heun 2 x0 SDE",
        "Euler",
        "Euler a",
        "DPM++ 2M SDE",
    )
    failed_sdxl_samplers = {}
    for s_name in sdxl_samplers_to_test:
        b2_out, _, bb_s, m_s, cb_s = run_sdxl_a1111([short_77, long_154], [neg_77, neg_77], [100, 101], s_name, steps=3)
        s0_out, _, _, _, _ = run_sdxl_a1111([short_77], [neg_77], [100], s_name, steps=3)
        s1_out, _, _, _, _ = run_sdxl_a1111([long_154], [neg_77], [101], s_name, steps=3)
        max_diff = max(
            float((b2_out[0] - s0_out[0]).abs().max().item()),
            float((b2_out[1] - s1_out[0]).abs().max().item()),
        )
        if max_diff >= 1e-5 or max(bb_s.seen_batch_sizes) > 2 or m_s.decode_first_stage_batches != [1, 1] or not all(b == 2 for b in cb_s):
            failed_sdxl_samplers[s_name] = (max_diff, max(bb_s.seen_batch_sizes), m_s.decode_first_stage_batches, cb_s)

    checks["SDXL a1111 all 8 BrownianTree AlterSamplers + EXP Heun 2 x0 SDE + Euler/Euler a/DPM++ 2M SDE match B=1 (< 1e-5) with B_apply <= 2"] = (
        failed_sdxl_samplers == {}
    )

    # 2c. SDXL nativo mode (identical & distinct prompts)
    def run_sdxl_nativo(prompts, negatives, seeds, sampler_label):
        sd_model, backbone, vae = make_sdxl_env()
        p = types.SimpleNamespace(
            sd_model=sd_model,
            enable_hr=False,
            init_latent=None,
            batch_size=len(prompts),
            height=32,
            width=32,
            prompts=list(prompts),
            negative_prompts=list(negatives),
            sampler_name=sampler_label,
            scheduler="Simple",
            steps=3,
            refiner_checkpoint_info=None,
            cfg_scale=5.0,
            seed=seeds[0],
            seeds=list(seeds),
            extra_generation_params={},
            _lora_hook_specs=[],
        )
        imgs = sampling_host.sample_processing(p, "nativo")
        return torch.stack(list(imgs), dim=0), backbone, vae

    nativo_ok = True
    for s_label in ("Euler", "Euler a", "DPM++ 2M SDE"):
        for p_pair, n_pair in (
            ([short_77, short_77], [neg_77, neg_77]),
            ([short_77, long_154], [neg_77, neg_154]),
        ):
            nat_b2, nat_bb, nat_vae = run_sdxl_nativo(p_pair, n_pair, [100, 101], s_label)
            nat_s0, _, _ = run_sdxl_nativo([p_pair[0]], [n_pair[0]], [100], s_label)
            nat_s1, _, _ = run_sdxl_nativo([p_pair[1]], [n_pair[1]], [101], s_label)
            diff0 = float((nat_b2[0] - nat_s0[0]).abs().max().item())
            diff1 = float((nat_b2[1] - nat_s1[0]).abs().max().item())
            if max(diff0, diff1) >= 1e-6 or max(nat_bb.seen_batch_sizes) > 2 or nat_vae.decode_batches != [1, 1]:
                nativo_ok = False
    checks["SDXL nativo mode: B=2 (identical & distinct prompts) matches standalone B=1 (< 1e-6) with B_apply <= 2 and B=1 VAE decode"] = nativo_ok

    # =========================================================================
    # 3. Scheduler Lookup for AlterSamplers (RES4LYF Beta 57 / Bong Tangent)
    # =========================================================================
    orig_schedulers = list(sd_schedulers.schedulers)
    orig_schedulers_map = dict(sd_schedulers.schedulers_map)
    try:
        beta57 = sd_schedulers.Scheduler("beta57", "Beta 57", lambda n, **kw: torch.linspace(1.0, 0.0, n + 1))
        bong = sd_schedulers.Scheduler("bong_tangent", "Bong Tangent", lambda n, **kw: torch.linspace(1.0, 0.0, n + 1))
        sd_schedulers.schedulers.extend([beta57, bong])
        for entry in (beta57, bong):
            sd_schedulers.schedulers_map[entry.name] = entry
            sd_schedulers.schedulers_map[entry.label] = entry
        sd_samplers.get_sampler_and_scheduler.cache_clear()
        got_beta57 = sd_samplers.get_sampler_and_scheduler("EXP Heun 2 x0 SDE", "Beta 57")
        got_beta57_code = sd_samplers.get_sampler_and_scheduler("EXP Heun 2 x0 SDE", "beta57")
        got_bong = sd_samplers.get_sampler_and_scheduler("DPM++ SDE Comfy", "Bong Tangent")
        got_unknown = sd_samplers.get_sampler_and_scheduler("EXP Heun 2 x0 SDE", "NonExistentSchedule")
    finally:
        sd_schedulers.schedulers[:] = orig_schedulers
        sd_schedulers.schedulers_map.clear()
        sd_schedulers.schedulers_map.update(orig_schedulers_map)
        sd_samplers.get_sampler_and_scheduler.cache_clear()

    checks["get_sampler_and_scheduler preserves custom sd_schedulers ('Beta 57', 'Bong Tangent') on forge_alter samplers"] = (
        got_beta57 == ("EXP Heun 2 x0 SDE", "Beta 57")
        and got_beta57_code == ("EXP Heun 2 x0 SDE", "Beta 57")
        and got_bong == ("DPM++ SDE Comfy", "Bong Tangent")
        and got_unknown == ("EXP Heun 2 x0 SDE", "Normal")
    )

    # =========================================================================
    # 4. clasica#0: Non-SDE ancestral AlterSamplers honor p.rng.next() (ENSD / randn_source)
    # =========================================================================
    def run_sdxl_a1111_opts(prompts, negatives, seeds, sampler_label, *, randn_source="CPU", ensd=0, exact_parity=True, spy_rng=False):
        sd_model, backbone, vae = make_sdxl_env()
        p = processing.StableDiffusionProcessingTxt2Img(
            sd_model=sd_model,
            prompt=list(prompts),
            negative_prompt=list(negatives),
            seed=seeds[0],
            batch_size=len(prompts),
            n_iter=1,
            steps=3,
            cfg_scale=5.0,
            sampler_name=sampler_label,
            scheduler="Normal",
            width=32,
            height=32,
        )
        p.prompts = list(prompts)
        p.negative_prompts = list(negatives)
        p.seeds = list(seeds)
        p.subseeds = [s + 1000 for s in seeds]
        p.all_prompts = list(prompts)
        p.all_negative_prompts = list(negatives)
        p.all_seeds = list(seeds)
        p.all_subseeds = list(p.subseeds)
        p.iteration = 0
        p.is_hr_pass = False
        p.scripts = None
        p.s_churn = 0.0
        p.s_tmin = 0.0
        p.s_tmax = float("inf")
        p.s_noise = 1.0
        rng_calls = []

        with mock.patch.object(sd_models.model_data, "sd_model", sd_model), \
                mock.patch.object(sd_models.model_data, "was_loaded_at_least_once", True), \
                mock.patch.dict(shared.opts.data, {
                    "sd_vae_decode_method": "Full",
                    "pad_cond_uncond": False,
                    "pad_cond_uncond_v0": False,
                    "randn_source": randn_source,
                    "eta_noise_seed_delta": ensd,
                    "eta_ancestral": 1.0,
                    "batch_seed_exact_parity": exact_parity,
                }):
            from modules import rng
            p.setup_conds()
            p.rng = rng.ImageRNG(
                (4, p.height // 8, p.width // 8),
                p.seeds,
                subseeds=p.subseeds,
                subseed_strength=0.0,
            )
            if spy_rng:
                orig_next = p.rng.next

                def counted_next():
                    rng_calls.append(len(p.seeds))
                    return orig_next()

                p.rng.next = counted_next
            x = p.rng.next()
            sampler = sd_samplers.create_sampler(p.sampler_name, sd_model)
            p.sampler = sampler
            latents = sampler.sample(p, x, p.c, p.uc, steps=p.steps, image_conditioning=p.txt2img_image_conditioning(x))
            decoded = processing.decode_latent_batch(sd_model, latents, target_device=torch.device("cpu"))
        return torch.stack(list(decoded), dim=0), backbone, sd_model, rng_calls

    ancestral_rng_ok = True
    for s_anc in ("Euler A Comfy", "DPM++ 2S Ancestral Comfy"):
        cpu_b2, _, _, rng_b2 = run_sdxl_a1111_opts([short_77, long_154], [neg_77, neg_77], [100, 101], s_anc, randn_source="CPU", ensd=0, spy_rng=True)
        cpu_s0, _, _, _ = run_sdxl_a1111_opts([short_77], [neg_77], [100], s_anc, randn_source="CPU", ensd=0)
        cpu_s1, _, _, _ = run_sdxl_a1111_opts([long_154], [neg_77], [101], s_anc, randn_source="CPU", ensd=0)
        nv_b2, _, _, _ = run_sdxl_a1111_opts([short_77, long_154], [neg_77, neg_77], [100, 101], s_anc, randn_source="NV", ensd=0)
        nv_s0, _, _, _ = run_sdxl_a1111_opts([short_77], [neg_77], [100], s_anc, randn_source="NV", ensd=0)
        ensd_b2, _, _, _ = run_sdxl_a1111_opts([short_77, long_154], [neg_77, neg_77], [100, 101], s_anc, randn_source="CPU", ensd=31337)
        ensd_s0, _, _, _ = run_sdxl_a1111_opts([short_77], [neg_77], [100], s_anc, randn_source="CPU", ensd=31337)
        if (
            len(rng_b2) <= 1  # initial x + step noises via TorchHijack -> p.rng.next()
            or max(float((cpu_b2[0] - cpu_s0[0]).abs().max()), float((cpu_b2[1] - cpu_s1[0]).abs().max())) >= 1e-6
            or float((nv_b2[0] - nv_s0[0]).abs().max()) >= 1e-6
            or float((ensd_b2[0] - ensd_s0[0]).abs().max()) >= 1e-6
            or torch.equal(cpu_b2, nv_b2)
            or torch.equal(cpu_b2, ensd_b2)
        ):
            ancestral_rng_ok = False
    checks["clasica#0: non-SDE ancestral AlterSamplers use TorchHijack -> p.rng.next() (honoring randn_source CPU/NV and ENSD) with 1:1 batch parity"] = ancestral_rng_ok

    # =========================================================================
    # 5. clasica#1: batch_seed_exact_parity option (opt-out batched execution)
    # =========================================================================
    from modules import shared_options
    opt_info = shared_options.options_templates.get("batch_seed_exact_parity")
    checks["clasica#1: batch_seed_exact_parity registered in shared_options with default True"] = (
        opt_info is not None and opt_info.default is True
    )

    with mock.patch.dict(shared.opts.data, {"batch_seed_exact_parity": True}):
        _, nat_bb_on, nat_vae_on, _ = run_native_family_case("Krea2", ["cat", "cat"], ["bad", "bad"], [100, 101], "Euler")
        _, sdxl_bb_on, sdxl_m_on, _ = run_sdxl_a1111_opts([short_77, short_77], [neg_77, neg_77], [100, 101], "Euler", exact_parity=True)
    with mock.patch.dict(shared.opts.data, {"batch_seed_exact_parity": False}):
        _, nat_bb_off, nat_vae_off, _ = run_native_family_case("Krea2", ["cat", "cat"], ["bad", "bad"], [100, 101], "Euler")
        _, nat_bb_het, nat_vae_het, _ = run_native_family_case("Krea2", ["cat", "a majestic mountain landscape with snow"], ["bad", "ugly blurry"], [100, 101], "Euler")
        _, hr_bb_off, hr_vae_off, _ = run_native_family_case("Krea2", ["cat", "cat"], ["bad", "bad"], [100, 101], "Euler", enable_hr=True)
        _, sdxl_bb_off, sdxl_m_off, _ = run_sdxl_a1111_opts([short_77, short_77], [neg_77, neg_77], [100, 101], "Euler", exact_parity=False)
        _, sdxl_bb_het, sdxl_m_het, _ = run_sdxl_a1111_opts([short_77, long_154], [neg_77, neg_154], [100, 101], "Euler", exact_parity=False)
        _, nativo_bb_off, nativo_vae_off = run_sdxl_nativo([short_77, short_77], [neg_77, neg_77], [100, 101], "Euler")

    checks["clasica#1: batch_seed_exact_parity=False batches identical prompts (UNet/DiT & VAE) while keeping parallel_rows for _batch_row prompts"] = (
        max(nat_bb_on.seen_batch_sizes) <= 2 and nat_vae_on.decode_batches == [1, 1]
        and max(sdxl_bb_on.seen_batch_sizes) <= 2 and sdxl_m_on.decode_first_stage_batches == [1, 1]
        and max(nat_bb_off.seen_batch_sizes) == 4 and nat_vae_off.decode_batches == [2]
        and max(nat_bb_het.seen_batch_sizes) <= 2 and nat_vae_het.decode_batches == [2]
        and max(hr_bb_off.seen_batch_sizes) == 4 and hr_vae_off.decode_batches == [2, 2]
        and max(sdxl_bb_off.seen_batch_sizes) == 4 and sdxl_m_off.decode_first_stage_batches == [2]
        and max(sdxl_bb_het.seen_batch_sizes) <= 2 and sdxl_m_het.decode_first_stage_batches == [2]
        and max(nativo_bb_off.seen_batch_sizes) == 4 and nativo_vae_off.decode_batches == [2]
    )

    # =========================================================================
    # 6. uses_ensd metadata on forge_alter_samplers matches ENSD sensitivity
    # =========================================================================
    from modules import sd_samplers_common

    def _ensd_flag(name):
        return sd_samplers_common.is_sampler_using_eta_noise_seed_delta(
            types.SimpleNamespace(sampler_name=name, eta=None, sampler=None)
        )

    ensd_true_samplers = (
        "Euler A Comfy",
        "Euler A Comfy RF",
        "Euler A2",
        "Euler A Turbo",
        "DPM++ 2S Ancestral Comfy",
        "DPM++ 2S Ancestral Comfy RF",
        "DPM++ 2S Ancestral CFG++",
        "DPM++ 2S Ancestral CFG++ Dyn",
        "DPM++ 2S Ancestral CFG++ Intern",
        "Euler Ancestral CFG++",
        "Euler DY CFG++",
        "Euler SMEA DY CFG++",
        "Euler A DY CFG++",
        "DPM++ 2M DY CFG++",
        "DPM++ 2M DY",
        "DPM++ 3M DY",
        "DPM++ 3M SDE DY",
        "DDPM",
        "ER SDE",
        "SA-Solver",
        "SA-Solver-Pece",
        "RES Multistep Ancestral",
        "RES Multistep Ancestral CFG++",
        "Kohaku_LoNyu_Yog",
        "SEEDS 2 DP",
        "SEEDS 3 DP",
        "EXP Heun 2 x0 SDE",
    )
    ensd_false_samplers = (
        "Euler Comfy",
        "DPM++ 2M Comfy",
        "UniPC Comfy",
        "DPM++ SDE Comfy",
        "DPM++ 2M SDE Comfy",
        "DPM++ 3M SDE Comfy",
        "HeunPP2",
        "RES Solver",
    )
    checks["forge_alter_samplers sets uses_ensd=True on ENSD-sensitive alter samplers and False on deterministic/Brownian ones"] = (
        all(_ensd_flag(s) is True for s in ensd_true_samplers)
        and all(_ensd_flag(s) is False for s in ensd_false_samplers)
    )

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_batch_seed_reproducibility_checks()
        from modules import shared
        shared.total_tqdm.clear()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL", flush=True)
    return 0 if all(checks.values()) else 1


def test_batch_seed_reproducibility():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip() and not line.strip().startswith("Total progress:")]
    assert result.returncode == 0 and lines[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
