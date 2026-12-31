"""Super-resolution and diffusion upscaling engines for Extras and the REST API."""

from __future__ import annotations

import json
import os
import struct
import types
from typing import Any

import numpy as np
import torch
from PIL import Image

from modules_forge import vision_tools

_SR_FOLDER_HINTS = {
    "seedvr2": "models/diffusion_models",
    "sd_x4_upscaler": "models/Stable-diffusion",
    "relayvsr": "models/diffusion_models",
    "pid": "models/diffusion_models",
    "hunyuan15_sr": "models/diffusion_models",
    "hunyuan15_latent_upsampler": "models/latent_upscale_models",
    "supir": "models/model_patches",
}


def list_sr_models(tool: str) -> list[tuple[str, str]]:
    """Return sorted [(filename, real_path)] discovered for an SR tool or auxiliary patch."""
    from modules_forge import family_hints, model_index

    cls_names = set(family_hints.SR_TOOLS.get(tool, ()))
    entries = model_index.index()
    by_name: dict[str, str] = {}
    for entry in entries.values():
        matched = entry.get("tool") == tool or (cls_names and entry.get("cls") in cls_names)
        if not matched:
            continue
        filepath = entry.get("file") or entry.get("path")
        if not filepath:
            continue
        name = os.path.basename(filepath)
        by_name.setdefault(name, entry.get("path") or filepath)
    return sorted(by_name.items(), key=lambda item: item[0].lower())


def resolve_sr_model(tool: str, requested: str | None = None) -> str:
    """Resolve a requested model name/path for an SR tool, or return the first discovered weight."""
    if requested and requested not in ("Automatic", "None"):
        if os.path.isfile(requested):
            from modules_forge import vision_tools

            return vision_tools.ensure_allowed_model_file(requested)
        candidates = list_sr_models(tool)
        for name, path in candidates:
            stem = os.path.splitext(name)[0]
            if requested in (name, stem, path):
                return path
        raise FileNotFoundError(
            f"{tool}: requested model {requested!r} not found (available: {[n for n, _ in candidates]})"
        )
    candidates = list_sr_models(tool)
    if not candidates:
        hint = _SR_FOLDER_HINTS.get(tool, "models")
        raise FileNotFoundError(f"No model found for {tool}: put weights in {hint}")
    return candidates[0][1]


def _resolve_vae_path(requested: str | None = None, *, branches: tuple[int, ...] = (), tokens: tuple[str, ...] = (), exclude: tuple[str, ...] = ()) -> str:
    from modules import sd_vae
    from modules_forge import model_index

    if requested and requested not in ("Automatic", "None"):
        if os.path.isfile(requested):
            from modules_forge import vision_tools

            return vision_tools.ensure_allowed_model_file(requested)

    if not sd_vae.vae_dict:
        sd_vae.refresh_vae_list()

    candidates: list[tuple[str, str, int | None]] = []
    entries = model_index.index()
    for entry in entries.values():
        if entry.get("role") == "vae":
            fp = entry.get("path") or entry.get("file")
            if fp:
                candidates.append((os.path.basename(entry.get("file") or fp), fp, entry.get("vae_branch")))
    for name, fp in sd_vae.vae_dict.items():
        if fp:
            candidates.append((name, fp, None))

    if requested and requested not in ("Automatic", "None"):
        req_low = requested.lower()
        for name, fp, _ in candidates:
            base = os.path.basename(fp)
            if req_low in (name.lower(), os.path.basename(name).lower(), base.lower(), os.path.splitext(base)[0].lower()):
                return fp
        raise FileNotFoundError(f"Requested VAE {requested!r} not found")

    if branches:
        for _, fp, br in candidates:
            if br in branches:
                return fp

    exact_exts = (".safetensors", ".pt", ".pth", ".ckpt", ".bin")
    scored: list[tuple[int, str]] = []
    for name, fp, _ in candidates:
        name_low = os.path.basename(name).lower()
        base_low = os.path.basename(fp).lower()
        if any(ex in name_low or ex in base_low for ex in exclude):
            continue
        for idx, tok in enumerate(tokens):
            tok_low = tok.lower()
            matched = (
                tok_low in (name_low, base_low)
                if tok_low.endswith(exact_exts)
                else (tok_low in name_low or tok_low in base_low)
            )
            if matched:
                scored.append((idx, fp))
                break
    scored.sort(key=lambda item: (item[0], item[1]))
    if scored:
        return scored[0][1]

    raise FileNotFoundError(f"Required VAE ({tokens or branches}) not found in models/VAE or models/vae")


def _load_vae_with_metadata(path: str):
    import comfy.sd
    import comfy.utils
    from modules import sd_vae
    from modules_forge import mossfet_vae, vae_nan

    vae_nan.sync_disable_mmap()
    sd, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
    if mossfet_vae.is_mossfet_vae(sd):
        vae = mossfet_vae.build_vae(sd=sd, metadata=metadata)
    else:
        vae = comfy.sd.VAE(sd=sd, metadata=metadata)
    vae.throw_exception_if_invalid()
    sd_vae.apply_vae_reflective_padding(vae)
    return vae


def _resolve_te_paths(
    requested: str | list[str] | None,
    subdir_tokens: tuple[str, ...],
    file_token_groups: tuple[tuple[str, ...], ...],
) -> list[str]:
    from modules_forge import model_index, role_loader

    if requested:
        from modules_forge import vision_tools

        if isinstance(requested, str) and os.path.isfile(requested):
            return [vision_tools.ensure_allowed_model_file(requested)]
        if isinstance(requested, (list, tuple)) and all(os.path.isfile(p) for p in requested):
            return [vision_tools.ensure_allowed_model_file(p) for p in requested]

    roots = role_loader.role_roots("text_encoder")
    if isinstance(requested, str) and requested not in ("Automatic", "None"):
        for root in roots:
            sub = os.path.join(root, requested)
            if os.path.isdir(sub):
                files = sorted(
                    os.path.join(sub, fn) for fn in os.listdir(sub) if fn.lower().endswith(model_index.EXTENSIONS)
                )
                if files:
                    return files

    for root in roots:
        if not os.path.isdir(root):
            continue
        for entry_name in sorted(os.listdir(root)):
            low = entry_name.lower()
            full = os.path.join(root, entry_name)
            if os.path.isdir(full) and any(tok in low for tok in subdir_tokens):
                files = sorted(
                    os.path.join(full, fn) for fn in os.listdir(full) if fn.lower().endswith(model_index.EXTENSIONS)
                )
                if len(files) >= len(file_token_groups):
                    return files

    all_te_files: list[str] = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _, filenames in os.walk(root, followlinks=True):
            for fn in sorted(filenames):
                if fn.lower().endswith(model_index.EXTENSIONS):
                    all_te_files.append(os.path.join(dirpath, fn))

    selected: list[str] = []
    for tok_group in file_token_groups:
        hit = next((p for p in all_te_files if any(t in os.path.basename(p).lower() for t in tok_group)), None)
        if hit is not None:
            selected.append(hit)
    if len(selected) == len(file_token_groups):
        return selected

    raise FileNotFoundError(
        f"Required text encoder files {file_token_groups} not found in models/text_encoders"
    )


def _load_sr_clip(paths: list[str], tool: str):
    import comfy.sd
    import comfy.utils
    from modules import shared
    from modules_forge import family_hints, forge_clip, vae_nan

    cliptype_name = family_hints.SR_CLIPTYPES[tool]
    clip_type = getattr(comfy.sd.CLIPType, cliptype_name)
    vae_nan.sync_disable_mmap()
    sds, tokenizer_data = [], {}
    for p in paths:
        sd, metadata = comfy.utils.load_torch_file(p, safe_load=True, return_metadata=True)
        sd, metadata = comfy.utils.convert_old_quants(sd, model_prefix="", metadata=metadata)
        for key, value in (metadata or {}).items():
            if key.endswith("_tokenizer_json"):
                tokenizer_data[key] = value
        sds.append(sd)
    clip = comfy.sd.load_text_encoder_state_dicts(
        sds,
        embedding_directory=[shared.cmd_opts.embeddings_dir],
        clip_type=clip_type,
        tokenizer_data=tokenizer_data,
    )
    forge_clip.install_dynamic_vbar_rounding(clip)
    return clip


def _load_diffusion_only(path: str):
    import comfy.sd
    from modules_forge import vae_nan

    vae_nan.sync_disable_mmap()
    return comfy.sd.load_diffusion_model(path)


def _extract_rgba_alphas(images) -> list[Image.Image | None]:
    if not isinstance(images, (list, tuple)):
        seq = [images]
    else:
        seq = list(images)
    alphas: list[Image.Image | None] = []
    for item in seq:
        if isinstance(item, Image.Image) and "A" in item.getbands():
            alphas.append(item.getchannel("A"))
        else:
            alphas.append(None)
    return alphas


def _apply_alpha(pil_img: Image.Image, alpha: Image.Image | None) -> Image.Image:
    if alpha is None:
        return pil_img
    if alpha.size != pil_img.size:
        alpha = alpha.resize(pil_img.size, Image.Resampling.BILINEAR)
    rgba = pil_img.convert("RGBA")
    rgba.putalpha(alpha)
    return rgba


# ---------------------------------------------------------------------------
# SeedVR2 (Image & Video Restoration / Upscale)
# ---------------------------------------------------------------------------
def _div_pad_16(x: torch.Tensor) -> torch.Tensor:
    h, w = x.shape[-2:]
    ph = (16 - (h % 16)) % 16
    pw = (16 - (w % 16)) % 16
    if ph == 0 and pw == 0:
        return x
    return torch.nn.functional.pad(x, (0, pw, 0, ph), mode="constant", value=0.0)


def _pad_temporal_4n1(x: torch.Tensor) -> torch.Tensor:
    t = x.shape[0]
    if t == 1:
        return x
    if t <= 4:
        pad_n = 5 - t
        return torch.cat([x, x[-1:].repeat(pad_n, 1, 1, 1)], dim=0)
    rem = (t - 1) % 4
    if rem == 0:
        return x
    return torch.cat([x, x[-1:].repeat(4 - rem, 1, 1, 1)], dim=0)


def _apply_seedvr2_color_fix(decoded: torch.Tensor, ref: torch.Tensor, method: str) -> torch.Tensor:
    if method == "none":
        return decoded
    from comfy.ldm.seedvr.color_fix import adain_color_transfer, lab_color_transfer, wavelet_color_transfer
    import comfy.model_management

    if method not in ("lab", "wavelet", "adain"):
        raise ValueError(f"Unknown SeedVR2 color_correction method: {method!r}")

    color_dev = comfy.model_management.vae_device()
    dec_nchw = (decoded * 2.0 - 1.0).movedim(-1, 1)
    ref_nchw = (ref * 2.0 - 1.0).movedim(-1, 1)
    if ref_nchw.shape[-2:] != dec_nchw.shape[-2:]:
        ref_nchw = torch.nn.functional.interpolate(ref_nchw, size=dec_nchw.shape[-2:], mode="bicubic", align_corners=False)

    out_frames = []
    for i in range(dec_nchw.shape[0]):
        d_i = dec_nchw[i:i + 1].to(device=color_dev, dtype=torch.float32)
        r_i = ref_nchw[i:i + 1].to(device=color_dev, dtype=torch.float32)
        if method == "lab":
            fixed = lab_color_transfer(d_i, r_i)
        elif method == "wavelet":
            fixed = wavelet_color_transfer(d_i, r_i)
        else:
            fixed = adain_color_transfer(d_i, r_i)
        out_frames.append(fixed.cpu())
    joined = torch.cat(out_frames, dim=0).movedim(1, -1)
    return ((joined + 1.0) * 0.5).clamp(0.0, 1.0)


@torch.no_grad()
@vision_tools.guard_active_tool
def run_seedvr2(
    images,
    model_path: str | None = None,
    vae_path: str | None = None,
    scale: float = 2.0,
    max_resolution: int = 0,
    color_correction: str = "lab",
    steps: int = 1,
    cfg: float = 1.0,
    seed: int = 42,
) -> tuple[list[Image.Image], torch.Tensor, dict[str, Any]]:
    import comfy.model_management
    import comfy.sample
    import comfy.utils
    from modules_forge import dynamic_vram, vision_tools

    resolved_model = resolve_sr_model("seedvr2", model_path)
    resolved_vae = _resolve_vae_path(vae_path, branches=(641,), tokens=("seedvr2", "seedvr"))
    alphas = _extract_rgba_alphas(images)
    img_t = vision_tools.coerce_image_tensor(images)
    orig_t, orig_h, orig_w, _ = img_t.shape

    target_w = max(2, int(round(orig_w * float(scale))))
    target_h = max(2, int(round(orig_h * float(scale))))
    if int(max_resolution) > 0 and max(target_w, target_h) > int(max_resolution):
        cap = float(max_resolution) / float(max(target_w, target_h))
        target_w = max(2, int(round(target_w * cap)))
        target_h = max(2, int(round(target_h * cap)))
    target_w -= target_w % 2
    target_h -= target_h % 2

    def _loader(p: str) -> dict[str, Any]:
        return {"model": _load_diffusion_only(p), "vae": _load_vae_with_metadata(resolved_vae)}

    bundle = vision_tools.get_cached_tool_model("seedvr2", f"{resolved_model}", _loader, extra_paths=(resolved_vae,))
    patcher = bundle["model"]
    vae = bundle["vae"]

    try:
        resized_nchw = comfy.utils.common_upscale(
            img_t.movedim(-1, 1), target_w, target_h, "lanczos", "disabled"
        )
        orig_resized = resized_nchw.movedim(1, -1).contiguous()
        padded_nchw = _div_pad_16(resized_nchw)
        padded_t = _pad_temporal_4n1(padded_nchw.movedim(1, -1).contiguous())

        latent = vae.encode(padded_t[..., :3].cpu().float())
        if latent.ndim == 4:
            latent = latent.unsqueeze(2)

        cond_nhwc = latent.movedim(1, -1).contiguous()
        ones_mask = cond_nhwc.new_ones(cond_nhwc.shape[:-1] + (1,))
        condition = torch.cat((cond_nhwc, ones_mask), dim=-1).movedim(-1, 1).contiguous()

        diff_model = patcher.model.diffusion_model
        positive = [[diff_model.positive_conditioning.unsqueeze(0), {"condition": condition}]]
        negative = [[diff_model.negative_conditioning.unsqueeze(0), {"condition": condition}]]

        empty = torch.zeros_like(latent, device=comfy.model_management.intermediate_device())
        noise = comfy.sample.prepare_noise(empty, int(seed))
        samples = comfy.sample.sample(
            patcher,
            noise=noise,
            steps=max(1, int(steps)),
            cfg=float(cfg),
            sampler_name="euler",
            scheduler="simple",
            positive=positive,
            negative=negative,
            latent_image=empty,
            denoise=1.0,
            seed=int(seed),
        )
        decoded = vae.decode(samples)
        if decoded.ndim == 5:
            decoded = decoded[0]
        decoded = decoded[:orig_t, :target_h, :target_w, :3].cpu().float()
        decoded = _apply_seedvr2_color_fix(decoded, orig_resized[:orig_t], str(color_correction or "lab"))

        pils = vision_tools.tensor_to_pil_list(decoded)
        if any(a is not None for a in alphas):
            pils = [_apply_alpha(pil, alphas[i] if i < len(alphas) else None) for i, pil in enumerate(pils)]

        info = {
            "model": os.path.basename(resolved_model),
            "vae": os.path.basename(resolved_vae),
            "frames": int(decoded.shape[0]),
            "size": [int(decoded.shape[2]), int(decoded.shape[1])],
            "color_correction": color_correction,
        }
        return pils, decoded, info
    finally:
        dynamic_vram.after_stage()


# ---------------------------------------------------------------------------
# SD x4 Upscaler
# ---------------------------------------------------------------------------
@torch.no_grad()
@vision_tools.guard_active_tool
def run_sd_x4_upscaler(
    images,
    model_path: str | None = None,
    prompt: str = "",
    negative_prompt: str = "",
    scale_ratio: float = 4.0,
    noise_augmentation: float = 0.0,
    steps: int = 20,
    cfg: float = 7.0,
    sampler_name: str = "euler",
    scheduler: str = "normal",
    seed: int = 42,
) -> tuple[list[Image.Image], dict[str, Any]]:
    import comfy.model_management
    import comfy.sample
    import comfy.sd
    import comfy.utils
    from modules import shared
    from modules_forge import dynamic_vram, vae_nan, vision_tools

    resolved = resolve_sr_model("sd_x4_upscaler", model_path)
    img_t = vision_tools.coerce_image_tensor(images)
    b, orig_h, orig_w, _ = img_t.shape

    def _loader(p: str) -> dict[str, Any]:
        vae_nan.sync_disable_mmap()
        model, clip, vae, _ = comfy.sd.load_checkpoint_guess_config(
            p,
            output_vae=True,
            output_clip=True,
            output_model=True,
            embedding_directory=getattr(shared.cmd_opts, "embeddings_dir", None),
        )
        return {"model": model, "clip": clip, "vae": vae}

    bundle = vision_tools.get_cached_tool_model("sd_x4_upscaler", resolved, _loader)
    model, clip, vae = bundle["model"], bundle["clip"], bundle["vae"]

    try:
        width = max(4, (round(orig_w * float(scale_ratio)) // 4) * 4)
        height = max(4, (round(orig_h * float(scale_ratio)) // 4) * 4)

        pos_raw = clip.encode_from_tokens_scheduled(clip.tokenize(prompt or ""))
        neg_raw = clip.encode_from_tokens_scheduled(clip.tokenize(negative_prompt or ""))
        pixels = comfy.utils.common_upscale(
            (img_t.movedim(-1, 1) * 2.0) - 1.0,
            width // 4,
            height // 4,
            "bilinear",
            "center",
        )
        extra = {"concat_image": pixels, "noise_augmentation": float(noise_augmentation)}
        positive = [[t[0], {**t[1], **extra}] for t in pos_raw]
        negative = [[t[0], {**t[1], **extra}] for t in neg_raw]

        latent = torch.zeros([b, 4, height // 4, width // 4], device=comfy.model_management.intermediate_device())
        noise = comfy.sample.prepare_noise(latent, int(seed))
        samples = comfy.sample.sample(
            model,
            noise=noise,
            steps=max(1, int(steps)),
            cfg=float(cfg),
            sampler_name=sampler_name,
            scheduler=scheduler,
            positive=positive,
            negative=negative,
            latent_image=latent,
            denoise=1.0,
            seed=int(seed),
        )
        decoded = vae.decode(samples)
        if decoded.ndim == 5:
            decoded = decoded[:, 0]
        pils = vision_tools.tensor_to_pil_list(decoded.cpu().float())
        info = {
            "model": os.path.basename(resolved),
            "size": [width, height],
            "noise_augmentation": float(noise_augmentation),
            "steps": int(steps),
        }
        return pils, info
    finally:
        dynamic_vram.after_stage()


# ---------------------------------------------------------------------------
# PiD (Pixel Diffusion Decoder 4x Upscaler)
# ---------------------------------------------------------------------------
@torch.no_grad()
@vision_tools.guard_active_tool
def run_pid(
    images,
    model_path: str | None = None,
    vae_path: str | None = None,
    clip_path: str | None = None,
    prompt: str = "",
    latent_format: str = "flux",
    degrade_sigma: float = 0.0,
    steps: int = 4,
    cfg: float = 1.0,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    seed: int = 42,
) -> tuple[list[Image.Image], dict[str, Any]]:
    import comfy.latent_formats
    import comfy.model_management
    import comfy.sample
    import comfy.sd
    from modules_forge import dynamic_vram, family_hints, vision_tools

    resolved_model = resolve_sr_model("pid", model_path)
    fmt_key_in = str(latent_format or "flux").lower()
    if fmt_key_in == "flux":
        vae_tokens = ("ae.safetensors", "flux_vae", "flux1")
        vae_exclude = ("flux2", "wan", "hunyuan", "seedvr", "relay", "qwen", "mochi", "ace", "ltx")
    elif fmt_key_in == "qwenimage":
        vae_tokens = ("qwen_image_vae", "qwen")
        vae_exclude = ("seedvr", "relay")
    else:
        vae_tokens = ("sdxl_vae", "vae-ft-mse", "sd3")
        vae_exclude = ("wan", "hunyuan", "seedvr", "relay")

    resolved_vae = _resolve_vae_path(vae_path, tokens=vae_tokens, exclude=vae_exclude)
    resolved_clips = _resolve_te_paths(clip_path, (), (("gemma_2_2b", "gemma2"),))

    def _loader(p: str) -> dict[str, Any]:
        return {
            "model": _load_diffusion_only(p),
            "vae": _load_vae_with_metadata(resolved_vae),
            "clip": _load_sr_clip(resolved_clips, "pid"),
            "pixel_vae": comfy.sd.VAE(sd={"pixel_space_vae": torch.tensor(1.0)}),
        }

    bundle = vision_tools.get_cached_tool_model("pid", resolved_model, _loader, extra_paths=(resolved_vae, resolved_clips))
    patcher, enc_vae, clip, pixel_vae = bundle["model"], bundle["vae"], bundle["clip"], bundle["pixel_vae"]
    img_t = vision_tools.coerce_image_tensor(images)
    b = img_t.shape[0]

    try:
        encoded = enc_vae.encode(img_t[..., :3].cpu().float())
        if encoded.ndim == 5:
            encoded = encoded[:, :, 0]
        if fmt_key_in == "flux":
            fmt_lookup = "flux_128" if encoded.shape[1] == 128 else "flux_16"
        else:
            fmt_lookup = fmt_key_in
        fmt_name = family_hints.PID_LATENT_FORMATS.get(fmt_lookup)
        if fmt_name is None:
            raise ValueError(f"Unknown PiD latent_format: {latent_format!r}")
        lq_latent = getattr(comfy.latent_formats, fmt_name)().process_in(encoded)

        lq_proj = patcher.model.diffusion_model.lq_proj
        ratio = int(lq_proj.sr_scale) * int(lq_proj.latent_spatial_down_factor)
        out_h = int(lq_latent.shape[-2]) * ratio
        out_w = int(lq_latent.shape[-1]) * ratio

        sigma_t = torch.tensor([float(degrade_sigma)], dtype=torch.float32)
        extra = {"lq_latent": lq_latent, "degrade_sigma": sigma_t}
        pos_raw = clip.encode_from_tokens_scheduled(clip.tokenize(prompt or ""))
        neg_raw = clip.encode_from_tokens_scheduled(clip.tokenize(""))
        positive = [[t[0], {**t[1], **extra}] for t in pos_raw]
        negative = [[t[0], {**t[1], **extra}] for t in neg_raw]

        empty = torch.zeros([b, 3, out_h, out_w], device=comfy.model_management.intermediate_device())
        noise = comfy.sample.prepare_noise(empty, int(seed))
        samples = comfy.sample.sample(
            patcher,
            noise=noise,
            steps=max(1, int(steps)),
            cfg=float(cfg),
            sampler_name=sampler_name,
            scheduler=scheduler,
            positive=positive,
            negative=negative,
            latent_image=empty,
            denoise=1.0,
            seed=int(seed),
        )
        decoded = pixel_vae.decode(samples)
        if decoded.ndim == 5:
            decoded = decoded[:, 0]
        pils = vision_tools.tensor_to_pil_list(decoded.cpu().float())
        info = {
            "model": os.path.basename(resolved_model),
            "encoder_vae": os.path.basename(resolved_vae),
            "latent_format": fmt_key_in,
            "size": [out_w, out_h],
        }
        return pils, info
    finally:
        dynamic_vram.after_stage()


# ---------------------------------------------------------------------------
# WAN 2.2 RelayVSR Video Super-Resolution
# ---------------------------------------------------------------------------
@torch.no_grad()
@vision_tools.guard_active_tool
def run_relayvsr(
    frames,
    model_path: str | None = None,
    vae_path: str | None = None,
    detail: float = 1.0,
    steps: int = 1,
    cfg: float = 1.0,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    seed: int = 42,
) -> tuple[list[Image.Image], torch.Tensor, dict[str, Any]]:
    from comfy.ldm.wan.model_vsr import relay_keyframes, relay_latent_size
    import comfy.model_management
    import comfy.sample
    from modules_forge import dynamic_vram, vision_tools

    resolved_model = resolve_sr_model("relayvsr", model_path)
    resolved_vae = _resolve_vae_path(vae_path, branches=(1024,), tokens=("relayvsr_flash", "relayvsr"))

    def _loader(p: str) -> dict[str, Any]:
        return {"model": _load_diffusion_only(p), "vae": _load_vae_with_metadata(resolved_vae)}

    bundle = vision_tools.get_cached_tool_model("relayvsr", resolved_model, _loader, extra_paths=(resolved_vae,))
    patcher, vae = bundle["model"], bundle["vae"]
    img_t = vision_tools.coerce_image_tensor(frames)
    n_frames, h, w, _ = img_t.shape

    try:
        diff_model = patcher.model.diffusion_model
        kf_idx = relay_keyframes(n_frames)
        h_lat, w_lat = relay_latent_size(h, w, diff_model.latent_stride)
        lq_keyframes = img_t[kf_idx]

        cond_emb = diff_model.positive_conditioning.unsqueeze(0)
        cond_meta = {"lq_images": lq_keyframes}
        positive = [[cond_emb, cond_meta]]
        negative = [[cond_emb, cond_meta]]

        empty = torch.zeros([1, 48, len(kf_idx), h_lat, w_lat], device=comfy.model_management.intermediate_device())
        noise = comfy.sample.prepare_noise(empty, int(seed))
        samples = comfy.sample.sample(
            patcher,
            noise=noise,
            steps=max(1, int(steps)),
            cfg=float(cfg),
            sampler_name=sampler_name,
            scheduler=scheduler,
            positive=positive,
            negative=negative,
            latent_image=empty,
            denoise=1.0,
            seed=int(seed),
        )
        decoded = vae.decode(samples, vae_options={"lq_images": img_t.cpu().float(), "detail": float(detail)})
        if decoded.ndim == 5:
            decoded = decoded[0]
        decoded = decoded.cpu().float().clamp(0.0, 1.0)
        pils = vision_tools.tensor_to_pil_list(decoded)
        info = {
            "model": os.path.basename(resolved_model),
            "vae": os.path.basename(resolved_vae),
            "frames": int(decoded.shape[0]),
            "size": [int(decoded.shape[2]), int(decoded.shape[1])],
            "upscale_factor": int(vae.first_stage_model.upscale_factor),
        }
        return pils, decoded, info
    finally:
        dynamic_vram.after_stage()


# ---------------------------------------------------------------------------
# HunyuanVideo 1.5 Distilled Super-Resolution
# ---------------------------------------------------------------------------
@torch.no_grad()
@vision_tools.guard_active_tool
def run_hunyuan15_sr(
    frames,
    model_path: str | None = None,
    latent_upscaler_path: str | None = None,
    vae_path: str | None = None,
    clip_paths: list[str] | str | None = None,
    prompt: str = "",
    negative_prompt: str = "",
    width: int = 0,
    height: int = 0,
    scale: float = 2.0,
    noise_augmentation: float = 0.70,
    steps: int = 4,
    cfg: float = 1.0,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    seed: int = 42,
) -> tuple[list[Image.Image], torch.Tensor, dict[str, Any]]:
    import comfy.model_management
    import comfy.sample
    import comfy.utils
    from modules_forge import dynamic_vram, vision_tools
    from modules_forge.comfy_recipes import hunyuan

    resolved_model = resolve_sr_model("hunyuan15_sr", model_path)
    resolved_upsampler = resolve_sr_model("hunyuan15_latent_upsampler", latent_upscaler_path)
    resolved_vae = _resolve_vae_path(vae_path, tokens=("hunyuanvideo15_vae", "hunyuanvideo15"))
    resolved_clips = _resolve_te_paths(
        clip_paths,
        ("hunyuanvideo15", "hunyuan15"),
        (("qwen_2.5_vl", "qwen25"), ("byt5",)),
    )

    def _loader(p: str) -> dict[str, Any]:
        return {
            "model": _load_diffusion_only(p),
            "upscaler": hunyuan.latent_upscale_model_loader(resolved_upsampler),
            "vae": _load_vae_with_metadata(resolved_vae),
            "clip": _load_sr_clip(resolved_clips, "hunyuan15_sr"),
        }

    bundle = vision_tools.get_cached_tool_model("hunyuan15_sr", resolved_model, _loader, extra_paths=(resolved_upsampler, resolved_vae, resolved_clips))
    patcher, upsampler, vae, clip = bundle["model"], bundle["upscaler"], bundle["vae"], bundle["clip"]
    img_t = vision_tools.coerce_image_tensor(frames)
    _, orig_h, orig_w, _ = img_t.shape

    try:
        tgt_w = int(width) if int(width) > 0 else round(orig_w * float(scale))
        tgt_h = int(height) if int(height) > 0 else round(orig_h * float(scale))
        tgt_w = max(64, (tgt_w // 16) * 16)
        tgt_h = max(64, (tgt_h // 16) * 16)

        lq_latent = vae.encode(img_t[..., :3].cpu().float())
        s = comfy.utils.common_upscale(lq_latent, tgt_w // 16, tgt_h // 16, "bilinear", "disabled")
        up_dtype = next(upsampler.model.parameters()).dtype
        up_latent = upsampler.resample_latent(s.to(dtype=up_dtype)).cpu().float()

        in_ch = up_latent.shape[1]
        cond_latent = torch.zeros(
            [up_latent.shape[0], in_ch * 2 + 2, up_latent.shape[2], up_latent.shape[3], up_latent.shape[4]],
            device=comfy.model_management.intermediate_device(),
        )
        cond_latent[:, in_ch + 1 : 2 * in_ch + 1] = up_latent
        cond_latent[:, 2 * in_ch + 1] = 1

        extra = {"concat_latent_image": cond_latent, "noise_augmentation": float(noise_augmentation)}
        pos_raw = clip.encode_from_tokens_scheduled(clip.tokenize(prompt or ""))
        neg_raw = clip.encode_from_tokens_scheduled(clip.tokenize(negative_prompt or ""))
        positive = [[t[0], {**t[1], **extra}] for t in pos_raw]
        negative = [[t[0], {**t[1], **extra}] for t in neg_raw]

        empty = torch.zeros_like(up_latent, device=comfy.model_management.intermediate_device())
        noise = comfy.sample.prepare_noise(empty, int(seed))
        samples = comfy.sample.sample(
            patcher,
            noise=noise,
            steps=max(1, int(steps)),
            cfg=float(cfg),
            sampler_name=sampler_name,
            scheduler=scheduler,
            positive=positive,
            negative=negative,
            latent_image=empty,
            denoise=1.0,
            seed=int(seed),
        )
        decoded = vae.decode(samples)
        if decoded.ndim == 5:
            decoded = decoded[0]
        decoded = decoded.cpu().float().clamp(0.0, 1.0)
        pils = vision_tools.tensor_to_pil_list(decoded)
        info = {
            "model": os.path.basename(resolved_model),
            "upsampler": os.path.basename(resolved_upsampler),
            "vae": os.path.basename(resolved_vae),
            "frames": int(decoded.shape[0]),
            "size": [int(decoded.shape[2]), int(decoded.shape[1])],
        }
        return pils, decoded, info
    finally:
        dynamic_vram.after_stage()


# ---------------------------------------------------------------------------
# SUPIR Patch Apply & Standalone Restoration Runner
# ---------------------------------------------------------------------------
def _encode_supir_hint(vae, model_patch, image: torch.Tensor) -> torch.Tensor:
    denoise_sd = getattr(model_patch.model, "denoise_encoder_sd", None)
    if not denoise_sd:
        return vae.encode(image)
    orig_patcher = vae.patcher
    vae.patcher = orig_patcher.clone()
    patches = {f"encoder.{k}": (v,) for k, v in denoise_sd.items()}
    vae.patcher.add_patches(patches, strength_patch=1.0, strength_model=0.0)
    try:
        return vae.encode(image)
    finally:
        vae.patcher = orig_patcher


def apply_supir_patch(
    model,
    model_patch,
    vae,
    image: torch.Tensor,
    strength_start: float = 1.0,
    strength_end: float = 1.0,
    restore_cfg: float = 4.0,
    restore_cfg_s_tmin: float = 0.05,
):
    """Apply SUPIRPatch + restore_cfg guidance matching ComfyUI SUPIRApply.execute."""
    from comfy.ldm.supir.supir_patch import SUPIRPatch

    model_patched = model.clone()
    latent_format = model.get_model_object("latent_format")
    hint_latent = latent_format.process_in(_encode_supir_hint(vae, model_patch, image[:, :, :, :3]))
    patch = SUPIRPatch(
        model_patch,
        model_patch.model.project_modules,
        hint_latent,
        float(strength_start),
        float(strength_end),
    )
    patch.register(model_patched)

    if float(restore_cfg) > 0.0:
        decoded = vae.decode(latent_format.process_out(hint_latent))
        x_center = latent_format.process_in(vae.encode(decoded[:, :, :, :3]))
        sigma_max = SUPIRPatch.SIGMA_MAX
        r_cfg = float(restore_cfg)
        s_tmin = float(restore_cfg_s_tmin)

        def restore_cfg_function(args):
            denoised = args["denoised"]
            sigma = args["sigma"]
            s = sigma[0].item() if sigma.dim() > 0 else sigma.item()
            if s > s_tmin:
                ref = x_center.to(device=denoised.device, dtype=denoised.dtype)
                b = denoised.shape[0]
                if ref.shape[0] != b:
                    ref = ref.expand(b, -1, -1, -1) if ref.shape[0] == 1 else ref.repeat((b + ref.shape[0] - 1) // ref.shape[0], 1, 1, 1)[:b]
                sigma_val = sigma.view(-1, 1, 1, 1) if sigma.dim() > 0 else sigma
                d_center = denoised - ref
                denoised = denoised - d_center * ((sigma_val / sigma_max) ** r_cfg)
            return denoised

        model_patched.set_model_sampler_post_cfg_function(restore_cfg_function)

    return model_patched, hint_latent


def _read_safetensors_header(path: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if not isinstance(path, str) or not path.lower().endswith((".safetensors", ".sft")) or not os.path.isfile(path):
        return None
    try:
        with open(path, "rb") as f:
            head = f.read(8)
            if len(head) != 8:
                return None
            header_size = struct.unpack("<Q", head)[0]
            if header_size <= 0 or header_size > 100 * 1024 * 1024:
                return None
            raw = f.read(header_size)
            if len(raw) != header_size:
                return None
        header = json.loads(raw.decode("utf-8"))
        if not isinstance(header, dict):
            return None
        metadata = header.pop("__metadata__", None)
        return header, metadata if isinstance(metadata, dict) else {}
    except Exception:
        return None


def _is_supir_compatible_sdxl(fp: str, entries: dict) -> bool:
    ent = entries.get(os.path.realpath(fp), {})
    if ent.get("role") != "checkpoint" or ent.get("cls") != "SDXL":
        return False

    yaml_param = None
    if isinstance(fp, str) and os.path.isfile(fp):
        try:
            from modules.sd_models_config import find_parameterization

            yaml_param = find_parameterization(types.SimpleNamespace(filename=fp))
        except Exception:
            yaml_param = None
    if yaml_param in ("v", "flow"):
        return False

    parsed = _read_safetensors_header(fp)
    if parsed is None:
        return True
    keys_dict, metadata = parsed
    if any(k in keys_dict for k in ("edm_mean", "edm_std", "edm_vpred.sigma_max", "v_pred")):
        return False

    meta_lower = {str(k).strip().lower(): v for k, v in (metadata or {}).items()}
    for meta_key in ("modelspec.prediction_type", "prediction_type", "parameterization", "modelspec.architecture"):
        val = str(meta_lower.get(meta_key) or "").strip().lower()
        if "edm" in val:
            return False

    try:
        from modules_forge import forge_loader

        sampling_info = forge_loader.detect_sampling_info(keys_dict, metadata, yaml_parameterization=yaml_param, filename=fp)
        if sampling_info.get("prediction") in ("v", "flow"):
            return False
    except Exception:
        pass

    return True


def _resolve_supir_base_checkpoint(explicit: str | None = None) -> str:
    from modules import sd_models
    from modules_forge import model_index

    if explicit and explicit not in ("Automatic", "None") and os.path.isfile(explicit):
        from modules_forge import vision_tools

        return vision_tools.ensure_allowed_model_file(explicit)

    if not sd_models.checkpoints_list:
        sd_models.list_models()
    candidates = [info.filename for info in sd_models.checkpoints_list.values() if info.filename]
    if explicit and explicit not in ("Automatic", "None"):
        low = explicit.lower()
        for fp in candidates:
            if low in os.path.basename(fp).lower():
                return fp
        raise FileNotFoundError(f"Base checkpoint {explicit!r} not found for SUPIR")

    entries = model_index.index()
    loaded_model = getattr(getattr(sd_models, "model_data", None), "sd_model", None)
    loaded_fp = getattr(getattr(loaded_model, "sd_checkpoint_info", None), "filename", None)
    if loaded_fp:
        loaded_sampling = getattr(loaded_model, "sampling_info", None)
        loaded_pred = loaded_sampling.get("prediction") if isinstance(loaded_sampling, dict) else None
        unet_model = getattr(getattr(getattr(loaded_model, "forge_objects", None), "unet", None), "model", None)
        model_type = getattr(unet_model, "model_type", None)
        model_type_name = getattr(model_type, "name", "") if model_type is not None else ""
        if (
            loaded_pred not in ("v", "flow")
            and "EDM" not in model_type_name
            and "V_PREDICTION" not in model_type_name
            and "FLOW" not in model_type_name
            and _is_supir_compatible_sdxl(loaded_fp, entries)
        ):
            return loaded_fp

    for fp in candidates:
        if _is_supir_compatible_sdxl(fp, entries):
            return fp
    raise FileNotFoundError("SUPIR requires a standard epsilon-prediction SDXL base checkpoint in models/Stable-diffusion")


@torch.no_grad()
@vision_tools.guard_active_tool
def run_supir(
    images,
    model_path: str | None = None,
    base_checkpoint: str | None = None,
    prompt: str = "",
    negative_prompt: str = "lowres, blurry, ugly",
    scale: float = 2.0,
    strength_start: float = 1.0,
    strength_end: float = 1.0,
    restore_cfg: float = 4.0,
    restore_cfg_s_tmin: float = 0.05,
    steps: int = 20,
    cfg: float = 5.0,
    sampler_name: str = "euler",
    scheduler: str = "karras",
    seed: int = 42,
) -> tuple[list[Image.Image], dict[str, Any]]:
    import comfy.model_management
    import comfy.sample
    import comfy.sd
    import comfy.utils
    from modules import shared
    from modules_forge import dynamic_vram, vae_nan, vision_tools
    from modules_forge.comfy_recipes import model_patch as mp_recipe

    resolved_patch = resolve_sr_model("supir", model_path)
    resolved_ckpt = _resolve_supir_base_checkpoint(base_checkpoint)

    def _loader(p: str) -> dict[str, Any]:
        vae_nan.sync_disable_mmap()
        model, clip, vae, _ = comfy.sd.load_checkpoint_guess_config(
            resolved_ckpt,
            output_vae=True,
            output_clip=True,
            output_model=True,
            embedding_directory=getattr(shared.cmd_opts, "embeddings_dir", None),
        )
        try:
            loaded_patch = mp_recipe.load_model_patch(p)
        except (NameError, UnboundLocalError) as exc:
            raise ValueError(f"Unsupported model_patch checkpoint for reForge: {os.path.basename(p)}") from exc
        return {"model": model, "clip": clip, "vae": vae, "patch": loaded_patch}

    bundle = vision_tools.get_cached_tool_model("supir", resolved_patch, _loader, extra_paths=(resolved_ckpt,))
    model, clip, vae, model_patch = bundle["model"], bundle["clip"], bundle["vae"], bundle["patch"]
    img_t = vision_tools.coerce_image_tensor(images)
    b, orig_h, orig_w, _ = img_t.shape

    try:
        tgt_w = max(64, (round(orig_w * float(scale)) // 8) * 8)
        tgt_h = max(64, (round(orig_h * float(scale)) // 8) * 8)
        scaled = comfy.utils.common_upscale(img_t.movedim(-1, 1), tgt_w, tgt_h, "bicubic", "disabled").movedim(1, -1)

        patched_model, _ = apply_supir_patch(
            model,
            model_patch,
            vae,
            scaled,
            strength_start=strength_start,
            strength_end=strength_end,
            restore_cfg=restore_cfg,
            restore_cfg_s_tmin=restore_cfg_s_tmin,
        )
        positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt or ""))
        negative = clip.encode_from_tokens_scheduled(clip.tokenize(negative_prompt or ""))

        latent = torch.zeros([b, 4, tgt_h // 8, tgt_w // 8], device=comfy.model_management.intermediate_device())
        noise = comfy.sample.prepare_noise(latent, int(seed))
        samples = comfy.sample.sample(
            patched_model,
            noise=noise,
            steps=max(1, int(steps)),
            cfg=float(cfg),
            sampler_name=sampler_name,
            scheduler=scheduler,
            positive=positive,
            negative=negative,
            latent_image=latent,
            denoise=1.0,
            seed=int(seed),
        )
        decoded = vae.decode(samples)
        if decoded.ndim == 5:
            decoded = decoded[:, 0]
        pils = vision_tools.tensor_to_pil_list(decoded.cpu().float())
        info = {
            "model": os.path.basename(resolved_patch),
            "base_checkpoint": os.path.basename(resolved_ckpt),
            "size": [tgt_w, tgt_h],
            "restore_cfg": float(restore_cfg),
        }
        return pils, info
    finally:
        dynamic_vram.after_stage()
