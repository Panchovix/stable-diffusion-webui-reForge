"""Native 3D asset and multi-view generation engines for the standalone 3D tab and REST API."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from modules_forge import vision_tools

_THREED_FOLDER_HINTS = {
    "hunyuan3d": "models/Stable-diffusion or models/diffusion_models",
    "trellis2": "models/diffusion_models",
    "triposplat": "models/diffusion_models",
    "sv3d": "models/Stable-diffusion",
}


def _map_comfy_sampler(name: str | None) -> str | None:
    import comfy.samplers
    from modules import sd_samplers
    from modules_forge import native_pipeline

    raw = str(name or "").strip()
    if not raw:
        return None

    valid = set(comfy.samplers.KSampler.SAMPLERS)
    if raw in valid:
        return raw
    low = raw.lower()
    if low in valid:
        return low

    canonical = sd_samplers.samplers_map.get(low)
    if canonical is None:
        for s in getattr(sd_samplers, "all_samplers", ()):
            if s.name.lower() == low or any(a.lower() == low for a in (s.aliases or ())):
                canonical = s.name
                break
    cand = native_pipeline.sampler_name(canonical or raw)
    if cand in valid:
        return cand

    if low == "unipc" and "uni_pc" in valid:
        return "uni_pc"
    norm = low.replace(" ", "_")
    if norm in valid:
        return norm
    return None


def resolve_comfy_sampler(name: str | None, default: str = "euler") -> str:
    """Resolve a ComfyUI or A1111 sampler name strictly to comfy.samplers.KSampler.SAMPLERS."""
    import comfy.samplers

    mapped = _map_comfy_sampler(name)
    if mapped is not None:
        return mapped
    valid = set(comfy.samplers.KSampler.SAMPLERS)
    return default if default in valid else comfy.samplers.KSampler.SAMPLERS[0]


def validate_comfy_sampler(name: str | None, default: str = "euler") -> str:
    """Strictly validate and map a ComfyUI or A1111 sampler name to comfy.samplers.KSampler.SAMPLERS."""
    if name is None or not str(name).strip():
        return resolve_comfy_sampler(default, default=default)
    mapped = _map_comfy_sampler(name)
    if mapped is None:
        raise ValueError(f"Unsupported 3D sampler: {name!r}")
    return mapped


def _map_comfy_scheduler(name: str | None) -> str | None:
    import comfy.samplers
    from modules import sd_schedulers
    from modules_forge import native_pipeline

    raw = str(name or "").strip()
    if not raw:
        return None

    valid = set(comfy.samplers.KSampler.SCHEDULERS)
    if raw in valid:
        return raw
    low = raw.lower()
    if low in valid:
        return low

    for s in getattr(sd_schedulers, "schedulers", ()):
        keys = {s.name.lower(), s.label.lower(), *(a.lower() for a in (s.aliases or ()))}
        if low in keys:
            cand = native_pipeline.scheduler_name(s.name)
            return cand if cand in valid else None

    norm = low.replace(" ", "_")
    if norm in valid:
        return norm
    return None


def resolve_comfy_scheduler(name: str | None, default: str = "simple") -> str:
    """Resolve a ComfyUI or A1111 scheduler name/label strictly to comfy.samplers.KSampler.SCHEDULERS."""
    import comfy.samplers

    mapped = _map_comfy_scheduler(name)
    if mapped is not None:
        return mapped
    valid = set(comfy.samplers.KSampler.SCHEDULERS)
    return default if default in valid else comfy.samplers.KSampler.SCHEDULERS[0]


def validate_comfy_scheduler(name: str | None, default: str = "simple") -> str:
    """Strictly validate and map a ComfyUI or A1111 scheduler name/label to comfy.samplers.KSampler.SCHEDULERS."""
    if name is None or not str(name).strip():
        return resolve_comfy_scheduler(default, default=default)
    mapped = _map_comfy_scheduler(name)
    if mapped is None:
        raise ValueError(f"Unsupported 3D scheduler: {name!r}")
    return mapped


def list_3d_models(tool: str) -> list[tuple[str, str]]:
    """Return sorted [(filename, real_path)] discovered for a 3D/multi-view pipeline key."""
    from modules_forge import family_hints, model_index

    cls_names = set(family_hints.THREED_TOOLS.get(tool, ()))
    if not cls_names:
        return []
    entries = model_index.index()
    by_name: dict[str, str] = {}
    for entry in entries.values():
        if entry.get("cls") not in cls_names:
            continue
        filepath = entry.get("file") or entry.get("path")
        if not filepath:
            continue
        name = os.path.basename(filepath)
        by_name.setdefault(name, entry.get("path") or filepath)
    return sorted(by_name.items(), key=lambda item: item[0].lower())


def list_all_3d_models() -> dict[str, list[str]]:
    """Return {tool: [filename, ...]} for all supported 3D pipelines."""
    from modules_forge import family_hints

    return {tool: [name for name, _ in list_3d_models(tool)] for tool in family_hints.THREED_TOOLS}


def resolve_3d_model(tool: str, requested: str | None = None) -> str:
    """Resolve a requested 3D model filename/stem/path or return the first discovered weight."""
    if requested and requested not in ("Automatic", "None"):
        if os.path.isfile(requested):
            from modules_forge import vision_tools

            return vision_tools.ensure_allowed_model_file(requested)
        candidates = list_3d_models(tool)
        for name, path in candidates:
            stem = os.path.splitext(name)[0]
            if requested in (name, stem, path):
                return path
        raise FileNotFoundError(
            f"{tool}: requested model {requested!r} not found (available: {[n for n, _ in candidates]})"
        )
    candidates = list_3d_models(tool)
    if not candidates:
        hint = _THREED_FOLDER_HINTS.get(tool, "models")
        raise FileNotFoundError(f"No model found for {tool}: put weights in {hint}")
    return candidates[0][1]


def _resolve_clip_vision_path(requested: str | None = None, *, arch: str | None = None, tokens: tuple[str, ...] = ()) -> str:
    from modules_forge import model_index

    if requested and requested not in ("Automatic", "None") and os.path.isfile(requested):
        from modules_forge import vision_tools

        return vision_tools.ensure_allowed_model_file(requested)

    candidates: list[tuple[str, str, str | None]] = []
    entries = model_index.index()
    for entry in entries.values():
        if entry.get("role") == "clip_vision":
            fp = entry.get("path") or entry.get("file")
            if fp:
                candidates.append((os.path.basename(entry.get("file") or fp), fp, entry.get("vision_arch")))

    for root in model_index.roots(["clip_vision"]):
        for dirpath, _, filenames in os.walk(root):
            for fn in sorted(filenames):
                if not fn.lower().endswith(model_index.EXTENSIONS):
                    continue
                fp = os.path.join(dirpath, fn)
                if any(os.path.realpath(fp) == os.path.realpath(c[1]) for c in candidates):
                    continue
                scanned = model_index.scan(fp)
                candidates.append((fn, fp, scanned.get("vision_arch")))

    if requested and requested not in ("Automatic", "None"):
        req_low = requested.lower()
        for name, fp, _ in candidates:
            base = os.path.basename(fp).lower()
            if req_low in (name.lower(), base, os.path.splitext(base)[0]):
                return fp
        raise FileNotFoundError(f"Requested clip_vision {requested!r} not found")

    if arch:
        for _, fp, varch in candidates:
            if varch == arch:
                return fp

    for tok in tokens:
        tok_low = tok.lower()
        for name, fp, _ in candidates:
            if tok_low in name.lower() or tok_low in os.path.basename(fp).lower():
                return fp

    raise FileNotFoundError(f"Required clip_vision ({arch or tokens}) not found in models/clip_vision")


def _extract_image_and_mask(image, mask=None, *, auto_remove_bg: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    from modules_forge import vision_tools

    img_t = vision_tools.coerce_image_tensor(image)
    b, h, w, _ = img_t.shape

    if mask is not None:
        if isinstance(mask, Image.Image):
            arr = np.asarray(mask.convert("L"), dtype=np.float32) / 255.0
            m_t = torch.from_numpy(arr).unsqueeze(0)
        elif isinstance(mask, np.ndarray):
            arr = mask.astype(np.float32) / (255.0 if mask.dtype == np.uint8 else 1.0)
            if arr.ndim == 3:
                arr = arr[..., 0]
            m_t = torch.from_numpy(arr).unsqueeze(0)
        elif isinstance(mask, torch.Tensor):
            t = mask.detach().cpu().float()
            if t.ndim == 2:
                t = t.unsqueeze(0)
            elif t.ndim == 4:
                t = t[:, 0] if t.shape[1] == 1 else t[..., 0]
            m_t = t
        else:
            raise TypeError(f"Unsupported mask type: {type(mask).__name__}")
        if tuple(m_t.shape[1:]) != (h, w):
            m_t = F.interpolate(m_t[:, None], size=(h, w), mode="bilinear", align_corners=False)[:, 0]
        return img_t, m_t.clamp(0.0, 1.0)

    if isinstance(image, Image.Image) and "A" in image.getbands():
        alpha = np.asarray(image.getchannel("A"), dtype=np.float32) / 255.0
        if alpha.min() < 0.98:
            return img_t, torch.from_numpy(alpha).unsqueeze(0).clamp(0.0, 1.0)

    if auto_remove_bg:
        try:
            _, mask_pils, _ = vision_tools.run_birefnet([image], output_mode="mask", keep_cached=False)
            alpha = np.asarray(mask_pils[0].convert("L"), dtype=np.float32) / 255.0
            return img_t, torch.from_numpy(alpha).unsqueeze(0).clamp(0.0, 1.0)
        except FileNotFoundError:
            pass

    return img_t, torch.ones((b, h, w), dtype=torch.float32)


def _crop_to_mask(rgb_t: torch.Tensor, mask_t: torch.Tensor, *, size: int = 1024, pad_factor: float = 1.0, bg: float = 0.0) -> torch.Tensor:
    import comfy.utils

    img = rgb_t[0].clamp(0.0, 1.0)
    alpha = mask_t[0].clamp(0.0, 1.0)
    h, w = img.shape[:2]

    ys, xs = torch.nonzero(alpha > 0.5, as_tuple=True)
    if xs.numel() > 0:
        x0, x1 = int(xs.min().item()), int(xs.max().item()) + 1
        y0, y1 = int(ys.min().item()), int(ys.max().item()) + 1
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        half = max(x1 - x0, y1 - y0) * 0.5 * float(pad_factor)
        left, top = int(round(cx - half)), int(round(cy - half))
        side = max(1, int(round(half * 2.0)))
    else:
        side = max(h, w)
        left = (w - side) // 2
        top = (h - side) // 2

    comp = img * alpha.unsqueeze(-1) + bg * (1.0 - alpha.unsqueeze(-1))
    canvas = torch.full((side, side, 3), float(bg), dtype=torch.float32)
    sx0, sy0 = max(left, 0), max(top, 0)
    sx1, sy1 = min(left + side, w), min(top + side, h)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - top : sy1 - top, sx0 - left : sx1 - left] = comp[sy0:sy1, sx0:sx1]

    resized = comfy.utils.common_upscale(canvas.permute(2, 0, 1).unsqueeze(0), size, size, "lanczos", "disabled")
    return resized.squeeze(0).permute(1, 2, 0).unsqueeze(0).clamp(0.0, 1.0)


def _triposplat_preprocess(rgb_t: torch.Tensor, mask_t: torch.Tensor, erode_radius: int = 1, size: int = 1024) -> torch.Tensor:
    import comfy.utils

    size = max(16, (int(size) // 16) * 16)
    rgb = rgb_t[0, ..., :3].clamp(0.0, 1.0).movedim(-1, 0)
    alpha = mask_t[0].clamp(0.0, 1.0).unsqueeze(0)
    rgba = torch.cat([rgb, alpha], dim=0).unsqueeze(0)

    h, w = rgba.shape[-2:]
    scale = size / max(1, min(w, h))
    rgba = comfy.utils.common_upscale(rgba, max(1, round(w * scale)), max(1, round(h * scale)), "lanczos", "disabled").clamp(0.0, 1.0)

    a = rgba[:, 3:4]
    if erode_radius > 0:
        a = -F.max_pool2d(-a, 2 * int(erode_radius) + 1, stride=1, padding=int(erode_radius))
        rgba = torch.cat([rgba[:, :3], a], dim=1)

    ys, xs = torch.nonzero(a[0, 0] > 0, as_tuple=True)
    if xs.numel() == 0:
        ys, xs = torch.nonzero(rgba[0, 3] > -1, as_tuple=True)
    x0, x1 = int(xs.min().item()), int(xs.max().item())
    y0, y1 = int(ys.min().item()), int(ys.max().item())
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    half = max(1.0, max(x1 - x0, y1 - y0) / 2.0 * 1.2)
    left, upper, right, lower = int(cx - half), int(cy - half), int(cx + half), int(cy + half)

    cur_h, cur_w = rgba.shape[-2:]
    crop = rgba.new_zeros((1, 4, max(1, lower - upper), max(1, right - left)))
    sx0, sy0, sx1, sy1 = max(left, 0), max(upper, 0), min(right, cur_w), min(lower, cur_h)
    if sx1 > sx0 and sy1 > sy0:
        crop[:, :, sy0 - upper : sy1 - upper, sx0 - left : sx1 - left] = rgba[:, :, sy0:sy1, sx0:sx1]

    crop = comfy.utils.common_upscale(crop, size, size, "lanczos", "disabled").clamp(0.0, 1.0)
    return (crop[:, :3] * crop[:, 3:4])[0].movedim(0, -1).unsqueeze(0)


# ---------------------------------------------------------------------------
# Hunyuan3D 2.0 / 2.0-mini / 2.1 Shape Mesh Generation
# ---------------------------------------------------------------------------
@torch.no_grad()
@vision_tools.guard_active_tool
def run_hunyuan3d(
    image,
    *,
    model_path: str | None = None,
    vae_path: str | None = None,
    clip_vision_path: str | None = None,
    views: dict[str, Any] | None = None,
    latent_resolution: int = 0,
    octree_resolution: int = 256,
    num_chunks: int = 8000,
    threshold: float = 0.6,
    algorithm: str = "surface net",
    steps: int = 30,
    cfg: float = 5.5,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    seed: int = 42,
    auto_remove_bg: bool = False,
    outdir: str | None = None,
) -> tuple[str, bytes, Image.Image, dict[str, Any]]:
    import comfy.clip_vision
    from comfy.ldm.modules.diffusionmodules.mmdit import get_1d_sincos_pos_embed_from_grid_torch
    import comfy.model_management
    import comfy.sample
    import comfy.sd
    from modules_forge import dynamic_vram, family_hints, mesh_export, sr_tools, vae_nan, vision_tools

    mesh_export.resolve_3d_outdir(outdir, create=False)
    resolved_model = resolve_3d_model("hunyuan3d", model_path)
    resolved_sampler = resolve_comfy_sampler(sampler_name)
    resolved_scheduler = resolve_comfy_scheduler(scheduler)

    # Run BiRefNet background removal transiently (keep_cached=False) so _LOADED_TOOL retains the cached 3D model across runs.
    img_t, mask_t = _extract_image_and_mask(image, auto_remove_bg=auto_remove_bg)
    prep_front = _crop_to_mask(img_t, mask_t, size=518, pad_factor=1.1, bg=1.0)
    preview_pil = vision_tools.tensor_to_pil_list(prep_front)[0]

    ordered_views = [("front", prep_front)]
    for side in ("left", "back", "right"):
        side_img = (views or {}).get(side)
        if side_img is not None:
            st, sm = _extract_image_and_mask(side_img, auto_remove_bg=auto_remove_bg)
            ordered_views.append((side, _crop_to_mask(st, sm, size=518, pad_factor=1.1, bg=1.0)))

    def _loader(p: str) -> dict[str, Any]:
        vae_nan.sync_disable_mmap()
        out = comfy.sd.load_checkpoint_guess_config(p, output_vae=True, output_clip=False, output_clipvision=True)
        patcher, _, vae, cv = out
        if vae is None:
            vp = sr_tools._resolve_vae_path(vae_path, branches=family_hints.THREED_VAE_BRANCHES["hunyuan3d_shape"], tokens=("shape_vae", "hunyuan3d"))
            vae = sr_tools._load_vae_with_metadata(vp)
        if cv is None:
            cv_p = _resolve_clip_vision_path(clip_vision_path, arch="dino2_giant", tokens=("dino2", "dinov2"))
            vae_nan.sync_disable_mmap()
            cv = comfy.clip_vision.load(cv_p)
        return {"model": patcher, "vae": vae, "clip_vision": cv}

    bundle = vision_tools.get_cached_tool_model("hunyuan3d", resolved_model, _loader, extra_paths=(vae_path, clip_vision_path))
    patcher, vae, cv = bundle["model"], bundle["vae"], bundle["clip_vision"]

    try:
        if len(ordered_views) == 1:
            embeds = cv.encode_image(prep_front).last_hidden_state
        else:
            pos_embeds = None
            parts = []
            for idx, (_, v_t) in enumerate(ordered_views):
                hidden = cv.encode_image(v_t).last_hidden_state
                if pos_embeds is None:
                    pos_embeds = get_1d_sincos_pos_embed_from_grid_torch(hidden.shape[-1], torch.arange(4))
                parts.append(hidden + pos_embeds[idx].to(hidden.device, hidden.dtype).reshape(1, 1, -1))
            embeds = torch.cat(parts, dim=1)

        positive = [[embeds, {}]]
        negative = [[torch.zeros_like(embeds), {}]]

        lat_res = int(latent_resolution)
        if lat_res <= 0:
            diff_depth = int(getattr(patcher.model.diffusion_model, "depth", 0) or 0)
            lat_res = 4096 if diff_depth == 21 else 3072

        empty = torch.zeros([1, 64, lat_res], device=comfy.model_management.intermediate_device())
        noise = comfy.sample.prepare_noise(empty, int(seed))
        samples = comfy.sample.sample(
            patcher,
            noise=noise,
            steps=max(1, int(steps)),
            cfg=float(cfg),
            sampler_name=resolved_sampler,
            scheduler=resolved_scheduler,
            positive=positive,
            negative=negative,
            latent_image=empty,
            denoise=1.0,
            seed=int(seed),
        )

        voxels = vae.decode(
            samples,
            vae_options={"num_chunks": max(1000, int(num_chunks)), "octree_resolution": max(16, int(octree_resolution))},
        )
        grid = voxels[0] if voxels.ndim == 4 else voxels
        if str(algorithm).lower() == "basic":
            verts, faces = mesh_export.voxel_to_mesh_basic(grid, threshold=float(threshold))
        else:
            verts, faces = mesh_export.voxel_to_mesh_surfnet(grid, threshold=float(threshold))

        if verts.shape[0] == 0 or faces.shape[0] == 0:
            raise ValueError("Hunyuan3D produced an empty mesh; adjust threshold or input framing")

        normals = mesh_export.compute_vertex_normals(verts, faces)
        info = {
            "tool": "hunyuan3d",
            "model": os.path.basename(resolved_model),
            "sampler_name": resolved_sampler,
            "scheduler": resolved_scheduler,
            "latent_resolution": lat_res,
            "octree_resolution": int(octree_resolution),
            "algorithm": str(algorithm),
            "vertices": int(verts.shape[0]),
            "faces": int(faces.shape[0]),
        }
        glb_bytes = mesh_export.save_glb(verts, faces, normals=normals, metadata=info)
        assert isinstance(glb_bytes, bytes)
        glb_path = mesh_export.save_3d_artifact(glb_bytes, "glb", "hunyuan3d", outdir)
        return glb_path, glb_bytes, preview_pil, info
    finally:
        dynamic_vram.after_stage()


# ---------------------------------------------------------------------------
# TRELLIS.2 Structured 3D Asset & PBR Mesh Generation
# ---------------------------------------------------------------------------
def _trellis_dinov3_encode(clip_vision_model, image_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    import comfy.model_management
    import comfy.utils

    comfy.model_management.load_model_gpu(clip_vision_model.patcher)
    dev = comfy.model_management.get_torch_device()
    out_dev = comfy.model_management.intermediate_device()
    mean = torch.tensor(getattr(clip_vision_model, "image_mean", None) or [0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(getattr(clip_vision_model, "image_std", None) or [0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    bchw = image_t[..., :3].movedim(-1, 1).contiguous().float().clamp(0.0, 1.0)
    x512 = (comfy.utils.common_upscale(bchw, 512, 512, "lanczos", "disabled").to(dev) - mean) / std
    x1024 = (comfy.utils.common_upscale(bchw, 1024, 1024, "lanczos", "disabled").to(dev) - mean) / std
    t512 = clip_vision_model.model(x512, skip_norm_elementwise=True)[0].to(out_dev)
    t1024 = clip_vision_model.model(x1024, skip_norm_elementwise=True)[0].to(out_dev)
    return t512, t1024


def _trellis_with_extras(conditioning: list[list[Any]], extras: dict[str, Any]) -> list[list[Any]]:
    return [[entry[0], {**entry[1], **extras}] for entry in conditioning]


@torch.no_grad()
@vision_tools.guard_active_tool
def run_trellis2(
    image,
    *,
    mask=None,
    model_path: str | None = None,
    shape_vae_path: str | None = None,
    texture_vae_path: str | None = None,
    clip_vision_path: str | None = None,
    resolution: int = 512,
    generate_texture: bool = True,
    steps: int = 12,
    cfg: float = 7.5,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    seed: int = 42,
    auto_remove_bg: bool = True,
    outdir: str | None = None,
) -> tuple[str, bytes, Image.Image, dict[str, Any]]:
    import comfy.clip_vision
    import comfy.latent_formats
    from comfy.ldm.trellis2.vae import SparseTensor
    import comfy.model_management
    import comfy.sample
    from modules_forge import dynamic_vram, family_hints, mesh_export, sr_tools, vae_nan, vision_tools

    mesh_export.resolve_3d_outdir(outdir, create=False)
    resolved_model = resolve_3d_model("trellis2", model_path)
    res_shape_vae = sr_tools._resolve_vae_path(
        shape_vae_path,
        branches=family_hints.THREED_VAE_BRANCHES["trellis2_shape"],
        tokens=("trellis_2_shape", "trellis2_shape"),
    )
    res_tex_vae: str | None = None
    if generate_texture:
        try:
            res_tex_vae = sr_tools._resolve_vae_path(
                texture_vae_path,
                branches=family_hints.THREED_VAE_BRANCHES["trellis2_texture"],
                tokens=("trellis_2_texture", "trellis2_texture"),
            )
        except FileNotFoundError:
            res_tex_vae = None
    res_cv = _resolve_clip_vision_path(clip_vision_path, arch="dinov3_large", tokens=("dino_v3_vit_l", "dino_v3_vitl", "dinov3_large"))
    resolved_sampler = resolve_comfy_sampler(sampler_name)
    resolved_scheduler = resolve_comfy_scheduler(scheduler)

    # Run BiRefNet background removal transiently (keep_cached=False) so _LOADED_TOOL retains the cached 3D model across runs.
    target_res = 1024 if int(resolution) >= 1024 else 512
    img_t, mask_t = _extract_image_and_mask(image, mask=mask, auto_remove_bg=auto_remove_bg)
    prep = _crop_to_mask(img_t, mask_t, size=1024, pad_factor=1.0, bg=0.0)
    preview_pil = vision_tools.tensor_to_pil_list(prep)[0]

    def _loader(p: str) -> dict[str, Any]:
        vae_nan.sync_disable_mmap()
        return {
            "model": sr_tools._load_diffusion_only(p),
            "shape_vae": sr_tools._load_vae_with_metadata(res_shape_vae),
            "tex_vae": sr_tools._load_vae_with_metadata(res_tex_vae) if res_tex_vae else None,
            "clip_vision": comfy.clip_vision.load(res_cv),
        }

    bundle = vision_tools.get_cached_tool_model("trellis2", resolved_model, _loader, extra_paths=(res_shape_vae, res_tex_vae, res_cv))
    patcher, shape_vae, tex_vae, cv = bundle["model"], bundle["shape_vae"], bundle["tex_vae"], bundle["clip_vision"]

    try:
        cond_512, cond_1024 = _trellis_dinov3_encode(cv, prep)
        pos_base = [[cond_512, {"embeds": cond_1024}]]
        neg_base = [[torch.zeros_like(cond_512), {"embeds": torch.zeros_like(cond_1024)}]]

        inter_dev = comfy.model_management.intermediate_device()
        dev = comfy.model_management.get_torch_device()

        # Stage 1: sparse structure
        empty_ss = torch.zeros([1, 32, 16, 16, 16], device=inter_dev)
        noise_ss = comfy.sample.prepare_noise(empty_ss, int(seed))
        sampled_ss = comfy.sample.sample(
            patcher,
            noise=noise_ss,
            steps=max(1, int(steps)),
            cfg=float(cfg),
            sampler_name=resolved_sampler,
            scheduler=resolved_scheduler,
            positive=pos_base,
            negative=neg_base,
            latent_image=empty_ss,
            denoise=1.0,
            seed=int(seed),
        )
        ss_slice = sampled_ss[:, :8]
        shape_vae.prepare_decode(ss_slice.shape)
        dec_ss = shape_vae.first_stage_model.decode_structure(ss_slice.to(device=dev, dtype=shape_vae.vae_dtype)) > 0
        if dec_ss.shape[2] != 32:
            ratio = dec_ss.shape[2] // 32
            dec_ss = F.max_pool3d(dec_ss.float(), ratio, ratio, 0) > 0.5

        coords = torch.argwhere(dec_ss.bool())[:, [0, 2, 3, 4]].int()
        if coords.shape[0] == 0:
            raise ValueError("TRELLIS.2 generated an empty structure grid; try an input with a clear foreground object")
        counts = torch.tensor([int(coords.shape[0])], dtype=torch.int64)

        # Stage 2: 512-resolution shape pass
        shape_extras = {
            "trellis2_generation_mode": "shape_generation_512",
            "trellis2_coords": coords,
            "trellis2_coord_counts": counts,
        }
        empty_shape = torch.zeros([1, 32, int(coords.shape[0]), 1], device=inter_dev)
        noise_shape = comfy.sample.prepare_noise(empty_shape, int(seed) + 1)
        sampled_shape = comfy.sample.sample(
            patcher,
            noise=noise_shape,
            steps=max(1, int(steps)),
            cfg=float(cfg),
            sampler_name=resolved_sampler,
            scheduler=resolved_scheduler,
            positive=_trellis_with_extras(pos_base, shape_extras),
            negative=_trellis_with_extras(neg_base, shape_extras),
            latent_image=empty_shape,
            denoise=1.0,
            seed=int(seed) + 1,
        )

        shape_fmt = getattr(comfy.latent_formats, family_hints.THREED_LATENT_FORMATS["trellis2_shape"])()
        shape_feats_flat = sampled_shape.squeeze(-1).transpose(1, 2).reshape(-1, 32)
        if target_res >= 1024:
            shape_vae.prepare_decode(sampled_shape.shape)
            slat_lr = SparseTensor(feats=shape_fmt.process_out(shape_feats_flat.to(dev)), coords=coords.to(dev))
            hr_coords = shape_vae.first_stage_model.upsample_shape(slat_lr.to(shape_vae.vae_dtype), upsample_times=4)
            grid_res = target_res // 16
            spatial = hr_coords[:, 1:].float().add_(0.5).mul_(grid_res / 512.0)
            coords = torch.cat([hr_coords[:, :1], spatial.int()], dim=1).unique(dim=0)
            coords[:, 0] = 0
            counts = torch.tensor([int(coords.shape[0])], dtype=torch.int64)
            shape_extras = {
                "trellis2_generation_mode": "shape_generation",
                "trellis2_coords": coords,
                "trellis2_coord_counts": counts,
            }
            empty_shape_hr = torch.zeros([1, 32, int(coords.shape[0]), 1], device=inter_dev)
            noise_shape_hr = comfy.sample.prepare_noise(empty_shape_hr, int(seed) + 2)
            sampled_shape = comfy.sample.sample(
                patcher,
                noise=noise_shape_hr,
                steps=max(1, int(steps)),
                cfg=float(cfg),
                sampler_name=resolved_sampler,
                scheduler=resolved_scheduler,
                positive=_trellis_with_extras(pos_base, shape_extras),
                negative=_trellis_with_extras(neg_base, shape_extras),
                latent_image=empty_shape_hr,
                denoise=1.0,
                seed=int(seed) + 2,
            )
            shape_feats_flat = sampled_shape.squeeze(-1).transpose(1, 2).reshape(-1, 32)

        shape_vae.prepare_decode(sampled_shape.shape)
        slat_shape = SparseTensor(feats=shape_fmt.process_out(shape_feats_flat.to(dev)), coords=coords.to(dev))
        mesh_list, subs = shape_vae.first_stage_model.decode_shape_slat(slat_shape.to(shape_vae.vae_dtype), target_res)
        v_raw, f_raw = mesh_list[0]
        verts = torch.stack([v_raw[..., 0], v_raw[..., 2], -v_raw[..., 1]], dim=-1).float().cpu()
        faces = f_raw.int().cpu()
        if verts.shape[0] == 0 or faces.shape[0] == 0:
            raise ValueError("TRELLIS.2 shape decode produced an empty mesh")

        vertex_colors: torch.Tensor | None = None
        textured = False
        has_tex_branch = bool(getattr(patcher.model.diffusion_model, "init_txt_model", True))
        if generate_texture and tex_vae is not None and has_tex_branch:
            tex_extras = {
                "trellis2_generation_mode": "texture_generation",
                "trellis2_coords": coords,
                "trellis2_coord_counts": counts,
                "trellis2_shape_slat": shape_feats_flat,
                "trellis2_model_frame": "z_up",
            }
            empty_tex = torch.zeros([1, 32, int(coords.shape[0]), 1], device=inter_dev)
            noise_tex = comfy.sample.prepare_noise(empty_tex, int(seed) + 3)
            sampled_tex = comfy.sample.sample(
                patcher,
                noise=noise_tex,
                steps=max(1, int(steps)),
                cfg=float(cfg),
                sampler_name=resolved_sampler,
                scheduler=resolved_scheduler,
                positive=_trellis_with_extras(pos_base, tex_extras),
                negative=_trellis_with_extras(neg_base, tex_extras),
                latent_image=empty_tex,
                denoise=1.0,
                seed=int(seed) + 3,
            )
            tex_fmt = getattr(comfy.latent_formats, family_hints.THREED_LATENT_FORMATS["trellis2_texture"])()
            tex_feats_flat = sampled_tex.squeeze(-1).transpose(1, 2).reshape(-1, 32)
            tex_vae.prepare_decode(sampled_tex.shape)
            slat_tex = SparseTensor(feats=tex_fmt.process_out(tex_feats_flat.to(dev)), coords=coords.to(dev))
            voxel = tex_vae.first_stage_model.decode_tex_slat(slat_tex.to(tex_vae.vae_dtype), subs)
            vox_coords = voxel.coords
            if vox_coords.numel() > 0:
                sp = vox_coords[:, 1:] if vox_coords.shape[-1] == 4 else vox_coords
                vox_yup = torch.stack([sp[:, 0], sp[:, 2], (target_res - 1) - sp[:, 1]], dim=-1)
                vertex_colors = mesh_export.paint_mesh_with_voxels(verts, vox_yup, voxel.feats, target_res)
                textured = True

        normals = mesh_export.compute_vertex_normals(verts, faces)
        info = {
            "tool": "trellis2",
            "model": os.path.basename(resolved_model),
            "sampler_name": resolved_sampler,
            "scheduler": resolved_scheduler,
            "resolution": target_res,
            "textured": textured,
            "vertices": int(verts.shape[0]),
            "faces": int(faces.shape[0]),
        }
        glb_bytes = mesh_export.save_glb(verts, faces, vertex_colors=vertex_colors, normals=normals, metadata=info)
        assert isinstance(glb_bytes, bytes)
        glb_path = mesh_export.save_3d_artifact(glb_bytes, "glb", "trellis2", outdir)
        return glb_path, glb_bytes, preview_pil, info
    finally:
        dynamic_vram.after_stage()


# ---------------------------------------------------------------------------
# 3D Gaussian Splat Generation
# ---------------------------------------------------------------------------
@torch.no_grad()
@vision_tools.guard_active_tool
def run_triposplat(
    image,
    *,
    mask=None,
    model_path: str | None = None,
    vae_path: str | None = None,
    ref_vae_path: str | None = None,
    clip_vision_path: str | None = None,
    erode_radius: int = 1,
    preprocess_size: int = 1024,
    num_gaussians: int = 262144,
    steps: int = 20,
    cfg: float = 5.0,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    seed: int = 42,
    auto_remove_bg: bool = True,
    outdir: str | None = None,
) -> tuple[str, bytes, Image.Image, dict[str, Any]]:
    import comfy.clip_vision
    from comfy.ldm.triposplat.preview import decode_x0_to_image
    import comfy.model_management
    import comfy.nested_tensor
    import comfy.sample
    from modules_forge import dynamic_vram, family_hints, mesh_export, sr_tools, vae_nan, vision_tools

    mesh_export.resolve_3d_outdir(outdir, create=False)
    resolved_model = resolve_3d_model("triposplat", model_path)
    res_splat_vae = sr_tools._resolve_vae_path(
        vae_path,
        branches=family_hints.THREED_VAE_BRANCHES["triposplat_decoder"],
        tokens=("triposplat_vae", "triposplat"),
    )
    res_ref_vae = sr_tools._resolve_vae_path(
        ref_vae_path,
        tokens=("flux2-vae", "flux2_vae", "flux2"),
        exclude=("wan", "hunyuan", "seedvr", "relay", "trellis", "triposplat"),
    )
    res_cv = _resolve_clip_vision_path(clip_vision_path, arch="dinov3_vith", tokens=("dino_v3_vit_h", "dino_v3_vith", "dinov3_vith"))
    resolved_sampler = resolve_comfy_sampler(sampler_name)
    resolved_scheduler = resolve_comfy_scheduler(scheduler)

    # Run BiRefNet background removal transiently (keep_cached=False) so _LOADED_TOOL retains the cached 3D model across runs.
    img_t, mask_t = _extract_image_and_mask(image, mask=mask, auto_remove_bg=auto_remove_bg)
    prepared = _triposplat_preprocess(img_t, mask_t, erode_radius=int(erode_radius), size=int(preprocess_size))
    preview_pil = vision_tools.tensor_to_pil_list(prepared)[0]

    def _loader(p: str) -> dict[str, Any]:
        vae_nan.sync_disable_mmap()
        return {
            "model": sr_tools._load_diffusion_only(p),
            "splat_vae": sr_tools._load_vae_with_metadata(res_splat_vae),
            "ref_vae": sr_tools._load_vae_with_metadata(res_ref_vae),
            "clip_vision": comfy.clip_vision.load(res_cv),
        }

    bundle = vision_tools.get_cached_tool_model("triposplat", resolved_model, _loader, extra_paths=(res_splat_vae, res_ref_vae, res_cv))
    patcher, splat_vae, ref_vae, cv = bundle["model"], bundle["splat_vae"], bundle["ref_vae"], bundle["clip_vision"]

    try:
        comfy.model_management.load_model_gpu(cv.patcher)
        cv_dev = cv.load_device
        mean = torch.tensor([0.485, 0.456, 0.406], device=cv_dev).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=cv_dev).view(1, 3, 1, 1)
        cv_in = (prepared.movedim(-1, 1).to(cv_dev) - mean) / std
        seq = cv.model(pixel_values=cv_in.float())[0]
        inter_dev = comfy.model_management.intermediate_device()
        feature1 = F.layer_norm(seq.float(), seq.shape[-1:]).to(inter_dev)

        ref = ref_vae.encode(prepared).to(inter_dev)
        positive = [[feature1, {"reference_latents": [ref]}]]
        negative = [[torch.zeros_like(feature1), {"reference_latents": [torch.zeros_like(ref)]}]]

        latent_seq = torch.zeros([1, 8192, 16], device=inter_dev)
        camera = torch.zeros([1, 1, 5], device=inter_dev)
        empty_nested = comfy.nested_tensor.NestedTensor((latent_seq, camera))
        noise = comfy.sample.prepare_noise(empty_nested, int(seed))
        samples = comfy.sample.sample(
            patcher,
            noise=noise,
            steps=max(1, int(steps)),
            cfg=float(cfg),
            sampler_name=resolved_sampler,
            scheduler=resolved_scheduler,
            positive=positive,
            negative=negative,
            latent_image=empty_nested,
            denoise=1.0,
            seed=int(seed),
        )

        latent = samples.unbind()[0] if getattr(samples, "is_nested", False) else samples
        decoder = splat_vae.first_stage_model
        gpp = int(decoder.gaussians_per_point)
        n_gauss = max(32768, min(1048576, int(num_gaussians)))
        if n_gauss % gpp != 0:
            n_gauss = round(n_gauss / gpp) * gpp
        dtype_size = comfy.model_management.dtype_size(splat_vae.vae_dtype)
        mem_req = (latent.shape[1] * 4 + (n_gauss // gpp) * 10) * int(decoder.gs.model_channels) * dtype_size
        comfy.model_management.load_models_gpu([splat_vae.patcher], memory_required=mem_req)
        latent_dec = latent.to(device=splat_vae.device, dtype=splat_vae.vae_dtype)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        gaussians = decoder.decode(latent_dec, num_gaussians=n_gauss, generator=gen)
        positions, scales, rotations, opacities, sh = gaussians[0].render_tensors()

        try:
            rendered = decode_x0_to_image(splat_vae, latent, {"gaussians": min(16384, n_gauss), "level": 5, "yaw": 90.0, "pitch": 15.0, "point_size": 3})
            if isinstance(rendered, Image.Image):
                preview_pil = rendered
        except Exception:
            pass

        ply_bytes = mesh_export.gaussian_splat_to_ply_bytes(positions, scales, rotations, opacities, sh)
        info = {
            "tool": "triposplat",
            "model": os.path.basename(resolved_model),
            "sampler_name": resolved_sampler,
            "scheduler": resolved_scheduler,
            "gaussians": int(positions.shape[0]),
            "sh_bands": int(sh.shape[1]),
        }
        ply_path = mesh_export.save_3d_artifact(ply_bytes, "ply", "triposplat", outdir)
        return ply_path, ply_bytes, preview_pil, info
    finally:
        dynamic_vram.after_stage()


# ---------------------------------------------------------------------------
# Stable Video 3D (Multi-view 360 Orbit MP4)
# ---------------------------------------------------------------------------
@torch.no_grad()
@vision_tools.guard_active_tool
def run_sv3d(
    image,
    *,
    model_path: str | None = None,
    width: int = 576,
    height: int = 576,
    video_frames: int = 21,
    elevation: float = 0.0,
    min_cfg: float = 1.0,
    fps: float = 7.0,
    steps: int = 20,
    cfg: float = 2.5,
    sampler_name: str = "euler",
    scheduler: str = "karras",
    seed: int = 42,
    outdir: str | None = None,
) -> tuple[str, bytes, Image.Image, dict[str, Any]]:
    import comfy.model_management
    import comfy.sample
    import comfy.sd
    import comfy.utils
    from modules_forge import dynamic_vram, media, mesh_export, vae_nan, vision_tools

    mesh_export.resolve_3d_outdir(outdir, create=False)
    resolved_model = resolve_3d_model("sv3d", model_path)
    resolved_sampler = resolve_comfy_sampler(sampler_name)
    resolved_scheduler = resolve_comfy_scheduler(scheduler, default="karras")

    def _loader(p: str) -> dict[str, Any]:
        vae_nan.sync_disable_mmap()
        patcher, _, vae, cv = comfy.sd.load_checkpoint_guess_config(p, output_vae=True, output_clip=False, output_clipvision=True)
        return {"model": patcher, "vae": vae, "clip_vision": cv}

    bundle = vision_tools.get_cached_tool_model("sv3d", resolved_model, _loader)
    patcher, vae, cv = bundle["model"], bundle["vae"], bundle["clip_vision"]

    try:
        img_t = vision_tools.coerce_image_tensor(image)
        w = max(64, (int(width) // 8) * 8)
        h = max(64, (int(height) // 8) * 8)
        n_frames = max(2, int(video_frames))

        pooled = cv.encode_image(img_t).image_embeds.unsqueeze(0)
        pixels = comfy.utils.common_upscale(img_t.movedim(-1, 1), w, h, "bilinear", "center").movedim(1, -1)
        t = vae.encode(pixels[:, :, :, :3])

        az_inc = 360.0 / float(max(n_frames, 2) - 1)
        elevations = [float(elevation)] * n_frames
        azimuths = [i * az_inc for i in range(n_frames)]

        positive = [[pooled, {"concat_latent_image": t, "elevation": elevations, "azimuth": azimuths}]]
        negative = [[torch.zeros_like(pooled), {"concat_latent_image": torch.zeros_like(t), "elevation": elevations, "azimuth": azimuths}]]

        sampled_patcher = patcher
        if float(min_cfg) < float(cfg):
            min_cfg_val = float(min_cfg)

            def _triangle_cfg(args):
                cond, uncond, cond_scale = args["cond"], args["uncond"], args["cond_scale"]
                vals = torch.linspace(0, 1, cond.shape[0], device=cond.device)
                vals = 2.0 * (vals - torch.floor(vals + 0.5)).abs()
                scale = (vals * (cond_scale - min_cfg_val) + min_cfg_val).reshape((cond.shape[0], 1, 1, 1))
                return uncond + scale * (cond - uncond)

            sampled_patcher = patcher.clone()
            sampled_patcher.set_model_sampler_cfg_function(_triangle_cfg)

        empty = torch.zeros([n_frames, 4, h // 8, w // 8], device=comfy.model_management.intermediate_device())
        noise = comfy.sample.prepare_noise(empty, int(seed))
        samples = comfy.sample.sample(
            sampled_patcher,
            noise=noise,
            steps=max(1, int(steps)),
            cfg=float(cfg),
            sampler_name=resolved_sampler,
            scheduler=resolved_scheduler,
            positive=positive,
            negative=negative,
            latent_image=empty,
            denoise=1.0,
            seed=int(seed),
        )
        decoded = vae.decode(samples).detach().cpu().float().clamp(0.0, 1.0)
        uint8_frames = (decoded * 255.0).round().to(torch.uint8).numpy()
        mp4_bytes = media.encode(media.MediaResult(kind="video", frames=uint8_frames, fps=float(fps), container="mp4"))
        mid_idx = max(0, uint8_frames.shape[0] // 2)
        preview_pil = Image.fromarray(uint8_frames[mid_idx, ..., :3], mode="RGB")
        info = {
            "tool": "sv3d",
            "model": os.path.basename(resolved_model),
            "sampler_name": resolved_sampler,
            "scheduler": resolved_scheduler,
            "frames": int(uint8_frames.shape[0]),
            "size": [int(w), int(h)],
            "elevation": float(elevation),
            "fps": float(fps),
        }
        mp4_path = mesh_export.save_3d_artifact(mp4_bytes, "mp4", "sv3d", outdir)
        return mp4_path, mp4_bytes, preview_pil, info
    finally:
        dynamic_vram.after_stage()
