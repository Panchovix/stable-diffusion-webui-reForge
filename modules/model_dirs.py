from __future__ import annotations

import os
from collections.abc import Sequence

from modules import paths_internal

ROLE_FLAGS = {
    "checkpoint": "ckpt_dir",
    "diffusion_model": "diffusion_models_dir",
    "text_encoder": "text_encoders_dir",
    "vae": "vae_dir",
    "lora": "lora_dir",
    "model_patch": "model_patches_dir",
    "geometry_estimation": "geometry_estimation_dir",
    "detection": "detection_dir",
    "background_removal": "background_removal_dir",
}

ROLE_EXTRA_OPTS = {
    "checkpoint": "extra_ckpt_dirs",
    "diffusion_model": "extra_diffusion_models_dirs",
    "text_encoder": "extra_text_encoders_dirs",
    "vae": "extra_vae_dirs",
    "lora": "extra_lora_dirs",
    "model_patch": "extra_model_patches_dirs",
    "clip_vision": "extra_clip_vision_dirs",
    "audio_encoder": "extra_audio_encoders_dirs",
    "upscaler": "extra_latent_upscale_dirs",
    "geometry_estimation": "extra_geometry_estimation_dirs",
    "detection": "extra_detection_dirs",
    "background_removal": "extra_background_removal_dirs",
}


def dedupe_real(paths_list: Sequence[str | None]) -> list[str]:
    """Deduplicate path strings by realpath while preserving declaration order."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in paths_list:
        if not raw:
            continue
        p = str(raw).strip()
        if not p:
            continue
        real = os.path.realpath(p)
        if real not in seen:
            seen.add(real)
            out.append(p)
    return out


def parse_extra_dirs(raw: str | Sequence[str] | None) -> list[str]:
    """Parse newline-separated or sequence extra model directories."""
    if raw is None:
        return []
    entries: list[str] = []
    if isinstance(raw, str):
        chunks = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    elif isinstance(raw, Sequence):
        chunks = [str(item) for item in raw if item is not None]
    else:
        return []

    for line in chunks:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            s = s[1:-1].strip()
        if not s:
            continue
        expanded = os.path.expanduser(os.path.expandvars(s))
        entries.append(os.path.normpath(expanded))
    return dedupe_real(entries)


def normalize_multi_dir_cmd_opts(cmd_opts) -> None:
    """Normalize multi-value CLI directory flags while keeping single-str primary attributes."""
    specs = (
        ("ckpt_dir", None),
        ("vae_dir", None),
        ("lora_dir", os.path.join(paths_internal.models_path, "Lora")),
    )
    primaries = {}
    for attr, default_single in specs:
        raw = getattr(cmd_opts, attr, None)
        if isinstance(raw, (list, tuple)):
            dirs = dedupe_real([str(x) for x in raw if x])
        elif raw:
            dirs = dedupe_real([str(raw)])
        elif default_single:
            dirs = dedupe_real([default_single])
        else:
            dirs = []
        primary = dirs[0] if dirs else None
        setattr(cmd_opts, attr, primary)
        setattr(cmd_opts, f"{attr}s", dirs)
        primaries[attr] = primary
    setattr(cmd_opts, "_multi_dir_primaries", primaries)


def cmd_dir_list(attr: str, default: str | None = None, cmd_opts=None) -> list[str]:
    """Return all configured CLI directories for `attr`, respecting test mocks on the primary attribute."""
    if cmd_opts is None:
        from modules import shared
        cmd_opts = shared.cmd_opts

    val = getattr(cmd_opts, attr, None)
    if isinstance(val, (list, tuple)):
        return dedupe_real([str(x) for x in val if x])

    primaries = getattr(cmd_opts, "_multi_dir_primaries", {})
    if attr in primaries and val != primaries[attr]:
        return dedupe_real([str(val)]) if val else []

    multi = getattr(cmd_opts, f"{attr}s", None)
    if isinstance(multi, (list, tuple)) and multi:
        return dedupe_real([str(x) for x in multi if x])

    if val:
        return dedupe_real([str(val)])
    return dedupe_real([default]) if default else []


def extra_setting_dirs(opt_key: str) -> list[str]:
    """Read and parse extra model directories from `shared.opts`, returning `[]` before init."""
    from modules import shared
    opts = getattr(shared, "opts", None)
    if opts is None:
        return []
    return parse_extra_dirs(getattr(opts, opt_key, ""))


def ckpt_extra_dirs() -> list[str]:
    return dedupe_real([*cmd_dir_list("ckpt_dir"), *extra_setting_dirs("extra_ckpt_dirs")])


def diffusion_models_dirs() -> list[str]:
    return dedupe_real([*cmd_dir_list("diffusion_models_dir"), *extra_setting_dirs("extra_diffusion_models_dirs")])


def text_encoders_dirs() -> list[str]:
    return dedupe_real([*cmd_dir_list("text_encoders_dir"), *extra_setting_dirs("extra_text_encoders_dirs")])


def vae_dirs() -> list[str]:
    return dedupe_real([*cmd_dir_list("vae_dir"), *extra_setting_dirs("extra_vae_dirs")])


def lora_dirs() -> list[str]:
    default_lora = os.path.join(paths_internal.models_path, "Lora")
    return dedupe_real([*cmd_dir_list("lora_dir", default=default_lora), *extra_setting_dirs("extra_lora_dirs")])


def extra_dirs_for_role(role: str) -> list[str]:
    if role == "lora":
        return lora_dirs()
    flag = ROLE_FLAGS.get(role, "")
    opt = ROLE_EXTRA_OPTS.get(role, "")
    return dedupe_real([
        *(cmd_dir_list(flag) if flag else ()),
        *(extra_setting_dirs(opt) if opt else ()),
    ])


def extra_model_roots() -> list[str]:
    """Return unique existing parent directories derived from configured extra model directories."""
    raw_dirs: list[str] = []
    for flag in ROLE_FLAGS.values():
        raw_dirs.extend(cmd_dir_list(flag))
    for opt in ROLE_EXTRA_OPTS.values():
        raw_dirs.extend(extra_setting_dirs(opt))
    raw_dirs.extend(extra_setting_dirs("control_net_models_path"))

    parents: list[str] = []
    for d in raw_dirs:
        norm = os.path.normpath(d)
        parent = os.path.dirname(norm)
        if parent and parent != os.path.dirname(parent) and os.path.isdir(parent):
            parents.append(parent)
    return dedupe_real(parents)


def extension_model_dirs(*subdirs: str, extra_opt: str | None = None, roles: Sequence[str] = ()) -> list[str]:
    """Discover existing model directories for an extension across local models_path, extra_opt, sibling roots, and roles."""
    from modules import shared

    local_base = getattr(shared, "models_path", None) or paths_internal.models_path
    candidates: list[str] = []
    for sub in subdirs:
        candidates.append(os.path.join(local_base, sub))
    if extra_opt:
        candidates.extend(extra_setting_dirs(extra_opt))
    for root in extra_model_roots():
        for sub in subdirs:
            candidates.append(os.path.join(root, sub))
    for role in roles:
        candidates.extend(extra_dirs_for_role(role))
    return [p for p in dedupe_real(candidates) if os.path.isdir(p)]


def matching_root(abspath: str, roots: Sequence[str | None]) -> str | None:
    """Return the deepest candidate root containing `abspath`, safe across sibling prefixes and drives."""
    target = os.path.abspath(abspath)
    candidates = sorted(
        {os.path.abspath(r) for r in roots if r},
        key=len,
        reverse=True,
    )
    for root in candidates:
        try:
            if os.path.commonpath([root, target]) == root:
                return root
        except ValueError:
            continue
    return None


def relpath_from_roots(abspath: str, roots: Sequence[str | None]) -> str | None:
    """Return `abspath` relative to the deepest matching root in `roots`, or `None`."""
    root = matching_root(abspath, roots)
    if root is None:
        return None
    return os.path.relpath(os.path.abspath(abspath), root)
