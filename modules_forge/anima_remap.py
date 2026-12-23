"""Native Anima cross-generation block remapping (28 / 40 / 52+ blocks).

Ported and adapted from ComfyUI-Anima-Remap (MIT License) for native reForge
integration across LoRA loading, Anima ControlNet-LLLite, and Checkpoint Merger.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from typing import Any

import torch

logger = logging.getLogger(__name__)

AUTO_MANIFEST_LABEL = "Auto (Recommended)"
MISMATCH_ERROR = "Error (Recommended)"
MISMATCH_WARN = "Warn and apply as-is"
MISMATCH_POLICIES = (MISMATCH_ERROR, MISMATCH_WARN)

KNOWN_BLOCK_COUNTS = (28, 40, 52)
REMAP_CACHE_SUFFIX = "_animaremap"
REMAP_CACHE_HASH_LEN = 6

_MANIFEST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "anima_manifests")
_MANIFEST_CACHE: dict[str, dict | None] = {}

BLOCK_PATTERNS = (
    re.compile(r"(\.blocks\.)(\d+)(\.)"),
    re.compile(r"(^blocks\.)(\d+)(\.)"),
    re.compile(r"(_blocks_)(\d+)(_)"),
)

# Submodules inside Anima checkpoints/LoRAs that have their own `.blocks.N.`
# hierarchy unrelated to the main DiT transformer stack (28 / 40 / 52 blocks).
_EXCLUDED_BLOCK_SUBSTRINGS = (
    "llm_adapter",
    "anima_v2_connector",
    "semantic_resampler",
    "semantic_attentions",
)

LLLITE_BLOCK_PATTERN = re.compile(r"^(lllite_dit_blocks_)(\d+)(_.*)$")
_REMAP_CACHE_PATTERN = re.compile(r"_animaremap\d+(_ext)?(_[0-9a-f]{6})?$")


class AnimaBlockMismatchError(RuntimeError):
    """Raised when an Anima LoRA, LLLite, or merge delta targets incompatible block counts."""


# ---------------------------------------------------------------------------
# Block key inspection & Anima detection
# ---------------------------------------------------------------------------

def is_excluded_block_key(key: str) -> bool:
    return any(part in key for part in _EXCLUDED_BLOCK_SUBSTRINGS)


def find_block_indices(keys) -> set[int]:
    indices: set[int] = set()
    for key in keys:
        if is_excluded_block_key(key):
            continue
        for pat in BLOCK_PATTERNS:
            m = pat.search(key)
            if m:
                indices.add(int(m.group(2)))
                break
    return indices


def split_block_key(key: str):
    """Split a main transformer block key into (prefix, block_idx, suffix, sep)."""
    if is_excluded_block_key(key):
        return None
    for pat in BLOCK_PATTERNS:
        m = pat.search(key)
        if m:
            prefix = key[: m.start()] + m.group(1)
            return prefix, int(m.group(2)), key[m.end():], m.group(3)
    return None


def remap_key(key: str, base_to_target: dict[int, int]):
    """Rewrite the main block index in `key` using `base_to_target`.

    Returns:
        (new_key, base_idx)  remapped
        (None, base_idx)     main block key absent from mapping (caller drops)
        (key, None)          non-main-block key (untouched)
    """
    if is_excluded_block_key(key):
        return key, None
    for pat in BLOCK_PATTERNS:
        m = pat.search(key)
        if m:
            base_idx = int(m.group(2))
            if base_idx not in base_to_target:
                return None, base_idx
            target_idx = base_to_target[base_idx]
            new_key = key[: m.start()] + m.group(1) + str(target_idx) + m.group(3) + key[m.end():]
            return new_key, base_idx
    return key, None


def remap_key_to_target(key: str, target_idx: int) -> str | None:
    if is_excluded_block_key(key):
        return None
    for pat in BLOCK_PATTERNS:
        m = pat.search(key)
        if m:
            return key[: m.start()] + m.group(1) + str(target_idx) + m.group(3) + key[m.end():]
    return None


def is_anima_model(model_patcher) -> bool:
    """True only when `model_patcher` wraps an Anima diffusion model."""
    if model_patcher is None:
        return False
    model = getattr(model_patcher, "model", None)
    diffusion_model = getattr(model, "diffusion_model", None)
    if diffusion_model is None:
        return False
    try:
        from comfy.ldm.anima.model import Anima as ComfyAnima
        if isinstance(diffusion_model, ComfyAnima):
            return True
    except Exception:
        pass
    cls_name = type(diffusion_model).__name__
    if cls_name == "Anima":
        return True
    model_cls_name = type(model).__name__
    if model_cls_name == "Anima":
        return True
    return False


def is_anima_state_dict(sd: dict[str, Any] | None) -> bool:
    """Detect whether a raw checkpoint state dict belongs to the Anima DiT family."""
    if not sd:
        return False
    keys = sd.keys()
    has_marker = any(
        "llm_adapter" in k or "adaln_modulation_cross_attn" in k or "anima_v2_connector" in k
        for k in keys
    )
    if not has_marker:
        return False
    return bool(find_block_indices(keys))


def get_model_block_count(model_patcher) -> int | None:
    """Return the main transformer block count of an Anima ModelPatcher."""
    if model_patcher is None:
        return None
    try:
        blocks = getattr(getattr(getattr(model_patcher, "model", None), "diffusion_model", None), "blocks", None)
        if blocks is not None and len(blocks) > 0:
            return int(len(blocks))
    except Exception:
        pass
    for getter in (
        lambda: model_patcher.model_state_dict(),
        lambda: model_patcher.model.diffusion_model.state_dict(),
        lambda: model_patcher.model.state_dict(),
    ):
        try:
            sd = getter()
            if sd:
                indices = find_block_indices(sd.keys())
                if indices:
                    return max(indices) + 1
        except Exception:
            continue
    return None


def get_state_dict_block_count(keys) -> int | None:
    indices = find_block_indices(keys)
    return (max(indices) + 1) if indices else None


def get_lora_block_count(lora_sd_keys) -> int | None:
    return get_state_dict_block_count(lora_sd_keys)


def peek_lora_block_count(path: str | None) -> int | None:
    if not path or not path.lower().endswith(".safetensors") or not os.path.isfile(path):
        return None
    try:
        from safetensors import safe_open
        with safe_open(path, framework="pt", device="cpu") as f:
            return get_lora_block_count(list(f.keys()))
    except Exception as exc:
        logger.debug("Anima remap header peek failed for %s: %s", path, exc)
        return None


# ---------------------------------------------------------------------------
# Manifest loading & mapping tables
# ---------------------------------------------------------------------------

def list_available_manifests(manifest_dir: str | None = None) -> list[str]:
    root = manifest_dir or _MANIFEST_DIR
    if not os.path.isdir(root):
        return []
    return sorted(f for f in os.listdir(root) if f.endswith(".json"))


def list_manifest_choices(manifest_dir: str | None = None) -> list[str]:
    manifests = list_available_manifests(manifest_dir)
    return [AUTO_MANIFEST_LABEL, *manifests] if manifests else [AUTO_MANIFEST_LABEL]


def load_manifest(filename: str, manifest_dir: str | None = None) -> dict | None:
    root = manifest_dir or _MANIFEST_DIR
    cache_key = os.path.join(root, filename)
    if cache_key in _MANIFEST_CACHE:
        return _MANIFEST_CACHE[cache_key]
    if not os.path.isfile(cache_key):
        logger.warning("Anima remap manifest not found: %s", cache_key)
        _MANIFEST_CACHE[cache_key] = None
        return None
    with open(cache_key, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    _MANIFEST_CACHE[cache_key] = manifest
    return manifest


def _manifests_by_block_counts(manifest_dir: str | None = None) -> dict[tuple[int, int], str]:
    index: dict[tuple[int, int], str] = {}
    for filename in list_available_manifests(manifest_dir):
        data = load_manifest(filename, manifest_dir)
        if not isinstance(data, dict):
            continue
        old_c = data.get("old_block_count")
        new_c = data.get("new_block_count")
        if isinstance(old_c, int) and isinstance(new_c, int):
            index[(old_c, new_c)] = filename
    return index


def resolve_manifest_filename(
    manifest_choice: str | None,
    source_block_count: int | None,
    target_block_count: int | None,
    manifest_dir: str | None = None,
) -> str | None:
    if manifest_choice and manifest_choice != AUTO_MANIFEST_LABEL:
        return manifest_choice
    if source_block_count is None or target_block_count is None:
        return None
    return _manifests_by_block_counts(manifest_dir).get((source_block_count, target_block_count))


def resolve_manifest(
    manifest_choice: str | None,
    source_block_count: int | None,
    target_block_count: int | None,
    manifest_dir: str | None = None,
) -> dict | None:
    filename = resolve_manifest_filename(manifest_choice, source_block_count, target_block_count, manifest_dir)
    if not filename:
        if source_block_count is not None and target_block_count is not None:
            logger.warning(
                "Anima remap: no manifest covers %s->%s blocks (available: %s)",
                source_block_count,
                target_block_count,
                sorted(_manifests_by_block_counts(manifest_dir).keys()),
            )
        return None
    return load_manifest(filename, manifest_dir)


def build_base_to_target(manifest: dict | None) -> dict[int, int]:
    if not manifest:
        return {}
    old_count = int(manifest["old_block_count"])
    new_count = int(manifest["new_block_count"])
    inserted = set(int(i) for i in manifest["insertion_positions"])
    old_target_indices = [i for i in range(new_count) if i not in inserted]
    if len(old_target_indices) != old_count:
        logger.warning(
            "Anima remap manifest inconsistency: expected %d non-inserted blocks, found %d",
            old_count,
            len(old_target_indices),
        )
    return {base_idx: target_idx for base_idx, target_idx in enumerate(old_target_indices)}


def build_source_to_inserted_targets(manifest: dict | None) -> dict[int, list[int]]:
    if not manifest:
        return {}
    result: dict[int, list[int]] = {}
    for target_idx_str, base_idx in (manifest.get("inserted_to_source") or {}).items():
        result.setdefault(int(base_idx), []).append(int(target_idx_str))
    return result


def build_insertion_neighbors(manifest: dict | None) -> dict[int, tuple[int | None, int | None]]:
    """Map each inserted target index to (prev_base_idx, next_base_idx)."""
    if not manifest:
        return {}
    new_count = int(manifest["new_block_count"])
    inserted = set(int(i) for i in manifest["insertion_positions"])
    old_target_indices = sorted(i for i in range(new_count) if i not in inserted)
    target_to_base = {t: b for b, t in enumerate(old_target_indices)}
    neighbors: dict[int, tuple[int | None, int | None]] = {}
    for t_idx in sorted(inserted):
        prev_target = max((t for t in old_target_indices if t < t_idx), default=None)
        next_target = min((t for t in old_target_indices if t > t_idx), default=None)
        neighbors[t_idx] = (
            target_to_base.get(prev_target) if prev_target is not None else None,
            target_to_base.get(next_target) if next_target is not None else None,
        )
    return neighbors


# ---------------------------------------------------------------------------
# FP8-safe arithmetic & disk cache helpers
# ---------------------------------------------------------------------------

def is_float8(t: Any) -> bool:
    try:
        return bool(t.is_floating_point() and t.element_size() == 1)
    except Exception:
        return False


def computable(t):
    return t.float() if is_float8(t) else t


def is_remap_cache_filename(stem: str) -> bool:
    return bool(_REMAP_CACHE_PATTERN.search(stem or ""))


def compute_remap_settings_hash(
    manifest_filename: str | None,
    target_block_count: int,
    extend_to_new_layers: bool,
    extend_strength: float,
    blend_ratio: float = 1.0,
) -> str:
    extended_blend = bool(extend_to_new_layers and abs(float(blend_ratio) - 1.0) > 1e-6)
    payload: dict[str, Any] = {
        "manifest": manifest_filename or "",
        "target": int(target_block_count),
        "extend": bool(extend_to_new_layers),
    }
    if extend_to_new_layers:
        payload["extend_strength"] = round(float(extend_strength), 6)
        if extended_blend:
            payload["blend_ratio"] = round(float(blend_ratio), 6)
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:REMAP_CACHE_HASH_LEN]


def remap_cache_path(
    original_path: str,
    target_block_count: int,
    settings_hash: str,
    *,
    extended_blend: bool = False,
) -> str:
    base, ext = os.path.splitext(original_path)
    mid = "_ext_" if extended_blend else "_"
    return f"{base}{REMAP_CACHE_SUFFIX}{target_block_count}{mid}{settings_hash}{ext or '.safetensors'}"


def save_remapped_lora(path: str, tensors: dict[str, torch.Tensor]) -> None:
    from safetensors.torch import save_file as st_save_file

    safe_tensors = {k: v.clone().contiguous() for k, v in tensors.items()}
    st_save_file(safe_tensors, path)


# ---------------------------------------------------------------------------
# Options reading & LoRA cache key
# ---------------------------------------------------------------------------

def _read_opt(name: str, default: Any, overrides: dict[str, Any] | None = None) -> Any:
    if overrides and name in overrides and overrides[name] is not None:
        return overrides[name]
    try:
        from modules import shared
        opts = getattr(shared, "opts", None)
        if opts is not None:
            return getattr(opts, name, default)
    except Exception:
        pass
    return default


def lora_remap_config(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "auto_remap": bool(_read_opt("anima_lora_auto_remap", True, overrides)),
        "manifest": str(_read_opt("anima_remap_manifest", AUTO_MANIFEST_LABEL, overrides) or AUTO_MANIFEST_LABEL),
        "extend_to_new_layers": bool(_read_opt("anima_lora_extend_to_new_layers", False, overrides)),
        "extend_strength": float(_read_opt("anima_lora_extend_strength", 0.5, overrides)),
        "blend_ratio": float(_read_opt("anima_lora_extend_blend_ratio", 1.0, overrides)),
        "save_remapped": bool(_read_opt("anima_lora_save_remapped", False, overrides)),
        "mismatch_policy": str(_read_opt("anima_lora_mismatch_policy", MISMATCH_ERROR, overrides) or MISMATCH_ERROR),
    }


def lora_remap_cache_key(model_patcher, overrides: dict[str, Any] | None = None) -> str | None:
    """Return a stable signature for `networks.load_networks` caching, or None for non-Anima models."""
    if not is_anima_model(model_patcher):
        return None
    cfg = lora_remap_config(overrides)
    blocks = get_model_block_count(model_patcher)
    payload = {
        "blocks": blocks,
        "auto": cfg["auto_remap"],
        "manifest": cfg["manifest"],
        "ext": cfg["extend_to_new_layers"],
        "str": round(cfg["extend_strength"], 6) if cfg["extend_to_new_layers"] else 0.0,
        "blend": round(cfg["blend_ratio"], 6) if cfg["extend_to_new_layers"] else 1.0,
        "mismatch": cfg["mismatch_policy"],
    }
    return "anima_remap:" + json.dumps(payload, sort_keys=True, separators=(",", ":"))


# ---------------------------------------------------------------------------
# LoRA remapping (28 -> 40, 40 -> 52, 28 -> 52 + front/back blend extension)
# ---------------------------------------------------------------------------

def group_by_base_index(state_dict: dict[str, Any]) -> dict[int, dict[str, tuple[str, str, Any]]]:
    groups: dict[int, dict[str, tuple[str, str, Any]]] = {}
    for k, v in state_dict.items():
        parsed = split_block_key(k)
        if parsed is None:
            continue
        prefix, base_idx, suffix, sep = parsed
        groups.setdefault(base_idx, {})[suffix] = (prefix, sep, v)
    return groups


def build_blended_extension(
    groups: dict[int, dict[str, tuple[str, str, Any]]],
    neighbors: dict[int, tuple[int | None, int | None]],
    blend_ratio: float,
) -> dict[str, Any]:
    """Build newly-inserted block tensors by blending preceding/following base neighbors."""
    extended: dict[str, Any] = {}
    ratio = float(blend_ratio)
    for t_idx, (prev_base, next_base) in neighbors.items():
        prev_group = groups.get(prev_base, {}) if prev_base is not None else {}
        next_group = groups.get(next_base, {}) if next_base is not None else {}
        for suffix in set(prev_group) | set(next_group):
            prev_entry = prev_group.get(suffix)
            next_entry = next_group.get(suffix)
            if prev_entry and next_entry:
                prefix, sep, v_prev = prev_entry
                _, _, v_next = next_entry
                if hasattr(v_prev, "shape") and hasattr(v_next, "shape") and v_prev.shape != v_next.shape:
                    blended = v_prev if ratio >= 0.5 else v_next
                elif abs(ratio - 1.0) <= 1e-6:
                    blended = v_prev
                elif abs(ratio) <= 1e-6:
                    blended = v_next
                else:
                    blended = computable(v_prev) * ratio + computable(v_next) * (1.0 - ratio)
            elif prev_entry:
                prefix, sep, v_prev = prev_entry
                blended = v_prev
            elif next_entry:
                prefix, sep, v_next = next_entry
                blended = v_next
            else:
                continue
            extended[f"{prefix}{t_idx}{sep}{suffix}"] = blended
    return extended


def remap_lora_state_dict(
    lora_sd: dict[str, Any],
    model_patcher,
    *,
    filename: str | None = None,
    auto_remap: bool | None = None,
    manifest: str | None = None,
    extend_to_new_layers: bool | None = None,
    extend_strength: float | None = None,
    blend_ratio: float | None = None,
    save_remapped: bool | None = None,
    mismatch_policy: str | None = None,
    manifest_dir: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Remap an Anima LoRA state dict to match `model_patcher`'s block count.

    Never mutates `lora_sd` in place. Returns `(effective_lora_sd, info)`.
    """
    if not lora_sd or not is_anima_model(model_patcher):
        return lora_sd, {"action": "not_anima"}

    cfg = lora_remap_config({
        "anima_lora_auto_remap": auto_remap,
        "anima_remap_manifest": manifest,
        "anima_lora_extend_to_new_layers": extend_to_new_layers,
        "anima_lora_extend_strength": extend_strength,
        "anima_lora_extend_blend_ratio": blend_ratio,
        "anima_lora_save_remapped": save_remapped,
        "anima_lora_mismatch_policy": mismatch_policy,
    })
    label = os.path.basename(filename) if filename else "<lora>"
    model_blocks = get_model_block_count(model_patcher)
    lora_blocks = get_lora_block_count(lora_sd.keys())

    if model_blocks is None or lora_blocks is None:
        return lora_sd, {"action": "as_is", "lora_blocks": lora_blocks, "model_blocks": model_blocks}

    if lora_blocks > model_blocks:
        msg = (
            f"Anima LoRA '{label}' references {lora_blocks} blocks but the loaded Anima model "
            f"has only {model_blocks} blocks. Remapping down onto a smaller Anima generation is not supported."
        )
        if cfg["mismatch_policy"] == MISMATCH_ERROR:
            raise AnimaBlockMismatchError(msg)
        logger.warning("%s Applying as-is due to mismatch policy.", msg)
        return lora_sd, {"action": "mismatch_warn", "lora_blocks": lora_blocks, "model_blocks": model_blocks}

    if not cfg["auto_remap"] or lora_blocks == model_blocks:
        return lora_sd, {"action": "as_is", "lora_blocks": lora_blocks, "model_blocks": model_blocks}

    manifest_used = resolve_manifest_filename(cfg["manifest"], lora_blocks, model_blocks, manifest_dir)
    manifest_data = resolve_manifest(cfg["manifest"], lora_blocks, model_blocks, manifest_dir)
    base_to_target = build_base_to_target(manifest_data) if manifest_data else {}
    if not base_to_target:
        logger.warning(
            "Anima LoRA '%s': no manifest covers %d->%d blocks; applying as-is.",
            label,
            lora_blocks,
            model_blocks,
        )
        return lora_sd, {"action": "no_manifest", "lora_blocks": lora_blocks, "model_blocks": model_blocks}

    extended_blend = bool(cfg["extend_to_new_layers"] and abs(cfg["blend_ratio"] - 1.0) > 1e-6)
    settings_hash = compute_remap_settings_hash(
        manifest_used,
        model_blocks,
        cfg["extend_to_new_layers"],
        cfg["extend_strength"],
        blend_ratio=cfg["blend_ratio"],
    )

    if filename:
        cached = remap_cache_path(filename, model_blocks, settings_hash, extended_blend=extended_blend)
        if os.path.isfile(cached):
            import comfy.utils
            cached_sd = comfy.utils.load_torch_file(cached, safe_load=True)
            cached_blocks = get_lora_block_count(cached_sd.keys())
            if cached_blocks is not None and cached_blocks > model_blocks and cfg["mismatch_policy"] == MISMATCH_ERROR:
                raise AnimaBlockMismatchError(
                    f"Cached Anima LoRA '{os.path.basename(cached)}' references {cached_blocks} blocks "
                    f"but the loaded model has only {model_blocks}."
                )
            logger.info("Anima LoRA '%s': using cached remap %s", label, os.path.basename(cached))
            return cached_sd, {
                "action": "cache_hit",
                "lora_blocks": lora_blocks,
                "model_blocks": model_blocks,
                "manifest": manifest_used,
                "cache_path": cached,
            }
        base_f, ext_f = os.path.splitext(filename)
        legacy_mid = "_ext" if extended_blend else ""
        legacy_path = f"{base_f}{REMAP_CACHE_SUFFIX}{model_blocks}{legacy_mid}{ext_f or '.safetensors'}"
        if os.path.isfile(legacy_path):
            logger.warning(
                "Anima LoRA '%s': ignoring legacy unhashed remap cache %s; remapping fresh.",
                label,
                os.path.basename(legacy_path),
            )

    remapped: dict[str, Any] = {}
    dropped = 0
    for k, v in lora_sd.items():
        new_k, _ = remap_key(k, base_to_target)
        if new_k is None:
            dropped += 1
            continue
        remapped[new_k] = v

    extended_count = 0
    if cfg["extend_to_new_layers"]:
        neighbors = build_insertion_neighbors(manifest_data)
        if neighbors:
            groups = group_by_base_index(lora_sd)
            extension = build_blended_extension(groups, neighbors, cfg["blend_ratio"])
            strength = cfg["extend_strength"]
            for k, v in extension.items():
                if k in remapped:
                    continue
                remapped[k] = computable(v) * strength
                extended_count += 1

    final_blocks = get_lora_block_count(remapped.keys())
    if final_blocks is not None and final_blocks > model_blocks and cfg["mismatch_policy"] == MISMATCH_ERROR:
        raise AnimaBlockMismatchError(
            f"Remapped Anima LoRA '{label}' via {manifest_used} references {final_blocks} blocks "
            f"but the loaded model has only {model_blocks}."
        )

    saved_path = None
    if cfg["save_remapped"] and filename:
        target_path = remap_cache_path(filename, model_blocks, settings_hash, extended_blend=extended_blend)
        if not os.path.exists(target_path):
            try:
                save_remapped_lora(target_path, remapped)
                saved_path = target_path
                logger.info("Anima LoRA '%s': saved remapped copy to %s", label, os.path.basename(target_path))
            except Exception as exc:
                logger.warning("Anima LoRA '%s': failed to save remapped copy: %s", label, exc)

    ext_note = (
        f", +{extended_count} extended (strength={cfg['extend_strength']}, blend={cfg['blend_ratio']})"
        if extended_count
        else ""
    )
    print(
        f"Anima LoRA remap ({label}): {lora_blocks}->{model_blocks} blocks via {manifest_used} "
        f"({len(remapped)} keys, {dropped} dropped{ext_note})"
    )
    return remapped, {
        "action": "remapped",
        "lora_blocks": lora_blocks,
        "model_blocks": model_blocks,
        "manifest": manifest_used,
        "kept": len(remapped),
        "dropped": dropped,
        "extended": extended_count,
        "saved_path": saved_path,
    }


# ---------------------------------------------------------------------------
# Anima ControlNet-LLLite zero-copy block routing (28 <-> 40 <-> 52)
# ---------------------------------------------------------------------------

def find_lllite_block_indices(keys) -> set[int]:
    out: set[int] = set()
    for k in keys:
        m = LLLITE_BLOCK_PATTERN.match(k)
        if m:
            out.add(int(m.group(2)))
    return out


def get_lllite_block_count(keys) -> int | None:
    """Bucket LLLite module/key names to the smallest known Anima generation that fits."""
    indices = find_lllite_block_indices(keys)
    if not indices:
        return None
    highest = max(indices) + 1
    for count in KNOWN_BLOCK_COUNTS:
        if highest <= count:
            return count
    return highest


def build_lllite_block_map(
    manifest_choice: str | None,
    source_count: int | None,
    target_count: int | None,
    manifest_dir: str | None = None,
) -> tuple[dict[int, int] | None, str | None]:
    if source_count is None or target_count is None or source_count == target_count:
        return None, None
    small, large = min(source_count, target_count), max(source_count, target_count)
    manifest = resolve_manifest(manifest_choice, small, large, manifest_dir)
    if manifest is None:
        return None, None
    manifest_name = resolve_manifest_filename(manifest_choice, small, large, manifest_dir)
    base_to_target = build_base_to_target(manifest)
    if source_count < target_count:
        return dict(base_to_target), manifest_name
    return {t: b for b, t in base_to_target.items()}, manifest_name


def build_lllite_extension_sources(
    manifest_choice: str | None,
    source_count: int | None,
    target_count: int | None,
    manifest_dir: str | None = None,
) -> dict[int, int] | None:
    """Map {inserted_host_block: source_checkpoint_block} when expanding LLLite upward."""
    if source_count is None or target_count is None or source_count >= target_count:
        return None
    manifest = resolve_manifest(manifest_choice, source_count, target_count, manifest_dir)
    if manifest is None:
        return None
    out: dict[int, int] = {}
    for inserted, (prev_base, next_base) in build_insertion_neighbors(manifest).items():
        base = prev_base if prev_base is not None else next_base
        if base is not None:
            out[inserted] = base
    return out


def build_lllite_routing(
    model_patcher,
    lllite_patcher,
    *,
    auto_remap: bool | None = None,
    manifest: str | None = None,
    extend_to_new_layers: bool | None = None,
    extend_strength: float | None = None,
    manifest_dir: str | None = None,
) -> tuple[dict[int, tuple[int, float]] | None, dict[str, Any]]:
    """Return `{host_block_index: (checkpoint_block_index, strength_scale)}` or None if no remap needed."""
    host_blocks = get_model_block_count(model_patcher)
    lllite_model = getattr(lllite_patcher, "model", lllite_patcher)
    module_names = getattr(lllite_model, "module_names", None) or ()
    source_blocks = get_lllite_block_count(module_names)

    use_auto = bool(_read_opt("anima_lllite_auto_remap", True, {"anima_lllite_auto_remap": auto_remap}))
    manifest_choice = str(_read_opt("anima_remap_manifest", AUTO_MANIFEST_LABEL, {"anima_remap_manifest": manifest}) or AUTO_MANIFEST_LABEL)
    do_extend = bool(_read_opt("anima_lllite_extend_to_new_layers", False, {"anima_lllite_extend_to_new_layers": extend_to_new_layers}))
    ext_strength = float(_read_opt("anima_lllite_extend_strength", 0.5, {"anima_lllite_extend_strength": extend_strength}))

    if source_blocks is None or host_blocks is None or source_blocks == host_blocks:
        return None, {"action": "as_is", "source_blocks": source_blocks, "host_blocks": host_blocks}

    if not use_auto:
        logger.warning(
            "Anima ControlNet-LLLite: auto-remap is OFF but weights are %d-block and model is %d-block; applying as-is.",
            source_blocks,
            host_blocks,
        )
        return None, {"action": "disabled", "source_blocks": source_blocks, "host_blocks": host_blocks}

    block_map, manifest_name = build_lllite_block_map(manifest_choice, source_blocks, host_blocks, manifest_dir)
    if not block_map:
        raise AnimaBlockMismatchError(
            f"Anima ControlNet-LLLite: no manifest covers {source_blocks}->{host_blocks} blocks."
        )

    routing: dict[int, tuple[int, float]] = {
        host_idx: (src_idx, 1.0) for src_idx, host_idx in block_map.items()
    }
    extended_count = 0
    if do_extend and source_blocks < host_blocks:
        ext_sources = build_lllite_extension_sources(manifest_choice, source_blocks, host_blocks, manifest_dir) or {}
        for inserted_host_idx, src_idx in ext_sources.items():
            if inserted_host_idx not in routing:
                routing[inserted_host_idx] = (src_idx, ext_strength)
                extended_count += 1

    ext_note = f", +{extended_count} extended @ {ext_strength}" if extended_count else ""
    print(
        f"Anima ControlNet-LLLite remap: {source_blocks}->{host_blocks} blocks via {manifest_name} "
        f"({len(block_map)} mapped{ext_note})"
    )
    return routing, {
        "action": "remapped",
        "source_blocks": source_blocks,
        "host_blocks": host_blocks,
        "manifest": manifest_name,
        "mapped": len(block_map),
        "extended": extended_count,
    }


# ---------------------------------------------------------------------------
# Anima Checkpoint Merger support (28 <-> 40 <-> 52, Weighted sum & Add diff)
# ---------------------------------------------------------------------------

def _cast_merged(tensor: torch.Tensor, target_dtype: torch.dtype, save_as_half: bool) -> torch.Tensor:
    if save_as_half and tensor.is_floating_point():
        out = tensor.to(torch.float16)
    elif is_float8(torch.empty((), dtype=target_dtype)):
        out = tensor.to(torch.bfloat16)
    else:
        out = tensor.to(target_dtype)
    return out.contiguous()


def _dedup_shared_storage(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Ensure safetensors.save_file never hits shared-storage or non-contiguous errors."""
    seen_ptrs: set[int] = set()
    for k, v in list(state_dict.items()):
        if not torch.is_tensor(v):
            continue
        if not v.is_contiguous():
            v = v.contiguous()
            state_dict[k] = v
        ptr = v.data_ptr()
        if ptr in seen_ptrs:
            v = v.clone().contiguous()
            state_dict[k] = v
            ptr = v.data_ptr()
        seen_ptrs.add(ptr)
    return state_dict


def merge_anima_state_dicts(
    theta_0: dict[str, torch.Tensor],
    theta_1: dict[str, torch.Tensor] | None,
    theta_2: dict[str, torch.Tensor] | None,
    *,
    interp_method: str,
    multiplier: float,
    save_as_half: bool = False,
    skip_keys: set[str] | frozenset[str] = frozenset(),
    auto_remap: bool = True,
    manifest: str = AUTO_MANIFEST_LABEL,
    extend_ratio: float = 0.0,
    blend_ratio: float = 1.0,
    manifest_dir: str | None = None,
    progress_cb=None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Merge Anima DiT state dicts, automatically remapping blocks across 28/40/52 generations.

    Follows A1111 Checkpoint Merger semantics:
      - No interpolation: keep A (with optional float16 conversion)
      - Weighted sum:     A * (1 - M) + B * M  (output always takes the larger generation)
      - Add difference:   A + (B - C) * M      (B and C must share generation; remapped onto A if A is larger)
    """
    if interp_method == "No interpolation" or theta_1 is None:
        out = {}
        for k, v in theta_0.items():
            out[k] = _cast_merged(v, v.dtype, save_as_half) if torch.is_tensor(v) else v
            if progress_cb:
                progress_cb()
        return _dedup_shared_storage(out), {"action": "no_interpolation", "blocks": get_state_dict_block_count(theta_0.keys())}

    blocks_a = get_state_dict_block_count(theta_0.keys())
    blocks_b = get_state_dict_block_count(theta_1.keys())

    if interp_method == "Weighted sum":
        if not auto_remap or blocks_a is None or blocks_b is None or blocks_a == blocks_b:
            out: dict[str, torch.Tensor] = {}
            for k, a in theta_0.items():
                if k in skip_keys or k not in theta_1 or not torch.is_tensor(a) or not torch.is_tensor(theta_1[k]) or a.shape != theta_1[k].shape:
                    out[k] = _cast_merged(a, a.dtype, save_as_half) if torch.is_tensor(a) else a
                else:
                    merged = computable(a) * (1.0 - multiplier) + computable(theta_1[k]) * multiplier
                    out[k] = _cast_merged(merged, a.dtype, save_as_half)
                if progress_cb:
                    progress_cb()
            return _dedup_shared_storage(out), {
                "action": "direct_merge",
                "blocks_a": blocks_a,
                "blocks_b": blocks_b,
                "output_blocks": blocks_a,
            }

        smaller, larger = min(blocks_a, blocks_b), max(blocks_a, blocks_b)
        manifest_name = resolve_manifest_filename(manifest, smaller, larger, manifest_dir)
        manifest_data = resolve_manifest(manifest, smaller, larger, manifest_dir)
        base_to_target = build_base_to_target(manifest_data) if manifest_data else {}
        if not base_to_target:
            raise AnimaBlockMismatchError(
                f"No Anima expand manifest covers merging {smaller}-block and {larger}-block checkpoints."
            )

        if blocks_a == larger:
            large_sd, small_sd = theta_0, theta_1
            w_large, w_small = 1.0 - multiplier, multiplier
        else:
            large_sd, small_sd = theta_1, theta_0
            w_large, w_small = multiplier, 1.0 - multiplier

        remapped_small: dict[str, torch.Tensor] = {}
        for k, v in small_sd.items():
            new_k, _ = remap_key(k, base_to_target)
            if new_k is not None:
                remapped_small[new_k] = v

        blended_ext: dict[str, torch.Tensor] = {}
        if extend_ratio > 0.0:
            neighbors = build_insertion_neighbors(manifest_data)
            if neighbors:
                blended_ext = build_blended_extension(group_by_base_index(small_sd), neighbors, blend_ratio)

        out = {}
        remapped_merged = 0
        extended_merged = 0
        for k, large_t in large_sd.items():
            if not torch.is_tensor(large_t) or k in skip_keys:
                out[k] = _cast_merged(large_t, large_t.dtype, save_as_half) if torch.is_tensor(large_t) else large_t
            elif k in remapped_small and remapped_small[k].shape == large_t.shape:
                merged = computable(large_t) * w_large + computable(remapped_small[k]) * w_small
                out[k] = _cast_merged(merged, large_t.dtype, save_as_half)
                remapped_merged += 1
            elif extend_ratio > 0.0 and k in blended_ext and blended_ext[k].shape == large_t.shape:
                merged = computable(large_t) * (1.0 - extend_ratio) + computable(blended_ext[k]) * extend_ratio
                out[k] = _cast_merged(merged, large_t.dtype, save_as_half)
                extended_merged += 1
            else:
                out[k] = _cast_merged(large_t, large_t.dtype, save_as_half)
            if progress_cb:
                progress_cb()

        return _dedup_shared_storage(out), {
            "action": "remapped_weighted_sum",
            "blocks_a": blocks_a,
            "blocks_b": blocks_b,
            "output_blocks": larger,
            "manifest": manifest_name,
            "remapped_keys": remapped_merged,
            "extended_keys": extended_merged,
            "extend_ratio": float(extend_ratio),
            "blend_ratio": float(blend_ratio),
        }

    if interp_method == "Add difference":
        if theta_2 is None:
            raise ValueError("Add difference requires tertiary model C.")
        blocks_c = get_state_dict_block_count(theta_2.keys())
        if blocks_b != blocks_c:
            raise AnimaBlockMismatchError(
                f"Add difference requires models B ({blocks_b} blocks) and C ({blocks_c} blocks) "
                f"to share the same Anima block count."
            )
        diff_sd: dict[str, torch.Tensor] = {}
        for k, b in theta_1.items():
            if k in skip_keys or k not in theta_2 or not torch.is_tensor(b) or not torch.is_tensor(theta_2[k]) or b.shape != theta_2[k].shape:
                continue
            diff_sd[k] = computable(b) - computable(theta_2[k])

        if not auto_remap or blocks_a is None or blocks_b is None or blocks_a == blocks_b:
            out = {}
            for k, a in theta_0.items():
                if not torch.is_tensor(a) or k in skip_keys or k not in diff_sd or diff_sd[k].shape != a.shape:
                    out[k] = _cast_merged(a, a.dtype, save_as_half) if torch.is_tensor(a) else a
                else:
                    out[k] = _cast_merged(computable(a) + diff_sd[k] * multiplier, a.dtype, save_as_half)
                if progress_cb:
                    progress_cb()
            return _dedup_shared_storage(out), {
                "action": "direct_add_difference",
                "blocks_a": blocks_a,
                "blocks_b": blocks_b,
                "blocks_c": blocks_c,
                "output_blocks": blocks_a,
            }

        if blocks_b > blocks_a:
            raise AnimaBlockMismatchError(
                f"Cannot apply a {blocks_b}-block difference (B - C) onto a smaller {blocks_a}-block model A."
            )

        manifest_name = resolve_manifest_filename(manifest, blocks_b, blocks_a, manifest_dir)
        manifest_data = resolve_manifest(manifest, blocks_b, blocks_a, manifest_dir)
        base_to_target = build_base_to_target(manifest_data) if manifest_data else {}
        if not base_to_target:
            raise AnimaBlockMismatchError(
                f"No Anima expand manifest covers applying a {blocks_b}-block delta onto a {blocks_a}-block model."
            )

        remapped_diff: dict[str, torch.Tensor] = {}
        for k, v in diff_sd.items():
            new_k, _ = remap_key(k, base_to_target)
            if new_k is not None:
                remapped_diff[new_k] = v

        blended_ext_diff: dict[str, torch.Tensor] = {}
        if extend_ratio > 0.0:
            neighbors = build_insertion_neighbors(manifest_data)
            if neighbors:
                blended_ext_diff = build_blended_extension(group_by_base_index(diff_sd), neighbors, blend_ratio)

        out = {}
        remapped_merged = 0
        extended_merged = 0
        for k, a in theta_0.items():
            if not torch.is_tensor(a) or k in skip_keys:
                out[k] = _cast_merged(a, a.dtype, save_as_half) if torch.is_tensor(a) else a
            elif k in remapped_diff and remapped_diff[k].shape == a.shape:
                out[k] = _cast_merged(computable(a) + remapped_diff[k] * multiplier, a.dtype, save_as_half)
                remapped_merged += 1
            elif extend_ratio > 0.0 and k in blended_ext_diff and blended_ext_diff[k].shape == a.shape:
                out[k] = _cast_merged(computable(a) + blended_ext_diff[k] * (multiplier * extend_ratio), a.dtype, save_as_half)
                extended_merged += 1
            else:
                out[k] = _cast_merged(a, a.dtype, save_as_half)
            if progress_cb:
                progress_cb()

        return _dedup_shared_storage(out), {
            "action": "remapped_add_difference",
            "blocks_a": blocks_a,
            "blocks_b": blocks_b,
            "blocks_c": blocks_c,
            "output_blocks": blocks_a,
            "manifest": manifest_name,
            "remapped_keys": remapped_merged,
            "extended_keys": extended_merged,
            "extend_ratio": float(extend_ratio),
            "blend_ratio": float(blend_ratio),
        }

    raise ValueError(f"Unsupported interpolation method: {interp_method!r}")
