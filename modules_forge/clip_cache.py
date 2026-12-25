"""Thread-safe CPU-backed LRU cache for comfy.sd.CLIP.encode_from_tokens.

Eliminates redundant text-encoder passes across repeated negative prompts,
ADetailer passes, seed hunting, and cross-prompt reuse while storing cached
conditioning tensors strictly in CPU RAM (0 VRAM).
"""

from __future__ import annotations

import itertools
import math
import os
import threading
import weakref
from collections import OrderedDict

import torch

_MAX_ENTRIES = 64
_MAX_TOTAL_BYTES = 256 * 1024 * 1024
_MAX_ENTRY_BYTES = 64 * 1024 * 1024

_LOCK = threading.Lock()
_CACHE: "OrderedDict[tuple, tuple[object, int]]" = OrderedDict()
_TOTAL_BYTES = 0
_MODEL_UIDS: "weakref.WeakKeyDictionary[object, int]" = weakref.WeakKeyDictionary()
_UID_COUNTER = itertools.count(1)
_STATS = {"hits": 0, "misses": 0}
_INSTALLED = False


class _TensorSnapshot:
    __slots__ = ("tensor", "is_cpu")

    def __init__(self, tensor: torch.Tensor, is_cpu: bool):
        self.tensor = tensor
        self.is_cpu = is_cpu


def _env_enabled() -> bool:
    raw = os.environ.get("REFORGE_CLIP_TOKEN_CACHE")
    if raw is None:
        return True
    return raw.strip().lower() not in ("0", "false", "off", "no")


def _cache_enabled() -> bool:
    if not _env_enabled():
        return False
    try:
        from modules import shared
        opts = getattr(shared, "opts", None)
        if opts is not None and not getattr(opts, "persistent_cond_cache", True):
            return False
    except Exception:
        pass
    return True


def _purge_model_uid(uid: int) -> None:
    global _TOTAL_BYTES
    with _LOCK:
        dead_keys = [k for k in _CACHE if k[0] == uid]
        for k in dead_keys:
            _, nbytes = _CACHE.pop(k)
            _TOTAL_BYTES -= nbytes
        if _TOTAL_BYTES < 0:
            _TOTAL_BYTES = 0


def _get_model_uid(cond_stage_model) -> int | None:
    with _LOCK:
        uid = _MODEL_UIDS.get(cond_stage_model)
        if uid is not None:
            return uid
        try:
            uid = next(_UID_COUNTER)
            _MODEL_UIDS[cond_stage_model] = uid
            weakref.finalize(cond_stage_model, _purge_model_uid, uid)
            return uid
        except TypeError:
            # Non-weakrefable object: refuse to fall back to raw id() to avoid ABA collisions.
            return None


def _freeze_tokens(obj):
    if obj is None:
        return None
    if isinstance(obj, bool):
        return ("B", obj)
    if isinstance(obj, int):
        return ("I", obj)
    if isinstance(obj, float):
        if math.isnan(obj):
            raise TypeError("NaN token weight is not cacheable")
        return ("F", obj)
    if isinstance(obj, (str, bytes)):
        return ("S", obj)
    if isinstance(obj, list):
        return ("L", tuple(_freeze_tokens(x) for x in obj))
    if isinstance(obj, tuple):
        return ("T", tuple(_freeze_tokens(x) for x in obj))
    if isinstance(obj, dict):
        return ("D", tuple(sorted((str(k), _freeze_tokens(v)) for k, v in obj.items())))
    raise TypeError(f"unhashable token element: {type(obj).__name__}")


def _to_cpu_snapshot(obj) -> tuple[object, int]:
    if isinstance(obj, torch.Tensor):
        with torch.inference_mode(False), torch.no_grad():
            cpu_t = obj.detach().to(device="cpu", copy=True)
        return _TensorSnapshot(cpu_t, obj.device.type == "cpu"), cpu_t.element_size() * cpu_t.nelement()
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return obj, 0
    if isinstance(obj, dict):
        out = {}
        total = 0
        for k, v in obj.items():
            if not isinstance(k, (str, int, float, bool, type(None))):
                raise TypeError(f"unsupported dict key: {type(k).__name__}")
            snap, nb = _to_cpu_snapshot(v)
            out[k] = snap
            total += nb
        return out, total
    if isinstance(obj, list):
        items = []
        total = 0
        for v in obj:
            snap, nb = _to_cpu_snapshot(v)
            items.append(snap)
            total += nb
        return items, total
    if isinstance(obj, tuple):
        items = []
        total = 0
        for v in obj:
            snap, nb = _to_cpu_snapshot(v)
            items.append(snap)
            total += nb
        return tuple(items), total
    raise TypeError(f"unsupported cached value type: {type(obj).__name__}")


def _restore_snapshot(obj, target_device):
    if isinstance(obj, _TensorSnapshot):
        if obj.is_cpu or target_device is None:
            return obj.tensor.clone()
        dev = torch.device(target_device)
        if dev.type == "cpu":
            return obj.tensor.clone()
        return obj.tensor.to(dev)
    if isinstance(obj, dict):
        return {k: _restore_snapshot(v, target_device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_restore_snapshot(v, target_device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_restore_snapshot(v, target_device) for v in obj)
    return obj


def _make_cache_key(clip, tokens, return_pooled, return_dict):
    cond_model = getattr(clip, "cond_stage_model", None)
    patcher = getattr(clip, "patcher", None)
    if cond_model is None or patcher is None:
        return None
    if (
        getattr(patcher, "forced_hooks", None) is not None
        or getattr(patcher, "hook_patches", None)
        or getattr(patcher, "injections", None)
        or getattr(patcher, "weight_wrapper_patches", None)
        or getattr(clip, "apply_hooks_to_conds", None)
    ):
        return None
    object_patches = getattr(patcher, "object_patches", None) or {}
    if any(k != "manual_cast_dtype" for k in object_patches):
        return None
    if "encode_token_weights" in getattr(cond_model, "__dict__", {}):
        return None
    model_uid = _get_model_uid(cond_model)
    if model_uid is None:
        return None
    try:
        tok_key = _freeze_tokens(tokens)
    except TypeError:
        return None
    return (
        model_uid,
        getattr(patcher, "patches_uuid", None),
        len(getattr(patcher, "patches", ())),
        object_patches.get("manual_cast_dtype"),
        getattr(clip, "layer_idx", None),
        (type(return_pooled), return_pooled),
        bool(return_dict),
        tok_key,
    )


def clear() -> None:
    global _TOTAL_BYTES
    with _LOCK:
        _CACHE.clear()
        _TOTAL_BYTES = 0


def stats() -> dict[str, int]:
    with _LOCK:
        return {
            "hits": _STATS["hits"],
            "misses": _STATS["misses"],
            "entries": len(_CACHE),
            "bytes": _TOTAL_BYTES,
        }


def install() -> bool:
    """Install the CPU-backed LRU hook on comfy.sd.CLIP.encode_from_tokens once."""
    global _INSTALLED
    if _INSTALLED:
        return True
    try:
        import comfy.sd as comfy_sd
    except Exception:
        return False

    clip_cls = getattr(comfy_sd, "CLIP", None)
    if clip_cls is None:
        return False

    orig_encode = clip_cls.encode_from_tokens
    orig_load_sd = clip_cls.load_sd

    if getattr(orig_encode, "_reforge_clip_cache", False):
        _INSTALLED = True
        return True

    def cached_encode_from_tokens(self, tokens, return_pooled=False, return_dict=False):
        if not _cache_enabled():
            return orig_encode(self, tokens, return_pooled=return_pooled, return_dict=return_dict)

        key = _make_cache_key(self, tokens, return_pooled, return_dict)
        if key is None:
            return orig_encode(self, tokens, return_pooled=return_pooled, return_dict=return_dict)

        with _LOCK:
            entry = _CACHE.get(key)
            if entry is not None:
                _CACHE.move_to_end(key)
                _STATS["hits"] += 1
                snap = entry[0]
            else:
                _STATS["misses"] += 1
                snap = None

        if snap is not None:
            target_dev = getattr(getattr(self, "patcher", None), "load_device", None)
            return _restore_snapshot(snap, target_dev)

        out = orig_encode(self, tokens, return_pooled=return_pooled, return_dict=return_dict)

        try:
            snap, entry_bytes = _to_cpu_snapshot(out)
        except TypeError:
            return out

        if entry_bytes <= _MAX_ENTRY_BYTES:
            global _TOTAL_BYTES
            with _LOCK:
                prev = _CACHE.pop(key, None)
                if prev is not None:
                    _TOTAL_BYTES -= prev[1]
                _CACHE[key] = (snap, entry_bytes)
                _CACHE.move_to_end(key)
                _TOTAL_BYTES += entry_bytes
                while len(_CACHE) > _MAX_ENTRIES or _TOTAL_BYTES > _MAX_TOTAL_BYTES:
                    _, (_, evicted_bytes) = _CACHE.popitem(last=False)
                    _TOTAL_BYTES -= evicted_bytes
                if _TOTAL_BYTES < 0:
                    _TOTAL_BYTES = 0
        return out

    def invalidating_load_sd(self, sd, full_model=False):
        cond_model = getattr(self, "cond_stage_model", None)
        if cond_model is not None:
            with _LOCK:
                uid = _MODEL_UIDS.get(cond_model)
            if uid is not None:
                _purge_model_uid(uid)
        return orig_load_sd(self, sd, full_model=full_model)

    cached_encode_from_tokens._reforge_clip_cache = True
    cached_encode_from_tokens._orig_encode = orig_encode
    clip_cls.encode_from_tokens = cached_encode_from_tokens
    clip_cls.load_sd = invalidating_load_sd
    _INSTALLED = True
    return True
