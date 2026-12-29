from collections import OrderedDict
from dataclasses import dataclass
import logging
import os
import re
import threading
from typing import Any, Optional
import uuid

import numpy as np
import torch

import comfy.hooks
import comfy.model_patcher
import comfy.sampler_helpers
import comfy.samplers
import comfy.utils

logger = logging.getLogger(__name__)


_lora_state_dict_cache: OrderedDict[tuple[str, float], Any] = OrderedDict()
_lora_cache_lock = threading.RLock()


def _cache_limit() -> int:
    from modules import shared

    raw = getattr(getattr(shared, "opts", None), "lora_in_memory_limit", 5)
    try:
        limit = int(raw or 0)
    except (TypeError, ValueError):
        limit = 5
    return max(0, limit)


def _trim_lora_cache(limit: int):
    if limit == 0:
        _lora_state_dict_cache.clear()
        return
    while len(_lora_state_dict_cache) > limit:
        _lora_state_dict_cache.popitem(last=False)


def purge_lora_state_dict_cache():
    with _lora_cache_lock:
        _trim_lora_cache(_cache_limit())


def _evict_lora_cache_entries(filename: str):
    with _lora_cache_lock:
        for stale in [k for k in _lora_state_dict_cache if k[0] == filename]:
            del _lora_state_dict_cache[stale]


def _ensure_lora_available(filename: str):
    from modules import model_dirs

    try:
        model_dirs.ensure_file_volume_available(filename, label="LoRA", fresh=True)
    except OSError:
        _evict_lora_cache_entries(filename)
        raise


def load_lora_state_dict_cached(filename: str):
    _ensure_lora_available(filename)
    limit = _cache_limit()
    if limit == 0:
        with _lora_cache_lock:
            _lora_state_dict_cache.clear()
        return comfy.utils.load_torch_file(filename, safe_load=True)
    try:
        mtime = os.path.getmtime(filename)
    except OSError:
        _evict_lora_cache_entries(filename)
        raise
    key = (filename, mtime)
    with _lora_cache_lock:
        if key in _lora_state_dict_cache:
            _lora_state_dict_cache.move_to_end(key)
            _trim_lora_cache(_cache_limit())
            return _lora_state_dict_cache[key]
    state_dict = comfy.utils.load_torch_file(filename, safe_load=True)
    with _lora_cache_lock:
        limit = _cache_limit()
        if limit == 0:
            _lora_state_dict_cache.clear()
            return state_dict
        for stale in [k for k in _lora_state_dict_cache if k[0] == filename and k != key]:
            del _lora_state_dict_cache[stale]
        _lora_state_dict_cache[key] = state_dict
        _lora_state_dict_cache.move_to_end(key)
        _trim_lora_cache(limit)
    return state_dict


def load_lora_state_dict(filename: str):
    _ensure_lora_available(filename)
    return load_lora_state_dict_cached(filename)


@dataclass
class LoraHookSpec:
    name: str
    filename: str
    hook_group: comfy.hooks.HookGroup
    mask_spec: Any = None
    mask_strength: float = 1.0
    set_cond_area: str = "default"
    apply_to_uncond: bool = True
    subprompt_index: Optional[int] = None


def parse_lora_schedule(schedule=None, start=None, end=None, base_weight=1.0, total_steps=None) -> list[tuple[float, float]]:
    if schedule is not None and not (isinstance(schedule, str) and not schedule.strip()):
        pairs = []
        if isinstance(schedule, (list, tuple)):
            for item in schedule:
                pos, w = float(item[0]), float(item[1])
                if pos > 1.0 and total_steps:
                    pos = pos / max(1, int(total_steps))
                pairs.append((max(0.0, min(1.0, pos)), w))
        else:
            tokens = [s.strip() for s in re.split(r"[,;]+", str(schedule)) if s.strip()]
            if any("@" in tok for tok in tokens):
                for tok in tokens:
                    if "@" in tok:
                        w_str, pos_str = tok.split("@", 1)
                        w = float(w_str.strip())
                        pos = float(pos_str.strip())
                    else:
                        w = float(tok)
                        pos = 0.0
                    if pos > 1.0 and total_steps:
                        pos = pos / max(1, int(total_steps))
                    pairs.append((max(0.0, min(1.0, pos)), w))
            else:
                count = len(tokens)
                for idx, tok in enumerate(tokens):
                    pairs.append((idx / max(1, count), float(tok)))
        dedup = {}
        for pos, w in sorted(pairs, key=lambda x: x[0]):
            dedup[pos] = w
        sorted_pairs = sorted(dedup.items(), key=lambda x: x[0])
        if sorted_pairs and sorted_pairs[0][0] > 0.0:
            sorted_pairs.insert(0, (0.0, 0.0))
        return sorted_pairs

    s = 0.0 if start is None else max(0.0, min(1.0, float(start)))
    e = None if end is None else max(0.0, min(1.0, float(end)))
    bw = float(base_weight)
    if s == 0.0 and (e is None or e >= 1.0):
        return []
    if e is not None and e <= s:
        return [(0.0, 0.0)]
    keyframes = [(0.0, 0.0), (s, bw)] if s > 0.0 else [(0.0, bw)]
    if e is not None and e < 1.0:
        keyframes.append((e, 0.0))
    return keyframes


_STEP_KEYS = ("te", "unet", "hr", "hrte", "hrunet")


def _number(x):
    text = repr(float(x))
    return text[:-2] if text.endswith(".0") else text


@dataclass(frozen=True)
class StepCurve:
    """A LoRA weight that follows the sampling step: points (t, w) sorted by t, linear in between, constant outside.

    loractl syntax: t is a fraction of the steps with x = step / (steps - 2), as loractl, or an absolute step when the
    last t is above 1. Forge Neo syntax (in brackets): x = step / steps.
    """

    ts: tuple
    ws: tuple
    neo: bool = False

    def position(self, step, total):
        if self.neo:
            return step / total if total > 0 else 0.0
        if self.ts[-1] > 1.0:
            return float(step)
        if total <= 0:
            return 1.0
        return step / max(1, total - 2)

    def weight(self, step, total):
        return float(np.interp(self.position(step, total), self.ts, self.ws))

    def initial(self):
        return float(np.interp(0.0, self.ts, self.ws))

    def is_constant(self):
        return min(self.ws) == max(self.ws)

    def __str__(self):
        body = ",".join(f"{_number(w)}@{_number(t)}" for t, w in zip(self.ts, self.ws))
        return f"[{body}]" if self.neo else body


def is_step_weight(value) -> bool:
    return value is not None and any(ch in str(value) for ch in "@~[")


def parse_weight(value):
    """A number, or a StepCurve for w@t,... (',' or ';' between points, '@' or '~' in them) and [w@t,...] of Forge Neo.

    A point without @t takes t = 1, as in loractl.
    """
    text = str(value).strip()
    neo = text.startswith("[") and text.endswith("]")
    tokens = [x.strip() for x in re.split(r"[,;]", text[1:-1] if neo else text) if x.strip()]
    if not tokens:
        raise ValueError(f"empty LoRA weight {value!r}")
    if not neo and len(tokens) == 1 and not re.search(r"[@~]", tokens[0]):
        return float(tokens[0])
    points = []
    for token in tokens:
        parts = [x.strip() for x in re.split(r"[@~]", token)]
        if len(parts) > 2:
            raise ValueError(f"LoRA weight point {token!r} of {value!r} has more than one @")
        points.append((float(parts[1]) if len(parts) == 2 else 1.0, float(parts[0])))
    points.sort(key=lambda point: point[0])
    return StepCurve(tuple(t for t, _ in points), tuple(w for _, w in points), neo)


def resolve_weights(params) -> dict:
    """The te, unet, hrte and hrunet weights of a <lora:...> tag with the cascade of loractl: te from the first value or
    te=, unet from the second value or unet= and otherwise te, hr= for both hires weights, which otherwise take te and unet."""
    positional, named = params.positional, params.named
    weights = {"te": 1.0, "unet": None, "hrte": None, "hrunet": None}
    if len(positional) > 1:
        weights["te"] = parse_weight(positional[1])
    if len(positional) > 2:
        weights["unet"] = parse_weight(positional[2])
    for key in ("te", "unet"):
        if named.get(key):
            weights[key] = parse_weight(named[key])
    if named.get("hr"):
        weights["hrte"] = weights["hrunet"] = parse_weight(named["hr"])
    for key in ("hrte", "hrunet"):
        if named.get(key):
            weights[key] = parse_weight(named[key])
    if weights["unet"] is None:
        weights["unet"] = weights["te"]
    if weights["hrunet"] is None:
        weights["hrunet"] = weights["unet"]
    if weights["hrte"] is None:
        weights["hrte"] = weights["te"]
    return weights


def has_step_weights(params) -> bool:
    return any(k in params.named for k in ("hr", "hrte", "hrunet")) or any(
        is_step_weight(v) for v in (*params.positional[1:3], *(params.named.get(k) for k in _STEP_KEYS)))


def pass_weights(params, hr=False):
    """(te, unet) of the first pass or of hires fix. The text encoder encodes once, so a curve gives it its weight at
    step 0. A constant curve becomes its number."""
    weights = resolve_weights(params)
    te, unet = (weights["hrte"], weights["hrunet"]) if hr else (weights["te"], weights["unet"])
    if isinstance(te, StepCurve):
        te = te.initial()
    if isinstance(unet, StepCurve) and unet.is_constant():
        unet = unet.ws[0]
    return float(te), unet if isinstance(unet, StepCurve) else float(unet)


class StepScheduleKeyframeGroup(comfy.hooks.HookKeyframeGroup):
    """The keyframes of a LoRA hook whose strength follows a StepCurve.

    on_cfg_denoiser sets the weight of the step before each model evaluation. comfy then asks prepare_current_keyframe
    before it applies the hooks, which reports one change per new weight, so comfy patches the LoRA again with it. The
    keyframes only describe the curve: they are not walked, and the sigmas and the model sampling play no part.
    """

    def __init__(self, curve: StepCurve, total_steps=None):
        super().__init__()
        self.curve = curve
        self.total_steps = total_steps
        absolute = not curve.neo and curve.ts[-1] > 1.0
        for t, w in zip(curve.ts, curve.ws):
            start = t / max(1, int(total_steps)) if absolute and total_steps else t
            self.keyframes.append(comfy.hooks.HookKeyframe(strength=w, start_percent=max(0.0, min(1.0, start)), guarantee_steps=0))
        self._set_first_as_current()
        self._weight = curve.initial()
        self._changed = True

    @property
    def strength(self):
        return self._weight

    def set_step(self, step, total):
        weight = self.curve.weight(step, total)
        if weight != self._weight:
            self._weight = weight
            self._changed = True
        return weight

    def reset(self):
        super().reset()
        self._weight = self.curve.initial()
        self._changed = True

    def initialize_timesteps(self, model):
        pass

    def prepare_current_keyframe(self, curr_t, transformer_options) -> bool:
        changed, self._changed = self._changed, False
        return changed

    def clone(self):
        c = StepScheduleKeyframeGroup(self.curve, self.total_steps)
        c._weight = self._weight
        return c


def has_step_schedules(p) -> bool:
    return any(isinstance(hook.hook_keyframe, StepScheduleKeyframeGroup)
               for spec in getattr(p, "_lora_hook_specs", None) or () for hook in spec.hook_group.hooks)


def on_cfg_denoiser(params):
    specs = getattr(getattr(params.denoiser, "p", None), "_lora_hook_specs", None)
    if not specs:
        return
    # steps_done counts the steps the sampler reported, sampling_step lags one step behind it
    step = getattr(params.denoiser, "steps_done", None)
    step = params.sampling_step if step is None else step
    for spec in specs:
        for hook in spec.hook_group.hooks:
            if isinstance(hook.hook_keyframe, StepScheduleKeyframeGroup):
                weight = hook.hook_keyframe.set_step(step, params.total_sampling_steps)
                logger.debug("LoRA %s: step %d of %d, weight %s", spec.name, step, params.total_sampling_steps, weight)


def build_lora_hook_group(filename: str, strength_model=1.0, strength_clip=1.0, keyframes=None, curve=None, total_steps=None, model=None) -> comfy.hooks.HookGroup:
    try:
        import oft_adapters
        oft_adapters.install_oft_adapters()
    except Exception:
        pass
    lora_sd = load_lora_state_dict(filename)
    if float(strength_model) != 0.0:
        target_model = model
        if target_model is None:
            try:
                from modules import sd_models
                active_sd = sd_models.model_data.get_sd_model()
                target_model = getattr(getattr(active_sd, "forge_objects", None), "unet", None)
            except Exception:
                target_model = None
        if target_model is not None:
            from modules_forge import anima_remap
            lora_sd, _ = anima_remap.remap_lora_state_dict(lora_sd, target_model, filename=filename)
    hg = comfy.hooks.create_hook_lora(
        lora_sd,
        strength_model=float(strength_model),
        strength_clip=float(strength_clip),
    )
    if curve is not None:
        # one group for every hook: the clones of a hook share it, so a weight set once reaches them all
        kfg = StepScheduleKeyframeGroup(curve, total_steps)
        for hook in hg.hooks:
            hook.hook_keyframe = kfg
    elif keyframes:
        kfg = comfy.hooks.HookKeyframeGroup()
        for pct, w in sorted(keyframes, key=lambda pair: pair[0]):
            kfg.add(
                comfy.hooks.HookKeyframe(
                    strength=float(w),
                    start_percent=float(max(0.0, min(1.0, pct))),
                    guarantee_steps=1,
                )
            )
        hg.set_keyframes_on_hooks(kfg)
    return hg


def resolve_mask_tensor(mask_spec, height: int, width: int, device="cpu") -> Optional[torch.Tensor]:
    if mask_spec is None:
        return None
    h = max(1, int(height))
    w = max(1, int(width))
    if isinstance(mask_spec, torch.Tensor):
        t = mask_spec
        if t.ndim == 2:
            t = t.unsqueeze(0)
        return comfy.sampler_helpers.prepare_mask(t, (1, 1, h, w), device).squeeze(1).float()

    s = str(mask_spec).strip().lower()
    mask = torch.zeros((1, h, w), dtype=torch.float32, device=device)
    hw = max(1, w // 2)
    hh = max(1, h // 2)
    if s == "left":
        mask[:, :, :hw] = 1.0
        return mask
    if s == "right":
        mask[:, :, w // 2:] = 1.0
        return mask
    if s == "top":
        mask[:, :hh, :] = 1.0
        return mask
    if s == "bottom":
        mask[:, h // 2:, :] = 1.0
        return mask
    if s == "center":
        y0, y1 = h // 4, max(h // 4 + 1, (3 * h) // 4)
        x0, x1 = w // 4, max(w // 4 + 1, (3 * w) // 4)
        mask[:, y0:y1, x0:x1] = 1.0
        return mask
    if s == "top_left":
        mask[:, :hh, :hw] = 1.0
        return mask
    if s == "top_right":
        mask[:, :hh, w // 2:] = 1.0
        return mask
    if s == "bottom_left":
        mask[:, h // 2:, :hw] = 1.0
        return mask
    if s == "bottom_right":
        mask[:, h // 2:, w // 2:] = 1.0
        return mask

    parts = [p.strip() for p in re.split(r"[,;]+", s) if p.strip()]
    if len(parts) == 4:
        x1, y1, x2, y2 = (float(v) for v in parts)
        if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.0:
            px1 = max(0, min(w, int(round(x1 * w))))
            py1 = max(0, min(h, int(round(y1 * h))))
            px2 = max(0, min(w, int(round(x2 * w))))
            py2 = max(0, min(h, int(round(y2 * h))))
        else:
            px1 = max(0, min(w, int(round(x1 / 8.0))))
            py1 = max(0, min(h, int(round(y1 / 8.0))))
            px2 = max(0, min(w, int(round(x2 / 8.0))))
            py2 = max(0, min(h, int(round(y2 / 8.0))))
        if px2 > px1 and py2 > py1:
            mask[:, py1:py2, px1:px2] = 1.0
        return mask

    raise ValueError(f"Unknown LoRA mask specification: {mask_spec!r}")


def _filter_common_hooks(hg: Optional[comfy.hooks.HookGroup], registered: Optional[comfy.hooks.HookGroup]):
    if hg is None:
        return None
    if registered is not None and not hg.is_subset_of(registered):
        hg = hg.new_with_common_hooks(registered)
    return hg if len(hg) > 0 else None


def _apply_specs_to_cond_list(cond_list, specs: list[LoraHookSpec], x: torch.Tensor, registered, is_uncond: bool):
    if not cond_list:
        return cond_list
    active = [s for s in specs if (not is_uncond or s.apply_to_uncond)]
    if not active:
        return cond_list

    out = []
    for idx, c in enumerate(cond_list):
        item_unmasked = [
            s for s in active
            if s.mask_spec is None and (s.subprompt_index is None or is_uncond or s.subprompt_index == idx)
        ]
        item_masked = [
            s for s in active
            if s.mask_spec is not None and (s.subprompt_index is None or is_uncond or s.subprompt_index == idx)
        ]
        base_hooks = [c.get("hooks")] + [s.hook_group for s in item_unmasked]
        base_hg = _filter_common_hooks(comfy.hooks.HookGroup.combine_all_hooks(base_hooks), registered)

        if not item_masked:
            c_out = c.copy()
            if base_hg is not None:
                c_out["hooks"] = base_hg
            out.append(c_out)
            continue

        base_uuid = c.get("uuid") or uuid.uuid4()
        for m_idx, spec in enumerate(item_masked):
            combined = comfy.hooks.HookGroup.combine_all_hooks([base_hg, spec.hook_group])
            m_hg = _filter_common_hooks(combined, registered)
            c_clone = c.copy()
            c_clone["model_conds"] = c["model_conds"].copy()
            c_clone["uuid"] = uuid.uuid5(base_uuid, f"lora_hook:{idx}:{m_idx}")
            if m_hg is not None:
                c_clone["hooks"] = m_hg
            c_clone["mask"] = resolve_mask_tensor(spec.mask_spec, x.shape[2], x.shape[3], device=x.device)
            c_clone["mask_strength"] = float(spec.mask_strength)
            c_clone["set_area_to_bounds"] = spec.set_cond_area != "default"
            if c_clone["set_area_to_bounds"]:
                comfy.samplers.resolve_areas_and_cond_masks_multidim([c_clone], x.shape[2:], x.device)
            out.append(c_clone)

        c_def = c.copy()
        c_def["model_conds"] = c["model_conds"].copy()
        c_def["uuid"] = uuid.uuid5(base_uuid, f"lora_hook:{idx}:default")
        c_def["default"] = True
        if base_hg is not None:
            c_def["hooks"] = base_hg
        out.append(c_def)
    return out


def _a1111_conditioning_modifier(model, x, sigma, uncond_patched, cond_patched, cond_scale, model_options, seed):
    specs = model_options.get("reforge_lora_hook_specs") or []
    if not specs:
        return model, x, sigma, uncond_patched, cond_patched, cond_scale, model_options, seed
    registered = model_options.get("registered_hooks")
    cond_patched = _apply_specs_to_cond_list(cond_patched, specs, x, registered, is_uncond=False)
    uncond_patched = _apply_specs_to_cond_list(uncond_patched, specs, x, registered, is_uncond=True)
    return model, x, sigma, uncond_patched, cond_patched, cond_scale, model_options, seed


def install_on_unet(unet, specs: list[LoraHookSpec]):
    if not specs:
        return unet
    if unet.is_dynamic():
        unet = unet.get_non_dynamic_delegate()
    else:
        unet = unet.clone()
    unet.model_options = comfy.model_patcher.create_model_options_clone(unet.model_options)
    unet.model_options["reforge_lora_hook_specs"] = list(specs)
    modifiers = [
        m for m in unet.model_options.get("conditioning_modifiers", [])
        if m is not _a1111_conditioning_modifier
    ]
    modifiers.append(_a1111_conditioning_modifier)
    unet.model_options["conditioning_modifiers"] = modifiers
    return unet


def prepare_registered_hooks(unet):
    """Register hook patches and timesteps on unet before refiner sampling."""
    hook_specs = unet.model_options.get("reforge_lora_hook_specs") or []
    if not hook_specs:
        return None
    conds = {"positive": [{"hooks": s.hook_group} for s in hook_specs], "negative": []}
    prev_hook_mode = unet.hook_mode
    prev_has_reg = "registered_hooks" in unet.model_options
    prev_reg = unet.model_options.get("registered_hooks")
    model_options = comfy.model_patcher.create_model_options_clone(unet.model_options)
    model_options.setdefault("transformer_options", {})
    if comfy.samplers.get_total_hook_groups_in_conds(conds) <= 1:
        unet.hook_mode = comfy.hooks.EnumHookMode.MinVram
    comfy.sampler_helpers.prepare_model_patcher(unet, conds, model_options)
    for spec in hook_specs:
        for hook in spec.hook_group.hooks:
            hook.initialize_timesteps(unet.model)
    if "registered_hooks" in model_options:
        unet.model_options["registered_hooks"] = model_options["registered_hooks"]
    return (unet, prev_hook_mode, prev_has_reg, prev_reg)


def cleanup_registered_hooks(state):
    """Restore hook mode, registered hooks metadata, and hook patches."""
    if not state:
        return
    unet, prev_hook_mode, prev_has_reg, prev_reg = state
    try:
        unet.hook_mode = prev_hook_mode
        if prev_has_reg:
            unet.model_options["registered_hooks"] = prev_reg
        else:
            unet.model_options.pop("registered_hooks", None)
    finally:
        unet.restore_hook_patches()


def release_unused_dynamic_delegate(sd_model):
    root = getattr(getattr(sd_model, "forge_objects_original", None), "unet", None)
    if root is not None and root.is_dynamic() and getattr(root, "non_dynamic_delegate_model", None) is not None:
        try:
            from modules import shared
            from modules_forge import multigpu
            if multigpu.is_available():
                raw_mode = getattr(getattr(shared, "opts", None), "multigpu_shard_mode", "Off")
                if multigpu.normalize_shard_mode(raw_mode) != "off":
                    return
        except Exception:
            pass
        from modules_forge import forge_memory
        forge_memory.unload_delegate_of(root)


def attach_lora_hooks(p, specs: list[LoraHookSpec]):
    p._lora_hook_specs = list(specs) if specs else []
    sd_model = getattr(p, "sd_model", None)
    if sd_model is not None and getattr(sd_model, "forge_objects", None) is not None and p._lora_hook_specs:
        sd_model.forge_objects.unet = install_on_unet(sd_model.forge_objects.unet, p._lora_hook_specs)


def _apply_hooks_to_native_cond(cond_list, specs: list[LoraHookSpec], height: int, width: int):
    if not cond_list or not specs:
        return cond_list
    unmasked = [s for s in specs if s.mask_spec is None]
    masked = [s for s in specs if s.mask_spec is not None]

    base = cond_list
    if unmasked:
        hg = comfy.hooks.HookGroup.combine_all_hooks([s.hook_group for s in unmasked])
        if hg is not None:
            base = comfy.hooks.set_hooks_for_conditioning(base, hg)
    if not masked:
        return base

    parts = []
    for spec in masked:
        mask = resolve_mask_tensor(spec.mask_spec, height, width)
        c = comfy.hooks.set_hooks_for_conditioning(base, spec.hook_group)
        c = comfy.hooks.set_mask_for_conditioning(c, mask, spec.set_cond_area, float(spec.mask_strength))
        parts.append(c)
    default_branch = [[t[0], {**t[1], "default": True}] for t in base]
    parts.append(default_branch)
    return comfy.hooks.combine_conditioning(parts)


def apply_hooks_to_comfy_conds(p, positive, negative, specs=None):
    specs = (getattr(p, "_lora_hook_specs", None) or []) if specs is None else list(specs)
    if not specs:
        return positive, negative
    h = max(8, int(getattr(p, "height", 512) or 512) // 8)
    w = max(8, int(getattr(p, "width", 512) or 512) // 8)
    pos_out = _apply_hooks_to_native_cond(positive, specs, h, w)
    neg_specs = [s for s in specs if s.apply_to_uncond]
    neg_out = _apply_hooks_to_native_cond(negative, neg_specs, h, w) if neg_specs else negative
    return pos_out, neg_out
