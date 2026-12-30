import copy
import html
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
import types

import gradio as gr

SCHEMA_VERSION = 1
NONE_CHOICE = "None"

MODEL_STR_FIELDS = ("checkpoint", "sd_text_encoder", "sd_vae")
SAMPLING_STR_FIELDS = ("sampler_name", "scheduler", "hr_upscaler", "hr_sampler_name", "hr_scheduler", "hr_checkpoint_name")
PROMPT_PREFIX_FIELDS = ("prompt_prefix", "negative_prompt_prefix")
POSITIVE_INT_FIELDS = ("steps", "width", "height", "batch_size")
NONNEG_INT_FIELDS = ("hr_second_pass_steps", "hr_resize_x", "hr_resize_y")
NONNEG_FLOAT_FIELDS = ("cfg_scale", "shift", "hr_scale", "hr_cfg", "hr_shift")
DENOISE_FIELDS = ("denoising_strength", "img2img_denoising_strength", "hr_denoising_strength")
HR_MODES = ("hr_mu_by_resolution", "hr_ztsnr")
HR_PROMPTS = ("hr_prompt", "hr_negative_prompt")
HR_SELECTORS = {
    "hr_checkpoint_name": "Use same checkpoint",
    "hr_sampler_name": "Use same sampler",
    "hr_scheduler": "Use same scheduler",
}
HR_ROWS = {"hr_sampler_container": HR_SELECTORS, "hr_prompts_container": HR_PROMPTS}
CAPTURE_EXCLUDED = ("prompt", "negative_prompt", *HR_ROWS)
BOOL_FIELDS = ("enable_hr", "mu_by_resolution", "ztsnr")

HIRES_FIELDS = (
    "enable_hr",
    "hr_upscaler",
    "hr_second_pass_steps",
    "hr_scale",
    "hr_resize_x",
    "hr_resize_y",
    "hr_cfg",
    "hr_denoising_strength",
    "hr_shift",
    *HR_MODES,
    *HR_SELECTORS,
    *HR_PROMPTS,
)

SHARED_TAB_FIELDS = (
    "sampler_name",
    "scheduler",
    "steps",
    "cfg_scale",
    "width",
    "height",
    "batch_size",
    "shift",
    "mu_by_resolution",
    "ztsnr",
)

ALL_TAB_FIELDS = (*SHARED_TAB_FIELDS, *HIRES_FIELDS, "prompt", "negative_prompt")

PRESET_TAB_SPECS = (
    ("txt2img", "txt2media"),
    ("img2img", "img2img"),
    ("video", "Video"),
    ("audio", "Audio"),
)
ALL_PRESET_TABS = tuple(tid for tid, _ in PRESET_TAB_SPECS)
PRESET_TAB_LABELS = dict(PRESET_TAB_SPECS)
PRESET_TAB_UI_CHOICES = [label for _, label in PRESET_TAB_SPECS]
_PRESET_TAB_ALIASES = {
    "txt2img": "txt2img",
    "txt2media": "txt2img",
    "img2img": "img2img",
    "video": "video",
    "audio": "audio",
}

ALIAS_MAP = {
    "sd_model_checkpoint": "checkpoint",
    "vae": "sd_vae",
    "apply_tabs": "target_tabs",
}

tabs = {}
quickbar = None
editor = None

STARTER_PRESETS = {
    "Anima": {
        "sampler_name": "Euler",
        "scheduler": "Simple",
        "steps": 30,
        "cfg_scale": 4.0,
        "width": 1024,
        "height": 1024,
        "shift": 3.0,
    },
    "Krea2": {
        "sampler_name": "Euler",
        "scheduler": "Simple",
        "steps": 8,
        "cfg_scale": 1.0,
        "width": 1024,
        "height": 1024,
        "shift": 1.15,
    },
    "MiniMax H3": {
        "sampler_name": "RES Multistep",
        "scheduler": "Simple",
        "steps": 20,
        "cfg_scale": 1.0,
        "width": 1024,
        "height": 1024,
    },
    "MOSS": {
        "sampler_name": "ER SDE",
        "scheduler": "Simple",
        "steps": 25,
        "cfg_scale": 2.5,
        "width": 1024,
        "height": 1024,
    },
    "SDXL": {
        "sampler_name": "DPM++ 2M",
        "scheduler": "Karras",
        "steps": 25,
        "cfg_scale": 6.0,
        "width": 1024,
        "height": 1024,
    },
}


def reset():
    """Clear bound UI references between UI rebuilds or tests."""
    tabs.clear()
    global quickbar, editor
    quickbar = None
    editor = None


def presets_path(data_dir=None):
    """Return path to presets.json under the active --data-dir / data_path."""
    if data_dir is not None:
        return os.path.join(data_dir, "presets.json")
    from modules import paths_internal, shared

    cmd_dir = getattr(getattr(shared, "cmd_opts", None), "data_dir", None)
    shared_dir = getattr(shared, "data_path", None)
    pi_dir = getattr(paths_internal, "data_path", None)
    if shared_dir != pi_dir:
        base = shared_dir if shared_dir != cmd_dir else pi_dir
    else:
        base = shared_dir or pi_dir or cmd_dir or "."
    return os.path.join(base, "presets.json")


def _parse_int(value, minimum=0):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        try:
            num = float(value)
        except ValueError:
            return None
        if not num.is_integer():
            return None
        parsed = int(num)
    elif isinstance(value, (int, float)):
        parsed = int(value)
    else:
        return None
    return parsed if parsed >= minimum else None


def _parse_float(value, minimum=0.0):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= minimum else None


def _parse_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes", "on", "enabled"):
            return True
        if low in ("false", "0", "no", "off", "disabled"):
            return False
    return None


def _clean_text_encoders(value):
    if isinstance(value, (list, tuple)):
        items = [str(item).strip() for item in value if item is not None and str(item).strip()]
        return items or None
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned or None
    return None


def normalize_target_tabs(value):
    """Normalize target_tabs iterable to canonical tab IDs in UI order, or None if unset/malformed."""
    if value is None or not isinstance(value, (list, tuple, set)):
        return None
    items = list(value)
    if not items:
        return []
    seen = set()
    for item in items:
        if not isinstance(item, str):
            continue
        mapped = _PRESET_TAB_ALIASES.get(item.strip().lower())
        if mapped:
            seen.add(mapped)
    if not seen:
        return None
    return [tid for tid in ALL_PRESET_TABS if tid in seen]


def target_tabs_to_ui_labels(preset=None):
    """Return UI checkbox labels for a preset dict (defaults to all tabs checked)."""
    if not isinstance(preset, dict) or "target_tabs" not in preset:
        return list(PRESET_TAB_UI_CHOICES)
    norm = normalize_target_tabs(preset.get("target_tabs"))
    if norm is None:
        return list(PRESET_TAB_UI_CHOICES)
    return [PRESET_TAB_LABELS[tid] for tid in norm if tid in PRESET_TAB_LABELS]


def ui_labels_to_target_tabs(selected_labels):
    """Convert CheckboxGroup values to canonical target_tabs list, or None when all tabs are selected."""
    norm = normalize_target_tabs(selected_labels)
    if norm is None or tuple(norm) == ALL_PRESET_TABS:
        return None
    return norm


def normalize_preset(payload):
    """Normalize a preset dict, retaining only explicitly set non-empty fields."""
    if not isinstance(payload, dict):
        return {}

    mapped = {}
    for raw_key, raw_val in payload.items():
        key = ALIAS_MAP.get(raw_key, raw_key)
        if key not in mapped or raw_key == key:
            mapped[key] = raw_val

    out = {}

    for key in (*MODEL_STR_FIELDS, *SAMPLING_STR_FIELDS):
        val = mapped.get(key)
        if isinstance(val, str) and val.strip():
            out[key] = val.strip()

    if "text_encoders" in mapped:
        te_val = _clean_text_encoders(mapped.get("text_encoders"))
        if isinstance(te_val, list):
            out["text_encoders"] = te_val
        elif isinstance(te_val, str) and "sd_text_encoder" not in out:
            out["sd_text_encoder"] = te_val

    if "sd_text_encoder" in out and "text_encoders" in out:
        # keep explicit sd_text_encoder if both are identical; preserve list when provided
        if isinstance(out["text_encoders"], list) and len(out["text_encoders"]) == 1 and out["text_encoders"][0] == out["sd_text_encoder"]:
            del out["text_encoders"]

    for key in PROMPT_PREFIX_FIELDS:
        val = mapped.get(key)
        if isinstance(val, str) and val.strip():
            out[key] = val

    for key in POSITIVE_INT_FIELDS:
        parsed = _parse_int(mapped.get(key), minimum=1)
        if parsed is not None:
            out[key] = parsed

    for key in NONNEG_INT_FIELDS:
        parsed = _parse_int(mapped.get(key), minimum=0)
        if parsed is not None:
            out[key] = parsed

    for key in NONNEG_FLOAT_FIELDS:
        parsed = _parse_float(mapped.get(key), minimum=0.0)
        if parsed is not None and math.isfinite(parsed):
            out[key] = parsed

    for key in DENOISE_FIELDS:
        value = _parse_float(mapped.get(key))
        if value is not None and value <= 1:
            out[key] = value

    for key in HR_MODES:
        value = mapped.get(key)
        parsed = _parse_bool(value)
        if parsed is not None:
            out[key] = parsed
        elif value == "Use same":
            out[key] = value

    for key in HR_PROMPTS:
        if isinstance(mapped.get(key), str):
            out[key] = mapped[key]

    hint = mapped.get("model_type")
    if isinstance(hint, str) and hint and hint != "Auto":
        out["model_type"] = hint

    for key in BOOL_FIELDS:
        parsed = _parse_bool(mapped.get(key))
        if parsed is not None:
            out[key] = parsed

    raw_recipes = mapped.get("recipes")
    if isinstance(raw_recipes, dict):
        cleaned_recipes = _normalize_preset_recipes(raw_recipes)
        if cleaned_recipes:
            out["recipes"] = cleaned_recipes

    if "target_tabs" in mapped:
        norm_tabs = normalize_target_tabs(mapped.get("target_tabs"))
        if norm_tabs is not None and tuple(norm_tabs) != ALL_PRESET_TABS:
            out["target_tabs"] = norm_tabs

    return out


def sigmas_recipe_field_specs():
    """Return `[(recipe_name, FieldSpec), ...]` for all parametric `sigmas` recipes."""
    try:
        from modules_forge import family_controls, recipe_ui
        out = []
        for r_name in family_controls.sigmas_recipe_names():
            for field in recipe_ui.recipe_fields(r_name):
                out.append((r_name, field))
        return out
    except Exception:
        return []


def _normalize_preset_recipes(raw_recipes):
    if not isinstance(raw_recipes, dict):
        return {}
    specs_by_recipe = {}
    for r_name, field in sigmas_recipe_field_specs():
        specs_by_recipe.setdefault(r_name, {})[field.name] = field

    cleaned = {}
    for r_name, r_val in raw_recipes.items():
        if not isinstance(r_name, str) or not r_name.strip():
            continue
        r_key = r_name.strip()
        if isinstance(r_val, bool):
            cleaned[r_key] = r_val
            continue
        if not isinstance(r_val, dict):
            continue
        known_fields = specs_by_recipe.get(r_key)
        sub = {}
        for arg_k, arg_v in r_val.items():
            if not isinstance(arg_k, str) or arg_v is None or arg_v == "":
                continue
            if known_fields is not None:
                f_spec = known_fields.get(arg_k)
                if f_spec is None:
                    continue
                try:
                    if f_spec.scalar_type is bool:
                        b_val = _parse_bool(arg_v)
                        if b_val is not None:
                            sub[arg_k] = b_val
                    elif f_spec.scalar_type is int:
                        i_val = _parse_int(arg_v, minimum=-10**9)
                        if i_val is not None:
                            sub[arg_k] = i_val
                    elif f_spec.scalar_type is float:
                        sub[arg_k] = float(arg_v)
                    else:
                        sub[arg_k] = str(arg_v)
                except (TypeError, ValueError):
                    continue
            elif isinstance(arg_v, (bool, int, float, str)):
                sub[arg_k] = arg_v
        if sub:
            cleaned[r_key] = sub
    return cleaned


def model_type_choices():
    """A hint for presets that do not select a specific checkpoint."""
    import comfy.supported_models
    from modules_forge import families, family_hints

    # Most image and video classes infer their kind from the latent format.
    native = []
    for cls in comfy.supported_models.models:
        spec = family_hints.HINTS.get(cls.__name__)
        if spec is None:
            continue
        kind = spec.get("kind") or families.KINDS.get(cls.latent_format.latent_dimensions)
        if kind == "image":
            native.append((spec.get("label") or cls.__name__, cls.__name__))
    native.sort()
    return [("Auto", "Auto"), ("SD / SDXL (epsilon)", "eps"), ("SD / SDXL (v-pred)", "v"),
            ("SD / SDXL (flow)", "flow"), *native]


def preset_sampling_capabilities(checkpoint_name=None, model_type=None):
    """Prefer the checkpoint over a fallback model type. Never use the preset name."""
    from modules_forge import family_controls

    clean = (checkpoint_name or "").strip()
    if clean and clean != NONE_CHOICE:
        try:
            resolved_title, ok = resolve_checkpoint(clean)
            caps = family_controls.checkpoint_sampling_profile(resolved_title if ok and resolved_title else clean)
            if caps["known"]:
                if caps["family"] is not None and caps["variant"] != "None":
                    # Some variants of a family have no resolution-based Mu.
                    caps["supports_mu_by_resolution"] = family_controls.mu_default(caps["family"], caps["variant"]) is not None
                return caps
        except (OSError, ValueError, AttributeError, KeyError):
            pass

    if model_type in ("eps", "v", "flow"):
        return dict(family_controls.checkpoint_sampling_profile(), known=True, mode="a1111",
                    prediction=model_type, supports_shift=model_type == "flow",
                    shift_label="Shift (flow)" if model_type == "flow" else None,
                    supports_ztsnr=model_type == "v")
    if model_type and model_type != "Auto":
        return family_controls.checkpoint_sampling_profile(model_type, family_hint=True)
    return dict(family_controls.checkpoint_sampling_profile(), supports_shift=True, shift_label="Shift")


def hires_capabilities(caps, hr_checkpoint):
    # Native Hires uses the base model even when a second checkpoint is set.
    if caps.get("mode") == "native" or not hr_checkpoint or hr_checkpoint == HR_SELECTORS["hr_checkpoint_name"]:
        return caps
    return preset_sampling_capabilities(hr_checkpoint)


def _prune_hires(payload, caps):
    if not caps.get("known"):
        return
    for key in ("shift", "mu_by_resolution", "ztsnr"):
        if not caps.get("supports_" + key):
            payload.pop("hr_" + key, None)


def prune_incompatible_schedule_fields(payload, checkpoint_name=None):
    """Remove schedule fields (`shift`, `mu_by_resolution`, `ztsnr`, `sigmas` recipes) unsupported by `checkpoint_name`."""
    if not isinstance(payload, dict):
        return {}
    ckpt = checkpoint_name if checkpoint_name is not None else (payload.get("checkpoint") or payload.get("sd_model_checkpoint"))
    caps = preset_sampling_capabilities(ckpt, payload.get("model_type"))
    _prune_hires(payload, hires_capabilities(caps, payload.get("hr_checkpoint_name")))
    if not caps.get("known"):
        return payload
    if not caps.get("supports_shift"):
        payload.pop("shift", None)
    if not caps.get("supports_mu_by_resolution"):
        payload.pop("mu_by_resolution", None)
    if not caps.get("supports_ztsnr"):
        payload.pop("ztsnr", None)
    recipes = payload.get("recipes")
    if isinstance(recipes, dict):
        allowed_sigmas = set(caps.get("sigmas_recipes") or ())
        all_sigmas = {r_name for r_name, _ in sigmas_recipe_field_specs()}
        for r_key in list(recipes.keys()):
            if r_key in all_sigmas and r_key not in allowed_sigmas:
                recipes.pop(r_key, None)
        if not recipes:
            payload.pop("recipes", None)
    return payload


def _tri_mode_from_bool(val):
    return "Enabled" if val is True else ("Disabled" if val is False else "Unchanged")


def _bool_from_tri_mode(mode):
    if mode == "Enabled":
        return True
    if mode == "Disabled":
        return False
    return None


def schedule_widget_updates(checkpoint_name=None, preset=None, keep_values=False, *, caps=None):
    """Build Gradio updates for `[shift, mu_by_resolution, ztsnr, *sigmas_recipe_fields]`."""
    p = preset or {}
    caps = caps or preset_sampling_capabilities(checkpoint_name, p.get("model_type"))
    known = bool(caps.get("known"))

    shift_vis = bool(caps.get("supports_shift")) if known else True
    shift_lbl = (caps.get("shift_label") or "Shift") if shift_vis else "Shift"
    shift_def = caps.get("shift_default")
    shift_ph = f"Default: {shift_def:g}" if (shift_vis and shift_def is not None) else "Unchanged"
    shift_kw = {"visible": shift_vis, "label": shift_lbl, "placeholder": shift_ph}
    if not keep_values:
        shift_kw["value"] = "" if (p.get("shift") is None or not shift_vis) else str(p.get("shift"))

    mu_vis = bool(caps.get("supports_mu_by_resolution")) if known else ("mu_by_resolution" in p)
    mu_kw = {"visible": mu_vis}
    if not keep_values:
        mu_kw["value"] = _tri_mode_from_bool(p.get("mu_by_resolution")) if mu_vis else "Unchanged"

    ztsnr_vis = bool(caps.get("supports_ztsnr")) if known else ("ztsnr" in p)
    z_def = caps.get("ztsnr_default")
    z_lbl = f"Zero Terminal SNR (model: {'On' if z_def else 'Off'})" if (ztsnr_vis and z_def is not None) else "Zero Terminal SNR"
    ztsnr_kw = {"visible": ztsnr_vis, "label": z_lbl}
    if not keep_values:
        ztsnr_kw["value"] = _tri_mode_from_bool(p.get("ztsnr")) if ztsnr_vis else "Unchanged"

    updates = [gr.update(**shift_kw), gr.update(**mu_kw), gr.update(**ztsnr_kw)]

    p_recipes = p.get("recipes") if isinstance(p.get("recipes"), dict) else {}
    allowed_sigmas = set(caps.get("sigmas_recipes") or ())
    fam = caps.get("family")
    variant = caps.get("variant")
    defaults_cache = {}
    for r_name, field in sigmas_recipe_field_specs():
        r_vis = (r_name in allowed_sigmas) if known else (r_name in p_recipes)
        if r_name not in defaults_cache:
            try:
                from modules_forge import recipe_ui
                _, r_defs = recipe_ui.recipe_defaults(r_name, fam, variant)
            except Exception:
                r_defs = {}
            defaults_cache[r_name] = r_defs
        f_def = defaults_cache[r_name].get(field.name, field.default)
        ph = f"Default: {f_def:g}" if isinstance(f_def, (int, float)) and not isinstance(f_def, bool) else (f"Default: {f_def}" if f_def is not None else "Unchanged")
        r_entry = p_recipes.get(r_name) if isinstance(p_recipes.get(r_name), dict) else {}
        f_kw = {"visible": r_vis, "placeholder": ph}
        if not keep_values:
            raw_v = r_entry.get(field.name) if r_vis else None
            f_kw["value"] = "" if raw_v is None else str(raw_v)
        updates.append(gr.update(**f_kw))
    return updates


def _validate_name(name):
    if not isinstance(name, str):
        raise ValueError("Preset name must be a string.")
    clean = name.strip()
    if not clean or clean == NONE_CHOICE:
        raise ValueError(f"Preset name cannot be empty or {NONE_CHOICE!r}.")
    return clean


def _backup_corrupt_presets(path):
    """Copy a corrupt presets.json to a timestamped .bak file without overwriting existing backups."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base = f"{path}.corrupt.{stamp}"
    candidate = f"{base}.bak"
    counter = 1
    while os.path.exists(candidate):
        candidate = f"{base}_{counter}.bak"
        counter += 1
    shutil.copyfile(path, candidate)
    return candidate


def load_presets(data_dir=None, strict=False):
    """Load user-defined presets from presets.json, recovering safely on corrupt/empty files unless strict=True."""
    path = presets_path(data_dir=data_dir)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        if not text.strip():
            return {}
        raw = json.loads(text)
    except Exception as exc:
        if strict:
            bak_path = _backup_corrupt_presets(path)
            raise RuntimeError(
                f"Refusing to overwrite corrupt presets.json (backup saved to {bak_path}): {exc}"
            ) from exc
        print(f"Warning: could not load presets from {path}: {exc}", file=sys.stderr)
        return {}

    if not isinstance(raw, dict):
        if strict:
            bak_path = _backup_corrupt_presets(path)
            raise RuntimeError(
                f"Refusing to overwrite corrupt presets.json (backup saved to {bak_path}): expected JSON object, got {type(raw).__name__}"
            )
        print(f"Warning: ignoring invalid presets root type in {path}", file=sys.stderr)
        return {}

    if "presets" in raw and not isinstance(raw["presets"], dict):
        if strict:
            bak_path = _backup_corrupt_presets(path)
            raise RuntimeError(
                f"Refusing to overwrite corrupt presets.json (backup saved to {bak_path}): invalid 'presets' field type {type(raw['presets']).__name__}"
            )
        print(f"Warning: ignoring invalid 'presets' field type in {path}", file=sys.stderr)
        return {}

    raw_presets = raw.get("presets")
    is_wrapped = isinstance(raw_presets, dict) and (
        set(raw.keys()) <= {"version", "presets"}
        or "version" in raw
        or any(isinstance(v, dict) for k, v in raw_presets.items() if k != "recipes")
    )
    entries = raw_presets if is_wrapped else raw
    result = {}
    for raw_name, raw_entry in entries.items():
        if not isinstance(raw_name, str) or not isinstance(raw_entry, dict):
            continue
        clean_name = raw_name.strip()
        if not clean_name or clean_name == NONE_CHOICE:
            continue
        result[clean_name] = normalize_preset(raw_entry)
    return result


def save_presets(data, data_dir=None):
    """Atomically write presets dict to presets.json."""
    if not isinstance(data, dict):
        raise ValueError("Presets data must be a dictionary.")

    cleaned = {}
    for raw_name, raw_entry in data.items():
        if not isinstance(raw_name, str) or not isinstance(raw_entry, dict):
            continue
        clean_name = raw_name.strip()
        if not clean_name or clean_name == NONE_CHOICE:
            continue
        cleaned[clean_name] = normalize_preset(raw_entry)

    from modules import model_dirs

    path = presets_path(data_dir=data_dir)
    parent = os.path.dirname(path) or "."
    parent = model_dirs.validate_output_dir(parent, label="presets dir", create=True).normalized
    path = os.path.join(parent, os.path.basename(path))
    payload = {"version": SCHEMA_VERSION, "presets": cleaned}

    fd, tmp_path = tempfile.mkstemp(prefix=".presets-", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return path


def list_preset_choices(data_dir=None):
    """Return dropdown choices starting with 'None' followed by sorted user preset names."""
    presets = load_presets(data_dir=data_dir)
    return [NONE_CHOICE] + sorted(presets.keys(), key=str.casefold)


def get_preset(name, data_dir=None):
    """Return a copy of the named preset dict, or None if missing or 'None'."""
    if not isinstance(name, str):
        return None
    clean = name.strip()
    if not clean or clean == NONE_CHOICE:
        return None
    entry = load_presets(data_dir=data_dir).get(clean)
    return copy.deepcopy(entry) if entry is not None else None


_preset_write_lock = threading.RLock()
_UNCHECKED = object()


def _field_values(fields):
    # Gradio updates carry visibility and choices as well as the displayed value.
    def value(field):
        val = field.get("value") if isinstance(field, dict) and field.get("__type__") == "update" else field
        return "" if val is None else val
    return [value(field) for field in fields]


def draft_fields(name, preset, fields):
    """Remember what this session actually saw, without the summary/JSON preview."""
    return [*fields, (name, preset, _field_values(fields[:-1]))]


def sync_draft(saved, selected, baseline, form, render):
    """Update a clean peer editor of the same profile, never an unrelated draft."""
    if not saved or not baseline or saved[0] != selected or baseline[0] != selected or saved[1] == baseline[1]:
        return gr.skip()
    if _field_values(form) != baseline[2]:
        gr.Warning("This preset changed elsewhere. Your edits are still here. Save under a new name or refresh.")
        return gr.skip()
    return draft_fields(selected, saved[1], render(saved[1], selected))


def upsert_preset(name, payload, data_dir=None, *, expected=_UNCHECKED):
    """Create or replace a named preset in presets.json and return the normalized dict."""
    clean = _validate_name(name)
    if not isinstance(payload, dict):
        raise ValueError("Preset payload must be a dictionary.")
    normalized = normalize_preset(payload)
    with _preset_write_lock:
        presets = load_presets(data_dir=data_dir, strict=True)
        if expected is not _UNCHECKED and presets.get(clean) != expected:
            raise RuntimeError(f"Preset '{clean}' changed since you opened it. Refresh or save under a new name.")
        presets[clean] = normalized
        save_presets(presets, data_dir=data_dir)
    return copy.deepcopy(normalized)


def _persist_active_preset(name, save_config=True):
    """Update shared.opts.reForge_preset and save config.json when allowed."""
    from modules import shared

    if "reForge_preset" not in shared.opts.data_labels:
        return False
    changed = shared.opts.set("reForge_preset", name, run_callbacks=False)
    cfg_file = getattr(shared, "config_filename", None)
    if save_config and cfg_file and not getattr(shared.cmd_opts, "freeze_settings", False):
        shared.opts.save(cfg_file)
    return changed


def rename_preset(old_name, new_name, data_dir=None):
    """Rename an existing preset cleanly without losing its settings."""
    src = _validate_name(old_name)
    dst = _validate_name(new_name)
    presets = load_presets(data_dir=data_dir, strict=True)
    if src not in presets:
        raise KeyError(f"Preset {src!r} does not exist.")
    if src != dst and dst in presets:
        raise ValueError(f"Preset {dst!r} already exists.")
    entry = presets.pop(src)
    presets[dst] = entry
    save_presets(presets, data_dir=data_dir)

    if data_dir is None:
        from modules import shared

        if getattr(shared.opts, "reForge_preset", NONE_CHOICE) == src:
            _persist_active_preset(dst, save_config=True)
    return copy.deepcopy(entry)


def delete_preset(name, data_dir=None):
    """Delete a named preset from presets.json; return True if removed."""
    if not isinstance(name, str):
        return False
    clean = name.strip()
    if not clean or clean == NONE_CHOICE:
        return False
    presets = load_presets(data_dir=data_dir, strict=True)
    if clean not in presets:
        return False
    del presets[clean]
    save_presets(presets, data_dir=data_dir)

    if data_dir is None:
        from modules import shared

        if getattr(shared.opts, "reForge_preset", NONE_CHOICE) == clean:
            _persist_active_preset(NONE_CHOICE, save_config=True)
    return True


def ensure_starter_presets(data_dir=None, only_if_missing_file=False, overwrite=False):
    """Populate starter presets without prompts, preserving existing entries unless overwrite=True."""
    path = presets_path(data_dir=data_dir)
    if only_if_missing_file and os.path.isfile(path):
        return []
    presets = load_presets(data_dir=data_dir, strict=True)
    added = []
    for name, payload in STARTER_PRESETS.items():
        if overwrite or name not in presets:
            presets[name] = normalize_preset(payload)
            added.append(name)
    if added or not os.path.isfile(path):
        save_presets(presets, data_dir=data_dir)
    return added


def resolve_checkpoint(name):
    """Resolve a checkpoint name or alias via sd_models when loaded, returning (value, ok)."""
    if not name:
        return None, False
    from modules import sd_models

    if sd_models.checkpoints_list:
        info = sd_models.get_closet_checkpoint_match(name)
        if info is None:
            return None, False
        return info.title, True
    return name, True


def resolve_text_encoder(preset):
    """Resolve sd_text_encoder or text_encoders (string or list) into an option string."""
    raw = preset.get("sd_text_encoder")
    if raw is None:
        raw = preset.get("text_encoders")
    if raw is None:
        return None

    if isinstance(raw, list):
        parts = [str(x).strip() for x in raw if x is not None and str(x).strip()]
        if not parts:
            return None
        target = parts[0] if len(parts) == 1 else " + ".join(parts)
    else:
        target = str(raw).strip()

    if not target:
        return None
    if target in ("Automatic", "None"):
        return target

    from modules import sd_text_encoder

    opts_list = getattr(sd_text_encoder, "text_encoder_options", None) or []
    for opt in opts_list:
        info = getattr(opt, "te_info", None)
        filename = getattr(info, "filename", None) if info is not None else None
        if target in (opt.label, opt.model_name, f"TE: {opt.model_name}") or (filename and os.path.basename(filename) == target):
            return opt.label

    if opts_list and ("+" in target):
        resolved = sd_text_encoder.resolve_multi_te_options(target)
        if resolved:
            return " + ".join(opt.label for opt in resolved)
        matched = sd_text_encoder.get_text_encoder_option(target)
        if matched is not None:
            return matched.label
    return target


def resolve_vae(name):
    """Resolve a VAE setting string against sd_vae.vae_dict when populated."""
    if not name:
        return None
    target = str(name).strip()
    if not target or target in ("Automatic", "auto", "None"):
        return target
    from modules import sd_vae

    vae_dict = getattr(sd_vae, "vae_dict", None) or {}
    if target in vae_dict:
        return target
    for key, path in vae_dict.items():
        if os.path.basename(str(path)) == target or os.path.basename(key) == target:
            return key
    return target


def apply_prompt_prefix(current_text, prefix):
    """Prepend prefix unless already present, preserving existing text."""
    if not prefix:
        return current_text or ""
    existing = current_text or ""
    if not existing:
        return prefix
    if existing.lstrip().startswith(prefix.strip()):
        return existing
    if prefix[-1].isspace() or existing[0].isspace() or prefix.endswith((",", "\n")):
        return f"{prefix}{existing}"
    return f"{prefix} {existing}"


def capture_from_ui(
    values=None,
    *,
    include_models=True,
    include_hires=True,
    include_shift=True,
    checkpoint=None,
    sd_text_encoder=None,
    sd_vae=None,
    **kwargs,
):
    """Build a clean preset dict from UI control values and active model options."""
    merged = {}
    if isinstance(values, dict):
        merged.update(values)
    merged.update(kwargs)

    if include_models:
        from modules import shared

        if checkpoint is not None:
            merged["checkpoint"] = checkpoint
        elif not merged.get("checkpoint") and not merged.get("sd_model_checkpoint"):
            active_ckpt = getattr(shared.opts, "sd_model_checkpoint", None)
            if isinstance(active_ckpt, str) and active_ckpt.strip():
                merged["checkpoint"] = active_ckpt.strip()

        if sd_text_encoder is not None:
            merged["sd_text_encoder"] = sd_text_encoder
        elif not merged.get("sd_text_encoder") and not merged.get("text_encoders"):
            active_te = getattr(shared.opts, "sd_text_encoder", None)
            if isinstance(active_te, str) and active_te.strip():
                merged["sd_text_encoder"] = active_te.strip()

        if sd_vae is not None:
            merged["sd_vae"] = sd_vae
        elif not merged.get("sd_vae") and not merged.get("vae"):
            active_vae = getattr(shared.opts, "sd_vae", None)
            if isinstance(active_vae, str) and active_vae.strip():
                merged["sd_vae"] = active_vae.strip()
    else:
        for model_key in ("checkpoint", "sd_model_checkpoint", "sd_text_encoder", "text_encoders", "sd_vae", "vae", "hr_checkpoint_name"):
            merged.pop(model_key, None)

    # Both generation tabs call their slider denoising_strength. A capture
    # must only restore the originating tab's slider.
    if "denoising_strength" in merged:
        key = "hr_denoising_strength" if include_hires else "img2img_denoising_strength"
        merged[key] = merged.pop("denoising_strength")
    if not include_hires:
        for key in HIRES_FIELDS:
            merged.pop(key, None)
    else:
        hr_flag = _parse_bool(merged.get("enable_hr"))
        if hr_flag is False:
            for key in HIRES_FIELDS:
                if key != "enable_hr":
                    merged.pop(key, None)

    if not include_shift:
        merged.pop("shift", None)
        merged.pop("hr_shift", None)
    else:
        shift_val = _parse_float(merged.get("shift"), minimum=0.0)
        if shift_val is None or shift_val == 0.0:
            merged.pop("shift", None)

    eff_ckpt = merged.get("checkpoint") or merged.get("sd_model_checkpoint")
    caps = preset_sampling_capabilities(eff_ckpt) if eff_ckpt else None
    if caps is not None and caps.get("known"):
        try:
            from modules_forge import recipe_ui
            fam, variant = caps.get("family"), caps.get("variant")
            rec_out = dict(merged.get("recipes") or {}) if isinstance(merged.get("recipes"), dict) else {}
            for r_name in caps.get("sigmas_recipes") or ():
                _, r_defs = recipe_ui.recipe_defaults(r_name, fam, variant)
                en_key = recipe_ui.enable_key(r_name)
                if en_key in merged and _parse_bool(merged.get(en_key)) is False:
                    rec_out[r_name] = False
                    continue
                sub = {}
                for f_rname, field in sigmas_recipe_field_specs():
                    if f_rname != r_name:
                        continue
                    in_key = recipe_ui.input_key(r_name, field.name)
                    if in_key not in merged or merged[in_key] in (None, ""):
                        continue
                    coerced = recipe_ui._coerce(field, merged[in_key])
                    if coerced != r_defs.get(field.name, field.default):
                        sub[field.name] = coerced
                if sub:
                    rec_out[r_name] = sub
            if rec_out:
                merged["recipes"] = rec_out
        except Exception:
            pass
        if caps.get("supports_ztsnr") and "ztsnr" in merged:
            z_parsed = _parse_bool(merged.get("ztsnr"))
            if z_parsed is not None and caps.get("ztsnr_default") is not None and z_parsed == caps.get("ztsnr_default"):
                merged.pop("ztsnr", None)
        if caps.get("supports_mu_by_resolution") and "mu_by_resolution" in merged and caps.get("family") is not None:
            from modules_forge import family_controls
            mu_def = family_controls.mu_default(caps["family"], caps.get("variant"))
            mu_parsed = _parse_bool(merged.get("mu_by_resolution"))
            if mu_parsed is not None and mu_def is not None and mu_parsed == bool(mu_def):
                merged.pop("mu_by_resolution", None)

    normalized = normalize_preset(merged)
    if eff_ckpt:
        prune_incompatible_schedule_fields(normalized, eff_ckpt)
    return normalized


def _apply_model_opts(preset, name):
    from modules import shared

    warnings = []
    opts_changed = {}
    targets = {}

    if "checkpoint" in preset:
        resolved_ckpt, ok = resolve_checkpoint(preset["checkpoint"])
        if ok and resolved_ckpt:
            targets["sd_model_checkpoint"] = resolved_ckpt
        else:
            warnings.append(f"Preset {name!r}: checkpoint {preset['checkpoint']!r} not found.")

    if "sd_text_encoder" in preset or "text_encoders" in preset:
        resolved_te = resolve_text_encoder(preset)
        if resolved_te:
            targets["sd_text_encoder"] = resolved_te

    if "sd_vae" in preset:
        resolved_vae = resolve_vae(preset["sd_vae"])
        if resolved_vae:
            targets["sd_vae"] = resolved_vae

    ckpt_target = targets.get("sd_model_checkpoint")
    ckpt_changing = ckpt_target is not None and getattr(shared.opts, "sd_model_checkpoint", None) != ckpt_target

    # Set TE and VAE without redundant reloads when checkpoint is also changing so checkpoint reload loads all once.
    for key in ("sd_text_encoder", "sd_vae"):
        if key not in targets or key not in shared.opts.data_labels:
            continue
        val = targets[key]
        if shared.opts.set(key, val, run_callbacks=not ckpt_changing):
            opts_changed[key] = val

    if "sd_model_checkpoint" in targets and "sd_model_checkpoint" in shared.opts.data_labels:
        if shared.opts.set("sd_model_checkpoint", targets["sd_model_checkpoint"], run_callbacks=True):
            opts_changed["sd_model_checkpoint"] = targets["sd_model_checkpoint"]

    if "reForge_preset" in shared.opts.data_labels:
        shared.opts.set("reForge_preset", name, run_callbacks=False)

    return opts_changed, warnings


def _applicable_fields_for_tab(tabname, extra_recipe_keys=()):
    if tabname == "txt2img":
        return (*ALL_TAB_FIELDS, *extra_recipe_keys)
    return (*SHARED_TAB_FIELDS, *extra_recipe_keys, "prompt", "negative_prompt")


def apply_preset(name, current_tab=None, data_dir=None, apply_opts=True, save_config=False, current_prompts=None):
    """Apply a named user preset to shared.opts and compute tab UI control updates."""
    from modules import shared

    if not isinstance(name, str) or not name.strip() or name.strip() == NONE_CHOICE:
        if apply_opts:
            _persist_active_preset(NONE_CHOICE, save_config=save_config)
        return {
            "applied": False,
            "name": NONE_CHOICE,
            "preset": None,
            "opts_changed": {},
            "updates": {},
            "tab_updates": {},
            "warnings": [],
        }

    clean_name = name.strip()
    preset = get_preset(clean_name, data_dir=data_dir)
    if preset is None:
        return {
            "applied": False,
            "name": clean_name,
            "preset": None,
            "opts_changed": {},
            "updates": {},
            "tab_updates": {},
            "warnings": [f"Preset {clean_name!r} not found."],
        }

    opts_changed = {}
    warnings = []
    if apply_opts:
        from modules.call_queue import manual_model_selection
        keys = {"sd_model_checkpoint"} if "checkpoint" in preset else set()
        if "sd_text_encoder" in preset or "text_encoders" in preset:
            keys.add("sd_text_encoder")
        if "sd_vae" in preset:
            keys.add("sd_vae")
        with manual_model_selection(keys):
            opts_changed, warnings = _apply_model_opts(preset, clean_name)
            if save_config and not getattr(shared.cmd_opts, "freeze_settings", False):
                shared.opts.save(shared.config_filename)

    updates = {}
    for field in (*SHARED_TAB_FIELDS, *HIRES_FIELDS, "denoising_strength", "img2img_denoising_strength"):
        if field in preset:
            updates[field] = preset[field]

    if any(key in updates for key in ("hr_shift", *HR_MODES)):
        base = preset.get("checkpoint") or getattr(shared.opts, "sd_model_checkpoint", None)
        caps = preset_sampling_capabilities(base, preset.get("model_type"))
        _prune_hires(updates, hires_capabilities(caps, preset.get("hr_checkpoint_name")))

    extra_recipe_keys = []
    if isinstance(preset.get("recipes"), dict):
        from modules_forge import recipe_ui
        for r_name, r_val in preset["recipes"].items():
            en_k = recipe_ui.enable_key(r_name)
            if r_val is False or r_val is None:
                updates[en_k] = False
                extra_recipe_keys.append(en_k)
            elif isinstance(r_val, dict):
                updates[en_k] = True
                extra_recipe_keys.append(en_k)
                for arg_k, arg_v in r_val.items():
                    in_k = recipe_ui.input_key(r_name, arg_k)
                    updates[in_k] = arg_v
                    extra_recipe_keys.append(in_k)

    allowed_tabs = normalize_target_tabs(preset.get("target_tabs")) if "target_tabs" in preset else None
    if current_tab:
        target_tabs = [current_tab] if (allowed_tabs is None or current_tab in allowed_tabs) else []
    else:
        base_tabs = list(tabs.keys()) if tabs else list(ALL_PRESET_TABS)
        target_tabs = [t for t in base_tabs if t in allowed_tabs] if allowed_tabs is not None else base_tabs
    tab_updates = {}
    prompts_map = current_prompts or {}

    for tabname in target_tabs:
        tab_dict = {}
        allowed = _applicable_fields_for_tab(tabname, extra_recipe_keys=extra_recipe_keys)
        for field in allowed:
            if field in ("prompt", "negative_prompt"):
                prefix_key = "prompt_prefix" if field == "prompt" else "negative_prompt_prefix"
                if prefix_key in preset:
                    existing = prompts_map.get((tabname, field), prompts_map.get(field, ""))
                    new_prompt = apply_prompt_prefix(existing, preset[prefix_key])
                    tab_dict[field] = new_prompt
                    if current_tab == tabname or field not in updates:
                        updates[field] = new_prompt
            elif field in updates and field != "hr_denoising_strength":
                tab_dict[field] = updates[field]
        if tabname in ("txt2img", "img2img"):
            # Old presets used one value for both tabs.
            key = "hr_denoising_strength" if tabname == "txt2img" else "img2img_denoising_strength"
            denoise = updates.get(key, updates.get("denoising_strength"))
            if denoise is not None:
                tab_dict["denoising_strength"] = denoise
        if tab_dict:
            tab_updates[tabname] = tab_dict

    return {
        "applied": True,
        "name": clean_name,
        "preset": preset,
        "opts_changed": opts_changed,
        "updates": updates,
        "tab_updates": tab_updates,
        "warnings": warnings,
    }


def bind_tab(tabname, components):
    """Register Gradio UI controls for txt2img or img2img."""
    tabs[tabname] = {key: comp for key, comp in components.items() if comp is not None}


def bind_script_tab(tabname, runner, **components):
    """Register a tab's controls along with its Sampler and Family builtin script controls."""
    sampler = runner.script("Sampler") if hasattr(runner, "script") else None
    family_script = runner.script("Family") if hasattr(runner, "script") else None
    family = getattr(family_script, "family", None) if family_script is not None else None
    merged = dict(components)
    if sampler is not None:
        merged.setdefault("steps", getattr(sampler, "steps", None))
        merged.setdefault("sampler_name", getattr(sampler, "sampler_name", None))
        merged.setdefault("scheduler", getattr(sampler, "scheduler", None))
    if family is not None:
        merged.setdefault("shift", getattr(family, "shift", None))
        merged.setdefault("mu_by_resolution", getattr(family, "mu_by_resolution", None))
        merged.setdefault("ztsnr", getattr(family, "ztsnr", None))
        sig_group = getattr(family, "sigmas_recipes", None)
        if sig_group is not None:
            from modules_forge import recipe_ui
            for r_name, panel in sig_group.panels.items():
                if panel.enable is not None:
                    merged.setdefault(recipe_ui.enable_key(r_name), panel.enable)
                for arg_name, (_, comp) in panel.fields.items():
                    merged.setdefault(recipe_ui.input_key(r_name, arg_name), comp)
    bind_tab(tabname, merged)


def register_editor(editor_handles):
    """Register the Presets Manager tab handles for cross-tab wiring."""
    global editor
    editor = editor_handles


def _inline_choice_lists():
    from modules import sd_models, sd_samplers, sd_schedulers, shared, shared_items

    use_short = bool(getattr(shared.opts, "sd_checkpoint_dropdown_use_short", False)) if hasattr(shared, "opts") else False
    try:
        ckpts = ["", *sd_models.checkpoint_tiles(use_short=use_short)]
    except Exception:
        ckpts = [""]
    try:
        tes = ["", *shared_items.sd_text_encoder_items()]
    except Exception:
        tes = ["", "Automatic", "None"]
    try:
        vaes = ["", *shared_items.sd_vae_items()]
    except Exception:
        vaes = ["", "Automatic", "None"]
    try:
        samplers = ["", *[x.name for x in sd_samplers.visible_samplers()]]
    except Exception:
        samplers = [""]
    try:
        schedulers = ["", *sd_schedulers.visible_scheduler_labels()]
    except Exception:
        schedulers = [""]
    upscalers = [
        "",
        *(getattr(shared, "latent_upscale_modes", None) or ()),
        *[x.name for x in (getattr(shared, "sd_upscalers", None) or ())],
    ]
    return ckpts, shared_items.module_choices(tes), shared_items.module_choices(vaes), samplers, schedulers, list(dict.fromkeys(upscalers))


def _inline_te_str(preset):
    if not preset:
        return ""
    if "sd_text_encoder" in preset:
        return preset["sd_text_encoder"]
    te_list = preset.get("text_encoders")
    if isinstance(te_list, list):
        return ", ".join(te_list)
    return str(te_list or "")


def _inline_summary_html(preset, name=None):
    if not name or name == NONE_CHOICE:
        return '<span class="preset-inline-summary">Editing new preset. Blank fields are omitted from the saved preset.</span>'
    if not preset:
        return f'<span class="preset-inline-summary">Preset <b>{html.escape(str(name))}</b> has no active overrides yet. Blank fields are omitted.</span>'
    keys = ", ".join(html.escape(k) for k in preset.keys())
    return f'<span class="preset-inline-summary"><b>Active fields in {html.escape(str(name))}:</b> {keys}. Clear any field to remove it.</span>'


# The two editors keep their existing field order, followed by the shared
# extension fields and finally the target tabs. The manager already had the
# resize and sampler controls.
EXTRA_EDITOR_FIELDS = ("model_type", "hr_denoising_strength", "hr_checkpoint_name", "hr_shift",
                       *HR_MODES, *HR_PROMPTS, "hr_same_prompts")
INLINE_EXTRA_FIELDS = (*EXTRA_EDITOR_FIELDS, "hr_resize_x", "hr_resize_y", "hr_sampler_name", "hr_scheduler")


def _hr_choices(caps, selected=None):
    from modules import sd_models, sd_schedulers
    from modules_forge import family_controls

    selected = selected or {}
    samplers, schedulers = family_controls.sampler_choices(caps.get("family"))
    schedulers = sd_schedulers.visible_scheduler_labels(schedulers, selected.get("hr_scheduler"))
    choices = {
        "hr_checkpoint_name": sd_models.checkpoint_tiles(use_short=True),
        "hr_sampler_name": samplers,
        "hr_scheduler": schedulers,
    }
    for key, items in choices.items():
        choices[key] = list(dict.fromkeys(["", HR_SELECTORS[key], *items]))
        current = selected.get(key)
        if current and current not in choices[key]:
            choices[key].append(current)
    return choices


def _hr_cap_updates(checkpoint, model_type, hr_checkpoint, *, preset=None, keep_values=False):
    """Keep base and second-pass sampling independent, including explicit inheritance."""
    p = preset or {}
    auto = preset_sampling_capabilities(checkpoint)
    base = auto if auto["known"] else preset_sampling_capabilities(None, model_type)
    caps = hires_capabilities(base, hr_checkpoint)
    choices = _hr_choices(caps, p)
    updates = {
        "model_type": gr.update(visible=not auto["known"]),
        "hr_checkpoint_name": gr.update(choices=choices["hr_checkpoint_name"], visible=base["mode"] != "native"),
        "hr_sampler_name": gr.update(choices=choices["hr_sampler_name"]),
        "hr_scheduler": gr.update(choices=choices["hr_scheduler"]),
        "hr_shift": gr.update(visible=bool(caps.get("supports_shift")), label="HR " + (caps.get("shift_label") or "Shift")),
    }
    for key in HR_MODES:
        visible = caps.get("supports_" + key[3:]) if caps["known"] else (key in p)
        updates[key] = gr.update(visible=bool(visible))

    if auto["known"] or not keep_values:
        updates["model_type"]["value"] = "Auto" if auto["known"] else model_type or "Auto"
    if not keep_values:
        for key in HR_SELECTORS:
            updates[key]["value"] = p.get(key, "")
        updates["hr_shift"]["value"] = str(p["hr_shift"]) if "hr_shift" in p and updates["hr_shift"]["visible"] else ""
        for key in HR_MODES:
            value = p.get(key) if updates[key]["visible"] else None
            updates[key]["value"] = value if value == "Use same" else _tri_mode_from_bool(value)
    return updates


def extra_editor_values(p):
    updates = _hr_cap_updates(p.get("checkpoint"), p.get("model_type"), p.get("hr_checkpoint_name"), preset=p)
    denoise = p.get("hr_denoising_strength", p.get("denoising_strength"))
    updates["hr_denoising_strength"] = "" if denoise is None else str(denoise)
    for key in ("hr_resize_x", "hr_resize_y"):
        updates[key] = str(p[key]) if key in p else ""
    same = all(p.get(key) == "" for key in HR_PROMPTS)
    updates["hr_same_prompts"] = same
    for key in HR_PROMPTS:
        updates[key] = gr.update(value=p.get(key, ""), interactive=not same)
    return updates


def split_editor_tail(values, *, inline):
    if not values:
        return {}, None
    keys = INLINE_EXTRA_FIELDS if inline else EXTRA_EDITOR_FIELDS
    # Legacy callers provide just the final target-tabs field.
    return (dict(zip(keys, values[:-1], strict=True)) if len(values) > 1 else {}), values[-1]


def _parse_denoise(value, label):
    return _inline_parse_float(value, label, maximum=1.0)


def read_hires_fields(payload, extra, checkpoint):
    if not extra:
        return
    auto = preset_sampling_capabilities(checkpoint)
    model_type = extra.get("model_type")
    if not auto["known"] and model_type and model_type != "Auto":
        payload["model_type"] = model_type
    base = auto if auto["known"] else preset_sampling_capabilities(None, model_type)
    if base["mode"] != "native" or extra.get("hr_checkpoint_name") == HR_SELECTORS["hr_checkpoint_name"]:
        payload["hr_checkpoint_name"] = extra.get("hr_checkpoint_name")
    caps = hires_capabilities(base, payload.get("hr_checkpoint_name"))
    payload["hr_denoising_strength"] = _parse_denoise(extra.get("hr_denoising_strength"), "Hires denoising strength")
    if caps.get("supports_shift") or not caps["known"]:
        payload["hr_shift"] = _inline_parse_float(extra.get("hr_shift"), "Hires shift", maximum=100)
    for key in HR_MODES:
        if not caps["known"] or caps.get("supports_" + key[3:]):
            payload[key] = extra.get(key)
    if extra.get("hr_same_prompts"):
        payload.update(dict.fromkeys(HR_PROMPTS, ""))
    elif any((extra.get(k) or "").strip() for k in HR_PROMPTS):
        for key in HR_PROMPTS:
            payload[key] = extra.get(key) or ""
    for key in ("hr_resize_x", "hr_resize_y"):
        if key in extra:
            payload[key] = _inline_parse_int(extra[key], key)
    for key in ("hr_sampler_name", "hr_scheduler"):
        if key in extra:
            payload[key] = extra[key]


def create_hires_fields(*, inline, upscalers):
    """The gear, Settings and Presets tab expose the same second-pass controls."""
    prefix = "reforge_preset_inline_" if inline else "presets_editor_"
    choices = _hr_choices({})
    controls = {}

    def row(suffix):
        return gr.Row(elem_id=prefix + suffix, elem_classes=["preset-popup-grid"] if inline else [], equal_height=False)

    def number(key, label, suffix=None, placeholder="Unchanged"):
        controls[key] = gr.Textbox(label=label, placeholder=placeholder, max_lines=1, min_width=105, elem_id=prefix + (suffix or key))

    def dropdown(key, label, items, suffix=None, default="", **kwargs):
        controls[key] = gr.Dropdown(label=label, choices=items, value=default, min_width=150, elem_id=prefix + (suffix or key), **kwargs)

    with row("hires"):
        dropdown("enable_hr", "Hires. fix", ["Unchanged", "Enabled", "Disabled"], "hr_mode" if inline else "enable_hr", "Unchanged")
        dropdown("hr_upscaler", "Hires upscaler", upscalers, allow_custom_value=True)
        number("hr_scale", "HR scale")
        number("hr_second_pass_steps", "HR steps", "hr_steps")
        number("hr_denoising_strength", "HR denoise", "hr_denoise")
    with row("hires_size"):
        number("hr_resize_x", "Resize width to")
        number("hr_resize_y", "Resize height to")
        dropdown("hr_sampler_name", "HR sampler", choices["hr_sampler_name"], "hr_sampler", allow_custom_value=True)
        dropdown("hr_scheduler", "HR scheduler", choices["hr_scheduler"], allow_custom_value=True)
    with row("hires_sampling"):
        number("hr_cfg", "HR CFG", placeholder="Unchanged (0 = same)")
        number("hr_shift", "HR Shift", placeholder="Unchanged (0 = same)")
        modes = ["Unchanged", "Use same", "Enabled", "Disabled"]
        dropdown("hr_mu_by_resolution", "HR Mu by resolution", modes, default="Unchanged", visible=False)
        dropdown("hr_ztsnr", "HR Zero Terminal SNR", modes, default="Unchanged", visible=False)
        dropdown("hr_checkpoint_name", "HR checkpoint", choices["hr_checkpoint_name"], "hr_checkpoint", allow_custom_value=True)
    with gr.Accordion("Hires prompts", open=False):
        controls["hr_same_prompts"] = gr.Checkbox(label="Use first pass prompts", value=False, elem_id=prefix + "hr_same_prompts")
        with row("hires_prompts"):
            for key, label in zip(HR_PROMPTS, ("HR prompt", "HR negative prompt")):
                controls[key] = gr.Textbox(label=label, placeholder="Unchanged", lines=2, elem_id=prefix + key)
        controls["hr_same_prompts"].input(
            fn=lambda same: [gr.update(interactive=not same) for _ in HR_PROMPTS],
            inputs=[controls["hr_same_prompts"]], outputs=[controls[key] for key in HR_PROMPTS], show_progress=False,
        )
    return controls


HR_DYNAMIC_KEYS = ("model_type", *HR_SELECTORS, "hr_shift", *HR_MODES)


def bind_schedule_fields(checkpoint, cfg, neg_prompt, base_controls, fields):
    """Update both editors from the same profile when choosing a checkpoint or a hint."""
    def update(ckpt, cfg_value, model_type="Auto", hr_checkpoint=""):
        caps = preset_sampling_capabilities(ckpt, model_type)
        base = schedule_widget_updates(ckpt, keep_values=True, caps=caps)
        hires = _hr_cap_updates(ckpt, model_type, hr_checkpoint, keep_values=True)
        return [gr.update(visible=_preset_accepts_negative(ckpt, cfg_value)), *base,
                *(hires[key] for key in HR_DYNAMIC_KEYS)]

    inputs = [checkpoint, cfg, fields["model_type"], fields["hr_checkpoint_name"]]
    outputs = [neg_prompt, *base_controls, *(fields[key] for key in HR_DYNAMIC_KEYS)]
    for component in (checkpoint, fields["model_type"], fields["hr_checkpoint_name"]):
        component.input(fn=update, inputs=inputs, outputs=outputs, show_progress=False)


def _inline_values_from_preset(preset, name="", with_choices=False):
    p = preset or {}
    hr_val = p.get("enable_hr")
    hr_mode = "Enabled" if hr_val is True else ("Disabled" if hr_val is False else "Unchanged")
    if with_choices:
        ckpts, tes, vaes, samplers, schedulers, upscalers = _inline_choice_lists()
        def _drop_upd(val, base):
            values = [choice[1] if isinstance(choice, tuple) else choice for choice in base]
            choices = list(base) if not val or val in values else [*base, (val, val) if base and isinstance(base[0], tuple) else val]
            return gr.update(value=val, choices=choices)
        ckpt_u = _drop_upd(p.get("checkpoint", ""), ckpts)
        te_u = _drop_upd(_inline_te_str(p), tes)
        vae_u = _drop_upd(p.get("sd_vae", ""), vaes)
        samp_u = _drop_upd(p.get("sampler_name", ""), samplers)
        sched_u = _drop_upd(p.get("scheduler", ""), schedulers)
        hr_up_u = _drop_upd(p.get("hr_upscaler", ""), upscalers)
    else:
        ckpt_u = p.get("checkpoint", "")
        te_u = _inline_te_str(p)
        vae_u = p.get("sd_vae", "")
        samp_u = p.get("sampler_name", "")
        sched_u = p.get("scheduler", "")
        hr_up_u = p.get("hr_upscaler", "")
    sched_updates = schedule_widget_updates(p.get("checkpoint", ""), preset=p, keep_values=False)
    extra = extra_editor_values(p)
    denoise = p.get("img2img_denoising_strength", p.get("denoising_strength"))
    return [
        "" if name == NONE_CHOICE else str(name or ""),
        ckpt_u,
        te_u,
        vae_u,
        samp_u,
        sched_u,
        "" if p.get("steps") is None else str(p.get("steps")),
        "" if p.get("cfg_scale") is None else str(p.get("cfg_scale")),
        sched_updates[0],
        "" if denoise is None else str(denoise),
        "" if p.get("width") is None else str(p.get("width")),
        "" if p.get("height") is None else str(p.get("height")),
        "" if p.get("batch_size") is None else str(p.get("batch_size")),
        hr_mode,
        hr_up_u,
        "" if p.get("hr_scale") is None else str(p.get("hr_scale")),
        "" if p.get("hr_second_pass_steps") is None else str(p.get("hr_second_pass_steps")),
        "" if p.get("hr_cfg") is None else str(p.get("hr_cfg")),
        "" if p.get("prompt_prefix") is None else str(p.get("prompt_prefix")),
        gr.update(
            value="" if p.get("negative_prompt_prefix") is None else str(p.get("negative_prompt_prefix")),
            visible=_preset_accepts_negative(p.get("checkpoint") or "", p.get("cfg_scale")),
        ),
        *sched_updates[1:],
        *(extra[key] for key in INLINE_EXTRA_FIELDS),
        target_tabs_to_ui_labels(p),
        _inline_summary_html(p, name),
    ]


def _inline_parse_int(raw, label, minimum=0):
    text = str(raw).strip() if raw is not None else ""
    if not text:
        return None
    try:
        num = float(text)
    except ValueError as exc:
        raise gr.Error(f"Invalid integer for {label}: {text!r}") from exc
    if not num.is_integer():
        raise gr.Error(f"Invalid integer for {label}: {text!r}")
    val = int(num)
    if val < minimum:
        raise gr.Error(f"{label} must be >= {minimum}")
    return val


def _inline_parse_float(raw, label, minimum=0.0, maximum=None):
    text = str(raw).strip() if raw is not None else ""
    if not text:
        return None
    try:
        val = float(text)
    except ValueError as exc:
        raise gr.Error(f"Invalid number for {label}: {text!r}") from exc
    if not math.isfinite(val) or val < minimum or (maximum is not None and val > maximum):
        bounds = f"between {minimum:g} and {maximum:g}" if maximum is not None else f"at least {minimum:g}"
        raise gr.Error(f"{label} must be {bounds}")
    return val


_INLINE_MANAGED_KEYS = (
    "checkpoint", "sd_text_encoder", "text_encoders", "sd_vae",
    "sampler_name", "scheduler", "steps", "cfg_scale", "shift", "mu_by_resolution", "ztsnr",
    *DENOISE_FIELDS, "width", "height", "batch_size", *HIRES_FIELDS,
    "model_type", "prompt_prefix", "negative_prompt_prefix", "target_tabs",
)


def _resolve_preset_family(checkpoint_name=None):
    """Resolve native model family metadata for a preset checkpoint without loading weights."""
    clean = (checkpoint_name or "").strip()
    if not clean or clean == NONE_CHOICE:
        return None
    try:
        from modules import sd_models
        from modules_forge import family_controls

        resolved_title, ok = resolve_checkpoint(clean)
        lookup_key = resolved_title if (ok and resolved_title) else clean
        info = sd_models.checkpoint_aliases.get(lookup_key) or sd_models.checkpoint_aliases.get(clean)
        if info is not None:
            return family_controls.checkpoint_family(info)
    except Exception:
        pass
    try:
        from modules_forge import family_hints

        low = os.path.basename(clean).lower()
        stem = os.path.splitext(low)[0]
        clean_low = clean.lower()
        for cls_name, spec in family_hints.HINTS.items():
            label = (spec.get("label") or "").lower()
            if cls_name.lower() in (clean_low, low, stem) or (label and label in (clean_low, low, stem)):
                fields = {"name": cls_name, "variants": None, "defaults": None, "negative_cond": None}
                fields.update(spec)
                return types.SimpleNamespace(**fields)
    except Exception:
        pass
    return None


def _preset_accepts_negative(checkpoint_name=None, cfg_raw=None):
    """Return False when the preset model zeroes negative conditioning or uses CFG <= 1.0."""
    fam = _resolve_preset_family(checkpoint_name)
    if fam is not None and getattr(fam, "negative_cond", None) == "zero":
        return False

    cfg_str = "" if cfg_raw is None else str(cfg_raw).strip()
    if cfg_str:
        try:
            cfg_val = _parse_float(cfg_str, minimum=0.0)
            if cfg_val is not None:
                return cfg_val > 1.0
        except ValueError:
            pass

    if fam is not None:
        try:
            from modules_forge import family_controls

            variant = family_controls.detect_variant(fam, checkpoint_name)
            defaults = family_controls.family_defaults(fam, variant)
            default_cfg = _parse_float(defaults.get("cfg"), minimum=0.0)
            if default_cfg is not None:
                return default_cfg > 1.0
        except Exception:
            pass
    return True


def _parse_sigmas_recipe_form_fields(existing_recipes, checkpoint_name, sigma_raw_vals, *, caps=None):
    specs = sigmas_recipe_field_specs()
    caps = caps or preset_sampling_capabilities(checkpoint_name)
    known = bool(caps.get("known"))
    allowed = set(caps.get("sigmas_recipes") or ())
    managed_recipes = {r_name for r_name, _ in specs}
    rec_out = {
        k: v for k, v in (existing_recipes or {}).items()
        if k not in managed_recipes
    }
    if not sigma_raw_vals:
        return rec_out
    by_recipe = {}
    for (r_name, field), raw in zip(specs, sigma_raw_vals):
        if known and r_name not in allowed:
            continue
        text = "" if raw is None else str(raw).strip()
        if not text:
            continue
        if field.scalar_type is float:
            try:
                val = float(text)
            except ValueError as exc:
                raise gr.Error(f"Invalid number for {field.label}: {text!r}") from exc
        elif field.scalar_type is int:
            val = _inline_parse_int(text, field.label, minimum=-10**9)
        elif field.scalar_type is bool:
            val = _parse_bool(text)
            if val is None:
                raise gr.Error(f"Invalid boolean for {field.label}: {text!r}")
        else:
            val = text
        by_recipe.setdefault(r_name, {})[field.name] = val
    rec_out.update(by_recipe)
    return rec_out


def _inline_form_to_payload(existing, checkpoint, te, vae, sampler_name, scheduler, steps, cfg_scale, shift, denoising_strength, width, height, batch_size, hr_mode, hr_upscaler, hr_scale, hr_second_pass_steps, hr_cfg, prompt_prefix="", negative_prompt_prefix="", mu_res_mode="Unchanged", ztsnr_mode="Unchanged", *extra_inline_vals):
    payload = dict(existing or {})
    prev_neg_prefix = payload.get("negative_prompt_prefix")
    prev_recipes = payload.get("recipes") if isinstance(payload.get("recipes"), dict) else {}
    prev_target_tabs = payload.get("target_tabs") if "target_tabs" in payload else None
    for key in _INLINE_MANAGED_KEYS:
        payload.pop(key, None)
    payload.pop("recipes", None)

    n_sigmas = len(sigmas_recipe_field_specs())
    sigma_raw_vals = extra_inline_vals[:n_sigmas]
    extra, target_tabs_raw = split_editor_tail(extra_inline_vals[n_sigmas:], inline=True)
    caps = preset_sampling_capabilities(checkpoint, extra.get("model_type"))
    known = bool(caps.get("known"))
    parsed_shift = _inline_parse_float(shift, "Shift", minimum=0.0) if (not known or caps.get("supports_shift")) else None

    updates = {
        "checkpoint": checkpoint,
        "sd_vae": vae,
        "sampler_name": sampler_name,
        "scheduler": scheduler,
        "steps": _inline_parse_int(steps, "Steps", minimum=1),
        "cfg_scale": _inline_parse_float(cfg_scale, "CFG Scale", minimum=0.0),
        "shift": parsed_shift,
        "img2img_denoising_strength": _parse_denoise(denoising_strength, "img2img denoising strength"),
        "width": _inline_parse_int(width, "Width", minimum=1),
        "height": _inline_parse_int(height, "Height", minimum=1),
        "batch_size": _inline_parse_int(batch_size, "Batch", minimum=1),
        "hr_upscaler": hr_upscaler,
        "hr_scale": _inline_parse_float(hr_scale, "HR scale", minimum=0.0),
        "hr_second_pass_steps": _inline_parse_int(hr_second_pass_steps, "HR steps", minimum=0),
        "hr_cfg": _inline_parse_float(hr_cfg, "HR CFG", minimum=0.0),
    }
    payload.update(updates)
    read_hires_fields(payload, extra, checkpoint)
    if not known or caps.get("supports_mu_by_resolution"):
        mu_bool = _bool_from_tri_mode(mu_res_mode)
        if mu_bool is not None:
            payload["mu_by_resolution"] = mu_bool
    if not known or caps.get("supports_ztsnr"):
        z_bool = _bool_from_tri_mode(ztsnr_mode)
        if z_bool is not None:
            payload["ztsnr"] = z_bool
    rec_map = _parse_sigmas_recipe_form_fields(prev_recipes, checkpoint, sigma_raw_vals, caps=caps)
    if rec_map:
        payload["recipes"] = rec_map
    te_text = str(te or "").strip()
    if te_text:
        if "," in te_text:
            payload["text_encoders"] = [part.strip() for part in te_text.split(",") if part.strip()]
        else:
            payload["sd_text_encoder"] = te_text
    pos_prefix = "" if prompt_prefix is None else str(prompt_prefix)
    if pos_prefix.strip():
        payload["prompt_prefix"] = pos_prefix
    if _preset_accepts_negative(checkpoint, cfg_scale):
        neg_prefix = "" if negative_prompt_prefix is None else str(negative_prompt_prefix)
        if neg_prefix.strip():
            payload["negative_prompt_prefix"] = neg_prefix
    elif isinstance(prev_neg_prefix, str) and prev_neg_prefix.strip():
        payload["negative_prompt_prefix"] = prev_neg_prefix
    if hr_mode == "Enabled":
        payload["enable_hr"] = True
    elif hr_mode == "Disabled":
        payload["enable_hr"] = False
    if target_tabs_raw is not None:
        norm_tabs = ui_labels_to_target_tabs(target_tabs_raw)
        if norm_tabs is not None:
            payload["target_tabs"] = norm_tabs
    elif prev_target_tabs is not None:
        payload["target_tabs"] = prev_target_tabs
    normalized = normalize_preset(payload)
    prune_incompatible_schedule_fields(normalized, checkpoint)
    return normalized


def create_quick_bar(*, with_editor=True):
    """Put the preset selector first in Quicksettings. The popup can render separately."""
    global quickbar
    from modules import shared, ui_components

    choices = list_preset_choices()
    current = getattr(shared.opts, "reForge_preset", NONE_CHOICE)
    if current not in choices:
        current = NONE_CHOICE

    with ui_components.FormRow(elem_id="reforge_presets_bar", variant="compact", equal_height=False) as row:
        dropdown = gr.Dropdown(
            label="Preset",
            choices=choices,
            value=current,
            allow_custom_value=False,
            elem_id="reforge_preset_select",
            min_width=100,
            scale=1,
        )
        edit_btn = ui_components.ToolButton(
            value="⚙",
            elem_id="reforge_preset_edit_btn",
            tooltip="Edit preset, reapply, refresh or save the current tab",
        )
    for comp in (dropdown, edit_btn):
        comp.do_not_save_to_config = True
    quickbar = types.SimpleNamespace(row=row, dropdown=dropdown, edit_btn=edit_btn)
    if with_editor:
        create_quick_editor()
    return quickbar


def create_quick_editor():
    """Keep the full editor and quick actions outside the Quicksettings row."""
    global quickbar
    from modules import shared

    root = gr.context.Context.root_block
    if quickbar is None or (
        root is not None
        and getattr(quickbar, "dropdown", None) is not None
        and getattr(quickbar.dropdown, "_id", None) not in root.blocks
    ):
        quickbar = types.SimpleNamespace(row=None, dropdown=None, edit_btn=None)

    choices = list_preset_choices()
    if getattr(quickbar, "dropdown", None) is not None:
        current = quickbar.dropdown.value
    else:
        current = getattr(shared.opts, "reForge_preset", NONE_CHOICE)
        if current not in choices:
            current = NONE_CHOICE
    ckpts, tes, vaes, samplers, schedulers, upscalers = _inline_choice_lists()
    # A single form is shared between the Settings panel and the gear dialog.
    with gr.Column(elem_id="reforge_preset_inline_editor", elem_classes=["popup-dialog", "preset-editor-popup"]) as inline_group:
        with gr.Row(elem_id="reforge_preset_inline_topbar", elem_classes=["preset-popup-topbar"], equal_height=False):
            inline_select = gr.Dropdown(
                label="Preset to edit", value=NONE_CHOICE, choices=choices, allow_custom_value=False,
                elem_id="reforge_preset_inline_select", min_width=180, scale=1,
            )
            with gr.Row(elem_id="reforge_preset_inline_actions", elem_classes=["preset-popup-actions"], equal_height=False):
                inline_save_btn = gr.Button("Save", variant="primary", size="sm", scale=0, min_width=80, elem_id="reforge_preset_inline_save")
                inline_save_apply_btn = gr.Button("Save & Apply", size="sm", scale=0, min_width=108, elem_id="reforge_preset_inline_save_apply")
                inline_delete_btn = gr.Button("Delete", variant="stop", size="sm", scale=0, min_width=80, elem_id="reforge_preset_inline_delete")
                inline_starters_btn = gr.Button("Add starter presets", size="sm", scale=0, min_width=142, elem_id="reforge_preset_inline_starters")
                inline_close_btn = gr.Button("Close", size="sm", scale=0, min_width=76, elem_id="reforge_preset_inline_close")

        with gr.Row(elem_id="reforge_preset_quick_actions", equal_height=False):
            apply_btn = gr.Button("Apply saved", size="sm", scale=0, min_width=80, elem_id="reforge_preset_apply",
                                  tooltip="Reapply the selected preset from disk")
            refresh_btn = gr.Button("Refresh", size="sm", scale=0, min_width=80, elem_id="reforge_preset_refresh",
                                    tooltip="Reload presets and the editor fields from disk")
            save_name = gr.Textbox(
                label="Save as",
                show_label=False,
                placeholder="Preset name (blank uses selected)",
                max_lines=1,
                elem_id="reforge_preset_save_name",
                min_width=180,
            )
            sources = [(label, key) for key, label in PRESET_TAB_SPECS if label not in shared.opts.hidden_tabs]
            active_tab = gr.Dropdown(label="Capture from", value=sources[0][1] if sources else None, choices=sources,
                                     min_width=110, scale=0, elem_id="reforge_preset_active_tab")
            save_btn = gr.Button("Save from tab", size="sm", scale=0, min_width=130, elem_id="reforge_preset_save",
                                 tooltip="Save the current tab and model settings, ignoring the editor fields below")
        status = gr.HTML(value="", elem_id="reforge_preset_status")

        with gr.Row(elem_id="reforge_preset_inline_header", elem_classes=["preset-popup-row", "preset-popup-identity"], equal_height=False):
            inline_name = gr.Textbox(
                label="Preset name",
                placeholder="Name to create or update",
                max_lines=1,
                scale=1,
                elem_id="reforge_preset_inline_name",
            )
            inline_target_tabs = gr.CheckboxGroup(
                label="Apply to tabs",
                choices=PRESET_TAB_UI_CHOICES,
                value=list(PRESET_TAB_UI_CHOICES),
                scale=1,
                elem_id="reforge_preset_inline_target_tabs",
                elem_classes=["compact-checkbox-group", "preset-popup-tabs"],
            )

        with gr.Column(elem_classes=["preset-popup-section"]):
            with gr.Row(elem_classes=["preset-popup-section-header"], equal_height=False):
                gr.HTML('<div class="preset-popup-section-title">Models</div>')
                inline_clear_models_btn = gr.Button("Clear", size="sm", scale=0, min_width=64, elem_classes=["preset-popup-clear-btn"], elem_id="reforge_preset_inline_clear_models")
            with gr.Row(elem_id="reforge_preset_inline_models", elem_classes=["preset-popup-grid"], equal_height=False):
                inline_type = gr.Dropdown(label="Model type (optional)", choices=model_type_choices(), value="Auto",
                                          elem_id="reforge_preset_inline_model_type", min_width=120)
                inline_checkpoint = gr.Dropdown(label="Checkpoint", choices=ckpts, value="", allow_custom_value=True, scale=1, min_width=160, elem_id="reforge_preset_inline_checkpoint")
                inline_te = gr.Dropdown(label="Text Encoder", choices=tes, value="", allow_custom_value=True, scale=1, min_width=160, elem_id="reforge_preset_inline_te")
                inline_vae = gr.Dropdown(label="SD VAE", choices=vaes, value="", allow_custom_value=True, scale=1, min_width=160, elem_id="reforge_preset_inline_vae")

        with gr.Column(elem_classes=["preset-popup-section"]):
            with gr.Row(elem_classes=["preset-popup-section-header"], equal_height=False):
                gr.HTML('<div class="preset-popup-section-title">Sampling &amp; Dimensions</div>')
            with gr.Row(elem_id="reforge_preset_inline_sampling", elem_classes=["preset-popup-grid"], equal_height=False):
                inline_sampler = gr.Dropdown(label="Sampler", choices=samplers, value="", allow_custom_value=True, scale=1, min_width=140, elem_id="reforge_preset_inline_sampler")
                inline_scheduler = gr.Dropdown(label="Scheduler", choices=schedulers, value="", allow_custom_value=True, scale=1, min_width=140, elem_id="reforge_preset_inline_scheduler")
                inline_steps = gr.Textbox(label="Steps", placeholder="Unchanged", max_lines=1, scale=1, min_width=120, elem_id="reforge_preset_inline_steps")
                inline_cfg = gr.Textbox(label="CFG", placeholder="Unchanged", max_lines=1, scale=1, min_width=120, elem_id="reforge_preset_inline_cfg")
            with gr.Row(elem_id="reforge_preset_inline_size", elem_classes=["preset-popup-grid"], equal_height=False):
                inline_width = gr.Textbox(label="Width", placeholder="Unchanged", max_lines=1, scale=1, min_width=120, elem_id="reforge_preset_inline_width")
                inline_height = gr.Textbox(label="Height", placeholder="Unchanged", max_lines=1, scale=1, min_width=120, elem_id="reforge_preset_inline_height")
                inline_batch = gr.Textbox(label="Batch", placeholder="Unchanged", max_lines=1, scale=1, min_width=120, elem_id="reforge_preset_inline_batch")
                inline_denoise = gr.Textbox(label="img2img denoise", placeholder="Unchanged", max_lines=1, scale=1, min_width=120, elem_id="reforge_preset_inline_denoise")
            with gr.Row(elem_id="reforge_preset_inline_schedule", elem_classes=["preset-popup-grid", "preset-popup-schedule-grid"], equal_height=False):
                inline_shift = gr.Textbox(label="Shift", placeholder="Unchanged", max_lines=1, scale=1, min_width=140, elem_id="reforge_preset_inline_shift")
                inline_mu_res = gr.Dropdown(label="Mu by resolution", choices=["Unchanged", "Enabled", "Disabled"], value="Unchanged", visible=False, allow_custom_value=False, scale=1, min_width=140, elem_id="reforge_preset_inline_mu_by_resolution")
                inline_ztsnr = gr.Dropdown(label="Zero Terminal SNR", choices=["Unchanged", "Enabled", "Disabled"], value="Unchanged", visible=False, allow_custom_value=False, scale=1, min_width=150, elem_id="reforge_preset_inline_ztsnr")
                inline_sigma_comps = [
                    gr.Textbox(label=field.label, placeholder="Unchanged", max_lines=1, visible=False, scale=1, min_width=110, elem_id=f"reforge_preset_inline_recipe_{r_name}_{field.name}")
                    for r_name, field in sigmas_recipe_field_specs()
                ]

        with gr.Column(elem_classes=["preset-popup-section"]):
            with gr.Row(elem_classes=["preset-popup-section-header"], equal_height=False):
                gr.HTML('<div class="preset-popup-section-title">Hires. fix</div>')
                inline_clear_hires_btn = gr.Button("Clear", size="sm", scale=0, min_width=64, elem_classes=["preset-popup-clear-btn"], elem_id="reforge_preset_inline_clear_hires")
            hires = create_hires_fields(inline=True, upscalers=upscalers)
            extra_fields = {"model_type": inline_type, **hires}

        with gr.Column(elem_classes=["preset-popup-section"]):
            with gr.Row(elem_classes=["preset-popup-section-header"], equal_height=False):
                gr.HTML('<div class="preset-popup-section-title">Prompt Prefixes</div>')
                inline_clear_prompts_btn = gr.Button("Clear", size="sm", scale=0, min_width=64, elem_classes=["preset-popup-clear-btn"], elem_id="reforge_preset_inline_clear_prompts")
            with gr.Row(elem_id="reforge_preset_inline_prompts", elem_classes=["preset-popup-grid", "preset-popup-prompts"], equal_height=False):
                inline_prompt = gr.Textbox(
                    label="Prompt prefix (optional)",
                    placeholder="Optional positive prompt prefix",
                    lines=2,
                    scale=1,
                    elem_id="reforge_preset_inline_prompt",
                )
                inline_neg_prompt = gr.Textbox(
                    label="Negative prompt prefix (optional)",
                    placeholder="Optional negative prompt prefix",
                    lines=2,
                    scale=1,
                    elem_id="reforge_preset_inline_neg_prompt",
                )

        with gr.Row(elem_id="reforge_preset_inline_footer", elem_classes=["preset-popup-footer"], equal_height=False):
            inline_summary = gr.HTML(value=_inline_summary_html(get_preset(current), current), elem_id="reforge_preset_inline_summary")

    inline_fields = [
        inline_name,
        inline_checkpoint,
        inline_te,
        inline_vae,
        inline_sampler,
        inline_scheduler,
        inline_steps,
        inline_cfg,
        inline_shift,
        inline_denoise,
        inline_width,
        inline_height,
        inline_batch,
        hires["enable_hr"],
        hires["hr_upscaler"],
        hires["hr_scale"],
        hires["hr_second_pass_steps"],
        hires["hr_cfg"],
        inline_prompt,
        inline_neg_prompt,
        inline_mu_res,
        inline_ztsnr,
        *inline_sigma_comps,
        *(extra_fields[key] for key in INLINE_EXTRA_FIELDS),
        inline_target_tabs,
        inline_summary,
    ]
    for comp in (
        refresh_btn, apply_btn, save_name, save_btn, status, active_tab,
        inline_group, inline_select, inline_save_btn, inline_save_apply_btn, inline_delete_btn,
        inline_starters_btn, inline_close_btn, inline_clear_models_btn,
        inline_clear_hires_btn, inline_clear_prompts_btn, *inline_fields,
    ):
        comp.do_not_save_to_config = True

    vars(quickbar).update(
        refresh_btn=refresh_btn,
        apply_btn=apply_btn,
        save_name=save_name,
        save_btn=save_btn,
        status=status,
        active_tab=active_tab,
        inline_group=inline_group,
        inline_select=inline_select,
        inline_name=inline_name,
        inline_checkpoint=inline_checkpoint,
        extra_fields=extra_fields,
        inline_cfg=inline_cfg,
        inline_shift=inline_shift,
        inline_mu_res=inline_mu_res,
        inline_ztsnr=inline_ztsnr,
        inline_sigma_comps=inline_sigma_comps,
        inline_target_tabs=inline_target_tabs,
        inline_prompt=inline_prompt,
        inline_neg_prompt=inline_neg_prompt,
        inline_save_btn=inline_save_btn,
        inline_save_apply_btn=inline_save_apply_btn,
        inline_delete_btn=inline_delete_btn,
        inline_starters_btn=inline_starters_btn,
        inline_close_btn=inline_close_btn,
        inline_clear_models_btn=inline_clear_models_btn,
        inline_clear_hires_btn=inline_clear_hires_btn,
        inline_clear_prompts_btn=inline_clear_prompts_btn,
        baseline=gr.State(None),
        inline_fields=inline_fields,
        inline_choice_fields=[inline_checkpoint, inline_te, inline_vae, inline_sampler, inline_scheduler, hires["hr_upscaler"]],
        inline_summary=inline_summary,
    )
    return quickbar


def _in_demo(demo, comp):
    return comp is not None and getattr(comp, "_id", None) in demo.blocks


def _prune_unrendered(demo):
    global quickbar, editor
    for tabname in list(tabs.keys()):
        tabs[tabname] = {k: comp for k, comp in tabs[tabname].items() if _in_demo(demo, comp)}
        if not tabs[tabname]:
            del tabs[tabname]

    if quickbar is not None:
        has_dropdown = _in_demo(demo, getattr(quickbar, "dropdown", None))
        has_inline = (
            _in_demo(demo, getattr(quickbar, "inline_group", None))
            and _in_demo(demo, getattr(quickbar, "inline_select", None))
        )
        if not has_dropdown and not has_inline:
            quickbar = None
        else:
            if not has_dropdown:
                quickbar.row = None
                quickbar.dropdown = None
                quickbar.edit_btn = None
            elif not _in_demo(demo, getattr(quickbar, "edit_btn", None)):
                quickbar.edit_btn = None

    if editor is not None and not _in_demo(demo, getattr(editor, "select", None)):
        editor = None


def _format_status(text, is_error=False):
    escaped = html.escape(text)
    cls = "preset-status preset-status-error" if is_error else "preset-status"
    return f'<span class="{cls}">{escaped}</span>'


def _gradio_return(outputs_list, values):
    return values[0] if len(outputs_list) == 1 else values


def bind_demo(demo, settings, load_hooks=None):
    """Wire quick preset bar, settings option, and Presets Manager tab onto rendered demo blocks."""
    from modules import shared
    from modules_forge import family_controls

    _prune_unrendered(demo)

    model_keys = [k for k in ("sd_model_checkpoint", "sd_text_encoder", "sd_vae") if _in_demo(demo, settings.component_dict.get(k))]
    model_comps = [settings.component_dict[k] for k in model_keys]
    text_settings_comp = settings.text_settings if _in_demo(demo, settings.text_settings) else None
    model_rev_comp = getattr(settings, "model_revision", None)
    if not _in_demo(demo, model_rev_comp):
        model_rev_comp = None

    tab_targets = [(tabname, field, comp) for tabname, comp_map in tabs.items() for field, comp in comp_map.items()]
    prompt_targets = [(tabname, field, comp) for tabname, field, comp in tab_targets if field in ("prompt", "negative_prompt")]

    qs_preset = settings.component_dict.get("reForge_preset") if _in_demo(demo, settings.component_dict.get("reForge_preset")) else None
    sync_dropdowns = []
    if quickbar is not None:
        if _in_demo(demo, getattr(quickbar, "dropdown", None)):
            sync_dropdowns.append(quickbar.dropdown)
        if _in_demo(demo, getattr(quickbar, "inline_select", None)):
            sync_dropdowns.append(quickbar.inline_select)
    if editor is not None and _in_demo(demo, editor.select):
        sync_dropdowns.append(editor.select)
    if qs_preset is not None:
        sync_dropdowns.append(qs_preset)

    def refresh_dropdown_updates(selected=None, *, editor_selected=None, draft=None):
        # The manager browses its own preset. Only Apply changes the active preset.
        choices = list_preset_choices()
        out = []
        for comp in sync_dropdowns:
            name = selected
            if editor is not None and comp is editor.select:
                name = editor_selected
            elif quickbar is not None and comp is getattr(quickbar, "inline_select", None):
                name = draft
            if name is None:
                out.append(gr.update(choices=choices))
            else:
                out.append(gr.update(choices=choices, value=name if name in choices else NONE_CHOICE))
        return out

    def refresh_from_editor(selected=None):
        # Rename/delete can change the active name even when nothing was applied.
        active = getattr(shared.opts, "reForge_preset", NONE_CHOICE)
        return refresh_dropdown_updates(active, editor_selected=selected)

    def apply_models_step(preset_name):
        if not preset_name or preset_name == NONE_CHOICE:
            apply_preset(
                NONE_CHOICE,
                apply_opts=True,
                save_config=not getattr(shared.cmd_opts, "freeze_settings", False),
            )
            out_models = [gr.update() for _ in model_keys]
            if text_settings_comp is not None:
                out_models.append(shared.opts.dumpjson())
            if model_rev_comp is not None:
                out_models.append(gr.update())
            return out_models

        from modules import ui_settings
        res = apply_preset(preset_name, apply_opts=True, save_config=not getattr(shared.cmd_opts, "freeze_settings", False))
        for warning in res["warnings"]:
            gr.Warning(warning)
        out_models = []
        for k in model_keys:
            if k in res["opts_changed"]:
                out_models.append(ui_settings.get_value_for_setting(k))
            else:
                out_models.append(gr.update())

        if text_settings_comp is not None:
            out_models.append(shared.opts.dumpjson() if res["opts_changed"] else gr.update())
        if model_rev_comp is not None:
            out_models.append(settings.next_model_revision() if res["opts_changed"] else gr.update())
        return out_models

    def apply_controls_step(preset_name, *prompt_vals):
        if not preset_name or preset_name == NONE_CHOICE:
            updates = [gr.update() for _ in tab_targets]
            status_msg = _format_status("Preset: None (unchanged)")
            return [*updates, status_msg]

        current_prompts = {(t, f): v for (t, f, _), v in zip(prompt_targets, prompt_vals, strict=True)}
        res = apply_preset(preset_name, apply_opts=False, current_prompts=current_prompts)
        if not res["applied"]:
            updates = [gr.update() for _ in tab_targets]
            return [*updates, _format_status(res["warnings"][0] if res["warnings"] else "Preset not found", is_error=True)]

        updates = []
        for tabname, field, component in tab_targets:
            tab_map = res["tab_updates"].get(tabname, {})
            if field in HR_ROWS:
                reveal = any(key in tab_map and tab_map[key] not in ("", HR_SELECTORS.get(key))
                             for key in HR_ROWS[field])
                updates.append(gr.update(visible=True) if reveal else gr.update())
            elif field in tab_map and field in HR_MODES:
                mode = tab_map[field]
                updates.append(gr.update(value=mode if mode == "Use same" else _tri_mode_from_bool(mode)))
            elif field in tab_map and field in ("scheduler", "hr_scheduler"):
                updates.append(family_controls.scheduler_update(component, tab_map[field]))
            elif field in tab_map:
                updates.append(gr.update(value=tab_map[field]))
            else:
                updates.append(gr.update())

        msg = f"Applied '{res['name']}'"
        if res.get("preset") and "target_tabs" in res["preset"]:
            labels = [PRESET_TAB_LABELS.get(t, t) for t in res["preset"]["target_tabs"]]
            msg += f" ({', '.join(labels) if labels else 'models only'})"
        if res["warnings"]:
            msg += f" ({'; '.join(res['warnings'])})"
        return [*updates, _format_status(msg, is_error=bool(res["warnings"]))]

    def wire_apply(trigger_event, name_input, status_outputs, sync_extra=()):
        model_outputs = [
            *model_comps,
            *([text_settings_comp] if text_settings_comp is not None else []),
            *([model_rev_comp] if model_rev_comp is not None else []),
        ]
        step1_outputs = [*model_outputs, *sync_dropdowns]

        def run_step1(preset_name):
            vals = apply_models_step(preset_name)
            syncs = refresh_dropdown_updates(preset_name, draft=preset_name)
            return _gradio_return(step1_outputs, [*vals, *syncs])

        dep = trigger_event(
            fn=run_step1,
            inputs=[name_input],
            outputs=step1_outputs,
            show_progress=False,
        )

        fc_in = family_controls.inputs()
        fc_out = family_controls.outputs()
        if fc_in and fc_out and all(_in_demo(demo, c) for c in fc_in + fc_out):
            dep = dep.then(
                fn=family_controls.refresh_ui,
                inputs=fc_in,
                outputs=fc_out,
                show_progress=False,
            )

        step3_outputs = [*[comp for _, _, comp in tab_targets], *status_outputs, *sync_extra]
        if step3_outputs:
            def run_step3(preset_name, *prompt_vals):
                res = apply_controls_step(preset_name, *prompt_vals)
                tab_part = res[:-1]
                status_text = res[-1]
                return _gradio_return(step3_outputs, [*tab_part, *[status_text for _ in status_outputs], *sync_extra])

            dep = dep.then(
                fn=run_step3,
                inputs=[name_input, *[comp for _, _, comp in prompt_targets]],
                outputs=step3_outputs,
                show_progress=False,
            )
        return dep

    status_targets = []
    if quickbar is not None and _in_demo(demo, getattr(quickbar, "status", None)):
        status_targets.append(quickbar.status)
    if editor is not None and _in_demo(demo, editor.status):
        status_targets.append(editor.status)

    has_quick_dropdown = quickbar is not None and _in_demo(demo, getattr(quickbar, "dropdown", None))
    has_inline_editor = (
        quickbar is not None
        and _in_demo(demo, getattr(quickbar, "inline_group", None))
        and _in_demo(demo, getattr(quickbar, "inline_select", None))
    )
    if has_quick_dropdown:
        wire_apply(quickbar.dropdown.input, quickbar.dropdown, status_targets)

    if has_inline_editor:
        inline_fields = quickbar.inline_fields
        wire_apply(quickbar.apply_btn.click, quickbar.inline_select, status_targets)

        # A failed save leaves the baseline untouched, keeping the leave warning active.
        quickbar.baseline.change(fn=None, js="() => reforgeDrafts.clear('inline')", show_progress=False)
        draft_outputs = [*inline_fields, quickbar.baseline]

        def render_inline(preset, name):
            return _inline_values_from_preset(preset, name, with_choices=True)

        def load_draft(name):
            preset = get_preset(name)
            return draft_fields(name, preset, render_inline(preset, name))

        quickbar.inline_select.change(
            fn=load_draft, inputs=[quickbar.inline_select], outputs=draft_outputs, show_progress=False,
        )

        def sync_manager_after(event):
            if editor is None:
                return
            event.success(
                fn=editor.receive_save,
                inputs=[quickbar.baseline, editor.select, editor.baseline, editor.name_box, *editor.form_fields],
                outputs=editor.form_outputs(), show_progress=False,
            )

        def refresh_quickbar(selected_name):
            preset = get_preset(selected_name)
            name = selected_name if preset is not None else NONE_CHOICE
            msg = _format_status("Presets refreshed")
            return [
                *refresh_dropdown_updates(draft=name),
                *draft_fields(name, preset, render_inline(preset, name)),
                *[msg for _ in status_targets],
            ]

        quickbar.refresh_btn.click(
            fn=refresh_quickbar,
            inputs=[quickbar.inline_select],
            outputs=[*sync_dropdowns, *draft_outputs, *status_targets],
            show_progress=False,
        )

        capture_fields = [(tabname, field, comp) for tabname, comp_map in tabs.items() for field, comp in comp_map.items() if field not in CAPTURE_EXCLUDED]
        capture_comps = [comp for _, _, comp in capture_fields]
        save_inputs = [quickbar.save_name, quickbar.inline_select, quickbar.active_tab, *capture_comps]
        save_outputs = [*sync_dropdowns, quickbar.save_name, *draft_outputs, *capture_comps, *status_targets]

        def quick_save(new_name, selected_name, active_tab, *field_values):
            def fail(message):
                unchanged = [gr.skip() for _ in [*sync_dropdowns, quickbar.save_name, *draft_outputs, *capture_comps]]
                return [*unchanged, *[_format_status(message, is_error=True) for _ in status_targets]]

            target = (new_name or "").strip()
            if not target:
                target = (selected_name or "").strip()
            if not target or target == NONE_CHOICE:
                return fail("Enter a preset name first.")
            if active_tab not in tabs:
                return fail("Open a generation tab before saving its settings.")

            raw_vals = {}
            for (tabname, field, _), val in zip(capture_fields, field_values, strict=True):
                if tabname == active_tab:
                    raw_vals[field] = val

            existing = get_preset(target)
            preset_data = capture_from_ui(
                raw_vals,
                include_models=True,
                include_hires=(active_tab == "txt2img"),
                include_shift=True,
            )
            # Keep the other tab's independent denoise or Hires settings on recapture.
            if existing:
                if "target_tabs" in existing:
                    preset_data["target_tabs"] = existing["target_tabs"]
                if active_tab == "txt2img":
                    img = existing.get("img2img_denoising_strength", existing.get("denoising_strength"))
                    if img is not None:
                        preset_data["img2img_denoising_strength"] = img
                elif active_tab == "img2img":
                    preset_data.update({k: existing[k] for k in HIRES_FIELDS if k in existing})
                    if "denoising_strength" in existing:
                        preset_data.setdefault("hr_denoising_strength", existing["denoising_strength"])
                    prune_incompatible_schedule_fields(preset_data)
            try:
                saved = upsert_preset(target, preset_data)
            except (RuntimeError, OSError) as exc:
                return fail(str(exc))

            synced_tabs = []
            sync_updates = [gr.skip() for _ in capture_fields]
            active_preset = getattr(shared.opts, "reForge_preset", NONE_CHOICE)
            if getattr(shared.opts, "preset_quick_save_sync_tabs", True) and target == active_preset:
                res = apply_preset(target, apply_opts=False)
                tab_updates = res.get("tab_updates") or {}
                synced_set = set()
                for idx, (tabname, field, comp) in enumerate(capture_fields):
                    if tabname == active_tab or field in HIRES_FIELDS or field == "denoising_strength":
                        continue
                    tab_map = tab_updates.get(tabname)
                    if not tab_map or field not in tab_map:
                        continue
                    if field in ("scheduler", "hr_scheduler"):
                        sync_updates[idx] = family_controls.scheduler_update(comp, tab_map[field])
                    else:
                        sync_updates[idx] = gr.update(value=tab_map[field])
                    synced_set.add(tabname)
                synced_tabs = [PRESET_TAB_LABELS.get(t, t) for t in ALL_PRESET_TABS if t in synced_set]

            suffix = f", synced {', '.join(synced_tabs)}" if synced_tabs else ""
            msg = _format_status(f"Saved '{target}' ({active_tab}{suffix})")
            return [
                *refresh_dropdown_updates(draft=target), "",
                *draft_fields(target, saved, render_inline(saved, target)),
                *sync_updates,
                *[msg for _ in status_targets],
            ]

        save_js = (
            "function(){ "
            f"var args = Array.from(arguments).slice(0, {len(save_inputs)}); "
            "args[2] = get_uiCurrentGenerationTab() || args[2]; "
            "return args; "
            "}"
        )
        capture_dep = quickbar.save_btn.click(
            fn=quick_save,
            _js=save_js,
            inputs=save_inputs,
            outputs=save_outputs,
            show_progress=False,
        )

        sync_manager_after(capture_dep)

        inline_edit_inputs = inline_fields[:-1]
        close_popup_js = "closePresetEditor"

        if _in_demo(demo, getattr(quickbar, "edit_btn", None)):
            def open_inline_editor(selected_name):
                # A visit to the gear must not discard edits made in Settings.
                choices = _inline_choice_lists()
                return [gr.update(choices=list_preset_choices()), *[gr.update(choices=c) for c in choices]]

            open_dep = quickbar.edit_btn.click(
                fn=open_inline_editor,
                inputs=[quickbar.inline_select],
                outputs=[quickbar.inline_select, *quickbar.inline_choice_fields],
                show_progress=False,
            )
            open_dep.then(fn=None, _js="openPresetEditor", inputs=[], outputs=[], show_progress=False)

        def sync_neg_prompt_visibility(ckpt_name, cfg_raw):
            return gr.update(visible=_preset_accepts_negative(ckpt_name, cfg_raw))

        base_controls = [quickbar.inline_shift, quickbar.inline_mu_res,
                         quickbar.inline_ztsnr, *quickbar.inline_sigma_comps]
        extras = quickbar.extra_fields
        bind_schedule_fields(quickbar.inline_checkpoint, quickbar.inline_cfg,
                             quickbar.inline_neg_prompt, base_controls, extras)
        quickbar.inline_cfg.change(
            fn=sync_neg_prompt_visibility,
            inputs=[quickbar.inline_checkpoint, quickbar.inline_cfg],
            outputs=[quickbar.inline_neg_prompt],
            show_progress=False,
        )

        quickbar.inline_close_btn.click(
            fn=None,
            _js=close_popup_js,
            inputs=[],
            outputs=[],
            show_progress=False,
        )

        def clear_inline_models(cfg_raw, hr_checkpoint):
            neg_u = gr.update(visible=_preset_accepts_negative("", cfg_raw))
            schedules = schedule_widget_updates("", keep_values=True)
            hires = _hr_cap_updates("", "Auto", hr_checkpoint, keep_values=True)
            hires["model_type"]["value"] = "Auto"
            return ["", "", "", neg_u, *schedules, *(hires[key] for key in HR_DYNAMIC_KEYS)]

        quickbar.inline_clear_models_btn.click(
            fn=clear_inline_models,
            inputs=[quickbar.inline_cfg, extras["hr_checkpoint_name"]],
            outputs=[*inline_fields[1:4], quickbar.inline_neg_prompt, *base_controls,
                     *(extras[key] for key in HR_DYNAMIC_KEYS)],
            show_progress=False,
        )

        def clear_inline_hires(checkpoint, model_type):
            empty = extra_editor_values({"checkpoint": checkpoint, "model_type": model_type})
            empty["enable_hr"] = "Unchanged"
            return [empty.get(key, "") for key in hires_keys]

        hires_keys = [key for key in extras if key != "model_type"]
        quickbar.inline_clear_hires_btn.click(
            fn=clear_inline_hires,
            inputs=[quickbar.inline_checkpoint, extras["model_type"]],
            outputs=[extras[key] for key in hires_keys],
            show_progress=False,
        )

        quickbar.inline_clear_prompts_btn.click(
            fn=lambda: ["", ""],
            inputs=[],
            outputs=inline_fields[18:20],
            show_progress=False,
        )

        def save_inline_preset(selected_name, baseline, target_name, *form_vals, applying=False):
            target = (target_name or "").strip() or (selected_name or "").strip()
            if not target or target == NONE_CHOICE:
                raise gr.Error("Enter a valid preset name (cannot be empty or 'None').")
            same = target == (selected_name or "").strip()
            existing = baseline[1] if same and baseline and baseline[0] == target else None
            payload = _inline_form_to_payload(existing, *form_vals)
            try:
                saved = upsert_preset(target, payload, expected=existing if same else _UNCHECKED)
            except (RuntimeError, OSError) as exc:
                if applying:
                    raise gr.Error(str(exc)) from exc
                msg = _format_status(str(exc), is_error=True)
                return [
                    *[gr.update() for _ in sync_dropdowns],
                    *[gr.skip() for _ in draft_outputs],
                    *[msg for _ in status_targets],
                ]
            msg = _format_status(f"Saved '{target}' ({len(saved)} fields)")
            return [
                *refresh_dropdown_updates(draft=target),
                *draft_fields(target, saved, render_inline(saved, target)),
                *[msg for _ in status_targets],
            ]

        inline_save_outputs = [*sync_dropdowns, *draft_outputs, *status_targets]
        inline_save_dep = quickbar.inline_save_btn.click(
            fn=save_inline_preset,
            inputs=[quickbar.inline_select, quickbar.baseline, *inline_edit_inputs],
            outputs=inline_save_outputs,
            show_progress=False,
        )

        sync_manager_after(inline_save_dep)
        save_apply_dep = quickbar.inline_save_apply_btn.click(
            fn=lambda *args: save_inline_preset(*args, applying=True),
            inputs=[quickbar.inline_select, quickbar.baseline, *inline_edit_inputs],
            outputs=inline_save_outputs,
            show_progress=False,
        )
        save_apply_close_dep = save_apply_dep.success(fn=None, _js=close_popup_js, inputs=[], outputs=[], show_progress=False)
        wire_apply(save_apply_close_dep.then, quickbar.inline_select, status_targets)
        sync_manager_after(save_apply_dep)

        def delete_inline_preset(selected_name, typed_name):
            target = (selected_name or "").strip()
            if not target or target == NONE_CHOICE:
                target = (typed_name or "").strip()
            if not target or target == NONE_CHOICE:
                return [
                    *refresh_dropdown_updates(),
                    *_inline_values_from_preset(None, "", with_choices=False), None,
                    *[_format_status("Select a preset to delete.", is_error=True) for _ in status_targets],
                ]
            try:
                ok = delete_preset(target)
            except (RuntimeError, OSError) as exc:
                msg = _format_status(str(exc), is_error=True)
                return [
                    *[gr.update() for _ in sync_dropdowns],
                    *[gr.skip() for _ in draft_outputs],
                    *[msg for _ in status_targets],
                ]
            msg = _format_status(f"Deleted '{target}'" if ok else f"Preset '{target}' not found.", is_error=not ok)
            return [
                *refresh_dropdown_updates(getattr(shared.opts, "reForge_preset", NONE_CHOICE), draft=NONE_CHOICE),
                *_inline_values_from_preset(None, "", with_choices=False), None,
                *[msg for _ in status_targets],
            ]

        quickbar.inline_delete_btn.click(
            fn=delete_inline_preset,
            inputs=[quickbar.inline_select, quickbar.inline_name],
            outputs=inline_save_outputs,
            show_progress=False,
        )

        def add_starters_inline():
            try:
                added = ensure_starter_presets()
            except (RuntimeError, OSError) as exc:
                msg = _format_status(str(exc), is_error=True)
                outputs = [*sync_dropdowns, *status_targets]
                return _gradio_return(outputs, [*[gr.update() for _ in sync_dropdowns], *[msg for _ in status_targets]])
            label = f"Added starter presets: {', '.join(added)}" if added else "All starter presets already exist"
            msg = _format_status(label)
            outputs = [*sync_dropdowns, *status_targets]
            return _gradio_return(outputs, [*refresh_dropdown_updates(), *[msg for _ in status_targets]])

        quickbar.inline_starters_btn.click(
            fn=add_starters_inline,
            inputs=[],
            outputs=[*sync_dropdowns, *status_targets],
            show_progress=False,
        )

    if qs_preset is not None:
        wire_apply(qs_preset.input, qs_preset, status_targets)

    if editor is not None:
        editor.baseline.change(fn=None, js="() => reforgeDrafts.clear('manager')", show_progress=False)
        wire_apply(editor.apply_btn.click, editor.select, status_targets)
        saved_event = editor.bind_demo_events(demo, tabs, sync_dropdowns, refresh_from_editor, status_targets)
        if has_inline_editor:
            saved_event.success(
                fn=lambda saved, selected, baseline, *form: sync_draft(saved, selected, baseline, form, render_inline),
                inputs=[editor.baseline, quickbar.inline_select, quickbar.baseline, *inline_fields[:-1]],
                outputs=draft_outputs, show_progress=False,
            )

    if sync_dropdowns:
        def sync_on_load():
            current = getattr(shared.opts, "reForge_preset", NONE_CHOICE)
            selected = current if current in list_preset_choices() else NONE_CHOICE
            return _gradio_return(sync_dropdowns, refresh_dropdown_updates(selected=selected, editor_selected=selected, draft=selected))

        if load_hooks is not None:
            load_hooks.append({
                "fn": sync_on_load,
                "inputs": [],
                "outputs": sync_dropdowns,
            })
        else:
            demo.load(
                fn=sync_on_load,
                inputs=[],
                outputs=sync_dropdowns,
                queue=False,
                show_progress=False,
            )
