import copy
import html
import json
import os
import sys
import tempfile
import types

import gradio as gr

SCHEMA_VERSION = 1
NONE_CHOICE = "None"

MODEL_STR_FIELDS = ("checkpoint", "sd_text_encoder", "sd_vae")
SAMPLING_STR_FIELDS = ("sampler_name", "scheduler", "hr_upscaler", "hr_sampler_name", "hr_scheduler")
PROMPT_PREFIX_FIELDS = ("prompt_prefix", "negative_prompt_prefix")
POSITIVE_INT_FIELDS = ("steps", "width", "height", "batch_size")
NONNEG_INT_FIELDS = ("hr_second_pass_steps", "hr_resize_x", "hr_resize_y")
NONNEG_FLOAT_FIELDS = ("cfg_scale", "denoising_strength", "shift", "hr_scale", "hr_cfg")
BOOL_FIELDS = ("enable_hr",)

HIRES_FIELDS = (
    "enable_hr",
    "hr_upscaler",
    "hr_second_pass_steps",
    "hr_scale",
    "hr_resize_x",
    "hr_resize_y",
    "hr_cfg",
    "hr_sampler_name",
    "hr_scheduler",
)

SHARED_TAB_FIELDS = (
    "sampler_name",
    "scheduler",
    "steps",
    "cfg_scale",
    "width",
    "height",
    "batch_size",
    "denoising_strength",
    "shift",
)

ALL_TAB_FIELDS = (*SHARED_TAB_FIELDS, *HIRES_FIELDS, "prompt", "negative_prompt")

ALIAS_MAP = {
    "sd_model_checkpoint": "checkpoint",
    "vae": "sd_vae",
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
        if parsed is not None:
            out[key] = parsed

    for key in BOOL_FIELDS:
        parsed = _parse_bool(mapped.get(key))
        if parsed is not None:
            out[key] = parsed

    return out


def _validate_name(name):
    if not isinstance(name, str):
        raise ValueError("Preset name must be a string.")
    clean = name.strip()
    if not clean or clean == NONE_CHOICE:
        raise ValueError(f"Preset name cannot be empty or {NONE_CHOICE!r}.")
    return clean


def load_presets(data_dir=None):
    """Load user-defined presets from presets.json, recovering safely on corrupt/empty files."""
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
        print(f"Warning: could not load presets from {path}: {exc}", file=sys.stderr)
        return {}

    if not isinstance(raw, dict):
        print(f"Warning: ignoring invalid presets root type in {path}", file=sys.stderr)
        return {}

    entries = raw["presets"] if isinstance(raw.get("presets"), dict) and set(raw.keys()) <= {"version", "presets"} else raw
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

    path = presets_path(data_dir=data_dir)
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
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


def upsert_preset(name, payload, data_dir=None):
    """Create or replace a named preset in presets.json and return the normalized dict."""
    clean = _validate_name(name)
    if not isinstance(payload, dict):
        raise ValueError("Preset payload must be a dictionary.")
    presets = load_presets(data_dir=data_dir)
    normalized = normalize_preset(payload)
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
    presets = load_presets(data_dir=data_dir)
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
    presets = load_presets(data_dir=data_dir)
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
    presets = load_presets(data_dir=data_dir)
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
        for model_key in ("checkpoint", "sd_model_checkpoint", "sd_text_encoder", "text_encoders", "sd_vae", "vae"):
            merged.pop(model_key, None)

    if not include_hires:
        for key in HIRES_FIELDS:
            merged.pop(key, None)
    else:
        hr_flag = _parse_bool(merged.get("enable_hr"))
        if hr_flag is False:
            for key in HIRES_FIELDS:
                if key != "enable_hr":
                    merged.pop(key, None)
        elif hr_flag is True:
            for zero_omit in ("hr_resize_x", "hr_resize_y", "hr_cfg"):
                val = _parse_float(merged.get(zero_omit), minimum=0.0)
                if val is not None and val == 0.0:
                    merged.pop(zero_omit, None)

    if not include_shift:
        merged.pop("shift", None)
    else:
        shift_val = _parse_float(merged.get("shift"), minimum=0.0)
        if shift_val is None or shift_val == 0.0:
            merged.pop("shift", None)

    return normalize_preset(merged)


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


def _applicable_fields_for_tab(tabname):
    if tabname == "txt2img":
        return ALL_TAB_FIELDS
    return (*SHARED_TAB_FIELDS, "prompt", "negative_prompt")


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
        opts_changed, warnings = _apply_model_opts(preset, clean_name)
        if save_config and not getattr(shared.cmd_opts, "freeze_settings", False):
            shared.opts.save(shared.config_filename)

    updates = {}
    for field in (*SHARED_TAB_FIELDS, *HIRES_FIELDS):
        if field in preset:
            updates[field] = preset[field]

    target_tabs = [current_tab] if current_tab else (list(tabs.keys()) if tabs else ["txt2img", "img2img"])
    tab_updates = {}
    prompts_map = current_prompts or {}

    for tabname in target_tabs:
        tab_dict = {}
        allowed = _applicable_fields_for_tab(tabname)
        for field in allowed:
            if field in ("prompt", "negative_prompt"):
                prefix_key = "prompt_prefix" if field == "prompt" else "negative_prompt_prefix"
                if prefix_key in preset:
                    existing = prompts_map.get((tabname, field), prompts_map.get(field, ""))
                    new_prompt = apply_prompt_prefix(existing, preset[prefix_key])
                    tab_dict[field] = new_prompt
                    if current_tab == tabname or field not in updates:
                        updates[field] = new_prompt
            elif field in updates:
                tab_dict[field] = updates[field]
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
        schedulers = ["", *[x.label for x in sd_schedulers.schedulers]]
    except Exception:
        schedulers = [""]
    upscalers = [
        "",
        *(getattr(shared, "latent_upscale_modes", None) or ()),
        *[x.name for x in (getattr(shared, "sd_upscalers", None) or ())],
    ]
    return ckpts, tes, vaes, samplers, schedulers, list(dict.fromkeys(upscalers))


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


def _inline_values_from_preset(preset, name="", with_choices=False):
    p = preset or {}
    hr_val = p.get("enable_hr")
    hr_mode = "Enabled" if hr_val is True else ("Disabled" if hr_val is False else "Unchanged")
    if with_choices:
        ckpts, tes, vaes, samplers, schedulers, upscalers = _inline_choice_lists()
        def _drop_upd(val, base):
            choices = list(base) if not val or val in base else [*base, val]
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
    return [
        "" if name == NONE_CHOICE else str(name or ""),
        ckpt_u,
        te_u,
        vae_u,
        samp_u,
        sched_u,
        "" if p.get("steps") is None else str(p.get("steps")),
        "" if p.get("cfg_scale") is None else str(p.get("cfg_scale")),
        "" if p.get("shift") is None else str(p.get("shift")),
        "" if p.get("denoising_strength") is None else str(p.get("denoising_strength")),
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


def _inline_parse_float(raw, label, minimum=0.0):
    text = str(raw).strip() if raw is not None else ""
    if not text:
        return None
    try:
        val = float(text)
    except ValueError as exc:
        raise gr.Error(f"Invalid number for {label}: {text!r}") from exc
    if val < minimum:
        raise gr.Error(f"{label} must be >= {minimum}")
    return val


_INLINE_MANAGED_KEYS = (
    "checkpoint", "sd_text_encoder", "text_encoders", "sd_vae",
    "sampler_name", "scheduler", "steps", "cfg_scale", "shift", "denoising_strength",
    "width", "height", "batch_size", "enable_hr", "hr_upscaler", "hr_scale",
    "hr_second_pass_steps", "hr_cfg", "prompt_prefix", "negative_prompt_prefix",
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


def _inline_form_to_payload(existing, checkpoint, te, vae, sampler_name, scheduler, steps, cfg_scale, shift, denoising_strength, width, height, batch_size, hr_mode, hr_upscaler, hr_scale, hr_second_pass_steps, hr_cfg, prompt_prefix="", negative_prompt_prefix=""):
    payload = dict(existing or {})
    prev_neg_prefix = payload.get("negative_prompt_prefix")
    for key in _INLINE_MANAGED_KEYS:
        payload.pop(key, None)

    updates = {
        "checkpoint": checkpoint,
        "sd_vae": vae,
        "sampler_name": sampler_name,
        "scheduler": scheduler,
        "steps": _inline_parse_int(steps, "Steps", minimum=1),
        "cfg_scale": _inline_parse_float(cfg_scale, "CFG Scale", minimum=0.0),
        "shift": _inline_parse_float(shift, "Shift", minimum=0.0),
        "denoising_strength": _inline_parse_float(denoising_strength, "Denoising", minimum=0.0),
        "width": _inline_parse_int(width, "Width", minimum=1),
        "height": _inline_parse_int(height, "Height", minimum=1),
        "batch_size": _inline_parse_int(batch_size, "Batch", minimum=1),
        "hr_upscaler": hr_upscaler,
        "hr_scale": _inline_parse_float(hr_scale, "HR scale", minimum=0.0),
        "hr_second_pass_steps": _inline_parse_int(hr_second_pass_steps, "HR steps", minimum=0),
        "hr_cfg": _inline_parse_float(hr_cfg, "HR CFG", minimum=0.0),
    }
    payload.update(updates)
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
    return normalize_preset(payload)


def create_quick_bar():
    """Create the compact top preset selector, apply, refresh, quick-save bar, and inline editor."""
    global quickbar
    from modules import shared, ui_common, ui_components

    choices = list_preset_choices()
    current = getattr(shared.opts, "reForge_preset", NONE_CHOICE)
    if current not in choices:
        current = NONE_CHOICE

    with ui_components.FormRow(elem_id="reforge_presets_bar", variant="compact") as row:
        dropdown = gr.Dropdown(
            label="Preset",
            choices=choices,
            value=current,
            allow_custom_value=True,
            elem_id="reforge_preset_select",
            scale=3,
        )
        refresh_btn = ui_components.ToolButton(
            value=ui_common.refresh_symbol,
            elem_id="reforge_preset_refresh",
            tooltip="Refresh presets list",
        )
        apply_btn = ui_components.ToolButton(
            value="▶",
            elem_id="reforge_preset_apply",
            tooltip="Apply selected preset",
        )
        edit_btn = gr.Button(
            value="Edit preset",
            elem_id="reforge_preset_edit_btn",
            size="sm",
            scale=0,
            min_width=100,
        )
        save_name = gr.Textbox(
            label="Save as",
            show_label=False,
            placeholder="Preset name (blank = selected)",
            max_lines=1,
            elem_id="reforge_preset_save_name",
            scale=2,
        )
        save_btn = ui_components.ToolButton(
            value="💾",
            elem_id="reforge_preset_save",
            tooltip="Save current tab & model settings as preset",
        )
        status = gr.HTML(value="", elem_id="reforge_preset_status")
        active_tab = gr.Textbox(value="txt2img", visible=False, elem_id="reforge_preset_active_tab")

    ckpts, tes, vaes, samplers, schedulers, upscalers = _inline_choice_lists()
    with gr.Group(visible=False, elem_id="reforge_preset_inline_editor", elem_classes=["popup-dialog", "preset-editor-popup"]) as inline_group:
        inline_title = gr.HTML('<div class="preset-popup-title">Edit Preset</div>', elem_id="reforge_preset_inline_title")
        with ui_components.FormRow(elem_id="reforge_preset_inline_header", variant="compact"):
            inline_name = gr.Textbox(
                label="Preset name",
                placeholder="Name to create or update",
                max_lines=1,
                scale=2,
                elem_id="reforge_preset_inline_name",
            )
            inline_save_btn = gr.Button("Save", variant="primary", size="sm", scale=0, min_width=70, elem_id="reforge_preset_inline_save")
            inline_save_apply_btn = gr.Button("Save & Apply", size="sm", scale=0, min_width=100, elem_id="reforge_preset_inline_save_apply")
            inline_delete_btn = gr.Button("Delete", size="sm", scale=0, min_width=70, elem_id="reforge_preset_inline_delete")
            inline_starters_btn = gr.Button("Add starter presets", size="sm", scale=0, min_width=130, elem_id="reforge_preset_inline_starters")
            inline_close_btn = gr.Button("Close", size="sm", scale=0, min_width=70, elem_id="reforge_preset_inline_close")

        with ui_components.FormRow(elem_id="reforge_preset_inline_models", variant="compact"):
            inline_checkpoint = gr.Dropdown(label="Checkpoint", choices=ckpts, value="", allow_custom_value=True, scale=2, elem_id="reforge_preset_inline_checkpoint")
            inline_te = gr.Dropdown(label="Text Encoder", choices=tes, value="", allow_custom_value=True, scale=2, elem_id="reforge_preset_inline_te")
            inline_vae = gr.Dropdown(label="SD VAE", choices=vaes, value="", allow_custom_value=True, scale=2, elem_id="reforge_preset_inline_vae")
            inline_clear_models_btn = gr.Button("Clear models", size="sm", scale=0, min_width=105, elem_id="reforge_preset_inline_clear_models")

        with ui_components.FormRow(elem_id="reforge_preset_inline_sampling", variant="compact"):
            inline_sampler = gr.Dropdown(label="Sampler", choices=samplers, value="", allow_custom_value=True, scale=2, elem_id="reforge_preset_inline_sampler")
            inline_scheduler = gr.Dropdown(label="Scheduler", choices=schedulers, value="", allow_custom_value=True, scale=2, elem_id="reforge_preset_inline_scheduler")
            inline_steps = gr.Textbox(label="Steps", max_lines=1, scale=1, elem_id="reforge_preset_inline_steps")
            inline_cfg = gr.Textbox(label="CFG", max_lines=1, scale=1, elem_id="reforge_preset_inline_cfg")
            inline_shift = gr.Textbox(label="Shift", max_lines=1, scale=1, elem_id="reforge_preset_inline_shift")
            inline_denoise = gr.Textbox(label="Denoise", max_lines=1, scale=1, elem_id="reforge_preset_inline_denoise")

        with ui_components.FormRow(elem_id="reforge_preset_inline_size", variant="compact"):
            inline_width = gr.Textbox(label="Width", max_lines=1, scale=1, elem_id="reforge_preset_inline_width")
            inline_height = gr.Textbox(label="Height", max_lines=1, scale=1, elem_id="reforge_preset_inline_height")
            inline_batch = gr.Textbox(label="Batch", max_lines=1, scale=1, elem_id="reforge_preset_inline_batch")
            inline_hr_mode = gr.Dropdown(label="Hires fix", choices=["Unchanged", "Enabled", "Disabled"], value="Unchanged", allow_custom_value=False, scale=1, elem_id="reforge_preset_inline_hr_mode")
            inline_hr_upscaler = gr.Dropdown(label="Hires upscaler", choices=upscalers, value="", allow_custom_value=True, scale=2, elem_id="reforge_preset_inline_hr_upscaler")
            inline_hr_scale = gr.Textbox(label="HR scale", max_lines=1, scale=1, elem_id="reforge_preset_inline_hr_scale")
            inline_hr_steps = gr.Textbox(label="HR steps", max_lines=1, scale=1, elem_id="reforge_preset_inline_hr_steps")
            inline_hr_cfg = gr.Textbox(label="HR CFG", max_lines=1, scale=1, elem_id="reforge_preset_inline_hr_cfg")
            inline_clear_hires_btn = gr.Button("Clear Hires", size="sm", scale=0, min_width=95, elem_id="reforge_preset_inline_clear_hires")

        with ui_components.FormRow(elem_id="reforge_preset_inline_prompts", elem_classes=["preset-popup-prompts"], variant="compact"):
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

        with ui_components.FormRow(elem_id="reforge_preset_inline_footer", variant="compact"):
            inline_summary = gr.HTML(value=_inline_summary_html(get_preset(current), current), elem_id="reforge_preset_inline_summary")
            inline_clear_prompts_btn = gr.Button("Clear prompts", size="sm", scale=0, min_width=110, elem_id="reforge_preset_inline_clear_prompts")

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
        inline_hr_mode,
        inline_hr_upscaler,
        inline_hr_scale,
        inline_hr_steps,
        inline_hr_cfg,
        inline_prompt,
        inline_neg_prompt,
        inline_summary,
    ]
    for comp in (
        dropdown, refresh_btn, apply_btn, edit_btn, save_name, save_btn, active_tab,
        inline_group, inline_title, inline_save_btn, inline_save_apply_btn, inline_delete_btn,
        inline_starters_btn, inline_close_btn, inline_clear_models_btn,
        inline_clear_hires_btn, inline_clear_prompts_btn, *inline_fields,
    ):
        comp.do_not_save_to_config = True

    quickbar = types.SimpleNamespace(
        row=row,
        dropdown=dropdown,
        refresh_btn=refresh_btn,
        apply_btn=apply_btn,
        edit_btn=edit_btn,
        save_name=save_name,
        save_btn=save_btn,
        status=status,
        active_tab=active_tab,
        inline_group=inline_group,
        inline_title=inline_title,
        inline_name=inline_name,
        inline_checkpoint=inline_checkpoint,
        inline_cfg=inline_cfg,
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
        inline_fields=inline_fields,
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

    if quickbar is not None and not _in_demo(demo, quickbar.dropdown):
        quickbar = None

    if editor is not None and not _in_demo(demo, getattr(editor, "select", None)):
        editor = None


def _format_status(text, is_error=False):
    escaped = html.escape(text)
    cls = "preset-status preset-status-error" if is_error else "preset-status"
    return f'<span class="{cls}">{escaped}</span>'


def _gradio_return(outputs_list, values):
    return values[0] if len(outputs_list) == 1 else values


def bind_demo(demo, settings):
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
    if quickbar is not None and _in_demo(demo, quickbar.dropdown):
        sync_dropdowns.append(quickbar.dropdown)
    if editor is not None and _in_demo(demo, editor.select):
        sync_dropdowns.append(editor.select)
    if qs_preset is not None:
        sync_dropdowns.append(qs_preset)

    def refresh_dropdown_updates(selected=None):
        choices = list_preset_choices()
        out = []
        for _comp in sync_dropdowns:
            if selected is not None and selected in choices:
                out.append(gr.update(choices=choices, value=selected))
            else:
                out.append(gr.update(choices=choices))
        return out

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
        for tabname, field, _ in tab_targets:
            tab_map = res["tab_updates"].get(tabname, {})
            if field in tab_map:
                updates.append(gr.update(value=tab_map[field]))
            else:
                updates.append(gr.update())

        msg = f"Applied '{res['name']}'"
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
            syncs = refresh_dropdown_updates(preset_name if preset_name in list_preset_choices() else None)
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
                fn=family_controls.refresh,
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
    if quickbar is not None and _in_demo(demo, quickbar.status):
        status_targets.append(quickbar.status)
    if editor is not None and _in_demo(demo, editor.status):
        status_targets.append(editor.status)

    if quickbar is not None:
        wire_apply(quickbar.dropdown.input, quickbar.dropdown, status_targets)
        wire_apply(quickbar.apply_btn.click, quickbar.dropdown, status_targets)

        quickbar.refresh_btn.click(
            fn=lambda: [*refresh_dropdown_updates(), _format_status("Presets refreshed")],
            inputs=[],
            outputs=[*sync_dropdowns, *status_targets],
            show_progress=False,
        )

        capture_fields = [(tabname, field, comp) for tabname, comp_map in tabs.items() for field, comp in comp_map.items() if field not in ("prompt", "negative_prompt")]
        save_inputs = [quickbar.save_name, quickbar.dropdown, quickbar.active_tab, *[comp for _, _, comp in capture_fields]]
        save_outputs = [*sync_dropdowns, quickbar.save_name, *status_targets]

        def quick_save(new_name, selected_name, active_tab, *field_values):
            target = (new_name or "").strip()
            if not target:
                target = (selected_name or "").strip()
            if not target or target == NONE_CHOICE:
                return [*[gr.update() for _ in sync_dropdowns], gr.update(), *[_format_status("Enter a preset name first.", is_error=True) for _ in status_targets]]

            chosen_tab = active_tab if active_tab in tabs else ("txt2img" if "txt2img" in tabs else next(iter(tabs), None))
            raw_vals = {}
            for (tabname, field, _), val in zip(capture_fields, field_values, strict=True):
                if tabname == chosen_tab:
                    raw_vals[field] = val

            preset_data = capture_from_ui(
                raw_vals,
                include_models=True,
                include_hires=(chosen_tab == "txt2img"),
                include_shift=True,
            )
            upsert_preset(target, preset_data)
            _persist_active_preset(target, save_config=True)

            msg = _format_status(f"Saved '{target}'" + (f" ({chosen_tab})" if chosen_tab else ""))
            return [*refresh_dropdown_updates(selected=target), "", *[msg for _ in status_targets]]

        save_js = (
            "function(){ "
            f"var args = Array.from(arguments).slice(0, {len(save_inputs)}); "
            "var tabEl = (typeof get_uiCurrentTabContent === 'function') ? get_uiCurrentTabContent() : null; "
            "var tabId = (tabEl && tabEl.id) ? tabEl.id.replace(/^tab_/, '') : 'txt2img'; "
            "if (tabId !== 'txt2img' && tabId !== 'img2img') tabId = 'txt2img'; "
            "args[2] = tabId; "
            "return args; "
            "}"
        )
        quickbar.save_btn.click(
            fn=quick_save,
            _js=save_js,
            inputs=save_inputs,
            outputs=save_outputs,
            show_progress=False,
        )

        if _in_demo(demo, getattr(quickbar, "edit_btn", None)) and _in_demo(demo, quickbar.inline_group):
            inline_fields = quickbar.inline_fields
            inline_edit_inputs = inline_fields[:-1]

            close_popup_js = "function(){ if (typeof closePopup === 'function') closePopup(); }"
            open_popup_js = (
                "function(){"
                " if (typeof popupId === 'function') popupId('reforge_preset_inline_editor');"
                " var el = document.getElementById('reforge_preset_inline_editor') || (typeof gradioApp === 'function' ? gradioApp().getElementById('reforge_preset_inline_editor') : null);"
                " if (el) el.classList.remove('hidden');"
                "}"
            )

            def open_inline_editor(selected_name):
                clean = (selected_name or "").strip()
                preset = get_preset(clean)
                return [gr.update(visible=True), *_inline_values_from_preset(preset, clean, with_choices=True)]

            open_dep = quickbar.edit_btn.click(
                fn=open_inline_editor,
                inputs=[quickbar.dropdown],
                outputs=[quickbar.inline_group, *inline_fields],
                show_progress=False,
            )
            open_dep.then(fn=None, _js=open_popup_js, inputs=[], outputs=[], show_progress=False)

            def sync_inline_on_select(selected_name):
                clean = (selected_name or "").strip()
                preset = get_preset(clean)
                return _inline_values_from_preset(preset, clean, with_choices=True)

            quickbar.dropdown.change(
                fn=sync_inline_on_select,
                inputs=[quickbar.dropdown],
                outputs=inline_fields,
                show_progress=False,
            )

            def sync_neg_prompt_visibility(ckpt_name, cfg_raw):
                return gr.update(visible=_preset_accepts_negative(ckpt_name, cfg_raw))

            quickbar.inline_checkpoint.change(
                fn=sync_neg_prompt_visibility,
                inputs=[quickbar.inline_checkpoint, quickbar.inline_cfg],
                outputs=[quickbar.inline_neg_prompt],
                show_progress=False,
            )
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

            quickbar.inline_clear_models_btn.click(
                fn=lambda: ["", "", ""],
                inputs=[],
                outputs=inline_fields[1:4],
                show_progress=False,
            )

            quickbar.inline_clear_hires_btn.click(
                fn=lambda: ["Unchanged", "", "", "", ""],
                inputs=[],
                outputs=inline_fields[13:18],
                show_progress=False,
            )

            quickbar.inline_clear_prompts_btn.click(
                fn=lambda: ["", ""],
                inputs=[],
                outputs=inline_fields[18:20],
                show_progress=False,
            )

            def save_inline_preset(selected_name, target_name, *form_vals):
                target = (target_name or "").strip() or (selected_name or "").strip()
                if not target or target == NONE_CHOICE:
                    raise gr.Error("Enter a valid preset name (cannot be empty or 'None').")
                existing = get_preset(target) if target == (selected_name or "").strip() else None
                payload = _inline_form_to_payload(existing, *form_vals)
                saved = upsert_preset(target, payload)
                _persist_active_preset(target, save_config=True)
                msg = _format_status(f"Saved '{target}' ({len(saved)} fields)")
                return [
                    *refresh_dropdown_updates(selected=target),
                    *_inline_values_from_preset(saved, target, with_choices=True),
                    *[msg for _ in status_targets],
                ]

            inline_save_outputs = [*sync_dropdowns, *inline_fields, *status_targets]
            save_dep = quickbar.inline_save_btn.click(
                fn=save_inline_preset,
                inputs=[quickbar.dropdown, *inline_edit_inputs],
                outputs=inline_save_outputs,
                show_progress=False,
            )
            save_dep.then(fn=None, _js=close_popup_js, inputs=[], outputs=[], show_progress=False)

            save_apply_dep = quickbar.inline_save_apply_btn.click(
                fn=save_inline_preset,
                inputs=[quickbar.dropdown, *inline_edit_inputs],
                outputs=inline_save_outputs,
                show_progress=False,
            )
            save_apply_close_dep = save_apply_dep.then(fn=None, _js=close_popup_js, inputs=[], outputs=[], show_progress=False)
            wire_apply(save_apply_close_dep.then, quickbar.dropdown, status_targets)

            def delete_inline_preset(selected_name, typed_name):
                target = (selected_name or "").strip()
                if not target or target == NONE_CHOICE:
                    target = (typed_name or "").strip()
                if not target or target == NONE_CHOICE:
                    return [
                        *refresh_dropdown_updates(),
                        *_inline_values_from_preset(None, "", with_choices=False),
                        *[_format_status("Select a preset to delete.", is_error=True) for _ in status_targets],
                    ]
                ok = delete_preset(target)
                msg = _format_status(f"Deleted '{target}'" if ok else f"Preset '{target}' not found.", is_error=not ok)
                return [
                    *refresh_dropdown_updates(selected=NONE_CHOICE),
                    *_inline_values_from_preset(None, "", with_choices=False),
                    *[msg for _ in status_targets],
                ]

            quickbar.inline_delete_btn.click(
                fn=delete_inline_preset,
                inputs=[quickbar.dropdown, quickbar.inline_name],
                outputs=inline_save_outputs,
                show_progress=False,
            )

            def add_starters_inline():
                added = ensure_starter_presets()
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
        wire_apply(editor.apply_btn.click, editor.select, status_targets)
        editor.bind_demo_events(demo, tabs, sync_dropdowns, refresh_dropdown_updates, status_targets)

    if sync_dropdowns:
        def sync_on_load():
            current = getattr(shared.opts, "reForge_preset", NONE_CHOICE)
            selected = current if current in list_preset_choices() else NONE_CHOICE
            return _gradio_return(sync_dropdowns, refresh_dropdown_updates(selected=selected))

        demo.load(
            fn=sync_on_load,
            inputs=[],
            outputs=sync_dropdowns,
            queue=False,
            show_progress=False,
        )
