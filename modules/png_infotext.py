"""Import generation settings from PNGs without running any workflow nodes."""

import json
import re
import sys

from modules.comfy_infotext import extract_comfy
from modules.novelai_infotext import extract_novelai
from modules.swarm_infotext import extract_swarm


_INTS = {"Steps": (1, 150), "Seed": (0, 2**64 - 1), "Clip skip": (1, 12), "Hires steps": (0, 150)}
_FLOATS = {
    "CFG scale": (0, 30), "Shift": (0, 100), "Hires Shift": (0, 100),
    "Hires upscale": (1, 4), "Hires CFG Scale": (0, 30), "Denoising strength": (0, 1),
    "slg_start_percent": (0, 1), "slg_end_percent": (0, 1),
}
_WEIGHT_EXT = re.compile(r"\.(?:safetensors|sft|ckpt|pt|pth|bin|gguf|onnx)$", re.IGNORECASE)
_LORA = re.compile(r"<lora:([^:<>]+)(?=[:>])", re.IGNORECASE)


def _object(value):
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and len(value) <= 8 * 1024**2 and value.lstrip().startswith("{"):
        try:
            obj = json.loads(value)
        except (ValueError, RecursionError):
            return None
        if isinstance(obj, dict):
            return obj
    return None


def _number(value, bounds, integer=False):
    if type(value) not in (int, float, str):
        return None
    try:
        if integer and isinstance(value, float) and not value.is_integer():
            return None
        value = int(value) if integer else float(value)
        if bounds[0] <= value <= bounds[1]:
            return value
    except (ValueError, OverflowError):
        pass
    return None


def _name(value):
    if not isinstance(value, str) or len(value) > 1024 or re.search(r"[\x00-\x1f<>]", value):
        return ""
    return value.strip().replace("\\", "/").rsplit("/", 1)[-1]


def _stem(value):
    return _WEIGHT_EXT.sub("", _name(value))


def _match(name, entries):
    """Match a filename or extensionless name to one label, never by substring."""
    exact, stems = set(), set()
    key = name.casefold()
    for filename, label in entries:
        if _name(filename).casefold() == key:
            exact.add(label)
        elif _stem(filename).casefold() == key:
            stems.add(label)
    matches = exact or stems
    return next(iter(matches)) if len(matches) == 1 else None


def _sampling(fields, params, notes):
    from modules import sd_samplers, sd_samplers_kdiffusion, sd_schedulers

    # Read the live registries including extension entries such as beta57.
    samplers = {}
    for label, fn, _, options in sd_samplers_kdiffusion.samplers_k_diffusion:
        if isinstance(fn, str):
            suffix = "_" + options["solver_type"] if "solver_type" in options else ""
            samplers[fn.removeprefix("sample_") + suffix] = label
    samplers.update(sd_samplers.samplers_map)
    schedulers = {alias.casefold(): s.label for s in sd_schedulers.schedulers
                  for alias in (s.name, s.label, *(s.aliases or []))}
    schedulers["ddim_uniform"] = "DDIM"
    for key, catalog in (("Sampler", samplers), ("Schedule type", schedulers),
                         ("Hires sampler", samplers), ("Hires schedule type", schedulers)):
        name = _name(fields.get(key))
        if not name:
            continue
        value = catalog.get(name.casefold())
        if value is None:
            hint = " Enable RES4LYF for Beta 57." if name.casefold() == "beta57" else ""
            notes.append(f"Unavailable {key.lower()}: {name}.{hint}")
        else:
            params[key] = value


def _weights(fields, params, notes):
    from modules import sd_models, sd_text_encoder, sd_vae, shared

    for key in ("Model", "VAE", "Text encoder", "Hires checkpoint", "Hires upscaler"):
        name = _name(fields.get(key))
        if not name or name in ("None", "Automatic"):
            continue
        if key == "Hires checkpoint" and shared.opts.disable_weights_auto_swap:
            notes.append(f"Hires checkpoint ignored by the checkpoint paste setting: {name}.")
            continue
        if key in ("Model", "Hires checkpoint"):
            value = _match(name, ((x.filename, x.title) for x in sd_models.checkpoints_list.values()))
        elif key == "VAE":
            value = _match(name, ((v, k) for k, v in sd_vae.vae_dict.items()))
        elif key == "Text encoder":
            value = _match(name, ((x.te_info.filename, x.label) for x in sd_text_encoder.text_encoder_options
                                  if getattr(x, "te_info", None) and not x.te_info.filenames))
        else:
            names = [*shared.latent_upscale_modes, *(x.name for x in shared.sd_upscalers)]
            value = _match(_stem(name), ((n, n) for n in names))
        if key == "Model":
            params[key] = name
            if value:
                # Same key used for a native checkpoint by parse_generation_parameters.
                params["Model hash"] = value
        elif value:
            params[key] = value
        if not value:
            if key == "Hires upscaler":
                params[key] = "Latent"
                notes.append(f"Unavailable Hires upscaler: {name}. Using Latent.")
            else:
                notes.append(f"{key} not found or ambiguous: {name}. Kept current selection.")


def _with_loras(prompt, loras, notes):
    if not loras:
        return prompt
    catalog = getattr(sys.modules.get("networks"), "available_networks", {})
    existing = {_stem(name).casefold() for name in _LORA.findall(prompt)}
    by_stem = {}
    for label, entry in catalog.items():
        by_stem.setdefault(_stem(entry.filename).casefold(), []).append(label)
    parts = [prompt]
    for filename, unet, clip in loras[:128]:
        name = _stem(filename)
        unet = _number(unet, (-100, 100))
        clip = _number(clip, (-100, 100))
        if not name or ":" in name or name.casefold() in existing or unet is None or clip is None or not (unet or clip):
            continue
        matches = by_stem.get(name.casefold(), ())
        if len(matches) > 1:
            notes.append(f"Ambiguous LoRA: {name}. Skipped.")
            continue
        if not matches:
            notes.append(f"LoRA not installed: {name}. Kept the tag in the prompt.")
        tag = matches[0] if matches else name
        if re.search(r"[:<>\r\n]", tag):
            continue
        weights = f"{clip:g}" if unet == clip else f"{clip:g}:{unet:g}"
        parts.append(f"<lora:{tag}:{weights}>")
        existing.add(name.casefold())
    return " ".join(parts).strip()


def _format(fields, source, size, notes):
    from modules.infotext_utils import quote

    prompt = fields.get("Prompt")
    negative = fields.get("Negative prompt")
    prompt = _with_loras(prompt, fields.get("loras"), notes)
    params = {}
    for key, bounds in {**_INTS, **_FLOATS}.items():
        val = _number(fields.get(key), bounds, key in _INTS)
        if val is not None:
            params[key] = val

    _sampling(fields, params, notes)
    _weights(fields, params, notes)
    w, h = (_number(fields.get(k), (1, 16384), True) for k in ("Size-1", "Size-2"))
    if not (w and h):
        w, h = size
        notes.append(f"No explicit latent dimensions. Using the PNG size ({w}×{h}).")
    params["Size"] = f"{w}x{h}"
    if fields.get("slg_enabled") is True:
        params.update(slg_enabled=True, slg_mode="Simple (Uncond only)")
        for key in ("slg_double_layers", "slg_single_layers"):
            layers = fields.get(key)
            if isinstance(layers, str) and re.fullmatch(r"[\d, ]{0,256}", layers):
                params[key] = layers
    for key in ("Hires prompt", "Hires negative prompt"):
        if isinstance(fields.get(key), str) and fields[key]:
            params[key] = fields[key]
    # The standard infotext parser requires a minimum of three key/value pairs.
    params.setdefault("Clip skip", 1)
    params["PNG source"] = source
    # A blank layer list must round-trip as an explicit empty string.
    line = ", ".join(f"{k}: {quote(v)}" if v != "" else f'{k}: ""' for k, v in params.items())
    return f"{prompt}\nNegative prompt: {negative if isinstance(negative, str) else ''}\n{line}"


def _fill_missing_from_text(fields, text):
    # An exporter may know the resolved text or seed of a custom node. Only
    # supplement known fields. The saved Size can be the unscaled widget value.
    from modules.infotext_utils import _split_infotext, re_param, unquote

    positive, negative, line = _split_infotext(text, False)
    if line:
        fields.setdefault("Prompt", positive)
        fields.setdefault("Negative prompt", negative)
        for key, value in re_param.findall(line):
            if key in ("Steps", "Seed", "CFG scale", "Clip skip", "Model", "VAE", "Text encoder", "Shift"):
                fields.setdefault(key, unquote(value))


def normalize(geninfo, items, size):
    """Keep original metadata available alongside the editable, normalized infotext."""
    swarm = _object(geninfo) if isinstance(geninfo, str) and "sui_image_params" in geninfo else None
    if not swarm and "sui_image_params" in items:
        swarm = {"sui_image_params": _object(items["sui_image_params"])}
    nai_stealth = _object(geninfo) if not swarm and isinstance(geninfo, str) and '"NovelAI"' in geninfo else None
    if nai_stealth and nai_stealth.get("Software") != "NovelAI":
        nai_stealth = None
    if nai_stealth:
        items = {**{k: v for k, v in nai_stealth.items() if isinstance(v, str)}, **items}
        if isinstance(nai_stealth.get("parameters"), str) and nai_stealth["parameters"]:
            return nai_stealth["parameters"], items
    nai = items if not swarm and items.get("Software") == "NovelAI" else None
    if geninfo is not None and not isinstance(geninfo, str):
        return geninfo, items
    # Only known ComfyUI exporters may supersede an existing infotext.
    if not swarm and not nai_stealth and geninfo and not re.search(r"\b(?:engine|version):\s*ComfyUI\b", geninfo.splitlines()[-1], re.IGNORECASE):
        return geninfo, items

    graph = _object(items.get("prompt"))
    notes = []
    if swarm:
        source = "SwarmUI"
        fields = extract_swarm(swarm, graph)
    elif nai:
        source = "NovelAI"
        fields = extract_novelai(nai)
    else:
        source = "ComfyUI"
        fields = extract_comfy(graph, _object(items.get("workflow")))
        if fields and geninfo:
            _fill_missing_from_text(fields, geninfo)
    if not isinstance(fields.get("Prompt"), str):
        return geninfo, items
    text = _format(fields, source, size, notes)
    extra = {}
    if notes:
        extra["Import notes"] = "\n".join(notes)
    if geninfo and not nai_stealth:
        extra["Original parameters"] = geninfo
    return text, {**extra, **items}
