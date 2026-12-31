"""Extract generation settings from decoded SwarmUI PNG metadata."""

import math
import re


_FIELDS = {
    "steps": "Steps", "sampler": "Sampler", "scheduler": "Schedule type",
    "cfgscale": "CFG scale", "seed": "Seed", "width": "Size-1", "height": "Size-2",
    "sigmashift": "Shift", "clipskip": "Clip skip",
}
_REFINER_FIELDS = {
    "refinerupscale": "Hires upscale", "refinersteps": "Hires steps",
    "refinercfgscale": "Hires CFG Scale", "refinercontrolpercentage": "Denoising strength",
    "refinersampler": "Hires sampler", "refinerscheduler": "Hires schedule type",
}
_REGION = re.compile(r"<(?:segment|region|object|background)(?=[:>])", re.IGNORECASE)


def _number(value):
    try:
        number = float(value) if type(value) in (int, float, str) else None
        return number if number is not None and math.isfinite(number) else None
    except (ValueError, OverflowError):
        return None


def _text_node(graph, node_id):
    # Swarm reserves 2/3 for the base conditioning and 24/25 for the refiner.
    # Later encoders can be local to a mask, even in graphs without a base sampler.
    node = graph.get(node_id)
    if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
        return None, None
    inputs = node["inputs"]
    if node.get("class_type") == "SwarmTextEncodeAdvanced":
        return inputs.get("prompt"), inputs.get("clip")
    if node.get("class_type") == "CLIPTextEncode":
        return inputs.get("text"), inputs.get("clip")
    return None, None


def _refiner_steps(graph, steps):
    # Swarm's refiner uses a suffix of the full schedule. reForge Hires steps
    # counts only that suffix, then reconstructs the schedule using denoise.
    node = graph.get("26")
    if not isinstance(node, dict) or node.get("class_type") not in ("SwarmKSampler", "KSamplerAdvanced"):
        return steps
    inputs = node.get("inputs")
    if not isinstance(inputs, dict) or inputs.get("positive") not in (["24", 0], ["2", 0]):
        return steps
    start, total = inputs.get("start_at_step"), inputs.get("steps")
    end = inputs.get("end_at_step", total)
    if type(start) is int and type(total) is int and type(end) is int and 0 < start < total <= end and total == _number(steps):
        return total - start
    return steps


def _base_loras(graph, clip):
    # Only inspect loaders on the base encoder's CLIP chain, never segment branches.
    loaders = []
    seen = set()
    while isinstance(clip, list) and len(clip) == 2 and len(seen) < 64:
        node_id = clip[0]
        if not isinstance(node_id, str) or node_id in seen:
            break
        seen.add(node_id)
        node = graph.get(node_id)
        if not isinstance(node, dict) or node.get("class_type") != "LoraLoader":
            break
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            break
        name = inputs.get("lora_name")
        model, text = _number(inputs.get("strength_model")), _number(inputs.get("strength_clip"))
        if isinstance(name, str) and name and model is not None and text is not None:
            loaders.append((name.replace("\\", "/"), model, text))
        clip = inputs.get("clip")
    return loaders[::-1]


def _list(value):
    if isinstance(value, str):
        return [part.strip() for part in value.split(",")]
    return value if isinstance(value, list) else []


def _loras(params, files, graph, clip):
    names = _list(params.get("loras"))
    weights = _list(params.get("loraweights"))
    text_weights = _list(params.get("loratencweights"))
    graph_loras = _base_loras(graph, clip)
    if graph_loras:
        return graph_loras

    result = []
    for i, name in enumerate(names):
        if not isinstance(name, str) or not name:
            continue
        model = _number(weights[i]) if i < len(weights) else 1.0
        text = _number(text_weights[i]) if i < len(text_weights) and text_weights[i] != "" else model
        if model is not None and text is not None:
            name = name.replace("\\", "/")
            result.append((files.get(("lora", name), name), model, text))
    return result


def extract_swarm(parameters, prompt=None):
    """Return raw reForge fields. The caller validates values and resolves local assets."""
    params = parameters.get("sui_image_params") if isinstance(parameters, dict) else None
    if not isinstance(params, dict) or not params:
        return {}
    graph = prompt if isinstance(prompt, dict) else {}
    fields = {dest: params[src] for src, dest in _FIELDS.items() if src in params}
    files = {}
    for entry in _list(parameters.get("sui_models")):
        if not isinstance(entry, dict):
            continue
        key, name = entry.get("param"), entry.get("name")
        if isinstance(key, str) and isinstance(name, str):
            name = name.replace("\\", "/")
            files[key, name.rsplit(".", 1)[0]] = name

    models = {"model": "Model", "vae": "VAE"}
    for key in ("textencoder", "qwenmodel", "t5xxlmodel", "clipmodel"):
        if params.get(key):
            models[key] = "Text encoder"
            break
    prompts = [("Prompt", "prompt", "2"), ("Negative prompt", "negativeprompt", "3")]
    upscale = _number(params.get("refinerupscale"))
    refiner = params.get("refinermethod", "")
    if upscale and upscale > 1 and isinstance(refiner, str) and refiner.lower() not in ("disabled", "off", "none"):
        fields.update({dest: params[src] for src, dest in _REFINER_FIELDS.items() if src in params})
        if "Hires steps" in fields and "Denoising strength" in fields:
            fields["Hires steps"] = _refiner_steps(graph, fields["Hires steps"])
        method = params.get("refinerupscalemethod")
        if isinstance(method, str):
            fields["Hires upscaler"] = method.removeprefix("model-")
        models["refinermodel"] = "Hires checkpoint"
        prompts.extend([("Hires prompt", "refinerprompt", "24"), ("Hires negative prompt", "refinernegativeprompt", "25")])

    for key, dest in models.items():
        name = params.get(key)
        if isinstance(name, str) and name:
            name = name.replace("\\", "/")
            fields[dest] = files.get((key, name), name)

    for dest, key, node_id in prompts:
        text, clip = _text_node(graph, node_id)
        if dest == "Prompt":
            loras = _loras(params, files, graph, clip)
            if loras:
                fields["loras"] = loras
        if not isinstance(text, str):
            text = params.get(key)
        if isinstance(text, str):
            text = _REGION.split(text, 1)[0].rstrip()
            if dest.startswith("Hires ") and text == fields.get(dest.removeprefix("Hires ").capitalize()):
                continue
            fields[dest] = text
    return fields
