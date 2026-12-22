"""Keep a refiner's extra networks local to its sampling pass."""
import contextlib
import sys

from modules import extra_networks, shared
from modules_forge.refiner_loras import apply_rules, parse_rules


def prepare(p):
    from modules_forge import native_pipeline

    text = getattr(p, "refiner_lora_replacement", None)
    if text is None and any(getattr(p, k, None) for k in ("refiner_checkpoint", "refiner_cfg_scale", "refiner_sampler", "refiner_scheduler")):
        text = shared.opts.refiner_lora_replacement
    rules = parse_rules(text)
    reason = None
    if rules and p.disable_extra_networks:
        reason = "extra networks are disabled"
    elif rules and native_pipeline.applies(p.sd_model):
        family = p.sd_model.family
        checkpoint = getattr(p, "refiner_checkpoint_info", None)
        if getattr(p, "low_noise_expert", None) not in (None, "", "None"):
            reason = "dual experts use the expert=high and expert=low LoRA tags"
        elif family.kind != "image" or family.stages is not None:
            reason = "this pipeline has no single-model image refiner"
        elif checkpoint is not None and checkpoint != p.sd_model.sd_checkpoint_info:
            reason = "native image refinement uses the current checkpoint"
    if reason:
        native_pipeline.notice(p, f"Refiner LoRA rules skipped: {reason}")
        native_pipeline.no_effect(p, "Refiner LoRA rules")
        rules = ()
    p._refiner_lora_rules = rules
    if rules:
        p.refiner_lora_replacement = text.strip()
        if p.refiner_switch_at is None:
            p.refiner_switch_at = 0.8
        if not 0 <= p.refiner_switch_at <= 1:
            raise ValueError("Refiner switch at must be between 0 and 1")


@contextlib.contextmanager
def sampling_pass(p):
    """Defer the snapshot until the sampler actually reaches the switch."""
    if not getattr(p, "_refiner_lora_rules", ()):
        yield
        return
    with contextlib.ExitStack() as stack:
        _preserve(stack, p, "_refiner_lora_stack")
        p._refiner_lora_stack = stack
        yield


def _preserve(stack, obj, *attrs):
    missing = object()
    previous = {k: vars(obj).get(k, missing) for k in attrs}

    def restore():
        for k, v in previous.items():
            if v is missing:
                vars(obj).pop(k, None)
            else:
                setattr(obj, k, v)

    stack.callback(restore)


def _stage_data(p, catalog):
    data = (p.hr_extra_network_data if getattr(p, "is_hr_pass", False) else p.extra_network_data) or {}
    # The built-in loader normally appends this LoRA during activation. Include
    # it before evaluating rules so that -* and explicit removals work too.
    name = getattr(shared.opts, "sd_lora", "None")
    if name != "None" and name in getattr(catalog, "available_networks", {}):
        lora = extra_networks.extra_network_registry.get("lora")
        active = extra_networks.lookup_extra_networks(data).get(lora, ())
        if not any(x.items and x.items[0] == name for x in active):
            tag = extra_networks.ExtraNetworkParams([name, shared.opts.extra_networks_default_multiplier])
            data = {**data, "lora": [*data.get("lora", ()), tag]}
    return apply_rules(data, p._refiner_lora_rules)


def activate(p):
    """Run after any checkpoint switch, before encoding the second stage."""
    if p.disable_extra_networks:
        return
    if not getattr(p, "_refiner_lora_rules", ()):
        extra_networks.activate(p, p.extra_network_data)
        return

    stack = p._refiner_lora_stack
    catalog = sys.modules.get("networks")
    data = _stage_data(p, catalog)
    model = p.sd_model
    _preserve(stack, model, "forge_objects", "forge_objects_after_applying_lora", "current_lora_hash", "lora_matched_keys")
    _preserve(stack, p, "extra_network_data", "hr_extra_network_data", "_refiner_lora_active", "_lora_hook_specs",
              "_low_expert_loras", "_low_expert_hook_specs", "_low_only_lora_names", "lora_hashes", "lora_schedules",
              "c", "uc", "perp_uc", "hr_c", "hr_uc", "hr_perp_uc", "dynamic_clip_skip_sets", "dynamic_clip_skip_schedule")
    if hasattr(catalog, "loaded_networks"):
        loaded = catalog.loaded_networks
        stack.callback(loaded.__setitem__, slice(None), list(loaded))

    model.forge_objects = model.forge_objects_after_applying_lora.shallow_copy()
    p._refiner_lora_active = True
    p.extra_network_data = data
    if getattr(p, "is_hr_pass", False):
        p.hr_extra_network_data = data

    p.lora_hashes, p.lora_schedules = {}, {}
    meta = p.extra_generation_params
    keys = ("Lora hashes", "Lora schedule")
    base_info = {k: meta.pop(k) for k in keys if k in meta}
    try:
        extra_networks.activate(p, data)
    finally:
        for key in keys:
            value = meta.pop(key, None)
            if value:
                meta["Refiner " + key] = value
        meta.update(base_info)
    meta["Refiner LoRA rules"] = p.refiner_lora_replacement
    meta["Refiner switch at"] = p.refiner_switch_at
