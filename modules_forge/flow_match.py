"""FlowMatch controls shared by the generation form, API and infotext."""

CURVES = {"Beta": "use_beta_sigmas", "Karras": "use_karras_sigmas", "Exponential": "use_exponential_sigmas"}
DYNAMIC = "use_dynamic_shifting"
FLAGS = (*CURVES.values(), DYNAMIC)
REFERENCES = ("klein_do_reference", "anima_do_reference")
MODES = ("Static", "Neutral (mu = 0)")


def validate(values):
    for key in (*FLAGS, *REFERENCES):
        if key in values and not isinstance(values[key], bool):
            raise ValueError(f"{key} must be a boolean")
    if sum(values.get(key, False) for key in CURVES.values()) > 1:
        raise ValueError("FlowMatch allows only one of Beta, Karras or Exponential")


def exclusive(values):
    """An explicit curve replaces a previously selected curve at the same scope."""
    validate(values)
    if any(values.get(key) for key in CURVES.values()):
        return {**dict.fromkeys(CURVES.values(), False), **values}
    return values


def apply_selection(p, prefix, curve, mode):
    if curve in ("Base", *CURVES):
        for name, key in CURVES.items():
            setattr(p, prefix + key, name == curve)
    if mode in MODES:
        setattr(p, prefix + DYNAMIC, mode == MODES[1])


def record_flow_match_options(p, flags, *, hires=False):
    extra = getattr(p, "extra_generation_params", None)
    if extra is None:
        return
    prefix = "Hires " if hires else ""
    extra[prefix + "FlowMatch curve"] = next((name for name, key in CURVES.items() if flags[key]), "Base")
    extra[prefix + "FlowMatch mode"] = MODES[int(flags[DYNAMIC])]


def read_infotext(request, params, explicit):
    overrides = getattr(request, "override_settings", None) or {}
    for prefix, label in (("", ""), ("hr_", "Hires ")):
        if prefix and not hasattr(request, "hr_" + DYNAMIC):
            continue
        curve = params.get(label + "FlowMatch curve")
        mode = params.get(label + "FlowMatch mode")
        # Pasted fields fill in missing values, never displace explicit API inputs.
        if any(prefix + key in explicit or (not prefix and key in overrides) for key in CURVES.values()):
            curve = None
        if prefix + DYNAMIC in explicit or (not prefix and DYNAMIC in overrides):
            mode = None
        apply_selection(request, prefix, curve, mode)


def validate_sampler(name, steps):
    # These samplers either discard the inner points or rebuild a Karras grid.
    if name in ("DPM fast", "DPM adaptive", "DDIM", "PLMS", "UniPC") or (name == "Restart" and steps >= 20):
        raise ValueError(f"FlowMatch needs a sampler that follows its sigma schedule. Choose Euler instead of {name}.")


def validate_schedules(request):
    """Reject known mismatches early. Runtime checks still cover deferred models."""
    from modules import sd_schedulers
    from modules_forge import family_controls, native_pipeline

    def selected(name):
        return getattr(sd_schedulers.schedulers_map.get(name), "name", None) == "flow_match"

    base = getattr(request, "scheduler", None)
    sampler = getattr(request, "sampler_name", None) or getattr(request, "sampler_index", None)
    steps = getattr(request, "steps", None) or 0
    checks = [(base, sampler, steps, None)]
    if getattr(request, "enable_hr", False):
        hr = getattr(request, "hr_scheduler", None)
        hr_sampler = getattr(request, "hr_sampler_name", None)
        checks.append((base if hr in (None, "Use same scheduler") else hr,
                       sampler if hr_sampler in (None, "Use same sampler") else hr_sampler,
                       getattr(request, "hr_second_pass_steps", None) or steps, getattr(request, "hr_checkpoint_name", None)))
    checks.append((getattr(request, "refiner_scheduler", None), getattr(request, "refiner_sampler", None) or sampler,
                   steps, getattr(request, "refiner_checkpoint", None)))
    for schedule, method, count, checkpoint in checks:
        if not selected(schedule):
            continue
        validate_sampler(method, count)
        overrides = dict(getattr(request, "override_settings", None) or {})
        if checkpoint not in (None, "", "None", "Use same checkpoint"):
            overrides["sd_model_checkpoint"] = checkpoint
        info, family, sampling = family_controls.effective(overrides)
        if sampling is not None:
            compatible = sd_schedulers.flow_match_compatible(sampling)
        elif family is not None:
            compatible = native_pipeline.flow_match_available(family)
        else:
            profile = family_controls.checkpoint_sampling_profile(info)
            compatible = not profile['known'] or profile['prediction'] == 'flow'
        if not compatible:
            raise ValueError("FlowMatch requires a standard flow or Flux model.")
