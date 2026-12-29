from modules import shared
from modules_forge import family_hints, native_pipeline
from modules_forge.comfy_recipes import easycache as easycache_recipes

MODES = ("Off", "EasyCache", "LazyCache", "ForecastCache")
CACHE_RECIPES = ("easycache", "lazycache", "forecast_cache")

OPTION_KEYS = (
    "easycache_mode",
    "easycache_reuse_threshold",
    "easycache_start_percent",
    "easycache_end_percent",
    "easycache_max_skip",
    "easycache_verbose",
)


def _notice(p, text):
    if p is None:
        print(f"Notice: {text}")
    else:
        native_pipeline.notice(p, text)


def _float_option(p, attr, default, minimum, maximum):
    raw = getattr(p, attr, None)
    if raw is None:
        raw = getattr(shared.opts, attr, default)
    if isinstance(raw, bool):
        raise ValueError(f"{attr} takes a float between {minimum} and {maximum}, not {raw!r}")
    value = float(raw)
    if not (minimum <= value <= maximum):
        raise ValueError(f"{attr} must be between {minimum} and {maximum}, got {value!r}")
    return value


def _int_option(p, attr, default, minimum, maximum):
    raw = getattr(p, attr, None)
    if raw is None:
        raw = getattr(shared.opts, attr, default)
    if isinstance(raw, bool):
        raise ValueError(f"{attr} takes an int between {minimum} and {maximum}, not {raw!r}")
    if isinstance(raw, float):
        if not raw.is_integer():
            raise ValueError(f"{attr} takes an int between {minimum} and {maximum}, not {raw!r}")
        value = int(raw)
    else:
        value = int(raw)
    if not (minimum <= value <= maximum):
        raise ValueError(f"{attr} must be between {minimum} and {maximum}, got {value!r}")
    return value


def resolve(p):
    raw = getattr(p, "easycache_mode", None)
    if raw is None:
        raw = getattr(shared.opts, "easycache_mode", "Off")
    if raw is None or raw is False:
        return None
    if not isinstance(raw, str):
        raise ValueError(f"easycache_mode takes Off, EasyCache, LazyCache or ForecastCache, not {raw!r}")
    norm = raw.strip().lower()
    if norm in ("", "off", "none"):
        return None
    if norm == "easycache":
        mode = "EasyCache"
    elif norm == "lazycache":
        mode = "LazyCache"
    elif norm in ("forecastcache", "forecast_cache"):
        mode = "ForecastCache"
    else:
        raise ValueError(f"easycache_mode takes Off, EasyCache, LazyCache or ForecastCache, not {raw!r}")

    reuse_threshold = _float_option(p, "easycache_reuse_threshold", 0.2, 0.0, 3.0)
    start_percent = _float_option(p, "easycache_start_percent", 0.15, 0.0, 1.0)
    end_percent = _float_option(p, "easycache_end_percent", 0.95, 0.0, 1.0)
    max_skip = _int_option(p, "easycache_max_skip", 2, 1, 100)
    raw_verbose = getattr(p, "easycache_verbose", None)
    verbose = bool(raw_verbose if raw_verbose is not None else getattr(shared.opts, "easycache_verbose", False))
    return (mode, reuse_threshold, start_percent, end_percent, verbose, max_skip)


def _parse_recipe_entry(name, raw):
    if raw is None or raw is False:
        return None
    if raw is True:
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    value = family_hints.RECIPES.get(name, {}).get("value")
    if value is None:
        raise ValueError(f"recipe {name}: takes true, null or a dictionary of arguments, not {raw!r}")
    return {value: raw}


def would_apply(p):
    raw_recipes = getattr(p, "recipes", None) or {}
    if any(raw_recipes.get(name) not in (None, False) for name in CACHE_RECIPES):
        return True
    if any(name in raw_recipes for name in CACHE_RECIPES) and getattr(p, "easycache_mode", None) is None:
        return False
    return resolve(p) is not None


def _wrap_easycache_holder(holder):
    if holder is None or getattr(holder, "_reforge_reset_patched", False):
        return holder
    orig_reset = holder.reset
    orig_clone = getattr(holder, "clone", None)

    def safe_reset():
        res = orig_reset()
        holder.relative_transformation_rate = None
        if hasattr(holder, "approx_output_change_rates"):
            holder.approx_output_change_rates = []
        return res

    holder.reset = safe_reset
    if callable(orig_clone):
        def safe_clone():
            return _wrap_easycache_holder(orig_clone())
        holder.clone = safe_clone
    holder._reforge_reset_patched = True
    return holder


def _patch_easycache_unet(unet):
    if unet is None:
        return unet
    dm = getattr(getattr(unet, "model", None), "diffusion_model", None)
    if dm is not None and type(dm).__name__ == "AceMusicFlashDiT":
        from modules_forge import comfy_multigpu_patcher

        comfy_multigpu_patcher.ensure_ace_music_flash_wrapper_hook()
    topts = getattr(unet, "model_options", None) or {}
    holder = (topts.get("transformer_options") or {}).get("easycache")
    if holder is not None:
        _wrap_easycache_holder(holder)
    wrappers = getattr(unet, "wrappers", None)
    if isinstance(wrappers, dict):
        import comfy.patcher_extension

        pred_map = wrappers.get(comfy.patcher_extension.WrappersMP.PREDICT_NOISE)
        if isinstance(pred_map, dict) and "lazycache" in pred_map:
            guarded = []
            for fn in pred_map["lazycache"]:
                if getattr(fn, "_reforge_nested_guard", False):
                    guarded.append(fn)
                    continue

                def _nested_safe(executor, *args, _fn=fn, **kwargs):
                    if args and (getattr(args[0], "is_nested", False) or isinstance(args[0], (list, tuple))):
                        return executor(*args, **kwargs)
                    return _fn(executor, *args, **kwargs)

                _nested_safe._reforge_nested_guard = True
                guarded.append(_nested_safe)
            pred_map["lazycache"] = guarded
    return unet


def apply_option(p, unet):
    if unet is None:
        return unet
    cfg = resolve(p)
    if cfg is None:
        return unet
    mode, reuse_threshold, start_percent, end_percent, verbose, max_skip = cfg
    if mode == "EasyCache":
        unet = easycache_recipes.easycache(unet, reuse_threshold, start_percent, end_percent, verbose)
    elif mode == "LazyCache":
        unet = easycache_recipes.lazycache(unet, reuse_threshold, start_percent, end_percent, verbose)
    else:
        unet = easycache_recipes.forecast_cache(unet, reuse_threshold, start_percent, end_percent, max_skip)
    unet = _patch_easycache_unet(unet)
    extra_params = getattr(p, "extra_generation_params", None)
    if p is not None and extra_params is not None:
        extra_params["EasyCache mode"] = mode
        extra_params["EasyCache reuse threshold"] = reuse_threshold
        extra_params["EasyCache start percent"] = start_percent
        extra_params["EasyCache end percent"] = end_percent
        if mode == "ForecastCache":
            extra_params["ForecastCache max skip"] = max_skip
        elif verbose:
            extra_params["EasyCache verbose"] = True
    return unet


def apply_to_unet(p, unet):
    if unet is None:
        return unet
    raw_recipes = getattr(p, "recipes", None) or {}
    is_native = native_pipeline.applies(getattr(p, "sd_model", None))
    has_cache_key = any(name in raw_recipes for name in CACHE_RECIPES)

    if not is_native and raw_recipes:
        other_active = [
            name for name, val in raw_recipes.items()
            if name not in CACHE_RECIPES and val not in (None, False)
        ]
        if other_active:
            _notice(p, f"family recipes ({', '.join(other_active)}) do not apply to non-native models: skipped")

        parsed = {
            name: _parse_recipe_entry(name, raw_recipes[name])
            for name in CACHE_RECIPES
            if name in raw_recipes
        }
        active_caches = [name for name in CACHE_RECIPES if parsed.get(name) is not None]
        if len(active_caches) > 1:
            chosen_name, skipped_names = active_caches[0], active_caches[1:]
            _notice(p, f"{chosen_name} and {', '.join(skipped_names)} cannot run together: using {chosen_name} and skipping {', '.join(skipped_names)}")
            for skipped_name in skipped_names:
                parsed[skipped_name] = None
        fn_map = {
            "easycache": easycache_recipes.easycache,
            "lazycache": easycache_recipes.lazycache,
            "forecast_cache": easycache_recipes.forecast_cache,
        }
        for name in CACHE_RECIPES:
            args = parsed.get(name)
            if args is not None:
                fn = fn_map[name]
                unet = _patch_easycache_unet(native_pipeline.call(name, fn, unet, **args))
                extra_params = getattr(p, "extra_generation_params", None)
                if p is not None and extra_params is not None:
                    extra_params.update(native_pipeline.recipe_infotext(family_hints.RECIPES[name], name, fn, args))
                return unet
    elif is_native:
        if any(raw_recipes.get(name) not in (None, False) for name in CACHE_RECIPES):
            return _patch_easycache_unet(unet)

    if has_cache_key and getattr(p, "easycache_mode", None) is None:
        return unet

    return apply_option(p, unet)
