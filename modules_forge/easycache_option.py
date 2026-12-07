from modules import shared
from modules_forge import family_hints, native_pipeline
from modules_forge.comfy_recipes import easycache as easycache_recipes

MODES = ("Off", "EasyCache", "LazyCache")

OPTION_KEYS = (
    "easycache_mode",
    "easycache_reuse_threshold",
    "easycache_start_percent",
    "easycache_end_percent",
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


def resolve(p):
    raw = getattr(p, "easycache_mode", None)
    if raw is None:
        raw = getattr(shared.opts, "easycache_mode", "Off")
    if raw is None or raw is False:
        return None
    if not isinstance(raw, str):
        raise ValueError(f"easycache_mode takes Off, EasyCache or LazyCache, not {raw!r}")
    norm = raw.strip().lower()
    if norm in ("", "off", "none"):
        return None
    if norm == "easycache":
        mode = "EasyCache"
    elif norm == "lazycache":
        mode = "LazyCache"
    else:
        raise ValueError(f"easycache_mode takes Off, EasyCache or LazyCache, not {raw!r}")

    reuse_threshold = _float_option(p, "easycache_reuse_threshold", 0.2, 0.0, 3.0)
    start_percent = _float_option(p, "easycache_start_percent", 0.15, 0.0, 1.0)
    end_percent = _float_option(p, "easycache_end_percent", 0.95, 0.0, 1.0)
    raw_verbose = getattr(p, "easycache_verbose", None)
    verbose = bool(raw_verbose if raw_verbose is not None else getattr(shared.opts, "easycache_verbose", False))
    return (mode, reuse_threshold, start_percent, end_percent, verbose)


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
    if any(raw_recipes.get(name) not in (None, False) for name in ("easycache", "lazycache")):
        return True
    if any(name in raw_recipes for name in ("easycache", "lazycache")) and getattr(p, "easycache_mode", None) is None:
        return False
    return resolve(p) is not None


def apply_option(p, unet):
    if unet is None:
        return unet
    cfg = resolve(p)
    if cfg is None:
        return unet
    mode, reuse_threshold, start_percent, end_percent, verbose = cfg
    if mode == "EasyCache":
        unet = easycache_recipes.easycache(unet, reuse_threshold, start_percent, end_percent, verbose)
    else:
        unet = easycache_recipes.lazycache(unet, reuse_threshold, start_percent, end_percent, verbose)
    extra_params = getattr(p, "extra_generation_params", None)
    if p is not None and extra_params is not None:
        extra_params["EasyCache mode"] = mode
        extra_params["EasyCache reuse threshold"] = reuse_threshold
        extra_params["EasyCache start percent"] = start_percent
        extra_params["EasyCache end percent"] = end_percent
        if verbose:
            extra_params["EasyCache verbose"] = True
    return unet


def apply_to_unet(p, unet):
    if unet is None:
        return unet
    raw_recipes = getattr(p, "recipes", None) or {}
    is_native = native_pipeline.applies(getattr(p, "sd_model", None))
    has_cache_key = any(name in raw_recipes for name in ("easycache", "lazycache"))

    if not is_native and raw_recipes:
        other_active = [
            name for name, val in raw_recipes.items()
            if name not in ("easycache", "lazycache") and val not in (None, False)
        ]
        if other_active:
            _notice(p, f"family recipes ({', '.join(other_active)}) do not apply to non-native models: skipped")

        parsed = {
            name: _parse_recipe_entry(name, raw_recipes[name])
            for name in ("easycache", "lazycache")
            if name in raw_recipes
        }
        if parsed.get("easycache") is not None and parsed.get("lazycache") is not None:
            _notice(p, "easycache and lazycache cannot run together: using easycache and skipping lazycache")
            parsed["lazycache"] = None
        for name in ("easycache", "lazycache"):
            args = parsed.get(name)
            if args is not None:
                fn = easycache_recipes.easycache if name == "easycache" else easycache_recipes.lazycache
                unet = native_pipeline.call(name, fn, unet, **args)
                extra_params = getattr(p, "extra_generation_params", None)
                if p is not None and extra_params is not None:
                    extra_params.update(native_pipeline.recipe_infotext(family_hints.RECIPES[name], name, fn, args))
                return unet
    elif is_native:
        if any(raw_recipes.get(name) not in (None, False) for name in ("easycache", "lazycache")):
            return unet

    if has_cache_key and getattr(p, "easycache_mode", None) is None:
        return unet

    return apply_option(p, unet)
