import logging
import os
import collections
import threading
from dataclasses import dataclass

logger = logging.getLogger(__name__)

import torch

from modules import catalog_scan, paths, shared, model_dirs, devices, script_callbacks, sd_models, extra_networks, lowvram, sd_hijack, hashes
from comfy import diffusers_convert
from modules_forge import family_ui

import glob
from copy import deepcopy


vae_path = os.path.abspath(os.path.join(paths.models_path, "VAE"))
vae_ignore_keys = {"model_ema.decay", "model_ema.num_updates"}
_CATALOG_LOCK = threading.RLock()
vae_dict = {}
_vae_realpaths = {}


base_vae = None
loaded_vae_file = None
checkpoint_info = None

checkpoints_loaded = collections.OrderedDict()


def get_loaded_vae_name():
    if loaded_vae_file is None:
        return None

    return os.path.basename(loaded_vae_file)


def get_loaded_vae_hash():
    if loaded_vae_file is None:
        return None

    from modules_forge import native_pipeline
    title = f'vae/{os.path.basename(loaded_vae_file)}' if native_pipeline.applies(sd_models.model_data.sd_model) else 'vae'
    sha256 = hashes.sha256(loaded_vae_file, title)

    return sha256[0:10] if sha256 else None


def get_base_vae(model):
    if base_vae is not None and checkpoint_info == model.sd_checkpoint_info and model:
        return base_vae
    return None


def vae_is_dynamic(model):
    patcher = getattr(getattr(getattr(model, "forge_objects", None), "vae", None), "patcher", None)
    return patcher is not None and patcher.is_dynamic()


def store_base_vae(model):
    global base_vae, checkpoint_info
    from modules_forge import forge_model
    if checkpoint_info != model.sd_checkpoint_info:
        assert not loaded_vae_file, "Trying to store non-base VAE!"
        # a dynamic VAE holds read-only file mappings: it is kept and swapped, never loaded in place
        if isinstance(model, forge_model.NativeModel) or vae_is_dynamic(model):
            base_vae = model.forge_objects.vae
        elif getattr(model, "first_stage_model", None) is not None:
            base_vae = deepcopy(model.first_stage_model.state_dict())
        else:
            base_vae = None
        checkpoint_info = model.sd_checkpoint_info


def delete_base_vae():
    global base_vae, checkpoint_info
    base_vae = None
    checkpoint_info = None


def restore_base_vae(model):
    global loaded_vae_file
    if base_vae is not None and checkpoint_info == model.sd_checkpoint_info:
        print("Restoring base VAE")
        loaded_vae_file = None
        _load_vae_dict(model, base_vae)
    delete_base_vae()
    apply_vae_reflective_padding(getattr(getattr(model, "forge_objects", None), "vae", None) or getattr(model, "first_stage_model", None))


_REFLECTIVE_VAE_NAME_TOKENS = (
    "ms-lc-eq-d-vr",
    "eq-d-vr",
    "vr_vae",
    "vr-vae",
    "vr vae",
    "pad eqb",
    "pad_eqb",
    "pad-eqb",
    "reflective",
)

_REFLECTIVE_VAE_META_TOKENS = (
    "vaeloaderpad",
    "load vae conv pad",
    "reflective_padding",
)


def _matches_reflective_vae_name(name) -> bool:
    if not isinstance(name, str) or not name:
        return False
    base = os.path.basename(name.replace("\\", "/")).lower()
    return any(token in base for token in _REFLECTIVE_VAE_NAME_TOKENS)


def _metadata_indicates_reflective_padding(obj) -> bool:
    import json

    if isinstance(obj, str):
        low = obj.lower()
        if any(token in low for token in _REFLECTIVE_VAE_META_TOKENS):
            return True
        stripped = obj.lstrip()
        if stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(stripped)
            except Exception:
                return False
            return _metadata_indicates_reflective_padding(parsed)
        return False
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("vae_name", "filename_prefix") and isinstance(v, str) and _matches_reflective_vae_name(v):
                return True
            if _metadata_indicates_reflective_padding(v):
                return True
        return False
    if isinstance(obj, (list, tuple)):
        return any(_metadata_indicates_reflective_padding(item) for item in obj)
    return False


def is_reflective_padding_vae(source_file=None, metadata=None) -> bool:
    if isinstance(metadata, dict) and _metadata_indicates_reflective_padding(metadata):
        return True
    if _matches_reflective_vae_name(source_file):
        return True
    return False


def _read_vae_safetensors_metadata(filepath):
    if not filepath or not isinstance(filepath, str):
        return {}
    if not filepath.lower().endswith((".safetensors", ".sft")) or not os.path.isfile(filepath):
        return {}
    try:
        return sd_models.read_metadata_from_safetensors(filepath) or {}
    except Exception:
        return {}


def tag_vae_source(vae_or_module, source_file=None, metadata=None):
    if vae_or_module is None:
        return
    vae_or_module._vae_source_file = source_file
    vae_or_module._vae_metadata = metadata
    first_stage = getattr(vae_or_module, "first_stage_model", None)
    if first_stage is not None and first_stage is not vae_or_module:
        first_stage._vae_source_file = source_file
        first_stage._vae_metadata = metadata


def _get_vae_source_tags(vae_or_module):
    first_stage = getattr(vae_or_module, "first_stage_model", None) if vae_or_module is not None else None
    for obj in (first_stage, vae_or_module):
        if obj is not None and ("_vae_source_file" in getattr(obj, "__dict__", {}) or "_vae_metadata" in getattr(obj, "__dict__", {})):
            return getattr(obj, "_vae_source_file", None), getattr(obj, "_vae_metadata", None), True
    return None, None, False


def resolve_vae_reflective_padding(vae_or_module=None) -> bool:
    mode = getattr(shared.opts, "reflective_padding_vae_sd", "Automatic")
    if mode in ("Enabled", True):
        return True
    if mode in ("Disabled", False):
        return False
    src, meta, has_tag = _get_vae_source_tags(vae_or_module)
    if not has_tag or (src is None and not meta and loaded_vae_file):
        src = loaded_vae_file
        meta = _read_vae_safetensors_metadata(loaded_vae_file) if loaded_vae_file else None
    return is_reflective_padding_vae(source_file=src, metadata=meta)


def apply_vae_reflective_padding(vae_or_module, enabled=None):
    import torch

    if vae_or_module is None:
        return
    first_stage = getattr(vae_or_module, "first_stage_model", vae_or_module)
    if first_stage is None or not hasattr(first_stage, "modules"):
        return
    explicit = enabled is not None
    if not explicit:
        enabled = resolve_vae_reflective_padding(vae_or_module)
    else:
        enabled = bool(enabled)
    first_stage._reflective_padding_explicit = explicit
    if "_reflective_padding_enabled" in getattr(first_stage, "__dict__", {}) and first_stage._reflective_padding_enabled == enabled:
        return
    for module in first_stage.modules():
        if isinstance(module, torch.nn.Conv2d):
            if isinstance(module.padding, str):
                continue
            pad_h, pad_w = module.padding if isinstance(module.padding, tuple) else (module.padding, module.padding)
            if pad_h > 0 or pad_w > 0:
                if not hasattr(module, "_orig_padding_mode"):
                    module._orig_padding_mode = module.padding_mode
                module.padding_mode = "reflect" if enabled else module._orig_padding_mode
    first_stage._reflective_padding_enabled = enabled


def is_vae_reflective_padding_active(model) -> bool:
    if model is None:
        return False
    vae = getattr(getattr(model, "forge_objects", None), "vae", None)
    first_stage = getattr(vae, "first_stage_model", None) if vae is not None else None
    if first_stage is None:
        first_stage = getattr(model, "first_stage_model", None)
    target = vae if vae is not None else first_stage
    if target is None:
        return False
    if first_stage is not None and getattr(first_stage, "_reflective_padding_explicit", False):
        return bool(getattr(first_stage, "_reflective_padding_enabled", False))
    if first_stage is not None and hasattr(first_stage, "modules"):
        apply_vae_reflective_padding(target)
        return bool(getattr(first_stage, "_reflective_padding_enabled", False))
    if first_stage is not None and "_reflective_padding_enabled" in getattr(first_stage, "__dict__", {}):
        return bool(first_stage._reflective_padding_enabled)
    return resolve_vae_reflective_padding(target)


def refresh_vae_reflective_padding(model=None):
    if model is None:
        model = sd_models.model_data.sd_model
    if model is None:
        return None
    target = getattr(getattr(model, "forge_objects", None), "vae", None) or getattr(model, "first_stage_model", None)
    apply_vae_reflective_padding(target)
    return model


def get_filename(filepath):
    return os.path.basename(filepath)


def refresh_vae_list():
    global vae_dict, _vae_realpaths

    build_seq = catalog_scan.begin_catalog_build("vae")
    prev_vae_dict = vae_dict
    prev_vae_realpaths = _vae_realpaths

    origin_specs = {}
    ordered_origins = []

    def _add_origin(raw_path, *, mode, role, is_extra):
        if not raw_path:
            return
        key = catalog_scan.normalize_origin_key(raw_path)
        if not key:
            return
        existing = origin_specs.get(key)
        if existing is None:
            origin_specs[key] = {
                "raw": raw_path,
                "mode": mode,
                "role": role,
                "is_extra": is_extra,
            }
            ordered_origins.append(raw_path)
        else:
            if mode == "vae":
                existing["mode"] = "vae"
                existing["role"] = "vae"
            if is_extra:
                existing["is_extra"] = True

    _add_origin(sd_models.model_path, mode="ckpt_inline", role="checkpoint", is_extra=False)
    _add_origin(vae_path, mode="vae", role="vae", is_extra=False)
    for ckpt_root in model_dirs.ckpt_extra_dirs():
        _add_origin(ckpt_root, mode="ckpt_inline", role="checkpoint", is_extra=True)
    for extra_vae_root in model_dirs.vae_dirs():
        _add_origin(extra_vae_root, mode="vae", role="vae", is_extra=True)

    inline_suffixes = (".vae.ckpt", ".vae.pt", ".vae.safetensors")

    def _vae_worker(origin, heartbeat, gen):
        spec = origin_specs.get(origin) or {"raw": origin, "mode": "vae", "role": "vae", "is_extra": False}
        heartbeat()
        st = model_dirs._probe_path_sync(origin, origin, check_write=False, role=spec["role"], fresh_mounts=False)
        heartbeat()
        if not st.ok:
            return catalog_scan.OriginScanResult(
                scope="vae",
                origin=origin,
                status="unavailable",
                items=(),
                generation=gen,
                detail=st.detail,
                code=st.code,
                error_count=1 if st.code != "missing" else 0,
                failed_subpaths=(origin,) if st.code != "missing" else (),
                resolved_origin=st.resolved,
            )
        items, errs = catalog_scan.walk_origin_files(
            st.normalized,
            heartbeat,
            allowed_extensions=(".ckpt", ".pt", ".safetensors"),
            follow_symlinks=True,
        )
        root_failed = any(p == st.normalized or p == origin for p, _c, _d in errs)
        raw_count = len(items)
        if spec["mode"] == "ckpt_inline":
            items = [p for p in items if p.lower().endswith(inline_suffixes)]
        built_items = []
        for filepath in sorted(items):
            heartbeat()
            try:
                real = os.path.realpath(filepath)
                if real != os.path.abspath(filepath) and not model_dirs.is_path_volume_available(real, fresh=False):
                    logger.debug("[sd_vae] Skipping VAE inside unavailable symlink target: %s -> %s", filepath, real)
                    continue
            except OSError as exc:
                st_err = model_dirs._classify_oserror(exc, filepath, filepath)
                errs.append((filepath, st_err.code, st_err.detail))
                logger.warning("[sd_vae] Skipping unreadable VAE file '%s': %s", filepath, exc)
                continue
            built_items.append((real, filepath))
            heartbeat()
        res = catalog_scan._classify_origin_result(
            "vae",
            origin,
            gen,
            built_items,
            errs,
            resolved_origin=st.resolved,
        )
        if errs and not root_failed and raw_count > 0 and res.status == "error":
            res = catalog_scan.OriginScanResult(
                scope=res.scope,
                origin=res.origin,
                status="partial_error",
                items=res.items,
                generation=res.generation,
                detail=res.detail,
                code=res.code,
                error_count=res.error_count,
                failed_subpaths=res.failed_subpaths,
                resolved_origin=res.resolved_origin,
            )
        return res

    scan_results = catalog_scan.scan_origins(
        "vae",
        ordered_origins,
        _vae_worker,
        warn_unavailable=False,
        prune_others=True,
    )

    new_vae_dict = {}
    new_vae_realpaths = {}
    seen_real = set()
    busy_origins = []
    for res in scan_results:
        spec = origin_specs.get(res.origin)
        if res.status == "unavailable":
            if spec and (spec["is_extra"] or res.code != "missing"):
                model_dirs._warn_once(
                    model_dirs.PathStatus(spec["raw"], res.origin, res.code, False, res.detail, role=spec["role"]),
                    context="vae dir",
                )
            continue
        if res.status == "timeout" and res.code == "pool_busy":
            busy_origins.append(res.origin)
            continue
        if res.status not in ("ok", "partial_error"):
            continue
        root = res.origin
        for real, filepath in res.items:
            if real in seen_real:
                continue
            seen_real.add(real)
            name = get_filename(filepath)
            if name in new_vae_dict:
                root_tag = os.path.basename(os.path.normpath(root)) or "extra"
                rel = model_dirs.relpath_from_roots(os.path.abspath(filepath), [root])
                alt = f"{root_tag}/{rel or name}"
                if alt in new_vae_dict:
                    alt = f"{root_tag}/{len(new_vae_dict)}_{name}"
                name = alt
            new_vae_dict[name] = filepath
            new_vae_realpaths[filepath] = real

    if busy_origins:
        for prev_name, prev_path in prev_vae_dict.items():
            matched_root = model_dirs.matching_root(prev_path, busy_origins)
            if matched_root is None or not model_dirs.is_path_volume_available(prev_path, fresh=False):
                continue
            real = prev_vae_realpaths.get(prev_path, prev_path)
            if real in seen_real:
                continue
            seen_real.add(real)
            if prev_name not in new_vae_dict:
                new_vae_dict[prev_name] = prev_path
                new_vae_realpaths[prev_path] = real

    sorted_vae_dict = dict(sorted(new_vae_dict.items(), key=lambda item: shared.natural_sort_key(item[0])))

    def _publish_vaes():
        global vae_dict, _vae_realpaths
        with _CATALOG_LOCK:
            vae_dict = sorted_vae_dict
            _vae_realpaths = new_vae_realpaths

    published = catalog_scan.publish_catalog_if_latest("vae", build_seq, _publish_vaes)
    if not published:
        return

    opts = getattr(shared, "opts", None)
    selected_vae = getattr(opts, "sd_vae", None) if opts is not None else None
    if selected_vae and selected_vae not in ("Automatic", "auto", "None") and selected_vae not in sorted_vae_dict:
        try:
            role_match = family_ui.role_file("vae", selected_vae)
        except Exception:
            role_match = None
        if role_match is None:
            logger.warning(
                "[sd_vae] Configured VAE '%s' is currently unavailable or not found in active VAE directories; keeping setting unchanged.",
                selected_vae,
            )


def find_vae(name):
    current_vaes = vae_dict
    return next((path for filename, path in current_vaes.items() if name and os.path.splitext(filename)[0] == name), None) or family_ui.role_file('vae', name)


def find_vae_near_checkpoint(checkpoint_file):
    current_vaes = vae_dict
    checkpoint_path = os.path.basename(checkpoint_file).rsplit('.', 1)[0]
    for vae_file in current_vaes.values():
        if os.path.basename(vae_file).startswith(checkpoint_path):
            return vae_file

    return None


@dataclass
class VaeResolution:
    vae: str = None
    source: str = None
    resolved: bool = True

    def tuple(self):
        return self.vae, self.source


def is_automatic():
    return shared.opts.sd_vae in {"Automatic", "auto"}  # "auto" for people with old config


def resolve_vae_from_setting() -> VaeResolution:
    if shared.opts.sd_vae == "None":
        return VaeResolution()

    current_vaes = vae_dict
    vae_from_options = current_vaes.get(shared.opts.sd_vae, None) or family_ui.role_file('vae', shared.opts.sd_vae)
    if vae_from_options is not None:
        if not model_dirs.is_path_volume_available(vae_from_options, fresh=True):
            logger.warning(
                "[sd_vae] Ignoring configured VAE '%s' (%s): volume is unavailable or timed out; keeping setting unchanged.",
                shared.opts.sd_vae,
                vae_from_options,
            )
            return VaeResolution(resolved=False)
        return VaeResolution(vae_from_options, 'specified in settings')

    if not is_automatic():
        print(f"Couldn't find VAE named {shared.opts.sd_vae}; using None instead")

    return VaeResolution(resolved=False)


def resolve_vae_from_user_metadata(checkpoint_file) -> VaeResolution:
    metadata = extra_networks.get_user_metadata(checkpoint_file)
    vae_metadata = metadata.get("vae", None)
    if vae_metadata is not None and vae_metadata != "Automatic":
        if vae_metadata == "None":
            return VaeResolution()

        current_vaes = vae_dict
        vae_from_metadata = current_vaes.get(vae_metadata, None)
        if vae_from_metadata is not None:
            if not model_dirs.is_path_volume_available(vae_from_metadata, fresh=True):
                logger.warning(
                    "[sd_vae] Ignoring user-metadata VAE '%s' (%s): volume is unavailable or timed out.",
                    vae_metadata,
                    vae_from_metadata,
                )
                return VaeResolution(resolved=False)
            return VaeResolution(vae_from_metadata, "from user metadata")

    return VaeResolution(resolved=False)


def resolve_vae_near_checkpoint(checkpoint_file) -> VaeResolution:
    vae_near_checkpoint = find_vae_near_checkpoint(checkpoint_file)
    if vae_near_checkpoint is not None and (not shared.opts.sd_vae_overrides_per_model_preferences or is_automatic()):
        if not model_dirs.is_path_volume_available(vae_near_checkpoint, fresh=True):
            logger.warning(
                "[sd_vae] Ignoring VAE near checkpoint '%s': volume is unavailable or timed out.",
                vae_near_checkpoint,
            )
            return VaeResolution(resolved=False)
        return VaeResolution(vae_near_checkpoint, 'found near the checkpoint')

    return VaeResolution(resolved=False)


def resolve_vae(checkpoint_file) -> VaeResolution:
    if shared.cmd_opts.vae_path is not None:
        if not model_dirs.is_path_volume_available(shared.cmd_opts.vae_path, fresh=True):
            logger.warning("[sd_vae] Ignoring --vae-path '%s': volume is not mounted or path is unavailable.", shared.cmd_opts.vae_path)
            return VaeResolution(resolved=False)
        return VaeResolution(shared.cmd_opts.vae_path, 'from commandline argument')

    if shared.opts.sd_vae_overrides_per_model_preferences and not is_automatic():
        return resolve_vae_from_setting()

    res = resolve_vae_from_user_metadata(checkpoint_file)
    if res.resolved:
        return res

    res = resolve_vae_near_checkpoint(checkpoint_file)
    if res.resolved:
        return res

    res = resolve_vae_from_setting()

    return res


def load_vae_dict(filename, map_location):
    vae_ckpt = sd_models.read_state_dict(filename, map_location=map_location)
    vae_dict_1 = {k: v for k, v in vae_ckpt.items() if k[0:4] != "loss" and k not in vae_ignore_keys}
    vae_dict_1 = _normalize_vae_state_dict(vae_dict_1, source=filename)
    return vae_dict_1


def load_vae(model, vae_file=None, vae_source="from unknown source"):
    global vae_dict, base_vae, loaded_vae_file
    from modules_forge import forge_model, role_loader
    # save_settings = False

    if vae_file:
        model_dirs.ensure_file_volume_available(vae_file, label="VAE", fresh=True)

    cache_enabled = shared.opts.sd_vae_checkpoint_cache > 0
    keep_rejected_notice = bool(vae_file and vae_file == getattr(model, 'vae_rejected', None))
    if getattr(model, 'forge_objects', None) is not None and not keep_rejected_notice:
        model.forge_objects._vae_fallback_notice = None

    if vae_file and vae_file == getattr(model, 'vae_rejected', None):
        model.vae_rejected = vae_file = None

    if vae_file and not isinstance(model, forge_model.NativeModel) and not family_ui.vae_fits(vae_file, model):
        vae_file = None

    if vae_file and isinstance(model, forge_model.NativeModel):
        try:
            loaded_vae = role_loader.load_vae(vae_file, model.family)
        except Exception as e:
            if vae_source != 'specified in settings':
                print(f"Error: Automatic VAE load failed ({os.path.basename(vae_file)}): {e}")
                raise
            family = model.family
            fam_name = (family.label or family.name) if family is not None else getattr(getattr(model, 'sd_checkpoint_info', None), 'title', 'checkpoint')
            preferred_vae = (family.roles or {}).get('vae') if family is not None else None
            fallback = find_vae(preferred_vae) if family is not None else None
            if fallback is not None and os.path.realpath(fallback) != os.path.realpath(vae_file):
                family_ui.notify_warning(f"Notice: sd_vae {os.path.basename(vae_file)} does not fit {fam_name}: {e}. Loading {os.path.basename(fallback)} instead, the setting keeps its value")
                try:
                    loaded_vae = role_loader.load_vae(fallback, family)
                    if getattr(model, 'forge_objects', None) is not None:
                        model.forge_objects._vae_fallback_notice = f"SD VAE: using {os.path.basename(fallback)} ({os.path.basename(vae_file)} incompatible)"
                    vae_file = fallback
                except Exception as fe:
                    msg = f"Error: selected sd_vae {os.path.basename(vae_file)} failed for {fam_name}: {e}. Automatic fallback ({os.path.basename(fallback)}) also failed: {fe}"
                    print(msg)
                    raise RuntimeError(msg) from fe
            elif getattr(getattr(model, 'forge_objects', None), 'vae', None) is not None:
                family_ui.notify_warning(f"Notice: sd_vae {os.path.basename(vae_file)} does not fit {fam_name}: {e}. Using the checkpoint VAE instead, the setting keeps its value")
                model.forge_objects._vae_fallback_notice = f"SD VAE: using checkpoint built-in ({os.path.basename(vae_file)} incompatible)"
                vae_file = None
                loaded_vae = None
            else:
                needed = f"{preferred_vae}.safetensors" if preferred_vae else "a compatible VAE"
                msg = f"Error: selected sd_vae {os.path.basename(vae_file)} failed for {fam_name}: {e}. Automatic fallback also failed: missing {needed} in models/VAE or models/vae."
                print(msg)
                raise RuntimeError(msg) from e
        if loaded_vae is not None:
            print(f"Loading VAE weights {vae_source} by role: {vae_file}")
            store_base_vae(model)
            _load_vae_dict(model, loaded_vae)
    elif vae_file:
        try:
            if cache_enabled and vae_file in checkpoints_loaded:
                # use vae checkpoint cache
                print(f"Loading VAE weights {vae_source}: cached {get_filename(vae_file)}")
                store_base_vae(model)
                vae_dict_1 = _normalize_vae_state_dict(checkpoints_loaded[vae_file], source=f"cache:{vae_file}")
                _load_vae_dict(model, vae_dict_1, source_file=vae_file)
            else:
                assert os.path.isfile(vae_file), f"VAE {vae_source} doesn't exist: {vae_file}"
                print(f"Loading VAE weights {vae_source}: {vae_file}")
                store_base_vae(model)

                vae_dict_1 = load_vae_dict(vae_file, map_location=shared.weight_load_location)
                _load_vae_dict(model, vae_dict_1, source_file=vae_file)

                if cache_enabled:
                    # cache newly loaded vae
                    checkpoints_loaded[vae_file] = vae_dict_1.copy()
        except Exception as e:
            if vae_source != 'specified in settings':
                print(f"Error: VAE {vae_file} failed to load: {e}")
                raise
            family_ui.notify_warning(f"Notice: sd_vae {os.path.basename(vae_file)} failed to load ({e}). Using checkpoint/Automatic VAE instead, the setting keeps its value")
            restore_base_vae(model)
            vae_file = None

    if vae_file:
        # clean up cache if limit is reached
        if cache_enabled:
            while len(checkpoints_loaded) > shared.opts.sd_vae_checkpoint_cache + 1: # we need to count the current model
                checkpoints_loaded.popitem(last=False)  # LRU

        # If vae used is not in dict, update it
        # It will be removed on refresh though
        vae_opt = get_filename(vae_file)
        with _CATALOG_LOCK:
            if vae_opt not in vae_dict:
                updated_vaes = dict(vae_dict)
                updated_vaes[vae_opt] = vae_file
                vae_dict = updated_vaes

    elif loaded_vae_file:
        restore_base_vae(model)

    loaded_vae_file = vae_file
    model.base_vae = base_vae
    model.loaded_vae_file = loaded_vae_file
    apply_vae_reflective_padding(getattr(getattr(model, "forge_objects", None), "vae", None) or getattr(model, "first_stage_model", None))


def _reload_external_vae(filename, disable_dynamic=False):
    from comfy import sd as ldm_sd
    from modules_forge import forge_loader, mossfet_vae, multigpu, qwen2d_vae

    model_dirs.ensure_file_volume_available(filename, label="VAE", fresh=True)
    with torch.inference_mode(False), torch.no_grad():
        vae_opt = forge_loader.vae_dtype_option()
        dtype, opt_device = forge_loader.resolve_vae_dtype_and_device(vae_opt)
        device = opt_device or multigpu.resolve_vae_device()
        vae_dict_1 = load_vae_dict(filename, map_location=shared.weight_load_location)
        meta = _read_vae_safetensors_metadata(filename)
        vae_kwargs = {"sd": vae_dict_1, "device": device}
        if dtype is not None:
            vae_kwargs["dtype"] = dtype
        with forge_loader.comfy_load_overrides(vae_dtype_opt=forge_loader.effective_vae_dtype_option(device, vae_opt)):
            if qwen2d_vae.is_qwen2d_vae(vae_dict_1):
                rebuilt = qwen2d_vae.build_vae(metadata=meta, **vae_kwargs)
            elif mossfet_vae.is_mossfet_vae(vae_dict_1):
                rebuilt = mossfet_vae.build_vae(metadata=meta, **vae_kwargs)
            else:
                rebuilt = ldm_sd.VAE(**vae_kwargs)
        rebuilt.throw_exception_if_invalid()
        rebuilt.first_stage_model.requires_grad_(False)
        tag_vae_source(rebuilt, source_file=filename, metadata=meta)
        apply_vae_reflective_padding(rebuilt)
        return rebuilt.patcher


# don't call this from outside
def _load_vae_dict(model, vae_dict_1, source_file=None):
    if not isinstance(vae_dict_1, dict):
        model.forge_objects.vae = model.forge_objects_original.vae = model.forge_objects_after_applying_lora.vae = vae_dict_1
        model.first_stage_model = vae_dict_1.first_stage_model
        existing_src, existing_meta, has_tag = _get_vae_source_tags(vae_dict_1)
        if has_tag:
            tag_vae_source(vae_dict_1, source_file=existing_src, metadata=existing_meta)
        else:
            eff_source = source_file or getattr(getattr(model, "sd_checkpoint_info", None), "filename", None)
            tag_vae_source(vae_dict_1, source_file=eff_source, metadata=_read_vae_safetensors_metadata(eff_source))
        apply_vae_reflective_padding(vae_dict_1)
        return
    # Prefer loading into the Forge VAE wrapper if available, because decode/encode in Forge uses it directly.
    forge_vae = getattr(getattr(model, "forge_objects", None), "vae", None)
    target_first_stage = getattr(forge_vae, "first_stage_model", None) if forge_vae is not None else None
    if target_first_stage is None:
        target_first_stage = model.first_stage_model

    state_dict_to_load = vae_dict_1
    if any(k.startswith("bn.") for k in vae_dict_1.keys()):
        # The underlying AutoencoderKL does not define a `bn` module; strip these keys before strict loading.
        state_dict_to_load = {k: v for k, v in vae_dict_1.items() if not k.startswith("bn.")}

    if target_first_stage is None or vae_is_dynamic(model):
        if source_file is not None:
            _rebuild_vae(model, forge_vae, vae_dict_1, source_file=source_file)
        else:
            _rebuild_vae(model, forge_vae, vae_dict_1)
        return

    try:
        # strict=True ensures we don't silently ignore a VAE that didn't actually load.
        target_first_stage.load_state_dict(state_dict_to_load, strict=True)
        # Keep the canonical reference consistent.
        if forge_vae is not None:
            forge_vae.first_stage_model = target_first_stage
            model.first_stage_model = target_first_stage
            if source_file is not None and getattr(forge_vae, "patcher", None) is not None:
                forge_vae.patcher.cached_patcher_init = (_reload_external_vae, (source_file,))
            elif source_file is None and getattr(forge_vae, "patcher", None) is not None and getattr(model, "sd_checkpoint_info", None) is not None:
                from modules_forge import forge_loader
                forge_vae.patcher.cached_patcher_init = (forge_loader._reload_checkpoint_vae, (model.sd_checkpoint_info.filename, getattr(forge_vae, "device", None)))
            print(f"VAE load: loaded into existing Forge VAE wrapper ({_summarize_vae_first_stage(target_first_stage)})")
        else:
            print(f"VAE load: loaded into model.first_stage_model ({_summarize_vae_first_stage(target_first_stage)})")
    except RuntimeError as e:
        # If the current VAE architecture doesn't match, rebuild a VAE wrapper that matches the weights
        # (e.g. flux2/BN VAEs) and make sure Forge references are updated too.
        print(f"VAE load: state_dict mismatch, rebuilding VAE wrapper ({type(e).__name__}: {e})")
        if source_file is not None:
            _rebuild_vae(model, forge_vae, vae_dict_1, source_file=source_file)
        else:
            _rebuild_vae(model, forge_vae, vae_dict_1)
        return
    eff_source = source_file or getattr(getattr(model, "sd_checkpoint_info", None), "filename", None)
    meta = _read_vae_safetensors_metadata(eff_source)
    if forge_vae is not None:
        tag_vae_source(forge_vae, source_file=eff_source, metadata=meta)
    tag_vae_source(target_first_stage, source_file=eff_source, metadata=meta)
    apply_vae_dtype(model)
    apply_vae_reflective_padding(forge_vae if forge_vae is not None else target_first_stage)


def _rebuild_vae(model, forge_vae, vae_dict_1, source_file=None):
    from comfy import sd as ldm_sd
    from modules_forge import forge_loader, mossfet_vae, multigpu, qwen2d_vae

    vae_opt = forge_loader.vae_dtype_option()
    dtype, opt_device = forge_loader.resolve_vae_dtype_and_device(vae_opt)
    if opt_device is not None:
        device = opt_device
    else:
        device = multigpu.resolve_vae_device()
        if device is None:
            if getattr(forge_vae, "_cpu_dtype_override", False):
                device = None
            else:
                device = getattr(forge_vae, "device", None)

    eff_source = source_file or getattr(getattr(model, "sd_checkpoint_info", None), "filename", None)
    meta = _read_vae_safetensors_metadata(eff_source)
    vae_kwargs = {"sd": vae_dict_1, "device": device}
    if dtype is not None:
        vae_kwargs["dtype"] = dtype
    with forge_loader.comfy_load_overrides(vae_dtype_opt=forge_loader.effective_vae_dtype_option(device, vae_opt)):
        if qwen2d_vae.is_qwen2d_vae(vae_dict_1):
            rebuilt = qwen2d_vae.build_vae(metadata=meta, **vae_kwargs)
        elif mossfet_vae.is_mossfet_vae(vae_dict_1):
            rebuilt = mossfet_vae.build_vae(metadata=meta, **vae_kwargs)
        else:
            rebuilt = ldm_sd.VAE(**vae_kwargs)
    rebuilt.throw_exception_if_invalid()
    rebuilt.first_stage_model.requires_grad_(False)
    if opt_device is not None:
        rebuilt._cpu_dtype_override = True
    if getattr(rebuilt, "patcher", None) is not None:
        if source_file is not None:
            rebuilt.patcher.cached_patcher_init = (_reload_external_vae, (source_file,))
        elif getattr(model, "sd_checkpoint_info", None) is not None:
            rebuilt.patcher.cached_patcher_init = (forge_loader._reload_checkpoint_vae, (model.sd_checkpoint_info.filename, getattr(rebuilt, "device", None)))

    for holder_name in ("forge_objects", "forge_objects_original", "forge_objects_after_applying_lora"):
        holder = getattr(model, holder_name, None)
        if holder is not None and hasattr(holder, "vae"):
            holder.vae = rebuilt

    model.first_stage_model = rebuilt.first_stage_model
    tag_vae_source(rebuilt, source_file=eff_source, metadata=meta)
    apply_vae_reflective_padding(rebuilt)
    print("VAE load: rebuilt VAE wrapper is now active.")


def apply_vae_dtype(model=None):
    import comfy.model_management
    from modules_forge import forge_loader, vae_nan

    if model is None:
        model = sd_models.model_data.sd_model
    if model is None:
        return None

    forge_vae = getattr(getattr(model, "forge_objects", None), "vae", None)
    first_stage = getattr(forge_vae, "first_stage_model", None) if forge_vae is not None else None
    if first_stage is None:
        first_stage = getattr(model, "first_stage_model", None)
    if forge_vae is None and first_stage is None:
        return None

    vae_opt = forge_loader.vae_dtype_option()
    target_dtype, opt_device = forge_loader.resolve_vae_dtype_and_device(vae_opt)

    with forge_loader.comfy_load_overrides(vae_dtype_opt=vae_opt):
        if opt_device is not None:
            eff_device = opt_device
            if forge_vae is not None:
                forge_vae._cpu_dtype_override = True
        elif forge_vae is not None and getattr(forge_vae, "_cpu_dtype_override", False):
            from modules_forge import multigpu
            eff_device = multigpu.resolve_vae_device() or comfy.model_management.vae_device()
            forge_vae._cpu_dtype_override = False
        else:
            eff_device = getattr(forge_vae, "device", None)

        if target_dtype is None and forge_vae is not None and hasattr(forge_vae, "working_dtypes"):
            dev_for_dtype = eff_device or comfy.model_management.vae_device()
            target_dtype = comfy.model_management.vae_dtype(dev_for_dtype, forge_vae.working_dtypes)

    patcher = getattr(forge_vae, "patcher", None) if forge_vae is not None else None
    prev_dtype = getattr(forge_vae, "vae_dtype", None) if forge_vae is not None else None
    prev_device = getattr(forge_vae, "device", None) if forge_vae is not None else None
    changed = (target_dtype is not None and target_dtype != prev_dtype) or (eff_device is not None and eff_device != prev_device)
    if not changed:
        return forge_vae

    if patcher is not None:
        vae_nan._unload_patcher(patcher)
        vae_nan.reset_dynamic_vbars(first_stage)
        if eff_device is not None and eff_device != prev_device:
            import comfy.model_patcher
            was_dynamic = bool(getattr(patcher, "is_dynamic", lambda: False)())
            to_cpu = comfy.model_management.is_device_cpu(eff_device)
            from_cpu = prev_device is not None and comfy.model_management.is_device_cpu(prev_device)
            if first_stage is not None and ((was_dynamic and to_cpu) or (from_cpu and not to_cpu)):
                patcher_cls = comfy.model_patcher.ModelPatcher if to_cpu else comfy.model_patcher.CoreModelPatcher
                offload_dev = getattr(patcher, "offload_device", comfy.model_management.vae_offload_device())
                fast_disk = getattr(patcher, "fast_disk", False)
                patcher = patcher_cls(first_stage, load_device=eff_device, offload_device=offload_dev, fast_disk=fast_disk)
                forge_vae.patcher = patcher
                first_stage.current_patcher = patcher
            else:
                if hasattr(patcher, "load_device"):
                    patcher.load_device = eff_device
                if hasattr(patcher, "register_load_device"):
                    patcher.register_load_device(eff_device)

    if forge_vae is not None:
        if target_dtype is not None:
            forge_vae.vae_dtype = target_dtype
        if eff_device is not None:
            forge_vae.device = eff_device

    is_dynamic = bool(patcher is not None and getattr(patcher, "is_dynamic", lambda: False)())
    if first_stage is not None:
        if is_dynamic:
            if target_dtype is not None:
                vae_nan.set_archived_model_dtype(first_stage, target_dtype)
        else:
            if target_dtype is not None and hasattr(first_stage, "to"):
                first_stage.to(dtype=target_dtype)
            if eff_device is not None and hasattr(first_stage, "to") and (opt_device is not None or patcher is None):
                first_stage.to(device=eff_device)
            if patcher is not None and target_dtype is not None and hasattr(first_stage, "named_modules"):
                comfy.model_management.archive_model_dtypes(first_stage)

    return forge_vae


def reload_vae_dtype():
    from modules_forge import forge_loader, forge_model, role_loader

    sd_model = sd_models.model_data.sd_model
    if sd_model is None:
        return None

    if isinstance(sd_model, forge_model.NativeModel):
        family = getattr(sd_model, "family", None)
        if family is not None and not role_loader.pixel_space(family):
            path = loaded_vae_file
            if not path:
                try:
                    path = role_loader.vae_file(family, "vae", sd_model.sd_checkpoint_info)
                except Exception:
                    path = None
            if path:
                model_dirs.ensure_file_volume_available(path, label="VAE", fresh=True)
            if path and os.path.isfile(path):
                forge_vae = getattr(getattr(sd_model, "forge_objects", None), "vae", None)
                patcher = getattr(forge_vae, "patcher", None) if forge_vae is not None else None
                if patcher is not None:
                    from modules_forge import vae_nan
                    vae_nan._unload_patcher(patcher)
                    vae_nan.reset_dynamic_vbars(getattr(forge_vae, "first_stage_model", None))
                reloaded = role_loader.load_vae(path, family)
                _load_vae_dict(sd_model, reloaded)
                if hasattr(sd_model, "load_settings"):
                    sd_model.load_settings["sd_vae_dtype"] = forge_loader.vae_dtype_option()
                return sd_model

    apply_vae_dtype(sd_model)
    if hasattr(sd_model, "load_settings"):
        sd_model.load_settings["sd_vae_dtype"] = forge_loader.vae_dtype_option()
    return sd_model


def _summarize_vae_first_stage(first_stage_model) -> str:
    try:
        w = first_stage_model.decoder.conv_in.weight
        shape = tuple(w.shape)
        # The scalar read helps confirm that weights actually changed when swapping VAEs.
        scalar = float(w.reshape(-1)[0].item())
        return f"decoder.conv_in.weight={shape}, sample={scalar:.6g}"
    except Exception:
        return f"type={type(first_stage_model).__name__}"


def _looks_like_vae_state_dict(sd: dict) -> bool:
    if not sd:
        return False
    # Common LDM VAE keys
    if "decoder.conv_in.weight" in sd or "encoder.conv_in.weight" in sd:
        return True
    # Diffusers VAE keys (before conversion)
    if "decoder.up_blocks.0.resnets.0.norm1.weight" in sd:
        return True
    # A few other common patterns
    return any(k.startswith("decoder.") or k.startswith("encoder.") for k in sd.keys())


def _strip_prefix(sd: dict, prefix: str) -> dict:
    out = {}
    for k, v in sd.items():
        if k.startswith(prefix):
            out[k[len(prefix):]] = v
    return out


def _normalize_vae_state_dict(sd: dict, source: str = "unknown") -> dict:
    """
    Normalize external VAE checkpoints into the expected (unprefixed) LDM format.

    External VAEs (especially flux2-based ones) often store weights under prefixes like
    `first_stage_model.` or `vae.` which must be stripped before loading or format detection.
    """
    if not sd:
        return sd

    if _looks_like_vae_state_dict(sd):
        out = sd
    else:
        # Try common prefixes used by checkpoints and loaders.
        prefixes = [
            "first_stage_model.",
            "vae.",
            "model.first_stage_model.",
            "model.vae.",
            "module.first_stage_model.",
            "module.vae.",
        ]
        out = sd
        for p in prefixes:
            cand = _strip_prefix(sd, p)
            if _looks_like_vae_state_dict(cand):
                print(f"VAE load: stripped prefix {p!r} from {source}")
                out = cand
                break

    # Convert diffusers VAE format to LDM format after prefix normalization,
    # except for MOSSFET VAEs whose extra decoder blocks are split by mossfet_vae.build_vae.
    from modules_forge import mossfet_vae
    if "decoder.up_blocks.0.resnets.0.norm1.weight" in out and not mossfet_vae.is_mossfet_vae(out):
        out = diffusers_convert.convert_vae_state_dict(out)

    return out


def clear_loaded_vae():
    global loaded_vae_file
    loaded_vae_file = None


unspecified = object()


def reload_vae_weights(sd_model=None, vae_file=unspecified):
    if not sd_model:
        sd_model = shared.sd_model

    if not any(x is sd_model for x in sd_models.model_data.loaded_sd_models):
        raise RuntimeError('No model is loaded: the VAE setting applies to the next model that loads')

    checkpoint_info = sd_model.sd_checkpoint_info
    checkpoint_file = checkpoint_info.filename

    if vae_file == unspecified:
        vae_file, vae_source = resolve_vae(checkpoint_file).tuple()
    else:
        vae_source = "from function argument"

    load_settings = getattr(sd_model, "load_settings", None)
    if loaded_vae_file == vae_file:
        if isinstance(load_settings, dict):
            load_settings["vae_file"] = vae_file
        return

    sd_hijack.model_hijack.undo_hijack(sd_model)

    load_vae(sd_model, vae_file, vae_source)
    if isinstance(load_settings, dict):
        load_settings["vae_file"] = vae_file

    sd_hijack.model_hijack.hijack(sd_model)

    script_callbacks.model_loaded_callback(sd_model)

    print("VAE weights loaded.")
    return sd_model
