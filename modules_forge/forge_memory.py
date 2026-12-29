import contextlib
import functools
import gc
import weakref

import torch

from comfy.model_patcher import ModelPatcher
from modules_forge._comfy import model_management

_PARAM_MODE_CACHE: "weakref.WeakKeyDictionary[object, tuple[int, tuple[bool, bool]]]" = weakref.WeakKeyDictionary()
_PARAM_MODE_CACHE_VERSION = 0


def invalidate_param_mode_cache(target=None):
    """Invalidate cached parameter inference-mode classification globally or for a single target."""
    global _PARAM_MODE_CACHE_VERSION
    if target is None:
        _PARAM_MODE_CACHE_VERSION += 1
        _PARAM_MODE_CACHE.clear()
        return
    mod = _unwrap_module(target)
    if mod is not None:
        _PARAM_MODE_CACHE.pop(mod, None)

VAE_ALWAYS_TILED = False
VAE_ENCODE_TILE_SIZE_X = 512
VAE_ENCODE_TILE_SIZE_Y = 512
VAE_DECODE_TILE_SIZE_X = 64
VAE_DECODE_TILE_SIZE_Y = 64
# vram_state NeverOOM replaced, None while its UNet offload is off; stored here so Reload UI / Reload custom script bodies preserve it
NEVEROOM_ORIGINAL_VRAM_STATE = None


def enable_ipadapter_layer_cache():
    return model_management.vram_state == model_management.VRAMState.HIGH_VRAM


def drop_unloaded_models():
    # entries free_memory unloaded before an error: their real_model None breaks is_dead
    model_management.current_loaded_models[:] = [m for m in model_management.current_loaded_models if not (m.real_model is None or (m.model is None and m.real_model() is None))]


def _unwrap_module(target):
    seen = set()
    cur = target
    while cur is not None and id(cur) not in seen and not hasattr(cur, "parameters"):
        seen.add(id(cur))
        next_obj = None
        for attr in ("first_stage_model", "cond_stage_model", "model", "patcher"):
            cand = getattr(cur, attr, None)
            if cand is not None:
                next_obj = cand
                break
        cur = next_obj
    return cur if hasattr(cur, "parameters") else None


def _module_param_mode(mod) -> tuple[bool, bool]:
    """Return `(has_inference_param, has_ordinary_param)` via a versioned cache (full scan on miss)."""
    if mod is None:
        return (False, False)
    version = _PARAM_MODE_CACHE_VERSION
    try:
        cached = _PARAM_MODE_CACHE.get(mod)
    except TypeError:
        cached = None
    if cached is not None and cached[0] == version:
        return cached[1]
    has_inf = False
    has_ord = False
    for param in mod.parameters():
        if param.is_inference():
            has_inf = True
        else:
            has_ord = True
        if has_inf and has_ord:
            break
    result = (has_inf, has_ord)
    try:
        _PARAM_MODE_CACHE[mod] = (version, result)
    except TypeError:
        pass
    return result


def module_is_inference(target) -> bool:
    """Return True when target has parameters and all of them were built in inference mode."""
    mod = _unwrap_module(target)
    has_inf, has_ord = _module_param_mode(mod)
    return has_inf and not has_ord


def _expand_targets(targets):
    if targets is None:
        return []
    items = list(targets) if isinstance(targets, (list, tuple, set)) else [targets]
    expanded = []
    for item in items:
        if item is None:
            continue
        expanded.append(item)
        patcher = item if isinstance(item, ModelPatcher) else (getattr(item, "patcher", None) or getattr(item, "model", item))
        if hasattr(patcher, "model_patches_models"):
            expanded.extend(patcher.model_patches_models())
    return expanded


def _has_ordinary_params(targets) -> bool:
    for item in _expand_targets(targets):
        _, has_ord = _module_param_mode(_unwrap_module(item))
        if has_ord:
            return True
    return False


def _classify_targets(targets) -> str:
    """Classify expanded targets in a single pass as 'ordinary', 'inference', or 'mixed'."""
    expanded = _expand_targets(targets)
    if not expanded:
        return "mixed"
    all_inf = True
    any_pure_inf = False
    any_ord = False
    for item in expanded:
        has_inf, has_ord = _module_param_mode(_unwrap_module(item))
        is_pure_inf = has_inf and not has_ord
        if is_pure_inf:
            any_pure_inf = True
        else:
            all_inf = False
        if has_ord:
            any_ord = True
    if not any_pure_inf and any_ord:
        return "ordinary"
    if all_inf:
        return "inference"
    return "mixed"


def _all_ordinary(targets) -> bool:
    return _classify_targets(targets) == "ordinary"


def _all_inference(targets) -> bool:
    return _classify_targets(targets) == "inference"


@contextlib.contextmanager
def match_inference_mode(target):
    """Run inside torch.inference_mode matching target's own parameter mode."""
    mod = _unwrap_module(target)
    has_inf, has_ord = _module_param_mode(mod)
    if has_inf and not has_ord:
        if torch.is_inference_mode_enabled():
            yield
        else:
            with torch.inference_mode(True):
                yield
    elif has_ord or _has_ordinary_params(target):
        if torch.is_inference_mode_enabled():
            with torch.inference_mode(False), torch.no_grad():
                yield
        else:
            with torch.no_grad():
                yield
    else:
        yield


def install_model_management_guards(mm=model_management):
    """Match ComfyUI model-management inference mode to each model's own weights."""
    for attr in ("free_memory", "unload_all_models"):
        orig_attr = f"_orig_{attr}"
        fn = getattr(mm, attr, None)
        if getattr(fn, "_reforge_non_inference_guard", False) and hasattr(mm, orig_attr):
            setattr(mm, attr, getattr(mm, orig_attr))

    loaded_cls = getattr(mm, "LoadedModel", None)
    if loaded_cls is not None:
        for attr in ("model_load", "model_unload", "model_use_more_vram"):
            fn = getattr(loaded_cls, attr, None)
            if fn is None or getattr(fn, "_reforge_inference_guard", False):
                continue
            orig_attr = f"_orig_{attr}"
            if not hasattr(loaded_cls, orig_attr):
                setattr(loaded_cls, orig_attr, fn)
            orig = getattr(loaded_cls, orig_attr)

            @functools.wraps(orig)
            def wrapped_loaded(self, *args, _orig=orig, **kwargs):
                target_model = getattr(self, "model", None)
                try:
                    with match_inference_mode(target_model):
                        return _orig(self, *args, **kwargs)
                finally:
                    invalidate_param_mode_cache(target_model)

            wrapped_loaded._reforge_inference_guard = True
            setattr(loaded_cls, attr, wrapped_loaded)

    specs = (
        ("load_models_gpu", lambda args, kwargs: args[0] if args else kwargs.get("models")),
        ("load_model_gpu", lambda args, kwargs: args[0] if args else kwargs.get("model")),
    )
    for attr, getter in specs:
        fn = getattr(mm, attr, None)
        if fn is None or getattr(fn, "_reforge_inference_guard", False):
            continue
        orig_attr = f"_orig_{attr}"
        if not hasattr(mm, orig_attr):
            setattr(mm, orig_attr, fn)
        orig = getattr(mm, orig_attr)

        @functools.wraps(orig)
        def wrapped(*args, _orig=orig, _getter=getter, **kwargs):
            targets = _getter(args, kwargs)
            mode = _classify_targets(targets)
            if mode == "ordinary":
                if torch.is_inference_mode_enabled():
                    with torch.inference_mode(False), torch.no_grad():
                        return _orig(*args, **kwargs)
                with torch.no_grad():
                    return _orig(*args, **kwargs)
            if mode == "inference" and not torch.is_inference_mode_enabled():
                with torch.inference_mode(True):
                    return _orig(*args, **kwargs)
            return _orig(*args, **kwargs)

        wrapped._reforge_inference_guard = True
        setattr(mm, attr, wrapped)


def release_dynamic_pins(target, _seen=None) -> int:
    """Release remaining dynamic_pins entries in LIFO order before HostBuffer.__del__ runs."""
    if target is None:
        return 0
    if _seen is None:
        _seen = set()
    tid = id(target)
    if tid in _seen:
        return 0
    _seen.add(tid)

    freed = 0
    patcher = getattr(target, "patcher", None)
    if patcher is not None:
        freed += release_dynamic_pins(patcher, _seen)
    inner = getattr(target, "model", None)
    if inner is not None:
        freed += release_dynamic_pins(inner, _seen)
    delegate = getattr(target, "non_dynamic_delegate_model", None)
    if isinstance(delegate, (tuple, list)) and delegate:
        freed += release_dynamic_pins(delegate[0], _seen)
    if hasattr(target, "get_additional_models_with_key"):
        for extra in target.get_additional_models_with_key("multigpu"):
            freed += release_dynamic_pins(extra, _seen)

    dyn_pins = getattr(target, "dynamic_pins", None)
    if isinstance(dyn_pins, dict) and dyn_pins:
        still_loaded = any(
            getattr(m, "model", None) is not None and m.model.model is target
            for m in model_management.current_loaded_models
        )
        if not still_loaded:
            import comfy.pinned_memory

            synced = False
            for pin_state in dyn_pins.values():
                if not isinstance(pin_state, dict):
                    continue
                for subset in ("weights-fast", "patches-fast", "weights-loaded", "patches-loaded", "weights", "patches"):
                    entry = pin_state.get(subset)
                    if not isinstance(entry, tuple) or len(entry) < 4:
                        continue
                    hostbuf, stack, stack_split, pinned_size = entry[:4]
                    if not stack:
                        continue
                    if not synced:
                        model_management.sync_all_offload_streams()
                        synced = True
                    while stack:
                        module, offset = stack.pop()
                        pins_dict = module.__dict__.get("_pins") if hasattr(module, "__dict__") else None
                        module_pin = pins_dict.get(subset) if isinstance(pins_dict, dict) else None
                        if module_pin is not None:
                            comfy.pinned_memory.flush_pin(module, module_pin)
                            bal = module_pin.get("balancer_entry")
                            if isinstance(bal, list) and bal:
                                bal[-1] = None
                            module_pin.pop("balancer_entry", None)
                            pin = module_pin.pop("pin", None)
                            size = pin.numel() * pin.element_size() if pin is not None else 0
                            registered = bool(module_pin.get("registered", False))
                            module_pin["registered"] = False
                        else:
                            size = 0
                            registered = False
                        hostbuf.truncate(offset, do_unregister=registered)
                        stack_split[0] = min(stack_split[0], len(stack) - 1)
                        if registered and size:
                            model_management.TOTAL_PINNED_MEMORY = max(0, model_management.TOTAL_PINNED_MEMORY - size)
                            pinned_size[0] = max(0, pinned_size[0] - size)
                        freed += size
    return freed


def install_cleanup_models_gc(mm=model_management):
    install_model_management_guards(mm)
    orig = getattr(mm, "_orig_cleanup_models_gc", mm.cleanup_models_gc)
    mm._orig_cleanup_models_gc = orig

    def cleanup_models_gc():
        # Prune partially unloaded entries (real_model is None) before orig() calls LoadedModel.is_dead()
        drop_unloaded_models()
        orig()
        for i in range(len(mm.current_loaded_models) - 1, -1, -1):
            cur = mm.current_loaded_models[i]
            if cur.is_dead():
                real_ref = getattr(cur, "real_model", None)
                real = real_ref() if callable(real_ref) else None
                finalizer = getattr(cur, "model_finalizer", None)
                if finalizer is not None:
                    finalizer.detach()
                mm.current_loaded_models.pop(i)
                if real is not None:
                    release_dynamic_pins(real)

    mm.cleanup_models_gc = cleanup_models_gc


def _collect_patcher_models(patcher, modules, _seen=None):
    patcher = getattr(patcher, "patcher", patcher)
    if isinstance(patcher, ModelPatcher):
        if _seen is None:
            _seen = set()
        pid = id(patcher)
        if pid in _seen:
            return
        _seen.add(pid)
        modules.add(id(patcher.model))
        delegate = getattr(patcher, "non_dynamic_delegate_model", None)
        if delegate is not None:
            modules.add(id(delegate[0]))
        for extra in patcher.get_additional_models_with_key("multigpu"):
            _collect_patcher_models(extra, modules, _seen)


def _teardown_multigpu_patchers(target, _seen=None) -> bool:
    """Lazily unshard any active MultiGPU state (TP/PP/Tier1) on *target* and its patcher graph.

    Zero imports and O(1) attribute checks on single-GPU. Returns True if any MultiGPU
    teardown ran so callers can collect garbage and flush cached allocator blocks.
    """
    if target is None:
        return False
    if _seen is None:
        _seen = set()
    tid = id(target)
    if tid in _seen:
        return False
    _seen.add(tid)

    did_teardown = False
    patcher = getattr(target, "patcher", None)
    if patcher is None:
        patcher = target
    else:
        pid = id(patcher)
        if pid in _seen:
            return False
        _seen.add(pid)

    opts = getattr(patcher, "model_options", None)
    opts_dict = opts if isinstance(opts, dict) else None
    inner_model = getattr(patcher, "model", None)

    # Check active diffusion shard state stashed on BaseModel (may hold a retired/active sharded clone).
    for state_host in (inner_model, patcher):
        if state_host is None:
            continue
        active_state = getattr(state_host, "_active_multigpu_shard_state", None)
        if isinstance(active_state, dict):
            cached_patcher = active_state.get("patcher")
            if cached_patcher is not None and cached_patcher is not patcher:
                did_teardown |= _teardown_multigpu_patchers(cached_patcher, _seen)
            try:
                delattr(state_host, "_active_multigpu_shard_state")
            except Exception:
                pass

    # 1. Tier 3 Tensor Parallel (diffusion or text encoder)
    tp_wrapper = getattr(patcher, "tp_wrapper", None)
    if tp_wrapper is None and opts_dict is not None:
        tp_wrapper = opts_dict.get("tp_wrapper")
    if tp_wrapper is None and inner_model is not None:
        tp_wrapper = getattr(inner_model, "_loaded_tp_wrapper", None)
    if tp_wrapper is None:
        tp_wrapper = getattr(patcher, "_loaded_tp_wrapper", None)
    if tp_wrapper is None and getattr(patcher, "_is_tp_wrapper", False):
        tp_wrapper = patcher
    if tp_wrapper is not None:
        from modules_forge import tp_sharding

        tp_sharding.unshard_tp_model(target)
        if patcher is not target and getattr(patcher, "tp_wrapper", None) is not None:
            tp_sharding.unshard_tp_model(patcher)
        if getattr(tp_wrapper, "shards", None) or getattr(tp_wrapper, "_target_owner", None) is not None:
            tp_sharding.unshard_tp_model(tp_wrapper)
        did_teardown = True

    # 2. Tier 2 Pipeline Parallel (diffusion or text encoder)
    shard_plan = getattr(patcher, "shard_plan", None)
    has_pp_exec = opts_dict is not None and opts_dict.get("pipeline_parallel_executor") is not None
    has_pp_plan = opts_dict is not None and opts_dict.get("pipeline_parallel_plan") is not None
    if shard_plan is not None or has_pp_exec or has_pp_plan:
        is_te = not has_pp_exec and (
            hasattr(target, "cond_stage_model")
            or (inner_model is not None and getattr(inner_model, "diffusion_model", None) is None)
        )
        if is_te:
            from modules_forge import pp_text_encoders

            pp_text_encoders.unshard_te_pipeline_parallel(target)
        else:
            from modules_forge import pipeline_parallel

            pipeline_parallel.unshard_diffusion_model(patcher)
        did_teardown = True

    # 3. Tier 1 Virtual VRAM Pool
    has_peer = (
        getattr(patcher, "peer_offload_plan", None) is not None
        or bool(getattr(patcher, "peer_backup", None))
        or (opts_dict is not None and opts_dict.get("vram_pool_ring") is not None)
    )
    if has_peer:
        from modules_forge import vram_pool

        vram_pool.unshard_vram_pool(patcher)
        did_teardown = True

    # 4. Recurse into classic delegate and CFG-split multigpu clones
    delegate = getattr(patcher, "non_dynamic_delegate_model", None)
    if isinstance(delegate, (tuple, list)) and delegate:
        did_teardown |= _teardown_multigpu_patchers(delegate[0], _seen)
    if hasattr(patcher, "get_additional_models_with_key"):
        for extra in patcher.get_additional_models_with_key("multigpu"):
            did_teardown |= _teardown_multigpu_patchers(extra, _seen)

    return did_teardown


def unload_patcher(patcher):
    orig_target = patcher
    patcher = getattr(patcher, "patcher", patcher)
    if not isinstance(patcher, ModelPatcher):
        if _teardown_multigpu_patchers(orig_target):
            gc.collect()
            model_management.soft_empty_cache()
        return
    modules = set()
    _collect_patcher_models(patcher, modules)
    keep = [m for m in model_management.current_loaded_models if m.model is None or id(m.model.model) not in modules]
    if len(keep) == len(model_management.current_loaded_models):
        teardown = _teardown_multigpu_patchers(orig_target)
        release_dynamic_pins(patcher)
        if teardown:
            gc.collect()
            model_management.soft_empty_cache()
        return
    try:
        for device in model_management.get_all_torch_devices():
            model_management.free_memory(1e30, device, keep)
    finally:
        drop_unloaded_models()
        teardown = _teardown_multigpu_patchers(orig_target)
        release_dynamic_pins(patcher)
        if teardown:
            gc.collect()
            model_management.soft_empty_cache()


def unload_models_of(sd_model):
    # restore the backups while the modules are whole, before the teardown
    modules = set()
    for objects in (getattr(sd_model, name, None) for name in ("forge_objects", "forge_objects_original", "forge_objects_after_applying_lora")):
        for obj in vars(objects).values() if objects is not None else ():
            _collect_patcher_models(obj, modules)
    cached = getattr(sd_model, "_dual_expert_cache", None)
    if cached is not None:
        _collect_patcher_models(cached[1], modules)
    keep = [m for m in model_management.current_loaded_models if m.model is None or id(m.model.model) not in modules]
    if len(keep) == len(model_management.current_loaded_models):
        seen_mg = set()
        teardown = False
        for objects in (getattr(sd_model, name, None) for name in ("forge_objects", "forge_objects_original", "forge_objects_after_applying_lora")):
            for obj in vars(objects).values() if objects is not None else ():
                teardown |= _teardown_multigpu_patchers(obj, seen_mg)
                release_dynamic_pins(obj)
        if cached is not None:
            teardown |= _teardown_multigpu_patchers(cached[1], seen_mg)
            release_dynamic_pins(cached[1])
            sd_model._dual_expert_cache = None
        if teardown:
            gc.collect()
            model_management.soft_empty_cache()
        return
    try:
        for device in model_management.get_all_torch_devices():
            model_management.free_memory(1e30, device, keep)
    finally:
        drop_unloaded_models()
        seen_mg = set()
        teardown = False
        for objects in (getattr(sd_model, name, None) for name in ("forge_objects", "forge_objects_original", "forge_objects_after_applying_lora")):
            for obj in vars(objects).values() if objects is not None else ():
                teardown |= _teardown_multigpu_patchers(obj, seen_mg)
                release_dynamic_pins(obj)
        if cached is not None:
            teardown |= _teardown_multigpu_patchers(cached[1], seen_mg)
            release_dynamic_pins(cached[1])
            sd_model._dual_expert_cache = None
        if teardown:
            gc.collect()
            model_management.soft_empty_cache()


def unload_delegate_of(root):
    delegate = getattr(root, "non_dynamic_delegate_model", None)
    if delegate is None:
        return
    target_id = id(delegate[0])
    keep = [m for m in model_management.current_loaded_models if m.model is None or id(m.model.model) != target_id]
    try:
        if len(keep) != len(model_management.current_loaded_models):
            for device in model_management.get_all_torch_devices():
                model_management.free_memory(1e30, device, keep)
    finally:
        drop_unloaded_models()
        teardown = _teardown_multigpu_patchers(delegate[0])
        release_dynamic_pins(delegate[0])
        root.non_dynamic_delegate_model = None
        root._non_dynamic_root_patcher = None
        if teardown:
            gc.collect()
            model_management.soft_empty_cache()
