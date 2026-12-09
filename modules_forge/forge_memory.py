import functools

import torch

from comfy.model_patcher import ModelPatcher
from modules_forge._comfy import model_management

VAE_ALWAYS_TILED = False
VAE_ENCODE_TILE_SIZE_X = 512
VAE_ENCODE_TILE_SIZE_Y = 512
VAE_DECODE_TILE_SIZE_X = 64
VAE_DECODE_TILE_SIZE_Y = 64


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
        next_obj = getattr(cur, "first_stage_model", None)
        if next_obj is None:
            next_obj = getattr(cur, "model", None)
        cur = next_obj
    return cur if hasattr(cur, "parameters") else None


def module_is_inference(target) -> bool:
    """Return True when target has parameters and all of them were built in inference mode."""
    mod = _unwrap_module(target)
    if mod is None:
        return False
    has_params = False
    for param in mod.parameters():
        has_params = True
        if not param.is_inference():
            return False
    return has_params


def _has_ordinary_params(targets) -> bool:
    if targets is None:
        return False
    items = list(targets) if isinstance(targets, (list, tuple, set)) else [targets]
    expanded = []
    for item in items:
        expanded.append(item)
        patcher = getattr(item, "model", item) if not isinstance(item, ModelPatcher) else item
        if hasattr(patcher, "model_patches_models"):
            expanded.extend(patcher.model_patches_models())
    for item in expanded:
        mod = _unwrap_module(item)
        if mod is not None:
            for param in mod.parameters():
                if not param.is_inference():
                    return True
    return False


def install_model_management_guards(mm=model_management):
    """Match ComfyUI model-management inference mode when moving ordinary weights."""
    specs = (
        ("load_models_gpu", lambda args, kwargs: args[0] if args else kwargs.get("models")),
        ("load_model_gpu", lambda args, kwargs: args[0] if args else kwargs.get("model")),
        ("free_memory", lambda _args, _kwargs: mm.current_loaded_models),
        ("unload_all_models", lambda _args, _kwargs: mm.current_loaded_models),
    )
    for attr, getter in specs:
        fn = getattr(mm, attr, None)
        if fn is None or getattr(fn, "_reforge_non_inference_guard", False):
            continue
        orig_attr = f"_orig_{attr}"
        if not hasattr(mm, orig_attr):
            setattr(mm, orig_attr, fn)
        orig = getattr(mm, orig_attr)

        @functools.wraps(orig)
        def wrapped(*args, _orig=orig, _getter=getter, **kwargs):
            if torch.is_inference_mode_enabled() and _has_ordinary_params(_getter(args, kwargs)):
                with torch.inference_mode(False), torch.no_grad():
                    return _orig(*args, **kwargs)
            return _orig(*args, **kwargs)

        wrapped._reforge_non_inference_guard = True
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


def unload_patcher(patcher):
    patcher = getattr(patcher, "patcher", patcher)
    if not isinstance(patcher, ModelPatcher):
        return
    modules = set()
    _collect_patcher_models(patcher, modules)
    keep = [m for m in model_management.current_loaded_models if m.model is None or id(m.model.model) not in modules]
    if len(keep) == len(model_management.current_loaded_models):
        release_dynamic_pins(patcher)
        return
    try:
        for device in model_management.get_all_torch_devices():
            model_management.free_memory(1e30, device, keep)
    finally:
        drop_unloaded_models()
        release_dynamic_pins(patcher)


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
        for objects in (getattr(sd_model, name, None) for name in ("forge_objects", "forge_objects_original", "forge_objects_after_applying_lora")):
            for obj in vars(objects).values() if objects is not None else ():
                release_dynamic_pins(obj)
        if cached is not None:
            release_dynamic_pins(cached[1])
            sd_model._dual_expert_cache = None
        return
    try:
        for device in model_management.get_all_torch_devices():
            model_management.free_memory(1e30, device, keep)
    finally:
        drop_unloaded_models()
        for objects in (getattr(sd_model, name, None) for name in ("forge_objects", "forge_objects_original", "forge_objects_after_applying_lora")):
            for obj in vars(objects).values() if objects is not None else ():
                release_dynamic_pins(obj)
        if cached is not None:
            release_dynamic_pins(cached[1])
            sd_model._dual_expert_cache = None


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
        release_dynamic_pins(delegate[0])
        root.non_dynamic_delegate_model = None
        root._non_dynamic_root_patcher = None
