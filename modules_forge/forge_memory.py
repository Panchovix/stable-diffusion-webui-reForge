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


def install_cleanup_models_gc(mm=model_management):
    orig = getattr(mm, "_orig_cleanup_models_gc", mm.cleanup_models_gc)
    mm._orig_cleanup_models_gc = orig

    def cleanup_models_gc():
        orig()
        for i in range(len(mm.current_loaded_models) - 1, -1, -1):
            cur = mm.current_loaded_models[i]
            if cur.is_dead():
                finalizer = getattr(cur, "model_finalizer", None)
                if finalizer is not None:
                    finalizer.detach()
                mm.current_loaded_models.pop(i)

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
        return
    try:
        for device in model_management.get_all_torch_devices():
            model_management.free_memory(1e30, device, keep)
    finally:
        drop_unloaded_models()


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
        if cached is not None:
            sd_model._dual_expert_cache = None
        return
    try:
        for device in model_management.get_all_torch_devices():
            model_management.free_memory(1e30, device, keep)
    finally:
        drop_unloaded_models()
        if cached is not None:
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
        root.non_dynamic_delegate_model = None
        root._non_dynamic_root_patcher = None
