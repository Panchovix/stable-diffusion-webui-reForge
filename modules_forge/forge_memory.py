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
    # an error inside free_memory leaves behind the entries it already unloaded, whose real_model None makes is_dead raise on every later load, and an entry without patcher cannot be unloaded
    model_management.current_loaded_models[:] = [m for m in model_management.current_loaded_models if m.real_model is not None and m.model is not None]


def unload_models_of(sd_model):
    # the patchers of a checkpoint restore their backups and leave current_loaded_models while its modules are whole, before a teardown takes them apart
    modules = set()
    for objects in (getattr(sd_model, name, None) for name in ("forge_objects", "forge_objects_original", "forge_objects_after_applying_lora")):
        for obj in vars(objects).values() if objects is not None else ():
            patcher = getattr(obj, "patcher", obj)
            if isinstance(patcher, ModelPatcher):
                modules.add(id(patcher.model))
    keep = [m for m in model_management.current_loaded_models if m.model is None or id(m.model.model) not in modules]
    if len(keep) == len(model_management.current_loaded_models):
        return
    try:
        for device in model_management.get_all_torch_devices():
            model_management.free_memory(1e30, device, keep)
    finally:
        drop_unloaded_models()
