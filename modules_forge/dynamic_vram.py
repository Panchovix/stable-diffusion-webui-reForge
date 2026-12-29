import contextlib

tracker = None


def after_stage():
    # execution.py of the pin after each node: the finally of execute(), then the RAM pressure check of the executor
    import comfy.memory_management
    import comfy.model_management

    if comfy.memory_management.aimdo_enabled:
        import comfy.model_prefetch
        import comfy.system_memory
        import comfy_aimdo.control
        import comfy_aimdo.model_vbar
        from modules_forge import args_parser, bootstrap

        if bootstrap.console_log_level(args_parser.args) == "DEBUG":
            comfy_aimdo.control.analyze()
        comfy.model_prefetch.cleanup_prefetch_queues()
        comfy.model_management.reset_cast_buffers()
        for model in comfy.model_management.loaded_models():
            if model is not None and model.is_dynamic():
                pins = getattr(model.model, "dynamic_pins", None)
                if isinstance(pins, dict):
                    for pin_state in pins.values():
                        if isinstance(pin_state, dict) and "active" in pin_state:
                            pin_state["active"] = False
        comfy_aimdo.model_vbar.vbars_reset_watermark_limits()
    try:
        from modules_forge import vram_pool
        vram_pool.release_all_rings()
    except ImportError:
        pass
    comfy.model_management.cleanup_ephemeral_models()
    if not comfy.memory_management.aimdo_enabled:
        return

    ram_shortfall = comfy.memory_management.RAM_CACHE_HEADROOM - comfy.system_memory.virtual_memory_available()
    if comfy.model_management.should_free_pins_for_ram_pressure(ram_shortfall):
        comfy.model_management.free_pins(ram_shortfall + 512 * (1024 ** 2))


@contextlib.contextmanager
def generation():
    # PromptExecutor.execute_async of the pin around a prompt, here around a generation, a nested one runs inside the outer
    global tracker
    import comfy.memory_management

    if not comfy.memory_management.aimdo_enabled or tracker is not None:
        yield
        return
    import comfy.model_management
    import comfy.model_patcher

    tracker = comfy.model_patcher.PromptModelTracker()
    ram_headroom = min(10.0, max(2.0, comfy.model_management.total_ram * 0.10 / 1024.0))
    comfy.memory_management.set_ram_cache_release_state(None, int(ram_headroom * (1024 ** 3)))
    comfy.model_management.cleanup_models_gc()
    try:
        yield
        if comfy.model_management.DISABLE_SMART_MEMORY:
            comfy.model_management.unload_all_models()
    except BaseException:
        after_stage()
        raise
    finally:
        comfy.memory_management.set_ram_cache_release_state(None, 0)
        tracker.end()
        tracker = None


def track_extra(models):
    if tracker is not None and models:
        tracker.add(list(models))


def track(objects):
    # PromptModelTracker.add of the pin with the models a generation uses, so their pins are freed last
    if tracker is not None:
        models = [objects.unet, objects.clip, objects.vae, getattr(objects, "audio_vae", None)]
        unet = getattr(objects, "unet", None)
        if unet is not None and hasattr(unet, "get_additional_models_with_key"):
            models.extend(unet.get_additional_models_with_key("multigpu"))
        tracker.add(models)
