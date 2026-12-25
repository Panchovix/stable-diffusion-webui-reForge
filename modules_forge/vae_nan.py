import functools
import logging

import torch


def is_finite_output(out):
    from modules import devices

    return devices.is_finite(out)


def _supports_bf16(device):
    import comfy.model_management

    fn = getattr(comfy.model_management, "supports_bf16", None)
    if fn is not None:
        return bool(fn(device))
    try:
        return bool(comfy.model_management.should_use_bf16(device))
    except Exception:
        return False


def _unload_patcher(patcher):
    import comfy.model_management

    if patcher is None:
        return
    found = False
    for i in range(len(comfy.model_management.current_loaded_models) - 1, -1, -1):
        loaded = comfy.model_management.current_loaded_models[i]
        if getattr(loaded, "model", None) is patcher:
            loaded.model_unload()
            comfy.model_management.current_loaded_models.pop(i)
            found = True
    from modules_forge import forge_memory

    if not found and hasattr(patcher, "detach"):
        is_dyn = bool(getattr(patcher, "is_dynamic", lambda: False)())
        load_dev = getattr(patcher, "load_device", None)
        unpatch_all = not (is_dyn and load_dev is not None and comfy.model_management.is_device_cpu(load_dev))
        with forge_memory.match_inference_mode(patcher):
            patcher.detach(unpatch_all=unpatch_all)
    forge_memory.release_dynamic_pins(patcher)


_DYNAMIC_VBAR_ATTRS = ("_v", "_v_signature", "_v_weight", "_v_bias", "_v_block", "_v_relayout")


def reset_dynamic_vbars(first_stage):
    import comfy.model_management

    if first_stage is None:
        return
    vbars = getattr(first_stage, "dynamic_vbars", None)
    modules = list(first_stage.modules()) if hasattr(first_stage, "modules") else []
    has_vbars = isinstance(vbars, dict) and bool(vbars)
    has_v = any(hasattr(m, "_v") for m in modules)
    if not has_vbars and not has_v:
        return

    try:
        comfy.model_management.synchronize()
    except Exception:
        pass
    cleanup_casts = getattr(comfy.model_management, "cleanup_vbar_casts", None)
    if cleanup_casts is not None:
        try:
            cleanup_casts()
        except Exception:
            pass
    try:
        import comfy.model_prefetch
        for fn_name in ("cleanup_prefetch_queues", "cleanup_malloc_graph"):
            fn = getattr(comfy.model_prefetch, fn_name, None)
            if fn is not None:
                fn()
    except Exception:
        pass

    if isinstance(vbars, dict):
        for key in list(vbars.keys()):
            vbar = vbars.pop(key, None)
            if vbar is not None and hasattr(vbar, "close"):
                vbar.close()

    for m in modules:
        for attr in _DYNAMIC_VBAR_ATTRS:
            if hasattr(m, attr):
                delattr(m, attr)


def set_archived_model_dtype(first_stage, dtype):
    if first_stage is None or dtype is None or not hasattr(first_stage, "named_modules"):
        return
    for _, module in first_stage.named_modules():
        for param_name, param in module.named_parameters(recurse=False):
            if getattr(param, "is_floating_point", lambda: False)():
                setattr(module, f"{param_name}_comfy_model_dtype", dtype)
        for buf_name, buf in module.named_buffers(recurse=False):
            if getattr(buf, "is_floating_point", lambda: False)():
                setattr(module, f"{buf_name}_comfy_model_dtype", dtype)


def _cast_vae(vae, dtype):
    import comfy.model_management

    patcher = getattr(vae, "patcher", None)
    if patcher is not None:
        _unload_patcher(patcher)
    vae.vae_dtype = dtype
    first_stage = getattr(vae, "first_stage_model", None)
    if first_stage is not None:
        is_dynamic = bool(patcher is not None and getattr(patcher, "is_dynamic", lambda: False)())
        if is_dynamic:
            reset_dynamic_vbars(first_stage)
            set_archived_model_dtype(first_stage, dtype)
        else:
            if hasattr(first_stage, "to"):
                from modules_forge import forge_memory
                with torch.inference_mode(forge_memory.module_is_inference(first_stage)), torch.no_grad():
                    first_stage.to(dtype=dtype)
                forge_memory.invalidate_param_mode_cache(first_stage)
            if patcher is not None and hasattr(first_stage, "named_modules"):
                comfy.model_management.archive_model_dtypes(first_stage)


def decode_with_nan_fallback(vae, decode_fn, *, label="vae"):
    from modules import devices, shared

    out = decode_fn()
    if getattr(shared.cmd_opts, "disable_nan_check", False) or is_finite_output(out):
        return out

    if vae is not None:
        current_dtype = getattr(vae, "vae_dtype", None)
        device = getattr(vae, "device", None)
        retries = []
        if (
            getattr(shared.opts, "auto_vae_precision_bfloat16", False)
            and current_dtype not in (torch.bfloat16, torch.float32)
            and _supports_bf16(device)
        ):
            retries.append(torch.bfloat16)
        if getattr(shared.opts, "auto_vae_precision", True) and current_dtype != torch.float32:
            retries.append(torch.float32)

        for target_dtype in retries:
            logging.warning(
                "NaN/Inf detected in %s output (vae_dtype=%s); retrying with %s",
                label,
                current_dtype,
                target_dtype,
            )
            _cast_vae(vae, target_dtype)
            current_dtype = target_dtype
            out = decode_fn()
            if is_finite_output(out):
                return out

    devices.test_for_nans(out, label)
    return out


def decode_batch_with_nan_fallback(vae, decode_items_fn, *, label="vae"):
    """Run a multi-item decode inside a single NaN check / precision fallback cycle."""
    return decode_with_nan_fallback(vae, decode_items_fn, label=label)


def sync_disable_mmap():
    import comfy.cli_args
    import comfy.utils
    from modules import shared

    enabled = bool(
        getattr(shared.cmd_opts, "disable_mmap", False)
        or getattr(shared.opts, "disable_mmap_load_safetensors", False)
    )
    comfy.cli_args.args.disable_mmap = enabled
    comfy.utils.DISABLE_MMAP = enabled
    return enabled


def _is_upcast_attn_enabled():
    from modules import shared

    return bool(
        (getattr(shared.cmd_opts, "force_upcast_attention", False) or getattr(shared.opts, "upcast_attn", False))
        and not getattr(shared.cmd_opts, "dont_upcast_attention", False)
    )


def sync_upcast_attn():
    import comfy.cli_args
    import comfy.ldm.modules.attention as comfy_attn
    import comfy.model_management

    enabled = _is_upcast_attn_enabled()
    comfy.cli_args.args.force_upcast_attention = enabled
    comfy_attn.FORCE_UPCAST_ATTENTION_DTYPE = comfy.model_management.force_upcast_attention_dtype()

    current = comfy_attn.attention_pytorch
    if not hasattr(current, "_orig_attention_pytorch"):
        orig = current

        @functools.wraps(orig)
        def _upcast_attention_pytorch(*args, **kwargs):
            q = args[0] if len(args) > 0 else kwargs.get("q")
            k = args[1] if len(args) > 1 else kwargs.get("k")
            v = args[2] if len(args) > 2 else kwargs.get("v")
            if (
                _is_upcast_attn_enabled()
                and isinstance(q, torch.Tensor)
                and isinstance(k, torch.Tensor)
                and isinstance(v, torch.Tensor)
                and q.dtype == torch.float16
            ):
                new_args = list(args)
                new_kwargs = dict(kwargs)
                if len(new_args) > 0:
                    new_args[0] = q.to(torch.float32)
                elif "q" in new_kwargs:
                    new_kwargs["q"] = q.to(torch.float32)
                if len(new_args) > 1:
                    new_args[1] = k.to(torch.float32)
                elif "k" in new_kwargs:
                    new_kwargs["k"] = k.to(torch.float32)
                if len(new_args) > 2:
                    new_args[2] = v.to(torch.float32)
                elif "v" in new_kwargs:
                    new_kwargs["v"] = v.to(torch.float32)

                mask = new_args[4] if len(new_args) > 4 else new_kwargs.get("mask")
                if isinstance(mask, torch.Tensor) and mask.is_floating_point() and mask.dtype == torch.float16:
                    if len(new_args) > 4:
                        new_args[4] = mask.to(torch.float32)
                    elif "mask" in new_kwargs:
                        new_kwargs["mask"] = mask.to(torch.float32)

                out = orig(*new_args, **new_kwargs)
                return out.to(torch.float16) if isinstance(out, torch.Tensor) else out
            return orig(*args, **kwargs)

        _upcast_attention_pytorch._orig_attention_pytorch = orig
        _upcast_attention_pytorch.container_function = getattr(orig, "container_function", None)
        comfy_attn.attention_pytorch = _upcast_attention_pytorch
        if comfy_attn.optimized_attention is orig:
            comfy_attn.optimized_attention = _upcast_attention_pytorch

    return enabled
