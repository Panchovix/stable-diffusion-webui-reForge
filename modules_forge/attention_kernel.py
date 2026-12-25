import functools
import logging

import torch

CHOICES = ["Automatic", "pytorch", "xformers", "flash", "sage", "sage3", "ck", "sdnq"]
GLOBAL_NAMES = {
    "attention_pytorch": "pytorch",
    "attention_xformers": "xformers",
    "attention_flash": "flash",
    "attention_sage": "sage",
    "attention_comfy_kitchen_int8": "ck",
    "attention_sdnq_reforge": "sdnq",
    "attention_split": "split",
    "attention_sub_quad": "sub_quad",
    "attention_basic": "basic",
}


def fix_flash_fake(op=None):
    # flash-attn allocates its output with empty_like(q), comfy's fake returns it contiguous and inductor asserts on
    # the strides when q is a transposed view (Krea2, Flux.2 Klein), upstream PR #15044
    from torch._library.custom_ops import CustomOpDef
    if op is None:
        import comfy.ldm.modules.attention as comfy_attention
        op = getattr(comfy_attention, "flash_attn_wrapper", None)
    if not isinstance(op, CustomOpDef):
        return False

    def flash_attn_fake(q, k, v, dropout_p=0.0, causal=False, softmax_scale=-1.0):
        # flash-attn makes q contiguous first when its last dim is not unit-stride (maybe_contiguous)
        return torch.empty_like(q if q.stride(-1) == 1 else q.contiguous())

    op.register_fake(flash_attn_fake)
    return True


try:
    fix_flash_fake()
except Exception as e:
    print(f"flash attention fake kernel not patched: {e}")


def guarded_attention(kernel_name, kernel_fn, fallback_fn):
    # one per model: after the first kernel error the model stays on the fallback, so a run is not a mix of both kernels and a failing compile is not retried
    # an out of memory error is not a kernel error: it propagates and the kernel is kept
    failed = False
    verified = False

    def attention_guarded(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
        nonlocal failed, verified
        # under compile dynamo traces the kernel itself, as without the guard
        if torch.compiler.is_compiling():
            return kernel_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
        if not failed:
            try:
                out = kernel_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
                verified = True
                return out
            except torch.OutOfMemoryError:
                raise
            except Exception as e:
                failed = True
                logging.error("Error running %s attention: %s, using pytorch attention instead.", kernel_name, e)
        return fallback_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

    kernel_container_fn = getattr(kernel_fn, "container_function", None)
    if kernel_container_fn is not None:
        def attention_guarded_containers(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
            nonlocal failed, verified
            if torch.compiler.is_compiling():
                return kernel_container_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
            if not failed:
                # Hold backup refs only until the first call verifies the kernel works on this GPU/model;
                # subsequent calls preserve early-free VRAM savings from prequantization containers.
                saved = (q.peek(), k.peek(), v.peek()) if not verified else None
                try:
                    out = kernel_container_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
                    verified = True
                    return out
                except torch.OutOfMemoryError:
                    raise
                except Exception as e:
                    failed = True
                    logging.error("Error running %s attention: %s, using pytorch attention instead.", kernel_name, e)
                    if saved is not None:
                        q_raw, k_raw, v_raw = saved
                        return fallback_fn(q_raw, k_raw, v_raw, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
                    if q.tensor is not None and k.tensor is not None and v.tensor is not None:
                        return fallback_fn(q.take(), k.take(), v.take(), heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
                    raise
            return fallback_fn(q.take(), k.take(), v.take(), heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

        attention_guarded.container_function = attention_guarded_containers

    attention_guarded.kernel_name = kernel_name
    return attention_guarded


def option():
    from modules import shared
    return getattr(shared.opts, "attention_kernel", "Automatic")


@functools.cache
def unavailable_notice(name):
    from modules_forge import args_parser, bootstrap
    # the backend registers xformers only when it was launched with --xformers
    if name == "xformers" and not bootstrap.xformers_requested(args_parser.args):
        print("Attention kernel xformers needs --xformers on the command line, following the command line flags")
        return
    if name == "sdnq":
        from modules_forge import attention_sdnq
        ok, reason = attention_sdnq.available()
        if not ok and reason:
            print(f"Attention kernel sdnq is not available ({reason}), following the command line flags")
            return
    print(f"Attention kernel {name} is not available, following the command line flags")


def attention_ck_reforge(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    import comfy.ldm.modules.attention as comfy_attention
    dim_head = q.shape[-1] if skip_reshape else q.shape[-1] // heads
    if q.device.type != "cuda" or dim_head <= 0 or dim_head > 256 or (kwargs.get("low_precision_attention", True) is False and q.dtype == torch.float32):
        return comfy_attention.attention_pytorch(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
    if not torch.compiler.is_compiling():
        if q.stride(-1) != 1:
            q = q.contiguous()
        if k.stride(-1) != 1:
            k = k.contiguous()
        if v.stride(-1) != 1:
            v = v.contiguous()
    fn = comfy_attention.get_attention_function("comfy_kitchen_int8", comfy_attention.attention_comfy_kitchen_int8)
    return fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)


def _attention_ck_reforge_containers(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    import comfy.ldm.modules.attention as comfy_attention
    q_t = q.peek()
    dim_head = q_t.shape[-1] if skip_reshape else q_t.shape[-1] // heads
    if q_t.device.type != "cuda" or dim_head <= 0 or dim_head > 256 or (kwargs.get("low_precision_attention", True) is False and q_t.dtype == torch.float32):
        return comfy_attention.attention_pytorch(q.take(), k.take(), v.take(), heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
    fn = comfy_attention.get_attention_function("comfy_kitchen_int8", comfy_attention.attention_comfy_kitchen_int8)
    c_fn = getattr(fn, "container_function", None)
    if c_fn is None:
        return attention_ck_reforge(q.take(), k.take(), v.take(), heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
    if not torch.compiler.is_compiling():
        for container in (q, k, v):
            t = container.peek()
            if t.stride(-1) != 1:
                container.tensor = t.contiguous()
    return c_fn(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)


attention_ck_reforge.container_function = _attention_ck_reforge_containers


def backend_function(name):
    import comfy.ldm.modules.attention as comfy_attention
    if name == "ck":
        return attention_ck_reforge
    if name == "sdnq":
        from modules_forge import attention_sdnq
        return attention_sdnq.function()
    return getattr(comfy_attention, f"attention_{name}", None)


def resolve(name, load_device):
    import comfy.ldm.modules.attention as comfy_attention
    if name == "pytorch":
        return comfy_attention.attention_pytorch
    if name in ("xformers", "flash"):
        # comfy registers them only when the package is installed (xformers also needs xformers enabled)
        return comfy_attention.get_attention_function(name, None)
    if name == "ck":
        fn = comfy_attention.get_attention_function("comfy_kitchen_int8", None)
        if fn is None:
            return None
        if fn is comfy_attention.attention_comfy_kitchen_int8:
            import comfy_kitchen
            if not comfy_kitchen.int8_attention_is_available(load_device):
                return None
            return attention_ck_reforge
        return fn
    if name == "sage":
        from modules_forge import attention_sage
        if not attention_sage.available():
            return None
        attention_sage.register()
        return attention_sage.attention_sage_reforge
    if name == "sage3":
        from modules_forge import attention_sage3
        return attention_sage3.function(load_device)
    if name == "sdnq":
        from modules_forge import attention_sdnq
        fn = attention_sdnq.function(load_device)
        if fn is not None:
            attention_sdnq.register()
        return fn
    return None


def global_name():
    import comfy.ldm.modules.attention as comfy_attention
    name = getattr(comfy_attention.optimized_attention, "__name__", str(comfy_attention.optimized_attention))
    return GLOBAL_NAMES.get(name, name)


def infotext(sd_model):
    # the backend default stays out, so references recorded with it do not change
    name = getattr(sd_model, "attention_kernel", None)
    return None if name in (None, global_name()) else name


def effective_default_name():
    from modules_forge import args_parser
    args = getattr(args_parser, "args", None)
    if getattr(args, "use_sage_attention3", False):
        return "sage3"
    if getattr(args, "use_sage_attention", False):
        return "sage"
    if getattr(args, "use_ck_attention", False):
        return "ck"
    return global_name()


def active_info(sd_model=None):
    if sd_model is None:
        from modules import sd_models
        sd_model = getattr(getattr(sd_models, "model_data", None), "sd_model", None)
    selected = option()
    active = getattr(sd_model, "attention_kernel", None) if sd_model is not None else None
    if active:
        return active, f"active on loaded model, setting: {selected}"
    if selected != "Automatic":
        return selected, "selected setting, no model loaded yet"
    return effective_default_name(), "default for Automatic, no model loaded yet"


def status_html(sd_model=None):
    import html
    active, source_desc = active_info(sd_model)
    return (
        f'<div class="attention-kernel-status" style="padding:4px 8px;margin:2px 0;">'
        f'<strong>Active attention kernel:</strong> <code>{html.escape(str(active))}</code> '
        f'({html.escape(source_desc)}; changing it reloads the active model on the go without restarting the server, '
        f'except <code>xformers</code> which requires <code>--xformers</code> at startup)'
        f'</div>'
    )
