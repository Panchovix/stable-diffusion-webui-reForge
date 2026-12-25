import contextlib
import torch
import comfy.model_management as model_management


def has_xpu() -> bool:
    return model_management.xpu_available


def has_mps() -> bool:
    return model_management.mps_mode()


def cuda_no_autocast(device_id=None) -> bool:
    return False


def get_cuda_device_id():
    return model_management.get_torch_device().index


def get_cuda_device_string():
    return str(model_management.get_torch_device())


def get_optimal_device_name():
    return model_management.get_torch_device().type


def get_optimal_device():
    return model_management.get_torch_device()


def get_device_for(task):
    return model_management.get_torch_device()


_TORCH_GC_MIN_FREE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB


def _should_skip_torch_gc() -> bool:
    if model_management.cpu_mode():
        return True
    if model_management.vram_state == model_management.VRAMState.HIGH_VRAM:
        return True
    try:
        dev = model_management.get_torch_device()
        if getattr(dev, "type", None) != "cuda":
            return False
        total = model_management.get_total_memory(dev)
        if total <= 0:
            return False
        free = model_management.get_free_memory(dev)
        threshold = max(_TORCH_GC_MIN_FREE_BYTES, int(total * 0.20))
        return free > threshold
    except Exception:
        return False


def torch_gc(force: bool = False):
    if not force and _should_skip_torch_gc():
        return
    model_management.soft_empty_cache()


def torch_npu_set_device():
    return


def enable_tf32():
    return


cpu: torch.device = torch.device("cpu")
fp8: bool = False
device: torch.device = model_management.get_torch_device()
device_interrogate: torch.device = model_management.text_encoder_device()  # for backward compatibility, not used now
device_gfpgan: torch.device = model_management.get_torch_device()  # will be managed by memory management system
device_esrgan: torch.device = model_management.get_torch_device()  # will be managed by memory management system
device_hat: torch.device = model_management.get_torch_device()  # will be managed by memory management system
device_dat: torch.device = model_management.get_torch_device()  # will be managed by memory management system
device_srformer: torch.device = model_management.get_torch_device()  # will be managed by memory management system
device_grl: torch.device = model_management.get_torch_device()  # will be managed by memory management system
device_omnisr: torch.device = model_management.get_torch_device()  # will be managed by memory management system
device_span: torch.device = model_management.get_torch_device()  # will be managed by memory management system
device_compact: torch.device = model_management.get_torch_device()  # will be managed by memory management system
device_codeformer: torch.device = model_management.get_torch_device()  # will be managed by memory management system
device_rcan: torch.device = model_management.get_torch_device()  # will be managed by memory management system
device_plksr: torch.device = model_management.get_torch_device()  # will be managed by memory management system
dtype: torch.dtype = model_management.unet_dtype()
dtype_vae: torch.dtype = model_management.vae_dtype()
dtype_unet: torch.dtype = model_management.unet_dtype()
dtype_inference: torch.dtype = model_management.unet_dtype()
unet_needs_upcast = False

_DEVICE_ATTRS = (
    "device",
    "device_gfpgan",
    "device_esrgan",
    "device_hat",
    "device_dat",
    "device_srformer",
    "device_grl",
    "device_omnisr",
    "device_span",
    "device_compact",
    "device_codeformer",
    "device_rcan",
    "device_plksr",
)


def set_device(new_device: torch.device):
    """Update module-level device and dtype references after switching the primary GPU."""
    global device_interrogate, dtype, dtype_vae, dtype_unet, dtype_inference
    import sys

    ns = globals()
    for attr in _DEVICE_ATTRS:
        ns[attr] = new_device
    device_interrogate = model_management.text_encoder_device()
    dtype = model_management.unet_dtype()
    dtype_vae = model_management.vae_dtype()
    dtype_unet = dtype
    dtype_inference = dtype

    shared_mod = sys.modules.get("modules.shared")
    if shared_mod is not None:
        shared_mod.device = new_device
        mem_mon = getattr(shared_mod, "mem_mon", None)
        if mem_mon is not None:
            mem_mon.device = new_device

    for mod_name, cache_attr in (
        ("modules.sd_vae_approx", "sd_vae_approx_models"),
        ("modules.sd_vae_taesd", "sd_vae_taesd_models"),
    ):
        mod = sys.modules.get(mod_name)
        cache = getattr(mod, cache_attr, None) if mod is not None else None
        if isinstance(cache, dict):
            cache.clear()


def cond_cast_unet(input):
    return input


def cond_cast_float(input):
    return input


nv_rng = None
patch_module_list = []


def manual_cast_forward(target_dtype):
    return


@contextlib.contextmanager
def manual_cast(target_dtype):
    return


def autocast(disable=False):
    return contextlib.nullcontext()


def without_autocast(disable=False):
    return contextlib.nullcontext()


class NansException(Exception):
    pass


def is_finite(val, _seen=None):
    if val is None:
        return True
    if getattr(val, "is_nested", False) and hasattr(val, "unbind"):
        return all(is_finite(item, _seen) for item in val.unbind())
    if isinstance(val, torch.Tensor):
        if getattr(val, "is_meta", False):
            return True
        return bool(torch.isfinite(val).all())
    if isinstance(val, (dict, list, tuple)) or hasattr(val, "samples") or (hasattr(val, "data") and not isinstance(val, (bytes, bytearray, memoryview, str))):
        if _seen is None:
            _seen = set()
        obj_id = id(val)
        if obj_id in _seen:
            return True
        _seen.add(obj_id)
        try:
            if isinstance(val, dict):
                return all(is_finite(v, _seen) for v in val.values())
            if isinstance(val, (list, tuple)):
                return all(is_finite(v, _seen) for v in val)
            if hasattr(val, "samples") and not is_finite(val.samples, _seen):
                return False
            if hasattr(val, "data") and not isinstance(val, (bytes, bytearray, memoryview, str)):
                data = val.data
                if data is not val and not is_finite(data, _seen):
                    return False
        finally:
            _seen.discard(obj_id)
    return True


def test_for_nans(x, where):
    from modules import shared

    if getattr(shared.cmd_opts, "disable_nan_check", False):
        return
    if not is_finite(x):
        raise NansException(
            f"A tensor with NaNs or Infs was produced in {where}. "
            "Use --disable-nan-check to bypass the check, enable upcast_attn for FP16 attention NaNs, or keep auto_vae_precision enabled."
        )


def first_time_calculation():
    return
