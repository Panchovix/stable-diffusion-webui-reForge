import contextlib
from functools import wraps
import logging
import threading
import warnings
from typing import Callable

import numpy as np
import torch
import tqdm
from PIL import Image

from modules import devices, shared, torch_utils

logger = logging.getLogger(__name__)

_SPANDREL_PATCHED = False
_SESSION_LOCAL = threading.local()
_GPU_LANCZOS_MAX_WEIGHT_BYTES = 128 * 1024 * 1024
_DEFAULT_DTYPE_LOCK = threading.Lock()
_BF16_DEFAULT_DTYPE_ARCHS = frozenset({"ATD", "DAT", "DRCT", "HAT", "SwinIR", "Swin2SR", "SRFormer", "RGT"})
_BF16_AUTOCAST_ARCHS = frozenset({"GRL"})


class _UpscalerSessionState:
    def __init__(self):
        self.depth = 0
        self.prepared_devices: set[str] = set()
        self.sd_unloaded = False
        self.resident_models: dict[int, tuple[object, object]] = {}
        self.cleanup_callbacks: dict[object, Callable[[], None]] = {}
        self.target_size_stack: list[tuple[int, int] | None] = []


def _session_state() -> _UpscalerSessionState:
    state = getattr(_SESSION_LOCAL, "state", None)
    if state is None:
        state = _UpscalerSessionState()
        _SESSION_LOCAL.state = state
    return state


def is_upscaler_session_active() -> bool:
    return _session_state().depth > 0


def register_session_cleanup(key, callback: Callable[[], None]) -> None:
    state = _session_state()
    if state.depth > 0:
        state.cleanup_callbacks[key] = callback


def should_unload_sd_for_upscale() -> bool:
    state = _session_state()
    if state.depth <= 0:
        return True
    if state.sd_unloaded:
        return False
    state.sd_unloaded = True
    return True


def prepare_upscaler_memory(device=None) -> None:
    """Prepare inference memory once per device inside an upscaler session (or immediately outside)."""
    state = _session_state()
    key = str(device) if device is not None else "default"
    if state.depth > 0 and key in state.prepared_devices:
        return
    from modules_forge import forge_util

    forge_util.prepare_free_memory()
    if state.depth > 0:
        state.prepared_devices.add(key)


@contextlib.contextmanager
def upscale_target_size(dest_w: int | None, dest_h: int | None):
    """Hint final target (width, height) so GPU-composited upscalers can downscale before D2H."""
    state = _session_state()
    hint = (int(dest_w), int(dest_h)) if (dest_w and dest_h and dest_w > 0 and dest_h > 0) else None
    state.target_size_stack.append(hint)
    try:
        yield
    finally:
        state.target_size_stack.pop()


def get_upscale_target_size() -> tuple[int, int] | None:
    stack = _session_state().target_size_stack
    return stack[-1] if stack else None


def _is_high_vram() -> bool:
    try:
        import comfy.model_management as model_management

        return model_management.vram_state == model_management.VRAMState.HIGH_VRAM
    except Exception:
        return False


def _is_oom_error(exc: BaseException) -> bool:
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _try_model_device(model):
    try:
        return torch_utils.get_param(model).device
    except Exception:
        return None


def _move_model_outside_inference(model, device) -> None:
    with torch.inference_mode(False), torch.no_grad():
        model.to(device)
    try:
        from modules_forge import forge_memory
        forge_memory.invalidate_param_mode_cache(model)
    except Exception:
        pass


def _evict_other_resident_models(state: _UpscalerSessionState, keep_id: int, device=None) -> bool:
    evicted = False
    for mid in list(state.resident_models.keys()):
        if mid == keep_id:
            continue
        other_model, other_dev = state.resident_models[mid]
        if device is not None and other_dev != device:
            continue
        state.resident_models.pop(mid, None)
        try:
            _move_model_outside_inference(other_model, devices.cpu)
            evicted = True
        except Exception:
            logger.warning("Failed to offload resident upscaler model to CPU", exc_info=True)
    if evicted:
        devices.torch_gc()
    return evicted


def ensure_model_on_device(model, device) -> None:
    """Move an upscaler model to `device`, keeping it resident across an active `upscaler_session`."""
    state = _session_state()
    mid = id(model)
    if state.depth > 0 and mid in state.resident_models:
        _, resident_dev = state.resident_models[mid]
        if resident_dev == device:
            current_dev = _try_model_device(model)
            if current_dev is None or current_dev == device:
                return

    if state.depth > 0 and state.resident_models and not _is_high_vram():
        _evict_other_resident_models(state, keep_id=mid, device=device)

    try:
        _move_model_outside_inference(model, device)
    except Exception as exc:
        if state.depth > 0 and _is_oom_error(exc) and _evict_other_resident_models(state, keep_id=mid):
            _move_model_outside_inference(model, device)
        else:
            raise

    if state.depth > 0:
        state.resident_models[mid] = (model, device)


def offload_model_if_needed(model) -> None:
    """Offload model immediately outside a session; defer until session exit inside a session."""
    state = _session_state()
    if state.depth > 0:
        return
    _move_model_outside_inference(model, devices.cpu)
    devices.torch_gc()


@contextlib.contextmanager
def upscaler_session():
    """Keep upscalers resident on device across a batch/multi-pass run and offload cleanly on exit."""
    state = _session_state()
    state.depth += 1
    try:
        yield
    finally:
        state.depth -= 1
        if state.depth == 0:
            had_work = bool(state.resident_models or state.cleanup_callbacks)
            models_to_offload = list(state.resident_models.values())
            callbacks = list(state.cleanup_callbacks.values())
            state.resident_models.clear()
            state.cleanup_callbacks.clear()
            state.prepared_devices.clear()
            state.sd_unloaded = False

            for model, _ in models_to_offload:
                try:
                    _move_model_outside_inference(model, devices.cpu)
                except Exception:
                    logger.warning("Failed to offload upscaler model at session exit", exc_info=True)
            for cb in callbacks:
                try:
                    cb()
                except Exception:
                    logger.warning("Failed running upscaler session cleanup callback", exc_info=True)
            if had_work:
                devices.torch_gc()


def try_patch_spandrel() -> bool:
    """Patch Spandrel RRDB/ResidualDenseBlock_5C to reuse a single preallocated buffer in inference."""
    global _SPANDREL_PATCHED
    if _SPANDREL_PATCHED:
        return True
    try:
        from spandrel.architectures.__arch_helpers.block import RRDB, ResidualDenseBlock_5C

        if getattr(ResidualDenseBlock_5C, "_reforge_buf_patched", False):
            _SPANDREL_PATCHED = True
            return True

        _orig_init = ResidualDenseBlock_5C.__init__
        _orig_5c_forward = ResidualDenseBlock_5C.forward
        _orig_rrdb_forward = RRDB.forward

        @wraps(_orig_init)
        def _rdb5c_init(self, nf=64, kernel_size=3, gc=32, *args, **kwargs):
            _orig_init(self, nf, kernel_size, gc, *args, **kwargs)
            self.nf = nf
            self.gc = gc

        @wraps(_orig_5c_forward)
        def _rdb5c_forward(self, x: torch.Tensor):
            nf = getattr(self, "nf", None)
            gc = getattr(self, "gc", None)
            if self.training or nf is None or gc is None or x.ndim != 4 or x.shape[1] != nf:
                return _orig_5c_forward(self, x)

            b, _, h, w = x.shape
            x1 = self.conv1(x)
            if x1.shape[2:] != (h, w) or x1.shape[1] != gc:
                return _orig_5c_forward(self, x)

            buf = torch.empty((b, nf + 4 * gc, h, w), dtype=x.dtype, device=x.device)
            buf[:, :nf].copy_(x)
            buf[:, nf : nf + gc].copy_(x1)

            x2 = self.conv2(buf[:, : nf + gc])
            if self.conv1x1:
                x2.add_(self.conv1x1(x))
            buf[:, nf + gc : nf + 2 * gc].copy_(x2)

            x3 = self.conv3(buf[:, : nf + 2 * gc])
            buf[:, nf + 2 * gc : nf + 3 * gc].copy_(x3)

            x4 = self.conv4(buf[:, : nf + 3 * gc])
            if self.conv1x1:
                x4.add_(x2)
            buf[:, nf + 3 * gc : nf + 4 * gc].copy_(x4)

            x5 = self.conv5(buf)
            return x5.mul_(0.2).add_(x)

        @wraps(_orig_rrdb_forward)
        def _rrdb_forward(self, x: torch.Tensor):
            if self.training:
                return _orig_rrdb_forward(self, x)
            return self.RDB3(self.RDB2(self.RDB1(x))).mul_(0.2).add_(x)

        ResidualDenseBlock_5C.__init__ = _rdb5c_init
        ResidualDenseBlock_5C.forward = _rdb5c_forward
        ResidualDenseBlock_5C._reforge_buf_patched = True
        RRDB.forward = _rrdb_forward
        _SPANDREL_PATCHED = True
        return True
    except Exception as exc:
        logger.debug("Skipped Spandrel RRDB buffer patch: %s: %s", type(exc).__name__, exc)
        return False


def pil_image_to_torch_bgr(img: Image.Image) -> torch.Tensor:
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    arr = np.array(rgb, dtype=np.uint8, copy=True)
    arr = arr[:, :, ::-1]  # flip RGB to BGR
    arr = np.transpose(arr, (2, 0, 1))  # HWC to CHW
    arr = np.ascontiguousarray(arr, dtype=np.float32) * (1.0 / 255.0)  # Rescale to [0, 1]
    return torch.from_numpy(arr)


def pil_rgb_to_tensor_bgr(img: Image.Image, device, dtype: torch.dtype) -> torch.Tensor:
    """Transfer uint8 RGB to `device` (8x smaller H2D than float64) and normalize to BCHW BGR on device."""
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    dev = torch.device(device) if isinstance(device, str) else device
    if getattr(dev, "type", "cpu") != "cpu":
        arr = np.asarray(rgb, dtype=np.uint8)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            tensor = torch.from_numpy(arr).to(device=dev)
    else:
        tensor = torch.from_numpy(np.array(rgb, dtype=np.uint8, copy=True)).to(device=dev)
    tensor = tensor.to(dtype=dtype).mul_(1.0 / 255.0).permute(2, 0, 1)
    return tensor[[2, 1, 0], ...].unsqueeze(0).contiguous()


def torch_bgr_to_pil_image(tensor: torch.Tensor, *, consume: bool = False) -> Image.Image:
    if tensor.ndim == 4:
        # If we're given a tensor with a batch dimension, squeeze it out
        # (but only if it's a batch of size 1).
        if tensor.shape[0] != 1:
            raise ValueError(f"{tensor.shape} does not describe a BCHW tensor")
        tensor = tensor.squeeze(0)
    assert tensor.ndim == 3, f"{tensor.shape} does not describe a CHW tensor"
    # Clamp, rescale and round in-place on the tensor's device, then copy uint8 (4x less data than float32) to CPU.
    can_inplace = consume and tensor.dtype == torch.float32 and (not tensor.is_inference() or torch.is_inference_mode_enabled())
    work = tensor if can_inplace else tensor.to(dtype=torch.float32, copy=True)
    work.mul_(255.0).round_().clamp_(0.0, 255.0)
    arr = work.to(torch.uint8).flip(0).permute(1, 2, 0).contiguous()  # BGR to RGB, CHW to HWC
    return Image.fromarray(arr.cpu().numpy(), "RGB")


def _lanczos3_weight_matrix(in_size: int, out_size: int, device: torch.device) -> torch.Tensor:
    """Build normalized separable Lanczos-3 resampling matrix of shape `(in_size, out_size)`."""
    scale = in_size / out_size
    filter_scale = max(1.0, scale)
    centers = (torch.arange(out_size, device=device, dtype=torch.float32) + 0.5) * scale - 0.5
    in_coords = torch.arange(in_size, device=device, dtype=torch.float32)
    dist = (in_coords[:, None] - centers[None, :]) / filter_scale
    weights = torch.sinc(dist) * torch.sinc(dist * (1.0 / 3.0))
    weights.mul_((dist.abs() < 3.0).to(torch.float32))
    weights.div_(weights.sum(dim=0, keepdim=True).clamp_min_(1e-8))
    return weights


@torch.inference_mode()
def resize_lanczos3_tensor(tensor: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
    """Separable Lanczos-3 resize on a `(B, C, H, W)` tensor matching `PIL.Image.Resampling.LANCZOS`."""
    in_h, in_w = int(tensor.shape[-2]), int(tensor.shape[-1])
    if in_h == out_h and in_w == out_w:
        return tensor
    device = tensor.device
    matmul_dtype = (
        tensor.dtype
        if device.type != "cpu" and tensor.dtype in (torch.float16, torch.float32)
        else torch.float32
    )
    t = tensor if tensor.dtype == matmul_dtype else tensor.to(dtype=matmul_dtype)

    if in_w != out_w:
        w_w = _lanczos3_weight_matrix(in_w, out_w, device)
        if w_w.dtype != matmul_dtype:
            w_w = w_w.to(dtype=matmul_dtype)
        t = torch.matmul(t, w_w)
        del w_w

    if in_h != out_h:
        w_h = _lanczos3_weight_matrix(in_h, out_h, device).transpose(0, 1).contiguous()
        if w_h.dtype != matmul_dtype:
            w_h = w_h.to(dtype=matmul_dtype)
        t = torch.matmul(w_h, t)
        del w_h

    return t.clamp_(0.0, 1.0)


def maybe_resize_lanczos3_tensor(tensor: torch.Tensor, dest_h: int, dest_w: int) -> torch.Tensor:
    """Downscale an upscaled GPU tensor via separable Lanczos-3 when safe and beneficial."""
    if tensor.device.type == "cpu":
        return tensor
    in_h, in_w = int(tensor.shape[-2]), int(tensor.shape[-1])
    if dest_h <= 0 or dest_w <= 0 or in_h < dest_h or in_w < dest_w or (in_h == dest_h and in_w == dest_w):
        return tensor
    if (in_w * dest_w + in_h * dest_h) * 4 > _GPU_LANCZOS_MAX_WEIGHT_BYTES:
        return tensor
    try:
        return resize_lanczos3_tensor(tensor, dest_h, dest_w)
    except Exception as exc:
        if _is_oom_error(exc):
            logger.warning("GPU Lanczos downscale ran out of memory, falling back to CPU PIL resize")
            devices.torch_gc(force=True)
            return tensor
        raise


def _model_arch_name(model) -> str:
    arch = getattr(model, "architecture", None)
    if arch is not None:
        name = getattr(arch, "id", None) or getattr(arch, "name", None)
        if name:
            return str(name)
    inner = getattr(model, "model", model)
    return type(inner).__name__


def _call_with_dtype_guard(model, tile_tensor: torch.Tensor, *, use_autocast: bool = False) -> torch.Tensor:
    """Execute `model(tile_tensor)` with process-locked default dtype + device context (and optional autocast)."""
    can_autocast = use_autocast and (
        tile_tensor.device.type != "cpu" or tile_tensor.dtype == torch.bfloat16
    )
    with _DEFAULT_DTYPE_LOCK:
        prev_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(tile_tensor.dtype)
            with torch.device(tile_tensor.device):
                if can_autocast:
                    with torch.autocast(device_type=tile_tensor.device.type, dtype=tile_tensor.dtype):
                        return model(tile_tensor)
                return model(tile_tensor)
        finally:
            torch.set_default_dtype(prev_dtype)


def _run_upscaler_tensor(model, tensor: torch.Tensor) -> torch.Tensor:
    """Run an upscaler module on a tensor tile with Spandrel BF16 dtype/device guard and FP32 fallback."""
    param = torch_utils.get_param(model)

    with torch.inference_mode():
        tile_tensor = tensor if (tensor.device == param.device and tensor.dtype == param.dtype) else tensor.to(device=param.device, dtype=param.dtype)
        with devices.without_autocast():
            if param.dtype != torch.float32:
                arch = _model_arch_name(model)
                if getattr(model, "_needs_bf16_autocast_guard", False) or arch in _BF16_AUTOCAST_ARCHS:
                    try:
                        return _call_with_dtype_guard(model, tile_tensor, use_autocast=True)
                    except RuntimeError as error:
                        if param.dtype != torch.bfloat16 or not hasattr(model, "float"):
                            raise
                        logger.warning("Upscaler model %s does not run in bfloat16 even with autocast guard, using float32: %s", arch, error)
                        with torch.inference_mode(False), torch.no_grad():
                            model.float()
                        return model(tile_tensor.float())
                if getattr(model, "_needs_default_dtype_guard", False) or arch in _BF16_DEFAULT_DTYPE_ARCHS:
                    try:
                        return _call_with_dtype_guard(model, tile_tensor, use_autocast=False)
                    except RuntimeError as error:
                        if param.dtype != torch.bfloat16 or _is_oom_error(error):
                            raise
                        try:
                            out = _call_with_dtype_guard(model, tile_tensor, use_autocast=True)
                            try:
                                model._needs_bf16_autocast_guard = True
                            except Exception:
                                pass
                            return out
                        except RuntimeError as error2:
                            if not hasattr(model, "float") or _is_oom_error(error2):
                                raise
                            logger.warning("Upscaler model %s does not run in bfloat16, using float32: %s", arch, error2)
                            with torch.inference_mode(False), torch.no_grad():
                                model.float()
                            return model(tile_tensor.float())
            try:
                return model(tile_tensor)
            except RuntimeError as error:
                if param.dtype == torch.float32 or _is_oom_error(error):
                    raise
                # Retry under default_dtype + device guard (fixes Spandrel transformer masks built in FP32/CPU),
                # then autocast guard (fixes GRL-style mixed linear ops), before downgrading to FP32.
                try:
                    out = _call_with_dtype_guard(model, tile_tensor, use_autocast=False)
                    try:
                        model._needs_default_dtype_guard = True
                    except Exception:
                        pass
                    return out
                except RuntimeError as guard_err:
                    if _is_oom_error(guard_err):
                        raise
                    try:
                        out = _call_with_dtype_guard(model, tile_tensor, use_autocast=True)
                        try:
                            model._needs_bf16_autocast_guard = True
                        except Exception:
                            pass
                        return out
                    except RuntimeError as autocast_err:
                        if param.dtype != torch.bfloat16 or not hasattr(model, "float") or _is_oom_error(autocast_err):
                            raise error
                        logger.warning("Upscaler model does not run in bfloat16, using float32: %s", autocast_err)
                        with torch.inference_mode(False), torch.no_grad():
                            model.float()
                        return model(tile_tensor.float())


def upscale_pil_patch(model, img: Image.Image) -> Image.Image:
    """
    Upscale a given PIL image using the given model.
    """
    with torch.inference_mode():
        param = torch_utils.get_param(model)
        tensor = pil_rgb_to_tensor_bgr(img, param.device, param.dtype)
        return torch_bgr_to_pil_image(_run_upscaler_tensor(model, tensor), consume=True)


def upscale_with_offload(
    model: Callable[[torch.Tensor], torch.Tensor],
    img: Image.Image,
    *,
    device,
    tile_size: int,
    tile_overlap: int = 0,
    desc="tiled upscale",
) -> Image.Image:
    """Move a Spandrel upscaler to device for inference, then offload back to CPU (or defer in session)."""
    ensure_model_on_device(model, device)
    try:
        return upscale_with_model(
            model=model,
            img=img,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            desc=desc,
        )
    finally:
        offload_model_if_needed(model)


def _model_tile_constraints(model) -> tuple[bool, int]:
    """Read `(clamp_last_to_full_tile, min_tile_size)` from Spandrel `size_requirements` if present."""
    req = getattr(model, "size_requirements", None)
    if req is None:
        return False, 0
    square = bool(getattr(req, "square", False))
    minimum = int(getattr(req, "minimum", 0) or 0)
    return square, minimum


def _tile_starts(
    length: int,
    tile_size: int,
    overlap: int,
    *,
    clamp_last: bool = False,
    min_tile: int = 0,
):
    """Compute tile start offsets; crop edge tiles by default while enforcing a healthy minimum edge."""
    if length <= tile_size:
        return [0]
    effective_overlap = max(0, min(overlap, tile_size - 1))
    stride = max(1, tile_size - effective_overlap)
    min_edge = (
        tile_size
        if clamp_last
        else min(tile_size, max(min_tile, effective_overlap * 2 if effective_overlap > 0 else 1))
    )
    starts = [0]
    while starts[-1] + tile_size < length:
        nxt = starts[-1] + stride
        if clamp_last:
            nxt = min(nxt, length - tile_size)
        elif length - nxt < min_edge:
            nxt = max(0, length - min_edge)
        if nxt <= starts[-1]:
            break
        starts.append(nxt)
    return starts


def _axis_ramp(
    length: int,
    ov: int,
    at_start: bool,
    at_end: bool,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a 1D feathered blend profile along one axis, keeping outer borders at 1.0."""
    w = torch.ones(length, device=device, dtype=dtype)
    if ov <= 0 or (at_start and at_end):
        return w
    max_r = length if (at_start or at_end) else (length // 2)
    r = min(ov, max_r)
    if r <= 0:
        return w
    if not at_start:
        w[:r] = torch.arange(1, r + 1, device=device, dtype=dtype) / (r + 1)
    if not at_end:
        w[-r:] = torch.arange(r, 0, -1, device=device, dtype=dtype) / (r + 1)
    return w


@torch.inference_mode()
def upscale_tensor_tiles(
    model: Callable[[torch.Tensor], torch.Tensor],
    tensor: torch.Tensor,
    tile_size: int,
    tile_overlap: int = 0,
    desc: str = "tiled upscale",
    composite_device: torch.device | None = None,
):
    """Upscale a (B, C, H, W) tensor by running tiles and feathered-blending overlaps on `composite_device` (or model output device)."""
    _, _, h_in, w_in = tensor.shape
    if tile_size <= 0 or (h_in <= tile_size and w_in <= tile_size):
        if shared.state.interrupted:
            return None
        with tqdm.tqdm(total=1, desc=desc, disable=not shared.opts.enable_upscale_progressbar) as p:
            out = _run_upscaler_tensor(model, tensor)
            p.update(1)
        return out

    clamp_last, min_req = _model_tile_constraints(model)
    xs = _tile_starts(w_in, tile_size, tile_overlap, clamp_last=clamp_last, min_tile=min_req)
    ys = _tile_starts(h_in, tile_size, tile_overlap, clamp_last=clamp_last, min_tile=min_req)
    total_tiles = len(xs) * len(ys)

    result = None
    weights = None
    accum_device = None
    accum_dtype = torch.float32
    scale_y = 0.0
    scale_x = 0.0
    exact_scale_y = 0
    exact_scale_x = 0
    ov_out_y = 0
    ov_out_x = 0
    mask_cache: dict[tuple[int, int, bool, bool, bool, bool], torch.Tensor] = {}

    with tqdm.tqdm(total=total_tiles, desc=desc, disable=not shared.opts.enable_upscale_progressbar) as p:
        for y in ys:
            tile_h = min(tile_size, h_in - y)
            at_y_start = y == 0
            at_y_end = (y + tile_h) >= h_in
            for x in xs:
                if shared.state.interrupted:
                    return None
                tile_w = min(tile_size, w_in - x)
                at_x_start = x == 0
                at_x_end = (x + tile_w) >= w_in
                tile = tensor[:, :, y : y + tile_h, x : x + tile_w]
                out = _run_upscaler_tensor(model, tile)
                b_out, c_out, th_out, tw_out = out.shape

                if result is None:
                    scale_y = th_out / tile_h
                    scale_x = tw_out / tile_w
                    exact_scale_y = th_out // tile_h if th_out % tile_h == 0 else 0
                    exact_scale_x = tw_out // tile_w if tw_out % tile_w == 0 else 0
                    h_out = h_in * exact_scale_y if exact_scale_y else int(round(h_in * scale_y))
                    w_out = w_in * exact_scale_x if exact_scale_x else int(round(w_in * scale_x))
                    ov_out_y = int(round(max(0, tile_overlap) * scale_y))
                    ov_out_x = int(round(max(0, tile_overlap) * scale_x))
                    accum_device = composite_device if composite_device is not None else out.device
                    # Accumulate in float16/float32 natively; promote bfloat16 (or CPU fp16) to float32 to preserve precision/speed.
                    accum_dtype = torch.float32 if (out.dtype == torch.bfloat16 or accum_device.type == "cpu") else out.dtype
                    result = torch.zeros((b_out, c_out, h_out, w_out), device=accum_device, dtype=accum_dtype)
                    weights = torch.zeros((b_out, 1, h_out, w_out), device=accum_device, dtype=accum_dtype)

                y_out = y * exact_scale_y if exact_scale_y else int(round(y * scale_y))
                x_out = x * exact_scale_x if exact_scale_x else int(round(x * scale_x))
                mask_key = (th_out, tw_out, at_y_start, at_y_end, at_x_start, at_x_end)
                weight = mask_cache.get(mask_key)
                if weight is None:
                    wy = _axis_ramp(th_out, ov_out_y, at_y_start, at_y_end, accum_device, accum_dtype)
                    wx = _axis_ramp(tw_out, ov_out_x, at_x_start, at_x_end, accum_device, accum_dtype)
                    weight = (wy[:, None] * wx[None, :]).unsqueeze(0).unsqueeze(0)
                    mask_cache[mask_key] = weight

                out_cast = out if (out.device == accum_device and out.dtype == accum_dtype) else out.to(device=accum_device, dtype=accum_dtype)
                result[:, :, y_out : y_out + th_out, x_out : x_out + tw_out].addcmul_(out_cast, weight)
                weights[:, :, y_out : y_out + th_out, x_out : x_out + tw_out].add_(weight)
                del out, out_cast
                p.update(1)

    mask_cache.clear()
    if result is None or weights is None:
        return None
    result.div_(weights.clamp_min_(1e-6))
    del weights
    return result


@torch.inference_mode()
def upscale_with_model_gpu(
    model: Callable[[torch.Tensor], torch.Tensor],
    img: Image.Image,
    *,
    tile_size: int,
    tile_overlap: int = 0,
    desc="tiled upscale",
) -> Image.Image:
    """Upscale an image by compositing all tiles on the model device before transferring to PIL."""
    if tile_size <= 0:
        logger.debug("Upscaling %s without tiling", img)
        param = torch_utils.get_param(model)
        tensor = pil_rgb_to_tensor_bgr(img, param.device, param.dtype)
        output_tensor = _run_upscaler_tensor(model, tensor)
        del tensor
        target_size = get_upscale_target_size()
        if target_size is not None:
            output_tensor = maybe_resize_lanczos3_tensor(output_tensor, target_size[1], target_size[0])
        output = torch_bgr_to_pil_image(output_tensor, consume=True)
        logger.debug("=> %s", output)
        return output

    param = torch_utils.get_param(model)
    try:
        tensor = pil_rgb_to_tensor_bgr(img, param.device, param.dtype)
        output_tensor = upscale_tensor_tiles(
            model,
            tensor,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            desc=desc,
        )
        del tensor
    except Exception as exc:
        if _is_oom_error(exc):
            logger.warning("GPU tile compositing ran out of memory, falling back to CPU compositing")
            devices.torch_gc(force=True)
            return upscale_with_model_cpu(
                model,
                img,
                tile_size=tile_size,
                tile_overlap=tile_overlap,
                desc=desc,
            )
        raise

    if output_tensor is None:
        return img

    target_size = get_upscale_target_size()
    if target_size is not None:
        output_tensor = maybe_resize_lanczos3_tensor(output_tensor, target_size[1], target_size[0])
    return torch_bgr_to_pil_image(output_tensor, consume=True)


def _pil_ramp_x(width: int, height: int, cache: dict[tuple[int, int], Image.Image]) -> Image.Image:
    key = (width, height)
    mask = cache.get(key)
    if mask is None:
        ramp = (np.arange(width, dtype=np.float32) * (255.0 / width)).astype(np.uint8)
        mask = Image.fromarray(np.broadcast_to(ramp[None, :], (height, width)), "L")
        cache[key] = mask
    return mask


def _pil_ramp_y(width: int, height: int, cache: dict[tuple[int, int], Image.Image]) -> Image.Image:
    key = (width, height)
    mask = cache.get(key)
    if mask is None:
        ramp = (np.arange(height, dtype=np.float32) * (255.0 / height)).astype(np.uint8)
        mask = Image.fromarray(np.broadcast_to(ramp[:, None], (height, width)), "L")
        cache[key] = mask
    return mask


def upscale_with_model_cpu(
    model: Callable[[torch.Tensor], torch.Tensor],
    img: Image.Image,
    *,
    tile_size: int,
    tile_overlap: int = 0,
    desc="tiled upscale",
) -> Image.Image:
    """Upscale an image tile by tile and composite the output grid on CPU with PIL."""
    if tile_size <= 0:
        logger.debug("Upscaling %s without tiling", img)
        output = upscale_pil_patch(model, img)
        logger.debug("=> %s", output)
        return output

    w_in, h_in = img.size
    if w_in <= tile_size and h_in <= tile_size:
        if shared.state.interrupted:
            return img
        with tqdm.tqdm(total=1, desc=desc, disable=not shared.opts.enable_upscale_progressbar) as p:
            output = upscale_pil_patch(model, img)
            p.update(1)
        return output

    clamp_last, min_req = _model_tile_constraints(model)
    xs = _tile_starts(w_in, tile_size, tile_overlap, clamp_last=clamp_last, min_tile=min_req)
    ys = _tile_starts(h_in, tile_size, tile_overlap, clamp_last=clamp_last, min_tile=min_req)
    total_tiles = len(xs) * len(ys)

    combined_image = None
    scale_x = 0.0
    scale_y = 0.0
    exact_scale_x = 0
    exact_scale_y = 0
    w_out = 0
    h_out = 0
    prev_y_end = 0
    mask_x_cache: dict[tuple[int, int], Image.Image] = {}
    mask_y_cache: dict[tuple[int, int], Image.Image] = {}

    with tqdm.tqdm(total=total_tiles, desc=desc, disable=not shared.opts.enable_upscale_progressbar) as p:
        for y in ys:
            tile_h = min(tile_size, h_in - y)
            row_img = None
            row_h_out = 0
            y_out = 0
            prev_x_end = 0
            for x in xs:
                if shared.state.interrupted:
                    return img
                tile_w = min(tile_size, w_in - x)
                tile = img.crop((x, y, x + tile_w, y + tile_h))
                output = upscale_pil_patch(model, tile)
                tw_out, th_out = output.size

                if combined_image is None:
                    scale_x = tw_out / tile_w
                    scale_y = th_out / tile_h
                    exact_scale_x = tw_out // tile_w if tw_out % tile_w == 0 else 0
                    exact_scale_y = th_out // tile_h if th_out % tile_h == 0 else 0
                    w_out = w_in * exact_scale_x if exact_scale_x else int(round(w_in * scale_x))
                    h_out = h_in * exact_scale_y if exact_scale_y else int(round(h_in * scale_y))
                    combined_image = Image.new("RGB", (w_out, h_out))

                if row_img is None:
                    row_h_out = th_out
                    y_out = y * exact_scale_y if exact_scale_y else int(round(y * scale_y))
                    row_img = Image.new("RGB", (w_out, row_h_out))

                x_out = x * exact_scale_x if exact_scale_x else int(round(x * scale_x))
                ov_x = min(tw_out, max(0, prev_x_end - x_out))
                if x_out == 0 or ov_x <= 0:
                    row_img.paste(output, (x_out, 0))
                else:
                    mask_w = _pil_ramp_x(ov_x, row_h_out, mask_x_cache)
                    row_img.paste(output.crop((0, 0, ov_x, row_h_out)), (x_out, 0), mask=mask_w)
                    if ov_x < tw_out:
                        row_img.paste(output.crop((ov_x, 0, tw_out, row_h_out)), (x_out + ov_x, 0))
                prev_x_end = max(prev_x_end, x_out + tw_out)
                p.update(1)

            if combined_image is not None and row_img is not None:
                ov_y = min(row_h_out, max(0, prev_y_end - y_out))
                if y_out == 0 or ov_y <= 0:
                    combined_image.paste(row_img, (0, y_out))
                else:
                    mask_h = _pil_ramp_y(w_out, ov_y, mask_y_cache)
                    combined_image.paste(row_img.crop((0, 0, w_out, ov_y)), (0, y_out), mask=mask_h)
                    if ov_y < row_h_out:
                        combined_image.paste(row_img.crop((0, ov_y, w_out, row_h_out)), (0, y_out + ov_y))
                prev_y_end = max(prev_y_end, y_out + row_h_out)

    return combined_image if combined_image is not None else img


def upscale_with_model(
    model: Callable[[torch.Tensor], torch.Tensor],
    img: Image.Image,
    *,
    tile_size: int,
    tile_overlap: int = 0,
    desc="tiled upscale",
) -> Image.Image:
    if getattr(shared.opts, "composite_tiles_on_gpu", False):
        return upscale_with_model_gpu(
            model,
            img,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            desc=desc,
        )
    return upscale_with_model_cpu(
        model,
        img,
        tile_size=tile_size,
        tile_overlap=tile_overlap,
        desc=desc,
    )


def tiled_upscale_2(
    img: torch.Tensor,
    model,
    *,
    tile_size: int,
    tile_overlap: int,
    scale: int,
    device: torch.device,
    desc="Tiled upscale",
):
    # Alternative implementation of `upscale_with_model` originally used by
    # SwinIR and ScuNET.  It differs from `upscale_with_model` in that tiling and
    # weighting is done in PyTorch space, as opposed to `images.Grid` doing it in
    # Pillow space without weighting.

    b, c, h, w = img.size()
    tile_size = min(tile_size, h, w)

    if tile_size <= 0:
        logger.debug("Upscaling %s without tiling", img.shape)
        return _run_upscaler_tensor(model, img)

    stride = tile_size - tile_overlap
    h_idx_list = list(range(0, h - tile_size, stride)) + [h - tile_size]
    w_idx_list = list(range(0, w - tile_size, stride)) + [w - tile_size]
    result = torch.zeros(
        b,
        c,
        h * scale,
        w * scale,
        device=device,
        dtype=torch.float32,
    )
    weights = torch.zeros_like(result)
    logger.debug("Upscaling %s to %s with tiles", img.shape, result.shape)
    with tqdm.tqdm(total=len(h_idx_list) * len(w_idx_list), desc=desc, disable=not shared.opts.enable_upscale_progressbar) as pbar:
        for h_idx in h_idx_list:
            if shared.state.interrupted or shared.state.skipped:
                break

            for w_idx in w_idx_list:
                if shared.state.interrupted or shared.state.skipped:
                    break

                # Only move this patch to the device if it's not already there.
                in_patch = img[
                    ...,
                    h_idx : h_idx + tile_size,
                    w_idx : w_idx + tile_size,
                ].to(device=device)

                out_patch = _run_upscaler_tensor(model, in_patch)

                result[
                    ...,
                    h_idx * scale : (h_idx + tile_size) * scale,
                    w_idx * scale : (w_idx + tile_size) * scale,
                ].add_(out_patch.to(device=device, dtype=result.dtype))

                out_patch_mask = torch.ones(out_patch.shape, device=device, dtype=weights.dtype)

                weights[
                    ...,
                    h_idx * scale : (h_idx + tile_size) * scale,
                    w_idx * scale : (w_idx + tile_size) * scale,
                ].add_(out_patch_mask)

                pbar.update(1)

    output = result.div_(weights)

    return output


def upscale_2(
    img: Image.Image,
    model,
    *,
    tile_size: int,
    tile_overlap: int,
    scale: int,
    desc: str,
):
    """
    Convenience wrapper around `tiled_upscale_2` that handles PIL images.
    """
    param = torch_utils.get_param(model)
    tensor = pil_rgb_to_tensor_bgr(img, param.device, param.dtype)

    with torch.no_grad():
        output = tiled_upscale_2(
            tensor,
            model,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            scale=scale,
            desc=desc,
            device=param.device,
        )
        del tensor
        target_size = get_upscale_target_size()
        if target_size is not None:
            output = maybe_resize_lanczos3_tensor(output, target_size[1], target_size[0])
    return torch_bgr_to_pil_image(output, consume=True)


_SPANDREL_TENSOR_UPSCALER_SPECS = {
    "UpscalerPLKSR": (lambda: devices.device_esrgan, "PLKSR_tile", "PLKSR_tile_overlap"),
    "UpscalerESRGAN": (lambda: devices.device_esrgan, "ESRGAN_tile", "ESRGAN_tile_overlap"),
    "UpscalerRealESRGAN": (lambda: devices.device_esrgan, "ESRGAN_tile", "ESRGAN_tile_overlap"),
    "UpscalerDAT": (lambda: devices.device_esrgan, "DAT_tile", "DAT_tile_overlap"),
    "UpscalerHAT": (lambda: devices.device_hat, "HAT_tile", "HAT_tile_overlap"),
    "UpscalerCOMPACT": (lambda: devices.device_compact, "COMPACT_tile", "COMPACT_tile_overlap"),
    "UpscalerGRL": (lambda: devices.device_grl, "GRL_tile", "GRL_tile_overlap"),
    "UpscalerOmniSR": (lambda: devices.device_omnisr, "OmniSR_tile", "OmniSR_tile_overlap"),
    "UpscalerRCAN": (lambda: devices.device_esrgan, "RCAN_tile", "RCAN_tile_overlap"),
    "UpscalerSPAN": (lambda: devices.device_span, "SPAN_tile", "SPAN_tile_overlap"),
    "UpscalerSRFormer": (lambda: devices.device_srformer, "SRFormer_tile", "SRFormer_tile_overlap"),
    "UpscalerSpandrel": (lambda: devices.device_esrgan, "SPANDREL_tile", "SPANDREL_tile_overlap"),
    "UpscalerSwinIR": (lambda: devices.get_device_for("swinir"), "SWIN_tile", "SWIN_tile_overlap"),
    "UpscalerScuNET": (lambda: devices.get_device_for("scunet"), "SCUNET_tile", "SCUNET_tile_overlap"),
}


def is_spandrel_tensor_upscaler(upscaler_name: str | None) -> bool:
    """Return True if `upscaler_name` resolves to a supported Spandrel tensor upscaler."""
    if not upscaler_name or upscaler_name in ("None", "Lanczos"):
        return False
    for entry in (getattr(shared, "sd_upscalers", None) or ()):
        if entry.name == upscaler_name:
            scaler = getattr(entry, "scaler", None)
            return scaler is not None and type(scaler).__name__ in _SPANDREL_TENSOR_UPSCALER_SPECS
    return False


@torch.inference_mode()
def upscale_tensor_rgb(
    tensor_rgb: torch.Tensor,
    target_w: int,
    target_h: int,
    upscaler_name: str | None = None,
) -> torch.Tensor | None:
    """Direct GPU/tensor RGB [0, 1] BCHW upscaler for Hires.fix; returns None if PIL fallback is needed."""
    if not isinstance(tensor_rgb, torch.Tensor) or tensor_rgb.ndim != 4 or tensor_rgb.shape[1] != 3:
        return None
    if target_w <= 0 or target_h <= 0:
        return None

    _, _, h_in, w_in = tensor_rgb.shape
    scale = max(target_w / w_in, target_h / h_in)

    if upscaler_name in (None, "None", "Lanczos") or scale <= 1.0:
        if tensor_rgb.device.type == "cpu":
            return None
        out = resize_lanczos3_tensor(tensor_rgb, target_h, target_w)
        return out.clamp_(0.0, 1.0)

    upscalers = [x for x in (getattr(shared, "sd_upscalers", None) or ()) if x.name == upscaler_name]
    if not upscalers:
        return None
    upscaler = upscalers[0]
    scaler = getattr(upscaler, "scaler", None)
    if scaler is None:
        return None
    cls_name = type(scaler).__name__

    if cls_name == "UpscalerLanczos":
        if tensor_rgb.device.type == "cpu":
            return None
        out = resize_lanczos3_tensor(tensor_rgb, target_h, target_w)
        return out.clamp_(0.0, 1.0)

    spec = _SPANDREL_TENSOR_UPSCALER_SPECS.get(cls_name)
    if spec is None:
        return None

    device_fn, tile_opt, overlap_opt = spec
    device = device_fn()
    tile_size = int(getattr(shared.opts, tile_opt, 256) or 0)
    tile_overlap = int(getattr(shared.opts, overlap_opt, 16) or 0)
    composite_on_gpu = bool(getattr(shared.opts, "composite_tiles_on_gpu", False))

    # Only use the direct GPU tensor path when multi-tile compositing stays on GPU (composite_tiles_on_gpu=True)
    # or when no multi-tile composite buffer is needed (single tile). Otherwise fall back to the fast SIMD uint8 PIL path.
    if not composite_on_gpu and tile_size > 0 and (h_in > tile_size or w_in > tile_size):
        return None

    dest_w = int((w_in * scale) // 8 * 8)
    dest_h = int((h_in * scale) // 8 * 8)

    try:
        with upscaler_session():
            if getattr(shared.opts, "unload_sd_during_upscale", False) and should_unload_sd_for_upscale():
                import comfy.model_management as model_management
                from modules_forge import forge_memory
                model_management.unload_all_models()
                forge_memory.drop_unloaded_models()
                model_management.soft_empty_cache()

            prepare_upscaler_memory(device)
            model = scaler.get_model(upscaler.data_path) if hasattr(scaler, "get_model") else scaler.load_model(upscaler.data_path)
            if model is None:
                return None

            ensure_model_on_device(model, device)
            try:
                param = torch_utils.get_param(model)
                outputs = []
                for i in range(tensor_rgb.shape[0]):
                    if shared.state.interrupted:
                        return None
                    cur = tensor_rgb[i : i + 1, [2, 1, 0], :, :].to(device=param.device, dtype=param.dtype).contiguous()
                    for _ in range(3):
                        cur_h, cur_w = int(cur.shape[-2]), int(cur.shape[-1])
                        if cur_w > dest_w and cur_h > dest_h and scale != 1:
                            break
                        if shared.state.interrupted:
                            return None
                        if not composite_on_gpu and tile_size > 0 and (cur_h > tile_size or cur_w > tile_size):
                            return None
                        out = upscale_tensor_tiles(
                            model,
                            cur,
                            tile_size=tile_size,
                            tile_overlap=tile_overlap,
                            desc=upscaler.name,
                        )
                        if out is None:
                            return None
                        out_h, out_w = int(out.shape[-2]), int(out.shape[-1])
                        cur = out
                        if (out_h, out_w) == (cur_h, cur_w):
                            break
                        if out_w >= dest_w and out_h >= dest_h:
                            break
                    if int(cur.shape[-2]) != target_h or int(cur.shape[-1]) != target_w:
                        # Never run dense FP32 Lanczos-3 matmuls on CPU; fall back to Pillow C-SIMD Lanczos.
                        if cur.device.type == "cpu":
                            return None
                        cur = resize_lanczos3_tensor(cur, target_h, target_w)
                    rgb_out = cur[:, [2, 1, 0], :, :].clamp_(0.0, 1.0)
                    outputs.append(rgb_out)
                return torch.cat(outputs, dim=0) if len(outputs) > 1 else outputs[0]
            finally:
                offload_model_if_needed(model)
    except Exception as exc:
        if _is_oom_error(exc):
            logger.warning("Direct GPU tensor upscale ran out of memory, falling back to PIL path")
            devices.torch_gc(force=True)
            return None
        raise
