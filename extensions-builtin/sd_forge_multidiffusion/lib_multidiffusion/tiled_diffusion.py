# Tiled Diffusion
# 1st edit by https://github.com/pkuliyi2015/multidiffusion-upscaler-for-automatic1111
# 2nd edit by https://github.com/shiimizu/ComfyUI-TiledDiffusion
# 3rd edit by Forge / reForge

from __future__ import division

from enum import Enum
from typing import Callable, Dict, List, Tuple, Union
import uuid
from weakref import WeakSet

import numpy as np
import torch
from numpy import exp, pi, sqrt
from torch import Tensor

import comfy.model_management
import comfy.model_patcher
import comfy.patcher_extension
import comfy.utils
from comfy.controlnet import ControlBase, ControlNet, T2IAdapter
from comfy.model_base import BaseModel
from comfy.model_management import loaded_models, load_models_gpu, processing_interrupted
from comfy.model_patcher import ModelPatcher
from comfy.utils import common_upscale
from modules_forge.nodes_frozen.nodes import ImageScale

opt_C = 4
opt_f = 8


def ceildiv(big, small):
    return -(big // -small)


class BlendMode(Enum):
    FOREGROUND = "Foreground"
    BACKGROUND = "Background"


class Processing:
    ...


class Device:
    @property
    def device(self):
        return comfy.model_management.get_torch_device()


devices = Device()


def null_decorator(fn):
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    return wrapper


keep_signature = null_decorator
controlnet = null_decorator
stablesr = null_decorator
grid_bbox = null_decorator
custom_bbox = null_decorator
noise_inverse = null_decorator


def _spatial_ratio(ratio, default=8) -> Tuple[int, int]:
    if isinstance(ratio, (tuple, list)):
        if len(ratio) >= 2:
            return max(1, int(ratio[-2])), max(1, int(ratio[-1]))
        if len(ratio) == 1:
            r = max(1, int(ratio[0]))
            return r, r
        return default, default
    if ratio is None:
        return default, default
    r = max(1, int(ratio))
    return r, r


class BBox:
    """Grid bounding box storing spatial coordinates and 4D/5D-safe Ellipsis slicer."""

    def __init__(self, x: int, y: int, w: int, h: int):
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.box = [x, y, x + w, y + h]
        self.slicer = (Ellipsis, slice(y, y + h), slice(x, x + w))

    def __getitem__(self, idx: int) -> int:
        return self.box[idx]


def repeat_to_batch_size(tensor, batch_size, dim=0):
    if dim == 0 and tensor.shape[dim] == 1:
        return tensor.expand([batch_size] + [-1] * (len(tensor.shape) - 1))
    if tensor.shape[dim] > batch_size:
        return tensor.narrow(dim, 0, batch_size)
    if tensor.shape[dim] < batch_size:
        return tensor.repeat(
            dim * [1] + [ceildiv(batch_size, tensor.shape[dim])] + [1] * (len(tensor.shape) - 1 - dim)
        ).narrow(dim, 0, batch_size)
    return tensor


def split_bboxes(
    w: int,
    h: int,
    tile_w: int,
    tile_h: int,
    overlap: int = 16,
    init_weight: Union[Tensor, float] = 1.0,
    device=None,
    align: int = 1,
) -> Tuple[List[BBox], Tensor]:
    align = max(1, int(align or 1))
    cols = ceildiv((w - overlap), max(1, tile_w - overlap))
    rows = ceildiv((h - overlap), max(1, tile_h - overlap))
    dx = (w - tile_w) / (cols - 1) if cols > 1 else 0
    dy = (h - tile_h) / (rows - 1) if rows > 1 else 0

    if device is None:
        device = init_weight.device if isinstance(init_weight, Tensor) else devices.device

    bbox_list: List[BBox] = []
    weight = torch.zeros((1, 1, h, w), device=device, dtype=torch.float32)
    max_y = max(0, h - tile_h)
    max_x = max(0, w - tile_w)
    for row in range(rows):
        if row == rows - 1:
            y = max_y
        else:
            raw_y = int(round(row * dy))
            y = min((raw_y // align) * align, max_y)
        for col in range(cols):
            if col == cols - 1:
                x = max_x
            else:
                raw_x = int(round(col * dx))
                x = min((raw_x // align) * align, max_x)
            bbox = BBox(x, y, tile_w, tile_h)
            bbox_list.append(bbox)
            weight[..., bbox.y : bbox.y + bbox.h, bbox.x : bbox.x + bbox.w] += init_weight

    return bbox_list, weight


class CustomBBox(BBox):
    """Region control bbox."""


def gaussian_weights(tile_w: int, tile_h: int, device=None) -> Tensor:
    """2D Gaussian tile blending kernel from Mixture of Diffusers."""
    f = lambda x, midpoint, var=0.01: exp(-(x - midpoint) * (x - midpoint) / (max(1, tile_w) * max(1, tile_w)) / (2 * var)) / sqrt(2 * pi * var)
    x_probs = [f(x, (tile_w - 1) / 2) for x in range(tile_w)]
    y_probs = [f(y, tile_h / 2) for y in range(tile_h)]
    w = np.outer(y_probs, x_probs)
    target_device = device if device is not None else devices.device
    return torch.from_numpy(w).to(target_device, dtype=torch.float32)


class Store:
    def __repr__(self):
        keys = sorted(self.__dict__)
        items = ("{}={!r}".format(k, self.__dict__[k]) for k in keys)
        return "{}({})".format(type(self).__name__, ", ".join(items))

    def __eq__(self, other):
        return self.__dict__ == other.__dict__


store = Store()


def fibonacci_spacing(x):
    result = torch.zeros_like(x)
    fib = [0, 1]
    while fib[-1] < len(x):
        fib.append(fib[-1] + fib[-2])

    used_indices = set()
    for i, val in enumerate(x):
        fib_index = i % len(fib)
        target_index = fib[fib_index] % len(x)
        while target_index in used_indices:
            target_index = (target_index + 1) % len(x)
        result[target_index] = val
        used_indices.add(target_index)
    return result


def find_nearest(a, b):
    diff = (a - b).abs()
    nearest_indices = diff.argmin()
    return b[nearest_indices]


def _roll_spatial(tensor: Tensor, sh_h: int, sh_w: int, shift_condition: bool) -> Tensor:
    if (sh_h, sh_w) == (0, 0):
        return tensor
    if sh_h == 0 or sh_w == 0:
        return tensor.roll(shifts=(sh_h, sh_w), dims=(-2, -1))
    if shift_condition:
        return tensor.roll(shifts=sh_h, dims=-2)
    return tensor.roll(shifts=sh_w, dims=-1)


def _slice_control_dict(ctrl_dict: dict, bboxes: List[BBox], batch_size: int, h_lat: int, w_lat: int, shifts=None, shift_condition=None) -> dict:
    out = {}
    for key, val in ctrl_dict.items():
        if isinstance(val, list):
            sliced_list = []
            for item in val:
                if isinstance(item, Tensor) and item.ndim in (4, 5) and h_lat % item.shape[-2] == 0 and w_lat % item.shape[-1] == 0:
                    fh = h_lat // item.shape[-2]
                    fw = w_lat // item.shape[-1]
                    src = item if item.shape[0] == batch_size else repeat_to_batch_size(item, batch_size)
                    if shifts is not None:
                        src = _roll_spatial(src, shifts[0] // fh, shifts[1] // fw, bool(shift_condition))
                    if all(b.w % fw == 0 and b.h % fh == 0 and b.x % fw == 0 and b.y % fh == 0 for b in bboxes):
                        sliced_list.append(
                            torch.cat(
                                [src[..., b.y // fh : (b.y + b.h) // fh, b.x // fw : (b.x + b.w) // fw] for b in bboxes],
                                dim=0,
                            )
                        )
                    else:
                        sliced_list.append(None)
                else:
                    sliced_list.append(item)
            out[key] = sliced_list
        elif isinstance(val, dict):
            out[key] = _slice_control_dict(val, bboxes, batch_size, h_lat, w_lat, shifts, shift_condition)
        else:
            out[key] = val
    return out


class AbstractDiffusion:
    def __init__(self):
        self.method = self.__class__.__name__
        self.pbar = None

        self.w: int = 0
        self.h: int = 0
        self.tile_width: int = None
        self.tile_height: int = None
        self.tile_overlap: int = None
        self.tile_batch_size: int = None
        self.compression: int = 8
        self.patch_size: int = 1
        self.width: int = 0
        self.height: int = 0
        self.overlap: int = 0
        self.shift_method: str = "random"
        self.seed: int = 0
        self.dit_global_rope: bool = True
        self.anima_rope = None
        self.prev_wrapper: Callable = None
        self.device: torch.device = None

        self.x_buffer: Tensor = None
        self._weights: Tensor = None
        self._init_grid_bbox = None
        self._init_done = None

        self.step_count = 0
        self.inner_loop_count = 0
        self.kdiff_step = -1

        self.enable_grid_bbox: bool = False
        self.tile_w: int = None
        self.tile_h: int = None
        self.tile_bs: int = None
        self.num_tiles: int = None
        self.num_batches: int = None
        self.batched_bboxes: List[List[BBox]] = []

        self.enable_custom_bbox: bool = False
        self.custom_bboxes: List[CustomBBox] = []

        self.enable_controlnet: bool = False
        self.control_tensor_batch_dict = {}
        self.control_tensor_batch: List[List[Tensor]] = [[]]
        self.control_params: Dict[Tuple, List[List[Tensor]]] = {}
        self.control_tensor_cpu: bool = False
        self.control_tensor_custom: List[List[Tensor]] = []

        self.draw_background: bool = True
        self.weights = None
        self.imagescale = ImageScale()
        self.uniform_distribution = None
        self.sigmas = None
        self._tile_uuid_cache: Dict[Tuple, object] = {}

    def reset(self):
        saved = (
            self.tile_width,
            self.tile_height,
            self.tile_overlap,
            self.tile_batch_size,
            self.compression,
            self.patch_size,
            self.width,
            self.height,
            self.overlap,
            self.shift_method,
            self.seed,
            self.dit_global_rope,
            self.anima_rope,
            self.prev_wrapper,
        )
        self.__init__()
        (
            self.tile_width,
            self.tile_height,
            self.tile_overlap,
            self.tile_batch_size,
            self.compression,
            self.patch_size,
            self.width,
            self.height,
            self.overlap,
            self.shift_method,
            self.seed,
            self.dit_global_rope,
            self.anima_rope,
            self.prev_wrapper,
        ) = saved

    def repeat_tensor(self, x: Tensor, n: int, concat=False, concat_to=0) -> Tensor:
        if n == 1:
            return x
        B = x.shape[0]
        r_dims = len(x.shape) - 1
        if B == 1:
            return x.expand([n] + [-1] * r_dims)
        if concat:
            return torch.cat([x for _ in range(n)], dim=0)[:concat_to]
        return x.repeat([n] + [1] * r_dims)

    def reset_buffer(self, x_in: Tensor):
        if self.x_buffer is None or self.x_buffer.shape != x_in.shape or self.x_buffer.device != x_in.device or self.x_buffer.dtype != torch.float32:
            self.x_buffer = torch.zeros(x_in.shape, device=x_in.device, dtype=torch.float32)
        else:
            self.x_buffer.zero_()

    @grid_bbox
    def init_grid_bbox(self, tile_w: int, tile_h: int, overlap: int, tile_bs: int, ndim: int = 4, device=None):
        target_device = device if device is not None else (self.device if self.device is not None else devices.device)
        self.device = target_device
        self.enable_grid_bbox = True

        self.tile_w = min(tile_w, self.w)
        self.tile_h = min(tile_h, self.h)
        min_step = max(1, int(getattr(self, "patch_size", 1)))
        max_ov = max(0, min(self.tile_w, self.tile_h) - min_step)
        overlap = max(0, min(overlap, max_ov))

        bboxes, weights_4d = split_bboxes(
            self.w, self.h, self.tile_w, self.tile_h, overlap, self.get_tile_weights(), device=target_device, align=min_step
        )
        weight_shape = (1,) * max(2, ndim - 2) + (self.h, self.w)
        self.weights = weights_4d.reshape(weight_shape)
        self.num_tiles = len(bboxes)
        self.num_batches = ceildiv(self.num_tiles, max(1, tile_bs))
        self.tile_bs = ceildiv(len(bboxes), self.num_batches)
        self.batched_bboxes = [bboxes[i * self.tile_bs : (i + 1) * self.tile_bs] for i in range(self.num_batches)]

    @grid_bbox
    def get_grid_bbox(
        self,
        tile_w: int,
        tile_h: int,
        overlap: int,
        tile_bs: int,
        w: int,
        h: int,
        device: torch.device,
        get_tile_weights: Callable = lambda: 1.0,
    ) -> List[List[BBox]]:
        tile_w = min(tile_w, w)
        tile_h = min(tile_h, h)
        overlap = max(0, min(overlap, max(0, min(tile_w, tile_h) - 1)))
        bboxes, _ = split_bboxes(w, h, tile_w, tile_h, overlap, get_tile_weights(), device=device)
        num_tiles = len(bboxes)
        num_batches = ceildiv(num_tiles, max(1, tile_bs))
        tile_bs = ceildiv(len(bboxes), num_batches)
        return [bboxes[i * tile_bs : (i + 1) * tile_bs] for i in range(num_batches)]

    @grid_bbox
    def get_tile_weights(self) -> Union[Tensor, float]:
        return 1.0

    def init_done(self):
        self.total_bboxes = 0
        if self.enable_grid_bbox:
            self.total_bboxes += self.num_batches
        if self.enable_custom_bbox:
            self.total_bboxes += len(self.custom_bboxes)
        assert self.total_bboxes > 0, "Nothing to paint! No background to draw and no custom bboxes were provided."

    @controlnet
    def process_controlnet(
        self,
        x_noisy,
        c_in: dict,
        cond_or_uncond: List,
        bboxes,
        batch_size: int,
        batch_id: int,
        shifts=None,
        shift_condition=None,
    ):
        control: ControlNet = c_in["control"]
        param_id = -1
        tuple_key = tuple(cond_or_uncond) + tuple(x_noisy.shape)
        while control is not None:
            param_id += 1
            while len(self.control_params.setdefault(tuple_key, [[None]])) <= param_id:
                self.control_params[tuple_key].append([None])
            while len(self.control_params[tuple_key][param_id]) <= batch_id:
                self.control_params[tuple_key][param_id].append(None)

            cf_h, cf_w = _spatial_ratio(getattr(control, "compression_ratio", 8))

            if self.refresh or control.cond_hint is None or not isinstance(self.control_params[tuple_key][param_id][batch_id], Tensor):
                if control.cond_hint is not None:
                    del control.cond_hint
                control.cond_hint = None

                vae_ratio_h, vae_ratio_w = (cf_h, cf_w)
                if getattr(control, "vae", None) is not None:
                    down_ratio = getattr(control.vae, "downscale_ratio", None)
                    if down_ratio is None and hasattr(control.vae, "spacial_compression_encode"):
                        down_ratio = control.vae.spacial_compression_encode()
                    vr_h, vr_w = _spatial_ratio(down_ratio, default=8)
                    vae_ratio_h *= vr_h
                    vae_ratio_w *= vr_w
                elif getattr(control, "latent_format", None) is not None:
                    raise ValueError(
                        "This Controlnet needs a VAE but none was provided, please use a ControlNetApply node with a VAE input and connect it."
                    )

                PH, PW = self.h * vae_ratio_h, self.w * vae_ratio_w
                device = getattr(control, "device", x_noisy.device)
                dtype = getattr(control, "manual_cast_dtype", None)
                if dtype is None:
                    dtype = getattr(getattr(control, "control_model", None), "dtype", None)
                if dtype is None:
                    dtype = x_noisy.dtype

                if isinstance(control, T2IAdapter):
                    width, height = control.scale_image_to(PW, PH)
                    cns = common_upscale(control.cond_hint_original, width, height, control.upscale_algorithm, "center").float().to(device=device)
                    if control.channels_in == 1 and cns.shape[1] > 1:
                        cns = torch.mean(cns, 1, keepdim=True)
                elif control.__class__.__name__ == "ControlLLLiteAdvanced":
                    if getattr(control, "sub_idxs", None) is not None and control.cond_hint_original.shape[0] >= control.full_latent_length:
                        cns = common_upscale(control.cond_hint_original[control.sub_idxs], PW, PH, control.upscale_algorithm, "center").to(dtype=dtype, device=device)
                    else:
                        cns = common_upscale(control.cond_hint_original, PW, PH, control.upscale_algorithm, "center").to(dtype=dtype, device=device)
                else:
                    cns = common_upscale(control.cond_hint_original, PW, PH, control.upscale_algorithm, "center").to(dtype=dtype, device=device)
                    if getattr(control, "vae", None) is not None:
                        loaded_models_ = loaded_models(only_currently_used=True)
                        cns = control.vae.encode(cns.movedim(1, -1))
                        load_models_gpu(loaded_models_)
                    if getattr(control, "latent_format", None) is not None:
                        cns = control.latent_format.process_in(cns)
                    if len(getattr(control, "extra_concat_orig", ())) > 0:
                        to_concat = []
                        for c in control.extra_concat_orig:
                            c = c.to(device=device)
                            c = common_upscale(c, cns.shape[-1], cns.shape[-2], control.upscale_algorithm, "center")
                            if c.ndim < cns.ndim:
                                c = c.unsqueeze(2)
                                c = repeat_to_batch_size(c, cns.shape[2], dim=2)
                            to_concat.append(repeat_to_batch_size(c, cns.shape[0]))
                        cns = torch.cat([cns] + to_concat, dim=1)
                    cns = cns.to(device=device, dtype=dtype)

                if cns.shape[0] != batch_size:
                    cns = repeat_to_batch_size(cns, batch_size)
                if shifts is not None:
                    control.cns = cns
                    cns = _roll_spatial(control.cns, shifts[0] * cf_h, shifts[1] * cf_w, bool(shift_condition))
                cns_slices = [
                    cns[..., bbox[1] * cf_h : bbox[3] * cf_h, bbox[0] * cf_w : bbox[2] * cf_w]
                    for bbox in bboxes
                ]
                control.cond_hint = torch.cat(cns_slices, dim=0).to(device=cns.device)
                self.control_params[tuple_key][param_id][batch_id] = control.cond_hint
            else:
                if hasattr(control, "cns") and shifts is not None:
                    cns = _roll_spatial(control.cns, shifts[0] * cf_h, shifts[1] * cf_w, bool(shift_condition))
                    cns_slices = [
                        cns[..., bbox[1] * cf_h : bbox[3] * cf_h, bbox[0] * cf_w : bbox[2] * cf_w]
                        for bbox in bboxes
                    ]
                    control.cond_hint = torch.cat(cns_slices, dim=0).to(device=cns.device)
                else:
                    control.cond_hint = self.control_params[tuple_key][param_id][batch_id]
            control = control.previous_controlnet

    def _tile_uuid(self, base_uuid, bbox: BBox):
        key = (base_uuid, bbox.x, bbox.y, bbox.w, bbox.h)
        cached = self._tile_uuid_cache.get(key)
        if cached is not None:
            return cached
        if isinstance(base_uuid, uuid.UUID):
            val = uuid.uuid5(base_uuid, f"tile:{bbox.x},{bbox.y},{bbox.w},{bbox.h}")
        else:
            val = key
        self._tile_uuid_cache[key] = val
        return val

    def _anima_positions(self, boxes, batch, device):
        # Anima computes rotary matrices before post_input. Build the two
        # spatial axes separately so memory scales with tiles, not canvas area.
        embed = self.anima_rope
        p = self.patch_size
        # Anima pads odd spatial dimensions before patch embedding.
        height, width = ceildiv(self.h, p), ceildiv(self.w, p)
        rows = embed.generate_embeddings((1, 1, height, 1, 1), device=device)
        cols = embed.generate_embeddings((1, 1, 1, width, 1), device=device)
        dx = embed.dim_spatial_range.numel()
        h, w = ceildiv(boxes[0].h, p), ceildiv(boxes[0].w, p)
        # Match x_tile ordering (tile, sample, token, head, frequency, 2, 2).
        pos = rows.new_empty(len(boxes), batch, h, w, *rows.shape[1:])
        for i, box in enumerate(boxes):
            y, x = min(box.y // p, height - h), min(box.x // p, width - w)
            pos[i, :, :, :, :-dx] = rows[y:y + h, None, :-dx]
            pos[i, :, :, :, -dx:] = cols[None, x:x + w, -dx:]
        return pos.reshape(len(boxes) * batch, h * w, 1, *rows.shape[1:])

    def _build_c_tile(
        self,
        c_in: dict,
        x_in: Tensor,
        x_tile: Tensor,
        cond_or_uncond: List,
        bboxes: List[BBox],
        batch_id: int,
        t_tile: Tensor,
        shifts=None,
        shift_condition=None,
    ) -> Tuple[dict, List]:
        N = x_in.shape[0]
        TB = x_tile.shape[0]
        num_tiles = len(bboxes)
        c_tile = {}

        for k, v in c_in.items():
            if k in ("transformer_options", "control"):
                continue
            if isinstance(v, Tensor):
                if v.ndim == x_in.ndim and v.shape[-2:] == x_in.shape[-2:]:
                    src = v if v.shape[0] == N else repeat_to_batch_size(v, N)
                    if shifts is not None:
                        src = _roll_spatial(src, shifts[0], shifts[1], bool(shift_condition))
                    v = torch.cat([src[bbox.slicer] for bbox in bboxes], dim=0)
                elif (
                    v.ndim == x_in.ndim
                    and v.shape[-1] > 1
                    and v.shape[-2] > 1
                    and (x_in.shape[-1] * self.compression) % v.shape[-1] == 0
                    and (x_in.shape[-2] * self.compression) % v.shape[-2] == 0
                ):
                    cf_w = (x_in.shape[-1] * self.compression) // v.shape[-1]
                    cf_h = (x_in.shape[-2] * self.compression) // v.shape[-2]
                    if all(
                        (b.w * self.compression) % cf_w == 0
                        and (b.h * self.compression) % cf_h == 0
                        and (b.x * self.compression) % cf_w == 0
                        and (b.y * self.compression) % cf_h == 0
                        for b in bboxes
                    ):
                        src = v if v.shape[0] == N else repeat_to_batch_size(v, N)
                        if shifts is not None:
                            src = _roll_spatial(
                                src,
                                round(shifts[0] * self.compression / cf_h),
                                round(shifts[1] * self.compression / cf_w),
                                bool(shift_condition),
                            )
                        v = torch.cat(
                            [
                                src[
                                    ...,
                                    (b.y * self.compression) // cf_h : ((b.y + b.h) * self.compression) // cf_h,
                                    (b.x * self.compression) // cf_w : ((b.x + b.w) * self.compression) // cf_w,
                                ]
                                for b in bboxes
                            ],
                            dim=0,
                        )
                    elif v.shape[0] != TB:
                        v = repeat_to_batch_size(v, TB)
                elif v.shape[0] != TB:
                    v = repeat_to_batch_size(v, TB)
            c_tile[k] = v

        tile_cond_or_uncond = list(cond_or_uncond) * num_tiles if cond_or_uncond else cond_or_uncond
        to = dict(c_in.get("transformer_options") or {})
        if tile_cond_or_uncond:
            to["cond_or_uncond"] = tile_cond_or_uncond
        if isinstance(to.get("uuids"), list):
            base_uuids = list(to["uuids"])
            to["uuids"] = [self._tile_uuid(u, bbox) for bbox in bboxes for u in base_uuids]
        if shifts is not None:
            # SpotDiffusion rolls spatial crops on every step, so per-tile
            # diffusion caches cannot reuse velocity diffs across shifts.
            wrappers = to.get("wrappers")
            if isinstance(wrappers, dict):
                dm_key = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
                dm_wrappers = wrappers.get(dm_key)
                if isinstance(dm_wrappers, dict) and any(k in dm_wrappers for k in ("easycache", "forecast_cache")):
                    new_wrappers = dict(wrappers)
                    new_wrappers[dm_key] = {k: v for k, v in dm_wrappers.items() if k not in ("easycache", "forecast_cache")}
                    to["wrappers"] = new_wrappers

        p = max(1, int(self.patch_size))
        global_rope = self.dit_global_rope and shifts is None and bboxes
        if global_rope and self.anima_rope is not None and x_tile.ndim == 5 and x_tile.shape[2] == 1:
            positions = self._anima_positions(bboxes, N, x_tile.device)

            def _anima_attn(q, k, v, **kwargs):
                return {"pe": positions}

            patches = dict(to.get("patches") or {})
            patches["attn1_patch"] = [_anima_attn, *patches.get("attn1_patch", ())]
            to["patches"] = patches
        elif global_rope:
            tile_h_tokens = (bboxes[0].h + p - 1) // p
            tile_w_tokens = (bboxes[0].w + p - 1) // p
            t_frames = int(x_tile.shape[2]) if x_tile.ndim == 5 else 1
            num_tile_tokens = t_frames * tile_h_tokens * tile_w_tokens

            def _rope_post_input(hook_args):
                img_ids = hook_args.get("img_ids")
                if torch.is_tensor(img_ids) and img_ids.ndim == 3 and img_ids.shape[-1] >= 3 and num_tile_tokens > 0:
                    img_ids = img_ids.clone()
                    tok_end = min(num_tile_tokens, img_ids.shape[1])
                    for i, bbox in enumerate(bboxes):
                        start = i * N
                        end = min((i + 1) * N, img_ids.shape[0])
                        if start >= img_ids.shape[0]:
                            break
                        img_ids[start:end, :tok_end, 1] += bbox.y / float(p)
                        img_ids[start:end, :tok_end, 2] += bbox.x / float(p)
                    hook_args = dict(hook_args)
                    hook_args["img_ids"] = img_ids
                return hook_args

            patches = dict(to.get("patches") or {})
            post_input = list(patches.get("post_input") or [])
            post_input.append(_rope_post_input)
            patches["post_input"] = post_input
            to["patches"] = patches

        c_tile["transformer_options"] = to

        if "control" in c_in:
            ctrl = c_in["control"]
            if isinstance(ctrl, ControlBase) or hasattr(ctrl, "cond_hint_original"):
                self.process_controlnet(x_tile, c_in, cond_or_uncond, bboxes, N, batch_id, shifts, shift_condition)
                if hasattr(ctrl, "get_control_orig"):
                    c_tile["control"] = ctrl.get_control_orig(x_tile, t_tile, c_tile, len(cond_or_uncond))
                elif hasattr(ctrl, "get_control"):
                    c_tile["control"] = ctrl.get_control(x_tile, t_tile, c_tile, len(cond_or_uncond), to)
            elif isinstance(ctrl, dict):
                c_tile["control"] = _slice_control_dict(ctrl, bboxes, N, x_in.shape[-2], x_in.shape[-1], shifts, shift_condition)
            else:
                c_tile["control"] = ctrl

        return c_tile, tile_cond_or_uncond

    def _call_model(self, model_function: Callable, x_tile: Tensor, t_tile: Tensor, c_tile: dict, cond_or_uncond: List) -> Tensor:
        if self.prev_wrapper is not None:
            return self.prev_wrapper(
                model_function,
                {"input": x_tile, "timestep": t_tile, "c": c_tile, "cond_or_uncond": cond_or_uncond},
            )
        return model_function(x_tile, t_tile, **c_tile)

    def _ensure_grid(self, x_in: Tensor) -> bool:
        H, W = x_in.shape[-2], x_in.shape[-1]
        self.refresh = False
        if self.weights is None or self.h != H or self.w != W or self.device != x_in.device or self.weights.ndim != x_in.ndim:
            self.h, self.w = H, W
            self.device = x_in.device
            self.refresh = True
            self.init_grid_bbox(self.tile_width, self.tile_height, self.tile_overlap, self.tile_batch_size, ndim=x_in.ndim, device=x_in.device)
            self.init_done()
            return True
        self.h, self.w = H, W
        return False


class MultiDiffusion(AbstractDiffusion):
    @torch.inference_mode()
    def __call__(self, model_function: BaseModel.apply_model, args: dict):
        x_in: Tensor = args["input"]
        t_in: Tensor = args["timestep"]
        c_in: dict = args["c"]
        cond_or_uncond: List = args.get("cond_or_uncond", [])

        if x_in.ndim < 4:
            return self._call_model(model_function, x_in, t_in, c_in, cond_or_uncond)

        N = x_in.shape[0]
        self._ensure_grid(x_in)

        if self.num_tiles == 1:
            return self._call_model(model_function, x_in, t_in, c_in, cond_or_uncond)

        self.reset_buffer(x_in)

        if self.draw_background:
            for batch_id, bboxes in enumerate(self.batched_bboxes):
                if processing_interrupted():
                    return x_in

                x_tile = torch.cat([x_in[bbox.slicer] for bbox in bboxes], dim=0)
                t_tile = repeat_to_batch_size(t_in, x_tile.shape[0])
                c_tile, tile_cond = self._build_c_tile(c_in, x_in, x_tile, cond_or_uncond, bboxes, batch_id, t_tile)
                x_tile_out = self._call_model(model_function, x_tile, t_tile, c_tile, tile_cond)

                for i, bbox in enumerate(bboxes):
                    self.x_buffer[bbox.slicer] += x_tile_out[i * N : (i + 1) * N].float()
                del x_tile_out, x_tile, t_tile, c_tile

        x_out = torch.where(self.weights > 1, self.x_buffer / self.weights, self.x_buffer)
        return x_out.to(dtype=x_in.dtype)


class SpotDiffusion(AbstractDiffusion):
    @torch.inference_mode()
    def __call__(self, model_function: BaseModel.apply_model, args: dict):
        x_in: Tensor = args["input"]
        t_in: Tensor = args["timestep"]
        c_in: dict = args["c"]
        cond_or_uncond: List = args.get("cond_or_uncond", [])

        if x_in.ndim < 4:
            return self._call_model(model_function, x_in, t_in, c_in, cond_or_uncond)

        N = x_in.shape[0]
        self._ensure_grid(x_in)
        self.reset_buffer(x_in)

        if self.uniform_distribution is None:
            to = c_in.get("transformer_options") or {}
            sigmas = to.get("sample_sigmas", None)
            if sigmas is None:
                sigmas = getattr(store, "sigmas", None)
            if sigmas is None:
                sigmas = t_in
            if not torch.is_tensor(sigmas):
                sigmas = torch.as_tensor(sigmas, dtype=torch.float32)
            sigmas = sigmas.detach().cpu().float().reshape(-1)
            self.sigmas = sigmas

            store_opts = getattr(store, "model_options", {}) or {}
            shift_method = self.shift_method or store_opts.get("tiled_diffusion_shift_method", "random")
            raw_seed = self.seed if self.seed is not None else store_opts.get("tiled_diffusion_seed", 0)
            seed = int(raw_seed) if raw_seed is not None and int(raw_seed) >= 0 else 0
            th = max(1, int(self.tile_height or self.tile_h or 1))
            tw = max(1, int(self.tile_width or self.tile_w or 1))
            cf = self.compression
            if "effnet" in c_in and isinstance(c_in["effnet"], Tensor):
                cf = max(1, x_in.shape[-1] * self.compression // max(1, c_in["effnet"].shape[-1]))
                th = max(1, self.height // cf)
                tw = max(1, self.width // cf)

            n_steps = max(1, int(sigmas.numel()) - 1)
            gen = torch.Generator(device="cpu").manual_seed(seed)
            shift_height = torch.randint(0, th, (n_steps,), generator=gen, device="cpu")
            shift_height = (shift_height * cf / max(1, self.compression)).round().to(torch.int32)
            shift_width = torch.randint(0, tw, (n_steps,), generator=gen, device="cpu")
            shift_width = (shift_width * cf / max(1, self.compression)).round().to(torch.int32)
            if shift_method == "sorted":
                shift_height = shift_height.sort().values
                shift_width = shift_width.sort().values
            elif shift_method == "fibonacci":
                shift_height = fibonacci_spacing(shift_height.sort().values)
                shift_width = fibonacci_spacing(shift_width.sort().values)
            self.uniform_distribution = (shift_height, shift_width)

        sigmas = self.sigmas
        t_probe = t_in.reshape(-1)[0].detach().cpu().float()
        ts_in = find_nearest(t_probe, sigmas)
        nz = (sigmas == ts_in).nonzero()
        cur_i = int(nz[0].item()) if nz.shape[0] != 0 else 0
        cur_i = max(0, min(cur_i, len(self.uniform_distribution[0]) - 1))

        sh_h = int(self.uniform_distribution[0][cur_i].item())
        sh_w = int(self.uniform_distribution[1][cur_i].item())
        if min(self.tile_height, x_in.shape[-2]) == x_in.shape[-2]:
            sh_h = 0
        if min(self.tile_width, x_in.shape[-1]) == x_in.shape[-1]:
            sh_w = 0
        condition = cur_i % 2 == 0 if self.tile_height > self.tile_width else cur_i % 2 != 0

        if self.num_tiles == 1 and (sh_h, sh_w) == (0, 0):
            return self._call_model(model_function, x_in, t_in, c_in, cond_or_uncond)

        x_shifted = _roll_spatial(x_in, sh_h, sh_w, condition)

        if self.draw_background:
            for batch_id, bboxes in enumerate(self.batched_bboxes):
                if processing_interrupted():
                    return x_in

                x_tile = torch.cat([x_shifted[bbox.slicer] for bbox in bboxes], dim=0)
                t_tile = repeat_to_batch_size(t_in, x_tile.shape[0])
                c_tile, tile_cond = self._build_c_tile(
                    c_in, x_in, x_tile, cond_or_uncond, bboxes, batch_id, t_tile, shifts=(sh_h, sh_w), shift_condition=condition
                )
                x_tile_out = self._call_model(model_function, x_tile, t_tile, c_tile, tile_cond)

                for i, bbox in enumerate(bboxes):
                    self.x_buffer[bbox.slicer] = x_tile_out[i * N : (i + 1) * N].float()
                del x_tile_out, x_tile, t_tile, c_tile

        self.x_buffer = _roll_spatial(self.x_buffer, -sh_h, -sh_w, condition)
        return self.x_buffer.to(dtype=x_in.dtype)


class MixtureOfDiffusers(AbstractDiffusion):
    """Mixture-of-Diffusers Implementation: https://github.com/albarji/mixture-of-diffusers"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.custom_weights: List[Tensor] = []
        self.get_weight = gaussian_weights

    def init_done(self):
        super().init_done()
        self.rescale_factor = 1.0 / self.weights.clamp_min(1e-30)
        for bbox_id, bbox in enumerate(self.custom_bboxes):
            if bbox.blend_mode == BlendMode.BACKGROUND:
                self.custom_weights[bbox_id] *= self.rescale_factor[bbox.slicer]

    @grid_bbox
    def get_tile_weights(self) -> Tensor:
        self.tile_weights = self.get_weight(self.tile_w, self.tile_h, device=self.device)
        return self.tile_weights

    @torch.inference_mode()
    def __call__(self, model_function: BaseModel.apply_model, args: dict):
        x_in: Tensor = args["input"]
        t_in: Tensor = args["timestep"]
        c_in: dict = args["c"]
        cond_or_uncond: List = args.get("cond_or_uncond", [])

        if x_in.ndim < 4:
            return self._call_model(model_function, x_in, t_in, c_in, cond_or_uncond)

        N = x_in.shape[0]
        self._ensure_grid(x_in)

        if self.num_tiles == 1:
            return self._call_model(model_function, x_in, t_in, c_in, cond_or_uncond)

        self.reset_buffer(x_in)

        if self.draw_background:
            for batch_id, bboxes in enumerate(self.batched_bboxes):
                if processing_interrupted():
                    return x_in

                x_tile = torch.cat([x_in[bbox.slicer] for bbox in bboxes], dim=0)
                t_tile = repeat_to_batch_size(t_in, x_tile.shape[0])
                c_tile, tile_cond = self._build_c_tile(c_in, x_in, x_tile, cond_or_uncond, bboxes, batch_id, t_tile)
                x_tile_out = self._call_model(model_function, x_tile, t_tile, c_tile, tile_cond)

                for i, bbox in enumerate(bboxes):
                    w = self.tile_weights * self.rescale_factor[bbox.slicer]
                    self.x_buffer[bbox.slicer] += x_tile_out[i * N : (i + 1) * N].float() * w
                del x_tile_out, x_tile, t_tile, c_tile

        return self.x_buffer.to(dtype=x_in.dtype)


MAX_RESOLUTION = 8192


class TiledDiffusion:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "method": (["MultiDiffusion", "Mixture of Diffusers", "SpotDiffusion"], {"default": "Mixture of Diffusers"}),
                "tile_width": ("INT", {"default": 96 * opt_f, "min": 16, "max": MAX_RESOLUTION, "step": 16}),
                "tile_height": ("INT", {"default": 96 * opt_f, "min": 16, "max": MAX_RESOLUTION, "step": 16}),
                "tile_overlap": ("INT", {"default": 8 * opt_f, "min": 0, "max": 256 * opt_f, "step": 4 * opt_f}),
                "tile_batch_size": ("INT", {"default": 4, "min": 1, "max": MAX_RESOLUTION, "step": 1}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "_for_testing"
    instances = WeakSet()

    @classmethod
    def IS_CHANGED(s, *args, **kwargs):
        for o in s.instances:
            o.impl.reset()
        return ""

    def __init__(self) -> None:
        self.__class__.instances.add(self)

    def apply(self, model: ModelPatcher, method, tile_width, tile_height, tile_overlap, tile_batch_size):
        if method == "Mixture of Diffusers":
            self.impl = MixtureOfDiffusers()
        elif method == "MultiDiffusion":
            self.impl = MultiDiffusion()
        else:
            self.impl = SpotDiffusion()

        latent_fmt = getattr(getattr(model, "model", None), "latent_format", None)
        raw_ratio = getattr(latent_fmt, "spacial_downscale_ratio", None)
        if raw_ratio is not None:
            _, compression = _spatial_ratio(raw_ratio, default=8)
        else:
            compression = 4 if "CASCADE" in str(getattr(getattr(model, "model", None), "model_type", "")) else 8

        diffusion_model = getattr(getattr(model, "model", None), "diffusion_model", None)
        from comfy.ldm.anima.model import Anima

        if isinstance(diffusion_model, Anima):
            self.impl.anima_rope = diffusion_model.pos_embedder
            raw_ps = diffusion_model.patch_spatial
        else:
            raw_ps = getattr(diffusion_model, "patch_size", 1)
        if isinstance(raw_ps, (tuple, list)):
            patch_size = max(1, int(raw_ps[-1]))
        else:
            patch_size = max(1, int(raw_ps or 1))

        def _align(val: int) -> int:
            return max(patch_size, (max(patch_size, int(val)) // patch_size) * patch_size)

        lat_w = _align(tile_width // compression)
        lat_h = _align(tile_height // compression)
        lat_overlap = ((max(0, int(tile_overlap)) // compression) // patch_size) * patch_size

        self.impl.tile_width = lat_w
        self.impl.tile_height = lat_h
        self.impl.tile_overlap = lat_overlap
        self.impl.tile_batch_size = max(1, int(tile_batch_size))
        self.impl.compression = compression
        self.impl.patch_size = patch_size
        self.impl.width = tile_width
        self.impl.height = tile_height
        self.impl.overlap = tile_overlap
        self.impl.shift_method = model.model_options.get("tiled_diffusion_shift_method", "random")
        self.impl.seed = int(model.model_options.get("tiled_diffusion_seed", 0) or 0)
        self.impl.dit_global_rope = bool(model.model_options.get("tiled_diffusion_dit_global_rope", True))
        self.impl.prev_wrapper = model.model_options.get("model_function_wrapper", None)

        model = model.clone()
        model.set_model_unet_function_wrapper(self.impl)
        model.model_options["tiled_diffusion"] = True
        return (model,)
