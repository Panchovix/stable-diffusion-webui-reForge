import logging
from typing import Callable

import numpy as np
import torch
import tqdm
from PIL import Image

from modules import devices, images, shared, torch_utils

logger = logging.getLogger(__name__)


def pil_image_to_torch_bgr(img: Image.Image) -> torch.Tensor:
    img = np.array(img.convert("RGB"))
    img = img[:, :, ::-1]  # flip RGB to BGR
    img = np.transpose(img, (2, 0, 1))  # HWC to CHW
    img = np.ascontiguousarray(img) / 255  # Rescale to [0, 1]
    return torch.from_numpy(img)


def torch_bgr_to_pil_image(tensor: torch.Tensor) -> Image.Image:
    if tensor.ndim == 4:
        # If we're given a tensor with a batch dimension, squeeze it out
        # (but only if it's a batch of size 1).
        if tensor.shape[0] != 1:
            raise ValueError(f"{tensor.shape} does not describe a BCHW tensor")
        tensor = tensor.squeeze(0)
    assert tensor.ndim == 3, f"{tensor.shape} does not describe a CHW tensor"
    # Clamp, rescale and round on the tensor's device, then copy uint8 (4x less data than float32) to the CPU.
    arr = (tensor.float().clamp(0, 1) * 255.0).round().to(torch.uint8)
    arr = arr.flip(0).permute(1, 2, 0).contiguous()  # BGR to RGB, CHW to HWC
    return Image.fromarray(arr.cpu().numpy(), "RGB")


def _run_upscaler_tensor(model, tensor: torch.Tensor) -> torch.Tensor:
    """Run an upscaler module on a tensor tile with bfloat16->float32 fallback."""
    param = torch_utils.get_param(model)

    with torch.inference_mode():
        tile_tensor = tensor.to(device=param.device, dtype=param.dtype)
        with devices.without_autocast():
            try:
                return model(tile_tensor)
            except RuntimeError as error:
                # "Prefer half-precision upscalers" turns a model that has no fp16 into bf16, but
                # some architectures do not run in it: spandrel's DAT builds its shifted-window
                # mask in float32, and its attention then meets bf16 values (CUDA: "expected scalar
                # type Float but found BFloat16"; CPU: "expected m1 and m2 to have the same dtype").
                # The retry is once only, as the model is no longer in bf16. Such a model is put
                # back in float32 for good and the patch is made again.
                if param.dtype != torch.bfloat16 or not hasattr(model, "float"):
                    raise
                logger.warning("Upscaler model does not run in bfloat16, using float32: %s", error)
                with torch.inference_mode(False), torch.no_grad():
                    model.float()
                return model(tile_tensor.float())


def upscale_pil_patch(model, img: Image.Image) -> Image.Image:
    """
    Upscale a given PIL image using the given model.
    """
    with torch.inference_mode():
        tensor = pil_image_to_torch_bgr(img).unsqueeze(0)  # add batch dimension
        return torch_bgr_to_pil_image(_run_upscaler_tensor(model, tensor))


def upscale_with_offload(
    model: Callable[[torch.Tensor], torch.Tensor],
    img: Image.Image,
    *,
    device,
    tile_size: int,
    tile_overlap: int = 0,
    desc="tiled upscale",
) -> Image.Image:
    """Move a Spandrel upscaler to device for inference, then offload back to CPU."""
    with torch.inference_mode(False), torch.no_grad():
        model.to(device)
    try:
        return upscale_with_model(
            model=model,
            img=img,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            desc=desc,
        )
    finally:
        with torch.inference_mode(False), torch.no_grad():
            model.to(devices.cpu)
        devices.torch_gc()


def _tile_starts(length: int, tile_size: int, overlap: int):
    """Compute tile start offsets, clamping the final tile so all tiles are full-sized."""
    if length <= tile_size:
        return [0]
    effective_overlap = max(0, min(overlap, tile_size - 1))
    stride = max(1, tile_size - effective_overlap)
    starts = [0]
    while starts[-1] + tile_size < length:
        nxt = min(starts[-1] + stride, length - tile_size)
        if nxt <= starts[-1]:
            break
        starts.append(nxt)
    return starts


def _axis_ramp(length: int, ov: int, at_start: bool, at_end: bool, device: torch.device) -> torch.Tensor:
    """Build a 1D feathered blend profile along one axis, keeping outer borders at 1.0."""
    w = torch.ones(length, device=device, dtype=torch.float32)
    if ov <= 0:
        return w
    r = min(ov, length // 2)
    if r <= 0:
        return w
    if not at_start:
        w[:r] = torch.arange(1, r + 1, device=device, dtype=torch.float32) / (r + 1)
    if not at_end:
        w[-r:] = torch.arange(r, 0, -1, device=device, dtype=torch.float32) / (r + 1)
    return w


@torch.inference_mode()
def upscale_tensor_tiles(
    model: Callable[[torch.Tensor], torch.Tensor],
    tensor: torch.Tensor,
    tile_size: int,
    tile_overlap: int = 0,
    desc: str = "tiled upscale",
):
    """Upscale a (B, C, H, W) tensor by running tiles and feathered-blending overlaps on the output device."""
    _, _, h_in, w_in = tensor.shape
    if tile_size <= 0 or (h_in <= tile_size and w_in <= tile_size):
        if shared.state.interrupted:
            return None
        with tqdm.tqdm(total=1, desc=desc, disable=not shared.opts.enable_upscale_progressbar) as p:
            out = _run_upscaler_tensor(model, tensor)
            p.update(1)
        return out

    xs = _tile_starts(w_in, tile_size, tile_overlap)
    ys = _tile_starts(h_in, tile_size, tile_overlap)
    total_tiles = len(xs) * len(ys)

    result = None
    weights = None
    scale_y = 0.0
    scale_x = 0.0
    exact_scale_y = 0
    exact_scale_x = 0
    ov_out_y = 0
    ov_out_x = 0

    with tqdm.tqdm(total=total_tiles, desc=desc, disable=not shared.opts.enable_upscale_progressbar) as p:
        for y in ys:
            tile_h = min(tile_size, h_in - y)
            at_y_start = y == 0
            at_y_end = (y + tile_h) >= h_in
            for x in xs:
                if shared.state.interrupted:
                    return None
                tile_w = min(tile_size, w_in - x)
                tile = tensor[:, :, y:y + tile_h, x:x + tile_w]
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
                    result = torch.zeros((b_out, c_out, h_out, w_out), device=out.device, dtype=torch.float32)
                    weights = torch.zeros((b_out, 1, h_out, w_out), device=out.device, dtype=torch.float32)

                y_out = y * exact_scale_y if exact_scale_y else int(round(y * scale_y))
                x_out = x * exact_scale_x if exact_scale_x else int(round(x * scale_x))
                wy = _axis_ramp(th_out, ov_out_y, at_y_start, at_y_end, out.device)
                wx = _axis_ramp(tw_out, ov_out_x, x == 0, (x + tile_w) >= w_in, out.device)
                weight = (wy[:, None] * wx[None, :]).unsqueeze(0).unsqueeze(0)

                result[:, :, y_out:y_out + th_out, x_out:x_out + tw_out] += out.to(device=result.device, dtype=torch.float32) * weight
                weights[:, :, y_out:y_out + th_out, x_out:x_out + tw_out] += weight
                p.update(1)

    if result is None or weights is None:
        return None
    result.div_(weights.clamp_min(1e-6))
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
        output = upscale_pil_patch(model, img)
        logger.debug("=> %s", output)
        return output

    tensor = pil_image_to_torch_bgr(img).unsqueeze(0)
    output_tensor = upscale_tensor_tiles(
        model,
        tensor,
        tile_size=tile_size,
        tile_overlap=tile_overlap,
        desc=desc,
    )
    if output_tensor is None:
        return img
    return torch_bgr_to_pil_image(output_tensor)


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

    grid = images.split_grid(img, tile_size, tile_size, tile_overlap)
    newtiles = []

    with tqdm.tqdm(total=grid.tile_count, desc=desc, disable=not shared.opts.enable_upscale_progressbar) as p:
        for y, h, row in grid.tiles:
            newrow = []
            for x, w, tile in row:
                if shared.state.interrupted:
                    return img
                output = upscale_pil_patch(model, tile)
                scale_factor = output.width // tile.width
                newrow.append([x * scale_factor, w * scale_factor, output])
                p.update(1)
            newtiles.append([y * scale_factor, h * scale_factor, newrow])

    newgrid = images.Grid(
        newtiles,
        tile_w=grid.tile_w * scale_factor,
        tile_h=grid.tile_h * scale_factor,
        image_w=grid.image_w * scale_factor,
        image_h=grid.image_h * scale_factor,
        overlap=grid.overlap * scale_factor,
    )
    return images.combine_grid(newgrid)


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
    tensor = pil_image_to_torch_bgr(img).to(dtype=param.dtype).unsqueeze(0)  # add batch dimension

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
    return torch_bgr_to_pil_image(output)
