import contextlib
import types

# frames that go through an upscaler at once
CHUNK = 8
TILE = 512
OVERLAP = 32
# the Upscale by slider default, for a request that names an upscaler and no factor
FACTOR = 2.0
# upscalers without a model, that only resize
RESIZE_ONLY = ('Lanczos', 'Nearest')


def default_name(choices=None):
    from modules import shared

    name = getattr(shared.opts, 'video_upscaler_default', 'None') or 'None'
    if choices is not None and name not in choices:
        return 'None'
    return name


def requested(p):
    name, factor = getattr(p, 'video_upscaler', None), getattr(p, 'video_upscale_by', None)
    if not name or name == 'None':
        return None
    factor = FACTOR if factor is None else float(factor)
    # a 1x model (denoise, deblur) still runs at factor 1, a plain resize has nothing to do
    return None if factor == 1.0 and name in RESIZE_ONLY else (name, factor)


def find(family, name):
    from modules import shared
    from modules_forge import native_pipeline

    found = next((x for x in shared.sd_upscalers if x.name == name), None)
    if found is None:
        who = f'{native_pipeline.label(family)}: ' if family is not None else ''
        raise ValueError(f'{who}video upscaler {name!r} not found: use a name from /sdapi/v1/upscalers')
    return found


def target(width, height, factor):
    # ImageScaleBy sizes, even for the yuv420p of the mp4
    return tuple(side - side % 2 for side in (round(width * factor), round(height * factor)))


def resize(frames, width, height, method):
    import comfy.utils

    return comfy.utils.common_upscale(frames.movedim(-1, 1), width, height, method, 'disabled').movedim(1, -1)


def spandrel_model(data):
    import spandrel
    from modules import devices, modelloader

    try:
        loaded = data.scaler.load_model(data.data_path)
    except NotImplementedError:
        return None
    if isinstance(loaded, str):
        load = getattr(data.scaler, '_load_spandrel', None)
        loaded = load(loaded) if load is not None else modelloader.load_spandrel_model(loaded, device=devices.cpu)
    return loaded if isinstance(loaded, spandrel.ImageModelDescriptor) else None


def with_model(model, frames, state):
    import torch
    import comfy.model_management
    import comfy.utils

    # ImageUpscaleWithModel.upscale of the pin
    dtype = next(model.model.parameters()).dtype
    in_img = frames.movedim(-1, -3).to(state.device)
    while True:
        try:
            s = comfy.utils.tiled_scale(in_img, lambda a: model(a.to(dtype)).float(), tile_x=state.tile, tile_y=state.tile, overlap=OVERLAP,
                                        upscale_amount=model.scale, output_device=comfy.model_management.intermediate_device())
            break
        except Exception as e:
            comfy.model_management.raise_non_oom(e)
            state.tile //= 2
            if state.tile < 128:
                raise e
    return torch.clamp(s.movedim(-3, -1), min=0, max=1.0).to(comfy.model_management.intermediate_dtype())


@contextlib.contextmanager
def model_route(model, size, factor):
    import comfy.model_management

    device = comfy.model_management.get_torch_device()
    previous = next(model.model.parameters()).device
    state = types.SimpleNamespace(device=device, tile=TILE, loaded=False)

    def run(frames):
        if device.type != 'cpu':
            # memory_required of ImageUpscaleWithModel in the pin, for this chunk, plus the model before it loads
            memory = (TILE * TILE * 3) * frames.element_size() * max(model.scale, 1.0) * 384.0 + frames.nelement() * frames.element_size()
            if not state.loaded:
                memory += comfy.model_management.module_size(model.model)
            comfy.model_management.free_memory(memory, device)
        if not state.loaded:
            model.to(device)
            state.loaded = True
        out = with_model(model, frames, state)
        return out if factor == model.scale else resize(out, *size, 'lanczos')
    try:
        yield run
    finally:
        if state.loaded:
            model.to(previous)


def per_frame(data, factor):
    import numpy
    import torch
    from PIL import Image

    def run(frames):
        out = []
        for frame in frames:
            image = Image.fromarray((frame * 255).clamp(0, 255).byte().cpu().numpy())
            image = data.scaler.upscale(image, factor, data.data_path)
            out.append(torch.from_numpy(numpy.asarray(image.convert('RGB'), dtype=numpy.float32) / 255.0))
        return torch.stack(out)
    return run


@contextlib.contextmanager
def route(data, size, factor):
    from modules import upscaler

    method = 'lanczos' if isinstance(data.scaler, upscaler.UpscalerLanczos) else 'nearest-exact' if isinstance(data.scaler, upscaler.UpscalerNearest) else None
    if method is not None:
        yield lambda frames: resize(frames, *size, method)
        return
    model = spandrel_model(data)
    if model is None:
        from modules import upscaler_utils

        # an upscaler with a session (RTX VSR) keeps its effect for every frame of the video and closes it after
        session = getattr(data.scaler, 'session', None)
        with upscaler_utils.upscaler_session():
            with session() if session is not None else contextlib.nullcontext():
                yield per_frame(data, factor)
        return
    with model_route(model, size, factor) as run:
        yield run


def stopped():
    from modules import shared

    return shared.state.interrupted or shared.state.skipped


def apply(p, family, pixels, convert=None):
    import torch

    wanted = requested(p)
    if wanted is None:
        return pixels if convert is None else convert(pixels)
    name, factor = wanted
    data = find(family, name)
    size = target(pixels.shape[-2], pixels.shape[-3], factor)
    out = None
    with torch.no_grad(), route(data, size, factor) as run:
        for start in range(0, pixels.shape[0], CHUNK):
            # an interrupted or skipped job keeps the decoded frames, instead of a video with frames of two routes
            if stopped():
                return None
            part = run(pixels[start:start + CHUNK]).cpu()
            part = part if convert is None else convert(part)
            if out is None:
                out = torch.empty((pixels.shape[0], *part.shape[1:]), dtype=part.dtype)
            out[start:start + part.shape[0]] = part
    return None if stopped() else out


def videos(p, family, pixels, convert):
    wanted = requested(p)
    if wanted is not None and not stopped():
        out = []
        try:
            for x in pixels:
                frames = apply(p, family, x, convert)
                if frames is None:
                    break
                out.append(frames)
            else:
                return out, wanted
        except Exception as e:
            from modules import devices, errors
            from modules_forge import dynamic_vram, native_pipeline

            out.clear()
            task = f'Warning: video upscaling ({wanted[0]}) failed, keeping decoded frames'
            detail = f'{type(e).__name__}: {e}' if str(e).strip() else type(e).__name__
            notice_text = f'Warning: video upscaling ({wanted[0]}) failed ({detail}), keeping decoded frames'
            errors.display(e, task)
            comment = getattr(p, 'comment', None)
            if callable(comment):
                comment(notice_text)
            elif hasattr(p, '__dict__'):
                comments = getattr(p, 'comments', None)
                if not isinstance(comments, dict):
                    comments = {}
                    p.comments = comments
                comments[notice_text] = 1
            native_pipeline.notice(p, notice_text)
            dynamic_vram.after_stage()
            devices.torch_gc()
    return [convert(x) for x in pixels], None
