import contextlib
import enum
import importlib
import importlib.metadata
import io
import os
import subprocess
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def frames(count=5, height=24, width=32, seed=0):
    import torch

    return torch.rand([count, height, width, 3], generator=torch.Generator().manual_seed(seed))


def fake_model(scale=2):
    import spandrel
    import torch

    class Nearest(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones([]))

        def forward(self, x):
            return torch.nn.functional.interpolate(x * self.weight, scale_factor=scale, mode="nearest")

    architecture = next(iter(spandrel.MAIN_REGISTRY.architectures()))
    model = Nearest()
    return spandrel.ImageModelDescriptor(model, model.state_dict(), architecture, "SR", [], True, True, scale, 3, 3)


def run_checks():
    from unittest import mock

    import numpy
    import torch
    import comfy.supported_models
    import comfy.utils
    from modules import processing, sd_models, shared, upscaler
    from modules.api import models as api_models
    from modules_forge import families, family_controls, native_pipeline, video_upscale

    checks = {}
    by_name = {cls.__name__: cls for cls in comfy.supported_models.models}
    family = families.describe(by_name["MiniMaxH3"])

    class Fake(upscaler.Upscaler):
        def __init__(self, loaded):
            super().__init__(False)
            self.name, self.loaded, self.calls = "Fake", loaded, []
            self.scalers = [upscaler.UpscalerData("Fake model", "fake.pth", self, 2)]

        def load_model(self, path):
            if self.loaded is None:
                raise NotImplementedError
            return self.loaded

        def do_upscale(self, img, selected_model):
            self.calls.append(selected_model)
            return img.resize((img.width * 2, img.height * 2), resample=upscaler.NEAREST)

    model, model_1x = fake_model(), fake_model(1)
    model_1x.model.weight.data.fill_(0.5)
    spandrel_like, spandrel_1x, per_frame = Fake(model), Fake(model_1x), Fake(None)
    spandrel_like.scalers[0].name, spandrel_1x.scalers[0].name, per_frame.scalers[0].name = "Fake spandrel", "Fake 1x", "Fake per frame"
    shared.sd_upscalers = [*upscaler.UpscalerNone().scalers, *upscaler.UpscalerLanczos().scalers, *upscaler.UpscalerNearest().scalers, *spandrel_like.scalers, *spandrel_1x.scalers, *per_frame.scalers]

    def p(name, factor):
        return types.SimpleNamespace(video_upscaler=name, video_upscale_by=factor)

    x = frames()
    bchw = x.movedim(-1, 1)
    lanczos = video_upscale.apply(p("Lanczos", 1.5), family, x)
    checks["Lanczos: common_upscale lanczos 'disabled' of the pin to round(W*factor) x round(H*factor), bit for bit"] = (
        list(lanczos.shape) == [5, 36, 48, 3] and torch.equal(lanczos, comfy.utils.common_upscale(bchw, 48, 36, "lanczos", "disabled").movedim(1, -1)))
    nearest = video_upscale.apply(p("Nearest", 2.0), family, x)
    checks["Nearest: common_upscale nearest-exact, bit for bit"] = torch.equal(nearest, comfy.utils.common_upscale(bchw, 64, 48, "nearest-exact", "disabled").movedim(1, -1))

    def pin_chain(scale_by=None):
        s = comfy.utils.tiled_scale(bchw, lambda a: model(a.float()), tile_x=512, tile_y=512, overlap=32, upscale_amount=model.scale, output_device="cpu")
        s = torch.clamp(s.movedim(-3, -1), min=0, max=1.0)
        if scale_by is None:
            return s
        samples = s.movedim(-1, 1)
        return comfy.utils.common_upscale(samples, round(samples.shape[3] * scale_by), round(samples.shape[2] * scale_by), "lanczos", "disabled").movedim(1, -1)

    same = video_upscale.apply(p("Fake spandrel", 2.0), family, x)
    resized = video_upscale.apply(p("Fake spandrel", 1.5), family, x)
    checks["spandrel model: tiled_scale of ImageUpscaleWithModel, bit for bit, and no resize when the factor is the model scale"] = torch.equal(same, pin_chain()) and torch.equal(same, x.repeat_interleave(2, 1).repeat_interleave(2, 2))
    checks["spandrel model: then ImageScaleBy lanczos for the rest of the factor, bit for bit"] = list(resized.shape) == [5, 36, 48, 3] and torch.equal(resized, pin_chain(0.75))
    per = video_upscale.apply(p("Fake per frame", 2.0), family, x)
    pil = [per_frame.upscale(upscaler.Image.fromarray((f * 255).clamp(0, 255).byte().numpy()), 2.0, "fake.pth") for f in x]
    checks["other upscalers: Upscaler.upscale per frame of the uint8 frame"] = (
        list(per.shape) == [5, 48, 64, 3] and torch.equal((per * 255).round().byte(), torch.stack([torch.from_numpy(numpy.array(i)) for i in pil])) and per_frame.calls[-1] == "fake.pth")

    chunk = video_upscale.CHUNK
    try:
        video_upscale.CHUNK = 2
        small = [video_upscale.apply(p(name, factor), family, x) for name, factor in (("Lanczos", 1.5), ("Fake spandrel", 1.5), ("Fake per frame", 2.0))]
        converted = video_upscale.apply(p("Fake spandrel", 1.5), family, x, native_pipeline.frames_uint8)
    finally:
        video_upscale.CHUNK = chunk
    checks["chunks of frames give what one pass gives, also with the uint8 conversion per chunk"] = (
        all(torch.equal(a, b) for a, b in zip(small, (lanczos, resized, per))) and torch.equal(converted, native_pipeline.frames_uint8(resized)))
    checks["no upscaler, None, or Lanczos and Nearest at factor 1 return the frames untouched"] = all(
        video_upscale.apply(q, family, x) is x for q in (types.SimpleNamespace(), p(None, 2.0), p("None", 2.0), p("Lanczos", 1.0), p("Nearest", 1.0)))
    one_x = video_upscale.apply(p("Fake 1x", 1.0), family, x)
    calls = len(per_frame.calls)
    per_1x = video_upscale.apply(p("Fake per frame", 1.0), family, x)
    checks["factor 1: a 1x model runs at the size of the frames, and other upscalers still run their upscale"] = (
        video_upscale.requested(p("Fake 1x", 1.0)) == ("Fake 1x", 1.0) and torch.equal(one_x, x * 0.5)
        and list(per_1x.shape) == list(x.shape) and len(per_frame.calls) == calls + len(x))
    checks["an upscaler without factor uses the 2 of the slider"] = video_upscale.requested(p("Lanczos", None)) == ("Lanczos", 2.0)
    try:
        video_upscale.apply(p("Missing", 2.0), family, x)
        missing = None
    except ValueError as e:
        missing = str(e)
    checks["an unknown upscaler stops with its name"] = missing is not None and "'Missing' not found" in missing

    def request(name):
        return family_controls.request_error(types.SimpleNamespace(override_settings=None, batch_size=1, n_iter=1, prompt="a cat", variant=None, video_upscaler=name))
    unknown = request("R-ESRGAN 4x")
    checks["API: an unknown video_upscaler returns 422 before the generation, None and a listed name pass"] = (
        unknown == "video_upscaler 'R-ESRGAN 4x' is not an upscaler of this install: use a name from /sdapi/v1/upscalers" and all(request(x) is None for x in (None, "None", "Lanczos", "Fake 1x")))
    checks["odd sides from the factor round down to even for the yuv420p of the mp4"] = video_upscale.target(52, 36, 1.25) == (64, 44) and video_upscale.target(736, 416, 1.05) == (772, 436)

    q = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=family), video_upscaler="Fake spandrel", video_upscale_by=1.5)
    video = x.unsqueeze(0)
    gallery = native_pipeline.images(q, video)
    calls = len(per_frame.calls)
    per_q = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=family), video_upscaler="Fake per frame", video_upscale_by=2.0)
    per_gallery = native_pipeline.images(per_q, video)
    checks["images(): the frames of the video are the upscaled ones and the gallery image is their frame 0, without a second upscaler run"] = (
        torch.equal(q.native_frames[0], native_pipeline.frames_uint8(resized)) and list(gallery.shape) == [1, 3, 36, 48]
        and torch.equal(native_pipeline.frames_uint8(gallery.movedim(1, -1)), q.native_frames[0][:1]) and q.video_upscaled == ("Fake spandrel", 1.5)
        and len(per_frame.calls) == calls + len(x) and torch.equal(native_pipeline.frames_uint8(per_gallery.movedim(1, -1)), per_q.native_frames[0][:1]))
    level = torch.arange(256, dtype=torch.uint8).reshape(1, 16, 16, 1).expand(1, 16, 16, 3)
    checks["uint8 frame / 255 gives back the same uint8 in frames_uint8 and in the 255. * x astype of processing"] = (
        torch.equal(native_pipeline.frames_uint8(level.float() / 255.0), level) and numpy.array_equal((255. * (level.float() / 255.0).numpy()).astype(numpy.uint8), level.numpy()))
    plain = types.SimpleNamespace()
    native_pipeline.images(plain, video)
    still = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=family), video_upscaler="Lanczos", video_upscale_by=2.0)
    still_gallery = native_pipeline.images(still, x[:1].unsqueeze(0))
    checks["images(): without upscaler the frames are the decoded ones, and a still image with 1 frame is not upscaled"] = (
        torch.equal(plain.native_frames[0], native_pipeline.frames_uint8(x)) and plain.video_upscaled is None
        and getattr(still, "video_upscaled", None) is None and torch.equal(still_gallery[0], x[0].movedim(-1, 0)))

    skipped = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=family), video_upscaler="Fake per frame", video_upscale_by=2.0)
    interrupted = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=family), video_upscaler="Fake per frame", video_upscale_by=2.0)
    calls = len(per_frame.calls)
    original = per_frame.do_upscale

    def interrupt_on_third(img, selected_model):
        if len(per_frame.calls) == calls + 2:
            shared.state.interrupted = True
        return original(img, selected_model)
    try:
        shared.state.skipped = True
        skipped_gallery = native_pipeline.images(skipped, video)
        shared.state.skipped = False
        video_upscale.CHUNK = 2
        with mock.patch.object(per_frame, "do_upscale", side_effect=interrupt_on_third):
            native_pipeline.images(interrupted, video)
    finally:
        shared.state.skipped = shared.state.interrupted = False
        video_upscale.CHUNK = chunk
    checks["interrupt or skip: the decoded frames stay, before or in the middle of the upscale, and nothing is recorded for the infotext"] = (
        torch.equal(skipped.native_frames[0], native_pipeline.frames_uint8(x)) and skipped.video_upscaled is None and torch.equal(skipped_gallery[0], x[0].movedim(-1, 0))
        and len(per_frame.calls) == calls + 3 and torch.equal(interrupted.native_frames[0], native_pipeline.frames_uint8(x)) and interrupted.video_upscaled is None)

    from modules import devices, errors
    from modules_forge import dynamic_vram

    oom_q = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=family), video_upscaler="Fake spandrel", video_upscale_by=2.0)
    custom_comments = []
    comment_q = types.SimpleNamespace(
        sd_model=types.SimpleNamespace(family=family),
        video_upscaler="Fake spandrel",
        video_upscale_by=2.0,
        comment=custom_comments.append,
    )
    real_oom_p = processing.StableDiffusionProcessingTxt2Img(prompt="a cat", video_upscaler="Fake spandrel", video_upscale_by=2.0)
    gc_calls = []
    after_stage_calls = []
    displayed = []
    with mock.patch.object(video_upscale, "apply", side_effect=RuntimeError("CUDA out of memory")), \
            mock.patch.object(dynamic_vram, "after_stage", side_effect=lambda: after_stage_calls.append(True)), \
            mock.patch.object(devices, "torch_gc", side_effect=lambda: gc_calls.append(True)), \
            mock.patch.object(errors, "display", side_effect=lambda exc, task, **kw: displayed.append((type(exc), str(exc), task))):
        fallback_frames, fallback_info = video_upscale.videos(oom_q, family, video, native_pipeline.frames_uint8)
        oom_gallery = native_pipeline.images(oom_q, video)
        _, comment_q_info = video_upscale.videos(comment_q, family, video, native_pipeline.frames_uint8)
        real_frames, real_info = video_upscale.videos(real_oom_p, family, video, native_pipeline.frames_uint8)
    real_processed = processing.Processed(real_oom_p, [])
    try:
        video_upscale.apply(p("Missing", 2.0), family, x)
        direct_missing_err = None
    except ValueError as e:
        direct_missing_err = str(e)
    checks["medios#4: OOM/RuntimeError inside videos() frees memory and preserves decoded frames with upscaled_info=None while apply() still raises ValueError"] = (
        fallback_info is None
        and len(fallback_frames) == 1
        and torch.equal(fallback_frames[0], native_pipeline.frames_uint8(x))
        and oom_q.video_upscaled is None
        and torch.equal(oom_q.native_frames[0], native_pipeline.frames_uint8(x))
        and torch.equal(oom_gallery[0], x[0].movedim(-1, 0))
        and len(after_stage_calls) == 4
        and len(gc_calls) == 4
        and len(displayed) == 4 and displayed[0][:2] == (RuntimeError, "CUDA out of memory")
        and direct_missing_err is not None and "'Missing' not found" in direct_missing_err
    )
    checks["videos() fallback adds a visible UI notice via p.comment / p.comments while keeping decoded frames"] = (
        isinstance(getattr(oom_q, "comments", None), dict)
        and any("Fake spandrel" in k and "CUDA out of memory" in k and "keeping decoded frames" in k for k in oom_q.comments)
        and comment_q_info is None
        and len(custom_comments) == 1 and "Fake spandrel" in custom_comments[0] and "CUDA out of memory" in custom_comments[0]
        and real_info is None and len(real_frames) == 1 and torch.equal(real_frames[0], native_pipeline.frames_uint8(x))
        and any("Fake spandrel" in k and "CUDA out of memory" in k for k in real_oom_p.comments)
        and "Fake spandrel" in real_processed.comments and "CUDA out of memory" in real_processed.comments
    )

    real_with_model = video_upscale.with_model
    freed = []
    half = x.half()
    try:
        video_upscale.CHUNK = 2
        with mock.patch("comfy.model_management.get_torch_device", return_value=types.SimpleNamespace(type="cuda")), \
                mock.patch("comfy.model_management.free_memory", side_effect=lambda memory, device: freed.append(memory)), \
                mock.patch.object(video_upscale, "with_model", lambda m, f, s: real_with_model(m, f, types.SimpleNamespace(device=torch.device("cpu"), tile=s.tile))), \
                mock.patch.object(model, "to"):
            video_upscale.apply(p("Fake spandrel", 2.0), family, half)
    finally:
        video_upscale.CHUNK = chunk
    pin = [(512 * 512 * 3) * 2 * 2.0 * 384.0 + n * 24 * 32 * 3 * 2 for n in (2, 2, 1)]
    checks["model route: free_memory per chunk with memory_required of the pin's ImageUpscaleWithModel at the element size of the frames, plus the model on the first chunk"] = (
        freed == [pin[0] + 4, pin[1], pin[2]])

    fields = {f["key"]: f for f in api_models.FAMILY_FIELDS}
    txt2img = processing.StableDiffusionProcessingTxt2Img(prompt="a cat")
    checks["API: video_upscaler and video_upscale_by in FAMILY_FIELDS and in both request models, attributes of processing"] = (
        {"video_upscaler", "video_upscale_by"} <= set(fields) and all({"video_upscaler", "video_upscale_by"} <= set(m.model_fields) for m in (api_models.StableDiffusionTxt2ImgProcessingAPI, api_models.StableDiffusionImg2ImgProcessingAPI))
        and txt2img.video_upscaler is None and txt2img.video_upscale_by is None)

    def stub(name):
        return types.SimpleNamespace(family=families.describe(by_name[name]), sd_checkpoint_info=types.SimpleNamespace(title=f"{name}.safetensors [0] [{name}]", filename=f"/models/{name}.safetensors"),
                                     forge_objects_original=types.SimpleNamespace(unet=types.SimpleNamespace(get_model_object=lambda key: None)))

    sd_models.model_data.sd_model = stub("MiniMaxH3")
    ran = processing.StableDiffusionProcessingTxt2Img(prompt="a cat", frames=22, video_upscaler="Lanczos", video_upscale_by=1.5)
    native_pipeline.images(ran, video)
    info = native_pipeline.infotext(ran)
    unset = native_pipeline.infotext(processing.StableDiffusionProcessingTxt2Img(prompt="a cat", frames=22))
    asked = native_pipeline.infotext(processing.StableDiffusionProcessingTxt2Img(prompt="a cat", frames=22, video_upscaler="Lanczos", video_upscale_by=1.5))
    one = processing.StableDiffusionProcessingTxt2Img(prompt="a cat", frames=1, video_upscaler="Lanczos", video_upscale_by=1.5)
    native_pipeline.images(one, x[:1].unsqueeze(0))
    single = native_pipeline.infotext(one)
    video_p = processing.StableDiffusionProcessingTxt2Img(prompt="a cat")
    family_controls.setup(video_p, "None", 0, False, 40, 12.5, None, None, "Lanczos", 1.5, None, None, None, None)
    none_p = processing.StableDiffusionProcessingTxt2Img(prompt="a cat")
    family_controls.setup(none_p, "None", 0, False, 40, 12.5, None, None, "None", 2.0, None, None, None, None)
    sd_models.model_data.sd_model = stub("Anima")
    image_p = processing.StableDiffusionProcessingTxt2Img(prompt="a cat")
    family_controls.setup(image_p, "None", 0, False, 40, 12.5, None, None, "Lanczos", 1.5, None, None, None, None)
    sd_models.model_data.sd_model = None
    keys = {"Video upscaler", "Video upscale by"}
    checks["infotext: Video upscaler and Video upscale by only when the upscale ran, not when it was only asked or for a still image"] = (
        info.get("Video upscaler") == "Lanczos" and info.get("Video upscale by") == 1.5 and not keys & set(unset) and not keys & set(asked) and not keys & set(single))

    import gradio as gr
    with gr.Blocks():
        controls = family_controls.create(lambda name: name)
    by_component = {field.component.label: field for field in controls.paste_fields}
    pasted = {label: by_component[label].function for label in ("Upscaler", "Upscale by")}
    checks["paste: the parameters of a video without upscaler set Upscaler None and Upscale by 2, and an upscaled one sets both"] = (
        (pasted["Upscaler"]({"Frames": "121"}), pasted["Upscale by"]({"Frames": "121"})) == ("None", 2.0)
        and (pasted["Upscaler"]({"Video upscaler": "Lanczos", "Video upscale by": "1.5"}), pasted["Upscale by"]({"Video upscale by": "1.5"})) == ("Lanczos", "1.5")
        and by_component["Upscaler"].api == "video_upscaler" and by_component["Upscale by"].api == "video_upscale_by")

    def bound(value):
        try:
            return api_models.StableDiffusionTxt2ImgProcessingAPI(video_upscale_by=value).video_upscale_by
        except Exception:
            return None
    checks["API: video_upscale_by from 1 to 8, the bound of ComfyUI's ImageScaleBy, while the UI slider goes to 4"] = (
        (bound(1), bound(8), bound(0.5), bound(8.5)) == (1, 8, None, None)
        and (controls.inputs[controls.names.index("upscaler")].label, controls.inputs[controls.names.index("upscale_by")].maximum) == ("Upscaler", 4.0))
    checks["Family script: the upscaler reaches p only for video families and when it is not None"] = (
        (video_p.video_upscaler, video_p.video_upscale_by, video_p.frames) == ("Lanczos", 1.5, 40) and (none_p.video_upscaler, none_p.video_upscale_by) == (None, None)
        and (image_p.video_upscaler, image_p.video_upscale_by) == (None, None))

    from modules import modelloader, rtx_vsr_model
    fake = types.ModuleType("nvvfx")
    fake.QualityLevel = enum.Enum("QualityLevel", ["BICUBIC", "LOW", "ULTRA", "DENOISE_LOW", "DEBLUR_HIGH", "HIGHBITRATE_LOW", "STREAMING_MEDIUM"])
    fake.ImageEncoding = types.SimpleNamespace(RGB8="RGB8")
    log = []

    class Effect:
        fail = False

        def __init__(self, quality, strength, device, image_encoding):
            self.quality = quality.name
            log.append(("open", self.quality))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            log.append(("close", self.quality))
            return False

        def load(self):
            if Effect.fail:
                raise RuntimeError("load failed")
    fake.VideoSuperRes = Effect
    cuda = mock.patch("comfy.model_management.get_torch_device", return_value=torch.device("cuda", 0))
    real_version = importlib.metadata.version

    def installed(found):
        def version(name):
            if name != "nvidia-vfx":
                return real_version(name)
            if found is None:
                raise importlib.metadata.PackageNotFoundError(name)
            return found
        return mock.patch("importlib.metadata.version", version)

    with mock.patch.dict(sys.modules, {"nvvfx": fake}), cuda, installed(None):
        checks["RTX VSR: without nvidia-vfx metadata it has no scalers"] = rtx_vsr_model.UpscalerRTXVSR().scalers == []
    with mock.patch.dict(sys.modules, {"nvvfx": None}), cuda, installed("0.2.0.0"):
        modelloader.load_upscalers()
        listed = [x.name for x in shared.sd_upscalers]
        checks["RTX VSR: without nvvfx it has no scalers and load_upscalers lists none"] = (
            rtx_vsr_model.UpscalerRTXVSR().scalers == [] and "Lanczos" in listed and not any(name.startswith("RTX VSR") for name in listed))
    with mock.patch.dict(sys.modules, {"nvvfx": fake}), cuda, mock.patch.object(rtx_vsr_model, "warned_version", False), \
            mock.patch.object(rtx_vsr_model.logger, "warning") as warning:
        with installed("0.1.0.1"):
            old_package = (rtx_vsr_model.UpscalerRTXVSR().scalers, rtx_vsr_model.UpscalerRTXVSR().scalers)
        with installed("0.2.0.0"):
            minimum_package = [x.name for x in rtx_vsr_model.UpscalerRTXVSR().scalers]
        warned = [call.args for call in warning.call_args_list]
    checks["RTX VSR: nvidia-vfx 0.1.0.1 registers no scaler and warns once naming the found and the minimum version, 0.2.0.0 registers them"] = (
        old_package == ([], []) and len(minimum_package) == 7
        and warned == [("RTX Video Super Resolution disabled: nvidia-vfx %s is installed and %s or later is needed", "0.1.0.1", "0.2.0.0")])
    with mock.patch.dict(sys.modules, {"nvvfx": fake}), mock.patch("torch.cuda.device", lambda device: contextlib.nullcontext()), installed("0.2.0.0"):
        with mock.patch("torch.cuda.is_available", return_value=True):
            cpu_backend = rtx_vsr_model.UpscalerRTXVSR().scalers
        with cuda:
            rtx = rtx_vsr_model.UpscalerRTXVSR()
        scalers = rtx.scalers
        try:
            rtx.do_upscale(upscaler.Image.new("RGB", (8, 8)), "LOW")
            not_cuda = None
        except RuntimeError as e:
            not_cuda = str(e)

        with rtx.session():
            first = rtx.cached_effect(fake, "LOW", 0, (8, 8), (16, 16))
            again = rtx.cached_effect(fake, "LOW", 0, (8, 8), (16, 16))
            other = rtx.cached_effect(fake, "ULTRA", 0, (8, 8), (16, 16))
        reuse = (log[:], first is again, other is not first, rtx.effect)
        log.clear()
        Effect.fail = True
        try:
            with rtx.session():
                rtx.cached_effect(fake, "LOW", 0, (8, 8), (16, 16))
            failed = None
        except RuntimeError as e:
            failed = str(e)
        Effect.fail = False
        failing = (log[:], failed, rtx.effect)

        alive = []

        def do_upscale(img, selected_model):
            alive.append(rtx.cached_effect(fake, selected_model, 0, img.size, (img.width * 2, img.height * 2)))
            return img.resize((img.width * 2, img.height * 2), resample=upscaler.NEAREST)
        log.clear()
        with mock.patch.object(rtx, "do_upscale", side_effect=do_upscale):
            image = rtx.upscale(upscaler.Image.new("RGB", (16, 8)), 2.0, "LOW")
            single = (log[:], image.size, len(alive), rtx.effect)
            log.clear()
            alive.clear()
            listed = shared.sd_upscalers
            shared.sd_upscalers = [*listed, *scalers]
            try:
                upscaled = video_upscale.apply(p("RTX VSR ULTRA", 2.0), family, x)
            finally:
                shared.sd_upscalers = listed
            video = (log[:], list(upscaled.shape), len(alive), all(e is alive[0] for e in alive), rtx.effect)

    modes = {x.name: (x.data_path, x.scale) for x in scalers}
    checks["RTX VSR: with nvvfx and a CUDA backend device one upscaler per quality mode with BICUBIC, denoise and deblur at 1x, frame by frame for a video and run at Upscale by 1, none when the backend device is not CUDA"] = (
        cpu_backend == [] and not_cuda == "RTX Video Super Resolution needs a CUDA device"
        and modes == {"RTX VSR BICUBIC": ("BICUBIC", 2), "RTX VSR LOW": ("LOW", 2), "RTX VSR ULTRA": ("ULTRA", 2), "RTX VSR DENOISE_LOW": ("DENOISE_LOW", 1),
                      "RTX VSR DEBLUR_HIGH": ("DEBLUR_HIGH", 1), "RTX VSR HIGHBITRATE_LOW": ("HIGHBITRATE_LOW", 2), "RTX VSR STREAMING_MEDIUM": ("STREAMING_MEDIUM", 2)}
        and all(video_upscale.spandrel_model(x) is None for x in scalers)
        and video_upscale.requested(types.SimpleNamespace(video_upscaler="RTX VSR DENOISE_LOW", video_upscale_by=1.0)) == ("RTX VSR DENOISE_LOW", 1.0))
    checks["RTX VSR: the effect is reused while the mode and the size stay, replaced when they change, and closed when the session ends"] = (
        reuse == ([("open", "LOW"), ("close", "LOW"), ("open", "ULTRA"), ("close", "ULTRA")], True, True, None))
    checks["RTX VSR: a load() that fails closes the effect it entered and leaves nothing cached"] = failing == ([("open", "LOW"), ("close", "LOW")], "load failed", None)
    checks["RTX VSR: one image opens the effect and closes it when it is done, a video keeps one effect for all its frames and closes it after"] = (
        single == ([("open", "LOW"), ("close", "LOW")], (32, 16), 1, None)
        and video == ([("open", "ULTRA"), ("close", "ULTRA")], [5, 48, 64, 3], 5, True, None))

    from modules_forge import feature_gate

    video_family, image_family = families.describe(by_name["LTXAV"]), families.describe(by_name["Anima"])

    def stopped(family, **fields):
        try:
            feature_gate.check_video(types.SimpleNamespace(**fields), family)
        except ValueError as e:
            return str(e)
        return None

    hires = stopped(video_family, frames=121, enable_hr=True)
    img2img = stopped(video_family, frames=121, init_latent=torch.zeros([1]), init_images=["x"], image_mask=None)
    inpaint = stopped(video_family, frames=121, init_latent=torch.zeros([1]), init_images=["x"], image_mask="mask")
    checks["video: hires fix, img2img and inpaint stop with a message"] = (
        hires == "LTX-2 does not run hires fix, img2img or inpaint on a video: the request asks for hires fix with 121 frames, 1 frame makes a still image"
        and "asks for img2img with 121" in (img2img or "") and "asks for inpaint with 121" in (inpaint or "")
        and "asks for hires fix and inpaint" in (stopped(video_family, frames=121, enable_hr=True, image_mask="mask") or ""))
    checks["video: txt2img, a still image with 1 frame and image families are not stopped"] = all(x is None for x in (
        stopped(video_family, frames=121, enable_hr=False), stopped(video_family, frames=1, enable_hr=True, init_latent=torch.zeros([1])),
        stopped(video_family, frames=None, enable_hr=True), stopped(image_family, frames=121, enable_hr=True, image_mask="mask")))
    # Exercise the entry point itself so refactoring the pass implementation
    # cannot invalidate the ordering check.
    request = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=video_family),
                                    sampler_name="Euler", scheduler="Simple", batch_size=1, seed=1,
                                    frames=121, enable_hr=True, hr_sampler_name=None, hr_scheduler=None)
    with mock.patch.object(native_pipeline, "enhance") as enhance, mock.patch.object(
            feature_gate, "check_video", wraps=feature_gate.check_video) as gate:
        request.firstpass_image = object()
        try:
            native_pipeline.generate(request)
        except NotImplementedError as error:
            assert "hires fix of a finished image" in str(error)
        else:
            raise AssertionError("Expected the Hires check to run first")
        gate.assert_not_called()
        request.firstpass_image = None
        try:
            native_pipeline.generate(request)
        except ValueError as error:
            assert str(error) == hires
        else:
            raise AssertionError("Expected the video check to reject Hires")
        gate.assert_called_once_with(request, video_family)
        enhance.assert_not_called()
    checks["video: Hires validation precedes video validation and prompt encoding"] = True
    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model", "--loglevel", "warning"]
        importlib.import_module("modules.launch_utils")
        from modules_forge import bootstrap
        with contextlib.redirect_stdout(io.StringIO()):
            bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_video_upscale():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
