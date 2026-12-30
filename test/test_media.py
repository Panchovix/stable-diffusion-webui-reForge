import base64
import contextlib
import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JS_KEYS = {"prompt", "all_prompts", "negative_prompt", "all_negative_prompts", "seed", "all_seeds", "subseed", "all_subseeds", "subseed_strength", "width", "height", "sampler_name",
           "cfg_scale", "steps", "batch_size", "restore_faces", "face_restoration_model", "sd_model_name", "sd_model_hash", "sd_vae_name", "sd_vae_hash", "seed_resize_from_w",
           "seed_resize_from_h", "denoising_strength", "extra_generation_params", "index_of_first_image", "infotexts", "styles", "job_timestamp", "clip_skip",
           "is_using_inpainting_conditioning", "version"}


def synthetic(frames=25, height=48, width=64, sample_rate=44100, seconds=2):
    import math
    import torch

    yy, xx = torch.meshgrid(torch.linspace(0, 1, height), torch.linspace(0, 1, width), indexing="ij")
    video = (torch.stack([torch.stack([(xx + k / frames) % 1, yy, (xx * yy + k / 20) % 1], -1) for k in range(frames)]) * 255).byte()
    t = torch.arange(sample_rate * seconds, dtype=torch.float64) / sample_rate
    audio = (0.5 * torch.stack([torch.sin(2 * math.pi * 440 * t), torch.sin(2 * math.pi * 660 * t)])).float()
    return video, audio


def run_checks(data):
    import math
    from fractions import Fraction
    import av
    import torch
    import comfy.supported_models
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from PIL import Image
    from modules import call_queue, processing, shared
    from modules.api import api
    from modules_forge import families, main_thread, media, native_pipeline

    checks = {}
    by_name = {cls.__name__: cls for cls in comfy.supported_models.models}
    video, audio = synthetic()
    text = "a cat\nSteps: 20, Sampler: Euler, Seed: 1, Size: 64x48, Version: test"

    p = processing.StableDiffusionProcessingTxt2Img(sd_model=None, prompt="a cat", width=64, height=48)
    sd = processing.Processed(p, [Image.new("RGB", (64, 48))], info=text, infotexts=[text])
    checks["SD: Processed has no media and js() keeps the keys it had"] = sd.media == [] and set(json.loads(sd.js())) == JS_KEYS
    checks["SD: no native frames, no media"] = native_pipeline.media(types.SimpleNamespace(), 0, text) == []

    def model(name):
        return types.SimpleNamespace(family=families.describe(by_name[name]))

    h3 = types.SimpleNamespace(sd_model=model("MiniMaxH3"), fps=None, native_frames=[video, video[:5]])
    first, second = native_pipeline.media(h3, 0, text), native_pipeline.media(h3, 1, "two")
    checks["video: one MediaResult per batch item with its frames, the fps of the hints and its infotext"] = (
        len(first) == len(second) == 1 and first[0].kind == "video" and first[0].frames is video and first[0].fps == 24 and first[0].infotext == text
        and second[0].frames.shape[0] == 5 and native_pipeline.media(h3, 2, text) == [])
    h3.fps = 12.5
    wan = types.SimpleNamespace(sd_model=model("WAN21_T2V"), fps=None, native_frames=[video])
    checks["video: the requested fps wins, a family without fps in its hints takes media.FPS"] = native_pipeline.media(h3, 0, text)[0].fps == 12.5 and native_pipeline.media(wan, 0, text)[0].fps == media.FPS

    blob = os.path.join(data, "fabricated.mp4")
    with open(blob, "wb") as file:
        file.write(b"fabricated mp4 bytes")
    results = {
        "av": media.MediaResult("av", video, 24.0, audio, 44100, infotext=text),
        "video": media.MediaResult("video", video[:9], 12.0, infotext=text, path=blob),
        "audio": media.MediaResult("audio", audio=audio, sample_rate=44100, infotext=text),
        "none": None,
    }
    chosen = {}

    def fabricated(p):
        chosen["p"] = p
        result = results[chosen["kind"]]
        return processing.Processed(p, [Image.fromarray(video[0].numpy())], seed=1, info=text, infotexts=[text], media=[] if result is None else [result])

    app = FastAPI()
    api.Api(app, call_queue.queue_lock)
    original, api.process_images = api.process_images, fabricated
    inline = mock.patch.object(main_thread, "run_and_wait_result", lambda fn, *a, **kw: fn(*a, **kw))
    inline.start()
    client = TestClient(app)

    def post(kind, endpoint="txt2img", **extra):
        chosen["kind"] = kind
        payload = {"prompt": "a cat", "steps": 1, "width": 64, "height": 48, **extra}
        if endpoint == "img2img":
            buffer = io.BytesIO()
            Image.new("RGB", (64, 48)).save(buffer, format="PNG")
            payload["init_images"] = [base64.b64encode(buffer.getvalue()).decode()]
        response = client.post(f"/sdapi/v1/{endpoint}", json=payload)
        return response.status_code, response.json()

    try:
        status, body = post("av")
        info = json.loads(body["info"])
        image = Image.open(io.BytesIO(base64.b64decode(body["images"][0])))
        item = body["videos"][0] if body.get("videos") else {}
        checks["API: the first frame in images, info with infotexts and version"] = status == 200 and len(body["images"]) == 1 and (image.size == (64, 48)) and (image.convert("RGB").tobytes() == video[0].numpy().tobytes()) and info["infotexts"] == [text] and "version" in info
        checks["API: a video with sound in videos with mime, fps, frames and sample_rate, no audios"] = (
            len(body["videos"]) == 1 and item.get("mime") == "video/mp4" and item.get("fps") == 24.0 and item.get("frames") == 25 and item.get("sample_rate") == 44100 and body["audios"] == [])
        path = os.path.join(data, "api.mp4")
        with open(path, "wb") as file:
            file.write(base64.b64decode(item.get("data", "")))
        with av.open(path) as container:
            v, a = container.streams.video[0], container.streams.audio[0]
            meta = (v.codec_context.name, v.codec_context.format.name, v.average_rate, v.frames, a.codec_context.name, a.codec_context.sample_rate, a.codec_context.layout.name, container.metadata.get("comment"))
        frames, fps = media.read_video(path)
        wave, rate = media.read_audio(path)
        keep = math.ceil(44100 / Fraction(24) * 25)
        checks["mux: h264 yuv420p and aac stereo at the fps with every frame, the audio cut to ceil(sample_rate / fps * frames), the infotext as comment"] = meta == ("h264", "yuv420p", 24, 25, "aac", 44100, "stereo", text) and list(wave.shape) == [2, keep]
        checks["readers: frames float32 [N, H, W, 3] in 0..1 and the frame rate, audio float32 [channels, samples] and the sample rate"] = (
            list(frames.shape) == [25, 48, 64, 3] and frames.dtype == torch.float32 and 0 <= float(frames.min()) and float(frames.max()) <= 1 and fps == Fraction(24)
            and wave.dtype == torch.float32 and rate == 44100)
        checks["mux: the first frame read back is close to the image of the first frame (h264 at crf 18)"] = float((frames[0] * 255 - video[0].float()).abs().mean()) < 8
        # A per-request setting is gone by the time api_media encodes an unsaved result.
        with mock.patch.dict(shared.opts.data, video_container="mkv"):
            output = types.SimpleNamespace(native_frames=[video], native_audio=[audio], native_sample_rate=44100, fps=24, is_api=True)
            results["mkv"] = native_pipeline.media(output, 0, text)[0]
            status, old = post("video", "img2img")
            assert status == 200 and old["videos"][0]["mime"] == "video/mp4"
        status, body = post("mkv")
        item = body["videos"][0]
        mkv = base64.b64decode(item["data"])
        with av.open(io.BytesIO(mkv)) as container:
            checks["API: MKV override survives restore, existing MP4 keeps its MIME"] = (
                status == 200 and item["mime"] == "video/x-matroska" and "matroska" in container.format.name
                and container.streams.audio[0].name == "aac" and container.metadata.get("COMMENT") == text
                and len(list(container.decode(video=0))) == len(video)
            )
        checks["API: invalid container overrides are refused before generation"] = all(
            post("none", endpoint, override_settings={"video_container": "avi"})[0] == 422 for endpoint in ("txt2img", "img2img")
        )
        status, body = post("video", "img2img")
        item = body["videos"][0] if body.get("videos") else {}
        checks["API img2img: a video written to disk is sent as the file, without sound it has no sample_rate"] = (
            status == 200 and base64.b64decode(item.get("data", "")) == b"fabricated mp4 bytes" and item.get("frames") == 9 and item.get("fps") == 12.0 and item.get("sample_rate") is None and body["audios"] == [])
        status, body = post("audio")
        item = body["audios"][0] if body.get("audios") else {}
        checks["API: an audio-only result in audios as flac with its sample rate, no videos"] = status == 200 and body["videos"] == [] and item.get("mime") == "audio/flac" and item.get("sample_rate") == 44100 and item.get("fps") is None and item.get("frames") is None
        path = os.path.join(data, "api.flac")
        with open(path, "wb") as file:
            file.write(base64.b64decode(item.get("data", "")))
        wave, rate = media.read_audio(path)
        with av.open(path) as container:
            comment = container.metadata.get("comment")
        checks["flac: the whole audio back within 16-bit steps, the sample rate and the infotext as comment"] = list(wave.shape) == list(audio.shape) and float((wave - audio).abs().max()) <= 2 ** -15 and rate == 44100 and comment == text
        status, body = post("none")
        checks["API: an image result keeps images and gives empty videos and audios"] = status == 200 and len(body["images"]) == 1 and body["videos"] == [] and body["audios"] == []
        status, body = post("av", send_images=False)
        checks["API: send_images false sends no images, videos or audios"] = status == 200 and body["images"] == [] and body["videos"] == [] and body["audios"] == []
        fields = []
        for extra in ({}, {"duration": 12.5, "lyrics": "la la\nla"}, {"infotext": 'a cat\nSteps: 20, Sampler: Euler, Seed: 1, Duration: 30.5, Lyrics: "la, la"'}):
            status, body = post("none", **extra)
            fields.append((status, chosen["p"].duration, chosen["p"].lyrics))
        refused = [post("none", duration=value)[0] for value in (0, -1)]
        checks["API: duration and lyrics are typed fields that reach p, also pasted from an infotext, a duration of 0 or less is a 422"] = (
            fields == [(200, None, ""), (200, 12.5, "la la\nla"), (200, 30.5, "la, la")] and refused == [422, 422])
    finally:
        inline.stop()
        api.process_images = original
    checks.update(output_checks(data, by_name, video, audio, text))
    checks.update(review_checks(data, video, audio, text))
    checks.update(tempdir_checks(data))
    return checks


def tempdir_checks(data):
    from modules import paths_internal, shared, ui_tempdir

    def seed(folder, names):
        paths = [os.path.join(folder, name) for name in names]
        for path in paths:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as file:
                file.write(b"old")
        return paths

    checks = {}
    default, user, own = paths_internal.default_gradio_temp_dir, os.path.join(data, "user-gradio"), os.path.join(data, "opts-temp")
    swept = seed(default, ("abc/old.png", "abc/old.mp4", "abc/old.mkv", "old.flac"))
    kept = seed(default, ("keep.txt",)) + seed(user, ("old.png", "def/old.mp4", "def/old.mkv", "old.flac")) + seed(own, ("old.png",))
    previous, shared.opts.temp_dir = shared.opts.temp_dir, own
    os.environ["GRADIO_TEMP_DIR"] = user
    try:
        ui_tempdir.cleanup_tmpdr(user_dir=False)
        untouched = all(os.path.exists(path) for path in swept + kept)
        os.environ["GRADIO_TEMP_DIR"] = default
        ui_tempdir.cleanup_tmpdr(user_dir=False)
        cleaned = not any(os.path.exists(path) for path in swept) and all(os.path.exists(path) for path in kept)
        ui_tempdir.cleanup_tmpdr(user_dir=True)
        own_cleaned = not os.path.exists(os.path.join(own, "old.png"))
    finally:
        shared.opts.temp_dir = previous
        os.environ["GRADIO_TEMP_DIR"] = default
    checks["temp dir: a GRADIO_TEMP_DIR set by the user is not touched, nor is opts.temp_dir without clean_temp_dir_at_start"] = untouched
    checks["temp dir: the default Gradio folder under the data dir loses its png, mp4, mkv and flac, other files stay"] = cleaned
    checks["temp dir: with clean_temp_dir_at_start opts.temp_dir loses its png as before"] = own_cleaned
    return checks


def review_checks(data, video, audio, text):
    import math
    from fractions import Fraction
    import av
    import numpy
    import torch
    from modules_forge import media

    checks = {}
    long_audio = torch.cat([audio, audio], dim=1)
    path = os.path.join(data, "fps.mp4")
    media.mp4(media.MediaResult("av", video[:3], 1.0635, long_audio, 44100), path)
    with av.open(path) as container:
        rate = container.streams.video[0].average_rate
    keep = math.ceil((44100 / Fraction(1063, 1000)) * 3)
    checks["mux: the fps rounded to 1/1000 as an exact fraction like the pin, 1.0635 is 1063/1000 and the audio is cut with it"] = (
        rate == Fraction(1063, 1000) and media.read_audio(path)[0].shape[1] == keep != math.ceil((44100 / Fraction(round(1.0635 * 1000), 1000)) * 3))
    media.mp4(media.MediaResult("video", video[:3], numpy.float32(25)), os.path.join(data, "fps32.mp4"))
    with av.open(os.path.join(data, "fps32.mp4")) as container:
        rate = container.streams.video[0].average_rate
    checks["mux: a numpy.float32 fps works"] = rate == 25

    half = audio.bfloat16()
    media.mp4(media.MediaResult("av", video[:3], 24.0, half, 44100), os.path.join(data, "bf16.mp4"))
    media.flac(media.MediaResult("audio", audio=half, sample_rate=44100), os.path.join(data, "bf16.flac"))
    wave, _ = media.read_audio(os.path.join(data, "bf16.flac"))
    keep = math.ceil((44100 / Fraction(24)) * 3)
    checks["mux and flac: bfloat16 audio is cast to float32 like the pin"] = media.read_audio(os.path.join(data, "bf16.mp4"))[0].shape[1] == keep and float((wave - half.float()).abs().max()) <= 2 ** -15

    path = os.path.join(data, "pts.mp4")
    media.mp4(media.MediaResult("video", video[:9], 24.0), path)
    whole, _ = media.read_video(path)
    with av.open(path) as container:
        pts = [frame.pts for frame in container.decode(video=0)]
    original = av.open

    class Shifted:
        # a real container whose decoded frames come two frames earlier, the first two with a negative pts
        def __init__(self, *args, **kwargs):
            self.container = original(*args, **kwargs)

        def __enter__(self):
            self.container.__enter__()
            return self

        def __exit__(self, *args):
            return self.container.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self.container, name)

        def decode(self, *args, **kwargs):
            for frame in self.container.decode(*args, **kwargs):
                frame.pts -= 2 * (pts[1] - pts[0])
                yield frame

    av.open = Shifted
    try:
        early, _ = media.read_video(path)
    finally:
        av.open = original
    checks["reader: frames with a negative pts are left out like the pin (synthetic container over a real mp4, pts moved two frames back)"] = list(early.shape) == [7, 48, 64, 3] and torch.equal(early, whole[2:])
    return checks


def output_checks(data, by_name, video, audio, text):
    import asyncio
    import av
    import gradio as gr
    import gradio.processing_utils
    import torch
    from PIL import Image
    from modules import images, processing, sd_models, shared, ui_common
    from modules_forge import families, family_controls, media, native_pipeline

    checks = {}
    temp = os.path.join(data, "tmp", "gradio")
    checks["GRADIO_TEMP_DIR under the data dir when it is not set"] = os.environ.get("GRADIO_TEMP_DIR") == temp

    def described(name):
        return families.describe(by_name[name])

    def stub(name):
        return types.SimpleNamespace(family=described(name), sd_checkpoint_info=types.SimpleNamespace(title=f"{name}.safetensors [0] [{name}]", filename=f"/models/{name}.safetensors"),
                                     forge_objects_original=types.SimpleNamespace(unet=types.SimpleNamespace(get_model_object=lambda key: None)))

    def probe(path):
        with av.open(path) as container:
            v = container.streams.video[0]
            a = container.streams.audio[0] if container.streams.audio else None
            return (v.codec_context.name, v.average_rate, v.frames, round(float(v.duration * v.time_base), 4), a.codec_context.name if a else None,
                    a.codec_context.sample_rate if a else None, container.metadata.get("comment"))

    outdir = os.path.join(data, "outputs", "txt2img-images")
    sd_models.model_data.sd_model = stub("MiniMaxH3")
    p = processing.StableDiffusionProcessingTxt2Img(prompt="a cat", width=64, height=48, outpath_samples=outdir)
    p.native_frames, p.frames = [video], 25
    first = Image.fromarray(video[0].numpy())
    images.save_image(first, outdir, "", 1, "a cat", "png", info=text, p=p)
    saved = native_pipeline.media(p, 0, text, first.already_saved_as)[0]
    checks["output: the mp4 of a saved image goes to the output folder with the name of its first frame PNG"] = (
        saved.path == os.path.splitext(first.already_saved_as)[0] + ".mp4" and os.path.isfile(saved.path) and probe(saved.path) == ("h264", 24, 25, round(25 / 24, 4), None, None, text))
    unsaved = native_pipeline.media(p, 0, text)[0]
    p.is_api = True
    api_result = native_pipeline.media(p, 0, text)[0]
    checks["output: an unsaved video from the UI goes to a temp file under the data dir, from the API it stays in memory"] = (
        unsaved.path is not None and unsaved.path.startswith(temp + os.sep) and os.path.isfile(unsaved.path) and api_result.path is None)

    with mock.patch.dict(shared.opts.data, video_container="mkv"):
        p.is_api = False
        tmp_mkv = native_pipeline.media(p, 0, text)[0]
        saved_mkv = native_pipeline.media(p, 0, text, os.path.join(outdir, "saved.v2.png"))[0]
    checks["output: temporary and saved MKV, silent video and dotted basename"] = (
        tmp_mkv.path.startswith(temp + os.sep) and tmp_mkv.path.endswith(".mkv")
        and saved_mkv.path == os.path.join(outdir, "saved.v2.mkv") and media.mime(saved_mkv) == "video/x-matroska"
        and media.read_video(saved_mkv.path)[0].shape == video.shape
    )

    av_result = media.MediaResult("av", video, 24.0, audio, 44100, infotext=text)
    media.save(av_result, os.path.join(outdir, "av-check.mp4"))
    flac_result = media.MediaResult("audio", audio=audio, sample_rate=44100, infotext=text)
    media.save(flac_result, os.path.join(outdir, "audio-check.flac"))
    ui_p = types.SimpleNamespace(is_api=False)
    shown = processing.Processed(processing.StableDiffusionProcessingTxt2Img(sd_model=None, prompt="a cat"), [first], seed=1, info=text, infotexts=[text], media=[av_result, flac_result])
    media.remember(ui_p, shown)
    with mock.patch.object(media.latest, "files", [("video", tmp_mkv.path), ("video", saved_mkv.path)]):
        preview, _, downloads = ui_common.media_outputs(shown.js(), include_downloads=True)
        checks["UI: the preview has no misleading MP4 download, both original MKVs are offered"] = (
            preview["buttons"] == [] and preview["value"] == tmp_mkv.path
            and downloads["visible"] and downloads["value"] == [tmp_mkv.path, saved_mkv.path]
        )
    video_update, audio_update, downloads = ui_common.media_outputs(shown.js(), include_downloads=True)
    checks["UI: switching to MP4 restores player download and clears original MKV files"] = (
        video_update["buttons"] == ["download"] and not downloads["visible"] and downloads["value"] is None
    )

    def served_copy(component, value):
        """The path Gradio serves for an output value: postprocess, then the move to its cache that a running demo does."""
        demo, shared.demo = shared.demo, gr.Blocks()
        try:
            moved = asyncio.run(gradio.processing_utils.async_move_files_to_cache(component.postprocess(value), component, postprocess=True))
        finally:
            shared.demo = demo
        return moved["video"]["path"] if "video" in moved else moved["path"]

    served = served_copy(gr.Video(), video_update["value"])
    heard = served_copy(gr.Audio(), audio_update["value"])
    with open(served, "rb") as a, open(av_result.path, "rb") as b:
        same = a.read() == b.read()
    checks["UI: the video and the audio of the last generation are shown, Gradio serves a copy under the data dir without re-encoding"] = (
        video_update["visible"] and audio_update["visible"] and video_update["value"] == av_result.path and audio_update["value"] == flac_result.path
        and served.startswith(temp + os.sep) and heard.startswith(temp + os.sep) and same)
    checks["UI: the served mp4 has h264 and aac, the fps, every frame and the length of the video"] = probe(served) == ("h264", 24, 25, round(25 / 24, 4), "aac", 44100, text)
    other = json.loads(shown.js())
    other["infotexts"] = ["another generation"]
    hidden = ui_common.media_outputs(json.dumps(other)), ui_common.media_outputs("")
    sd = processing.Processed(processing.StableDiffusionProcessingTxt2Img(sd_model=None, prompt="a cat"), [first], seed=1, info=text, infotexts=[text])
    media.remember(ui_p, sd)
    hidden += (ui_common.media_outputs(sd.js()),)
    media.remember(types.SimpleNamespace(is_api=True), shown)
    checks["UI: nothing is shown for another generation, an error, an image result, and the API does not replace what the UI shows"] = (
        all(not v["visible"] and not a["visible"] for v, a in hidden) and not ui_common.media_outputs(shown.js())[0]["visible"])

    p = processing.StableDiffusionProcessingTxt2Img(prompt="a cat", frames=22)
    video_info = native_pipeline.infotext(p)
    sd_models.model_data.sd_model = stub("Anima")
    image_info = native_pipeline.infotext(processing.StableDiffusionProcessingTxt2Img(prompt="a cat"))
    sd_models.model_data.sd_model = None
    checks["infotext: Frames, FPS and Audio VAE only for families with video or audio"] = (
        video_info.get("Frames") == 22 and video_info.get("FPS") == 24 and "Audio VAE" in video_info and not {"Frames", "FPS", "Audio VAE"} & set(image_info))

    with contextlib.redirect_stdout(io.StringIO()):
        same_rule = all(family_controls.frames_run(described(n).frames_rule, f) == native_pipeline.fit(types.SimpleNamespace(width=64, height=64, frames=f), described(n))[2] for n in ("MiniMaxH3", "LTXAV") for f in (1, 5, 20, 22, 90, 120, 362))
    checks["Video accordion: the frames run as the native pipeline rounds them, 5 seconds by default"] = (
        same_rule and family_controls.video_defaults(described("MiniMaxH3"))[1:] == (124, 24) and family_controls.video_defaults(described("LTXAV"))[1:] == (121, media.FPS))

    tab = family_controls.tabs["txt2img"]
    values = [None] * len(family_controls.watched)
    states = {}
    mins = {}
    for name in ("MiniMaxH3", "LTXAV", "Anima", "MOSSImage"):
        sd_models.model_data.sd_model = stub(name)
        out = family_controls.refresh(None, *values)
        again = family_controls.refresh(out[family_controls.memo.state], *values)[tab.controls.frames]
        states[name] = (out[tab.controls.video].get("visible"), out[tab.controls.frames].get("value"), out[tab.controls.fps].get("value"), family_controls.duration_text(20, 24),
                        out[tab.controls.frames].get("step"), again.get("step"), "value" in again)
        mins[name] = (out[tab.controls.frames].get("minimum"), again.get("minimum"))
    sd_models.model_data.sd_model = None
    checks["Video accordion: shown with the defaults of the descriptor for video families, hidden for image families"] = (
        states["MiniMaxH3"][:3] == (True, 124, 24) and states["LTXAV"][:3] == (True, 121, media.FPS) and states["Anima"][0] is False and states["MOSSImage"][0] is False
        and states["MiniMaxH3"][3] == "<p>20 frames run as 22 (17k+5), 0.92 s</p>" and states["Anima"][3] == "")
    checks["Video accordion: the frames step of the rule also when the checkpoint did not change, the value only when it did"] = states["MiniMaxH3"][4:] == (17, 17, False) and states["LTXAV"][4:] == (8, 8, False)
    checks["Video accordion: minimum stays 1 on video families so 1-frame still images can be submitted"] = mins["MiniMaxH3"] == (1, 1) and mins["LTXAV"] == (1, 1)
    sd_models.model_data.sd_model = stub("MiniMaxH3")
    still = family_controls.duration_text(1, 24)
    sd_models.model_data.sd_model = None
    checks["Video accordion: 1 frame is a still image as the native pipeline makes it, with no duration"] = still == "<p>1 frame makes a still image</p>"

    p = processing.StableDiffusionProcessingTxt2Img(sd_model=None, prompt="a cat")
    sd_models.model_data.sd_model = stub("MiniMaxH3")
    family_controls.setup(p, "None", 0, False, 40, 12.5, first, None, "None", 2.0, None, None, None)
    video_p = (p.frames, p.fps, p.first_frame, p.last_frame)
    p = processing.StableDiffusionProcessingTxt2Img(sd_model=None, prompt="a cat")
    sd_models.model_data.sd_model = stub("Anima")
    family_controls.setup(p, "None", 0, False, 40, 12.5, first, None, "None", 2.0, None, None, None)
    sd_models.model_data.sd_model = None
    checks["Family script: frames, FPS, first and last frame reach p only for video families"] = video_p == (40, 12.5, first, None) and (p.frames, p.fps, p.first_frame) == (None, None, None)
    checks.update(audio_checks(data, audio, stub, described))
    return checks


def audio_checks(data, audio, stub, described):
    import numpy
    import torch
    from modules import processing, sd_models
    from modules_forge import family_controls, media

    checks = {}
    first, second = media.waveform_image(audio), media.waveform_image(audio.clone())
    checks["waveform image: an RGB canvas of 1024x256, two calls with the same audio give the same bytes"] = first.mode == "RGB" and first.size == media.WAVEFORM_SIZE == (1024, 256) and first.tobytes() == second.tobytes()
    silence = numpy.asarray(media.waveform_image(torch.zeros([2, 44100])))
    full = numpy.asarray(media.waveform_image(torch.tensor([[1.0, -1.0] * 2048])))
    odd = [media.waveform_image(x).size for x in (torch.zeros([2, 0]), torch.full([1, 100], float("nan")), torch.rand([2, 37]) * 4 - 2, audio.bfloat16())]
    checks["waveform image: silence draws the middle row only, a full scale square wave fills every column, empty, NaN, short, loud and bfloat16 audio do not fail"] = (
        (silence[128] == media.WAVEFORM_COLOR).all() and (silence[:128] == media.WAVEFORM_BACKGROUND).all() and (silence[129:] == media.WAVEFORM_BACKGROUND).all()
        and (full == media.WAVEFORM_COLOR).all() and odd == [media.WAVEFORM_SIZE] * 4)

    orig_arange = numpy.arange

    def win_int32_arange(*args, **kwargs):
        if "dtype" not in kwargs and len(args) < 4:
            kwargs["dtype"] = numpy.int32
        return orig_arange(*args, **kwargs)

    long_60s = numpy.linspace(-1.0, 1.0, 2_880_000, dtype=numpy.float32)[None, :]
    long_120s = numpy.linspace(1.0, -1.0, 5_760_000, dtype=numpy.float32)[None, :]
    ref_60s = media.waveform_image(long_60s)
    ref_120s = media.waveform_image(long_120s)
    numpy.arange = win_int32_arange
    try:
        win_60s = media.waveform_image(long_60s)
        win_120s = media.waveform_image(long_120s)
    finally:
        numpy.arange = orig_arange
    checks["waveform image: 60s and 120s 48 kHz audio do not overflow 32-bit default integer indices on Windows and match int64 bytes"] = (
        win_60s.size == media.WAVEFORM_SIZE and win_60s.tobytes() == ref_60s.tobytes()
        and win_120s.size == media.WAVEFORM_SIZE and win_120s.tobytes() == ref_120s.tobytes())

    tab = family_controls.tabs["txt2img"]
    values = [None] * len(family_controls.watched)
    states = {}
    for name in ("StableAudio3", "ACEStep", "MiniMaxH3", "Anima"):
        sd_models.model_data.sd_model = stub(name)
        out = family_controls.refresh(None, *values)
        states[name] = (out[tab.controls.audio].get("visible"), out[tab.width].get("visible"), out[tab.height].get("visible"), out[tab.controls.video].get("visible"))
    sd_models.model_data.sd_model = None
    checks["Audio accordion: shown for audio families with the size hidden and the Video accordion hidden, hidden for video and image families"] = states == {
        "StableAudio3": (True, False, False, False), "ACEStep": (True, False, False, False), "MiniMaxH3": (False, True, True, True), "Anima": (False, True, True, False)}
    pasted = [(field.label, field.api) for field in tab.controls.paste_fields if field.api in ("duration", "lyrics")]
    checks["Audio accordion: Duration and Lyrics paste from the infotext and map to the API fields"] = pasted == [("Duration", "duration"), ("Lyrics", "lyrics")]
    made = []
    for name, duration, lyrics in (("StableAudio3", 30.5, "la la\nla"), ("StableAudio3", 0, ""), ("Anima", 30.5, "la la")):
        p = processing.StableDiffusionProcessingTxt2Img(sd_model=None, prompt="a cat")
        sd_models.model_data.sd_model = stub(name)
        family_controls.setup(p, "None", 0, False, 40, 12.5, None, None, "None", 2.0, duration, lyrics, None, None, None)
        made.append((p.duration, p.lyrics, p.frames))
    sd_models.model_data.sd_model = None
    checks["Family script: Duration and Lyrics reach p only for audio families, 0 leaves the duration to the family"] = made == [(30.5, "la la\nla", None), (None, "", None), (None, "", None)]
    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model", "--api"]
        os.environ.pop("GRADIO_TEMP_DIR", None)
        importlib.import_module("modules.launch_utils")
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        from modules import initialize, sd_models
        sd_models.model_data.was_loaded_at_least_once = True
        initialize.initialize()
        checks = run_checks(data)
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_media():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
