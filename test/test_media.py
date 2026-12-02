import base64
import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JS_KEYS = {"prompt", "all_prompts", "negative_prompt", "all_negative_prompts", "seed", "all_seeds", "subseed", "all_subseeds", "subseed_strength", "width", "height", "sampler_name",
           "cfg_scale", "steps", "batch_size", "restore_faces", "face_restoration_model", "sd_model_name", "sd_model_hash", "sd_vae_name", "sd_vae_hash", "seed_resize_from_w",
           "seed_resize_from_h", "denoising_strength", "extra_generation_params", "index_of_first_image", "infotexts", "styles", "job_timestamp", "clip_skip",
           "is_using_inpainting_conditioning", "version"}


def synthetic(frames=25, height=48, width=64, sample_rate=44100, seconds=2):
    import math
    import torch

    g = torch.Generator().manual_seed(0)
    video = torch.randint(0, 256, (frames, height, width, 3), dtype=torch.uint8, generator=g)
    t = torch.arange(sample_rate * seconds, dtype=torch.float64) / sample_rate
    audio = (0.5 * torch.stack([torch.sin(2 * math.pi * 440 * t), torch.sin(2 * math.pi * 660 * t)])).float()
    return video, audio


def run_checks(data):
    import comfy.supported_models
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from PIL import Image
    from modules import call_queue, processing
    from modules.api import api
    from modules_forge import families, media, native_pipeline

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
    ltx = types.SimpleNamespace(sd_model=model("LTXAV"), fps=None, native_frames=[video])
    checks["video: the requested fps wins, a family without fps in its hints takes media.FPS"] = native_pipeline.media(h3, 0, text)[0].fps == 12.5 and native_pipeline.media(ltx, 0, text)[0].fps == media.FPS

    blob = os.path.join(data, "fabricated.mp4")
    with open(blob, "wb") as file:
        file.write(b"fabricated mp4 bytes")
    results = {
        "av": media.MediaResult("av", video, 24.0, audio, 44100, infotext=text, path=blob),
        "video": media.MediaResult("video", video[:9], 12.0, infotext=text, path=blob),
        "audio": media.MediaResult("audio", audio=audio, sample_rate=44100, infotext=text, path=blob),
        "none": None,
    }
    chosen = {}

    def fabricated(p):
        result = results[chosen["kind"]]
        return processing.Processed(p, [Image.fromarray(video[0].numpy())], seed=1, info=text, infotexts=[text], media=[] if result is None else [result])

    app = FastAPI()
    api.Api(app, call_queue.queue_lock)
    original, api.process_images = api.process_images, fabricated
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
            len(body["videos"]) == 1 and base64.b64decode(item.get("data", "")) == b"fabricated mp4 bytes" and item.get("mime") == "video/mp4"
            and item.get("fps") == 24.0 and item.get("frames") == 25 and item.get("sample_rate") == 44100 and body["audios"] == [])
        status, body = post("video", "img2img")
        item = body["videos"][0] if body.get("videos") else {}
        checks["API img2img: a video without sound has no sample_rate"] = status == 200 and item.get("frames") == 9 and item.get("fps") == 12.0 and item.get("sample_rate") is None and body["audios"] == []
        status, body = post("audio")
        item = body["audios"][0] if body.get("audios") else {}
        checks["API: an audio-only result in audios as flac with its sample rate, no videos"] = status == 200 and body["videos"] == [] and item.get("mime") == "audio/flac" and item.get("sample_rate") == 44100 and item.get("fps") is None and item.get("frames") is None
        status, body = post("none")
        checks["API: an image result keeps images and gives empty videos and audios"] = status == 200 and len(body["images"]) == 1 and body["videos"] == [] and body["audios"] == []
        status, body = post("av", send_images=False)
        checks["API: send_images false sends no images, videos or audios"] = status == 200 and body["images"] == [] and body["videos"] == [] and body["audios"] == []
    finally:
        api.process_images = original
    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model", "--api"]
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
