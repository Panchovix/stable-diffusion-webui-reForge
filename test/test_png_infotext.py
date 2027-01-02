"""Offline regression tests for PNG Info, Send and the PNG metadata API."""

import base64
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, PngImagePlugin


ROOT = Path(__file__).resolve().parents[1]


def png(**metadata):
    chunks = PngImagePlugin.PngInfo()
    for key, value in metadata.items():
        chunks.add_itxt(key, value if isinstance(value, str) else json.dumps(value))
    buffer = io.BytesIO()
    Image.new("RGB", (384, 512)).save(buffer, "PNG", pnginfo=chunks)
    return buffer.getvalue()


def run_checks():
    from modules import extras, images, infotext_utils as it, sd_models, sd_samplers, sd_schedulers, sd_text_encoder, sd_vae, shared
    from modules.api import api

    def read(data):
        with Image.open(io.BytesIO(data)) as img:
            _, info, html = extras.run_pnginfo(img)
        reply = api.Api.pnginfoapi(None, SimpleNamespace(image=base64.b64encode(data).decode()))
        assert reply.info == info
        return reply.parameters, reply.items, html

    raw = {"sui_image_params": {
        "prompt": "island, light <segment:face>closeup", "negativeprompt": "haze",
        "seed": 0, "steps": 12, "width": 256, "height": 320, "sigmashift": 3.5,
        "sampler": "dpmpp_sde_gpu", "scheduler": "normal", "cfgscale": 4,
        "model": "island", "vae": "v.safetensors", "textencoder": "language",
        "refinerupscale": 1.5, "refinercontrolpercentage": 0.2, "refinercfgscale": 1,
        "refinersteps": 5, "refinerupscalemethod": "model-sharp.pth",
        "loras": [r"subfolder\test.v2.safetensors"], "loraweights": [0.8], "loratencweights": [0.5],
    }}
    checkpoint = SimpleNamespace(filename="nested/island.safetensors", title="island.safetensors [Anima]")
    te = SimpleNamespace(te_info=SimpleNamespace(filename="language.safetensors", filenames=None), label="TE: language")
    with (
        patch.object(sd_models, "checkpoints_list", {checkpoint.title: checkpoint}),
        patch.object(sd_vae, "vae_dict", {"v.safetensors": "dir/v.safetensors"}),
        patch.object(sd_text_encoder, "text_encoder_options", [te]),
        patch.object(shared, "sd_upscalers", [SimpleNamespace(name="sharp")]),
        patch.dict(shared.opts.data, disable_weights_auto_swap=False, disable_modules_auto_swap=False),
    ):
        params, items, html = read(png(parameters=raw))
        assert params["PNG source"] == "SwarmUI" and json.loads(items["Original parameters"]) == raw
        assert "<details" in html and "&lt;segment:face&gt;" in html and "<segment:face>" not in html
        assert params["Prompt"] == "island, light <lora:test.v2:0.5:0.8>" and params["Negative prompt"] == "haze"
        assert (params["Steps"], params["Seed"], params["Size-1"], params["Size-2"]) == ("12", "0", "256", "320")
        assert (params["Sampler"], params["Schedule type"], params["Shift"]) == ("DPM++ SDE GPU", "Normal", "3.5")
        assert params["Hires upscaler"] == "sharp" and params["Hires steps"] == "5" and params["Hires upscale"] == "1.5"
        assert float(params["Hires CFG Scale"]) == 1 and params["Denoising strength"] == "0.2"
        settings = {k: v for _, k, v in it.get_override_settings(params)}
        assert settings["sd_model_checkpoint"] == checkpoint.title
        assert it.create_override_settings_dict([f"Model hash: {checkpoint.title}"]) == {"sd_model_checkpoint": checkpoint.title}
        assert settings["sd_text_encoder"] == te.label and settings["sd_vae"] == "v.safetensors"
        refiner = {"sui_image_params": {**raw["sui_image_params"], "refinermodel": "island"}}
        assert read(png(parameters=refiner))[0]["Hires checkpoint"] == checkpoint.title
        with patch.dict(shared.opts.data, disable_weights_auto_swap=True, disable_modules_auto_swap=True):
            assert read(png(parameters=refiner))[0]["Hires checkpoint"] == "Use same checkpoint"
            assert not {k for _, k, _ in it.get_override_settings(params)} & {"sd_model_checkpoint", "sd_text_encoder", "sd_vae"}
        with patch.dict(shared.opts.data, infotext_skip_pasting=["Seed", "Model", "Sampler", "Schedule type"]):
            filtered = read(png(parameters=raw))[0]
            assert "Seed" not in filtered and "Model hash" not in filtered
            assert sd_samplers.get_sampler_from_infotext(filtered) is None
            assert sd_samplers.get_scheduler_from_infotext(filtered) is None

    params, items, _ = read(png(parameters=raw))
    assert "Model hash" not in params and "Text encoder" not in params and "VAE" not in params
    assert params["Hires upscaler"] == "Latent" and "sharp.pth" in items["Import notes"]

    def node(kind, **inputs):
        return {"class_type": kind, "inputs": inputs}

    graph = {
        "1": node("CLIPTextEncode", text="ü, cat\nin sunlight"),
        "2": node("CLIPTextEncode", text="watermark"),
        "3": node("KSampler", positive=["1", 0], negative=["2", 0], model=["4", 0], seed=1032409713767689,
                  cfg=4, steps=20, sampler_name="sa_solver_pece", scheduler="beta57"),
        "4": node("ModelSamplingAuraFlow", model=["5", 0], shift=5),
        "5": node("SkipLayerGuidanceDiTSimple", double_layers="", single_layers="22", start_percent=0, end_percent=0.5),
    }
    # Comfy node names remain independent of the extension that registers a scheduler.
    with patch.object(sd_schedulers, "schedulers", [s for s in sd_schedulers.schedulers if s.name != "beta57"]):
        params, items, _ = read(png(prompt=graph))
        assert params["Sampler"] == "SA-Solver-Pece" and params["Prompt"] == "ü, cat\nin sunlight"
        assert params["Negative prompt"] == "watermark" and params["Seed"] == "1032409713767689"
        assert sd_samplers.get_scheduler_from_infotext(params) is None and "beta57" in items["Import notes"]
        assert (params["Size-1"], params["Size-2"]) == ("384", "512")
        assert float(params["Shift"]) == 5 and params["slg_double_layers"] == "" and params["slg_single_layers"] == "22"
        assert params["slg_enabled"] == "True" and params["slg_mode"] == "Simple (Uncond only)"
        registered = sd_schedulers.Scheduler("beta57", "Beta 57", None)
        with patch.object(sd_schedulers, "schedulers", [*sd_schedulers.schedulers, registered]):
            data = png(prompt=graph, parameters="stale\nSteps: 20, Size: 192x256, engine: ComfyUI")
            assert sd_samplers.get_scheduler_from_infotext(read(data)[0]) == "Beta 57"

    incomplete = {"1": node("KSampler", steps=21, sampler_name="dpmpp_2m_sde_heun")}
    text = "river\nNegative prompt: clouds\nSteps: 20, Seed: 98, Size: 192x256, engine: ComfyUI"
    mixed = read(png(parameters=text, prompt=incomplete))[0]
    assert mixed["Steps"] == "21" and mixed["Seed"] == "98" and mixed["Prompt"] == "river"
    assert mixed["Sampler"] == "DPM++ 2M SDE Heun"

    minimal = read(png(parameters={"sui_image_params": {"prompt": "a landscape"}}))[0]
    assert minimal["Prompt"] == "a landscape" and minimal["Negative prompt"] == ""
    assert minimal["Size-1"] == "384" and minimal["Size-2"] == "512"
    assert sd_samplers.get_hr_sampler_and_scheduler(minimal) == ("Use same sampler", "Use same scheduler")
    names = {i: SimpleNamespace(filename=f"{i}/island.safetensors", title=str(i)) for i in (1, 2)}
    with patch.object(sd_models, "checkpoints_list", names):
        assert "Model hash" not in read(png(parameters=raw))[0]
    duplicate = {"sui_image_params": {"prompt": "river <lora:Ink:0.2>", "loras": ["ink", "water", "bad:tag"],
                                       "loraweights": [1, "nan", 1], "steps": True, "cfgscale": "inf"}}
    clean = read(png(parameters=duplicate))[0]
    assert clean["Prompt"] == "river <lora:Ink:0.2>" and "CFG scale" not in clean and "Steps" not in clean
    legacy = "island\nNegative prompt: fog\nSteps: 22, Seed: 51, Size: 384x512"
    for meta in (dict(parameters=legacy, prompt=graph), dict(parameters=legacy, workflow="{bad"), dict(parameters=legacy)):
        with Image.open(io.BytesIO(png(**meta))) as img:
            assert images.read_info_from_image(img)[0] == legacy
    assert read(png(prompt={"1": node("Dummy")}, workflow="{bad"))[0].get("Prompt", "") == ""

    # NovelAI standard PNG chunks, stealth PNG/WebP, and hybrid parameters+NovelAI metadata.
    from modules import stealth_infotext

    nai_comment = {
        "prompt": "bedroom, 3::dark, dark room::, artist:kagto (alterna)",
        "uc": "lowres, 1.2::bad hands::",
        "steps": 28, "width": 1216, "height": 832, "scale": 5.0, "seed": 3075157236,
        "sampler": "k_euler_ancestral", "noise_schedule": "karras",
        "v4_prompt": {
            "caption": {
                "base_caption": "bedroom, 3::dark, dark room::, artist:kagto (alterna)",
                "char_captions": [{"char_caption": "girl, rover (game), -1::slippers::", "centers": [{"x": 0.5, "y": 0.5}]}],
            },
            "use_coords": False,
        },
        "v4_negative_prompt": {
            "caption": {"base_caption": "lowres, 1.2::bad hands::", "char_captions": [{"char_caption": "pov", "centers": [{"x": 0.5, "y": 0.5}]}]},
            "use_coords": False,
        },
    }
    nai_meta = {
        "Description": nai_comment["prompt"],
        "Software": "NovelAI",
        "Source": "NovelAI Diffusion V5 0ADF9AB7",
        "Comment": json.dumps(nai_comment),
    }

    def check_nai(params, items, html):
        assert params["PNG source"] == "NovelAI"
        assert params["Prompt"] == "bedroom, (dark, dark room:3), artist:kagto \\(alterna\\)\ngirl, rover \\(game\\), (slippers:-1)"
        assert params["Negative prompt"] == "lowres, (bad hands:1.2)\npov"
        assert (params["Steps"], params["Seed"], params["CFG scale"]) == ("28", "3075157236", "5.0")
        assert (params["Size-1"], params["Size-2"]) == ("1216", "832")
        assert sd_samplers.get_sampler_from_infotext(params) == "Euler a"
        assert sd_samplers.get_scheduler_from_infotext(params) == "Karras"
        assert items["Software"] == "NovelAI" and items["Comment"] == nai_meta["Comment"]
        assert "<details" in html and "<summary>Comment</summary>" in html

    check_nai(*read(png(**nai_meta)))

    def stealth_image(payload_text):
        im = Image.new("RGBA", (256, 256), (40, 80, 120, 255))
        stealth_infotext.add_data(SimpleNamespace(image=im, pnginfo={"parameters": payload_text}), "Alpha", True)
        return im

    for ext in ("PNG", "WEBP"):
        stealth_img = stealth_image(json.dumps(nai_meta))
        buf = io.BytesIO()
        save_kwargs = {"lossless": True} if ext == "WEBP" else {}
        stealth_img.save(buf, format=ext, **save_kwargs)
        check_nai(*read(buf.getvalue()))

    # Hybrid A1111 + NovelAI metadata (both standard chunks and stealth-only) keeps the A1111 parameters intact.
    hybrid_params = "river\nNegative prompt: fog\nSteps: 22, Sampler: Euler a, CFG scale: 6, Seed: 51, Size: 832x1216, NAI enable: True"
    with Image.open(io.BytesIO(png(parameters=hybrid_params, **nai_meta))) as img:
        gi, it_items = images.read_info_from_image(img)
        assert gi == hybrid_params and it_items["Software"] == "NovelAI"
    hybrid_stealth_img = stealth_image(json.dumps({"parameters": hybrid_params, **nai_meta}))
    buf = io.BytesIO()
    hybrid_stealth_img.save(buf, format="PNG")
    with Image.open(io.BytesIO(buf.getvalue())) as img:
        gi, it_items = images.read_info_from_image(img)
        assert gi == hybrid_params and it_items["Software"] == "NovelAI" and it_items["parameters"] == hybrid_params

    print("PASS native and foreign PNG metadata, API, dynamic schedulers, overrides and missing assets")


def test_png_infotext():
    subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, check=True)


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [str(ROOT / "launch.py"), "--always-cpu", "--data-dir", data, "--skip-prepare-environment", "--no-download-sd-model"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        import modules.processing
        run_checks()
    print("OK")
