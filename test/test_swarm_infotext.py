"""Pure CPU regressions for the SwarmUI metadata reader."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.swarm_infotext import extract_swarm


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def test_swarm_refiner_graph_uses_base_conditioning_and_original_dimensions():
    metadata = {
        "sui_image_params": {
            "prompt": "draft <segment:yolo-example>local edits", "negativeprompt": "draft negative",
            "width": 832, "height": 1216, "steps": 12, "cfgscale": 4.0, "seed": 42,
            "sampler": "dpmpp_sde_gpu", "scheduler": "normal", "sigmashift": 3.5,
            "model": "base", "vae": "decoder", "qwenmodel": "encoder",
            "loras": ["styles/ink"], "loraweights": ["0.75"],
            "refinermethod": "PostApply", "refinersteps": 25, "refinercfgscale": 1.0,
            "refinerupscale": 1.5, "refinerupscalemethod": "model-2x-test.safetensors",
            "refinercontrolpercentage": 0.2, "initimagecreativity": 0.0, "segmentsteps": 17,
        },
        "sui_models": [
            {"name": "base.safetensors", "param": "model"},
            {"name": "decoder.safetensors", "param": "vae"},
            {"name": "encoder.safetensors", "param": "qwenmodel"},
        ],
    }
    graph = {
        "306": node("SwarmTextEncodeAdvanced", prompt="local edits", clip=["305", 1]),
        "305": node("LoraLoader", lora_name="local", strength_model=1, strength_clip=1),
        "307": node("SwarmKSampler", positive=["306", 0], noise_seed=44, steps=25, start_at_step=17),
        "2": node("SwarmTextEncodeAdvanced", prompt="river", clip=["100", 1], width=1280, height=1792),
        "3": node("CLIPTextEncode", text="haze", clip=["100", 1]),
        "100": node("LoraLoader", lora_name=r"styles\ink.safetensors", strength_model=0.75, strength_clip=0.5),
        "24": node("SwarmTextEncodeAdvanced", prompt="river", clip=["100", 1]),
        "26": node("SwarmKSampler", positive=["24", 0], negative=["3", 0], noise_seed=43, steps=25, start_at_step=20, end_at_step=10000),
        "20": node("ImageScale", width=1248, height=1824),
    }
    # Without the refiner graph only the requested step count is known.
    assert extract_swarm(metadata)["Hires steps"] == 25
    assert extract_swarm(metadata, {"307": graph["307"]})["Hires steps"] == 25
    # The refiner actually executed steps 20..24. Hires uses 5 / 0.2 = 25.
    assert extract_swarm(metadata, graph) == {
        "Prompt": "river", "Negative prompt": "haze", "Steps": 12, "CFG scale": 4.0, "Seed": 42,
        "Sampler": "dpmpp_sde_gpu", "Schedule type": "normal", "Shift": 3.5,
        "Size-1": 832, "Size-2": 1216, "Model": "base.safetensors",
        "VAE": "decoder.safetensors", "Text encoder": "encoder.safetensors",
        "loras": [("styles/ink.safetensors", 0.75, 0.5)],
        "Hires upscale": 1.5, "Hires steps": 5, "Hires CFG Scale": 1.0,
        "Hires upscaler": "2x-test.safetensors", "Denoising strength": 0.2,
    }


def test_metadata_only_retains_lora_order_and_ignores_non_upscaling_passes():
    metadata = {
        "sui_image_params": {
            "prompt": "sea\n<segment:mask>detail", "negativeprompt": "rain <region:0,0,1,1>cloud",
            "seed": 0, "clipskip": 2, "loras": ["a", "b"], "loraweights": ["0", "-0.5"],
            "loratencweights": ["0.8", ""], "initimagecreativity": 0.45,
            "refinerupscale": 1, "refinersteps": 10, "refinercontrolpercentage": 0.4,
        },
        "sui_models": [{"name": "b.safetensors", "param": "lora"}],
    }
    assert extract_swarm(metadata) == {
        "Prompt": "sea", "Negative prompt": "rain", "Seed": 0, "Clip skip": 2,
        "loras": [("a", 0, 0.8), ("b.safetensors", -0.5, -0.5)],
    }


def test_distinct_refiner_fields_and_unknown_graph():
    params = {
        "prompt": "field", "refinerupscale": 2, "refinerprompt": "flowers",
        "refinernegativeprompt": "path", "refinermodel": "extra",
        "refinersampler": "euler", "refinerscheduler": "simple",
    }
    graph = {"2": node("OtherEncoder", text="unrelated"), "306": node("CLIPTextEncode", text="local")}
    assert extract_swarm({"sui_image_params": params}, graph) == {
        "Prompt": "field", "Hires prompt": "flowers", "Hires negative prompt": "path",
        "Hires upscale": 2, "Hires sampler": "euler", "Hires schedule type": "simple",
        "Hires checkpoint": "extra",
    }


def test_invalid_or_cyclic_graph_does_not_duplicate_loras():
    graph = {
        "2": node("CLIPTextEncode", text="clouds", clip=["b", 1]),
        "3": node("CLIPTextEncode", text=["unresolved", 0]),
        "a": node("LoraLoader", lora_name="a", strength_model=1, strength_clip=0, clip=["b", 1]),
        "b": node("LoraLoader", lora_name="b", strength_model=0, strength_clip=1, clip=["a", 1]),
    }
    for invalid in (None, {}, {"sui_image_params": []}, {"prompt": "other"}):
        assert extract_swarm(invalid, graph) == {}
    metadata = {"sui_image_params": {"negativeprompt": "snow", "refinerupscale": {}, "loras": [None]}}
    assert extract_swarm(metadata, graph) == {
        "Prompt": "clouds", "Negative prompt": "snow", "loras": [("a", 1, 0), ("b", 0, 1)],
    }


if __name__ == "__main__":
    test_swarm_refiner_graph_uses_base_conditioning_and_original_dimensions()
    test_metadata_only_retains_lora_order_and_ignores_non_upscaling_passes()
    test_distinct_refiner_fields_and_unknown_graph()
    test_invalid_or_cyclic_graph_does_not_duplicate_loras()
    print("OK")
