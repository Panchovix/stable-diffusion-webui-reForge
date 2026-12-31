"""ComfyUI metadata import is pure Python and does not require a running WebUI."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.comfy_infotext import extract_comfy


def api(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def graph():
    return {
        "model": api("CheckpointLoaderSimple", ckpt_name="folder/example.safetensors"),
        "clip": api("CLIPSetLastLayer", clip=["model", 1], stop_at_clip_layer=-2),
        "text": api("CLIPTextEncode", clip=["clip", 0], text="a river"),
        "empty": api("EmptyLatentImage", width=512, height=768),
        "base": api("KSampler", positive=["text", 0], model=["model", 0], latent_image=["empty", 0],
                    steps=18, cfg=6, seed=0, sampler_name="euler", scheduler="normal", denoise=1),
        "decode": api("VAEDecode", samples=["base", 0], vae=["model", 2]),
        "out": api("SaveImage", images=["decode", 0]),
    }


def workflow():
    nodes, links = [], []

    def add(key, kind, *values, **connections):
        inputs = []
        for name, (origin, slot) in connections.items():
            links.append([len(links), origin, slot, key, len(inputs), "*"])
            inputs.append({"name": name, "link": len(links) - 1, "type": name.upper()})
        node = {"id": key, "type": kind, "widgets_values": list(values), "inputs": inputs}
        nodes.append(node)
        return node

    add(1, "UNETLoader", "base.net")
    add(2, "ModelSamplingAuraFlow", 4.5, model=(1, 0))
    add(3, "SkipLayerGuidanceDiTSimple", "", "6, 8", 0.1, 0.8, model=(2, 0))
    add(4, "CLIPLoader", "text.net")
    add(5, "LoraLoader", "unused.net", 1, 1, clip=(4, 0), model=(3, 0)).update(
        mode=4, outputs=[{"type": "MODEL"}, {"type": "CLIP"}])
    add(6, "PrimitiveStringMultiline", "pine trees\nat dawn")
    add(7, "CLIPTextEncode", "old text", text=(6, 0), clip=(5, 1))
    add(8, "CLIPTextEncode", "snow", clip=(5, 1))
    add(9, "Seed (rgthree)", 42)
    add(10, "ResolutionSelector")
    add(11, "EmptyFlux2LatentImage", 768, 512, width=(10, 0), height=(10, 1))
    add(12, "KSampler", 5, "randomize", 24, 3, "heun", "simple", 1,
        model=(5, 0), positive=(7, 0), negative=(8, 0), seed=(9, 0), latent_image=(11, 0))
    add(13, "VAELoader", "decoder.net")
    add(14, "Reroute", **{"": (13, 0)})
    add(15, "VAEDecode", samples=(12, 0), vae=(14, 0))
    add(16, "Save Image (LoraManager)", images=(15, 0))
    add(17, "SaveImage", images=(20, 0)).update(mode=2)
    return {"nodes": nodes, "links": links}


class TestComfyInfotext(unittest.TestCase):
    def test_connected_widgets_bypass_and_disabled_output(self):
        self.assertEqual(extract_comfy(None, workflow()), {
            "Prompt": "pine trees\nat dawn", "Negative prompt": "snow",
            "Model": "base.net", "VAE": "decoder.net", "Text encoder": "text.net",
            "Shift": 4.5, "Steps": 24, "CFG scale": 3, "Seed": 42,
            "Sampler": "heun", "Schedule type": "simple",
            "slg_enabled": True, "slg_mode": "Simple (Uncond only)",
            "slg_double_layers": "", "slg_single_layers": "6, 8",
            "slg_start_percent": 0.1, "slg_end_percent": 0.8,
        })

    def test_active_and_bypassed_lora_stack(self):
        editor = workflow()
        stack = next(n for n in editor["nodes"] if n["id"] == 5)
        stack.update(type="Lora Loader Stack (rgthree)", widgets_values=["ink", 0.4, "None", 1, "flowers", 0, "sky", 0.6])
        self.assertNotIn("loras", extract_comfy(None, editor))
        stack["mode"] = 0
        self.assertEqual(extract_comfy(None, editor)["loras"], [("ink", 0.4, 0.4), ("sky", 0.6, 0.6)])

    def test_matching_sdxl_prompts(self):
        prompt = graph()
        prompt["text"] = api("CLIPTextEncodeSDXL", text_l="valley", text_g="valley")
        self.assertEqual(extract_comfy(prompt, None)["Prompt"], "valley")
        prompt["text"]["inputs"]["text_g"] = "waterfall"
        self.assertNotIn("Prompt", extract_comfy(prompt, None))

    def test_named_widgets_and_broken_link(self):
        editor = workflow()
        sampler = next(n for n in editor["nodes"] if n["type"] == "KSampler")
        sampler["widgets_values_named"] = {"steps": 9, "seed": 8}
        next(i for i in sampler["inputs"] if i["name"] == "seed")["link"] = 999
        fields = extract_comfy(None, editor)
        self.assertEqual(fields["Steps"], 9)
        self.assertNotIn("Seed", fields)

    def test_api_wins_and_follows_save_instead_of_preview(self):
        prompt = graph()
        prompt["other"] = api("KSampler", seed=123)
        prompt["preview_decoder"] = api("VAEDecode", samples=["other", 0])
        prompt["preview"] = api("PreviewImage", images=["preview_decoder", 0])
        self.assertEqual(extract_comfy(prompt, workflow()), {
            "Prompt": "a river", "Model": "folder/example.safetensors", "Clip skip": 2,
            "Size-1": 512, "Size-2": 768, "Steps": 18, "CFG scale": 6, "Seed": 0,
            "Sampler": "euler", "Schedule type": "normal",
        })
        prompt["preview"]["class_type"] = "SaveImage"
        self.assertEqual(extract_comfy(prompt, workflow()), {})

    def test_advanced_seed_and_lora_order(self):
        prompt = graph()
        prompt["first"] = api("LoraLoader", model=["model", 0], clip=["model", 1], lora_name="a", strength_model=1, strength_clip=0.6)
        prompt["second"] = api("LoraLoaderModelOnly", model=["first", 0], lora_name="b", strength_model=0.7)
        prompt["clip"]["inputs"]["clip"] = ["first", 1]
        prompt["base"] = api("KSamplerAdvanced", model=["second", 0], positive=["text", 0], steps=12, noise_seed=31)
        fields = extract_comfy(prompt, None)
        self.assertEqual(fields["Seed"], 31)
        self.assertEqual(fields["loras"], [("a", 1, 0.6), ("b", 0.7, 0)])

    def test_hires_steps_and_distinct_prompt(self):
        prompt = graph()
        prompt["up"] = api("LatentUpscaleBy", samples=["base", 0], scale_by=2, upscale_method="bicubic")
        prompt["more"] = api("CLIPTextEncode", text="mist")
        prompt["hi"] = api("KSampler", model=["model", 0], positive=["more", 0], latent_image=["up", 0],
                           steps=8, denoise=0.4, cfg=3, sampler_name="heun", scheduler="karras")
        prompt["decode"]["inputs"]["samples"] = ["hi", 0]
        fields = extract_comfy(prompt, None)
        self.assertEqual(fields["Steps"], 18)
        self.assertEqual(fields["Hires steps"], 8)
        self.assertEqual(fields["Hires prompt"], "mist")
        self.assertEqual(fields["Hires CFG Scale"], 3)
        self.assertEqual(fields["Hires upscale"], 2)
        self.assertEqual(fields["Hires upscaler"], "Latent (bicubic)")
        self.assertEqual(fields["Denoising strength"], 0.4)
        prompt["hi"] = api("KSamplerAdvanced", model=["model", 0], latent_image=["up", 0], positive=["text", 0],
                           steps=20, start_at_step=15, end_at_step=1000, add_noise="enable")
        fields = extract_comfy(prompt, None)
        self.assertEqual(fields["Hires steps"], 5)
        self.assertEqual(fields["Denoising strength"], 0.25)
        self.assertNotIn("Hires prompt", fields)

    def test_extra_sampler_is_not_imported_as_a_base_pass(self):
        prompt = graph()
        prompt["third"] = api("KSampler", latent_image=["base", 0], seed=543)
        prompt["decode"]["inputs"]["samples"] = ["third", 0]
        self.assertEqual(extract_comfy(prompt, None), {})

    def test_malformed_unknown_and_cyclic_graphs(self):
        prompt = graph()
        prompt["model"] = api("Reroute", **{"": ["model", 0]})
        for inputs in ((prompt, None), (None, {"nodes": [None]}), (None, None),
                       ({"1": api("Unknown")}, {}), ({"1": api("KSampler", model=["1", 0])}, None)):
            with self.subTest(inputs=inputs):
                self.assertEqual(extract_comfy(*inputs), {})


if __name__ == "__main__":
    unittest.main()
