import importlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks():
    import numpy as np
    import torch
    from PIL import Image
    import comfy.sd
    import comfy.supported_models
    from modules_forge import families, family_hints, family_ui, model_index, native_pipeline, recipe_ui
    from modules_forge.comfy_recipes import ideogram4

    by_name = {cls.__name__: cls for cls in comfy.supported_models.models}
    f_46 = families.describe(by_name["Ideogram46"])
    f_d3d = families.describe(by_name["Direct3DV3"])

    checks = {}
    checks["Ideogram46 descriptor has expected properties, defaults, and recipes"] = (
        not f_46.rejected
        and f_46.kind == "image"
        and f_46.label == "Ideogram 4.6"
        and f_46.clip_type == "IDEOGRAM4"
        and f_46.te_expected == "ideogram4.te_qwen3vl"
        and f_46.text_route == "literal"
        and f_46.size_multiple == 32
        and f_46.defaults["steps"] == 12
        and f_46.defaults["cfg"] == 1.0
        and f_46.defaults["sampler"] == "euler"
        and f_46.defaults["scheduler"] == "simple"
        and f_46.recipes == ("ideogram4_scheduler", "reference_latent", "ideogram46_snapback", "ideogram46_magic_prompt")
        and family_ui.takes_references(f_46) is True
        and family_ui.has_enhancer(f_46) is True
    )
    checks["Direct3DV3 descriptor is cleanly rejected as kind other"] = (
        f_d3d.kind == "other"
        and bool(f_d3d.rejected)
    )

    real_models = [
        "/run/media/pancho/10TB_HDD/reforge_modelos/diffusion_models/ideogram_4.6_bf16.safetensors",
        "/run/media/pancho/10TB_HDD/reforge_modelos/diffusion_models/ideogram_4.6_int8_convrot.safetensors",
    ]
    if all(os.path.isfile(path) for path in real_models):
        detected = []
        for path in real_models:
            with open(path, "rb", buffering=0) as f:
                sz = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(sz))
            entry = model_index.detect(path, hdr, 8 + sz)
            detected.append(entry.get("cls"))
        checks["model_index.detect recognizes both bf16 and int8_convrot Ideogram 4.6 weights"] = detected == ["Ideogram46", "Ideogram46"]
    else:
        checks["model_index.detect recognizes synthetic Ideogram46 ref_latent_proj weights"] = (
            model_index.detect(
                "/tmp/ideogram_4.6_test.safetensors",
                {
                    "__metadata__": {},
                    "ref_latent_proj.weight": {"dtype": "BF16", "shape": [4608, 512], "data_offsets": [0, 8]},
                    "ref_latent_proj.bias": {"dtype": "BF16", "shape": [4608], "data_offsets": [8, 16]},
                    "img_in.weight": {"dtype": "BF16", "shape": [4608, 512], "data_offsets": [16, 24]},
                    "img_in.bias": {"dtype": "BF16", "shape": [4608], "data_offsets": [24, 32]},
                    "time_text_embed.timestep_embedder.linear_1.weight": {"dtype": "BF16", "shape": [512, 256], "data_offsets": [32, 40]},
                    "cap_embedder.0.weight": {"dtype": "BF16", "shape": [4608], "data_offsets": [40, 48]},
                    "cap_embedder.1.weight": {"dtype": "BF16", "shape": [4608, 53248], "data_offsets": [48, 56]},
                    "layers.0.attention.qkv.weight": {"dtype": "BF16", "shape": [13824, 4608], "data_offsets": [56, 64]},
                    "layers.47.attention.qkv.weight": {"dtype": "BF16", "shape": [13824, 4608], "data_offsets": [64, 72]},
                },
                72,
            ).get("cls") == "Ideogram46"
        )

    # Scheduler math and native_pipeline integration
    sigmas = ideogram4.ideogram4_scheduler(12, 1024, 1024, 1.25, 2.25, 0.25)
    checks["ideogram4_scheduler returns descending sigmas len steps+1 ending in 0.0"] = (
        tuple(sigmas.shape) == (13,)
        and float(sigmas[0]) > float(sigmas[-2]) > 0.0
        and float(sigmas[-1]) == 0.0
        and bool(torch.all(sigmas[:-1] >= sigmas[1:]))
    )

    dummy_ms = by_name["Ideogram46"]({}).get_model({}).model_sampling
    dummy_unet = types.SimpleNamespace(get_model_object=lambda k: dummy_ms if k == "model_sampling" else None)
    latent = torch.zeros([1, 128, 64, 64])
    p_sched = types.SimpleNamespace(width=1024, height=1024, extra_generation_params={}, recipes=None)
    s_default = native_pipeline.sample_sigmas(p_sched, f_46, dummy_unet, latent, 12, "euler", "simple", denoise=1.0)
    sigmas_6 = ideogram4.ideogram4_scheduler(6, 1024, 1024, 1.25, 2.25, 0.25)
    p_denoise = types.SimpleNamespace(width=1024, height=1024, extra_generation_params={}, recipes=None)
    s_denoise = native_pipeline.sample_sigmas(p_denoise, f_46, dummy_unet, latent, 6, "euler", "simple", denoise=0.5)
    p_denoise_fix = types.SimpleNamespace(width=1024, height=1024, extra_generation_params={}, recipes=None, override_settings={"img2img_fix_steps": True})
    s_denoise_fix = native_pipeline.sample_sigmas(p_denoise_fix, f_46, dummy_unet, latent, 6, "euler", "simple", denoise=0.5)
    s_denoise_hr = native_pipeline.sample_sigmas(p_denoise, f_46, dummy_unet, latent, 6, "euler", "simple", denoise=0.5, hires=True)
    p_off = types.SimpleNamespace(width=1024, height=1024, extra_generation_params={}, recipes={"ideogram4_scheduler": None})
    s_off = native_pipeline.sample_sigmas(p_off, f_46, dummy_unet, latent, 12, "euler", "simple", denoise=1.0)
    checks["native_pipeline.sample_sigmas uses ideogram4_scheduler by default, respects img2img_fix_steps on denoise < 1.0, and allows opt-out"] = (
        torch.equal(s_default, sigmas)
        and p_sched.extra_generation_params.get("Scheduler recipe") == "ideogram4_scheduler"
        and tuple(s_denoise.shape) == (5,)
        and torch.equal(s_denoise, sigmas_6[2:])
        and tuple(s_denoise_fix.shape) == (7,)
        and torch.equal(s_denoise_fix, sigmas[-7:])
        and torch.equal(s_denoise_hr, sigmas[-7:])
        and not torch.equal(s_off, sigmas)
        and "Scheduler recipe" not in p_off.extra_generation_params
    )

    # Snapback math and post_decode integration
    ref = torch.full((1, 64, 64, 3), 0.25, dtype=torch.float32)
    edited = ref.clone()
    edited[:, 20:44, 20:44, :] = 0.90  # large central edit > change_threshold=15/255
    edited[:, 0:4, 0:4, :] = 0.26      # minor drift outside edited center (< threshold)
    snapped = ideogram4.ideogram46_snapback(edited, ref, 15.0, 2.0, 8.0, False)
    mask = torch.zeros((1, 64, 64), dtype=torch.float32)
    mask[:, 0:4, 0:4] = 1.0            # mask preserves edited pixels even when diff is tiny
    snapped_masked = ideogram4.ideogram46_snapback(edited, ref, 15.0, 2.0, 8.0, False, mask=mask)
    small_grid = edited[:, :64, :64, :]
    ref_non32 = torch.full((1, 66, 66, 3), 0.25, dtype=torch.float32)
    resized_back = ideogram4.ideogram46_snapback(small_grid, ref_non32, 15.0, 2.0, 8.0, False)
    mismatched_img = torch.zeros((1, 96, 64, 3), dtype=torch.float32)
    pass_through = ideogram4.ideogram46_snapback(mismatched_img, ref_non32, 15.0, 2.0, 8.0, False)

    p_no_ref = types.SimpleNamespace(extra_generation_params={}, recipes=None, _reference_pixels=None, reference_images=None, image_mask=None)
    t2i_pixels = native_pipeline.post_decode(p_no_ref, f_46, edited.clone())
    p_with_ref = types.SimpleNamespace(extra_generation_params={}, recipes={"ideogram46_snapback": {"blur": 2.0, "feather": 8.0, "shade_match": False}}, _reference_pixels=[ref], reference_images=["ref.png"], image_mask=None)
    edit_pixels = native_pipeline.post_decode(p_with_ref, f_46, edited.clone())
    checks["ideogram46_snapback restores drift, honors mask & 32px grid resize, skips without refs, runs via post_decode"] = (
        float((snapped[:, 0:4, 0:4, :] - ref[:, 0:4, 0:4, :]).abs().max()) < 1e-5
        and float((snapped[:, 28:36, 28:36, :] - edited[:, 28:36, 28:36, :]).abs().max()) < 1e-5
        and float((snapped_masked[:, 0:4, 0:4, :] - edited[:, 0:4, 0:4, :]).abs().max()) < 1e-5
        and tuple(resized_back.shape) == (1, 66, 66, 3)
        and torch.equal(pass_through, mismatched_img)
        and torch.equal(t2i_pixels, edited)
        and "Post-decode recipe" not in p_no_ref.extra_generation_params
        and float((edit_pixels[:, 0:4, 0:4, :] - ref[:, 0:4, 0:4, :]).abs().max()) < 1e-5
        and p_with_ref.extra_generation_params.get("Post-decode recipe") == "ideogram46_snapback"
    )

    # MagicPrompt T2I and Edit + LoRA cloning isolation
    class MockMagicClip:
        def __init__(self, patches=None):
            self.calls = []
            self.patches = patches or []
            self.cond_stage_model = types.SimpleNamespace(state_dict=lambda: {"qwen3vl_8b.transformer.model.layers.0.weight": torch.zeros(1)})

        def clone(self):
            return MockMagicClip(list(self.patches))

        def add_patches(self, patches, strength=1.0):
            self.patches.append((patches, strength))
            return list(patches)

        def tokenize(self, text, images=(), system_prompt="", min_length=1):
            self.calls.append(("tokenize", text, len(images), system_prompt))
            return {"text": text, "system_prompt": system_prompt, "images": len(images)}

        def generate(self, tokens, **kwargs):
            self.calls.append(("generate", kwargs))
            sys_p = tokens["system_prompt"]
            if sys_p == ideogram4.MAGIC_PROMPT_T2I_BRIEF:
                return "Here is the brief {draft}:\n```json\n" + json.dumps({"aspect_ratio": "1:1", "prompt": "medium: photograph\nscene: studio cat"}) + "\n```"
            if sys_p == ideogram4.MAGIC_PROMPT_T2I_CAPTION:
                return "```json\n" + json.dumps({
                    "aspect_ratio": "1:1",
                    "high_level_description": "studio portrait of a cat",
                    "compositional_deconstruction": {"background": "studio", "elements": [{"type": "obj", "bbox": [0, 0, 1, 1], "desc": "cat"}]},
                }) + "\n```\ntrailing note"
            return json.dumps({
                "target_canvas": "1:1",
                "instruction_caption": {
                    "high_level_instruction": "make the cat wear sunglasses",
                    "content_change_instructions": [{"type": "obj", "desc": "add dark sunglasses", "extra": "drop"}],
                    "content_that_stay_the_same": [],
                    "style_change_instructions": [],
                    "style_that_stay_the_same": [],
                },
            })

        def decode(self, out):
            return out

    base_clip = MockMagicClip()
    t2i_json = json.loads(ideogram4.ideogram46_magic_prompt(base_clip, "a cat", seed=42, width=1024, height=1024))
    ref_img = Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8))
    edit_json = json.loads(ideogram4.ideogram46_magic_prompt(base_clip, "add sunglasses", seed=7, images={"image1": torch.zeros((1, 64, 64, 3))}))

    family_ui.enhanced.clear()
    orig_clip = MockMagicClip()
    sd_model_iso = types.SimpleNamespace(family=f_46, forge_objects=types.SimpleNamespace(clip=orig_clip))
    def fake_load_lora(m, c, lora_sd, sm, sc):
        c2 = c.clone()
        c2.add_patches(lora_sd, sc)
        return None, c2

    family_ui.enhanced.clear()
    with mock.patch("modules_forge.family_ui._resolve_prompt_lora", return_value="/tmp/fake_magic.safetensors"), \
         mock.patch("modules_forge.lora_hooks.load_lora_state_dict_cached", return_value={"k": 1}), \
         mock.patch("comfy.sd.load_lora_for_models", side_effect=fake_load_lora):
        out_enh = family_ui.enhance_prompt("a dog", sd_model_iso, width=1024, height=1024, seed=9, max_length=1024, reference_images=[ref_img])

    checks["extract_first_json_object skips invalid braces, fences, and preambles"] = (
        ideogram4.extract_first_json_object('note {bad} ```json\n{"ok": 1, "nested": {"a": 2}}\n``` tail') == {"ok": 1, "nested": {"a": 2}}
        and ideogram4.extract_first_json_object("no json object here [1, 2, 3]") is None
    )

    checks["ideogram46_magic_prompt produces clean T2I & Edit JSON and isolates LoRA patch to cloned CLIP"] = (
        "aspect_ratio" not in t2i_json
        and t2i_json["high_level_description"] == "studio portrait of a cat"
        and "bbox" not in t2i_json["compositional_deconstruction"]["elements"][0]
        and edit_json["instruction_caption"]["high_level_instruction"] == "make the cat wear sunglasses"
        and edit_json["instruction_caption"]["content_change_instructions"] == [{"type": "obj", "desc": "add dark sunglasses"}]
        and json.loads(out_enh)["instruction_caption"]["high_level_instruction"] == "make the cat wear sunglasses"
        and len(orig_clip.patches) == 0
        and len(orig_clip.calls) == 0
        and family_ui.enhanced[out_enh] == {"Prompt enhancer": "seed 9, max length 1024", "Original prompt": "a dog"}
    )
    family_ui.enhanced.clear()

    # recipe_ui excluded_params & nofam leak guard
    checks["recipe_ui excludes runtime-injected params for sigmas, post_decode, and prompt"] = (
        {"steps", "width", "height"} <= recipe_ui.excluded_params("ideogram4_scheduler")
        and {"image", "reference", "mask"} <= recipe_ui.excluded_params("ideogram46_snapback")
        and {"clip", "prompt", "images", "width", "height"} <= recipe_ui.excluded_params("ideogram46_magic_prompt")
    )

    nofam_proc = subprocess.run([sys.executable, "-B", os.path.join(ROOT, "tools", "comfy_sync.py"), "nofam-regex"], cwd=ROOT, capture_output=True, text=True)
    leaks = []
    for path in (
        "modules_forge/native_pipeline.py",
        "modules_forge/family_ui.py",
        "modules_forge/recipe_ui.py",
        "modules_forge/family_controls.py",
    ):
        txt = open(os.path.join(ROOT, path), encoding="utf-8").read()
        for hit in re.findall(r"\b(Ideogram46|Direct3DV3)\b", txt):
            leaks.append(f"{path}:{hit}")
    checks["no Ideogram46 or Direct3DV3 class name leaks in host/UI dispatchers"] = nofam_proc.returncode == 0 and not leaks

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_ideogram46():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
