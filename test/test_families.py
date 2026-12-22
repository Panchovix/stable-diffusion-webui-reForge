import dataclasses
import importlib
import math
import os
import re
import subprocess
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A1111 = {"SD15", "SD20", "SDXL", "SDXLRefiner", "SD15_instructpix2pix", "SSD1B", "Segmind_Vega", "KOALA_700M", "KOALA_1B", "SDXL_instructpix2pix", "SDXL_flux2"}


def run_checks():
    import torch
    import comfy.latent_formats
    import comfy.ldm.modules.diffusionmodules.openaimodel
    import comfy.model_base
    import comfy.model_sampling
    import comfy.sd
    import comfy.supported_models
    from modules_forge import families, family_hints

    models = comfy.supported_models.models
    by_name = {cls.__name__: cls for cls in models}
    described, rejected, failed = {}, {}, {}
    for cls in models:
        try:
            family = families.describe(cls)
        except Exception as e:
            failed[cls.__name__] = f"{type(e).__name__}: {e}"
            continue
        (rejected if family.rejected else described)[cls.__name__] = family
    for name, reason in sorted(failed.items()):
        print("exception", name, reason)
    for name, family in sorted(rejected.items()):
        print("rejected ", name, family.rejected)

    checks = {}
    checks["117 registered classes, AceMusicFlash, Ideogram46, Direct3DV3, Direct3DV3_1_1, KandinskyImageSR and SDXL_flux2 among them"] = len(models) == 117 and {"AceMusicFlash", "Ideogram46", "Direct3DV3", "Direct3DV3_1_1", "KandinskyImageSR", "SDXL_flux2"} <= set(by_name)
    with open(os.path.join(ROOT, "docs", "supported_models.md"), encoding="utf-8") as fh:
        doc_classes = set(re.findall(r"^\|\s*`([^`]+)`\s*\|", fh.read(), re.MULTILINE))
    expected_doc_classes = set(by_name) - {"SDXL_flux2"}
    checks["docs/supported_models.md table covers all 116 upstream ComfyUI classes including Ideogram46 and KandinskyImageSR"] = (
        expected_doc_classes <= doc_classes and "Ideogram46" in doc_classes and "KandinskyImageSR" in doc_classes
    )
    checks["every class gives a descriptor or a rejection with its reason, without an exception"] = not failed and len(described) + len(rejected) == len(models) and all(f.name == f.cls == n for n, f in {**described, **rejected}.items())
    bare = {n for n, cls in by_name.items() if cls.latent_format is comfy.latent_formats.LatentFormat}
    checks["rejected: the classes whose latent format is the bare LatentFormat and the kind other classes, all with a reason from the hints"] = set(rejected) == bare | {n for n, h in family_hints.HINTS.items() if h.get("kind") == "other"} and all("rejected" in family_hints.HINTS.get(n, {}) for n in bare)
    checks["a1111 mode for exactly the eleven classes describe accepted before, CLIP texts only there"] = {n for n, f in described.items() if f.sampling_mode == "a1111"} == A1111 and all(described[n].texts for n in A1111) and not any(f.texts or f.sizes for n, f in described.items() if n not in A1111)
    checks["a class and its instance give the same descriptor"] = all(families.describe(by_name[n]) == families.describe(by_name[n](dict(by_name[n].unet_config))) for n in sorted(A1111 | {"MiniMaxH3", "WAN21_T2V", "StableAudio"}))

    xl, wan, audio, av, flux2 = (described[n] for n in ("SDXL", "WAN21_T2V", "StableAudio", "MiniMaxH3", "Flux2"))
    checks["fields that need the built model or text encoder are None at index time"] = all(getattr(f, k) is None for f in described.values() for k in ("arch", "model_type")) and all(getattr(f, k) is None for n, f in described.items() for k in ("text_route", "shift_kind") if k not in family_hints.HINTS.get(n, {})) and all(f.caps["unet_blocks"] is None and f.caps["flow"] is None for f in described.values())
    checks["SDXL: image, size multiple 8, CLIP text, expected TE from clip_target"] = (xl.kind, xl.size_multiple, xl.text_kind, xl.te_expected, xl.preview, xl.frames_rule, xl.nested) == ("image", 8, "clip", "sdxl_clip.SDXLClipModel", "factors", None, False)
    checks["WAN21_T2V: video latent, 4k+1 frames, size multiple 16, shift from sampling_settings"] = (wan.kind, wan.latent, wan.frames_rule, wan.size_multiple, wan.shift_default, wan.multiplier, wan.te_expected, wan.text_kind) == ("video", {"channels": 16, "dimensions": 3, "spatial": 8, "temporal": 4}, {"step": 4, "offset": 1, "fps": None}, 16, 8.0, None, "wan.te", None)
    checks["StableAudio: audio latent without size multiple"] = (audio.kind, audio.size_multiple, audio.frames_rule, audio.caps["latent_dims"]) == ("audio", None, None, 3)
    checks["MiniMaxH3: nested from fix_empty_latent, av, dual shift, dtypes"] = (av.nested, av.kind, av.shift_default, av.dtypes, av.latent["channels"], av.caps["nested"]) == (True, "av", (12.0, 3.0), ("bfloat16", "float32"), 32, True)
    checks["Flux2: TE unknown without weights, reshaped preview, size multiple 32"] = (flux2.te_expected, flux2.preview, flux2.size_multiple, flux2.kind) == (None, "reshape", 32, "image")

    class ToyUNet(comfy.ldm.modules.diffusionmodules.openaimodel.UNetModel):
        def __init__(self):
            torch.nn.Module.__init__(self)

    unet = types.SimpleNamespace(diffusion_model=ToyUNet(), model_type=comfy.model_base.ModelType.EPS, model_sampling=comfy.model_sampling.EPS())
    dit = types.SimpleNamespace(diffusion_model=torch.nn.Linear(1, 1), model_type=comfy.model_base.ModelType.FLOW, model_sampling=comfy.model_sampling.CONST())
    clip = types.SimpleNamespace(cond_stage_model=types.SimpleNamespace(clip_l=None, clip_g=None))
    llm = types.SimpleNamespace(cond_stage_model=types.SimpleNamespace(qwen3_06b=None))
    xl = families.describe(by_name["SDXL"], unet, clip)
    wan = families.describe(by_name["WAN21_T2V"], dit, llm)
    checks["with the built model and text encoder: arch, model_type, text_kind and caps"] = (xl.arch, xl.model_type, xl.text_kind, xl.caps) == ("unet", "EPS", "clip", {"unet_blocks": True, "clip": True, "flow": False, "latent_dims": 4, "nested": False}) and (wan.arch, wan.model_type, wan.text_kind, wan.caps) == ("dit", "FLOW", "llm", {"unet_blocks": False, "clip": False, "flow": True, "latent_dims": 5, "nested": False})

    pin = set(by_name) - {"SDXL_flux2"}
    hinted = set(family_hints.HINTS) | set(family_hints.CLIPTYPE)
    fields = {f.name for f in dataclasses.fields(families.Family)}
    print("hinted classes not in the pin:", sorted(hinted - pin) or "none")
    print("CLIP types not in comfy.sd.CLIPType:", sorted(set(family_hints.CLIPTYPE.values()) - set(comfy.sd.CLIPType.__members__)) or "none")
    checks["every class named in the hints is a model class of the pin"] = hinted <= pin
    checks["every CLIP type named in the hints is a comfy.sd.CLIPType member"] = set(family_hints.CLIPTYPE.values()) <= set(comfy.sd.CLIPType.__members__)
    checks["hint keys are descriptor fields, lowercase identifiers only"] = all(set(h) <= fields - {"name", "cls", "texts", "sizes"} for h in family_hints.HINTS.values()) and all(re.fullmatch(r"[a-z][a-z0-9_]*", i) for i in family_hints.IDENTIFIERS)
    checks["no hints for the a1111 classes"] = not (hinted & A1111)

    families_now = {cls.__name__: families.describe(cls) for cls in models}
    anima, moss, krea2, h3, h3i, ltx = (families_now[n] for n in ("Anima", "MOSSImage", "Krea2", "MiniMaxH3", "MiniMaxH3Image", "LTXAV"))
    checks["the hint wins over the derived value"] = (moss.size_multiple, ltx.size_multiple, ltx.te_expected, ltx.nested, ltx.kind, h3.frames_rule) == (16, 64, "lt.ltxav_te", True, "av", {"step": 17, "offset": 5, "fps": 24})
    checks["CLIP types from the table, None for the rest"] = all(families_now[n].clip_type == family_hints.CLIPTYPE.get(n) for n in families_now) and (moss.clip_type, krea2.clip_type, ltx.clip_type, h3i.clip_type, anima.clip_type, h3.clip_type) == ("MOSS_IMAGE", "KREA2", "LTXV", "MINIMAX", None, None)
    checks["image kind by hint on a 3D latent: no frames rule, 5D latent kept"] = all((f.kind, f.frames_rule, f.caps["latent_dims"]) == ("image", None, 5) for f in (anima, krea2, h3i))
    checks["frames rule of LTXAV from the hints: the derived 8k+1 at 24 fps"] = ltx.frames_rule == {"step": 8, "offset": 1, "fps": 24} and ltx.caps["nested"]
    checks["non generative classes are kind other"] = {n for n, f in families_now.items() if f.kind == "other"} == {n for n, h in family_hints.HINTS.items() if h.get("kind") == "other"}
    checks["priority families unverified until their windows"] = all(not f.verified for f in families_now.values())
    checks["smoke_verified only where the hints set it, 45 classes and none of the priority families"] = {n for n, f in families_now.items() if f.smoke_verified} == {n for n, h in family_hints.HINTS.items() if h.get("smoke_verified")} and len({n for n, f in families_now.items() if f.smoke_verified}) == 45 and families_now["FluxInpaint"].smoke_verified and families_now["WAN21_FlowRVS"].smoke_verified and not any(families_now[n].smoke_verified for n in ("Anima", "MOSSImage", "Krea2", "MiniMaxH3", "MiniMaxH3Image", "LTXAV", "Flux2"))
    checks["windows e5-f6-humo and e5-f6-humo-hidream2: Hunyuan-DiT 1.0, SenseNova U1.5, Flux.3 and HiDream-O1 smoke verified"] = all(families_now[n].smoke_verified for n in ("HunyuanDiT1", "SenseNovaU15", "Flux3", "HiDreamO1"))
    checks["Anima, MOSS-Image, MiniMax H3, LTXAV, Krea2 and Flux2 have a verified compile window"] = {n for n, f in families_now.items() if f.compile_verified} == {"Anima", "MOSSImage", "MiniMaxH3", "LTXAV", "Krea2", "Flux2"}
    flux2 = families_now["Flux2"]
    checks["Flux2: compile verified with emulate_precision_casts and Klein reference conditioning"] = flux2.compile_verified and flux2.compile_emulate_precision_casts is True and (flux2.label, flux2.roles, flux2.defaults, flux2.smoke_verified) == (None, None, {"recipes": {"reference_latent": {}}}, False) and tuple(flux2.recipes) == ("reference_latent",)
    checks["compile_emulate_precision_casts only on Flux2"] = {n for n, f in families_now.items() if f.compile_emulate_precision_casts} == {"Flux2"} and all(f.compile_emulate_precision_casts is False for n, f in families_now.items() if n != "Flux2")
    flux3 = families_now["Flux3"]
    checks["Flux3: roles for the Automatic choice and the defaults of the official Klein templates, distilled and base"] = flux3.roles == {"text_encoder": "qwen3vl_4b_fp8_scaled", "vae": "flux2-vae_small"} and flux3.defaults == {"steps": 16, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "shift": math.log(16)} and flux3.variants == {"base": {"match": "klein-base", "defaults": {"steps": 50, "cfg": 4.0}}} and flux3.clip_type == "FLUX3"
    checks["the a1111 descriptors keep the hint fields at their defaults"] = all((f.clip_type, f.label, f.defaults, f.verified) == (None, None, None, False) for n, f in families_now.items() if n in A1111)

    from unittest import mock
    from modules import sd_text_encoder, shared
    from modules_forge import role_loader
    sa, sa3 = families_now["StableAudio"], families_now["StableAudio3"]
    checks["Stable Audio Open and 3: still kind audio on their 1D latent, their text encoder role, the defaults of the ComfyUI example and of the blueprint with the card duration, sa_latent on both and sa_conditioning on Open, off"] = (
        (sa.kind, sa3.kind, sa.size_multiple, sa3.size_multiple, sa.clip_type, sa3.clip_type) == ("audio", "audio", None, None, None, None)
        and (sa.roles, sa3.roles) == ({"text_encoder": "t5-base"}, {"text_encoder": "t5gemma_b_b_ul2"})
        and sa.defaults == {"steps": 50, "cfg": 4.98, "sampler": "dpmpp_3m_sde", "scheduler": "exponential", "duration": 47.6, "recipes": {"sa_latent": {}}}
        and sa3.defaults == {"steps": 8, "cfg": 1.0, "sampler": "lcm", "scheduler": "simple", "duration": 120.0, "recipes": {"sa_latent": {}}}
        and (sa.recipes, sa3.recipes) == (("sa_latent", "sa_conditioning"), ("sa_latent",))
        and family_hints.RECIPES["sa_latent"] == {"function": "audio.empty_latent_audio", "applies_to": "audio_latent"}
        and family_hints.RECIPES["sa_conditioning"] == {"function": "audio.conditioning_stable_audio", "applies_to": "conditioning", "duration": "seconds_total", "infotext": "Audio conditioning recipe"}
        and (sa.te_expected, sa3.te_expected) == ("sa_t5.SAT5Model", "sa3.SAT5GemmaModel") and not (sa.negative_cond or sa3.negative_cond))
    with tempfile.TemporaryDirectory() as folder:
        options = [types.SimpleNamespace(label=f"TE: {name}", model_name=name, te_info=types.SimpleNamespace(filename=os.path.join(folder, f"{name}.safetensors")))
                   for name in ("t5xxl_fp8_e4m3fn_scaled", "t5-base", "t5gemma_b_b_ul2")]
        with mock.patch.object(shared.cmd_opts, "text_encoders_dir", [folder]), mock.patch.object(sd_text_encoder, "text_encoder_options", options), mock.patch.dict(shared.opts.data, {"sd_text_encoder": "Automatic"}):
            picked = [role_loader.text_encoder_option(f, types.SimpleNamespace(model_name=checkpoint)).label for f, checkpoint in ((sa, "stable-audio-open-1.0"), (sa3, "stable_audio_3_small_music"))]
            options.pop()
            try:
                role_loader.text_encoder_option(sa3, types.SimpleNamespace(model_name="stable_audio_3_small_music"))
                missing = None
            except RuntimeError as e:
                missing = str(e)
    checks["Automatic loads the text encoder the Stable Audio hints name from models/text_encoders, and without it stops naming the file"] = (
        picked == ["TE: t5-base", "TE: t5gemma_b_b_ul2"] and missing == "Stable Audio 3 needs a text encoder: put t5gemma_b_b_ul2.safetensors in models/text_encoders or choose one in the Text Encoder setting")

    from modules import paths
    ace15 = families_now["ACEStep15"]
    checks["ACE-Step 1.5: kind audio on its 1D latent without a size multiple, the zero negative, the defaults of the blueprint with the shift 3 of the class, ace15_latent and ace15_encode, the VAE role, the ACE type and no text encoder role"] = (
        (ace15.kind, ace15.latent["dimensions"], ace15.size_multiple, ace15.negative_cond, ace15.clip_type, ace15.shift_default, ace15.multiplier) == ("audio", 1, None, "zero", "ACE", 3.0, 1.0)
        and ace15.defaults == {"steps": 8, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "duration": 120.0, "recipes": {"ace15_encode": {}}}
        and ace15.recipes == ("ace15_latent", "ace15_encode") and ace15.roles == {"vae": "ace_1.5_vae"} and ace15.label == "ACE-Step 1.5"
        and family_hints.RECIPES["ace15_latent"] == {"function": "ace.empty_ace_step15_latent_audio", "applies_to": "audio_latent"}
        and {k: v for k, v in family_hints.RECIPES["ace15_encode"].items() if k != "choices"} == {"function": "ace.ace15_encode", "applies_to": "audio_encode", "infotext": "Audio encode recipe"})
    with tempfile.TemporaryDirectory() as models:
        folder = os.path.join(models, "text_encoders", "ace15_qwen_06b_17b")
        os.makedirs(folder)
        files = [os.path.join(folder, name) for name in ("qwen_0.6b_ace15.safetensors", "qwen_1.7b_ace15.safetensors")]
        for path in files:
            open(path, "wb").close()
        saved, loaded, missing = list(sd_text_encoder.text_encoder_options), [], None
        with (mock.patch.object(paths, "models_path", models), mock.patch.object(shared.cmd_opts, "ckpt_dir", None), mock.patch.object(shared.cmd_opts, "text_encoders_dir", []),
              mock.patch.object(role_loader, "load_text_encoders", lambda found, family: loaded.append((found, family)) or "clip")):
            try:
                sd_text_encoder.list_text_encoders()
                with mock.patch.dict(shared.opts.data, {"sd_text_encoder": "TE: ace15_qwen_06b_17b (L+G)"}):
                    option = role_loader.text_encoder_option(ace15, types.SimpleNamespace(model_name="acestep_v1.5_turbo"), fallback=False)
                    clip = option.create_text_encoder(ace15)._load_clip_from_checkpoint()
                with mock.patch.dict(shared.opts.data, {"sd_text_encoder": "Automatic"}):
                    try:
                        role_loader.text_encoder_option(ace15, types.SimpleNamespace(model_name="acestep_v1.5_turbo"))
                    except RuntimeError as e:
                        missing = str(e)
            finally:
                sd_text_encoder.text_encoder_options[:] = saved
    checks["ACE-Step 1.5 text encoder: the folder of its two Qwen3 files lists as TE: ace15_qwen_06b_17b (L+G), the setting picks it without a fallback, both files load with the ACE type, Automatic asks for one"] = (
        option.label == "TE: ace15_qwen_06b_17b (L+G)" and option.te_info.filenames == files and sd_text_encoder.infotext_name(option.te_info) == "qwen_0.6b_ace15.safetensors+qwen_1.7b_ace15.safetensors"
        and clip == "clip" and loaded == [(files, ace15)] and role_loader.clip_type(ace15) is comfy.sd.CLIPType.ACE
        and missing == "ACE-Step 1.5 needs a text encoder: put a text encoder in models/text_encoders or choose one in the Text Encoder setting")
    ace_flash = families_now["AceMusicFlash"]
    checks["ACE Music v1 Flash: kind audio on its 1D latent without a size multiple, literal route, zero negative, blueprint defaults with AB3, ace_flash_latent and ace_flash_encode, no roles and bundled TE"] = (
        (ace_flash.kind, ace_flash.latent["dimensions"], ace_flash.size_multiple, ace_flash.text_route, ace_flash.negative_cond, ace_flash.clip_type, ace_flash.te_expected, ace_flash.roles)
        == ("audio", 1, None, "literal", "zero", None, "ace_music_flash.AceMusicFlashTextEncoder", None)
        and ace_flash.defaults == {"steps": 15, "cfg": 1.0, "sampler": "ab3", "scheduler": "simple", "duration": 60.0, "recipes": {"ace_flash_encode": {}}}
        and ace_flash.recipes == ("ace_flash_latent", "ace_flash_encode") and ace_flash.label == "ACE Music v1 Flash"
        and family_hints.RECIPES["ace_flash_latent"] == {"function": "ace.empty_ace_music_flash_latent_audio", "applies_to": "audio_latent"}
        and family_hints.RECIPES["ace_flash_encode"] == {"function": "ace.ace_flash_encode", "applies_to": "audio_encode", "infotext": "Audio encode recipe", "required": True})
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


def test_families():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
