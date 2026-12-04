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
    checks["112 registered classes, SDXL_flux2 among them"] = len(models) == 112 and "SDXL_flux2" in by_name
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
    checks["smoke_verified only where the hints set it, 42 classes and none of the priority families"] = {n for n, f in families_now.items() if f.smoke_verified} == {n for n, h in family_hints.HINTS.items() if h.get("smoke_verified")} and len({n for n, f in families_now.items() if f.smoke_verified}) == 42 and not any(families_now[n].smoke_verified for n in ("Anima", "MOSSImage", "Krea2", "MiniMaxH3", "MiniMaxH3Image", "LTXAV", "Flux2"))
    checks["window e5-f6-humo: Hunyuan-DiT 1.0, SenseNova U1.5 and Flux.3 smoke verified, HiDream-O1 not"] = all(families_now[n].smoke_verified for n in ("HunyuanDiT1", "SenseNovaU15", "Flux3")) and not families_now["HiDreamO1"].smoke_verified
    checks["Anima, MOSS-Image, MiniMax H3, LTXAV, Krea2 and Flux2 have a verified compile window"] = {n for n, f in families_now.items() if f.compile_verified} == {"Anima", "MOSSImage", "MiniMaxH3", "LTXAV", "Krea2", "Flux2"}
    flux2 = families_now["Flux2"]
    checks["Flux2: compile verified with emulate_precision_casts and nothing else from the hints"] = flux2.compile_verified and flux2.compile_emulate_precision_casts is True and (flux2.label, flux2.roles, flux2.defaults, flux2.smoke_verified) == (None, None, None, False)
    checks["compile_emulate_precision_casts only on Flux2"] = {n for n, f in families_now.items() if f.compile_emulate_precision_casts} == {"Flux2"} and all(f.compile_emulate_precision_casts is False for n, f in families_now.items() if n != "Flux2")
    flux3 = families_now["Flux3"]
    checks["Flux3: roles for the Automatic choice and the defaults of the official Klein templates, distilled and base"] = flux3.roles == {"text_encoder": "qwen3vl_4b_fp8_scaled", "vae": "flux2-vae_small"} and flux3.defaults == {"steps": 16, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "shift": math.log(16)} and flux3.variants == {"base": {"match": "klein-base", "defaults": {"steps": 50, "cfg": 4.0}}} and flux3.clip_type == "FLUX3"
    checks["the a1111 descriptors keep the hint fields at their defaults"] = all((f.clip_type, f.label, f.defaults, f.verified) == (None, None, None, False) for n, f in families_now.items() if n in A1111)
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
