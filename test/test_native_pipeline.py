import contextlib
import importlib
import io
import os
import subprocess
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRIORITY = ("Anima", "MOSSImage", "Krea2", "MiniMaxH3", "MiniMaxH3Image", "LTXAV")


def run_checks():
    import torch
    import comfy.sample
    import comfy.supported_models
    from modules_forge import families, native_pipeline

    by_name = {cls.__name__: cls for cls in comfy.supported_models.models}
    family = {name: families.describe(by_name[name]) for name in PRIORITY}

    def model(name):
        fmt = by_name[name].latent_format()
        return types.SimpleNamespace(get_model_object=lambda key: fmt)

    def shapes(latent):
        return [list(t.shape) for t in (latent.unbind() if latent.is_nested else [latent])]

    def native(name, width, height, batch=1, frames=None):
        latent = native_pipeline.empty_latent(family[name], batch, width, height, frames)
        return shapes(comfy.sample.fix_empty_latent_channels(model(name), latent))

    def empty_latent_image(name, width, height, batch=1):
        return shapes(comfy.sample.fix_empty_latent_channels(model(name), torch.zeros([batch, 4, height // 8, width // 8]), 8))

    def h3_av(width, height, length, batch=1):
        latent_t = 2 if length <= 5 else ((length - 5) // 17) * 5 + 2
        return [[batch, 24, latent_t, height // 16, width // 16], [batch, 32, 2, round(length / 24 * 40)]]

    def fitted(name, width, height, frames=None):
        p = types.SimpleNamespace(width=width, height=height, frames=frames)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            first = native_pipeline.fit(p, family[name])
            second = native_pipeline.fit(p, family[name])
        return first, second, out.getvalue().splitlines()

    checks = {}
    checks["Anima and Krea2: the empty latent of EmptyLatentImage after fix_empty_latent_channels"] = all(native(n, w, h, b) == empty_latent_image(n, w, h, b) for n in ("Anima", "Krea2") for w, h, b in ((512, 512, 1), (832, 1216, 2), (1024, 768, 2)))
    checks["MOSSImage: the empty latent of EmptyFlux2LatentImage"] = all(native("MOSSImage", w, h, b) == [[b, 128, h // 16, w // 16]] for w, h, b in ((512, 512, 1), (1024, 768, 2), (528, 512, 1)))
    checks["MiniMaxH3Image: the latent of MiniMaxH3ImageConditioning"] = all(native("MiniMaxH3Image", w, h) == [[1, 24, 1, h // 16, w // 16]] for w, h in ((512, 512), (1024, 768)))
    checks["MiniMaxH3: EmptyMiniMaxH3LatentAV, video and audio streams from fix_empty_latent"] = all(native("MiniMaxH3", 832, 480, 1, n) == h3_av(832, 480, n) for n in (5, 22, 124))
    checks["MiniMaxH3 without frames: one frame like EmptyLatentImage"] = native("MiniMaxH3", 832, 480) == empty_latent_image("MiniMaxH3", 832, 480)
    checks["LTXAV: the video stream of EmptyLTXVLatentVideo"] = all(native("LTXAV", w, h, b, n) == [[b, 128, (n - 1) // 8 + 1, h // 32, w // 32]] for w, h, n, b in ((768, 512, 97, 1), (768, 512, 121, 2)))
    first, second, lines = fitted("MOSSImage", 520, 512)
    checks["520x512 rounds up to 528x512 with one notice per generation"] = first == second == (528, 512, None) and lines == ["Notice: MOSS-Image uses sides that are multiples of 16: 520x512 runs as 528x512"]
    first, second, lines = fitted("LTXAV", 500, 300, 90)
    checks["frames round up to the frames rule with a notice: LTXAV 90 -> 97, sides to 32"] = first == second == (512, 320, 97) and len(lines) == 2 and lines[1] == "Notice: LTX-2 makes 8k+1 frames: 90 frames run as 97"
    first, second, lines = fitted("MiniMaxH3", 832, 480, 20)
    checks["MiniMaxH3 frames follow 17k+5: 20 -> 22"] = first == (832, 480, 22) and lines == ["Notice: MiniMax H3 makes 17k+5 frames: 20 frames run as 22"]
    first, second, lines = fitted("Anima", 512, 512, 33)
    checks["frames do not apply to an image family, sides already fit"] = first == (512, 512, None) and lines == []

    from modules_forge import prompt_route

    weighted = {
        "(gato:1.3)": "(gato:1.3)",
        "1girl, solo, (cat:1.3) ears, sitting on a wooden table, [dog], ((a:1.2)), looking at viewer, masterpiece, best quality":
            "1girl, solo, (cat:1.3) ears, sitting on a wooden table, (dog:0.9090909090909091), (a:1.32), looking at viewer, masterpiece, best quality",
        "a ((cat)) b": "a (cat:1.2100000000000002) b",
        "a [cat] b": "a (cat:0.9090909090909091) b",
        "a \\(literal\\) paren": "a \\(literal\\) paren",
        "a cat)": "a cat\\)",
        "(nested (inner:1.2) outer:0.8)": "(nested :0.8)(inner:0.96)( outer:0.8)",
        "1girl, solo, cat ears, BREAK sitting on a wooden table": "1girl, solo, cat ears, BREAK sitting on a wooden table",
        "a BREAK BREAK b": "a BREAK BREAK b",
        "a AND b:0.6": "a AND b:0.6",
        "embedding:x a": "embedding:x a",
    }
    checks["weighted route: A1111 emphasis reserialized in ComfyUI syntax with the repr of the final weight"] = all(prompt_route.serialize(k) == v for k, v in weighted.items())
    checks["the BREAK mark is written as text, never as (BREAK:-1)"] = not any("(BREAK:-1)" in prompt_route.serialize(k) for k in (*weighted, "BREAK", "a BREAK", "BREAK a", "(BREAK:-1) a"))

    class ToyClip:
        def __init__(self, weight):
            self.weight, self.seen = weight, []

        def tokenize(self, text):
            self.seen.append(text)
            return {"a": [[(1, 1.0), (2, self.weight)]], "template": "x"}

        def encode_from_tokens_scheduled(self, tokens):
            return tokens

    weighted_clip, literal_clip = ToyClip(1.5), ToyClip(1.0)
    checks["the probe tokenizes (reforge:1.5) x: a weight other than 1 means weighted"] = (prompt_route.probe(weighted_clip), prompt_route.probe(literal_clip)) == ("weighted", "literal") and weighted_clip.seen == [prompt_route.PROBE]
    unhinted = types.SimpleNamespace(family=types.SimpleNamespace(text_route=None), forge_objects=types.SimpleNamespace(clip=weighted_clip))
    hinted = types.SimpleNamespace(family=family["MOSSImage"], forge_objects=types.SimpleNamespace(clip=weighted_clip))
    checks["without a hint the probe sets the route on the descriptor, with a hint the hint wins"] = prompt_route.route(unhinted) == unhinted.family.text_route == "weighted" and prompt_route.route(hinted) == "literal"
    literal_clip.seen.clear()
    prompt = "a cat, (x:1.3) \\(b\\) embedding:x [y] BREAK z"
    prompt_route.encode(literal_clip, "literal", prompt)
    weighted_clip.seen.clear()
    prompt_route.encode(weighted_clip, "weighted", prompt)
    checks["literal route: the prompt reaches clip.tokenize byte for byte"] = literal_clip.seen == [prompt]
    checks["weighted route: clip.tokenize gets the reserialized text"] = weighted_clip.seen == [prompt_route.serialize(prompt)]
    checks["AND and BREAK give their notices, the literal route also the emphasis notice, plain text none"] = (
        prompt_route.notices("weighted", "X", "a AND b BREAK c", "n") == ["X takes AND as text: composable prompts do not apply to native families yet", "X takes BREAK as text: it only splits prompts for CLIP"]
        and prompt_route.notices("literal", "X", "a (b:1.2)", "n") == ["X passes the prompt to its text encoder as written: A1111 emphasis and prompt editing do not apply"]
        and prompt_route.notices("literal", "X", "a BREAK b", "n") == ["X takes BREAK as text: it only splits prompts for CLIP"]
        and prompt_route.notices("weighted", "X", "a (b:1.2)", "n") == prompt_route.notices("literal", "X", "plain text", "n") == [])

    import comfy.sd
    from modules_forge import role_loader

    moss = family["MOSSImage"]
    checks["MOSS-Image hints: MOSS_IMAGE text encoder type, literal route, size multiple 16 and defaults"] = (role_loader.clip_type(moss), moss.te_expected, moss.text_route, moss.size_multiple, moss.defaults) == (comfy.sd.CLIPType.MOSS_IMAGE, "moss_image.te", "literal", 16, {"steps": 25, "cfg": 2.5, "sampler": "er_sde", "scheduler": "simple"})
    first, second, lines = fitted("MOSSImage", 1000, 1000)
    checks["MOSS-Image: 1000x1000 rounds up to 1008x1008 with a notice"] = first == (1008, 1008, None) and lines == ["Notice: MOSS-Image uses sides that are multiples of 16: 1000x1000 runs as 1008x1008"] and native("MOSSImage", 1008, 1008) == [[1, 128, 63, 63]]
    checks["MOSS-Image: the default sampler label ER SDE reaches sample_native as er_sde"] = native_pipeline.sampler_name(types.SimpleNamespace(sampler_name="ER SDE")) == moss.defaults["sampler"]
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


def test_native_pipeline():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
