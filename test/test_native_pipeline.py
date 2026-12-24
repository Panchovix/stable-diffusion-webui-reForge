import contextlib
import functools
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
    checks["frames round up to the frames rule with a notice: LTXAV 90 -> 97, sides to 64"] = first == second == (512, 320, 97) and len(lines) == 2 and lines[1] == "Notice: LTX-2 makes 8k+1 frames: 90 frames run as 97"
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
    checks["the BREAK mark is written as text with no weight, never as (BREAK:-1), also inside a weighted group"] = not any("(BREAK" in prompt_route.serialize(k) for k in (*weighted, "BREAK", "a BREAK", "BREAK a", "(BREAK:-1) a", "(a BREAK b:1.2)", "(BREAK)", "[a BREAK b]", "(a BREAK b:x2.5)"))
    spacing = {"a, BREAK, b": "a, BREAK, b", "a,BREAK,b": "a,BREAK,b", "a\nBREAK\nb": "a\nBREAK\nb", "a  BREAK  b": "a  BREAK  b", "(a BREAK b:1.2)": "(a:1.2) BREAK (b:1.2)", "(BREAK:-1) a": "BREAK a"}
    checks["BREAK reaches the encoder with the spacing as written"] = all(prompt_route.serialize(k) == v for k, v in spacing.items())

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
        prompt_route.notices("weighted", "X", "a AND b BREAK c", "n") == ["X splits the prompt at AND into 2 parts weighted as in A1111, one pass of the model each: write and in lower case to keep the word", "X takes BREAK as text: it only splits prompts for CLIP"]
        and prompt_route.notices("literal", "X", "a AND b:-1", "n AND m") == ["X takes AND as text: the weights of its parts add up to 0", "X takes AND in the negative prompt as text"]
        and prompt_route.notices("literal", "X", "a (b:1.2)", "n") == ["X passes the prompt to its text encoder as written: A1111 emphasis and prompt editing do not apply"]
        and prompt_route.notices("literal", "X", "a BREAK b", "n") == ["X takes BREAK as text: it only splits prompts for CLIP"]
        and prompt_route.notices("weighted", "X", "a (b:1.2)", "n") == prompt_route.notices("literal", "X", "plain text", "n") == [])

    import comfy.sd
    from modules_forge import role_loader

    moss = family["MOSSImage"]
    checks["MOSS-Image hints: MOSS_IMAGE text encoder type, literal route, size multiple 16 and defaults"] = (role_loader.clip_type(moss), moss.te_expected, moss.text_route, moss.size_multiple, moss.defaults) == (comfy.sd.CLIPType.MOSS_IMAGE, "moss_image.te", "literal", 16, {"steps": 25, "cfg": 2.5, "sampler": "er_sde", "scheduler": "simple", "recipes": {"slg": {"double_layers": "", "single_layers": "22", "start_percent": 0.0, "end_percent": 0.5}, "edit": {"edit_format": "Moss-Image-Edit"}}})
    first, second, lines = fitted("MOSSImage", 1000, 1000)
    checks["MOSS-Image: 1000x1000 rounds up to 1008x1008 with a notice"] = first == (1008, 1008, None) and lines == ["Notice: MOSS-Image uses sides that are multiples of 16: 1000x1000 runs as 1008x1008"] and native("MOSSImage", 1008, 1008) == [[1, 128, 63, 63]]
    checks["MOSS-Image: the default sampler label ER SDE reaches sample_native as er_sde"] = native_pipeline.sampler_name("ER SDE") == moss.defaults["sampler"]

    import numpy
    import comfy.nested_tensor
    from modules import shared

    class ToyVAE:
        def __init__(self):
            self.calls = []

        def pixels(self, latent):
            frames = [latent.shape[2] * 4 - 3] if latent.ndim == 5 else []
            size = [latent.shape[0], *frames, latent.shape[-2] * 8, latent.shape[-1] * 8, 3]
            return torch.arange(torch.Size(size).numel(), dtype=torch.float32).reshape(size).remainder(257) / 256

        def decode(self, latent):
            self.calls.append(("decode", list(latent.shape)))
            return self.pixels(latent)

        def decode_tiled(self, latent, **kwargs):
            self.calls.append(("decode_tiled", list(latent.shape), kwargs))
            return self.pixels(latent)

        def temporal_compression_decode(self):
            return 4

        def spacial_compression_decode(self):
            return 8

    vae = ToyVAE()
    image = native_pipeline.images(types.SimpleNamespace(), native_pipeline.decode(vae, torch.zeros([2, 128, 4, 4])))
    single = native_pipeline.images(types.SimpleNamespace(), native_pipeline.decode(vae, torch.zeros([1, 16, 1, 8, 8])))
    checks["4D and 5D with one frame decode whole into NCHW images, like VAEDecode"] = list(image.shape) == [2, 3, 32, 32] and list(single.shape) == [1, 3, 64, 64] and vae.calls == [("decode", [2, 128, 4, 4]), ("decode", [1, 16, 1, 8, 8])]
    vae.calls.clear()
    nested = comfy.nested_tensor.NestedTensor((torch.zeros([1, 24, 7, 4, 4]), torch.zeros([1, 32, 2, 37])))
    p = types.SimpleNamespace()
    video = native_pipeline.images(p, native_pipeline.decode(vae, nested))
    whole = ("decode", [1, 24, 7, 4, 4])
    pixels = vae.pixels(torch.zeros([1, 24, 7, 4, 4]))
    checks["nested video without a decode_tiled hint: stream 0 only, decoded whole like VAEDecode"] = vae.calls == [whole]
    vae.calls.clear()
    hint = {"tile_size": 512, "overlap": 64, "temporal_size": 64, "temporal_overlap": 16}
    native_pipeline.decode(vae, nested, hint)
    native_pipeline.decode(vae, torch.zeros([1, 16, 1, 8, 8]), hint)
    checks["a decode_tiled hint decodes a video tiled, sizes in latent units like VAEDecodeTiled, and one frame whole"] = vae.calls == [
        ("decode_tiled", [1, 24, 7, 4, 4], {"tile_x": 64, "tile_y": 64, "overlap": 8, "tile_t": 16, "overlap_t": 4}), ("decode", [1, 16, 1, 8, 8])]
    checks["video: uint8 frames per batch item and the first frame as the image"] = list(video.shape) == [1, 3, 32, 32] and torch.equal(video[0], pixels[0, 0].movedim(-1, 0)) and len(p.native_frames) == 1 and p.native_frames[0].dtype == torch.uint8 and list(p.native_frames[0].shape) == [25, 32, 32, 3]
    many = torch.rand([37, 8, 8, 3]) * 1.2 - 0.1
    checks["uint8 frames in chunks equal the whole conversion of ComfyUI video saving"] = torch.equal(native_pipeline.frames_uint8(many, chunk=16), (many * 255).clamp(0, 255).byte()) and torch.equal(native_pipeline.frames_uint8(pixels), (pixels[0] * 255).clamp(0, 255).byte())

    def preview(name, x0):
        fmt = by_name[name].latent_format()
        return native_pipeline.preview_image(x0, fmt), fmt

    wan_x0 = torch.randn([1, 16, 5, 8, 8])
    wan, wan_fmt = preview("Anima", wan_x0)
    expected = torch.nn.functional.linear(wan_x0[0, :, 2].movedim(0, -1), torch.tensor(wan_fmt.latent_rgb_factors).transpose(0, 1), torch.tensor(wan_fmt.latent_rgb_factors_bias))
    expected = ((expected + 1) / 2).clamp(0, 1).mul(255).byte().numpy()
    flux2, _ = preview("MOSSImage", torch.randn([1, 128, 4, 4]))
    av, _ = preview("MiniMaxH3", comfy.nested_tensor.NestedTensor((torch.randn([1, 24, 7, 4, 4]), torch.randn([1, 32, 2, 37]))))
    ltx, _ = preview("LTXAV", torch.randn([1, 128, 3, 4, 4]))
    checks["preview from latent_rgb_factors: central frame of a 5D latent, stream 0 of a nested one, Flux2 reshape"] = numpy.array_equal(numpy.asarray(wan), expected) and wan.size == (8, 8) and flux2.size == (8, 8) and av.size == (4, 4) and ltx.size == (4, 4)

    opts, state = shared.opts, shared.state
    saved = (opts.live_previews_enable, opts.show_progress_every_n_steps, opts.show_progress_type, getattr(opts, "show_progress_grid", True), state.sampling_step, state.current_image_sampling_step, state.current_image)
    try:
        opts.live_previews_enable, opts.show_progress_every_n_steps, opts.show_progress_type, opts.show_progress_grid = True, 1, "Approx NN", True
        state.sampling_step, state.current_image_sampling_step, state.current_image = 3, 0, None
        unet = types.SimpleNamespace(get_model_object=lambda key: by_name["Anima"].latent_format())
        p = types.SimpleNamespace()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            show = native_pipeline.live_preview(p, family["Anima"], unet)
            show(wan_x0)
            native_pipeline.live_preview(p, family["Anima"], unet)
        checks["live preview of a 5D latent: no exception, image assigned, Approx NN falls back to the factors with one notice"] = state.current_image is not None and state.current_image.size == (8, 8) and state.current_image_sampling_step == 3 and out.getvalue().splitlines() == ["Notice: Anima shows live previews from the latent RGB factors: Approx NN does not apply"]
        state.sampling_step, state.current_image = 1, None
        show(torch.zeros([2, 16, 1, 8, 8]))
        checks["live preview of a multi-image batch resets step across passes and builds a multi-tile grid"] = (
            state.current_image is not None and max(state.current_image.size) >= 16 and state.current_image_sampling_step == 1
        )
    finally:
        opts.live_previews_enable, opts.show_progress_every_n_steps, opts.show_progress_type, opts.show_progress_grid, state.sampling_step, state.current_image_sampling_step, state.current_image = saved

    import dataclasses
    from modules import paths_internal, scripts
    from modules_forge import feature_gate

    class Builtin(scripts.Script):
        def __init__(self, name, start, stop, filename):
            self.label, self.args_from, self.args_to, self.filename = name, start, stop, filename

        def title(self):
            return self.label

    class ThirdParty(Builtin):
        def process_before_every_sampling(self, p, *args, **kwargs):
            pass

    builtin = os.path.join(ROOT, "extensions-builtin", "x", "scripts", "x.py")
    extension = os.path.join(paths_internal.extensions_dir, "x", "scripts", "x.py")
    caps = {"unet_blocks": False, "clip": False, "flow": True, "latent_dims": 5, "nested": False}
    anima = dataclasses.replace(family["Anima"], caps=caps)
    moss_loaded = dataclasses.replace(family["MOSSImage"], caps=dict(caps, latent_dims=4))
    sd15 = families.describe(by_name["SD15"])

    def gated(fam, entries, tome=0.0):
        alwayson, args = [], []
        for cls, title, values in entries:
            alwayson.append(cls(title, len(args), len(args) + len(values), extension if cls is ThirdParty or title == "plain" else builtin))
            args += values
        p = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=fam), script_args=tuple(args), extra_generation_params={}, get_token_merging_ratio=lambda: tome)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            feature_gate.apply(p, alwayson)
        return p, out.getvalue().splitlines()

    freeu = [True, 1.3, 1.4, 0.9, 0.2]
    p, lines = gated(anima, [(Builtin, "FreeU Integrated", freeu), (Builtin, "RescaleCFG for reForge", [True, "Normal", 0.7]), (Builtin, "Mahiro CFG for reForge", [True])])
    checks["gate: FreeU on a DiT is switched off with a notice and an infotext line, RescaleCFG and Mahiro pass"] = p.script_args == (False, 1.3, 1.4, 0.9, 0.2, True, "Normal", 0.7, True) and lines == ["Notice: FreeU has no effect on Anima: it needs UNet blocks. Skipped"] and p.extra_generation_params == {"No effect on this family": "FreeU"}
    p, lines = gated(anima, [(Builtin, "FreeU Integrated", [False, 1.3, 1.4, 0.9, 0.2])])
    checks["gate: a switched off FreeU gives no notice"] = p.script_args == (False, 1.3, 1.4, 0.9, 0.2) and lines == [] and p.extra_generation_params == {}
    p, lines = gated(sd15, [(Builtin, "FreeU Integrated", freeu), (ThirdParty, "PAG", [True])], tome=0.3)
    checks["gate: SD families are left as they are"] = p.script_args == tuple(freeu + [True]) and lines == [] and p.extra_generation_params == {}
    modifier = [True] + [0.0] * 24
    p, lines = gated(moss_loaded, [(Builtin, "LatentModifier Integrated", modifier), (Builtin, "MultiDiffusion Integrated", [True, "MultiDiffusion", 768, 768, 64, 4, "Random"])])
    checks["gate: a 4D flow family skips Latent Modifier for its discrete timesteps and keeps MultiDiffusion"] = p.script_args[0] is False and p.script_args[25] is True and lines == ["Notice: Latent Modifier has no effect on MOSS-Image: it needs discrete timesteps. Skipped"]
    units = [{"enabled": True, "module": "canny"}, {"module": "depth"}, {"enabled": False}]
    p, lines = gated(anima, [(Builtin, "ControlNet", units)])
    checks["gate: ControlNet units pass the gate as they are, the extension decides each one on a native family"] = p.script_args == tuple(units) and lines == [] and p.extra_generation_params == {}
    p, lines = gated(anima, [(ThirdParty, "PAG", [False]), (Builtin, "plain", [True])], tome=0.3)
    checks["gate: third-party scripts with process hooks are named on an unverified family, ToMe is skipped"] = lines == ["Notice: ToMe has no effect on Anima: it needs UNet blocks. Skipped", "Notice: Anima is not verified with third-party scripts, they run on it as they are: PAG"] and p.extra_generation_params == {"No effect on this family": "ToMe"}
    p_verified, lines_verified = gated(anima, [(ThirdParty, "Forge Couple", [True]), (ThirdParty, "LoRA Block Weight", [True]), (ThirdParty, "Regional Prompter", [True]), (ThirdParty, "ADetailer", [True]), (ThirdParty, "SnapRef", [True]), (ThirdParty, "Dynamic Prompts v2.17.1", [True])])
    p_mixed, lines_mixed = gated(moss_loaded, [(ThirdParty, "LoRA Block Weight", [True]), (ThirdParty, "SnapRef", [True]), (ThirdParty, "Forge Couple", [True])])
    checks["gate: verified third-party scripts omit notice on verified families while unverified combinations still warn"] = (
        lines_verified == []
        and lines_mixed == ["Notice: MOSS-Image is not verified with third-party scripts, they run on it as they are: Forge Couple"]
        and not feature_gate.is_verified_script("SnapRef", types.SimpleNamespace(name="Flux", verified=False))
    )

    import comfy.model_sampling

    class ToyUnet:
        def __init__(self, calls):
            self.calls, self.function = calls, None
            self.sampling = comfy.model_sampling.ModelSamplingDiscreteFlow()
            self.sampling.set_parameters(shift=5.0, multiplier=1.0)

        def get_model_object(self, name):
            return self.sampling

        def clone(self):
            self.calls.append("clone")
            return ToyUnet(self.calls)

        def set_model_sampler_calc_cond_batch_function(self, function):
            self.function = function

    def with_recipes(requested):
        calls = []
        unet = ToyUnet(calls)
        p = types.SimpleNamespace(recipes=requested)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                result = native_pipeline.recipes(p, moss, unet)
            except ValueError as e:
                result = e
        return unet, result, calls, out.getvalue().splitlines()

    unet, result, calls, lines = with_recipes(None)
    checks["recipes: MOSS-Image gets skip layer guidance by default on a clone of the unet"] = result is not unet and calls == ["clone"] and callable(result.function) and lines == []
    unet, result, calls, lines = with_recipes({"slg": None})
    checks["recipes: slg null in the request turns the default off"] = result is unet and calls == [] and lines == []
    unet, result, calls, lines = with_recipes({"slg": {"single_layers": ""}})
    checks["recipes: request arguments update the default ones, no layers leaves the unet as it is"] = result is unet and calls == []
    unet, result, calls, lines = with_recipes({"style_ref": {}})
    checks["recipes: a recipe the family lacks gives a notice and the default still runs"] = calls == ["clone"] and lines == ["Notice: MOSS-Image has no recipe style_ref: skipped"]
    unet, result, calls, lines = with_recipes({"slg": {"capas_single": "22"}})
    checks["recipes: unknown arguments give a legible error before the recipe runs"] = isinstance(result, ValueError) and "recipe slg" in str(result) and "capas_single" in str(result) and calls == []
    toy = ToyUnet([])
    checks["recipes: a family without an active unet recipe keeps its unet"] = native_pipeline.recipes(types.SimpleNamespace(recipes=None), family["Anima"], toy) is toy and toy.calls == []

    import base64
    import dataclasses
    from PIL import Image
    from modules_forge import family_ui
    from modules_forge.comfy_recipes import edit_model, moss_image

    class RefClip:
        def __init__(self):
            self.seen = []

        def tokenize(self, text, images=[]):
            self.seen.append((text, len(images)))
            return text

        def encode_from_tokens_scheduled(self, text):
            return [[torch.full([1, 2, 4], float(len(text))), {}]]

    class RefVAE:
        def __init__(self):
            self.seen = []

        def encode(self, pixels):
            self.seen.append(pixels)
            return pixels.movedim(-1, 1)[:, :, ::8, ::8] * 2 - 1

    def png(image):
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode()

    refs = [Image.fromarray(numpy.random.RandomState(k).randint(0, 256, (16 + 8 * k, 24, 3), dtype=numpy.uint8)) for k in range(2)]
    loaded = [torch.from_numpy(numpy.array(x).astype(numpy.float32) / 255.0)[None,] for x in refs]

    def edit_conds(fam, requested, images=(refs[0], png(refs[1])), prompt="a cat"):
        clip, vae = RefClip(), RefVAE()
        p = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=fam, forge_objects=types.SimpleNamespace(vae=vae)), recipes=requested, reference_images=list(images), width=32, height=32, extra_generation_params={})
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            scheduled = native_pipeline.conds(p, clip, prompt, "low", 4)
        positive, negative = (prompt_route.flat(x) for x in scheduled)
        return positive, negative, clip, vae, out.getvalue().splitlines()

    positive, negative, clip, vae, lines = edit_conds(moss, None)
    direct = moss_image.text_encode_moss_image_edit(RefClip(), "a cat", "Moss-Image-Edit", {"image_0": loaded[0], "image_1": loaded[1]}, RefVAE())
    checks["edit: MOSS-Image reference images go through TextEncodeMOSSImageEdit by default, PIL and base64 loaded as LoadImage, the text encoder does not see them"] = (
        clip.seen == [("a cat", 0), ("low", 0)] and len(vae.seen) == 4 and all(torch.equal(x, loaded[k % 2]) for k, x in enumerate(vae.seen)) and lines == []
        and all(x[1]["reference_latents_method"] == "index_timestep_zero_text_start" and len(x[1]["reference_latents"]) == 2 for x in positive + negative)
        and torch.equal(positive[0][0], direct[0][0]) and all(torch.equal(a, b) for a, b in zip(positive[0][1]["reference_latents"], direct[0][1]["reference_latents"])))
    positive, negative, clip, vae, lines = edit_conds(moss, {"edit": "ai-toolkit"})
    checks["edit: a bare value in the request is the edit format, ai-toolkit shows the references to the text encoder"] = (
        clip.seen == [("Picture 1: <|vision_start|><|image_pad|><|vision_end|>Picture 2: <|vision_start|><|image_pad|><|vision_end|>a cat", 2), ("Picture 1: <|vision_start|><|image_pad|><|vision_end|>Picture 2: <|vision_start|><|image_pad|><|vision_end|>low", 2)]
        and positive[0][1]["reference_latents_method"] == "index_timestep_zero_isolated" and lines == [])
    positive, negative, clip, vae, lines = edit_conds(moss, None, images=())
    plain = edit_conds(moss, {"edit": None})
    checks["edit: without reference images, or with edit off, the conds are the plain encode, with a notice when images are left out"] = (
        "reference_latents" not in positive[0][1] and vae.seen == [] and lines == [] and "reference_latents" not in plain[0][0][1] and plain[3].seen == []
        and plain[4] == ["Notice: MOSS-Image has no recipe that takes reference images: 2 ignored"])
    lines = edit_conds(dataclasses.replace(families.describe(by_name["Flux"]), text_route="literal"), None)[4]
    checks["edit: a family without a reference recipe leaves the images out with a notice"] = "Notice: Flux.1 has no recipe that takes reference images: 2 ignored" in lines
    latents = [{"samples": torch.full([1, 4, 2, 2], float(k))} for k in range(2)]
    chained = edit_model.reference_latent(edit_model.reference_latent([[torch.zeros([1, 2, 4]), {}]], latents[0]), latents[1])
    reference = dataclasses.replace(family["Anima"], recipes=("reference_latent",))
    positive, negative, clip, vae, lines = edit_conds(reference, {"reference_latent": True})
    checks["reference_latent: ReferenceLatent appends one latent per call, on the plain encode of the positive and the negative"] = (
        [x[0, 0, 0, 0].item() for x in chained[0][1]["reference_latents"]] == [0.0, 1.0] and edit_model.reference_latent(chained, None) is chained
        and clip.seen == [("a cat", 0), ("low", 0)] and len(vae.seen) == 2 and all(len(x[1]["reference_latents"]) == 2 and "reference_latents_method" not in x[1] for x in positive + negative))
    try:
        native_pipeline.chosen(types.SimpleNamespace(recipes={"slg": "22"}), moss)
        bare = False
    except ValueError as e:
        bare = str(e) == "recipe slg: takes true, null or a dictionary of arguments, not '22'"
    checks["recipes: a bare value for a recipe without one gives a legible error"] = bare and native_pipeline.chosen(types.SimpleNamespace(recipes={"edit": "ai-toolkit"}), moss)["edit"] == {"edit_format": "ai-toolkit"}
    slotted = types.SimpleNamespace()
    family_ui.set_reference_images(slotted, None, refs[0], None)
    empty = types.SimpleNamespace()
    family_ui.set_reference_images(empty, None, None, None)
    checks["UI: reference slots shown for a family with a reference recipe, the filled slots reach p in order"] = (
        family_ui.takes_references(moss) and family_ui.takes_references(family["Anima"]) and slotted.reference_images == [refs[0]] and empty.reference_images is None and family_ui.REFERENCE_SLOTS == 3)

    from modules_forge import family_hints
    from modules_forge.comfy_recipes import flux, qwen

    class TemplateClip(RefClip):
        def tokenize(self, text, images=[], llama_template=None):
            self.seen.append((text, [list(x.shape) for x in images], llama_template))
            return text

    edit_template = "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
    picture = "Picture {}: <|vision_start|><|image_pad|><|vision_end|>"
    styles = [Image.fromarray(numpy.random.RandomState(7 + k).randint(0, 256, (48 + 16 * k, 64, 3), dtype=numpy.uint8)) for k in range(2)]
    styles_loaded = [torch.from_numpy(numpy.array(x).astype(numpy.float32) / 255.0)[None,] for x in styles]
    order, originals = [], (qwen.text_encode_qwen_image_edit_plus, flux.flux_kontext_multi_reference_latent_method)

    def spied(tag, function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            order.append(tag)
            return function(*args, **kwargs)
        return wrapped

    def style_conds(requested, images=(styles[0],), prompt="a cat"):
        order.clear()
        clip, vae = TemplateClip(), RefVAE()
        p = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=family["Krea2"], forge_objects=types.SimpleNamespace(vae=vae)), recipes=requested, reference_images=list(images), extra_generation_params={})
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            scheduled = native_pipeline.conds(p, clip, prompt, "low", 4)
        positive, negative = (prompt_route.flat(x) for x in scheduled)
        return positive, negative, clip, vae, out.getvalue().splitlines()

    def style_error(requested, images=(styles[0],)):
        try:
            style_conds(requested, images)
        except ValueError as e:
            return str(e)
        return None

    qwen.text_encode_qwen_image_edit_plus, flux.flux_kontext_multi_reference_latent_method = spied("encode", originals[0]), spied("method", originals[1])
    try:
        positive, negative, clip, vae, lines = style_conds(None)
        first_order = list(order)
        two = style_conds(None, images=(styles[0], png(styles[1])))
        two_order = list(order)
        bare, uxo, off = (style_conds({"style_ref": value})[0] for value in ("index", "uxo/uno", None))
        plain = style_conds(None, images=())
        plain_order = list(order)
        edit_off = style_conds({"qwen_edit_plus": None})
        edit_off_order = list(order)
        errors = [style_error({"style_ref": {"metodo": "index_timestep_zero"}}), style_error({"style_ref": "index_timestep_zer0"}), style_error(None, images=(styles[0],) * 4), style_error({"qwen_edit_plus": {"image1": styles_loaded[0]}})]
    finally:
        qwen.text_encode_qwen_image_edit_plus, flux.flux_kontext_multi_reference_latent_method = originals
    direct = originals[1](originals[0](TemplateClip(), "a cat", RefVAE(), styles_loaded[0]), "index_timestep_zero")
    checks["style reference: Krea2 reference images go through TextEncodeQwenImageEditPlus and then the reference latents method at index_timestep_zero, as edit-estilo.json, for the positive and the negative"] = (
        family_hints.RECIPES["qwen_edit_plus"] == {"function": "qwen.text_encode_qwen_image_edit_plus", "applies_to": "encode"}
        and family_hints.RECIPES["style_ref"] == {"function": "flux.flux_kontext_multi_reference_latent_method", "applies_to": "cond", "value": "reference_latents_method", "choices": {"reference_latents_method": ("offset", "index", "uxo/uno", "index_timestep_zero", "index_timestep_zero_isolated", "index_timestep_zero_text_start")}}
        and first_order == ["encode", "method", "encode", "method"] and lines == []
        and clip.seen == [(picture.format(1) + "a cat", [[1, 333, 443, 3]], edit_template), (picture.format(1) + "low", [[1, 333, 443, 3]], edit_template)]
        and [list(x.shape) for x in vae.seen] == [[1, 888, 1184, 3]] * 2
        and all(sorted(x[1]) == ["reference_latents", "reference_latents_method"] and x[1]["reference_latents_method"] == "index_timestep_zero" and [list(r.shape) for r in x[1]["reference_latents"]] == [[1, 3, 111, 148]] for x in positive + negative)
        and torch.equal(positive[0][0], direct[0][0]) and torch.equal(positive[0][1]["reference_latents"][0], direct[0][1]["reference_latents"][0]) and direct[0][1]["reference_latents_method"] == "index_timestep_zero")
    checks["style reference: two references are image1 and image2 in order, Picture 1 and Picture 2 to the text encoder, one VAE encode each at about 1024x1024 in multiples of 8"] = (
        two_order == ["encode", "method", "encode", "method"] and two[2].seen[0] == (picture.format(1) + picture.format(2) + "a cat", [[1, 333, 443, 3], [1, 384, 384, 3]], edit_template)
        and [list(x.shape) for x in two[3].seen] == [[1, 888, 1184, 3], [1, 1024, 1024, 3]] * 2 and [list(r.shape) for r in two[0][0][1]["reference_latents"]] == [[1, 3, 111, 148], [1, 3, 128, 128]])
    checks["style reference: a bare value is the method, uxo/uno becomes uxo as in the node, null leaves the reference latents with no method, no images is the plain encode, qwen_edit_plus null with images is the plain encode with the notice of the ignored images"] = (
        bare[0][1]["reference_latents_method"] == "index" and uxo[0][1]["reference_latents_method"] == "uxo" and "reference_latents_method" not in off[0][1] and len(off[0][1]["reference_latents"]) == 1
        and plain_order == [] and plain[0][0][1] == {} and plain[2].seen == [("a cat", [], None), ("low", [], None)] and plain[3].seen == [] and plain[4] == []
        and edit_off_order == [] and edit_off[0][0][1] == {} and edit_off[2].seen == plain[2].seen and edit_off[3].seen == [] and edit_off[4] == ["Notice: Krea 2 has no recipe that takes reference images: 1 ignored"])
    checks["style reference: an unknown argument like the metodo of familias.json, a method outside the list of the node, a fourth image and an image the pipeline sets are legible errors"] = errors == [
        "recipe style_ref: got an unexpected keyword argument 'metodo'",
        "recipe style_ref: reference_latents_method takes one of offset, index, uxo/uno, index_timestep_zero, index_timestep_zero_isolated, index_timestep_zero_text_start, not 'index_timestep_zer0'",
        "recipe qwen_edit_plus: got an unexpected keyword argument 'image4'", "recipe qwen_edit_plus: multiple values for argument 'image1'"]
    checks["UI: Krea2 shows the reference slots for its style reference recipes, in every variant"] = all(family_ui.takes_references(family["Krea2"], v) for v in ("turbo", "raw", "None"))

    from modules import infotext_utils, sd_models, sd_text_encoder

    option = types.SimpleNamespace(label="TE: qwen_3_06b_base", te_info=types.SimpleNamespace(filename="/x/qwen_3_06b_base.safetensors"))
    saved = sd_text_encoder.current_text_encoder_option, dict(sd_models.checkpoint_aliases), list(sd_text_encoder.text_encoder_options), dict(shared.opts.data)
    try:
        sd_text_encoder.current_text_encoder_option = option
        shared.opts.data["sd_model_checkpoint"] = "v1-5-pruned-emaonly.safetensors"
        fields = native_pipeline.infotext(types.SimpleNamespace(sd_model=types.SimpleNamespace(family=anima), variant=None))
        sd_models.checkpoint_aliases["anima-base-v1.0 [Anima]"] = object()
        sd_text_encoder.text_encoder_options.append(option)
        native = infotext_utils.parse_generation_parameters("a cat\nNegative prompt: low\nSteps: 2, Sampler: Euler, CFG scale: 4.0, Seed: 1, Size: 64x64, Model hash: bd43b7cffe, Model: anima-base-v1.0, Family: Anima, Text encoder: qwen_3_06b_base.safetensors, Sampling mode: native, VAE: qwen_image_vae.safetensors")
        sd = infotext_utils.parse_generation_parameters("a cat\nSteps: 2, Sampler: Euler, CFG scale: 5.0, Seed: 1, Size: 64x64, Model hash: 6ce0161689, Model: v1-5-pruned-emaonly, VAE: x.safetensors")
        mapped = infotext_utils.create_override_settings_dict([f"{k}: {native[k]}" for k in ("Model hash", "Text encoder", "VAE")])
        sd3 = ["/x/sd3/clip_g.safetensors", "/x/sd3/clip_l.safetensors", "/x/sd3/t5xxl.safetensors"]
        folder = types.SimpleNamespace(label="TE: sd3 (L+G+T5)", te_info=types.SimpleNamespace(filename=sd3[0], filenames=sd3))
        sd_text_encoder.text_encoder_options[:] = [types.SimpleNamespace(label="TE: sd3/clip_g", te_info=types.SimpleNamespace(filename=sd3[0])), folder]
        sd_text_encoder.current_text_encoder_option = folder
        folder_fields = native_pipeline.infotext(types.SimpleNamespace(sd_model=types.SimpleNamespace(family=anima), variant=None))
        folder_native = infotext_utils.parse_generation_parameters(f"a cat\nSteps: 2, Sampler: Euler, CFG scale: 4.0, Seed: 1, Size: 64x64, Model: anima-base-v1.0, Family: Anima, Text encoder: {folder_fields['Text encoder']}, Sampling mode: native")
    finally:
        sd_text_encoder.current_text_encoder_option = saved[0]
        sd_models.checkpoint_aliases.clear()
        sd_models.checkpoint_aliases.update(saved[1])
        sd_text_encoder.text_encoder_options[:] = saved[2]
        shared.opts.data.clear()
        shared.opts.data.update(saved[3])
    checks["infotext: family class, text encoder file and sampling mode for native families"] = fields == {"Family": "Anima", "Variant": None, "Text encoder": "qwen_3_06b_base.safetensors", "Sampling mode": "native"}
    checks["paste back: the checkpoint by title with the class suffix, the text encoder by file and the VAE map to their settings"] = mapped == {"sd_model_checkpoint": "anima-base-v1.0 [Anima]", "sd_text_encoder": "TE: qwen_3_06b_base", "sd_vae": "qwen_image_vae.safetensors"}
    checks["paste back: an SD infotext keeps its model hash and has no text encoder"] = sd["Model hash"] == "6ce0161689" and "Text encoder" not in sd
    checks["infotext: a text encoder folder writes all of its files and pastes back as the folder, not as the single file of its first part"] = folder_fields["Text encoder"] == "clip_g.safetensors+clip_l.safetensors+t5xxl.safetensors" and folder_native["Text encoder"] == "TE: sd3 (L+G+T5)"

    import comfy.model_base
    import comfy.model_patcher
    import comfy.samplers
    from modules_forge import sampling_host, sampling_link

    markers = {"neg": -1.0}

    class ToyEncoder:
        def tokenize(self, text):
            return text

        def encode_from_tokens_scheduled(self, text):
            return [[torch.full([1, 2, 4], markers.setdefault(text, float(len(markers)))), {}]]

    def a1111_part(scheduled, step):
        return next(k for k, (end, _) in enumerate(scheduled) if step <= end)

    def active(extra, sigma):
        return comfy.samplers.get_area_and_mult(dict(extra, model_conds={}, uuid=None), torch.zeros([1, 1, 1, 1]), sigma.reshape(1)) is not None

    anima_sampling = comfy.model_base.model_sampling(by_name["Anima"]({}), comfy.model_base.ModelType.FLOW)
    editing = ("[cat:dog:4]", "[cat|dog]", "[cat:dog:0.4]", "[a:b:2][c:d:6]", "[cat:cat:4]")
    seen = []
    for sampler in ("euler", "dpmpp_2m", "er_sde"):
        for scheduler in ("simple", "karras"):
            sigmas = sampling_link.native_sigmas(anima_sampling, scheduler, 8, sampler=sampler)
            for prompt in editing:
                scheduled = prompt_route.encode_schedule(ToyEncoder(), "weighted", prompt, 8)
                prompt_route.set_ranges(scheduled, sigmas)
                for step in range(8):
                    on = [k for k, (_, entries) in enumerate(scheduled) for _, extra in entries if active(extra, sigmas[step])]
                    seen.append(on == [a1111_part(scheduled, step)])
    checks["prompt editing and alternation: at every step of Euler, DPM++ 2M and ER SDE with simple and karras only the part A1111 picks is active"] = len(seen) == 3 * 2 * len(editing) * 8 and all(seen)
    single = prompt_route.encode_schedule(ToyEncoder(), "weighted", "cat", 8)
    prompt_route.set_ranges(single, sigmas)
    checks["a prompt without editing keeps one cond without range keys, the literal route keeps editing as text"] = len(single) == 1 and single[0][1][0][1] == {} and prompt_route.schedule("literal", "[cat:dog:4]", 8) == [[8, "[cat:dog:4]"]]

    calls, areas = [], []

    class ToyDiT(torch.nn.Module):
        dtype = torch.float32

        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.5))

        def forward(self, x, t, context=None, **kwargs):
            calls.append((t.tolist(), context[:, 0, 0].tolist()))
            return x * self.scale + context[:, 0, 0].reshape(-1, *[1] * (x.ndim - 1))

    def toy_unet():
        model = comfy.model_base.BaseModel(by_name["Anima"]({"disable_unet_model_creation": True}), comfy.model_base.ModelType.FLOW, device=torch.device("cpu"))
        model.diffusion_model = ToyDiT()
        return comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))

    original = comfy.samplers.get_area_and_mult

    def spy(conds, x_in, timestep_in):
        areas.append({k: conds[k] for k in ("timestep_start", "timestep_end") if k in conds})
        return original(conds, x_in, timestep_in)

    def sample(prompt, sampler):
        unet = toy_unet()
        sigmas = sampling_link.native_sigmas(unet.get_model_object("model_sampling"), "simple", 8, sampler=sampler)
        scheduled = [prompt_route.encode_schedule(ToyEncoder(), "weighted", text, 8) for text in (prompt, "neg")]
        for x in scheduled:
            prompt_route.set_ranges(x, sigmas)
        ranges = [{k: v for k, v in extra.items() if k.startswith("timestep")} for x in scheduled for _, entries in x for _, extra in entries]
        calls.clear()
        areas.clear()
        samples = sampling_host.sample_native(unet, *(prompt_route.flat([x]) for x in scheduled), torch.zeros([1, 16, 1, 4, 4]), seed=12345, sampler=sampler, steps=8, sigmas=sigmas, cfg=4.0)
        return samples, scheduled[0], ranges

    comfy.samplers.get_area_and_mult = spy
    try:
        steps_ok, keys_ok = [], []
        for sampler in ("euler", "dpmpp_2m", "er_sde"):
            for prompt in ("[cat:dog:4]", "[cat|dog]"):
                samples, scheduled, ranges = sample(prompt, sampler)
                keys_ok.append(len(areas) == 8 * len(ranges) and all(seen in ranges for seen in areas) and sum(map(bool, ranges)) == len(scheduled))
                parts = [scheduled[a1111_part(scheduled, i)][1][0][0][0, 0, 0].item() for i in range(8)]
                steps_ok.append([sorted(c) for _, c in calls] == [sorted([v, -1.0]) for v in parts])
        twin = sample("[cat:cat:4]", "euler")[0]
        plain = sample("cat", "euler")[0]
    finally:
        comfy.samplers.get_area_and_mult = original
    checks["toy model in CPU: timestep_start and timestep_end reach get_area_and_mult as set, every step sees its part (Euler, DPM++ 2M, ER SDE)"] = all(keys_ok) and all(steps_ok) and len(steps_ok) == 6
    checks["toy model in CPU: two parts with the same text give the same latent as one plain prompt"] = torch.equal(twin, plain)

    parts = prompt_route.encode_prompt(ToyEncoder(), "weighted", "cat AND [dog:fox:4]:0.6", 8)
    checks["AND: one schedule per part with strength w_i on every part of its editing, no strength without AND"] = (
        [[extra.get("strength") for _, extra in prompt_route.flat([x])] for x in parts] == [[1.0], [0.6, 0.6]]
        and [extra for _, extra in prompt_route.flat(prompt_route.encode_prompt(ToyEncoder(), "weighted", "[cat:dog:4]", 8))] == [{}, {}])
    clip = types.SimpleNamespace(seen=[])
    clip.tokenize = lambda text: clip.seen.append(text) or text
    clip.encode_from_tokens_scheduled = lambda text: [[torch.zeros([1, 2, 4]), {}]]
    rejected = prompt_route.encode_prompt(clip, "literal", "a AND b:-1", 8)
    clip.seen.clear()
    literal = prompt_route.encode_prompt(clip, "literal", "x AND [y:z:4]:0.5", 8)
    checks["AND: weights adding up to 0 or less leave the prompt as one text, the literal route takes each part as written"] = (
        len(rejected) == 1 and prompt_route.flat(rejected)[0][1] == {} and clip.seen == ["x", " [y:z:4]"] and [len(x) for x in literal] == [1, 1])

    results = []

    def spy_cfg(model, cond_pred, uncond_pred, cond_scale, x, timestep, **kwargs):
        result = original_cfg(model, cond_pred, uncond_pred, cond_scale, x, timestep, **kwargs)
        results.append((x.double(), float(timestep[0]), uncond_pred.double(), cond_scale, result.double()))
        return result

    def sample_and(prompt, cfg, cfg_function=None):
        unet = toy_unet()
        if cfg_function is not None:
            unet.set_model_sampler_cfg_function(cfg_function)
        sigmas = sampling_link.native_sigmas(unet.get_model_object("model_sampling"), "simple", 8, sampler="euler")
        scheduled = [prompt_route.encode_prompt(ToyEncoder(), "weighted", prompt, 8), [prompt_route.encode_schedule(ToyEncoder(), "weighted", "neg", 8)]]
        for x in scheduled[0] + scheduled[1]:
            prompt_route.set_ranges(x, sigmas)
        p = types.SimpleNamespace(prompts=[prompt], cfg_scale=cfg)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            unet = native_pipeline.composable(p, family["Anima"], unet, scheduled[0], cfg)
        results.clear()
        sampling_host.sample_native(unet, *(prompt_route.flat(x) for x in scheduled), torch.zeros([1, 16, 1, 4, 4]), seed=12345, sampler="euler", steps=8, sigmas=sigmas, cfg=cfg)
        expected = []
        for step, (x, sigma, uncond, _, _) in enumerate(results):
            preds = [(x - sigma * (0.5 * x + s[a1111_part(s, step)][1][0][0][0, 0, 0].item()), s[0][1][0][1]["strength"]) for s in scheduled[0]]
            total = sum(w for _, w in preds)
            expected.append((uncond + cfg * sum(w * (e - uncond) for e, w in preds), sum(w * e for e, w in preds) / total))
        return expected, out.getvalue().splitlines()

    original_cfg = comfy.samplers.cfg_function
    comfy.samplers.cfg_function = spy_cfg
    try:
        formula, lines = sample_and("cat AND [dog:fox:4]:0.6", 4.0)
        a1111 = len(results) == 8 and all(torch.allclose(r[4], f, rtol=1e-5, atol=1e-5) for r, (f, _) in zip(results, formula)) and lines == []
        uncond_ok = all(torch.allclose(r[2], r[0] - r[1] * (0.5 * r[0] - 1.0), rtol=1e-5, atol=1e-5) for r in results)
        mean, mean_lines = sample_and("cat AND [dog:fox:4]:0.6", 1.0)
        cfg1 = len(results) == 8 and all(torch.allclose(r[4], m, rtol=1e-5, atol=1e-5) for r, (_, m) in zip(results, mean))
        _, unit_lines = sample_and("cat:0.4 AND dog:0.6", 1.0)
        function, function_lines = sample_and("cat AND dog:0.6", 4.0, cfg_function=lambda args: args["cond"])
        cfg_fn = all(torch.allclose(r[4], m, rtol=1e-5, atol=1e-5) for r, (_, m) in zip(results, function))
    finally:
        comfy.samplers.cfg_function = original_cfg
    checks["toy model in CPU: with AND the output is uncond + cfg * sum w_i (e_i - uncond), counting only the active part of an edited prompt"] = a1111 and uncond_ok
    checks["toy model in CPU: at CFG 1 with weights not adding up to 1 the output is the weighted mean, with a notice"] = cfg1 and mean_lines == ["Notice: Anima averages the AND parts by their weights at CFG 1, which leaves the negative prompt out: the weights add up to 1.6"] and unit_lines == []
    checks["toy model in CPU: a CFG function on the model gets the weighted mean, with a notice"] = cfg_fn and function_lines == ["Notice: Anima averages the AND parts by their weights: a CFG function replaces the A1111 formula"]

    from modules import sd_samplers, sd_schedulers
    from modules_forge.comfy_recipes import model_advanced

    offered, offered_schedulers = native_pipeline.samplers(), native_pipeline.schedulers()
    checks["samplers offered to native families: every one reaches a ComfyUI sampler or a reForge one ComfyUI does not have, the A1111 timestep samplers do not appear, LCM does as ComfyUI's lcm"] = (
        all(native_pipeline.sampler_name(x) in comfy.samplers.SAMPLER_NAMES or native_pipeline.sampler_name(x) in sampling_host.NATIVE_EXTRA_SAMPLERS for x in offered)
        and not {"DDIM", "PLMS", "UniPC", "Restart", "Euler Dy"} & set(offered) and {"Euler", "Euler a", "ER SDE", "DPM++ 2M", "Heun", "RES Multistep", "LCM"} <= set(offered)
        and native_pipeline.sampler_name("LCM") == "lcm")
    checks["native schedulers include Flux2 and FlowMatch, Automatic remains normal"] = (
        offered_schedulers == ["Automatic", "Karras", "Exponential", "SGM Uniform", "KL Optimal", "Simple", "Normal", "DDIM", "Beta", "Linear Quadratic", "Flux2", "FlowMatch"]
        and set(comfy.samplers.SCHEDULER_NAMES) <= {native_pipeline.scheduler_name(x) for x in offered_schedulers}
    )
    known = []
    for x in sd_schedulers.schedulers:
        try:
            sampling_link.native_sigmas(anima_sampling, native_pipeline.scheduler_name(x.name), 8)
            known.append(x.label)
        except ValueError:
            pass
    checks["native_sigmas takes exactly the offered schedulers"] = known == offered_schedulers
    lq_comfy = sampling_link.native_sigmas(anima_sampling, "linear_quadratic", 8)
    lq_classic = sd_schedulers.linear_quadratic_scheduler(8, float(anima_sampling.sigma_min), float(anima_sampling.sigma_max))
    kl_comfy = sampling_link.native_sigmas(anima_sampling, "kl_optimal", 8)
    kl_classic = sd_schedulers.kl_optimal(8, float(anima_sampling.sigma_min), float(anima_sampling.sigma_max), "cpu")
    from modules_forge import schedulers_extra
    kl_extra = schedulers_extra.get_sigmas_kl_optimal(anima_sampling, 8, "cpu")
    checks["Linear Quadratic and KL Optimal match ComfyUI sigmas on classic and alter routes"] = (
        torch.allclose(lq_classic, lq_comfy, atol=1e-6)
        and torch.allclose(kl_classic, kl_comfy, atol=1e-6)
        and torch.allclose(kl_extra, kl_comfy, atol=1e-6)
        and float(kl_classic[-1]) == 0.0 and float(kl_extra[-1]) == 0.0
        and sd_samplers.get_sampler_and_scheduler("AB3", "Linear Quadratic") == ("AB3", "Linear Quadratic")
    )

    def cpu_unet(name, model_type=comfy.model_base.ModelType.FLOW, settings=None):
        config = by_name[name]({"disable_unet_model_creation": True})
        if settings is not None:
            config.sampling_settings = dict(config.sampling_settings, **settings)
        model = comfy.model_base.BaseModel(config, model_type, device=torch.device("cpu"))
        model.diffusion_model = ToyDiT()
        return comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))

    class LatentVAE:
        def __init__(self):
            self.calls = []

        def decode(self, latent):
            self.calls.append(("decode", list(latent.shape)))
            return latent[:, :3].movedim(1, -1).clamp(-1, 1) * 0.5 + 0.5

        def encode(self, pixels):
            self.calls.append(("encode", list(pixels.shape), pixels.device.type, pixels.dtype, pixels.is_contiguous()))
            pooled = torch.nn.functional.avg_pool2d(pixels.movedim(-1, 1) * 2 - 1, 8)
            return pooled.repeat(1, 6, 1, 1)[:, :16].unsqueeze(2)

    def toy_p(prompts, negatives=None, name="Anima", **fields):
        objects = types.SimpleNamespace(unet=cpu_unet(name), clip=ToyEncoder(), vae=LatentVAE())
        p = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=dataclasses.replace(family[name]), forge_objects=objects), prompts=list(prompts),
                                  negative_prompts=list(negatives or ["neg"] * len(prompts)), seeds=[12345 + i for i in range(len(prompts))], steps=4, cfg_scale=4.0,
                                  sampler_name="Euler", scheduler="Simple", batch_size=len(prompts), width=32, height=32, scripts=None, extra_generation_params={},
                                  recipes=None, shift=None, frames=None)
        for key, value in fields.items():
            setattr(p, key, value)
        return p

    def toy_generate(p):
        calls.clear()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            images = native_pipeline.generate(p)
        return images, [round(c[0][0], 6) for c in calls], out.getvalue().splitlines()

    original_calculate = comfy.samplers.calculate_sigmas
    seen_schedulers, refused = [], []

    def spy_calculate(model_sampling, scheduler, steps):
        seen_schedulers.append(scheduler)
        return original_calculate(model_sampling, scheduler, steps)

    comfy.samplers.calculate_sigmas = spy_calculate
    try:
        for scheduler in [x.label for x in sd_schedulers.schedulers if x.label not in offered_schedulers]:
            try:
                toy_generate(toy_p(["cat"], scheduler=scheduler))
            except ValueError as e:
                refused.append(str(e) == f"Schedule type {scheduler} is not available for Anima: native sampling takes the ComfyUI schedulers")
        for sampler in ("DDIM", "PLMS", "UniPC", "Restart"):
            try:
                toy_generate(toy_p(["cat"], sampler_name=sampler))
            except ValueError as e:
                refused.append(str(e) == f"Sampler {sampler} is not available for Anima: native sampling takes the ComfyUI samplers")
    finally:
        comfy.samplers.calculate_sigmas = original_calculate
    checks["toy generate: an A1111-only scheduler or sampler stops with a legible error and never reaches calculate_sigmas"] = len(refused) == len(sd_schedulers.schedulers) - len(offered_schedulers) + 4 and all(refused) and seen_schedulers == []
    native_model = types.SimpleNamespace(is_sdxl=False, family=family["Anima"])
    try:
        sd_samplers.create_sampler("DDIM", native_model)
        filtered = False
    except Exception as e:
        filtered = str(e) == "Sampler DDIM is not supported for Anima"
    checks["create_sampler: a sampler not offered to a native family is refused like no_sdxl"] = filtered

    def class_sampling(name, model_type, **settings):
        config = by_name[name]({})
        config.sampling_settings = dict(config.sampling_settings, **settings)
        return comfy.model_base.model_sampling(config, model_type)

    shift_ok = []
    for name, value in (("Anima", 5.0), ("Anima", 1.5), ("MOSSImage", 3.0), ("MOSSImage", 7.0)):
        unet = cpu_unet(name)
        p = types.SimpleNamespace(shift=value, extra_generation_params={}, width=512, height=512)
        ms = native_pipeline.shift(p, family[name], unet).get_model_object("model_sampling")
        ref = class_sampling(name, comfy.model_base.ModelType.FLOW, shift=value)
        grid = sampling_link.native_sigmas(ref, "simple", 8)[:-1]
        shift_ok.append(ms.multiplier == ref.multiplier == 1.0 and torch.equal(ms.sigmas, ref.sigmas) and torch.equal(ms.timestep(grid), ref.timestep(grid))
                        and torch.equal(sampling_link.native_sigmas(ms, "simple", 8), sampling_link.native_sigmas(ref, "simple", 8)) and p.extra_generation_params == {"Shift": value})
    checks["shift: on Anima and MOSS-Image the sigmas and timestep(sigma) equal the class model_sampling with the same shift, multiplier 1.0 kept"] = all(shift_ok)
    unet = cpu_unet("Anima")
    wrong = model_advanced.model_sampling_sd3(unet, 5.0).get_model_object("model_sampling")
    grid = sampling_link.native_sigmas(wrong, "simple", 8)[:-1]
    checks["control: the recipe with its default multiplier 1000 keeps the sigmas and scales timestep(sigma) by 1000"] = torch.equal(wrong.timestep(grid), grid * 1000) and torch.equal(grid, sampling_link.native_sigmas(class_sampling("Anima", comfy.model_base.ModelType.FLOW, shift=5.0), "simple", 8)[:-1])
    same = [native_pipeline.shift(types.SimpleNamespace(shift=value, extra_generation_params={}), family["Anima"], unet) is unet for value in (None, 3.0, 3)]
    checks["shift: none or the class shift leaves the unet as it is"] = all(same)
    unet = cpu_unet("Krea2", comfy.model_base.ModelType.FLUX)
    p = types.SimpleNamespace(shift=1.3, extra_generation_params={}, width=1024, height=768)
    ms = native_pipeline.shift(p, family["Krea2"], unet).get_model_object("model_sampling")
    ref = class_sampling("Krea2", comfy.model_base.ModelType.FLUX, shift=1.3)
    checks["mu: on a flux model_sampling the value is the mu of ModelSamplingFlux with max and base shift equal"] = isinstance(ms, comfy.model_sampling.ModelSamplingFlux) and ms.shift == 1.3 and torch.equal(ms.sigmas, ref.sigmas) and p.extra_generation_params == {"Mu": 1.3}

    from modules_forge import family_controls

    krea2 = family["Krea2"]
    raw_mu = krea2.variants["raw"]["mu_by_resolution"]
    checks["Krea2 hints: KREA2 text encoder type, literal route, sides of 16, Turbo 8 steps at CFG 1 with mu 1.15, Raw 52 steps at CFG 4.5 with the mu of upstream by resolution, euler simple"] = (
        (role_loader.clip_type(krea2), krea2.te_expected, krea2.text_route, krea2.size_multiple) == (comfy.sd.CLIPType.KREA2, "krea2.te", "literal", 16)
        and krea2.defaults == {"steps": 8, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "recipes": {"qwen_edit_plus": {}, "style_ref": {"reference_latents_method": "index_timestep_zero"}}} and krea2.variants["turbo"] == {"match": "turbo", "defaults": {"steps": 8, "cfg": 1.0, "shift": 1.15}}
        and krea2.variants["raw"]["defaults"] == {"steps": 52, "cfg": 4.5} and raw_mu == {"mu_min": 0.5, "mu_max": 1.15, "x1": 256, "x2": 6400})
    checks["mu by resolution: Raw at 1024x1024 is 0.90625, at 512x512 the 0.58125 of the t2i-raw-bf16 graph, 0.5 and 1.15 at the 256 and 1280 px ends"] = [native_pipeline.resolution_mu(raw_mu, s, s) for s in (1024, 512, 256, 1280)] == [0.90625, 0.58125, 0.5, 1.15]
    unet = cpu_unet("Krea2", comfy.model_base.ModelType.FLUX)

    def krea2_shift(variant, **fields):
        p = types.SimpleNamespace(**dict(dict(shift=None, mu_by_resolution=None, extra_generation_params={}, width=1024, height=1024), **fields))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ms = native_pipeline.shift(p, krea2, unet, variant).get_model_object("model_sampling")
        return ms, p.extra_generation_params, out.getvalue().splitlines()

    ms, info, lines = krea2_shift("raw", width=512, height=512)
    node = model_advanced.model_sampling_flux(unet, 0.58125, 0.58125, 512, 512).get_model_object("model_sampling")
    ref = class_sampling("Krea2", comfy.model_base.ModelType.FLUX, shift=0.58125)
    checks["mu by resolution: Raw at 512x512 is ModelSamplingFlux of the graph with max_shift = base_shift = 0.58125, shift equal to mu, the same sigmas and timesteps, Mu in the infotext"] = (
        isinstance(ms, comfy.model_sampling.ModelSamplingFlux) and ms.shift == node.shift == ref.shift == 0.58125 and torch.equal(ms.sigmas, node.sigmas) and torch.equal(ms.sigmas, ref.sigmas)
        and torch.equal(sampling_link.native_sigmas(ms, "simple", 12), sampling_link.native_sigmas(node, "simple", 12)) and torch.equal(ms.timestep(ms.sigmas), node.timestep(node.sigmas)) and info == {"Mu": 0.58125} and lines == [])
    switched = [krea2_shift(*args, **fields) for args, fields in (
        (("raw",), {}), (("raw",), {"mu_by_resolution": False}), (("raw",), {"shift": 1.15}), (("raw",), {"shift": 0.7}), (("raw",), {"shift": 0.7, "mu_by_resolution": False}),
        (("turbo",), {}), (("turbo",), {"mu_by_resolution": True}), (("turbo",), {"shift": 1.3}), (("None",), {}), ((None,), {"mu_by_resolution": True}))]
    checks["mu by resolution: on by default for Raw, off by the request, over the shift with a notice unless it is the class one, Turbo and no variant keep 1.15 with a notice when asked"] = [(ms.shift, info, lines) for ms, info, lines in switched] == [
        (0.90625, {"Mu": 0.90625}, []), (1.15, {}, []), (0.90625, {"Mu": 0.90625}, []),
        (0.90625, {"Mu": 0.90625}, ["Notice: Krea 2 takes its mu from the image size, 0.90625 at 1024x1024: the shift 0.7 does not apply"]), (0.7, {"Mu": 0.7}, []),
        (1.15, {}, []), (1.15, {}, ["Notice: Krea 2 takes no mu by resolution with this model: mu_by_resolution does not apply"]), (1.3, {"Mu": 1.3}, []), (1.15, {}, []),
        (1.15, {}, ["Notice: Krea 2 takes no mu by resolution with this model: mu_by_resolution does not apply"])]
    names = {name: family_controls.detect_variant(krea2, f"/x/{name}.safetensors") for name in ("krea2_turbo_nvfp4", "krea2_turbo_bf16", "krea2_raw_bf16", "krea2_other")}

    def krea2_generate(**fields):
        p = toy_p(["cat"], name="Krea2", **fields)
        p.sd_model.forge_objects.unet = cpu_unet("Krea2", comfy.model_base.ModelType.FLUX)
        p.sd_model.sd_checkpoint_info = types.SimpleNamespace(filename="/x/krea2_raw_bf16.safetensors")
        return p, toy_generate(p)[1]

    def flux_sigmas(mu):
        return [round(float(s), 6) for s in sampling_link.native_sigmas(class_sampling("Krea2", comfy.model_base.ModelType.FLUX, shift=mu), "simple", 4)[:-1]]

    named, named_seen = krea2_generate()
    raw_seen, turbo_seen, off_seen = (krea2_generate(**fields)[1] for fields in ({"variant": "raw"}, {"variant": "turbo"}, {"mu_by_resolution": False}))
    checks["Krea2 variant by the DiT name with the request variant over it: a raw DiT samples at its mu by resolution, Turbo and mu_by_resolution false at 1.15"] = (
        names == {"krea2_turbo_nvfp4": "turbo", "krea2_turbo_bf16": "turbo", "krea2_raw_bf16": "raw", "krea2_other": "None"}
        and named_seen == raw_seen == flux_sigmas(native_pipeline.resolution_mu(raw_mu, 32, 32)) and named.extra_generation_params["Mu"] == native_pipeline.resolution_mu(raw_mu, 32, 32)
        and turbo_seen == off_seen == flux_sigmas(1.15) and turbo_seen != raw_seen)
    recipe_lora = krea2.variants["raw"]["recipe_lora"]
    lora_p, lora_seen = krea2_generate(steps=8, cfg_scale=1.0, mu_by_resolution=recipe_lora["defaults"]["mu_by_resolution"])
    checks["Krea2 turbo LoRA: Raw declares it as a recipe LoRA with the Turbo defaults and mu by resolution off, data that nothing reads, and a request on a raw DiT that sends those defaults samples at 8 steps, CFG 1 and the class mu 1.15 as lora-turbo-sobre-raw.json"] = (
        recipe_lora == {"name": "krea2_turbo_lora_rank_64_bf16", "strength": 1.0, "defaults": {"steps": 8, "cfg": 1.0, "shift": 1.15, "mu_by_resolution": False}}
        and recipe_lora["defaults"] == dict(krea2.variants["turbo"]["defaults"], mu_by_resolution=False) and "recipe_lora" not in krea2.variants["turbo"]
        and lora_seen == [round(float(s), 6) for s in sampling_link.native_sigmas(class_sampling("Krea2", comfy.model_base.ModelType.FLUX, shift=1.15), "simple", 8)[:-1]]
        and "Mu" not in lora_p.extra_generation_params and lora_p.sd_model.forge_objects.unet.get_model_object("model_sampling").shift == 1.15)

    def ams(shift):
        def process_before_every_sampling(p, **kwargs):
            p.sd_model.forge_objects.unet = model_advanced.model_sampling_aura_flow(p.sd_model.forge_objects.unet, shift)
        return types.SimpleNamespace(process_before_every_sampling=process_before_every_sampling)

    def sigmas_of(name, value):
        return [round(float(s), 6) for s in sampling_link.native_sigmas(class_sampling(name, comfy.model_base.ModelType.FLOW, shift=value), "simple", 4)[:-1]]

    _, plain, _ = toy_generate(toy_p(["cat"]))
    _, shifted, _ = toy_generate(toy_p(["cat"], shift=5.0))
    p = toy_p(["cat"], shift=5.0, scripts=ams(2.0))
    _, overridden, _ = toy_generate(p)
    checks["toy generate: the timesteps the model sees follow the class shift, the requested shift, and AMS over the requested shift"] = plain == sigmas_of("Anima", 3.0) and shifted == sigmas_of("Anima", 5.0) and overridden == sigmas_of("Anima", 2.0) and p.extra_generation_params.get("Shift") == 5.0

    vae = LatentVAE()
    pixels = torch.rand([2, 3, 32, 32])
    both = native_pipeline.encode(vae, pixels)
    alone = torch.cat([native_pipeline.encode(vae, pixels[i:i + 1]) for i in range(2)])
    checks["img2img: the encode of a batch of 2 equals two single encodes, one VAE call per image with [1, H, W, 3] float32 contiguous on the CPU like LoadImage"] = torch.equal(both, alone) and list(both.shape) == [2, 16, 1, 4, 4] and vae.calls == [("encode", [1, 32, 32, 3], "cpu", torch.float32, True)] * 4
    p = toy_p(["cat"], resize_mode=3, width=64, height=48)
    p.sd_model.forge_objects.vae = vae
    stretched = native_pipeline.init_latent(p, pixels[:1])
    checks["img2img: the latent upscale resize mode scales the latent by the descriptor ratio"] = torch.equal(stretched, comfy.utils.common_upscale(both[:1], 8, 6, "bilinear", "disabled")) and list(stretched.shape) == [1, 16, 1, 6, 8]
    init = native_pipeline.encode(vae, pixels)
    p = toy_p(["cat", "cat"], init_latent=init, denoising_strength=0.6)
    out, seen, _ = toy_generate(p)
    full_pin = comfy.samplers.KSampler(cpu_unet("Anima"), steps=4, device="cpu", sampler="euler", scheduler="simple", denoise=1.0).sigmas
    sliced_pin = full_pin[4 - int(0.6 * 4) - 1:]
    direct_unet = cpu_unet("Anima")
    scheduled = [prompt_route.encode_prompt(ToyEncoder(), "weighted", "cat", 4), [prompt_route.encode_schedule(ToyEncoder(), "weighted", "neg", 4)]]
    direct_sliced = sampling_host.sample_native(direct_unet, *(prompt_route.flat(x) for x in scheduled), init, seed=12345, sampler="euler", steps=4, sigmas=sliced_pin, cfg=4.0)
    checks["toy generate img2img: default img2img_fix_steps=False slices the requested step schedule like A1111"] = (
        seen == [round(float(s), 6) for s in sliced_pin[:-1] for _ in range(2)] and len(seen) == 6
        and torch.equal(out[0], native_pipeline.images(types.SimpleNamespace(), native_pipeline.decode(LatentVAE(), direct_sliced))[0]))

    p_fix = toy_p(["cat", "cat"], init_latent=init, denoising_strength=0.6, override_settings={"img2img_fix_steps": True})
    out_fix, seen_fix, _ = toy_generate(p_fix)
    pin = comfy.samplers.KSampler(cpu_unet("Anima"), steps=4, device="cpu", sampler="euler", scheduler="simple", denoise=0.6).sigmas
    direct_fix = sampling_host.sample_native(cpu_unet("Anima"), *(prompt_route.flat(x) for x in scheduled), init, seed=12345, sampler="euler", steps=4, sigmas=pin, cfg=4.0)
    checks["toy generate img2img: img2img_fix_steps=True matches the pin's KSampler with exact steps and denoise"] = (
        seen_fix == [round(float(s), 6) for s in pin[:-1] for _ in range(2)] and len(seen_fix) == 8
        and torch.equal(out_fix[0], native_pipeline.images(types.SimpleNamespace(), native_pipeline.decode(LatentVAE(), direct_fix))[0]))

    anima_ms4 = class_sampling("Anima", comfy.model_base.ModelType.FLOW, shift=4.0)
    p_anima_i2i = types.SimpleNamespace(override_settings={})
    p_anima_fix = types.SimpleNamespace(override_settings={"img2img_fix_steps": True})
    sig_default = sampling_link.native_sigmas(anima_ms4, "normal", 24, 0.12, sampler="euler", p=p_anima_i2i, hires=False)
    sig_fixed = sampling_link.native_sigmas(anima_ms4, "normal", 24, 0.12, sampler="euler", p=p_anima_fix, hires=False)
    sig_hires = sampling_link.native_sigmas(anima_ms4, "normal", 24, 0.12, sampler="euler", p=p_anima_i2i, hires=True)
    sig_direct = sampling_link.native_sigmas(anima_ms4, "normal", 24, 0.12, sampler="euler")
    checks["native_sigmas: Anima 24 steps @ 0.12 denoise runs 3 sliced steps by default and 24 exact steps for fix_steps, hires, or p=None"] = (
        len(sig_default) == 4 and abs(float(sig_default[0]) - 0.28494) < 1e-3
        and len(sig_fixed) == 25 and abs(float(sig_fixed[0]) - 0.35100) < 1e-3
        and torch.equal(sig_hires, sig_fixed) and torch.equal(sig_direct, sig_fixed))

    import comfy.sampler_helpers
    from PIL import Image

    mask = Image.new("L", (32, 32), 0)
    mask.paste(255, (0, 0, 16, 32))
    m = native_pipeline.noise_mask(mask)
    prepared = [comfy.sampler_helpers.prepare_mask(m, shape, "cpu") for shape in ([1, 16, 1, 4, 4], [2, 128, 2, 2])]
    checks["inpaint: the mask is the [-1, 1, H, W] tensor of LoadImageMask and SetLatentNoiseMask, the pin scales it to a 5D latent with T = 1 and to a 4D one"] = (
        list(m.shape) == [1, 1, 32, 32] and torch.equal(m[0, 0], torch.from_numpy(numpy.array(mask, dtype=numpy.float32) / 255.0))
        and [list(x.shape) for x in prepared] == [[1, 16, 1, 4, 4], [2, 128, 2, 2]]
        and torch.equal(prepared[0][..., :2], torch.ones([1, 16, 1, 4, 2])) and torch.equal(prepared[0][..., 2:], torch.zeros([1, 16, 1, 4, 2])) and torch.equal(prepared[1][..., :1], torch.ones([2, 128, 2, 1])))
    p = toy_p(["cat"], resize_mode=0, inpainting_fill=2)
    p.sd_model.forge_objects.vae = vae
    lines = io.StringIO()
    with contextlib.redirect_stdout(lines):
        native_pipeline.init_latent(p, pixels[:1], mask)
        native_pipeline.init_latent(p, pixels[:1], None)
    checks["inpaint: the mask goes to p.denoise_mask, without a mask it is None, latent noise and latent nothing give a notice"] = p.denoise_mask is None and lines.getvalue().splitlines() == ["Notice: Anima keeps the original masked content: latent noise and latent nothing do not apply"]
    p = toy_p(["cat"], init_latent=init[:1], denoising_strength=0.6, denoise_mask=m)
    out, _, _ = toy_generate(p)
    kept = native_pipeline.images(types.SimpleNamespace(), native_pipeline.decode(LatentVAE(), init[:1]))[0]
    checks["toy generate inpaint: the unmasked half keeps the init latent through the pin's denoise mask, the masked half is sampled"] = torch.allclose(out[0][..., 2:], kept[..., 2:], atol=1e-5) and not torch.allclose(out[0][..., :2], kept[..., :2], atol=1e-2)

    from modules import shared as webui_shared

    def hires_p(name, width, height, upscaler="Latent", **fields):
        p = toy_p(["cat"], name=name, enable_hr=True, hr_upscale_to_x=width, hr_upscale_to_y=height, truncate_x=0, truncate_y=0, hr_upscaler=upscaler,
                  latent_scale_mode=webui_shared.latent_upscale_modes.get(upscaler), hr_second_pass_steps=3, hr_cfg=0.0, hr_prompts=["cat"], hr_negative_prompts=["neg"],
                  hr_sampler_name=None, hr_scheduler=None, denoising_strength=0.5)
        for key, value in fields.items():
            setattr(p, key, value)
        return p

    lat5, lat4 = torch.randn([2, 16, 1, 8, 8]), torch.randn([1, 128, 4, 4])
    lines = io.StringIO()
    with contextlib.redirect_stdout(lines):
        up5 = native_pipeline.upscale(hires_p("Anima", 96, 96), family["Anima"], None, lat5)
        up4 = native_pipeline.upscale(hires_p("MOSSImage", 96, 96), family["MOSSImage"], None, lat4)
        anti = native_pipeline.upscale(hires_p("Anima", 96, 96, "Latent (bicubic antialiased)"), family["Anima"], None, lat5)
        p = hires_p("Anima", 100, 90)
        rounded = native_pipeline.upscale(p, family["Anima"], None, lat5)
    checks["hires: the latent upscale is comfy.utils.common_upscale to the target over the descriptor ratio, 5D with T = 1 and 4D, antialiased modes as A1111 on the frames"] = (
        torch.equal(up5, comfy.utils.common_upscale(lat5, 12, 12, "bilinear", "disabled")) and list(up5.shape) == [2, 16, 1, 12, 12]
        and torch.equal(up4, comfy.utils.common_upscale(lat4, 6, 6, "bilinear", "disabled"))
        and torch.equal(anti, torch.nn.functional.interpolate(lat5.squeeze(2), size=(12, 12), mode="bicubic", antialias=True).unsqueeze(2)))
    checks["hires: a target that is not a multiple of the family size rounds up with a notice"] = list(rounded.shape) == [2, 16, 1, 12, 14] and (p.hr_upscale_to_x, p.hr_upscale_to_y) == (112, 96) and lines.getvalue().splitlines() == ["Notice: Anima uses sides that are multiples of 16: the hires pass at 100x90 runs as 112x96"]

    p = hires_p("Anima", 48, 48)
    out, seen, _ = toy_generate(p)
    first_unet, second_unet = cpu_unet("Anima"), cpu_unet("Anima")
    scheduled = [prompt_route.encode_prompt(ToyEncoder(), "weighted", "cat", 4), [prompt_route.encode_schedule(ToyEncoder(), "weighted", "neg", 4)]]
    first = sampling_host.sample_native(first_unet, *(prompt_route.flat(x) for x in scheduled), torch.zeros([1, 16, 1, 4, 4]), seed=12345, sampler="euler", steps=4, scheduler="simple", cfg=4.0)
    pin = comfy.samplers.KSampler(second_unet, steps=3, device="cpu", sampler="euler", scheduler="simple", denoise=0.5).sigmas
    scheduled = [prompt_route.encode_prompt(ToyEncoder(), "weighted", "cat", 3), [prompt_route.encode_schedule(ToyEncoder(), "weighted", "neg", 3)]]
    second = sampling_host.sample_native(second_unet, *(prompt_route.flat(x) for x in scheduled), comfy.utils.common_upscale(first, 6, 6, "bilinear", "disabled"), seed=12345, sampler="euler", steps=3, sigmas=pin, cfg=4.0)
    checks["toy generate hires: a second pass on the latent upscaled like LatentUpscale, with the hires steps and denoise of the pin's KSampler and the batch noise of the same seed"] = (
        len(seen) == 7 and seen[4:] == [round(float(s), 6) for s in pin[:-1]] and torch.equal(out[0], native_pipeline.images(types.SimpleNamespace(), native_pipeline.decode(LatentVAE(), second))[0])
        and list(out[0].shape) == [3, 6, 6] and p.extra_generation_params.get("Hires CFG Scale") == 4.0)
    p = hires_p("Anima", 48, 48, "None")
    out, seen, _ = toy_generate(p)
    checks["toy generate hires with an image upscaler (None, a PIL resize): decode, resize and encode per image before the second pass"] = len(seen) == 7 and list(out[0].shape) == [3, 6, 6] and [c[0] for c in p.sd_model.forge_objects.vae.calls] == ["decode", "encode", "decode"]
    p = hires_p("Anima", 48, 48)
    cleared = []
    p.sd_model.forge_objects.unet.model.diffusion_model.clear_kv_cache = lambda: cleared.append(len(calls))
    _, seen, _ = toy_generate(p)
    checks["toy generate hires: generate clears the K/V cache of the diffusion model (HiDream-O1) once, before the first pass, and keeps it for the second"] = cleared == [0] and len(seen) == 7
    from PIL import Image
    firstpass = Image.new("RGB", (48, 48), (128, 64, 32))
    fp_latent, fp_seen_lat, _ = toy_generate(hires_p("Anima", 48, 48, firstpass_image=firstpass))
    fp_pixel_p = hires_p("Anima", 48, 48, firstpass_image=firstpass, latent_scale_mode=None, hr_upscaler="Lanczos")
    fp_pixel, fp_seen_px, _ = toy_generate(fp_pixel_p)
    video_fp_p = hires_p("Anima", 48, 48, firstpass_image=firstpass)
    video_fp_p.sd_model.family = dataclasses.replace(family["Anima"], kind="video", defaults={"size": [48, 48, 5]}, size_multiple=8)
    try:
        toy_generate(video_fp_p)
        video_refused = False
    except NotImplementedError as e:
        video_refused = "hires fix of a finished image" in str(e)
    checks["toy generate hires: firstpass_image upscales native image families via latent or pixel upscaler without running base pass, non-image stops"] = (
        len(fp_seen_lat) == 3 and list(fp_latent[0].shape) == [3, 6, 6]
        and len(fp_seen_px) == 3 and [c[0] for c in fp_pixel_p.sd_model.forge_objects.vae.calls] == ["encode", "decode"]
        and video_refused
    )

    from unittest import mock
    from modules import processing

    for upscaler in ("Latent", "Lanczos"):
        for prompts in (["cat", "cat"], ["cat", "dog"]):
            p = hires_p("Anima", 48, 48, upscaler, firstpass_image=firstpass, batch_size=3,
                        prompts=prompts, negative_prompts=["neg", "neg"],
                        hr_prompts=prompts, hr_negative_prompts=["neg", "neg"],
                        seeds=[12345, 12346], subseeds=[54321, 54322], subseed_strength=0.3, hr_cfg=1.0)
            variants, _, _ = toy_generate(p)
            singles = [
                toy_generate(hires_p(
                    "Anima", 48, 48, upscaler, firstpass_image=firstpass,
                    prompts=[prompt], hr_prompts=[prompt], seeds=[seed],
                    subseeds=[subseed], subseed_strength=p.subseed_strength, hr_cfg=p.hr_cfg,
                ))[0][0]
                for prompt, seed, subseed in zip(prompts, p.seeds, p.subseeds)
            ]
            checks[f"gallery hires {upscaler} {prompts}: actual batch rows and noise match single variants after one encode"] = (
                len(variants) == 2
                and all(torch.allclose(actual, expected, atol=1e-5) for actual, expected in zip(variants, singles))
                and not torch.equal(variants[0], variants[1])
                and sum(call[0] == "encode" for call in p.sd_model.forge_objects.vae.calls) == 1
            )

    sample_gallery_group = native_pipeline.sample

    def interrupt_after_group(*args, **kwargs):
        result = sample_gallery_group(*args, **kwargs)
        webui_shared.state.interrupted = True
        return result

    interrupted_p = hires_p("Anima", 48, 48, firstpass_image=firstpass, batch_size=2,
                            prompts=["cat", "dog"], negative_prompts=["neg", "neg"],
                            hr_prompts=["cat", "dog"], hr_negative_prompts=["neg", "neg"], seeds=[12345, 12346])
    with mock.patch.object(native_pipeline, "_can_parallel_batch", return_value=False), \
         mock.patch.object(native_pipeline, "sample", side_effect=interrupt_after_group) as sampled, \
         mock.patch.object(webui_shared.state, "interrupted", False):
        partial, _, _ = toy_generate(interrupted_p)
    checks["gallery hires: interruption keeps the completed group without starting additional groups"] = len(partial) == sampled.call_count == 1

    with mock.patch.dict(webui_shared.opts.data, {"save_images_before_highres_fix": True, "batch_seed_exact_parity": True}), \
            mock.patch.object(processing, "create_infotext", return_value="first pass") as info, \
            mock.patch.object(processing.images, "save_image") as save:
        for upscaler in ("Latent", "None"):
            save.reset_mock()
            info.reset_mock()
            p = hires_p("Anima", 96, 96, upscaler, batch_size=2, save_samples=lambda: True, iteration=1, outpath_samples="base",
                        prompts=["cat", "dog"], seeds=[81, 82], all_prompts=["a", "b", "cat", "dog"], all_seeds=[79, 80, 81, 82], all_subseeds=[1, 2, 3, 4])
            vae = LatentVAE()
            scaled = native_pipeline.upscale(p, family["Anima"], vae, lat5)
            checks[f"native hires {upscaler}: save each first pass once with its own seed and prompt, reuse the pixel decode"] = (
                [c[0] for c in vae.calls].count("decode") == 2
                and [c.args[1:5] for c in save.call_args_list] == [("base", "", 81, "cat"), ("base", "", 82, "dog")]
                and all(c.args[0].size == (8, 8) and c.kwargs["suffix"] == "-before-highres-fix" and c.kwargs["info"] == "first pass" for c in save.call_args_list)
                and [c.kwargs for c in info.call_args_list] == [dict(iteration=1, position_in_batch=i) for i in range(2)]
            )
            save.reset_mock()
            p.save_samples = lambda: False
            vae = LatentVAE()
            unchanged = native_pipeline.upscale(p, family["Anima"], vae, lat5)
            checks[f"native hires {upscaler}: disabling samples skips the save and any extra decode without affecting the upscale"] = (
                not save.called and torch.equal(unchanged, scaled) and (upscaler != "Latent" or not vae.calls)
            )
        for upscaler in ("Latent", "None"):
            toy_generate(hires_p("Anima", 48, 48, upscaler, firstpass_image=firstpass, save_samples=lambda: True))
        checks["native hires from the gallery never duplicates an existing first pass"] = not save.called

    original_passes = native_pipeline.passes

    def flagged_passes(p, *args, fail=False, **kwargs):
        flags.append(p.is_hr_pass)
        if fail and kwargs.get("hires"):
            raise RuntimeError("hires failed")
        return original_passes(p, *args, **kwargs)

    flags = []
    p = hires_p("Anima", 48, 48, is_hr_pass=False)
    native_pipeline.passes = flagged_passes
    try:
        toy_generate(p)
        done = p.is_hr_pass
        failing = hires_p("Anima", 48, 48, is_hr_pass=False)
        native_pipeline.passes = functools.partial(flagged_passes, fail=True)
        try:
            toy_generate(failing)
            raised = False
        except RuntimeError:
            raised = True
    finally:
        native_pipeline.passes = original_passes
    checks["toy generate hires: p.is_hr_pass is True during the hires pass only and False after it, also when the hires pass fails"] = (
        flags == [False, True, False, True] and done is False and raised and failing.is_hr_pass is False)

    from modules import extra_networks
    from modules_forge import refiner_loras, refiner_stage
    from modules_forge.forge_loader import ForgeSD

    class RefinerTestEncoder(ToyEncoder):
        def __init__(self, bias=0, fail=False):
            self.bias = bias
            self.fail = fail
            self.prompts = []

        def encode_from_tokens_scheduled(self, text):
            self.prompts.append(text)
            if self.fail:
                raise RuntimeError("refiner CLIP failed")
            encoded, = super().encode_from_tokens_scheduled(text)
            return [[encoded[0] + self.bias, encoded[1]]]

    refiner_base_key = "diffusion_model.scale"
    refiner_wrapper_type = comfy.patcher_extension.WrappersMP.PREDICT_NOISE

    def refiner_test_wrapper(executor, *args, **kwargs):
        return executor(*args, **kwargs)

    def refiner_test_script(p, **kwargs):
        script_patcher = p.sd_model.forge_objects.unet.clone()
        script_patcher.add_wrapper_with_key(refiner_wrapper_type, "test-script", refiner_test_wrapper)
        p.sd_model.forge_objects.unet = script_patcher

    def make_refiner_case(p):
        model = p.sd_model
        original = model.forge_objects_original = ForgeSD(model.forge_objects.unet, ToyEncoder(), LatentVAE(), None)
        original.unet.set_model_patch(refiner_test_wrapper, "test-common-patch")
        base = model.forge_objects_after_applying_lora = original.shallow_copy()
        base.unet = original.unet.clone()
        base.unet.add_patches({refiner_base_key: (torch.tensor(0.1),)}, strength_patch=0.5)
        base.unet.model_options["reforge_lora_hook_specs"] = ["base hook"]
        base.clip = RefinerTestEncoder()
        model.forge_objects = base.shallow_copy()
        model.current_lora_hash = "base lora"
        p.disable_extra_networks = False
        p.extra_network_data = extra_networks.parse_prompt("<lora:base:0.5>")[1]
        p.hr_extra_network_data = extra_networks.parse_prompt("<lora:hires:0.3>")[1]
        p.refiner_lora_replacement = "base=refined\nhires=hires_refined"
        p._refiner_lora_rules = refiner_loras.parse_rules(p.refiner_lora_replacement)
        p.refiner_switch_at = 0.5
        p.scripts = types.SimpleNamespace(process_before_every_sampling=refiner_test_script)
        return p

    def run_refiner_case(p, *, fail_clip=False, skip_first_stage=False, hr_pass="second pass"):
        activations, sampled = [], []
        native_sample = sampling_host.sample_native
        model = p.sd_model
        base, active = model.forge_objects_after_applying_lora, model.forge_objects
        base_extra, hr_extra = p.extra_network_data, p.hr_extra_network_data

        def activate(processing, data):
            name, multiplier = data["lora"][0].items
            activations.append((name, tuple(processing.hr_extra_network_data["lora"][0].items)))
            stage_objects = model.forge_objects_original.shallow_copy()
            stage_objects.unet = stage_objects.unet.clone()
            stage_objects.unet.add_patches({refiner_base_key: (torch.tensor(0.25),)}, strength_patch=float(multiplier))
            stage_objects.unet.model_options["reforge_lora_hook_specs"] = ["refiner hook"]
            stage_objects.clip = RefinerTestEncoder(bias=0.25, fail=fail_clip)
            model.forge_objects_after_applying_lora = stage_objects
            model.forge_objects = stage_objects.shallow_copy()
            model.current_lora_hash = name

        def trace_sample(unet, positive, negative, latent, **kwargs):
            result = native_sample(unet, positive, negative, latent, **kwargs)
            sampled.append((
                p.sd_model.forge_objects.clip,
                unet.get_model_object("model_sampling").shift,
                unet.patches[refiner_base_key],
                unet.model_options["reforge_lora_hook_specs"],
                unet.get_wrappers(refiner_wrapper_type, "test-script"),
                kwargs,
                latent,
                result,
                positive[0][0],
                negative[0][0],
                unet.model_options["transformer_options"]["patches"]["test-common-patch"],
            ))
            if skip_first_stage:
                webui_shared.state.skipped = True
            return result

        with mock.patch.object(refiner_stage.extra_networks, "activate", side_effect=activate), \
             mock.patch.object(sampling_host, "sample_native", side_effect=trace_sample), \
             mock.patch.object(webui_shared.state, "skipped", False), \
             mock.patch.dict(webui_shared.opts.data, {"hires_fix_refiner_pass": hr_pass}):
            if fail_clip:
                try:
                    toy_generate(p)
                except RuntimeError as exc:
                    assert str(exc) == "refiner CLIP failed"
                else:
                    raise AssertionError("refiner should propagate the encoder failure")
                out = []
            else:
                out, _, _ = toy_generate(p)
        assert model.forge_objects is active and model.forge_objects_after_applying_lora is base
        assert model.current_lora_hash == "base lora"
        assert not hasattr(p, "_refiner_lora_stack") and not hasattr(p, "_refiner_lora_active")
        assert p.extra_network_data is base_extra and p.hr_extra_network_data is hr_extra
        assert model.forge_objects_original.unet.get_model_object("model_sampling").shift == 3.0
        return out, activations, sampled

    refiner_case = make_refiner_case(toy_p(["cat", "dog"], shift=4.0))
    refiner_out, refiner_activations, refiner_samples = run_refiner_case(refiner_case)
    checks["native Anima LoRA refiner: group-specific encoding, fresh LoRA patches and a continuous latent without new noise"] = (
        len(refiner_out) == 2 and len(refiner_samples) == 4
        and refiner_activations == [("refined", ("hires", "0.3"))] * 2
        and [s[0].prompts for s in refiner_samples[1::2]] == [["cat", "neg"], ["dog", "neg"]]
        and all(s[1] == 4.0 and len(s[2]) == 1 and s[4] == s[10] == [refiner_test_wrapper] for s in refiner_samples)
        and all(s1[8].shape == s2[8].shape and s1[9].shape == s2[9].shape
                and torch.equal(s1[8] + 0.25, s2[8]) and torch.equal(s1[9] + 0.25, s2[9])
                for s1, s2 in zip(refiner_samples[::2], refiner_samples[1::2]))
        and [s[3] for s in refiner_samples] == [["base hook"], ["refiner hook"]] * 2
        and [float(s[2][0][1][0]) for s in refiner_samples] == [torch.tensor(0.1).item(), 0.25] * 2
        and [s[5]["seed"] for s in refiner_samples] == [12345, 12345, 12346, 12346]
        and all(torch.equal(s1[7], s2[6]) and torch.count_nonzero(s2[5]["noise"]) == 0
                and s1[5]["sigmas"][-1] == s2[5]["sigmas"][0]
                for s1, s2 in zip(refiner_samples[::2], refiner_samples[1::2]))
        and refiner_case.extra_generation_params["Refiner LoRA rules"] == refiner_case.refiner_lora_replacement
    )
    with_overrides = make_refiner_case(toy_p(
        ["cat"], refiner_cfg_scale=2.0, refiner_sampler="DPM++ 2M", refiner_scheduler="Karras",
    ))
    _, _, override_samples = run_refiner_case(with_overrides)
    checks["native Anima LoRA refiner combines the new conditions with its sampler, CFG and aligned scheduler"] = (
        len(override_samples) == 2
        and [s[5]["sampler"] for s in override_samples] == ["euler", "dpmpp_2m"]
        and [s[5]["cfg"] for s in override_samples] == [4.0, 2.0]
        and override_samples[0][5]["sigmas"][-1] == override_samples[1][5]["sigmas"][0]
        and with_overrides.extra_generation_params["Refiner schedule type"] == "Karras"
    )
    refiner_hires = make_refiner_case(hires_p("Anima", 48, 48, shift=4.0, hr_shift=6.0, hr_prompts=["fox"], hr_negative_prompts=["other"]))
    _, hr_activations, hr_samples = run_refiner_case(refiner_hires)
    checks["native Anima LoRA refiner: hires rules and conditions follow the allowed pass and keep its shift"] = (
        hr_activations == [("hires_refined", ("hires_refined", "0.3"))]
        and len(hr_samples) == 3 and [s[1] for s in hr_samples] == [4.0, 6.0, 6.0]
        and hr_samples[-1][0].prompts == ["fox", "other"]
        and not refiner_hires.is_hr_pass
    )
    refiner_first = make_refiner_case(hires_p("Anima", 48, 48, shift=4.0, hr_shift=6.0))
    _, first_activations, first_samples = run_refiner_case(refiner_first, hr_pass="first pass")
    checks["native Anima LoRA refiner: first-pass mode leaves hires on the base LoRA"] = (
        first_activations == [("refined", ("hires", "0.3"))]
        and len(first_samples) == 3 and [s[3] for s in first_samples] == [["base hook"], ["refiner hook"], ["base hook"]]
    )
    refiner_skip = make_refiner_case(toy_p(["cat"]))
    _, skip_activations, skip_samples = run_refiner_case(refiner_skip, skip_first_stage=True)
    refiner_failure = make_refiner_case(toy_p(["cat"]))
    _, failure_activations, failure_samples = run_refiner_case(refiner_failure, fail_clip=True)
    checks["native Anima LoRA refiner: skip avoids activation and refiner CLIP errors restore base state"] = (
        not skip_activations and len(skip_samples) == 1 and len(failure_activations) == len(failure_samples) == 1
    )

    def krea2_hires(**fields):
        p = hires_p("Krea2", 64, 64, **fields)
        p.sd_model.forge_objects.unet = cpu_unet("Krea2", comfy.model_base.ModelType.FLUX)
        p.sd_model.sd_checkpoint_info = types.SimpleNamespace(filename="/x/krea2_raw_bf16.safetensors")
        return p, toy_generate(p)[1]

    def hires_sigmas(mu):
        unet = model_advanced.model_sampling_flux(cpu_unet("Krea2", comfy.model_base.ModelType.FLUX), mu, mu, 64, 64)
        return [round(float(s), 6) for s in comfy.samplers.KSampler(unet, steps=3, device="cpu", sampler="euler", scheduler="simple", denoise=0.5).sigmas[:-1]]

    first_mu, hires_mu = (native_pipeline.resolution_mu(raw_mu, s, s) for s in (32, 64))
    p, seen = krea2_hires()
    off_p, off_seen = krea2_hires(mu_by_resolution=False)
    ams_p, ams_seen = krea2_hires(scripts=ams(2.0))
    aura = model_advanced.model_sampling_aura_flow(cpu_unet("Krea2", comfy.model_base.ModelType.FLUX), 2.0)
    checks["toy generate hires: Krea2 Raw samples the second pass at the mu by resolution of the hires size with Hires Mu in the infotext, with mu_by_resolution false both passes keep 1.15, a script that replaces the model sampling keeps it in the second pass"] = (
        len(seen) == 7 and seen[:4] == flux_sigmas(first_mu) and seen[4:] == hires_sigmas(hires_mu) != hires_sigmas(first_mu)
        and (p.extra_generation_params.get("Mu"), p.extra_generation_params.get("Hires Mu")) == (first_mu, hires_mu)
        and off_seen[:4] == flux_sigmas(1.15) and off_seen[4:] == hires_sigmas(1.15) and "Mu" not in off_p.extra_generation_params and "Hires Mu" not in off_p.extra_generation_params
        and "Hires Mu" not in ams_p.extra_generation_params and ams_seen[4:] == [round(float(s), 6) for s in comfy.samplers.KSampler(aura, steps=3, device="cpu", sampler="euler", scheduler="simple", denoise=0.5).sigmas[:-1]])

    full = torch.zeros([3, 16, 1, 4, 4])
    checks["prepare_noise with noise_inds=[i] gives element i of the batch noise when the element size is a multiple of 16"] = all(torch.equal(comfy.sample.prepare_noise(full, 7)[i:i + 1], comfy.sample.prepare_noise(full[i:i + 1], 7, noise_inds=[i])) for i in range(3))
    checks["per-image prompts: one sub-batch per image when a prompt or a negative prompt differs, the whole batch otherwise"] = (
        native_pipeline.batches(["a", "b", "c"], ["n"] * 3) == [[0], [1], [2]] and native_pipeline.batches(["a", "a"], ["n", "m"]) == [[0], [1]]
        and native_pipeline.batches(["a", "a"], ["n", "n"]) == [[0, 1]] and native_pipeline.batches(["a"], ["n"]) == [[0]])
    prompts = ["cat", "dog", "fox"]
    p = toy_p(prompts)
    out, seen, lines = toy_generate(p)
    contexts = [sorted(c[1]) for c in calls]
    expected = []
    for i, prompt in enumerate(prompts):
        scheduled = [prompt_route.encode_prompt(ToyEncoder(), "weighted", prompt, 4), [prompt_route.encode_schedule(ToyEncoder(), "weighted", "neg", 4)]]
        latent = torch.zeros([1, 16, 1, 4, 4])
        single = sampling_host.sample_native(cpu_unet("Anima"), *(prompt_route.flat(x) for x in scheduled), latent, seed=12345 + i, sampler="euler", steps=4, scheduler="simple", cfg=4.0)
        expected.append(native_pipeline.images(types.SimpleNamespace(), native_pipeline.decode(LatentVAE(), single))[0])
    checks["toy generate, three prompts in a batch of 3: sampled together in one parallel forward pass per step with distinct prompts matching single runs"] = (
        len(out) == 3 and all(torch.equal(out[i], expected[i]) for i in range(3))
        and contexts == [sorted([markers[x], -1.0]) for _ in range(4) for x in prompts]
        and not any("one prompt per batch" in x for x in lines))

    sde_base_seed = 2095315049
    sde_seeds4 = [sde_base_seed + i for i in range(4)]
    sde_parity_ok = True
    for s_label in ("EXP Heun 2 x0 SDE", "Euler a", "DPM++ 2M SDE"):
        s_code = native_pipeline.sampler_name(s_label)
        for prompt_batch in (["cat"] * 4, ["cat", "dog", "fox", "cat dog"]):
            p_b4 = toy_p(prompt_batch, seeds=list(sde_seeds4), sampler_name=s_label)
            out_b4, _, _ = toy_generate(p_b4)
            groups_b4 = native_pipeline.batches(prompt_batch, ["neg"] * 4)
            sched_b4 = [[prompt_route.encode_prompt(ToyEncoder(), "weighted", prompt_batch[g[0]], 4), [prompt_route.encode_schedule(ToyEncoder(), "weighted", "neg", 4)]] for g in groups_b4]
            with contextlib.redirect_stdout(io.StringIO()):
                raw_b4 = native_pipeline.passes(toy_p(prompt_batch, seeds=list(sde_seeds4), sampler_name=s_label), family["Anima"], cpu_unet("Anima"), torch.zeros([4, 16, 1, 4, 4]), groups_b4, sched_b4, 4, 4.0, s_code, "simple")
            for i in range(4):
                out_s1, _, _ = toy_generate(toy_p([prompt_batch[i]], seeds=[sde_base_seed + i], sampler_name=s_label))
                sched_s1 = [prompt_route.encode_prompt(ToyEncoder(), "weighted", prompt_batch[i], 4), [prompt_route.encode_schedule(ToyEncoder(), "weighted", "neg", 4)]]
                raw_s1 = sampling_host.sample_native(cpu_unet("Anima"), *(prompt_route.flat(x) for x in sched_s1), torch.zeros([1, 16, 1, 4, 4]), seed=sde_base_seed + i, sampler=s_code, steps=4, scheduler="simple", cfg=4.0)
                if not (torch.equal(out_b4[i], out_s1[0]) and torch.equal(raw_b4[i:i + 1], raw_s1)):
                    sde_parity_ok = False
    checks["stochastic SDE and ancestral samplers (exp_heun_2_x0_sde, euler_ancestral, dpmpp_2m_sde) at batch_size=4 match standalone batch_size=1 seed+i bit-for-bit"] = sde_parity_ok

    from modules import processing
    p_infotext = processing.StableDiffusionProcessingTxt2Img(
        sd_model=types.SimpleNamespace(
            family=dataclasses.replace(family["Anima"]),
            sd_checkpoint_info=types.SimpleNamespace(name_for_extra="anima_test", title="anima_test"),
            sd_model_hash="0123456789",
            forge_objects=types.SimpleNamespace(unet=cpu_unet("Anima")),
        ),
        prompt=["cat", "dog"],
        negative_prompt=["neg0", "neg1"],
        batch_size=2,
        n_iter=1,
        steps=4,
        cfg_scale=4.0,
        sampler_name="Euler",
        scheduler="Simple",
        width=32,
        height=32,
    )
    p_infotext.setup_prompts()
    p_infotext.main_prompt = "__animal__"
    p_infotext.main_negative_prompt = "main_neg"
    p_infotext.all_seeds = [2095315049, 2095315050]
    p_infotext.all_subseeds = [10, 11]
    p_infotext.sd_model_name = "anima_test"
    p_infotext.sd_model_hash = "0123456789"
    p_infotext.sd_vae_name = None
    p_infotext.sd_vae_hash = None
    infotext_0 = processing.create_infotext(p_infotext, p_infotext.all_prompts, p_infotext.all_seeds, p_infotext.all_subseeds, index=0)
    infotext_1 = processing.create_infotext(p_infotext, p_infotext.all_prompts, p_infotext.all_seeds, p_infotext.all_subseeds, index=1)
    infotext_main = processing.create_infotext(p_infotext, p_infotext.all_prompts, p_infotext.all_seeds, p_infotext.all_subseeds, use_main_prompt=True)
    checks["create_infotext on native family writes per-image Seed without Noise index and uses main_prompt + all_seeds[0] for use_main_prompt=True"] = (
        infotext_0.startswith("cat\nNegative prompt: neg0\n")
        and "Seed: 2095315049" in infotext_0
        and "Noise index" not in infotext_0
        and infotext_1.startswith("dog\nNegative prompt: neg1\n")
        and "Seed: 2095315050" in infotext_1
        and "Noise index" not in infotext_1
        and infotext_main.startswith("__animal__\nNegative prompt: main_neg\n")
        and "Seed: 2095315049" in infotext_main
        and "Noise index" not in infotext_main
    )
    p_same = toy_p(["cat"] * 3)
    toy_generate(p_same)
    checks["per-image prompts: each sub-batch is decoded alone like a batch of 1, a batch with one prompt also decodes per sample with B=1"] = p.sd_model.forge_objects.vae.calls == [("decode", [1, 16, 1, 4, 4])] * 3 and p_same.sd_model.forge_objects.vae.calls == [("decode", [1, 16, 1, 4, 4])] * 3

    def whole_and_split(latent, groups):
        p = toy_p(["cat"] * latent.shape[0])
        scheduled = [[prompt_route.encode_prompt(ToyEncoder(), "weighted", "cat", 4), [prompt_route.encode_schedule(ToyEncoder(), "weighted", "neg", 4)]] for _ in groups]
        with contextlib.redirect_stdout(io.StringIO()):
            return native_pipeline.passes(p, family["Anima"], cpu_unet("Anima"), latent, groups, scheduled, 4, 4.0, "euler", "simple")

    init = torch.randn([3, 16, 1, 4, 4])
    checks["toy model in CPU: sub-batches of one image keep the batch noise, the same latent as the whole batch for t2i and img2img"] = (
        torch.equal(whole_and_split(full, [[0, 1, 2]]), whole_and_split(full, [[0], [1], [2]])) and torch.equal(whole_and_split(init, [[0, 1, 2]]), whole_and_split(init, [[0], [1], [2]])))
    p = hires_p("Anima", 48, 48)
    p.prompts, p.negative_prompts, p.seeds, p.batch_size = ["cat", "cat"], ["neg", "neg"], [12345, 12346], 2
    p.hr_prompts, p.hr_negative_prompts = ["cat", "dog"], ["neg", "neg"]
    out, seen, _ = toy_generate(p)
    checks["toy generate hires: the second pass also runs distinct hr_prompts in one parallel batch"] = (
        len(seen) == 2 * (4 + 3) and [sorted(c[1]) for c in calls][8:] == [sorted([markers[x], -1.0]) for _ in range(3) for x in ("cat", "dog")]
    )

    qwen_seen = []

    class QwenMaskDiT(ToyDiT):
        def forward(self, x, t, context=None, attention_mask=None, **kwargs):
            qwen_seen.append((list(x.shape), None if context is None else list(context.shape), None if attention_mask is None else attention_mask.tolist()))
            return super().forward(x, t, context=context)

    qwen_base = comfy.model_base.QwenImage(by_name["QwenImage"]({"disable_unet_model_creation": True}), comfy.model_base.ModelType.FLOW, device=torch.device("cpu"))
    qwen_base.diffusion_model = QwenMaskDiT()
    qwen_unet = comfy.model_patcher.ModelPatcher(qwen_base, torch.device("cpu"), torch.device("cpu"))
    q_pos = [[torch.ones([1, 5, 4]), {'_batch_row': 0, 'attention_mask': torch.ones([1, 5], dtype=torch.long)}],
             [torch.full([1, 9, 4], 2.0), {'_batch_row': 1, 'attention_mask': torch.ones([1, 9], dtype=torch.long)}]]
    q_neg = [[torch.zeros([1, 3, 4]), {'_batch_row': 0, 'attention_mask': torch.ones([1, 3], dtype=torch.long)}],
             [torch.zeros([1, 3, 4]), {'_batch_row': 1, 'attention_mask': torch.ones([1, 3], dtype=torch.long)}]]
    sampling_host.sample_native(qwen_unet, q_pos, q_neg, torch.zeros([2, 16, 1, 4, 4]), seed=7, sampler="euler", steps=1, scheduler="simple", cfg=4.0)
    checks["parallel batch evaluates variable-length CONDRegular c_crossattn and attention_mask per row without cross-row padding for QwenImage"] = (
        len(qwen_seen) == 4
        and all(item[0] == [1, 16, 1, 4, 4] for item in qwen_seen)
        and sorted((item[1], item[2]) for item in qwen_seen) == sorted([
            ([1, 5, 4], [[1, 1, 1, 1, 1]]),
            ([1, 3, 4], [[1, 1, 1]]),
            ([1, 9, 4], [[1, 1, 1, 1, 1, 1, 1, 1, 1]]),
            ([1, 3, 4], [[1, 1, 1]]),
        ])
    )

    from modules_forge import model_index
    import comfy.controlnet

    seen_control = []

    class ControlDiT(ToyDiT):
        def forward(self, x, t, context=None, control=None, **kwargs):
            seen_control.append(None if control is None else [round(v, 6) for v in control["middle"][0].tolist()])
            out = super().forward(x, t, context=context, **kwargs)
            return out if control is None else out + control["middle"][0].reshape(-1, *[1] * (x.ndim - 1))

    class ToyControl(comfy.controlnet.ControlBase):
        # the mean of the hint rows times the strength, inside the timestep range, like ControlNet.get_control
        def get_control(self, x_noisy, t, cond, batched_number, transformer_options):
            prev = self.previous_controlnet.get_control(x_noisy, t, cond, batched_number, transformer_options) if self.previous_controlnet is not None else None
            if self.timestep_range is not None and (t[0] > self.timestep_range[0] or t[0] < self.timestep_range[1]):
                return prev
            hint = comfy.controlnet.broadcast_image_to(self.cond_hint_original, x_noisy.shape[0], batched_number)
            return self.control_merge({"middle": [hint.mean(dim=(1, 2, 3)) * self.strength]}, prev, x_noisy.dtype)

        def copy(self):
            c = ToyControl()
            self.copy_to(c)
            return c

    def control_p(prompts, units, **fields):
        p = toy_p(prompts, **fields)
        p.sd_model.forge_objects.unet.model.diffusion_model = ControlDiT()
        p.native_controlnets = units
        return p

    def unit(values, hr_values=None, **fields):
        image = torch.tensor(values, dtype=torch.float32).reshape(-1, 1, 1, 1).expand(-1, 3, 32, 32).contiguous()
        image_hr = image if hr_values is None else torch.tensor(hr_values, dtype=torch.float32).reshape(-1, 1, 1, 1).expand(-1, 3, 48, 48).contiguous()
        return dict(dict(control=ToyControl(), image=image, image_hr=image_hr, strength=1.0, start=0.0, end=1.0, first=True, hires=True), **fields)

    def control_run(p):
        seen_control.clear()
        out = toy_generate(p)
        return out, list(seen_control)

    applied = []
    original_apply = native_pipeline.recipe("controlnet_apply")
    from modules_forge.comfy_recipes import controlnet_apply
    controlnet_apply.apply_controlnet = lambda *args, **kwargs: applied.append((args, kwargs)) or original_apply(*args, **kwargs)
    try:
        positive = [[torch.zeros([1, 2, 4]), {"timestep_start": 1.0}], [torch.zeros([1, 2, 4]), {"timestep_end": 0.5}]]
        negative = [[torch.zeros([1, 2, 4]), {}]]
        p = types.SimpleNamespace(native_controlnets=[unit([0.25]), unit([0.5], strength=0.0), unit([0.75], first=False)], sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(vae="vae")))
        _, pos, neg = native_pipeline.controlled(p, None, positive, negative)
        hung = {id(x[1]["control"]) for x in pos + neg}
        first_pos, first_calls = pos[0][1]["control"], list(applied)
        _, hires_pos, hires_neg = native_pipeline.controlled(p, None, positive, negative, hires=True)
    finally:
        controlnet_apply.apply_controlnet = original_apply
    checks["CN1: controlnet_apply is ControlNetApplyAdvanced.apply_controlnet registered as a control recipe, one copy of each unit on every cond of the positive and the negative, control_apply_to_uncond False, the VAE of the model, the image as IMAGE BHWC"] = (
        family_hints.RECIPES["controlnet_apply"] == {"function": "controlnet_apply.apply_controlnet", "applies_to": "control"}
        and len(hung) == 1 and all(x[1]["control_apply_to_uncond"] is False for x in pos + neg) and pos[0][1]["timestep_start"] == 1.0 and "control" not in positive[0][1]
        and first_pos.strength == 1.0 and first_pos.timestep_percent_range == (0.0, 1.0) and list(first_pos.cond_hint_original.shape) == [1, 3, 32, 32]
        and [a[1]["vae"] for a in first_calls] == ["vae"] * 2 and list(first_calls[0][0][3].shape) == [1, 32, 32, 3])
    checks["CN1: strength 0 leaves the conds as they are, a unit off in a pass is not hung, the hires pass takes the hires image and chains units by previous_controlnet"] = (
        len(applied) == 5 and hires_pos[0][1]["control"].previous_controlnet is not None and float(hires_pos[0][1]["control"].cond_hint_original.mean()) == 0.75
        and float(hires_pos[0][1]["control"].previous_controlnet.cond_hint_original.mean()) == 0.25 and hires_pos[0][1]["control"] is hires_neg[0][1]["control"])

    _, plain = control_run(control_p(["cat"], []))
    (_, sigmas, _), controls = control_run(control_p(["cat"], [unit([0.5])]))
    (_, late_sigmas, _), late_controls = control_run(control_p(["cat"], [unit([0.5], start=0.4)]))
    checks["CN1 toy generate: the control of the unit reaches the DiT in the batched cond and uncond of every step, start 0.4 keeps the first two of four steps without it"] = (
        plain == [None] * 4 and controls == [[0.5]] * 4 and late_controls == [None, None, [0.5], [0.5]] and sigmas == late_sigmas)
    _, controls = control_run(control_p(["cat", "dog"], [unit([0.25, 0.75])]))
    _, same_prompt = control_run(control_p(["cat", "cat"], [unit([0.25, 0.75])]))
    checks["CN1 toy generate: one prompt per image samples in sub-batches and each one takes its own rows of the control image, a whole batch takes them all"] = controls == [[0.25]] * 4 + [[0.75]] * 4 and same_prompt == [[0.25, 0.75, 0.25, 0.75]] * 4
    hp = control_p(["cat"], [unit([0.5], [0.125])], enable_hr=True, hr_upscale_to_x=48, hr_upscale_to_y=48, truncate_x=0, truncate_y=0, hr_upscaler="Latent",
                   latent_scale_mode=webui_shared.latent_upscale_modes.get("Latent"), hr_second_pass_steps=3, hr_cfg=0.0, hr_prompts=["cat"], hr_negative_prompts=["neg"],
                   hr_sampler_name=None, hr_scheduler=None, denoising_strength=0.5)
    _, hires_controls = control_run(hp)
    hp.native_controlnets = [unit([0.5], [0.125], hires=False)]
    _, low_only = control_run(hp)
    checks["CN1 toy generate hires: the second pass takes the hires image of the unit, Low res only leaves it out of the second pass"] = hires_controls == [[0.5]] * 4 + [[0.125]] * 3 and low_only == [[0.5]] * 4 + [None] * 3

    taken = []
    loaders = ("load_controlnet_hunyuandit", "load_controlnet_flux_xlabs_mistoline", "load_controlnet_sd35", "load_controlnet_mmdit", "load_controlnet_qwen_instantx", "load_controlnet_flux_instantx", "load_controlnet_qwen_fun", "load_t2i_adapter", "ControlLora")
    saved = {name: getattr(comfy.controlnet, name) for name in loaders}
    for name in loaders:
        setattr(comfy.controlnet, name, lambda *args, _name=name, **kwargs: taken.append(_name))
    cases = {
        "hunyuandit": ["after_proj_list.18.bias"], "control_lora": ["lora_controlnet"], "flux_xlabs": ["controlnet_blocks.0.weight", "double_blocks.0.img_attn.norm.key_norm.scale"],
        "sd35": ["controlnet_blocks.0.weight", "pos_embed_input.proj.weight", "transformer_blocks.0.adaLN_modulation.1.bias"], "mmdit": ["controlnet_blocks.0.weight", "pos_embed_input.proj.weight"],
        "qwen_instantx": ["controlnet_blocks.0.weight", "transformer_blocks.0.img_mlp.net.0.proj.weight"], "flux_instantx": ["controlnet_blocks.0.weight", "controlnet_x_embedder.weight"],
        "qwen_fun": ["control_blocks.0.after_proj.weight", "control_blocks.0.img_mod.1.weight", "control_img_in.weight"], "mistoline": ["controlnet_blocks.0.linear.weight"],
        "t2i_adapter": ["body.0.in_conv.weight"], "cascade": ["backbone.0.0.weight"], None: ["model.diffusion_model.input_blocks.0.0.weight"],
    }
    expected = {"hunyuandit": "load_controlnet_hunyuandit", "control_lora": "ControlLora", "flux_xlabs": "load_controlnet_flux_xlabs_mistoline", "sd35": "load_controlnet_sd35", "mmdit": "load_controlnet_mmdit",
                "qwen_instantx": "load_controlnet_qwen_instantx", "flux_instantx": "load_controlnet_flux_instantx", "qwen_fun": "load_controlnet_qwen_fun", "mistoline": "load_controlnet_flux_xlabs_mistoline",
                "t2i_adapter": "load_t2i_adapter", "cascade": "load_t2i_adapter", None: "load_t2i_adapter"}
    kinds_ok = []
    try:
        for kind, keys in cases.items():
            taken.clear()
            sd = {key: torch.zeros([1]) for key in keys}
            got = model_index.control_kind(dict(sd))
            with contextlib.redirect_stdout(io.StringIO()):
                comfy.controlnet.load_controlnet_state_dict(dict(sd))
            kinds_ok.append(got == kind and taken == [expected[kind]])
    finally:
        for name, value in saved.items():
            setattr(comfy.controlnet, name, value)
    checks["CN1: control_kind takes the branch of comfy.controlnet.load_controlnet_state_dict for every DiT loader, Control-LoRA and the T2I adapter, and None for a state dict the pin does not take"] = all(kinds_ok) and len(kinds_ok) == len(cases)
    checks["CN1: a ControlNet fits its class, a subclass with the same image model and not another model: Flux on Schnell, not on Flux 2, SD 1.5 not on SDXL"] = (
        model_index.same_model("QwenImage", "QwenImage") and model_index.same_model("Flux", "FluxSchnell") and not model_index.same_model("Flux", "Flux2")
        and not model_index.same_model("SD15", "SDXL") and model_index.same_model("SDXL", "SDXL") and not model_index.same_model(None, "SDXL")
        and family_hints.CONTROLNET_CLASS == {"sd35": "SD3", "qwen_fun": "QwenImage", "cascade": "Stable_Cascade_C"})
    cascade_sds = [{"backbone.0.0.weight": torch.zeros([1])}, {"backbone.10.blocks.0.weight": torch.zeros([1]), "backbone.0.weight": torch.zeros([1])}]
    checks["CN1: the Stable Cascade ControlNets of load_t2i_adapter are for Stable Cascade C, the other T2I adapters have no class"] = (
        [model_index.control_family(sd, model_index.control_kind(sd)) for sd in cascade_sds] == ["Stable_Cascade_C"] * 2
        and model_index.control_family({"body.0.in_conv.weight": torch.zeros([1])}, "t2i_adapter") is None and model_index.same_model("Stable_Cascade_C", "Stable_Cascade_C"))

    from modules import sd_models
    import modules_forge.supported_preprocessor
    sys.path.insert(0, os.path.join(ROOT, "extensions-builtin", "sd_forge_controlnet"))
    from lib_controlnet import global_state

    def loaded(cls, **fields):
        config = type(cls, (), {})()
        return types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=types.SimpleNamespace(model=types.SimpleNamespace(model_config=config))), **dict(dict(is_sdxl=False, is_sd2=False, is_sd1=False), **fields))

    detected = {"a.safetensors": {"control": "cldm", "family": "SDXL"}, "b.safetensors": {"control": "cldm", "family": "SD15"}, "c.safetensors": None, "d.safetensors": None,
                "e.safetensors": {"control": "qwen_instantx", "family": "QwenImage"}, "f.safetensors": {"control": "control_lora", "family": None}, "g.safetensors": {"control": "cldm", "family": "SDXL"}}
    listed = {"None": "model.safetensors", "canny_a [1]": "a.safetensors", "canny_b [2]": "b.safetensors", "ip-adapter_canny_sd15 [3]": "c.safetensors",
              "canny_d [4]": "d.safetensors", "union_e [5]": "e.safetensors", "canny_xl_f [6]": "f.safetensors", "union_g [7]": "g.safetensors"}
    import gradio as gr
    from modules import scripts as webui_scripts
    sys.path.insert(0, os.path.join(ROOT, "extensions-builtin", "forge_legacy_preprocessors"))
    saved = webui_scripts.current_basedir
    # the preset panel makes its folder under the script base dir on import
    webui_scripts.current_basedir = tempfile.mkdtemp()
    try:
        from lib_controlnet.controlnet_ui.controlnet_ui_group import ControlNetUiGroup
    finally:
        webui_scripts.current_basedir = saved
    saved = ControlNetUiGroup.all_ui_groups
    with gr.Blocks() as demo:
        ui_unit = types.SimpleNamespace(type_filter=gr.Radio(["All", "Canny"]), module=gr.Dropdown(["None", "canny"]), model=gr.Dropdown(["None"]), control_mode=gr.Radio(["Balanced"]))
        ui_unit.register_model_changed = types.MethodType(ControlNetUiGroup.register_model_changed, ui_unit)
        ControlNetUiGroup.all_ui_groups = [ui_unit]
        try:
            with gr.Blocks() as settings_blocks:
                settings_json = gr.Textbox(elem_id="settings_json", visible=False)
                ControlNetUiGroup.on_after_component(settings_json)
        finally:
            ControlNetUiGroup.all_ui_groups = saved
        settings_blocks.render()
    # Gradio 3 lists target ids and one trigger, Gradio 4 lists (id, event) pairs
    hooked = [(d["inputs"], d["outputs"]) for d in demo.config["dependencies"]
              if [tuple(t) if isinstance(t, (list, tuple)) else (t, d.get("trigger")) for t in d["targets"]] == [(settings_json._id, "change")]]

    saved = (global_state.controlnet_filename_dict, global_state.controlnet_names, model_index.control_file, sd_models.model_data.sd_model, sd_models.model_data.was_loaded_at_least_once)
    global_state.controlnet_filename_dict, global_state.controlnet_names = listed, list(listed)
    model_index.control_file = detected.get
    lists = {}
    try:
        for name, model in (("none", None), ("SDXL", loaded("SDXL", is_sdxl=True)), ("SD15", loaded("SD15", is_sd1=True)), ("QwenImage", loaded("QwenImage", family=family["Anima"]))):
            sd_models.model_data.sd_model, sd_models.model_data.was_loaded_at_least_once = model, True
            lists[name] = (global_state.get_family_controlnet_names(), global_state.get_filtered_controlnet_names("Canny"), global_state.select_control_type("All")[1], global_state.get_filtered_controlnet_names("All"),
                           [(update["choices"], visible["visible"]) for update, visible in (ControlNetUiGroup.model_changed(kind, "canny") for kind in ("All", "Canny"))])
    finally:
        global_state.controlnet_filename_dict, global_state.controlnet_names, model_index.control_file, sd_models.model_data.sd_model, sd_models.model_data.was_loaded_at_least_once = saved
    checks["CN2: the ControlNet list keeps the files the model index finds for the loaded class, on SD those it does not know by the name as before, on a native family none of them, and every file before a model is loaded"] = (
        lists["none"][0] == list(listed)
        and lists["SDXL"][0] == ["None", "canny_a [1]", "canny_d [4]", "canny_xl_f [6]", "union_g [7]"] and lists["SD15"][0] == ["None", "canny_b [2]", "ip-adapter_canny_sd15 [3]", "canny_d [4]"]
        and lists["QwenImage"][0] == ["None", "union_e [5]"]
        and all(lists[k][2] == lists[k][0] for k in ("SDXL", "SD15", "QwenImage")))
    checks["CN2: the control type filter keeps its names on SD and checks the class in place of the SD version of the name, a native family lists its files under every type"] = (
        lists["SDXL"][1] == ["None", "canny_a [1]", "canny_d [4]", "canny_xl_f [6]", "union_g [7]"]
        and lists["SD15"][1] == ["None", "canny_b [2]", "ip-adapter_canny_sd15 [3]", "canny_d [4]"]
        and lists["QwenImage"][1] == ["None", "union_e [5]"])
    checks["CN2: the All type of the filter, also when the UI goes back to it, lists what /controlnet/control_types lists for All"] = all(lists[k][3] == lists[k][2] == lists[k][0] for k in lists) and len(lists) == 4
    checks["CN2: once a checkpoint loads, the settings JSON change gives each unit the model list of its control type and shows the control mode only on SD"] = (
        hooked == [([ui_unit.type_filter._id, ui_unit.module._id], [ui_unit.model._id, ui_unit.control_mode._id])]
        and all(lists[k][4] == [(lists[k][3], k in ("none", "SDXL", "SD15")), (lists[k][1], k in ("none", "SDXL", "SD15"))] for k in lists))

    import safetensors.torch
    import comfy.ldm.anima.lllite
    import comfy.ldm.lumina.controlnet
    import comfy.ldm.minimax.controlnet
    import comfy.model_patcher
    from modules_forge.comfy_recipes import minimax_h3, model_patch
    from modules_forge.supported_controlnet import ModelPatchPatcher

    patch_keys = {
        "lllite": {"lllite_conditioning1.conv1.weight": [8, 3, 4, 4]},
        "fun_control": {"control_all_x_embedder.2-1.weight": [8, 4]},
        "h3_fun": {"control_proj_in.weight": [8, 49], "control_blocks.0.adaln_proj.linear.weight": [8, 8], "control_blocks.0.after_proj.weight": [8, 8], "control_blocks.0.before_proj.weight": [8, 8],
                   "control_blocks.0.attn.qkv_proj.weight": [24, 8], "control_blocks.0.attn.q_norm.weight": [4], "control_blocks.0.mlp.fc1.weight": [16, 8]},
    }
    built = []

    class FakePatch(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def load_state_dict(self, sd, assign=False):
            return [], []

    def fake(name):
        return lambda *args, **kwargs: built.append(name) or FakePatch()

    saved = (comfy.ldm.anima.lllite.AnimaLLLite, comfy.ldm.lumina.controlnet.ZImage_Control, comfy.ldm.minimax.controlnet.MiniMaxH3FunControl, comfy.model_patcher.CoreModelPatcher)
    comfy.ldm.anima.lllite.AnimaLLLite, comfy.ldm.lumina.controlnet.ZImage_Control, comfy.ldm.minimax.controlnet.MiniMaxH3FunControl = fake("lllite"), fake("fun_control"), fake("h3_fun")
    comfy.model_patcher.CoreModelPatcher = lambda model, **kwargs: types.SimpleNamespace(model=model, is_dynamic=lambda: False)
    found, scratch = {}, tempfile.mkdtemp()
    try:
        for name, keys in patch_keys.items():
            path = os.path.join(scratch, name + ".safetensors")
            safetensors.torch.save_file({key: torch.zeros(shape) for key, shape in keys.items()}, path)
            built.clear()
            loaded = model_patch.load_model_patch(path)
            found[name] = (model_index.control_patch({key: None for key in keys}), model_index.control_file(path), list(built), model_index.scan(path)["role"])
    finally:
        comfy.ldm.anima.lllite.AnimaLLLite, comfy.ldm.lumina.controlnet.ZImage_Control, comfy.ldm.minimax.controlnet.MiniMaxH3FunControl, comfy.model_patcher.CoreModelPatcher = saved
    checks["CN3: a model patch is the recipe whose keys ModelPatchLoader tests for the patch it builds, the model index gives it the model_patch role and the ControlNet list the recipe"] = (
        all(found[name] == (name, {"patch": name}, [name], "model_patch") for name in patch_keys) and model_index.control_patch({"lllite_unet_input_blocks_4_1_x": None}) is None
        and model_index.FOLDERS["model_patch"] == ("model_patches",) and model_index.FLAGS["model_patch"] == "model_patches_dir")
    checks["CN3: Anima takes the LLLite patch, MiniMax H3 the Fun one and not its image class, Z-Image the Fun ControlNet recipe of ZImageFunControlnet"] = (
        "lllite" in family["Anima"].recipes and "h3_fun" in family["MiniMaxH3"].recipes and "h3_fun" not in family["MiniMaxH3Image"].recipes
        and families.describe(by_name["ZImage"]).recipes == ("fun_control",)
        and {k: family_hints.RECIPES[k]["function"] for k in patch_keys} == {"lllite": "model_patch.anima_lllite_apply", "fun_control": "model_patch.diffsynth_controlnet", "h3_fun": "minimax_h3.minimax_h3_fun_controlnet_apply"})

    called = []
    originals = (model_patch.anima_lllite_apply, minimax_h3.minimax_h3_fun_controlnet_apply)
    model_patch.anima_lllite_apply = lambda model, model_patch, image, strength, start_percent, end_percent, mask=None: called.append(("lllite", model_patch, list(image.shape), strength, start_percent, end_percent)) or f"{model}+lllite"
    minimax_h3.minimax_h3_fun_controlnet_apply = lambda model, model_patch, vae, strength, start_percent, end_percent, control_video=None, mask=None, source_video=None: called.append(("h3_fun", vae, list(control_video.shape))) or f"{model}+h3"
    try:
        p = types.SimpleNamespace(native_controlnets=[unit([0.25], patch="lllite", strength=0.7, start=0.1, end=0.9), unit([0.5], patch="h3_fun"), unit([0.75])],
                                  sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(vae="vae")))
        unit_patch = p.native_controlnets[0]["control"]
        patched, pos, neg = native_pipeline.controlled(p, "unet", [[torch.zeros([1, 2, 4]), {}]], [[torch.zeros([1, 2, 4]), {}]])
    finally:
        model_patch.anima_lllite_apply, minimax_h3.minimax_h3_fun_controlnet_apply = originals
    try:
        ModelPatchPatcher(None, "lllite").process_before_every_sampling(None, None, None)
        a1111_patch = False
    except ValueError as e:
        a1111_patch = str(e) == "a model patch of the lllite recipe applies only on a native family"
    checks["CN3: a model patch unit patches the model with its recipe in order, the image as IMAGE BHWC in the argument the recipe names, the VAE when the recipe takes one, and a ControlNet unit still goes on the conds"] = (
        patched == "unet+lllite+h3" and called == [("lllite", unit_patch, [1, 32, 32, 3], 0.7, 0.1, 0.9), ("h3_fun", "vae", [1, 32, 32, 3])]
        and "control" in pos[0][1] and a1111_patch)

    # the extension batches the control images N C H W with torch.cat, the recipes get them B H W C contiguous like LoadImage
    batched = torch.cat([torch.rand([1, 24, 32, 3]).movedim(-1, 1) for _ in range(3)], dim=0).contiguous()
    given = []
    originals = (controlnet_apply.apply_controlnet, model_patch.diffsynth_controlnet)
    controlnet_apply.apply_controlnet = lambda positive, negative, control_net, image, *args, **kwargs: given.append(("controlnet_apply", image)) or (positive, negative)
    model_patch.diffsynth_controlnet = lambda model, model_patch, vae, image=None, strength=1.0, inpaint_image=None, mask=None, start_percent=0.0, end_percent=1.0: given.append(("fun_control", image)) or model
    try:
        p = types.SimpleNamespace(native_controlnets=[unit([0.0], image=batched), unit([0.0], image=batched, patch="fun_control")], sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(vae="vae")))
        native_pipeline.controlled(p, "unet", [[torch.zeros([1, 2, 4]), {}]], [[torch.zeros([1, 2, 4]), {}]])
        native_pipeline.controlled(p, "unet", [[torch.zeros([1, 2, 4]), {}]], [[torch.zeros([1, 2, 4]), {}]], rows=[1, 2])
    finally:
        controlnet_apply.apply_controlnet, model_patch.diffsynth_controlnet = originals
    checks["CN3: the control image of an N C H W batch reaches controlnet_apply and the fun_control patch as a contiguous B H W C tensor with the same values, also for the rows of a sub-batch"] = (
        [name for name, _ in given] == ["controlnet_apply", "fun_control"] * 2 and all(image.is_contiguous() for _, image in given)
        and all(torch.equal(image, batched.movedim(1, -1)) for _, image in given[:2]) and all(torch.equal(image, batched[1:3].movedim(1, -1)) for _, image in given[2:]))
    import inspect
    prepare = minimax_h3.MiniMaxH3FunControlPatch.prepare_control_latent
    cached = types.SimpleNamespace(control_latent=torch.zeros(1), control_latent_shape=(1, 16, 2, 4, 4))
    checks["CN3: the MiniMax H3 Fun patch encodes the control video with dynamo disabled, with the signature of the recipe, and still returns early on a cached shape"] = (
        getattr(prepare, "_torchdynamo_disable", False) is True and list(inspect.signature(prepare).parameters) == ["self", "target_shape"]
        and prepare(cached, [1, 16, 2, 4, 4]) is None)
    after = minimax_h3.MiniMaxH3FunControlPatch.after_block
    inactive = types.SimpleNamespace(active=False)
    checks["CN3: the MiniMax H3 Fun patch runs the control blocks with dynamo disabled, with the signature of the recipe, while the block patch and the base block stay compiled"] = (
        getattr(after, "_torchdynamo_disable", False) is True and list(inspect.signature(after).parameters) == ["self", "block_index", "args", "out"]
        and after(inactive, 0, {}, "out") == "out"
        and not getattr(minimax_h3.MiniMaxH3FunControlBlockPatch.__call__, "_torchdynamo_disable", False)
        and not getattr(minimax_h3.MiniMaxH3FunControlPatch.before_block, "_torchdynamo_disable", False))

    import importlib.util
    spec = importlib.util.spec_from_file_location("cn_script", os.path.join(ROOT, "extensions-builtin", "sd_forge_controlnet", "scripts", "controlnet.py"))
    cn_script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cn_script)
    prepared, sampled = [], []
    script = cn_script.ControlNetForForgeOfficial()
    script.process_unit_after_click_generate = lambda p, unit, params, *args, **kwargs: prepared.append(unit.model)
    script.process_unit_before_every_sampling = lambda p, unit, params, *args, **kwargs: sampled.append(unit.model)
    sdxl = types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=types.SimpleNamespace(model=types.SimpleNamespace(model_config=type("SDXL", (), {})()))), is_sdxl=True, is_sd2=False, is_sd1=False)
    saved = (global_state.controlnet_filename_dict, model_index.control_file, sd_models.model_data.sd_model)
    global_state.controlnet_filename_dict = {"None": "model.safetensors", "anima-lllite [1]": "/x/anima-lllite.safetensors", "canny_sdxl [2]": "/x/canny_sdxl.safetensors"}
    model_index.control_file = {"/x/anima-lllite.safetensors": {"patch": "lllite"}, "/x/canny_sdxl.safetensors": {"control": "cldm", "family": "SDXL"}}.get
    sd_models.model_data.sd_model = sdxl
    p = types.SimpleNamespace(sd_model=sdxl, extra_generation_params={})
    sd_units = [dict(enabled=True, module="canny", model="anima-lllite [1]"), dict(enabled=True, module="canny", model="canny_sdxl [2]")]
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            script.process(p, *sd_units)
            script.process_before_every_sampling(p, *sd_units)
    finally:
        global_state.controlnet_filename_dict, model_index.control_file, sd_models.model_data.sd_model = saved
    checks["CN3: on SD a model patch unit is skipped with a notice before its file loads, the next unit still runs"] = (
        prepared == sampled == ["canny_sdxl [2]"] and script.current_params[0] is None and p.extra_generation_params.get("No effect on this family") == "ControlNet"
        and [x for x in out.getvalue().splitlines() if x.startswith("Notice")] == ["Notice: ControlNet anima-lllite [1] has no effect on SDXL: anima-lllite.safetensors is a model patch, it applies only on a native family. Skipped"])

    from modules_forge import supported_controlnet
    taken = []

    class Control:
        def __init__(self):
            self.control_model = types.SimpleNamespace()

    saved = (supported_controlnet.load_controlnet_state_dict, supported_controlnet.load_t2i_adapter)
    supported_controlnet.load_controlnet_state_dict = lambda sd, model=None, model_options={}: taken.append(("pin", dict(model_options))) or Control()
    supported_controlnet.load_t2i_adapter = lambda sd, model_options={}: taken.append(("t2i fallback",)) or None
    try:
        shuffle = supported_controlnet.ControlNetPatcher.try_build_from_state_dict({"control_model.zero_convs.0.0.weight": 0}, "/x/control_v11e_sd15_shuffle.safetensors")
        plain = supported_controlnet.ControlNetPatcher.try_build_from_state_dict({"zero_convs.0.0.weight": 0}, "/x/canny.safetensors")
        lora = supported_controlnet.ControlNetPatcher.try_build_from_state_dict({"lora_controlnet": 0}, "/x/control-lora.safetensors")
        diffusers = supported_controlnet.ControlNetPatcher.try_build_from_state_dict({"controlnet_cond_embedding.conv_in.weight": 0}, "/x/diffusers.safetensors")
        adapter = supported_controlnet.ControlNetPatcher.try_build_from_state_dict({"body.0.in_conv.weight": 0}, "/x/t2i.safetensors")
        unknown = supported_controlnet.ControlNetPatcher.try_build_from_state_dict({"image_proj.proj.weight": 0}, "/x/ip-adapter.safetensors")
    finally:
        supported_controlnet.load_controlnet_state_dict, supported_controlnet.load_t2i_adapter = saved
    checks["CN4: every kind the pinned loader recognizes (cldm, Control-LoRA, diffusers, T2I adapter) loads through load_controlnet_state_dict, global average pooling by the _shuffle name like load_controlnet, model_file_name for InstantID, a file it does not take goes to the T2I adapter fallback and gives None, the fork builder is gone"] = (
        taken == [("pin", {"global_average_pooling": True}), ("pin", {}), ("pin", {}), ("pin", {}), ("pin", {}), ("t2i fallback",)]
        and shuffle.model_patcher.control_model.model_file_name == "control_v11e_sd15_shuffle.safetensors" and plain.model_patcher.control_model.model_file_name == "canny.safetensors"
        and lora is not None and diffusers is not None and adapter is not None and unknown is None
        and not any(hasattr(supported_controlnet, name) for name in ("FORK_BUILT", "cldm", "ControlLora", "ControlNet")))

    import comfy.cldm.cldm
    from comfy.cldm.control_types import UNION_CONTROLNET_TYPES
    from lib_controlnet import external_code, infotext as cn_infotext
    from lib_controlnet.enums import ControlNetUnionControlType as UnionType

    def from_dict(**fields):
        return external_code.ControlNetUnit.from_dict(dict(dict(enabled=True, module="canny", model="m [1]"), **fields))

    rejected = []
    for bad in ("hard edge", "Canny", 3):
        try:
            from_dict(union_control_type=bad)
            rejected.append(None)
        except (ValueError, TypeError) as e:
            rejected.append((type(e).__name__, str(e)))
    checks["CN5: the API unit takes union_control_type with the values of ControlNetUnionControlType, Unknown when it is left out, and rejects any other value"] = (
        all(from_dict(union_control_type=t.value).union_control_type is t for t in UnionType) and from_dict().union_control_type is UnionType.UNKNOWN
        and [r[0] for r in rejected] == ["ValueError", "ValueError", "TypeError"]
        and rejected[0][1] == 'union_control_type must be one of OpenPose, Depth, Soft Edge, Hard Edge, Normal Map, Segmentation, Tile, Inpaint, Unknown, not "hard edge"')

    typed_text, auto_text = cn_infotext.serialize_unit(from_dict(union_control_type="Hard Edge")), cn_infotext.serialize_unit(from_dict())
    pasted = {"ControlNet 0": typed_text, "ControlNet 1": auto_text}
    cn_infotext.Infotext.on_infotext_pasted("", pasted)
    # the paste turns each value into the string of its textbox, and the unit reads the textbox through from_dict
    restored = [from_dict(union_control_type=str(pasted[f"ControlNet {i} union_control_type"])).union_control_type for i in (0, 1)]
    checks["CN5: the infotext writes a union type like the control mode, leaves the automatic one out so other units keep their infotext, and pasting it restores both"] = (
        typed_text == auto_text + ", Union Control Type: ControlNetUnionControlType.HARD_EDGE"
        and auto_text == "Module: canny, Model: m [1], Weight: 1.0, Resize Mode: ResizeMode.INNER_FIT, Guidance Start: 0.0, Guidance End: 1.0, Pixel Perfect: False, Control Mode: ControlMode.BALANCED, Hr Option: HiResFixOption.BOTH"
        and restored == [UnionType.HARD_EDGE, UnionType.UNKNOWN]
        and all(cn_infotext.serialize_unit(external_code.ControlNetUnit(module="canny", model="m [1]", union_control_type=v)) == auto_text for v in ("Unknown", "ControlNetUnionControlType.UNKNOWN")))

    import ast as pyast
    ui_source = pyast.parse(open(os.path.join(ROOT, "extensions-builtin", "sd_forge_controlnet", "lib_controlnet", "controlnet_ui", "controlnet_ui_group.py")).read())
    unit_args = next(n.value for n in pyast.walk(ui_source) if isinstance(n, pyast.Assign) and getattr(n.targets[0], "id", None) == "unit_args")
    # a canvas gives its background at the place of its field and its strokes layer right after it
    ui_inputs = [e.value.attr if e.attr in ("input_gallery", "background") else e.attr for e in unit_args.elts if e.attr != "foreground"]
    checks["CN5: the hidden Union Control Type textbox of the UI is an input of the unit, at the place of its field, so create_unit reads it into union_control_type"] = (
        ui_inputs == list(vars(external_code.ControlNetUnit()))[:len(ui_inputs)] and ui_inputs[-1] == "union_control_type")

    def tiny_cldm(union):
        torch.manual_seed(0)
        model = comfy.cldm.cldm.ControlNet(image_size=8, in_channels=4, model_channels=320, hint_channels=3, num_res_blocks=1, channel_mult=(1,), num_head_channels=64, use_spatial_transformer=True,
                                           transformer_depth=[0], transformer_depth_middle=-1, context_dim=8, union_controlnet_num_control_type=8 if union else None)
        with torch.no_grad():
            for weight in model.parameters():
                weight.normal_(0, 0.02)
        return model

    union_model, plain_model = tiny_cldm(True), tiny_cldm(False)
    inputs = dict(x=torch.randn(1, 4, 8, 8), hint=torch.rand(1, 3, 64, 64), timesteps=torch.tensor([500.0]), context=torch.randn(1, 2, 8))

    def same(a, b):
        return all(torch.equal(x, y) for key in ("middle", "output") for x, y in zip(a[key], b[key]))
    with torch.no_grad():
        union_none, union_auto, union_hard = (union_model(**inputs, **kwargs) for kwargs in ({}, {"control_type": []}, {"control_type": [3]}))
        plain_none, plain_auto = (plain_model(**inputs, **kwargs) for kwargs in ({}, {"control_type": []}))
    checks["CN5: control_type [] gives a union cldm the output it has without the argument and a type changes it, and a cldm that is not union ignores it"] = (
        same(union_none, union_auto) and not same(union_none, union_hard) and same(plain_none, plain_auto))

    class ChainUnet:
        def __init__(self, chain=()):
            self.chain = list(chain)

        def clone(self):
            return ChainUnet(self.chain)

        def add_patched_controlnet(self, cnet):
            self.chain.append(cnet)

    cached = {"union": comfy.controlnet.ControlNet(union_model, load_device=torch.device("cpu")), "plain": comfy.controlnet.ControlNet(plain_model, load_device=torch.device("cpu"))}
    copies, notices, union_script = {}, [], cn_script.ControlNetForForgeOfficial()
    for kind, control in cached.items():
        patcher = supported_controlnet.ControlNetPatcher(control)
        for union_type in ("Unknown", "Hard Edge"):
            params = cn_script.ControlNetCachedParameters()
            params.model, params.control_cond, params.control_mask = patcher, torch.rand(1, 3, 64, 64), None
            params.preprocessor = types.SimpleNamespace(name="none", use_soft_projection_in_hr_fix=False, process_before_every_sampling=lambda p, cond, mask, *args, **kwargs: (cond, mask))
            p = types.SimpleNamespace(sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=ChainUnet()), is_sdxl=True), batch_size=1, iteration=0)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                union_script.process_unit_before_every_sampling(p, from_dict(module="none", union_control_type=union_type), params)
            copies[kind, union_type] = p.sd_model.forge_objects.unet.chain[-1].control
            notices += [x for x in out.getvalue().splitlines() if x.startswith("Notice")]
    checks["CN5: the union type of the unit reaches extra_args of the copy the unit samples with as SetUnionControlNetType sets it, [] in automatic, and never the cached ControlNet"] = (
        copies["union", "Hard Edge"].extra_args == {"control_type": [3]} and copies["union", "Unknown"].extra_args == {"control_type": []}
        and all(control.extra_args == {} for control in cached.values()) and all(copies[k] is not cached[k[0]] for k in copies)
        and all(copies[k].control_model is cached[k[0]].control_model for k in copies))
    checks["CN5: a ControlNet that is not union keeps the extra_args of a plain copy in automatic and with a union type, and sampling prints no notice for it"] = (
        copies["plain", "Unknown"].extra_args == copies["plain", "Hard Edge"].extra_args == cached["plain"].copy().extra_args == {} and notices == [])

    import logging

    class Collect(logging.Handler):
        def __init__(self):
            super().__init__()
            self.lines = []

        def emit(self, record):
            self.lines.append(record.getMessage())

    patchers = {"union [1]": supported_controlnet.ControlNetPatcher(cached["union"]), "plain [2]": supported_controlnet.ControlNetPatcher(cached["plain"])}
    union_units = [dict(enabled=True, module="canny", model=model, union_control_type=union_type)
                   for model, union_type in (("union [1]", "Hard Edge"), ("plain [2]", "Hard Edge"), ("plain [2]", "Unknown"), ("union [1]", "Unknown"), ("lllite [3]", "Hard Edge"))]
    flux = types.SimpleNamespace(family=types.SimpleNamespace(sampling_mode="native", label="Flux", name="flux"), forge_objects=sdxl.forge_objects)
    collect, written, union_out = Collect(), {}, io.StringIO()
    saved = (global_state.controlnet_filename_dict, model_index.control_file, sd_models.model_data.sd_model)
    global_state.controlnet_filename_dict = {"None": "model.safetensors", "union [1]": "/x/union.safetensors", "plain [2]": "/x/plain.safetensors", "lllite [3]": "/x/lllite.safetensors"}
    model_index.control_file = {"/x/lllite.safetensors": {"patch": "lllite"}}.get
    cn_script.logger.addHandler(collect)
    try:
        for name, model, units in (("sd", sdxl, union_units), ("native", flux, union_units[:2])):
            sd_models.model_data.sd_model = model
            union_script = cn_script.ControlNetForForgeOfficial()
            union_script.process_unit_after_click_generate = lambda p, unit, params, *args, **kwargs: setattr(params, "model", patchers[unit.model])
            union_script.native_problem = lambda p, unit, preprocessor: None
            p = types.SimpleNamespace(sd_model=model, extra_generation_params={})
            with contextlib.redirect_stdout(union_out):
                union_script.process(p, *units)
            written[name] = dict(p.extra_generation_params)
    finally:
        cn_script.logger.removeHandler(collect)
        global_state.controlnet_filename_dict, model_index.control_file, sd_models.model_data.sd_model = saved
    plain_text = cn_infotext.serialize_unit(from_dict(model="plain [2]"))
    checks["CN5: the union type a unit carries from the Control Type filter stays in the infotext only where a union ControlNet takes it, on SD and on a native family, elsewhere the console says it does not apply, with no notice"] = (
        written["sd"]["ControlNet 0"] == cn_infotext.serialize_unit(from_dict(model="union [1]", union_control_type="Hard Edge")) == cn_infotext.serialize_unit(from_dict(model="union [1]")) + ", Union Control Type: ControlNetUnionControlType.HARD_EDGE"
        and written["sd"]["ControlNet 1"] == written["sd"]["ControlNet 2"] == plain_text
        and written["sd"]["ControlNet 3"] == cn_infotext.serialize_unit(from_dict(model="union [1]"))
        and written["sd"]["ControlNet 4"] == cn_infotext.serialize_unit(from_dict(model="lllite [3]"))
        and written["native"]["ControlNet 0"] == written["sd"]["ControlNet 0"] and written["native"]["ControlNet 1"] == plain_text
        and [x for x in collect.lines if "union control type" in x] == ["ControlNet plain [2] is not a union ControlNet: the union control type Hard Edge does not apply",
                                                                       "ControlNet plain [2] on Flux: the union control type Hard Edge does not apply"]
        and [x for x in union_out.getvalue().splitlines() if x.startswith("Notice")] == ["Notice: ControlNet lllite [3] has no effect on SDXL: lllite.safetensors is a model patch, it applies only on a native family. Skipped"])
    types_in_order = [t for t in UnionType if t is not UnionType.UNKNOWN]
    checks["CN5: every union type of the unit has its number in comfy's UNION_CONTROLNET_TYPES, the order of the enum"] = (
        [UNION_CONTROLNET_TYPES[cn_script.UNION_TYPE_NAMES[t]] for t in types_in_order] == [t.int_value() for t in types_in_order] == list(range(8))
        and sorted(cn_script.UNION_TYPE_NAMES.values()) == sorted(UNION_CONTROLNET_TYPES))

    class Unet:
        def __init__(self, model):
            self.model = model

    class Base:
        pass

    taken = []
    base = Base()
    loaded_unet, lora_unet = Unet(base), Unet(base)
    files = {"/x/diff_control_sd15_canny_fp16.safetensors": {"control_model.zero_convs.0.0.weight": 0, "difference": 0}, "/x/canny.safetensors": {"control_model.zero_convs.0.0.weight": 0}}
    loads = []

    @functools.lru_cache(maxsize=5)
    def fake_cache(filename):
        loads.append(os.path.basename(filename))
        return supported_controlnet.ControlNetPatcher.try_build_from_state_dict(dict(files[filename]), filename)

    saved = (supported_controlnet.load_controlnet_state_dict, sd_models.model_data.sd_model, sd_models.model_data.was_loaded_at_least_once, cn_script.cached_controlnet_loader)
    supported_controlnet.load_controlnet_state_dict = lambda sd, model=None, model_options={}: taken.append(model) or Control()
    loaded = types.SimpleNamespace(forge_objects_original=types.SimpleNamespace(unet=loaded_unet), forge_objects=types.SimpleNamespace(unet=lora_unet))
    sd_models.model_data.sd_model, sd_models.model_data.was_loaded_at_least_once, cn_script.cached_controlnet_loader = loaded, True, fake_cache
    try:
        diff = cn_script.load_control_model("/x/diff_control_sd15_canny_fp16.safetensors", lora_unet)
        plain = cn_script.load_control_model("/x/canny.safetensors", lora_unet)
        same_checkpoint = [cn_script.load_control_model(name, Unet(base)) for name in files]
        loaded.forge_objects_original.unet = loaded.forge_objects.unet = other_unet = Unet(Base())
        other_checkpoint = [cn_script.load_control_model(name, other_unet) for name in files]
    finally:
        supported_controlnet.load_controlnet_state_dict, sd_models.model_data.sd_model, sd_models.model_data.was_loaded_at_least_once, cn_script.cached_controlnet_loader = saved
    checks["CN5: a Diff ControlNet (difference key) loads with model= the UNet patcher of the loaded checkpoint without LoRAs as DiffControlNetLoader, any other file without a model as before"] = (
        taken[:2] == [loaded_unet, None] and diff.diff_base() is base and plain.diff_base is None)
    checks["CN5: the cached Diff ControlNet loads again with the new checkpoint after a checkpoint change, and stays cached while the checkpoint stays"] = (
        same_checkpoint == [diff, plain] and other_checkpoint[0] is not diff and other_checkpoint[0].diff_base() is other_unet.model
        and loads == ["diff_control_sd15_canny_fp16.safetensors", "canny.safetensors", "diff_control_sd15_canny_fp16.safetensors", "canny.safetensors"]
        and taken[2:] == [other_unet, None])

    import comfy.ldm.flux.controlnet
    import comfy.ldm.qwen_image21.model
    import comfy.ops

    class MaskControl(comfy.controlnet.ControlBase):
        # concat_mask as load_controlnet_qwen_instantx and load_controlnet_flux_instantx set it for an inpaint file
        def __init__(self, concat_mask):
            super().__init__()
            self.concat_mask = concat_mask

        def copy(self):
            c = MaskControl(self.concat_mask)
            self.copy_to(c)
            return c

    def conds():
        return [[torch.zeros([1, 2, 4]), {}]], [[torch.zeros([1, 2, 4]), {}]]

    def mask_unit(control, **fields):
        return dict(dict(control=control, image=images, image_hr=images, mask=masks, mask_hr=masks, strength=0.8, start=0.1, end=0.9, first=True, hires=True), **fields)

    torch.manual_seed(0)
    images, masks = torch.rand(2, 3, 32, 32), (torch.rand(2, 32, 32) > 0.5).float()
    inpaint, plain = MaskControl(True), MaskControl(False)
    applied, inpainted = [], []
    originals = (controlnet_apply.apply_controlnet, controlnet_apply.apply_inpaint_controlnet)
    controlnet_apply.apply_controlnet = lambda *args, **kwargs: applied.append((args, kwargs)) or originals[0](*args, **kwargs)
    controlnet_apply.apply_inpaint_controlnet = lambda *args, **kwargs: inpainted.append((args, kwargs)) or originals[1](*args, **kwargs)
    p = types.SimpleNamespace(native_controlnets=[mask_unit(inpaint, mask_hr=1.0 - masks)], sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(vae="vae")))
    try:
        _, pos, neg = native_pipeline.controlled(p, None, *conds())
        _, row_pos, _ = native_pipeline.controlled(p, None, *conds(), rows=[1])
        _, hires_pos, _ = native_pipeline.controlled(p, None, *conds(), hires=True)
        p.native_controlnets = [mask_unit(plain)]
        _, plain_pos, _ = native_pipeline.controlled(p, None, *conds())
        p.native_controlnets = [mask_unit(inpaint, mask=None, mask_hr=None)]
        _, unmasked_pos, _ = native_pipeline.controlled(p, None, *conds())
    finally:
        controlnet_apply.apply_controlnet, controlnet_apply.apply_inpaint_controlnet = originals
    direct_pos, direct_neg = controlnet_apply.apply_inpaint_controlnet(*conds(), inpaint, "vae", images.movedim(1, -1), masks, 0.8, 0.1, 0.9)
    row_direct, _ = controlnet_apply.apply_inpaint_controlnet(*conds(), inpaint, "vae", images[1:2].movedim(1, -1), masks[1:2], 0.8, 0.1, 0.9)
    hires_direct, _ = controlnet_apply.apply_inpaint_controlnet(*conds(), inpaint, "vae", images.movedim(1, -1), 1.0 - masks, 0.8, 0.1, 0.9)
    hung, direct = pos[0][1]["control"], direct_pos[0][1]["control"]

    def same_hint(a, b):
        return torch.equal(a.cond_hint_original, b.cond_hint_original) and len(a.extra_concat_orig) == len(b.extra_concat_orig) == 1 and torch.equal(a.extra_concat_orig[0], b.extra_concat_orig[0])
    checks["CN6: a unit mask on a ControlNet with concat_mask goes through ControlNetInpaintingAliMamaApply, the recipe controlnet_inpaint_apply: the masked image and the extra_concat mask are the ones of the node body, on the positive and the negative, with the VAE of the model, the rows of the sub-batch and the hires mask"] = (
        family_hints.RECIPES["controlnet_inpaint_apply"] == {"function": "controlnet_apply.apply_inpaint_controlnet", "applies_to": "control"}
        and native_pipeline.recipe("controlnet_inpaint_apply") is controlnet_apply.apply_inpaint_controlnet
        and same_hint(hung, direct) and same_hint(neg[0][1]["control"], direct_neg[0][1]["control"]) and neg[0][1]["control"] is hung
        and same_hint(row_pos[0][1]["control"], row_direct[0][1]["control"]) and same_hint(hires_pos[0][1]["control"], hires_direct[0][1]["control"])
        and torch.equal(hung.cond_hint_original, images * (1.0 - masks).unsqueeze(1)) and torch.equal(hung.extra_concat_orig[0], (1.0 - masks).unsqueeze(1))
        and (hung.strength, hung.timestep_percent_range) == (0.8, (0.1, 0.9))
        and [(a[2] is inpaint, a[3], list(a[4].shape), list(a[5].shape), a[6:]) for a, _ in inpainted] == [(True, "vae", [2, 32, 32, 3], [2, 32, 32], (0.8, 0.1, 0.9)), (True, "vae", [1, 32, 32, 3], [1, 32, 32], (0.8, 0.1, 0.9)), (True, "vae", [2, 32, 32, 3], [2, 32, 32], (0.8, 0.1, 0.9))])
    checks["CN6: a unit mask on a ControlNet without concat_mask, and an inpaint ControlNet without a mask, go through controlnet_apply as before: the image unmasked, no extra_concat or the mask of ones set_cond_hint adds"] = (
        [(a[2], list(a[3].shape), a[4:], k) for a, k in applied] == [(plain, [2, 32, 32, 3], (0.8, 0.1, 0.9), {"vae": "vae"}), (inpaint, [2, 32, 32, 3], (0.8, 0.1, 0.9), {"vae": "vae"})]
        and torch.equal(plain_pos[0][1]["control"].cond_hint_original, images) and plain_pos[0][1]["control"].extra_concat_orig == []
        and torch.equal(unmasked_pos[0][1]["control"].cond_hint_original, images) and [x.tolist() for x in unmasked_pos[0][1]["control"].extra_concat_orig] == [[[[[1.0]]]]])

    def harmonious(p, cond, mask, *args, **kwargs):
        # the hook of inpaint_global_harmonious
        mask = mask.round()
        return cond * (1.0 - mask) - mask, None

    def native_params(control, mask, preprocessor=None):
        params = cn_script.ControlNetCachedParameters()
        params.model = control if isinstance(control, supported_controlnet.ModelPatchPatcher) else supported_controlnet.ControlNetPatcher(control)
        params.control_cond = params.control_cond_for_hr_fix = images[:1]
        params.control_mask = params.control_mask_for_hr_fix = mask
        params.preprocessor = preprocessor or types.SimpleNamespace(name="none", process_before_every_sampling=lambda p, cond, mask, *args, **kwargs: (cond, mask))
        return params

    def native_kept(model, unit, params):
        p = types.SimpleNamespace(sd_model=model, batch_size=1, iteration=0, native_controlnets=[])
        return script.native_unit(p, unit, params), p.native_controlnets

    script = cn_script.ControlNetForForgeOfficial()
    qwen_model = types.SimpleNamespace(family=types.SimpleNamespace(sampling_mode="native", label="Qwen-Image", name="qwen"), forge_objects=types.SimpleNamespace(unet="unet"))
    mask_out = io.StringIO()
    with contextlib.redirect_stdout(mask_out):
        kept = {name: native_kept(qwen_model, from_dict(module="none", model=f"{name} [1]"), native_params(control, mask))
                for name, control, mask in (("inpaint", inpaint, masks[:1].unsqueeze(1)), ("plain", plain, masks[:1].unsqueeze(1)), ("nomask", inpaint, None))}
    checks["CN6: the extension keeps the unit mask as a ComfyUI MASK (B H W) for a ControlNet with concat_mask, with no notice, and for any other control says the mask does not apply"] = (
        all(kept[name][0] is True and len(kept[name][1]) == 1 for name in kept)
        and torch.equal(kept["inpaint"][1][0]["mask"], masks[:1]) and torch.equal(kept["inpaint"][1][0]["mask_hr"], masks[:1])
        and all(kept[name][1][0]["mask"] is None and kept[name][1][0]["mask_hr"] is None and kept[name][1][0]["control_type"] is None for name in ("plain", "nomask"))
        and [x for x in mask_out.getvalue().splitlines() if x.startswith("Notice")] == ["Notice: ControlNet plain [1] on Qwen-Image: the unit mask does not apply, the control has no mask"])

    inpaint_preprocessor = types.SimpleNamespace(name="inpaint_global_harmonious", tags=["Inpaint"], process_before_every_sampling=harmonious)
    soft_masks = masks[:1].unsqueeze(1) * 0.75
    patch = supported_controlnet.ModelPatchPatcher(types.SimpleNamespace(model=None), "fun_control")
    tagged_out = io.StringIO()
    with contextlib.redirect_stdout(tagged_out):
        tagged = {name: native_kept(qwen_model, from_dict(module="inpaint_global_harmonious", model=f"{name} [1]"), native_params(control, soft_masks, preprocessor))
                  for name, control, preprocessor in (("inpaint", inpaint, inpaint_preprocessor), ("plain", plain, inpaint_preprocessor), ("patch", patch, None))}
    tagged_pos, _ = native_pipeline.controlled(types.SimpleNamespace(native_controlnets=tagged["inpaint"][1], sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(vae="vae"))), None, *conds())[1:]
    tagged_direct, _ = controlnet_apply.apply_inpaint_controlnet(*conds(), inpaint, "vae", images[:1].movedim(1, -1), soft_masks[:, 0], 1.0, 0.0, 1.0)
    checks["CN6: with an Inpaint preprocessor, a ControlNet with concat_mask keeps the image and the mask from before the preprocessor and samples as the node body, any other ControlNet keeps the preprocessed image as before, and a mask on a model patch gives the notice of its recipe"] = (
        all(tagged[name][0] is True and len(tagged[name][1]) == 1 for name in tagged)
        and torch.equal(tagged["inpaint"][1][0]["image"], images[:1]) and torch.equal(tagged["inpaint"][1][0]["mask"], soft_masks[:, 0]) and torch.equal(tagged["inpaint"][1][0]["mask_hr"], soft_masks[:, 0])
        and same_hint(tagged_pos[0][1]["control"], tagged_direct[0][1]["control"])
        and torch.equal(tagged["plain"][1][0]["image"], harmonious(None, images[:1], soft_masks)[0]) and tagged["plain"][1][0]["mask"] is None
        and tagged["patch"][1][0]["patch"] == "fun_control" and tagged["patch"][1][0]["mask"] is None
        and [x for x in tagged_out.getvalue().splitlines() if x.startswith("Notice")] == ["Notice: ControlNet patch [1] on Qwen-Image: the unit mask does not apply, the recipe of the model patch passes no mask"])

    flux_config = dict(in_channels=16, out_channels=16, vec_in_dim=8, context_in_dim=8, hidden_size=32, mlp_ratio=2.0, num_heads=2, depth=1, depth_single_blocks=1, axes_dim=[4, 6, 6],
                       theta=10000, patch_size=2, qkv_bias=True, guidance_embed=False, txt_ids_dims=[])
    instantx = {modes: comfy.controlnet.ControlNet(comfy.ldm.flux.controlnet.ControlNetFlux(latent_input=True, num_union_modes=modes, control_latent_channels=16, operations=comfy.ops.disable_weight_init, **flux_config),
                                                   load_device=torch.device("cpu"))
                for modes in (0, 10)}
    flux_model = types.SimpleNamespace(family=types.SimpleNamespace(sampling_mode="native", label="Flux", name="flux"), forge_objects=types.SimpleNamespace(unet="unet"))
    union_kept, sampled = {}, {}
    for modes, control in instantx.items():
        for union_type in ("Unknown", "Hard Edge"):
            union_kept[modes, union_type] = native_kept(flux_model, from_dict(module="none", model="instantx [1]", union_control_type=union_type), native_params(control, None))[1][0]
    controlnet_apply.apply_controlnet = lambda *args, **kwargs: applied.append((args, kwargs)) or originals[0](*args, **kwargs)
    try:
        for key, kept_unit in union_kept.items():
            applied.clear()
            positive, negative = conds()
            _, pos, _ = native_pipeline.controlled(types.SimpleNamespace(native_controlnets=[kept_unit], sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(vae="vae"))), None, positive, negative)
            sampled[key] = (pos[0][1]["control"], applied[0], (positive, negative))
    finally:
        controlnet_apply.apply_controlnet = originals[0]
    checks["CN6: a Flux InstantX union ControlNet (controlnet_mode_embedder) is union, the one without the embedder is not, and the unit keeps the union type of SetUnionControlNetType only for the union one"] = (
        supported_controlnet.ControlNetPatcher(instantx[10]).is_union() and not supported_controlnet.ControlNetPatcher(instantx[0]).is_union()
        and union_kept[10, "Hard Edge"]["control_type"] == [3] and union_kept[10, "Unknown"]["control_type"] == []
        and union_kept[0, "Hard Edge"]["control_type"] is None and union_kept[0, "Unknown"]["control_type"] is None)
    checks["CN6: the union type reaches extra_args of the copy a native union ControlNet samples with, [] in automatic, never the cached ControlNet; a ControlNet that is not union reaches controlnet_apply itself with the same arguments as before and samples with no extra_args"] = (
        sampled[10, "Hard Edge"][0].extra_args == {"control_type": [3]} and sampled[10, "Unknown"][0].extra_args == {"control_type": []} and instantx[10].extra_args == {}
        and all(sampled[10, t][1][0][2] is not instantx[10] and sampled[10, t][1][0][2].control_model is instantx[10].control_model for t in ("Unknown", "Hard Edge"))
        and all(sampled[0, t][0].extra_args == {} and all(x is y for x, y in zip(sampled[0, t][1][0][:3], sampled[0, t][2] + (instantx[0],))) and sampled[0, t][1][0][4:] == (1.0, 0.0, 1.0)
                and sampled[0, t][1][1] == {"vae": "vae"} and torch.equal(sampled[0, t][1][0][3], images[:1].movedim(1, -1)) for t in ("Unknown", "Hard Edge")))

    qwen21_keys = {"control_img_in.weight": [8, 129], "control_blocks.0.before_proj.weight": [8, 8], "control_blocks.0.after_proj.weight": [8, 8], "control_blocks.0.attn.norm_q.weight": [4],
                   "control_blocks.0.img_mlp.gate_up.weight": [32, 8], "control_blocks.0.img_mlp.out.weight": [8, 16]}
    qwen21_built, qwen21_called = [], []
    qwen21_path = os.path.join(tempfile.mkdtemp(), "qwen_image_2.1_fun_controlnet.safetensors")
    saved = (comfy.ldm.qwen_image21.model.QwenImage21FunControl, comfy.model_patcher.CoreModelPatcher)
    comfy.ldm.qwen_image21.model.QwenImage21FunControl = lambda **kwargs: qwen21_built.append({k: kwargs[k] for k in ("num_blocks", "inner_dim", "attention_head_dim", "mlp_ratio", "fused_mlp")}) or FakePatch()
    comfy.model_patcher.CoreModelPatcher = lambda model, **kwargs: types.SimpleNamespace(model=model, is_dynamic=lambda: False)
    try:
        safetensors.torch.save_file({key: torch.zeros(shape) for key, shape in qwen21_keys.items()}, qwen21_path)
        qwen21_loaded = model_patch.load_model_patch(qwen21_path)
        qwen21_found = (model_index.control_kind({key: None for key in qwen21_keys}), model_index.control_patch({key: None for key in qwen21_keys}), model_index.control_file(qwen21_path))
    finally:
        comfy.ldm.qwen_image21.model.QwenImage21FunControl, comfy.model_patcher.CoreModelPatcher = saved
    saved = (global_state.controlnet_filename_dict, model_index.control_file, model_patch.diffsynth_controlnet)
    global_state.controlnet_filename_dict = {"qwen21 [1]": qwen21_path}
    model_index.control_file = {qwen21_path: {"patch": "qwen21_fun"}}.get
    model_patch.diffsynth_controlnet = lambda model, model_patch, vae, image=None, strength=1.0, inpaint_image=None, mask=None, start_percent=0.0, end_percent=1.0: (
        qwen21_called.append((model, model_patch, vae, list(image.shape), strength, start_percent, end_percent, inpaint_image, mask)) or f"{model}+qwen21_fun")
    try:
        qwen21_problems = [cn_script.ControlNetForForgeOfficial.native_problem(types.SimpleNamespace(sd_model=types.SimpleNamespace(family=families.describe(by_name[name]))), from_dict(model="qwen21 [1]"), None)
                           for name in ("QwenImage21", "QwenImage")]
        p = types.SimpleNamespace(native_controlnets=[unit([0.25], patch="qwen21_fun", control=qwen21_loaded, strength=0.7, start=0.1, end=0.9)], sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(vae="vae")))
        qwen21_unet, _, _ = native_pipeline.controlled(p, "unet", *conds())
    finally:
        global_state.controlnet_filename_dict, model_index.control_file, model_patch.diffsynth_controlnet = saved
    checks["CN6: Qwen-Image 2.1 Fun is the model patch recipe qwen21_fun, found by the keys ModelPatchLoader tests for QwenImage21FunControl and not a ControlNet of the pinned loader, Qwen-Image 2.1 takes it and Qwen-Image does not"] = (
        family_hints.RECIPES["qwen21_fun"] == {"function": "model_patch.diffsynth_controlnet", "applies_to": "patch", "keys": ("control_img_in.weight", "control_blocks.0.img_mlp.out.weight")}
        and qwen21_found == (None, "qwen21_fun", {"patch": "qwen21_fun"}) and qwen21_built == [{"num_blocks": 1, "inner_dim": 8, "attention_head_dim": 4, "mlp_ratio": 2, "fused_mlp": True}]
        and families.describe(by_name["QwenImage21"]).recipes == ("qwen21_edit", "qwen21_fun") and "qwen21_fun" not in families.describe(by_name["QwenImage"]).recipes
        and qwen21_problems == [None, "qwen_image_2.1_fun_controlnet.safetensors is a model patch Qwen-Image has no recipe for"])
    checks["CN6: a Qwen-Image 2.1 Fun unit patches the model with QwenImageDiffsynthControlnet, with the model patch, the VAE, the image as IMAGE BHWC, the strength and the range"] = (
        qwen21_unet == "unet+qwen21_fun" and qwen21_called == [("unet", qwen21_loaded, "vae", [1, 32, 32, 3], 0.7, 0.1, 0.9, None, None)])

    import ast as pyast
    ams_path = os.path.join(ROOT, "extensions-builtin", "sd_forge_cfg_guidance", "scripts", "cfg_guidance.py")
    ams_script = pyast.parse(open(ams_path).read())
    radios = {kw.value.value: [e.value for e in node.args[0].elts] for node in pyast.walk(ams_script)
              if isinstance(node, pyast.Call) and getattr(node.func, "attr", None) == "Radio" and node.args and isinstance(node.args[0], pyast.List) for kw in node.keywords if kw.arg == "label"}
    ui_return = next(n for n in pyast.walk(next(n for n in pyast.walk(ams_script) if isinstance(n, pyast.FunctionDef) and n.name == "ui")) if isinstance(n, pyast.Return))
    advanced = pyast.parse(open(model_advanced.__file__).read())

    def handled(name):
        function = next(n for n in advanced.body if isinstance(n, pyast.FunctionDef) and n.name == name)
        return [c.comparators[0].value for c in pyast.walk(function) if isinstance(c, pyast.Compare) and isinstance(c.left, pyast.Name) and c.left.id == "sampling"]
    checks["AM1: the AMS radios offer every sampling the pin's ModelSamplingDiscrete, ModelSamplingContinuousEDM and ModelSamplingAuraFlow take, the new ones at the end, the 16 positional arguments as they were and the Aura Flow one as the 17th"] = (
        radios["Discrete Sampling Type"] == ["eps", "v_prediction", "lcm", "x0", "img_to_img", "img_to_img_flow"] and sorted(radios["Discrete Sampling Type"]) == sorted(handled("model_sampling_discrete"))
        and radios["Continuous EDM Sampling Type"] == ["v_prediction", "edm_playground_v2.5", "eps", "edm", "cosmos_rflow"] and sorted(radios["Continuous EDM Sampling Type"]) == sorted(handled("model_sampling_continuous_edm"))
        and radios["Aura Flow Sampling Type"] == ["flow"] + handled("model_sampling_sd3")
        and isinstance(ui_return.value, pyast.Tuple) and len(ui_return.value.elts) == 56 and ui_return.value.elts[54].id == "ams_flux_height" and ui_return.value.elts[55].id == "ams_aura_flow_sampling")
    spec = importlib.util.spec_from_file_location("cfg_guidance_ams", ams_path)
    ams_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ams_module)
    ams = ams_module.CfgGuidanceForForge()

    def aura_sampling(*extra):
        p = types.SimpleNamespace(sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=cpu_unet("Krea2", comfy.model_base.ModelType.FLUX))), extra_generation_params={})
        ams.apply_ams(p, True, "Aura Flow", "eps", False, "v_prediction", 120.0, 0.002, 500.0, 0.03, 2.0, 4.5, 1.73, 1.15, 0.5, 1024, 1024, *extra)
        sampling = p.sd_model.forge_objects.unet.get_model_object("model_sampling")
        return isinstance(sampling, comfy.model_sampling.IMG_TO_IMG_VELOCITY), isinstance(sampling, comfy.model_sampling.CONST), sampling.multiplier, p.extra_generation_params.get("aura_flow_sampling")
    checks["AM1: Aura Flow samples img_to_img_velocity from the 17th argument with it in the infotext, flow without it or with flow, and a request of 16 arguments after one of 17 is flow again"] = (
        aura_sampling("img_to_img_velocity") == (True, True, 1.0, "img_to_img_velocity") and aura_sampling() == aura_sampling("flow") == (False, True, 1.0, None))

    import ast
    from modules_forge.comfy_recipes import textgen

    class TextClip(ToyEncoder):
        def __init__(self, output, prompt_end="</think>\n\n"):
            self.output, self.prompt_end, self.seen = output, prompt_end, []

        def tokenize(self, text, **kwargs):
            if not kwargs:
                return text
            self.seen.append(("tokenize", text, kwargs))
            return {"qwen35": [[(k, 1.0) for k in range(5)]]}

        def generate(self, tokens, **kwargs):
            self.seen.append(("generate", kwargs))
            return [7, 8, 9]

        def decode(self, ids, skip_special_tokens=True):
            return self.output if ids == [7, 8, 9] else self.prompt_end

    def generated(output, prompt_end="</think>\n\n"):
        return textgen.text_generate_v2(TextClip(output, prompt_end), "a cat", 64, {"sampling_mode": "on", "seed": 1})

    tree = ast.parse(open(textgen.__file__).read())
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    imports = [ast.unparse(n) for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    checks["enhancer: the recipe has no server.PromptServer and no progress text"] = not {"PromptServer", "server", "send_progress_text", "stream_generated_tokens"} & names and imports == ["from __future__ import annotations"]
    checks["enhancer: output without </think> after a prompt that closes the think block is the whole text, with no reasoning"] = generated(" A ginger cat on a wooden table. ") == ("A ginger cat on a wooden table.", "")
    checks["enhancer: with </think> the text is what follows it and the reasoning what comes before"] = generated("plan the scene</think>\n\nA ginger cat.") == ("A ginger cat.", "plan the scene")
    checks["enhancer: without </think> after a prompt that opens the think block, or after an opened <think>, the output is reasoning cut by max_length"] = generated("cut reasoning", "<think>\n") == ("", "cut reasoning") and generated("<think>cut off") == ("", "cut off")
    gemma4, gemma3 = TextClip("Style: x"), TextClip("")
    gemma4.tokenizer = types.SimpleNamespace(clip_name="gemma4_12b")
    gemma3.tokenizer = types.SimpleNamespace(clip_name="gemma3_12b")
    ltx4 = textgen.text_generate_ltx2_prompt(gemma4, "a cat", 64, {"sampling_mode": "off"})
    ltx3 = textgen.text_generate_ltx2_prompt(gemma3, "a cat", 64, {"sampling_mode": "off"})
    checks["enhancer: the LTX2 prompt recipe formats the Gemma 4 and Gemma 3 turns and falls back to the prompt on an empty output"] = (
        ltx4 == ("Style: x", "") and gemma4.seen[0][1] == f"<|turn>system\n{textgen.LTX24_T2V_SYSTEM_PROMPT.strip()}<turn|>\n<|turn>user\nuser prompt: a cat<turn|>\n<|turn>model\n<|channel>final\n"
        and ltx3 == ("a cat", "") and gemma3.seen[0][1].startswith("<start_of_turn>system\nYou are a Creative Assistant.") and gemma3.seen[0][1].endswith("<start_of_turn>user\n\nUser Raw Input Prompt: a cat.<end_of_turn>\n<start_of_turn>model\n"))
    family_ui.enhanced.clear()
    clip = TextClip(" A ginger cat. ")
    text = family_ui.enhance_prompt("cat", types.SimpleNamespace(family=moss, forge_objects=types.SimpleNamespace(clip=clip)), max_length=64, seed=3)
    checks["enhancer hook: flat arguments become the TextGenerateV2 inputs with its defaults, the result is remembered with its seed, length and original"] = (
        text == "A ginger cat." and clip.seen[1] == ("generate", dict(do_sample=True, max_length=64, temperature=0.7, top_k=64, top_p=0.95, min_p=0.05, repetition_penalty=1.05, presence_penalty=0.0, seed=3, mtp=True))
        and clip.seen[0][2]["thinking"] is False and clip.seen[0][2]["system_prompt"] == "" and family_ui.enhanced == {"A ginger cat.": {"Prompt enhancer": "seed 3, max length 64", "Original prompt": "cat"}})
    errors = []
    for model, args in ((types.SimpleNamespace(family=moss, forge_objects=types.SimpleNamespace(clip=clip)), {"foo": 1}), (types.SimpleNamespace(family=family["Anima"], forge_objects=None), {})):
        try:
            family_ui.enhance_prompt("cat", model, **args)
        except ValueError as e:
            errors.append(str(e))
    empty = family_ui.enhance_prompt("cat", types.SimpleNamespace(family=moss, forge_objects=types.SimpleNamespace(clip=TextClip("  "))))
    checks["enhancer hook: unknown arguments and a family without an enhancer give legible errors, an empty output keeps the prompt, the button shows only with an enhancer"] = (
        errors == ["recipe enhancer: got an unexpected keyword argument 'foo'", "Anima has no prompt enhancer"] and empty == "cat" and list(family_ui.enhanced) == ["A ginger cat."]
        and family_ui.has_enhancer(moss) and not family_ui.has_enhancer(family["Anima"]))
    family_ui.enhanced.clear()
    p = toy_p(["cat"], recipes={"enhancer": {"max_length": 16, "seed": 5}}, iteration=0, all_prompts=["cat<lora:x:1>"], hr_prompts=["cat"], all_hr_prompts=["cat<lora:x:1>"])
    p.sd_model.family = dataclasses.replace(family["Anima"], recipes=("enhancer",))
    p.sd_model.forge_objects.clip = TextClip("A ginger cat.")
    toy_generate(p)
    first, contexts = [x[0] for x in p.sd_model.forge_objects.clip.seen], [sorted(c[1]) for c in calls]
    info = {key: p.extra_generation_params[key](prompt_text=p.all_prompts[0], index=0) for key in ("Prompt enhancer", "Original prompt")}
    toy_generate(p)
    checks["toy generate: recipes.enhancer rewrites the prompt before the encode, keeps the LoRA tags in the infotext prompt and runs once"] = (
        first == ["tokenize", "generate"] and p.prompts == p.hr_prompts == ["A ginger cat."] and p.all_prompts == p.all_hr_prompts == ["A ginger cat.<lora:x:1>"]
        and len(contexts) == 4 and all(c == sorted([markers["A ginger cat."], -1.0]) for c in contexts) and info == {"Prompt enhancer": "seed 5, max length 16", "Original prompt": "cat"}
        and [x[0] for x in p.sd_model.forge_objects.clip.seen] == first)
    p = toy_p(["dog"])
    toy_generate(p)
    checks["toy generate: without the enhancer the prompt is left as it is and the infotext has no enhancer fields for it"] = p.prompts == ["dog"] and p.extra_generation_params["Original prompt"](prompt_text="dog") is None
    family_ui.enhanced.clear()

    from modules import extra_networks

    tagged = {
        "a cat on a table <lora:x:1>": "a cat on a table",
        "a cat <lora:x:1> on a table": "a cat on a table",
        "keep the subject unchanged, <lora:x:1>": "keep the subject unchanged",
        "a cat <lora:x:1>, on a table": "a cat, on a table",
        "a cat <lora:a:1>, <lora:b:0.5>, on a table <lora:c:1>": "a cat, on a table",
        "a cat ,  on a table, ": "a cat ,  on a table, ",
    }
    native_model, sd_model = types.SimpleNamespace(family=family["MOSSImage"]), types.SimpleNamespace(family=None)
    texts, data = native_pipeline.parse_prompts(native_model, list(tagged))
    sd_texts, sd_data = native_pipeline.parse_prompts(sd_model, list(tagged))
    checks["native prompts lose the space and comma an extra network tag leaves at the end or before punctuation, other separators are kept"] = texts == list(tagged.values()) and data == sd_data
    checks["SD prompts keep the text A1111 leaves after removing the tags"] = sd_texts == extra_networks.parse_prompts(list(tagged))[0] == ["a cat on a table ", "a cat  on a table", "keep the subject unchanged, ", "a cat , on a table", "a cat , , on a table ", "a cat ,  on a table, "]

    from modules_forge import forge_loader

    class ToyAudioVAE:
        def __init__(self, **rates):
            self.calls = []
            self.__dict__.update(rates)

        def decode(self, latent):
            self.calls.append(("decode", list(latent.shape)))
            size = [latent.shape[0], latent.shape[-1] * 800, latent.shape[2]]
            return torch.arange(torch.Size(size).numel(), dtype=torch.float32).reshape(size).remainder(97) - 48

    def av_generate(streams, audio_vae=None, roles=None):
        p = toy_p(["cat"], name="MiniMaxH3", seed=12345, frames=22, fps=None, is_api=True, recipes={"fl2va": None})
        p.sd_model.forge_objects = types.SimpleNamespace(unet=p.sd_model.forge_objects.unet, clip=ToyEncoder(), vae=ToyVAE(), audio_vae=audio_vae)
        if roles is not None:
            p.sd_model.family = dataclasses.replace(p.sd_model.family, roles=roles)
        original_passes = native_pipeline.passes
        native_pipeline.passes = lambda *args, **kwargs: comfy.nested_tensor.NestedTensor(streams) if isinstance(streams, tuple) else streams
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                out = native_pipeline.generate(p)
        finally:
            native_pipeline.passes = original_passes
        return p, out, native_pipeline.media(p, 0, "text")

    streams = (torch.zeros([1, 24, 7, 4, 4]), torch.zeros([1, 32, 2, 37]))
    p, out, result = av_generate(streams, ToyAudioVAE(audio_sample_rate=32000))
    objects = p.sd_model.forge_objects
    raw = ToyAudioVAE().decode(streams[1]).movedim(-1, 1)
    std = torch.std(raw, dim=[1, 2], keepdim=True) * 5.0
    std[std < 1.0] = 1.0
    checks["toy generate, nested latent: stream 0 to the video VAE with decode, the last stream to the audio VAE with decode"] = (
        objects.vae.calls == [whole] and objects.audio_vae.calls == [("decode", [1, 32, 2, 37])] and list(out[0].shape) == [3, 32, 32])
    checks["toy generate, nested latent: MediaResult with uint8 frames [N, H, W, 3], the fps of the hints, float32 audio [C, T] as VAEDecodeAudio and the sample rate of the VAE"] = (
        len(result) == 1 and result[0].kind == "av" and result[0].frames.dtype == torch.uint8 and list(result[0].frames.shape) == [25, 32, 32, 3] and result[0].fps == 24
        and result[0].audio.dtype == torch.float32 and list(result[0].audio.shape) == [2, 37 * 800] and torch.equal(result[0].audio, (raw / std)[0]) and result[0].sample_rate == 32000)
    rates = []
    for vae in (ToyAudioVAE(audio_sample_rate=48000), ToyAudioVAE(audio_sample_rate=48000, audio_sample_rate_output=24000), ToyAudioVAE()):
        native_pipeline.decode_audio(p, family["MiniMaxH3"], types.SimpleNamespace(audio_vae=vae), comfy.nested_tensor.NestedTensor(streams))
        rates.append(p.native_sample_rate)
    checks["audio decode: the sample rate is the one of the VAE object, the output rate first, 44100 when it has none"] = rates == [48000, 24000, 44100]
    unheard = []
    for case in ("no role", "no object", "no audio stream"):
        vae = None if case == "no object" else ToyAudioVAE(audio_sample_rate=32000)
        roles = {k: v for k, v in family["MiniMaxH3"].roles.items() if k != "audio_vae"} if case == "no role" else None
        p, out, made = av_generate(streams[0] if case == "no audio stream" else streams, vae, roles)
        unheard.append(len(made) == 1 and made[0].kind == "video" and made[0].audio is None and made[0].sample_rate is None and p.native_audio == [] and (vae is None or vae.calls == []))
    checks["no audio and no error when the family declares no audio VAE, none is loaded or the latent has no audio stream"] = unheard == [True, True, True]
    p, out, still = av_generate((torch.zeros([1, 24, 1, 4, 4]), torch.zeros([1, 32, 2, 2])), ToyAudioVAE(audio_sample_rate=32000))
    checks["a still from a nested latent: an image, no MediaResult, the audio VAE is not called"] = still == [] and p.sd_model.forge_objects.audio_vae.calls == [] and list(out[0].shape) == [3, 32, 32]
    loaded = forge_loader.ForgeSD("unet", "clip", "vae", None)
    loaded.audio_vae = "audio vae"
    checks["ForgeSD.shallow_copy keeps the audio VAE of the loader, SD objects get None"] = (
        loaded.shallow_copy().shallow_copy().audio_vae == "audio vae" and forge_loader.ForgeSD("unet", "clip", "vae", None).shallow_copy().audio_vae is None)

    from modules import processing

    def limited(model, batch_size, n_iter=1):
        saved_model = sd_models.model_data.sd_model
        sd_models.model_data.sd_model = model
        try:
            p = processing.StableDiffusionProcessingTxt2Img(prompt="a cat", batch_size=batch_size, n_iter=n_iter)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                native_pipeline.limit_batch(p)
                native_pipeline.limit_batch(p)
            p.setup_prompts()
        finally:
            sd_models.model_data.sd_model = saved_model
        return (p.batch_size, p.n_iter, [p.all_prompts[n * p.batch_size:(n + 1) * p.batch_size] for n in range(p.n_iter)]), out.getvalue().splitlines()

    h3_model = types.SimpleNamespace(family=family["MiniMaxH3"])
    two, two_lines = limited(h3_model, 2)
    six, six_lines = limited(h3_model, 3, 2)
    again, again_lines = limited(h3_model, 2)
    checks["batch limit: batch size 2 on a family with max_batch 1 runs as two iterations of one, with one notice per generation"] = (
        two == (1, 2, [["a cat"], ["a cat"]]) and two_lines == ["Notice: MiniMax H3 takes a batch size of at most 1: batch size 2 with batch count 1 runs as batch size 1 with batch count 2"]
        and six[:2] == (1, 6) and six_lines == ["Notice: MiniMax H3 takes a batch size of at most 1: batch size 3 with batch count 2 runs as batch size 1 with batch count 6"] and again_lines == two_lines)
    capped, capped_lines = limited(types.SimpleNamespace(family=dataclasses.replace(family["LTXAV"], max_batch=2)), 6)
    checks["batch limit: a limit above 1 keeps the number of images with the largest batch size that divides the request"] = capped[:2] == (2, 3) and len(capped_lines) == 1
    sdxl = families.describe(by_name["SDXL"])
    unlimited = [limited(types.SimpleNamespace(family=f), 2, 3) for f in (family["Anima"], family["LTXAV"], sdxl, dataclasses.replace(sdxl, max_batch=1), None)]
    checks["batch limit: families without max_batch, SD and SD with a max_batch hint keep batch size and batch count, without notice"] = all(x == ((2, 3, [["a cat"] * 2] * 3), []) for x in unlimited)

    def limited_img2img(init_images, batch_size):
        saved_model = sd_models.model_data.sd_model
        sd_models.model_data.sd_model = types.SimpleNamespace(family=family["MiniMaxH3Image"])
        error = None
        try:
            p = processing.StableDiffusionProcessingImg2Img(prompt="a cat", init_images=init_images, batch_size=batch_size)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                try:
                    native_pipeline.limit_batch(p)
                except ValueError as e:
                    error = str(e)
        finally:
            sd_models.model_data.sd_model = saved_model
        return p.batch_size, p.n_iter, error, out.getvalue().splitlines()

    checks["batch limit: img2img with more init images than max_batch stops with a readable error and keeps the batch, one init image still runs as iterations"] = (
        limited_img2img(["a", "b"], 2) == (2, 1, "MiniMax H3 Image takes a batch size of at most 1: 2 init images with batch size 2 do not fit in one batch", [])
        and limited_img2img(["a", "b"], 1) == (1, 1, "MiniMax H3 Image takes a batch size of at most 1: 2 init images with batch size 1 do not fit in one batch", [])
        and limited_img2img(["a"], 2) == (1, 2, None, ["Notice: MiniMax H3 Image takes a batch size of at most 1: batch size 2 with batch count 1 runs as batch size 1 with batch count 2"]))

    frames_latents = []
    p = toy_p(["cat"], name="MiniMaxH3", seed=12345, frames=20, fps=None, is_api=True, recipes={"fl2va": None})
    p.sd_model.forge_objects = types.SimpleNamespace(unet=p.sd_model.forge_objects.unet, clip=ToyEncoder(), vae=ToyVAE(), audio_vae=None)
    original_passes = native_pipeline.passes
    native_pipeline.passes = lambda p, family, unet, latent, *args, **kwargs: frames_latents.append(list(latent.shape)) or comfy.nested_tensor.NestedTensor(streams)
    try:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            native_pipeline.generate(p)
            native_pipeline.generate(p)
    finally:
        native_pipeline.passes = original_passes
    info = native_pipeline.infotext(p)
    checks["frames: 20 frames run as 22 with one notice, the latent has the 7 latent frames of 22 and the infotext writes the final frames"] = (
        p.frames == 22 and out.getvalue().splitlines() == ["Notice: MiniMax H3 makes 17k+5 frames: 20 frames run as 22"] and frames_latents == [[1, 32, 7, 2, 2]] * 2
        and info["Frames"] == 22 and info["FPS"] == 24)

    import inspect
    import comfy.ldm.minimax.model
    from modules_forge import family_controls

    h3, h3i = family["MiniMaxH3"], family["MiniMaxH3Image"]

    def h3_empty(width, height, frames):
        fmt = by_name["MiniMaxH3"].latent_format()
        latent = comfy.sample.fix_empty_latent_channels(types.SimpleNamespace(get_model_object=lambda key: fmt), native_pipeline.empty_latent(h3, 1, width, height, frames))
        return [list(t.shape) for t in latent.unbind()]

    checks["MiniMaxH3 hints: av at 24 fps on 17k+5, audio VAE role, 20 steps of RES Multistep and simple at CFG 1, literal route, sides of 32, batch 1, integer seed, no config asked of the video DiT"] = (
        h3.kind == "av" and h3.frames_rule == {"step": 17, "offset": 5, "fps": 24} and h3.roles["audio_vae"] == "minimax_h3_audio_vae_fp32" and h3.text_route == "literal"
        and h3.defaults == {"steps": 20, "cfg": 1.0, "sampler": "res_multistep", "scheduler": "simple", "recipes": {"fl2va": {}}} and native_pipeline.sampler_name("RES Multistep") == "res_multistep"
        and h3.size_multiple == 32 and h3.max_batch == 1 and h3.seed_required and h3.required is None and "shift_av" in h3.recipes and "shift_av" not in h3i.recipes and not h3i.seed_required)
    checks["MiniMaxH3: the default video is the nominal 5 s, 124 frames at 24 fps"] = family_controls.video_defaults(h3)[1:] == (124, 24)
    checks["MiniMaxH3: 512x288 with 22 frames gives the nested latent ComfyUI saved for t2va-22f, video [1, 24, 7, 18, 32] and audio [1, 32, 2, 37]"] = h3_empty(512, 288, 22) == [[1, 24, 7, 18, 32], [1, 32, 2, 37]]

    def av_sampling(**settings):
        return class_sampling("MiniMaxH3", comfy.model_base.ModelType.FLOW_AV, **settings)

    h3_unet = cpu_unet("MiniMaxH3", comfy.model_base.ModelType.FLOW_AV)
    dit = inspect.signature(comfy.ldm.minimax.model.MiniMaxH3Model.__init__).parameters
    shifted = []
    for video, audio in ((12.0, 3.0), (10.0, 3.0), (12.0, 4.0)):
        patched = native_pipeline.recipes(types.SimpleNamespace(recipes={"shift_av": {"shift_video": video, "shift_audio": audio}}), h3, h3_unet)
        ms, ref = patched.get_model_object("model_sampling"), av_sampling(shift=video, audio_shift=audio)
        grid = sampling_link.native_sigmas(ref, "simple", 8)[:-1]
        options = patched.model_options["transformer_options"]
        shifted.append(patched is not h3_unet and isinstance(ms, comfy.model_sampling.ModelSamplingAV) and torch.equal(ms.sigmas, ref.sigmas) and torch.equal(ms.timestep(grid), ref.timestep(grid))
                       and torch.equal(sampling_link.native_sigmas(ms, "simple", 8), sampling_link.native_sigmas(ref, "simple", 8)) and ms.audio_scale == ref.audio_scale == video / audio
                       and (options["minimax_h3_sigma_shift_video"], options["minimax_h3_sigma_shift_audio"]) == (video, audio))
    base = h3_unet.get_model_object("model_sampling")
    checks["shift_av: MiniMaxH3SigmaShift sets the sampler schedule and the DiT shifts together, equal to the class model_sampling with the same video and audio shifts"] = all(shifted) and base.shift == 12.0 and base.audio_shift == 3.0 and "minimax_h3_sigma_shift_video" not in h3_unet.model_options.get("transformer_options", {})
    grid = sampling_link.native_sigmas(base, "simple", 8)[:-1]
    patched = native_pipeline.recipes(types.SimpleNamespace(recipes={"shift_av": {"shift_video": 12.0, "shift_audio": 3.0}}), h3, h3_unet)
    ms = patched.get_model_object("model_sampling")
    checks["shift_av at 12 and 3 is the class schedule and the DiT defaults: the oracle graphs carry no shift node, so it is off by default"] = (
        torch.equal(ms.sigmas, base.sigmas) and torch.equal(ms.timestep(grid), base.timestep(grid)) and ms.audio_scale == base.audio_scale == 4.0
        and (dit["sigma_shift_video"].default, dit["sigma_shift_audio"].default) == (12.0, 3.0) and native_pipeline.recipes(types.SimpleNamespace(recipes=None), h3, h3_unet) is h3_unet)
    toy, lines = ToyUnet([]), io.StringIO()
    errors = []
    with contextlib.redirect_stdout(lines):
        kept = native_pipeline.recipes(types.SimpleNamespace(recipes={"shift_av": {"shift_video": 12.0, "shift_audio": 3.0}}), h3i, toy)
        try:
            native_pipeline.recipes(types.SimpleNamespace(recipes={"shift_av": True}), h3, h3_unet)
        except ValueError as e:
            errors.append(str(e))
    checks["shift_av never reaches MiniMaxH3Image and its PDD grid: requested, it is skipped with a notice, true without shifts is a legible error"] = (
        kept is toy and toy.calls == [] and lines.getvalue().splitlines() == ["Notice: MiniMax H3 Image has no recipe shift_av: skipped"] and errors == ["recipe shift_av: missing a required argument: 'shift_video'"])
    refused = []
    for name in ("MiniMaxH3", "Anima"):
        p = toy_p(["cat"], name=name, seed=None, sampler_name="RES Multistep", cfg_scale=1.0)
        p.sd_model.forge_objects.clip = RefClip()
        try:
            toy_generate(p)
            refused.append(None)
        except ValueError as e:
            refused.append((str(e), p.sd_model.forge_objects.clip.seen, list(calls)))
    checks["MiniMaxH3: a null seed stops with a legible error before the encode and the sampling, other families take it as random"] = refused == [("MiniMax H3 needs an integer seed, -1 for a random one: the request has none", [], []), None]

    from modules_forge.comfy_recipes import minimax_h3

    class AVClip:
        def __init__(self, seen):
            self.seen = seen

        def tokenize(self, text, images=None, minimax_ref_items=None):
            self.seen.append(("tokenize", text, None if images is None else [list(x.shape) for x in images], minimax_ref_items))
            return text

        def encode_from_tokens_scheduled(self, text):
            self.seen.append(("encode", text))
            return [[torch.full([1, 3, 8], float(len(text))), {}]]

    class AVVAE(ToyVAE):
        def __init__(self, seen):
            self.calls = seen

        def encode(self, pixels):
            self.calls.append(("vae.encode", list(pixels.shape)))
            return pixels.movedim(-1, 1)[:, :, ::16, ::16].unsqueeze(2).repeat(1, 8, 1, 1, 1)

    first_png = Image.fromarray(numpy.random.RandomState(7).randint(0, 256, (288, 512, 3), dtype=numpy.uint8))
    last_png = first_png.transpose(Image.FLIP_LEFT_RIGHT)
    as_loaded = [torch.from_numpy(numpy.array(x).astype(numpy.float32) / 255.0)[None,] for x in (first_png, last_png)]
    prompt = "A ginger cat sits on a wooden table and meows softly."

    def av_generate(**fields):
        seen = []
        p = toy_p([prompt], name="MiniMaxH3", seed=12345, sampler_name="RES Multistep", cfg_scale=1.0, width=512, height=288, **fields)
        unet = cpu_unet("MiniMaxH3", comfy.model_base.ModelType.FLOW_AV)
        p.sd_model.forge_objects = types.SimpleNamespace(unet=unet, clip=AVClip(seen), vae=AVVAE(seen))

        def spy_native(unet, positive, negative, latent, **kwargs):
            seen.append(("sample_native", positive, latent, {k: kwargs[k] for k in ("seed", "sampler", "scheduler", "steps", "cfg")}))
            return comfy.sample.fix_empty_latent_channels(unet, latent)

        original_native, sampling_host.sample_native = sampling_host.sample_native, spy_native
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                image = native_pipeline.generate(p)
        except ValueError as e:
            image = e
        finally:
            sampling_host.sample_native = original_native
        return p, image, seen, [x for x in out.getvalue().splitlines() if "live previews" not in x]

    def stream_shapes(latent):
        return [list(t.shape) for t in (latent.unbind() if latent.is_nested else [latent])]

    def order(seen):
        return [x[0] if x[0] in ("sample_native", "encode") else x[:2] if x[0] == "tokenize" else (x[0], x[1]) for x in seen]

    sampled = {"seed": 12345, "sampler": "res_multistep", "scheduler": "simple", "steps": 4, "cfg": 1.0}
    p, image, seen, lines = av_generate(frames=22, first_frame=first_png, last_frame=last_png)
    _, positive, latent, kwargs = next(x for x in seen if x[0] == "sample_native")
    keyframes = positive[0][1].get("minimax_keyframes", [])
    direct_cond, direct_latent = minimax_h3.minimax_h3_image_to_video(AVClip([]), AVVAE([]), prompt, 512, 288, 22, first_frame=as_loaded[0], last_frame=as_loaded[1])
    checks["fl2va-primero-ultimo: MiniMaxH3ImageToVideo in the order of the oracle graph, then the plain negative, the sampler and VAEDecode of stream 0"] = (
        order(seen) == [("tokenize", prompt), "encode", ("vae.encode", [1, 288, 512, 3]), ("vae.encode", [1, 288, 512, 3]), ("tokenize", "neg"), "encode", "sample_native", ("decode", [1, 24, 7, 18, 32])]
        and seen[0][2] == [[1, 288, 512, 3], [1, 288, 512, 3]] and seen[4][2] is None and kwargs == sampled and lines == [])
    checks["fl2va: the positive carries minimax_keyframes at frames 0 and 21 with the video VAE latents of the frames loaded like LoadImage, equal to the recipe called directly"] = (
        sorted(positive[0][1]) == ["minimax_keyframes"] and [sorted(k) for k in keyframes] == [["latent", "resolved_frame_index"]] * 2 and [k["resolved_frame_index"] for k in keyframes] == [0, 21]
        and torch.equal(positive[0][0], direct_cond[0][0]) and all(torch.equal(a["latent"], b["latent"]) for a, b in zip(keyframes, direct_cond[0][1]["minimax_keyframes"]))
        and torch.equal(keyframes[0]["latent"], AVVAE([]).encode(as_loaded[0])) and torch.equal(keyframes[1]["latent"], AVVAE([]).encode(as_loaded[1])))
    checks["fl2va: the sampler gets the empty latent of the recipe, video [1, 24, 7, 18, 32] and audio [1, 32, 2, 37] in zeros, as ComfyUI saved them"] = (
        latent is p.video_latent and stream_shapes(latent) == stream_shapes(direct_latent["samples"]) == [[1, 24, 7, 18, 32], [1, 32, 2, 37]] and not any(t.any() for t in latent.unbind())
        and len(p.native_frames) == 1 and list(p.native_frames[0].shape) == [25, 144, 256, 3] and [list(x.shape) for x in image] == [[3, 144, 256]])
    p, image, seen, lines = av_generate(frames=22, first_frame=png(first_png))
    _, positive, latent, kwargs = next(x for x in seen if x[0] == "sample_native")
    checks["fl2va-primero: one keyframe at frame 0, a base64 frame loaded like a PIL one"] = (
        order(seen)[:3] == [("tokenize", prompt), "encode", ("vae.encode", [1, 288, 512, 3])] and seen[0][2] == [[1, 288, 512, 3]]
        and [k["resolved_frame_index"] for k in positive[0][1]["minimax_keyframes"]] == [0] and torch.equal(positive[0][1]["minimax_keyframes"][0]["latent"], AVVAE([]).encode(as_loaded[0])) and kwargs == sampled)
    p, image, seen, lines = av_generate(frames=22)
    _, positive, latent, kwargs = next(x for x in seen if x[0] == "sample_native")
    checks["t2va-22f: MiniMaxH3ImageToVideo without frames, the prompt tokenized with no images, no VAE encode and no keyframes"] = (
        order(seen) == [("tokenize", prompt), "encode", ("tokenize", "neg"), "encode", "sample_native", ("decode", [1, 24, 7, 18, 32])] and seen[0][2] == []
        and positive[0][1] == {} and stream_shapes(latent) == [[1, 24, 7, 18, 32], [1, 32, 2, 37]] and kwargs == sampled and lines == [])
    p, image, seen, lines = av_generate(frames=1)
    _, positive, latent, kwargs = next(x for x in seen if x[0] == "sample_native")
    checks["foto-1f: one frame is the still of CLIPTextEncode and EmptyLatentImage, video [1, 24, 1, 18, 32] and audio [1, 32, 2, 2], decoded whole like VAEDecode"] = (
        order(seen) == [("tokenize", prompt), "encode", ("tokenize", "neg"), "encode", "sample_native", ("decode", [1, 24, 1, 18, 32])] and seen[0][2] is None
        and p.video_latent is None and stream_shapes(comfy.sample.fix_empty_latent_channels(cpu_unet("MiniMaxH3", comfy.model_base.ModelType.FLOW_AV), latent)) == [[1, 24, 1, 18, 32], [1, 32, 2, 2]]
        and [list(x.shape) for x in image] == [[3, 144, 256]] and not getattr(p, "native_frames", None) and kwargs == sampled and lines == [])
    p, image, seen, lines = av_generate(frames=22, first_frame=first_png, recipes={"fl2va": None})
    _, positive, latent, kwargs = next(x for x in seen if x[0] == "sample_native")
    still = av_generate(frames=1, last_frame=last_png)
    checks["fl2va null in the request, or a still, gives the plain encode and empty latent, the first and last frames left out with a notice"] = (
        order(seen)[:2] == [("tokenize", prompt), "encode"] and seen[0][2] is None and positive[0][1] == {} and not latent.is_nested and list(latent.shape) == [1, 32, 7, 18, 32]
        and lines == still[3] == ["Notice: MiniMax H3 takes the first and last frames only in a video from its video recipe: they are left out"] and ("vae.encode", [1, 288, 512, 3]) not in still[2])
    unlimited = types.SimpleNamespace(family=dataclasses.replace(h3, max_batch=None))
    batch = av_generate(frames=22, first_frame=first_png, batch_size=2, seeds=[12345, 12346], sd_model=unlimited)
    checks["fl2va: the recipe makes one video, so a batch of 2 stops with a legible error before the encode, also on a family without max_batch"] = (
        isinstance(batch[1], ValueError) and str(batch[1]) == "MiniMax H3 takes a batch size of 1 with its video recipe: the request asks for 2" and batch[2] == [])

    def named_dit(name):
        return types.SimpleNamespace(family=dataclasses.replace(h3), sd_checkpoint_info=types.SimpleNamespace(filename=f"/models/diffusion_models/{name}.safetensors"))

    ref2va = [av_generate(frames=22, variant="ref2va", reference_images=[first_png]), av_generate(frames=22, sd_model=named_dit("minimax_h3_ref2va_pruned_bf16"), reference_images=[png(first_png)])]
    fl2va = [av_generate(frames=22, sd_model=named_dit("minimax_h3_fl2va_pruned_bf16")), av_generate(frames=22, sd_model=named_dit("minimax_h3_ref2va_pruned_bf16"), variant="fl2va")]
    ref_cond, ref_latent = minimax_h3.minimax_h3_reference_to_video(AVClip([]), prompt, 512, 288, 22, ref_image_size="match", vae=AVVAE([]), audio_vae=None, ref_images={"ref_image_0": as_loaded[0]})
    refs = [next(x for x in r[2] if x[0] == "sample_native")[1][0][1].get("minimax_refs", []) for r in ref2va]
    checks["ref2va: the variant, given or detected from the DiT name, runs MiniMaxH3ReferenceToVideo instead of fl2va, a given fl2va variant and the fl2va DiT keep fl2va"] = (
        all(not isinstance(x[1], Exception) and order(x[2]) == [("vae.encode", [1, 288, 512, 3]), ("tokenize", prompt), "encode", ("tokenize", "neg"), "encode", "sample_native", ("decode", [1, 24, 7, 18, 32])] and x[3] == [] for x in ref2va)
        and all(len(r) == 1 and r[0]["kind"] == "image" and torch.equal(r[0]["latent"], ref_cond[0][1]["minimax_refs"][0]["latent"]) for r in refs)
        and all(not isinstance(x[1], Exception) and order(x[2])[:2] == [("tokenize", prompt), "encode"] and x[2][0][3] is None and x[3] == [] for x in fl2va))
    p, image, seen, lines = av_generate(frames=22, shift=10.0)
    shifted_unet = p.sd_model.forge_objects.unet
    ms, ref = shifted_unet.get_model_object("model_sampling"), minimax_h3.minimax_h3_sigma_shift(h3_unet, 10.0, 3.0).get_model_object("model_sampling")
    options = shifted_unet.model_options["transformer_options"]
    checks["shift on MiniMaxH3: the UI and API shift is the video shift of MiniMaxH3SigmaShift with the audio shift of the class, in the sampler and the DiT, and in the infotext"] = (
        isinstance(ms, comfy.model_sampling.ModelSamplingAV) and (ms.shift, ms.audio_shift, ms.audio_scale) == (10.0, 3.0, 10.0 / 3.0) and torch.equal(ms.sigmas, ref.sigmas)
        and (options["minimax_h3_sigma_shift_video"], options["minimax_h3_sigma_shift_audio"]) == (10.0, 3.0) and p.extra_generation_params["Shift"] == 10.0
        and "sample_native" in order(seen) and lines == [])
    over = [av_generate(frames=frames, batch_size=2, seeds=[12345, 12346]) for frames in (22, 1)]
    checks["MiniMaxH3: a batch of 2 above max_batch stops with a legible error before the encode and the sampling, for a video and a still"] = all(
        isinstance(x[1], ValueError) and str(x[1]) == "MiniMax H3 takes a batch size of at most 1: the request asks for 2" and x[2] == [] for x in over)

    saved_model = sd_models.model_data.sd_model
    sd_models.model_data.sd_model = types.SimpleNamespace(family=family["MiniMaxH3"])
    try:
        request = processing.StableDiffusionProcessingTxt2Img(prompt=prompt, batch_size=2, seed=12345)
        notices = io.StringIO()
        with contextlib.redirect_stdout(notices):
            native_pipeline.limit_batch(request)
        request.setup_prompts()
    finally:
        sd_models.model_data.sd_model = saved_model
    all_seeds = [12345 + x for x in range(len(request.all_prompts))]
    iterations = [av_generate(frames=22, batch_size=request.batch_size, seeds=all_seeds[n * request.batch_size:(n + 1) * request.batch_size]) for n in range(request.n_iter)]
    direct = av_generate(frames=22, batch_size=2, seeds=[12345, 12346])
    checks["MiniMaxH3: a batch of 2 runs as two iterations with one notice through limit_batch, each one generates, and only a direct generate with batch 2 stops at max_batch"] = (
        (request.batch_size, request.n_iter, request.all_prompts) == (1, 2, [prompt, prompt]) and notices.getvalue().splitlines() == ["Notice: MiniMax H3 takes a batch size of at most 1: batch size 2 with batch count 1 runs as batch size 1 with batch count 2"]
        and [x[3] for x in iterations] == [[], []] and all(not isinstance(x[1], ValueError) for x in iterations)
        and [next(s for s in x[2] if s[0] == "sample_native")[3]["seed"] for x in iterations] == [12345, 12346]
        and isinstance(direct[1], ValueError) and str(direct[1]) == "MiniMax H3 takes a batch size of at most 1: the request asks for 2")

    from modules_forge.comfy_recipes import audio
    seen, heard = [], ToyAudioVAE(audio_sample_rate=32000)
    p = toy_p([prompt], name="MiniMaxH3", seed=12345, sampler_name="RES Multistep", cfg_scale=1.0, width=512, height=288, frames=22, fps=None, is_api=True)
    p.sd_model.forge_objects = types.SimpleNamespace(unet=cpu_unet("MiniMaxH3", comfy.model_base.ModelType.FLOW_AV), clip=AVClip(seen), vae=AVVAE(seen), audio_vae=heard)
    original_native, sampling_host.sample_native = sampling_host.sample_native, lambda unet, positive, negative, latent, **kwargs: comfy.sample.fix_empty_latent_channels(unet, latent)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            native_pipeline.generate(p)
    finally:
        sampling_host.sample_native = original_native
    made = native_pipeline.media(p, 0, "text")
    expected = audio.vae_decode_audio(ToyAudioVAE(audio_sample_rate=32000), {"samples": comfy.nested_tensor.NestedTensor((torch.zeros([1, 24, 7, 18, 32]), torch.zeros([1, 32, 2, 37])))})
    checks["MiniMaxH3 t2va through the fl2va recipe with an audio VAE: stream 0 to the video VAE, the last stream to vae_decode_audio, one av MediaResult"] = (
        [x[:2] for x in seen if x[0] in ("decode", "decode_tiled")] == [("decode", [1, 24, 7, 18, 32])] and heard.calls == [("decode", [1, 32, 2, 37])]
        and len(made) == 1 and made[0].kind == "av" and list(made[0].frames.shape) == [25, 144, 256, 3] and made[0].sample_rate == 32000 and torch.equal(made[0].audio, expected["waveform"][0]))
    import json
    import comfy.ldm.minimax.sampling
    import comfy.model_detection
    import safetensors.torch
    from modules_forge import family_hints, model_index

    pdd_grid = [1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0]
    checks["MiniMaxH3Image hints: MiniMaxH3ImageConditioning as the image_pdd recipe on by default, 6 steps of Euler and simple at CFG 1 like the oracle KSampler, config asked of the diffusion model"] = (
        family_hints.RECIPES["image_pdd"] == {"function": "minimax_h3.minimax_h3_image_conditioning", "applies_to": "image"} and native_pipeline.recipe("image_pdd") is minimax_h3.minimax_h3_image_conditioning
        and h3i.defaults == {"steps": 6, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "recipes": {"image_pdd": {}}} and h3i.recipes == ("image_pdd",) and h3i.required == {"diffusion_model": "config"})

    def h3i_file(folder, name, metadata):
        sd = {"video_patch_proj.weight": torch.zeros([64, 96]), "condition_proj.weight": torch.zeros([64, 32]), "adaln_t_table": torch.zeros([1025, 8]), "rope.inv_freq": torch.zeros([24]),
              "blocks.0.attn.q_norm.weight": torch.zeros([16]), "blocks.0.attn.qkv_proj.weight": torch.zeros([3 * 64, 64]), "blocks.0.mlp.fc1.weight": torch.zeros([256, 64]),
              "final_layer.video_out.weight": torch.zeros([24 * 4 * 6, 64])}
        path = os.path.join(folder, name)
        safetensors.torch.save_file(sd, path, metadata=metadata)
        return path, sd

    with tempfile.TemporaryDirectory() as folder:
        (with_config, sd), (bare, _) = h3i_file(folder, "h3i_config.safetensors", {"config": json.dumps({"transformer": {"pdd_steps": 6, "pdd_sigmas": pdd_grid}})}), h3i_file(folder, "h3i_bare.safetensors", {"format": "pt"})
        scanned = [(model_index.scan(x)["role"], model_index.scan(x)["cls"]) for x in (with_config, bare)]
        rejected = [role_loader.rejection(x) for x in (with_config, bare)]
        try:
            role_loader.reject(bare)
            raised = None
        except RuntimeError as e:
            raised = str(e)
        configs = [comfy.model_detection.model_config_from_unet(sd, "", metadata=x) for x in (safetensors.safe_open(with_config, "pt").metadata(), safetensors.safe_open(bare, "pt").metadata())]
    try:
        comfy.ldm.minimax.sampling.MiniMaxH3ImageModelSampling(configs[1])
        unread = None
    except KeyError as e:
        unread = str(e)
    pdd_sampling = comfy.ldm.minimax.sampling.MiniMaxH3ImageModelSampling(configs[0])
    checks["MiniMaxH3Image: the PDD grid comes from the config metadata of the file, and a diffusion model without config is refused with a legible error before loading"] = (
        scanned == [("diffusion_model", "MiniMaxH3Image")] * 2 and rejected == [None, "MiniMax H3 Image needs the config metadata of its diffusion model, which this file does not have"]
        and raised == "h3i_bare.safetensors: MiniMax H3 Image needs the config metadata of its diffusion model, which this file does not have"
        and configs[0].unet_config["pdd_sigmas"] == pdd_grid and configs[0].unet_config["latents_dim"] == 24 and torch.equal(pdd_sampling.grid, torch.tensor(pdd_grid, dtype=torch.float32).flip(0))
        and "pdd_sigmas" not in configs[1].unet_config and configs[1].unet_config["latents_dim"] == 144 and unread == "'pdd_sigmas'")

    class ImageClip(AVClip):
        def tokenize(self, text, images=None, picture_label=None):
            self.seen.append(("tokenize", text, None if images is None else [list(x.shape) for x in images], picture_label))
            return text

    def pdd_unet():
        config = by_name["MiniMaxH3Image"]({"disable_unet_model_creation": True, "pdd_sigmas": pdd_grid})
        model = comfy.model_base.MiniMaxH3Image(config, device=torch.device("cpu"))
        model.diffusion_model = ToyDiT()
        return comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))

    def image_generate(**fields):
        seen = []
        p = toy_p([prompt], name="MiniMaxH3Image", seed=12345, steps=6, cfg_scale=1.0, width=512, height=512, **fields)
        p.sd_model.forge_objects = types.SimpleNamespace(unet=pdd_unet(), clip=ImageClip(seen), vae=AVVAE(seen))

        def spy_native(unet, positive, negative, latent, **kwargs):
            seen.append(("sample_native", positive, latent, kwargs, unet))
            return latent

        original_native, sampling_host.sample_native = sampling_host.sample_native, spy_native
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                image = native_pipeline.generate(p)
        finally:
            sampling_host.sample_native = original_native
        return p, image, seen, [x for x in out.getvalue().splitlines() if "live previews" not in x]

    p, image, seen, lines = image_generate()
    _, positive, latent, kwargs, used = next(x for x in seen if x[0] == "sample_native")
    direct_cond, direct_latent = minimax_h3.minimax_h3_image_conditioning(ImageClip([]), prompt, 512, 512, vae=AVVAE([]))
    ms = used.get_model_object("model_sampling")
    checks["t2i-w4a8: MiniMaxH3ImageConditioning with the prompt, Picture %d: and no images, the plain negative, the sampler and VAEDecode, the latent of the recipe [1, 24, 1, 32, 32] as ComfyUI saved it"] = (
        [x[:4] if x[0] == "tokenize" else x[:2] if x[0] == "decode" else x[0] for x in seen] == [("tokenize", prompt, [], "Picture %d: "), "encode", ("tokenize", "neg", None, None), "encode", "sample_native", ("decode", [1, 24, 1, 32, 32])]
        and positive[0][1] == {} and torch.equal(positive[0][0], direct_cond[0][0]) and latent is p.video_latent and list(latent.shape) == list(direct_latent["samples"].shape) == [1, 24, 1, 32, 32]
        and not latent.any() and [list(x.shape) for x in image] == [[3, 256, 256]] and lines == [])
    checks["t2i-w4a8: the sampler runs on the PDD model sampling of the file with the sigmas of the oracle KSampler, euler and simple at 6 steps, and no attention override without the sage flags"] = (
        isinstance(ms, comfy.ldm.minimax.sampling.MiniMaxH3ImageModelSampling) and torch.equal(ms.grid, pdd_sampling.grid) and torch.equal(kwargs["sigmas"], comfy.samplers.calculate_sigmas(pdd_sampling, "simple", 6))
        and {k: kwargs[k] for k in ("seed", "sampler", "scheduler", "steps", "cfg")} == {"seed": 12345, "sampler": "euler", "scheduler": "simple", "steps": 6, "cfg": 1.0}
        and "optimized_attention_override" not in used.model_options.get("transformer_options", {}))
    p, image, seen, lines = image_generate(shift=3.0)
    _, positive, latent, kwargs, used = next(x for x in seen if x[0] == "sample_native")
    checks["MiniMaxH3Image takes no shift: no slider label, a shift in the request leaves the PDD sampling with a notice"] = (
        family_controls.shift_label(pdd_sampling) is None and family_controls.shift_label(av_sampling()) == "Shift (video and audio)" and family_controls.shift_label(comfy.model_sampling.ModelSamplingDiscreteFlow()) == "Shift (flow)"
        and isinstance(used.get_model_object("model_sampling"), comfy.ldm.minimax.sampling.MiniMaxH3ImageModelSampling) and torch.equal(kwargs["sigmas"], comfy.samplers.calculate_sigmas(pdd_sampling, "simple", 6))
        and "Shift" not in p.extra_generation_params and lines == ["Notice: MiniMax H3 Image takes no shift: 3.0 does not apply"])
    from unittest import mock
    import comfy.ldm.modules.attention as comfy_attention
    from modules_forge import attention_kernel, attention_sage, attention_sage3, forge_loader, torch_compile
    from modules_forge.unet_patcher import UnetPatcher

    def load_native(sage=False, sage3=None, ck=False, available=True, compiled=False, twice=False, kernel="Automatic", registry=None, kitchen=None):
        unet = UnetPatcher.from_model_patcher(pdd_unet())
        if kitchen is not None:
            unet.model.diffusion_model.kitchen_attention = comfy_attention.ComfyAttention()
            unet.model.diffusion_model.kitchen_attention.function = kitchen
        forge_objects = types.SimpleNamespace(unet=unet, clip=None, vae=None)
        checkpoint = types.SimpleNamespace(calculate_shorthash=lambda: "0", filename="h3i.safetensors")
        out = io.StringIO()
        lookup = comfy_attention.get_attention_function if registry is None else (lambda name, default=...: registry.get(name, default))
        with mock.patch.multiple(forge_loader.args, use_sage_attention=sage, use_sage_attention3=sage3 is not None, use_ck_attention=ck, torch_compile=compiled), \
                mock.patch.dict(shared.opts.data, {"attention_kernel": kernel}), mock.patch.object(comfy_attention, "get_attention_function", lookup), \
                mock.patch.object(attention_sage, "available", return_value=available), mock.patch.object(attention_sage, "register") as register, \
                mock.patch.object(attention_sage, "attention_sage_reforge", wraps=attention_sage.attention_sage_reforge) as sage_spy, \
                mock.patch.object(attention_sage3, "function", return_value=sage3), \
                mock.patch.object(torch_compile, "compile_kwargs", return_value=None) as compile_kwargs, \
                mock.patch.object(unet, "set_model_optimized_attention", wraps=unet.set_model_optimized_attention) as setter, \
                mock.patch.object(forge_loader.forge_model, "NativeModel", lambda f, o: types.SimpleNamespace()), \
                mock.patch.object(forge_loader, "weights_info", return_value={"text": "bf16"}), \
                mock.patch.object(forge_loader, "native_roles", return_value={}), contextlib.redirect_stdout(out):
            if twice:
                forge_loader.apply_attention_override(unet)
                first = unet.model_options["transformer_options"].get("optimized_attention_override")
            sd_model = forge_loader.native_model(types.SimpleNamespace(record=lambda name: None), checkpoint, forge_objects, "Automatic", torch.device("cpu"))
            # the compile is set up by the first generation, on a model loaded with compile support
            torch_compile.mark(unet, True)
            sd_model.forge_objects_original = forge_objects
            torch_compile.reconcile(sd_model, forge_loader.args)
        override = unet.model_options["transformer_options"].get("optimized_attention_override")
        return types.SimpleNamespace(override=override, first=first if twice else None, setter=setter, register=register, sage_spy=sage_spy,
                                     compile_sage=compile_kwargs.call_args.args[1] if compile_kwargs.called else None, lines=out.getvalue().splitlines(),
                                     kernel=unet.attention_kernel, model_kernel=sd_model.attention_kernel)

    q, k, v = (torch.randn(1, 6, 2 * 64, generator=torch.Generator().manual_seed(i)) for i in range(3))
    global_attention = comfy_attention.optimized_attention
    plain = load_native()
    global_name = attention_kernel.global_name()
    checks["sage: without --use-sage-attention a family loaded by role gets no attention override and records the global kernel of ComfyUI"] = (
        plain.override is None and plain.setter.call_count == 0 and plain.kernel == plain.model_kernel == global_name
        and global_name == attention_kernel.GLOBAL_NAMES.get(global_attention.__name__, global_attention.__name__))
    loaded = load_native(sage=True)
    called = loaded.override(None, q, k, v, 2) if loaded.override is not None else None
    checks["sage: with --use-sage-attention native_model puts the reForge sage wrapper on the diffusion model of a family loaded by role through the per-model override, the global attention of ComfyUI stays"] = (
        loaded.override is not None and loaded.setter.call_count == 1 and loaded.register.call_count == 1 and loaded.sage_spy.call_count == 1
        and torch.allclose(called, comfy_attention.attention_pytorch(q, k, v, 2)) and comfy_attention.optimized_attention is global_attention)
    checks["attention kernel: Automatic with --use-sage-attention keeps the flags' decision and records sage on the model"] = loaded.kernel == loaded.model_kernel == "sage"
    with mock.patch.object(comfy_attention, "attention_pytorch", wraps=comfy_attention.attention_pytorch) as pytorch_spy:
        chosen = load_native(kernel="pytorch", compiled=True)
        called = chosen.override(None, q, k, v, 2) if chosen.override is not None else None
    checks["attention kernel: pytorch on a family loaded by role sets pytorch attention as the override, records pytorch and compiles without sage, so CUDA graphs stay on"] = (
        chosen.override is not None and chosen.setter.call_count == 1 and pytorch_spy.call_count == 1 and torch.allclose(called, comfy_attention.attention_pytorch(q, k, v, 2))
        and chosen.kernel == chosen.model_kernel == "pytorch" and chosen.compile_sage is False and chosen.sage_spy.call_count == 0)
    chosen = load_native(kernel="sage")
    if chosen.override is not None:
        chosen.override(None, q, k, v, 2)
    checks["attention kernel: sage with the package available sets the reForge sage wrapper without --use-sage-attention"] = (
        chosen.override is not None and chosen.register.call_count == 1 and chosen.sage_spy.call_count == 1 and chosen.kernel == chosen.model_kernel == "sage")
    chosen = load_native(kernel="pytorch", sage=True)
    checks["attention kernel: the setting wins over --use-sage-attention"] = chosen.kernel == "pytorch" and chosen.sage_spy.call_count == 0 and chosen.register.call_count == 0
    kernel_notice = "Attention kernel xformers is not available, following the command line flags"
    attention_kernel.unavailable_notice.cache_clear()
    with mock.patch.object(forge_loader.args, "xformers", True, create=True):
        missing = [load_native(kernel="xformers", registry={}) for _ in range(2)]
    checks["attention kernel: xformers missing from the registry of ComfyUI prints the notice once and follows the flags, no override without them"] = (
        all(x.override is None and x.setter.call_count == 0 and x.kernel == x.model_kernel == global_name for x in missing)
        and sum(x.lines.count(kernel_notice) for x in missing) == 1)
    attention_kernel.unavailable_notice.cache_clear()
    with mock.patch.object(forge_loader.args, "xformers", False, create=True):
        unflagged = load_native(kernel="xformers", registry={})
    checks["attention kernel: xformers without --xformers falls back with a notice that names --xformers"] = (
        unflagged.override is None and unflagged.kernel == global_name
        and unflagged.lines.count("Attention kernel xformers needs --xformers on the command line, following the command line flags") == 1)
    fallback = load_native(kernel="xformers", registry={}, sage=True)
    checks["attention kernel: xformers missing with --use-sage-attention falls back to the sage override of the flags"] = (
        fallback.override is not None and fallback.sage_spy.call_count == 0 and fallback.register.call_count == 1 and fallback.kernel == "sage")
    stub_x = mock.Mock(return_value="xformers")
    present = load_native(kernel="xformers", registry={"xformers": stub_x})
    checks["attention kernel: xformers registered by ComfyUI becomes the override"] = (
        present.override is not None and present.override(None, q, k, v, 2) == "xformers" and present.kernel == "xformers")
    stub_f = mock.Mock(return_value="flash")
    flash = load_native(kernel="flash", registry={"flash": stub_f})
    checks["attention kernel: xformers and flash chosen by the setting on a native family are set guarded and keep their name on the model"] = (
        getattr(present.setter.call_args.args[0], "kernel_name", None) == "xformers" and stub_x.call_count == 1
        and getattr(flash.setter.call_args.args[0], "kernel_name", None) == "flash" and flash.override(None, q, k, v, 2) == "flash" and flash.kernel == flash.model_kernel == "flash")

    def raising_xformers(*args, **kwargs):
        raise RuntimeError("CompilationError: mslk")
    raising_xformers.__name__ = "attention_xformers"
    import logging
    with mock.patch.object(comfy_attention, "optimized_attention", raising_xformers), mock.patch.object(comfy_attention, "attention_xformers", raising_xformers), \
            mock.patch.object(logging, "error") as kernel_error:
        backend = load_native()
        backend_twice = load_native(twice=True)
        kitchen = load_native(kitchen=mock.Mock(return_value="sol"))
        results = [backend.override(None, q, k, v, 2) for _ in range(2)]
    checks["attention kernel: with the backend on xformers a native family gets the guarded xformers override, records xformers, and a kernel error runs pytorch attention with one log"] = (
        getattr(backend.setter.call_args.args[0], "kernel_name", None) == "xformers" and backend.kernel == backend.model_kernel == "xformers"
        and all(torch.allclose(x, comfy_attention.attention_pytorch(q, k, v, 2)) for x in results) and kernel_error.call_count == 1
        and kernel_error.call_args.args[1] == "xformers")
    checks["attention kernel: with the backend on xformers a native family whose checkpoint picks the attention of a layer (comfy_kitchen) gets no override, so the layer keeps its attention"] = (
        kitchen.override is None and kitchen.setter.call_count == 0 and kitchen.kernel == "xformers")
    checks["attention kernel: the guarded backend override is applied once when the checkpoint path and native_model both call apply_attention_override"] = (
        backend_twice.first is not None and backend_twice.override is backend_twice.first and backend_twice.setter.call_count == 1)
    backend_other = []
    for name in ("attention_pytorch", "attention_sub_quad", "attention_split"):
        with mock.patch.object(comfy_attention, "optimized_attention", getattr(comfy_attention, name)):
            backend_other.append(load_native())
    checks["attention kernel: with the backend on pytorch, sub_quad or split a native family gets no override"] = (
        [x.kernel for x in backend_other] == ["pytorch", "sub_quad", "split"] and all(x.override is None and x.setter.call_count == 0 for x in backend_other))

    def plain_unet(cls, kernel="Automatic"):
        setter = mock.Mock()
        unet = types.SimpleNamespace(model_options={"transformer_options": {}}, model=types.SimpleNamespace(model_config=object.__new__(cls)),
                                     set_model_optimized_attention=setter, load_device=torch.device("cpu"))
        with mock.patch.object(comfy_attention, "optimized_attention", comfy_attention.attention_xformers), mock.patch.dict(shared.opts.data, {"attention_kernel": kernel}), \
                mock.patch.object(comfy_attention, "get_attention_function", lambda name, default=...: {"xformers": stub_x}.get(name, default)), \
                mock.patch.multiple(forge_loader.args, use_sage_attention=False, use_sage_attention3=False, use_ck_attention=False), contextlib.redirect_stdout(io.StringIO()):
            forge_loader.apply_attention_override(unet)
        return setter, unet.attention_kernel
    import comfy.supported_models
    sd_backend, sd_chosen, pixart = plain_unet(comfy.supported_models.SDXL), plain_unet(comfy.supported_models.SDXL, "xformers"), plain_unet(comfy.supported_models.PixArtSigma)
    checks["attention kernel: the SD UNet keeps its path, no override with the backend on xformers and the unguarded kernel when the setting picks xformers, PixArt gets no override"] = (
        sd_backend[0].call_count == 0 and sd_backend[1] == "xformers" and sd_chosen[0].call_args.args[0] is stub_x and sd_chosen[1] == "xformers"
        and pixart[0].call_count == 0)
    with mock.patch.object(comfy_attention, "optimized_attention", comfy_attention.attention_pytorch):
        on_gpu = [attention_kernel.infotext(types.SimpleNamespace(attention_kernel=name)) for name in ("sage", "pytorch")]
    with mock.patch.object(comfy_attention, "optimized_attention", comfy_attention.attention_sub_quad):
        on_cpu = [attention_kernel.infotext(types.SimpleNamespace(attention_kernel=name)) for name in ("sub_quad", "pytorch")]
    checks["attention kernel: the infotext carries Attention only when the kernel is not the backend default, sage but not pytorch on NVIDIA, pytorch but not sub_quad on CPU"] = (
        on_gpu == ["sage", None] and on_cpu == [None, "pytorch"]
        and attention_kernel.infotext(types.SimpleNamespace()) is None and attention_kernel.infotext(None) is None)
    again = load_native(sage=True, twice=True)
    checks["sage: the override is applied once when the checkpoint path and native_model both call apply_attention_override"] = (
        again.first is not None and again.override is again.first and again.setter.call_count == 1)
    compiled = load_native(sage=True, compiled=True)
    checks["sage: a family loaded by role with --use-sage-attention and --torch-compile compiles with sage, so CUDA graphs stay off"] = compiled.compile_sage is True and compiled.override is not None
    stub3 = mock.Mock(return_value="sage3")
    with_sage3 = load_native(sage3=stub3, compiled=True)
    checks["sage: with --use-sage-attention3 a family loaded by role gets sage 3 as its override and compiles with sage"] = (
        with_sage3.override is not None and with_sage3.override(None, q, k, v, 2) == "sage3" and stub3.call_count == 1 and with_sage3.compile_sage is True and with_sage3.sage_spy.call_count == 0
        and with_sage3.kernel == "sage3")
    notice = "Sage attention requested but the sageattention package is not available, using the default attention"
    forge_loader.sage_unavailable_notice.cache_clear()
    missing = [load_native(sage=True, available=False) for _ in range(2)]
    checks["sage: without the sageattention package no override is set and the notice prints once per process"] = (
        all(x.override is None and x.setter.call_count == 0 for x in missing) and sum(x.lines.count(notice) for x in missing) == 1)
    import comfy.supported_models

    def ignored(cls, kernel="Automatic", requested="sage"):
        setter = mock.Mock()
        unet = types.SimpleNamespace(model_options={"transformer_options": {}}, model=types.SimpleNamespace(model_config=object.__new__(cls)), set_model_optimized_attention=setter)
        out = io.StringIO()
        with mock.patch.multiple(forge_loader.args, use_sage_attention=True, use_sage_attention3=False, use_ck_attention=False), mock.patch.dict(shared.opts.data, {"attention_kernel": kernel}), \
                mock.patch.object(attention_sage, "available", return_value=True), mock.patch.object(attention_sage, "register"), contextlib.redirect_stdout(out):
            forge_loader.apply_attention_override(unet)
        return (setter.call_count == 0 and unet.attention_kernel == global_name
                and out.getvalue().splitlines() == [f"Attention kernel {requested} does not reach the attention of {cls.__name__}, using the default attention"])
    checks["sage: PixArt, Hunyuan-DiT and ERNIE, whose attention does not take the per-model override, get no override and a notice naming the requested kernel"] = all(
        ignored(cls) and ignored(cls, "pytorch", "pytorch") for cls in (comfy.supported_models.PixArtSigma, comfy.supported_models.HunyuanDiT1, comfy.supported_models.ErnieImage))

    def sage3_route(head, skip_reshape=False, **kwargs):
        q3 = torch.zeros(1, 2, 4, head) if skip_reshape else torch.zeros(1, 4, 2 * head)
        with mock.patch.object(comfy_attention, "attention_pytorch", return_value="pytorch"), mock.patch.object(comfy_attention, "attention3_sage", return_value="sage3"):
            return attention_sage3.attention_sage3_reforge(q3, q3, q3, 2, skip_reshape=skip_reshape, **kwargs)
    checks["sage: the sage 3 override runs ComfyUI's sage 3 only for head sizes 64 and 128 without GQA, scale or low_precision_attention=False, the rest runs pytorch attention"] = (
        [sage3_route(head) for head in (64, 128, 72, 96, 120, 256)] == ["sage3", "sage3", "pytorch", "pytorch", "pytorch", "pytorch"]
        and [sage3_route(128, **kw) for kw in ({"enable_gqa": True}, {"scale": 0.1}, {"low_precision_attention": False}, {"low_precision_attention": True})] == ["pytorch", "pytorch", "pytorch", "sage3"]
        and [sage3_route(head, skip_reshape=True) for head in (64, 96)] == ["sage3", "pytorch"])

    stub_ck = mock.Mock(return_value="ck")
    ck_cli = load_native(ck=True, registry={"comfy_kitchen_int8": stub_ck})
    ck_opt = load_native(kernel="ck", registry={"comfy_kitchen_int8": stub_ck})
    ck_overridden = load_native(kernel="pytorch", ck=True, registry={"comfy_kitchen_int8": stub_ck})
    forge_loader.ck_unavailable_notice.cache_clear()
    ck_missing = [load_native(ck=True, registry={}) for _ in range(2)]
    ck_missing_msg = "Comfy Kitchen attention requested but comfy_kitchen INT8 attention is not available on this device, using the default attention"
    checks["ck: choices and GLOBAL_NAMES expose ck"] = (
        "ck" in attention_kernel.CHOICES and attention_kernel.GLOBAL_NAMES.get("attention_comfy_kitchen_int8") == "ck")
    checks["ck: --use-ck-attention sets guarded ck override on native models without changing global optimized_attention"] = (
        ck_cli.override is not None and getattr(ck_cli.setter.call_args.args[0], "kernel_name", None) == "ck"
        and ck_cli.override(None, q, k, v, 2) == "ck" and ck_cli.kernel == ck_cli.model_kernel == "ck"
        and comfy_attention.optimized_attention is global_attention)
    checks["ck: Attention kernel setting ck sets guarded ck override without --use-ck-attention and Setting wins over --use-ck-attention"] = (
        ck_opt.override is not None and getattr(ck_opt.setter.call_args.args[0], "kernel_name", None) == "ck"
        and ck_opt.override(None, q, k, v, 2) == "ck" and ck_opt.kernel == ck_opt.model_kernel == "ck"
        and ck_overridden.kernel == "pytorch" and stub_ck.call_count == 2)
    checks["ck: missing comfy_kitchen_int8 with --use-ck-attention falls back without override and prints the notice once"] = (
        all(x.override is None and x.setter.call_count == 0 and x.kernel == global_name for x in ck_missing)
        and sum(x.lines.count(ck_missing_msg) for x in ck_missing) == 1)

    with mock.patch.object(comfy_attention, "attention_pytorch", return_value="pytorch"):
        ck_cpu_out = attention_kernel.attention_ck_reforge(q, k, v, 2)
        cuda_tensor = mock.MagicMock()
        cuda_tensor.device = types.SimpleNamespace(type="cuda")
        cuda_tensor.shape = (1, 8, 514)
        cuda_tensor.stride.return_value = 1
        ck_dim_out = attention_kernel.attention_ck_reforge(cuda_tensor, cuda_tensor, cuda_tensor, 2)
        cuda_ok = mock.MagicMock()
        cuda_ok.device = types.SimpleNamespace(type="cuda")
        cuda_ok.shape = (1, 8, 256)
        cuda_ok.dtype = torch.bfloat16
        cuda_ok.stride.return_value = 1
        with mock.patch.object(comfy_attention, "get_attention_function", return_value=stub_ck):
            ck_cuda_out = attention_kernel.attention_ck_reforge(cuda_ok, cuda_ok, cuda_ok, 2)
    checks["ck: attention_ck_reforge falls back to pytorch on CPU or dim_head > 256 and delegates on CUDA"] = (
        ck_cpu_out == "pytorch" and ck_dim_out == "pytorch" and ck_cuda_out == "ck")
    with mock.patch.object(comfy_attention, "optimized_attention", comfy_attention.attention_pytorch):
        ck_info_pt = attention_kernel.infotext(types.SimpleNamespace(attention_kernel="ck"))
    with mock.patch.object(comfy_attention, "optimized_attention", comfy_attention.attention_comfy_kitchen_int8):
        ck_info_native = attention_kernel.infotext(types.SimpleNamespace(attention_kernel="ck"))
    checks["ck: infotext includes Attention ck unless backend global is attention_comfy_kitchen_int8"] = (
        ck_info_pt == "ck" and ck_info_native is None)
    from modules.api import api, models
    from modules_forge import media

    class RefAudioVAE(ToyAudioVAE):
        def __init__(self, seen):
            super().__init__(audio_sample_rate=32000)
            self.seen = seen

        def encode(self, waveform):
            self.seen.append(("audio_vae.encode", waveform))
            return torch.full([1, 32, 2, waveform.shape[1] // 800], float(waveform.shape[1]))

    def ref_generate(**fields):
        seen = []
        p = toy_p([prompt], name="MiniMaxH3", seed=12345, sampler_name="RES Multistep", cfg_scale=1.0, width=512, height=288, **fields)
        p.sd_model.forge_objects = types.SimpleNamespace(unet=cpu_unet("MiniMaxH3", comfy.model_base.ModelType.FLOW_AV), clip=AVClip(seen), vae=AVVAE(seen), audio_vae=RefAudioVAE(seen))

        def spy_native(unet, positive, negative, latent, **kwargs):
            seen.append(("sample_native", positive, latent, {k: kwargs[k] for k in ("seed", "sampler", "scheduler", "steps", "cfg")}))
            return comfy.sample.fix_empty_latent_channels(unet, latent)

        original_native, sampling_host.sample_native = sampling_host.sample_native, spy_native
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                image = native_pipeline.generate(p)
        except ValueError as e:
            image = e
        finally:
            sampling_host.sample_native = original_native
        return p, image, seen, [x for x in out.getvalue().splitlines() if "live previews" not in x]

    checks["ref2va hints: MiniMaxH3ReferenceToVideo as the ref2va recipe of the ref2va variant, a video recipe"] = (
        family_hints.RECIPES["ref2va"] == {"function": "minimax_h3.minimax_h3_reference_to_video", "applies_to": "video", "references": True} and native_pipeline.recipe("ref2va") is minimax_h3.minimax_h3_reference_to_video
        and h3.variants["ref2va"] == {"match": "ref2va", "recipe": "ref2va"} and "ref2va" in h3.recipes)
    slotted = types.SimpleNamespace()
    family_ui.set_reference_images(slotted, None, last_png, first_png)
    received = []
    original_ref2va = minimax_h3.minimax_h3_reference_to_video

    @functools.wraps(original_ref2va)
    def spy_ref2va(*args, **kwargs):
        received.append(dict(kwargs.get("ref_images") or {}))
        return original_ref2va(*args, **kwargs)

    minimax_h3.minimax_h3_reference_to_video = spy_ref2va
    try:
        slots_lines = ref_generate(frames=22, variant="ref2va", reference_images=slotted.reference_images)[3]
    finally:
        minimax_h3.minimax_h3_reference_to_video = original_ref2va
    checks["UI: reference slots for a family whose video recipe takes references, H3 ref2va by variant or DiT name and not fl2va, the filled slots reach ref2va in order, MOSS edit and Anima accept references"] = (
        family_ui.takes_references(h3, "ref2va") and not family_ui.takes_references(h3, "fl2va") and not family_ui.takes_references(h3, "None") and not family_ui.takes_references(h3)
        and family_ui.takes_references(h3, family_controls.detect_variant(h3, "/x/minimax_h3_ref2va_pruned_bf16.safetensors"))
        and not family_ui.takes_references(h3, family_controls.detect_variant(h3, "/x/minimax_h3_fl2va_pruned_bf16.safetensors"))
        and family_ui.takes_references(moss) and family_ui.takes_references(moss, "turbo") and family_ui.takes_references(family["Anima"]) and family_ui.takes_references(family["Anima"], "turbo")
        and len(received) == 1 and list(received[0]) == ["ref_image_0", "ref_image_1"] and torch.equal(received[0]["ref_image_0"], as_loaded[1]) and torch.equal(received[0]["ref_image_1"], as_loaded[0])
        and slots_lines == [])
    p, image, seen, lines = ref_generate(frames=22, variant="ref2va", reference_images=[first_png])
    _, positive, latent, kwargs = next(x for x in seen if x[0] == "sample_native")
    tokenized = next(x for x in seen if x[0] == "tokenize")
    block_keys = [sorted(b) for b in positive[0][1]["minimax_refs"]]
    checks["h3/ref2va: MiniMaxH3ReferenceToVideo as the oracle graph has it, one reference image at match size, <Picture 1> to the TE, the image block to minimax_refs, the AV latent of 22 frames"] = (
        order(seen) == [("vae.encode", [1, 288, 512, 3]), ("tokenize", prompt), "encode", ("tokenize", "neg"), "encode", "sample_native", ("decode", [1, 24, 7, 18, 32])]
        and [{k: list(v.shape) if torch.is_tensor(v) else v for k, v in x.items()} for x in tokenized[3]] == [{"type": "image", "data": [1, 288, 512, 3]}] and tokenized[2] is None
        and sorted(positive[0][1]) == ["minimax_refs"] and block_keys == [["kind", "latent", "latent_h", "latent_w"]]
        and [(b["kind"], b["latent_h"], b["latent_w"]) for b in positive[0][1]["minimax_refs"]] == [("image", 18, 32)]
        and torch.equal(positive[0][0], ref_cond[0][0]) and torch.equal(positive[0][1]["minimax_refs"][0]["latent"], ref_cond[0][1]["minimax_refs"][0]["latent"])
        and latent is p.video_latent and stream_shapes(latent) == stream_shapes(ref_latent["samples"]) == [[1, 24, 7, 18, 32], [1, 32, 2, 37]] and not any(t.any() for t in latent.unbind())
        and kwargs == sampled and lines == [])

    with tempfile.TemporaryDirectory() as folder:
        clip_path, track_path, voice_path = (os.path.join(folder, x) for x in ("ref.mp4", "track.flac", "voice.flac"))
        moving = torch.stack([torch.stack(torch.meshgrid(torch.linspace(0, 1, 48), torch.linspace(0, 1, 64), indexing="ij") + (torch.full([48, 64], t / 30),), -1) for t in range(30)])
        media.mp4(media.MediaResult("video", native_pipeline.frames_uint8(moving), 24.0), clip_path)
        noise = torch.Generator().manual_seed(3)
        media.flac(media.MediaResult("audio", audio=torch.rand([2, 32000], generator=noise) - 0.5, sample_rate=32000), track_path)
        media.flac(media.MediaResult("audio", audio=torch.rand([2, 16000], generator=noise) - 0.5, sample_rate=32000), voice_path)
        with open(clip_path, "rb") as f:
            clip_bytes = f.read()
        with open(track_path, "rb") as f:
            track_bytes = f.read()
        p, image, seen, lines = ref_generate(frames=22, variant="ref2va", reference_images=[first_png], reference_videos=[clip_bytes], reference_video_audios=[track_path], reference_audios=[voice_path])
        read_frames, read_track, read_voice = media.read_video(clip_path)[0], media.read_audio(track_path), media.read_audio(voice_path)
        as_api = api.decode_family_images({"reference_videos": [base64.b64encode(clip_bytes).decode()], "reference_video_audios": [None, "data:audio/flac;base64," + base64.b64encode(track_bytes).decode()]})
        try:
            api.decode_family_images({"reference_audios": ["abc"]})
            refused = None
        except api.HTTPException as e:
            refused = (e.status_code, e.detail)
    _, positive, latent, kwargs = next(x for x in seen if x[0] == "sample_native")
    tokenized = next(x for x in seen if x[0] == "tokenize")
    direct = minimax_h3.minimax_h3_reference_to_video(AVClip([]), prompt, 512, 288, 22, vae=AVVAE([]), audio_vae=RefAudioVAE([]), ref_images={"ref_image_0": as_loaded[0]}, ref_videos={"ref_video_0": read_frames},
                                                      ref_video_audios={"ref_video_audio_0": {"waveform": read_track[0][None], "sample_rate": read_track[1]}}, ref_audios={"ref_audio_0": {"waveform": read_voice[0][None], "sample_rate": read_voice[1]}})[0]
    blocks, expected = positive[0][1]["minimax_refs"], direct[0][1]["minimax_refs"]
    heard = [x[1] for x in seen if x[0] == "audio_vae.encode"]
    checks["ref2va with a video, its soundtrack and an audio: frames read like LoadVideo, audio like LoadAudio, items image, audio, video, audio and blocks image, video_audio, audio as the recipe called directly"] = (
        [x["type"] for x in tokenized[3]] == ["image", "audio", "video", "audio"] and list(tokenized[3][2]["data"].shape) == [2, 64, 64, 3] and tokenized[3][2]["timestamps"] == [0.0, 0.5]
        and [b["kind"] for b in blocks] == ["image", "video_audio", "audio"] and [(b.get("latent_h"), b.get("latent_w"), b.get("ref_audio_t")) for b in blocks] == [(18, 32, None), (4, 4, 40), (None, None, 20)]
        and all(sorted(a) == sorted(b) for a, b in zip(blocks, expected)) and all(torch.equal(a[k], b[k]) for a, b in zip(blocks, expected) for k in ("latent", "audio_latent") if a.get(k) is not None)
        and ("vae.encode", [22, 64, 64, 3]) in order(seen) and len(heard) == 2 and torch.equal(heard[0], read_track[0][None][:1].movedim(1, -1)) and torch.equal(heard[1], read_voice[0][None][:1].movedim(1, -1))
        and stream_shapes(latent) == [[1, 24, 7, 18, 32], [1, 32, 2, 37]] and kwargs == sampled and lines == [])
    checks["API: reference_videos, reference_video_audios and reference_audios are typed fields, decoded from base64 or a data URL into the file bytes, null kept, bad base64 is a 422"] = (
        all(k in models.StableDiffusionTxt2ImgProcessingAPI.model_fields and k in models.StableDiffusionImg2ImgProcessingAPI.model_fields and models.StableDiffusionTxt2ImgProcessingAPI.model_fields[k].description for k in ("reference_videos", "reference_video_audios", "reference_audios"))
        and as_api == {"reference_videos": [clip_bytes], "reference_video_audios": [None, track_bytes]} and refused == (422, "reference_audios: invalid base64 file"))
    left = [ref_generate(frames=22, variant="ref2va", first_frame=first_png), ref_generate(frames=22, reference_videos=[b"x"], reference_audios=[b"y"]), ref_generate(frames=1, variant="ref2va", reference_images=[first_png])]
    checks["inputs a recipe does not take are left out with a notice: frames on ref2va, reference videos and audios on fl2va, reference images on a still"] = (
        [x[3] for x in left] == [["Notice: MiniMax H3 takes the first and last frames only in a video from its video recipe: they are left out"],
                                 ["Notice: MiniMax H3 takes reference_videos, reference_audios only in a video from a recipe that takes them: they are left out"],
                                 ["Notice: MiniMax H3 takes reference_images only in a video from a recipe that takes them: they are left out"]]
        and all(not isinstance(x[1], Exception) for x in left) and ("vae.encode", [1, 288, 512, 3]) not in order(left[0][2]))
    unread = [ref_generate(frames=22, variant="ref2va", reference_videos=[track_bytes]), ref_generate(frames=22, variant="ref2va", reference_videos=[b"x" * 64]), ref_generate(frames=22, variant="ref2va", reference_audios=[clip_bytes])]
    checks["a reference file PyAV cannot read stops with its field and position before the encode: no video stream, bad data, no audio stream"] = (
        [str(x[1]) for x in unread[0::2]] == ["reference_videos[0]: No video stream found in the file.", "reference_audios[0]: No audio stream found in the file."]
        and str(unread[1][1]).startswith("reference_videos[0]: ") and "Invalid data" in str(unread[1][1]) and all(isinstance(x[1], ValueError) and x[2] == [] for x in unread))
    clash = [av_generate(frames=22, recipes={"fl2va": {"width": 64}})[1], ref_generate(frames=22, variant="ref2va", recipes={"ref2va": {"length": 5}})[1]]
    for run in (lambda: image_generate(recipes={"image_pdd": {"vae": None}}), lambda: edit_conds(moss, {"edit": {"vae": None}})):
        try:
            run()
            clash.append(None)
        except ValueError as e:
            clash.append(e)
    checks["a recipe argument the pipeline already sets is a legible error: fl2va, ref2va, image_pdd and the reference images recipe"] = (
        all(isinstance(x, ValueError) for x in clash) and [str(x) for x in clash] == ["recipe fl2va: multiple values for argument 'width'", "recipe ref2va: multiple values for argument 'length'",
                                                                                       "recipe image_pdd: multiple values for argument 'vae'", "recipe edit: multiple values for argument 'vae'"])
    jpeg = io.BytesIO()
    first_png.save(jpeg, format="JPEG", quality=90)
    jpeg = jpeg.getvalue()
    as_pyav, as_pil = media.read_video(io.BytesIO(jpeg))[0], torch.from_numpy(numpy.array(Image.open(io.BytesIO(jpeg)).convert("RGB")).astype(numpy.float32) / 255.0)[None,]
    as_api = api.decode_family_images({"first_frame": base64.b64encode(jpeg).decode(), "reference_images": ["data:image/jpeg;base64," + base64.b64encode(jpeg).decode(), png(first_png)]})
    framed, referred, edited = av_generate(frames=22, first_frame=as_api["first_frame"]), ref_generate(frames=22, variant="ref2va", reference_images=as_api["reference_images"][:1]), edit_conds(moss, None, images=as_api["reference_images"])
    direct_frame = minimax_h3.minimax_h3_image_to_video(AVClip([]), AVVAE([]), prompt, 512, 288, 22, first_frame=as_pyav)[0][0][1]["minimax_keyframes"][0]["latent"]
    direct_ref = minimax_h3.minimax_h3_reference_to_video(AVClip([]), prompt, 512, 288, 22, vae=AVVAE([]), ref_images={"ref_image_0": as_pyav})[0][0][1]["minimax_refs"][0]["latent"]
    direct_vae = RefVAE()
    moss_image.text_encode_moss_image_edit(RefClip(), "a cat", "Moss-Image-Edit", {"image_0": as_pyav, "image_1": as_loaded[0]}, direct_vae)
    checks["a JPEG frame or reference image from the API reaches the recipes as the file read through PyAV like LoadImage of the pin, not the Pillow decode, and a PNG as before"] = (
        as_api == {"first_frame": jpeg, "reference_images": [jpeg, base64.b64decode(png(first_png))]} and not torch.equal(as_pyav, as_pil)
        and torch.equal(next(x for x in framed[2] if x[0] == "sample_native")[1][0][1]["minimax_keyframes"][0]["latent"], direct_frame)
        and torch.equal(next(x for x in referred[2] if x[0] == "sample_native")[1][0][1]["minimax_refs"][0]["latent"], direct_ref)
        and len(edited[3].seen) == 2 * len(direct_vae.seen) == 4 and all(torch.equal(a, b) for a, b in zip(edited[3].seen, direct_vae.seen * 2)) and framed[3] == referred[3] == edited[4] == [])

    import comfy.model_management
    import comfy.ops

    modes = []

    def quantized_encoder():
        modes.append(torch.is_inference_mode_enabled())
        ops = comfy.ops.mixed_precision_ops({}, compute_dtype=torch.float32)
        model = torch.nn.Sequential(*[ops.Linear(64, 64, device="cpu", dtype=torch.float32) for _ in range(4)])
        noise = torch.Generator().manual_seed(0)
        for layer in model:
            layer.load_state_dict({"weight": torch.randint(-127, 128, (64, 64), generator=noise, dtype=torch.int8), "weight_scale": torch.tensor(0.01), "bias": torch.zeros(64),
                                   "comfy_quant": torch.tensor(list(b'{"format": "int8_tensorwise"}'), dtype=torch.uint8)})
        patcher = comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
        comfy.model_management.load_models_gpu([patcher], force_full_load=True)
        return types.SimpleNamespace(patcher=patcher)

    class QuantizedEncoder:
        def _load_clip_from_checkpoint(self):
            self.clip_model = quantized_encoder()

    dit = types.SimpleNamespace(model=types.SimpleNamespace(), is_dynamic=lambda: False)
    stubs = {"model_options": lambda *args: {}, "load_diffusion_model": lambda *args, **kwargs: modes.append(torch.is_inference_mode_enabled()) or dit,
             "text_encoder_option": lambda *args: types.SimpleNamespace(create_text_encoder=lambda family: QuantizedEncoder()), "vae_file": lambda *args: "vae.safetensors",
             "load_vae": lambda *args: modes.append(torch.is_inference_mode_enabled()) or "vae"}
    saved = {k: getattr(role_loader, k) for k in stubs}
    for k, v in stubs.items():
        setattr(role_loader, k, v)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            parts = role_loader.load_roles(types.SimpleNamespace(filename="dit.safetensors"), types.SimpleNamespace(roles={}), None, None, "Automatic")
    finally:
        for k, v in saved.items():
            setattr(role_loader, k, v)
    te = parts["text_encoder"].clip_model.patcher
    x = torch.randn([2, 64], generator=torch.Generator().manual_seed(1))
    try:
        with torch.inference_mode():
            before = te.model(x)
            freed = te.partially_unload(torch.device("cpu"), te.model_size() // 2)
            comfy.model_management.load_models_gpu([te])
            reloaded = freed > 0 and te.model.model_lowvram is False and torch.equal(te.model(x), before)
    except RuntimeError as e:
        reloaded = str(e)
    checks["models by role are built in inference mode like the loaders of the pin: a quantized text encoder unloaded in part inside the generation reloads and encodes the same"] = (
        modes == [True, True, True] and all(type(layer.weight).__name__ == "QuantizedTensor" and layer.layout_type == "TensorWiseINT8Layout" for layer in te.model) and reloaded is True)

    import comfy.ldm.lightricks.vae.audio_vae
    from modules_forge.comfy_recipes import lt, lt_audio

    ltx = family["LTXAV"]
    checks["LTXAV hints: av at 24 fps on 8k+1, sides of 64, audio VAE and latent upscaler roles, Euler a at CFG 1 with LTXVConditioning, ManualSigmas, the dual CFG guider and two stages on by default, distilled 8 + 3 steps and dev 8 steps at CFG 3 with LTXVScheduler, audio CFG 7 and one stage, literal route, sigmas from a table, its audio decode and tiled decode declared, no batch limit and no seed asked"] = (
        ltx.kind == "av" and ltx.frames_rule == {"step": 8, "offset": 1, "fps": 24} and ltx.size_multiple == 64 and ltx.text_route == "literal" and ltx.shift_kind == "table"
        and set(ltx.roles) == {"text_encoder", "vae", "audio_vae", "latent_upscaler"} and ltx.defaults == {"steps": 8, "cfg": 1.0, "sampler": "euler_ancestral", "recipes": {"lt_conditioning": {}, "manual_sigmas": {}, "lt_dual_cfg": {}, "lt_stages": {}, "i2v": {"strength": (0.7, 1.0)},
                                                                                       "i2v_resize": {"longer_size": 1536, "scale_method": "lanczos"}, "lt_preprocess": {"img_compression": 18}, "flf2v": {"strength": 0.7},
                                                                                       "flf2v_resize": {"scale_method": "nearest-exact", "crop": "center"}, "flf2v_sampler": {"eta": 0.0, "s_noise": 1.0}}}
        and ltx.variants == {"distilled": {"match": "distilled", "defaults": {"steps": 8, "cfg": 1.0}, "stage_steps": [8, 3]},
                             "dev": {"match": "dev", "defaults": {"steps": 8, "cfg": 3.0, "recipes": {"manual_sigmas": None, "lt_scheduler": {"max_shift": 2.05, "base_shift": 0.95, "stretch": True, "terminal": 0.1}, "lt_dual_cfg": {"audio_cfg": 7.0}, "lt_stages": None}},
                                     "stage_lora": "ltx-2.5-22b-distilled-lora-450-bf16"}}
        and ltx.stages == {"latent": ("lt_video_latent", "lt_audio_latent"), "concat": "lt_concat", "separate": "lt_separate", "scale": 2,
                           "sigmas": ("1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0", "0.85, 0.725, 0.4219, 0.0"), "noise_seeds": (None, 42)}
        and ltx.decode_tiled == {"tile_size": 512, "overlap": 64, "temporal_size": 64, "temporal_overlap": 16} and family["MiniMaxH3"].stages is family["MiniMaxH3"].decode_tiled is None
        and native_pipeline.sampler_name("Euler a") == "euler_ancestral" and ltx.max_batch is None and not ltx.seed_required and ltx.audio_decode == "lt_audio_decode"
        and ltx.required == {"diffusion_model": "config", "audio_vae": "config"} and native_pipeline.recipe("lt_conditioning") is lt.ltxv_conditioning and family["MiniMaxH3"].audio_decode is None)

    # the config of ltx-2.5-audio-vae-bf16 with fewer channels: the AudioVAE and comfy.sd.VAE code with small seeded weights and identity statistics,
    # which comfy ops leave uninitialized
    ltx_audio_config = json.dumps({
        "audio_vae": {"model": {"params": {"ddconfig": {"double_z": True, "mel_bins": 64, "z_channels": 8, "resolution": 256, "downsample_time": False, "in_channels": 2, "out_ch": 2, "ch": 8, "ch_mult": [1, 2, 4], "num_res_blocks": 1,
                                                        "attn_resolutions": [], "dropout": 0.0, "mid_block_add_attention": False, "norm_type": "pixel", "causality_axis": "height"}, "sampling_rate": 16000}},
                      "preprocessing": {"audio": {"sampling_rate": 16000, "max_wav_value": 32768.0, "duration": 5.12, "stereo": True, "causal_padding": 3}, "stft": {"filter_length": 1024, "hop_length": 160, "win_length": 1024, "causal": True},
                                        "mel": {"n_mel_channels": 64, "mel_fmin": 0, "mel_fmax": 8000}}},
        "vocoder": {"vocoder": {"upsample_initial_channel": 64, "resblock": "AMP1", "upsample_rates": [5, 2, 2, 2, 2, 2], "resblock_kernel_sizes": [3], "upsample_kernel_sizes": [11, 4, 4, 4, 4, 4], "resblock_dilation_sizes": [[1, 3, 5]],
                                "stereo": True, "use_tanh_at_final": False, "activation": "snakebeta", "use_bias_at_final": False},
                    "bwe": {"upsample_initial_channel": 32, "resblock": "AMP1", "upsample_rates": [6, 5, 2, 2, 2], "resblock_kernel_sizes": [3], "upsample_kernel_sizes": [12, 11, 4, 4, 4], "resblock_dilation_sizes": [[1, 3, 5]],
                            "stereo": True, "use_tanh_at_final": False, "activation": "snakebeta", "use_bias_at_final": False, "apply_final_activation": False, "input_sampling_rate": 16000, "output_sampling_rate": 48000,
                            "hop_length": 80, "n_fft": 512, "win_size": 512, "num_mels": 64}}})
    ltx_audio_module = comfy.ldm.lightricks.vae.audio_vae.AudioVAE(metadata={"config": ltx_audio_config})
    seeded, ltx_audio_params = torch.Generator().manual_seed(0), dict(ltx_audio_module.named_parameters())
    ltx_audio_vae = comfy.sd.VAE(sd={k: torch.randn(v.shape, generator=seeded) * 0.02 if k in ltx_audio_params else torch.ones(v.shape) if k.endswith("std-of-means") else torch.zeros(v.shape) if k.endswith("mean-of-means") else v
                                     for k, v in ltx_audio_module.state_dict().items()}, metadata={"config": ltx_audio_config})
    ltx_video = lt.empty_ltxv_latent_video(512, 320, 33, 1)
    ltx_sound = lt_audio.ltxv_empty_latent_audio(33, 24, 1, ltx_audio_vae)
    ltx_av = lt.ltxv_concat_av_latent(ltx_video, ltx_sound)
    ltx_parts = lt.ltxv_separate_av_latent(ltx_av)
    checks["LTXAV: EmptyLTXVLatentVideo, LTXVEmptyLatentAudio and LTXVConcatAVLatent at 512x320, 33 frames and 24 fps give the zeros ComfyUI saved for t2v-1etapa, video [1, 128, 5, 10, 16] and audio [1, 8, 34, 16], and LTXVSeparateAVLatent splits them back"] = (
        stream_shapes(ltx_av["samples"]) == [[1, 128, 5, 10, 16], [1, 8, 34, 16]] and not any(x.any() for x in ltx_av["samples"].unbind()) and "noise_mask" not in ltx_av
        and (ltx_av["downscale_ratio_spacial"], ltx_av["type"]) == (32, "audio") and all(torch.equal(a["samples"], b["samples"]) for a, b in zip(ltx_parts, (ltx_video, ltx_sound)))
        and list(native_pipeline.empty_latent(ltx, 1, 512, 320, 33).shape) == [1, 128, 5, 10, 16])
    fitted_audio = [lt.ltxv_concat_av_latent(ltx_av, {"samples": torch.ones([1, 8, n, 16])})["samples"].unbind() for n in (30, 40)]
    checks["LTXVConcatAVLatent over an AV latent keeps its video and fits the new audio to its length: a shorter one padded with zeros, a longer one cut"] = (
        all(torch.equal(v, ltx_video["samples"]) and list(a.shape) == [1, 8, 34, 16] for v, a in fitted_audio)
        and fitted_audio[0][1][:, :, :30].eq(1).all() and fitted_audio[0][1][:, :, 30:].eq(0).all() and fitted_audio[1][1].eq(1).all())

    def ltx_generate(**fields):
        seen = []
        p = toy_p(["a cat"], name="LTXAV", sampler_name="Euler a", cfg_scale=1.0, width=64, height=64, **fields)

        def spy_native(unet, positive, negative, latent, **kwargs):
            seen.append((positive, negative))
            return latent

        original_native, sampling_host.sample_native = sampling_host.sample_native, spy_native
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                native_pipeline.generate(p)
        except ValueError as e:
            seen.append(str(e))
        finally:
            sampling_host.sample_native = original_native
        return p, seen

    _, rated = ltx_generate()
    _, rated_25 = ltx_generate(fps=25.0)
    _, unrated = ltx_generate(recipes={"lt_conditioning": None})
    _, clashed = ltx_generate(recipes={"lt_conditioning": {"frame_rate": 30}})
    plain_pos, plain_neg = unrated[0]
    direct = lt.ltxv_conditioning(plain_pos, plain_neg, 24)
    checks["LTXVConditioning: the positive and the negative reach the sampler with the frame_rate of the hints, the requested fps wins, null turns it off and a frame_rate argument is a legible error"] = (
        [[extra.get("frame_rate") for _, extra in cond] for cond in rated[0]] == [[24], [24]] and [[extra.get("frame_rate") for _, extra in cond] for cond in rated_25[0]] == [[25.0], [25.0]]
        and all(torch.equal(a[0], b[0]) and a[1] == b[1] for x, y in zip(rated[0], direct) for a, b in zip(x, y))
        and not any("frame_rate" in extra for cond in unrated[0] for _, extra in cond) and clashed == ["recipe lt_conditioning: multiple values for argument 'frame_rate'"])

    ltx_streams = comfy.nested_tensor.NestedTensor((torch.zeros([1, 128, 5, 2, 2]), torch.zeros([1, 8, 34, 16])))
    loud, h3_vae, declared = ToyAudioVAE(), ToyAudioVAE(audio_sample_rate=32000), []
    loud.first_stage_model = types.SimpleNamespace(output_sample_rate=48000)
    p_ltx, p_h3 = types.SimpleNamespace(), types.SimpleNamespace()
    native_pipeline.decode_audio(p_ltx, ltx, types.SimpleNamespace(audio_vae=loud), ltx_streams)
    native_pipeline.decode_audio(p_h3, family["MiniMaxH3"], types.SimpleNamespace(audio_vae=h3_vae), comfy.nested_tensor.NestedTensor(streams))
    try:
        native_pipeline.decode_audio(types.SimpleNamespace(), dataclasses.replace(ltx, audio_decode="missing_decode"), types.SimpleNamespace(audio_vae=loud), ltx_streams)
    except ValueError as e:
        declared.append(str(e))
    raw_ltx = ToyAudioVAE().decode(ltx_streams.unbind()[1]).movedim(-1, 1)
    checks["audio decode by the recipe the family declares: LTX-2 by LTXVAudioVAEDecode at the output rate of its VAE without the normalization of VAEDecodeAudio, MiniMax H3 declares none and keeps VAEDecodeAudio, an unregistered key is a legible error"] = (
        native_pipeline.recipe(ltx.audio_decode) is lt_audio.ltxv_audio_vae_decode and loud.calls == [("decode", [1, 8, 34, 16])] and torch.equal(p_ltx.native_audio[0], raw_ltx[0]) and p_ltx.native_sample_rate == 48000
        and not torch.equal(audio.vae_decode_audio(ToyAudioVAE(), {"samples": ltx_streams})["waveform"], raw_ltx) and h3_vae.calls == [("decode", [1, 32, 2, 37])] and torch.equal(p_h3.native_audio[0], (raw / std)[0])
        and p_h3.native_sample_rate == 32000 and declared == ["LTX-2 decodes its audio with its missing_decode recipe, not available yet"])

    def ltx_file(folder, name, metadata):
        sd = {"adaln_single.emb.timestep_embedder.linear_1.bias": torch.zeros([8]), "audio_adaln_single.linear.weight": torch.zeros([8, 8]), "transformer_blocks.0.attn2.to_k.weight": torch.zeros([64, 32])}
        path = os.path.join(folder, name)
        safetensors.torch.save_file(sd, path, metadata=metadata)
        return path

    with tempfile.TemporaryDirectory() as folder:
        ltx_files = [ltx_file(folder, "ltx_config.safetensors", {"config": json.dumps({"transformer": {}})}), ltx_file(folder, "ltx_nvfp4_bare.safetensors", {"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": {}})})]
        ltx_scanned = [(model_index.scan(x)["role"], model_index.scan(x)["cls"]) for x in ltx_files]
        ltx_rejected = [role_loader.rejection(x) for x in ltx_files]
    checks["LTXAV: a diffusion model without config, like an nvfp4 file with only its quantization metadata, is refused by the generic required check before loading"] = (
        ltx_scanned == [("diffusion_model", "LTXAV")] * 2 and ltx_rejected == [None, "LTX-2 needs the config metadata of its diffusion model, which this file does not have"])

    ltx_audio_latent = torch.randn([1, 8, 34, 16], generator=torch.Generator().manual_seed(1))
    p = types.SimpleNamespace()
    native_pipeline.decode_audio(p, ltx, types.SimpleNamespace(audio_vae=ltx_audio_vae), comfy.nested_tensor.NestedTensor((torch.zeros([1, 128, 5, 2, 2]), ltx_audio_latent)))
    heard = lt_audio.ltxv_audio_vae_decode({"samples": ltx_audio_latent}, ltx_audio_vae)
    checks["LTXVAudioVAEDecode on the AudioVAE code with seeded weights: the audio stream [1, 8, 34, 16] of t2v-1etapa gives the waveform ComfyUI saved, (1, 2, 63840) at 48 kHz, also through decode_audio"] = (
        list(heard["waveform"].shape) == [1, 2, 63840] and heard["sample_rate"] == 48000 and [list(x.shape) for x in p.native_audio] == [[2, 63840]] and p.native_sample_rate == 48000
        and bool(torch.isfinite(heard["waveform"]).all()) and torch.equal(p.native_audio[0], heard["waveform"][0].float()))

    from comfy.ldm.lightricks.latent_upsampler import LatentUpsampler
    from comfy.ldm.lightricks.vae.causal_video_autoencoder import processor
    from modules import paths
    from modules_forge.comfy_recipes import hunyuan, lt_upsampler

    # the config of ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0 with fewer channels and blocks, random weights
    upscaler_config = {"_class_name": "LatentUpsampler", "in_channels": 128, "mid_channels": 32, "num_blocks_per_stage": 1, "dims": 3, "spatial_upsample": True, "temporal_upsample": False, "spatial_scale": 2.0, "rational_resampler": False}
    upscalers = os.path.join(paths.models_path, "latent_upscale_models")
    os.makedirs(upscalers, exist_ok=True)
    torch.manual_seed(0)
    for name in (ltx.roles["latent_upscaler"], "other_upscaler"):
        safetensors.torch.save_file(LatentUpsampler.from_config(upscaler_config, operations=torch.nn).state_dict(), os.path.join(upscalers, f"{name}.safetensors"), metadata={"config": json.dumps(upscaler_config)})
    chosen_upscalers, missing = [], None
    for value in ("Automatic", "other_upscaler.safetensors", "other_upscaler"):
        shared.opts.data["sd_latent_upscaler"] = value
        chosen_upscalers.append(os.path.basename(role_loader.vae_file(ltx, "latent_upscaler", None)))
    shared.opts.data["sd_latent_upscaler"] = "Automatic"
    try:
        role_loader.vae_file(dataclasses.replace(ltx, roles=dict(ltx.roles, latent_upscaler="missing_upscaler")), "latent_upscaler", None)
    except RuntimeError as e:
        missing = str(e)
    checks["latent upscaler role: the file of sd_latent_upscaler by name or stem from models/latent_upscale_models, the one the family names on Automatic, a legible error without it"] = (
        chosen_upscalers == [f"{ltx.roles['latent_upscaler']}.safetensors", "other_upscaler.safetensors", "other_upscaler.safetensors"]
        and missing == "LTX-2 needs a latent upscaler: put missing_upscaler.safetensors in models/latent_upscale_models or choose one in the Latent upscaler setting")
    loaded_upscalers = []
    original_loader = hunyuan.latent_upscale_model_loader
    hunyuan.latent_upscale_model_loader = lambda path: loaded_upscalers.append(os.path.basename(path)) or original_loader(path)
    try:
        lazy = role_loader.latent_upscaler(ltx, None)
        before = list(loaded_upscalers)
        upscale_model = lazy()
        again = lazy()
    finally:
        hunyuan.latent_upscale_model_loader = original_loader
    statistics = processor()
    statistics.get_buffer("std-of-means").fill_(2.0)
    statistics.get_buffer("mean-of-means").fill_(0.5)
    video_vae = types.SimpleNamespace(first_stage_model=types.SimpleNamespace(per_channel_statistics=statistics))
    small = torch.randn([1, 128, 5, 10, 16], generator=torch.Generator().manual_seed(2))
    upsampled = lt_upsampler.ltxv_latent_upsampler({"samples": small, "noise_mask": torch.ones([1, 1, 5, 10, 16]), "downscale_ratio_spacial": 32}, upscale_model, video_vae)
    with torch.no_grad():
        by_hand = statistics.normalize(upscale_model.model(statistics.un_normalize(small)))
    checks["latent upscaler role: loaded by LatentUpscaleModelLoader on first use and once, LTXVLatentUpsampler doubles the sides of the video latent between un_normalize and normalize of the VAE and drops the noise mask"] = (
        before == [] and loaded_upscalers == [f"{ltx.roles['latent_upscaler']}.safetensors"] and again is upscale_model and isinstance(upscale_model.model, LatentUpsampler)
        and list(upsampled["samples"].shape) == [1, 128, 5, 20, 32] and upsampled["samples"].dtype == small.dtype and torch.equal(upsampled["samples"], by_hand)
        and sorted(upsampled) == ["downscale_ratio_spacial", "samples"])
    loaded = forge_loader.ForgeSD("unet", "clip", "vae", None)
    loaded.latent_upscaler = lazy
    checks["ForgeSD.shallow_copy keeps the latent upscaler of the loader like the audio VAE, SD objects get None"] = (
        loaded.shallow_copy().shallow_copy().latent_upscaler is lazy and forge_loader.ForgeSD("unet", "clip", "vae", None).shallow_copy().latent_upscaler is None)

    import comfy.model_management
    from modules import processing
    from modules_forge.comfy_recipes import custom_sampler, lt_guider, post_processing

    class StageVAE:
        def __init__(self):
            self.first_stage_model, self.calls = types.SimpleNamespace(per_channel_statistics=statistics), []

        def temporal_compression_decode(self):
            return 8

        def spacial_compression_decode(self):
            return 32

        downscale_index_formula = (8, 32, 32)

        def encode(self, pixels):
            pooled = torch.nn.functional.avg_pool2d(pixels[:1 + (pixels.shape[0] - 1) // 8].movedim(-1, 1).float(), 32)
            return torch.cat([pooled * (k + 1) / 43.0 for k in range(43)], dim=1)[:, :128].movedim(0, 1).unsqueeze(0)

        def decode_tiled(self, latent, **kwargs):
            self.calls.append((list(latent.shape), kwargs))
            return torch.zeros([latent.shape[0], (latent.shape[2] - 1) * 8 + 1, latent.shape[3] * 32, latent.shape[4] * 32, 3])

    spied = {"video_latent": (lt, "empty_ltxv_latent_video"), "audio_latent": (lt_audio, "ltxv_empty_latent_audio"), "concat": (lt, "ltxv_concat_av_latent"), "separate": (lt, "ltxv_separate_av_latent"),
             "upsample": (lt_upsampler, "ltxv_latent_upsampler"), "sigmas": (custom_sampler, "manual_sigmas"), "scheduler": (lt, "ltxv_scheduler"), "guider": (lt_guider, "dual_cfg_guider"),
             "sample": (sampling_host, "sample_native"), "audio_decode": (lt_audio, "ltxv_audio_vae_decode"), "frame": (lt, "ltxv_img_to_video_inplace"),
             "resize": (post_processing, "scale_longer_dimension"), "preprocess": (lt, "ltxv_preprocess"), "guide": (lt, "ltxv_add_guide"), "crop": (lt, "ltxv_crop_guides"),
             "resize_dims": (post_processing, "scale_dimensions"), "ancestral": (custom_sampler, "sampler_euler_ancestral")}

    def staged_run(prompt="a cat", **fields):
        log, error, out = [], None, io.StringIO()
        p = toy_p([prompt], name="LTXAV", **dict(dict(sampler_name="Euler a", cfg_scale=1.0, width=256, height=128, frames=9, fps=None, steps=8), **fields))
        p.sd_model.forge_objects = types.SimpleNamespace(unet=cpu_unet("LTXAV", comfy.model_base.ModelType.FLUX), clip=ToyEncoder(), vae=StageVAE(), audio_vae=ltx_audio_vae, latent_upscaler=lambda: upscale_model)
        originals = {tag: getattr(module, name) for tag, (module, name) in spied.items()}

        def spy(tag, function):
            @functools.wraps(function)
            def wrapper(*args, **kwargs):
                result = function(*args, **kwargs)
                log.append((tag, args, kwargs, result))
                return result
            return wrapper
        for tag, (module, name) in spied.items():
            setattr(module, name, spy(tag, originals[tag]))
        try:
            with contextlib.redirect_stdout(out):
                native_pipeline.generate(p)
        except ValueError as e:
            error = str(e)
        finally:
            for tag, (module, name) in spied.items():
                setattr(module, name, originals[tag])
        return p, log, [x for x in out.getvalue().splitlines() if "live previews" not in x], error

    def advanced(latent, seed, sigmas, positive, negative, cfgs=(1.0, 1.0), sampler=None, unet=None):
        # SamplerCustomAdvanced of the pin with RandomNoise, LTXVDualCFGGuider and KSamplerSelect euler_ancestral
        guider = lt_guider.dual_cfg_guider(cpu_unet("LTXAV", comfy.model_base.ModelType.FLUX) if unet is None else unet, positive, negative, *cfgs)
        sampler = comfy.samplers.sampler_object("euler_ancestral") if sampler is None else sampler
        samples = guider.sample(comfy.sample.prepare_noise(latent["samples"], seed), latent["samples"], sampler, sigmas, denoise_mask=latent.get("noise_mask"), seed=seed)
        out = {k: v for k, v in latent.items() if k not in ("downscale_ratio_spacial", "downscale_ratio_temporal")}
        out["samples"] = samples.to(comfy.model_management.intermediate_device())
        return out

    def tags(log):
        return [x[0] for x in log]

    def entries(log, tag):
        return [x for x in log if x[0] == tag]

    def equal(a, b):
        return all(torch.equal(x, y) for x, y in zip(a.unbind(), b.unbind())) if a.is_nested else torch.equal(a, b)

    two_p, two, two_lines, two_error = staged_run()
    stage_one, stage_two = (x[3] for x in entries(two, "sample"))
    first_sigmas, second_sigmas = (x[3] for x in entries(two, "sigmas"))
    positive_ltx, negative_ltx = (entries(two, "guider")[0][2][k] for k in ("positive", "negative"))
    graph = lt.ltxv_concat_av_latent(lt.empty_ltxv_latent_video(128, 64, 9, 1), lt_audio.ltxv_empty_latent_audio(9, 24, 1, ltx_audio_vae))
    graph = advanced(graph, 12345, custom_sampler.manual_sigmas("1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"), positive_ltx, negative_ltx)
    graph_one = graph["samples"]
    graph_video, graph_audio = lt.ltxv_separate_av_latent(graph)
    graph = lt.ltxv_concat_av_latent(lt_upsampler.ltxv_latent_upsampler(graph_video, upscale_model, two_p.sd_model.forge_objects.vae), graph_audio)
    graph = advanced(graph, 42, custom_sampler.manual_sigmas("0.85, 0.725, 0.4219, 0.0"), positive_ltx, negative_ltx)
    upsampled_in = entries(two, "upsample")[0][2]
    second_concat = entries(two, "concat")[1][1]
    checks["two stage LTX text to video: the calls of t2v-2etapas in its order, EmptyLTXVLatentVideo at half the size, LTXVEmptyLatentAudio, concat, ManualSigmas and SamplerCustomAdvanced, separate, LTXVLatentUpsampler, concat, ManualSigmas and SamplerCustomAdvanced, then the tiled decode of the video and LTXVAudioVAEDecode"] = (
        two_error is None and tags(two) == ["video_latent", "audio_latent", "concat", "sigmas", "guider", "sample", "separate", "upsample", "concat", "sigmas", "guider", "sample", "audio_decode"]
        and entries(two, "video_latent")[0][1] == (128, 64, 9, 1) and entries(two, "audio_latent")[0][1] == (9, 24, 1, ltx_audio_vae)
        and [x[2] for x in entries(two, "sigmas")] == [{"sigmas": "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"}, {"sigmas": "0.85, 0.725, 0.4219, 0.0"}]
        and [x[2] for x in entries(two, "guider")] == [{"positive": positive_ltx, "negative": negative_ltx, "video_cfg": 1.0, "audio_cfg": 1.0}] * 2 and two_lines == [])
    checks["two stage LTX: each stage samples with its manual sigmas, the request seed then the fixed 42 of RandomNoise, noise from that seed over both streams (add_noise as the graph), euler_ancestral, the dual CFG guider and no noise mask"] = (
        [(x[2]["seed"], x[2]["sampler"], x[2]["steps"], x[2]["cfg"], x[2].get("noise"), x[2]["denoise_mask"], x[2]["guider"] is not None) for x in entries(two, "sample")] == [(12345, "euler_ancestral", 8, 1.0, None, None, True), (42, "euler_ancestral", 3, 1.0, None, None, True)]
        and [x[2]["sigmas"] for x in entries(two, "sample")] == [first_sigmas, second_sigmas] and first_sigmas.tolist() == [float(torch.tensor(v)) for v in (1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0)]
        and second_sigmas.tolist() == [float(torch.tensor(v)) for v in (0.85, 0.725, 0.4219, 0.0)])
    checks["two stage LTX: the video stream out of stage 1 goes through the upsampler, its output and the stage 1 audio make the stage 2 latent, the final video decodes tiled with 512, 64, 64 and 16 like VAEDecodeTiled of the graph"] = (
        torch.equal(upsampled_in["samples"]["samples"], stage_one.unbind()[0]) and upsampled_in["upscale_model"] is upscale_model and upsampled_in["vae"] is two_p.sd_model.forge_objects.vae
        and torch.equal(second_concat[0]["samples"], entries(two, "upsample")[0][3]["samples"]) and torch.equal(second_concat[1]["samples"], stage_one.unbind()[1])
        and stream_shapes(entries(two, "sample")[1][1][3]) == [[1, 128, 2, 4, 8], stream_shapes(stage_one)[1]] and stream_shapes(stage_one)[0] == [1, 128, 2, 2, 4]
        and two_p.sd_model.forge_objects.vae.calls == [([1, 128, 2, 4, 8], {"tile_x": 16, "tile_y": 16, "overlap": 2, "tile_t": 8, "overlap_t": 2})]
        and len(two_p.native_frames) == 1 and list(two_p.native_frames[0].shape) == [9, 128, 256, 3] and two_p.native_sample_rate == 48000)
    checks["toy model in CPU: the two stages are the t2v-2etapas graph run with the pin calls, stage 1 and the final latent equal in both streams"] = equal(stage_one, graph_one) and equal(stage_two, graph["samples"])

    one_p, one, one_lines, one_error = staged_run(recipes={"lt_stages": 1})
    positive_one, negative_one = (entries(one, "guider")[0][2][k] for k in ("positive", "negative"))
    graph = lt.ltxv_concat_av_latent(lt.empty_ltxv_latent_video(256, 128, 9, 1), lt_audio.ltxv_empty_latent_audio(9, 24, 1, ltx_audio_vae))
    graph = advanced(graph, 12345, custom_sampler.manual_sigmas("1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"), positive_one, negative_one)
    checks["one stage LTX (lt_stages 1, t2v-1etapa): the full size latent, one SamplerCustomAdvanced with the stage 1 sigmas and the request seed, no upsampler, equal to the graph run with the pin calls"] = (
        one_error is None and tags(one) == ["video_latent", "audio_latent", "concat", "sigmas", "guider", "sample", "audio_decode"] and entries(one, "video_latent")[0][1] == (256, 128, 9, 1)
        and entries(one, "sample")[0][2]["seed"] == 12345 and entries(one, "sample")[0][2]["steps"] == 8 and equal(entries(one, "sample")[0][3], graph["samples"]) and one_lines == [])

    staged_unit = dict(control=None, patch=None, image=None, image_hr=None, strength=1.0, start=0.0, end=1.0, first=True, hires=True)
    cn_p, cn_staged, cn_lines, cn_error = staged_run(recipes={"lt_stages": 1}, native_controlnets=[staged_unit])
    off_p, _, off_lines, _ = staged_run(recipes={"lt_stages": 1}, native_controlnets=[dict(staged_unit, first=False)])
    checks["the stages of LTX hang no ControlNet: a unit kept for the first pass gives a notice and the No effect line, the stages sample as without it, a hires only unit says nothing"] = (
        cn_error is None and cn_lines == ["Notice: ControlNet has no effect on the stages of LTX-2. Skipped"] and cn_p.extra_generation_params.get("No effect on this family") == "ControlNet"
        and equal(entries(cn_staged, "sample")[0][3], entries(one, "sample")[0][3]) and off_lines == [] and "No effect on this family" not in off_p.extra_generation_params)

    dev_p, dev, dev_lines, dev_error = staged_run(variant="dev", cfg_scale=3.0)
    positive_dev, negative_dev = (entries(dev, "guider")[0][2][k] for k in ("positive", "negative"))
    dev_latent = entries(dev, "concat")[0][3]
    graph = advanced(lt.ltxv_concat_av_latent(lt.empty_ltxv_latent_video(256, 128, 9, 1), lt_audio.ltxv_empty_latent_audio(9, 24, 1, ltx_audio_vae)), 12345,
                     lt.ltxv_scheduler(8, 2.05, 0.95, True, 0.1, dev_latent), positive_dev, negative_dev, (3.0, 7.0))
    checks["dev variant (dev-int8, dev-bf16): one stage at full size with LTXVScheduler of 8 steps, 2.05, 0.95, stretch and 0.1 over the AV latent, LTXVDualCFGGuider at 3 and 7, equal to the graph run with the pin calls"] = (
        dev_error is None and tags(dev) == ["video_latent", "audio_latent", "concat", "scheduler", "guider", "sample", "audio_decode"] and entries(dev, "video_latent")[0][1] == (256, 128, 9, 1)
        and entries(dev, "scheduler")[0][2] == {"steps": 8, "latent": dev_latent, "max_shift": 2.05, "base_shift": 0.95, "stretch": True, "terminal": 0.1}
        and torch.equal(entries(dev, "sample")[0][2]["sigmas"], lt.ltxv_scheduler(8, 2.05, 0.95, True, 0.1, dev_latent)) and entries(dev, "guider")[0][2]["video_cfg"] == 3.0 and entries(dev, "guider")[0][2]["audio_cfg"] == 7.0
        and equal(entries(dev, "sample")[0][3], graph["samples"]) and dev_lines == [])
    _, dev_two, _, dev_two_error = staged_run(variant="dev", cfg_scale=3.0, recipes={"lt_stages": True})
    _, untabled, _, untabled_error = staged_run(recipes={"manual_sigmas": None})
    checks["two stages need the sigmas of each stage: dev with lt_stages on and a family without a sigmas recipe get a legible error before sampling, not a stage 2 from sigma 1"] = (
        dev_two_error == "recipe lt_stages: LTX-2 samples in 2 stages with the sigmas of each stage, which lt_scheduler does not take: use 1 stage"
        and untabled_error == "recipe lt_stages: LTX-2 samples in 2 stages with the sigmas of each stage, which the scheduler does not take: use 1 stage"
        and "sample" not in tags(dev_two) and "sample" not in tags(untabled))
    and_prompt, and_runs = "a cat :1.5 AND a dog :0.5", []
    and_parts = prompt_route.encode_prompt(ToyEncoder(), "literal", and_prompt, 8)
    for fields, cfgs in (({"cfg_scale": 4.0}, (4.0, 4.0)), ({"cfg_scale": 1.0}, (1.0, 1.0)), ({"variant": "dev", "cfg_scale": 3.0}, (3.0, 7.0))):
        _, log, lines, error = staged_run(and_prompt, recipes={"lt_stages": 1}, **fields)
        conds, sampled = entries(log, "guider")[0][2], entries(log, "sample")[0]
        with contextlib.redirect_stdout(io.StringIO()):
            weighted = native_pipeline.composable(types.SimpleNamespace(), family["LTXAV"], cpu_unet("LTXAV", comfy.model_base.ModelType.FLUX), and_parts, cfgs[0])
        graphs = [advanced(lt.ltxv_concat_av_latent(lt.empty_ltxv_latent_video(256, 128, 9, 1), lt_audio.ltxv_empty_latent_audio(9, 24, 1, ltx_audio_vae)), 12345, sampled[2]["sigmas"],
                           conds["positive"], conds["negative"], cfgs, unet=unet)["samples"] for unet in (weighted, None)]
        and_runs.append((error, [equal(sampled[3], x) for x in graphs], lines))
    and_split = "Notice: LTX-2 splits the prompt at AND into 2 parts weighted as in A1111, one pass of the model each: write and in lower case to keep the word"
    checks["AND in the staged sampling: uncond + cfg * sum w_i (e_i - uncond) of NA4b at CFG 4, the weighted mean with its notice at CFG 1, and the weighted mean with the notice of a CFG function under the dual CFG of dev"] = and_runs == [
        (None, [True, False], [and_split]),
        (None, [True, True], [and_split, "Notice: LTX-2 averages the AND parts by their weights at CFG 1, which leaves the negative prompt out: the weights add up to 2"]),
        (None, [True, True], [and_split, "Notice: LTX-2 averages the AND parts by their weights: a CFG function replaces the A1111 formula"])]

    _, manual, manual_lines, manual_error = staged_run(stage_sigmas=["1, 0.5, 0", [0.6, 0.3, 0.0]])
    _, _, _, short_error = staged_run(stage_sigmas=["1, 0.5, 0"])
    _, _, _, many_error = staged_run(recipes={"lt_stages": 3})
    _, _, dev_manual_lines, _ = staged_run(variant="dev", stage_sigmas=["1, 0.5, 0"])
    typed = models.StableDiffusionTxt2ImgProcessingAPI(stage_sigmas=["1, 0.5, 0", [0.6, 0.3, 0.0]])
    checks["stage_sigmas: a typed field of the API and of the processing, one text or list per stage in place of the family table, the steps notice, a legible error with the wrong count of stages or lists, a notice when the scheduler of dev sets the sigmas"] = (
        manual_error is None and [x[2] for x in entries(manual, "sigmas")] == [{"sigmas": "1, 0.5, 0"}, {"sigmas": "0.6, 0.3, 0.0"}] and [x[2]["steps"] for x in entries(manual, "sample")] == [2, 2]
        and manual_lines == ["Notice: LTX-2 samples with the sigmas of its stages, 2 steps in the first one: the 8 steps of the request do not apply"]
        and short_error == "LTX-2 samples in 2 stages: stage_sigmas has 1 lists of sigmas" and many_error == "recipe lt_stages: LTX-2 samples in 1 to 2 stages, not 3"
        and dev_manual_lines == ["Notice: LTX-2 takes its sigmas from its lt_scheduler: stage_sigmas does not apply"]
        and typed.stage_sigmas == ["1, 0.5, 0", [0.6, 0.3, 0.0]] and models.StableDiffusionTxt2ImgProcessingAPI.model_fields["stage_sigmas"].description
        and "stage_sigmas" in models.StableDiffusionImg2ImgProcessingAPI.model_fields and "stage_sigmas" in {f.name for f in dataclasses.fields(processing.StableDiffusionProcessing)})
    _, tiny, _, tiny_error = staged_run(stage_sigmas=[[1.0, 0.5, 0.00005, 0.0], "0.6, 0.3, 0"])
    import pydantic
    refused = []
    for loose in ([1.0, 0.0], ["1, 0.5", [0.5, 0.0], 3]):
        try:
            models.StableDiffusionTxt2ImgProcessingAPI(stage_sigmas=loose)
        except pydantic.ValidationError as e:
            # pydantic 2 adds the union member that failed after the list index
            refused.append([x["loc"][:2] for x in e.errors()])
    _, short, _, short_stage_error = staged_run(stage_sigmas=["1.0", "0.0"])
    _, late, _, late_stage_error = staged_run(stage_sigmas=["1, 0.5, 0", [0.3]])
    checks["stage_sigmas: a bare number is refused by the API model and not taken as a text, a stage with fewer than 2 sigmas gets a legible error before it samples"] = (
        refused == [[("stage_sigmas", 0)] * 2 + [("stage_sigmas", 1)] * 2, [("stage_sigmas", 2)] * 2]
        and short_stage_error == "LTX-2 needs at least 2 sigmas in each stage: stage 1 has 1" and "sample" not in tags(short)
        and late_stage_error == "LTX-2 needs at least 2 sigmas in each stage: stage 2 has 1" and len(entries(late, "sample")) == 1)
    checks["stage_sigmas: a list of numbers reaches ManualSigmas written without exponent, 5e-05 stays one sigma"] = (
        tiny_error is None and entries(tiny, "sigmas")[0][2] == {"sigmas": "1.0, 0.5, 0.00005, 0.0"} and entries(tiny, "sample")[0][2]["steps"] == 3
        and entries(tiny, "sample")[0][2]["sigmas"].tolist() == torch.FloatTensor([1.0, 0.5, 0.00005, 0.0]).tolist())
    first_ltx = Image.fromarray(numpy.random.default_rng(5).integers(0, 256, (64, 96, 3), dtype=numpy.uint8))
    i2v_p, i2v, i2v_lines, i2v_error = staged_run(first_frame=first_ltx)
    prepared = lt.ltxv_preprocess(post_processing.scale_longer_dimension(native_pipeline.picture(first_ltx), 1536, "lanczos"), 18)
    positive_i2v, negative_i2v = (entries(i2v, "guider")[0][2][k] for k in ("positive", "negative"))
    stage_vae = i2v_p.sd_model.forge_objects.vae
    graph_audio = lt_audio.ltxv_empty_latent_audio(9, 24, 1, ltx_audio_vae)
    graph = lt.ltxv_concat_av_latent(lt.ltxv_img_to_video_inplace(stage_vae, prepared, lt.empty_ltxv_latent_video(128, 64, 9, 1), 0.7, False), graph_audio)
    graph = advanced(graph, 12345, custom_sampler.manual_sigmas("1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"), positive_i2v, negative_i2v)
    graph_one = graph
    graph_video, graph_audio = lt.ltxv_separate_av_latent(graph)
    graph_video = lt.ltxv_img_to_video_inplace(stage_vae, prepared, lt_upsampler.ltxv_latent_upsampler(graph_video, upscale_model, stage_vae), 1.0, False)
    graph = advanced(lt.ltxv_concat_av_latent(graph_video, graph_audio), 42, custom_sampler.manual_sigmas("0.85, 0.725, 0.4219, 0.0"), positive_i2v, negative_i2v)
    framed = entries(i2v, "frame")
    masks = [x[2]["denoise_mask"] for x in entries(i2v, "sample")]
    checks["i2v: the first frame loaded like LoadImage, ResizeImageMaskNode to a longer side of 1536 with lanczos and LTXVPreprocess at 18 once, LTXVImgToVideoInplace at 0.7 on the half size latent before the concat and at 1.0 on the upsampled one, as i2v.json"] = (
        i2v_error is None and tags(i2v) == ["resize", "preprocess", "video_latent", "audio_latent", "frame", "concat", "sigmas", "guider", "sample", "separate", "upsample", "frame", "concat", "sigmas", "guider", "sample", "audio_decode"]
        and entries(i2v, "resize")[0][2] == {"longer_size": 1536, "scale_method": "lanczos"} and list(entries(i2v, "resize")[0][3].shape) == [1, 1024, 1536, 3] and entries(i2v, "preprocess")[0][2] == {"img_compression": 18}
        and torch.equal(entries(i2v, "preprocess")[0][3], prepared) and [x[2]["strength"] for x in framed] == [0.7, 1.0] and all(torch.equal(x[2]["image"], prepared) and x[2]["vae"] is stage_vae for x in framed)
        and list(framed[0][2]["latent"]["samples"].shape) == [1, 128, 2, 2, 4] and torch.equal(framed[1][2]["latent"]["samples"], entries(i2v, "upsample")[0][3]["samples"]) and i2v_lines == [])
    checks["i2v: the noise mask of LTXVImgToVideoInplace reaches each stage nested with the audio ones, 0.3 then 0 on the first latent frame, and the stages equal the i2v.json graph run with the pin calls"] = (
        all(m.is_nested for m in masks) and [m.unbind()[0][0, 0, :, 0, 0].tolist() for m in masks] == [[0.30000001192092896, 1.0], [0.0, 1.0]] and all(bool(m.unbind()[1].eq(1).all()) for m in masks)
        and equal(entries(i2v, "sample")[0][3], graph_one["samples"]) and equal(entries(i2v, "sample")[1][3], graph["samples"]))
    _, i2v_one, _, _ = staged_run(first_frame=first_ltx, recipes={"lt_stages": 1})
    _, _, last_lines, last_error = staged_run(last_frame=first_ltx)
    _, i2v_off, _, _ = staged_run(first_frame=first_ltx, recipes={"lt_preprocess": None})
    odd = torch.rand([1, 33, 47, 3], generator=torch.Generator().manual_seed(6))
    checks["i2v in one stage: LTXVImgToVideoInplace once at 0.7 on the full size latent, a last frame alone is left out with a notice, lt_preprocess null skips the h264 preprocess, which crops to even sides and keeps crf 0 as is"] = (
        [x[2]["strength"] for x in entries(i2v_one, "frame")] == [0.7] and list(entries(i2v_one, "frame")[0][2]["latent"]["samples"].shape) == [1, 128, 2, 4, 8]
        and last_error is None and last_lines == ["Notice: LTX-2 has no frame recipe that takes last frame: left out"] and "preprocess" not in tags(i2v_off) and "frame" in tags(i2v_off)
        and list(lt.ltxv_preprocess(odd, 18).shape) == [1, 32, 46, 3] and torch.equal(lt.ltxv_preprocess(odd, 0), odd) and torch.equal(lt.ltxv_preprocess(odd, 18), lt.ltxv_preprocess(odd, 18)))
    def frame_lines(**fields):
        p, out = toy_p(["a cat"], name="LTXAV", width=256, height=128, first_frame=first_ltx, **fields), io.StringIO()
        with contextlib.redirect_stdout(out):
            native_pipeline.video(p, p.sd_model.family)
        return out.getvalue().splitlines()
    left_frames = ["Notice: LTX-2 takes the first and last frames only in a video from its video recipe: they are left out"]
    checks["a first frame LTX does not sample in stages, a still image of 1 frame or none or an img2img, is left out with a notice, a video in stages takes it with no such notice"] = (
        frame_lines(frames=1) == frame_lines(frames=None) == frame_lines(frames=9, init_latent=torch.zeros([1, 128, 2, 4, 8])) == left_frames and frame_lines(frames=9) == [])
    last_ltx = Image.fromarray(numpy.random.default_rng(7).integers(0, 256, (80, 120, 3), dtype=numpy.uint8))
    flf_p, flf, flf_lines, flf_error = staged_run(first_frame=first_ltx, last_frame=last_ltx)
    guides = entries(flf, "guide")
    framed = [lt.ltxv_preprocess(post_processing.scale_dimensions(native_pipeline.picture(x), 256, 128, "nearest-exact", "center"), 18) for x in (first_ltx, last_ltx)]
    stage_vae, flf_sampled = flf_p.sd_model.forge_objects.vae, entries(flf, "sample")[0]
    guided = lt.ltxv_add_guide(guides[0][1][0], guides[0][1][1], stage_vae, lt.empty_ltxv_latent_video(256, 128, 9, 1), framed[0], 0, 0.7)
    guided = lt.ltxv_add_guide(guided[0], guided[1], stage_vae, guided[2], framed[1], -1, 0.7)
    graph = advanced(lt.ltxv_concat_av_latent(guided[2], lt_audio.ltxv_empty_latent_audio(9, 24, 1, ltx_audio_vae)), 12345, custom_sampler.manual_sigmas("1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"),
                     guided[0], guided[1], sampler=custom_sampler.sampler_euler_ancestral(0.0, 1.0))
    graph_video, graph_audio = lt.ltxv_separate_av_latent(graph)
    cropped = lt.ltxv_crop_guides(guided[0], guided[1], graph_video)
    final = entries(flf, "concat")[-1][3]["samples"]
    checks["flf2v: both frames loaded like LoadImage, ResizeImageMaskNode to the video size with nearest-exact and center crop and LTXVPreprocess at 18, LTXVAddGuide at frame 0 and -1 with 0.7 chained on the conds and the full size latent, then the concat, as flf2v.json"] = (
        flf_error is None and tags(flf) == ["resize_dims", "preprocess", "resize_dims", "preprocess", "video_latent", "audio_latent", "guide", "guide", "ancestral", "concat", "sigmas", "guider", "sample", "separate", "crop", "concat", "audio_decode"]
        and [x[2] for x in entries(flf, "resize_dims")] == [{"width": 256, "height": 128, "scale_method": "nearest-exact", "crop": "center"}] * 2 and all(torch.equal(x[3], y) for x, y in zip(entries(flf, "preprocess"), framed))
        and [(x[2]["frame_idx"], x[2]["strength"]) for x in guides] == [(0, 0.7), (-1, 0.7)] and guides[1][1][:2] == guides[0][3][:2] and guides[1][2]["latent"] is guides[0][3][2]
        and entries(flf, "video_latent")[0][1] == (256, 128, 9, 1) and entries(flf, "guider")[0][2]["positive"] is guides[1][3][0] and entries(flf, "guider")[0][2]["negative"] is guides[1][3][1] and flf_lines == [])
    checks["flf2v: one stage even with lt_stages on, SamplerEulerAncestral with eta 0 and s_noise 1 in place of the request sampler, the guide noise mask, LTXVCropGuides after the separate, and the latent equal to the flf2v.json graph run with the pin calls"] = (
        entries(flf, "ancestral")[0][2] == {"eta": 0.0, "s_noise": 1.0} and isinstance(flf_sampled[2]["sampler"], comfy.samplers.KSAMPLER) and flf_sampled[2]["sampler"].extra_options == {"eta": 0.0, "s_noise": 1.0}
        and flf_sampled[2]["seed"] == 12345 and flf_sampled[2]["steps"] == 8 and stream_shapes(flf_sampled[1][3])[0] == [1, 128, 4, 4, 8]
        and flf_sampled[2]["denoise_mask"].unbind()[0][0, 0, :, 0, 0].tolist() == [1.0, 1.0, 0.30000001192092896, 0.30000001192092896]
        and equal(flf_sampled[3], graph["samples"]) and entries(flf, "crop")[0][1][:2] == guides[1][3][:2] and torch.equal(final.unbind()[0], cropped[2]["samples"]) and stream_shapes(final)[0] == [1, 128, 2, 4, 8]
        and torch.equal(final.unbind()[1], graph_audio["samples"]) and flf_p.sd_model.forge_objects.vae.calls[0][0] == [1, 128, 2, 4, 8])

    _, st_n3_log, _, st_n3_err = staged_run(recipes={"lt_stages": 2}, seeds=[100], subseeds=[200], subseed_strength=0.5)
    n3_st_calls = [(kw.get("subseeds"), kw.get("subseed_strength")) for tag, _, kw, _ in st_n3_log if tag == "sample"]

    calls = []
    dit = types.SimpleNamespace(model=types.SimpleNamespace(), is_dynamic=lambda: False)
    stubs = {"model_options": lambda *args: {}, "load_diffusion_model": lambda *args, **kwargs: calls.append(("dit", torch.is_inference_mode_enabled())) or dit,
             "text_encoder_option": lambda *args: types.SimpleNamespace(create_text_encoder=lambda family: types.SimpleNamespace(_load_clip_from_checkpoint=lambda: calls.append(("text_encoder", torch.is_inference_mode_enabled())))),
             "vae_file": lambda family, role, checkpoint_info: f"{role}.safetensors", "load_vae": lambda path, family=None: calls.append((path, torch.is_inference_mode_enabled())) or path}
    saved = {k: getattr(role_loader, k) for k in stubs}
    original_loader = hunyuan.latent_upscale_model_loader
    hunyuan.latent_upscale_model_loader = lambda path: calls.append((path, torch.is_inference_mode_enabled())) or object()
    for k, v in stubs.items():
        setattr(role_loader, k, v)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ltx_parts = role_loader.load_roles(types.SimpleNamespace(filename="ltx.safetensors"), ltx, None, None, "Automatic")
        at_load = list(calls)
        with torch.inference_mode():
            first_use = ltx_parts["latent_upscaler"]()
        again = ltx_parts["latent_upscaler"]()
    finally:
        hunyuan.latent_upscale_model_loader = original_loader
        for k, v in saved.items():
            setattr(role_loader, k, v)
    checks["LTXAV models by role in inference mode like MiniMax H3: load_roles builds the DiT, text encoder, VAE and audio VAE in it and leaves the latent upscaler to its first use in the generation, also in inference mode and once"] = (
        at_load == [("dit", True), ("text_encoder", True), ("vae.safetensors", True), ("audio_vae.safetensors", True)]
        and calls == at_load + [("latent_upscaler.safetensors", True)] and again is first_use and sorted(ltx_parts) == ["audio_vae", "diffusion_model", "latent_upscaler", "text_encoder", "vae"])

    import comfy.utils
    from modules_forge import forge_loader
    # HiDream-O1's checkpoint text encoder, as load_state_dict_guess_config builds it: a tokenizer without parameters
    o1 = by_name["HiDreamO1"]({"image_model": "hidream_o1"})
    te_sd = o1.process_clip_state_dict({})
    o1_clip = comfy.sd.CLIP(o1.clip_target(), tokenizer_data=te_sd, parameters=comfy.utils.calculate_parameters(te_sd), state_dict=te_sd)
    dit = torch.nn.Linear(4, 4, dtype=torch.bfloat16)
    o1_unet = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=dit, get_dtype=lambda: torch.bfloat16, model_config=types.SimpleNamespace(quant_config=None)))
    o1_objects = types.SimpleNamespace(unet=o1_unet, clip=o1_clip, vae=comfy.sd.VAE(sd=o1.process_vae_state_dict({})))
    cpu = torch.device("cpu")
    o1_roles = forge_loader.native_roles(types.SimpleNamespace(arch="dit"), o1_objects, cpu)
    o1_info = forge_loader.weights_info(o1_unet.model, "Automatic", cpu, o1_roles)
    checks["Weights format: a text encoder without parameters (HiDream-O1) has no dtype and no TE role, the DiT and the VAE keep theirs"] = (
        sum(1 for _ in o1_clip.cond_stage_model.parameters()) == 0 and forge_loader.module_dtype(o1_clip.cond_stage_model) is None
        and forge_loader.module_dtype(dit) == torch.bfloat16 and forge_loader.role_weights(o1_clip.cond_stage_model, None, cpu) == ""
        and o1_roles == {"DiT": "bfloat16", "VAE": "float32"} and o1_info["text"] == "DiT bfloat16, VAE float32")

    import node_helpers
    import pydantic
    from modules import infotext_utils, paths
    from modules_forge import family_hints, family_ui, model_index, role_loader
    from modules_forge.comfy_recipes import audio_encoder, clip_vision, wan

    fun = families.describe(by_name["WAN21_FunControl2V"])
    wan22 = families.describe(by_name["WAN22_T2V"])
    family["WAN21_FunControl2V"], family["WAN22_T2V"] = fun, wan22
    with open(os.path.join(ROOT, "tools", "comfy_contract.json"), encoding="utf-8") as f:
        contract = json.load(f)["recipes"]
    checks["Wan Fun Control hints: WanFunControlToVideo as the video conditioning recipe wan_fun_control on by default, 4k+1 frames at 16 fps, the steps, CFG and sampler of the card"] = (
        family_hints.RECIPES["wan_fun_control"] == {"function": "wan.wan_fun_control_to_video", "applies_to": "video_cond", "inputs": {"control_video": "control_video", "first_frame": "start_image"}, "infotext": "Wan recipe"}
        and native_pipeline.recipe("wan_fun_control") is wan.wan_fun_control_to_video and native_pipeline.recipe("trim_video_latent") is wan.trim_video_latent
        and fun.recipes == ("wan_fun_control",) and fun.frames_rule == {"step": 4, "offset": 1, "fps": 16} and not fun.smoke_verified
        and fun.defaults == {"steps": 50, "cfg": 6.0, "sampler": "euler", "scheduler": "simple", "recipes": {"wan_fun_control": {}}})
    checks["Wan 2.2 Fun Control 5B detects as WAN22_T2V: its fun_control variant, from the file name, runs Wan22FunControlToVideo, the TI2V file keeps no recipe"] = (
        family_hints.RECIPES["wan22_fun_control"]["inputs"] == {"control_video": "control_video", "reference_images": "ref_image"} and native_pipeline.recipe("wan22_fun_control") is wan.wan22_fun_control_to_video
        and wan22.recipes == ("wan22_fun_control",) and wan22.defaults is None and wan22.variants == {"fun_control": {"match": "fun_control", "recipe": "wan22_fun_control", "defaults": {"steps": 50, "cfg": 6.0}}}
        and family_controls.detect_variant(wan22, "/x/wan2.2_fun_control_5B_bf16.safetensors") == "fun_control" and family_controls.detect_variant(wan22, "/x/Wan2_2-TI2V-5B_fp8_e5m2_scaled_KJ.safetensors") == "None"
        and wan22.smoke_verified)
    checks["the recipes of Wan, the clip vision loader and the audio encoder loader are in the contract that tools/recipes_check.py compares with the pin"] = (
        {k: (v["source"], v["symbol"], v["local_delta"] is None) for k, v in contract.items() if k.split(".")[0] in ("wan", "clip_vision", "audio_encoder") and v.get("kind") != "local"} == {
            "wan.wan_fun_control_to_video": ("comfy_extras/nodes_wan.py", "WanFunControlToVideo.execute", True), "wan.wan22_fun_control_to_video": ("comfy_extras/nodes_wan.py", "Wan22FunControlToVideo.execute", True),
            "wan.wan_image_to_video": ("comfy_extras/nodes_wan.py", "WanImageToVideo.execute", True),
            "wan.trim_video_latent": ("comfy_extras/nodes_wan.py", "TrimVideoLatent.execute", True), "clip_vision.clip_vision_loader": ("nodes.py", "CLIPVisionLoader.load_clip", False),
            "audio_encoder.audio_encoder_loader": ("comfy_extras/nodes_audio_encoder.py", "AudioEncoderLoader.execute", False),
            "wan.wan_camera_image_to_video_node": ("comfy_extras/nodes_wan.py", "WanCameraImageToVideo.execute", True),
            "wan.wan_camera_embedding": ("comfy_extras/nodes_camera_trajectory.py", "WanCameraEmbedding.execute", True),
            "wan.process_pose_params": ("comfy_extras/nodes_camera_trajectory.py", "process_pose_params", True), "wan.Camera": ("comfy_extras/nodes_camera_trajectory.py", "Camera", True),
            "wan.ray_condition": ("comfy_extras/nodes_camera_trajectory.py", "ray_condition", True), "wan.get_camera_motion": ("comfy_extras/nodes_camera_trajectory.py", "get_camera_motion", True)})

    class WanVAE(ToyVAE):
        def __init__(self, channels=16, ratio=8):
            super().__init__()
            self.latent_channels, self.ratio = channels, ratio

        def spacial_compression_encode(self):
            return self.ratio

        def encode(self, pixels):
            self.calls.append(("encode", list(pixels.shape)))
            frames = pixels[::4, ::self.ratio, ::self.ratio, :].mean(-1)
            return frames[None, None].repeat(1, self.latent_channels, 1, 1, 1)

    control = torch.stack([torch.stack(torch.meshgrid(torch.linspace(0, 1, 48), torch.linspace(0, 1, 64), indexing="ij") + (torch.full([48, 64], t / 20),), -1) for t in range(20)])
    start = Image.fromarray(numpy.random.RandomState(11).randint(0, 256, (48, 64, 3), dtype=numpy.uint8))
    received, made = [], []

    def fake_cond(positive, negative, vae, width, height, length, batch_size, start_image=None, control_video=None, strength=1.0):
        received.append({"size": (width, height, length, batch_size), "start_image": start_image, "control_video": control_video, "strength": strength, "conds": (positive, negative)})
        latent = {"samples": torch.full([batch_size, 16, (length - 1) // 4 + 1, height // 8, width // 8], 0.25), "noise_mask": torch.full([1, 1, (length - 1) // 4 + 1, height // 8, width // 8], 0.5)}
        out = (node_helpers.conditioning_set_values(positive, {"fake": 1}), node_helpers.conditioning_set_values(negative, {"fake": 2}), latent, 2)
        made.append(out)
        return out

    with tempfile.TemporaryDirectory() as folder:
        clip_path = os.path.join(folder, "control.mp4")
        media.mp4(media.MediaResult("video", native_pipeline.frames_uint8(control), 16.0), clip_path)
        with open(clip_path, "rb") as f:
            control_bytes = f.read()
    control_read = media.read_video(io.BytesIO(control_bytes))[0]

    def wan_generate(name="WAN21_FunControl2V", prompts=("a cat walks",), sd_model=None, vae=None, audio_encoder=None, **fields):
        received.clear()
        made.clear()
        p = toy_p(list(prompts), name=name, **dict({"width": 64, "height": 48, "frames": 17}, **fields))
        if sd_model is not None:
            p.sd_model = types.SimpleNamespace(**dict(vars(p.sd_model), **sd_model))
        p.sd_model.forge_objects.vae = vae or WanVAE()
        p.sd_model.forge_objects.audio_encoder = audio_encoder
        p.sd_model.family = dataclasses.replace(p.sd_model.family, text_route="weighted")
        sampled = []

        def spy_native(unet, positive, negative, latent, **kwargs):
            sampled.append((positive, negative, latent, kwargs["denoise_mask"]))
            return latent + 1

        original_native, sampling_host.sample_native = sampling_host.sample_native, spy_native
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                result = native_pipeline.generate(p)
        except (ValueError, NotImplementedError) as e:
            result = e
        finally:
            sampling_host.sample_native = original_native
        return p, result, sampled, [x for x in out.getvalue().splitlines() if "live previews" not in x]

    fake_family = dataclasses.replace(fun, recipes=("fake_cond",), defaults=dict(fun.defaults, recipes={"fake_cond": {}}))
    wan.fake_cond = fake_cond
    family_hints.RECIPES["fake_cond"] = {"function": "wan.fake_cond", "applies_to": "video_cond", "inputs": {"control_video": "control_video", "first_frame": "start_image"},
                                         "outputs": ("positive", "negative", "latent", "trim_latent"), "infotext": "Test recipe"}
    try:
        p, result, sampled, lines = wan_generate(sd_model={"family": fake_family}, control_video=control_bytes, first_frame=start, recipes={"fake_cond": {"strength": 0.5}})
        node, args, calls_made = made[0] if made else None, received[0] if received else {}, len(received)
        decoded = p.sd_model.forge_objects.vae.calls
        batched = wan_generate(prompts=("a cat walks", "a cat walks"), sd_model={"family": fake_family}, control_video=control_bytes)
        batched_made = len(made)
        edited = wan_generate(prompts=("a [cat:dog:2] walks",), sd_model={"family": fake_family}, control_video=control_bytes)
        edited_made = len(made)
        hires = wan_generate(sd_model={"family": fake_family}, control_video=control_bytes, enable_hr=True, hr_sampler_name=None, hr_scheduler=None)
    finally:
        del family_hints.RECIPES["fake_cond"]
        del wan.fake_cond
    checks["video conditioning recipe: one call after the encode with the flat conds, the size, one video and the inputs read like LoadVideo and LoadImage"] = (
        not isinstance(result, Exception) and calls_made == 1 and args["size"] == (64, 48, 17, 1) and args["strength"] == 0.5
        and torch.equal(args["control_video"], control_read) and torch.equal(args["start_image"], native_pipeline.picture(start))
        and [x[0].tolist() for x in args["conds"][0]] != [x[0].tolist() for x in args["conds"][1]] and lines == [])
    checks["video conditioning recipe: the conds and the latent of the node are what sample_native gets, its noise_mask as the denoise mask"] = (
        len(sampled) == 1 and all(a is b for a, b in zip(sampled[0][0], node[0])) and all(a is b for a, b in zip(sampled[0][1], node[1]))
        and len(sampled[0][0]) == len(node[0]) and len(sampled[0][1]) == len(node[1]) and sampled[0][0][0][1]["fake"] == 1 and sampled[0][1][0][1]["fake"] == 2
        and sampled[0][2] is node[2]["samples"] and sampled[0][3] is node[2]["noise_mask"])
    checks["video conditioning recipe: a trim_latent the node returns cuts the sampled latent like TrimVideoLatent before the decode"] = (
        p.trim_latent == 2 and decoded == [("decode", [1, 16, 3, 6, 8])] and list(p.native_frames[0].shape) == [9, 48, 64, 3])
    checks["video conditioning recipe: the infotext writes the recipe and its arguments that differ from the node defaults, and pasting it gives them back to recipes"] = (
        p.extra_generation_params["Test recipe"] == "fake_cond" and p.extra_generation_params["Test recipe arguments"] == '{"strength": 0.5}'
        and native_pipeline.recipe_infotext({"infotext": "Test recipe"}, "fake_cond", fake_cond, {"strength": 1.0}) == {"Test recipe": "fake_cond"}
        and native_pipeline.recipe_infotext({}, "fake_cond", fake_cond, {"strength": 0.5}) == {})
    checks["video conditioning recipe: a batch of 2 and prompt editing stop with a legible error, the batch before the encode, and hires fix on a video is refused as before"] = (
        isinstance(batched[1], ValueError) and str(batched[1]) == "Wan Fun Control takes a batch size of 1 with its video conditioning recipe: the request asks for 2" and batched_made == 0 and batched[2] == []
        and isinstance(edited[1], ValueError) and str(edited[1]) == "Wan Fun Control takes no prompt editing with its video conditioning recipe: the prompt or the negative prompt changes during sampling" and edited_made == 0 and edited[2] == []
        and isinstance(hires[1], ValueError) and str(hires[1]).startswith("Wan Fun Control does not run hires fix, img2img or inpaint on a video"))

    p, result, sampled, lines = wan_generate(control_video=control_bytes, first_frame=start, last_frame=start, pose_video=control_bytes, camera_pose="Pan Left")
    positive, negative, latent, mask = sampled[0] if sampled else (None, None, None, None)
    direct = wan.wan_fun_control_to_video([[torch.zeros([1, 2, 4]), {}]], [[torch.zeros([1, 2, 4]), {}]], WanVAE(), 64, 48, 17, 1, start_image=native_pipeline.picture(start), control_video=control_read)
    checks["Wan Fun Control: the default recipe writes the concat latent of WanFunControlToVideo on both conds, samples its zero latent without a mask and decodes it whole"] = (
        not isinstance(result, Exception) and torch.equal(positive[0][1]["concat_latent_image"], direct[0][0][1]["concat_latent_image"]) and torch.equal(negative[0][1]["concat_latent_image"], direct[1][0][1]["concat_latent_image"])
        and sorted(positive[0][1]) == ["concat_latent_image"] and latent is p.video_latent and torch.equal(latent, direct[2]["samples"]) and mask is None and p.trim_latent == 0
        and p.sd_model.forge_objects.vae.calls == [("encode", [1, 48, 64, 3]), ("encode", [17, 48, 64, 3]), ("decode", [1, 16, 5, 6, 8])]
        and p.extra_generation_params["Wan recipe"] == "wan_fun_control" and "Wan recipe arguments" not in p.extra_generation_params)
    checks["Wan Fun Control: inputs its recipe does not take are left out with a notice, the last frame alone as its recipe takes the first, the typed video fields by name"] = lines == [
        "Notice: Wan Fun Control takes no last frame with its video conditioning recipe: left out",
        "Notice: Wan Fun Control takes pose_video, camera_pose only in a video from a recipe that takes them: they are left out"]
    still = wan_generate(frames=1, control_video=control_bytes)
    unread = wan_generate(control_video=b"x" * 64)
    plain = wan_generate(name="Anima", control_video=control_bytes, vae=LatentVAE())
    checks["Wan Fun Control: a still runs without the recipe and leaves the control video out, an unreadable control video stops with its field before the recipe, another family leaves it out"] = (
        not isinstance(still[1], Exception) and still[2][0][0][0][1] == {} and "Wan recipe" not in still[0].extra_generation_params
        and still[3] == ["Notice: Wan Fun Control takes control_video only in a video from a recipe that takes them: they are left out"]
        and isinstance(unread[1], ValueError) and str(unread[1]).startswith("control_video: ") and unread[2] == []
        and not isinstance(plain[1], Exception) and "Notice: Anima takes control_video only in a video from a recipe that takes them: they are left out" in plain[3])
    params = infotext_utils.parse_generation_parameters('a cat\nSteps: 4, Sampler: Euler, Seed: 1, Size: 64x48, Wan recipe: wan_fun_control, Frames: 17')
    camera = infotext_utils.parse_generation_parameters('a cat\nSteps: 4, Sampler: Euler, Seed: 1, Size: 64x48, Wan recipe: wan22_fun_control, Wan recipe arguments: ' + infotext_utils.quote('{"speed": 2.0}'))
    checks["paste back: the recipe of the infotext and its arguments become recipes, a text without one gives none"] = (
        native_pipeline.pasted_recipes(params) == {"wan_fun_control": {}} and native_pipeline.pasted_recipes(camera) == {"wan22_fun_control": {"speed": 2.0}}
        and native_pipeline.pasted_recipes(infotext_utils.parse_generation_parameters("a cat\nSteps: 4, Sampler: Euler, Seed: 1")) == {})
    saved_paste = dict(infotext_utils.paste_fields)
    infotext_utils.paste_fields["txt2img"] = {"init_img": None, "fields": [], "override_settings_component": None}
    try:
        text = "a cat\nSteps: 4, Sampler: Euler, Seed: 1, Size: 64x48, Wan recipe: wan22_fun_control, Wan recipe arguments: " + infotext_utils.quote('{"speed": 2.0}')
        pasted = models.StableDiffusionTxt2ImgProcessingAPI(infotext=text)
        api.Api.apply_infotext(None, pasted, "txt2img")
        kept = models.StableDiffusionTxt2ImgProcessingAPI(infotext=text, recipes={"wan22_fun_control": {}})
        api.Api.apply_infotext(None, kept, "txt2img")
        bare = models.StableDiffusionTxt2ImgProcessingAPI(infotext="a cat\nSteps: 4, Sampler: Euler, Seed: 1")
        api.Api.apply_infotext(None, bare, "txt2img")
    finally:
        infotext_utils.paste_fields.clear()
        infotext_utils.paste_fields.update(saved_paste)
    checks["API: an infotext with a recipe fills recipes of the request, recipes the request sets win, an infotext without one leaves it unset"] = (
        pasted.recipes == {"wan22_fun_control": {"speed": 2.0}} and kept.recipes == {"wan22_fun_control": {}} and bare.recipes is None)

    vae22 = WanVAE(48, 16)
    variant22 = {"family": wan22, "sd_checkpoint_info": types.SimpleNamespace(filename="/x/wan2.2_fun_control_5B_bf16.safetensors")}
    p, result, sampled, lines = wan_generate(name="WAN22_T2V", sd_model=variant22, vae=vae22, control_video=control_bytes, reference_images=[start, start], width=64, height=64)
    direct = wan.wan22_fun_control_to_video([[torch.zeros([1, 2, 4]), {}]], [[torch.zeros([1, 2, 4]), {}]], WanVAE(48, 16), 64, 64, 17, 1, ref_image=native_pipeline.picture(start), control_video=control_read)
    ti2v = wan_generate(name="WAN22_T2V", sd_model={"family": wan22, "sd_checkpoint_info": types.SimpleNamespace(filename="/x/Wan2_2-TI2V-5B_fp8_e5m2_scaled_KJ.safetensors")}, vae=WanVAE(48, 16), width=64, height=64)
    checks["Wan 2.2 Fun Control: the fun_control variant runs Wan22FunControlToVideo with the control video and the first reference image, the TI2V file samples as before"] = (
        not isinstance(result, Exception) and sorted(sampled[0][0][0][1]) == ["concat_latent_image", "concat_mask", "concat_mask_index", "reference_latents"]
        and all(torch.equal(sampled[0][0][0][1][k], direct[0][0][1][k]) for k in ("concat_latent_image", "concat_mask")) and torch.equal(sampled[0][0][0][1]["reference_latents"][0], direct[0][0][1]["reference_latents"][0])
        and list(sampled[0][2].shape) == [1, 48, 5, 4, 4] and p.extra_generation_params["Wan recipe"] == "wan22_fun_control"
        and lines == ["Notice: Wan 2.2 5B takes one of the reference images with its wan22_fun_control recipe: 1 left out"]
        and not isinstance(ti2v[1], Exception) and ti2v[2][0][0][0][1] == {} and ti2v[2][0][3] is None and "Wan recipe" not in ti2v[0].extra_generation_params and ti2v[3] == [])
    checks["UI: reference slots for the Wan 2.2 fun_control variant, whose recipe takes a reference image, not for the TI2V file nor Wan Fun Control 2.1"] = (
        family_ui.takes_references(wan22, "fun_control") and not family_ui.takes_references(wan22, "None") and not family_ui.takes_references(fun))

    checks["roles: clip vision in models/clip_vision and audio encoder in models/audio_encoders, with their settings, Model parts and the early settings of a request"] = (
        model_index.FOLDERS["clip_vision"] == ("clip_vision",) and model_index.FOLDERS["audio_encoder"] == ("audio_encoders",)
        and family_controls.INDEX_ROLES["clip_vision"] == "clip_vision" and family_controls.INDEX_ROLES["audio_encoder"] == "audio_encoder"
        and family_controls.ROLES["clip_vision"] == "sd_clip_vision" and family_controls.ROLES["audio_encoder"] == "sd_audio_encoder"
        and all(shared.opts.data_labels[k].default == "Automatic" for k in ("sd_clip_vision", "sd_audio_encoder"))
        and {"sd_clip_vision", "sd_audio_encoder"} <= set(processing.role_options)
        and family_controls.extra_roles(types.SimpleNamespace(roles={"clip_vision": None, "audio_encoder": None})) == ["clip_vision", "audio_encoder"] and family_controls.extra_roles(fun) == [])
    for folder, name in (("clip_vision", "toy_clip_vision"), ("audio_encoders", "toy_audio_encoder")):
        os.makedirs(os.path.join(paths.models_path, folder), exist_ok=True)
        safetensors.torch.save_file({"weight": torch.zeros([2, 2])}, os.path.join(paths.models_path, folder, f"{name}.safetensors"))
    optional = types.SimpleNamespace(name="Toy", label="Toy family", roles={"clip_vision": None, "audio_encoder": None})
    loads, saved_opts = [], {k: shared.opts.data.get(k) for k in ("sd_clip_vision", "sd_audio_encoder")}
    stubs = {"model_options": lambda *args: {}, "load_diffusion_model": lambda *args, **kwargs: types.SimpleNamespace(model=types.SimpleNamespace(), is_dynamic=lambda: False),
             "text_encoder_option": lambda *args: types.SimpleNamespace(create_text_encoder=lambda family: types.SimpleNamespace(_load_clip_from_checkpoint=lambda: None)),
             "vae_file": lambda *args: "vae.safetensors", "load_vae": lambda *args: "vae"}
    saved = {k: getattr(role_loader, k) for k in stubs}
    loaders = clip_vision.clip_vision_loader, audio_encoder.audio_encoder_loader
    failures, found_parts = [], []
    try:
        for k, v in stubs.items():
            setattr(role_loader, k, v)
        with contextlib.redirect_stdout(io.StringIO()):
            shared.opts.data.update(sd_clip_vision="Automatic", sd_audio_encoder="Automatic")
            found_parts.append(role_loader.load_roles(types.SimpleNamespace(filename="dit.safetensors"), optional, None, None, "Automatic"))
            infotext_automatic = native_pipeline.infotext(types.SimpleNamespace(sd_model=types.SimpleNamespace(family=dataclasses.replace(fun, roles=dict(fun.roles, clip_vision=None, audio_encoder=None))), variant=None))
            for role, value in (("clip_vision", "toy_clip_vision"), ("audio_encoder", "toy_audio_encoder.safetensors")):
                shared.opts.data[family_controls.ROLES[role]] = value
                try:
                    role_loader.optional_role(optional, role)
                except RuntimeError as e:
                    failures.append(str(e))
            items = family_controls.role_items("clip_vision"), family_controls.role_items("audio_encoder")
            clip_vision.clip_vision_loader = lambda path: loads.append(("clip_vision", os.path.basename(path))) or "clip vision model"
            audio_encoder.audio_encoder_loader = lambda path: loads.append(("audio_encoder", os.path.basename(path))) or "audio encoder model"
            found_parts.append(role_loader.load_roles(types.SimpleNamespace(filename="dit.safetensors"), optional, None, None, "Automatic"))
            infotext_set = native_pipeline.infotext(types.SimpleNamespace(sd_model=types.SimpleNamespace(family=dataclasses.replace(fun, roles=dict(fun.roles, clip_vision=None, audio_encoder=None))), variant=None))
            shared.opts.data["sd_clip_vision"] = "missing_clip_vision"
            try:
                role_loader.optional_file(optional, "clip_vision")
                missing = None
            except RuntimeError as e:
                missing = str(e)
            unknown = family_controls.role_error({"sd_clip_vision": "missing_clip_vision", "sd_audio_encoder": "Automatic"})
    finally:
        for k, v in saved.items():
            setattr(role_loader, k, v)
        clip_vision.clip_vision_loader, audio_encoder.audio_encoder_loader = loaders
        for k, v in saved_opts.items():
            if v is None:
                shared.opts.data.pop(k, None)
            else:
                shared.opts.data[k] = v
    checks["roles: Automatic loads no clip vision and no audio encoder, a file of the setting loads by name or stem through CLIPVisionLoader and AudioEncoderLoader, with a legible error for a file that is not one"] = (
        found_parts[0]["clip_vision"] is None and found_parts[0]["audio_encoder"] is None and "clip_vision" in found_parts[0] and "audio_encoder" in found_parts[0]
        and found_parts[1]["clip_vision"] == "clip vision model" and found_parts[1]["audio_encoder"] == "audio encoder model"
        and loads == [("clip_vision", "toy_clip_vision.safetensors"), ("audio_encoder", "toy_audio_encoder.safetensors")]
        and failures == ["ERROR: clip vision file is invalid and does not contain a valid vision model.", "ERROR: audio encoder not supported."]
        and items == (["Automatic", "toy_clip_vision.safetensors"], ["Automatic", "toy_audio_encoder.safetensors"])
        and missing == "Toy family: sd_clip_vision 'missing_clip_vision' not found: put it in models/clip_vision or use Automatic"
        and unknown == "sd_clip_vision 'missing_clip_vision' not found: put it in models/clip_vision or use Automatic")
    checks["roles: the infotext names the clip vision and the audio encoder of a family that takes them, none with Automatic, and families without the roles write nothing"] = (
        infotext_automatic["CLIP vision"] is None and infotext_automatic["Audio encoder"] is None
        and infotext_set["CLIP vision"] == "toy_clip_vision.safetensors" and infotext_set["Audio encoder"] == "toy_audio_encoder.safetensors"
        and "CLIP vision" not in native_pipeline.infotext(types.SimpleNamespace(sd_model=types.SimpleNamespace(family=fun), variant=None)))
    loaded = forge_loader.ForgeSD("unet", "clip", "vae", None)
    loaded.clip_vision, loaded.audio_encoder = "clip vision model", "audio encoder model"
    checks["ForgeSD.shallow_copy keeps the clip vision and the audio encoder of the loader, SD objects get None"] = (
        (loaded.shallow_copy().shallow_copy().clip_vision, loaded.shallow_copy().audio_encoder) == ("clip vision model", "audio encoder model")
        and (lambda x: (x.clip_vision, x.audio_encoder))(forge_loader.ForgeSD("unet", "clip", "vae", None).shallow_copy()) == (None, None))

    fields = ("control_video", "pose_video", "face_video", "background_video", "character_mask", "camera_pose")
    png_bytes = base64.b64decode(png(start))
    as_api = api.decode_family_images({"control_video": base64.b64encode(control_bytes).decode(), "pose_video": "data:video/mp4;base64," + base64.b64encode(control_bytes).decode(), "character_mask": png(start), "camera_pose": "Pan Left"})
    refused, poses = [], []
    for name in fields[:5]:
        try:
            api.decode_family_images({name: "abc"})
        except api.HTTPException as e:
            refused.append((e.status_code, e.detail))
    for pose in ("Pan Left", "Spin"):
        try:
            poses.append(models.StableDiffusionTxt2ImgProcessingAPI(camera_pose=pose).camera_pose)
        except pydantic.ValidationError as e:
            poses.append([x["loc"] for x in e.errors()])
    checks["API: control, pose, face and background videos, character mask and camera pose are typed fields with a description, the files decoded from base64 or a data URL, bad base64 a 422 and a camera pose outside the node choices refused"] = (
        all(k in models.StableDiffusionTxt2ImgProcessingAPI.model_fields and k in models.StableDiffusionImg2ImgProcessingAPI.model_fields and models.StableDiffusionTxt2ImgProcessingAPI.model_fields[k].description for k in fields)
        and set(fields) <= {f.name for f in dataclasses.fields(processing.StableDiffusionProcessing)}
        and as_api == {"control_video": control_bytes, "pose_video": control_bytes, "character_mask": png_bytes}
        and refused == [(422, f"{name}: invalid base64 file") for name in fields[:5]]
        and poses == ["Pan Left", [("camera_pose",)]] and family_hints.CAMERA_POSES == (
            "Static", "Pan Up", "Pan Down", "Pan Left", "Pan Right", "Zoom In", "Zoom Out", "Anti Clockwise (ACW)", "ClockWise (CW)")
        and torch.equal(native_pipeline.cond_input("character_mask", png_bytes), native_pipeline.mask_frames(png_bytes)) and torch.equal(native_pipeline.cond_input("character_mask", control_bytes), native_pipeline.mask_frames(control_bytes)))

    import inspect
    cam21, cam22 = families.describe(by_name["WAN21_Camera"]), families.describe(by_name["WAN22_Camera"])
    family["WAN21_Camera"], family["WAN22_Camera"] = cam21, cam22
    checks["Wan Fun Camera hints: wan_camera on by default for 2.1 and 2.2, camera pose from its field (the poses of CAMERA_DICT) and the first frame as start_image, the frames, steps, CFG and sampler of Wan Fun Control"] = (
        family_hints.RECIPES["wan_camera"] == {"function": "wan.wan_camera_image_to_video", "applies_to": "video_cond", "inputs": {"camera_pose": "camera_pose", "first_frame": "start_image"}, "infotext": "Wan recipe",
                                               "choices": {"camera_pose": family_hints.CAMERA_POSES}}
        and native_pipeline.recipe("wan_camera") is wan.wan_camera_image_to_video and (cam21.label, cam22.label) == ("Wan 2.1 Fun Camera", "Wan 2.2 Fun Camera")
        and tuple(k for k in wan.CAMERA_DICT if not k.startswith("base_")) == family_hints.CAMERA_POSES
        and all(x.recipes == ("wan_camera",) and x.frames_rule == {"step": 4, "offset": 1, "fps": 16} and not x.smoke_verified and not family_ui.takes_references(x)
                and x.defaults == {"steps": 50, "cfg": 6.0, "sampler": "euler", "scheduler": "simple", "recipes": {"wan_camera": {}}} for x in (cam21, cam22)))
    try:
        native_pipeline.chosen(types.SimpleNamespace(recipes={"wan_camera": {"camera_pose": "Spin"}}), cam21)
        bad_pose = None
    except ValueError as e:
        bad_pose = str(e)
    checks["wan_camera: a camera pose given as a recipe argument is checked against the node choices"] = (
        bad_pose == "recipe wan_camera: camera_pose takes one of Static, Pan Up, Pan Down, Pan Left, Pan Right, Zoom In, Zoom Out, Anti Clockwise (ACW), ClockWise (CW), not 'Spin'"
        and native_pipeline.chosen(types.SimpleNamespace(recipes={"wan_camera": {"camera_pose": "Pan Up"}}), cam21) == {"wan_camera": {"camera_pose": "Pan Up"}})

    glue, embedding = inspect.signature(wan.wan_camera_image_to_video).parameters, inspect.signature(wan.wan_camera_embedding).parameters
    glued, saved_camera = [], (wan.wan_camera_embedding, wan.wan_camera_image_to_video_node)
    wan.wan_camera_embedding = lambda *args, **kwargs: glued.append(("embedding", args, kwargs)) or ("camera embedding", args[1], args[2], args[3])
    wan.wan_camera_image_to_video_node = lambda *args, **kwargs: glued.append(("node", args, kwargs)) or ("positive", "negative", {"samples": "latent"})
    try:
        bare = wan.wan_camera_image_to_video("pos", "neg", "vae", 64, 48, 17, 1)
        given = wan.wan_camera_image_to_video("pos", "neg", "vae", 64, 48, 17, 1, start_image="image", camera_pose="Zoom In", speed=2.0, fx=0.4, fy=0.6, cx=0.3, cy=0.7)
    finally:
        wan.wan_camera_embedding, wan.wan_camera_image_to_video_node = saved_camera
    checks["wan_camera: WanCameraEmbedding with the pose, the size and the scalars, then WanCameraImageToVideo with its embedding as camera_conditions, Static and the node defaults when they are not given"] = (
        glued == [("embedding", ("Static", 64, 48, 17, 1.0, 0.5, 0.5, 0.5, 0.5), {}),
                  ("node", ("pos", "neg", "vae", 64, 48, 17, 1), {"start_image": None, "camera_conditions": "camera embedding"}),
                  ("embedding", ("Zoom In", 64, 48, 17, 2.0, 0.4, 0.6, 0.3, 0.7), {}),
                  ("node", ("pos", "neg", "vae", 64, 48, 17, 1), {"start_image": "image", "camera_conditions": "camera embedding"})]
        and bare == given == ("positive", "negative", {"samples": "latent"}) and glue["camera_pose"].default == family_hints.CAMERA_POSES[0] == "Static"
        and all(glue[k].default == embedding[k].default for k in ("speed", "fx", "fy", "cx", "cy")))

    poses_seen, original_embedding = [], wan.wan_camera_embedding
    wan.wan_camera_embedding = lambda *args, **kwargs: poses_seen.append(args) or original_embedding(*args, **kwargs)
    try:
        p, result, sampled, lines = wan_generate(name="WAN21_Camera", first_frame=start, camera_pose="Anti Clockwise (ACW)", recipes={"wan_camera": {"speed": 2.0}})
        static = wan_generate(name="WAN21_Camera", last_frame=start, control_video=control_bytes)
        low_noise = wan_generate(name="WAN22_Camera", camera_pose="Zoom In")
    finally:
        wan.wan_camera_embedding = original_embedding
    positive, negative, latent, mask = sampled[0] if sampled else (None, None, None, None)
    direct = wan.wan_camera_image_to_video([[torch.zeros([1, 2, 4]), {}]], [[torch.zeros([1, 2, 4]), {}]], WanVAE(), 64, 48, 17, 1, start_image=native_pipeline.picture(start), camera_pose="Anti Clockwise (ACW)", speed=2.0)
    turned = wan.wan_camera_embedding("Anti Clockwise (ACW)", 64, 48, 17, 2.0)[0]
    checks["Wan Fun Camera: the request camera pose reaches the recipe as a str, its embedding and the first frame are written on both conds as WanCameraImageToVideo does, the zero latent sampled without a mask"] = (
        not isinstance(result, Exception) and poses_seen[:1] == [("Anti Clockwise (ACW)", 64, 48, 17, 2.0, 0.5, 0.5, 0.5, 0.5)] and type(poses_seen[0][0]) is str
        and sorted(positive[0][1]) == sorted(negative[0][1]) == ["camera_conditions", "concat_latent_image", "concat_mask"] and list(positive[0][1]["camera_conditions"].shape) == [1, 24, 5, 48, 64]
        and all(torch.equal(x[0][1][k], d[0][1][k]) for x, d in ((positive, direct[0]), (negative, direct[1])) for k in ("camera_conditions", "concat_latent_image", "concat_mask"))
        and torch.equal(positive[0][1]["camera_conditions"], turned) and latent is p.video_latent and torch.equal(latent, direct[2]["samples"]) and mask is None
        and p.sd_model.forge_objects.vae.calls == [("encode", [1, 48, 64, 3]), ("decode", [1, 16, 5, 6, 8])] and lines == [])
    checks["Wan Fun Camera: the infotext writes the recipe, its arguments that differ from the node defaults and the camera pose"] = (
        p.extra_generation_params.get("Wan recipe") == "wan_camera" and p.extra_generation_params.get("Wan recipe arguments") == '{"speed": 2.0}'
        and p.extra_generation_params.get("Camera pose") == "Anti Clockwise (ACW)")
    still_camera = wan.wan_camera_embedding("Static", 64, 48, 17)[0]
    checks["Wan Fun Camera: without camera_pose the recipe runs Static and the infotext has no Camera pose, the last frame and a control video are left out with a notice"] = (
        not isinstance(static[1], Exception) and poses_seen[1:2] == [("Static", 64, 48, 17, 1.0, 0.5, 0.5, 0.5, 0.5)] and sorted(static[2][0][0][0][1]) == ["camera_conditions"]
        and torch.equal(static[2][0][0][0][1]["camera_conditions"], still_camera) and static[0].extra_generation_params.get("Wan recipe") == "wan_camera"
        and "Camera pose" not in static[0].extra_generation_params and "Wan recipe arguments" not in static[0].extra_generation_params
        and static[3] == ["Notice: Wan 2.1 Fun Camera takes no last frame with its video conditioning recipe: left out",
                          "Notice: Wan 2.1 Fun Camera takes control_video only in a video from a recipe that takes them: they are left out"])
    checks["Wan 2.2 Fun Camera: the same recipe on its one model, the camera pose in the infotext"] = (
        not isinstance(low_noise[1], Exception) and poses_seen[2:3] == [("Zoom In", 64, 48, 17, 1.0, 0.5, 0.5, 0.5, 0.5)] and sorted(low_noise[2][0][0][0][1]) == ["camera_conditions"]
        and low_noise[0].extra_generation_params.get("Wan recipe") == "wan_camera" and low_noise[0].extra_generation_params.get("Camera pose") == "Zoom In" and low_noise[3] == [])

    written = ", ".join(f"{k}: {infotext_utils.quote(v)}" for k, v in p.extra_generation_params.items() if k in ("Wan recipe", "Wan recipe arguments", "Camera pose"))
    saved_paste = dict(infotext_utils.paste_fields)
    infotext_utils.paste_fields["txt2img"] = {"init_img": None, "fields": [], "override_settings_component": None}
    try:
        pasted = models.StableDiffusionTxt2ImgProcessingAPI(infotext=f"a cat\nSteps: 4, Sampler: Euler, Seed: 1, Size: 64x48, {written}")
        api.Api.apply_infotext(None, pasted, "txt2img")
        kept = models.StableDiffusionTxt2ImgProcessingAPI(infotext=f"a cat\nSteps: 4, Sampler: Euler, Seed: 1, Size: 64x48, {written}", camera_pose="Pan Up")
        api.Api.apply_infotext(None, kept, "txt2img")
        unknown = models.StableDiffusionTxt2ImgProcessingAPI(infotext="a cat\nSteps: 4, Sampler: Euler, Seed: 1, Camera pose: Spin")
        api.Api.apply_infotext(None, unknown, "txt2img")
    finally:
        infotext_utils.paste_fields.clear()
        infotext_utils.paste_fields.update(saved_paste)
    checks["API: an infotext with Camera pose gives it back to camera_pose with the recipe arguments, a camera pose the request sets wins, a pose outside the node choices is left out"] = (
        pasted.camera_pose == "Anti Clockwise (ACW)" and pasted.recipes == {"wan_camera": {"speed": 2.0}} and kept.camera_pose == "Pan Up" and unknown.camera_pose is None)

    import shutil
    import wave
    from modules_forge.comfy_recipes import wan_audio

    s2v, humo, dancer = (families.describe(by_name[name]) for name in ("WAN22_S2V", "WAN21_HuMo", "WAN22_WanDancer"))
    family["WAN22_S2V"], family["WAN21_HuMo"], family["WAN22_WanDancer"] = s2v, humo, dancer
    umt5 = {"text_encoder": "umt5_xxl_fp8_e4m3fn_scaled", "vae": "wan_2.1_vae"}
    checks["Wan audio hints: wan_s2v, wan_humo and wan_dancer as video conditioning recipes on by default, the reference audio to the audio of the node, the reference image and the control video where the node takes them, the first frame as the start image of WanDancer"] = (
        family_hints.RECIPES["wan_s2v"] == {"function": "wan_audio.wan_s2v", "applies_to": "video_cond", "inputs": {"reference_audios": "audio", "reference_images": "ref_image", "control_video": "control_video"}, "infotext": "Wan recipe"}
        and family_hints.RECIPES["wan_humo"] == {"function": "wan_audio.wan_humo", "applies_to": "video_cond", "inputs": {"reference_audios": "audio", "reference_images": "ref_image"}, "infotext": "Wan recipe"}
        and family_hints.RECIPES["wan_dancer"] == {"function": "wan_audio.wan_dancer", "applies_to": "video_cond", "inputs": {"reference_audios": "audio", "first_frame": "start_image"}, "infotext": "Wan recipe"}
        and (native_pipeline.recipe("wan_s2v"), native_pipeline.recipe("wan_humo"), native_pipeline.recipe("wan_dancer")) == (wan_audio.wan_s2v, wan_audio.wan_humo, wan_audio.wan_dancer)
        and (s2v.recipes, humo.recipes, dancer.recipes) == (("wan_s2v",), ("wan_humo",), ("wan_dancer",)) and not any(x.smoke_verified for x in (s2v, humo, dancer)))
    checks["Wan audio hints: the audio encoder role with the file of each family, wav2vec2 for S2V and whisper for HuMo, none for WanDancer, and the frames, fps, steps, CFG and sampler of each"] = (
        s2v.roles == dict(umt5, audio_encoder="wav2vec2_large_english_fp16") and humo.roles == dict(umt5, audio_encoder="whisper_large_v3_fp16") and dancer.roles == umt5
        and [x.frames_rule for x in (s2v, humo, dancer)] == [{"step": 4, "offset": 1, "fps": rate} for rate in (16, 25, 30)]
        and s2v.defaults == {"steps": 40, "cfg": 4.5, "sampler": "euler", "scheduler": "simple", "recipes": {"wan_s2v": {}}}
        and humo.defaults == {"steps": 30, "cfg": 6.0, "sampler": "euler", "scheduler": "simple", "recipes": {"wan_humo": {}}}
        and dancer.defaults == {"steps": 25, "cfg": 5.0, "sampler": "euler", "scheduler": "simple", "recipes": {"wan_dancer": {}}}
        and family_controls.extra_roles(s2v) == family_controls.extra_roles(humo) == ["audio_encoder"] and family_controls.extra_roles(dancer) == []
        and family_ui.takes_references(s2v) and family_ui.takes_references(humo) and not family_ui.takes_references(dancer))

    bodies, glued = ("audio_encoder_encode", "wan_sound_image_to_video", "wan_humo_image_to_video", "wan_dancer_encode_audio", "wan_dancer_video"), []
    saved_bodies, node_out = {k: getattr(wan_audio, k) for k in bodies}, ("positive", "negative", {"samples": "latent"})

    def spy(kind, out):
        return lambda *args, **kwargs: glued.append((kind, args, kwargs)) or out

    for key, kind, out in zip(bodies, ("encode", "s2v", "humo", "dancer audio", "dancer"), ("encoded audio", node_out, node_out, ("dancer features", " fps"), node_out)):
        setattr(wan_audio, key, spy(kind, out))
    try:
        outs = [wan_audio.wan_s2v("pos", "neg", "vae", 64, 48, 9, 1, audio_encoder="encoder", audio="audio", ref_image="image", control_video="control"),
                wan_audio.wan_s2v("pos", "neg", "vae", 64, 48, 9, 1, audio="audio"),
                wan_audio.wan_humo("pos", "neg", "vae", 64, 48, 9, 1, audio_encoder="encoder", audio="audio", ref_image="image"),
                wan_audio.wan_humo("pos", "neg", "vae", 64, 48, 9, 1, audio_encoder="encoder"),
                wan_audio.wan_dancer("pos", "neg", "vae", 48, 64, 9, 1, audio="audio"),
                wan_audio.wan_dancer("pos", "neg", "vae", 48, 64, 9, 1, audio="audio", start_image="image", video_frames=13, audio_inject_scale=0.8),
                wan_audio.wan_dancer("pos", "neg", "vae", 48, 64, 9, 1)]
    finally:
        for k, v in saved_bodies.items():
            setattr(wan_audio, k, v)
    sized, dancer_sized = ("pos", "neg", "vae", 64, 48, 9, 1), ("pos", "neg", "vae", 48, 64, 9)
    checks["wan_s2v and wan_humo: AudioEncoderEncode with the encoder and the audio, then the node with its output and the inputs, no encode without an encoder or an audio; wan_dancer: WanDancerEncodeAudio with the frames of the request or video_frames, then WanDancerVideo without a batch size"] = (
        glued == [("encode", ("encoder", "audio"), {}), ("s2v", sized, {"ref_image": "image", "audio_encoder_output": "encoded audio", "control_video": "control"}),
                  ("s2v", sized, {"ref_image": None, "audio_encoder_output": None, "control_video": None}),
                  ("encode", ("encoder", "audio"), {}), ("humo", sized, {"ref_image": "image", "audio_encoder_output": "encoded audio"}),
                  ("humo", sized, {"ref_image": None, "audio_encoder_output": None}),
                  ("dancer audio", (9, 1.0, "audio"), {}), ("dancer", dancer_sized, {"start_image": None, "audio_encoder_output": "dancer features"}),
                  ("dancer audio", (13, 0.8, "audio"), {}), ("dancer", dancer_sized, {"start_image": "image", "audio_encoder_output": "dancer features"}),
                  ("dancer", dancer_sized, {"start_image": None, "audio_encoder_output": None})]
        and all(x == node_out for x in outs))

    class ToyAudioEncoder:
        def __init__(self, layers):
            self.layers, self.seen = layers, []

        def encode_audio(self, waveform, sample_rate):
            self.seen.append((waveform, sample_rate))
            ramp = torch.linspace(0.5, 1.5, waveform.shape[-1] * 50 // sample_rate)[None, :, None].repeat(1, 1, 4)
            return {"encoded_audio_all_layers": [ramp + i for i in range(self.layers)], "audio_samples": waveform.shape[-1]}

    voice = io.BytesIO()
    with wave.open(voice, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        t = numpy.arange(16000) / 16000
        w.writeframes((numpy.sin(2 * numpy.pi * (220 + 330 * t) * t) * (0.5 + 0.5 * numpy.sin(2 * numpy.pi * 4 * t)) * 12000).astype("<i2").tobytes())
    voice_bytes = voice.getvalue()
    heard = native_pipeline.sound(voice_bytes)
    zero_conds = ([[torch.zeros([1, 2, 4]), {}]], [[torch.zeros([1, 2, 4]), {}]])

    s2v_encoder = ToyAudioEncoder(3)
    p, result, sampled, lines = wan_generate(name="WAN22_S2V", frames=9, audio_encoder=s2v_encoder, reference_audios=[voice_bytes], reference_images=[start])
    positive, negative, latent, mask = sampled[0] if sampled else (None, None, None, None)
    direct = wan_audio.wan_s2v(*zero_conds, WanVAE(), 64, 48, 9, 1, audio_encoder=ToyAudioEncoder(3), audio=heard, ref_image=native_pipeline.picture(start))
    written = native_pipeline.infotext(p) if not isinstance(result, Exception) else {}
    checks["Wan S2V: the first reference audio read like LoadAudio reaches AudioEncoderEncode with the audio encoder of the role, WanSoundImageToVideo writes the audio embeds, the reference latent and the control video on both conds as the recipe called directly"] = (
        not isinstance(result, Exception) and len(s2v_encoder.seen) == 1 and torch.equal(s2v_encoder.seen[0][0], heard["waveform"]) and s2v_encoder.seen[0][1] == heard["sample_rate"] == 16000
        and list(heard["waveform"].shape) == [1, 1, 16000] and sorted(positive[0][1]) == sorted(negative[0][1]) == ["audio_embed", "control_video", "reference_latents"]
        and all(torch.equal(x[0][1][k], d[0][1][k]) for x, d in ((positive, direct[0]), (negative, direct[1])) for k in ("audio_embed", "control_video"))
        and torch.equal(positive[0][1]["reference_latents"][0], direct[0][0][1]["reference_latents"][0]) and bool(positive[0][1]["audio_embed"].any()) and not negative[0][1]["audio_embed"].any()
        and latent is p.video_latent and torch.equal(latent, direct[2]["samples"]) and list(latent.shape) == [1, 16, 3, 6, 8] and mask is None and p.trim_latent == 0 and lines == [])
    checks["Wan S2V: the infotext writes Family, Sampling mode native, Frames and the wan_s2v recipe without arguments"] = (
        written.get("Family") == "WAN22_S2V" and written.get("Sampling mode") == "native" and written.get("Frames") == 9 and written.get("FPS") == 16
        and p.extra_generation_params.get("Wan recipe") == "wan_s2v" and "Wan recipe arguments" not in p.extra_generation_params)

    humo_encoder = ToyAudioEncoder(33)
    p, result, sampled, lines = wan_generate(name="WAN21_HuMo", frames=9, audio_encoder=humo_encoder, reference_audios=[voice_bytes, voice_bytes], reference_images=[start])
    positive, negative, latent, mask = sampled[0] if sampled else (None, None, None, None)
    direct = wan_audio.wan_humo(*zero_conds, WanVAE(), 64, 48, 9, 1, audio_encoder=ToyAudioEncoder(33), audio=heard, ref_image=native_pipeline.picture(start))
    checks["Wan HuMo: one reference audio through AudioEncoderEncode, WanHuMoImageToVideo writes the audio windows and the reference latent as the recipe called directly, zeros on the negative, the other audio left out with a notice"] = (
        not isinstance(result, Exception) and len(humo_encoder.seen) == 1 and torch.equal(humo_encoder.seen[0][0], heard["waveform"])
        and sorted(positive[0][1]) == sorted(negative[0][1]) == ["audio_embed", "reference_latents"]
        and all(torch.equal(x[0][1]["audio_embed"], d[0][1]["audio_embed"]) and torch.equal(x[0][1]["reference_latents"][0], d[0][1]["reference_latents"][0]) for x, d in ((positive, direct[0]), (negative, direct[1])))
        and bool(positive[0][1]["audio_embed"].any()) and not negative[0][1]["audio_embed"].any() and not negative[0][1]["reference_latents"][0].any()
        and torch.equal(latent, direct[2]["samples"]) and mask is None and p.extra_generation_params.get("Wan recipe") == "wan_humo"
        and lines == ["Notice: HuMo on Wan 2.1 takes one of the reference audios with its wan_humo recipe: 1 left out"])

    deaf = wan_generate(name="WAN22_S2V", frames=9, reference_audios=[voice_bytes])
    silent = wan_generate(name="WAN22_S2V", frames=9)
    checks["Wan S2V without an audio encoder: the recipe runs with no audio encoder output, a reference audio is left out with a notice, no notice without one"] = (
        not isinstance(deaf[1], Exception) and sorted(deaf[2][0][0][0][1]) == ["control_video"] and deaf[3] == [
            "Notice: Wan 2.2 speech to video has no audio encoder for its wan_s2v recipe: the reference audio is left out, choose one in the Audio encoder setting"]
        and not isinstance(silent[1], Exception) and sorted(silent[2][0][0][0][1]) == ["control_video"] and silent[3] == [])

    p, result, sampled, lines = wan_generate(name="WAN22_WanDancer", frames=9, width=48, height=64, reference_audios=[voice_bytes], recipes={"wan_dancer": {"video_frames": 9, "audio_inject_scale": 0.8}})
    positive, negative, latent, mask = sampled[0] if sampled else (None, None, None, None)
    direct = wan_audio.wan_dancer(*zero_conds, WanVAE(), 48, 64, 9, 1, audio=heard, video_frames=9, audio_inject_scale=0.8)
    features, fps_string = wan_audio.wan_dancer_encode_audio(9, 0.8, heard)
    plain = wan_generate(name="WAN22_WanDancer", frames=9, width=48, height=64, reference_audios=[voice_bytes])
    checks["WanDancer: WanDancerEncodeAudio reads the reference audio with no audio encoder, its features, fps and audio_inject_scale reach both conds as the recipe called directly; a second of audio over 9 frames gives the fps 10 of the node"] = (
        not isinstance(result, Exception) and sorted(positive[0][1]) == sorted(negative[0][1]) == ["audio_embed", "audio_inject_scale", "fps"]
        and all(torch.equal(x[0][1]["audio_embed"], d[0][1]["audio_embed"]) and x[0][1]["fps"] == d[0][1]["fps"] and x[0][1]["audio_inject_scale"] == 0.8 for x, d in ((positive, direct[0]), (negative, direct[1])))
        and torch.equal(positive[0][1]["audio_embed"], features["audio_feature"]) and features["fps"] == positive[0][1]["fps"] == 10.0 and fps_string.endswith("10.0000")
        and list(latent.shape) == [1, 16, 3, 8, 6] and torch.equal(latent, direct[2]["samples"]) and mask is None and lines == []
        and not isinstance(plain[1], Exception) and plain[2][0][0][0][1]["fps"] == 10.0 and plain[2][0][0][0][1]["audio_inject_scale"] == 1.0 and plain[3] == [])
    record = ", ".join(f"{k}: {infotext_utils.quote(v)}" for k, v in p.extra_generation_params.items() if k in ("Wan recipe", "Wan recipe arguments"))
    checks["WanDancer: the infotext writes the wan_dancer recipe with video_frames and audio_inject_scale, which differ from the defaults, and pasting it gives them back to recipes; without them only the recipe"] = (
        p.extra_generation_params.get("Wan recipe") == "wan_dancer" and p.extra_generation_params.get("Wan recipe arguments") == '{"video_frames": 9, "audio_inject_scale": 0.8}'
        and native_pipeline.pasted_recipes(infotext_utils.parse_generation_parameters(f"a dancer\nSteps: 4, Sampler: Euler, Seed: 1, Size: 48x64, {record}")) == {"wan_dancer": {"video_frames": 9, "audio_inject_scale": 0.8}}
        and plain[0].extra_generation_params.get("Wan recipe") == "wan_dancer" and "Wan recipe arguments" not in plain[0].extra_generation_params)

    os.makedirs(os.path.join(paths.models_path, "audio_encoders"), exist_ok=True)
    safetensors.torch.save_file({"weight": torch.zeros([2, 2])}, os.path.join(paths.models_path, "audio_encoders", "wav2vec2_large_english_fp16.safetensors"))
    saved_option, saved, loads, loader = shared.opts.data.get("sd_audio_encoder"), {k: getattr(role_loader, k) for k in stubs}, [], audio_encoder.audio_encoder_loader
    out = io.StringIO()
    try:
        for k, v in stubs.items():
            setattr(role_loader, k, v)
        audio_encoder.audio_encoder_loader = lambda path: loads.append(os.path.basename(path)) or "audio encoder model"
        with contextlib.redirect_stdout(out):
            shared.opts.data["sd_audio_encoder"] = "Automatic"
            automatic = [role_loader.optional_file(x, "audio_encoder") for x in (s2v, humo, dancer)]
            loaded_parts = [role_loader.load_roles(types.SimpleNamespace(filename="dit.safetensors"), x, None, None, "Automatic") for x in (s2v, humo, dancer)]
            named = [native_pipeline.infotext(types.SimpleNamespace(sd_model=types.SimpleNamespace(family=x), variant=None)).get("Audio encoder") for x in (s2v, humo)]
            shared.opts.data["sd_audio_encoder"] = "wav2vec2_large_english_fp16.safetensors"
            set_file = role_loader.optional_file(humo, "audio_encoder")
            accepted = family_controls.role_error({"sd_audio_encoder": "wav2vec2_large_english_fp16.safetensors"})
    finally:
        for k, v in saved.items():
            setattr(role_loader, k, v)
        audio_encoder.audio_encoder_loader = loader
        if saved_option is None:
            shared.opts.data.pop("sd_audio_encoder", None)
        else:
            shared.opts.data["sd_audio_encoder"] = saved_option
    printed = out.getvalue().splitlines()
    checks["audio encoder role: Automatic loads the file the family names through AudioEncoderLoader and names it in the infotext, none with a notice when the file is not in models/audio_encoders, none for a family that names none, and a file of the setting wins by its file name"] = (
        [x if x is None else os.path.basename(x) for x in automatic] == ["wav2vec2_large_english_fp16.safetensors", None, None]
        and [x.get("audio_encoder", "absent") for x in loaded_parts] == ["audio encoder model", None, "absent"] and loads == ["wav2vec2_large_english_fp16.safetensors"]
        and "Loaded audio encoder wav2vec2_large_english_fp16.safetensors by role" in printed
        and "Notice: HuMo on Wan 2.1 takes the audio encoder whisper_large_v3_fp16, not found in models/audio_encoders: none is loaded" in printed
        and named == ["wav2vec2_large_english_fp16.safetensors", None] and os.path.basename(set_file) == "wav2vec2_large_english_fp16.safetensors" and accepted is None)

    functions = {k: v for k, v in contract.items() if v.get("kind") == "local" and k.split(".")[0] in ("wan", "wan_audio")}
    copies = {k: (v["source"], v["symbol"]) for k, v in contract.items() if k.startswith("wan_audio.") and v.get("kind") != "local" and v["local_delta"] is None}
    checks["contract: wan_camera_image_to_video, wan_s2v, wan_humo and wan_dancer are local functions with the hash of their source and the copies they call, the node bodies of S2V, HuMo, WanDancer and AudioEncoderEncode and their helpers are copies of the pin"] = (
        {k: (v["calls"], sorted(v)) for k, v in functions.items()} == {
            "wan.wan_camera_image_to_video": (["wan.wan_camera_embedding", "wan.wan_camera_image_to_video_node"], ["body_hash", "calls", "kind"]),
            "wan_audio.wan_s2v": (["wan_audio.audio_encoder_encode", "wan_audio.wan_sound_image_to_video"], ["body_hash", "calls", "kind"]),
            "wan_audio.wan_humo": (["wan_audio.audio_encoder_encode", "wan_audio.wan_humo_image_to_video"], ["body_hash", "calls", "kind"]),
            "wan_audio.wan_dancer": (["wan_audio.wan_dancer_encode_audio", "wan_audio.wan_dancer_video"], ["body_hash", "calls", "kind"])}
        and len(copies) == 30 and {k: copies[k] for k in ("wan_audio.audio_encoder_encode", "wan_audio.wan_sound_image_to_video", "wan_audio.wan_humo_image_to_video", "wan_audio.wan_dancer_encode_audio", "wan_audio.wan_dancer_video", "wan_audio.wan_sound_to_video")} == {
            "wan_audio.audio_encoder_encode": ("comfy_extras/nodes_audio_encoder.py", "AudioEncoderEncode.execute"), "wan_audio.wan_sound_image_to_video": ("comfy_extras/nodes_wan.py", "WanSoundImageToVideo.execute"),
            "wan_audio.wan_humo_image_to_video": ("comfy_extras/nodes_wan.py", "WanHuMoImageToVideo.execute"), "wan_audio.wan_dancer_encode_audio": ("comfy_extras/nodes_wandancer.py", "WanDancerEncodeAudio.execute"),
            "wan_audio.wan_dancer_video": ("comfy_extras/nodes_wandancer.py", "WanDancerVideo.execute"), "wan_audio.wan_sound_to_video": ("comfy_extras/nodes_wan.py", "wan_sound_to_video")}
        and sum(v[0] == "comfy_extras/nodes_wandancer.py" for v in copies.values()) == 22)

    spec = importlib.util.spec_from_file_location("test_recipes_check", os.path.join(ROOT, "tools", "recipes_check.py"))
    recipes_check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recipes_check)
    forged_contract = dict(contract, **{"wan_audio.wan_s2v": dict(contract["wan_audio.wan_s2v"], source="comfy_extras/nodes_wan.py"),
                                        "wan_audio.wan_humo": dict(contract["wan_audio.wan_humo"], calls=["wan_audio.wan_s2v", "wan_audio.wan_dancer_video"])})
    with tempfile.TemporaryDirectory() as folder:
        for name in os.listdir(os.path.join(ROOT, "modules_forge", "comfy_recipes")):
            if name.endswith(".py"):
                shutil.copy(os.path.join(ROOT, "modules_forge", "comfy_recipes", name), folder)
        clean = list(recipes_check.verify_local(contract, folder))
        forged = [x for x in recipes_check.verify_local(forged_contract, folder) if x[0] != "ok"]
        copied = os.path.join(folder, "wan_audio.py")
        with open(copied, encoding="utf-8") as f:
            text = f.read()
        with open(copied, "w", encoding="utf-8") as f:
            f.write(text.replace("video_frames=None, audio_inject_scale=1.0):", "video_frames=None, audio_inject_scale=0.5):"))
        changed = [x for x in recipes_check.verify_local(contract, folder) if x[0] != "ok"]
    checks["recipes_check: the local functions pass on a copy of the recipes, one whose source changed fails its hash, one also registered as a copy and a call that is not a copy or not made fail"] = (
        [x[0] for x in clean] == ["ok"] * sum(v.get("kind") == "local" for v in contract.values()) and len(changed) == 1 and changed[0][1].startswith("wan_audio.wan_dancer: the source of wan_dancer is not the one of body_hash (now ")
        and forged == [("red", "wan_audio.wan_humo: calls wan_audio.wan_s2v, which is not a copy in the contract"), ("red", "wan_audio.wan_humo: does not call wan_audio.wan_dancer_video"),
                       ("red", "wan_audio.wan_s2v: is a local function and also registered as a copy (source)")])

    from modules_forge.comfy_recipes import wan_pose
    animate, animate2, scail, scail2 = (families.describe(by_name[x]) for x in ("WAN22_Animate", "WAN_Animate2", "WAN21_SCAIL", "WAN21_SCAIL2"))
    family["WAN22_Animate"], family["WAN_Animate2"], family["WAN21_SCAIL"], family["WAN21_SCAIL2"] = animate, animate2, scail, scail2
    outputs = ("positive", "negative", "latent", "trim_latent", "trim_image", "video_frame_offset")
    checks["Wan Animate, Animate 2 and SCAIL recipes: the reference image, the pose, face and background videos and the character mask of the request by node argument, the outputs of each node"] = (
        family_hints.RECIPES["wan_animate"] == {"function": "wan_pose.wan_animate_to_video", "applies_to": "video_cond", "infotext": "Wan recipe", "outputs": outputs, "inputs": {
            "reference_images": "reference_image", "pose_video": "pose_video", "face_video": "face_video", "background_video": "background_video", "character_mask": "character_mask"}}
        and family_hints.RECIPES["wan_animate2"] == {"function": "wan_pose.wan_animate2_to_video", "applies_to": "video_cond", "infotext": "Wan recipe", "outputs": outputs,
                                                     "inputs": {"reference_images": "reference_image", "pose_video": "pose_video"}}
        and family_hints.RECIPES["wan_scail"] == {"function": "wan_pose.wan_scail_to_video", "applies_to": "video_cond", "infotext": "Wan recipe", "outputs": ("positive", "negative", "latent", "video_frame_offset"),
                                                  "inputs": {"pose_video": "pose_video", "reference_images": "reference_image"}, "choices": {"replacement_mode": (False, True)}}
        and native_pipeline.recipe("wan_animate") is wan_pose.wan_animate_to_video and native_pipeline.recipe("wan_animate2") is wan_pose.wan_animate2_to_video and native_pipeline.recipe("wan_scail") is wan_pose.wan_scail_to_video)
    checks["Wan Animate, Animate 2, SCAIL and SCAIL 2 hints: their recipe on by default, 4k+1 frames at 16 fps, Euler and Simple without steps or CFG, sides of 32 for SCAIL, reference slots, no other family takes the recipes"] = (
        [(x.label, x.recipes, x.defaults) for x in (animate, animate2, scail, scail2)] == [
            ("Wan 2.2 Animate", ("wan_animate",), {"sampler": "euler", "scheduler": "simple", "recipes": {"wan_animate": {}}}),
            ("Wan Animate 2", ("wan_animate2",), {"sampler": "euler", "scheduler": "simple", "recipes": {"wan_animate2": {}}}),
            ("SCAIL on Wan 2.1", ("wan_scail",), {"sampler": "euler", "scheduler": "simple", "recipes": {"wan_scail": {}}}),
            ("SCAIL 2 on Wan 2.1", ("wan_scail",), {"sampler": "euler", "scheduler": "simple", "recipes": {"wan_scail": {}}})]
        and all(x.frames_rule == {"step": 4, "offset": 1, "fps": 16} and not x.smoke_verified and family_ui.takes_references(x) for x in (animate, animate2, scail, scail2))
        and (animate.size_multiple, animate2.size_multiple, scail.size_multiple, scail2.size_multiple) == (16, 16, 32, 32)
        and {name for name, hint in family_hints.HINTS.items() if set(hint.get("recipes", ())) & {"wan_animate", "wan_animate2", "wan_scail"}} == {"WAN22_Animate", "WAN_Animate2", "WAN21_SCAIL", "WAN21_SCAIL2"})
    checks["Wan Animate, Animate 2 and SCAIL: the node bodies and the SCAIL mask helper are in the contract that tools/recipes_check.py compares with the pin, Animate 2 with its class constant as a module constant, the recipes are local functions that call the node bodies"] = (
        {k: (v["calls"], sorted(v)) for k, v in contract.items() if k.startswith("wan_pose.") and v.get("kind") == "local"} == {
            "wan_pose.wan_animate_to_video": (["wan_pose.wan_animate_to_video_node"], ["body_hash", "calls", "kind"]),
            "wan_pose.wan_animate2_to_video": (["wan_pose.wan_animate2_to_video_node"], ["body_hash", "calls", "kind"]),
            "wan_pose.wan_scail_to_video": (["wan_pose.wan_scail_to_video_node"], ["body_hash", "calls", "kind"])}
        and {k: (v["source"], v["symbol"], v["local_delta"] is None) for k, v in contract.items() if k.startswith("wan_pose.") and v.get("kind") != "local"} == {
            "wan_pose.wan_animate_to_video_node": ("comfy_extras/nodes_wan.py", "WanAnimateToVideo.execute", True),
            "wan_pose.wan_animate2_to_video_node": ("comfy_extras/nodes_wan.py", "WanAnimate2ToVideo.execute", False),
            "wan_pose._extract_mask_to_28ch": ("comfy_extras/nodes_scail.py", "_extract_mask_to_28ch", True),
            "wan_pose.wan_scail_to_video_node": ("comfy_extras/nodes_scail.py", "WanSCAILToVideo.execute", True)} and wan_pose.CONTINUE_MOTION_FRAMES == 1)

    nodes = ("wan_animate_to_video_node", "wan_animate2_to_video_node", "wan_scail_to_video_node")
    saved_nodes, glued = {k: getattr(wan_pose, k) for k in nodes}, []
    for key in nodes:
        setattr(wan_pose, key, lambda *args, key=key, **kwargs: glued.append((key, args, kwargs)) or key)
    try:
        bare = [wan_pose.wan_animate_to_video("pos", "neg", "vae", 64, 48, 17, 1), wan_pose.wan_animate2_to_video("pos", "neg", "vae", 64, 48, 17, 1), wan_pose.wan_scail_to_video("pos", "neg", "vae", 64, 48, 17, 1)]
        wan_pose.wan_animate_to_video("pos", "neg", "vae", 64, 48, 17, 1, reference_image="ref", face_video="face", pose_video="pose", background_video="bg", character_mask="mask", continue_motion_max_frames=9, video_frame_offset=3)
        wan_pose.wan_animate2_to_video("pos", "neg", "vae", 64, 48, 17, 1, reference_image="ref", pose_video="pose", video_frame_offset=2, pose_strength=0.75, pose_start_percent=0.1, pose_end_percent=0.6, reference_image_strength=0.9)
        wan_pose.wan_scail_to_video("pos", "neg", "vae", 64, 48, 17, 1, pose_video="pose", reference_image="ref", replacement_mode=True, pose_strength=0.8, pose_start=0.1, pose_end=0.6, previous_frame_count=9, video_frame_offset=4)
    finally:
        for k, v in saved_nodes.items():
            setattr(wan_pose, k, v)
    signature = {k: inspect.signature(getattr(wan_pose, k)).parameters for k in ("wan_animate_to_video", "wan_animate2_to_video", "wan_scail_to_video", "wan_animate2_to_video_node", "wan_scail_to_video_node")}
    checks["Wan pose recipes: each one calls its node body with the inputs and the scalars, the required scalars of the node with its defaults, positive_pose, clip vision and continue_motion left out"] = (
        bare == list(nodes) and glued == [
            ("wan_animate_to_video_node", ("pos", "neg", "vae", 64, 48, 17, 1, 5, 0), {"reference_image": None, "face_video": None, "pose_video": None, "background_video": None, "character_mask": None}),
            ("wan_animate2_to_video_node", ("pos", "neg", "vae", 64, 48, 17, 1, 0), {"reference_image": None, "pose_video": None, "pose_strength": 1.0, "pose_start_percent": 0.0, "pose_end_percent": 1.0, "reference_image_strength": 1.0}),
            ("wan_scail_to_video_node", ("pos", "neg", "vae", 64, 48, 17, 1, 1.0, 0.0, 1.0, 0, 5), {"replacement_mode": False, "reference_image": None, "pose_video": None}),
            ("wan_animate_to_video_node", ("pos", "neg", "vae", 64, 48, 17, 1, 9, 3), {"reference_image": "ref", "face_video": "face", "pose_video": "pose", "background_video": "bg", "character_mask": "mask"}),
            ("wan_animate2_to_video_node", ("pos", "neg", "vae", 64, 48, 17, 1, 2), {"reference_image": "ref", "pose_video": "pose", "pose_strength": 0.75, "pose_start_percent": 0.1, "pose_end_percent": 0.6, "reference_image_strength": 0.9}),
            ("wan_scail_to_video_node", ("pos", "neg", "vae", 64, 48, 17, 1, 0.8, 0.1, 0.6, 4, 9), {"replacement_mode": True, "reference_image": "ref", "pose_video": "pose"})]
        and all(signature["wan_animate2_to_video"][k].default == signature["wan_animate2_to_video_node"][k].default for k in ("pose_strength", "pose_start_percent", "pose_end_percent", "reference_image_strength"))
        and signature["wan_scail_to_video"]["replacement_mode"].default is signature["wan_scail_to_video_node"]["replacement_mode"].default is False)

    def png_file(image):
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()

    def luma(images):
        return (images.double() @ torch.tensor([0.299, 0.587, 0.114], dtype=torch.float64)).float()

    rgba = numpy.random.RandomState(12).randint(0, 256, (48, 64, 4), dtype=numpy.uint8)
    alpha_png, gray_png = png_file(Image.fromarray(rgba, "RGBA")), png_file(Image.fromarray(numpy.repeat(rgba[..., :1], 3, -1), "RGB"))
    with_alpha = media.read_video(io.BytesIO(alpha_png), with_alpha=True)
    unmasked = 1.0 - torch.from_numpy(rgba[..., 3]).float() / 255.0
    checks["character mask: 1 minus the alpha channel of an image as the MASK of LoadImage, the luminance of an image without alpha and of every frame of a video, Pillow images alike"] = (
        torch.equal(native_pipeline.mask_frames(alpha_png), unmasked[None]) and torch.equal(with_alpha[2][..., 0], torch.from_numpy(rgba[..., 3]).float()[None] / 255.0)
        and torch.equal(with_alpha[0], native_pipeline.picture(alpha_png)) and media.read_video(io.BytesIO(png_bytes), with_alpha=True)[2] is None and len(media.read_video(io.BytesIO(alpha_png))) == 2
        and torch.equal(native_pipeline.mask_frames(png_bytes), luma(native_pipeline.picture(png_bytes)))
        and torch.equal(native_pipeline.mask_frames(gray_png), native_pipeline.picture(gray_png)[..., 0])
        and torch.equal(native_pipeline.mask_frames(control_bytes), luma(control_read)) and list(native_pipeline.mask_frames(control_bytes).shape) == [20, 48, 64]
        and torch.equal(native_pipeline.mask_frames(Image.fromarray(rgba, "RGBA")), unmasked[None]) and torch.equal(native_pipeline.mask_frames(start), luma(native_pipeline.picture(start)))
        and torch.equal(native_pipeline.cond_input("character_mask", alpha_png), unmasked[None]))
    square = numpy.zeros((48, 64), dtype=numpy.uint8)
    square[12:36, 16:48] = 255
    opaque = Image.new("L", (64, 48), 255)
    palette = Image.fromarray(square, "L").convert("P")
    buffer = io.BytesIO()
    palette.save(buffer, format="PNG", transparency=0)
    trns_png = buffer.getvalue()
    flat = {name: png_file(image) for name, image in (("palette", palette), ("gray alpha", Image.merge("LA", [Image.fromarray(square, "L"), opaque])),
                                                      ("rgba", Image.merge("RGBA", [Image.fromarray(square, "L")] * 3 + [opaque])))}
    trns_alpha = media.read_video(io.BytesIO(trns_png), with_alpha=True)[2]
    checks["character mask: an alpha with one value holds no mask, so an opaque palette, gray with alpha or RGBA PNG gives its luminance, a palette PNG with transparency 1 minus its alpha"] = (
        all(torch.equal(native_pipeline.mask_frames(data), luma(native_pipeline.picture(data))) and native_pipeline.mask_frames(data).amax() > 0.99 for data in flat.values())
        and torch.equal(native_pipeline.mask_frames(Image.merge("RGBA", [Image.fromarray(square, "L")] * 3 + [opaque])), luma(native_pipeline.picture(flat["rgba"])))
        and media.read_video(io.BytesIO(flat["palette"]), with_alpha=True)[2] is not None
        and trns_alpha.amin() < trns_alpha.amax() and torch.equal(native_pipeline.mask_frames(trns_png), 1.0 - trns_alpha[..., -1]))

    pose_calls = []

    def spying(key, change=None):
        def run(*args, **kwargs):
            pose_calls.append((key, args, kwargs))
            out = saved_nodes[key](*args, **kwargs)
            return out if change is None else change(out)
        return run

    def pose_generate(name, spies=None, **fields):
        pose_calls.clear()
        for key in nodes:
            setattr(wan_pose, key, (spies or {}).get(key, spying(key)))
        try:
            return wan_generate(name=name, **fields)
        finally:
            for k, v in saved_nodes.items():
                setattr(wan_pose, k, v)

    picture_start = native_pipeline.picture(start)
    p, result, sampled, lines = pose_generate("WAN22_Animate", reference_images=[start], pose_video=control_bytes, face_video=control_bytes)
    call_args = pose_calls[0][2] if pose_calls else {}
    positive, negative, latent, mask = sampled[0] if sampled else (None, None, None, None)
    direct = wan_pose.wan_animate_to_video([[torch.zeros([1, 2, 4]), {}]], [[torch.zeros([1, 2, 4]), {}]], WanVAE(), 64, 48, 17, 1, reference_image=picture_start, pose_video=control_read, face_video=control_read)
    checks["Wan Animate: the reference image, the pose and the face videos read like LoadImage and LoadVideo reach WanAnimateToVideo with length = the frames of the request, its values on both conds, the face of the negative at -1"] = (
        not isinstance(result, Exception) and pose_calls[0][0] == "wan_animate_to_video_node" and pose_calls[0][1][3:] == (64, 48, 17, 1, 5, 0)
        and torch.equal(call_args["reference_image"], picture_start) and torch.equal(call_args["pose_video"], control_read) and torch.equal(call_args["face_video"], control_read)
        and call_args["background_video"] is None and call_args["character_mask"] is None
        and sorted(positive[0][1]) == sorted(negative[0][1]) == ["concat_latent_image", "concat_mask", "face_video_pixels", "pose_video_latent"]
        and all(torch.equal(x[0][1][k], d[0][1][k]) for x, d in ((positive, direct[0]), (negative, direct[1])) for k in ("concat_latent_image", "concat_mask", "face_video_pixels", "pose_video_latent"))
        and bool((negative[0][1]["face_video_pixels"] == -1).all()) and list(positive[0][1]["face_video_pixels"].shape) == [1, 3, 17, 512, 512] and lines == [])
    checks["Wan Animate: the latent of the node with the reference frame is sampled without a mask, trim_latent cuts that frame before the decode, the video has the frames of the request"] = (
        latent is p.video_latent and list(latent.shape) == [1, 16, 6, 6, 8] and mask is None and p.trim_latent == direct[3] == 1
        and p.sd_model.forge_objects.vae.calls[-1] == ("decode", [1, 16, 5, 6, 8]) and list(p.native_frames[0].shape) == [17, 48, 64, 3]
        and p.extra_generation_params.get("Wan recipe") == "wan_animate" and "Wan recipe arguments" not in p.extra_generation_params)

    p, result, sampled, lines = pose_generate("WAN22_Animate", reference_images=[start, start], pose_video=control_bytes, background_video=control_bytes, character_mask=alpha_png, first_frame=start)
    call_args = pose_calls[0][2] if pose_calls else {}
    direct = wan_pose.wan_animate_to_video([[torch.zeros([1, 2, 4]), {}]], [[torch.zeros([1, 2, 4]), {}]], WanVAE(), 64, 48, 17, 1, reference_image=picture_start, pose_video=control_read,
                                           background_video=control_read, character_mask=unmasked[None])
    checks["Wan Animate: the background video and the character mask reach the node, the mask as a MASK, without a face video no face values, one reference image taken and the first frame left out with a notice"] = (
        not isinstance(result, Exception) and torch.equal(call_args["background_video"], control_read) and torch.equal(call_args["character_mask"], unmasked[None]) and call_args["face_video"] is None
        and sorted(sampled[0][0][0][1]) == ["concat_latent_image", "concat_mask", "pose_video_latent"]
        and all(torch.equal(sampled[0][0][0][1][k], direct[0][0][1][k]) for k in ("concat_latent_image", "concat_mask"))
        and lines == ["Notice: Wan 2.2 Animate takes the first and last frames only in a video from its video recipe: they are left out",
                      "Notice: Wan 2.2 Animate takes one of the reference images with its wan_animate recipe: 1 left out"])

    windowed = {"pose_strength": 0.75, "pose_start_percent": 0.1, "pose_end_percent": 0.6, "reference_image_strength": 0.9}
    p, result, sampled, lines = pose_generate("WAN_Animate2", reference_images=[start], pose_video=control_bytes, frames=15, recipes={"wan_animate2": windowed})
    positive, negative, latent, mask = sampled[0] if sampled else (None, None, None, None)
    window_call = pose_calls[0] if pose_calls else (None, (), {})
    plain = pose_generate("WAN_Animate2", reference_images=[start], pose_video=control_bytes)
    ranges = [(x[1]["start_percent"], x[1]["end_percent"]) for x in positive or []]
    checks["Wan Animate 2: the pose window splits each cond in three sampling ranges that sample_native gets, the pose values only in the window, the positive prompt as the pose prompt, the scalars by recipes"] = (
        not isinstance(result, Exception) and window_call[1][3:] == (64, 48, 17, 1, 0) and {k: window_call[2].get(k) for k in windowed} == windowed
        and torch.equal(window_call[2]["reference_image"], picture_start) and torch.equal(window_call[2]["pose_video"], control_read)
        and len(positive) == len(negative) == 3 and ranges == [(0.1, 0.6), (0.0, 0.1), (0.6, 1.0)]
        and sorted(positive[0][1]) == ["concat_latent_image", "concat_mask", "cross_attn_pose", "end_percent", "pose_strength", "pose_video_latent", "reference_strength", "start_percent"]
        and all("pose_video_latent" not in x[1] and x[1]["reference_strength"] == 0.9 for x in positive[1:] + negative[1:]) and positive[0][1]["pose_strength"] == 0.75
        and torch.equal(positive[0][1]["cross_attn_pose"], positive[0][0]) and torch.equal(negative[0][1]["cross_attn_pose"], positive[0][0]) and not torch.equal(negative[0][0], positive[0][0])
        and lines == ["Notice: Wan Animate 2 makes 4k+1 frames: 15 frames run as 17"])
    checks["Wan Animate 2: the reference frame is cut before the decode, the infotext writes the recipe and the scalars that differ from the node defaults, without a window one cond each"] = (
        p.trim_latent == 1 and list(latent.shape) == [1, 16, 6, 6, 8] and p.sd_model.forge_objects.vae.calls[-1] == ("decode", [1, 16, 5, 6, 8]) and list(p.native_frames[0].shape) == [17, 48, 64, 3]
        and p.extra_generation_params.get("Wan recipe") == "wan_animate2" and json.loads(p.extra_generation_params.get("Wan recipe arguments", "{}")) == windowed
        and not isinstance(plain[1], Exception) and len(plain[2][0][0]) == len(plain[2][0][1]) == 1 and "start_percent" not in plain[2][0][0][0][1]
        and sorted(plain[2][0][0][0][1]) == ["concat_latent_image", "concat_mask", "cross_attn_pose", "pose_video_latent"] and "Wan recipe arguments" not in plain[0].extra_generation_params)
    anded = pose_generate("WAN_Animate2", prompts=("a cat AND a dog",), reference_images=[start], pose_video=control_bytes)
    anded_window = pose_generate("WAN_Animate2", prompts=("a cat AND a dog",), reference_images=[start], pose_video=control_bytes, recipes={"wan_animate2": windowed})
    checks["Wan Animate 2: a prompt with AND keeps one cond per part, with a pose window it stops with an error, since the split conds have no part to go to"] = (
        not isinstance(anded[1], Exception) and len(anded[2][0][0]) == 2 and all("cross_attn_pose" in x[1] for x in anded[2][0][0])
        and isinstance(anded_window[1], ValueError) and str(anded_window[1]) == "recipe wan_animate2: returns 6 conds for 2" and anded_window[2] == [])

    noise = torch.full([1, 1, 5, 8, 8], 0.5)

    def with_noise(out):
        out[2]["noise_mask"] = noise
        return out

    scalars = {"pose_strength": 0.8, "pose_start": 0.1, "pose_end": 0.6, "replacement_mode": True}
    p, result, sampled, lines = pose_generate("WAN21_SCAIL", spies={"wan_scail_to_video_node": spying("wan_scail_to_video_node", with_noise)}, reference_images=[start], pose_video=control_bytes, recipes={"wan_scail": scalars})
    positive, negative, latent, mask = sampled[0] if sampled else (None, None, None, None)
    direct = wan_pose.wan_scail_to_video([[torch.zeros([1, 2, 4]), {}]], [[torch.zeros([1, 2, 4]), {}]], WanVAE(), 64, 64, 17, 1, pose_video=control_read, reference_image=picture_start, **scalars)
    checks["SCAIL: sides of 32, the reference and the pose video reach WanSCAILToVideo, the pose window splits each cond in three ranges with the pose latent in the middle one, replacement_mode by recipes"] = (
        not isinstance(result, Exception) and pose_calls[0][1][3:] == (64, 64, 17, 1, 0.8, 0.1, 0.6, 0, 5) and pose_calls[0][2]["replacement_mode"] is True
        and torch.equal(pose_calls[0][2]["reference_image"], picture_start) and torch.equal(pose_calls[0][2]["pose_video"], control_read)
        and [(x[1]["start_percent"], x[1]["end_percent"]) for x in positive] == [(x[1]["start_percent"], x[1]["end_percent"]) for x in direct[0]] == [(0.0, 0.1 - 1e-5), (0.1, 0.6), (0.6 + 1e-5, 1.0)]
        and ["pose_video_latent" in x[1] for x in positive + negative] == [False, True, False] * 2 and torch.equal(positive[1][1]["pose_video_latent"], direct[0][1][1]["pose_video_latent"])
        and all(x[1]["ref_mask_flag"] is False and torch.equal(x[1]["reference_latents"][0], direct[0][0][1]["reference_latents"][0]) for x in positive + negative)
        and lines == ["Notice: SCAIL on Wan 2.1 uses sides that are multiples of 32: 64x48 runs as 64x64"])
    checks["SCAIL: the noise_mask of the node latent is the denoise mask of the sampling, nothing is cut before the decode, the infotext writes the scalars and pasting gives them back"] = (
        mask is noise and latent is p.video_latent and list(latent.shape) == [1, 16, 5, 8, 8] and p.trim_latent == 0 and p.sd_model.forge_objects.vae.calls[-1] == ("decode", [1, 16, 5, 8, 8])
        and p.extra_generation_params.get("Wan recipe") == "wan_scail" and json.loads(p.extra_generation_params.get("Wan recipe arguments", "{}")) == scalars
        and native_pipeline.pasted_recipes({"Wan recipe": "wan_scail", "Wan recipe arguments": p.extra_generation_params.get("Wan recipe arguments")}) == {"wan_scail": scalars})
    p, result, sampled, lines = pose_generate("WAN21_SCAIL2", reference_images=[start], pose_video=control_bytes, width=64, height=64)
    try:
        native_pipeline.chosen(types.SimpleNamespace(recipes={"wan_scail": {"replacement_mode": "yes"}}), scail2)
        bad_mode = None
    except ValueError as e:
        bad_mode = str(e)
    checks["SCAIL 2: the same recipe by default, ref_mask_flag true and the pose on the whole schedule without a window, no noise mask, replacement_mode checked against the node choices"] = (
        not isinstance(result, Exception) and len(sampled[0][0]) == 1 and sampled[0][0][0][1]["ref_mask_flag"] is True and (sampled[0][0][0][1]["start_percent"], sampled[0][0][0][1]["end_percent"]) == (0.0, 1.0)
        and "pose_video_latent" in sampled[0][0][0][1] and sampled[0][3] is None and p.extra_generation_params.get("Wan recipe") == "wan_scail" and "Wan recipe arguments" not in p.extra_generation_params
        and lines == [] and bad_mode == "recipe wan_scail: replacement_mode takes one of False, True, not 'yes'")

    from modules.api import api as webui_api
    from modules_forge import media
    from modules_forge.comfy_recipes import audio as audio_recipes

    declaring = {name for name, hint in family_hints.HINTS.items() if "negative_cond" in hint or any(family_hints.RECIPES.get(x, {}).get("applies_to") == "audio_latent" for x in hint.get("recipes", ()))}
    checks["only audio families declare an audio_latent recipe or a zero negative"] = bool(declaring) and all(families.describe(by_name[name]).kind == "audio" for name in declaring)
    checks["LCM passes the sampler check of a native family"] = native_pipeline.check(family["Anima"], "LCM", "Simple") is None
    received = []

    def toy_audio_latent(seconds, batch_size):
        received.append((seconds, batch_size))
        return {"samples": torch.zeros([batch_size, 64, 2048]), "type": "audio", "downscale_ratio_temporal": 2048}

    def toy_ace_latent(seconds, batch_size):
        received.append((seconds, batch_size))
        return {"samples": torch.zeros([batch_size, 8, 16, round(seconds * 10)]), "type": "audio"}

    class WaveVAE:
        audio_sample_rate = 44100

        def __init__(self):
            self.calls = []

        def decode(self, latent):
            self.calls.append(list(latent.shape))
            ramp = torch.linspace(-0.1, 0.1, latent.shape[-1] * 4)
            return torch.stack([ramp, ramp.flip(0)], -1).expand(latent.shape[0], -1, 2).clone()

    class AudioClip:
        def __init__(self):
            self.seen = []

        def tokenize(self, text):
            self.seen.append(text)
            return text

        def encode_from_tokens_scheduled(self, text):
            return [[torch.full([1, 2, 4], float(len(text))), {"pooled_output": torch.ones([1, 3])}]]

    def audio_p(fam, unet_name, prompts=("a calm piano",), negatives=None, **fields):
        objects = types.SimpleNamespace(unet=cpu_unet(unet_name), clip=AudioClip(), vae=WaveVAE())
        p = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=fam, forge_objects=objects), prompts=list(prompts), negative_prompts=list(negatives or [""] * len(prompts)),
                                  seeds=[12345 + i for i in range(len(prompts))], steps=2, cfg_scale=4.0, sampler_name="Euler", scheduler="Simple", batch_size=len(prompts),
                                  width=512, height=512, scripts=None, extra_generation_params={}, recipes=None, shift=None, frames=None, is_api=True, duration=None, lyrics="")
        for key, value in fields.items():
            setattr(p, key, value)
        return p

    def audio_generate(p):
        sampled = []
        original_native = sampling_host.sample_native

        def spy_native(unet, positive, negative, latent, **kwargs):
            sampled.append((positive, negative, list(latent.shape), kwargs.get("downscale_ratio_temporal")))
            return original_native(unet, positive, negative, latent, **kwargs)

        received.clear()
        sampling_host.sample_native = spy_native
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                result = native_pipeline.generate(p)
        except (ValueError, NotImplementedError) as e:
            result = e
        finally:
            sampling_host.sample_native = original_native
        return result, sampled, [x for x in out.getvalue().splitlines() if x.startswith("Notice")]

    def gallery(result):
        return [(255. * numpy.moveaxis(x.cpu().numpy(), 0, 2)).astype(numpy.uint8) for x in result]

    sa3 = dataclasses.replace(families.describe(by_name["StableAudio3"]), text_route="weighted")
    toy_audio = dataclasses.replace(sa3, recipes=("toy_audio_latent",), defaults={"recipes": {"toy_audio_latent": {}}})
    toy_ace = dataclasses.replace(families.describe(by_name["ACEStep"]), text_route="weighted", recipes=("toy_ace_latent",), defaults={"recipes": {"toy_ace_latent": {}}, "duration": 3.2})
    audio_recipes.toy_audio_latent, audio_recipes.toy_ace_latent = toy_audio_latent, toy_ace_latent
    family_hints.RECIPES["toy_audio_latent"] = {"function": "audio.toy_audio_latent", "applies_to": "audio_latent"}
    family_hints.RECIPES["toy_ace_latent"] = {"function": "audio.toy_ace_latent", "applies_to": "audio_latent"}
    stop = "native pipeline not implemented yet for audio models (Stable Audio 3, StableAudio3)"
    try:
        lyrics = "la la\nla, la: la"
        p = audio_p(toy_audio, "StableAudio3", duration=12.5, lyrics=lyrics)
        result, sampled, lines = audio_generate(p)
        vae = p.sd_model.forge_objects.vae
        ramp = torch.linspace(-0.1, 0.1, 4096)
        made = native_pipeline.media(p, 0, "text")
        sent = webui_api.api_media(types.SimpleNamespace(media=made))
        heard = media.read_audio(io.BytesIO(base64.b64decode(sent["audios"][0].data)))[0] if sent["audios"] else None
        checks["audio toy generate, 1D latent: the duration of the request reaches the latent recipe, the sampling gets [1, 64, 2048] and its downscale_ratio_temporal, the VAE decodes [1, 256, 1024]"] = (
            not isinstance(result, Exception) and received == [(12.5, 1)] and [x[2:] for x in sampled] == [([1, 64, 2048], 2048)] and vae.calls == [[1, 256, 1024]] and lines == [])
        checks["audio toy generate: p.native_audio holds float32 [C, T] per sample as VAEDecodeAudio gives it, with the sample rate of the VAE"] = (
            len(p.native_audio) == 1 and p.native_audio[0].dtype == torch.float32 and torch.equal(p.native_audio[0], torch.stack([ramp, ramp.flip(0)])) and p.native_sample_rate == 44100)
        checks["audio toy generate: the gallery gets the waveform image of each sample byte for byte, and the size of the request becomes its 1024x256"] = (
            not isinstance(result, Exception) and len(result) == 1 and list(result[0].shape) == [3, 256, 1024]
            and numpy.array_equal(gallery(result)[0], numpy.asarray(media.waveform_image(p.native_audio[0]))) and (p.width, p.height) == media.WAVEFORM_SIZE)
        checks["audio toy generate: one MediaResult audio per sample, sent by the API in audios as flac with its sample rate, no videos"] = (
            len(made) == 1 and made[0].kind == "audio" and made[0].audio is p.native_audio[0] and made[0].sample_rate == 44100 and made[0].frames is None
            and sent["videos"] == [] and len(sent["audios"]) == 1 and sent["audios"][0].mime == "audio/flac" and sent["audios"][0].sample_rate == 44100
            and sent["audios"][0].fps is None and heard is not None and float((heard - p.native_audio[0]).abs().max()) <= 2 ** -15)
        info = native_pipeline.infotext(p)
        merged = {"Size": "512x512", **info}
        line = ", ".join(f"{k}: {infotext_utils.quote(v)}" for k, v in merged.items() if v is not None)
        parsed = infotext_utils.parse_generation_parameters(f"a calm piano\n{line}")
        checks["audio infotext: Duration as requested, Audio duration with two decimals, Sample rate and Lyrics, no Size, Frames or FPS, lyrics quoted on one line paste back"] = (
            info["Size"] is None and merged["Size"] is None and not {"Frames", "FPS"} & set(info) and info["Duration"] == 12.5 and info["Audio duration"] == "0.09 s" and info["Sample rate"] == 44100
            and parsed.get("Lyrics") == lyrics and parsed.get("Duration") == "12.5" and parsed.get("Audio duration") == "0.09 s" and "Size-1" not in parsed and "\n" not in line)

        p = audio_p(toy_ace, "ACEStep")
        result, sampled, lines = audio_generate(p)
        checks["audio toy generate, 4D latent: without a duration in the request the family default reaches the recipe, the latent [1, 8, 16, T] goes through without fit nor a ratio"] = (
            not isinstance(result, Exception) and received == [(3.2, 1)] and [x[2:] for x in sampled] == [([1, 8, 16, 32], None)] and p.sd_model.forge_objects.vae.calls == [[1, 8, 16, 32]]
            and list(p.native_audio[0].shape) == [2, 128] and list(result[0].shape) == [3, 256, 1024] and lines == [])
        result, sampled, lines = audio_generate(audio_p(toy_audio, "StableAudio3"))
        checks["audio toy generate: without a duration in the request or the family defaults the recipe stops with a legible error before sampling"] = (
            isinstance(result, ValueError) and str(result) == "recipe toy_audio_latent: missing a required argument: 'seconds'" and sampled == [])

        calls_fix, original_fix = [], comfy.sample.fix_empty_latent_channels

        def spy_fix(model, latent_image, *args, **kwargs):
            calls_fix.append((list(latent_image.shape), args, kwargs))
            return original_fix(model, latent_image, *args, **kwargs)

        comfy.sample.fix_empty_latent_channels = spy_fix
        try:
            p = audio_p(toy_audio, "StableAudio3", prompts=("a calm piano", "a loud drum"), duration=1.0)
            result, sampled, lines = audio_generate(p)
            grouped = list(calls_fix)
            unet = cpu_unet("StableAudio3")
            conds = [[torch.zeros([1, 2, 4]), {}]]
            calls_fix.clear()
            with_ratio = sampling_host.sample_native(unet, conds, conds, torch.zeros([1, 64, 2048]), seed=1, sampler="euler", steps=1, scheduler="simple", cfg=1.0, downscale_ratio_temporal=2048)
            without = sampling_host.sample_native(unet, conds, conds, torch.zeros([1, 64, 2048]), seed=1, sampler="euler", steps=1, scheduler="simple", cfg=1.0)
            sub, noise = native_pipeline.sub_batch(types.SimpleNamespace(seeds=[7]), unet, torch.zeros([2, 64, 2048]), [1], 2048)
            plain, _ = native_pipeline.sub_batch(types.SimpleNamespace(seeds=[7]), unet, torch.zeros([2, 64, 2048]), [1])
            direct = list(calls_fix)
        finally:
            comfy.sample.fix_empty_latent_channels = original_fix
        checks["downscale_ratio_temporal reaches fix_empty_latent_channels in sample_native and sub_batch as common_ksampler passes it, and without it the call is as before"] = (
            list(with_ratio.shape) == [1, 256, 1024] and list(without.shape) == [1, 256, 2048] and list(sub.shape) == list(noise.shape) == [1, 256, 1024] and list(plain.shape) == [1, 256, 2048]
            and [x[1:] for x in direct] == [((), {"downscale_ratio_temporal": 2048}), ((), {}), ((), {"downscale_ratio_temporal": 2048}), ((), {})])
        checks["two prompts in a batch: the ratio applies once per sub-batch, in sub_batch, and the decode gets [2, 256, 1024]"] = (
            not isinstance(result, Exception) and [x[2:] for x in sampled] == [([1, 256, 1024], None), ([1, 256, 1024], None)] and p.sd_model.forge_objects.vae.calls == [[2, 256, 1024]]
            and [x[2] for x in grouped] == [{"downscale_ratio_temporal": 2048}, {}, {"downscale_ratio_temporal": 2048}, {}] and len(p.native_audio) == 2)

        result, sampled, lines = audio_generate(audio_p(dataclasses.replace(sa3, recipes=(), defaults=None), "StableAudio3"))
        p = audio_p(toy_audio, "StableAudio3", duration=1.0)
        try:
            native_pipeline.init_latent(p, None)
            refused = None
        except NotImplementedError as e:
            refused = str(e)
        img2img, _, _ = audio_generate(audio_p(toy_audio, "StableAudio3", duration=1.0, init_latent=torch.zeros([1, 64, 2048])))
        checks["an audio family without an audio_latent recipe stops as before, before the text encoder runs"] = isinstance(result, NotImplementedError) and str(result) == stop and sampled == []
        checks["img2img and inpaint of an audio family stop with the message of before, also when the family has an audio_latent recipe"] = refused == stop and isinstance(img2img, NotImplementedError) and str(img2img) == stop

        zero_family = dataclasses.replace(toy_audio, negative_cond="zero")
        p = audio_p(zero_family, "StableAudio3", negatives=["noisy, [distorted:clean:1]"], duration=1.0)
        result, sampled, lines = audio_generate(p)
        positive, negative = sampled[0][:2] if sampled else (None, None)
        expected = audio_recipes.zero_out(positive) if positive else None
        checks["zero negative: the negative is ConditioningZeroOut of the positive, the negative prompt is not encoded, a notice and No effect on this family name it"] = (
            not isinstance(result, Exception) and p.sd_model.forge_objects.clip.seen == ["a calm piano"] and len(negative) == len(positive) == 1
            and torch.equal(negative[0][0], torch.zeros_like(positive[0][0])) and torch.equal(negative[0][1]["pooled_output"], torch.zeros([1, 3]))
            and torch.equal(positive[0][1]["pooled_output"], torch.ones([1, 3])) and torch.equal(negative[0][0], expected[0][0])
            and lines == ["Notice: Stable Audio 3 takes the zeroed prompt as its negative: the negative prompt is ignored"]
            and p.extra_generation_params.get("No effect on this family") == "Negative prompt")
        p = audio_p(zero_family, "StableAudio3", duration=1.0)
        result, sampled, lines = audio_generate(p)
        checks["zero negative: an empty negative prompt gives no notice and no infotext line"] = not isinstance(result, Exception) and lines == [] and "No effect on this family" not in p.extra_generation_params

        edited, sampled_edit, _ = audio_generate(audio_p(toy_audio, "StableAudio3", prompts=("a [calm:loud:1] piano",), duration=1.0))
        anded, sampled_and, _ = audio_generate(audio_p(toy_audio, "StableAudio3", prompts=("piano AND violin",), duration=1.0))
        broken, _, break_lines = audio_generate(audio_p(toy_audio, "StableAudio3", prompts=("piano BREAK violin",), duration=1.0))
        checks["audio prompts: prompt editing and AND stop with a legible error before the text encoder, BREAK stays in the text with its notice"] = (
            isinstance(edited, ValueError) and str(edited) == "Stable Audio 3 takes no prompt editing: the prompt or the negative prompt changes during sampling" and sampled_edit == []
            and isinstance(anded, ValueError) and str(anded) == "Stable Audio 3 takes no AND: the prompt splits into 2 parts, write and in lower case to keep the word" and sampled_and == []
            and not isinstance(broken, Exception) and break_lines == ["Notice: Stable Audio 3 takes BREAK as text: it only splits prompts for CLIP"])
        p = audio_p(toy_audio, "StableAudio3", duration=1.0, enable_hr=True)
        result, sampled, lines = audio_generate(p)
        checks["hires fix on an audio family is skipped with a notice and named in No effect on this family"] = (
            not isinstance(result, Exception) and len(sampled) == 1 and lines == ["Notice: Stable Audio 3 makes audio: hires fix does not apply"]
            and p.extra_generation_params.get("No effect on this family") == "Hires fix")

        zero_seconds, sampled_zero, _ = audio_generate(audio_p(toy_audio, "StableAudio3", duration=0))
        switched_off, sampled_off, _ = audio_generate(audio_p(toy_audio, "StableAudio3", duration=1.0, recipes={"toy_audio_latent": False}))
        checks["audio latent: a duration of 0 seconds, as a pasted infotext can bring it, and an audio_latent recipe turned off stop with a legible error before sampling"] = (
            isinstance(zero_seconds, ValueError) and str(zero_seconds) == "Stable Audio 3: duration takes a number of seconds above 0, not 0" and sampled_zero == []
            and isinstance(switched_off, ValueError) and str(switched_off) == "recipe toy_audio_latent: builds the latent of Stable Audio 3, it cannot be turned off" and sampled_off == [])

        decoded = []

        def toy_audio_decode(audio_vae, samples):
            decoded.append(list(samples["samples"].shape))
            return {"waveform": torch.full([samples["samples"].shape[0], 1, 64], 0.25), "sample_rate": 22050}

        audio_recipes.toy_audio_decode = toy_audio_decode
        family_hints.RECIPES["toy_audio_decode"] = {"function": "audio.toy_audio_decode", "applies_to": "audio"}
        try:
            p = audio_p(dataclasses.replace(toy_audio, audio_decode="toy_audio_decode"), "StableAudio3", duration=1.0)
            result, sampled, lines = audio_generate(p)
            missing, _, _ = audio_generate(audio_p(dataclasses.replace(toy_audio, audio_decode="missing_decode"), "StableAudio3", duration=1.0))
        finally:
            del family_hints.RECIPES["toy_audio_decode"], audio_recipes.toy_audio_decode
        checks["audio toy generate: the audio_decode recipe of the family decodes in place of VAEDecodeAudio, as in decode_audio, and a missing one stops"] = (
            not isinstance(result, Exception) and decoded == [[1, 256, 1024]] and p.sd_model.forge_objects.vae.calls == [] and p.native_sample_rate == 22050
            and torch.equal(p.native_audio[0], torch.full([1, 64], 0.25)) and isinstance(missing, ValueError)
            and str(missing) == "Stable Audio 3 decodes its audio with its missing_decode recipe, not available yet")

        saved_folder, writes = getattr(shared.cmd_opts, "dump_native_audio", "missing"), []
        original_save = comfy.utils.save_torch_file
        comfy.utils.save_torch_file = lambda *args, **kwargs: writes.append(args) or original_save(*args, **kwargs)
        try:
            audio_generate(audio_p(toy_audio, "StableAudio3", duration=1.0))
            unwritten = list(writes)
            with tempfile.TemporaryDirectory() as folder:
                shared.cmd_opts.dump_native_audio = os.path.join(folder, "dump")
                p = audio_p(toy_audio, "StableAudio3", prompts=("a", "a"), duration=1.0, iteration=1)
                audio_generate(p)
                names = sorted(os.listdir(shared.cmd_opts.dump_native_audio))
                dumped = [safetensors.torch.load_file(os.path.join(shared.cmd_opts.dump_native_audio, name)) for name in names]
        finally:
            comfy.utils.save_torch_file = original_save
            shared.cmd_opts.dump_native_audio = saved_folder
        checks["--dump-native-audio: a hidden option, off by default, that writes nothing without it"] = saved_folder is None and unwritten == []
        checks["--dump-native-audio: one safetensors per sample named by its place in the request and its seed, waveform [C, T] float32 and sample_rate as an int tensor"] = (
            names == ["native_audio-00002-12345.safetensors", "native_audio-00003-12346.safetensors"] and all(sorted(x) == ["sample_rate", "waveform"] for x in dumped)
            and all(x["waveform"].dtype == torch.float32 and torch.equal(x["waveform"], w) for x, w in zip(dumped, p.native_audio))
            and all(x["sample_rate"].dtype == torch.int64 and x["sample_rate"].tolist() == [44100] for x in dumped))
    finally:
        del family_hints.RECIPES["toy_audio_latent"], family_hints.RECIPES["toy_ace_latent"]
        del audio_recipes.toy_audio_latent, audio_recipes.toy_ace_latent

    sa, sa3_real = (dataclasses.replace(families.describe(by_name[x]), text_route="weighted") for x in ("StableAudio", "StableAudio3"))
    preferred = [family_controls.preferred_sampler(x, family_controls.sampler_choices(x)) for x in (sa, sa3_real)]
    checks["Stable Audio Open and 3: the sampler and scheduler of their defaults are offered and pass the native check, DPM++ 3M SDE as ComfyUI's dpmpp_3m_sde and LCM as lcm"] = (
        preferred == [("DPM++ 3M SDE", "Exponential"), ("LCM", "Simple")] and all(native_pipeline.check(x, *pair) is None for x, pair in zip((sa, sa3_real), preferred))
        and [(native_pipeline.sampler_name(a), native_pipeline.scheduler_name(b)) for a, b in preferred] == [("dpmpp_3m_sde", "exponential"), ("lcm", "simple")])

    made_latents, fixed, original_latent, original_fix = [], [], audio_recipes.empty_latent_audio, comfy.sample.fix_empty_latent_channels

    def spy_latent(seconds, batch_size):
        made_latents.append((seconds, batch_size))
        return original_latent(seconds, batch_size)

    def spy_fix(model, latent_image, *args, **kwargs):
        out = original_fix(model, latent_image, *args, **kwargs)
        fixed.append((list(latent_image.shape), kwargs.get("downscale_ratio_temporal"), out))
        return out

    def sa_generate(p):
        made_latents.clear()
        fixed.clear()
        return audio_generate(p)

    audio_recipes.empty_latent_audio, comfy.sample.fix_empty_latent_channels = spy_latent, spy_fix
    try:
        p = audio_p(sa3_real, "StableAudio3", prompts=("a calm piano", "a calm piano"), negatives=["noisy", "noisy"], duration=10.0, steps=8, cfg_scale=1.0, sampler_name="LCM", scheduler="Simple")
        result, sampled, lines = sa_generate(p)
        node = original_latent(10.0, 2)
        expected = original_fix(cpu_unet("StableAudio3"), node["samples"], node.get("downscale_ratio_spacial"), node.get("downscale_ratio_temporal"))
        fmt = by_name["StableAudio3"].latent_format
        made = [x for i in range(2) for x in native_pipeline.media(p, i, "text")]
        sent = webui_api.api_media(types.SimpleNamespace(media=made))
        checks["Stable Audio 3 with its hints: duration 10 and the batch size reach sa_latent, EmptyLatentAudio gives [2, 64, 216] with its ratio 2048 and fix_empty_latent_channels gives the sampler [2, 256, 108], as ComfyUI's KSampler does with that node"] = (
            not isinstance(result, Exception) and made_latents == [(10.0, 2)] and [x[2:] for x in sampled] == [([2, 64, 216], 2048)]
            and len(fixed) == 1 and fixed[0][:2] == ([2, 64, 216], 2048) and torch.equal(fixed[0][2], expected)
            and list(expected.shape) == [2, fmt.latent_channels, max(1, round(216 * 2048 / fmt.temporal_downscale_ratio))] == [2, 256, 108])
        checks["Stable Audio 3 with its hints: the main VAE decodes [2, 256, 108], two audios at the sample rate of the VAE, sent by the API as flac in audios"] = (
            p.sd_model.forge_objects.vae.calls == [[2, 256, 108]] and len(p.native_audio) == 2 and p.native_sample_rate == 44100 and len(result) == 2
            and [x.kind for x in made] == ["audio", "audio"] and len(sent["audios"]) == 2 and [x.sample_rate for x in sent["audios"]] == [44100, 44100] and sent["videos"] == [])
        positive, negative = sampled[0][:2]
        info = native_pipeline.infotext(p)
        checks["Stable Audio 3: the negative prompt is encoded as text, Duration, Audio duration and the Sample rate of the VAE in the infotext, no Size and no recipe line"] = (
            p.sd_model.forge_objects.clip.seen == ["a calm piano", "noisy"] and torch.equal(negative[0][0], torch.full([1, 2, 4], 5.0)) and torch.equal(positive[0][0], torch.full([1, 2, 4], 12.0))
            and lines == [] and info["Size"] is None and info["Duration"] == 10.0 and info["Audio duration"] == "0.01 s" and info["Sample rate"] == 44100
            and not any(k.endswith(("recipe", "recipe arguments")) for k in p.extra_generation_params) and "No effect on this family" not in p.extra_generation_params)

        p = audio_p(sa, "StableAudio", steps=3, cfg_scale=4.98, sampler_name="DPM++ 3M SDE", scheduler="Exponential")
        p.sd_model.forge_objects.unet = cpu_unet("StableAudio", comfy.model_base.ModelType.V_PREDICTION_CONTINUOUS)
        result, sampled, lines = sa_generate(p)
        checks["Stable Audio Open with its hints: without a duration the 47.6 s of its defaults reach sa_latent, the latent [1, 64, 1024] keeps its shape and samples with DPM++ 3M SDE and Exponential"] = (
            not isinstance(result, Exception) and made_latents == [(47.6, 1)] and [x[2:] for x in sampled] == [([1, 64, 1024], 2048)] and [x[:2] for x in fixed] == [([1, 64, 1024], 2048)]
            and list(fixed[0][2].shape) == [1, 64, 1024] and p.sd_model.forge_objects.vae.calls == [[1, 64, 1024]] and lines == [] and native_pipeline.infotext(p)["Duration"] is None)

        p = audio_p(sa, "StableAudio", duration=10.0)
        result, sampled, lines = sa_generate(p)
        plain = sampled[0][:2] if sampled else None
        p_on = audio_p(sa, "StableAudio", duration=10.0, recipes={"sa_conditioning": True})
        result_on, sampled_on, lines_on = sa_generate(p_on)
        p_args = audio_p(sa, "StableAudio", duration=10.0, recipes={"sa_conditioning": {"seconds_start": 2, "seconds_total": 12}})
        result_args, sampled_args, lines_args = sa_generate(p_args)

        def seconds(conds):
            return [(c[1].get("seconds_start"), c[1].get("seconds_total")) for c in conds]

        def same_tensors(a, b):
            return len(a) == len(b) and all(torch.equal(x[0], y[0]) and torch.equal(x[1]["pooled_output"], y[1]["pooled_output"]) for x, y in zip(a, b))

        checks["sa_conditioning off by default: the conds reach the sampler without seconds_start or seconds_total and the infotext has no recipe line"] = (
            not isinstance(result, Exception) and [seconds(x) for x in plain] == [[(None, None)], [(None, None)]] and "Audio conditioning recipe" not in p.extra_generation_params)
        checks["sa_conditioning on: ConditioningStableAudio sets seconds_start 0 and seconds_total to the duration on the positive and the negative, the tensors untouched, and the infotext names the recipe without arguments"] = (
            not isinstance(result_on, Exception) and [seconds(x) for x in sampled_on[0][:2]] == [[(0.0, 10.0)], [(0.0, 10.0)]]
            and all(same_tensors(a, b) for a, b in zip(sampled_on[0][:2], plain)) and lines_on == []
            and p_on.extra_generation_params.get("Audio conditioning recipe") == "sa_conditioning" and "Audio conditioning recipe arguments" not in p_on.extra_generation_params)
        params = {"Audio conditioning recipe": p_args.extra_generation_params.get("Audio conditioning recipe"), "Audio conditioning recipe arguments": p_args.extra_generation_params.get("Audio conditioning recipe arguments")}
        checks["sa_conditioning with arguments: seconds_start and seconds_total of the request win over the duration, the infotext writes them and they paste back as recipes"] = (
            not isinstance(result_args, Exception) and [seconds(x) for x in sampled_args[0][:2]] == [[(2, 12)], [(2, 12)]]
            and params == {"Audio conditioning recipe": "sa_conditioning", "Audio conditioning recipe arguments": '{"seconds_start": 2, "seconds_total": 12}'}
            and native_pipeline.pasted_recipes(params) == {"sa_conditioning": {"seconds_start": 2, "seconds_total": 12}})
        p = audio_p(sa3_real, "StableAudio3", duration=10.0, recipes={"sa_conditioning": {}})
        result, sampled, lines = sa_generate(p)
        checks["Stable Audio 3 does not declare sa_conditioning: a request for it is skipped with a notice"] = (
            not isinstance(result, Exception) and [seconds(x) for x in sampled[0][:2]] == [[(None, None)], [(None, None)]] and lines == ["Notice: Stable Audio 3 has no recipe sa_conditioning: skipped"])

        stopped = []
        for fam, name, shape in ((sa, "StableAudio", [1, 64, 216]), (sa3_real, "StableAudio3", [1, 64, 216])):
            stop_message = f"native pipeline not implemented yet for audio models ({fam.label}, {name})"
            img2img, sampled, _ = sa_generate(audio_p(fam, name, duration=10.0, init_latent=torch.zeros(shape)))
            try:
                native_pipeline.init_latent(audio_p(fam, name, duration=10.0), None)
                refused = None
            except NotImplementedError as e:
                refused = str(e)
            stopped.append(isinstance(img2img, NotImplementedError) and str(img2img) == stop_message and refused == stop_message and sampled == [] and made_latents == [])
        checks["Stable Audio Open and 3: img2img and inpaint still stop before the text encoder with the message of before"] = stopped == [True, True]
    finally:
        audio_recipes.empty_latent_audio, comfy.sample.fix_empty_latent_channels = original_latent, original_fix

    import comfy.ldm.ace.vae.music_dcae_pipeline
    from modules_forge.comfy_recipes import ace

    ace_family = families.describe(by_name["ACEStep"])
    checks["ACE-Step hints: kind audio on its [B, 8, 16, T] latent without a size multiple, the zero negative, the official workflow defaults and the three recipes"] = (
        ace_family.kind == "audio" and ace_family.latent["dimensions"] == 2 and ace_family.caps["latent_dims"] == 4 and ace_family.size_multiple is None and ace_family.negative_cond == "zero"
        and ace_family.defaults == {"steps": 50, "cfg": 5.0, "sampler": "euler", "scheduler": "simple", "shift": 5.0, "duration": 120.0, "recipes": {"ace_encode": {}, "ace_tonemap": {}}}
        and ace_family.recipes == ("ace_latent", "ace_encode", "ace_tonemap") and ace_family.preview is None and ace_family.smoke_verified is False
        and family_hints.RECIPES["ace_latent"] == {"function": "ace.empty_ace_step_latent_audio", "applies_to": "audio_latent"}
        and family_hints.RECIPES["ace_encode"] == {"function": "ace.ace_encode", "applies_to": "audio_encode", "value": "lyrics_strength", "infotext": "Audio encode recipe"}
        and family_hints.RECIPES["ace_tonemap"] == {"function": "ace.ace_tonemap", "applies_to": "unet", "value": "multiplier", "infotext": "Audio CFG recipe"}
        and native_pipeline.audio_latent_recipe(ace_family) == "ace_latent" and native_pipeline.recipe("ace_latent") is ace.empty_ace_step_latent_audio)
    checks["ACE-Step recipes: a bare value fills lyrics_strength and multiplier, null turns the tonemap off"] = (
        native_pipeline.chosen(types.SimpleNamespace(recipes={"ace_encode": 0.5, "ace_tonemap": None}), ace_family) == {"ace_encode": {"lyrics_strength": 0.5}, "ace_tonemap": None}
        and native_pipeline.chosen(types.SimpleNamespace(recipes={"ace_tonemap": 2.0}), ace_family) == {"ace_encode": {}, "ace_tonemap": {"multiplier": 2.0}})

    class AceToy(torch.nn.Module):
        dtype = torch.float32

        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.5))
            self.seen = []

        def forward(self, x, t, context=None, lyric_token_idx=None, lyrics_strength=None, **kwargs):
            self.seen.append((list(x.shape), lyric_token_idx.tolist(), lyrics_strength))
            return x * self.scale + context[:, 0, 0].reshape(-1, *[1] * (x.ndim - 1))

    def ace_unet():
        model = comfy.model_base.ACEStep(by_name["ACEStep"]({"disable_unet_model_creation": True}), device=torch.device("cpu"))
        model.diffusion_model = AceToy()
        return comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))

    class AceClip:
        def __init__(self):
            self.seen = []

        def tokenize(self, text, lyrics=""):
            self.seen.append((text, lyrics))
            return text, lyrics

        def encode_from_tokens_scheduled(self, tokens):
            text, lyrics = tokens
            return [[torch.full([1, 3, 4], float(len(text))), {"pooled_output": None, "conditioning_lyrics": torch.tensor([[len(lyrics) + 1, 7, 9]])}]]

    ace_decoded = []

    class ToyMusicDCAE(torch.nn.Module):
        # MusicDCAE gives 4096 samples per latent frame at 44.1 kHz in stereo
        def __init__(self, source_sample_rate=None):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def decode(self, latents, audio_lengths=None, sr=None):
            ace_decoded.append(list(latents.shape))
            ramp = torch.linspace(-0.5, 0.5, latents.shape[-1] * 4096)
            return torch.stack([ramp, -ramp]).expand(latents.shape[0], 2, -1).clone()

    original_dcae = comfy.ldm.ace.vae.music_dcae_pipeline.MusicDCAE
    comfy.ldm.ace.vae.music_dcae_pipeline.MusicDCAE = ToyMusicDCAE
    try:
        ace_vae = comfy.sd.VAE(sd={"vocoder.backbone.channel_layers.0.0.bias": torch.zeros(1)})
    finally:
        comfy.ldm.ace.vae.music_dcae_pipeline.MusicDCAE = original_dcae
    ace_route = dataclasses.replace(ace_family, text_route="weighted")
    spied, original_ace = [], {k: getattr(ace, k) for k in ("text_encode_ace_step_audio", "empty_ace_step_latent_audio", "latent_apply_operation_cfg")}

    def ace_spy(key):
        def run(*args, **kwargs):
            spied.append((key, args, kwargs))
            return original_ace[key](*args, **kwargs)
        return run

    def ace_generate(prompts=("pop, female vocals, acoustic guitar, upbeat, bright, 110 bpm",), negatives=None, **fields):
        objects = types.SimpleNamespace(unet=ace_unet(), clip=AceClip(), vae=ace_vae)
        p = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=ace_route, forge_objects=objects), prompts=list(prompts), negative_prompts=list(negatives or [""] * len(prompts)),
                                  seeds=[12345 + i for i in range(len(prompts))], steps=2, cfg_scale=5.0, sampler_name="Euler", scheduler="Simple", batch_size=len(prompts),
                                  width=512, height=512, scripts=None, extra_generation_params={}, recipes=None, shift=None, frames=None, is_api=True, duration=None, lyrics="")
        for key, value in fields.items():
            setattr(p, key, value)
        sampled, original_native = [], sampling_host.sample_native

        def spy_native(unet, positive, negative, latent, **kwargs):
            sampled.append((unet, positive, negative, list(latent.shape), kwargs.get("preview")))
            return original_native(unet, positive, negative, latent, **kwargs)

        spied.clear()
        ace_decoded.clear()
        sampling_host.sample_native = spy_native
        for key in original_ace:
            setattr(ace, key, ace_spy(key))
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                result = native_pipeline.generate(p)
        except (ValueError, NotImplementedError) as e:
            result = e
        finally:
            sampling_host.sample_native = original_native
            for key, value in original_ace.items():
                setattr(ace, key, value)
        return p, result, sampled, [x for x in out.getvalue().splitlines() if x.startswith("Notice")]

    lyrics = "[verse]\nSunlight on the window, coffee in my hand\n[chorus]\nSing it out: sing it loud"
    tags = "pop, female vocals, acoustic guitar, upbeat, bright, 110 bpm"
    p, result, sampled, lines = ace_generate(lyrics=lyrics, duration=10.0, shift=5.0, recipes={"ace_encode": {"lyrics_strength": 0.5}, "ace_tonemap": {"multiplier": 1.0}})
    unet, positive, negative, shape, preview = sampled[0] if sampled else (None,) * 5
    calls_of = {key: [x[1:] for x in spied if x[0] == key] for key in original_ace}
    toy = p.sd_model.forge_objects.unet.model.diffusion_model
    checks["ACE-Step encode: the request reaches TextEncodeAceStepAudio with the prompt as tags, the lyrics field and lyrics_strength 0.5, the text encoder sees the prompt once"] = (
        not isinstance(result, Exception) and calls_of["text_encode_ace_step_audio"] == [((p.sd_model.forge_objects.clip, tags, lyrics, 0.5), {})]
        and p.sd_model.forge_objects.clip.seen == [(tags, lyrics)] and len(positive) == 1 and positive[0][1]["lyrics_strength"] == 0.5
        and torch.equal(positive[0][1]["conditioning_lyrics"], torch.tensor([[len(lyrics) + 1, 7, 9]])))
    zeroed = audio_recipes.zero_out(positive) if positive else None
    checks["ACE-Step negative: ConditioningZeroOut of the encoded prompt, the lyric tokens zeroed and lyrics_strength kept, so the model gets the lyrics of the prompt and none in the negative"] = (
        negative is not None and len(negative) == 1 and torch.equal(negative[0][0], torch.zeros_like(positive[0][0])) and torch.equal(negative[0][1]["conditioning_lyrics"], torch.zeros([1, 3], dtype=torch.int64))
        and negative[0][1]["lyrics_strength"] == 0.5 and torch.equal(negative[0][0], zeroed[0][0]) and torch.equal(negative[0][1]["conditioning_lyrics"], zeroed[0][1]["conditioning_lyrics"])
        and len(toy.seen) > 0 and all(x[2] == 0.5 and sorted(x[1]) == sorted([[len(lyrics) + 1, 7, 9], [0, 0, 0]]) for x in toy.seen))
    native_audio = getattr(p, "native_audio", None) or []
    checks["ACE-Step latent: ace_latent gets seconds = duration, the [1, 8, 16, 107] of EmptyAceStepLatentAudio reaches the sampling and the MusicDCAE decode untouched, no live preview"] = (
        calls_of["empty_ace_step_latent_audio"] == [((), {"batch_size": 1, "seconds": 10.0})] and shape == [1, 8, 16, 107] and ace_decoded == [[1, 8, 16, 107]]
        and all(x[0][1:] == [8, 16, 107] for x in toy.seen) and preview is None and native_pipeline.live_preview(p, ace_route, unet) is None)
    checks["ACE-Step decode: waves gives [C, T] float32 per sample from VAEDecodeAudio on the MusicDCAE, 44100 Hz, and the waveform image of 1024x256"] = (
        not isinstance(result, Exception) and len(native_audio) == 1 and list(native_audio[0].shape) == [2, 107 * 4096] and native_audio[0].dtype == torch.float32
        and p.native_sample_rate == 44100 and list(result[0].shape) == [3, 256, 1024])
    base = ace_unet()
    reference = model_advanced.model_sampling_sd3(base, 5.0).get_model_object("model_sampling")
    sampling = unet.get_model_object("model_sampling") if unet is not None else None
    timesteps = torch.tensor([1.0, 100.0, 250.0, 500.0, 750.0, 999.0, 1000.0])
    checks["ACE-Step shift 5: the native shift gives the model_sampling of ModelSamplingSD3 with shift 5 and multiplier 1000, the same sigma(t) at every t and the same sigmas, Shift 5.0 in the infotext"] = (
        base.get_model_object("model_sampling").shift == 3.0 and sampling is not None and (sampling.shift, sampling.multiplier) == (reference.shift, reference.multiplier) == (5.0, 1000)
        and isinstance(sampling, comfy.model_sampling.ModelSamplingDiscreteFlow) and isinstance(sampling, comfy.model_sampling.CONST) and torch.equal(sampling.sigma(timesteps), reference.sigma(timesteps))
        and torch.allclose(sampling.sigma(timesteps), 5 * (timesteps / 1000) / (1 + 4 * (timesteps / 1000))) and torch.equal(sampling.sigmas, reference.sigmas)
        and p.extra_generation_params.get("Shift") == 5.0)
    applied = calls_of["latent_apply_operation_cfg"]
    pre_cfg = unet.model_options.get("sampler_pre_cfg_function", []) if unet is not None else []
    cond_out, uncond_out = torch.randn([1, 8, 16, 5], generator=torch.Generator().manual_seed(1)), torch.randn([1, 8, 16, 5], generator=torch.Generator().manual_seed(2))
    tonemapped = pre_cfg[0]({"conds_out": [cond_out, uncond_out], "sigma": torch.tensor([0.5])}) if len(pre_cfg) == 1 else None
    checks["ACE-Step tonemap: on by default, LatentApplyOperationCFG patches the model after the shift with the Reinhard operation, the sampling gets its pre-CFG function"] = (
        len(applied) == 1 and applied[0][0][0].get_model_object("model_sampling").shift == 5.0 and len(pre_cfg) == 1
        and torch.equal(tonemapped[0], ace.latent_operation_tonemap_reinhard(1.0)(latent=cond_out - uncond_out) + uncond_out) and torch.equal(tonemapped[1], uncond_out))
    info = dict(p.extra_generation_params, **native_pipeline.infotext(p))
    line = ", ".join(f"{k}: {infotext_utils.quote(v)}" for k, v in info.items() if v is not None)
    parsed = infotext_utils.parse_generation_parameters(f"{tags}\n{line}")
    checks["ACE-Step infotext: Duration, Audio duration, Sample rate 44100, Lyrics on one line, the encode recipe with its lyrics_strength and the CFG recipe, no Size, and it pastes back"] = (
        info["Size"] is None and info["Duration"] == 10.0 and info["Audio duration"] == "9.94 s" and info["Sample rate"] == 44100 and info["Audio encode recipe"] == "ace_encode"
        and info["Audio encode recipe arguments"] == '{"lyrics_strength": 0.5}' and info["Audio CFG recipe"] == "ace_tonemap" and "Audio CFG recipe arguments" not in info and "\n" not in line
        and parsed.get("Lyrics") == lyrics and parsed.get("Audio encode recipe arguments") == '{"lyrics_strength": 0.5}' and parsed.get("Shift") == "5.0"
        and native_pipeline.pasted_recipes(parsed) == {"ace_encode": {"lyrics_strength": 0.5}, "ace_tonemap": {}} and lines == [])

    p, result, sampled, lines = ace_generate(negatives=["low quality, noise"], duration=10.0, recipes={"ace_tonemap": None})
    unet, positive, negative = sampled[0][:3] if sampled else (None,) * 3
    checks["ACE-Step without tonemap: null leaves the model without the pre-CFG function and the infotext without the CFG recipe, the encode recipe runs with lyrics_strength 1.0 and empty lyrics"] = (
        not isinstance(result, Exception) and [x[0] for x in spied if x[0] == "latent_apply_operation_cfg"] == [] and unet.model_options.get("sampler_pre_cfg_function", []) == []
        and "Audio CFG recipe" not in p.extra_generation_params and p.extra_generation_params.get("Audio encode recipe") == "ace_encode" and "Audio encode recipe arguments" not in p.extra_generation_params
        and [x[1][1:] for x in spied if x[0] == "text_encode_ace_step_audio"] == [(tags, "", 1.0)] and positive[0][1]["lyrics_strength"] == 1.0 and native_pipeline.infotext(p)["Lyrics"] is None)
    checks["ACE-Step negative prompt: ignored with a notice and No effect on this family, the text encoder never sees it"] = (
        p.sd_model.forge_objects.clip.seen == [(tags, "")] and lines == ["Notice: ACE-Step takes the zeroed prompt as its negative: the negative prompt is ignored"]
        and p.extra_generation_params.get("No effect on this family") == "Negative prompt" and torch.equal(negative[0][0], torch.zeros_like(positive[0][0])))
    p, result, sampled, lines = ace_generate()
    checks["ACE-Step without a duration: the 120 s of the family defaults reach ace_latent, [1, 8, 16, 1291]"] = (
        not isinstance(result, Exception) and [x[2] for x in spied if x[0] == "empty_ace_step_latent_audio"] == [{"batch_size": 1, "seconds": 120.0}] and sampled[0][3] == [1, 8, 16, 1291])
    p, result, sampled, lines = ace_generate(duration=10.0, init_latent=torch.zeros([1, 8, 16, 107]))
    checks["ACE-Step img2img and inpaint stop before the text encoder with the message of the audio families"] = (
        isinstance(result, NotImplementedError) and str(result) == "native pipeline not implemented yet for audio models (ACE-Step, ACEStep)" and sampled == [] and spied == [])

    ace15_family = families.describe(by_name["ACEStep15"])
    checks["ACE-Step 1.5 hints: ace15_latent is the audio_latent recipe of the class, ace15_encode its encode, the choices of timesignature, language and keyscale those of TextEncodeAceStepAudio15"] = (
        native_pipeline.audio_latent_recipe(ace15_family) == "ace15_latent" and native_pipeline.recipe("ace15_latent") is ace.empty_ace_step15_latent_audio and native_pipeline.recipe("ace15_encode") is ace.ace15_encode
        and family_hints.RECIPES["ace15_encode"]["choices"] == {"timesignature": ("2", "3", "4", "6"), "language": family_hints.ACE15_LANGUAGES, "keyscale": family_hints.ACE15_KEYSCALES, "generate_audio_codes": (False, True)}
        and len(family_hints.ACE15_LANGUAGES) == 51 and family_hints.ACE15_LANGUAGES[:2] == ("ar", "az") and family_hints.ACE15_LANGUAGES[-3:] == ("yue", "zh", "unknown")
        and family_hints.ACE15_KEYSCALES == tuple(f"{root} {quality}" for quality in ("major", "minor") for root in ("C", "C#", "Db", "D", "D#", "Eb", "E", "F", "F#", "Gb", "G", "G#", "Ab", "A", "A#", "Bb", "B")))
    refused = {}
    for key, value in (("timesignature", 3), ("timesignature", "5"), ("language", "xx"), ("keyscale", "H major"), ("generate_audio_codes", "yes")):
        try:
            native_pipeline.chosen(types.SimpleNamespace(recipes={"ace15_encode": {key: value}}), ace15_family)
        except ValueError as e:
            refused[key, value] = str(e)
    checks["ACE-Step 1.5 recipe arguments: timesignature as the text of the combo, language, keyscale and generate_audio_codes are checked against the node choices"] = refused == {
        ("timesignature", 3): "recipe ace15_encode: timesignature takes one of 2, 3, 4, 6, not 3", ("timesignature", "5"): "recipe ace15_encode: timesignature takes one of 2, 3, 4, 6, not '5'",
        ("language", "xx"): f"recipe ace15_encode: language takes one of {', '.join(family_hints.ACE15_LANGUAGES)}, not 'xx'",
        ("keyscale", "H major"): f"recipe ace15_encode: keyscale takes one of {', '.join(family_hints.ACE15_KEYSCALES)}, not 'H major'",
        ("generate_audio_codes", "yes"): "recipe ace15_encode: generate_audio_codes takes one of False, True, not 'yes'"}

    class Ace15Toy(torch.nn.Module):
        dtype = torch.float32

        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.5))
            self.seen = []

        def forward(self, x, t, context=None, lyric_embed=None, audio_codes=None, refer_audio=None, **kwargs):
            self.seen.append((list(x.shape), None if audio_codes is None else audio_codes.tolist(), list(refer_audio.shape)))
            return x * self.scale + context[:, 0, 0].reshape(-1, *[1] * (x.ndim - 1))

    def ace15_unet():
        model = comfy.model_base.ACEStep15(by_name["ACEStep15"]({"disable_unet_model_creation": True}), device=torch.device("cpu"))
        model.diffusion_model = Ace15Toy()
        return comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))

    class Ace15Clip:
        def __init__(self):
            self.seen = []

        def tokenize(self, text, **kwargs):
            self.seen.append((text, kwargs))
            return text, kwargs

        def encode_from_tokens_scheduled(self, tokens):
            text, kwargs = tokens
            extra = {"pooled_output": None, "conditioning_lyrics": torch.full([1, 2, 4], float(len(kwargs["lyrics"]) + 1))}
            if kwargs["generate_audio_codes"]:
                extra["audio_codes"] = [[7, 8, 9]]
            return [[torch.full([1, 3, 4], float(len(text))), extra]]

    class Ace15VAE:
        # the Oobleck VAE of ACE-Step 1.5 gives 1920 samples per latent frame at 48 kHz in stereo
        audio_sample_rate = 48000

        def __init__(self):
            self.calls = []

        def decode(self, latent):
            self.calls.append(list(latent.shape))
            ramp = torch.linspace(-0.5, 0.5, latent.shape[-1] * 1920)
            return torch.stack([ramp, -ramp], -1).expand(latent.shape[0], -1, 2).clone()

    ace15_route = dataclasses.replace(ace15_family, text_route="literal")
    ace15_spied, original_ace15 = [], {k: getattr(ace, k) for k in ("text_encode_ace_step_audio15", "empty_ace_step15_latent_audio")}

    def ace15_spy(key):
        def run(*args, **kwargs):
            ace15_spied.append((key, args, kwargs))
            return original_ace15[key](*args, **kwargs)
        return run

    def ace15_generate(prompts=("synthwave, retro, driving bass, analog synths, male vocals, energetic",), negatives=None, **fields):
        objects = types.SimpleNamespace(unet=ace15_unet(), clip=Ace15Clip(), vae=Ace15VAE())
        p = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=ace15_route, forge_objects=objects), prompts=list(prompts), negative_prompts=list(negatives or [""] * len(prompts)),
                                  seeds=[12345 + i for i in range(len(prompts))], steps=2, cfg_scale=1.0, sampler_name="Euler", scheduler="Simple", batch_size=len(prompts),
                                  width=512, height=512, scripts=None, extra_generation_params={}, recipes=None, shift=None, frames=None, is_api=True, duration=None, lyrics="")
        for key, value in fields.items():
            setattr(p, key, value)
        sampled, original_native = [], sampling_host.sample_native

        def spy_native(unet, positive, negative, latent, **kwargs):
            sampled.append((unet, positive, negative, list(latent.shape), kwargs.get("downscale_ratio_temporal"), kwargs.get("seed")))
            return original_native(unet, positive, negative, latent, **kwargs)

        ace15_spied.clear()
        sampling_host.sample_native = spy_native
        for key in original_ace15:
            setattr(ace, key, ace15_spy(key))
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                result = native_pipeline.generate(p)
        except (ValueError, NotImplementedError) as e:
            result = e
        finally:
            sampling_host.sample_native = original_native
            for key, value in original_ace15.items():
                setattr(ace, key, value)
        return p, result, sampled, [x for x in out.getvalue().splitlines() if x.startswith("Notice")]

    def ace15_calls(key):
        return [x[1:] for x in ace15_spied if x[0] == key]

    def ace15_args(codes, bpm=120, timesignature="4", language="en", keyscale="E minor"):
        return {"bpm": bpm, "timesignature": timesignature, "language": language, "keyscale": keyscale, "generate_audio_codes": codes, "cfg_scale": 2.0, "temperature": 0.85, "top_p": 0.9, "top_k": 0, "min_p": 0.0}

    es_tags, es_lyrics = "flamenco pop, spanish guitar, handclaps, female vocals, passionate", "[verse]\nBajo la luna canta el mar\nmis pasos vuelven a bailar\n[chorus]\nVen conmigo, ven a soñar"
    p, result, sampled, lines = ace15_generate(prompts=(es_tags,), lyrics=es_lyrics, duration=10.0, recipes={"ace15_encode": ace15_args(False, 90, "3", "es", "A minor")})
    unet, positive, negative, shape, temporal, seed = sampled[0] if sampled else (None,) * 6
    clip, toy = p.sd_model.forge_objects.clip, p.sd_model.forge_objects.unet.model.diffusion_model
    checks["ACE-Step 1.5 encode, case args: TextEncodeAceStepAudio15 gets the prompt as tags, the lyrics field, the seed of the request, duration 10 and bpm 90, 3, es, A minor without audio codes, once"] = (
        not isinstance(result, Exception) and ace15_calls("text_encode_ace_step_audio15") == [((clip, es_tags, es_lyrics, 12345, 90, 10.0, "3", "es", "A minor", False, 2.0, 0.85, 0.9, 0, 0.0), {})]
        and clip.seen == [(es_tags, {"lyrics": es_lyrics, "bpm": 90, "duration": 10.0, "timesignature": 3, "language": "es", "keyscale": "A minor", "seed": 12345, "generate_audio_codes": False,
                                     "cfg_scale": 2.0, "temperature": 0.85, "top_p": 0.9, "top_k": 0, "min_p": 0.0})]
        and len(positive) == 1 and "audio_codes" not in positive[0][1] and seed == 12345)
    checks["ACE-Step 1.5 negative: ConditioningZeroOut of the encoded prompt, its lyrics zeroed, the negative prompt not encoded"] = (
        negative is not None and len(negative) == 1 and torch.equal(negative[0][0], torch.zeros([1, 3, 4])) and torch.equal(negative[0][1]["conditioning_lyrics"], torch.zeros([1, 2, 4]))
        and torch.equal(positive[0][1]["conditioning_lyrics"], torch.full([1, 2, 4], float(len(es_lyrics) + 1))) and len(clip.seen) == 1)
    checks["ACE-Step 1.5 latent: ace15_latent gets seconds = duration, the [1, 64, 250] of EmptyAceStep15LatentAudio reaches the sampling with its downscale_ratio_temporal 1764 and the VAE untouched"] = (
        ace15_calls("empty_ace_step15_latent_audio") == [((), {"batch_size": 1, "seconds": 10.0})] and shape == [1, 64, 250] and temporal == 1764
        and len(toy.seen) > 0 and all(x == ([1, 64, 250], None, [1, 64, 250]) for x in toy.seen) and p.sd_model.forge_objects.vae.calls == [[1, 64, 250]])
    native_audio = getattr(p, "native_audio", None) or []
    base = ace15_unet()
    aura = model_advanced.model_sampling_aura_flow(base, 3.0).get_model_object("model_sampling")
    sampling = unet.get_model_object("model_sampling") if unet is not None else None
    checks["ACE-Step 1.5 sampling and decode: the model_sampling of the class is the ModelSamplingAuraFlow 3 of the blueprint, no shift is set, the audio is [2, 480000] float32 at 48000 Hz"] = (
        sampling is not None and (sampling.shift, sampling.multiplier) == (aura.shift, aura.multiplier) == (3.0, 1.0) and torch.equal(sampling.sigmas, aura.sigmas)
        and "Shift" not in p.extra_generation_params and len(native_audio) == 1 and list(native_audio[0].shape) == [2, 480000] and native_audio[0].dtype == torch.float32
        and p.native_sample_rate == 48000 and list(result[0].shape) == [3, 256, 1024])
    info = dict(p.extra_generation_params, **native_pipeline.infotext(p))
    line = ", ".join(f"{k}: {infotext_utils.quote(v)}" for k, v in info.items() if v is not None)
    parsed = infotext_utils.parse_generation_parameters(f"{es_tags}\n{line}")
    changed = {"bpm": 90, "timesignature": "3", "language": "es", "keyscale": "A minor", "generate_audio_codes": False}
    checks["ACE-Step 1.5 infotext: Family, Duration 10.0, Audio duration 10.00 s, Sample rate 48000, the lyrics on one line and the encode recipe with the arguments that differ from the node defaults, and it pastes back"] = (
        info["Family"] == "ACEStep15" and info["Size"] is None and info["Duration"] == 10.0 and info["Audio duration"] == "10.00 s" and info["Sample rate"] == 48000
        and info["Audio encode recipe"] == "ace15_encode" and info["Audio encode recipe arguments"] == json.dumps(changed) and "\n" not in line
        and all(x in line for x in ('Audio encode recipe arguments: "{', '\\"bpm\\": 90', '\\"timesignature\\": \\"3\\"', '\\"language\\": \\"es\\"', '\\"keyscale\\": \\"A minor\\"'))
        and parsed.get("Lyrics") == es_lyrics and parsed.get("Audio encode recipe") == "ace15_encode" and native_pipeline.pasted_recipes(parsed) == {"ace15_encode": changed} and lines == [])

    lyrics15 = "[verse]\nNeon lights are calling through the midnight rain\nEngines humming softly down the empty lane\n[chorus]\nDrive, drive into the night"
    runs = {codes: ace15_generate(lyrics=lyrics15, duration=10.0, recipes={"ace15_encode": ace15_args(codes)}) + (ace15_calls("text_encode_ace_step_audio15"),) for codes in (False, True)}
    (p0, r0, s0, _, c0), (p1, r1, s1, _, c1) = runs[False], runs[True]
    synthwave = "synthwave, retro, driving bass, analog synths, male vocals, energetic"
    seen1 = p1.sd_model.forge_objects.unet.model.diffusion_model.seen
    checks["ACE-Step 1.5 cases sin-codes and codes: the same call but generate_audio_codes, the audio codes of the encode reach the model, the negative keeps them as ConditioningZeroOut does"] = (
        not isinstance(r0, Exception) and not isinstance(r1, Exception)
        and [x[0][1:] for x in c0] == [(synthwave, lyrics15, 12345, 120, 10.0, "4", "en", "E minor", False, 2.0, 0.85, 0.9, 0, 0.0)]
        and [x[0][1:] for x in c1] == [(synthwave, lyrics15, 12345, 120, 10.0, "4", "en", "E minor", True, 2.0, 0.85, 0.9, 0, 0.0)]
        and "audio_codes" not in s0[0][1][0][1] and s1[0][1][0][1]["audio_codes"] == [[7, 8, 9]] and s1[0][2][0][1]["audio_codes"] == [[7, 8, 9]]
        and len(seen1) > 0 and all(x == ([1, 64, 250], [[7, 8, 9]], [1, 64, 250]) for x in seen1)
        and p0.extra_generation_params.get("Audio encode recipe arguments") == '{"timesignature": "4", "keyscale": "E minor", "generate_audio_codes": false}'
        and p1.extra_generation_params.get("Audio encode recipe arguments") == '{"timesignature": "4", "keyscale": "E minor"}')

    lote = "ambient, piano, strings, calm, cinematic, instrumental"
    p, result, sampled, lines = ace15_generate(prompts=(lote, lote), duration=10.0, recipes={"ace15_encode": ace15_args(True)})
    checks["ACE-Step 1.5 case lote: batch 2 of one prompt encodes once with the seed of the request, the first of the batch, as the sampling, and samples and decodes [2, 64, 250]"] = (
        not isinstance(result, Exception) and p.seeds == [12345, 12346] and len(ace15_calls("text_encode_ace_step_audio15")) == 1 and ace15_calls("text_encode_ace_step_audio15")[0][0][3] == 12345
        and len(p.sd_model.forge_objects.clip.seen) == 1 and ace15_calls("empty_ace_step15_latent_audio") == [((), {"batch_size": 2, "seconds": 10.0})]
        and [x[3:] for x in sampled] == [([2, 64, 250], 1764, 12345)] and p.sd_model.forge_objects.vae.calls == [[2, 64, 250]] and len(p.native_audio) == 2 and len(result) == 2)
    p, result, sampled, lines = ace15_generate(prompts=("a calm piano", "a loud drum"), duration=10.0)
    checks["ACE-Step 1.5 batch of two prompts: one encode per prompt, each with its own group seed"] = (
        not isinstance(result, Exception) and [(x[0][1], x[0][3]) for x in ace15_calls("text_encode_ace_step_audio15")] == [("a calm piano", 12345), ("a loud drum", 12346)])

    p, result, sampled, lines = ace15_generate(negatives=["noisy, distorted"])
    checks["ACE-Step 1.5 without a duration or recipe arguments: the 120 s of the blueprint reach the encode and the latent [1, 64, 3000], the encode gets the node defaults, the infotext names the recipe without arguments"] = (
        not isinstance(result, Exception) and ace15_calls("text_encode_ace_step_audio15") == [((p.sd_model.forge_objects.clip, "synthwave, retro, driving bass, analog synths, male vocals, energetic", "", 12345, 120, 120.0, "2", "en", "C major", True, 2.0, 0.85, 0.9, 0, 0.0), {})]
        and ace15_calls("empty_ace_step15_latent_audio") == [((), {"batch_size": 1, "seconds": 120.0})] and sampled[0][3] == [1, 64, 3000]
        and p.extra_generation_params.get("Audio encode recipe") == "ace15_encode" and "Audio encode recipe arguments" not in p.extra_generation_params)
    checks["ACE-Step 1.5 negative prompt: ignored with a notice and No effect on this family, the text encoder never sees it"] = (
        [x[0] for x in p.sd_model.forge_objects.clip.seen] == ["synthwave, retro, driving bass, analog synths, male vocals, energetic"]
        and lines == ["Notice: ACE-Step 1.5 takes the zeroed prompt as its negative: the negative prompt is ignored"] and p.extra_generation_params.get("No effect on this family") == "Negative prompt")
    p, result, sampled, _ = ace15_generate(recipes={"ace15_latent": {"seconds": 30.0}})
    checks["ACE-Step 1.5: seconds given to ace15_latent without a duration reach the encode as its duration, as one value feeds both nodes in the blueprint"] = (
        not isinstance(result, Exception) and [x[0][5] for x in ace15_calls("text_encode_ace_step_audio15")] == [30.0]
        and ace15_calls("empty_ace_step15_latent_audio") == [((), {"batch_size": 1, "seconds": 30.0})] and sampled[0][3] == [1, 64, 750])
    p, zero_duration, sampled, _ = ace15_generate(duration=0)
    _, own_seed, _, _ = ace15_generate(duration=10.0, recipes={"ace15_encode": {"seed": 1}})
    _, own_duration, _, _ = ace15_generate(recipes={"ace15_encode": {"duration": 5.0}})
    checks["ACE-Step 1.5: a duration of 0 stops before the language model runs, the seed and the duration are not recipe arguments"] = (
        str(zero_duration) == "ACE-Step 1.5: duration takes a number of seconds above 0, not 0" and sampled == [] and p.sd_model.forge_objects.clip.seen == []
        and str(own_seed) == "recipe ace15_encode: multiple values for argument 'seed'" and str(own_duration) == "recipe ace15_encode: multiple values for argument 'duration'")
    p, result, sampled, lines = ace15_generate(duration=10.0, init_latent=torch.zeros([1, 64, 250]))
    checks["ACE-Step 1.5 img2img and inpaint stop before the text encoder with the message of the audio families"] = (
        isinstance(result, NotImplementedError) and str(result) == "native pipeline not implemented yet for audio models (ACE-Step 1.5, ACEStep15)" and sampled == [] and ace15_spied == [])

    import comfy.ldm.minimax_music.dav
    from modules_forge.comfy_recipes import minimax_music

    mm_family = families.describe(by_name["MiniMaxMusic3"])
    checks["MiniMax Music 3 hints: kind audio on its 1D latent without a size multiple, the zero negative, the blueprint defaults, the latent and encode recipes and the MINIMAX text encoder type"] = (
        mm_family.kind == "audio" and mm_family.latent["dimensions"] == 1 and mm_family.size_multiple is None and mm_family.negative_cond == "zero" and mm_family.clip_type == "MINIMAX"
        and mm_family.defaults == {"steps": 30, "cfg": 1.7, "sampler": "euler", "scheduler": "simple", "duration": 60.0, "recipes": {"minimax_music_encode": {}}}
        and mm_family.recipes == ("minimax_music_latent", "minimax_music_encode") and mm_family.roles == {"text_encoder": "minimax_music3_text_encoder_pruned_int8_convrot", "vae": "minimax_music3_dav"}
        and mm_family.preview is None and mm_family.smoke_verified is False and native_pipeline.check(mm_family, "Euler", "Simple") is None
        and family_hints.RECIPES["minimax_music_latent"] == {"function": "minimax_music.empty_minimax_music3_latent_audio", "applies_to": "audio_latent"}
        and family_hints.RECIPES["minimax_music_encode"] == {"function": "minimax_music.minimax_music_encode", "applies_to": "audio_encode", "infotext": "Audio encode recipe", "required": True}
        and native_pipeline.audio_latent_recipe(mm_family) == "minimax_music_latent" and native_pipeline.recipe("minimax_music_latent") is minimax_music.empty_minimax_music3_latent_audio)

    class MiniMaxToy(torch.nn.Module):
        dtype = torch.float32

        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.5))
            self.seen = []

        def forward(self, x, timestep, context, conditioning_scale, **kwargs):
            self.seen.append((list(x.shape), list(context.shape), conditioning_scale.flatten().tolist()))
            return x * self.scale + context.mean(dim=(1, 2)).reshape(-1, 1, 1) * conditioning_scale[:, :1, :1]

    def mm_unet():
        model = comfy.model_base.MiniMaxMusic3(by_name["MiniMaxMusic3"]({"disable_unet_model_creation": True}), device=torch.device("cpu"))
        model.diffusion_model = MiniMaxToy()
        return comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))

    class MiniMaxClip:
        # the language model of the toy stops 3 frames before max_audio_frames
        def __init__(self):
            self.seen = []

        def tokenize(self, text, lyrics="", seed=None, max_audio_frames=None, cfg_scale=None, top_k=None):
            self.seen.append((text, lyrics, seed, max_audio_frames, cfg_scale, top_k))
            return text, max_audio_frames

        def encode_from_tokens_scheduled(self, tokens):
            text, frames = tokens
            return [[torch.full([1, frames - 3, 8], float(len(text))), {"pooled_output": None}]]

    mm_decoded = []

    class ToyDAV(torch.nn.Module):
        # the DAV gives 512 samples per latent frame in stereo
        def __init__(self, operations=None):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def decode(self, latents):
            mm_decoded.append(list(latents.shape))
            ramp = torch.linspace(-0.5, 0.5, latents.shape[-1] * 512)
            return torch.stack([ramp, -ramp]).expand(latents.shape[0], 2, -1).clone()

    original_dav = comfy.ldm.minimax_music.dav.MiniMaxMusic3DAV
    comfy.ldm.minimax_music.dav.MiniMaxMusic3DAV = ToyDAV
    try:
        mm_vae = comfy.sd.VAE(sd={"dec_in_proj.weight": torch.zeros(1), "decoder.model.0.weight_g": torch.zeros(1)})
    finally:
        comfy.ldm.minimax_music.dav.MiniMaxMusic3DAV = original_dav
    mm_route = dataclasses.replace(mm_family, text_route="literal")
    mm_spied, original_mm = [], {k: getattr(minimax_music, k) for k in ("minimax_music3_text_encode", "empty_minimax_music3_latent_audio")}
    caption = "A dreamy bedroom pop ballad with soft female vocals, warm electric piano and gentle brushed drums."

    def mm_generate(prompts=(caption,), negatives=None, seconds=None, p=None, **fields):
        # seconds: what the copy of the encode node returns as its seconds, None for its own, False for none at all
        if p is None:
            objects = types.SimpleNamespace(unet=mm_unet(), clip=MiniMaxClip(), vae=mm_vae)
            p = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=mm_route, forge_objects=objects), prompts=list(prompts), negative_prompts=list(negatives or [""] * len(prompts)),
                                      seeds=[12345 + i for i in range(len(prompts))], steps=2, cfg_scale=1.7, sampler_name="Euler", scheduler="Simple", batch_size=len(prompts),
                                      width=512, height=512, scripts=None, extra_generation_params={}, recipes=None, shift=None, frames=None, is_api=True, duration=None, lyrics="")
        for key, value in fields.items():
            setattr(p, key, value)
        sampled, original_native = [], sampling_host.sample_native

        def spy_native(unet, positive, negative, latent, **kwargs):
            sampled.append((unet, positive, negative, list(latent.shape), kwargs.get("downscale_ratio_temporal")))
            return original_native(unet, positive, negative, latent, **kwargs)

        def spy_encode(*args, **kwargs):
            mm_spied.append(("minimax_music3_text_encode", args, kwargs))
            cond, made = original_mm["minimax_music3_text_encode"](*args, **kwargs)
            return cond if seconds is False else (cond, made if seconds is None else seconds)

        def spy_latent(*args, **kwargs):
            mm_spied.append(("empty_minimax_music3_latent_audio", args, kwargs))
            return original_mm["empty_minimax_music3_latent_audio"](*args, **kwargs)

        mm_spied.clear()
        mm_decoded.clear()
        sampling_host.sample_native = spy_native
        minimax_music.minimax_music3_text_encode, minimax_music.empty_minimax_music3_latent_audio = spy_encode, spy_latent
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                result = native_pipeline.generate(p)
        except (ValueError, NotImplementedError) as e:
            result = e
        finally:
            sampling_host.sample_native = original_native
            for key, value in original_mm.items():
                setattr(minimax_music, key, value)
        return p, result, sampled, [x for x in out.getvalue().splitlines() if x.startswith("Notice")]

    def mm_calls(key):
        return [x[1:] for x in mm_spied if x[0] == key]

    mm_lyrics = "[Verse]\nMidnight and the city hums\nNeon fading, morning comes\n[Chorus]\nHold on, hold on to the light"
    p, result, sampled, lines = mm_generate(seconds=12.3, lyrics=mm_lyrics, duration=10.0, recipes={"minimax_music_encode": {"cfg_scale": 1.7, "top_k": 50}})
    unet, positive, negative, shape, temporal = sampled[0] if sampled else (None,) * 5
    clip = p.sd_model.forge_objects.clip
    toy = p.sd_model.forge_objects.unet.model.diffusion_model
    checks["MiniMax Music 3 encode: the lyrics request reaches MiniMaxMusic3TextEncode with the prompt as caption, the lyrics, seed = the seed of the request, max_duration 10, cfg_scale 1.7 and top_k 50, the text encoder runs once"] = (
        not isinstance(result, Exception) and mm_calls("minimax_music3_text_encode") == [((clip, caption, mm_lyrics, 12345, 10.0, 1.7, 50), {})]
        and clip.seen == [(caption, mm_lyrics, 12345, 250, 1.7, 50)] and len(positive) == 1 and torch.equal(positive[0][1]["conditioning_scale"], torch.ones([1, 1, 1])))
    checks["MiniMax Music 3 latent: the 12.3 s the encode returns reach EmptyMiniMaxMusic3LatentAudio instead of the 10 s of the request, [1, 128, 1061] with its temporal ratio 512 reaches the sampling and the DAV"] = (
        mm_calls("empty_minimax_music3_latent_audio") == [((), {"batch_size": 1, "seconds": 12.3})] and p.native_seconds == 12.3 and p.native_duration == 12.3
        and shape == [1, 128, 1061] and temporal == 512 and mm_decoded == [[1, 128, 1061]] and len(toy.seen) > 0 and all(x[0][1:] == [128, 1061] for x in toy.seen))
    checks["MiniMax Music 3 negative: ConditioningZeroOut of the encoded prompt, conditioning_scale zeroed, so the CFG 1.7 runs the model with the scale 1 and 0"] = (
        negative is not None and len(negative) == 1 and torch.equal(negative[0][0], torch.zeros_like(positive[0][0])) and torch.equal(negative[0][1]["conditioning_scale"], torch.zeros([1, 1, 1]))
        and {v for x in toy.seen for v in x[2]} == {0.0, 1.0})
    native_audio = getattr(p, "native_audio", None) or []
    info = dict(p.extra_generation_params, **native_pipeline.infotext(p))
    line = ", ".join(f"{k}: {infotext_utils.quote(v)}" for k, v in info.items() if v is not None)
    parsed = infotext_utils.parse_generation_parameters(f"{caption}\n{line}")
    checks["MiniMax Music 3 decode and infotext: [C, T] float32 at 44100 Hz from VAEDecodeAudio on the DAV, Duration 10.0, Audio duration 12.32 s, Lyrics, the encode recipe without arguments at the blueprint values, and it pastes back"] = (
        len(native_audio) == 1 and list(native_audio[0].shape) == [2, 1061 * 512] and native_audio[0].dtype == torch.float32 and p.native_sample_rate == 44100 and list(result[0].shape) == [3, 256, 1024]
        and info["Size"] is None and info["Duration"] == 10.0 and info["Audio duration"] == "12.32 s" and info["Sample rate"] == 44100 and info["Audio encode recipe"] == "minimax_music_encode"
        and "Audio encode recipe arguments" not in info and "\n" not in line and parsed.get("Lyrics") == mm_lyrics and native_pipeline.pasted_recipes(parsed) == {"minimax_music_encode": {}} and lines == [])

    p, result, sampled, lines = mm_generate(seconds=False, p=p, recipes={"minimax_music_encode": {"cfg_scale": 2.5, "top_k": 20}})
    checks["MiniMax Music 3 next request: the seconds of the request before are gone, an encode that returns none leaves the 10 s of the request to the latent, arguments off the defaults go to the infotext"] = (
        not isinstance(result, Exception) and mm_calls("empty_minimax_music3_latent_audio") == [((), {"batch_size": 1, "seconds": 10.0})] and p.native_seconds is None and sampled[0][3] == [1, 128, 861]
        and [x[0][4:] for x in mm_calls("minimax_music3_text_encode")] == [(10.0, 2.5, 20)] and p.extra_generation_params.get("Audio encode recipe arguments") == '{"cfg_scale": 2.5, "top_k": 20}')

    p, result, sampled, lines = mm_generate(negatives=["low quality, noise"], duration=10.0)
    unet, positive, negative = sampled[0][:3] if sampled else (None,) * 3
    checks["MiniMax Music 3 caption case: the copy of the node returns the frames of the language model over 25, 9.88 s, which make the latent [1, 128, 850]"] = (
        not isinstance(result, Exception) and [x[0][1:] for x in mm_calls("minimax_music3_text_encode")] == [(caption, "", 12345, 10.0, 1.7, 50)] and p.native_seconds == 247 / 25
        and mm_calls("empty_minimax_music3_latent_audio") == [((), {"batch_size": 1, "seconds": 247 / 25})] and sampled[0][3] == [1, 128, 850] and native_pipeline.infotext(p)["Lyrics"] is None)
    checks["MiniMax Music 3 negative prompt: ignored with a notice and No effect on this family, the text encoder never sees it"] = (
        p.sd_model.forge_objects.clip.seen == [(caption, "", 12345, 250, 1.7, 50)] and lines == ["Notice: MiniMax Music 3 takes the zeroed prompt as its negative: the negative prompt is ignored"]
        and p.extra_generation_params.get("No effect on this family") == "Negative prompt" and torch.equal(negative[0][1]["conditioning_scale"], torch.zeros([1, 1, 1])))
    p, result, sampled, lines = mm_generate(prompts=(caption, caption), duration=10.0)
    checks["MiniMax Music 3 batch of 2 equal prompts: one encode for the batch with the seed of the request, the latent [2, 128, 850]"] = (
        not isinstance(result, Exception) and p.seeds == [12345, 12346] and p.sd_model.forge_objects.clip.seen == [(caption, "", 12345, 250, 1.7, 50)]
        and mm_calls("empty_minimax_music3_latent_audio") == [((), {"batch_size": 2, "seconds": 247 / 25})] and [x[3] for x in sampled] == [[2, 128, 850]] and len(p.native_audio) == 2)
    p, result, sampled, lines = mm_generate()
    checks["MiniMax Music 3 without a duration: the 60 s of the blueprint reach max_duration, 1500 frames"] = (
        not isinstance(result, Exception) and [x[0][4] for x in mm_calls("minimax_music3_text_encode")] == [60.0] and p.sd_model.forge_objects.clip.seen[0][3] == 1500 and sampled[0][3] == [1, 128, 5157])
    p.native_seconds = 12.3
    p, result, sampled, lines = mm_generate(p=p, duration=10.0, init_latent=torch.zeros([1, 128, 850]))
    checks["MiniMax Music 3 img2img and inpaint stop before the text encoder with the message of the audio families, and the request drops the seconds of the one before"] = (
        isinstance(result, NotImplementedError) and str(result) == "native pipeline not implemented yet for audio models (MiniMax Music 3, MiniMaxMusic3)" and sampled == [] and mm_spied == [] and p.native_seconds is None)
    stops = [mm_generate(duration=10.0, recipes={"minimax_music_encode": off}) for off in (None, False)]
    checks["MiniMax Music 3 encode cannot be turned off: null and false stop with an error before the text encoder runs"] = all(
        isinstance(result, ValueError) and str(result) == "recipe minimax_music_encode: encodes the prompt of MiniMax Music 3, it cannot be turned off"
        and sampled == [] and p.sd_model.forge_objects.clip.seen == [] for p, result, sampled, lines in stops)
    p, result, sampled, lines = mm_generate(seconds=12.3, recipes={"minimax_music_latent": {"seconds": 8.0}})
    checks["MiniMax Music 3 latent: seconds the request gives minimax_music_latent win over the seconds of the encode"] = (
        not isinstance(result, Exception) and mm_calls("empty_minimax_music3_latent_audio") == [((), {"batch_size": 1, "seconds": 8.0})] and p.native_seconds == 12.3 and sampled[0][3] == [1, 128, 689])
    p, result, sampled, lines = ace_generate(duration=10.0)
    checks["ACE-Step encode keeps its arguments: no seed or duration for TextEncodeAceStepAudio, no seconds from it, the duration of the request reaches ace_latent"] = (
        not isinstance(result, Exception) and [x[1:] for x in spied if x[0] == "text_encode_ace_step_audio"] == [((p.sd_model.forge_objects.clip, "pop, female vocals, acoustic guitar, upbeat, bright, 110 bpm", "", 1.0), {})]
        and p.native_seconds is None and [x[2] for x in spied if x[0] == "empty_ace_step_latent_audio"] == [{"batch_size": 1, "seconds": 10.0}])

    from modules_forge.comfy_recipes import yue2

    yue2_family = families.describe(by_name["YuE2"])
    checks["YuE2 hints: kind audio on its 1D latent without a size multiple, the literal route, the zero negative, the blueprint defaults without ABC planning, the latent and encode recipes, no roles and the YUE2 text encoder type"] = (
        yue2_family.kind == "audio" and yue2_family.latent["dimensions"] == 1 and yue2_family.size_multiple is None and yue2_family.text_route == "literal" and yue2_family.negative_cond == "zero"
        and yue2_family.clip_type == "YUE2" and yue2_family.defaults == {"steps": 32, "cfg": 1.0, "sampler": "dpm_2", "scheduler": "sgm_uniform", "duration": 120.0, "recipes": {"yue2_encode": {}}}
        and yue2_family.recipes == ("yue2_latent", "yue2_encode") and yue2_family.roles is None and yue2_family.preview is None and yue2_family.smoke_verified is False
        and native_pipeline.check(yue2_family, "DPM2", "SGM Uniform") is None and native_pipeline.sampler_name("DPM2") == "dpm_2" and native_pipeline.scheduler_name("SGM Uniform") == "sgm_uniform"
        and family_hints.RECIPES["yue2_latent"] == {"function": "yue2.empty_yue2_latent_audio", "applies_to": "audio_latent"}
        and family_hints.RECIPES["yue2_encode"] == {"function": "yue2.yue2_encode", "applies_to": "audio_encode", "infotext": "Audio encode recipe", "required": True, "choices": {"mode": ("full", "melody")}}
        and native_pipeline.audio_latent_recipe(yue2_family) == "yue2_latent" and native_pipeline.recipe("yue2_latent") is yue2.empty_yue2_latent_audio)

    class YuE2Toy(torch.nn.Module):
        dtype = torch.float32

        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.5))
            self.seen = []

        def forward(self, x, timestep, context, yue2_chunks, **kwargs):
            # the check of comfy.ldm.yue2.model.YuE2: the latent is as long as the music tokens of the encode
            if x.shape[-1] != yue2_chunks[-1][1]:
                raise ValueError("YuE2 latent duration must match the seconds output of YuE2 Text Encode.")
            self.seen.append((list(x.shape), list(context.shape), yue2_chunks))
            return x * self.scale + context.mean(dim=(1, 2)).reshape(-1, 1, 1)

    def yue2_unet():
        model = comfy.model_base.YuE2(by_name["YuE2"]({"disable_unet_model_creation": True}), device=torch.device("cpu"))
        model.diffusion_model = YuE2Toy()
        return comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))

    class YuE2Clip:
        # the language model of the toy stops 3 music tokens before max_tokens, 9000 by default as in the YuE2 tokenizer
        def __init__(self):
            self.seen = []

        def tokenize(self, text, **kwargs):
            self.seen.append((text, kwargs))
            return text, kwargs.get("max_tokens", 9000)

        def encode_from_tokens_scheduled(self, tokens):
            text, frames = tokens
            frames -= 3
            return [[torch.full([1, 2 * frames, 8], float(len(text))), {"pooled_output": None, "yue2_chunks": [(0, frames)], "yue2_frames": frames, "yue2_abc_ids": [], "yue2_truncated": False}]]

    yue2_decoded = []

    class ToyOobleck(torch.nn.Module):
        # the Oobleck VAE of YuE2 gives 1920 samples per latent frame at 48 kHz in stereo
        def __init__(self, **config):
            super().__init__()
            self.config = config
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def decode(self, latents):
            yue2_decoded.append(list(latents.shape))
            ramp = torch.linspace(-0.5, 0.5, latents.shape[-1] * 1920)
            return torch.stack([ramp, -ramp]).expand(latents.shape[0], 2, -1).clone()

    original_oobleck = comfy.sd.AudioOobleckVAE
    comfy.sd.AudioOobleckVAE = ToyOobleck
    try:
        yue2_vae = comfy.sd.VAE(sd={"decoder.layers.1.layers.0.beta": torch.zeros(1), "decoder.layers.6.layers.1.weight_v": torch.zeros(1)})
    finally:
        comfy.sd.AudioOobleckVAE = original_oobleck
    checks["YuE2 VAE: the Oobleck branch of comfy.sd.VAE for the YuE2 keys, 64 channels and strides of 1920 at 48000 Hz"] = (
        isinstance(yue2_vae.first_stage_model, ToyOobleck) and yue2_vae.first_stage_model.config.get("channels") == 64 and yue2_vae.first_stage_model.config.get("strides") == [2, 2, 4, 4, 5, 6]
        and yue2_vae.audio_sample_rate == 48000 and yue2_vae.upscale_ratio == 1920 and yue2_vae.latent_channels == 64 and yue2_vae.latent_dim == 1)
    yue2_spied, original_yue2 = [], {k: getattr(yue2, k) for k in ("yue2_generate_music", "empty_yue2_latent_audio")}
    style = "inspiring female uplifting pop airy vocal electronic bright vocal"

    def yue2_generate(prompts=(style,), negatives=None, p=None, **fields):
        if p is None:
            objects = types.SimpleNamespace(unet=yue2_unet(), clip=YuE2Clip(), vae=yue2_vae)
            p = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=yue2_family, forge_objects=objects), prompts=list(prompts), negative_prompts=list(negatives or [""] * len(prompts)),
                                      seeds=[12345 + i for i in range(len(prompts))], steps=2, cfg_scale=1.0, sampler_name="DPM2", scheduler="SGM Uniform", batch_size=len(prompts),
                                      width=512, height=512, scripts=None, extra_generation_params={}, recipes=None, shift=None, frames=None, is_api=True, duration=None, lyrics="")
        for key, value in fields.items():
            setattr(p, key, value)
        sampled, original_native = [], sampling_host.sample_native

        def spy_native(unet, positive, negative, latent, **kwargs):
            sampled.append((unet, positive, negative, list(latent.shape), kwargs.get("downscale_ratio_temporal")))
            return original_native(unet, positive, negative, latent, **kwargs)

        def spy(key):
            def run(*args, **kwargs):
                yue2_spied.append((key, args, kwargs))
                return original_yue2[key](*args, **kwargs)
            return run

        yue2_spied.clear()
        yue2_decoded.clear()
        sampling_host.sample_native = spy_native
        for key in original_yue2:
            setattr(yue2, key, spy(key))
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                result = native_pipeline.generate(p)
        except (ValueError, NotImplementedError) as e:
            result = e
        finally:
            sampling_host.sample_native = original_native
            for key, value in original_yue2.items():
                setattr(yue2, key, value)
        return p, result, sampled, [x for x in out.getvalue().splitlines() if x.startswith("Notice")]

    def yue2_calls(key):
        return [x[1:] for x in yue2_spied if x[0] == key]

    def lm_args(lyrics="", seed=12345, max_tokens=250, cot="off", abc="", cfg_scale=1.01):
        return {"lyrics": lyrics, "cot": cot, "seed": seed, "abc": abc, "max_tokens": max_tokens, "temperature": 1.0, "top_p": 0.95, "top_k": 100, "repetition_penalty": 1.2, "cfg_scale": cfg_scale}

    yue2_lyrics = "[verse]\nWalking down the empty street tonight\nStars above are shining bright\n\n[chorus]\nWe are young and we are free\nSinging out in harmony"
    case_recipes = {"yue2_encode": {"temperature": 1.0, "top_p": 0.95, "top_k": 100, "repetition_penalty": 1.2}}
    p, result, sampled, lines = yue2_generate(lyrics=yue2_lyrics, duration=10.0, recipes=case_recipes)
    unet, positive, negative, shape, temporal = sampled[0] if sampled else (None,) * 5
    clip = p.sd_model.forge_objects.clip
    toy = p.sd_model.forge_objects.unet.model.diffusion_model
    checks["YuE2 encode: the lyrics case reaches YuE2GenerateMusic with the prompt as style, the lyrics, seed = the seed of the request, mode full, max_duration 10, the sampling arguments of the case, abc empty and cfg_scale None, the text encoder runs once"] = (
        not isinstance(result, Exception) and yue2_calls("yue2_generate_music") == [((clip, style, yue2_lyrics, 12345, "full", 10.0, 1.0, 0.95, 100, 1.2, "", None), {})]
        and len(positive) == 1 and positive[0][1]["yue2_frames"] == 247 and positive[0][1]["yue2_chunks"] == [(0, 247)])
    checks["YuE2 encode: the copy of the node turns the empty ABC into the off mode with its cfg_scale 1.01, and asks the language model for 250 music tokens"] = clip.seen == [(style, lm_args(yue2_lyrics))]
    checks["YuE2 latent: the 9.88 s of the 247 music tokens reach EmptyYuE2LatentAudio instead of the 10 s of the request, [1, 64, 247] with its temporal ratio 1920 reaches the sampling, the model and the VAE"] = (
        yue2_calls("empty_yue2_latent_audio") == [((), {"batch_size": 1, "seconds": 247 / 25})] and p.native_seconds == 247 / 25 and p.native_duration == 247 / 25
        and shape == [1, 64, 247] and temporal == 1920 and yue2_decoded == [[1, 64, 247]] and len(toy.seen) > 0 and all(x[0][1:] == [64, 247] and x[2] == [(0, 247)] for x in toy.seen))
    zeroed = audio_recipes.zero_out(positive) if positive else None
    checks["YuE2 negative: ConditioningZeroOut of the encoded prompt, the music token chunks kept, CFG 1 runs the model on the positive alone"] = (
        negative is not None and len(negative) == 1 and torch.equal(negative[0][0], torch.zeros_like(positive[0][0])) and torch.equal(negative[0][0], zeroed[0][0])
        and negative[0][1]["yue2_chunks"] == [(0, 247)] and negative[0][1]["yue2_frames"] == 247 and all(x[1] == [1, 494, 8] for x in toy.seen))
    native_audio = getattr(p, "native_audio", None) or []
    info = dict(p.extra_generation_params, **native_pipeline.infotext(p))
    line = ", ".join(f"{k}: {infotext_utils.quote(v)}" for k, v in info.items() if v is not None)
    parsed = infotext_utils.parse_generation_parameters(f"{style}\n{line}")
    checks["YuE2 decode and infotext: [C, T] float32 at 48000 Hz from VAEDecodeAudio on the Oobleck VAE, Family YuE2, Duration 10.0, Audio duration 9.88 s, Lyrics, the encode recipe without arguments at the node values, and it pastes back"] = (
        len(native_audio) == 1 and list(native_audio[0].shape) == [2, 247 * 1920] and native_audio[0].dtype == torch.float32 and p.native_sample_rate == 48000 and list(result[0].shape) == [3, 256, 1024]
        and info["Family"] == "YuE2" and info["Sampling mode"] == "native" and info["Size"] is None and info["Duration"] == 10.0 and info["Audio duration"] == "9.88 s" and info["Sample rate"] == 48000
        and info["Audio encode recipe"] == "yue2_encode" and "Audio encode recipe arguments" not in info and "\n" not in line and parsed.get("Lyrics") == yue2_lyrics
        and native_pipeline.pasted_recipes(parsed) == {"yue2_encode": {}} and lines == [])

    abc = "X:1\nL:1/8\nK:C\nCDEF GABc|"
    p, result, sampled, lines = yue2_generate(p=p, lyrics="", recipes={"yue2_encode": {"mode": "melody", "abc": abc, "temperature": 0.8}})
    info = dict(p.extra_generation_params, **native_pipeline.infotext(p))
    line = ", ".join(f"{k}: {infotext_utils.quote(v)}" for k, v in info.items() if v is not None)
    parsed = infotext_utils.parse_generation_parameters(f"{style}\n{line}")
    checks["YuE2 request with ABC: mode melody and the ABC text reach the node, cfg_scale None gives its 1.0, arguments off the defaults go to the infotext on one line and paste back"] = (
        not isinstance(result, Exception) and [x[0][4:] for x in yue2_calls("yue2_generate_music")] == [("melody", 10.0, 0.8, 0.95, 100, 1.2, abc, None)]
        and p.sd_model.forge_objects.clip.seen[-1] == (style, dict(lm_args(cot="melody", abc=abc, cfg_scale=1.0), temperature=0.8))
        and p.extra_generation_params.get("Audio encode recipe arguments") == json.dumps({"mode": "melody", "abc": abc, "temperature": 0.8}) and "\n" not in line
        and native_pipeline.pasted_recipes(parsed) == {"yue2_encode": {"mode": "melody", "abc": abc, "temperature": 0.8}})

    p, result, sampled, lines = yue2_generate(negatives=["low quality, noise"], duration=10.0, recipes=case_recipes)
    negative = sampled[0][2] if sampled else None
    checks["YuE2 style case: no lyrics, the negative prompt ignored with a notice and No effect on this family, the text encoder never sees it"] = (
        not isinstance(result, Exception) and p.sd_model.forge_objects.clip.seen == [(style, lm_args())] and native_pipeline.infotext(p)["Lyrics"] is None
        and lines == ["Notice: YuE2 takes the zeroed prompt as its negative: the negative prompt is ignored"] and p.extra_generation_params.get("No effect on this family") == "Negative prompt"
        and torch.equal(negative[0][0], torch.zeros([1, 494, 8])))
    p, result, sampled, lines = yue2_generate(prompts=(style, style), duration=10.0)
    checks["YuE2 batch of 2 equal prompts: one encode for the batch with the seed of the request, the latent [2, 64, 247]"] = (
        not isinstance(result, Exception) and p.seeds == [12345, 12346] and p.sd_model.forge_objects.clip.seen == [(style, lm_args())]
        and yue2_calls("empty_yue2_latent_audio") == [((), {"batch_size": 2, "seconds": 247 / 25})] and [x[3] for x in sampled] == [[2, 64, 247]] and len(p.native_audio) == 2)
    p, result, sampled, lines = yue2_generate()
    checks["YuE2 without a duration: the 120 s of the blueprint reach max_duration, 3000 music tokens"] = (
        not isinstance(result, Exception) and [x[0][5] for x in yue2_calls("yue2_generate_music")] == [120.0] and p.sd_model.forge_objects.clip.seen[0][1]["max_tokens"] == 3000 and sampled[0][3] == [1, 64, 2997])
    p.native_seconds = 9.88
    p, result, sampled, lines = yue2_generate(p=p, duration=10.0, init_latent=torch.zeros([1, 64, 247]))
    checks["YuE2 img2img and inpaint stop before the text encoder with the message of the audio families, and the request drops the seconds of the one before"] = (
        isinstance(result, NotImplementedError) and str(result) == "native pipeline not implemented yet for audio models (YuE2, YuE2)" and sampled == [] and yue2_spied == [] and p.native_seconds is None)
    stops = [yue2_generate(duration=10.0, recipes={"yue2_encode": off}) for off in (None, False)]
    checks["YuE2 encode cannot be turned off: null and false stop with an error before the text encoder runs"] = all(
        isinstance(result, ValueError) and str(result) == "recipe yue2_encode: encodes the prompt of YuE2, it cannot be turned off"
        and sampled == [] and p.sd_model.forge_objects.clip.seen == [] for p, result, sampled, lines in stops)
    p, result, sampled, lines = yue2_generate(duration=10.0, recipes={"yue2_encode": {"mode": "verse"}})
    checks["YuE2 encode: mode takes full or melody, as the node, and stops before the text encoder runs"] = (
        isinstance(result, ValueError) and str(result) == "recipe yue2_encode: mode takes one of full, melody, not 'verse'" and p.sd_model.forge_objects.clip.seen == [] and sampled == [])

    af_family = families.describe(by_name["AceMusicFlash"])
    checks["ACE Music v1 Flash hints: kind audio, literal route, zero negative, blueprint defaults with AB3, recipes and sampler checks"] = (
        af_family.kind == "audio" and af_family.latent["dimensions"] == 1 and af_family.size_multiple is None and af_family.text_route == "literal" and af_family.negative_cond == "zero"
        and af_family.clip_type is None and af_family.defaults == {"steps": 15, "cfg": 1.0, "sampler": "ab3", "scheduler": "simple", "duration": 60.0, "recipes": {"ace_flash_encode": {}}}
        and af_family.recipes == ("ace_flash_latent", "ace_flash_encode") and af_family.roles is None and af_family.smoke_verified is False
        and "AB3" in native_pipeline.samplers() and "CFG++ UD10 AB" in native_pipeline.samplers()
        and native_pipeline.check(af_family, "AB3", "Simple") is None and native_pipeline.sampler_name("AB3") == "ab3" and native_pipeline.sampler_name("CFG++ UD10 AB") == "cfgpp_ud10_ab"
        and family_hints.RECIPES["ace_flash_latent"] == {"function": "ace.empty_ace_music_flash_latent_audio", "applies_to": "audio_latent"}
        and family_hints.RECIPES["ace_flash_encode"] == {"function": "ace.ace_flash_encode", "applies_to": "audio_encode", "infotext": "Audio encode recipe", "required": True}
        and native_pipeline.audio_latent_recipe(af_family) == "ace_flash_latent" and native_pipeline.recipe("ace_flash_latent") is ace.empty_ace_music_flash_latent_audio)

    class AceFlashToy(torch.nn.Module):
        dtype = torch.float32

        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.5))
            self.seen = []

        def prepare(self, prompt, lyrics, codes, frames):
            return prompt, torch.zeros([prompt.shape[0], frames, 8], dtype=prompt.dtype), torch.zeros([prompt.shape[0], frames, 8], dtype=prompt.dtype)

        def forward(self, x, timestep, context, fixed, music, **kwargs):
            self.seen.append((list(x.shape), list(context.shape), list(fixed.shape)))
            return x * self.scale + context.mean(dim=(1, 2)).reshape(-1, 1, 1)

    def af_unet():
        model = comfy.model_base.AceMusicFlash(by_name["AceMusicFlash"]({"disable_unet_model_creation": True}), device=torch.device("cpu"))
        model.diffusion_model = AceFlashToy()
        return comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))

    class AceFlashClip:
        def __init__(self):
            self.seen = []

        def tokenize(self, text, **kwargs):
            self.seen.append((text, kwargs))
            return text, max(1, round(kwargs.get("duration", 60.0) * 25)) - 5

        def encode_from_tokens_scheduled(self, tokens):
            text, frames = tokens
            return [[torch.full([1, 4, 8], float(len(text))), {
                "pooled_output": None,
                "lyrics": torch.full([1, 6, 8], 1.0),
                "audio_codes": torch.arange(frames, dtype=torch.long).unsqueeze(0),
            }]]

    af_decoded = []

    class ToyFlashDecoder(torch.nn.Module):
        def __init__(self, operations):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def decode(self, latents):
            af_decoded.append(list(latents.shape))
            ramp = torch.linspace(-0.5, 0.5, latents.shape[-1] * 1920)
            return torch.stack([ramp, -ramp]).expand(latents.shape[0], 2, -1).clone()

    import comfy.ldm.ace.music_flash_decoder as ace_flash_decoder_mod
    original_flash_dec = ace_flash_decoder_mod.AceMusicFlashDecoder
    ace_flash_decoder_mod.AceMusicFlashDecoder = ToyFlashDecoder
    try:
        af_vae = comfy.sd.VAE(sd={"bottleneck_block.act.inverse_beta": torch.zeros(1), "pre_split_block.transposed_conv.weight": torch.zeros(1)})
    finally:
        ace_flash_decoder_mod.AceMusicFlashDecoder = original_flash_dec
    checks["ACE Music v1 Flash VAE: spectral decoder branch of comfy.sd.VAE with 128 channels and stride 1920 at 48000 Hz"] = (
        isinstance(af_vae.first_stage_model, ToyFlashDecoder)
        and af_vae.audio_sample_rate == 48000 and af_vae.upscale_ratio == 1920 and af_vae.latent_channels == 128 and af_vae.latent_dim == 1)

    af_spied, original_af = [], {k: getattr(ace, k) for k in ("text_encode_ace_music_flash", "empty_ace_music_flash_latent_audio")}
    af_caption = "Bright anime pop rock opening, 172 BPM, female lead vocal"
    af_lyrics = "[Verse]\nLights on the screen\n[Chorus]\nNodes turning into music"

    def af_generate(prompts=(af_caption,), negatives=None, p=None, **fields):
        if p is None:
            objects = types.SimpleNamespace(unet=af_unet(), clip=AceFlashClip(), vae=af_vae)
            p = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=af_family, forge_objects=objects), prompts=list(prompts), negative_prompts=list(negatives or [""] * len(prompts)),
                                      seeds=[12345 + i for i in range(len(prompts))], steps=3, cfg_scale=1.0, sampler_name="AB3", scheduler="Simple", batch_size=len(prompts),
                                      width=512, height=512, scripts=None, extra_generation_params={}, recipes=None, shift=None, frames=None, is_api=True, duration=None, lyrics="")
        for key, value in fields.items():
            setattr(p, key, value)
        sampled, original_native = [], sampling_host.sample_native

        def spy_native(unet, positive, negative, latent, **kwargs):
            sampled.append((unet, positive, negative, list(latent.shape), kwargs.get("downscale_ratio_temporal"), kwargs.get("sampler")))
            return original_native(unet, positive, negative, latent, **kwargs)

        def spy(key):
            def run(*args, **kwargs):
                af_spied.append((key, args, kwargs))
                return original_af[key](*args, **kwargs)
            return run

        af_spied.clear()
        af_decoded.clear()
        sampling_host.sample_native = spy_native
        for key in original_af:
            setattr(ace, key, spy(key))
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                result = native_pipeline.generate(p)
        except (ValueError, NotImplementedError) as e:
            result = e
        finally:
            sampling_host.sample_native = original_native
            for key, value in original_af.items():
                setattr(ace, key, value)
        return p, result, sampled, [x for x in out.getvalue().splitlines() if x.startswith("Notice")]

    p, result, sampled, lines = af_generate(lyrics=af_lyrics, duration=10.0)
    unet, positive, negative, shape, temporal, used_sampler = sampled[0] if sampled else (None,) * 6
    clip = p.sd_model.forge_objects.clip
    toy = p.sd_model.forge_objects.unet.model.diffusion_model
    native_audio = getattr(p, "native_audio", None) or []
    info = dict(p.extra_generation_params, **native_pipeline.infotext(p))
    line = ", ".join(f"{k}: {infotext_utils.quote(v)}" for k, v in info.items() if v is not None)
    parsed = infotext_utils.parse_generation_parameters(f"{af_caption}\n{line}")
    checks["ACE Music v1 Flash end-to-end CPU: AB3 sampling, [1, 128, 245] latent at 1920 ratio, zeroed negative, 48 kHz audio and infotext"] = (
        not isinstance(result, Exception) and used_sampler == "ab3"
        and shape == [1, 128, 245] and temporal == 1920 and af_decoded == [[1, 128, 245]]
        and len(toy.seen) > 0 and all(x[0] == [1, 128, 245] for x in toy.seen)
        and negative is not None and torch.equal(negative[0][0], torch.zeros_like(positive[0][0]))
        and torch.equal(negative[0][1]["audio_codes"], positive[0][1]["audio_codes"])
        and len(native_audio) == 1 and list(native_audio[0].shape) == [2, 245 * 1920] and p.native_sample_rate == 48000
        and info["Family"] == "AceMusicFlash" and info["Audio duration"] == "9.80 s" and info["Sample rate"] == 48000
        and info["Audio encode recipe"] == "ace_flash_encode" and "Audio encode recipe arguments" not in info
        and native_pipeline.pasted_recipes(parsed) == {"ace_flash_encode": {}} and lines == [])

    p, result, sampled, lines = af_generate(p=p, lyrics="", duration=10.0, recipes={"ace_flash_encode": {"use_abc": True, "plan": "bpm: 172", "loop_depth": 4}})
    info = dict(p.extra_generation_params, **native_pipeline.infotext(p))
    line = ", ".join(f"{k}: {infotext_utils.quote(v)}" for k, v in info.items() if v is not None)
    parsed = infotext_utils.parse_generation_parameters(f"{af_caption}\n{line}")
    checks["ACE Music v1 Flash custom recipe: use_abc, supplied YAML plan and loop_depth reach clip.tokenize and round-trip in infotext"] = (
        not isinstance(result, Exception)
        and clip.seen[-1][1]["use_abc"] is True and clip.seen[-1][1]["plan"] == "bpm: 172" and clip.seen[-1][1]["loop_depth"] == 4
        and native_pipeline.pasted_recipes(parsed) == {"ace_flash_encode": {"use_abc": True, "plan": "bpm: 172", "loop_depth": 4}})

    p, result, sampled, lines = af_generate(duration=10.0, init_latent=torch.zeros([1, 128, 245]))
    af_stops = [af_generate(duration=10.0, recipes={"ace_flash_encode": off}) for off in (None, False)]
    checks["ACE Music v1 Flash guards: img2img stops cleanly and ace_flash_encode cannot be turned off"] = (
        isinstance(result, NotImplementedError) and str(result) == "native pipeline not implemented yet for audio models (ACE Music v1 Flash, AceMusicFlash)"
        and sampled == []
        and all(isinstance(r, ValueError) and str(r) == "recipe ace_flash_encode: encodes the prompt of ACE Music v1 Flash, it cannot be turned off" and s == [] for _, r, s, _ in af_stops))

    # Native seamless tiling (p.tiling -> DiT seamless_tiling + cloned VAE seamless_tiling + apply_circular_forge isolation)
    import comfy.ldm.moss_image.model
    import comfy.ldm.krea2.model
    import comfy.ldm.cosmos.predict2
    from modules_forge import forge_util

    class _SeamlessToyDM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dtype = torch.float32
            self.conv = torch.nn.Conv2d(4, 4, 3, padding=1)

        def forward(self, x, timestep, context=None, transformer_options={}, **kwargs):
            self.last_tiling = transformer_options.get("seamless_tiling")
            return x * 0.0

    class _PlainToyDM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dtype = torch.float32
            self.conv = torch.nn.Conv2d(4, 4, 3, padding=1)

        def forward(self, x, timestep, context=None, transformer_options={}, **kwargs):
            return x * 0.0

    class _CloneableLatentVAE(LatentVAE):
        def __init__(self):
            super().__init__()
            self.tiling_calls = []
            self.seamless_tiling = (False, False)
            self.first_stage_model = torch.nn.Conv2d(3, 3, 3, padding=1)

        def clone(self):
            c = _CloneableLatentVAE()
            c.calls = self.calls
            c.tiling_calls = self.tiling_calls
            c.seamless_tiling = self.seamless_tiling
            c.first_stage_model = self.first_stage_model
            return c

        def encode(self, pixels):
            self.tiling_calls.append(("encode", self.seamless_tiling))
            return super().encode(pixels)

        def decode(self, latent):
            self.tiling_calls.append(("decode", self.seamless_tiling))
            return super().decode(latent)

    checks["supports_tiling detects upstream seamless DiTs without hardcoded family lists and excludes non-seamless DiTs and audio"] = (
        native_pipeline._dm_supports_seamless_tiling(comfy.ldm.moss_image.model.MOSSImage.__new__(comfy.ldm.moss_image.model.MOSSImage))
        and native_pipeline._dm_supports_seamless_tiling(comfy.ldm.krea2.model.SingleStreamDiT.__new__(comfy.ldm.krea2.model.SingleStreamDiT))
        and not native_pipeline._dm_supports_seamless_tiling(comfy.ldm.cosmos.predict2.MiniTrainDIT.__new__(comfy.ldm.cosmos.predict2.MiniTrainDIT))
        and not native_pipeline.supports_tiling(af_family, types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=_SeamlessToyDM())))
    )

    native_dit_holder = types.SimpleNamespace(
        family=dataclasses.replace(family["MOSSImage"], arch="dit"),
        tiling_enabled=False,
        model=types.SimpleNamespace(diffusion_model=_SeamlessToyDM()),
        first_stage_model=torch.nn.Conv2d(3, 3, 3, padding=1),
    )
    forge_util.apply_circular_forge(native_dit_holder, True)
    native_unet_holder = types.SimpleNamespace(
        family=dataclasses.replace(families.describe(by_name["SD21UnclipL"]), arch="unet"),
        tiling_enabled=False,
        model=types.SimpleNamespace(diffusion_model=_PlainToyDM()),
        first_stage_model=torch.nn.Conv2d(3, 3, 3, padding=1),
    )
    forge_util.apply_circular_forge(native_unet_holder, True)
    checks["apply_circular_forge leaves DiT and native VAE Conv2d padding_mode untouched and toggles only native UNet diffusion_model"] = (
        native_dit_holder.tiling_enabled is False
        and native_dit_holder.model.diffusion_model.conv.padding_mode == "zeros"
        and native_dit_holder.first_stage_model.padding_mode == "zeros"
        and native_unet_holder.tiling_enabled is True
        and native_unet_holder.model.diffusion_model.conv.padding_mode == "circular"
        and native_unet_holder.first_stage_model.padding_mode == "zeros"
    )
    forge_util.apply_circular_forge(native_unet_holder, False)
    checks["apply_circular_forge restores native UNet Conv2d padding_mode back to zeros when tiling is disabled"] = (
        native_unet_holder.tiling_enabled is False
        and native_unet_holder.model.diffusion_model.conv.padding_mode == "zeros"
    )

    tile_dm = _SeamlessToyDM()
    tile_base_unet = cpu_unet("Krea2", comfy.model_base.ModelType.FLUX)
    tile_base_unet.model.diffusion_model = tile_dm
    tile_base_vae = _CloneableLatentVAE()
    p_tiled = hires_p("Krea2", 48, 48, "None", tiling=True)
    p_tiled.sd_model.forge_objects.unet = tile_base_unet
    p_tiled.sd_model.forge_objects.vae = tile_base_vae
    p_tiled.sd_model.sd_checkpoint_info = types.SimpleNamespace(filename="/x/krea2_turbo_bf16.safetensors")
    sampled_unets = []
    orig_sample_native = sampling_host.sample_native

    def _capture_tiled_unet(u, *a, **kw):
        sampled_unets.append(u.model_options.get("transformer_options", {}).get("seamless_tiling"))
        return torch.zeros_like(a[2])

    sampling_host.sample_native = _capture_tiled_unet
    try:
        native_pipeline.generate(p_tiled)
        p_untiled = toy_p(["cat"], name="Krea2", tiling=False)
        p_untiled.sd_model.forge_objects.unet = tile_base_unet
        p_untiled.sd_model.forge_objects.vae = tile_base_vae
        p_untiled.sd_model.sd_checkpoint_info = types.SimpleNamespace(filename="/x/krea2_turbo_bf16.safetensors")
        native_pipeline.generate(p_untiled)
    finally:
        sampling_host.sample_native = orig_sample_native

    checks["p.tiling wires seamless_tiling=(True, True) to cloned DiT and cloned VAE across base+hires without mutating base objects"] = (
        sampled_unets == [(True, True), (True, True), None]
        and tile_base_unet.model_options.get("transformer_options", {}).get("seamless_tiling") is None
        and tile_base_vae.seamless_tiling == (False, False)
        and tile_base_vae.tiling_calls == [
            ("decode", (True, True)),
            ("encode", (True, True)),
            ("decode", (True, True)),
            ("decode", (False, False)),
        ]
    )

    p_unsupported = toy_p(["cat"], name="Anima", tiling=True)
    p_unsupported.sd_model.forge_objects.vae = _CloneableLatentVAE()
    _, _, unsup_lines = toy_generate(p_unsupported)
    p_audio_tile, _, _, audio_tile_lines = af_generate(lyrics=af_lyrics, duration=10.0, tiling=True)
    checks["p.tiling on unsupported DiTs and audio families skips cleanly with Notice and No effect on this family"] = (
        "Notice: Anima does not support seamless tiling: tiling does not apply" in unsup_lines
        and p_unsupported.extra_generation_params.get("No effect on this family") == "Tiling"
        and p_unsupported.extra_generation_params.get("Tiling", "missing") is None
        and p_unsupported.sd_model.forge_objects.vae.tiling_calls == [("decode", (False, False))]
        and audio_tile_lines == ["Notice: ACE Music v1 Flash makes audio: tiling does not apply"]
        and p_audio_tile.extra_generation_params.get("No effect on this family") == "Tiling"
        and p_audio_tile.extra_generation_params.get("Tiling", "missing") is None
    )

    # nativas#3: subseeds + subseed_strength across 4D image, 5D video, 3D audio, NestedTensor, sample_stages (stage 0 only), and native_pipeline paths
    import comfy.nested_tensor
    import comfy.sample

    lat_shapes = {
        "image_4d": torch.zeros((2, 4, 8, 8)),
        "video_5d": torch.zeros((2, 16, 3, 4, 4)),
        "audio_3d": torch.zeros((2, 64, 12)),
        "nested_av": comfy.nested_tensor.NestedTensor([torch.zeros((2, 128, 2, 2, 2)), torch.zeros((2, 8, 5, 4))]),
    }

    def equal_latents(a, b):
        if getattr(a, "is_nested", False) or getattr(b, "is_nested", False):
            return getattr(a, "is_nested", False) and getattr(b, "is_nested", False) and all(torch.equal(x, y) for x, y in zip(a.unbind(), b.unbind()))
        return torch.equal(a, b)

    def slice_row(lat, idx):
        if getattr(lat, "is_nested", False):
            return comfy.nested_tensor.NestedTensor([t[idx:idx + 1] for t in lat.unbind()])
        return lat[idx:idx + 1]

    slerp_ok = True
    for name_lat, lat in lat_shapes.items():
        base_n = sampling_host.prepare_batch_noise(lat, 100, [100, 100])
        zero_n = sampling_host.prepare_batch_noise(lat, 100, [100, 100], subseeds=[200, 201], subseed_strength=0.0)
        one_n = sampling_host.prepare_batch_noise(lat, 100, [100, 100], subseeds=[200, 201], subseed_strength=1.0)
        sub_ref = sampling_host.prepare_batch_noise(lat, 200, [200, 201])
        mix_n = sampling_host.prepare_batch_noise(lat, 100, [100, 100], subseeds=[200, 201], subseed_strength=0.35)
        s0_mix = sampling_host.prepare_batch_noise(slice_row(lat, 0), 100, [100], subseeds=[200], subseed_strength=0.35)
        s1_mix = sampling_host.prepare_batch_noise(slice_row(lat, 1), 100, [100], subseeds=[201], subseed_strength=0.35)
        if (
            not equal_latents(base_n, zero_n)
            or not equal_latents(one_n, sub_ref)
            or equal_latents(slice_row(mix_n, 0), slice_row(mix_n, 1))
            or not equal_latents(slice_row(mix_n, 0), s0_mix)
            or not equal_latents(slice_row(mix_n, 1), s1_mix)
        ):
            slerp_ok = False

    low_t = torch.randn((1, 4, 4, 4), dtype=torch.bfloat16)
    slerp_near = sampling_host._slerp_noise(0.4, low_t, low_t)
    slerp_anti = sampling_host._slerp_noise(0.4, low_t, -low_t)
    slerp_zero = sampling_host._slerp_noise(0.4, torch.zeros((1, 64, 8), dtype=torch.float16), torch.randn((1, 64, 8), dtype=torch.float16))
    slerp_edge_ok = (
        slerp_near.dtype == torch.bfloat16 and slerp_near.shape == low_t.shape and torch.isfinite(slerp_near).all().item()
        and slerp_anti.dtype == torch.bfloat16 and torch.isfinite(slerp_anti).all().item()
        and slerp_zero.dtype == torch.float16 and slerp_zero.shape == (1, 64, 8) and torch.isfinite(slerp_zero).all().item()
    )

    stage_seen = []
    orig_sn_n3 = sampling_host.sample_native

    def spy_sn_n3(u, pos, neg, lat, **kw):
        stage_seen.append((kw.get("subseeds"), kw.get("subseed_strength")))
        return lat

    sampling_host.sample_native = spy_sn_n3
    try:
        dummy_s = sampling_host.Stage(None, None, None, 1.0, "euler", torch.tensor([1.0, 0.5, 0.0]))
        sampling_host.sample_stages([dummy_s, dummy_s], torch.zeros((2, 4, 4, 4)), seed=100, seeds=[100, 100], subseeds=[200, 201], subseed_strength=0.4)
    finally:
        sampling_host.sample_native = orig_sn_n3

    # Threading through native_pipeline: single-prompt B=2 (sample), multi-prompt parallel (sample_parallel_batch), sequential sub_batch, and hires
    noises_captured, decoded_latents = [], []
    orig_sn_np = sampling_host.sample_native
    orig_dec_np = native_pipeline.decode

    def grab_noise_sn(u, pos, neg, lat, **kw):
        noises_captured.append((kw.get("seed"), kw.get("seeds"), kw.get("subseeds"), kw.get("subseed_strength"), kw.get("noise")))
        return orig_sn_np(u, pos, neg, lat, **kw)

    def grab_dec_lat(vae_obj, samples_in, tiled=None):
        decoded_latents.append(samples_in.clone())
        return orig_dec_np(vae_obj, samples_in, tiled)

    sampling_host.sample_native = grab_noise_sn
    native_pipeline.decode = grab_dec_lat
    try:
        # 1. Single prompt B=2 with identical seeds, subseed_strength=0.35 -> distinct rows matching standalone
        decoded_latents.clear()
        p_n3_single = toy_p(["cat", "cat"], name="Anima", seeds=[100, 100], subseeds=[200, 201], subseed_strength=0.35)
        toy_generate(p_n3_single)
        lat_n3_single = torch.cat(decoded_latents, dim=0)
        decoded_latents.clear()
        p_n3_s0 = toy_p(["cat"], name="Anima", seeds=[100], subseeds=[200], subseed_strength=0.35)
        toy_generate(p_n3_s0)
        lat_n3_s0 = torch.cat(decoded_latents, dim=0)
        decoded_latents.clear()
        p_n3_s1 = toy_p(["cat"], name="Anima", seeds=[100], subseeds=[201], subseed_strength=0.35)
        toy_generate(p_n3_s1)
        lat_n3_s1 = torch.cat(decoded_latents, dim=0)
        # 2. Multi-prompt B=2 parallel batch
        decoded_latents.clear()
        p_n3_par = toy_p(["cat", "dog"], name="Anima", seeds=[100, 100], subseeds=[200, 201], subseed_strength=0.35)
        toy_generate(p_n3_par)
        lat_n3_par = torch.cat(decoded_latents, dim=0)
        # 3. Multi-prompt B=2 sequential sub_batch fallback (prompt editing forces sub_batch)
        decoded_latents.clear()
        p_n3_seq = toy_p(["[cat:fox:0.5]", "dog"], name="Anima", seeds=[100, 100], subseeds=[200, 201], subseed_strength=0.35)
        toy_generate(p_n3_seq)
        lat_n3_seq = torch.cat(decoded_latents, dim=0)
        # 4. Hires pass threads subseeds/subseed_strength
        p_n3_hr = hires_p("Anima", 48, 48, seeds=[100], subseeds=[200], subseed_strength=0.4)
        noises_captured.clear()
        toy_generate(p_n3_hr)
        hr_calls = [(s, subs, strg) for _, s, subs, strg, _ in noises_captured]
    finally:
        sampling_host.sample_native = orig_sn_np
        native_pipeline.decode = orig_dec_np

    checks["nativas#3: subseeds/subseed_strength slerp across 4D/5D/3D/NestedTensor, stage-0-only sample_stages, and native_pipeline sample/parallel/sub_batch/hires/staged"] = (
        slerp_ok
        and slerp_edge_ok
        and stage_seen == [([200, 201], 0.4), (None, 0.0)]
        and not torch.equal(lat_n3_single[0], lat_n3_single[1])
        and torch.allclose(lat_n3_single[0], lat_n3_s0[0], atol=1e-6)
        and torch.allclose(lat_n3_single[1], lat_n3_s1[0], atol=1e-6)
        and not torch.equal(lat_n3_par[0], lat_n3_par[1])
        and not torch.equal(lat_n3_seq[0], lat_n3_seq[1])
        and hr_calls == [([100], [200], 0.4), ([100], [200], 0.4)]
        and st_n3_err is None
        and n3_st_calls == [([200], 0.5), (None, 0.0)]
    )

    # nativas#7: 2-prompt audio batch (len(groups) == 2) passes per-group seeds and handles distinct per-group seconds without clobbering p.native_seconds or crashing on torch.cat
    n7_sec_map = {"first quiet song": 5.0, "second louder song": 8.0}
    orig_mm_enc_n7, orig_mm_lat_n7 = minimax_music.minimax_music3_text_encode, minimax_music.empty_minimax_music3_latent_audio
    n7_encode_calls, n7_latent_calls, n7_sample_shapes = [], [], []

    def spy_mm_enc_n7(clip, caption, lyrics, seed, max_duration, cfg_scale, top_k):
        n7_encode_calls.append((caption, seed))
        cond, _ = orig_mm_enc_n7(clip, caption, lyrics, seed, max_duration, cfg_scale, top_k)
        return cond, n7_sec_map[caption]

    def spy_mm_lat_n7(seconds, batch_size):
        n7_latent_calls.append((seconds, batch_size))
        return orig_mm_lat_n7(seconds, batch_size)

    orig_sn_n7 = sampling_host.sample_native

    def spy_sn_n7(unet, pos, neg, lat, **kw):
        n7_sample_shapes.append((list(lat.shape), kw.get("seed"), p_n7.native_duration))
        return orig_sn_n7(unet, pos, neg, lat, **kw)

    objects_n7 = types.SimpleNamespace(unet=mm_unet(), clip=MiniMaxClip(), vae=mm_vae)
    p_n7 = types.SimpleNamespace(
        sd_model=types.SimpleNamespace(family=mm_route, forge_objects=objects_n7),
        prompts=["first quiet song", "second louder song"],
        negative_prompts=["", ""],
        seeds=[55501, 55502],
        steps=2,
        cfg_scale=1.7,
        sampler_name="Euler",
        scheduler="Simple",
        batch_size=2,
        width=512,
        height=512,
        scripts=None,
        extra_generation_params={},
        recipes=None,
        shift=None,
        frames=None,
        is_api=True,
        duration=10.0,
        lyrics="",
    )
    mm_decoded.clear()
    minimax_music.minimax_music3_text_encode = spy_mm_enc_n7
    minimax_music.empty_minimax_music3_latent_audio = spy_mm_lat_n7
    sampling_host.sample_native = spy_sn_n7
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            n7_out = native_pipeline.generate(p_n7)
    finally:
        minimax_music.minimax_music3_text_encode = orig_mm_enc_n7
        minimax_music.empty_minimax_music3_latent_audio = orig_mm_lat_n7
        sampling_host.sample_native = orig_sn_n7

    checks["nativas#7: 2-prompt audio batch passes per-group seeds and handles distinct per-group seconds without overwriting p.native_seconds or torch.cat crash"] = (
        n7_encode_calls == [("first quiet song", 55501), ("second louder song", 55502)]
        and p_n7.native_seconds is None
        and n7_latent_calls == [(5.0, 1), (8.0, 1)]
        and n7_sample_shapes == [([1, 128, 430], 55501, 5.0), ([1, 128, 689], 55502, 8.0)]
        and mm_decoded == [[1, 128, 430], [1, 128, 689]]
        and len(p_n7.native_audio) == 2
        and list(p_n7.native_audio[0].shape) == [2, 430 * 512]
        and list(p_n7.native_audio[1].shape) == [2, 689 * 512]
        and len(n7_out) == 2
    )

    # Seed resize in native_pipeline emits notice + 'No effect on this family' containing 'Seed resize'
    p_sr_on = toy_p(["cat"], name="Anima", seeds=[100], seed_resize_from_w=512, seed_resize_from_h=512)
    p_sr_off = toy_p(["cat"], name="Anima", seeds=[100], seed_resize_from_w=0, seed_resize_from_h=0)
    _, _, sr_lines_on = toy_generate(p_sr_on)
    _, _, sr_lines_off = toy_generate(p_sr_off)
    checks["native_pipeline emits notice and 'No effect on this family' containing 'Seed resize' when seed_resize_from_w/h > 0"] = (
        "Seed resize" in (p_sr_on.extra_generation_params.get("No effect on this family") or "")
        and any("does not support seed resize" in line for line in sr_lines_on)
        and "Seed resize" not in (p_sr_off.extra_generation_params.get("No effect on this family") or "")
        and not any("does not support seed resize" in line for line in sr_lines_off)
    )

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
