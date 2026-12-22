import importlib
import os
import subprocess
import sys
import tempfile
import types

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks():
    import torch
    import comfy.supported_models
    from modules_forge import families, family_controls, family_hints, family_ui, native_pipeline, prompt_route
    from modules_forge.comfy_recipes import qwen

    by_name = {cls.__name__: cls for cls in comfy.supported_models.models}
    qwen_family = families.describe(by_name['QwenImage'])

    class FakeClip:
        def __init__(self):
            self.seen = []

        def tokenize(self, text, **kwargs):
            self.seen.append((text, [list(x.shape) for x in (kwargs.get('images') or [])], kwargs.get('llama_template')))
            return {'qwen': [[(1, 1.0)]]}

        def encode_from_tokens_scheduled(self, tokens):
            return [[torch.ones((1, 2, 4)), {'pooled_output': torch.zeros((1, 4))}]]

    class FakeVAE:
        def __init__(self):
            self.seen = []

        def encode(self, pixels):
            self.seen.append(list(pixels.shape))
            return pixels.movedim(-1, 1)[:, :, ::8, ::8] * 2 - 1

    def make_p(images=(), recipes=None, variant_recipes=None):
        return types.SimpleNamespace(
            sd_model=types.SimpleNamespace(
                family=qwen_family,
                forge_objects=types.SimpleNamespace(clip=FakeClip(), vae=FakeVAE()),
            ),
            recipes=recipes,
            variant_recipes=variant_recipes,
            reference_images=list(images),
            extra_generation_params={},
        )

    img1 = Image.new('RGB', (128, 96), (255, 0, 0))
    img2 = Image.new('RGB', (64, 64), (0, 255, 0))

    checks = {}

    checks['hints and family descriptor wire qwen_edit, qwen_edit_plus, style_ref, and edit variants'] = (
        family_hints.RECIPES['qwen_edit'] == {'function': 'qwen.text_encode_qwen_image_edit', 'applies_to': 'encode'}
        and qwen_family.recipes == ('qwen_edit_plus', 'qwen_edit', 'style_ref')
        and qwen_family.defaults == {'recipes': {'qwen_edit_plus': {}}}
        and list(qwen_family.variants) == ['edit_2509', 'edit_2511', 'edit']
        and family_controls.detect_variant(qwen_family, 'qwen_image_edit_2509_fp8.safetensors') == 'edit_2509'
        and family_controls.detect_variant(qwen_family, 'Qwen-Image-Edit-2511.safetensors') == 'edit_2511'
        and family_controls.detect_variant(qwen_family, 'qwen_image_edit_fp8.safetensors') == 'edit'
        and family_controls.detect_variant(qwen_family, 'qwen_image_fp8_e4m3fn.safetensors') == 'None'
        and all(family_ui.takes_references(qwen_family, v) for v in ('None', 'edit_2509', 'edit_2511', 'edit'))
    )

    # Without reference_images: normal plain encode
    p_plain = make_p()
    clip_plain = FakeClip()
    sched_plain = native_pipeline.conds(p_plain, clip_plain, 'a cat', 'low', 4)
    pos_plain, neg_plain = (prompt_route.flat(x) for x in sched_plain)
    checks['without reference images QwenImage runs plain prompt encoding'] = (
        clip_plain.seen == [('a cat', [], None), ('low', [], None)]
        and p_plain.sd_model.forge_objects.vae.seen == []
        and 'reference_latents' not in pos_plain[0][1]
        and 'reference_latents' not in neg_plain[0][1]
    )

    # Default / 2509 variant with 2 reference images -> qwen_edit_plus
    p_plus = make_p(images=(img1, img2), variant_recipes=qwen_family.variants['edit_2509']['defaults']['recipes'])
    clip_plus = FakeClip()
    sched_plus = native_pipeline.conds(p_plus, clip_plus, 'combine both', 'bad', 4)
    pos_plus, neg_plus = (prompt_route.flat(x) for x in sched_plus)
    checks['edit_2509 variant routes multiple reference images through qwen_edit_plus'] = (
        len(clip_plus.seen) == 2
        and 'Picture 1:' in clip_plus.seen[0][0]
        and 'Picture 2:' in clip_plus.seen[0][0]
        and clip_plus.seen[0][2] is not None
        and len(clip_plus.seen[0][1]) == 2
        and len(p_plus.sd_model.forge_objects.vae.seen) == 4
        and len(pos_plus[0][1]['reference_latents']) == 2
        and len(neg_plus[0][1]['reference_latents']) == 2
        and getattr(p_plus, 'native_notices', set()) == set()
    )

    # edit variant with 1 reference image -> qwen_edit
    edit_variant_recipes = qwen_family.variants['edit']['defaults']['recipes']
    p_edit = make_p(images=(img1,), variant_recipes=edit_variant_recipes)
    clip_edit = FakeClip()
    sched_edit = native_pipeline.conds(p_edit, clip_edit, 'make it blue', 'blurry', 4)
    pos_edit, neg_edit = (prompt_route.flat(x) for x in sched_edit)
    direct = qwen.text_encode_qwen_image_edit(
        FakeClip(), 'make it blue', FakeVAE(), native_pipeline.picture(img1)
    )
    checks['edit variant routes single reference image through qwen_edit without llama_template'] = (
        clip_edit.seen[0][0] == 'make it blue'
        and clip_edit.seen[0][2] is None
        and len(clip_edit.seen[0][1]) == 1
        and len(p_edit.sd_model.forge_objects.vae.seen) == 2
        and len(pos_edit[0][1]['reference_latents']) == 1
        and len(neg_edit[0][1]['reference_latents']) == 1
        and torch.equal(pos_edit[0][1]['reference_latents'][0], direct[0][1]['reference_latents'][0])
        and getattr(p_edit, 'native_notices', set()) == set()
    )

    # edit variant with >1 reference images -> notice once and uses first image
    p_extra = make_p(images=(img1, img2), variant_recipes=edit_variant_recipes)
    clip_extra = FakeClip()
    sched_extra = native_pipeline.conds(p_extra, clip_extra, 'edit one', '', 4)
    pos_extra, _ = (prompt_route.flat(x) for x in sched_extra)
    checks['edit variant with extra reference images emits notice once and uses the first image'] = (
        len(clip_extra.seen[0][1]) == 1
        and len(pos_extra[0][1]['reference_latents']) == 1
        and p_extra.native_notices == {'Qwen-Image takes one of the reference images with its qwen_edit recipe: 1 left out'}
    )

    # 4 reference images on qwen_edit_plus raises expected error
    p_four = make_p(images=(img1, img2, img1, img2), variant_recipes=qwen_family.variants['edit_2509']['defaults']['recipes'])
    try:
        native_pipeline.conds(p_four, FakeClip(), 'four', '', 4)
        four_err = None
    except ValueError as e:
        four_err = str(e)
    checks['qwen_edit_plus rejects a fourth reference image'] = (
        four_err == "recipe qwen_edit_plus: got an unexpected keyword argument 'image4'"
    )

    # Optional style_ref recipe works on QwenImage when requested
    p_style = make_p(images=(img1,), recipes={'style_ref': 'index_timestep_zero'})
    clip_style = FakeClip()
    sched_style = native_pipeline.conds(p_style, clip_style, 'styled', '', 4)
    pos_style, _ = (prompt_route.flat(x) for x in sched_style)
    checks['style_ref recipe applies reference_latents_method when enabled on QwenImage'] = (
        pos_style[0][1].get('reference_latents_method') == 'index_timestep_zero'
    )

    # edit_2511 variant defaults include qwen_edit_plus + style_ref index_timestep_zero
    defaults_2511 = family_controls.family_defaults(qwen_family, 'edit_2511')
    p_2511 = make_p(images=(img1, img2), variant_recipes=defaults_2511['recipes'])
    clip_2511 = FakeClip()
    sched_2511 = native_pipeline.conds(p_2511, clip_2511, 'edit together', 'bad', 4)
    pos_2511, neg_2511 = (prompt_route.flat(x) for x in sched_2511)
    checks['edit_2511 variant enables qwen_edit_plus and style_ref index_timestep_zero by default'] = (
        family_controls.detect_variant(qwen_family, 'qwen_image_edit_2511_fp8.safetensors') == 'edit_2511'
        and family_controls.detect_variant(qwen_family, 'qwen_image_edit_2511_fp8mixed.safetensors') == 'edit_2511'
        and family_controls.detect_variant(qwen_family, 'qwen-2511.safetensors') == 'edit_2511'
        and defaults_2511 == {'recipes': {'qwen_edit_plus': {}, 'style_ref': {'reference_latents_method': 'index_timestep_zero'}}}
        and 'Picture 1:' in clip_2511.seen[0][0]
        and 'Picture 2:' in clip_2511.seen[0][0]
        and len(pos_2511[0][1]['reference_latents']) == 2
        and pos_2511[0][1].get('reference_latents_method') == 'index_timestep_zero'
        and neg_2511[0][1].get('reference_latents_method') == 'index_timestep_zero'
    )

    # Structural header detection (__index_timestep_zero__) + numeric boundary guard against dates like 20251105
    import json
    import struct

    def _write_fake_st(path, keys):
        hdr = {k: {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]} for k in keys}
        raw = json.dumps(hdr).encode('utf-8')
        with open(path, 'wb') as f:
            f.write(struct.pack('<Q', len(raw)))
            f.write(raw)
            f.write(b'\x00\x00\x00\x00')

    with tempfile.TemporaryDirectory() as st_dir:
        renamed_bare = os.path.join(st_dir, 'my_custom_qwen.safetensors')
        renamed_prefixed = os.path.join(st_dir, 'my_prefixed_qwen.safetensors')
        renamed_plain = os.path.join(st_dir, 'my_plain_qwen.safetensors')
        dated_on_disk = os.path.join(st_dir, 'qwen_image_20251105_merge.safetensors')
        _write_fake_st(renamed_bare, ['img_in.weight', '__index_timestep_zero__'])
        _write_fake_st(renamed_prefixed, ['model.diffusion_model.img_in.weight', 'model.diffusion_model.__index_timestep_zero__'])
        _write_fake_st(renamed_plain, ['model.diffusion_model.img_in.weight'])
        _write_fake_st(dated_on_disk, ['model.diffusion_model.img_in.weight'])

        checks['edit_2511 rejects date substrings like 20251105 and auto-detects renamed checkpoints via __index_timestep_zero__ header key'] = (
            qwen_family.variants['edit_2511'].get('header_key') == '__index_timestep_zero__'
            and family_controls.detect_variant(qwen_family, 'qwen_image_20251105_merge.safetensors') == 'None'
            and family_controls.detect_variant(qwen_family, 'qwen_image_edit_20251105.safetensors') == 'edit'
            and family_controls.detect_variant(qwen_family, dated_on_disk) == 'None'
            and family_controls.detect_variant(qwen_family, renamed_plain) == 'None'
            and family_controls.detect_variant(qwen_family, renamed_bare) == 'edit_2511'
            and family_controls.detect_variant(qwen_family, renamed_bare) == 'edit_2511'
            and family_controls.detect_variant(qwen_family, renamed_prefixed) == 'edit_2511'
            and len(family_controls._variant_header_cache) >= 3
        )

    q21 = families.describe(by_name["QwenImage21"])
    class Clip21(FakeClip):
        def tokenize(self, text, **kw):
            tokens = super().tokenize(text, **kw)
            if kw.get("images"):
                assert kw["keep_vision"] is False and kw["prevent_empty_text"] is True
                tokens["slots"] = list(range(len(kw["images"])))
            return tokens

        def encode_from_tokens_scheduled(self, tokens):
            return [[torch.ones(1, 2, 4), {"image_slots": tokens.get("slots", [])}]]

    def run21(images, recipes=None):
        p = make_p(images, recipes=recipes)
        p.sd_model.family = q21
        clip = Clip21()
        pair = native_pipeline.conds(p, clip, "a mug", "", 4)
        return p, clip, [prompt_route.flat(side)[0][1] for side in pair]

    plain, _, no_refs = run21([])
    refs, clip, pair = run21([img1, img2], {"qwen21_edit": {"resolution": 0}})
    shape = [[1, 96, 128, 3], [1, 64, 64, 3]]
    checks["Qwen 2.1 shares ordered reference latents across positive and empty negative conditioning"] = (
        family_ui.takes_references(q21)
        and all("reference_latents" not in entry for entry in no_refs)
        and plain.sd_model.forge_objects.vae.seen == []
        and refs.sd_model.forge_objects.vae.seen == shape
        and [seen[1] for seen in clip.seen] == [shape, shape]
        and all(entry["image_slots"] == [0, 1] and len(entry["reference_latents"]) == 2 for entry in pair)
        and all(a is b for a, b in zip(pair[0]["reference_latents"], pair[1]["reference_latents"]))
        and not getattr(refs, "native_notices", set())
    )
    _, _, resized = run21([img2], {"qwen21_edit": 128})
    checks["Qwen 2.1 uses the specified reference resolution"] = resized[0]["reference_latents"][0].shape[-2:] == (16, 16)
    from unittest import mock
    from modules import shared
    wide = Image.new("RGB", (512, 128))
    tall = Image.new("RGB", (128, 512))
    control = make_p([wide])
    native_pipeline.conds(control, FakeClip(), "a mug", "", 4)
    with mock.patch.dict(shared.opts.data, {"reference_max_side": 256.0}):
        limited, vis, _ = run21([wide, tall])
        shape_limit = [[1, 64, 256, 3], [1, 256, 64, 3]]
        checks["Qwen 2.1 caps either long side once for vision and VAE"] = (
            limited.sd_model.forge_objects.vae.seen == shape_limit
            and [seen[1] for seen in vis.seen] == [shape_limit, shape_limit]
            and limited.extra_generation_params.get("Reference max side") == 256
        )
        small, _, _ = run21([img2], {"qwen21_edit": 0})
        checks["reference cap does not enlarge aligned originals or enable a disabled recipe"] = (
            small.sd_model.forge_objects.vae.seen == [[1, 64, 64, 3]]
            and not run21([wide], {"qwen21_edit": False})[0].sd_model.forge_objects.vae.seen
            and "Reference max side" not in run21([])[0].extra_generation_params
        )
        prior = make_p([wide])
        native_pipeline.conds(prior, FakeClip(), "a mug", "", 4)
        checks["Qwen Image 2.1 cap is not applied to the Qwen Edit Plus recipe"] = (
            "Reference max side" not in prior.extra_generation_params
            and prior.sd_model.forge_objects.vae.seen == control.sd_model.forge_objects.vae.seen
        )
    with mock.patch.dict(shared.opts.data, {"reference_max_side": 0}):
        original, _, _ = run21([wide], {"qwen21_edit": 256})
        checks["disabled cap preserves the target area in qwen21_edit"] = (
            original.sd_model.forge_objects.vae.seen == [[1, 128, 512, 3]]
            and "Reference max side" not in original.extra_generation_params
        )
    for bad_limit in (-32, 17, 4128, 256.1, True):
        with mock.patch.dict(shared.opts.data, {"reference_max_side": bad_limit}):
            try:
                run21([wide])
            except ValueError as ex:
                checks[f"invalid Qwen reference limit {bad_limit}"] = "reference_max_side" in str(ex)
            else:
                checks[f"invalid Qwen reference limit {bad_limit}"] = False
    from comfy.text_encoders.qwen_image21 import QwenImage21Tokenizer
    tokenizer = QwenImage21Tokenizer()
    class VisionClip(FakeClip):
        def tokenize(self, text, **kwargs):
            return tokenizer.tokenize_with_weights(text, **kwargs)

        def encode_from_tokens_scheduled(self, tokens):
            images = [item[0]["data"] for item in tokens["qwen3vl_8b"][0]
                      if isinstance(item[0], dict) and item[0].get("type") == "image"]
            self.seen.append((tokens["keep_vision"], images))
            return [[torch.ones(1, 2, 4), {"image_slots": list(range(len(images)))}]]

    raw, real = make_p([img1, img2], recipes={"qwen21_edit": 0}), VisionClip()
    raw.sd_model.family = q21
    native_pipeline.conds(raw, real, "change the color", "", 4)
    checks["Qwen 2.1 tokenizer inserts both image slots in order even in the empty negative"] = (
        len(real.seen) == 2 and all(not keep and len(images) == 2
        and torch.equal(images[0], native_pipeline.picture(img1))
        and torch.equal(images[1], native_pipeline.picture(img2)) for keep, images in real.seen)
    )
    try:
        native_pipeline.conds(raw, FakeClip(), "test", "", 4)
        checks["Qwen 2.1 must reject a text encoder silently dropping the references"] = False
    except ValueError as exc:
        checks["Qwen 2.1 must reject a text encoder silently dropping the references"] = "image slot" in str(exc)
    _, _, off = run21([img1], {"qwen21_edit": None})
    checks["Qwen 2.1 honors explicit reference opt-out"] = all("reference_latents" not in entry for entry in off)
    for key, images, resolution in [("too many images", [img1] * 17, 0), ("invalid size", [img2], 17)]:
        try:
            run21(images, {"qwen21_edit": resolution})
            checks["Qwen 2.1 rejects " + key] = False
        except ValueError:
            checks["Qwen 2.1 rejects " + key] = True

    failed = [name for name, ok in checks.items() if not ok]
    for name, ok in checks.items():
        print(f"{'ok' if ok else 'FAIL'}  {name}")
    return len(failed)


def main():
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [sys.argv[0], '--always-cpu', '--skip-torch-cuda-test', '--data-dir', data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module('modules.processing')
        failed = run_checks()
    if failed:
        print('FAILED:', failed)
        return 1
    print('OK')
    return 0


def test_qwen_edit_recipe():
    proc = subprocess.run([sys.executable, '-I', '-B', __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + '\n' + proc.stderr


if __name__ == '__main__':
    sys.exit(main())
