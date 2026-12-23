import importlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest import mock

from PIL import Image


def run_checks():
    import torch
    from comfy import model_base, supported_models
    from modules import shared
    from modules_forge import families, native_pipeline as pipe, prompt_route

    class Clip:
        def __init__(self):
            self.vision = []

        def tokenize(self, text, images=(), **kwargs):
            self.vision.append([tuple(x[0, 0, 0].tolist()) for x in images])
            return {'image_slots': list(range(len(images)))} if 'keep_vision' in kwargs else {}

        def encode_from_tokens_scheduled(self, tokens):
            return [[torch.ones(1, 2, 4), tokens]]

    class VAE:
        def __init__(self, spatial, temporal):
            self.spatial = spatial
            self.temporal = temporal
            self.calls = []

        def encode(self, pixels):
            self.calls.append(tuple(pixels.shape[1:3]))
            latent = pixels.movedim(-1, 1)[:, :, ::self.spatial, ::self.spatial]
            return latent.unsqueeze(2) if self.temporal else latent

    def request(cls, recipes=None, explicit=(), mode=0):
        family = families.describe(cls)
        clip = Clip()
        vae = VAE(family.latent['spatial'], family.latent['dimensions'] == 3)
        unet = SimpleNamespace(get_model_object=lambda name: None, object_patches={})
        return SimpleNamespace(sd_model=SimpleNamespace(family=family, forge_objects=SimpleNamespace(clip=clip, vae=vae, unet=unet)),
                               recipes=recipes, reference_images=list(explicit), extra_generation_params={},
                               width=64, height=64, resize_mode=mode, prompts=['cat', 'dog'], negative_prompts=['', 'bad'],
                               sampler_name='Euler', scheduler='Simple', steps=4, cfg_scale=3.0, denoising_strength=0.42,
                               seed=12, batch_size=2, scripts=None)

    def conds(p):
        pair = pipe.conds(p, p.sd_model.forge_objects.clip, 'cat', '', 4)
        return metadata(pair)

    def metadata(pair):
        return [extra for branch in pair for _, extra in prompt_route.flat(branch)]

    def raises(p, message):
        try:
            conds(p)
        except ValueError as error:
            assert message in str(error), str(error)
        else:
            raise AssertionError(f'expected error containing {message!r}')

    def run_generation(p, expected):
        def sample(processing, family, unet, latent, groups, scheduled, steps, cfg, sampler, scheduler, denoise, mask, **kw):
            assert processing is p and latent is p.init_latent and denoise == 0.42 and mask is p.denoise_mask
            assert len(groups) == 2
            for pair in scheduled:
                for entry in metadata(pair):
                    refs = entry.get('reference_latents', ())
                    assert len(refs) == len(expected)
                    assert [tuple(ref[0, :, 0, 0].flatten().tolist()) if ref.ndim == 4
                            else tuple(ref[0, :, 0, 0, 0].tolist()) for ref in refs] == expected
            return latent

        with mock.patch.multiple(pipe, cold_start=mock.DEFAULT, shift=mock.DEFAULT, recipes=mock.DEFAULT,
                                 prepare_low_expert=mock.DEFAULT, passes=mock.DEFAULT, decode=mock.DEFAULT, images=mock.DEFAULT) as patched:
            patched['shift'].return_value = p.sd_model.forge_objects.unet
            patched['recipes'].return_value = p.sd_model.forge_objects.unet
            patched['passes'].side_effect = sample
            patched['decode'].return_value = torch.zeros(1, 2, 2, 3)
            patched['images'].return_value = []
            pipe.generate(p)
            patched['passes'].assert_called_once()
        assert p._reference_encoder is pipe._UNSET

    # An embedded encoder may instantiate visual even when the file lacks
    # vision weights. The loader consumes the original mapping in place.
    from modules_forge import forge_loader, role_loader

    for cls, (role, name) in role_loader.REFERENCE_ENCODERS.items():
        family = SimpleNamespace(cls=cls, label=name)
        model = SimpleNamespace(**{role: SimpleNamespace(transformer=SimpleNamespace(visual=object()))})
        clip = SimpleNamespace(cond_stage_model=model)
        processing = SimpleNamespace(sd_model=SimpleNamespace(forge_objects=SimpleNamespace(clip=clip)))
        prefix = f"text_encoders.{role}.transformer."

        def fake_load(weights, **kwargs):
            weights.clear()
            return None, clip, None, None

        for vision in (False, True):
            sd = {prefix + "model.embed_tokens.weight": None, "text_encoders.other.transformer.visual.dummy": None}
            if vision:
                sd[prefix + "visual.patch_embed.proj.weight"] = None
            with mock.patch.object(forge_loader._comfy, "load_state_dict_guess_config", fake_load):
                forge_loader._load_checkpoint_parts(sd, output_clip=True)
            assert not sd and model.reforge_has_vision is vision
            if vision:
                pipe.reference_vision(processing, family)
            else:
                try:
                    pipe.reference_vision(processing, family)
                except ValueError as error:
                    assert name in str(error) and "vision weights" in str(error)
                else:
                    raise AssertionError(cls)

    qwen, moss, krea = supported_models.QwenImage21, supported_models.MOSSImage, supported_models.Krea2
    moss_formats = {'ai-toolkit': 'index_timestep_zero_isolated', 'Moss-Image-Edit': 'index_timestep_zero_text_start',
                    'ai-toolkit (kv_cache off)': 'index_timestep_zero'}
    red, green = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    init = (0.25,) * 3
    images = (Image.new('RGB', (64, 64), 'red'), Image.new('RGB', (64, 64), 'lime'))
    opts = SimpleNamespace(use_old_scheduling=False, qwen21_do_reference=True, moss_do_reference='ai-toolkit',
                           krea2_do_reference=True, reference_max_side=0)
    with mock.patch.object(shared, 'opts', opts):
        for cls, recipe, size, one_resize, field in (
            (qwen, {'qwen21_edit': 0}, 128, (64, 64), 'QwenImage21 input reference'),
            (moss, None, 64, (64, 64), 'MOSS reference method'),
            (krea, None, 1024, (1024, 1024), 'Krea 2 input reference'),
        ):
            p = request(cls, recipe, images, mode=3)
            pixels = torch.stack((torch.full((3, size, size), 0.25), torch.full((3, size, size), 0.75)))
            mask = Image.new('L', (size, size), 127)
            p.inpainting_fill = 1
            p.init_latent = pipe.init_latent(p, pixels, mask)
            assert p.denoise_mask.shape == (1, 1, size, size)
            assert p.denoise_mask[0, 0, 0, 0].item() == torch.tensor(127 / 255).item()
            assert p.init_latent.shape[0] == 2
            assert p.init_latent.shape[-2:] == (64 // p.sd_model.family.latent['spatial'],) * 2
            run_generation(p, [init, red, green])
            objects = p.sd_model.forge_objects
            assert objects.vae.calls == [(size, size)] * 2 + [one_resize] * 2
            assert [images for images in objects.clip.vision if images] == [[init, red, green]] * 4
            assert p.extra_generation_params[field] == ('ai-toolkit' if cls is moss else True)
            assert p.extra_generation_params['Init image reference'] is True
            assert p.extra_generation_params['Reference images'] == 3
            # A second iteration uses the same init exactly once, and a Hires pass uses explicit references only.
            run_generation(p, [init, red, green])
            p.is_hr_pass = True
            assert all(len(m['reference_latents']) == 2 for m in conds(p))
            assert objects.clip.vision[-2:] == [[red, green]] * 2
            assert p.extra_generation_params['Hires reference images'] == 2

        # Disabled settings keep past explicit references while opt-out disables the recipe entirely.
        opts.qwen21_do_reference = False
        opts.moss_do_reference = 'Disable'
        opts.krea2_do_reference = False
        for cls, recipe, setting, expected in ((qwen, 'qwen21_edit', 'QwenImage21 input reference', False),
                                               (moss, 'edit', 'MOSS reference method', 'Disable'),
                                               (krea, 'qwen_edit_plus', 'Krea 2 input reference', False)):
            p = request(cls, explicit=images[:1])
            p.init_latent = pipe.init_latent(p, torch.zeros(1, 3, 64, 64))
            assert p._init_reference is None
            assert all(len(m['reference_latents']) == 1 for m in conds(p))
            assert p.extra_generation_params[setting] == expected
            assert 'Init image reference' not in p.extra_generation_params
            plain = request(cls, {recipe: False})
            assert all('reference_latents' not in m for m in conds(plain))

        moss_model = model_base.MOSSImage.__new__(model_base.MOSSImage)
        torch.nn.Module.__init__(moss_model)
        moss_model.concat_cond = lambda **kwargs: None
        moss_model.process_latent_in = lambda x: x
        moss_model.get_dtype_inference = lambda: torch.float32
        preprocess_refs = mock.Mock(return_value=[])
        moss_model.diffusion_model = SimpleNamespace(video_embedder=SimpleNamespace(weight=torch.empty(1, 3)), preprocess_refs=preprocess_refs)
        for mode, method in moss_formats.items():
            opts.moss_do_reference = mode
            p = request(moss, explicit=images)
            expected = [] if mode == 'Moss-Image-Edit' else [red, green]
            for entry in conds(p):
                assert entry['reference_latents_method'] == method
                assert len(entry['reference_latents']) == 2
                with torch.inference_mode():
                    native = moss_model.extra_conds(device='cpu', **entry)
                has_cache = mode != 'ai-toolkit (kv_cache off)'
                assert ('ref_kv' in native) == has_cache
                assert ('ref_latents' in native) != has_cache
            assert p.sd_model.forge_objects.clip.vision == [expected] * 2
            assert p.sd_model.forge_objects.vae.calls == [(64, 64)] * 2
            assert p.extra_generation_params['MOSS reference method'] == 'Disable'
            assert pipe.pasted_recipes({'Family': 'MOSSImage', **p.extra_generation_params}) == {'edit': {'edit_format': mode}}

        assert preprocess_refs.call_count == 4

        opts.moss_do_reference = 'ai-toolkit'
        p = request(moss, {'edit': {'edit_format': 'Moss-Image-Edit', 'image_strength': 0}}, explicit=images)
        p.init_latent = pipe.init_latent(p, torch.zeros(1, 3, 64, 64))
        for entry in conds(p):
            assert entry['reference_latents_method'] == 'index_timestep_zero_text_start'
            assert len(entry['reference_latents']) == 3
        assert p.extra_generation_params['MOSS reference method'] == 'Moss-Image-Edit'
        assert pipe.pasted_recipes({'Family': 'MOSSImage', **p.extra_generation_params}) == {
            'edit': {'edit_format': 'Moss-Image-Edit', 'image_strength': 0.0}}

        p = request(moss, {'edit': 'invalid'}, images)
        raises(p, 'edit_format must be one of')
        p = request(moss, {'edit': {'image_strength': float('nan')}}, images)
        raises(p, 'finite non-negative')
        p = request(moss, explicit=images)
        p.sd_model.forge_objects.clip.cond_stage_model = SimpleNamespace(
            qwen35_9b=SimpleNamespace(transformer=SimpleNamespace(visual=object())), reforge_has_vision=False)
        raises(p, 'Qwen3.5-9B text encoder with vision weights')
        p.recipes = {'edit': 'Moss-Image-Edit'}
        assert all(m['reference_latents_method'] == 'index_timestep_zero_text_start' for m in conds(p))
        p = request(moss, {'edit': False}, images)
        p.init_latent = pipe.init_latent(p, torch.zeros(1, 3, 64, 64))
        assert all('reference_latents' not in m for m in conds(p))

        opts.qwen21_do_reference = True
        p = request(qwen, {'qwen21_edit': 0}, images * 8)
        p.init_latent = pipe.init_latent(p, torch.zeros(1, 3, 64, 64))
        raises(p, 'at most 16 reference images')
        p.reference_images = []
        p.recipes = {'qwen21_edit': 128}
        assert all(m['reference_latents'][0].shape[-2:] == (128 // p.sd_model.family.latent['spatial'],) * 2 for m in conds(p))
        assert p.sd_model.forge_objects.vae.calls == [(64, 64), (128, 128)]
        assert pipe.pasted_recipes({'Family': 'QwenImage21', **p.extra_generation_params}) == {'qwen21_edit': {'resolution': 128}}
        p.recipes = {'qwen21_edit': False}
        assert all('reference_latents' not in m for m in conds(p))

        opts.krea2_do_reference = True
        p = request(krea, {'style_ref': False}, images + images[:1])
        p.init_latent = pipe.init_latent(p, torch.zeros(1, 3, 64, 64))
        raises(p, 'at most three reference images including the img2img input')
        p.reference_images = []
        pair = conds(p)
        assert all(len(m['reference_latents']) == 1 and 'reference_latents_method' not in m for m in pair)
        assert p.sd_model.forge_objects.vae.calls == [(64, 64), (1024, 1024)]
        assert pipe.pasted_recipes({'Family': 'Krea2', **p.extra_generation_params}) == {'qwen_edit_plus': {}, 'style_ref': None}
        p.reference_images = [Image.new('RGB', (65537, 1))]
        raises(p, 'aspect ratio too large for VAE')
        p.reference_images = []
        p.recipes = {'qwen_edit_plus': False}
        assert all('reference_latents' not in m for m in conds(p))
        p = request(krea)
        p.firstpass_image = images[0]
        assert all('reference_latents' not in m for m in conds(p))
        assert p.sd_model.forge_objects.vae.calls == []

    # Test the actual infotext parser: dotted names can lose their prefix.
    from modules import infotext_utils
    from modules_forge import family_controls
    from modules_forge.comfy_recipes.moss_image import EDIT_FORMATS

    assert set(family_controls.MOSS_REFERENCE_METHODS) == {'Disable', *EDIT_FORMATS}
    assert not shared.opts.qwen21_do_reference and not shared.opts.krea2_do_reference
    assert shared.opts.moss_do_reference == 'Disable'
    for family, key, value, fields in (
        ('QwenImage21', 'qwen21_do_reference', True, 'QwenImage21 reference resolution: 512'),
        ('Krea2', 'krea2_do_reference', True, 'Krea 2 reference method: Disabled'),
        ('MOSSImage', 'moss_do_reference', 'ai-toolkit (kv_cache off)', 'MOSS edit format: ai-toolkit (kv_cache off)'),
    ):
        label = shared.opts.data_labels[key].infotext
        text = f'cup\nSteps: 5, Sampler: Euler, Family: {family}, {label}: {value}, {fields}'
        parsed = infotext_utils.parse_generation_parameters(text)
        overrides = infotext_utils.get_override_settings(parsed)
        assert (label, key, value) in overrides, (family, parsed)
        assert infotext_utils.create_override_settings_dict([f'{label}: {value}'])[key] == value
        assert pipe.pasted_recipes(parsed), parsed


def main():
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [sys.argv[0], '--always-cpu', '--skip-torch-cuda-test', '--data-dir', data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module('modules.processing')
        run_checks()
    print('OK')


def test_native_init_references():
    proc = subprocess.run([sys.executable, '-I', '-B', __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + '\n' + proc.stderr


if __name__ == '__main__':
    main()
