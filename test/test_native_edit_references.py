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
    import comfy.supported_models
    from comfy.text_encoders.flux import Flux2Tokenizer, KleinTokenizer, KleinTokenizer8B
    from modules import shared
    from modules_forge import families, native_pipeline as pipe, prompt_route

    class Clip:
        def tokenize(self, text):
            return {'text': text}

        def encode_from_tokens_scheduled(self, tokens):
            return [[torch.ones(1, 2, 4), {'text': tokens['text']}]]

    class VAE:
        def __init__(self, spatial, temporal):
            self.spatial = spatial
            self.temporal = temporal
            self.calls = []

        def encode(self, pixels):
            self.calls.append(tuple(pixels.shape[1:3]))
            latent = pixels.movedim(-1, 1)[:, :, ::self.spatial, ::self.spatial]
            return latent.unsqueeze(2) if self.temporal else latent

    def request(cls, tokenizer=None, refs=(), recipes=None):
        family = families.describe(cls)
        family.text_route = 'weighted'
        vae = VAE(family.latent['spatial'], family.latent['dimensions'] == 3)
        clip = Clip()
        clip.tokenizer = None if tokenizer is None else object.__new__(tokenizer)
        return SimpleNamespace(sd_model=SimpleNamespace(family=family, forge_objects=SimpleNamespace(clip=clip, vae=vae, unet=None)),
                               extra_generation_params={}, reference_images=list(refs), recipes=recipes,
                               width=128, height=64, resize_mode=0)

    def conds(p, positive='[cat:dog:0.5] AND tree', negative='bad'):
        return pipe.conds(p, p.sd_model.forge_objects.clip, positive, negative, 4)

    def metadata(scheduled):
        return [extra for branch in scheduled for _, extra in prompt_route.flat(branch)]

    opts = SimpleNamespace(use_old_scheduling=False, klein_do_reference=True, anima_do_reference=False)
    red = Image.new('RGB', (192, 48), 'red')
    green = Image.new('RGB', (32, 64), 'lime')
    pixels = torch.stack((torch.full((3, 64, 128), 0.25), torch.full((3, 64, 128), 0.75)))
    with mock.patch.object(shared, 'opts', opts):
        for tokenizer in (KleinTokenizer, KleinTokenizer8B):
            p = request(comfy.supported_models.Flux2, tokenizer, (red, green))
            family, objects = p.sd_model.family, p.sd_model.forge_objects
            p.init_latent = pipe.init_latent(p, pixels)
            p._edit_reference_latents = pipe.edit_references(p, family, objects.clip, init=p.init_latent)
            first = metadata(conds(p))
            second = metadata(conds(p, 'bird', 'low'))
            assert len(first) == 4
            assert objects.vae.calls == [(64, 128), (64, 128), (48, 192), (64, 32)]
            init, ref1, ref2 = p._edit_reference_latents
            assert torch.equal(init, p.init_latent[:1]) and p.init_latent.shape[0] == 2
            assert torch.equal(ref1[0, :, 0, 0], torch.tensor([1.0, 0.0, 0.0]))
            assert torch.equal(ref2[0, :, 0, 0], torch.tensor([0.0, 1.0, 0.0]))
            assert all(all(x is y for x, y in zip(m['reference_latents'], (init, ref1, ref2), strict=True)) for m in first + second)
            assert p.extra_generation_params['Init image reference'] is True

        p = request(comfy.supported_models.Flux2, KleinTokenizer, (red,), {'reference_latent': {'resolution': 192}})
        p.init_latent = pipe.init_latent(p, pixels)
        refs = metadata(conds(p))[0]['reference_latents']
        assert p.sd_model.forge_objects.vae.calls == [(64, 128), (64, 128), (128, 272), (96, 384)]
        assert tuple(refs[0].shape[-2:]) == (8, 17)
        assert tuple(p.init_latent.shape[-2:]) == (4, 8)
        assert pipe.pasted_recipes({'Family': 'Flux2', 'Klein reference resolution': '192'}) == {'reference_latent': {'resolution': 192}}
        assert pipe.pasted_recipes({'Family': 'Flux2', 'Klein reference resolution': '4097'}) == {}
        wide = torch.zeros(1, 3, 1, 1024)
        assert pipe.klein_reference_pixels(wide, resolution=4096).shape[-2:] == (16, 4096)
        for invalid in (-1, True, '192', 4097):
            try:
                pipe.klein_reference_pixels(wide, resolution=invalid)
            except ValueError as exc:
                assert '0 to 4096' in str(exc)
            else:
                raise AssertionError(f'unsupported reference resolution {invalid!r}')

        opts.klein_do_reference = False
        p = request(comfy.supported_models.Flux2, KleinTokenizer, (red,))
        p.init_latent = pipe.init_latent(p, pixels[:1])
        assert all(len(m['reference_latents']) == 1 for m in metadata(conds(p)))
        assert 'Init image reference' not in p.extra_generation_params
        for tokenizer, recipes in ((Flux2Tokenizer, None), (KleinTokenizer, {'reference_latent': False}),
                                   (KleinTokenizer, {'reference_latent': None})):
            p = request(comfy.supported_models.Flux2, tokenizer, (red,), recipes)
            assert all('reference_latents' not in m for m in metadata(conds(p)))
            assert p.sd_model.forge_objects.vae.calls == []

        p = request(comfy.supported_models.Anima, refs=(red,))
        family, objects = p.sd_model.family, p.sd_model.forge_objects

        def dual(clip, route, text):
            return [[torch.zeros(1, 2, 4), {'dual': True}]]

        with mock.patch.object(pipe, 'dual_encoder', return_value=(dual, dual)):
            base = metadata(conds(p))
            assert all(m['dual'] is True and tuple(m['reference_latents'][0].shape[-2:]) == (8, 16) for m in base)
            assert objects.vae.calls == [(64, 128)]

        opts.anima_do_reference = True
        p.init_latent = pipe.init_latent(p, pixels[:1])
        p._edit_reference_latents = pipe.edit_references(p, family, objects.clip, init=p.init_latent)
        assert torch.equal(p._edit_reference_latents[0], p.init_latent)
        assert p.extra_generation_params['Reference images'] == 2
        p._edit_reference_latents = pipe.edit_references(p, family, objects.clip, size=(192, 128), init=p.init_latent, hires=True)
        assert all(tuple(m['reference_latents'][0].shape[-2:]) == (16, 24) and len(m['reference_latents']) == 1 for m in metadata(conds(p)))
        assert objects.vae.calls == [(64, 128), (64, 128), (64, 128), (128, 192)]
        assert p.extra_generation_params['Hires reference images'] == 1

        plain = request(comfy.supported_models.Flux2, KleinTokenizer)
        plain.firstpass_image = red
        assert all('reference_latents' not in m for m in metadata(conds(plain)))

        # Exercise img2img through its native entry point up to the sampler boundary.
        opts.klein_do_reference = True
        p = request(comfy.supported_models.Flux2, KleinTokenizer)
        objects = p.sd_model.forge_objects
        objects.unet = SimpleNamespace(get_model_object=lambda name: None, object_patches={})
        p.init_latent = pipe.init_latent(p, pixels)
        p.prompts, p.negative_prompts = ['cat', 'dog'], ['bad', 'bad']
        p.sampler_name, p.scheduler, p.steps, p.cfg_scale = 'Euler', 'Simple', 4, 3.0
        p.denoising_strength, p.seed, p.batch_size, p.scripts = 0.42, 12, 2, None
        seen = []

        def sample_pass(processing, family, unet, latent, groups, scheduled, steps, cfg, sampler, scheduler,
                        denoise, mask, **kwargs):
            assert processing is p and latent is p.init_latent and denoise == 0.42 and mask is None
            assert len(groups) == 2
            for group in scheduled:
                assert all(len(m['reference_latents']) == 1 and torch.equal(m['reference_latents'][0], latent[:1])
                           for m in metadata(group))
            seen.append(True)
            return latent

        with mock.patch.multiple(pipe, cold_start=mock.DEFAULT, shift=mock.DEFAULT, recipes=mock.DEFAULT,
                                 prepare_low_expert=mock.DEFAULT, passes=mock.DEFAULT, decode=mock.DEFAULT,
                                 images=mock.DEFAULT) as patched:
            patched['shift'].return_value = objects.unet
            patched['recipes'].return_value = objects.unet
            patched['passes'].side_effect = sample_pass
            patched['decode'].return_value = torch.zeros(1, 2, 2, 3)
            patched['images'].return_value = []
            pipe.generate(p)
        assert seen == [True] and p._edit_reference_latents is None
        assert objects.vae.calls == [(64, 128), (64, 128)]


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


def test_native_edit_references():
    proc = subprocess.run([sys.executable, '-I', '-B', __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + '\n' + proc.stderr


if __name__ == '__main__':
    main()
