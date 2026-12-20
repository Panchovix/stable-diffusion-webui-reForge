"""Flux2 sigma grid, classic/native dispatch, denoise and Hires resolution."""

import math
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


def reference(width, height, steps):
    # ComfyUI Flux2Scheduler and Forge Neo use two endpoints, at 10 and 200 steps.
    tokens = round(width * height / 256)
    mu_200 = 0.00016927 * tokens + 0.45666666
    mu_10 = 8.73809524e-05 * tokens + 1.89833333
    mu = mu_200 if tokens > 4300 else mu_10 + (mu_200 - mu_10) * (steps - 10) / 190
    t = torch.linspace(1., 0., steps + 1, dtype=torch.float64)
    return (math.exp(mu) * t / (1 + math.expm1(mu) * t)).float()


def run():
    from modules import sd_samplers, sd_samplers_kdiffusion, sd_schedulers, shared
    from modules_forge import forge_alter_samplers, native_pipeline, sampling_link

    entry = sd_schedulers.schedulers_map['Flux2']
    assert entry is sd_schedulers.schedulers_map['flux2']
    assert entry.function(25, 1024, 1024)[1].item() == 0.9952600002288818
    assert native_pipeline.scheduler_name('Automatic') == 'normal'
    assert native_pipeline.scheduler_name('Flux2') == 'flux2'
    assert 'Flux2' in native_pipeline.schedulers(SimpleNamespace(kind='video'))
    assert 'Flux2' not in native_pipeline.schedulers(SimpleNamespace(kind='audio'))
    assert sd_samplers.get_scheduler_from_infotext({'Sampler': 'Euler', 'Schedule type': 'Flux2'}) == 'Flux2'
    assert sd_samplers.get_hr_scheduler_from_infotext({'Sampler': 'Euler', 'Schedule type': 'Simple', 'Hires schedule type': 'Flux2'}) == 'Flux2'
    print("PASS registry, family filter and infotext")

    # Exactly 4300 tokens, just over the discontinuity, and the two rounding ties.
    for width, height in [(1280, 860), (1280, 861), (128, 129), (128, 131), (768, 1344), (1024, 1024), (1536, 1536)]:
        for n in (1, 4, 10, 20, 25, 30, 50, 150, 200):
            sigmas = entry.function(n=n, width=width, height=height, sigma_min=0.1, sigma_max=12, device='cpu')
            assert len(sigmas) == n + 1 and abs(float(sigmas[0]) - 1.0) < 1e-7 and sigmas[-1] == 0
            assert (sigmas[:-1] >= sigmas[1:]).all()
            torch.testing.assert_close(sigmas, reference(width, height, n), atol=2e-7, rtol=2e-7)
    extreme = entry.function(25, 16384, 16384)
    assert torch.isfinite(extreme).all() and extreme[0] == 1 and extreme[-1] == 0
    for args in ((0, 1024, 1024), (2, 0, 16), (4, 512, -1)):
        try:
            entry.function(*args)
        except ValueError:
            continue
        raise AssertionError(args)
    print("PASS Flux2 grid, boundaries and finite endpoints")

    # The same pixel size gives the same schedule at different VAE compression ratios.
    unet = SimpleNamespace(get_model_object=lambda _key: None, load_device='cpu')
    p = SimpleNamespace(width=1024, height=1024, hr_upscale_to_x=1536, hr_upscale_to_y=1536,
                        is_hr_pass=False, scheduler='Flux2', hr_scheduler='Flux2', extra_generation_params={},
                        sampler_noise_scheduler_override=None)
    target = entry.function(8, 1536, 1536)
    for shape, spatial in [((1, 128, 96, 96), 16), ((1, 16, 1, 192, 192), 8)]:
        family = SimpleNamespace(latent={'spatial': spatial})
        latent = torch.empty(shape, device='meta')
        kwargs = dict(p=p, latent=latent, family=family, hires=True)
        assert torch.equal(sampling_link.pass_sigmas(unet, 'flux2', 8, 1, 'euler', **kwargs), target)
        for denoise in (0.5, 0.65):
            full = entry.function(int(8 / denoise), 1536, 1536)
            actual = sampling_link.pass_sigmas(unet, 'flux2', 8, denoise, 'euler', **kwargs)
            assert torch.equal(actual, full[-9:])
        assert sampling_link.pass_sigmas(unet, 'flux2', 8, 0, 'euler', **kwargs).numel() == 0
        full = entry.function(9, 1536, 1536)
        discard = torch.cat([full[:-2], full[-1:]])
        assert torch.equal(sampling_link.pass_sigmas(unet, 'flux2', 8, 1, 'uni_pc', **kwargs), discard)
    print("PASS actual latent size, denoise crop and penultimate sigma discard")

    sampler = SimpleNamespace(config=SimpleNamespace(options={}), unet=unet, scheduler_name='Flux2',
                              model_wrap=SimpleNamespace(inner_model=None, sigmas=torch.tensor([0.0, 1.0])))
    with patch.dict(shared.opts.data, {'always_discard_next_to_last_sigma': False}):
        for cls in (sd_samplers_kdiffusion.KDiffusionSampler, forge_alter_samplers.AlterSampler):
            p.is_hr_pass = False
            sampler.scheduler_name = p.scheduler
            sampler.config.options.clear()
            assert torch.equal(cls.get_sigmas(sampler, p, 8), entry.function(8, 1024, 1024))
            p.is_hr_pass = True
            sampler.scheduler_name = 'Simple'
            assert torch.equal(cls.get_sigmas(sampler, p, 8), target)
            sampler.config.options['discard_next_to_last_sigma'] = True
            assert torch.equal(cls.get_sigmas(sampler, p, 8), discard)
    print("PASS classic and AlterSampler including Hires override")


def test_flux2_scheduler():
    import subprocess
    result = subprocess.run([sys.executable, '-I', '-B', __file__], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [str(root / 'launch.py'), '--always-cpu', '--skip-prepare-environment',
                    '--no-download-sd-model', '--disable-extra-extensions', '--data-dir', data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        import modules.processing
        run()
        print('OK')
