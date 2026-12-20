"""CPU regression checks for Spectrum Integrated."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "extensions-builtin" / "sd_forge_spectrum"


def run():
    import gradio as gr
    from comfy.model_patcher import ModelPatcher
    from lib_spectrum import CONTROLS, FIELDS, parameters, presets
    from lib_spectrum.forecaster import SpectrumNode, FastChebyshevForecaster
    from spectrum import SpectrumForForge
    from modules import shared

    defaults = [item[3] for item in CONTROLS]
    assert parameters(defaults) == [.25, 6, .5, 2, 0., 6, .9]
    for index, bad in enumerate((True, 2.5, float('nan'), 0, float('inf'), -1, 1.2)):
        values = defaults.copy()
        values[index] = bad
        try:
            parameters(values)
        except ValueError:
            continue
        raise AssertionError((index, bad))
    assert not presets.path().exists()
    presets.change('Fast', *defaults)
    assert presets.choices() == ['Fast'] and presets.load('Fast') == defaults
    presets.change('Fast')
    assert presets.choices() == []
    presets.path().write_text('{"bad": []}')
    try:
        presets.change('Fast', *defaults)
    except gr.Error:
        pass
    else:
        raise AssertionError("A malformed preset file must not be overwritten")
    assert json.loads(presets.path().read_text()) == {"bad": []}
    presets.path().write_text('{}')
    print('PASS preset list, value validation, malformed files and save/load/delete')

    class Job:
        steps = 10
        is_hr_pass = False
        hr_second_pass_steps = 6
        s_min_uncond = 0

    patcher = ModelPatcher(torch.nn.Linear(2, 2), torch.device('cpu'), torch.device('cpu'))
    calls = []

    def previous(fn, args):
        calls.append(args["cond_or_uncond"])
        return fn(args["input"], args["timestep"], **args["c"])

    patcher.set_model_unet_function_wrapper(previous)

    def model(x, sigma, **kwargs):
        return x + sigma[0]

    def args(step, branch=0, shape=(1, 4, 8, 8), stream='p', n=10):
        return dict(input=torch.full(shape, float(branch) * 10), timestep=torch.tensor([(n-step)/n]),
                    cond_or_uncond=[branch], c={'transformer_options':{'uuids':[stream], 'sample_sigmas':torch.linspace(1,0,n+1)}})

    script = SpectrumForForge()
    script.tabname = "txt2img"
    with gr.Blocks(analytics_enabled=False):
        controls = script.ui()
    assert len(controls) == 8 and not controls[0].value
    assert [x.value for x in controls[1:]] == defaults
    job = Job()
    job.sd_model = SimpleNamespace(forge_objects=SimpleNamespace(unet=patcher))
    job.extra_generation_params = {}
    values = [0., 3, .5, 2, 0., 2, .9]
    script.process_before_every_sampling(job, False, *values)
    assert job.sd_model.forge_objects.unet is patcher and not job.extra_generation_params
    job.s_min_uncond = 1
    script.process_before_every_sampling(job, True, *values)
    assert job.sd_model.forge_objects.unet is patcher and not job.extra_generation_params
    job.s_min_uncond = 0
    script.process_before_every_sampling(job, True, *values)
    assert patcher.model_options['model_function_wrapper'] is previous
    assert all(job.extra_generation_params[key] == val for key,val in zip(FIELDS, values))
    wrapper = job.sd_model.forge_objects.unet.model_options['model_function_wrapper']
    for i in range(10):
        for branch in (0, 1):
            y = wrapper(model, args(i,branch))
            torch.testing.assert_close(y,torch.full_like(y, 10*branch+(10-i)/10))
    assert job._spectrum_counts == {'full':12, 'predicted':8}, job._spectrum_counts
    assert len(calls) == 12
    # Changing the pass, prompt or number of frames must invalidate the prediction.
    job.is_hr_pass = True
    for i in range(6):
        wrapper(model, args(i,n=6))
    assert job._spectrum_counts == {'full':16, 'predicted':10}, job._spectrum_counts
    wrapper(model, args(0))
    wrapper(model, args(1))
    wrapper(model, args(2,stream='different'))
    wrapper(model, args(3,shape=(1,16,1,8,8)))
    wrapper(model, args(4,shape=(1,16,5,8,8)))
    assert job._spectrum_counts['full']==21, job._spectrum_counts
    script.postprocess(job, None)
    assert not hasattr(job, '_spectrum_counts')
    print('PASS real patcher, separate CFG, video shapes, prompt, Hires, prior wrapper and infotext')

    # No warmup and an exactly singular least-squares problem are valid UI settings.
    for width, growth in [(1, 0.), (2, 0.), (3, .5)]:
        calls.clear()
        patched = SpectrumNode.patch(patcher, 12, .25, 6, 0., width, growth, 0, .9)
        run = patched.model_options['model_function_wrapper']
        for i in range(12):
            out = run(model,args(i,n=12))
            assert torch.isfinite(out).all()
        assert len(calls) == 12 if width==1 else 1 < len(calls) < 12
    fit = FastChebyshevForecaster(6,.5,12)
    fit.update(0, torch.randn(2,4,8,8).transpose(-1,-2))
    fit.update(1, torch.randn(2,4,8,8).transpose(-1,-2))
    assert fit.predict(2,.25).shape == (2,4,8,8)
    print('PASS zero warmup, singular fit, window growth and non-contiguous latents')


def test_spectrum():
    result = subprocess.run([sys.executable, '-I', '-B', __file__], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path[:0] = [str(ROOT),str(EXT),str(EXT/'scripts')]
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [str(ROOT/'launch.py'), '--always-cpu', '--skip-prepare-environment', '--no-download-sd-model', '--data-dir', data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        import modules.processing
        run()
        print("OK")
