"""Early timetable errors and model cleanup on failed FlowMatch draws."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import os
import subprocess
import sys
import tempfile

import torch


def run():
    from comfy.model_base import ModelType, model_sampling
    from modules import sd_models, sd_samplers, sd_samplers_kdiffusion as kdiff, sd_samplers_timesteps as timesteps, shared
    from modules_forge import forge_alter_samplers, sampling_host, sampling_link

    def request(**fields):
        defaults = dict(
            scheduler="FlowMatch", sampler_name="Euler", sampler_noise_scheduler_override=None,
            steps=5, width=16, height=16, batch_size=1, cfg_scale=5., seeds=[9],
            denoising_strength=0.5, is_hr_pass=False, extra_generation_params={},
        )
        return SimpleNamespace(**(defaults | fields))

    def reject(fn, *args, message="FlowMatch"):
        try:
            fn(*args)
        except ValueError as exc:
            assert message in str(exc), str(exc)
        else:
            raise AssertionError(f"Expected rejection containing {message!r}")

    x = torch.zeros(1, 4, 2, 2)
    flow = model_sampling(SimpleNamespace(sampling_settings={"shift": 3.0}), ModelType.FLOW)
    unet = SimpleNamespace(load_device="cpu", get_model_object=lambda _: flow)
    objects = SimpleNamespace(unet=unet)
    sd_model = SimpleNamespace(forge_objects=objects, alphas_cumprod=torch.ones(1000))
    timetable = object.__new__(timesteps.CompVisSampler)
    timetable.model_wrap = SimpleNamespace(inner_model=sd_model)
    timetable.model_wrap_cfg = SimpleNamespace(mask=None, nmask=None)
    config = SimpleNamespace(options={})
    timetable.config = config
    timetable.func = lambda x, timesteps: x
    timetable.initialize = lambda p: {}
    timetable.callback_state = None
    timetable.s_min_uncond = 0

    with patch.object(timesteps, "sampling_prepare") as prepare, \
         patch.object(timesteps, "sampling_cleanup") as cleanup, \
         patch.object(sampling_link, "move_alphas_cumprod") as move:
        reject(timetable.sample, request(), x, None, None)
        reject(timetable.sample_img2img,
               request(scheduler="Normal", is_hr_pass=True, hr_scheduler="FlowMatchEulerDiscrete"), x, x, None, None)
        prepare.assert_not_called()
        cleanup.assert_not_called()
        move.assert_not_called()
    print("PASS FlowMatch timesteps rejection before UNet preparation and alpha transfer")

    # A failure after preparing a timestep sampler restores both its resources and alpha tensor.
    with patch.object(sd_models.model_data, "sd_model", sd_model), \
         patch.object(timesteps, "sampling_prepare"), patch.object(timesteps, "sampling_cleanup") as cleanup, \
         patch.object(sampling_link, "move_alphas_cumprod", return_value=object()) as move, \
         patch.object(sampling_link, "restore_alphas_cumprod") as restore, \
         patch.object(timetable, "get_timesteps", side_effect=ValueError("test failure")):
        for method, inputs in ((timetable.sample, (x, None, None)), (timetable.sample_img2img, (x, x, None, None))):
            cleanup.reset_mock()
            restore.reset_mock()
            reject(method, request(scheduler="Normal"), *inputs, message="test failure")
            cleanup.assert_called_once_with(unet)
            restore.assert_called_once_with(move.return_value)
    print("PASS timestep failure after preparation cleans up and restores alpha transfer")

    def sigma_sampler(cls):
        sampler = object.__new__(cls)
        sampler.config = config
        sampler.func = lambda x, sigmas: x
        sampler.model_wrap = SimpleNamespace(inner_model=sd_model, sigmas=flow.sigmas, log_sigmas=flow.sigmas.log())
        sampler.model_wrap_cfg = SimpleNamespace(mask=None, nmask=None)
        sampler.model = sd_model
        sampler.unet = unet
        sampler.scheduler_name = "FlowMatch"
        return sampler

    with patch.object(sd_models.model_data, "sd_model", sd_model), \
         patch.object(kdiff, "sampling_prepare") as prepare, patch.object(kdiff, "sampling_cleanup") as cleanup:
        for cls in (kdiff.KDiffusionSampler, forge_alter_samplers.AlterSampler):
            sampler = sigma_sampler(cls)
            for method, inputs in ((sampler.sample, (x, None, None)), (sampler.sample_img2img, (x, x, None, None))):
                prepare.reset_mock()
                cleanup.reset_mock()
                reject(method, request(use_beta_sigmas=True, use_karras_sigmas=True), *inputs,
                       message="allows only one")
                prepare.assert_called_once_with(unet, x=x)
                cleanup.assert_called_once_with(unet)
    print("PASS failed FlowMatch grid generation cleans up KDiff and Alter in txt2img and img2img")

    sampler = sigma_sampler(kdiff.KDiffusionSampler)
    grid = torch.linspace(1, 0, 6)
    stage_input = (unet, x, grid, grid, 5, 0, None, None, None, None)
    with patch.object(sampler, "launch_sampling", create=True) as launch, \
         patch.object(sd_samplers, "create_sampler") as create:
        for p in (request(refiner_sampler="DDIM", refiner_switch_at=0.5),
                  request(scheduler="Normal", refiner_sampler="DDIM",
                          refiner_scheduler="FlowMatchEulerDiscrete", refiner_switch_at=0.5)):
            reject(sampler._run_with_refiner_split, p, *stage_input)
        launch.assert_not_called()
        create.assert_not_called()

    p = request(refiner_sampler="DDIM", refiner_scheduler="Normal", refiner_switch_at=0.5)
    sampler.launch_sampling = lambda steps, fn: fn()
    sampler._build_kdiffusion_kwargs = lambda *args, **kwargs: {}
    sampler.s_min_uncond = 0
    observed = []

    def observe(sampler_obj, unet, latent, sigmas, kwargs, *, seed):
        observed.append((sampler_obj, sigmas))
        return latent

    with patch.object(sd_models.model_data, "sd_model", sd_model), \
         patch.object(sd_samplers, "create_sampler", return_value=timetable), \
         patch.object(kdiff, "sampling_prepare"), \
         patch.object(sampling_host, "sample_a1111", side_effect=observe), \
         patch.object(sampling_link, "move_alphas_cumprod", return_value=object()) as move, \
         patch.object(sampling_link, "restore_alphas_cumprod") as restore:
        sampler._run_with_refiner_split(p, *stage_input)
        assert [stage[0] for stage in observed] == [sampler, timetable]
        assert not observed[-1][1].is_floating_point()
        restore.assert_called_once_with(move.return_value)
    print("PASS refiner validates its own effective schedule before switching")

    alter = sigma_sampler(forge_alter_samplers.AlterSampler)
    alter.sampler_name = "euler_comfy"
    alter.launch_sampling = lambda steps, fn: fn()
    p = request(scheduler="Simple", refiner_scheduler="FlowMatch", refiner_switch_at=0.0,
                use_beta_sigmas=True, use_karras_sigmas=True)
    with patch.object(sd_models.model_data, "sd_model", sd_model), \
         patch.object(kdiff, "sampling_prepare") as prepare, patch.object(kdiff, "sampling_cleanup") as cleanup:
        reject(alter.sample, p, x, None, None, message="allows only one")
        prepare.assert_called_once_with(unet, x=x)
        cleanup.assert_called_once_with(unet)
        assert p.scheduler == alter.scheduler_name == "Simple"
        assert p.extra_generation_params.get("Schedule type") != "FlowMatch"
    print("PASS invalid refiner flags clean up and restore the base scheduler")

    def bad_grid(p, n):
        raise ValueError("FlowMatch invalid grid")

    sd_model.forge_objects_after_applying_lora = SimpleNamespace(shallow_copy=lambda: objects)
    p = request(sd_model=sd_model, rng=SimpleNamespace(next=lambda: x))
    a1111 = SimpleNamespace(get_sigmas=bad_grid)
    with patch.object(sampling_link, "patch_unet"), patch.object(sd_samplers, "create_sampler", return_value=a1111), \
         patch.object(kdiff, "sampling_prepare") as prepare, patch.object(kdiff, "sampling_cleanup") as cleanup:
        reject(sampling_host.sample_processing, p, "nativo-ab")
        prepare.assert_called_once_with(unet, x=x)
        cleanup.assert_called_once_with(unet)
    print("PASS failed FlowMatch grid generation cleans up the native adapter")


def test_flow_match_cleanup():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [str(root / "launch.py"), "--always-cpu", "--skip-prepare-environment",
                    "--no-download-sd-model", "--disable-extra-extensions", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        import modules.processing
        run()
        print("OK")
