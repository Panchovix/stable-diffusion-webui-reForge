import importlib
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def negative_and_checks():
    import torch
    import comfy.model_base
    import comfy.samplers
    import comfy.supported_models
    from modules import processing, prompt_parser, sd_models, sd_samplers_cfg_denoiser, shared
    from modules_forge.unet_patcher import UnetPatcher

    checks = {}
    cpu = torch.device("cpu")

    class ContextSpyUNet(torch.nn.Module):
        dtype = torch.float32

        def forward(self, x, t, context=None, transformer_options=None, **kwargs):
            # Return the mean of context[:, 0, 0] broadcast so branch outputs reflect the prompt embeddings
            val = context[:, 0, 0].reshape(-1, 1, 1, 1).expand_as(x)
            return x - val

    def make_env():
        base = comfy.model_base.BaseModel(
            comfy.supported_models.SD15({"disable_unet_model_creation": True}),
            comfy.model_base.ModelType.EPS,
            device=cpu,
        )
        base.diffusion_model = ContextSpyUNet()
        unet = UnetPatcher(base, cpu, cpu)
        sd_model = types.SimpleNamespace(
            cond_stage_key="crossattn",
            cond_stage_model_empty_prompt=torch.zeros((1, 77, 4), dtype=torch.float32),
            forge_objects=types.SimpleNamespace(unet=unet),
            sd_checkpoint_info=None,
            is_sdxl=False,
        )
        return sd_model, unet

    class FakeModel:
        sd_checkpoint_info = None
        is_sdxl = False

        def __init__(self):
            self.seen_prompts = []

        def get_learned_conditioning(self, prompts):
            self.seen_prompts.append(list(prompts))
            out = []
            for text in prompts:
                val = 1.0
                if "bad hands" in text:
                    val = 10.0
                elif "blurry" in text:
                    val = 1.0
                elif "good" in text:
                    val = 5.0
                out.append(torch.full((77, 4), val, dtype=torch.float32))
            return torch.stack(out)

    # Check setup_conds uses get_multicond_learned_conditioning for negative prompts with AND
    sd_model, unet = make_env()
    fake_m = FakeModel()
    p_setup = processing.StableDiffusionProcessingTxt2Img(
        sd_model=fake_m,
        prompt="good",
        negative_prompt="bad hands :2 AND blurry :1",
        steps=10,
        sampler_name="Euler",
    )
    p_setup.prompts = ["good"]
    p_setup.negative_prompts = ["bad hands :2 AND blurry :1"]
    with mock.patch.object(sd_models.model_data, "sd_model", fake_m), \
            mock.patch.object(sd_models.model_data, "was_loaded_at_least_once", True):
        p_setup.setup_conds()
    unet.cleanup()
    checks["setup_conds encodes negative_prompts with get_multicond_learned_conditioning"] = (
        isinstance(p_setup.uc, prompt_parser.MulticondLearnedConditioning)
        and len(p_setup.uc.batch[0]) == 2
        and [sub.weight for sub in p_setup.uc.batch[0]] == [2.0, 1.0]
    )

    # Check plain negative prompt without AND uses A1111 get_learned_conditioning and preserves ':1.3'
    fake_plain = FakeModel()
    p_plain = processing.StableDiffusionProcessingTxt2Img(
        sd_model=fake_plain,
        prompt="good",
        negative_prompt="lowres, bad anatomy:1.3",
        enable_hr=True,
        hr_prompt="good",
        hr_negative_prompt="lowres, bad anatomy:1.3",
        steps=10,
        sampler_name="Euler",
    )
    p_plain.prompts = ["good"]
    p_plain.negative_prompts = ["lowres, bad anatomy:1.3"]
    p_plain.hr_prompts = ["good"]
    p_plain.hr_negative_prompts = ["lowres, bad anatomy:1.3"]
    p_plain.hr_upscale_to_x = 512
    p_plain.hr_upscale_to_y = 512
    p_plain.hr_extra_network_data = {}
    with mock.patch.object(sd_models.model_data, "sd_model", fake_plain), \
            mock.patch.object(sd_models.model_data, "was_loaded_at_least_once", True), \
            mock.patch.dict(shared.opts.data, {"hires_fix_use_firstpass_conds": True}):
        p_plain.setup_conds()
    expected_uc = prompt_parser.get_learned_conditioning(fake_plain, ["lowres, bad anatomy:1.3"], 10)
    checks["negative_prompt without AND keeps A1111 list[list[ScheduledPromptConditioning]] and preserves ':1.3'"] = (
        not isinstance(p_plain.uc, prompt_parser.MulticondLearnedConditioning)
        and isinstance(p_plain.uc, list)
        and isinstance(p_plain.uc[0][0], prompt_parser.ScheduledPromptConditioning)
        and torch.equal(p_plain.uc[0][0].cond, expected_uc[0][0].cond)
        and not isinstance(p_plain.hr_uc, prompt_parser.MulticondLearnedConditioning)
        and isinstance(p_plain.hr_uc, list)
        and isinstance(p_plain.hr_uc[0][0], prompt_parser.ScheduledPromptConditioning)
        and torch.equal(p_plain.hr_uc[0][0].cond, expected_uc[0][0].cond)
        and ["lowres, bad anatomy:1.3"] in fake_plain.seen_prompts
    )

    # Check mixed batch: prompt with AND splits while prompt without AND stays literal A1111 (preserving ':1.3'),
    # and positive prompts still parse ':1.3' as weight 1.3
    mixed_neg = ["lowres AND blurry", "lowres, bad anatomy:1.3"]
    res_idx, flat_neg, _ = prompt_parser.get_multicond_prompt_list(mixed_neg, is_negative=True)
    pos_idx, flat_pos, _ = prompt_parser.get_multicond_prompt_list(["a cat:1.3"], is_negative=False)

    fake_mixed = FakeModel()
    p_mixed = processing.StableDiffusionProcessingTxt2Img(
        sd_model=fake_mixed,
        prompt="good",
        negative_prompt=mixed_neg,
        batch_size=2,
        steps=10,
        sampler_name="Euler",
    )
    p_mixed.prompts = ["good", "good"]
    p_mixed.negative_prompts = mixed_neg
    with mock.patch.object(sd_models.model_data, "sd_model", fake_mixed), \
            mock.patch.object(sd_models.model_data, "was_loaded_at_least_once", True):
        p_mixed.setup_conds()

    checks["mixed negative batch splits AND prompt, preserves literal ':1.3' with weight 1.0 on non-AND prompt, and keeps positive ':1.3' weight"] = (
        [(flat_neg[i], w) for i, w in res_idx[0]] == [("lowres", 1.0), (" blurry", 1.0)]
        and [(flat_neg[i], w) for i, w in res_idx[1]] == [("lowres, bad anatomy:1.3", 1.0)]
        and [(flat_pos[i], w) for i, w in pos_idx[0]] == [("a cat", 1.3)]
        and isinstance(p_mixed.uc, prompt_parser.MulticondLearnedConditioning)
        and [sub.weight for sub in p_mixed.uc.batch[0]] == [1.0, 1.0]
        and [sub.weight for sub in p_mixed.uc.batch[1]] == [1.0]
        and any("lowres, bad anatomy:1.3" in batch for batch in fake_mixed.seen_prompts)
    )

    for batch_size in (1, 2):
        sd_model, unet = make_env()
        unet.pre_run()
        wrap = types.SimpleNamespace(inner_model=sd_model)

        class Denoiser(sd_samplers_cfg_denoiser.CFGDenoiser):
            @property
            def inner_model(self):
                return wrap

        denoiser = Denoiser(types.SimpleNamespace(sampler_extra_args={}, last_latent=None))
        denoiser.p = types.SimpleNamespace(
            is_hr_pass=False,
            seeds=[1] * batch_size,
            scripts=None,
            extra_generation_params={},
            refiner_switch_at=None,
            refiner_checkpoint_info=None,
        )
        denoiser.steps = denoiser.total_steps = 10
        denoiser.step = 0
        denoiser.need_last_noise_uncond = True

        fake_clip = FakeModel()
        cond = prompt_parser.get_multicond_learned_conditioning(fake_clip, ["good"] * batch_size, 10)
        uncond = prompt_parser.get_multicond_learned_conditioning(fake_clip, ["bad hands :2 AND blurry :1"] * batch_size, 10)

        seen_conds = []
        orig_calc = comfy.samplers.calc_cond_batch

        def spy_calc(model, conds, x_in, timestep, model_options):
            seen_conds.append(conds)
            return orig_calc(model, conds, x_in, timestep, model_options)

        x = torch.zeros((batch_size, 4, 4, 4), dtype=torch.float32)
        sigma = torch.tensor([1.0] * batch_size)
        with mock.patch.object(sd_models.model_data, "sd_model", sd_model), \
                mock.patch.object(sd_models.model_data, "was_loaded_at_least_once", True), \
                mock.patch.object(comfy.samplers, "calc_cond_batch", spy_calc):
            out = denoiser(x, sigma, uncond, cond, 1.0, 0.0, None)

        # In ContextSpyUNet with x=0, denoised = context[:, 0, 0].
        # For cond: 5.0. For uncond: (2 * 10.0 + 1 * 1.0) / 3 = 7.0.
        # At cond_scale=1.0, sampling_function returns cond_pred (= 5.0),
        # while at cond_scale=2.0 it would return 7.0 + 2 * (5.0 - 7.0) = 3.0.
        # Let's also check cond_scale=2.0 explicitly in a second call!
        with mock.patch.object(sd_models.model_data, "sd_model", sd_model), \
                mock.patch.object(sd_models.model_data, "was_loaded_at_least_once", True), \
                mock.patch.object(comfy.samplers, "calc_cond_batch", spy_calc):
            out_cfg2 = denoiser(x, sigma, uncond, cond, 2.0, 0.0, None)

        uncond_branches = seen_conds[-1][1]
        checks[f"negative AND batch_size={batch_size} passes 2 weighted uncond branches (2:1) and combines proportionally"] = (
            len(uncond_branches) == 2
            and [b["strength"] for b in uncond_branches] == [2.0, 1.0]
            and all(b["cross_attn"].shape[0] == batch_size for b in uncond_branches)
            and torch.allclose(out, torch.full_like(out, 5.0))
            and torch.allclose(out_cfg2, torch.full_like(out_cfg2, 3.0))
            and denoiser.last_noise_uncond.shape == x.shape
        )
        unet.cleanup()

    # pad_cond_uncond with different lengths between cond (154) and uncond (77)
    sd_model, unet = make_env()
    unet.pre_run()
    wrap = types.SimpleNamespace(inner_model=sd_model)

    class DenoiserPad(sd_samplers_cfg_denoiser.CFGDenoiser):
        @property
        def inner_model(self):
            return wrap

    denoiser_pad = DenoiserPad(types.SimpleNamespace(sampler_extra_args={}, last_latent=None))
    denoiser_pad.p = types.SimpleNamespace(
        is_hr_pass=False, seeds=[1], scripts=None, extra_generation_params={},
        refiner_switch_at=None, refiner_checkpoint_info=None,
    )
    denoiser_pad.steps = denoiser_pad.total_steps = 10
    denoiser_pad.step = 0

    cond_long = prompt_parser.MulticondLearnedConditioning(
        (1,), [[prompt_parser.ComposableScheduledPromptConditioning([prompt_parser.ScheduledPromptConditioning(10, torch.full((154, 4), 5.0))])]]
    )
    uncond_short = prompt_parser.MulticondLearnedConditioning(
        (1,), [[
            prompt_parser.ComposableScheduledPromptConditioning([prompt_parser.ScheduledPromptConditioning(10, torch.full((77, 4), 10.0))], weight=2.0),
            prompt_parser.ComposableScheduledPromptConditioning([prompt_parser.ScheduledPromptConditioning(10, torch.full((77, 4), 1.0))], weight=1.0),
        ]]
    )
    with mock.patch.object(sd_models.model_data, "sd_model", sd_model), \
            mock.patch.object(sd_models.model_data, "was_loaded_at_least_once", True), \
            mock.patch.dict(shared.opts.data, {"pad_cond_uncond": True, "pad_cond_uncond_v0": False}):
        out_pad = denoiser_pad(torch.zeros((1, 4, 4, 4)), torch.tensor([1.0]), uncond_short, cond_long, 2.0, 0.0, None)
    checks["pad_cond_uncond aligns mismatched token lengths when uncond uses AND composition"] = (
        denoiser_pad.padded_cond_uncond is True and torch.allclose(out_pad, torch.full_like(out_pad, 3.0))
    )
    unet.cleanup()

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = negative_and_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_negative_and():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
