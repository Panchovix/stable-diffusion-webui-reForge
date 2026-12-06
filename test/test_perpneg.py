import importlib
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def perpneg_checks():
    import torch
    import comfy.model_base
    import comfy.model_patcher
    import comfy.samplers
    import comfy.supported_models
    from modules import processing, prompt_parser, sd_models, sd_samplers_cfg_denoiser
    from modules_forge.comfy_recipes import perpneg
    from modules_forge.unet_patcher import UnetPatcher

    checks = {}
    cpu = torch.device("cpu")

    # 1) Direct perpneg.perp_neg orthogonality: torch.sum(perp * pos) ~= 0
    x = torch.zeros((1, 4, 4, 4), dtype=torch.float32)
    nocond = torch.zeros((1, 4, 4, 4), dtype=torch.float32)
    pos_pred = torch.zeros((1, 4, 4, 4), dtype=torch.float32)
    pos_pred[:, 0] = 1.0  # pos direction along channel 0
    neg_pred = torch.zeros((1, 4, 4, 4), dtype=torch.float32)
    neg_pred[:, 0] = 2.0
    neg_pred[:, 1] = 3.0  # orthogonal component along channel 1
    cfg_out = perpneg.perp_neg(x, pos_pred, neg_pred, nocond, neg_scale=1.5, cond_scale=2.0)
    # pos = pos_pred - nocond; perp = (0, 3, 0, 0); cfg_out = 2.0 * (pos - 1.5 * perp)
    recovered_perp = (pos_pred - cfg_out / 2.0) / 1.5
    checks["perpneg.perp_neg subtracts only the component orthogonal to pos"] = (
        abs(torch.sum(recovered_perp * pos_pred).item()) < 1e-5
        and torch.allclose(cfg_out[:, 0], torch.full_like(cfg_out[:, 0], 2.0))
        and torch.allclose(cfg_out[:, 1], torch.full_like(cfg_out[:, 1], -9.0))
    )

    # 2) perp_neg_patch and perp_neg_guider on dummy CPU model
    class DummyUNet(torch.nn.Module):
        dtype = torch.float32

        def forward(self, x_in, t, context=None, **kwargs):
            # Map context[:, 0, :2] into output channels 0..1 as x0-style prediction delta
            delta = torch.zeros_like(x_in)
            delta[:, 0] = context[:, 0, 0].reshape(-1, 1, 1)
            delta[:, 1] = context[:, 0, 1].reshape(-1, 1, 1)
            return x_in - delta

    base = comfy.model_base.BaseModel(
        comfy.supported_models.SD15({"disable_unet_model_creation": True}),
        comfy.model_base.ModelType.EPS,
        device=cpu,
    )
    base.diffusion_model = DummyUNet()
    unet = comfy.model_patcher.ModelPatcher(base, cpu, cpu)

    def make_cond(v0, v1):
        t = torch.zeros((1, 77, 4), dtype=torch.float32)
        t[:, :, 0] = v0
        t[:, :, 1] = v1
        return [[t, {}]]

    pos_c = make_cond(1.0, 0.0)
    neg_c = make_cond(2.0, 3.0)
    empty_c = make_cond(0.0, 0.0)

    patched = perpneg.perp_neg_patch(unet, empty_c, neg_scale=1.5)
    guider = perpneg.perp_neg_guider(unet, pos_c, neg_c, empty_c, cfg=2.0, neg_scale=1.5)
    checks["perp_neg_patch sets sampler_cfg_function and perp_neg_guider builds Guider_PerpNeg"] = (
        "sampler_cfg_function" in patched.model_options
        and isinstance(guider, perpneg.Guider_PerpNeg)
        and guider.cfg == 2.0
        and guider.neg_scale == 1.5
    )

    # Execute Guider_PerpNeg.predict_noise on CPU
    unet.pre_run()
    guider.inner_model = base
    guider.conds = {
        "positive": comfy.samplers.encode_model_conds(base.extra_conds, comfy.sampler_helpers.convert_cond(pos_c), x, cpu, "positive"),
        "negative": comfy.samplers.encode_model_conds(base.extra_conds, comfy.sampler_helpers.convert_cond(neg_c), x, cpu, "negative"),
        "empty_negative_prompt": comfy.samplers.encode_model_conds(base.extra_conds, comfy.sampler_helpers.convert_cond(empty_c), x, cpu, "negative"),
    }
    pred = guider.predict_noise(x, torch.tensor([1.0]), model_options={})
    checks["Guider_PerpNeg.predict_noise matches perpneg.perp_neg output on CPU"] = torch.allclose(pred, cfg_out)

    # Execute perp_neg_patch via sampling_function
    pos_proc = comfy.samplers.encode_model_conds(base.extra_conds, comfy.sampler_helpers.convert_cond(pos_c), x, cpu, "positive")
    neg_proc = comfy.samplers.encode_model_conds(base.extra_conds, comfy.sampler_helpers.convert_cond(neg_c), x, cpu, "negative")
    patched_pred = comfy.samplers.sampling_function(base, x, torch.tensor([1.0]), neg_proc, pos_proc, 2.0, patched.model_options)
    checks["perp_neg_patch via sampling_function matches perpneg.perp_neg output on CPU"] = torch.allclose(patched_pred, cfg_out)
    unet.cleanup()

    # 3) AND_PERP parser
    cleaned, clauses, has_perp = prompt_parser.extract_perp_neg_clauses([
        "portrait AND_PERP deformed:-1.2",
        "portrait AND landscape:1.5 AND_PERP ugly:0.8 AND_PERP blurry",
        "normal prompt AND another:0.5",
    ])
    checks["extract_perp_neg_clauses parses negative/positive weights and leaves normal prompts and AND untouched"] = (
        has_perp is True
        and cleaned == ["portrait", "portrait AND landscape:1.5", "normal prompt AND another:0.5"]
        and clauses == [[("deformed", 1.2)], [("ugly", 0.8), ("blurry", 1.0)], []]
    )
    plain, plain_clauses, plain_has = prompt_parser.extract_perp_neg_clauses(["a cat", "dog AND bird:0.5"])
    checks["extract_perp_neg_clauses is a no-op when AND_PERP is absent"] = (
        plain_has is False and plain == ["a cat", "dog AND bird:0.5"] and plain_clauses == [[], []]
    )

    # 4) End-to-end setup_conds + CFGDenoiser.forward with AND_PERP (empty & non-empty negative prompt)
    class FakeSDModel:
        cond_stage_key = "crossattn"
        sd_checkpoint_info = None
        is_sdxl = False
        cond_stage_model_empty_prompt = torch.zeros((1, 77, 4), dtype=torch.float32)

        def __init__(self, u_patcher):
            self.forge_objects = types.SimpleNamespace(unet=u_patcher)

        def get_learned_conditioning(self, prompts):
            out = []
            for text in prompts:
                t = torch.zeros((77, 4), dtype=torch.float32)
                if "portrait" in text:
                    t[:, 0] = 1.0
                elif "deformed" in text:
                    t[:, 0] = 2.0
                    t[:, 1] = 3.0
                elif "negbase" in text:
                    t[:, 0] = 0.0
                out.append(t)
            return torch.stack(out)

    for neg_text in ("", "negbase"):
        u_patcher = UnetPatcher(base, cpu, cpu)
        u_patcher.pre_run()
        fake_sd = FakeSDModel(u_patcher)
        p = processing.StableDiffusionProcessingTxt2Img(
            sd_model=fake_sd,
            prompt="portrait AND_PERP deformed:-1.5",
            negative_prompt=neg_text,
            steps=10,
            sampler_name="Euler",
        )
        p.prompts = ["portrait AND_PERP deformed:-1.5"]
        p.negative_prompts = [neg_text]
        with mock.patch.object(sd_models.model_data, "sd_model", fake_sd), \
                mock.patch.object(sd_models.model_data, "was_loaded_at_least_once", True):
            p.setup_conds()

            wrap = types.SimpleNamespace(inner_model=fake_sd)

            class Denoiser(sd_samplers_cfg_denoiser.CFGDenoiser):
                @property
                def inner_model(self):
                    return wrap

            denoiser = Denoiser(types.SimpleNamespace(sampler_extra_args={}, last_latent=None))
            denoiser.p = types.SimpleNamespace(
                is_hr_pass=False,
                seeds=[1],
                scripts=None,
                extra_generation_params={},
                refiner_switch_at=None,
                refiner_checkpoint_info=None,
                perp_uc=p.perp_uc,
                perp_neg_scale=p.perp_neg_scale,
            )
            denoiser.steps = denoiser.total_steps = 10
            denoiser.step = 0
            out_e2e = denoiser(x, torch.tensor([1.0]), p.uc, p.c, 2.0, 0.0, None)

        checks[f"AND_PERP end-to-end CFGDenoiser with negative_prompt={neg_text!r} applies orthogonal Perp-Neg"] = (
            p.perp_neg_scale == 1.5
            and torch.allclose(out_e2e, cfg_out)
        )
        u_patcher.cleanup()

    # Hires fix: separate hr_perp_uc / hr_perp_neg_scale without clobbering first-pass perp_uc / perp_neg_scale
    from modules import shared
    for hr_prompt_val, exp_hr_scale in (("", 1.5), ("a photo of a cat", 0.0)):
        u_hr = UnetPatcher(base, cpu, cpu)
        u_hr.pre_run()
        fake_sd_hr = FakeSDModel(u_hr)
        p_hr = processing.StableDiffusionProcessingTxt2Img(
            sd_model=fake_sd_hr,
            prompt="portrait AND_PERP deformed:-1.5",
            negative_prompt="bad",
            enable_hr=True,
            hr_prompt=hr_prompt_val,
            hr_negative_prompt="bad",
            steps=10,
            sampler_name="Euler",
        )
        p_hr.prompts = ["portrait AND_PERP deformed:-1.5"]
        p_hr.negative_prompts = ["bad"]
        p_hr.hr_prompts = [hr_prompt_val if hr_prompt_val else "portrait AND_PERP deformed:-1.5"]
        p_hr.hr_negative_prompts = ["bad"]
        p_hr.hr_upscale_to_x = 64
        p_hr.hr_upscale_to_y = 64
        p_hr.hr_extra_network_data = {}
        with mock.patch.object(sd_models.model_data, "sd_model", fake_sd_hr), \
                mock.patch.object(sd_models.model_data, "was_loaded_at_least_once", True), \
                mock.patch.dict(shared.opts.data, {"hires_fix_use_firstpass_conds": True}):
            p_hr.setup_conds()
        checks[f"enable_hr=True hr_prompt={hr_prompt_val!r} keeps first-pass perp_neg_scale=1.5 and sets hr_perp_neg_scale={exp_hr_scale}"] = (
            p_hr.perp_neg_scale == 1.5
            and p_hr.perp_uc is not None
            and p_hr.hr_perp_neg_scale == exp_hr_scale
            and ((p_hr.hr_perp_uc is not None) if exp_hr_scale > 0 else (p_hr.hr_perp_uc is None))
            and p_hr.extra_generation_params.get("Perp-Neg scale") == 1.5
        )
        u_hr.cleanup()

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
        checks = perpneg_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_perpneg():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
