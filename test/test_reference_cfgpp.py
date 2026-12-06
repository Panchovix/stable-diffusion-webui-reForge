import contextlib
import importlib
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_reference_module():
    path = os.path.join(ROOT, "extensions-builtin", "forge_preprocessor_reference", "scripts", "forge_reference.py")
    spec = importlib.util.spec_from_file_location("forge_reference", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reference_cfgpp_checks():
    import torch
    import comfy.conds
    import comfy.model_base
    import comfy.samplers
    import comfy.supported_models
    from modules_forge import block_modifiers
    from modules_forge.unet_patcher import UnetPatcher

    mod = load_reference_module()
    checks = {}
    cpu = torch.device("cpu")

    class ToyUNet(torch.nn.Module):
        dtype = torch.float32

        def __init__(self, trace):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.5))
            self.trace = trace

        def forward(self, x, t, context=None, transformer_options=None, **kwargs):
            opts = transformer_options or {}
            b = x.shape[0]
            self.trace.append((b, list(opts.get("cond_or_uncond", []))))

            h = torch.ones((b, 1600, x.shape[2], x.shape[3]), dtype=x.dtype, device=x.device)
            sigmas = opts.get("sigmas", t)
            block_opts = {**opts, "block": ("middle", 0), "sigmas": sigmas}
            if "cond_or_uncond" in block_opts and "sigmas" in block_opts:
                block_modifiers.cond_marks(block_opts)
            for fn in opts.get("block_modifiers", ()):
                h = fn(h, "after", block_opts)

            q = torch.ones((b, 4, 1600), dtype=x.dtype, device=x.device)
            k = torch.ones((b, 4, 1600), dtype=x.dtype, device=x.device)
            v = torch.ones((b, 4, 1600), dtype=x.dtype, device=x.device)
            attn_fn = opts.get("patches_replace", {}).get("attn1", {}).get(("middle", 0, 0))
            if attn_fn is not None:
                attn_opts = {**block_opts, "block_index": 0, "n_heads": 1}
                _ = attn_fn(q, k, v, attn_opts)

            return x * self.scale + h[:, :4] * 0.01

    for name, use_attn, use_adain in (
        ("reference_only", True, False),
        ("reference_adain+attn", True, True),
    ):
        trace = []
        spy_calls = []

        def spy(args):
            spy_calls.append(args["denoised"].shape[0])
            return args["denoised"]

        base_model = comfy.model_base.BaseModel(
            comfy.supported_models.SD15({"disable_unet_model_creation": True}),
            comfy.model_base.ModelType.EPS,
            device=cpu,
        )
        base_model.diffusion_model = ToyUNet(trace)
        unet = UnetPatcher(base_model, cpu, cpu)
        unet.model_options["disable_cfg1_optimization"] = True
        unet.model_options["sampler_post_cfg_function"] = [spy]

        fake_vae = types.SimpleNamespace(encode=lambda pixels: torch.zeros((1, 4, 4, 4), dtype=torch.float32))
        sd_model = types.SimpleNamespace(is_sdxl=False, forge_objects=types.SimpleNamespace(unet=unet, vae=fake_vae))
        process = types.SimpleNamespace(sd_model=sd_model, seeds=[100])
        unit = types.SimpleNamespace(weight=1.0, threshold_a=0.5, guidance_start=0.0, guidance_end=1.0)
        cond_img = torch.zeros((1, 3, 32, 32), dtype=torch.float32)

        prep = mod.PreprocessorReference(name=name, use_attn=use_attn, use_adain=use_adain)
        prep.process_before_every_sampling(process, cond_img, None, unit=unit)
        patched_unet = process.sd_model.forge_objects.unet
        patched_unet.pre_run()

        x = torch.randn((1, 4, 4, 4), generator=torch.Generator().manual_seed(7))
        sigma = torch.tensor([6.0])
        cond = [{"cross_attn": torch.ones((1, 2, 4)), "model_conds": {"c_crossattn": comfy.conds.CONDRegular(torch.ones((1, 2, 4)))}, "uuid": 1}]
        uncond = [{"cross_attn": torch.zeros((1, 2, 4)), "model_conds": {"c_crossattn": comfy.conds.CONDRegular(torch.zeros((1, 2, 4)))}, "uuid": 2}]

        model_options = patched_unet.model_options
        model = patched_unet.model
        cond_scale = 1.5
        seed = 42

        stdout_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf):
            for modifier in model_options.get("conditioning_modifiers", []):
                model, x, sigma, uncond, cond, cond_scale, model_options, seed = modifier(
                    model, x, sigma, uncond, cond, cond_scale, model_options, seed
                )
            spy_after_record = list(spy_calls)
            trace_after_record = list(trace)
            out = comfy.samplers.sampling_function(model, x, sigma, uncond, cond, cond_scale, model_options, seed)

        stdout_text = stdout_buf.getvalue()
        attn_recorded_batch = {k_r.shape[0] for k_r, _ in prep.recorded_attn1.values()}
        h_recorded_batch = {r_std.shape[0] for r_std, _ in prep.recorded_h.values()}
        checks[f"{name}: CFG++ recording runs conditional-only (B=1), skips post-cfg spy, and real pass applies without error"] = (
            spy_after_record == []
            and trace_after_record == [(1, [0])]
            and len(trace) == 2
            and trace[1][0] == 2
            and set(trace[1][1]) == {0, 1}
            and spy_calls == [1]
            and not prep.is_recording_style
            and attn_recorded_batch == {1}
            and (not use_adain or h_recorded_batch == {1})
            and "Error in attn1_proc" not in stdout_text
            and out.shape == (1, 4, 4, 4)
        )
        patched_unet.cleanup()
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
        checks = reference_cfgpp_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_reference_cfgpp():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
