import importlib
import os
import subprocess
import sys
import tempfile
import types

import gradio as gr
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_freeu_module():
    path = os.path.join(ROOT, "extensions-builtin", "sd_forge_classic_unet_tweaks", "scripts", "classic_unet_tweaks.py")
    spec = importlib.util.spec_from_file_location("classic_unet_tweaks", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_dummy_p():
    import comfy.model_patcher
    import comfy.model_sampling

    class ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model_config = types.SimpleNamespace(unet_config={"model_channels": 4})
            self.model_sampling = comfy.model_sampling.ModelSamplingDiscrete()

    patcher = comfy.model_patcher.ModelPatcher(
        ToyModel(),
        load_device=torch.device("cpu"),
        offload_device=torch.device("cpu"),
    )
    return types.SimpleNamespace(
        sd_model=types.SimpleNamespace(
            forge_objects=types.SimpleNamespace(unet=patcher),
        ),
        extra_generation_params={},
    )


def run_checks():
    mod = load_freeu_module()
    script = mod.ClassicUnetTweaksForForge()
    checks = {}

    # 1. UI components + infotext_fields
    with gr.Blocks():
        all_components = script.ui()
    components = all_components[:7]
    checks["ui returns 7 FreeU components in consolidated Classic UNet Tweaks and registers infotext_fields"] = (
        len(all_components) == 48
        and len(components) == 7
        and components[5].label == "Start step"
        and components[6].label == "End step"
        and len(script.freeu_infotext_fields) == 7
    )

    # Verify infotext paste lambdas for defaults and explicit step values
    parsed_old = {"freeu_enabled": "True", "freeu_b1": "1.2", "freeu_b2": "1.3", "freeu_s1": "0.8", "freeu_s2": "0.7"}
    parsed_new = dict(parsed_old, freeu_start="0.25", freeu_end="0.75")
    parsed_off = {"Steps": "20"}
    checks["infotext_fields restore freeu_start/freeu_end defaults and explicit values cleanly"] = (
        script.freeu_infotext_fields[0][1](parsed_old) is True
        and script.freeu_infotext_fields[0][1](parsed_off) is False
        and script.freeu_infotext_fields[5][1](parsed_old) == 0.0
        and script.freeu_infotext_fields[6][1](parsed_old) == 1.0
        and script.freeu_infotext_fields[5][1](parsed_new) == 0.25
        and script.freeu_infotext_fields[6][1](parsed_new) == 0.75
    )

    # 2. Backward-compatible 5-arg invocation omits freeu_start/freeu_end from infotext
    p5 = make_dummy_p()
    script.apply_freeu(p5, True, 1.5, 1.4, 0.9, 0.8)
    checks["5-arg backward compat applies patch and omits freeu_start/freeu_end at defaults"] = (
        "output_block_patch" in p5.sd_model.forge_objects.unet.model_options.get("transformer_options", {}).get("patches", {})
        and p5.extra_generation_params == {
            "freeu_enabled": True,
            "freeu_b1": 1.5,
            "freeu_b2": 1.4,
            "freeu_s1": 0.9,
            "freeu_s2": 0.8,
        }
    )

    # 3. 7-arg sigma gating: active inside [sigma_end, sigma_start], pass-through outside
    p7 = make_dummy_p()
    ms = p7.sd_model.forge_objects.unet.get_model_object("model_sampling")
    script.apply_freeu(p7, True, 1.5, 1.4, 0.9, 0.8, 0.25, 0.75)
    patch_fn = p7.sd_model.forge_objects.unet.model_options["transformer_options"]["patches"]["output_block_patch"][-1]

    sigma_high = float(ms.percent_to_sigma(0.10))
    sigma_mid = float(ms.percent_to_sigma(0.50))
    sigma_low = float(ms.percent_to_sigma(0.90))

    h = torch.linspace(0.0, 1.0, 1 * 16 * 8 * 8).reshape(1, 16, 8, 8)
    hsp = torch.linspace(-1.0, 1.0, 1 * 16 * 8 * 8).reshape(1, 16, 8, 8)
    h_high, hsp_high = patch_fn(h.clone(), hsp.clone(), {"sigmas": torch.tensor([sigma_high])})
    h_mid, hsp_mid = patch_fn(h.clone(), hsp.clone(), {"sigmas": torch.tensor([sigma_mid])})
    h_low, hsp_low = patch_fn(h.clone(), hsp.clone(), {"sigmas": torch.tensor([sigma_low])})

    checks["7-arg sigma gating passes through outside [Start step, End step] and modifies inside"] = (
        torch.equal(h_high, h)
        and torch.equal(hsp_high, hsp)
        and torch.equal(h_low, h)
        and torch.equal(hsp_low, hsp)
        and torch.isfinite(h_mid).all().item()
        and torch.isfinite(hsp_mid).all().item()
        and (not torch.equal(h_mid, h) or not torch.equal(hsp_mid, hsp))
        and p7.extra_generation_params.get("freeu_start") == 0.25
        and p7.extra_generation_params.get("freeu_end") == 0.75
    )

    # 3b. Constant / 1x1 feature map (e.g. 64x64 SD1.5 deepest block) must not produce NaN
    h_1x1 = torch.ones((1, 16, 1, 1))
    hsp_1x1 = torch.ones((1, 16, 1, 1))
    h_1x1_out, hsp_1x1_out = patch_fn(h_1x1.clone(), hsp_1x1.clone(), {"sigmas": torch.tensor([sigma_mid])})
    h_const = torch.ones((1, 16, 8, 8))
    hsp_const = torch.ones((1, 16, 8, 8))
    h_const_out, hsp_const_out = patch_fn(h_const.clone(), hsp_const.clone(), {"sigmas": torch.tensor([sigma_mid])})
    checks["freeu_v2 avoids 0/0 NaN on 1x1 and spatially constant feature maps"] = (
        torch.isfinite(h_1x1_out).all().item()
        and torch.isfinite(hsp_1x1_out).all().item()
        and torch.isfinite(h_const_out).all().item()
        and torch.isfinite(hsp_const_out).all().item()
    )

    # 4. freeu_start >= freeu_end is a no-op
    p_noop = make_dummy_p()
    orig_unet = p_noop.sd_model.forge_objects.unet
    script.apply_freeu(p_noop, True, 1.5, 1.4, 0.9, 0.8, 0.6, 0.6)
    checks["freeu_start >= freeu_end skips patching and infotext"] = (
        p_noop.sd_model.forge_objects.unet is orig_unet
        and p_noop.extra_generation_params == {}
    )

    # 5. XYZ overrides for freeu_start / freeu_end
    p_xyz = make_dummy_p()
    mod.set_value(p_xyz, 0.2, None, field="freeu_start")
    mod.set_value(p_xyz, 0.8, None, field="freeu_end")
    script.apply_freeu(p_xyz, True, 1.5, 1.4, 0.9, 0.8, 0.0, 1.0)
    checks["xyz overrides apply freeu_start and freeu_end"] = (
        p_xyz.extra_generation_params.get("freeu_start") == 0.2
        and p_xyz.extra_generation_params.get("freeu_end") == 0.8
    )

    failed = [name for name, ok in checks.items() if not ok]
    for name, ok in checks.items():
        print(f"{'ok' if ok else 'FAIL'}  {name}")
    return len(failed)


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        failed = run_checks()
    if failed:
        print("FAILED:", failed)
        return 1
    print("OK")
    return 0


def test_freeu_steps():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
