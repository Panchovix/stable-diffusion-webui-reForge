"""CPU regressions for deferred and loaded sampling controls."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def sdxl(channels=4):
    return {
        "model.diffusion_model.input_blocks.0.0.weight": {"shape": [320, channels, 3, 3]},
        "model.diffusion_model.out.2.weight": {"shape": [channels, 320, 3, 3]},
        "model.diffusion_model.label_emb.0.0.weight": {"shape": [1280, 2816]},
        "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight": {"shape": [640, 2048]},
    }


def run_checks(tmp):
    import torch

    import comfy.model_sampling
    import comfy.supported_models
    from comfy.model_base import ModelType
    from modules import sd_models, sd_models_config, shared
    from modules_forge import families, family_controls as fc, forge_loader as loader, sampling_link, sr_tools
    from modules_forge.comfy_recipes import model_advanced

    eps = {"modelspec.prediction_type": "epsilon"}
    chenkin = dict(eps, **{"modelspec.title": "Chenkin-RF-0.3-Final"})
    mugen = "Mugen_SDXL_F2vae1.safetensors"
    detect = loader.detect_sampling_info

    def header(path, sd, metadata):
        # Only the safetensors header is read. There is no tensor payload.
        buf = json.dumps({**sd, "__metadata__": metadata}).encode()
        path.write_bytes(len(buf).to_bytes(8, "little") + buf)

    for name, meta, channels, expected, source in [
        ("renamed.safetensors", chenkin, 4, 3.0, "model title"),
        ("XL-Rectified-Flow.safetensors", eps, 4, 3.0, "filename"),
        (mugen, eps, 32, 4.5, "filename"),
        ("NoobAI Flux2VAE RF v0.3.safetensors", eps, 32, 4.5, "filename"),
        ("custom.safetensors", {"prediction_type": "flow"}, 4, 3.0, "metadata"),
        (mugen, dict(eps, flow_shift="6.25"), 32, 6.25, "filename"),
    ]:
        path = tmp / name
        header(path, sdxl(channels), meta)
        before = fc.classic_header_sampling_info(str(path))
        assert (before["prediction"], before["shift"], before["source"]) == ("flow", expected, source)
        tensors = {k: torch.empty(v["shape"], device="meta") for k, v in sdxl(channels).items()}
        model = SimpleNamespace(model_type=ModelType.EPS)
        assert before == detect(tensors, meta, model, filename=str(path))
        info = SimpleNamespace(filename=str(path), title=name)
        with patch.object(fc, "checkpoint_family", return_value=None), \
                patch.object(sd_models.model_data, "sd_model", None), \
                patch.dict(sd_models.checkpoint_aliases, {name: info}), \
                patch.dict(shared.opts.data, sd_checkpoint_load_mode=sd_models.LOAD_MODE_DEFERRED, sd_model_checkpoint=name):
            profile = fc.checkpoint_sampling_profile(info)
            assert profile["shift_default"] == expected and profile["supports_shift"]
            assert fc.apply_defaults("None", "")[3]["value"] == expected
            p = SimpleNamespace(shift=None, sd_model=None)
            fc.setup_values(p, {"shift": 5.5}, fc.effective({}))
            assert p.shift == 5.5
        assert not sr_tools._is_supir_compatible_sdxl(str(path), {os.path.realpath(path): {"role": "checkpoint", "cls": "SDXL"}})
    print("ok   SDXL detection matches file headers, tensors, defaults, presets and SUPIR")

    for sd, meta, name in [
        (sdxl(), eps, "RF/Illustrious-RF.safetensors"),
        (sdxl(), eps, "waterfall.safetensors"),
        (sdxl(), eps, mugen),
        (sdxl(32), eps, "any-flux2-vae.safetensors"),
        (sdxl(9), chenkin, "inpainting.safetensors"),
        ({}, chenkin, "RectifiedFlow.safetensors"),
        (dict(sdxl(), edm_mean={}, edm_std={}), chenkin, "edm.safetensors"),
        (dict(sdxl(), ztsnr={}), chenkin, "ztsnr.safetensors"),
        (sdxl(), dict(chenkin, prediction_type="epsilon"), "checkpoint.safetensors"),
    ]:
        assert detect(sd, meta, filename=name)["prediction"] == "eps", name
    for meta in [dict(chenkin, prediction_type="v"), dict(chenkin, ss_v_parameterization="true"),
                 {**chenkin, "modelspec.predict_key": "v"}]:
        assert detect(sdxl(), meta)["prediction"] == "v"
    tagged = detect(dict(sdxl(), v_pred={}, ztsnr={}), chenkin)
    assert tagged["prediction"] == "v" and tagged["ztsnr"]
    assert detect(sdxl(), chenkin, SimpleNamespace(model_type=ModelType.EDM))["prediction"] == "eps"
    for bad in ["nan", "0", "-1", "inf"]:
        assert detect(sdxl(), dict(chenkin, flow_shift=bad))["shift"] == 3.0
    print("ok   no name-only or channel-only inference, v-pred and EDM guards, valid shifts")

    path = tmp / "regular.safetensors"
    header(path, sdxl(), eps)
    info = SimpleNamespace(filename=str(path))
    assert fc.classic_header_sampling_info(str(path))["prediction"] == "eps"
    for kind in ["flow", "v", "eps"]:
        path.with_suffix(".yaml").write_text(f"model:\n  params:\n    parameterization: {kind}\n", encoding="utf-8")
        assert sd_models_config.find_parameterization(info) == kind
        assert fc.classic_header_sampling_info(str(path))["prediction"] == kind
        assert detect(sdxl(), chenkin, yaml_parameterization=kind)["prediction"] == kind
    path.with_suffix(".yaml").write_text("model: {params: {}}", encoding="utf-8")
    assert sd_models_config.find_parameterization(info) is None
    assert fc.classic_header_sampling_info(str(path))["source"] == "metadata"
    path.with_suffix(".yaml").unlink()
    assert fc.classic_header_sampling_info(str(path))["source"] == "metadata"
    print("ok   YAML is authoritative in preview and loader and the cache notices sidecar changes")

    class Unet:
        def __init__(self):
            self.model_options = {}
            self.model = SimpleNamespace(model_config=comfy.supported_models.SDXL({}), model_type=ModelType.EPS)
            self.model.model_sampling = loader.model_sampling(self.model.model_config, ModelType.EPS)

        def clone(self):
            return Unet()

        def get_model_object(self, name):
            return getattr(self.model, name)

        def add_object_patch(self, name, obj):
            setattr(self.model, name, obj)

    for shift in (3.0, 4.5, 6.25):
        unet = Unet()
        ams = model_advanced.model_sampling_sd3(unet, shift).model.model_sampling
        loader._set_classic_sampling(unet.model, "flow", shift)
        actual = unet.model.model_sampling
        assert torch.equal(actual.sigmas, ams.sigmas)
        assert isinstance(actual, comfy.model_sampling.CONST)
        assert (actual.shift, actual.multiplier, actual.noise_scale) == (shift, ams.multiplier, ams.noise_scale)
        job = SimpleNamespace(sd_model=SimpleNamespace(forge_objects=SimpleNamespace(unet=unet)),
                              shift=shift, hr_shift=2.25, extra_generation_params={})
        sampling_link.patch_unet(job, hooks=False)
        assert job.extra_generation_params == {"Shift": shift}
        job.is_hr_pass = True
        sampling_link.patch_unet(job, hooks=False)
        assert job.extra_generation_params == {"Shift": shift, "Hires Shift": 2.25}
        assert job.sd_model.forge_objects.unet.model.model_sampling.shift == 2.25
        assert unet.model.model_sampling.shift == shift
        job.advanced_model_sampling = ("SD3", False)
        job.extra_generation_params.clear()
        job.sd_model.forge_objects.unet = unet
        sampling_link.patch_unet(job, hooks=False)
        assert not job.extra_generation_params and job.sd_model.forge_objects.unet is unet
    print("ok   default Shift and Hires Shift round-trip and explicit AMS takes priority")
    unet.model.model_type = ModelType.V_PREDICTION
    loader._set_classic_sampling(unet.model, "eps", None)
    assert isinstance(unet.model.model_sampling, comfy.model_sampling.EPS)
    assert not isinstance(unet.model.model_sampling, comfy.model_sampling.V_PREDICTION)
    print("ok   automatic Flow matches the AMS SD3 schedule and explicit EPS restores EPS")

    # No reference to the preceding Krea model should survive a deferred switch.
    for cls, label in [
        ("MiniMaxH3Image", None), ("MiniMaxH3", "Shift (video and audio)"),
        ("Krea2", "Mu (flux)"), ("Anima", "Shift (flow)"), ("MOSSImage", "Shift (flow)"),
    ]:
        family = families.describe(getattr(comfy.supported_models, cls))
        info = SimpleNamespace(filename=str(tmp / (cls + ".safetensors")), title=cls, family=family)
        with patch.object(sd_models.model_data, "sd_model", None), \
                patch.dict(sd_models.checkpoint_aliases, {cls: info}), \
                patch.dict(shared.opts.data, sd_checkpoint_load_mode=sd_models.LOAD_MODE_DEFERRED, sd_model_checkpoint=cls):
            checkpoint = fc.effective({})
            assert fc.shift_label(checkpoint[2]) == label
            assert fc.checkpoint_sampling_profile(info)["shift_label"] == label
            assert fc.mu_and_hr_visible("None")[-1]["visible"] == (label is not None)
            p = SimpleNamespace(shift=None, mu_by_resolution=None)
            fc.setup_values(p, {"shift": 1.15}, checkpoint)
            assert p.shift == (1.15 if label else None)
    print("ok   no stale Shift on H3 Image, H3 video and other families keep their controls")


def main():
    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = ["launch.py", "--always-cpu", "--skip-prepare-environment", "--no-download-sd-model", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        import modules.processing  # noqa: F401
        run_checks(Path(data))
    print("OK")


def test_checkpoint_sampling():
    result = subprocess.run([sys.executable, "-IB", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0 and result.stdout.rstrip().endswith("OK"), result.stdout + result.stderr


if __name__ == "__main__":
    main()
