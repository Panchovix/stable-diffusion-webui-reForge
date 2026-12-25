"""CPU regression tests for load-time on-the-fly ConvRot INT8 quantization (`sd_unet_dtype='int8_convrot'`)."""
import io
import json
import os
import subprocess
import sys
import tempfile
import types
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]


def run_checks():
    import comfy.model_detection as model_detection
    import comfy.model_management as model_management
    import comfy.ops as comfy_ops
    import comfy.utils as comfy_utils
    from comfy.quant_ops import QuantizedTensor
    from modules import shared_options
    from modules_forge import forge_loader, int8_convrot, role_loader
    from modules_forge.unet_patcher import cast_to_archived_model_dtypes

    # 1. Option exposed in shared_options.sd_unet_dtype
    choices = shared_options.options_templates["sd_unet_dtype"].component_args["choices"]
    assert int8_convrot.OPTION_NAME in choices, choices
    assert int8_convrot.OPTION_NAME not in forge_loader.UNET_DTYPES
    print("PASS sd_unet_dtype exposes int8_convrot without injecting torch.int8 into UNET_DTYPES")

    # 2. Device & quantized-file gating in role_loader.model_options
    out = io.StringIO()
    with redirect_stdout(out):
        opts_cpu = role_loader.model_options({}, {}, "int8_convrot", torch.device("cpu"), filename="moss_bf16.safetensors")
    assert "int8_convrot" not in opts_cpu and "dtype" not in opts_cpu
    assert "is not supported" in out.getvalue()

    out = io.StringIO()
    gguf_sd = {"w": types.SimpleNamespace(tensor_type="Q8_0")}
    with redirect_stdout(out):
        opts_gguf = role_loader.model_options(gguf_sd, {}, "int8_convrot", torch.device("cpu"), filename="model-Q8_0.gguf")
    assert "int8_convrot" not in opts_gguf and "does not apply" in out.getvalue()

    out = io.StringIO()
    with redirect_stdout(out):
        opts_q = role_loader.model_options({"a.comfy_quant": torch.zeros(1, dtype=torch.uint8)}, {}, "int8_convrot", torch.device("cpu"), filename="already_int8.safetensors")
    assert "int8_convrot" not in opts_q and "does not apply" in out.getvalue()

    with mock.patch.object(int8_convrot, "supported_device", return_value=(True, None)):
        opts_ok = role_loader.model_options({"layers.0.proj.qkv.weight": torch.zeros(512, 512)}, {}, "int8_convrot", torch.device("cpu"), filename="moss_bf16.safetensors")
    assert opts_ok.get("int8_convrot") is True and "dtype" not in opts_ok

    # Verify SM < 7.5 rejection
    with mock.patch.object(model_management, "supports_int8_compute", return_value=True), \
         mock.patch.object(torch.cuda, "is_available", return_value=True), \
         mock.patch.object(torch.cuda, "get_device_capability", return_value=(7, 0)):
        ok_sm70, reason_sm70 = int8_convrot.supported_device(torch.device("cuda:0"))
    assert not ok_sm70 and "SM 7.5+" in (reason_sm70 or "")

    with mock.patch.object(model_management, "supports_int8_compute", return_value=True), \
         mock.patch.object(torch.cuda, "is_available", return_value=True), \
         mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)):
        ok_sm89, reason_sm89 = int8_convrot.supported_device(torch.device("cuda:0"))
    assert ok_sm89 and reason_sm89 is None
    print("PASS device capability, quantized checkpoint, and GGUF gating")

    # 3. Layer selection filter across MOSS / Anima / Flux / SDXL names & shapes
    w_ok = torch.zeros((512, 512), dtype=torch.bfloat16)
    w_small_n = torch.zeros((128, 512), dtype=torch.bfloat16)
    w_bad_k = torch.zeros((512, 640), dtype=torch.bfloat16)
    w_conv = torch.zeros((512, 512, 3, 3), dtype=torch.float16)

    for good in (
        "layers.0.proj.qkv.weight",
        "layers.41.proj.ffn_down.weight",
        "blocks.0.self_attn.output_proj.weight",
        "double_blocks.3.img_mlp.0.weight",
        "input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight",
    ):
        assert int8_convrot.should_quantize_key(good, w_ok), f"expected quantize: {good}"

    for bad_name in (
        "final_linear_video.weight",
        "final_layer.linear.weight",
        "shared_block_modulation.weight",
        "blocks.0.adaln_modulation_mlp.1.weight",
        "text_embedder.blocks.0.qkv.weight",
        "time_embedding.0.weight",
        "video_embedder.weight",
        "llm_adapter.blocks.0.mlp.0.weight",
        "time_in.in_layer.weight",
        "img_in.weight",
        "txt_in.weight",
        "norm_out.linear.weight",
        "proj_out.weight",
        "input_blocks.4.0.emb_layers.1.weight",
        "label_emb.0.0.weight",
        "layers.0.proj.qkv.bias",
    ):
        assert not int8_convrot.should_quantize_key(bad_name, w_ok), f"expected skip: {bad_name}"

    assert not int8_convrot.should_quantize_key("layers.0.proj.o.weight", w_small_n)
    assert not int8_convrot.should_quantize_key("layers.0.proj.o.weight", w_bad_k)
    assert not int8_convrot.should_quantize_key("input_blocks.0.0.weight", w_conv)
    print("PASS layer selection filter across MOSS, Anima, Flux, and SDXL patterns")

    # 4. End-to-end quantize_state_dict on CPU + native MixedPrecisionOps loading + non-inference QuantizedTensor + CLIP/VAE untouched
    torch.manual_seed(42)
    orig_qkv = torch.randn((512, 256), dtype=torch.bfloat16)
    orig_ffn = torch.randn((256, 512), dtype=torch.bfloat16)
    orig_final = torch.randn((256, 256), dtype=torch.bfloat16)
    orig_clip = torch.randn((512, 512), dtype=torch.float16)
    raw_sd = {
        "model.diffusion_model.blocks.0.qkv.weight": orig_qkv,
        "model.diffusion_model.blocks.0.ffn_down.weight": orig_ffn,
        "model.diffusion_model.final_layer.linear.weight": orig_final,
        "conditioner.embedders.0.mlp.fc1.weight": orig_clip,
    }
    raw_keys_before = set(raw_sd.keys())

    # Mock model_config_from_unet to accept our synthetic Comfy-layout SDXL-prefixed dict
    with mock.patch.object(model_detection, "model_config_from_unet", return_value=object()):
        with torch.inference_mode():
            q_sd = int8_convrot.quantize_state_dict(raw_sd, {}, torch.device("cpu"), filename="synth.safetensors", allow_cpu_quant=True)

    # Caller's dict & original tensors must be untouched
    assert set(raw_sd.keys()) == raw_keys_before
    assert raw_sd["model.diffusion_model.blocks.0.qkv.weight"] is orig_qkv
    # CLIP weight untouched, final_layer untouched
    assert q_sd["conditioner.embedders.0.mlp.fc1.weight"] is orig_clip
    assert "conditioner.embedders.0.mlp.fc1.comfy_quant" not in q_sd
    assert q_sd["model.diffusion_model.final_layer.linear.weight"] is orig_final
    assert "model.diffusion_model.final_layer.linear.comfy_quant" not in q_sd
    # Quantized weights have int8 storage, float32 scale, valid comfy_quant JSON, and are NOT inference tensors!
    for base in ("model.diffusion_model.blocks.0.qkv", "model.diffusion_model.blocks.0.ffn_down"):
        qw = q_sd[f"{base}.weight"]
        qs = q_sd[f"{base}.weight_scale"]
        qc = q_sd[f"{base}.comfy_quant"]
        assert qw.dtype == torch.int8 and not qw.is_inference()
        assert qs.dtype == torch.float32 and qs.shape == (qw.shape[0], 1) and not qs.is_inference()
        conf = json.loads(qc.numpy().tobytes())
        assert conf == {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}

    # Verify comfy.utils.detect_layer_quantization detects it and MixedPrecisionOps loads it cleanly!
    detected = comfy_utils.detect_layer_quantization(q_sd, "model.diffusion_model.")
    assert detected == {"mixed_ops": True}

    ops = comfy_ops.mixed_precision_ops(detected, compute_dtype=torch.bfloat16, disabled=set())
    lin = ops.Linear(256, 512, bias=False, device="cpu", dtype=torch.bfloat16)
    sub_sd = {
        k.removeprefix("model.diffusion_model.blocks.0.qkv."): v
        for k, v in q_sd.items()
        if k.startswith("model.diffusion_model.blocks.0.qkv.")
    }
    missing, unexpected = lin.load_state_dict(sub_sd, strict=True)
    assert missing == [] and unexpected == []
    assert isinstance(lin.weight, QuantizedTensor)
    assert lin.quant_format == "int8_tensorwise"
    assert lin.weight._params.convrot is True and lin.weight._params.convrot_groupsize == 256
    assert not lin.weight.is_inference()

    # Dequantized weight must closely match original BF16 weight (ConvRot INT8 accuracy)
    deq = lin.weight.dequantize()
    rel_err = float((deq.float() - orig_qkv.float()).norm() / orig_qkv.float().norm())
    assert rel_err < 0.02, f"ConvRot INT8 relative error too high: {rel_err}"

    # state_dict() and cast_to_archived_model_dtypes() must succeed without inference-tensor errors
    saved_sd = lin.state_dict()
    assert "weight" in saved_sd and "weight_scale" in saved_sd and "comfy_quant" in saved_sd
    cast_to_archived_model_dtypes(types.SimpleNamespace(diffusion_model=lin))
    assert isinstance(lin.weight, QuantizedTensor)

    # 5. Unprefixed DiT layout (where unet_prefix_from_state_dict returns default 'model.' with 0 matching keys)
    moss_sd = {
        "shared_block_modulation.weight": torch.randn((1536, 256), dtype=torch.bfloat16),
        "layers.0.proj.ffn_up_gate.weight": torch.randn((512, 256), dtype=torch.bfloat16),
        "layers.0.proj.qkv.weight": torch.randn((768, 256), dtype=torch.bfloat16),
    }
    assert model_detection.unet_prefix_from_state_dict(moss_sd) == "model."
    with torch.inference_mode():
        q_moss = int8_convrot.quantize_state_dict(moss_sd, {}, torch.device("cpu"), filename="moss_synth.safetensors", allow_cpu_quant=True)
    assert q_moss["layers.0.proj.qkv.weight"].dtype == torch.int8
    assert q_moss["layers.0.proj.ffn_up_gate.weight"].dtype == torch.int8
    assert q_moss["shared_block_modulation.weight"].dtype == torch.bfloat16
    assert "shared_block_modulation.comfy_quant" not in q_moss

    # 6. Diffusers-layout state_dict cleanly skipped with notice
    out = io.StringIO()
    with mock.patch.object(model_detection, "model_config_from_unet", return_value=None), redirect_stdout(out):
        untouched = int8_convrot.quantize_state_dict(raw_sd, {}, torch.device("cpu"), filename="diffusers.safetensors", allow_cpu_quant=True)
    assert untouched is raw_sd and "diffusers-layout" in out.getvalue()
    print(f"PASS end-to-end CPU ConvRot-INT8 quantize (prefixed + unprefixed MOSS) -> MixedPrecisionOps load (rel_err={rel_err:.5f}), state_dict, and diffusers bypass")


def test_int8_convrot():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0 and proc.stdout.strip().splitlines()[-1:] == ["OK"], proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [str(ROOT / "launch.py"), "--always-cpu", "--skip-prepare-environment", "--no-download-sd-model", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        import modules.processing  # noqa: F401
        run_checks()
        print("OK")
