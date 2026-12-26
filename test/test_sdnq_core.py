"""CPU unit tests for the core SDNQ quantization engine (`sdnq_quant.py` & `sdnq_ops.py`)."""

from __future__ import annotations

import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import types
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def _run_lazy_import_hygiene_subprocess():
    """Verify in a clean process that importing sdnq_quant/sdnq_ops never imports sdnq or touches CUDA."""
    code = r"""
import importlib.util
import os
import sys
import torch
import torch._dynamo

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.getcwd())

# Spy on torch.cuda.is_available to guarantee zero CUDA probes during import and CPU import_sdnq.
cuda_calls = []
orig_is_avail = torch.cuda.is_available
def _spy_cuda_is_available():
    cuda_calls.append(1)
    raise AssertionError("torch.cuda.is_available() must not be called on CPU import_sdnq!")

torch.cuda.is_available = _spy_cuda_is_available

from modules_forge import sdnq_quant, sdnq_ops

has_sdnq = importlib.util.find_spec("sdnq") is not None
assert "sdnq" not in sys.modules, "sdnq must not be imported eagerly at module import"
assert sdnq_quant.is_available() is has_sdnq
assert "sdnq" not in sys.modules, "is_available() must not import sdnq"

orig_find_spec = importlib.util.find_spec
importlib.util.find_spec = lambda name, *a, **kw: None if name == "sdnq" else orig_find_spec(name, *a, **kw)
assert sdnq_quant.is_available() is False
importlib.util.find_spec = orig_find_spec

dynamo_cfg = torch._dynamo.config
sentinel_rl = 13
sentinel_acc = 29
orig_rl = getattr(dynamo_cfg, "recompile_limit", None)
orig_acc = getattr(dynamo_cfg, "accumulated_recompile_limit", None)
if orig_rl is not None:
    dynamo_cfg.recompile_limit = sentinel_rl
if orig_acc is not None:
    dynamo_cfg.accumulated_recompile_limit = sentinel_acc

if has_sdnq:
    mod = sdnq_quant.import_sdnq(device="cpu", allow_compile=False)
    assert mod is sys.modules["sdnq"]
    assert os.environ.get("SDNQ_REGISTER_TRANSFORMERS") == "0"
    assert os.environ.get("SDNQ_REGISTER_DIFFUSERS") == "0"
    assert os.environ.get("SDNQ_DEVICE") == "cpu"
    assert os.environ.get("SDNQ_USE_TORCH_COMPILE") == "0"
assert cuda_calls == [], f"Unexpected CUDA calls: {cuda_calls}"
if orig_rl is not None:
    assert dynamo_cfg.recompile_limit == sentinel_rl, f"recompile_limit mutated: {dynamo_cfg.recompile_limit}"
if orig_acc is not None:
    assert dynamo_cfg.accumulated_recompile_limit == sentinel_acc, f"accumulated_recompile_limit mutated: {dynamo_cfg.accumulated_recompile_limit}"
assert torch.cuda.is_available is _spy_cuda_is_available, "torch.cuda.is_available must be restored"
print("HYGIENE_OK")
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    for k in (
        "SDNQ_DEVICE",
        "SDNQ_USE_TORCH_COMPILE",
        "SDNQ_REGISTER_TRANSFORMERS",
        "SDNQ_REGISTER_DIFFUSERS",
        "SDNQ_USE_OPENVINO_MM",
    ):
        env.pop(k, None)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0 and proc.stdout.strip().splitlines()[-1:] == ["HYGIENE_OK"], (
        f"Lazy import hygiene subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    print("PASS lazy import hygiene (no eager sdnq import, dynamo limits preserved, zero CUDA probes on CPU)")


def _check_config_and_resolve():
    from modules import shared
    from modules_forge import sdnq_quant

    assert sdnq_quant.OPTION_NAME == "sdnq"
    assert len(sdnq_quant.SETTINGS_KEYS) == 18

    # Safe defaults when shared.opts is None
    with mock.patch.object(shared, "opts", None):
        cfg = sdnq_quant.get_config(role="diffusion", load_device=torch.device("cpu"))
        assert cfg.weights_dtype == "int8"
        assert cfg.use_quantized_matmul is False
        assert cfg.quantize_on_gpu is False
        assert cfg.lora_mode == "auto"
        assert sdnq_quant.config_signature("diffusion") is None
        assert sdnq_quant.config_signature("text_encoder") is None
        assert sdnq_quant.load_settings() == {}

    fake_opts = types.SimpleNamespace(
        sd_unet_dtype="sdnq",
        sd_text_encoder_dtype="Automatic",
        sdnq_weights_dtype="uint4",
        sdnq_weights_dtype_te="Same as model",
        sdnq_quantized_matmul="auto",
        sdnq_use_svd=True,
        sdnq_svd_rank=16,
        sdnq_svd_steps=4,
        sdnq_quantize_on_gpu=True,
        sdnq_group_size=64,
        sdnq_use_hadamard=True,
        sdnq_hadamard_group_size=128,
        sdnq_use_codebook=False,
        sdnq_use_dynamic_quantization=False,
        sdnq_dynamic_loss_threshold=-1.0,
        sdnq_dequantize_fp32=True,
        sdnq_lora_mode="auto",
        sdnq_modules_to_not_convert="foo, bar.*",
        sdnq_quantize_conv_layers=True,
        sdnq_quantize_embedding_layers=False,
    )

    with mock.patch.object(shared, "opts", fake_opts):
        cfg_cpu = sdnq_quant.get_config(role="diffusion", load_device=torch.device("cpu"))
        assert cfg_cpu.weights_dtype == "uint4"
        assert cfg_cpu.use_quantized_matmul is False
        assert cfg_cpu.quantized_matmul_dtype is None
        assert cfg_cpu.quantize_on_gpu is False
        assert cfg_cpu.dynamic_loss_threshold is None
        assert cfg_cpu.modules_to_not_convert == ("foo", "bar.*")

        cfg_cuda = sdnq_quant.get_config(role="diffusion", load_device=torch.device("cuda:0"))
        assert cfg_cuda.use_quantized_matmul is True
        assert cfg_cuda.quantized_matmul_dtype is None
        assert cfg_cuda.quantize_on_gpu is True

        for explicit_mm in ("int8", "uint8", "float8_e4m3fn", "float16"):
            fake_opts.sdnq_quantized_matmul = explicit_mm
            c = sdnq_quant.get_config(role="diffusion", load_device=torch.device("cuda:0"))
            assert c.use_quantized_matmul is True and c.quantized_matmul_dtype == explicit_mm

        fake_opts.sdnq_quantized_matmul = "disabled"
        c_dis = sdnq_quant.get_config(role="diffusion", load_device=torch.device("cuda:0"))
        assert c_dis.use_quantized_matmul is False and c_dis.quantized_matmul_dtype is None

        # TE "Same as model" vs explicit
        cfg_te_same = sdnq_quant.get_config(role="text_encoder", load_device=torch.device("cpu"))
        assert cfg_te_same.weights_dtype == "uint4"
        fake_opts.sdnq_weights_dtype_te = "int8"
        cfg_te_exp = sdnq_quant.get_config(role="text_encoder", load_device=torch.device("cpu"))
        assert cfg_te_exp.weights_dtype == "int8"

        # config_signature & load_settings_changed
        sig_diff = sdnq_quant.config_signature("diffusion", torch.device("cpu"))
        assert isinstance(sig_diff, tuple) and hash(sig_diff) is not None
        assert sdnq_quant.config_signature("text_encoder", torch.device("cpu")) is None

        recorded = sdnq_quant.load_settings()
        assert sdnq_quant.load_settings_changed(recorded) is None
        fake_opts.sdnq_svd_rank = 64
        reason = sdnq_quant.load_settings_changed(recorded)
        assert reason is not None and "diffusion" in reason.lower()
        fake_opts.sdnq_svd_rank = 16

        # resolve_option checks
        out = io.StringIO()
        with mock.patch.object(importlib.util, "find_spec", return_value=None), redirect_stdout(out):
            assert sdnq_quant.resolve_option({}, {}, torch.device("cpu"), filename="m.safetensors") is False
        assert "Notice:" in out.getvalue() and "not installed" in out.getvalue()

        with mock.patch.object(sdnq_quant, "is_available", return_value=True):
            out = io.StringIO()
            with redirect_stdout(out):
                assert sdnq_quant.resolve_option(
                    {"a.comfy_quant": torch.zeros(1, dtype=torch.uint8)},
                    {},
                    torch.device("cpu"),
                    filename="already_q.safetensors",
                ) is False
            assert "Notice:" in out.getvalue() and "keep their format" in out.getvalue()

            out = io.StringIO()
            with redirect_stdout(out):
                assert sdnq_quant.resolve_option(
                    {"w": types.SimpleNamespace(tensor_type="Q4_K")},
                    {},
                    torch.device("cpu"),
                    filename="model.gguf",
                ) is False
            assert "Notice:" in out.getvalue()

            fake_opts.sdnq_weights_dtype = "not_a_real_dtype"
            out = io.StringIO()
            fake_sdnq_mod = types.SimpleNamespace(common=types.SimpleNamespace(accepted_weight_dtypes=("int8", "uint4"), accepted_matmul_dtypes=("int8",)))
            cm_imp = mock.patch.object(sdnq_quant, "import_sdnq", return_value=fake_sdnq_mod) if importlib.util.find_spec("sdnq") is None else nullcontext()
            with cm_imp, redirect_stdout(out):
                assert sdnq_quant.resolve_option({}, {}, torch.device("cpu"), filename="m.safetensors") is False
            assert "Notice:" in out.getvalue() and "unsupported weights dtype" in out.getvalue()

        fake_opts.sdnq_weights_dtype = "uint4"
        has_sdnq = importlib.util.find_spec("sdnq") is not None
        out = io.StringIO()
        with redirect_stdout(out):
            assert sdnq_quant.resolve_option({"layers.0.linear.weight": torch.zeros(64, 256)}, {}, torch.device("cpu"), filename="m.safetensors") is has_sdnq

    print("PASS config, signatures, load_settings_changed, and resolve_option gating")


def _check_layout_aimdo_and_ops():
    import comfy.memory_management as mm
    import comfy.model_management as model_mgmt
    from comfy.quant_ops import QUANT_ALGOS, QuantizedTensor, get_layout_class
    from modules_forge import sdnq_quant

    layout_cls = sdnq_quant.SDNQLayout
    assert "sdnq" in QUANT_ALGOS
    assert QUANT_ALGOS["sdnq"]["quantize_input"] is False
    assert QUANT_ALGOS["sdnq"]["comfy_tensor_layout"] == "SDNQLayout"
    assert get_layout_class("SDNQLayout") is layout_cls

    torch.manual_seed(123)
    w_orig = torch.randn((64, 256), dtype=torch.bfloat16)
    x_2d = torch.randn((8, 256), dtype=torch.bfloat16)
    x_3d = torch.randn((2, 4, 256), dtype=torch.bfloat16)
    bias = torch.randn((64,), dtype=torch.bfloat16)

    matrix_configs = [
        ("int8", sdnq_quant.SDNQRuntimeConfig(weights_dtype="int8", quantize_on_gpu=False)),
        ("uint8", sdnq_quant.SDNQRuntimeConfig(weights_dtype="uint8", quantize_on_gpu=False)),
        ("float8_e4m3fn", sdnq_quant.SDNQRuntimeConfig(weights_dtype="float8_e4m3fn", quantize_on_gpu=False)),
        ("uint4", sdnq_quant.SDNQRuntimeConfig(weights_dtype="uint4", quantize_on_gpu=False)),
        ("int4", sdnq_quant.SDNQRuntimeConfig(weights_dtype="int4", quantize_on_gpu=False)),
        ("float4_e2m1fn", sdnq_quant.SDNQRuntimeConfig(weights_dtype="float4_e2m1fn", quantize_on_gpu=False)),
        ("uint4+svd", sdnq_quant.SDNQRuntimeConfig(weights_dtype="uint4", use_svd=True, svd_rank=16, svd_steps=2, quantize_on_gpu=False)),
        ("uint4+hadamard", sdnq_quant.SDNQRuntimeConfig(weights_dtype="uint4", use_hadamard=True, hadamard_group_size=64, quantize_on_gpu=False)),
        ("uint4+codebook", sdnq_quant.SDNQRuntimeConfig(weights_dtype="uint4", use_codebook=True, quantize_on_gpu=False)),
        ("uint4+dynamic", sdnq_quant.SDNQRuntimeConfig(weights_dtype="uint4", use_dynamic_quantization=True, quantize_on_gpu=False)),
    ]

    for label, cfg in matrix_configs:
        qt = sdnq_quant.quantize_weight_tensor(w_orig, cfg, layer_class_name="Linear", quant_device="cpu", return_device="cpu")
        assert isinstance(qt, QuantizedTensor), f"{label}: expected QuantizedTensor"
        assert qt._layout_cls == "SDNQLayout"
        assert tuple(qt.shape) == (64, 256), f"{label}: shape mismatch {qt.shape}"
        assert qt.dtype == torch.bfloat16, f"{label}: dtype mismatch {qt.dtype}"
        assert not qt.is_inference(), f"{label}: must not be inference tensor"

        # _tensor_fields() must contain ONLY non-None tensor attributes
        tfields = qt._params._tensor_fields()
        assert "scale" in tfields
        for fname in tfields:
            assert isinstance(getattr(qt._params, fname), torch.Tensor), f"{label}: {fname} is not Tensor"
        for fname in sdnq_quant._OPTIONAL_TENSOR_FIELDS:
            val = getattr(qt._params, fname)
            assert (fname in tfields) == isinstance(val, torch.Tensor), f"{label}: _tensor_fields mismatch for {fname}"

        # AIMDO VBAR flatten / vram_aligned_size / interpret_gathered_like / cast_to_gathered roundtrip
        aligned = mm.vram_aligned_size([qt])
        assert aligned > 0 and aligned % 1024 == 0
        gathered = torch.empty((aligned,), dtype=torch.uint8)
        model_mgmt.cast_to_gathered([qt], gathered)
        [gathered_qt] = mm.interpret_gathered_like([qt], gathered)
        assert isinstance(gathered_qt, QuantizedTensor)
        assert tuple(gathered_qt.shape) == tuple(qt.shape)
        assert gathered_qt.dtype == qt.dtype
        assert gathered_qt._params._tensor_fields() == tfields

        dq_orig = qt.dequantize()
        dq_vbar = gathered_qt.dequantize()
        assert dq_orig.shape == (64, 256) and dq_orig.dtype == torch.bfloat16
        assert torch.equal(dq_orig, dq_vbar), f"{label}: AIMDO VBAR roundtrip mismatch"

        # .to(dtype=...) preserves _qdata and scale without dequantizing
        qt_f32 = qt.to(dtype=torch.float32)
        assert isinstance(qt_f32, QuantizedTensor)
        assert qt_f32.dtype == torch.float32
        assert torch.equal(qt_f32._qdata, qt._qdata)
        assert torch.equal(qt_f32._params.scale, qt._params.scale)
        assert qt_f32.dequantize().dtype == torch.float32

        # .to(device=...) & clone preserve all active tensor fields
        qt_clone = qt.clone()
        for fname in tfields:
            assert torch.equal(getattr(qt_clone._params, fname), getattr(qt._params, fname))
        qt_dev = qt.to(device=torch.device("cpu"))
        for fname in tfields:
            assert getattr(qt_dev._params, fname).device == torch.device("cpu")

        # aten.linear, aten.t + aten.mm, aten.t + aten.addmm parity
        ref_2d = F.linear(x_2d, dq_orig, bias)
        out_lin_2d = F.linear(x_2d, qt, bias)
        assert torch.allclose(out_lin_2d, ref_2d, atol=1e-4, rtol=1e-4), f"{label}: F.linear 2D mismatch"

        ref_3d = F.linear(x_3d, dq_orig, bias)
        out_lin_3d = F.linear(x_3d, qt, bias)
        assert torch.allclose(out_lin_3d, ref_3d, atol=1e-4, rtol=1e-4), f"{label}: F.linear 3D mismatch"

        qt_t = qt.t()
        assert isinstance(qt_t, QuantizedTensor) and qt_t._params.transposed is True
        assert tuple(qt_t.shape) == (256, 64)
        assert torch.equal(qt_t.dequantize(), dq_orig.t())

        out_mm = torch.mm(x_2d, qt_t)
        assert torch.allclose(out_mm, torch.mm(x_2d, dq_orig.t()), atol=1e-4, rtol=1e-4), f"{label}: aten.mm mismatch"

        out_addmm = torch.addmm(bias, x_2d, qt_t)
        assert torch.allclose(out_addmm, ref_2d, atol=1e-4, rtol=1e-4), f"{label}: aten.addmm mismatch"

    print(f"PASS SDNQLayout + AIMDO VBAR roundtrip + aten ops across {len(matrix_configs)} quantization configs")


def _check_mocked_quantized_matmul_dispatch():
    """Verify CUDA quantized matmul dispatch path (mocked on CPU, zero GPU calls)."""
    from comfy.quant_ops import QuantizedTensor
    from modules_forge import sdnq_quant

    sdnq_quant.import_sdnq(device="cpu", allow_compile=False)
    from sdnq.quantizer import sdnq_quantize_layer_weight

    torch.manual_seed(7)
    w = torch.randn((64, 256), dtype=torch.bfloat16)

    # Case 1: direct int8 quantized matmul (re_quantize_for_matmul=False)
    deq_int8, wd_int8 = sdnq_quantize_layer_weight(
        w, layer_class_name="Linear", weights_dtype="int8", use_quantized_matmul=True, torch_dtype=torch.bfloat16,
    )
    qdata, params = sdnq_quant._pack_sdnq_result(deq_int8, wd_int8, torch.bfloat16, (64, 256), target_device="cpu")
    qt_int8 = QuantizedTensor(qdata, "SDNQLayout", params)
    assert qt_int8._params.dequantizer.use_quantized_matmul is True
    assert qt_int8.dequantize().shape == (64, 256)

    # Small tokens (<32) even if is_cuda mocked -> must NOT call int8_matmul, falls back to eager dequant
    x_small = torch.randn((16, 256), dtype=torch.bfloat16)
    x_big = torch.randn((32, 256), dtype=torch.bfloat16)
    bias = torch.randn((64,), dtype=torch.bfloat16)

    called = []
    def _fake_int8_mm(inp, wt, sc, **kw):
        called.append((tuple(inp.shape), tuple(wt.shape), kw.get("hadamard") is not None))
        return torch.full((*inp.shape[:-1], 64), 42.0, dtype=inp.dtype)

    import sdnq.layers.linear.linear_int8 as lin_int8
    with mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True), \
         mock.patch.object(lin_int8, "int8_matmul", side_effect=_fake_int8_mm):
        out_small = F.linear(x_small, qt_int8, bias)
        assert called == [], "tokens < 32 should fall back to eager dequant"
        assert torch.allclose(out_small, F.linear(x_small, qt_int8.dequantize(), bias), atol=1e-4, rtol=1e-4)

        out_big = F.linear(x_big, qt_int8, bias)
        assert len(called) == 1 and called[0][0] == (32, 256)
        assert torch.all(out_big == 42.0)

    # Case 2: uint4 + hadamard + quantized matmul (re_quantize_for_matmul=True)
    deq_u4, wd_u4 = sdnq_quantize_layer_weight(
        w,
        layer_class_name="Linear",
        weights_dtype="uint4",
        use_hadamard=True,
        hadamard_group_size=64,
        use_quantized_matmul=True,
        quantized_matmul_dtype="int8",
        torch_dtype=torch.bfloat16,
    )
    qdata_u4, params_u4 = sdnq_quant._pack_sdnq_result(deq_u4, wd_u4, torch.bfloat16, (64, 256), target_device="cpu")
    qt_u4 = QuantizedTensor(qdata_u4, "SDNQLayout", params_u4)
    assert qt_u4._params.dequantizer.re_quantize_for_matmul is True
    assert qt_u4._params.dequantizer.use_hadamard is True

    called.clear()
    with mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True), \
         mock.patch.object(lin_int8, "int8_matmul", side_effect=_fake_int8_mm):
        out_u4 = F.linear(x_big, qt_u4, bias)
        assert len(called) == 1 and called[0][2] is True  # hadamard passed!
        assert torch.all(out_u4 == 42.0)

    print("PASS mocked CUDA quantized matmul dispatch (tokens>=32, re_quantize_matmul, hadamard, tokens<32 fallback)")


def _check_requantize_vbar_and_set_weight():
    import comfy.memory_management as mm
    import comfy.model_management as model_mgmt
    from modules_forge import sdnq_ops, sdnq_quant

    torch.manual_seed(99)
    w0 = torch.randn((64, 256), dtype=torch.bfloat16)
    delta = torch.randn((64, 256), dtype=torch.float32) * 0.25

    configs = [
        ("int8", sdnq_quant.SDNQRuntimeConfig(weights_dtype="int8", quantize_on_gpu=False)),
        ("uint4", sdnq_quant.SDNQRuntimeConfig(weights_dtype="uint4", quantize_on_gpu=False)),
        ("uint4+svd", sdnq_quant.SDNQRuntimeConfig(weights_dtype="uint4", use_svd=True, svd_rank=16, svd_steps=2, quantize_on_gpu=False)),
        ("uint4+hadamard", sdnq_quant.SDNQRuntimeConfig(weights_dtype="uint4", use_hadamard=True, hadamard_group_size=64, quantize_on_gpu=False)),
        ("uint4+codebook", sdnq_quant.SDNQRuntimeConfig(weights_dtype="uint4", use_codebook=True, quantize_on_gpu=False)),
    ]

    for label, cfg in configs:
        qt = sdnq_quant.quantize_weight_tensor(w0, cfg, layer_class_name="Linear", quant_device="cpu", return_device="cpu")
        aligned = mm.vram_aligned_size([qt])
        buf = torch.empty((aligned,), dtype=torch.uint8)
        model_mgmt.cast_to_gathered([qt], buf)
        [vbar_view] = mm.interpret_gathered_like([qt], buf)

        patched_float = vbar_view.to(dtype=torch.float32).dequantize() + delta

        # Comfy VBAR contract: orig.requantize_from_float(x, scale="recalculate", stochastic_rounding=seed) -> orig.copy_(y)
        y1 = vbar_view.requantize_from_float(patched_float, scale="recalculate", stochastic_rounding=12345)
        assert y1._params._tensor_fields() == vbar_view._params._tensor_fields(), f"{label}: active fields drifted"
        vbar_view.copy_(y1)

        dq_after = vbar_view.to(dtype=torch.float32).dequantize()
        rel_err = float((dq_after - patched_float).norm() / patched_float.norm())
        tol = 0.12 if "4" in label else 0.02
        assert rel_err < tol, f"{label}: requantize rel_err too high ({rel_err:.4f})"

        # Direct classmethod SDNQLayout.requantize_from_float(float_weight, orig_params, seed=0)
        y2 = sdnq_quant.SDNQLayout.requantize_from_float(patched_float, vbar_view._params, seed=0)
        assert y2._params._tensor_fields() == vbar_view._params._tensor_fields()
        vbar_view.copy_(y2)

        # Test SDNQOps.Linear.set_weight(..., inplace_update=True)
        ops = sdnq_ops.make_sdnq_ops(cfg)
        lin = ops.Linear(256, 64, bias=False, device="cpu", dtype=torch.bfloat16)
        lin.load_state_dict({"weight": qt}, strict=True, assign=True)
        orig_param = lin.weight
        orig_ptr = lin.weight._qdata.data_ptr()
        lin.set_weight(patched_float, inplace_update=True, seed=7)
        assert lin.weight is orig_param, f"{label}: set_weight(inplace_update=True) replaced parameter object"
        assert lin.weight._qdata.data_ptr() == orig_ptr, f"{label}: set_weight(inplace_update=True) reallocated qdata"
        dq_lin = lin.weight.to(dtype=torch.float32).dequantize()
        rel_err_lin = float((dq_lin - patched_float).norm() / patched_float.norm())
        assert rel_err_lin < tol, f"{label}: set_weight rel_err too high ({rel_err_lin:.4f})"

    # Degenerate all-zero weight with SVD must still preserve exact svd_up/svd_down buffers for VBAR copy_
    cfg_svd = sdnq_quant.SDNQRuntimeConfig(weights_dtype="uint4", use_svd=True, svd_rank=16, svd_steps=2, quantize_on_gpu=False)
    qt_svd = sdnq_quant.quantize_weight_tensor(w0, cfg_svd, layer_class_name="Linear", quant_device="cpu", return_device="cpu")
    zeros = torch.zeros_like(w0, dtype=torch.float32)
    y_zero = qt_svd.requantize_from_float(zeros, scale="recalculate", stochastic_rounding=0)
    assert y_zero._params._tensor_fields() == qt_svd._params._tensor_fields()
    qt_svd.copy_(y_zero)

    # Regression for comfy.utils.copy_to_param (prev.data.copy_(backup)) used by ModelPatcher
    # inplace_update unpatch / unpatch_hooks: detach() must alias _params storage so scale,
    # zero_point, svd_up, svd_down, and dequantizer restore bitwise in-place.
    import comfy.utils as comfy_utils

    for label, cfg in (
        ("int8", sdnq_quant.SDNQRuntimeConfig(weights_dtype="int8", quantize_on_gpu=False)),
        ("uint4", sdnq_quant.SDNQRuntimeConfig(weights_dtype="uint4", quantize_on_gpu=False)),
        ("uint4+svd", sdnq_quant.SDNQRuntimeConfig(weights_dtype="uint4", use_svd=True, svd_rank=16, svd_steps=2, quantize_on_gpu=False)),
    ):
        qt_orig = sdnq_quant.quantize_weight_tensor(w0, cfg, layer_class_name="Linear", quant_device="cpu", return_device="cpu")
        ops = sdnq_ops.make_sdnq_ops(cfg)
        lin = ops.Linear(256, 64, bias=False, device="cpu", dtype=torch.bfloat16)
        lin.load_state_dict({"weight": qt_orig}, strict=True, assign=True)
        dq_before = lin.weight.dequantize().clone()
        backup = lin.weight.to(device=torch.device("cpu"), copy=True)

        # Mutate in-place with a strong delta, verifying dequantized weight changed
        patched_w = dq_before.float() + delta * 3.0
        lin.set_weight(patched_w, inplace_update=True, seed=11)
        assert not torch.equal(lin.weight.dequantize(), dq_before), f"{label}: weight did not change on patch"

        # Restore via comfy.utils.copy_to_param -> prev.data.copy_(backup)
        orig_param = lin.weight
        comfy_utils.copy_to_param(lin, "weight", backup)
        assert lin.weight is orig_param
        assert torch.equal(lin.weight._qdata, backup._qdata), f"{label}: _qdata not restored"
        for fname in lin.weight._params._tensor_fields():
            assert torch.equal(getattr(lin.weight._params, fname), getattr(backup._params, fname)), (
                f"{label}: param {fname} not restored by copy_to_param"
            )
        assert torch.equal(lin.weight.dequantize(), dq_before), f"{label}: dequantize() mismatch after copy_to_param"

        # Verify .clone() remains independent (not aliased)
        cloned = lin.weight.clone()
        cloned.copy_(lin.weight.requantize_from_float(patched_w, scale="recalculate", stochastic_rounding=0))
        assert torch.equal(lin.weight.dequantize(), dq_before), f"{label}: clone() mutated source"

    print("PASS requantize_from_float + VBAR orig.copy_(y) + set_weight(inplace_update=True) + copy_to_param restore across all configs")


def _check_quantize_state_dict_and_ops_linear():
    from comfy.quant_ops import QuantizedTensor
    from modules import shared
    from modules_forge import sdnq_ops, sdnq_quant

    torch.manual_seed(2026)
    fake_opts = types.SimpleNamespace(
        sd_unet_dtype="sdnq",
        sd_text_encoder_dtype="Automatic",
        sdnq_weights_dtype="uint4",
        sdnq_weights_dtype_te="Same as model",
        sdnq_quantized_matmul="disabled",
        sdnq_use_svd=True,
        sdnq_svd_rank=16,
        sdnq_svd_steps=2,
        sdnq_quantize_on_gpu=False,
        sdnq_group_size=0,
        sdnq_use_hadamard=False,
        sdnq_hadamard_group_size=256,
        sdnq_use_codebook=False,
        sdnq_use_dynamic_quantization=False,
        sdnq_dynamic_loss_threshold=-1.0,
        sdnq_dequantize_fp32=True,
        sdnq_lora_mode="auto",
        sdnq_modules_to_not_convert="custom_skip_layer",
        sdnq_quantize_conv_layers=False,
        sdnq_quantize_embedding_layers=False,
    )

    sd = {
        "model.diffusion_model.blocks.0.attn.qkv.weight": torch.randn((128, 256), dtype=torch.bfloat16),
        "model.diffusion_model.blocks.0.attn.qkv.bias": torch.randn((128,), dtype=torch.bfloat16),
        "model.diffusion_model.blocks.0.custom_skip_layer.weight": torch.randn((128, 256), dtype=torch.bfloat16),
        "model.diffusion_model.final_layer.linear.weight": torch.randn((128, 256), dtype=torch.bfloat16),
        "model.diffusion_model.blocks.0.tiny.weight": torch.randn((32, 64), dtype=torch.bfloat16),  # numel=2048 < 16384
        "model.diffusion_model.lm_head.weight": torch.randn((128, 256), dtype=torch.bfloat16),
        "model.diffusion_model.embed_tokens.weight": torch.randn((128, 256), dtype=torch.bfloat16),
        "model.diffusion_model.shared.weight": torch.randn((128, 256), dtype=torch.bfloat16),
        "conditioner.embedders.0.mlp.fc1.weight": torch.randn((128, 256), dtype=torch.float16),
        "first_stage_model.decoder.conv_out.weight": torch.randn((3, 128, 3, 3), dtype=torch.float16),
    }

    with mock.patch.object(shared, "opts", fake_opts):
        with torch.inference_mode():
            q_sd = sdnq_quant.quantize_state_dict(
                sd,
                {},
                torch.device("cpu"),
                filename="synth_sdxl.safetensors",
                role="diffusion",
                unet_prefix="model.diffusion_model.",
                allow_cpu_quant=True,
            )

    q_key = "model.diffusion_model.blocks.0.attn.qkv.weight"
    assert isinstance(q_sd[q_key], QuantizedTensor)
    assert q_sd[q_key]._layout_cls == "SDNQLayout"
    assert not q_sd[q_key].is_inference()
    assert tuple(q_sd[q_key].shape) == (128, 256)
    assert q_sd[q_key].dtype == torch.bfloat16
    assert getattr(q_sd[q_key]._qdata.untyped_storage(), "_comfy_tensor_file_slice", None) is None

    # Every skipped/non-diffusion layer must remain untouched
    for untouched_key in (
        "model.diffusion_model.blocks.0.custom_skip_layer.weight",
        "model.diffusion_model.final_layer.linear.weight",
        "model.diffusion_model.blocks.0.tiny.weight",
        "model.diffusion_model.lm_head.weight",
        "model.diffusion_model.embed_tokens.weight",
        "model.diffusion_model.shared.weight",
        "conditioner.embedders.0.mlp.fc1.weight",
        "first_stage_model.decoder.conv_out.weight",
    ):
        assert q_sd[untouched_key] is sd[untouched_key], f"Expected untouched: {untouched_key}"

    # Load into SDNQOps.Linear with both assign=True and assign=False
    cfg = sdnq_quant.SDNQRuntimeConfig(weights_dtype="uint4", use_svd=True, svd_rank=16, svd_steps=2, quantize_on_gpu=False)
    ops = sdnq_ops.make_sdnq_ops(cfg)

    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = ops.Linear(256, 128, bias=True, device="cpu", dtype=torch.bfloat16)
            self.skip = ops.Linear(256, 128, bias=False, device="cpu", dtype=torch.bfloat16)

    sub_sd = {
        "qkv.weight": q_sd[q_key],
        "qkv.bias": q_sd["model.diffusion_model.blocks.0.attn.qkv.bias"],
        "skip.weight": q_sd["model.diffusion_model.blocks.0.custom_skip_layer.weight"],
    }

    for assign in (True, False):
        m = _ToyModel()
        missing, unexpected = m.load_state_dict(sub_sd, strict=True, assign=assign)
        assert missing == [] and unexpected == []
        assert isinstance(m.qkv.weight, QuantizedTensor)
        assert m.qkv._sdnq_weight_key == "qkv.weight"
        assert m.qkv.quant_format == "sdnq"
        assert m.qkv.layout_type == "SDNQLayout"
        assert m.qkv._full_precision_mm is True
        assert not isinstance(m.skip.weight, QuantizedTensor)
        assert m.skip.weight.dtype == torch.bfloat16
        assert tuple(m.state_dict()["qkv.weight"].shape) == (128, 256)

        # Forward parity
        x = torch.randn((4, 256), dtype=torch.bfloat16)
        ref = F.linear(x, m.qkv.weight.dequantize(), m.qkv.bias)
        assert torch.allclose(m.qkv(x), ref, atol=1e-4, rtol=1e-4)

        # format_quant_mode & has_quantized_matmul_layers
        fmt = sdnq_quant.format_quant_mode(m)
        assert fmt == ("sdnq uint4+svd", "dequant"), f"Unexpected format_quant_mode: {fmt}"
        assert sdnq_quant.has_quantized_matmul_layers(m) is False

    print("PASS quantize_state_dict scoping, skip tokens, non-inference tensors, SDNQOps.Linear assign=True/False, format_quant_mode")


def _check_tier1_sidechannel_lora():
    from comfy.model_patcher import ModelPatcher
    from comfy.patcher_extension import WrapperExecutor, WrappersMP
    from modules_forge import sdnq_ops, sdnq_quant

    torch.manual_seed(314)
    w_u4 = torch.randn((64, 256), dtype=torch.bfloat16)
    w_u2 = torch.randn((64, 256), dtype=torch.bfloat16)
    w_i8 = torch.randn((64, 256), dtype=torch.bfloat16)
    bias = torch.randn((64,), dtype=torch.bfloat16)

    cfg_u4 = sdnq_quant.SDNQRuntimeConfig(weights_dtype="uint4", quantize_on_gpu=False)
    cfg_u2 = sdnq_quant.SDNQRuntimeConfig(weights_dtype="uint2", quantize_on_gpu=False)
    cfg_i8 = sdnq_quant.SDNQRuntimeConfig(weights_dtype="int8", quantize_on_gpu=False)

    qt_u4 = sdnq_quant.quantize_weight_tensor(w_u4, cfg_u4, quant_device="cpu", return_device="cpu")
    qt_u2 = sdnq_quant.quantize_weight_tensor(w_u2, cfg_u2, quant_device="cpu", return_device="cpu")
    qt_i8 = sdnq_quant.quantize_weight_tensor(w_i8, cfg_i8, quant_device="cpu", return_device="cpu")

    ops = sdnq_ops.make_sdnq_ops(cfg_u4)

    class _ToyDiffusionInner(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin_u4 = ops.Linear(256, 64, bias=True, device="cpu", dtype=torch.bfloat16)
            self.lin_u2 = ops.Linear(256, 64, bias=False, device="cpu", dtype=torch.bfloat16)
            self.lin_i8 = ops.Linear(256, 64, bias=False, device="cpu", dtype=torch.bfloat16)
            self.lin_fp = ops.Linear(256, 64, bias=False, device="cpu", dtype=torch.bfloat16)

        def forward(self, x):
            return self.lin_u4(x) + self.lin_u2(x)

    class _ToyBaseModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_model = _ToyDiffusionInner()
            self.device = torch.device("cpu")

        def _apply_model(self, x):
            return self.diffusion_model(x)

        def encode_token_weights(self, x):
            return self.diffusion_model.lin_u4(x)

    model = _ToyBaseModel()
    model.diffusion_model.load_state_dict(
        {
            "lin_u4.weight": qt_u4,
            "lin_u4.bias": bias,
            "lin_u2.weight": qt_u2,
            "lin_i8.weight": qt_i8,
            "lin_fp.weight": w_i8,
        },
        strict=True,
        assign=True,
    )

    # should_use_sidechannel truth table
    assert sdnq_ops.should_use_sidechannel(model.diffusion_model.lin_u4, "auto") is True
    assert sdnq_ops.should_use_sidechannel(model.diffusion_model.lin_u2, "auto") is True
    assert sdnq_ops.should_use_sidechannel(model.diffusion_model.lin_i8, "auto") is False
    assert sdnq_ops.should_use_sidechannel(model.diffusion_model.lin_i8, "sidechannel") is True
    assert sdnq_ops.should_use_sidechannel(model.diffusion_model.lin_u4, "requantize") is False
    assert sdnq_ops.should_use_sidechannel(model.diffusion_model.lin_fp, "sidechannel") is False

    # Build two stacked LoRAs targeting u4 (with 3-tuple alpha_scale) and u2 (with 2-tuple pre-scaled)
    rank1, rank2 = 8, 4
    up1 = torch.randn((64, rank1), dtype=torch.float32) * 0.1
    down1 = torch.randn((rank1, 256), dtype=torch.float32) * 0.1
    scale1 = 0.75

    up2 = torch.randn((64, rank2), dtype=torch.float32) * 0.1
    down2 = torch.randn((rank2, 256), dtype=torch.float32) * 0.1
    scale2 = 1.25

    up_u2 = torch.randn((64, rank1), dtype=torch.float32) * 0.15
    down_u2 = torch.randn((rank1, 256), dtype=torch.float32) * 0.15

    # Snapshot base quantized storage bytes to prove ZERO weight mutation
    orig_u4_qdata = model.diffusion_model.lin_u4.weight._qdata.clone()
    orig_u2_qdata = model.diffusion_model.lin_u2.weight._qdata.clone()

    patcher_orig = ModelPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    patcher_l1 = patcher_orig.clone()
    sdnq_ops.attach_sidechannel_loras(
        patcher_l1,
        {
            "diffusion_model.lin_u4.weight": [(up1, down1, scale1)],
            "diffusion_model.lin_u2.weight": [(up_u2, down_u2)],
        },
    )

    patcher_l12 = patcher_l1.clone()
    sdnq_ops.attach_sidechannel_loras(
        patcher_l12,
        {"diffusion_model.lin_u4.weight": [(up2, down2, scale2)]},
    )

    # Also mutate patcher_l1 AFTER cloning patcher_l12 to prove copy-on-write isolation!
    up3 = torch.randn((64, 4), dtype=torch.float32) * 0.5
    down3 = torch.randn((4, 256), dtype=torch.float32) * 0.5
    patcher_l1_mut = patcher_l1.clone()
    sdnq_ops.attach_sidechannel_loras(patcher_l1_mut, {"diffusion_model.lin_u4.weight": [(up3, down3, 2.0)]})

    def _run_apply(patcher, x):
        return WrapperExecutor.new_class_executor(
            patcher.model._apply_model,
            patcher.model,
            patcher.get_all_wrappers(WrappersMP.APPLY_MODEL),
        ).execute(x)

    dq_u4 = model.diffusion_model.lin_u4.weight.to(dtype=torch.float32).dequantize()
    dq_u2 = model.diffusion_model.lin_u2.weight.to(dtype=torch.float32).dequantize()
    b_f32 = bias.float()

    for x in (
        torch.randn((6, 256), dtype=torch.float32),
        torch.randn((2, 5, 256), dtype=torch.float32),
    ):
        # 1) Original unpatched patcher: no LoRA delta
        ref_base = F.linear(x, dq_u4, b_f32) + F.linear(x, dq_u2, None)
        out_orig = _run_apply(patcher_orig, x)
        assert torch.allclose(out_orig, ref_base, atol=1e-4, rtol=1e-4)

        # 2) patcher_l1: LoRA 1 only
        ref_l1 = (
            F.linear(x, dq_u4 + scale1 * (up1 @ down1), b_f32)
            + F.linear(x, dq_u2 + (up_u2 @ down_u2), None)
        )
        out_l1 = _run_apply(patcher_l1, x)
        assert torch.allclose(out_l1, ref_l1, atol=1e-4, rtol=1e-4)

        # 3) patcher_l12: stacked LoRA 1 + LoRA 2 (completely unaffected by patcher_l1_mut!)
        ref_l12 = (
            F.linear(x, dq_u4 + scale1 * (up1 @ down1) + scale2 * (up2 @ down2), b_f32)
            + F.linear(x, dq_u2 + (up_u2 @ down_u2), None)
        )
        out_l12 = _run_apply(patcher_l12, x)
        assert torch.allclose(out_l12, ref_l12, atol=1e-4, rtol=1e-4)

        # 4) CLIP encode_token_weights via object_patches (patch_model / unpatch_model)
        patcher_l12.patch_model(load_weights=False)
        out_clip_patched = model.encode_token_weights(x)
        ref_clip_l12 = F.linear(x, dq_u4 + scale1 * (up1 @ down1) + scale2 * (up2 @ down2), b_f32)
        assert torch.allclose(out_clip_patched, ref_clip_l12, atol=1e-4, rtol=1e-4)
        patcher_l12.unpatch_model(unpatch_weights=False)
        out_clip_unpatched = model.encode_token_weights(x)
        assert torch.allclose(out_clip_unpatched, F.linear(x, dq_u4, b_f32), atol=1e-4, rtol=1e-4)

    # Clear side-channel on patcher_l12 -> restores exact base output without affecting patcher_l1
    assert sdnq_ops.sidechannel_key_count(patcher_l12) == 3
    sdnq_ops.clear_sidechannel_loras(patcher_l12)
    assert sdnq_ops.sidechannel_key_count(patcher_l12) == 0
    assert sdnq_ops.sidechannel_key_count(patcher_l1) == 2

    x_chk = torch.randn((4, 256), dtype=torch.float32)
    assert torch.allclose(_run_apply(patcher_l12, x_chk), F.linear(x_chk, dq_u4, b_f32) + F.linear(x_chk, dq_u2, None), atol=1e-4, rtol=1e-4)
    assert torch.allclose(
        _run_apply(patcher_l1, x_chk),
        F.linear(x_chk, dq_u4 + scale1 * (up1 @ down1), b_f32) + F.linear(x_chk, dq_u2 + (up_u2 @ down_u2), None),
        atol=1e-4,
        rtol=1e-4,
    )

    # Base quantized storage must be 100% untouched
    assert torch.equal(model.diffusion_model.lin_u4.weight._qdata, orig_u4_qdata)
    assert torch.equal(model.diffusion_model.lin_u2.weight._qdata, orig_u2_qdata)

    print("PASS Tier 1 lossless LoRA side-channel (2D/3D parity, stacked LoRAs, CLIP encode_token_weights, clone isolation, clean unpatch)")


def _check_phase2a_conv2d_and_embedding():
    import comfy.memory_management as mm
    import comfy.model_management as model_mgmt
    from comfy.quant_ops import QuantizedTensor
    from modules_forge import sdnq_ops, sdnq_quant

    torch.manual_seed(777)

    # --- Conv2d ---
    cfg_conv = sdnq_quant.SDNQRuntimeConfig(
        weights_dtype="int8",
        quantize_on_gpu=False,
        quantize_conv_layers=True,
        quantize_embedding_layers=False,
    )
    ops_conv = sdnq_ops.make_sdnq_ops(cfg_conv)

    class _ToyConvNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_in = ops_conv.Conv2d(4, 64, kernel_size=3, padding=1, bias=True, device="cpu", dtype=torch.bfloat16)
            self.block_conv = ops_conv.Conv2d(64, 64, kernel_size=3, padding=1, bias=True, device="cpu", dtype=torch.bfloat16)
            self.conv_out = ops_conv.Conv2d(64, 64, kernel_size=3, padding=1, bias=False, device="cpu", dtype=torch.bfloat16)
            self.deconv = ops_conv.ConvTranspose2d(64, 64, kernel_size=3, padding=1, bias=False, device="cpu", dtype=torch.bfloat16)

    conv_sd = {
        "conv_in.weight": torch.randn((64, 4, 3, 3), dtype=torch.bfloat16),
        "conv_in.bias": torch.randn((64,), dtype=torch.bfloat16),
        "block_conv.weight": torch.randn((64, 64, 3, 3), dtype=torch.bfloat16),  # numel=36864 >= 16384
        "block_conv.bias": torch.randn((64,), dtype=torch.bfloat16),
        "conv_out.weight": torch.randn((64, 64, 3, 3), dtype=torch.bfloat16),  # skipped by conv_out segment
        "deconv.weight": torch.randn((64, 64, 3, 3), dtype=torch.bfloat16),  # ConvTranspose2d must NOT be quantized
    }
    cnet = _ToyConvNet()
    missing, unexpected = cnet.load_state_dict(conv_sd, strict=True)
    assert missing == [] and unexpected == []
    assert isinstance(cnet.block_conv.weight, QuantizedTensor)
    assert cnet.block_conv.weight._layout_cls == "SDNQLayout"
    assert tuple(cnet.block_conv.weight.shape) == (64, 64, 3, 3)
    assert cnet.block_conv.quant_format == "sdnq"
    assert sdnq_ops.should_use_sidechannel(cnet.block_conv, "sidechannel") is False
    # Skipped layers remain dense float
    assert not isinstance(cnet.conv_in.weight, QuantizedTensor)
    assert not isinstance(cnet.conv_out.weight, QuantizedTensor)
    assert not isinstance(cnet.deconv.weight, QuantizedTensor)

    # Forward parity vs F.conv2d(x, dq(W), b)
    x_img = torch.randn((2, 64, 8, 8), dtype=torch.bfloat16)
    dq_conv = cnet.block_conv.weight.dequantize()
    ref_conv = F.conv2d(x_img, dq_conv, cnet.block_conv.bias, padding=1)
    out_conv = cnet.block_conv(x_img)
    assert torch.allclose(out_conv, ref_conv, atol=1e-4, rtol=1e-4)

    # VBAR roundtrip + inplace set_weight on Conv2d
    c_aligned = mm.vram_aligned_size([cnet.block_conv.weight])
    c_buf = torch.empty((c_aligned,), dtype=torch.uint8)
    model_mgmt.cast_to_gathered([cnet.block_conv.weight], c_buf)
    [c_view] = mm.interpret_gathered_like([cnet.block_conv.weight], c_buf)
    assert torch.equal(c_view.dequantize(), dq_conv)
    cnet.block_conv.set_weight(dq_conv.float() + 0.05, inplace_update=True)
    assert isinstance(cnet.block_conv.weight, QuantizedTensor)

    # When quantize_conv_layers=False, block_conv stays dense
    ops_no_conv = sdnq_ops.make_sdnq_ops(sdnq_quant.SDNQRuntimeConfig(weights_dtype="int8", quantize_on_gpu=False, quantize_conv_layers=False))
    c_plain = ops_no_conv.Conv2d(64, 64, kernel_size=3, padding=1, bias=True, device="cpu", dtype=torch.bfloat16)
    c_plain.load_state_dict({"weight": conv_sd["block_conv.weight"], "bias": conv_sd["block_conv.bias"]}, strict=True)
    assert not isinstance(c_plain.weight, QuantizedTensor)

    # --- Embedding ---
    cfg_emb = sdnq_quant.SDNQRuntimeConfig(
        weights_dtype="uint4",
        quantize_on_gpu=False,
        quantize_conv_layers=False,
        quantize_embedding_layers=True,
    )
    ops_emb = sdnq_ops.make_sdnq_ops(cfg_emb)
    emb = ops_emb.Embedding(512, 64, device="cpu", dtype=torch.bfloat16)  # numel=32768 >= 16384
    emb_w = torch.randn((512, 64), dtype=torch.bfloat16)
    missing, unexpected = emb.load_state_dict({"weight": emb_w}, strict=True)
    assert missing == [] and unexpected == []
    assert isinstance(emb.weight, QuantizedTensor)
    assert emb.weight._layout_cls == "SDNQLayout"
    assert tuple(emb.weight.shape) == (512, 64)
    assert tuple(emb.state_dict()["weight"].shape) == (512, 64)
    assert emb.quant_format == "sdnq"
    assert sdnq_ops.should_use_sidechannel(emb, "sidechannel") is False

    idx = torch.tensor([[1, 5, 17, 511], [0, 42, 100, 255]], dtype=torch.long)
    dq_emb = emb.weight.dequantize()
    ref_emb = F.embedding(idx, dq_emb)
    out_emb = emb(idx)
    assert out_emb.dtype == torch.bfloat16
    assert torch.allclose(out_emb, ref_emb, atol=1e-4, rtol=1e-4)

    out_emb_f32 = emb(idx, out_dtype=torch.float32)
    assert out_emb_f32.dtype == torch.float32
    assert torch.allclose(out_emb_f32, F.embedding(idx, emb.weight.to(dtype=torch.float32).dequantize()), atol=1e-4, rtol=1e-4)

    out_host = emb.host_rows(idx, out_dtype=torch.float32)
    assert torch.allclose(out_host, out_emb_f32, atol=1e-5, rtol=1e-5)

    # VBAR roundtrip on Embedding
    e_aligned = mm.vram_aligned_size([emb.weight])
    e_buf = torch.empty((e_aligned,), dtype=torch.uint8)
    model_mgmt.cast_to_gathered([emb.weight], e_buf)
    [e_view] = mm.interpret_gathered_like([emb.weight], e_buf)
    assert torch.equal(e_view.dequantize(), dq_emb)

    # When quantize_embedding_layers=False, Embedding stays dense
    ops_no_emb = sdnq_ops.make_sdnq_ops(sdnq_quant.SDNQRuntimeConfig(weights_dtype="uint4", quantize_on_gpu=False, quantize_embedding_layers=False))
    emb_plain = ops_no_emb.Embedding(512, 64, device="cpu", dtype=torch.bfloat16)
    emb_plain.load_state_dict({"weight": emb_w}, strict=True)
    assert not isinstance(emb_plain.weight, QuantizedTensor)

    # Mixed base_ops delegation with real GGMLOps (GGUF tensor_type weights + SDNQ QuantizedTensor)
    from modules_forge.gguf import ops as gguf_ops
    import gguf

    mixed_ops = sdnq_ops.make_sdnq_ops(cfg_emb, base_ops=gguf_ops.GGMLOps)
    lin_gguf = mixed_ops.Linear(64, 64, bias=False, device="cpu", dtype=torch.bfloat16)
    ggml_w = gguf_ops.GGMLTensor(
        torch.zeros((64, 64), dtype=torch.float32),
        tensor_type=gguf.GGMLQuantizationType.F32,
        tensor_shape=torch.Size((64, 64)),
    )
    missing, unexpected = lin_gguf.load_state_dict({"weight": ggml_w}, strict=True)
    assert missing == [] and unexpected == []
    assert getattr(lin_gguf.weight, "tensor_type", None) == gguf.GGMLQuantizationType.F32

    lin_sdnq_mixed = mixed_ops.Linear(256, 64, bias=False, device="cpu", dtype=torch.bfloat16)
    qt_m = sdnq_quant.quantize_weight_tensor(torch.randn((64, 256), dtype=torch.bfloat16), cfg_emb, quant_device="cpu", return_device="cpu")
    missing, unexpected = lin_sdnq_mixed.load_state_dict({"weight": qt_m}, strict=True)
    assert missing == [] and unexpected == []
    assert isinstance(lin_sdnq_mixed.weight, QuantizedTensor) and lin_sdnq_mixed.weight._layout_cls == "SDNQLayout"
    x_m = torch.randn((4, 256), dtype=torch.bfloat16)
    assert torch.allclose(lin_sdnq_mixed(x_m), F.linear(x_m, qt_m.dequantize()), atol=1e-4, rtol=1e-4)

    print("PASS Phase 2A SDNQOps.Conv2d and SDNQOps.Embedding quantization, VBAR roundtrip, and forward parity")


def _check_inference_mode_detach_pickle_and_triton_allocator():
    import pickle
    from comfy.quant_ops import QuantizedTensor
    from modules_forge import sdnq_quant

    layout = sdnq_quant.ensure_layout_registered()

    # 1. SDNQLayout.Params must be picklable for torch._inductor AOTAutogradCache
    raw = pickle.dumps(layout.Params)
    assert pickle.loads(raw) is layout.Params
    assert pickle.loads(pickle.dumps(layout)) is layout

    # 2. Parameter(qt), detach(), state_dict(), clone() must work across all inference_mode combinations
    torch.manual_seed(13)
    w = torch.randn((64, 256), dtype=torch.bfloat16)
    for qt_inf in (False, True):
        with torch.inference_mode(qt_inf):
            qt = sdnq_quant.quantize_weight_tensor(w, quant_device="cpu", return_device="cpu")
            if qt_inf:
                qt = QuantizedTensor(qt._qdata.clone(), "SDNQLayout", qt._params.clone())
        assert qt.is_inference() is qt_inf
        for call_inf in (False, True):
            with torch.inference_mode(call_inf):
                p = torch.nn.Parameter(qt, requires_grad=False)
                d = p.detach()
                mod = torch.nn.Module()
                mod.weight = p
                sd = mod.state_dict()
                assert "weight" in sd and isinstance(sd["weight"], QuantizedTensor)
                assert p.is_inference() is qt_inf
                assert d.is_inference() is qt_inf

    # 3. ensure_triton_allocator configures Triton ContextVar allocator when NullAllocator is active
    # and preserves any pre-existing custom allocator without touching CUDA hardware.
    if importlib.util.find_spec("triton") is not None:
        import triton
        from triton.runtime import _allocation

        orig_alloc = _allocation._allocator.get()
        try:
            triton.set_allocator(_allocation._NULL_ALLOCATOR)
            assert isinstance(_allocation._allocator.get(), _allocation.NullAllocator)
            sdnq_quant.ensure_triton_allocator(device="cpu")
            assert isinstance(_allocation._allocator.get(), _allocation.NullAllocator), "CPU must not set CUDA allocator"

            sdnq_quant.ensure_triton_allocator(device="cuda:0")
            assert _allocation._allocator.get() is sdnq_quant._triton_cuda_allocator

            custom_alloc = lambda size, align, stream: None
            triton.set_allocator(custom_alloc)
            sdnq_quant.ensure_triton_allocator(device="cuda:0")
            assert _allocation._allocator.get() is custom_alloc, "must not clobber existing custom allocator"
        finally:
            triton.set_allocator(orig_alloc)
    else:
        print("SKIP Triton allocator guard check (optional triton package not installed)")

    print("PASS inference_mode detach/Parameter/state_dict, SDNQLayout pickle roundtrip, and Triton allocator guard")


def run_checks():
    _run_lazy_import_hygiene_subprocess()
    _check_config_and_resolve()
    if importlib.util.find_spec("sdnq") is None:
        print("SKIP real sdnq quantization engine checks (optional sdnq package not installed)")
        return
    _check_layout_aimdo_and_ops()
    _check_mocked_quantized_matmul_dispatch()
    _check_requantize_vbar_and_set_weight()
    _check_quantize_state_dict_and_ops_linear()
    _check_tier1_sidechannel_lora()
    _check_phase2a_conv2d_and_embedding()
    _check_inference_mode_detach_pickle_and_triton_allocator()


def test_sdnq_core():
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=env, capture_output=True, text=True)
    assert proc.returncode == 0 and proc.stdout.strip().splitlines()[-1:] == ["OK"], proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [
            str(ROOT / "launch.py"),
            "--always-cpu",
            "--skip-prepare-environment",
            "--no-download-sd-model",
            "--data-dir",
            data,
        ]
        from modules_forge import bootstrap

        bootstrap.initialize()
        from modules import shared_init

        shared_init.initialize()
        run_checks()
        print("OK")
