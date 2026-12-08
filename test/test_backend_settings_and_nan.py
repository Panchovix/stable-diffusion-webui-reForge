import contextlib
import importlib
import inspect
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks():
    import numpy as np
    import torch
    from PIL import Image
    import comfy.cli_args
    import comfy.ldm.modules.attention as comfy_attn
    import comfy.model_management
    from comfy.model_base import ModelType
    from comfy.nested_tensor import NestedTensor
    from modules import devices, hashes, processing, sd_models, sd_text_encoder, sd_vae, shared
    from modules_forge import forge_loader, forge_model, media, native_pipeline, role_loader, sampling_host, vae_nan

    checks = {}

    # ------------------------------------------------------------------
    # 1. devices.test_for_nans
    # ------------------------------------------------------------------
    prev_disable_nan = shared.cmd_opts.disable_nan_check
    try:
        shared.cmd_opts.disable_nan_check = False
        devices.test_for_nans(torch.zeros((2, 2), dtype=torch.float32), "ok_tensor")

        def raises_nans(val, where="test_nan"):
            try:
                devices.test_for_nans(val, where)
                return None
            except devices.NansException as e:
                return str(e)

        msg_nan = raises_nans(torch.tensor([1.0, float("nan")]), "unet")
        msg_inf = raises_nans(torch.tensor([1.0, float("inf")]), "vae")
        msg_ninf = raises_nans(torch.tensor([1.0, float("-inf")]), "vae")
        nested_bad = NestedTensor((torch.ones((1, 2)), torch.tensor([[1.0, float("nan")]])))
        msg_nested = raises_nans(nested_bad, "nested")
        msg_dict = raises_nans({"waveform": torch.tensor([float("nan")]), "sample_rate": 44100}, "audio")
        msg_list = raises_nans([torch.ones(2), (torch.tensor([float("inf")]),)], "list")
        msg_wrap = raises_nans(types.SimpleNamespace(samples=torch.tensor([float("nan")])), "wrap_samples")
        msg_wrap_data = raises_nans(types.SimpleNamespace(data=torch.tensor([float("inf")])), "wrap_data")
        devices.test_for_nans({"waveform": torch.zeros(4), "sample_rate": 44100}, "audio_ok")

        checks["devices.test_for_nans catches NaN, Inf, -Inf, NestedTensor, dicts, lists and wrappers with actionable message"] = (
            msg_nan is not None and "unet" in msg_nan and "--disable-nan-check" in msg_nan and "auto_vae_precision" in msg_nan
            and msg_inf is not None and "vae" in msg_inf
            and msg_ninf is not None
            and msg_nested is not None and "nested" in msg_nested
            and msg_dict is not None and "audio" in msg_dict
            and msg_list is not None
            and msg_wrap is not None
            and msg_wrap_data is not None
        )

        shared.cmd_opts.disable_nan_check = True
        devices.test_for_nans(torch.tensor([float("nan"), float("inf")]), "ignored")
        checks["devices.test_for_nans honors --disable-nan-check"] = True
    finally:
        shared.cmd_opts.disable_nan_check = prev_disable_nan

    # ------------------------------------------------------------------
    # 2. vae_nan.decode_with_nan_fallback & wiring
    # ------------------------------------------------------------------
    @contextlib.contextmanager
    def opt_overrides(**kwargs):
        prev = {k: (k in shared.opts.data, shared.opts.data.get(k)) for k in kwargs}
        for k, v in kwargs.items():
            shared.opts.data[k] = v
        try:
            yield
        finally:
            for k, (had, val) in prev.items():
                if had:
                    shared.opts.data[k] = val
                else:
                    shared.opts.data.pop(k, None)

    class DummyVae:
        def __init__(self, dtype=torch.float16):
            self.vae_dtype = dtype
            self.device = torch.device("cpu")
            self.first_stage_model = torch.nn.Linear(2, 2).to(dtype=torch.float32)
            self.patcher = None

    with opt_overrides(auto_vae_precision=True, auto_vae_precision_bfloat16=False):
        vae = DummyVae(torch.float16)
        calls = []

        def decode_fp16_nan():
            calls.append(vae.vae_dtype)
            if vae.vae_dtype == torch.float16:
                return torch.tensor([float("nan")])
            return torch.tensor([0.5])

        out = vae_nan.decode_with_nan_fallback(vae, decode_fp16_nan, label="test vae")
        checks["decode_with_nan_fallback casts to fp32 when fp16 produces NaN and auto_vae_precision=True"] = (
            torch.equal(out, torch.tensor([0.5])) and calls == [torch.float16, torch.float32] and vae.vae_dtype == torch.float32
        )

    with opt_overrides(auto_vae_precision=True, auto_vae_precision_bfloat16=True):
        vae_bf = DummyVae(torch.float16)
        calls_bf = []

        def decode_bf16_ok():
            calls_bf.append(vae_bf.vae_dtype)
            if vae_bf.vae_dtype == torch.float16:
                return torch.tensor([float("nan")])
            return torch.tensor([0.25])

        with mock.patch.object(vae_nan, "_supports_bf16", return_value=True):
            out_bf = vae_nan.decode_with_nan_fallback(vae_bf, decode_bf16_ok, label="bf16 vae")
        checks["decode_with_nan_fallback tries bf16 first when auto_vae_precision_bfloat16=True and supported"] = (
            torch.equal(out_bf, torch.tensor([0.25])) and calls_bf == [torch.float16, torch.bfloat16] and vae_bf.vae_dtype == torch.bfloat16
        )

        vae_esc = DummyVae(torch.float16)
        calls_esc = []

        def decode_esc():
            calls_esc.append(vae_esc.vae_dtype)
            if vae_esc.vae_dtype in (torch.float16, torch.bfloat16):
                return torch.tensor([float("inf")])
            return torch.tensor([0.75])

        with mock.patch.object(vae_nan, "_supports_bf16", return_value=True):
            out_esc = vae_nan.decode_with_nan_fallback(vae_esc, decode_esc, label="esc vae")
        checks["decode_with_nan_fallback escalates bf16 -> fp32 if bf16 still fails"] = (
            torch.equal(out_esc, torch.tensor([0.75])) and calls_esc == [torch.float16, torch.bfloat16, torch.float32]
        )

    with opt_overrides(auto_vae_precision=False, auto_vae_precision_bfloat16=False):
        vae_no = DummyVae(torch.float16)
        raised_no_retry = None
        try:
            vae_nan.decode_with_nan_fallback(vae_no, lambda: torch.tensor([float("nan")]), label="disabled retry")
        except devices.NansException as e:
            raised_no_retry = str(e)
        checks["decode_with_nan_fallback skips retry and raises NansException when auto_vae_precision=False"] = (
            raised_no_retry is not None and "disabled retry" in raised_no_retry and vae_no.vae_dtype == torch.float16
        )

    with opt_overrides(auto_vae_precision=True, auto_vae_precision_bfloat16=False):
        mock_vae = types.SimpleNamespace(vae_dtype=torch.float16)
        mock_out = vae_nan.decode_with_nan_fallback(
            mock_vae,
            lambda: {"waveform": torch.tensor([float("nan")]) if mock_vae.vae_dtype == torch.float16 else torch.tensor([0.1]), "sample_rate": 44100},
            label="audio vae",
        )
        raised_still_bad = None
        mock_vae2 = types.SimpleNamespace(vae_dtype=torch.float32)
        try:
            vae_nan.decode_with_nan_fallback(mock_vae2, lambda: torch.tensor([float("nan")]), label="still bad")
        except devices.NansException as e:
            raised_still_bad = str(e)
        checks["decode_with_nan_fallback handles mock VAE without first_stage_model/device, audio dicts, and raises NansException if still NaN"] = (
            torch.equal(mock_out["waveform"], torch.tensor([0.1]))
            and raised_still_bad is not None and "still bad" in raised_still_bad
        )

    # Wiring checks: forge_model.NativeModel, forge_loader.patched_decode_first_stage, native_pipeline, sampling_host
    with opt_overrides(auto_vae_precision=True, auto_vae_precision_bfloat16=False):
        nv = DummyVae(torch.float16)
        nv.decode = lambda x: torch.tensor([float("nan")]) if nv.vae_dtype == torch.float16 else torch.full((1, 2, 2, 3), 0.75)
        nm = forge_model.NativeModel.__new__(forge_model.NativeModel)
        nm.forge_objects = types.SimpleNamespace(
            vae=nv,
            unet=types.SimpleNamespace(model=types.SimpleNamespace(latent_format=types.SimpleNamespace(process_out=lambda z: z))),
        )
        nm_out = nm.decode_first_stage(torch.zeros((1, 4, 2, 2)))

        # Runtime check on native_pipeline.decode and native_pipeline.run_audio_decode
        np_vae = DummyVae(torch.float16)
        np_vae.decode = lambda x: torch.tensor([float("nan")]) if np_vae.vae_dtype == torch.float16 else torch.full((1, 2, 2, 3), 0.5)
        with mock.patch.object(sd_vae, "apply_vae_reflective_padding", lambda v: None):
            np_decoded = native_pipeline.decode(np_vae, torch.zeros((1, 4, 2, 2)))

        aud_vae = DummyVae(torch.float16)
        aud_call_count = [0]

        def fake_audio_recipe(audio_vae, samples):
            aud_call_count[0] += 1
            if audio_vae.vae_dtype == torch.float16:
                return {"waveform": torch.tensor([[float("nan")]]), "sample_rate": 44100}
            return {"waveform": torch.tensor([[0.2]]), "sample_rate": 44100}

        aud_p = types.SimpleNamespace(native_audio=[], native_sample_rate=None)
        aud_family = types.SimpleNamespace(audio_decode="dummy_audio_recipe")
        with mock.patch.object(native_pipeline, "recipe", return_value=fake_audio_recipe):
            native_pipeline.run_audio_decode(aud_p, aud_family, aud_vae, torch.zeros((1, 8, 4)))

        checks["NativeModel.decode_first_stage, forge_loader, sampling_host and native_pipeline wire decode_with_nan_fallback"] = (
            torch.equal(nm_out, torch.full((1, 3, 2, 2), 0.5))
            and torch.equal(np_decoded, torch.full((1, 2, 2, 3), 0.5))
            and np_vae.vae_dtype == torch.float32
            and aud_call_count[0] == 2
            and len(aud_p.native_audio) == 1
            and torch.allclose(aud_p.native_audio[0], torch.tensor([0.2]))
            and aud_p.native_sample_rate == 44100
            and "vae_nan.decode_with_nan_fallback" in inspect.getsource(forge_loader.load_model_for_a1111)
            and "vae_nan.decode_with_nan_fallback" in inspect.getsource(sampling_host.sample_processing)
        )

    # ------------------------------------------------------------------
    # 3. sync_disable_mmap & sync_upcast_attn
    # ------------------------------------------------------------------
    import comfy.utils
    prev_mmap_cli = comfy.cli_args.args.disable_mmap
    prev_mmap_mod = comfy.utils.DISABLE_MMAP
    prev_cmd_mmap = shared.cmd_opts.disable_mmap
    try:
        shared.cmd_opts.disable_mmap = False
        with opt_overrides(disable_mmap_load_safetensors=True):
            enabled_mmap = vae_nan.sync_disable_mmap()
            cli_true, mod_true = comfy.cli_args.args.disable_mmap, comfy.utils.DISABLE_MMAP
        with opt_overrides(disable_mmap_load_safetensors=False):
            disabled_mmap = vae_nan.sync_disable_mmap()
            cli_false, mod_false = comfy.cli_args.args.disable_mmap, comfy.utils.DISABLE_MMAP
        checks["sync_disable_mmap updates comfy.cli_args.args.disable_mmap and comfy.utils.DISABLE_MMAP"] = (
            enabled_mmap is True and cli_true is True and mod_true is True
            and disabled_mmap is False and cli_false is False and mod_false is False
        )
    finally:
        shared.cmd_opts.disable_mmap = prev_cmd_mmap
        comfy.cli_args.args.disable_mmap = prev_mmap_cli
        comfy.utils.DISABLE_MMAP = prev_mmap_mod

    prev_force_upcast = comfy.cli_args.args.force_upcast_attention
    prev_cmd_force_upcast = getattr(shared.cmd_opts, "force_upcast_attention", False)
    prev_cmd_dont_upcast = getattr(shared.cmd_opts, "dont_upcast_attention", False)
    prev_attn_pytorch = comfy_attn.attention_pytorch
    prev_opt_attn = comfy_attn.optimized_attention
    prev_force_dtype = comfy_attn.FORCE_UPCAST_ATTENTION_DTYPE
    try:
        seen_calls = []

        def fake_orig_attn(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
            seen_calls.append((q.dtype, k.dtype, v.dtype, mask.dtype if mask is not None else None))
            return q + 0.0

        comfy_attn.attention_pytorch = fake_orig_attn
        comfy_attn.optimized_attention = fake_orig_attn
        if hasattr(vae_nan, "_orig_attention_pytorch"):
            delattr(vae_nan, "_orig_attention_pytorch")
        if hasattr(comfy_attn.attention_pytorch, "_orig_attention_pytorch"):
            delattr(comfy_attn.attention_pytorch, "_orig_attention_pytorch")

        shared.cmd_opts.force_upcast_attention = False
        shared.cmd_opts.dont_upcast_attention = False
        with opt_overrides(upcast_attn=True):
            res_on_1 = vae_nan.sync_upcast_attn()
            wrapper_1 = comfy_attn.attention_pytorch
            opt_after_1 = comfy_attn.optimized_attention
            res_on_2 = vae_nan.sync_upcast_attn()
            wrapper_2 = comfy_attn.attention_pytorch
            q16 = torch.ones((1, 4, 8), dtype=torch.float16)
            m16 = torch.zeros((1, 1, 4, 4), dtype=torch.float16)
            out16 = comfy_attn.attention_pytorch(q16, q16, q16, 1, mask=m16)

        with opt_overrides(upcast_attn=False):
            res_off = vae_nan.sync_upcast_attn()
            out_off = comfy_attn.attention_pytorch(q16, q16, q16, 1, mask=m16)

        custom_opt = lambda *a, **kw: None
        comfy_attn.optimized_attention = custom_opt
        with opt_overrides(upcast_attn=True):
            vae_nan.sync_upcast_attn()
            opt_preserved = comfy_attn.optimized_attention is custom_opt

        checks["sync_upcast_attn wraps attention_pytorch idempotently, upcasts fp16 q/k/v/mask, respects toggle, preserves non-pytorch optimized_attention"] = (
            res_on_1 is True and res_on_2 is True and wrapper_1 is wrapper_2 and opt_after_1 is wrapper_1
            and seen_calls[0] == (torch.float32, torch.float32, torch.float32, torch.float32)
            and out16.dtype == torch.float16
            and res_off is False
            and seen_calls[1] == (torch.float16, torch.float16, torch.float16, torch.float16)
            and out_off.dtype == torch.float16
            and opt_preserved
            and len(seen_calls) == 2
        )
    finally:
        comfy.cli_args.args.force_upcast_attention = prev_force_upcast
        shared.cmd_opts.force_upcast_attention = prev_cmd_force_upcast
        shared.cmd_opts.dont_upcast_attention = prev_cmd_dont_upcast
        comfy_attn.attention_pytorch = prev_attn_pytorch
        comfy_attn.optimized_attention = prev_opt_attn
        comfy_attn.FORCE_UPCAST_ATTENTION_DTYPE = prev_force_dtype
        if hasattr(vae_nan, "_orig_attention_pytorch"):
            delattr(vae_nan, "_orig_attention_pytorch")

    # ------------------------------------------------------------------
    # 4. fp8_e4m3fn_fast & comfy_load_overrides
    # ------------------------------------------------------------------
    PerformanceFeature = comfy.cli_args.PerformanceFeature
    opts_fast = role_loader.model_options({}, {}, "fp8_e4m3fn_fast", torch.device("cpu"))
    opts_plain = role_loader.model_options({}, {}, "fp8_e4m3fn", torch.device("cpu"))

    prev_fast = comfy.cli_args.args.fast
    try:
        base_set = {PerformanceFeature.CublasOps}
        comfy.cli_args.args.fast = base_set
        with forge_loader.comfy_load_overrides(fp8_fast=True):
            in_set = PerformanceFeature.Fp8MatrixMultiplication in comfy.cli_args.args.fast and PerformanceFeature.CublasOps in comfy.cli_args.args.fast
        after_set = comfy.cli_args.args.fast is base_set and PerformanceFeature.Fp8MatrixMultiplication not in comfy.cli_args.args.fast

        base_list = [PerformanceFeature.CublasOps]
        comfy.cli_args.args.fast = base_list
        try:
            with forge_loader.comfy_load_overrides(fp8_fast=True):
                in_list = isinstance(comfy.cli_args.args.fast, list) and PerformanceFeature.Fp8MatrixMultiplication in comfy.cli_args.args.fast
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        after_list = comfy.cli_args.args.fast is base_list and isinstance(comfy.cli_args.args.fast, list) and PerformanceFeature.Fp8MatrixMultiplication not in comfy.cli_args.args.fast

        checks["fp8_e4m3fn_fast sets fp8_optimizations and comfy_load_overrides handles set/list args.fast cleanly"] = (
            forge_loader.UNET_DTYPES["fp8_e4m3fn_fast"] == torch.float8_e4m3fn
            and opts_fast.get("fp8_optimizations") is True and opts_fast.get("dtype") == torch.float8_e4m3fn
            and not opts_plain.get("fp8_optimizations")
            and in_set and after_set and in_list and after_list
        )
    finally:
        comfy.cli_args.args.fast = prev_fast

    # ------------------------------------------------------------------
    # 5. sd_text_encoder_dtype & sd_vae_dtype
    # ------------------------------------------------------------------
    te_map_ok = (
        forge_loader.resolve_te_dtype("Automatic") is None
        and forge_loader.resolve_te_dtype("fp32") == torch.float32
        and forge_loader.resolve_te_dtype("fp16") == torch.float16
        and forge_loader.resolve_te_dtype("bf16") == torch.bfloat16
        and forge_loader.resolve_te_dtype("fp8_e4m3fn") == torch.float8_e4m3fn
        and forge_loader.resolve_te_dtype("fp8_e5m2") == torch.float8_e5m2
    )
    vae_map_ok = (
        forge_loader.resolve_vae_dtype_and_device("Automatic") == (None, None)
        and forge_loader.resolve_vae_dtype_and_device("fp32") == (torch.float32, None)
        and forge_loader.resolve_vae_dtype_and_device("fp16") == (torch.float16, None)
        and forge_loader.resolve_vae_dtype_and_device("bf16") == (torch.bfloat16, None)
        and forge_loader.resolve_vae_dtype_and_device("cpu") == (None, torch.device("cpu"))
    )

    prev_te_flags = {k: getattr(comfy.cli_args.args, k) for k in ("fp32_text_enc", "fp16_text_enc", "bf16_text_enc", "fp8_e4m3fn_text_enc", "fp8_e5m2_text_enc", "fp32_vae", "fp16_vae", "bf16_vae", "cpu_vae")}
    try:
        comfy.cli_args.args.fp32_text_enc = True
        comfy.cli_args.args.fp16_vae = True
        with forge_loader.comfy_load_overrides(te_dtype_opt="Automatic", vae_dtype_opt="Automatic"):
            kept_auto = comfy.cli_args.args.fp32_text_enc is True and comfy.cli_args.args.fp16_vae is True
        with forge_loader.comfy_load_overrides(te_dtype_opt="fp8_e4m3fn", vae_dtype_opt="cpu"):
            overridden = (
                comfy.cli_args.args.fp8_e4m3fn_text_enc is True
                and comfy.cli_args.args.fp32_text_enc is False
                and comfy.cli_args.args.cpu_vae is True
                and comfy.cli_args.args.fp16_vae is False
            )
        restored = comfy.cli_args.args.fp32_text_enc is True and comfy.cli_args.args.fp8_e4m3fn_text_enc is False and comfy.cli_args.args.fp16_vae is True and comfy.cli_args.args.cpu_vae is False
    finally:
        for k, v in prev_te_flags.items():
            setattr(comfy.cli_args.args, k, v)

    captured_clip_opts = []
    fake_load_torch = lambda *a, **kw: ({}, {}) if kw.get("return_metadata") else {}
    with opt_overrides(sd_text_encoder_dtype="bf16"):
        with mock.patch.object(role_loader, "reject", lambda p: None), \
                mock.patch.object(role_loader, "check_text_encoder", lambda *a, **kw: None), \
                mock.patch("comfy.utils.load_torch_file", side_effect=fake_load_torch), \
                mock.patch("comfy.sd.load_text_encoder_state_dicts", side_effect=lambda *a, **kw: captured_clip_opts.append(kw.get("model_options")) or types.SimpleNamespace(cond_stage_model=torch.nn.Linear(2, 2))):
            role_loader.load_text_encoders(["/fake/te.safetensors"], types.SimpleNamespace(id="sdxl", clip_type=None), options={"load_device": torch.device("cpu")})
            role_loader.load_text_encoders(["/fake/te_gguf_ops.safetensors"], types.SimpleNamespace(id="sdxl", clip_type=None), options={"custom_operations": object()})
    checks["sd_text_encoder_dtype resolves dtypes, preserves Automatic CLI flags, passes dtype for normal TE and skips GGUF"] = (
        te_map_ok and vae_map_ok and kept_auto and overridden and restored
        and captured_clip_opts[0].get("dtype") == torch.bfloat16
        and "dtype" not in captured_clip_opts[1]
    )

    # role_loader.load_vae & sd_vae._rebuild_vae & apply_vae_dtype / reload_vae_dtype
    captured_vae_init = []
    fake_vae_cls = lambda *a, **kw: captured_vae_init.append(kw) or types.SimpleNamespace(
        vae_dtype=kw.get("dtype"),
        device=kw.get("device"),
        first_stage_model=torch.nn.Linear(2, 2),
        patcher=None,
        throw_exception_if_invalid=lambda: None,
    )
    with opt_overrides(sd_vae_dtype="fp32"):
        with mock.patch.object(role_loader, "reject", lambda p: None), \
                mock.patch("comfy.utils.load_torch_file", side_effect=fake_load_torch), \
                mock.patch("comfy.sd.VAE", side_effect=fake_vae_cls):
            role_loader.load_vae("/fake/vae.safetensors")
    with opt_overrides(sd_vae_dtype="cpu"):
        with mock.patch.object(role_loader, "reject", lambda p: None), \
                mock.patch("comfy.utils.load_torch_file", side_effect=fake_load_torch), \
                mock.patch("comfy.sd.VAE", side_effect=fake_vae_cls):
            role_loader.load_vae("/fake/vae.safetensors")

    rebuild_calls = []
    with opt_overrides(sd_vae_dtype="bf16"):
        with mock.patch("comfy.sd.VAE", side_effect=lambda *a, **kw: rebuild_calls.append(kw) or types.SimpleNamespace(vae_dtype=kw.get("dtype"), device=kw.get("device"), first_stage_model=torch.nn.Linear(2, 2), throw_exception_if_invalid=lambda: None)):
            sd_vae._rebuild_vae(types.SimpleNamespace(forge_objects=types.SimpleNamespace()), types.SimpleNamespace(device=torch.device("cpu")), {})

    # reload_vae_dtype when no model is loaded is a clean no-op
    with mock.patch.object(sd_models.model_data, "sd_model", None):
        sd_vae.reload_vae_dtype()

    # apply_vae_dtype and reload_vae_dtype update active model VAE dtype and load_settings
    test_vae = DummyVae(torch.float16)
    test_model = types.SimpleNamespace(forge_objects=types.SimpleNamespace(vae=test_vae), load_settings={})
    with opt_overrides(sd_vae_dtype="fp32"):
        with mock.patch.object(sd_models.model_data, "sd_model", test_model):
            sd_vae.reload_vae_dtype()
    checks["sd_vae_dtype flows through role_loader.load_vae, sd_vae._rebuild_vae, apply_vae_dtype and reload_vae_dtype"] = (
        captured_vae_init[0].get("dtype") == torch.float32
        and captured_vae_init[1].get("device") == torch.device("cpu")
        and rebuild_calls[0].get("dtype") == torch.bfloat16
        and test_vae.vae_dtype == torch.float32
        and test_model.load_settings.get("sd_vae_dtype") == "fp32"
    )

    # Dynamic VAE dtype/device switching clears dynamic_vbars & _v* attrs, sets archived dtypes
    # without mutating CPU tensors in place, and crosses CPU boundary via ModelPatcher.
    import comfy.model_patcher
    from modules.api import api as api_mod

    class FakeVbar:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class FakeDynamicPatcher:
        def __init__(self, device):
            self.load_device = device
            self.offload_device = torch.device("cpu")
            self.fast_disk = False
            self.detached = []

        def is_dynamic(self):
            return True

        def detach(self, unpatch_all=True):
            self.detached.append(unpatch_all)

        def register_load_device(self, device):
            self.load_device = device

    def make_dynamic_vae():
        mod = torch.nn.Linear(2, 2).to(dtype=torch.float16)
        mod.dynamic_vbars = {torch.device("cuda:0"): FakeVbar()}
        mod._v = ("vbar", 0, 16)
        mod._v_signature = 1
        mod._v_weight = mod.weight
        mod._v_bias = mod.bias
        mod._v_block = ("vbar", 0, 16)
        mod._v_relayout = False
        patcher = FakeDynamicPatcher(torch.device("cuda:0"))
        v = types.SimpleNamespace(
            vae_dtype=torch.float16,
            device=torch.device("cuda:0"),
            working_dtypes=[torch.float32, torch.bfloat16, torch.float16],
            first_stage_model=mod,
            patcher=patcher,
        )
        return v, mod, patcher, mod.dynamic_vbars[torch.device("cuda:0")]

    dyn_vae_cast, dyn_mod_cast, dyn_patcher_cast, dyn_vbar_cast = make_dynamic_vae()
    with mock.patch("comfy.model_management.synchronize", lambda: None), \
            mock.patch("comfy.model_management.current_loaded_models", []):
        vae_nan._cast_vae(dyn_vae_cast, torch.float32)

    cast_v_attrs_cleared = all(not hasattr(dyn_mod_cast, a) for a in ("_v", "_v_signature", "_v_weight", "_v_bias", "_v_block", "_v_relayout"))
    checks["vae_nan._cast_vae resets dynamic_vbars, archives dtype, preserves CPU weight dtype"] = (
        dyn_vbar_cast.closed
        and dyn_mod_cast.dynamic_vbars == {}
        and dyn_patcher_cast.detached == [True]
        and cast_v_attrs_cleared
        and getattr(dyn_mod_cast, "weight_comfy_model_dtype", None) == torch.float32
        and getattr(dyn_mod_cast, "bias_comfy_model_dtype", None) == torch.float32
        and dyn_mod_cast.weight.dtype == torch.float16
        and dyn_vae_cast.vae_dtype == torch.float32
    )

    dyn_vae_opt, dyn_mod_opt, dyn_patcher_opt, dyn_vbar_opt = make_dynamic_vae()
    dyn_model_opt = types.SimpleNamespace(forge_objects=types.SimpleNamespace(vae=dyn_vae_opt), load_settings={})
    with opt_overrides(sd_vae_dtype="fp32"), \
            mock.patch("comfy.model_management.synchronize", lambda: None), \
            mock.patch("comfy.model_management.current_loaded_models", []):
        sd_vae.apply_vae_dtype(dyn_model_opt)

    opt_v_attrs_cleared = all(not hasattr(dyn_mod_opt, a) for a in ("_v", "_v_signature", "_v_weight", "_v_bias", "_v_block", "_v_relayout"))
    dyn_kept_cpu_fp16 = dyn_mod_opt.weight.dtype == torch.float16 and getattr(dyn_mod_opt, "weight_comfy_model_dtype", None) == torch.float32
    with opt_overrides(sd_vae_dtype="cpu"), \
            mock.patch("comfy.model_management.synchronize", lambda: None), \
            mock.patch("comfy.model_management.current_loaded_models", []):
        sd_vae.apply_vae_dtype(dyn_model_opt)

    cpu_patcher_ok = (
        isinstance(dyn_vae_opt.patcher, comfy.model_patcher.ModelPatcher)
        and not dyn_vae_opt.patcher.is_dynamic()
        and dyn_vae_opt.patcher.load_device == torch.device("cpu")
        and dyn_vae_opt.device == torch.device("cpu")
    )

    with opt_overrides(sd_vae_dtype="Automatic"), \
            mock.patch("comfy.model_management.synchronize", lambda: None), \
            mock.patch("comfy.model_management.vae_device", lambda: torch.device("cuda:0")), \
            mock.patch("comfy.model_patcher.CoreModelPatcher", lambda m, **kw: FakeDynamicPatcher(kw["load_device"])), \
            mock.patch("comfy.model_management.current_loaded_models", []):
        sd_vae.apply_vae_dtype(dyn_model_opt)

    checks["sd_vae.apply_vae_dtype handles dynamic VAE fp32 cast and cpu boundary ModelPatcher replacement"] = (
        dyn_vbar_opt.closed
        and dyn_mod_opt.dynamic_vbars == {}
        and dyn_patcher_opt.detached == [True, True]
        and opt_v_attrs_cleared
        and dyn_kept_cpu_fp16
        and cpu_patcher_ok
        and dyn_vae_opt.device == torch.device("cuda:0")
        and isinstance(dyn_vae_opt.patcher, FakeDynamicPatcher)
        and dyn_vae_opt.patcher.load_device == torch.device("cuda:0")
    )
    checks["CHECKPOINT_LOAD_OPTIONS includes sd_text_encoder_dtype and sd_vae_dtype"] = (
        "sd_text_encoder_dtype" in api_mod.CHECKPOINT_LOAD_OPTIONS
        and "sd_vae_dtype" in api_mod.CHECKPOINT_LOAD_OPTIONS
    )

    # ------------------------------------------------------------------
    # 6. hashes.sha256 & no_hashing
    # ------------------------------------------------------------------
    prev_cmd_no_hash = shared.cmd_opts.no_hashing
    try:
        shared.cmd_opts.no_hashing = False
        with opt_overrides(no_hashing=True):
            with mock.patch.object(hashes, "calculate_sha256", side_effect=AssertionError("should not hash")):
                no_hash_res = hashes.sha256("/fake/model.safetensors", "checkpoint/fake")
        checks["hashes.sha256 honors opts.no_hashing=True"] = no_hash_res is None
    finally:
        shared.cmd_opts.no_hashing = prev_cmd_no_hash

    # ------------------------------------------------------------------
    # 7. skip_load_model_at_start
    # ------------------------------------------------------------------
    prev_cmd_skip = shared.cmd_opts.skip_load_model_at_start
    try:
        shared.cmd_opts.skip_load_model_at_start = False
        with mock.patch.object(sd_models.model_data, "sd_model", None):
            with opt_overrides(skip_load_model_at_start=True):
                with mock.patch.object(sd_models, "reload_model_weights", side_effect=AssertionError("should defer")):
                    got_skip = sd_models.model_data.get_sd_model()

            p_skip = processing.StableDiffusionProcessing(outpath_samples="/tmp", outpath_grids="/tmp", prompt="x")
            reload_called = []
            with opt_overrides(skip_load_model_at_start=True):
                with mock.patch.object(sd_models, "reload_model_weights_if_changed", lambda: reload_called.append(True)), \
                        mock.patch.object(processing, "process_images_inner", lambda p_: "inner_res"):
                    res_proc = processing.process_images(p_skip)
        checks["skip_load_model_at_start defers SdModelData.get_sd_model and process_images initial load"] = (
            got_skip is None and reload_called == [] and res_proc == "inner_res"
        )
    finally:
        shared.cmd_opts.skip_load_model_at_start = prev_cmd_skip

    # ------------------------------------------------------------------
    # 8. detect_sampling_info, SDXL v-pred / Flow / ztsnr, not sizes bug
    # ------------------------------------------------------------------
    info_tensor = forge_loader.detect_sampling_info({"v_pred": torch.zeros(1), "ztsnr": torch.zeros(1)}, {})
    info_meta = forge_loader.detect_sampling_info({}, {"modelspec.prediction_type": "v", "ss_zero_terminal_snr": "True", "ss_discrete_flow_shift": "3.0"})
    info_false = forge_loader.detect_sampling_info({}, {"ss_v_parameterization": "false", "zero_terminal_snr": "0", "prediction_type": "none"})
    info_flow = forge_loader.detect_sampling_info({}, {"prediction_type": "flow"}, unet_model=types.SimpleNamespace(model_type=ModelType.FLOW))

    checks["detect_sampling_info detects v-pred, ztsnr, Flow, shift and ignores false/0/none strings"] = (
        info_tensor["prediction"] == "v" and info_tensor["ztsnr"] is True and info_tensor["advanced_needed"] is True
        and info_meta["prediction"] == "v" and info_meta["ztsnr"] is True and info_meta["shift"] == 3.0
        and info_false["prediction"] == "eps" and info_false["ztsnr"] is False and info_false["advanced_needed"] is False
        and info_flow["prediction"] == "flow" and info_flow["advanced_needed"] is True
    )

    # Verify load_model_for_a1111 passes v_prediction=True when parameterization=='v' (not sizes bug),
    # sets model_sampling, sampling_info, ztsnr, and wires patched_decode_first_stage
    import comfy.supported_models

    class FakeBaseModel:
        def __init__(self):
            self.model_type = ModelType.EPS
            self.model_sampling = None
            self.model_config = comfy.supported_models.SDXL({})
            self.latent_format = self.model_config.latent_format
            self.diffusion_model = types.SimpleNamespace(in_channels=4)
            self.adm_channels = 2816

        def requires_grad_(self, flag):
            return self

        def state_dict(self):
            return {}

    fake_base = FakeBaseModel()
    fake_unet = types.SimpleNamespace(
        model=fake_base,
        load_device=torch.device("cpu"),
        model_dtype=lambda: torch.float16,
        is_dynamic=lambda: False,
        get_model_object=lambda name: None,
        cached_patcher_init=None,
    )
    fake_clip = types.SimpleNamespace(
        cond_stage_model=types.SimpleNamespace(clip_l=None, clip_g=None, requires_grad_=lambda flag: None),
        patcher=types.SimpleNamespace(load_device=torch.device("cpu")),
    )
    fake_vae = DummyVae(torch.float16)
    fake_vae.decode = lambda x: torch.tensor([float("nan")]) if fake_vae.vae_dtype == torch.float16 else torch.full((1, 2, 2, 3), 0.75)

    sdxl_sd = {
        "model.diffusion_model.label_emb.0.0.weight": torch.zeros((1, 2816)),
        "v_pred": torch.tensor(1.0),
        "ztsnr": torch.tensor(1.0),
    }
    ckpt_info = types.SimpleNamespace(
        filename="/fake/sdxl_vpred.safetensors",
        model_name="sdxl_vpred",
        shorthash="abc123",
        calculate_shorthash=lambda: "abc123",
    )
    timer = types.SimpleNamespace(record=lambda *a, **kw: None)
    seen_extend = []
    seen_sampling_calls = []

    def fake_model_sampling(cfg, mtype):
        seen_sampling_calls.append(mtype)
        return types.SimpleNamespace(model_type=mtype)

    with opt_overrides(sd_text_encoder="Automatic", auto_vae_precision=True, auto_vae_precision_bfloat16=False):
        with mock.patch.object(role_loader, "native_diffusion_model", return_value=None), \
                mock.patch.object(forge_loader, "find_parameterization", return_value=None), \
                mock.patch.object(forge_loader, "load_checkpoint", return_value=(fake_unet, fake_clip, fake_vae, None)), \
                mock.patch.object(forge_loader.UnetPatcher, "from_model_patcher", return_value=fake_unet), \
                mock.patch.object(forge_loader, "maybe_override_text_encoder", side_effect=lambda fo, *a, **kw: fo), \
                mock.patch.object(forge_loader, "wrap_clip", side_effect=lambda *a, **kw: torch.nn.Linear(2, 2)), \
                mock.patch.object(forge_loader, "extend_sdxl", side_effect=lambda m, p: seen_extend.append(p)), \
                mock.patch.object(forge_loader, "weights_info", return_value={}), \
                mock.patch.object(forge_loader, "model_sampling", side_effect=fake_model_sampling), \
                mock.patch.object(forge_loader, "apply_attention_override", lambda *a, **kw: None), \
                mock.patch.object(forge_loader.torch_compile, "wanted", return_value=False), \
                mock.patch.object(forge_loader.torch_compile, "mark", lambda *a, **kw: None), \
                mock.patch.object(sd_vae, "apply_vae_reflective_padding", lambda v: None):
            loaded_sdxl = forge_loader.load_model_for_a1111(timer, checkpoint_info=ckpt_info, state_dict=sdxl_sd, metadata={})
            decoded_sdxl = loaded_sdxl.decode_first_stage(torch.zeros((1, 4, 2, 2)))

    checks["SDXL v-pred fixes not sizes guard, sets ModelType.V_PREDICTION, cached_patcher_init v_prediction=True, sampling_info, patched_decode_first_stage"] = (
        seen_sampling_calls == [ModelType.V_PREDICTION]
        and seen_extend == ["v"]
        and fake_unet.cached_patcher_init[1][2] is True
        and loaded_sdxl.sampling_info["prediction"] == "v"
        and loaded_sdxl.sampling_info["ztsnr"] is True
        and loaded_sdxl.ztsnr is True
        and torch.equal(decoded_sdxl, torch.full((1, 3, 2, 2), 0.5))
    )

    # ------------------------------------------------------------------
    # 9. processing.py: ddim_discretize/sd_unet removal & media_save_preview_png=False
    # ------------------------------------------------------------------
    checks["processing removes ddim_discretize and sd_unet"] = (
        not hasattr(processing.StableDiffusionProcessing, "ddim_discretize")
        and not hasattr(processing, "sd_unet")
    )

    with tempfile.TemporaryDirectory() as outdir:
        p = processing.StableDiffusionProcessingTxt2Img(
            outpath_samples=outdir,
            outpath_grids=outdir,
            prompt="test video",
            steps=1,
            width=64,
            height=64,
            seed=42,
            subseed=42,
            batch_size=1,
            n_iter=1,
            do_not_save_samples=False,
            do_not_save_grid=True,
        )
        p.native_frames = [np.zeros((1, 8, 8, 3), dtype=np.uint8)]
        p.native_audio = []
        p.is_api = False

        saved_images = []
        media_calls = []

        def fake_save_image(image, *args, **kwargs):
            saved_images.append(image)
            image.already_saved_as = os.path.join(outdir, "00001-42-test.png")

        def fake_media(p_arg, idx, infotext, saved=None):
            media_calls.append((idx, saved))
            return []

        base_fo = types.SimpleNamespace(
            unet=types.SimpleNamespace(load_device=torch.device("cpu")),
            clip=None,
            vae=None,
        )
        base_fo.shallow_copy = lambda: base_fo
        dummy_model = types.SimpleNamespace(
            is_sdxl=False, is_sd1=True, is_sd2=False, is_sd3=False, is_flux=False,
            is_sdxl_inpaint=False,
            sd_model_hash="0000000000",
            sd_model_checkpoint="/fake.safetensors",
            sd_checkpoint_info=types.SimpleNamespace(title="fake", model_name="fake", shorthash="0000", name_for_extra="fake"),
            forge_objects=base_fo,
            forge_objects_original=base_fo,
            forge_objects_after_applying_lora=base_fo,
            cond_stage_model=torch.nn.Linear(2, 2),
            first_stage_model=torch.nn.Linear(2, 2),
            lowvram=False,
            tiling_enabled=False,
            applied_loras=[],
        )

        class FakeProc(type(p)):
            pass

        with opt_overrides(media_save_preview_png=False, samples_save=True, grid_save=False, enable_pnginfo=False, live_previews_enable=False, sd_vae_approx_tiling=False), \
                mock.patch.object(p, "init", lambda *a, **kw: None), \
                mock.patch.object(p, "setup_conds", lambda *a, **kw: None), \
                mock.patch.object(p, "sample", lambda *a, **kw: torch.zeros((1, 4, 8, 8))), \
                mock.patch.object(p, "close", lambda *a, **kw: None), \
                mock.patch.object(processing, "decode_first_stage", lambda m, s: torch.zeros((1, 3, 64, 64))), \
                mock.patch.object(processing, "get_fixed_seed", lambda s: 42), \
                mock.patch.object(processing, "create_infotext", lambda *a, **kw: "test infotext"), \
                mock.patch.object(sd_models.model_data, "sd_model", dummy_model), \
                mock.patch.object(sd_models, "reload_model_weights_if_changed", lambda *a, **kw: None), \
                mock.patch.object(processing.devices, "torch_gc", lambda: None), \
                mock.patch.object(processing.lowvram, "send_everything_to_cpu", lambda: None), \
                mock.patch.object(processing.images, "save_image", side_effect=fake_save_image), \
                mock.patch.object(processing.vae_nan, "sync_upcast_attn", lambda: False), \
                mock.patch.object(processing.sampling_link, "generation", lambda *a, **kw: contextlib.nullcontext()), \
                mock.patch.object(processing.media, "next_sample_stem", return_value=os.path.join(outdir, "00001-42-test.with.dots"), create=True) as mock_stem, \
                mock.patch.object(processing.native_pipeline, "media", side_effect=fake_media):
            p.sd_model = dummy_model
            processing.process_images_inner(p)

        checks["media_save_preview_png=False skips preview PNG, calls media.next_sample_stem, appends .png for dotted stems"] = (
            saved_images == []
            and mock_stem.call_count == 1
            and media_calls == [(0, os.path.join(outdir, "00001-42-test.with.dots.png"))]
        )

        saved_images.clear()
        media_calls.clear()
        with opt_overrides(media_save_preview_png=True, samples_save=True, grid_save=False, enable_pnginfo=False, live_previews_enable=False, sd_vae_approx_tiling=False), \
                mock.patch.object(p, "init", lambda *a, **kw: None), \
                mock.patch.object(p, "setup_conds", lambda *a, **kw: None), \
                mock.patch.object(p, "sample", lambda *a, **kw: torch.zeros((1, 4, 8, 8))), \
                mock.patch.object(p, "close", lambda *a, **kw: None), \
                mock.patch.object(processing, "decode_first_stage", lambda m, s: torch.zeros((1, 3, 64, 64))), \
                mock.patch.object(processing, "get_fixed_seed", lambda s: 42), \
                mock.patch.object(processing, "create_infotext", lambda *a, **kw: "test infotext"), \
                mock.patch.object(sd_models.model_data, "sd_model", dummy_model), \
                mock.patch.object(sd_models, "reload_model_weights_if_changed", lambda *a, **kw: None), \
                mock.patch.object(processing.devices, "torch_gc", lambda: None), \
                mock.patch.object(processing.lowvram, "send_everything_to_cpu", lambda: None), \
                mock.patch.object(processing.images, "save_image", side_effect=fake_save_image), \
                mock.patch.object(processing.vae_nan, "sync_upcast_attn", lambda: False), \
                mock.patch.object(processing.sampling_link, "generation", lambda *a, **kw: contextlib.nullcontext()), \
                mock.patch.object(processing.media, "next_sample_stem", return_value="unused", create=True) as mock_stem_2, \
                mock.patch.object(processing.native_pipeline, "media", side_effect=fake_media):
            p.sd_model = dummy_model
            processing.process_images_inner(p)

        checks["media_save_preview_png=True saves preview PNG and does not call media.next_sample_stem"] = (
            len(saved_images) == 1
            and mock_stem_2.call_count == 0
            and media_calls == [(0, os.path.join(outdir, "00001-42-test.png"))]
        )

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--loglevel", "warning"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_backend_settings_and_nan():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
