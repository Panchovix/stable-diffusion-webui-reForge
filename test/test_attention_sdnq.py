import contextlib
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sdpa_reference(q, k, v, mask=None, scale=None, enable_gqa=False):
    import torch

    kwargs = {"attn_mask": mask, "dropout_p": 0.0, "is_causal": False}
    if scale is not None:
        kwargs["scale"] = scale
    if enable_gqa:
        kwargs["enable_gqa"] = True
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, **kwargs)


def _fake_sdnq_kernel(recorded):
    def kernel(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=None,
        enable_gqa=False,
        smooth_k=True,
        use_hadamard=False,
        matmul_dtype="int8",
        **extra,
    ):
        assert not is_causal
        recorded.append({
            "q_shape": tuple(query.shape),
            "k_shape": tuple(key.shape),
            "v_shape": tuple(value.shape),
            "dtype": query.dtype,
            "mask_shape": None if attn_mask is None else tuple(attn_mask.shape),
            "mask_dtype": None if attn_mask is None else attn_mask.dtype,
            "scale": scale,
            "enable_gqa": enable_gqa,
            "smooth_k": smooth_k,
            "use_hadamard": use_hadamard,
            "matmul_dtype": matmul_dtype,
            "extra": extra,
        })
        return _sdpa_reference(query, key, value, mask=attn_mask, scale=scale, enable_gqa=enable_gqa)

    return kernel


def run_checks(pre_bootstrap_ok):
    import torch
    from modules import shared
    from modules_forge import attention_kernel, attention_sdnq

    checks = {}
    gen = torch.Generator().manual_seed(2026)

    # 1. Zero eager import and zero GPU probing on import, available(), function(), and resolve()
    def _forbid_gpu(*args, **kwargs):
        raise AssertionError("GPU query is forbidden on CPU")

    expected_avail = (importlib.util.find_spec("sdnq") is not None) and (importlib.util.find_spec("triton") is not None)
    expected_fn = attention_sdnq.attention_sdnq_reforge if expected_avail else None
    no_sdnq_before = "sdnq" not in sys.modules
    with mock.patch.object(torch.cuda, "is_available", side_effect=_forbid_gpu), \
         mock.patch.object(torch.cuda, "get_device_capability", side_effect=_forbid_gpu), \
         mock.patch.object(torch.cuda, "get_device_properties", side_effect=_forbid_gpu), \
         mock.patch.object(torch.cuda, "device_count", side_effect=_forbid_gpu):
        avail_ok, avail_reason = attention_sdnq.available()
        fn_cpu = attention_sdnq.function(torch.device("cpu"))
        resolved_cpu = attention_kernel.resolve("sdnq", torch.device("cpu"))
    no_sdnq_after = "sdnq" not in sys.modules
    checks["available()/function()/resolve() do not eagerly import sdnq/triton or probe CUDA"] = (
        pre_bootstrap_ok
        and no_sdnq_before
        and no_sdnq_after
        and avail_ok is expected_avail
        and ((avail_reason is None) if expected_avail else bool(avail_reason))
        and fn_cpu is expected_fn
        and resolved_cpu is expected_fn
    )

    # 2. available() / function() when sdnq or triton is absent (including find_spec edge cases)
    real_find_spec = importlib.util.find_spec

    def _missing_spec(missing):
        def _fake(name, *args, **kwargs):
            if name in missing:
                return None
            return real_find_spec(name, *args, **kwargs)
        return _fake

    with mock.patch.object(importlib.util, "find_spec", side_effect=_missing_spec({"sdnq"})):
        ok_no_sdnq, reason_no_sdnq = attention_sdnq.available()
        fn_no_sdnq = attention_sdnq.function(torch.device("cpu"))
        res_no_sdnq = attention_kernel.resolve("sdnq", torch.device("cpu"))
    with mock.patch.object(importlib.util, "find_spec", side_effect=_missing_spec({"triton"})):
        ok_no_triton, reason_no_triton = attention_sdnq.available()
        fn_no_triton = attention_sdnq.function(torch.device("cpu"))
    with mock.patch.object(importlib.util, "find_spec", side_effect=_missing_spec({"sdnq", "triton"})):
        ok_no_both, reason_no_both = attention_sdnq.available()
        fn_no_both = attention_sdnq.function(torch.device("cpu"))
    with mock.patch.object(importlib.util, "find_spec", side_effect=ValueError("broken __spec__")):
        ok_valerr, reason_valerr = attention_sdnq.available()
    checks["available() and function() report clear missing-package reasons cleanly"] = (
        not ok_no_sdnq and "sdnq" in (reason_no_sdnq or "") and fn_no_sdnq is None and res_no_sdnq is None
        and not ok_no_triton and "triton" in (reason_no_triton or "") and fn_no_triton is None
        and not ok_no_both and "sdnq" in (reason_no_both or "") and "triton" in (reason_no_both or "") and fn_no_both is None
        and not ok_valerr and bool(reason_valerr)
    )

    # 3. Layout reshapes (skip_reshape x skip_output_reshape) and fp16/bf16 dispatch
    layout_ok = []
    for dtype in (torch.float16, torch.bfloat16):
        b, heads, seq_q, seq_kv, dim_head = 2, 4, 16, 24, 64
        q_hnd = torch.randn(b, heads, seq_q, dim_head, generator=gen, dtype=dtype)
        k_hnd = torch.randn(b, heads, seq_kv, dim_head, generator=gen, dtype=dtype)
        v_hnd = torch.randn(b, heads, seq_kv, dim_head, generator=gen, dtype=dtype)
        q_3d = q_hnd.transpose(1, 2).reshape(b, seq_q, heads * dim_head)
        k_3d = k_hnd.transpose(1, 2).reshape(b, seq_kv, heads * dim_head)
        v_3d = v_hnd.transpose(1, 2).reshape(b, seq_kv, heads * dim_head)
        ref_hnd = _sdpa_reference(q_hnd, k_hnd, v_hnd)
        ref_3d = ref_hnd.transpose(1, 2).reshape(b, seq_q, heads * dim_head)

        for skip_in in (False, True):
            for skip_out in (False, True):
                recorded = []
                q_in, k_in, v_in = (q_hnd, k_hnd, v_hnd) if skip_in else (q_3d, k_3d, v_3d)
                with mock.patch.object(attention_sdnq, "_is_cuda", return_value=True), \
                     mock.patch.object(attention_sdnq, "_sdnq_kernel", return_value=_fake_sdnq_kernel(recorded)):
                    out = attention_sdnq.attention_sdnq_reforge(
                        q_in, k_in, v_in, heads, skip_reshape=skip_in, skip_output_reshape=skip_out
                    )
                expected = ref_hnd if skip_out else ref_3d
                layout_ok.append(
                    len(recorded) == 1
                    and recorded[0]["q_shape"] == (b, heads, seq_q, dim_head)
                    and recorded[0]["k_shape"] == (b, heads, seq_kv, dim_head)
                    and recorded[0]["v_shape"] == (b, heads, seq_kv, dim_head)
                    and out.shape == expected.shape
                    and torch.equal(out, expected)
                )
    checks["skip_reshape x skip_output_reshape in fp16/bf16 passes HND layout and matches reference"] = all(layout_ok)

    # 4. Option dispatch: sdnq_attn_dtype, sdnq_attn_smooth_k, sdnq_attn_hadamard, scale, and GQA
    opt_ok = []
    with mock.patch.object(shared, "opts", None):
        opt_ok.append(attention_sdnq._attn_options() == ("int8", True, False))
    q_opt = torch.randn(1, 4, 12, 64, generator=gen, dtype=torch.bfloat16)
    k_opt = torch.randn(1, 4, 12, 64, generator=gen, dtype=torch.bfloat16)
    v_opt = torch.randn(1, 4, 12, 64, generator=gen, dtype=torch.bfloat16)
    for attn_dtype, smooth_k, hadamard in (
        ("int8", True, False),
        ("float8_e4m3fn", False, True),
        ("float16", True, True),
    ):
        recorded = []
        with mock.patch.dict(shared.opts.data, {
            "sdnq_attn_dtype": attn_dtype,
            "sdnq_attn_smooth_k": smooth_k,
            "sdnq_attn_hadamard": hadamard,
        }), mock.patch.object(attention_sdnq, "_is_cuda", return_value=True), \
                mock.patch.object(attention_sdnq, "_sdnq_kernel", return_value=_fake_sdnq_kernel(recorded)):
            out = attention_sdnq.attention_sdnq_reforge(
                q_opt, k_opt, v_opt, 4, skip_reshape=True, skip_output_reshape=True, scale=0.125
            )
        ref = _sdpa_reference(q_opt, k_opt, v_opt, scale=0.125)
        opt_ok.append(
            len(recorded) == 1
            and recorded[0]["matmul_dtype"] == attn_dtype
            and recorded[0]["smooth_k"] is smooth_k
            and recorded[0]["use_hadamard"] is hadamard
            and recorded[0]["scale"] == 0.125
            and torch.equal(out, ref)
        )

    # GQA in both skip_reshape=False and skip_reshape=True
    q_gqa_hnd = torch.randn(2, 4, 10, 64, generator=gen, dtype=torch.float16)
    k_gqa_hnd = torch.randn(2, 2, 14, 64, generator=gen, dtype=torch.float16)
    v_gqa_hnd = torch.randn(2, 2, 14, 64, generator=gen, dtype=torch.float16)
    q_gqa_3d = q_gqa_hnd.transpose(1, 2).reshape(2, 10, 4 * 64)
    k_gqa_3d = k_gqa_hnd.transpose(1, 2).reshape(2, 14, 2 * 64)
    v_gqa_3d = v_gqa_hnd.transpose(1, 2).reshape(2, 14, 2 * 64)
    ref_gqa = _sdpa_reference(q_gqa_hnd, k_gqa_hnd, v_gqa_hnd, enable_gqa=True)
    for skip_in in (False, True):
        recorded = []
        args_in = (q_gqa_hnd, k_gqa_hnd, v_gqa_hnd) if skip_in else (q_gqa_3d, k_gqa_3d, v_gqa_3d)
        with mock.patch.object(attention_sdnq, "_is_cuda", return_value=True), \
             mock.patch.object(attention_sdnq, "_sdnq_kernel", return_value=_fake_sdnq_kernel(recorded)):
            out_gqa = attention_sdnq.attention_sdnq_reforge(
                *args_in, 4, skip_reshape=skip_in, skip_output_reshape=True, enable_gqa=True
            )
        opt_ok.append(
            len(recorded) == 1
            and recorded[0]["k_shape"] == (2, 2, 14, 64)
            and recorded[0]["enable_gqa"] is True
            and torch.equal(out_gqa, ref_gqa)
        )
    checks["sdnq_attn_* options, scale, and GQA dispatch accurately to sdnq_triton_atten"] = all(opt_ok)

    # 5. Mask normalization (2D, 3D -> (B, 1, Q, K), 4D) and unsupported mask fallback
    q_m = torch.randn(2, 4, 8, 64, generator=gen, dtype=torch.float16)
    k_m = torch.randn(2, 4, 12, 64, generator=gen, dtype=torch.float16)
    v_m = torch.randn(2, 4, 12, 64, generator=gen, dtype=torch.float16)
    mask_2d = torch.ones(8, 12, dtype=torch.bool)
    mask_2d[:, -2:] = False
    mask_3d = torch.zeros(2, 8, 12, dtype=torch.float16)
    mask_3d[1, :, -3:] = -1e4
    mask_4d = torch.ones(2, 1, 1, 12, dtype=torch.bool)
    mask_4d[0, :, :, -1:] = False

    mask_ok = []
    for m_in, expected_shape in ((mask_2d, (1, 1, 8, 12)), (mask_3d, (2, 1, 8, 12)), (mask_4d, (2, 1, 1, 12))):
        recorded = []
        with mock.patch.object(attention_sdnq, "_is_cuda", return_value=True), \
             mock.patch.object(attention_sdnq, "_sdnq_kernel", return_value=_fake_sdnq_kernel(recorded)):
            out_m = attention_sdnq.attention_sdnq_reforge(
                q_m, k_m, v_m, 4, mask=m_in, skip_reshape=True, skip_output_reshape=True
            )
        ref_m = _sdpa_reference(q_m, k_m, v_m, mask=m_in.reshape(expected_shape))
        mask_ok.append(len(recorded) == 1 and recorded[0]["mask_shape"] == expected_shape and torch.equal(out_m, ref_m))

    bad_masks = [
        torch.ones(12, dtype=torch.bool),           # 1D
        torch.ones(2, 1, 1, 8, 12, dtype=torch.bool),  # 5D
        torch.ones(2, 3, 8, 12, dtype=torch.bool),  # mismatched heads (3 vs 4)
        torch.ones(2, 1, 8, 10, dtype=torch.bool),  # mismatched k_len (10 vs 12)
        torch.ones(2, 1, 8, 12, dtype=torch.int64), # unsupported dtype
        object(),                                   # non-tensor
    ]
    bad_mask_ok = []
    for bad in bad_masks:
        fb_calls = []

        def _fake_fb(q_f, k_f, v_f, heads_f, **kw):
            fb_calls.append(kw.get("mask"))
            return q_f

        with mock.patch.object(attention_sdnq, "_is_cuda", return_value=True), \
             mock.patch.object(attention_sdnq, "_sdnq_kernel", side_effect=AssertionError("kernel must not be called on unsupported mask")), \
             mock.patch.object(attention_sdnq, "_fallback_pytorch", side_effect=_fake_fb):
            attention_sdnq.attention_sdnq_reforge(q_m, k_m, v_m, 4, mask=bad, skip_reshape=True, skip_output_reshape=True)
        bad_mask_ok.append(len(fb_calls) == 1 and fb_calls[0] is bad)
    checks["2D/3D/4D masks normalize to (B, H, Q, K) and unsupported masks fall back cleanly"] = all(mask_ok) and all(bad_mask_ok)

    # 6. Automatic fallback on CPU tensors, fp32, low_precision_attention=False, unsupported head_dim, requires_grad, missing sdnq, runtime errors
    import comfy.ldm.modules.attention as comfy_attention

    # 6a. Real CPU tensors (no _is_cuda mock!) -> falls back to attention_pytorch without importing sdnq
    q_cpu = torch.randn(1, 8, 2 * 64, generator=gen, dtype=torch.float16)
    k_cpu = torch.randn(1, 8, 2 * 64, generator=gen, dtype=torch.float16)
    v_cpu = torch.randn(1, 8, 2 * 64, generator=gen, dtype=torch.float16)
    with mock.patch.object(attention_sdnq, "_sdnq_kernel", side_effect=AssertionError("CPU tensor must not invoke sdnq kernel")):
        out_cpu = attention_sdnq.attention_sdnq_reforge(q_cpu, k_cpu, v_cpu, 2)
    ref_cpu = comfy_attention.attention_pytorch(q_cpu, k_cpu, v_cpu, 2)
    cpu_fb_ok = torch.equal(out_cpu, ref_cpu) and ("sdnq" not in sys.modules)

    # 6b. fp32, low_precision_attention=False, requires_grad=True
    q_f32 = torch.randn(1, 2, 8, 64, generator=gen, dtype=torch.float32)
    k_f32 = torch.randn(1, 2, 8, 64, generator=gen, dtype=torch.float32)
    v_f32 = torch.randn(1, 2, 8, 64, generator=gen, dtype=torch.float32)
    q_grad = torch.randn(1, 2, 8, 64, generator=gen, dtype=torch.float16, requires_grad=True)
    with mock.patch.object(attention_sdnq, "_is_cuda", return_value=True), \
         mock.patch.object(attention_sdnq, "_sdnq_kernel", side_effect=AssertionError("must fall back")):
        out_f32 = attention_sdnq.attention_sdnq_reforge(q_f32, k_f32, v_f32, 2, skip_reshape=True, skip_output_reshape=True)
        out_lpa = attention_sdnq.attention_sdnq_reforge(q_cpu, k_cpu, v_cpu, 2, low_precision_attention=False)
        out_grad = attention_sdnq.attention_sdnq_reforge(q_grad, q_grad.detach(), q_grad.detach(), 2, skip_reshape=True, skip_output_reshape=True)
    misc_fb_ok = (
        torch.equal(out_f32, comfy_attention.attention_pytorch(q_f32, k_f32, v_f32, 2, skip_reshape=True, skip_output_reshape=True))
        and torch.equal(out_lpa, ref_cpu)
        and out_grad.requires_grad
    )

    # 6c. Unsupported head_dim: 16 (under int8) and 512 fall back; 16 under float16 runs; 8 under float16 falls back
    q_d16 = torch.randn(1, 2, 8, 16, generator=gen, dtype=torch.float16)
    q_d8 = torch.randn(1, 2, 8, 8, generator=gen, dtype=torch.float16)
    q_d512 = torch.randn(1, 2, 8, 512, generator=gen, dtype=torch.float16)
    with mock.patch.dict(shared.opts.data, {"sdnq_attn_dtype": "int8"}), \
         mock.patch.object(attention_sdnq, "_is_cuda", return_value=True), \
         mock.patch.object(attention_sdnq, "_sdnq_kernel", side_effect=AssertionError("unsupported head_dim must fall back")):
        out_d16_int8 = attention_sdnq.attention_sdnq_reforge(q_d16, q_d16, q_d16, 2, skip_reshape=True, skip_output_reshape=True)
        out_d512 = attention_sdnq.attention_sdnq_reforge(q_d512, q_d512, q_d512, 2, skip_reshape=True, skip_output_reshape=True)
    rec_d16_fp16 = []
    with mock.patch.dict(shared.opts.data, {"sdnq_attn_dtype": "float16"}), \
         mock.patch.object(attention_sdnq, "_is_cuda", return_value=True), \
         mock.patch.object(attention_sdnq, "_sdnq_kernel", return_value=_fake_sdnq_kernel(rec_d16_fp16)):
        out_d16_fp16 = attention_sdnq.attention_sdnq_reforge(q_d16, q_d16, q_d16, 2, skip_reshape=True, skip_output_reshape=True)
    with mock.patch.dict(shared.opts.data, {"sdnq_attn_dtype": "float16"}), \
         mock.patch.object(attention_sdnq, "_is_cuda", return_value=True), \
         mock.patch.object(attention_sdnq, "_sdnq_kernel", side_effect=AssertionError("dim 8 must fall back")):
        out_d8_fp16 = attention_sdnq.attention_sdnq_reforge(q_d8, q_d8, q_d8, 2, skip_reshape=True, skip_output_reshape=True)
    head_dim_ok = (
        torch.equal(out_d16_int8, comfy_attention.attention_pytorch(q_d16, q_d16, q_d16, 2, skip_reshape=True, skip_output_reshape=True))
        and torch.equal(out_d512, comfy_attention.attention_pytorch(q_d512, q_d512, q_d512, 2, skip_reshape=True, skip_output_reshape=True))
        and len(rec_d16_fp16) == 1
        and torch.equal(out_d16_fp16, _sdpa_reference(q_d16, q_d16, q_d16))
        and torch.equal(out_d8_fp16, comfy_attention.attention_pytorch(q_d8, q_d8, q_d8, 2, skip_reshape=True, skip_output_reshape=True))
    )

    # 6d. Runtime error & ImportError fallback + per-dtype once logging + OutOfMemoryError propagation
    attention_sdnq._logged_error_keys.clear()
    with mock.patch.dict(shared.opts.data, {"sdnq_attn_dtype": "int8"}), \
         mock.patch.object(attention_sdnq, "_is_cuda", return_value=True), \
         mock.patch.object(attention_sdnq, "_sdnq_kernel", side_effect=ImportError("No module named 'sdnq'")), \
         mock.patch.object(attention_sdnq.logging, "error") as err_log:
        out_imp = attention_sdnq.attention_sdnq_reforge(q_cpu, k_cpu, v_cpu, 2)
        out_imp2 = attention_sdnq.attention_sdnq_reforge(q_cpu, k_cpu, v_cpu, 2)
    with mock.patch.dict(shared.opts.data, {"sdnq_attn_dtype": "float8_e4m3fn"}), \
         mock.patch.object(attention_sdnq, "_is_cuda", return_value=True), \
         mock.patch.object(attention_sdnq, "_sdnq_kernel", side_effect=ImportError("No module named 'sdnq'")), \
         mock.patch.object(attention_sdnq.logging, "error") as err_log_fp8:
        attention_sdnq.attention_sdnq_reforge(q_cpu, k_cpu, v_cpu, 2)
    oom_propagated = False
    with mock.patch.object(attention_sdnq, "_is_cuda", return_value=True), \
         mock.patch.object(attention_sdnq, "_sdnq_kernel", side_effect=torch.OutOfMemoryError("synthetic OOM")):
        try:
            attention_sdnq.attention_sdnq_reforge(q_cpu, k_cpu, v_cpu, 2)
        except torch.OutOfMemoryError:
            oom_propagated = True
    runtime_fb_ok = (
        torch.equal(out_imp, ref_cpu)
        and torch.equal(out_imp2, ref_cpu)
        and err_log.call_count == 1
        and err_log_fp8.call_count == 1
        and oom_propagated
    )
    checks["automatic fallback covers CPU tensors, fp32, low_precision_attention=False, requires_grad, head_dim bounds, missing sdnq, and OOM propagation"] = (
        cpu_fb_ok and misc_fb_ok and head_dim_ok and runtime_fb_ok
    )

    # 7. attention_kernel.py resolution, override, unavailable notice, infotext, and status
    from modules_forge import forge_loader

    class _FakeModelConfig:
        pass

    class _FakeUnet:
        def __init__(self, device):
            self.load_device = device
            self.model = types.SimpleNamespace(
                model_config=_FakeModelConfig(),
                diffusion_model=torch.nn.Identity(),
            )
            self.model_options = {"transformer_options": {}}
            self.attention_kernel = None
            self.override_fn = None

        def set_model_optimized_attention(self, fn):
            self.override_fn = fn
            self.model_options["transformer_options"]["optimized_attention_override"] = lambda _orig, *a, **kw: fn(*a, **kw)

    global_name = attention_kernel.global_name()
    unet_ok = _FakeUnet(torch.device("cpu"))
    with mock.patch.dict(shared.opts.data, {"attention_kernel": "sdnq"}), \
         mock.patch.object(attention_sdnq, "available", return_value=(True, None)), \
         mock.patch.multiple(forge_loader.args, use_sage_attention=False, use_sage_attention3=False, use_ck_attention=False):
        forge_loader.apply_attention_override(unet_ok)
    override_fn = unet_ok.model_options["transformer_options"].get("optimized_attention_override")
    override_out = override_fn(None, q_cpu, k_cpu, v_cpu, 2) if override_fn is not None else None
    fake_model = types.SimpleNamespace(attention_kernel=unet_ok.attention_kernel)
    info_text = attention_kernel.infotext(fake_model)
    active_name, _active_desc = attention_kernel.active_info(fake_model)

    def _only_present(present_set):
        def _fake(name, *a, **kw):
            if name in ("sdnq", "triton"):
                return object() if name in present_set else None
            return real_find_spec(name, *a, **kw)
        return _fake

    unet_missing = _FakeUnet(torch.device("cpu"))
    notice_buf = io.StringIO()
    attention_kernel.unavailable_notice.cache_clear()
    with mock.patch.dict(shared.opts.data, {"attention_kernel": "sdnq"}), \
         mock.patch.object(importlib.util, "find_spec", side_effect=_only_present({"triton"})), \
         mock.patch.multiple(forge_loader.args, use_sage_attention=False, use_sage_attention3=False, use_ck_attention=False), \
         contextlib.redirect_stdout(notice_buf):
        forge_loader.apply_attention_override(unet_missing)
    notice_text = notice_buf.getvalue()

    notice_triton_buf = io.StringIO()
    attention_kernel.unavailable_notice.cache_clear()
    with mock.patch.object(importlib.util, "find_spec", side_effect=_only_present({"sdnq"})), \
         contextlib.redirect_stdout(notice_triton_buf):
        attention_kernel.unavailable_notice("sdnq")
    notice_triton_text = notice_triton_buf.getvalue()
    attention_kernel.unavailable_notice.cache_clear()

    checks["attention_kernel integrates sdnq: CHOICES, resolve, apply_attention_override, infotext, and unavailable notice"] = (
        "sdnq" in attention_kernel.CHOICES
        and unet_ok.attention_kernel == "sdnq"
        and unet_ok.override_fn is attention_sdnq.attention_sdnq_reforge
        and override_out is not None
        and torch.equal(override_out, ref_cpu)
        and info_text == "sdnq"
        and active_name == "sdnq"
        and unet_missing.attention_kernel == global_name
        and unet_missing.override_fn is None
        and "Attention kernel sdnq is not available" in notice_text
        and "sdnq package is not installed" in notice_text
        and "triton package is not installed" in notice_triton_text
    )

    # 8. _safe_import_sdnq delegates to sdnq_quant.import_sdnq when present, and real lazy import loads sdnq_triton_atten on CPU cleanly
    delegated = []
    fake_sq = types.ModuleType("modules_forge.sdnq_quant")
    fake_sq.import_sdnq = lambda device="cpu", allow_compile=False: delegated.append((device, allow_compile)) or "delegated"
    with mock.patch.dict(sys.modules, {"modules_forge.sdnq_quant": fake_sq}):
        import modules_forge as _mf
        orig_sq = getattr(_mf, "sdnq_quant", None)
        _mf.sdnq_quant = fake_sq
        try:
            del_res = attention_sdnq._safe_import_sdnq(device="cpu", allow_compile=False)
        finally:
            if orig_sq is None:
                delattr(_mf, "sdnq_quant")
            else:
                _mf.sdnq_quant = orig_sq

    has_sdnq = importlib.util.find_spec("sdnq") is not None
    has_triton = importlib.util.find_spec("triton") is not None
    dynamo_cfg = torch._dynamo.config
    dynamo_before = {
        k: getattr(dynamo_cfg, k)
        for k in attention_sdnq._DYNAMO_CONFIG_KEYS
        if hasattr(dynamo_cfg, k)
    }
    attention_sdnq._cached_kernel = None
    if has_sdnq and has_triton:
        with mock.patch.object(torch.cuda, "is_available", side_effect=_forbid_gpu), \
             mock.patch.object(torch.cuda, "get_device_capability", side_effect=_forbid_gpu), \
             mock.patch.object(torch.cuda, "get_device_properties", side_effect=_forbid_gpu):
            real_kernel = attention_sdnq._sdnq_kernel(torch.device("cpu"))
        real_kernel_ok = (
            callable(real_kernel)
            and getattr(real_kernel, "__name__", "") == "sdnq_triton_atten"
            and os.environ.get("SDNQ_REGISTER_TRANSFORMERS") == "0"
            and os.environ.get("SDNQ_REGISTER_DIFFUSERS") == "0"
        )
    else:
        missing_raised = False
        with mock.patch.object(torch.cuda, "is_available", side_effect=_forbid_gpu), \
             mock.patch.object(torch.cuda, "get_device_capability", side_effect=_forbid_gpu), \
             mock.patch.object(torch.cuda, "get_device_properties", side_effect=_forbid_gpu):
            try:
                attention_sdnq._sdnq_kernel(torch.device("cpu"))
            except ModuleNotFoundError:
                missing_raised = True
        missing_pkgs = [p for p, ok in (("sdnq", has_sdnq), ("triton", has_triton)) if not ok]
        print(f"SKIP real sdnq_triton_atten import check (optional package(s) not installed: {', '.join(missing_pkgs)})")
        real_kernel_ok = missing_raised
    dynamo_after = {
        k: getattr(dynamo_cfg, k)
        for k in attention_sdnq._DYNAMO_CONFIG_KEYS
        if hasattr(dynamo_cfg, k)
    }
    checks["lazy import delegates to sdnq_quant.import_sdnq and loads real sdnq_triton_atten (or raises cleanly when absent) on CPU with zero GPU probes and unchanged dynamo config"] = (
        del_res == "delegated"
        and delegated == [("cpu", False)]
        and real_kernel_ok
        and dynamo_before == dynamo_after
    )

    return checks


def main():
    sys.path.insert(0, ROOT)
    # Pre-bootstrap check: importing attention_sdnq and calling available()/function() imports neither sdnq nor triton
    from modules_forge import attention_sdnq as _pre_attn
    expected_avail = (importlib.util.find_spec("sdnq") is not None) and (importlib.util.find_spec("triton") is not None)
    expected_fn = _pre_attn.attention_sdnq_reforge if expected_avail else None
    avail_ok, avail_reason = _pre_attn.available()
    pre_ok = (
        ("sdnq" not in sys.modules)
        and ("triton" not in sys.modules)
        and (avail_ok is expected_avail)
        and ((avail_reason is None) if expected_avail else bool(avail_reason))
        and _pre_attn.function() is expected_fn
        and ("sdnq" not in sys.modules)
        and ("triton" not in sys.modules)
    )
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [
            os.path.join(ROOT, "launch.py"),
            "--always-cpu",
            "--skip-prepare-environment",
            "--data-dir",
            data,
            "--loglevel",
            "warning",
        ]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        import modules.processing  # noqa: F401
        checks = run_checks(pre_ok)
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_attention_sdnq():
    result = subprocess.run(
        [sys.executable, "-I", "-B", __file__],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
