import os
import subprocess
import sys
import tempfile
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sdpa_reference(q, k, v, layout):
    import torch

    if layout == "NHD":
        q_h, k_h, v_h = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        out = torch.nn.functional.scaled_dot_product_attention(q_h, k_h, v_h, is_causal=False)
        return out.transpose(1, 2)
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False)


def _fake_fp8_sage_kernel(seen_v):
    import torch

    def kernel(q, k, v, tensor_layout="NHD", is_causal=False):
        assert not is_causal
        seen_v.append(v.detach().clone())
        seq_dim = 1 if tensor_layout == "NHD" else 2
        v_scale = v.abs().amax(dim=seq_dim, keepdim=True)
        out = _sdpa_reference(q, k, v, tensor_layout)
        # Simulate per_channel_fp8 0.0 / 0.0 -> NaN on any channel that is all zero along seq_kv
        zero_channels = v_scale == 0
        if zero_channels.any():
            out = torch.where(zero_channels, torch.full_like(out, float("nan")), out)
        return out

    return kernel


def run_checks():
    import torch
    from modules_forge import attention_sage

    checks = {}
    gen = torch.Generator().manual_seed(2026)

    # 1. Direct _guard_zero_v checks for NHD and HND in fp16 and bf16
    guard_ok = []
    for dtype in (torch.float16, torch.bfloat16):
        v_nhd = torch.randn(2, 77, 4, 64, generator=gen, dtype=dtype)
        v_nhd[1] = 0
        v_nhd[0, :, 1, 3] = 0
        v_safe, v_zero = attention_sage._guard_zero_v(v_nhd, "NHD")
        expected_mask = torch.zeros(2, 1, 4, 64, dtype=torch.bool)
        expected_mask[1, 0, :, :] = True
        expected_mask[0, 0, 1, 3] = True
        guard_ok.append(
            torch.equal(v_zero, expected_mask)
            and torch.equal(v_safe[0, :, 0, :], v_nhd[0, :, 0, :])
            and bool((v_safe[1] == 1).all().item())
            and bool((v_safe[0, :, 1, 3] == 1).all().item())
        )

        v_hnd = torch.randn(2, 4, 1, 64, generator=gen, dtype=dtype)
        v_hnd[0, 2, :, 5] = 0
        v_safe_h, v_zero_h = attention_sage._guard_zero_v(v_hnd, "HND")
        expected_h = torch.zeros(2, 4, 1, 64, dtype=torch.bool)
        expected_h[0, 2, 0, 5] = True
        guard_ok.append(
            torch.equal(v_zero_h, expected_h)
            and torch.equal(v_safe_h[1], v_hnd[1])
            and bool((v_safe_h[0, 2, :, 5] == 1).all().item())
        )
    checks["_guard_zero_v handles NHD/HND, kv_len=1, fp16/bf16, and single/batch zero channels"] = all(guard_ok)

    # 2. End-to-end NHD (skip_reshape=False) with CFG batch 1 zero V in fp16 & bf16
    nhd_ok = []
    for dtype in (torch.float16, torch.bfloat16):
        for skip_out in (False, True):
            b, seq_q, seq_kv, heads, dim_head = 2, 16, 77, 4, 64
            q = torch.randn(b, seq_q, heads * dim_head, generator=gen, dtype=dtype)
            k = torch.randn(b, seq_kv, heads * dim_head, generator=gen, dtype=dtype)
            v = torch.randn(b, seq_kv, heads * dim_head, generator=gen, dtype=dtype)
            v[1] = 0
            ref_b0 = _sdpa_reference(
                q[:1].view(1, seq_q, heads, dim_head),
                k[:1].view(1, seq_kv, heads, dim_head),
                v[:1].view(1, seq_kv, heads, dim_head),
                "NHD",
            )
            expected_b0 = ref_b0.transpose(1, 2) if skip_out else ref_b0.reshape(1, seq_q, heads * dim_head)
            seen = []
            with mock.patch.object(attention_sage, "_is_cuda", return_value=True), \
                 mock.patch.object(attention_sage, "_sage_kernel", return_value=_fake_fp8_sage_kernel(seen)):
                out = attention_sage.attention_sage_reforge(q, k, v, heads, skip_reshape=False, skip_output_reshape=skip_out)
            nhd_ok.append(
                len(seen) == 1
                and bool((seen[0].abs().amax(dim=1) > 0).all().item())
                and bool(torch.isfinite(out).all().item())
                and bool((out[1] == 0).all().item())
                and torch.equal(out[:1], expected_b0)
            )
    checks["NHD CFG batch-1 zero V returns finite exact zero on batch 1 and preserves batch 0"] = all(nhd_ok)

    # 3. End-to-end HND (skip_reshape=True) with single zero channel and kv_len=1
    hnd_ok = []
    for skip_out in (False, True):
        b, heads, seq_q, seq_kv, dim_head = 2, 4, 12, 1, 64
        q = torch.randn(b, heads, seq_q, dim_head, generator=gen, dtype=torch.float16)
        k = torch.randn(b, heads, seq_kv, dim_head, generator=gen, dtype=torch.float16)
        v = torch.randn(b, heads, seq_kv, dim_head, generator=gen, dtype=torch.float16)
        v[0, 1, :, 3] = 0
        ref = _sdpa_reference(q, k, v, "HND")
        ref[0, 1, :, 3] = 0
        expected = ref if skip_out else ref.transpose(1, 2).reshape(b, seq_q, heads * dim_head)
        seen = []
        with mock.patch.object(attention_sage, "_is_cuda", return_value=True), \
             mock.patch.object(attention_sage, "_sage_kernel", return_value=_fake_fp8_sage_kernel(seen)):
            out = attention_sage.attention_sage_reforge(q, k, v, heads, skip_reshape=True, skip_output_reshape=skip_out)
        hnd_ok.append(
            len(seen) == 1
            and bool((seen[0].abs().amax(dim=2) > 0).all().item())
            and bool(torch.isfinite(out).all().item())
            and torch.equal(out, expected)
        )
    checks["HND kv_len=1 single zero channel returns finite exact zero on that channel"] = all(hnd_ok)

    # 4. NHD with both K=0 and V=0 on CFG batch 1 (SDXL force_zero_embeddings + linear without bias)
    q = torch.randn(2, 16, 4 * 64, generator=gen, dtype=torch.float16)
    k = torch.randn(2, 77, 4 * 64, generator=gen, dtype=torch.float16)
    v = torch.randn(2, 77, 4 * 64, generator=gen, dtype=torch.float16)
    k[1] = 0
    v[1] = 0
    seen_kv = []
    with mock.patch.object(attention_sage, "_is_cuda", return_value=True), \
         mock.patch.object(attention_sage, "_sage_kernel", return_value=_fake_fp8_sage_kernel(seen_kv)):
        out_kv = attention_sage.attention_sage_reforge(q, k, v, 4, skip_reshape=False, skip_output_reshape=False)
    checks["NHD CFG batch-1 K=0 and V=0 is finite and exact zero on batch 1"] = (
        len(seen_kv) == 1
        and bool(torch.isfinite(out_kv).all().item())
        and bool((out_kv[1] == 0).all().item())
        and float(out_kv[0].std().item()) > 0
    )

    # 5. All-nonzero V passes original tensor bit-for-bit and matches reference output
    v_nz = torch.randn(2, 77, 4 * 64, generator=gen, dtype=torch.float16)
    v_nz = torch.where(v_nz == 0, torch.ones_like(v_nz), v_nz)
    seen_nz = []
    with mock.patch.object(attention_sage, "_is_cuda", return_value=True), \
         mock.patch.object(attention_sage, "_sage_kernel", return_value=_fake_fp8_sage_kernel(seen_nz)):
        out_nz = attention_sage.attention_sage_reforge(q, k, v_nz, 4, skip_reshape=False, skip_output_reshape=False)
    ref_nz = _sdpa_reference(q.view(2, 16, 4, 64), k.view(2, 77, 4, 64), v_nz.view(2, 77, 4, 64), "NHD").reshape(2, 16, 4 * 64)
    checks["all-nonzero V leaves kernel input and output bit-identical"] = (
        len(seen_nz) == 1
        and torch.equal(seen_nz[0], v_nz.view(2, 77, 4, 64))
        and torch.equal(out_nz, ref_nz)
    )

    # 6. torch.compiler.is_compiling() routes through torch.ops.reforge.sageattn with guarded V and masked output
    seen_comp = []
    with mock.patch.object(attention_sage, "_is_cuda", return_value=True), \
         mock.patch.object(torch.compiler, "is_compiling", return_value=True), \
         mock.patch.object(attention_sage, "_sage_kernel", return_value=_fake_fp8_sage_kernel(seen_comp)):
        out_comp = attention_sage.attention_sage_reforge(q, k, v, 4, skip_reshape=False, skip_output_reshape=False)
    checks["compile custom op path receives guarded V and masks zero-V output cleanly"] = (
        len(seen_comp) == 1
        and bool((seen_comp[0].abs().amax(dim=1) > 0).all().item())
        and bool(torch.isfinite(out_comp).all().item())
        and bool((out_comp[1] == 0).all().item())
        and torch.equal(out_comp[0], out_kv[0])
    )

    # 7. Exception fallback passes the ORIGINAL unguarded v (not v_safe)
    fallback_seen = []

    def raising_kernel(*args, **kwargs):
        raise RuntimeError("synthetic kernel failure")

    def fake_attention_pytorch(q_fb, k_fb, v_fb, heads, **kwargs):
        fallback_seen.append(v_fb.detach().clone())
        # _sage_fallback transposed NHD -> HND
        return _sdpa_reference(q_fb, k_fb, v_fb, "HND").transpose(1, 2).reshape(q_fb.shape[0], q_fb.shape[2], -1)

    with mock.patch.object(attention_sage, "_is_cuda", return_value=True), \
         mock.patch.object(attention_sage, "_sage_kernel", return_value=raising_kernel), \
         mock.patch.object(attention_sage, "_log_kernel_error"), \
         mock.patch.object(attention_sage.comfy_attention, "attention_pytorch", side_effect=fake_attention_pytorch):
        out_fb = attention_sage.attention_sage_reforge(q, k, v, 4, skip_reshape=False, skip_output_reshape=False)
    expected_v_hnd = v.view(2, 77, 4, 64).transpose(1, 2)
    checks["fallback on kernel error passes original unguarded V and keeps zero output"] = (
        len(fallback_seen) == 1
        and torch.equal(fallback_seen[0], expected_v_hnd)
        and bool((out_fb[1] == 0).all().item())
    )

    # 8. Self-attention (seq_q == seq_kv > 1) skips _guard_zero_v in both NHD and HND
    self_ok = []
    for skip_reshape in (False, True):
        if skip_reshape:
            q_s = torch.randn(2, 4, 32, 64, generator=gen, dtype=torch.bfloat16)
            k_s = torch.randn(2, 4, 32, 64, generator=gen, dtype=torch.bfloat16)
            v_s = torch.randn(2, 4, 32, 64, generator=gen, dtype=torch.bfloat16)
        else:
            q_s = torch.randn(2, 32, 4 * 64, generator=gen, dtype=torch.bfloat16)
            k_s = torch.randn(2, 32, 4 * 64, generator=gen, dtype=torch.bfloat16)
            v_s = torch.randn(2, 32, 4 * 64, generator=gen, dtype=torch.bfloat16)
        seen_self = []
        with mock.patch.object(attention_sage, "_is_cuda", return_value=True), \
             mock.patch.object(attention_sage, "_guard_zero_v", side_effect=AssertionError("unexpected _guard_zero_v on self-attention")), \
             mock.patch.object(attention_sage, "_sage_kernel", return_value=_fake_fp8_sage_kernel(seen_self)):
            out_s = attention_sage.attention_sage_reforge(q_s, k_s, v_s, 4, skip_reshape=skip_reshape, skip_output_reshape=False)
        self_ok.append(len(seen_self) == 1 and out_s.shape == (2, 32, 4 * 64) and bool(torch.isfinite(out_s).all().item()))
    checks["self-attention (seq_q == seq_kv > 1) skips _guard_zero_v overhead in NHD and HND"] = all(self_ok)

    # 9. NHD-strided skip_reshape=True (e.g. Anima/Flux/Wan) routes through tensor_layout="NHD" with zero-copy output and safe zero-V cross-attn
    seen_layouts = []
    out_ptrs = []

    def tracking_kernel(q_in, k_in, v_in, tensor_layout="NHD", is_causal=False):
        seen_layouts.append(tensor_layout)
        out = _fake_fp8_sage_kernel([])(q_in, k_in, v_in, tensor_layout=tensor_layout, is_causal=is_causal).contiguous()
        out_ptrs.append(out.data_ptr())
        return out

    q_nhd_v = torch.randn(2, 16, 4, 64, generator=gen, dtype=torch.bfloat16).transpose(1, 2)
    k_nhd_v = torch.randn(2, 77, 4, 64, generator=gen, dtype=torch.bfloat16).transpose(1, 2)
    v_nhd_v = torch.randn(2, 77, 4, 64, generator=gen, dtype=torch.bfloat16)
    v_nhd_v[1] = 0
    v_nhd_v = v_nhd_v.transpose(1, 2)
    ref_nhd_x = _sdpa_reference(q_nhd_v[:1], k_nhd_v[:1], v_nhd_v[:1], "HND").transpose(1, 2).reshape(1, 16, 4 * 64)
    with mock.patch.object(attention_sage, "_is_cuda", return_value=True), \
         mock.patch.object(attention_sage, "_sage_kernel", return_value=tracking_kernel):
        out_nhd_x = attention_sage.attention_sage_reforge(q_nhd_v, k_nhd_v, v_nhd_v, 4, skip_reshape=True, skip_output_reshape=False)
    checks["NHD-strided skip_reshape=True uses NHD layout with zero-copy reshape and finite cross-attn zero-V guard"] = (
        seen_layouts == ["NHD"]
        and out_nhd_x.data_ptr() == out_ptrs[0]
        and bool(torch.isfinite(out_nhd_x).all().item())
        and bool((out_nhd_x[1] == 0).all().item())
        and torch.equal(out_nhd_x[:1], ref_nhd_x)
    )

    # 10. REFORGE_SAGE_ZERO_V_MODE=safe|eps|off toggle
    seen_eps = []
    with mock.patch.dict(os.environ, {"REFORGE_SAGE_ZERO_V_MODE": "eps"}), \
         mock.patch.object(attention_sage, "_is_cuda", return_value=True), \
         mock.patch.object(attention_sage, "_guard_zero_v", side_effect=AssertionError("eps mode must not call _guard_zero_v")), \
         mock.patch.object(attention_sage, "_sage_kernel", return_value=_fake_fp8_sage_kernel(seen_eps)):
        out_eps = attention_sage.attention_sage_reforge(q, k, v, 4, skip_reshape=False, skip_output_reshape=False)
    seen_off = []
    with mock.patch.dict(os.environ, {"REFORGE_SAGE_ZERO_V_MODE": "off"}), \
         mock.patch.object(attention_sage, "_is_cuda", return_value=True), \
         mock.patch.object(attention_sage, "_guard_zero_v", side_effect=AssertionError("off mode must not call _guard_zero_v")), \
         mock.patch.object(attention_sage, "_guard_zero_v_eps", side_effect=AssertionError("off mode must not call _guard_zero_v_eps")), \
         mock.patch.object(attention_sage, "_sage_kernel", return_value=_fake_fp8_sage_kernel(seen_off)):
        out_off = attention_sage.attention_sage_reforge(q, k, v, 4, skip_reshape=False, skip_output_reshape=False)
    checks["REFORGE_SAGE_ZERO_V_MODE supports safe (default), eps (1e-4 finite without output mask), and off"] = (
        attention_sage._zero_v_mode() == "safe"
        and len(seen_eps) == 1
        and bool(torch.isfinite(out_eps).all().item())
        and float(out_eps[1].abs().max().item()) <= 2e-4
        and torch.equal(out_eps[0], out_kv[0])
        and len(seen_off) == 1
        and bool((seen_off[0][1] == 0).all().item())
        and bool(torch.isnan(out_off[1]).all().item())
    )

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--loglevel", "warning"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        checks = run_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_attention_sage():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
