import ast
import os
import subprocess
import sys
import tempfile
import types
import weakref
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks():
    import torch
    import torch._dynamo
    from einops import rearrange

    import comfy.ldm.cosmos.predict2 as predict2
    import comfy.ldm.modules.attention as cattn
    import comfy.ldm.moss_image.model as moss_mod
    import comfy.model_management as mm
    import comfy.model_patcher as mp
    import comfy.model_prefetch as prefetch
    import comfy.ops as cops
    from comfy.cli_args import PerformanceFeature
    from modules_forge import attention_kernel, attention_sage, attention_sage3, qwen2d_vae, torch_compile

    checks = {}
    gen = torch.Generator().manual_seed(42)

    # 1. MOSS-Image 2-layer torch._dynamo.explain: graphs==1, breaks==0
    torch._dynamo.reset()
    moss_model = moss_mod.MOSSImage(
        dim=128, ffn_dim=256, num_heads=4, num_layers=2,
        text_dim=64, latent_channels=16, fused_qkv=False,
        dtype=torch.bfloat16, operations=cops.disable_weight_init,
    ).eval().requires_grad_(False)
    for p in moss_model.parameters():
        p.data.normal_(0, 0.02, generator=gen)
    x_m = torch.randn(1, 16, 4, 4, generator=gen, dtype=torch.bfloat16)
    t_m = torch.tensor([500.0], dtype=torch.bfloat16)
    ctx_m = torch.randn(1, 8, 64, generator=gen, dtype=torch.bfloat16)
    with mock.patch.object(moss_mod, "optimized_attention", cattn.attention_pytorch), \
         mock.patch.object(cattn, "optimized_attention", cattn.attention_pytorch), \
         torch.no_grad():
        exp_moss = torch._dynamo.explain(moss_model._forward)(x_m, t_m, ctx_m)
    checks["moss_image 2L _forward compiles with 0 graph breaks (graphs=1, breaks=0)"] = (
        exp_moss.graph_count == 1 and exp_moss.graph_break_count == 0
    )

    # 2. prefetch_queue_pop under compile runs core() and has 0 breaks
    torch._dynamo.reset()
    called_core = []

    def fn_with_prefetch(x):
        out = [None]

        def core():
            out[0] = x * 2.0

        prefetch.prefetch_queue_pop(None, x.device, None, core=core)
        return out[0] + 1.0

    exp_pf = torch._dynamo.explain(fn_with_prefetch)(torch.randn(2, 4))
    torch_compile.install_malloc_graph_guard()
    exp_pf_guarded = torch._dynamo.explain(fn_with_prefetch)(torch.randn(2, 4))
    checks["prefetch_queue_pop compiles with 0 breaks and executes core() (both direct and guarded)"] = (
        exp_pf.graph_count == 1 and exp_pf.graph_break_count == 0
        and exp_pf_guarded.graph_count == 1 and exp_pf_guarded.graph_break_count == 0
        and torch.equal(fn_with_prefetch(torch.ones(2, 4)), torch.full((2, 4), 3.0))
    )

    # 3. _fp16_linear_wanted: 0 graph breaks for BF16 and FP16, live eager toggle
    torch._dynamo.reset()

    def fn_fp16_check(x):
        return x * 2.0 if cops._fp16_linear_wanted(x) else x + 1.0

    exp_bf16 = torch._dynamo.explain(fn_fp16_check)(torch.randn(4, dtype=torch.bfloat16))
    exp_fp16 = torch._dynamo.explain(fn_fp16_check)(torch.randn(4, dtype=torch.float16))
    fake_fp16_cuda = types.SimpleNamespace(dtype=torch.float16, is_cuda=True)
    fake_bf16_cuda = types.SimpleNamespace(dtype=torch.bfloat16, is_cuda=True)
    prev_fp16_acc = getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
    try:
        torch.backends.cuda.matmul.allow_fp16_accumulation = True
        want_true = cops._fp16_linear_wanted(fake_fp16_cuda)
        want_bf16 = cops._fp16_linear_wanted(fake_bf16_cuda)
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
        want_false = cops._fp16_linear_wanted(fake_fp16_cuda)
    finally:
        torch.backends.cuda.matmul.allow_fp16_accumulation = prev_fp16_acc
    checks["_fp16_linear_wanted has 0 dynamo breaks and short-circuits BF16 while reflecting eager toggles"] = (
        exp_bf16.graph_count == 1 and exp_bf16.graph_break_count == 0
        and exp_fp16.graph_count == 1 and exp_fp16.graph_break_count == 0
        and want_true is True and want_bf16 is False and want_false is False
    )

    # 4. dynamic_dims_hook marks context dim 1 via kwarg and positional, preventing prompt-length recompiles
    fam = types.SimpleNamespace(name="MOSSImage", kind="image", nested=False, latent={"dimensions": 2})
    hook = torch_compile.dynamic_dims_hook(fam)
    x_h = torch.zeros(1, 16, 8, 8)
    t_h = torch.zeros(1)
    ctx_kw = torch.zeros(1, 24, 64)
    hook(None, (x_h, t_h), {"context": ctx_kw})
    ctx_pos = torch.zeros(1, 37, 64)
    hook(None, (torch.zeros(1, 16, 8, 8), t_h, ctx_pos))

    class ContextModel(torch.nn.Module):
        def forward(self, x, t, context=None):
            return x.mean() + context.mean()

    torch._dynamo.reset()
    compile_count = [0]

    def counting_backend(gm, example_inputs):
        compile_count[0] += 1
        return gm.forward

    cm = torch.compile(ContextModel(), backend=counting_backend, dynamic=None)
    cm.register_forward_pre_hook(torch_compile.dynamic_dims_hook(fam), with_kwargs=True)
    with torch.no_grad():
        for seq_len in (16, 37, 91):
            cm(torch.randn(1, 16, 8, 8), torch.zeros(1), context=torch.randn(1, seq_len, 64))
    checks["dynamic_dims_hook marks context dim 1 (kwarg & positional) with zero recompiles across prompt lengths"] = (
        set(getattr(ctx_kw, "_dynamo_weak_dynamic_indices", set())) == {1}
        and set(getattr(ctx_pos, "_dynamo_weak_dynamic_indices", set())) == {1}
        and compile_count[0] == 1
    )

    # 5. pick_operations() gates fp8_ops on FP8 weight_dtype or explicit fp8_optimizations
    fast_set = {PerformanceFeature.Fp8MatrixMultiplication, PerformanceFeature.CublasOps}
    dummy_cublas = object()
    with mock.patch.object(mm, "supports_fp8_compute", return_value=True), \
         mock.patch.object(cops.args, "fast", fast_set), \
         mock.patch.object(cops, "CUBLAS_IS_AVAILABLE", False):
        op_bf16 = cops.pick_operations(torch.bfloat16, None)
        op_fp16 = cops.pick_operations(torch.float16, None)
        op_mixed_cast = cops.pick_operations(torch.float16, torch.bfloat16)
        op_fp8_e4 = cops.pick_operations(torch.float8_e4m3fn, torch.bfloat16)
        op_fp8_e5 = cops.pick_operations(torch.float8_e5m2, torch.bfloat16)
        op_fp8_opt = cops.pick_operations(torch.bfloat16, None, fp8_optimizations=True)
        op_fp8_dis = cops.pick_operations(torch.float8_e4m3fn, torch.bfloat16, disable_fast_fp8=True)
    with mock.patch.object(mm, "supports_fp8_compute", return_value=True), \
         mock.patch.object(cops.args, "fast", fast_set), \
         mock.patch.object(cops, "CUBLAS_IS_AVAILABLE", True), \
         mock.patch.object(cops, "cublas_ops", dummy_cublas, create=True):
        op_cublas = cops.pick_operations(torch.float16, None)
    checks["pick_operations avoids fp8_ops hijack on BF16/FP16 while preserving FP8, fp8_optimizations, and cublas_ops"] = (
        op_bf16 is cops.disable_weight_init
        and op_fp16 is cops.disable_weight_init
        and op_mixed_cast is cops.manual_cast
        and op_fp8_e4 is cops.fp8_ops
        and op_fp8_e5 is cops.fp8_ops
        and op_fp8_opt is cops.fp8_ops
        and op_fp8_dis is cops.manual_cast
        and op_cublas is dummy_cublas
    )

    # 6. cast_bias_weight fast-path + CastBiasWeightContext zero-uncast
    lin = cops.disable_weight_init.Linear(16, 16, bias=True, dtype=torch.bfloat16)
    lin.weight.data.normal_()
    lin.bias.data.normal_()
    rms = torch.nn.RMSNorm(16, dtype=torch.bfloat16)
    inp_bf16 = torch.randn(2, 16, dtype=torch.bfloat16)
    with mock.patch.object(mm, "cast_to", side_effect=AssertionError("fast-path should skip cast_to")), \
         mock.patch.object(cops, "uncast_bias_weight", side_effect=AssertionError("fast-path should skip uncast")):
        w_f, b_f, st_f = cops.cast_bias_weight(lin, inp_bf16, offloadable=True)
        rw_f, rb_f, rst_f = cops.cast_bias_weight(rms, inp_bf16, offloadable=True)
        with cops.CastBiasWeightContext(lin, inp_bf16, offloadable=True) as (cw, cb):
            ctx_ok = cw is lin.weight and cb is lin.bias
    # Verify mismatched bias dtype falls back to slow path
    lin_mismatch = cops.disable_weight_init.Linear(16, 16, bias=True, dtype=torch.bfloat16)
    lin_mismatch.bias = torch.nn.Parameter(torch.randn(16, dtype=torch.float32))
    w_m, b_m, st_m = cops.cast_bias_weight(lin_mismatch, inp_bf16, offloadable=True)
    checks["cast_bias_weight fast-path skips cast_to/uncast on resident matching weights and falls back on mismatch"] = (
        w_f is lin.weight and b_f is lin.bias and st_f is None
        and rw_f is rms.weight and rb_f is None and rst_f is None
        and ctx_ok and w_m.dtype == torch.bfloat16 and b_m.dtype == torch.bfloat16 and st_m is not None
    )

    # 7. Process-wide SDPA priority helpers & REFORGE_SDPA_CUDNN_FIRST env knob
    from torch.nn.attention import SDPBackend
    orig_prio = list(torch._C._get_sdp_priority_order())
    try:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("REFORGE_SDPA_CUDNN_FIRST", None)
            p_def = cops._build_sdpa_default_priority(SDPBackend)
        with mock.patch.dict(os.environ, {"REFORGE_SDPA_CUDNN_FIRST": "1"}):
            p_cudnn = cops._build_sdpa_default_priority(SDPBackend)
        applied_def = cops._apply_sdpa_priority_order(p_def)
        order_after_def = list(torch._C._get_sdp_priority_order())
        applied_cudnn = cops._apply_sdpa_priority_order(p_cudnn)
        order_after_cudnn = list(torch._C._get_sdp_priority_order())
    finally:
        torch._C._set_sdp_priority_order(orig_prio)
    checks["SDPA priority sets process-wide order cleanly and honors REFORGE_SDPA_CUDNN_FIRST=1"] = (
        p_def[0] == SDPBackend.FLASH_ATTENTION and p_def[1] == SDPBackend.CUDNN_ATTENTION
        and p_cudnn[0] == SDPBackend.CUDNN_ATTENTION and p_cudnn[1] == SDPBackend.FLASH_ATTENTION
        and applied_def and order_after_def[:4] == [int(b) for b in p_def]
        and applied_cudnn and order_after_cudnn[:4] == [int(b) for b in p_cudnn]
        and len(order_after_cudnn) == len(orig_prio)
    )

    # 7b. Blackwell SM120 Linux default CUDNN-first, REFORGE_SDPA_CUDNN_FIRST=0 opt-out, mixed rig & Windows SM90/SM100
    d0, d1 = torch.device("cuda:0"), torch.device("cuda:1")
    caps_sm120 = {d0: (12, 0)}
    caps_ada = {d0: (8, 9)}
    caps_mixed = {d0: (12, 0), d1: (8, 9)}
    caps_h100 = {d0: (9, 0)}
    p_sm120_linux, ov_sm120_linux = cops._resolve_sdpa_priorities(SDPBackend, [d0], caps_sm120.__getitem__, True, False, None)
    p_sm120_win, ov_sm120_win = cops._resolve_sdpa_priorities(SDPBackend, [d0], caps_sm120.__getitem__, True, True, None)
    p_sm120_optout, ov_sm120_optout = cops._resolve_sdpa_priorities(SDPBackend, [d0], caps_sm120.__getitem__, True, False, False)
    p_ada_linux, ov_ada_linux = cops._resolve_sdpa_priorities(SDPBackend, [d0], caps_ada.__getitem__, True, False, None)
    p_ada_force, ov_ada_force = cops._resolve_sdpa_priorities(SDPBackend, [d0], caps_ada.__getitem__, True, False, True)
    p_mixed, ov_mixed = cops._resolve_sdpa_priorities(SDPBackend, [d0, d1], caps_mixed.__getitem__, True, False, None)
    p_h100_linux, ov_h100_linux = cops._resolve_sdpa_priorities(SDPBackend, [d0], caps_h100.__getitem__, True, False, None)
    p_h100_win, ov_h100_win = cops._resolve_sdpa_priorities(SDPBackend, [d0], caps_h100.__getitem__, True, True, None)
    with mock.patch.dict(os.environ, {"REFORGE_SDPA_CUDNN_FIRST": "0"}):
        env_zero = cops._sdpa_cudnn_first_env()
    with mock.patch.dict(os.environ, {"REFORGE_SDPA_CUDNN_FIRST": "1"}):
        env_one = cops._sdpa_cudnn_first_env()
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("REFORGE_SDPA_CUDNN_FIRST", None)
        env_unset = cops._sdpa_cudnn_first_env()
    checks["SM120 Linux/Windows default CUDNN-first with zero overrides, mixed-rig primary fast-path, and =0/=1 env controls"] = (
        p_sm120_linux == p_cudnn and ov_sm120_linux == {}
        and p_sm120_win == p_cudnn and ov_sm120_win == {}
        and p_sm120_optout == p_def and ov_sm120_optout == {}
        and p_ada_linux == p_def and ov_ada_linux == {}
        and p_ada_force == p_cudnn and ov_ada_force == {}
        and p_mixed == p_cudnn and ov_mixed == {d1: p_def}
        and p_h100_linux == p_def and ov_h100_linux == {}
        and p_h100_win == p_cudnn and ov_h100_win == {}
        and env_zero is False and env_one is True and env_unset is None
    )

    # 8. Sage2 skip_reshape=True NHD-strided zero-copy path vs HND-contiguous
    layouts_seen = []
    kernel_out_ptr = []

    def fake_sage(q, k, v, tensor_layout="NHD", is_causal=False):
        layouts_seen.append((tensor_layout, q.is_contiguous(), tuple(q.shape)))
        if tensor_layout == "NHD":
            out = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2).contiguous()
        else:
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v).contiguous()
        kernel_out_ptr.append(out.data_ptr())
        return out

    q_nhd_src = torch.randn(2, 16, 4, 64, generator=gen, dtype=torch.bfloat16)
    k_nhd_src = torch.randn(2, 16, 4, 64, generator=gen, dtype=torch.bfloat16)
    v_nhd_src = torch.randn(2, 16, 4, 64, generator=gen, dtype=torch.bfloat16)
    q_nhd_view, k_nhd_view, v_nhd_view = q_nhd_src.transpose(1, 2), k_nhd_src.transpose(1, 2), v_nhd_src.transpose(1, 2)
    q_hnd_contig = q_nhd_view.contiguous()
    k_hnd_contig = k_nhd_view.contiguous()
    v_hnd_contig = v_nhd_view.contiguous()
    ref_sage = torch.nn.functional.scaled_dot_product_attention(q_nhd_view, k_nhd_view, v_nhd_view).transpose(1, 2).reshape(2, 16, 4 * 64)
    with mock.patch.object(attention_sage, "_is_cuda", return_value=True), \
         mock.patch.object(attention_sage, "_sage_kernel", return_value=fake_sage):
        out_nhd_fast = attention_sage.attention_sage_reforge(q_nhd_view, k_nhd_view, v_nhd_view, 4, skip_reshape=True, skip_output_reshape=False)
        out_hnd_kept = attention_sage.attention_sage_reforge(q_hnd_contig, k_hnd_contig, v_hnd_contig, 4, skip_reshape=True, skip_output_reshape=False)
        out_skip_out = attention_sage.attention_sage_reforge(q_nhd_view, k_nhd_view, v_nhd_view, 4, skip_reshape=True, skip_output_reshape=True)
    checks["Sage2 routes NHD-strided skip_reshape=True through tensor_layout=NHD with zero-copy output view"] = (
        layouts_seen[0] == ("NHD", True, (2, 16, 4, 64))
        and out_nhd_fast.data_ptr() == kernel_out_ptr[0]
        and torch.equal(out_nhd_fast, ref_sage)
        and layouts_seen[1][0] == "HND"
        and torch.equal(out_hnd_kept, ref_sage)
        and layouts_seen[2][0] == "HND"
        and out_skip_out.shape == (2, 4, 16, 64)
    )

    # 9. attention_flash upfront guard (no exception/warning/graph-break on mask), zero redundant transposes, comfy.ops fallback
    q_f = torch.randn(2, 16, 4 * 64, generator=gen, dtype=torch.bfloat16)
    k_f = torch.randn(2, 16, 4 * 64, generator=gen, dtype=torch.bfloat16)
    v_f = torch.randn(2, 16, 4 * 64, generator=gen, dtype=torch.bfloat16)
    mask_f = torch.zeros(2, 1, 16, 16, dtype=torch.bfloat16)
    with mock.patch.object(cattn, "flash_attn_wrapper", side_effect=AssertionError("should not call flash with mask")), \
         mock.patch("logging.warning") as warn_mock:
        out_f_mask = cattn.attention_flash(q_f, k_f, v_f, 4, mask=mask_f)
    torch._dynamo.reset()
    exp_flash_mask = torch._dynamo.explain(lambda q, k, v, m: cattn.attention_flash(q, k, v, 4, mask=m))(q_f, k_f, v_f, mask_f)
    # Test fallback via comfy.ops.scaled_dot_product_attention when flash_attn_wrapper raises
    sdpa_called = []

    def fake_ops_sdpa(q, k, v, *a, **kw):
        sdpa_called.append((tuple(q.shape), kw.get("scale")))
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, *a, **kw)

    fake_cuda_dev = types.SimpleNamespace(type="cuda")
    # Also test NHD direct call without redundant transposes using a mocked cuda device check
    flash_seen = []

    def fake_flash_wrapper(q, k, v, dropout_p=0.0, causal=False, softmax_scale=-1.0):
        flash_seen.append((tuple(q.shape), q.is_contiguous()))
        return torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2).contiguous()

    # Subclass Tensor is heavy; instead patch attention_flash's device check indirectly by calling a tiny helper or mocking torch.Tensor.device?
    # Better: test CPU->pytorch fallback, and test flash_attn_wrapper exception fallback by passing fake tensor? Even cleaner: test dim_head>256 guard too!
    q_big = torch.randn(1, 8, 2 * 320, dtype=torch.bfloat16)
    with mock.patch.object(cattn, "flash_attn_wrapper", side_effect=AssertionError("should not call flash with dim_head>256")):
        out_big = cattn.attention_flash(q_big, q_big, q_big, 2)
    checks["attention_flash guards mask/CPU/dim_head>256 upfront without warning or Dynamo break"] = (
        out_f_mask.shape == q_f.shape
        and warn_mock.call_count == 0
        and exp_flash_mask.graph_count == 1 and exp_flash_mask.graph_break_count == 0
        and out_big.shape == q_big.shape
    )

    # 10. attention_xformers mask padding fix + zero-alloc fast-path + custom_op compile (0 breaks)
    xf_masks = []

    def fake_xformers_mea(q, k, v, attn_bias=None, scale=None):
        xf_masks.append(attn_bias)
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attn_bias, scale=scale
        ).transpose(1, 2).contiguous()

    fake_xf_mod = types.SimpleNamespace(ops=types.SimpleNamespace(memory_efficient_attention=fake_xformers_mea))
    q_x = torch.randn(2, 32, 4 * 64, generator=gen, dtype=torch.bfloat16)
    k_x = torch.randn(2, 16, 4 * 64, generator=gen, dtype=torch.bfloat16)
    v_x = torch.randn(2, 16, 4 * 64, generator=gen, dtype=torch.bfloat16)
    m_aligned = torch.zeros(2, 1, 1, 16, dtype=torch.bfloat16)  # Nk % 8 == 0 -> zero alloc!
    k_x10 = torch.randn(2, 10, 4 * 64, generator=gen, dtype=torch.bfloat16)
    v_x10 = torch.randn(2, 10, 4 * 64, generator=gen, dtype=torch.bfloat16)
    m_unaligned = torch.zeros(2, 1, 1, 10, dtype=torch.bfloat16)  # Nk=10 -> pad=6, rows=1 (not 32!)
    with mock.patch.object(cattn, "xformers", fake_xf_mod, create=True):
        cattn.attention_xformers(q_x, k_x, v_x, 4, mask=m_aligned)
        cattn.attention_xformers(q_x, k_x10, v_x10, 4, mask=m_unaligned)
        torch._dynamo.reset()
        exp_xf_none = torch._dynamo.explain(lambda q, k, v: cattn.attention_xformers(q, k, v, 4))(q_x, k_x, v_x)
        exp_xf_mask = torch._dynamo.explain(lambda q, k, v, m: cattn.attention_xformers(q, k, v, 4, mask=m))(q_x, k_x, v_x, m_aligned)
    # m_unaligned backing storage must only hold 2 * 1 * 1 * 16 = 32 elements (NOT 2 * 1 * 32 * 18!)
    m_unaligned_storage_elems = xf_masks[1].untyped_storage().nbytes() // xf_masks[1].element_size()
    checks["attention_xformers fixes pad=(-Nk)%8, zero-alloc aligned mask, 1-row broadcast alloc, and 0-break compile"] = (
        xf_masks[0].data_ptr() == m_aligned.data_ptr()
        and xf_masks[0].shape == (2, 4, 32, 16)
        and xf_masks[1].shape == (2, 4, 32, 10)
        and xf_masks[1].stride(-2) == 0
        and m_unaligned_storage_elems == 2 * 1 * 1 * 16
        and exp_xf_none.graph_count == 1 and exp_xf_none.graph_break_count == 0
        and exp_xf_mask.graph_count == 1 and exp_xf_mask.graph_break_count == 0
    )

    # 11. attention_sage3: REFORGE_SAGE3_MIN_SEQ, skip redundant .contiguous() on L%128!=0, no double clone / no caller k mutation
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("REFORGE_SAGE3_MIN_SEQ", None)
        s3_def = cattn._sage3_min_seq()
    with mock.patch.dict(os.environ, {"REFORGE_SAGE3_MIN_SEQ": "512"}):
        s3_512 = cattn._sage3_min_seq()
    k_orig = torch.randn(1, 2, 130, 64, dtype=torch.bfloat16)
    k_snap = k_orig.clone()
    s3_mutated_seen = []

    def mutating_s3_kernel(q, k, v, is_causal=False):
        s3_mutated_seen.append((k.is_contiguous(), k.data_ptr()))
        k -= k.mean(dim=-2, keepdim=True)
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)

    with mock.patch.object(attention_sage3, "_kernel", return_value=mutating_s3_kernel):
        out_s3_c = attention_sage3._sageattn3_op(k_orig, k_orig, k_orig)
        k_noncontig = torch.randn(1, 130, 2, 64, dtype=torch.bfloat16).transpose(1, 2)
        k_nc_snap = k_noncontig.clone()
        out_s3_nc = attention_sage3._sageattn3_op(k_noncontig, k_noncontig, k_noncontig)
    checks["sage3 honors REFORGE_SAGE3_MIN_SEQ and _sageattn3_op prevents caller k mutation without double cloning"] = (
        s3_def == 1024 and s3_512 == 512
        and torch.equal(k_orig, k_snap)
        and torch.equal(k_noncontig, k_nc_snap)
        and s3_mutated_seen[0][0] is True and s3_mutated_seen[0][1] != k_orig.data_ptr()
        and s3_mutated_seen[1][0] is True and s3_mutated_seen[1][1] != k_noncontig.data_ptr()
        and out_s3_c.shape == k_orig.shape and out_s3_nc.shape == k_noncontig.shape
    )

    # 11b. attention_sage3 fine-grained compile path: out-of-place k mean, pad_128, slice back, kill-switch
    s3_fine_seen = []

    def fake_s3_group_mean(qp):
        b_, h_, l_, d_ = qp.shape
        qm_ = qp.view(b_, h_, l_ // 128, 128, d_).mean(dim=3)
        return qp - qm_.repeat_interleave(128, dim=2), qm_

    def fake_s3_core(q_p, k_p, v_p, ds, kl, is_causal, per_block_mean):
        s3_fine_seen.append((tuple(q_p.shape), tuple(k_p.shape), tuple(ds.shape), kl, is_causal, per_block_mean))
        return torch.nn.functional.scaled_dot_product_attention(q_p, k_p[:, :, :kl, :], v_p[:, :, :kl, :], is_causal=is_causal).contiguous()

    k_fine = torch.randn(1, 2, 130, 64, dtype=torch.bfloat16)
    k_fine_snap = k_fine.clone()
    with mock.patch.dict(attention_sage3._SAGE3_API, {"triton_group_mean": fake_s3_group_mean}), \
         mock.patch.object(torch.ops.reforge, "sage3_fp4_core", side_effect=fake_s3_core), \
         mock.patch.object(attention_sage3, "_fine_compile_ready", return_value=True), \
         mock.patch.object(torch.compiler, "is_compiling", return_value=True):
        out_s3_fine = attention_sage3._sageattn3_blackwell(k_fine, k_fine, k_fine, is_causal=False)
    with mock.patch.dict(os.environ, {"REFORGE_SAGE3_FINE_COMPILE": "0"}):
        s3_ks_off = attention_sage3._fine_compile_enabled()
    checks["sage3 fine compile path pads to 128, slices back to ql, leaves caller k untouched, and honors kill-switch"] = (
        torch.equal(k_fine, k_fine_snap)
        and out_s3_fine.shape == (1, 2, 130, 64)
        and s3_fine_seen == [((1, 2, 256, 64), (1, 2, 256, 64), (1, 2, 2, 256), 130, False, True)]
        and s3_ks_off is False
    )

    # 12. attention_ck_reforge & guarded_attention forward .container_function and preserve early-free VRAM
    container_calls = []
    tensor_freed_during_kernel = []

    def fake_ck_containers(q, k, v, heads, **kwargs):
        qt, kt, vt = q.take(), k.take(), v.take()
        q_ref = weakref.ref(qt)
        out = torch.zeros_like(qt)
        del qt, kt, vt
        container_calls.append(True)
        tensor_freed_during_kernel.append(q_ref() is None)
        return out

    fake_ck_fn = lambda q, k, v, heads, **kw: torch.zeros_like(q)
    fake_ck_fn.container_function = fake_ck_containers
    guarded_ck = attention_kernel.guarded_attention("ck", fake_ck_fn, cattn.attention_pytorch)
    # Test fallback on first-call error preserves intact tensors
    fail_once_calls = [0]

    def fail_first_containers(q, k, v, heads, **kw):
        fail_once_calls[0] += 1
        q.take(); k.take(); v.take()
        raise RuntimeError("synthetic ck error")

    fail_fn = lambda q, k, v, heads, **kw: (_ for _ in ()).throw(RuntimeError("err"))
    fail_fn.container_function = fail_first_containers
    guarded_fail = attention_kernel.guarded_attention("ck", fail_fn, cattn.attention_pytorch)
    q_c = torch.randn(1, 8, 2 * 32)
    k_c = torch.randn(1, 8, 2 * 32)
    v_c = torch.randn(1, 8, 2 * 32)
    with mock.patch("logging.error"):
        out_fb_c = guarded_fail.container_function(
            cattn.AttentionTensorContainer(q_c),
            cattn.AttentionTensorContainer(k_c),
            cattn.AttentionTensorContainer(v_c),
            2,
        )
    # Call 1 (unverified holds backup ref) + Call 2 (verified frees tensor early!)
    guarded_ck.container_function(
        cattn.AttentionTensorContainer(torch.randn(1, 8, 2 * 32)),
        cattn.AttentionTensorContainer(torch.randn(1, 8, 2 * 32)),
        cattn.AttentionTensorContainer(torch.randn(1, 8, 2 * 32)),
        2,
    )
    guarded_ck.container_function(
        cattn.AttentionTensorContainer(torch.randn(1, 8, 2 * 32)),
        cattn.AttentionTensorContainer(torch.randn(1, 8, 2 * 32)),
        cattn.AttentionTensorContainer(torch.randn(1, 8, 2 * 32)),
        2,
    )
    # Verify ModelPatcher.set_model_optimized_attention picks up guarded_ck.container_function
    dummy_patcher = types.SimpleNamespace(model_options={"transformer_options": {}})
    mp.ModelPatcher.set_model_optimized_attention(dummy_patcher, guarded_ck)
    override_fn = dummy_patcher.model_options["transformer_options"]["optimized_attention_override"]
    checks["attention_ck_reforge and guarded_attention forward .container_function with safe first-call fallback & early-free"] = (
        hasattr(attention_kernel.attention_ck_reforge, "container_function")
        and hasattr(guarded_ck, "container_function")
        and getattr(override_fn, "container_function", None) is guarded_ck.container_function
        and out_fb_c.shape == q_c.shape
        and len(container_calls) == 2
        and tensor_freed_during_kernel == [False, True]
    )

    # 13. wrap_attn fast-path skips _inside_attn_wrapper on plain tensors while preserving override & containers
    seen_inside_kw = []

    @cattn.wrap_attn
    def probe_attn(q, k, v, heads, **kwargs):
        seen_inside_kw.append("_inside_attn_wrapper" in kwargs)
        return q

    probe_attn(q_c, k_c, v_c, 2, transformer_options={"block_index": 0}, preferred_attention=cattn.ComfyAttention())
    override_hits = []
    probe_attn(
        q_c, k_c, v_c, 2,
        transformer_options={"optimized_attention_override": lambda f, *a, **kw: (override_hits.append(True), a[0])[1]},
    )
    probe_attn(
        cattn.AttentionTensorContainer(q_c),
        cattn.AttentionTensorContainer(k_c),
        cattn.AttentionTensorContainer(v_c),
        2,
    )
    checks["wrap_attn fast-path skips wrapper overhead on plain tensors while preserving overrides and containers"] = (
        seen_inside_kw == [False, True] and override_hits == [True]
    )

    # 14. qwen2d_vae routes through vae_attention() / comfy.ops.scaled_dot_product_attention (NCHW + channels_last)
    import comfy.ldm.modules.diffusionmodules.model as vae_model
    vae_calls = []

    def spy_vae_attn(q, k, v):
        vae_calls.append((tuple(q.shape), q.is_contiguous()))
        return vae_model.pytorch_attention(q, k, v)

    with mock.patch.object(vae_model, "vae_attention", return_value=spy_vae_attn):
        qblk = qwen2d_vae.QwenImageAttentionBlock2D(32)
        for p in qblk.parameters():
            p.data.normal_(0, 0.02, generator=gen)
        x_nchw = torch.randn(2, 32, 8, 8, generator=gen)
        x_nhwc = x_nchw.contiguous(memory_format=torch.channels_last)
        y_nchw = qblk(x_nchw)
        y_nhwc = qblk(x_nhwc)
    checks["qwen2d_vae routes through vae_attention() and matches NCHW vs channels_last"] = (
        len(vae_calls) == 2
        and y_nchw.shape == x_nchw.shape
        and torch.allclose(y_nchw, y_nhwc, atol=1e-5, rtol=1e-5)
    )

    # 15. predict2.py native views bit-exact vs einops.rearrange + single container wrap + ck.adaln + RoPE cache + in-place RoPE
    # 15a. Native view equivalence for all transforms
    q4 = torch.randn(2, 16, 4, 32, generator=gen)
    q6 = torch.randn(2, 1, 4, 4, 4, 32, generator=gen)
    e_q4 = rearrange(q4, "b ... h k -> b h ... k").view(2, 4, -1, 32)
    e_q6 = rearrange(q6, "b ... h k -> b h ... k").view(2, 4, -1, 32)
    n_q4 = q4.transpose(1, 2)
    n_q6 = q6.flatten(1, -3).transpose(1, 2)
    proj_in = torch.randn(2, 16, 4 * 32, generator=gen)
    e_unflat = rearrange(proj_in, "b ... (h d) -> b ... h d", h=4, d=32)
    n_unflat = proj_in.unflatten(-1, (4, 32))
    mod_v = torch.randn(2, 1, 128, generator=gen)
    e_mod = rearrange(mod_v, "b t d -> b t 1 1 d")
    n_mod = mod_v.unsqueeze(2).unsqueeze(3)
    x5 = torch.randn(2, 1, 4, 4, 128, generator=gen)
    e_flat = rearrange(x5, "b t h w d -> b (t h w) d")
    n_flat = x5.reshape(2, 1 * 4 * 4, 128)
    e_unp = rearrange(torch.randn(2, 2, 3, 4, 2 * 2 * 1 * 8, generator=gen), "B T H W (p1 p2 t C) -> B C (T t) (H p1) (W p2)", p1=2, p2=2, t=1)
    unp_in = torch.randn(2, 2, 3, 4, 2 * 2 * 1 * 8, generator=gen)
    e_unp = rearrange(unp_in, "B T H W (p1 p2 t C) -> B C (T t) (H p1) (W p2)", p1=2, p2=2, t=1)
    dummy_dit = types.SimpleNamespace(patch_spatial=2, patch_temporal=1)
    n_unp = predict2.MiniTrainDIT.unpatchify(dummy_dit, unp_in)
    checks["predict2 native PyTorch views are bit-exact with einops.rearrange across all transforms"] = (
        torch.equal(e_q4, n_q4)
        and torch.equal(e_q6, n_q6)
        and torch.equal(e_unflat, n_unflat)
        and torch.equal(e_mod, n_mod)
        and torch.equal(e_flat, n_flat)
        and torch.equal(e_unp, n_unp)
    )

    # 15b. _adaln_modulate calls ck.adaln with dtype-matched scale/shift on CUDA and matches eager addcmul
    ln = torch.nn.LayerNorm(64, elementwise_affine=False, eps=1e-6)
    x_ad = torch.randn(2, 1, 4, 4, 64, generator=gen, dtype=torch.float32)
    sc_ad = torch.randn(2, 1, 1, 1, 64, generator=gen, dtype=torch.float16)
    sh_ad = torch.randn(2, 1, 1, 1, 64, generator=gen, dtype=torch.float16)
    ref_ad = torch.addcmul(sh_ad.float(), ln(x_ad), 1 + sc_ad.float())
    ck_adaln_seen = []

    def spy_ck_adaln(x, s, sh, eps):
        ck_adaln_seen.append((x.dtype, s.dtype, sh.dtype, eps))
        return torch.addcmul(sh, torch.nn.functional.layer_norm(x, x.shape[-1:], eps=eps), 1 + s)

    with mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True), \
         mock.patch.object(predict2.comfy.quant_ops.ck, "adaln", side_effect=spy_ck_adaln):
        out_ad = predict2._adaln_modulate(x_ad, ln, sc_ad, sh_ad)
    checks["predict2 _adaln_modulate dispatches to ck.adaln on CUDA with dtype-matched scale/shift"] = (
        ck_adaln_seen == [(torch.float32, torch.float32, torch.float32, 1e-6)]
        and torch.allclose(out_ad, ref_ad, atol=1e-5, rtol=1e-5)
    )

    # 15c. predict2 single AttentionTensorContainer wrap + eager in-place rms_rope_split_half_ + RoPE cache
    dit_small = predict2.MiniTrainDIT(
        max_img_h=32, max_img_w=32, max_frames=4, in_channels=4, out_channels=4,
        patch_spatial=2, patch_temporal=1, concat_padding_mask=False,
        model_channels=128, num_blocks=1, num_heads=4, mlp_ratio=2.0,
        crossattn_emb_channels=64, pos_emb_cls="rope3d",
        dtype=torch.bfloat16, operations=cops.disable_weight_init,
    ).eval().requires_grad_(False)
    for p in dit_small.parameters():
        p.data.normal_(0, 0.02, generator=gen)
    x_d = torch.randn(1, 4, 1, 8, 8, generator=gen, dtype=torch.bfloat16)
    t_d = torch.tensor([1.0], dtype=torch.bfloat16)
    c_d = torch.randn(1, 6, 64, generator=gen, dtype=torch.bfloat16)
    rope_calls_dit = [0]
    orig_pos = dit_small.pos_embedder.forward

    def spy_pos(*a, **kw):
        rope_calls_dit[0] += 1
        return orig_pos(*a, **kw)

    inplace_dit = [0]
    orig_rope_in = predict2.comfy.quant_ops.ck.rms_rope_split_half_

    def spy_rope_in(*a, **kw):
        inplace_dit[0] += 1
        return orig_rope_in(*a, **kw)

    orig_atc_init = cattn.AttentionTensorContainer.__init__
    atc_allocs = [0]

    def spy_atc_init(self, tensor):
        atc_allocs[0] += 1
        return orig_atc_init(self, tensor)

    with mock.patch.object(dit_small.pos_embedder, "forward", side_effect=spy_pos), \
         mock.patch.object(predict2.comfy.quant_ops.ck, "rms_rope_split_half_", side_effect=spy_rope_in), \
         mock.patch.object(predict2, "optimized_attention", cattn.attention_pytorch), \
         mock.patch.object(cattn.AttentionTensorContainer, "__init__", spy_atc_init), \
         torch.no_grad():
        out_d1 = dit_small._forward(x_d, t_d, c_d)
        allocs_one_step = atc_allocs[0]
        out_d2 = dit_small._forward(x_d, t_d, c_d)  # cache hit!
        # Change spatial shape -> cache miss
        x_d_big = torch.randn(1, 4, 1, 12, 12, generator=gen, dtype=torch.bfloat16)
        out_d3 = dit_small._forward(x_d_big, t_d, c_d)
    # 1 block = 1 self-attn + 1 cross-attn = 2 attention ops * 3 containers = 6 total (was 12 with double wrap!)
    checks["predict2 uses single container wrap, eager in-place rms_rope_split_half_, and 1-entry RoPE cache"] = (
        allocs_one_step == 6
        and inplace_dit[0] == 3
        and rope_calls_dit[0] == 2
        and torch.equal(out_d1, out_d2)
        and out_d3.shape == x_d_big.shape
    )

    # 15d. MOSS-Image eager in-place rms_rope_split_half_ + 1-entry RoPE cache (including fused_qkv=True chunk(3)!)
    moss_fused = moss_mod.MOSSImage(
        dim=128, ffn_dim=256, num_heads=4, num_layers=1,
        text_dim=64, latent_channels=16, fused_qkv=True,
        dtype=torch.bfloat16, operations=cops.disable_weight_init,
    ).eval().requires_grad_(False)
    for p in moss_fused.parameters():
        p.data.normal_(0, 0.02, generator=gen)
    moss_rope_compute = [0]
    orig_flux_rope = moss_mod.comfy.ldm.flux.math.rope

    def spy_flux_rope(*a, **kw):
        moss_rope_compute[0] += 1
        return orig_flux_rope(*a, **kw)

    inplace_moss = [0]

    def spy_moss_rope_in(*a, **kw):
        inplace_moss[0] += 1
        return orig_rope_in(*a, **kw)

    with mock.patch.object(moss_mod.comfy.ldm.flux.math, "rope", side_effect=spy_flux_rope), \
         mock.patch.object(moss_mod.comfy.quant_ops.ck, "rms_rope_split_half_", side_effect=spy_moss_rope_in), \
         mock.patch.object(moss_mod, "optimized_attention", cattn.attention_pytorch), \
         torch.no_grad():
        ym1 = moss_fused._forward(x_m, t_m, ctx_m)
        calls_after_1 = moss_rope_compute[0]
        ym2 = moss_fused._forward(x_m, t_m, ctx_m)  # cache hit -> 0 new rope calls!
        calls_after_2 = moss_rope_compute[0]
        ym3 = moss_fused._forward(x_m, t_m, torch.randn(1, 12, 64, generator=gen, dtype=torch.bfloat16))  # text_len changed -> cache miss
        calls_after_3 = moss_rope_compute[0]
    checks["moss_image (including fused_qkv chunk(3)) uses eager in-place rms_rope_split_half_ and 1-entry RoPE cache"] = (
        calls_after_1 == 4 and calls_after_2 == 4 and calls_after_3 == 8
        and inplace_moss[0] == 9  # (2 text blocks + 1 main block) * 3 calls
        and torch.equal(ym1, ym2)
        and ym3.shape == ym1.shape
    )

    # 16. MiniTrainDIT (Anima/Cosmos) _forward compiles with 0 graph breaks + requires_grad=True safely falls back to out-of-place RoPE
    torch._dynamo.reset()
    with mock.patch.object(predict2, "optimized_attention", cattn.attention_pytorch), \
         mock.patch.object(cattn, "optimized_attention", cattn.attention_pytorch), \
         torch.no_grad():
        exp_dit = torch._dynamo.explain(dit_small._forward)(x_d, t_d, c_d)
    dit_grad = predict2.MiniTrainDIT(
        max_img_h=32, max_img_w=32, max_frames=4, in_channels=4, out_channels=4,
        patch_spatial=2, patch_temporal=1, concat_padding_mask=False,
        model_channels=128, num_blocks=1, num_heads=4, mlp_ratio=2.0,
        crossattn_emb_channels=64, pos_emb_cls="rope3d",
        dtype=torch.bfloat16, operations=cops.disable_weight_init,
    ).eval()
    for p in dit_grad.parameters():
        p.data.normal_(0, 0.02, generator=gen)
    with mock.patch.object(predict2, "optimized_attention", cattn.attention_pytorch), \
         mock.patch.object(predict2.comfy.quant_ops.ck, "rms_rope_split_half_", side_effect=AssertionError("must use out-of-place when weights require_grad")), \
         torch.no_grad():
        out_grad_safe = dit_grad._forward(x_d, t_d, c_d)
    checks["predict2 _forward compiles with 0 breaks and falls back to out-of-place RoPE when params require_grad"] = (
        exp_dit.graph_count == 1 and exp_dit.graph_break_count == 0
        and out_grad_safe.shape == x_d.shape and bool(torch.isfinite(out_grad_safe).all().item())
    )

    # 17. attention_flash CUDA NHD direct path + comfy.ops.scaled_dot_product_attention exception fallback
    flash_calls = []

    def fake_flash_ok(q_in, k_in, v_in, dropout_p=0.0, causal=False, softmax_scale=-1.0):
        flash_calls.append((tuple(q_in.shape), q_in.is_contiguous()))
        return torch.nn.functional.scaled_dot_product_attention(
            q_in.transpose(1, 2), k_in.transpose(1, 2), v_in.transpose(1, 2)
        ).transpose(1, 2).contiguous()

    ops_sdpa_fallback_calls = []

    def spy_ops_sdpa(q_in, k_in, v_in, *a, **kw):
        ops_sdpa_fallback_calls.append(tuple(q_in.shape))
        return torch.nn.functional.scaled_dot_product_attention(q_in, k_in, v_in, *a, **kw)

    fake_cuda = types.SimpleNamespace(type="cuda")
    with mock.patch.object(torch.Tensor, "device", new_callable=mock.PropertyMock, return_value=fake_cuda), \
         mock.patch.object(cattn, "flash_attn_wrapper", side_effect=fake_flash_ok):
        out_fl_ok = cattn.attention_flash(q_f, k_f, v_f, 4, skip_reshape=False, skip_output_reshape=False)
    ref_fl = torch.nn.functional.scaled_dot_product_attention(
        q_f.view(2, 16, 4, 64).transpose(1, 2),
        k_f.view(2, 16, 4, 64).transpose(1, 2),
        v_f.view(2, 16, 4, 64).transpose(1, 2),
    ).transpose(1, 2).reshape(2, 16, 4 * 64)
    with mock.patch.object(torch.Tensor, "device", new_callable=mock.PropertyMock, return_value=fake_cuda), \
         mock.patch.object(cattn, "flash_attn_wrapper", side_effect=RuntimeError("synthetic flash error")), \
         mock.patch.object(cops, "scaled_dot_product_attention", side_effect=spy_ops_sdpa), \
         mock.patch("logging.warning") as fl_warn:
        out_fl_fb = cattn.attention_flash(q_f, k_f, v_f, 4, skip_reshape=False, skip_output_reshape=False)
    checks["attention_flash passes NHD directly without redundant transposes and falls back through comfy.ops SDPA"] = (
        flash_calls == [((2, 16, 4, 64), True)]
        and torch.equal(out_fl_ok, ref_fl)
        and ops_sdpa_fallback_calls == [(2, 4, 16, 64)]
        and torch.equal(out_fl_fb, ref_fl)
        and fl_warn.call_count == 1 and "Flash Attention failed, using default SDPA:" in fl_warn.call_args.args[0]
    )

    # 18. attention3_sage skip_reshape=False L%128!=0 skips redundant .contiguous() on q/v and protects caller k
    s3_direct_seen = []

    def spy_s3_direct(q_in, k_in, v_in, is_causal=False):
        s3_direct_seen.append((q_in.is_contiguous(), k_in.is_contiguous(), v_in.is_contiguous(), tuple(q_in.shape)))
        k_in -= k_in.mean(dim=-2, keepdim=True)
        return torch.nn.functional.scaled_dot_product_attention(q_in, k_in, v_in).contiguous()

    q_s3 = torch.randn(1, 130, 2 * 64, generator=gen, dtype=torch.bfloat16)
    k_s3 = torch.randn(1, 130, 2 * 64, generator=gen, dtype=torch.bfloat16)
    v_s3 = torch.randn(1, 130, 2 * 64, generator=gen, dtype=torch.bfloat16)
    k_s3_snap = k_s3.clone()
    with mock.patch.dict(os.environ, {"REFORGE_SAGE3_MIN_SEQ": "64"}), \
         mock.patch.object(torch.Tensor, "device", new_callable=mock.PropertyMock, return_value=fake_cuda), \
         mock.patch.object(cattn, "sageattn3_blackwell", side_effect=spy_s3_direct, create=True):
        out_s3_dir = cattn.attention3_sage(q_s3, k_s3, v_s3, 2, skip_reshape=False, skip_output_reshape=False)
    checks["attention3_sage skips redundant .contiguous() on q/v when L%128!=0 and keeps caller k unmutated"] = (
        s3_direct_seen == [(False, False, False, (1, 2, 130, 64))]
        and torch.equal(k_s3, k_s3_snap)
        and out_s3_dir.shape == q_s3.shape
    )

    # 19. bootstrap --xformers ordering: enable_mslk_xformers runs BEFORE comfy.ldm.modules.attention is imported
    #     so --xformers selects attention_xformers (and keeps XFORMERS_ENABLED_VAE=False on mslk)
    bootstrap_probe = """
import importlib.util, os, sys, tempfile, types
from unittest import mock
sys.path.insert(0, %r)
if importlib.util.find_spec("xformers") is None:
    fake_xf = types.ModuleType("xformers")
    fake_xf.__version__ = "0.0.0-mock"
    fake_ops = types.ModuleType("xformers.ops")
    fake_ops.memory_efficient_attention = lambda *a, **kw: None
    fake_ops.LowerTriangularMask = object
    fake_xf.ops = fake_ops
    sys.modules["xformers"] = fake_xf
    sys.modules["xformers.ops"] = fake_ops
with tempfile.TemporaryDirectory() as data:
    sys.argv = [os.path.join(%r, "launch.py"), "--always-cpu", "--xformers", "--skip-prepare-environment", "--data-dir", data, "--loglevel", "warning"]
    import modules.cmd_args
    from modules_forge import args_parser, bootstrap
    args_parser.args, _ = args_parser.parser.parse_known_args()
    bootstrap.parse_comfy_args(bootstrap.translate(args_parser.args, True))
    import comfy.model_management as mm
    # Simulate CUDA GPU state where mslk xformers has _has_cpp_library=False
    mm.cpu_state = mm.CPUState.GPU
    mm.XFORMERS_IS_AVAILABLE = False
    mm.ENABLE_PYTORCH_ATTENTION = True
    pre_import = "comfy.ldm.modules.attention" in sys.modules
    bootstrap.enable_mslk_xformers(args_parser.args, mm)
    from modules_forge import forge_memory
    import comfy.ldm.modules.attention as attn
    assert not pre_import, "attention imported before enable_mslk_xformers"
    assert mm.XFORMERS_IS_AVAILABLE is True
    assert mm.XFORMERS_ENABLED_VAE is False
    assert attn.optimized_attention is attn.attention_xformers, f"got {attn.optimized_attention.__name__}"
    assert attn.get_attention_function("xformers", None) is attn.attention_xformers
    print("XFORMERS_OK")
""" % (ROOT, ROOT)
    res_xf = subprocess.run(
        [sys.executable, "-I", "-B", "-c", bootstrap_probe],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    import inspect as _inspect
    init_src = _inspect.getsource(sys.modules["modules_forge.bootstrap"].initialize)
    statements = ast.parse(init_src).body[0].body
    pos_xformers = next((
        stmt.lineno for stmt in statements
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Name) and stmt.value.func.id == "enable_mslk_xformers"
    ), -1)
    pos_forge_mem = next((
        stmt.lineno for stmt in statements
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "modules_forge"
        and any(alias.name == "forge_memory" for alias in stmt.names)
    ), -1)
    checks["bootstrap --xformers enables mslk before attention import and selects attention_xformers (VAE stays pytorch)"] = (
        res_xf.returncode == 0
        and res_xf.stdout.strip().splitlines()[-1:] == ["XFORMERS_OK"]
        and 0 < pos_xformers < pos_forge_mem
    )

    # 20. Mocked-CUDA audit of _make_cuda_sdpa / _run_sdpa_with_gqa (positional mask, keyword attn_mask, is_causal, GQA, override)
    import contextlib as _cl
    sdpa_ctx_entries = []

    @_cl.contextmanager
    def fake_sdpa_kernel(backends, set_priority=False):
        sdpa_ctx_entries.append((list(backends), set_priority))
        yield

    # Large enough tensor to cross 1024 * 128 = 131072 elements (e.g. 2 * 4 * 256 * 64 = 131072)
    q_lg = torch.randn(2, 4, 256, 64, generator=gen, dtype=torch.bfloat16)
    k_lg = torch.randn(2, 4, 256, 64, generator=gen, dtype=torch.bfloat16)
    v_lg = torch.randn(2, 4, 256, 64, generator=gen, dtype=torch.bfloat16)
    m_lg = torch.zeros(2, 1, 256, 256, dtype=torch.bfloat16)
    cuda_sdpa_fast = cops._make_cuda_sdpa(fake_sdpa_kernel, p_def, {}, default_priority_applied=True)
    cuda_sdpa_override = cops._make_cuda_sdpa(fake_sdpa_kernel, p_def, {q_lg.device: p_cudnn}, default_priority_applied=True)
    with mock.patch.object(mm, "is_nvidia", return_value=True):
        o_kw_none = cuda_sdpa_fast(q_lg, k_lg, v_lg, attn_mask=None, dropout_p=0.0, is_causal=False)
        o_kw_mask = cuda_sdpa_fast(q_lg, k_lg, v_lg, attn_mask=m_lg, dropout_p=0.0, is_causal=False)
        o_pos_mask = cuda_sdpa_fast(q_lg, k_lg, v_lg, m_lg, 0.0, False)
        o_causal = cuda_sdpa_fast(q_lg, k_lg, v_lg, is_causal=True, scale=0.125)
        ctx_after_fast = len(sdpa_ctx_entries)
        o_ov = cuda_sdpa_override(q_lg, k_lg, v_lg, attn_mask=m_lg, dropout_p=0.0, is_causal=False)
        # GQA with mask when native CUDA backends say unsupported -> falls back to repeat_kv_for_gqa
        k_gqa = torch.randn(2, 2, 256, 64, generator=gen, dtype=torch.bfloat16)
        v_gqa = torch.randn(2, 2, 256, 64, generator=gen, dtype=torch.bfloat16)
        with mock.patch.object(torch.backends.cuda, "SDPAParams", side_effect=lambda *a: object()), \
             mock.patch.object(torch.backends.cuda, "can_use_flash_attention", return_value=False), \
             mock.patch.object(torch.backends.cuda, "can_use_cudnn_attention", return_value=False), \
             mock.patch.object(torch.backends.cuda, "can_use_efficient_attention", return_value=False):
            o_gqa = cuda_sdpa_fast(q_lg, k_gqa, v_gqa, attn_mask=m_lg, enable_gqa=True)
    ref_kw_mask = torch.nn.functional.scaled_dot_product_attention(q_lg, k_lg, v_lg, attn_mask=m_lg, dropout_p=0.0, is_causal=False)
    ref_causal = torch.nn.functional.scaled_dot_product_attention(q_lg, k_lg, v_lg, is_causal=True, scale=0.125)
    checks["CUDA _make_cuda_sdpa handles keyword attn_mask, positional mask, is_causal, GQA, zero-ctx fast path & overrides"] = (
        ctx_after_fast == 0
        and sdpa_ctx_entries == [(p_cudnn, True)]
        and o_kw_none.shape == q_lg.shape
        and torch.equal(o_kw_mask, ref_kw_mask)
        and torch.equal(o_pos_mask, ref_kw_mask)
        and torch.equal(o_ov, ref_kw_mask)
        and torch.equal(o_causal, ref_causal)
        and o_gqa.shape == q_lg.shape
    )

    # 21. Mocked-CUDA audit of attention_flash (scale=None, skip_reshape=True) & _attention_ck_reforge_containers (non-unit stride)
    fl_scales = []

    def spy_flash_scale(q_in, k_in, v_in, dropout_p=0.0, causal=False, softmax_scale=-1.0):
        fl_scales.append((softmax_scale, tuple(q_in.shape)))
        return q_in

    q_hnd_fl = torch.randn(1, 4, 16, 64, dtype=torch.bfloat16)
    with mock.patch.object(torch.Tensor, "device", new_callable=mock.PropertyMock, return_value=fake_cuda), \
         mock.patch.object(cattn, "flash_attn_wrapper", side_effect=spy_flash_scale):
        out_fl_s_none = cattn.attention_flash(q_hnd_fl, q_hnd_fl, q_hnd_fl, 4, skip_reshape=True, skip_output_reshape=True, scale=None)
        out_fl_s_val = cattn.attention_flash(q_hnd_fl, q_hnd_fl, q_hnd_fl, 4, skip_reshape=True, skip_output_reshape=False, scale=0.125)

    ck_c_strides = []

    def spy_ck_c(q, k, v, heads, **kw):
        qt, kt, vt = q.take(), k.take(), v.take()
        ck_c_strides.append((qt.stride(-1), kt.stride(-1), vt.stride(-1)))
        return qt

    fake_ck_inner = types.SimpleNamespace(container_function=spy_ck_c)
    non_unit = torch.randn(1, 4, 64, 16, dtype=torch.bfloat16).transpose(-1, -2)  # shape (1,4,16,64), stride(-1)==16
    with mock.patch.object(torch.Tensor, "device", new_callable=mock.PropertyMock, return_value=fake_cuda), \
         mock.patch.object(cattn, "get_attention_function", return_value=fake_ck_inner):
        attention_kernel.attention_ck_reforge.container_function(
            cattn.AttentionTensorContainer(non_unit),
            cattn.AttentionTensorContainer(non_unit),
            cattn.AttentionTensorContainer(non_unit),
            4, skip_reshape=True,
        )
    checks["CUDA attention_flash handles scale=None/float & skip_reshape=True; ck_reforge containers fix non-unit stride(-1)"] = (
        fl_scales == [(-1.0, (1, 16, 4, 64)), (0.125, (1, 16, 4, 64))]
        and out_fl_s_none.shape == (1, 4, 16, 64)
        and out_fl_s_val.shape == (1, 16, 4 * 64)
        and ck_c_strides == [(1, 1, 1)]
    )

    # 22. torch_compile P0 NVIDIA max_autotune_conv_backends=ATEN + HIP exclusion + P1 A/B env knobs + CPU cpp_wrapper dynamic custom_op smoke
    import contextlib as _cl2
    import io as _io2
    from modules_forge import args_parser as _ap

    _tc_env_keys = (
        "REFORGE_COMPILE_CONV_BACKENDS",
        "REFORGE_COMPILE_CPP_WRAPPER",
        "REFORGE_COMPILE_REALIZE_READS",
        "REFORGE_COMPILE_GEMM_BACKENDS",
    )

    def _tc_opts(*flags, env=None, cuda="13.4", hip=None):
        ca = _ap.parser.parse_known_args(list(flags))[0]
        clean = {k: v for k, v in os.environ.items() if k not in _tc_env_keys}
        if env:
            clean.update(env)
        with mock.patch.dict(os.environ, clean, clear=True), \
             mock.patch.object(torch.version, "cuda", cuda), \
             mock.patch.object(torch.version, "hip", hip), \
             _cl2.redirect_stdout(_io2.StringIO()):
            kw = torch_compile.compile_kwargs(ca, False)
        return kw["options"]

    o_nv_ma = _tc_opts("--torch-compile-mode", "max-autotune")
    o_hip_ma = _tc_opts("--torch-compile-mode", "max-autotune", cuda="13.4", hip="6.3")
    o_ab = _tc_opts(
        "--torch-compile-mode", "max-autotune",
        env={
            "REFORGE_COMPILE_CONV_BACKENDS": "ATEN",
            "REFORGE_COMPILE_CPP_WRAPPER": "1",
            "REFORGE_COMPILE_REALIZE_READS": "2",
            "REFORGE_COMPILE_GEMM_BACKENDS": "ATEN",
        },
    )

    @torch.library.custom_op("reforge_test_cppw::scale_custom", mutates_args=())
    def _scale_custom(x: torch.Tensor, scale: float = 0.5) -> torch.Tensor:
        return x * scale

    @_scale_custom.register_fake
    def _scale_custom_fake(x: torch.Tensor, scale: float = 0.5) -> torch.Tensor:
        return torch.empty_like(x)

    class _DynCustomMod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(16, 16)

        def forward(self, x):
            return _scale_custom(self.lin(x), 0.5) + x

    _dm = _DynCustomMod().eval()
    _x1 = torch.randn(2, 8, 16, generator=gen)
    _x2 = torch.randn(2, 12, 16, generator=gen)
    torch._dynamo.reset()
    with tempfile.TemporaryDirectory() as _icache, mock.patch.dict(os.environ, {"TORCHINDUCTOR_CACHE_DIR": _icache}):
        _cm = torch.compile(
            _dm,
            backend="inductor",
            options={
                "cpp_wrapper": True,
                "realize_reads_threshold": 2,
                "max_autotune_conv_backends": "ATEN",
                "max_autotune_gemm_backends": "ATEN",
            },
        )
        torch._dynamo.mark_dynamic(_x1, 1)
        with torch.no_grad():
            _y1 = _cm(_x1)
            _y2 = _cm(_x2)
            _r1 = _dm(_x1)
            _r2 = _dm(_x2)
    torch._dynamo.reset()
    checks["torch_compile P0 NVIDIA conv=ATEN, HIP exclusion, P1 A/B env knobs & CPU cpp_wrapper dynamic custom_op"] = (
        o_nv_ma.get("max_autotune_conv_backends") == "ATEN"
        and "cpp_wrapper" not in o_nv_ma
        and "realize_reads_threshold" not in o_nv_ma
        and "max_autotune_gemm_backends" not in o_nv_ma
        and "max_autotune_conv_backends" not in o_hip_ma
        and o_ab.get("max_autotune_conv_backends") == "ATEN"
        and o_ab.get("cpp_wrapper") is True
        and o_ab.get("realize_reads_threshold") == 2
        and o_ab.get("max_autotune_gemm_backends") == "ATEN"
        and torch.allclose(_y1, _r1, atol=1e-5, rtol=1e-5)
        and torch.allclose(_y2, _r2, atol=1e-5, rtol=1e-5)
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


def test_perf_attn_ops():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
