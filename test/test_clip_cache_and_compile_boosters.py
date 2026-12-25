"""CPU regression tests for fused Spectrum forecaster, comfy_kitchen FakeTensor guard,
EasyCache/ForecastCache inner-forward torch.compile, and CPU-backed CLIP token cache."""
import gc
import os
import subprocess
import sys
import tempfile
import threading
import types
import uuid
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
SPEC_EXT = ROOT / "extensions-builtin" / "sd_forge_spectrum"


def _stock_chebyshev_predict(forecaster, cnt: int, w: float) -> torch.Tensor:
    """Reference implementation matching the original GPU stack + cholesky_solve math."""
    device = forecaster.H_buf[-1].device
    H = torch.stack(forecaster.H_buf, dim=0).to(torch.float32)
    T = torch.tensor(forecaster.T_buf, dtype=torch.float32, device=device)
    X = forecaster._build_design(T)
    lamI = forecaster.lam * torch.eye(forecaster.M + 1, device=device)
    XtX = X.T @ X + lamI
    try:
        L = torch.linalg.cholesky(XtX)
    except RuntimeError:
        jitter = 1e-5 * XtX.diag().mean()
        L = torch.linalg.cholesky(XtX + jitter * torch.eye(forecaster.M + 1, device=device))
    coef = torch.cholesky_solve(X.T @ H, L)
    tau_star = torch.tensor([forecaster._taus(cnt)], dtype=torch.float32, device=device)
    pred_cheb = (forecaster._build_design(tau_star) @ coef).squeeze(0)
    if len(forecaster.H_buf) >= 2:
        h_i = forecaster.H_buf[-1].to(torch.float32)
        h_im1 = forecaster.H_buf[-2].to(torch.float32)
        dt_last = forecaster.time_buf[-1] - forecaster.time_buf[-2]
        k = (cnt - forecaster.time_buf[-1]) / dt_last if dt_last > 1e-8 else 1.0
        h_taylor = h_i + k * (h_i - h_im1)
    else:
        h_taylor = forecaster.H_buf[-1].to(torch.float32)
    return ((1 - w) * h_taylor + w * pred_cheb).to(forecaster.dtype).view(forecaster.shape)


def check_spectrum_fused():
    from lib_spectrum.forecaster import FastChebyshevForecaster

    torch.manual_seed(123)
    # 1. Exact parity across K=1..10 (including K > 8 fallback), bf16 and fp32, and no in-place mutation of H_buf
    for m, lam, dtype in ((4, 0.5, torch.float32), (6, 0.5, torch.bfloat16), (8, 0.25, torch.float32), (6, 0.0, torch.float32)):
        fit = FastChebyshevForecaster(m=m, lam=lam, steps=20)
        snapshots = []
        for step in range(1, min(fit.K + 2, 11)):
            h = torch.randn(1, 4, 8, 8, dtype=dtype) * (1.0 + 0.05 * step)
            fit.update(step, h)
            snapshots.append(fit.H_buf[-1].clone())
            got = fit.predict(step + 1, w=0.35)
            ref = _stock_chebyshev_predict(fit, step + 1, w=0.35)
            assert got.dtype == dtype and got.shape == h.shape
            assert torch.isfinite(got).all()
            if lam > 0.0:
                atol = 2e-2 if dtype == torch.bfloat16 else 1e-4
                torch.testing.assert_close(got, ref, atol=atol, rtol=1e-3)
            # H_buf entries must never be mutated in place
            for orig, cur in zip(snapshots[-len(fit.H_buf):], fit.H_buf):
                assert torch.equal(orig, cur)
    print("PASS spectrum scalar-weight Chebyshev+Taylor parity, K>8 fallback, singular lam=0, and H_buf immutability")


def check_comfy_kitchen_fake_tensor_guard():
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
    from modules_forge import torch_compile

    # Synthetic stand-in matching comfy_kitchen.backends.cuda._empty_cuda_tensor contract
    fake_cache: dict[tuple, torch.Tensor] = {}

    def raw_empty_cuda_tensor(dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (dev.type, dev.index, dtype)
        empty = fake_cache.get(key)
        if empty is None:
            empty = torch.empty(0, dtype=dtype, device=dev)
            fake_cache[key] = empty
        return empty

    stub_mod = types.SimpleNamespace(
        _empty_cuda_tensor=raw_empty_cuda_tensor,
        _empty_cuda_tensors=fake_cache,
    )
    dev = torch.device("cpu")

    # Confirm the unguarded behavior really caches a FakeTensor!
    with FakeTensorMode():
        poisoned = stub_mod._empty_cuda_tensor(dev, torch.bfloat16)
        assert isinstance(poisoned, FakeTensor)
    assert isinstance(fake_cache[(dev.type, dev.index, torch.bfloat16)], FakeTensor)

    # Install guard: must evict pre-existing FakeTensor and prevent future FakeTensor caching
    import comfy_kitchen.backends as ck_backends
    with mock.patch.dict(sys.modules, {"comfy_kitchen.backends.cuda": stub_mod}), \
         mock.patch.object(ck_backends, "cuda", stub_mod, create=True):
        assert torch_compile.install_comfy_kitchen_empty_tensor_guard(device=dev) is True
        assert (dev.type, dev.index, torch.bfloat16) not in fake_cache

        # Calling inside FakeTensorMode returns a FakeTensor without caching it
        with FakeTensorMode():
            t_fake = stub_mod._empty_cuda_tensor(dev, torch.float16)
            assert isinstance(t_fake, FakeTensor)
        assert (dev.type, dev.index, torch.float16) not in fake_cache

        # Subsequent eager call allocates and caches a real tensor
        t_real_1 = stub_mod._empty_cuda_tensor(dev, torch.float16)
        t_real_2 = stub_mod._empty_cuda_tensor(dev, torch.float16)
        assert not isinstance(t_real_1, FakeTensor)
        assert t_real_1 is t_real_2
        assert fake_cache[(dev.type, dev.index, torch.float16)] is t_real_1

        # Idempotent second install does not double-wrap
        wrapped_fn = stub_mod._empty_cuda_tensor
        assert torch_compile.install_comfy_kitchen_empty_tensor_guard(device=dev) is True
        assert stub_mod._empty_cuda_tensor is wrapped_fn

    print("PASS comfy_kitchen._empty_cuda_tensor FakeTensor eviction, non-poisoning, and idempotency")


def check_easycache_compile_inner_forward():
    import comfy.ldm.modules.attention as comfy_attn
    import comfy.ldm.moss_image.model as moss_mod
    import comfy.ops
    import comfy.patcher_extension
    from comfy.ldm.moss_image.model import MOSSImage
    from modules_forge import torch_compile
    from modules_forge.comfy_recipes import easycache as ec

    torch.manual_seed(7)
    m = MOSSImage(
        dim=64, ffn_dim=128, num_heads=4, num_layers=1, text_dim=32,
        latent_channels=16, dtype=torch.float32, device="cpu", operations=comfy.ops.disable_weight_init,
    )
    for param in m.parameters():
        torch.nn.init.normal_(param, std=0.05)

    x = torch.randn(1, 16, 4, 6)
    t = torch.tensor([0.55])
    ctx = torch.randn(1, 7, 32)
    sigmas = torch.tensor([0.55])

    # Use pytorch SDPA (sub_quad is explicitly unsupported under compile) so the model compiles to 1 graph.
    with mock.patch.object(comfy_attn, "optimized_attention", comfy_attn.attention_pytorch), \
         mock.patch.object(moss_mod, "optimized_attention", comfy_attn.attention_pytorch):
        # Reference eager EasyCache outputs
        holder_ref = ec.EasyCacheHolder(2.5, 0.0, 1.0, 8, False, False, output_channels=16)
        holder_ref.start_t = 1.0
        holder_ref.end_t = 0.0
        topts_ref = {
            "easycache": holder_ref,
            "sigmas": sigmas,
            "uuids": ["u1"],
            "wrappers": {comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL: {"easycache": [ec.easycache_forward_wrapper]}},
        }
        with torch.no_grad():
            ref1 = m(x, t, ctx, transformer_options=topts_ref)
            ref2 = m(x * 0.99, t * 0.9, ctx, transformer_options=topts_ref)
            ref3 = m(x * 0.985, t * 0.85, ctx, transformer_options=topts_ref)
        assert holder_ref.total_steps_skipped == 1

        # CompiledApplyModel with counting backend: inner _forward compiles to 1 graph, EasyCache stays eager!
        torch._dynamo.reset()
        compile_cnt = [0]

        def counting_backend(gm, example_inputs):
            compile_cnt[0] += 1
            return gm.forward

        outer_compiled = torch.compile(m, backend=counting_backend)
        apply_wrapper = torch_compile.CompiledApplyModel(
            outer_compiled,
            cudagraphs=False,
            mode="default",
            static=True,
            source_model=m,
            compile_kwargs={"backend": counting_backend, "dynamic": False, "options": {"guard_filter_fn": torch_compile.skip_step_guards}},
            family=None,
        )

        class DummyBase:
            diffusion_model = m
            model_lowvram = False
            current_patcher = None

        base_obj = DummyBase()

        def base_exec(x_in, t_in, c_concat, c_crossattn, control, topts, **kw):
            return base_obj.diffusion_model(x_in, t_in, c_crossattn, transformer_options=topts)

        def run_apply(x_in, t_in, topts):
            return comfy.patcher_extension.WrapperExecutor.new_class_executor(
                base_exec, base_obj, [apply_wrapper]
            ).execute(x_in, t_in, None, ctx, None, topts)

        holder_cmp = ec.EasyCacheHolder(2.5, 0.0, 1.0, 8, False, False, output_channels=16)
        holder_cmp.start_t = 1.0
        holder_cmp.end_t = 0.0
        topts_cmp = {
            "easycache": holder_cmp,
            "sigmas": sigmas,
            "uuids": ["u1"],
            "wrappers": {comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL: {"easycache": [ec.easycache_forward_wrapper]}},
        }
        with torch.no_grad():
            c1 = run_apply(x, t, topts_cmp)
            g1 = compile_cnt[0]
            c2 = run_apply(x * 0.99, t * 0.9, topts_cmp)
            g2 = compile_cnt[0]
            c3 = run_apply(x * 0.985, t * 0.85, topts_cmp)
            g3 = compile_cnt[0]

        assert g1 == 1 and g2 == 1 and g3 == 1, f"expected single compiled graph (1->1->1), got {g1}->{g2}->{g3}"
        assert holder_cmp.total_steps_skipped == 1
        assert apply_wrapper.compiled_calls == 3
        assert "_forward" not in m.__dict__ and "_forward" not in m._modules
        torch.testing.assert_close(c1, ref1)
        torch.testing.assert_close(c2, ref2)
        torch.testing.assert_close(c3, ref3)

    # Also verify fallback for a model WITHOUT _forward uses non-recursive disable (keeps inner compiled!)
    inner_compiling = []

    class NoInnerModel(torch.nn.Module):
        def forward(self, x_in, t_in, ctx_in, transformer_options={}):
            def leaf(x_a, t_a, c_a, topts_a):
                inner_compiling.append(torch.compiler.is_compiling())
                return x_a * 2.0
            return comfy.patcher_extension.WrapperExecutor.new_class_executor(
                leaf,
                self,
                comfy.patcher_extension.get_all_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, transformer_options),
            ).execute(x_in, t_in, ctx_in, transformer_options)

    torch._dynamo.reset()
    no_inner = NoInnerModel()
    fallback_wrapper = torch_compile.CompiledApplyModel(
        torch.compile(no_inner, backend="eager"),
        cudagraphs=False,
        mode="default",
        static=True,
        source_model=no_inner,
        compile_kwargs={"backend": "eager", "dynamic": False},
    )
    base2 = types.SimpleNamespace(diffusion_model=no_inner, model_lowvram=False, current_patcher=None)
    exec2 = comfy.patcher_extension.WrapperExecutor.new_class_executor(
        lambda x_in, t_in, cc, cx, ctrl, topts, **kw: base2.diffusion_model(x_in, t_in, cx, transformer_options=topts),
        base2,
        [fallback_wrapper],
    )
    h2 = ec.EasyCacheHolder(2.5, 0.0, 1.0, 8, False, False, output_channels=4)
    h2.start_t = 1.0
    h2.end_t = 0.0
    t2 = {
        "easycache": h2,
        "sigmas": torch.tensor([0.55]),
        "uuids": ["u1"],
        "wrappers": {comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL: {"easycache": [ec.easycache_forward_wrapper]}},
    }
    with torch.no_grad():
        y2 = exec2.execute(torch.ones(1, 4, 8, 8), t, None, ctx, None, t2)
    assert inner_compiling == [True], f"fallback must keep inner compiled (recursive=False), got {inner_compiling}"
    torch.testing.assert_close(y2, torch.full((1, 4, 8, 8), 2.0))
    print("PASS EasyCache inner-_forward compile (zero recompiles, clean restore) + recursive=False fallback")


def check_clip_token_cache():
    import comfy.sd as comfy_sd
    from modules import shared
    from modules_forge import clip_cache, native_pipeline

    assert clip_cache.install() is True
    clip_cache.clear()

    class DummyCondModel:
        def __init__(self, bias=0.0):
            self.bias = bias
            self.calls = 0
            self.clip_options = {}

        def reset_clip_options(self):
            self.clip_options = {}

        def set_clip_options(self, opts):
            self.clip_options.update(opts)

        def encode_token_weights(self, tokens):
            self.calls += 1
            base = float(tokens["g"][0][0][0]) if isinstance(tokens["g"][0][0][0], int) else 99.0
            layer = float(self.clip_options.get("layer") or 0)
            proj = 0.5 if self.clip_options.get("projected_pooled") is False else 1.0
            val = base + self.bias + layer * 0.1 + proj
            cond = torch.full((1, 4, 8), val, dtype=torch.float32)
            pooled = torch.full((1, 8), val * 2.0, dtype=torch.float32)
            return cond, pooled, {"attention_mask": torch.ones((1, 4), dtype=torch.int64)}

    class DummyPatcher:
        def __init__(self):
            self.load_device = torch.device("cpu")
            self.patches_uuid = uuid.uuid4()
            self.patches = {}
            self.forced_hooks = None
            self.hook_patches = {}
            self.injections = {}
            self.weight_wrapper_patches = {}
            self.object_patches = {"manual_cast_dtype": torch.float32}

    def make_clip(cond_model, patcher=None):
        c = comfy_sd.CLIP(no_init=True)
        c.cond_stage_model = cond_model
        c.patcher = patcher or DummyPatcher()
        c.layer_idx = None
        c.apply_hooks_to_conds = None
        c.load_model = lambda tokens=None: None
        return c

    m1 = DummyCondModel(bias=1.0)
    c1 = make_clip(m1)
    tok_pos = {"g": [[(10, 1.0), (20, 1.2)]]}
    tok_neg = {"g": [[(5, 1.0)]]}

    # 1. Hit on repeated encode_from_tokens, distinct return_pooled / return_dict / layer_idx, and mutation isolation
    with torch.inference_mode():
        out1 = c1.encode_from_tokens(tok_neg, return_pooled=True, return_dict=True)
    out2 = c1.encode_from_tokens(tok_neg, return_pooled=True, return_dict=True)
    assert m1.calls == 1
    assert torch.equal(out1["cond"], out2["cond"]) and torch.equal(out1["pooled_output"], out2["pooled_output"])
    assert not out2["cond"].is_inference(), "cached snapshot must not leak inference tensor state"
    out2["cond"].fill_(999.0)
    out3 = c1.encode_from_tokens(tok_neg, return_pooled=True, return_dict=True)
    assert m1.calls == 1 and torch.equal(out3["cond"], out1["cond"]), "caller mutation must not corrupt cache"

    # unprojected vs True vs False
    out_unproj = c1.encode_from_tokens(tok_neg, return_pooled="unprojected", return_dict=True)
    assert m1.calls == 2 and not torch.equal(out_unproj["cond"], out1["cond"])
    c1.layer_idx = -2
    out_layer = c1.encode_from_tokens(tok_neg, return_pooled=True, return_dict=True)
    assert m1.calls == 3 and not torch.equal(out_layer["cond"], out1["cond"])
    c1.layer_idx = None

    # 2. LoRA / patcher changes invalidate cleanly (patches_uuid, injections, hooks, extra object_patches)
    c1.patcher.patches_uuid = uuid.uuid4()
    c1.patcher.patches = {"k": [(1.0,)]}
    c1.encode_from_tokens(tok_neg, return_pooled=True, return_dict=True)
    assert m1.calls == 4

    c1.patcher.injections = {"bypass_lora": [object()]}
    c1.encode_from_tokens(tok_neg, return_pooled=True, return_dict=True)
    c1.encode_from_tokens(tok_neg, return_pooled=True, return_dict=True)
    assert m1.calls == 6, "bypass LoRA injections must bypass cache"
    c1.patcher.injections = {}

    c1.patcher.forced_hooks = object()
    c1.encode_from_tokens(tok_neg, return_pooled=True, return_dict=True)
    assert m1.calls == 7, "forced_hooks must bypass cache"
    c1.patcher.forced_hooks = None

    # 3. Non-primitive tokens (TI tensor embedding / vision) bypass cleanly
    tok_ti = {"g": [[(torch.randn(1, 8), 1.0)]]}
    c1.encode_from_tokens(tok_ti, return_pooled=True, return_dict=True)
    c1.encode_from_tokens(tok_ti, return_pooled=True, return_dict=True)
    assert m1.calls == 9, "tensor tokens (TI / vision) must bypass cache"

    # 4. Respects shared.opts.persistent_cond_cache=False
    with mock.patch.dict(shared.opts.data, {"persistent_cond_cache": False}):
        c1.encode_from_tokens(tok_pos, return_pooled=True, return_dict=True)
        c1.encode_from_tokens(tok_pos, return_pooled=True, return_dict=True)
    assert m1.calls == 11, "persistent_cond_cache=False must disable cache"

    # 5. native_pipeline.clear_cond_cache() clears clip_cache too
    c1.encode_from_tokens(tok_pos, return_pooled=True, return_dict=True)
    assert clip_cache.stats()["entries"] > 0
    native_pipeline.clear_cond_cache()
    assert clip_cache.stats()["entries"] == 0

    # 6. Weakref GC purge prevents id() ABA collision across unloaded models
    m_temp = DummyCondModel(bias=50.0)
    c_temp = make_clip(m_temp)
    c_temp.encode_from_tokens(tok_pos, return_pooled=True, return_dict=True)
    assert clip_cache.stats()["entries"] == 1
    del c_temp, m_temp
    gc.collect()
    assert clip_cache.stats()["entries"] == 0, "GC of cond_stage_model must purge its cache entries"

    # 7. Concurrent thread safety smoke test
    errors = []

    def worker(idx):
        try:
            tok = {"g": [[(idx % 5, 1.0)]]}
            for _ in range(10):
                res = c1.encode_from_tokens(tok, return_pooled=True, return_dict=True)
                assert res["cond"].shape == (1, 4, 8)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors, f"concurrent clip_cache errors: {errors}"
    clip_cache.clear()
    print("PASS clip_cache hits, mutation/inference isolation, LoRA/hook/TI bypass, persistent_cond_cache, GC purge, and thread safety")


def test_clip_cache_and_compile_boosters():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0 and proc.stdout.strip().splitlines()[-1:] == ["OK"], proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path[:0] = [str(ROOT), str(SPEC_EXT), str(SPEC_EXT / "scripts")]
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [str(ROOT / "launch.py"), "--always-cpu", "--skip-prepare-environment", "--no-download-sd-model", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        import modules.processing  # noqa: F401
        check_spectrum_fused()
        check_comfy_kitchen_fake_tensor_guard()
        check_easycache_compile_inner_forward()
        check_clip_token_cache()
        print("OK")
