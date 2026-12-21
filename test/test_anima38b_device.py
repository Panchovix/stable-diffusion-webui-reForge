import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _FakeNativeAdapter(object):
    pass


def run_checks():
    import torch
    import torch.nn as nn
    import comfy.ops
    from modules_forge import anima38b

    checks = {}

    # 1. install_v2_hooks -> instance_extra_conds moves cross_attn to kwargs["device"]
    moved_devices = []

    class TrackingTensor:
        def __init__(self, t):
            self._t = t

        def to(self, *args, **kwargs):
            dev = kwargs.get("device") if "device" in kwargs else (args[0] if args else None)
            moved_devices.append(str(dev))
            return self._t

    class DummyBaseModel:
        def extra_conds(self, **kwargs):
            return {"orig": True}

    class DummyPatcher:
        def __init__(self):
            self.model = DummyBaseModel()
            self.wrappers = {}
            self.callbacks = {}

        def get_wrappers(self, kind, key):
            return self.wrappers.get(kind, {}).get(key, [])

        def add_callback_with_key(self, kind, key, fn):
            self.callbacks.setdefault(kind, {})[key] = fn

    patcher = DummyPatcher()
    anima38b.install_v2_hooks(patcher)
    with mock.patch("comfy.model_base.BaseModel.extra_conds", return_value={}):
        conds = patcher.model.extra_conds(
            anima_v2_run=7,
            cross_attn=TrackingTensor(torch.zeros(1, 4, 16)),
            device=torch.device("cpu"),
            t5xxl_ids=torch.zeros(1, 4, dtype=torch.long),
            anima_v2_semantic_states=[torch.zeros(1, 4, 8)],
            anima_v2_semantic_mask=torch.ones(1, 4, dtype=torch.long),
        )
    checks["instance_extra_conds moves c_crossattn to kwargs['device'] alongside semantic tensors"] = (
        moved_devices == ["cpu"]
        and "c_crossattn" in conds
        and torch.is_tensor(conds["c_crossattn"].cond)
    )

    # 2. _V2AdapterRun.apply uses target_device + resident non-casting weight dtype
    seen_apply = {}

    class StrictLinearAdapter(nn.Module):
        def __init__(self, weight_dtype):
            super().__init__()
            self.semantic_resampler = nn.Module()
            lin = comfy.ops.disable_weight_init.Linear(8, 8, bias=False, dtype=weight_dtype)
            lin.weight = nn.Parameter(torch.ones(8, 8, dtype=weight_dtype), requires_grad=False)
            self.semantic_resampler.time_mlp = nn.Sequential(lin)
            self._anima_v2_model_managed = True

        def forward(self, source, target_ids, states, semantic_source_mask=None, timesteps=None, include_inserted_blocks=True):
            seen_apply["source_dtype"] = source.dtype
            seen_apply["source_device"] = source.device
            seen_apply["ids_device"] = target_ids.device
            seen_apply["state_dtype"] = states[0].dtype
            seen_apply["state_device"] = states[0].device
            seen_apply["mask_device"] = semantic_source_mask.device
            seen_apply["t_device"] = timesteps.device
            # Exercise non-casting disable_weight_init Linear directly
            out = self.semantic_resampler.time_mlp(source)
            return out

    class StrictNativeAdapter(nn.Module):
        def __init__(self, weight_dtype):
            super().__init__()
            self.embed = nn.Embedding(16, 8, dtype=weight_dtype)

    native_fp16 = StrictNativeAdapter(torch.float16)
    adapter_fp16 = StrictLinearAdapter(torch.float16)
    run_fp16 = anima38b._V2AdapterRun(adapter=adapter_fp16, native_adapter=native_fp16, strength=1.0, name="v2")
    out_fp16 = run_fp16.apply(
        torch.ones(2, 4, 8, dtype=torch.bfloat16),
        torch.zeros(2, 4, dtype=torch.long),
        [torch.ones(2, 4, 8, dtype=torch.bfloat16)],
        torch.ones(2, 4, dtype=torch.long),
        None,
        torch.tensor([500.0, 500.0]),
        model_adapter=adapter_fp16,
        model_native_adapter=native_fp16,
        target_device=torch.device("cpu"),
        target_dtype=torch.bfloat16,
    )
    checks["_V2AdapterRun.apply respects resident non-casting weight dtype (disable_weight_init) and target_device"] = (
        seen_apply.get("source_dtype") == torch.float16
        and seen_apply.get("state_dtype") == torch.float16
        and seen_apply.get("source_device") == torch.device("cpu")
        and seen_apply.get("t_device") == torch.device("cpu")
        and out_fp16.shape == (2, 512, 8)
        and out_fp16.dtype == torch.bfloat16
        and bool(torch.isfinite(out_fp16).all().item())
    )

    # 3. _v2_apply_model_wrapper forwards x.device and get_dtype_inference() in both single-run and multi-run batches
    forwarded_calls = []

    class SpyRun:
        def __init__(self, tag):
            self.tag = tag

        def apply(self, context, target_ids, semantic_states, semantic_mask, target_weights, timesteps, *, model_adapter=None, model_native_adapter=None, target_device=None, target_dtype=None):
            forwarded_calls.append((self.tag, context.shape[0], target_device, target_dtype))
            return torch.ones(context.shape[0], 512, context.shape[-1], dtype=context.dtype)

    rid1 = anima38b._register_v2_run(SpyRun("r1"))
    rid2 = anima38b._register_v2_run(SpyRun("r2"))

    class DummySampling:
        def timestep(self, t):
            return t

    class DummyExec:
        def __init__(self, infer_dtype):
            self.class_obj = types.SimpleNamespace(
                diffusion_model=types.SimpleNamespace(anima_v2_connector=adapter_fp16, llm_adapter=native_fp16),
                model_sampling=DummySampling(),
                get_dtype_inference=lambda: infer_dtype,
            )
            self.seen_crossattn = None

        def __call__(self, x, t, c_concat, c_crossattn, control, transformer_options, **kwargs):
            self.seen_crossattn = c_crossattn
            return c_crossattn

    fake_dev = torch.device("meta")
    x_meta = torch.empty((2, 4, 8, 8), device=fake_dev)
    t_cpu = torch.tensor([1.0, 1.0])
    c_cpu = torch.ones((2, 6, 8), dtype=torch.bfloat16)

    # Single-run batch
    ex1 = DummyExec(torch.float16)
    anima38b._v2_apply_model_wrapper(
        ex1,
        x_meta,
        t_cpu,
        c_crossattn=c_cpu,
        anima_v2_run=torch.tensor([[rid1], [rid1]]),
        t5xxl_ids=torch.zeros((2, 6), dtype=torch.long),
        anima_v2_semantic_0=torch.zeros((2, 6, 8)),
        anima_v2_semantic_mask=torch.ones((2, 6), dtype=torch.long),
    )

    # Multi-run batch (CFG positive + negative with distinct runs)
    ex2 = DummyExec(torch.bfloat16)
    anima38b._v2_apply_model_wrapper(
        ex2,
        x_meta,
        t_cpu,
        c_crossattn=c_cpu,
        anima_v2_run=torch.tensor([[rid1], [rid2]]),
        t5xxl_ids=torch.zeros((2, 6), dtype=torch.long),
        anima_v2_semantic_0=torch.zeros((2, 6, 8)),
        anima_v2_semantic_mask=torch.ones((2, 6), dtype=torch.long),
    )

    checks["_v2_apply_model_wrapper forwards x.device and get_dtype_inference() in single-run and multi-run CFG"] = (
        forwarded_calls == [
            ("r1", 2, fake_dev, torch.float16),
            ("r1", 1, fake_dev, torch.bfloat16),
            ("r2", 1, fake_dev, torch.bfloat16),
        ]
        and ex1.seen_crossattn.shape == (2, 512, 8)
        and ex2.seen_crossattn.shape == (2, 512, 8)
    )

    # 4. When context is on cpu and target_device is None, fallback uses _native_adapter_device when non-cpu/non-meta,
    #    and ignores meta devices.
    seen_fallback_devices = []

    class FakeCudaTensor:
        def __init__(self, shape=(1, 4, 8), dtype=torch.bfloat16, dev="cpu"):
            self.shape = shape
            self.dtype = dtype
            self.device = torch.device(dev)

        def to(self, *args, **kwargs):
            dev = kwargs.get("device") if "device" in kwargs else (args[0] if args else self.device)
            seen_fallback_devices.append(str(dev))
            return torch.ones(self.shape, dtype=kwargs.get("dtype") or self.dtype)

    class DeviceCaptureAdapter(nn.Module):
        def __init__(self):
            super().__init__()
            self._anima_v2_model_managed = True

        def forward(self, source, target_ids, states, semantic_source_mask=None, timesteps=None, include_inserted_blocks=True):
            return torch.ones((1, 4, 8), dtype=torch.bfloat16)

    fake_cuda = types.SimpleNamespace(type="cuda", index=0)
    with mock.patch.object(anima38b, "_native_adapter_device", return_value=fake_cuda), \
         mock.patch.object(anima38b, "_pad_context", side_effect=lambda x: FakeCudaTensor(x.shape, x.dtype, "cpu")):
        cap_run = anima38b._V2AdapterRun(adapter=DeviceCaptureAdapter(), native_adapter=native_fp16, strength=1.0, name="cap")
        cap_run.apply(
            FakeCudaTensor((1, 4, 8), torch.bfloat16, "cpu"),
            FakeCudaTensor((1, 4), torch.long, "cpu"),
            [FakeCudaTensor((1, 4, 8), torch.bfloat16, "cpu")],
            None,
            None,
            FakeCudaTensor((1,), torch.float32, "cpu"),
            model_adapter=DeviceCaptureAdapter(),
            model_native_adapter=native_fp16,
            target_device=None,
        )
    # Also verify meta device is NOT picked as fallback
    with mock.patch.object(anima38b, "_native_adapter_device", return_value=torch.device("meta")):
        meta_out = anima38b._V2AdapterRun(adapter=DeviceCaptureAdapter(), native_adapter=native_fp16, strength=1.0, name="meta").apply(
            torch.ones(1, 4, 8, dtype=torch.bfloat16),
            torch.zeros(1, 4, dtype=torch.long),
            [torch.ones(1, 4, 8, dtype=torch.bfloat16)],
            None,
            None,
            torch.tensor([100.0]),
            model_adapter=DeviceCaptureAdapter(),
            model_native_adapter=native_fp16,
            target_device=None,
        )
    checks["_V2AdapterRun.apply falls back to non-cpu/non-meta _native_adapter_device and ignores meta"] = (
        len(seen_fallback_devices) == 5
        and all(d == str(fake_cuda) for d in seen_fallback_devices)
        and meta_out.device == torch.device("cpu")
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


def test_anima38b_device():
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
