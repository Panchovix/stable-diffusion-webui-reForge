import importlib
import os
import subprocess
import sys
import tempfile

import torch
import torchdiffeq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks():
    from modules_forge import samplers_extra

    sigmas = torch.tensor([10.0, 6.0, 3.0, 1.0, 0.0], dtype=torch.float32)
    expected_steps = len(sigmas) - 1

    # Linear denoised prediction distinct from noisy y: denoised = 0.5 * y - 1.0
    def toy_model(y, sigma):
        return 0.5 * y - 1.0

    def direct_ode(solver, x):
        t = sigmas if solver in samplers_extra.FIXED_SOLVERS else torch.stack([sigmas.max(), sigmas.min()])
        out = torch.empty_like(x)
        def fn(ti, yi):
            if ti <= 1e-5:
                return torch.zeros_like(yi)
            return (yi - toy_model(yi.unsqueeze(0), ti.unsqueeze(0)).squeeze(0)) / ti
        for i in range(x.shape[0]):
            out[i] = torchdiffeq.odeint(
                fn,
                x[i],
                t,
                rtol=1e-4,
                atol=1e-4,
                method=solver,
                options={
                    "min_step": 1e-5,
                    "max_num_steps": 100,
                    "dtype": torch.float32 if torch.backends.mps.is_available() else torch.float64,
                },
            )[-1]
        return out

    checks = {}
    for solver in ("bosh3", "rk4"):
        for batch_size in (1, 2):
            torch.manual_seed(42 + batch_size)
            x = torch.randn(batch_size, 4, 4, 4)
            events = []
            model_outputs = []

            def tracked_model(y, sigma):
                out = toy_model(y, sigma)
                model_outputs.append(out.detach().clone())
                return out

            sampler = samplers_extra.ODESampler(solver=solver, rtol=1e-4, atol=1e-4, max_steps=100)
            samples = sampler(tracked_model, x, sigmas, callback=events.append, disable=True)
            ref = direct_ode(solver, x)

            indices = [e["i"] for e in events]
            denoised_ok = all(
                any(torch.equal(e["denoised"], m) for m in model_outputs)
                and not torch.allclose(e["denoised"], e["x"])
                for e in events
            )
            checks[f"{solver} batch={batch_size}: exact step count, denoised preview, and bit-identical output"] = (
                indices == list(range(expected_steps))
                and denoised_ok
                and torch.equal(samples, ref)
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


def test_ode_progress():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
