import importlib
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

try:
    import pytest
except ImportError:
    pytest = types.SimpleNamespace(mark=types.SimpleNamespace(parametrize=lambda *a, **kw: (lambda fn: fn)))

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules import torch_utils  # noqa: E402


@pytest.mark.parametrize("wrapped", [True, False])
def test_get_param(wrapped):
    mod = torch.nn.Linear(1, 1)
    cpu = torch.device("cpu")
    mod.to(dtype=torch.float16, device=cpu)
    if wrapped:
        # more or less how spandrel wraps a thing
        mod = types.SimpleNamespace(model=mod)
    p = torch_utils.get_param(mod)
    assert p.dtype == torch.float16
    assert p.device == cpu


def nv_rng_checks():
    from comfy.k_diffusion.sampling import BatchedBrownianTree
    from modules import rng, shared

    def draw(seed):
        x = rng.randn(seed=seed, shape=(1, 4, 8, 8))
        tree = BatchedBrownianTree(x, torch.tensor(0.1), torch.tensor(10.0), seed=None)
        sample = tree(torch.tensor(0.5), torch.tensor(1.0))
        extra = torch.rand(4)
        return x, sample, extra

    with mock.patch.dict(shared.opts.data, {"randn_source": "NV"}):
        x1, s1, r1 = draw(777)
        x2, s2, r2 = draw(777)
        x3, s3, r3 = draw(778)

    return {
        "randn with NV source seeds global torch RNG alongside Philox for BatchedBrownianTree and torch.rand": (
            torch.equal(x1, x2)
            and torch.equal(s1, s2)
            and torch.equal(r1, r2)
            and not torch.equal(x1, x3)
            and not torch.equal(s1, s3)
            and not torch.equal(r1, r3)
        )
    }


def main():
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = nv_rng_checks()
        test_get_param(True)
        test_get_param(False)
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_nv_randn_seeds_global_torch_rng():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
