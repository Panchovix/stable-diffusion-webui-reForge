"""The DPM++ 2M, 2M SDE and 3M SDE loops read the schedule from the CPU on CUDA instead of waiting for the GPU
at every step: same decisions, same noise, and the CPU stays one step ahead at most."""
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks():
    import torch
    from k_diff.k_diffusion import sampling
    from modules.prompt_parser import DictWithShape

    x = torch.zeros(2, 4, 8, 8)
    sigmas = sampling.get_sigmas_karras(8, 0.03, 14.6)
    steps = range(len(sigmas) - 1)
    on_cuda = types.SimpleNamespace(device=types.SimpleNamespace(type="cuda"))

    def brownian(cls=sampling.BrownianTreeNoiseSampler, **kwargs):
        return cls(x, sigmas[sigmas > 0].min(), sigmas.max(), seed=[1, 2], **kwargs)

    def same_noise(noise_sampler, reference):
        sync = sampling.StepSync(on_cuda, sigmas, noise_sampler)
        return sync, all(torch.equal(sync.noise(i), reference(sigmas[i], sigmas[i + 1])) for i in steps if sigmas[i + 1] > 0)

    class Doubled(sampling.BrownianTreeNoiseSampler):
        def __call__(self, sigma, sigma_next):
            return super().__call__(sigma, sigma_next) * 2

    plain, plain_ok = same_noise(brownian(), brownian())
    _, transform_ok = same_noise(brownian(transform=torch.sqrt), brownian(transform=torch.sqrt))
    subclass, subclass_ok = same_noise(brownian(Doubled), brownian(Doubled))

    def scalar_time(sigma):
        if sigma <= 0:
            raise ValueError("Brownian time requires a positive sigma")
        return -sigma.log()

    scalar, scalar_ok = same_noise(brownian(transform=scalar_time), brownian(transform=scalar_time))

    order = []

    class Event:
        def __init__(self):
            self.number = len([entry for entry in order if entry[0] == "record"])

        def record(self):
            order.append(("record", self.number))

        def synchronize(self):
            order.append(("wait", self.number))

    with mock.patch.object(torch.cuda, "Event", Event):
        for _ in range(3):
            plain.step_done()
        recorded = list(order)
        sampling.StepSync(x, sigmas).step_done()

    cond = DictWithShape({"crossattn": torch.arange(24.).reshape(4, 2, 3), "vector": torch.arange(8.).reshape(4, 2)})
    cond._orig_seq_lens = [5, 6, 7, 8]

    def same_rows(item):
        out = cond.advanced_indexing(item)
        return all(torch.equal(out[k], cond[k][item]) for k in cond) and out._orig_seq_lens == [cond._orig_seq_lens[i] for i in item]

    def preserves_indexing():
        selected = cond.advanced_indexing([1, 2])
        previous = cond["vector"].clone()
        selected["vector"].zero_()
        two = DictWithShape({"vector": previous[:2]})
        mask = [False, True]
        if not torch.equal(previous, cond["vector"]) or not torch.equal(two.advanced_indexing(mask)["vector"], previous[:2][mask]):
            return False
        try:
            cond.advanced_indexing([3, 4])
        except IndexError:
            return True
        return False

    return {
        "custom transforms only receive scalar noise times": scalar.tree is None and scalar_ok,
        "cond rows preserve mask, bounds and independent storage": preserves_indexing(),
        "the last step is the one that ends at sigma 0": [bool(plain.is_last(i)) for i in steps] == [bool(sigmas[i + 1] == 0) for i in steps],
        "Brownian noise is bit identical, with and without a transform": plain.tree is not None and plain_ok and transform_ok,
        "a subclass of the noise sampler is called as before": subclass.tree is None and subclass_ok,
        "the CPU waits for the previous step, one step ahead at most": recorded == [("record", 0), ("record", 1), ("wait", 0), ("record", 2), ("wait", 1)],
        "other devices record no event": order == recorded,
        "cond rows are the same for consecutive, single, reordered and repeated indices": all(map(same_rows, ([0, 1, 2, 3], [1, 2], [3], [2, 0], [1, 1], [-1]))),
    }


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        checks = run_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_sampler_syncs():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True, check=False, timeout=120)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
