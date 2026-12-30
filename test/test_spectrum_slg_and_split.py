"""CPU regression tests for Spectrum step counting, split CFG, SLG patches_replace isolation, and stop_caching_step."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "extensions-builtin" / "sd_forge_spectrum"


def _make_args(step, n, cond_or_uncond, uuids, value, patches_replace=None, batch=None):
    b = batch if batch is not None else len(cond_or_uncond)
    opts = {
        "uuids": list(uuids),
        "sample_sigmas": torch.linspace(1.0, 0.0, n + 1),
    }
    if patches_replace is not None:
        opts["patches_replace"] = patches_replace
    return {
        "input": torch.full((b, 4, 8, 8), float(value)),
        "timestep": torch.tensor([(n - step) / n] * b),
        "cond_or_uncond": list(cond_or_uncond),
        "c": {"transformer_options": opts},
    }


def _pp_eval(wrapper, model_fn, args):
    hit, pred, state = wrapper.pp_check_microbatch(model_fn, args, active_microbatches=2)
    if hit:
        return True, pred
    out = model_fn(args["input"], args["timestep"], **args["c"])
    return False, wrapper.pp_commit_microbatch(out, state)


def run() -> None:
    from comfy.model_patcher import ModelPatcher
    from lib_spectrum.forecaster import SpectrumNode

    def skip_fn(a, extra):
        return a

    def slg_aware_model(x, sigma, **kwargs):
        pr = (kwargs.get("transformer_options") or {}).get("patches_replace") or {}
        offset = 100.0 if ("single_block", 22) in pr.get("dit", {}) else 0.0
        return x + sigma.reshape(-1, 1, 1, 1) + offset

    patcher = ModelPatcher(torch.nn.Linear(2, 2), torch.device("cpu"), torch.device("cpu"))

    # 1. Separate cond / uncond calls every step (lowvram / MOSS-Image different lengths)
    # must count sampler steps per branch rather than double-counting model calls.
    counts = {"full": 0, "predicted": 0}
    patched = SpectrumNode.patch(patcher, 10, 0.0, 3, 0.5, 2, 0.0, 2, 0.9, counts=counts)
    wrapper = patched.model_options["model_function_wrapper"]
    for i in range(10):
        for branch, uid in ((0, "pos"), (1, "neg")):
            y = wrapper(slg_aware_model, _make_args(i, 10, [branch], [uid], 10.0 * branch))
            torch.testing.assert_close(y, torch.full_like(y, 10.0 * branch + (10 - i) / 10))
    assert counts == {"full": 12, "predicted": 8}, counts

    # 2. SLG Full (CFG+SLG): extra skipped-layer cond pass at the SAME sigma, cond_or_uncond=[0],
    # uuids=["pos"], and shape must NOT reset or contaminate normal cond's Chebyshev history.
    for use_pp in (False, True):
        counts = {"full": 0, "predicted": 0}
        patched = SpectrumNode.patch(patcher, 10, 0.0, 3, 0.5, 2, 0.0, 2, 0.9, counts=counts)
        wrapper = patched.model_options["model_function_wrapper"]
        slg_pr = {"dit": {("single_block", 22): skip_fn}}

        normal_cond_hits = []
        for i in range(10):
            cond_args = _make_args(i, 10, [0], ["pos"], 1.0)
            uncond_args = _make_args(i, 10, [1], ["neg"], 2.0)

            before_pred = counts["predicted"]
            if use_pp:
                hit_c, y_c = _pp_eval(wrapper, slg_aware_model, cond_args)
                _, y_u = _pp_eval(wrapper, slg_aware_model, uncond_args)
            else:
                y_c = wrapper(slg_aware_model, cond_args)
                hit_c = counts["predicted"] > before_pred
                y_u = wrapper(slg_aware_model, uncond_args)

            normal_cond_hits.append(hit_c)
            expected_c = 1.0 + (10 - i) / 10
            expected_u = 2.0 + (10 - i) / 10
            torch.testing.assert_close(y_c, torch.full_like(y_c, expected_c))
            torch.testing.assert_close(y_u, torch.full_like(y_u, expected_u))

            if i < 6:
                slg_args = _make_args(i, 10, [0], ["pos"], 1.0, patches_replace=slg_pr)
                if use_pp:
                    _, y_slg = _pp_eval(wrapper, slg_aware_model, slg_args)
                else:
                    y_slg = wrapper(slg_aware_model, slg_args)
                torch.testing.assert_close(y_slg, torch.full_like(y_slg, expected_c + 100.0))

        # Normal cond must predict on steps 2, 4, 6, 8 and run full on warmup (0, 1) and stop (9).
        assert normal_cond_hits == [False, False, True, False, True, False, True, False, True, False], (
            use_pp, normal_cond_hits,
        )

    # 3. SLG Simple on always-split cond/uncond (MOSS-Image-Edit style):
    # uncond has patches_replace for steps 0..4, then patches_replace={} for steps 5..9.
    # Step 5 must NOT predict un-skipped uncond from skipped-layer history, and step 9 (>= stop) must be full.
    for use_pp in (False, True):
        counts = {"full": 0, "predicted": 0}
        patched = SpectrumNode.patch(patcher, 10, 0.0, 3, 0.5, 2, 0.0, 2, 0.9, counts=counts)
        wrapper = patched.model_options["model_function_wrapper"]
        slg_pr = {"dit": {("single_block", 22): skip_fn}}

        uncond_hits = []
        for i in range(10):
            cond_args = _make_args(i, 10, [0], ["pos"], 1.0)
            uncond_args = _make_args(i, 10, [1], ["neg"], 2.0, patches_replace=slg_pr if i < 5 else {})

            if use_pp:
                _, y_c = _pp_eval(wrapper, slg_aware_model, cond_args)
                hit_u, y_u = _pp_eval(wrapper, slg_aware_model, uncond_args)
            else:
                y_c = wrapper(slg_aware_model, cond_args)
                before_pred = counts["predicted"]
                y_u = wrapper(slg_aware_model, uncond_args)
                hit_u = counts["predicted"] > before_pred

            uncond_hits.append(hit_u)
            expected_c = 1.0 + (10 - i) / 10
            expected_u = 2.0 + (10 - i) / 10 + (100.0 if i < 5 else 0.0)
            torch.testing.assert_close(y_c, torch.full_like(y_c, expected_c))
            torch.testing.assert_close(y_u, torch.full_like(y_u, expected_u))

        # Steps 0..4: warmup 0,1; predict 2; full 3; predict 4.
        # Steps 5..9: new un-skipped key warms up 5,6; predicts 7; full 8; STOP at 9 (must NOT predict!).
        assert uncond_hits == [False, False, True, False, True, False, False, True, False, False], (
            use_pp, uncond_hits,
        )

    # 4. SLG Simple on standard DiT transitioning from split [0]/[1] (steps 0..5)
    # to batched [0, 1] (steps 6..11) with n=12, stop=int(12*0.85)=10.
    # Steps 10 and 11 MUST run full (not cached) despite the batched key starting at step 6.
    counts = {"full": 0, "predicted": 0}
    patched = SpectrumNode.patch(patcher, 12, 0.0, 3, 0.5, 2, 0.0, 2, 0.85, counts=counts)
    wrapper = patched.model_options["model_function_wrapper"]
    slg_pr = {"dit": {("single_block", 22): skip_fn}}
    batched_hits = []
    for i in range(12):
        if i < 6:
            wrapper(slg_aware_model, _make_args(i, 12, [0], ["pos"], 1.0))
            wrapper(slg_aware_model, _make_args(i, 12, [1], ["neg"], 2.0, patches_replace=slg_pr))
        else:
            before_pred = counts["predicted"]
            y = wrapper(slg_aware_model, _make_args(i, 12, [0, 1], ["pos", "neg"], 3.0))
            batched_hits.append(counts["predicted"] > before_pred)
            torch.testing.assert_close(y, torch.full_like(y, 3.0 + (12 - i) / 12))
    # Steps 6, 7 warmup -> False, False; step 8 -> True; step 9 -> False; steps 10, 11 >= stop (10) -> False, False.
    assert batched_hits == [False, False, True, False, False, False], batched_hits


def test_spectrum_slg_and_split():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path[:0] = [str(ROOT), str(EXT), str(EXT / "scripts")]
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [str(ROOT / "launch.py"), "--always-cpu", "--skip-prepare-environment", "--no-download-sd-model", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        run()
    print("OK")
