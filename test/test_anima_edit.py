import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest import TestCase
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]


def make_anima():
    import comfy.model_patcher
    import comfy.ops
    import comfy.supported_models
    from comfy.ldm.anima.model import Anima, MiniTrainDIT

    cpu = torch.device("cpu")
    dit = Anima.__new__(Anima)
    MiniTrainDIT.__init__(
        dit,
        max_img_h=240,
        max_img_w=240,
        max_frames=8,
        in_channels=16,
        out_channels=16,
        patch_spatial=2,
        patch_temporal=1,
        model_channels=128,
        num_blocks=1,
        num_heads=1,
        mlp_ratio=3.0,
        crossattn_emb_channels=32,
        pos_emb_cls="rope3d",
        pos_emb_learnable=True,
        use_adaln_lora=True,
        adaln_lora_dim=32,
        rope_enable_fps_modulation=False,
        device=cpu,
        dtype=torch.float32,
        operations=comfy.ops.disable_weight_init,
    )
    for name, parameter in dit.named_parameters():
        if parameter.ndim > 1:
            parameter.normal_(0, 0.055)
        elif name.endswith("bias"):
            parameter.zero_()
        else:
            parameter.fill_(1)
    dit.eval().requires_grad_(False)
    config = comfy.supported_models.Anima({"disable_unet_model_creation": True})
    base = config.get_model({}, device=cpu)
    base.diffusion_model = dit
    return comfy.model_patcher.ModelPatcher(base, cpu, cpu)


def run_checks():
    import comfy.model_management
    import comfy.samplers
    from comfy.conds import CONDRegular
    from comfy.ldm.anima.lllite import AnimaLLLitePatch
    from comfy.patcher_extension import WrappersMP
    from modules_forge import anima_edit

    torch.manual_seed(1821)
    unet = make_anima()
    base = unet.model
    data = torch.randn(2, 16, 1, 7, 9)
    ref_a = torch.randn_like(data[:1])
    ref_b = torch.randn_like(data)
    contexts = [torch.randn(1, 12, 32), torch.randn(1, 12, 32)]
    calls = []
    forwarded = []

    # Exercise both a pre-existing extra_conds implementation and a patcher wrapper.
    extra_conds = base.extra_conds

    def connector_like_extra_conds(**kwargs):
        result = extra_conds(**kwargs)
        result["test_connector"] = CONDRegular(torch.ones(1, 1))
        return result

    def connector_like_wrapper(executor, x, t, *args, test_connector, **kwargs):
        assert test_connector.shape[0] == x.shape[0]
        return executor(x, t, *args, **kwargs)

    def observe_forward(executor, x, *args, **kwargs):
        forwarded.append(tuple(x.shape))
        return executor(x, *args, **kwargs)

    def observe_patch(args):
        calls.append(tuple(args["x"].shape))
        return args

    base.extra_conds = connector_like_extra_conds
    unet.add_wrapper_with_key(WrappersMP.APPLY_MODEL, "test_connector", connector_like_wrapper)
    unet.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "test_observer", observe_forward)
    unet.set_model_post_input_patch(observe_patch)
    edited = anima_edit.patch(anima_edit.patch(unet))
    assert edited is not unet and edited.model is base
    assert not unet.get_wrappers(WrappersMP.PREPARE_SAMPLING, anima_edit._KEY)
    assert len(edited.get_wrappers(WrappersMP.DIFFUSION_MODEL, anima_edit._KEY)) == 1

    class ProbeSampler:
        predictions = None

        def sample(self, guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar):
            sigma = sigmas[:1].expand(noise.shape[0])
            model = guider.inner_model
            branches = [guider.conds[name] for name in ("positive", "negative")]
            with patch.object(model.current_patcher, "get_free_memory", return_value=free_memory):
                self.predictions = comfy.samplers.calc_cond_batch(
                    model, branches, noise, sigma, extra_args["model_options"]
                )
            return self.predictions[0]

    def predict(refs, *, negative_refs=None, patcher=edited, batch=1, split=False, available=10**12):
        nonlocal free_memory
        free_memory = 0 if split else available
        target = data[:batch]
        inputs = []
        for context, branch_refs in zip(contexts, [refs, refs if negative_refs is None else negative_refs]):
            metadata = {"model_conds": {"test_existing": CONDRegular(torch.ones(1, 1))}}
            if branch_refs is not None:
                metadata["reference_latents"] = branch_refs
            inputs.append([[context, metadata]])
        guider = comfy.samplers.CFGGuider(patcher)
        guider.set_conds(*inputs)
        probe = ProbeSampler()
        with patch.object(base, "process_latent_in", wraps=base.process_latent_in) as process:
            guider.sample(target, torch.zeros_like(target), probe, torch.tensor([0.55, 0.0]), seed=1821)
        distinct_refs = {id(ref) for branch in inputs for ref in branch[0][1].get("reference_latents", ())}
        assert process.call_count == (len(distinct_refs) if patcher is edited else 0)
        assert all(x.shape == target.shape and torch.isfinite(x).all() for x in probe.predictions)
        assert all(list(branch[0][1]["model_conds"]) == ["test_existing"] for branch in inputs)
        assert base.extra_conds is connector_like_extra_conds
        return torch.stack(probe.predictions)

    free_memory = None
    baseline = predict(None, patcher=unet)
    assert torch.equal(baseline, predict([]))
    a = predict([ref_a])
    assert not torch.equal(a, baseline)
    b = predict([ref_b[:1]])
    assert not torch.equal(a, b)
    ab = predict([ref_a, ref_b[:1]])
    assert not torch.equal(ab, predict([ref_b[:1], ref_a]))
    assert not torch.equal(ab, predict([ref_a, ref_b[:1]], negative_refs=[]))
    assert torch.equal(a, predict([ref_a]))
    assert torch.equal(baseline, predict(None))
    assert torch.equal(baseline, predict([ref_a], patcher=unet))

    # The same timesteps, normalization, ordering and crop as the Neo forward.
    sigma = torch.full((2,), 0.55)
    target = data[:1].expand(2, -1, -1, -1, -1)
    inp = base.model_sampling.calculate_input(sigma, target)
    normalized_refs = [base.process_latent_in(ref).expand_as(inp) for ref in (ref_a, ref_b[:1])]
    expected_raw = base.diffusion_model(
        torch.cat([inp, *normalized_refs], dim=2),
        base.model_sampling.timestep(sigma),
        torch.cat(contexts),
    )[:, :, :target.shape[2]]
    expected = base.model_sampling.calculate_denoised(sigma, expected_raw, target)
    torch.testing.assert_close(ab.flatten(0, 1), expected, atol=1e-6, rtol=1e-6)

    calls.clear()
    forwarded.clear()
    with patch.object(comfy.model_management, "load_models_gpu", wraps=comfy.model_management.load_models_gpu) as load:
        merged = predict([ref_a, ref_b], batch=2)
    assert calls == [(4, 16, 3, 8, 10)]
    assert forwarded == [(4, 16, 1, 7, 9)]
    assert load.call_args.kwargs["memory_required"] == base.memory_required([4, 16, 3, 7, 9])

    calls.clear()
    split = predict([ref_a, ref_b], batch=2, split=True)
    assert calls == [(2, 16, 3, 8, 10), (2, 16, 3, 8, 10)]
    torch.testing.assert_close(merged, split, atol=1e-5, rtol=1e-5)
    # A budget that fits the target alone should still force a split when
    # the reference tokens triple the input area.
    calls.clear()
    free = 2.5 * base.memory_required([4, 16, 1, 7, 9])
    limited = predict([ref_a, ref_b], batch=2, available=free)
    assert calls == [(2, 16, 3, 8, 10), (2, 16, 3, 8, 10)]
    torch.testing.assert_close(merged, limited, atol=1e-5, rtol=1e-5)
    assert torch.equal(baseline, predict(None, patcher=unet))
    assert base.memory_usage_factor_conds == ()
    assert not torch.equal(merged, predict([ref_a, ref_b.flip(0)], batch=2))

    for malformed in (ref_a, [ref_a.squeeze(2)], [ref_a[..., :-1]], [torch.cat([ref_a] * 3)], [ref_a.long()], [ref_a[:, :, :0]]):
        calls.clear()
        with TestCase().assertRaisesRegex(ValueError, "Anima Edit reference"):
            predict(malformed, batch=2)
        assert not calls
    calls.clear()
    predict([ref_a.expand(-1, -1, 2, -1, -1)])
    assert calls == [(2, 16, 3, 8, 10)]
    with TestCase().assertRaisesRegex(ValueError, "Anima LLLite"):
        lllite = edited.clone()
        lllite.set_model_post_input_patch(AnimaLLLitePatch(None, None, None, 1.0, 1.0, 0.0))
        predict([ref_a], patcher=lllite)

    assert torch.equal(baseline, predict(None))
    print("Anima Edit CPU checks passed")


def test_anima_edit():
    result = subprocess.run(
        [sys.executable, "-IB", str(Path(__file__).resolve())],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as data_dir:
        sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data_dir]
        from modules_forge import bootstrap

        bootstrap.initialize()
        with torch.inference_mode():
            run_checks()
