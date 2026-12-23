import contextlib
import importlib
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest import mock

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def model():
    from comfy.model_patcher import ModelPatcher
    from modules_forge.forge_loader import ForgeSD

    cpu = torch.device("cpu")
    baseline = ForgeSD(ModelPatcher(torch.nn.Identity(), cpu, cpu), None, None, None)
    return SimpleNamespace(forge_objects=baseline.shallow_copy(), forge_objects_after_applying_lora=baseline)


def apply(sd_model, ratio=0.3, stride=2, max_downsample=1, no_rand=False):
    from modules import sd_models, shared

    with mock.patch.dict(shared.opts.data, token_merging_stride=stride, token_merging_downsample=max_downsample,
                         token_merging_no_rand=no_rand):
        sd_models.apply_token_merging(sd_model, ratio)
    return sd_model.forge_objects.unet


def queries(patcher, original, grid, seed=7, actual_grid=None):
    shape = (2, 16)
    generator = torch.Generator().manual_seed(123)
    q, k, v = [torch.randn(2, grid[0] * grid[1], 16, generator=generator) for _ in range(3)]
    options = {"original_shape": (*shape, *original), "activations_shape": (*shape, *(actual_grid or grid))}
    patches = patcher.model_options["transformer_options"]["patches"]
    torch.manual_seed(seed)
    rng_before = torch.get_rng_state()
    merged, patched_k, patched_v = patches["attn1_patch"][-1](q, k, v, options)
    assert patched_k is k and patched_v is v
    advanced = not torch.equal(rng_before, torch.get_rng_state())
    attended = torch.nn.functional.scaled_dot_product_attention(merged[:, None], k[:, None], v[:, None]).squeeze(1)
    restore = patches["attn1_output_patch"][-1]
    return merged.shape[1], advanced, lambda: restore(attended, options)


def attention_checks():
    from comfy.ldm.modules.attention import SpatialTransformer
    from ldm_patched.contrib.nodes_tomesd import TomePatcher

    sd_model = model()
    configured = apply(sd_model)
    baseline = sd_model.forge_objects_after_applying_lora.unet
    alias = TomePatcher().patch(baseline, 0.3)
    for grid in ((8, 10), (9, 11)):
        new = queries(configured, grid, grid)
        old = queries(alias, grid, grid)
        assert new[:2] == old[:2] and torch.equal(new[2](), old[2]())

    # Reenter the same pair of callbacks and interleave it with a cloned patcher.
    a = queries(configured, (8, 10), (8, 10))
    b = queries(configured, (9, 11), (9, 11))
    c = queries(configured.clone(), (10, 12), (10, 12))
    assert [result[2]().shape[1] for result in (a, c, b)] == [80, 120, 99]

    cases = (
        (0.05, 2, 1, (8, 10), (8, 10), None, 76, True),
        (0.15, 2, 1, (8, 10), (8, 10), None, 68, True),
        (0.3, 2, 1, (9, 11), (5, 6), None, 30, False),
        (0.3, 2, 2, (9, 11), (5, 6), None, 21, True),
        (0.3, 2, 3, (9, 13), (3, 4), None, 12, False),
        (0.3, 2, 4, (9, 13), (3, 4), None, 9, True),
        (0.3, 2, 4, (9, 13), (3, 4), (4, 4), 12, False),
        (0.3, 2, 4, (2, 9, 13), (3, 4), None, 12, False),
        (0.9, 8, 1, (7, 10), (7, 10), None, 70, False),
        (0.9, 2, 1, (8, 10), (8, 10), None, 20, True),
        (0.9, 4, 1, (8, 10), (8, 10), None, 8, True),
    )
    for ratio, stride, max_ds, original, grid, actual, expected_tokens, expected_rng in cases:
        patcher = apply(model(), ratio, stride, max_ds)
        tokens, consumed_rng, restore = queries(patcher, original, grid, actual_grid=actual)
        assert (tokens, consumed_rng) == (expected_tokens, expected_rng)
        out = restore()
        assert out.shape == (2, grid[0] * grid[1], 16) and torch.isfinite(out).all()

    fixed = apply(model(), no_rand=True, max_downsample=2)
    first = queries(fixed, (9, 11), (5, 6), seed=7)
    second = queries(fixed, (9, 11), (5, 6), seed=89)
    assert first[:2] == second[:2] == (21, False) and torch.equal(first[2](), second[2]())
    assert queries(TomePatcher().patch(baseline, 0.3), (9, 11), (5, 6))[:2] == (30, False)

    # Run the real Comfy SpatialTransformer so both hooks use its block-local options.
    def inspect_queries(q, k, v, _options):
        assert q.shape[1] == 21
        return q, k, v

    fixed.set_model_attn1_patch(inspect_queries)
    block = SpatialTransformer(32, 2, 16, context_dim=[None], operations=torch.nn)
    tensor = torch.randn(2, 32, 5, 6)
    opts = {"original_shape": (2, 4, 9, 11), **fixed.model_options["transformer_options"]}
    output = block(tensor, transformer_options=opts)
    assert output.shape == tensor.shape and torch.isfinite(output).all()


def fixed_merge_checks():
    from modules_forge.token_merging import _merge_fixed_cuda, bipartite_soft_matching_random2d

    # Exercise the CUDA reduction algorithm on CPU as well, including the
    # upstream cap on merged tokens and independent mappings for each batch row.
    generator = torch.Generator().manual_seed(421)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for h, w, stride, remove in ((8, 10, 2, 24), (9, 11, 3, 999), (12, 8, 4, 1)):
            x = torch.randn(3, h * w, 16, generator=generator).to(dtype)
            merge, unmerge = bipartite_soft_matching_random2d(x.float(), w, h, stride, stride, remove, True)
            reference = merge(x.float()).to(dtype)
            count = reference.shape[1]
            actual = _merge_fixed_cuda(x, unmerge, count)
            torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)
            assert torch.equal(actual, _merge_fixed_cuda(x, unmerge, count))
            assert unmerge(actual).shape == x.shape


def generation_checks():
    from modules import processing, shared

    for key in ("token_merging_ratio", "token_merging_ratio_img2img", "token_merging_ratio_hr"):
        option = shared.opts.data_labels[key]
        assert option.default == 0.0
        assert option.component_args["step"] == 0.05
        assert (option.component_args["minimum"], option.component_args["maximum"]) == (0, 0.9)

    with mock.patch.dict(shared.opts.data, token_merging_ratio=0.05, token_merging_ratio_img2img=0.15, token_merging_ratio_hr=0.25):
        settings = SimpleNamespace(token_merging_ratio=0, token_merging_ratio_hr=0, override_settings={})
        get_ratio = processing.StableDiffusionProcessing.get_token_merging_ratio
        assert get_ratio(settings) == 0.05 and get_ratio(settings, for_hr=True) == 0.25
        assert processing.StableDiffusionProcessingImg2Img.get_token_merging_ratio(settings) == 0.15

    sd_model = model()
    baseline = sd_model.forge_objects_after_applying_lora.unet
    retained = lambda x, _options: x
    baseline.set_model_attn1_output_patch(retained)
    p = SimpleNamespace(
        sd_model=sd_model, sampler_name="test", hr_sampler_name=None, firstpass_image=None,
        enable_hr=False, latent_scale_mode={"mode": "nearest", "antialias": False},
        hr_upscale_to_x=80, hr_upscale_to_y=72, truncate_x=0, truncate_y=0,
        hr_c=None, hr_uc=None, hr_second_pass_steps=1, disable_extra_networks=True,
        seeds=[7, 8], subseeds=[7, 8], subseed_strength=0.0, seed_resize_from_h=0, seed_resize_from_w=0,
        scripts=None, modified_noise=None,
        get_token_merging_ratio=lambda for_hr=False: 0.3,
        txt2img_image_conditioning=lambda x: None,
        calculate_hr_conds=lambda: None, save_samples=lambda: False,
        rng=SimpleNamespace(next=lambda: torch.zeros(2, 4, 8, 8)),
    )
    inspected = []

    def inspect_patcher(x):
        patched = p.sd_model.forge_objects.unet
        assert patched.model_options["transformer_options"]["patches"]["attn1_output_patch"][0] is retained
        inspected.append((patched, queries(patched, (9, 11), (5, 6))[:2]))
        return x

    sampler = SimpleNamespace(
        sample=lambda _p, x, *_args, **_kw: inspect_patcher(x),
        sample_img2img=lambda _p, x, *_args, **_kw: inspect_patcher(x),
    )
    sampling = processing.StableDiffusionProcessingTxt2Img
    with contextlib.ExitStack() as stack:
        for owner, name, replacement in (
            (processing.sd_samplers, "create_sampler", lambda *_args: sampler),
            (processing.sampling_link, "patch_unet", lambda _p: None),
            (processing.sampling_link, "hr_generation", lambda _p: contextlib.nullcontext()),
            (processing.dynamic_vram, "after_stage", lambda: None),
            (processing.devices, "torch_gc", lambda: None),
            (processing, "decode_latent_batch", lambda _sd, samples, **_kw: samples),
        ):
            stack.enter_context(mock.patch.object(owner, name, replacement))
        with mock.patch.dict(shared.opts.data, token_merging_stride=2, token_merging_downsample=1, token_merging_no_rand=False):
            base = sampling.sample(p, None, None, p.seeds, p.subseeds, 0.0, ["test"])
        with mock.patch.dict(shared.opts.data, token_merging_stride=2.0, token_merging_downsample=2.0, token_merging_no_rand=True,
                             inpainting_mask_weight=1.0):
            high = sampling.sample_hr_pass(p, base, None, p.seeds, p.subseeds, 0.0, ["test"])
    assert high.shape[-2:] == (9, 10) and not p.is_hr_pass
    assert [result for _patched, result in inspected] == [(30, False), (21, False)]
    assert inspected[0][0] is not inspected[1][0]
    assert baseline.model_options["transformer_options"]["patches"] == {"attn1_output_patch": [retained]}

    sd_model.forge_objects = sd_model.forge_objects_after_applying_lora.shallow_copy()
    assert apply(sd_model, ratio=0) is baseline
    assert apply(sd_model, stride=1) is baseline
    sd_model.family = SimpleNamespace(caps={"unet_blocks": False})
    assert apply(sd_model) is baseline


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        torch.set_num_threads(1)
        attention_checks()
        print("ok  ToMe attention, odd grids, alias parity and isolated callbacks")
        fixed_merge_checks()
        print("ok  Fixed ToMe means match the original groups in FP32, FP16 and BF16")
        generation_checks()
        print("ok  ToMe base and Hires passes, live options and baseline restoration")
    return 0


def test_token_merging():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
