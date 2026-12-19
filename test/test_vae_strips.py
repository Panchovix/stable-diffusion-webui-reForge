"""CPU unit tests for RAM-offloaded horizontal strip decoding on batch-normalized 2D VAEs."""

import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _bootstrap():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    sys.argv = [str(ROOT / "launch.py"), "--always-cpu", "--skip-prepare-environment"]
    from modules_forge import bootstrap

    bootstrap.initialize()


def _install_fake_shared(mode="Automatic", height=128, reflective="Disabled"):
    from modules import shared, shared_init, shared_options

    shared_init.initialize()
    from modules import processing  # noqa: F401
    assert "vae_strip_decode" in shared_options.options_templates, "vae_strip_decode missing from options_templates"
    assert "vae_strip_height" in shared_options.options_templates, "vae_strip_height missing from options_templates"
    assert shared.opts.vae_strip_decode == "Automatic"
    assert int(shared.opts.vae_strip_height) == 128
    shared.opts.vae_strip_decode = mode
    shared.opts.vae_strip_height = height
    shared.opts.reflective_padding_vae_sd = reflective
    return shared.opts


def _build_synthetic_bn_vae_sd(ch=128, ch_mult=(1, 2, 4, 4), z_channels=32, seed=4242):
    """Build a compact batch-normalized 2D AutoencoderKL state dict (same layout as FLUX.2 VAE)."""
    import torch
    from comfy.ldm.models.autoencoder import AutoencoderKL

    ddconfig = {
        "double_z": True,
        "z_channels": z_channels,
        "resolution": 256,
        "in_channels": 3,
        "out_ch": 3,
        "ch": ch,
        "ch_mult": list(ch_mult),
        "num_res_blocks": 2,
        "attn_resolutions": [],
        "dropout": 0.0,
        "batch_norm_latent": True,
        "fused_norm": False,
    }
    model = AutoencoderKL(ddconfig=ddconfig, embed_dim=z_channels).eval()
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for k, v in model.state_dict().items():
        if not v.is_floating_point():
            continue
        if k.endswith("running_var"):
            sd[k] = torch.rand(v.shape, generator=g, dtype=torch.float32) * 0.5 + 0.5
        elif k.endswith("running_mean"):
            sd[k] = torch.randn(v.shape, generator=g, dtype=torch.float32) * 0.2
        elif ".norm" in k and k.endswith(".weight"):
            sd[k] = torch.rand(v.shape, generator=g, dtype=torch.float32) * 0.4 + 0.8
        elif ".norm" in k and k.endswith(".bias"):
            sd[k] = torch.randn(v.shape, generator=g, dtype=torch.float32) * 0.1
        elif k.endswith(".bias"):
            sd[k] = torch.randn(v.shape, generator=g, dtype=torch.float32) * 0.05
        else:
            sd[k] = torch.randn(v.shape, generator=g, dtype=torch.float32) * 0.05
    return sd


def _build_synthetic_sdxl_vae_sd():
    import torch
    from comfy.ldm.models.autoencoder import AutoencoderKL

    ddconfig = {
        "double_z": True,
        "z_channels": 4,
        "resolution": 256,
        "in_channels": 3,
        "out_ch": 3,
        "ch": 128,
        "ch_mult": [1, 2, 4, 4],
        "num_res_blocks": 2,
        "attn_resolutions": [],
        "dropout": 0.0,
        "batch_norm_latent": False,
        "fused_norm": False,
    }
    model = AutoencoderKL(ddconfig=ddconfig, embed_dim=4).eval()
    return {k: torch.zeros_like(v) for k, v in model.state_dict().items() if v.is_floating_point()}


def main():
    _bootstrap()

    import torch
    import comfy.model_management as mm
    import comfy.sd
    from modules_forge import forge_memory, mossfet_vae, native_pipeline, vae_strips
    from test.test_mossfet_vae import _build_synthetic_mossfet_sd

    opts = _install_fake_shared(mode="Automatic", height=32)

    # 1. Structural detection: accepts batch-normalized 2D AutoencoderKL & MOSSFET, rejects SDXL 4-ch
    bn_sd = _build_synthetic_bn_vae_sd()
    bn_vae = comfy.sd.VAE(sd=bn_sd, device=torch.device("cpu"), dtype=torch.float32)
    assert vae_strips.supports_strip_decode(bn_vae) is True

    sdxl_vae = comfy.sd.VAE(sd=_build_synthetic_sdxl_vae_sd(), device=torch.device("cpu"), dtype=torch.float32)
    assert vae_strips.supports_strip_decode(sdxl_vae) is False
    print("ok   supports_strip_decode accepts batch-normalized 2D VAE and rejects standard 4-ch VAE")

    # 2. Exact numerical parity vs untiled decode across strip heights (divisible & non-divisible), batch=2, offload True/False
    g = torch.Generator().manual_seed(999)
    # Latent 7x5 -> 16x upscale -> 112x80 output (112 is non-divisible by 32 and 48!)
    z_batch = torch.randn(2, 128, 7, 5, generator=g, dtype=torch.float32)
    orig_decode = comfy.sd.VAE.decode._orig_decode
    ref = orig_decode(bn_vae, z_batch)
    assert tuple(ref.shape) == (2, 112, 80, 3)

    for strip_h in (16, 32, 48, 64, 128):
        for offload in (True, False):
            out = vae_strips.decode_strips(bn_vae, z_batch, strip_height=strip_h, offload_activations=offload)
            assert out.shape == ref.shape, f"shape mismatch for strip_h={strip_h}: {out.shape} vs {ref.shape}"
            max_err = (out - ref).abs().max().item()
            assert max_err < 5e-5, f"strip_h={strip_h} offload={offload} max_err={max_err}"
    print("ok   decode_strips matches full untiled decode (<5e-5) for strip_height 16/32/48/64/128, batch=2, offload True/False")

    # 3. Exact numerical parity on MOSSFET deeper decoder (_ResnetTail ModuleList)
    mossfet_sd = _build_synthetic_mossfet_sd(extra_counts=(2, 1, 1, 0), extra_conv2_scale=0.05)
    mossfet_vae_obj = mossfet_vae.build_vae(mossfet_sd, device=torch.device("cpu"), dtype=torch.float32)
    assert vae_strips.supports_strip_decode(mossfet_vae_obj) is True
    z_moss = torch.randn(1, 128, 5, 4, generator=g, dtype=torch.float32)  # 80x64 output
    ref_moss = orig_decode(mossfet_vae_obj, z_moss)
    out_moss = vae_strips.decode_strips(mossfet_vae_obj, z_moss, strip_height=24, offload_activations=True)
    moss_err = (out_moss - ref_moss).abs().max().item()
    assert moss_err < 5e-5, f"MOSSFET strip parity failed: max_err={moss_err}"
    print(f"ok   MOSSFET deeper decoder (_ResnetTail) strip parity matches untiled decode (max_err={moss_err:.2e})")

    # 4. Exact numerical parity with reflective Conv2d padding enabled
    for mod in bn_vae.first_stage_model.modules():
        if isinstance(mod, torch.nn.Conv2d):
            pad_h, pad_w = mod.padding if isinstance(mod.padding, tuple) else (mod.padding, mod.padding)
            if pad_h > 0 or pad_w > 0:
                mod.padding_mode = "reflect"
    ref_reflect = orig_decode(bn_vae, z_batch[:1])
    out_reflect = vae_strips.decode_strips(bn_vae, z_batch[:1], strip_height=32, offload_activations=True)
    reflect_err = (out_reflect - ref_reflect).abs().max().item()
    assert reflect_err < 5e-5, f"reflect strip parity failed: max_err={reflect_err}"
    assert (ref_reflect - ref[:1]).abs().max().item() > 1e-4, "expected reflect padding to differ from zero padding"
    for mod in bn_vae.first_stage_model.modules():
        if isinstance(mod, torch.nn.Conv2d):
            mod.padding_mode = "zeros"
    print(f"ok   reflective Conv2d padding matches untiled reflective decode (max_err={reflect_err:.2e})")

    # 5. Seamless tiling (seamless_pad + seamless_crop) matches untiled seamless decode
    bn_vae.seamless_tiling = (True, True)
    try:
        ref_seamless = orig_decode(bn_vae, z_batch[:1])
        opts.vae_strip_decode = "Enabled"
        opts.vae_strip_height = 32
        out_seamless_enabled = bn_vae.decode(z_batch[:1])
        assert (out_seamless_enabled - ref_seamless).abs().max().item() < 5e-5
        opts.vae_strip_decode = "Automatic"
        out_seamless_tiled = bn_vae.decode_tiled(z_batch[:1], tile_x=4, tile_y=4, overlap=1)
        assert (out_seamless_tiled - ref_seamless).abs().max().item() < 5e-5
    finally:
        bn_vae.seamless_tiling = (False, False)
    print("ok   seamless_tiling matches untiled seamless decode in Enabled and Automatic decode_tiled paths")

    # 6. OOM fallback in Automatic mode intercepts decode_tiled_ with RAM-offloaded strip decode
    opts.vae_strip_decode = "Automatic"
    opts.vae_strip_height = 32
    orig_fs_decode = bn_vae.first_stage_model.decode
    orig_2d_tiled = comfy.sd.VAE.decode_tiled_._orig_decode_tiled_
    calls = {"oom_raised": 0, "orig_2d_called": 0, "strip_called": 0}
    orig_decode_strips_nchw = vae_strips.decode_strips_nchw

    def _oom_fs_decode(*args, **kwargs):
        calls["oom_raised"] += 1
        raise mm.OOM_EXCEPTION("simulated OOM on untiled decode")

    def _spy_strip_nchw(*args, **kwargs):
        calls["strip_called"] += 1
        return orig_decode_strips_nchw(*args, **kwargs)

    bn_vae.first_stage_model.decode = _oom_fs_decode
    vae_strips.decode_strips_nchw = _spy_strip_nchw
    try:
        out_oom = bn_vae.decode(z_batch[:1])
        assert calls["oom_raised"] == 1, f"expected 1 untiled OOM, got {calls}"
        assert calls["strip_called"] == 1, f"expected strip fallback, got {calls}"
        assert (out_oom - ref[:1]).abs().max().item() < 5e-5
    finally:
        bn_vae.first_stage_model.decode = orig_fs_decode
        vae_strips.decode_strips_nchw = orig_decode_strips_nchw
    print("ok   OOM during VAE.decode() automatically falls back to exact strip decode instead of 2D tiling")

    # 7. Modes: Automatic normal path stays untouched; Enabled forces strips; Disabled restores stock 2D tiled
    calls = {"strip": 0, "orig_2d": 0}
    real_strip_nchw = vae_strips.decode_strips_nchw
    ref_b1 = orig_decode(bn_vae, z_batch[:1])

    def _count_strip(*args, **kwargs):
        calls["strip"] += 1
        return real_strip_nchw(*args, **kwargs)

    vae_strips.decode_strips_nchw = _count_strip
    try:
        opts.vae_strip_decode = "Automatic"
        out_auto = bn_vae.decode(z_batch[:1])
        assert calls["strip"] == 0, f"Automatic non-OOM path must not invoke strips, got {calls}"
        assert (out_auto - ref_b1).abs().max().item() < 1e-6, f"diff={(out_auto - ref_b1).abs().max().item()}"

        opts.vae_strip_decode = "Enabled"
        out_en = bn_vae.decode(z_batch[:1])
        assert calls["strip"] == 1 and (out_en - ref[:1]).abs().max().item() < 5e-5

        opts.vae_strip_decode = "Disabled"
        out_dis = bn_vae.decode_tiled(z_batch[:1], tile_x=4, tile_y=4, overlap=1)
        assert calls["strip"] == 1, "Disabled mode must bypass strip decoding on decode_tiled"
        assert out_dis.shape == ref[:1].shape
    finally:
        vae_strips.decode_strips_nchw = real_strip_nchw
        opts.vae_strip_decode = "Automatic"
    print("ok   vae_strip_decode modes Automatic / Enabled / Disabled behave cleanly")

    # 8. Adaptive OOM strip-height halving (64 -> 32)
    seen_heights = []
    real_strip_nchw = vae_strips.decode_strips_nchw

    def _halving_strip(vae_arg, samples_arg, strip_height=None, offload_activations=True):
        seen_heights.append(strip_height)
        if strip_height > 32:
            raise mm.OOM_EXCEPTION(f"simulated strip OOM at {strip_height}")
        return real_strip_nchw(vae_arg, samples_arg, strip_height=strip_height, offload_activations=offload_activations)

    vae_strips.decode_strips_nchw = _halving_strip
    try:
        opts.vae_strip_decode = "Automatic"
        opts.vae_strip_height = 64
        out_halved = bn_vae.decode_tiled(z_batch[:1], tile_x=4, tile_y=4, overlap=1)
        assert seen_heights == [64, 32], f"expected halving [64, 32], got {seen_heights}"
        assert (out_halved - ref[:1]).abs().max().item() < 5e-5
    finally:
        vae_strips.decode_strips_nchw = real_strip_nchw
    print("ok   adaptive OOM halving steps strip_height down (64 -> 32) and succeeds")

    # 9. native_pipeline.decode respects VAE_ALWAYS_TILED by routing batch-norm 2D VAE directly into strip decode
    calls = {"strip": 0}
    real_strip_nchw = vae_strips.decode_strips_nchw

    def _count_np_strip(*args, **kwargs):
        calls["strip"] += 1
        return real_strip_nchw(*args, **kwargs)

    vae_strips.decode_strips_nchw = _count_np_strip
    prev_tiled = forge_memory.VAE_ALWAYS_TILED
    forge_memory.VAE_ALWAYS_TILED = True
    try:
        opts.vae_strip_decode = "Automatic"
        opts.vae_strip_height = 32
        out_np = native_pipeline.decode(bn_vae, z_batch[:1])
        assert calls["strip"] == 1
        assert (out_np - ref[:1]).abs().max().item() < 5e-5
    finally:
        forge_memory.VAE_ALWAYS_TILED = prev_tiled
        vae_strips.decode_strips_nchw = real_strip_nchw
    print("ok   native_pipeline.decode routes VAE_ALWAYS_TILED straight into RAM-offloaded strip decode")

    print("OK")


if __name__ == "__main__":
    main()
