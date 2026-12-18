"""CPU unit tests for native MOSSFET VAE (deeper FLUX.2 / MOSS-Image decoder) support."""

import importlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _ldm_to_diffusers_base_flux2_sd(sd: dict) -> dict:
    """Convert an LDM FLUX.2 AutoencoderKL state dict back into Diffusers key naming."""
    import re

    out = {}
    for k, v in sd.items():
        nk = k
        if nk.startswith("mid.attn_1.") or ".mid.attn_1." in nk:
            nk = nk.replace(".mid.attn_1.", ".mid_block.attentions.0.")
            for sd_part, hf_part in (
                (".norm.", ".group_norm."),
                (".q.", ".to_q."),
                (".k.", ".to_k."),
                (".v.", ".to_v."),
                (".proj_out.", ".to_out.0."),
            ):
                nk = nk.replace(sd_part, hf_part)
            if any(nk.endswith(s) for s in (".to_q.weight", ".to_k.weight", ".to_v.weight", ".to_out.0.weight")) and v.ndim == 4:
                v = v.reshape(v.shape[0], v.shape[1])
        else:
            m = re.fullmatch(r"encoder\.down\.([0-3])\.block\.([0-1])\.(.+)", nk)
            if m:
                nk = f"encoder.down_blocks.{m.group(1)}.resnets.{m.group(2)}.{m.group(3)}"
            else:
                m = re.fullmatch(r"encoder\.down\.([0-2])\.downsample\.(.+)", nk)
                if m:
                    nk = f"encoder.down_blocks.{m.group(1)}.downsamplers.0.{m.group(2)}"
                else:
                    m = re.fullmatch(r"decoder\.up\.([0-3])\.block\.([0-2])\.(.+)", nk)
                    if m:
                        stage = 3 - int(m.group(1))
                        nk = f"decoder.up_blocks.{stage}.resnets.{m.group(2)}.{m.group(3)}"
                    else:
                        m = re.fullmatch(r"decoder\.up\.([1-3])\.upsample\.(.+)", nk)
                        if m:
                            stage = 3 - int(m.group(1))
                            nk = f"decoder.up_blocks.{stage}.upsamplers.0.{m.group(2)}"
                        else:
                            m = re.fullmatch(r"(encoder|decoder)\.mid\.block_([12])\.(.+)", nk)
                            if m:
                                nk = f"{m.group(1)}.mid_block.resnets.{int(m.group(2)) - 1}.{m.group(3)}"
        nk = nk.replace("nin_shortcut", "conv_shortcut").replace("norm_out", "conv_norm_out")
        out[nk] = v
    return out


def _build_synthetic_mossfet_sd(extra_counts=(2, 1, 1, 0), extra_conv2_scale=0.0):
    """Build a tiny-resolution-compatible FLUX.2 Diffusers state dict with extra MOSSFET decoder blocks."""
    import torch
    from comfy.ldm.models.autoencoder import AutoencoderKL

    ddconfig = {
        "double_z": True,
        "z_channels": 32,
        "resolution": 256,
        "in_channels": 3,
        "out_ch": 3,
        "ch": 128,
        "ch_mult": [1, 2, 4, 4],
        "num_res_blocks": 2,
        "attn_resolutions": [],
        "dropout": 0.0,
        "batch_norm_latent": True,
        "fused_norm": False,
    }
    base_model = AutoencoderKL(ddconfig=ddconfig, embed_dim=32).eval()
    g = torch.Generator().manual_seed(12345)
    base_ldm = {}
    for k, v in base_model.state_dict().items():
        if v.is_floating_point():
            if k.endswith("running_var"):
                base_ldm[k] = torch.ones_like(v, dtype=torch.float32)
            elif k.endswith("running_mean"):
                base_ldm[k] = torch.zeros_like(v, dtype=torch.float32)
            elif ".norm" in k and k.endswith(".weight"):
                base_ldm[k] = torch.ones_like(v, dtype=torch.float32)
            elif k.endswith(".bias"):
                base_ldm[k] = torch.zeros_like(v, dtype=torch.float32)
            else:
                base_ldm[k] = torch.randn(v.shape, generator=g, dtype=torch.float32) * 0.02
        else:
            base_ldm[k] = v.clone()

    diffusers_sd = _ldm_to_diffusers_base_flux2_sd(base_ldm)
    stage_channels = (512, 512, 256, 128)
    for stage, (ch, count) in enumerate(zip(stage_channels, extra_counts)):
        for offset in range(count):
            blk = 3 + offset
            prefix = f"decoder.up_blocks.{stage}.resnets.{blk}."
            diffusers_sd[prefix + "norm1.weight"] = torch.ones(ch, dtype=torch.float32)
            diffusers_sd[prefix + "norm1.bias"] = torch.zeros(ch, dtype=torch.float32)
            diffusers_sd[prefix + "conv1.weight"] = torch.randn((ch, ch, 3, 3), generator=g, dtype=torch.float32) * 0.02
            diffusers_sd[prefix + "conv1.bias"] = torch.zeros(ch, dtype=torch.float32)
            diffusers_sd[prefix + "norm2.weight"] = torch.ones(ch, dtype=torch.float32)
            diffusers_sd[prefix + "norm2.bias"] = torch.zeros(ch, dtype=torch.float32)
            diffusers_sd[prefix + "conv2.weight"] = (
                torch.randn((ch, ch, 3, 3), generator=g, dtype=torch.float32) * extra_conv2_scale
            )
            diffusers_sd[prefix + "conv2.bias"] = torch.zeros(ch, dtype=torch.float32)
    return diffusers_sd


def _read_safetensors_header(path: str) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def run_checks():
    import torch
    from safetensors.torch import save_file

    import comfy.sd
    import comfy.supported_models
    from modules import sd_vae
    from modules_forge import families, family_ui, model_index, mossfet_vae, role_loader

    checks = {}

    # 1. Detection on state dicts and headers (positive and negative cases)
    synth_zero = _build_synthetic_mossfet_sd(extra_counts=(2, 1, 1, 0), extra_conv2_scale=0.0)
    synth_active = _build_synthetic_mossfet_sd(extra_counts=(2, 1, 1, 0), extra_conv2_scale=0.08)

    stock_flux2_sd = {k: v for k, v in synth_zero.items() if not any(f".resnets.{i}." in k for i in range(3, 10))}
    sdxl_header = {
        "decoder.conv_in.weight": {"shape": [512, 4, 3, 3], "dtype": "F32"},
        "post_quant_conv.weight": {"shape": [4, 4, 1, 1], "dtype": "F32"},
    }
    video3d_header = {
        "bn.running_mean": {"shape": [128], "dtype": "F32"},
        "bn.running_var": {"shape": [128], "dtype": "F32"},
        "decoder.conv_in.weight": {"shape": [512, 32, 3, 3, 3], "dtype": "F32"},
        "post_quant_conv.weight": {"shape": [32, 32, 1, 1, 1], "dtype": "F32"},
        "decoder.up_blocks.0.resnets.3.conv1.weight": {"shape": [512, 512, 3, 3, 3], "dtype": "F32"},
    }

    checks["is_mossfet_vae detects MOSSFET state dict and rejects stock FLUX.2, SDXL, and 3D VAEs"] = (
        mossfet_vae.is_mossfet_vae(synth_zero)
        and not mossfet_vae.is_mossfet_vae(stock_flux2_sd)
        and not mossfet_vae.is_mossfet_vae(sdxl_header)
        and not mossfet_vae.is_mossfet_vae(video3d_header)
    )

    # 2. split_weights rejects gaps in block indices and preserves pre-converted base support
    gapped = {k: v for k, v in synth_zero.items() if "decoder.up_blocks.0.resnets.3." not in k}
    gap_rejected = False
    try:
        mossfet_vae.split_weights(gapped)
    except ValueError:
        gap_rejected = True

    base_conv, extra_split, depths = mossfet_vae.split_weights(synth_zero)
    checks["split_weights returns exact depths (5, 4, 4, 3) and rejects non-contiguous block indices"] = (
        depths == (5, 4, 4, 3)
        and len(extra_split[0]) == 2 * 8
        and len(extra_split[1]) == 1 * 8
        and len(extra_split[2]) == 1 * 8
        and len(extra_split[3]) == 0
        and gap_rejected
    )

    # 3. _normalize_vae_state_dict preserves MOSSFET raw Diffusers keys (does not drop resnets.3+)
    norm_sd = sd_vae._normalize_vae_state_dict(dict(synth_zero), source="synthetic_mossfet")
    checks["sd_vae._normalize_vae_state_dict keeps MOSSFET keys intact for mossfet_vae.build_vae"] = (
        mossfet_vae.is_mossfet_vae(norm_sd)
        and "decoder.up_blocks.0.resnets.0.norm1.weight" in norm_sd
        and "decoder.up_blocks.0.resnets.4.conv2.weight" in norm_sd
    )

    # 4. Build, identity vs active extra blocks, size accounting, clone, reflective padding
    stock_vae = comfy.sd.VAE(sd=dict(stock_flux2_sd), device=torch.device("cpu"), dtype=torch.float32)
    mossfet_zero_vae = mossfet_vae.build_vae(dict(synth_zero), device=torch.device("cpu"), dtype=torch.float32)
    mossfet_active_vae = mossfet_vae.build_vae(dict(synth_active), device=torch.device("cpu"), dtype=torch.float32)

    tail_counts = [
        len(level.block[-1]) if isinstance(level.block[-1], mossfet_vae._ResnetTail) else 1
        for level in reversed(mossfet_active_vae.first_stage_model.decoder.up)
    ]
    checks["build_vae attaches _ResnetTail with expected extra blocks and updates model/patcher size"] = (
        tail_counts == [3, 2, 2, 1]
        and mossfet_active_vae.latent_channels == 128
        and mossfet_active_vae.latent_dim == 2
        and mossfet_active_vae.downscale_ratio == 16
        and mossfet_active_vae.upscale_ratio == 16
        and mossfet_active_vae.size > stock_vae.size
        and mossfet_active_vae.patcher.size == mossfet_active_vae.size
        and all(not p.requires_grad for p in mossfet_active_vae.first_stage_model.parameters())
    )

    with torch.no_grad():
        latent = torch.randn((1, 128, 2, 2), generator=torch.Generator().manual_seed(99), dtype=torch.float32)
        out_stock = stock_vae.decode(latent)
        out_zero = mossfet_zero_vae.decode(latent)
        out_active = mossfet_active_vae.decode(latent)
        diff_zero = float((out_stock - out_zero).abs().max().item())
        diff_active = float((out_stock - out_active).abs().max().item())

    checks["extra decoder blocks execute: identity extra blocks match stock (<1e-5) while active blocks diverge"] = (
        out_active.shape == out_stock.shape == (1, 32, 32, 3)
        and torch.isfinite(out_active).all().item()
        and diff_zero < 1e-5
        and diff_active > 1e-2
    )

    cloned = mossfet_active_vae.clone()
    sd_vae.apply_vae_reflective_padding(mossfet_active_vae, enabled=True)
    tail_conv_reflect = mossfet_active_vae.first_stage_model.decoder.up[3].block[-1][-1].conv1.padding_mode
    sd_vae.apply_vae_reflective_padding(mossfet_active_vae, enabled=False)
    tail_conv_zeros = mossfet_active_vae.first_stage_model.decoder.up[3].block[-1][-1].conv1.padding_mode
    checks["clone preserves _ResnetTail/size and reflective padding toggles extra blocks cleanly"] = (
        cloned.size == mossfet_active_vae.size
        and isinstance(cloned.first_stage_model.decoder.up[3].block[-1], mossfet_vae._ResnetTail)
        and tail_conv_reflect == "reflect"
        and tail_conv_zeros == "zeros"
    )

    # 5. Safetensors file integration: model_index.scan, family_ui.vae_input/vae_fits, role_loader.load_vae
    by_cls = {c.__name__: families.describe(c) for c in comfy.supported_models.models}
    with tempfile.TemporaryDirectory() as tmpdir:
        vae_path = os.path.join(tmpdir, "mossfet_synth.safetensors")
        save_file(synth_active, vae_path, metadata={"mossfet_step": "25396", "format": "pt"})

        hdr = _read_safetensors_header(vae_path)
        scan = model_index.scan(vae_path)
        checks["safetensors header detection and model_index.scan classify MOSSFET with vae_branch=='mossfet'"] = (
            mossfet_vae.is_mossfet_vae(hdr)
            and scan.get("role") == "vae"
            and scan.get("vae_branch") == "mossfet"
        )

        sdxl_stub = types.SimpleNamespace(
            latent_channels=4,
            sd_checkpoint_info=types.SimpleNamespace(title="stub-sdxl"),
        )
        checks["family_ui.vae_input returns (128, 4) for MOSSFET and vae_fits rejects 4-channel SDXL"] = (
            family_ui.vae_input(vae_path) == (128, 4)
            and not family_ui.vae_fits(vae_path, sdxl_stub)
        )

        loaded_moss = role_loader.load_vae(vae_path, by_cls["MOSSImage"])
        loaded_flux2 = role_loader.load_vae(vae_path, by_cls["Flux2"])
        anima_rejected = False
        try:
            role_loader.load_vae(vae_path, by_cls["Anima"])
        except RuntimeError:
            anima_rejected = True
        checks["role_loader.load_vae loads full MOSSFET for MOSSImage & Flux2 and rejects Anima"] = (
            isinstance(loaded_moss.first_stage_model.decoder.up[3].block[-1], mossfet_vae._ResnetTail)
            and isinstance(loaded_flux2.first_stage_model.decoder.up[3].block[-1], mossfet_vae._ResnetTail)
            and loaded_moss.latent_channels == 128
            and anima_rejected
        )

    return checks


def main():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [
            os.path.join(str(ROOT), "launch.py"),
            "--always-cpu",
            "--skip-prepare-environment",
            "--data-dir",
            data,
            "--no-download-sd-model",
        ]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_mossfet_vae():
    result = subprocess.run(
        [sys.executable, "-I", "-B", __file__],
        cwd=str(ROOT),
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
