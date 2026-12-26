"""End-to-end CPU integration tests for SDNQ quantization and attention in reForge.

Covers:
1. Full Gradio 6 `ui.create_ui()` mount (`Settings -> SDNQ Quantization`, `sd_unet_dtype`,
   `sd_text_encoder_dtype`, `attention_kernel`, lazy import hygiene).
2. `role_loader` integration (DiT `int8` and `uint4+svd`, `anima38b`/`mosstard` bundle splits
   preserved unquantized, already-quantized `comfy_quant`/`scaled_fp8`/GGUF skips with Notice,
   `load_dual_expert` cache invalidation, `Weights format` infotext).
3. `forge_loader` classic checkpoint integration (SDXL-like UNet + CLIP + VAE scoping,
   `SDNQOps.Conv2d` quantization when `sdnq_quantize_conv_layers=True`, built-in CLIP SDNQ,
   `_reload_checkpoint_unet` / `_reload_checkpoint_clip`).
4. `sd_text_encoder` + `role_loader.load_text_encoders` + `anima38b.load_qwen35_clip`
   integration (unquantized TE quantization, OpenCLIP conversion, `lm_head` protection,
   mixed multi-TE coexistence with `comfy_quant` and GGUF/`GGMLOps`).
5. `extensions-builtin/Lora/networks.py` integration (Tier 1 lossless side-channel on `<8-bit`
   SDNQ layers with stacked LoRAs, clone isolation, unpatch, `sdnq_lora_mode` hash tag; plus
   Tier 2 fallback for `>=8-bit` auto, DoRA, LoHa, fused QKV, and step-scheduled LoRA hooks).
6. `modules_forge/torch_compile.py` integration (eager-dequant SDNQ compiles cleanly while
   `use_quantized_matmul=True` hits the safety guard cleanly).
7. Model cache (`sd_models`), coalesced reload (`ui_settings` + `initialize_util`),
   `override_settings` early reload (`processing` + `api.CHECKPOINT_LOAD_OPTIONS`), and
   graceful fallback when the optional `sdnq` package is missing.
8. `attention_kernel == "sdnq"` end-to-end integration.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import types
import uuid
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import safetensors.torch
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Full Gradio 6 ui.create_ui() mount + lazy import hygiene
# ---------------------------------------------------------------------------

def _check_gradio_ui_mount() -> dict[str, bool]:
    import gradio as gr
    from modules import extensions, modelloader, scripts, shared, shared_options, ui, ui_settings
    from modules_forge import sdnq_quant

    checks: dict[str, bool] = {}

    no_sdnq_before = "sdnq" not in sys.modules

    extensions.list_extensions()
    modelloader.load_upscalers()
    scripts.load_scripts()

    with contextlib.redirect_stdout(io.StringIO()):
        demo = ui.create_ui()

    no_sdnq_after = "sdnq" not in sys.modules
    cfg = demo.get_config_file()

    # Collect mounted components by elem_id
    by_elem_id: dict[str, object] = {}
    for comp in demo.blocks.values():
        eid = getattr(comp, "elem_id", None)
        if eid:
            by_elem_id[eid] = comp

    # Verify "sdnq" is present in sd_unet_dtype, sd_text_encoder_dtype, and attention_kernel
    selector_ok = True
    for opt_key in ("sd_unet_dtype", "sd_text_encoder_dtype", "attention_kernel"):
        tpl = shared_options.options_templates.get(opt_key)
        tpl_choices = (tpl.component_args or {}).get("choices", []) if tpl is not None else []
        comp = by_elem_id.get(f"setting_{opt_key}")
        raw_choices = getattr(comp, "choices", []) if comp is not None else []
        comp_values = [c[1] if isinstance(c, (tuple, list)) and len(c) == 2 else c for c in raw_choices]
        if "sdnq" not in tpl_choices or "sdnq" not in comp_values:
            selector_ok = False
            print(f"FAIL selector {opt_key}: tpl={tpl_choices} comp={comp_values}", file=sys.stderr)

    # Verify Settings -> SDNQ Quantization section and EVERY Basic + Advanced + Attention control
    expected_controls = {
        "sdnq_status": gr.HTML,
        # Basic (6)
        "sdnq_weights_dtype": gr.Dropdown,
        "sdnq_quantized_matmul": gr.Dropdown,
        "sdnq_weights_dtype_te": gr.Dropdown,
        "sdnq_use_svd": gr.Checkbox,
        "sdnq_svd_rank": gr.Slider,
        "sdnq_quantize_on_gpu": gr.Checkbox,
        # Advanced (12)
        "sdnq_group_size": gr.Dropdown,
        "sdnq_use_hadamard": gr.Checkbox,
        "sdnq_hadamard_group_size": gr.Dropdown,
        "sdnq_use_codebook": gr.Checkbox,
        "sdnq_use_dynamic_quantization": gr.Checkbox,
        "sdnq_dynamic_loss_threshold": gr.Number,
        "sdnq_svd_steps": gr.Slider,
        "sdnq_dequantize_fp32": gr.Checkbox,
        "sdnq_lora_mode": gr.Radio,
        "sdnq_quantize_conv_layers": gr.Checkbox,
        "sdnq_quantize_embedding_layers": gr.Checkbox,
        "sdnq_modules_to_not_convert": gr.Textbox,
        # Attention (3)
        "sdnq_attn_dtype": gr.Radio,
        "sdnq_attn_smooth_k": gr.Checkbox,
        "sdnq_attn_hadamard": gr.Checkbox,
    }

    # All 18 sdnq_quant.SETTINGS_KEYS must be covered
    assert set(sdnq_quant.SETTINGS_KEYS) < set(expected_controls.keys())

    controls_ok = True
    for key, exp_cls in expected_controls.items():
        info = shared.opts.data_labels.get(key)
        comp = by_elem_id.get(f"setting_{key}")
        if info is None or info.section != ("sdnq", "SDNQ Quantization"):
            controls_ok = False
            print(f"FAIL section metadata for {key}: {getattr(info, 'section', None)}", file=sys.stderr)
        if not isinstance(comp, exp_cls):
            controls_ok = False
            print(f"FAIL mounted component for {key}: got {type(comp).__name__}, expected {exp_cls.__name__}", file=sys.stderr)

    # Check specific widget metadata/constraints
    w_dtype_comp = by_elem_id.get("setting_sdnq_weights_dtype")
    te_dtype_comp = by_elem_id.get("setting_sdnq_weights_dtype_te")
    svd_rank_comp = by_elem_id.get("setting_sdnq_svd_rank")
    svd_steps_comp = by_elem_id.get("setting_sdnq_svd_steps")
    status_comp = by_elem_id.get("setting_sdnq_status")
    status_html = str(getattr(status_comp, "value", "") or "")

    has_sdnq = importlib.util.find_spec("sdnq") is not None
    widgets_ok = (
        getattr(w_dtype_comp, "allow_custom_value", False) is True
        and getattr(te_dtype_comp, "allow_custom_value", False) is True
        and (getattr(svd_rank_comp, "minimum", None), getattr(svd_rank_comp, "maximum", None), getattr(svd_rank_comp, "step", None), getattr(svd_rank_comp, "value", None)) == (8, 256, 8, 32)
        and (getattr(svd_steps_comp, "minimum", None), getattr(svd_steps_comp, "maximum", None), getattr(svd_steps_comp, "step", None), getattr(svd_steps_comp, "value", None)) == (1, 32, 1, 8)
        and "SDNQ package:" in status_html
        and (("installed" in status_html and "not installed" not in status_html) if has_sdnq else ("not installed" in status_html))
        and ui_settings.from_ui_value("sdnq_group_size", "64") == 64
        and ui_settings.from_ui_value("sdnq_hadamard_group_size", "128") == 128
        and any("SDNQ Quantization" in str(c.get("props", {})) for c in cfg.get("components", []))
    )

    checks["Gradio 6 ui.create_ui() mounts Settings -> SDNQ Quantization (all Basic/Advanced/Attention controls + selectors) with zero eager sdnq import"] = (
        no_sdnq_before and no_sdnq_after and selector_ok and controls_ok and widgets_ok
    )
    return checks


# ---------------------------------------------------------------------------
# 2. role_loader integration
# ---------------------------------------------------------------------------

def _make_toy_dit_patcher(sd, model_options, *, with_bias=True):
    """Build a real tiny SDNQOps DiT BaseModel + ModelPatcher from `sd` and `model_options`."""
    import comfy.model_base
    import comfy.model_patcher
    import comfy.ops
    from comfy.quant_ops import QuantizedTensor

    ops = (model_options or {}).get("custom_operations") or comfy.ops.disable_weight_init

    class _ToyDiT(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([
                nn.ModuleDict({
                    "attn": nn.ModuleDict({"qkv": ops.Linear(256, 64, bias=with_bias, device="cpu", dtype=torch.bfloat16)}),
                    "mlp": nn.ModuleDict({"fc1": ops.Linear(256, 64, bias=False, device="cpu", dtype=torch.bfloat16)}),
                })
            ])
            self.final_layer = nn.ModuleDict({"linear": ops.Linear(256, 64, bias=False, device="cpu", dtype=torch.bfloat16)})
            self.time_in = nn.ModuleDict({"in_layer": ops.Linear(256, 64, bias=False, device="cpu", dtype=torch.bfloat16)})

        def forward(self, x):
            return self.blocks[0]["attn"]["qkv"](x) + self.blocks[0]["mlp"]["fc1"](x)

    class _ToyDiTBase(nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_model = _ToyDiT()
            self.model_config = types.SimpleNamespace(quant_config=None, unet_config={})
            self.device = torch.device("cpu")

        def get_dtype(self):
            return torch.bfloat16

    base = _ToyDiTBase()
    # Strip any diffusion_model prefix if present
    clean = {k.removeprefix("model.diffusion_model.").removeprefix("diffusion_model."): v for k, v in sd.items()}
    # Filter to keys that belong to our toy model
    missing, unexpected = base.diffusion_model.load_state_dict(clean, strict=True, assign=True)
    assert missing == [] and unexpected == [], f"Unexpected state_dict mismatch: missing={missing}, unexpected={unexpected}"
    patcher = comfy.model_patcher.ModelPatcher(base, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    return patcher


def _check_role_loader_integration() -> dict[str, bool]:
    import comfy.sd
    import comfy.utils
    from comfy.quant_ops import QuantizedTensor
    from modules import shared
    from modules_forge import anima38b, forge_loader, mosstard, role_loader

    checks: dict[str, bool] = {}
    cpu = torch.device("cpu")
    torch.manual_seed(101)

    def _base_dit_sd():
        return {
            "blocks.0.attn.qkv.weight": torch.randn((64, 256), dtype=torch.bfloat16),
            "blocks.0.attn.qkv.bias": torch.randn((64,), dtype=torch.bfloat16),
            "blocks.0.mlp.fc1.weight": torch.randn((64, 256), dtype=torch.bfloat16),
            "final_layer.linear.weight": torch.randn((64, 256), dtype=torch.bfloat16),
            "time_in.in_layer.weight": torch.randn((64, 256), dtype=torch.bfloat16),
        }

    # 2a. DiT on-the-fly quantization (`int8` and `uint4+svd`) + Weights format infotext + reload factory
    dit_modes_ok = []
    for label, opts_override, expected_fmt in (
        ("int8", {"sd_unet_dtype": "sdnq", "sdnq_weights_dtype": "int8", "sdnq_use_svd": False, "sdnq_quantize_on_gpu": False}, "sdnq int8 dequant"),
        ("uint4+svd", {"sd_unet_dtype": "sdnq", "sdnq_weights_dtype": "uint4", "sdnq_use_svd": True, "sdnq_svd_rank": 16, "sdnq_svd_steps": 2, "sdnq_quantize_on_gpu": False}, "sdnq uint4+svd dequant"),
    ):
        raw_sd = _base_dit_sd()
        captured_opts = []

        def _fake_load_diff(sd_in, model_options=None, metadata=None, disable_dynamic=False):
            captured_opts.append((dict(model_options or {}), disable_dynamic))
            return _make_toy_dit_patcher(sd_in, model_options)

        with mock.patch.dict(shared.opts.data, opts_override), \
             mock.patch.object(comfy.sd, "load_diffusion_model_state_dict", side_effect=_fake_load_diff), \
             contextlib.redirect_stdout(io.StringIO()):
            m_opts = role_loader.model_options(raw_sd, {}, "sdnq", cpu, filename=f"synth_{label}.safetensors")
            patcher = role_loader.load_diffusion_model(raw_sd, {}, "", m_opts, classic=True)

        dm = patcher.model.diffusion_model
        qkv_w = dm.blocks[0]["attn"]["qkv"].weight
        fc1_w = dm.blocks[0]["mlp"]["fc1"].weight
        final_w = dm.final_layer["linear"].weight
        time_w = dm.time_in["in_layer"].weight

        x = torch.randn((4, 256), dtype=torch.bfloat16)
        ref = F.linear(x, qkv_w.dequantize(), dm.blocks[0]["attn"]["qkv"].bias) + F.linear(x, fc1_w.dequantize())
        out = dm(x)

        # Weights format infotext via forge_loader.weights_info / native_roles / quant_modes
        qmodes = forge_loader.quant_modes(dm, cpu)
        winfo = forge_loader.weights_info(patcher.model, "sdnq", cpu)
        fake_family = types.SimpleNamespace(arch="dit")
        fake_fo = types.SimpleNamespace(unet=patcher, clip=None, vae=None)
        roles = forge_loader.native_roles(fake_family, fake_fo, cpu)
        winfo_roles = forge_loader.weights_info(patcher.model, "sdnq", cpu, roles)

        # Also exercise _reload_role_diffusion_model with saved options
        with tempfile.TemporaryDirectory() as td:
            fpath = os.path.join(td, f"dit_{label}.safetensors")
            safetensors.torch.save_file(raw_sd, fpath)
            with mock.patch.dict(shared.opts.data, opts_override), \
                 mock.patch.object(comfy.sd, "load_diffusion_model_state_dict", side_effect=_fake_load_diff), \
                 contextlib.redirect_stdout(io.StringIO()):
                p_with_file = role_loader.load_diffusion_model(raw_sd, {}, fpath, m_opts, classic=True)
                reload_fn, reload_args = p_with_file.cached_patcher_init
                reloaded = reload_fn(*reload_args, disable_dynamic=True)

        dit_modes_ok.append(
            m_opts.get("sdnq") is True
            and isinstance(qkv_w, QuantizedTensor) and qkv_w._layout_cls == "SDNQLayout" and not qkv_w.is_inference()
            and isinstance(fc1_w, QuantizedTensor) and fc1_w._layout_cls == "SDNQLayout"
            and not isinstance(final_w, QuantizedTensor) and final_w.dtype == torch.bfloat16
            and not isinstance(time_w, QuantizedTensor) and time_w.dtype == torch.bfloat16
            and torch.allclose(out, ref, atol=1e-4, rtol=1e-4)
            and expected_fmt in (winfo["text"] or "")
            and expected_fmt in (winfo_roles["text"] or "")
            and any(k.startswith("sdnq ") for k in qmodes)
            and isinstance(reloaded.model.diffusion_model.blocks[0]["attn"]["qkv"].weight, QuantizedTensor)
            and all(not p.requires_grad for p in reloaded.model.parameters())
        )
    checks["role_loader quantizes synthetic DiT on-the-fly (int8 & uint4+svd), skips sensitive layers, reports Weights format infotext, and reloads cleanly"] = all(dit_modes_ok)

    # 2b. anima38b v2 bundle and mosstard bundle splits are NOT quantized
    anima_w = torch.randn((128, 256), dtype=torch.bfloat16)
    anima_sd = dict(_base_dit_sd())
    anima_sd[f"{anima38b.CONNECTOR_PREFIX}proj.weight"] = anima_w
    anima_meta = {
        "architecture": anima38b.BUNDLE_ARCHITECTURE,
        "anima_v2_bundle_format": anima38b.BUNDLE_FORMAT,
    }
    attached_v2 = []

    def _capture_v2(patcher, bundle_sd, metadata, filename):
        attached_v2.append(bundle_sd)

    moss_engram = torch.randn((128, 256), dtype=torch.bfloat16)
    moss_sd = dict(_base_dit_sd())
    moss_sd[mosstard.EMBEDDED_ENGRAM_KEY] = moss_engram
    moss_meta = {"vocab_json": json.dumps({"artists": ["a"]})}
    attached_moss = []

    def _capture_moss(patcher, bundle, metadata, filename):
        attached_moss.append(bundle)

    with mock.patch.dict(shared.opts.data, {"sd_unet_dtype": "sdnq", "sdnq_weights_dtype": "int8", "sdnq_quantize_on_gpu": False}), \
         mock.patch.object(comfy.sd, "load_diffusion_model_state_dict", side_effect=lambda sd_in, model_options=None, **kw: _make_toy_dit_patcher(sd_in, model_options)), \
         mock.patch.object(anima38b, "attach_v2_bundle", side_effect=_capture_v2), \
         mock.patch.object(mosstard, "attach_mosstard_bundle", side_effect=_capture_moss), \
         contextlib.redirect_stdout(io.StringIO()):
        a_opts = role_loader.model_options(anima_sd, anima_meta, "sdnq", cpu, filename="anima_bundle.safetensors")
        a_patcher = role_loader.load_diffusion_model(anima_sd, anima_meta, "", a_opts, classic=True)
        m_opts2 = role_loader.model_options(moss_sd, moss_meta, "sdnq", cpu, filename="moss_bundle.safetensors")
        m_patcher = role_loader.load_diffusion_model(moss_sd, moss_meta, "", m_opts2, classic=True)

    checks["role_loader splits anima38b v2 and mosstard bundles BEFORE SDNQ quantization so bundle tensors stay unquantized"] = (
        len(attached_v2) == 1
        and "proj.weight" in attached_v2[0]
        and not isinstance(attached_v2[0]["proj.weight"], QuantizedTensor)
        and attached_v2[0]["proj.weight"] is anima_w
        and isinstance(a_patcher.model.diffusion_model.blocks[0]["attn"]["qkv"].weight, QuantizedTensor)
        and len(attached_moss) == 1
        and not isinstance(attached_moss[0]["tensor"], QuantizedTensor)
        and attached_moss[0]["tensor"] is moss_engram
        and isinstance(m_patcher.model.diffusion_model.blocks[0]["attn"]["qkv"].weight, QuantizedTensor)
    )

    # 2c. Already-quantized (comfy_quant / scaled_fp8 / GGUF) skipped with Notice
    already_q_cases = [
        ("comfy_quant.safetensors", {"blocks.0.attn.qkv.weight": torch.zeros((64, 256), dtype=torch.int8), "blocks.0.attn.qkv.comfy_quant": torch.zeros(1, dtype=torch.uint8)}, {}),
        ("scaled_fp8.safetensors", {"scaled_fp8": torch.zeros(1, dtype=torch.float32), "blocks.0.attn.qkv.weight": torch.zeros((64, 256), dtype=torch.float8_e4m3fn)}, {}),
        ("model-Q4_K.gguf", {"blocks.0.attn.qkv.weight": types.SimpleNamespace(tensor_type="Q4_K")}, {}),
    ]
    skip_q_ok = []
    with mock.patch.dict(shared.opts.data, {"sd_unet_dtype": "sdnq", "sdnq_weights_dtype": "int8"}):
        for fname, q_sd, q_meta in already_q_cases:
            buf = io.StringIO()
            with redirect_stdout(buf):
                opts_q = role_loader.model_options(q_sd, q_meta, "sdnq", cpu, filename=fname)
            text = buf.getvalue()
            skip_q_ok.append("sdnq" not in opts_q and "Notice:" in text and "keep their format" in text)
    checks["role_loader skips already-quantized comfy_quant, scaled_fp8, and GGUF files with Notice"] = all(skip_q_ok)

    # 2d. load_dual_expert cache key invalidates on SDNQ knob change
    with tempfile.TemporaryDirectory() as td:
        expert_path = os.path.join(td, "low_noise.safetensors")
        safetensors.torch.save_file({"blocks.0.attn.qkv.weight": torch.randn((64, 256), dtype=torch.bfloat16)}, expert_path)

        load_count = [0]

        def _fake_load_expert(sd_in, meta_in, fname, opts_in, classic=False):
            load_count[0] += 1
            p = _make_toy_dit_patcher(_base_dit_sd(), {"custom_operations": None})
            p.model.model_config = types.SimpleNamespace(quant_config=None, unet_config={})
            p._load_seq = load_count[0]
            return p

        ref_patcher = _make_toy_dit_patcher(_base_dit_sd(), {"custom_operations": None})
        sd_model = types.SimpleNamespace(
            forge_objects=types.SimpleNamespace(unet=ref_patcher),
            forge_objects_original=types.SimpleNamespace(unet=ref_patcher),
        )
        fam = types.SimpleNamespace(name="Wan22", kind="video", compile_verified=False)

        with mock.patch.object(role_loader, "resolve_dual_expert", return_value=expert_path), \
             mock.patch.object(role_loader, "reject", lambda p: None), \
             mock.patch.object(role_loader, "load_diffusion_model", side_effect=_fake_load_expert), \
             mock.patch.object(forge_loader, "apply_attention_override", lambda u: None), \
             mock.patch("modules_forge.torch_compile.wanted", return_value=False), \
             mock.patch("modules_forge.multigpu.resolve_unet_device", return_value=cpu), \
             contextlib.redirect_stdout(io.StringIO()):
            with mock.patch.dict(shared.opts.data, {"sd_unet_dtype": "sdnq", "sdnq_weights_dtype": "int8", "sdnq_use_svd": False, "sdnq_svd_rank": 32}):
                role_loader.load_dual_expert(sd_model, "low_noise", fam, "sdnq")
                c1 = load_count[0]
                role_loader.load_dual_expert(sd_model, "low_noise", fam, "sdnq")
                c2 = load_count[0]  # cache hit!
            with mock.patch.dict(shared.opts.data, {"sd_unet_dtype": "sdnq", "sdnq_weights_dtype": "uint4", "sdnq_use_svd": False, "sdnq_svd_rank": 32}):
                role_loader.load_dual_expert(sd_model, "low_noise", fam, "sdnq")
                c3 = load_count[0]  # invalidated by dtype change!
            with mock.patch.dict(shared.opts.data, {"sd_unet_dtype": "sdnq", "sdnq_weights_dtype": "uint4", "sdnq_use_svd": True, "sdnq_svd_rank": 16}):
                role_loader.load_dual_expert(sd_model, "low_noise", fam, "sdnq")
                c4 = load_count[0]  # invalidated by SVD change!
            with mock.patch.dict(shared.opts.data, {"sd_unet_dtype": "sdnq", "sdnq_weights_dtype": "uint4", "sdnq_use_svd": True, "sdnq_svd_rank": 64}):
                role_loader.load_dual_expert(sd_model, "low_noise", fam, "sdnq")
                c5 = load_count[0]  # invalidated by svd_rank change!

    checks["role_loader.load_dual_expert hits cache when unchanged and invalidates on SDNQ knob changes"] = (
        (c1, c2, c3, c4, c5) == (1, 1, 2, 3, 4)
    )
    return checks


# ---------------------------------------------------------------------------
# 3. forge_loader classic checkpoint integration
# ---------------------------------------------------------------------------

def _make_toy_sdxl_checkpoint_sd():
    torch.manual_seed(303)
    return {
        # UNet linear + conv2d + skipped sensitive layers
        "model.diffusion_model.input_blocks.1.1.proj.weight": torch.randn((64, 256), dtype=torch.bfloat16),
        "model.diffusion_model.input_blocks.1.1.proj.bias": torch.randn((64,), dtype=torch.bfloat16),
        "model.diffusion_model.input_blocks.1.0.in_layers.2.weight": torch.randn((64, 64, 3, 3), dtype=torch.bfloat16),
        "model.diffusion_model.input_blocks.1.0.in_layers.2.bias": torch.randn((64,), dtype=torch.bfloat16),
        "model.diffusion_model.conv_in.weight": torch.randn((64, 64, 3, 3), dtype=torch.bfloat16),
        "model.diffusion_model.time_embed.0.weight": torch.randn((64, 256), dtype=torch.bfloat16),
        # CLIP (conditioner.embedders.0.*)
        "conditioner.embedders.0.transformer.text_model.encoder.layers.0.mlp.fc1.weight": torch.randn((64, 256), dtype=torch.float16),
        "conditioner.embedders.0.transformer.text_model.encoder.layers.0.mlp.fc1.bias": torch.randn((64,), dtype=torch.float16),
        # VAE (first_stage_model.*) — include a large 2D weight to prove VAE is never quantized
        "first_stage_model.encoder.mid.attn_1.q.weight": torch.randn((64, 256), dtype=torch.float16),
        "first_stage_model.decoder.conv_out.weight": torch.randn((3, 64, 3, 3), dtype=torch.float16),
    }


def _make_toy_sdxl_model_config():
    import comfy.model_patcher
    import comfy.ops
    from comfy.supported_models_base import ClipTarget

    class _ToySDXLUNet(nn.Module):
        def __init__(self, ops):
            super().__init__()
            self.proj = ops.Linear(256, 64, bias=True, device="cpu", dtype=torch.bfloat16)
            self.block_conv = ops.Conv2d(64, 64, kernel_size=3, padding=1, bias=True, device="cpu", dtype=torch.bfloat16)
            self.conv_in = ops.Conv2d(64, 64, kernel_size=3, padding=1, bias=False, device="cpu", dtype=torch.bfloat16)
            self.time_embed = ops.Linear(256, 64, bias=False, device="cpu", dtype=torch.bfloat16)

    class _ToySDXLBase(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.model_config = cfg
            ops = cfg.custom_operations or comfy.ops.disable_weight_init
            self.diffusion_model = _ToySDXLUNet(ops)
            self.device = torch.device("cpu")

        def get_dtype(self):
            return torch.bfloat16

        def load_model_weights(self, sd, unet_prefix="", assign=False):
            key_map = {
                f"{unet_prefix}input_blocks.1.1.proj.weight": "proj.weight",
                f"{unet_prefix}input_blocks.1.1.proj.bias": "proj.bias",
                f"{unet_prefix}input_blocks.1.0.in_layers.2.weight": "block_conv.weight",
                f"{unet_prefix}input_blocks.1.0.in_layers.2.bias": "block_conv.bias",
                f"{unet_prefix}conv_in.weight": "conv_in.weight",
                f"{unet_prefix}time_embed.0.weight": "time_embed.weight",
            }
            sub = {dst: sd[src] for src, dst in key_map.items() if src in sd}
            missing, unexpected = self.diffusion_model.load_state_dict(sub, strict=True, assign=assign)
            assert missing == [] and unexpected == [], (missing, unexpected)

    class _ToyTokenizer:
        def __init__(self, embedding_directory=None, tokenizer_data=None):
            self.tokenizer_data = tokenizer_data or {}

    class _ToyClipModule(nn.Module):
        def __init__(self, device="cpu", dtype=None, model_options=None, **kw):
            super().__init__()
            ops = (model_options or {}).get("custom_operations") or comfy.ops.disable_weight_init
            self.clip_l = nn.Module()
            self.clip_l.transformer = nn.Module()
            self.clip_l.transformer.text_model = nn.Module()
            self.clip_l.transformer.text_model.encoder = nn.Module()
            layer0 = nn.Module()
            layer0.mlp = nn.Module()
            layer0.mlp.fc1 = ops.Linear(256, 64, bias=True, device=device, dtype=dtype or torch.float16)
            self.clip_l.transformer.text_model.encoder.layers = nn.ModuleList([layer0])
            self.dtypes = {dtype or torch.float16}
            self.disable_offload = False

        @property
        def fc1(self):
            return self.clip_l.transformer.text_model.encoder.layers[0].mlp.fc1

        def load_sd(self, sd, full_model=False):
            return self.load_state_dict(sd, strict=False, assign=getattr(self, "can_assign_sd", False))

        def encode_token_weights(self, x):
            return self.fc1(x)

    class _ToyModelConfig:
        supported_inference_dtypes = [torch.bfloat16, torch.float16, torch.float32]
        quant_config = None
        clip_vision_prefix = None
        vae_key_prefix = ["first_stage_model."]
        unet_config = {}
        custom_operations = None

        def set_inference_dtype(self, unet_dtype, manual_cast_dtype, device=None):
            self.unet_dtype = unet_dtype
            self.manual_cast_dtype = manual_cast_dtype

        def get_model(self, sd, prefix="", device=None):
            return _ToySDXLBase(self)

        def process_vae_state_dict(self, sd):
            return sd

        def clip_target(self, state_dict=None):
            return ClipTarget(_ToyTokenizer, _ToyClipModule)

        def process_clip_state_dict(self, sd):
            out = {}
            for k, v in sd.items():
                if k.startswith("conditioner.embedders.0."):
                    out["clip_l." + k[len("conditioner.embedders.0."):]] = v
            return out

    return _ToyModelConfig()


def _check_forge_loader_checkpoint_integration() -> dict[str, bool]:
    import comfy.model_detection
    import comfy.sd
    from comfy.quant_ops import QuantizedTensor
    from modules import shared
    from modules_forge import forge_loader

    checks: dict[str, bool] = {}
    cpu = torch.device("cpu")

    # Helper capturing VAE state_dict passed into comfy.sd.VAE
    captured_vae_sds = []

    class _FakeVAE:
        def __init__(self, sd=None, metadata=None, device=None, **kw):
            captured_vae_sds.append(dict(sd or {}))
            self.first_stage_model = nn.Identity()
            self.vae_dtype = torch.float16
            self.device = cpu

    # 3a. Diffusion SDNQ only (conv=False) -> strictly scoped to unet_prefix, CLIP & VAE untouched
    ckpt_sd_a = _make_toy_sdxl_checkpoint_sd()
    orig_clip_w = ckpt_sd_a["conditioner.embedders.0.transformer.text_model.encoder.layers.0.mlp.fc1.weight"]
    orig_vae_w = ckpt_sd_a["first_stage_model.encoder.mid.attn_1.q.weight"]
    captured_vae_sds.clear()

    with mock.patch.dict(shared.opts.data, {
        "sd_unet_dtype": "sdnq",
        "sd_text_encoder_dtype": "Automatic",
        "sdnq_weights_dtype": "int8",
        "sdnq_quantize_conv_layers": False,
        "sdnq_quantize_on_gpu": False,
    }), mock.patch.object(comfy.model_detection, "unet_prefix_from_state_dict", return_value="model.diffusion_model."), \
         mock.patch.object(comfy.model_detection, "model_config_from_unet", side_effect=lambda *a, **kw: _make_toy_sdxl_model_config()), \
         mock.patch.object(comfy.sd, "VAE", _FakeVAE), \
         contextlib.redirect_stdout(io.StringIO()):
        unet_a, clip_a, vae_a, _ = forge_loader.load_checkpoint(
            ckpt_sd_a,
            {},
            {"load_device": cpu, "offload_device": cpu, "sdnq": True},
            output_clip=True,
            compile_at_load=False,
            te_model_options={"load_device": cpu, "offload_device": cpu},
            filename="synth_sdxl.safetensors",
        )

    dm_a = unet_a.model.diffusion_model
    clip_a_w = clip_a.cond_stage_model.fc1.weight
    vae_a_w = captured_vae_sds[0]["encoder.mid.attn_1.q.weight"]
    checks["forge_loader.load_checkpoint scopes diffusion SDNQ strictly to unet_prefix leaving CLIP and VAE untouched"] = (
        isinstance(dm_a.proj.weight, QuantizedTensor) and dm_a.proj.weight._layout_cls == "SDNQLayout"
        and not isinstance(dm_a.block_conv.weight, QuantizedTensor)
        and not isinstance(dm_a.time_embed.weight, QuantizedTensor)
        and not isinstance(clip_a_w, QuantizedTensor) and torch.equal(clip_a_w, orig_clip_w)
        and not isinstance(vae_a_w, QuantizedTensor) and vae_a_w is orig_vae_w
    )

    # 3b. Diffusion SDNQ with sdnq_quantize_conv_layers=True -> SDNQOps.Conv2d quantizes 4D Conv2d, skips conv_in
    ckpt_sd_b = _make_toy_sdxl_checkpoint_sd()
    captured_vae_sds.clear()
    with mock.patch.dict(shared.opts.data, {
        "sd_unet_dtype": "sdnq",
        "sd_text_encoder_dtype": "Automatic",
        "sdnq_weights_dtype": "int8",
        "sdnq_quantize_conv_layers": True,
        "sdnq_quantize_on_gpu": False,
    }), mock.patch.object(comfy.model_detection, "unet_prefix_from_state_dict", return_value="model.diffusion_model."), \
         mock.patch.object(comfy.model_detection, "model_config_from_unet", side_effect=lambda *a, **kw: _make_toy_sdxl_model_config()), \
         mock.patch.object(comfy.sd, "VAE", _FakeVAE), \
         contextlib.redirect_stdout(io.StringIO()):
        unet_b, clip_b, _, _ = forge_loader.load_checkpoint(
            ckpt_sd_b,
            {},
            {"load_device": cpu, "offload_device": cpu, "sdnq": True},
            output_clip=True,
            compile_at_load=False,
            te_model_options={"load_device": cpu, "offload_device": cpu},
            filename="synth_sdxl_conv.safetensors",
        )

    dm_b = unet_b.model.diffusion_model
    x_img = torch.randn((1, 64, 6, 6), dtype=torch.bfloat16)
    conv_out = dm_b.block_conv(x_img)
    conv_ref = F.conv2d(x_img, dm_b.block_conv.weight.dequantize(), dm_b.block_conv.bias, padding=1)
    checks["forge_loader classic checkpoint with sdnq_quantize_conv_layers=True quantizes 4D Conv2d via SDNQOps.Conv2d and skips conv_in"] = (
        isinstance(dm_b.block_conv.weight, QuantizedTensor)
        and dm_b.block_conv.weight._layout_cls == "SDNQLayout"
        and tuple(dm_b.block_conv.weight.shape) == (64, 64, 3, 3)
        and not isinstance(dm_b.conv_in.weight, QuantizedTensor)
        and not isinstance(clip_b.cond_stage_model.fc1.weight, QuantizedTensor)
        and torch.allclose(conv_out, conv_ref, atol=1e-4, rtol=1e-4)
    )

    # 3c. Diffusion SDNQ (uint4) + built-in CLIP SDNQ (int8 via sdnq_weights_dtype_te) + reload factories
    ckpt_sd_c = _make_toy_sdxl_checkpoint_sd()
    captured_vae_sds.clear()
    with tempfile.TemporaryDirectory() as td:
        ckpt_path = os.path.join(td, "synth_sdxl_both.safetensors")
        safetensors.torch.save_file(ckpt_sd_c, ckpt_path)
        with mock.patch.dict(shared.opts.data, {
            "sd_unet_dtype": "sdnq",
            "sd_text_encoder_dtype": "sdnq",
            "sdnq_weights_dtype": "uint4",
            "sdnq_weights_dtype_te": "int8",
            "sdnq_quantize_conv_layers": False,
            "sdnq_quantize_on_gpu": False,
        }), mock.patch.object(comfy.model_detection, "unet_prefix_from_state_dict", return_value="model.diffusion_model."), \
             mock.patch.object(comfy.model_detection, "model_config_from_unet", side_effect=lambda *a, **kw: _make_toy_sdxl_model_config()), \
             mock.patch.object(comfy.sd, "VAE", _FakeVAE), \
             contextlib.redirect_stdout(io.StringIO()):
            unet_c, clip_c, _, _ = forge_loader.load_checkpoint(
                ckpt_sd_c,
                {},
                {"load_device": cpu, "offload_device": cpu, "sdnq": True},
                output_clip=True,
                compile_at_load=False,
                te_model_options={"load_device": cpu, "offload_device": cpu, "sdnq": True},
                filename=ckpt_path,
            )
            reloaded_unet = forge_loader._reload_checkpoint_unet(
                ckpt_path, {"load_device": cpu, "offload_device": cpu, "sdnq": True}, disable_dynamic=True
            )
            reloaded_clip_patcher = forge_loader._reload_checkpoint_clip(
                ckpt_path, {"load_device": cpu, "offload_device": cpu, "sdnq": True}, disable_dynamic=True
            )

    unet_c_w = unet_c.model.diffusion_model.proj.weight
    clip_c_w = clip_c.cond_stage_model.fc1.weight
    vae_c_w = captured_vae_sds[0]["encoder.mid.attn_1.q.weight"]
    checks["forge_loader quantizes built-in checkpoint CLIP independently when sd_text_encoder_dtype=sdnq (keeping VAE untouched) and reloads both UNet and CLIP cleanly"] = (
        isinstance(unet_c_w, QuantizedTensor) and unet_c_w._params.dequantizer.weights_dtype == "uint4"
        and isinstance(clip_c_w, QuantizedTensor) and clip_c_w._params.dequantizer.weights_dtype == "int8"
        and not isinstance(vae_c_w, QuantizedTensor)
        and isinstance(reloaded_unet.model.diffusion_model.proj.weight, QuantizedTensor)
        and isinstance(reloaded_clip_patcher.model.fc1.weight, QuantizedTensor)
    )
    return checks


# ---------------------------------------------------------------------------
# 4. sd_text_encoder + role_loader.load_text_encoders + anima38b integration
# ---------------------------------------------------------------------------

def _check_text_encoder_integration() -> dict[str, bool]:
    import comfy.model_detection
    import comfy.ops
    import comfy.sd
    import comfy.utils
    from comfy.quant_ops import QuantizedTensor
    from comfy.supported_models_base import ClipTarget
    from modules import sd_text_encoder, shared
    from modules_forge import anima38b, role_loader
    from modules_forge.gguf import ops as gguf_ops, reader as gguf_reader

    checks: dict[str, bool] = {}
    cpu = torch.device("cpu")
    torch.manual_seed(404)

    with tempfile.TemporaryDirectory() as td:
        # Unquantized TE 1 with lm_head (must be moved to model.lm_head.weight and NOT quantized)
        te1_path = os.path.join(td, "te1_bf16.safetensors")
        safetensors.torch.save_file(
            {
                "text_model.encoder.layers.0.mlp.fc1.weight": torch.randn((64, 256), dtype=torch.bfloat16),
                "lm_head.weight": torch.randn((64, 256), dtype=torch.bfloat16),
            },
            te1_path,
        )
        # Unquantized TE 2 (simple dense BF16)
        te2_path = os.path.join(td, "te2_bf16.safetensors")
        safetensors.torch.save_file(
            {
                "text_model.encoder.layers.0.mlp.fc2.weight": torch.randn((64, 256), dtype=torch.bfloat16),
            },
            te2_path,
        )
        # Already-quantized TE (comfy_quant)
        te_q_path = os.path.join(td, "te_already_q.safetensors")
        q_json = torch.tensor(list(json.dumps({"format": "int8_tensorwise"}).encode("utf-8")), dtype=torch.uint8)
        safetensors.torch.save_file(
            {
                "text_model.encoder.layers.0.mlp.fc1.weight": torch.zeros((64, 256), dtype=torch.int8),
                "text_model.encoder.layers.0.mlp.fc1.weight_scale": torch.ones((64, 1), dtype=torch.float32),
                "text_model.encoder.layers.0.mlp.fc1.comfy_quant": q_json,
            },
            te_q_path,
        )
        # Dummy GGUF path (we mock gguf.reader.load_text_encoder + require)
        te_gguf_path = os.path.join(td, "te_q4.gguf")
        Path(te_gguf_path).write_bytes(b"GGUF")

        # 4a. role_loader.load_text_encoders: single unquantized TE + clean reload_options + _reload_role_text_encoders
        captured_calls = []

        def _fake_load_te_sds(state_dicts, embedding_directory=None, clip_type=None, model_options=None, tokenizer_data=None, disable_dynamic=False):
            captured_calls.append((state_dicts, dict(model_options or {}), disable_dynamic))
            ops = (model_options or {}).get("custom_operations") or comfy.ops.disable_weight_init
            mod = nn.Module()
            mod.fc1 = ops.Linear(256, 64, bias=False, device="cpu", dtype=torch.bfloat16)
            w = state_dicts[0].get("text_model.encoder.layers.0.mlp.fc1.weight")
            if isinstance(w, torch.Tensor):
                mod.fc1.load_state_dict({"weight": w}, strict=True, assign=True)
            patcher = comfy.model_patcher.ModelPatcher(mod, load_device=cpu, offload_device=cpu)
            return types.SimpleNamespace(cond_stage_model=mod, patcher=patcher)

        fam = types.SimpleNamespace(name="Flux", label="Flux", cls="Flux", clip_type="FLUX", te_expected=None)

        with mock.patch.dict(shared.opts.data, {
            "sd_text_encoder_dtype": "sdnq",
            "sdnq_weights_dtype": "int8",
            "sdnq_weights_dtype_te": "uint4",
            "sdnq_quantize_on_gpu": False,
        }), mock.patch.object(comfy.sd, "load_text_encoder_state_dicts", side_effect=_fake_load_te_sds), \
             contextlib.redirect_stdout(io.StringIO()):
            clip_single = role_loader.load_text_encoders([te1_path], fam, options={"load_device": cpu})
            reload_fn, reload_args = clip_single.patcher.cached_patcher_init
            reloaded_te_patcher = reload_fn(*reload_args, disable_dynamic=True)

        sds_single, opts_single, _ = captured_calls[0]
        fc1_q = sds_single[0]["text_model.encoder.layers.0.mlp.fc1.weight"]
        lm_head_w = sds_single[0].get("model.lm_head.weight")
        reload_saved_opts = reload_args[2]

        single_te_ok = (
            isinstance(fc1_q, QuantizedTensor)
            and fc1_q._layout_cls == "SDNQLayout"
            and fc1_q._params.dequantizer.weights_dtype == "uint4"
            and lm_head_w is not None and not isinstance(lm_head_w, QuantizedTensor)
            and "lm_head.weight" not in sds_single[0]
            and opts_single.get("custom_operations") is not None
            and "custom_operations" not in reload_saved_opts
            and isinstance(clip_single.cond_stage_model.fc1.weight, QuantizedTensor)
            and isinstance(reloaded_te_patcher.model.fc1.weight, QuantizedTensor)
        )

        # 4b. Mixed multi-TE coexistence: unquantized TE + already-quantized comfy_quant TE
        captured_calls.clear()
        mixed_buf = io.StringIO()
        with mock.patch.dict(shared.opts.data, {
            "sd_text_encoder_dtype": "sdnq",
            "sdnq_weights_dtype_te": "int8",
            "sdnq_quantize_on_gpu": False,
        }), mock.patch.object(comfy.sd, "load_text_encoder_state_dicts", side_effect=_fake_load_te_sds), \
             redirect_stdout(mixed_buf):
            role_loader.load_text_encoders([te1_path, te_q_path], fam, options={"load_device": cpu})

        sds_mixed, opts_mixed, _ = captured_calls[0]
        mixed_cq_ok = (
            isinstance(sds_mixed[0]["text_model.encoder.layers.0.mlp.fc1.weight"], QuantizedTensor)
            and sds_mixed[0]["text_model.encoder.layers.0.mlp.fc1.weight"]._layout_cls == "SDNQLayout"
            and not isinstance(sds_mixed[1]["text_model.encoder.layers.0.mlp.fc1.weight"], QuantizedTensor)
            and sds_mixed[1]["text_model.encoder.layers.0.mlp.fc1.weight"].dtype == torch.int8
            and "Notice:" in mixed_buf.getvalue()
            and opts_mixed.get("custom_operations") is not None
        )

        # 4c. Mixed multi-TE coexistence: unquantized safetensors TE + GGUF TE (SDNQOps(base_ops=GGMLOps))
        captured_calls.clear()
        fake_gguf_tensor = torch.zeros((64, 256), dtype=torch.uint8)
        fake_gguf_tensor.tensor_type = "Q4_K"

        with mock.patch.dict(shared.opts.data, {
            "sd_text_encoder_dtype": "sdnq",
            "sdnq_weights_dtype_te": "int8",
            "sdnq_quantize_on_gpu": False,
        }), mock.patch.object(role_loader, "reject", lambda p: None), \
             mock.patch("modules_forge.gguf.require", lambda p: None), \
             mock.patch.object(gguf_reader, "load_text_encoder", return_value=({"gguf_proj.weight": fake_gguf_tensor}, {})), \
             mock.patch.object(gguf_reader, "label", return_value="Q4_K"), \
             mock.patch("modules_forge.gguf.patcher.classic_notice", lambda: None), \
             mock.patch("modules_forge.gguf.patcher.adopt", lambda *a, **kw: None), \
             mock.patch.object(comfy.sd, "load_text_encoder_state_dicts", side_effect=_fake_load_te_sds), \
             contextlib.redirect_stdout(io.StringIO()):
            role_loader.load_text_encoders([te1_path, te_gguf_path], fam, options={"load_device": cpu})

        sds_gguf, opts_gguf, _ = captured_calls[0]
        combined_ops = opts_gguf.get("custom_operations")
        mixed_gguf_ok = (
            combined_ops is not None
            and issubclass(combined_ops, gguf_ops.GGMLOps)
            and isinstance(sds_gguf[0]["text_model.encoder.layers.0.mlp.fc1.weight"], QuantizedTensor)
            and getattr(sds_gguf[1]["gguf_proj.weight"], "tensor_type", None) == "Q4_K"
        )

        # 4d. sd_text_encoder: standalone loose CLIP, dual SDXL CLIP, and checkpoint-extracted CLIP
        captured_calls.clear()
        with mock.patch.dict(shared.opts.data, {
            "sd_text_encoder_dtype": "sdnq",
            "sdnq_weights_dtype_te": "uint4",
            "sdnq_quantize_on_gpu": False,
        }), mock.patch.object(comfy.sd, "load_text_encoder_state_dicts", side_effect=_fake_load_te_sds), \
             contextlib.redirect_stdout(io.StringIO()):
            standalone_clip = sd_text_encoder._load_loose_clip_with_sdnq([te1_path], td)
            s_reload_fn, s_reload_args = standalone_clip.patcher.cached_patcher_init
            s_reloaded = s_reload_fn(*s_reload_args, disable_dynamic=True)

            dual_clip = sd_text_encoder._load_sdxl_dual_clip([te1_path, te2_path], td)

        # CheckpointTextEncoder._load_clip_from_checkpoint path
        ckpt_te_path = os.path.join(td, "ckpt_for_te.safetensors")
        safetensors.torch.save_file(_make_toy_sdxl_checkpoint_sd(), ckpt_te_path)
        te_info = sd_text_encoder.TextEncoderInfo(filename=ckpt_te_path, title="ckpt_for_te", model_name="ckpt_for_te")
        te_loader = sd_text_encoder.CheckpointTextEncoder(te_info, family=None)
        with mock.patch.dict(shared.opts.data, {
            "sd_text_encoder_dtype": "sdnq",
            "sdnq_weights_dtype_te": "int8",
            "sdnq_quantize_on_gpu": False,
        }), mock.patch.object(comfy.model_detection, "unet_prefix_from_state_dict", return_value="model.diffusion_model."), \
             mock.patch.object(comfy.model_detection, "model_config_from_unet", side_effect=lambda *a, **kw: _make_toy_sdxl_model_config()), \
             contextlib.redirect_stdout(io.StringIO()):
            ckpt_clip = te_loader._load_clip_from_checkpoint(disable_dynamic=True)

        sd_te_paths_ok = (
            isinstance(standalone_clip.cond_stage_model.fc1.weight, QuantizedTensor)
            and isinstance(s_reloaded.model.fc1.weight, QuantizedTensor)
            and isinstance(dual_clip.cond_stage_model.fc1.weight, QuantizedTensor)
            and isinstance(captured_calls[-1][0][0]["text_model.encoder.layers.0.mlp.fc1.weight"], QuantizedTensor)
            and isinstance(captured_calls[-1][0][1]["text_model.encoder.layers.0.mlp.fc2.weight"], QuantizedTensor)
            and isinstance(ckpt_clip.cond_stage_model.fc1.weight, QuantizedTensor)
            and ckpt_clip.cond_stage_model.fc1.weight._params.dequantizer.weights_dtype == "int8"
        )

        # 4e. anima38b.load_qwen35_clip cache key invalidation on SDNQ TE knob change
        qwen_path = os.path.join(td, "qwen35_4b.safetensors")
        safetensors.torch.save_file(
            {"model.layers.0.mlp.gate_proj.weight": torch.randn((64, 256), dtype=torch.bfloat16)},
            qwen_path,
        )
        qwen_calls = []

        def _fake_qwen_clip(target=None, state_dict=None, model_options=None, **kw):
            qwen_calls.append((state_dict[0], dict(model_options or {})))
            return types.SimpleNamespace(seq=len(qwen_calls))

        anima38b.clear_cache()
        try:
            with mock.patch.object(anima38b, "find_qwen35_4b", return_value=qwen_path), \
                 mock.patch("modules_forge.multigpu.resolve_text_encoder_device", return_value=cpu), \
                 mock.patch.object(comfy.sd, "CLIP", side_effect=_fake_qwen_clip), \
                 contextlib.redirect_stdout(io.StringIO()):
                with mock.patch.dict(shared.opts.data, {"sd_text_encoder_dtype": "sdnq", "sdnq_weights_dtype_te": "int8", "sdnq_quantize_on_gpu": False}):
                    q1 = anima38b.load_qwen35_clip()
                    q2 = anima38b.load_qwen35_clip()  # cache hit
                with mock.patch.dict(shared.opts.data, {"sd_text_encoder_dtype": "sdnq", "sdnq_weights_dtype_te": "uint4", "sdnq_quantize_on_gpu": False}):
                    q3 = anima38b.load_qwen35_clip()  # invalidated by TE dtype change!
        finally:
            anima38b.clear_cache()

        qwen_cache_ok = (
            q1 is q2 and q3 is not q1 and len(qwen_calls) == 2
            and isinstance(qwen_calls[0][0]["model.layers.0.mlp.gate_proj.weight"], QuantizedTensor)
            and qwen_calls[0][0]["model.layers.0.mlp.gate_proj.weight"]._params.dequantizer.weights_dtype == "int8"
            and qwen_calls[1][0]["model.layers.0.mlp.gate_proj.weight"]._params.dequantizer.weights_dtype == "uint4"
            and qwen_calls[0][1].get("custom_operations") is not None
        )

    checks["role_loader.load_text_encoders + sd_text_encoder + anima38b.load_qwen35_clip quantize TE weights, coexist with comfy_quant/GGUF, and invalidate cache cleanly"] = (
        single_te_ok and mixed_cq_ok and mixed_gguf_ok and sd_te_paths_ok and qwen_cache_ok
    )
    return checks


# ---------------------------------------------------------------------------
# 5. extensions-builtin/Lora/networks.py integration (Tier 1 + Tier 2 + hooks)
# ---------------------------------------------------------------------------

def _check_lora_networks_integration() -> dict[str, bool]:
    lora_ext = str(ROOT / "extensions-builtin" / "Lora")
    if lora_ext not in sys.path:
        sys.path.insert(0, lora_ext)

    import network
    import networks
    import comfy.conds
    import comfy.latent_formats
    import comfy.model_base
    import comfy.model_patcher
    import comfy.model_sampling
    import comfy.samplers
    from comfy.patcher_extension import WrapperExecutor, WrappersMP
    from modules import sd_models, shared
    from modules_forge import lora_hooks, sampling_host, sdnq_ops, sdnq_quant, unet_patcher

    checks: dict[str, bool] = {}
    cpu = torch.device("cpu")
    torch.manual_seed(505)

    cfg_u4 = sdnq_quant.SDNQRuntimeConfig(weights_dtype="uint4", quantize_on_gpu=False)
    cfg_i8 = sdnq_quant.SDNQRuntimeConfig(weights_dtype="int8", quantize_on_gpu=False)
    ops = sdnq_ops.make_sdnq_ops(cfg_u4)

    qt_proj = sdnq_quant.quantize_weight_tensor(torch.randn((256, 256), dtype=torch.bfloat16), cfg_u4, quant_device="cpu", return_device="cpu")
    qt_fc1 = sdnq_quant.quantize_weight_tensor(torch.randn((64, 256), dtype=torch.bfloat16), cfg_u4, quant_device="cpu", return_device="cpu")
    qt_lin1 = sdnq_quant.quantize_weight_tensor(torch.randn((192, 256), dtype=torch.bfloat16), cfg_u4, quant_device="cpu", return_device="cpu")
    qt_i8 = sdnq_quant.quantize_weight_tensor(torch.randn((64, 256), dtype=torch.bfloat16), cfg_i8, quant_device="cpu", return_device="cpu")
    qt_clip_fc1 = sdnq_quant.quantize_weight_tensor(torch.randn((64, 256), dtype=torch.bfloat16), cfg_u4, quant_device="cpu", return_device="cpu")
    proj_bias = torch.randn((256,), dtype=torch.bfloat16)

    class _ToySDNQUnetInner(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([
                nn.ModuleDict({
                    "attn": nn.ModuleDict({"proj": ops.Linear(256, 256, bias=True, device="cpu", dtype=torch.bfloat16)}),
                    "mlp": nn.ModuleDict({"fc1": ops.Linear(256, 64, bias=False, device="cpu", dtype=torch.bfloat16)}),
                    "linear1": ops.Linear(256, 192, bias=False, device="cpu", dtype=torch.bfloat16),
                    "dense_i8": ops.Linear(256, 64, bias=False, device="cpu", dtype=torch.bfloat16),
                })
            ])
            self.dtype = torch.bfloat16

        def forward(self, x, t=None, **kw):
            blk = self.blocks[0]
            return blk["attn"]["proj"](x)

    # Subclass comfy.model_base.Flux so comfy.lora.model_lora_keys_unet emits fused-QKV tuple
    # `diffusion_model.blocks.0.linear1_qkv` -> (`diffusion_model.blocks.0.linear1.weight`, (0, 0, 192))
    class _ToyFluxBase(comfy.model_base.Flux):
        def __init__(self):
            nn.Module.__init__(self)
            self.diffusion_model = _ToySDNQUnetInner()
            self.model_config = types.SimpleNamespace(
                unet_config={"hidden_size": 64},
                manual_cast_dtype=None,
                sampling_settings={},
                quant_config=None,
            )
            self.model_type = comfy.model_base.ModelType.EPS
            self.model_sampling = type("ToySampling", (comfy.model_sampling.ModelSamplingDiscrete, comfy.model_sampling.EPS), {})()
            self.latent_format = comfy.latent_formats.SD15()
            self.memory_usage_factor = 1.0
            self.memory_usage_factor_conds = ()
            self.manual_cast_dtype = None
            self.device = cpu
            self.current_patcher = None
            self.concat_keys = ()
            self.adm_channels = 0

        def apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
            return self.diffusion_model(x, t)

        def extra_conds(self, **kwargs):
            cross_attn = kwargs.get("cross_attn", None)
            return {"c_crossattn": comfy.conds.CONDCrossAttn(cross_attn)} if cross_attn is not None else {}

    class _ToyClipModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.clip_l = nn.Module()
            self.clip_l.transformer = nn.Module()
            self.clip_l.transformer.text_model = nn.Module()
            self.clip_l.transformer.text_model.encoder = nn.Module()
            layer0 = nn.Module()
            layer0.mlp = nn.Module()
            layer0.mlp.fc1 = ops.Linear(256, 64, bias=False, device="cpu", dtype=torch.bfloat16)
            self.clip_l.transformer.text_model.encoder.layers = nn.ModuleList([layer0])

        def encode_token_weights(self, x):
            return self.clip_l.transformer.text_model.encoder.layers[0].mlp.fc1(x)

    class _ToyClipWrapper:
        def __init__(self, cond_stage_model, patcher):
            self.cond_stage_model = cond_stage_model
            self.patcher = patcher

        def clone(self):
            return _ToyClipWrapper(self.cond_stage_model, self.patcher.clone())

        def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
            return self.patcher.add_patches(patches, strength_patch, strength_model)

        def get_key_patches(self):
            return self.patcher.get_key_patches()

    base_unet = _ToyFluxBase()
    base_unet.diffusion_model.load_state_dict(
        {
            "blocks.0.attn.proj.weight": qt_proj,
            "blocks.0.attn.proj.bias": proj_bias,
            "blocks.0.mlp.fc1.weight": qt_fc1,
            "blocks.0.linear1.weight": qt_lin1,
            "blocks.0.dense_i8.weight": qt_i8,
        },
        strict=True,
        assign=True,
    )
    orig_unet = unet_patcher.UnetPatcher.from_model_patcher(
        comfy.model_patcher.ModelPatcher(base_unet, load_device=cpu, offload_device=cpu)
    )

    clip_mod = _ToyClipModel()
    clip_mod.clip_l.transformer.text_model.encoder.layers[0].mlp.fc1.load_state_dict(
        {"weight": qt_clip_fc1}, strict=True, assign=True
    )
    orig_clip = _ToyClipWrapper(clip_mod, comfy.model_patcher.ModelPatcher(clip_mod, load_device=cpu, offload_device=cpu))

    orig_proj_qdata = base_unet.diffusion_model.blocks[0]["attn"]["proj"].weight._qdata.clone()
    orig_clip_qdata = clip_mod.clip_l.transformer.text_model.encoder.layers[0].mlp.fc1.weight._qdata.clone()
    orig_i8_dq = base_unet.diffusion_model.blocks[0]["dense_i8"].weight.to(dtype=torch.float32).dequantize().clone()
    orig_fc1_dq = base_unet.diffusion_model.blocks[0]["mlp"]["fc1"].weight.to(dtype=torch.float32).dequantize().clone()
    orig_lin1_dq = base_unet.diffusion_model.blocks[0]["linear1"].weight.to(dtype=torch.float32).dequantize().clone()
    orig_proj_dq = base_unet.diffusion_model.blocks[0]["attn"]["proj"].weight.to(dtype=torch.float32).dequantize().clone()

    def _run_unet_apply(patcher, x):
        return WrapperExecutor.new_class_executor(
            patcher.model.apply_model,
            patcher.model,
            patcher.get_all_wrappers(WrappersMP.APPLY_MODEL),
        ).execute(x, torch.tensor([1.0]))

    dq_proj = base_unet.diffusion_model.blocks[0]["attn"]["proj"].weight.to(dtype=torch.float32).dequantize()
    b_proj = proj_bias.float()
    dq_clip = clip_mod.clip_l.transformer.text_model.encoder.layers[0].mlp.fc1.weight.to(dtype=torch.float32).dequantize()

    with tempfile.TemporaryDirectory() as td:
        # LoRA 1: standard LoRA targeting UNet uint4 proj + CLIP uint4 fc1
        r1 = 8
        up1 = torch.randn((256, r1), dtype=torch.float32) * 0.1
        down1 = torch.randn((r1, 256), dtype=torch.float32) * 0.1
        alpha1 = 4.0  # scale = 0.5
        up_c1 = torch.randn((64, r1), dtype=torch.float32) * 0.1
        down_c1 = torch.randn((r1, 256), dtype=torch.float32) * 0.1
        alpha_c1 = 8.0  # scale = 1.0
        lora1_path = os.path.join(td, "lora1.safetensors")
        safetensors.torch.save_file(
            {
                "lora_unet_blocks_0_attn_proj.lora_up.weight": up1,
                "lora_unet_blocks_0_attn_proj.lora_down.weight": down1,
                "lora_unet_blocks_0_attn_proj.alpha": torch.tensor(alpha1),
                "lora_te_text_model_encoder_layers_0_mlp_fc1.lora_up.weight": up_c1,
                "lora_te_text_model_encoder_layers_0_mlp_fc1.lora_down.weight": down_c1,
                "lora_te_text_model_encoder_layers_0_mlp_fc1.alpha": torch.tensor(alpha_c1),
            },
            lora1_path,
        )

        # LoRA 2: stacked standard LoRA targeting the same UNet uint4 proj
        r2 = 4
        up2 = torch.randn((256, r2), dtype=torch.float32) * 0.12
        down2 = torch.randn((r2, 256), dtype=torch.float32) * 0.12
        alpha2 = 4.0  # scale = 1.0
        lora2_path = os.path.join(td, "lora2.safetensors")
        safetensors.torch.save_file(
            {
                "lora_unet_blocks_0_attn_proj.lora_up.weight": up2,
                "lora_unet_blocks_0_attn_proj.lora_down.weight": down2,
                "lora_unet_blocks_0_attn_proj.alpha": torch.tensor(alpha2),
            },
            lora2_path,
        )

        # 5a. Tier 1 side-channel via networks.load_networks: stacked LoRAs + clone isolation + unpatch + mode hash
        nod1 = network.NetworkOnDisk("lora1", lora1_path)
        nod2 = network.NetworkOnDisk("lora2", lora2_path)
        avail = {"lora1": nod1, "lora2": nod2}

        class _ForgeObjects:
            def __init__(self, unet, clip):
                self.unet = unet
                self.clip = clip

            def shallow_copy(self):
                return _ForgeObjects(self.unet, self.clip)

        fake_sd_model = types.SimpleNamespace(
            forge_objects=_ForgeObjects(orig_unet, orig_clip),
            forge_objects_original=_ForgeObjects(orig_unet, orig_clip),
            forge_objects_after_applying_lora=None,
            current_lora_hash="",
            lora_matched_keys={},
            family=None,
        )

        x_in = torch.randn((4, 256), dtype=torch.float32)
        s_u1, s_c1, s_u2 = 0.8, 0.6, 1.2

        with mock.patch.object(sd_models.model_data, "get_sd_model", return_value=fake_sd_model), \
             mock.patch.dict(networks.available_networks, avail, clear=True), \
             mock.patch.dict(networks.available_network_aliases, avail, clear=True), \
             mock.patch.dict(shared.opts.data, {"sdnq_lora_mode": "auto"}):
            # Stack LoRA 1 + LoRA 2
            networks.load_networks(["lora1", "lora2"], te_multipliers=[s_c1, 0.0], unet_multipliers=[s_u1, s_u2])
            stacked_unet = fake_sd_model.forge_objects.unet
            stacked_clip = fake_sd_model.forge_objects.clip

            # Verify routed exclusively to Tier 1 side-channel (zero entries in .patches -> no double-apply!)
            sc_count_unet = sdnq_ops.sidechannel_key_count(stacked_unet)
            sc_count_clip = sdnq_ops.sidechannel_key_count(stacked_clip)
            total_pc = networks.patch_count(fake_sd_model.forge_objects)

            out_unet_stacked = _run_unet_apply(stacked_unet, x_in)
            ref_unet_stacked = F.linear(
                x_in,
                dq_proj + (s_u1 * (alpha1 / r1)) * (up1 @ down1) + (s_u2 * (alpha2 / r2)) * (up2 @ down2),
                b_proj,
            )

            stacked_clip.patcher.patch_model(load_weights=False)
            out_clip_patched = stacked_clip.cond_stage_model.encode_token_weights(x_in)
            ref_clip_patched = F.linear(x_in, dq_clip + (s_c1 * (alpha_c1 / r1)) * (up_c1 @ down_c1))
            stacked_clip.patcher.unpatch_model(unpatch_weights=False)

            # Clone isolation: adding a 3rd LoRA on clone B does not affect stacked_unet or orig_unet
            clone_b = stacked_unet.clone()
            up3 = torch.randn((256, 4), dtype=torch.float32) * 0.5
            down3 = torch.randn((4, 256), dtype=torch.float32) * 0.5
            sdnq_ops.attach_sidechannel_loras(clone_b, {"diffusion_model.blocks.0.attn.proj.weight": [(up3, down3, 1.0)]})
            out_clone_b = _run_unet_apply(clone_b, x_in)
            out_stacked_still = _run_unet_apply(stacked_unet, x_in)
            out_orig_untouched = _run_unet_apply(orig_unet, x_in)

            # Switching sdnq_lora_mode="requantize" invalidates hash and switches to Tier 2 patches
            hash_auto = fake_sd_model.current_lora_hash
            with mock.patch.dict(shared.opts.data, {"sdnq_lora_mode": "requantize"}):
                networks.load_networks(["lora1"], te_multipliers=[0.0], unet_multipliers=[1.0])
                hash_req = fake_sd_model.current_lora_hash
                req_sc = sdnq_ops.sidechannel_key_count(fake_sd_model.forge_objects.unet)
                req_patches = len(fake_sd_model.forge_objects.unet.patches)

            # Unpatch via load_networks([]) restores clean base output
            networks.load_networks([])
            out_unpatched = _run_unet_apply(fake_sd_model.forge_objects.unet, x_in)
            unpatched_sc = sdnq_ops.sidechannel_key_count(fake_sd_model.forge_objects.unet)

        ref_base = F.linear(x_in, dq_proj, b_proj)
        checks["networks.py Tier 1 lossless side-channel supports stacked LoRAs, CLIP encode_token_weights, clone isolation, mode hash invalidation, and clean unpatch"] = (
            sc_count_unet == 2
            and sc_count_clip == 1
            and len(stacked_unet.patches) == 0
            and len(stacked_clip.patcher.patches) == 0
            and total_pc == 3
            and torch.allclose(out_unet_stacked, ref_unet_stacked, atol=1e-4, rtol=1e-4)
            and torch.allclose(out_clip_patched, ref_clip_patched, atol=1e-4, rtol=1e-4)
            and not torch.allclose(out_clone_b, out_stacked_still, atol=1e-3)
            and torch.allclose(out_stacked_still, ref_unet_stacked, atol=1e-4, rtol=1e-4)
            and torch.allclose(out_orig_untouched, ref_base, atol=1e-4, rtol=1e-4)
            and hash_auto != hash_req and req_sc == 0 and req_patches == 1
            and unpatched_sc == 0 and torch.allclose(out_unpatched, ref_base, atol=1e-4, rtol=1e-4)
            and torch.equal(base_unet.diffusion_model.blocks[0]["attn"]["proj"].weight._qdata, orig_proj_qdata)
            and torch.equal(clip_mod.clip_l.transformer.text_model.encoder.layers[0].mlp.fc1.weight._qdata, orig_clip_qdata)
        )

        # 5b. Tier 2 fallbacks: >=8-bit auto, DoRA, LoHa, and fused QKV all route to Comfy patches + requantize & unpatch cleanly
        with mock.patch.dict(shared.opts.data, {"sdnq_lora_mode": "auto"}):
            # (i) >=8-bit int8 layer under auto mode -> Tier 2 (including inplace_update=True -> copy_to_param restore!)
            lora_i8 = {
                "lora_unet_blocks_0_dense_i8.lora_up.weight": torch.randn((64, 4), dtype=torch.float32) * 0.5,
                "lora_unet_blocks_0_dense_i8.lora_down.weight": torch.randn((4, 256), dtype=torch.float32) * 0.5,
                "lora_unet_blocks_0_dense_i8.alpha": torch.tensor(4.0),
            }
            m_i8, _ = networks.load_lora_for_models(orig_unet, None, lora_i8, 1.0, 0.0)
            m_i8.weight_inplace_update = True
            m_i8.patch_model()
            i8_changed = not torch.equal(base_unet.diffusion_model.blocks[0]["dense_i8"].weight.to(dtype=torch.float32).dequantize(), orig_i8_dq)
            m_i8.unpatch_model()
            i8_restored = torch.equal(base_unet.diffusion_model.blocks[0]["dense_i8"].weight.to(dtype=torch.float32).dequantize(), orig_i8_dq)
            tier2_i8_ok = sdnq_ops.sidechannel_key_count(m_i8) == 0 and len(m_i8.patches) == 1 and i8_changed and i8_restored

            # (ii) DoRA targeting <8-bit uint4 layer -> Tier 2
            lora_dora = {
                "lora_unet_blocks_0_mlp_fc1.lora_up.weight": torch.randn((64, 4), dtype=torch.float32) * 0.3,
                "lora_unet_blocks_0_mlp_fc1.lora_down.weight": torch.randn((4, 256), dtype=torch.float32) * 0.3,
                "lora_unet_blocks_0_mlp_fc1.alpha": torch.tensor(4.0),
                "lora_unet_blocks_0_mlp_fc1.dora_scale": torch.ones((64, 1), dtype=torch.float32) * 1.2,
            }
            m_dora, _ = networks.load_lora_for_models(orig_unet, None, lora_dora, 1.0, 0.0)
            m_dora.weight_inplace_update = True
            m_dora.patch_model()
            dora_changed = not torch.equal(base_unet.diffusion_model.blocks[0]["mlp"]["fc1"].weight.to(dtype=torch.float32).dequantize(), orig_fc1_dq)
            m_dora.unpatch_model()
            dora_restored = torch.equal(base_unet.diffusion_model.blocks[0]["mlp"]["fc1"].weight.to(dtype=torch.float32).dequantize(), orig_fc1_dq)
            tier2_dora_ok = sdnq_ops.sidechannel_key_count(m_dora) == 0 and len(m_dora.patches) == 1 and dora_changed and dora_restored

            # (iii) LoHa targeting <8-bit uint4 layer -> Tier 2
            lora_loha = {
                "lora_unet_blocks_0_mlp_fc1.hada_w1_a": torch.randn((64, 4), dtype=torch.float32) * 0.5,
                "lora_unet_blocks_0_mlp_fc1.hada_w1_b": torch.randn((4, 256), dtype=torch.float32) * 0.5,
                "lora_unet_blocks_0_mlp_fc1.hada_w2_a": torch.randn((64, 4), dtype=torch.float32) * 0.5,
                "lora_unet_blocks_0_mlp_fc1.hada_w2_b": torch.randn((4, 256), dtype=torch.float32) * 0.5,
                "lora_unet_blocks_0_mlp_fc1.alpha": torch.tensor(4.0),
            }
            m_loha, _ = networks.load_lora_for_models(orig_unet, None, lora_loha, 1.0, 0.0)
            m_loha.weight_inplace_update = True
            m_loha.patch_model()
            loha_changed = not torch.equal(base_unet.diffusion_model.blocks[0]["mlp"]["fc1"].weight.to(dtype=torch.float32).dequantize(), orig_fc1_dq)
            m_loha.unpatch_model()
            loha_restored = torch.equal(base_unet.diffusion_model.blocks[0]["mlp"]["fc1"].weight.to(dtype=torch.float32).dequantize(), orig_fc1_dq)
            tier2_loha_ok = sdnq_ops.sidechannel_key_count(m_loha) == 0 and len(m_loha.patches) == 1 and loha_changed and loha_restored

            # (iv) Fused QKV targeting <8-bit uint4 linear1 via Flux tuple key_map -> Tier 2
            lora_qkv = {
                "diffusion_model.blocks.0.linear1_qkv.lora_up.weight": torch.randn((192, 4), dtype=torch.float32) * 0.3,
                "diffusion_model.blocks.0.linear1_qkv.lora_down.weight": torch.randn((4, 256), dtype=torch.float32) * 0.3,
                "diffusion_model.blocks.0.linear1_qkv.alpha": torch.tensor(4.0),
            }
            m_qkv, _ = networks.load_lora_for_models(orig_unet, None, lora_qkv, 1.0, 0.0)
            m_qkv.weight_inplace_update = True
            m_qkv.patch_model()
            qkv_changed = not torch.equal(base_unet.diffusion_model.blocks[0]["linear1"].weight.to(dtype=torch.float32).dequantize(), orig_lin1_dq)
            m_qkv.unpatch_model()
            qkv_restored = torch.equal(base_unet.diffusion_model.blocks[0]["linear1"].weight.to(dtype=torch.float32).dequantize(), orig_lin1_dq)
            tier2_qkv_ok = sdnq_ops.sidechannel_key_count(m_qkv) == 0 and len(m_qkv.patches) == 1 and qkv_changed and qkv_restored

        # (v) Step-scheduled LoRA hook targeting uint4 SDNQ layer -> Tier 2 requantize + clean restore
        lora_hook_path = os.path.join(td, "hook_u4.safetensors")
        safetensors.torch.save_file(
            {
                "lora_unet_blocks_0_attn_proj.lora_up.weight": torch.ones((256, 4), dtype=torch.float32) * 0.5,
                "lora_unet_blocks_0_attn_proj.lora_down.weight": torch.ones((4, 256), dtype=torch.float32) * 0.5,
                "lora_unet_blocks_0_attn_proj.alpha": torch.tensor(4.0),
            },
            lora_hook_path,
        )
        spec_hook = lora_hooks.LoraHookSpec(
            name="hook_u4",
            filename=lora_hook_path,
            hook_group=lora_hooks.build_lora_hook_group(
                lora_hook_path,
                strength_model=1.0,
                strength_clip=0.0,
                keyframes=lora_hooks.parse_lora_schedule(start=0.0, end=0.5, base_weight=1.0),
            ),
        )
        hooked_unet = lora_hooks.install_on_unet(orig_unet.clone(), [spec_hook])
        guider = sampling_host.a1111_guider(hooked_unet)
        sigmas = torch.tensor([14.0, 1.0, 0.0])
        hook_step_outs = []

        class _HookProbeSampler(comfy.samplers.Sampler):
            def sample(self, model_wrap, sigmas_in, extra_args, callback, noise_in, latent_image=None, denoise_mask=None, disable_pbar=False):
                x_probe = torch.ones((1, 256), dtype=torch.bfloat16)
                m_opts = dict(extra_args["model_options"])
                cond_base = [{"model_conds": {"c_crossattn": comfy.conds.CONDCrossAttn(torch.zeros(1, 2, 4))}, "uuid": uuid.uuid4()}]
                uncond_base = [{"model_conds": {"c_crossattn": comfy.conds.CONDCrossAttn(torch.zeros(1, 2, 4))}, "uuid": uuid.uuid4()}]
                for s_val in sigmas_in[:-1]:
                    t_t = s_val.unsqueeze(0)
                    _, _, _, _, c_p, _, m_step, _ = lora_hooks._a1111_conditioning_modifier(
                        model_wrap.inner_model, x_probe, t_t, uncond_base, cond_base, 1.0, m_opts, 0
                    )
                    (pred,) = comfy.samplers.calc_cond_batch(model_wrap.inner_model, [c_p], x_probe, t_t, m_step)
                    hook_step_outs.append(pred.float().clone())
                return noise_in

        with contextlib.redirect_stdout(io.StringIO()):
            guider.sample(torch.zeros(1, 4, 4, 4), torch.zeros(1, 4, 4, 4), _HookProbeSampler(), sigmas, seed=0)

        x_probe_f = torch.ones((1, 256), dtype=torch.float32)
        base_probe_out = F.linear(x_probe_f, dq_proj, b_proj)
        tier2_hook_ok = (
            len(hook_step_outs) == 2
            and float((hook_step_outs[0] - base_probe_out).abs().mean()) > 1.0  # LoRA active at sigma=14.0
            and float((hook_step_outs[1] - base_probe_out).abs().mean()) < 0.05  # LoRA inactive at sigma=1.0
            and torch.equal(base_unet.diffusion_model.blocks[0]["attn"]["proj"].weight._qdata, orig_proj_qdata)
            and torch.equal(base_unet.diffusion_model.blocks[0]["attn"]["proj"].weight.to(dtype=torch.float32).dequantize(), orig_proj_dq)
        )

    checks["networks.py Tier 2 fallback handles >=8-bit auto, DoRA, LoHa, fused QKV, and step-scheduled LoRA hooks cleanly"] = (
        tier2_i8_ok and tier2_dora_ok and tier2_loha_ok and tier2_qkv_ok and tier2_hook_ok
    )
    return checks


# ---------------------------------------------------------------------------
# 6. modules_forge/torch_compile.py integration
# ---------------------------------------------------------------------------

def _check_torch_compile_integration() -> dict[str, bool]:
    from comfy.quant_ops import QuantizedTensor
    from modules_forge import args_parser, sdnq_ops, sdnq_quant, torch_compile

    checks: dict[str, bool] = {}
    torch.manual_seed(606)
    w = torch.randn((64, 256), dtype=torch.bfloat16)

    # Eager-dequant SDNQ UNet (use_quantized_matmul=False)
    cfg_eager = sdnq_quant.SDNQRuntimeConfig(weights_dtype="int8", use_quantized_matmul=False, quantize_on_gpu=False)
    ops_eager = sdnq_ops.make_sdnq_ops(cfg_eager)
    lin_eager = ops_eager.Linear(256, 64, bias=False, device="cpu", dtype=torch.bfloat16)
    lin_eager.load_state_dict({"weight": sdnq_quant.quantize_weight_tensor(w, cfg_eager, quant_device="cpu", return_device="cpu")}, strict=True, assign=True)

    # Quantized-matmul SDNQ UNet (use_quantized_matmul=True on dequantizer)
    sdnq_quant.import_sdnq(device="cpu", allow_compile=False)
    from sdnq.quantizer import sdnq_quantize_layer_weight
    deq_qmm, wd_qmm = sdnq_quantize_layer_weight(w, layer_class_name="Linear", weights_dtype="int8", use_quantized_matmul=True, torch_dtype=torch.bfloat16)
    qdata_qmm, params_qmm = sdnq_quant._pack_sdnq_result(deq_qmm, wd_qmm, torch.bfloat16, (64, 256), target_device="cpu")
    qt_qmm = QuantizedTensor(qdata_qmm, "SDNQLayout", params_qmm)
    lin_qmm = ops_eager.Linear(256, 64, bias=False, device="cpu", dtype=torch.bfloat16)
    lin_qmm.load_state_dict({"weight": qt_qmm}, strict=True, assign=True)

    fam = types.SimpleNamespace(
        name="TestSDNQ", label=None, kind="image", nested=False, compile_verified=True,
        compile_emulate_precision_casts=False, latent={"channels": 16, "dimensions": 2, "spatial": 8, "temporal": 4},
    )
    cmd_args = args_parser.parser.parse_known_args([])[0]

    def _run_apply(diff_mod):
        added = []
        unet = types.SimpleNamespace(
            is_dynamic=lambda: False,
            model=types.SimpleNamespace(diffusion_model=diff_mod),
            load_device="cpu",
            model_options={},
            get_model_object=lambda name: diff_mod,
            remove_wrappers_with_key=lambda *a: None,
            add_wrapper_with_key=lambda *a: added.append(a),
        )
        with mock.patch.object(torch, "compile") as m_compile, \
             mock.patch.object(logging, "warning") as m_warn, \
             contextlib.redirect_stdout(io.StringIO()):
            torch_compile.apply(unet, cmd_args, fam)
        warns = [str(c.args[0]) for c in m_warn.call_args_list if c.args]
        return m_compile.call_count, len(added), warns

    eager_calls, eager_added, eager_warns = _run_apply(lin_eager)
    qmm_calls, qmm_added, qmm_warns = _run_apply(lin_qmm)

    checks["torch_compile.apply compiles eager-dequant SDNQ cleanly and guards use_quantized_matmul=True with a clear warning"] = (
        sdnq_quant.has_quantized_matmul_layers(types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=lin_eager))) is False
        and sdnq_quant.has_quantized_matmul_layers(types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=lin_qmm))) is True
        and eager_calls == 1 and eager_added == 1 and not any("SDNQ" in msg for msg in eager_warns)
        and qmm_calls == 0 and qmm_added == 0 and any("SDNQ quantized matmul" in msg for msg in qmm_warns)
    )
    return checks


# ---------------------------------------------------------------------------
# 7. Model cache, coalesced reload, override_settings, API, missing sdnq fallback
# ---------------------------------------------------------------------------

def _check_cache_reload_override_and_missing_fallback() -> dict[str, bool]:
    from modules import initialize_util, processing, script_callbacks, sd_models, sd_samplers, sd_text_encoder, sd_vae, shared, shared_options, ui_settings, ui_tempdir
    from modules.api import api as api_mod
    from modules_forge import attention_kernel, attention_sdnq, forge_loader, role_loader, sdnq_quant, vae_nan

    checks: dict[str, bool] = {}
    cpu = torch.device("cpu")

    # 7a. Model cache (sd_models.load_model / load_settings / load_settings_changed)
    cache_calls = []

    def _ckpt(title):
        return types.SimpleNamespace(title=title, filename=f"/models/{title}.safetensors", sha256=None, is_safetensors=True)

    def _fresh_model(timer, checkpoint_info, state_dict, metadata):
        cache_calls.append(("load", checkpoint_info.title, shared.opts.sd_unet_dtype, shared.opts.sdnq_weights_dtype))
        return types.SimpleNamespace(
            filename=checkpoint_info.filename,
            sd_checkpoint_info=checkpoint_info,
            forge_objects=types.SimpleNamespace(),
            weights_info={"selected": shared.opts.sd_unet_dtype},
        )

    def _run_cache(loaded_list, title, opts_patch, active=None):
        cache_calls.clear()
        loaded = list(loaded_list)
        out = io.StringIO()
        with mock.patch.object(sd_models.model_data, "loaded_sd_models", loaded), \
             mock.patch.object(sd_models.model_data, "sd_model", active), \
             mock.patch.object(sd_models.model_data, "set_sd_model", lambda m, already_loaded=False: cache_calls.append(("set", m.sd_checkpoint_info.title, already_loaded))), \
             mock.patch.object(sd_models, "complete_model_teardown", lambda m: cache_calls.append(("teardown", m.sd_checkpoint_info.title))), \
             mock.patch.object(sd_models, "force_memory_deallocation", lambda: None), \
             mock.patch.object(sd_models, "get_empty_cond", lambda m: None), \
             mock.patch.object(sd_models, "get_checkpoint_state_dict", lambda info, timer: ({}, None)), \
             mock.patch.object(forge_loader, "load_model_for_a1111", _fresh_model), \
             mock.patch.object(role_loader, "reject", lambda path: None), \
             mock.patch.object(role_loader, "native_diffusion_model", lambda path: None), \
             mock.patch.object(sd_vae, "reload_vae_weights", lambda m=None: None), \
             mock.patch.object(sd_vae, "delete_base_vae", lambda: None), \
             mock.patch.object(sd_vae, "clear_loaded_vae", lambda: None), \
             mock.patch.object(sd_vae, "resolve_vae", lambda filename: types.SimpleNamespace(vae=None, tuple=lambda: (None, "none"))), \
             mock.patch.object(sd_vae, "load_vae", lambda m, vf, vs: None), \
             mock.patch.object(script_callbacks, "model_loaded_callback", lambda m: None), \
             mock.patch.object(sd_text_encoder, "apply_text_encoder", lambda: None), \
             mock.patch.dict(shared.opts.data, dict(opts_patch, sd_checkpoints_limit=3)), \
             redirect_stdout(out):
            res = sd_models.load_model(_ckpt(title))
            return res, list(cache_calls), out.getvalue()

    # Fresh SDNQ load records sdnq_diffusion_sig + sdnq_te_sig + sdnq_attn_*
    m_sdnq, _, _ = _run_cache([], "a", {
        "sd_unet_dtype": "sdnq",
        "sd_text_encoder_dtype": "sdnq",
        "sdnq_weights_dtype": "int8",
        "sdnq_weights_dtype_te": "int8",
        "attention_kernel": "sdnq",
        "sdnq_attn_dtype": "int8",
    })
    # Same settings -> cache reuse
    m_reuse, seen_reuse, _ = _run_cache([m_sdnq], "a", {
        "sd_unet_dtype": "sdnq",
        "sd_text_encoder_dtype": "sdnq",
        "sdnq_weights_dtype": "int8",
        "sdnq_weights_dtype_te": "int8",
        "attention_kernel": "sdnq",
        "sdnq_attn_dtype": "int8",
    })
    # Changed sdnq_weights_dtype -> teardown & reload
    m_diff_chg, seen_diff_chg, _ = _run_cache([m_sdnq], "a", {
        "sd_unet_dtype": "sdnq",
        "sd_text_encoder_dtype": "sdnq",
        "sdnq_weights_dtype": "uint4",
        "sdnq_weights_dtype_te": "int8",
        "attention_kernel": "sdnq",
        "sdnq_attn_dtype": "int8",
    })
    # Changed sdnq_weights_dtype_te -> teardown & reload
    m_te_chg, seen_te_chg, _ = _run_cache([m_sdnq], "a", {
        "sd_unet_dtype": "sdnq",
        "sd_text_encoder_dtype": "sdnq",
        "sdnq_weights_dtype": "int8",
        "sdnq_weights_dtype_te": "uint4",
        "attention_kernel": "sdnq",
        "sdnq_attn_dtype": "int8",
    })
    # Changed sdnq_attn_dtype -> teardown & reload
    m_attn_chg, seen_attn_chg, _ = _run_cache([m_sdnq], "a", {
        "sd_unet_dtype": "sdnq",
        "sd_text_encoder_dtype": "sdnq",
        "sdnq_weights_dtype": "int8",
        "sdnq_weights_dtype_te": "int8",
        "attention_kernel": "sdnq",
        "sdnq_attn_dtype": "float8_e4m3fn",
    })
    # Non-SDNQ load records ZERO sdnq_* keys
    m_plain, _, _ = _run_cache([], "b", {
        "sd_unet_dtype": "bf16",
        "sd_text_encoder_dtype": "Automatic",
        "attention_kernel": "Automatic",
    })

    checks["sd_models cache records SDNQ weight/TE/attn load_settings, reuses on match, reloads on SDNQ knob change, and omits sdnq keys when inactive"] = (
        "sdnq_diffusion_sig" in m_sdnq.load_settings
        and "sdnq_te_sig" in m_sdnq.load_settings
        and m_sdnq.load_settings.get("sdnq_attn_dtype") == "int8"
        and m_reuse is m_sdnq and ("teardown", "a") not in seen_reuse
        and m_diff_chg is not m_sdnq and ("teardown", "a") in seen_diff_chg
        and m_te_chg is not m_sdnq and ("teardown", "a") in seen_te_chg
        and m_attn_chg is not m_sdnq and ("teardown", "a") in seen_attn_chg
        and not any(k.startswith("sdnq_") for k in m_plain.load_settings)
    )

    # 7b. Coalesced reload (_COALESCED_RELOAD_KEYS + _FULL_MODEL_RELOAD_KEYS + initialize_util + api)
    sdnq_attn_keys = ("sdnq_attn_dtype", "sdnq_attn_smooth_k", "sdnq_attn_hadamard")
    all_sdnq_reload_keys = set(sdnq_quant.SETTINGS_KEYS) | set(sdnq_attn_keys)
    keys_registered_ok = (
        all_sdnq_reload_keys <= set(ui_settings._COALESCED_RELOAD_KEYS)
        and all_sdnq_reload_keys <= set(ui_settings._FULL_MODEL_RELOAD_KEYS)
        and all_sdnq_reload_keys <= set(api_mod.CHECKPOINT_LOAD_OPTIONS)
    )

    # Verify initialize_util onchange gating (active vs inactive)
    reloads = []
    dummy_active = types.SimpleNamespace(name="loaded")
    with mock.patch.object(sd_models.model_data, "sd_model", dummy_active), \
         mock.patch.object(sd_models, "reload_model_weights", side_effect=lambda *a, **kw: reloads.append("reload")):
        with mock.patch.dict(shared.opts.data, {"sd_unet_dtype": "bf16", "sd_text_encoder_dtype": "Automatic", "attention_kernel": "Automatic"}):
            initialize_util.reload_model_for_sdnq_change()
            initialize_util.reload_model_for_sdnq_attn_change()
            inactive_count = len(reloads)
        with mock.patch.dict(shared.opts.data, {"sd_unet_dtype": "sdnq", "sd_text_encoder_dtype": "Automatic", "attention_kernel": "sdnq"}):
            initialize_util.reload_model_for_sdnq_change()
            initialize_util.reload_model_for_sdnq_attn_change()
            active_count = len(reloads)

    # Verify UiSettings.run_settings coalescing (active SDNQ coalesces 3 knobs into 1; inactive SDNQ does NOT block sd_text_encoder)
    fake_ui = ui_settings.UiSettings()
    fake_ui.dummy_component = object()
    all_keys = list(shared.opts.data_labels.keys())
    watched = ("sdnq_weights_dtype", "sdnq_use_svd", "sdnq_svd_rank", "sd_text_encoder")
    fake_ui.components = [object() if k in watched else fake_ui.dummy_component for k in all_keys]
    cb_events = []

    def _mk_cb(tag):
        return lambda: cb_events.append(tag)

    base_data = {k: shared.opts.data_labels[k].default for k in all_keys}
    base_data.update({"sd_unet_dtype": "sdnq", "sd_text_encoder_dtype": "Automatic", "sdnq_weights_dtype": "int8", "sdnq_use_svd": False, "sdnq_svd_rank": 32, "sd_text_encoder": "Automatic"})
    with mock.patch.dict(shared.opts.data, base_data, clear=True), \
         mock.patch.object(shared.opts, "save", lambda fn: None), \
         mock.patch.object(shared.opts.data_labels["sdnq_weights_dtype"], "onchange", _mk_cb("sdnq_dtype")), \
         mock.patch.object(shared.opts.data_labels["sdnq_use_svd"], "onchange", _mk_cb("sdnq_svd")), \
         mock.patch.object(shared.opts.data_labels["sdnq_svd_rank"], "onchange", _mk_cb("sdnq_rank")), \
         mock.patch.object(shared.opts.data_labels["sd_text_encoder"], "onchange", _mk_cb("te")):
        args_active = [
            "uint4" if k == "sdnq_weights_dtype"
            else True if k == "sdnq_use_svd"
            else 16 if k == "sdnq_svd_rank"
            else shared.opts.data[k]
            for k in all_keys
        ]
        fake_ui.run_settings(*args_active)
        coalesced_active = list(cb_events)

        # Now SDNQ inactive: edit sdnq_weights_dtype AND sd_text_encoder -> sd_text_encoder callback must NOT be suppressed!
        cb_events.clear()
        shared.opts.data["sd_unet_dtype"] = "bf16"
        args_inactive = [
            "int4" if k == "sdnq_weights_dtype"
            else "TE: clip_l" if k == "sd_text_encoder"
            else shared.opts.data[k]
            for k in all_keys
        ]
        fake_ui.run_settings(*args_inactive)
        coalesced_inactive = list(cb_events)

    checks["UiSettings coalesces active SDNQ knob edits into one reload, keeps inactive SDNQ edits no-op without suppressing TE reload, and registers API load options"] = (
        keys_registered_ok
        and inactive_count == 0
        and active_count == 2
        and len(coalesced_active) == 1
        and "te" in coalesced_inactive
    )

    # 7c. processing.process_images override_settings early reload + active reload/restore + inactive no-op
    def _run_override(override_dict, initial_opts, cached_titles, restore=False):
        events = []
        ckpts = {t: _ckpt(t) for t in cached_titles + ["new_ckpt"]}

        def _make_m(t):
            with mock.patch.dict(shared.opts.data, initial_opts):
                return types.SimpleNamespace(
                    filename=ckpts[t].filename,
                    sd_checkpoint_info=ckpts[t],
                    forge_objects=types.SimpleNamespace(),
                    weights_info={"selected": shared.opts.sd_unet_dtype},
                    load_settings={
                        "sd_unet_dtype": shared.opts.sd_unet_dtype,
                        "sd_text_encoder": "Automatic",
                        "sd_text_encoder_dtype": shared.opts.sd_text_encoder_dtype,
                        "sd_vae_dtype": "Automatic",
                        "attention_kernel": shared.opts.attention_kernel,
                        **sdnq_quant.load_settings(),
                    },
                )

        loaded_list = [_make_m(t) for t in cached_titles]
        active_m = loaded_list[0]

        def _fresh_ov(timer, checkpoint_info, state_dict, metadata):
            events.append(("full_load", checkpoint_info.title, shared.opts.sd_unet_dtype, shared.opts.sdnq_weights_dtype))
            return types.SimpleNamespace(
                filename=checkpoint_info.filename,
                sd_checkpoint_info=checkpoint_info,
                forge_objects=types.SimpleNamespace(),
                weights_info={"selected": shared.opts.sd_unet_dtype},
                load_settings={
                    "sd_unet_dtype": shared.opts.sd_unet_dtype,
                    "sd_text_encoder": "Automatic",
                    "sd_text_encoder_dtype": shared.opts.sd_text_encoder_dtype,
                    "sd_vae_dtype": "Automatic",
                    "attention_kernel": shared.opts.attention_kernel,
                    **sdnq_quant.load_settings(),
                },
            )

        p_ov = types.SimpleNamespace(
            scripts=None,
            override_settings=dict(override_dict),
            override_settings_restore_afterwards=restore,
        )
        full_init = {
            "sd_checkpoint_load_mode": sd_models.LOAD_MODE_INSTANT,
            "sd_model_checkpoint": cached_titles[0],
            "sd_unet_dtype": "sdnq",
            "sd_text_encoder": "Automatic",
            "sd_text_encoder_dtype": "Automatic",
            "sd_vae_dtype": "Automatic",
            "attention_kernel": "Automatic",
            "sdnq_weights_dtype": "int8",
            "sd_checkpoints_limit": 3,
        }
        full_init.update(initial_opts)

        with contextlib.ExitStack() as stack:
            for cm in (
                mock.patch.object(sd_models, "checkpoints_list", ckpts),
                mock.patch.object(sd_models, "checkpoint_aliases", ckpts),
                mock.patch.object(sd_models, "get_closet_checkpoint_match", lambda name: ckpts.get(name)),
                mock.patch.object(sd_models, "select_checkpoint", lambda: ckpts[shared.opts.sd_model_checkpoint]),
                mock.patch.object(sd_models.model_data, "loaded_sd_models", loaded_list),
                mock.patch.object(sd_models.model_data, "sd_model", active_m),
                mock.patch.object(sd_models.model_data, "set_sd_model", lambda m, already_loaded=False: setattr(sd_models.model_data, "sd_model", m)),
                mock.patch.object(sd_models, "complete_model_teardown", lambda m: events.append(("teardown", m.sd_checkpoint_info.title))),
                mock.patch.object(sd_models, "force_memory_deallocation", lambda: None),
                mock.patch.object(sd_models, "get_empty_cond", lambda m: None),
                mock.patch.object(sd_models, "get_checkpoint_state_dict", lambda info, timer: ({}, None)),
                mock.patch.object(forge_loader, "load_model_for_a1111", _fresh_ov),
                mock.patch.object(role_loader, "reject", lambda path: None),
                mock.patch.object(role_loader, "native_diffusion_model", lambda path: None),
                mock.patch.object(role_loader, "is_incomplete_multi_te_selection", lambda m: False),
                mock.patch.object(sd_vae, "reload_vae_weights", lambda m=None: None),
                mock.patch.object(sd_vae, "delete_base_vae", lambda: None),
                mock.patch.object(sd_vae, "clear_loaded_vae", lambda: None),
                mock.patch.object(sd_vae, "resolve_vae", lambda filename: types.SimpleNamespace(vae=None, tuple=lambda: (None, "none"))),
                mock.patch.object(sd_vae, "load_vae", lambda m, vf, vs: None),
                mock.patch.object(script_callbacks, "model_loaded_callback", lambda m: None),
                mock.patch.object(sd_text_encoder, "apply_text_encoder", lambda: None),
                mock.patch.object(sd_samplers, "fix_p_invalid_sampler_and_scheduler", lambda p: None),
                mock.patch.object(processing, "process_images_inner", lambda p: events.append(("sample", shared.opts.sd_unet_dtype, shared.opts.sdnq_weights_dtype))),
                mock.patch.dict(shared.opts.data, full_init),
                redirect_stdout(io.StringIO()),
            ):
                stack.enter_context(cm)
            processing.process_images(p_ov)
        return events

    # Fresh checkpoint gets early SDNQ options applied BEFORE its single load
    ev_fresh = _run_override(
        {"sd_model_checkpoint": "new_ckpt", "sd_unet_dtype": "sdnq", "sdnq_weights_dtype": "uint4"},
        {"sd_unet_dtype": "fp16", "sdnq_weights_dtype": "int8"},
        ["a"],
        restore=False,
    )
    # Active SDNQ model reloads on SDNQ knob override and restores afterwards
    ev_active_ov = _run_override(
        {"sdnq_weights_dtype": "uint4"},
        {"sd_unet_dtype": "sdnq", "sdnq_weights_dtype": "int8"},
        ["a"],
        restore=True,
    )
    # Inactive SDNQ model does NOT reload when SDNQ knob is overridden
    ev_inactive_ov = _run_override(
        {"sdnq_weights_dtype": "uint4"},
        {"sd_unet_dtype": "fp16", "sdnq_weights_dtype": "int8"},
        ["a"],
        restore=True,
    )

    checks["processing.override_settings applies early SDNQ options on fresh load, reloads/restores active SDNQ models, and ignores inactive SDNQ overrides"] = (
        ev_fresh == [("full_load", "new_ckpt", "sdnq", "uint4"), ("sample", "sdnq", "uint4")]
        and [e for e in ev_active_ov if e[0] == "full_load"] == [
            ("full_load", "a", "sdnq", "uint4"),
            ("full_load", "a", "sdnq", "int8"),
        ]
        and ("sample", "sdnq", "uint4") in ev_active_ov
        and [e for e in ev_inactive_ov if e[0] == "full_load"] == []
    )

    # 7d. Graceful fallback when sdnq package is missing (mock find_spec -> None)
    real_find_spec = importlib.util.find_spec

    def _no_sdnq_spec(name, *a, **kw):
        if name == "sdnq":
            return None
        return real_find_spec(name, *a, **kw)

    raw_w = torch.randn((64, 256), dtype=torch.bfloat16)
    raw_sd = {"blocks.0.attn.qkv.weight": raw_w}
    out_missing = io.StringIO()
    attention_kernel.unavailable_notice.cache_clear()
    with mock.patch.object(importlib.util, "find_spec", side_effect=_no_sdnq_spec), \
         mock.patch.dict(shared.opts.data, {"sd_unet_dtype": "sdnq", "sd_text_encoder_dtype": "sdnq", "attention_kernel": "sdnq"}), \
         mock.patch.multiple(forge_loader.args, use_sage_attention=False, use_sage_attention3=False, use_ck_attention=False), \
         redirect_stdout(out_missing):
        avail_quant = sdnq_quant.is_available()
        avail_attn, attn_reason = attention_sdnq.available()
        status_missing = shared_options._sdnq_status_html()
        m_opts_missing = role_loader.model_options(raw_sd, {}, "sdnq", cpu, filename="fallback.safetensors")
        q_sd_missing = sdnq_quant.quantize_state_dict(raw_sd, {}, cpu, filename="fallback.safetensors")

        fake_unet_missing = types.SimpleNamespace(
            load_device=cpu,
            model=types.SimpleNamespace(model_config=types.SimpleNamespace(), diffusion_model=nn.Identity()),
            model_options={"transformer_options": {}},
            attention_kernel=None,
            set_model_optimized_attention=lambda fn: None,
        )
        forge_loader.apply_attention_override(fake_unet_missing)
    attention_kernel.unavailable_notice.cache_clear()
    missing_txt = out_missing.getvalue()

    checks["missing sdnq package degrades gracefully across quantizer, role_loader, attention_kernel, and UI status HTML"] = (
        avail_quant is False
        and avail_attn is False and "sdnq" in (attn_reason or "")
        and "not installed" in status_missing
        and "sdnq" not in m_opts_missing
        and q_sd_missing is raw_sd and q_sd_missing["blocks.0.attn.qkv.weight"] is raw_w
        and fake_unet_missing.attention_kernel == attention_kernel.global_name()
        and "not installed" in missing_txt
        and "Attention kernel sdnq is not available" in missing_txt
    )
    return checks


# ---------------------------------------------------------------------------
# 8. attention_kernel == "sdnq" end-to-end integration
# ---------------------------------------------------------------------------

def _check_attention_sdnq_integration() -> dict[str, bool]:
    import comfy.ldm.modules.attention as comfy_attention
    import comfy.model_patcher
    from modules import shared
    from modules_forge import args_parser, attention_kernel, attention_sdnq, forge_loader, torch_compile, unet_patcher

    checks: dict[str, bool] = {}
    cpu = torch.device("cpu")
    torch.manual_seed(808)

    class _ToyAttnModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_model = nn.Linear(4, 4)
            self.model_config = types.SimpleNamespace(unet_config={}, quant_config=None)

    base = _ToyAttnModel()
    unet = unet_patcher.UnetPatcher.from_model_patcher(
        comfy.model_patcher.ModelPatcher(base, load_device=cpu, offload_device=cpu)
    )

    q = torch.randn((1, 8, 2 * 64), dtype=torch.bfloat16)
    k = torch.randn((1, 8, 2 * 64), dtype=torch.bfloat16)
    v = torch.randn((1, 8, 2 * 64), dtype=torch.bfloat16)
    ref_cpu = comfy_attention.attention_pytorch(q, k, v, 2)

    recorded = []

    def _fake_triton_atten(query, key, value, attn_mask=None, is_causal=False, scale=None, enable_gqa=False, smooth_k=True, use_hadamard=False, matmul_dtype="int8", **kw):
        recorded.append((tuple(query.shape), matmul_dtype, smooth_k, use_hadamard))
        return F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, is_causal=is_causal)

    with mock.patch.dict(shared.opts.data, {
        "attention_kernel": "sdnq",
        "sdnq_attn_dtype": "float8_e4m3fn",
        "sdnq_attn_smooth_k": False,
        "sdnq_attn_hadamard": True,
    }), mock.patch.multiple(forge_loader.args, use_sage_attention=False, use_sage_attention3=False, use_ck_attention=False), \
         mock.patch.object(attention_sdnq, "available", return_value=(True, None)):
        forge_loader.apply_attention_override(unet)
        override_fn = unet.model_options["transformer_options"].get("optimized_attention_override")
        # CPU path transparently falls back to attention_pytorch
        out_cpu = override_fn(None, q, k, v, 2)
        # Mocked CUDA path dispatches with Settings -> SDNQ Attention knobs
        with mock.patch.object(attention_sdnq, "_is_cuda", return_value=True), \
             mock.patch.object(attention_sdnq, "_sdnq_kernel", return_value=_fake_triton_atten):
            out_cuda_mock = override_fn(None, q, k, v, 2)

        info_text = attention_kernel.infotext(types.SimpleNamespace(attention_kernel=unet.attention_kernel))

        # Verify torch_compile.apply treats attention_kernel="sdnq" cleanly (not sage!)
        cmd_args = args_parser.parser.parse_known_args([])[0]
        fam = types.SimpleNamespace(
            name="TestAttn", label=None, kind="image", nested=False, compile_verified=True,
            compile_emulate_precision_casts=False, latent={"channels": 16, "dimensions": 2, "spatial": 8, "temporal": 4},
        )
        with mock.patch.object(torch, "compile") as m_compile, contextlib.redirect_stdout(io.StringIO()):
            torch_compile.apply(unet, cmd_args, fam)
        compile_ok = m_compile.call_count == 1

    checks["attention_kernel == 'sdnq' integrates end-to-end across apply_attention_override, CPU fallback, option dispatch, infotext, and torch_compile"] = (
        unet.attention_kernel == "sdnq"
        and "sdnq_reforge" in comfy_attention.REGISTERED_ATTENTION_FUNCTIONS
        and override_fn is not None
        and torch.equal(out_cpu, ref_cpu)
        and recorded == [((1, 2, 8, 64), "float8_e4m3fn", False, True)]
        and torch.equal(out_cuda_mock, ref_cpu)
        and info_text == "sdnq"
        and compile_ok
    )
    return checks


def run_all_checks() -> dict[str, bool]:
    checks: dict[str, bool] = {}
    has_sdnq = importlib.util.find_spec("sdnq") is not None
    # Group 1 MUST run first to verify zero eager sdnq import across full ui.create_ui()
    checks.update(_check_gradio_ui_mount())
    if has_sdnq:
        checks.update(_check_role_loader_integration())
        checks.update(_check_forge_loader_checkpoint_integration())
        checks.update(_check_text_encoder_integration())
        checks.update(_check_lora_networks_integration())
        checks.update(_check_torch_compile_integration())
    else:
        print("SKIP real sdnq quantization integration checks (optional sdnq package not installed)")
    checks.update(_check_cache_reload_override_and_missing_fallback())
    checks.update(_check_attention_sdnq_integration())
    return checks


def main() -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [
            str(ROOT / "launch.py"),
            "--always-cpu",
            "--skip-prepare-environment",
            "--no-download-sd-model",
            "--disable-extra-extensions",
            "--data-dir",
            data,
            "--loglevel",
            "warning",
        ]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_all_checks()

    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_sdnq_integration():
    proc = subprocess.run(
        [sys.executable, "-I", "-B", __file__],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0 and proc.stdout.strip().splitlines()[-1:] == ["OK"], (
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


if __name__ == "__main__":
    sys.exit(main())
