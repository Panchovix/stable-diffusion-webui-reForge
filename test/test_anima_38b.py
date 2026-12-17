import json
import os
import struct
import subprocess
import sys
import tempfile
import types
from unittest import mock

import safetensors.torch
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REAL_V2_BUNDLE = "/run/media/pancho/MX500/cosas_linux/sd/reforge-harness/data-gpu/models/diffusion_models/Anima-3.8B-v1.1.safetensors"
REAL_QWEN35_4B = "/run/media/pancho/MX500/Stable difussion/stable-diffusion-webui/models/text_encoders/qwen35_4b.safetensors"
REAL_V1_ADAPTER = "/run/media/pancho/MX500/Stable difussion/stable-diffusion-webui/models/text_encoders/Anima-3.8B-expanded_adapter.safetensors"


def _read_header(path: str) -> dict:
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(size).decode("utf-8"))


def make_tiny_llm_adapter(model_dim: int = 64, num_heads: int = 1, num_layers: int = 6):
    import comfy.ldm.anima.model as anima_model
    import comfy.ops

    torch.manual_seed(7)
    adapter = anima_model.LLMAdapter(
        source_dim=model_dim,
        target_dim=model_dim,
        model_dim=model_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        use_self_attn=True,
        layer_norm=False,
        operations=comfy.ops.disable_weight_init,
    )
    with torch.no_grad():
        for p in adapter.parameters():
            p.normal_(mean=0.0, std=0.02)
    adapter.eval().requires_grad_(False)
    return adapter


def make_tiny_connector_v2(native_adapter, *, semantic_source_dim: int = 64, init_std: float = 0.05):
    import comfy.ops
    from modules_forge import anima38b

    torch.manual_seed(11)
    connector = anima38b.QualityAnchoredSemanticConnectorV2(
        native_adapter=native_adapter,
        semantic_source_dim=semantic_source_dim,
        layer_indices=anima38b.LAYER_INDICES,
        operations=comfy.ops.disable_weight_init,
        num_queries=4,
        resampler_blocks=2,
        resampler_dim=64,
        resampler_heads=2,
        mlp_hidden_dim=128,
        register_native_adapter=False,
    )
    with torch.no_grad():
        for name, p in connector.named_parameters():
            if not name.startswith("quality_anchor.native_adapter."):
                p.normal_(mean=0.0, std=init_std)
    connector.eval().requires_grad_(False)
    return connector


def make_tiny_anima_patcher(*, with_v2: bool = False):
    import comfy.latent_formats
    import comfy.model_base
    import comfy.model_patcher
    import comfy.model_sampling
    import comfy.supported_models
    from modules_forge import anima38b

    native_adapter = make_tiny_llm_adapter(model_dim=64, num_heads=1, num_layers=6)
    seen_calls = []

    class ToyAnimaDiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.llm_adapter = native_adapter
            self.proj = torch.nn.Linear(4, 4, bias=False)
            self.dtype = torch.float32

        def preprocess_text_embeds(self, text_embeds, text_ids, t5xxl_weights=None):
            out = self.llm_adapter(text_embeds, text_ids)
            if t5xxl_weights is not None:
                out = out * t5xxl_weights
            if out.shape[1] < 512:
                out = torch.nn.functional.pad(out, (0, 0, 0, 512 - out.shape[1]))
            return out

        def forward(self, x, timesteps, context=None, **kwargs):
            seen_calls.append({"shape": tuple(context.shape), "context": context.detach().clone(), "t": timesteps.detach().clone()})
            shift = context[:, 0, 0].reshape(-1, 1, 1, 1)
            return self.proj(x.movedim(1, -1)).movedim(-1, 1) + shift

    cfg = comfy.supported_models.Anima({"disable_unet_model_creation": True})
    cfg.unet_config = {"image_model": "anima"}
    cfg.sampling_settings = {"multiplier": 1.0, "shift": 3.0}

    class ToyAnimaBaseModel(comfy.model_base.Anima):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.diffusion_model = ToyAnimaDiT()
            self.model_config = cfg
            self.model_type = comfy.model_base.ModelType.FLOW
            self.model_sampling = comfy.model_base.model_sampling(cfg, self.model_type)
            self.latent_format = comfy.latent_formats.Wan21()
            self.memory_usage_factor = 1.0
            self.memory_usage_factor_conds = ()
            self.manual_cast_dtype = None
            self.device = torch.device("cpu")
            self.current_patcher = None
            self.concat_keys = ()
            self.adm_channels = 0
            self.model_loaded_weight_memory = 0

        def apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
            return comfy.model_base.BaseModel.apply_model(
                self, x, t, c_concat=c_concat, c_crossattn=c_crossattn, control=control, transformer_options=transformer_options, **kwargs
            )

    base = ToyAnimaBaseModel()
    patcher = comfy.model_patcher.ModelPatcher(base, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    if with_v2:
        connector = make_tiny_connector_v2(native_adapter, semantic_source_dim=64)
        connector._anima_v2_model_managed = True
        base.diffusion_model.add_module("anima_v2_connector", connector)
        anima38b.install_v2_hooks(patcher)
    return patcher, seen_calls


def run_checks():
    import comfy.model_base
    import comfy.ops
    import comfy.patcher_extension
    from modules import prompt_parser
    from modules_forge import anima38b, families, family_controls, forge_loader, native_pipeline, role_loader

    checks = {}

    # C1: Bundle detection, splitting, and real local safetensors header parity
    meta = {
        "architecture": anima38b.BUNDLE_ARCHITECTURE,
        "anima_v2_bundle_format": anima38b.BUNDLE_FORMAT,
        "anima_v2_connector_prefix": "net.anima_v2_connector.",
    }
    raw_sd = {
        "net.blocks.0.weight": torch.zeros(2, 2),
        "net.anima_v2_connector.semantic_resampler.query_tokens": torch.ones(1, 4, 8),
        "net.anima_v2_connector.quality_anchor.layer_mix_logits": torch.zeros(6, 4),
    }
    clean_sd, conn_sd = anima38b.split_v2_bundle(raw_sd, meta)
    missing_conn_err = None
    try:
        anima38b.split_v2_bundle({"net.blocks.0.weight": torch.zeros(2, 2)}, meta)
    except RuntimeError as e:
        missing_conn_err = str(e)

    checks["C1: bundle detection, clean splitting, and error guard"] = (
        anima38b.is_v2_bundle(raw_sd, meta)
        and not anima38b.is_v2_bundle({"net.blocks.0.weight": torch.zeros(2, 2)}, {})
        and set(clean_sd) == {"net.blocks.0.weight"}
        and set(conn_sd) == {"semantic_resampler.query_tokens", "quality_anchor.layer_mix_logits"}
        and missing_conn_err is not None and "no connector tensors" in missing_conn_err
    )

    real_headers_ok = True
    local_headers_checked = 0
    local_headers_omitted = 0
    if os.path.isfile(REAL_V2_BUNDLE):
        hdr_v2 = _read_header(REAL_V2_BUNDLE)
        meta_v2 = hdr_v2.get("__metadata__") or {}
        sd_v2_keys = {k: None for k in hdr_v2 if k != "__metadata__"}
        clean_keys, conn_keys = anima38b.split_v2_bundle(sd_v2_keys, meta_v2)
        real_headers_ok &= (
            anima38b.is_v2_bundle(sd_v2_keys, meta_v2)
            and len(conn_keys) == 190
            and not any(k.startswith("net.anima_v2_connector.") for k in clean_keys)
        )
        local_headers_checked += 1
    else:
        local_headers_omitted += 1
        print(f"SKIP (1 check omitted): real v2 bundle header check (missing {REAL_V2_BUNDLE})")
    if os.path.isfile(REAL_QWEN35_4B):
        hdr_q = _read_header(REAL_QWEN35_4B)
        real_headers_ok &= anima38b.is_qwen35_4b_header(hdr_q)
        local_headers_checked += 1
    else:
        local_headers_omitted += 1
        print(f"SKIP (1 check omitted): real Qwen3.5 4B header check (missing {REAL_QWEN35_4B})")
    if os.path.isfile(REAL_V1_ADAPTER):
        with mock.patch.object(role_loader, "role_roots", return_value=[os.path.dirname(REAL_V1_ADAPTER)]):
            found_adapters = anima38b.find_adapters()
        real_headers_ok &= os.path.basename(REAL_V1_ADAPTER) in found_adapters
        local_headers_checked += 1
    else:
        local_headers_omitted += 1
        print(f"SKIP (1 check omitted): real v1 adapter discovery check (missing {REAL_V1_ADAPTER})")

    local_headers_total = local_headers_checked + local_headers_omitted
    if local_headers_checked == 0:
        unit = "check" if local_headers_omitted == 1 else "checks"
        checks["C1b: local checkpoint header checks"] = (
            "SKIP",
            f"SKIP ({local_headers_omitted} local header {unit} omitted): C1b: local checkpoint header checks (no local checkpoint files found)",
        )
    elif local_headers_omitted == 0:
        checks["C1b: local checkpoint header checks"] = real_headers_ok
    else:
        unit = "check" if local_headers_omitted == 1 else "checks"
        checks[f"C1b: local checkpoint header checks ({local_headers_checked}/{local_headers_total} checked; {local_headers_omitted} local header {unit} omitted)"] = real_headers_ok

    # C2: QualityAnchoredSemanticConnectorV2 synthetic forward, timestep sensitivity, and strength=0 parity
    native_adapter = make_tiny_llm_adapter(model_dim=64, num_heads=1, num_layers=6)
    connector = make_tiny_connector_v2(native_adapter, semantic_source_dim=64)
    torch.manual_seed(17)
    native_source = torch.randn(1, 7, 64)
    target_ids = torch.randint(0, 128, (1, 11), dtype=torch.long)
    sem_states = [torch.randn(1, 5, 64) for _ in range(4)]
    sem_mask = torch.ones(1, 5, dtype=torch.long)
    with torch.no_grad():
        native_ref = native_adapter(native_source, target_ids)
        out_no_ins = connector(native_source, target_ids, sem_states, semantic_source_mask=sem_mask, timesteps=torch.tensor([0.25]), include_inserted_blocks=False)
        out_t1 = connector(native_source, target_ids, sem_states, semantic_source_mask=sem_mask, timesteps=torch.tensor([0.1]))
        out_t9 = connector(native_source, target_ids, sem_states, semantic_source_mask=sem_mask, timesteps=torch.tensor([0.9]))
        run_zero = anima38b._V2AdapterRun(adapter=connector, native_adapter=native_adapter, strength=0.0, name="v2")
        out_zero = run_zero.apply(native_source, target_ids, sem_states, sem_mask, None, torch.tensor([0.5]))

    checks["C2: Semantic Connector v2 produces finite timestep-sensitive outputs and exact strength=0 parity"] = (
        out_t1.shape == (1, 11, 64)
        and torch.isfinite(out_t1).all().item()
        and torch.allclose(out_no_ins, native_ref, atol=1e-5)
        and (out_t1 - out_t9).abs().max().item() > 1e-4
        and out_zero.shape == (1, 512, 64)
        and torch.allclose(out_zero[:, :11], native_ref, atol=1e-5)
        and torch.all(out_zero[:, 11:] == 0).item()
    )

    # C3: ProgressiveQwen35CrossAdapter v1 forward, state loading, and strength blending
    v1_adapter = anima38b.ProgressiveQwen35CrossAdapter(
        native_adapter=native_adapter,
        semantic_source_dim=64,
        layer_indices=anima38b.LAYER_INDICES,
        operations=comfy.ops.disable_weight_init,
        register_native_adapter=False,
    )
    with torch.no_grad():
        for name, p in v1_adapter.named_parameters():
            if not name.startswith("native_adapter."):
                p.normal_(mean=0.0, std=0.05)
        v1_state = {k: v.clone() for k, v in v1_adapter.state_dict().items() if not k.startswith("native_adapter.")}
    v1_reloaded = anima38b.ProgressiveQwen35CrossAdapter(
        native_adapter=native_adapter,
        semantic_source_dim=64,
        layer_indices=anima38b.LAYER_INDICES,
        operations=comfy.ops.disable_weight_init,
        register_native_adapter=False,
    )
    v1_reloaded.load_trainable_state_dict(v1_state)
    with torch.no_grad():
        v1_full = v1_adapter(native_source, target_ids, sem_states, semantic_source_mask=sem_mask, include_inserted_blocks=True)
        v1_check = v1_reloaded(native_source, target_ids, sem_states, semantic_source_mask=sem_mask, include_inserted_blocks=True)
        v1_half = native_ref + 0.5 * (v1_full - native_ref)

    checks["C3: ProgressiveQwen35CrossAdapter v1 forward, load_trainable_state_dict, and strength blending"] = (
        v1_full.shape == (1, 11, 64)
        and torch.isfinite(v1_full).all().item()
        and torch.allclose(v1_full, v1_check, atol=1e-6)
        and (v1_full - native_ref).abs().max().item() > 1e-4
        and torch.allclose(v1_half, 0.5 * (native_ref + v1_full), atol=1e-5)
    )

    # C4: Instance-scoped install_v2_hooks, wrapper order vs torch.compile, and single/multi run_id batching
    orig_class_extra_conds = comfy.model_base.Anima.extra_conds
    patcher_v2, seen_v2 = make_tiny_anima_patcher(with_v2=True)
    patcher_29b, _ = make_tiny_anima_patcher(with_v2=False)

    # Simulate comfyui_torch_compile wrapper already registered, verify re-install keeps anima_v2_connector before it
    patcher_tc, _ = make_tiny_anima_patcher(with_v2=False)
    patcher_tc.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, "comfyui_torch_compile", lambda *a, **kw: None)
    conn_tc = make_tiny_connector_v2(patcher_tc.model.diffusion_model.llm_adapter, semantic_source_dim=64)
    conn_tc._anima_v2_model_managed = True
    patcher_tc.model.diffusion_model.add_module("anima_v2_connector", conn_tc)
    anima38b.install_v2_hooks(patcher_tc)
    wrapper_order = list(patcher_tc.wrappers[comfy.patcher_extension.WrappersMP.APPLY_MODEL].keys())

    # Test instance extra_conds without contaminating 2.9B patcher or class method
    conn_model = patcher_v2.model.diffusion_model.anima_v2_connector
    nat_model = patcher_v2.model.diffusion_model.llm_adapter
    rid1 = anima38b._register_v2_run(anima38b._V2AdapterRun(adapter=conn_model, native_adapter=nat_model, strength=1.0, name="Semantic Connector v2"))
    rid2 = anima38b._register_v2_run(anima38b._V2AdapterRun(adapter=conn_model, native_adapter=nat_model, strength=0.0, name="Semantic Connector v2"))

    ec_v2 = patcher_v2.model.extra_conds(
        cross_attn=torch.randn(1, 7, 64),
        t5xxl_ids=torch.randint(0, 128, (1, 11)),
        anima_v2_semantic_states=[torch.randn(1, 5, 64) for _ in range(4)],
        anima_v2_semantic_mask=torch.ones(1, 5, dtype=torch.long),
        anima_v2_run=rid1,
        device=torch.device("cpu"),
    )
    with torch.inference_mode():
        ec_29b = patcher_29b.model.extra_conds(
            cross_attn=torch.randn(1, 7, 64),
            t5xxl_ids=torch.randint(0, 128, (11,)),
            t5xxl_weights=torch.ones(11),
            device=torch.device("cpu"),
        )

    x_b1 = torch.zeros(1, 4, 8, 8)
    t_b1 = torch.tensor([0.4])
    x_src1 = torch.randn(1, 7, 64)
    ids1 = torch.randint(0, 128, (1, 11))
    sem1 = [torch.randn(1, 5, 64) for _ in range(4)]
    mask1 = torch.ones(1, 5, dtype=torch.long)

    def _run_apply(patcher_obj, x_in, t_in, c_cross, **extra):
        model_opts = comfy.model_patcher.create_model_options_clone(patcher_obj.model_options)
        comfy.patcher_extension.merge_nested_dicts(
            model_opts["transformer_options"].setdefault("wrappers", {}),
            patcher_obj.wrappers,
            copy_dict1=False,
        )
        return patcher_obj.model.apply_model(
            x_in,
            t_in,
            c_concat=None,
            c_crossattn=c_cross,
            transformer_options=model_opts["transformer_options"],
            **extra,
        )

    out_single = _run_apply(
        patcher_v2,
        x_b1,
        t_b1,
        x_src1,
        anima_v2_run=torch.tensor([[rid1]]),
        t5xxl_ids=ids1,
        anima_v2_semantic_0=sem1[0],
        anima_v2_semantic_1=sem1[1],
        anima_v2_semantic_2=sem1[2],
        anima_v2_semantic_3=sem1[3],
        anima_v2_semantic_mask=mask1,
    )
    out_mixed = _run_apply(
        patcher_v2,
        torch.zeros(2, 4, 8, 8),
        torch.tensor([0.4, 0.4]),
        torch.cat([x_src1, x_src1], dim=0),
        anima_v2_run=torch.tensor([[rid1], [rid2]]),
        t5xxl_ids=torch.cat([ids1, ids1], dim=0),
        anima_v2_semantic_0=torch.cat([sem1[0], sem1[0]], dim=0),
        anima_v2_semantic_1=torch.cat([sem1[1], sem1[1]], dim=0),
        anima_v2_semantic_2=torch.cat([sem1[2], sem1[2]], dim=0),
        anima_v2_semantic_3=torch.cat([sem1[3], sem1[3]], dim=0),
        anima_v2_semantic_mask=torch.cat([mask1, mask1], dim=0),
    )
    mixed_ctx = seen_v2[-1]["context"]
    with torch.no_grad():
        native_ctx_ref = anima38b._pad_context(nat_model(x_src1, ids1))

    checks["C4: instance-scoped extra_conds, wrapper ordering ahead of compile, and mixed run_id CFG batching"] = (
        comfy.model_base.Anima.extra_conds is orig_class_extra_conds
        and anima38b.has_bundled_v2(patcher_v2)
        and not anima38b.has_bundled_v2(patcher_29b)
        and wrapper_order.index("anima_v2_connector") < wrapper_order.index("comfyui_torch_compile")
        and tuple(ec_v2["c_crossattn"].cond.shape) == (1, 7, 64)
        and "anima_v2_run" in ec_v2
        and "anima_v2_run" not in ec_29b
        and tuple(ec_29b["c_crossattn"].cond.shape) == (1, 512, 64)
        and tuple(out_single.shape) == (1, 4, 8, 8)
        and seen_v2[0]["shape"] == (1, 512, 64)
        and tuple(out_mixed.shape) == (2, 4, 8, 8)
        and seen_v2[-1]["shape"] == (2, 512, 64)
        and torch.allclose(mixed_ctx[1:2], native_ctx_ref, atol=1e-5)
        and not torch.allclose(mixed_ctx[0:1], mixed_ctx[1:2], atol=1e-4)
    )

    # C5: Offline AnimaQwen35Tokenizer + Qwen35HybridModel + empty-prompt SDPA NaN guard
    tok = anima38b.AnimaQwen35Tokenizer()
    empty_toks = tok.tokenize_with_weights("")
    hello_toks = tok.tokenize_with_weights("red fox in forest")

    class TinyQwen35Hybrid(anima38b.Qwen35HybridModel):
        def __init__(self, config_dict=None, dtype=None, device=None, operations=None):
            super().__init__(
                {"num_layers": 32, "hidden_size": 16, "intermediate_size": 32, "vocab_size": 248320, "output_dim": 16},
                dtype=dtype,
                device=device,
                operations=operations,
            )

    class TinyQwen35Clip(anima38b.Qwen35ClipModel):
        def __init__(self, device="cpu", layer="last", layer_idx=None, dtype=None, attention_mask=True, model_options=None):
            super(anima38b.Qwen35ClipModel, self).__init__(
                device=device,
                layer=layer,
                layer_idx=layer_idx,
                textmodel_json_config={},
                dtype=dtype,
                special_tokens={"pad": 248044},
                layer_norm_hidden_state=False,
                model_class=TinyQwen35Hybrid,
                enable_attention_masks=attention_mask,
                return_attention_masks=attention_mask,
                model_options=model_options or {},
            )

    qclip = TinyQwen35Clip(device="cpu", dtype=torch.float32)
    with torch.no_grad():
        torch.manual_seed(29)
        for p in qclip.transformer.parameters():
            p.normal_(mean=0.0, std=0.02)
        states_hello, mask_hello = qclip.raw_hidden_states(hello_toks["qwen35_4b"], anima38b.LAYER_INDICES, torch.device("cpu"))
        states_empty, mask_empty = qclip.raw_hidden_states(empty_toks["qwen35_4b"], anima38b.LAYER_INDICES, torch.device("cpu"))

    resampler_check_mod = anima38b.TimestepAwareSemanticResampler(
        qwen_dim=16,
        output_dim=64,
        num_layers=4,
        num_queries=4,
        num_blocks=1,
        model_dim=64,
        num_heads=2,
        mlp_hidden_dim=128,
        device=torch.device("cpu"),
        dtype=torch.float32,
        operations=comfy.ops.disable_weight_init,
    )
    with torch.no_grad():
        for p in resampler_check_mod.parameters():
            p.normal_(mean=0.0, std=0.05)
        empty_resampled = resampler_check_mod(states_empty, torch.tensor([0.5]), mask_empty)

    checks["C5: offline Qwen3.5 tokenizer (pad=248044), Qwen35HybridModel, and empty-prompt SDPA NaN guard"] = (
        tok.qwen35_4b.pad_token_id == 248044
        and empty_toks["qwen35_4b"][0][0][0] == 248044
        and len(states_hello) == 4
        and tuple(states_hello[0].shape) == (1, len(hello_toks["qwen35_4b"][0]), 16)
        and all(torch.isfinite(s).all().item() for s in states_hello)
        and mask_empty.sum().item() > 0
        and torch.isfinite(empty_resampled).all().item()
    )

    # C6: family_hints, role_loader split/attach, forge_loader.clear_cache, native_pipeline.conds, and family_controls
    anima_family = families.describe(comfy.supported_models.Anima)
    fake_v2_sd = {
        "net.blocks.0.weight": torch.zeros(2, 2),
        "net.anima_v2_connector.quality_anchor.layer_mix_logits": torch.zeros(6, 4),
    }
    tiny_attach_patcher, _ = make_tiny_anima_patcher(with_v2=False)
    tiny_attach_conn = make_tiny_connector_v2(tiny_attach_patcher.model.diffusion_model.llm_adapter, semantic_source_dim=2560)
    tiny_v2_state = {
        f"net.anima_v2_connector.{k}": v.clone()
        for k, v in tiny_attach_conn.state_dict().items()
        if not k.startswith("quality_anchor.native_adapter.")
    }
    rl_sd = {"net.blocks.0.weight": torch.zeros(2, 2), **tiny_v2_state}
    rl_meta = {
        "architecture": anima38b.BUNDLE_ARCHITECTURE,
        "anima_v2_bundle_format": anima38b.BUNDLE_FORMAT,
        "anima_v2_connector_prefix": "net.anima_v2_connector.",
        "anima_v2_adapter_semantic_query_tokens": "4",
        "anima_v2_adapter_semantic_resampler_blocks": "2",
        "anima_v2_adapter_semantic_resampler_dim": "64",
        "anima_v2_adapter_semantic_resampler_heads": "2",
        "anima_v2_adapter_semantic_resampler_mlp_hidden_dim": "128",
    }
    seen_clean_sd = {}

    def fake_load_dm(sd_in, **kw):
        seen_clean_sd["keys"] = set(sd_in.keys())
        return tiny_attach_patcher

    with mock.patch("comfy.sd.load_diffusion_model_state_dict", side_effect=fake_load_dm):
        loaded_patcher = role_loader.load_diffusion_model(
            rl_sd, rl_meta, "Anima-3.8B-v1.1.safetensors", {"load_device": torch.device("cpu")}, classic=False
        )

    # Check forge_loader clears cache when loading non-Anima checkpoints
    with mock.patch.object(anima38b, "clear_cache", wraps=anima38b.clear_cache) as clear_spy, \
         mock.patch.object(role_loader, "native_diffusion_model", return_value=None):
        try:
            forge_loader.load_model_for_a1111(None, types.SimpleNamespace(filename="/nonexistent.safetensors"))
        except Exception:
            pass
        cache_cleared_on_non_anima = clear_spy.call_count == 1

    # Mock native CLIP returning Anima Qwen3-0.6B unpadded embeds + t5xxl_ids + t5xxl_weights
    class FakeAnimaClip:
        def tokenize(self, text):
            tok_n = max(2, len(text.split()) + 1)
            return {"text": text, "n": tok_n}

        def encode_from_tokens_scheduled(self, tokens):
            n = tokens["n"]
            src = torch.ones(1, n, 1024) * 0.25
            return [[src, {"t5xxl_ids": torch.arange(n + 2, dtype=torch.long), "t5xxl_weights": torch.ones(n + 2)}]]

    class FakeModel:
        def __init__(self, patcher_obj):
            self.family = anima_family
            self.forge_objects = types.SimpleNamespace(unet=patcher_obj, clip=FakeAnimaClip(), vae=None)
            self.sd_checkpoint_info = types.SimpleNamespace(filename="Anima-3.8B-v1.1.safetensors", title="Anima-3.8B-v1.1")

    fake_clip = FakeAnimaClip()

    def _run_conds(patcher_obj, prompt, negative="", recipes=None):
        p = types.SimpleNamespace(
            sd_model=FakeModel(patcher_obj),
            recipes=recipes,
            extra_generation_params={},
            generation_notices=[],
            steps=30,
        )
        return p, native_pipeline.conds(p, fake_clip, prompt, negative, 30)

    seen_prompts = []

    def fake_sem(prompt_text):
        clean = "".join(seg for seg, _ in prompt_parser.parse_prompt_attention(prompt_text))
        seen_prompts.append(clean)
        return [torch.randn(1, 5, 64) for _ in range(4)], torch.ones(1, 5, dtype=torch.long)

    with mock.patch.object(anima38b, "encode_semantic_layers", side_effect=fake_sem):
        p_auto, sched_auto = _run_conds(patcher_v2, "(red fox:1.2) in forest", "blurry")
        p_off, sched_off = _run_conds(patcher_v2, "red fox", "blurry", recipes={"anima_qwen35": False})
        p_neg, sched_neg = _run_conds(patcher_v2, "red fox", "blurry", recipes={"anima_qwen35": {"negative": True, "negative_strength": 0.75}})
        p_edit, sched_edit = _run_conds(patcher_v2, "[cat:dog:0.5]", "")
        p_and, sched_and = _run_conds(patcher_v2, "cat AND dog", "")
        p_29b, sched_29b = _run_conds(patcher_29b, "red fox", "blurry")

    # Verify FileNotFoundError bubbles clearly when qwen35_4b is genuinely absent
    missing_qwen_err = None
    with mock.patch.object(anima38b, "find_qwen35_4b", return_value=None):
        try:
            _run_conds(patcher_v2, "red fox", "")
        except FileNotFoundError as e:
            missing_qwen_err = str(e)

    # Verify family_controls UI visibility, setup_values, and non-Anima isolation
    family_controls.reset()
    try:
        import gradio as gr
        with gr.Blocks():
            family_controls.memo.state = gr.State(None)
            ctrl = family_controls.create(lambda n: f"test_{n}")
            tab_w = gr.Number(value=1024)
            tab_h = gr.Number(value=1024)
            tab_smp = gr.Dropdown(choices=["Euler"], value="Euler")
            tab_sch = gr.Dropdown(choices=["Simple"], value="Simple")
            tab_stp = gr.Slider(value=30)
            tab_cfg = gr.Slider(value=4.0)
            tab_neg = gr.Textbox(value="")
            family_controls.bind_controls("txt2img", ctrl, tab_w, tab_h, tab_smp, tab_sch, tab_stp, tab_cfg, tab_neg)

        dummy_vals = [None] * len(family_controls.watched)
        with mock.patch.object(anima38b, "find_adapters", return_value={}):
            with mock.patch.object(family_controls, "loaded", return_value=(FakeModel(patcher_v2), anima_family, None)):
                ui_v2 = family_controls.refresh(None, *dummy_vals)
            with mock.patch.object(family_controls, "loaded", return_value=(FakeModel(patcher_29b), anima_family, None)):
                ui_29b = family_controls.refresh("Anima-3.8B-v1.1", *dummy_vals)
            with mock.patch.object(family_controls, "loaded", return_value=(None, None, None)):
                ui_none = family_controls.refresh("Anima-2.9B", *dummy_vals)

        # Verify setup_values writes p.recipes cleanly only when needed
        p_ui_off = types.SimpleNamespace(recipes={})
        p_ui_def = types.SimpleNamespace(recipes={})
        p_ui_str = types.SimpleNamespace(recipes={})
        ckpt = (types.SimpleNamespace(filename="Anima-3.8B-v1.1.safetensors"), anima_family, None)
        with mock.patch.object(family_controls, "loaded", return_value=(FakeModel(patcher_v2), anima_family, None)):
            family_controls.setup_values(p_ui_off, {"dual_connector": "Off", "dual_connector_strength": 1.0, "dual_connector_negative": False, "dual_connector_neg_strength": 1.0})
            family_controls.setup_values(p_ui_def, {"dual_connector": "Automatic", "dual_connector_strength": 1.0, "dual_connector_negative": False, "dual_connector_neg_strength": 1.0})
            family_controls.setup_values(p_ui_str, {"dual_connector": "Automatic", "dual_connector_strength": 0.8, "dual_connector_negative": True, "dual_connector_neg_strength": 0.6})
    finally:
        family_controls.reset()

    with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tf:
        tmp_v2_path = tf.name
    try:
        safetensors.torch.save_file(fake_v2_sd, tmp_v2_path, metadata={"architecture": anima38b.BUNDLE_ARCHITECTURE})
        tmp_rej = role_loader.rejection(tmp_v2_path)
    finally:
        if os.path.exists(tmp_v2_path):
            os.remove(tmp_v2_path)

    checks["C6: pipeline, loader, cache clear, prompt syntax, missing TE error, and UI controls"] = (
        not anima_family.forbidden
        and tmp_rej is None
        and "anima_qwen35" in anima_family.recipes
        and seen_clean_sd["keys"] == {"net.blocks.0.weight"}
        and anima38b.has_bundled_v2(loaded_patcher)
        and cache_cleared_on_non_anima
        and p_auto.extra_generation_params.get("Anima connector") == "Semantic Connector v2"
        and getattr(p_auto, "video_latent", "MISSING") is None
        and "anima_v2_run" in sched_auto[0][0][0][1][0][1]
        and "anima_v2_run" not in sched_auto[1][0][0][1][0][1]
        and tuple(sched_auto[0][0][0][1][0][0].shape) != (1, 512, 1024)
        and "Anima connector" not in p_off.extra_generation_params
        and "anima_v2_run" not in sched_off[0][0][0][1][0][1]
        and p_neg.extra_generation_params.get("Anima negative connector") == 0.75
        and "anima_v2_run" in sched_neg[1][0][0][1][0][1]
        and len(sched_edit[0][0]) == 2 and all("anima_v2_run" in seg[1][0][1] for seg in sched_edit[0][0])
        and len(sched_and[0]) == 2 and all("anima_v2_run" in branch[0][1][0][1] for branch in sched_and[0])
        and "red fox in forest" in seen_prompts
        and "Anima connector" not in p_29b.extra_generation_params
        and missing_qwen_err is not None and "qwen35_4b.safetensors" in missing_qwen_err
        and ui_v2[ctrl.dual_connector].get("visible") is True
        and ui_v2[ctrl.dual_connector].get("value") == "Automatic"
        and ui_v2[ctrl.dual_connector].get("choices") == ["Automatic", "Off"]
        and ui_29b[ctrl.dual_connector].get("visible") is False
        and ui_none[ctrl.dual_connector].get("visible") is False
        and p_ui_off.recipes == {"anima_qwen35": False}
        and p_ui_def.recipes == {}
        and p_ui_str.recipes == {"anima_qwen35": {"strength": 0.8, "negative": True, "negative_strength": 0.6}}
        and ckpt[1] is anima_family
    )

    failed = []
    for name, outcome in checks.items():
        if isinstance(outcome, tuple) and len(outcome) == 2 and outcome[0] == "SKIP":
            print(outcome[1])
        else:
            ok = bool(outcome)
            if not ok:
                failed.append(name)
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
        import importlib
        importlib.import_module("modules.processing")
        failed = run_checks()
    if failed:
        print("FAILED:", failed)
        return 1
    print("OK")
    return 0


def test_anima_38b():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
