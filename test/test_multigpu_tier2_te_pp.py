"""CPU-only unit tests for MultiGPU Tier 2 Pipeline Parallelism on standalone LLM Text Encoders.

All tests run strictly without live GPU queries (CUDA_VISIBLE_DEVICES="").
Runnable both via pytest (Python 3.14) and directly via `python -B test/test_multigpu_tier2_te_pp.py` (Python 3.12).

Covers:
1. Byte-weighted TE partitioning (`build_te_pp_plan`):
   - Heterogeneous Qwen3.5 (3:1 GatedDeltaNet / GatedAttention), huge `embed_tokens` + `visual`
     pinned on `d_0`, `norm` + `lm_head` + `mtp` + `dflash` pinned on `d_{K-1}`.
   - Heterogeneous Gemma4 (double-wide MLPs on KV-shared tail, `embed_tokens_per_layer` +
     `per_layer_model_projection` + `per_layer_projection_norm` + `vision_model` +
     `audio_model` / `audio_tower` + projectors pinned on `d_0`, `norm` + `_suppress_tokens`
     pinned on `d_{K-1}`, and per-block `layer_scalar` buffers mapped to owning blocks).
   - Asymmetric GPU budgets, `hybrid_vbar` flag, and `LTXAVTEModel`-style sibling projection on `d_0`.
2. Miniature `Llama2_` (standard, Gemma3 `[global, sliding]` RoPE, Qwen3-VL `deepstack_embeds`):
   - Bit-exact forward parity vs unsharded execution across 2-3 simulated stage devices.
   - Verified single-per-stage `x`, `mask`, `freqs_cis` hops and `optimized_attention_for_device(layer_dev)` re-resolution.
   - Multi-layer `intermediate_output` (`list[int]`, `"all"` < 48L on `d_{K-1}`, `"all"` >= 48L on CPU,
     single `int` with `final_layer_norm_intermediate=True`) returned on `d_0`.
   - Tied `embed_tokens` logits (`BaseGenerate._logits` and `BaseQwen3.logits`) and untied `lm_head` logits.
   - Per-shard `FixedKVState.shared` in `Llama2_.init_kv_cache` + prefill/decode parity.
3. Miniature `Qwen35Transformer` + `Qwen35`:
   - Bit-exact forward + multi-layer `intermediate_output` + tied/untied logits parity.
   - Per-shard `LinearKV.deferred_tracker` and `GatedAttention.init_kv_cache` shared trackers.
   - Per-device `VerifyTree.for_device` + `KVCacheModel.set_verification_tree` and `VerifyTree.update` sync.
4. Miniature `Gemma4Transformer` + `Gemma4Base`:
   - Bit-exact forward parity with `per_layer_inputs` sliced per layer to `layer_dev` AND E2B/E4B
     KV sharing (`num_kv_shared_layers > 0`) forwarding the 2 source `(xk, xv)` pairs ONCE across shard cuts.
   - Prefill + autoregressive decode parity across KV-sharing shard cut + `(layer_dev, cache_cls, length)` trackers.
   - Tied `embed_tokens` logits + softcapping + `_suppress_tokens`.
5. Miniature `MuseGlimmerModel` + `MuseGlimmer`:
   - Bit-exact forward + multi-layer `intermediate_output` + `attention_mask` stage hops + `_logits` parity.
   - `init_layer_caches` shared trackers keyed by `(layer_dev, geom)`.
6. `apply_te_pipeline_parallel` returning `None` on unsupported models, dynamic->classic patcher upgrade,
   `unshard_te_pipeline_parallel` clean restoration, and `multigpu.apply_te_sharding` fallback behavior.
"""

from __future__ import annotations

import copy
import os
import sys
import types
from dataclasses import dataclass, field

import torch
import torch.nn as nn

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _ensure_cpu_comfy_args() -> None:
    import comfy.cli_args

    comfy.cli_args.args.cpu = True


_ensure_cpu_comfy_args()

import comfy.model_management  # noqa: E402
import comfy.ops  # noqa: E402
from comfy.model_patcher import ModelPatcher  # noqa: E402
from comfy.patcher_extension import CallbacksMP  # noqa: E402
import comfy.text_encoders.llama as llama_mod  # noqa: E402
from comfy.text_encoders.llama import (  # noqa: E402
    BaseGenerate,
    BaseLlama,
    BaseQwen3,
    FixedKV,
    KVCacheModel,
    Llama2_,
    Llama2Config,
    VerifyTree,
)
from comfy.text_encoders.qwen35 import (  # noqa: E402
    LinearKV,
    MTPHead,
    Qwen35,
    Qwen35Config,
    Qwen35Transformer,
)
from comfy.text_encoders.gemma4 import (  # noqa: E402
    Gemma4Base,
    Gemma4Config,
    Gemma4Transformer,
    RingKV,
)
from comfy.text_encoders.muse_glimmer import (  # noqa: E402
    MuseGlimmer,
    MuseGlimmerConfig,
    MuseGlimmerModel,
    MuseRingKV,
)
from modules_forge import pp_text_encoders  # noqa: E402
from modules_forge.pp_text_encoders import (  # noqa: E402
    apply_te_pipeline_parallel,
    build_te_pp_plan,
    detect_te_family,
    supports_pp_text_encoder,
    unshard_te_pipeline_parallel,
)

GIB = 1024 ** 3
MIB = 1024 ** 2


# ---------------------------------------------------------------------------
# Helpers: deterministic weight init, transfer recorder, miniature configs
# ---------------------------------------------------------------------------


def _seed_module_params(module: nn.Module, seed: int = 1234) -> None:
    """Deterministically populate every parameter and buffer (no uninitialized torch.empty garbage)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if param.is_floating_point():
                if "norm" in name or "A_log" in name or "dt_bias" in name:
                    if "A_log" in name:
                        param.copy_(torch.randn(param.shape, generator=g, dtype=torch.float32).to(param.dtype) * 0.1 - 1.0)
                    elif "dt_bias" in name:
                        param.copy_(torch.randn(param.shape, generator=g, dtype=torch.float32).to(param.dtype) * 0.1)
                    else:
                        param.copy_(torch.ones(param.shape, dtype=param.dtype) + torch.randn(param.shape, generator=g, dtype=torch.float32).to(param.dtype) * 0.02)
                else:
                    param.copy_(torch.randn(param.shape, generator=g, dtype=torch.float32).to(param.dtype) * 0.04)
        for name, buf in module.named_buffers():
            if "layer_scalar" in name:
                buf.fill_(0.95)


class _TransferRecorder:
    """Simulated cross-device hop hook on CPU that records every PP transfer without touching CUDA."""

    def __init__(self) -> None:
        self.events: list[tuple[str | None, torch.device, tuple[int, ...]]] = []

    def __call__(self, tensor: torch.Tensor, target_device: torch.device, tag: str | None) -> torch.Tensor:
        self.events.append((tag, torch.device(target_device), tuple(tensor.shape)))
        return tensor.clone()

    def tags(self) -> list[str | None]:
        return [e[0] for e in self.events]

    def by_tag(self, tag: str) -> list[tuple[str | None, torch.device, tuple[int, ...]]]:
        return [e for e in self.events if e[0] == tag]

    def clear(self) -> None:
        self.events.clear()


class _FakeCLIP:
    """Lightweight CLIP-like wrapper supporting .clone(), .patcher, and .cond_stage_model."""

    def __init__(self, cond_stage_model: nn.Module, patcher: ModelPatcher | None = None):
        self.cond_stage_model = cond_stage_model
        cpu = torch.device("cpu")
        self.patcher = patcher if patcher is not None else ModelPatcher(cond_stage_model, load_device=cpu, offload_device=cpu)

    def clone(self, disable_dynamic: bool = False) -> "_FakeCLIP":
        cloned = _FakeCLIP(self.cond_stage_model, self.patcher.clone(disable_dynamic=disable_dynamic))
        return cloned


class _MiniLlamaWrapper(BaseLlama, BaseGenerate, nn.Module):
    def __init__(self, config, dtype=torch.float32, device="cpu", ops=comfy.ops.manual_cast):
        super().__init__()
        self.num_layers = config.num_hidden_layers
        self.model = Llama2_(config, device=device, dtype=dtype, ops=ops)
        self.dtype = dtype


class _MiniQwen3Wrapper(BaseLlama, BaseQwen3, BaseGenerate, nn.Module):
    def __init__(self, config, dtype=torch.float32, device="cpu", ops=comfy.ops.manual_cast):
        super().__init__()
        self.num_layers = config.num_hidden_layers
        self.model = Llama2_(config, device=device, dtype=dtype, ops=ops)
        self.dtype = dtype


class _MiniQwen35Wrapper(Qwen35):
    def __init__(self, config: Qwen35Config, dtype=torch.float32, device="cpu", ops=comfy.ops.manual_cast, with_visual=False, with_dflash=False):
        nn.Module.__init__(self)
        self.num_layers = config.num_hidden_layers
        self.model = Qwen35Transformer(config, device=device, dtype=dtype, ops=ops)
        self.mtp = MTPHead(config, device=device, dtype=dtype, ops=ops) if config.mtp else None
        self.dflash = nn.Linear(config.hidden_size, config.hidden_size, bias=False, device=device, dtype=dtype) if with_dflash else None
        self.visual = nn.Linear(config.hidden_size, config.hidden_size, bias=False, device=device, dtype=dtype) if with_visual else None
        self.generation_mode = False
        self.dtype = dtype


class _MiniGemma4Wrapper(Gemma4Base):
    def __init__(self, config: Gemma4Config, dtype=torch.float32, device="cpu", ops=comfy.ops.manual_cast, with_multimodal=False):
        super().__init__()
        self.num_layers = config.num_hidden_layers
        self.model = Gemma4Transformer(config, device=device, dtype=dtype, ops=ops)
        self.dtype = dtype
        if with_multimodal:
            self.vision_model = nn.Linear(32, 32, bias=False, device=device, dtype=dtype)
            self.multi_modal_projector = nn.Linear(32, config.hidden_size, bias=False, device=device, dtype=dtype)
            self.audio_tower = nn.Linear(32, 32, bias=False, device=device, dtype=dtype)
            self.audio_projector = nn.Linear(32, config.hidden_size, bias=False, device=device, dtype=dtype)


class _MiniMuseGlimmerWrapper(MuseGlimmer):
    def __init__(self, config: MuseGlimmerConfig, dtype=torch.float32, device="cpu", ops=comfy.ops.manual_cast):
        nn.Module.__init__(self)
        self.model = MuseGlimmerModel(config, device=device, dtype=dtype, operations=ops)
        self.num_layers = config.num_hidden_layers
        self.dtype = dtype
        self.dflash = None
        self.generation_mode = False
        self._ring_extra = 0


def _mini_llama_config(*, num_layers=6, lm_head=False, transformer_type="llama", sliding_attention=None, rope_theta=10000.0, rope_scale=None, q_norm=None, k_norm=None):
    cfg = Llama2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_theta=rope_theta,
        transformer_type=transformer_type,
        final_norm=True,
        lm_head=lm_head,
    )
    cfg.head_dim = 8
    cfg.rms_norm_add = transformer_type in ("gemma2", "gemma3")
    cfg.q_norm = q_norm
    cfg.k_norm = k_norm
    cfg.sliding_attention = sliding_attention
    cfg.rope_scale = rope_scale
    return cfg


def _mini_qwen35_config(*, num_layers=8, lm_head=False, mtp=False, vocab_size=64, hidden_size=32, intermediate_size=64):
    layer_types = [("full_attention" if (i + 1) % 4 == 0 else "linear_attention") for i in range(num_layers)]
    return Qwen35Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        partial_rotary_factor=0.5,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        conv_kernel_size=4,
        layer_types=layer_types,
        final_norm=True,
        lm_head=lm_head,
        mtp=mtp,
    )


def _mini_gemma4_config(*, num_layers=6, num_kv_shared_layers=3, use_double_wide_mlp=True, hidden_size_per_layer_input=12, vocab_size=64, suppress_tokens=None):
    cfg = Gemma4Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        partial_rotary_factor=0.5,
        final_norm=True,
        lm_head=False,
        final_logit_softcapping=30.0,
        hidden_size_per_layer_input=hidden_size_per_layer_input,
        num_kv_shared_layers=num_kv_shared_layers,
        use_double_wide_mlp=use_double_wide_mlp,
    )
    cfg.head_dim = 8
    cfg.global_head_dim = 16
    cfg.sliding_attention = [16, False]
    cfg.suppress_tokens = list(suppress_tokens) if suppress_tokens is not None else [1, 3]
    return cfg


def _mini_muse_config(*, num_layers=6, vocab_size=64):
    return MuseGlimmerConfig(
        hidden_size=32,
        intermediate_size=64,
        vocab_size=vocab_size,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        sliding_window=16,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-6,
    )


# ---------------------------------------------------------------------------
# Test 1: Byte-weighted TE partitioning (Qwen3.5, Gemma4, asymmetric, LTXAV)
# ---------------------------------------------------------------------------


def test_byte_weighted_partitioning_qwen35_gemma4_and_pinning():
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")
    dev2 = torch.device("cuda:2")

    # 1a. Qwen3.5 with huge embed_tokens (pinned on d_0), visual (d_0), norm+lm_head+mtp+dflash (d_{K-1})
    q_cfg = _mini_qwen35_config(num_layers=8, lm_head=True, mtp=True, vocab_size=8192, hidden_size=64, intermediate_size=128)
    q_wrap = _MiniQwen35Wrapper(q_cfg, device="meta", dtype=torch.float32, with_visual=True, with_dflash=True)
    assert supports_pp_text_encoder(q_wrap)
    assert detect_te_family(q_wrap) == "qwen35"

    embed_bytes = comfy.model_management.module_size(q_wrap.model.embed_tokens)
    block_bytes = [comfy.model_management.module_size(l) for l in q_wrap.model.layers]
    # Verify Qwen3.5 3:1 blocks actually have distinct sizes (linear vs full attention)
    assert block_bytes[0] != block_bytes[3]

    # Tight budget on d_0 where embed_tokens eats most of d_0's headroom, while d_1 has plenty of room
    budget_d0 = embed_bytes + sum(block_bytes[:2]) + 1024
    budget_d1 = sum(block_bytes) * 4
    plan_q = build_te_pp_plan(
        q_wrap,
        [dev0, dev1],
        reserve_bytes=0,
        free_memory_fn=lambda d: budget_d0 if d == dev0 else budget_d1,
    )
    assert plan_q.stage_devices == [dev0, dev1]
    assert plan_q.active_devices() == [dev0, dev1]
    assert plan_q.device_for("model.embed_tokens") == dev0
    assert plan_q.device_for("visual") == dev0
    assert plan_q.device_for("model.norm") == dev1
    assert plan_q.device_for("model.lm_head") == dev1
    assert plan_q.device_for("mtp") == dev1
    assert plan_q.device_for("mtp.layers.0.self_attn.q_proj") == dev1
    assert plan_q.device_for("dflash") == dev1
    # Because embed_tokens consumes most of d_0's budget, d_0 must receive strictly fewer layers than d_1
    s0_start, s0_end = plan_q.stage_ranges[0]
    s1_start, s1_end = plan_q.stage_ranges[1]
    assert s0_start == 0 and s0_end == s1_start and s1_end == 8
    assert (s0_end - s0_start) < (s1_end - s1_start), f"Expected fewer blocks on d_0 due to huge embed_tokens, got {plan_q.stage_ranges}"
    assert not plan_q.hybrid_vbar
    # Total accounted device_bytes equals full module_size
    assert sum(plan_q.device_bytes.values()) == comfy.model_management.module_size(q_wrap)

    # 1b. Gemma4 with double-wide MLPs on second half, per-layer inputs + vision + audio_tower on d_0,
    #     norm + _suppress_tokens on d_{K-1}, and per-block layer_scalar mapped to owning block!
    g_cfg = _mini_gemma4_config(num_layers=12, num_kv_shared_layers=6, use_double_wide_mlp=True, hidden_size_per_layer_input=16, vocab_size=128)
    g_wrap = _MiniGemma4Wrapper(g_cfg, device="cpu", dtype=torch.float32, with_multimodal=True)
    assert supports_pp_text_encoder(g_wrap)
    assert detect_te_family(g_wrap) == "gemma4"

    g_block_bytes = [comfy.model_management.module_size(l) for l in g_wrap.model.layers]
    # Double-wide MLP blocks (layers 6..11) must be significantly larger than early blocks (layers 0..5)
    assert sum(g_block_bytes[6:]) > sum(g_block_bytes[:6]) * 1.4

    plan_g = build_te_pp_plan(
        g_wrap,
        [dev0, dev1],
        reserve_bytes=0,
        free_memory_fn=lambda _d: 16 * GIB,
    )
    # With equal generous budgets and 2x-larger tail layers, byte-weighted cut puts >6 layers on d_0
    assert plan_g.stage_ranges[0][1] > 6, f"Expected >6 early layers on d_0 for double-wide MLP tail, got {plan_g.stage_ranges}"
    # Prelude pinning
    assert plan_g.device_for("model.embed_tokens") == dev0
    assert plan_g.device_for("model.embed_tokens_per_layer") == dev0
    assert plan_g.device_for("model.per_layer_model_projection") == dev0
    assert plan_g.device_for("model.per_layer_projection_norm") == dev0
    assert plan_g.device_for("vision_model") == dev0
    assert plan_g.device_for("multi_modal_projector") == dev0
    assert plan_g.device_for("audio_tower") == dev0
    assert plan_g.device_for("audio_projector") == dev0
    # Epilogue pinning
    assert plan_g.device_for("model.norm") == dev1
    assert plan_g.device_for("model._suppress_tokens") == dev1
    # Per-block layer_scalar buffer moves with its owning block!
    for stage_idx, (st, en) in enumerate(plan_g.stage_ranges):
        expected_dev = plan_g.stage_devices[stage_idx]
        for layer_idx in range(st, en):
            assert plan_g.device_for(f"model.layers.{layer_idx}") == expected_dev
            assert plan_g.device_for(f"model.layers.{layer_idx}.layer_scalar") == expected_dev
            assert plan_g.device_for(f"model.layers.{layer_idx}.mlp.gate_proj") == expected_dev

    # 1c. 3-GPU asymmetric budgets (96 GB + 32 GB + 16 GB) & hybrid_vbar when overflowing
    plan_g3 = build_te_pp_plan(
        g_wrap,
        [dev0, dev1, dev2],
        reserve_bytes=0,
        free_memory_fn=lambda d: {dev0: 96 * GIB, dev1: 32 * GIB, dev2: 16 * GIB}[d],
    )
    assert len(plan_g3.stage_ranges) == 3
    assert all(e > s for s, e in plan_g3.stage_ranges)
    assert plan_g3.device_bytes[dev0] > plan_g3.device_bytes[dev1] > plan_g3.device_bytes[dev2]

    plan_overflow = build_te_pp_plan(
        g_wrap,
        [dev0, dev1],
        reserve_bytes=0,
        free_memory_fn=lambda _d: 1024,  # tiny budget -> hybrid_vbar
    )
    assert plan_overflow.hybrid_vbar is True

    # 1d. LTXAVTEModel-style container with sibling text_embedding_projection pinned on d_0
    class _LTXAVLike(nn.Module):
        def __init__(self):
            super().__init__()
            self.gemma3_12b = nn.Module()
            self.gemma3_12b.transformer = _MiniLlamaWrapper(_mini_llama_config(num_layers=6))
            self.text_embedding_projection = nn.Linear(32, 32, bias=False)

    ltx = _LTXAVLike()
    assert supports_pp_text_encoder(ltx)
    plan_ltx = build_te_pp_plan(ltx, [dev0, dev1], reserve_bytes=0, free_memory_fn=lambda _d: 4 * GIB)
    assert plan_ltx.device_for("text_embedding_projection") == dev0
    assert plan_ltx.device_for("gemma3_12b.transformer.model.embed_tokens") == dev0
    assert plan_ltx.device_for("gemma3_12b.transformer.model.norm") == dev1

    # 1e. Verify fallback plan & partitioner work identically and match PPShardPlan interface
    fb_ranges = pp_text_encoders._fallback_partition_blocks_by_bytes(
        g_block_bytes,
        [dev0, dev1],
        [16 * GIB, 16 * GIB],
        prelude_bytes=0,
        epilogue_bytes=0,
    )
    assert fb_ranges[0][0] == 0 and fb_ranges[0][1] == fb_ranges[1][0] and fb_ranges[1][1] == 12
    assert fb_ranges[0][1] > 6
    fb_plan = pp_text_encoders._FallbackPPShardPlan(
        stage_devices=[dev0, dev1],
        stage_ranges=fb_ranges,
        module_device_map={"model.layers.0": dev0, "model.layers.11": dev1},
        device_bytes={dev0: 100, dev1: 100},
    )
    assert fb_plan.device_for("model.layers.0.mlp.gate_proj") == dev0
    assert fb_plan.device_for("model.layers.11.layer_scalar") == dev1
    assert fb_plan.stage_index_for(0) == 0 and fb_plan.stage_index_for(11) == 1
    assert fb_plan.active_devices() == [dev0, dev1]
    # When pipeline_parallel.py is present, build_te_pp_plan returns a real PPShardPlan instance
    try:
        from modules_forge.pipeline_parallel import PPShardPlan as _RealPPShardPlan
        assert isinstance(plan_q, _RealPPShardPlan)
        assert isinstance(plan_g, _RealPPShardPlan)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Test 2: Llama2_ parity (Gemma3 RoPE, DeepStack, intermediate_output, logits, KV)
# ---------------------------------------------------------------------------


def test_llama2_pp_forward_intermediate_deepstack_logits_and_kv_parity():
    torch.manual_seed(42)
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")
    dev2 = torch.device("cuda:2")

    # 2a. Gemma3-style Llama2_ with [global, sliding] RoPE, 6 layers across 3 stages,
    #     multi-layer intermediate_output (list[int], "all", single int) & tied logits.
    cfg = _mini_llama_config(
        num_layers=6,
        lm_head=False,
        transformer_type="gemma3",
        sliding_attention=[4, 4, False],
        rope_theta=[1000000.0, 10000.0],
        rope_scale=[8.0, 1.0],
        q_norm="gemma3",
        k_norm="gemma3",
    )
    wrap_ref = _MiniQwen3Wrapper(cfg, dtype=torch.float32, device="cpu")
    _seed_module_params(wrap_ref, seed=101)
    wrap_pp = copy.deepcopy(wrap_ref)

    tokens = torch.tensor([[1, 5, 12, 7, 3, 9]], dtype=torch.long)
    attn_mask = torch.tensor([[1, 1, 1, 1, 1, 0]], dtype=torch.long)

    # Unsharded reference
    with torch.no_grad():
        ref_x_list, ref_inter_list = wrap_ref.model(tokens, attention_mask=attn_mask, intermediate_output=[0, 2, 4, 6], final_layer_norm_intermediate=False)
        ref_x_all, ref_inter_all = wrap_ref.model(tokens, attention_mask=attn_mask, intermediate_output="all", final_layer_norm_intermediate=True)
        ref_x_single, ref_inter_single = wrap_ref.model(tokens, attention_mask=attn_mask, intermediate_output=-4, final_layer_norm_intermediate=True)
        ref_logits_qwen = wrap_ref.logits(ref_x_list)
        ref_logits_base = BaseGenerate._logits(wrap_ref, ref_x_list[:, -1:])

    # Configure PP on 3 stages with transfer hook + spy on optimized_attention_for_device
    rec = _TransferRecorder()
    wrap_pp.model._pp_layer_devices = [dev0, dev0, dev1, dev1, dev2, dev2]
    wrap_pp.model._pp_entry_device = dev0
    wrap_pp.model._pp_epilogue_device = dev2
    wrap_pp.model._pp_transfer_hook = rec

    resolved_attn_devs: list[torch.device] = []
    orig_opt_attn = llama_mod.optimized_attention_for_device

    def _spy_opt_attn(device, *args, **kwargs):
        resolved_attn_devs.append(torch.device(device))
        return orig_opt_attn(torch.device("cpu"), *args, **kwargs)

    llama_mod.optimized_attention_for_device = _spy_opt_attn
    try:
        with torch.no_grad():
            pp_x_list, pp_inter_list = wrap_pp.model(tokens, attention_mask=attn_mask, intermediate_output=[0, 2, 4, 6], final_layer_norm_intermediate=False)
            # Check exact stage hops: 2 hops for x (d0->d1, d1->d2), 2 for mask, freqs_cis moved once per stage
            assert [e[1] for e in rec.by_tag("x")] == [dev1, dev2]
            assert [e[1] for e in rec.by_tag("mask")] == [dev1, dev2]
            # Gemma3 freqs_cis is 2 tuples x 3 tensors = 6 tensors per stage boundary -> 12 total across 2 cuts
            freqs_devs = [e[1] for e in rec.by_tag("freqs_cis")]
            assert freqs_devs.count(dev1) == 6 and freqs_devs.count(dev2) == 6
            # Re-resolved optimized_attention_for_device for dev0, dev1, dev2!
            assert resolved_attn_devs == [dev0, dev1, dev2]
            # All 4 taps gathered onto epilogue dev2, final return moved to entry dev0
            assert [e[1] for e in rec.by_tag("intermediate_gather")] == [dev2, dev2, dev2, dev2]
            assert rec.by_tag("return_x")[-1][1] == dev0
            assert rec.by_tag("return_intermediate")[-1][1] == dev0

            rec.clear()
            pp_x_all, pp_inter_all = wrap_pp.model(tokens, attention_mask=attn_mask, intermediate_output="all", final_layer_norm_intermediate=True)
            pp_x_single, pp_inter_single = wrap_pp.model(tokens, attention_mask=attn_mask, intermediate_output=-4, final_layer_norm_intermediate=True)

            # Tied embed_tokens logits (BaseQwen3.logits and BaseGenerate._logits)
            rec.clear()
            pp_logits_qwen = wrap_pp.logits(pp_x_list)
            assert any(tag == "logits_input_embed" and dev == dev0 for tag, dev, _ in rec.events)
            rec.clear()
            pp_logits_base = BaseGenerate._logits(wrap_pp, pp_x_list[:, -1:])
            assert any(tag == "logits_input_embed" and dev == dev0 for tag, dev, _ in rec.events)
    finally:
        llama_mod.optimized_attention_for_device = orig_opt_attn

    torch.testing.assert_close(pp_x_list, ref_x_list, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pp_inter_list, ref_inter_list, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pp_x_all, ref_x_all, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pp_inter_all, ref_inter_all, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pp_x_single, ref_x_single, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pp_inter_single, ref_inter_single, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pp_logits_qwen, ref_logits_qwen, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pp_logits_base, ref_logits_base, atol=1e-6, rtol=1e-6)

    # 2b. Qwen3-VL DeepStack injection crossing a shard cut (i=0 on d0, i=1,2 on d1) + untied lm_head
    cfg_vl = _mini_llama_config(num_layers=4, lm_head=True, q_norm="gemma3", k_norm="gemma3")
    vl_ref = _MiniQwen3Wrapper(cfg_vl, dtype=torch.float32, device="cpu")
    _seed_module_params(vl_ref, seed=202)
    vl_pp = copy.deepcopy(vl_ref)

    vpm = torch.tensor([[False, True, True, False, False, False]])
    deepstack = [torch.randn(2, cfg_vl.hidden_size) * 0.1 for _ in range(3)]
    with torch.no_grad():
        ref_vl_x, _ = vl_ref.model(tokens, attention_mask=attn_mask, deepstack_embeds=deepstack, visual_pos_masks=vpm)
        ref_vl_logits = vl_ref.logits(ref_vl_x)
        ref_vl_base_logits = BaseGenerate._logits(vl_ref, ref_vl_x[:, -1:])

    rec_vl = _TransferRecorder()
    vl_pp.model._pp_layer_devices = [dev0, dev1, dev1, dev1]
    vl_pp.model._pp_entry_device = dev0
    vl_pp.model._pp_epilogue_device = dev1
    vl_pp.model._pp_transfer_hook = rec_vl
    with torch.no_grad():
        pp_vl_x, _ = vl_pp.model(tokens, attention_mask=attn_mask, deepstack_embeds=deepstack, visual_pos_masks=vpm)
        assert len(rec_vl.by_tag("visual_pos_masks")) == 1 and rec_vl.by_tag("visual_pos_masks")[0][1] == dev1
        assert [e[1] for e in rec_vl.by_tag("deepstack_embeds")] == [dev1, dev1]

        rec_vl.clear()
        pp_vl_logits = vl_pp.logits(pp_vl_x)
        assert any(tag == "logits_input_lm_head" and dev == dev1 for tag, dev, _ in rec_vl.events)
        assert any(tag == "logits_output" and dev == dev0 for tag, dev, _ in rec_vl.events)
        pp_vl_base_logits = BaseGenerate._logits(vl_pp, pp_vl_x[:, -1:])

    torch.testing.assert_close(pp_vl_x, ref_vl_x, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pp_vl_logits, ref_vl_logits, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pp_vl_base_logits, ref_vl_base_logits, atol=1e-6, rtol=1e-6)

    # 2c. 48-layer model with intermediate_output="all" gathers onto CPU (pinned CPU path) before torch.cat!
    cfg_48 = _mini_llama_config(num_layers=48, lm_head=False)
    cfg_48.hidden_size = 8
    cfg_48.intermediate_size = 16
    cfg_48.num_attention_heads = 2
    cfg_48.num_key_value_heads = 2
    cfg_48.head_dim = 4
    m48_ref = Llama2_(cfg_48, device="cpu", dtype=torch.float32, ops=comfy.ops.manual_cast)
    _seed_module_params(m48_ref, seed=303)
    m48_pp = copy.deepcopy(m48_ref)
    rec48 = _TransferRecorder()
    m48_pp._pp_layer_devices = [dev0] * 24 + [dev1] * 24
    m48_pp._pp_entry_device = dev0
    m48_pp._pp_epilogue_device = dev1
    m48_pp._pp_transfer_hook = rec48
    tok4 = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with torch.no_grad():
        r48_x, r48_inter = m48_ref(tok4, intermediate_output="all", final_layer_norm_intermediate=False)
        p48_x, p48_inter = m48_pp(tok4, intermediate_output="all", final_layer_norm_intermediate=False)
    gather_evs = rec48.by_tag("intermediate_gather")
    assert len(gather_evs) == 49
    assert all(dev == torch.device("cpu") for _, dev, _ in gather_evs)
    torch.testing.assert_close(p48_x, r48_x, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p48_inter, r48_inter, atol=1e-5, rtol=1e-5)

    # 2d. Llama2_.init_kv_cache creates per-shard FixedKVState.shared and keeps prefill+decode exact
    kv_ref = vl_ref.model.init_kv_cache(1, 16, torch.device("cpu"), torch.float32)
    kv_pp = vl_pp.model.init_kv_cache(1, 16, torch.device("cpu"), torch.float32)
    assert set(vl_pp.model._pp_kv_shared_by_dev.keys()) == {dev0, dev1}
    assert vl_pp.model._pp_kv_shared_by_dev[dev0][2] is not vl_pp.model._pp_kv_shared_by_dev[dev1][2]
    with torch.no_grad():
        rx0, _, kv_ref = vl_ref.model(tokens[:, :4], past_key_values=kv_ref)
        rx1, _, kv_ref = vl_ref.model(tokens[:, 4:5], past_key_values=kv_ref)
        px0, _, kv_pp = vl_pp.model(tokens[:, :4], past_key_values=kv_pp)
        px1, _, kv_pp = vl_pp.model(tokens[:, 4:5], past_key_values=kv_pp)
    torch.testing.assert_close(px0, rx0, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(px1, rx1, atol=1e-6, rtol=1e-6)

    # 2e. Full autoregressive .generate() greedy parity on tied & untied Llama2_ wrappers!
    # (Clone embeds because TransformerBlock.forward mutates x in-place via torch.add(..., out=output).)
    with torch.no_grad():
        emb_in = vl_ref.model.embed_tokens(tokens[:, :3], out_dtype=torch.float32)
        gen_ref_untied = vl_ref.generate(embeds=emb_in.clone(), do_sample=False, max_length=5, stop_tokens=[-1], execution_dtype=torch.float32)
        gen_pp_untied = vl_pp.generate(embeds=emb_in.clone(), do_sample=False, max_length=5, stop_tokens=[-1], execution_dtype=torch.float32)
        assert gen_pp_untied == gen_ref_untied

        emb_tied = wrap_ref.model.embed_tokens(tokens[:, :3], out_dtype=torch.float32)
        gen_ref_tied = wrap_ref.generate(embeds=emb_tied.clone(), do_sample=False, max_length=5, stop_tokens=[-1], execution_dtype=torch.float32)
        gen_pp_tied = wrap_pp.generate(embeds=emb_tied.clone(), do_sample=False, max_length=5, stop_tokens=[-1], execution_dtype=torch.float32)
        assert gen_pp_tied == gen_ref_tied


# ---------------------------------------------------------------------------
# Test 3: Qwen35Transformer parity + LinearKV/GatedAttention per-shard trackers + VerifyTree
# ---------------------------------------------------------------------------


def test_qwen35_pp_forward_kv_trackers_and_verify_tree():
    torch.manual_seed(77)
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")

    cfg = _mini_qwen35_config(num_layers=8, lm_head=False, mtp=True)
    q_ref = _MiniQwen35Wrapper(cfg, dtype=torch.float32, device="cpu")
    _seed_module_params(q_ref, seed=404)
    q_pp = copy.deepcopy(q_ref)

    tokens = torch.tensor([[2, 8, 15, 21, 33]], dtype=torch.long)
    attn_mask = torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.long)

    with torch.no_grad():
        ref_x, ref_inter = q_ref.model(tokens, attention_mask=attn_mask, intermediate_output=[0, 3, 5, 8], final_layer_norm_intermediate=False)
        ref_logits = q_ref.logits(ref_x)

    rec = _TransferRecorder()
    q_pp.model._pp_layer_devices = [dev0, dev0, dev0, dev0, dev1, dev1, dev1, dev1]
    q_pp.model._pp_entry_device = dev0
    q_pp.model._pp_epilogue_device = dev1
    q_pp.model._pp_transfer_hook = rec

    with torch.no_grad():
        pp_x, pp_inter = q_pp.model(tokens, attention_mask=attn_mask, intermediate_output=[0, 3, 5, 8], final_layer_norm_intermediate=False)
        assert [e[1] for e in rec.by_tag("x")] == [dev1]
        assert len(rec.by_tag("freqs_cis")) == 3  # (cos, sin, neg_sin) transferred once for dev1
        rec.clear()
        pp_logits = q_pp.logits(pp_x)
        assert any(tag == "logits_input_embed" and dev == dev0 for tag, dev, _ in rec.events)

    torch.testing.assert_close(pp_x, ref_x, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pp_inter, ref_inter, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pp_logits, ref_logits, atol=1e-6, rtol=1e-6)

    # Per-shard LinearKV.deferred_tracker and GatedAttention shared trackers
    kv_model = q_pp.init_kv_cache(1, 32, torch.device("cpu"), torch.float32, mtp=True)
    caches = kv_model.caches
    assert len(caches) == 8
    # Layers 0,1,2 (linear on dev0) share one ctl_tracker; layers 4,5,6 (linear on dev1) share another!
    assert isinstance(caches[0], LinearKV) and isinstance(caches[4], LinearKV)
    assert caches[0].ctl_tracker is caches[1].ctl_tracker is caches[2].ctl_tracker
    assert caches[4].ctl_tracker is caches[5].ctl_tracker is caches[6].ctl_tracker
    assert caches[0].ctl_tracker is not caches[4].ctl_tracker
    assert caches[0]._pp_device == dev0 and caches[4]._pp_device == dev1
    # Full attention layers 3 (dev0) and 7 (dev1) have distinct shared trackers!
    assert not isinstance(caches[3], LinearKV) and not isinstance(caches[7], LinearKV)
    assert caches[3].tracker is not caches[7].tracker
    assert caches[3]._pp_device == dev0 and caches[7]._pp_device == dev1

    # VerifyTree.for_device + KVCacheModel.set_verification_tree + update sync
    tree = VerifyTree([[[]]], 4, torch.device("cpu"))
    assert tree.for_device(torch.device("cpu")) is tree
    kv_model.set_verification_tree(tree)
    assert caches[0].ctl_tracker["tree"] is tree
    assert caches[4].ctl_tracker["tree"] is tree
    assert caches[3].tracker["tree"] is tree
    assert caches[7].tracker["tree"] is tree
    # Verify _VerifyTreeDeviceView stays in sync on tree.update(spec)
    view = llama_mod._VerifyTreeDeviceView(tree, torch.device("cpu"))
    tree._device_views[torch.device("meta")] = view
    tree.update([[], []])
    torch.testing.assert_close(view.mask, tree.mask)
    torch.testing.assert_close(view.positions, tree.positions)
    assert view.chain == tree.chain and view.fanout == tree.fanout
    kv_model.set_verification_tree(None)
    assert caches[0].ctl_tracker["tree"] is None and caches[7].tracker["tree"] is None


# ---------------------------------------------------------------------------
# Test 4: Gemma4Transformer parity (per_layer_inputs + KV sharing across shard cut + decode)
# ---------------------------------------------------------------------------


def test_gemma4_pp_per_layer_inputs_kv_sharing_decode_and_logits_parity():
    torch.manual_seed(99)
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")

    # 6 layers: sliding=[16, False] -> 0(S), 1(G), 2(S) are KV sources; 3(G), 4(S), 5(G) are KV-shared!
    # Cut between layer 2 and layer 3 so BOTH sliding (layer 2) and global (layer 1) KV sources live on dev0
    # while ALL KV-shared layers (3, 4, 5) execute on dev1!
    cfg = _mini_gemma4_config(
        num_layers=6,
        num_kv_shared_layers=3,
        use_double_wide_mlp=True,
        hidden_size_per_layer_input=12,
        vocab_size=64,
        suppress_tokens=[1, 3],
    )
    g_ref = _MiniGemma4Wrapper(cfg, dtype=torch.float32, device="cpu")
    _seed_module_params(g_ref, seed=505)
    g_pp = copy.deepcopy(g_ref)

    tokens = torch.tensor([[2, 5, 11, 19, 27]], dtype=torch.long)
    attn_mask = torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.long)

    # 4a. Plain forward (with input_ids -> per_layer_inputs, KV sharing across shard boundary,
    #     multi-layer intermediate_output, tied embed_tokens logits + softcapping + _suppress_tokens)
    with torch.no_grad():
        ref_x, ref_inter = g_ref.model(
            tokens,
            attention_mask=attn_mask,
            input_ids=tokens,
            intermediate_output=[0, 2, 4, 6],
            final_layer_norm_intermediate=False,
        )
        ref_x_all, ref_inter_all = g_ref.model(
            tokens,
            attention_mask=attn_mask,
            input_ids=tokens,
            intermediate_output="all",
            final_layer_norm_intermediate=True,
        )
        ref_logits = g_ref.logits(ref_x)

    rec = _TransferRecorder()
    g_pp.model._pp_layer_devices = [dev0, dev0, dev0, dev1, dev1, dev1]
    g_pp.model._pp_entry_device = dev0
    g_pp.model._pp_epilogue_device = dev1
    g_pp.model._pp_transfer_hook = rec

    with torch.no_grad():
        pp_x, pp_inter = g_pp.model(
            tokens,
            attention_mask=attn_mask,
            input_ids=tokens,
            intermediate_output=[0, 2, 4, 6],
            final_layer_norm_intermediate=False,
        )
        # Verify stage boundary hops:
        assert [e[1] for e in rec.by_tag("x")] == [dev1]
        assert [e[1] for e in rec.by_tag("mask")] == [dev1]
        # Gemma4 freqs_cis is [global, sliding] (2 tensors), transferred ONCE to dev1
        assert [e[1] for e in rec.by_tag("freqs_cis")] == [dev1, dev1]
        # per_layer_inputs[:, :, i, :] sliced directly for layers 3, 4, 5 -> 3 slices of shape (1, 5, 12)
        pli_evs = rec.by_tag("per_layer_input")
        assert len(pli_evs) == 3
        assert all(dev == dev1 and shape == (1, 5, 12) for _, dev, shape in pli_evs)
        # Source KV pairs forwarded ONCE for global (layer 3 -> cached for layer 5!) and ONCE for sliding (layer 4)
        assert len(rec.by_tag("shared_kv_k")) == 2 and all(e[1] == dev1 for e in rec.by_tag("shared_kv_k"))
        assert len(rec.by_tag("shared_kv_v")) == 2 and all(e[1] == dev1 for e in rec.by_tag("shared_kv_v"))

        pp_x_all, pp_inter_all = g_pp.model(
            tokens,
            attention_mask=attn_mask,
            input_ids=tokens,
            intermediate_output="all",
            final_layer_norm_intermediate=True,
        )
        rec.clear()
        pp_logits = g_pp.logits(pp_x)
        assert any(tag == "logits_input_embed" and dev == dev0 for tag, dev, _ in rec.events)
        # Verify suppress_tokens actually suppressed indices 1 and 3
        min_val = torch.finfo(pp_logits.dtype).min
        assert pp_logits[0, 0, 1].item() == min_val and pp_logits[0, 0, 3].item() == min_val

    torch.testing.assert_close(pp_x, ref_x, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pp_inter, ref_inter, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pp_x_all, ref_x_all, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pp_inter_all, ref_inter_all, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pp_logits, ref_logits, atol=1e-6, rtol=1e-6)

    # 4b. Prefill + autoregressive decode parity with KV sharing across shard cut + per-device init_kv_cache trackers
    # Also test a cut inside the non-shared layers (0 on dev0, 1..2 on dev1) to verify tracker keying by (layer_dev, cache_cls, length)
    g_pp_split = copy.deepcopy(g_ref)
    g_pp_split.model._pp_layer_devices = [dev0, dev1, dev1, dev1, dev1, dev1]
    g_pp_split.model._pp_transfer_hook = _TransferRecorder()
    caches_split = g_pp_split.init_kv_cache(1, 32, torch.device("cpu"), torch.float32)
    # Layer 0 (RingKV on dev0) and Layer 2 (RingKV on dev1) have the SAME cache_cls and length,
    # so they MUST have DISTINCT position/seqlen tracker tensors!
    assert isinstance(caches_split[0], RingKV) and isinstance(caches_split[2], RingKV)
    assert caches_split[0].position is not caches_split[2].position
    assert caches_split[0]._pp_device == dev0 and caches_split[2]._pp_device == dev1

    # Now test prefill + decode across the KV-sharing cut (0..2 on dev0, 3..5 on dev1)
    ref_caches = g_ref.init_kv_cache(1, 32, torch.device("cpu"), torch.float32)
    pp_caches = g_pp.init_kv_cache(1, 32, torch.device("cpu"), torch.float32)
    next_tok = torch.tensor([[14]], dtype=torch.long)
    with torch.no_grad():
        r_pre, _, ref_caches = g_ref.model(tokens, input_ids=tokens, past_key_values=ref_caches)
        r_dec, _, ref_caches = g_ref.model(next_tok, input_ids=next_tok, past_key_values=ref_caches)
        rec.clear()
        p_pre, _, pp_caches = g_pp.model(tokens, input_ids=tokens, past_key_values=pp_caches)
        rec.clear()
        p_dec, _, pp_caches = g_pp.model(next_tok, input_ids=next_tok, past_key_values=pp_caches)
        # During decode, the 2 source FixedKV/RingKV caches (global & sliding) are mirrored ONCE each to dev1
        assert len(rec.by_tag("shared_decode_kv_k")) == 2
        assert len(rec.by_tag("shared_decode_kv_v")) == 2

    torch.testing.assert_close(p_pre, r_pre, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(p_dec, r_dec, atol=1e-6, rtol=1e-6)

    # 4c. Full autoregressive .generate() greedy parity on Gemma4 with per_layer_inputs + KV sharing + tied logits!
    with torch.no_grad():
        g_emb = g_ref.model.embed_tokens(tokens[:, :3], out_dtype=torch.float32)
        g_gen_ref = g_ref.generate(
            embeds=g_emb.clone(),
            initial_input_ids=tokens[:, :3],
            do_sample=False,
            max_length=4,
            stop_tokens=[-1],
            execution_dtype=torch.float32,
        )
        g_gen_pp = g_pp.generate(
            embeds=g_emb.clone(),
            initial_input_ids=tokens[:, :3],
            do_sample=False,
            max_length=4,
            stop_tokens=[-1],
            execution_dtype=torch.float32,
        )
        assert g_gen_pp == g_gen_ref


# ---------------------------------------------------------------------------
# Test 5: MuseGlimmerModel parity + attention_mask hops + (layer_dev, geom) trackers
# ---------------------------------------------------------------------------


def test_muse_glimmer_pp_forward_intermediate_kv_and_logits_parity():
    torch.manual_seed(123)
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")

    cfg = _mini_muse_config(num_layers=8, vocab_size=64)
    m_ref = _MiniMuseGlimmerWrapper(cfg, dtype=torch.float32, device="cpu")
    _seed_module_params(m_ref, seed=606)
    m_pp = copy.deepcopy(m_ref)

    tokens = torch.tensor([[3, 7, 11, 15, 19, 23]], dtype=torch.long)
    attn_mask = torch.tensor([[1, 1, 1, 1, 1, 0]], dtype=torch.long)

    with torch.no_grad():
        ref_x, ref_inter = m_ref.model(tokens, attention_mask=attn_mask, intermediate_output=[0, 3, 6, 8], final_layer_norm_intermediate=False)
        ref_x_all, ref_inter_all = m_ref.model(tokens, attention_mask=attn_mask, intermediate_output="all", final_layer_norm_intermediate=True)
        ref_logits = m_ref.logits(ref_x)

    rec = _TransferRecorder()
    m_pp.model._pp_layer_devices = [dev0, dev0, dev0, dev0, dev1, dev1, dev1, dev1]
    m_pp.model._pp_entry_device = dev0
    m_pp.model._pp_epilogue_device = dev1
    m_pp.model._pp_transfer_hook = rec

    with torch.no_grad():
        pp_x, pp_inter = m_pp.model(tokens, attention_mask=attn_mask, intermediate_output=[0, 3, 6, 8], final_layer_norm_intermediate=False)
        assert [e[1] for e in rec.by_tag("x")] == [dev1]
        assert [e[1] for e in rec.by_tag("attention_mask")] == [dev1]
        assert len(rec.by_tag("freqs_cis")) == 3  # (cos, sin, neg_sin) transferred once for dev1
        assert [e[1] for e in rec.by_tag("intermediate_gather")] == [dev1, dev1, dev1, dev1]
        assert rec.by_tag("return_x")[-1][1] == dev0
        assert rec.by_tag("return_intermediate")[-1][1] == dev0

        pp_x_all, pp_inter_all = m_pp.model(tokens, attention_mask=attn_mask, intermediate_output="all", final_layer_norm_intermediate=True)
        rec.clear()
        pp_logits = m_pp.logits(pp_x)
        assert any(tag == "logits_input_lm_head" and dev == dev1 for tag, dev, _ in rec.events)
        assert any(tag == "logits_output" and dev == dev0 for tag, dev, _ in rec.events)

    torch.testing.assert_close(pp_x, ref_x, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pp_inter, ref_inter, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pp_x_all, ref_x_all, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pp_inter_all, ref_inter_all, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pp_logits, ref_logits, atol=1e-6, rtol=1e-6)

    # init_layer_caches keys shared by (layer_dev, geom):
    # Layers 0,1,2 are MuseRingKV on dev0 (share tracker); layers 4,5,6 are MuseRingKV on dev1 (distinct tracker!);
    # Layer 3 is FixedKVCache on dev0; Layer 7 is FixedKVCache on dev1 (distinct tracker!).
    kv_model = m_pp.init_kv_cache(1, 64, torch.device("cpu"), torch.float32)
    caches = kv_model.caches
    assert isinstance(caches[0], MuseRingKV) and isinstance(caches[4], MuseRingKV)
    assert caches[0].tracker is caches[1].tracker is caches[2].tracker
    assert caches[4].tracker is caches[5].tracker is caches[6].tracker
    assert caches[0].tracker is not caches[4].tracker
    assert caches[3].tracker is not caches[7].tracker
    assert caches[0]._pp_device == dev0 and caches[4]._pp_device == dev1


# ---------------------------------------------------------------------------
# Test 6: apply_te_pipeline_parallel, unsupported fallback, & unshard restoration
# ---------------------------------------------------------------------------


def test_apply_unshard_lifecycle_and_unsupported_fallback():
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")

    # 6a. Unsupported models return False / None cleanly (for auto fallback)
    unsupported_mod = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 16))
    unsupported_clip = _FakeCLIP(unsupported_mod)
    assert not supports_pp_text_encoder(unsupported_mod)
    assert not supports_pp_text_encoder(unsupported_clip)
    assert not supports_pp_text_encoder(None)
    assert apply_te_pipeline_parallel(unsupported_clip, [dev0, dev1]) is None
    assert apply_te_pipeline_parallel(None, [dev0, dev1]) is None

    # Single device or 1-layer TE cannot be pipeline-sharded -> returns None
    one_layer_wrap = _MiniLlamaWrapper(_mini_llama_config(num_layers=1))
    assert supports_pp_text_encoder(one_layer_wrap)
    assert apply_te_pipeline_parallel(_FakeCLIP(one_layer_wrap), [dev0, dev1]) is None

    wrap = _MiniLlamaWrapper(_mini_llama_config(num_layers=6))
    _seed_module_params(wrap, seed=707)
    clip = _FakeCLIP(wrap)
    assert apply_te_pipeline_parallel(clip, [dev0]) is None

    # 6b. Supported CLIP wrapper: clones clip, attaches shard_plan + _pp_layer_devices + ON_LOAD hook
    sharded = apply_te_pipeline_parallel(
        clip,
        [dev0, dev1],
        reserve_bytes=0,
        free_memory_fn=lambda _d: 8 * GIB,
    )
    assert sharded is not None and sharded is not clip
    assert clip.patcher.shard_plan is None  # original clip patcher untouched
    assert sharded.patcher.shard_plan is not None
    assert sharded.patcher.shard_plan.stage_devices == [dev0, dev1]
    assert sharded.patcher.load_device == dev0
    assert sharded.patcher.model_options.get("pipeline_parallel_plan") is sharded.patcher.shard_plan
    assert len(wrap.model._pp_layer_devices) == 6
    assert wrap.model._pp_plan is sharded.patcher.shard_plan
    on_load_cbs = sharded.patcher.get_all_callbacks(CallbacksMP.ON_LOAD)
    assert isinstance(sharded.patcher.callbacks[CallbacksMP.ON_LOAD], dict)
    assert any(getattr(cb, "_is_te_pp_buffer_sync", False) for cb in on_load_cbs)
    # Triggering ON_LOAD callback on CPU without CUDA must be a safe no-op
    for cb in on_load_cbs:
        cb(sharded.patcher, dev0, 0, False, True)
    # Calling apply_te_pipeline_parallel twice must replace callback idempotently (never duplicate)
    sharded_again = apply_te_pipeline_parallel(
        sharded,
        [dev0, dev1],
        reserve_bytes=0,
        free_memory_fn=lambda _d: 8 * GIB,
    )
    assert len(sharded_again.patcher.get_all_callbacks(CallbacksMP.ON_LOAD)) == 1
    # Verify real ModelPatcher.load(cpu, full_load=True) fires ON_LOAD callbacks cleanly with our dict structure
    load_wrap = _MiniLlamaWrapper(_mini_llama_config(num_layers=4))
    _seed_module_params(load_wrap, seed=808)
    load_clip = _FakeCLIP(load_wrap)
    load_clip.patcher.add_callback_with_key(
        CallbacksMP.ON_LOAD,
        pp_text_encoders.TE_PP_CALLBACK_KEY,
        pp_text_encoders._make_on_load_buffer_sync(sharded.patcher.shard_plan),
    )
    load_clip.patcher.load(device_to=torch.device("cpu"), full_load=True)

    # 6c. Dynamic patcher upgrade via ensure_classic_patcher_for_sharding
    class _MockDynamicPatcher(ModelPatcher):
        def __init__(self, model):
            super().__init__(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
            self._dyn = True
            self.delegated = False

        def is_dynamic(self):
            return self._dyn

        def clone(self, disable_dynamic=False):
            c = _MockDynamicPatcher(self.model)
            c._dyn = False if disable_dynamic else self._dyn
            return c

        def get_non_dynamic_delegate(self):
            c = self.clone(disable_dynamic=True)
            c.delegated = True
            return c

    dyn_wrap = _MiniLlamaWrapper(_mini_llama_config(num_layers=4))
    dyn_clip = _FakeCLIP(dyn_wrap, patcher=_MockDynamicPatcher(dyn_wrap))
    sharded_dyn = apply_te_pipeline_parallel(
        dyn_clip,
        [dev0, dev1],
        reserve_bytes=0,
        free_memory_fn=lambda _d: 8 * GIB,
    )
    assert sharded_dyn is not None
    assert not sharded_dyn.patcher.is_dynamic()
    assert getattr(sharded_dyn.patcher, "delegated", False) is True
    assert sharded_dyn.patcher.shard_plan is not None
    unshard_te_pipeline_parallel(sharded_dyn)

    # 6d. unshard_te_pipeline_parallel cleanly restores unsharded state (ZERO PP hooks left!)
    unshard_te_pipeline_parallel(sharded)
    assert sharded.patcher.shard_plan is None
    assert "pipeline_parallel_plan" not in sharded.patcher.model_options
    assert not hasattr(wrap.model, "_pp_layer_devices")
    assert not hasattr(wrap.model, "_pp_plan")
    assert not any(
        getattr(cb, "_is_te_pp_buffer_sync", False)
        for cb in sharded.patcher.get_all_callbacks(CallbacksMP.ON_LOAD)
    )
    # Forward works cleanly on CPU after unsharding
    with torch.no_grad():
        out_x, _ = wrap.model(torch.tensor([[1, 2, 3]], dtype=torch.long))
    assert out_x.shape == (1, 3, 32) and out_x.device == torch.device("cpu")
    # Idempotent second call
    unshard_te_pipeline_parallel(sharded)
    unshard_te_pipeline_parallel(None)


def test_te_pp_cuda_device_context_switching() -> None:
    """Verify Llama2_, Gemma4Transformer, and MuseGlimmerModel enter cuda_device_context per stage when PP uses CUDA devices."""
    import contextlib

    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")
    entered: list[torch.device] = []
    orig_ctx = comfy.model_management.cuda_device_context
    orig_init = torch.cuda.is_initialized
    orig_avail = torch.cuda.is_available

    @contextlib.contextmanager
    def _spy_cuda_ctx(dev):
        entered.append(torch.device(dev))
        yield

    models = [
        ("llama", _MiniLlamaWrapper(_mini_llama_config(num_layers=4, lm_head=False)).model),
        ("gemma4", _MiniGemma4Wrapper(_mini_gemma4_config(num_layers=4, num_kv_shared_layers=0, hidden_size_per_layer_input=0)).model),
        ("muse", _MiniMuseGlimmerWrapper(_mini_muse_config(num_layers=4)).model),
    ]
    input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    recorder = _TransferRecorder()

    comfy.model_management.cuda_device_context = _spy_cuda_ctx
    torch.cuda.is_initialized = lambda: True
    torch.cuda.is_available = lambda: True
    try:
        for name, mod in models:
            _seed_module_params(mod, seed=2100)
            mod.eval()

            # 1. pp_devices is None -> zero cuda_device_context invocations!
            entered.clear()
            with torch.no_grad():
                _ = mod(input_ids)
            assert entered == [], f"{name}: unexpected cuda_device_context calls when PP off: {entered}"

            # 2. pp_devices set with simulated CUDA devices -> enters dev0, dev1 for layers + dev1 for epilogue!
            entered.clear()
            recorder.clear()
            mod._pp_layer_devices = [dev0, dev0, dev1, dev1]
            mod._pp_entry_device = dev0
            mod._pp_epilogue_device = dev1
            mod._pp_transfer_hook = recorder
            try:
                with torch.no_grad():
                    _ = mod(input_ids)
            finally:
                for attr in ("_pp_layer_devices", "_pp_entry_device", "_pp_epilogue_device", "_pp_transfer_hook"):
                    if hasattr(mod, attr):
                        delattr(mod, attr)

            assert dev0 in entered, f"{name}: missing dev0 cuda_device_context enter: {entered}"
            assert dev1 in entered, f"{name}: missing dev1 cuda_device_context enter: {entered}"
            # 4 layer calls + at least 1 epilogue norm call
            assert len(entered) >= 5, f"{name}: expected >=5 stage/epilogue context enters, got {entered}"
            assert entered[:4] == [dev0, dev0, dev1, dev1], f"{name}: wrong layer device order: {entered}"
            assert entered[-1] == dev1, f"{name}: expected epilogue on dev1, got {entered}"
    finally:
        comfy.model_management.cuda_device_context = orig_ctx
        torch.cuda.is_initialized = orig_init
        torch.cuda.is_available = orig_avail
    assert not torch.cuda.is_initialized()


def test_cfg_guider_propagates_and_cleans_prefetch_peer_pool() -> None:
    """Verify CFGGuider.outer_sample propagates prefetch_peer_pool set in pre_run() and pops it in finally."""
    import comfy.sampler_helpers
    import comfy.samplers as samplers_mod
    from modules_forge import multigpu as multigpu_mod

    sentinel_ring = object()
    logged_calls: list[tuple[str, list[torch.device]]] = []

    class _FakePlan:
        def active_devices(self):
            return [torch.device("cpu"), torch.device("cpu")]

    class _FakePatcher:
        def __init__(self):
            self.load_device = torch.device("cpu")
            self.model_options = {}
            self.peer_offload_plan = _FakePlan()
            self.cleaned = False

        def model_dtype(self):
            return torch.float32

        def pre_run(self):
            self.model_options.setdefault("transformer_options", {})["prefetch_peer_pool"] = sentinel_ring

        def cleanup(self):
            self.cleaned = True

    orig_prepare = comfy.sampler_helpers.prepare_sampling
    orig_clones = comfy.sampler_helpers.prepare_model_patcher_multigpu_clones
    orig_cleanup = comfy.sampler_helpers.cleanup_models
    orig_log = multigpu_mod._log_multigpu_vram_summary

    comfy.sampler_helpers.prepare_sampling = lambda mp, shape, conds, opts: (object(), conds, [])
    comfy.sampler_helpers.prepare_model_patcher_multigpu_clones = lambda mp, loaded, opts: []
    comfy.sampler_helpers.cleanup_models = lambda conds, loaded: None
    multigpu_mod._log_multigpu_vram_summary = lambda label, devs: logged_calls.append((label, list(devs)))
    try:
        # Case 1: normal return
        guider = object.__new__(samplers_mod.CFGGuider)
        guider.model_patcher = _FakePatcher()
        guider.model_options = {"transformer_options": {"existing": 1}}
        guider.conds = {}
        seen_pool = []

        def _fake_inner(noise, latent_image, device, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=None):
            seen_pool.append(guider.model_options.get("transformer_options", {}).get("prefetch_peer_pool"))
            return latent_image

        guider.inner_sample = _fake_inner
        z = torch.zeros(1, 4, 2, 2)
        out = guider.outer_sample(z, z, None, torch.tensor([1.0, 0.0]), disable_pbar=True, seed=0)
        assert out is not None
        assert seen_pool == [sentinel_ring]
        assert "prefetch_peer_pool" not in guider.model_options["transformer_options"]
        assert guider.model_options["transformer_options"]["existing"] == 1
        assert guider.model_patcher.cleaned is True
        assert logged_calls and logged_calls[-1][0] == "post_sample" and len(logged_calls[-1][1]) == 2

        # Case 2: exception inside inner_sample still pops prefetch_peer_pool in finally
        logged_calls.clear()
        guider2 = object.__new__(samplers_mod.CFGGuider)
        guider2.model_patcher = _FakePatcher()
        guider2.model_options = {}
        guider2.conds = {}

        def _boom_inner(*args, **kwargs):
            assert guider2.model_options["transformer_options"]["prefetch_peer_pool"] is sentinel_ring
            raise RuntimeError("boom")

        guider2.inner_sample = _boom_inner
        try:
            guider2.outer_sample(z, z, None, torch.tensor([1.0, 0.0]), disable_pbar=True, seed=0)
            raise AssertionError("expected RuntimeError")
        except RuntimeError as exc:
            assert "boom" in str(exc)
        assert "prefetch_peer_pool" not in guider2.model_options.get("transformer_options", {})
        assert guider2.model_patcher.cleaned is True
        assert logged_calls and logged_calls[-1][0] == "post_sample"
    finally:
        comfy.sampler_helpers.prepare_sampling = orig_prepare
        comfy.sampler_helpers.prepare_model_patcher_multigpu_clones = orig_clones
        comfy.sampler_helpers.cleanup_models = orig_cleanup
        multigpu_mod._log_multigpu_vram_summary = orig_log
    assert not torch.cuda.is_initialized()


def _run_all() -> None:
    tests = [
        test_byte_weighted_partitioning_qwen35_gemma4_and_pinning,
        test_llama2_pp_forward_intermediate_deepstack_logits_and_kv_parity,
        test_qwen35_pp_forward_kv_trackers_and_verify_tree,
        test_gemma4_pp_per_layer_inputs_kv_sharing_decode_and_logits_parity,
        test_muse_glimmer_pp_forward_intermediate_kv_and_logits_parity,
        test_apply_unshard_lifecycle_and_unsupported_fallback,
        test_te_pp_cuda_device_context_switching,
        test_cfg_guider_propagates_and_cleans_prefetch_peer_pool,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)} TIER 2 TE PP TESTS PASSED")


if __name__ == "__main__":
    _run_all()
