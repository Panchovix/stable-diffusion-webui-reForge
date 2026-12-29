"""CPU-only unit tests for MultiGPU Tier 2 Pipeline Parallelism Core Engine, 1F1B Executor,
and Diffusion Model Stage Adapters.

All tests run strictly without live GPU queries (CUDA_VISIBLE_DEVICES="").
Runnable both via pytest (Python 3.14) and directly via `python -B test/test_multigpu_tier2_pp.py` (Python 3.12).

Covers:
1. partition_blocks_by_bytes on heterogeneous block sizes (Flux Double vs Single),
   capacity-bound asymmetric 96+16GB, FLOP-balanced 1F1B cuts (with water-filling),
   prelude/epilogue pinning, and edge cases.
2. PPShardPlan prefix hierarchy device_for, stage_index_for, active_devices,
   hybrid_vbar detection, VaceWanModel & WanModel_S2V co-location, and family detection.
3. PPExecutor 1F1B multi-thread execution parity (M=1, 2, 4, 8 across K=2, 3, 4 stages),
   K-submits-per-step check, compiled-stage hooks, BaseModel apply_fn path, and clean
   error propagation without queue deadlock when bounded queues are saturated.
4. Real miniature diffusion model stage adapter parity on CPU for:
   - MOSSImage (including ShardedRefKV non-tensor wrapper & TorusLayout mirroring)
   - Flux (Double + Single + vec_orig, global_modulation=False/True, ControlNet input/output)
   - Flux3 (content_mode_blocks["image"] + single_blocks)
   - SingleStreamDiT (Krea 2)
   - QwenImageTransformer2DModel (including ControlNet input)
   - QwenImage21Transformer2DModel
   - MiniTrainDIT / Anima (including MultiDiffusion _anima_attn patch device move)
   - WanModel (plus VaceWanModel & WanModel_S2V plan co-location)
   - LTXVModel + GuideAttentionMask & CompressedTimestep zero-expansion movement helpers
   - UNetModel (SDXL/SD1.5 with hs skips, concurrent M=4 transformer_options isolation,
     and ControlNet LIFO scattering parity)
5. scatter_control_residuals (DiT forward + UNet LIFO) and apply_pipeline_parallel /
   unshard_diffusion_model full lifecycle & restoration.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import types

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

import comfy.model_patcher  # noqa: E402
import comfy.ops  # noqa: E402
from comfy.model_patcher import ModelPatcher  # noqa: E402
from comfy.patcher_extension import CallbacksMP  # noqa: E402
from modules_forge import pipeline_parallel as pp  # noqa: E402
from modules_forge.pipeline_parallel import (  # noqa: E402
    DeviceTensorCache,
    DiffusionStageAdapter,
    PPExecutor,
    PPShardPlan,
    PipelineStageModule,
    ShardedRefKV,
    _move_payload_to_device,
    apply_pipeline_parallel,
    build_diffusion_pp_plan,
    build_stage_adapter,
    detect_diffusion_family,
    partition_blocks_by_bytes,
    scatter_control_residuals,
    supports_model,
    supports_pp_diffusion,
    unshard_diffusion_model,
)

GIB = 1024 ** 3
MIB = 1024 ** 2
OPS = comfy.ops.disable_weight_init


def _init_deterministic_weights(module: nn.Module, seed: int = 1234, scale: float = 0.05) -> None:
    """Initialize all uninitialized/empty parameters deterministically on CPU."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if "norm" in name.lower() and param.ndim == 1:
                param.fill_(1.0)
            elif "bias" in name.lower():
                param.zero_()
            else:
                param.copy_(torch.randn(param.shape, generator=g, dtype=torch.float32).to(param.dtype) * scale)


class _DummyBaseModel(nn.Module):
    """Lightweight BaseModel wrapper for ModelPatcher + BaseModel._apply_model tests."""

    def __init__(self, diffusion_model: nn.Module):
        super().__init__()
        self.diffusion_model = diffusion_model
        self.device = torch.device("cpu")
        self.manual_cast_dtype = None
        self.current_patcher = None

        class _SimpleSampling:
            @staticmethod
            def calculate_input(sigma, noise):
                return noise * 0.5

            @staticmethod
            def timestep(sigma):
                return sigma * 10.0

            @staticmethod
            def calculate_denoised(sigma, model_output, model_input):
                return model_input - model_output * sigma.view(-1, *([1] * (model_output.ndim - 1)))

        self.model_sampling = _SimpleSampling()

    def get_dtype_inference(self):
        return getattr(self.diffusion_model, "dtype", None) or torch.float32

    def process_timestep(self, timestep, **kwargs):
        return timestep

    def apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
        sigma = t
        xc = self.model_sampling.calculate_input(sigma, x)
        t_proc = self.model_sampling.timestep(t).float()
        out = self.diffusion_model(xc, t_proc, context=c_crossattn, control=control, transformer_options=transformer_options, **kwargs)
        return self.model_sampling.calculate_denoised(sigma, out.float(), x)


class _SyntheticLinearChain(nn.Module):
    """Simple multi-block model for pure PPExecutor 1F1B & error-handling stress tests."""

    def __init__(self, num_blocks: int = 8, dim: int = 16, seed: int = 77):
        super().__init__()
        self.dtype = torch.float32
        self.in_proj = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_blocks)])
        self.out_proj = nn.Linear(dim, dim)
        _init_deterministic_weights(self, seed=seed, scale=0.1)

    def forward(self, x, timestep, **kwargs):
        h = self.in_proj(x) + timestep.view(-1, 1) * 0.01
        for blk in self.blocks:
            h = h + torch.tanh(blk(h))
        return self.out_proj(h)


class _SyntheticChainAdapter(DiffusionStageAdapter):
    family = "synthetic"
    dynamic_state_keys = ("h",)
    static_state_keys = ()

    def prepare_stage_input(self, x, timestep, kwargs, device, tensor_cache):
        h = self.model.in_proj(x.to(device)) + timestep.to(device).view(-1, 1) * 0.01
        return {"h": h, "transformer_options": dict(kwargs.get("transformer_options") or {})}

    def run_blocks(self, stage_idx, state, device, tensor_cache):
        start, end = self.plan.stage_ranges[stage_idx]
        h = state["h"]
        for i in range(start, end):
            h = h + torch.tanh(self.model.blocks[i](h))
        out = dict(state)
        out["h"] = h
        return out

    def finalize_output(self, state, device, tensor_cache):
        return self.model.out_proj(state["h"])


# ---------------------------------------------------------------------------
# 1. Byte-weighted partitioner tests
# ---------------------------------------------------------------------------


def test_partition_heterogeneous_flux_double_vs_single() -> None:
    # Flux-like: 19 Double blocks (340 MiB each = 6460 MiB) + 38 Single blocks (140 MiB each = 5320 MiB).
    # Naive block-count cut at 28 would put 7720 MiB on GPU 0 vs 4060 MiB on GPU 1!
    # Byte-weighted cut on 2 equal GPUs should cut around block 17 (~5780 vs ~6000 MiB).
    block_bytes = [340 * MIB] * 19 + [140 * MIB] * 38
    devs = [torch.device("cuda:0"), torch.device("cuda:1")]
    budgets = [16 * GIB, 16 * GIB]

    ranges = partition_blocks_by_bytes(block_bytes, devs, budgets, prelude_bytes=50 * MIB, epilogue_bytes=50 * MIB)
    assert len(ranges) == 2
    assert ranges[0][0] == 0 and ranges[0][1] == ranges[1][0] and ranges[1][1] == 57

    stage0_bytes = sum(block_bytes[ranges[0][0] : ranges[0][1]])
    stage1_bytes = sum(block_bytes[ranges[1][0] : ranges[1][1]])
    assert ranges[0][1] == 17, f"Expected byte-balanced cut at 17, got {ranges}"
    assert abs(stage0_bytes - stage1_bytes) <= 340 * MIB


def test_partition_capacity_bound_asymmetric_96_plus_16gb() -> None:
    # 40 uniform 2 GiB blocks = 80 GiB total, prelude = 4 GiB, epilogue = 2 GiB -> 86 GiB total.
    # GPU 0: 96 GiB free (R_0 = 92 GiB), GPU 1: 16 GiB free (R_1 = 14 GiB).
    # Sum(R) = 106 GiB; 80 / 106 = 0.755; with flops_weights=None -> capacity-bound proportional to R_k.
    block_bytes = [2 * GIB] * 40
    devs = [torch.device("cuda:0"), torch.device("cuda:1")]
    budgets = [96 * GIB, 16 * GIB]

    ranges = partition_blocks_by_bytes(block_bytes, devs, budgets, prelude_bytes=4 * GIB, epilogue_bytes=2 * GIB)
    assert len(ranges) == 2
    s0 = sum(block_bytes[ranges[0][0] : ranges[0][1]])
    s1 = sum(block_bytes[ranges[1][0] : ranges[1][1]])
    assert s0 + 4 * GIB <= 96 * GIB
    assert s1 + 2 * GIB <= 16 * GIB
    # Target ratio R_0/sum(R) = 92/106 -> ~35 blocks on GPU 0, ~5 blocks on GPU 1.
    assert 34 <= (ranges[0][1] - ranges[0][0]) <= 36
    assert 4 <= (ranges[1][1] - ranges[1][0]) <= 6

    # Tight fit (>85% of sum(R)): even when flops_weights=[0.5, 0.5] is given, capacity-bound wins!
    block_bytes_tight = [1 * GIB] * 100  # 100 GiB > 0.85 * 106 = 90.1 GiB
    ranges_tight = partition_blocks_by_bytes(
        block_bytes_tight,
        devs,
        budgets,
        prelude_bytes=4 * GIB,
        epilogue_bytes=2 * GIB,
        flops_weights=[0.5, 0.5],
    )
    t0 = sum(block_bytes_tight[ranges_tight[0][0] : ranges_tight[0][1]])
    t1 = sum(block_bytes_tight[ranges_tight[1][0] : ranges_tight[1][1]])
    assert t0 + 4 * GIB <= 96 * GIB
    assert t1 + 2 * GIB <= 16 * GIB


def test_partition_flop_balanced_1f1b_and_waterfill() -> None:
    # Ample VRAM: 20 blocks x 1 GiB = 20 GiB; budgets = [96 GiB, 32 GiB].
    # Equal FLOP weights [1.0, 1.0] -> throughput-bound should cut 10 / 10 (NOT 15 / 5 capacity ratio!).
    block_bytes = [1 * GIB] * 20
    devs = [torch.device("cuda:0"), torch.device("cuda:1")]
    ranges_eq = partition_blocks_by_bytes(
        block_bytes, devs, [96 * GIB, 32 * GIB], flops_weights=[1.0, 1.0]
    )
    assert ranges_eq == [(0, 10), (10, 20)]

    # Asymmetric speed [3.0, 1.0] -> 15 / 5 cut.
    ranges_3_1 = partition_blocks_by_bytes(
        block_bytes, devs, [96 * GIB, 32 * GIB], flops_weights=[3.0, 1.0]
    )
    assert ranges_3_1 == [(0, 15), (15, 20)]

    # Water-filling: GPU 1 has fast FLOP weight 0.5 (wants 10 GiB) but only 7 GiB free (epilogue=1 GiB -> R_1=6 GiB).
    # Total 20 GiB <= 0.85 * (96 + 6) = 86.7 GiB -> throughput-bound, caps GPU 1 at 6 GiB, spills 4 GiB to GPU 0 -> 14 / 6.
    ranges_wf = partition_blocks_by_bytes(
        block_bytes, devs, [96 * GIB, 7 * GIB], epilogue_bytes=1 * GIB, flops_weights=[0.5, 0.5]
    )
    assert ranges_wf == [(0, 14), (14, 20)]


def test_partition_edge_cases() -> None:
    d0, d1, d2 = torch.device("cpu"), torch.device("cpu"), torch.device("cpu")
    assert partition_blocks_by_bytes([100, 200, 300], [d0], [1000]) == [(0, 3)]
    assert partition_blocks_by_bytes([], [d0, d1], [1000, 1000]) == [(0, 0), (0, 0)]
    assert partition_blocks_by_bytes([100, 200], [d0, d1, d2], [1000, 1000, 1000]) == [(0, 1), (1, 2), (2, 2)]
    # Exact N == K -> 1 block per stage, zero empty stages.
    assert partition_blocks_by_bytes([100, 200, 300], [d0, d1, d2], [1000, 1000, 1000]) == [(0, 1), (1, 2), (2, 3)]
    # Zero-byte blocks -> still valid non-empty contiguous slices.
    r_zero = partition_blocks_by_bytes([0] * 6, [d0, d1, d2], [1000, 1000, 1000])
    assert r_zero == [(0, 2), (2, 4), (4, 6)]


# ---------------------------------------------------------------------------
# 2. PPShardPlan, DeviceTensorCache, & Special Wrapper Movement Helpers
# ---------------------------------------------------------------------------


def test_shard_plan_prefix_resolution_and_colocation() -> None:
    d0, d1 = torch.device("cuda:0"), torch.device("cuda:1")
    plan = PPShardPlan(
        stage_devices=[d0, d1],
        stage_ranges=[(0, 2), (2, 4)],
        module_device_map={
            "diffusion_model.img_in": d0,
            "diffusion_model.blocks.0": d0,
            "diffusion_model.blocks.1": d0,
            "diffusion_model.blocks.2": d1,
            "diffusion_model.blocks.3": d1,
            "diffusion_model.final_layer": d1,
        },
        device_bytes={d0: 1000, d1: 2000},
        family="krea2",
        prelude_modules=["diffusion_model.img_in"],
        epilogue_modules=["diffusion_model.final_layer"],
        hybrid_vbar=False,
    )
    assert plan.device_for("diffusion_model.blocks.2.attn.wq") == d1
    assert plan.device_for("blocks.2.attn.wq") == d1
    assert plan.device_for("diffusion_model.img_in.weight") == d0
    assert plan.device_for("final_layer.linear") == d1
    assert plan.device_for("unknown.module", default=d1) == d1
    assert plan.stage_index_for(0) == 0
    assert plan.stage_index_for(3) == 1
    assert plan.active_devices() == [d0, d1]


def test_vace_and_s2v_wan_colocation_and_family_detection() -> None:
    from comfy.ldm.flux.controlnet import ControlNetFlux
    from comfy.ldm.wan.model import VaceWanModel, WanModel_S2V

    vace = VaceWanModel(
        in_dim=4, dim=32, ffn_dim=64, freq_dim=16, text_dim=32, out_dim=4,
        num_heads=2, num_layers=4, vace_layers=2, vace_in_dim=4,
        patch_size=(1, 2, 2), device="cpu", dtype=torch.float32, operations=OPS,
    )
    assert detect_diffusion_family(vace) == "wan"
    assert supports_pp_diffusion(vace)
    assert supports_model(vace)

    d0, d1 = torch.device("cuda:0"), torch.device("cuda:1")
    vace_plan = build_diffusion_pp_plan(
        vace, [d0, d1], reserve_bytes=0, free_memory_fn=lambda d: 10 * GIB
    )
    assert not vace_plan.hybrid_vbar
    for base_i, vace_ii in vace.vace_layers_mapping.items():
        assert vace_plan.device_for(f"vace_blocks.{vace_ii}.self_attn.q") == vace_plan.device_for(f"blocks.{base_i}.self_attn.q")

    s2v = WanModel_S2V(
        in_dim=4, dim=32, ffn_dim=64, freq_dim=16, text_dim=32, out_dim=4,
        num_heads=2, num_layers=4, audio_dim=16, num_audio_token=2, cond_dim=4,
        audio_inject_layers=[0, 2, 3], enable_adain=True, adain_mode="attn_norm",
        patch_size=(1, 2, 2), device="cpu", dtype=torch.float32, operations=OPS,
    )
    assert detect_diffusion_family(s2v) == "wan"
    s2v_plan = build_diffusion_pp_plan(
        s2v, [d0, d1], reserve_bytes=0, free_memory_fn=lambda d: 10 * GIB
    )
    for blk_id, aid in s2v.audio_injector.injected_block_id.items():
        blk_dev = s2v_plan.device_for(f"blocks.{blk_id}")
        assert s2v_plan.device_for(f"audio_injector.injector.{aid}.q") == blk_dev
        assert s2v_plan.device_for(f"audio_injector.injector_adain_layers.{aid}.linear") == blk_dev

    # Hybrid VBAR flag activates when model_size > sum(B_k).
    tiny_budget_plan = build_diffusion_pp_plan(
        vace, [d0, d1], reserve_bytes=0, free_memory_fn=lambda d: 1024
    )
    assert tiny_budget_plan.hybrid_vbar is True

    # Reject unsupported models and ControlNetFlux (which subclasses Flux!).
    assert detect_diffusion_family(nn.Linear(4, 4)) is None
    assert not supports_pp_diffusion(nn.Linear(4, 4))
    cnet_flux = ControlNetFlux(
        in_channels=4, out_channels=4, vec_in_dim=16, context_in_dim=16, hidden_size=32,
        mlp_ratio=2.0, num_heads=2, depth=1, depth_single_blocks=1, axes_dim=[4, 6, 6],
        theta=10000, patch_size=2, qkv_bias=True, guidance_embed=False, txt_ids_dims=[],
        device="cpu", dtype=torch.float32, operations=OPS,
    )
    assert detect_diffusion_family(cnet_flux) is None
    assert not supports_pp_diffusion(cnet_flux)


def test_guide_attention_mask_and_compressed_timestep_helpers() -> None:
    from comfy.ldm.lightricks.av_model import CompressedTimestep
    from comfy.ldm.lightricks.model import GuideAttentionMask
    from comfy.ldm.modules.torus import TorusLayout

    # 1. CompressedTimestep: stays compressed (never calls .expand()) across move!
    raw = torch.randn(2, 3, 1, 24).expand(2, 3, 4, 24).reshape(2, 12, 24).contiguous()
    ct = CompressedTimestep(raw, patches_per_frame=4, per_frame=False)
    assert ct.num_frames == 3 and ct.patches_per_frame == 4 and ct.data.shape == (2, 3, 24)

    # Simulate a move to a different target device via tensor spy without touching CUDA.
    moved_same = _move_payload_to_device(ct, torch.device("cpu"))
    assert moved_same is ct

    # Test with meta target device (supported natively on CPU-only PyTorch with zero GPU init!).
    moved_meta = _move_payload_to_device(ct, torch.device("meta"))
    assert isinstance(moved_meta, CompressedTimestep)
    assert moved_meta.data.device.type == "meta"
    assert moved_meta.data.shape == (2, 3, 24)  # NOT expanded to (2, 12, 24)!
    assert moved_meta.num_frames == 3
    assert moved_meta.patches_per_frame == 4
    assert moved_meta.batch_size == 2
    assert moved_meta.feature_dim == 24

    # 2. GuideAttentionMask: moves noisy_mask and tracked_mask cleanly!
    weights = torch.tensor([[0.25, 0.5, 0.75, 1.0]], dtype=torch.float32)
    gm = GuideAttentionMask(total_tokens=10, guide_start=6, tracked_count=4, tracked_weights=weights)
    gm_meta = _move_payload_to_device(gm, torch.device("meta"))
    assert isinstance(gm_meta, GuideAttentionMask)
    assert gm_meta.guide_start == 6 and gm_meta.tracked_count == 4
    assert gm_meta.noisy_mask.device.type == "meta" and gm_meta.noisy_mask.shape == gm.noisy_mask.shape
    assert gm_meta.tracked_mask.device.type == "meta" and gm_meta.tracked_mask.shape == gm.tracked_mask.shape

    # 3. DeviceTensorCache: caches repeated lookups and mirrors TorusLayout.rope + _anima_attn!
    cache = DeviceTensorCache()
    ty = torch.randn(5, 8, 2, 2)
    tx = torch.randn(5, 8, 2, 2)
    layout = TorusLayout(16, [(0, 1)], [], (1, 2, 2), (True, True), (ty, tx), False, 0)
    topts = {"torus": [layout], "block_index": 0}
    topts_meta = cache.get_transformer_options(topts, torch.device("meta"))
    assert topts_meta is not topts
    assert topts_meta["torus"][0].rope[0].device.type == "meta"
    assert topts_meta["torus"][0].rope[1].device.type == "meta"
    # Second lookup hits cache (returns identical cached tensor objects!).
    topts_meta_2 = cache.get_transformer_options(topts, torch.device("meta"))
    assert topts_meta_2["torus"][0].rope[0] is topts_meta["torus"][0].rope[0]
    assert topts_meta_2["torus"][0].rope[1] is topts_meta["torus"][0].rope[1]


# ---------------------------------------------------------------------------
# 3. PPExecutor 1F1B Multi-Thread Execution, Concurrency, & Error Propagation
# ---------------------------------------------------------------------------


def test_pp_executor_1f1b_parity_matrix_and_submits() -> None:
    model = _SyntheticLinearChain(num_blocks=8, dim=16, seed=42)
    model.eval()

    g = torch.Generator(device="cpu").manual_seed(999)
    for k_stages in (2, 3, 4):
        devs = [torch.device("cpu")] * k_stages
        ranges = partition_blocks_by_bytes([1] * 8, devs, [1000] * k_stages)
        plan = PPShardPlan(
            stage_devices=devs,
            stage_ranges=ranges,
            module_device_map={f"blocks.{i}": devs[0] for i in range(8)},
            device_bytes={torch.device("cpu"): 8},
            family="synthetic",
        )
        adapter = _SyntheticChainAdapter(model, plan)
        executor = PPExecutor(plan, adapter, queue_maxsize=2)
        executor.start_pool()
        # Idempotent start_pool
        pool_ref = executor.thread_pool
        executor.start_pool()
        assert executor.thread_pool is pool_ref

        try:
            for m_count in (1, 2, 4, 8):
                xs = [torch.randn(2, 16, generator=g) for _ in range(m_count)]
                ts = [torch.tensor([0.1 * (i + 1), 0.2 * (i + 1)]) for i in range(m_count)]

                with torch.no_grad():
                    expected = [model(x, t) for x, t in zip(xs, ts)]

                # Count pool submits per run_microbatches -> must be exactly K!
                submit_count = [0]
                orig_submit = executor._submit_stage

                def _counting_submit(stage_idx, fn, *args, **kwargs):
                    submit_count[0] += 1
                    return orig_submit(stage_idx, fn, *args, **kwargs)

                executor._submit_stage = _counting_submit
                try:
                    mbs = [{"x": x, "timestep": t} for x, t in zip(xs, ts)]
                    with torch.no_grad():
                        got = executor.run_microbatches(mbs)
                finally:
                    executor._submit_stage = orig_submit

                assert submit_count[0] == k_stages, f"Expected {k_stages} submits, got {submit_count[0]}"
                assert len(got) == m_count
                for idx in range(m_count):
                    torch.testing.assert_close(got[idx], expected[idx], atol=0.0, rtol=0.0)

            # Verify compiled stage registration & clearing.
            called_compiled = [0]
            orig_stage0 = executor.stages[0]

            def _fake_compiled(state):
                called_compiled[0] += 1
                return orig_stage0(state)

            executor.set_compiled_stage(0, _fake_compiled)
            with torch.no_grad():
                out_c = executor.run_single(xs[0], ts[0])
            assert called_compiled[0] == 1
            torch.testing.assert_close(out_c, expected[0], atol=0.0, rtol=0.0)
            executor.clear_compiled_stages()
            assert len(executor.compiled_stages) == 0

            # Verify BaseModel apply_fn path (pre calculate_input -> 1F1B -> post calculate_denoised).
            bm = _DummyBaseModel(model)
            with torch.no_grad():
                exp_bm = [bm.apply_model(x, t) for x, t in zip(xs[:3], ts[:3])]
                got_bm = executor.run_microbatches(
                    [{"input": x, "x": x, "timestep": t, "c": {}} for x, t in zip(xs[:3], ts[:3])],
                    apply_fn=bm.apply_model,
                )
            for idx in range(3):
                torch.testing.assert_close(got_bm[idx], exp_bm[idx], atol=1e-6, rtol=1e-6)
        finally:
            executor.stop_pool()
            # Idempotent stop_pool
            executor.stop_pool()
            assert executor.thread_pool is None


def test_pp_executor_error_propagation_no_deadlock() -> None:
    """Error in stage 0, middle stage, or last stage with M=8 and queue_maxsize=2 must never deadlock."""
    model = _SyntheticLinearChain(num_blocks=6, dim=8, seed=11)
    devs = [torch.device("cpu")] * 3
    plan = PPShardPlan(
        stage_devices=devs,
        stage_ranges=[(0, 2), (2, 4), (4, 6)],
        module_device_map={},
        device_bytes={torch.device("cpu"): 6},
        family="synthetic",
    )

    class _CustomBoomError(RuntimeError):
        pass

    for fail_stage in (0, 1, 2):
        for fail_on_mb in (0, 3):
            adapter = _SyntheticChainAdapter(model, plan)
            executor = PPExecutor(plan, adapter, queue_maxsize=2)
            executor.start_pool()
            seen = [0]
            orig_stage = executor.stages[fail_stage]

            def _failing_stage(state, _orig=orig_stage, _target=fail_on_mb, _fs=fail_stage):
                cur = seen[0]
                seen[0] += 1
                if cur == _target:
                    raise _CustomBoomError(f"boom stage={_fs} mb={cur}")
                return _orig(state)

            executor.set_compiled_stage(fail_stage, _failing_stage)
            mbs = [{"x": torch.randn(1, 8), "timestep": torch.tensor([0.5])} for _ in range(8)]
            t0 = time.monotonic()
            raised = None
            try:
                executor.run_microbatches(mbs)
            except _CustomBoomError as exc:
                raised = exc
            finally:
                executor.stop_pool()
            elapsed = time.monotonic() - t0
            assert raised is not None, f"Expected _CustomBoomError for fail_stage={fail_stage} mb={fail_on_mb}"
            assert f"boom stage={fail_stage} mb={fail_on_mb}" in str(raised)
            assert elapsed < 3.0, f"Possible queue deadlock: error took {elapsed:.2f}s"


# ---------------------------------------------------------------------------
# 4. Real Miniature Diffusion Model Stage Adapter Parity Tests (CPU)
# ---------------------------------------------------------------------------


def test_moss_image_adapter_and_sharded_ref_kv_parity() -> None:
    from comfy.ldm.moss_image.model import MOSSImage
    from comfy.model_base import convert_tensor

    model = MOSSImage(
        dim=64, ffn_dim=128, num_heads=2, num_layers=4, text_dim=32, latent_channels=8,
        fused_qkv=False, dtype=torch.float32, device="cpu", operations=OPS,
    )
    _init_deterministic_weights(model, seed=101)
    model.eval()
    assert detect_diffusion_family(model) == "moss"

    g = torch.Generator(device="cpu").manual_seed(202)
    x = torch.randn(1, 8, 2, 2, generator=g)
    t = torch.tensor([0.5])
    ctx = torch.randn(1, 5, 32, generator=g)
    ref_lat = torch.randn(1, 8, 2, 2, generator=g)

    with torch.no_grad():
        mono_ref_kv = model.preprocess_refs([ref_lat])
        expected_plain = model(x, t, ctx)
        expected_with_ref_kv = model(x, t, ctx, ref_kv=mono_ref_kv)
        expected_with_ref_lat = model(x, t, ctx, ref_latents=[ref_lat])

    for k_stages in (2, 3):
        devs = [torch.device("cpu")] * k_stages
        plan = build_diffusion_pp_plan(model, devs, reserve_bytes=0, free_memory_fn=lambda d: 1 * GIB)
        adapter = build_stage_adapter(model, plan)
        executor = PPExecutor(plan, adapter)
        executor.start_pool()
        try:
            with torch.no_grad():
                sharded_kv = adapter.preprocess_refs_sharded([ref_lat])
                assert isinstance(sharded_kv, ShardedRefKV)
                # Critical invariant: NO .dtype attribute so BaseModel._apply_model convert_tensor skips it!
                assert not hasattr(sharded_kv, "dtype")
                assert convert_tensor(sharded_kv, torch.float16, torch.device("meta")) is sharded_kv
                assert sharded_kv.num_layers == 4
                assert sharded_kv.num_ref_tokens == 4
                torch.testing.assert_close(sharded_kv.to_single_tensor(), mono_ref_kv, atol=1e-5, rtol=1e-5)

                got_plain = executor.run_single(x, t, context=ctx)
                got_ref_kv = executor.run_single(x, t, context=ctx, ref_kv=sharded_kv)
                got_ref_lat = executor.run_single(x, t, context=ctx, ref_latents=[ref_lat])

                torch.testing.assert_close(got_plain, expected_plain, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(got_ref_kv, expected_with_ref_kv, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(got_ref_lat, expected_with_ref_lat, atol=1e-5, rtol=1e-5)

                # Multi-microbatch (M=4) parity with ShardedRefKV
                mbs = [{"x": x + 0.1 * i, "timestep": t + 0.05 * i, "kwargs": {"context": ctx, "ref_kv": sharded_kv}} for i in range(4)]
                exp_m = [model(mb["x"], mb["timestep"], ctx, ref_kv=mono_ref_kv) for mb in mbs]
                got_m = executor.run_microbatches(mbs)
                for idx in range(4):
                    torch.testing.assert_close(got_m[idx], exp_m[idx], atol=1e-5, rtol=1e-5)
        finally:
            executor.stop_pool()


def test_flux_adapter_double_single_vec_orig_and_controlnet_parity() -> None:
    from comfy.ldm.flux.model import Flux

    g = torch.Generator(device="cpu").manual_seed(303)
    x = torch.randn(1, 4, 4, 4, generator=g)
    t = torch.tensor([0.6])
    ctx = torch.randn(1, 6, 32, generator=g)
    y = torch.randn(1, 16, generator=g)

    for global_mod in (False, True):
        model = Flux(
            in_channels=4, out_channels=4, vec_in_dim=16, context_in_dim=32, hidden_size=32,
            mlp_ratio=2.0, num_heads=2, depth=3, depth_single_blocks=4, axes_dim=[4, 6, 6],
            theta=10000, patch_size=2, qkv_bias=True, guidance_embed=False, txt_ids_dims=[],
            global_modulation=global_mod, dtype=torch.float32, device="cpu", operations=OPS,
        )
        _init_deterministic_weights(model, seed=310 + int(global_mod))
        model.eval()
        assert detect_diffusion_family(model) == "flux"

        # ControlNet input (double blocks) + output (single blocks)
        ctrl = {
            "input": [torch.randn(1, 4, 32, generator=g) * 0.05, None, torch.randn(1, 4, 32, generator=g) * 0.05],
            "output": [None, torch.randn(1, 4, 32, generator=g) * 0.05, None, torch.randn(1, 4, 32, generator=g) * 0.05],
        }

        with torch.no_grad():
            expected = model(x, t, ctx, y=y, control=ctrl)

        # Test K=2 (cut inside double/single) and K=3 (cut across both streams)
        for k_stages in (2, 3):
            devs = [torch.device("cpu")] * k_stages
            plan = build_diffusion_pp_plan(model, devs, reserve_bytes=0, free_memory_fn=lambda d: 1 * GIB)
            if global_mod:
                # Verify single_stream_modulation co-located on stage owning single_blocks.0!
                assert plan.device_for("single_stream_modulation") == plan.device_for("single_blocks.0")
            adapter = build_stage_adapter(model, plan)
            executor = PPExecutor(plan, adapter)
            executor.start_pool()
            try:
                with torch.no_grad():
                    got = executor.run_single(x, t, context=ctx, y=y, control=ctrl)
                    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
            finally:
                executor.stop_pool()


def test_flux3_adapter_parity() -> None:
    from comfy.ldm.flux3.model import Flux3

    model = Flux3(
        hidden_size=128, num_heads=1, depth=2, depth_single_blocks=4, fused_qkv=False,
        flow_map=False, dtype=torch.float32, device="cpu", operations=OPS,
    )
    # Shrink txt_in input dim so test runs in milliseconds on CPU
    model.txt_in = OPS.Linear(32, 128, bias=False, dtype=torch.float32, device="cpu")
    _init_deterministic_weights(model, seed=404)
    model.eval()
    assert detect_diffusion_family(model) == "flux3"

    g = torch.Generator(device="cpu").manual_seed(405)
    x = torch.randn(1, 128, 2, 2, generator=g)
    t = torch.tensor([0.4])
    ctx = torch.randn(1, 4, 32, generator=g)

    with torch.no_grad():
        expected = model(x, t, context=ctx)

    devs = [torch.device("cpu")] * 2
    plan = build_diffusion_pp_plan(model, devs, reserve_bytes=0, free_memory_fn=lambda d: 1 * GIB)
    executor = PPExecutor(plan, build_stage_adapter(model, plan))
    executor.start_pool()
    try:
        with torch.no_grad():
            got = executor.run_single(x, t, context=ctx)
            torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
    finally:
        executor.stop_pool()


def test_krea2_single_stream_dit_adapter_parity() -> None:
    from comfy.ldm.krea2.model import SingleStreamDiT

    model = SingleStreamDiT(
        features=64, tdim=32, txtdim=16, heads=2, kvheads=1, multiplier=2,
        layers=4, patch=2, channels=4, bias=False, theta=1000, txtlayers=2,
        txtheads=2, txtkvheads=2, device="cpu", dtype=torch.float32, operations=OPS,
    )
    _init_deterministic_weights(model, seed=505)
    model.eval()
    assert detect_diffusion_family(model) == "krea2"

    g = torch.Generator(device="cpu").manual_seed(506)
    x = torch.randn(1, 4, 4, 4, generator=g)
    t = torch.tensor([0.3])
    ctx = torch.randn(1, 5, 32, generator=g)  # txtlayers * txtdim = 2 * 16 = 32

    with torch.no_grad():
        expected = model(x, t, ctx)

    for k_stages in (2, 3):
        devs = [torch.device("cpu")] * k_stages
        plan = build_diffusion_pp_plan(model, devs, reserve_bytes=0, free_memory_fn=lambda d: 1 * GIB)
        executor = PPExecutor(plan, build_stage_adapter(model, plan))
        executor.start_pool()
        try:
            with torch.no_grad():
                got = executor.run_single(x, t, context=ctx)
                torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
        finally:
            executor.stop_pool()


def test_qwen_image_and_qwen_image21_adapter_parity() -> None:
    from comfy.ldm.qwen_image.model import QwenImageTransformer2DModel
    from comfy.ldm.qwen_image21.model import QwenImage21Transformer2DModel

    # 1. QwenImageTransformer2DModel (+ ControlNet input residuals)
    qwen = QwenImageTransformer2DModel(
        patch_size=2, in_channels=16, out_channels=4, num_layers=4,
        attention_head_dim=16, num_attention_heads=2, joint_attention_dim=32,
        pooled_projection_dim=16, axes_dims_rope=(4, 6, 6),
        dtype=torch.float32, device="cpu", operations=OPS,
    )
    _init_deterministic_weights(qwen, seed=606)
    qwen.eval()
    assert detect_diffusion_family(qwen) == "qwen_image"

    g = torch.Generator(device="cpu").manual_seed(607)
    x = torch.randn(1, 4, 1, 4, 4, generator=g)
    t = torch.tensor([0.5])
    ctx = torch.randn(1, 5, 32, generator=g)
    ctrl = {"input": [torch.randn(1, 4, 32, generator=g) * 0.05, None, torch.randn(1, 4, 32, generator=g) * 0.05]}

    with torch.no_grad():
        expected = qwen(x, t, ctx, control=ctrl)

    for k_stages in (2, 3):
        devs = [torch.device("cpu")] * k_stages
        plan = build_diffusion_pp_plan(qwen, devs, reserve_bytes=0, free_memory_fn=lambda d: 1 * GIB)
        executor = PPExecutor(plan, build_stage_adapter(qwen, plan))
        executor.start_pool()
        try:
            with torch.no_grad():
                got = executor.run_single(x, t, context=ctx, control=ctrl)
                torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
        finally:
            executor.stop_pool()

    # 2. QwenImage21Transformer2DModel
    qwen21 = QwenImage21Transformer2DModel(
        in_channels=4, out_channels=4, num_layers=4, attention_head_dim=16,
        num_attention_heads=2, context_in_dim=32, mlp_ratio=2,
        axes_dims_rope=(4, 6, 6), fused_mlp=False,
        dtype=torch.float32, device="cpu", operations=OPS,
    )
    _init_deterministic_weights(qwen21, seed=616)
    qwen21.eval()
    assert detect_diffusion_family(qwen21) == "qwen_image21"

    x21 = torch.randn(1, 4, 2, 2, generator=g)
    ctx21 = torch.randn(1, 5, 32, generator=g)
    with torch.no_grad():
        exp21 = qwen21(x21, t, ctx21)

    devs2 = [torch.device("cpu")] * 2
    plan21 = build_diffusion_pp_plan(qwen21, devs2, reserve_bytes=0, free_memory_fn=lambda d: 1 * GIB)
    exec21 = PPExecutor(plan21, build_stage_adapter(qwen21, plan21))
    exec21.start_pool()
    try:
        with torch.no_grad():
            got21 = exec21.run_single(x21, t, context=ctx21)
            torch.testing.assert_close(got21, exp21, atol=1e-5, rtol=1e-5)
    finally:
        exec21.stop_pool()


def test_anima_adapter_parity_and_multidiffusion_patch_wrap() -> None:
    from comfy.ldm.cosmos.predict2 import MiniTrainDIT

    model = MiniTrainDIT(
        max_img_h=16, max_img_w=16, max_frames=4, in_channels=4, out_channels=4,
        patch_spatial=2, patch_temporal=1, concat_padding_mask=True,
        model_channels=32, num_blocks=4, num_heads=2, mlp_ratio=2.0,
        crossattn_emb_channels=32, pos_emb_cls="rope3d", use_adaln_lora=True,
        adaln_lora_dim=16, device="cpu", dtype=torch.float32, operations=OPS,
    )
    _init_deterministic_weights(model, seed=707)
    model.eval()
    assert detect_diffusion_family(model) == "anima"

    g = torch.Generator(device="cpu").manual_seed(708)
    x = torch.randn(1, 4, 1, 4, 4, generator=g)
    t = torch.tensor([0.5])
    ctx = torch.randn(1, 4, 32, generator=g)

    with torch.no_grad():
        expected = model(x, t, ctx)

    devs = [torch.device("cpu")] * 2
    plan = build_diffusion_pp_plan(model, devs, reserve_bytes=0, free_memory_fn=lambda d: 1 * GIB)
    executor = PPExecutor(plan, build_stage_adapter(model, plan))
    executor.start_pool()
    try:
        with torch.no_grad():
            got = executor.run_single(x, t, context=ctx)
            torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
    finally:
        executor.stop_pool()

    # Verify DeviceTensorCache wraps MultiDiffusion _anima_attn closure to move `pe` to target device.
    cache = DeviceTensorCache()
    positions_cpu = torch.randn(1, 1, 4, 8, 2, 2)

    def _anima_attn(q, k, v, **kwargs):
        return {"pe": positions_cpu}

    topts = {"patches": {"attn1_patch": [_anima_attn]}}
    wrapped_topts = cache.get_transformer_options(topts, torch.device("meta"))
    q_meta = torch.empty((1, 4, 32), device="meta")
    patched = wrapped_topts["patches"]["attn1_patch"][0](q_meta, q_meta, q_meta)
    assert patched["pe"].device.type == "meta"


def test_wan_and_ltxv_adapter_parity() -> None:
    from comfy.ldm.lightricks.model import LTXVModel
    from comfy.ldm.wan.model import WanModel

    # 1. WanModel
    wan = WanModel(
        model_type="t2v", patch_size=(1, 2, 2), in_dim=4, dim=32, ffn_dim=64,
        freq_dim=16, text_dim=32, out_dim=4, num_heads=2, num_layers=4,
        device="cpu", dtype=torch.float32, operations=OPS,
    )
    _init_deterministic_weights(wan, seed=808)
    wan.eval()
    assert detect_diffusion_family(wan) == "wan"

    g = torch.Generator(device="cpu").manual_seed(809)
    xw = torch.randn(1, 4, 1, 4, 4, generator=g)
    tw = torch.tensor([0.5])
    cw = torch.randn(1, 4, 32, generator=g)

    with torch.no_grad():
        exp_w = wan(xw, tw, cw)

    devs = [torch.device("cpu")] * 2
    plan_w = build_diffusion_pp_plan(wan, devs, reserve_bytes=0, free_memory_fn=lambda d: 1 * GIB)
    exec_w = PPExecutor(plan_w, build_stage_adapter(wan, plan_w))
    exec_w.start_pool()
    try:
        with torch.no_grad():
            got_w = exec_w.run_single(xw, tw, context=cw)
            torch.testing.assert_close(got_w, exp_w, atol=1e-5, rtol=1e-5)
    finally:
        exec_w.stop_pool()

    # 2. LTXVModel
    ltxv = LTXVModel(
        in_channels=4, cross_attention_dim=24, attention_head_dim=12,
        num_attention_heads=2, caption_channels=16, num_layers=4,
        dtype=torch.float32, device="cpu", operations=OPS,
    )
    _init_deterministic_weights(ltxv, seed=818)
    ltxv.eval()
    assert detect_diffusion_family(ltxv) == "ltxv"

    xl = torch.randn(1, 4, 1, 2, 2, generator=g)
    tl = torch.tensor([0.5])
    cl = torch.randn(1, 4, 16, generator=g)

    with torch.no_grad():
        exp_l = ltxv(xl, tl, cl, attention_mask=None)

    plan_l = build_diffusion_pp_plan(ltxv, devs, reserve_bytes=0, free_memory_fn=lambda d: 1 * GIB)
    exec_l = PPExecutor(plan_l, build_stage_adapter(ltxv, plan_l))
    exec_l.start_pool()
    try:
        with torch.no_grad():
            got_l = exec_l.run_single(xl, tl, context=cl, attention_mask=None)
            torch.testing.assert_close(got_l, exp_l, atol=1e-5, rtol=1e-5)
    finally:
        exec_l.stop_pool()

    # 3. LTXAVModel (dual video + audio streams + CompressedTimestep + 4 RoPE tuples)
    from comfy.ldm.lightricks.av_model import LTXAVModel

    ltxav = LTXAVModel(
        in_channels=4,
        audio_in_channels=128,
        cross_attention_dim=24,
        audio_cross_attention_dim=16,
        attention_head_dim=12,
        audio_attention_head_dim=8,
        num_attention_heads=2,
        audio_num_attention_heads=2,
        caption_channels=16,
        num_layers=4,
        connector_attention_head_dim=8,
        connector_num_attention_heads=2,
        connector_num_layers=1,
        audio_connector_attention_head_dim=8,
        audio_connector_num_attention_heads=2,
        dtype=torch.float32,
        device="cpu",
        operations=OPS,
    )
    _init_deterministic_weights(ltxav, seed=828)
    ltxav.eval()
    assert detect_diffusion_family(ltxav) == "ltxav"

    vx = torch.randn(1, 4, 2, 2, 2, generator=g)
    ax = torch.randn(1, 8, 3, 16, generator=g)
    t_av = (torch.tensor([0.5]), torch.tensor([0.5]))
    c_av = torch.randn(1, 4, 32, generator=g)  # caption_channels * 2 = 32

    with torch.no_grad():
        exp_av = ltxav([vx, ax], t_av, c_av, attention_mask=None)

    plan_av = build_diffusion_pp_plan(ltxav, devs, reserve_bytes=0, free_memory_fn=lambda d: 1 * GIB)
    exec_av = PPExecutor(plan_av, build_stage_adapter(ltxav, plan_av))
    exec_av.start_pool()
    try:
        with torch.no_grad():
            got_av = exec_av.run_single([vx, ax], t_av, context=c_av, attention_mask=None)
            assert isinstance(got_av, list) and len(got_av) == 2
            torch.testing.assert_close(got_av[0], exp_av[0], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(got_av[1], exp_av[1], atol=1e-5, rtol=1e-5)
    finally:
        exec_av.stop_pool()


def test_unet_adapter_skips_concurrent_transformer_options_and_controlnet_parity() -> None:
    from comfy.ldm.modules.diffusionmodules.openaimodel import UNetModel

    unet = UNetModel(
        image_size=16,
        in_channels=4,
        model_channels=32,
        out_channels=4,
        num_res_blocks=[1, 1],
        dropout=0.0,
        channel_mult=(1, 2),
        conv_resample=True,
        dims=2,
        num_classes=None,
        num_heads=2,
        num_head_channels=16,
        use_spatial_transformer=True,
        transformer_depth=[0, 1],
        transformer_depth_output=[0, 0, 1, 1],
        transformer_depth_middle=1,
        context_dim=32,
        dtype=torch.float32,
        device="cpu",
        operations=OPS,
    )
    _init_deterministic_weights(unet, seed=909)
    unet.eval()
    assert detect_diffusion_family(unet) == "unet"

    g = torch.Generator(device="cpu").manual_seed(910)
    xs = [torch.randn(1, 4, 8, 8, generator=g) for _ in range(4)]
    ts = [torch.tensor([float(100 * (i + 1))]) for i in range(4)]
    ctxs = [torch.randn(1, 4, 32, generator=g) for _ in range(4)]

    # Build a valid ControlNet dict matching UNetModel LIFO pop order.
    # input_blocks has 4 blocks (ch: 32@8x8, 32@8x8, 32@4x4, 64@4x4); middle has 64@4x4; output has 4 skips.
    with torch.no_grad():
        # Probe exact skip shapes from a dry run via input_block_patch.
        in_shapes = []
        mid_shapes = []

        def _rec_in(h, topts):
            in_shapes.append(tuple(h.shape))
            return h

        def _rec_mid(args):
            mid_shapes.append(tuple(args["h"].shape))
            return args

        _ = unet(
            xs[0],
            ts[0],
            context=ctxs[0],
            transformer_options={"patches": {"input_block_patch": [_rec_in], "middle_block_after_patch": [_rec_mid]}},
        )

    # UNet pops from the END of control["input"] and control["output"]!
    ctrl_template = {
        "input": [torch.randn(sh, generator=g) * 0.03 for sh in reversed(in_shapes)],
        "middle": [torch.randn(mid_shapes[0], generator=g) * 0.03],
        "output": [torch.randn(sh, generator=g) * 0.03 for sh in in_shapes],  # output[0] pops skip[-1] == in_shapes[-1]
    }

    def _clone_ctrl(c):
        return {k: list(v) for k, v in c.items()}

    with torch.no_grad():
        expected_plain = [unet(x, t, context=c, transformer_options={}) for x, t, c in zip(xs, ts, ctxs)]
        expected_ctrl = unet(xs[0], ts[0], context=ctxs[0], control=_clone_ctrl(ctrl_template), transformer_options={})

    for k_stages in (2, 3):
        devs = [torch.device("cpu")] * k_stages
        plan = build_diffusion_pp_plan(unet, devs, reserve_bytes=0, free_memory_fn=lambda d: 1 * GIB)
        assert plan.unet_num_input_blocks == len(unet.input_blocks)
        assert plan.unet_has_middle_block is True
        assert plan.unet_num_output_blocks == len(unet.output_blocks)

        executor = PPExecutor(plan, build_stage_adapter(unet, plan))
        executor.start_pool()
        try:
            # Verify concurrent M=4 microbatches do NOT race on shared transformer_options!
            per_mb_traces: dict[int, list[tuple[str, int, int]]] = {i: [] for i in range(4)}
            trace_lock = threading.Lock()

            def _make_trace_patch(mb_id: int):
                def _patch(q, k, v, extra_options):
                    with trace_lock:
                        per_mb_traces[mb_id].append(
                            (extra_options["block"][0], extra_options["block"][1], extra_options["transformer_index"])
                        )
                    return q, k, v
                return _patch

            # Run M=4 microbatches concurrently sharing the SAME base template dict keys
            mbs = [
                {
                    "x": xs[i],
                    "timestep": ts[i],
                    "kwargs": {
                        "context": ctxs[i],
                        "transformer_options": {"patches": {"attn1_patch": [_make_trace_patch(i)]}},
                    },
                }
                for i in range(4)
            ]
            with torch.no_grad():
                got_m = executor.run_microbatches(mbs)

            for i in range(4):
                torch.testing.assert_close(got_m[i], expected_plain[i], atol=1e-5, rtol=1e-5)
                # Every microbatch must observe strictly monotonic transformer_index starting from 0!
                t_indices = [entry[2] for entry in per_mb_traces[i]]
                assert t_indices == list(range(len(t_indices))) and len(t_indices) > 0, (
                    f"Microbatch {i} transformer_index raced: {t_indices}"
                )

            # ControlNet parity through UNet PP
            with torch.no_grad():
                got_ctrl = executor.run_single(xs[0], ts[0], context=ctxs[0], control=_clone_ctrl(ctrl_template))
            torch.testing.assert_close(got_ctrl, expected_ctrl, atol=1e-5, rtol=1e-5)
        finally:
            executor.stop_pool()


# ---------------------------------------------------------------------------
# 5. scatter_control_residuals & apply_pipeline_parallel / unshard restoration
# ---------------------------------------------------------------------------


def test_scatter_control_residuals_dit_and_unet() -> None:
    d0, d1 = torch.device("cpu"), torch.device("meta")

    # 1. DiT (Flux): forward indexing (input -> double_blocks 0..1, output -> single_blocks 0..1)
    flux_plan = PPShardPlan(
        stage_devices=[d0, d1],
        stage_ranges=[(0, 2), (2, 4)],
        module_device_map={},
        device_bytes={d0: 10, d1: 10},
        family="flux",
        control_input_block_offset=0,
        control_output_block_offset=2,
    )
    ctrl_dit = {
        "input": [torch.randn(1, 2, 4), None],
        "output": [torch.randn(1, 2, 4), torch.randn(1, 2, 4)],
    }
    scattered = scatter_control_residuals(ctrl_dit, flux_plan)
    assert scattered is not ctrl_dit
    assert scattered["input"][0].device.type == "cpu"
    assert scattered["input"][1] is None
    assert scattered["output"][0].device.type == "meta"
    assert scattered["output"][1].device.type == "meta"
    # Original tensors/lists untouched
    assert ctrl_dit["output"][0].device.type == "cpu"

    # 2. UNet: LIFO indexing! 2 input blocks (0 on d0, 1 on d1), 1 middle (2 on d1), 2 output blocks (3,4 on d1).
    # control["input"][0] is popped LAST -> input_blocks[1] (d1)!
    # control["input"][1] is popped FIRST -> input_blocks[0] (d0)!
    unet_plan = PPShardPlan(
        stage_devices=[d0, d1],
        stage_ranges=[(0, 1), (1, 5)],
        module_device_map={},
        device_bytes={d0: 10, d1: 40},
        family="unet",
        control_input_block_offset=0,
        control_middle_block_index=2,
        control_output_block_offset=3,
        unet_num_input_blocks=2,
        unet_has_middle_block=True,
        unet_num_output_blocks=2,
    )
    ctrl_unet = {
        "input": [torch.randn(1, 2, 2, 2), torch.randn(1, 2, 2, 2)],
        "middle": [torch.randn(1, 2, 2, 2)],
        "output": [torch.randn(1, 2, 2, 2), None],
    }
    sc_u = scatter_control_residuals(ctrl_unet, unet_plan)
    assert sc_u["input"][0].device.type == "meta"  # input_blocks[1] -> stage 1
    assert sc_u["input"][1].device.type == "cpu"   # input_blocks[0] -> stage 0
    assert sc_u["middle"][0].device.type == "meta" # middle_block -> stage 1
    assert sc_u["output"][0].device.type == "meta" # output_blocks[1] -> stage 1
    assert sc_u["output"][1] is None
    assert scatter_control_residuals(None, unet_plan) is None


def test_apply_pipeline_parallel_and_unshard_restoration() -> None:
    from comfy.ldm.moss_image.model import MOSSImage

    dm = MOSSImage(
        dim=64, ffn_dim=128, num_heads=2, num_layers=4, text_dim=32, latent_channels=8,
        fused_qkv=False, dtype=torch.float32, device="cpu", operations=OPS,
    )
    _init_deterministic_weights(dm, seed=1010)
    dm.eval()
    base_model = _DummyBaseModel(dm)
    patcher = ModelPatcher(base_model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))

    g = torch.Generator(device="cpu").manual_seed(1011)
    x = torch.randn(1, 8, 2, 2, generator=g)
    t = torch.tensor([0.5])
    ctx = torch.randn(1, 5, 32, generator=g)
    ref_lat = torch.randn(1, 8, 2, 2, generator=g)

    with torch.no_grad():
        baseline = dm(x, t, ctx)
        baseline_ref_kv = dm.preprocess_refs([ref_lat])
        assert torch.is_tensor(baseline_ref_kv)

    # Apply PP across 2 CPU stages
    sharded_patcher = apply_pipeline_parallel(
        patcher,
        [torch.device("cpu"), torch.device("cpu")],
        reserve_bytes=0,
        microbatch_mode="auto",
        free_memory_fn=lambda d: 1 * GIB,
    )
    assert sharded_patcher is not None and sharded_patcher is not patcher
    assert isinstance(sharded_patcher.shard_plan, PPShardPlan)
    assert sharded_patcher.model_options["pipeline_parallel_plan"] is sharded_patcher.shard_plan
    assert isinstance(sharded_patcher.model_options["pipeline_parallel_executor"], PPExecutor)
    assert sharded_patcher.model_options["pipeline_parallel_microbatch"] == "auto"

    # Trigger ON_PRE_RUN callbacks -> starts pool
    for cb in sharded_patcher.get_all_callbacks(CallbacksMP.ON_PRE_RUN):
        cb(sharded_patcher)
    executor = sharded_patcher.model_options["pipeline_parallel_executor"]
    assert executor.thread_pool is not None

    # Direct M=1 call through wrapped diffusion_model._forward and MOSS preprocess_refs!
    with torch.no_grad():
        wrapped_out = dm(x, t, ctx)
        wrapped_ref_kv = dm.preprocess_refs([ref_lat])
        assert isinstance(wrapped_ref_kv, ShardedRefKV)
        torch.testing.assert_close(wrapped_out, baseline, atol=1e-5, rtol=1e-5)

    # Trigger ON_CLEANUP callbacks -> stops pool
    for cb in sharded_patcher.get_all_callbacks(CallbacksMP.ON_CLEANUP):
        cb(sharded_patcher)
    assert executor.thread_pool is None

    # Unshard -> restores original _forward, preprocess_refs, clears shard_plan & model_options!
    unshard_diffusion_model(sharded_patcher)
    assert sharded_patcher.shard_plan is None
    assert "pipeline_parallel_executor" not in sharded_patcher.model_options
    assert "pipeline_parallel_plan" not in sharded_patcher.model_options
    assert "pipeline_parallel_microbatch" not in sharded_patcher.model_options
    assert not hasattr(dm, "_pp_restore_state")
    assert "_forward" not in dm.__dict__
    assert "preprocess_refs" not in dm.__dict__

    with torch.no_grad():
        restored_out = dm(x, t, ctx)
        restored_ref_kv = dm.preprocess_refs([ref_lat])
        assert torch.is_tensor(restored_ref_kv)
        torch.testing.assert_close(restored_out, baseline, atol=0.0, rtol=0.0)
        torch.testing.assert_close(restored_ref_kv, baseline_ref_kv, atol=0.0, rtol=0.0)

    # Idempotent second call
    unshard_diffusion_model(sharded_patcher)

    # Verify zero CUDA initialization across the entire test suite!
    assert not torch.cuda.is_initialized()


def test_anima_pp_m4_and_async_p2p_record_stream_handshake() -> None:
    """Verify Anima M=4 concurrent microbatch parity and two-sided record_stream on dynamic & static P2P transfers."""
    from comfy.ldm.anima.model import Anima, LLMAdapter
    from modules_forge.pipeline_parallel import (
        DeviceTensorCache,
        DiffusionStageAdapter,
        _record_payload_stream,
    )

    # 1. Anima M=4 concurrent microbatches (cond_0, cond_1, uncond_0, uncond_1 with distinct t5xxl_ids)
    dm = Anima(
        max_img_h=16, max_img_w=16, max_frames=4, patch_spatial=2, patch_temporal=1,
        concat_padding_mask=True, in_channels=4, out_channels=4, model_channels=64,
        num_blocks=4, num_heads=4, mlp_ratio=2.0, crossattn_emb_channels=32,
        pos_emb_cls="rope3d", use_adaln_lora=True, adaln_lora_dim=16,
        dtype=torch.float32, device="cpu", operations=OPS,
    ).eval()
    dm.llm_adapter = LLMAdapter(
        source_dim=32, target_dim=32, model_dim=32, num_layers=1, num_heads=4,
        dtype=torch.float32, device="cpu", operations=OPS,
    ).eval()
    _init_deterministic_weights(dm, seed=941)

    g = torch.Generator(device="cpu").manual_seed(942)
    mbs = []
    expected = []
    with torch.no_grad():
        for i in range(4):
            x_i = torch.randn(1, 4, 1, 8, 8, generator=g)
            t_i = torch.tensor([0.2 + 0.15 * i])
            ctx_i = torch.randn(1, 6, 32, generator=g)
            ids_i = torch.randint(0, 32, (1, 6), generator=g)
            expected.append(dm(x_i, t_i, ctx_i, t5xxl_ids=ids_i))
            mbs.append({"x": x_i, "timestep": t_i, "kwargs": {"context": ctx_i, "t5xxl_ids": ids_i}})

    devs = [torch.device("cpu"), torch.device("cpu")]
    plan = build_diffusion_pp_plan(dm, devs, reserve_bytes=0, free_memory_fn=lambda _d: 1 * GIB)
    adapter = build_stage_adapter(dm, plan)
    assert "crossattn_emb" in adapter.dynamic_state_keys
    assert "rope_emb_L_1_1_D" in adapter.dynamic_state_keys
    executor = PPExecutor(plan, adapter)
    executor.start_pool()
    try:
        with torch.no_grad():
            got = executor.run_microbatches(mbs)
        assert len(got) == 4
        for exp_t, got_t in zip(expected, got):
            torch.testing.assert_close(got_t, exp_t, atol=1e-5, rtol=1e-5)
    finally:
        executor.stop_pool()

    # 2. Verify record_stream is called for BOTH dynamic_state_keys and static_state_keys (DeviceTensorCache) + receiver
    recorded_events: list[tuple[str, object]] = []

    class _StreamTrackedTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data, tag: str):
            t = torch.Tensor._make_subclass(cls, data.detach().clone(), require_grad=False)
            t._tag = tag
            return t

        @property
        def is_cuda(self) -> bool:
            return True

        def to(self, *args, **kwargs):
            return _StreamTrackedTensor(torch.Tensor.clone(self), f"{self._tag}_moved")

        def record_stream(self, stream) -> None:
            recorded_events.append((self._tag, stream))

    class _DummyAdapter(DiffusionStageAdapter):
        family = "dummy"
        dynamic_state_keys = ("dyn",)
        static_state_keys = ("stat",)

    dummy_adapter = _DummyAdapter(nn.Identity(), plan)
    src_stream = types.SimpleNamespace(name="p2p_src", device=torch.device("cpu"))
    dst_stream = types.SimpleNamespace(name="stage_dst", device=torch.device("cpu"))
    t_dyn = _StreamTrackedTensor(torch.randn(2, 2), "dyn")
    t_stat = _StreamTrackedTensor(torch.randn(2, 2), "stat")
    cache = DeviceTensorCache()

    # Use dst_device=meta so tensor.device (cpu) != dst_device (meta) triggers the cross-device path cleanly on CPU!
    moved_state = dummy_adapter.transfer_state(
        {"dyn": t_dyn, "stat": t_stat},
        0,
        1,
        torch.device("meta"),
        cache,
        non_blocking=True,
        src_stream=src_stream,
    )
    assert ("dyn", src_stream) in recorded_events
    assert ("stat", src_stream) in recorded_events

    # Cache hit on same static tensor must ALSO record src_stream!
    recorded_events.clear()
    _ = cache.get_tensor(t_stat, torch.device("meta"), non_blocking=True, record_stream=src_stream)
    assert ("stat", src_stream) in recorded_events

    # Receiver-side destination compute stream handshake
    recorded_events.clear()
    _record_payload_stream(moved_state, dst_stream)
    assert ("dyn_moved", dst_stream) in recorded_events
    assert ("stat_moved", dst_stream) in recorded_events
    assert not torch.cuda.is_initialized()


def test_audited_static_vs_dynamic_state_keys() -> None:
    """Ensure freshly allocated per-microbatch tensors sit in dynamic_state_keys for cudaMallocAsync safety."""
    assert "freqs" in pp.Krea2StageAdapter.dynamic_state_keys
    assert "freqs" not in pp.Krea2StageAdapter.static_state_keys
    assert "pe" in pp.MOSSStageAdapter.dynamic_state_keys
    assert "pe" not in pp.MOSSStageAdapter.static_state_keys
    assert "pe" in pp.FluxStageAdapter.dynamic_state_keys
    assert "pe" not in pp.FluxStageAdapter.static_state_keys
    assert "pe" in pp.Flux3StageAdapter.dynamic_state_keys
    assert "pe" not in pp.Flux3StageAdapter.static_state_keys
    assert "image_rotary_emb" in pp.QwenImageStageAdapter.dynamic_state_keys
    assert "encoder_hidden_states_mask" in pp.QwenImageStageAdapter.dynamic_state_keys
    assert "image_rotary_emb" not in pp.QwenImageStageAdapter.static_state_keys
    assert "encoder_hidden_states_mask" not in pp.QwenImageStageAdapter.static_state_keys
    for key in ("pe", "prefix_pe", "segments"):
        assert key in pp.QwenImage21StageAdapter.dynamic_state_keys
        assert key not in pp.QwenImage21StageAdapter.static_state_keys
    assert "freqs" in pp.WanStageAdapter.dynamic_state_keys
    assert "freqs" not in pp.WanStageAdapter.static_state_keys
    for key in ("pe", "attention_mask", "self_attention_mask", "output_kwargs"):
        assert key in pp.LTXVStageAdapter.dynamic_state_keys
        assert key not in pp.LTXVStageAdapter.static_state_keys
    assert pp.Ideogram4StageAdapter.static_state_keys == ()
    assert pp.MiniMaxH3StageAdapter.static_state_keys == ()
    assert pp.AceMusicFlashStageAdapter.static_state_keys == ()


def test_ideogram4_adapter_parity() -> None:
    from comfy.ldm.ideogram4.model import Ideogram4Transformer2DModel

    dm = Ideogram4Transformer2DModel(
        in_channels=16,
        num_layers=4,
        num_attention_heads=2,
        attention_head_dim=32,
        intermediate_size=64,
        adaln_dim=32,
        llm_features_dim=24,
        rope_theta=10000,
        mrope_section=(6, 5, 5),
        norm_eps=1e-5,
        ref_in_channels=64,
        dtype=torch.float32,
        device="cpu",
        operations=OPS,
    ).eval()
    _init_deterministic_weights(dm, seed=1101)
    assert detect_diffusion_family(dm) == "ideogram4"
    assert supports_pp_diffusion(dm)

    g = torch.Generator(device="cpu").manual_seed(1102)
    x = torch.randn(1, 16, 2, 2, generator=g)
    t = torch.tensor([0.35])
    ctx = torch.randn(1, 8, 24, generator=g)
    attn_mask = torch.tensor([[1, 1, 1, 1, 1, 0, 1, 1]], dtype=torch.long)
    ref = torch.randn(1, 16, 4, 4, generator=g)

    with torch.no_grad():
        exp_plain = dm(x, t, context=ctx)
        exp_masked_ref = dm(x, t, context=ctx, attention_mask=attn_mask, ref_latents=[ref])

    for k_stages in (2, 3):
        devs = [torch.device("cpu")] * k_stages
        plan = build_diffusion_pp_plan(dm, devs, reserve_bytes=0, free_memory_fn=lambda _d: 1 * GIB)
        assert plan.family == "ideogram4"
        assert plan.device_for("final_layer") == devs[-1]
        assert plan.device_for("input_proj") == devs[0]

        base = _DummyBaseModel(dm)
        patcher = ModelPatcher(base, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        sharded = apply_pipeline_parallel(patcher, devs, reserve_bytes=0, free_memory_fn=lambda _d: 1 * GIB)
        executor = sharded.model_options["pipeline_parallel_executor"]
        executor.start_pool()
        try:
            with torch.no_grad():
                got_plain = dm(x, t, context=ctx)
                got_masked_ref = dm(x, t, context=ctx, attention_mask=attn_mask, ref_latents=[ref])
                diff_plain = (got_plain - exp_plain).abs().max().item()
                diff_ref = (got_masked_ref - exp_masked_ref).abs().max().item()
                assert diff_plain < 1e-5, f"Ideogram4 plain max_diff={diff_plain}"
                assert diff_ref < 1e-5, f"Ideogram4 ref+mask max_diff={diff_ref}"
        finally:
            unshard_diffusion_model(sharded)

    with torch.no_grad():
        torch.testing.assert_close(dm(x, t, context=ctx), exp_plain, atol=0.0, rtol=0.0)


def test_minimax_h3_image_adapter_and_mod_segments_parity() -> None:
    from comfy.ldm.minimax.model import MiniMaxH3ImageModel
    from modules_forge.pipeline_parallel import _record_payload_stream

    dm = MiniMaxH3ImageModel(
        pdd_sigmas=[1.0, 0.0],
        pdd_steps=1,
        hidden_size=48,
        num_layers=4,
        token_refiner_num_layers=1,
        num_attention_heads=2,
        attention_head_dim=24,
        ffn_hidden_size=64,
        latents_dim=4,
        patch_size=(1, 2, 2),
        text_dim=32,
        timestep_input_dim=16,
        time_embed_hidden_size=48,
        time_embed_dim=24,
        rope_inv_freq_len=4,
        adaln_curve_grid=8,
        dtype=torch.float32,
        device="cpu",
        operations=OPS,
    ).eval()
    _init_deterministic_weights(dm, seed=1201)
    dm.requires_grad_(False)
    g = torch.Generator(device="cpu").manual_seed(1202)
    with torch.no_grad():
        dm.adaln_t_table.copy_(torch.randn(dm.adaln_t_table.shape, generator=g, dtype=torch.float32) * 0.05)
        dm.rope.inv_freq.copy_(torch.tensor([1.0, 0.5, 0.25, 0.125], dtype=torch.float32))

    assert detect_diffusion_family(dm) == "minimax_h3_image"
    assert supports_pp_diffusion(dm)

    x = torch.randn(1, 4, 1, 4, 4, generator=g)
    t = torch.tensor([500.0])
    raw_text = torch.randn(1, 5, 32, generator=g)

    with torch.no_grad():
        refined_ref = dm.preprocess_text_embeds(raw_text)
        exp_raw = dm(x, t, raw_text)
        exp_refined = dm(x, t, refined_ref)

    for k_stages in (2, 3):
        devs = [torch.device("cpu")] * k_stages
        plan = build_diffusion_pp_plan(dm, devs, reserve_bytes=0, free_memory_fn=lambda _d: 1 * GIB)
        assert plan.family == "minimax_h3_image"
        assert "adaln_t_table" in plan.prelude_modules
        assert plan.device_for("adaln_t_table") == devs[0]
        assert plan.device_for("token_refiner") == devs[0]
        assert plan.device_for("final_layer") == devs[-1]

        base = _DummyBaseModel(dm)
        patcher = ModelPatcher(base, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        sharded = apply_pipeline_parallel(patcher, devs, reserve_bytes=0, free_memory_fn=lambda _d: 1 * GIB)
        executor = sharded.model_options["pipeline_parallel_executor"]
        executor.start_pool()
        try:
            with torch.no_grad():
                refined_pp = dm.preprocess_text_embeds(raw_text)
                torch.testing.assert_close(refined_pp, refined_ref, atol=0.0, rtol=0.0)
                got_raw = dm(x, t, raw_text)
                got_refined = dm(x, t, refined_pp)
                assert (got_raw - exp_raw).abs().max().item() < 1e-5
                assert (got_refined - exp_refined).abs().max().item() < 1e-5
        finally:
            unshard_diffusion_model(sharded)

    # Verify mod_segments tuple holding a LongTensor row index moves and records streams cleanly.
    row_t = torch.tensor([0, 1, 2, 1], dtype=torch.long)
    mod_segs = [(0, 4, 0), (4, 8, row_t)]
    moved_segs = _move_payload_to_device(mod_segs, torch.device("meta"))
    assert moved_segs[0] == (0, 4, 0)
    assert moved_segs[1][0:2] == (4, 8)
    assert isinstance(moved_segs[1][2], torch.Tensor)
    assert moved_segs[1][2].dtype == torch.long and moved_segs[1][2].device.type == "meta"

    recorded: list[object] = []

    class _TrackedLong(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data.detach().clone(), require_grad=False)

        @property
        def is_cuda(self) -> bool:
            return True

        def record_stream(self, stream) -> None:
            recorded.append(stream)

    fake_stream = types.SimpleNamespace(device=torch.device("cpu"))
    _record_payload_stream([(0, 4, 0), (4, 8, _TrackedLong(row_t))], fake_stream)
    assert recorded == [fake_stream]


def test_ace_music_flash_adapter_and_wrapper_hook_parity() -> None:
    import comfy.patcher_extension
    from comfy.ldm.ace.music_flash import AceMusicFlashDiT, RefinerBlock
    from comfy.text_encoders.llama import RMSNorm
    from comfy.text_encoders.qwen35 import Qwen35Config, Qwen35TransformerBlock, _qwen35_layer_types

    # Build a small-dim AceMusicFlashDiT with 20 layers so both i < 18 (incl. reverse flip)
    # and i >= 18 (RefinerBlock linear_attention + full_attention) execute on CPU quickly.
    hdim = 64
    cfg = Qwen35Config(
        hidden_size=hdim,
        intermediate_size=128,
        num_hidden_layers=20,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=64,
        partial_rotary_factor=1.0,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        layer_types=_qwen35_layer_types(20),
    )
    dm = nn.Module.__new__(AceMusicFlashDiT)
    nn.Module.__init__(dm)
    dm.dtype = torch.float32
    opt = dict(device="cpu", dtype=torch.float32)
    dm.target_proj = OPS.Linear(128, hdim, **opt)
    dm.src_proj = OPS.Linear(128, hdim, **opt)
    dm.proj_in = OPS.Linear(hdim * 4, hdim, **opt)
    dm.proj_out = OPS.Linear(hdim, hdim, **opt)
    dm.prompt_proj = OPS.Linear(32, hdim, **opt)
    dm.lyric_proj = OPS.Linear(32, hdim, **opt)
    dm.flow_head = OPS.Linear(hdim, 128, **opt)
    dm.t_embed = nn.Module()
    dm.t_embed.mlp = nn.Sequential(OPS.Linear(256, hdim, **opt), nn.SiLU(), OPS.Linear(hdim, hdim, **opt))
    dm.embeddings = nn.Module()
    dm.embeddings.time_embed = OPS.Embedding(4096, hdim, **opt)
    dm.embeddings.mask_embed = OPS.Embedding(2, hdim, **opt)
    dm.embeddings.hk_music_token_embed = OPS.Embedding(64, 16, **opt)
    dm.embeddings.hk_music_token_pair_proj = OPS.Linear(16, hdim, bias=False, **opt)
    dm.vocal_ref_encoder = nn.Module()
    dm.vocal_ref_encoder.null_token = nn.Parameter(torch.empty(1, 1, hdim, **opt))
    dm.register_buffer("silence_latents", torch.empty(1, 32, 128, device="cpu", dtype=torch.float32))
    dm.layers = nn.ModuleList(
        (RefinerBlock if i >= 18 else Qwen35TransformerBlock)(cfg, i, "cpu", torch.float32, OPS)
        for i in range(cfg.num_hidden_layers)
    )
    dm.final_norm = RMSNorm(hdim, cfg.rms_norm_eps, add=True, **opt)
    dm.eval()
    _init_deterministic_weights(dm, seed=1301)

    g = torch.Generator(device="cpu").manual_seed(1302)
    with torch.no_grad():
        dm.silence_latents.copy_(torch.randn(dm.silence_latents.shape, generator=g, dtype=torch.float32) * 0.05)

    assert detect_diffusion_family(dm) == "ace_music_flash"
    assert supports_pp_diffusion(dm)

    prompt = torch.randn(1, 3, 32, generator=g)
    lyrics = torch.randn(1, 2, 32, generator=g)
    codes = torch.randint(0, 64, (1, 5), generator=g)
    # Odd frame count (5) exercises silence_latents tail padding in both prepare() and forward().
    x = torch.randn(1, 128, 5, generator=g)
    t = torch.tensor([0.4])

    with torch.no_grad():
        context, fixed, music = dm.prepare(prompt, lyrics, codes, frames=5)
        expected = dm(x, t, context, fixed, music)

    # Confirm WrappersMP.DIFFUSION_MODEL hook fires cleanly when registered.
    hook_hits = [0]

    def _wrapper_hook(executor_fn, *args, **kwargs):
        hook_hits[0] += 1
        return executor_fn(*args, **kwargs)

    topts_wrapped = {
        "wrappers": {comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL: {"test_hook": [_wrapper_hook]}}
    }
    with torch.no_grad():
        wrapped_out = dm(x, t, context, fixed, music, transformer_options=topts_wrapped)
    assert hook_hits[0] == 1
    torch.testing.assert_close(wrapped_out, expected, atol=0.0, rtol=0.0)

    for k_stages in (2, 3):
        devs = [torch.device("cpu")] * k_stages
        plan = build_diffusion_pp_plan(dm, devs, reserve_bytes=0, free_memory_fn=lambda _d: 1 * GIB)
        assert plan.family == "ace_music_flash"
        assert "silence_latents" in plan.prelude_modules
        assert plan.device_for("silence_latents") == devs[0]
        assert plan.device_for("flow_head") == devs[-1]
        assert plan.stage_ranges[-1][1] == 20

        base = _DummyBaseModel(dm)
        patcher = ModelPatcher(base, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        sharded = apply_pipeline_parallel(patcher, devs, reserve_bytes=0, free_memory_fn=lambda _d: 1 * GIB)
        executor = sharded.model_options["pipeline_parallel_executor"]
        executor.start_pool()
        try:
            with torch.no_grad():
                ctx_pp, fixed_pp, music_pp = dm.prepare(prompt, lyrics, codes, frames=5)
                torch.testing.assert_close(ctx_pp, context, atol=0.0, rtol=0.0)
                torch.testing.assert_close(fixed_pp, fixed, atol=0.0, rtol=0.0)
                torch.testing.assert_close(music_pp, music, atol=0.0, rtol=0.0)
                got = dm(x, t, ctx_pp, fixed_pp, music_pp)
                diff = (got - expected).abs().max().item()
                assert diff < 1e-5, f"AceMusicFlash K={k_stages} max_diff={diff}"
        finally:
            unshard_diffusion_model(sharded)

    with torch.no_grad():
        torch.testing.assert_close(dm(x, t, context, fixed, music), expected, atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# Direct runner for Python 3.12 (without pytest)
# ---------------------------------------------------------------------------


_ALL_TESTS = [
    test_partition_heterogeneous_flux_double_vs_single,
    test_partition_capacity_bound_asymmetric_96_plus_16gb,
    test_partition_flop_balanced_1f1b_and_waterfill,
    test_partition_edge_cases,
    test_shard_plan_prefix_resolution_and_colocation,
    test_vace_and_s2v_wan_colocation_and_family_detection,
    test_guide_attention_mask_and_compressed_timestep_helpers,
    test_pp_executor_1f1b_parity_matrix_and_submits,
    test_pp_executor_error_propagation_no_deadlock,
    test_moss_image_adapter_and_sharded_ref_kv_parity,
    test_flux_adapter_double_single_vec_orig_and_controlnet_parity,
    test_flux3_adapter_parity,
    test_krea2_single_stream_dit_adapter_parity,
    test_qwen_image_and_qwen_image21_adapter_parity,
    test_anima_adapter_parity_and_multidiffusion_patch_wrap,
    test_wan_and_ltxv_adapter_parity,
    test_unet_adapter_skips_concurrent_transformer_options_and_controlnet_parity,
    test_scatter_control_residuals_dit_and_unet,
    test_apply_pipeline_parallel_and_unshard_restoration,
    test_anima_pp_m4_and_async_p2p_record_stream_handshake,
    test_audited_static_vs_dynamic_state_keys,
    test_ideogram4_adapter_parity,
    test_minimax_h3_image_adapter_and_mod_segments_parity,
    test_ace_music_flash_adapter_and_wrapper_hook_parity,
]


if __name__ == "__main__":
    passed = 0
    for fn in _ALL_TESTS:
        fn()
        passed += 1
        print(f"PASS {fn.__name__}")
    print(f"All {passed}/{len(_ALL_TESTS)} Tier 2 PP tests passed.")
