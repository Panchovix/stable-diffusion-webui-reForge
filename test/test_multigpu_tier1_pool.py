"""CPU-only unit tests for MultiGPU Tier 1 Virtual VRAM / Inter-GPU Offload Pool.

All tests run strictly without live GPU queries (CUDA_VISIBLE_DEVICES="").
Runnable both via pytest (Python 3.14) and directly via `python test/test_multigpu_tier1_pool.py` (Python 3.12).

Covers:
1. InterGPUOffloadPlanner block discovery & proportional placement on asymmetric
   topologies (32+16+16GB, 96+32GB), P2P tier preference (P0 before P1 before CPU spill),
   p2p_only, tiny-module/norm/embedding/scale pinning on compute_device, and
   PeerOffloadPlan.active_devices(live_loaded_by_device) after peer eviction.
2. PeerPrefetchRing 2-slot ping-pong zero-copy views via interpret_gathered_like on
   plain tensors, QuantizedTensor (FP8, int8_convrot, SDNQLayout when available,
   AsymW4A8Int8Layout), and GGMLTensor raw byte storage.
3. PeerBlockPrefetchController & make_prefetch_queue end-to-end forward parity
   (bit-exact torch.testing.assert_close) with verified N+1 lookahead and 2-slot alternation.
4. park_module_on_peer with static LoRA baking (0 LowVramPatch at runtime, bit-exact
   parity vs standard patched forward), extra param pinning, AsymW4A8 decode_lut clearing,
   file-backed meta tensor materialization, and restore_peer_backups / partially_unload_device.
5. prestage_sdnq_sidechannel, apply_vram_pool ON_PRE_RUN/ON_CLEANUP lifecycle, and
   release_all_rings() cleanup.
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _ensure_cpu_comfy_args() -> None:
    import comfy.cli_args

    comfy.cli_args.args.cpu = True


_ensure_cpu_comfy_args()

import comfy.memory_management  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.model_prefetch  # noqa: E402
import comfy.ops  # noqa: E402
from comfy.model_patcher import ModelPatcher  # noqa: E402
from comfy.quant_ops import (  # noqa: E402
    AsymW4A8Int8Layout,
    QuantizedTensor,
    TensorCoreFP8Layout,
    TensorWiseINT8Layout,
)
from comfy.weight_adapter import LoRAAdapter  # noqa: E402
from modules_forge import vram_pool  # noqa: E402
from modules_forge.vram_pool import (  # noqa: E402
    InterGPUOffloadPlanner,
    PeerBlockPrefetchController,
    PeerOffloadPlan,
    PeerPrefetchRing,
    VirtualVRAMConfig,
    apply_vram_pool,
    park_module_on_peer,
    prestage_sdnq_sidechannel,
    release_all_rings,
)

GIB = 1024 ** 3
MIB = 1024 ** 2
KIB = 1024


# ---------------------------------------------------------------------------
# Helpers & synthetic models (strictly CPU or meta; zero CUDA init)
# ---------------------------------------------------------------------------


class _MetaBlock(nn.Module):
    """Block backed by meta tensors of exact configurable byte size (0 RAM)."""

    def __init__(self, weight_bytes: int):
        super().__init__()
        # fp32 -> 4 bytes/elem; pick shape (1024, weight_bytes // 4096)
        assert weight_bytes % 4096 == 0
        cols = weight_bytes // 4096
        self.proj = nn.Linear(cols, 1024, bias=False, device="meta", dtype=torch.float32)


class _MetaStackModel(nn.Module):
    def __init__(self, num_blocks: int, block_bytes: int):
        super().__init__()
        self.embed = nn.Embedding(32, 32, device="meta", dtype=torch.float32)
        self.blocks = nn.ModuleList([_MetaBlock(block_bytes) for _ in range(num_blocks)])
        self.final_norm = nn.LayerNorm(32, device="meta", dtype=torch.float32)


class _ManualCastBlock(nn.Module):
    """Real CPU block using comfy.ops.manual_cast.Linear for bit-exact forward parity."""

    def __init__(self, dim: int, seed: int):
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.fc1 = comfy.ops.manual_cast.Linear(dim, dim, bias=True)
        self.fc2 = comfy.ops.manual_cast.Linear(dim, dim, bias=True)
        with torch.no_grad():
            self.fc1.weight.copy_(torch.randn(dim, dim, generator=g) * 0.05)
            self.fc1.bias.copy_(torch.randn(dim, generator=g) * 0.01)
            self.fc2.weight.copy_(torch.randn(dim, dim, generator=g) * 0.05)
            self.fc2.bias.copy_(torch.randn(dim, generator=g) * 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.relu(self.fc1(x)))


class _HookDrivenModel(nn.Module):
    """Model without make_prefetch_queue (Flux.1 / Qwen-Image 20B / Wan / SDXL style)."""

    def __init__(self, num_blocks: int, dim: int):
        super().__init__()
        self.blocks = nn.ModuleList([_ManualCastBlock(dim, seed=100 + i) for i in range(num_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return x


class _PrefetchQueueModel(nn.Module):
    """Model with make_prefetch_queue (MOSS / Krea2 / Qwen-Image 2.1 style)."""

    def __init__(self, num_blocks: int, dim: int):
        super().__init__()
        self.layers = nn.ModuleList([_ManualCastBlock(dim, seed=200 + i) for i in range(num_blocks)])

    def forward(self, x: torch.Tensor, transformer_options: dict | None = None) -> torch.Tensor:
        to = transformer_options or {}
        queue = comfy.model_prefetch.make_prefetch_queue(list(self.layers), x.device, to)
        for blk in self.layers:
            comfy.model_prefetch.prefetch_queue_pop(queue, x.device, blk, x.dtype)
            x = blk(x)
        comfy.model_prefetch.prefetch_queue_pop(queue, x.device, None)
        return x


def _ptr_in_slot(tensor: torch.Tensor, slot: torch.Tensor) -> bool:
    base = slot.data_ptr()
    end = base + slot.numel() * slot.element_size()
    ptr = tensor.data_ptr()
    size = tensor.numel() * tensor.element_size()
    return base <= ptr and (ptr + size) <= end


# ---------------------------------------------------------------------------
# 1. InterGPUOffloadPlanner: discovery, proportional placement, P2P tiers,
#    tiny-module pinning, and active_devices(live_loaded_by_device)
# ---------------------------------------------------------------------------


def test_discover_ordered_blocks_architectures():
    # 1a. get_dynamic_vram__units priority (including tuple units)
    class DynUnitsModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(4, 4)
            self.b = nn.Linear(4, 4)
            self.c = nn.Linear(4, 4)
            self.blocks = nn.ModuleList([nn.Linear(4, 4)])

        def get_dynamic_vram__units(self):
            return ([self.a, (self.b,)], [self.c])

    m_dyn = DynUnitsModel()
    assert InterGPUOffloadPlanner.discover_ordered_blocks(m_dyn) == [m_dyn.a, m_dyn.b, m_dyn.c]

    # 1b. Empty get_dynamic_vram__units falls through to deterministic walk
    class EmptyDynUnitsFlux(nn.Module):
        def __init__(self):
            super().__init__()
            self.double_blocks = nn.ModuleList([nn.Linear(4, 4) for _ in range(2)])
            self.single_blocks = nn.ModuleList([nn.Linear(4, 4) for _ in range(3)])

        def get_dynamic_vram__units(self):
            return ([], [])

    m_flux = EmptyDynUnitsFlux()
    assert InterGPUOffloadPlanner.discover_ordered_blocks(m_flux) == (
        list(m_flux.double_blocks) + list(m_flux.single_blocks)
    )

    # 1c. SDXL UNetModel: input_blocks + [middle_block] + output_blocks
    class FakeUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_blocks = nn.ModuleList([nn.Linear(4, 4) for _ in range(2)])
            self.middle_block = nn.Linear(4, 4)
            self.output_blocks = nn.ModuleList([nn.Linear(4, 4) for _ in range(2)])

    wrapper = types.SimpleNamespace(diffusion_model=FakeUNet())
    unet_blocks = InterGPUOffloadPlanner.discover_ordered_blocks(wrapper)
    assert unet_blocks == (
        list(wrapper.diffusion_model.input_blocks)
        + [wrapper.diffusion_model.middle_block]
        + list(wrapper.diffusion_model.output_blocks)
    )

    # 1d. Text encoder nested wrapper (model.layers & transformer.h)
    class FakeLlama(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(4)])

    m_llama = FakeLlama()
    assert InterGPUOffloadPlanner.discover_ordered_blocks(m_llama) == list(m_llama.model.layers)

    class FakeGPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = nn.Module()
            self.transformer.h = nn.ModuleList([nn.Linear(4, 4) for _ in range(3)])

    m_gpt = FakeGPT()
    assert InterGPUOffloadPlanner.discover_ordered_blocks(m_gpt) == list(m_gpt.transformer.h)


def test_planner_proportional_asymmetric_32_16_16_and_96_32():
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")
    dev2 = torch.device("cuda:2")

    # Topology A: 32 + 16 + 16 GB, 48 blocks x 1 GiB each (0 RAM via meta tensors)
    model_a = _MetaStackModel(num_blocks=48, block_bytes=1 * GIB)
    patcher_a = types.SimpleNamespace(model=model_a)
    reserve = 512 * MIB
    cfg_a = VirtualVRAMConfig(
        compute_device=dev0,
        pool_devices=[dev1, dev2],
        reserve_bytes=reserve,
    )
    free_a = {dev0: 32 * GIB, dev1: 16 * GIB, dev2: 16 * GIB}
    plan_a = InterGPUOffloadPlanner.build_plan(
        patcher_a,
        cfg_a,
        free_memory_fn=lambda d: free_a[d],
        can_p2p_fn=lambda _a, _b: True,
    )

    # ring_slot_bytes = 1 GiB aligned -> primary budget = 32G - 2G - 0.5G = 29.5 GiB -> 29 prefix blocks
    assert plan_a.ring_slot_bytes == 1 * GIB
    assert plan_a.primary_budget_bytes == 32 * GIB - 2 * GIB - reserve
    # Remaining 19 blocks distributed equally (16G vs 16G -> 9 or 10 each, summing to 19, 0 CPU spill)
    c1 = sum(1 for b, d in plan_a.block_device_map.items() if d == dev1)
    c2 = sum(1 for b, d in plan_a.block_device_map.items() if d == dev2)
    c_cpu = sum(1 for b, d in plan_a.block_device_map.items() if d.type == "cpu")
    assert c1 + c2 == 19
    assert abs(c1 - c2) <= 1
    assert c_cpu == 0
    assert len(plan_a.overflow_blocks) == 19
    # Verify execution order preserved (contiguous prefix 0..28 on dev0, then dev1, then dev2)
    assert plan_a.overflow_blocks == list(model_a.blocks[29:])
    assert all(plan_a.block_device_map[b] == dev1 for b in model_a.blocks[29:29 + c1])
    assert all(plan_a.block_device_map[b] == dev2 for b in model_a.blocks[29 + c1:])
    # Whole-block accounting exact
    assert plan_a.device_bytes[dev1] == c1 * GIB
    assert plan_a.device_bytes[dev2] == c2 * GIB

    # Topology B1: 96 + 32 GB (compute=96G, peer=32G), 110 blocks x 1 GiB
    model_b1 = _MetaStackModel(num_blocks=110, block_bytes=1 * GIB)
    cfg_b1 = VirtualVRAMConfig(compute_device=dev0, pool_devices=[dev1], reserve_bytes=reserve)
    free_b1 = {dev0: 96 * GIB, dev1: 32 * GIB}
    plan_b1 = InterGPUOffloadPlanner.build_plan(
        types.SimpleNamespace(model=model_b1),
        cfg_b1,
        free_memory_fn=lambda d: free_b1[d],
        can_p2p_fn=lambda _a, _b: True,
    )
    # Primary holds 93 blocks (96 - 2 - 0.5 = 93.5G), peer holds remaining 17 blocks (< 31.5G)
    assert len(plan_b1.overflow_blocks) == 17
    assert plan_b1.device_bytes[dev1] == 17 * GIB
    assert torch.device("cpu") not in plan_b1.device_bytes

    # Topology B2: Asymmetric peer ratio 96 + 32 GB (compute=16G, peers=[96G, 32G], 3:1 ratio)
    model_b2 = _MetaStackModel(num_blocks=53, block_bytes=1 * GIB)
    cfg_b2 = VirtualVRAMConfig(compute_device=dev0, pool_devices=[dev1, dev2], reserve_bytes=reserve)
    free_b2 = {dev0: 16 * GIB, dev1: 96 * GIB, dev2: 32 * GIB}
    plan_b2 = InterGPUOffloadPlanner.build_plan(
        types.SimpleNamespace(model=model_b2),
        cfg_b2,
        free_memory_fn=lambda d: free_b2[d],
        can_p2p_fn=lambda _a, _b: True,
    )
    # Primary holds 13 blocks (16 - 2 - 0.5 = 13.5G), 40 overflow blocks split ~3:1 across 95.5G & 31.5G -> 30 & 10
    p96 = sum(1 for b, d in plan_b2.block_device_map.items() if d == dev1)
    p32 = sum(1 for b, d in plan_b2.block_device_map.items() if d == dev2)
    assert p96 + p32 == 40
    assert p96 == 30 and p32 == 10

    # Topology C: Model fits entirely on primary -> zero overflow, zero ring bytes
    model_fit = _MetaStackModel(num_blocks=10, block_bytes=1 * GIB)
    plan_fit = InterGPUOffloadPlanner.build_plan(
        types.SimpleNamespace(model=model_fit),
        cfg_a,
        free_memory_fn=lambda d: free_a[d],
        can_p2p_fn=lambda _a, _b: True,
    )
    assert plan_fit.overflow_blocks == []
    assert plan_fit.ring_slot_bytes == 0
    assert plan_fit.module_device_map == {}


def test_planner_p2p_tier_preference_cpu_spill_and_p2p_only():
    dev0 = torch.device("cuda:0")
    dev_nop2p = torch.device("cuda:1")
    dev_p2p = torch.device("cuda:2")

    # 12 blocks x 1 GiB: primary fits 2 (free 4.5 GiB + 1 MiB - 2 GiB ring - 0.5 GiB reserve > 2 GiB),
    # dev_p2p fits 4 (4.5 GiB - 0.5 GiB), dev_nop2p fits 3 (3.5 GiB - 0.5 GiB), last 3 spill to CPU!
    model = _MetaStackModel(num_blocks=12, block_bytes=1 * GIB)
    free_map = {dev0: 4609 * MIB, dev_nop2p: 3584 * MIB, dev_p2p: 4608 * MIB}
    # Deliberately list non-P2P device FIRST in pool_devices to verify P0 beats list order!
    cfg = VirtualVRAMConfig(
        compute_device=dev0,
        pool_devices=[dev_nop2p, dev_p2p],
        reserve_bytes=512 * MIB,
        p2p_only=False,
    )
    plan = InterGPUOffloadPlanner.build_plan(
        types.SimpleNamespace(model=model),
        cfg,
        free_memory_fn=lambda d: free_map[d],
        can_p2p_fn=lambda src, dst: (src == dev0 and dst == dev_p2p),
    )

    # Blocks 0..1 on primary
    for i in range(2):
        assert model.blocks[i] not in plan.block_device_map
        assert plan.peer_device_for(f"blocks.{i}.proj", model.blocks[i].proj) is None
        assert not plan.is_cpu_spill(f"blocks.{i}.proj")

    # Blocks 2..5 on P2P device (Tier P0) BEFORE non-P2P!
    for i in range(2, 6):
        assert plan.block_device_map[model.blocks[i]] == dev_p2p
        assert plan.peer_device_for(f"blocks.{i}.proj", model.blocks[i].proj) == dev_p2p
        assert not plan.is_cpu_spill(f"blocks.{i}.proj")

    # Blocks 6..8 on non-P2P device (Tier P1)
    for i in range(6, 9):
        assert plan.block_device_map[model.blocks[i]] == dev_nop2p
        assert plan.peer_device_for(f"blocks.{i}.proj", model.blocks[i].proj) == dev_nop2p
        assert not plan.is_cpu_spill(f"blocks.{i}.proj")

    # Blocks 9..11 spill to CPU
    for i in range(9, 12):
        assert plan.block_device_map[model.blocks[i]] == torch.device("cpu")
        assert plan.peer_device_for(f"blocks.{i}.proj", model.blocks[i].proj) is None
        assert plan.is_cpu_spill(f"blocks.{i}.proj")

    # p2p_only=True skips dev_nop2p completely -> blocks 6..11 all spill to CPU
    cfg_p2p_only = VirtualVRAMConfig(
        compute_device=dev0,
        pool_devices=[dev_nop2p, dev_p2p],
        reserve_bytes=512 * MIB,
        p2p_only=True,
    )
    plan_p2p_only = InterGPUOffloadPlanner.build_plan(
        types.SimpleNamespace(model=model),
        cfg_p2p_only,
        free_memory_fn=lambda d: free_map[d],
        can_p2p_fn=lambda src, dst: (src == dev0 and dst == dev_p2p),
    )
    assert dev_nop2p not in plan_p2p_only.device_bytes
    assert len(plan_p2p_only.overflow_blocks) == 4
    for i in range(6, 12):
        assert plan_p2p_only.is_cpu_spill(f"blocks.{i}.proj")


def test_planner_tiny_module_pinning_and_active_devices_eviction():
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")
    dev2 = torch.device("cuda:2")

    class MixedBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.big_proj = nn.Linear(256, 256, bias=True)          # 257 KiB -> offloadable
            self.tiny_proj = nn.Linear(16, 16, bias=True)           # 1.1 KiB <= 16 KiB -> pinned
            self.norm = nn.LayerNorm(256)                           # norm -> pinned
            self.embed = nn.Embedding(128, 64)                      # 32 KiB embedding -> pinned
            self.scale_shift_table = nn.Linear(128, 128, bias=False)  # scale_shift_table -> pinned
            self.input_scale = nn.Linear(128, 128, bias=False)        # input_scale -> pinned
            self.pre_quant_scale = nn.Linear(128, 128, bias=False)    # pre_quant_scale -> pinned

    class MixedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([MixedBlock() for _ in range(4)])

    m = MixedModel()
    cfg = VirtualVRAMConfig(compute_device=dev0, pool_devices=[dev1, dev2], reserve_bytes=0)
    # Force all 4 blocks to overflow (primary free=0) and split 2 on dev1, 2 on dev2
    free_map = {dev0: 0, dev1: 10 * MIB, dev2: 10 * MIB}
    plan = InterGPUOffloadPlanner.build_plan(
        types.SimpleNamespace(model=m),
        cfg,
        free_memory_fn=lambda d: free_map[d],
        can_p2p_fn=lambda _a, _b: True,
    )

    assert len(plan.overflow_blocks) == 4
    for i in range(4):
        assert plan.peer_device_for(f"blocks.{i}.big_proj", m.blocks[i].big_proj) in (dev1, dev2)
        # All tiny / norm / embedding / special scale modules stay pinned on compute_device
        for pinned_attr in ("tiny_proj", "norm", "embed", "scale_shift_table", "input_scale", "pre_quant_scale"):
            mod = getattr(m.blocks[i], pinned_attr)
            assert plan.peer_device_for(f"blocks.{i}.{pinned_attr}", mod) is None

    # Writable model must never offload
    m.comfy_writable = True
    plan_writable = InterGPUOffloadPlanner.build_plan(
        types.SimpleNamespace(model=m),
        cfg,
        free_memory_fn=lambda d: free_map[d],
        can_p2p_fn=lambda _a, _b: True,
    )
    assert plan_writable.overflow_blocks == []
    delattr(m, "comfy_writable")

    # active_devices(live_loaded_by_device) addresses qa-verifier #149 note #1
    assert plan.active_devices() == [dev0, dev1, dev2]
    assert plan.active_devices({dev0: 1024, dev1: 5000, dev2: 5000}) == [dev0, dev1, dev2]
    # After evicting dev1: dev1 has 0 live bytes -> must NOT appear in active_devices!
    assert plan.active_devices({dev0: 1024, dev1: 0, dev2: 5000}) == [dev0, dev2]
    # After evicting both peers: only primary compute_device remains
    assert plan.active_devices({dev0: 1024, dev1: 0, dev2: 0}) == [dev0]
    assert plan.active_devices({dev0: 1024}) == [dev0]


# ---------------------------------------------------------------------------
# 2. PeerPrefetchRing: 2-slot ping-pong views across all tensor formats
# ---------------------------------------------------------------------------


def test_peer_prefetch_ring_views_plain_fp8_int8_convrot_sdnq_gguf_asym():
    import gguf
    from modules_forge.gguf.dequant import dequantize_tensor
    from modules_forge.gguf.ops import GGMLTensor

    cpu = torch.device("cpu")
    dev1 = torch.device("cuda:1")
    g = torch.Generator(device="cpu").manual_seed(42)

    # Block 0: Plain float32 weight + bias
    blk_plain = nn.Module()
    blk_plain.lin = comfy.ops.manual_cast.Linear(64, 64, bias=True)
    with torch.no_grad():
        blk_plain.lin.weight.copy_(torch.randn(64, 64, generator=g))
        blk_plain.lin.bias.copy_(torch.randn(64, generator=g))
    blk_plain.lin._peer_source_device = dev1

    # Block 1: FP8 QuantizedTensor + int8_convrot QuantizedTensor
    blk_quant = nn.Module()
    blk_quant.fp8_lin = comfy.ops.manual_cast.Linear(64, 64, bias=True)
    qt_fp8 = QuantizedTensor.from_float(torch.randn(64, 64, generator=g), "TensorCoreFP8Layout")
    blk_quant.fp8_lin.weight = nn.Parameter(qt_fp8, requires_grad=False)
    blk_quant.fp8_lin.bias = nn.Parameter(torch.randn(64, generator=g), requires_grad=False)
    blk_quant.fp8_lin._peer_source_device = dev1

    blk_quant.i8_lin = comfy.ops.manual_cast.Linear(256, 64, bias=False)
    qdata_i8 = torch.randint(-127, 127, (64, 256), dtype=torch.int8, generator=g)
    scale_i8 = torch.rand((64, 1), dtype=torch.float32, generator=g) * 0.05 + 1e-4
    qt_i8 = QuantizedTensor(
        qdata_i8,
        "TensorWiseINT8Layout",
        TensorWiseINT8Layout.Params(
            scale=scale_i8,
            orig_dtype=torch.bfloat16,
            orig_shape=(64, 256),
            convrot=True,
        ),
    )
    blk_quant.i8_lin.weight = nn.Parameter(qt_i8, requires_grad=False)
    blk_quant.i8_lin._peer_source_device = dev1

    # Block 2: GGMLTensor Q4_0 raw storage + AsymW4A8Int8Layout
    blk_gguf = nn.Module()
    blk_gguf.gg_lin = comfy.ops.manual_cast.Linear(64, 64, bias=False)
    # Q4_0: 32 elements -> 18 bytes (2 bytes fp16 scale + 16 bytes nibbles)
    raw_q4 = torch.randint(0, 255, (64, 36), dtype=torch.uint8, generator=g)
    # Avoid NaN/Inf in fp16 scale bytes (first 2 bytes of each 18-byte block)
    raw_q4[:, 0] = 0x00
    raw_q4[:, 1] = 0x3C  # 1.0 in fp16
    raw_q4[:, 18] = 0x00
    raw_q4[:, 19] = 0x38  # 0.5 in fp16
    gg_w = GGMLTensor(
        raw_q4,
        tensor_type=gguf.GGMLQuantizationType.Q4_0,
        tensor_shape=torch.Size((64, 64)),
        patches=[],
    )
    blk_gguf.gg_lin.weight = nn.Parameter(gg_w, requires_grad=False)
    blk_gguf.gg_lin._peer_source_device = dev1

    blk_gguf.asym_lin = comfy.ops.manual_cast.Linear(256, 32, bias=False)
    asym_qdata = torch.randint(-127, 127, (32, 128), dtype=torch.int8, generator=g)
    asym_scale = torch.rand((32, 16), dtype=torch.float32, generator=g)
    asym_sch = torch.rand((32,), dtype=torch.float32, generator=g)
    qt_asym = QuantizedTensor(
        asym_qdata,
        "AsymW4A8Int8Layout",
        AsymW4A8Int8Layout.Params(
            scale=asym_scale,
            orig_dtype=torch.bfloat16,
            orig_shape=(32, 256),
            s_channel=asym_sch,
            group_size=16,
            convrot_groupsize=256,
            decode_lut=None,
        ),
    )
    blk_gguf.asym_lin.weight = nn.Parameter(qt_asym, requires_grad=False)
    blk_gguf.asym_lin._peer_source_device = dev1

    overflow_blocks = [blk_plain, blk_quant, blk_gguf]

    # Optional Block 3: SDNQLayout (if sdnq is installed)
    blk_sdnq = None
    from modules_forge import sdnq_quant

    if sdnq_quant.is_available():
        sdnq_cfg = sdnq_quant.SDNQRuntimeConfig(
            weights_dtype="int8",
            use_quantized_matmul=False,
            quantize_on_gpu=False,
            group_size=0,
            use_svd=False,
            dequantize_fp32=True,
        )
        sdnq_w_float = torch.randn(128, 128, dtype=torch.float32, generator=g)
        qt_sdnq = sdnq_quant.quantize_weight_tensor(
            sdnq_w_float,
            sdnq_cfg,
            layer_class_name="Linear",
            quant_device=cpu,
            return_device=cpu,
            force_no_qmm=True,
        )
        blk_sdnq = nn.Module()
        blk_sdnq.sdnq_lin = comfy.ops.manual_cast.Linear(128, 128, bias=False)
        blk_sdnq.sdnq_lin.weight = nn.Parameter(qt_sdnq, requires_grad=False)
        blk_sdnq.sdnq_lin._peer_source_device = dev1
        overflow_blocks.append(blk_sdnq)

    plan = PeerOffloadPlan(
        compute_device=cpu,
        pool_devices=[dev1],
        primary_budget_bytes=0,
        block_device_map={b: dev1 for b in overflow_blocks},
        module_device_map={},
        overflow_blocks=overflow_blocks,
        device_bytes={dev1: 1024 * 1024},
        ring_slot_bytes=0,  # let ring compute exact max aligned slot size
    )
    ring = PeerPrefetchRing(plan, compute_device=cpu)
    ring.allocate()
    try:
        assert ring.allocated
        assert len(ring.slots) == 2
        assert ring.slots[0].dtype == torch.uint8 and ring.slots[0].device == cpu
        assert ring.copy_streams == [None, None]
        assert ring.ready_events == [None, None]
        assert ring.done_events == [None, None]

        # Enter block 0 with N+1 lookahead to block 1
        ring.enter_block(blk_plain, next_block=blk_quant)
        assert id(blk_plain) in ring._inflight
        assert id(blk_quant) in ring._inflight
        s0 = ring._inflight[id(blk_plain)]
        s1 = ring._inflight[id(blk_quant)]
        assert s0 != s1  # ping-pong: distinct slots!

        w_v, b_v = blk_plain.lin._peer_prefetched
        assert _ptr_in_slot(w_v, ring.slots[s0])
        assert _ptr_in_slot(b_v, ring.slots[s0])
        torch.testing.assert_close(w_v, blk_plain.lin.weight, rtol=0, atol=0)
        torch.testing.assert_close(b_v, blk_plain.lin.bias, rtol=0, atol=0)
        ring.exit_block(blk_plain)
        assert not hasattr(blk_plain.lin, "_peer_prefetched")

        # Enter block 1 (already prefetched into s1!) with N+1 lookahead to block 2 (reuses s0!)
        ring.enter_block(blk_quant, next_block=blk_gguf)
        assert ring._inflight[id(blk_quant)] == s1
        assert ring._inflight[id(blk_gguf)] == s0

        fp8_v, fp8_b = blk_quant.fp8_lin._peer_prefetched
        assert isinstance(fp8_v, QuantizedTensor)
        assert _ptr_in_slot(fp8_v._qdata, ring.slots[s1])
        assert _ptr_in_slot(fp8_v._params.scale, ring.slots[s1])
        assert _ptr_in_slot(fp8_b, ring.slots[s1])
        torch.testing.assert_close(fp8_v.dequantize(), qt_fp8.dequantize(), rtol=0, atol=0)

        i8_v, i8_b = blk_quant.i8_lin._peer_prefetched
        assert isinstance(i8_v, QuantizedTensor) and i8_b is None
        assert i8_v._params.convrot is True
        assert _ptr_in_slot(i8_v._qdata, ring.slots[s1])
        assert _ptr_in_slot(i8_v._params.scale, ring.slots[s1])
        assert torch.equal(i8_v._qdata, qdata_i8)
        torch.testing.assert_close(i8_v._params.scale, scale_i8, rtol=0, atol=0)
        ring.exit_block(blk_quant)
        assert not hasattr(blk_quant.fp8_lin, "_peer_prefetched")
        assert not hasattr(blk_quant.i8_lin, "_peer_prefetched")

        # Enter block 2 (GGUF GGMLTensor + AsymW4A8Int8Layout)
        ring.enter_block(blk_gguf, next_block=blk_sdnq)
        gg_v, gg_b = blk_gguf.gg_lin._peer_prefetched
        assert isinstance(gg_v, GGMLTensor) and gg_b is None
        assert gg_v.tensor_type == gguf.GGMLQuantizationType.Q4_0
        assert gg_v.tensor_shape == torch.Size((64, 64))
        gg_v_raw = torch.Tensor.as_subclass(gg_v, torch.Tensor)
        assert _ptr_in_slot(gg_v_raw, ring.slots[s0])
        assert torch.equal(gg_v_raw, raw_q4)
        torch.testing.assert_close(
            dequantize_tensor(gg_v, torch.float32),
            dequantize_tensor(gg_w, torch.float32),
            rtol=0,
            atol=0,
        )
        # Verify GGMLLayer.cast_bias_weight consumes _peer_prefetched end-to-end
        from modules_forge.gguf.ops import GGMLOps

        gg_layer = GGMLOps.Linear(64, 64, bias=False)
        gg_layer.weight = nn.Parameter(gg_w, requires_grad=False)
        x_gg = torch.randn(2, 64, dtype=torch.float32, generator=g)
        with torch.no_grad():
            y_gg_ref = gg_layer(x_gg)
        gg_layer._peer_prefetched = (gg_v, None)
        with torch.no_grad():
            y_gg_ring = gg_layer(x_gg)
        torch.testing.assert_close(y_gg_ring, y_gg_ref, rtol=0, atol=0)
        delattr(gg_layer, "_peer_prefetched")

        asym_v, _ = blk_gguf.asym_lin._peer_prefetched
        assert isinstance(asym_v, QuantizedTensor)
        assert _ptr_in_slot(asym_v._qdata, ring.slots[s0])
        assert _ptr_in_slot(asym_v._params.scale, ring.slots[s0])
        assert _ptr_in_slot(asym_v._params.s_channel, ring.slots[s0])
        assert torch.equal(asym_v._qdata, asym_qdata)
        ring.exit_block(blk_gguf)

        # Enter block 3 (SDNQLayout, if installed)
        if blk_sdnq is not None:
            ring.enter_block(blk_sdnq, next_block=None)
            sdnq_v, _ = blk_sdnq.sdnq_lin._peer_prefetched
            assert isinstance(sdnq_v, QuantizedTensor)
            assert sdnq_v._layout_cls == "SDNQLayout"
            assert _ptr_in_slot(sdnq_v._qdata, ring.slots[s1])
            assert _ptr_in_slot(sdnq_v._params.scale, ring.slots[s1])
            torch.testing.assert_close(
                sdnq_v.dequantize(),
                blk_sdnq.sdnq_lin.weight.dequantize(),
                rtol=0,
                atol=0,
            )
            ring.exit_block(blk_sdnq)
    finally:
        ring.release()
        assert not ring.allocated


# ---------------------------------------------------------------------------
# 3. End-to-end forward parity: PeerBlockPrefetchController & make_prefetch_queue
# ---------------------------------------------------------------------------


def test_peer_block_prefetch_controller_forward_parity_and_lookahead():
    cpu = torch.device("cpu")
    dev1 = torch.device("cuda:1")

    model = _HookDrivenModel(num_blocks=5, dim=64)
    g = torch.Generator(device="cpu").manual_seed(777)
    x = torch.randn(4, 64, generator=g)

    # Reference output (un-offloaded sequential forward)
    with torch.no_grad():
        ref_out = model(x)

    # Offload blocks 1..4 (keep block 0 resident)
    overflow = list(model.blocks[1:])
    for blk in overflow:
        blk.fc1._peer_source_device = dev1
        blk.fc2._peer_source_device = dev1

    plan = PeerOffloadPlan(
        compute_device=cpu,
        pool_devices=[dev1],
        primary_budget_bytes=0,
        block_device_map={b: dev1 for b in overflow},
        module_device_map={},
        overflow_blocks=overflow,
        device_bytes={dev1: 1024 * 1024},
        ring_slot_bytes=0,
    )
    ring = PeerPrefetchRing(plan, compute_device=cpu)
    ring.allocate()
    controller = PeerBlockPrefetchController(ring, overflow).attach()

    observed_slots: list[int] = []
    observed_lookahead: list[bool] = []
    spy_handles = []

    for idx, blk in enumerate(overflow):
        next_blk = overflow[idx + 1] if idx + 1 < len(overflow) else None

        def _spy_pre(_m, _inp, _blk=blk, _nxt=next_blk):
            # Controller's pre-hook registered first, so _peer_prefetched is live NOW!
            assert hasattr(_blk.fc1, "_peer_prefetched")
            assert hasattr(_blk.fc2, "_peer_prefetched")
            slot_idx = ring._inflight[id(_blk)]
            observed_slots.append(slot_idx)
            w1_v, b1_v = _blk.fc1._peer_prefetched
            assert _ptr_in_slot(w1_v, ring.slots[slot_idx])
            assert _ptr_in_slot(b1_v, ring.slots[slot_idx])
            if _nxt is not None:
                # N+1 lookahead must already occupy the opposite slot!
                assert id(_nxt) in ring._inflight
                assert ring._inflight[id(_nxt)] == 1 - slot_idx
                observed_lookahead.append(True)

        spy_handles.append(blk.register_forward_pre_hook(_spy_pre))

    try:
        with torch.no_grad():
            ring_out = model(x)
        torch.testing.assert_close(ring_out, ref_out, rtol=0, atol=0)
        # Strict 2-slot ping-pong alternation: [0, 1, 0, 1]
        assert observed_slots == [0, 1, 0, 1]
        assert observed_lookahead == [True, True, True]
        # Clean exit: no dangling _peer_prefetched on any leaf
        for blk in overflow:
            assert not hasattr(blk.fc1, "_peer_prefetched")
            assert not hasattr(blk.fc2, "_peer_prefetched")
    finally:
        for h in spy_handles:
            h.remove()
        controller.detach()
        assert not controller.attached
        for blk in overflow:
            assert len(blk._forward_pre_hooks) == 0
            assert len(blk._forward_hooks) == 0
        ring.release()


def test_make_prefetch_queue_path_forward_parity():
    cpu = torch.device("cpu")
    dev1 = torch.device("cuda:1")

    model = _PrefetchQueueModel(num_blocks=4, dim=64)
    g = torch.Generator(device="cpu").manual_seed(888)
    x = torch.randn(4, 64, generator=g)

    with torch.no_grad():
        ref_out = model(x, transformer_options={})

    overflow = list(model.layers[1:])
    for blk in overflow:
        blk.fc1._peer_source_device = dev1
        blk.fc2._peer_source_device = dev1

    plan = PeerOffloadPlan(
        compute_device=cpu,
        pool_devices=[dev1],
        primary_budget_bytes=0,
        block_device_map={b: dev1 for b in overflow},
        module_device_map={},
        overflow_blocks=overflow,
        device_bytes={dev1: 1024 * 1024},
        ring_slot_bytes=0,
    )
    ring = PeerPrefetchRing(plan, compute_device=cpu)
    ring.allocate()

    try:
        # Exercise comfy.model_prefetch.make_prefetch_queue / prefetch_queue_pop if hooked,
        # and also verify direct queue-driven enter_block/exit_block parity on CPU.
        q_probe = comfy.model_prefetch.make_prefetch_queue(
            list(model.layers), cpu, {"prefetch_peer_pool": ring}
        )
        if q_probe is not None:
            comfy.model_prefetch.cleanup_prefetch_queues()
            seen_prefetched: list[bool] = []
            handles = [
                blk.register_forward_pre_hook(lambda _m, _i, _b=blk: seen_prefetched.append(hasattr(_b.fc1, "_peer_prefetched")))
                for blk in overflow
            ]
            try:
                with torch.no_grad():
                    out_pq = model(x, transformer_options={"prefetch_peer_pool": ring})
                torch.testing.assert_close(out_pq, ref_out, rtol=0, atol=0)
                assert seen_prefetched == [True, True, True]
                for blk in overflow:
                    assert not hasattr(blk.fc1, "_peer_prefetched")
            finally:
                for h in handles:
                    h.remove()
                comfy.model_prefetch.cleanup_prefetch_queues()
        else:
            # Fallback when model_prefetch hooks aren't yet active on CPU: drive the exact same queue protocol
            queue = [None] + list(model.layers) + [None]
            cur_x = x
            prev_blk = None
            with torch.no_grad():
                for blk in model.layers:
                    if prev_blk is not None and ring.is_peer_block(prev_blk):
                        ring.exit_block(prev_blk)
                    queue.pop(0)
                    nxt = queue[1] if len(queue) > 1 else None
                    if ring.is_peer_block(blk):
                        ring.enter_block(blk, next_block=nxt)
                        assert hasattr(blk.fc1, "_peer_prefetched")
                    cur_x = blk(cur_x)
                    prev_blk = blk
                if prev_blk is not None and ring.is_peer_block(prev_blk):
                    ring.exit_block(prev_blk)
            torch.testing.assert_close(cur_x, ref_out, rtol=0, atol=0)
            for blk in overflow:
                assert not hasattr(blk.fc1, "_peer_prefetched")
    finally:
        ring.release()


# ---------------------------------------------------------------------------
# 4. park_module_on_peer: static LoRA baking, extra params, AsymW4A8 decode_lut,
#    file-backed meta tensor, restore_peer_backups & partially_unload_device
# ---------------------------------------------------------------------------


def test_park_module_on_peer_static_lora_baking_and_cleanup():
    cpu = torch.device("cpu")
    g = torch.Generator(device="cpu").manual_seed(1234)

    class ToyLayer(comfy.ops.manual_cast.Linear):
        def __init__(self, in_f: int, out_f: int):
            super().__init__(in_f, out_f, bias=True)
            self.input_scale = nn.Parameter(torch.tensor(0.25), requires_grad=False)
            self.pre_quant_scale = nn.Parameter(torch.ones(in_f), requires_grad=False)

    class TwoLayerModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.l0 = ToyLayer(64, 64)
            self.l1 = ToyLayer(64, 64)
            with torch.no_grad():
                for layer in (self.l0, self.l1):
                    layer.weight.copy_(torch.randn(64, 64, generator=g) * 0.1)
                    layer.bias.copy_(torch.randn(64, generator=g) * 0.01)

    model = TwoLayerModel()
    orig_w1 = model.l1.weight.detach().clone()
    orig_b1 = model.l1.bias.detach().clone()

    # Build a real LoRAAdapter patch on l1.weight
    up = torch.randn(64, 8, generator=g) * 0.05
    down = torch.randn(8, 64, generator=g) * 0.05
    alpha = torch.tensor(8.0)
    lora_adapter = LoRAAdapter(set(), (up, down, alpha, None, None, None))

    # Reference model with standard patch_weight_to_device
    ref_model = TwoLayerModel()
    ref_model.load_state_dict(model.state_dict())
    ref_patcher = ModelPatcher(ref_model, cpu, cpu)
    ref_patcher.add_patches({"l1.weight": lora_adapter}, strength_patch=0.75)
    ref_patcher.patch_weight_to_device("l1.weight", device_to=cpu)

    # Target model parked via park_module_on_peer with static LoRA baking
    patcher = ModelPatcher(model, cpu, cpu)
    patcher.add_patches({"l1.weight": lora_adapter}, strength_patch=0.75)

    # Attach stale VBAR handle & LowVramPatch to verify park_module_on_peer cleans them
    model.l1._v = ("stale_vbar", 0, 128)
    model.l1._v_block = ("stale_vbar", 0, 128)
    model.l1.weight_lowvram_function = comfy.model_patcher.LowVramPatch("l1.weight", patcher.patches)
    model.l1.weight_function = [comfy.model_patcher.LowVramPatch("l1.weight", patcher.patches)]

    params_l1 = dict(model.l1.named_parameters(recurse=False))
    parked_bytes = park_module_on_peer(
        patcher,
        "l1",
        model.l1,
        params_l1,
        peer_device=cpu,
        compute_device=cpu,
    )

    expected_bytes = orig_w1.nbytes + orig_b1.nbytes
    assert parked_bytes == expected_bytes
    assert not hasattr(model.l1, "_v")
    assert not hasattr(model.l1, "_v_block")
    assert model.l1._peer_source_device == cpu
    assert model.l1.comfy_cast_weights is True
    # Zero LowVramPatch overhead at runtime!
    assert getattr(model.l1, "weight_lowvram_function", None) is None
    assert model.l1.weight_function == []
    # Extra params NOT backed up in peer_backup (kept on compute_device)
    assert "l1.input_scale" not in patcher.peer_backup
    assert "l1.pre_quant_scale" not in patcher.peer_backup
    assert "l1.weight" in patcher.peer_backup
    assert "l1.bias" in patcher.peer_backup
    # Original weight in peer_backup is completely unmutated!
    torch.testing.assert_close(patcher.peer_backup["l1.weight"][0], orig_w1, rtol=0, atol=0)
    assert model.model_loaded_weight_memory_per_device[cpu] == expected_bytes

    # Bit-exact forward parity vs standard patched reference!
    x = torch.randn(4, 64, generator=g)
    with torch.no_grad():
        y_ref = ref_model.l1(x)
        y_parked = model.l1(x)
    torch.testing.assert_close(y_parked, y_ref, rtol=0, atol=0)

    # Restore via partially_unload_device -> zero leaked peer tensors & zero peer memory
    freed = patcher.partially_unload_device(cpu, expected_bytes)
    assert freed == expected_bytes
    assert patcher.peer_backup == {}
    assert not hasattr(model.l1, "_peer_source_device")
    assert not hasattr(model.l1, "_peer_prefetched")
    assert model.model_loaded_weight_memory_per_device.get(cpu, 0) == 0
    torch.testing.assert_close(model.l1.weight.detach(), orig_w1, rtol=0, atol=0)
    torch.testing.assert_close(model.l1.bias.detach(), orig_b1, rtol=0, atol=0)


def test_park_module_on_peer_asym_decode_lut_and_meta_file_slice():
    cpu = torch.device("cpu")
    g = torch.Generator(device="cpu").manual_seed(555)

    # 4a. AsymW4A8Int8Layout decode_lut cleared before parking
    mod_asym = nn.Module()
    mod_asym.lin = comfy.ops.manual_cast.Linear(256, 32, bias=False)
    asym_qdata = torch.randint(-127, 127, (32, 128), dtype=torch.int8, generator=g)
    asym_scale = torch.rand((32, 16), dtype=torch.float32, generator=g)
    asym_sch = torch.rand((32,), dtype=torch.float32, generator=g)
    fake_lut = torch.zeros((256, 16), dtype=torch.int8)
    qt_asym = QuantizedTensor(
        asym_qdata,
        "AsymW4A8Int8Layout",
        AsymW4A8Int8Layout.Params(
            scale=asym_scale,
            orig_dtype=torch.bfloat16,
            orig_shape=(32, 256),
            s_channel=asym_sch,
            group_size=16,
            convrot_groupsize=256,
            decode_lut=fake_lut,
        ),
    )
    mod_asym.lin.weight = nn.Parameter(qt_asym, requires_grad=False)
    patcher_asym = ModelPatcher(mod_asym, cpu, cpu)
    parked = park_module_on_peer(
        patcher_asym,
        "lin",
        mod_asym.lin,
        dict(mod_asym.lin.named_parameters(recurse=False)),
        peer_device=cpu,
        compute_device=cpu,
    )
    assert parked > 0
    assert mod_asym.lin.weight._params.decode_lut is None
    patcher_asym.restore_peer_backups()
    assert patcher_asym.peer_backup == {}

    # 4b. File-backed meta tensor materialized via read_tensor_file_slice_into
    src_w = torch.randn(32, 32, dtype=torch.float32, generator=g).contiguous()
    raw_bytes = src_w.numpy().tobytes()
    with tempfile.TemporaryFile() as fp:
        fp.write(b"\x00" * 64)  # non-zero offset
        offset = fp.tell()
        fp.write(raw_bytes)
        fp.flush()

        meta_w = torch.empty((32, 32), dtype=torch.float32, device="meta")
        meta_w.untyped_storage()._comfy_tensor_file_slice = comfy.memory_management.TensorFileSlice(
            file_ref=fp,
            lock=threading.Lock(),
            offset=offset,
            size=len(raw_bytes),
        )
        mod_meta = nn.Module()
        mod_meta.lin = comfy.ops.manual_cast.Linear(32, 32, bias=False)
        mod_meta.lin.weight = nn.Parameter(meta_w, requires_grad=False)
        patcher_meta = ModelPatcher(mod_meta, cpu, cpu)

        parked_meta = park_module_on_peer(
            patcher_meta,
            "lin",
            mod_meta.lin,
            dict(mod_meta.lin.named_parameters(recurse=False)),
            peer_device=cpu,
            compute_device=cpu,
        )
        assert parked_meta == len(raw_bytes)
        assert not mod_meta.lin.weight.is_meta
        torch.testing.assert_close(mod_meta.lin.weight.detach(), src_w, rtol=0, atol=0)
        assert patcher_meta.peer_backup["lin.weight"][0].is_meta

        patcher_meta.restore_peer_backups()
        assert mod_meta.lin.weight.is_meta
        assert patcher_meta.peer_backup == {}


# ---------------------------------------------------------------------------
# 5. prestage_sdnq_sidechannel, apply_vram_pool lifecycle, release_all_rings
# ---------------------------------------------------------------------------


def test_prestage_sdnq_sidechannel_and_apply_vram_pool_and_release_all_rings():
    from modules_forge import sdnq_ops

    cpu = torch.device("cpu")
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")

    # 5a. prestage_sdnq_sidechannel on attachment + module attribute
    model_sc = _HookDrivenModel(num_blocks=2, dim=64)
    patcher_sc = ModelPatcher(model_sc, cpu, cpu)
    up = torch.randn(64, 4)
    down = torch.randn(4, 64)
    sdnq_ops.attach_sidechannel_loras(patcher_sc, {"blocks.0.fc1.weight": [(up, down, 1.0)]})
    # Also attach a module-level attribute to test module scan path
    up2 = torch.randn(64, 2)
    down2 = torch.randn(2, 64)
    model_sc.blocks[1].fc1._sdnq_sidechannel_loras = [(up2, down2, 0.5)]

    staged = prestage_sdnq_sidechannel(patcher_sc, cpu)
    assert staged == (up.nbytes + down.nbytes + up2.nbytes + down2.nbytes)

    # 5b. apply_vram_pool skips cleanly when model fits on compute_device or is non-nn.Module
    dummy_non_module = types.SimpleNamespace(
        load_device=dev0,
        model=types.SimpleNamespace(diffusion_model=object()),
    )
    assert apply_vram_pool(dummy_non_module, [dev0, dev1], reserve_bytes=0) is dummy_non_module

    model_fit = _HookDrivenModel(num_blocks=3, dim=64)
    patcher_fit = ModelPatcher(model_fit, dev0, cpu)
    res_fit = apply_vram_pool(
        patcher_fit,
        [dev0, dev1],
        reserve_bytes=0,
        free_memory_fn=lambda _d: 64 * GIB,
        can_p2p_fn=lambda _a, _b: True,
    )
    assert res_fit is patcher_fit
    assert res_fit.peer_offload_plan is None

    # 5c. apply_vram_pool clones, plans, wires ON_PRE_RUN / ON_CLEANUP
    # Use CPU compute_device with symbolic peer dev1 so ring allocates real CPU slots during pre_run!
    model_hook = _HookDrivenModel(num_blocks=4, dim=64)
    patcher_hook = ModelPatcher(model_hook, cpu, cpu)
    pooled_hook = apply_vram_pool(
        patcher_hook,
        [dev1],
        reserve_bytes=0,
        free_memory_fn=lambda d: 0 if d == cpu else 64 * MIB,
        can_p2p_fn=lambda _a, _b: True,
    )
    assert pooled_hook is not patcher_hook
    assert pooled_hook.peer_offload_plan is not None
    assert len(pooled_hook.peer_offload_plan.overflow_blocks) == 4

    pooled_hook.pre_run()
    ring_hook = pooled_hook.model_options["transformer_options"].get("prefetch_peer_pool")
    assert isinstance(ring_hook, PeerPrefetchRing)
    assert ring_hook.allocated
    assert pooled_hook._vram_pool_runtime[1] is not None  # PeerBlockPrefetchController attached!
    assert pooled_hook._vram_pool_runtime[1].attached

    pooled_hook.cleanup()
    assert "prefetch_peer_pool" not in pooled_hook.model_options["transformer_options"]
    assert not ring_hook.allocated
    assert pooled_hook._vram_pool_runtime is None

    # 5d. Model WITH make_prefetch_queue forwarding transformer_options skips PeerBlockPrefetchController
    model_pq = _PrefetchQueueModel(num_blocks=3, dim=64)
    patcher_pq = ModelPatcher(model_pq, cpu, cpu)
    pooled_pq = apply_vram_pool(
        patcher_pq,
        [dev1],
        reserve_bytes=0,
        free_memory_fn=lambda d: 0 if d == cpu else 64 * MIB,
        can_p2p_fn=lambda _a, _b: True,
    )
    pooled_pq.pre_run()
    ring_pq = pooled_pq.model_options["transformer_options"].get("prefetch_peer_pool")
    assert isinstance(ring_pq, PeerPrefetchRing)
    assert ring_pq.allocated
    assert pooled_pq._vram_pool_runtime[1] is None  # uses make_prefetch_queue with transformer_options

    # 5d-bis. Text-Encoder-style model passing a literal dict to make_prefetch_queue (without
    # forwarding transformer_options) MUST still attach PeerBlockPrefetchController!
    class _LiteralDictPrefetchTE(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_ManualCastBlock(64, seed=300 + i) for i in range(2)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q = comfy.model_prefetch.make_prefetch_queue(
                list(self.layers), x.device, {"prefetch_dynamic_vbars": True}
            )
            for blk in self.layers:
                comfy.model_prefetch.prefetch_queue_pop(q, x.device, blk, x.dtype)
                x = blk(x)
            comfy.model_prefetch.prefetch_queue_pop(q, x.device, None)
            return x

    model_te_lit = _LiteralDictPrefetchTE()
    patcher_te_lit = ModelPatcher(model_te_lit, cpu, cpu)
    pooled_te_lit = apply_vram_pool(
        patcher_te_lit,
        [dev1],
        reserve_bytes=0,
        free_memory_fn=lambda d: 0 if d == cpu else 64 * MIB,
        can_p2p_fn=lambda _a, _b: True,
    )
    pooled_te_lit.pre_run()
    assert pooled_te_lit._vram_pool_runtime[1] is not None
    assert pooled_te_lit._vram_pool_runtime[1].attached
    pooled_te_lit.cleanup()

    # 5e. release_all_rings() frees every allocated ring cleanly (including leftover _peer_prefetched)
    pooled_hook.pre_run()
    ring_hook_2 = pooled_hook.model_options["transformer_options"]["prefetch_peer_pool"]
    ring_hook_2.enter_block(model_hook.blocks[0], next_block=model_hook.blocks[1])
    assert hasattr(model_hook.blocks[0].fc1, "_peer_prefetched")
    assert ring_hook_2.allocated and ring_pq.allocated

    release_all_rings()
    assert not ring_hook_2.allocated
    assert not ring_pq.allocated
    assert len(ring_hook_2.slots) == 0
    assert len(ring_pq.slots) == 0
    assert not hasattr(model_hook.blocks[0].fc1, "_peer_prefetched")

    pooled_hook.cleanup()
    pooled_pq.cleanup()


def test_cast_to_empty_quantized_like_on_device_avoids_params_clone():
    """Verify cast_to allocates empty QuantizedTensor fields on target device without qt._params.clone()."""
    from unittest.mock import patch
    import comfy.model_management as mm
    from modules_forge import comfy_multigpu_patcher

    cpu = torch.device("cpu")
    target_dev = torch.device("meta")
    g = torch.Generator(device="cpu").manual_seed(777)

    qdata = torch.randint(-127, 127, (32, 128), dtype=torch.int8, generator=g)
    s_rel = torch.rand((32, 16), dtype=torch.float32, generator=g)
    s_ch = torch.rand((32,), dtype=torch.float32, generator=g)
    corr = torch.randn((16, 32), dtype=torch.float32, generator=g)
    fake_lut = torch.zeros((256, 16), dtype=torch.int8)
    qt = QuantizedTensor(
        qdata,
        "AsymW4A8Int8Layout",
        AsymW4A8Int8Layout.Params(
            scale=s_rel,
            orig_dtype=torch.bfloat16,
            orig_shape=(32, 256),
            s_channel=s_ch,
            correction=corr,
            group_size=16,
            convrot_groupsize=256,
            decode_lut=fake_lut,
        ),
    )

    with patch.object(type(qt._params), "clone", side_effect=AssertionError("qt._params.clone() must NOT be called")):
        dst = comfy_multigpu_patcher.empty_quantized_like_on_device(qt, dtype=torch.float32, device=target_dev)
        assert isinstance(dst, QuantizedTensor)
        assert dst._layout_cls == "AsymW4A8Int8Layout"
        assert dst._qdata.device == target_dev and dst._qdata.shape == qdata.shape and dst._qdata.dtype == qdata.dtype
        assert dst._params.scale.device == target_dev and dst._params.scale.shape == s_rel.shape
        assert dst._params.s_channel.device == target_dev and dst._params.s_channel.shape == s_ch.shape
        assert dst._params.correction.device == target_dev and dst._params.correction.shape == corr.shape
        assert dst._params.decode_lut is None
        assert dst._params.orig_dtype == torch.float32

        # Exercise cast_to cross-device path (force weight.device != target via CPU copy with patched empty_like)
        dst_cpu = comfy_multigpu_patcher.empty_quantized_like_on_device(qt, dtype=torch.float32, device=cpu)
        assert dst_cpu._params.decode_lut is None
        # Clear source decode_lut for clean cpu->cpu value copy check (no CUDA .to() needed)
        qt_nolut = QuantizedTensor(
            qdata,
            "AsymW4A8Int8Layout",
            AsymW4A8Int8Layout.Params(
                scale=s_rel,
                orig_dtype=torch.bfloat16,
                orig_shape=(32, 256),
                s_channel=s_ch,
                correction=corr,
                group_size=16,
                convrot_groupsize=256,
                decode_lut=None,
            ),
        )
        dst_cpu.copy_(qt_nolut, non_blocking=False)
        torch.testing.assert_close(dst_cpu._qdata, qdata, rtol=0, atol=0)
        torch.testing.assert_close(dst_cpu._params.scale, s_rel, rtol=0, atol=0)
        torch.testing.assert_close(dst_cpu._params.s_channel, s_ch, rtol=0, atol=0)
        torch.testing.assert_close(dst_cpu._params.correction, corr, rtol=0, atol=0)

        # Also exercise mm.cast_to directly with fake distinct device equality check
        orig_empty_like = torch.empty_like
        with patch.object(
            torch,
            "empty_like",
            side_effect=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("torch.empty_like must NOT be called for QuantizedTensor"))
            if isinstance(a[0], QuantizedTensor) else orig_empty_like(*a, **kw),
        ):
            out_meta = mm.cast_to(qt_nolut, dtype=torch.float32, device=target_dev)
            assert isinstance(out_meta, QuantizedTensor) and out_meta._qdata.device == target_dev


def test_tp_rank_module_minimax_h3_strips_positional_wrapper():
    """Verify _TPRankModule.forward strips WrappersMP.DIFFUSION_MODEL from positional args[3] for minimax_h3 AV."""
    from comfy.patcher_extension import WrappersMP
    from modules_forge import tp_sharding

    seen = {}

    class _FakeAVShard(nn.Module):
        audio_latents_dim = 8

        def forward(self, x, timestep, context, transformer_options=None):
            seen["topts"] = transformer_options
            return x

    rm = tp_sharding._TPRankModule(_FakeAVShard(), "minimax_h3")
    orig_topts = {
        "wrappers": {
            WrappersMP.DIFFUSION_MODEL: {"easycache": [lambda *a, **k: None]},
            "other_key": [123],
        },
        "keep": True,
    }
    rm(torch.zeros(1), torch.tensor([1.0]), torch.zeros(1), orig_topts)
    assert "wrappers" in seen["topts"]
    assert WrappersMP.DIFFUSION_MODEL not in seen["topts"]["wrappers"]
    assert seen["topts"]["wrappers"]["other_key"] == [123]
    assert seen["topts"]["keep"] is True
    # Original caller dict must NOT be mutated
    assert WrappersMP.DIFFUSION_MODEL in orig_topts["wrappers"]


def test_control_lora_pre_run_sharded_vs_unsharded():
    """Verify ControlLora.pre_run takes upstream fast path on unsharded base and manual_cast+selective move on sharded base."""
    from unittest.mock import patch
    import comfy.cldm.cldm
    import comfy.controlnet as cn
    import comfy.model_management as mm
    import comfy.ops
    from modules_forge import comfy_multigpu_patcher

    comfy_multigpu_patcher.install()

    class _FakeControlNet(nn.Module):
        def __init__(self, *, operations, dtype, hint_channels, **_kwargs):
            super().__init__()
            self.ops_cls = operations
            self.init_dtype = dtype
            self.hint_channels = hint_channels
            self.proj = operations.Linear(4, 4, bias=False, dtype=dtype)
            self.plain_param = nn.Parameter(torch.zeros(4, dtype=dtype))
            self.input_hint_block = nn.ModuleList([operations.Linear(hint_channels, 4, bias=False, dtype=dtype)])

    class _FakeDiffusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 4, bias=False)
            self.plain_param = nn.Parameter(torch.ones(4, dtype=torch.float32) * 3.0)

    def _make_model(patcher_obj, manual_cast_dtype=None):
        dm = _FakeDiffusion()
        return types.SimpleNamespace(
            model_config=types.SimpleNamespace(unet_config={"out_channels": 4}),
            model_sampling=object(),
            manual_cast_dtype=manual_cast_dtype,
            get_dtype=lambda: torch.float32,
            diffusion_model=dm,
            current_patcher=patcher_obj,
        )

    control_weights = {
        "input_hint_block.0.weight": torch.full((4, 3), 2.0, dtype=torch.float32),
        "lora_controlnet": torch.zeros(1),
    }

    with (
        patch.object(comfy.cldm.cldm, "ControlNet", _FakeControlNet),
        patch.object(mm, "get_torch_device", return_value=torch.device("cpu")),
    ):
        # 1. Unsharded base on default device (cpu) with manual_cast_dtype=None -> disable_weight_init fast path
        unsharded_patcher = types.SimpleNamespace(shard_plan=None, load_device=torch.device("cpu"))
        model_unsharded = _make_model(unsharded_patcher, manual_cast_dtype=None)
        cl_plain = cn.ControlLora(control_weights)
        cl_plain.pre_run(model_unsharded, lambda p: p)
        assert issubclass(cl_plain.control_model.ops_cls, comfy.ops.disable_weight_init)
        assert not issubclass(cl_plain.control_model.ops_cls, comfy.ops.manual_cast)
        assert cl_plain.control_model.hint_channels == 3
        torch.testing.assert_close(cl_plain.control_model.proj.weight, model_unsharded.diffusion_model.proj.weight)
        torch.testing.assert_close(cl_plain.control_model.input_hint_block[0].weight, control_weights["input_hint_block.0.weight"])

        # 2. Sharded base (shard_plan set) with manual_cast_dtype=None -> manual_cast ops selected, dtype preserved
        sharded_patcher = types.SimpleNamespace(shard_plan=types.SimpleNamespace(stage_devices=[]), load_device=torch.device("cpu"))
        model_sharded = _make_model(sharded_patcher, manual_cast_dtype=None)
        cl_sharded = cn.ControlLora(control_weights)
        cl_sharded.pre_run(model_sharded, lambda p: p)
        assert issubclass(cl_sharded.control_model.ops_cls, comfy.ops.manual_cast)
        assert cl_sharded.control_model.init_dtype == torch.float32

        # 3. Cross-device sharded base (base weights on cpu, target_device=meta):
        #    CastWeightBiasOp owner keeps source weight on cpu; non-CastWeightBiasOp moves to target_device (meta).
        cross_patcher = types.SimpleNamespace(shard_plan=types.SimpleNamespace(stage_devices=[]), load_device=torch.device("meta"))
        model_cross = _make_model(cross_patcher, manual_cast_dtype=None)
        cl_cross = cn.ControlLora(control_weights)
        cl_cross.pre_run(model_cross, lambda p: p)
        assert issubclass(cl_cross.control_model.ops_cls, comfy.ops.manual_cast)
        assert cl_cross.control_model.proj.weight.device == torch.device("cpu")
        assert cl_cross.control_model.plain_param.device == torch.device("meta")
        assert cl_cross.control_model.input_hint_block[0].weight.device == torch.device("meta")


def _run_all() -> None:
    tests = [
        test_discover_ordered_blocks_architectures,
        test_planner_proportional_asymmetric_32_16_16_and_96_32,
        test_planner_p2p_tier_preference_cpu_spill_and_p2p_only,
        test_planner_tiny_module_pinning_and_active_devices_eviction,
        test_peer_prefetch_ring_views_plain_fp8_int8_convrot_sdnq_gguf_asym,
        test_peer_block_prefetch_controller_forward_parity_and_lookahead,
        test_make_prefetch_queue_path_forward_parity,
        test_park_module_on_peer_static_lora_baking_and_cleanup,
        test_park_module_on_peer_asym_decode_lut_and_meta_file_slice,
        test_prestage_sdnq_sidechannel_and_apply_vram_pool_and_release_all_rings,
        test_cast_to_empty_quantized_like_on_device_avoids_params_clone,
        test_tp_rank_module_minimax_h3_strips_positional_wrapper,
        test_control_lora_pre_run_sharded_vs_unsharded,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)} TIER 1 VRAM POOL TESTS PASSED")


if __name__ == "__main__":
    _run_all()
