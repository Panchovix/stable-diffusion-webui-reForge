"""End-to-End CPU-only MultiGPU VRAM Aggregation Parity Suite (Tiers 1, 2, 3 & Lifecycle).

Strictly zero live GPU queries (`CUDA_VISIBLE_DEVICES=""`, `comfy.cli_args.args.cpu = True`,
asserts `not torch.cuda.is_initialized()`). Runnable both via pytest (Python 3.14) and
directly via `python -B test/test_multigpu_e2e_diffusion.py` (Python 3.12).

Covers:
1. Tier 1 Virtual VRAM Pool (`PeerPrefetchRing` 2-slot ping-pong + `PeerBlockPrefetchController`
   + `park_module_on_peer` static LoRA baking + quantized weights `TensorCoreFP8Layout` FP8
   and `TensorWiseINT8Layout(convrot=True)` `int8_convrot`) on real miniature `MOSSImage`,
   `Flux`, and `UNetModel` (SDXL).
2. Tier 2 Pipeline Parallelism (`PPExecutor` + real `comfy.samplers._calc_cond_batch_pp` 1F1B
   across `M=1, 2, 4` + EasyCache, ForecastCache, and Spectrum main-thread cache gates) on
   real miniature `Flux` and `UNetModel` (SDXL).
3. Tier 3 Single-Process Tensor Parallelism (`TPModelWrapper` multi-thread lockstep via
   `TPThreadCPUComm` in symmetric `K=2` and asymmetric `2:1` / `3:1` splits) across ALL 9
   real miniature Diffusion DiT classes (`MOSSImage`, `Flux` Double+Single incl. Flux.2
   `mlp_silu_act`/`global_modulation`, `Flux3`, `QwenImageTransformer2DModel`,
   `QwenImage21Transformer2DModel`, `SingleStreamDiT` Krea 2, `MiniTrainDIT` Anima,
   `WanModel`, `LTXAVModel` & `LTXVModel`), plus `UNetModel` (SDXL) reject/downgrade,
   quantized `int8_convrot` & GGUF `Q8_0` + LoRA/DoRA/SDNQ side-channel parity, and ALL 4
   real standalone LLM TE classes (`Llama2_`, `Qwen35Transformer`, `Gemma4Transformer`,
   `MuseGlimmerModel`) in both forward and `.generate()` autoregressive decode!
4. Non-destructive mode switching lifecycle (`Tier 3 -> Tier 2 -> Tier 1 -> Off`) on the
   EXACT SAME loaded `ModelPatcher` without weight corruption.
"""

from __future__ import annotations

import concurrent.futures
import copy
import os
import sys
import types
import uuid
from unittest.mock import patch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _ensure_cpu_comfy_args() -> None:
    import comfy.cli_args

    comfy.cli_args.args.cpu = True


_ensure_cpu_comfy_args()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import comfy.lora  # noqa: E402
import comfy.model_management  # noqa: E402
import comfy.model_prefetch  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.patcher_extension  # noqa: E402
import comfy.samplers  # noqa: E402
from comfy.model_patcher import ModelPatcher  # noqa: E402
from comfy.quant_ops import (  # noqa: E402
    QuantizedTensor,
    TensorCoreFP8Layout,
    TensorWiseINT8Layout,
)
from comfy.weight_adapter.lora import LoRAAdapter  # noqa: E402
from modules_forge import (  # noqa: E402
    multigpu,
    pipeline_parallel,
    tp_comm,
    tp_sharding,
    tp_slicer,
    vram_pool,
)

OPS = comfy.ops.disable_weight_init
GIB = 1024 ** 3


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _init_weights(mod: nn.Module, seed: int = 1234) -> None:
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, param in mod.named_parameters():
            if not param.is_floating_point():
                continue
            low = name.lower()
            if "a_log" in low:
                param.copy_(torch.randn(param.shape, generator=g) * 0.1 - 1.0)
            elif "dt_bias" in low:
                param.copy_(torch.randn(param.shape, generator=g) * 0.1)
            elif "norm" in low and param.ndim == 1 and "bias" not in low:
                param.copy_(torch.ones(param.shape) + torch.randn(param.shape, generator=g) * 0.05)
            elif "bias" in low:
                param.copy_(torch.randn(param.shape, generator=g) * 0.02)
            else:
                param.copy_(torch.randn(param.shape, generator=g) * 0.05)
        for name, buf in mod.named_buffers():
            if "layer_scalar" in name.lower():
                buf.fill_(0.95)


def _snapshot_params(mod: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in mod.named_parameters()}


def _assert_params_unchanged(mod: nn.Module, snap: dict[str, torch.Tensor], label: str) -> None:
    cur = dict(mod.named_parameters())
    assert set(cur.keys()) == set(snap.keys()), f"{label}: param keys changed"
    for k, old in snap.items():
        assert torch.equal(cur[k].detach(), old), f"{label}: parameter {k} was mutated!"


def _ptr_in_slot(tensor: torch.Tensor, slot: torch.Tensor) -> bool:
    base = slot.data_ptr()
    end = base + slot.numel() * slot.element_size()
    ptr = tensor.data_ptr()
    size = tensor.numel() * tensor.element_size()
    return base <= ptr and (ptr + size) <= end


class _MiniModelSampling:
    """Minimal linear-sigma model_sampling compatible with BaseModel, EasyCache, and ForecastCache."""

    def calculate_input(self, sigma: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return noise.clone()

    def calculate_denoised(self, sigma: torch.Tensor, model_output: torch.Tensor, model_input: torch.Tensor) -> torch.Tensor:
        s = sigma.reshape(sigma.shape[:1] + (1,) * (model_output.ndim - 1))
        return model_input - s * model_output

    def timestep(self, sigma: torch.Tensor) -> torch.Tensor:
        return sigma

    def percent_to_sigma(self, percent: float) -> float:
        return max(0.0, min(1.0, 1.0 - float(percent)))


class _MiniBaseModel(nn.Module):
    """Lightweight BaseModel-compatible container supporting calc_cond_batch / _calc_cond_batch_pp."""

    def __init__(self, diffusion_model: nn.Module, latent_channels: int = 4):
        super().__init__()
        self.diffusion_model = diffusion_model
        self.model_config = types.SimpleNamespace(unet_config={})
        self.latent_format = types.SimpleNamespace(latent_channels=latent_channels)
        self.model_sampling = _MiniModelSampling()
        self.current_patcher = None
        self.memory_usage_factor = 1.0
        self.device = torch.device("cpu")
        self.manual_cast_dtype = None

    def get_dtype(self) -> torch.dtype:
        return torch.float32

    def get_dtype_inference(self) -> torch.dtype:
        return torch.float32

    def process_timestep(self, timestep, **kwargs):
        return timestep

    def memory_required(self, input_shape, cond_shapes={}) -> int:
        return 1024

    def extra_conds_shapes(self, **kwargs):
        return {}

    def extra_conds(self, **kwargs):
        out = {}
        if "c_crossattn" in kwargs:
            out["c_crossattn"] = comfy.conds.CONDRegular(kwargs["c_crossattn"])
        if "y" in kwargs:
            out["y"] = comfy.conds.CONDRegular(kwargs["y"])
        return out

    def apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
        return comfy.patcher_extension.WrapperExecutor.new_class_executor(
            self._apply_model,
            self,
            comfy.patcher_extension.get_all_wrappers(comfy.patcher_extension.WrappersMP.APPLY_MODEL, transformer_options),
        ).execute(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)

    def _apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
        sigma = t
        xc = self.model_sampling.calculate_input(sigma, x)
        t_proc = self.model_sampling.timestep(t).float()
        extra = dict(kwargs)
        if c_crossattn is not None:
            extra["context"] = c_crossattn
        if control is not None:
            extra["control"] = control
        model_output = self.diffusion_model(xc, t_proc, transformer_options=transformer_options, **extra).float()
        return self.model_sampling.calculate_denoised(sigma, model_output, x)


def _make_patcher(dm: nn.Module, patches: dict | None = None, latent_channels: int = 4) -> ModelPatcher:
    container = _MiniBaseModel(dm, latent_channels=latent_channels)
    patcher = ModelPatcher(container, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    container.current_patcher = patcher
    if patches:
        patcher.patches.update(patches)
    return patcher


class _FakeModelState:
    def __init__(self):
        self.metadata = {}

    def load(self, model, device):
        for mod in model.modules():
            for pname, p in list(mod._parameters.items()):
                if p is not None and p.is_meta:
                    mod._parameters[pname] = nn.Parameter(
                        torch.zeros(p.shape, dtype=p.dtype, device=device), requires_grad=False
                    )
            for bname, b in list(mod._buffers.items()):
                if b is not None and b.is_meta:
                    mod._buffers[bname] = torch.zeros(b.shape, dtype=b.dtype, device=device)
        return model


class _FakeCLIP:
    def __init__(self, cond_stage_model: nn.Module, patcher: ModelPatcher | None = None):
        self.cond_stage_model = cond_stage_model
        cpu = torch.device("cpu")
        self.patcher = patcher if patcher is not None else ModelPatcher(cond_stage_model, load_device=cpu, offload_device=cpu)

    def clone(self, disable_dynamic: bool = False) -> "_FakeCLIP":
        return _FakeCLIP(self.cond_stage_model, self.patcher.clone(disable_dynamic=disable_dynamic))


def _count_all_reduces(fn):
    orig = tp_comm.tp_all_reduce
    count = [0]

    def _wrapped(x, group_id, rank):
        count[0] += 1
        return orig(x, group_id, rank)

    with patch.object(tp_comm, "tp_all_reduce", side_effect=_wrapped):
        out = fn()
    return out, count[0]


# ---------------------------------------------------------------------------
# 1. Tier 1 Virtual VRAM Pool E2E Parity (2-Slot Ping-Pong, Baked LoRA, FP8 & int8_convrot)
# ---------------------------------------------------------------------------


def test_tier1_virtual_vram_ring_baked_lora_and_quantized_parity() -> None:
    from comfy.ldm.flux.model import Flux
    from comfy.ldm.modules.diffusionmodules.openaimodel import UNetModel
    from comfy.ldm.moss_image.model import MOSSImage

    cpu = torch.device("cpu")
    g = torch.Generator(device="cpu").manual_seed(101)

    # 1a. Real MOSSImage (make_prefetch_queue path) with Tier 1 2-slot ping-pong ring + baked static LoRA
    moss = MOSSImage(
        dim=64, ffn_dim=128, num_heads=4, num_layers=4, text_dim=32, latent_channels=8,
        fused_qkv=False, dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast,
    )
    _init_weights(moss, seed=102)
    moss.eval()

    x_m = torch.randn(1, 8, 2, 2, generator=g)
    t_m = torch.tensor([0.5])
    ctx_m = torch.randn(1, 5, 32, generator=g)

    # Attach a static LoRA on layers.2.proj.o and layers.3.proj.ffn_down (both peer-parked!)
    lora_o = LoRAAdapter(set(), (torch.randn(64, 4, generator=g) * 0.05, torch.randn(4, 64, generator=g) * 0.05, 4.0, None, None, None))
    lora_ff = LoRAAdapter(set(), (torch.randn(64, 4, generator=g) * 0.05, torch.randn(4, 128, generator=g) * 0.05, 4.0, None, None, None))
    patches = {
        "diffusion_model.layers.2.proj.o.weight": [(0.8, lora_o, 1.0, None, None)],
        "diffusion_model.layers.3.proj.ffn_down.weight": [(0.7, lora_ff, 1.0, None, None)],
    }

    # Monolithic patched reference on deepcopy
    moss_ref = copy.deepcopy(moss)
    with torch.no_grad():
        for k, mod in (
            ("diffusion_model.layers.2.proj.o.weight", moss_ref.layers[2].proj["o"]),
            ("diffusion_model.layers.3.proj.ffn_down.weight", moss_ref.layers[3].proj["ffn_down"]),
        ):
            mod.weight.copy_(comfy.lora.calculate_weight(patches[k], mod.weight.clone(), k))
        ref_moss_out = moss_ref(x_m, t_m, ctx_m)

    moss_snap = _snapshot_params(moss)
    patcher_m = _make_patcher(moss, patches=patches, latent_channels=8)
    overflow_m = [moss.layers[2], moss.layers[3]]
    for blk_idx in (2, 3):
        blk = moss.layers[blk_idx]
        for sub_name, sub_mod in blk.named_modules():
            if isinstance(sub_mod, nn.Linear):
                full_name = f"diffusion_model.layers.{blk_idx}.{sub_name}"
                pdict = {p: v for p, v in sub_mod._parameters.items() if v is not None}
                vram_pool.park_module_on_peer(patcher_m, full_name, sub_mod, pdict, cpu, cpu)
                # Static LoRA baked into parked weight -> zero LowVramPatch at runtime!
                assert len(getattr(sub_mod, "weight_function", [])) == 0

    plan_m = vram_pool.PeerOffloadPlan(
        compute_device=cpu,
        pool_devices=[cpu],
        primary_budget_bytes=0,
        block_device_map={b: cpu for b in overflow_m},
        module_device_map={},
        overflow_blocks=overflow_m,
        device_bytes={cpu: 1024 * 1024},
        ring_slot_bytes=0,
    )
    ring_m = vram_pool.PeerPrefetchRing(plan_m, compute_device=cpu)
    ring_m.allocate()
    entered_m: list[nn.Module] = []
    exited_m: list[nn.Module] = []
    orig_enter_m = ring_m.enter_block
    orig_exit_m = ring_m.exit_block

    def _spy_enter(block, next_block=None):
        entered_m.append(block)
        return orig_enter_m(block, next_block=next_block)

    def _spy_exit(block):
        exited_m.append(block)
        return orig_exit_m(block)

    ring_m.enter_block = _spy_enter
    ring_m.exit_block = _spy_exit
    try:
        # Exercise the real `make_prefetch_queue` Tier 1 path (no PeerBlockPrefetchController hooks!)
        with torch.no_grad():
            t1_moss_out = moss(x_m, t_m, ctx_m, transformer_options={"prefetch_peer_pool": ring_m})
        assert entered_m == overflow_m, f"make_prefetch_queue did not enter overflow blocks: {entered_m}"
        assert exited_m == overflow_m, f"make_prefetch_queue did not exit overflow blocks: {exited_m}"
        torch.testing.assert_close(t1_moss_out, ref_moss_out, rtol=1e-4, atol=1e-4)
    finally:
        ring_m.release()
        patcher_m.restore_peer_backups()
    _assert_params_unchanged(moss, moss_snap, "Tier1 MOSSImage restore_peer_backups")

    # 1b. Real Flux (hook-driven PeerBlockPrefetchController) + real FP8 & int8_convrot quantized blocks!
    flux = Flux(
        in_channels=4, out_channels=4, vec_in_dim=16, context_in_dim=32, hidden_size=256,
        mlp_ratio=1.0, num_heads=4, depth=2, depth_single_blocks=2, axes_dim=[16, 24, 24],
        theta=10000, patch_size=2, qkv_bias=True, guidance_embed=False, txt_ids_dims=[],
        dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast,
    )
    _init_weights(flux, seed=103)
    # Quantize double_blocks[1].img_attn.proj to FP8 and single_blocks[1].linear2 to int8_convrot (K=512 % 256 == 0)!
    with torch.no_grad():
        fp8_w = QuantizedTensor.from_float(flux.double_blocks[1].img_attn.proj.weight.detach().clone(), "TensorCoreFP8Layout")
        flux.double_blocks[1].img_attn.proj.weight = nn.Parameter(fp8_w, requires_grad=False)

        lin2_shape = tuple(flux.single_blocks[1].linear2.weight.shape)  # (256, 512)
        qdata_i8 = torch.randint(-100, 100, lin2_shape, dtype=torch.int8, generator=g)
        scale_i8 = torch.rand((lin2_shape[0], 1), dtype=torch.float32, generator=g) * 0.002 + 1e-4
        qt_i8 = QuantizedTensor(
            qdata_i8,
            "TensorWiseINT8Layout",
            TensorWiseINT8Layout.Params(
                scale=scale_i8,
                orig_dtype=torch.float32,
                orig_shape=lin2_shape,
                convrot=True,
                convrot_groupsize=256,
            ),
        )
        flux.single_blocks[1].linear2.weight = nn.Parameter(qt_i8, requires_grad=False)
    flux.eval()

    x_f = torch.randn(1, 4, 4, 4, generator=g)
    t_f = torch.tensor([0.5])
    ctx_f = torch.randn(1, 4, 32, generator=g)
    y_f = torch.randn(1, 16, generator=g)

    with torch.no_grad():
        ref_flux_out = flux(x_f, t_f, ctx_f, y=y_f)

    # Mark overflow blocks [double_blocks[1], single_blocks[0], single_blocks[1]] as peer-parked and stream via 2-slot ring!
    overflow_f = [flux.double_blocks[1], flux.single_blocks[0], flux.single_blocks[1]]
    for blk in overflow_f:
        for sub in blk.modules():
            if isinstance(sub, nn.Linear):
                sub._peer_source_device = cpu

    plan_f = vram_pool.PeerOffloadPlan(
        compute_device=cpu,
        pool_devices=[cpu],
        primary_budget_bytes=0,
        block_device_map={b: cpu for b in overflow_f},
        module_device_map={},
        overflow_blocks=overflow_f,
        device_bytes={cpu: 4 * 1024 * 1024},
        ring_slot_bytes=0,
    )
    ring_f = vram_pool.PeerPrefetchRing(plan_f, compute_device=cpu)
    ring_f.allocate()

    # Verify zero-copy slot views for both FP8 and int8_convrot during 2-slot ping-pong!
    ring_f.enter_block(flux.double_blocks[1], next_block=flux.single_blocks[0])
    s_db1 = ring_f._inflight[id(flux.double_blocks[1])]
    s_sb0 = ring_f._inflight[id(flux.single_blocks[0])]
    assert s_db1 != s_sb0
    fp8_view, _ = flux.double_blocks[1].img_attn.proj._peer_prefetched
    assert isinstance(fp8_view, QuantizedTensor) and _ptr_in_slot(fp8_view._qdata, ring_f.slots[s_db1])
    ring_f.exit_block(flux.double_blocks[1])
    ring_f.enter_block(flux.single_blocks[0], next_block=flux.single_blocks[1])
    ring_f.exit_block(flux.single_blocks[0])
    ring_f.enter_block(flux.single_blocks[1], next_block=None)
    s_sb1 = ring_f._inflight[id(flux.single_blocks[1])]
    i8_view, _ = flux.single_blocks[1].linear2._peer_prefetched
    assert isinstance(i8_view, QuantizedTensor) and i8_view._params.convrot is True
    assert _ptr_in_slot(i8_view._qdata, ring_f.slots[s_sb1])
    ring_f.exit_block(flux.single_blocks[1])

    ctrl_f = vram_pool.PeerBlockPrefetchController(ring_f)
    ctrl_f.attach()
    try:
        with torch.no_grad():
            t1_flux_out = flux(x_f, t_f, ctx_f, y=y_f)
        torch.testing.assert_close(t1_flux_out, ref_flux_out, rtol=1e-4, atol=1e-4)
    finally:
        ctrl_f.detach()
        ring_f.release()
        for blk in overflow_f:
            for sub in blk.modules():
                sub.__dict__.pop("_peer_source_device", None)

    # 1c. Real UNetModel (SDXL) through Tier 1 hook-driven ring
    unet = UNetModel(
        image_size=16, in_channels=4, model_channels=32, out_channels=4,
        num_res_blocks=[1, 1], dropout=0.0, channel_mult=(1, 2), conv_resample=True,
        dims=2, num_classes=None, num_heads=2, num_head_channels=16,
        use_spatial_transformer=True, transformer_depth=[0, 1],
        transformer_depth_output=[0, 0, 1, 1], transformer_depth_middle=1,
        context_dim=32, dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast,
    )
    _init_weights(unet, seed=104)
    unet.eval()
    x_u = torch.randn(1, 4, 8, 8, generator=g)
    t_u = torch.tensor([500.0])
    c_u = torch.randn(1, 4, 32, generator=g)
    with torch.no_grad():
        ref_unet_out = unet(x_u, t_u, context=c_u)

    overflow_u = [unet.middle_block, unet.output_blocks[0], unet.output_blocks[1]]
    for blk in overflow_u:
        for sub in blk.modules():
            if isinstance(sub, (nn.Linear, nn.Conv2d)):
                sub._peer_source_device = cpu
    plan_u = vram_pool.PeerOffloadPlan(
        compute_device=cpu, pool_devices=[cpu], primary_budget_bytes=0,
        block_device_map={b: cpu for b in overflow_u}, module_device_map={},
        overflow_blocks=overflow_u, device_bytes={cpu: 1024 * 1024}, ring_slot_bytes=0,
    )
    ring_u = vram_pool.PeerPrefetchRing(plan_u, compute_device=cpu)
    ring_u.allocate()
    ctrl_u = vram_pool.PeerBlockPrefetchController(ring_u)
    ctrl_u.attach()
    try:
        with torch.no_grad():
            t1_unet_out = unet(x_u, t_u, context=c_u)
        torch.testing.assert_close(t1_unet_out, ref_unet_out, rtol=1e-4, atol=1e-4)
    finally:
        ctrl_u.detach()
        ring_u.release()
        vram_pool.release_all_rings()
        for blk in overflow_u:
            for sub in blk.modules():
                sub.__dict__.pop("_peer_source_device", None)


# ---------------------------------------------------------------------------
# 2. Tier 2 Pipeline Parallelism E2E Parity (_calc_cond_batch_pp 1F1B M=1,2,4 + Cache Gates)
# ---------------------------------------------------------------------------


def test_tier2_pp_calc_cond_batch_1f1b_and_cache_gates_parity() -> None:
    from comfy.ldm.flux.model import Flux
    from comfy.ldm.modules.diffusionmodules.openaimodel import UNetModel
    from modules_forge.comfy_recipes.easycache import (
        EasyCacheHolder,
        ForecastCacheHolder,
        easycache_calc_cond_batch_wrapper,
        easycache_forward_wrapper,
        forecast_forward_wrapper,
    )

    spec_ext = os.path.join(ROOT, "extensions-builtin", "sd_forge_spectrum")
    if spec_ext not in sys.path:
        sys.path.insert(0, spec_ext)
    from lib_spectrum.forecaster import SpectrumNode

    flux = Flux(
        in_channels=4, out_channels=4, vec_in_dim=16, context_in_dim=32, hidden_size=32,
        mlp_ratio=2.0, num_heads=2, depth=2, depth_single_blocks=2, axes_dim=[4, 6, 6],
        theta=10000, patch_size=2, qkv_bias=True, guidance_embed=False, txt_ids_dims=[],
        dtype=torch.float32, device="cpu", operations=OPS,
    )
    _init_weights(flux, seed=201)
    flux.eval()

    mono_p = _make_patcher(copy.deepcopy(flux), latent_channels=4)
    base_p = _make_patcher(flux, latent_channels=4)
    pp_p = pipeline_parallel.apply_pipeline_parallel(
        base_p,
        [torch.device("cpu"), torch.device("cpu")],
        reserve_bytes=0,
        free_memory_fn=lambda _d: 1 * GIB,
    )
    pp_exec = pp_p.model_options["pipeline_parallel_executor"]
    pp_exec.start_pool()

    g = torch.Generator(device="cpu").manual_seed(202)
    try:
        # 2a. M=1 (CFG=1, B=1), M=2 (CFG>1, B=1 -> cond + uncond), M=4 (CFG>1, B=2 -> 4 microbatches in 1F1B wave!)
        for m_label, bsz, has_uncond in (("M=1", 1, False), ("M=2", 1, True), ("M=4", 2, True)):
            x_in = torch.randn(bsz, 4, 4, 4, generator=g)
            sigma = torch.full((bsz,), 0.65)
            pos_ctx = torch.randn(bsz, 5, 32, generator=g)
            pos_y = torch.randn(bsz, 16, generator=g)
            cond_pos = [{"uuid": uuid.uuid4(), "cross_attn": pos_ctx, "model_conds": {"c_crossattn": comfy.conds.CONDRegular(pos_ctx), "y": comfy.conds.CONDRegular(pos_y)}}]
            if has_uncond:
                neg_ctx = torch.randn(bsz, 5, 32, generator=g)
                neg_y = torch.randn(bsz, 16, generator=g)
                cond_neg = [{"uuid": uuid.uuid4(), "cross_attn": neg_ctx, "model_conds": {"c_crossattn": comfy.conds.CONDRegular(neg_ctx), "y": comfy.conds.CONDRegular(neg_y)}}]
                conds = [cond_pos, cond_neg]
            else:
                conds = [cond_pos]

            with torch.no_grad():
                mono_opts = {"transformer_options": {}}
                ref_outs = comfy.samplers.calc_cond_batch(mono_p.model, conds, x_in, sigma, mono_opts)
                pp_opts = {
                    "transformer_options": {
                        "wrappers": comfy.patcher_extension.copy_nested_dicts(pp_p.wrappers),
                    },
                    "pipeline_parallel_executor": pp_exec,
                    "pipeline_parallel_plan": pp_p.shard_plan,
                    "pp_microbatch_mode": "auto",
                }
                pp_outs = comfy.samplers.calc_cond_batch(pp_p.model, conds, x_in, sigma, pp_opts)

            assert len(pp_outs) == len(ref_outs), f"{m_label}: output count mismatch"
            for r_t, p_t in zip(ref_outs, pp_outs):
                torch.testing.assert_close(p_t, r_t, rtol=1e-4, atol=1e-4)

        # 2b. EasyCache main-thread gate parity across multi-step sampling (M=2 CFG>1)
        # Force monolithic reference to run per-branch (same B=1 granularity as PP 1F1B auto split)
        # so EasyCache's `output_prev_norm` sees identical branch tensors on both paths!
        sigmas = torch.linspace(1.0, 0.1, 6)
        x_steps = [torch.ones(1, 4, 4, 4) * (1.0 - 0.01 * i) for i in range(5)]
        pos_ctx = torch.randn(1, 5, 32, generator=g)
        pos_y = torch.randn(1, 16, generator=g)
        neg_ctx = torch.randn(1, 5, 32, generator=g)
        neg_y = torch.randn(1, 16, generator=g)
        conds_ec = [
            [{"uuid": uuid.uuid4(), "cross_attn": pos_ctx, "model_conds": {"c_crossattn": comfy.conds.CONDRegular(pos_ctx), "y": comfy.conds.CONDRegular(pos_y)}}],
            [{"uuid": uuid.uuid4(), "cross_attn": neg_ctx, "model_conds": {"c_crossattn": comfy.conds.CONDRegular(neg_ctx), "y": comfy.conds.CONDRegular(neg_y)}}],
        ]

        ec_mono = EasyCacheHolder(reuse_threshold=0.5, start_percent=0.0, end_percent=1.0, subsample_factor=1, offload_cache_diff=False, verbose=False, output_channels=4)
        ec_mono.prepare_timesteps(mono_p.model.model_sampling)
        ec_pp = EasyCacheHolder(reuse_threshold=0.5, start_percent=0.0, end_percent=1.0, subsample_factor=1, offload_cache_diff=False, verbose=False, output_channels=4)
        ec_pp.prepare_timesteps(pp_p.model.model_sampling)

        mono_ec_opts = {
            "transformer_options": {
                "easycache": ec_mono,
                "wrappers": {
                    comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL: {"easycache": [easycache_forward_wrapper]},
                    comfy.patcher_extension.WrappersMP.CALC_COND_BATCH: {"easycache": [easycache_calc_cond_batch_wrapper]},
                },
            },
        }
        pp_ec_wrappers = comfy.patcher_extension.merge_nested_dicts(
            comfy.patcher_extension.copy_nested_dicts(pp_p.wrappers),
            {
                comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL: {"easycache": [easycache_forward_wrapper]},
                comfy.patcher_extension.WrappersMP.CALC_COND_BATCH: {"easycache": [easycache_calc_cond_batch_wrapper]},
            },
        )
        pp_ec_opts = {
            "transformer_options": {"easycache": ec_pp, "wrappers": pp_ec_wrappers},
            "pipeline_parallel_executor": pp_exec,
            "pipeline_parallel_plan": pp_p.shard_plan,
            "pp_microbatch_mode": "auto",
        }
        with torch.no_grad(), patch.object(mono_p.model, "memory_required", return_value=10 ** 18):
            for s_i in range(5):
                t_s = sigmas[s_i : s_i + 1]
                r_ec = comfy.samplers.calc_cond_batch(mono_p.model, conds_ec, x_steps[s_i].clone(), t_s, mono_ec_opts)
                p_ec = comfy.samplers.calc_cond_batch(pp_p.model, conds_ec, x_steps[s_i].clone(), t_s, pp_ec_opts)
                for r_t, p_t in zip(r_ec, p_ec):
                    torch.testing.assert_close(p_t, r_t, rtol=1e-4, atol=1e-4)
        assert ec_pp.total_steps_skipped == ec_mono.total_steps_skipped and ec_pp.total_steps_skipped > 0

        # 2c. ForecastCache main-thread gate parity across 7 steps (M=2 CFG>1, ref_key cond-first!)
        sigmas_fc = torch.linspace(0.95, 0.05, 8)
        x_fc = [torch.ones(1, 4, 4, 4) * (1.0 - 0.005 * i) for i in range(7)]
        fc_mono = ForecastCacheHolder(reuse_threshold=2.0, start_percent=0.0, end_percent=1.0, max_skip=2)
        fc_mono.prepare(sigmas_fc, mono_p.model.model_sampling)
        fc_pp = ForecastCacheHolder(reuse_threshold=2.0, start_percent=0.0, end_percent=1.0, max_skip=2)
        fc_pp.prepare(sigmas_fc, pp_p.model.model_sampling)

        mono_fc_opts = {
            "transformer_options": {"forecast_cache": fc_mono, "wrappers": {comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL: {"forecast_cache": [forecast_forward_wrapper]}}},
        }
        pp_fc_wrappers = comfy.patcher_extension.merge_nested_dicts(
            comfy.patcher_extension.copy_nested_dicts(pp_p.wrappers),
            {comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL: {"forecast_cache": [forecast_forward_wrapper]}},
        )
        pp_fc_opts = {
            "transformer_options": {"forecast_cache": fc_pp, "wrappers": pp_fc_wrappers},
            "pipeline_parallel_executor": pp_exec,
            "pipeline_parallel_plan": pp_p.shard_plan,
            "pp_microbatch_mode": "auto",
        }
        with torch.no_grad(), patch.object(mono_p.model, "memory_required", return_value=10 ** 18):
            for s_i in range(7):
                fc_mono.passes.clear()
                fc_pp.passes.clear()
                t_s = sigmas_fc[s_i : s_i + 1]
                r_fc = comfy.samplers.calc_cond_batch(mono_p.model, conds_ec, x_fc[s_i].clone(), t_s, mono_fc_opts)
                p_fc = comfy.samplers.calc_cond_batch(pp_p.model, conds_ec, x_fc[s_i].clone(), t_s, pp_fc_opts)
                for r_t, p_t in zip(r_fc, p_fc):
                    torch.testing.assert_close(p_t, r_t, rtol=1e-4, atol=1e-4)
        assert fc_pp.forecast_calls == fc_mono.forecast_calls and fc_pp.forecast_calls > 0

        # 2d. Spectrum main-thread gate parity across 7 steps (M=2 CFG>1)
        spec_node = SpectrumNode()
        spec_mono_p = spec_node.patch(mono_p, w=0.25, m=3, lam=0.5, window_size=2, flex_window=0.0, warmup_steps=2, stop_caching_step=0.9, steps=7)
        spec_pp_p = spec_node.patch(pp_p, w=0.25, m=3, lam=0.5, window_size=2, flex_window=0.0, warmup_steps=2, stop_caching_step=0.9, steps=7)
        mono_sp_opts = {
            "model_function_wrapper": spec_mono_p.model_options["model_function_wrapper"],
            "transformer_options": {"sample_sigmas": sigmas_fc},
        }
        pp_sp_opts = {
            "model_function_wrapper": spec_pp_p.model_options["model_function_wrapper"],
            "transformer_options": {
                "sample_sigmas": sigmas_fc,
                "wrappers": comfy.patcher_extension.copy_nested_dicts(pp_p.wrappers),
            },
            "pipeline_parallel_executor": pp_exec,
            "pipeline_parallel_plan": pp_p.shard_plan,
            "pp_microbatch_mode": "auto",
        }
        with torch.no_grad(), patch.object(mono_p.model, "memory_required", return_value=10 ** 18):
            for s_i in range(7):
                t_s = sigmas_fc[s_i : s_i + 1]
                r_sp = comfy.samplers.calc_cond_batch(mono_p.model, conds_ec, x_fc[s_i].clone(), t_s, mono_sp_opts)
                p_sp = comfy.samplers.calc_cond_batch(pp_p.model, conds_ec, x_fc[s_i].clone(), t_s, pp_sp_opts)
                for r_t, p_t in zip(r_sp, p_sp):
                    torch.testing.assert_close(p_t, r_t, rtol=1e-4, atol=1e-4)
    finally:
        pipeline_parallel.unshard_diffusion_model(pp_p)

    # 2e. Real UNetModel (SDXL) through Tier 2 PPExecutor (M=2, M=4 1F1B parity)
    unet = UNetModel(
        image_size=16, in_channels=4, model_channels=32, out_channels=4,
        num_res_blocks=[1, 1], dropout=0.0, channel_mult=(1, 2), conv_resample=True,
        dims=2, num_classes=None, num_heads=2, num_head_channels=16,
        use_spatial_transformer=True, transformer_depth=[0, 1],
        transformer_depth_output=[0, 0, 1, 1], transformer_depth_middle=1,
        context_dim=32, dtype=torch.float32, device="cpu", operations=OPS,
    )
    _init_weights(unet, seed=209)
    unet.eval()
    plan_u = pipeline_parallel.build_diffusion_pp_plan(
        unet, [torch.device("cpu"), torch.device("cpu")], reserve_bytes=0, free_memory_fn=lambda _d: 1 * GIB
    )
    exec_u = pipeline_parallel.PPExecutor(plan_u, pipeline_parallel.build_stage_adapter(unet, plan_u))
    exec_u.start_pool()
    try:
        mbs = [
            {"x": torch.randn(1, 4, 8, 8, generator=g), "timestep": torch.tensor([float(100 * (i + 1))]), "kwargs": {"context": torch.randn(1, 4, 32, generator=g)}}
            for i in range(4)
        ]
        with torch.no_grad():
            exp_u = [unet(mb["x"], mb["timestep"], context=mb["kwargs"]["context"]) for mb in mbs]
            got_u = exec_u.run_microbatches(mbs)
        for e_t, g_t in zip(exp_u, got_u):
            torch.testing.assert_close(g_t, e_t, rtol=1e-4, atol=1e-4)
    finally:
        exec_u.stop_pool()


# ---------------------------------------------------------------------------
# 3. Tier 3 TP: All 9 Diffusion DiT Families (Symmetric & Asymmetric 2:1 / 3:1) + UNet Reject
# ---------------------------------------------------------------------------


def test_tier3_tp_all_9_diffusion_families_symmetric_and_asymmetric() -> None:
    from comfy.ldm.cosmos.predict2 import MiniTrainDIT
    from comfy.ldm.flux.model import Flux
    from comfy.ldm.flux3.model import Flux3
    from comfy.ldm.krea2.model import SingleStreamDiT
    from comfy.ldm.lightricks.av_model import LTXAVModel
    from comfy.ldm.lightricks.model import LTXRopeType, LTXVModel
    from comfy.ldm.modules.diffusionmodules.openaimodel import UNetModel
    from comfy.ldm.moss_image.model import MOSSImage
    from comfy.ldm.qwen_image.model import QwenImageTransformer2DModel
    from comfy.ldm.qwen_image21.model import QwenImage21Transformer2DModel
    from comfy.ldm.wan.model import WanModel

    devs2 = [torch.device("cpu"), torch.device("cpu")]

    def _run_tp_check(dm, run_fn, modes, expected_ar=None, label="", latent_channels=4):
        snap = _snapshot_params(dm)
        assert tp_sharding.supports_tp_diffusion(dm), f"{label}: supports_tp_diffusion should be True"
        with torch.no_grad():
            ref = run_fn(dm)
        for mode, weights in modes:
            base_p = _make_patcher(dm, latent_channels=latent_channels)
            tp_p = tp_sharding.apply_tensor_parallel(
                base_p, devs2, balance_mode=mode, device_weights=weights, force_comm_backend="cpu_thread"
            )
            assert tp_p is not None and tp_p.tp_wrapper is not None
            tp_p.tp_wrapper.start_pool()
            try:
                with torch.no_grad():
                    if expected_ar is not None:
                        got, n_ar = _count_all_reduces(lambda: run_fn(tp_p.model.diffusion_model))
                        assert n_ar == expected_ar, f"{label} ({mode}): expected {expected_ar} AR rank-calls, got {n_ar}"
                    else:
                        got = run_fn(tp_p.model.diffusion_model)
                if isinstance(ref, (list, tuple)):
                    for r_t, g_t in zip(ref, got):
                        torch.testing.assert_close(g_t, r_t, rtol=1e-4, atol=1e-4)
                else:
                    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)
            finally:
                tp_sharding.unshard_tp_model(tp_p)
            _assert_params_unchanged(dm, snap, f"{label} ({mode})")

    g = torch.Generator(device="cpu").manual_seed(300)

    # 1. MOSSImage (fused_qkv + ref_latents + TPShardedRefKV)
    moss = MOSSImage(
        dim=64, ffn_dim=128, num_heads=4, num_layers=2, text_dim=32, latent_channels=8,
        fused_qkv=True, dtype=torch.float32, device="cpu", operations=OPS,
    )
    _init_weights(moss, seed=301)
    moss.eval()
    xm, tm, cm, rm = torch.randn(1, 8, 2, 2, generator=g), torch.tensor([0.5]), torch.randn(1, 5, 32, generator=g), torch.randn(1, 8, 2, 2, generator=g)
    _run_tp_check(moss, lambda m: m(xm, tm, cm, ref_latents=[rm]), (("uniform", None), ("manual", [3.0, 1.0])), label="MOSSImage", latent_channels=8)

    # 2. Flux (Double + Single, both Flux.1 and Flux.2 mlp_silu_act + global_modulation)
    for tag, extra in (
        ("Flux1", dict(mlp_silu_act=False, global_modulation=False, qkv_bias=True, ops_bias=True)),
        ("Flux2", dict(mlp_silu_act=True, global_modulation=True, qkv_bias=False, ops_bias=False)),
    ):
        flux = Flux(
            in_channels=4, out_channels=4, vec_in_dim=16, context_in_dim=32, hidden_size=64,
            mlp_ratio=2.0, num_heads=4, depth=2, depth_single_blocks=2, axes_dim=[4, 6, 6],
            theta=10000, patch_size=2, guidance_embed=False, txt_ids_dims=[],
            dtype=torch.float32, device="cpu", operations=OPS, **extra,
        )
        _init_weights(flux, seed=302)
        flux.eval()
        xf, tf, cf, yf = torch.randn(1, 4, 4, 4, generator=g), torch.tensor([0.5]), torch.randn(1, 5, 32, generator=g), torch.randn(1, 16, generator=g)
        # 2 double * 2 AR + 2 single * 1 AR = 6 AR * 2 ranks = 12 calls!
        _run_tp_check(flux, lambda m: m(xf, tf, cf, y=yf), (("uniform", None), ("manual", [3.0, 1.0])), expected_ar=12, label=tag)

    # 3. Flux3 (1 AR/block parallel attn+SwiGLU)
    flux3 = Flux3(
        hidden_size=512, num_heads=4, depth=1, depth_single_blocks=2, fused_qkv=True,
        flow_map=False, dtype=torch.float32, device="cpu", operations=OPS,
    )
    flux3.txt_in = OPS.Linear(32, 512, bias=False, dtype=torch.float32, device="cpu")
    _init_weights(flux3, seed=303)
    flux3.eval()
    xf3, tf3, cf3 = torch.randn(1, 128, 2, 2, generator=g), torch.tensor([0.4]), torch.randn(1, 4, 32, generator=g)
    # (1 txt + 1 img + 2 single) = 4 blocks * 1 AR * 2 ranks = 8 calls!
    _run_tp_check(flux3, lambda m: m(xf3, tf3, context=cf3), (("uniform", None), ("manual", [3.0, 1.0])), expected_ar=8, label="Flux3")

    # 4. QwenImageTransformer2DModel (2 AR/block coalesced)
    qimg = QwenImageTransformer2DModel(
        patch_size=2, in_channels=16, out_channels=4, num_layers=2,
        attention_head_dim=16, num_attention_heads=4, joint_attention_dim=32,
        pooled_projection_dim=16, axes_dims_rope=(4, 6, 6),
        dtype=torch.float32, device="cpu", operations=OPS,
    )
    _init_weights(qimg, seed=304)
    qimg.eval()
    xq, tq, cq = torch.randn(1, 4, 1, 4, 4, generator=g), torch.tensor([0.5]), torch.randn(1, 5, 32, generator=g)
    _run_tp_check(qimg, lambda m: m(xq, tq, cq), (("uniform", None), ("manual", [3.0, 1.0])), expected_ar=8, label="QwenImage")

    # 5. QwenImage21Transformer2DModel (fused_mlp=True SwiGLU + linear_input_act)
    q21 = QwenImage21Transformer2DModel(
        in_channels=4, out_channels=4, num_layers=2, attention_head_dim=16,
        num_attention_heads=4, context_in_dim=32, mlp_ratio=2,
        axes_dims_rope=(4, 6, 6), fused_mlp=True,
        dtype=torch.float32, device="cpu", operations=OPS,
    )
    _init_weights(q21, seed=305)
    q21.eval()
    xq21, tq21, cq21 = torch.randn(1, 4, 2, 2, generator=g), torch.tensor([0.5]), torch.randn(1, 5, 32, generator=g)
    _run_tp_check(q21, lambda m: m(xq21, tq21, cq21), (("uniform", None), ("manual", [3.0, 1.0])), label="QwenImage21")

    # 6. SingleStreamDiT / Krea 2 (4:1 GQA + self.gate + SwiGLU, Asymmetric 2:1!)
    krea = SingleStreamDiT(
        features=128, tdim=32, txtdim=16, heads=8, kvheads=2, multiplier=2,
        layers=2, patch=2, channels=4, bias=False, theta=1000,
        txtlayers=2, txtheads=4, txtkvheads=2, device="cpu", dtype=torch.float32, operations=OPS,
    )
    _init_weights(krea, seed=306)
    krea.eval()
    xk, tk, ck = torch.randn(1, 4, 4, 4, generator=g), torch.tensor([0.3]), torch.randn(1, 5, 32, generator=g)
    _run_tp_check(krea, lambda m: m(xk, tk, ck), (("uniform", None), ("manual", [2.0, 1.0])), label="Krea2")

    # 7. MiniTrainDIT / Anima (3 AR/block, replicated AdaLN-LoRA)
    anima = MiniTrainDIT(
        max_img_h=16, max_img_w=16, max_frames=4, in_channels=4, out_channels=4,
        patch_spatial=2, patch_temporal=1, concat_padding_mask=True,
        model_channels=64, num_blocks=2, num_heads=4, mlp_ratio=2.0,
        crossattn_emb_channels=32, pos_emb_cls="rope3d", use_adaln_lora=True,
        adaln_lora_dim=16, device="cpu", dtype=torch.float32, operations=OPS,
    )
    _init_weights(anima, seed=307)
    anima.eval()
    xa, ta, ca = torch.randn(1, 4, 1, 4, 4, generator=g), torch.tensor([0.5]), torch.randn(1, 4, 32, generator=g)
    _run_tp_check(anima, lambda m: m(xa, ta, ca), (("uniform", None), ("manual", [3.0, 1.0])), expected_ar=12, label="Anima")

    # 8. WanModel (TPShardedRMSNorm + coalesced QK-norm)
    wan = WanModel(
        model_type="t2v", patch_size=(1, 2, 2), in_dim=4, dim=64, ffn_dim=128,
        freq_dim=16, text_dim=32, out_dim=4, num_heads=4, num_layers=2,
        device="cpu", dtype=torch.float32, operations=OPS,
    )
    _init_weights(wan, seed=308)
    wan.eval()
    xw, tw, cw = torch.randn(1, 4, 1, 4, 4, generator=g), torch.tensor([0.5]), torch.randn(1, 4, 32, generator=g)
    _run_tp_check(wan, lambda m: m(xw, tw, cw), (("uniform", None), ("manual", [3.0, 1.0])), label="WanModel")

    # 9a. LTXVModel (SPLIT RoPE + to_gate_logits + Asymmetric 3:1) & 9b. LTXAVModel (audio + video)
    ltxv = LTXVModel(
        in_channels=4, cross_attention_dim=48, attention_head_dim=12,
        num_attention_heads=4, caption_channels=16, num_layers=2,
        rope_type=LTXRopeType.SPLIT, apply_gated_attention=True,
        dtype=torch.float32, device="cpu", operations=OPS,
    )
    _init_weights(ltxv, seed=309)
    ltxv.eval()
    xl, tl, cl = torch.randn(1, 4, 1, 2, 2, generator=g), torch.tensor([0.5]), torch.randn(1, 4, 16, generator=g)
    _run_tp_check(ltxv, lambda m: m(xl, tl, cl, attention_mask=None), (("uniform", None), ("manual", [3.0, 1.0])), label="LTXVModel")

    ltxav = LTXAVModel(
        in_channels=4, audio_in_channels=128, cross_attention_dim=48, audio_cross_attention_dim=32,
        attention_head_dim=12, audio_attention_head_dim=8, num_attention_heads=4, audio_num_attention_heads=4,
        caption_channels=16, num_layers=2, connector_attention_head_dim=8, connector_num_attention_heads=2,
        connector_num_layers=1, audio_connector_attention_head_dim=8, audio_connector_num_attention_heads=2,
        rope_type=LTXRopeType.INTERLEAVED, apply_gated_attention=True,
        dtype=torch.float32, device="cpu", operations=OPS,
    )
    _init_weights(ltxav, seed=310)
    ltxav.eval()
    vx, ax = torch.randn(1, 4, 2, 2, 2, generator=g), torch.randn(1, 8, 3, 16, generator=g)
    tav = (torch.tensor([0.5]), torch.tensor([0.5]))
    cav = torch.randn(1, 4, 32, generator=g)
    _run_tp_check(ltxav, lambda m: m([vx, ax], tav, cav, attention_mask=None), (("uniform", None), ("manual", [3.0, 1.0])), label="LTXAVModel")

    # 10. UNetModel (SDXL Conv2d) rejected by Tier 3 -> graceful downgrade to Tier 2!
    unet = UNetModel(
        image_size=16, in_channels=4, model_channels=32, out_channels=4,
        num_res_blocks=[1, 1], dropout=0.0, channel_mult=(1, 2), conv_resample=True,
        dims=2, num_classes=None, num_heads=2, num_head_channels=16,
        use_spatial_transformer=True, transformer_depth=[0, 1],
        transformer_depth_output=[0, 0, 1, 1], transformer_depth_middle=1,
        context_dim=32, dtype=torch.float32, device="cpu", operations=OPS,
    )
    assert tp_sharding.supports_tp_diffusion(unet) is False
    assert tp_sharding.supports_model(unet) is False
    fake_p = types.SimpleNamespace(extra_generation_params={})
    with patch.object(multigpu, "_apply_tier2_pipeline_parallel", return_value="tier2_downgrade") as mock_t2:
        assert multigpu._apply_tier3_tensor_parallel(fake_p, _make_patcher(unet), devs2) == "tier2_downgrade"
        mock_t2.assert_called_once()


# ---------------------------------------------------------------------------
# 4. Tier 3 TP: int8_convrot + GGUF Q8_0 + LoRA/DoRA + SDNQ Side-Channel Parity
# ---------------------------------------------------------------------------


def test_tier3_tp_quantized_int8_convrot_gguf_and_loras_parity() -> None:
    import gguf
    from comfy.ldm.flux3.model import Flux3
    from comfy.ldm.moss_image.model import MOSSImage
    from modules_forge.gguf.ops import GGMLOps, GGMLTensor

    g = torch.Generator(device="cpu").manual_seed(401)
    devs2 = [torch.device("cpu"), torch.device("cpu")]

    # 4a. int8_convrot (256-aligned!) inside real MOSSImage (dim=512, num_heads=2, ffn_dim=512 -> 256 per rank!)
    moss_i8 = MOSSImage(
        dim=512, ffn_dim=512, num_heads=2, num_layers=1, text_dim=32, latent_channels=8,
        fused_qkv=True, dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast,
    )
    _init_weights(moss_i8, seed=402)
    with torch.no_grad():
        for key in ("qkv", "o", "ffn_up_gate", "ffn_down"):
            lin = moss_i8.layers[0].proj[key]
            n, k = lin.weight.shape
            qdata = torch.randint(-80, 80, (n, k), dtype=torch.int8, generator=g)
            scale = torch.rand((n, 1), dtype=torch.float32, generator=g) * 0.001 + 1e-4
            qt = QuantizedTensor(
                qdata,
                "TensorWiseINT8Layout",
                TensorWiseINT8Layout.Params(
                    scale=scale, orig_dtype=torch.float32, orig_shape=(n, k),
                    convrot=True, convrot_groupsize=256,
                ),
            )
            lin.weight = nn.Parameter(qt, requires_grad=False)
    moss_i8.eval()
    xm = torch.randn(1, 8, 2, 2, generator=g)
    tm = torch.tensor([0.5])
    cm = torch.randn(1, 4, 32, generator=g)
    with torch.no_grad():
        ref_i8 = moss_i8(xm, tm, cm)

    tp_i8 = tp_sharding.apply_tensor_parallel(
        _make_patcher(moss_i8, latent_channels=8), devs2, balance_mode="uniform", force_comm_backend="cpu_thread"
    )
    # Zero-dequantization check: every sharded linear stays TensorWiseINT8Layout(convrot=True)
    # and its dequantized weight matches the exact slice of the full weight!
    for r_idx, sh in enumerate(tp_i8.tp_wrapper.shards):
        for key in ("qkv", "o", "ffn_up_gate", "ffn_down"):
            w_s = sh.layers[0].proj[key].linear.weight
            assert isinstance(w_s, QuantizedTensor) and w_s._layout_cls == "TensorWiseINT8Layout" and w_s._params.convrot is True
        # Verify exact zero-dequant slice on RowParallel 'o' (256-aligned along K)
        d0, d1 = r_idx * 256, (r_idx + 1) * 256
        torch.testing.assert_close(
            sh.layers[0].proj["o"].linear.weight.dequantize(),
            moss_i8.layers[0].proj["o"].weight.dequantize()[:, d0:d1],
            rtol=0, atol=0,
        )
    tp_i8.tp_wrapper.start_pool()
    try:
        with torch.no_grad():
            got_i8 = tp_i8.model.diffusion_model(xm, tm, cm)
        # Dynamic per-token INT8 activation quantization on K/2 vs full K differs by <= ~1 LSB (~1-2%)
        cos = torch.nn.functional.cosine_similarity(got_i8.flatten(), ref_i8.flatten(), dim=0).item()
        assert cos > 0.995, f"INT8 ConvRot TP cosine similarity too low: {cos}"
        torch.testing.assert_close(got_i8, ref_i8, rtol=5e-2, atol=5e-2)
    finally:
        tp_sharding.unshard_tp_model(tp_i8)

    # 4b. GGUF Q8_0 zero-dequantization inside real MOSSImage
    moss_g = MOSSImage(
        dim=64, ffn_dim=128, num_heads=2, num_layers=1, text_dim=32, latent_channels=8,
        fused_qkv=True, dtype=torch.float32, device="cpu", operations=GGMLOps,
    )
    with torch.no_grad():
        for name, mod in moss_g.named_modules():
            if isinstance(mod, GGMLOps.Linear):
                w_f32 = torch.randn(mod.out_features, mod.in_features, generator=g) * 0.05
                if mod.in_features % 32 == 0 and name.startswith("layers."):
                    q_np = gguf.quants.quantize(w_f32.numpy(), gguf.GGMLQuantizationType.Q8_0)
                    gt = GGMLTensor(torch.from_numpy(q_np.copy()), tensor_type=gguf.GGMLQuantizationType.Q8_0, tensor_shape=torch.Size(w_f32.shape))
                    mod.weight = nn.Parameter(gt, requires_grad=False)
                else:
                    mod.weight = nn.Parameter(w_f32, requires_grad=False)
                if mod.bias is not None:
                    mod.bias = nn.Parameter(torch.randn(mod.out_features, generator=g) * 0.01, requires_grad=False)
        for name, param in moss_g.named_parameters():
            if hasattr(param, "tensor_type") or not param.is_floating_point():
                continue
            owner_path = name.rsplit(".", 1)[0] if "." in name else ""
            if isinstance(moss_g.get_submodule(owner_path) if owner_path else moss_g, GGMLOps.Linear):
                continue
            param.copy_(torch.ones_like(param) if ("norm" in name.lower() and param.ndim == 1) else torch.randn(param.shape, generator=g) * 0.02)
    moss_g.eval()
    with torch.no_grad():
        ref_gguf = moss_g(xm, tm, cm)
    tp_gguf = tp_sharding.apply_tensor_parallel(
        _make_patcher(moss_g, latent_channels=8), devs2, balance_mode="uniform", force_comm_backend="cpu_thread"
    )
    for sh in tp_gguf.tp_wrapper.shards:
        assert getattr(sh.layers[0].proj["qkv"].linear.weight, "tensor_type", None) == gguf.GGMLQuantizationType.Q8_0
        assert getattr(sh.layers[0].proj["o"].linear.weight, "tensor_type", None) == gguf.GGMLQuantizationType.Q8_0
    tp_gguf.tp_wrapper.start_pool()
    try:
        with torch.no_grad():
            got_gguf = tp_gguf.model.diffusion_model(xm, tm, cm)
        torch.testing.assert_close(got_gguf, ref_gguf, rtol=1e-4, atol=1e-4)
    finally:
        tp_sharding.unshard_tp_model(tp_gguf)

    # 4c. Fused QKV offset LoRA + Col LoRA + Row DoRA (Asymmetric 3:1!) on real Flux3
    flux3 = Flux3(
        hidden_size=512, num_heads=4, depth=0, depth_single_blocks=1, fused_qkv=True,
        flow_map=False, dtype=torch.float32, device="cpu", operations=OPS,
    )
    flux3.txt_in = OPS.Linear(32, 512, bias=False, dtype=torch.float32, device="cpu")
    _init_weights(flux3, seed=403)
    flux3.eval()
    blk0 = flux3.single_blocks[0]
    d = 512
    mlp_w = blk0.mlp_in.weight.shape[0]
    o_dora = blk0.attn_out.weight.norm(dim=1, keepdim=True).detach().clone() * 1.08
    patches = {
        "diffusion_model.single_blocks.0.qkv.weight": [
            (0.8, LoRAAdapter(set(), (torch.randn(d, 4, generator=g) * 0.05, torch.randn(4, d, generator=g) * 0.05, 4.0, None, None, None)), 1.0, (0, 0, d), None)
        ],
        "diffusion_model.single_blocks.0.mlp_in.weight": [
            (0.7, LoRAAdapter(set(), (torch.randn(mlp_w, 4, generator=g) * 0.05, torch.randn(4, d, generator=g) * 0.05, 4.0, None, None, None)), 1.0, None, None)
        ],
        "diffusion_model.single_blocks.0.attn_out.weight": [
            (0.9, LoRAAdapter(set(), (torch.randn(d, 4, generator=g) * 0.05, torch.randn(4, d, generator=g) * 0.05, 4.0, None, o_dora, None)), 1.0, None, None)
        ],
    }
    flux3_ref = copy.deepcopy(flux3)
    with torch.no_grad():
        for pname, mod in (
            ("diffusion_model.single_blocks.0.qkv.weight", flux3_ref.single_blocks[0].qkv),
            ("diffusion_model.single_blocks.0.mlp_in.weight", flux3_ref.single_blocks[0].mlp_in),
            ("diffusion_model.single_blocks.0.attn_out.weight", flux3_ref.single_blocks[0].attn_out),
        ):
            mod.weight.copy_(comfy.lora.calculate_weight(patches[pname], mod.weight.clone(), pname))
    xf3, tf3, cf3 = torch.randn(1, 128, 2, 2, generator=g), torch.tensor([0.4]), torch.randn(1, 4, 32, generator=g)
    with torch.no_grad():
        ref_lora = flux3_ref(xf3, tf3, context=cf3)

    snap_f3 = _snapshot_params(flux3)
    tp_lora = tp_sharding.apply_tensor_parallel(
        _make_patcher(flux3, patches=patches), devs2, balance_mode="manual", device_weights=[3.0, 1.0], force_comm_backend="cpu_thread"
    )
    tp_lora.tp_wrapper.start_pool()
    try:
        with torch.no_grad():
            got_lora = tp_lora.model.diffusion_model(xf3, tf3, context=cf3)
        torch.testing.assert_close(got_lora, ref_lora, rtol=1e-4, atol=1e-4)
    finally:
        tp_sharding.unshard_tp_model(tp_lora)
    _assert_params_unchanged(flux3, snap_f3, "Flux3+LoRA+DoRA")

    # 4d. Pre-AR SDNQ side-channel LoRA on asymmetric 3:1 RowParallelLinear
    full_lin = nn.Linear(64, 32, bias=True).eval()
    sc_up = torch.randn(32, 8, generator=g) * 0.1
    sc_down = torch.randn(8, 64, generator=g) * 0.1
    inp = torch.randn(2, 5, 64, generator=g)
    with torch.no_grad():
        ref_sc = full_lin(inp) + 0.75 * ((inp @ sc_down.T) @ sc_up.T)
    grp = tp_comm.get_or_create_tp_group(devs2, force_backend="cpu_thread")
    splits = [(0, 48), (48, 64)]
    rows = []
    for r_i, (s, e) in enumerate(splits):
        sub = nn.Linear(e - s, 32, bias=(r_i == 0)).eval()
        with torch.no_grad():
            sub.weight.copy_(tp_slicer.TPWeightSlicer.slice_weight(full_lin.weight, axis=1, start=s, end=e))
            if r_i == 0:
                sub.bias.copy_(full_lin.bias)
        sc_r = tp_slicer.TPPatchSlicer.slice_sdnq_sidechannel(sc_up, sc_down, 0.75, parallel="row", start=s, end=e)
        rows.append(tp_sharding.RowParallelLinear(sub, group_id=grp.group_id, rank=r_i, world_size=2, slice_start=s, slice_end=e, sdnq_sidechannel=[sc_r]))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        outs = [f.result() for f in [ex.submit(rows[r_i], inp[..., splits[r_i][0]:splits[r_i][1]]) for r_i in range(2)]]
    torch.testing.assert_close(outs[0], ref_sc, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(outs[1], ref_sc, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 5. Tier 3 TP: All 4 Standalone LLM TE Families (Forward + Greedy .generate() Parity)
# ---------------------------------------------------------------------------


def test_tier3_tp_all_4_te_families_forward_and_generate_parity() -> None:
    from comfy.text_encoders.gemma4 import Gemma4Base, Gemma4Config, Gemma4Transformer
    from comfy.text_encoders.llama import BaseGenerate, BaseLlama, Llama2_, Llama2Config
    from comfy.text_encoders.muse_glimmer import MuseGlimmer, MuseGlimmerConfig, MuseGlimmerModel
    from comfy.text_encoders.qwen35 import Qwen35, Qwen35Config, Qwen35Transformer

    devs2 = [torch.device("cpu"), torch.device("cpu")]
    prompt = torch.tensor([[5, 11, 23, 7]], dtype=torch.long)

    # 5a. Llama2_ (GQA + CombinedLinear rebuild + Asymmetric 2:1 + .generate())
    class _MiniLlama(BaseLlama, BaseGenerate, nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.num_layers = cfg.num_hidden_layers
            self.model = Llama2_(cfg, device="cpu", dtype=torch.float32, ops=OPS)
            self.dtype = torch.float32

    l_cfg = Llama2Config(
        vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-6,
        rope_theta=10000.0, transformer_type="llama", final_norm=True, lm_head=True,
    )
    l_cfg.head_dim = 16
    l_wrap = _MiniLlama(l_cfg)
    _init_weights(l_wrap, seed=501)
    l_wrap.eval()
    l_snap = _snapshot_params(l_wrap.model)
    with torch.no_grad():
        ref_lh, ref_li = l_wrap.model(prompt, intermediate_output=-2)
        l_emb = l_wrap.model.embed_tokens(prompt, out_dtype=torch.float32)
        ref_ltoks = l_wrap.generate(embeds=l_emb.clone(), do_sample=False, max_length=5, stop_tokens=[-1], execution_dtype=torch.float32)

    tp_l = tp_sharding.apply_te_tensor_parallel(
        _FakeCLIP(l_wrap), devs2, balance_mode="manual", device_weights=[2.0, 1.0], force_comm_backend="cpu_thread"
    )
    tp_l.patcher.tp_wrapper.start_pool()
    try:
        with torch.no_grad():
            got_lh, got_li = tp_l.cond_stage_model.model(prompt, intermediate_output=-2)
            got_ltoks = tp_l.cond_stage_model.generate(embeds=l_emb.clone(), do_sample=False, max_length=5, stop_tokens=[-1], execution_dtype=torch.float32)
        torch.testing.assert_close(got_lh, ref_lh, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(got_li, ref_li, rtol=1e-4, atol=1e-4)
        assert got_ltoks == ref_ltoks
    finally:
        tp_sharding.unshard_tp_model(tp_l)
    _assert_params_unchanged(l_wrap.model, l_snap, "Llama2_ TE")

    # 5b. Qwen35Transformer (3:1 hybrid GatedAttention [q|gate] + GatedDeltaNet conv1d + LinearKV .generate())
    class _MiniQwen35(Qwen35):
        def __init__(self, cfg):
            nn.Module.__init__(self)
            self.num_layers = cfg.num_hidden_layers
            self.model = Qwen35Transformer(cfg, device="cpu", dtype=torch.float32, ops=OPS)
            self.mtp = self.dflash = self.visual = None
            self.generation_mode = False
            self.dtype = torch.float32

    q_cfg = Qwen35Config(
        vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, partial_rotary_factor=0.5,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
        linear_value_head_dim=8, conv_kernel_size=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        final_norm=True, lm_head=True, mtp=False,
    )
    q_wrap = _MiniQwen35(q_cfg)
    _init_weights(q_wrap, seed=502)
    q_wrap.eval()
    q_snap = _snapshot_params(q_wrap.model)
    with torch.no_grad():
        ref_qh, ref_qi = q_wrap.model(prompt, intermediate_output=-2)
        q_emb = q_wrap.model.embed_tokens(prompt, out_dtype=torch.float32)
        ref_qtoks = q_wrap.generate(embeds=q_emb.clone(), do_sample=False, max_length=5, stop_tokens=[-1], execution_dtype=torch.float32, model_state=_FakeModelState())

    tp_q = tp_sharding.apply_te_tensor_parallel(
        _FakeCLIP(q_wrap), devs2, balance_mode="uniform", force_comm_backend="cpu_thread"
    )
    tp_q.patcher.tp_wrapper.start_pool()
    try:
        with torch.no_grad():
            got_qh, got_qi = tp_q.cond_stage_model.model(prompt, intermediate_output=-2)
            got_qtoks = tp_q.cond_stage_model.generate(embeds=q_emb.clone(), do_sample=False, max_length=5, stop_tokens=[-1], execution_dtype=torch.float32, model_state=_FakeModelState())
        torch.testing.assert_close(got_qh, ref_qh, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(got_qi, ref_qi, rtol=1e-4, atol=1e-4)
        assert got_qtoks == ref_qtoks
    finally:
        tp_sharding.unshard_tp_model(tp_q)
    _assert_params_unchanged(q_wrap.model, q_snap, "Qwen35Transformer TE")

    # 5c. Gemma4Transformer (MQA KV=1, k_eq_v, double-wide MLP, per_layer_input, layer_scalar, RingKV .generate())
    class _MiniGemma4(Gemma4Base):
        def __init__(self, cfg):
            super().__init__()
            self.num_layers = cfg.num_hidden_layers
            self.model = Gemma4Transformer(cfg, device="cpu", dtype=torch.float32, ops=OPS)
            self.dtype = torch.float32

    g_cfg = Gemma4Config(
        vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-6,
        partial_rotary_factor=0.5, final_norm=True, lm_head=False,
        final_logit_softcapping=30.0, hidden_size_per_layer_input=16,
        num_kv_shared_layers=2, use_double_wide_mlp=True,
    )
    g_cfg.num_global_key_value_heads = 1
    g_cfg.attention_k_eq_v = True
    g_cfg.head_dim = 16
    g_cfg.global_head_dim = 16
    g_cfg.sliding_attention = [16, False]
    g_cfg.stop_tokens = [-1]
    g_cfg.suppress_tokens = []
    g_wrap = _MiniGemma4(g_cfg)
    _init_weights(g_wrap, seed=503)
    g_wrap.eval()
    g_snap = _snapshot_params(g_wrap.model)
    with torch.no_grad():
        ref_gh, ref_gi = g_wrap.model(prompt, intermediate_output=-2)
        g_emb = g_wrap.model.embed_tokens(prompt, out_dtype=torch.float32)
        ref_gtoks = g_wrap.generate(embeds=g_emb.clone(), initial_input_ids=prompt, do_sample=False, max_length=5, stop_tokens=[-1], execution_dtype=torch.float32)

    tp_g = tp_sharding.apply_te_tensor_parallel(
        _FakeCLIP(g_wrap), devs2, balance_mode="uniform", force_comm_backend="cpu_thread"
    )
    tp_g.patcher.tp_wrapper.start_pool()
    try:
        with torch.no_grad():
            got_gh, got_gi = tp_g.cond_stage_model.model(prompt, intermediate_output=-2)
            got_gtoks = tp_g.cond_stage_model.generate(embeds=g_emb.clone(), initial_input_ids=prompt, do_sample=False, max_length=5, stop_tokens=[-1], execution_dtype=torch.float32)
        torch.testing.assert_close(got_gh, ref_gh, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(got_gi, ref_gi, rtol=1e-4, atol=1e-4)
        assert got_gtoks == ref_gtoks
    finally:
        tp_sharding.unshard_tp_model(tp_g)
    _assert_params_unchanged(g_wrap.model, g_snap, "Gemma4Transformer TE")

    # 5d. MuseGlimmerModel (K=4 > KV=2 replication + gate_proj + MuseRingKV .generate())
    class _MiniMuse(MuseGlimmer):
        def __init__(self, cfg):
            nn.Module.__init__(self)
            self.model = MuseGlimmerModel(cfg, device="cpu", dtype=torch.float32, operations=OPS)
            self.num_layers = cfg.num_hidden_layers
            self.dtype = torch.float32
            self.dflash = None
            self.generation_mode = False
            self._ring_extra = 0

    m_cfg = MuseGlimmerConfig(
        hidden_size=64, intermediate_size=128, vocab_size=64, num_hidden_layers=2,
        num_attention_heads=8, num_key_value_heads=2, head_dim=8,
        sliding_window=16, rms_norm_eps=1e-5, post_norm_eps=1e-6,
    )
    m_wrap = _MiniMuse(m_cfg)
    _init_weights(m_wrap, seed=504)
    m_wrap.eval()
    m_snap = _snapshot_params(m_wrap.model)
    with torch.no_grad():
        ref_mh, ref_mi = m_wrap.model(prompt, intermediate_output=-2)
        m_emb = m_wrap.model.embed_tokens(prompt, out_dtype=torch.float32)
        ref_mtoks = m_wrap.generate(embeds=m_emb.clone(), do_sample=False, max_length=5, stop_tokens=[-1], execution_dtype=torch.float32, model_state=_FakeModelState())

    tp_m = tp_sharding.apply_te_tensor_parallel(
        _FakeCLIP(m_wrap), [torch.device("cpu")] * 4, balance_mode="uniform", force_comm_backend="cpu_thread"
    )
    assert tp_m.patcher.tp_plan.partition.kv_replicated is True
    tp_m.patcher.tp_wrapper.start_pool()
    try:
        with torch.no_grad():
            got_mh, got_mi = tp_m.cond_stage_model.model(prompt, intermediate_output=-2)
            got_mtoks = tp_m.cond_stage_model.generate(embeds=m_emb.clone(), do_sample=False, max_length=5, stop_tokens=[-1], execution_dtype=torch.float32, model_state=_FakeModelState())
        torch.testing.assert_close(got_mh, ref_mh, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(got_mi, ref_mi, rtol=1e-4, atol=1e-4)
        assert got_mtoks == ref_mtoks
    finally:
        tp_sharding.unshard_tp_model(tp_m)
    _assert_params_unchanged(m_wrap.model, m_snap, "MuseGlimmerModel TE")


# ---------------------------------------------------------------------------
# 6. Full Mode-Switching Lifecycle (Tier 3 -> Tier 2 -> Tier 1 -> Off)
# ---------------------------------------------------------------------------


def test_mode_switching_lifecycle_tier3_tier2_tier1_off_no_weight_corruption() -> None:
    from comfy.ldm.flux.model import Flux

    cpu = torch.device("cpu")
    devs2 = [cpu, cpu]

    dm = Flux(
        in_channels=4, out_channels=4, vec_in_dim=16, context_in_dim=32, hidden_size=64,
        mlp_ratio=2.0, num_heads=4, depth=2, depth_single_blocks=2, axes_dim=[4, 6, 6],
        theta=10000, patch_size=2, qkv_bias=True, guidance_embed=False, txt_ids_dims=[],
        dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast,
    )
    _init_weights(dm, seed=601)
    dm.eval()
    snap = _snapshot_params(dm)

    g = torch.Generator(device="cpu").manual_seed(602)
    x = torch.randn(1, 4, 4, 4, generator=g)
    t = torch.tensor([0.5])
    ctx = torch.randn(1, 5, 32, generator=g)
    y = torch.randn(1, 16, generator=g)
    with torch.no_grad():
        ref_out = dm(x, t, ctx, y=y)

    base_p = _make_patcher(dm)

    # Phase A: Tier 3 Uniform -> Tier 3 Asymmetric 3:1
    for mode, weights in (("uniform", None), ("manual", [3.0, 1.0])):
        p_t3 = tp_sharding.apply_tensor_parallel(
            base_p, devs2, balance_mode=mode, device_weights=weights, force_comm_backend="cpu_thread"
        )
        p_t3.tp_wrapper.start_pool()
        try:
            with torch.no_grad():
                torch.testing.assert_close(p_t3.model.diffusion_model(x, t, ctx, y=y), ref_out, rtol=1e-4, atol=1e-4)
        finally:
            tp_sharding.unshard_tp_model(p_t3)
        assert base_p.model.diffusion_model is dm
        _assert_params_unchanged(dm, snap, f"After Tier 3 ({mode})")

    # Phase B: Tier 2 Pipeline Parallelism
    p_t2 = pipeline_parallel.apply_pipeline_parallel(
        base_p, devs2, reserve_bytes=0, free_memory_fn=lambda _d: 1 * GIB
    )
    p_t2.model_options["pipeline_parallel_executor"].start_pool()
    try:
        with torch.no_grad():
            torch.testing.assert_close(p_t2.model.diffusion_model(x, t, ctx, y=y), ref_out, rtol=1e-4, atol=1e-4)
    finally:
        pipeline_parallel.unshard_diffusion_model(p_t2)
    assert base_p.model.diffusion_model is dm
    _assert_params_unchanged(dm, snap, "After Tier 2 PP")

    # Phase C: Tier 1 Virtual VRAM Pool (park overflow blocks + 2-slot ping-pong ring + restore_peer_backups)
    p_t1 = base_p.clone()
    overflow_blocks = [dm.single_blocks[0], dm.single_blocks[1]]
    for sb_idx in (0, 1):
        blk = dm.single_blocks[sb_idx]
        for sub_name, sub_mod in blk.named_modules():
            if isinstance(sub_mod, nn.Linear):
                pdict = {pn: pv for pn, pv in sub_mod._parameters.items() if pv is not None}
                vram_pool.park_module_on_peer(p_t1, f"diffusion_model.single_blocks.{sb_idx}.{sub_name}", sub_mod, pdict, cpu, cpu)
    plan_t1 = vram_pool.PeerOffloadPlan(
        compute_device=cpu, pool_devices=[cpu], primary_budget_bytes=0,
        block_device_map={b: cpu for b in overflow_blocks}, module_device_map={},
        overflow_blocks=overflow_blocks, device_bytes={cpu: 1024 * 1024}, ring_slot_bytes=0,
    )
    ring_t1 = vram_pool.PeerPrefetchRing(plan_t1, compute_device=cpu)
    ring_t1.allocate()
    ctrl_t1 = vram_pool.PeerBlockPrefetchController(ring_t1)
    ctrl_t1.attach()
    try:
        with torch.no_grad():
            torch.testing.assert_close(dm(x, t, ctx, y=y), ref_out, rtol=1e-4, atol=1e-4)
    finally:
        ctrl_t1.detach()
        ring_t1.release()
        vram_pool.release_all_rings()
        p_t1.restore_peer_backups()
    assert base_p.model.diffusion_model is dm
    _assert_params_unchanged(dm, snap, "After Tier 1 Virtual VRAM Pool")

    # Phase D: Off (pristine unsharded forward — bitwise exact!)
    with torch.no_grad():
        off_out = dm(x, t, ctx, y=y)
    torch.testing.assert_close(off_out, ref_out, rtol=0, atol=0)
    _assert_params_unchanged(dm, snap, "After Off")


def test_apply_multigpu_live_mode_switching_and_o1_reuse() -> None:
    """Verify automatic live mode switching (Tier 3 -> reuse -> 2:1 -> Tier 2 -> reuse -> Off) via apply_multigpu."""
    from unittest import mock
    from comfy.ldm.flux.model import Flux
    from modules_forge import multigpu

    cpu = torch.device("cpu")
    devs2 = [cpu, cpu]
    dm = Flux(
        in_channels=4, out_channels=4, vec_in_dim=16, context_in_dim=32, hidden_size=96,
        mlp_ratio=2.0, num_heads=6, depth=2, depth_single_blocks=2, axes_dim=[4, 6, 6],
        theta=10000, patch_size=2, qkv_bias=True, guidance_embed=False, txt_ids_dims=[],
        dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast,
    )
    _init_weights(dm, seed=701)
    dm.eval()
    snap = _snapshot_params(dm)
    base_p = _make_patcher(dm)

    g = torch.Generator(device="cpu").manual_seed(702)
    x = torch.randn(1, 4, 4, 4, generator=g)
    t = torch.tensor([0.5])
    ctx = torch.randn(1, 5, 32, generator=g)
    y = torch.randn(1, 16, generator=g)
    with torch.no_grad():
        ref_out = dm(x, t, ctx, y=y)

    def _run_apply(tier_name: str, tp_bal: str = "Uniform"):
        p_req = types.SimpleNamespace(
            multigpu_cfg_split="Off",
            multigpu_tp_balance=tp_bal,
            multigpu_pp_microbatch="Auto (1F1B CFG/Batch/Tiles)",
            extra_generation_params={},
        )
        with mock.patch.object(multigpu, "cfg_split_max_gpus", return_value=1), \
             mock.patch.object(multigpu, "resolve_effective_shard_mode", return_value=(tier_name, devs2 if tier_name != "off" else [])):
            return multigpu.apply_multigpu(p_req, base_p), p_req

    # 1. Tier 3 Uniform -> consecutive Tier 3 Uniform MUST reuse same wrapper in O(1)
    sh_t3_a, req_a = _run_apply("tier3", "Uniform")
    assert sh_t3_a.tp_wrapper is not None
    assert sh_t3_a.tp_plan.partition.head_splits == [3, 3]
    assert "Tensor Parallel (Tier 3)" in req_a.extra_generation_params.get("MultiGPU sharding", "")
    sh_t3_b, req_b = _run_apply("tier3", "Uniform")
    assert sh_t3_b is not sh_t3_a
    assert sh_t3_b.model is sh_t3_a.model and sh_t3_b.tp_wrapper is sh_t3_a.tp_wrapper
    assert "Tensor Parallel (Tier 3)" in req_b.extra_generation_params.get("MultiGPU sharding", "")

    # 2. Switch live to Tier 3 Asymmetric "2:1" without manual unshard
    sh_t3_asym, _ = _run_apply("tier3", "2:1")
    assert sh_t3_asym.tp_wrapper is not sh_t3_a.tp_wrapper
    assert sh_t3_asym.tp_plan.partition.head_splits == [4, 2]
    sh_t3_asym.tp_wrapper.start_pool()
    try:
        with torch.no_grad():
            torch.testing.assert_close(sh_t3_asym.model.diffusion_model(x, t, ctx, y=y), ref_out, rtol=1e-4, atol=1e-4)
    finally:
        sh_t3_asym.tp_wrapper.stop_pool()

    # 3. Switch live to Tier 2 PP without manual unshard -> consecutive Tier 2 PP reuses executor on fresh clone
    sh_t2_a, _ = _run_apply("tier2")
    assert base_p.model.diffusion_model is dm
    assert sh_t2_a.shard_plan is not None
    sh_t2_b, _ = _run_apply("tier2")
    assert sh_t2_b is not sh_t2_a
    assert sh_t2_b.model is sh_t2_a.model and sh_t2_b.shard_plan is sh_t2_a.shard_plan
    assert sh_t2_b.model_options["pipeline_parallel_executor"] is sh_t2_a.model_options["pipeline_parallel_executor"]

    # 4. Switch live back to Off -> restores pristine diffusion_model with bitwise exact output
    sh_off, _ = _run_apply("off")
    assert sh_off.model.diffusion_model is dm
    assert not hasattr(dm, "_pp_restore_state")
    with torch.no_grad():
        torch.testing.assert_close(dm(x, t, ctx, y=y), ref_out, rtol=0, atol=0)
    _assert_params_unchanged(dm, snap, "After live apply_multigpu Off")


def test_apply_multigpu_dynamic_delegate_anchoring_and_o1_reuse() -> None:
    """Verify DynamicModelPatcher with a separate non_dynamic_delegate_model reuses Tier 3/Tier 2 in O(1) and evicts on Off."""
    from unittest import mock
    import comfy.model_management as mm
    from comfy.ldm.flux.model import Flux
    from modules_forge import multigpu

    cpu = torch.device("cpu")
    devs2 = [cpu, cpu]
    dyn_dm = Flux(
        in_channels=4, out_channels=4, vec_in_dim=16, context_in_dim=32, hidden_size=96,
        mlp_ratio=2.0, num_heads=6, depth=2, depth_single_blocks=2, axes_dim=[4, 6, 6],
        theta=10000, patch_size=2, qkv_bias=True, guidance_embed=False, txt_ids_dims=[],
        dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast,
    )
    _init_weights(dyn_dm, seed=711)
    dyn_dm.eval()
    del_dm = copy.deepcopy(dyn_dm).eval()

    dyn_patcher = _make_patcher(dyn_dm)
    del_patcher = _make_patcher(del_dm)
    dyn_patcher.is_dynamic = lambda: True
    dyn_patcher.non_dynamic_delegate_model = None

    child_patcher = dyn_patcher.clone()
    child_patcher.is_dynamic = lambda: True
    child_patcher.parent = dyn_patcher
    child_patcher.non_dynamic_delegate_model = None

    def _get_delegate():
        # Match DynamicUnetPatcher storing a (BaseModel, backup_tuple) tuple on root!
        dyn_patcher.non_dynamic_delegate_model = (del_patcher.model, ({}, {}, {}, set()))
        return del_patcher.clone()

    dyn_patcher.get_non_dynamic_delegate = _get_delegate
    child_patcher.get_non_dynamic_delegate = _get_delegate

    def _run_apply(tier_name: str):
        p_req = types.SimpleNamespace(
            multigpu_cfg_split="Off",
            multigpu_tp_balance="Uniform",
            multigpu_pp_microbatch="Auto (1F1B CFG/Batch/Tiles)",
            extra_generation_params={},
        )
        with mock.patch.object(multigpu, "cfg_split_max_gpus", return_value=1), \
             mock.patch.object(multigpu, "resolve_effective_shard_mode", return_value=(tier_name, devs2 if tier_name != "off" else [])):
            return multigpu.apply_multigpu(p_req, child_patcher), p_req

    # 1. Tier 3 on DynamicModelPatcher delegates to non_dynamic_delegate_model and reuses shards in O(1)
    sh_t3_a, _ = _run_apply("tier3")
    assert sh_t3_a.model is del_patcher.model
    assert sh_t3_a.model is not dyn_patcher.model
    assert sh_t3_a.tp_wrapper is not None
    sh_t3_b, _ = _run_apply("tier3")
    assert sh_t3_b is not sh_t3_a
    assert sh_t3_b.model is sh_t3_a.model and sh_t3_b.tp_wrapper is sh_t3_a.tp_wrapper

    # Register a fake LoadedModel entry for sh_t3_a to verify eviction on switch to Tier 2
    unloaded = []
    fake_lm = types.SimpleNamespace(model=sh_t3_a, model_unload=lambda: unloaded.append("t3"))
    mm.current_loaded_models.append(fake_lm)
    try:
        sh_t2_a, _ = _run_apply("tier2")
        assert unloaded == ["t3"], f"Expected retired Tier 3 LoadedModel eviction, got {unloaded}"
        assert fake_lm not in mm.current_loaded_models
        assert sh_t2_a.shard_plan is not None
        sh_t2_b, _ = _run_apply("tier2")
        assert sh_t2_b is not sh_t2_a
        assert sh_t2_b.model is sh_t2_a.model and sh_t2_b.shard_plan is sh_t2_a.shard_plan
        assert sh_t2_b.model_options["pipeline_parallel_executor"] is sh_t2_a.model_options["pipeline_parallel_executor"]

        fake_lm2 = types.SimpleNamespace(model=sh_t2_a, model_unload=lambda: unloaded.append("t2"))
        mm.current_loaded_models.append(fake_lm2)
        sh_off, _ = _run_apply("off")
        assert sh_off is child_patcher
        assert unloaded == ["t3", "t2"]
        assert fake_lm2 not in mm.current_loaded_models
        assert not hasattr(dyn_patcher.model, "_active_multigpu_shard_state")
        assert not hasattr(del_patcher.model, "_active_multigpu_shard_state")
    finally:
        for entry in (fake_lm,):
            if entry in mm.current_loaded_models:
                mm.current_loaded_models.remove(entry)


def test_tp_wrapper_preprocess_text_embeds_and_te_install_target_idempotency() -> None:
    """Verify TPModelWrapper delegates preprocess_text_embeds to shards[0] (not CPU orig_model) and TE wrapper restore/install is idempotent."""
    from comfy.ldm.anima.model import Anima, LLMAdapter
    from comfy.text_encoders.qwen35 import Qwen35Transformer, Qwen35Config
    from modules_forge import tp_sharding

    cpu = torch.device("cpu")
    devs2 = [cpu, cpu]

    # 1. Anima preprocess_text_embeds via TPModelWrapper MUST run on shards[0], never orig_model
    anima_dm = Anima(
        max_img_h=16, max_img_w=16, max_frames=4, patch_spatial=2, patch_temporal=1,
        concat_padding_mask=True, in_channels=4, out_channels=4, model_channels=64,
        num_blocks=2, num_heads=4, mlp_ratio=2.0, crossattn_emb_channels=32,
        pos_emb_cls="rope3d", use_adaln_lora=True, adaln_lora_dim=16,
        dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast,
    ).eval().requires_grad_(False)
    anima_dm.llm_adapter = LLMAdapter(
        source_dim=32, target_dim=32, model_dim=32, num_layers=1, num_heads=4,
        dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast,
    ).eval().requires_grad_(False)
    _init_weights(anima_dm, seed=721)
    g = torch.Generator(device="cpu").manual_seed(722)
    te_emb = torch.randn(1, 5, 32, generator=g)
    t5_ids = torch.randint(0, 32, (1, 5), generator=g)
    with torch.no_grad():
        ref_pre = anima_dm.preprocess_text_embeds(te_emb, t5_ids)

    p_anima = _make_patcher(anima_dm)
    sh_anima = tp_sharding.apply_tensor_parallel(p_anima, devs2, balance_mode="uniform", force_comm_backend="cpu_thread")
    assert sh_anima is not None and sh_anima.tp_wrapper is not None

    # Poison orig_model.preprocess_text_embeds to prove TPModelWrapper executes on shards[0]
    def _boom(*_a, **_kw):
        raise AssertionError("TPModelWrapper erroneously called orig_model.preprocess_text_embeds instead of shards[0]!")
    anima_dm.preprocess_text_embeds = _boom
    with torch.no_grad():
        got_pre = sh_anima.model.diffusion_model.preprocess_text_embeds(te_emb, t5_ids)
    torch.testing.assert_close(got_pre, ref_pre, rtol=1e-5, atol=1e-5)
    tp_sharding.unshard_tp_model(sh_anima)

    # 2. TPTextEncoderWrapper restore_target() -> install_target() keeps init_kv_cache working across partially_load cycles
    q_cfg = Qwen35Config(
        vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, partial_rotary_factor=0.5,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
        conv_kernel_size=4, layer_types=["linear_attention", "full_attention"],
        final_norm=True, lm_head=True, mtp=False,
    )
    q_backbone = Qwen35Transformer(q_cfg, device="cpu", dtype=torch.float32, ops=comfy.ops.manual_cast).eval()
    _init_weights(q_backbone, seed=723)

    class _FakeQwenParent(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.model = m
            self.orig_called = 0
        def init_kv_cache(self, batch, max_cache_len, device, execution_dtype):
            self.orig_called += 1
            return self.model.init_kv_cache(batch, max_cache_len, device, execution_dtype)

    parent_mod = _FakeQwenParent(q_backbone)
    fake_clip = types.SimpleNamespace(
        cond_stage_model=parent_mod,
        patcher=ModelPatcher(parent_mod, load_device=cpu, offload_device=cpu),
    )
    sh_clip = tp_sharding.apply_te_tensor_parallel(fake_clip, devs2, balance_mode="uniform", force_comm_backend="cpu_thread")
    assert sh_clip is not None
    wrapper = sh_clip.patcher.tp_wrapper
    assert parent_mod.model is wrapper
    kv1 = parent_mod.init_kv_cache(1, 8, cpu, torch.float32)
    assert isinstance(kv1, tp_sharding.TPShardedKVCache)

    # Simulate partially_load temporary restore_target -> install_target cycle
    wrapper.restore_target()
    assert parent_mod.model is q_backbone
    wrapper.install_target()
    assert parent_mod.model is wrapper
    kv2 = parent_mod.init_kv_cache(1, 8, cpu, torch.float32)
    assert isinstance(kv2, tp_sharding.TPShardedKVCache)
    tp_sharding.unshard_tp_model(sh_clip.patcher)
    assert parent_mod.model is q_backbone


def test_coloaded_te_tp_and_moss_dit_tp_cfg1_to_cfg3_lifecycle() -> None:
    """Verify co-loaded TE TP (Qwen35) + MOSS DiT TP use dedicated TPGroups, survive CFG1->CFG3 comm lifecycles, and disable malloc_graph inside TP lockstep."""
    from comfy.ldm.moss_image.model import MOSSImage
    from comfy.text_encoders.qwen35 import Qwen35, Qwen35Config, Qwen35Transformer
    from modules_forge import tp_comm, tp_sharding

    cpu = torch.device("cpu")
    devs2 = [cpu, cpu]

    class _MiniQwen35(Qwen35):
        def __init__(self, cfg):
            nn.Module.__init__(self)
            self.num_layers = cfg.num_hidden_layers
            self.model = Qwen35Transformer(cfg, device="cpu", dtype=torch.float32, ops=OPS)
            self.mtp = self.dflash = self.visual = None
            self.generation_mode = False
            self.dtype = torch.float32

    q_cfg = Qwen35Config(
        vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, partial_rotary_factor=0.5,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
        linear_value_head_dim=8, conv_kernel_size=4,
        layer_types=["linear_attention", "full_attention"],
        final_norm=True, lm_head=True, mtp=False,
    )
    q_wrap = _MiniQwen35(q_cfg).eval()
    _init_weights(q_wrap, seed=731)

    moss = MOSSImage(
        dim=64, ffn_dim=128, num_heads=4, num_layers=2, text_dim=64,
        latent_channels=16, fused_qkv=True, dtype=torch.float32, device="cpu", operations=OPS,
    ).eval()
    _init_weights(moss, seed=732)

    g = torch.Generator(device="cpu").manual_seed(733)
    pos_ids = torch.randint(1, 60, (1, 7), generator=g)
    neg_ids = torch.randint(1, 60, (1, 4), generator=g)
    x_lat = torch.randn(1, 16, 4, 4, generator=g)
    t_step = torch.tensor([0.5])

    with torch.no_grad():
        ref_pos, _ = q_wrap.model(pos_ids)
        ref_neg, _ = q_wrap.model(neg_ids)
        ref_cond = moss(x_lat, t_step, ref_pos)
        ref_uncond = moss(x_lat, t_step, ref_neg)

    tp_te = tp_sharding.apply_te_tensor_parallel(
        _FakeCLIP(q_wrap), devs2, balance_mode="uniform", force_comm_backend="cpu_thread"
    )
    tp_dit = tp_sharding.apply_tensor_parallel(
        _make_patcher(moss), devs2, balance_mode="uniform", force_comm_backend="cpu_thread"
    )
    assert tp_te is not None and tp_dit is not None
    te_w = tp_te.patcher.tp_wrapper
    dit_w = tp_dit.tp_wrapper
    assert te_w.tp_group is not dit_w.tp_group
    assert te_w.tp_group.group_id != dit_w.tp_group.group_id

    # Instrument both comms to mirror TPNCCLComm strict init/destroy lifecycle (fail if all_reduce runs after destroy!).
    mg_states_in_lockstep: list[bool] = []

    def _instrument_comm(group: tp_comm.TPGroup) -> dict[str, Any]:
        comm = group.comm
        state = {"active": [False] * group.world_size}
        orig_init = comm.init_rank_on_thread
        orig_destroy = comm.destroy_rank_on_thread
        orig_ar = comm.all_reduce_rank

        def _init(rank: int) -> None:
            orig_init(rank)
            state["active"][rank] = True

        def _destroy(rank: int) -> None:
            state["active"][rank] = False
            orig_destroy(rank)

        def _ar(x: torch.Tensor, rank: int, stream: Any = None) -> torch.Tensor:
            assert state["active"][rank], f"TPGroup {group.group_id} rank {rank} all_reduce called while communicator destroyed!"
            # Verify malloc_graph_enabled returns False inside TP lockstep even if aimdo/cuda were enabled.
            with patch.object(comfy.memory_management, "aimdo_enabled", True), \
                 patch.object(comfy.model_management, "is_device_cuda", return_value=True):
                mg_states_in_lockstep.append(comfy.model_prefetch.malloc_graph_enabled(torch.device("cuda", 0)))
            return orig_ar(x, rank, stream=stream)

        comm.init_rank_on_thread = _init
        comm.destroy_rank_on_thread = _destroy
        comm.all_reduce_rank = _ar
        return state

    te_state = _instrument_comm(te_w.tp_group)
    dit_state = _instrument_comm(dit_w.tp_group)

    try:
        with torch.no_grad():
            # CFG=1 run 1: TE encodes PROMPT (stays started), DiT runs 1 pass and calls stop_pool() (ON_CLEANUP).
            got_pos, _ = tp_te.cond_stage_model.model(pos_ids)
            torch.testing.assert_close(got_pos, ref_pos, rtol=1e-4, atol=1e-4)
            assert te_w.is_pool_started and all(te_state["active"])

            dit_w.start_pool()
            out_c1_a = tp_dit.model.diffusion_model(x_lat, t_step, got_pos)
            dit_w.stop_pool()
            assert not any(dit_state["active"])
            # DiT stop_pool MUST NOT have destroyed TE's active communicators!
            assert te_w.is_pool_started and all(te_state["active"])

            # CFG=1 run 2: DiT runs again (cached prompt) and calls stop_pool() again.
            dit_w.start_pool()
            out_c1_b = tp_dit.model.diffusion_model(x_lat, t_step, got_pos)
            dit_w.stop_pool()
            torch.testing.assert_close(out_c1_a, ref_cond, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(out_c1_b, ref_cond, rtol=1e-4, atol=1e-4)

            # CFG=3: TE encodes NEG without restarting pool, then DiT runs cond (L=7) and uncond (L=4) back-to-back!
            got_neg, _ = tp_te.cond_stage_model.model(neg_ids)
            torch.testing.assert_close(got_neg, ref_neg, rtol=1e-4, atol=1e-4)

            dit_w.start_pool()
            out_c3_cond = tp_dit.model.diffusion_model(x_lat, t_step, got_pos)
            out_c3_uncond = tp_dit.model.diffusion_model(x_lat, t_step, got_neg)
            dit_w.stop_pool()
            torch.testing.assert_close(out_c3_cond, ref_cond, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(out_c3_uncond, ref_uncond, rtol=1e-4, atol=1e-4)

        assert mg_states_in_lockstep and all(v is False for v in mg_states_in_lockstep)
    finally:
        te_gid = te_w.tp_group.group_id
        dit_gid = dit_w.tp_group.group_id
        tp_sharding.unshard_tp_model(tp_dit)
        tp_sharding.unshard_tp_model(tp_te)
        assert te_gid not in tp_comm._TP_GROUPS
        assert dit_gid not in tp_comm._TP_GROUPS


def test_tier3_tp_ideogram4_and_minimax_h3_symmetric_and_asymmetric() -> None:
    from comfy.ldm.ideogram4.model import Ideogram4Transformer2DModel
    from comfy.ldm.minimax.model import MiniMaxH3ImageModel, MiniMaxH3Model

    devs2 = [torch.device("cpu"), torch.device("cpu")]
    g = torch.Generator(device="cpu").manual_seed(800)

    def _run_tp_check(dm, run_fn, modes, label="", latent_channels=4):
        snap = _snapshot_params(dm)
        assert tp_sharding.supports_tp_diffusion(dm), f"{label}: supports_tp_diffusion should be True"
        with torch.no_grad():
            ref = run_fn(dm)
        for mode, weights in modes:
            base_p = _make_patcher(dm, latent_channels=latent_channels)
            tp_p = tp_sharding.apply_tensor_parallel(
                base_p, devs2, balance_mode=mode, device_weights=weights, force_comm_backend="cpu_thread"
            )
            assert tp_p is not None and tp_p.tp_wrapper is not None
            tp_p.tp_wrapper.start_pool()
            try:
                with torch.no_grad():
                    got = run_fn(tp_p.model.diffusion_model)
                if isinstance(ref, (list, tuple)):
                    for r_t, g_t in zip(ref, got):
                        max_diff = (g_t - r_t).abs().max().item()
                        assert max_diff < 1e-4, f"{label} ({mode}): max_diff={max_diff}"
                else:
                    max_diff = (got - ref).abs().max().item()
                    assert max_diff < 1e-4, f"{label} ({mode}): max_diff={max_diff}"
            finally:
                tp_sharding.unshard_tp_model(tp_p)
            _assert_params_unchanged(dm, snap, f"{label} ({mode})")

    # 1. Ideogram4Transformer2DModel (6 heads -> uniform [3,3] & asymmetric 2:1 [4,2])
    ideo = Ideogram4Transformer2DModel(
        in_channels=16, num_layers=2, num_attention_heads=6, attention_head_dim=16,
        intermediate_size=192, adaln_dim=32, llm_features_dim=32,
        rope_theta=10000, mrope_section=(2, 3, 3), norm_eps=1e-5,
        dtype=torch.float32, device="cpu", operations=OPS,
    ).eval()
    _init_weights(ideo, seed=801)
    assert tp_sharding.detect_tp_diffusion_family(ideo) == "ideogram4"
    xi = torch.randn(1, 16, 2, 2, generator=g)
    ti = torch.tensor([0.5])
    ci = torch.randn(1, 4, 32, generator=g)
    _run_tp_check(ideo, lambda m: m(xi, ti, ci), (("uniform", None), ("manual", [2.0, 1.0])), label="Ideogram4", latent_channels=16)

    # Verify norm_q/norm_k remain replicated on Ideogram4 shards
    p_ideo = tp_sharding.apply_tensor_parallel(
        _make_patcher(ideo, latent_channels=16), devs2, balance_mode="manual", device_weights=[2.0, 1.0], force_comm_backend="cpu_thread"
    )
    try:
        assert p_ideo.tp_plan.partition.head_splits == [4, 2]
        assert p_ideo.tp_plan.partition.ffn_splits == [128, 64]
        for sh in p_ideo.tp_wrapper.shards:
            assert sh.layers[0].attention.norm_q.weight.shape == (16,)
            assert sh.layers[0].attention.norm_k.weight.shape == (16,)
    finally:
        tp_sharding.unshard_tp_model(p_ideo)

    # 2. MiniMaxH3ImageModel (6 heads -> uniform [3,3] & asym 2:1 [4,2], gate_compress=True, token_refiner replicated)
    mm_img = MiniMaxH3ImageModel(
        pdd_sigmas=[1.0, 0.0], pdd_steps=1,
        hidden_size=192, num_layers=2, token_refiner_num_layers=1,
        num_attention_heads=6, attention_head_dim=32, ffn_hidden_size=192,
        latents_dim=4, patch_size=(1, 2, 2), text_dim=32,
        timestep_input_dim=32, time_embed_hidden_size=64, time_embed_dim=32,
        rope_inv_freq_len=4, gate_compress=True,
        dtype=torch.float32, device="cpu", operations=OPS,
    ).eval().requires_grad_(False)
    _init_weights(mm_img, seed=802)
    with torch.no_grad():
        mm_img.rope.inv_freq.copy_(torch.linspace(0.01, 0.5, 4))
    assert tp_sharding.detect_tp_diffusion_family(mm_img) == "minimax_h3"
    xh = torch.randn(1, 4, 1, 4, 4, generator=g)
    th = torch.tensor([500.0])
    ch = torch.randn(1, 4, 32, generator=g)
    _run_tp_check(mm_img, lambda m: m(xh, th, ch), (("uniform", None), ("manual", [2.0, 1.0])), label="MiniMaxH3Image", latent_channels=4)

    # Verify to_gate_compress sliced col-parallel, q_norm/k_norm replicated, token_refiner replicated
    p_mm = tp_sharding.apply_tensor_parallel(
        _make_patcher(mm_img, latent_channels=4), devs2, balance_mode="manual", device_weights=[2.0, 1.0], force_comm_backend="cpu_thread"
    )
    try:
        assert p_mm.tp_plan.partition.head_splits == [4, 2]
        assert p_mm.tp_plan.partition.ffn_splits == [128, 64]
        for r_idx, (sh, h_r) in enumerate(zip(p_mm.tp_wrapper.shards, (4, 2))):
            attn = sh.blocks[0].attn
            assert attn.heads == h_r
            assert attn.to_gate_compress.out_features == h_r * 32
            assert attn.q_norm.weight.shape == (32,)
            assert attn.k_norm.weight.shape == (32,)
            # token_refiner stays unsharded/replicated on every rank
            assert not isinstance(sh.token_refiner.blocks[0].attn.qkv_proj, tp_sharding.ColumnParallelLinear)
            assert sh.token_refiner.blocks[0].attn.qkv_proj.out_features == 192 * 3
            assert sh.token_refiner.blocks[0].mlp.fc1.out_features == 192 * 2
    finally:
        tp_sharding.unshard_tp_model(p_mm)

    # 3. MiniMaxH3Model (video + audio with audio_scale != 1.0 to verify _TPRankModule preserves forward pre/post!)
    mm_av = MiniMaxH3Model(
        hidden_size=192, num_layers=1, token_refiner_num_layers=1,
        num_attention_heads=6, attention_head_dim=32, ffn_hidden_size=192,
        latents_dim=4, audio_latents_dim=8, patch_size=(1, 2, 2), text_dim=32,
        timestep_input_dim=32, time_embed_hidden_size=64, time_embed_dim=32,
        rope_inv_freq_len=4, gate_compress=False,
        dtype=torch.float32, device="cpu", operations=OPS,
    ).eval().requires_grad_(False)
    _init_weights(mm_av, seed=803)
    with torch.no_grad():
        mm_av.rope.inv_freq.copy_(torch.linspace(0.01, 0.5, 4))
    xv = torch.randn(1, 4, 1, 4, 4, generator=g)
    xa = torch.randn(1, 8, 2, 3, generator=g)
    _run_tp_check(
        mm_av,
        lambda m: m([xv, xa], th, ch, minimax_payload={"audio_scale": 1.25}),
        (("uniform", None),),
        label="MiniMaxH3AV",
        latent_channels=4,
    )


def test_tier3_tp_minimax_h3_asym_w4a8_swiglu_and_chunked_mlp() -> None:
    """Exercise AsymW4A8Int8Layout zero-dequant slicing + RowParallelLinear.linear_input_act('swiglu') + MLP chunking + misalign fallback."""
    from comfy.ldm.minimax import model as mm_mod
    from comfy.quant_ops import AsymW4A8Int8Layout

    g = torch.Generator(device="cpu").manual_seed(810)
    devs2 = [torch.device("cpu"), torch.device("cpu")]

    def _make_w4a8_qt(n: int, k: int, *, symmetric: bool) -> QuantizedTensor:
        w_f32 = (torch.randn(n, k, generator=g) * 0.05).to(torch.float32)
        qdata, params = AsymW4A8Int8Layout.quantize(
            w_f32,
            group_size=16,
            convrot_groupsize=256,
            symmetric=symmetric,
            scale_dtype=torch.float8_e4m3fn,
            codebook=symmetric,
            bits=4,
        )
        return QuantizedTensor(qdata, "AsymW4A8Int8Layout", params)

    # Build a 1-block MiniMaxH3ImageModel where inner = 6*128 = 768, ffn = 768 -> 2:1 gives [512, 256] (256-aligned!)
    dm = mm_mod.MiniMaxH3ImageModel(
        pdd_sigmas=[1.0, 0.0], pdd_steps=1,
        hidden_size=768, num_layers=1, token_refiner_num_layers=1,
        num_attention_heads=6, attention_head_dim=128, ffn_hidden_size=768,
        latents_dim=4, patch_size=(1, 2, 2), text_dim=32,
        timestep_input_dim=32, time_embed_hidden_size=64, time_embed_dim=32,
        rope_inv_freq_len=4, gate_compress=False,
        dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast,
    ).eval().requires_grad_(False)
    _init_weights(dm, seed=811)
    with torch.no_grad():
        dm.rope.inv_freq.copy_(torch.linspace(0.01, 0.5, 4))
        blk0 = dm.blocks[0]
        # Mix symmetric (no correction) and asymmetric (transposed correction) W4A8 weights!
        blk0.attn.qkv_proj.weight = nn.Parameter(_make_w4a8_qt(768 * 3, 768, symmetric=True), requires_grad=False)
        blk0.attn.out_proj.weight = nn.Parameter(_make_w4a8_qt(768, 768, symmetric=False), requires_grad=False)
        blk0.mlp.fc1.weight = nn.Parameter(_make_w4a8_qt(768 * 2, 768, symmetric=True), requires_grad=False)
        blk0.mlp.fc2.weight = nn.Parameter(_make_w4a8_qt(768, 768, symmetric=True), requires_grad=False)
        # Also quantize token_refiner to verify frozen-dataclass _clone_tensor_safe works on replicated W4A8!
        dm.token_refiner.blocks[0].mlp.fc2.weight = nn.Parameter(_make_w4a8_qt(768, 768, symmetric=False), requires_grad=False)

    xh = torch.randn(1, 4, 1, 4, 4, generator=g)
    th = torch.tensor([500.0])
    ch = torch.randn(1, 4, 32, generator=g)
    with torch.no_grad():
        ref_out = dm(xh, th, ch)

    # Test BOTH normal and MLP_CHUNK_TOKENS-forced chunking with asymmetric 2:1 [512, 256] split!
    tp_p = tp_sharding.apply_tensor_parallel(
        _make_patcher(dm, latent_channels=4), devs2, balance_mode="manual", device_weights=[2.0, 1.0], force_comm_backend="cpu_thread"
    )
    assert tp_p is not None
    assert tp_p.tp_plan.partition.alignment == 256
    assert tp_p.tp_plan.partition.hidden_splits() == [512, 256]
    assert tp_p.tp_plan.partition.ffn_splits == [512, 256]

    # Verify zero-dequant preservation on all sharded weights and exact slice shapes
    for sh, split_w, (s0, s1) in zip(tp_p.tp_wrapper.shards, (512, 256), ((0, 512), (512, 768))):
        qkv_w = sh.blocks[0].attn.qkv_proj.linear.weight
        o_w = sh.blocks[0].attn.out_proj.linear.weight
        fc1_w = sh.blocks[0].mlp.fc1.linear.weight
        fc2_w = sh.blocks[0].mlp.fc2.linear.weight
        for wt in (qkv_w, o_w, fc1_w, fc2_w):
            assert isinstance(wt, QuantizedTensor) and wt._layout_cls == "AsymW4A8Int8Layout"
        assert tuple(qkv_w._params.orig_shape) == (3 * split_w, 768)
        assert tuple(o_w._params.orig_shape) == (768, split_w)
        assert o_w._params.correction is not None and tuple(o_w._params.correction.shape) == (split_w // 16, 768)
        assert tuple(fc1_w._params.orig_shape) == (2 * split_w, 768)
        assert tuple(fc2_w._params.orig_shape) == (768, split_w)
        # Replicated token_refiner W4A8 weight cloned without FrozenInstanceError and unaliased
        tr_w = sh.token_refiner.blocks[0].mlp.fc2.weight
        assert isinstance(tr_w, QuantizedTensor) and tr_w._qdata.data_ptr() != dm.token_refiner.blocks[0].mlp.fc2.weight._qdata.data_ptr()

    tp_p.tp_wrapper.start_pool()
    try:
        with torch.no_grad():
            got_normal = tp_p.model.diffusion_model(xh, th, ch)
            # Force DiTBlock MLP_CHUNK_TOKENS chunking path (h.shape[0] = 8 > 2)!
            with patch.object(mm_mod, "MLP_CHUNK_TOKENS", 2):
                got_chunked = tp_p.model.diffusion_model(xh, th, ch)
        # Dynamic INT8 activation quant on K=512+256 vs K=768 matches closely (cosine > 0.99)
        cos_n = torch.nn.functional.cosine_similarity(got_normal.flatten(), ref_out.flatten(), dim=0).item()
        cos_c = torch.nn.functional.cosine_similarity(got_chunked.flatten(), ref_out.flatten(), dim=0).item()
        assert cos_n > 0.99, f"MiniMaxH3 W4A8 TP cosine too low: {cos_n}"
        assert cos_c > 0.99, f"MiniMaxH3 W4A8 chunked MLP TP cosine too low: {cos_c}"
        torch.testing.assert_close(got_chunked, got_normal, rtol=1e-4, atol=1e-4)
    finally:
        tp_sharding.unshard_tp_model(tp_p)

    # Misalignment fallback check: 4 devices on hidden=768 -> 192 % 256 != 0 -> apply_tensor_parallel MUST return None!
    tp_unaligned = tp_sharding.apply_tensor_parallel(
        _make_patcher(dm, latent_channels=4), [torch.device("cpu")] * 4, balance_mode="uniform", force_comm_backend="cpu_thread"
    )
    assert tp_unaligned is None, "Expected apply_tensor_parallel to return None when AsymW4A8Int8Layout cannot align to 256"


def test_ace_music_flash_tier3_fallback_to_tier2_and_vram_pool_audit() -> None:
    from comfy.ldm.ace import music_flash
    from comfy.text_encoders.qwen35 import Qwen35Config

    tiny_cfg = Qwen35Config(
        vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, partial_rotary_factor=0.5,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
        linear_value_head_dim=8, conv_kernel_size=4,
        layer_types=["linear_attention", "full_attention"],
        final_norm=False, lm_head=False, mtp=False,
    )
    with patch.object(music_flash, "Qwen35Config", return_value=tiny_cfg):
        dm = music_flash.AceMusicFlashDiT(device="cpu", dtype=torch.float32, operations=OPS)

    # Tier 3 must reject AceMusicFlashDiT; multigpu prefixes must route PP=True, TP=False
    assert tp_sharding.supports_tp_diffusion(dm) is False
    assert multigpu._model_supports_tp("AceMusicFlashDiT", dm) is False
    assert any("acemusicflash".startswith(p) for p in multigpu._PP_SUPPORTED_FAMILY_PREFIXES)
    assert any("ace_music_flash".startswith(p) for p in multigpu._PP_SUPPORTED_FAMILY_PREFIXES)
    assert not any("acemusicflash".startswith(p) for p in multigpu._TP_SUPPORTED_FAMILY_PREFIXES)
    assert not any("ace_music_flash".startswith(p) for p in multigpu._TP_SUPPORTED_FAMILY_PREFIXES)
    assert multigpu._model_supports_pp("acemusicflash", dm) is True
    assert multigpu._model_supports_pp("ace_music_flash", None, family="ace_music_flash") is True
    assert multigpu._model_supports_tp("acemusicflash", None, family="acemusicflash") is False
    assert multigpu._model_supports_tp("ace_music_flash", None, family="ace_music_flash") is False

    # resolve_effective_shard_mode in tier3 MUST fall back to tier2 for AceMusicFlashDiT
    p_req = types.SimpleNamespace(multigpu_shard_mode="Tensor Parallel (Tier 3)", multigpu_shard_devices="Auto (All GPUs)")
    patcher = _make_patcher(dm)
    patcher.load_device = torch.device("cuda", 0)
    with patch.object(multigpu, "resolve_shard_devices", return_value=[torch.device("cuda", 0), torch.device("cuda", 1)]):
        tier, devs = multigpu.resolve_effective_shard_mode(p_req, patcher, family="acemusicflash")
    assert tier == "tier2" and len(devs) == 2

    # Tier 1 Virtual VRAM Pool read-only audit: discovers dm.layers and pins silence_latents + prepare() prelude on primary
    blocks = vram_pool.InterGPUOffloadPlanner.discover_ordered_blocks(dm)
    assert len(blocks) == len(dm.layers) and all(a is b for a, b in zip(blocks, dm.layers))
    plan = vram_pool.InterGPUOffloadPlanner.build_plan(
        patcher,
        vram_pool.VirtualVRAMConfig(compute_device=torch.device("cpu"), pool_devices=[torch.device("cpu")]),
        free_memory_fn=lambda _d: 0,
    )
    assert "diffusion_model.silence_latents" not in plan.module_device_map
    for prelude_key in (
        "diffusion_model.target_proj",
        "diffusion_model.src_proj",
        "diffusion_model.proj_in",
        "diffusion_model.prompt_proj",
        "diffusion_model.lyric_proj",
        "diffusion_model.embeddings.time_embed",
        "diffusion_model.embeddings.mask_embed",
        "diffusion_model.embeddings.hk_music_token_embed",
        "diffusion_model.embeddings.hk_music_token_pair_proj",
        "diffusion_model.vocal_ref_encoder",
    ):
        assert not any(k.startswith(prelude_key) for k in plan.module_device_map), f"Prelude module {prelude_key} unexpectedly offloaded!"


def test_qwen3vl_32b_te_pp_and_te_tp_parity() -> None:
    from comfy.text_encoders.llama import Qwen3VL_32BConfig
    from comfy.text_encoders.qwen3vl import QWEN3VL_CONFIGS, QWEN3VL_VISION, Qwen3VL
    from modules_forge import pp_text_encoders

    # 1. Verify real Qwen3VL_32BConfig GQA + 256-aligned int8_convrot planning (sym + asym 2:1 5090+5080)
    real_cfg = Qwen3VL_32BConfig()
    assert real_cfg.final_norm is False and real_cfg.lm_head is False
    assert real_cfg.num_hidden_layers == 50
    assert real_cfg.num_attention_heads == 64 and real_cfg.num_key_value_heads == 8
    devs2 = [torch.device("cpu"), torch.device("cpu")]
    p_sym = tp_slicer.TPPlanner.plan_partition(
        devs2,
        num_heads=real_cfg.num_attention_heads,
        num_kv_heads=real_cfg.num_key_value_heads,
        head_dim=real_cfg.head_dim,
        ffn_dim=real_cfg.intermediate_size,
        balance_mode="uniform",
        quant_formats=["int8_convrot"],
    )
    assert p_sym.alignment == 256
    assert p_sym.head_splits == [32, 32] and p_sym.kv_splits == [4, 4]
    assert [h // k for h, k in zip(p_sym.head_splits, p_sym.kv_splits)] == [8, 8]
    assert p_sym.ffn_splits == [12800, 12800]

    p_21 = tp_slicer.TPPlanner.plan_partition(
        devs2,
        num_heads=real_cfg.num_attention_heads,
        num_kv_heads=real_cfg.num_key_value_heads,
        head_dim=real_cfg.head_dim,
        ffn_dim=real_cfg.intermediate_size,
        balance_mode="auto",
        device_weights=[2.0, 1.0],
        quant_formats=["int8_convrot"],
    )
    assert p_21.alignment == 256
    assert p_21.head_splits == [40, 24] and p_21.kv_splits == [5, 3]
    assert [h // k for h, k in zip(p_21.head_splits, p_21.kv_splits)] == [8, 8]
    assert p_21.ffn_splits == [17152, 8448]

    # 2. Miniature Qwen3VL(Qwen3VL_32BConfig) preserving final_norm=False, lm_head=False, heads/kv_heads=8!
    from dataclasses import dataclass, field as dc_field

    @dataclass
    class _MiniQwen3VL32BConfig(Qwen3VL_32BConfig):
        vocab_size: int = 64
        hidden_size: int = 64
        intermediate_size: int = 128
        num_hidden_layers: int = 4
        num_attention_heads: int = 24
        num_key_value_heads: int = 3
        head_dim: int = 16
        rope_dims: list = dc_field(default_factory=lambda: [2, 3, 3])

    class _MiniQwen3VL32B(Qwen3VL):
        model_type = "qwen3vl_32b"

    mini_vis = dict(hidden_size=16, intermediate_size=32, depth=1, deepstack_visual_indexes=[0], num_heads=2, num_position_embeddings=16)
    with patch.dict(QWEN3VL_CONFIGS, {"qwen3vl_32b": _MiniQwen3VL32BConfig}), \
         patch.dict(QWEN3VL_VISION, {"qwen3vl_32b": mini_vis}):
        q_wrap = _MiniQwen3VL32B({}, torch.float32, "cpu", OPS).eval()

    assert q_wrap.model.norm is None
    assert not hasattr(q_wrap.model, "lm_head")
    _init_weights(q_wrap, seed=820)
    prompt = torch.tensor([[3, 17, 9, 41]], dtype=torch.long)
    with torch.no_grad():
        ref_h, ref_i = q_wrap.model(prompt, intermediate_output=-2)
        ref_all_h, ref_all_i = q_wrap.model(prompt, intermediate_output="all")

    # 2a. TE PP check (distinct virtual CUDA labels + CPU transfer hook — zero CUDA init!)
    assert pp_text_encoders.supports_pp_text_encoder(q_wrap) is True
    assert pp_text_encoders.detect_te_family(q_wrap) == "llama"
    v_devs = [torch.device("cuda", 0), torch.device("cuda", 1)]
    pp_clip = pp_text_encoders.apply_te_pipeline_parallel(
        _FakeCLIP(q_wrap), v_devs, reserve_bytes=0, free_memory_fn=lambda _d: 1 * GIB
    )
    assert pp_clip is not None
    hops: list[tuple[torch.device, str | None]] = []
    pp_clip.cond_stage_model.model._pp_transfer_hook = lambda t, target_dev, tag=None: (hops.append((target_dev, tag)), t)[1]
    try:
        plan = pp_clip.patcher.shard_plan
        assert plan.epilogue_modules == []
        assert any("visual" in m for m in plan.prelude_modules)
        assert plan.stage_devices == v_devs
        with torch.no_grad():
            got_pp_h, got_pp_i = pp_clip.cond_stage_model.model(prompt, intermediate_output=-2)
            got_pp_all_h, got_pp_all_i = pp_clip.cond_stage_model.model(prompt, intermediate_output="all")
        assert any(d == v_devs[1] for d, _ in hops), f"Expected stage hop to {v_devs[1]}, got {hops}"
        torch.testing.assert_close(got_pp_h, ref_h, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(got_pp_i, ref_i, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(got_pp_all_h, ref_all_h, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(got_pp_all_i, ref_all_i, rtol=1e-4, atol=1e-4)
    finally:
        if hasattr(pp_clip.cond_stage_model.model, "_pp_transfer_hook"):
            delattr(pp_clip.cond_stage_model.model, "_pp_transfer_hook")
        pp_text_encoders.unshard_te_pipeline_parallel(pp_clip)

    # 2b. TE TP check (symmetric + asymmetric 2:1 preserving GQA ratio=8!)
    assert tp_sharding.supports_tp_text_encoder(q_wrap) is True
    assert tp_sharding.detect_tp_te_family(q_wrap) == "llama"
    snap = _snapshot_params(q_wrap.model)
    for mode, weights in (("uniform", None), ("manual", [2.0, 1.0])):
        tp_clip = tp_sharding.apply_te_tensor_parallel(
            _FakeCLIP(q_wrap), devs2, balance_mode=mode, device_weights=weights, force_comm_backend="cpu_thread"
        )
        assert tp_clip is not None
        part = tp_clip.patcher.tp_plan.partition
        assert [h // k for h, k in zip(part.head_splits, part.kv_splits)] == [8, 8]
        if weights is not None:
            assert part.kv_splits == [2, 1] and part.head_splits == [16, 8]
        assert tp_clip.cond_stage_model.model.norm is None
        tp_clip.patcher.tp_wrapper.start_pool()
        try:
            with torch.no_grad():
                got_tp_h, got_tp_i = tp_clip.cond_stage_model.model(prompt, intermediate_output=-2)
                got_tp_all_h, got_tp_all_i = tp_clip.cond_stage_model.model(prompt, intermediate_output="all")
            torch.testing.assert_close(got_tp_h, ref_h, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(got_tp_i, ref_i, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(got_tp_all_h, ref_all_h, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(got_tp_all_i, ref_all_i, rtol=1e-4, atol=1e-4)
        finally:
            tp_sharding.unshard_tp_model(tp_clip)
        _assert_params_unchanged(q_wrap.model, snap, f"Qwen3VL_32B TE TP ({mode})")


# ---------------------------------------------------------------------------
# 6c. Cross-Audit Regressions: Cached Request Isolation, TE TP Weights, TE Reloads
# ---------------------------------------------------------------------------


def test_apply_multigpu_cached_reuse_preserves_request_easycache_transitions() -> None:
    """Cached PP/TP sharding must preserve persistent shards without recycling stale per-request EasyCache state."""
    from unittest import mock
    from comfy.ldm.flux.model import Flux
    from modules_forge import easycache_option, multigpu

    cpu = torch.device("cpu")
    devs2 = [cpu, cpu]

    def _cache_thresholds(patcher):
        topts = (getattr(patcher, "model_options", None) or {}).get("transformer_options") or {}
        return {k: getattr(v, "reuse_threshold", None) for k, v in topts.items() if "cache" in k.lower()}

    transitions = [
        (("Off", 0.2), ("EasyCache", 0.2)),
        (("EasyCache", 0.2), ("Off", 0.2)),
        (("EasyCache", 0.2), ("EasyCache", 0.8)),
    ]
    for tier in ("tier2", "tier3"):
        for first, second in transitions:
            dm = Flux(
                in_channels=4, out_channels=4, vec_in_dim=16, context_in_dim=32, hidden_size=96,
                mlp_ratio=2.0, num_heads=6, depth=2, depth_single_blocks=2, axes_dim=[4, 6, 6],
                theta=10000, patch_size=2, qkv_bias=True, guidance_embed=False, txt_ids_dims=[],
                dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast,
            )
            _init_weights(dm, seed=701)
            dm.eval()
            base = _make_patcher(dm)
            try:
                results = []
                for mode, threshold in (first, second):
                    p = types.SimpleNamespace(
                        multigpu_cfg_split="Off",
                        multigpu_tp_balance="Uniform",
                        multigpu_pp_microbatch="Auto (1F1B CFG/Batch/Tiles)",
                        extra_generation_params={},
                        easycache_mode=mode,
                        easycache_reuse_threshold=threshold,
                    )
                    candidate = easycache_option.apply_to_unet(p, base)
                    expected = _cache_thresholds(candidate)
                    with mock.patch.object(multigpu, "cfg_split_max_gpus", return_value=1), \
                         mock.patch.object(multigpu, "resolve_effective_shard_mode", return_value=(tier, devs2)):
                        res = multigpu.apply_multigpu(p, candidate)
                    assert _cache_thresholds(res) == expected, (
                        f"{tier} {first}->{second} ({mode},{threshold}): expected {expected}, got {_cache_thresholds(res)}"
                    )
                    results.append(res)
                r0, r1 = results
                assert r1 is not r0
                assert r1.model is r0.model
                if tier == "tier2":
                    assert r1.shard_plan is r0.shard_plan
                    assert r1.model_options["pipeline_parallel_executor"] is r0.model_options["pipeline_parallel_executor"]
                else:
                    assert r1.tp_wrapper is r0.tp_wrapper
                    assert r1.tp_plan is r0.tp_plan
                # Stored template must not pin stale request-scoped EasyCache holders.
                state = multigpu._get_active_shard_state(base)
                assert state is not None
                assert _cache_thresholds(state["patcher"]) == {}
            finally:
                multigpu._clear_active_diffusion_sharding(base)


def test_apply_te_sharding_forwards_custom_tp_device_weights() -> None:
    """multigpu.apply_te_sharding must forward parsed custom TP balance weights (e.g. '2:1') to apply_te_tensor_parallel."""
    from unittest import mock
    from comfy.text_encoders.llama import BaseGenerate, BaseLlama, Llama2_, Llama2Config
    from modules import shared
    from modules_forge import multigpu

    cpu = torch.device("cpu")
    devs2 = [cpu, cpu]

    class _MiniLlama6(BaseLlama, BaseGenerate, nn.Module):
        def __init__(self):
            super().__init__()
            cfg = Llama2Config(
                vocab_size=64, hidden_size=96, intermediate_size=192, num_hidden_layers=2,
                num_attention_heads=6, num_key_value_heads=6, rms_norm_eps=1e-6,
                rope_theta=10000.0, transformer_type="llama", final_norm=True, lm_head=True,
            )
            cfg.head_dim = 16
            self.num_layers = cfg.num_hidden_layers
            self.model = Llama2_(cfg, device="cpu", dtype=torch.float32, ops=OPS)
            self.dtype = torch.float32

    wrap = _MiniLlama6()
    _init_weights(wrap, seed=509)
    wrap.eval()
    clip = _FakeCLIP(wrap)
    clip.patcher.load_device = torch.device("meta:0")
    opts = types.SimpleNamespace(multigpu_te_shard_mode="Tensor Parallel", multigpu_tp_balance="2:1")
    with mock.patch.object(shared, "opts", opts), \
         mock.patch.object(multigpu, "is_available", return_value=True), \
         mock.patch.object(multigpu, "resolve_shard_devices", return_value=devs2):
        sharded = multigpu.apply_te_sharding(clip)
    try:
        assert sharded is not None and getattr(sharded.patcher, "tp_plan", None) is not None
        assert sharded.patcher.tp_plan.partition.head_splits == [4, 2]
    finally:
        tp_sharding.unshard_tp_model(sharded)


def test_apply_multigpu_torch_compile_pp_tp_on_on_off_on_lifecycle() -> None:
    """PP/TP cached reuse must preserve compiled trackers without recompiling, clear runners on Off, and recompile cleanly on On -> On -> Off -> On."""
    from unittest import mock
    from comfy.ldm.flux.model import Flux
    from comfy.patcher_extension import WrappersMP
    from modules import shared
    from modules_forge import args_parser, multigpu, torch_compile as tc

    cpu = torch.device("cpu")
    devs2 = [cpu, cpu]
    real_compile = torch.compile

    def _mk_base():
        dm = Flux(
            in_channels=4, out_channels=4, vec_in_dim=16, context_in_dim=32, hidden_size=96,
            mlp_ratio=2.0, num_heads=6, depth=2, depth_single_blocks=2, axes_dim=[4, 6, 6],
            theta=10000, patch_size=2, qkv_bias=True, guidance_embed=False, txt_ids_dims=[],
            dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast,
        )
        _init_weights(dm, seed=703)
        dm.eval()
        return _make_patcher(dm)

    def _req(**extra):
        kw = dict(
            multigpu_cfg_split="Off",
            multigpu_tp_balance="Uniform",
            multigpu_pp_microbatch="Auto (1F1B CFG/Batch/Tiles)",
            extra_generation_params={},
        )
        kw.update(extra)
        return types.SimpleNamespace(**kw)

    def _use(unet, tier, req):
        with mock.patch.object(multigpu, "cfg_split_max_gpus", return_value=1), \
             mock.patch.object(multigpu, "resolve_effective_shard_mode", return_value=(tier, devs2)):
            return multigpu.apply_multigpu(req, unet)

    def _active_runners(patcher, tier):
        if tier == "tier2":
            ex = patcher.model_options["pipeline_parallel_executor"]
            return [fn for fn in ex.compiled_stages.values() if fn is not None]
        return [fn for fn in patcher.tp_wrapper.compiled_runners if fn is not None]

    def _run_forward(patcher, tier):
        obj = patcher.model_options["pipeline_parallel_executor"] if tier == "tier2" else patcher.tp_wrapper
        obj.start_pool()
        try:
            with torch.no_grad():
                out = patcher.model.diffusion_model(
                    torch.ones(1, 4, 4, 4),
                    torch.tensor([0.5]),
                    torch.zeros(1, 5, 32),
                    y=torch.zeros(1, 16),
                )
            assert torch.isfinite(out).all().item()
        finally:
            obj.stop_pool()

    for tier in ("tier2", "tier3"):
        base = _mk_base()
        meta_key = tc._PP_COMPILE_META_KEY if tier == "tier2" else tc._TP_COMPILE_META_KEY
        tracker_cls = tc.CompiledPPStages if tier == "tier2" else tc.CompiledTPRanks
        comp_calls: list[str] = []

        def _counting_compile(mod, *a, **kw):
            comp_calls.append(type(mod).__name__)
            return real_compile(mod, backend="eager", dynamic=False)

        def _opts(**overrides):
            vals = {
                "torch_compile": "Command line",
                "torch_compile_mode": "Command line",
                "torch_compile_backend": "Command line",
                "torch_compile_cudagraphs": "Command line",
                "torch_compile_static": "Command line",
                "torch_compile_emulate_precision_casts": "Command line",
                "torch_compile_options": [],
                "torch_compile_eager": False,
            }
            vals.update(overrides)
            return mock.patch.object(shared, "opts", types.SimpleNamespace(**vals))

        try:
            with mock.patch.object(
                tc, "_prepare_compile_env", return_value=({"dynamic": False, "backend": "eager", "options": {}}, False)
            ), mock.patch.object(torch, "compile", side_effect=_counting_compile):
                sd = types.SimpleNamespace(
                    forge_objects_original=types.SimpleNamespace(unet=base),
                    forge_objects=types.SimpleNamespace(unet=base),
                )
                tc.mark(base, True)

                # 1) First On: monolithic reconcile (1) + 2 stage/rank compiles = 3 total.
                with _opts(torch_compile="on", torch_compile_static="off"):
                    tc.reconcile(sd, args_parser.args)
                assert isinstance(tc.patcher_wrapper(base), tc.CompiledApplyModel)
                assert len(comp_calls) == 1

                with _opts(torch_compile="on", torch_compile_static="off"):
                    sh1 = _use(base, tier, _req())
                tracker1 = sh1.model_options.get(meta_key)
                assert isinstance(tracker1, tracker_cls)
                assert tc.patcher_wrapper(sh1) is tracker1
                assert len(sh1.get_wrappers(WrappersMP.APPLY_MODEL, tc.COMPILE_KEY)) == 0
                assert len(_active_runners(sh1, tier)) == 2
                assert len(comp_calls) == 3

                tpl = multigpu._get_active_shard_state(base)["patcher"]
                assert tpl.model_options.get(meta_key) is tracker1
                assert "model_function_wrapper" not in tpl.model_options
                assert tc.patcher_wrapper(tpl) is tracker1
                assert len(tpl.get_wrappers(WrappersMP.APPLY_MODEL, tc.COMPILE_KEY)) == 0

                # 2) Second identical On: must reuse exact tracker with 0 new torch.compile calls and 0 monolithic wrappers.
                with _opts(torch_compile="on", torch_compile_static="off"):
                    sh2 = _use(base, tier, _req())
                assert sh2.model_options.get(meta_key) is tracker1
                assert tc.patcher_wrapper(sh2) is tracker1
                assert len(sh2.get_wrappers(WrappersMP.APPLY_MODEL, tc.COMPILE_KEY)) == 0
                assert len(_active_runners(sh2, tier)) == 2
                assert len(comp_calls) == 3

                # 3) Transition to Off via reconcile(): runners and trackers cleared immediately, forward executes purely eager.
                sd.forge_objects.unet = sh2
                with _opts(torch_compile="off"):
                    tc.reconcile(sd, args_parser.args)
                assert sd.compile_state == "off"
                assert tc.patcher_wrapper(base) is None
                assert tc.patcher_wrapper(sh2) is None
                assert tc.patcher_wrapper(tpl) is None
                assert len(_active_runners(sh2, tier)) == 0

                with _opts(torch_compile="off"):
                    sh3 = _use(base, tier, _req())
                assert sh3.model_options.get(meta_key) is None
                assert tc.patcher_wrapper(sh3) is None
                assert len(sh3.get_wrappers(WrappersMP.APPLY_MODEL, tc.COMPILE_KEY)) == 0
                assert len(_active_runners(sh3, tier)) == 0
                assert len(comp_calls) == 3
                _run_forward(sh3, tier)
                assert tracker1.compiled_calls == 0

                # 4) Back to On after Off: recompiles cleanly without unsharding, then subsequent On reuses tracker.
                # Note: for tier3, base.model.diffusion_model is already tp_wrapper, so reconcile() compiles
                # the 2 TP ranks directly (3 -> 5) and apply_multigpu adopts that tracker (stays at 5).
                # For tier2, reconcile() compiles monolithic base (3 -> 4) and apply_multigpu upgrades PP stages (4 -> 6).
                expected_after_re_on = 6 if tier == "tier2" else 5
                with _opts(torch_compile="on", torch_compile_static="off"):
                    tc.reconcile(sd, args_parser.args)
                    assert len(comp_calls) == (4 if tier == "tier2" else 5)
                    sh4 = _use(base, tier, _req())
                    tracker4 = sh4.model_options.get(meta_key)
                    assert isinstance(tracker4, tracker_cls) and tracker4 is not tracker1
                    assert tc.patcher_wrapper(sh4) is tracker4
                    assert len(sh4.get_wrappers(WrappersMP.APPLY_MODEL, tc.COMPILE_KEY)) == 0
                    assert len(_active_runners(sh4, tier)) == 2
                    assert len(comp_calls) == expected_after_re_on
                    if tier == "tier2":
                        assert sh4.model_options["pipeline_parallel_executor"] is sh1.model_options["pipeline_parallel_executor"]
                    else:
                        assert sh4.tp_wrapper is sh1.tp_wrapper

                    sh5 = _use(base, tier, _req())
                    assert sh5.model_options.get(meta_key) is tracker4
                    assert tc.patcher_wrapper(sh5) is tracker4
                    assert len(sh5.get_wrappers(WrappersMP.APPLY_MODEL, tc.COMPILE_KEY)) == 0
                    assert len(comp_calls) == expected_after_re_on

                    # 5) Request-level run_eager / settings Off without reconcile() also clears runners and runs purely eager.
                    sh6 = _use(base, tier, _req(run_eager=True))
                    assert sh6.model_options.get(meta_key) is None
                    assert tpl.model_options.get(meta_key) is None
                    assert tc.patcher_wrapper(sh6) is None
                    assert len(sh6.get_wrappers(WrappersMP.APPLY_MODEL, tc.COMPILE_KEY)) == 0
                    assert len(_active_runners(sh6, tier)) == 0
                    _run_forward(sh6, tier)
                    assert tracker4.compiled_calls == 0

                    # 6) Re-enable after run_eager and verify settings_key mismatch triggers clean recompile.
                    sh7 = _use(base, tier, _req())
                    tracker7 = sh7.model_options.get(meta_key)
                    assert isinstance(tracker7, tracker_cls)
                    assert len(comp_calls) == expected_after_re_on + 2
                with _opts(torch_compile="on", torch_compile_static="on"):
                    sh8 = _use(base, tier, _req())
                    tracker8 = sh8.model_options.get(meta_key)
                    assert isinstance(tracker8, tracker_cls) and tracker8 is not tracker7
                    assert len(comp_calls) == expected_after_re_on + 4
                    sh9 = _use(base, tier, _req())
                    assert sh9.model_options.get(meta_key) is tracker8
                    assert len(comp_calls) == expected_after_re_on + 4
        finally:
            multigpu._clear_active_diffusion_sharding(base)


def test_apply_multigpu_cached_template_does_not_retain_first_request() -> None:
    """Cached sharding templates must break tpl.parent so the first request's patcher, EasyCache holder, and tensors GC without unsharding."""
    import contextlib
    import gc
    import weakref
    from unittest import mock
    from comfy.ldm.flux.model import Flux
    from modules import shared
    from modules_forge import args_parser, easycache_option, multigpu, torch_compile as tc

    cpu = torch.device("cpu")
    devs2 = [cpu, cpu]
    real_compile = torch.compile

    def _mk_base():
        dm = Flux(
            in_channels=4, out_channels=4, vec_in_dim=16, context_in_dim=32, hidden_size=96,
            mlp_ratio=2.0, num_heads=6, depth=2, depth_single_blocks=2, axes_dim=[4, 6, 6],
            theta=10000, patch_size=2, qkv_bias=True, guidance_embed=False, txt_ids_dims=[],
            dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast,
        )
        _init_weights(dm, seed=705)
        dm.eval()
        return _make_patcher(dm)

    def _req(mode="Off"):
        return types.SimpleNamespace(
            multigpu_cfg_split="Off",
            multigpu_tp_balance="Uniform",
            multigpu_pp_microbatch="Auto (1F1B CFG/Batch/Tiles)",
            extra_generation_params={},
            easycache_mode=mode,
            easycache_reuse_threshold=0.2,
        )

    def _use(unet, tier, req):
        with mock.patch.object(multigpu, "cfg_split_max_gpus", return_value=1), \
             mock.patch.object(multigpu, "resolve_effective_shard_mode", return_value=(tier, devs2)):
            return multigpu.apply_multigpu(req, unet)

    for tier in ("tier2", "tier3"):
        for with_compile in (False, True):
            base = _mk_base()
            try:
                # Use plain functions (not MagicMock) so mock call_args_list never pins request patchers.
                compile_ctx = (
                    mock.patch.object(
                        tc, "_prepare_compile_env", new=lambda *_a, **_kw: ({"dynamic": False, "backend": "eager", "options": {}}, False)
                    )
                    if with_compile
                    else contextlib.nullcontext()
                )
                torch_ctx = (
                    mock.patch.object(torch, "compile", new=lambda m, *_a, **_kw: real_compile(m, backend="eager", dynamic=False))
                    if with_compile
                    else contextlib.nullcontext()
                )
                fake_opts = types.SimpleNamespace(
                    torch_compile="on" if with_compile else "Command line",
                    torch_compile_mode="Command line",
                    torch_compile_backend="Command line",
                    torch_compile_cudagraphs="Command line",
                    torch_compile_static="Command line",
                    torch_compile_emulate_precision_casts="Command line",
                    torch_compile_options=[],
                    torch_compile_eager=False,
                )
                with compile_ctx, torch_ctx, mock.patch.object(shared, "opts", fake_opts):
                    if with_compile:
                        tc.mark(base, True)
                        sd = types.SimpleNamespace(
                            forge_objects_original=types.SimpleNamespace(unet=base),
                            forge_objects=types.SimpleNamespace(unet=base),
                        )
                        tc.reconcile(sd, args_parser.args)

                    def _first():
                        req = _req("EasyCache")
                        a = easycache_option.apply_to_unet(req, base)
                        marker = torch.empty((512, 512), device="cpu")
                        a.model_options["transformer_options"]["extra_tensor"] = marker
                        result = _use(a, tier, req)
                        tpl = multigpu._get_active_shard_state(base)["patcher"]
                        assert tpl.parent is None
                        assert not tpl.model_options["transformer_options"]
                        assert result.parent is a
                        assert result.backup is base.backup and tpl.backup is base.backup
                        assert result.hook_backup is base.hook_backup and tpl.hook_backup is base.hook_backup
                        return (
                            weakref.ref(marker),
                            weakref.ref(a),
                            weakref.ref(result),
                            weakref.ref(result.model_options["transformer_options"]["easycache"]),
                        )

                    refs = _first()

                    def _again():
                        req = _req("Off")
                        a = base.clone()
                        reused = _use(a, tier, req)
                        tpl = multigpu._get_active_shard_state(base)["patcher"]
                        assert reused.parent is tpl
                        assert reused.backup is base.backup
                        assert reused.hook_backup is base.hook_backup
                        assert "extra_tensor" not in reused.model_options["transformer_options"]
                        assert "easycache" not in reused.model_options["transformer_options"]

                    for _ in range(3):
                        _again()

                    gc.collect()
                    # Sharding is STILL active (no unsharding performed), yet all 4 first-request objects must be collected.
                    assert multigpu._get_active_shard_state(base) is not None
                    alive = [ref() is not None for ref in refs]
                    assert alive == [False, False, False, False], (
                        f"{tier} (compile={with_compile}) retained first-request objects without unsharding: {alive}"
                    )
            finally:
                multigpu._clear_active_diffusion_sharding(base)


def test_apply_multigpu_torch_compile_plan_rebuilds_and_reconcile_recovery() -> None:
    """M1a: TP balance switch, shard device switch, PP<->TP, TP->Off, and reconcile() recovery preserve compiled runners & trackers for base and clone entry."""
    from unittest import mock
    from comfy.ldm.flux.model import Flux
    from comfy.patcher_extension import WrappersMP
    from modules import shared
    from modules_forge import args_parser, multigpu, torch_compile as tc

    cpu = torch.device("cpu")
    devs_a = [cpu, cpu]
    devs_b = [torch.device("cpu", 0), torch.device("cpu", 0)]
    real_compile = torch.compile

    def _mk_base():
        dm = Flux(
            in_channels=4, out_channels=4, vec_in_dim=16, context_in_dim=32, hidden_size=96,
            mlp_ratio=2.0, num_heads=6, depth=2, depth_single_blocks=2, axes_dim=[4, 6, 6],
            theta=10000, patch_size=2, qkv_bias=True, guidance_embed=False, txt_ids_dims=[],
            dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast,
        )
        _init_weights(dm, seed=709)
        dm.eval()
        return _make_patcher(dm)

    def _req(sd, balance="Uniform"):
        return types.SimpleNamespace(
            sd_model=sd,
            multigpu_cfg_split="Off",
            multigpu_tp_balance=balance,
            multigpu_pp_microbatch="Auto (1F1B CFG/Batch/Tiles)",
            extra_generation_params={},
        )

    def _use(unet, tier, req, devs=None):
        eff_devs = devs if devs is not None else devs_a
        with mock.patch.object(multigpu, "cfg_split_max_gpus", return_value=1), \
             mock.patch.object(multigpu, "resolve_effective_shard_mode", return_value=(tier, eff_devs if tier != "off" else [])):
            return multigpu.apply_multigpu(req, unet)

    def _active_runners(patcher, tier):
        if tier == "tier2":
            ex = patcher.model_options["pipeline_parallel_executor"]
            return [fn for fn in ex.compiled_stages.values() if fn is not None]
        return [fn for fn in patcher.tp_wrapper.compiled_runners if fn is not None]

    def _run_forward(patcher):
        patcher.pre_run()
        try:
            with torch.no_grad():
                out = patcher.model.diffusion_model(
                    torch.ones(1, 4, 4, 4),
                    torch.tensor([0.5]),
                    torch.zeros(1, 5, 32),
                    y=torch.zeros(1, 16),
                )
            assert torch.isfinite(out).all().item()
        finally:
            patcher.cleanup()

    def _opts(on: bool, **overrides):
        vals = {
            "torch_compile": "on" if on else "off",
            "torch_compile_mode": "Command line",
            "torch_compile_backend": "Command line",
            "torch_compile_cudagraphs": "Command line",
            "torch_compile_static": "off",
            "torch_compile_emulate_precision_casts": "Command line",
            "torch_compile_options": [],
            "torch_compile_eager": False,
        }
        vals.update(overrides)
        return mock.patch.object(shared, "opts", types.SimpleNamespace(**vals))

    for as_clone in (False, True):
        base = _mk_base()
        tc.mark(base, True)
        sd = types.SimpleNamespace(
            forge_objects_original=types.SimpleNamespace(unet=base),
            forge_objects=types.SimpleNamespace(unet=base),
        )
        comp_calls: list[str] = []

        def _counting_compile(mod, *a, **kw):
            comp_calls.append(type(mod).__name__)
            return real_compile(mod, backend="eager", dynamic=False)

        def _step(on: bool, tier: str, balance: str = "Uniform", devs=None, forward: bool = False):
            with _opts(on):
                tc.reconcile(sd, args_parser.args)
                incoming = base.clone() if as_clone else base
                sd.forge_objects.unet = incoming
                tc.new_batch(sd)
                sh = _use(incoming, tier, _req(sd, balance=balance), devs=devs)
                sd.forge_objects.unet = sh
                if forward:
                    _run_forward(sh)
                return sh

        try:
            with mock.patch.object(
                tc, "_prepare_compile_env", return_value=({"dynamic": False, "backend": "eager", "options": {}}, False)
            ), mock.patch.object(torch, "compile", side_effect=_counting_compile):
                # 1) On -> reuse -> Off -> Re-On -> reuse2 (TP Uniform)
                s1 = _step(True, "tier3", "Uniform")
                s2 = _step(True, "tier3", "Uniform")
                assert len(_active_runners(s1, "tier3")) == 2 and len(_active_runners(s2, "tier3")) == 2
                assert len(comp_calls) == 3

                s_off = _step(False, "tier3", "Uniform", forward=True)
                assert len(_active_runners(s_off, "tier3")) == 0 and tc.patcher_wrapper(s_off) is None

                s_reon = _step(True, "tier3", "Uniform")
                s_reuse2 = _step(True, "tier3", "Uniform")
                assert len(_active_runners(s_reon, "tier3")) == 2 and len(_active_runners(s_reuse2, "tier3")) == 2
                assert isinstance(tc.patcher_wrapper(s_reon), tc.CompiledTPRanks)
                calls_before_switch = len(comp_calls)

                # 2) TP Uniform -> 2:1 balance rebuild while compile stays On (must compile immediately & reuse next)
                s_21 = _step(True, "tier3", "2:1", forward=True)
                assert s_21.tp_plan.partition.head_splits == [4, 2]
                tr_21 = tc.patcher_wrapper(s_21)
                assert isinstance(tr_21, tc.CompiledTPRanks)
                assert len(_active_runners(s_21, "tier3")) == 2
                assert len(s_21.get_wrappers(WrappersMP.APPLY_MODEL, tc.COMPILE_KEY)) == 0
                assert len(comp_calls) == calls_before_switch + 2

                s_21_next = _step(True, "tier3", "2:1")
                assert s_21_next.tp_plan.partition.head_splits == [4, 2]
                assert tc.patcher_wrapper(s_21_next) is tr_21
                assert len(_active_runners(s_21_next, "tier3")) == 2
                assert len(comp_calls) == calls_before_switch + 2

                # 3) Shard device switch while compile stays On (devs_a -> devs_b)
                calls_before_dev = len(comp_calls)
                s_dev = _step(True, "tier3", "2:1", devs=devs_b, forward=True)
                tr_dev = tc.patcher_wrapper(s_dev)
                assert isinstance(tr_dev, tc.CompiledTPRanks) and tr_dev is not tr_21
                assert len(_active_runners(s_dev, "tier3")) == 2
                assert len(comp_calls) == calls_before_dev + 2

                s_dev_next = _step(True, "tier3", "2:1", devs=devs_b)
                assert tc.patcher_wrapper(s_dev_next) is tr_dev
                assert len(comp_calls) == calls_before_dev + 2

                # 4) TP -> PP transition while compile stays On
                calls_before_pp = len(comp_calls)
                s_pp = _step(True, "tier2", "Uniform", devs=devs_a, forward=True)
                tr_pp = tc.patcher_wrapper(s_pp)
                assert isinstance(tr_pp, tc.CompiledPPStages)
                assert tc._TP_COMPILE_META_KEY not in s_pp.model_options
                assert len(_active_runners(s_pp, "tier2")) == 2
                assert len(s_pp.get_wrappers(WrappersMP.APPLY_MODEL, tc.COMPILE_KEY)) == 0
                assert len(comp_calls) == calls_before_pp + 2

                s_pp_next = _step(True, "tier2", "Uniform", devs=devs_a)
                assert tc.patcher_wrapper(s_pp_next) is tr_pp
                assert len(comp_calls) == calls_before_pp + 2

                # 5) reconcile() recovery on active PP when runners or tracker vanish with unchanged settings_key
                s_pp_next.model_options["pipeline_parallel_executor"].clear_compiled_stages()
                tpl_pp = multigpu._get_active_shard_state(base)["patcher"]
                calls_before_pp_rec = len(comp_calls)
                with _opts(True):
                    tc.reconcile(sd, args_parser.args)
                assert len(_active_runners(tpl_pp, "tier2")) == 2
                assert isinstance(tc.patcher_wrapper(tpl_pp), tc.CompiledPPStages)
                assert len(comp_calls) == calls_before_pp_rec + 2
                # Second reconcile() with intact runners must be a no-op.
                with _opts(True):
                    tc.reconcile(sd, args_parser.args)
                assert len(comp_calls) == calls_before_pp_rec + 2

                # 6) PP -> TP transition while compile stays On
                calls_before_tp2 = len(comp_calls)
                s_tp2 = _step(True, "tier3", "Uniform", devs=devs_a, forward=True)
                tr_tp2 = tc.patcher_wrapper(s_tp2)
                assert isinstance(tr_tp2, tc.CompiledTPRanks)
                assert tc._PP_COMPILE_META_KEY not in s_tp2.model_options
                assert len(_active_runners(s_tp2, "tier3")) == 2
                assert len(comp_calls) == calls_before_tp2 + 2

                s_tp2_next = _step(True, "tier3", "Uniform", devs=devs_a)
                assert tc.patcher_wrapper(s_tp2_next) is tr_tp2
                assert len(comp_calls) == calls_before_tp2 + 2

                # 7) reconcile() recovery on active TP when tracker + runners vanish with unchanged settings_key
                tpl_tp = multigpu._get_active_shard_state(base)["patcher"]
                tpl_tp.model_options.pop(tc._TP_COMPILE_META_KEY, None)
                tpl_tp.tp_wrapper.clear_compiled_ranks()
                calls_before_tp_rec = len(comp_calls)
                with _opts(True):
                    tc.reconcile(sd, args_parser.args)
                assert len(_active_runners(tpl_tp, "tier3")) == 2
                assert isinstance(tc.patcher_wrapper(tpl_tp), tc.CompiledTPRanks)
                assert len(comp_calls) == calls_before_tp_rec + 2
                with _opts(True):
                    tc.reconcile(sd, args_parser.args)
                assert len(comp_calls) == calls_before_tp_rec + 2

                # 8) TP -> Off sharding transition while compile stays On restores monolithic CompiledApplyModel
                s_unsharded = _step(True, "off", "Uniform", devs=devs_a)
                assert isinstance(tc.patcher_wrapper(s_unsharded), tc.CompiledApplyModel)
        finally:
            multigpu._clear_active_diffusion_sharding(base)


def test_apply_multigpu_torch_compile_new_batch_resets_and_preserves_hires() -> None:
    """M1b: new_batch() on pre-sharded base resets shared PP/TP eager state & counters once per batch without clearing between Hires passes."""
    from unittest import mock
    from comfy.ldm.flux.model import Flux
    from modules import shared
    from modules_forge import args_parser, multigpu, torch_compile as tc

    cpu = torch.device("cpu")
    devs2 = [cpu, cpu]
    real_compile = torch.compile

    def _mk_base():
        dm = Flux(
            in_channels=4, out_channels=4, vec_in_dim=16, context_in_dim=32, hidden_size=96,
            mlp_ratio=2.0, num_heads=6, depth=2, depth_single_blocks=2, axes_dim=[4, 6, 6],
            theta=10000, patch_size=2, qkv_bias=True, guidance_embed=False, txt_ids_dims=[],
            dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast,
        )
        _init_weights(dm, seed=713)
        dm.eval()
        return _make_patcher(dm)

    def _run_forward(patcher):
        patcher.pre_run()
        try:
            with torch.no_grad():
                out = patcher.model.diffusion_model(
                    torch.ones(1, 4, 4, 4),
                    torch.tensor([0.5]),
                    torch.zeros(1, 5, 32),
                    y=torch.zeros(1, 16),
                )
            assert torch.isfinite(out).all().item()
        finally:
            patcher.cleanup()

    def _opts(eager: bool):
        return mock.patch.object(
            shared,
            "opts",
            types.SimpleNamespace(
                torch_compile="on",
                torch_compile_mode="Command line",
                torch_compile_backend="Command line",
                torch_compile_cudagraphs="Command line",
                torch_compile_static="on",
                torch_compile_emulate_precision_casts="Command line",
                torch_compile_options=[],
                torch_compile_eager=eager,
            ),
        )

    for tier in ("tier2", "tier3"):
        base = _mk_base()
        tc.mark(base, True)
        sd = types.SimpleNamespace(
            forge_objects_original=types.SimpleNamespace(unet=base),
            forge_objects=types.SimpleNamespace(unet=base),
        )
        expected_step_calls = 2 if tier == "tier2" else 1

        def _apply(incoming):
            req = types.SimpleNamespace(
                sd_model=sd,
                multigpu_cfg_split="Off",
                multigpu_tp_balance="Uniform",
                multigpu_pp_microbatch="Auto (1F1B CFG/Batch/Tiles)",
                extra_generation_params={},
            )
            with mock.patch.object(multigpu, "cfg_split_max_gpus", return_value=1), \
                 mock.patch.object(multigpu, "resolve_effective_shard_mode", return_value=(tier, devs2)):
                return multigpu.apply_multigpu(req, incoming)

        try:
            with mock.patch.object(
                tc, "_prepare_compile_env", return_value=({"dynamic": False, "backend": "eager", "options": {}}, False)
            ), mock.patch.object(
                torch, "compile", side_effect=lambda m, **kw: real_compile(m, backend="eager", dynamic=False)
            ):
                # Batch 1, Pass 1 (eager=True)
                with _opts(eager=True):
                    tc.reconcile(sd, args_parser.args)
                    sd.forge_objects.unet = base
                    tc.new_batch(sd)
                    sh1 = _apply(base)
                    sd.forge_objects.unet = sh1
                    tr = tc.patcher_wrapper(sh1)
                    assert tc.infotext(sd) == f"eager ({tc.EAGER_SETTING})"
                    _run_forward(sh1)
                    assert tr.compiled_calls == 0
                    assert tr.eager_reason == tc.EAGER_SETTING
                    assert tr.eager_reasons == [tc.EAGER_SETTING]
                    assert tc.infotext(sd) == f"eager ({tc.EAGER_SETTING})"

                # Batch 1, Pass 2 (Hires pass in SAME batch — NO new_batch call!)
                with _opts(eager=False):
                    sh1_hr = _apply(base.clone())
                    sd.forge_objects.unet = sh1_hr
                    assert tc.patcher_wrapper(sh1_hr) is tr
                    assert tr.eager_reasons == [tc.EAGER_SETTING]
                    _run_forward(sh1_hr)
                    assert tr.compiled_calls == expected_step_calls
                    assert tr.eager_reasons == [tc.EAGER_SETTING]
                    assert tc.infotext(sd) == f"default static, partly eager ({tc.EAGER_SETTING})"

                # Batch 2 (new_batch on pre-sharded base must reset shared PP/TP tracker completely)
                with _opts(eager=False):
                    tc.reconcile(sd, args_parser.args)
                    sd.forge_objects.unet = base
                    tc.new_batch(sd)
                    assert tr.compiled_calls == 0
                    assert tr.eager_reason is None
                    assert tr.eager_reasons == []
                    sh2 = _apply(base)
                    sd.forge_objects.unet = sh2
                    assert tc.patcher_wrapper(sh2) is tr
                    assert tc.infotext(sd) == "default static"
                    _run_forward(sh2)
                    assert tr.compiled_calls == expected_step_calls
                    assert tr.eager_reason is None
                    assert tr.eager_reasons == []
                    assert tc.infotext(sd) == "default static"

                    # Hires pass of Batch 2 preserves and accumulates compiled_calls
                    sh2_hr = _apply(base.clone())
                    sd.forge_objects.unet = sh2_hr
                    _run_forward(sh2_hr)
                    assert tr.compiled_calls == 2 * expected_step_calls
                    assert tc.infotext(sd) == "default static"

                # Direct new_batch(base) call with patcher also resets the shared PP/TP tracker
                tc.new_batch(base)
                assert tr.compiled_calls == 0
                assert tr.eager_reason is None
                assert tr.eager_reasons == []
        finally:
            multigpu._clear_active_diffusion_sharding(base)


def test_apply_multigpu_torch_compile_sage_propagates_before_compile_prep() -> None:
    """M1c: attention_kernel='sage' propagates onto sharded PP/TP clone BEFORE _prepare_compile_env so triton.cudagraphs is False."""
    from unittest import mock
    from comfy.ldm.flux.model import Flux
    from modules import shared
    from modules_forge import args_parser, multigpu, torch_compile as tc

    cpu = torch.device("cpu")
    devs2 = [cpu, cpu]
    real_compile = torch.compile
    orig_prep = tc._prepare_compile_env
    orig_kw = tc.compile_kwargs

    def _mk_base():
        dm = Flux(
            in_channels=4, out_channels=4, vec_in_dim=16, context_in_dim=32, hidden_size=96,
            mlp_ratio=2.0, num_heads=6, depth=2, depth_single_blocks=2, axes_dim=[4, 6, 6],
            theta=10000, patch_size=2, qkv_bias=True, guidance_embed=False, txt_ids_dims=[],
            dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast,
        )
        _init_weights(dm, seed=715)
        dm.eval()
        return _make_patcher(dm)

    for tier in ("tier2", "tier3"):
        for source_mode in ("patcher_and_sd", "settings_only"):
            base = _mk_base()
            tc.mark(base, True)
            sd = types.SimpleNamespace(
                forge_objects_original=types.SimpleNamespace(unet=base),
                forge_objects=types.SimpleNamespace(unet=base),
            )
            if source_mode == "patcher_and_sd":
                base.attention_kernel = "sage"
                sd.attention_kernel = "sage"

            seen_kernels: list[str | None] = []
            seen_kwargs: list[tuple[bool, bool | None]] = []

            def _spy_prep(pat, *a, **kw):
                seen_kernels.append(getattr(pat, "attention_kernel", None))
                return orig_prep(pat, *a, **kw)

            def _spy_kw(args, sage, family=None):
                res = orig_kw(args, sage, family)
                seen_kwargs.append((bool(sage), res["options"].get("triton.cudagraphs") if res else None))
                return res

            opts_obj = types.SimpleNamespace(
                torch_compile="on",
                torch_compile_mode="Command line",
                torch_compile_backend="inductor",
                torch_compile_cudagraphs="on",
                torch_compile_static="on",
                torch_compile_emulate_precision_casts="Command line",
                torch_compile_options=[],
                torch_compile_eager=False,
                attention_kernel="sage" if source_mode == "settings_only" else "Automatic",
            )
            try:
                with mock.patch.object(shared, "opts", opts_obj), \
                     mock.patch.object(tc, "_prepare_compile_env", side_effect=_spy_prep), \
                     mock.patch.object(tc, "compile_kwargs", side_effect=_spy_kw), \
                     mock.patch.object(torch, "compile", side_effect=lambda m, **kw: real_compile(m, backend="eager", dynamic=False)):
                    tc.reconcile(sd, args_parser.args)
                    req = types.SimpleNamespace(
                        sd_model=sd,
                        multigpu_cfg_split="Off",
                        multigpu_tp_balance="Uniform",
                        multigpu_pp_microbatch="Auto (1F1B CFG/Batch/Tiles)",
                        extra_generation_params={},
                    )
                    with mock.patch.object(multigpu, "cfg_split_max_gpus", return_value=1), \
                         mock.patch.object(multigpu, "resolve_effective_shard_mode", return_value=(tier, devs2)):
                        sh = multigpu.apply_multigpu(req, base)
                assert seen_kernels == ["sage", "sage"], f"{tier}/{source_mode}: expected ['sage', 'sage'], got {seen_kernels}"
                assert seen_kwargs == [(True, False), (True, False)], f"{tier}/{source_mode}: expected [(True, False), (True, False)], got {seen_kwargs}"
                assert getattr(sh, "attention_kernel", None) == "sage"
                assert getattr(tc.patcher_wrapper(sh), "_attention_kernel", None) == "sage"
            finally:
                multigpu._clear_active_diffusion_sharding(base)


def test_apply_multigpu_late_gc_of_retired_clone_preserves_live_session() -> None:
    """M2 COLLECT: late GC of a retired sharded clone after newer clone pre_run must never stop live pool or uninstall tp_wrapper."""
    import gc
    import weakref
    from unittest import mock
    from comfy.ldm.flux.model import Flux
    from modules_forge import multigpu, pipeline_parallel

    cpu = torch.device("cpu")
    devs2 = [cpu, cpu]

    def _mk_base():
        dm = Flux(
            in_channels=4, out_channels=4, vec_in_dim=16, context_in_dim=32, hidden_size=96,
            mlp_ratio=2.0, num_heads=6, depth=2, depth_single_blocks=2, axes_dim=[4, 6, 6],
            theta=10000, patch_size=2, qkv_bias=True, guidance_embed=False, txt_ids_dims=[],
            dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast,
        )
        _init_weights(dm, seed=717)
        dm.eval()
        return _make_patcher(dm), dm

    x = torch.ones(1, 4, 4, 4)
    t = torch.tensor([0.5])
    ctx = torch.zeros(1, 5, 32)
    y = torch.zeros(1, 16)

    def _req():
        return types.SimpleNamespace(
            multigpu_cfg_split="Off",
            multigpu_tp_balance="Uniform",
            multigpu_pp_microbatch="Auto (1F1B CFG/Batch/Tiles)",
            extra_generation_params={},
        )

    def _use(unet, tier):
        with mock.patch.object(multigpu, "cfg_split_max_gpus", return_value=1), \
             mock.patch.object(multigpu, "resolve_effective_shard_mode", return_value=(tier, devs2)):
            return multigpu.apply_multigpu(_req(), unet)

    def _state(patcher, tier):
        if tier == "tier3":
            return (patcher.tp_wrapper is patcher.model.diffusion_model, bool(patcher.tp_wrapper.is_pool_started))
        return (patcher.model_options["pipeline_parallel_executor"].thread_pool is not None,)

    for tier in ("tier2", "tier3"):
        # 1) apply_multigpu cached reuse COLLECT scenario + callable forward + active owner detach
        base, orig_dm = _mk_base()
        with torch.no_grad():
            ref_out = orig_dm(x, t, ctx, y=y)
        try:
            sh1 = _use(base, tier)
            sh1.pre_run()
            sh1.cleanup()
            wr1 = weakref.ref(sh1)

            sh2 = _use(base, tier)
            sh2.pre_run()
            try:
                expected_active = (True, True) if tier == "tier3" else (True,)
                assert _state(sh2, tier) == expected_active

                del sh1
                gc.collect()
                assert wr1() is None, f"{tier}: retired clone sh1 was not garbage-collected"
                assert _state(sh2, tier) == expected_active, (
                    f"{tier}: late GC of retired clone tore down live sh2 session: {_state(sh2, tier)}"
                )

                # Live sh2 must still execute cleanly and match reference output.
                with torch.no_grad():
                    got = sh2.model.diffusion_model(x, t, ctx, y=y)
                assert torch.isfinite(got).all().item()
                torch.testing.assert_close(got, ref_out, rtol=1e-4, atol=1e-4)
            finally:
                sh2.cleanup()
            assert _state(sh2, tier) == ((True, False) if tier == "tier3" else (False,))

            # Active owner detach(False) must still stop pool & restore TP target.
            sh2.pre_run()
            assert _state(sh2, tier) == ((True, True) if tier == "tier3" else (True,))
            sh2.detach(unpatch_all=False)
            if tier == "tier3":
                assert sh2.tp_wrapper.is_pool_started is False
                assert sh2.model.diffusion_model is orig_dm
            else:
                assert sh2.model_options["pipeline_parallel_executor"].thread_pool is None

            # Explicit unpatch_all=True from an older retired clone MUST still perform full teardown.
            sh3 = _use(base, tier)
            sh3.pre_run()
            sh3.cleanup()
            sh4 = _use(base, tier)
            sh4.pre_run()
            assert _state(sh4, tier) == ((True, True) if tier == "tier3" else (True,))
            sh3.detach(unpatch_all=True)
            if tier == "tier3":
                assert sh4.tp_wrapper.is_pool_started is False
                assert sh4.model.diffusion_model is orig_dm
            else:
                assert sh4.model_options["pipeline_parallel_executor"].thread_pool is None
        finally:
            multigpu._clear_active_diffusion_sharding(base)
        assert base.model.diffusion_model is orig_dm

        # 2) Direct .clone() COLLECT scenario without apply_multigpu (sibling clones so direct2.parent does not pin direct1)
        base2, orig_dm2 = _mk_base()
        if tier == "tier3":
            direct_root = tp_sharding.apply_tensor_parallel(base2, devs2, balance_mode="uniform", force_comm_backend="cpu_thread")
        else:
            direct_root = pipeline_parallel.apply_pipeline_parallel(base2, devs2, reserve_bytes=0)
        assert direct_root is not None
        try:
            direct1 = direct_root.clone()
            direct1.pre_run()
            direct1.cleanup()
            wr_d1 = weakref.ref(direct1)
            direct2 = direct_root.clone()
            direct2.pre_run()
            try:
                expected_active = (True, True) if tier == "tier3" else (True,)
                assert _state(direct2, tier) == expected_active
                del direct1
                gc.collect()
                assert wr_d1() is None
                assert _state(direct2, tier) == expected_active
                with torch.no_grad():
                    got2 = direct2.model.diffusion_model(x, t, ctx, y=y)
                assert torch.isfinite(got2).all().item()
            finally:
                direct2.cleanup()
        finally:
            if tier == "tier3":
                tp_sharding.unshard_tp_model(direct_root)
            else:
                pipeline_parallel.unshard_diffusion_model(direct_root)
        assert base2.model.diffusion_model is orig_dm2


# ---------------------------------------------------------------------------
# 6b. MultiGPU + CPU Offload (Per-GPU Caps, hybrid_vbar, Classic Per-GPU
#     Lowvram, Tier 1 CPU Spill, and Automatic TP -> PP / Tier 1 Fallback)
# ---------------------------------------------------------------------------


def test_tier1_vram_pool_per_gpu_caps_and_cpu_spill() -> None:
    """Tier 1 vram_pool must honor max_vram_per_gpu_bytes caps on primary & peers and spill excess to CPU RAM."""
    from modules_forge import vram_pool

    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")
    cpu = torch.device("cpu")
    GIB = 1024 ** 3

    class _MetaBlock(nn.Module):
        def __init__(self, n_floats: int):
            super().__init__()
            self.proj = nn.Linear(n_floats, 1, bias=False, device="meta", dtype=torch.float32)

    class _MetaChain(nn.Module):
        def __init__(self, num_blocks: int, block_bytes: int):
            super().__init__()
            self.blocks = nn.ModuleList([_MetaBlock(block_bytes // 4) for _ in range(num_blocks)])

    model = _MetaChain(num_blocks=10, block_bytes=1 * GIB)
    patcher = types.SimpleNamespace(model=model)
    cfg = vram_pool.VirtualVRAMConfig(
        compute_device=dev0,
        pool_devices=[dev1],
        reserve_bytes=0,
        max_vram_per_gpu_bytes=[3 * GIB, 2 * GIB],
    )
    # Even when real free memory is ample (32 GiB + 16 GiB), explicit caps force spill!
    plan = vram_pool.InterGPUOffloadPlanner.build_plan(
        patcher,
        cfg,
        free_memory_fn=lambda d: 32 * GIB if d == dev0 else 16 * GIB,
        can_p2p_fn=lambda _a, _b: True,
    )
    assert plan.primary_budget_bytes == 3 * GIB
    assert plan.device_bytes[dev0] == 3 * GIB
    assert plan.device_bytes[dev1] == 2 * GIB
    assert plan.device_bytes[cpu] == 5 * GIB
    assert len(plan.overflow_blocks) == 2
    assert len(plan.cpu_spill_modules) == 5
    for i in range(5, 10):
        assert plan.is_cpu_spill(f"blocks.{i}.proj")

    # Offline uninitialized CUDA with free_memory_fn=None also honors explicit caps cleanly (0 CUDA init).
    plan_offline = vram_pool.InterGPUOffloadPlanner.build_plan(
        patcher,
        cfg,
        free_memory_fn=None,
        can_p2p_fn=lambda _a, _b: True,
    )
    assert plan_offline.primary_budget_bytes == 3 * GIB
    assert plan_offline.device_bytes[dev0] == 3 * GIB
    assert plan_offline.device_bytes[dev1] == 2 * GIB
    assert plan_offline.device_bytes[cpu] == 5 * GIB

    # Real small model with pure CPU spill (primary cap < model, peer cap < 1 block):
    # apply_vram_pool must still attach peer_offload_plan and handle ON_PRE_RUN cleanly.
    class _SmallChain(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(128, 128, bias=False)) for _ in range(4)])

    small_m = _SmallChain()
    small_p = _make_patcher(small_m)
    small_p.load_device = dev0
    blk_bytes = 128 * 128 * 4  # 64 KiB each
    pooled = vram_pool.apply_vram_pool(
        small_p,
        [dev1],
        reserve_bytes=0,
        free_memory_fn=lambda _d: 4 * GIB,
        can_p2p_fn=lambda _a, _b: True,
        max_vram_per_gpu_bytes=[blk_bytes, blk_bytes // 2],
    )
    assert pooled is not small_p
    assert pooled.peer_offload_plan is not None
    assert pooled.peer_offload_plan.overflow_blocks == []
    assert pooled.peer_offload_plan.device_bytes[cpu] == 3 * blk_bytes
    assert len(pooled.peer_offload_plan.cpu_spill_modules) == 3
    pooled.pre_run()
    pooled.cleanup()


def test_tier2_pp_diffusion_and_te_hybrid_vbar_budgets_and_watermarks() -> None:
    """Tier 2 PP & TE PP must set hybrid_vbar + device_budgets under caps/force_hybrid, preserve Dynamic VRAM, and apply per-GPU vbar watermarks."""
    from unittest import mock
    import comfy.model_patcher as mp
    from comfy.ldm.flux.model import Flux
    from comfy.text_encoders.llama import BaseGenerate, BaseLlama, Llama2_, Llama2Config
    from modules import shared
    from modules_forge import comfy_multigpu_patcher, multigpu, pipeline_parallel, pp_text_encoders

    comfy_multigpu_patcher.install()
    dev0, dev1 = torch.device("cuda:0"), torch.device("cuda:1")
    GIB = 1024 ** 3

    # --- A. Diffusion PP (Flux) ---
    dm = Flux(
        in_channels=4, out_channels=4, vec_in_dim=16, context_in_dim=32, hidden_size=96,
        mlp_ratio=2.0, num_heads=6, depth=2, depth_single_blocks=2, axes_dim=[4, 6, 6],
        theta=10000, patch_size=2, qkv_bias=True, guidance_embed=False, txt_ids_dims=[],
        dtype=torch.float32, device="cpu", operations=OPS,
    ).eval()
    _init_weights(dm, seed=910)
    total_dm_bytes = comfy.model_management.module_size(dm)
    cap0 = total_dm_bytes // 3
    cap1 = total_dm_bytes // 4

    plan_cap = pipeline_parallel.build_diffusion_pp_plan(
        dm,
        [dev0, dev1],
        reserve_bytes=0,
        free_memory_fn=lambda _d: 4 * GIB,
        max_vram_per_gpu_bytes=[cap0, cap1],
        cpu_offload_mode="auto",
    )
    assert plan_cap.hybrid_vbar is True
    assert plan_cap.device_budgets == {dev0: cap0, dev1: cap1}
    assert plan_cap.stage_budgets == [cap0, cap1]

    # Force Hybrid sets hybrid_vbar=True even when GPUs easily hold the entire model.
    plan_force = pipeline_parallel.build_diffusion_pp_plan(
        dm,
        [dev0, dev1],
        reserve_bytes=0,
        free_memory_fn=lambda _d: 4 * GIB,
        cpu_offload_mode="force_hybrid",
    )
    assert plan_force.hybrid_vbar is True
    assert plan_force.device_budgets == {dev0: 4 * GIB, dev1: 4 * GIB}

    # Off (GPUs Only) keeps hybrid_vbar=False even under tiny cap.
    plan_off = pipeline_parallel.build_diffusion_pp_plan(
        dm,
        [dev0, dev1],
        reserve_bytes=0,
        free_memory_fn=lambda _d: 4 * GIB,
        max_vram_per_gpu_bytes=[cap0, cap1],
        cpu_offload_mode="off",
    )
    assert plan_off.hybrid_vbar is False

    # apply_pipeline_parallel preserves Dynamic VRAM patcher when hybrid_vbar=True,
    # and converts to classic delegate when hybrid_vbar=False.
    import comfy_aimdo.host_buffer

    class _FakeHostBuffer:
        def __init__(self, *args, **kwargs):
            self.size = 0

    with mock.patch.object(comfy_aimdo.host_buffer, "HostBuffer", _FakeHostBuffer):
        dyn_p = mp.ModelPatcherDynamic(dm, load_device=dev0, offload_device=torch.device("cpu"))
        delegate_calls = []
        classic_del = _make_patcher(copy.deepcopy(dm))
        classic_del.load_device = dev0

        def _fake_delegate():
            delegate_calls.append(1)
            return classic_del.clone()

        dyn_p.get_non_dynamic_delegate = _fake_delegate
        sh_hybrid = pipeline_parallel.apply_pipeline_parallel(
            dyn_p,
            [dev0, dev1],
            reserve_bytes=0,
            free_memory_fn=lambda _d: 4 * GIB,
            max_vram_per_gpu_bytes=[cap0, cap1],
            cpu_offload_mode="auto",
        )
        try:
            assert sh_hybrid.is_dynamic() is True
            assert sh_hybrid.shard_plan.hybrid_vbar is True
            assert delegate_calls == []
        finally:
            pipeline_parallel.unshard_diffusion_model(sh_hybrid)

        sh_classic = pipeline_parallel.apply_pipeline_parallel(
            dyn_p,
            [dev0, dev1],
            reserve_bytes=0,
            free_memory_fn=lambda _d: 4 * GIB,
            cpu_offload_mode="auto",
        )
        try:
            assert sh_classic.is_dynamic() is False
            assert sh_classic.shard_plan.hybrid_vbar is False
            assert len(delegate_calls) == 1
        finally:
            pipeline_parallel.unshard_diffusion_model(sh_classic)

        # Verify _multigpu_dyn_load applies stage_vbar.set_watermark(dev_budget) per stage GPU AFTER prioritize().
        class _FakeVBAR:
            def __init__(self, size_or_dev, dev_index=None, pageout_callback=None):
                self.max_size = int(size_or_dev) if dev_index is not None else 128 * 1024 * 1024
                self.dev = torch.device("cuda", dev_index) if dev_index is not None else size_or_dev
                self.prioritized = 0
                self.watermarks = []
                self.current_watermark = self.max_size
                self.allocs = []
                self.offset = 0
                self.base_addr = 0x1000
                self.closed = False

            def prioritize(self):
                self.prioritized += 1
                self.current_watermark = self.max_size

            def set_watermark(self, limit):
                val = int(limit)
                self.watermarks.append(val)
                self.current_watermark = val

            def alloc(self, size):
                off = self.offset
                self.allocs.append(int(size))
                self.offset += int(size)
                return (self, self.base_addr + off, int(size))

            def loaded_size(self):
                return 0

            def close(self):
                self.closed = True

        class _TwoStageTinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.stage0 = OPS.Linear(128, 128, bias=False)  # 64 KiB > 16 KiB -> VBAR allocated
                self.stage1 = OPS.Linear(128, 128, bias=False)  # 64 KiB > 16 KiB -> VBAR allocated

        tiny_m = _TwoStageTinyModel()
        tiny_m.comfy_writable = False
        tiny_dyn = mp.ModelPatcherDynamic(tiny_m, load_device=dev0, offload_device=torch.device("cpu"))
        fake_vbars = {dev0: _FakeVBAR(dev0), dev1: _FakeVBAR(dev1)}
        tiny_dyn.model.dynamic_vbars = dict(fake_vbars)
        tiny_dyn.model.dynamic_pins[dev0]["hostbufs_initialized"] = True
        tiny_dyn.shard_plan = pipeline_parallel.PPShardPlan(
            stage_devices=[dev0, dev1],
            stage_ranges=[(0, 1), (1, 2)],
            module_device_map={"stage0": dev0, "stage1": dev1},
            device_bytes={dev0: 65536, dev1: 65536},
            family="flux",
            hybrid_vbar=True,
            device_budgets={dev0: 48 * 1024, dev1: 32 * 1024},
        )
        tiny_dyn.load(dev0, lowvram_model_memory=0, force_patch_weights=False, full_load=False)
        assert fake_vbars[dev0].watermarks == [48 * 1024], fake_vbars[dev0].watermarks
        assert fake_vbars[dev1].watermarks == [32 * 1024], fake_vbars[dev1].watermarks
        assert fake_vbars[dev0].current_watermark == 48 * 1024
        assert fake_vbars[dev1].current_watermark == 32 * 1024
        assert tiny_m.stage0._v[0] is fake_vbars[dev0]
        assert tiny_m.stage1._v[0] is fake_vbars[dev1]

    # --- B. Text Encoder PP (Llama2_) ---
    class _MiniLlama4(BaseLlama, BaseGenerate, nn.Module):
        def __init__(self):
            super().__init__()
            cfg = Llama2Config(
                vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                num_attention_heads=4, num_key_value_heads=4, rms_norm_eps=1e-6,
                rope_theta=10000.0, transformer_type="llama", final_norm=True, lm_head=True,
            )
            cfg.head_dim = 16
            self.num_layers = cfg.num_hidden_layers
            self.model = Llama2_(cfg, device="cpu", dtype=torch.float32, ops=OPS)
            self.dtype = torch.float32

    te_wrap = _MiniLlama4().eval()
    _init_weights(te_wrap, seed=911)
    te_total = comfy.model_management.module_size(te_wrap)
    te_cap0 = te_total // 3
    te_cap1 = te_total // 4

    te_plan_cap = pp_text_encoders.build_te_pp_plan(
        te_wrap,
        [dev0, dev1],
        reserve_bytes=0,
        free_memory_fn=lambda _d: 4 * GIB,
        max_vram_per_gpu_bytes=[te_cap0, te_cap1],
        cpu_offload_mode="auto",
    )
    assert te_plan_cap.hybrid_vbar is True
    assert te_plan_cap.device_budgets == {dev0: te_cap0, dev1: te_cap1}

    te_plan_force = pp_text_encoders.build_te_pp_plan(
        te_wrap,
        [dev0, dev1],
        reserve_bytes=0,
        free_memory_fn=lambda _d: 4 * GIB,
        cpu_offload_mode="force_hybrid",
    )
    assert te_plan_force.hybrid_vbar is True

    te_plan_off = pp_text_encoders.build_te_pp_plan(
        te_wrap,
        [dev0, dev1],
        reserve_bytes=0,
        free_memory_fn=lambda _d: 4 * GIB,
        max_vram_per_gpu_bytes=[te_cap0, te_cap1],
        cpu_offload_mode="off",
    )
    assert te_plan_off.hybrid_vbar is False

    # apply_te_sharding must NOT prematurely strip Dynamic VRAM before apply_te_pipeline_parallel checks hybrid_vbar!
    with mock.patch.object(comfy_aimdo.host_buffer, "HostBuffer", _FakeHostBuffer):
        te_clip = _FakeCLIP(te_wrap)
        te_clip.patcher = mp.ModelPatcherDynamic(te_wrap, load_device=dev0, offload_device=torch.device("cpu"))
        te_del_calls = []

        def _te_delegate():
            te_del_calls.append(1)
            p = _make_patcher(copy.deepcopy(te_wrap))
            p.load_device = dev0
            return p

        te_clip.patcher.get_non_dynamic_delegate = _te_delegate
        opts_te = types.SimpleNamespace(
            multigpu_te_shard_mode="Pipeline Parallel",
            multigpu_cpu_offload_mode="Force Hybrid (GPUs + CPU Budget)",
            multigpu_max_vram_per_gpu_gb=f"{te_cap0 / GIB:.9g},{te_cap1 / GIB:.9g}",
            multigpu_vram_pool_reserve_mb=0,
        )
        with mock.patch.object(shared, "opts", opts_te), \
             mock.patch.object(multigpu, "is_available", return_value=True), \
             mock.patch.object(multigpu, "resolve_shard_devices", return_value=[dev0, dev1]):
            sh_te = multigpu.apply_te_sharding(te_clip)
        try:
            assert sh_te.patcher.is_dynamic() is True
            assert sh_te.patcher.shard_plan.hybrid_vbar is True
            assert te_del_calls == []
        finally:
            pp_text_encoders.unshard_te_pipeline_parallel(sh_te)


def test_classic_mp_load_per_gpu_budget_lowvram_spill_and_parity() -> None:
    """Classic _multigpu_mp_load with shard_plan tracks per-GPU budgets independently and spills only excess layers to CPU with exact parity."""
    from unittest import mock
    import comfy.model_management as mm
    import comfy.model_patcher as mp
    from comfy.ldm.flux.model import Flux
    from modules_forge import comfy_multigpu_patcher, pipeline_parallel

    comfy_multigpu_patcher.install()
    dev0, dev1 = torch.device("cuda:0"), torch.device("cuda:1")
    cpu = torch.device("cpu")

    # 1. Per-GPU independent accounting on 2 logical GPUs (zero real CUDA allocations):
    # dev0 fits 100% of its 3 modules; dev1 fits 1 module and spills 2 excess modules to lowvram_weight!
    class _TwoStageClassic(nn.Module):
        def __init__(self):
            super().__init__()
            self.s0 = nn.ModuleList([OPS.Linear(64, 64, bias=False) for _ in range(3)])  # 16 KiB each = 48 KiB
            self.s1 = nn.ModuleList([OPS.Linear(64, 64, bias=False) for _ in range(3)])  # 16 KiB each = 48 KiB

    m2 = _TwoStageClassic()
    mod_bytes = 64 * 64 * 4  # 16 KiB
    p2 = mp.ModelPatcher(m2, load_device=dev0, offload_device=cpu)
    p2.shard_plan = pipeline_parallel.PPShardPlan(
        stage_devices=[dev0, dev1],
        stage_ranges=[(0, 3), (3, 6)],
        module_device_map={"s0": dev0, "s1": dev1},
        device_bytes={dev0: 3 * mod_bytes, dev1: 3 * mod_bytes},
        family="flux",
        hybrid_vbar=True,
        device_budgets={dev0: 4 * mod_bytes, dev1: 2 * mod_bytes + 1},
    )
    moved_targets: dict[int, torch.device] = {}

    def _fake_patch_weight(key, device_to=None, inplace_update=False, return_weight=False, force_cast=False):
        return None

    orig_mod_to = nn.Module.to

    def _fake_mod_to(self_m, *args, **kwargs):
        dev = args[0] if args else kwargs.get("device")
        if isinstance(dev, torch.device) and dev.type == "cuda":
            moved_targets[id(self_m)] = dev
            return self_m
        return orig_mod_to(self_m, *args, **kwargs)

    with mock.patch.object(mm, "NUM_STREAMS", 0), \
         mock.patch.object(mm, "is_device_cuda", return_value=False), \
         mock.patch.object(p2, "patch_weight_to_device", side_effect=_fake_patch_weight), \
         mock.patch.object(nn.Module, "to", _fake_mod_to):
        p2.load(dev0, lowvram_model_memory=4 * mod_bytes, force_patch_weights=False, full_load=False)

    # dev0 fit completely -> ALL 3 s0 layers resident on dev0, 0 lowvramed!
    for blk in m2.s0:
        assert not hasattr(blk, "prev_comfy_cast_weights")
        assert moved_targets.get(id(blk)) == dev0
    # dev1 had budget 2*mod_bytes+1 with 3*mod_bytes total -> 1 resident on dev1 + 1 offload buffer, 2 spilled!
    s1_resident = [blk for blk in m2.s1 if not hasattr(blk, "prev_comfy_cast_weights")]
    s1_offloaded = [blk for blk in m2.s1 if hasattr(blk, "prev_comfy_cast_weights")]
    assert len(s1_resident) == 1 and moved_targets.get(id(s1_resident[0])) == dev1
    assert len(s1_offloaded) == 2 and all(id(b) not in moved_targets for b in s1_offloaded)
    assert p2.model.model_lowvram is True
    assert p2.model.model_loaded_weight_memory_per_device[dev0] == 3 * mod_bytes
    assert p2.model.model_loaded_weight_memory_per_device[dev1] == 1 * mod_bytes

    # 2. Live CPU execution parity on classic Flux with PP shard_plan + per-GPU budget spilling excess to lowvram!
    dm = Flux(
        in_channels=4, out_channels=4, vec_in_dim=16, context_in_dim=32, hidden_size=96,
        mlp_ratio=2.0, num_heads=6, depth=2, depth_single_blocks=2, axes_dim=[4, 6, 6],
        theta=10000, patch_size=2, qkv_bias=True, guidance_embed=False, txt_ids_dims=[],
        dtype=torch.float32, device="cpu", operations=OPS,
    ).eval()
    _init_weights(dm, seed=915)
    g = torch.Generator(device="cpu").manual_seed(916)
    x = torch.randn(1, 4, 4, 4, generator=g)
    t = torch.tensor([0.5])
    ctx = torch.randn(1, 5, 32, generator=g)
    y = torch.randn(1, 16, generator=g)
    with torch.no_grad():
        ref_out = dm(x, t, ctx, y=y)

    dm_bytes = comfy.model_management.module_size(dm)
    half_budget = dm_bytes // 2
    p_flux = _make_patcher(dm)
    pp_flux = pipeline_parallel.apply_pipeline_parallel(
        p_flux,
        [cpu, cpu],
        reserve_bytes=0,
        free_memory_fn=lambda _d: half_budget // 2,
        cpu_offload_mode="auto",
    )
    try:
        assert pp_flux.shard_plan.hybrid_vbar is True
        with mock.patch.object(mm, "NUM_STREAMS", 0):
            pp_flux.partially_load(cpu, extra_memory=half_budget)
        assert pp_flux.model.model_lowvram is True
        lowvram_mods = [m for m in dm.modules() if hasattr(m, "prev_comfy_cast_weights")]
        resident_mods = [m for m in dm.modules() if getattr(m, "comfy_patched_weights", False) is True]
        assert len(lowvram_mods) > 0 and len(resident_mods) > 0
        pp_flux.pre_run()
        try:
            with torch.no_grad():
                out = pp_flux.model.diffusion_model(x, t, ctx, y=y)
            torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
        finally:
            pp_flux.cleanup()
    finally:
        pipeline_parallel.unshard_diffusion_model(pp_flux)


def test_tier3_tp_automatic_overflow_fallback_diffusion_and_te() -> None:
    """TP must automatically fall back to Tier 2 PP (hybrid_vbar) or Tier 1 (cpu_spill) on VRAM overflow or Force Hybrid, and stay on TP when Off or budgets unknown."""
    from unittest import mock
    from comfy.ldm.flux.model import Flux
    from comfy.text_encoders.llama import BaseGenerate, BaseLlama, Llama2_, Llama2Config
    from modules import shared
    from modules_forge import multigpu, pipeline_parallel, pp_text_encoders, tp_sharding, vram_pool

    cpu = torch.device("cpu")
    devs2 = [cpu, cpu]
    GIB = 1024 ** 3

    # --- A. Diffusion TP -> Tier 2 PP (hybrid_vbar) fallback, Off keeps TP, unknown keeps TP ---
    dm = Flux(
        in_channels=4, out_channels=4, vec_in_dim=16, context_in_dim=32, hidden_size=96,
        mlp_ratio=2.0, num_heads=6, depth=2, depth_single_blocks=2, axes_dim=[4, 6, 6],
        theta=10000, patch_size=2, qkv_bias=True, guidance_embed=False, txt_ids_dims=[],
        dtype=torch.float32, device="cpu", operations=OPS,
    ).eval()
    _init_weights(dm, seed=920)
    base_p = _make_patcher(dm)
    dm_bytes = base_p.model_size()
    tiny_gb = f"{(dm_bytes * 0.25) / GIB:.9g}"  # 25% per GPU -> 50% combined < 100% model!
    asym_rank1_ovf_gb = f"10,{(dm_bytes * 0.1) / GIB:.9g}"  # sum > model, but rank 1 overflows!

    def _run_diff(offload_mode: str, max_vram_gb: str = ""):
        p_req = types.SimpleNamespace(
            multigpu_cfg_split="Off",
            multigpu_tp_balance="Uniform",
            multigpu_pp_microbatch="Auto (1F1B CFG/Batch/Tiles)",
            multigpu_cpu_offload_mode=offload_mode,
            multigpu_max_vram_per_gpu_gb=max_vram_gb,
            extra_generation_params={},
        )
        with mock.patch.object(multigpu, "cfg_split_max_gpus", return_value=1), \
             mock.patch.object(multigpu, "resolve_effective_shard_mode", return_value=("tier3", devs2)):
            return multigpu.apply_multigpu(p_req, base_p), p_req

    try:
        # 1. Unknown budgets (no CUDA, no cap) under Auto -> stays on Tier 3 TP!
        sh_unk, _ = _run_diff("Auto (Overflow to CPU)", "")
        assert sh_unk.tp_wrapper is not None and sh_unk.shard_plan is None

        # 2. Combined VRAM overflow under Auto -> automatically falls back to Tier 2 PP (hybrid_vbar=True)!
        sh_ovf, _ = _run_diff("Auto (Overflow to CPU)", tiny_gb)
        assert sh_ovf.tp_wrapper is None
        assert sh_ovf.shard_plan is not None and sh_ovf.shard_plan.hybrid_vbar is True

        # 3. Single-rank overflow (asymmetric cap) under Auto -> automatically falls back to Tier 2 PP!
        sh_asym, _ = _run_diff("Auto (Overflow to CPU)", asym_rank1_ovf_gb)
        assert sh_asym.tp_wrapper is None
        assert sh_asym.shard_plan is not None and sh_asym.shard_plan.hybrid_vbar is True

        # 4. Force Hybrid (even with no cap / ample VRAM) -> falls back from TP to Tier 2 PP (hybrid_vbar=True)!
        sh_fh, _ = _run_diff("Force Hybrid (GPUs + CPU Budget)", "")
        assert sh_fh.tp_wrapper is None
        assert sh_fh.shard_plan is not None and sh_fh.shard_plan.hybrid_vbar is True

        # 5. Off (GPUs Only) even with tiny cap -> stays on Tier 3 TP!
        sh_off_mode, _ = _run_diff("Off (GPUs Only)", tiny_gb)
        assert sh_off_mode.tp_wrapper is not None and sh_off_mode.shard_plan is None

        # 6. Non-PP model overflowing under TP -> falls back through Tier 2 PP to Tier 1 (cpu_spill)!
        dev0, dev1 = torch.device("cuda:0"), torch.device("cuda:1")

        class _NonPPChain(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(128, 128, bias=False)) for _ in range(4)])

        non_pp_m = _NonPPChain()
        non_pp_p = _make_patcher(non_pp_m)
        non_pp_p.load_device = dev0
        blk_b = 128 * 128 * 4
        p_req_t1 = types.SimpleNamespace(
            multigpu_cfg_split="Off",
            multigpu_tp_balance="Uniform",
            multigpu_cpu_offload_mode="Auto (Overflow to CPU)",
            multigpu_max_vram_per_gpu_gb=f"{blk_b / GIB:.9g},{blk_b / GIB:.9g}",
            extra_generation_params={},
        )
        with mock.patch.object(multigpu, "cfg_split_max_gpus", return_value=1), \
             mock.patch.object(multigpu, "resolve_effective_shard_mode", return_value=("tier3", [dev0, dev1])), \
             mock.patch.object(pipeline_parallel, "supports_pp_diffusion", return_value=False):
            sh_t1 = multigpu.apply_multigpu(p_req_t1, non_pp_p)
        try:
            assert sh_t1.tp_wrapper is None and sh_t1.shard_plan is None
            assert sh_t1.peer_offload_plan is not None
            assert sh_t1.peer_offload_plan.device_bytes.get(cpu, 0) > 0
            assert len(sh_t1.peer_offload_plan.cpu_spill_modules) > 0
        finally:
            vram_pool.unshard_vram_pool(sh_t1)
    finally:
        multigpu._clear_active_diffusion_sharding(base_p)

    # --- B. Text Encoder TP -> TE PP (hybrid_vbar) fallback ---
    class _MiniLlamaTE(BaseLlama, BaseGenerate, nn.Module):
        def __init__(self):
            super().__init__()
            cfg = Llama2Config(
                vocab_size=64, hidden_size=96, intermediate_size=192, num_hidden_layers=4,
                num_attention_heads=6, num_key_value_heads=6, rms_norm_eps=1e-6,
                rope_theta=10000.0, transformer_type="llama", final_norm=True, lm_head=True,
            )
            cfg.head_dim = 16
            self.num_layers = cfg.num_hidden_layers
            self.model = Llama2_(cfg, device="cpu", dtype=torch.float32, ops=OPS)
            self.dtype = torch.float32

    te_wrap = _MiniLlamaTE().eval()
    _init_weights(te_wrap, seed=921)
    te_bytes = comfy.model_management.module_size(te_wrap)
    te_tiny_gb = f"{(te_bytes * 0.25) / GIB:.9g}"

    def _run_te(te_mode: str, offload_mode: str, max_vram_gb: str = "", shard_devs=None):
        clip = _FakeCLIP(copy.deepcopy(te_wrap))
        clip.patcher.load_device = torch.device("meta:0")
        opts = types.SimpleNamespace(
            multigpu_te_shard_mode=te_mode,
            multigpu_tp_balance="Uniform",
            multigpu_vram_pool_reserve_mb=0,
            multigpu_cpu_offload_mode=offload_mode,
            multigpu_max_vram_per_gpu_gb=max_vram_gb,
        )
        with mock.patch.object(shared, "opts", opts), \
             mock.patch.object(multigpu, "is_available", return_value=True), \
             mock.patch.object(multigpu, "resolve_shard_devices", return_value=list(shard_devs or devs2)):
            return multigpu.apply_te_sharding(clip)

    cuda_devs2 = [torch.device("cuda:0"), torch.device("cuda:1")]
    # 1. TE TP + Auto + tiny cap -> falls back to TE PP with hybrid_vbar=True (zero CUDA init)!
    sh_te_ovf = _run_te("Tensor Parallel", "Auto (Overflow to CPU)", te_tiny_gb, shard_devs=cuda_devs2)
    try:
        assert getattr(sh_te_ovf.patcher, "tp_wrapper", None) is None
        assert getattr(sh_te_ovf.patcher, "shard_plan", None) is not None
        assert sh_te_ovf.patcher.shard_plan.hybrid_vbar is True
        assert sh_te_ovf.patcher.shard_plan.stage_devices == cuda_devs2
    finally:
        pp_text_encoders.unshard_te_pipeline_parallel(sh_te_ovf)

    # 2. TE TP + Force Hybrid -> falls back to TE PP with hybrid_vbar=True!
    sh_te_fh = _run_te("Tensor Parallel", "Force Hybrid (GPUs + CPU Budget)", "", shard_devs=cuda_devs2)
    try:
        assert getattr(sh_te_fh.patcher, "tp_wrapper", None) is None
        assert getattr(sh_te_fh.patcher, "shard_plan", None) is not None
        assert sh_te_fh.patcher.shard_plan.hybrid_vbar is True
    finally:
        pp_text_encoders.unshard_te_pipeline_parallel(sh_te_fh)

    # 3. TE TP + Off (GPUs Only) + tiny cap -> stays on TE TP!
    sh_te_off = _run_te("Tensor Parallel", "Off (GPUs Only)", te_tiny_gb, shard_devs=devs2)
    try:
        assert getattr(sh_te_off.patcher, "tp_wrapper", None) is not None
        assert getattr(sh_te_off.patcher, "shard_plan", None) is None
    finally:
        tp_sharding.unshard_tp_model(sh_te_off)

    # 4. TE TP + Auto + no cap (known_budgets=False) -> stays on TE TP!
    sh_te_unk = _run_te("Tensor Parallel", "Auto (Overflow to CPU)", "", shard_devs=devs2)
    try:
        assert getattr(sh_te_unk.patcher, "tp_wrapper", None) is not None
        assert getattr(sh_te_unk.patcher, "shard_plan", None) is None
    finally:
        tp_sharding.unshard_tp_model(sh_te_unk)


def test_multigpu_cpu_offload_lifecycle_repros_no_extra_mem_inflation_or_vbar_leak() -> None:
    """Regression tests for MultiGPU + CPU offload lifecycle invariants:
    1) _multigpu_mp_partially_load credits only primary GPU's freed bytes (never peer GPUs') to extra_memory;
    2) _multigpu_dyn_load & _dyn_load close stale peer dynamic_vbars, clear stale _v handles, and deactivate peer pins on stage drop / Off;
    3) dynamic_vram.after_stage() deactivates dynamic_pins across ALL stage GPUs (not only load_device).
    """
    from unittest import mock
    import comfy.memory_management as cmm
    import comfy.model_management as mm
    import comfy.model_patcher as mp
    import comfy.model_prefetch as mpf
    import comfy.system_memory as csm
    import comfy_aimdo.host_buffer
    import comfy_aimdo.model_vbar
    from modules_forge import comfy_multigpu_patcher, dynamic_vram, pipeline_parallel

    comfy_multigpu_patcher.install()
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")
    dev2 = torch.device("cuda:2")
    cpu = torch.device("cpu")

    # --- 1. _multigpu_mp_partially_load primary-only extra_memory credit ---
    class _TwoStage96K(nn.Module):
        def __init__(self):
            super().__init__()
            self.s0 = nn.ModuleList([OPS.Linear(64, 64, bias=False) for _ in range(3)])  # 48 KiB
            self.s1 = nn.ModuleList([OPS.Linear(64, 64, bias=False) for _ in range(3)])  # 48 KiB

    m_96k = _TwoStage96K()
    mod_b = 64 * 64 * 4  # 16 KiB
    p_96k = mp.ModelPatcher(m_96k, load_device=dev0, offload_device=cpu)
    plan_2g = pipeline_parallel.PPShardPlan(
        stage_devices=[dev0, dev1],
        stage_ranges=[(0, 3), (3, 6)],
        module_device_map={"s0": dev0, "s1": dev1},
        device_bytes={dev0: 3 * mod_b, dev1: 3 * mod_b},
        family="flux",
        hybrid_vbar=False,
    )
    p_96k.shard_plan = plan_2g
    orig_mod_to = nn.Module.to

    def _noop_cuda_to(self_m, *args, **kwargs):
        dev = args[0] if args else kwargs.get("device")
        if isinstance(dev, torch.device) and dev.type == "cuda":
            return self_m
        return orig_mod_to(self_m, *args, **kwargs)

    with mock.patch.object(mm, "NUM_STREAMS", 0), \
         mock.patch.object(mm, "is_device_cuda", return_value=False), \
         mock.patch.object(p_96k, "patch_weight_to_device", return_value=None), \
         mock.patch.object(nn.Module, "to", _noop_cuda_to):
        # Load 48 KiB on dev0 + 48 KiB on dev1 (96 KiB total).
        p_96k.partially_load(dev0, extra_memory=4 * mod_b)
        assert p_96k.model.model_loaded_weight_memory == 6 * mod_b
        assert p_96k.model.model_loaded_weight_memory_per_device == {dev0: 3 * mod_b, dev1: 3 * mod_b}

        # Switch shard_plan = None (Off) with only 16 KiB free on dev0.
        # True available memory on dev0 after unloading is 48 KiB + 16 KiB = 64 KiB < 96 KiB!
        p_96k.shard_plan = None
        recorded_load_args = []
        orig_load = p_96k.load

        def _spy_load(device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False):
            recorded_load_args.append((lowvram_model_memory, full_load))
            return orig_load(
                device_to=device_to,
                lowvram_model_memory=lowvram_model_memory,
                force_patch_weights=force_patch_weights,
                full_load=full_load,
            )

        with mock.patch.object(p_96k, "load", side_effect=_spy_load):
            p_96k.partially_load(dev0, extra_memory=1 * mod_b)

        assert recorded_load_args == [(4 * mod_b, False)], recorded_load_args
        assert p_96k.model.model_lowvram is True

        # Also verify shard_plan_A -> shard_plan_B credits only dev0's freed bytes, not dev1's.
        p_96k.shard_plan = plan_2g
        p_96k.partially_load(dev0, extra_memory=4 * mod_b)
        assert p_96k.model.model_loaded_weight_memory_per_device == {dev0: 3 * mod_b, dev1: 3 * mod_b}

        plan_2g_tight = pipeline_parallel.PPShardPlan(
            stage_devices=[dev0, dev1],
            stage_ranges=[(0, 3), (3, 6)],
            module_device_map={"s0": dev0, "s1": dev1},
            device_bytes={dev0: 3 * mod_b, dev1: 3 * mod_b},
            family="flux",
            hybrid_vbar=True,
            device_budgets={dev0: 6 * mod_b, dev1: 6 * mod_b},
        )
        p_96k.shard_plan = plan_2g_tight
        recorded_load_args.clear()
        with mock.patch.object(p_96k, "load", side_effect=_spy_load):
            p_96k.partially_load(dev0, extra_memory=1 * mod_b)
        assert recorded_load_args == [(4 * mod_b, False)], recorded_load_args

    # --- 2 & 3. Stale peer dynamic_vbars / dynamic_pins cleanup + dynamic_vram.after_stage ---
    class _FakeHostBuffer:
        def __init__(self, *args, **kwargs):
            self.size = 0

    created_vbars: list = []

    class _FakeVBAR:
        def __init__(self, size, device_idx, pageout_callback=None):
            self.max_size = int(size)
            self.dev = torch.device("cuda", int(device_idx))
            self.closed = False
            self.watermarks = []
            self.current_watermark = self.max_size
            self.allocs = []
            self.offset = 0
            self.base_addr = 0x2000 + len(created_vbars) * 0x100000
            created_vbars.append(self)

        def prioritize(self):
            self.current_watermark = self.max_size

        def set_watermark(self, limit):
            val = int(limit)
            self.watermarks.append(val)
            self.current_watermark = val

        def alloc(self, size):
            off = self.offset
            self.allocs.append(int(size))
            self.offset += int(size)
            return (self, self.base_addr + off, int(size))

        def loaded_size(self):
            return 0

        def free_memory(self, n):
            return 0

        def close(self):
            self.closed = True

    class _ThreeStageDyn(nn.Module):
        def __init__(self):
            super().__init__()
            self.s0 = OPS.Linear(128, 128, bias=False)
            self.s1 = OPS.Linear(128, 128, bias=False)
            self.s2 = OPS.Linear(128, 128, bias=False)

    m_dyn = _ThreeStageDyn()
    m_dyn.comfy_writable = False
    with mock.patch.object(comfy_aimdo.host_buffer, "HostBuffer", _FakeHostBuffer), \
         mock.patch.object(comfy_aimdo.model_vbar, "ModelVBAR", _FakeVBAR), \
         mock.patch.object(comfy_aimdo.model_vbar, "vbar_unpin", return_value=None), \
         mock.patch.object(mm, "synchronize", return_value=None), \
         mock.patch.object(mpf, "cleanup_prefetch_queues", return_value=None):
        p_dyn = mp.ModelPatcherDynamic(m_dyn, load_device=dev0, offload_device=cpu)
        v0, v1, v2 = _FakeVBAR(1024 * 1024, 0), _FakeVBAR(1024 * 1024, 1), _FakeVBAR(1024 * 1024, 2)
        p_dyn.model.dynamic_vbars = {dev0: v0, dev1: v1, dev2: v2}
        p_dyn.model.dynamic_pins[dev0]["hostbufs_initialized"] = True
        p_dyn.shard_plan = pipeline_parallel.PPShardPlan(
            stage_devices=[dev0, dev1, dev2],
            stage_ranges=[(0, 1), (1, 2), (2, 3)],
            module_device_map={"s0": dev0, "s1": dev1, "s2": dev2},
            device_bytes={dev0: 65536, dev1: 65536, dev2: 65536},
            family="flux",
            hybrid_vbar=True,
            device_budgets={dev0: 48 * 1024, dev1: 48 * 1024, dev2: 48 * 1024},
        )
        p_dyn.load(dev0, lowvram_model_memory=0, force_patch_weights=False, full_load=False)
        assert m_dyn.s0._v[0] is v0 and m_dyn.s1._v[0] is v1 and m_dyn.s2._v[0] is v2
        assert p_dyn.model.dynamic_pins[dev0]["active"] is True
        assert p_dyn.model.dynamic_pins[dev1]["active"] is True
        assert p_dyn.model.dynamic_pins[dev2]["active"] is True

        # 3. dynamic_vram.after_stage() deactivates ALL stage GPU dynamic_pins!
        with mock.patch.object(cmm, "aimdo_enabled", True), \
             mock.patch.object(mm, "loaded_models", return_value=[p_dyn]), \
             mock.patch.object(mm, "reset_cast_buffers", return_value=None), \
             mock.patch.object(mm, "cleanup_ephemeral_models", return_value=None), \
             mock.patch.object(comfy_aimdo.model_vbar, "vbars_reset_watermark_limits", return_value=None), \
             mock.patch.object(csm, "virtual_memory_available", return_value=64 * 1024 ** 3):
            dynamic_vram.after_stage()
        assert p_dyn.model.dynamic_pins[dev0]["active"] is False
        assert p_dyn.model.dynamic_pins[dev1]["active"] is False
        assert p_dyn.model.dynamic_pins[dev2]["active"] is False

        # Re-load on 3 GPUs, then drop dev2 -> hybrid_pp on [dev0, dev1] must rebuild VBARs cleanly
        # (closing v0/v1/v2 so no leaked holes remain) and allocate s2 onto the fresh dev1 VBAR.
        p_dyn.load(dev0, lowvram_model_memory=0, force_patch_weights=False, full_load=False)
        assert p_dyn.model.dynamic_pins[dev2]["active"] is True
        p_dyn.shard_plan = pipeline_parallel.PPShardPlan(
            stage_devices=[dev0, dev1],
            stage_ranges=[(0, 1), (1, 3)],
            module_device_map={"s0": dev0, "s1": dev1, "s2": dev1},
            device_bytes={dev0: 65536, dev1: 131072},
            family="flux",
            hybrid_vbar=True,
            device_budgets={dev0: 48 * 1024, dev1: 48 * 1024},
        )
        p_dyn.load(dev0, lowvram_model_memory=0, force_patch_weights=False, full_load=False)
        assert v0.closed is True and v1.closed is True and v2.closed is True
        assert dev2 not in p_dyn.model.dynamic_vbars
        assert p_dyn.model.dynamic_pins[dev2]["active"] is False
        assert dev2 not in p_dyn.model.model_loaded_weight_memory_per_device
        v0_2g = p_dyn.model.dynamic_vbars[dev0]
        v1_2g = p_dyn.model.dynamic_vbars[dev1]
        assert m_dyn.s0._v[0] is v0_2g and m_dyn.s1._v[0] is v1_2g and m_dyn.s2._v[0] is v1_2g
        assert v0_2g.current_watermark == 48 * 1024 and v1_2g.current_watermark == 48 * 1024

        # Transition hybrid_pp -> Off (shard_plan = None): must close v0_2g and v1_2g,
        # deactivate dev1 pin, and build a fresh single dev0 VBAR with full watermark.
        p_dyn.shard_plan = None
        p_dyn.load(dev0, lowvram_model_memory=0, force_patch_weights=False, full_load=False)
        assert v0_2g.closed is True and v1_2g.closed is True
        assert list(p_dyn.model.dynamic_vbars.keys()) == [dev0]
        v0_off = p_dyn.model.dynamic_vbars[dev0]
        assert v0_off is not v0_2g and v0_off.current_watermark == v0_off.max_size
        assert p_dyn.model.dynamic_pins[dev1]["active"] is False
        assert dev1 not in p_dyn.model.model_loaded_weight_memory_per_device
        assert m_dyn.s0._v[0] is v0_off and m_dyn.s1._v[0] is v0_off and m_dyn.s2._v[0] is v0_off


def test_dynamic_vram_1gpu_to_hybrid_pp_to_off_and_unshard_eviction() -> None:
    """Reproduce live 5090+5080 crash: stale _v_signature/_v_weight across VBAR switch, watermark order, Tier 1 spill order, and unshard eviction."""
    from unittest import mock

    import comfy.model_management as mm
    import comfy.model_patcher as mp
    import comfy.model_prefetch as mpf
    import comfy_aimdo.host_buffer
    import comfy_aimdo.model_vbar
    from modules_forge import comfy_multigpu_patcher, multigpu, pipeline_parallel, vram_pool

    comfy_multigpu_patcher.install()

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    cpu = torch.device("cpu")

    class _FakeHostBuffer:
        def __init__(self, *args, **kwargs):
            self.size = 0

    created: list = []

    class _FakeVBAR:
        def __init__(self, size, device_idx, pageout_callback=None):
            self.max_size = int(size)
            self.dev = torch.device("cuda", int(device_idx))
            self.closed = False
            self.prioritized = 0
            self.watermarks = []
            self.current_watermark = self.max_size
            self.offset = 0
            self.base_addr = 0x10000 + len(created) * 0x1000000
            created.append(self)

        def prioritize(self):
            self.prioritized += 1
            self.current_watermark = self.max_size

        def set_watermark(self, limit):
            val = int(limit)
            self.watermarks.append(val)
            self.current_watermark = val

        def alloc(self, size):
            off = self.offset
            self.offset += int(size)
            return (self, self.base_addr + off, int(size))

        def loaded_size(self):
            return 0

        def free_memory(self, n):
            return 0

        def close(self):
            self.closed = True

    class _TwoStage(nn.Module):
        def __init__(self):
            super().__init__()
            self.stage0 = OPS.Linear(128, 128, bias=False)
            self.stage1 = OPS.Linear(128, 128, bias=False)

    m = _TwoStage()
    m.comfy_writable = False

    with mock.patch.object(comfy_aimdo.host_buffer, "HostBuffer", _FakeHostBuffer), \
         mock.patch.object(comfy_aimdo.model_vbar, "ModelVBAR", _FakeVBAR), \
         mock.patch.object(comfy_aimdo.model_vbar, "vbar_unpin", return_value=None), \
         mock.patch.object(mm, "synchronize", return_value=None), \
         mock.patch.object(mm, "cleanup_vbar_casts", return_value=None), \
         mock.patch.object(mpf, "cleanup_prefetch_queues", return_value=None):
        p = mp.ModelPatcherDynamic(m, load_device=dev0, offload_device=cpu)
        p.model.dynamic_pins[dev0]["hostbufs_initialized"] = True

        # 1. Start in 1-GPU Dynamic VRAM (Off) and simulate completed cuda:0 forward caching _v_signature/_v_weight.
        p.shard_plan = None
        p.load(dev0, lowvram_model_memory=0, force_patch_weights=False, full_load=False)
        v_initial = p.model.dynamic_vbars[dev0]
        assert m.stage0._v[0] is v_initial and m.stage1._v[0] is v_initial
        stale_w = torch.zeros(1)
        for mod in (m.stage0, m.stage1):
            mod._v_signature = (1, 0)
            mod._v_weight = stale_w
            mod._v_bias = None
            mod._v_block = mod._v

        # 2. Transition 1-GPU -> hybrid_pp (dev0: 64 MiB, dev1: 32 MiB).
        cap0 = 64 * 1024 * 1024
        cap1 = 32 * 1024 * 1024
        p.shard_plan = pipeline_parallel.PPShardPlan(
            stage_devices=[dev0, dev1],
            stage_ranges=[(0, 1), (1, 2)],
            module_device_map={"stage0": dev0, "stage1": dev1},
            device_bytes={dev0: 65536, dev1: 65536},
            family="krea2",
            hybrid_vbar=True,
            device_budgets={dev0: cap0, dev1: cap1},
        )
        p.load(dev0, lowvram_model_memory=0, force_patch_weights=False, full_load=False)
        assert v_initial.closed is True
        v_hyb0 = p.model.dynamic_vbars[dev0]
        v_hyb1 = p.model.dynamic_vbars[dev1]
        assert v_hyb0 is not v_initial
        assert v_hyb0.offset == 65536 and v_hyb1.offset == 65536
        assert m.stage0._v[0] is v_hyb0 and m.stage1._v[0] is v_hyb1
        # Stale cuda:0 signature & weight MUST be cleared so stage1 cannot reuse cuda:0 tensor on cuda:1.
        for mod in (m.stage0, m.stage1):
            assert mod._v_signature is None
            assert not hasattr(mod, "_v_weight")
            assert not hasattr(mod, "_v_bias")
        # Watermarks MUST hold after prioritize().
        assert v_hyb0.current_watermark <= cap0
        assert v_hyb1.current_watermark <= cap1

        # 3. Reload with SAME hybrid_pp plan -> reuses VBARs AND preserves watermark after prioritize().
        p.load(dev0, lowvram_model_memory=0, force_patch_weights=False, full_load=False)
        assert p.model.dynamic_vbars[dev0] is v_hyb0 and p.model.dynamic_vbars[dev1] is v_hyb1
        assert v_hyb0.closed is False and v_hyb1.closed is False
        assert v_hyb0.current_watermark <= cap0
        assert v_hyb1.current_watermark <= cap1

        # 4. Transition hybrid_pp -> Off -> closes both VBARs, fresh dev0 VBAR with full watermark.
        p.shard_plan = None
        p.load(dev0, lowvram_model_memory=0, force_patch_weights=False, full_load=False)
        assert v_hyb0.closed is True and v_hyb1.closed is True
        v_off = p.model.dynamic_vbars[dev0]
        assert list(p.model.dynamic_vbars.keys()) == [dev0]
        assert v_off is not v_hyb0 and v_off.current_watermark == v_off.max_size
        assert m.stage0._v[0] is v_off and m.stage1._v[0] is v_off

        # 5. Tier 1 Dynamic VRAM CPU spill: spill module allocated AFTER primary module + watermark set.
        p.peer_offload_plan = vram_pool.PeerOffloadPlan(
            compute_device=dev0,
            pool_devices=[dev1],
            primary_budget_bytes=32 * 1024 * 1024,
            module_device_map={"stage0": cpu, "stage1": dev0},
            device_bytes={dev0: 65536},
            cpu_spill_modules={"stage0"},
        )
        p.load(dev0, lowvram_model_memory=0, force_patch_weights=False, full_load=False)
        v_t1 = p.model.dynamic_vbars[dev0]
        assert v_off.closed is True
        assert m.stage1._v[1] < m.stage0._v[1], "CPU-spill module must be allocated after primary-resident module"
        assert v_t1.current_watermark == 32 * 1024 * 1024

    # 6. _clear_active_diffusion_sharding unloads LoadedModel even when lm.model is base_unet BEFORE unshard_diffusion_model.
    m2 = _TwoStage()
    base_p = mp.ModelPatcher(m2, load_device=dev0, offload_device=cpu)
    base_p.shard_plan = pipeline_parallel.PPShardPlan(
        stage_devices=[dev0, dev1],
        stage_ranges=[(0, 1), (1, 2)],
        module_device_map={"stage0": dev0, "stage1": dev1},
        device_bytes={dev0: 65536, dev1: 65536},
        family="krea2",
        hybrid_vbar=False,
    )
    order: list[str] = []

    class _FakeLM:
        def __init__(self, mdl):
            self.model = mdl

        def model_unload(self):
            order.append("unload")

    fake_lm = _FakeLM(base_p)
    orig_loaded = list(mm.current_loaded_models)
    try:
        mm.current_loaded_models[:] = [fake_lm]
        with mock.patch.object(
            pipeline_parallel,
            "unshard_diffusion_model",
            side_effect=lambda _t: order.append("unshard"),
        ), mock.patch.object(mm, "soft_empty_cache", return_value=None):
            multigpu._clear_active_diffusion_sharding(base_p)
        assert order == ["unload", "unshard"], order
        assert fake_lm not in mm.current_loaded_models
    finally:
        mm.current_loaded_models[:] = orig_loaded


# ---------------------------------------------------------------------------
# 7. Zero-CUDA-Init Invariant
# ---------------------------------------------------------------------------


def test_zero_cuda_init_invariant() -> None:
    assert not torch.cuda.is_initialized(), "CUDA was unexpectedly initialized during CPU E2E tests!"


# ---------------------------------------------------------------------------
# Direct runner (for Python 3.12 without pytest)
# ---------------------------------------------------------------------------


def _run_all() -> None:
    tests = [
        test_tier1_virtual_vram_ring_baked_lora_and_quantized_parity,
        test_tier2_pp_calc_cond_batch_1f1b_and_cache_gates_parity,
        test_tier3_tp_all_9_diffusion_families_symmetric_and_asymmetric,
        test_tier3_tp_quantized_int8_convrot_gguf_and_loras_parity,
        test_tier3_tp_all_4_te_families_forward_and_generate_parity,
        test_mode_switching_lifecycle_tier3_tier2_tier1_off_no_weight_corruption,
        test_apply_multigpu_live_mode_switching_and_o1_reuse,
        test_apply_multigpu_dynamic_delegate_anchoring_and_o1_reuse,
        test_tp_wrapper_preprocess_text_embeds_and_te_install_target_idempotency,
        test_coloaded_te_tp_and_moss_dit_tp_cfg1_to_cfg3_lifecycle,
        test_tier3_tp_ideogram4_and_minimax_h3_symmetric_and_asymmetric,
        test_tier3_tp_minimax_h3_asym_w4a8_swiglu_and_chunked_mlp,
        test_ace_music_flash_tier3_fallback_to_tier2_and_vram_pool_audit,
        test_qwen3vl_32b_te_pp_and_te_tp_parity,
        test_apply_multigpu_cached_reuse_preserves_request_easycache_transitions,
        test_apply_te_sharding_forwards_custom_tp_device_weights,
        test_apply_multigpu_torch_compile_pp_tp_on_on_off_on_lifecycle,
        test_apply_multigpu_cached_template_does_not_retain_first_request,
        test_apply_multigpu_torch_compile_plan_rebuilds_and_reconcile_recovery,
        test_apply_multigpu_torch_compile_new_batch_resets_and_preserves_hires,
        test_apply_multigpu_torch_compile_sage_propagates_before_compile_prep,
        test_apply_multigpu_late_gc_of_retired_clone_preserves_live_session,
        test_tier1_vram_pool_per_gpu_caps_and_cpu_spill,
        test_tier2_pp_diffusion_and_te_hybrid_vbar_budgets_and_watermarks,
        test_classic_mp_load_per_gpu_budget_lowvram_spill_and_parity,
        test_tier3_tp_automatic_overflow_fallback_diffusion_and_te,
        test_multigpu_cpu_offload_lifecycle_repros_no_extra_mem_inflation_or_vbar_leak,
        test_dynamic_vram_1gpu_to_hybrid_pp_to_off_and_unshard_eviction,
        test_zero_cuda_init_invariant,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"OK ({len(tests)}/{len(tests)} E2E diffusion & TE parity tests passed)")


if __name__ == "__main__":
    _run_all()
