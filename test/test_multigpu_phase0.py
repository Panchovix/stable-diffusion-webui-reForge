"""CPU-only unit tests for MultiGPU VRAM Aggregation Phase 0 foundations.

All tests run strictly without live GPU queries (CUDA_VISIBLE_DEVICES="").
Covers:
- comfy.model_management.current_stream(device) device forwarding
- LoadedModel & ModelPatcher multi-device accounting, peer_backup restore,
  partially_unload_device, free_memory secondary-device matching, and load_models_gpu
- comfy.model_prefetch (tid, device) MALLOC_GRAPHS isolation, thread-isolated
  PREFETCH_QUEUES, and device-scoped synchronize
- comfy.multigpu.MultiGPUThreadPool Triton allocator hook
- modules_forge.multigpu P2P probe (non-CUDA-initializing + cached), normalizers,
  resolve_shard_devices, resolve_effective_shard_mode crossover matrix,
  wants_classic_patcher, ensure_classic_patcher_for_sharding, apply_multigpu,
  apply_te_sharding, infotext_devices, load_settings, gpu_summary_html
- create_quick_bar non-device dropdown safety & shared_options registration
"""

from __future__ import annotations

import copy
import os
import subprocess
import sys
import threading
import types
from unittest import mock

import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _ensure_cpu_comfy_args() -> None:
    """Ensure comfy.cli_args selects CPU before comfy.model_management is imported."""
    import comfy.cli_args

    comfy.cli_args.args.cpu = True


_ensure_cpu_comfy_args()

from modules_forge import comfy_multigpu_patcher, multigpu_prefetch  # noqa: E402

comfy_multigpu_patcher.install()
multigpu_prefetch.install()


class _DummyPatcher:
    def __init__(self, device_str="cuda:0", *, dynamic=False, model_bytes=4 * 1024 ** 3, family_cls=None):
        self.load_device = torch.device(device_str)
        self.offload_device = torch.device("cpu")
        if family_cls is not None:
            dm = type(family_cls, (), {})()
        else:
            dm = torch.nn.Linear(2, 2)
        self.model = types.SimpleNamespace(diffusion_model=dm)
        self._dynamic = dynamic
        self._size = model_bytes
        self.additional_models = {}
        self.model_options = {}
        self.hook_backup = {}
        self.parent = None
        self.size = model_bytes

    def is_dynamic(self):
        return self._dynamic

    def model_size(self):
        return self._size

    def get_additional_models_with_key(self, key):
        return list(self.additional_models.get(key, []))

    def set_additional_models(self, key, val):
        self.additional_models[key] = list(val)

    def clone(self, *, disable_dynamic=False):
        c = copy.copy(self)
        if disable_dynamic:
            c._dynamic = False
        c.additional_models = {k: list(v) for k, v in self.additional_models.items()}
        c.model_options = dict(self.model_options)
        return c


# ---------------------------------------------------------------------------
# 1. comfy.model_management.current_stream(device)
# ---------------------------------------------------------------------------


def test_current_stream_passes_device_to_cuda_and_xpu():
    import comfy.model_management as mm

    dev1 = torch.device("cuda", 1)
    sentinel_cuda = object()
    with (
        mock.patch.object(mm, "is_device_cuda", side_effect=lambda d: getattr(d, "type", None) == "cuda"),
        mock.patch.object(torch.cuda, "current_stream", return_value=sentinel_cuda) as cuda_cs,
    ):
        assert mm.current_stream(dev1) is sentinel_cuda
        cuda_cs.assert_called_once_with(dev1)

    xpu_dev = types.SimpleNamespace(type="xpu", index=1)
    sentinel_xpu = object()
    fake_xpu = types.SimpleNamespace(current_stream=mock.Mock(return_value=sentinel_xpu))
    with (
        mock.patch.object(mm, "is_device_cuda", return_value=False),
        mock.patch.object(mm, "is_device_xpu", return_value=True),
        mock.patch.object(torch, "xpu", fake_xpu, create=True),
    ):
        assert mm.current_stream(xpu_dev) is sentinel_xpu
        fake_xpu.current_stream.assert_called_once_with(xpu_dev)

    assert mm.current_stream(None) is None
    assert mm.current_stream(torch.device("cpu")) is None


# ---------------------------------------------------------------------------
# 2. ModelPatcher & LoadedModel multi-device accounting / eviction
# ---------------------------------------------------------------------------


def test_model_patcher_phase0_attrs_clone_and_loaded_devices():
    from comfy.model_patcher import ModelPatcher

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    mod = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    p = ModelPatcher(mod, dev0, torch.device("cpu"))

    assert p.shard_plan is None
    assert p.peer_offload_plan is None
    assert p.peer_backup == {}
    assert p.loaded_devices() == [dev0]
    assert p.model_size_by_device() == {dev0: p.model_size()}
    assert p.loaded_size_by_device() == {dev0: 0}

    shard_plan = types.SimpleNamespace(
        stage_devices=[dev0, dev1],
        device_bytes={dev0: 1000, dev1: 2000},
    )
    p.shard_plan = shard_plan
    p.model.model_loaded_weight_memory_per_device = {dev0: 1000, dev1: 1500}

    assert p.loaded_devices() == [dev0, dev1]
    assert p.model_size_by_device() == {dev0: 1000, dev1: 2000}
    assert p.loaded_size_by_device() == {dev0: 1000, dev1: 1500}

    cloned = p.clone()
    assert cloned.shard_plan is shard_plan
    assert cloned.peer_offload_plan is p.peer_offload_plan
    assert cloned.peer_backup is p.peer_backup

    # Distinct model_override should NOT alias peer_backup
    other_mod = torch.nn.Linear(2, 2)
    other_override = (other_mod, ({}, {}, {}, set()))
    cloned_other = p.clone(model_override=other_override)
    assert cloned_other.peer_backup is not p.peer_backup


def test_loaded_model_multidevice_accounting_and_partial_peer_eviction():
    import comfy.model_management as mm
    from comfy.model_patcher import ModelPatcher

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)

    class TwoBlockModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block0 = torch.nn.Linear(4, 4, bias=False)
            self.block1 = torch.nn.Linear(4, 4, bias=False)

    mod = TwoBlockModel()
    orig_w1 = mod.block1.weight.detach().clone()
    peer_w1 = torch.ones_like(orig_w1) * 7.0
    mod.block1.weight = torch.nn.Parameter(peer_w1, requires_grad=False)
    mod.block1._peer_source_device = dev1

    w0_bytes = mod.block0.weight.nbytes
    w1_bytes = orig_w1.nbytes

    patcher = ModelPatcher(mod, dev0, torch.device("cpu"))
    patcher.peer_offload_plan = types.SimpleNamespace(
        active_devices=lambda: [dev0, dev1],
        device_bytes={dev0: w0_bytes, dev1: w1_bytes},
    )
    patcher.peer_backup["block1.weight"] = (orig_w1, dev1)
    mod.model_loaded_weight_memory = w0_bytes + w1_bytes
    mod.model_loaded_weight_memory_per_device = {dev0: w0_bytes, dev1: w1_bytes}

    lm = mm.LoadedModel(patcher)
    assert lm.loaded_devices() == [dev0, dev1]
    assert lm.loaded_size_per_device() == {dev0: w0_bytes, dev1: w1_bytes}
    assert lm.model_size_per_device() == {dev0: w0_bytes, dev1: w1_bytes}
    assert lm.model_memory_required(dev0) == 0
    assert lm.model_memory_required(dev1) == 0

    # Simulate partial peer residency before load
    mod.model_loaded_weight_memory_per_device[dev1] = 0
    assert lm.model_memory_required(dev1) == w1_bytes
    mod.model_loaded_weight_memory_per_device[dev1] = w1_bytes

    # free_memory targeting secondary device cuda:1 must match this LoadedModel
    # and restore peer_backup on cuda:1 WITHOUT unloading/detaching cuda:0!
    saved_loaded = list(mm.current_loaded_models)
    try:
        mm.current_loaded_models[:] = [lm]
        lm.real_model = mock.Mock(return_value=mod)
        lm.model_finalizer = mock.Mock()
        detach_spy = mock.Mock(side_effect=patcher.detach)
        with (
            mock.patch.object(patcher, "detach", detach_spy),
            mock.patch.object(mm, "cleanup_models_gc"),
            mock.patch.object(mm, "get_free_memory", side_effect=lambda d, torch_free_too=False: (0, 0) if torch_free_too else 0),
            mock.patch.object(mm, "soft_empty_cache"),
        ):
            unloaded = mm.free_memory(w1_bytes, dev1)

        assert unloaded == []
        assert lm in mm.current_loaded_models
        assert detach_spy.call_count == 0
        assert "block1.weight" not in patcher.peer_backup
        assert torch.equal(mod.block1.weight.detach(), orig_w1)
        assert not hasattr(mod.block1, "_peer_source_device")
        assert mod.model_loaded_weight_memory_per_device.get(dev1, 0) == 0
        assert mod.model_loaded_weight_memory_per_device.get(dev0, 0) == w0_bytes
    finally:
        mm.current_loaded_models[:] = saved_loaded


def test_restore_peer_backups_on_unpatch_and_dynamic_pins_guard():
    import comfy.model_management as mm
    from comfy.model_patcher import ModelPatcher, ModelPatcherDynamic

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)

    # 1. ModelPatcher.unpatch_model restores peer_backup (including meta tensors) without leaking
    mod = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False))
    meta_orig = torch.empty((4, 4), device="meta")
    mod[1]._peer_source_device = dev1
    patcher = ModelPatcher(mod, dev0, torch.device("cpu"))
    patcher.peer_backup["1.weight"] = (meta_orig, dev1)
    mod.model_loaded_weight_memory = mod[0].weight.nbytes + mod[1].weight.nbytes
    mod.model_loaded_weight_memory_per_device = {dev0: mod[0].weight.nbytes, dev1: mod[1].weight.nbytes}

    patcher.unpatch_model(device_to=torch.device("cpu"), unpatch_weights=True)
    assert patcher.peer_backup == {}
    assert mod[1].weight.is_meta
    assert not hasattr(mod[1], "_peer_source_device")
    assert mod.model_loaded_weight_memory_per_device == {}

    # 2. ModelPatcherDynamic.restore_loaded_backups also restores peer_backup
    mod_dyn = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False))
    orig_w = mod_dyn[1].weight.detach().clone()
    mod_dyn[1].weight = torch.nn.Parameter(torch.zeros_like(orig_w), requires_grad=False)
    mod_dyn[1]._peer_source_device = dev1
    with mock.patch.object(ModelPatcherDynamic, "register_load_device", return_value=None):
        dyn_patcher = ModelPatcherDynamic(mod_dyn, dev0, torch.device("cpu"))
    dyn_patcher.peer_backup["1.weight"] = (orig_w, dev1)
    mod_dyn.model_loaded_weight_memory_per_device = {dev0: 64, dev1: orig_w.nbytes}

    dyn_patcher.restore_loaded_backups()
    assert dyn_patcher.peer_backup == {}
    assert torch.equal(mod_dyn[1].weight.detach(), orig_w)
    assert not hasattr(mod_dyn[1], "_peer_source_device")

    # 3. free_memory(..., device=dev1, for_dynamic=True) safely guards missing dev1 in dynamic_pins
    mod_dyn.dynamic_pins = {dev0: {"active": True}}
    mod_dyn.model_loaded_weight_memory = orig_w.nbytes
    mod_dyn.model_loaded_weight_memory_per_device = {dev0: 64, dev1: orig_w.nbytes}
    dyn_patcher.peer_backup["1.weight"] = (orig_w, dev1)
    dyn_patcher.peer_offload_plan = types.SimpleNamespace(
        active_devices=lambda: [dev0, dev1],
        device_bytes={dev0: 64, dev1: orig_w.nbytes},
    )
    lm_dyn = mm.LoadedModel(dyn_patcher)
    lm_dyn.real_model = mock.Mock(return_value=mod_dyn)
    lm_dyn.model_finalizer = mock.Mock()
    saved_loaded = list(mm.current_loaded_models)
    try:
        mm.current_loaded_models[:] = [lm_dyn]
        with (
            mock.patch.object(mm, "cleanup_models_gc"),
            mock.patch.object(mm, "get_free_memory", side_effect=lambda d, torch_free_too=False: (0, 0) if torch_free_too else 0),
            mock.patch.object(mm, "soft_empty_cache"),
        ):
            # Must not raise KeyError on dynamic_pins[dev1]
            mm.free_memory(orig_w.nbytes, dev1, for_dynamic=True)
    finally:
        mm.current_loaded_models[:] = saved_loaded
        if hasattr(mod_dyn, "dynamic_patchers"):
            mod_dyn.dynamic_patchers.clear()


def test_load_models_gpu_frees_memory_across_all_loaded_devices():
    import comfy.model_management as mm
    from comfy.model_patcher import ModelPatcher

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    mod = torch.nn.Linear(4, 4, bias=False)
    patcher = ModelPatcher(mod, dev0, torch.device("cpu"))
    patcher.shard_plan = types.SimpleNamespace(
        stage_devices=[dev0, dev1],
        device_bytes={dev0: 512 * 1024 * 1024, dev1: 768 * 1024 * 1024},
    )

    freed_devices = []

    def fake_free_memory(memory_required, device, **kwargs):
        freed_devices.append((device, memory_required))
        return []

    saved_loaded = list(mm.current_loaded_models)
    try:
        mm.current_loaded_models.clear()
        with (
            mock.patch.object(mm, "cleanup_models_gc"),
            mock.patch.object(mm, "free_memory", side_effect=fake_free_memory),
            mock.patch.object(mm, "get_free_memory", return_value=16 * 1024 ** 3),
            mock.patch.object(patcher, "model_patches_to"),
            mock.patch.object(patcher, "partially_load", return_value=0),
        ):
            mm.load_models_gpu([patcher])

        seen_devs = [d for d, _ in freed_devices]
        assert dev0 in seen_devs
        assert dev1 in seen_devs
    finally:
        mm.current_loaded_models[:] = saved_loaded


# ---------------------------------------------------------------------------
# 3. comfy.model_prefetch concurrency & device-scoped sync
# ---------------------------------------------------------------------------


def test_model_prefetch_malloc_graphs_thread_and_device_isolation_and_scoped_sync():
    import comfy.model_management as mm
    import comfy.model_prefetch as mp

    class FakeGraph:
        def __init__(self, device):
            self.device = device
            self.rogue_count = 0
            self.paused = 0
            self.resumed = 0
            self.popped = 0
            self.aborted = 0
            self.pushed = 0

        def push(self):
            self.pushed += 1

        def pop(self):
            self.popped += 1
            return False

        def pause(self, sync=False):
            self.paused += 1

        def resume(self, sync=False):
            self.resumed += 1

        def abort(self):
            self.aborted += 1

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    created: dict[tuple[int, torch.device], FakeGraph] = {}
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []
    cuda_sync_calls: list[torch.device] = []
    global_sync_calls: list[int] = []

    def fake_record(stream, assert_breaks):
        g = FakeGraph(stream)
        created[(threading.get_ident(), stream)] = g
        return g

    def worker(dev):
        try:
            with mp.malloc_graph_scope(dev):
                assert mp.malloc_graph_recording() is True
                barrier.wait(timeout=5.0)
                with mp.pause_malloc_graph():
                    pass
                barrier.wait(timeout=5.0)
            # Cleanup graph after recording ended -> must call device-scoped cuda synchronize
            mp.cleanup_malloc_graph()
        except BaseException as exc:
            errors.append(exc)

    with (
        mock.patch.object(mp, "malloc_graph_enabled", return_value=True),
        mock.patch.object(mp, "_warmup_blas"),
        mock.patch.object(mm, "current_stream", side_effect=lambda d: d),
        mock.patch.object(mm, "is_device_cuda", side_effect=lambda d: getattr(d, "type", None) == "cuda"),
        mock.patch.object(mm, "synchronize", side_effect=lambda: global_sync_calls.append(1)),
        mock.patch.object(torch.cuda, "synchronize", side_effect=lambda d=None: cuda_sync_calls.append(d)),
        mock.patch.object(mp.comfy_aimdo.malloc_graph, "record", side_effect=fake_record),
    ):
        t0 = threading.Thread(target=worker, args=(dev0,))
        t1 = threading.Thread(target=worker, args=(dev1,))
        t0.start()
        t1.start()
        t0.join(timeout=10.0)
        t1.join(timeout=10.0)

    assert not errors, errors
    assert len(created) == 2
    for g in created.values():
        assert g.paused == 1
        assert g.resumed == 1
        assert g.popped == 1
        assert g.aborted == 0
    assert set(cuda_sync_calls) == {dev0, dev1}
    assert global_sync_calls == []


def test_model_prefetch_queues_isolated_across_threads():
    import comfy.model_management as mm
    import comfy.model_prefetch as mp

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    topts = {"prefetch_dynamic_vbars": True}

    ready = threading.Barrier(2)
    cleaned = threading.Event()
    errors: list[BaseException] = []
    q_holder: dict[str, object] = {}

    def thread_a():
        try:
            q = mp.make_prefetch_queue([torch.nn.Linear(2, 2)], dev0, topts)
            assert q is not None
            q_holder["a"] = q
            ready.wait(timeout=5.0)
            mp.cleanup_prefetch_queues()
            cleaned.set()
        except BaseException as exc:
            errors.append(exc)

    def thread_b():
        try:
            q = mp.make_prefetch_queue([torch.nn.Linear(2, 2)], dev1, topts)
            assert q is not None
            q_holder["b"] = q
            ready.wait(timeout=5.0)
            assert cleaned.wait(timeout=5.0)
            # Thread A's cleanup must NOT have cleared or corrupted Thread B's queue
            assert len(q) == 3
            mp.cleanup_prefetch_queues()
        except BaseException as exc:
            errors.append(exc)

    with (
        mock.patch.object(mm, "NUM_STREAMS", 2),
        mock.patch.object(mm, "is_device_cpu", return_value=False),
        mock.patch.object(mm, "device_supports_non_blocking", return_value=True),
        mock.patch.object(mm, "cleanup_vbar_casts"),
    ):
        ta = threading.Thread(target=thread_a)
        tb = threading.Thread(target=thread_b)
        ta.start()
        tb.start()
        ta.join(timeout=10.0)
        tb.join(timeout=10.0)

    assert not errors, errors


def test_multigpu_thread_pool_calls_ensure_triton_allocator():
    import comfy.model_management as mm
    import comfy.multigpu as cmg
    from modules_forge import sdnq_quant

    dev1 = torch.device("cuda", 1)
    seen_alloc = []
    seen_set_dev = []

    with (
        mock.patch.object(mm, "set_torch_device", side_effect=lambda d: seen_set_dev.append(d)),
        mock.patch.object(sdnq_quant, "ensure_triton_allocator", side_effect=lambda d: seen_alloc.append(d)),
    ):
        pool = cmg.MultiGPUThreadPool([dev1])
        try:
            pool.submit(dev1, lambda: 42)
            res, err = pool.get_result(dev1)
            assert err is None and res == 42
        finally:
            pool.shutdown()

    assert seen_set_dev == [dev1]
    assert seen_alloc == [dev1]


# ---------------------------------------------------------------------------
# 4. modules_forge.multigpu P2P probe, normalizers, device resolution, crossover
# ---------------------------------------------------------------------------


def test_can_p2p_never_initializes_cuda_and_caches_when_initialized():
    from modules_forge import multigpu

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    dev2 = torch.device("cuda", 2)
    cpu = torch.device("cpu")

    multigpu.clear_p2p_cache()
    try:
        # 1. Uninitialized CUDA: MUST return False without calling can_device_access_peer or caching False
        with (
            mock.patch.object(torch.cuda, "is_initialized", return_value=False),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "can_device_access_peer", side_effect=AssertionError("must not probe CUDA")) as probe,
        ):
            assert multigpu.can_p2p(dev0, dev1) is False
            assert multigpu.p2p_access_matrix([dev0, dev1]) == {}
            assert probe.call_count == 0
            assert multigpu._P2P_CACHE == {}
        assert torch.cuda.is_initialized() is False

        # 2. Non-CUDA / same device / missing index -> False
        assert multigpu.can_p2p(cpu, dev0) is False
        assert multigpu.can_p2p(dev0, cpu) is False
        assert multigpu.can_p2p(dev0, dev0) is False
        assert multigpu.can_p2p(torch.device("cuda"), dev1) is False

        # 3. Initialized CUDA (mocked): probes once per ordered pair and caches
        calls = []

        def fake_peer(a, b):
            calls.append((a, b))
            return (a, b) != (0, 2)

        with (
            mock.patch.object(torch.cuda, "is_initialized", return_value=True),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "can_device_access_peer", side_effect=fake_peer),
        ):
            assert multigpu.can_p2p(dev0, dev1) is True
            assert multigpu.can_p2p(dev0, dev1) is True  # cache hit
            assert calls == [(0, 1)]

            matrix = multigpu.p2p_access_matrix([dev0, dev1, dev2])
            assert matrix == {
                (0, 1): True,
                (0, 2): False,
                (1, 0): True,
                (1, 2): True,
                (2, 0): True,
                (2, 1): True,
            }
            # (0, 1) was already cached so only the remaining 5 pairs were probed
            assert len(calls) == 6

            multigpu.clear_p2p_cache()
            assert multigpu._P2P_CACHE == {}
            assert multigpu.can_p2p(dev0, dev1) is True
            assert len(calls) == 7
    finally:
        multigpu.clear_p2p_cache()


def test_gpu_summary_html_p2p_and_sharding_without_cuda_init():
    from modules_forge import multigpu

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    multigpu.clear_p2p_cache()
    try:
        fake_opts = types.SimpleNamespace(multigpu_shard_mode="Off", multigpu_te_shard_mode="Off")
        fake_shared = types.SimpleNamespace(opts=fake_opts)

        with (
            mock.patch.object(multigpu, "visible_gpu_devices", return_value=[dev0, dev1]),
            mock.patch.object(multigpu, "_ACTIVE_PRIMARY_DEVICE", dev0),
            mock.patch.object(torch.cuda, "is_initialized", return_value=False),
            mock.patch.object(torch.cuda, "can_device_access_peer", side_effect=AssertionError("must not probe")),
            mock.patch.dict(sys.modules, {"modules.shared": fake_shared}),
            mock.patch("modules.shared", fake_shared, create=True),
        ):
            # Uninitialized + Off -> no P2P line and no CUDA probe
            html_plain = multigpu.gpu_summary_html()
            assert "Visible GPUs (2):" in html_plain
            assert "P2P:" not in html_plain
            assert "Sharding:" not in html_plain

            # Uninitialized + non-Off sharding -> shows Sharding status without initializing CUDA
            fake_opts.multigpu_shard_mode = "Auto (Overflow + Speed)"
            fake_opts.multigpu_te_shard_mode = "Pipeline Parallel"
            html_shard = multigpu.gpu_summary_html()
            assert "Sharding: Auto (Overflow + Speed)" in html_shard
            assert "TE Sharding: Pipeline Parallel" in html_shard
            assert "P2P:" not in html_shard

        # Cached P2P -> displays compact P2P status line
        multigpu._P2P_CACHE[(0, 1)] = True
        multigpu._P2P_CACHE[(1, 0)] = True
        fake_opts.multigpu_shard_mode = "Off"
        fake_opts.multigpu_te_shard_mode = "Off"
        with (
            mock.patch.object(multigpu, "visible_gpu_devices", return_value=[dev0, dev1]),
            mock.patch.object(multigpu, "_ACTIVE_PRIMARY_DEVICE", dev0),
            mock.patch.object(torch.cuda, "is_initialized", return_value=False),
            mock.patch.dict(sys.modules, {"modules.shared": fake_shared}),
            mock.patch("modules.shared", fake_shared, create=True),
        ):
            html_p2p = multigpu.gpu_summary_html()
            assert "P2P: direct (2/2 pairs)" in html_p2p
    finally:
        multigpu.clear_p2p_cache()


def test_normalizers_and_vram_pool_reserve_bytes():
    from modules_forge import multigpu

    assert multigpu.normalize_shard_mode("Off") == "off"
    assert multigpu.normalize_shard_mode("none") == "off"
    assert multigpu.normalize_shard_mode("") == "off"
    assert multigpu.normalize_shard_mode(False) == "off"
    assert multigpu.normalize_shard_mode("auto") == "auto"
    assert multigpu.normalize_shard_mode("Auto (Overflow + Speed)") == "auto"
    assert multigpu.normalize_shard_mode("Auto (Overflow Only)") == "auto_overflow"
    assert multigpu.normalize_shard_mode("overflow") == "auto_overflow"
    assert multigpu.normalize_shard_mode("Virtual VRAM Pool (Tier 1)") == "tier1"
    assert multigpu.normalize_shard_mode("tier1") == "tier1"
    assert multigpu.normalize_shard_mode("offload") == "tier1"
    assert multigpu.normalize_shard_mode("pool") == "tier1"
    assert multigpu.normalize_shard_mode("Pipeline Parallel (Tier 2)") == "tier2"
    assert multigpu.normalize_shard_mode("tier2") == "tier2"
    assert multigpu.normalize_shard_mode("pp") == "tier2"
    assert multigpu.normalize_shard_mode("Tensor Parallel (Tier 3)") == "tier3"
    assert multigpu.normalize_shard_mode("tier3") == "tier3"
    assert multigpu.normalize_shard_mode("tp") == "tier3"

    assert multigpu.normalize_te_shard_mode("Off") == "off"
    assert multigpu.normalize_te_shard_mode("Auto") == "auto"
    assert multigpu.normalize_te_shard_mode("Pipeline Parallel") == "pp"
    assert multigpu.normalize_te_shard_mode("pp") == "pp"
    assert multigpu.normalize_te_shard_mode("Tensor Parallel") == "tp"
    assert multigpu.normalize_te_shard_mode("tp") == "tp"

    assert multigpu.normalize_pp_microbatch("Auto (1F1B CFG/Batch/Tiles)") == "auto"
    assert multigpu.normalize_pp_microbatch("Force Split") == "force_split"
    assert multigpu.normalize_pp_microbatch("Sequential (VRAM only)") == "sequential"

    assert multigpu.normalize_tp_balance("Auto (Proportional / Asymmetric)") == "auto"
    assert multigpu.normalize_tp_balance("Uniform") == "uniform"

    fake_shared = types.SimpleNamespace(opts=types.SimpleNamespace(multigpu_vram_pool_reserve_mb=1024))
    with mock.patch.dict(sys.modules, {"modules.shared": fake_shared}):
        mods_pkg = sys.modules.get("modules")
        if mods_pkg is not None and hasattr(mods_pkg, "shared"):
            with mock.patch.object(mods_pkg, "shared", fake_shared):
                assert multigpu.vram_pool_reserve_bytes() == 1024 * 1024 * 1024
        else:
            assert multigpu.vram_pool_reserve_bytes() == 1024 * 1024 * 1024


def test_resolve_shard_devices_parsing_dedup_and_exclusion():
    from modules_forge import multigpu

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    dev2 = torch.device("cuda", 2)

    with mock.patch.object(multigpu, "visible_gpu_devices", return_value=[dev0, dev1, dev2]):
        # Auto modes place primary first
        assert multigpu.resolve_shard_devices(dev1, "Auto (All GPUs)") == [dev1, dev0, dev2]
        assert multigpu.resolve_shard_devices(dev0, "") == [dev0, dev1, dev2]
        assert multigpu.resolve_shard_devices(dev0, "auto") == [dev0, dev1, dev2]
        assert multigpu.resolve_shard_devices(dev2, "default") == [dev2, dev0, dev1]

        # Explicit comma-separated lists & numeric shorthand
        assert multigpu.resolve_shard_devices(dev0, "gpu:0,gpu:1,gpu:2") == [dev0, dev1, dev2]
        assert multigpu.resolve_shard_devices(dev0, "0, 2") == [dev0, dev2]
        assert multigpu.resolve_shard_devices(dev0, "gpu:2, gpu:0, gpu:1, gpu:2") == [dev0, dev2, dev1]
        # Explicit list starting with another GPU without primary preserves explicit start
        assert multigpu.resolve_shard_devices(dev0, "gpu:1, gpu:2") == [dev1, dev2]
        # Exclude CFG-split clone devices and CPU
        assert multigpu.resolve_shard_devices(dev0, "Auto (All GPUs)", exclude_devices=[dev1]) == [dev0, dev2]
        assert multigpu.resolve_shard_devices(dev0, "cpu, gpu:1, gpu:2", exclude_devices=[dev2]) == [dev0, dev1]
        assert all(d.type != "cpu" for d in multigpu.resolve_shard_devices(torch.device("cpu"), "Auto (All GPUs)"))


def test_resolve_effective_shard_mode_crossover_matrix():
    from modules_forge import multigpu

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    dev2 = torch.device("cuda", 2)

    with (
        mock.patch.object(multigpu, "visible_gpu_devices", return_value=[dev0, dev1, dev2]),
        mock.patch.object(multigpu, "vram_pool_reserve_bytes", return_value=512 * 1024 * 1024),
    ):
        unet = _DummyPatcher("cuda:0", family_cls="Flux")
        p_off = types.SimpleNamespace(multigpu_shard_mode="Off", multigpu_shard_devices="Auto (All GPUs)", cfg_scale=1.0, batch_size=1)
        assert multigpu.resolve_effective_shard_mode(p_off, unet) == ("off", [])

        # Primary CPU -> off
        cpu_unet = _DummyPatcher("cpu")
        p_auto = types.SimpleNamespace(multigpu_shard_mode="Auto (Overflow + Speed)", multigpu_shard_devices="Auto (All GPUs)", cfg_scale=1.0, batch_size=1)
        assert multigpu.resolve_effective_shard_mode(p_auto, cpu_unet) == ("off", [])

        # CFG-split clone exclusion leaving < 2 devices -> off
        clone1 = _DummyPatcher("cuda:1")
        clone2 = _DummyPatcher("cuda:2")
        unet_cfg = _DummyPatcher("cuda:0", family_cls="Flux")
        unet_cfg.set_additional_models("multigpu", [clone1, clone2])
        assert multigpu.resolve_effective_shard_mode(p_auto, unet_cfg, is_windows=False, nccl_available=True, p2p_all=True) == ("off", [])

        # CFG-split clone on gpu:1 leaves [gpu:0, gpu:2] -> active on remaining 2 GPUs
        unet_cfg_1 = _DummyPatcher("cuda:0", family_cls="Flux")
        unet_cfg_1.set_additional_models("multigpu", [clone1])
        mode_rem, devs_rem = multigpu.resolve_effective_shard_mode(
            p_auto, unet_cfg_1, is_windows=False, nccl_available=True, p2p_all=True, supports_pp=True, supports_tp=True,
        )
        assert mode_rem == "tier3" and devs_rem == [dev0, dev2]

        # Linux Gen5 P2P, CFG=1, B=1, untiled, TP supported -> tier3
        assert multigpu.resolve_effective_shard_mode(
            p_auto, unet, is_windows=False, nccl_available=True, p2p_all=True, supports_pp=True, supports_tp=True,
        ) == ("tier3", [dev0, dev1, dev2])

        # Linux Gen5 P2P, CFG > 1 -> tier2
        p_cfg7 = types.SimpleNamespace(multigpu_shard_mode="Auto (Overflow + Speed)", multigpu_shard_devices="Auto (All GPUs)", cfg_scale=7.0, batch_size=1)
        assert multigpu.resolve_effective_shard_mode(
            p_cfg7, unet, is_windows=False, nccl_available=True, p2p_all=True, supports_pp=True, supports_tp=True,
        ) == ("tier2", [dev0, dev1, dev2])

        # Linux Gen5 P2P, CFG=1, B=2 -> tier2
        p_b2 = types.SimpleNamespace(multigpu_shard_mode="Auto (Overflow + Speed)", multigpu_shard_devices="Auto (All GPUs)", cfg_scale=1.0, batch_size=2)
        assert multigpu.resolve_effective_shard_mode(
            p_b2, unet, is_windows=False, nccl_available=True, p2p_all=True, supports_pp=True, supports_tp=True,
        ) == ("tier2", [dev0, dev1, dev2])

        # Linux Gen5 P2P, CFG=1, B=1, tiled -> tier2
        p_tiled = types.SimpleNamespace(multigpu_shard_mode="Auto (Overflow + Speed)", multigpu_shard_devices="Auto (All GPUs)", cfg_scale=1.0, batch_size=1, is_tiled=True)
        assert multigpu.resolve_effective_shard_mode(
            p_tiled, unet, is_windows=False, nccl_available=True, p2p_all=True, supports_pp=True, supports_tp=True,
        ) == ("tier2", [dev0, dev1, dev2])

        # Windows -> tier2 (never tier3 in Auto)
        assert multigpu.resolve_effective_shard_mode(
            p_auto, unet, is_windows=True, nccl_available=False, p2p_all=True, supports_pp=True, supports_tp=True,
        ) == ("tier2", [dev0, dev1, dev2])

        # Unsupported model -> tier1 universal fallback
        assert multigpu.resolve_effective_shard_mode(
            p_auto, unet, is_windows=False, nccl_available=True, p2p_all=True, supports_pp=False, supports_tp=False,
        ) == ("tier1", [dev0, dev1, dev2])

        # auto_overflow fits in primary VRAM -> off
        p_ovf = types.SimpleNamespace(multigpu_shard_mode="Auto (Overflow Only)", multigpu_shard_devices="Auto (All GPUs)", cfg_scale=1.0, batch_size=1)
        assert multigpu.resolve_effective_shard_mode(
            p_ovf, unet,
            model_bytes=10 * 1024 ** 3,
            free_primary_bytes=12 * 1024 ** 3,
            is_windows=False, nccl_available=True, p2p_all=True, supports_pp=True, supports_tp=True,
        ) == ("off", [])

        # auto_overflow exceeds primary VRAM -> triggers crossover
        assert multigpu.resolve_effective_shard_mode(
            p_ovf, unet,
            model_bytes=24 * 1024 ** 3,
            free_primary_bytes=16 * 1024 ** 3,
            is_windows=False, nccl_available=True, p2p_all=True, supports_pp=True, supports_tp=True,
        ) == ("tier3", [dev0, dev1, dev2])

        # Explicit tier3 downgrade: unsupported TP -> tier2 if PP supported, else tier1
        p_t3 = types.SimpleNamespace(multigpu_shard_mode="Tensor Parallel (Tier 3)", multigpu_shard_devices="Auto (All GPUs)", cfg_scale=7.0, batch_size=2)
        assert multigpu.resolve_effective_shard_mode(p_t3, unet, supports_pp=True, supports_tp=False) == ("tier2", [dev0, dev1, dev2])
        assert multigpu.resolve_effective_shard_mode(p_t3, unet, supports_pp=False, supports_tp=False) == ("tier1", [dev0, dev1, dev2])

        # Explicit tier2 downgrade: unsupported PP -> tier1
        p_t2 = types.SimpleNamespace(multigpu_shard_mode="Pipeline Parallel (Tier 2)", multigpu_shard_devices="Auto (All GPUs)")
        assert multigpu.resolve_effective_shard_mode(p_t2, unet, supports_pp=False, supports_tp=False) == ("tier1", [dev0, dev1, dev2])


def test_classic_patcher_helpers_and_apply_entrypoints():
    import comfy.multigpu as cmg
    from modules_forge import multigpu

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    dev2 = torch.device("cuda", 2)

    fake_opts = types.SimpleNamespace(
        multigpu_shard_mode="Off",
        multigpu_te_shard_mode="Off",
        multigpu_shard_devices="Auto (All GPUs)",
        multigpu_cfg_split="Off",
        sd_unet_device="Default",
        sd_text_encoder_device="Default",
        sd_vae_device="Default",
    )
    fake_shared = types.SimpleNamespace(opts=fake_opts)

    import contextlib
    mods_pkg = sys.modules.get("modules")
    pkg_patch = mock.patch.object(mods_pkg, "shared", fake_shared) if (mods_pkg is not None and hasattr(mods_pkg, "shared")) else contextlib.nullcontext()
    with (
        mock.patch.object(multigpu, "visible_gpu_devices", return_value=[dev0, dev1, dev2]),
        mock.patch.object(multigpu, "_ACTIVE_PRIMARY_DEVICE", dev0),
        mock.patch.dict(sys.modules, {"modules.shared": fake_shared}),
        pkg_patch,
    ):
        assert multigpu.wants_classic_patcher("diffusion") is False
        assert multigpu.wants_classic_patcher("text_encoder") is False

        # Under default Auto CPU offload: Tier 2 PP & TE PP/Auto preserve Dynamic VRAM for hybrid_vbar
        fake_opts.multigpu_shard_mode = "Pipeline Parallel (Tier 2)"
        assert multigpu.wants_classic_patcher("diffusion") is False
        fake_opts.multigpu_shard_mode = "Tensor Parallel (Tier 3)"
        assert multigpu.wants_classic_patcher("diffusion") is True
        fake_opts.multigpu_shard_mode = "Virtual VRAM Pool (Tier 1)"
        assert multigpu.wants_classic_patcher("diffusion") is False
        fake_opts.multigpu_te_shard_mode = "Auto"
        assert multigpu.wants_classic_patcher("text_encoder") is False
        fake_opts.multigpu_te_shard_mode = "Tensor Parallel"
        assert multigpu.wants_classic_patcher("text_encoder") is True

        # Under Off (GPUs Only): Tier 2 PP and TE Auto/PP force classic non-dynamic patchers
        fake_opts.multigpu_cpu_offload_mode = "Off (GPUs Only)"
        fake_opts.multigpu_shard_mode = "Pipeline Parallel (Tier 2)"
        assert multigpu.wants_classic_patcher("diffusion") is True
        fake_opts.multigpu_te_shard_mode = "Auto"
        assert multigpu.wants_classic_patcher("text_encoder") is True

        # Under Force Hybrid: even Tier 3 TP / TE TP preserve Dynamic VRAM for hybrid fallback
        fake_opts.multigpu_cpu_offload_mode = "Force Hybrid (GPUs + CPU Budget)"
        fake_opts.multigpu_shard_mode = "Tensor Parallel (Tier 3)"
        assert multigpu.wants_classic_patcher("diffusion") is False
        fake_opts.multigpu_te_shard_mode = "Tensor Parallel"
        assert multigpu.wants_classic_patcher("text_encoder") is False

        fake_opts.multigpu_cpu_offload_mode = "Auto (Overflow to CPU)"
        fake_opts.multigpu_shard_mode = "Virtual VRAM Pool (Tier 1)"
        fake_opts.multigpu_te_shard_mode = "Auto"

        # infotext_devices & load_settings include non-default sharding modes
        info = multigpu.infotext_devices(None)
        assert info == {"MultiGPU shard mode": "tier1", "MultiGPU TE shard mode": "auto"}
        ls = multigpu.load_settings()
        assert ls["multigpu_shard_mode"] == "tier1"
        assert ls["multigpu_te_shard_mode"] == "auto"

        # ensure_classic_patcher_for_sharding uses get_non_dynamic_delegate when present
        delegate_sentinel = _DummyPatcher("cuda:0", dynamic=False)
        dyn_with_del = _DummyPatcher("cuda:0", dynamic=True)
        dyn_with_del.get_non_dynamic_delegate = lambda: delegate_sentinel
        assert multigpu.ensure_classic_patcher_for_sharding(dyn_with_del) is delegate_sentinel

        # Fallback clone(disable_dynamic=True) when get_non_dynamic_delegate is absent
        dyn_plain = _DummyPatcher("cuda:0", dynamic=True)
        converted = multigpu.ensure_classic_patcher_for_sharding(dyn_plain)
        assert converted.is_dynamic() is False

        # apply_multigpu: Phase 0 gracefully returns unet when backend module does not exist yet
        unet = _DummyPatcher("cuda:0", family_cls="Flux")
        p = types.SimpleNamespace(
            multigpu_cfg_split="Off",
            multigpu_shard_mode="Virtual VRAM Pool (Tier 1)",
            multigpu_shard_devices="Auto (All GPUs)",
            extra_generation_params={},
        )
        assert multigpu.apply_multigpu(p, unet) is unet
        assert "MultiGPU sharding" not in p.extra_generation_params

        # apply_multigpu dispatches seamlessly when backend module is available
        sharded_sentinel = _DummyPatcher("cuda:0")
        called_with = []
        fake_vram_pool = types.SimpleNamespace(
            apply_vram_pool=lambda req, u, devs: (called_with.append((req, u, devs)) or sharded_sentinel)
        )
        with mock.patch.dict(sys.modules, {"modules_forge.vram_pool": fake_vram_pool}):
            out = multigpu.apply_multigpu(p, unet)
        assert out is sharded_sentinel
        assert called_with == [(p, unet, [dev0, dev1, dev2])]
        assert p.extra_generation_params["MultiGPU sharding"] == "Virtual VRAM Pool (Tier 1) (3 GPUs)"

        # apply_multigpu applies CFG split first and excludes CFG-split clone devices from sharding
        clone1 = _DummyPatcher("cuda:1")
        p_both = types.SimpleNamespace(
            multigpu_cfg_split="2 GPUs",
            multigpu_shard_mode="Virtual VRAM Pool (Tier 1)",
            multigpu_shard_devices="Auto (All GPUs)",
            extra_generation_params={},
        )

        def fake_deepclones(u, max_gpus, reuse_loaded=False):
            c = u.clone()
            c.set_additional_models("multigpu", [clone1])
            return c

        called_both = []
        fake_vram_pool2 = types.SimpleNamespace(
            apply_vram_pool=lambda req, u, devs: (called_both.append(list(devs)) or sharded_sentinel)
        )
        with (
            mock.patch.object(cmg, "create_multigpu_deepclones", side_effect=fake_deepclones),
            mock.patch("modules_forge.dynamic_vram.track_extra"),
            mock.patch.dict(sys.modules, {"modules_forge.vram_pool": fake_vram_pool2}),
        ):
            out2 = multigpu.apply_multigpu(p_both, unet)
        assert out2 is sharded_sentinel
        assert called_both == [[dev0, dev2]]
        assert p_both.extra_generation_params["MultiGPU CFG split"] == 2
        assert p_both.extra_generation_params["MultiGPU sharding"] == "Virtual VRAM Pool (Tier 1) (2 GPUs)"

        # apply_te_sharding returns clip gracefully when backend absent and dispatches when present
        clip = types.SimpleNamespace(patcher=_DummyPatcher("cuda:0"), cond_stage_model=torch.nn.Linear(2, 2))
        assert multigpu.apply_te_sharding(clip) is clip
        sharded_clip = types.SimpleNamespace(sharded=True)
        fake_pp_te = types.SimpleNamespace(apply_te_pipeline_parallel=lambda c, devs, family=None: sharded_clip)
        fake_opts.multigpu_te_shard_mode = "Pipeline Parallel"
        with mock.patch.dict(sys.modules, {"modules_forge.pp_text_encoders": fake_pp_te}):
            assert multigpu.apply_te_sharding(clip, family="Llama2_") is sharded_clip


# ---------------------------------------------------------------------------
# 5. shared_options registration & create_quick_bar non-device dropdown safety
# ---------------------------------------------------------------------------


def test_shared_options_registration_and_quick_bar_non_device_dropdown_safety():
    code = f"""
import sys, tempfile, types, torch
from unittest import mock
sys.path.insert(0, {ROOT!r})
with tempfile.TemporaryDirectory() as data:
    sys.argv = ["webui", "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
    from modules_forge import bootstrap
    bootstrap.initialize()
    import comfy.model_management
    dev0, dev1 = torch.device("cuda", 0), torch.device("cuda", 1)
    comfy.model_management.get_all_torch_devices = lambda exclude_current=False: [dev0, dev1]
    from modules import shared_init
    shared_init.initialize()
    import gradio as gr
    from modules import shared
    from modules_forge import multigpu

    assert multigpu.DEVICE_OPTION_KEYS == (
        "sd_primary_gpu",
        "sd_unet_device",
        "sd_text_encoder_device",
        "sd_vae_device",
    )
    assert multigpu.OPTION_KEYS == (
        "sd_primary_gpu",
        "sd_unet_device",
        "sd_text_encoder_device",
        "sd_vae_device",
        "multigpu_cfg_split",
        "multigpu_shard_mode",
        "multigpu_te_shard_mode",
    )
    assert "multigpu_shard_mode" in multigpu.MULTIGPU_ONLY_KEYS
    assert "multigpu_te_shard_mode" in multigpu.MULTIGPU_ONLY_KEYS

    new_keys = (
        "multigpu_shard_mode",
        "multigpu_shard_devices",
        "multigpu_te_shard_mode",
        "multigpu_pp_microbatch",
        "multigpu_tp_balance",
        "multigpu_vram_pool_reserve_mb",
        "multigpu_cpu_offload_mode",
        "multigpu_max_vram_per_gpu_gb",
    )
    for k in new_keys:
        assert k in shared.opts.data_labels, f"missing option {{k}}"
        assert shared.opts.data_labels[k].section == ("multigpu", "Offloading / MultiGPU / Devices"), k

    assert shared.opts.multigpu_shard_mode == "Off"
    assert shared.opts.multigpu_shard_devices == "Auto (All GPUs)"
    assert shared.opts.multigpu_te_shard_mode == "Off"
    assert shared.opts.multigpu_pp_microbatch == "Auto (1F1B CFG/Batch/Tiles)"
    assert shared.opts.multigpu_tp_balance == "Auto (Proportional / Asymmetric)"
    assert shared.opts.multigpu_vram_pool_reserve_mb == 512
    assert shared.opts.multigpu_cpu_offload_mode == "Auto (Overflow to CPU)"
    assert shared.opts.multigpu_max_vram_per_gpu_gb == ""

    # Verify choices & component metadata
    assert shared.opts.data_labels["multigpu_shard_mode"].component_args()["choices"] == multigpu.SHARD_MODE_CHOICES
    assert shared.opts.data_labels["multigpu_te_shard_mode"].component_args()["choices"] == multigpu.TE_SHARD_MODE_CHOICES
    assert shared.opts.data_labels["multigpu_pp_microbatch"].component_args()["choices"] == multigpu.PP_MICROBATCH_CHOICES
    assert shared.opts.data_labels["multigpu_tp_balance"].component_args()["choices"] == multigpu.TP_BALANCE_CHOICES
    assert shared.opts.data_labels["multigpu_vram_pool_reserve_mb"].component_args == {{"minimum": 128, "maximum": 8192, "step": 64}}
    assert shared.opts.data_labels["multigpu_cpu_offload_mode"].component_args()["choices"] == multigpu.CPU_OFFLOAD_MODE_CHOICES

    # Verify create_quick_bar NEVER calls normalize_device_option on non-device dropdowns
    # and does NOT corrupt multigpu_shard_mode / multigpu_te_shard_mode values
    shared.opts.data["sd_unet_device"] = "gpu:1"
    shared.opts.data["multigpu_shard_mode"] = "Auto"
    shared.opts.data["multigpu_te_shard_mode"] = "Auto"
    shared.opts.data["multigpu_cfg_split"] = "2 GPUs"

    seen_norm_inputs = []
    orig_norm = multigpu.normalize_device_option

    def spy_norm(val):
        seen_norm_inputs.append(val)
        return orig_norm(val)

    with (
        mock.patch.object(multigpu, "normalize_device_option", side_effect=spy_norm),
        gr.Blocks() as demo,
    ):
        dummy_text = gr.Textbox(visible=False)
        settings = types.SimpleNamespace(
            quicksettings_names={{}},
            text_settings=dummy_text,
            component_dict={{}},
            run_settings_single=lambda v, key=None: (v, "{{}}"),
        )
        multigpu.create_quick_bar(settings)

    created_dropdowns = {{
        getattr(blk, "elem_id", None): getattr(blk, "value", None)
        for blk in demo.blocks.values()
        if getattr(blk, "elem_id", None)
    }}

    # sd_unet_device matched gpu:1 label via normalize_device_option; non-device dropdowns untouched!
    assert "Auto" not in seen_norm_inputs, f"normalize_device_option called on non-device value: {{seen_norm_inputs}}"
    assert "2 GPUs" not in seen_norm_inputs, seen_norm_inputs
    assert created_dropdowns["multigpu_bar_multigpu_shard_mode"] == "Auto"
    assert created_dropdowns["multigpu_bar_multigpu_te_shard_mode"] == "Auto"
    assert created_dropdowns["multigpu_bar_multigpu_cfg_split"] == "2 GPUs"
    assert created_dropdowns["multigpu_bar_sd_unet_device"].startswith("gpu:1")
    print("OK")
"""
    res = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0 and res.stdout.strip().splitlines()[-1:] == ["OK"], res.stdout + "\n" + res.stderr


def test_shared_options_hidden_on_single_gpu():
    code = f"""
import sys, tempfile, torch
sys.path.insert(0, {ROOT!r})
with tempfile.TemporaryDirectory() as data:
    sys.argv = ["webui", "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
    from modules_forge import bootstrap
    bootstrap.initialize()
    import comfy.model_management
    comfy.model_management.get_all_torch_devices = lambda exclude_current=False: [torch.device("cuda", 0)]
    from modules import shared_init
    shared_init.initialize()
    from modules import shared

    for k in (
        "multigpu_shard_mode",
        "multigpu_shard_devices",
        "multigpu_te_shard_mode",
        "multigpu_pp_microbatch",
        "multigpu_tp_balance",
        "multigpu_vram_pool_reserve_mb",
        "multigpu_cpu_offload_mode",
        "multigpu_max_vram_per_gpu_gb",
    ):
        assert shared.opts.data_labels[k].section[0] is None, k
    print("OK")
"""
    res = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0 and res.stdout.strip().splitlines()[-1:] == ["OK"], res.stdout + "\n" + res.stderr


def test_bootstrap_install_order_before_forge_memory_and_target_device_forwarding():
    """Verify bootstrap installs comfy_multigpu_patcher BEFORE forge_memory so match_inference_mode wraps model_unload."""
    code = f"""
import sys, tempfile, types, torch
from unittest import mock
sys.path.insert(0, {ROOT!r})
with tempfile.TemporaryDirectory() as data:
    sys.argv = ["webui", "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
    from modules_forge import bootstrap, comfy_multigpu_patcher
    bootstrap.initialize()
    import comfy.model_management as mm
    from comfy.ldm.ace.music_flash import AceMusicFlashDiT
    from comfy.model_patcher import ModelPatcher

    # 1. forge_memory's inference guard must be the OUTER wrapper on LoadedModel.model_unload and mm.load_models_gpu,
    #    with comfy_multigpu_patcher's wrappers underneath as _orig_*.
    assert getattr(mm.LoadedModel.model_unload, "_reforge_inference_guard", False) is True
    assert hasattr(mm.LoadedModel, "_orig_model_unload")
    assert mm.LoadedModel._orig_model_unload.__wrapped__ is comfy_multigpu_patcher._ORIG_LM_MODEL_UNLOAD
    assert getattr(mm.load_models_gpu, "_reforge_inference_guard", False) is True
    assert hasattr(mm, "_orig_load_models_gpu")
    assert mm._orig_load_models_gpu.__wrapped__ is comfy_multigpu_patcher._ORIG_MM_LOAD_MODELS_GPU

    # 2. AceMusicFlashDiT wrapper hook must be installed by bootstrap.
    assert hasattr(AceMusicFlashDiT, "_forward")

    # 3. LoadedModel.model_unload(..., target_device=dev1) must forward target_device AND run inside match_inference_mode.
    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    mod = torch.nn.Linear(4, 4, bias=False)  # ordinary (non-inference) parameter
    patcher = ModelPatcher(mod, dev0, torch.device("cpu"))
    mod.model_loaded_weight_memory = 128
    mod.model_loaded_weight_memory_per_device = {{dev0: 64, dev1: 64}}
    lm = mm.LoadedModel(patcher)

    seen = []
    def spy_partial_unload_device(dev, mem):
        seen.append((dev, mem, torch.is_inference_mode_enabled()))
        return mem

    with mock.patch.object(patcher, "partially_unload_device", side_effect=spy_partial_unload_device):
        with torch.inference_mode(True):
            res = lm.model_unload(memory_to_free=64, target_device=dev1)

    assert res is False
    assert seen == [(dev1, 64, False)], seen
    print("OK")
"""
    res = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0 and res.stdout.strip().splitlines()[-1:] == ["OK"], res.stdout + "\n" + res.stderr


def test_throw_exception_if_processing_interrupted_tp_lockstep_guard():
    """Verify throw_exception_if_processing_interrupted suppresses interrupts inside tp_lockstep_context and raises outside."""
    import comfy.model_management as mm
    import modules_forge.tp_comm as tp_comm

    fake_group = types.SimpleNamespace(group_id=999)
    saved = mm.interrupt_processing
    try:
        # 1. Not interrupted -> fast return without touching tp_comm.is_in_tp_lockstep
        mm.interrupt_processing = False
        with mock.patch.object(tp_comm, "is_in_tp_lockstep", side_effect=AssertionError("must not poll when not interrupted")):
            mm.throw_exception_if_processing_interrupted()

        # 2. Interrupted inside tp_lockstep_context -> suppressed without clearing interrupt flag
        mm.interrupt_processing = True
        with tp_comm.tp_lockstep_context(fake_group, rank=0):
            assert tp_comm.is_in_tp_lockstep() is True
            mm.throw_exception_if_processing_interrupted()
            assert mm.interrupt_processing is True

        # 3. Interrupted outside tp_lockstep_context -> raises InterruptProcessingException and clears flag
        assert tp_comm.is_in_tp_lockstep() is False
        raised = False
        try:
            mm.throw_exception_if_processing_interrupted()
        except mm.InterruptProcessingException:
            raised = True
        assert raised is True
        assert mm.interrupt_processing is False
    finally:
        mm.interrupt_processing = saved


def test_load_models_gpu_does_not_self_evict_loaded_multidevice_model():
    """Verify load_models_gpu([p]) and load_models_gpu([p.clone()]) do NOT self-evict p on secondary devices."""
    import comfy.model_management as mm
    from comfy.model_patcher import ModelPatcher

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    w0 = 256 * 1024 * 1024
    w1 = 256 * 1024 * 1024

    mod = torch.nn.Linear(4, 4, bias=False)
    patcher = ModelPatcher(mod, dev0, torch.device("cpu"))
    patcher.shard_plan = types.SimpleNamespace(
        stage_devices=[dev0, dev1],
        device_bytes={dev0: w0, dev1: w1},
    )
    mod.model_loaded_weight_memory = w0 + w1
    mod.model_loaded_weight_memory_per_device = {dev0: w0, dev1: w1}

    other_mod = torch.nn.Linear(4, 4, bias=False)
    other_patcher = ModelPatcher(other_mod, dev1, torch.device("cpu"))
    other_mod.model_loaded_weight_memory = 128 * 1024 * 1024

    lm = mm.LoadedModel(patcher)
    lm.real_model = mock.Mock(return_value=mod)
    lm.model_finalizer = mock.Mock()

    other_lm = mm.LoadedModel(other_patcher)
    other_lm.real_model = mock.Mock(return_value=other_mod)
    other_lm.model_finalizer = mock.Mock()

    saved_loaded = list(mm.current_loaded_models)
    try:
        # 1. Reloading [patcher] under tight free memory on dev1 must NOT self-evict patcher,
        #    while still evicting unrelated other_lm on dev1.
        mm.current_loaded_models[:] = [other_lm, lm]
        unload_spy = mock.Mock(side_effect=lm.model_unload)
        other_unload_spy = mock.Mock(return_value=True)
        with (
            mock.patch.object(lm, "model_unload", unload_spy),
            mock.patch.object(other_lm, "model_unload", other_unload_spy),
            mock.patch.object(mm, "cleanup_models_gc"),
            mock.patch.object(mm, "get_free_memory", side_effect=lambda d, torch_free_too=False: (0, 0) if torch_free_too else 0),
            mock.patch.object(mm, "soft_empty_cache"),
            mock.patch.object(mm, "ensure_pin_budget"),
            mock.patch.object(mm, "ensure_pin_registerable"),
            mock.patch.object(patcher, "model_patches_to"),
            mock.patch.object(patcher, "partially_load", return_value=0),
        ):
            mm.load_models_gpu([patcher])

        assert unload_spy.call_count == 0, f"load_models_gpu([p]) self-evicted p {unload_spy.call_count} time(s)"
        assert other_unload_spy.call_count >= 1
        assert lm in mm.current_loaded_models

        # 2. Loading [patcher.clone()] under tight free memory on dev1 must also NOT self-evict lm on dev1.
        clone_patcher = patcher.clone()
        mm.current_loaded_models[:] = [lm]
        lm.real_model = mock.Mock(return_value=mod)
        lm.model_finalizer = mock.Mock()
        unload_spy2 = mock.Mock(side_effect=lm.model_unload)
        with (
            mock.patch.object(lm, "model_unload", unload_spy2),
            mock.patch.object(mm, "cleanup_models_gc"),
            mock.patch.object(mm, "get_free_memory", side_effect=lambda d, torch_free_too=False: (0, 0) if torch_free_too else 0),
            mock.patch.object(mm, "soft_empty_cache"),
            mock.patch.object(mm, "ensure_pin_budget"),
            mock.patch.object(mm, "ensure_pin_registerable"),
            mock.patch.object(patcher, "detach", return_value=mod),
            mock.patch.object(clone_patcher, "model_patches_to"),
            mock.patch.object(clone_patcher, "partially_load", return_value=0),
        ):
            mm.load_models_gpu([clone_patcher])

        assert unload_spy2.call_count == 0, f"load_models_gpu([p.clone()]) self-evicted p {unload_spy2.call_count} time(s)"
    finally:
        mm.current_loaded_models[:] = saved_loaded


def test_forge_memory_unload_tears_down_unloaded_te_tp_wrapper_and_releases_shards():
    """Verify unload_models_of and unload_patcher tear down TE TP wrappers even when not in current_loaded_models."""
    import weakref
    import comfy.model_management as mm
    from comfy.model_patcher import ModelPatcher
    from comfy.patcher_extension import CallbacksMP
    from modules_forge import forge_memory, tp_comm, tp_sharding

    class _FakeBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4, bias=False)

    class _FakeTEParent(torch.nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.model = backbone

        def init_kv_cache(self, batch, max_cache_len, device, execution_dtype):
            return ("orig_kv", batch, max_cache_len)

    def _build_te_tp_clip():
        orig_backbone = _FakeBackbone()
        parent = _FakeTEParent(orig_backbone)
        shard0 = _FakeBackbone()
        shard1 = _FakeBackbone()
        devs = [torch.device("cpu"), torch.device("cpu")]
        tp_group = tp_comm.create_tp_group(devs, force_backend="cpu_thread")
        part = types.SimpleNamespace(head_splits=[2, 2], kv_splits=[2, 2], ffn_splits=[4, 4])
        plan = tp_sharding.TPPlan(
            devices=devs,
            world_size=2,
            family="qwen35",
            partition=part,
            device_bytes={devs[0]: 128},
            balance_mode="auto",
            backend="cpu_thread",
        )
        wrapper = tp_sharding.TPTextEncoderWrapper(
            orig_backbone,
            [shard0, shard1],
            tp_group,
            plan,
            target_owner=parent,
            target_attr="model",
            wrapper_parent=parent,
        )
        orig_init_kv = parent.init_kv_cache
        object.__setattr__(wrapper, "_had_inst_parent_init_kv_cache", False)
        object.__setattr__(wrapper, "_orig_parent_init_kv_cache", orig_init_kv)

        def _bound_init_kv(self_p, *a, **kw):
            return ("tp_kv", wrapper.world_size)

        bound = types.MethodType(_bound_init_kv, parent)
        object.__setattr__(wrapper, "_tp_parent_init_kv_bound", bound)
        parent.init_kv_cache = bound
        parent.model = wrapper

        patcher = ModelPatcher(parent, torch.device("cpu"), torch.device("cpu"))
        patcher.add_object_patch("model", wrapper)
        patcher.object_patches_backup["model"] = orig_backbone
        patcher.tp_wrapper = wrapper
        patcher.tp_plan = plan
        patcher.model_options["tp_wrapper"] = wrapper
        patcher.model_options["tp_plan"] = plan
        tp_sharding._attach_tp_lifecycle_callbacks(patcher, wrapper)

        clip = types.SimpleNamespace(patcher=patcher, cond_stage_model=parent)
        refs = (weakref.ref(shard0), weakref.ref(shard1))
        del shard0, shard1
        return clip, parent, orig_backbone, wrapper, refs

    saved_loaded = list(mm.current_loaded_models)
    try:
        # 1. Verify offload_shards keeps shards intact (lowvram offload/reload path)
        clip_off, _parent_off, _orig_off, wrapper_off, _refs_off = _build_te_tp_clip()
        wrapper_off.offload_shards(torch.device("cpu"))
        assert len(wrapper_off.shards) == 2
        tp_sharding.unshard_tp_model(clip_off)
        assert wrapper_off.shards == []

        # 2. Live smoke scenario: TE TP loaded into sd_model.forge_objects.clip,
        #    NOT yet in mm.current_loaded_models -> unload_models_of(sd_model) must tear it down completely.
        mm.current_loaded_models.clear()
        clip1, parent1, orig1, wrapper1, (s0_ref, s1_ref) = _build_te_tp_clip()
        # Hold strong refs to _TPRankModule instances (simulating a Dynamo compiled frame cache).
        saved_rms = list(wrapper1.rank_modules)
        assert all(rm._modules.get("shard") is not None for rm in saved_rms)
        sd_model = types.SimpleNamespace(
            forge_objects=types.SimpleNamespace(clip=clip1),
            forge_objects_original=None,
            forge_objects_after_applying_lora=None,
        )
        soft_cache_spy = mock.Mock()
        with mock.patch.object(mm, "soft_empty_cache", soft_cache_spy):
            forge_memory.unload_models_of(sd_model)

        assert wrapper1.shards == []
        assert wrapper1.rank_modules == []
        assert all(rm._modules.get("shard") is None for rm in saved_rms)
        assert wrapper1.compiled_runners == []
        assert wrapper1._loaded_bytes_by_device == {}
        assert wrapper1._target_owner is None
        assert wrapper1._wrapper_parent is None
        assert wrapper1._orig_parent_init_kv_cache is None
        assert wrapper1._tp_parent_init_kv_bound is None
        assert wrapper1.tp_group.is_shutdown is True
        assert parent1.model is orig1
        assert "init_kv_cache" not in parent1.__dict__
        assert parent1.init_kv_cache(1, 8, torch.device("cpu"), torch.float32) == ("orig_kv", 1, 8)
        assert clip1.patcher.tp_wrapper is None
        assert clip1.patcher.tp_plan is None
        assert "tp_wrapper" not in clip1.patcher.model_options
        assert "tp_plan" not in clip1.patcher.model_options
        assert "model" not in clip1.patcher.object_patches
        assert clip1.patcher.get_callbacks(CallbacksMP.ON_CLEANUP, tp_sharding.TP_CALLBACK_KEY) == []
        assert s0_ref() is None and s1_ref() is None
        assert soft_cache_spy.call_count >= 1

        # 3. Direct unload_patcher(clip) when clip.patcher is NOT in current_loaded_models
        mm.current_loaded_models.clear()
        clip2, parent2, orig2, wrapper2, (s0_ref2, s1_ref2) = _build_te_tp_clip()
        soft_cache_spy2 = mock.Mock()
        with mock.patch.object(mm, "soft_empty_cache", soft_cache_spy2):
            forge_memory.unload_patcher(clip2)

        assert wrapper2.shards == []
        assert wrapper2.rank_modules == []
        assert wrapper2.tp_group.is_shutdown is True
        assert parent2.model is orig2
        assert "init_kv_cache" not in parent2.__dict__
        assert clip2.patcher.tp_wrapper is None
        assert s0_ref2() is None and s1_ref2() is None
        assert soft_cache_spy2.call_count >= 1
    finally:
        mm.current_loaded_models[:] = saved_loaded


ALL_TESTS = [
    test_current_stream_passes_device_to_cuda_and_xpu,
    test_model_patcher_phase0_attrs_clone_and_loaded_devices,
    test_loaded_model_multidevice_accounting_and_partial_peer_eviction,
    test_restore_peer_backups_on_unpatch_and_dynamic_pins_guard,
    test_load_models_gpu_frees_memory_across_all_loaded_devices,
    test_model_prefetch_malloc_graphs_thread_and_device_isolation_and_scoped_sync,
    test_model_prefetch_queues_isolated_across_threads,
    test_multigpu_thread_pool_calls_ensure_triton_allocator,
    test_can_p2p_never_initializes_cuda_and_caches_when_initialized,
    test_gpu_summary_html_p2p_and_sharding_without_cuda_init,
    test_normalizers_and_vram_pool_reserve_bytes,
    test_resolve_shard_devices_parsing_dedup_and_exclusion,
    test_resolve_effective_shard_mode_crossover_matrix,
    test_classic_patcher_helpers_and_apply_entrypoints,
    test_shared_options_registration_and_quick_bar_non_device_dropdown_safety,
    test_shared_options_hidden_on_single_gpu,
    test_bootstrap_install_order_before_forge_memory_and_target_device_forwarding,
    test_throw_exception_if_processing_interrupted_tp_lockstep_guard,
    test_load_models_gpu_does_not_self_evict_loaded_multidevice_model,
    test_forge_memory_unload_tears_down_unloaded_te_tp_wrapper_and_releases_shards,
]


def main() -> int:
    failed = []
    for fn in ALL_TESTS:
        try:
            fn()
            print(f"ok   {fn.__name__}")
        except Exception as exc:
            print(f"FAIL {fn.__name__}: {exc}")
            failed.append((fn.__name__, exc))
    if failed:
        print("FAILED:", [name for name, _ in failed])
        return 1
    print(f"OK ({len(ALL_TESTS)} passed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
