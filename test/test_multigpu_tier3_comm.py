"""CPU-only unit tests for MultiGPU Tier 3 Tensor Parallelism Communication Backends,
Lockstep Context, and Zero-Graph-Break torch.compile Custom Op.

All tests run strictly without live GPU queries (CUDA_VISIBLE_DEVICES="").
Runnable both via pytest (Python 3.14) and directly via
`python -B test/test_multigpu_tier3_comm.py` (Python 3.12).

Covers:
1. nccl_available() & select_comm_backend() (Linux NCCL, Windows P2P / Host fallback,
   CPU thread backend, force_backend) without ever initializing CUDA.
2. TPGroup registry caching, monotonic group_id, supports_cudagraphs, and idempotent shutdown.
3. TPThreadCPUComm concurrent multi-thread all_reduce across K=2, 3, 4 for 25 sequential
   collectives in fp32/bf16/fp16 (exact sums, functional out-of-place, zero race/deadlock,
   clean error propagation).
4. Factored Ring Reduce-Scatter + All-Gather algorithm (K=2, 3, 4 including non-divisible
   tensor sizes and numel < K) and multi-threaded TPP2PComm (K=2 direct exchange + K>=2
   ring + persistent staging buffer reuse).
5. Tier W2 TPHostStagedComm concurrent multi-thread host-sum logic on CPU tensors
   (K=2, 3, 4, fp32/bf16/fp16, persistent host_bufs/host_sum reuse, clean error handling).
6. TPNCCLComm lifecycle with mocked torch.cuda.nccl (unique_id once on rank 0, concurrent
   init_rank across K threads, out-of-place functional all_reduce, symmetric destroy & re-init).
7. TPGroup.broadcast_payload nested containers, special reForge wrappers, and per-rank isolation.
8. tp_lockstep_context / is_in_tp_lockstep / get_active_tp_context nesting, exception safety,
   and multi-thread isolation.
9. torch.ops.reforge.tp_all_reduce under FakeTensorMode, torch._dynamo.explain (0 graph breaks),
   and torch.compile(backend="eager", fullgraph=True) + aot_eager across K=2 concurrent threads.
"""

from __future__ import annotations

import collections
import dataclasses
import os
import subprocess
import sys
import threading

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensorMode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _ensure_cpu_comfy_args() -> None:
    import comfy.cli_args

    comfy.cli_args.args.cpu = True


_ensure_cpu_comfy_args()

from modules_forge import multigpu  # noqa: E402
from modules_forge.tp_comm import (  # noqa: E402
    _TP_GROUPS,
    TPGroup,
    TPHostStagedComm,
    TPNCCLComm,
    TPP2PComm,
    TPThreadCPUComm,
    compute_ring_chunks,
    get_active_tp_context,
    get_or_create_tp_group,
    get_tp_group,
    is_in_tp_lockstep,
    nccl_available,
    ring_all_reduce_cpu,
    ring_all_reduce_steps,
    select_comm_backend,
    shutdown_all_tp_groups,
    tp_all_reduce,
    tp_lockstep_context,
)


def _run_on_threads(world_size: int, fn):
    """Run ``fn(rank)`` concurrently across ``world_size`` threads and return ordered results."""
    results = [None] * world_size
    errors: list[tuple[int, BaseException]] = []
    err_lock = threading.Lock()

    def _worker(rank: int) -> None:
        try:
            results[rank] = fn(rank)
        except BaseException as exc:
            with err_lock:
                errors.append((rank, exc))

    threads = [threading.Thread(target=_worker, args=(r,), daemon=True) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
        assert not t.is_alive(), "Worker thread timed out (potential collective deadlock!)"

    if errors:
        errors.sort(key=lambda pair: pair[0])
        raise errors[0][1]
    return results


# ---------------------------------------------------------------------------
# 1. Backend Detection & Zero CUDA Init
# ---------------------------------------------------------------------------


def test_nccl_available_and_select_comm_backend_no_cuda_init():
    assert not torch.cuda.is_initialized()

    # On Linux PyTorch with CUDA/NCCL compiled in, nccl_available() is True; on win32 it is False.
    expected_native = (
        sys.platform != "win32"
        and hasattr(torch._C, "_nccl_all_reduce")
        and hasattr(torch._C, "_nccl_init_rank")
        and hasattr(torch._C, "_nccl_unique_id")
    )
    assert nccl_available() is expected_native
    assert not torch.cuda.is_initialized()

    # CPU devices always select "cpu_thread"
    assert select_comm_backend([torch.device("cpu"), torch.device("cpu")]) == "cpu_thread"
    assert select_comm_backend([torch.device("cuda:0"), torch.device("cpu")]) == "cpu_thread"

    # Explicit force_backend overrides detection; invalid backend raises ValueError
    assert select_comm_backend([torch.device("cpu"), torch.device("cpu")], force_backend="cuda_p2p") == "cuda_p2p"
    assert select_comm_backend([torch.device("cpu"), torch.device("cpu")], force_backend="cuda_host") == "cuda_host"
    assert select_comm_backend([torch.device("cpu"), torch.device("cpu")], force_backend="nccl") == "nccl"
    try:
        select_comm_backend([torch.device("cpu")], force_backend="invalid_backend")
        raise AssertionError("Expected ValueError for invalid force_backend")
    except ValueError:
        pass

    cuda_pair = [torch.device("cuda:0"), torch.device("cuda:1")]
    cuda_triple = [torch.device("cuda:0"), torch.device("cuda:1"), torch.device("cuda:2")]

    # Simulate Linux NCCL available
    orig_platform = sys.platform
    try:
        if expected_native:
            assert select_comm_backend(cuda_pair) == "nccl"

        # Simulate Windows (no NCCL) with full P2P vs partial/no P2P via multigpu._P2P_CACHE
        sys.platform = "win32"
        assert nccl_available() is False

        multigpu.clear_p2p_cache()
        assert select_comm_backend(cuda_pair) == "cuda_host"

        # Populate full P2P matrix for 2 GPUs
        multigpu._P2P_CACHE[(0, 1)] = True
        multigpu._P2P_CACHE[(1, 0)] = True
        assert select_comm_backend(cuda_pair) == "cuda_p2p"

        # Partial P2P across 3 GPUs -> must fall back to cuda_host
        multigpu._P2P_CACHE[(0, 2)] = True
        multigpu._P2P_CACHE[(2, 0)] = True
        multigpu._P2P_CACHE[(1, 2)] = False
        multigpu._P2P_CACHE[(2, 1)] = True
        assert select_comm_backend(cuda_triple) == "cuda_host"

        # Complete P2P across 3 GPUs -> cuda_p2p
        multigpu._P2P_CACHE[(1, 2)] = True
        assert select_comm_backend(cuda_triple) == "cuda_p2p"
    finally:
        sys.platform = orig_platform
        multigpu.clear_p2p_cache()

    # Subprocess verification: importing tp_comm & calling detection in a fresh process
    # WITHOUT setting comfy.cli_args.args.cpu must NEVER initialize CUDA.
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    probe_code = (
        f"import sys, torch; sys.path.insert(0, {ROOT!r}); "
        "from modules_forge.tp_comm import nccl_available, select_comm_backend; "
        "nccl_available(); "
        "b1 = select_comm_backend([torch.device('cpu'), torch.device('cpu')]); "
        "b2 = select_comm_backend([torch.device('cuda:0'), torch.device('cuda:1')]); "
        "sys.platform = 'win32'; "
        "assert nccl_available() is False; "
        "b3 = select_comm_backend([torch.device('cuda:0'), torch.device('cuda:1')]); "
        "assert b1 == 'cpu_thread' and b3 == 'cuda_host'; "
        "assert not torch.cuda.is_initialized(), 'CUDA was initialized!'"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", probe_code],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"Fresh subprocess CUDA-init check failed:\n{proc.stderr}"

    assert not torch.cuda.is_initialized()


# ---------------------------------------------------------------------------
# 2. TPGroup Registry, Caching, supports_cudagraphs, and Shutdown
# ---------------------------------------------------------------------------


def test_tp_group_registry_cache_and_shutdown():
    shutdown_all_tp_groups()
    try:
        g_cpu2 = get_or_create_tp_group([torch.device("cpu"), torch.device("cpu")])
        g_cpu2_again = get_or_create_tp_group([torch.device("cpu"), torch.device("cpu")])
        assert g_cpu2 is g_cpu2_again
        assert g_cpu2.world_size == 2
        assert g_cpu2.backend == "cpu_thread"
        assert g_cpu2.supports_cudagraphs is False
        assert _TP_GROUPS[g_cpu2.group_id] is g_cpu2
        assert get_tp_group(g_cpu2.group_id) is g_cpu2

        g_cpu3 = get_or_create_tp_group([torch.device("cpu")] * 3)
        assert g_cpu3 is not g_cpu2
        assert g_cpu3.group_id != g_cpu2.group_id
        assert g_cpu3.world_size == 3

        g_nccl = get_or_create_tp_group([torch.device("cuda:0"), torch.device("cuda:1")], force_backend="nccl")
        g_p2p = get_or_create_tp_group([torch.device("cuda:0"), torch.device("cuda:1")], force_backend="cuda_p2p")
        g_host = get_or_create_tp_group([torch.device("cuda:0"), torch.device("cuda:1")], force_backend="cuda_host")
        assert g_nccl.supports_cudagraphs is True
        assert g_p2p.supports_cudagraphs is False
        assert g_host.supports_cudagraphs is False
        assert len({g_nccl.group_id, g_p2p.group_id, g_host.group_id}) == 3

        old_id = g_cpu2.group_id
        g_cpu2.shutdown()
        g_cpu2.shutdown()  # idempotent
        assert g_cpu2.is_shutdown is True
        assert old_id not in _TP_GROUPS
        try:
            get_tp_group(old_id)
            raise AssertionError("Expected KeyError for shut down TPGroup")
        except KeyError:
            pass

        g_cpu2_new = get_or_create_tp_group([torch.device("cpu"), torch.device("cpu")])
        assert g_cpu2_new is not g_cpu2
        assert g_cpu2_new.group_id > old_id

        shutdown_all_tp_groups()
        assert len(_TP_GROUPS) == 0
    finally:
        shutdown_all_tp_groups()

    assert not torch.cuda.is_initialized()


# ---------------------------------------------------------------------------
# 3. TPThreadCPUComm Concurrent Collectives (K=2, 3, 4; 25 steps; fp32/bf16/fp16)
# ---------------------------------------------------------------------------


def test_tp_thread_cpu_comm_concurrent_collectives():
    shutdown_all_tp_groups()
    try:
        for k in (2, 3, 4):
            group = get_or_create_tp_group([torch.device("cpu")] * k)
            assert isinstance(group.comm, TPThreadCPUComm)
            assert group.backend == "cpu_thread"

            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                num_steps = 25
                gen = torch.Generator(device="cpu").manual_seed(1000 + k * 17 + (0 if dtype == torch.float32 else 1))
                # Pre-generate per-step, per-rank inputs (including non-contiguous on odd steps)
                step_inputs: list[list[torch.Tensor]] = []
                step_expected: list[torch.Tensor] = []
                for step in range(num_steps):
                    shape = (2, 3 + (step % 5), 7 + (step % 4))
                    per_rank = []
                    for r in range(k):
                        t = torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype) * 0.25
                        if step % 2 == 1:
                            t = t.transpose(1, 2)  # non-contiguous input
                        per_rank.append(t)
                    step_inputs.append(per_rank)

                    if dtype in (torch.float16, torch.bfloat16):
                        acc = sum(t.to(torch.float32) for t in per_rank)
                        expected = acc.to(dtype)
                    else:
                        expected = sum(per_rank)
                    step_expected.append(expected)

                # Snapshot originals to verify functional out-of-place immutability
                orig_clones = [[t.clone() for t in per_rank] for per_rank in step_inputs]

                def _run_rank(rank: int):
                    outs = []
                    with tp_lockstep_context(group, rank):
                        for step in range(num_steps):
                            out = tp_all_reduce(step_inputs[step][rank], group.group_id, rank)
                            outs.append(out)
                    return outs

                all_outs = _run_on_threads(k, _run_rank)

                for step in range(num_steps):
                    expected = step_expected[step]
                    ptrs = set()
                    for r in range(k):
                        out_r = all_outs[r][step]
                        in_r = step_inputs[step][r]
                        assert out_r is not in_r
                        assert out_r.is_contiguous()
                        assert out_r.dtype == dtype
                        assert out_r.shape == expected.shape
                        assert torch.equal(in_r, orig_clones[step][r]), "Input tensor was mutated in-place!"
                        assert torch.equal(out_r, expected), (
                            f"Mismatch for K={k}, dtype={dtype}, step={step}, rank={r}"
                        )
                        ptrs.add(out_r.data_ptr())
                    assert len(ptrs) == k, "Each rank must receive a distinct fresh output tensor"

            # Verify empty tensor (numel == 0) and 0-D scalar tensor work cleanly
            empty_outs = _run_on_threads(
                k,
                lambda r: group.all_reduce_rank(torch.empty((2, 0, 4), dtype=torch.float32), r),
            )
            for out_r in empty_outs:
                assert out_r.shape == (2, 0, 4)

            scalar_outs = _run_on_threads(
                k,
                lambda r: group.all_reduce_rank(torch.tensor(float(r + 1), dtype=torch.float32), r),
            )
            for out_r in scalar_outs:
                assert out_r.shape == ()
                torch.testing.assert_close(out_r, torch.tensor(float(k * (k + 1) // 2), dtype=torch.float32))

            # Verify mismatched shape error propagates cleanly to all ranks without deadlock
            def _bad_rank(rank: int):
                t = torch.ones((2, 4 if rank == 0 else 5), dtype=torch.float32)
                return group.all_reduce_rank(t, rank)

            try:
                _run_on_threads(k, _bad_rank)
                raise AssertionError("Expected ValueError on shape mismatch")
            except ValueError as exc:
                assert "shape mismatch" in str(exc).lower()

            # Group remains healthy after handled mismatch error
            healthy = _run_on_threads(
                k,
                lambda r: group.all_reduce_rank(torch.full((3,), float(r + 1)), r),
            )
            expected_sum = float(k * (k + 1) // 2)
            for out_r in healthy:
                torch.testing.assert_close(out_r, torch.full((3,), expected_sum))
    finally:
        shutdown_all_tp_groups()

    assert not torch.cuda.is_initialized()


# ---------------------------------------------------------------------------
# 4. Ring Reduce-Scatter + All-Gather & Tier W1 TPP2PComm (CPU Execution)
# ---------------------------------------------------------------------------


def test_ring_reduce_scatter_all_gather_cpu_and_p2p_comm():
    # Pure chunking and step-plan invariants
    for k in (2, 3, 4):
        for numel in (0, 1, 2, 3, 5, 7, 13, 17, 64, 100, 1023):
            chunks = compute_ring_chunks(numel, k)
            assert len(chunks) == k
            assert chunks[0][0] == 0
            assert chunks[-1][1] == numel
            for idx in range(k - 1):
                assert chunks[idx][1] == chunks[idx + 1][0]
            sizes = [e - s for s, e in chunks]
            assert sum(sizes) == numel
            assert max(sizes) - min(sizes) <= 1

        rs_steps, ag_steps = ring_all_reduce_steps(k)
        assert len(rs_steps) == k - 1
        assert len(ag_steps) == k - 1

    # Pure ring_all_reduce_cpu across K=2, 3, 4 including 0-D scalar and non-divisible sizes
    gen = torch.Generator(device="cpu").manual_seed(42)
    for k in (2, 3, 4):
        for shape in ((), (0,), (1,), (2,), (5,), (13,), (3, 7), (2, 5, 11)):
            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                inputs = [
                    (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.2).to(dtype)
                    for _ in range(k)
                ]
                originals = [t.clone() for t in inputs]
                outs = ring_all_reduce_cpu(inputs)
                assert len(outs) == k

                if inputs[0].numel() > 0:
                    ref = sum(t.to(torch.float32) for t in inputs).to(dtype)
                    atol = 1e-5 if dtype == torch.float32 else (5e-2 if dtype == torch.bfloat16 else 1e-2)
                    rtol = 1e-5 if dtype == torch.float32 else (2e-2 if dtype == torch.bfloat16 else 1e-2)
                    for r in range(k):
                        assert torch.equal(inputs[r], originals[r])
                        assert outs[r].shape == shape
                        assert outs[r].dtype == dtype
                        torch.testing.assert_close(outs[r], ref, atol=atol, rtol=rtol)
                        # All ranks must produce identical bit-for-bit values after all-gather!
                        assert torch.equal(outs[r], outs[0])

    # Multi-threaded TPP2PComm K=2 Direct Full-Duplex Exchange + persistent staging reuse
    p2p_k2 = TPP2PComm((torch.device("cpu"), torch.device("cpu")))
    try:
        shapes = [(3, 5), (2, 4), (4, 8), (2, 3), (4, 8), (1, 1), (5, 7)]
        recorded_ptrs: list[tuple[int, int]] = []
        for idx, shape in enumerate(shapes):
            inputs = [
                torch.randn(shape, generator=gen, dtype=torch.float32) * 0.5
                for _ in range(2)
            ]
            # Make odd calls non-contiguous
            call_inputs = [t.transpose(0, 1) if (idx % 2 == 1 and t.ndim == 2) else t for t in inputs]
            ref = call_inputs[0] + call_inputs[1]
            outs = _run_on_threads(2, lambda r: p2p_k2.all_reduce_rank(call_inputs[r], r))
            for r in range(2):
                assert outs[r] is not call_inputs[r]
                torch.testing.assert_close(outs[r], ref, atol=1e-6, rtol=1e-6)
            recorded_ptrs.append((p2p_k2.staging[0].data_ptr(), p2p_k2.staging[1].data_ptr()))

        # Step 0 has 15 elems, step 1 has 8 elems (<=15) -> staging buffer must NOT reallocate!
        assert recorded_ptrs[1] == recorded_ptrs[0]
        # Step 2 grows to 32 elems -> step 3 (6 elems) and step 4 (32 elems) reuse the same staging!
        assert recorded_ptrs[3] == recorded_ptrs[2]
        assert recorded_ptrs[4] == recorded_ptrs[2]
        assert recorded_ptrs[5] == recorded_ptrs[2]
    finally:
        p2p_k2.shutdown()

    # Multi-threaded TPP2PComm Ring Reduce-Scatter + All-Gather for K=2 (forced ring), K=3, K=4
    for k in (2, 3, 4):
        p2p_ring = TPP2PComm(tuple(torch.device("cpu") for _ in range(k)), force_ring=(k == 2))
        try:
            for shape in ((1,), (2,), (5,), (13,), (3, 7), (2, 5, 11), (101,)):
                for dtype in (torch.float32, torch.bfloat16):
                    inputs = [
                        (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25).to(dtype)
                        for _ in range(k)
                    ]
                    ref = sum(t.to(torch.float32) for t in inputs).to(dtype)
                    outs = _run_on_threads(k, lambda r: p2p_ring.all_reduce_rank(inputs[r], r))
                    atol = 1e-5 if dtype == torch.float32 else 5e-2
                    rtol = 1e-5 if dtype == torch.float32 else 2e-2
                    for r in range(k):
                        assert outs[r].shape == shape
                        assert outs[r].dtype == dtype
                        torch.testing.assert_close(outs[r], ref, atol=atol, rtol=rtol)
                        assert torch.equal(outs[r], outs[0])
            # Verify persistent staging buffers stay constant on smaller calls
            ptrs_before = [buf.data_ptr() for buf in p2p_ring.staging]
            small_inputs = [torch.full((7,), float(r + 1), dtype=torch.float32) for r in range(k)]
            outs = _run_on_threads(k, lambda r: p2p_ring.all_reduce_rank(small_inputs[r], r))
            ptrs_after = [buf.data_ptr() for buf in p2p_ring.staging]
            assert ptrs_after == ptrs_before
            for out_r in outs:
                torch.testing.assert_close(out_r, torch.full((7,), float(k * (k + 1) // 2)))
        finally:
            p2p_ring.shutdown()

    assert not torch.cuda.is_initialized()


# ---------------------------------------------------------------------------
# 5. Tier W2 TPHostStagedComm (CPU Direct Execution + Buffer Reuse)
# ---------------------------------------------------------------------------


def test_tier_w2_host_staged_comm_cpu():
    shutdown_all_tp_groups()
    gen = torch.Generator(device="cpu").manual_seed(777)
    try:
        for k in (2, 3, 4):
            group = get_or_create_tp_group([torch.device("cpu")] * k, force_backend="cuda_host")
            assert isinstance(group.comm, TPHostStagedComm)
            assert group.supports_cudagraphs is False

            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                for step in range(20):
                    shape = (2, 3 + (step % 4), 5 + (step % 3))
                    inputs = [
                        (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25).to(dtype)
                        for _ in range(k)
                    ]
                    if dtype in (torch.float16, torch.bfloat16):
                        expected = sum(t.to(torch.float32) for t in inputs).to(dtype)
                    else:
                        expected = sum(inputs)

                    outs = _run_on_threads(k, lambda r: group.all_reduce_rank(inputs[r], r))
                    for r in range(k):
                        assert outs[r] is not inputs[r]
                        assert outs[r].dtype == dtype
                        assert outs[r].shape == shape
                        assert torch.equal(outs[r], expected)

            # Verify persistent host_bufs and host_sum do NOT reallocate on smaller calls
            big = [torch.ones((16, 16), dtype=torch.float32) * (r + 1) for r in range(k)]
            _run_on_threads(k, lambda r: group.all_reduce_rank(big[r], r))
            buf_ptrs_before = [b.data_ptr() for b in group.comm.host_bufs]
            sum_ptr_before = group.comm.host_sum.data_ptr()

            small = [torch.ones((4, 4), dtype=torch.bfloat16) * (r + 1) for r in range(k)]
            small_outs = _run_on_threads(k, lambda r: group.all_reduce_rank(small[r], r))
            buf_ptrs_after = [b.data_ptr() for b in group.comm.host_bufs]
            sum_ptr_after = group.comm.host_sum.data_ptr()
            assert buf_ptrs_after == buf_ptrs_before
            assert sum_ptr_after == sum_ptr_before
            expected_val = float(k * (k + 1) // 2)
            for out_r in small_outs:
                torch.testing.assert_close(out_r, torch.full((4, 4), expected_val, dtype=torch.bfloat16))

            # Clean error handling on mismatch without deadlock
            try:
                _run_on_threads(
                    k,
                    lambda r: group.all_reduce_rank(torch.ones((3 if r == 0 else 4,), dtype=torch.float32), r),
                )
                raise AssertionError("Expected ValueError for numel mismatch in host comm")
            except ValueError as exc:
                assert "mismatch" in str(exc).lower()
    finally:
        shutdown_all_tp_groups()

    assert not torch.cuda.is_initialized()


# ---------------------------------------------------------------------------
# 6. TPNCCLComm Lifecycle with Mocked torch.cuda.nccl (Zero CUDA Init)
# ---------------------------------------------------------------------------


def test_nccl_comm_mock_lifecycle_and_reinit():
    k = 3
    comm = TPNCCLComm(tuple(torch.device("cpu") for _ in range(k)))
    assert comm.supports_cudagraphs is True

    uid_calls: list[int] = []
    init_calls: list[tuple[int, bytes, int]] = []
    ar_barrier = threading.Barrier(k)
    ar_slots: list[torch.Tensor | None] = [None] * k
    lock = threading.Lock()

    orig_unique_id = torch.cuda.nccl.unique_id
    orig_init_rank = torch.cuda.nccl.init_rank
    orig_all_reduce = torch.cuda.nccl.all_reduce

    def _mock_unique_id():
        with lock:
            uid_calls.append(len(uid_calls) + 1)
            return f"uid-{len(uid_calls)}".encode()

    def _mock_init_rank(world_size, uid, rank):
        with lock:
            init_calls.append((world_size, uid, rank))
        return {"mock_comm": True, "rank": rank, "uid": uid}

    def _mock_all_reduce(inputs, outputs=None, op=0, streams=None, comms=None):
        assert len(inputs) == 1 and len(outputs) == 1 and len(comms) == 1
        assert inputs[0] is outputs[0]
        assert inputs[0].is_contiguous()
        assert op == torch.cuda.nccl.SUM
        rank = comms[0]["rank"]
        ar_slots[rank] = inputs[0].clone()
        ar_barrier.wait()
        total = sum(ar_slots)
        outputs[0].copy_(total)
        ar_barrier.wait()

    torch.cuda.nccl.unique_id = _mock_unique_id
    torch.cuda.nccl.init_rank = _mock_init_rank
    torch.cuda.nccl.all_reduce = _mock_all_reduce

    try:
        # Cycle 1: init -> idempotent init -> all_reduce -> destroy
        _run_on_threads(k, lambda r: comm.init_rank_on_thread(r))
        assert len(uid_calls) == 1
        assert len(init_calls) == k
        assert all(uid == b"uid-1" and ws == k for ws, uid, _ in init_calls)
        assert sorted(r for _, _, r in init_calls) == [0, 1, 2]

        # Idempotent second init_rank_on_thread does not regenerate uid
        _run_on_threads(k, lambda r: comm.init_rank_on_thread(r))
        assert len(uid_calls) == 1

        # Functional out-of-place all_reduce on non-contiguous tensors
        raw_inputs = [torch.arange(12, dtype=torch.float32).view(3, 4).transpose(0, 1) + r for r in range(k)]
        clones = [t.clone() for t in raw_inputs]
        outs = _run_on_threads(k, lambda r: comm.all_reduce_rank(raw_inputs[r], r))
        expected = sum(raw_inputs)
        for r in range(k):
            assert outs[r] is not raw_inputs[r]
            assert outs[r].is_contiguous()
            assert torch.equal(raw_inputs[r], clones[r])
            torch.testing.assert_close(outs[r], expected)

        # Symmetric destroy
        _run_on_threads(k, lambda r: comm.destroy_rank_on_thread(r))
        assert all(c is None for c in comm.comms)
        assert comm._initialized is False

        # Calling all_reduce_rank while uninitialized raises RuntimeError
        try:
            comm.all_reduce_rank(torch.ones((2,)), 0)
            raise AssertionError("Expected RuntimeError when NCCL comm is uninitialized")
        except RuntimeError:
            pass

        # Cycle 2: re-init works cleanly with a new unique_id
        _run_on_threads(k, lambda r: comm.init_rank_on_thread(r))
        assert len(uid_calls) == 2
        assert all(c["uid"] == b"uid-2" for c in comm.comms)
        outs2 = _run_on_threads(k, lambda r: comm.all_reduce_rank(torch.full((4,), float(r + 1)), r))
        for out_r in outs2:
            torch.testing.assert_close(out_r, torch.full((4,), 6.0))
        _run_on_threads(k, lambda r: comm.destroy_rank_on_thread(r))
    finally:
        torch.cuda.nccl.unique_id = orig_unique_id
        torch.cuda.nccl.init_rank = orig_init_rank
        torch.cuda.nccl.all_reduce = orig_all_reduce
        comm.shutdown()

    assert not torch.cuda.is_initialized()


# ---------------------------------------------------------------------------
# 7. broadcast_payload Nested Containers & Special reForge Wrappers
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _DummyModulation:
    shift: torch.Tensor
    scale: torch.Tensor
    tag: str


_DummyTorus = collections.namedtuple("_DummyTorus", ["rope", "grids"])


class _DummyCompressedTimestep:
    def __init__(self, data: torch.Tensor):
        self.data = data
        self.batch_size = 1
        self.num_frames = 4
        self.patches_per_frame = 8
        self.feature_dim = 16
        self.expanded = False

    def expand_for_computation(self):
        self.expanded = True
        return self.data


class _DummyGuideAttentionMask:
    def __init__(self, noisy_mask: torch.Tensor, tracked_mask: torch.Tensor):
        self.noisy_mask = noisy_mask
        self.tracked_mask = tracked_mask
        self.guide_start = 2
        self.tracked_count = 1


def test_broadcast_payload_nested_and_special_types():
    shutdown_all_tp_groups()
    try:
        group = get_or_create_tp_group([torch.device("cpu")] * 3)
        x = torch.randn((2, 4))
        ts = _DummyCompressedTimestep(torch.randn((1, 4, 16)))
        gam = _DummyGuideAttentionMask(torch.ones((2, 2)), torch.zeros((2, 2)))
        torus = _DummyTorus(rope=torch.randn((4, 8)), grids=(2, 2))
        mod = _DummyModulation(shift=torch.randn((4,)), scale=torch.randn((4,)), tag="mod0")

        payload = {
            "x": x,
            "list": [torch.ones((3,)), "meta", 42, None],
            "tuple": (torch.zeros((2,)), mod),
            "ts": ts,
            "gam": gam,
            "torus": torus,
            "transformer_options": {"transformer_index": 0, "cond_or_uncond": [0]},
        }

        per_rank = group.broadcast_payload(payload, src_rank=0)
        assert len(per_rank) == 3

        # Non-tensor metadata preserved & compressed timestep never expanded
        assert not ts.expanded
        for r in range(3):
            pr = per_rank[r]
            assert pr["list"][1] == "meta" and pr["list"][2] == 42 and pr["list"][3] is None
            assert isinstance(pr["tuple"], tuple)
            assert isinstance(pr["tuple"][1], _DummyModulation)
            assert pr["tuple"][1].tag == "mod0"
            assert isinstance(pr["torus"], _DummyTorus)
            assert pr["torus"].grids == (2, 2)
            assert pr["x"].device == torch.device("cpu")
            assert torch.equal(pr["x"], x)

        # Container isolation across ranks (mutating rank 0 transformer_options does not affect rank 1/2)
        per_rank[0]["transformer_options"]["transformer_index"] = 99
        per_rank[0]["transformer_options"]["cond_or_uncond"].append(1)
        assert per_rank[1]["transformer_options"]["transformer_index"] == 0
        assert per_rank[1]["transformer_options"]["cond_or_uncond"] == [0]
        assert per_rank[2]["transformer_options"]["transformer_index"] == 0

        # Invalid src_rank raises ValueError
        try:
            group.broadcast_payload(payload, src_rank=5)
            raise AssertionError("Expected ValueError for invalid src_rank")
        except ValueError:
            pass
    finally:
        shutdown_all_tp_groups()

    assert not torch.cuda.is_initialized()


# ---------------------------------------------------------------------------
# 8. Thread-Local Lockstep Context: Nesting, Exception Safety & Isolation
# ---------------------------------------------------------------------------


def test_tp_lockstep_context_isolation_nesting_and_exception():
    shutdown_all_tp_groups()
    try:
        assert is_in_tp_lockstep() is False
        assert get_active_tp_context() == (None, -1)

        g1 = get_or_create_tp_group([torch.device("cpu")] * 2)
        g2 = get_or_create_tp_group([torch.device("cpu")] * 3)

        # Nesting restores enclosing context cleanly
        with tp_lockstep_context(g1, 0) as ctx1:
            assert ctx1 == (g1, 0)
            assert is_in_tp_lockstep() is True
            assert get_active_tp_context() == (g1, 0)

            with tp_lockstep_context(g2, 2) as ctx2:
                assert ctx2 == (g2, 2)
                assert is_in_tp_lockstep() is True
                assert get_active_tp_context() == (g2, 2)

            # Inner exited, outer still active!
            assert is_in_tp_lockstep() is True
            assert get_active_tp_context() == (g1, 0)

        assert is_in_tp_lockstep() is False
        assert get_active_tp_context() == (None, -1)

        # Exception inside nested context unwinds counter cleanly
        try:
            with tp_lockstep_context(g1, 1):
                with tp_lockstep_context(g2, 0):
                    assert is_in_tp_lockstep() is True
                    raise RuntimeError("boom")
        except RuntimeError:
            pass
        assert is_in_tp_lockstep() is False
        assert get_active_tp_context() == (None, -1)

        # Thread isolation: 4 worker threads inside lockstep while observer thread stays False
        barrier = threading.Barrier(5)
        observed_outside: list[tuple[bool, tuple[TPGroup | None, int]]] = []

        def _worker(rank: int):
            assert is_in_tp_lockstep() is False
            with tp_lockstep_context(g2, rank):
                barrier.wait()
                assert is_in_tp_lockstep() is True
                assert get_active_tp_context() == (g2, rank)
                barrier.wait()
            assert is_in_tp_lockstep() is False
            assert get_active_tp_context() == (None, -1)

        def _observer():
            barrier.wait()
            observed_outside.append((is_in_tp_lockstep(), get_active_tp_context()))
            barrier.wait()

        threads = [threading.Thread(target=_worker, args=(r,), daemon=True) for r in range(4)]
        obs_t = threading.Thread(target=_observer, daemon=True)
        for t in threads:
            t.start()
        obs_t.start()
        for t in threads:
            t.join(timeout=10.0)
        obs_t.join(timeout=10.0)

        assert observed_outside == [(False, (None, -1))]
    finally:
        shutdown_all_tp_groups()

    assert not torch.cuda.is_initialized()


# ---------------------------------------------------------------------------
# 9. torch.ops.reforge.tp_all_reduce: FakeTensorMode + torch.compile fullgraph
# ---------------------------------------------------------------------------


class _MiniRowParallelBlock(nn.Module):
    """Minimal RowParallel-style module calling tp_all_reduce between linear ops."""

    def __init__(self, in_dim: int, out_dim: int, group_id: int, rank: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=(rank == 0))
        self.group_id = int(group_id)
        self.rank = int(rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        partial = self.linear(x)
        reduced = tp_all_reduce(partial, self.group_id, self.rank)
        return reduced + 1.0


def test_custom_op_fake_tensor_and_torch_compile_fullgraph_multithread():
    shutdown_all_tp_groups()
    try:
        # 1) FakeTensorMode tracing (no collective executed, preserves shape/dtype/device/contiguity)
        with FakeTensorMode():
            fx = torch.empty((2, 5, 8), dtype=torch.bfloat16)
            fy = torch.ops.reforge.tp_all_reduce(fx, 999999, 0)
            assert fy.shape == (2, 5, 8)
            assert fy.dtype == torch.bfloat16
            assert fy.device == torch.device("cpu")
            assert fy.is_contiguous()

            # Non-contiguous fake input -> contiguous fake output
            fx_t = fx.transpose(1, 2)
            fy_t = tp_all_reduce(fx_t, 999999, 0)
            assert fy_t.shape == (2, 8, 5)
            assert fy_t.is_contiguous()

        # 2) torch._dynamo.explain verifies ZERO graph breaks on a single-rank group
        g1 = get_or_create_tp_group([torch.device("cpu")])

        def _single_fn(x: torch.Tensor) -> torch.Tensor:
            y = x * 2.0
            z = tp_all_reduce(y, g1.group_id, 0)
            return z + 3.0

        explanation = torch._dynamo.explain(_single_fn)(torch.randn((2, 4)))
        assert explanation.graph_break_count == 0, (
            f"Expected 0 graph breaks, got {explanation.graph_break_count}: {explanation.break_reasons}"
        )
        assert explanation.graph_count == 1

        # 3) torch.compile(fn, backend="eager", fullgraph=True) across K=2 concurrent threads!
        g2 = get_or_create_tp_group([torch.device("cpu"), torch.device("cpu")])

        def _make_compiled_fn(rank: int, backend: str):
            gid = g2.group_id

            def _fn(x: torch.Tensor) -> torch.Tensor:
                h = x * (rank + 1.0)
                reduced = tp_all_reduce(h, gid, rank)
                return reduced * 0.5

            return torch.compile(_fn, backend=backend, fullgraph=True)

        for backend in ("eager", "aot_eager"):
            compiled_fns = [_make_compiled_fn(r, backend) for r in range(2)]
            x_in = torch.randn((3, 6), dtype=torch.float32)
            expected = ((x_in * 1.0) + (x_in * 2.0)) * 0.5

            # Run 5 iterations concurrently across both threads (first triggers compile, rest hit cache)
            def _run_compiled(rank: int):
                outs = []
                with tp_lockstep_context(g2, rank):
                    for step in range(5):
                        inp = x_in + float(step)
                        if step % 2 == 0:
                            with torch.inference_mode():
                                outs.append(compiled_fns[rank](inp))
                        else:
                            outs.append(compiled_fns[rank](inp))
                return outs

            results = _run_on_threads(2, _run_compiled)
            for step in range(5):
                inp = x_in + float(step)
                exp_step = ((inp * 1.0) + (inp * 2.0)) * 0.5
                for r in range(2):
                    torch.testing.assert_close(results[r][step], exp_step, atol=1e-5, rtol=1e-5)

        # 4) Miniature RowParallel nn.Module compiled per rank with fullgraph=True vs unsharded reference
        gen = torch.Generator(device="cpu").manual_seed(2026)
        full_in, full_out = 16, 12
        w_full = torch.randn((full_out, full_in), generator=gen, dtype=torch.float32) * 0.1
        b_full = torch.randn((full_out,), generator=gen, dtype=torch.float32) * 0.1
        x_full = torch.randn((2, 4, full_in), generator=gen, dtype=torch.float32)
        ref_out = torch.nn.functional.linear(x_full, w_full, b_full) + 1.0

        # Asymmetric 10 + 6 RowParallel split!
        splits = [(0, 10), (10, 16)]
        mods = []
        for r, (k0, k1) in enumerate(splits):
            m = _MiniRowParallelBlock(k1 - k0, full_out, g2.group_id, r)
            with torch.no_grad():
                m.linear.weight.copy_(w_full[:, k0:k1])
                if r == 0:
                    m.linear.bias.copy_(b_full)
            mods.append(torch.compile(m, backend="eager", fullgraph=True))

        def _run_mod(rank: int):
            k0, k1 = splits[rank]
            with tp_lockstep_context(g2, rank), torch.inference_mode():
                return mods[rank](x_full[..., k0:k1])

        mod_outs = _run_on_threads(2, _run_mod)
        for r in range(2):
            torch.testing.assert_close(mod_outs[r], ref_out, atol=1e-5, rtol=1e-5)

        # 5) Dynamic-shape torch.compile(fullgraph=True, dynamic=True) across varying seq lengths
        def _make_dyn_fn(rank: int):
            gid = g2.group_id

            def _dyn(x: torch.Tensor) -> torch.Tensor:
                return tp_all_reduce(x + float(rank), gid, rank)

            return torch.compile(_dyn, backend="eager", fullgraph=True, dynamic=True)

        dyn_fns = [_make_dyn_fn(r) for r in range(2)]
        dyn_shapes = [(2, 4, 8), (2, 7, 8), (2, 11, 8)]
        dyn_inputs = [torch.randn(s, generator=gen, dtype=torch.float32) for s in dyn_shapes]

        def _run_dyn(rank: int):
            outs = []
            with tp_lockstep_context(g2, rank), torch.inference_mode():
                for x_s in dyn_inputs:
                    outs.append(dyn_fns[rank](x_s))
            return outs

        dyn_outs = _run_on_threads(2, _run_dyn)
        for idx, x_s in enumerate(dyn_inputs):
            exp_dyn = (x_s + 0.0) + (x_s + 1.0)
            for r in range(2):
                torch.testing.assert_close(dyn_outs[r][idx], exp_dyn, atol=1e-5, rtol=1e-5)
    finally:
        shutdown_all_tp_groups()

    assert not torch.cuda.is_initialized()


# ---------------------------------------------------------------------------
# Direct runner for Python 3.12 (without pytest)
# ---------------------------------------------------------------------------


_ALL_TESTS = [
    test_nccl_available_and_select_comm_backend_no_cuda_init,
    test_tp_group_registry_cache_and_shutdown,
    test_tp_thread_cpu_comm_concurrent_collectives,
    test_ring_reduce_scatter_all_gather_cpu_and_p2p_comm,
    test_tier_w2_host_staged_comm_cpu,
    test_nccl_comm_mock_lifecycle_and_reinit,
    test_broadcast_payload_nested_and_special_types,
    test_tp_lockstep_context_isolation_nesting_and_exception,
    test_custom_op_fake_tensor_and_torch_compile_fullgraph_multithread,
]


if __name__ == "__main__":
    passed = 0
    for fn in _ALL_TESTS:
        fn()
        passed += 1
        print(f"PASS {fn.__name__}")
    print(f"All {passed}/{len(_ALL_TESTS)} Tier 3 TP comm tests passed.")
