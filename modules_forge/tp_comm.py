"""Single-process Tensor Parallelism (Tier 3) communication backends and custom op.

Provides:
- Zero-CUDA-init backend detection (``nccl_available``, ``select_comm_backend``).
- Four collective backends behind ``TPGroup``:
  1. ``"nccl"`` (``TPNCCLComm``): Linux in-process NCCL via ``torch.cuda.nccl``
     (GIL released in C++, per-rank ``ncclComm_t`` initialized concurrently across
     ``MultiGPUThreadPool`` threads with a shared ``unique_id``).
  2. ``"cuda_p2p"`` (``TPP2PComm``): Windows / non-NCCL Tier W1 using persistent
     per-rank staging buffers, CUDA events, and barriers — K=2 direct full-duplex
     exchange and K>2 chunked Ring Reduce-Scatter + All-Gather.
  3. ``"cuda_host"`` (``TPHostStagedComm``): Windows / non-NCCL Tier W2 using
     persistent pinned host staging buffers, CPU reduction, and async H2D copy.
  4. ``"cpu_thread"`` (``TPThreadCPUComm``): Multi-thread lockstep CPU collective
     backend using ``threading.Barrier(K)`` for real concurrent CPU testing.
- Thread-local lockstep context (``tp_lockstep_context``, ``is_in_tp_lockstep``,
  ``get_active_tp_context``) so mid-step interrupts never deadlock collectives.
- Functional out-of-place ``reforge::tp_all_reduce`` custom op + ``register_fake``
  for zero-graph-break ``torch.compile`` tracing across ranks.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import sys
import threading
from typing import Any

import torch

logger = logging.getLogger(__name__)

VALID_BACKENDS: tuple[str, ...] = ("nccl", "cuda_p2p", "cuda_host", "cpu_thread")

_TP_GROUPS: dict[int, "TPGroup"] = {}
_TP_GROUP_CACHE: dict[tuple[tuple[torch.device, ...], str], "TPGroup"] = {}
_NEXT_GROUP_ID: int = 1
_REGISTRY_LOCK = threading.RLock()

_TP_THREAD_STATE = threading.local()


# ---------------------------------------------------------------------------
# Device & Payload Helpers (strictly zero CUDA init)
# ---------------------------------------------------------------------------


def _normalize_device(device: torch.device | str) -> torch.device:
    if isinstance(device, torch.device):
        return device
    return torch.device(device)


@contextlib.contextmanager
def _cuda_device_guard(device: torch.device):
    """Enter ``torch.cuda.device(device)`` only for CUDA devices."""
    if device.type == "cuda":
        with torch.cuda.device(device):
            yield
    else:
        yield


def _dtype_itemsize(dtype: torch.dtype) -> int:
    size = getattr(dtype, "itemsize", None)
    if size is not None:
        return int(size)
    return int(torch.empty((), dtype=dtype).element_size())


def _is_guide_attention_mask(obj: Any) -> bool:
    return (
        obj is not None
        and not isinstance(obj, torch.Tensor)
        and hasattr(obj, "noisy_mask")
        and hasattr(obj, "tracked_mask")
        and hasattr(obj, "guide_start")
        and hasattr(obj, "tracked_count")
    )


def _is_compressed_timestep(obj: Any) -> bool:
    return (
        obj is not None
        and not isinstance(obj, torch.Tensor)
        and hasattr(obj, "data")
        and hasattr(obj, "patches_per_frame")
        and hasattr(obj, "num_frames")
        and hasattr(obj, "expand_for_computation")
    )


def _is_torus_layout(obj: Any) -> bool:
    return (
        isinstance(obj, tuple)
        and hasattr(obj, "_fields")
        and hasattr(obj, "_replace")
        and "rope" in getattr(obj, "_fields", ())
        and "grids" in getattr(obj, "_fields", ())
    )


def _is_sharded_ref_kv(obj: Any) -> bool:
    return (
        obj is not None
        and not isinstance(obj, torch.Tensor)
        and type(obj).__name__ == "ShardedRefKV"
        and hasattr(obj, "per_stage")
    )


def _move_tensor_to_device(tensor: torch.Tensor, target: torch.device) -> torch.Tensor:
    if tensor.device == target:
        return tensor
    non_blocking = target.type == "cuda" or tensor.is_cuda
    return tensor.to(target, non_blocking=non_blocking)


def _move_payload_recursive(obj: Any, target: torch.device) -> Any:
    """Recursively move tensors inside nested containers to *target*.

    Creates fresh dict/list containers per rank so in-place per-rank mutations
    (e.g. ``transformer_options["transformer_index"]``) never race across threads.
    """
    if obj is None or isinstance(obj, (int, float, bool, str, bytes)):
        return obj
    if _is_sharded_ref_kv(obj):
        return obj
    if isinstance(obj, torch.Tensor):
        return _move_tensor_to_device(obj, target)
    if _is_compressed_timestep(obj):
        src_data = obj.data
        if isinstance(src_data, torch.Tensor) and src_data.device == target:
            return obj
        clone = object.__new__(type(obj))
        clone.data = _move_tensor_to_device(src_data, target) if isinstance(src_data, torch.Tensor) else src_data
        clone.batch_size = obj.batch_size
        clone.num_frames = obj.num_frames
        clone.patches_per_frame = obj.patches_per_frame
        clone.feature_dim = obj.feature_dim
        return clone
    if _is_guide_attention_mask(obj):
        nm = obj.noisy_mask
        tm = obj.tracked_mask
        nm_same = (not isinstance(nm, torch.Tensor)) or nm.device == target
        tm_same = (not isinstance(tm, torch.Tensor)) or tm.device == target
        if nm_same and tm_same:
            return obj
        clone = object.__new__(type(obj))
        clone.guide_start = obj.guide_start
        clone.tracked_count = obj.tracked_count
        clone.noisy_mask = _move_tensor_to_device(nm, target) if isinstance(nm, torch.Tensor) else nm
        clone.tracked_mask = _move_tensor_to_device(tm, target) if isinstance(tm, torch.Tensor) else tm
        return clone
    if _is_torus_layout(obj):
        return obj._replace(rope=_move_payload_recursive(obj.rope, target))
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        kwargs = {
            f.name: _move_payload_recursive(getattr(obj, f.name), target)
            for f in dataclasses.fields(obj)
        }
        return type(obj)(**kwargs)
    if isinstance(obj, tuple):
        moved = [_move_payload_recursive(v, target) for v in obj]
        if hasattr(obj, "_fields"):
            return type(obj)(*moved)
        return tuple(moved)
    if isinstance(obj, list):
        return [_move_payload_recursive(v, target) for v in obj]
    if isinstance(obj, dict):
        return {k: _move_payload_recursive(v, target) for k, v in obj.items()}
    return obj


# ---------------------------------------------------------------------------
# 1. Backend Detection (NEVER initializes CUDA!)
# ---------------------------------------------------------------------------


def nccl_available() -> bool:
    """Return True when Linux in-process PyTorch NCCL bindings are present.

    Checks ``sys.platform`` and ``torch._C`` attributes only; never initializes CUDA.
    """
    if sys.platform == "win32":
        return False
    return (
        hasattr(torch._C, "_nccl_all_reduce")
        and hasattr(torch._C, "_nccl_init_rank")
        and hasattr(torch._C, "_nccl_unique_id")
    )


def select_comm_backend(
    devices: list[torch.device],
    *,
    force_backend: str | None = None,
) -> str:
    """Select the optimal TP communication backend without ever initializing CUDA.

    - ``"cpu_thread"`` if any device is CPU (enables real multi-thread CPU lockstep).
    - On CUDA: ``"nccl"`` when ``nccl_available()`` is True, else ``"cuda_p2p"`` when
      all distinct rank pairs satisfy ``multigpu.can_p2p(a, b)``, else ``"cuda_host"``.
    """
    norm_devices = [_normalize_device(d) for d in devices]

    if force_backend is not None:
        fb = str(force_backend).strip().lower()
        if fb not in ("", "auto"):
            if fb not in VALID_BACKENDS:
                raise ValueError(
                    f"Unsupported TP comm backend {force_backend!r}; expected one of {VALID_BACKENDS}"
                )
            return fb

    if not norm_devices or any(d.type == "cpu" for d in norm_devices):
        return "cpu_thread"

    if all(d.type == "cuda" for d in norm_devices):
        if nccl_available():
            return "nccl"
        if len(norm_devices) >= 2:
            mg = sys.modules.get("modules_forge.multigpu")
            if mg is None and torch.cuda.is_initialized() and torch.cuda.is_available():
                from modules_forge import multigpu as mg
            if mg is not None:
                all_p2p = all(
                    mg.can_p2p(a, b)
                    for i, a in enumerate(norm_devices)
                    for j, b in enumerate(norm_devices)
                    if i != j
                )
                if all_p2p:
                    return "cuda_p2p"
        return "cuda_host"

    return "cpu_thread"


# ---------------------------------------------------------------------------
# Factored Pure Ring Reduce-Scatter + All-Gather Helpers
# ---------------------------------------------------------------------------


def compute_ring_chunks(numel: int, world_size: int) -> list[tuple[int, int]]:
    """Partition ``[0, numel)`` into ``world_size`` balanced contiguous ``(start, end)`` chunks.

    Handles non-divisible sizes (including ``numel < world_size`` and ``numel == 0``)
    without any padding.
    """
    if world_size <= 0:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if numel < 0:
        raise ValueError(f"numel must be >= 0, got {numel}")
    base, rem = divmod(numel, world_size)
    chunks: list[tuple[int, int]] = []
    offset = 0
    for idx in range(world_size):
        size = base + (1 if idx < rem else 0)
        chunks.append((offset, offset + size))
        offset += size
    return chunks


def ring_all_reduce_steps(world_size: int) -> tuple[list[list[int]], list[list[int]]]:
    """Return ``(reduce_scatter_steps, all_gather_steps)`` chunk indices per step and rank.

    At each step, ``rank`` pulls the returned chunk index from ``(rank - 1) % world_size``:
    - Reduce-Scatter (``K - 1`` steps): ``recv_c = (rank - 1 - step) % K`` -> add into local chunk.
      After ``K - 1`` steps, ``rank`` owns the completely reduced chunk ``(rank + 1) % K``.
    - All-Gather (``K - 1`` steps): ``recv_c = (rank - step) % K`` -> overwrite local chunk.
      After ``K - 1`` steps, every rank holds all ``K`` completely reduced chunks.
    """
    k = int(world_size)
    if k <= 1:
        return ([], [])
    rs_steps = [[(r - 1 - step) % k for r in range(k)] for step in range(k - 1)]
    ag_steps = [[(r - step) % k for r in range(k)] for step in range(k - 1)]
    return (rs_steps, ag_steps)


def ring_all_reduce_cpu(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    """Execute the exact chunked Ring Reduce-Scatter + All-Gather algorithm on a list of tensors.

    Pure functional reference implementation sharing ``compute_ring_chunks`` and
    ``ring_all_reduce_steps`` with ``TPP2PComm``, suitable for direct CPU unit tests
    across arbitrary ``K`` and non-divisible tensor sizes.
    """
    k = len(tensors)
    if k == 0:
        return []
    shape = tensors[0].shape
    dtype = tensors[0].dtype
    for idx, t in enumerate(tensors):
        if t.shape != shape:
            raise ValueError(f"Ring all-reduce shape mismatch at rank {idx}: {t.shape} != {shape}")
        if t.dtype != dtype:
            raise ValueError(f"Ring all-reduce dtype mismatch at rank {idx}: {t.dtype} != {dtype}")

    outputs = [t.clone(memory_format=torch.contiguous_format) for t in tensors]
    if k == 1 or outputs[0].numel() == 0:
        return outputs

    numel = outputs[0].numel()
    chunks = compute_ring_chunks(numel, k)
    rs_steps, ag_steps = ring_all_reduce_steps(k)
    flats = [o.view(-1) for o in outputs]

    # Phase 1: Reduce-Scatter (K - 1 steps)
    for step_chunks in rs_steps:
        # Simulate simultaneous peer reads before local updates (matching P2P staging).
        staged: list[torch.Tensor | None] = [None] * k
        for r in range(k):
            recv_c = step_chunks[r]
            start, end = chunks[recv_c]
            if end > start:
                prev_r = (r - 1) % k
                staged[r] = flats[prev_r][start:end].clone()
        for r in range(k):
            recv_c = step_chunks[r]
            start, end = chunks[recv_c]
            if end > start:
                flats[r][start:end].add_(staged[r])

    # Phase 2: All-Gather (K - 1 steps)
    for step_chunks in ag_steps:
        staged = [None] * k
        for r in range(k):
            recv_c = step_chunks[r]
            start, end = chunks[recv_c]
            if end > start:
                prev_r = (r - 1) % k
                staged[r] = flats[prev_r][start:end].clone()
        for r in range(k):
            recv_c = step_chunks[r]
            start, end = chunks[recv_c]
            if end > start:
                flats[r][start:end].copy_(staged[r])

    return outputs


# ---------------------------------------------------------------------------
# 2. Communication Backend Implementations
# ---------------------------------------------------------------------------


class TPCommBackend:
    """Base interface for single-process TP collective backends."""

    backend: str = ""
    supports_cudagraphs: bool = False

    def __init__(self, devices: tuple[torch.device, ...]):
        self.devices: tuple[torch.device, ...] = tuple(devices)
        self.world_size: int = len(self.devices)

    def _validate_rank(self, rank: int) -> None:
        if not (0 <= rank < self.world_size):
            raise ValueError(f"Invalid TP rank {rank} for world_size={self.world_size}")

    def init_rank_on_thread(self, rank: int) -> None:
        self._validate_rank(rank)

    def destroy_rank_on_thread(self, rank: int) -> None:
        self._validate_rank(rank)

    def all_reduce_rank(
        self,
        x: torch.Tensor,
        rank: int,
        stream: Any = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def shutdown(self) -> None:
        pass


class TPNCCLComm(TPCommBackend):
    """Linux in-process NCCL collective backend via ``torch.cuda.nccl``.

    Rank 0 generates ``uid = torch.cuda.nccl.unique_id()`` once; all ``K`` worker
    threads concurrently call ``torch.cuda.nccl.init_rank(K, uid, rank)`` (the GIL is
    released inside PyTorch C++ bindings, preventing deadlock).
    """

    backend: str = "nccl"
    supports_cudagraphs: bool = True

    def __init__(self, devices: tuple[torch.device, ...]):
        super().__init__(devices)
        self.comms: list[Any] = [None] * self.world_size
        self._uid: Any = None
        self._init_error: BaseException | None = None
        self._rank_errors: list[BaseException | None] = [None] * self.world_size
        self._initialized: bool = False
        self._init_barrier = threading.Barrier(self.world_size)
        self._init_exit_barrier = threading.Barrier(self.world_size, action=self._on_init_complete)
        self._destroy_entry_barrier = threading.Barrier(self.world_size)
        self._destroy_exit_barrier = threading.Barrier(self.world_size, action=self._on_destroy_complete)

    def _on_init_complete(self) -> None:
        self._initialized = all(err is None for err in self._rank_errors)

    def _on_destroy_complete(self) -> None:
        self._uid = None
        self._init_error = None
        self._rank_errors = [None] * self.world_size
        self._initialized = False

    def init_rank_on_thread(self, rank: int) -> None:
        self._validate_rank(rank)
        if self._initialized:
            return
        if self.world_size == 1:
            self._initialized = True
            return

        if rank == 0:
            try:
                with _cuda_device_guard(self.devices[0]):
                    self._uid = torch.cuda.nccl.unique_id()
                self._init_error = None
            except BaseException as exc:
                self._uid = None
                self._init_error = exc

        self._init_barrier.wait()

        if self._init_error is not None:
            raise self._init_error

        comm = None
        try:
            with _cuda_device_guard(self.devices[rank]):
                comm = torch.cuda.nccl.init_rank(self.world_size, self._uid, rank)
            self._rank_errors[rank] = None
        except BaseException as exc:
            self._rank_errors[rank] = exc

        self.comms[rank] = comm
        self._init_exit_barrier.wait()

        first_err = next((e for e in self._rank_errors if e is not None), None)
        if first_err is not None:
            self.comms[rank] = None
            raise first_err

    def destroy_rank_on_thread(self, rank: int) -> None:
        self._validate_rank(rank)
        if not self._initialized:
            return
        if self.world_size == 1:
            self.comms[0] = None
            self._initialized = False
            return

        dev = self.devices[rank]
        if dev.type == "cuda" and torch.cuda.is_initialized():
            try:
                torch.cuda.current_stream(dev).synchronize()
            except Exception:
                pass

        self._destroy_entry_barrier.wait()

        comm = self.comms[rank]
        self.comms[rank] = None
        del comm

        self._destroy_exit_barrier.wait()

    def all_reduce_rank(
        self,
        x: torch.Tensor,
        rank: int,
        stream: Any = None,
    ) -> torch.Tensor:
        self._validate_rank(rank)
        out = x.clone(memory_format=torch.contiguous_format)
        if self.world_size == 1 or out.numel() == 0:
            return out

        comm = self.comms[rank]
        if comm is None:
            raise RuntimeError(
                f"NCCL communicator for rank {rank} is not initialized; "
                f"call init_rank_on_thread({rank}) first."
            )

        dev = self.devices[rank]
        if stream is None and out.is_cuda:
            stream = torch.cuda.current_stream(dev)
        streams_arg = [stream] if stream is not None else None
        torch.cuda.nccl.all_reduce(
            [out],
            [out],
            op=torch.cuda.nccl.SUM,
            streams=streams_arg,
            comms=[comm],
        )
        return out

    def shutdown(self) -> None:
        for barrier in (
            self._init_barrier,
            self._init_exit_barrier,
            self._destroy_entry_barrier,
            self._destroy_exit_barrier,
        ):
            try:
                barrier.abort()
            except Exception:
                pass
        for idx in range(self.world_size):
            self.comms[idx] = None
        self._uid = None
        self._init_error = None
        self._rank_errors = [None] * self.world_size
        self._initialized = False


class TPP2PComm(TPCommBackend):
    """Windows / non-NCCL Tier W1 P2P collective backend.

    Uses pre-allocated persistent byte-backed staging buffers ``staging[r]`` (grown
    lazily only when needed), per-rank ``comm_streams[r]``, ``ready_events[r]``,
    ``done_events[r]``, and ``threading.Barrier(K)``:
    - ``K == 2``: Direct full-duplex exchange (single P2P copy per direction).
    - ``K > 2``: Chunked Ring Reduce-Scatter + All-Gather (``K - 1`` + ``K - 1`` steps).

    When invoked with CPU tensors (in unit tests), executes the exact same staging
    buffer, barrier, K=2 direct exchange, and K>2 ring logic without initializing CUDA.
    """

    backend: str = "cuda_p2p"
    supports_cudagraphs: bool = False

    def __init__(self, devices: tuple[torch.device, ...], *, force_ring: bool = False):
        super().__init__(devices)
        self._force_ring: bool = bool(force_ring)
        self.staging: list[torch.Tensor | None] = [None] * self.world_size
        self.comm_streams: list[Any] = [None] * self.world_size
        self.ready_events: list[Any] = [None] * self.world_size
        self.done_events: list[Any] = [None] * self.world_size
        self._slots: list[torch.Tensor | None] = [None] * self.world_size
        self._entry_barrier = threading.Barrier(self.world_size)
        self._done_barrier = threading.Barrier(self.world_size)
        self._step_barrier = threading.Barrier(self.world_size)
        self._exit_barrier = threading.Barrier(self.world_size)

    def _ensure_cuda_rank_resources(self, rank: int, dev: torch.device) -> None:
        if dev.type != "cuda":
            return
        if self.comm_streams[rank] is None:
            self.comm_streams[rank] = torch.cuda.Stream(device=dev)
        if self.ready_events[rank] is None:
            self.ready_events[rank] = torch.cuda.Event()
        if self.done_events[rank] is None:
            self.done_events[rank] = torch.cuda.Event()

    def _get_staging_view(
        self,
        rank: int,
        numel: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        if numel == 0:
            return torch.empty((0,), dtype=dtype, device=device)
        needed_bytes = numel * _dtype_itemsize(dtype)
        buf = self.staging[rank]
        if buf is None or buf.device != device or buf.numel() < needed_bytes:
            buf = torch.empty((needed_bytes,), dtype=torch.uint8, device=device)
            self.staging[rank] = buf
        return buf[:needed_bytes].view(dtype)

    def init_rank_on_thread(self, rank: int) -> None:
        self._validate_rank(rank)
        dev = self.devices[rank]
        if dev.type == "cuda" and torch.cuda.is_initialized():
            self._ensure_cuda_rank_resources(rank, dev)

    def destroy_rank_on_thread(self, rank: int) -> None:
        self._validate_rank(rank)
        cstream = self.comm_streams[rank]
        if cstream is not None and self.devices[rank].type == "cuda" and torch.cuda.is_initialized():
            try:
                cstream.synchronize()
            except Exception:
                pass
        self.staging[rank] = None
        self.comm_streams[rank] = None
        self.ready_events[rank] = None
        self.done_events[rank] = None
        self._slots[rank] = None

    def all_reduce_rank(
        self,
        x: torch.Tensor,
        rank: int,
        stream: Any = None,
    ) -> torch.Tensor:
        self._validate_rank(rank)
        if self.world_size == 1 or x.numel() == 0:
            return x.clone(memory_format=torch.contiguous_format)
        if self.world_size == 2 and not self._force_ring:
            return self._all_reduce_k2(x, rank, stream)
        return self._all_reduce_ring(x, rank, stream)

    def _all_reduce_k2(
        self,
        x: torch.Tensor,
        rank: int,
        stream: Any = None,
    ) -> torch.Tensor:
        peer = 1 - rank
        dev = x.device
        use_cuda = x.is_cuda
        x_contig = x.contiguous()
        numel = x_contig.numel()

        if use_cuda:
            self._ensure_cuda_rank_resources(rank, dev)
            compute_stream = stream if stream is not None else torch.cuda.current_stream(dev)
            self.ready_events[rank].record(compute_stream)
        else:
            compute_stream = None

        self._slots[rank] = x_contig.view(-1)
        self._entry_barrier.wait()

        peer_flat = self._slots[peer]
        stg_view = self._get_staging_view(rank, numel, x_contig.dtype, dev)

        if use_cuda:
            cstream = self.comm_streams[rank]
            cstream.wait_event(self.ready_events[rank])
            cstream.wait_event(self.ready_events[peer])
            with torch.cuda.stream(cstream):
                stg_view.copy_(peer_flat, non_blocking=True)
            self.done_events[rank].record(cstream)
        else:
            stg_view.copy_(peer_flat)

        self._done_barrier.wait()

        if use_cuda:
            compute_stream.wait_event(self.done_events[rank])
            compute_stream.wait_event(self.done_events[peer])

        out = x_contig + stg_view.view(x_contig.shape)
        self._slots[rank] = None
        self._exit_barrier.wait()
        return out

    def _all_reduce_ring(
        self,
        x: torch.Tensor,
        rank: int,
        stream: Any = None,
    ) -> torch.Tensor:
        k = self.world_size
        prev_rank = (rank - 1) % k
        next_rank = (rank + 1) % k
        dev = x.device
        use_cuda = x.is_cuda

        out = x.clone(memory_format=torch.contiguous_format)
        numel = out.numel()
        chunks = compute_ring_chunks(numel, k)
        rs_steps, ag_steps = ring_all_reduce_steps(k)
        max_chunk = chunks[0][1] - chunks[0][0]
        flat_out = out.view(-1)

        if use_cuda:
            self._ensure_cuda_rank_resources(rank, dev)
            compute_stream = stream if stream is not None else torch.cuda.current_stream(dev)
            self.ready_events[rank].record(compute_stream)
        else:
            compute_stream = None

        self._slots[rank] = flat_out
        self._entry_barrier.wait()

        stg_base = self._get_staging_view(rank, max_chunk, out.dtype, dev)

        # Phase 1: Reduce-Scatter (K - 1 steps)
        for step_chunks in rs_steps:
            recv_c = step_chunks[rank]
            start, end = chunks[recv_c]
            length = end - start

            if use_cuda:
                cstream = self.comm_streams[rank]
                if length > 0:
                    cstream.wait_event(self.ready_events[rank])
                    cstream.wait_event(self.ready_events[prev_rank])
                    with torch.cuda.stream(cstream):
                        stg_base[:length].copy_(self._slots[prev_rank][start:end], non_blocking=True)
                self.done_events[rank].record(cstream)
            elif length > 0:
                stg_base[:length].copy_(self._slots[prev_rank][start:end])

            self._done_barrier.wait()

            if use_cuda:
                compute_stream.wait_event(self.done_events[rank])
                compute_stream.wait_event(self.done_events[next_rank])
            if length > 0:
                flat_out[start:end].add_(stg_base[:length])
            if use_cuda:
                self.ready_events[rank].record(compute_stream)

            self._step_barrier.wait()

        # Phase 2: All-Gather (K - 1 steps)
        for step_chunks in ag_steps:
            recv_c = step_chunks[rank]
            start, end = chunks[recv_c]
            length = end - start

            if use_cuda:
                cstream = self.comm_streams[rank]
                if length > 0:
                    cstream.wait_event(self.ready_events[rank])
                    cstream.wait_event(self.ready_events[prev_rank])
                    with torch.cuda.stream(cstream):
                        stg_base[:length].copy_(self._slots[prev_rank][start:end], non_blocking=True)
                self.done_events[rank].record(cstream)
            elif length > 0:
                stg_base[:length].copy_(self._slots[prev_rank][start:end])

            self._done_barrier.wait()

            if use_cuda:
                compute_stream.wait_event(self.done_events[rank])
                compute_stream.wait_event(self.done_events[next_rank])
            if length > 0:
                flat_out[start:end].copy_(stg_base[:length])
            if use_cuda:
                self.ready_events[rank].record(compute_stream)

            self._step_barrier.wait()

        self._slots[rank] = None
        self._exit_barrier.wait()
        return out

    def shutdown(self) -> None:
        for barrier in (
            self._entry_barrier,
            self._done_barrier,
            self._step_barrier,
            self._exit_barrier,
        ):
            try:
                barrier.abort()
            except Exception:
                pass
        for idx in range(self.world_size):
            self.staging[idx] = None
            self.comm_streams[idx] = None
            self.ready_events[idx] = None
            self.done_events[idx] = None
            self._slots[idx] = None


class TPHostStagedComm(TPCommBackend):
    """Windows / non-NCCL Tier W2 host-staged collective backend.

    Uses persistent pinned host staging buffers ``host_bufs[r]`` and ``host_sum``
    (non-pinned when executed directly on CPU tensors in tests), avoiding PyTorch's
    double-staging malloc churn across collectives.
    """

    backend: str = "cuda_host"
    supports_cudagraphs: bool = False

    def __init__(self, devices: tuple[torch.device, ...]):
        super().__init__(devices)
        self.host_bufs: list[torch.Tensor | None] = [None] * self.world_size
        self.host_sum: torch.Tensor | None = None
        self._fp32_accum: torch.Tensor | None = None
        self._h2d_events: list[Any] = [None] * self.world_size
        self._slot_views: list[torch.Tensor | None] = [None] * self.world_size
        self._current_sum: torch.Tensor | None = None
        self._step_error: BaseException | None = None
        self._entry_barrier = threading.Barrier(self.world_size)
        self._sum_barrier = threading.Barrier(self.world_size)
        self._exit_barrier = threading.Barrier(self.world_size, action=self._on_exit_complete)

    def _on_exit_complete(self) -> None:
        for idx in range(self.world_size):
            self._slot_views[idx] = None
        self._current_sum = None
        self._step_error = None

    def _get_host_buf_view(
        self,
        rank: int,
        numel: int,
        dtype: torch.dtype,
        *,
        pinned: bool,
    ) -> torch.Tensor:
        needed_bytes = numel * _dtype_itemsize(dtype)
        buf = self.host_bufs[rank]
        need_alloc = (
            buf is None
            or buf.numel() < needed_bytes
            or (pinned and not buf.is_pinned())
        )
        if need_alloc:
            buf = torch.empty((needed_bytes,), dtype=torch.uint8, pin_memory=pinned)
            self.host_bufs[rank] = buf
        return buf[:needed_bytes].view(dtype)

    def _get_host_sum_view(
        self,
        numel: int,
        dtype: torch.dtype,
        *,
        pinned: bool,
    ) -> torch.Tensor:
        needed_bytes = numel * _dtype_itemsize(dtype)
        buf = self.host_sum
        need_alloc = (
            buf is None
            or buf.numel() < needed_bytes
            or (pinned and not buf.is_pinned())
        )
        if need_alloc:
            buf = torch.empty((needed_bytes,), dtype=torch.uint8, pin_memory=pinned)
            self.host_sum = buf
        return buf[:needed_bytes].view(dtype)

    def _get_fp32_accum_view(self, numel: int) -> torch.Tensor:
        buf = self._fp32_accum
        if buf is None or buf.numel() < numel:
            buf = torch.empty((numel,), dtype=torch.float32)
            self._fp32_accum = buf
        return buf[:numel]

    def destroy_rank_on_thread(self, rank: int) -> None:
        self._validate_rank(rank)
        ev = self._h2d_events[rank]
        if ev is not None and self.devices[rank].type == "cuda" and torch.cuda.is_initialized():
            try:
                ev.synchronize()
            except Exception:
                pass
        self._h2d_events[rank] = None
        self.host_bufs[rank] = None
        self._slot_views[rank] = None

    def all_reduce_rank(
        self,
        x: torch.Tensor,
        rank: int,
        stream: Any = None,
    ) -> torch.Tensor:
        self._validate_rank(rank)
        if self.world_size == 1 or x.numel() == 0:
            return x.clone(memory_format=torch.contiguous_format)

        dev = x.device
        dtype = x.dtype
        shape = x.shape
        numel = x.numel()
        use_cuda = x.is_cuda

        src_flat = x.contiguous().view(-1)
        hbuf = self._get_host_buf_view(rank, numel, dtype, pinned=use_cuda)

        if use_cuda:
            compute_stream = stream if stream is not None else torch.cuda.current_stream(dev)
            with torch.cuda.stream(compute_stream):
                hbuf.copy_(src_flat, non_blocking=True)
            compute_stream.synchronize()
        else:
            compute_stream = None
            hbuf.copy_(src_flat)

        self._slot_views[rank] = hbuf
        self._entry_barrier.wait()

        if rank == 0:
            try:
                # Ensure all previous async H2D reads from host_sum completed before overwriting.
                if use_cuda:
                    for ev in self._h2d_events:
                        if ev is not None:
                            ev.synchronize()

                first = self._slot_views[0]
                for r in range(1, self.world_size):
                    other = self._slot_views[r]
                    if other.numel() != first.numel():
                        raise ValueError(
                            f"Host all-reduce numel mismatch: rank 0 has {first.numel()}, "
                            f"rank {r} has {other.numel()}"
                        )
                    if other.dtype != first.dtype:
                        raise ValueError(
                            f"Host all-reduce dtype mismatch: rank 0 has {first.dtype}, "
                            f"rank {r} has {other.dtype}"
                        )

                hsum = self._get_host_sum_view(numel, dtype, pinned=use_cuda)
                if dtype in (torch.float16, torch.bfloat16):
                    acc = self._get_fp32_accum_view(numel)
                    acc.copy_(first)
                    for r in range(1, self.world_size):
                        acc.add_(self._slot_views[r])
                    hsum.copy_(acc)
                else:
                    hsum.copy_(first)
                    for r in range(1, self.world_size):
                        hsum.add_(self._slot_views[r])

                self._current_sum = hsum
                self._step_error = None
            except BaseException as exc:
                self._current_sum = None
                self._step_error = exc

        self._sum_barrier.wait()

        err = self._step_error
        out: torch.Tensor | None = None
        if err is None:
            out = torch.empty(shape, dtype=dtype, device=dev)
            if use_cuda:
                if self._h2d_events[rank] is None:
                    self._h2d_events[rank] = torch.cuda.Event()
                with torch.cuda.stream(compute_stream):
                    out.view(-1).copy_(self._current_sum, non_blocking=True)
                self._h2d_events[rank].record(compute_stream)
            else:
                out.view(-1).copy_(self._current_sum)

        self._exit_barrier.wait()

        if err is not None:
            raise err
        return out

    def shutdown(self) -> None:
        for barrier in (self._entry_barrier, self._sum_barrier, self._exit_barrier):
            try:
                barrier.abort()
            except Exception:
                pass
        for idx in range(self.world_size):
            self.host_bufs[idx] = None
            self._h2d_events[idx] = None
            self._slot_views[idx] = None
        self.host_sum = None
        self._fp32_accum = None
        self._current_sum = None
        self._step_error = None


class TPThreadCPUComm(TPCommBackend):
    """Multi-thread lockstep CPU collective backend using ``threading.Barrier(K)``.

    All ``K`` threads deposit ``x_r``, synchronize at the entry barrier, sum in fp32
    (when ``bf16``/``fp16``) or native dtype on rank 0, broadcast the exact sum as a
    fresh tensor to every rank, and synchronize at an exit barrier so consecutive
    collectives never race.
    """

    backend: str = "cpu_thread"
    supports_cudagraphs: bool = False

    def __init__(self, devices: tuple[torch.device, ...]):
        super().__init__(devices)
        self._slots: list[torch.Tensor | None] = [None] * self.world_size
        self._reduced: torch.Tensor | None = None
        self._step_error: BaseException | None = None
        self._entry_barrier = threading.Barrier(self.world_size)
        self._reduce_barrier = threading.Barrier(self.world_size)
        self._exit_barrier = threading.Barrier(self.world_size, action=self._on_exit_complete)

    def _on_exit_complete(self) -> None:
        for idx in range(self.world_size):
            self._slots[idx] = None
        self._reduced = None
        self._step_error = None

    def all_reduce_rank(
        self,
        x: torch.Tensor,
        rank: int,
        stream: Any = None,
    ) -> torch.Tensor:
        self._validate_rank(rank)
        if self.world_size == 1:
            return x.clone(memory_format=torch.contiguous_format)

        self._slots[rank] = x
        self._entry_barrier.wait()

        if rank == 0:
            try:
                first = self._slots[0]
                for r in range(1, self.world_size):
                    other = self._slots[r]
                    if other.shape != first.shape:
                        raise ValueError(
                            f"CPU TP all-reduce shape mismatch: rank 0 has {tuple(first.shape)}, "
                            f"rank {r} has {tuple(other.shape)}"
                        )
                    if other.dtype != first.dtype:
                        raise ValueError(
                            f"CPU TP all-reduce dtype mismatch: rank 0 has {first.dtype}, "
                            f"rank {r} has {other.dtype}"
                        )

                if first.dtype in (torch.float16, torch.bfloat16):
                    acc = first.to(torch.float32)
                    for r in range(1, self.world_size):
                        acc.add_(self._slots[r].to(torch.float32))
                    self._reduced = acc.to(first.dtype)
                else:
                    acc = first.clone(memory_format=torch.contiguous_format)
                    for r in range(1, self.world_size):
                        acc.add_(self._slots[r])
                    self._reduced = acc
                self._step_error = None
            except BaseException as exc:
                self._reduced = None
                self._step_error = exc

        self._reduce_barrier.wait()

        err = self._step_error
        out: torch.Tensor | None = None
        if err is None:
            reduced = self._reduced
            out = reduced.clone(memory_format=torch.contiguous_format)
            if out.device != x.device:
                out = out.to(x.device)

        self._exit_barrier.wait()

        if err is not None:
            raise err
        return out

    def shutdown(self) -> None:
        for barrier in (self._entry_barrier, self._reduce_barrier, self._exit_barrier):
            try:
                barrier.abort()
            except Exception:
                pass
        for idx in range(self.world_size):
            self._slots[idx] = None
        self._reduced = None
        self._step_error = None


def _build_comm_backend(devices: tuple[torch.device, ...], backend: str) -> TPCommBackend:
    if backend == "nccl":
        return TPNCCLComm(devices)
    if backend == "cuda_p2p":
        return TPP2PComm(devices)
    if backend == "cuda_host":
        return TPHostStagedComm(devices)
    if backend == "cpu_thread":
        return TPThreadCPUComm(devices)
    raise ValueError(f"Unknown TP comm backend: {backend!r}")


# ---------------------------------------------------------------------------
# TPGroup & Registry
# ---------------------------------------------------------------------------


class TPGroup:
    """Cached Tensor Parallel communication group bound to ``(devices, backend)``."""

    def __init__(
        self,
        group_id: int,
        devices: tuple[torch.device, ...],
        backend: str,
    ):
        self.group_id: int = int(group_id)
        self.devices: tuple[torch.device, ...] = tuple(_normalize_device(d) for d in devices)
        self.world_size: int = len(self.devices)
        self.backend: str = str(backend)
        self.comm: TPCommBackend = _build_comm_backend(self.devices, self.backend)
        self.supports_cudagraphs: bool = bool(self.comm.supports_cudagraphs)
        self._shutdown: bool = False

    @property
    def is_shutdown(self) -> bool:
        return self._shutdown

    def init_rank_on_thread(self, rank: int) -> None:
        if self._shutdown:
            raise RuntimeError(f"TPGroup {self.group_id} has been shut down.")
        self.comm.init_rank_on_thread(int(rank))

    def destroy_rank_on_thread(self, rank: int) -> None:
        self.comm.destroy_rank_on_thread(int(rank))

    def all_reduce_rank(
        self,
        x: torch.Tensor,
        rank: int,
        stream: Any = None,
    ) -> torch.Tensor:
        if self._shutdown:
            raise RuntimeError(f"TPGroup {self.group_id} has been shut down.")
        return self.comm.all_reduce_rank(x, int(rank), stream=stream)

    def broadcast_payload(self, payload: Any, src_rank: int = 0) -> list[Any]:
        """Replicate *payload* to every rank device, moving nested tensors non-blockingly.

        Returns a list of length ``world_size`` with isolated dict/list containers per
        rank and all non-tensor metadata preserved intact.
        """
        if not (0 <= src_rank < self.world_size):
            raise ValueError(f"Invalid src_rank {src_rank} for world_size={self.world_size}")
        src_dev = self.devices[src_rank]
        src_payload = _move_payload_recursive(payload, src_dev)
        out: list[Any] = [None] * self.world_size
        out[src_rank] = src_payload
        for r, dev in enumerate(self.devices):
            if r == src_rank:
                continue
            out[r] = _move_payload_recursive(src_payload, dev)
        return out

    def shutdown(self) -> None:
        if self._shutdown:
            return
        self._shutdown = True
        try:
            self.comm.shutdown()
        finally:
            cache_key = (self.devices, self.backend)
            with _REGISTRY_LOCK:
                if _TP_GROUPS.get(self.group_id) is self:
                    _TP_GROUPS.pop(self.group_id, None)
                if _TP_GROUP_CACHE.get(cache_key) is self:
                    _TP_GROUP_CACHE.pop(cache_key, None)


def create_tp_group(
    devices: list[torch.device],
    *,
    force_backend: str | None = None,
) -> TPGroup:
    """Create a dedicated, uncached ``TPGroup`` with a unique ``group_id``.

    Used by ``TPModelWrapper`` and ``TPTextEncoderWrapper`` so co-loaded DiT and TE
    wrappers own isolated communicators and ``stop_pool()`` on one wrapper never
    destroys active NCCL comms belonging to another wrapper.
    """
    global _NEXT_GROUP_ID
    norm_devices = tuple(_normalize_device(d) for d in devices)
    if not norm_devices:
        raise ValueError("devices must contain at least one torch.device")

    backend = select_comm_backend(list(norm_devices), force_backend=force_backend)
    with _REGISTRY_LOCK:
        gid = _NEXT_GROUP_ID
        _NEXT_GROUP_ID += 1
        group = TPGroup(gid, norm_devices, backend)
        _TP_GROUPS[gid] = group
        return group


def get_or_create_tp_group(
    devices: list[torch.device],
    *,
    force_backend: str | None = None,
) -> TPGroup:
    """Return a cached ``TPGroup`` for ``(tuple(devices), backend)``, creating if needed."""
    global _NEXT_GROUP_ID
    norm_devices = tuple(_normalize_device(d) for d in devices)
    if not norm_devices:
        raise ValueError("devices must contain at least one torch.device")

    backend = select_comm_backend(list(norm_devices), force_backend=force_backend)
    cache_key = (norm_devices, backend)

    with _REGISTRY_LOCK:
        existing = _TP_GROUP_CACHE.get(cache_key)
        if existing is not None and not existing.is_shutdown:
            return existing
        gid = _NEXT_GROUP_ID
        _NEXT_GROUP_ID += 1
        group = TPGroup(gid, norm_devices, backend)
        _TP_GROUPS[gid] = group
        _TP_GROUP_CACHE[cache_key] = group
        return group


def get_tp_group(group_id: int) -> TPGroup:
    """Look up an active ``TPGroup`` by its integer ``group_id``."""
    gid = int(group_id)
    with _REGISTRY_LOCK:
        group = _TP_GROUPS.get(gid)
    if group is None or group.is_shutdown:
        raise KeyError(f"Unknown or shut down TPGroup id: {gid}")
    return group


def shutdown_all_tp_groups() -> None:
    """Shut down all registered ``TPGroup`` instances and clear the global caches."""
    with _REGISTRY_LOCK:
        groups = list(_TP_GROUPS.values())
    for group in groups:
        group.shutdown()
    with _REGISTRY_LOCK:
        _TP_GROUPS.clear()
        _TP_GROUP_CACHE.clear()


# ---------------------------------------------------------------------------
# 3. Thread-Local Lockstep Context & Interrupt Safety
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def tp_lockstep_context(group: TPGroup, rank: int):
    """Bind thread-local ``(group, rank)`` and suppress mid-step interrupts.

    Nesting-safe via a per-thread depth counter/stack so inner contexts cleanly
    restore the enclosing ``(group, rank)`` and only clear lockstep on outermost exit.
    """
    from modules_forge import multigpu_prefetch
    from modules_forge.multigpu_prefetch import disable_malloc_graph_on_thread

    multigpu_prefetch.install()
    stack = getattr(_TP_THREAD_STATE, "context_stack", None)
    if stack is None:
        stack = []
        _TP_THREAD_STATE.context_stack = stack

    depth = int(getattr(_TP_THREAD_STATE, "lockstep_depth", 0))
    stack.append((group, int(rank)))
    _TP_THREAD_STATE.lockstep_depth = depth + 1
    _TP_THREAD_STATE.in_tp_lockstep = True
    try:
        with disable_malloc_graph_on_thread():
            yield (group, int(rank))
    finally:
        stack.pop()
        new_depth = max(0, int(getattr(_TP_THREAD_STATE, "lockstep_depth", 1)) - 1)
        _TP_THREAD_STATE.lockstep_depth = new_depth
        _TP_THREAD_STATE.in_tp_lockstep = new_depth > 0


def is_in_tp_lockstep() -> bool:
    """Return True if the calling thread is inside a TP lockstep forward step.

    Queried by ``comfy/ops.py:run_every_op`` to avoid raising
    ``InterruptProcessingException`` mid-collective (which would deadlock peers).
    """
    return int(getattr(_TP_THREAD_STATE, "lockstep_depth", 0)) > 0


def get_active_tp_context() -> tuple[TPGroup | None, int]:
    """Return the active ``(TPGroup, rank)`` for the calling thread, or ``(None, -1)``."""
    stack = getattr(_TP_THREAD_STATE, "context_stack", None)
    if stack:
        return stack[-1]
    return (None, -1)


# ---------------------------------------------------------------------------
# 4. Graph-Break-Free torch.compile Functional Custom Op
# ---------------------------------------------------------------------------


@torch.library.custom_op("reforge::tp_all_reduce", mutates_args=())
def _tp_all_reduce_op(x: torch.Tensor, group_id: int, rank: int) -> torch.Tensor:
    group = get_tp_group(group_id)
    return group.all_reduce_rank(x, rank)


@_tp_all_reduce_op.register_fake
def _tp_all_reduce_fake(x: torch.Tensor, group_id: int, rank: int) -> torch.Tensor:
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def tp_all_reduce(x: torch.Tensor, group_id: int, rank: int) -> torch.Tensor:
    """Functional out-of-place TP all-reduce (SUM) for both eager and ``torch.compile``."""
    return torch.ops.reforge.tp_all_reduce(x, int(group_id), int(rank))


__all__ = [
    "VALID_BACKENDS",
    "TPCommBackend",
    "TPNCCLComm",
    "TPP2PComm",
    "TPHostStagedComm",
    "TPThreadCPUComm",
    "TPGroup",
    "_TP_GROUPS",
    "nccl_available",
    "select_comm_backend",
    "compute_ring_chunks",
    "ring_all_reduce_steps",
    "ring_all_reduce_cpu",
    "create_tp_group",
    "get_or_create_tp_group",
    "get_tp_group",
    "shutdown_all_tp_groups",
    "tp_lockstep_context",
    "is_in_tp_lockstep",
    "get_active_tp_context",
    "tp_all_reduce",
]
