"""Lazy MultiGPU runtime hooks for ``comfy.model_prefetch``.

Installed lazily on MultiGPU activation (Tier 1 Virtual VRAM Pool, Tier 2 PP,
Tier 3 TP, CFG Split, TE sharding) so single-GPU runs execute verbatim upstream
``comfy.model_prefetch`` with zero lock or wrapper overhead.

Design invariants:
- ``comfy.model_prefetch.MALLOC_GRAPHS`` stays keyed by ``tid`` (int) for full
  compatibility with upstream ``prefetch_queue_pop`` and ``test_compile_malloc_graph.py``,
  while per-``(tid, device)`` graphs are tracked privately in ``_MALLOC_GRAPHS_BY_TID_DEV``.
- ``queue[0]`` stays a standard 2-tuple ``(offload_stream, (module, comfy_modules))``
  so upstream ``prefetch_queue_pop`` never sees a 3-tuple; active peer blocks are
  tracked privately in ``_ACTIVE_PEER_BLOCKS_BY_QID``.
- Hybrid DynamicVRAM + Tier 1 ``PeerPrefetchRing`` fires N+1 peer lookahead BEFORE
  delegating to upstream ``prefetch_queue_pop``, so lookahead runs outside CUDA graph
  capture AND still fires on ``graph_hit == True``.
- All ``malloc_graph_*`` / ``prefetch_queue_pop`` wrappers check
  ``torch.compiler.is_compiling()`` first and mark ``_reforge_eager_allocations = True``
  for order-independence with ``torch_compile.install_malloc_graph_guard()``.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import sys
import threading
from typing import Any

import torch

_mm = None
mp = None


def _ensure_comfy_modules():
    global _mm, mp
    if mp is None or _mm is None:
        import comfy.model_management as mm_mod
        import comfy.model_prefetch as mp_mod

        _mm = mm_mod
        mp = mp_mod
    return _mm, mp

_INSTALL_LOCK = threading.Lock()
_INSTALLED = False

_PREFETCH_QUEUES_BY_THREAD: dict[int, list] = {}
_PREFETCH_QUEUE_PEER_RINGS: dict[int, tuple[Any, bool]] = {}
_ACTIVE_PEER_BLOCKS_BY_QID: dict[int, list] = {}
_PREFETCH_QUEUES_LOCK = threading.Lock()

_MALLOC_GRAPHS_BY_TID_DEV: dict[tuple[int, Any], Any] = {}
_ACTIVE_MALLOC_GRAPH_DEVICES: dict[int, list] = {}
_MALLOC_GRAPH_LOCK = threading.RLock()
_MALLOC_GRAPH_TLS = threading.local()

_orig_malloc_graph_enabled = None
_orig_malloc_graph_begin = None
_orig_malloc_graph_end = None
_orig_cleanup_malloc_graph = None
_orig_pause_malloc_graph = None
_orig_malloc_graph_scope = None
_orig_malloc_graph_recording = None
_orig_make_prefetch_queue = None
_orig_prefetch_queue_pop = None
_orig_cleanup_prefetch_queues = None


def _normalize_device(device: Any) -> Any:
    if device is None or isinstance(device, torch.device):
        return device
    if isinstance(device, str):
        return torch.device(device)
    return device


def _synchronize_device(device: Any) -> None:
    mm_mod, _ = _ensure_comfy_modules()
    if device is not None and mm_mod.is_device_cuda(device):
        torch.cuda.synchronize(device)
    else:
        mm_mod.synchronize()


def _extract_peer_blocks(entry: Any, peer_ring: Any) -> list:
    if entry is None or peer_ring is None:
        return []
    roots = entry if isinstance(entry, (list, tuple)) else (entry,)
    return [r for r in roots if r is not None and peer_ring.is_peer_block(r)]


def _get_malloc_graph(device: Any = None, thread_id: int | None = None) -> Any:
    if thread_id is None:
        thread_id = threading.get_ident()
    with _MALLOC_GRAPH_LOCK:
        if device is None:
            stack = _ACTIVE_MALLOC_GRAPH_DEVICES.get(thread_id)
            if stack:
                graph = _MALLOC_GRAPHS_BY_TID_DEV.get((thread_id, stack[-1]))
                if graph is not None:
                    return graph
            for (tid, _dev), graph in _MALLOC_GRAPHS_BY_TID_DEV.items():
                if tid == thread_id and getattr(graph, "_comfy_active", False):
                    return graph
            return mp.MALLOC_GRAPHS.get(thread_id)
        norm_dev = _normalize_device(device)
        graph = _MALLOC_GRAPHS_BY_TID_DEV.get((thread_id, norm_dev))
        if graph is not None:
            return graph
        fallback = mp.MALLOC_GRAPHS.get(thread_id)
        if fallback is not None and getattr(fallback, "_comfy_device", None) in (None, norm_dev):
            return fallback
        return None


@contextlib.contextmanager
def _mirror_malloc_graph_for_device(device: Any):
    """Ensure ``mp.MALLOC_GRAPHS[tid]`` reflects ``(tid, device)`` during upstream calls."""
    tid = threading.get_ident()
    need_restore = False
    prev = None
    with _MALLOC_GRAPH_LOCK:
        target = _MALLOC_GRAPHS_BY_TID_DEV.get((tid, device))
        if target is None:
            has_other_dev = any(t == tid for t, _ in _MALLOC_GRAPHS_BY_TID_DEV)
            if has_other_dev:
                prev = mp.MALLOC_GRAPHS.pop(tid, None)
                need_restore = True
        else:
            prev = mp.MALLOC_GRAPHS.get(tid)
            if prev is not target:
                mp.MALLOC_GRAPHS[tid] = target
                need_restore = True
    if not need_restore:
        yield
        return
    try:
        yield
    finally:
        with _MALLOC_GRAPH_LOCK:
            if prev is None:
                mp.MALLOC_GRAPHS.pop(tid, None)
            else:
                mp.MALLOC_GRAPHS[tid] = prev


@contextlib.contextmanager
def _cuda_device_ctx_if_needed(device: Any, enable_graph: bool):
    """Switch active CUDA device when capturing graphs on a non-current GPU so sync targets it."""
    if (
        enable_graph
        and device is not None
        and getattr(device, "type", None) == "cuda"
        and torch.cuda.is_initialized()
        and torch.cuda.is_available()
    ):
        dev_idx = device.index
        if dev_idx is not None and dev_idx != torch.cuda.current_device():
            mm_mod, _ = _ensure_comfy_modules()
            with mm_mod.cuda_device_context(device):
                yield
            return
    yield


@contextlib.contextmanager
def disable_malloc_graph_on_thread():
    """Disable comfy_aimdo malloc_graph recording on the calling multi-GPU worker thread."""
    install()
    prev = bool(getattr(_MALLOC_GRAPH_TLS, "disabled", False))
    _MALLOC_GRAPH_TLS.disabled = True
    try:
        yield
    finally:
        _MALLOC_GRAPH_TLS.disabled = prev


def get_prefetch_queues(thread_id: int | None = None) -> list:
    """Return a snapshot of active prefetch queues belonging to *thread_id* (default: current thread)."""
    if thread_id is None:
        thread_id = threading.get_ident()
    with _PREFETCH_QUEUES_LOCK:
        queues = _PREFETCH_QUEUES_BY_THREAD.get(thread_id)
        if queues is not None:
            return list(queues)
        if not _INSTALLED and thread_id == threading.main_thread().ident:
            mp_mod = sys.modules.get("comfy.model_prefetch")
            if mp_mod is not None:
                return list(mp_mod.PREFETCH_QUEUES)
        return []


class _PauseMallocGraph:
    def __init__(self, sync: bool = False, device: Any = None):
        self.sync = sync
        self.device = _normalize_device(device)
        self._graph = None

    def __enter__(self):
        graph = _get_malloc_graph(self.device)
        self._graph = graph
        if graph is not None and getattr(graph, "_comfy_active", False):
            graph.pause(sync=self.sync)

    def __exit__(self, *args):
        graph = self._graph if self._graph is not None else _get_malloc_graph(self.device)
        self._graph = None
        if graph is not None and getattr(graph, "_comfy_active", False):
            graph.resume(sync=self.sync)


class _MallocGraphScope:
    def __init__(self, device: Any):
        self.device = _normalize_device(device)

    def __enter__(self):
        mp.malloc_graph_begin(self.device)

    def __exit__(self, exc_type, *args):
        if exc_type is None:
            mp.malloc_graph_end(self.device)
        else:
            mp.cleanup_malloc_graph(self.device)


def _mg_malloc_graph_enabled(device: Any) -> bool:
    if torch.compiler.is_compiling():
        return False
    if getattr(_MALLOC_GRAPH_TLS, "disabled", False):
        return False
    tp_comm_mod = sys.modules.get("modules_forge.tp_comm")
    if tp_comm_mod is not None and tp_comm_mod.is_in_tp_lockstep():
        return False
    return _orig_malloc_graph_enabled(device)


_mg_malloc_graph_enabled._reforge_eager_allocations = True


def _mg_pause_malloc_graph(sync: bool = False, device: Any = None) -> _PauseMallocGraph:
    return _PauseMallocGraph(sync, device=device)


def _mg_malloc_graph_scope(device: Any) -> _MallocGraphScope:
    return _MallocGraphScope(device)


def _mg_malloc_graph_recording(device: Any = None) -> bool:
    tid = threading.get_ident()
    with _MALLOC_GRAPH_LOCK:
        if device is not None:
            norm_dev = _normalize_device(device)
            if (tid, norm_dev) in _MALLOC_GRAPHS_BY_TID_DEV:
                return True
            fallback = mp.MALLOC_GRAPHS.get(tid)
            return fallback is not None and getattr(fallback, "_comfy_device", None) in (None, norm_dev)
        return any(t == tid for t, _ in _MALLOC_GRAPHS_BY_TID_DEV) or (tid in mp.MALLOC_GRAPHS)


def _mg_malloc_graph_begin(device: Any) -> None:
    if torch.compiler.is_compiling():
        return
    device = _normalize_device(device)
    if not mp.malloc_graph_enabled(device):
        return
    tid = threading.get_ident()
    key = (tid, device)
    with _MALLOC_GRAPH_LOCK:
        existing = _MALLOC_GRAPHS_BY_TID_DEV.get(key)
        prev_mirror = mp.MALLOC_GRAPHS.get(tid)
        if existing is not None:
            mp.MALLOC_GRAPHS[tid] = existing
        else:
            mp.MALLOC_GRAPHS.pop(tid, None)
    try:
        _orig_malloc_graph_begin(device)
    except BaseException:
        with _MALLOC_GRAPH_LOCK:
            if tid not in mp.MALLOC_GRAPHS and prev_mirror is not None:
                mp.MALLOC_GRAPHS[tid] = prev_mirror
        raise
    with _MALLOC_GRAPH_LOCK:
        graph = mp.MALLOC_GRAPHS.get(tid)
        if graph is not None:
            graph._comfy_device = device
            _MALLOC_GRAPHS_BY_TID_DEV[key] = graph
            _ACTIVE_MALLOC_GRAPH_DEVICES.setdefault(tid, []).append(device)
        elif prev_mirror is not None:
            mp.MALLOC_GRAPHS[tid] = prev_mirror


_mg_malloc_graph_begin._reforge_eager_allocations = True


def _mg_malloc_graph_end(device: Any = None) -> None:
    if torch.compiler.is_compiling():
        return
    tid = threading.get_ident()
    with _MALLOC_GRAPH_LOCK:
        stack = _ACTIVE_MALLOC_GRAPH_DEVICES.get(tid)
        if device is None:
            target_device = stack.pop() if stack else None
            if stack is not None and not stack:
                _ACTIVE_MALLOC_GRAPH_DEVICES.pop(tid, None)
        else:
            target_device = _normalize_device(device)
            if stack:
                for idx in range(len(stack) - 1, -1, -1):
                    if stack[idx] == target_device:
                        stack.pop(idx)
                        break
                if not stack:
                    _ACTIVE_MALLOC_GRAPH_DEVICES.pop(tid, None)
        still_active = bool(stack and target_device is not None and target_device in stack)
        graph = _MALLOC_GRAPHS_BY_TID_DEV.get((tid, target_device)) if target_device is not None else None
        if graph is None and device is None:
            for (t, _dev), g in _MALLOC_GRAPHS_BY_TID_DEV.items():
                if t == tid and getattr(g, "_comfy_active", False):
                    graph = g
                    break
        if graph is None and device is None:
            # Preserve direct MALLOC_GRAPHS[tid] injection (e.g. test_compile_malloc_graph.py).
            graph = mp.MALLOC_GRAPHS.get(tid)
        if graph is not None:
            mp.MALLOC_GRAPHS[tid] = graph
    if graph is not None and getattr(graph, "_comfy_active", False):
        _orig_malloc_graph_end()
        with _MALLOC_GRAPH_LOCK:
            if still_active:
                graph._comfy_active = True
            rem_stack = _ACTIVE_MALLOC_GRAPH_DEVICES.get(tid)
            if rem_stack:
                top_graph = _MALLOC_GRAPHS_BY_TID_DEV.get((tid, rem_stack[-1]))
                if top_graph is not None:
                    mp.MALLOC_GRAPHS[tid] = top_graph


_mg_malloc_graph_end._reforge_eager_allocations = True


def _mg_cleanup_malloc_graph(device: Any = None, all_threads: bool = False) -> None:
    tid = threading.get_ident()
    to_cleanup: list[tuple[Any, Any]] = []
    seen_graph_ids: set[int] = set()

    def _enqueue(dev_val: Any, g_obj: Any) -> None:
        if g_obj is None or id(g_obj) in seen_graph_ids:
            return
        seen_graph_ids.add(id(g_obj))
        to_cleanup.append((dev_val, g_obj))

    def _refresh_tid_mirror(t_id: int) -> None:
        stack = _ACTIVE_MALLOC_GRAPH_DEVICES.get(t_id)
        if stack:
            top_g = _MALLOC_GRAPHS_BY_TID_DEV.get((t_id, stack[-1]))
            if top_g is not None:
                mp.MALLOC_GRAPHS[t_id] = top_g
                return
        for (kt, _kd), kg in _MALLOC_GRAPHS_BY_TID_DEV.items():
            if kt == t_id:
                mp.MALLOC_GRAPHS[t_id] = kg
                return
        mp.MALLOC_GRAPHS.pop(t_id, None)

    with _MALLOC_GRAPH_LOCK:
        if all_threads:
            if device is None:
                for (t_id, dev), graph in list(_MALLOC_GRAPHS_BY_TID_DEV.items()):
                    _MALLOC_GRAPHS_BY_TID_DEV.pop((t_id, dev), None)
                    _enqueue(dev, graph)
                for t_id, graph in list(mp.MALLOC_GRAPHS.items()):
                    mp.MALLOC_GRAPHS.pop(t_id, None)
                    _enqueue(getattr(graph, "_comfy_device", None), graph)
                _ACTIVE_MALLOC_GRAPH_DEVICES.clear()
            else:
                target_device = _normalize_device(device)
                affected_tids: set[int] = set()
                for (t_id, dev), graph in list(_MALLOC_GRAPHS_BY_TID_DEV.items()):
                    if dev == target_device:
                        _MALLOC_GRAPHS_BY_TID_DEV.pop((t_id, dev), None)
                        affected_tids.add(t_id)
                        _enqueue(dev, graph)
                for t_id, graph in list(mp.MALLOC_GRAPHS.items()):
                    if id(graph) in seen_graph_ids or getattr(graph, "_comfy_device", None) == target_device:
                        mp.MALLOC_GRAPHS.pop(t_id, None)
                        affected_tids.add(t_id)
                        _enqueue(getattr(graph, "_comfy_device", target_device), graph)
                for t_id in list(_ACTIVE_MALLOC_GRAPH_DEVICES.keys()):
                    stack = [d for d in _ACTIVE_MALLOC_GRAPH_DEVICES[t_id] if d != target_device]
                    if stack:
                        _ACTIVE_MALLOC_GRAPH_DEVICES[t_id] = stack
                    else:
                        _ACTIVE_MALLOC_GRAPH_DEVICES.pop(t_id, None)
                for t_id in affected_tids:
                    _refresh_tid_mirror(t_id)
        elif device is not None:
            target_device = _normalize_device(device)
            graph = _MALLOC_GRAPHS_BY_TID_DEV.pop((tid, target_device), None)
            if graph is not None:
                _enqueue(target_device, graph)
            mirror_g = mp.MALLOC_GRAPHS.get(tid)
            if mirror_g is not None and (
                id(mirror_g) in seen_graph_ids or getattr(mirror_g, "_comfy_device", None) == target_device
            ):
                mp.MALLOC_GRAPHS.pop(tid, None)
                _enqueue(getattr(mirror_g, "_comfy_device", target_device), mirror_g)
            stack = _ACTIVE_MALLOC_GRAPH_DEVICES.get(tid)
            if stack:
                stack = [d for d in stack if d != target_device]
                if stack:
                    _ACTIVE_MALLOC_GRAPH_DEVICES[tid] = stack
                else:
                    _ACTIVE_MALLOC_GRAPH_DEVICES.pop(tid, None)
            _refresh_tid_mirror(tid)
        else:
            for (t_id, dev), graph in list(_MALLOC_GRAPHS_BY_TID_DEV.items()):
                if t_id == tid:
                    _MALLOC_GRAPHS_BY_TID_DEV.pop((t_id, dev), None)
                    _enqueue(dev, graph)
            mirror_g = mp.MALLOC_GRAPHS.pop(tid, None)
            if mirror_g is not None:
                _enqueue(getattr(mirror_g, "_comfy_device", None), mirror_g)
            _ACTIVE_MALLOC_GRAPH_DEVICES.pop(tid, None)

    for graph_device, graph in to_cleanup:
        if getattr(graph, "_comfy_active", False):
            graph.abort()
            graph._comfy_active = False
        else:
            _synchronize_device(graph_device)
        for module in getattr(graph, "_comfy_cuda_graph_modules", ()):
            mp._drop_graph(module)
        with _MALLOC_GRAPH_LOCK:
            mp.MALLOC_GRAPH_ROGUES += graph.rogue_count
        del graph


def _mg_make_prefetch_queue(queue: Any, device: Any, transformer_options: Any):
    peer_ring = transformer_options.get("prefetch_peer_pool", None) if isinstance(transformer_options, dict) else None
    use_vbar = bool(transformer_options.get("prefetch_dynamic_vbars", False)) if isinstance(transformer_options, dict) else False
    vbar_ready = (
        use_vbar
        and _mm.NUM_STREAMS != 0
        and not _mm.is_device_cpu(device)
        and _mm.device_supports_non_blocking(device)
    )
    if not vbar_ready and peer_ring is None:
        return None

    q = [None] + list(queue) + [None]
    tid = threading.get_ident()
    with _PREFETCH_QUEUES_LOCK:
        _PREFETCH_QUEUES_BY_THREAD.setdefault(tid, []).append(q)
        if tid == threading.main_thread().ident:
            mp.PREFETCH_QUEUES.append(q)
        if peer_ring is not None:
            _PREFETCH_QUEUE_PEER_RINGS[id(q)] = (peer_ring, vbar_ready)
    return q


def _mg_cleanup_prefetch_queues(all_threads: bool = False) -> None:
    tid = threading.get_ident()
    is_main = tid == threading.main_thread().ident
    peer_info_by_qid: dict[int, tuple[Any, bool]] = {}
    active_peer_by_qid: dict[int, list] = {}

    with _PREFETCH_QUEUES_LOCK:
        if all_threads:
            queues: list = []
            for qlist in _PREFETCH_QUEUES_BY_THREAD.values():
                queues.extend(qlist)
            _PREFETCH_QUEUES_BY_THREAD.clear()
            seen_ids = {id(q) for q in queues}
            for q in mp.PREFETCH_QUEUES:
                if id(q) not in seen_ids:
                    queues.append(q)
            mp.PREFETCH_QUEUES.clear()
            peer_info_by_qid = dict(_PREFETCH_QUEUE_PEER_RINGS)
            _PREFETCH_QUEUE_PEER_RINGS.clear()
            active_peer_by_qid = dict(_ACTIVE_PEER_BLOCKS_BY_QID)
            _ACTIVE_PEER_BLOCKS_BY_QID.clear()
            no_other_queues = True
        else:
            queues = _PREFETCH_QUEUES_BY_THREAD.pop(tid, [])
            if is_main:
                seen_ids = {id(q) for q in queues}
                for q in mp.PREFETCH_QUEUES:
                    if id(q) not in seen_ids:
                        queues.append(q)
                mp.PREFETCH_QUEUES.clear()
            for q in queues:
                qid = id(q)
                info = _PREFETCH_QUEUE_PEER_RINGS.pop(qid, None)
                if info is not None:
                    peer_info_by_qid[qid] = info
                active = _ACTIVE_PEER_BLOCKS_BY_QID.pop(qid, None)
                if active:
                    active_peer_by_qid[qid] = active
            no_other_queues = not _PREFETCH_QUEUES_BY_THREAD

    first_error = None
    try:
        mp.cleanup_malloc_graph(all_threads=all_threads)
    except Exception as e:
        first_error = e

    for q in queues:
        qid = id(q)
        head = q[0] if q else None
        if isinstance(head, tuple) and len(head) == 2 and isinstance(head[1], tuple):
            prefetched_module, comfy_modules = head[1][:2]
            if comfy_modules is not None:
                try:
                    mp.cleanup_prefetched_modules(prefetched_module, comfy_modules)
                except Exception as e:
                    if first_error is None:
                        first_error = e
        peer_info = peer_info_by_qid.get(qid)
        peer_ring = peer_info[0] if peer_info is not None else None
        active_peer_blocks = active_peer_by_qid.get(qid)
        if active_peer_blocks and peer_ring is not None:
            blocks_to_exit = list(active_peer_blocks)
            active_peer_blocks.clear()
            for pb in blocks_to_exit:
                try:
                    peer_ring.exit_block(pb)
                except Exception as e:
                    if first_error is None:
                        first_error = e

    if no_other_queues:
        try:
            _mm.cleanup_vbar_casts()
        except Exception as e:
            if first_error is None:
                first_error = e
        mp.GRAPH_WARMED_MODULES.clear()
        with _MALLOC_GRAPH_LOCK:
            if mp.MALLOC_GRAPH_USED:
                logging.info(
                    "Comfy model compiler graph breaks: %d, rogues: %d",
                    mp.MALLOC_GRAPH_BREAKS,
                    mp.MALLOC_GRAPH_ROGUES,
                )
            mp.MALLOC_GRAPH_BREAKS = 0
            mp.MALLOC_GRAPH_ROGUES = 0
            mp.MALLOC_GRAPH_USED = False

    if first_error is not None:
        raise first_error


def _mg_prefetch_queue_pop(
    queue,
    device,
    module,
    dtype=None,
    core=None,
    enable_graph=False,
    generator=None,
    malloc_scope=None,
    malloc_close_scope=False,
):
    if torch.compiler.is_compiling():
        if core is not None:
            core()
        return

    device = _normalize_device(device)
    if queue is None:
        with _mirror_malloc_graph_for_device(device):
            return _orig_prefetch_queue_pop(
                queue,
                device,
                module,
                dtype=dtype,
                core=core,
                enable_graph=enable_graph,
                generator=generator,
                malloc_scope=malloc_scope,
                malloc_close_scope=malloc_close_scope,
            )

    qid = id(queue)
    with _PREFETCH_QUEUES_LOCK:
        peer_info = _PREFETCH_QUEUE_PEER_RINGS.get(qid)

    # Non-peer queue (e.g. CFG split or DynamicVRAM without Tier 1 pool).
    if peer_info is None:
        with _mirror_malloc_graph_for_device(device), _cuda_device_ctx_if_needed(device, bool(enable_graph)):
            return _orig_prefetch_queue_pop(
                queue,
                device,
                module,
                dtype=dtype,
                core=core,
                enable_graph=enable_graph,
                generator=generator,
                malloc_scope=malloc_scope,
                malloc_close_scope=malloc_close_scope,
            )

    peer_ring, vbar_ready = peer_info
    prefetch = queue[1]
    next_prefetch = queue[2] if len(queue) > 2 else None
    cur_peer_blocks = _extract_peer_blocks(prefetch, peer_ring)
    next_peer_blocks = _extract_peer_blocks(next_prefetch, peer_ring)

    # Exit any peer blocks left active by a previous core=None iteration.
    with _PREFETCH_QUEUES_LOCK:
        prev_peer_blocks = _ACTIVE_PEER_BLOCKS_BY_QID.pop(qid, None)
    if prev_peer_blocks:
        blocks_to_exit = list(prev_peer_blocks)
        prev_peer_blocks.clear()
        for pb in blocks_to_exit:
            peer_ring.exit_block(pb)

    # Pure peer-only queue (classic patcher or CPU): drive PeerPrefetchRing directly without VBAR.
    if not vbar_ready:
        malloc_graph = _get_malloc_graph(device)
        if malloc_graph is not None and not getattr(malloc_graph, "_comfy_active", False):
            malloc_graph = None
        if malloc_graph is not None and malloc_scope is not None:
            if malloc_close_scope and module is not None and malloc_graph.iterate(None):
                mp._malloc_graph_break()
            if malloc_graph.iterate(malloc_scope if module is not None else None):
                mp._malloc_graph_break()

        queue.pop(0)
        entered_peer_blocks: list = []
        if prefetch is not None:
            queue[0] = (None, (module, None))
            if cur_peer_blocks:
                with _PREFETCH_QUEUES_LOCK:
                    _ACTIVE_PEER_BLOCKS_BY_QID[qid] = entered_peer_blocks
                next_peer = next_peer_blocks[0] if next_peer_blocks else None
                for idx, pb in enumerate(cur_peer_blocks):
                    nb = cur_peer_blocks[idx + 1] if idx + 1 < len(cur_peer_blocks) else next_peer
                    peer_ring.enter_block(pb, next_block=nb)
                    entered_peer_blocks.append(pb)
            elif next_peer_blocks and callable(getattr(peer_ring, "prefetch_block", None)):
                peer_ring.prefetch_block(next_peer_blocks[0])
        else:
            with _PREFETCH_QUEUES_LOCK:
                _PREFETCH_QUEUE_PEER_RINGS.pop(qid, None)
                _ACTIVE_PEER_BLOCKS_BY_QID.pop(qid, None)

        if core is not None:
            try:
                return core()
            finally:
                if entered_peer_blocks:
                    with _PREFETCH_QUEUES_LOCK:
                        _ACTIVE_PEER_BLOCKS_BY_QID.pop(qid, None)
                    blocks_to_exit = list(entered_peer_blocks)
                    entered_peer_blocks.clear()
                    for pb in blocks_to_exit:
                        peer_ring.exit_block(pb)
        return

    # Hybrid VBAR + Peer queue (DynamicVRAM + Tier 1): delegate VBAR & CUDA graphs to upstream.
    if prefetch is None:
        with _PREFETCH_QUEUES_LOCK:
            _PREFETCH_QUEUE_PEER_RINGS.pop(qid, None)
            _ACTIVE_PEER_BLOCKS_BY_QID.pop(qid, None)
        with _mirror_malloc_graph_for_device(device):
            return _orig_prefetch_queue_pop(
                queue,
                device,
                module,
                dtype=dtype,
                core=core,
                enable_graph=False,
                generator=generator,
                malloc_scope=malloc_scope,
                malloc_close_scope=malloc_close_scope,
            )

    if not cur_peer_blocks:
        # Resident VBAR block: kick off N+1 peer lookahead BEFORE upstream prefetch_queue_pop
        # so it executes outside CUDA graph capture AND still fires on graph_hit == True.
        if next_peer_blocks and callable(getattr(peer_ring, "prefetch_block", None)):
            peer_ring.prefetch_block(next_peer_blocks[0])
        with _mirror_malloc_graph_for_device(device), _cuda_device_ctx_if_needed(device, bool(enable_graph)):
            return _orig_prefetch_queue_pop(
                queue,
                device,
                module,
                dtype=dtype,
                core=core,
                enable_graph=enable_graph,
                generator=generator,
                malloc_scope=malloc_scope,
                malloc_close_scope=malloc_close_scope,
            )

    # Peer (or mixed VBAR+Peer) block in a hybrid queue: disable CUDA graphs on this block.
    next_peer = next_peer_blocks[0] if next_peer_blocks else None
    if core is not None:
        def _peer_core():
            entered_peer_blocks: list = []
            with _PREFETCH_QUEUES_LOCK:
                _ACTIVE_PEER_BLOCKS_BY_QID[qid] = entered_peer_blocks
            try:
                for idx, pb in enumerate(cur_peer_blocks):
                    nb = cur_peer_blocks[idx + 1] if idx + 1 < len(cur_peer_blocks) else next_peer
                    peer_ring.enter_block(pb, next_block=nb)
                    entered_peer_blocks.append(pb)
                return core()
            finally:
                with _PREFETCH_QUEUES_LOCK:
                    _ACTIVE_PEER_BLOCKS_BY_QID.pop(qid, None)
                blocks_to_exit = list(entered_peer_blocks)
                entered_peer_blocks.clear()
                for pb in blocks_to_exit:
                    peer_ring.exit_block(pb)

        with _mirror_malloc_graph_for_device(device):
            return _orig_prefetch_queue_pop(
                queue,
                device,
                module,
                dtype=dtype,
                core=_peer_core,
                enable_graph=False,
                generator=generator,
                malloc_scope=malloc_scope,
                malloc_close_scope=malloc_close_scope,
            )

    with _mirror_malloc_graph_for_device(device):
        _orig_prefetch_queue_pop(
            queue,
            device,
            module,
            dtype=dtype,
            core=None,
            enable_graph=False,
            generator=generator,
            malloc_scope=malloc_scope,
            malloc_close_scope=malloc_close_scope,
        )

    entered_peer_blocks = []
    with _PREFETCH_QUEUES_LOCK:
        _ACTIVE_PEER_BLOCKS_BY_QID[qid] = entered_peer_blocks
    for idx, pb in enumerate(cur_peer_blocks):
        nb = cur_peer_blocks[idx + 1] if idx + 1 < len(cur_peer_blocks) else next_peer
        peer_ring.enter_block(pb, next_block=nb)
        entered_peer_blocks.append(pb)


_mg_prefetch_queue_pop._reforge_eager_allocations = True


def install() -> None:
    """Idempotently install MultiGPU runtime hooks onto ``comfy.model_prefetch``."""
    global _INSTALLED
    global _orig_malloc_graph_enabled
    global _orig_malloc_graph_begin
    global _orig_malloc_graph_end
    global _orig_cleanup_malloc_graph
    global _orig_pause_malloc_graph
    global _orig_malloc_graph_scope
    global _orig_malloc_graph_recording
    global _orig_make_prefetch_queue
    global _orig_prefetch_queue_pop
    global _orig_cleanup_prefetch_queues

    if _INSTALLED:
        return
    with _INSTALL_LOCK:
        if _INSTALLED:
            return
        _ensure_comfy_modules()
        _orig_malloc_graph_enabled = mp.malloc_graph_enabled
        _orig_malloc_graph_begin = mp.malloc_graph_begin
        _orig_malloc_graph_end = mp.malloc_graph_end
        _orig_cleanup_malloc_graph = mp.cleanup_malloc_graph
        _orig_pause_malloc_graph = mp.pause_malloc_graph
        _orig_malloc_graph_scope = mp.malloc_graph_scope
        _orig_malloc_graph_recording = mp.malloc_graph_recording
        _orig_make_prefetch_queue = mp.make_prefetch_queue
        _orig_prefetch_queue_pop = mp.prefetch_queue_pop
        _orig_cleanup_prefetch_queues = mp.cleanup_prefetch_queues

        mp.malloc_graph_enabled = functools.wraps(_orig_malloc_graph_enabled)(_mg_malloc_graph_enabled)
        mp.malloc_graph_enabled._reforge_eager_allocations = True
        mp.malloc_graph_begin = functools.wraps(_orig_malloc_graph_begin)(_mg_malloc_graph_begin)
        mp.malloc_graph_begin._reforge_eager_allocations = True
        mp.malloc_graph_end = functools.wraps(_orig_malloc_graph_end)(_mg_malloc_graph_end)
        mp.malloc_graph_end._reforge_eager_allocations = True
        mp.cleanup_malloc_graph = functools.wraps(_orig_cleanup_malloc_graph)(_mg_cleanup_malloc_graph)
        mp.pause_malloc_graph = functools.wraps(_orig_pause_malloc_graph)(_mg_pause_malloc_graph)
        mp.malloc_graph_scope = functools.wraps(_orig_malloc_graph_scope)(_mg_malloc_graph_scope)
        mp.malloc_graph_recording = functools.wraps(_orig_malloc_graph_recording)(_mg_malloc_graph_recording)
        mp.make_prefetch_queue = functools.wraps(_orig_make_prefetch_queue)(_mg_make_prefetch_queue)
        mp.prefetch_queue_pop = functools.wraps(_orig_prefetch_queue_pop)(_mg_prefetch_queue_pop)
        mp.prefetch_queue_pop._reforge_eager_allocations = True
        mp.cleanup_prefetch_queues = functools.wraps(_orig_cleanup_prefetch_queues)(_mg_cleanup_prefetch_queues)

        mp.disable_malloc_graph_on_thread = disable_malloc_graph_on_thread
        mp.get_prefetch_queues = get_prefetch_queues
        _INSTALLED = True


__all__ = [
    "install",
    "disable_malloc_graph_on_thread",
    "get_prefetch_queues",
]
