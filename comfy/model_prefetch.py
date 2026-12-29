import contextlib
import logging
import sys
import threading
import warnings
import weakref

import comfy_kitchen as ck
import torch

import comfy_aimdo.malloc_graph
import comfy_aimdo.model_vbar
import comfy_aimdo.torch
from comfy.cli_args import args, PerformanceFeature
import comfy.memory_management
import comfy.model_management
import comfy.ops
from comfy.quant_ops import QuantizedTensor

PREFETCH_QUEUES = []
_PREFETCH_QUEUES_BY_THREAD = {}
_PREFETCH_QUEUE_PEER_RINGS = {}
_PREFETCH_QUEUES_LOCK = threading.Lock()
GRAPH_WARMED_MODULES = weakref.WeakSet()
GRAPH_CAPTURE_STREAMS = {}
MALLOC_GRAPHS = {}
_ACTIVE_MALLOC_GRAPH_DEVICES = {}
_MALLOC_GRAPH_LOCK = threading.RLock()
_MALLOC_GRAPH_TLS = threading.local()
MALLOC_GRAPH_BREAKS = 0
MALLOC_GRAPH_ROGUES = 0
MALLOC_GRAPH_USED = False
DIFFUSION_GRAPHS_WARNED = False


def _normalize_device(device):
    if device is None or isinstance(device, torch.device):
        return device
    if isinstance(device, str):
        return torch.device(device)
    return device


def _synchronize_device(device):
    if device is not None and comfy.model_management.is_device_cuda(device):
        torch.cuda.synchronize(device)
    else:
        comfy.model_management.synchronize()


def _current_malloc_graph_device(thread_id):
    with _MALLOC_GRAPH_LOCK:
        stack = _ACTIVE_MALLOC_GRAPH_DEVICES.get(thread_id)
        if stack:
            return stack[-1]
        return None


def _get_malloc_graph(device=None, thread_id=None):
    if thread_id is None:
        thread_id = threading.get_ident()
    with _MALLOC_GRAPH_LOCK:
        if device is None:
            stack = _ACTIVE_MALLOC_GRAPH_DEVICES.get(thread_id)
            if stack:
                return MALLOC_GRAPHS.get((thread_id, stack[-1]))
            for (tid, _dev), graph in MALLOC_GRAPHS.items():
                if tid == thread_id and getattr(graph, "_comfy_active", False):
                    return graph
            return None
        return MALLOC_GRAPHS.get((thread_id, _normalize_device(device)))


def get_prefetch_queues(thread_id=None):
    if thread_id is None:
        thread_id = threading.get_ident()
    with _PREFETCH_QUEUES_LOCK:
        return list(_PREFETCH_QUEUES_BY_THREAD.get(thread_id, ()))


def _malloc_graph_break():
    global MALLOC_GRAPH_BREAKS
    with _MALLOC_GRAPH_LOCK:
        MALLOC_GRAPH_BREAKS += 1
    logging.debug("Comfy model compiler graph break")

@contextlib.contextmanager
def disable_malloc_graph_on_thread():
    """Disable comfy_aimdo malloc_graph recording on the calling multi-GPU worker thread."""
    prev = bool(getattr(_MALLOC_GRAPH_TLS, "disabled", False))
    _MALLOC_GRAPH_TLS.disabled = True
    try:
        yield
    finally:
        _MALLOC_GRAPH_TLS.disabled = prev


def malloc_graph_enabled(device):
    if torch.compiler.is_compiling():
        return False
    if getattr(_MALLOC_GRAPH_TLS, "disabled", False):
        return False
    tp_comm_mod = sys.modules.get("modules_forge.tp_comm")
    if tp_comm_mod is not None and tp_comm_mod.is_in_tp_lockstep():
        return False
    return not args.disable_comfy_compiler and comfy.memory_management.aimdo_enabled and comfy.model_management.is_device_cuda(device)

def diffusion_graphs_enabled():
    global DIFFUSION_GRAPHS_WARNED
    if PerformanceFeature.DiffusionGraphs not in args.fast:
        return False
    # Block graphs replay into inputs that are reallocated every step. Only cudaMallocAsync routes
    # those allocations through the allocation graph that keeps their addresses stable.
    try:
        backend = torch.cuda.get_allocator_backend()
    except Exception:
        backend = None
    if backend == "cudaMallocAsync":
        return True
    if not DIFFUSION_GRAPHS_WARNED:
        DIFFUSION_GRAPHS_WARNED = True
        logging.warning("--fast diffusion_graphs requires the cudaMallocAsync allocator (--cuda-malloc), disabling it.")
    return False

class _PauseMallocGraph:
    def __init__(self, sync=False, device=None):
        self.sync = sync
        self.device = _normalize_device(device)

    def __enter__(self):
        graph = _get_malloc_graph(self.device)
        if graph is not None and graph._comfy_active:
            graph.pause(sync=self.sync)

    def __exit__(self, *args):
        graph = _get_malloc_graph(self.device)
        if graph is not None and graph._comfy_active:
            graph.resume(sync=self.sync)

def pause_malloc_graph(sync=False, device=None):
    return _PauseMallocGraph(sync, device=device)

class _MallocGraphScope:
    def __init__(self, device):
        self.device = _normalize_device(device)

    def __enter__(self):
        malloc_graph_begin(self.device)

    def __exit__(self, exc_type, *args):
        if exc_type is None:
            malloc_graph_end(self.device)
        else:
            cleanup_malloc_graph(self.device)

def malloc_graph_scope(device):
    return _MallocGraphScope(device)

def malloc_graph_recording(device=None):
    thread_id = threading.get_ident()
    with _MALLOC_GRAPH_LOCK:
        if device is not None:
            return (thread_id, _normalize_device(device)) in MALLOC_GRAPHS
        return any(tid == thread_id for tid, _ in MALLOC_GRAPHS)

def _warmup_blas(device):
    with torch.cuda.device(device):
        torch.cuda.current_blas_handle()
        one = torch.empty((2, 2), device=device)
        torch.addmm(one[0], one, one)

def malloc_graph_begin(device):
    if torch.compiler.is_compiling():
        return
    global MALLOC_GRAPH_USED
    device = _normalize_device(device)
    if not malloc_graph_enabled(device):
        return
    thread_id = threading.get_ident()
    key = (thread_id, device)
    with _MALLOC_GRAPH_LOCK:
        graph = MALLOC_GRAPHS.get(key)
        capture_stream = GRAPH_CAPTURE_STREAMS.get(device)
    if graph is None:
        # Keep PyTorch's persistent BLAS workspaces outside the allocation graph.
        _warmup_blas(device)
        if capture_stream is not None:
            # CUDAGraph.reset() releases workspaces even when its stream is retained.
            with torch.cuda.stream(capture_stream):
                _warmup_blas(device)
        graph = comfy_aimdo.malloc_graph.record(
            comfy.model_management.current_stream(device), args.assert_graph_breaks
        )
        graph._comfy_cuda_graph_modules = weakref.WeakSet()
        graph._comfy_device = device
        with _MALLOC_GRAPH_LOCK:
            MALLOC_GRAPHS[key] = graph
    else:
        graph.push()
    if hasattr(ck, "set_allocation_context"):
        ck.set_allocation_context(pause_malloc_graph())
    with _MALLOC_GRAPH_LOCK:
        graph._comfy_active = True
        _ACTIVE_MALLOC_GRAPH_DEVICES.setdefault(thread_id, []).append(device)
        MALLOC_GRAPH_USED = True

def malloc_graph_end(device=None):
    if torch.compiler.is_compiling():
        return
    thread_id = threading.get_ident()
    with _MALLOC_GRAPH_LOCK:
        stack = _ACTIVE_MALLOC_GRAPH_DEVICES.get(thread_id)
        if device is None:
            target_device = stack.pop() if stack else None
            if stack is not None and not stack:
                _ACTIVE_MALLOC_GRAPH_DEVICES.pop(thread_id, None)
        else:
            target_device = _normalize_device(device)
            if stack:
                for idx in range(len(stack) - 1, -1, -1):
                    if stack[idx] == target_device:
                        stack.pop(idx)
                        break
                if not stack:
                    _ACTIVE_MALLOC_GRAPH_DEVICES.pop(thread_id, None)
        still_active = bool(stack and target_device is not None and target_device in stack)
        graph = MALLOC_GRAPHS.get((thread_id, target_device)) if target_device is not None else None
        if graph is None and device is None:
            for (tid, _dev), g in MALLOC_GRAPHS.items():
                if tid == thread_id and getattr(g, "_comfy_active", False):
                    graph = g
                    break
    if graph is not None and graph._comfy_active:
        if graph.pop():
            _malloc_graph_break()
        if not still_active:
            graph._comfy_active = False

def cleanup_malloc_graph(device=None, all_threads=False):
    global MALLOC_GRAPH_ROGUES

    thread_id = threading.get_ident()
    to_cleanup = []
    with _MALLOC_GRAPH_LOCK:
        if all_threads:
            if device is None:
                for (tid, dev), graph in list(MALLOC_GRAPHS.items()):
                    MALLOC_GRAPHS.pop((tid, dev), None)
                    to_cleanup.append((dev, graph))
                _ACTIVE_MALLOC_GRAPH_DEVICES.clear()
            else:
                target_device = _normalize_device(device)
                for (tid, dev), graph in list(MALLOC_GRAPHS.items()):
                    if dev == target_device:
                        MALLOC_GRAPHS.pop((tid, dev), None)
                        to_cleanup.append((dev, graph))
                for tid in list(_ACTIVE_MALLOC_GRAPH_DEVICES.keys()):
                    stack = [d for d in _ACTIVE_MALLOC_GRAPH_DEVICES[tid] if d != target_device]
                    if stack:
                        _ACTIVE_MALLOC_GRAPH_DEVICES[tid] = stack
                    else:
                        _ACTIVE_MALLOC_GRAPH_DEVICES.pop(tid, None)
        elif device is not None:
            target_device = _normalize_device(device)
            graph = MALLOC_GRAPHS.pop((thread_id, target_device), None)
            if graph is not None:
                to_cleanup.append((target_device, graph))
            stack = _ACTIVE_MALLOC_GRAPH_DEVICES.get(thread_id)
            if stack:
                stack = [d for d in stack if d != target_device]
                if stack:
                    _ACTIVE_MALLOC_GRAPH_DEVICES[thread_id] = stack
                else:
                    _ACTIVE_MALLOC_GRAPH_DEVICES.pop(thread_id, None)
        else:
            for (tid, dev), graph in list(MALLOC_GRAPHS.items()):
                if tid == thread_id:
                    MALLOC_GRAPHS.pop((tid, dev), None)
                    to_cleanup.append((dev, graph))
            _ACTIVE_MALLOC_GRAPH_DEVICES.pop(thread_id, None)

    for graph_device, graph in to_cleanup:
        if graph._comfy_active:
            graph.abort()
            graph._comfy_active = False
        else:
            _synchronize_device(graph_device)
        for module in graph._comfy_cuda_graph_modules:
            _drop_graph(module)
        with _MALLOC_GRAPH_LOCK:
            MALLOC_GRAPH_ROGUES += graph.rogue_count
        del graph

def pin_modules(comfy_modules, device, dtype=None):
    registerable_size = 0
    for s in comfy_modules:
        registerable_size += comfy.memory_management.vram_aligned_size([s.weight, s.bias])
        for param_key in ("weight", "bias"):
            lowvram_fn = getattr(s, param_key + "_lowvram_function", None)
            if lowvram_fn is not None:
                registerable_size += lowvram_fn.memory_required()

    offload_stream, fully_faulted = comfy.ops.cast_modules_with_vbar(comfy_modules, None, device, None, True, return_faulted=True)
    if not (comfy_modules and comfy_modules[0]._pin_state["fast_disk"]):
        comfy.model_management.ensure_pin_registerable(registerable_size)
    comfy.model_management.sync_stream(device, offload_stream)
    if fully_faulted and dtype is not None:
        for comfy_module in comfy_modules:
            comfy.ops.resolve_cast_module_with_vbar(comfy_module, dtype, device, dtype, None, False, return_weights=False)
    # A miss whose modules all have VBAR slots and no runtime weight functions is resolved
    # here rather than in the forward, so the block is combined and relaid out on its first
    # residency and the eager warm pass runs the kernels the graph captures on the next hit.
    elif dtype is not None and all(s._prefetch["signature"] is not None and not getattr(s, param_key + "_function", []) for s in comfy_modules for param_key in ("weight", "bias")):
        for comfy_module in comfy_modules:
            comfy.ops.resolve_cast_module_with_vbar(comfy_module, dtype, device, dtype, None, False, return_weights=False)
    else:
        return offload_stream, fully_faulted
    relayout = []
    for s in comfy_modules:
        if s._v_relayout:
            continue
        s._v_relayout = True
        group = s._combined_linear
        if group is not None and s is group.linears[0]:
            group.prepare(device)
            relayout.append(group)
        relayout.append(s)
    for s in relayout:
        if isinstance(s, (comfy.ops.MixedPrecisionOp, comfy.ops.CombinedLinear)) and isinstance(s._v_weight, QuantizedTensor) and not s._full_precision_mm:
            storage = comfy_aimdo.torch.aimdo_to_tensor(s._v, device)
            if s.comfy_gemv_optimized:
                s._v_weight = s._v_weight.optimize_for_gemv(storage)
            else:
                s._v_weight = s._v_weight.optimize_for_gemm(storage)
    return offload_stream, fully_faulted

def cleanup_prefetched_modules(module, comfy_modules):
    # Always drop the _prefetch marker, even if unpinning fails: a stale marker makes cast_bias_weight
    # skip the fresh cast and read the old transfer state. Clean up every module, then raise the first error.
    first_error = None
    for s in comfy_modules:
        try:
            comfy.model_management.cleanup_cast_module(s)
        except Exception as e:
            if first_error is None:
                first_error = e
    for block in getattr(module, "_v_blocks_faulted", ()):
        try:
            comfy_aimdo.model_vbar.vbar_unpin(block)
        except Exception as e:
            if first_error is None:
                first_error = e
    if hasattr(module, "_v_blocks_faulted"):
        del module._v_blocks_faulted
    if first_error is not None:
        raise first_error

def fault_graph_blocks(module, blocks):
    signatures = []
    pinned = []
    try:
        for block in blocks:
            signature = comfy_aimdo.model_vbar.vbar_fault(block)
            if signature is None:
                return None
            pinned.append(block)
            signatures.append(signature)
        module._v_blocks_faulted = pinned
        pinned = []
        return signatures
    finally:
        for block in pinned:
            comfy_aimdo.model_vbar.vbar_unpin(block)

def _drop_graph(module):
    graph = getattr(module, "_comfy_graph", None)
    if graph is None:
        return
    # reset() through the bound method surfaces the allocator's benign
    # "uncaptured free of a captured allocation" as catchable Python warnings;
    # a plain del frees from the C++ dealloc path and spams stderr instead
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph["graph"].reset()
    del module._comfy_graph

def _extract_peer_blocks(entry, peer_ring):
    if entry is None or peer_ring is None:
        return []
    roots = entry if isinstance(entry, (list, tuple)) else (entry,)
    return [r for r in roots if r is not None and peer_ring.is_peer_block(r)]


def cleanup_prefetch_queues(all_threads=False):
    global PREFETCH_QUEUES
    global MALLOC_GRAPH_BREAKS
    global MALLOC_GRAPH_ROGUES
    global MALLOC_GRAPH_USED

    tid = threading.get_ident()
    is_main = tid == threading.main_thread().ident
    peer_rings_by_qid = {}
    with _PREFETCH_QUEUES_LOCK:
        if all_threads:
            queues = []
            for qlist in _PREFETCH_QUEUES_BY_THREAD.values():
                queues.extend(qlist)
            _PREFETCH_QUEUES_BY_THREAD.clear()
            seen_ids = {id(q) for q in queues}
            for q in PREFETCH_QUEUES:
                if id(q) not in seen_ids:
                    queues.append(q)
            PREFETCH_QUEUES.clear()
            peer_rings_by_qid = dict(_PREFETCH_QUEUE_PEER_RINGS)
            _PREFETCH_QUEUE_PEER_RINGS.clear()
            no_other_queues = True
        else:
            # Reset before walking so a failing entry can't leave stale queues behind for every later node.
            queues = _PREFETCH_QUEUES_BY_THREAD.pop(tid, [])
            if is_main:
                seen_ids = {id(q) for q in queues}
                for q in PREFETCH_QUEUES:
                    if id(q) not in seen_ids:
                        queues.append(q)
                PREFETCH_QUEUES.clear()
            for q in queues:
                ring = _PREFETCH_QUEUE_PEER_RINGS.pop(id(q), None)
                if ring is not None:
                    peer_rings_by_qid[id(q)] = ring
            no_other_queues = not _PREFETCH_QUEUES_BY_THREAD

    first_error = None
    try:
        cleanup_malloc_graph(all_threads=all_threads)
    except Exception as e:
        first_error = e
    for queue in queues:
        peer_ring = peer_rings_by_qid.get(id(queue))
        # Only the head can have been pinned, as (offload_stream, (module, comfy_modules[, peer_blocks])).
        # Later entries, and a head that was not reached yet, still hold the raw module or module group.
        head = queue[0] if queue else None
        if not isinstance(head, tuple) or len(head) != 2 or not isinstance(head[1], tuple):
            continue
        if len(head[1]) == 3:
            prefetched_module, comfy_modules, active_peer_blocks = head[1]
        else:
            prefetched_module, comfy_modules = head[1]
            active_peer_blocks = ()
        if comfy_modules is not None:
            try:
                cleanup_prefetched_modules(prefetched_module, comfy_modules)
            except Exception as e:
                # Keep unpinning the other queues; report the first failure once they are done.
                if first_error is None:
                    first_error = e
        if active_peer_blocks and peer_ring is not None:
            blocks_to_exit = list(active_peer_blocks)
            if isinstance(active_peer_blocks, list):
                active_peer_blocks.clear()
            for pb in blocks_to_exit:
                try:
                    peer_ring.exit_block(pb)
                except Exception as e:
                    if first_error is None:
                        first_error = e
    if no_other_queues:
        try:
            comfy.model_management.cleanup_vbar_casts()
        except Exception as e:
            if first_error is None:
                first_error = e
        GRAPH_WARMED_MODULES.clear()
        with _MALLOC_GRAPH_LOCK:
            if MALLOC_GRAPH_USED:
                logging.info("Comfy model compiler graph breaks: %d, rogues: %d", MALLOC_GRAPH_BREAKS, MALLOC_GRAPH_ROGUES)
            MALLOC_GRAPH_BREAKS = 0
            MALLOC_GRAPH_ROGUES = 0
            MALLOC_GRAPH_USED = False
    if first_error is not None:
        raise first_error

def prefetch_queue_pop(queue, device, module, dtype=None, core=None, enable_graph=False, generator=None, malloc_scope=None, malloc_close_scope=False):
    if torch.compiler.is_compiling():
        if core is not None:
            core()
        return
    device = _normalize_device(device)
    with _MALLOC_GRAPH_LOCK:
        malloc_graph = MALLOC_GRAPHS.get((threading.get_ident(), device))
    if malloc_graph is not None and not malloc_graph._comfy_active:
        malloc_graph = None
    enable_graph = enable_graph and malloc_graph is not None and not args.disable_cuda_graphs and comfy.model_management.is_device_cuda(device) and getattr(module, "_v_block", None) is not None
    if queue is None:
        if malloc_graph is not None and malloc_scope is not None:
            if malloc_close_scope and module is not None and malloc_graph.iterate(None):
                _malloc_graph_break()
            if malloc_graph.iterate(malloc_scope if module is not None else None):
                _malloc_graph_break()
        if core is not None:
            core()
        return

    with _PREFETCH_QUEUES_LOCK:
        peer_ring = _PREFETCH_QUEUE_PEER_RINGS.get(id(queue))

    prefetch = queue[1]
    next_prefetch = queue[2] if len(queue) > 2 else None
    cur_peer_blocks = _extract_peer_blocks(prefetch, peer_ring)
    next_peer_blocks = _extract_peer_blocks(next_prefetch, peer_ring)
    if cur_peer_blocks:
        enable_graph = False

    capture_stream = None
    if enable_graph:
        with _MALLOC_GRAPH_LOCK:
            capture_stream = GRAPH_CAPTURE_STREAMS.get(device)
        if capture_stream is None:
            capture_stream = torch.cuda.Stream(device=device)
            # Keep PyTorch's persistent BLAS workspaces outside the allocation graph.
            malloc_graph.pause()
            with torch.cuda.stream(capture_stream):
                _warmup_blas(device)
            malloc_graph.resume()
            with _MALLOC_GRAPH_LOCK:
                GRAPH_CAPTURE_STREAMS[device] = capture_stream

    prefetch_modules = prefetch if isinstance(prefetch, (list, tuple)) else (prefetch,)
    blocks = [root._v_block for root in prefetch_modules if getattr(root, "_v_block", None) is not None] if enable_graph else []
    signatures = None
    graph_hit = False
    graph = getattr(module, "_comfy_graph", None) if enable_graph else None
    if graph is not None:
        signatures = fault_graph_blocks(module, blocks)
        if signatures is not None:
            graph_hit = all(comfy_aimdo.model_vbar.vbar_signature_compare(a, b) for a, b in zip(signatures, graph["signatures"]))

    if malloc_graph is not None and malloc_scope is not None:
        if malloc_close_scope and module is not None and not graph_hit and malloc_graph.iterate(None):
            _malloc_graph_break()
        if malloc_graph.iterate(malloc_scope if module is not None and not graph_hit else None):
            _malloc_graph_break()

    consumed = queue.pop(0)
    if consumed is not None:
        offload_stream, prefetch_state = consumed
        if offload_stream is not None:
            offload_stream.wait_stream(comfy.model_management.current_stream(device))
        if len(prefetch_state) == 3:
            prefetched_module, comfy_modules, prev_peer_blocks = prefetch_state
        else:
            prefetched_module, comfy_modules = prefetch_state
            prev_peer_blocks = ()
        if comfy_modules is not None:
            cleanup_prefetched_modules(prefetched_module, comfy_modules)
        if prev_peer_blocks and peer_ring is not None:
            blocks_to_exit = list(prev_peer_blocks)
            if isinstance(prev_peer_blocks, list):
                prev_peer_blocks.clear()
            for pb in blocks_to_exit:
                peer_ring.exit_block(pb)

    if graph_hit:
        queue[0] = (None, (module, []))
        graph["graph"].replay()
        return

    fully_faulted = False
    entered_peer_blocks = []
    if prefetch is not None:
        comfy_modules = []
        for root in prefetch_modules:
            for s in root.modules():
                if hasattr(s, "_v"):
                    comfy_modules.append(s)

        if cur_peer_blocks and not comfy_modules:
            # Pure peer block: skip VBAR pin_modules and drive the 2-slot PeerPrefetchRing directly.
            next_peer = next_peer_blocks[0] if next_peer_blocks else None
            queue[0] = (None, (module, None, entered_peer_blocks))
            for idx, pb in enumerate(cur_peer_blocks):
                nb = cur_peer_blocks[idx + 1] if idx + 1 < len(cur_peer_blocks) else next_peer
                peer_ring.enter_block(pb, next_block=nb)
                entered_peer_blocks.append(pb)
        elif peer_ring is not None and not comfy_modules:
            # Resident non-VBAR block in a peer-pool queue (e.g. CPU or classic patcher): skip VBAR pinning.
            queue[0] = (None, (module, None))
            if next_peer_blocks and callable(getattr(peer_ring, "prefetch_block", None)):
                peer_ring.prefetch_block(next_peer_blocks[0])
        else:
            # Keep partially pinned groups reachable if pinning raises.
            queue[0] = (None, (module, comfy_modules))
            offload_stream, fully_faulted = pin_modules(comfy_modules, device, dtype)
            if cur_peer_blocks:
                next_peer = next_peer_blocks[0] if next_peer_blocks else None
                queue[0] = (offload_stream, (module, comfy_modules, entered_peer_blocks))
                for idx, pb in enumerate(cur_peer_blocks):
                    nb = cur_peer_blocks[idx + 1] if idx + 1 < len(cur_peer_blocks) else next_peer
                    peer_ring.enter_block(pb, next_block=nb)
                    entered_peer_blocks.append(pb)
            else:
                queue[0] = (offload_stream, (module, comfy_modules))
                if next_peer_blocks and peer_ring is not None and callable(getattr(peer_ring, "prefetch_block", None)):
                    peer_ring.prefetch_block(next_peer_blocks[0])
    else:
        if peer_ring is not None:
            with _PREFETCH_QUEUES_LOCK:
                _PREFETCH_QUEUE_PEER_RINGS.pop(id(queue), None)

    if core is not None:
        try:
            if enable_graph and fully_faulted and module in GRAPH_WARMED_MODULES:
                if signatures is None:
                    signatures = fault_graph_blocks(module, blocks)
                if signatures is not None:
                    _drop_graph(module)
                    malloc_graph.pause()
                    if graph is not None:
                        with torch.cuda.stream(capture_stream):
                            _warmup_blas(device)
                    graph = torch.cuda.CUDAGraph()
                    if generator is not None:
                        graph.register_generator_state(generator)
                    malloc_graph.resume()
                    # Capture-time VBAR eviction is safe after prior work completes.
                    _synchronize_device(device)
                    capture_stream.wait_stream(comfy.model_management.current_stream(device))
                    malloc_graph.pause(sync=True)
                    with malloc_graph.use_stream(capture_stream):
                        with torch.cuda.graph(graph, stream=capture_stream, capture_error_mode="thread_local"):
                            malloc_graph.resume()
                            core()
                            malloc_graph.pause()
                    malloc_graph.resume(sync=True)
                    comfy.model_management.current_stream(device).wait_stream(capture_stream)
                    graph.replay()
                    module._comfy_graph = {"graph": graph, "signatures": signatures}
                    malloc_graph._comfy_cuda_graph_modules.add(module)
                    return
            if capture_stream is None:
                core()
            else:
                capture_stream.wait_stream(comfy.model_management.current_stream(device))
                with torch.cuda.stream(capture_stream), malloc_graph.use_stream(capture_stream):
                    core()
                comfy.model_management.current_stream(device).wait_stream(capture_stream)
                GRAPH_WARMED_MODULES.add(module)
        finally:
            if entered_peer_blocks and peer_ring is not None:
                blocks_to_exit = list(entered_peer_blocks)
                entered_peer_blocks.clear()
                for pb in blocks_to_exit:
                    peer_ring.exit_block(pb)

def make_prefetch_queue(queue, device, transformer_options):
    peer_ring = transformer_options.get("prefetch_peer_pool", None) if isinstance(transformer_options, dict) else None
    use_vbar = bool(transformer_options.get("prefetch_dynamic_vbars", False)) if isinstance(transformer_options, dict) else False
    vbar_ready = (
        use_vbar
        and comfy.model_management.NUM_STREAMS != 0
        and not comfy.model_management.is_device_cpu(device)
        and comfy.model_management.device_supports_non_blocking(device)
    )
    if not vbar_ready and peer_ring is None:
        return None

    queue = [None] + list(queue) + [None]
    tid = threading.get_ident()
    with _PREFETCH_QUEUES_LOCK:
        _PREFETCH_QUEUES_BY_THREAD.setdefault(tid, []).append(queue)
        if tid == threading.main_thread().ident:
            PREFETCH_QUEUES.append(queue)
        if peer_ring is not None:
            _PREFETCH_QUEUE_PEER_RINGS[id(queue)] = peer_ring
    return queue
