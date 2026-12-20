from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import errno
import logging
import os
import re
import stat
import threading
import time
from typing import Any

from modules import model_dirs

logger = logging.getLogger(__name__)

_OS = os

DEFAULT_STALL_TIMEOUT = 1.5
# Only a background recovery is allowed a longer idle gap. Interactive
# callers still stop waiting at the normal foreground deadline.
_RECOVERY_STALL_TIMEOUT = 8.0
_MAX_SCAN_WORKERS = 8
_MAX_SCAN_QUEUE = 64
_IDLE_WORKER_TIMEOUT = 30.0
_HEARTBEAT_NOTIFY_INTERVAL = 0.02

# Optional deterministic test overrides (None in normal runtime)
_STALL_TIMEOUT_OVERRIDE: float | None = None
_MAX_WORKERS_OVERRIDE: int | None = None
_MAX_QUEUE_OVERRIDE: int | None = None

_NATURAL_SORT_RE = re.compile(r"([0-9]+)")

_NETWORK_OR_DISCONNECT_ERRNOS = frozenset(
    code
    for name in (
        "ESTALE",
        "EHOSTDOWN",
        "EHOSTUNREACH",
        "ENETUNREACH",
        "ENETDOWN",
        "ETIMEDOUT",
        "EIO",
        "ENOTCONN",
        "ECONNREFUSED",
        "ECONNABORTED",
        "ECONNRESET",
        "ENODEV",
        "ENOMEDIUM",
        "EREMOTEIO",
    )
    if (code := getattr(errno, name, None)) is not None
)


def _natural_sort_key(s: str) -> list[int | str]:
    return [int(text) if text.isdigit() else text.lower() for text in _NATURAL_SORT_RE.split(s)]


def _effective_stall_timeout(stall_timeout: float | None = None) -> float:
    if stall_timeout is not None:
        return max(0.02, float(stall_timeout))
    if _STALL_TIMEOUT_OVERRIDE is not None:
        return max(0.02, float(_STALL_TIMEOUT_OVERRIDE))
    return _RECOVERY_STALL_TIMEOUT if getattr(_WORKER_LOCAL, "recovering", False) else DEFAULT_STALL_TIMEOUT


def _effective_max_workers() -> int:
    if _MAX_WORKERS_OVERRIDE is not None:
        return max(1, int(_MAX_WORKERS_OVERRIDE))
    return _MAX_SCAN_WORKERS


def _effective_max_queue() -> int:
    if _MAX_QUEUE_OVERRIDE is not None:
        return max(1, int(_MAX_QUEUE_OVERRIDE))
    return _MAX_SCAN_QUEUE


@dataclass(frozen=True)
class OriginHealth:
    origin: str
    scope: str
    status: str  # "ok" | "unavailable" | "timeout" | "error" | "partial_error"
    file_count: int = 0
    detail: str = ""
    code: str = "ok"
    failed_subpaths: tuple[str, ...] = ()
    generation: int = 0
    updated_at: float = 0.0
    in_flight: bool = False
    inherited_stall: bool = False


@dataclass(frozen=True)
class OriginScanResult:
    scope: str
    origin: str
    status: str  # "ok" | "unavailable" | "timeout" | "error" | "partial_error"
    items: tuple[Any, ...]
    generation: int
    detail: str = ""
    code: str = "ok"
    error_count: int = 0
    failed_subpaths: tuple[str, ...] = ()
    resolved_origin: str | None = None


class _ScanTask:
    __slots__ = (
        "scope",
        "origin",
        "health_key",
        "key",
        "generation",
        "worker_fn",
        "cond",
        "enqueued_at",
        "started",
        "started_at",
        "last_progress",
        "_last_notify",
        "progress_count",
        "waiters",
        "done",
        "timed_out",
        "discarded",
        "result",
        "error",
    )

    def __init__(
        self,
        scope: str,
        origin: str,
        generation: int,
        worker_fn: Callable[[str, Callable[[], None]], OriginScanResult],
        *,
        task_key_extra: Any = None,
    ) -> None:
        self.scope = scope
        self.origin = origin
        self.health_key = (scope, origin)
        self.key = (scope, origin, task_key_extra)
        self.generation = generation
        self.worker_fn = worker_fn
        self.cond = threading.Condition()
        now = time.monotonic()
        self.enqueued_at = now
        self.started = False
        self.started_at = 0.0
        self.last_progress = now
        self._last_notify = now
        self.progress_count = 0
        self.waiters = 0
        self.done = False
        self.timed_out = False
        self.discarded = False
        self.result: OriginScanResult | None = None
        self.error: BaseException | None = None

    def heartbeat(self) -> None:
        global _LAST_POOL_PROGRESS
        now = time.monotonic()
        self.last_progress = now
        _LAST_POOL_PROGRESS = now
        self.progress_count += 1
        if (now - self._last_notify) >= _HEARTBEAT_NOTIFY_INTERVAL:
            self._last_notify = now
            with self.cond:
                self.cond.notify_all()


_SCAN_LOCK = threading.RLock()
_SCAN_COND = threading.Condition(_SCAN_LOCK)
_WORKER_LOCAL = threading.local()
_PENDING_TASKS: deque[_ScanTask] = deque()
_RUNNING_TASKS: set[_ScanTask] = set()
_LAST_POOL_PROGRESS = time.monotonic()
_ACTIVE_WORKERS = 0
_IDLE_WORKERS = 0
_BUSY_WORKERS = 0
_WORKER_SEQ = 0
_GENERATION_SEQ = 0

_IN_FLIGHT_SCANS: dict[tuple[str, str, Any], _ScanTask] = {}
_STALLED_ORIGINS: dict[str, _ScanTask] = {}
_LATEST_GENERATION: dict[tuple[str, str, Any], int] = {}
_ORIGIN_HEALTH: dict[tuple[str, str], OriginHealth] = {}
_LAST_SCOPE_ORIGINS: dict[str, frozenset[str]] = {}

_CATALOG_META_LOCK = threading.Lock()
_CATALOG_SCOPE_LOCKS: dict[str, threading.RLock] = {}
_CATALOG_BUILD_SEQ: dict[str, int] = {}
_CATALOG_PUBLISHED_SEQ: dict[str, int] = {}
# A retry runs outside the scan pool so it can wait for that pool without
# occupying a worker. A blocked syscall needs no extra timer or waiting thread.
_DEFERRED_SCANS: dict[str, tuple[int, set[str], Callable[[], None]]] = {}
_RECOVERING_SCOPES: set[str] = set()


def _get_scope_publish_lock(scope: str) -> threading.RLock:
    with _CATALOG_META_LOCK:
        lock = _CATALOG_SCOPE_LOCKS.get(scope)
        if lock is None:
            lock = threading.RLock()
            _CATALOG_SCOPE_LOCKS[scope] = lock
        return lock


def begin_catalog_build(scope: str) -> int:
    """Reserve a monotonically increasing build sequence number for `scope`."""
    with _CATALOG_META_LOCK:
        seq = _CATALOG_BUILD_SEQ.get(scope, 0) + 1
        _CATALOG_BUILD_SEQ[scope] = seq
        return seq


def publish_catalog_if_latest(scope: str, build_seq: int, publish_fn: Callable[[], None]) -> bool:
    """Execute `publish_fn` atomically under `scope`'s lock only if `build_seq` is still the latest build."""
    scope_lock = _get_scope_publish_lock(scope)
    with scope_lock:
        with _CATALOG_META_LOCK:
            latest_started = _CATALOG_BUILD_SEQ.get(scope, 0)
            latest_published = _CATALOG_PUBLISHED_SEQ.get(scope, 0)
            if build_seq < latest_started or build_seq < latest_published:
                return False
        publish_fn()
        with _CATALOG_META_LOCK:
            _CATALOG_PUBLISHED_SEQ[scope] = max(_CATALOG_PUBLISHED_SEQ.get(scope, 0), build_seq)
        return True


def _start_recovery_locked(scope: str) -> None:
    """Under _SCAN_LOCK, coalesce released origins into one fresh catalog build."""
    if scope in _RECOVERING_SCOPES or scope not in _DEFERRED_SCANS:
        return
    seq, pending, retry = _DEFERRED_SCANS[scope]
    with _CATALOG_META_LOCK:
        if _CATALOG_BUILD_SEQ.get(scope) != seq:
            _DEFERRED_SCANS.pop(scope)
            return
    ready = pending.difference(_STALLED_ORIGINS)
    if not ready:
        return
    pending.difference_update(ready)
    if not pending:
        _DEFERRED_SCANS.pop(scope)
    _RECOVERING_SCOPES.add(scope)

    def run():
        try:
            with _CATALOG_META_LOCK:
                if _CATALOG_BUILD_SEQ.get(scope) != seq:
                    return
            logger.info("[catalog_scan] Retrying %s after I/O resumed on %s", scope, sorted(ready))
            _WORKER_LOCAL.recovering = True
            retry()
        except Exception:
            logger.exception("[catalog_scan] Recovery failed for %s", scope)
        finally:
            with _SCAN_LOCK:
                _RECOVERING_SCOPES.discard(scope)
                _start_recovery_locked(scope)

    threading.Thread(target=run, name=f"catalog-retry-{scope}", daemon=True).start()


def recovery_pending(scope: str) -> bool:
    with _SCAN_LOCK:
        return scope in _DEFERRED_SCANS or scope in _RECOVERING_SCOPES


def retry_after_stalls(scope: str, build_seq: int, origins: set[str], retry: Callable[[], None]) -> None:
    """Retry once per stalled origin, only after its worker exits. Never reuse its stale result."""
    with _SCAN_LOCK:
        with _CATALOG_META_LOCK:
            if _CATALOG_BUILD_SEQ.get(scope) != build_seq:
                return
        _DEFERRED_SCANS.pop(scope, None)
        if origins:
            _DEFERRED_SCANS[scope] = (build_seq, set(origins), retry)
            # A worker might already have returned while other origins were scanning.
            _start_recovery_locked(scope)


def normalize_origin_key(raw: str) -> str:
    norm = model_dirs.normalize_config_path(str(raw).strip())
    if not norm:
        return ""
    if model_dirs.is_foreign_or_uri_path(norm) or model_dirs.is_posix_double_slash_unc(norm):
        return norm
    if model_dirs._is_nt_path_module():
        return os.path.normpath(norm)
    return _OS.path.abspath(norm)


def _next_generation_locked(key: tuple[str, str, Any]) -> int:
    global _GENERATION_SEQ
    _GENERATION_SEQ += 1
    _LATEST_GENERATION[key] = _GENERATION_SEQ
    return _GENERATION_SEQ


def _record_health_locked(
    res: OriginScanResult,
    *,
    in_flight: bool = False,
    inherited_stall: bool = False,
) -> None:
    key = (res.scope, res.origin)
    prev = _ORIGIN_HEALTH.get(key)
    if prev is not None and res.generation < prev.generation:
        return
    _ORIGIN_HEALTH[key] = OriginHealth(
        origin=res.origin,
        scope=res.scope,
        status=res.status,
        file_count=len(res.items),
        detail=res.detail,
        code=res.code,
        failed_subpaths=res.failed_subpaths,
        generation=res.generation,
        updated_at=time.monotonic(),
        in_flight=in_flight,
        inherited_stall=inherited_stall,
    )
    if res.status == "ok":
        # A live full recursive scan of this exact origin succeeded with zero errors.
        # Reconcile older completed failure/timeout records on the EXACT SAME origin
        # (e.g. lora + model_index sharing /mnt/Write/lora) without ever touching other paths.
        active_stall = _STALLED_ORIGINS.get(res.origin)
        origin_stalled = active_stall is not None and not active_stall.done
        for other_key, other_h in list(_ORIGIN_HEALTH.items()):
            if other_key == key or other_h.origin != res.origin:
                continue
            if other_h.inherited_stall:
                _ORIGIN_HEALTH.pop(other_key, None)
            elif not origin_stalled and not other_h.in_flight and other_h.status != "ok" and other_h.generation < res.generation:
                _ORIGIN_HEALTH.pop(other_key, None)


def _scan_worker_loop() -> None:
    global _ACTIVE_WORKERS, _IDLE_WORKERS, _BUSY_WORKERS, _LAST_POOL_PROGRESS
    while True:
        with _SCAN_COND:
            while not _PENDING_TASKS:
                _IDLE_WORKERS += 1
                try:
                    notified = _SCAN_COND.wait(timeout=_IDLE_WORKER_TIMEOUT)
                finally:
                    _IDLE_WORKERS = max(0, _IDLE_WORKERS - 1)
                if not _PENDING_TASKS and not notified:
                    _ACTIVE_WORKERS = max(0, _ACTIVE_WORKERS - 1)
                    return
            task = _PENDING_TASKS.popleft()
            latest_gen = _LATEST_GENERATION.get(task.key, 0)
            if task.discarded or task.timed_out or task.generation < latest_gen:
                if _IN_FLIGHT_SCANS.get(task.key) is task:
                    _IN_FLIGHT_SCANS.pop(task.key, None)
                if _STALLED_ORIGINS.get(task.origin) is task:
                    _STALLED_ORIGINS.pop(task.origin, None)
                with task.cond:
                    task.result = None
                    task.error = None
                    task.done = True
                    task.cond.notify_all()
                continue
            now = time.monotonic()
            task.started = True
            task.started_at = now
            task.last_progress = now
            _LAST_POOL_PROGRESS = now
            _BUSY_WORKERS += 1
            _RUNNING_TASKS.add(task)

        # Refresh progress timestamp when worker actually starts executing
        task.heartbeat()
        res: OriginScanResult | None = None
        err: BaseException | None = None
        prev_scanning_origin = getattr(_WORKER_LOCAL, "scanning_origin", None)
        _WORKER_LOCAL.scanning_origin = task.origin
        try:
            res = task.worker_fn(task.origin, task.heartbeat)
        except BaseException as exc:
            err = exc
        finally:
            _WORKER_LOCAL.scanning_origin = prev_scanning_origin
            with _SCAN_LOCK:
                _RUNNING_TASKS.discard(task)
                _BUSY_WORKERS = max(0, _BUSY_WORKERS - 1)
                _LAST_POOL_PROGRESS = time.monotonic()
                latest_gen = _LATEST_GENERATION.get(task.key, 0)
                is_stale = task.timed_out or task.discarded or (task.generation < latest_gen)
                if _IN_FLIGHT_SCANS.get(task.key) is task:
                    _IN_FLIGHT_SCANS.pop(task.key, None)
                cleared_stall = False
                if _STALLED_ORIGINS.get(task.origin) is task:
                    _STALLED_ORIGINS.pop(task.origin, None)
                    cleared_stall = True
                if cleared_stall:
                    for other_key, other_h in list(_ORIGIN_HEALTH.items()):
                        if other_h.origin == task.origin and other_h.inherited_stall and other_h.in_flight:
                            _ORIGIN_HEALTH[other_key] = OriginHealth(
                                origin=other_h.origin,
                                scope=other_h.scope,
                                status=other_h.status,
                                file_count=other_h.file_count,
                                detail=other_h.detail,
                                code=other_h.code,
                                failed_subpaths=other_h.failed_subpaths,
                                generation=other_h.generation,
                                updated_at=other_h.updated_at,
                                in_flight=False,
                                inherited_stall=other_h.inherited_stall,
                            )
                if is_stale:
                    # Late result from a timed-out or superseded scan is discarded;
                    # clear in_flight so a fresh scan can verify the origin.
                    prev = _ORIGIN_HEALTH.get(task.health_key)
                    if prev is not None and prev.generation == task.generation and prev.in_flight:
                        _ORIGIN_HEALTH[task.health_key] = OriginHealth(
                            origin=prev.origin,
                            scope=prev.scope,
                            status=prev.status,
                            file_count=prev.file_count,
                            detail=prev.detail,
                            code=prev.code,
                            failed_subpaths=prev.failed_subpaths,
                            generation=prev.generation,
                            updated_at=prev.updated_at,
                            in_flight=False,
                            inherited_stall=prev.inherited_stall,
                        )
                elif res is not None:
                    _record_health_locked(res, in_flight=False)
                elif err is not None:
                    err_res = OriginScanResult(
                        scope=task.scope,
                        origin=task.origin,
                        status="error",
                        items=(),
                        generation=task.generation,
                        detail=f"Scan error: {err}",
                        code="network_error",
                        error_count=1,
                        failed_subpaths=(task.origin,),
                    )
                    _record_health_locked(err_res, in_flight=False)
                    res = err_res

            with task.cond:
                task.result = res if not is_stale else None
                task.error = err if not is_stale else None
                task.done = True
                task.cond.notify_all()

            if cleared_stall:
                with _SCAN_LOCK:
                    for scope in list(_DEFERRED_SCANS):
                        _start_recovery_locked(scope)


def _enqueue_scan_task_locked(task: _ScanTask) -> bool:
    """Enqueue `task` respecting bounded queue and worker caps. Caller holds `_SCAN_LOCK`."""
    global _ACTIVE_WORKERS, _WORKER_SEQ
    max_workers = _effective_max_workers()
    max_queue = _effective_max_queue()
    if len(_PENDING_TASKS) >= max_queue:
        return False
    _PENDING_TASKS.append(task)
    needed = _BUSY_WORKERS + len(_PENDING_TASKS)
    if needed > _ACTIVE_WORKERS and _ACTIVE_WORKERS < max_workers:
        _ACTIVE_WORKERS += 1
        _WORKER_SEQ += 1
        t = threading.Thread(
            target=_scan_worker_loop,
            name=f"reforge-catalog-scan-{_WORKER_SEQ}",
            daemon=True,
        )
        t.start()
    else:
        _SCAN_COND.notify()
    return True


def prepare_refresh(scope: str | None = None) -> None:
    """Advance scan generation without prematurely unblocking degraded origins.

    Degraded/timed-out origins remain blocked until their own explicit scan succeeds
    or they are removed via `prune_removed_origins`.
    """
    global _GENERATION_SEQ
    with _SCAN_LOCK:
        _GENERATION_SEQ += 1
        gen = _GENERATION_SEQ
        for key in list(_LATEST_GENERATION.keys()):
            if scope is not None and key[0] != scope:
                continue
            in_flight = _IN_FLIGHT_SCANS.get(key)
            if in_flight is not None and not in_flight.done:
                continue
            _LATEST_GENERATION[key] = max(_LATEST_GENERATION.get(key, 0), gen)


def prune_removed_origins(scope: str, active_origins: Sequence[str | None]) -> None:
    """Remove health/error records and discard in-flight/queued scans for origins removed from `scope`."""
    global _GENERATION_SEQ
    keep = {normalize_origin_key(o) for o in active_origins if o}
    with _SCAN_LOCK:
        for hkey in list(_ORIGIN_HEALTH.keys()):
            if hkey[0] == scope and hkey[1] not in keep:
                _ORIGIN_HEALTH.pop(hkey, None)

        task_keys = set(_IN_FLIGHT_SCANS.keys()) | set(_LATEST_GENERATION.keys())
        for tkey in task_keys:
            if tkey[0] != scope or tkey[1] in keep:
                continue
            in_flight = _IN_FLIGHT_SCANS.get(tkey)
            if in_flight is not None and not in_flight.done:
                in_flight.discarded = True
                if not in_flight.started:
                    try:
                        _PENDING_TASKS.remove(in_flight)
                    except ValueError:
                        pass
                    if _IN_FLIGHT_SCANS.get(tkey) is in_flight:
                        _IN_FLIGHT_SCANS.pop(tkey, None)
                    with in_flight.cond:
                        in_flight.result = None
                        in_flight.done = True
                        in_flight.cond.notify_all()
            _GENERATION_SEQ += 1
            _LATEST_GENERATION[tkey] = _GENERATION_SEQ


def reset_all_state() -> None:
    """Reset in-memory scan health/generation state (primarily for isolated tests)."""
    global _GENERATION_SEQ, _LAST_POOL_PROGRESS
    with _SCAN_LOCK:
        _GENERATION_SEQ += 1
        for task in list(_IN_FLIGHT_SCANS.values()):
            task.discarded = True
        _PENDING_TASKS.clear()
        _ORIGIN_HEALTH.clear()
        _LATEST_GENERATION.clear()
        _LAST_SCOPE_ORIGINS.clear()
        _DEFERRED_SCANS.clear()
        _LAST_POOL_PROGRESS = time.monotonic()
    with _CATALOG_META_LOCK:
        _CATALOG_BUILD_SEQ.clear()
        _CATALOG_PUBLISHED_SEQ.clear()


def get_origin_health(scope: str | None = None) -> list[OriginHealth]:
    with _SCAN_LOCK:
        if scope is None:
            return list(_ORIGIN_HEALTH.values())
        return [h for h in _ORIGIN_HEALTH.values() if h.scope == scope]


def get_origin_problem(norm_path: str) -> tuple[str, str] | None:
    """Return `(code, detail)` if `norm_path` is currently marked degraded/failed/timed-out by a scan."""
    if not norm_path:
        return None
    key_norm = normalize_origin_key(norm_path)
    if not key_norm:
        return None
    with _SCAN_LOCK:
        best: tuple[int, str, str] | None = None
        for h in _ORIGIN_HEALTH.values():
            if h.origin != key_norm:
                continue
            if h.status == "ok" or (h.status == "unavailable" and h.code == "missing"):
                continue
            sev = {"timeout": 4, "error": 3, "unavailable": 2, "partial_error": 1}.get(h.status, 0)
            if best is None or sev > best[0]:
                code = h.code if h.code and h.code != "ok" else ("timeout" if h.status == "timeout" else "network_error")
                best = (sev, code, h.detail or f"Origin scan {h.status}: {h.origin}")
        if best is not None:
            return best[1], best[2]
    return None


def _path_is_within(candidate: str, root: str) -> bool:
    if not candidate or not root:
        return False
    if model_dirs._is_nt_path_module():
        cand_cmp = os.path.normcase(candidate)
        root_cmp = os.path.normcase(root)
        sep = "\\"
    else:
        cand_cmp = candidate
        root_cmp = root
        sep = "/"
    if cand_cmp == root_cmp:
        return True
    prefix = root_cmp if root_cmp.endswith(sep) else root_cmp + sep
    return cand_cmp.startswith(prefix)


def _resolve_path_checking_blocked(
    norm: str,
    match_fn: Callable[[str], Any],
    *,
    max_links: int = 40,
) -> Any:
    """Check `match_fn` lexically first, then walk POSIX components resolving symlinks without touching blocked targets."""
    hit = match_fn(norm)
    if hit is not None:
        return hit
    if model_dirs._is_nt_path_module() or model_dirs.is_foreign_or_uri_path(norm):
        return None

    cur_path = _OS.path.abspath(norm)
    hit = match_fn(cur_path)
    if hit is not None:
        return hit

    links_followed = 0
    while links_followed < max_links:
        parts = [p for p in cur_path.split("/") if p]
        prefix = ""
        restarted = False
        for idx, part in enumerate(parts):
            prefix = f"{prefix}/{part}"
            hit = match_fn(prefix)
            if hit is not None:
                return hit
            try:
                is_lnk = _OS.path.islink(prefix)
            except OSError:
                return None
            if is_lnk:
                try:
                    target = _OS.readlink(prefix)
                except OSError:
                    return None
                links_followed += 1
                rest = parts[idx + 1:]
                parent = _OS.path.dirname(prefix) or "/"
                joined_base = target if _OS.path.isabs(target) else _OS.path.join(parent, target)
                cur_path = _OS.path.normpath(_OS.path.join(joined_base, *rest)) if rest else _OS.path.normpath(joined_base)
                hit = match_fn(cur_path)
                if hit is not None:
                    return hit
                restarted = True
                break
        if not restarted:
            return None
    return None


def find_blocked_origin_for_path(path: str) -> tuple[str, str, str] | None:
    """Return `(blocked_root, code, detail)` if `path` lies inside a timed-out/failed origin or failed subpath.

    Checks lexical containment against `_ORIGIN_HEALTH` BEFORE any `lstat`/`islink`/`realpath`
    syscall so already-blocked origins fail fast on MainThread with zero blocking I/O.
    """
    if not path:
        return None
    norm = normalize_origin_key(path)
    if not norm:
        return None

    with _SCAN_LOCK:
        unhealthy = [
            h for h in _ORIGIN_HEALTH.values()
            if h.status in ("timeout", "error", "partial_error")
            or (h.status == "unavailable" and h.code != "missing")
        ]

    if not unhealthy:
        return None

    scanning_origin = getattr(_WORKER_LOCAL, "scanning_origin", None)

    def _match_unhealthy(cand: str) -> tuple[str, str, str] | None:
        for h in unhealthy:
            if scanning_origin is not None and h.origin == scanning_origin:
                continue
            if h.status in ("timeout", "error", "unavailable"):
                if _path_is_within(cand, h.origin):
                    code = h.code if h.code and h.code != "ok" else ("timeout" if h.status == "timeout" else "network_error")
                    return h.origin, code, h.detail or f"Origin '{h.origin}' is currently {h.status}"
            elif h.status == "partial_error":
                for sub in h.failed_subpaths:
                    if _path_is_within(cand, sub):
                        code = h.code if h.code and h.code != "ok" else "network_error"
                        return sub, code, h.detail or f"Subdirectory '{sub}' failed during scan"
        return None

    return _resolve_path_checking_blocked(norm, _match_unhealthy)


def has_unhealthy_origins(scope: str, origins: Sequence[str | None] | None = None) -> list[OriginHealth]:
    """Return unhealthy `OriginHealth` records for `scope` (optionally restricted to `origins`)."""
    wanted = {normalize_origin_key(o) for o in origins if o} if origins is not None else None
    with _SCAN_LOCK:
        bad = []
        for h in _ORIGIN_HEALTH.values():
            if h.scope != scope:
                continue
            if wanted is not None and h.origin not in wanted:
                continue
            if h.status != "ok":
                bad.append(h)
        return bad


def pool_stats() -> dict[str, int]:
    """Return live bounded pool counters (useful for diagnostics and tests)."""
    with _SCAN_LOCK:
        return {
            "active_workers": _ACTIVE_WORKERS,
            "idle_workers": _IDLE_WORKERS,
            "busy_workers": _BUSY_WORKERS,
            "pending_tasks": len(_PENDING_TASKS),
            "in_flight_scans": len(_IN_FLIGHT_SCANS),
            "max_workers": _effective_max_workers(),
            "max_queue": _effective_max_queue(),
        }


def _dir_visit_key(
    path: str,
    st: os.stat_result,
    *,
    allow_stat_fallback: bool = False,
) -> tuple[Any, ...]:
    """Return a cycle-safe directory identity key even when `DirEntry.stat()` yields `st_ino == 0` (e.g. Windows/FUSE)."""
    if st.st_ino != 0:
        return ("ino", st.st_dev, st.st_ino)
    if allow_stat_fallback:
        try:
            full_st = _OS.stat(path)
            if full_st.st_ino != 0:
                return ("ino", full_st.st_dev, full_st.st_ino)
        except OSError:
            pass
    try:
        canon = _OS.path.realpath(path)
    except OSError:
        canon = _OS.path.abspath(path)
    return ("path", _OS.path.normcase(_OS.path.normpath(canon)))


def walk_origin_files(
    origin: str,
    heartbeat: Callable[[], None],
    *,
    allowed_extensions: Iterable[str] | None = None,
    excluded_suffixes: Iterable[str] | None = None,
    skip_hidden: bool = False,
    include_dirs: bool = False,
    follow_symlinks: bool = True,
    collect_stat: bool = False,
) -> tuple[list[Any], list[tuple[str, str, str]]]:
    """Iterative scandir traversal with per-entry heartbeat and per-subdir/entry OSError isolation.

    Returns `(items, errors)` where each error is `(failed_path, code, detail)`.
    If `collect_stat=True`, each item is `(full_path, stat_result)`; otherwise `full_path`.
    """
    ext_set = {e.lower() for e in allowed_extensions} if allowed_extensions is not None else None
    excl_tuple = tuple(s.lower() for s in excluded_suffixes) if excluded_suffixes is not None else ()

    items: list[Any] = []
    errors_found: list[tuple[str, str, str]] = []
    visited_dirs: set[tuple[Any, ...]] = set()

    heartbeat()
    try:
        root_st = _OS.stat(origin)
        if not stat.S_ISDIR(root_st.st_mode):
            return [], [(origin, "not_a_directory", f"Path is not a directory: {origin}")]
        visited_dirs.add(_dir_visit_key(origin, root_st, allow_stat_fallback=False))
    except OSError as exc:
        st_err = model_dirs._classify_oserror(exc, origin, origin)
        return [], [(origin, st_err.code, st_err.detail)]

    stack: list[str] = [origin]
    while stack:
        cur_dir = stack.pop()
        heartbeat()
        subdirs: list[str] = []
        file_entries: list[Any] = []
        try:
            with os.scandir(cur_dir) as it:
                heartbeat()
                while True:
                    try:
                        entry = next(it)
                    except StopIteration:
                        break
                    except OSError as exc:
                        st_err = model_dirs._classify_oserror(exc, cur_dir, cur_dir)
                        errors_found.append((cur_dir, st_err.code, st_err.detail))
                        logger.warning("[catalog_scan] Error reading directory '%s': %s", cur_dir, exc)
                        break

                    heartbeat()
                    name = entry.name
                    if skip_hidden and name.startswith("."):
                        continue
                    full_path = os.path.join(cur_dir, name)
                    try:
                        is_lnk = entry.is_symlink()
                    except OSError as exc:
                        st_err = model_dirs._classify_oserror(exc, full_path, full_path)
                        errors_found.append((full_path, st_err.code, st_err.detail))
                        continue

                    if is_lnk:
                        if not follow_symlinks:
                            continue
                        if not model_dirs.is_symlink_target_available(full_path):
                            logger.debug("[catalog_scan] Skipping unavailable symlink: %s", full_path)
                            continue

                    try:
                        est = entry.stat(follow_symlinks=follow_symlinks)
                    except OSError as exc:
                        st_err = model_dirs._classify_oserror(exc, full_path, full_path)
                        errors_found.append((full_path, st_err.code, st_err.detail))
                        logger.warning("[catalog_scan] Skipping unreadable entry '%s': %s", full_path, exc)
                        continue

                    if stat.S_ISDIR(est.st_mode):
                        dir_id = _dir_visit_key(full_path, est, allow_stat_fallback=True)
                        if dir_id not in visited_dirs:
                            visited_dirs.add(dir_id)
                            subdirs.append(full_path)
                            if include_dirs:
                                file_entries.append((full_path, est) if collect_stat else full_path)
                    elif stat.S_ISREG(est.st_mode):
                        lower_name = name.lower()
                        if excl_tuple and any(lower_name.endswith(sfx) for sfx in excl_tuple):
                            continue
                        if ext_set is not None:
                            _, ext = os.path.splitext(lower_name)
                            if ext not in ext_set:
                                continue
                        file_entries.append((full_path, est) if collect_stat else full_path)
        except OSError as exc:
            st_err = model_dirs._classify_oserror(exc, cur_dir, cur_dir)
            errors_found.append((cur_dir, st_err.code, st_err.detail))
            logger.warning("[catalog_scan] Skipping unreadable directory '%s': %s", cur_dir, exc)
            continue

        file_entries.sort(key=lambda x: _natural_sort_key(x[0] if collect_stat else x))
        items.extend(file_entries)
        subdirs.sort(key=_natural_sort_key, reverse=True)
        stack.extend(subdirs)

    return items, errors_found


def _classify_origin_result(
    scope: str,
    origin: str,
    generation: int,
    items: list[Any],
    errors_found: list[tuple[str, str, str]],
    *,
    resolved_origin: str | None = None,
) -> OriginScanResult:
    if not errors_found:
        return OriginScanResult(
            scope=scope,
            origin=origin,
            status="ok",
            items=tuple(items),
            generation=generation,
            detail="Available" if items else "Available (empty)",
            code="ok",
            error_count=0,
            failed_subpaths=(),
            resolved_origin=resolved_origin,
        )

    failed_paths = tuple(dict.fromkeys(p for p, _c, _d in errors_found))
    # Prioritize network/storage disconnect codes
    primary_code = next((c for _p, c, _d in errors_found if c == "network_error"), errors_found[0][1])
    detail = "; ".join(dict.fromkeys(d for _p, _c, d in errors_found[:3]))
    root_failed = any(p == origin for p, _c, _d in errors_found)
    status = "error" if (root_failed or len(items) == 0) else "partial_error"
    return OriginScanResult(
        scope=scope,
        origin=origin,
        status=status,
        items=tuple(items),
        generation=generation,
        detail=detail,
        code=primary_code,
        error_count=len(errors_found),
        failed_subpaths=failed_paths,
        resolved_origin=resolved_origin,
    )


def scan_origins(
    scope: str,
    origins: Sequence[str | None],
    worker_fn: Callable[[str, Callable[[], None], int], OriginScanResult],
    *,
    stall_timeout: float | None = None,
    warn_unavailable: bool = True,
    prune_others: bool = False,
    task_key_extra: Any = None,
) -> list[OriginScanResult]:
    """Scan `origins` concurrently (one isolated task per origin) with stall-progress timeouts.

    - Healthy origins finish immediately even if another origin hangs.
    - Large healthy origins making continuous progress are NOT aborted by total wall time.
    - Timed-out origins stop being waited on after `stall_timeout` seconds of no progress,
      keep their worker from being duplicated while blocked, and discard stale late results.
    - `task_key_extra` differentiates coalescing keys when callers scan the same `(scope, origin)`
      with different filters/options while preserving per-origin health and stall tracking.
    """
    wait_budget = _effective_stall_timeout(stall_timeout)

    normalized_origins: list[tuple[str, str]] = []
    seen_keys: set[str] = set()
    for raw in origins:
        if not raw:
            continue
        raw_s = str(raw).strip()
        if not raw_s:
            continue
        norm = normalize_origin_key(raw_s)
        if not norm or norm in seen_keys:
            continue
        seen_keys.add(norm)
        normalized_origins.append((raw_s, norm))

    new_origin_set = frozenset(origin for _r, origin in normalized_origins)
    origins_changed = False
    if prune_others:
        with _SCAN_LOCK:
            prev_origin_set = _LAST_SCOPE_ORIGINS.get(scope)
            if prev_origin_set is not None and prev_origin_set != new_origin_set:
                origins_changed = True
            _LAST_SCOPE_ORIGINS[scope] = new_origin_set
        prune_removed_origins(scope, [n for _r, n in normalized_origins])

    results_by_origin: dict[str, OriginScanResult] = {}
    active_tasks: list[tuple[str, str, _ScanTask]] = []
    coalesced_shared_origins: list[tuple[str, str]] = []

    for raw_s, origin in normalized_origins:
        key = (scope, origin, task_key_extra)
        if model_dirs.is_uri_path(origin):
            with _SCAN_LOCK:
                gen = _next_generation_locked(key)
                res = OriginScanResult(
                    scope=scope,
                    origin=origin,
                    status="unavailable",
                    items=(),
                    generation=gen,
                    detail="Network URI schemes (e.g. smb://, nfs://) are not directly readable",
                    code="unsupported_uri",
                )
                _record_health_locked(res, in_flight=False)
            if warn_unavailable:
                model_dirs._warn_once(
                    model_dirs.PathStatus(raw_s, origin, "unsupported_uri", False, res.detail, role=scope)
                )
            results_by_origin[origin] = res
            continue

        if not model_dirs._is_nt_path_module() and (model_dirs.is_windows_unc(origin) or model_dirs.is_windows_drive(origin)):
            with _SCAN_LOCK:
                gen = _next_generation_locked(key)
                res = OriginScanResult(
                    scope=scope,
                    origin=origin,
                    status="unavailable",
                    items=(),
                    generation=gen,
                    detail="Windows UNC or drive-letter paths are not directly accessible on POSIX/WSL",
                    code="windows_path_on_posix",
                )
                _record_health_locked(res, in_flight=False)
            if warn_unavailable:
                model_dirs._warn_once(
                    model_dirs.PathStatus(raw_s, origin, "windows_path_on_posix", False, res.detail, role=scope)
                )
            results_by_origin[origin] = res
            continue

        with _SCAN_LOCK:
            existing = _IN_FLIGHT_SCANS.get(key)
            if existing is not None and not existing.done:
                if existing.timed_out:
                    res = OriginScanResult(
                        scope=scope,
                        origin=origin,
                        status="timeout",
                        items=(),
                        generation=existing.generation,
                        detail=f"Previous scan for '{origin}' is still blocked in OS I/O (skipping duplicate worker)",
                        code="timeout",
                        error_count=1,
                        failed_subpaths=(origin,),
                    )
                    _record_health_locked(res, in_flight=True)
                    results_by_origin[origin] = res
                    continue
                if not existing.discarded:
                    existing.waiters += 1
                    active_tasks.append((raw_s, origin, existing))
                    if origins_changed:
                        coalesced_shared_origins.append((raw_s, origin))
                    continue

            stalled_other = _STALLED_ORIGINS.get(origin)
            if stalled_other is not None and not stalled_other.done:
                gen = _next_generation_locked(key)
                res = OriginScanResult(
                    scope=scope,
                    origin=origin,
                    status="timeout",
                    items=(),
                    generation=gen,
                    detail=f"Origin '{origin}' has an active stalled scan in scope '{stalled_other.scope}' (skipping duplicate worker)",
                    code="timeout",
                    error_count=1,
                    failed_subpaths=(origin,),
                )
                _record_health_locked(res, in_flight=True, inherited_stall=(stalled_other.scope != scope))
                results_by_origin[origin] = res
                continue

            max_workers = _effective_max_workers()
            if _BUSY_WORKERS >= max_workers and _RUNNING_TASKS and all(t.timed_out for t in _RUNNING_TASKS):
                gen = _next_generation_locked(key)
                results_by_origin[origin] = OriginScanResult(
                    scope=scope,
                    origin=origin,
                    status="timeout",
                    items=(),
                    generation=gen,
                    detail=f"All {max_workers} catalog scan workers are currently blocked on stalled mounts; skipping '{origin}' without marking it unhealthy",
                    code="pool_busy",
                    error_count=1,
                    failed_subpaths=(),
                )
                continue

            gen = _next_generation_locked(key)

            def _bound_worker(orig: str, hb: Callable[[], None], _gen: int = gen) -> OriginScanResult:
                return worker_fn(orig, hb, _gen)

            task = _ScanTask(scope, origin, gen, _bound_worker, task_key_extra=task_key_extra)
            task.waiters = 1
            if not _enqueue_scan_task_locked(task):
                results_by_origin[origin] = OriginScanResult(
                    scope=scope,
                    origin=origin,
                    status="timeout",
                    items=(),
                    generation=gen,
                    detail=f"Catalog scan queue saturated (limit {_effective_max_queue()}) for '{origin}'",
                    code="pool_busy",
                    error_count=1,
                    failed_subpaths=(),
                )
                continue
            _IN_FLIGHT_SCANS[key] = task
            active_tasks.append((raw_s, origin, task))

    # Wait across all active tasks concurrently using stall-progress deadlines
    pending = list(active_tasks)
    try:
        while pending:
            still_pending: list[tuple[str, str, _ScanTask]] = []
            min_remaining = wait_budget
            now = time.monotonic()

            for raw_s, origin, task in pending:
                if task.done:
                    with _SCAN_LOCK:
                        task.waiters = max(0, task.waiters - 1)
                    if task.result is not None:
                        results_by_origin[origin] = task.result
                    else:
                        results_by_origin[origin] = OriginScanResult(
                            scope=scope,
                            origin=origin,
                            status="timeout" if task.timed_out else "error",
                            items=(),
                            generation=task.generation,
                            detail=f"Scan did not produce a valid result for '{origin}'",
                            code="timeout" if task.timed_out else "network_error",
                            error_count=1,
                            failed_subpaths=(origin,) if not task.discarded else (),
                        )
                    continue

                if task.started:
                    remaining = (task.last_progress + wait_budget) - now
                    if remaining <= 0:
                        with _SCAN_LOCK:
                            # Progress or completion can race the deadline under high CPU load.
                            if not task.done and (task.last_progress + wait_budget > time.monotonic()
                                                  or _IN_FLIGHT_SCANS.get(task.key) is not task):
                                still_pending.append((raw_s, origin, task))
                                min_remaining = 0.0
                                continue
                            if not task.done:
                                task.waiters = max(0, task.waiters - 1)
                                task.timed_out = True
                                _STALLED_ORIGINS[origin] = task
                                timeout_res = OriginScanResult(
                                    scope=scope,
                                    origin=origin,
                                    status="timeout",
                                    items=(),
                                    generation=task.generation,
                                    detail=f"Scan stalled without progress for {wait_budget:.2f}s on '{origin}' (scope: {scope}, possibly slow or unreachable storage)",
                                    code="timeout",
                                    error_count=1,
                                    failed_subpaths=(origin,),
                                )
                                _record_health_locked(timeout_res, in_flight=True)
                                results_by_origin[origin] = timeout_res
                                logger.warning("[catalog_scan] %s", timeout_res.detail)
                                continue
                            task.waiters = max(0, task.waiters - 1)
                        if task.result is not None:
                            results_by_origin[origin] = task.result
                            continue
                else:
                    # Task is still waiting in queue for a worker: do NOT penalize healthy queued origins
                    # while active workers are making progress; only give up if the pool itself stalls/deadlocks,
                    # and NEVER mark an unstarted healthy origin as a downed NAS in `_ORIGIN_HEALTH`.
                    with _SCAN_LOCK:
                        pool_deadlocked = (
                            _BUSY_WORKERS >= _effective_max_workers()
                            and bool(_RUNNING_TASKS)
                            and all(t.timed_out for t in _RUNNING_TASKS)
                        )
                        pool_anchor = max(task.enqueued_at, _LAST_POOL_PROGRESS)
                    remaining = 0.0 if pool_deadlocked else ((pool_anchor + wait_budget) - now)
                    if remaining <= 0:
                        with _SCAN_LOCK:
                            if task.done:
                                task.waiters = max(0, task.waiters - 1)
                                if task.result is not None:
                                    results_by_origin[origin] = task.result
                                    continue
                            elif not task.started:
                                task.waiters = max(0, task.waiters - 1)
                                if task.waiters <= 0:
                                    task.discarded = True
                                    try:
                                        _PENDING_TASKS.remove(task)
                                    except ValueError:
                                        pass
                                    if _IN_FLIGHT_SCANS.get(task.key) is task:
                                        _IN_FLIGHT_SCANS.pop(task.key, None)
                                    with task.cond:
                                        task.result = None
                                        task.done = True
                                        task.cond.notify_all()
                                results_by_origin[origin] = OriginScanResult(
                                    scope=scope,
                                    origin=origin,
                                    status="timeout",
                                    items=(),
                                    generation=task.generation,
                                    detail=f"Catalog scan worker pool stalled before starting '{origin}' (origin not marked unhealthy)",
                                    code="pool_busy",
                                    error_count=1,
                                    failed_subpaths=(),
                                )
                                logger.warning("[catalog_scan] %s", results_by_origin[origin].detail)
                                continue
                            else:
                                # Worker just started this task; compute fresh stall deadline from activation
                                remaining = (task.last_progress + wait_budget) - time.monotonic()

                if remaining < min_remaining:
                    min_remaining = remaining
                still_pending.append((raw_s, origin, task))

            if not still_pending:
                break

            # Wait on the first remaining task's condition for a short slice so fast sibling completions wake promptly
            wait_slice = min(max(0.005, min_remaining), 0.025)
            first_task = still_pending[0][2]
            with first_task.cond:
                if not first_task.done:
                    first_task.cond.wait(timeout=wait_slice)
            pending = still_pending
    finally:
        # Ensure waiter counts are always balanced even if caller is interrupted
        if pending:
            with _SCAN_LOCK:
                for _raw_s, origin, task in pending:
                    if origin not in results_by_origin:
                        task.waiters = max(0, task.waiters - 1)

    # If the configured origin set changed while a shared healthy origin was coalesced
    # onto a pre-change in-flight scan, run one deferred follow-up pass once it finishes
    # so newly created files in the shared origin are immediately visible without
    # duplicating concurrent or stalled workers.
    if coalesced_shared_origins:
        followup_raws = [
            raw_s
            for raw_s, origin in coalesced_shared_origins
            if results_by_origin.get(origin) is not None
            and results_by_origin[origin].status in ("ok", "partial_error")
        ]
        if followup_raws:
            followup_results = scan_origins(
                scope,
                followup_raws,
                worker_fn,
                stall_timeout=wait_budget,
                warn_unavailable=warn_unavailable,
                prune_others=False,
                task_key_extra=task_key_extra,
            )
            for fres in followup_results:
                results_by_origin[fres.origin] = fres

    ordered: list[OriginScanResult] = []
    for raw_s, origin in normalized_origins:
        res = results_by_origin[origin]
        if res.status == "unavailable" and warn_unavailable and res.code != "missing":
            model_dirs._warn_once(model_dirs.PathStatus(raw_s, origin, res.code, False, res.detail, role=scope))
        ordered.append(res)
    return ordered


def scan_file_origins(
    scope: str,
    origins: Sequence[str | None],
    *,
    allowed_extensions: Iterable[str] | None = None,
    excluded_suffixes: Iterable[str] | None = None,
    skip_hidden: bool = False,
    include_dirs: bool = False,
    follow_symlinks: bool = True,
    collect_stat: bool = False,
    stall_timeout: float | None = None,
    warn_unavailable: bool = True,
    prune_others: bool = False,
    entry_builder: Callable[[str, Any, Callable[[], None], str | None], Any] | None = None,
    task_key_extra: Any = None,
) -> list[OriginScanResult]:
    """Probe each root, walk its files, and optionally run per-file metadata/realpath/open builders inside the bounded worker."""
    wait_budget = _effective_stall_timeout(stall_timeout)
    ext_key = tuple(sorted({e.lower() for e in allowed_extensions})) if allowed_extensions is not None else None
    excl_key = tuple(sorted({s.lower() for s in excluded_suffixes})) if excluded_suffixes is not None else ()
    effective_key_extra = (
        ext_key,
        excl_key,
        bool(skip_hidden),
        bool(include_dirs),
        bool(follow_symlinks),
        bool(collect_stat),
        task_key_extra if task_key_extra is not None else (getattr(entry_builder, "__qualname__", None) if entry_builder is not None else None),
    )

    def _worker(origin: str, heartbeat: Callable[[], None], gen: int) -> OriginScanResult:
        heartbeat()
        # Probe root synchronously inside THIS dedicated origin worker (never nesting into probe pool)
        st = model_dirs._probe_path_sync(origin, origin, check_write=False, role=scope, fresh_mounts=False)
        heartbeat()
        if not st.ok:
            return OriginScanResult(
                scope=scope,
                origin=origin,
                status="unavailable",
                items=(),
                generation=gen,
                detail=st.detail,
                code=st.code,
                error_count=1 if st.code != "missing" else 0,
                failed_subpaths=(origin,) if st.code != "missing" else (),
                resolved_origin=st.resolved,
            )
        items, errs = walk_origin_files(
            st.normalized,
            heartbeat,
            allowed_extensions=allowed_extensions,
            excluded_suffixes=excluded_suffixes,
            skip_hidden=skip_hidden,
            include_dirs=include_dirs,
            follow_symlinks=follow_symlinks,
            collect_stat=collect_stat,
        )
        if entry_builder is not None:
            built_items: list[Any] = []
            for raw_item in items:
                heartbeat()
                item_path = raw_item[0] if (collect_stat and isinstance(raw_item, tuple)) else str(raw_item)
                try:
                    built = entry_builder(origin, raw_item, heartbeat, st.resolved)
                except OSError as exc:
                    st_err = model_dirs._classify_oserror(exc, item_path, item_path)
                    errs.append((item_path, st_err.code, st_err.detail))
                    logger.warning("[catalog_scan] Skipping unreadable file '%s': %s", item_path, exc)
                    continue
                if built is not None:
                    built_items.append(built)
                heartbeat()
            items = built_items
        return _classify_origin_result(
            scope,
            origin,
            gen,
            items,
            errs,
            resolved_origin=st.resolved,
        )

    return scan_origins(
        scope,
        origins,
        _worker,
        stall_timeout=wait_budget,
        warn_unavailable=warn_unavailable,
        prune_others=prune_others,
        task_key_extra=effective_key_extra,
    )
