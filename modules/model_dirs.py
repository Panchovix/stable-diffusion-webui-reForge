from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
import errno
import html as _html
import logging
import ntpath
import os
import re
import stat
import threading
import time

from modules import paths_internal

logger = logging.getLogger(__name__)

_OS = os

ROLE_FLAGS = {
    "checkpoint": "ckpt_dir",
    "diffusion_model": "diffusion_models_dir",
    "text_encoder": "text_encoders_dir",
    "vae": "vae_dir",
    "lora": "lora_dir",
    "model_patch": "model_patches_dir",
    "geometry_estimation": "geometry_estimation_dir",
    "detection": "detection_dir",
    "background_removal": "background_removal_dir",
}

ROLE_EXTRA_OPTS = {
    "checkpoint": "extra_ckpt_dirs",
    "diffusion_model": "extra_diffusion_models_dirs",
    "text_encoder": "extra_text_encoders_dirs",
    "vae": "extra_vae_dirs",
    "lora": "extra_lora_dirs",
    "model_patch": "extra_model_patches_dirs",
    "clip_vision": "extra_clip_vision_dirs",
    "audio_encoder": "extra_audio_encoders_dirs",
    "upscaler": "extra_latent_upscale_dirs",
    "geometry_estimation": "extra_geometry_estimation_dirs",
    "detection": "extra_detection_dirs",
    "background_removal": "extra_background_removal_dirs",
}

LEGACY_PATH_OPTS: dict[str, str] = {
    "additional_networks_extra_lora_path": "Legacy Kohya Additional Networks setting (not used by built-in LoRA; preserved untouched in config.json)",
}

_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]+://")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:(?:[\\/]|$)")

_NETWORK_ERRNOS = frozenset(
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

_PERMISSION_ERRNOS = frozenset(
    code
    for name in ("EACCES", "EPERM")
    if (code := getattr(errno, name, None)) is not None
)

_READONLY_ERRNOS = frozenset(
    code
    for name in ("EROFS",)
    if (code := getattr(errno, name, None)) is not None
)

_FSTAB_IGNORED_TARGETS = frozenset(
    {"/", "/boot", "/boot/efi", "/tmp", "/var", "/var/tmp", "/home", "/proc", "/sys", "/dev", "none", "swap"}
)

DEFAULT_PROBE_TIMEOUT = 1.5
DEFAULT_PROBE_TTL = 5.0
_MAX_PROBE_WORKERS = 8
_IDLE_WORKER_TIMEOUT = 30.0

_PROBE_LOCK = threading.RLock()
_PROBE_COND = threading.Condition(_PROBE_LOCK)
_PENDING_TASKS: deque[_ProbeTask] = deque()
_ACTIVE_WORKERS = 0
_IDLE_WORKERS = 0
_BUSY_WORKERS = 0
_WORKER_SEQ = 0
_CACHE_GENERATION = 0
_PROBE_CACHE: dict[tuple[str, bool], tuple[float, PathStatus]] = {}
_PROBE_IN_FLIGHT: dict[tuple[str, bool], _ProbeTask] = {}
_HUNG_MOUNT_ROOTS: dict[str, _ProbeTask] = {}
_WARNED_ISSUES: set[tuple[str, str, str]] = set()

_FSTAB_CACHE: tuple[tuple[int, int, int], tuple[str, ...]] | None = None
_MOUNTS_CACHE: tuple[float, bool, frozenset[str]] | None = None

# Optional deterministic test overrides (None in normal runtime)
_FSTAB_MOUNTPOINTS_OVERRIDE: Sequence[str] | None = None
_ACTIVE_MOUNTS_OVERRIDE: Sequence[str] | None = None
_PROBE_TIMEOUT_OVERRIDE: float | None = None
_PROBE_TTL_OVERRIDE: float | None = None


@dataclass(frozen=True)
class PathStatus:
    raw: str
    normalized: str
    code: str
    ok: bool
    detail: str = ""
    resolved: str | None = None
    ancestor: str | None = None
    mount_root: str | None = None
    role: str | None = None


class _ProbeTask:
    __slots__ = ("cache_key", "mount_root", "fn", "gen", "event", "result", "error", "done", "timed_out")

    def __init__(self, cache_key: tuple[str, bool], mount_root: str | None, fn, gen: int) -> None:
        self.cache_key = cache_key
        self.mount_root = mount_root
        self.fn = fn
        self.gen = gen
        self.event = threading.Event()
        self.result: PathStatus | None = None
        self.error: BaseException | None = None
        self.done = False
        self.timed_out = False


def _probe_worker_loop() -> None:
    global _ACTIVE_WORKERS, _IDLE_WORKERS, _BUSY_WORKERS
    while True:
        with _PROBE_COND:
            while not _PENDING_TASKS:
                _IDLE_WORKERS += 1
                try:
                    notified = _PROBE_COND.wait(timeout=_IDLE_WORKER_TIMEOUT)
                finally:
                    _IDLE_WORKERS = max(0, _IDLE_WORKERS - 1)
                if not _PENDING_TASKS and not notified:
                    _ACTIVE_WORKERS = max(0, _ACTIVE_WORKERS - 1)
                    return
            task = _PENDING_TASKS.popleft()
            _BUSY_WORKERS += 1

        result: PathStatus | None = None
        error: BaseException | None = None
        try:
            result = task.fn()
        except BaseException as exc:
            error = exc
        finally:
            task.result = result
            task.error = error
            task.done = True
            with _PROBE_LOCK:
                _BUSY_WORKERS = max(0, _BUSY_WORKERS - 1)
                if _PROBE_IN_FLIGHT.get(task.cache_key) is task:
                    _PROBE_IN_FLIGHT.pop(task.cache_key, None)
                if task.mount_root and _HUNG_MOUNT_ROOTS.get(task.mount_root) is task:
                    _HUNG_MOUNT_ROOTS.pop(task.mount_root, None)
                if result is not None and task.gen == _CACHE_GENERATION:
                    if result.code in ("missing", "ok_creatable"):
                        _PROBE_CACHE.pop(task.cache_key, None)
                    else:
                        _PROBE_CACHE[task.cache_key] = (time.monotonic(), result)
            task.event.set()


def _submit_probe_task_locked(task: _ProbeTask) -> None:
    """Enqueue `task` and wake an idle worker or start a bounded daemon worker. Caller holds `_PROBE_LOCK`."""
    global _ACTIVE_WORKERS, _WORKER_SEQ
    _PENDING_TASKS.append(task)
    needed = _BUSY_WORKERS + len(_PENDING_TASKS)
    if needed > _ACTIVE_WORKERS and _ACTIVE_WORKERS < _MAX_PROBE_WORKERS:
        _ACTIVE_WORKERS += 1
        _WORKER_SEQ += 1
        t = threading.Thread(
            target=_probe_worker_loop,
            name=f"reforge-path-probe-{_WORKER_SEQ}",
            daemon=True,
        )
        t.start()
    else:
        _PROBE_COND.notify()


def _is_nt_path_module() -> bool:
    path_mod = getattr(os, "path", None)
    if getattr(path_mod, "__name__", "") == "ntpath":
        return True
    return getattr(os, "name", _OS.name) == "nt"


def is_uri_path(path: str) -> bool:
    return bool(path and _URI_SCHEME_RE.match(path))


def is_windows_unc(path: str) -> bool:
    return bool(path and path.startswith("\\\\"))


def is_windows_drive(path: str) -> bool:
    return bool(path and _WINDOWS_DRIVE_RE.match(path))


def is_posix_double_slash_unc(path: str) -> bool:
    return bool(path and path.startswith("//") and not path.startswith("///"))


def is_foreign_or_uri_path(path: str) -> bool:
    if is_uri_path(path):
        return True
    if not _is_nt_path_module() and (is_windows_unc(path) or is_windows_drive(path)):
        return True
    return False


def _strip_matching_quotes(s: str) -> str:
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        return s[1:-1].strip()
    return s


def normalize_config_path(raw: str) -> str:
    """Normalize a single configured path without corrupting URIs or foreign Windows paths on POSIX."""
    s = _strip_matching_quotes(str(raw).strip())
    if not s:
        return ""
    if is_uri_path(s):
        return s
    if not _is_nt_path_module() and (is_windows_unc(s) or is_windows_drive(s)):
        return s
    expanded = _strip_matching_quotes(os.path.expanduser(os.path.expandvars(s)).strip())
    if not expanded:
        return ""
    # Re-validate after environment/tilde expansion so e.g. $SHARE/sub -> smb://... is never mangled into smb:/...
    if is_uri_path(expanded):
        return expanded
    if not _is_nt_path_module() and (is_windows_unc(expanded) or is_windows_drive(expanded)):
        return expanded
    return os.path.normpath(expanded)


def _probe_timeout(timeout: float | None = None) -> float:
    if timeout is not None:
        return max(0.01, float(timeout))
    if _PROBE_TIMEOUT_OVERRIDE is not None:
        return max(0.01, float(_PROBE_TIMEOUT_OVERRIDE))
    return DEFAULT_PROBE_TIMEOUT


def _probe_ttl() -> float:
    if _PROBE_TTL_OVERRIDE is not None:
        return max(0.0, float(_PROBE_TTL_OVERRIDE))
    return DEFAULT_PROBE_TTL


def _get_catalog_scan():
    import sys
    return sys.modules.get("modules.catalog_scan")


def invalidate_probe_cache(*, clear_scan_state: bool = False) -> None:
    """Clear short-lived path probe cache and warning dedup state without unblocking degraded scan origins."""
    global _FSTAB_CACHE, _MOUNTS_CACHE, _CACHE_GENERATION
    with _PROBE_LOCK:
        _CACHE_GENERATION += 1
        _PROBE_CACHE.clear()
        _WARNED_ISSUES.clear()
        _FSTAB_CACHE = None
        _MOUNTS_CACHE = None
    if clear_scan_state:
        cs = _get_catalog_scan()
        if cs is not None:
            cs.prepare_refresh()


def _unescape_mount_path(path: str) -> str:
    return (
        path.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def _read_fstab_mountpoints(*, fresh: bool = False) -> tuple[str, ...]:
    global _FSTAB_CACHE
    if _FSTAB_MOUNTPOINTS_OVERRIDE is not None:
        return tuple(_OS.path.normpath(str(p)) for p in _FSTAB_MOUNTPOINTS_OVERRIDE if p)
    if _is_nt_path_module():
        return ()
    fstab = "/etc/fstab"
    try:
        fst = _OS.stat(fstab)
        sig = (fst.st_mtime_ns, fst.st_ino, fst.st_size)
    except OSError:
        return ()
    if not fresh:
        cached = _FSTAB_CACHE
        if cached is not None and cached[0] == sig:
            return cached[1]
    mounts: list[str] = []
    try:
        with open(fstab, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                parts = stripped.split()
                if len(parts) < 2:
                    continue
                target = _unescape_mount_path(parts[1])
                if not target.startswith("/") or target in _FSTAB_IGNORED_TARGETS:
                    continue
                mounts.append(_OS.path.normpath(target))
    except OSError:
        return ()
    result = tuple(dict.fromkeys(mounts))
    _FSTAB_CACHE = (sig, result)
    return result


def _read_active_mounts(*, fresh: bool = False) -> tuple[bool, frozenset[str]]:
    global _MOUNTS_CACHE
    if _ACTIVE_MOUNTS_OVERRIDE is not None:
        return True, frozenset(_OS.path.normpath(str(p)) for p in _ACTIVE_MOUNTS_OVERRIDE if p)
    if _is_nt_path_module():
        return False, frozenset()
    now = time.monotonic()
    if not fresh:
        cached = _MOUNTS_CACHE
        if cached is not None and (now - cached[0]) < 2.0:
            return cached[1], cached[2]
    mounts: set[str] = set()
    read_ok = False
    for src in ("/proc/self/mountinfo", "/proc/mounts"):
        try:
            with open(src, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    parts = line.split()
                    if src.endswith("mountinfo"):
                        if len(parts) >= 5:
                            mp = _unescape_mount_path(parts[4])
                            mounts.add(_OS.path.normpath(mp))
                    elif len(parts) >= 2:
                        mp = _unescape_mount_path(parts[1])
                        mounts.add(_OS.path.normpath(mp))
            read_ok = True
            break
        except OSError:
            continue
    res = frozenset(mounts)
    _MOUNTS_CACHE = (now, read_ok, res)
    return read_ok, res


def _is_active_mountpoint(mp: str, *, fresh: bool = False, allow_ismount_fallback: bool = True) -> bool:
    norm_mp = _OS.path.normpath(mp)
    has_table, mounts = _read_active_mounts(fresh=fresh)
    if has_table:
        return norm_mp in mounts
    if not allow_ismount_fallback:
        return False
    try:
        return bool(_OS.path.ismount(norm_mp))
    except OSError:
        return False


def _dir_is_empty(path: str) -> bool:
    try:
        with _OS.scandir(path) as it:
            return next(it, None) is None
    except OSError:
        return False


def _find_expected_mount_root(
    norm_path: str,
    *,
    fresh_mounts: bool = False,
    allow_ismount_fallback: bool = True,
) -> tuple[str | None, str]:
    """Return `(mount_root, source)` if `norm_path` sits under a declared or conventional mount root."""
    if _is_nt_path_module():
        nt_target = _OS.path.abspath(norm_path) if getattr(_OS, "name", "") == "nt" else norm_path
        drive, _ = ntpath.splitdrive(nt_target)
        if drive:
            return drive + "\\", "windows_drive"
        return None, ""

    abs_p = _OS.path.abspath(norm_path)

    # 1. Explicit fstab / test-overridden mountpoints (longest match wins)
    fstab_mps = sorted(_read_fstab_mountpoints(fresh=fresh_mounts), key=len, reverse=True)
    for mp in fstab_mps:
        if abs_p == mp or abs_p.startswith(mp + "/"):
            return mp, "fstab"

    # 2. Conventional removable / network mount roots on Linux and macOS
    parts = [p for p in abs_p.split("/") if p]
    if len(parts) >= 4 and parts[0] == "run" and parts[1] == "media":
        return f"/run/media/{parts[2]}/{parts[3]}", "removable_media"
    if len(parts) >= 3 and parts[0] == "media":
        user_level = f"/media/{parts[1]}"
        if _is_active_mountpoint(user_level, fresh=fresh_mounts, allow_ismount_fallback=allow_ismount_fallback):
            return user_level, "removable_media"
        return f"/media/{parts[1]}/{parts[2]}", "removable_media"
    if len(parts) == 2 and parts[0] == "media":
        return f"/media/{parts[1]}", "removable_media"
    if len(parts) >= 2 and parts[0] == "mnt":
        return f"/mnt/{parts[1]}", "mnt"
    if len(parts) >= 2 and parts[0] == "Volumes":
        return f"/Volumes/{parts[1]}", "volumes"
    return None, ""


def _fast_mount_root_hint(norm_path: str) -> str | None:
    """Compute mount root purely from strings + procfs/fstab without ever stat'ing the target."""
    if _is_nt_path_module():
        mp, _ = _find_expected_mount_root(norm_path, fresh_mounts=False, allow_ismount_fallback=False)
        return mp
    mp, _ = _find_expected_mount_root(norm_path, fresh_mounts=False, allow_ismount_fallback=False)
    return mp


def _classify_oserror(
    exc: OSError,
    raw: str,
    norm: str,
    *,
    ancestor: str | None = None,
    mount_root: str | None = None,
    role: str | None = None,
) -> PathStatus:
    err = getattr(exc, "errno", None)
    if err in _READONLY_ERRNOS:
        return PathStatus(raw, norm, "read_only", False, f"Read-only filesystem: {exc}", ancestor=ancestor, mount_root=mount_root, role=role)
    if err in _PERMISSION_ERRNOS:
        return PathStatus(raw, norm, "permission_denied", False, f"Permission denied: {exc}", ancestor=ancestor, mount_root=mount_root, role=role)
    if err in _NETWORK_ERRNOS:
        return PathStatus(raw, norm, "network_error", False, f"Network/storage error ({errno.errorcode.get(err, err)}): {exc}", ancestor=ancestor, mount_root=mount_root, role=role)
    if err == errno.ENOTDIR:
        return PathStatus(raw, norm, "not_a_directory", False, f"Not a directory: {exc}", ancestor=ancestor, mount_root=mount_root, role=role)
    if err == getattr(errno, "ELOOP", None):
        return PathStatus(raw, norm, "broken_symlink", False, f"Symlink loop: {exc}", ancestor=ancestor, mount_root=mount_root, role=role)
    return PathStatus(raw, norm, "missing", False, str(exc), ancestor=ancestor, mount_root=mount_root, role=role)


def _check_mount_root(
    path_to_check: str,
    raw: str,
    norm: str,
    *,
    fresh_mounts: bool,
    role: str | None = None,
) -> tuple[str | None, PathStatus | None]:
    """Validate that any declared (`fstab`) or conventional mount root for `path_to_check` is actually mounted."""
    mount_root, mount_source = _find_expected_mount_root(path_to_check, fresh_mounts=fresh_mounts)
    if mount_root is None:
        return None, None

    if _is_nt_path_module():
        try:
            if not _OS.path.exists(mount_root):
                code = "network_error" if mount_root.startswith("\\\\") else "unmounted"
                return mount_root, PathStatus(
                    raw,
                    norm,
                    code,
                    False,
                    f"Volume or network share '{mount_root}' is not available",
                    mount_root=mount_root,
                    role=role,
                )
        except OSError as exc:
            return mount_root, _classify_oserror(exc, raw, norm, mount_root=mount_root, role=role)
        return mount_root, None

    is_mounted = _is_active_mountpoint(mount_root, fresh=fresh_mounts)

    try:
        lst_mp = _OS.lstat(mount_root)
    except FileNotFoundError:
        return mount_root, PathStatus(
            raw,
            norm,
            "unmounted",
            False,
            f"Volume is not mounted ({mount_source} root missing: {mount_root})",
            mount_root=mount_root,
            role=role,
        )
    except OSError as exc:
        return mount_root, _classify_oserror(exc, raw, norm, mount_root=mount_root, role=role)

    if stat.S_ISLNK(lst_mp.st_mode):
        try:
            st_mp = _OS.stat(mount_root)
        except FileNotFoundError:
            return mount_root, PathStatus(
                raw,
                norm,
                "broken_symlink",
                False,
                f"Mount root symlink is broken: {mount_root}",
                ancestor=mount_root,
                mount_root=mount_root,
                role=role,
            )
        except OSError as exc:
            return mount_root, _classify_oserror(exc, raw, norm, ancestor=mount_root, mount_root=mount_root, role=role)
        if not is_mounted:
            try:
                real_mp = _OS.path.normpath(_OS.path.realpath(mount_root))
                if real_mp != mount_root:
                    is_mounted = _is_active_mountpoint(real_mp, fresh=fresh_mounts)
            except OSError:
                pass
    else:
        st_mp = lst_mp

    if not stat.S_ISDIR(st_mp.st_mode):
        return mount_root, PathStatus(
            raw,
            norm,
            "not_a_directory",
            False,
            f"Mount root is not a directory: {mount_root}",
            ancestor=mount_root,
            mount_root=mount_root,
            role=role,
        )

    # Explicit /etc/fstab mountpoints MUST be actively mounted even if residual files were left under the mountpoint.
    if mount_source == "fstab" and not is_mounted:
        return mount_root, PathStatus(
            raw,
            norm,
            "unmounted",
            False,
            f"Volume declared in fstab is not mounted: {mount_root}",
            ancestor=mount_root,
            mount_root=mount_root,
            role=role,
        )

    # Conventional mount roots (/mnt/<x>, /run/media/<u>/<x>, /media/..., /Volumes/<x>) that are not mounted and empty.
    if not is_mounted and _dir_is_empty(mount_root):
        return mount_root, PathStatus(
            raw,
            norm,
            "unmounted",
            False,
            f"Volume appears unmounted (empty mountpoint directory: {mount_root})",
            ancestor=mount_root,
            mount_root=mount_root,
            role=role,
        )

    return mount_root, None


def _is_writable_dir(path: str, st: os.stat_result | None = None) -> tuple[bool, str, str]:
    """Return `(writable, fail_code, detail)` for an existing directory."""
    if hasattr(_OS, "statvfs") and hasattr(_OS, "ST_RDONLY"):
        try:
            vfs = _OS.statvfs(path)
            if getattr(vfs, "f_flag", 0) & _OS.ST_RDONLY:
                return False, "read_only", f"Directory is on a read-only filesystem: {path}"
        except OSError as exc:
            err = getattr(exc, "errno", None)
            if err in _NETWORK_ERRNOS:
                return False, "network_error", f"Storage/network error checking {path}: {exc}"
            if err in _PERMISSION_ERRNOS:
                return False, "permission_denied", f"Permission denied accessing {path}: {exc}"

    try:
        can_write = _OS.access(path, _OS.W_OK | _OS.X_OK)
    except OSError as exc:
        err = getattr(exc, "errno", None)
        if err in _NETWORK_ERRNOS:
            return False, "network_error", f"Storage/network error checking {path}: {exc}"
        return False, "permission_denied", f"Permission denied accessing {path}: {exc}"

    if not can_write:
        return False, "permission_denied", f"Directory is not writable: {path}"

    # When running tests or services as root, os.access(W_OK) ignores 0555 mode bits;
    # respect explicit read-only directory mode (no write bit for owner/group/other).
    if hasattr(_OS, "geteuid"):
        try:
            if _OS.geteuid() == 0:
                dir_stat = st or _OS.stat(path)
                if (dir_stat.st_mode & 0o222) == 0:
                    return False, "permission_denied", f"Directory has no write permissions (mode {oct(stat.S_IMODE(dir_stat.st_mode))}): {path}"
        except OSError:
            pass

    return True, "ok", ""


def _probe_path_sync(
    raw: str,
    norm: str,
    check_write: bool,
    role: str | None = None,
    *,
    fresh_mounts: bool = False,
) -> PathStatus:
    """Synchronous filesystem probe executed inside the bounded daemon probe worker."""
    # Check POSIX double-slash UNC syntax like //server/share/dir when not present locally
    if not _is_nt_path_module() and is_posix_double_slash_unc(norm):
        try:
            st_unc = _OS.stat(norm)
            if not stat.S_ISDIR(st_unc.st_mode):
                return PathStatus(raw, norm, "not_a_directory", False, f"Path is not a directory: {norm}", role=role)
        except OSError:
            return PathStatus(
                raw,
                norm,
                "windows_path_on_posix",
                False,
                f"UNC-style path '{raw}' is not mounted locally on POSIX; mount the share in the OS and use the local mount path",
                role=role,
            )

    # Check expected mount root for syntactic path before touching deeper components
    mount_root, mp_err = _check_mount_root(norm, raw, norm, fresh_mounts=fresh_mounts, role=role)
    if mp_err is not None:
        return mp_err

    # Probe target itself via lstat + stat
    try:
        lst = _OS.lstat(norm)
    except FileNotFoundError:
        lst = None
    except NotADirectoryError as exc:
        # An intermediate component in norm is a file rather than a directory
        cur = _OS.path.dirname(norm)
        while cur and cur != _OS.path.dirname(cur):
            try:
                cst = _OS.stat(cur)
                if not stat.S_ISDIR(cst.st_mode):
                    return PathStatus(raw, norm, "not_a_directory", False, f"Parent path is not a directory: {cur}", ancestor=cur, mount_root=mount_root, role=role)
                break
            except FileNotFoundError:
                try:
                    clst = _OS.lstat(cur)
                    if stat.S_ISLNK(clst.st_mode):
                        return PathStatus(raw, norm, "broken_symlink", False, f"Broken symlink in parent path: {cur}", ancestor=cur, mount_root=mount_root, role=role)
                except OSError:
                    pass
                cur = _OS.path.dirname(cur)
            except OSError:
                cur = _OS.path.dirname(cur)
        return PathStatus(raw, norm, "not_a_directory", False, f"Not a directory: {exc}", mount_root=mount_root, role=role)
    except OSError as exc:
        return _classify_oserror(exc, raw, norm, mount_root=mount_root, role=role)

    if lst is not None:
        if stat.S_ISLNK(lst.st_mode):
            try:
                st = _OS.stat(norm)
            except FileNotFoundError:
                try:
                    target_hint = _OS.readlink(norm)
                except OSError:
                    target_hint = "?"
                return PathStatus(
                    raw,
                    norm,
                    "broken_symlink",
                    False,
                    f"Broken symlink: {norm} -> {target_hint}",
                    ancestor=norm,
                    mount_root=mount_root,
                    role=role,
                )
            except OSError as exc:
                return _classify_oserror(exc, raw, norm, ancestor=norm, mount_root=mount_root, role=role)
        else:
            st = lst

        if not stat.S_ISDIR(st.st_mode):
            return PathStatus(
                raw,
                norm,
                "not_a_directory",
                False,
                f"Expected a directory, found file: {norm}",
                ancestor=norm,
                mount_root=mount_root,
                role=role,
            )

        try:
            resolved = os.path.realpath(norm)
        except OSError:
            resolved = norm

        # Re-check mount root on the resolved physical target (catches local symlinks pointing into unmounted mounts)
        if not _is_nt_path_module() and resolved and resolved != _OS.path.abspath(norm):
            res_mp, res_mp_err = _check_mount_root(resolved, raw, norm, fresh_mounts=fresh_mounts, role=role)
            if res_mp_err is not None:
                return res_mp_err
            if res_mp and not mount_root:
                mount_root = res_mp

        # Verify directory is actually readable/traversable (forces a real getdents/next inside the bounded worker)
        try:
            with _OS.scandir(norm) as it:
                next(it, None)
        except OSError as exc:
            return _classify_oserror(exc, raw, norm, ancestor=norm, mount_root=mount_root, role=role)

        if check_write:
            writable, wcode, wdetail = _is_writable_dir(norm, st)
            if not writable:
                return PathStatus(raw, norm, wcode, False, wdetail, resolved=resolved, ancestor=norm, mount_root=mount_root, role=role)

        return PathStatus(raw, norm, "ok", True, "Available", resolved=resolved, ancestor=norm, mount_root=mount_root, role=role)

    # Target does not exist: walk up to nearest existing ancestor to classify accurately
    if not _is_nt_path_module():
        abs_norm = _OS.path.abspath(norm)
        dirname_fn = _OS.path.dirname
        is_rel_without_drive = False
    elif getattr(_OS, "name", "") == "nt":
        abs_norm = _OS.path.abspath(norm)
        dirname_fn = ntpath.dirname
        is_rel_without_drive = not ntpath.isabs(abs_norm) and not ntpath.splitdrive(abs_norm)[0]
    else:
        abs_norm = norm
        dirname_fn = ntpath.dirname
        is_rel_without_drive = not ntpath.isabs(abs_norm) and not ntpath.splitdrive(abs_norm)[0]

    cur = dirname_fn(abs_norm)
    if not cur and is_rel_without_drive:
        cur = "."
    seen_ancestors: set[str] = set()
    ancestor: str | None = None
    ancestor_st: os.stat_result | None = None
    while cur and cur not in seen_ancestors:
        seen_ancestors.add(cur)
        try:
            a_lst = _OS.lstat(cur)
        except FileNotFoundError:
            nxt = dirname_fn(cur)
            if not nxt and cur != "." and is_rel_without_drive:
                nxt = "."
            if nxt == cur:
                break
            cur = nxt
            continue
        except OSError as exc:
            return _classify_oserror(exc, raw, norm, ancestor=cur, mount_root=mount_root, role=role)

        if stat.S_ISLNK(a_lst.st_mode):
            try:
                a_st = _OS.stat(cur)
            except FileNotFoundError:
                try:
                    target_hint = _OS.readlink(cur)
                except OSError:
                    target_hint = "?"
                return PathStatus(
                    raw,
                    norm,
                    "broken_symlink",
                    False,
                    f"Broken symlink in parent path: {cur} -> {target_hint}",
                    ancestor=cur,
                    mount_root=mount_root,
                    role=role,
                )
            except OSError as exc:
                return _classify_oserror(exc, raw, norm, ancestor=cur, mount_root=mount_root, role=role)
        else:
            a_st = a_lst

        if not stat.S_ISDIR(a_st.st_mode):
            return PathStatus(
                raw,
                norm,
                "not_a_directory",
                False,
                f"Parent path is a file, not a directory: {cur}",
                ancestor=cur,
                mount_root=mount_root,
                role=role,
            )

        ancestor = cur
        ancestor_st = a_st
        break

    # Verify the resolved physical path of the nearest existing ancestor (catches symlinks to unmounted mounts)
    resolved_target: str | None = None
    if ancestor is not None and not _is_nt_path_module():
        try:
            resolved_ancestor = _OS.path.realpath(ancestor)
        except OSError:
            resolved_ancestor = ancestor
        if resolved_ancestor:
            try:
                rel_tail = _OS.path.relpath(abs_norm, _OS.path.abspath(ancestor))
                resolved_target = _OS.path.normpath(_OS.path.join(resolved_ancestor, rel_tail))
            except ValueError:
                resolved_target = resolved_ancestor
            for candidate in (resolved_target, resolved_ancestor):
                res_mp, res_mp_err = _check_mount_root(candidate, raw, norm, fresh_mounts=fresh_mounts, role=role)
                if res_mp_err is not None:
                    return res_mp_err
                if res_mp and not mount_root:
                    mount_root = res_mp

    if not check_write:
        return PathStatus(
            raw,
            norm,
            "missing",
            False,
            f"Directory does not exist: {norm}",
            ancestor=ancestor,
            mount_root=mount_root,
            role=role,
        )

    if ancestor is None:
        return PathStatus(
            raw,
            norm,
            "missing",
            False,
            f"No existing parent directory found for: {norm}",
            mount_root=mount_root,
            role=role,
        )

    writable, wcode, wdetail = _is_writable_dir(ancestor, ancestor_st)
    if not writable:
        return PathStatus(
            raw,
            norm,
            wcode,
            False,
            f"{wdetail} (cannot create {norm})",
            ancestor=ancestor,
            mount_root=mount_root,
            role=role,
        )

    return PathStatus(
        raw,
        norm,
        "ok_creatable",
        True,
        f"Will be created under {ancestor}",
        resolved=resolved_target,
        ancestor=ancestor,
        mount_root=mount_root,
        role=role,
    )


def probe_path(
    raw: str | None,
    *,
    check_write: bool = False,
    role: str | None = None,
    timeout: float | None = None,
    force_refresh: bool = False,
) -> PathStatus:
    """Validate a single path with bounded timeout and short TTL cache (never hangs on dead SMB)."""
    raw_str = "" if raw is None else str(raw).strip()
    if not raw_str:
        return PathStatus(raw_str, "", "invalid", False, "Empty path", role=role)

    norm = normalize_config_path(raw_str)
    if not norm:
        return PathStatus(raw_str, "", "invalid", False, "Empty path", role=role)

    if is_uri_path(norm):
        return PathStatus(
            raw_str,
            norm,
            "unsupported_uri",
            False,
            "Network URI schemes (e.g. smb://, nfs://) are not directly readable; mount the share in the OS and provide the mounted local directory (or \\\\server\\share on Windows)",
            role=role,
        )

    if not _is_nt_path_module() and (is_windows_unc(norm) or is_windows_drive(norm)):
        return PathStatus(
            raw_str,
            norm,
            "windows_path_on_posix",
            False,
            "Windows UNC or drive-letter paths are not directly accessible on POSIX/WSL; mount the share or drive in Linux/WSL (e.g. /mnt/...) and provide that path",
            role=role,
        )

    if not check_write and not force_refresh:
        cs = _get_catalog_scan()
        if cs is not None:
            origin_prob = cs.get_origin_problem(norm)
            if origin_prob is not None:
                prob_code, prob_detail = origin_prob
                return PathStatus(
                    raw_str,
                    norm,
                    prob_code,
                    False,
                    prob_detail,
                    mount_root=_fast_mount_root_hint(norm),
                    role=role,
                )

    cache_key = (norm, bool(check_write))
    ttl = _probe_ttl()
    now = time.monotonic()
    mount_root_hint = _fast_mount_root_hint(norm)
    fresh_mounts = bool(force_refresh or check_write)

    with _PROBE_LOCK:
        if not force_refresh and ttl > 0:
            cached = _PROBE_CACHE.get(cache_key)
            if cached is not None and (now - cached[0]) < ttl:
                st = cached[1]
                # Never trust a cached positive write permission: volumes can be unmounted or remounted RO between calls
                if not (check_write and st.ok):
                    return PathStatus(
                        raw_str,
                        st.normalized,
                        st.code,
                        st.ok,
                        st.detail,
                        resolved=st.resolved,
                        ancestor=st.ancestor,
                        mount_root=st.mount_root,
                        role=role or st.role,
                    )

        task: _ProbeTask | None = None
        existing_task = _PROBE_IN_FLIGHT.get(cache_key)
        if existing_task is not None:
            if not existing_task.done:
                if existing_task.timed_out:
                    return PathStatus(
                        raw_str,
                        norm,
                        "timeout",
                        False,
                        f"Path probe is still blocked (possible hung network mount): {norm}",
                        mount_root=mount_root_hint,
                        role=role,
                    )
                # Coalesce concurrent callers onto the in-flight probe without spawning extra workers
                task = existing_task
            else:
                _PROBE_IN_FLIGHT.pop(cache_key, None)

        if task is None:
            if mount_root_hint:
                hung_mp_task = _HUNG_MOUNT_ROOTS.get(mount_root_hint)
                if hung_mp_task is not None:
                    if not hung_mp_task.done:
                        return PathStatus(
                            raw_str,
                            norm,
                            "timeout",
                            False,
                            f"Mount '{mount_root_hint}' has an active blocked probe (possible hung network mount): {norm}",
                            mount_root=mount_root_hint,
                            role=role,
                        )
                    _HUNG_MOUNT_ROOTS.pop(mount_root_hint, None)

            if _BUSY_WORKERS >= _MAX_PROBE_WORKERS:
                return PathStatus(
                    raw_str,
                    norm,
                    "timeout",
                    False,
                    f"All {_MAX_PROBE_WORKERS} path probe workers are currently blocked on slow/hung mounts: {norm}",
                    mount_root=mount_root_hint,
                    role=role,
                )

            task = _ProbeTask(
                cache_key=cache_key,
                mount_root=mount_root_hint,
                fn=lambda: _probe_path_sync(raw_str, norm, bool(check_write), role, fresh_mounts=fresh_mounts),
                gen=_CACHE_GENERATION,
            )
            _PROBE_IN_FLIGHT[cache_key] = task
            _submit_probe_task_locked(task)

    wait_sec = _probe_timeout(timeout)
    finished = task.event.wait(timeout=wait_sec)
    if not finished:
        timeout_res = PathStatus(
            raw_str,
            norm,
            "timeout",
            False,
            f"Timed out after {wait_sec:.2f}s checking path (possible disconnected SMB/NFS/FUSE mount): {norm}",
            mount_root=mount_root_hint,
            role=role,
        )
        with _PROBE_LOCK:
            if not task.done:
                task.timed_out = True
                if task.gen == _CACHE_GENERATION:
                    _PROBE_CACHE[cache_key] = (time.monotonic(), timeout_res)
                if mount_root_hint:
                    _HUNG_MOUNT_ROOTS[mount_root_hint] = task
            elif task.result is not None:
                return PathStatus(
                    raw_str,
                    task.result.normalized,
                    task.result.code,
                    task.result.ok,
                    task.result.detail,
                    resolved=task.result.resolved,
                    ancestor=task.result.ancestor,
                    mount_root=task.result.mount_root,
                    role=role or task.result.role,
                )
        return timeout_res

    if task.error is not None:
        err_res = PathStatus(raw_str, norm, "network_error", False, f"Error checking path: {task.error}", mount_root=mount_root_hint, role=role)
        with _PROBE_LOCK:
            if task.gen == _CACHE_GENERATION:
                _PROBE_CACHE[cache_key] = (time.monotonic(), err_res)
        return err_res

    assert task.result is not None
    res = task.result
    if res.raw == raw_str and res.role == (role or res.role):
        return res
    return PathStatus(
        raw_str,
        res.normalized,
        res.code,
        res.ok,
        res.detail,
        resolved=res.resolved,
        ancestor=res.ancestor,
        mount_root=res.mount_root,
        role=role if role is not None else res.role,
    )


def _candidate_volume_status(candidate: str, *, fresh: bool = False) -> tuple[bool, str, str]:
    """Return `(ok, code, detail)` checking only mount/fstab/hung state for `candidate` (never lists directory)."""
    if not candidate:
        return False, "invalid", "Empty path"
    if is_uri_path(candidate):
        return False, "unsupported_uri", f"Unsupported URI scheme: {candidate}"
    if not _is_nt_path_module() and (is_windows_unc(candidate) or is_windows_drive(candidate)):
        return False, "windows_path_on_posix", f"Windows path is not accessible on POSIX: {candidate}"
    if not _is_nt_path_module() and is_posix_double_slash_unc(candidate):
        return False, "windows_path_on_posix", f"UNC-style path is not mounted locally on POSIX: {candidate}"

    mp, src = _find_expected_mount_root(candidate, fresh_mounts=fresh, allow_ismount_fallback=False)
    if not mp:
        return True, "ok", ""
    with _PROBE_LOCK:
        hung = _HUNG_MOUNT_ROOTS.get(mp)
        if hung is not None and not hung.done:
            return False, "timeout", f"Mount '{mp}' has an active blocked probe"
    if _is_nt_path_module():
        try:
            if not _OS.path.exists(mp):
                code = "network_error" if mp.startswith("\\\\") else "unmounted"
                return False, code, f"Volume '{mp}' is not available"
        except OSError as exc:
            return False, "network_error", str(exc)
        return True, "ok", ""

    is_mounted = _is_active_mountpoint(mp, fresh=fresh, allow_ismount_fallback=False)
    if src == "fstab" and not is_mounted:
        return False, "unmounted", f"Volume declared in fstab is not mounted: {mp}"
    if not is_mounted and _dir_is_empty(mp):
        return False, "unmounted", f"Volume appears unmounted (empty mountpoint directory: {mp})"
    return True, "ok", ""


def is_path_volume_available(path: str | None, *, fresh: bool = False) -> bool:
    """Return False if `path` (or its symlink/realpath target) sits under an unmounted, hung, or blocked origin."""
    if not path:
        return False
    raw_str = str(path).strip()
    if not raw_str:
        return False
    norm = normalize_config_path(raw_str)
    if is_uri_path(norm) or (not _is_nt_path_module() and (is_windows_unc(norm) or is_windows_drive(norm) or is_posix_double_slash_unc(norm))):
        return False
    cs = _get_catalog_scan()
    if cs is not None and cs.find_blocked_origin_for_path(norm) is not None:
        return False
    ok, _code, _detail = _candidate_volume_status(norm, fresh=fresh)
    if not ok:
        return False
    if _is_nt_path_module():
        return True
    try:
        if _OS.path.islink(norm):
            raw_target = _OS.readlink(norm)
            joined = raw_target if _OS.path.isabs(raw_target) else _OS.path.normpath(_OS.path.join(_OS.path.dirname(_OS.path.abspath(norm)), raw_target))
            if cs is not None and cs.find_blocked_origin_for_path(joined) is not None:
                return False
            ok_j, _, _ = _candidate_volume_status(joined, fresh=fresh)
            if not ok_j:
                return False
        real = _OS.path.realpath(norm)
    except OSError:
        return False
    if real != _OS.path.abspath(norm):
        if cs is not None and cs.find_blocked_origin_for_path(real) is not None:
            return False
        ok_r, _, _ = _candidate_volume_status(real, fresh=fresh)
        if not ok_r:
            return False
    return True


def ensure_file_volume_available(path: str | None, *, label: str = "model file", fresh: bool = True) -> None:
    """Raise a typed OSError before reading a file if its volume (or symlink target's volume) is unmounted/unavailable/blocked."""
    if not path:
        raise FileNotFoundError(errno.ENOENT, f"Empty {label} path", "")
    raw_str = str(path).strip()
    norm = normalize_config_path(raw_str)
    if is_uri_path(norm):
        st = PathStatus(raw_str, norm, "unsupported_uri", False, f"Unsupported URI scheme: {norm}", role=label)
        raise _status_to_exception(st, label, action="read")
    if not _is_nt_path_module() and (is_windows_unc(norm) or is_windows_drive(norm) or is_posix_double_slash_unc(norm)):
        st = PathStatus(raw_str, norm, "windows_path_on_posix", False, f"Windows/UNC path is not accessible on POSIX: {norm}", role=label)
        raise _status_to_exception(st, label, action="read")
    cs = _get_catalog_scan()
    if cs is not None:
        blocked = cs.find_blocked_origin_for_path(norm)
        if blocked is not None:
            _b_root, b_code, b_detail = blocked
            st = PathStatus(raw_str, norm, b_code, False, b_detail, role=label)
            raise _status_to_exception(st, label, action="read")
    ok, code, detail = _candidate_volume_status(norm, fresh=fresh)
    if not ok:
        st = PathStatus(raw_str, norm, code, False, detail, role=label)
        raise _status_to_exception(st, label, action="read")
    if _is_nt_path_module():
        return
    try:
        if _OS.path.islink(norm):
            raw_target = _OS.readlink(norm)
            joined = raw_target if _OS.path.isabs(raw_target) else _OS.path.normpath(_OS.path.join(_OS.path.dirname(_OS.path.abspath(norm)), raw_target))
            if cs is not None:
                blocked_j = cs.find_blocked_origin_for_path(joined)
                if blocked_j is not None:
                    _b_root, b_code, b_detail = blocked_j
                    st = PathStatus(raw_str, norm, b_code, False, b_detail, role=label)
                    raise _status_to_exception(st, label, action="read")
            ok_j, code_j, detail_j = _candidate_volume_status(joined, fresh=fresh)
            if not ok_j:
                st = PathStatus(raw_str, norm, code_j, False, detail_j, role=label)
                raise _status_to_exception(st, label, action="read")
        real = _OS.path.realpath(norm)
    except OSError as exc:
        if exc.errno == errno.ENOENT:
            raise
        st = _classify_oserror(exc, raw_str, norm, role=label)
        raise _status_to_exception(st, label, action="read") from exc
    if real != _OS.path.abspath(norm):
        if cs is not None:
            blocked_r = cs.find_blocked_origin_for_path(real)
            if blocked_r is not None:
                _b_root, b_code, b_detail = blocked_r
                st = PathStatus(raw_str, norm, b_code, False, b_detail, role=label)
                raise _status_to_exception(st, label, action="read")
        ok_r, code_r, detail_r = _candidate_volume_status(real, fresh=fresh)
        if not ok_r:
            st = PathStatus(raw_str, norm, code_r, False, detail_r, role=label)
            raise _status_to_exception(st, label, action="read")


def is_symlink_target_available(path: str) -> bool:
    """Fast check for symlink entries encountered during directory traversal.

    Rejects broken symlinks, symlink loops, symlinks pointing into blocked/timed-out
    scan origins, and symlinks pointing into unmounted fstab/empty mount roots
    (even if residual files exist under the mountpoint), while keeping symlinks to
    mounted volumes and normal local paths.
    """
    if _is_nt_path_module():
        try:
            _OS.stat(path)
            return True
        except OSError:
            return False

    try:
        raw_target = _OS.readlink(path)
    except OSError:
        return False

    if not _OS.path.isabs(raw_target):
        joined = _OS.path.normpath(_OS.path.join(_OS.path.dirname(_OS.path.abspath(path)), raw_target))
    else:
        joined = _OS.path.normpath(raw_target)

    cs = _get_catalog_scan()
    if cs is not None and cs.find_blocked_origin_for_path(joined) is not None:
        return False

    ok_j, _, _ = _candidate_volume_status(joined, fresh=False)
    if not ok_j:
        return False

    try:
        real = _OS.path.realpath(path)
    except OSError:
        return False

    if real != joined:
        if cs is not None and cs.find_blocked_origin_for_path(real) is not None:
            return False
        ok_r, _, _ = _candidate_volume_status(real, fresh=False)
        if not ok_r:
            return False

    try:
        _OS.stat(path)
        return True
    except OSError:
        return False


def _warn_once(status: PathStatus, *, context: str = "model dir") -> None:
    if status.ok:
        return
    key = (status.role or context, status.normalized or status.raw, status.code)
    with _PROBE_LOCK:
        if key in _WARNED_ISSUES:
            return
        _WARNED_ISSUES.add(key)
    scope = f"{context} ({status.role})" if status.role else context
    logger.warning("[model_dirs] Skipping unavailable %s '%s' [%s]: %s", scope, status.raw, status.code, status.detail)


def dedupe_real(paths_list: Sequence[str | None]) -> list[str]:
    """Deduplicate path strings without blocking MainThread on uncached filesystem syscalls."""
    out: list[str] = []
    seen: set[str] = set()
    nt_mode = _is_nt_path_module()
    for raw in paths_list:
        if not raw:
            continue
        p = str(raw).strip()
        if not p:
            continue
        if is_uri_path(p) or (not nt_mode and (is_windows_unc(p) or is_windows_drive(p))):
            key = f"raw:{p}"
        elif nt_mode:
            try:
                key = f"nt:{os.path.normcase(os.path.normpath(p))}"
            except Exception:
                key = f"nt:{p.lower()}"
        else:
            norm = normalize_config_path(p)
            with _PROBE_LOCK:
                cached = _PROBE_CACHE.get((norm, False))
            if cached is not None and cached[1].resolved:
                key = f"real:{cached[1].resolved}"
            else:
                # Pure string normalization (abspath never stat's target paths, preventing MainThread hangs on dead mounts)
                key = f"abs:{_OS.path.abspath(norm)}"
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def parse_extra_dirs(raw: str | Sequence[str] | None) -> list[str]:
    """Parse newline-separated or sequence extra model directories, preserving spaces, URIs, and Windows UNC paths."""
    if raw is None:
        return []
    entries: list[str] = []
    if isinstance(raw, str):
        chunks = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    elif isinstance(raw, Sequence):
        chunks = [str(item) for item in raw if item is not None]
    else:
        return []

    for line in chunks:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        norm = normalize_config_path(s)
        if not norm:
            continue
        entries.append(norm)
    return dedupe_real(entries)


def filter_available_dirs(
    paths_list: Sequence[str | None],
    *,
    role: str | None = None,
    warn: bool = True,
    force_refresh: bool = False,
) -> list[str]:
    """Return only currently accessible directories from `paths_list`, warning once per unavailable root."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in paths_list:
        if not raw:
            continue
        st = probe_path(raw, check_write=False, role=role, force_refresh=force_refresh)
        if not st.ok:
            if warn:
                _warn_once(st)
            continue
        key = st.resolved or st.normalized
        if key not in seen:
            seen.add(key)
            out.append(st.normalized)
    return out


def unavailable_dirs(
    paths_list: Sequence[str | None],
    *,
    role: str | None = None,
    force_refresh: bool = False,
) -> list[PathStatus]:
    """Return `PathStatus` items for all entries in `paths_list` that are not currently available."""
    bad: list[PathStatus] = []
    for raw in paths_list:
        if not raw:
            continue
        st = probe_path(raw, check_write=False, role=role, force_refresh=force_refresh)
        if not st.ok:
            bad.append(st)
    return bad


def _status_to_exception(status: PathStatus, label: str, *, action: str = "write") -> OSError:
    prep = "from" if action == "read" else "to"
    msg = f"Cannot {action} {label} {prep} '{status.raw}' [{status.code}]: {status.detail}"
    if status.code in ("permission_denied", "read_only"):
        return PermissionError(errno.EACCES if status.code == "permission_denied" else errno.EROFS, msg, status.raw)
    if status.code == "not_a_directory":
        return NotADirectoryError(errno.ENOTDIR, msg, status.raw)
    if status.code in ("broken_symlink", "unmounted", "missing"):
        return FileNotFoundError(errno.ENOENT, msg, status.raw)
    if status.code == "timeout":
        return TimeoutError(msg)
    if status.code == "network_error":
        return OSError(errno.EIO, msg, status.raw)
    return OSError(msg)


def validate_output_dir(
    path: str | None,
    *,
    label: str = "output",
    create: bool = False,
    force_refresh: bool = True,
) -> PathStatus:
    """Validate an output/temp/cache directory live before generation or write without creating under unmounted mounts."""
    st = probe_path(path, check_write=True, role=label, force_refresh=force_refresh)
    if not st.ok:
        raise _status_to_exception(st, label)
    if create and st.code == "ok_creatable":
        try:
            _OS.makedirs(st.normalized, exist_ok=True)
        except OSError as exc:
            err_st = _classify_oserror(exc, st.raw, st.normalized, ancestor=st.ancestor, mount_root=st.mount_root, role=label)
            raise _status_to_exception(err_st, label) from exc
    return st


def safe_makedirs_if_available(path: str | None, *, label: str = "model directory") -> bool:
    """Create `path` only if its volume/parent is live-verified available and writable; never create under unmounted mountpoints."""
    if not path:
        return False
    st = probe_path(path, check_write=True, role=label, force_refresh=True)
    if st.code == "ok":
        return True
    if st.code == "ok_creatable":
        try:
            _OS.makedirs(st.normalized, exist_ok=True)
            return True
        except OSError as exc:
            err_st = _classify_oserror(exc, st.raw, st.normalized, ancestor=st.ancestor, mount_root=st.mount_root, role=label)
            _warn_once(err_st, context=label)
            return False
    _warn_once(st, context=label)
    return False


def safe_statvfs_namemax(path: str, default: int = 255) -> int:
    """Return filesystem max filename length safely across network/FUSE/Windows filesystems."""
    if not hasattr(_OS, "statvfs"):
        return default
    try:
        val = int(_OS.statvfs(path).f_namemax)
        return val if val > 0 else default
    except OSError:
        return default


def normalize_multi_dir_cmd_opts(cmd_opts) -> None:
    """Normalize multi-value CLI directory flags while keeping single-str primary attributes."""
    specs = (
        ("ckpt_dir", None),
        ("vae_dir", None),
        ("lora_dir", os.path.join(paths_internal.models_path, "Lora")),
    )
    primaries = {}
    for attr, default_single in specs:
        raw = getattr(cmd_opts, attr, None)
        if isinstance(raw, (list, tuple)):
            dirs = dedupe_real([normalize_config_path(str(x)) for x in raw if x])
        elif raw:
            dirs = dedupe_real([normalize_config_path(str(raw))])
        elif default_single:
            dirs = dedupe_real([default_single])
        else:
            dirs = []
        primary = dirs[0] if dirs else None
        setattr(cmd_opts, attr, primary)
        setattr(cmd_opts, f"{attr}s", dirs)
        primaries[attr] = primary
    setattr(cmd_opts, "_multi_dir_primaries", primaries)


def cmd_dir_list(attr: str, default: str | None = None, cmd_opts=None) -> list[str]:
    """Return all configured CLI directories for `attr`, respecting test mocks on the primary attribute."""
    if cmd_opts is None:
        from modules import shared
        cmd_opts = shared.cmd_opts

    val = getattr(cmd_opts, attr, None)
    if isinstance(val, (list, tuple)):
        return dedupe_real([normalize_config_path(str(x)) for x in val if x])

    primaries = getattr(cmd_opts, "_multi_dir_primaries", {})
    if attr in primaries and val != primaries[attr]:
        return dedupe_real([normalize_config_path(str(val))]) if val else []

    multi = getattr(cmd_opts, f"{attr}s", None)
    if isinstance(multi, (list, tuple)) and multi:
        return dedupe_real([normalize_config_path(str(x)) for x in multi if x])

    if val:
        return dedupe_real([normalize_config_path(str(val))])
    return dedupe_real([default]) if default else []


def extra_setting_dirs(opt_key: str) -> list[str]:
    """Read and parse extra model directories from `shared.opts`, returning `[]` before init."""
    from modules import shared
    opts = getattr(shared, "opts", None)
    if opts is None:
        return []
    return parse_extra_dirs(getattr(opts, opt_key, ""))


def ckpt_extra_dirs() -> list[str]:
    return dedupe_real([*cmd_dir_list("ckpt_dir"), *extra_setting_dirs("extra_ckpt_dirs")])


def diffusion_models_dirs() -> list[str]:
    return dedupe_real([*cmd_dir_list("diffusion_models_dir"), *extra_setting_dirs("extra_diffusion_models_dirs")])


def text_encoders_dirs() -> list[str]:
    return dedupe_real([*cmd_dir_list("text_encoders_dir"), *extra_setting_dirs("extra_text_encoders_dirs")])


def vae_dirs() -> list[str]:
    return dedupe_real([*cmd_dir_list("vae_dir"), *extra_setting_dirs("extra_vae_dirs")])


def lora_dirs() -> list[str]:
    default_lora = os.path.join(paths_internal.models_path, "Lora")
    return dedupe_real([*cmd_dir_list("lora_dir", default=default_lora), *extra_setting_dirs("extra_lora_dirs")])


def controlnet_extra_dirs() -> list[str]:
    return dedupe_real([*cmd_dir_list("controlnet_dir"), *extra_setting_dirs("control_net_models_path")])


def extra_dirs_for_role(role: str) -> list[str]:
    if role == "lora":
        return lora_dirs()
    flag = ROLE_FLAGS.get(role, "")
    opt = ROLE_EXTRA_OPTS.get(role, "")
    return dedupe_real([
        *(cmd_dir_list(flag) if flag else ()),
        *(extra_setting_dirs(opt) if opt else ()),
    ])


def extra_model_roots() -> list[str]:
    """Return unique existing parent directories derived from configured extra model directories."""
    raw_dirs: list[str] = []
    for flag in ROLE_FLAGS.values():
        raw_dirs.extend(cmd_dir_list(flag))
    for opt in ROLE_EXTRA_OPTS.values():
        raw_dirs.extend(extra_setting_dirs(opt))
    raw_dirs.extend(extra_setting_dirs("control_net_models_path"))

    parents: list[str] = []
    for d in raw_dirs:
        if is_foreign_or_uri_path(d):
            continue
        norm = normalize_config_path(d)
        parent = os.path.dirname(norm)
        if parent and parent != os.path.dirname(parent):
            st = probe_path(parent, check_write=False)
            if st.ok:
                parents.append(parent)
    return dedupe_real(parents)


def extension_model_dirs(*subdirs: str, extra_opt: str | None = None, roles: Sequence[str] = ()) -> list[str]:
    """Discover existing model directories for an extension across local models_path, extra_opt, sibling roots, and roles."""
    from modules import shared

    local_base = getattr(shared, "models_path", None) or paths_internal.models_path
    candidates: list[str] = []
    for sub in subdirs:
        candidates.append(os.path.join(local_base, sub))
    if extra_opt:
        candidates.extend(extra_setting_dirs(extra_opt))
    for root in extra_model_roots():
        for sub in subdirs:
            candidates.append(os.path.join(root, sub))
    for role in roles:
        candidates.extend(extra_dirs_for_role(role))
    return filter_available_dirs(candidates, warn=False)


def matching_root(abspath: str, roots: Sequence[str | None]) -> str | None:
    """Return the deepest candidate root containing `abspath`, safe across sibling prefixes and drives."""
    target = os.path.abspath(abspath)
    candidates = sorted(
        {os.path.abspath(r) for r in roots if r and not is_foreign_or_uri_path(str(r))},
        key=len,
        reverse=True,
    )
    for root in candidates:
        try:
            if os.path.commonpath([root, target]) == root:
                return root
        except ValueError:
            continue
    return None


def relpath_from_roots(abspath: str, roots: Sequence[str | None]) -> str | None:
    """Return `abspath` relative to the deepest matching root in `roots`, or `None`."""
    root = matching_root(abspath, roots)
    if root is None:
        return None
    return os.path.relpath(os.path.abspath(abspath), root)


def status_summary(*, force_refresh: bool = False) -> dict[str, list[dict[str, str]]]:
    """Inspect active configured model/output/temp directories and distinguish legacy config keys."""
    from modules import shared, ui_tempdir

    if force_refresh:
        invalidate_probe_cache(clear_scan_state=False)

    cs = _get_catalog_scan()
    inputs_report: list[dict[str, str]] = []
    seen_inputs: set[tuple[str, str]] = set()

    def _add_input(source_label: str, path_val: str, role_name: str) -> None:
        key = (source_label, path_val)
        if key in seen_inputs:
            return
        seen_inputs.add(key)
        st = probe_path(path_val, check_write=False, role=role_name, force_refresh=force_refresh)
        code = st.code
        ok_flag = st.ok
        detail = st.detail
        if cs is not None and st.normalized:
            origin_prob = cs.get_origin_problem(st.normalized)
            if origin_prob is not None and st.ok:
                code, detail = origin_prob
                ok_flag = False
        inputs_report.append({
            "source": source_label,
            "role": role_name,
            "path": st.raw,
            "code": code,
            "ok": "true" if ok_flag else "false",
            "detail": detail,
        })

    for role_name in ROLE_EXTRA_OPTS:
        flag = ROLE_FLAGS.get(role_name)
        if flag:
            default_val = os.path.join(paths_internal.models_path, "Lora") if role_name == "lora" else None
            for p in cmd_dir_list(flag, default=default_val):
                _add_input(f"--{flag.replace('_', '-')}", p, role_name)
        opt_key = ROLE_EXTRA_OPTS[role_name]
        for p in extra_setting_dirs(opt_key):
            _add_input(opt_key, p, role_name)

    for p in cmd_dir_list("controlnet_dir"):
        _add_input("--controlnet-dir", p, "controlnet")
    for p in extra_setting_dirs("control_net_models_path"):
        _add_input("control_net_models_path", p, "controlnet")
    for p in cmd_dir_list("controlnet_preprocessor_models_dir"):
        _add_input("--controlnet-preprocessor-models-dir", p, "controlnet_preprocessor")
    for p in extra_setting_dirs("control_net_modules_path"):
        _add_input("control_net_modules_path", p, "controlnet_preprocessor")

    outputs_report: list[dict[str, str]] = []
    opts = getattr(shared, "opts", None)
    if opts is not None:
        for opt_key in ui_tempdir.OUTPUT_AND_TEMP_DIR_OPTIONS:
            val = str(getattr(opts, opt_key, "") or "").strip()
            if not val:
                continue
            st = probe_path(val, check_write=True, role=opt_key, force_refresh=force_refresh)
            outputs_report.append({
                "source": opt_key,
                "role": opt_key,
                "path": st.raw,
                "code": st.code,
                "ok": "true" if st.ok else "false",
                "detail": st.detail,
            })

    legacy_report: list[dict[str, str]] = []
    opts_data = getattr(opts, "data", None) if opts is not None else None
    if isinstance(opts_data, dict):
        for legacy_key, note in LEGACY_PATH_OPTS.items():
            raw_val = opts_data.get(legacy_key)
            if not raw_val:
                continue
            st = probe_path(str(raw_val), check_write=False, role=legacy_key, force_refresh=force_refresh)
            legacy_report.append({
                "source": legacy_key,
                "role": "legacy",
                "path": st.raw,
                "code": st.code,
                "ok": "true" if st.ok else "false",
                "detail": f"{note} ({st.code}: {st.detail})",
            })

    return {
        "inputs": inputs_report,
        "outputs": outputs_report,
        "legacy": legacy_report,
    }


_STATUS_BADGE_LABELS = {
    "ok": ("OK", "#22c55e"),
    "ok_creatable": ("Creatable", "#3b82f6"),
    "missing": ("Missing", "#f59e0b"),
    "unmounted": ("Unmounted", "#ef4444"),
    "permission_denied": ("Permission denied", "#ef4444"),
    "read_only": ("Read-only", "#ef4444"),
    "broken_symlink": ("Broken symlink", "#ef4444"),
    "not_a_directory": ("Not a directory", "#ef4444"),
    "network_error": ("Network error", "#ef4444"),
    "timeout": ("Timeout", "#ef4444"),
    "unsupported_uri": ("Unsupported URI", "#ef4444"),
    "windows_path_on_posix": ("Windows path on POSIX", "#ef4444"),
    "invalid": ("Invalid", "#ef4444"),
}


def status_html(*, force_refresh: bool = False) -> str:
    """Render an HTML summary of configured model, output, and legacy directory paths for Settings."""
    summary = status_summary(force_refresh=force_refresh)

    def _render_rows(title: str, rows: list[dict[str, str]], empty_note: str) -> str:
        if not rows:
            return f"<div style='margin-top:6px'><strong>{_html.escape(title)}</strong>: <span style='opacity:0.75'>{_html.escape(empty_note)}</span></div>"
        items = []
        for row in rows:
            label, color = _STATUS_BADGE_LABELS.get(row["code"], (row["code"], "#9ca3af"))
            badge = (
                f"<span style='display:inline-block;padding:1px 6px;border-radius:4px;"
                f"font-size:0.85em;font-weight:600;color:#fff;background:{color}'>{_html.escape(label)}</span>"
            )
            detail_part = f" — {_html.escape(row['detail'])}" if row["code"] not in ("ok", "ok_creatable") and row["detail"] else ""
            items.append(
                f"<li>{badge} <code>{_html.escape(row['source'])}</code>: "
                f"<code>{_html.escape(row['path'])}</code>{detail_part}</li>"
            )
        return f"<div style='margin-top:6px'><strong>{_html.escape(title)}</strong><ul style='margin:4px 0 6px 18px;padding:0'>{''.join(items)}</ul></div>"

    parts = [
        "<div class='model-dirs-status' style='font-size:0.92em;line-height:1.45'>",
        _render_rows("Active model directories", summary["inputs"], "No extra or CLI model directories configured."),
        _render_rows("Configured output / temp directories", summary["outputs"], "Using default local outputs."),
    ]
    if summary["legacy"]:
        parts.append(_render_rows("Legacy / inactive config keys (preserved untouched)", summary["legacy"], ""))
    parts.append("</div>")
    return "".join(parts)


def refresh_all_paths_and_status() -> str:
    """Explicit user refresh: clear probe cache, re-index healthy model roots, and return updated status HTML."""
    from modules import shared_items

    invalidate_probe_cache(clear_scan_state=False)
    for fn in (
        shared_items.refresh_extra_ckpt_dirs,
        shared_items.refresh_extra_lora_dirs,
        shared_items.refresh_extra_role_dirs,
    ):
        try:
            fn()
        except Exception as exc:
            logger.warning("[model_dirs] Refresh step %s failed: %s", getattr(fn, "__name__", fn), exc)
    return status_html(force_refresh=False)
