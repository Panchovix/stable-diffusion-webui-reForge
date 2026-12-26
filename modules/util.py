import logging
import os
import re

from modules import shared
from modules.paths_internal import script_path, cwd

logger = logging.getLogger(__name__)


def natural_sort_key(s, regex=re.compile('([0-9]+)')):
    return [int(text) if text.isdigit() else text.lower() for text in regex.split(s)]


def listfiles(dirname):
    filenames = [os.path.join(dirname, x) for x in sorted(os.listdir(dirname), key=natural_sort_key) if not x.startswith(".")]
    return [file for file in filenames if os.path.isfile(file)]


def html_path(filename):
    return os.path.join(script_path, "html", filename)


def html(filename):
    path = html_path(filename)

    try:
        with open(path, encoding="utf8") as file:
            return file.read()
    except OSError:
        return ""


def walk_files(path, allowed_extensions=None):
    if not path:
        return
    try:
        if not os.path.exists(path):
            return
    except OSError as exc:
        logger.warning("[util] Skipping inaccessible path '%s': %s", path, exc)
        return

    if allowed_extensions is not None:
        allowed_extensions = set(allowed_extensions)

    from modules import model_dirs

    def _on_walk_error(err):
        logger.warning("[util] Skipping unreadable directory while scanning '%s': %s", path, err)

    items = []
    try:
        for root, dirs, files in os.walk(path, followlinks=True, onerror=_on_walk_error):
            if dirs:
                kept_dirs = []
                for d in dirs:
                    d_path = os.path.join(root, d)
                    try:
                        if os.path.islink(d_path) and not model_dirs.is_symlink_target_available(d_path):
                            logger.debug("[util] Skipping unavailable symlink directory: %s", d_path)
                            continue
                    except OSError as exc:
                        logger.warning("[util] Skipping unreadable directory entry '%s': %s", d_path, exc)
                        continue
                    kept_dirs.append(d)
                dirs[:] = kept_dirs
            items.append((root, list(dirs), files))
    except OSError as exc:
        logger.warning("[util] Failed scanning directory '%s': %s", path, exc)
    items = sorted(items, key=lambda x: natural_sort_key(x[0]))

    for root, _, files in items:
        for filename in sorted(files, key=natural_sort_key):
            if allowed_extensions is not None:
                _, ext = os.path.splitext(filename)
                if ext.lower() not in allowed_extensions:
                    continue

            if not shared.opts.list_hidden_files and ("/." in root or "\\." in root):
                continue

            full_path = os.path.join(root, filename)
            try:
                if os.path.islink(full_path) and not model_dirs.is_symlink_target_available(full_path):
                    logger.debug("[util] Skipping unavailable symlink: %s", full_path)
                    continue
            except OSError as exc:
                logger.warning("[util] Skipping unreadable entry '%s': %s", full_path, exc)
                continue

            yield full_path


def ldm_print(*args, **kwargs):
    return


def truncate_path(target_path, base_path=cwd):
    abs_target, abs_base = os.path.abspath(target_path), os.path.abspath(base_path)
    try:
        if os.path.commonpath([abs_target, abs_base]) == abs_base:
            return os.path.relpath(abs_target, abs_base)
    except ValueError:
        pass
    return abs_target


class MassFileListerCachedDir:
    """A class that caches file metadata for a specific directory."""

    def __init__(self, dirname):
        self.files = {}
        self.files_cased = {}
        self.dirname = dirname

        files = []
        try:
            with os.scandir(self.dirname) as it:
                for entry in it:
                    try:
                        s = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    files.append((entry.name, s.st_mtime, s.st_ctime))
        except OSError as exc:
            logger.debug("[util] MassFileListerCachedDir could not scan '%s': %s", self.dirname, exc)
            return

        self.files = {x[0].lower(): x for x in files}
        self.files_cased = {x[0]: x for x in files}

    def update_entry(self, filename):
        """Add a file to the cache"""
        file_path = os.path.join(self.dirname, filename)
        try:
            stat = os.stat(file_path)
            entry = (filename, stat.st_mtime, stat.st_ctime)
            self.files[filename.lower()] = entry
            self.files_cased[filename] = entry
        except FileNotFoundError as e:
            print(f'MassFileListerCachedDir.add_entry: "{file_path}" {e}')


class MassFileLister:
    """A class that provides a way to check for the existence and mtime/ctile of files without doing more than one stat call per file."""

    def __init__(self):
        self.cached_dirs = {}

    def find(self, path):
        """
        Find the metadata for a file at the given path.

        Returns:
            tuple or None: A tuple of (name, mtime, ctime) if the file exists, or None if it does not.
        """

        dirname, filename = os.path.split(path)

        cached_dir = self.cached_dirs.get(dirname)
        if cached_dir is None:
            cached_dir = MassFileListerCachedDir(dirname)
            self.cached_dirs[dirname] = cached_dir

        stats = cached_dir.files_cased.get(filename)
        if stats is not None:
            return stats

        stats = cached_dir.files.get(filename.lower())
        if stats is None:
            return None

        try:
            os_stats = os.stat(path, follow_symlinks=False)
            return filename, os_stats.st_mtime, os_stats.st_ctime
        except Exception:
            return None

    def exists(self, path):
        """Check if a file exists at the given path."""

        return self.find(path) is not None

    def mctime(self, path):
        """
        Get the modification and creation times for a file at the given path.

        Returns:
            tuple: A tuple of (mtime, ctime) if the file exists, or (0, 0) if it does not.
        """

        stats = self.find(path)
        return (0, 0) if stats is None else stats[1:3]

    def reset(self):
        """Clear the cache of all directories."""
        self.cached_dirs.clear()

    def update_file_entry(self, path):
        """Update the cache for a specific directory."""
        dirname, filename = os.path.split(path)
        if cached_dir := self.cached_dirs.get(dirname):
            cached_dir.update_entry(filename)

def topological_sort(dependencies):
    """Accepts a dictionary mapping name to its dependencies, returns a list of names ordered according to dependencies.
    Ignores errors relating to missing dependencies or circular dependencies
    """

    visited = {}
    result = []

    def inner(name):
        visited[name] = True

        for dep in dependencies.get(name, []):
            if dep in dependencies and dep not in visited:
                inner(dep)

        result.append(name)

    for depname in dependencies:
        if depname not in visited:
            inner(depname)

    return result


def open_folder(path):
    """Open a folder in the file manager of the respect OS."""
    # import at function level to avoid potential issues
    import gradio as gr
    import platform
    import sys
    import subprocess

    if not os.path.exists(path):
        msg = f'Folder "{path}" does not exist. after you save an image, the folder will be created.'
        print(msg)
        gr.Info(msg)
        return
    elif not os.path.isdir(path):
        msg = f"""
WARNING
An open_folder request was made with an path that is not a folder.
This could be an error or a malicious attempt to run code on your computer.
Requested path was: {path}
"""
        print(msg, file=sys.stderr)
        gr.Warning(msg)
        return

    path = os.path.normpath(path)
    if platform.system() == "Windows":
        os.startfile(path)
    elif platform.system() == "Darwin":
        subprocess.Popen(["open", path])
    elif "microsoft-standard-WSL2" in platform.uname().release:
        subprocess.Popen(["explorer.exe", subprocess.check_output(["wslpath", "-w", path])])
    else:
        subprocess.Popen(["xdg-open", path])

def validate_safetensors_file(file_path: str) -> None:
    """Validate safetensors header, tensor metadata, offsets, and EOF without materializing tensors."""
    size = os.path.getsize(file_path)
    if size <= 8:
        raise ValueError(f"Safetensors file is empty or too small ({size} bytes): {file_path}")
    try:
        import safetensors
    except ImportError:
        safetensors = None
    if safetensors is not None:
        try:
            with safetensors.safe_open(file_path, framework="pt", device="cpu") as fh:
                keys = fh.keys()
        except OSError:
            raise
        except Exception as exc:
            raise ValueError(f"Invalid safetensors file {file_path}: {exc}") from exc
        if not keys:
            raise ValueError(f"Safetensors file contains no tensors: {file_path}")
        return

    # Pure-Python fallback when safetensors is unavailable in minimal environments
    import json
    dtype_sizes = {
        "BOOL": 1, "U8": 1, "I8": 1, "F8_E5M2": 1, "F8_E4M3": 1,
        "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
        "I32": 4, "U32": 4, "F32": 4,
        "I64": 8, "U64": 8, "F64": 8,
    }
    with open(file_path, "rb") as fh:
        header_len = int.from_bytes(fh.read(8), "little")
        if header_len <= 0 or header_len > 100_000_000 or 8 + header_len > size:
            raise ValueError(f"Invalid safetensors header length ({header_len}) in {file_path}")
        try:
            header = json.loads(fh.read(header_len).decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid safetensors header JSON in {file_path}: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header type in {file_path}")
    data_len = size - (8 + header_len)
    spans = []
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"Invalid tensor entry {key!r} in {file_path}")
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        if dtype not in dtype_sizes:
            raise ValueError(f"Unsupported or missing dtype {dtype!r} for {key!r} in {file_path}")
        if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
            raise ValueError(f"Invalid shape {shape!r} for {key!r} in {file_path}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(v, int) for v in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
            or offsets[1] > data_len
        ):
            raise ValueError(f"Invalid data_offsets {offsets!r} for {key!r} in {file_path}")
        elem_count = 1
        for d in shape:
            elem_count *= d
        expected_bytes = elem_count * dtype_sizes[dtype]
        if offsets[1] - offsets[0] != expected_bytes:
            raise ValueError(f"Tensor {key!r} byte length mismatch in {file_path}")
        spans.append((offsets[0], offsets[1]))
    if not spans:
        raise ValueError(f"Safetensors file contains no tensors: {file_path}")
    spans.sort()
    cursor = 0
    for start, end in spans:
        if start != cursor:
            raise ValueError(f"Non-contiguous or overlapping tensor offsets in {file_path}")
        cursor = end
    if cursor != data_len:
        raise ValueError(f"Safetensors payload length mismatch ({cursor} != {data_len}) in {file_path}")


def load_file_from_url(
    url: str,
    *,
    model_dir: str,
    progress: bool = True,
    file_name: str | None = None,
    hash_prefix: str | None = None,
    re_download: bool = False,
    validator=None,
) -> str:
    """Download a file from `url` into `model_dir`, using the file present if possible.
    Returns the path to the downloaded file.
    file_name: if specified, it will be used as the filename, otherwise the filename will be extracted from the url.
        file is downloaded to {file_name}.tmp then moved to the final location after download is complete.
    hash_prefix: sha256 hex string, if provided, the hash of the downloaded file will be checked against this prefix.
        if the hash does not match, the temporary file is deleted and a ValueError is raised.
    re_download: forcibly re-download the file even if it already exists.
    validator: optional callable(temp_file) validated before replacing the destination file.
        When omitted for .safetensors targets, validate_safetensors_file is run automatically.
    """
    from urllib.parse import urlparse
    import requests
    try:
        from tqdm import tqdm
    except ImportError:
        class tqdm:
            def __init__(self, *args, **kwargs):
                pass
            def update(self, n=1, *args, **kwargs):
                pass
            def __enter__(self):
                return self
            def __exit__(self, exc_type, exc_val, exc_tb):
                pass
    if not file_name:
        parts = urlparse(url)
        file_name = os.path.basename(parts.path)
    cached_file = os.path.abspath(os.path.join(model_dir, file_name))
    try:
        cached_empty = os.path.isfile(cached_file) and os.path.getsize(cached_file) == 0
    except OSError:
        cached_empty = False
    if re_download or not os.path.exists(cached_file) or cached_empty:
        import tempfile
        os.makedirs(model_dir, exist_ok=True)
        print(f'\nDownloading: "{url}" to {cached_file}')
        response = requests.get(url, stream=True)
        temp_file = None
        try:
            response.raise_for_status()
            fd, temp_file = tempfile.mkstemp(
                prefix=f".{file_name}.",
                suffix=".tmp",
                dir=model_dir,
            )
            raw_cl = response.headers.get('content-length')
            try:
                total_size = int(raw_cl) if raw_cl is not None else 0
            except (TypeError, ValueError):
                total_size = 0
            content_encoding = (response.headers.get('content-encoding') or '').strip().lower()
            is_encoded = bool(content_encoding and content_encoding != 'identity')
            written = 0
            try:
                with tqdm(total=0 if is_encoded else total_size, unit='B', unit_scale=True, desc=file_name, disable=not progress) as progress_bar:
                    with os.fdopen(fd, 'wb') as file:
                        fd = None
                        for chunk in response.iter_content(chunk_size=1024):
                            if chunk:
                                file.write(chunk)
                                written += len(chunk)
                                progress_bar.update(len(chunk))
            finally:
                if fd is not None:
                    os.close(fd)
            if written == 0:
                raise IOError(f"Empty download for {file_name}")
            if total_size > 0:
                if not is_encoded:
                    if written != total_size:
                        raise IOError(f"Incomplete download for {file_name}: expected {total_size} bytes, got {written}")
                else:
                    raw_stream = getattr(response, 'raw', None)
                    tell_fn = getattr(raw_stream, 'tell', None)
                    if callable(tell_fn):
                        try:
                            wire_bytes = tell_fn()
                        except Exception:
                            wire_bytes = None
                        if isinstance(wire_bytes, int) and wire_bytes > 0 and wire_bytes != total_size:
                            raise IOError(
                                f"Incomplete encoded download for {file_name}: expected {total_size} wire bytes, got {wire_bytes}"
                            )
            if hash_prefix and not compare_sha256(temp_file, hash_prefix):
                print(f"Hash mismatch for {temp_file}. Deleting the temporary file.")
                raise ValueError(f"File hash does not match the expected hash prefix {hash_prefix}!")
            if validator is not None:
                if validator(temp_file) is False:
                    raise ValueError(f"Downloaded file {file_name} failed validation.")
            elif cached_file.lower().endswith(".safetensors"):
                validate_safetensors_file(temp_file)
            if os.name == "posix":
                try:
                    os.chmod(temp_file, 0o644)
                except OSError:
                    pass
            os.replace(temp_file, cached_file)
        except Exception:
            if temp_file:
                try:
                    if os.path.exists(temp_file):
                        os.remove(temp_file)
                except OSError:
                    pass
            raise
        finally:
            close_fn = getattr(response, 'close', None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
    return cached_file
def compare_sha256(file_path: str, hash_prefix: str) -> bool:
    """Check if the SHA256 hash of the file matches the given prefix."""
    import hashlib
    hash_sha256 = hashlib.sha256()
    blksize = 1024 * 1024
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(blksize), b""):
            hash_sha256.update(chunk)
    return hash_sha256.hexdigest().startswith(hash_prefix.strip().lower())
