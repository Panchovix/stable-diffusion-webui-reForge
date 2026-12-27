import os
import tempfile
from collections import namedtuple
from pathlib import Path

import gradio as gr
import gradio.processing_utils
import gradio.route_utils
import gradio.routes
import gradio.utils
from PIL import Image, PngImagePlugin

from modules import model_dirs, paths_internal, shared

Savedfile = namedtuple("Savedfile", ["name"])

OUTPUT_AND_TEMP_DIR_OPTIONS = (
    "temp_dir",
    "outdir_samples",
    "outdir_txt2img_samples",
    "outdir_hires_samples",
    "outdir_img2img_samples",
    "outdir_video_samples",
    "outdir_audio_samples",
    "outdir_3d_samples",
    "outdir_extras_samples",
    "outdir_grids",
    "outdir_txt2img_grids",
    "outdir_img2img_grids",
    "outdir_save",
    "outdir_init_images",
)


class _SingleFileAllowedBlocksProxy:
    def __init__(self, inner, extra_allowed_path: str):
        self._inner = inner
        self.allowed_paths = [*getattr(inner, "allowed_paths", []), extra_allowed_path]

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _strip_query(filename: os.PathLike | str) -> str:
    return str(filename).rsplit("?", 1)[0]


def _safe_realpath(path: str) -> str:
    try:
        return os.path.realpath(path)
    except OSError:
        return path


def collect_configured_output_dirs() -> list[str]:
    opts = getattr(shared, "opts", None)
    raw_dirs = [
        getattr(paths_internal, "default_output_dir", ""),
        getattr(paths_internal, "default_gradio_temp_dir", ""),
        os.environ.get("GRADIO_TEMP_DIR", ""),
    ]
    if opts is not None:
        for opt_name in OUTPUT_AND_TEMP_DIR_OPTIONS:
            val = getattr(opts, opt_name, "")
            if isinstance(val, str) and val.strip():
                raw_dirs.append(val.strip())

    resolved: list[str] = []
    seen: set[str] = set()
    for entry in raw_dirs:
        if not isinstance(entry, str):
            continue
        cleaned = entry.strip()
        if not cleaned or model_dirs.is_foreign_or_uri_path(cleaned):
            continue
        st = model_dirs.probe_path(cleaned, check_write=False, role="allowed_output_dir")
        if not st.ok:
            if st.code == "missing" and st.ancestor:
                st_w = model_dirs.probe_path(cleaned, check_write=True, role="allowed_output_dir")
                if st_w.code == "ok_creatable":
                    st = st_w
                else:
                    continue
            else:
                continue
        candidates: list[str] = []
        if st.normalized:
            candidates.append(os.path.abspath(st.normalized))
        if st.resolved:
            candidates.append(st.resolved)
        for candidate in candidates:
            if candidate not in seen:
                seen.add(candidate)
                resolved.append(candidate)
    return resolved


def sync_gradio_allowed_paths(gradio_app: gr.Blocks | None = None) -> list[str]:
    target = gradio_app if gradio_app is not None else getattr(shared, "demo", None)
    dirs = collect_configured_output_dirs()
    allowed_list = getattr(target, "allowed_paths", None) if target is not None else None
    if isinstance(allowed_list, list):
        existing = set(str(p) for p in allowed_list)
        for d in dirs:
            if d not in existing:
                allowed_list.append(d)
                existing.add(d)
    return dirs


def register_tmp_file(gradio_app: gr.Blocks, filename: os.PathLike):
    if gradio_app is None or not getattr(gradio_app, "temp_file_sets", None):
        return
    clean = _strip_query(filename)
    abs_path = gradio.utils.abspath(clean)
    gradio_app.temp_file_sets[0].add(abs_path)
    reg = getattr(gradio_app, "_reforge_registered_files", None)
    if reg is None:
        reg = set()
        setattr(gradio_app, "_reforge_registered_files", reg)
    real_path = gradio.utils.abspath(_safe_realpath(str(abs_path)))
    reg.update((abs_path, str(abs_path), real_path, str(real_path)))


def check_tmp_file(gradio_app: gr.Blocks, filename: os.PathLike) -> bool:
    if gradio_app is None:
        return False
    clean = _strip_query(filename)
    abs_path = gradio.utils.abspath(clean)
    abs_str = str(abs_path)
    real_path = gradio.utils.abspath(_safe_realpath(abs_str))
    real_str = str(real_path)
    reg = getattr(gradio_app, "_reforge_registered_files", None)
    if reg and (abs_path in reg or abs_str in reg or real_path in reg or real_str in reg):
        return True
    temp_sets = getattr(gradio_app, "temp_file_sets", None)
    if not temp_sets:
        return False
    return any(
        (abs_path in fileset or abs_str in fileset or real_path in fileset or real_str in fileset)
        for fileset in temp_sets
    )


def save_pil_to_file(pil_image: Image.Image, cache_dir: os.PathLike = None, name: str = "image", format: str = "png"):
    already_saved_as = getattr(pil_image, "already_saved_as", None)
    if already_saved_as:
        clean_saved = _strip_query(already_saved_as)
        if os.path.isfile(clean_saved):
            sync_gradio_allowed_paths(shared.demo)
            register_tmp_file(shared.demo, clean_saved)
            return clean_saved

    use_user_temp = bool(shared.opts.temp_dir)
    if use_user_temp:
        dir = model_dirs.validate_output_dir(shared.opts.temp_dir, label="temp dir", create=True).normalized
    else:
        dir = model_dirs.validate_output_dir(cache_dir, label="temp dir", create=True).normalized

    use_metadata = False
    metadata = PngImagePlugin.PngInfo()
    for key, value in pil_image.info.items():
        if isinstance(key, str) and isinstance(value, str):
            metadata.add_text(key, value)
            use_metadata = True

    from modules import images

    stealth_opt = getattr(shared.opts, "stealth_pnginfo_opt", "None")
    stealth_mode = stealth_opt if (getattr(shared.opts, "enable_pnginfo", False) and stealth_opt and stealth_opt != "None") else None
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png", dir=dir) as file_obj:
        images.save_png(pil_image, file_obj, pnginfo=(metadata if use_metadata else None), stealth_mode=stealth_mode)
        return file_obj.name


async def async_move_files_to_cache(data, block, postprocess=False, check_in_upload_folder=False, keep_in_cache=False):
    """
    Move any files in `data` to cache and (optionally), adds URL prefixes (/file=...) needed to access the cached file.
    Also handles the case where the file is on an external Gradio app (/proxy=...).

    Runs after .postprocess() and before .preprocess().

    Copied from gradio's processing_utils.py

    Args:
        data: The input or output data for a component. Can be a dictionary or a dataclass
        block: The component whose data is being processed
        postprocess: Whether its running from postprocessing
        check_in_upload_folder: If True, instead of moving the file to cache, checks if the file is in already in cache (exception if not).
        keep_in_cache: If True, the file will not be deleted from cache when the server is shut down.
    """

    from gradio import FileData
    from gradio.data_classes import GradioModel, GradioRootModel
    from gradio.routes import API_PREFIX
    from gradio.utils import get_upload_folder, is_in_or_equal, is_static_file
    from gradio_client import utils as client_utils

    async def _move_to_cache(d: dict):
        payload = FileData(**d)
        payload.path = payload.path.rsplit("?", 1)[0]

        if payload.url and postprocess and client_utils.is_http_url_like(payload.url):
            payload.path = payload.url
        elif is_static_file(payload):
            pass
        elif not block.proxy_url:
            if (
                postprocess
                and shared.demo is not None
                and isinstance(block, (gr.Gallery, gr.Image))
                and not client_utils.is_http_url_like(payload.path)
                and os.path.isfile(payload.path)
            ):
                sync_gradio_allowed_paths(shared.demo)
                register_tmp_file(shared.demo, payload.path)
            if check_tmp_file(shared.demo, payload.path):
                temp_file_path = payload.path
            else:
                if check_in_upload_folder and not client_utils.is_http_url_like(payload.path):
                    path = os.path.abspath(payload.path)
                    if not is_in_or_equal(path, get_upload_folder()):
                        raise ValueError(f"File {path} is not in the upload folder and cannot be accessed.")
                if not payload.is_stream:
                    temp_file_path = await block.async_move_resource_to_block_cache(payload.path)
                    if temp_file_path is None:
                        raise ValueError("Did not determine a file path for the resource.")
                    payload.path = temp_file_path
                    if keep_in_cache:
                        block.keep_in_cache.add(payload.path)

        url_prefix = f"{API_PREFIX}/stream/" if payload.is_stream else f"{API_PREFIX}/file="
        if block.proxy_url:
            proxy_url = block.proxy_url.rstrip("/")
            url = f"{API_PREFIX}/proxy={proxy_url}{url_prefix}{client_utils.encode_file_path(payload.path)}"
        elif client_utils.is_http_url_like(payload.path) or payload.path.startswith(f"{url_prefix}"):
            url = payload.path
        else:
            url = f"{url_prefix}{client_utils.encode_file_path(payload.path)}"
        payload.url = url

        return payload.model_dump()

    if isinstance(data, (GradioRootModel, GradioModel)):
        data = data.model_dump()

    return await client_utils.async_traverse(data, _move_to_cache, client_utils.is_file_obj_with_meta)


_orig_gradio_file_fetch = getattr(gradio.route_utils, "file_fetch", None)


def reforge_file_fetch(path_or_url, request, blocks_or_config, upload_dir):
    sync_gradio_allowed_paths(blocks_or_config)
    if (
        _orig_gradio_file_fetch is not None
        and not gradio.route_utils.starts_with_protocol(path_or_url)
        and check_tmp_file(blocks_or_config, path_or_url)
    ):
        clean_target = _strip_query(path_or_url)
        abs_path = gradio.utils.abspath(clean_target)
        blocked = getattr(blocks_or_config, "blocked_paths", ()) or ()
        is_blocked = any(
            gradio.utils.is_in_or_equal(str(abs_path).lower(), str(bp).lower())
            for bp in blocked
        )
        if not is_blocked:
            blocks_or_config = _SingleFileAllowedBlocksProxy(blocks_or_config, str(abs_path))
    return _orig_gradio_file_fetch(path_or_url, request, blocks_or_config, upload_dir)


def install_ui_tempdir_override():
    """
    override save to file function so that it also writes PNG info.
    override gradio's move_files_to_cache and file_fetch so saved outputs (including custom outdir_*)
    and registered UI files are served directly without temp duplication.
    """
    global _orig_gradio_file_fetch

    gradio.processing_utils.save_pil_to_cache = save_pil_to_file
    gradio.processing_utils.async_move_files_to_cache = async_move_files_to_cache
    current_fetch = getattr(gradio.route_utils, "file_fetch", None)
    if current_fetch is not None and current_fetch is not reforge_file_fetch:
        _orig_gradio_file_fetch = current_fetch
    if _orig_gradio_file_fetch is not None:
        gradio.route_utils.file_fetch = reforge_file_fetch
        gradio.routes.file_fetch = reforge_file_fetch


def on_allowed_dirs_changed():
    if shared.demo is not None:
        sync_gradio_allowed_paths(shared.demo)


def on_tmpdir_changed():
    temp_dir = shared.opts.temp_dir
    if temp_dir:
        temp_dir = model_dirs.validate_output_dir(temp_dir, label="temp dir", create=True).normalized
    if shared.demo is None:
        return
    sync_gradio_allowed_paths(shared.demo)
    if temp_dir:
        register_tmp_file(shared.demo, os.path.join(temp_dir, "x"))


def cleanup_tmpdr(user_dir=True):
    folders = []
    temp_dir = shared.opts.temp_dir
    if user_dir and temp_dir:
        st_user = model_dirs.probe_path(temp_dir, check_write=True, role="temp_dir", force_refresh=True)
        if st_user.code == "ok":
            folders.append((st_user.normalized, (".png",)))
    # only the folder launch_utils sets by default: a GRADIO_TEMP_DIR set by the user may be shared
    default = paths_internal.default_gradio_temp_dir
    if os.environ.get("GRADIO_TEMP_DIR") == default:
        st_default = model_dirs.probe_path(default, check_write=True, role="gradio_temp_dir", force_refresh=True)
        if st_default.code == "ok":
            folders.append((st_default.normalized, (".png", ".mp4", ".mkv", ".flac")))

    for folder, extensions in folders:
        try:
            for root, _, files in os.walk(folder, topdown=False, onerror=lambda _err: None):
                for name in files:
                    _, extension = os.path.splitext(name)
                    if extension not in extensions:
                        continue

                    filename = os.path.join(root, name)
                    try:
                        os.remove(filename)
                    except OSError:
                        pass
        except OSError:
            pass


def is_gradio_temp_path(path: str) -> bool:
    """Check if the path is a temp dir used by gradio"""
    path = Path(path)
    if shared.opts.temp_dir and path.is_relative_to(shared.opts.temp_dir):
        return True
    if gradio_temp_dir := os.environ.get("GRADIO_TEMP_DIR"):
        if path.is_relative_to(gradio_temp_dir):
            return True
    if path.is_relative_to(Path(tempfile.gettempdir()) / "gradio"):
        return True
    return False
