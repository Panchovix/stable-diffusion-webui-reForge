from __future__ import annotations

import importlib
import inspect
import logging
import os
from urllib.parse import urlparse

import torch

from modules import shared
from modules.upscaler import Upscaler, UpscalerLanczos, UpscalerNearest, UpscalerNone
from modules.util import load_file_from_url  # noqa, backwards compatibility
from comfy.utils import load_torch_file
import spandrel

logger = logging.getLogger(__name__)


def load_models(model_path: str, model_url: str = None, command_path: str | list[str] | tuple[str, ...] | None = None, ext_filter=None, download_name=None, ext_blacklist=None, hash_prefix=None) -> list:
    """
    A one-and done loader to try finding the desired models in specified directories.

    @param download_name: Specify to download from model_url immediately.
    @param model_url: If no other models are found, this will be downloaded on upscale.
    @param model_path: The location to store/find models in.
    @param command_path: Command-line directory path or sequence of paths to search first.
    @param ext_filter: An optional list of filename extensions to filter by
    @param hash_prefix: the expected sha256 of the model_url
    @return: A list of paths containing the desired model(s)
    """
    from modules import catalog_scan, model_dirs

    output = []
    places = []
    seen_places = set()
    had_origin_error = False

    def _add_place(path):
        if not path:
            return
        key = catalog_scan.normalize_origin_key(path)
        if key and key not in seen_places:
            seen_places.add(key)
            places.append(path)

    cmd_paths = list(command_path) if isinstance(command_path, (list, tuple)) else ([command_path] if command_path is not None else [])
    cmd_candidates = [cpath for cpath in cmd_paths if cpath and cpath != model_path]
    extra_origin_raw = {}

    for cpath in cmd_candidates:
        k = catalog_scan.normalize_origin_key(cpath)
        if k and k not in extra_origin_raw:
            extra_origin_raw[k] = cpath
        _add_place(cpath)

    default_mp_key = catalog_scan.normalize_origin_key(model_path) if model_path else ""
    if model_path:
        _add_place(model_path)

    seen_files = set()
    ok_places = []
    if places:
        opts = getattr(shared, "opts", None)
        skip_hidden = not getattr(opts, "list_hidden_files", True)
        ext_key = tuple(sorted({e.lower() for e in ext_filter})) if ext_filter is not None else None
        excl_key = tuple(sorted({s.lower() for s in ext_blacklist})) if ext_blacklist is not None else ()
        task_key_extra = ("modelloader", ext_key, excl_key, bool(skip_hidden))

        def _worker(origin, heartbeat, gen):
            heartbeat()
            scan_st = None
            if origin in extra_origin_raw:
                pretrained_path = os.path.join(origin, 'experiments/pretrained_models')
                pre_st = model_dirs._probe_path_sync(
                    pretrained_path,
                    pretrained_path,
                    check_write=False,
                    role="modelloader",
                    fresh_mounts=False,
                )
                heartbeat()
                if pre_st.ok:
                    print(f"Appending path: {pretrained_path}")
                    scan_st = pre_st
            if scan_st is None:
                scan_st = model_dirs._probe_path_sync(
                    origin,
                    origin,
                    check_write=False,
                    role="modelloader",
                    fresh_mounts=False,
                )
                heartbeat()
            if not scan_st.ok:
                return catalog_scan.OriginScanResult(
                    scope="modelloader",
                    origin=origin,
                    status="unavailable",
                    items=(),
                    generation=gen,
                    detail=scan_st.detail,
                    code=scan_st.code,
                    error_count=1 if scan_st.code != "missing" else 0,
                    failed_subpaths=(origin,) if scan_st.code != "missing" else (),
                    resolved_origin=scan_st.resolved,
                )
            raw_items, errs = catalog_scan.walk_origin_files(
                scan_st.normalized,
                heartbeat,
                allowed_extensions=ext_filter,
                excluded_suffixes=ext_blacklist,
                skip_hidden=skip_hidden,
            )
            built_items = []
            for full_path in raw_items:
                heartbeat()
                try:
                    if os.path.islink(full_path) and not os.path.exists(full_path):
                        print(f"Skipping broken symlink: {full_path}")
                        continue
                    if ext_blacklist is not None and any(full_path.endswith(x) for x in ext_blacklist):
                        continue
                    real_file = os.path.realpath(full_path)
                    built_items.append((real_file, full_path))
                except OSError as exc:
                    st_err = model_dirs._classify_oserror(exc, full_path, full_path)
                    errs.append((full_path, st_err.code, st_err.detail))
                    logger.warning("[modelloader] Skipping unreadable file '%s': %s", full_path, exc)
                heartbeat()
            return catalog_scan._classify_origin_result(
                "modelloader",
                origin,
                gen,
                built_items,
                errs,
                resolved_origin=scan_st.resolved,
            )

        scan_results = catalog_scan.scan_origins(
            "modelloader",
            places,
            _worker,
            warn_unavailable=False,
            task_key_extra=task_key_extra,
        )
        for res in scan_results:
            is_extra = res.origin in extra_origin_raw
            if res.status == "unavailable":
                if is_extra:
                    model_dirs._warn_once(
                        model_dirs.PathStatus(extra_origin_raw[res.origin], res.origin, res.code, False, res.detail, role="modelloader"),
                        context="model dir",
                    )
                    had_origin_error = True
                elif res.origin == default_mp_key and res.code != "missing":
                    model_dirs._warn_once(
                        model_dirs.PathStatus(model_path, res.origin, res.code, False, res.detail, role="modelloader"),
                        context="model dir",
                    )
                    had_origin_error = True
                continue
            if res.status != "ok":
                had_origin_error = True
            else:
                ok_places.append(res.origin)
            if res.status not in ("ok", "partial_error"):
                continue
            for real_file, full_path in res.items:
                if real_file not in seen_files:
                    seen_files.add(real_file)
                    output.append(full_path)

    if model_url is not None and len(output) == 0:
        if had_origin_error:
            logger.warning("[modelloader] Skipping automatic model download because one or more configured model directories failed or timed out during scan.")
        elif download_name is not None:
            download_dir = ok_places[0] if ok_places else model_path
            if download_dir:
                dl_status = model_dirs.probe_path(download_dir, check_write=True)
                if dl_status.ok:
                    try:
                        output.append(load_file_from_url(model_url, model_dir=download_dir, file_name=download_name, hash_prefix=hash_prefix))
                    except Exception as exc:
                        logger.warning("[modelloader] Failed downloading '%s' into '%s': %s", download_name, download_dir, exc)
                else:
                    model_dirs._warn_once(dl_status, context="model download dir")
        else:
            output.append(model_url)

    return output


def friendly_name(file: str):
    if file.startswith("http"):
        file = urlparse(file).path

    file = os.path.basename(file)
    model_name, extension = os.path.splitext(file)
    return model_name


def load_upscalers():
    from modules import catalog_scan
    from modules.esrgan_model   import UpscalerESRGAN
    from modules.rcan_model     import UpscalerRCAN
    from modules.plksr_model    import UpscalerPLKSR
    from modules.dat_model      import UpscalerDAT
    from modules.hat_model      import UpscalerHAT
    from modules.srformer_model import UpscalerSRFormer
    from modules.grl_model      import UpscalerGRL
    from modules.omnisr_model   import UpscalerOmniSR
    from modules.span_model     import UpscalerSPAN
    from modules.compact_model  import UpscalerCOMPACT
    from modules.realesrgan_model import UpscalerRealESRGAN
    from modules.rtx_vsr_model  import UpscalerRTXVSR
    from modules.spandrel_model import UpscalerSpandrel

    build_seq = catalog_scan.begin_catalog_build("upscaler")

    upscaler_classes = [
        (UpscalerESRGAN,   'esrgan_models_path'),
        (UpscalerRCAN,     'rcan_models_path'),
        (UpscalerPLKSR,    'plksr_models_path'),
        (UpscalerDAT,      'dat_models_path'),
        (UpscalerHAT,      'hat_models_path'),
        (UpscalerSRFormer, 'srformer_models_path'),
        (UpscalerGRL,      'grl_models_path'),
        (UpscalerOmniSR,   'omnisr_models_path'),
        (UpscalerSPAN,     'span_models_path'),
        (UpscalerCOMPACT,  'compact_models_path'),
        (UpscalerRealESRGAN, 'realesrgan_models_path'),
        (UpscalerRTXVSR,   'rtx_vsr_models_path'),
        (UpscalerSpandrel, 'upscale_models_path'),
    ]

    ext_cmd_opts = {
        'UpscalerSwinIR': 'swinir_models_path',
        'UpscalerScuNET': 'scunet_models_path',
    }
    seen_classes = {cls for cls, _ in upscaler_classes} | {UpscalerNone, UpscalerLanczos, UpscalerNearest}
    discovered = []
    stack = list(Upscaler.__subclasses__())
    while stack:
        sub = stack.pop(0)
        stack.extend(sub.__subclasses__())
        if sub not in seen_classes and sub not in discovered:
            discovered.append(sub)
    for cls in sorted(discovered, key=lambda c: c.__name__.lower()):
        upscaler_classes.append((cls, ext_cmd_opts.get(cls.__name__, '')))

    all_scalers = []
    seen_names = set()
    for cls, cmd_opt_name in upscaler_classes:
        commandline_model_path = getattr(shared.cmd_opts, cmd_opt_name, None) if cmd_opt_name else None
        try:
            sig = inspect.signature(cls)
            upscaler = cls(commandline_model_path) if len(sig.parameters) >= 1 else cls()
        except Exception:
            logger.warning("Failed to load upscaler %s", cls.__name__, exc_info=True)
            continue
        upscaler.user_path = commandline_model_path
        upscaler.model_download_path = commandline_model_path or upscaler.model_path
        for scaler in upscaler.scalers:
            if scaler.name in seen_names:
                logger.info(f'Skipping upscaler "{scaler.name}" from {scaler.data_path!r}: an upscaler with that name is already listed')
                continue
            seen_names.add(scaler.name)
            all_scalers.append(scaler)

    new_upscalers = [
        *UpscalerNone().scalers,
        *UpscalerLanczos().scalers,
        *UpscalerNearest().scalers,
        *sorted(all_scalers, key=lambda s: s.name.lower()),
    ]

    def _publish_upscalers():
        shared.sd_upscalers = new_upscalers

    catalog_scan.publish_catalog_if_latest("upscaler", build_seq, _publish_upscalers)


_spandrel_extra_init_state = None


def _init_spandrel_extra_archs() -> None:
    """
    Try to install the architectures of `spandrel_extra_arches` (exactly once).
    """
    global _spandrel_extra_init_state
    if _spandrel_extra_init_state is not None:
        return

    try:
        import spandrel_extra_arches
        spandrel_extra_arches.install(ignore_duplicates=True)
        _spandrel_extra_init_state = True
    except ImportError:
        logger.warning("Failed to load spandrel_extra_arches", exc_info=True)
        _spandrel_extra_init_state = False


def load_spandrel_model(path: os.PathLike, device: torch.device | None, prefer_half: bool = False, *, expected_architecture: str | None = None) -> spandrel.ImageModelDescriptor:
    from modules import model_dirs, upscaler_utils

    model_dirs.ensure_file_volume_available(os.fspath(path), label="upscaler", fresh=True)
    _init_spandrel_extra_archs()
    upscaler_utils.try_patch_spandrel()

    with torch.inference_mode(False), torch.no_grad():
        sd = load_torch_file(path, safe_load=True, device=device)
        model_descriptor = spandrel.ModelLoader(device=device).load_from_state_dict(sd)

        arch = model_descriptor.architecture
        if expected_architecture and arch.name != expected_architecture:
            logger.warning(f"Model {path!r} is not a {expected_architecture!r} model (got {arch.name!r})")
        logger.info(f'Loaded {arch.name} Model: "{os.path.basename(path)}"')

        if prefer_half:
            if model_descriptor.supports_half:
                model_descriptor.half()
            elif model_descriptor.supports_bfloat16:
                model_descriptor.bfloat16()
            else:
                logger.warning(f"Model {path} does not support half precision...")

        model_descriptor.eval()
        return model_descriptor
