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
    from modules import model_dirs

    output = []
    places = []
    seen_places = set()

    def _add_available_place(path, *, warn=True):
        if not path:
            return
        st = model_dirs.probe_path(path, check_write=False)
        if not st.ok:
            if warn:
                model_dirs._warn_once(st, context="model dir")
            return
        key = st.resolved or st.normalized
        if key not in seen_places:
            seen_places.add(key)
            places.append(st.normalized)

    cmd_paths = list(command_path) if isinstance(command_path, (list, tuple)) else ([command_path] if command_path is not None else [])
    available_cmd_paths = model_dirs.filter_available_dirs(
        [cpath for cpath in cmd_paths if cpath and cpath != model_path],
        warn=True,
    )
    for cpath in available_cmd_paths:
        pretrained_path = os.path.join(cpath, 'experiments/pretrained_models')
        if model_dirs.probe_path(pretrained_path, check_write=False).ok:
            print(f"Appending path: {pretrained_path}")
            _add_available_place(pretrained_path, warn=False)
        else:
            _add_available_place(cpath, warn=False)

    if model_path:
        mp_status = model_dirs.probe_path(model_path, check_write=False)
        if mp_status.ok:
            _add_available_place(mp_status.normalized, warn=False)
        elif mp_status.code != "missing":
            model_dirs._warn_once(mp_status, context="model dir")

    seen_files = set()
    for place in places:
        try:
            for full_path in shared.walk_files(place, allowed_extensions=ext_filter):
                try:
                    if os.path.islink(full_path) and not os.path.exists(full_path):
                        print(f"Skipping broken symlink: {full_path}")
                        continue
                    if ext_blacklist is not None and any(full_path.endswith(x) for x in ext_blacklist):
                        continue
                    real_file = os.path.realpath(full_path)
                    if real_file not in seen_files:
                        seen_files.add(real_file)
                        output.append(full_path)
                except OSError as exc:
                    logger.warning("[modelloader] Skipping unreadable file '%s': %s", full_path, exc)
                    continue
        except OSError as exc:
            logger.warning("[modelloader] Failed scanning model directory '%s': %s", place, exc)
            continue
        except Exception as exc:
            logger.warning("[modelloader] Unexpected error scanning model directory '%s': %s", place, exc)
            continue

    if model_url is not None and len(output) == 0:
        if download_name is not None:
            download_dir = places[0] if places else model_path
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

    del shared.sd_upscalers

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

    shared.sd_upscalers = [
        *UpscalerNone().scalers,
        *UpscalerLanczos().scalers,
        *UpscalerNearest().scalers,
        *sorted(all_scalers, key=lambda s: s.name.lower()),
    ]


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
    _init_spandrel_extra_archs()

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
