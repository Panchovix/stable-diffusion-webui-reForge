import errno
import logging
import os.path
import stat
import threading
from collections import OrderedDict

from modules import catalog_scan, model_dirs, shared, sd_models
from lib_controlnet.enums import ControlNetUnionControlType, StableDiffusionVersion
from modules_forge.shared import controlnet_dir, supported_preprocessors

from typing import Dict, Tuple, List

logger = logging.getLogger(__name__)

CN_MODEL_EXTS = [".pt", ".pth", ".ckpt", ".safetensors", ".bin", ".patch"]


def traverse_all_files(curr_path, model_list):
    f_list = []
    try:
        if not os.path.isdir(curr_path):
            return model_list
        with os.scandir(curr_path) as it:
            for entry in it:
                full_path = os.path.join(curr_path, entry.name)
                try:
                    if entry.is_symlink() and not model_dirs.is_symlink_target_available(full_path):
                        logger.warning("[controlnet] Skipping unavailable symlink '%s'", full_path)
                        continue
                    fstat = entry.stat()
                except OSError as exc:
                    logger.warning("[controlnet] Skipping unreadable entry '%s': %s", full_path, exc)
                    continue
                f_list.append((full_path, fstat))
    except OSError as exc:
        logger.warning("[controlnet] Skipping unreadable directory '%s': %s", curr_path, exc)

    for f_info in f_list:
        fname, fstat = f_info
        if os.path.splitext(fname)[1] in CN_MODEL_EXTS:
            model_list.append(f_info)
        elif stat.S_ISDIR(fstat.st_mode):
            try:
                model_list = traverse_all_files(fname, model_list)
            except OSError as exc:
                logger.warning("[controlnet] Skipping unreadable subdirectory '%s': %s", fname, exc)
                continue
    return model_list


def _build_models_from_fileinfos(sort_by, filter_by, fileinfos):
    res = OrderedDict()
    filter_by = (filter_by or "").strip(" ")
    if len(filter_by) != 0:
        fileinfos = [x for x in fileinfos if filter_by.lower()
                     in os.path.basename(x[0]).lower()]
    if sort_by == "name":
        fileinfos = sorted(fileinfos, key=lambda x: os.path.basename(x[0]))
    elif sort_by == "date":
        fileinfos = sorted(fileinfos, key=lambda x: -x[1].st_mtime)
    elif sort_by == "path name":
        fileinfos = sorted(fileinfos)

    for finfo in fileinfos:
        filename = finfo[0]
        name = os.path.splitext(os.path.basename(filename))[0]
        # Prevent a hypothetical "None.pt" from being listed.
        if name != "None":
            mhash = sd_models.model_hash(filename)
            if mhash is None:
                continue
            res[name + f" [{mhash}]"] = filename

    return res


def get_all_models(sort_by, filter_by, path):
    fileinfos = traverse_all_files(path, [])
    return _build_models_from_fileinfos(sort_by, filter_by, fileinfos)


_CATALOG_LOCK = threading.RLock()
controlnet_filename_dict = {'None': 'model.safetensors'}
controlnet_names = ['None']


def get_preprocessor(name):
    return supported_preprocessors.get(name, None)


def resolve_resolution(preprocessor, value):
    """Old hidden sliders can supply 0.5, which gives a zero-pixel side after rounding."""
    if value is not None and value >= 1:
        return value
    default = preprocessor.slider_resolution.gradio_update_kwargs.get("value")
    return int(default) if default is not None and default >= 1 else 512


def get_default_preprocessor(tag):
    ps = get_filtered_preprocessor_names(tag)
    assert len(ps) > 0
    return ps[0] if len(ps) == 1 else ps[1]

def get_sorted_preprocessors():
    preprocessors = [p for k, p in supported_preprocessors.items() if k != 'None']
    preprocessors = sorted(preprocessors, key=lambda x: str(x.sorting_priority).zfill(8) + x.name)[::-1]
    results = OrderedDict()
    results['None'] = supported_preprocessors['None']
    for p in preprocessors:
        results[p.name] = p
    return results


def get_all_controlnet_names():
    return controlnet_names


def loaded_model_class():
    model = sd_models.model_data.sd_model
    config = getattr(getattr(getattr(getattr(model, 'forge_objects', None), 'unet', None), 'model', None), 'model_config', None)
    return None if config is None else type(config).__name__


def fits_loaded_family(controlnet_name):
    # by the model class the model index finds in the file, by the name as before when it finds none, and a native
    # family takes no file it does not find a class for
    from modules_forge import model_index, native_pipeline
    cn_map = controlnet_filename_dict
    path = cn_map.get(controlnet_name)
    if not path:
        return False
    if controlnet_name != 'None' and not model_dirs.is_path_volume_available(path, fresh=False):
        return False
    loaded = loaded_model_class()
    found = model_index.control_file(path) if loaded is not None else None
    if found is not None and found.get('patch') is not None:
        return found['patch'] in (getattr(getattr(sd_models.model_data.sd_model, 'family', None), 'recipes', None) or ())
    if found is None or found.get('family') is None:
        return not native_pipeline.applies(sd_models.model_data.sd_model) and get_sd_version().is_compatible_with(StableDiffusionVersion.detect_from_model_name(controlnet_name))
    return model_index.same_model(found['family'], loaded)


def get_family_controlnet_names():
    names = controlnet_names
    if loaded_model_class() is None:
        return list(names)
    return [x for x in names if x == 'None' or fits_loaded_family(x)]


def resolve_controlnet_name(controlnet_name):
    if not controlnet_name or controlnet_name == 'None':
        return 'None'
    cn_map = controlnet_filename_dict
    if controlnet_name in cn_map:
        return controlnet_name
    norm = str(controlnet_name).strip()
    norm_no_ext = os.path.splitext(norm)[0]
    candidates = []
    for key, path in cn_map.items():
        if key == 'None':
            continue
        base_title = key.rsplit(' [', 1)[0]
        filename = os.path.basename(path) if path else ''
        file_stem = os.path.splitext(filename)[0]
        if norm in (base_title, filename, file_stem) or norm_no_ext in (base_title, file_stem):
            candidates.append(key)
    if len(candidates) == 1:
        return candidates[0]
    return controlnet_name


def get_controlnet_filename(controlnet_name):
    cn_map = controlnet_filename_dict
    resolved = resolve_controlnet_name(controlnet_name)
    path = cn_map.get(resolved)
    if path is None:
        raise FileNotFoundError(f"ControlNet model '{controlnet_name}' not found in active ControlNet directories.")
    if resolved != 'None' and not model_dirs.is_path_volume_available(path, fresh=False):
        model_dirs.ensure_file_volume_available(path, label="ControlNet model", fresh=True)
    return path


def get_all_preprocessor_names():
    return list(get_sorted_preprocessors().keys())


def get_all_preprocessor_tags():
    tags = []
    for k, p in supported_preprocessors.items():
        tags += p.tags
    tags = list(set(tags))
    tags = sorted(tags)
    return ['All'] + tags


def get_filtered_preprocessors(tag):
    if tag == 'All':
        return supported_preprocessors
    return {k: v for k, v in get_sorted_preprocessors().items() if tag in v.tags or k == 'None'}


def get_filtered_preprocessor_names(tag):
    return list(get_filtered_preprocessors(tag).keys())


def get_filtered_controlnet_names(tag):
    from modules_forge import native_pipeline
    # the union and patch files of a native family carry no control type in their names
    if tag == 'All' or native_pipeline.applies(sd_models.model_data.sd_model):
        return get_family_controlnet_names()
    filtered_preprocessors = get_filtered_preprocessors(tag)
    model_filename_filters = []
    for p in filtered_preprocessors.values():
        model_filename_filters += p.model_filename_filters
    allow_union = ControlNetUnionControlType.from_str(tag) != ControlNetUnionControlType.UNKNOWN
    names = controlnet_names
    return [
        x for x in names
        if x == 'None' or (
            (any(f.lower() in x.lower() for f in model_filename_filters) or (allow_union and 'union' in x.lower())) and
            fits_loaded_family(x)
        )
    ]


def update_controlnet_filenames():
    global controlnet_filename_dict, controlnet_names

    build_seq = catalog_scan.begin_catalog_build("controlnet")
    prev_cn_dict = controlnet_filename_dict

    from modules import paths as paths_mod
    from modules_forge import model_index

    # the model patches of models/model_patches and --model-patches-dir are units of their family too
    default_patch_dirs = [os.path.join(paths_mod.models_path, folder) for folder in model_index.FOLDERS.get('model_patch', ())]
    candidate_paths = model_dirs.dedupe_real([
        controlnet_dir,
        *model_dirs.controlnet_extra_dirs(),
        *default_patch_dirs,
        *model_dirs.extra_dirs_for_role('model_patch'),
    ])

    sort_by = shared.opts.data.get("control_net_models_sort_models_by", "name")
    filter_by = (shared.opts.data.get("control_net_models_name_filter", "") or "").strip(" ")
    filter_lower = filter_by.lower()

    def _build_cn_entry(origin, raw_item, heartbeat, resolved_origin):
        filename, fstat = raw_item
        base = os.path.basename(filename)
        if filter_lower and filter_lower not in base.lower():
            return None
        name = os.path.splitext(base)[0]
        # Prevent a hypothetical "None.pt" from being listed.
        if name == "None":
            return None
        heartbeat()
        mhash = sd_models.model_hash(filename, raise_on_error=True)
        heartbeat()
        if mhash is None:
            raise OSError(errno.EIO, f"Failed reading ControlNet model hash for '{filename}'", filename)
        return (filename, fstat.st_mtime, name + f" [{mhash}]")

    scan_results = catalog_scan.scan_file_origins(
        "controlnet",
        candidate_paths,
        allowed_extensions=CN_MODEL_EXTS,
        collect_stat=True,
        warn_unavailable=True,
        prune_others=True,
        entry_builder=_build_cn_entry,
        task_key_extra=("cn", filter_lower),
    )

    new_dict = {'None': 'model.safetensors'}
    busy_origins = []
    for res in scan_results:
        if res.status == "timeout" and res.code == "pool_busy":
            busy_origins.append(res.origin)
            continue
        if res.status not in ("ok", "partial_error"):
            continue
        built = list(res.items)
        if sort_by == "name":
            built.sort(key=lambda x: os.path.basename(x[0]))
        elif sort_by == "date":
            built.sort(key=lambda x: -x[1])
        elif sort_by == "path name":
            built.sort(key=lambda x: x[0])
        for filename, _mtime, display_key in built:
            new_dict[display_key] = filename

    if busy_origins:
        for prev_name, prev_path in prev_cn_dict.items():
            if prev_name == 'None' or prev_name in new_dict:
                continue
            if model_dirs.matching_root(prev_path, busy_origins) is not None and model_dirs.is_path_volume_available(prev_path, fresh=False):
                new_dict[prev_name] = prev_path

    new_names = list(new_dict.keys())

    def _publish_controlnet():
        global controlnet_filename_dict, controlnet_names
        with _CATALOG_LOCK:
            controlnet_filename_dict = new_dict
            controlnet_names = new_names

    catalog_scan.publish_catalog_if_latest("controlnet", build_seq, _publish_controlnet)
    return


def get_sd_version() -> StableDiffusionVersion:
    if not shared.sd_model:
        return StableDiffusionVersion.UNKNOWN
    if shared.sd_model.is_sdxl:
        return StableDiffusionVersion.SDXL
    elif shared.sd_model.is_sd2:
        return StableDiffusionVersion.SD2x
    elif shared.sd_model.is_sd1:
        return StableDiffusionVersion.SD1x
    else:
        return StableDiffusionVersion.UNKNOWN


def select_control_type(
    control_type: str,
    sd_version: StableDiffusionVersion = StableDiffusionVersion.UNKNOWN,
) -> Tuple[List[str], List[str], str, str]:
    global controlnet_names

    pattern = control_type.lower()
    all_models = get_family_controlnet_names()

    if pattern == "all":
        preprocessors = get_sorted_preprocessors().values()
        return [
            [p.name for p in preprocessors],
            all_models,
            'none',  # default option
            "None"   # default model
        ]

    filtered_model_list = get_filtered_controlnet_names(control_type)

    if pattern == "none":
        filtered_model_list.append("None")

    assert len(filtered_model_list) > 0, "'None' model should always be available."
    if len(filtered_model_list) == 1:
        default_model = "None"
    else:
        non_union = [x for x in filtered_model_list[1:] if "union" not in x.lower()]
        candidates = non_union or filtered_model_list[1:]
        default_model = candidates[0]
        for x in candidates:
            if "11" in x.split("[")[0]:
                default_model = x
                break

    return (
        get_filtered_preprocessor_names(control_type),
        filtered_model_list,
        get_default_preprocessor(control_type),
        default_model
    )
