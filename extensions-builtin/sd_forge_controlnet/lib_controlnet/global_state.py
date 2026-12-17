import logging
import os.path
import stat
from collections import OrderedDict

from modules import model_dirs, shared, sd_models
from lib_controlnet.enums import StableDiffusionVersion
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


def get_all_models(sort_by, filter_by, path):
    res = OrderedDict()
    fileinfos = traverse_all_files(path, [])
    filter_by = filter_by.strip(" ")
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


controlnet_filename_dict = {'None': 'model.safetensors'}
controlnet_names = ['None']


def get_preprocessor(name):
    return supported_preprocessors.get(name, None)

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
    loaded = loaded_model_class()
    found = model_index.control_file(controlnet_filename_dict[controlnet_name]) if loaded is not None else None
    if found is not None and found.get('patch') is not None:
        return found['patch'] in (getattr(getattr(sd_models.model_data.sd_model, 'family', None), 'recipes', None) or ())
    if found is None or found.get('family') is None:
        return not native_pipeline.applies(sd_models.model_data.sd_model) and get_sd_version().is_compatible_with(StableDiffusionVersion.detect_from_model_name(controlnet_name))
    return model_index.same_model(found['family'], loaded)


def get_family_controlnet_names():
    if loaded_model_class() is None:
        return list(controlnet_names)
    return [x for x in controlnet_names if x == 'None' or fits_loaded_family(x)]


def get_controlnet_filename(controlnet_name):
    return controlnet_filename_dict[controlnet_name]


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
    return [
        x for x in controlnet_names
        if x == 'None' or (
            (any(f.lower() in x.lower() for f in model_filename_filters) or 'union' in x.lower()) and
            fits_loaded_family(x)
        )
    ]


def update_controlnet_filenames():
    global controlnet_filename_dict, controlnet_names

    controlnet_filename_dict = {'None': 'model.safetensors'}
    controlnet_names = ['None']

    from modules_forge import role_loader
    default_cn_paths = model_dirs.filter_available_dirs([controlnet_dir], role="controlnet", warn=False)
    extra_cn_paths = model_dirs.filter_available_dirs(model_dirs.controlnet_extra_dirs(), role="controlnet")
    # the model patches of models/model_patches and --model-patches-dir are units of their family too
    patch_paths = model_dirs.filter_available_dirs(role_loader.role_roots('model_patch'), role="model_patch")
    paths = model_dirs.dedupe_real([*default_cn_paths, *extra_cn_paths, *patch_paths])

    for path in paths:
        sort_by = shared.opts.data.get("control_net_models_sort_models_by", "name")
        filter_by = shared.opts.data.get("control_net_models_name_filter", "")
        try:
            found = get_all_models(sort_by, filter_by, path)
        except OSError as exc:
            logger.warning("[controlnet] Failed scanning ControlNet directory '%s': %s", path, exc)
            continue
        controlnet_filename_dict.update(found)

    controlnet_names = list(controlnet_filename_dict.keys())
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
