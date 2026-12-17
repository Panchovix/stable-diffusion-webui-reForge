import json
import os
import comfy.utils
import argparse

from modules import model_dirs
from modules.paths_internal import data_path, models_path
from pathlib import Path


parser = argparse.ArgumentParser()

parser.add_argument(
    "--controlnet-dir",
    type=str,
    help="Path to directory with ControlNet models",
    default=None,
)
parser.add_argument(
    "--controlnet-preprocessor-models-dir",
    type=str,
    help="Path to directory with annotator model directories",
    default=None,
)
parser.add_argument(
    "--ui-settings-file",
    type=str,
    default=None,
)

cmd_opts = parser.parse_known_args()[0]


def _read_control_net_modules_path(settings_file):
    if not settings_file or model_dirs.is_foreign_or_uri_path(str(settings_file)):
        return None
    norm_settings = model_dirs.normalize_config_path(str(settings_file))
    settings_dir = os.path.dirname(norm_settings) or "."
    if not model_dirs.probe_path(settings_dir, check_write=False, role="settings").ok:
        return None
    try:
        with open(norm_settings, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError, TypeError):
        return None
    if isinstance(data, dict):
        value = data.get("control_net_modules_path")
        if isinstance(value, str):
            value = value.strip()
            if value:
                return value
    return None


if cmd_opts.controlnet_dir:
    controlnet_dir = model_dirs.normalize_config_path(str(cmd_opts.controlnet_dir))
else:
    controlnet_dir = os.path.join(models_path, 'ControlNet')
if not model_dirs.probe_path(controlnet_dir, check_write=False, role="controlnet").ok:
    if model_dirs.safe_makedirs_if_available(controlnet_dir, label="controlnet dir"):
        model_dirs.invalidate_probe_cache()

settings_file = cmd_opts.ui_settings_file or os.path.join(data_path, 'config.json')
modules_path_override = _read_control_net_modules_path(settings_file)

if modules_path_override:
    preprocessor_dir = model_dirs.normalize_config_path(modules_path_override)
elif cmd_opts.controlnet_preprocessor_models_dir:
    preprocessor_dir = model_dirs.normalize_config_path(str(cmd_opts.controlnet_preprocessor_models_dir))
else:
    preprocessor_dir = os.path.join(models_path, 'ControlNetPreprocessor')
if not model_dirs.probe_path(preprocessor_dir, check_write=False, role="controlnet_preprocessor").ok:
    if model_dirs.safe_makedirs_if_available(preprocessor_dir, label="controlnet preprocessor dir"):
        model_dirs.invalidate_probe_cache()

diffusers_dir = os.path.join(models_path, 'diffusers')
if not model_dirs.probe_path(diffusers_dir, check_write=False, role="diffusers").ok:
    if model_dirs.safe_makedirs_if_available(diffusers_dir, label="diffusers dir"):
        model_dirs.invalidate_probe_cache()

supported_preprocessors = {}
supported_control_models = []


def add_supported_preprocessor(preprocessor):
    global supported_preprocessors
    p = preprocessor
    supported_preprocessors[p.name] = p
    return


def add_supported_control_model(control_model):
    global supported_control_models
    supported_control_models.append(control_model)
    return


def try_load_supported_control_model(ckpt_path):
    global supported_control_models
    state_dict = comfy.utils.load_torch_file(ckpt_path, safe_load=True)
    for supported_type in supported_control_models:
        state_dict_copy = {k: v for k, v in state_dict.items()}
        model = supported_type.try_build_from_state_dict(state_dict_copy, ckpt_path)
        if model is not None:
            return model
    return None
