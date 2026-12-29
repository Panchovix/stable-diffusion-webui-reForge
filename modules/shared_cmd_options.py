import copy
import os

import launch
from modules import cmd_args, model_dirs, script_loading
from modules.paths_internal import models_path, script_path, data_path, sd_configs_path, sd_default_config, sd_model_file, default_sd_model_file, extensions_dir, extensions_builtin_dir  # noqa: F401

parser = cmd_args.parser

script_loading.preload_extensions(extensions_dir, parser, extension_list=launch.list_extensions(launch.args.ui_settings_file))
script_loading.preload_extensions(extensions_builtin_dir, parser)

def detach_mutable_defaults(arg_parser, namespace):
    """Ensure parsed namespace values never alias mutable parser Action.default objects."""
    for action in arg_parser._actions:
        if action.dest and isinstance(action.default, (dict, list, set)):
            if getattr(namespace, action.dest, None) is action.default:
                setattr(namespace, action.dest, copy.deepcopy(action.default))
    return namespace


if os.environ.get('IGNORE_CMD_ARGS_ERRORS', None) is None:
    cmd_opts = parser.parse_args()
else:
    cmd_opts, _ = parser.parse_known_args()

detach_mutable_defaults(parser, cmd_opts)

model_dirs.normalize_multi_dir_cmd_opts(cmd_opts)

cmd_opts.webui_is_non_local = any([cmd_opts.share, cmd_opts.listen, cmd_opts.ngrok, cmd_opts.server_name])
cmd_opts.disable_extension_access = cmd_opts.webui_is_non_local and not cmd_opts.enable_insecure_extension_access
