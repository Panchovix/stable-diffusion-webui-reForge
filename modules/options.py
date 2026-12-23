import os
import json
import sys
import threading
from dataclasses import dataclass

import gradio as gr

from modules import errors
from modules.shared_cmd_options import cmd_opts
from modules.paths_internal import script_path


class OptionInfo:
    def __init__(self, default=None, label="", component=None, component_args=None, onchange=None, section=None, refresh=None, comment_before='', comment_after='', infotext=None, restrict_api=False, category_id=None):
        self.default = default
        self.label = label
        self.component = component
        self.component_args = component_args
        self.onchange = onchange
        self.section = section
        self.category_id = category_id
        self.refresh = refresh
        self.do_not_save = False

        self.comment_before = comment_before
        """HTML text that will be added after label in UI"""

        self.comment_after = comment_after
        """HTML text that will be added before label in UI"""

        self.infotext = infotext

        self.restrict_api = restrict_api
        """If True, the setting will not be accessible via API"""

    def link(self, label, url):
        self.comment_before += f"[<a href='{url}' target='_blank'>{label}</a>]"
        return self

    def js(self, label, js_func):
        self.comment_before += f"[<a onclick='{js_func}(); return false'>{label}</a>]"
        return self

    def info(self, info):
        self.comment_after += f"<span class='info'>({info})</span>"
        return self

    def html(self, html):
        self.comment_after += html
        return self

    def needs_restart(self):
        self.comment_after += " <span class='info'>(requires restart)</span>"
        return self

    def needs_reload_ui(self):
        self.comment_after += " <span class='info'>(requires Reload UI)</span>"
        return self
    
    def encode(self, value):
        if isinstance(value, list) and all(isinstance(x, (int, float)) for x in value):
            return json.dumps(value)
        return value

class OptionHTML(OptionInfo):
    def __init__(self, text, refresh=None, component_args=None, hide_if_dir_config_hidden=False):
        self._hide_if_dir_config_hidden = bool(hide_if_dir_config_hidden)
        pending_value = threading.local() if refresh is not None else None
        if callable(text):
            if pending_value is not None or self._hide_if_dir_config_hidden:
                def _html_fn():
                    if pending_value is not None:
                        pending_value.html = None
                    if self._hide_if_dir_config_hidden and getattr(cmd_opts, "hide_ui_dir_config", False):
                        return ""
                    return text()

                self._html_fn = _html_fn
            else:
                self._html_fn = text
        else:
            self._html_fn = None

        base_component_args = component_args
        eff_component_args = base_component_args
        wrapped_refresh = refresh
        if refresh is not None or self._hide_if_dir_config_hidden:
            if refresh is not None:
                def _wrapped_refresh():
                    if self._hide_if_dir_config_hidden and getattr(cmd_opts, "hide_ui_dir_config", False):
                        pending_value.html = ""
                        return ""
                    refreshed = refresh()
                    if isinstance(refreshed, str):
                        pending_value.html = refreshed.strip()
                    elif callable(text):
                        pending_value.html = str(text()).strip()
                    else:
                        pending_value.html = str(text).strip()
                    return refreshed

                wrapped_refresh = _wrapped_refresh

            def _resolved_component_args():
                raw = base_component_args() if callable(base_component_args) else base_component_args
                merged = dict(raw) if isinstance(raw, dict) else {}
                if self._hide_if_dir_config_hidden:
                    merged["visible"] = not getattr(cmd_opts, "hide_ui_dir_config", False)
                if pending_value is not None:
                    val = getattr(pending_value, "html", None)
                    if val is not None:
                        pending_value.html = None
                        merged["value"] = val
                return merged

            eff_component_args = _resolved_component_args

        super().__init__(
            "" if callable(text) else str(text).strip(),
            label='',
            component=lambda **kwargs: gr.HTML(elem_classes="settings-info", **kwargs),
            component_args=eff_component_args,
            refresh=wrapped_refresh,
        )

        self.do_not_save = True

    @property
    def refresh(self):
        if self._hide_if_dir_config_hidden and getattr(cmd_opts, "hide_ui_dir_config", False):
            return None
        return self._refresh

    @refresh.setter
    def refresh(self, value):
        self._refresh = value


def options_section(section_identifier, options_dict):
    for v in options_dict.values():
        if len(section_identifier) == 2:
            v.section = section_identifier
        elif len(section_identifier) == 3:
            v.section = section_identifier[0:2]
            v.category_id = section_identifier[2]

    return options_dict


options_builtin_fields = {"data_labels", "data", "restricted_opts", "typemap"}


class Options:
    typemap = {int: float}

    def __init__(self, data_labels: dict[str, OptionInfo], restricted_opts):
        self.data_labels = data_labels
        self.data = {k: v.default for k, v in self.data_labels.items() if not v.do_not_save}
        self.restricted_opts = restricted_opts

    def __setattr__(self, key, value):
        if key in options_builtin_fields:
            return super(Options, self).__setattr__(key, value)

        if self.data is not None:
            if key in self.data or key in self.data_labels:

                # Check that settings aren't globally frozen
                assert not cmd_opts.freeze_settings, "changing settings is disabled"

                # Get the info related to the setting being changed
                info = self.data_labels.get(key, None)
                if info is not None and info.do_not_save:
                    return

                # Restrict component arguments
                comp_args = info.component_args if info else None
                if isinstance(comp_args, dict) and comp_args.get('visible', True) is False:
                    raise RuntimeError(f"not possible to set '{key}' because it is restricted")

                # Check that this section isn't frozen
                if info is not None and cmd_opts.freeze_settings_in_sections is not None:
                    frozen_sections = list(map(str.strip, cmd_opts.freeze_settings_in_sections.split(','))) # Trim whitespace from section names
                    section_key = info.section[0]
                    section_name = info.section[1]
                    assert section_key not in frozen_sections, f"not possible to set '{key}' because settings in section '{section_name}' ({section_key}) are frozen with --freeze-settings-in-sections"

                # Check that this section of the settings isn't frozen
                if cmd_opts.freeze_specific_settings is not None:
                    frozen_keys = list(map(str.strip, cmd_opts.freeze_specific_settings.split(','))) # Trim whitespace from setting keys
                    assert key not in frozen_keys, f"not possible to set '{key}' because this setting is frozen with --freeze-specific-settings"

                # Check shorthand option which disables editing options in "saving-paths"
                if cmd_opts.hide_ui_dir_config and key in self.restricted_opts:
                    raise RuntimeError(f"not possible to set '{key}' because it is restricted with --hide_ui_dir_config")

                self.data[key] = value
                return

        return super(Options, self).__setattr__(key, value)

    def __getattr__(self, item):
        if item in options_builtin_fields:
            return super(Options, self).__getattribute__(item)

        if self.data is not None:
            if item in self.data:
                return self.data[item]

        if item in self.data_labels:
            return self.data_labels[item].default

        return super(Options, self).__getattribute__(item)

    def set(self, key, value, is_api=False, run_callbacks=True):
        """sets an option and calls its onchange callback, returning True if the option changed and False otherwise"""

        key_existed = key in self.data
        option = self.data_labels[key]
        oldval = self.data[key] if key_existed else option.default
        if oldval == value:
            return False

        if option.do_not_save:
            return False

        if is_api and option.restrict_api:
            return False

        try:
            setattr(self, key, value)
        except RuntimeError:
            return False

        if run_callbacks and option.onchange is not None:
            try:
                option.onchange()
            except Exception as e:
                errors.display(e, f"changing setting {key} to {value}")
                if key_existed:
                    setattr(self, key, oldval)
                else:
                    self.data.pop(key, None)
                if is_api:
                    raise
                return False

        return True

    def get_default(self, key):
        """returns the default value for the key"""

        data_label = self.data_labels.get(key)
        if data_label is None:
            return None

        return data_label.default

    def save(self, filename):
        assert not cmd_opts.freeze_settings, "saving settings is disabled"

        with open(filename, "w", encoding="utf8") as file:
            encoded_data = {}
            for k, v in self.data.items():
                if k in ['ays_custom_sigmas', 'reforge_ays_custom_sigmas']:
                    encoded_data[k] = self.data_labels[k].encode(v)
                else:
                    encoded_data[k] = v
            json.dump(encoded_data, file, indent=4, ensure_ascii=False)

    def same_type(self, x, y):
        if x is None or y is None:
            return True

        type_x = self.typemap.get(type(x), type(x))
        type_y = self.typemap.get(type(y), type(y))

        return type_x == type_y

    def _parse_value(self, key, value):
        info = self.data_labels.get(key)
        if info and isinstance(info.default, list) and isinstance(value, str):
            if key in ['ays_custom_sigmas', 'reforge_ays_custom_sigmas']:  # Only parse these specific settings
                try:
                    return json.loads(value)
                except json.JSONDecodeError:
                    return [float(x.strip()) for x in value.strip('[]').split(',')]
        return value

    def load(self, filename):
        try:
            with open(filename, "r", encoding="utf8") as file:
                self.data = json.load(file)
            
            # Parse values
            self.data = {k: self._parse_value(k, v) for k, v in self.data.items()}
        except FileNotFoundError:
            self.data = {}
        except Exception:
            errors.report(f'\nCould not load settings\nThe config file "{filename}" is likely corrupted\nIt has been moved to the "tmp/config.json"\nReverting config to default\n\n''', exc_info=True)
            os.replace(filename, os.path.join(script_path, "tmp", "config.json"))
            self.data = {}
        # 1.6.0 VAE defaults
        if self.data.get('sd_vae_as_default') is not None and self.data.get('sd_vae_overrides_per_model_preferences') is None:
            self.data['sd_vae_overrides_per_model_preferences'] = not self.data.get('sd_vae_as_default')

        # 1.1.1 quicksettings list migration
        if self.data.get('quicksettings') is not None and self.data.get('quicksettings_list') is None:
            self.data['quicksettings_list'] = [i.strip() for i in self.data.get('quicksettings').split(',')]

        if self.data.get('quicksettings_list') == ["sd_model_checkpoint", "sd_vae", "sd_text_encoder"] and 'sd_checkpoint_load_mode' not in self.data:
            self.data['quicksettings_list'] = ["sd_model_checkpoint", "sd_vae", "sd_text_encoder", "sd_checkpoint_load_mode"]

        # 1.4.0 ui_reorder
        if isinstance(self.data.get('ui_reorder'), str) and self.data.get('ui_reorder') and "ui_reorder_list" not in self.data:
            self.data['ui_reorder_list'] = [i.strip() for i in self.data.get('ui_reorder').split(',')]

        if isinstance(self.data.get('res_step'), str):
            raw_step = self.data['res_step'].strip()
            self.data['res_step'] = int(raw_step) if raw_step in ("8", "16", "32", "64", "128", "256") else 8

        if self.data.get('sd_sampling') == "ldm patched (Comfy)":
            print('Warning: the "ldm patched (Comfy)" sampling backend saved in the settings no longer exists, A1111 samplers use the A1111 implementation', file=sys.stderr)

        bad_settings = 0
        for k, v in self.data.items():
            info = self.data_labels.get(k, None)
            if info is not None and not self.same_type(info.default, v):
                print(f"Warning: bad setting value: {k}: {v} ({type(v).__name__}; expected {type(info.default).__name__})", file=sys.stderr)
                bad_settings += 1

        if bad_settings > 0:
            print(f"The program is likely to not work with bad settings.\nSettings file: {filename}\nEither fix the file, or delete it and restart.", file=sys.stderr)

    def onchange(self, key, func, call=True):
        item = self.data_labels.get(key)
        item.onchange = func

        if call:
            func()

    def dumpjson(self, include_comments=True):
        d = {k: self.data.get(k, v.default) for k, v in self.data_labels.items()}
        if include_comments:
            d["_comments_before"] = {k: v.comment_before for k, v in self.data_labels.items() if v.comment_before is not None}
            d["_comments_after"] = {k: v.comment_after for k, v in self.data_labels.items() if v.comment_after is not None}

        item_categories = {}
        for item in self.data_labels.values():
            if item.section[0] is None:
                continue
            category = categories.mapping.get(item.category_id)
            category = "Uncategorized" if category is None else category.label
            if category not in item_categories:
                item_categories[category] = item.section[1]

        # _categories is a list of pairs: [section, category]. Each section (a setting page) will get a special heading above it with the category as text.
        d["_categories"] = [[v, k] for k, v in item_categories.items()] + [["Defaults", "Other"]]

        return json.dumps(d)

    def dump_comments(self):
        return {
            "_comments_before": {k: v.comment_before for k, v in self.data_labels.items() if v.comment_before is not None},
            "_comments_after": {k: v.comment_after for k, v in self.data_labels.items() if v.comment_after is not None},
        }

    def add_option(self, key, info):
        self.data_labels[key] = info
        if key not in self.data and not info.do_not_save:
            self.data[key] = info.default

    def reorder(self):
        """Reorder settings so that:
            - all items related to section always go together
            - all sections belonging to a category go together
            - sections inside a category are ordered alphabetically
            - categories are ordered by creation order

        Category is a superset of sections: for category "postprocessing" there could be multiple sections: "face restoration", "upscaling".

        This function also changes items' category_id so that all items belonging to a section have the same category_id.
        """

        category_ids = {}
        section_categories = {}

        settings_items = self.data_labels.items()
        for _, item in settings_items:
            if item.section not in section_categories:
                section_categories[item.section] = item.category_id

        for _, item in settings_items:
            item.category_id = section_categories.get(item.section)

        for category_id in categories.mapping:
            if category_id not in category_ids:
                category_ids[category_id] = len(category_ids)

        def sort_key(x):
            item: OptionInfo = x[1]
            category_order = category_ids.get(item.category_id, len(category_ids))
            section_order = item.section[1]

            return category_order, section_order

        self.data_labels = dict(sorted(settings_items, key=sort_key))

    def cast_value(self, key, value):
        """casts an arbitrary to the same type as this setting's value with key
        Example: cast_value("eta_noise_seed_delta", "12") -> returns 12 (an int rather than str)
        """

        if value is None:
            return None

        default_value = self.data_labels[key].default
        if default_value is None:
            default_value = getattr(self, key, None)
        if default_value is None:
            return None

        expected_type = type(default_value)
        if expected_type == bool and value == "False":
            value = False
        else:
            value = expected_type(value)

        return value


@dataclass
class OptionsCategory:
    id: str
    label: str

class OptionsCategories:
    def __init__(self):
        self.mapping = {}

    def register_category(self, category_id, label):
        if category_id in self.mapping:
            return category_id

        self.mapping[category_id] = OptionsCategory(category_id, label)


categories = OptionsCategories()
