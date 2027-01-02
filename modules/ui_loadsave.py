import hashlib
import json
import os

import gradio as gr

from modules import errors
from modules.ui_components import ToolButton, InputAccordionImpl


def radio_choices(comp):  # gradio 3.41 changes choices from list of values to list of pairs
    return [x[0] if isinstance(x, tuple) else x for x in getattr(comp, 'choices', [])]


class UiLoadsave:
    """allows saving and restoring default values for gradio components"""

    def __init__(self, filename):
        self.filename = filename
        self.ui_settings = {}
        self.component_mapping = {}
        self.extension_panels = {}
        self.error_loading = False
        self.finalized_ui = False

        self.ui_defaults_view = None
        self.ui_defaults_apply = None
        self.ui_defaults_review = None

        try:
            self.ui_settings = self.read_from_file()
        except FileNotFoundError:
            pass
        except Exception as e:
            self.error_loading = True
            errors.display(e, "loading settings")

    def add_component(self, path, x):
        """adds component to the registry of tracked components"""

        assert not self.finalized_ui

        def apply_field(obj, field, condition=None, init_field=None):
            key = f"{path}/{field}"

            if getattr(obj, 'custom_script_source', None) is not None:
                key = f"customscript/{obj.custom_script_source}/{key}"

            if getattr(obj, 'do_not_save_to_config', False):
                return

            saved_value = self.ui_settings.get(key, None)

            if isinstance(obj, gr.Accordion) and isinstance(x, InputAccordionImpl) and field == 'value':
                field = 'open'

            if saved_value is None:
                self.ui_settings[key] = getattr(obj, field)
            elif condition and not condition(saved_value):
                pass
            else:
                if isinstance(obj, gr.Textbox) and field == 'value':  # due to an undesirable behavior of gr.Textbox, if you give it an int value instead of str, everything dies
                    saved_value = str(saved_value)
                elif isinstance(obj, gr.Number) and field == 'value':
                    try:
                        saved_value = float(saved_value)
                    except ValueError:
                        return

                default_value = getattr(obj, field)
                setattr(obj, field, saved_value)
                if field == 'value' and saved_value != default_value:
                    obj._ui_config_restored = True
                if init_field is not None:
                    init_field(saved_value)

            if field == 'value' and key not in self.component_mapping:
                self.component_mapping[key] = obj

        if type(x) in [gr.Slider, gr.Radio, gr.Checkbox, gr.Textbox, gr.Number, gr.Dropdown, ToolButton, gr.Button] and x.visible:
            apply_field(x, 'visible')

        if type(x) == gr.Slider:
            apply_field(x, 'value')
            apply_field(x, 'minimum')
            apply_field(x, 'maximum')
            apply_field(x, 'step')

        if type(x) == gr.Radio:
            apply_field(x, 'value', lambda val: val in radio_choices(x))

        if type(x) == gr.Checkbox:
            apply_field(x, 'value')

        if type(x) == gr.Textbox:
            apply_field(x, 'value')

        if type(x) == gr.Number:
            apply_field(x, 'value')

        if type(x) == gr.Dropdown:
            def check_dropdown(val):
                choices = radio_choices(x)
                if isinstance(val, str) and val not in choices and val in getattr(x, "hidden_schedulers", ()):
                    x.choices.append((val, val))
                    return True
                if getattr(x, 'allow_custom_value', False):
                    if getattr(x, 'multiselect', False):
                        return isinstance(val, list) and all(isinstance(value, str) for value in val)
                    return isinstance(val, str)
                if getattr(x, 'multiselect', False):
                    return isinstance(val, list) and all(value in choices for value in val)
                else:
                    return val in choices

            apply_field(x, 'value', check_dropdown, getattr(x, 'init_field', None))

        if type(x) == InputAccordionImpl:
            if hasattr(x, 'custom_script_source'):
                x.accordion.custom_script_source = x.custom_script_source
            if x.accordion.visible:
                apply_field(x.accordion, 'visible')
            apply_field(x, 'value')
            apply_field(x.accordion, 'value')

        def check_tab_id(tab_id):
            tab_items = list(filter(lambda e: isinstance(e, gr.TabItem), x.children))
            if type(tab_id) == str:
                tab_ids = [t.id for t in tab_items]
                return tab_id in tab_ids
            elif type(tab_id) == int:
                return 0 <= tab_id < len(tab_items)
            else:
                return False

        if type(x) == gr.Tabs:
            apply_field(x, 'selected', check_tab_id)

    def _register_extension_panels(self, container, tab):
        """Stable per-tab layout keys, including nested accordions in repeated extension tabs."""
        occurrences = {}

        def visit(block, parent):
            if isinstance(block, (gr.Accordion, gr.TabItem)):
                label = getattr(block, "label", None) or getattr(block, "elem_id", None) or "Panel"
                base = f"{parent}/{label}"
                count = occurrences[base] = occurrences.get(base, 0) + 1
                parent = base if count == 1 else f"{base} ({count})"

                if isinstance(block, gr.Accordion) and not getattr(block, "do_not_save_to_config", False):
                    path = f"{parent}/open"
                    # Use the original label path, independent of Gradio IDs and client-side translation.
                    key = hashlib.sha256(path.encode()).hexdigest()[:20]
                    self.extension_panels[key] = path
                    classes = ["extension-panel", f"panel-key-{key}"]
                    saved = self.ui_settings.get(path)
                    if isinstance(saved, bool):
                        classes.append("panel-default-open" if saved else "panel-default-closed")
                    block.elem_classes = [*(block.elem_classes or []), *classes]

            for child in getattr(block, "children", ()):
                visit(child, parent)

        visit(container, f"{tab}/Extension panels")

    def add_block(self, x, path=""):
        """adds all components inside a gradio block x to the registry of tracked components"""

        if hasattr(x, 'children'):
            if getattr(x, 'elem_id', None) == f"{path}_script_container":
                self._register_extension_panels(x, path)
            if isinstance(x, gr.Tabs) and x.elem_id is not None:
                # Tabs element can't have a label, have to use elem_id instead
                self.add_component(f"{path}/Tabs@{x.elem_id}", x)
            for c in x.children:
                self.add_block(c, path)
        elif x.label is not None:
            self.add_component(f"{path}/{x.label}", x)
        elif isinstance(x, gr.Button) and x.value is not None:
            self.add_component(f"{path}/{x.value}", x)

    def read_from_file(self):
        with open(self.filename, "r", encoding="utf8") as file:
            return json.load(file)

    def write_to_file(self, current_ui_settings):
        with open(self.filename, "w", encoding="utf8") as file:
            json.dump(current_ui_settings, file, indent=4, ensure_ascii=False)

    def dump_defaults(self):
        """saves default values to a file unless the file is present and there was an error loading default values at start"""

        if self.error_loading and os.path.exists(self.filename):
            return

        self.write_to_file(self.ui_settings)

    def iter_changes(self, current_ui_settings, values):
        """
        given a dictionary with defaults from a file and current values from gradio elements, returns
        an iterator over tuples of values that are not the same between the file and the current;
        tuple contents are: path, old value, new value
        """

        for (path, component), new_value in zip(self.component_mapping.items(), values):
            old_value = current_ui_settings.get(path)

            choices = radio_choices(component)
            if isinstance(new_value, int) and choices:
                if new_value >= len(choices):
                    continue

                new_value = choices[new_value]
                if isinstance(new_value, tuple):
                    new_value = new_value[0]

            # Older UI configs store integer defaults for controls that now accept text.
            if isinstance(component, gr.Textbox) and isinstance(old_value, int):
                old_value = str(old_value)

            if new_value == old_value:
                continue

            if old_value is None and (new_value == '' or new_value == []):
                continue

            yield path, old_value, new_value

        # Only explicit panel preferences are submitted. A PNG import or a lazy
        # mount alone must not override the user's saved layout.
        if self.extension_panels and len(values) > len(self.component_mapping):
            try:
                panels = json.loads(values[-1])
            except (ValueError, TypeError):
                return
            if isinstance(panels, dict):
                for key, path in self.extension_panels.items():
                    new_value = panels.get(key)
                    old_value = current_ui_settings.get(path)
                    if isinstance(new_value, bool) and old_value != new_value:
                        yield path, old_value, new_value

    def ui_view(self, *values):
        text = ["<table><thead><tr><th>Path</th><th>Old value</th><th>New value</th></thead><tbody>"]

        import html as _html

        for path, old_value, new_value in self.iter_changes(self.read_from_file(), values):
            if old_value is None:
                old_html = "<span class='ui-defaults-none'>None</span>"
            else:
                old_html = _html.escape(str(old_value))

            text.append(f"<tr><td>{_html.escape(str(path))}</td><td>{old_html}</td><td>{_html.escape(str(new_value))}</td></tr>")

        if len(text) == 1:
            text.append("<tr><td colspan=3>No changes</td></tr>")

        text.append("</tbody>")
        return "".join(text)

    def ui_apply(self, *values):
        num_changed = 0

        current_ui_settings = self.read_from_file()

        for path, _, new_value in self.iter_changes(current_ui_settings.copy(), values):
            num_changed += 1
            current_ui_settings[path] = new_value

        if num_changed == 0:
            return "No changes."

        self.write_to_file(current_ui_settings)

        return f"Wrote {num_changed} changes."

    def create_ui(self):
        """creates ui elements for editing defaults UI, without adding any logic to them"""

        gr.HTML(
            f"This page allows you to change default values in UI elements on other tabs.<br />"
            f"Make your changes, press 'View changes' to review the changed default values,<br />"
            f"then press 'Apply' to write them to {self.filename}.<br />"
            "New defaults apply after restarting the UI.<br />"
            "Your browser remembers which extension panels you open. Apply also saves that layout "
            "and the controls each extension allows Defaults to manage."
        )

        with gr.Row():
            self.ui_defaults_view = gr.Button(value='View changes', elem_id="ui_defaults_view", variant="secondary")
            self.ui_defaults_apply = gr.Button(value='Apply', elem_id="ui_defaults_apply", variant="primary")

        self.ui_defaults_review = gr.HTML("")

    def setup_ui(self):
        """adds logic to elements created with create_ui; all add_block class must be made before this"""

        assert not self.finalized_ui
        self.finalized_ui = True

        inputs = list(self.component_mapping.values())
        if self.extension_panels:
            inputs.append(gr.Textbox(value="{}", visible="hidden", interactive=True, elem_id="extension_panel_states"))
        self.ui_defaults_view.click(fn=self.ui_view, inputs=inputs, outputs=[self.ui_defaults_review])
        self.ui_defaults_apply.click(fn=self.ui_apply, inputs=inputs, outputs=[self.ui_defaults_review])
