from functools import wraps

import gradio as gr
from modules import gradio_extensions  # noqa: F401


class FormComponent:
    webui_do_not_create_gradio_pyi_thank_you = True

    def get_expected_parent(self):
        return gr.components.Form


gr.Dropdown.get_expected_parent = FormComponent.get_expected_parent


def scheduler_dropdown(elem_id, *, use_same=False, label="Schedule type"):
    from modules import sd_schedulers

    labels = sd_schedulers.visible_scheduler_labels()
    choices = ["Use same scheduler", *labels] if use_same else labels
    dropdown = gr.Dropdown(label=label, elem_id=elem_id, choices=choices, value=choices[0], allow_custom_value=False)
    # Gradio clears a value that isn't in the list. Saved defaults, presets and
    # infotext can restore a valid hidden scheduler without exposing all of them.
    dropdown.hidden_schedulers = {s.label for s in sd_schedulers.schedulers if s.label not in labels}
    if dropdown.hidden_schedulers:
        from modules_forge import family_controls

        def select(value):
            # Remove a restored hidden choice once the user switches away from it.
            return family_controls.scheduler_update(dropdown, value)

        dropdown.input(fn=select, inputs=[dropdown], outputs=[dropdown], show_progress=False)
    return dropdown


class ToolButton(gr.Button, FormComponent):
    """Small button with single emoji as text, fits inside gradio forms"""

    @wraps(gr.Button.__init__)
    def __init__(self, value="", *args, elem_classes=None, **kwargs):
        elem_classes = elem_classes or []
        super().__init__(*args, elem_classes=["tool", *elem_classes], value=value, **kwargs)

    def get_block_name(self):
        return "button"


class ResizeHandleRow(gr.Row):
    """Same as gr.Row but fits inside gradio forms"""
    webui_do_not_create_gradio_pyi_thank_you = True

    @wraps(gr.Row.__init__)
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.elem_classes.append("resize-handle-row")

    def get_block_name(self):
        return "row"

class FormRow(gr.Row, FormComponent):
    """Same as gr.Row but fits inside gradio forms"""

    def get_block_name(self):
        return "row"


class FormColumn(gr.Column, FormComponent):
    """Same as gr.Column but fits inside gradio forms"""

    def get_block_name(self):
        return "column"


class FormGroup(gr.Group, FormComponent):
    """Same as gr.Group but fits inside gradio forms"""

    def get_block_name(self):
        return "group"


class FormHTML(gr.HTML, FormComponent):
    """Same as gr.HTML but fits inside gradio forms"""

    def get_block_name(self):
        return "html"


class FormColorPicker(gr.ColorPicker, FormComponent):
    """Same as gr.ColorPicker but fits inside gradio forms"""

    def get_block_name(self):
        return "colorpicker"


class DropdownMulti(gr.Dropdown, FormComponent):
    """Same as gr.Dropdown but always multiselect"""

    @wraps(gr.Dropdown.__init__)
    def __init__(self, **kwargs):
        kwargs['multiselect'] = True
        super().__init__(**kwargs)

    def get_block_name(self):
        return "dropdown"


class DropdownEditable(gr.Dropdown, FormComponent):
    """Same as gr.Dropdown but allows editing value"""

    @wraps(gr.Dropdown.__init__)
    def __init__(self, **kwargs):
        kwargs['allow_custom_value'] = True
        super().__init__(**kwargs)

    def get_block_name(self):
        return "dropdown"

class InputAccordionImpl(gr.Checkbox):
    """A gr.Accordion that can be used as an input - returns True if open, False if closed.

    Actually just a hidden checkbox, but creates an accordion that follows and is followed by the state of the checkbox.
    """

    webui_do_not_create_gradio_pyi_thank_you = True

    accordion_id_set = set()

    global_index = 0

    @wraps(gr.Checkbox.__init__)
    def __init__(self, value=None, setup=False, unlinked=False, **kwargs):
        if not setup:
            super().__init__(value=value, **kwargs)
            return

        self.accordion_id = kwargs.get('elem_id')
        if self.accordion_id is None:
            self.accordion_id = f"input-accordion-{InputAccordionImpl.global_index}"
            InputAccordionImpl.global_index += 1

        if not InputAccordionImpl.accordion_id_set:
            from modules import script_callbacks
            script_callbacks.on_script_unloaded(InputAccordionImpl.reset)
        if self.accordion_id in InputAccordionImpl.accordion_id_set:
            count = 1
            while (unique_id := f'{self.accordion_id}-{count}') in InputAccordionImpl.accordion_id_set:
                count += 1
            self.accordion_id = unique_id
        InputAccordionImpl.accordion_id_set.add(self.accordion_id)

        user_classes = kwargs.get("elem_classes")
        if isinstance(user_classes, str):
            extra_classes = [user_classes]
        elif user_classes:
            extra_classes = list(user_classes)
        else:
            extra_classes = []

        accordion_classes = ["input-accordion"]
        if unlinked:
            accordion_classes.append("input-accordion-unlinked")
        for cls in extra_classes:
            if cls and cls not in accordion_classes:
                accordion_classes.append(cls)

        kwargs_checkbox = {
            **kwargs,
            "elem_id": f"{self.accordion_id}-checkbox",
            "visible": False,
        }
        super().__init__(value=value, **kwargs_checkbox)

        self.change(fn=None, js='function(checked){ inputAccordionChecked("' + self.accordion_id + '", checked); }', inputs=[self])

        kwargs_accordion = {
            **kwargs,
            "elem_id": self.accordion_id,
            "label": kwargs.get('label', 'Accordion'),
            "elem_classes": accordion_classes,
            "open": value,
        }

        self.accordion = gr.Accordion(**kwargs_accordion)

    def extra(self):
        """Allows you to put something into the label of the accordion.

        Use it like this:

        ```
        with InputAccordion(False, label="Accordion") as acc:
            with acc.extra():
                FormHTML(value="hello", min_width=0)

            ...
        ```
        """

        return gr.Column(elem_id=self.accordion_id + '-extra', elem_classes='input-accordion-extra', min_width=0)

    def __enter__(self):
        self.accordion.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.accordion.__exit__(exc_type, exc_val, exc_tb)

    def get_block_name(self):
        return "checkbox"

    @classmethod
    def reset(cls):
        cls.global_index = 0
        cls.accordion_id_set.clear()


def InputAccordion(value=None, **kwargs):
    return InputAccordionImpl(value=value, setup=True, **kwargs)
