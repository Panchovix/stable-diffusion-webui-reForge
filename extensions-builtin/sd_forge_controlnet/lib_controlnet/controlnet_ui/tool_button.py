from functools import wraps

import gradio as gr

class ToolButton(gr.Button, gr.components.FormComponent):
    """Small button with single emoji as text, fits inside gradio forms"""

    webui_do_not_create_gradio_pyi_thank_you = True

    # the signature of gr.Button: Gradio 4 writes to /config only the props the signature names
    @wraps(gr.Button.__init__)
    def __init__(self, **kwargs):
        # Gradio 4 builds the button again from its constructor arguments when an event updates it
        kwargs.pop("variant", None)
        elem_classes = list(kwargs.pop("elem_classes", None) or [])
        super().__init__(variant="tool",
                         elem_classes=elem_classes + [c for c in ["cnet-toolbutton"] if c not in elem_classes],
                         **kwargs)

    def get_block_name(self):
        return "button"
