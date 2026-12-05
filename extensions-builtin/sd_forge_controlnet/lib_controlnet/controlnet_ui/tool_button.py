from functools import wraps

import gradio as gr

class ToolButton(gr.Button, gr.components.FormComponent):
    """Small button with single emoji as text, fits inside gradio forms"""

    webui_do_not_create_gradio_pyi_thank_you = True

    # the signature of gr.Button: Gradio 4 writes to /config only the props the signature names
    @wraps(gr.Button.__init__)
    def __init__(self, **kwargs):
        super().__init__(variant="tool", 
                         elem_classes=kwargs.pop('elem_classes', []) + ["cnet-toolbutton"], 
                         **kwargs)

    def get_block_name(self):
        return "button"
