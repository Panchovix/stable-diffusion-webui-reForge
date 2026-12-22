import gradio as gr

from modules import scripts, sd_samplers, shared
from modules.infotext_utils import PasteField
from modules_forge import flow_match
from modules.ui_components import FormRow, FormGroup, scheduler_dropdown


class ScriptSampler(scripts.ScriptBuiltinUI):
    section = "sampler"
    media_tabs = scripts.MEDIA_TABS

    def __init__(self):
        self.steps = None
        self.sampler_name = None
        self.scheduler = None

    def title(self):
        return "Sampler"

    def ui(self, is_img2img):
        sampler_names = [x.name for x in sd_samplers.visible_samplers()]

        if shared.opts.samplers_in_dropdown:
            with FormRow(elem_id=f"sampler_selection_{self.tabname}"):
                self.sampler_name = gr.Dropdown(label='Sampling method', elem_id=f"{self.tabname}_sampling", choices=sampler_names, value=sampler_names[0], allow_custom_value=False)
                self.scheduler = scheduler_dropdown(f"{self.tabname}_scheduler")
                self.steps = gr.Slider(minimum=1, maximum=150, step=1, elem_id=f"{self.tabname}_steps", label="Sampling steps", value=20)
        else:
            with FormGroup(elem_id=f"sampler_selection_{self.tabname}"):
                self.steps = gr.Slider(minimum=1, maximum=150, step=1, elem_id=f"{self.tabname}_steps", label="Sampling steps", value=20)
                self.sampler_name = gr.Radio(label='Sampling method', elem_id=f"{self.tabname}_sampling", choices=sampler_names, value=sampler_names[0])
                self.scheduler = scheduler_dropdown(f"{self.tabname}_scheduler")

        self.infotext_fields = [
            PasteField(self.steps, "Steps", api="steps"),
            PasteField(self.sampler_name, sd_samplers.get_sampler_from_infotext, api="sampler_name"),
            PasteField(self.scheduler, sd_samplers.get_scheduler_from_infotext, api="scheduler"),
        ]

        fields = [self.steps, self.sampler_name, self.scheduler]
        fields.extend(self.flow_match_controls())
        if self.tabname == "txt2img":
            fields.extend(self.flow_match_controls(hires=True))
        return tuple(fields)

    def flow_match_controls(self, hires=False):
        label = "Hires " if hires else ""
        default = "Use same" if hires else "Use settings"
        prefix = self.tabname + ("_hr" if hires else "") + "_flow_match"
        with FormRow(elem_id=prefix, elem_classes=["flow-match-controls"]):
            curve = gr.Dropdown(label=label + "FlowMatch curve", elem_id=prefix + "_curve",
                                choices=[default, "Base", *flow_match.CURVES], value=default)
            mode = gr.Dropdown(label=label + "FlowMatch mode", elem_id=prefix + "_mode",
                               choices=[default, *flow_match.MODES], value=default)
        self.infotext_fields.extend([
            PasteField(curve, lambda d: d.get(label + "FlowMatch curve", default)),
            PasteField(mode, lambda d: d.get(label + "FlowMatch mode", default)),
        ])
        return curve, mode

    def setup(self, p, steps, sampler_name, scheduler, curve=None, mode=None, hr_curve=None, hr_mode=None):
        p.steps = steps
        p.sampler_name = sampler_name
        p.scheduler = scheduler
        flow_match.apply_selection(p, "", curve, mode)
        flow_match.apply_selection(p, "hr_", hr_curve, hr_mode)
