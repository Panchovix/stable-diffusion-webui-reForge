import gradio as gr

from modules import scripts, sd_models, sd_samplers, shared
from modules.infotext_utils import PasteField
from modules.ui_common import create_refresh_button
from modules.ui_components import InputAccordion, scheduler_dropdown


class ScriptRefiner(scripts.ScriptBuiltinUI):
    section = "accordions"
    create_group = False

    def __init__(self):
        pass

    def title(self):
        return "Refiner"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        with InputAccordion(False, label="Refiner", elem_id=self.elem_id("enable"), elem_classes=["reforge-refiner"]) as enable_refiner:
            with gr.Row():
                refiner_checkpoint = gr.Dropdown(label='Checkpoint', elem_id=self.elem_id("checkpoint"), choices=["", *sd_models.checkpoint_tiles()], value='', tooltip="switch to another model in the middle of generation; leave blank to keep current checkpoint")
                create_refresh_button(refiner_checkpoint, sd_models.list_models, lambda: {"choices": sd_models.checkpoint_tiles()}, self.elem_id("checkpoint_refresh"))

                refiner_switch_at = gr.Slider(value=0.8, label="Switch at", minimum=0.01, maximum=1.0, step=0.01, elem_id=self.elem_id("switch_at"), tooltip="fraction of sampling steps when the switch to refiner should happen; 1=never, 0.5=switch in the middle of generation")

            with gr.Row():
                refiner_sampler = gr.Dropdown(label='Sampler', elem_id=self.elem_id("refiner_sampler"), choices=["Use same sampler"] + sd_samplers.visible_sampler_names(), value="Use same sampler", allow_custom_value=False)
                refiner_scheduler = scheduler_dropdown(self.elem_id("refiner_scheduler"), use_same=True)
                refiner_cfg_scale = gr.Slider(minimum=0.0, maximum=30.0, step=0.5, value=0.0, label="CFG Scale", elem_id=self.elem_id("refiner_cfg_scale"), tooltip="CFG scale after switching to refiner; 0 keeps the base CFG scale")

            with gr.Accordion("Refiner LoRAs", open=False):
                refiner_loras = gr.Textbox(
                    label="LoRA rules", value=shared.opts.refiner_lora_replacement, lines=3,
                    elem_id=self.elem_id("refiner_loras"), placeholder="-*\nportrait+0.8",
                    info="One rule per line: old=new replaces an exact name, -name removes it, "
                         "-* removes all, name+0.8 adds a LoRA. Removals run first, then replacements, then additions. Native image models use the current checkpoint.",
                )
                refiner_loras.do_not_save_to_config = True

        def lookup_checkpoint(title):
            info = sd_models.get_closet_checkpoint_match(title)
            return None if info is None else info.title

        def parse_cfg(value):
            try:
                v = float(value)
                return v if v > 0 else 0.0
            except (TypeError, ValueError):
                return 0.0

        self.infotext_fields = [
            PasteField(enable_refiner, lambda d: any(k in d for k in ('Refiner', 'Refiner switch at', 'Refiner CFG scale', 'Refiner sampler', 'Refiner schedule type', 'Refiner LoRA rules'))),
            PasteField(refiner_checkpoint, lambda d: lookup_checkpoint(d.get('Refiner')), api="refiner_checkpoint"),
            PasteField(refiner_switch_at, 'Refiner switch at', api="refiner_switch_at"),
            PasteField(refiner_sampler, lambda d: d.get('Refiner sampler', 'Use same sampler'), api="refiner_sampler"),
            PasteField(refiner_scheduler, lambda d: d.get('Refiner schedule type', 'Use same scheduler'), api="refiner_scheduler"),
            PasteField(refiner_cfg_scale, lambda d: parse_cfg(d.get('Refiner CFG scale', 0.0)), api="refiner_cfg_scale"),
            PasteField(refiner_loras, lambda d: d.get("Refiner LoRA rules", ""), api="refiner_lora_replacement"),
        ]

        return enable_refiner, refiner_checkpoint, refiner_switch_at, refiner_sampler, refiner_scheduler, refiner_cfg_scale, refiner_loras

    def setup(self, p, enable_refiner, refiner_checkpoint, refiner_switch_at, refiner_sampler, refiner_scheduler, refiner_cfg_scale, refiner_loras=""):
        # checkpoint/CFG changes apply in sd_samplers_common.apply_refiner or staged paths
        ckpt = None if refiner_checkpoint in (None, "", "None") else refiner_checkpoint
        samp = None if refiner_sampler in (None, "", "None", "Use same sampler") else refiner_sampler
        sched = None if refiner_scheduler in (None, "", "None", "Use same scheduler") else refiner_scheduler
        try:
            cfg_val = float(refiner_cfg_scale) if refiner_cfg_scale not in (None, "") else 0.0
        except (TypeError, ValueError):
            cfg_val = 0.0
        cfg = cfg_val if cfg_val > 0 else None

        p.refiner_lora_replacement = (refiner_loras or "").strip() if enable_refiner else ""
        if not enable_refiner or (ckpt is None and samp is None and sched is None and cfg is None and not p.refiner_lora_replacement):
            p.refiner_checkpoint = None
            p.refiner_switch_at = None
            p.refiner_cfg_scale = None
            p.refiner_sampler = None
            p.refiner_scheduler = None
        else:
            p.refiner_checkpoint = ckpt
            p.refiner_switch_at = refiner_switch_at
            p.refiner_cfg_scale = cfg
            p.refiner_sampler = samp
            p.refiner_scheduler = sched
