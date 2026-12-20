# Based on Spectrum Integrated from Haoming02/sd-webui-forge-classic (neo).
import weakref

import gradio as gr

from lib_spectrum import CONTROLS, FIELDS, parameters, presets
from lib_spectrum.forecaster import SpectrumNode
from modules import scripts, shared
from modules.infotext_utils import PasteField
from modules.ui_components import InputAccordion


def flag(value):
    return str(value).strip().lower() in ("true", "1", "on", "yes")


class SpectrumForForge(scripts.Script):
    sorting_priority = 2026
    supports_native_gallery = True
    media_tabs = ("video",)

    def title(self):
        return "Spectrum Integrated"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img=False):
        prefix = f"{self.tabname}_spectrum"
        sliders = []
        with InputAccordion(False, label=self.title(), elem_id=prefix) as enabled:
            for start, end in ((0, 2), (2, 4), (4, 5), (5, 7)):
                with gr.Row():
                    for key, (low, high, step, default, label, info) in zip(FIELDS[start:end], CONTROLS[start:end]):
                        sliders.append(gr.Slider(low, high, value=default, step=step, label=label,
                                                 info=info, elem_id=f"{prefix}_{key}"))
            with gr.Accordion("Spectrum presets", open=False, elem_id=prefix + "_presets"):
                name = gr.Dropdown(label="Preset name", choices=presets.choices(), value=None,
                                   allow_custom_value=True, elem_id=prefix + "_name")
                with gr.Row():
                    load = gr.Button("Apply preset", elem_id=prefix + "_load")
                    save = gr.Button("Save preset", elem_id=prefix + "_save", variant="primary")
                    delete = gr.Button("Delete preset", elem_id=prefix + "_delete", variant="stop")
                for item in (name, load, save, delete):
                    item.do_not_save_to_config = True
                name.focus(lambda: gr.update(choices=presets.choices()), inputs=[], outputs=name, queue=False, show_progress=False)
                load.click(presets.load, inputs=name, outputs=sliders, queue=False)
                save.click(presets.change, inputs=[name, *sliders], outputs=name, queue=False)
                delete.click(presets.change, inputs=name, outputs=name, queue=False)

        self.infotext_fields = [
            PasteField(enabled, lambda d: flag(d.get("spec_enabled", "spec_w" in d))),
            *[PasteField(component, key) for key, component in zip(FIELDS, sliders)],
        ]
        self.paste_field_names = ["spec_enabled", *FIELDS]
        return [enabled, *sliders]

    def process_before_every_sampling(self, p, enable, *args, **kwargs):
        if not flag(enable):
            return
        if shared.opts.skip_early_cond > 0 or shared.opts.s_min_uncond > 0 or getattr(p, "s_min_uncond", 0):
            print("Spectrum Integrated skipped because negative prompt skipping is active.")
            return
        values = parameters(args)
        job = weakref.ref(p)

        def hires_steps():
            current = job()
            if current is not None and getattr(current, "is_hr_pass", False):
                return current.hr_second_pass_steps or current.steps
            return None

        objects = p.sd_model.forge_objects
        counts = vars(p).setdefault("_spectrum_counts", {"full": 0, "predicted": 0})
        objects.unet = SpectrumNode.patch(objects.unet, p.steps, *values, hires=hires_steps, counts=counts)
        p.extra_generation_params.update(spec_enabled=True, **dict(zip(FIELDS, values)))

    def postprocess(self, p, processed, *args):
        counts = vars(p).pop("_spectrum_counts", None)
        if counts:
            print(f"Spectrum Integrated: {counts['full']} full evaluations, {counts['predicted']} predictions")
