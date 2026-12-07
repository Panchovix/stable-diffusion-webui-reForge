import html
import os
import types
from contextlib import closing

import gradio as gr

import modules.infotext_utils as parameters_copypaste
from modules import processing, progress, scripts, sd_models, shared, ui_common, ui_extra_networks, ui_toprow
from modules.call_queue import wrap_gradio_gpu_call, wrap_queued_call
from modules.infotext_utils import PasteField, create_override_settings_dict
from modules.shared import opts
from modules.ui_components import FormGroup, FormRow, ResizeHandleRow, ToolButton
from modules_forge import family_controls, main_thread

LABELS = {'video': 'Video', 'audio': 'Audio'}
MAKES = {'image': 'images', 'video': 'video', 'av': 'video with audio', 'audio': 'audio'}
tabs = {}


def batch_sliders(tabname):
    batch_count = gr.Slider(minimum=1, step=1, label='Batch count', value=1, elem_id=f"{tabname}_batch_count")
    # the video recipes make one video per batch
    batch_size = gr.Slider(minimum=1, maximum=50, step=1, label='Batch size', value=1, elem_id=f"{tabname}_batch_size") if tabname == 'audio' else None
    return batch_count, batch_size


def hidden():
    return gr.update(value=None, visible=False)


def restore_progress(id_task):
    res = progress.restore_progress(id_task)
    # its fallback has the outputs of txt2img: gallery, generation info, infotext and log
    return res if len(res) == 6 else (res[0], gr.update(), gr.update(), *res[1:])


def create_ui():
    # a hidden tab is not built, so none of its components, events or scripts reach the UI
    tabs.clear()
    return [None if LABELS[tabname] in shared.opts.hidden_tabs else create_tab(tabname) for tabname in scripts.MEDIA_TABS]


def create_tab(tabname):
    from modules import ui

    runner = getattr(scripts, f"scripts_{tabname}")
    tab = types.SimpleNamespace(tabname=tabname, runner=runner)
    scripts.scripts_current = runner
    runner.initialize_scripts(is_img2img=False, tabname=tabname)
    width = height = batch_size = None

    with gr.Blocks(analytics_enabled=False) as interface:
        toprow = ui_toprow.Toprow(is_img2img=False, is_compact=shared.opts.compact_prompt_box, id_part=tabname)

        # takes what js functions put in place of an input (task id) and passes it on as text
        dummy_component = gr.Textbox(visible=False)

        extra_tabs = gr.Tabs(elem_id=f"{tabname}_extra_tabs", elem_classes=["extra-networks"])
        extra_tabs.__enter__()

        with gr.Tab("Generation", id=f"{tabname}_generation") as generation_tab, ResizeHandleRow(equal_height=False):
            with gr.Column(variant='compact', elem_id=f"{tabname}_settings"):
                runner.prepare_ui()

                for category in ui.ordered_ui_categories():
                    if category == "prompt":
                        toprow.create_inline_toprow_prompts()

                    elif category == "dimensions" and (tabname == 'video' or opts.dimensions_and_batch_together):
                        with FormRow():
                            if tabname == 'video':
                                with gr.Column(elem_id=f"{tabname}_column_size", scale=4):
                                    width = gr.Slider(minimum=64, maximum=2048, step=8, label="Width", value=512, elem_id=f"{tabname}_width")
                                    height = gr.Slider(minimum=64, maximum=2048, step=8, label="Height", value=512, elem_id=f"{tabname}_height")

                                with gr.Column(elem_id=f"{tabname}_dimensions_row", scale=1, elem_classes="dimensions-tools"):
                                    res_switch_btn = ToolButton(value=ui.switch_values_symbol, elem_id=f"{tabname}_res_switch_btn", tooltip="Switch width/height")
                                    res_switch_btn.click(fn=None, _js=f"function(){{switchWidthHeight('{tabname}')}}", inputs=None, outputs=None, show_progress=False)

                            if opts.dimensions_and_batch_together:
                                with gr.Column(elem_id=f"{tabname}_column_batch"):
                                    batch_count, batch_size = batch_sliders(tabname)

                    elif category == "cfg":
                        with gr.Row():
                            cfg_scale = gr.Slider(minimum=0.0, maximum=30.0, step=0.1, label='CFG Scale', value=7.0, elem_id=f"{tabname}_cfg_scale")

                    elif category == "accordions":
                        with gr.Row(elem_id=f"{tabname}_accordions", elem_classes="accordions"):
                            runner.setup_ui_for_section(category)

                    elif category == "batch":
                        if not opts.dimensions_and_batch_together:
                            with FormRow(elem_id=f"{tabname}_column_batch"):
                                batch_count, batch_size = batch_sliders(tabname)

                    elif category == "override_settings":
                        with FormRow(elem_id=f"{tabname}_override_settings_row") as row:
                            override_settings = ui.create_override_settings_dropdown(tabname, row)

                    elif category == "scripts":
                        with FormGroup(elem_id=f"{tabname}_script_container"):
                            custom_inputs = runner.setup_ui()
                            # the Script list, which has only None when no selectable script shows in the tab
                            custom_inputs[0].visible = bool(runner.selectable_scripts)

                    if category not in {"accordions"}:
                        runner.setup_ui_for_section(category)

            output_panel = ui_common.create_output_panel(tabname, opts.outdir_txt2img_samples, toprow, send_to=False)

            named = [
                ('prompt', toprow.prompt),
                ('negative_prompt', toprow.negative_prompt),
                ('styles', toprow.ui_styles.dropdown),
                ('n_iter', batch_count),
                ('batch_size', batch_size),
                ('cfg_scale', cfg_scale),
                ('height', height),
                ('width', width),
                ('override_settings', override_settings),
            ]
            tab.names = [name for name, x in named if x is not None]
            tab.inputs = [dummy_component, *(x for name, x in named if x is not None), *custom_inputs]
            tab.outputs = [output_panel.gallery, output_panel.video, output_panel.audio, output_panel.generation_info, output_panel.infotext, output_panel.html_log]

            generate_args = dict(
                fn=wrap_gradio_gpu_call(GENERATE[tabname], extra_outputs=[None, hidden(), hidden(), '', '']),
                _js=f"submit_{tabname}",
                inputs=tab.inputs,
                outputs=tab.outputs,
                show_progress=False,
            )

            toprow.prompt.submit(**generate_args)
            toprow.submit.click(**generate_args)

            toprow.restore_progress_button.click(
                fn=restore_progress,
                _js=f"restoreProgress{tabname.capitalize()}",
                inputs=[dummy_component],
                outputs=tab.outputs,
                show_progress=False,
            )

            paste_fields = [
                PasteField(toprow.prompt, "Prompt", api="prompt"),
                PasteField(toprow.negative_prompt, "Negative prompt", api="negative_prompt"),
                PasteField(cfg_scale, "CFG scale", api="cfg_scale"),
                *([PasteField(width, "Size-1", api="width"), PasteField(height, "Size-2", api="height")] if width is not None else []),
                *([PasteField(batch_size, "Batch size", api="batch_size")] if batch_size is not None else []),
                PasteField(toprow.ui_styles.dropdown, lambda d: d["Styles array"] if isinstance(d.get("Styles array"), list) else gr.update(), api="styles"),
                *runner.infotext_fields,
            ]
            parameters_copypaste.add_paste_fields(tabname, None, paste_fields, override_settings)
            parameters_copypaste.register_paste_params_button(parameters_copypaste.ParamBinding(
                paste_button=toprow.paste, tabname=tabname, source_text_component=toprow.prompt, source_image_component=None,
            ))

            family_controls.bind(tabname, runner, width, height, cfg_scale, toprow.negative_prompt, prompt=toprow.prompt, kinds=family_controls.TAB_KINDS[tabname])

            steps = runner.script('Sampler').steps
            toprow.ui_styles.dropdown.change(fn=wrap_queued_call(ui.update_token_counter), inputs=[toprow.prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.token_counter])
            toprow.ui_styles.dropdown.change(fn=wrap_queued_call(ui.update_negative_prompt_token_counter), inputs=[toprow.negative_prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.negative_token_counter])
            toprow.token_button.click(fn=wrap_queued_call(ui.update_token_counter), inputs=[toprow.prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.token_counter])
            toprow.negative_token_button.click(fn=wrap_queued_call(ui.update_negative_prompt_token_counter), inputs=[toprow.negative_prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.negative_token_counter])

        extra_networks_ui = ui_extra_networks.create_ui(interface, [generation_tab], tabname, lazy=True)
        ui_extra_networks.setup_ui(extra_networks_ui, output_panel.gallery)

        extra_tabs.__exit__()

    scripts.scripts_current = None
    tab.toprow, tab.output_panel, tab.interface = toprow, output_panel, interface
    tabs[tabname] = tab
    return interface


def checkpoint_kind(info):
    from modules_forge import model_index

    family = getattr(info, 'family', None)
    if family is None:
        entry = model_index.index().get(os.path.realpath(info.filename)) or {}
        family = model_index.family(entry) if entry.get('cls') else None
    return family.kind if family is not None and family.sampling_mode == 'native' else 'image'


def refusal(tabname, p):
    """Why the tab does not run p, before it loads or samples anything: a model of another kind, or what the API refuses."""

    info = sd_models.checkpoint_aliases.get(p.override_settings.get('sd_model_checkpoint'))
    if info is None:
        info = getattr(shared.sd_model, 'sd_checkpoint_info', None)
        family = family_controls.loaded()[1]
        kind = family.kind if family is not None else 'image'
    else:
        kind = checkpoint_kind(info)
    if kind not in family_controls.TAB_KINDS[tabname]:
        name = getattr(info, 'name_for_extra', None) or getattr(info, 'title', 'the checkpoint')
        elsewhere = 'the Video tab' if kind in family_controls.VIDEO_KINDS else 'the Audio tab' if kind == 'audio' else parameters_copypaste.tab_labels.get('txt2img', 'txt2img')
        return (f"The {LABELS[tabname]} tab makes {'video' if tabname == 'video' else 'audio'}, and {name} makes {MAKES.get(kind, kind)}: "
                f"load {'a video' if tabname == 'video' else 'an audio'} model in the checkpoint list, or generate with this one in {elsewhere}")
    # as the API checks a request, but the Variant list only has the variants of the loaded family and setup keeps them
    return family_controls.request_error(types.SimpleNamespace(override_settings=p.override_settings, batch_size=p.batch_size, n_iter=p.n_iter, prompt=p.prompt, variant=None,
                                                               video_upscaler=p.video_upscaler))


def create_processing(tabname, request, *args):
    tab = tabs[tabname]
    base = dict(zip(tab.names, args))
    base['override_settings'] = create_override_settings_dict(base.get('override_settings'))

    p = processing.StableDiffusionProcessingTxt2Img(
        sd_model=shared.sd_model,
        outpath_samples=opts.outdir_samples or opts.outdir_txt2img_samples,
        outpath_grids=opts.outdir_grids or opts.outdir_txt2img_grids,
        **base,
    )
    p.scripts = tab.runner
    p.script_args = args[len(tab.names):]

    p.user = request.username

    if shared.opts.enable_console_prompts:
        print(f"\n{tabname}: {p.prompt}", file=shared.progress_print_out)

    return p


def generate_function(tabname, id_task: str, request: gr.Request, *args):
    p = create_processing(tabname, request, *args)

    with closing(p):
        message = refusal(tabname, p)
        if message is not None:
            return None, hidden(), hidden(), '', '', f"<div class='error'>{html.escape(message)}</div>"

        processed = tabs[tabname].runner.run(p, *p.script_args)

        if processed is None:
            processed = processing.process_images(p)

    shared.total_tqdm.clear()

    generation_info_js = processed.js()
    if opts.samples_log_stdout:
        print(generation_info_js)

    if opts.do_not_show_images:
        processed.images = []

    # the files of this generation, not the last one of every tab as media.recall
    found = [(x.kind, x.path) for x in processed.media or [] if x.path is not None]
    video = next((path for kind, path in found if kind != 'audio'), None)
    audio = next((path for kind, path in found if kind == 'audio'), None)

    return (processed.images + processed.extra_images, gr.update(value=video, visible=video is not None), gr.update(value=audio, visible=audio is not None),
            generation_info_js, ui_common.plaintext_to_html(processed.info), ui_common.plaintext_to_html(processed.comments, classname="comments"))


def generate_video(id_task: str, request: gr.Request, *args):
    return main_thread.run_and_wait_result(generate_function, 'video', id_task, request, *args)


def generate_audio(id_task: str, request: gr.Request, *args):
    return main_thread.run_and_wait_result(generate_function, 'audio', id_task, request, *args)


GENERATE = {'video': generate_video, 'audio': generate_audio}
