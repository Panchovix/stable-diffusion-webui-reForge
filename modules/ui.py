import datetime
import html
import mimetypes
import os
import sys
from functools import reduce
from typing import Optional
from urllib.parse import quote
import warnings
from contextlib import ExitStack

import gradio as gr
import gradio.utils
from PIL import Image, PngImagePlugin  # noqa: F401
from modules.call_queue import wrap_gradio_gpu_call, wrap_queued_call, wrap_gradio_call, wrap_gradio_call_no_job # noqa: F401

from modules import gradio_extensions, sd_schedulers  # noqa: F401
from modules import errors, sd_models, script_callbacks, ui_extensions, deepbooru, extra_networks, ui_common, ui_postprocessing, ui_3d, progress, ui_loadsave, shared_items, ui_settings, timer, sysinfo, ui_checkpoint_merger, scripts, sd_samplers, processing, ui_extra_networks, ui_toprow
from modules.ui_components import FormRow, FormGroup, ToolButton, FormHTML, InputAccordion, ResizeHandleRow, scheduler_dropdown
from modules.paths import script_path, data_path
from modules.ui_common import create_refresh_button
from modules import ui_gradio_extensions
from modules.ui_gradio_extensions import reload_javascript

from modules.shared import opts, cmd_opts

import modules.infotext_utils as parameters_copypaste
import modules.shared as shared
from modules import prompt_parser
from modules.sd_hijack import model_hijack
from modules.infotext_utils import image_from_url_text, PasteField
from modules_forge import family_controls, family_ui, forge_version, multigpu, user_presets
from modules_forge.forge_canvas.canvas import ForgeCanvas

create_setting_component = ui_settings.create_setting_component

warnings.filterwarnings("default" if opts.show_warnings else "ignore", category=UserWarning)
warnings.filterwarnings("default" if opts.show_gradio_deprecation_warnings else "ignore", category=gradio_extensions.GradioDeprecationWarning)

# this is a fix for Windows users. Without it, javascript files will be served with text/html content-type and the browser will not show any UI
mimetypes.init()
mimetypes.add_type('application/javascript', '.js')

# Likewise, add explicit content-type header for certain missing image types
mimetypes.add_type('image/webp', '.webp')
mimetypes.add_type('image/avif', '.avif')

# override potentially incorrect mimetypes
mimetypes.add_type('text/css', '.css')

if not cmd_opts.share and not cmd_opts.listen:
    # fix gradio phoning home
    gradio.utils.version_check = lambda: None
    gradio.utils.get_local_ip_address = lambda: '127.0.0.1'

if cmd_opts.ngrok is not None:
    import modules.ngrok as ngrok
    print('ngrok authtoken detected, trying to connect...')
    ngrok.connect(
        cmd_opts.ngrok,
        cmd_opts.port if cmd_opts.port is not None else 7860,
        cmd_opts.ngrok_options
        )


def gr_show(visible=True):
    return {"visible": visible, "__type__": "update"}


sample_img2img = "assets/stable-samples/img2img/sketch-mountains-input.jpg"
sample_img2img = sample_img2img if os.path.exists(sample_img2img) else None

# Using constants for these since the variation selector isn't visible.
# Important that they exactly match script.js for tooltip to work.
random_symbol = '\U0001f3b2\ufe0f'  # 🎲️
reuse_symbol = '\u267b\ufe0f'  # ♻️
paste_symbol = '\u2199\ufe0f'  # ↙
refresh_symbol = '\U0001f504'  # 🔄
save_style_symbol = '\U0001f4be'  # 💾
apply_style_symbol = '\U0001f4cb'  # 📋
clear_prompt_symbol = '\U0001f5d1\ufe0f'  # 🗑️
extra_networks_symbol = '\U0001F3B4'  # 🎴
switch_values_symbol = '\U000021C5' # ⇅
restore_progress_symbol = '\U0001F300' # 🌀
detect_image_size_symbol = '\U0001F4D0'  # 📐


plaintext_to_html = ui_common.plaintext_to_html


def send_gradio_gallery_to_image(x):
    if len(x) == 0:
        return None
    return image_from_url_text(x[0])


def calc_resolution_hires(enable, width, height, hr_scale, hr_resize_x, hr_resize_y):
    if not enable:
        return ""

    p = processing.StableDiffusionProcessingTxt2Img(width=width, height=height, enable_hr=True, hr_scale=hr_scale, hr_resize_x=hr_resize_x, hr_resize_y=hr_resize_y)
    p.calculate_target_resolution()

    return f"from <span class='resolution'>{p.width}x{p.height}</span> to <span class='resolution'>{p.hr_resize_x or p.hr_upscale_to_x}x{p.hr_resize_y or p.hr_upscale_to_y}</span>"


def img2img_upload_size(w, h, width, height):
    if not w or not h:
        return gr.skip(), gr.skip()

    # The selected checkpoint may not be loaded yet. Use its declared size multiple.
    info = sd_models.checkpoint_aliases.get(opts.sd_model_checkpoint)
    family = getattr(info, "family", None)
    step = family_controls.resolution_step(family)

    def dimension(value, component):
        rounded = max(64, (int(value) + step // 2) // step * step)
        return parameters_copypaste._dimension_output(rounded, component)

    return dimension(w, width), dimension(h, height)


def resize_from_to_html(width, height, scale_by):
    if scale_by is None:
        scale_by = 1.0

    from modules.img2img import scale_dimension
    round_16 = getattr(shared.opts, "img2img_scale_round_to_16", False)
    target_width = scale_dimension(width, scale_by, round_16)
    target_height = scale_dimension(height, scale_by, round_16)

    if not target_width or not target_height:
        return "no image selected"

    return f"resize: from <span class='resolution'>{width}x{height}</span> to <span class='resolution'>{target_width}x{target_height}</span>"


def process_interrogate(interrogation_function, mode, ii_input_dir, ii_output_dir, *ii_singles):
    mode = int(mode)
    if mode in {0, 1, 2, 3, 4}:
        return [interrogation_function(ii_singles[mode]), None]
    elif mode == 5:
        assert not shared.cmd_opts.hide_ui_dir_config, "Launched with --hide-ui-dir-config, batch img2img disabled"
        images = shared.listfiles(ii_input_dir)
        print(f"Will process {len(images)} images.")
        if ii_output_dir != "":
            os.makedirs(ii_output_dir, exist_ok=True)
        else:
            ii_output_dir = ii_input_dir

        for image in images:
            img = Image.open(image)
            filename = os.path.basename(image)
            left, _ = os.path.splitext(filename)
            print(interrogation_function(img), file=open(os.path.join(ii_output_dir, f"{left}.txt"), 'a', encoding='utf-8'))

        return [gr.update(), None]


def interrogate(image):
    prompt = shared.interrogator.interrogate(image.convert("RGB"))
    return gr.update() if prompt is None else prompt


def interrogate_deepbooru(image):
    prompt = deepbooru.model.tag(image)
    return gr.update() if prompt is None else prompt


def connect_clear_prompt(button):
    """Given clear button, prompt, and token_counter objects, setup clear prompt button click event"""
    button.click(
        _js="clear_prompt",
        fn=None,
        inputs=[],
        outputs=[],
    )


def update_token_counter(text, steps, styles, *, is_positive=True):
    params = script_callbacks.BeforeTokenCounterParams(text, steps, styles, is_positive=is_positive)
    script_callbacks.before_token_counter_callback(params)
    text = params.prompt
    steps = params.steps
    styles = params.styles
    is_positive = params.is_positive

    if shared.opts.include_styles_into_token_counters:
        apply_styles = shared.prompt_styles.apply_styles_to_prompt if is_positive else shared.prompt_styles.apply_negative_styles_to_prompt
        text = apply_styles(text, styles)

    try:
        text, _ = extra_networks.parse_prompt(text)

        if is_positive:
            _, prompt_flat_list, _ = prompt_parser.get_multicond_prompt_list([text])
        else:
            prompt_flat_list = [text]

        prompt_schedules = prompt_parser.get_learned_conditioning_prompt_schedules(prompt_flat_list, steps)

    except Exception:
        # a parsing error can happen here during typing, and we don't want to bother the user with
        # messages related to it in console
        prompt_schedules = [[[steps, text]]]

    try:
        model = sd_models.model_data.sd_model
        if model is None or (sd_models.is_deferred_load_mode() and not sd_models.selected_checkpoint_is_loaded()):
            cond_stage_model = None
        else:
            cond_stage_model = model.cond_stage_model
        assert cond_stage_model is not None
    except Exception:
        return "<span class='gr-box gr-text-input' title='No model loaded yet. Token count updates once a checkpoint is loaded.'>?/?</span>"

    try:
        flat_prompts = reduce(lambda list1, list2: list1+list2, prompt_schedules)
        prompts = [prompt_text for step, prompt_text in flat_prompts]
        token_count, max_length = max([model_hijack.get_prompt_lengths(prompt, cond_stage_model) for prompt in prompts], key=lambda args: args[0])
    except Exception:
        return "<span class='gr-box gr-text-input' title='Token count temporarily unavailable while model is reloading.'>?/?</span>"
    return f"<span class='gr-box gr-text-input'>{token_count}{'' if max_length is None else f'/{max_length}'}</span>"


def update_negative_prompt_token_counter(*args):
    return update_token_counter(*args, is_positive=False)


def setup_progressbar(*args, **kwargs):
    pass


def apply_setting(key, value):
    from modules.call_queue import manual_model_selection
    with manual_model_selection((key,)):
        return _apply_setting(key, value)


def _apply_setting(key, value):
    if value is None:
        return gr.update()

    if shared.cmd_opts.freeze_settings:
        return gr.update()

    # dont allow model to be swapped when model hash exists in prompt
    if key == "sd_model_checkpoint" and opts.disable_weights_auto_swap:
        return gr.update()

    if key == "sd_model_checkpoint":
        ckpt_info = sd_models.get_closet_checkpoint_match(value)

        if ckpt_info is not None:
            value = ckpt_info.title
        else:
            return gr.update()

    comp_args = opts.data_labels[key].component_args
    if comp_args and isinstance(comp_args, dict) and comp_args.get('visible') is False:
        return

    valtype = type(opts.data_labels[key].default)
    oldval = opts.data.get(key, opts.get_default(key))
    opts.data[key] = valtype(value) if valtype != type(None) else value
    if oldval != value and opts.data_labels[key].onchange is not None:
        opts.data_labels[key].onchange()

    opts.save(shared.config_filename)
    return getattr(opts, key)


def create_output_panel(tabname, outdir, toprow=None, send_to=True):
    return ui_common.create_output_panel(tabname, outdir, toprow, send_to)



def ordered_ui_categories():
    user_order = {x.strip(): i * 2 + 1 for i, x in enumerate(shared.opts.ui_reorder_list)}

    for _, category in sorted(enumerate(shared_items.ui_reorder_categories()), key=lambda x: user_order.get(x[1], x[0] * 2 + 0)):
        yield category


def create_override_settings_dropdown(tabname, row):
    dropdown = gr.Dropdown([], label="Override settings", visible=False, elem_id=f"{tabname}_override_settings", multiselect=True)

    dropdown.change(
        fn=lambda x: gr.update(visible=bool(x)),
        inputs=[dropdown],
        outputs=[dropdown],
    )

    return dropdown


def sampling_info_html():
    model, selected, family, _ = family_controls._resolve_active_checkpoint()
    info = getattr(model, "sampling_info", None)
    if model is None and family is None and selected is not None:
        info = family_controls.classic_header_sampling_info(getattr(selected, "filename", None))
    if not isinstance(info, dict) or not info.get("advanced_needed"):
        return gr.update(value="", visible=False)
    pred = info.get("prediction", "eps")
    parts = []
    if pred == "v":
        parts.append("v-prediction")
    elif pred == "flow":
        parts.append("Flow")
    if info.get("ztsnr"):
        parts.append("Zero Terminal SNR")
    if info.get("shift") is not None:
        parts.append(f"shift {info['shift']:g}")
    if not parts:
        return gr.update(value="", visible=False)
    source = html.escape(str(info.get("source") or "detected"))
    summary = html.escape(", ".join(parts))
    markup = (
        f"<div class='sd-sampling-info' style='padding:4px 8px;margin:4px 0;'>"
        f"<strong>Detected sampling ({source}):</strong> {summary} "
        f"&middot; Adjust next to CFG Scale or override in <em>CFG &amp; Guidance &rarr; Advanced Model Sampling</em>."
        f"</div>"
    )
    return gr.update(value=markup, visible=True)


def find_notification_audio(filename: str = "notification.mp3") -> Optional[str]:
    seen = set()
    for base_dir in (data_path, script_path):
        if not base_dir:
            continue
        candidate = os.path.abspath(os.path.join(base_dir, filename))
        if candidate in seen:
            continue
        seen.add(candidate)
        if os.path.isfile(candidate):
            return candidate
    return None


def notification_audio_html(audio_path: str) -> str:
    raw_url = ui_gradio_extensions.webpath(audio_path)
    if "?" in raw_url:
        path_part, query = raw_url.rsplit("?", 1)
    else:
        path_part, query = raw_url, ""
    prefix, sep, file_part = path_part.partition("file=")
    if sep:
        normalized = file_part.replace("\\", "/")
        quoted_path = f"{prefix}{sep}{quote(normalized, safe='/:')}"
    else:
        normalized = path_part.replace("\\", "/")
        quoted_path = quote(normalized, safe="/:")
    url = f"{quoted_path}?{query}" if query else quoted_path
    return f'<audio preload="auto" src="{html.escape(url, quote=True)}"></audio>'


def _is_skip_update(val):
    return isinstance(val, dict) and len(val) == 1 and val.get("__type__") == "update"


def _merge_boot_update(prev, cur):
    if _is_skip_update(cur):
        return prev
    if _is_skip_update(prev):
        return cur
    if (
        isinstance(prev, dict) and prev.get("__type__") == "update"
        and isinstance(cur, dict) and cur.get("__type__") == "update"
    ):
        return {**prev, **cur}
    return cur


def _register_consolidated_boot_load(demo, load_hooks, show_progress_on=None):
    """Register a single consolidated demo.load RPC from collected hook specs."""
    active_hooks = [h for h in (load_hooks or ()) if h and h.get("outputs")]
    if not active_hooks:
        return None

    boot_inputs = []
    input_idx_by_id = {}
    hook_input_indices = []
    boot_outputs = []
    output_idx_by_id = {}

    for hook in active_hooks:
        idxs = []
        for comp in hook.get("inputs") or ():
            cid = comp._id
            if cid not in input_idx_by_id:
                input_idx_by_id[cid] = len(boot_inputs)
                boot_inputs.append(comp)
            idxs.append(input_idx_by_id[cid])
        hook_input_indices.append(idxs)

        for comp in hook.get("outputs") or ():
            cid = comp._id
            if cid not in output_idx_by_id:
                output_idx_by_id[cid] = len(boot_outputs)
                boot_outputs.append(comp)

    if not boot_outputs:
        return None

    def _consolidated_boot_load(request: Optional[gr.Request] = None, *args):
        if len(args) < len(boot_inputs):
            padded = list(args) + [getattr(comp, "value", None) for comp in boot_inputs[len(args):]]
        else:
            padded = args

        merged = [gr.skip() for _ in boot_outputs]
        for hook, idxs in zip(active_hooks, hook_input_indices):
            try:
                hook_args = [padded[i] for i in idxs]
                res = hook["fn"](request, *hook_args) if hook.get("takes_request") else hook["fn"](*hook_args)
                if _is_skip_update(res):
                    continue
                hook_outputs = hook["outputs"]
                staged = []
                if isinstance(res, dict) and res and all(isinstance(k, gr.blocks.Block) for k in res):
                    for comp, val in res.items():
                        out_idx = output_idx_by_id.get(comp._id)
                        if out_idx is not None:
                            staged.append((out_idx, val))
                elif isinstance(res, dict) and not res and len(hook_outputs) > 1:
                    continue
                elif len(hook_outputs) == 1:
                    out_idx = output_idx_by_id[hook_outputs[0]._id]
                    staged.append((out_idx, res))
                else:
                    for comp, val in zip(hook_outputs, res):
                        out_idx = output_idx_by_id[comp._id]
                        staged.append((out_idx, val))
                for out_idx, val in staged:
                    merged[out_idx] = _merge_boot_update(merged[out_idx], val)
            except Exception as e:
                hook_name = getattr(hook.get("fn"), "__name__", None) or repr(hook.get("fn"))
                errors.display(e, f"boot load hook {hook_name}")

        return merged[0] if len(merged) == 1 else merged

    progress_target = (
        show_progress_on
        if (show_progress_on is not None and getattr(show_progress_on, "_id", None) in demo.blocks)
        else None
    )
    return demo.load(
        fn=_consolidated_boot_load,
        inputs=boot_inputs,
        outputs=boot_outputs,
        queue=False,
        show_progress="hidden",
        show_progress_on=progress_target,
    )


def create_ui():
    import modules.img2img
    import modules.txt2img
    import modules.ui_media_tabs

    reload_javascript()

    parameters_copypaste.reset()
    family_controls.reset()
    user_presets.reset()

    settings = ui_settings.UiSettings()
    settings.register_settings()

    scripts.scripts_current = scripts.scripts_txt2img
    scripts.scripts_txt2img.initialize_scripts(is_img2img=False)

    with gr.Blocks(analytics_enabled=False) as txt2img_interface:
        toprow = ui_toprow.Toprow(is_img2img=False, is_compact=shared.opts.compact_prompt_box)

        # takes what js functions put in place of an input (task id, tab or gallery index) and passes it on as text
        dummy_component = gr.Textbox(visible=False)

        extra_tabs = gr.Tabs(elem_id="txt2img_extra_tabs", elem_classes=["extra-networks"])
        extra_tabs.__enter__()

        with gr.Tab("Generation", id="txt2img_generation") as txt2img_generation_tab, ResizeHandleRow(equal_height=False):
            with ExitStack() as stack:
                if shared.opts.txt2img_settings_accordion:
                    stack.enter_context(gr.Accordion("Open for Settings", open=False))
                stack.enter_context(gr.Column(variant='compact', elem_id="txt2img_settings"))

                scripts.scripts_txt2img.prepare_ui()

                for category in ordered_ui_categories():
                    if category == "prompt":
                        toprow.create_inline_toprow_prompts()

                    elif category == "dimensions":
                        with FormRow():
                            with gr.Column(elem_id="txt2img_column_size", scale=4):
                                width = gr.Slider(minimum=64, maximum=2048, step=family_controls.resolution_step(), label="Width", value=512, elem_id="txt2img_width")
                                height = gr.Slider(minimum=64, maximum=2048, step=family_controls.resolution_step(), label="Height", value=512, elem_id="txt2img_height")

                            with gr.Column(elem_id="txt2img_dimensions_row", scale=1, elem_classes="dimensions-tools"):
                                res_switch_btn = ToolButton(value=switch_values_symbol, elem_id="txt2img_res_switch_btn", tooltip="Switch width/height")

                            if opts.dimensions_and_batch_together:
                                with gr.Column(elem_id="txt2img_column_batch"):
                                    batch_count = gr.Slider(minimum=1, step=1, label='Batch count', value=1, elem_id="txt2img_batch_count")
                                    batch_size = gr.Slider(minimum=1, maximum=50, step=1, label='Batch size', value=1, elem_id="txt2img_batch_size")

                    elif category == "cfg":
                        cfg_row = gr.Row(elem_id="txt2img_cfg_row", equal_height=False)

                    elif category == "checkboxes":
                        with FormRow(elem_classes="checkboxes-row", variant="compact"):
                            pass

                    elif category == "accordions":
                        with gr.Row(elem_id="txt2img_accordions", elem_classes="accordions", equal_height=False):
                            with InputAccordion(False, label="Hires. fix", elem_id="txt2img_hr") as enable_hr:
                                with enable_hr.extra():
                                    hr_final_resolution = FormHTML(value="", elem_id="txtimg_hr_finalres", label="Upscaled resolution")

                                with FormRow(elem_id="txt2img_hires_fix_row1", variant="compact"):
                                    hr_upscaler = gr.Dropdown(label="Upscaler", elem_id="txt2img_hr_upscaler", choices=[*shared.latent_upscale_modes, *[x.name for x in shared.sd_upscalers]], value=shared.latent_upscale_default_mode)
                                    hr_second_pass_steps = gr.Slider(minimum=0, maximum=150, step=1, label='Hires steps', value=0, elem_id="txt2img_hires_steps")
                                    denoising_strength = gr.Slider(minimum=0.0, maximum=1.0, step=0.01, label='Denoising strength', value=0.7, elem_id="txt2img_denoising_strength")

                                with FormRow(elem_id="txt2img_hires_fix_row2", variant="compact"):
                                    hr_scale = gr.Slider(minimum=1.0, maximum=4.0, step=0.05, label="Upscale by", value=2.0, elem_id="txt2img_hr_scale")
                                    hr_resize_x = gr.Slider(minimum=0, maximum=2048, step=8, label="Resize width to", value=0, elem_id="txt2img_hr_resize_x")
                                    hr_resize_y = gr.Slider(minimum=0, maximum=2048, step=8, label="Resize height to", value=0, elem_id="txt2img_hr_resize_y")

                                with FormRow(elem_id="txt2img_hires_fix_row_cfg", variant="compact"):
                                    hr_cfg = gr.Slider(minimum=0.0, maximum=30.0, step=0.1, label="Hires CFG Scale", min_width=200, value=0.0, elem_id="txt2img_hr_cfg")
                                    with FormRow(elem_id="txt2img_hires_fix_row_family", variant="compact", visible=False) as hr_family_row:
                                        hr_shift = gr.Slider(minimum=0.0, maximum=100.0, step=0.01, label="Hires Shift (0 = same)", value=0.0, visible=False, min_width=224, scale=3, elem_id="txt2img_hr_shift")
                                        hr_mu_by_resolution = gr.Dropdown(label="Hires Mu by resolution", choices=["Use same", "Enabled", "Disabled"], value="Use same", visible=False, min_width=170, scale=2, elem_id="txt2img_hr_mu_by_resolution")
                                        hr_ztsnr = gr.Dropdown(label="Hires Zero Terminal SNR", choices=["Use same", "Enabled", "Disabled"], value="Use same", visible=False, min_width=175, elem_id="txt2img_hr_ztsnr")
                                for _hr_fam_comp in (hr_shift, hr_mu_by_resolution, hr_ztsnr):
                                    _hr_fam_comp.do_not_save_to_config = True

                                with FormRow(elem_id="txt2img_hires_fix_row3", variant="compact", visible=opts.hires_fix_show_sampler) as hr_sampler_container:

                                    hr_checkpoint_name = gr.Dropdown(label='Checkpoint', elem_id="hr_checkpoint", choices=["Use same checkpoint"] + modules.sd_models.checkpoint_tiles(use_short=True), value="Use same checkpoint", allow_custom_value=True)
                                    create_refresh_button(hr_checkpoint_name, modules.shared_items.refresh_checkpoints, lambda: {"choices": ["Use same checkpoint"] + modules.sd_models.checkpoint_tiles(use_short=True)}, "hr_checkpoint_refresh")

                                    hr_sampler_name = gr.Dropdown(label='Hires sampling method', elem_id="hr_sampler", choices=["Use same sampler"] + sd_samplers.visible_sampler_names(), value="Use same sampler", allow_custom_value=False)
                                    hr_scheduler = scheduler_dropdown("hr_scheduler", use_same=True, label="Hires schedule type")

                                with FormRow(elem_id="txt2img_hires_fix_row4", variant="compact", visible=opts.hires_fix_show_prompts) as hr_prompts_container:
                                    with gr.Column(scale=80):
                                        with gr.Row():
                                            hr_prompt = gr.Textbox(label="Hires prompt", elem_id="hires_prompt", show_label=False, lines=3, placeholder="Prompt for hires fix pass.\nLeave empty to use the same prompt as in first pass.", elem_classes=["prompt"])
                                    with gr.Column(scale=80):
                                        with gr.Row():
                                            hr_negative_prompt = gr.Textbox(label="Hires negative prompt", elem_id="hires_neg_prompt", show_label=False, lines=3, placeholder="Negative prompt for hires fix pass.\nLeave empty to use the same negative prompt as in first pass.", elem_classes=["prompt"])

                                hr_cfg.change(lambda x: gr.update(interactive=True), inputs=[hr_cfg], outputs=[hr_negative_prompt], queue=False, show_progress=False)

                            scripts.scripts_txt2img.setup_ui_for_section(category)

                    elif category == "batch":
                        if not opts.dimensions_and_batch_together:
                            with FormRow(elem_id="txt2img_column_batch"):
                                batch_count = gr.Slider(minimum=1, step=1, label='Batch count', value=1, elem_id="txt2img_batch_count")
                                batch_size = gr.Slider(minimum=1, maximum=50, step=1, label='Batch size', value=1, elem_id="txt2img_batch_size")

                    elif category == "override_settings":
                        with FormRow(elem_id="txt2img_override_settings_row") as row:
                            override_settings = create_override_settings_dropdown('txt2img', row)

                    elif category == "scripts":
                        with FormGroup(elem_id="txt2img_script_container"):
                            custom_inputs = scripts.scripts_txt2img.setup_ui()

                    if category not in {"accordions"}:
                        scripts.scripts_txt2img.setup_ui_for_section(category)

                with cfg_row:
                    cfg_scale = gr.Slider(minimum=0.0, maximum=30.0, step=0.1, label='CFG Scale', min_width=210, value=7.0, elem_id="txt2img_cfg_scale")
                    family_controls.render_guidance(scripts.scripts_txt2img)

            hr_resolution_preview_inputs = [enable_hr, width, height, hr_scale, hr_resize_x, hr_resize_y]

            for component in hr_resolution_preview_inputs:
                event = component.release if isinstance(component, gr.Slider) else component.change

                event(
                    fn=calc_resolution_hires,
                    inputs=hr_resolution_preview_inputs,
                    outputs=[hr_final_resolution],
                    show_progress=False,
                )
                event(
                    None,
                    _js="onCalcResolutionHires",
                    inputs=hr_resolution_preview_inputs,
                    outputs=[],
                    show_progress=False,
                )

            output_panel = create_output_panel("txt2img", opts.outdir_txt2img_samples, toprow)

            txt2img_inputs = [
                dummy_component,
                toprow.prompt,
                toprow.negative_prompt,
                toprow.ui_styles.dropdown,
                batch_count,
                batch_size,
                cfg_scale,
                height,
                width,
                enable_hr,
                denoising_strength,
                hr_scale,
                hr_upscaler,
                hr_second_pass_steps,
                hr_resize_x,
                hr_resize_y,
                hr_checkpoint_name,
                hr_sampler_name,
                hr_scheduler,
                hr_prompt,
                hr_negative_prompt,
                hr_cfg,
                hr_shift,
                hr_mu_by_resolution,
                hr_ztsnr,
                override_settings,
            ] + custom_inputs

            txt2img_outputs = [
                output_panel.gallery,
                output_panel.generation_info,
                output_panel.infotext,
                output_panel.html_log,
            ]

            txt2img_args = dict(
                fn=wrap_gradio_gpu_call(modules.txt2img.txt2img, extra_outputs=[None, '', '']),
                _js="submit",
                inputs=txt2img_inputs,
                outputs=txt2img_outputs,
                show_progress=False,
                trigger_mode="multiple",
            )

            toprow.prompt.submit(**txt2img_args).then(**output_panel.media_args)
            toprow.submit.click(**txt2img_args).then(**output_panel.media_args)

            output_panel.button_upscale.click(
                fn=wrap_gradio_gpu_call(modules.txt2img.txt2img_upscale, extra_outputs=[None, '', '']),
                _js="submit_txt2img_upscale",
                inputs=txt2img_inputs[0:1] + [output_panel.gallery, dummy_component, output_panel.generation_info] + txt2img_inputs[1:],
                outputs=txt2img_outputs,
                show_progress=False,
            )

            res_switch_btn.click(fn=None, _js="function(){switchWidthHeight('txt2img')}", inputs=None, outputs=None, show_progress=False)

            toprow.restore_progress_button.click(
                fn=progress.restore_progress,
                _js="restoreProgressTxt2img",
                inputs=[dummy_component],
                outputs=[
                    output_panel.gallery,
                    output_panel.generation_info,
                    output_panel.infotext,
                    output_panel.html_log,
                ],
                show_progress=False,
            )

            def _pasted_tristate(key):
                def _read(d):
                    val = d.get(key)
                    if val is None:
                        return None
                    norm = str(val).strip().lower()
                    if norm in ("true", "1", "yes", "on", "enabled"):
                        return "Enabled"
                    if norm in ("false", "0", "no", "off", "disabled"):
                        return "Disabled"
                    return None
                return _read

            txt2img_paste_fields = [
                PasteField(toprow.prompt, "Prompt", api="prompt"),
                PasteField(toprow.negative_prompt, "Negative prompt", api="negative_prompt"),
                PasteField(cfg_scale, "CFG scale", api="cfg_scale"),
                PasteField(width, "Size-1", api="width"),
                PasteField(height, "Size-2", api="height"),
                PasteField(batch_size, "Batch size", api="batch_size"),
                PasteField(toprow.ui_styles.dropdown, lambda d: d["Styles array"] if isinstance(d.get("Styles array"), list) else gr.update(), api="styles"),
                PasteField(denoising_strength, "Denoising strength", api="denoising_strength"),
                PasteField(enable_hr, lambda d: "Denoising strength" in d and ("Hires upscale" in d or "Hires upscaler" in d or "Hires resize-1" in d), api="enable_hr"),
                PasteField(hr_scale, "Hires upscale", api="hr_scale"),
                PasteField(hr_upscaler, "Hires upscaler", api="hr_upscaler"),
                PasteField(hr_second_pass_steps, "Hires steps", api="hr_second_pass_steps"),
                PasteField(hr_resize_x, "Hires resize-1", api="hr_resize_x"),
                PasteField(hr_resize_y, "Hires resize-2", api="hr_resize_y"),
                PasteField(hr_checkpoint_name, "Hires checkpoint", api="hr_checkpoint_name"),
                PasteField(hr_sampler_name, sd_samplers.get_hr_sampler_from_infotext, api="hr_sampler_name"),
                PasteField(hr_scheduler, sd_samplers.get_hr_scheduler_from_infotext, api="hr_scheduler"),
                PasteField(hr_sampler_container, lambda d: gr.update(visible=True) if d.get("Hires sampler", "Use same sampler") != "Use same sampler" or d.get("Hires checkpoint", "Use same checkpoint") != "Use same checkpoint" or d.get("Hires schedule type", "Use same scheduler") != "Use same scheduler" else gr.update()),
                PasteField(hr_prompt, "Hires prompt", api="hr_prompt"),
                PasteField(hr_negative_prompt, "Hires negative prompt", api="hr_negative_prompt"),
                PasteField(hr_cfg, "Hires CFG Scale", api="hr_cfg"),
                PasteField(hr_shift, "Hires Shift", api="hr_shift"),
                PasteField(hr_mu_by_resolution, _pasted_tristate("Hires Mu by resolution"), api=None),
                PasteField(hr_ztsnr, _pasted_tristate("Hires Zero Terminal SNR"), api=None),
                PasteField(hr_prompts_container, lambda d: gr.update(visible=True) if d.get("Hires prompt", "") != "" or d.get("Hires negative prompt", "") != "" else gr.update()),
                *scripts.scripts_txt2img.infotext_fields
            ]
            parameters_copypaste.add_paste_fields("txt2img", None, txt2img_paste_fields, override_settings)
            parameters_copypaste.register_paste_params_button(parameters_copypaste.ParamBinding(
                paste_button=toprow.paste, tabname="txt2img", source_text_component=toprow.prompt, source_image_component=None,
            ))

            steps = scripts.scripts_txt2img.script('Sampler').steps
            family_controls.bind(
                'txt2img', scripts.scripts_txt2img, width, height, cfg_scale, toprow.negative_prompt,
                hr_sampler_name, hr_scheduler, prompt=toprow.prompt,
                hr_family_row=hr_family_row, hr_shift=hr_shift, hr_mu_by_resolution=hr_mu_by_resolution, hr_ztsnr=hr_ztsnr,
            )
            user_presets.bind_script_tab(
                'txt2img', scripts.scripts_txt2img,
                prompt=toprow.prompt, negative_prompt=toprow.negative_prompt,
                width=width, height=height, cfg_scale=cfg_scale, batch_size=batch_size,
                denoising_strength=denoising_strength, enable_hr=enable_hr,
                hr_upscaler=hr_upscaler, hr_second_pass_steps=hr_second_pass_steps,
                hr_scale=hr_scale, hr_resize_x=hr_resize_x, hr_resize_y=hr_resize_y,
                hr_cfg=hr_cfg, hr_sampler_name=hr_sampler_name, hr_scheduler=hr_scheduler,
                hr_checkpoint_name=hr_checkpoint_name, hr_shift=hr_shift,
                hr_mu_by_resolution=hr_mu_by_resolution, hr_ztsnr=hr_ztsnr,
                hr_prompt=hr_prompt, hr_negative_prompt=hr_negative_prompt,
                hr_sampler_container=hr_sampler_container, hr_prompts_container=hr_prompts_container,
            )

            txt2img_preview_params = [
                toprow.prompt,
                toprow.negative_prompt,
                steps,
                scripts.scripts_txt2img.script('Sampler').sampler_name,
                cfg_scale,
                scripts.scripts_txt2img.script('Seed').seed,
                width,
                height,
            ]

            toprow.ui_styles.dropdown.change(fn=update_token_counter, inputs=[toprow.prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.token_counter], queue=False, show_progress="hidden")
            toprow.ui_styles.dropdown.change(fn=update_negative_prompt_token_counter, inputs=[toprow.negative_prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.negative_token_counter], queue=False, show_progress="hidden")
            toprow.token_button.click(fn=update_token_counter, inputs=[toprow.prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.token_counter], queue=False, show_progress="hidden")
            toprow.negative_token_button.click(fn=update_negative_prompt_token_counter, inputs=[toprow.negative_prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.negative_token_counter], queue=False, show_progress="hidden")

        extra_networks_ui = ui_extra_networks.create_ui(txt2img_interface, [txt2img_generation_tab], 'txt2img', lazy=True)
        ui_extra_networks.setup_ui(extra_networks_ui, output_panel.gallery)

        extra_tabs.__exit__()

    scripts.scripts_current = scripts.scripts_img2img
    scripts.scripts_img2img.initialize_scripts(is_img2img=True)

    with gr.Blocks(analytics_enabled=False) as img2img_interface:
        toprow = ui_toprow.Toprow(is_img2img=True, is_compact=shared.opts.compact_prompt_box)

        extra_tabs = gr.Tabs(elem_id="img2img_extra_tabs", elem_classes=["extra-networks"])
        extra_tabs.__enter__()

        with gr.Tab("Generation", id="img2img_generation") as img2img_generation_tab, ResizeHandleRow(equal_height=False):
            with ExitStack() as stack:
                if shared.opts.img2img_settings_accordion:
                    stack.enter_context(gr.Accordion("Open for Settings", open=False))
                stack.enter_context(gr.Column(variant='compact', elem_id="img2img_settings"))

                copy_image_buttons = []
                copy_image_destinations = {}

                def add_copy_image_controls(tab_name, elem):
                    with gr.Row(variant="compact", elem_id=f"img2img_copy_to_{tab_name}"):
                        gr.HTML("Copy image to: ", elem_id=f"img2img_label_copy_to_{tab_name}")

                        for title, name in zip(['img2img', 'sketch', 'inpaint', 'inpaint sketch'], ['img2img', 'sketch', 'inpaint', 'inpaint_sketch']):
                            if name == tab_name:
                                gr.Button(title, interactive=False)
                                copy_image_destinations[name] = elem
                                continue

                            button = gr.Button(title)
                            copy_image_buttons.append((button, name, elem))

                scripts.scripts_img2img.prepare_ui()

                for category in ordered_ui_categories():
                    if category == "prompt":
                        toprow.create_inline_toprow_prompts()

                    if category == "image":
                        # Keep out of gr.Tabs: a non-TabItem direct child mixes up tab buttons on Gradio 6.
                        img2img_selected_tab = gr.Number(value=0, visible=False)
                        with gr.Tabs(elem_id="mode_img2img"):

                            with gr.TabItem('img2img', id='img2img', elem_id="img2img_img2img_tab") as tab_img2img:
                                init_img = gr.Image(label="Image for img2img", elem_id="img2img_image", show_label=False, source="upload", interactive=True, type="pil", image_mode="RGBA", height=opts.img2img_editor_height)
                                add_copy_image_controls('img2img', init_img)

                            with gr.TabItem('Sketch', id='img2img_sketch', elem_id="img2img_img2img_sketch_tab") as tab_sketch:
                                sketch = ForgeCanvas(elem_id="img2img_sketch", height=opts.img2img_editor_height, scribble_color=opts.img2img_sketch_default_brush_color)
                                add_copy_image_controls('sketch', sketch)

                            with gr.TabItem('Inpaint', id='inpaint', elem_id="img2img_inpaint_tab") as tab_inpaint:
                                init_img_with_mask = ForgeCanvas(elem_id="img2maskimg", height=opts.img2img_editor_height, contrast_scribbles=opts.img2img_inpaint_mask_high_contrast, scribble_color=opts.img2img_inpaint_mask_brush_color, scribble_color_fixed=True, scribble_alpha=opts.img2img_inpaint_mask_scribble_alpha, scribble_alpha_fixed=True, scribble_softness_fixed=True)
                                add_copy_image_controls('inpaint', init_img_with_mask)

                            with gr.TabItem('Inpaint sketch', id='inpaint_sketch', elem_id="img2img_inpaint_sketch_tab") as tab_inpaint_color:
                                inpaint_color_sketch = ForgeCanvas(elem_id="inpaint_sketch", height=opts.img2img_editor_height, scribble_color=opts.img2img_inpaint_sketch_default_brush_color)
                                add_copy_image_controls('inpaint_sketch', inpaint_color_sketch)

                            with gr.TabItem('Inpaint upload', id='inpaint_upload', elem_id="img2img_inpaint_upload_tab") as tab_inpaint_upload:
                                init_img_inpaint = gr.Image(label="Image for img2img", show_label=False, source="upload", interactive=True, type="pil", elem_id="img_inpaint_base")
                                init_mask_inpaint = gr.Image(label="Mask", source="upload", interactive=True, type="pil", image_mode="RGBA", elem_id="img_inpaint_mask")

                            with gr.TabItem('Batch', id='batch', elem_id="img2img_batch_tab") as tab_batch:
                                hidden = '<br>Disabled when launched with --hide-ui-dir-config.' if shared.cmd_opts.hide_ui_dir_config else ''
                                gr.HTML(
                                    "<p style='padding-bottom: 1em;' class=\"text-gray-500\">Process images in a directory on the same machine where the server is running." +
                                    "<br>Use an empty output directory to save pictures normally instead of writing to the output directory." +
                                    f"<br>Add inpaint batch mask directory to enable inpaint batch processing."
                                    f"{hidden}</p>"
                                )
                                img2img_batch_input_dir = gr.Textbox(label="Input directory", **shared.hide_dirs, elem_id="img2img_batch_input_dir")
                                img2img_batch_output_dir = gr.Textbox(label="Output directory", **shared.hide_dirs, elem_id="img2img_batch_output_dir")
                                img2img_batch_inpaint_mask_dir = gr.Textbox(label="Inpaint batch mask directory (required for inpaint batch processing only)", **shared.hide_dirs, elem_id="img2img_batch_inpaint_mask_dir")
                                from modules.shared_options import IMG2IMG_BATCH_ORDER_CHOICES
                                img2img_batch_process_order = gr.Dropdown(label="Process order", choices=IMG2IMG_BATCH_ORDER_CHOICES, value=shared.opts.img2img_batch_process_order, elem_id="img2img_batch_process_order", **shared.hide_dirs)
                                with gr.Accordion("PNG info", open=False):
                                    img2img_batch_use_png_info = gr.Checkbox(label="Append png info to prompts", **shared.hide_dirs, elem_id="img2img_batch_use_png_info")
                                    img2img_batch_png_info_dir = gr.Textbox(label="PNG info directory", **shared.hide_dirs, placeholder="Leave empty to use input directory", elem_id="img2img_batch_png_info_dir")
                                    img2img_batch_png_info_props = gr.CheckboxGroup(["Prompt", "Negative prompt", "Seed", "CFG scale", "Sampler", "Steps", "Model hash"], label="Parameters to take from png info", info="Prompts from png info will be appended to prompts set in ui.")

                            img2img_tabs = [tab_img2img, tab_sketch, tab_inpaint, tab_inpaint_color, tab_inpaint_upload, tab_batch]

                            for i, tab in enumerate(img2img_tabs):
                                tab.select(fn=lambda tabnum=i: tabnum, inputs=[], outputs=[img2img_selected_tab])

                        def copy_image(img, strokes=None):
                            # sketch and inpaint sketch take their strokes along, the inpaint mask stays behind
                            if img is not None and strokes is not None:
                                return Image.alpha_composite(img, strokes)

                            return img

                        def copy_image_to_canvas(*args):
                            return copy_image(*args), None

                        for button, name, elem in copy_image_buttons:
                            destination = copy_image_destinations[name]
                            if not isinstance(elem, ForgeCanvas):
                                inputs = [elem]
                            elif elem is init_img_with_mask:
                                inputs = [elem.background]
                            else:
                                inputs = [elem.background, elem.foreground]

                            if isinstance(destination, ForgeCanvas):
                                copy_event = button.click(fn=copy_image_to_canvas, inputs=inputs, outputs=[destination.background, destination.foreground])
                            else:
                                copy_event = button.click(fn=copy_image, inputs=inputs, outputs=[destination])
                            copy_event.then(
                                fn=None,
                                _js=f"switch_to_{name.replace(' ', '_')}",
                                inputs=[],
                                outputs=[],
                            )

                        with FormRow():
                            resize_mode = gr.Radio(label="Resize mode", elem_id="resize_mode", choices=["Just resize", "Crop and resize", "Resize and fill", "Just resize (latent upscale)"], type="index", value="Just resize")

                    elif category == "dimensions":
                        with FormRow():
                            with gr.Column(elem_id="img2img_column_size", scale=4):
                                selected_scale_tab = gr.Number(value=0, visible=False)

                                with gr.Tabs(elem_id="img2img_tabs_resize"):
                                    with gr.Tab(label="Resize to", id="to", elem_id="img2img_tab_resize_to") as tab_scale_to:
                                        with FormRow():
                                            with gr.Column(elem_id="img2img_column_size_inner", scale=4):
                                                width = gr.Slider(minimum=64, maximum=2048, step=family_controls.resolution_step(), label="Width", value=512, elem_id="img2img_width")
                                                height = gr.Slider(minimum=64, maximum=2048, step=family_controls.resolution_step(), label="Height", value=512, elem_id="img2img_height")
                                            with gr.Column(elem_id="img2img_dimensions_row", scale=1, elem_classes="dimensions-tools"):
                                                res_switch_btn = ToolButton(value=switch_values_symbol, elem_id="img2img_res_switch_btn", tooltip="Switch width/height")
                                                detect_image_size_btn = ToolButton(value=detect_image_size_symbol, elem_id="img2img_detect_image_size_btn", tooltip="Auto detect size from img2img")

                                    with gr.Tab(label="Resize by", id="by", elem_id="img2img_tab_resize_by") as tab_scale_by:
                                        scale_by = gr.Slider(minimum=0.05, maximum=4.0, step=0.05, label="Scale", value=1.0, elem_id="img2img_scale")

                                        with FormRow():
                                            scale_by_html = FormHTML(resize_from_to_html(0, 0, 0.0), elem_id="img2img_scale_resolution_preview")
                                            gr.Slider(label="Unused", elem_id="img2img_unused_scale_by_slider")
                                            button_update_resize_to = gr.Button(visible=False, elem_id="img2img_update_resize_to")

                                    on_change_args = dict(
                                        fn=resize_from_to_html,
                                        _js="currentImg2imgSourceResolution",
                                        inputs=[dummy_component, dummy_component, scale_by],
                                        outputs=scale_by_html,
                                        show_progress=False,
                                    )

                                    scale_by.release(**on_change_args)
                                    button_update_resize_to.click(**on_change_args)

                            tab_scale_to.select(fn=lambda: 0, inputs=[], outputs=[selected_scale_tab])
                            tab_scale_by.select(fn=lambda: 1, inputs=[], outputs=[selected_scale_tab])

                            if opts.dimensions_and_batch_together:
                                with gr.Column(elem_id="img2img_column_batch"):
                                    batch_count = gr.Slider(minimum=1, step=1, label='Batch count', value=1, elem_id="img2img_batch_count")
                                    batch_size = gr.Slider(minimum=1, maximum=50, step=1, label='Batch size', value=1, elem_id="img2img_batch_size")

                    elif category == "denoising":
                        denoising_strength = gr.Slider(minimum=0.0, maximum=1.0, step=0.01, label='Denoising strength', value=0.75, elem_id="img2img_denoising_strength")

                    elif category == "cfg":
                        cfg_row = gr.Row(elem_id="img2img_cfg_row", equal_height=False)

                    elif category == "checkboxes":
                        with FormRow(elem_classes="checkboxes-row", variant="compact"):
                            pass

                    elif category == "accordions":
                        with gr.Row(elem_id="img2img_accordions", elem_classes="accordions", equal_height=False):
                            scripts.scripts_img2img.setup_ui_for_section(category)

                    elif category == "batch":
                        if not opts.dimensions_and_batch_together:
                            with FormRow(elem_id="img2img_column_batch"):
                                batch_count = gr.Slider(minimum=1, step=1, label='Batch count', value=1, elem_id="img2img_batch_count")
                                batch_size = gr.Slider(minimum=1, maximum=50, step=1, label='Batch size', value=1, elem_id="img2img_batch_size")

                    elif category == "override_settings":
                        with FormRow(elem_id="img2img_override_settings_row") as row:
                            override_settings = create_override_settings_dropdown('img2img', row)

                    elif category == "scripts":
                        with FormGroup(elem_id="img2img_script_container"):
                            custom_inputs = scripts.scripts_img2img.setup_ui()

                    elif category == "inpaint":
                        with FormGroup(elem_id="inpaint_controls", visible=False) as inpaint_controls:
                            with FormRow():
                                mask_blur = gr.Slider(label='Mask blur', minimum=0, maximum=64, step=1, value=4, elem_id="img2img_mask_blur")
                                mask_alpha = gr.Slider(label="Mask transparency", visible=False, elem_id="img2img_mask_alpha")

                            with FormRow():
                                inpainting_mask_invert = gr.Radio(label='Mask mode', choices=['Inpaint masked', 'Inpaint not masked'], value='Inpaint masked', type="index", elem_id="img2img_mask_mode")

                            with FormRow():
                                inpainting_fill = gr.Radio(label='Masked content', choices=['fill', 'original', 'latent noise', 'latent nothing'], value='original', type="index", elem_id="img2img_inpainting_fill")

                            with FormRow():
                                with gr.Column():
                                    inpaint_full_res = gr.Radio(label="Inpaint area", choices=["Whole picture", "Only masked"], type="index", value="Whole picture", elem_id="img2img_inpaint_full_res")

                                with gr.Column(scale=4):
                                    inpaint_full_res_padding = gr.Slider(label='Only masked padding, pixels', minimum=0, maximum=256, step=4, value=32, elem_id="img2img_inpaint_full_res_padding")

                    if category not in {"accordions"}:
                        scripts.scripts_img2img.setup_ui_for_section(category)

                with cfg_row:
                    cfg_scale = gr.Slider(minimum=1.0, maximum=30.0, step=0.5, label='CFG Scale', min_width=210, value=7.0, elem_id="img2img_cfg_scale")
                    image_cfg_scale = gr.Slider(minimum=0, maximum=3.0, step=0.05, label='Image CFG Scale', value=1.5, elem_id="img2img_image_cfg_scale", visible=False)
                    family_controls.render_guidance(scripts.scripts_img2img)

            # the code below is meant to update the resolution label after the image in the image selection UI has changed.
            # as it is now the event keeps firing continuously for inpaint edits, which ruins the page with constant requests.
            # I assume this must be a gradio bug and for now we'll just do it for non-inpaint inputs.
            for component in [init_img, sketch.background]:
                component.change(fn=lambda: None, _js="updateImg2imgResizeToTextAfterChangingImage", inputs=[], outputs=[], show_progress=False)

            def select_img2img_tab(tab):
                return gr.update(visible=tab in [2, 3, 4]), gr.update(visible=tab == 3),

            for i, elem in enumerate(img2img_tabs):
                elem.select(
                    fn=lambda tab=i: select_img2img_tab(tab),
                    inputs=[],
                    outputs=[inpaint_controls, mask_alpha],
                )

            output_panel = create_output_panel("img2img", opts.outdir_img2img_samples, toprow)

            img2img_args = dict(
                fn=wrap_gradio_gpu_call(modules.img2img.img2img, extra_outputs=[None, '', '']),
                _js="submit_img2img",
                inputs=[
                    dummy_component,
                    dummy_component,
                    toprow.prompt,
                    toprow.negative_prompt,
                    toprow.ui_styles.dropdown,
                    init_img,
                    sketch.background,
                    sketch.foreground,
                    init_img_with_mask.background,
                    init_img_with_mask.foreground,
                    inpaint_color_sketch.background,
                    inpaint_color_sketch.foreground,
                    init_img_inpaint,
                    init_mask_inpaint,
                    mask_blur,
                    mask_alpha,
                    inpainting_fill,
                    batch_count,
                    batch_size,
                    cfg_scale,
                    image_cfg_scale,
                    denoising_strength,
                    selected_scale_tab,
                    height,
                    width,
                    scale_by,
                    resize_mode,
                    inpaint_full_res,
                    inpaint_full_res_padding,
                    inpainting_mask_invert,
                    img2img_batch_input_dir,
                    img2img_batch_output_dir,
                    img2img_batch_inpaint_mask_dir,
                    override_settings,
                    img2img_batch_use_png_info,
                    img2img_batch_png_info_props,
                    img2img_batch_png_info_dir,
                    img2img_batch_process_order,
                ] + custom_inputs,
                outputs=[
                    output_panel.gallery,
                    output_panel.generation_info,
                    output_panel.infotext,
                    output_panel.html_log,
                ],
                show_progress=False,
                trigger_mode="multiple",
            )

            interrogate_args = dict(
                _js="get_img2img_tab_index",
                inputs=[
                    dummy_component,
                    img2img_batch_input_dir,
                    img2img_batch_output_dir,
                    init_img,
                    sketch.background,
                    init_img_with_mask.background,
                    inpaint_color_sketch.background,
                    init_img_inpaint,
                ],
                outputs=[toprow.prompt, dummy_component],
            )

            toprow.prompt.submit(**img2img_args).then(**output_panel.media_args)
            toprow.submit.click(**img2img_args).then(**output_panel.media_args)

            res_switch_btn.click(fn=None, _js="function(){switchWidthHeight('img2img')}", inputs=None, outputs=None, show_progress=False)

            if opts.img2img_autosize:
                def on_upload(image, scale_tab):
                    if image is None or scale_tab:
                        return gr.skip(), gr.skip()
                    return img2img_upload_size(image.width, image.height, width, height)

                for source in (init_img, init_img_inpaint):
                    source.upload(fn=on_upload, inputs=[source, selected_scale_tab], outputs=[width, height], show_progress=False)

            def detect_image_size(w, h, _):
                if opts.img2img_autosize:
                    return img2img_upload_size(int(w), int(h), width, height)
                return int(w) or gr.update(), int(h) or gr.update()

            detect_image_size_btn.click(
                fn=detect_image_size,
                _js="currentImg2imgSourceResolution",
                inputs=[dummy_component, dummy_component, dummy_component],
                outputs=[width, height],
                show_progress=False,
            )

            toprow.restore_progress_button.click(
                fn=progress.restore_progress,
                _js="restoreProgressImg2img",
                inputs=[dummy_component],
                outputs=[
                    output_panel.gallery,
                    output_panel.generation_info,
                    output_panel.infotext,
                    output_panel.html_log,
                ],
                show_progress=False,
            )

            toprow.button_interrogate.click(
                fn=lambda *args: process_interrogate(interrogate, *args),
                **interrogate_args,
            )

            toprow.button_deepbooru.click(
                fn=lambda *args: process_interrogate(interrogate_deepbooru, *args),
                **interrogate_args,
            )

            steps = scripts.scripts_img2img.script('Sampler').steps
            family_controls.bind('img2img', scripts.scripts_img2img, width, height, cfg_scale, toprow.negative_prompt, prompt=toprow.prompt)
            user_presets.bind_script_tab(
                'img2img', scripts.scripts_img2img,
                prompt=toprow.prompt, negative_prompt=toprow.negative_prompt,
                width=width, height=height, cfg_scale=cfg_scale, batch_size=batch_size,
                denoising_strength=denoising_strength,
            )

            toprow.ui_styles.dropdown.change(fn=update_token_counter, inputs=[toprow.prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.token_counter], queue=False, show_progress="hidden")
            toprow.ui_styles.dropdown.change(fn=update_negative_prompt_token_counter, inputs=[toprow.negative_prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.negative_token_counter], queue=False, show_progress="hidden")
            toprow.token_button.click(fn=update_token_counter, inputs=[toprow.prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.token_counter], queue=False, show_progress="hidden")
            toprow.negative_token_button.click(fn=update_negative_prompt_token_counter, inputs=[toprow.negative_prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.negative_token_counter], queue=False, show_progress="hidden")

            img2img_paste_fields = [
                (toprow.prompt, "Prompt"),
                (toprow.negative_prompt, "Negative prompt"),
                (cfg_scale, "CFG scale"),
                (image_cfg_scale, "Image CFG scale"),
                (width, "Size-1"),
                (height, "Size-2"),
                (batch_size, "Batch size"),
                (toprow.ui_styles.dropdown, lambda d: d["Styles array"] if isinstance(d.get("Styles array"), list) else gr.update()),
                (denoising_strength, "Denoising strength"),
                (mask_blur, "Mask blur"),
                (inpainting_mask_invert, 'Mask mode'),
                (inpainting_fill, 'Masked content'),
                (inpaint_full_res, 'Inpaint area'),
                (inpaint_full_res_padding, 'Masked area padding'),
                *scripts.scripts_img2img.infotext_fields
            ]
            parameters_copypaste.add_paste_fields("img2img", init_img, img2img_paste_fields, override_settings)
            parameters_copypaste.add_paste_fields("inpaint", init_img_with_mask.background, img2img_paste_fields, override_settings)
            parameters_copypaste.register_paste_params_button(parameters_copypaste.ParamBinding(
                paste_button=toprow.paste, tabname="img2img", source_text_component=toprow.prompt, source_image_component=None,
            ))

        extra_networks_ui_img2img = ui_extra_networks.create_ui(img2img_interface, [img2img_generation_tab], 'img2img', lazy=True)
        ui_extra_networks.setup_ui(extra_networks_ui_img2img, output_panel.gallery)

        extra_tabs.__exit__()

    scripts.scripts_current = None

    with gr.Blocks(analytics_enabled=False) as extras_interface:
        ui_postprocessing.create_ui()

    with gr.Blocks(analytics_enabled=False) as pnginfo_interface:
        with ResizeHandleRow(equal_height=False):
            with gr.Column(variant='panel'):
                image = gr.Image(elem_id="pnginfo_image", label="Source", source="upload", interactive=True, type="pil", image_mode="RGBA", height=240)

            with gr.Column(variant='panel'):
                html = gr.HTML()
                generation_info = gr.Textbox(visible=False, elem_id="pnginfo_generation_info")
                html2 = gr.HTML()
                with gr.Row():
                    buttons = parameters_copypaste.create_buttons(["txt2img", "img2img", "inpaint", "extras", "3d"])

                for tabname, button in buttons.items():
                    parameters_copypaste.register_paste_params_button(parameters_copypaste.ParamBinding(
                        paste_button=button, tabname=tabname, source_text_component=generation_info, source_image_component=image,
                    ))

        image.change(
            fn=wrap_gradio_call_no_job(modules.extras.run_pnginfo),
            inputs=[image],
            outputs=[html, generation_info, html2],
        )

    modelmerger_ui = ui_checkpoint_merger.UiCheckpointMerger()

    loadsave = ui_loadsave.UiLoadsave(cmd_opts.ui_config_file)
    ui_settings_from_file = loadsave.ui_settings.copy()

    settings.create_ui(loadsave, dummy_component)

    interfaces = [
        (txt2img_interface, parameters_copypaste.tab_labels["txt2img"], "txt2img"),
        (img2img_interface, "img2img", "img2img"),
        (extras_interface, "Extras", "extras"),
        (pnginfo_interface, "PNG Info", "pnginfo"),
        (modelmerger_ui.blocks, "Checkpoint Merger", "modelmerger"),
    ]

    interfaces += script_callbacks.ui_tabs_callback()
    interfaces += [(settings.interface, "Settings", "settings")]

    extensions_interface = ui_extensions.create_ui()
    interfaces += [(extensions_interface, "Extensions", "extensions")]

    # built last so the ids other tabs number by themselves (input-accordion-N) stay, shown after img2img
    media_interfaces = [(interface, modules.ui_media_tabs.LABELS[ifid], ifid) for interface, ifid in zip(modules.ui_media_tabs.create_ui(), scripts.MEDIA_TABS)]
    interfaces[2:2] = media_interfaces

    threed_interface = ui_3d.create_ui()
    extras_idx = next((idx for idx, (_iface, _lbl, ifid) in enumerate(interfaces) if ifid == "extras"), len(interfaces) - 1)
    interfaces.insert(extras_idx + 1, (threed_interface, "3D", "3d"))

    shared.tab_names = []
    for _interface, label, _ifid in interfaces:
        shared.tab_names.append(label)

    # saved settings name tabs by their label, keep the ones saved before a rename
    renamed = {ifid: label for _interface, label, ifid in interfaces if ifid in parameters_copypaste.tab_labels}
    for key in ("ui_tab_order", "hidden_tabs"):
        saved = opts.data.get(key) or []
        if any(name in renamed for name in saved):
            opts.data[key] = [renamed.get(name, name) for name in saved]

    if all(label in opts.hidden_tabs for label in shared.tab_names):
        # Keep a recovery route for an old config that hid every available tab.
        opts.data["hidden_tabs"] = [name for name in opts.hidden_tabs if name != "Settings"]
    settings.refresh_dynamic_components()

    with gr.Blocks(analytics_enabled=False, title="Stable Diffusion") as demo:
        demo.show_api = False
        settings.add_quicksettings()
        if "Settings" in shared.opts.hidden_tabs:
            if getattr(settings.model_revision, '_id', None) not in demo.blocks:
                settings.model_revision = gr.Textbox(elem_id="model_revision_token", value="0", visible="hidden")
            if getattr(settings.text_settings, '_id', None) not in demo.blocks:
                settings.text_settings = gr.Textbox(elem_id="settings_json", value=opts.dumpjson(include_comments=False), visible="hidden")
        sampling_info_box = gr.HTML(value="", visible=False, elem_id="sd_model_sampling_info")
        family_controls.model_parts(settings)
        if multigpu.has_gpu():
            multigpu.create_quick_bar(settings)
        user_presets.create_quick_editor()

        extensions_tab = None
        with gr.Tabs(elem_id="tabs") as tabs:
            tab_order = {k: i for i, k in enumerate(opts.ui_tab_order)}
            sorted_interfaces = sorted(interfaces, key=lambda x: tab_order.get(x[1], 9999))

            for interface, label, ifid in sorted_interfaces:
                if label in shared.opts.hidden_tabs:
                    continue
                with gr.TabItem(label, id=ifid, elem_id=f"tab_{ifid}") as tab_item:
                    interface.render()
                if ifid == "settings":
                    settings.settings_tab = tab_item
                elif ifid == "extensions":
                    extensions_tab = tab_item

                if ifid not in ["extensions", "settings"]:
                    loadsave.add_block(interface, ifid)

        # ControlNet, prompt tools and other extensions bind across generation
        # tabs. Keep their endpoints registered when a tab has no navigation item.
        for interface, label, ifid in interfaces:
            if ifid in ("txt2img", "img2img") and label in opts.hidden_tabs:
                with gr.Column(visible=False, elem_id=f"hidden_{ifid}_components"):
                    interface.render()

        parameters_copypaste.connect_paste_params_buttons()

        loadsave.add_component(f"webui/Tabs@{tabs.elem_id}", tabs)

        if "Settings" not in shared.opts.hidden_tabs:
            loadsave.setup_ui()

        notification_audio_path = find_notification_audio()
        if notification_audio_path:
            gr.HTML(value=notification_audio_html(notification_audio_path), elem_id="audio_notification", visible="hidden")

        footer = shared.html("footer.html")
        footer = footer.format(versions=versions_html(), api_docs="/docs" if shared.cmd_opts.api else "https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/API")
        gr.HTML(footer, elem_id="footer")

        if extensions_tab is not None and getattr(getattr(extensions_interface, "extensions_table", None), "_id", None) in demo.blocks:
            extensions_tab.select(
                fn=ui_extensions.extension_table,
                inputs=[],
                outputs=[extensions_interface.extensions_table],
                queue=False,
                show_progress=False,
            )

        boot_load_hooks = []
        settings.add_functionality(demo, load_hooks=boot_load_hooks)
        model_trigger = settings.model_revision if getattr(settings.model_revision, '_id', None) in demo.blocks else settings.text_settings
        model_trigger.change(fn=None, _js="recalculate_all_prompt_tokens", inputs=None, outputs=None, show_progress=False)

        update_image_cfg_scale_visibility = lambda: gr.update(visible=bool(shared.sd_model and shared.sd_model.cond_stage_key == "edit"))
        if getattr(image_cfg_scale, '_id', None) in demo.blocks:
            model_trigger.change(fn=update_image_cfg_scale_visibility, inputs=[], outputs=[image_cfg_scale])

            def _boot_image_cfg_scale_visibility():
                model = sd_models.model_data.sd_model
                is_edit = bool(model and getattr(model, "cond_stage_key", None) == "edit")
                cur_vis = getattr(image_cfg_scale, "visible", False)
                if is_edit:
                    return gr.skip() if cur_vis is True else gr.update(visible=True)
                return gr.skip() if cur_vis in (False, "hidden") else gr.update(visible=False)

            boot_load_hooks.append({
                "fn": _boot_image_cfg_scale_visibility,
                "inputs": [],
                "outputs": [image_cfg_scale],
            })
        if getattr(sampling_info_box, '_id', None) in demo.blocks:
            model_trigger.change(fn=sampling_info_html, inputs=[], outputs=[sampling_info_box], show_progress=False)

            def _boot_sampling_info_html():
                upd = sampling_info_html()
                cur_vis = getattr(sampling_info_box, "visible", False)
                if (
                    isinstance(upd, dict)
                    and upd.get("__type__") == "update"
                    and (upd.get("visible") is cur_vis or (upd.get("visible") is False and cur_vis == "hidden"))
                    and upd.get("value") == getattr(sampling_info_box, "value", "")
                ):
                    return gr.skip()
                return upd

            boot_load_hooks.append({
                "fn": _boot_sampling_info_html,
                "inputs": [],
                "outputs": [sampling_info_box],
            })

        attn_status_comp = settings.component_dict.get("attention_kernel_status")
        if getattr(attn_status_comp, '_id', None) in demo.blocks:
            def refresh_attention_status():
                from modules_forge import attention_kernel
                return attention_kernel.status_html()

            def _boot_attention_status():
                val = refresh_attention_status()
                return gr.skip() if val == getattr(attn_status_comp, "value", None) else val

            model_trigger.change(fn=refresh_attention_status, inputs=[], outputs=[attn_status_comp], show_progress=False)
            boot_load_hooks.append({
                "fn": _boot_attention_status,
                "inputs": [],
                "outputs": [attn_status_comp],
            })

        model_dirs_status_comp = settings.component_dict.get("model_dirs_status")
        if (
            not getattr(shared.cmd_opts, "hide_ui_dir_config", False)
            and model_dirs_status_comp is not None
            and model_dirs_status_comp != settings.dummy_component
            and getattr(model_dirs_status_comp, '_id', None) in demo.blocks
        ):
            def refresh_model_dirs_status():
                from modules import model_dirs
                if getattr(shared.cmd_opts, "hide_ui_dir_config", False):
                    return ""
                return model_dirs.status_html()

            model_trigger.change(fn=refresh_model_dirs_status, inputs=[], outputs=[model_dirs_status_comp], show_progress=False)

        role_keys = [key for key in ('sd_text_encoder', 'sd_vae') if key in settings.component_dict and getattr(settings.component_dict[key], '_id', None) in demo.blocks]
        if role_keys:
            model_trigger.change(fn=lambda: family_ui.role_choices(role_keys), inputs=[], outputs=[settings.component_dict[key] for key in role_keys])
        fc_inputs = family_controls.inputs()
        fc_outputs = family_controls.outputs()
        model_trigger.change(fn=family_controls.refresh_ui, inputs=fc_inputs, outputs=fc_outputs, show_progress=False)
        boot_load_hooks.append({
            "fn": family_controls.refresh_ui,
            "inputs": fc_inputs,
            "outputs": fc_outputs,
        })
        modules.ui_media_tabs.bind_settings(demo, settings, load_hooks=boot_load_hooks)
        user_presets.bind_demo(demo, settings, load_hooks=boot_load_hooks)
        multigpu.bind_demo(demo, settings, load_hooks=boot_load_hooks)

        _register_consolidated_boot_load(
            demo,
            boot_load_hooks,
            show_progress_on=settings.text_settings if getattr(settings.text_settings, '_id', None) in demo.blocks else None,
        )

        if "Checkpoint Merger" not in shared.opts.hidden_tabs:
            ckpt_comp = settings.component_dict.get('sd_model_checkpoint')
            if getattr(ckpt_comp, '_id', None) not in demo.blocks:
                ckpt_comp = dummy_component
            modelmerger_ui.setup_ui(dummy_component=dummy_component, sd_model_checkpoint_component=ckpt_comp)

    if ui_settings_from_file != loadsave.ui_settings:
        loadsave.dump_defaults()
    demo.ui_loadsave = loadsave

    return demo


def versions_html():
    import torch
    import launch

    python_version = ".".join([str(x) for x in sys.version_info[0:3]])
    commit = launch.commit_hash()
    tag = launch.git_tag()
    release = getattr(forge_version, "release", None)
    version_text = f"reForge v{release} ({tag})" if release else tag

    if shared.xformers_available:
        import xformers
        xformers_version = xformers.__version__
    else:
        xformers_version = "N/A"

    return f"""
version: <a href="https://github.com/Panchovix/stable-diffusion-webui-reForge/commit/{html.escape(commit, quote=True)}">{html.escape(version_text)}</a>
&#x2000;•&#x2000;
python: <span title="{html.escape(sys.version, quote=True)}">{python_version}</span>
&#x2000;•&#x2000;
torch: {getattr(torch, '__long_version__',torch.__version__)}
&#x2000;•&#x2000;
xformers: {xformers_version}
&#x2000;•&#x2000;
gradio: {gr.__version__}
&#x2000;•&#x2000;
checkpoint: <a id="sd_checkpoint_hash">N/A</a>
"""


def _configured_api_credentials():
    creds = {}
    raw_api = getattr(cmd_opts, "api_auth", None)
    if raw_api:
        for entry in str(raw_api).split(","):
            if ":" in entry:
                user, pwd = entry.split(":", 1)
                creds[user.strip()] = pwd.strip()
    return creds


def _configured_gradio_credentials():
    creds = {}
    raw_gradio = getattr(cmd_opts, "gradio_auth", None)
    if raw_gradio:
        for entry in str(raw_gradio).replace("\n", ",").split(","):
            if ":" in entry:
                user, pwd = entry.split(":", 1)
                creds[user.strip()] = pwd.strip()
    auth_path = getattr(cmd_opts, "gradio_auth_path", None)
    if auth_path and os.path.isfile(auth_path):
        try:
            with open(auth_path, "r", encoding="utf8") as f:
                for entry in f.read().replace("\n", ",").split(","):
                    if ":" in entry:
                        user, pwd = entry.split(":", 1)
                        creds[user.strip()] = pwd.strip()
        except OSError:
            pass
    return creds


def _configured_webui_credentials():
    creds = _configured_api_credentials()
    creds.update(_configured_gradio_credentials())
    return creds


def require_webui_auth(request):
    import base64
    from secrets import compare_digest
    from fastapi import HTTPException

    # Only enforce WebUI route auth when Gradio UI authentication is enabled;
    # --api-auth alone only protects /sdapi/v1/* and issues no browser login cookie.
    gradio_creds = _configured_gradio_credentials()
    if not gradio_creds:
        return True

    app = getattr(request, "app", None)
    cookie_id = getattr(app, "cookie_id", None)
    token_stores = []
    app_tokens = getattr(app, "tokens", None)
    if app_tokens:
        token_stores.append(app_tokens)
    demo_tokens = getattr(getattr(shared, "demo", None), "tokens", None)
    if demo_tokens and demo_tokens is not app_tokens:
        token_stores.append(demo_tokens)

    cookie_names = []
    if cookie_id:
        cookie_names.extend((f"access-token-{cookie_id}", f"access-token-unsecure-{cookie_id}"))
    cookie_names.extend(("access-token", "access-token-unsecure"))

    for store in token_stores:
        for cookie_name in cookie_names:
            tok = request.cookies.get(cookie_name)
            if tok and tok in store:
                return True

    creds = _configured_webui_credentials()
    auth_header = request.headers.get("authorization") or ""
    if auth_header.lower().startswith("basic "):
        try:
            decoded = base64.b64decode(auth_header[6:].strip()).decode("utf-8")
            user, pwd = decoded.split(":", 1)
            if user in creds and compare_digest(pwd, creds[user]):
                return True
        except Exception:
            pass

    raise HTTPException(
        status_code=401,
        detail="Authentication required",
    )


def setup_ui_api(app):
    from fastapi import Depends, Request
    from pydantic import BaseModel, Field

    def _auth_dep(request: Request):
        return require_webui_auth(request)

    # Browser helpers follow the WebUI session even when the REST API is off.
    app.state.reforge_ui_dependencies = (Depends(_auth_dep),)

    class QuicksettingsHint(BaseModel):
        name: str = Field(title="Name of the quicksettings field")
        label: str = Field(title="Label of the quicksettings field")

    def quicksettings_hint():
        return [QuicksettingsHint(name=k, label=v.label) for k, v in opts.data_labels.items() if v.section[0] is not None]

    app.add_api_route("/internal/quicksettings-hint", quicksettings_hint, methods=["GET"], response_model=list[QuicksettingsHint])

    app.add_api_route("/internal/settings-comments", lambda: opts.dump_comments(), methods=["GET"])

    app.add_api_route("/internal/ping", lambda: {}, methods=["GET"])

    app.add_api_route("/internal/profile-startup", lambda: timer.startup_record, methods=["GET"])

    def download_sysinfo(attachment=False):
        from fastapi.responses import PlainTextResponse

        text = sysinfo.get()
        filename = f"sysinfo-{datetime.datetime.utcnow().strftime('%Y-%m-%d-%H-%M')}.json"

        return PlainTextResponse(text, headers={'Content-Disposition': f'{"attachment" if attachment else "inline"}; filename="{filename}"'})

    app.add_api_route("/internal/sysinfo", download_sysinfo, methods=["GET"], dependencies=[Depends(_auth_dep)])
    app.add_api_route("/internal/sysinfo-download", lambda: download_sysinfo(attachment=True), methods=["GET"], dependencies=[Depends(_auth_dep)])

    import fastapi.staticfiles
    from fastapi.responses import FileResponse, RedirectResponse
    from gradio.routes import API_PREFIX

    if API_PREFIX:
        api_prefix = API_PREFIX.rstrip("/")

        async def _redirect_legacy_file(request: Request, file_path: str):
            target = f"{api_prefix}/file={file_path}"
            if request.url.query:
                target = f"{target}?{request.url.query}"
            return RedirectResponse(url=target, status_code=307)

        app.add_api_route("/file={file_path:path}", _redirect_legacy_file, methods=["GET", "HEAD"])

    card_no_preview = os.path.join(script_path, "html", "card-no-preview.png")
    app.add_api_route("/internal/card-no-preview.png", lambda: FileResponse(card_no_preview), methods=["GET", "HEAD"])
    app.mount("/webui-assets", fastapi.staticfiles.StaticFiles(directory=os.path.join(script_path, "html", "webui-assets")), name="webui-assets")

    _install_gradio_core_js_route(app)


_GRADIO_CORE_JS_CACHE = {}
_GRADIO_CORE_JS_PATCHES = (
    (
        ",this.root=this.create_node({id:t.id,children:[]},new Map,!0);for(let t of e)t.props.visible!=0&&this.components_to_register.add(t.id);this.client=i,this.prepare();let c=e.reduce((e,t)=>(e.set(t.id,t),e),new Map);this.root.children=this.#t.children.map(e=>this.traverse(e,e=>this.create_node(e,c,!1,this.reactive_formatter))),this.component_ids=e.map(e=>e.id),this.initial_tabs={},X(this.root,this.initial_tabs),this.postprocess(this.root),this.root_untracked=this.root",
        ";let _r0=this.create_node({id:t.id,children:[]},new Map,!0);for(let t of e)t.props.visible!=0&&this.components_to_register.add(t.id);this.client=i,this.prepare();let c=e.reduce((e,t)=>(e.set(t.id,t),e),new Map);_r0.children=this.#t.children.map(e=>this.traverse(e,e=>this.create_node(e,c,!1,this.reactive_formatter))),this.component_ids=e.map(e=>e.id),this.initial_tabs={},X(_r0,this.initial_tabs),this.postprocess(_r0),this.root_untracked=this.root",
    ),
    (
        ",this.root=this.create_node({id:t.id,children:[]},new Map,!0);for(let t of e)t.props.visible!=0&&this.components_to_register.add(t.id);this.prepare();let a=e.reduce((e,t)=>(e.set(t.id,t),e),new Map);this.root.children=this.#t.children.map(e=>this.traverse(e,e=>this.create_node(e,a,!1,this.reactive_formatter))),this.component_ids=e.map(e=>e.id),this.initial_tabs={},X(this.root,this.initial_tabs),this.postprocess(this.root),this.#f(this.root)",
        ";let _r0=this.create_node({id:t.id,children:[]},new Map,!0);for(let t of e)t.props.visible!=0&&this.components_to_register.add(t.id);this.prepare();let a=e.reduce((e,t)=>(e.set(t.id,t),e),new Map);_r0.children=this.#t.children.map(e=>this.traverse(e,e=>this.create_node(e,a,!1,this.reactive_formatter))),this.component_ids=e.map(e=>e.id),this.initial_tabs={},X(_r0,this.initial_tabs),this.postprocess(_r0),this.#f(this.root)",
    ),
    (
        "find_attached_events(e,t){let n=t.filter(t=>t.targets.find(([t])=>t===e.id)).map(t=>{let n=t.targets.find(([t])=>t===e.id);return n?n[1]:null}).filter(Boolean);return e.props.shared_props.attached_events=n,e}",
        "find_attached_events(e,t){let m=this._evMap&&this._evMapSrc===t?this._evMap:null;if(!m){m=new Map;for(let d of t){let tg=d.targets;if(tg)for(let p of tg){let id=p[0],ev=p[1];if(ev){let a=m.get(id);a?a.push(ev):m.set(id,[ev])}}}this._evMap=m,this._evMapSrc=t}return e.props.shared_props.attached_events=m.get(e.id)||[],e}",
    ),
    (
        "a.children=i.children,this.#f(i)",
        "a.children=i.children,_zCache.delete(this.root),this.#f(i)",
    ),
    (
        "function Z(e,t){if(e.id===t)return e;if(e.children)for(let n of e.children){let e=Z(n,t);if(e)return e}return null}function Ie(e,t){if(e.children)for(let n of e.children){if(n.id===t)return e;let r=Ie(n,t);if(r)return r}return null}",
        "var _zCache=new WeakMap;function _zIdx(r){let c=_zCache.get(r);if(!c){let m=new Map,p=new Map,s=[r];while(s.length){let n=s.pop();m.set(n.id,n);let ch=n.children;if(ch)for(let i=0;i<ch.length;i++){let k=ch[i];p.set(k.id,n),s.push(k)}}c={m,p},_zCache.set(r,c)}return c}function Z(e,t){return e?_zIdx(e).m.get(t)||null:null}function Ie(e,t){return e?_zIdx(e).p.get(t)||null:null}",
    ),
)


_GRADIO_INDEX_JS_PATCHES = (
    (
        "let t=this.config;return e in t.page||(e=``),{...t,current_page:e,layout:t.page[e].layout,components:t.components.filter(n=>t.page[e].components.includes(n.id)),dependencies:this.config.dependencies.filter(n=>t.page[e].dependencies.includes(n.id))}",
        "let t=this.config;e in t.page||(e=``);let _cs=new Set(t.page[e].components),_ds=new Set(t.page[e].dependencies);return{...t,current_page:e,layout:t.page[e].layout,components:t.components.filter(n=>_cs.has(n.id)),dependencies:this.config.dependencies.filter(n=>_ds.has(n.id))}",
    ),
)


def _patch_gradio_core_js(src: str) -> tuple[str, bool]:
    """Optimize Gradio 6 LayoutTree startup and node lookups from O(N*M) to O(1)."""
    if not all(src.count(old) == 1 for old, _ in _GRADIO_CORE_JS_PATCHES):
        return src, False
    patched = src
    for old, new in _GRADIO_CORE_JS_PATCHES:
        patched = patched.replace(old, new, 1)
    return patched, True


def _patch_gradio_index_js(src: str) -> tuple[str, bool]:
    """Optimize Gradio 6 get_page_config filtering from O(N^2) to O(N)."""
    if not all(src.count(old) == 1 for old, _ in _GRADIO_INDEX_JS_PATCHES):
        return src, False
    patched = src
    for old, new in _GRADIO_INDEX_JS_PATCHES:
        patched = patched.replace(old, new, 1)
    return patched, True


def _install_gradio_core_js_route(app):
    from pathlib import Path
    from fastapi import Request, Response
    from starlette.routing import Route

    assets_dir = (Path(gr.__file__).parent / "templates" / "frontend" / "assets").resolve()

    async def _serve_patched_gradio_js(request: Request, prefix: str, patch_fn):
        hash_part = request.path_params.get("hash_part", "")
        target = (assets_dir / f"{prefix}-{hash_part}.js").resolve()
        if target.parent != assets_dir or not target.is_file():
            return Response(status_code=404)

        cache_key = str(target)
        cached = _GRADIO_CORE_JS_CACHE.get(cache_key)
        if cached is None:
            raw_text = target.read_text(encoding="utf-8")
            patched_text, is_patched = patch_fn(raw_text)
            etag = f'"{gr.__version__}-reforge-o1"' if is_patched else f'"{gr.__version__}"'
            cached = (patched_text.encode("utf-8"), etag)
            _GRADIO_CORE_JS_CACHE[cache_key] = cached

        patched_bytes, etag = cached
        headers = {"ETag": etag, "Cache-Control": "no-cache"}
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers=headers)
        return Response(
            content=b"" if request.method == "HEAD" else patched_bytes,
            media_type="application/javascript; charset=utf-8",
            headers=headers,
        )

    async def _serve_gradio_core_js(request: Request):
        return await _serve_patched_gradio_js(request, "core", _patch_gradio_core_js)

    async def _serve_gradio_index_js(request: Request):
        return await _serve_patched_gradio_js(request, "index", _patch_gradio_index_js)

    app.router.routes.insert(0, Route("/assets/index-{hash_part}.js", _serve_gradio_index_js, methods=["GET", "HEAD"]))
    app.router.routes.insert(0, Route("/assets/core-{hash_part}.js", _serve_gradio_core_js, methods=["GET", "HEAD"]))
