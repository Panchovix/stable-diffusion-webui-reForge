import html
import json
import os
import shutil
import types
import zipfile
from contextlib import closing

import gradio as gr

import modules.infotext_utils as parameters_copypaste
from modules import call_queue, model_dirs, processing, progress, scripts, sd_models, shared, ui_common, ui_extra_networks, ui_toprow
from modules.call_queue import wrap_gradio_gpu_call, wrap_queued_call
from modules.infotext_utils import PasteField, create_override_settings_dict
from modules.shared import opts
from modules.ui_components import FormGroup, FormRow, ResizeHandleRow, ToolButton
from modules_forge import family_controls, family_ui, main_thread, model_index, user_presets

LABELS = {'video': 'Video', 'audio': 'Audio'}
MAKES = {'image': 'images', 'video': 'video', 'av': 'video with audio', 'audio': 'audio'}
tabs = {}
# the job timestamp and the media files of the last generation of each tab, which the players show by gallery item
latest = {}


def _tab_outdir(tabname):
    key = 'outdir_video_samples' if tabname == 'video' else 'outdir_audio_samples'
    return getattr(opts, key, '') or opts.outdir_txt2img_samples


def batch_sliders(tabname):
    batch_count = gr.Slider(minimum=1, step=1, label='Batch count', value=1, elem_id=f"{tabname}_batch_count")
    # the video recipes make one video per batch
    batch_size = gr.Slider(minimum=1, maximum=50, step=1, label='Batch size', value=1, elem_id=f"{tabname}_batch_size") if tabname == 'audio' else None
    return batch_count, batch_size


def hidden():
    return gr.update(value=None, visible=False)


def media_files_update(found):
    """Gradio update for the multi-file download list of generated media."""
    paths = [path for _, path in found if path]
    return gr.update(value=paths, visible=True) if paths else hidden()


def _unique_dest(outdir, filename):
    stem, ext = os.path.splitext(filename)
    candidate = os.path.join(outdir, filename)
    n = 1
    while os.path.exists(candidate):
        candidate = os.path.join(outdir, f"{stem}_{n}{ext}")
        n += 1
    return candidate


def save_media(tabname, js_data, do_make_zip, index):
    """Copy the current media output(s) of a media tab to outdir_save and return download list + log HTML."""
    try:
        info = json.loads(js_data) if js_data else {}
    except Exception:
        info = {}
    stamp, found = latest.get(tabname, (None, []))
    if not stamp or info.get('job_timestamp') != stamp:
        return gr.update(), ui_common.plaintext_to_html("No media files to save.")

    paths = [path for _, path in found if path and os.path.isfile(path)]
    if not paths:
        return gr.update(), ui_common.plaintext_to_html("No media files to save.")

    raw_index = int(index)
    idx = raw_index - int(info.get('index_of_first_image') or 0)
    if raw_index > -1 and shared.opts.save_selected_only and 0 <= idx < len(paths):
        paths = [paths[idx]]

    outdir = shared.opts.outdir_save
    outdir = model_dirs.validate_output_dir(outdir, label="saved media", create=True).normalized
    saved_paths = []
    rel_names = []
    for src in paths:
        dest = _unique_dest(outdir, os.path.basename(src))
        shutil.copy2(src, dest)
        saved_paths.append(dest)
        rel_names.append(os.path.relpath(dest, outdir))

    if do_make_zip:
        safe_stamp = "".join(c for c in str(stamp) if c.isalnum() or c in "._-") or "media"
        zip_path = _unique_dest(outdir, f"{tabname}_{safe_stamp}.zip")
        with zipfile.ZipFile(zip_path, "w") as zip_file:
            for dest, rel in zip(saved_paths, rel_names):
                zip_file.write(dest, arcname=rel)
        saved_paths.insert(0, zip_path)
        rel_names.insert(0, os.path.relpath(zip_path, outdir))

    return gr.update(value=saved_paths, visible=True), ui_common.plaintext_to_html(f"Saved: {', '.join(rel_names)}")


def players(found, index=0):
    """The video and audio players for the item at index of a generation, the first one for its grid; no change for an
    image past its media, as the maps some scripts add."""

    videos, audios = ([path for kind, path in found if (kind == 'audio') == audio] for audio in (False, True))
    index = max(index, 0)
    if found and index >= max(len(videos), len(audios)):
        return gr.update(), gr.update()
    video = videos[index] if index < len(videos) else None
    audio = audios[index] if index < len(audios) else None
    return ui_common.video_player(video), gr.update(value=audio, visible=audio is not None)


def selected_media(tabname):
    def show(generation_info, index):
        try:
            info = json.loads(generation_info)
            stamp, found = latest.get(tabname, (None, []))
            if info.get('job_timestamp') != stamp:
                return gr.update(), gr.update()
            return players(found, int(index) - int(info.get('index_of_first_image') or 0))
        except Exception:
            return gr.update(), gr.update()
    return show


def restore_progress(id_task):
    res = progress.restore_progress(id_task)
    # its fallback has the outputs of txt2img: gallery, generation info, infotext and log
    return res if len(res) == 7 else (res[0], gr.update(), gr.update(), gr.update(), *res[1:])


def checkpoint_kind(info, entries=None):
    """Return the family kind ('image', 'video', 'av', or 'audio') for a CheckpointInfo without loading it."""
    family = getattr(info, 'family', None)
    if family is not None:
        return family.kind
    filename = getattr(info, 'filename', None)
    if filename:
        entries = model_index.index() if entries is None else entries
        entry = entries.get(os.path.realpath(filename))
        if entry and entry.get('cls'):
            try:
                return model_index.family(entry).kind
            except Exception:
                pass
    return 'image'


def model_choices(tabname, entries=None):
    """List checkpoint titles whose family kind is runnable in tabname."""
    allowed = family_controls.TAB_KINDS[tabname]
    infos = list(sd_models.checkpoints_list.values())
    if entries is None and any(getattr(info, 'family', None) is None and getattr(info, 'filename', None) for info in infos):
        entries = model_index.index()
    return [info.title for info in infos if checkpoint_kind(info, entries) in allowed]


def current_model_value(tabname, choices=None, info=None):
    choices = model_choices(tabname) if choices is None else choices
    if info is None:
        info = family_controls.effective({})[0]
    return info.title if (info is not None and info.title in choices) else None


def _refresh_models():
    model_dirs.invalidate_probe_cache()
    return sd_models.list_models()


def _refresh_model_dropdown(tabname):
    choices = model_choices(tabname)
    return {"choices": choices, "value": current_model_value(tabname, choices)}


def model_banner_update(tabname, info=None, family=None):
    if info is None and family is None:
        info, family, _ = family_controls.effective({})
    kind = family.kind if family is not None else ('image' if info is not None else None)
    if kind in family_controls.TAB_KINDS[tabname]:
        notes = []
        if info is not None:
            name = getattr(info, 'name_for_extra', None) or getattr(info, 'title', 'the checkpoint')
            loaded = sd_models.selected_checkpoint_is_loaded()
            if sd_models.is_deferred_load_mode() and not loaded:
                notes.append(f"Pending load (Load on Generation): weights for {name} will load when you press Generate.")
            elif loaded and sd_models.model_data.sd_model is not None:
                loaded_model = sd_models.model_data.sd_model
                te_note = getattr(loaded_model, '_te_fallback_notice', None)
                vae_note = getattr(getattr(loaded_model, 'forge_objects', None), '_vae_fallback_notice', None)
                if te_note:
                    notes.append(te_note)
                if vae_note:
                    notes.append(vae_note)
        if not notes:
            return gr.update(value="", visible=False)
        body = "<br/>".join(html.escape(n) for n in notes)
        return gr.update(value=f"<div class='media-model-banner-text'>{body}</div>", visible=True)
    if info is None:
        msg = f"No checkpoint loaded. Pick {'a video' if tabname == 'video' else 'an audio'} model above."
    else:
        name = getattr(info, 'name_for_extra', None) or getattr(info, 'title', 'the checkpoint')
        elsewhere = 'the Video tab' if kind in family_controls.VIDEO_KINDS else 'the Audio tab' if kind == 'audio' else parameters_copypaste.tab_labels.get('txt2img', 'txt2img')
        msg = f"Loaded model {name} makes {MAKES.get(kind, kind)}: pick {'a video' if tabname == 'video' else 'an audio'} model above, or generate in {elsewhere}."
    return gr.update(value=f"<div class='media-model-banner-text'>{html.escape(msg)}</div>", visible=True)


def create_ui():
    # a hidden tab is not built, so none of its components, events or scripts reach the UI
    tabs.clear()
    return [None if LABELS[tabname] in shared.opts.hidden_tabs else create_tab(tabname) for tabname in scripts.MEDIA_TABS]


def _save_extra_extensions(tabname, selected):
    """Persist per-tab opt-in txt2img extension titles for Video or Audio."""
    key = scripts.MEDIA_OPT_IN_OPTIONS.get(tabname)
    if not key:
        return ""
    raw = selected if isinstance(selected, (list, tuple)) else []
    seen = set()
    cleaned = []
    for item in raw:
        title = str(item).strip() if item is not None else ""
        low = title.lower()
        if title and low not in seen:
            seen.add(low)
            cleaned.append(title)
    if key in shared.opts.data_labels:
        shared.opts.set(key, cleaned)
    else:
        shared.opts.data[key] = cleaned
    if not shared.cmd_opts.freeze_settings:
        shared.opts.save(shared.config_filename)
    return f"<div class='media-opt-in-status'>Saved {len(cleaned)} opt-in extension(s) for {LABELS[tabname]}. Reload UI to apply.</div>"


def _create_extra_extensions_ui(tabname):
    choices = scripts.media_opt_in_choices(tabname)
    saved_lower = {x.lower() for x in scripts.media_opt_in_titles(tabname)}
    active = [x for x in choices if x.lower() in saved_lower]
    acc_label = f"More extensions (opt-in: {len(active)} active)" if active else "More extensions (opt-in)"
    with gr.Accordion(acc_label, open=False, elem_id=f"{tabname}_extra_extensions_accordion", elem_classes=["media-opt-in-accordion"]):
        gr.HTML(
            f"<div class='media-opt-in-note'>Only prompt or text extensions are likely to work reliably in {LABELS[tabname]}. "
            "Image-specific extensions may do nothing or error. Applying reloads the UI.</div>",
            elem_id=f"{tabname}_extra_extensions_note",
        )
        choices_cb = gr.CheckboxGroup(
            label=f"Enable additional txt2img extensions in {LABELS[tabname]}",
            choices=choices,
            value=active,
            visible=bool(choices),
            interactive=True,
            elem_id=f"{tabname}_extra_extensions_choices",
        )
        choices_cb.do_not_save_to_config = True
        if not choices:
            gr.HTML(
                "<div class='media-opt-in-note'>No additional txt2img extensions are currently available to opt in.</div>",
                elem_id=f"{tabname}_extra_extensions_empty",
            )
        with FormRow(elem_id=f"{tabname}_extra_extensions_actions", equal_height=False):
            apply_btn = gr.Button("Apply & Reload UI", variant="primary", interactive=bool(choices), elem_id=f"{tabname}_extra_extensions_apply")
            save_btn = gr.Button("Save only", variant="secondary", interactive=bool(choices), elem_id=f"{tabname}_extra_extensions_save")
        status_html = gr.HTML("", elem_id=f"{tabname}_extra_extensions_status")

        save_btn.click(
            fn=lambda sel, t=tabname: _save_extra_extensions(t, sel),
            inputs=[choices_cb],
            outputs=[status_html],
            show_progress=False,
        )
        apply_btn.click(
            fn=lambda sel, t=tabname: _save_extra_extensions(t, sel),
            inputs=[choices_cb],
            outputs=[status_html],
            show_progress=False,
        ).then(
            fn=shared.state.request_restart,
            _js="restart_reload",
            inputs=[],
            outputs=[],
        )
    return choices_cb


def bind_settings(demo, settings, load_hooks=None):
    """Connect per-tab model selectors and mismatch banners with global checkpoint settings."""
    def in_demo(comp):
        return comp is not None and getattr(comp, '_id', None) in demo.blocks

    active = [tab for tab in tabs.values() if in_demo(tab.model_dropdown) and in_demo(tab.model_banner)]
    if not active:
        return

    ckpt_comp = settings.component_dict.get('sd_model_checkpoint')
    has_ckpt = in_demo(ckpt_comp)
    model_rev_comp = getattr(settings, 'model_revision', None)
    has_rev = in_demo(model_rev_comp)
    model_trigger = model_rev_comp if has_rev else settings.text_settings
    sync_outputs = [t.model_dropdown for t in active] + [t.model_banner for t in active]

    def sync_models():
        infos = list(sd_models.checkpoints_list.values())
        entries = model_index.index() if any(getattr(i, 'family', None) is None and getattr(i, 'filename', None) for i in infos) else None
        info, family, _ = family_controls.effective({})
        dropdowns = []
        banners = []
        for tab in active:
            choices = model_choices(tab.tabname, entries)
            dropdowns.append(gr.update(choices=choices, value=current_model_value(tab.tabname, choices, info)))
            banners.append(model_banner_update(tab.tabname, info, family))
        return dropdowns + banners

    select_outputs = ([ckpt_comp] if has_ckpt else []) + [settings.text_settings] + ([model_rev_comp] if has_rev else [])

    for tab in active:
        tab_select_outputs = select_outputs + [tab.model_banner]

        def make_select_model(t, outs):
            def select_model(value):
                if not value:
                    yield tuple(gr.skip() for _ in outs)
                    return
                picked = sd_models.get_closet_checkpoint_match(value)
                loaded_info = getattr(sd_models.model_data.sd_model, 'sd_checkpoint_info', None)
                current = sd_models.get_closet_checkpoint_match(shared.opts.sd_model_checkpoint)
                already_set = picked is not None and current is not None and picked.title == current.title
                if already_set and (sd_models.is_deferred_load_mode() or (loaded_info is not None and picked.title == loaded_info.title)):
                    yield tuple(gr.skip() for _ in outs)
                    return
                if picked is not None and not sd_models.is_deferred_load_mode():
                    display_name = getattr(picked, 'name_for_extra', None) or picked.title
                    loading_banner = gr.update(value=f"<div class='media-model-banner-text'>Loading checkpoint {html.escape(display_name)}...</div>", visible=True)
                    yield tuple(gr.skip() for _ in select_outputs) + (loading_banner,)
                ckpt_val, text_json = settings.run_settings_single(value, key='sd_model_checkpoint')
                vals = ([ckpt_val] if has_ckpt else []) + [text_json] + ([settings.next_model_revision()] if has_rev else [])
                eff_info, eff_family, _ = family_controls.effective({})
                yield tuple(vals) + (model_banner_update(t.tabname, eff_info, eff_family),)

            return select_model

        # .input only: programmatic updates from sync_models must never re-trigger checkpoint loading
        tab.model_dropdown.input(
            fn=make_select_model(tab, tab_select_outputs),
            inputs=[tab.model_dropdown],
            outputs=tab_select_outputs,
            show_progress="full",
        )

    def _norm_choices(choices):
        return [tuple(c) if isinstance(c, (tuple, list)) and len(c) == 2 else (str(c), c) for c in (choices or ())]

    def sync_models_on_load():
        updates = sync_models()
        n = len(active)
        out = []
        for idx, tab in enumerate(active):
            dd_upd = updates[idx]
            cur_choices = _norm_choices(getattr(tab.model_dropdown, 'choices', None))
            new_choices = _norm_choices(dd_upd.get('choices'))
            cur_val = getattr(tab.model_dropdown, 'value', None)
            if new_choices == cur_choices and dd_upd.get('value') == cur_val:
                out.append(gr.skip())
            else:
                out.append(dd_upd)
        for idx, tab in enumerate(active):
            banner_upd = updates[n + idx]
            cur_vis = getattr(tab.model_banner, 'visible', True)
            cur_val = getattr(tab.model_banner, 'value', '')
            vis_same = (banner_upd.get('visible') is cur_vis) or (banner_upd.get('visible') is False and cur_vis == 'hidden')
            if vis_same and banner_upd.get('value') == cur_val:
                out.append(gr.skip())
            else:
                out.append(banner_upd)
        return out

    model_trigger.change(fn=sync_models, inputs=[], outputs=sync_outputs, show_progress=False)
    if load_hooks is not None:
        load_hooks.append({
            "fn": sync_models_on_load,
            "inputs": [],
            "outputs": sync_outputs,
        })
    else:
        demo.load(fn=sync_models, inputs=[], outputs=sync_outputs, queue=False, show_progress=False)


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
                init_choices = model_choices(tabname)
                with FormRow(elem_id=f"{tabname}_model_row", variant="compact"):
                    model_dropdown = gr.Dropdown(
                        label=f"{LABELS[tabname]} model",
                        choices=init_choices,
                        value=current_model_value(tabname, init_choices),
                        allow_custom_value=False,
                        elem_id=f"{tabname}_model",
                        scale=4,
                    )
                    model_dropdown.do_not_save_to_config = True
                    model_refresh = ui_common.create_refresh_button(
                        model_dropdown,
                        _refresh_models,
                        lambda t=tabname: _refresh_model_dropdown(t),
                        f"{tabname}_model_refresh",
                    )
                model_banner = gr.HTML(value="", visible=False, elem_id=f"{tabname}_model_banner", elem_classes="media-model-banner")
                tab.model_dropdown = model_dropdown
                tab.model_refresh = model_refresh
                tab.model_banner = model_banner

                runner.prepare_ui()

                for category in ui.ordered_ui_categories():
                    if category == "prompt":
                        toprow.create_inline_toprow_prompts()

                    elif category == "dimensions" and (tabname == 'video' or opts.dimensions_and_batch_together):
                        with FormRow():
                            if tabname == 'video':
                                with gr.Column(elem_id=f"{tabname}_column_size", scale=4):
                                    width = gr.Slider(minimum=64, maximum=2048, step=family_controls.resolution_step(), label="Width", value=512, elem_id=f"{tabname}_width")
                                    height = gr.Slider(minimum=64, maximum=2048, step=family_controls.resolution_step(), label="Height", value=512, elem_id=f"{tabname}_height")

                                with gr.Column(elem_id=f"{tabname}_dimensions_row", scale=1, elem_classes="dimensions-tools"):
                                    res_switch_btn = ToolButton(value=ui.switch_values_symbol, elem_id=f"{tabname}_res_switch_btn", tooltip="Switch width/height")
                                    res_switch_btn.click(fn=None, _js=f"function(){{switchWidthHeight('{tabname}')}}", inputs=None, outputs=None, show_progress=False)

                            if opts.dimensions_and_batch_together:
                                with gr.Column(elem_id=f"{tabname}_column_batch"):
                                    batch_count, batch_size = batch_sliders(tabname)

                    elif category == "cfg":
                        cfg_row = gr.Row(elem_id=f"{tabname}_cfg_row", equal_height=False)

                    elif category == "accordions":
                        with gr.Row(elem_id=f"{tabname}_accordions", elem_classes="accordions", equal_height=False):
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

                with cfg_row:
                    cfg_scale = gr.Slider(minimum=0.0, maximum=30.0, step=0.1, label='CFG Scale', value=7.0, min_width=210, elem_id=f"{tabname}_cfg_scale")
                    family_controls.render_guidance(runner)

                tab.extra_extensions_choices = _create_extra_extensions_ui(tabname)

            output_panel = ui_common.create_output_panel(tabname, _tab_outdir(tabname), toprow, send_to=('txt2img', 'img2img', 'inpaint', 'extras', '3d') if tabname == 'video' else False)
            output_panel.generation_info_button.click(fn=selected_media(tabname), _js="function(x, y){ return [x, selected_gallery_index()] }", inputs=[output_panel.generation_info, output_panel.infotext],
                                                      outputs=[output_panel.video, output_panel.audio], show_progress=False, trigger_mode="always_last")
            output_panel.save.click(
                fn=call_queue.wrap_gradio_call_no_job(lambda js_data, _a, _b, idx, t=tabname: save_media(t, js_data, False, idx)),
                _js="(x, y, z, w) => [x, y, z, selected_gallery_index()]",
                inputs=[output_panel.generation_info, output_panel.infotext, output_panel.infotext, output_panel.infotext],
                outputs=[output_panel.download_files, output_panel.html_log],
                show_progress=False,
            )
            output_panel.save_zip.click(
                fn=call_queue.wrap_gradio_call_no_job(lambda js_data, _a, _b, idx, t=tabname: save_media(t, js_data, True, idx)),
                _js="(x, y, z, w) => [x, y, z, selected_gallery_index()]",
                inputs=[output_panel.generation_info, output_panel.infotext, output_panel.infotext, output_panel.infotext],
                outputs=[output_panel.download_files, output_panel.html_log],
                show_progress=False,
            )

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
            tab.outputs = [output_panel.gallery, output_panel.video, output_panel.audio, output_panel.download_files, output_panel.generation_info, output_panel.infotext, output_panel.html_log]

            generate_args = dict(
                fn=wrap_gradio_gpu_call(GENERATE[tabname], extra_outputs=[None, hidden(), hidden(), hidden(), '', '']),
                _js=f"submit_{tabname}",
                inputs=tab.inputs,
                outputs=tab.outputs,
                show_progress=False,
                trigger_mode="multiple",
            )

            tab.submit_events = [
                toprow.prompt.submit(**generate_args),
                toprow.submit.click(**generate_args),
            ]

            restore_event = toprow.restore_progress_button.click(
                fn=restore_progress,
                _js=f"restoreProgress{tabname.capitalize()}",
                inputs=[dummy_component],
                outputs=tab.outputs,
                show_progress=False,
            )

            # Register inside the tab so Blocks.render() remaps each .then() with its parent.
            # Read the current selection after the job without rewriting the model dropdowns.
            def refresh_banner():
                return model_banner_update(tabname)

            for event in (*tab.submit_events, restore_event):
                event.then(fn=refresh_banner, inputs=[], outputs=[model_banner], show_progress=False)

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
            user_presets.bind_script_tab(
                tabname, runner,
                prompt=toprow.prompt, negative_prompt=toprow.negative_prompt,
                width=width, height=height, cfg_scale=cfg_scale, batch_size=batch_size,
            )

            steps = runner.script('Sampler').steps
            toprow.ui_styles.dropdown.change(fn=ui.update_token_counter, inputs=[toprow.prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.token_counter], queue=False, show_progress="hidden")
            toprow.ui_styles.dropdown.change(fn=ui.update_negative_prompt_token_counter, inputs=[toprow.negative_prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.negative_token_counter], queue=False, show_progress="hidden")
            toprow.token_button.click(fn=ui.update_token_counter, inputs=[toprow.prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.token_counter], queue=False, show_progress="hidden")
            toprow.negative_token_button.click(fn=ui.update_negative_prompt_token_counter, inputs=[toprow.negative_prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.negative_token_counter], queue=False, show_progress="hidden")

        extra_networks_ui = ui_extra_networks.create_ui(interface, [generation_tab], tabname, lazy=True)
        ui_extra_networks.setup_ui(extra_networks_ui, output_panel.gallery)

        extra_tabs.__exit__()

    scripts.scripts_current = None
    tab.interface = interface
    tabs[tabname] = tab
    return interface


def refusal(tabname, p):
    """Why the tab does not run p, before it loads or samples anything: a model of another kind, or what the API refuses."""

    # the checkpoint process_images loads, which need not be the loaded one
    info, family, _ = family_controls.effective(p.override_settings)
    kind = family.kind if family is not None else 'image'
    if kind not in family_controls.TAB_KINDS[tabname]:
        name = getattr(info, 'name_for_extra', None) or getattr(info, 'title', 'the checkpoint')
        elsewhere = 'the Video tab' if kind in family_controls.VIDEO_KINDS else 'the Audio tab' if kind == 'audio' else parameters_copypaste.tab_labels.get('txt2img', 'txt2img')
        return (f"The {LABELS[tabname]} tab makes {'video' if tabname == 'video' else 'audio'}, and {name} makes {MAKES.get(kind, kind)}: "
                f"load {'a video' if tabname == 'video' else 'an audio'} model in the checkpoint list, or generate with this one in {elsewhere}")
    # the Variant of the tab, which setup only puts in p when it is one of the family
    script = tabs[tabname].runner.script('Family')
    given = family_controls.values(script.family, p.script_args[script.args_from:script.args_to]).get('variant')
    variants = list(family.variants or {})
    if given not in (None, 'None'):
        message = family_controls.variant_error(given, info, family)
        if message is not None:
            return message
    chosen = given if given in variants else family_controls.detect_variant(family, getattr(info, 'filename', None))
    if tabname != 'video' and 'references' not in family_controls.TAB_SECTIONS[tabname] and family_ui.takes_references(family, chosen):
        what = f"the {chosen} variant of {family_controls.label(family)}" if chosen in variants else family_controls.label(family)
        return (f"The {LABELS[tabname]} tab has no reference images, and {what} takes them: " + ('pick another Variant or ' if len(variants) > 1 else '')
                + f"generate in {parameters_copypaste.tab_labels.get('txt2img', 'txt2img')}, which has them")
    return family_controls.request_error(types.SimpleNamespace(override_settings=p.override_settings, batch_size=p.batch_size, n_iter=p.n_iter, prompt=p.prompt, variant=None,
                                                               video_upscaler=p.video_upscaler))


def create_processing(tabname, request, *args):
    tab = tabs[tabname]
    base = dict(zip(tab.names, args))
    base['override_settings'] = create_override_settings_dict(base.get('override_settings'))

    p = processing.StableDiffusionProcessingTxt2Img(
        sd_model=shared.sd_model,
        outpath_samples=opts.outdir_samples or _tab_outdir(tabname),
        outpath_grids=opts.outdir_grids or opts.outdir_txt2img_grids,
        **base,
    )
    p.scripts = tab.runner
    p.script_args = args[len(tab.names):]
    p.own_media = True

    p.user = request.username

    if shared.opts.enable_console_prompts:
        print(f"\n{tabname}: {p.prompt}", file=shared.progress_print_out)

    return p


def generate_function(tabname, id_task: str, request: gr.Request, *args):
    p = create_processing(tabname, request, *args)

    with closing(p):
        message = refusal(tabname, p)
        if message is not None:
            return None, hidden(), hidden(), hidden(), '', '', f"<div class='error'>{html.escape(message)}</div>"

        processed = tabs[tabname].runner.run(p, *p.script_args)

        if processed is None:
            processed = processing.process_images(p)

    shared.total_tqdm.clear()

    generation_info_js = processed.js()
    if opts.samples_log_stdout:
        print(generation_info_js)

    # the files of this generation, not the last one of every tab as media.recall
    found = [(x.kind, x.path) for x in processed.media or [] if x.path is not None]
    latest[tabname] = (processed.job_timestamp, found)

    if opts.do_not_show_images:
        processed.images = []
        return ([], hidden(), hidden(), hidden(), generation_info_js, ui_common.plaintext_to_html(processed.info),
                ui_common.plaintext_to_html(processed.comments, classname="comments"))

    return (processed.images + processed.extra_images, *players(found), media_files_update(found), generation_info_js, ui_common.plaintext_to_html(processed.info),
            ui_common.plaintext_to_html(processed.comments, classname="comments"))


def generate_video(id_task: str, request: gr.Request, *args):
    return main_thread.run_and_wait_result(generate_function, 'video', id_task, request, *args)


def generate_audio(id_task: str, request: gr.Request, *args):
    return main_thread.run_and_wait_result(generate_function, 'audio', id_task, request, *args)


GENERATE = {'video': generate_video, 'audio': generate_audio}
