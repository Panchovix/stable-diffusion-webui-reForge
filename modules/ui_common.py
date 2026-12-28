import csv
import dataclasses
import json
import html
import os
from contextlib import nullcontext

import gradio as gr

from modules import call_queue, model_dirs, shared, ui_tempdir, util
from modules.infotext_utils import image_from_url_text
import modules.images
from modules.ui_components import ToolButton
import modules.infotext_utils as parameters_copypaste

folder_symbol = '\U0001f4c2'  # 📂
refresh_symbol = '\U0001f504'  # 🔄
save_symbol = '\U0001f4be' # 💾
save_zip_symbol = '\U0001f5c3\ufe0f' # 🗃️
image_symbol = '\U0001f5bc\ufe0f' # 🖼️
painter_symbol = '\U0001f3a8\ufe0f' # 🎨️
measure_symbol = '\U0001f4d0' # 📐
movie_symbol = '\U0001f3ac' # 🎬
paste_symbol = '\u2199\ufe0f' # ↙️
sparkle_symbol = '\u2728' # ✨
cube_symbol = '\U0001f4e6' # 📦


def update_generation_info(generation_info, html_info, img_index):
    try:
        generation_info = json.loads(generation_info)
        if img_index == -1:
            img_index = 0
        if img_index < 0 or img_index >= len(generation_info["infotexts"]):
            return html_info, gr.update()
        return plaintext_to_html(generation_info["infotexts"][img_index]), gr.update()
    except Exception:
        pass
    # if the json parse or anything else fails, just return the old html_info
    return html_info, gr.update()


def plaintext_to_html(text, classname=None):
    content = "<br>\n".join(html.escape(x) for x in text.split('\n'))

    return f"<p class='{classname}'>{content}</p>" if classname else f"<p>{content}</p>"


def update_logfile(logfile_path, fields):
    """Update a logfile from old format to new format to maintain CSV integrity."""
    with open(logfile_path, "r", encoding="utf8", newline="") as file:
        reader = csv.reader(file)
        rows = list(reader)

    # blank file: leave it as is
    if not rows:
        return

    # file is already synced, do nothing
    if len(rows[0]) == len(fields):
        return

    rows[0] = fields

    # append new fields to each row as empty values
    for row in rows[1:]:
        while len(row) < len(fields):
            row.append("")

    with open(logfile_path, "w", encoding="utf8", newline="") as file:
        writer = csv.writer(file)
        writer.writerows(rows)


def save_files(js_data, images, do_make_zip, index):
    filenames = []
    fullfns = []
    parsed_infotexts = []

    # quick dictionary to class object conversion. Its necessary due apply_filename_pattern requiring it
    class MyObject:
        def __init__(self, d=None):
            if d is not None:
                for key, value in d.items():
                    setattr(self, key, value)

    data = json.loads(js_data)
    p = MyObject(data)

    path = shared.opts.outdir_save
    save_to_dirs = shared.opts.use_save_to_dirs_for_ui
    extension: str = shared.opts.samples_format
    start_index = 0

    if index > -1 and shared.opts.save_selected_only and (index >= data["index_of_first_image"]):  # ensures we are looking at a specific non-grid picture, and we have save_selected_only
        images = [images[index]]
        start_index = index

    path = model_dirs.validate_output_dir(path, label="saved outputs", create=True).normalized

    fields = [
        "prompt",
        "seed",
        "width",
        "height",
        "sampler",
        "cfgs",
        "steps",
        "filename",
        "negative_prompt",
        "sd_model_name",
        "sd_model_hash",
    ]
    logfile_path = os.path.join(path, "log.csv")

    # NOTE: ensure csv integrity when fields are added by
    # updating headers and padding with delimiters where needed
    if shared.opts.save_write_log_csv and os.path.exists(logfile_path):
        update_logfile(logfile_path, fields)

    with (open(logfile_path, "a", encoding="utf8", newline='') if shared.opts.save_write_log_csv else nullcontext()) as file:
        if file:
            at_start = file.tell() == 0
            writer = csv.writer(file)
            if at_start:
                writer.writerow(fields)

        for image_index, filedata in enumerate(images, start_index):
            image = image_from_url_text(filedata)

            is_grid = image_index < p.index_of_first_image

            p.batch_index = image_index-1

            parameters = parameters_copypaste.parse_generation_parameters(data["infotexts"][image_index], [])
            parsed_infotexts.append(parameters)
            fullfn, txt_fullfn = modules.images.save_image(image, path, "", seed=parameters['Seed'], prompt=parameters['Prompt'], extension=extension, info=p.infotexts[image_index], grid=is_grid, p=p, save_to_dirs=save_to_dirs)

            filename = os.path.relpath(fullfn, path)
            filenames.append(filename)
            fullfns.append(fullfn)
            if txt_fullfn:
                filenames.append(os.path.basename(txt_fullfn))
                fullfns.append(txt_fullfn)

        if file:
            writer.writerow([parsed_infotexts[0]['Prompt'], parsed_infotexts[0]['Seed'], data["width"], data["height"], data["sampler_name"], data["cfg_scale"], data["steps"], filenames[0], parsed_infotexts[0]['Negative prompt'], data["sd_model_name"], data["sd_model_hash"]])

    # Make Zip
    if do_make_zip:
        p.all_seeds = [parameters['Seed'] for parameters in parsed_infotexts]
        namegen = modules.images.FilenameGenerator(p, parsed_infotexts[0]['Seed'], parsed_infotexts[0]['Prompt'], image, True)
        zip_filename = namegen.apply(shared.opts.grid_zip_filename_pattern or "[datetime]_[[model_name]]_[seed]-[seed_last]")
        zip_filepath = os.path.join(path, f"{zip_filename}.zip")

        from zipfile import ZipFile
        with ZipFile(zip_filepath, "w") as zip_file:
            for i in range(len(fullfns)):
                with open(fullfns[i], mode="rb") as f:
                    zip_file.writestr(filenames[i], f.read())
        fullfns.insert(0, zip_filepath)

    return gr.update(value=fullfns, visible=True), plaintext_to_html(f"Saved: {filenames[0]}")


def video_player(path):
    # Gradio may remux or transcode MKV to a browser-compatible MP4. Only the
    # separate file list can reliably offer the original container for download.
    preview = path is not None and os.path.splitext(path)[1].lower() == ".mkv"
    return gr.update(value=path, visible=path is not None, label="Video preview" if preview else "Video",
                     buttons=[] if preview else ["download"])


def media_outputs(generation_info, *, include_downloads=False):
    from modules_forge import media
    try:
        info = json.loads(generation_info)
    except Exception:
        info = {}
    found = media.recall(info.get("job_timestamp"), info.get("infotexts"))
    video = next((path for kind, path in found if kind != "audio"), None)
    audio = next((path for kind, path in found if kind == "audio"), None)
    players = video_player(video), gr.update(value=audio, visible=audio is not None)
    if not include_downloads:
        return players
    originals = [path for _, path in found if os.path.splitext(path)[1].lower() == ".mkv"]
    return *players, gr.update(value=originals or None, visible=bool(originals))


@dataclasses.dataclass
class OutputPanel:
    gallery = None
    generation_info = None
    infotext = None
    html_log = None
    button_upscale = None
    video = None
    audio = None
    download_files = None
    save = None
    save_zip = None
    media_args = None
    generation_info_button = None


def create_output_panel(tabname, outdir, toprow=None, send_to=True):
    res = OutputPanel()
    is_media_tab = tabname in modules.scripts.MEDIA_TABS

    def open_folder(f, images=None, index=None):
        if shared.cmd_opts.hide_ui_dir_config:
            return

        try:
            if 'Sub' in shared.opts.open_dir_button_choice:
                image = images[index]
                # Gradio 4 gallery items are (image, caption), the image opened from the file it was saved to
                name = image[0].filename if isinstance(image, (tuple, list)) else image["name"]
                image_dir = os.path.split(name.rsplit('?', 1)[0])[0]
                if 'temp' in shared.opts.open_dir_button_choice or not ui_tempdir.is_gradio_temp_path(image_dir):
                    f = image_dir
        except Exception:
            pass

        util.open_folder(f)

    with gr.Column(elem_id=f"{tabname}_results"):
        if toprow:
            toprow.create_inline_toprow_image()

        with gr.Column(variant='panel', elem_id=f"{tabname}_results_panel"):
            with gr.Group(elem_id=f"{tabname}_gallery_container"):
                res.gallery = gr.Gallery(label='Output', show_label=False, elem_id=f"{tabname}_gallery", columns=4, preview=True, height=shared.opts.gallery_height or None, interactive=False, type="pil", buttons=["download", "fullscreen"])
            if tabname != "extras":
                res.video = gr.Video(label='Video', interactive=False, visible=False, autoplay=shared.opts.video_player_auto,
                                     loop=shared.opts.video_player_loop, elem_id=f"{tabname}_video", buttons=["download"])
                res.audio = gr.Audio(label='Audio', interactive=False, visible=False, elem_id=f"{tabname}_audio", buttons=["download"])

            with gr.Row(elem_id=f"image_buttons_{tabname}", elem_classes="image-buttons"):
                open_folder_button = ToolButton(folder_symbol, elem_id=f'{tabname}_open_folder', visible=not shared.cmd_opts.hide_ui_dir_config, tooltip="Open images output directory.")

                if tabname != "extras":
                    save_tip = f"Save the media file to a dedicated directory ({shared.opts.outdir_save})." if is_media_tab else f"Save the image to a dedicated directory ({shared.opts.outdir_save})."
                    zip_tip = f"Save zip archive with media files to a dedicated directory ({shared.opts.outdir_save})." if is_media_tab else f"Save zip archive with images to a dedicated directory ({shared.opts.outdir_save})"
                    save = ToolButton(save_symbol, elem_id=f'save_{tabname}', tooltip=save_tip)
                    save_zip = ToolButton(save_zip_symbol, elem_id=f'save_zip_{tabname}', tooltip=zip_tip)
                    res.save = save
                    res.save_zip = save_zip

                if send_to is True:
                    send_targets = ('img2img', 'inpaint', 'extras', '3d')
                    if tabname == "img2img" and shared.opts.allow_i2i_send_info:
                        send_targets = ('txt2img', *send_targets)
                elif send_to:
                    send_targets = tuple(send_to)
                else:
                    send_targets = ()

                button_specs = {
                    'txt2img': (paste_symbol, "Send generation parameters to txt2media tab."),
                    'img2img': (image_symbol, "Send image and generation parameters to img2img tab."),
                    'inpaint': (painter_symbol, "Send image and generation parameters to img2img inpaint tab."),
                    'extras': (measure_symbol, "Send image and generation parameters to extras tab."),
                    '3d': (cube_symbol, "Send image to 3D tab."),
                }
                buttons = {
                    target: ToolButton(button_specs[target][0], elem_id=f'{tabname}_send_to_{target}', tooltip=button_specs[target][1])
                    for target in send_targets if target in button_specs
                }

                if tabname == 'txt2img':
                    res.button_upscale = ToolButton(sparkle_symbol, elem_id=f'{tabname}_upscale', tooltip="Create an upscaled version of the current image using hires fix settings.")

            open_folder_button.click(
                fn=lambda images, index: open_folder(shared.opts.outdir_samples or outdir, images, index),
                _js="(y, w) => [y, selected_gallery_index()]",
                inputs=[
                    res.gallery,
                    open_folder_button,  # placeholder for index
                ],
                outputs=[],
            )

            if tabname != "extras":
                download_files = gr.File(None, file_count="multiple", interactive=False, show_label=False, visible=False, elem_id=f'download_files_{tabname}')
                res.download_files = download_files

                with gr.Group():
                    res.infotext = gr.HTML(elem_id=f'html_info_{tabname}', elem_classes="infotext")
                    res.html_log = gr.HTML(elem_id=f'html_log_{tabname}', elem_classes="html-log")

                    res.generation_info = gr.Textbox(visible=False, elem_id=f'generation_info_{tabname}')
                    res.media_args = dict(fn=lambda info: media_outputs(info, include_downloads=True), inputs=[res.generation_info],
                                          outputs=[res.video, res.audio, download_files], show_progress=False)
                    if tabname in ('txt2img', 'img2img', *modules.scripts.MEDIA_TABS):
                        generation_info_button = res.generation_info_button = gr.Button(visible=False, elem_id=f"{tabname}_generation_info_button")
                        generation_info_button.click(
                            fn=update_generation_info,
                            trigger_mode="always_last",
                            _js="function(x, y, z){ return [x, y, selected_gallery_index()] }",
                            inputs=[res.generation_info, res.infotext, res.infotext],
                            outputs=[res.infotext, res.infotext],
                            show_progress=False,
                        )

                    if not is_media_tab:
                        save.click(
                            fn=call_queue.wrap_gradio_call_no_job(save_files),
                            _js="(x, y, z, w) => [x, y, false, selected_gallery_index()]",
                            inputs=[
                                res.generation_info,
                                res.gallery,
                                res.infotext,
                                res.infotext,
                            ],
                            outputs=[
                                download_files,
                                res.html_log,
                            ],
                            show_progress=False,
                        )

                        save_zip.click(
                            fn=call_queue.wrap_gradio_call_no_job(save_files),
                            _js="(x, y, z, w) => [x, y, true, selected_gallery_index()]",
                            inputs=[
                                res.generation_info,
                                res.gallery,
                                res.infotext,
                                res.infotext,
                            ],
                            outputs=[
                                download_files,
                                res.html_log,
                            ]
                        )

            else:
                res.generation_info = gr.HTML(elem_id=f'html_info_x_{tabname}')
                res.infotext = gr.HTML(elem_id=f'html_info_{tabname}', elem_classes="infotext")
                res.html_log = gr.HTML(elem_id=f'html_log_{tabname}')

            paste_field_names = []
            if tabname == "txt2img":
                paste_field_names = modules.scripts.scripts_txt2img.paste_field_names
            elif tabname == "img2img":
                paste_field_names = modules.scripts.scripts_img2img.paste_field_names
            elif tabname == "video":
                paste_field_names = list(modules.scripts.scripts_video.paste_field_names)

            image_source = tabname == "txt2img" or (tabname == "img2img" and shared.opts.allow_i2i_send_info)
            source_tabname = tabname if image_source or tabname == "video" else None
            gallery_info = res.generation_info if image_source and shared.opts.send_image_info_not_ui else None
            for paste_tabname, paste_button in buttons.items():
                target_field_names = list(paste_field_names)
                if image_source and shared.opts.send_cfg:
                    target_field_names.append("CFG scale")
                if image_source and getattr(shared.opts, "send_sampling_params", True):
                    target_field_names.extend(["Sampler", "Schedule type", "Variant", "Shift"])
                if tabname == "video":
                    extra_names = ["CFG scale", "Sampler", "Schedule type", "Variant", "Shift"]
                    if paste_tabname == "txt2img":
                        extra_names += ["Size-1", "Size-2", "Frames", "FPS"]
                    target_field_names.extend(extra_names)
                target_field_names = list(dict.fromkeys(target_field_names))
                parameters_copypaste.register_paste_params_button(parameters_copypaste.ParamBinding(
                    paste_button=paste_button,
                    tabname=paste_tabname,
                    source_tabname=source_tabname,
                    source_image_component=res.gallery if paste_tabname != "txt2img" or gallery_info is not None else None,
                    paste_field_names=target_field_names,
                    generation_info=gallery_info,
                ))

    return res


def create_refresh_button(refresh_component, refresh_method, refreshed_args, elem_id):
    refresh_components = refresh_component if isinstance(refresh_component, list) else [refresh_component]

    label = None
    for comp in refresh_components:
        label = getattr(comp, 'label', None)
        if label is not None:
            break

    def refresh():
        refresh_method()
        args = refreshed_args() if callable(refreshed_args) else refreshed_args

        for k, v in args.items():
            for comp in refresh_components:
                setattr(comp, k, v)

        return [gr.update(**(args or {})) for _ in refresh_components] if len(refresh_components) > 1 else gr.update(**(args or {}))

    refresh_button = ToolButton(value=refresh_symbol, elem_id=elem_id, tooltip=f"{label}: refresh" if label else "Refresh")
    refresh_button.click(
        fn=refresh,
        inputs=[],
        outputs=refresh_components
    )
    return refresh_button


def setup_dialog(button_show, dialog, *, button_close=None):
    """Sets up the UI so that the dialog (gr.Box) is invisible, and is only shown when buttons_show is clicked, in a fullscreen modal window."""

    dialog.visible = False

    button_show.click(
        fn=lambda: gr.update(visible=True),
        inputs=[],
        outputs=[dialog],
    ).then(fn=None, _js="function(){ popupId('" + dialog.elem_id + "'); }")

    if button_close:
        button_close.click(fn=None, _js="closePopup")

