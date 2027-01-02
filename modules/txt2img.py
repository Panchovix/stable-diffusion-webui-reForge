import json
from contextlib import closing

import modules.scripts
from modules import processing, infotext_utils, seed_utils
from modules.infotext_utils import create_override_settings_dict, parse_generation_parameters
from modules.shared import opts
import modules.shared as shared
from modules.ui import plaintext_to_html
from PIL import Image
import gradio as gr
from modules_forge import main_thread


def txt2img_create_processing(id_task: str, request: gr.Request, prompt: str, negative_prompt: str, prompt_styles, n_iter: int, batch_size: int, cfg_scale: float, height: int, width: int, enable_hr: bool, denoising_strength: float, hr_scale: float, hr_upscaler: str, hr_second_pass_steps: int, hr_resize_x: int, hr_resize_y: int, hr_checkpoint_name: str, hr_sampler_name: str, hr_scheduler: str, hr_prompt: str, hr_negative_prompt, hr_cfg: float, hr_shift: float = 0.0, hr_mu_by_resolution: str = "Use same", hr_ztsnr: str = "Use same", override_settings_texts=None, *args, force_enable_hr=False):
    override_settings = create_override_settings_dict(override_settings_texts)

    if force_enable_hr:
        enable_hr = True

    p = processing.StableDiffusionProcessingTxt2Img(
        sd_model=shared.sd_model,
        outpath_samples=opts.outdir_samples or opts.outdir_txt2img_samples,
        outpath_grids=opts.outdir_grids or opts.outdir_txt2img_grids,
        prompt=prompt,
        styles=prompt_styles,
        negative_prompt=negative_prompt,
        batch_size=batch_size,
        n_iter=n_iter,
        cfg_scale=cfg_scale,
        width=width,
        height=height,
        enable_hr=enable_hr,
        denoising_strength=denoising_strength,
        hr_scale=hr_scale,
        hr_upscaler=hr_upscaler,
        hr_second_pass_steps=hr_second_pass_steps,
        hr_resize_x=hr_resize_x,
        hr_resize_y=hr_resize_y,
        hr_checkpoint_name=None if hr_checkpoint_name == 'Use same checkpoint' else hr_checkpoint_name,
        hr_sampler_name=None if hr_sampler_name == 'Use same sampler' else hr_sampler_name,
        hr_scheduler=None if hr_scheduler == 'Use same scheduler' else hr_scheduler,
        hr_prompt=hr_prompt,
        hr_cfg=hr_cfg,
        hr_shift=float(hr_shift) if hr_shift is not None and float(hr_shift) > 0 else None,
        hr_mu_by_resolution=hr_mu_by_resolution if isinstance(hr_mu_by_resolution, bool) else {"Enabled": True, "Disabled": False}.get(hr_mu_by_resolution, None),
        hr_ztsnr=hr_ztsnr if isinstance(hr_ztsnr, bool) else {"Enabled": True, "Disabled": False}.get(hr_ztsnr, None),
        hr_negative_prompt=hr_negative_prompt,
        override_settings=override_settings,
    )

    p.scripts = modules.scripts.scripts_txt2img
    p.script_args = args

    p.user = request.username

    if shared.opts.enable_console_prompts:
        print(f"\ntxt2img: {prompt}", file=shared.progress_print_out)

    return p


def _preserve_gallery_item(item):
    if isinstance(item, (tuple, list)):
        raw_src = item[0]
        caption = item[1] if len(item) > 1 else None
    else:
        raw_src = item
        caption = None
    pil_img = raw_src if isinstance(raw_src, Image.Image) else infotext_utils.image_from_url_text(raw_src)
    if pil_img is None:
        return item
    src_name = (
        getattr(raw_src, "already_saved_as", None)
        or getattr(raw_src, "filename", None)
        or getattr(pil_img, "already_saved_as", None)
        or getattr(pil_img, "filename", None)
        or (raw_src.get("name") if isinstance(raw_src, dict) else None)
    )
    kept = pil_img.copy()
    if src_name:
        kept.already_saved_as = src_name.rsplit('?', 1)[0]
    return (kept, caption) if isinstance(item, tuple) and len(item) == 2 and caption is not None else kept


def _gallery_sample_values(infotexts, values, label, default, first_sample=0):
    sample_count = len(infotexts) - first_sample
    if len(values) != sample_count:
        values = [None] * sample_count
    values = [None] * first_sample + list(values)
    for i, infotext in enumerate(infotexts):
        if values[i] is not None:
            continue
        if not infotext:
            values[i] = default
            continue
        value = parse_generation_parameters(infotext, [], extract_styles=False).get(label, default)
        try:
            values[i] = type(default)(value)
        except (TypeError, ValueError):
            values[i] = default
    return values


def txt2img_upscale_function(id_task: str, request: gr.Request, gallery, gallery_index, generation_info, *args):
    if isinstance(gallery_index, str):
        gallery_index = int(gallery_index)
    assert len(gallery) > 0, 'No image to upscale'

    geninfo = json.loads(generation_info)
    first_image_index = geninfo.get("index_of_first_image", 0)
    if gallery_index < 0:
        gallery_index = first_image_index if 0 <= first_image_index < len(gallery) else 0
    assert 0 <= gallery_index < len(gallery), f'Bad image index: {gallery_index}'

    infotexts = geninfo.get("infotexts") or []
    if gallery_index < first_image_index or (
        len(gallery) > 1 and (gallery_index >= len(infotexts) or infotexts[gallery_index] is None)
    ):
        return gallery, generation_info, plaintext_to_html("Unable to upscale grid or control images."), ""

    p = txt2img_create_processing(id_task, request, *args, force_enable_hr=True)
    if shared.opts.txt2img_upscale_single_batch:
        p.batch_size = 1
        p.n_iter = 1
    # txt2img_upscale attribute that signifies this is called by txt2img_upscale
    p.txt2img_upscale = True

    image_info = gallery[gallery_index] if 0 <= gallery_index < len(gallery) else gallery[0]
    p.firstpass_image = infotext_utils.image_from_url_text(image_info)
    orig_width, orig_height = p.width, p.height
    p.width = p.firstpass_image.width
    p.height = p.firstpass_image.height

    infotext_entry = infotexts[gallery_index] if gallery_index < len(infotexts) else None
    parameters = parse_generation_parameters(infotext_entry or "", [], extract_styles=False)
    if shared.opts.txt2img_upscale_same_seed:
        seed_utils.set_seed(p, seed_utils.seed_for_display(parameters))
        seed_utils.set_seed(p, seed_utils.seed_for_display(parameters, variation=True), variation=True)
    if "Original Size" in parameters or (p.width, p.height) != (orig_width, orig_height):
        p.extra_generation_params["Original Size"] = parameters.get("Original Size", f"{orig_width}x{orig_height}")

    p.override_settings['save_images_before_highres_fix'] = False

    with closing(p):
        processed = modules.scripts.scripts_txt2img.run(p, *p.script_args)

        standard_processing = processed is None
        if standard_processing:
            p.do_not_save_grid = True
            processed = processing.process_images(p)

    shared.total_tqdm.clear()
    html_info = plaintext_to_html(processed.info)
    html_comments = plaintext_to_html(processed.comments, classname="comments")

    if not processed.images:
        return gallery, generation_info, html_info, html_comments

    insert = shared.opts.hires_button_gallery_inset
    new_gallery = [
        _preserve_gallery_item(item) if insert or i != gallery_index else item
        for i, item in enumerate(gallery)
    ]
    position = slice(gallery_index + int(insert), gallery_index + 1)
    new_gallery[position] = processed.images

    new_infotexts = list(infotexts)
    new_infotexts.extend([None] * (gallery_index + 1 - len(new_infotexts)))
    source_infotexts = new_infotexts[first_image_index:len(gallery)]
    output_infotexts = list(getattr(processed, "infotexts", None) or [])[:len(processed.images)]
    output_infotexts.extend([None] * (len(processed.images) - len(output_infotexts)))
    new_infotexts[position] = output_infotexts
    geninfo["infotexts"] = new_infotexts

    sample_position = slice(position.start - first_image_index, position.stop - first_image_index)
    output_first_sample = min(max(0, getattr(processed, "index_of_first_image", 0) or 0), len(output_infotexts))
    for key, field, label, default in (
        ("all_prompts", "prompt", "Prompt", ""),
        ("all_negative_prompts", "negative_prompt", "Negative prompt", ""),
        ("all_seeds", "seed", "Seed", -1),
        ("all_subseeds", "subseed", "Variation seed", -1),
    ):
        values = _gallery_sample_values(source_infotexts, geninfo.get(key) or [], label, default)
        output_values = getattr(processed, key, None) or []
        if standard_processing and (shared.state.interrupted or shared.state.stopping_generation):
            output_values = output_values[:len(output_infotexts) - output_first_sample]
        output_values = _gallery_sample_values(
            output_infotexts, output_values, label, default, output_first_sample,
        )
        values[sample_position] = output_values
        geninfo[key] = values
        geninfo[field] = values[0]

    return new_gallery, json.dumps(geninfo), html_info, html_comments


def txt2img_function(id_task: str, request: gr.Request, *args):
    p = txt2img_create_processing(id_task, request, *args)

    with closing(p):
        processed = modules.scripts.scripts_txt2img.run(p, *p.script_args)

        if processed is None:
            processed = processing.process_images(p)

    shared.total_tqdm.clear()

    generation_info_js = processed.js()
    if opts.samples_log_stdout:
        print(generation_info_js)

    if opts.do_not_show_images:
        processed.images = []

    return processed.images + processed.extra_images, generation_info_js, plaintext_to_html(processed.info), plaintext_to_html(processed.comments, classname="comments")


def txt2img_upscale(id_task: str, request: gr.Request, gallery, gallery_index, generation_info, *args):
    return main_thread.run_and_wait_result(txt2img_upscale_function, id_task, request, gallery, gallery_index, generation_info, *args)


def txt2img(id_task: str, request: gr.Request, *args):
    return main_thread.run_and_wait_result(txt2img_function, id_task, request, *args)
