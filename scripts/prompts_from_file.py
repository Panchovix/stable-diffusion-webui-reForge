import copy
import os
import random
import shlex

import modules.scripts as scripts
import gradio as gr

from modules import sd_samplers, sd_schedulers, errors, sd_models, sd_vae, shared
from modules.processing import Processed, StableDiffusionProcessingTxt2Img, process_images
from modules.seed_utils import parse_seed, set_seed
from modules.shared import state


def process_model_tag(tag):
    info = sd_models.get_closet_checkpoint_match(tag)
    assert info is not None, f'Unknown checkpoint: {tag}'
    return info.name


def process_vae_tag(tag):
    raw = str(tag).strip()
    assert raw, 'Empty VAE name'
    low = raw.lower()
    if low in ("automatic", "auto"):
        return "Automatic"
    if low == "none":
        return "None"
    vaes = sd_vae.vae_dict
    if raw in vaes:
        return raw
    for name in vaes:
        base = os.path.basename(name)
        if low in (name.lower(), base.lower(), os.path.splitext(name)[0].lower(), os.path.splitext(base)[0].lower()):
            return name
    if sd_vae.find_vae(raw) is not None:
        return raw
    raise AssertionError(f'Unknown VAE: {tag}')


def process_string_tag(tag):
    return tag


def process_int_tag(tag):
    return int(tag)


def process_float_tag(tag):
    return float(tag)


def process_boolean_tag(tag):
    val = str(tag).strip().lower()
    if val in ("true", "1", "yes", "on"):
        return True
    if val in ("false", "0", "no", "off"):
        return False
    raise AssertionError(f'Invalid boolean value: {tag}')


def process_styles_tag(tag):
    return [s.strip() for s in tag.split(",") if s.strip()]


def process_sampler_tag(tag):
    sampler_name = sd_samplers.samplers_map.get(tag.strip().lower(), None)
    assert sampler_name is not None, f'Unknown sampler: {tag}'
    return sampler_name


def process_hr_sampler_tag(tag):
    if tag.strip().lower() == "use same sampler":
        return None
    return process_sampler_tag(tag)


def process_scheduler_tag(tag):
    key = tag.strip().lower()
    for sched in sd_schedulers.schedulers:
        candidates = [sched.label, sched.name, *(sched.aliases or [])]
        if any(c.lower() == key for c in candidates if c):
            return sched.label
    for k, sched in sd_schedulers.schedulers_map.items():
        if k.lower() == key:
            return sched.label
    raise AssertionError(f'Unknown scheduler: {tag}')


def process_hr_scheduler_tag(tag):
    if tag.strip().lower() == "use same scheduler":
        return None
    return process_scheduler_tag(tag)


TAG_ALIASES = {
    "hires_fix": "enable_hr",
    "upscaler": "hr_upscaler",
    "hires_steps": "hr_second_pass_steps",
    "upscale_by": "hr_scale",
    "resize_width_to": "hr_resize_x",
    "resize_height_to": "hr_resize_y",
    "hires_cfg_scale": "hr_cfg",
    "schedule_type": "scheduler",
    "hr_schedule_type": "hr_scheduler",
}


prompt_tags = {
    "sd_model": process_model_tag,
    "sd_vae": process_vae_tag,
    "outpath_samples": process_string_tag,
    "outpath_grids": process_string_tag,
    "prompt_for_display": process_string_tag,
    "prompt": process_string_tag,
    "negative_prompt": process_string_tag,
    "styles": process_styles_tag,
    "seed": parse_seed,
    "subseed_strength": process_float_tag,
    "subseed": parse_seed,
    "seed_resize_from_h": process_int_tag,
    "seed_resize_from_w": process_int_tag,
    "sampler_index": process_int_tag,
    "sampler_name": process_sampler_tag,
    "scheduler": process_scheduler_tag,
    "schedule_type": process_scheduler_tag,
    "batch_size": process_int_tag,
    "n_iter": process_int_tag,
    "steps": process_int_tag,
    "cfg_scale": process_float_tag,
    "shift": process_float_tag,
    "width": process_int_tag,
    "height": process_int_tag,
    "restore_faces": process_boolean_tag,
    "tiling": process_boolean_tag,
    "do_not_save_samples": process_boolean_tag,
    "do_not_save_grid": process_boolean_tag,
    "enable_hr": process_boolean_tag,
    "hires_fix": process_boolean_tag,
    "hr_upscaler": process_string_tag,
    "upscaler": process_string_tag,
    "hr_second_pass_steps": process_int_tag,
    "hires_steps": process_int_tag,
    "denoising_strength": process_float_tag,
    "hr_scale": process_float_tag,
    "upscale_by": process_float_tag,
    "hr_resize_x": process_int_tag,
    "resize_width_to": process_int_tag,
    "hr_resize_y": process_int_tag,
    "resize_height_to": process_int_tag,
    "hr_cfg": process_float_tag,
    "hires_cfg_scale": process_float_tag,
    "hr_shift": process_float_tag,
    "hr_sampler_name": process_hr_sampler_tag,
    "hr_scheduler": process_hr_scheduler_tag,
    "hr_schedule_type": process_hr_scheduler_tag,
    "hr_prompt": process_string_tag,
    "hr_negative_prompt": process_string_tag,
    "clip_skip": process_int_tag,
    "filename_pattern": process_string_tag,
}


def cmdargs(line):
    args = shlex.split(line)
    pos = 0
    res = {}

    while pos < len(args):
        arg = args[pos]

        assert arg.startswith("--"), f'must start with "--": {arg}'
        assert pos+1 < len(args), f'missing argument for command line option {arg}'

        tag = arg[2:]

        if tag in ("prompt", "negative_prompt", "hr_prompt", "hr_negative_prompt"):
            pos += 1
            prompt = args[pos]
            pos += 1
            while pos < len(args) and not args[pos].startswith("--"):
                prompt += " "
                prompt += args[pos]
                pos += 1
            res[tag] = prompt
            continue


        func = prompt_tags.get(tag, None)
        assert func, f'unknown commandline option: {arg}'

        target_key = TAG_ALIASES.get(tag, tag)
        if target_key in ("outpath_samples", "outpath_grids") and getattr(getattr(shared, "cmd_opts", None), "hide_ui_dir_config", False):
            raise ValueError(f"--{tag} is disabled when --hide-ui-dir-config is enabled")

        val = args[pos+1]
        res[target_key] = func(val)

        pos += 2

    return res


def load_prompt_file(file):
    if file is None:
        return None, gr.update(), gr.update(lines=7)
    else:
        lines = [x.strip() for x in file.decode('utf8', errors='ignore').split("\n")]
        return None, "\n".join(lines), gr.update(lines=7)


class Script(scripts.Script):
    def title(self):
        return "Prompts from file or textbox"

    def ui(self, is_img2img):
        checkbox_iterate = gr.Checkbox(label="Iterate seed every line", value=False, elem_id=self.elem_id("checkbox_iterate"))
        checkbox_iterate_batch = gr.Checkbox(label="Use same random seed for all lines", value=False, elem_id=self.elem_id("checkbox_iterate_batch"))
        prompt_position = gr.Radio(["start", "end"], label="Insert prompts at the", elem_id=self.elem_id("prompt_position"), value="start")

        prompt_txt = gr.Textbox(label="List of prompt inputs", lines=1, elem_id=self.elem_id("prompt_txt"))
        file = gr.File(label="Upload prompt inputs", type='binary', elem_id=self.elem_id("file"))

        file.change(fn=load_prompt_file, inputs=[file], outputs=[file, prompt_txt, prompt_txt], show_progress=False)

        # We start at one line. When the text changes, we jump to seven lines, or two lines if no \n.
        # We don't shrink back to 1, because that causes the control to ignore [enter], and it may
        # be unclear to the user that shift-enter is needed.
        prompt_txt.change(lambda tb: gr.update(lines=7) if ("\n" in tb) else gr.update(lines=2), inputs=[prompt_txt], outputs=[prompt_txt], show_progress=False)
        return [checkbox_iterate, checkbox_iterate_batch, prompt_position, prompt_txt]

    def run(self, p, checkbox_iterate, checkbox_iterate_batch, prompt_position, prompt_txt: str):
        lines = [x for x in (x.strip() for x in prompt_txt.splitlines()) if x]

        p.do_not_save_grid = True

        job_count = 0
        hires_jobs = 0
        total_steps = 0
        txt2img = isinstance(p, StableDiffusionProcessingTxt2Img)
        jobs = []

        for line in lines:
            if "--" in line:
                try:
                    args = cmdargs(line)
                except Exception:
                    errors.report(f"Error parsing line {line} as commandline", exc_info=True)
                    args = {"prompt": line}
            else:
                args = {"prompt": line}

            n_iter = args.get("n_iter", p.n_iter)
            job_count += n_iter
            if txt2img:
                steps = args.get("steps", p.steps)
                total_steps += steps * n_iter
                if args.get("enable_hr", p.enable_hr):
                    hires_jobs += n_iter
                    hr_steps = args.get("hr_second_pass_steps", p.hr_second_pass_steps)
                    total_steps += (hr_steps or steps) * n_iter
            else:
                args = {tag: value for tag, value in args.items() if tag != "enable_hr" and not tag.startswith("hr_")}

            jobs.append(args)

        print(f"Will process {len(lines)} lines in {job_count} jobs.")
        if (checkbox_iterate or checkbox_iterate_batch) and p.seed == -1:
            p.seed = int(random.randrange(4294967294))

        state.job_count = job_count + hires_jobs
        if hires_jobs:
            state.processing_has_refined_job_count = True
            if shared.total_tqdm is not None:
                shared.total_tqdm.updateTotal(total_steps)

        images = []
        all_prompts = []
        infotexts = []
        for args in jobs:
            state.job = f"{state.job_no + 1} out of {state.job_count}"

            copy_p = copy.copy(p)
            copy_p.override_settings = dict(getattr(p, "override_settings", None) or {})
            copy_p.styles = list(getattr(p, "styles", None) or [])
            copy_p.extra_generation_params = dict(getattr(p, "extra_generation_params", None) or {})
            for k, v in args.items():
                if k == "sd_model":
                    copy_p.override_settings['sd_model_checkpoint'] = v
                elif k in ("seed", "subseed"):
                    set_seed(copy_p, v, variation=k == "subseed")
                elif k == "clip_skip":
                    copy_p.override_settings['CLIP_stop_at_last_layers'] = v
                elif k == "sd_vae":
                    copy_p.override_settings['sd_vae'] = v
                elif k == "filename_pattern":
                    copy_p.override_settings['samples_filename_pattern'] = v
                else:
                    setattr(copy_p, TAG_ALIASES.get(k, k), v)

            if args.get("prompt") and p.prompt:
                if prompt_position == "start":
                    copy_p.prompt = args.get("prompt") + " " + p.prompt
                else:
                    copy_p.prompt = p.prompt + " " + args.get("prompt")

            if args.get("negative_prompt") and p.negative_prompt:
                if prompt_position == "start":
                    copy_p.negative_prompt = args.get("negative_prompt") + " " + p.negative_prompt
                else:
                    copy_p.negative_prompt = p.negative_prompt + " " + args.get("negative_prompt")

            proc = process_images(copy_p)
            images += proc.images

            if checkbox_iterate:
                p.seed = p.seed + (p.batch_size * p.n_iter)
            all_prompts += proc.all_prompts
            infotexts += proc.infotexts

        return Processed(p, images, p.seed, "", all_prompts=all_prompts, infotexts=infotexts)
