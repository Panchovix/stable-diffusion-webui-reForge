from __future__ import annotations
import base64
import inspect
import io
import json
import os
import re
import sys

import gradio as gr
from modules.paths import data_path
from modules.seed_utils import seed_for_display
from modules import shared, ui_tempdir, script_callbacks, processing, infotext_versions, images, prompt_parser, errors
from PIL import Image

sys.modules['modules.generation_parameters_copypaste'] = sys.modules[__name__]  # alias for old name

re_param_code = r'\s*(\w[\w \-/]+):\s*("(?:\\.|[^\\"])+"|[^,]*)(?:,|$)'
re_param = re.compile(re_param_code)
re_imagesize = re.compile(r"^(\d+)x(\d+)$")
type_of_gr_update = type(gr.skip())


class ParamBinding:
    def __init__(self, paste_button, tabname, source_text_component=None, source_image_component=None, source_tabname=None, override_settings_component=None, paste_field_names=None, generation_info=None):
        self.paste_button = paste_button
        self.tabname = tabname
        self.source_text_component = source_text_component
        self.source_image_component = source_image_component
        self.source_tabname = source_tabname
        self.override_settings_component = override_settings_component
        self.paste_field_names = paste_field_names or []
        self.generation_info = generation_info


class PasteField(tuple):
    def __new__(cls, component, target, *, api=None):
        return super().__new__(cls, (component, target))

    def __init__(self, component, target, *, api=None):
        super().__init__()

        self.api = api
        self.component = component
        self.label = target if isinstance(target, str) else None
        self.function = target if callable(target) else None


paste_fields: dict[str, dict] = {}
registered_param_bindings: list[ParamBinding] = []

_API_PASTE_NAMES = {
    "sampler_name": "Sampler",
    "scheduler": "Schedule type",
    "variant": "Variant",
    "shift": "Shift",
}


def _paste_field_match_name(field_entry):
    target = field_entry[1]
    if isinstance(target, str):
        return target
    if isinstance(field_entry, PasteField) and field_entry.api in _API_PASTE_NAMES:
        return _API_PASTE_NAMES[field_entry.api]
    return None


def reset():
    paste_fields.clear()
    registered_param_bindings.clear()


def quote(text):
    if ',' not in str(text) and '\n' not in str(text) and ':' not in str(text):
        return text

    return json.dumps(text, ensure_ascii=False)


def unquote(text):
    if len(text) == 0 or text[0] != '"' or text[-1] != '"':
        return text

    try:
        return json.loads(text)
    except Exception:
        return text


def image_from_url_text(filedata):
    if filedata is None:
        return None

    if type(filedata) == list and filedata and type(filedata[0]) == dict and filedata[0].get("is_file", False):
        filedata = filedata[0]

    if type(filedata) == dict and filedata.get("is_file", False):
        filename = filedata["name"]
        is_in_right_dir = ui_tempdir.check_tmp_file(shared.demo, filename)
        assert is_in_right_dir, 'trying to open image file outside of allowed directories'

        filename = filename.rsplit('?', 1)[0]
        return images.read(filename)

    if type(filedata) == list:
        if len(filedata) == 0:
            return None

        filedata = filedata[0]

    # Gradio 4 gallery item: (image, caption)
    if isinstance(filedata, tuple) and len(filedata) == 2:
        filedata = filedata[0]

    if isinstance(filedata, Image.Image):
        return filedata

    if isinstance(filedata, str) and not filedata.startswith("data:image/") and os.path.isfile(filedata):
        is_in_right_dir = ui_tempdir.check_tmp_file(shared.demo, filedata)
        assert is_in_right_dir, 'trying to open image file outside of allowed directories'
        return images.read(filedata)

    if filedata.startswith("data:image/png;base64,"):
        filedata = filedata[len("data:image/png;base64,"):]

    filedata = base64.decodebytes(filedata.encode('utf-8'))
    image = images.read(io.BytesIO(filedata))
    return image


def add_paste_fields(tabname, init_img, fields, override_settings_component=None):

    if fields:
        for i in range(len(fields)):
            if not isinstance(fields[i], PasteField):
                fields[i] = PasteField(*fields[i])

    paste_fields[tabname] = {"init_img": init_img, "fields": fields, "override_settings_component": override_settings_component}

    # backwards compatibility for existing extensions
    import modules.ui
    if tabname == 'txt2img':
        modules.ui.txt2img_paste_fields = fields
    elif tabname == 'img2img':
        modules.ui.img2img_paste_fields = fields


tab_labels = {"txt2img": "txt2media"}


def create_buttons(tabs_list):
    buttons = {}
    for tab in tabs_list:
        buttons[tab] = gr.Button(f"Send to {tab_labels.get(tab, tab)}", elem_id=f"{tab}_tab")
    return buttons


def bind_buttons(buttons, send_image, send_generate_info):
    """old function for backwards compatibility; do not use this, use register_paste_params_button"""
    for tabname, button in buttons.items():
        source_text_component = send_generate_info if isinstance(send_generate_info, gr.components.Component) else None
        source_tabname = send_generate_info if isinstance(send_generate_info, str) else None

        register_paste_params_button(ParamBinding(paste_button=button, tabname=tabname, source_text_component=source_text_component, source_image_component=send_image, source_tabname=source_tabname))


def register_paste_params_button(binding: ParamBinding):
    registered_param_bindings.append(binding)


def _paste_value(output, value):
    if value is None:
        return gr.skip()
    if isinstance(value, type_of_gr_update):
        return value
    if getattr(output, "hidden_schedulers", None) and isinstance(value, str):
        from modules_forge import family_controls
        return family_controls.scheduler_update(output, value)
    try:
        valtype = type(output.value)
        if valtype == bool and value == "False":
            value = False
        elif valtype == int:
            value = float(value)
        else:
            value = valtype(value)
        return gr.update(value=value)
    except (ValueError, TypeError, OverflowError):
        return gr.skip()


def pasted_field_value(params, key):
    # Missing or skipped seed fields must leave the current input unchanged.
    if key in ("Seed", "Variation seed") and key in params:
        return seed_for_display(params, variation=key == "Variation seed")
    return params.get(key)


def _gallery_field_value(params, name, target):
    if name in shared.opts.infotext_skip_pasting:
        return None
    if callable(target):
        if name == "Sampler" and "Sampler" not in params:
            return None
        if name == "Schedule type" and "Schedule type" not in params and "Sampler" not in params:
            return None
        return target(params)
    return pasted_field_value(params, target)


def _gallery_transfer(image_fn, image_outputs, fields):
    """Transfer one image and its matching fields together. Never use a draft as fallback."""
    def transfer(gallery, infotext):
        if not gallery:
            return [gr.skip()] * (len(image_outputs) + len(fields))
        results = []
        if image_fn is not None:
            image = image_fn(gallery)
            results.extend(image if len(image_outputs) > 1 else [image])
        params = {}
        if infotext and len(re_param.findall(infotext.strip().rsplit("\n", 1)[-1])) >= 3:
            # The gallery has the expanded prompt. Do not strip a style when
            # the transfer does not also copy the Styles control.
            params = parse_generation_parameters(infotext, extract_styles=False)
        if not params or params.get("Script") == "X/Y/Z plot":
            gr.Warning("No individual image parameters for this selection. Generation fields were kept.")
            # Keep the selected image but not a grid's dimensions.
            return results[:1] + [gr.skip()] * (max(0, len(image_outputs) - 1) + len(fields))
        script_callbacks.infotext_pasted_callback(infotext, params)
        pasted = []
        for entry in fields:
            if len(entry) == 3:
                name, target, output = entry
                raw = _gallery_field_value(params, name, target)
            else:
                name, output = entry
                raw = pasted_field_value(params, name)
            pasted.append(_paste_value(output, raw))
        return results + pasted

    return transfer


def connect_paste_params_buttons():
    root = gr.context.Context.root_block
    root_blocks = root.blocks if root is not None else None
    rendered = lambda comp: comp is not None and (root_blocks is None or getattr(comp, "_id", None) in root_blocks)
    for binding in registered_param_bindings:
        if binding.tabname not in paste_fields:
            continue
        if not rendered(binding.paste_button):
            continue
        destination_image_component = paste_fields[binding.tabname]["init_img"]
        destination_image_component = destination_image_component if rendered(destination_image_component) else None
        fields = paste_fields[binding.tabname]["fields"]
        if fields is not None:
            fields = [f for f in fields if rendered(f[0])] or None
        override_settings_component = binding.override_settings_component or paste_fields[binding.tabname]["override_settings_component"]
        override_settings_component = override_settings_component if rendered(override_settings_component) else None
        if root_blocks is not None and destination_image_component is None and fields is None:
            continue

        destination_width_component = next(iter([field for field, name in fields if name == "Size-1"] if fields else []), None)
        destination_height_component = next(iter([field for field, name in fields if name == "Size-2"] if fields else []), None)

        src_img = binding.source_image_component if rendered(binding.source_image_component) else None
        src_txt = binding.source_text_component if rendered(binding.source_text_component) else None

        last_event = None
        paired = []
        if binding.source_tabname is not None and fields is not None:
            names = ['Prompt', 'Negative prompt', 'Steps', 'Face restoration'] + (["Seed"] if shared.opts.send_seed else []) + binding.paste_field_names
            dst_map = {}
            for entry in fields:
                match_name = _paste_field_match_name(entry)
                if match_name in names and match_name not in dst_map:
                    dst_map[match_name] = (entry[0], entry[1])
            source_fields = paste_fields.get(binding.source_tabname, {}).get("fields") or []
            seen_names = set()
            for entry in source_fields:
                match_name = _paste_field_match_name(entry)
                if match_name in names and match_name in dst_map and match_name not in seen_names and rendered(entry[0]):
                    dst_comp, dst_target = dst_map[match_name]
                    paired.append((match_name, entry[0], dst_comp, dst_target))
                    seen_names.add(match_name)

        func = None
        image_outputs = []
        if src_img and destination_image_component:
            need_send_dimensions = bool(destination_width_component and destination_height_component and binding.tabname != 'inpaint')
            if need_send_dimensions:
                def send_image_func(x, w_comp=destination_width_component, h_comp=destination_height_component):
                    fn = send_image_and_dimensions
                    try:
                        params = inspect.signature(fn).parameters
                        accepts_kwargs = (
                            "w_comp" in params
                            or "h_comp" in params
                            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                        )
                    except (TypeError, ValueError):
                        accepts_kwargs = False
                    if accepts_kwargs:
                        return fn(x, w_comp=w_comp, h_comp=h_comp)
                    res = fn(x)
                    img = res[0] if isinstance(res, tuple) and res else res
                    if shared.opts.send_size and isinstance(img, Image.Image):
                        w = _dimension_output(img.width, w_comp)
                        h = _dimension_output(img.height, h_comp)
                    else:
                        w = gr.skip()
                        h = gr.skip()
                    return img, w, h
                func = send_image_func
            else:
                func = image_from_url_text if isinstance(src_img, gr.Gallery) else (lambda x: x)
            image_outputs = [destination_image_component]
            if need_send_dimensions:
                image_outputs.extend([destination_width_component, destination_height_component])

        info = getattr(binding, "generation_info", None)
        if paired and rendered(info) and isinstance(src_img, gr.Gallery):
            targets = [(name, target, dst) for name, _, dst, target in paired]
            last_event = binding.paste_button.click(
                fn=_gallery_transfer(func, image_outputs, targets),
                _js="extract_image_and_infotext",
                inputs=[src_img, info],
                outputs=image_outputs + [dst for _, _, dst, _ in paired],
                show_progress=False,
            )
        else:
            if func is not None:
                last_event = binding.paste_button.click(
                    fn=func,
                    _js="extract_image_from_gallery" if isinstance(src_img, gr.Gallery) else None,
                    inputs=[src_img],
                    outputs=image_outputs,
                    show_progress=False,
                )

            if src_txt is not None and fields is not None:
                last_event = connect_paste(binding.paste_button, fields, src_txt, override_settings_component, binding.tabname)

            if paired:
                paired_dsts = [dst for _, _, dst, _ in paired]

                def _transfer_ui_values(*vals, outputs=paired_dsts):
                    from modules_forge import family_controls
                    res = [
                        family_controls.scheduler_update(dst, val)
                        if getattr(dst, "hidden_schedulers", None) and isinstance(val, str)
                        else val
                        for val, dst in zip(vals, outputs)
                    ]
                    return res[0] if len(res) == 1 else tuple(res)

                last_event = binding.paste_button.click(
                    fn=_transfer_ui_values,
                    inputs=[src for _, src, _, _ in paired],
                    outputs=paired_dsts,
                    show_progress=False,
                )

        if last_event is not None:
            last_event.then(
                fn=None,
                _js=f"switch_to_{binding.tabname}",
                inputs=None,
                outputs=None,
                show_progress=False,
            )
        else:
            binding.paste_button.click(
                fn=None,
                _js=f"switch_to_{binding.tabname}",
                inputs=None,
                outputs=None,
                show_progress=False,
            )


def _dimension_output(val, comp):
    max_val = getattr(comp, "maximum", None) if comp is not None else None
    if max_val is not None and val > max_val:
        return gr.update(value=val, maximum=val)
    return val


def send_image_and_dimensions(x, w_comp=None, h_comp=None):
    if isinstance(x, Image.Image):
        img = x
        if img.mode == 'RGBA':
            img = img.convert('RGB')
    else:
        img = image_from_url_text(x)
        if img is not None and img.mode == 'RGBA':
            img = img.convert('RGB')

    if shared.opts.send_size and isinstance(img, Image.Image):
        w = _dimension_output(img.width, w_comp)
        h = _dimension_output(img.height, h_comp)
    else:
        w = gr.skip()
        h = gr.skip()

    return img, w, h


def restore_old_hires_fix_params(res):
    """for infotexts that specify old First pass size parameter, convert it into
    width, height, and hr scale"""

    firstpass_width = res.get('First pass size-1', None)
    firstpass_height = res.get('First pass size-2', None)

    if shared.opts.use_old_hires_fix_width_height:
        hires_width = int(res.get("Hires resize-1", 0))
        hires_height = int(res.get("Hires resize-2", 0))

        if hires_width and hires_height:
            res['Size-1'] = hires_width
            res['Size-2'] = hires_height
            return

    if firstpass_width is None or firstpass_height is None:
        return

    firstpass_width, firstpass_height = int(firstpass_width), int(firstpass_height)
    width = int(res.get("Size-1", 512))
    height = int(res.get("Size-2", 512))

    if firstpass_width == 0 or firstpass_height == 0:
        firstpass_width, firstpass_height = processing.old_hires_fix_first_pass_dimensions(width, height)

    res['Size-1'] = firstpass_width
    res['Size-2'] = firstpass_height
    res['Hires resize-1'] = width
    res['Hires resize-2'] = height


def _split_infotext(text, trim):
    """Separate the metadata line without trimming the prompt it belongs to."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if trim:
        text = text.strip()
    body, _, params = text.rstrip().rpartition("\n")
    if len(re_param.findall(params)) < 3:
        body, params = text, ""

    positive, negative = [], []
    lines = positive
    for line in body.split("\n"):
        if line.lstrip().startswith("Negative prompt:"):
            lines = negative
            # One space belongs to the marker written by create_infotext.
            line = line.lstrip().removeprefix("Negative prompt:").removeprefix(" ")
        if trim:
            line = line.strip()
            if not line and not lines:
                continue
        lines.append(line)
    return "\n".join(positive), "\n".join(negative), params


def parse_generation_parameters(x: str, skip_fields: list[str] | None = None, *, extract_styles=True):
    """parses generation parameters string, the one you see in text field under the picture in UI:
```
girl with an artist's beret, determined, blue eyes, desert scene, computer monitors, heavy makeup, by Alphonse Mucha and Charlie Bowater, ((eyeshadow)), (coquettish), detailed, intricate
Negative prompt: ugly, fat, obese, chubby, (((deformed))), [blurry], bad anatomy, disfigured, poorly drawn face, mutation, mutated, (extra_limb), (ugly), (poorly drawn hands), messy drawing
Steps: 20, Sampler: Euler a, CFG scale: 7, Seed: 965400086, Size: 512x512, Model hash: 45dee52b
```

    returns a dict with field values
    """
    if skip_fields is None:
        skip_fields = shared.opts.infotext_skip_pasting

    res = {}

    prompt, negative_prompt, lastline = _split_infotext(x, shared.opts.strip_whitespaces)

    for k, v in re_param.findall(lastline):
        try:
            if v[0] == '"' and v[-1] == '"':
                v = unquote(v)

            m = re_imagesize.match(v)
            if m is not None and k not in ("Seed", "Variation seed", "Seed text", "Variation seed text", "X Values", "Y Values", "Z Values"):
                res[f"{k}-1"] = m.group(1)
                res[f"{k}-2"] = m.group(2)
            else:
                res[k] = v
        except Exception:
            print(f"Error parsing \"{k}: {v}\"")

    # Extract styles from prompt
    if extract_styles and shared.opts.infotext_styles != "Ignore":
        found_styles, prompt_no_styles, negative_prompt_no_styles = shared.prompt_styles.extract_styles_from_prompt(prompt, negative_prompt)

        same_hr_styles = True
        if ("Hires prompt" in res or "Hires negative prompt" in res) and (infotext_ver > infotext_versions.v180_hr_styles if (infotext_ver := infotext_versions.parse_version(res.get("Version"))) else True):
            hr_prompt, hr_negative_prompt = res.get("Hires prompt", prompt), res.get("Hires negative prompt", negative_prompt)
            hr_found_styles, hr_prompt_no_styles, hr_negative_prompt_no_styles = shared.prompt_styles.extract_styles_from_prompt(hr_prompt, hr_negative_prompt)
            if same_hr_styles := found_styles == hr_found_styles:
                res["Hires prompt"] = '' if hr_prompt_no_styles == prompt_no_styles else hr_prompt_no_styles
                res['Hires negative prompt'] = '' if hr_negative_prompt_no_styles == negative_prompt_no_styles else hr_negative_prompt_no_styles

        if same_hr_styles:
            prompt, negative_prompt = prompt_no_styles, negative_prompt_no_styles
            if (shared.opts.infotext_styles == "Apply if any" and found_styles) or shared.opts.infotext_styles == "Apply":
                res['Styles array'] = found_styles

    res["Prompt"] = prompt
    res["Negative prompt"] = negative_prompt

    # Missing CLIP skip means it was set to 1 (the default)
    if "Clip skip" not in res:
        res["Clip skip"] = "1"

    if "Hires resize-1" not in res:
        res["Hires resize-1"] = 0
        res["Hires resize-2"] = 0

    if "Hires sampler" not in res:
        res["Hires sampler"] = "Use same sampler"

    if "Hires schedule type" not in res:
        res["Hires schedule type"] = "Use same scheduler"

    if "Hires checkpoint" not in res:
        res["Hires checkpoint"] = "Use same checkpoint"

    if "Hires prompt" not in res:
        res["Hires prompt"] = ""

    if "Hires negative prompt" not in res:
        res["Hires negative prompt"] = ""

    if "Mask mode" not in res:
        res["Mask mode"] = "Inpaint masked"

    if "Masked content" not in res:
        res["Masked content"] = 'original'

    if "Inpaint area" not in res:
        res["Inpaint area"] = "Whole picture"

    if "Masked area padding" not in res:
        res["Masked area padding"] = 32

    restore_old_hires_fix_params(res)

    # Missing RNG means the default was set, which is GPU RNG
    if "RNG" not in res:
        res["RNG"] = "GPU"

    if "Schedule type" not in res and "PNG source" not in res:
        res["Schedule type"] = "Automatic"

    if "Schedule max sigma" not in res:
        res["Schedule max sigma"] = 0

    if "Schedule min sigma" not in res:
        res["Schedule min sigma"] = 0

    if "Schedule rho" not in res:
        res["Schedule rho"] = 0

    if "VAE Encoder" not in res:
        res["VAE Encoder"] = "Full"

    if "VAE Decoder" not in res:
        res["VAE Decoder"] = "Full"

    res.pop("FP8 weight", None)
    res.pop("Cache FP16 weight for LoRA", None)

    if "Family" in res:
        from modules import sd_models
        checkpoint = next((x for x in (f'{res.get("Model")} [{res["Family"]}]', res.get("Model")) if x in sd_models.checkpoint_aliases), None)
        if checkpoint is not None:
            res["Model hash"] = checkpoint

    if "Text encoder" in res:
        from modules import sd_text_encoder
        te_value = res["Text encoder"]
        encoder = next((x for x in sd_text_encoder.text_encoder_options if getattr(getattr(x, "te_info", None), "filename", None) and sd_text_encoder.infotext_name(x.te_info) == te_value), None)
        if encoder is not None:
            res["Text encoder"] = encoder.label
        elif "+" in te_value:
            resolved = sd_text_encoder.resolve_multi_te_options(te_value)
            if resolved:
                res["Text encoder"] = " + ".join(x.label for x in resolved)

    prompt_attention = prompt_parser.parse_prompt_attention(prompt)
    prompt_attention += prompt_parser.parse_prompt_attention(negative_prompt)
    prompt_uses_emphasis = len(prompt_attention) != len([p for p in prompt_attention if p[1] == 1.0 or p[0] == 'BREAK'])
    if "Emphasis" not in res and prompt_uses_emphasis:
        res["Emphasis"] = "Original"

    if "Refiner switch by sampling steps" not in res:
        res["Refiner switch by sampling steps"] = False

    infotext_versions.backcompat(res)

    if "PNG source" in res and "Model" in skip_fields:
        # An imported checkpoint may have been resolved from its name.
        res.pop("Model hash", None)
    for key in skip_fields:
        res.pop(key, None)

    return res


infotext_to_setting_name_mapping = [
    ('Text encoder', 'sd_text_encoder'),
]
"""Mapping of infotext labels to setting names. Only left for backwards compatibility - use OptionInfo(..., infotext='...') instead.
Example content:

infotext_to_setting_name_mapping = [
    ('Conditional mask weight', 'inpainting_mask_weight'),
    ('Model hash', 'sd_model_checkpoint'),
    ('ENSD', 'eta_noise_seed_delta'),
    ('Schedule type', 'k_sched_type'),
]
"""


def _cast_override(setting_name, value):
    # A fresh deferred session has no checkpoint yet, so Options.cast_value
    # cannot infer its type. Keep exact catalog titles through both paste steps.
    if setting_name == "sd_model_checkpoint" and isinstance(value, str):
        from modules import sd_models
        if value in sd_models.checkpoints_list:
            return value
    return shared.opts.cast_value(setting_name, value)


def create_override_settings_dict(text_pairs):
    """creates processing's override_settings parameters from gradio's multiselect

    Example input:
        ['Clip skip: 2', 'Model hash: e6e99610c4', 'ENSD: 31337']

    Example output:
        {'CLIP_stop_at_last_layers': 2, 'sd_model_checkpoint': 'e6e99610c4', 'eta_noise_seed_delta': 31337}
    """

    res = {}

    params = {}
    # Gradio 4 sends None for the empty hidden multiselect, Gradio 3 sent []
    for pair in text_pairs or []:
        k, v = pair.split(":", maxsplit=1)

        params[k] = v.strip()

    mapping = [(info.infotext, k) for k, info in shared.opts.data_labels.items() if info.infotext]
    for param_name, setting_name in mapping + infotext_to_setting_name_mapping:
        value = params.get(param_name, None)

        if value is None:
            continue

        res[setting_name] = _cast_override(setting_name, value)

    return res


def get_override_settings(params, *, skip_fields=None):
    """Returns a list of settings overrides from the infotext parameters dictionary.

    This function checks the `params` dictionary for any keys that correspond to settings in `shared.opts` and returns
    a list of tuples containing the parameter name, setting name, and new value cast to correct type.

    It checks for conditions before adding an override:
    - ignores settings that match the current value
    - ignores parameter keys present in skip_fields argument.

    Example input:
        {"Clip skip": "2"}

    Example output:
        [("Clip skip", "CLIP_stop_at_last_layers", 2)]
    """

    res = []

    mapping = [(info.infotext, k) for k, info in shared.opts.data_labels.items() if info.infotext]
    for param_name, setting_name in mapping + infotext_to_setting_name_mapping:
        if param_name in (skip_fields or {}):
            continue

        v = params.get(param_name, None)
        if v is None:
            continue

        if setting_name == "sd_model_checkpoint" and shared.opts.disable_weights_auto_swap:
            continue
        if setting_name in ("sd_text_encoder", "sd_vae") and getattr(shared.opts, "disable_modules_auto_swap", False):
            continue

        v = _cast_override(setting_name, v)
        current_value = getattr(shared.opts, setting_name, None)

        if v == current_value:
            continue

        res.append((param_name, setting_name, v))

    return res


def connect_paste(button, paste_fields, input_comp, override_settings_component, tabname):
    def paste_func(prompt):
        if not prompt and getattr(input_comp, "elem_id", None) == "pnginfo_generation_info":
            # An unsupported graph must never restore params.txt from a previous job.
            gr.Warning("No generation parameters could be read from this image.")
            return [gr.skip()] * len(paste_fields)
        if not prompt and not shared.cmd_opts.hide_ui_dir_config and not shared.cmd_opts.no_prompt_history:
            filename = os.path.join(data_path, "params.txt")
            try:
                with open(filename, "r", encoding="utf8") as file:
                    prompt = file.read()
            except OSError:
                pass

        params = parse_generation_parameters(prompt)
        script_callbacks.infotext_pasted_callback(prompt, params)
        res = []

        for output, key in paste_fields:
            if callable(key):
                try:
                    v = key(params)
                except Exception:
                    errors.report(f"Error executing {key}", exc_info=True)
                    v = None
            else:
                v = pasted_field_value(params, key)

            res.append(_paste_value(output, v))

        return res

    if override_settings_component is not None:
        already_handled_fields = {key: 1 for _, key in paste_fields}

        def paste_settings(params):
            # txt2img has no automatic input. Restore the format used for the
            # explicit MOSS references without enabling img2img on a later paste.
            if tabname == "txt2img" and params.get("Family") == "MOSSImage":
                from modules_forge.family_controls import MOSS_REFERENCE_METHODS

                method = params.get("MOSS edit format")
                if method in MOSS_REFERENCE_METHODS[1:]:
                    params = {**params, "MOSS reference method": method}
            vals = get_override_settings(params, skip_fields=already_handled_fields)

            vals_pairs = [f"{infotext_text}: {value}" for infotext_text, setting_name, value in vals]

            return gr.update(value=vals_pairs, choices=vals_pairs, visible=bool(vals_pairs))

        paste_fields = paste_fields + [(override_settings_component, paste_settings)]

    event = button.click(
        fn=paste_func,
        inputs=[input_comp],
        outputs=[x[0] for x in paste_fields],
        show_progress=False,
    )
    button.click(
        fn=None,
        _js=f"recalculate_prompts_{tabname}",
        inputs=[],
        outputs=[],
        show_progress=False,
    )
    # return the backend event, since Gradio 4 runs no .then() after fn=None
    return event

