import html
import sys

from modules import model_dirs, script_callbacks, scripts, ui_components
from modules.options import OptionHTML, OptionInfo


def realesrgan_models_names():
    import modules.realesrgan_model
    return [x.name for x in modules.realesrgan_model.get_realesrgan_models(None)]


def dat_models_names():
    import modules.dat_model
    return [x.name for x in modules.dat_model.get_dat_models(None)]


def postprocessing_scripts(filter_out_extra_only=False, filter_out_main_ui_only=False):
    import modules.scripts

    return list(filter(
        lambda s: (not filter_out_extra_only or not s.extra_only) and (not filter_out_main_ui_only or not s.main_ui_only),
        modules.scripts.scripts_postproc.scripts,
    ))


def module_choices(items):
    """Shorten display labels only. Ambiguous basenames keep their paths."""
    from collections import Counter
    from modules import shared

    if not getattr(shared.opts, "sd_modules_dropdown_use_short", False):
        return items

    def shorten(value):
        prefix = "TE: " if value.startswith("TE: ") else ""
        name = value[len(prefix):]
        if " + " in name:
            return value
        return prefix + name.replace("\\", "/").rsplit("/", 1)[-1]

    labels = [shorten(v) for v in items]
    counts = Counter(label.casefold() for label in labels)
    return [(label if counts[label.casefold()] == 1 else value, value) for label, value in zip(labels, items)]


def sd_vae_items():
    import modules.sd_vae
    from modules_forge import family_ui

    return family_ui.vae_items() or ["Automatic", "None"] + list(modules.sd_vae.vae_dict)


def refresh_vae_list():
    import modules.sd_vae

    model_dirs.invalidate_probe_cache()
    modules.sd_vae.refresh_vae_list()


def refresh_vae_reflective_padding():
    import modules.sd_vae

    modules.sd_vae.refresh_vae_reflective_padding()


# def cross_attention_optimizations():
#     import modules.sd_hijack

#     return ["Automatic"] + [x.title() for x in modules.sd_hijack.optimizers] + ["None"]


def sd_text_encoder_items():
    import modules.sd_text_encoder
    from modules import shared
    from modules_forge import family_ui

    base = family_ui.text_encoder_items()
    opts_obj = getattr(shared, "opts", None)
    current = getattr(opts_obj, "sd_text_encoder", None) if opts_obj is not None else None
    active_tokens = modules.sd_text_encoder.to_ui_value(current) if current else []
    return list(dict.fromkeys([*base, *[t for t in active_tokens if t and t not in base]]))


def refresh_text_encoder_list():
    import modules.sd_text_encoder

    model_dirs.invalidate_probe_cache()
    modules.sd_text_encoder.list_text_encoders()


def list_checkpoint_tiles(use_short=False):
    import modules.sd_models
    return modules.sd_models.checkpoint_tiles(use_short)


def refresh_checkpoints():
    import modules.sd_models
    model_dirs.invalidate_probe_cache()
    return modules.sd_models.list_models()


def refresh_dit_checkpoints():
    import modules.sd_models
    import modules.ui_extra_networks

    model_dirs.invalidate_probe_cache()
    modules.sd_models.list_models()
    modules.ui_extra_networks.refresh_allowed_dirs()


def refresh_extra_ckpt_dirs():
    import modules.sd_models
    import modules.sd_text_encoder
    import modules.sd_vae
    import modules.ui_extra_networks

    model_dirs.invalidate_probe_cache()
    modules.sd_models.list_models()
    modules.sd_vae.refresh_vae_list()
    modules.sd_text_encoder.list_text_encoders()
    modules.ui_extra_networks.refresh_allowed_dirs()


def refresh_extra_diffusion_dirs():
    import modules.sd_models
    import modules.ui_extra_networks

    model_dirs.invalidate_probe_cache()
    modules.sd_models.list_models()
    modules.ui_extra_networks.refresh_allowed_dirs()


def refresh_extra_te_dirs():
    import modules.sd_text_encoder

    model_dirs.invalidate_probe_cache()
    modules.sd_text_encoder.list_text_encoders()


def refresh_extra_vae_dirs():
    import modules.sd_vae

    model_dirs.invalidate_probe_cache()
    modules.sd_vae.refresh_vae_list()


def refresh_extra_lora_dirs():
    import modules.ui_extra_networks

    model_dirs.invalidate_probe_cache()
    networks_mod = sys.modules.get("networks")
    if networks_mod is not None and hasattr(networks_mod, "list_available_networks"):
        networks_mod.list_available_networks()
    modules.ui_extra_networks.refresh_allowed_dirs()


def refresh_extra_role_dirs():
    import modules.ui_extra_networks
    from modules_forge import model_index

    model_dirs.invalidate_probe_cache()
    model_index.index()
    modules.ui_extra_networks.refresh_allowed_dirs()
    global_state = sys.modules.get("lib_controlnet.global_state")
    if global_state is not None and hasattr(global_state, "update_controlnet_filenames"):
        global_state.update_controlnet_filenames()


def list_samplers():
    import modules.sd_samplers
    return modules.sd_samplers.all_samplers


def scheduler_labels():
    from modules import sd_schedulers
    return [s.label for s in sd_schedulers.schedulers if s.name != "automatic"]


def get_infotext_names():
    from modules import infotext_utils, shared
    res = {}

    for info in shared.opts.data_labels.values():
        if info.infotext:
            res[info.infotext] = 1

    for tab_data in infotext_utils.paste_fields.values():
        for _, name in tab_data.get("fields") or []:
            if isinstance(name, str):
                res[name] = 1

    return list(res)


ui_reorder_categories_builtin_items = [
    "prompt",
    "image",
    "inpaint",
    "sampler",
    "accordions",
    "checkboxes",
    "dimensions",
    "cfg",
    "denoising",
    "seed",
    "batch",
    "override_settings",
]


def ui_reorder_categories():
    from modules import scripts

    yield from ui_reorder_categories_builtin_items

    sections = {}
    runners = [x for x in (scripts.scripts_txt2img, scripts.scripts_img2img, scripts.scripts_video, scripts.scripts_audio) if x is not None]
    for script in [script for runner in runners for script in runner.scripts]:
        if isinstance(script.section, str) and script.section not in ui_reorder_categories_builtin_items:
            sections[script.section] = 1

    yield from sections

    yield "scripts"


def callbacks_order_settings():
    options = {
        "callbacks_order_explanation": OptionHTML("""
    For categories below, callbacks added to dropdowns happen before others, in order listed.
    """),

    }

    callback_options = {}

    for category, _ in script_callbacks.enumerate_callbacks():
        callback_options[category] = script_callbacks.ordered_callbacks(category, enable_user_sort=False)

    for method_name in scripts.scripts_txt2img.callback_names:
        callback_options["script_" + method_name] = scripts.scripts_txt2img.create_ordered_callbacks_list(method_name, enable_user_sort=False)

    for runner in (scripts.scripts_img2img, scripts.scripts_video, scripts.scripts_audio):
        if runner is None:
            continue

        for method_name in runner.callback_names:
            callbacks = callback_options.get("script_" + method_name, [])

            for addition in runner.create_ordered_callbacks_list(method_name, enable_user_sort=False):
                if any(x.name == addition.name for x in callbacks):
                    continue

                callbacks.append(addition)

            callback_options["script_" + method_name] = callbacks

    for category, callbacks in callback_options.items():
        if not callbacks:
            continue

        option_info = OptionInfo([], f"{category} callback priority", ui_components.DropdownMulti, {"choices": [x.name for x in callbacks]})
        option_info.needs_restart()
        option_info.html("<div class='info'>Default order: <ol>" + "".join(f"<li>{html.escape(x.name)}</li>\n" for x in callbacks) + "</ol></div>")
        options['prioritized_callbacks_' + category] = option_info

    return options


class Shared(sys.modules[__name__].__class__):
    """
    this class is here to provide sd_model field as a property, so that it can be created and loaded on demand rather than
    at program startup.
    """

    sd_model_val = None

    @property
    def sd_model(self):
        import modules.sd_models

        return modules.sd_models.model_data.get_sd_model()

    @sd_model.setter
    def sd_model(self, value):
        import modules.sd_models

        modules.sd_models.model_data.set_sd_model(value)


sys.modules['modules.shared'].__class__ = Shared
