import os
import re

import gradio as gr
from fastapi import FastAPI

import network
import networks
import lora  # noqa:F401
import lora_patches
import extra_networks_lora
import ui_extra_networks_lora
from modules import extensions, model_dirs, script_callbacks, ui_extra_networks, extra_networks, shared
from modules_forge import lora_hooks


def unload():
    networks.originals.undo()


def before_ui():
    ui_extra_networks.register_page(ui_extra_networks_lora.ExtraNetworksPageLora())

    networks.extra_network_lora = extra_networks_lora.ExtraNetworkLora()
    extra_networks.register_extra_network(networks.extra_network_lora)
    extra_networks.register_extra_network_alias(networks.extra_network_lora, "lyco")
    extra_networks.register_extra_network_alias(networks.extra_network_lora, "loractl")


def warn_external_loractl():
    for ext in extensions.active():
        if not ext.is_builtin and os.path.isfile(os.path.join(ext.path, "loractl", "lib", "lora_ctl_network.py")):
            print(f"LoRA: the {ext.name} extension rewrites the weights of every <lora:...> tag before the built-in step schedules read them while its Dynamic Lora Weights are enabled: disable the extension to use the built-in schedules")


networks.originals = lora_patches.LoraPatches()
warn_external_loractl()

script_callbacks.on_model_loaded(networks.assign_network_names_to_compvis_modules)
script_callbacks.on_cfg_denoiser(lora_hooks.on_cfg_denoiser, name="lora_step_schedule")
script_callbacks.on_script_unloaded(unload)
script_callbacks.on_before_ui(before_ui)
script_callbacks.on_infotext_pasted(networks.infotext_pasted)


def _hide_unknown_version_choices():
    from modules_forge import families, family_hints
    import comfy.supported_models

    native = []
    seen = set()
    for cls in comfy.supported_models.models:
        name = cls.__name__
        if name in seen or families.sampling_mode(cls) != "native":
            continue
        seen.add(name)
        hint = family_hints.HINTS.get(name, {})
        if hint.get("kind") == "other" or hint.get("rejected"):
            continue
        label = hint.get("label") or name
        native.append((label, name))
    native.sort(key=lambda item: (item[0].lower(), item[1].lower()))
    return ["SD1", "SD2", "SDXL", *(name if label == name else (label, name) for label, name in native)]


def _refresh_available_networks():
    model_dirs.invalidate_probe_cache()
    return networks.list_available_networks()


shared.options_templates.update(shared.options_section(('extra_networks', "Extra Networks"), {
    "sd_lora": shared.OptionInfo("None", "Add network to prompt", gr.Dropdown, lambda: {"choices": ["None", *list(networks.available_networks)], "allow_custom_value": True}, refresh=_refresh_available_networks),
    "lora_preferred_name": shared.OptionInfo("Alias from file", "When adding to prompt, refer to Lora by", gr.Radio, {"choices": ["Alias from file", "Filename"]}),
    "lora_add_hashes_to_infotext": shared.OptionInfo(True, "Add Lora hashes to infotext"),
    "lora_bundled_ti_to_infotext": shared.OptionInfo(True, "Add Lora name as TI hashes for bundled Textual Inversion").info('"Add Textual Inversion hashes to infotext" needs to be enabled'),
    "lora_preset_filter": shared.OptionInfo(False, "Filter LoRAs by the selected checkpoint").info("Use the selected model family even before generation. Preset names are independent of model families. Always show all networks takes precedence."),
    "lora_show_all": shared.OptionInfo(False, "Always show all networks on the Lora page").info("otherwise, those detected as for incompatible version of Stable Diffusion will be hidden"),
    "lora_hide_unknown_for_versions": shared.OptionInfo([], "Hide networks of unknown versions for model versions", gr.CheckboxGroup, lambda: {"choices": _hide_unknown_version_choices()}),
    "lora_in_memory_limit": shared.OptionInfo(5, "Number of Lora networks to keep cached in memory", gr.Number, {"precision": 0}),
}))


def create_lora_json(obj: network.NetworkOnDisk):
    return {
        "name": obj.name,
        "alias": obj.alias,
        "path": obj.filename,
        "metadata": obj.metadata,
    }


def api_networks(_: gr.Blocks, app: FastAPI):
    @app.get("/sdapi/v1/loras")
    def get_loras():
        snapshot = list(networks.available_networks.values())
        return [create_lora_json(obj) for obj in snapshot]

    @app.post("/sdapi/v1/refresh-loras")
    def refresh_loras():
        return _refresh_available_networks()


script_callbacks.on_app_started(api_networks)

re_lora = re.compile("<lora:([^:]+):")


def infotext_pasted(infotext, d):
    hashes = d.get("Lora hashes")
    if not hashes or "Prompt" not in d:
        return

    parsed_pairs = [x.strip().split(':', 1) for x in str(hashes).split(",") if ':' in x]
    hashes = {x[0].strip().replace(",", ""): x[1].strip() for x in parsed_pairs if len(x) == 2}
    if not hashes:
        return

    def network_replacement(m):
        alias = m.group(1)
        shorthash = hashes.get(alias)
        if shorthash is None:
            return m.group(0)

        network_on_disk = networks.available_network_hash_lookup.get(shorthash)
        if network_on_disk is None:
            return m.group(0)

        return f'<lora:{network_on_disk.get_alias()}:'

    d["Prompt"] = re.sub(re_lora, network_replacement, d["Prompt"])


script_callbacks.on_infotext_pasted(infotext_pasted)

shared.opts.onchange("lora_in_memory_limit", networks.purge_networks_from_memory)
