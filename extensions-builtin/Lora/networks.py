from __future__ import annotations
import gradio as gr
import logging
import os
import re

import lora_patches
import oft_adapters
import network

import torch
from typing import Union

from modules import devices, model_dirs, shared, sd_models, errors, scripts
import comfy.sd
from modules_forge import lora_hooks, unet_patcher


def load_lora_state_dict(filename):
    return lora_hooks.load_lora_state_dict_cached(filename)


def convert_diffusers_name_to_compvis(key, is_sd2):
    pass


def assign_network_names_to_compvis_modules(sd_model):
    pass


class BundledTIHash(str):
    def __init__(self, hash_str):
        self.hash = hash_str

    def __str__(self):
        return self.hash if shared.opts.lora_bundled_ti_to_infotext else ''


def load_lora_for_models(model, clip, lora, strength_model, strength_clip, filename=None):
    if strength_model == 0 and strength_clip == 0:
        return model, clip
    in_model = model if strength_model != 0 else None
    in_clip = clip if strength_clip != 0 else None
    # comfy takes no file name: the new patch tuples get it as their 6th element, which comfy does not read
    oft_adapters.install_oft_adapters()
    patchers = (in_model, getattr(in_clip, 'patcher', None))
    before = [unet_patcher.patch_counts(patcher) if patcher is not None else {} for patcher in patchers]
    out_model, out_clip = comfy.sd.load_lora_for_models(in_model, in_clip, lora, strength_model, strength_clip)
    for patcher, counts in zip((out_model, getattr(out_clip, 'patcher', None)), before):
        if patcher is not None:
            oft_adapters.sanitize_oft_boft_patches(patcher)
            unet_patcher.tag_patches(patcher, counts, filename)
    return (out_model if strength_model != 0 else model), (out_clip if strength_clip != 0 else clip)


def load_network(name, network_on_disk):
    net = network.Network(name, network_on_disk)
    net.mtime = os.path.getmtime(network_on_disk.filename)

    return net


def purge_networks_from_memory():
    lora_hooks.purge_lora_state_dict_cache()


def patch_count(forge_objects):
    patchers = (forge_objects.unet, getattr(forge_objects.clip, 'patcher', None))
    return sum(len(patches) for patcher in patchers if patcher is not None for patches in patcher.patches.values())


def load_networks(names, te_multipliers=None, unet_multipliers=None, dyn_dims=None):
    current_sd = sd_models.model_data.get_sd_model()
    if current_sd is None:
        return

    loaded_networks.clear()

    unavailable_networks = []
    for name in names:
        if name.lower() in forbidden_network_aliases and available_networks.get(name) is None:
            unavailable_networks.append(name)
        elif available_network_aliases.get(name) is None:
            unavailable_networks.append(name)

    if unavailable_networks:
        update_available_networks_by_names(unavailable_networks)

    networks_on_disk = [available_networks.get(name, None) if name.lower() in forbidden_network_aliases else available_network_aliases.get(name, None) for name in names]
    if any(x is None for x in networks_on_disk):
        list_available_networks()
        networks_on_disk = [available_networks.get(name, None) if name.lower() in forbidden_network_aliases else available_network_aliases.get(name, None) for name in names]

    failed_to_load_networks = []
    for i, (network_on_disk, name) in enumerate(zip(networks_on_disk, names)):
        if network_on_disk is None:
            failed_to_load_networks.append(name)
            continue
        try:
            net = load_network(name, network_on_disk)
        except Exception as e:
            errors.display(e, f"loading network {network_on_disk.filename}")
            continue
        net.mentioned_name = name
        network_on_disk.read_hash()
        loaded_networks.append(net)

    if failed_to_load_networks:
        print(f"Networks not found: {', '.join(failed_to_load_networks)}")

    compiled_lora_targets = []
    for a, b, c in zip(networks_on_disk, unet_multipliers, te_multipliers):
        if a is not None:
            compiled_lora_targets.append([a.filename, b, c])

    compiled_lora_targets_hash = str(compiled_lora_targets)

    if current_sd.current_lora_hash == compiled_lora_targets_hash:
        return

    current_sd.current_lora_hash = compiled_lora_targets_hash
    current_sd.forge_objects.unet = current_sd.forge_objects_original.unet
    current_sd.forge_objects.clip = current_sd.forge_objects_original.clip

    current_sd.lora_matched_keys = {}
    for filename, strength_model, strength_clip in compiled_lora_targets:
        lora_sd = load_lora_state_dict(filename)
        before = patch_count(current_sd.forge_objects)
        current_sd.forge_objects.unet, current_sd.forge_objects.clip = load_lora_for_models(
            current_sd.forge_objects.unet, current_sd.forge_objects.clip, lora_sd, strength_model, strength_clip, filename=filename)
        current_sd.lora_matched_keys[filename] = patch_count(current_sd.forge_objects) - before
        if getattr(current_sd, 'family', None) is not None:
            print(f"LoRA {os.path.basename(filename)}: {current_sd.lora_matched_keys[filename]} keys match the model")

    current_sd.forge_objects_after_applying_lora = current_sd.forge_objects.shallow_copy()
    return


def allowed_layer_without_weight(layer):
    if isinstance(layer, torch.nn.LayerNorm) and not layer.elementwise_affine:
        return True

    return False


def store_weights_backup(weight):
    if weight is None:
        return None

    return weight.to(devices.cpu, copy=True)


def restore_weights_backup(obj, field, weight):
    if weight is None:
        setattr(obj, field, None)
        return

    getattr(obj, field).copy_(weight)


def network_restore_weights_from_backup(self: Union[torch.nn.Conv2d, torch.nn.Linear, torch.nn.GroupNorm, torch.nn.LayerNorm, torch.nn.MultiheadAttention]):
    pass


def network_apply_weights(self: Union[torch.nn.Conv2d, torch.nn.Linear, torch.nn.GroupNorm, torch.nn.LayerNorm, torch.nn.MultiheadAttention]):
    pass


def network_forward(org_module, input, original_forward):
    pass


def network_reset_cached_weight(self: Union[torch.nn.Conv2d, torch.nn.Linear]):
    pass


def network_Linear_forward(self, input):
    pass


def network_Linear_load_state_dict(self, *args, **kwargs):
    pass


def network_Conv2d_forward(self, input):
    pass


def network_Conv2d_load_state_dict(self, *args, **kwargs):
    pass


def network_GroupNorm_forward(self, input):
    pass


def network_GroupNorm_load_state_dict(self, *args, **kwargs):
    pass


def network_LayerNorm_forward(self, input):
    pass


def network_LayerNorm_load_state_dict(self, *args, **kwargs):
    pass


def network_MultiheadAttention_forward(self, *args, **kwargs):
    pass


def network_MultiheadAttention_load_state_dict(self, *args, **kwargs):
    pass


def process_network_files(names: list[str] | None = None):
    seen_files = set()
    candidates = []
    for root in model_dirs.lora_dirs():
        if not os.path.isdir(root):
            continue
        for filename in shared.walk_files(root, allowed_extensions=[".pt", ".ckpt", ".safetensors"]):
            real = os.path.realpath(filename)
            if real in seen_files:
                continue
            seen_files.add(real)
            candidates.append((root, filename))
    for root, filename in candidates:
        if os.path.isdir(filename):
            continue
        name = os.path.splitext(os.path.basename(filename))[0]
        # if names is provided, only load networks with names in the list
        if names and name not in names:
            continue
        if name in available_networks and os.path.realpath(available_networks[name].filename) != os.path.realpath(filename):
            rel = model_dirs.relpath_from_roots(os.path.abspath(filename), [root])
            root_tag = os.path.basename(os.path.normpath(root)) or "extra"
            alt = os.path.splitext(f"{root_tag}/{rel or os.path.basename(filename)}")[0]
            name = alt if alt not in available_networks else f"{alt}_{len(available_networks)}"
        try:
            entry = network.NetworkOnDisk(name, filename)
        except OSError:  # should catch FileNotFoundError and PermissionError etc.
            errors.report(f"Failed to load network {name} from {filename}", exc_info=True)
            continue

        available_networks[name] = entry

        if entry.alias in available_network_aliases:
            forbidden_network_aliases[entry.alias.lower()] = 1

        available_network_aliases[name] = entry
        available_network_aliases[entry.alias] = entry


def update_available_networks_by_names(names: list[str]):
    process_network_files(names)


def list_available_networks():
    available_networks.clear()
    available_network_aliases.clear()
    forbidden_network_aliases.clear()
    available_network_hash_lookup.clear()
    forbidden_network_aliases.update({"none": 1, "Addams": 1})

    if shared.cmd_opts.lora_dir:
        try:
            os.makedirs(shared.cmd_opts.lora_dir, exist_ok=True)
        except OSError:
            pass

    process_network_files()


re_network_name = re.compile(r"(.*)\s*\([0-9a-fA-F]+\)")


def infotext_pasted(infotext, params):
    if "AddNet Module 1" in [x[1] for x in scripts.scripts_txt2img.infotext_fields]:
        return  # if the other extension is active, it will handle those fields, no need to do anything

    added = []

    for k in params:
        if not k.startswith("AddNet Model "):
            continue

        num = k[13:]

        if params.get("AddNet Module " + num) != "LoRA":
            continue

        name = params.get("AddNet Model " + num)
        if name is None:
            continue

        m = re_network_name.match(name)
        if m:
            name = m.group(1)

        multiplier = params.get("AddNet Weight A " + num, "1.0")

        added.append(f"<lora:{name}:{multiplier}>")

    if added:
        params["Prompt"] += "\n" + "".join(added)


originals: lora_patches.LoraPatches = None

extra_network_lora = None

available_networks = {}
available_network_aliases = {}
loaded_networks = []
loaded_bundle_embeddings = {}
available_network_hash_lookup = {}
forbidden_network_aliases = {}

list_available_networks()
