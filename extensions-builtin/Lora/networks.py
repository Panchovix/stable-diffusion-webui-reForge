from __future__ import annotations
import gradio as gr
import logging
import os
import re
import threading

import lora_patches
import oft_adapters
import network

import torch
from typing import Union

from modules import catalog_scan, devices, model_dirs, shared, sd_models, errors, scripts
import comfy.sd
from modules_forge import anima_remap, lora_hooks, unet_patcher

_CATALOG_LOCK = threading.RLock()


def load_lora_state_dict(filename):
    try:
        model_dirs.ensure_file_volume_available(filename, label="LoRA", fresh=True)
        return lora_hooks.load_lora_state_dict_cached(filename)
    except FileNotFoundError as exc:
        msg = f"LoRA file missing or disconnected (drive may be unmounted): '{filename}' ({exc})"
        logging.warning("[lora] %s", msg)
        if getattr(exc, "errno", None) is not None:
            raise FileNotFoundError(exc.errno, msg, filename) from exc
        raise FileNotFoundError(msg) from exc
    except OSError as exc:
        msg = f"Storage/read failure loading LoRA '{filename}' (drive disconnected, unavailable, or unreadable): {exc}"
        logging.warning("[lora] %s", msg)
        if getattr(exc, "errno", None) is not None:
            raise OSError(exc.errno, msg, filename) from exc
        raise OSError(msg) from exc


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
    if in_model is not None:
        lora, _ = anima_remap.remap_lora_state_dict(lora, in_model, filename=filename)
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
    model_dirs.ensure_file_volume_available(network_on_disk.filename, label="LoRA", fresh=True)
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

    cur_networks = available_networks
    cur_aliases = available_network_aliases
    cur_forbidden = forbidden_network_aliases
    unavailable_networks = []
    for name in names:
        if name.lower() in cur_forbidden and cur_networks.get(name) is None:
            unavailable_networks.append(name)
        elif cur_aliases.get(name) is None:
            unavailable_networks.append(name)

    if unavailable_networks:
        update_available_networks_by_names(unavailable_networks)

    cur_networks = available_networks
    cur_aliases = available_network_aliases
    cur_forbidden = forbidden_network_aliases
    networks_on_disk = [cur_networks.get(name, None) if name.lower() in cur_forbidden else cur_aliases.get(name, None) for name in names]
    if any(x is None for x in networks_on_disk):
        list_available_networks()
        cur_networks = available_networks
        cur_aliases = available_network_aliases
        cur_forbidden = forbidden_network_aliases
        networks_on_disk = [cur_networks.get(name, None) if name.lower() in cur_forbidden else cur_aliases.get(name, None) for name in names]

    unet_mults = unet_multipliers if unet_multipliers is not None else [1.0] * len(names)
    te_mults = te_multipliers if te_multipliers is not None else [1.0] * len(names)

    failed_to_load_networks = []
    compiled_lora_targets = []
    for i, (network_on_disk, name) in enumerate(zip(networks_on_disk, names)):
        if network_on_disk is None:
            failed_to_load_networks.append(name)
            continue
        if not model_dirs.is_path_volume_available(network_on_disk.filename, fresh=True):
            logging.warning(
                "[lora] Skipping LoRA '%s' at '%s': volume or origin is currently unavailable or timed out.",
                name,
                network_on_disk.filename,
            )
            failed_to_load_networks.append(name)
            continue
        try:
            net = load_network(name, network_on_disk)
            network_on_disk.read_hash()
        except OSError as e:
            logging.warning(
                "[lora] LoRA '%s' at '%s' is missing or unreadable (drive may be disconnected): %s",
                name,
                network_on_disk.filename,
                e,
            )
            errors.display(e, f"loading network {network_on_disk.filename} (missing/disconnected)")
            failed_to_load_networks.append(name)
            continue
        except Exception as e:
            errors.display(e, f"loading network {network_on_disk.filename}")
            failed_to_load_networks.append(name)
            continue
        net.mentioned_name = name
        loaded_networks.append(net)
        if i < len(unet_mults) and i < len(te_mults):
            compiled_lora_targets.append([network_on_disk.filename, unet_mults[i], te_mults[i]])

    if failed_to_load_networks:
        print(f"Networks not found or unavailable: {', '.join(failed_to_load_networks)}")

    remap_tag = anima_remap.lora_remap_cache_key(getattr(getattr(current_sd, "forge_objects_original", None), "unet", None))
    compiled_lora_targets_hash = str(compiled_lora_targets) if not remap_tag else f"{compiled_lora_targets}|{remap_tag}"

    if current_sd.current_lora_hash == compiled_lora_targets_hash:
        return

    current_sd.forge_objects.unet = current_sd.forge_objects_original.unet
    current_sd.forge_objects.clip = current_sd.forge_objects_original.clip

    current_sd.lora_matched_keys = {}
    applied_targets = []
    for filename, strength_model, strength_clip in compiled_lora_targets:
        try:
            lora_sd = load_lora_state_dict(filename)
        except OSError as e:
            errors.display(e, f"loading LoRA weights {filename}")
            continue
        before = patch_count(current_sd.forge_objects)
        current_sd.forge_objects.unet, current_sd.forge_objects.clip = load_lora_for_models(
            current_sd.forge_objects.unet, current_sd.forge_objects.clip, lora_sd, strength_model, strength_clip, filename=filename)
        current_sd.lora_matched_keys[filename] = patch_count(current_sd.forge_objects) - before
        applied_targets.append([filename, strength_model, strength_clip])
        if getattr(current_sd, 'family', None) is not None:
            print(f"LoRA {os.path.basename(filename)}: {current_sd.lora_matched_keys[filename]} keys match the model")

    current_sd.current_lora_hash = str(applied_targets) if not remap_tag else f"{applied_targets}|{remap_tag}"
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


def _scan_network_entries(names: list[str] | None = None, *, prune_others: bool = False):
    seen_files = set()
    entries = []
    busy_origins = []
    opts = getattr(shared, "opts", None)
    skip_hidden = not getattr(opts, "list_hidden_files", True)
    names_set = set(names) if names else None

    def _build_lora_entry(origin, filename, heartbeat, resolved_origin):
        base_name = os.path.splitext(os.path.basename(filename))[0]
        if names_set is not None and base_name not in names_set:
            return None
        heartbeat()
        if os.path.islink(filename) and not os.path.exists(filename):
            return None
        real = os.path.realpath(filename)
        heartbeat()
        local_hash_lookup = {}
        entry = network.NetworkOnDisk(base_name, filename, hash_lookup=local_hash_lookup, realpath=real)
        heartbeat()
        return (origin, filename, real, entry)

    task_key_extra = ("lora_names", tuple(sorted(names_set))) if names_set is not None else "lora_full"
    scan_results = catalog_scan.scan_file_origins(
        "lora",
        model_dirs.lora_dirs(),
        allowed_extensions=[".pt", ".ckpt", ".safetensors"],
        skip_hidden=skip_hidden,
        warn_unavailable=True,
        prune_others=prune_others,
        entry_builder=_build_lora_entry,
        task_key_extra=task_key_extra,
    )
    for res in scan_results:
        if res.status == "timeout" and res.code == "pool_busy":
            busy_origins.append(res.origin)
            continue
        if res.status not in ("ok", "partial_error"):
            continue
        for root, filename, real, entry in res.items:
            if real in seen_files:
                continue
            seen_files.add(real)
            entries.append((root, filename, real, entry))
    return entries, busy_origins


def _entry_realpath(entry) -> str:
    return getattr(entry, "_realpath", None) or entry.filename


def _populate_network_dicts(
    built_entries,
    target_networks,
    target_aliases,
    target_hash_lookup,
    target_forbidden,
):
    for root, filename, real, entry in built_entries:
        name = entry.name
        if name in target_networks and _entry_realpath(target_networks[name]) != real:
            rel = model_dirs.relpath_from_roots(os.path.abspath(filename), [root])
            root_tag = os.path.basename(os.path.normpath(root)) or "extra"
            alt = os.path.splitext(f"{root_tag}/{rel or os.path.basename(filename)}")[0]
            new_name = alt if alt not in target_networks else f"{alt}_{len(target_networks)}"
            old_name = entry.name
            entry.name = new_name
            if 'ss_output_name' not in entry.metadata and entry.alias == old_name:
                entry.alias = new_name
            name = new_name

        target_networks[name] = entry
        if entry.shorthash:
            target_hash_lookup[entry.shorthash] = entry

        if entry.alias in target_aliases:
            if _entry_realpath(target_aliases[entry.alias]) != real:
                target_forbidden[entry.alias.lower()] = 1

        target_aliases[name] = entry
        target_aliases[entry.alias] = entry


def process_network_files(names: list[str] | None = None):
    global available_networks, available_network_aliases, available_network_hash_lookup, forbidden_network_aliases

    is_full = names is None
    build_seq = catalog_scan.begin_catalog_build("lora") if is_full else 0
    built_entries, _busy_origins = _scan_network_entries(names=names, prune_others=is_full)
    with _CATALOG_LOCK:
        base_networks = dict(available_networks)
        base_aliases = dict(available_network_aliases)
        base_hash_lookup = dict(available_network_hash_lookup)
        base_forbidden = dict(forbidden_network_aliases)

    staged_networks = dict(base_networks)
    staged_aliases = dict(base_aliases)
    staged_hash_lookup = dict(base_hash_lookup)
    staged_forbidden = dict(base_forbidden)
    _populate_network_dicts(
        built_entries,
        staged_networks,
        staged_aliases,
        staged_hash_lookup,
        staged_forbidden,
    )

    def _publish_merge():
        global available_networks, available_network_aliases, available_network_hash_lookup, forbidden_network_aliases
        with _CATALOG_LOCK:
            new_networks = dict(available_networks)
            new_aliases = dict(available_network_aliases)
            new_hash_lookup = dict(available_network_hash_lookup)
            new_forbidden = dict(forbidden_network_aliases)
            for k, v in staged_networks.items():
                if k not in base_networks or base_networks[k] is not v:
                    new_networks[k] = v
            for k, v in staged_aliases.items():
                if k not in base_aliases or base_aliases[k] is not v:
                    new_aliases[k] = v
            for k, v in staged_hash_lookup.items():
                if k not in base_hash_lookup or base_hash_lookup[k] is not v:
                    new_hash_lookup[k] = v
            for k, v in staged_forbidden.items():
                if k not in base_forbidden:
                    new_forbidden[k] = v
            available_networks = new_networks
            available_network_aliases = new_aliases
            available_network_hash_lookup = new_hash_lookup
            forbidden_network_aliases = new_forbidden

    if is_full:
        catalog_scan.publish_catalog_if_latest("lora", build_seq, _publish_merge)
    else:
        _publish_merge()


def update_available_networks_by_names(names: list[str]):
    process_network_files(names)


def list_available_networks():
    global available_networks, available_network_aliases, available_network_hash_lookup, forbidden_network_aliases

    build_seq = catalog_scan.begin_catalog_build("lora")
    prev_networks = available_networks

    if shared.cmd_opts.lora_dir:
        lora_probe = model_dirs.probe_path(shared.cmd_opts.lora_dir, check_write=False, role="lora")
        if lora_probe.code == "missing":
            if model_dirs.safe_makedirs_if_available(shared.cmd_opts.lora_dir, label="lora dir"):
                model_dirs.invalidate_probe_cache(clear_scan_state=False)

    built_entries, busy_origins = _scan_network_entries(names=None, prune_others=True)
    new_networks = {}
    new_aliases = {}
    new_hash_lookup = {}
    new_forbidden = {"none": 1, "Addams": 1}
    _populate_network_dicts(
        built_entries,
        new_networks,
        new_aliases,
        new_hash_lookup,
        new_forbidden,
    )

    if busy_origins:
        seen_real = {_entry_realpath(entry) for entry in new_networks.values()}
        for prev_name, prev_entry in prev_networks.items():
            if model_dirs.matching_root(prev_entry.filename, busy_origins) is None:
                continue
            if not model_dirs.is_path_volume_available(prev_entry.filename, fresh=False):
                continue
            prev_real = _entry_realpath(prev_entry)
            if prev_real in seen_real:
                continue
            seen_real.add(prev_real)
            if prev_name not in new_networks:
                new_networks[prev_name] = prev_entry
                if prev_entry.alias in new_aliases:
                    if _entry_realpath(new_aliases[prev_entry.alias]) != prev_real:
                        new_forbidden[prev_entry.alias.lower()] = 1
                new_aliases[prev_name] = prev_entry
                new_aliases[prev_entry.alias] = prev_entry
                if prev_entry.shorthash:
                    new_hash_lookup[prev_entry.shorthash] = prev_entry

    def _publish_networks():
        global available_networks, available_network_aliases, available_network_hash_lookup, forbidden_network_aliases
        with _CATALOG_LOCK:
            available_networks = new_networks
            available_network_aliases = new_aliases
            available_network_hash_lookup = new_hash_lookup
            forbidden_network_aliases = new_forbidden

    catalog_scan.publish_catalog_if_latest("lora", build_seq, _publish_networks)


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
