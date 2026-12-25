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


def _sdnq_sidechannel_targets(patcher, lora_mode: str) -> dict[str, torch.nn.Module]:
    from modules_forge import sdnq_ops

    if patcher is None or str(lora_mode or "auto").strip().lower() == "requantize":
        return {}
    root = getattr(patcher, "model", None)
    if root is None or not hasattr(root, "named_modules"):
        return {}
    targets = {}
    for name, mod in root.named_modules():
        if sdnq_ops.should_use_sidechannel(mod, lora_mode):
            full_key = f"{name}.weight" if name else "weight"
            targets[full_key] = mod
    return targets


def _has_sdnq_layers(forge_objects) -> bool:
    if forge_objects is None:
        return False
    from comfy.quant_ops import QuantizedTensor
    for obj in (getattr(forge_objects, "unet", None), getattr(forge_objects, "clip", None)):
        patcher = getattr(obj, "patcher", obj)
        root = getattr(patcher, "model", None)
        if root is None or not hasattr(root, "modules"):
            continue
        for mod in root.modules():
            w = getattr(mod, "weight", None)
            if isinstance(w, QuantizedTensor) and w._layout_cls == "SDNQLayout":
                return True
    return False


def _split_sdnq_sidechannel_lora(in_model, in_clip, lora, strength_model, strength_clip):
    lora_mode = str(getattr(shared.opts, "sdnq_lora_mode", "auto") or "auto").strip().lower()
    if lora_mode == "requantize":
        return lora, {}, {}

    model_targets = _sdnq_sidechannel_targets(in_model, lora_mode) if (in_model is not None and strength_model != 0) else {}
    clip_patcher = getattr(in_clip, "patcher", None) if (in_clip is not None and strength_clip != 0) else None
    clip_targets = _sdnq_sidechannel_targets(clip_patcher, lora_mode) if clip_patcher is not None else {}
    if not model_targets and not clip_targets:
        return lora, {}, {}

    import comfy.lora
    import comfy.lora_convert
    import comfy.weight_adapter as weight_adapter
    from comfy.weight_adapter.lora import LoRAAdapter

    converted_lora = comfy.lora_convert.convert_lora(lora)
    key_map = {}
    if in_model is not None and model_targets:
        key_map = comfy.lora.model_lora_keys_unet(in_model.model, key_map)
    if in_clip is not None and clip_targets:
        key_map = comfy.lora.model_lora_keys_clip(in_clip.cond_stage_model, key_map)

    other_adapters = tuple(cls for cls in weight_adapter.adapters if cls is not LoRAAdapter)
    model_sc: dict[str, list[tuple]] = {}
    clip_sc: dict[str, list[tuple]] = {}
    consumed_keys: set[str] = set()

    for x, target_key in key_map.items():
        if not isinstance(target_key, str):
            continue
        is_model_target = target_key in model_targets
        is_clip_target = (not is_model_target) and (target_key in clip_targets)
        if not is_model_target and not is_clip_target:
            continue

        # Any DoRA, diff/norm/set, reshape, or Tucker mid weight stays on Tier 2 requantization.
        if (
            f"{x}.dora_scale" in converted_lora
            or f"{x}.w_norm" in converted_lora
            or f"{x}.diff" in converted_lora
            or f"{x}.set_weight" in converted_lora
            or f"{x}.reshape_weight" in converted_lora
            or f"{x}.lora_mid.weight" in converted_lora
        ):
            continue

        alpha_name = f"{x}.alpha"
        alpha = converted_lora[alpha_name].item() if alpha_name in converted_lora else None

        per_key_loaded: set[str] = set()
        adapter = LoRAAdapter.load(x, converted_lora, alpha, None, per_key_loaded)
        if adapter is None:
            continue

        # Ensure no non-LoRA adapter (LoHa, LoKr, OFT, BOFT, GLoRA, etc.) also claims this prefix.
        if any(other_cls.load(x, converted_lora, alpha, None, set()) is not None for other_cls in other_adapters):
            continue

        mat1, mat2, alpha_val, mid, dora_scale, reshape = adapter.weights
        if mid is not None or dora_scale is not None or reshape is not None:
            continue

        if mat1.ndim == 4 and mat1.shape[2:] == (1, 1):
            up_shape = (mat1.shape[0], mat1.shape[1])
        elif mat1.ndim == 2:
            up_shape = (mat1.shape[0], mat1.shape[1])
        else:
            continue

        if mat2.ndim == 4 and mat2.shape[2:] == (1, 1):
            down_shape = (mat2.shape[0], mat2.shape[1])
        elif mat2.ndim == 2:
            down_shape = (mat2.shape[0], mat2.shape[1])
        else:
            continue

        out_dim, rank_up = up_shape
        rank_down, in_dim = down_shape
        if rank_up != rank_down or rank_down <= 0:
            continue

        target_mod = model_targets[target_key] if is_model_target else clip_targets[target_key]
        if tuple(target_mod.weight.shape) != (out_dim, in_dim):
            continue

        scale = (float(alpha_val) / float(rank_down)) if alpha_val is not None else 1.0
        strength = float(strength_model if is_model_target else strength_clip)
        pair = (mat1, mat2, strength * scale)
        if is_model_target:
            model_sc.setdefault(target_key, []).append(pair)
        else:
            clip_sc.setdefault(target_key, []).append(pair)

        consumed_keys.update(per_key_loaded)
        if alpha_name in converted_lora:
            consumed_keys.add(alpha_name)

    if not consumed_keys:
        return lora, {}, {}

    remaining_lora = {k: v for k, v in converted_lora.items() if k not in consumed_keys}
    return remaining_lora, model_sc, clip_sc


def load_lora_for_models(model, clip, lora, strength_model, strength_clip, filename=None):
    if strength_model == 0 and strength_clip == 0:
        return model, clip
    in_model = model if strength_model != 0 else None
    in_clip = clip if strength_clip != 0 else None
    if in_model is not None:
        lora, _ = anima_remap.remap_lora_state_dict(lora, in_model, filename=filename)
    # comfy takes no file name: the new patch tuples get it as their 6th element, which comfy does not read
    oft_adapters.install_oft_adapters()
    remaining_lora, model_sc, clip_sc = _split_sdnq_sidechannel_lora(
        in_model, in_clip, lora, strength_model, strength_clip
    )
    if remaining_lora or (not model_sc and not clip_sc):
        patchers = (in_model, getattr(in_clip, 'patcher', None))
        before = [unet_patcher.patch_counts(patcher) if patcher is not None else {} for patcher in patchers]
        out_model, out_clip = comfy.sd.load_lora_for_models(in_model, in_clip, remaining_lora, strength_model, strength_clip)
        for patcher, counts in zip((out_model, getattr(out_clip, 'patcher', None)), before):
            if patcher is not None:
                oft_adapters.sanitize_oft_boft_patches(patcher)
                unet_patcher.tag_patches(patcher, counts, filename)
    else:
        out_model = in_model.clone() if in_model is not None else None
        out_clip = in_clip.clone() if in_clip is not None else None
    if model_sc or clip_sc:
        from modules_forge import sdnq_ops
        if out_model is not None and model_sc:
            sdnq_ops.attach_sidechannel_loras(out_model, model_sc)
        if out_clip is not None and clip_sc:
            sdnq_ops.attach_sidechannel_loras(out_clip, clip_sc)
    return (out_model if strength_model != 0 else model), (out_clip if strength_clip != 0 else clip)


def load_network(name, network_on_disk):
    model_dirs.ensure_file_volume_available(network_on_disk.filename, label="LoRA", fresh=True)
    net = network.Network(name, network_on_disk)
    net.mtime = os.path.getmtime(network_on_disk.filename)

    return net


def purge_networks_from_memory():
    lora_hooks.purge_lora_state_dict_cache()


def patch_count(forge_objects):
    from modules_forge import sdnq_ops
    patchers = (forge_objects.unet, getattr(forge_objects.clip, 'patcher', None))
    total = sum(len(patches) for patcher in patchers if patcher is not None for patches in patcher.patches.values())
    total += sum(sdnq_ops.sidechannel_key_count(patcher) for patcher in patchers if patcher is not None)
    return total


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
    sdnq_mode_tag = (
        f"sdnq:{getattr(shared.opts, 'sdnq_lora_mode', 'auto')}"
        if _has_sdnq_layers(getattr(current_sd, "forge_objects_original", None))
        else ""
    )
    hash_suffix = "|".join(tag for tag in (remap_tag, sdnq_mode_tag) if tag)
    compiled_lora_targets_hash = str(compiled_lora_targets) if not hash_suffix else f"{compiled_lora_targets}|{hash_suffix}"

    if current_sd.current_lora_hash == compiled_lora_targets_hash:
        return

    current_sd.forge_objects.unet = current_sd.forge_objects_original.unet
    current_sd.forge_objects.clip = current_sd.forge_objects_original.clip
    if not compiled_lora_targets:
        from modules_forge import sdnq_ops
        for _p in (current_sd.forge_objects.unet, getattr(current_sd.forge_objects.clip, 'patcher', None)):
            if _p is not None and sdnq_ops.sidechannel_key_count(_p) > 0:
                sdnq_ops.clear_sidechannel_loras(_p)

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

    current_sd.current_lora_hash = str(applied_targets) if not hash_suffix else f"{applied_targets}|{hash_suffix}"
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

    for lora_dir in model_dirs.cmd_dir_list("lora_dir"):
        lora_probe = model_dirs.probe_path(lora_dir, check_write=False, role="lora")
        if lora_probe.code == "missing":
            if model_dirs.safe_makedirs_if_available(lora_dir, label="lora dir"):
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
