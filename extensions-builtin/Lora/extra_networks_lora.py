import logging
import re
from modules import errors, extra_networks, model_dirs, shared
import networks


_HOOK_KEYS = ("schedule", "start", "end", "mask", "mask_strength", "area", "uncond")


def _resolve_network_on_disk(name):
    def lookup():
        if name.lower() in networks.forbidden_network_aliases:
            return networks.available_networks.get(name)
        return networks.available_network_aliases.get(name) or networks.available_networks.get(name)

    found = lookup()
    if found is None:
        networks.update_available_networks_by_names([name])
        found = lookup()
    if found is None:
        networks.list_available_networks()
        found = lookup()
    return found


def _infer_subprompt_index(p, name):
    prompts = getattr(p, "all_prompts", None) or []
    if not prompts:
        return None
    parts = re.split(r"\bAND\b", prompts[0])
    if len(parts) <= 1:
        return None
    needle = f"<lora:{name}"
    for idx, part in enumerate(parts):
        if needle in part:
            return idx
    return None


class ExtraNetworkLora(extra_networks.ExtraNetwork):
    def __init__(self):
        super().__init__('lora')

        self.errors = {}
        """mapping of network names to the number of errors the network had during operation"""

    remove_symbols = str.maketrans('', '', ":,")

    def activate(self, p, params_list):
        from modules_forge import lora_hooks

        additional = "None" if getattr(p, "_refiner_lora_active", False) else shared.opts.sd_lora

        self.errors.clear()
        p._lora_hook_specs = []
        p._low_expert_loras = []
        p._low_expert_hook_specs = []
        p._low_only_lora_names = []

        if additional != "None" and additional in networks.available_networks and not any(x for x in params_list if x.items[0] == additional):
            p.all_prompts = [x + f"<lora:{additional}:{shared.opts.extra_networks_default_multiplier}>" for x in p.all_prompts]
            params_list.append(extra_networks.ExtraNetworkParams(items=[additional, shared.opts.extra_networks_default_multiplier]))

        names = []
        te_multipliers = []
        unet_multipliers = []
        dyn_dims = []
        hook_specs = []
        low_hook_specs = []
        hooked_hashes = []
        hooked_te_filenames = set()
        low_static_plan = []
        low_only_filenames = set()
        low_only_hashes = []
        zero_weight_names = set()
        schedules = {}
        is_hr_pass = getattr(p, "is_hr_pass", False)
        for params in params_list:
            assert params.items
            name = params.positional[0]
            expert_raw = params.named.get("expert", "both")
            expert = str(expert_raw).strip().lower()
            if expert not in ("high", "low", "both"):
                raise ValueError(f"LoRA {name}: expert must be 'high', 'low', or 'both', got {expert_raw!r}")
            # loractl and Forge Neo weights: a curve of the diffusion model goes through a hook, numbers stay static
            is_step = lora_hooks.has_step_weights(params)
            curve = None
            if is_step:
                step_te, step_unet = lora_hooks.pass_weights(params, is_hr_pass)
                if isinstance(step_unet, lora_hooks.StepCurve):
                    curve, step_unet = step_unet, 1.0
            is_hooked = curve is not None or any(k in params.named for k in _HOOK_KEYS)

            if not is_hooked:
                if is_step:
                    te_multiplier, unet_multiplier = step_te, step_unet
                else:
                    te_multiplier = float(params.positional[1]) if len(params.positional) > 1 else 1.0
                    te_multiplier = float(params.named.get("te", te_multiplier))

                    unet_multiplier = float(params.positional[2]) if len(params.positional) > 2 else te_multiplier
                    unet_multiplier = float(params.named.get("unet", unet_multiplier))

                dyn_dim = int(params.positional[3]) if len(params.positional) > 3 else None
                dyn_dim = int(params.named["dyn"]) if "dyn" in params.named else dyn_dim

                if expert == "low":
                    net_on_disk = _resolve_network_on_disk(name)
                    if net_on_disk is None:
                        print(f"Networks not found: {name}")
                        continue
                    try:
                        model_dirs.ensure_file_volume_available(net_on_disk.filename, label="LoRA", fresh=True)
                        if not getattr(net_on_disk, "shorthash", None) and callable(getattr(net_on_disk, "read_hash", None)):
                            net_on_disk.read_hash()
                    except OSError as e:
                        logging.warning(
                            "[lora] LoRA '%s' at '%s' is missing or unreadable (drive may be disconnected): %s",
                            name,
                            net_on_disk.filename,
                            e,
                        )
                        errors.display(e, f"loading network {net_on_disk.filename} (missing/disconnected)")
                        self.errors[name] = self.errors.get(name, 0) + 1
                        continue
                    if te_multiplier != 0.0:
                        names.append(name)
                        te_multipliers.append(te_multiplier)
                        unet_multipliers.append(0.0)
                        dyn_dims.append(dyn_dim)
                        low_only_filenames.add(net_on_disk.filename)
                    if unet_multiplier != 0.0:
                        low_static_plan.append(("low", name, net_on_disk, unet_multiplier, dyn_dim))
                        p._low_only_lora_names.append(name)
                    elif te_multiplier == 0.0:
                        zero_weight_names.add(name)
                    low_only_hashes.append((name, net_on_disk.shorthash))
                    continue

                names.append(name)
                te_multipliers.append(te_multiplier)
                unet_multipliers.append(unet_multiplier)
                dyn_dims.append(dyn_dim)
                if expert == "both" and unet_multiplier != 0.0:
                    low_static_plan.append(("both", name, None, unet_multiplier, dyn_dim))
                if te_multiplier == 0.0 and unet_multiplier == 0.0:
                    zero_weight_names.add(name)
                continue

            net_on_disk = _resolve_network_on_disk(name)
            if net_on_disk is None:
                print(f"Networks not found: {name}")
                continue

            if is_step:
                te_multiplier, unet_multiplier = step_te, step_unet
            else:
                base_te = float(params.positional[1]) if len(params.positional) > 1 else 1.0
                te_multiplier = float(params.named.get("te", base_te))
                unet_multiplier = float(params.named.get("unet", float(params.positional[2]) if len(params.positional) > 2 else te_multiplier))
            dyn_dim = int(params.positional[3]) if len(params.positional) > 3 else None
            dyn_dim = int(params.named["dyn"]) if "dyn" in params.named else dyn_dim
            sched_steps = (getattr(p, "hr_second_pass_steps", 0) or getattr(p, "steps", None)) if is_hr_pass else getattr(p, "steps", None)
            keyframes = None
            if curve is None:
                keyframes = lora_hooks.parse_lora_schedule(
                    schedule=params.named.get("schedule"),
                    start=params.named.get("start"),
                    end=params.named.get("end"),
                    base_weight=1.0,
                    total_steps=sched_steps,
                )
            mask_spec = params.named.get("mask")
            mask_strength = float(params.named.get("mask_strength", 1.0))
            set_cond_area = params.named.get("area", "default")
            default_uncond = "false" if mask_spec is not None else "true"
            apply_to_uncond = str(params.named.get("uncond", default_uncond)).strip().lower() not in ("false", "0", "no", "off")
            subprompt_index = int(params.named["subprompt"]) if "subprompt" in params.named else _infer_subprompt_index(p, getattr(params, "refiner_source_name", name))

            try:
                model_dirs.ensure_file_volume_available(net_on_disk.filename, label="LoRA", fresh=True)
                if not getattr(net_on_disk, "shorthash", None) and callable(getattr(net_on_disk, "read_hash", None)):
                    net_on_disk.read_hash()
                mask_te_notice = False
                if mask_spec is not None and te_multiplier != 0.0:
                    model_dirs.ensure_file_volume_available(net_on_disk.filename, label="LoRA", fresh=True)
                    lora_sd = lora_hooks.load_lora_state_dict(net_on_disk.filename)
                    mask_te_notice = any(k.startswith(("lora_te", "text_encoder", "clip_")) or ".text_model." in k for k in lora_sd)
                model_dirs.ensure_file_volume_available(net_on_disk.filename, label="LoRA", fresh=True)
                active_unet = getattr(getattr(getattr(p, "sd_model", None), "forge_objects", None), "unet", None)
                hook_group = lora_hooks.build_lora_hook_group(
                    net_on_disk.filename,
                    strength_model=unet_multiplier,
                    strength_clip=0.0,
                    keyframes=keyframes,
                    curve=curve,
                    total_steps=sched_steps,
                    model=active_unet,
                )
                low_hg = None
                if expert in ("low", "both"):
                    low_hg = hook_group if expert == "low" else lora_hooks.build_lora_hook_group(
                        net_on_disk.filename,
                        strength_model=unet_multiplier,
                        strength_clip=0.0,
                        keyframes=keyframes,
                        curve=curve,
                        total_steps=sched_steps,
                        model=active_unet,
                    )
            except OSError as e:
                logging.warning(
                    "[lora] LoRA '%s' at '%s' is missing or unreadable (drive may be disconnected): %s",
                    name,
                    net_on_disk.filename,
                    e,
                )
                errors.display(e, f"loading network {net_on_disk.filename} (missing/disconnected)")
                self.errors[name] = self.errors.get(name, 0) + 1
                continue

            if curve is not None:
                schedules[name.translate(self.remove_symbols)] = str(curve)
                if any(k in params.named for k in ("schedule", "start", "end")):
                    from modules_forge import native_pipeline
                    msg = f"LoRA {name}: its step weights replace schedule=, start= and end="
                    native_pipeline.notice(p, msg)
                    if hasattr(p, "comment"):
                        p.comment(msg)

            if mask_spec is None and te_multiplier != 0.0:
                names.append(name)
                te_multipliers.append(te_multiplier)
                unet_multipliers.append(0.0)
                dyn_dims.append(dyn_dim)
                hooked_te_filenames.add(net_on_disk.filename)
            elif mask_te_notice:
                from modules_forge import native_pipeline
                msg = f"LoRA {name}: mask= applies to the diffusion model only, text encoder weights skipped"
                native_pipeline.notice(p, msg)
                if hasattr(p, "comment"):
                    p.comment(msg)

            def make_hook_spec(group):
                return lora_hooks.LoraHookSpec(
                    name=name,
                    filename=net_on_disk.filename,
                    hook_group=group,
                    mask_spec=mask_spec,
                    mask_strength=mask_strength,
                    set_cond_area=set_cond_area,
                    apply_to_uncond=apply_to_uncond,
                    subprompt_index=subprompt_index,
                )

            if expert in ("high", "both"):
                hook_specs.append(make_hook_spec(hook_group))
            if expert in ("low", "both"):
                low_hook_specs.append(make_hook_spec(low_hg))
                if expert == "low":
                    p._low_only_lora_names.append(name)
            hooked_hashes.append((name, net_on_disk.shorthash))

        networks.load_networks(names, te_multipliers, unet_multipliers, dyn_dims)
        if hook_specs:
            lora_hooks.attach_lora_hooks(p, hook_specs)
        p._low_expert_hook_specs = low_hook_specs

        by_name = {}
        for item in networks.loaded_networks:
            by_name.setdefault(item.mentioned_name, []).append(item.network_on_disk)
        for _target, lname, net_disk, lmult, ldyn in low_static_plan:
            if net_disk is None:
                queue = by_name.get(lname)
                net_disk = queue.pop(0) if queue else None
            if net_disk is not None:
                p._low_expert_loras.append((lname, net_disk.filename, lmult, ldyn, net_disk.shorthash))

        matched = getattr(shared.sd_model, "lora_matched_keys", {})
        unmatched = [
            item.mentioned_name for item in networks.loaded_networks
            if matched.get(item.network_on_disk.filename) == 0
            and item.network_on_disk.filename not in hooked_te_filenames
            and item.network_on_disk.filename not in low_only_filenames
            and item.mentioned_name not in zero_weight_names
        ]
        if unmatched:
            from modules_forge import families, native_pipeline
            family = getattr(shared.sd_model, "family", None) or families.describe(shared.sd_model.forge_objects.unet.model.model_config)
            for name in unmatched:
                native_pipeline.notice(p, f"LoRA {name} has no matching keys for {native_pipeline.label(family)}: skipped")
            noted = [x for x in (p.extra_generation_params.get("No effect on this family") or "").split(", ") if x]
            p.extra_generation_params["No effect on this family"] = ", ".join(dict.fromkeys(noted + [f"LoRA {name}" for name in unmatched]))

        if shared.opts.lora_add_hashes_to_infotext:
            if not getattr(p, "is_hr_pass", False) or not hasattr(p, "lora_hashes"):
                p.lora_hashes = {}

            for item in networks.loaded_networks:
                if item.network_on_disk.shorthash and item.mentioned_name:
                    p.lora_hashes[item.mentioned_name.translate(self.remove_symbols)] = item.network_on_disk.shorthash

            for hname, shorthash in hooked_hashes + low_only_hashes:
                if shorthash and hname:
                    p.lora_hashes[hname.translate(self.remove_symbols)] = shorthash

            if p.lora_hashes:
                p.extra_generation_params["Lora hashes"] = ', '.join(f'{k}: {v}' for k, v in p.lora_hashes.items())

        if not is_hr_pass or not hasattr(p, "lora_schedules"):
            p.lora_schedules = {}
        for key, text in schedules.items():
            if not is_hr_pass:
                p.lora_schedules[key] = text
            elif p.lora_schedules.get(key) != text:
                p.lora_schedules[f"{key} hr"] = text
        if p.lora_schedules:
            p.extra_generation_params["Lora schedule"] = "; ".join(f"{k}={v}" for k, v in p.lora_schedules.items())
        else:
            p.extra_generation_params.pop("Lora schedule", None)

    def deactivate(self, p):
        if self.errors:
            p.comment("Networks with errors: " + ", ".join(f"{k} ({v})" for k, v in self.errors.items()))

            self.errors.clear()
