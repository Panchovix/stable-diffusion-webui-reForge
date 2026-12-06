import re
from modules import extra_networks, shared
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
        additional = shared.opts.sd_lora

        self.errors.clear()
        p._lora_hook_specs = []

        if additional != "None" and additional in networks.available_networks and not any(x for x in params_list if x.items[0] == additional):
            p.all_prompts = [x + f"<lora:{additional}:{shared.opts.extra_networks_default_multiplier}>" for x in p.all_prompts]
            params_list.append(extra_networks.ExtraNetworkParams(items=[additional, shared.opts.extra_networks_default_multiplier]))

        names = []
        te_multipliers = []
        unet_multipliers = []
        dyn_dims = []
        hook_specs = []
        hooked_hashes = []
        hooked_te_filenames = set()
        for params in params_list:
            assert params.items
            name = params.positional[0]
            is_at_sched = len(params.positional) > 1 and "@" in str(params.positional[1])
            is_hooked = is_at_sched or any(k in params.named for k in _HOOK_KEYS)

            if not is_hooked:
                names.append(name)

                te_multiplier = float(params.positional[1]) if len(params.positional) > 1 else 1.0
                te_multiplier = float(params.named.get("te", te_multiplier))

                unet_multiplier = float(params.positional[2]) if len(params.positional) > 2 else te_multiplier
                unet_multiplier = float(params.named.get("unet", unet_multiplier))

                dyn_dim = int(params.positional[3]) if len(params.positional) > 3 else None
                dyn_dim = int(params.named["dyn"]) if "dyn" in params.named else dyn_dim

                te_multipliers.append(te_multiplier)
                unet_multipliers.append(unet_multiplier)
                dyn_dims.append(dyn_dim)
                continue

            from modules_forge import lora_hooks

            net_on_disk = _resolve_network_on_disk(name)
            if net_on_disk is None:
                print(f"Networks not found: {name}")
                continue
            if not getattr(net_on_disk, "shorthash", None) and callable(getattr(net_on_disk, "read_hash", None)):
                net_on_disk.read_hash()

            base_te = 1.0 if is_at_sched else (float(params.positional[1]) if len(params.positional) > 1 else 1.0)
            te_multiplier = float(params.named.get("te", base_te))
            unet_multiplier = float(params.named.get("unet", float(params.positional[2]) if len(params.positional) > 2 else te_multiplier))
            dyn_dim = int(params.positional[3]) if len(params.positional) > 3 else None
            dyn_dim = int(params.named["dyn"]) if "dyn" in params.named else dyn_dim
            sched_str = str(params.positional[1]) if is_at_sched else params.named.get("schedule")
            sched_steps = (getattr(p, "hr_second_pass_steps", 0) or getattr(p, "steps", None)) if getattr(p, "is_hr_pass", False) else getattr(p, "steps", None)
            keyframes = lora_hooks.parse_lora_schedule(
                schedule=sched_str,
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
            subprompt_index = int(params.named["subprompt"]) if "subprompt" in params.named else _infer_subprompt_index(p, name)
            if mask_spec is None and te_multiplier != 0.0:
                names.append(name)
                te_multipliers.append(te_multiplier)
                unet_multipliers.append(0.0)
                dyn_dims.append(dyn_dim)
                hooked_te_filenames.add(net_on_disk.filename)
            elif mask_spec is not None and te_multiplier != 0.0:
                lora_sd = lora_hooks.load_lora_state_dict(net_on_disk.filename)
                if any(k.startswith(("lora_te", "text_encoder", "clip_")) or ".text_model." in k for k in lora_sd):
                    from modules_forge import native_pipeline
                    msg = f"LoRA {name}: mask= applies to the diffusion model only, text encoder weights skipped"
                    native_pipeline.notice(p, msg)
                    if hasattr(p, "comment"):
                        p.comment(msg)
            hook_group = lora_hooks.build_lora_hook_group(
                net_on_disk.filename,
                strength_model=unet_multiplier,
                strength_clip=0.0,
                keyframes=keyframes,
            )
            hook_specs.append(
                lora_hooks.LoraHookSpec(
                    name=name,
                    filename=net_on_disk.filename,
                    hook_group=hook_group,
                    mask_spec=mask_spec,
                    mask_strength=mask_strength,
                    set_cond_area=set_cond_area,
                    apply_to_uncond=apply_to_uncond,
                    subprompt_index=subprompt_index,
                )
            )
            hooked_hashes.append((name, net_on_disk.shorthash))

        networks.load_networks(names, te_multipliers, unet_multipliers, dyn_dims)
        if hook_specs:
            from modules_forge import lora_hooks
            lora_hooks.attach_lora_hooks(p, hook_specs)

        matched = getattr(shared.sd_model, "lora_matched_keys", {})
        unmatched = [item.mentioned_name for item in networks.loaded_networks if matched.get(item.network_on_disk.filename) == 0 and item.network_on_disk.filename not in hooked_te_filenames]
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

            for hname, shorthash in hooked_hashes:
                if shorthash and hname:
                    p.lora_hashes[hname.translate(self.remove_symbols)] = shorthash

            if p.lora_hashes:
                p.extra_generation_params["Lora hashes"] = ', '.join(f'{k}: {v}' for k, v in p.lora_hashes.items())

    def deactivate(self, p):
        if self.errors:
            p.comment("Networks with errors: " + ", ".join(f"{k} ({v})" for k, v in self.errors.items()))

            self.errors.clear()
