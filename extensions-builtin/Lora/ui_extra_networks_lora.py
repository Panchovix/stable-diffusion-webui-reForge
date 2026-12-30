import os
from types import SimpleNamespace

import network
import networks

from modules import model_dirs, shared, ui_extra_networks
from modules.ui_extra_networks import quote_js
from ui_edit_user_metadata import LoraUserMetadataEditor, normalize_sd_version


def _filter_model():
    from modules import sd_models

    # Listing cards, including after a sidecar edit, must never trigger a model load.
    loaded = sd_models.model_data.sd_model
    if not getattr(shared.opts, "lora_preset_filter", False):
        return loaded
    selected = shared.opts.sd_model_checkpoint
    if not selected:
        return loaded
    info = sd_models.checkpoint_aliases.get(selected)
    if not info:
        return None
    if getattr(getattr(loaded, "sd_checkpoint_info", None), "filename", None) == info.filename:
        return loaded
    family = getattr(info, "family", None) or getattr(info, "catalog_family", None)
    if not family:
        return None
    if family.sampling_mode == "native":
        return SimpleNamespace(family=family)
    cls = family.cls
    if cls.startswith("SD15"):
        return SimpleNamespace(is_sd1=True)
    if cls == "SD20":
        return SimpleNamespace(is_sd2=True)
    if cls.startswith("SDXL") or cls in ("SSD1B", "Segmind_Vega", "KOALA_700M", "KOALA_1B"):
        return SimpleNamespace(is_sdxl=True)
    return None


class ExtraNetworksPageLora(ui_extra_networks.ExtraNetworksPage):
    def __init__(self):
        super().__init__('Lora')

    @property
    def cards_revision(self):
        # The lazy page must track the same model as create_item. In deferred
        # mode the loaded family can change without another options event.
        model = None if shared.opts.lora_show_all else _filter_model()
        if model is None:
            return ("all",)
        family = getattr(model, "family", None)
        return (
            getattr(family, "name", None), getattr(family, "label", None),
            getattr(family, "cls", None), getattr(family, "sampling_mode", None),
            getattr(model, "is_sd1", False), getattr(model, "is_sd2", False),
            getattr(model, "is_sdxl", False), tuple(shared.opts.lora_hide_unknown_for_versions or ()),
        )

    def refresh(self):
        model_dirs.invalidate_probe_cache()
        networks.list_available_networks()
        ui_extra_networks.refresh_allowed_dirs()

    def create_item(self, name, index=None, enable_filter=True):
        lora_on_disk = networks.available_networks.get(name)
        if lora_on_disk is None:
            return

        path, ext = os.path.splitext(lora_on_disk.filename)

        alias = lora_on_disk.get_alias()

        search_terms = [self.search_terms_from_path(lora_on_disk.filename)]
        if lora_on_disk.hash:
            search_terms.append(lora_on_disk.hash)
        item = {
            "name": name,
            "filename": lora_on_disk.filename,
            "shorthash": lora_on_disk.shorthash,
            "preview": self.find_preview(path) or self.find_embedded_preview(path, name, lora_on_disk.metadata),
            "description": self.find_description(path),
            "search_terms": search_terms,
            "local_preview": f"{path}.{shared.opts.samples_format}",
            "metadata": lora_on_disk.metadata,
            "sort_keys": {'default': index, **self.get_sort_keys(lora_on_disk.filename)},
            "sd_version": lora_on_disk.sd_version.name,
        }

        self.read_user_metadata(item)
        if lora_on_disk.family:
            item["description"] = f"[{lora_on_disk.family}] {item['description'] or ''}".rstrip()
            search_terms.append(lora_on_disk.family)
        activation_text = item["user_metadata"].get("activation text")
        preferred_weight = item["user_metadata"].get("preferred weight", 0.0)
        item["prompt"] = quote_js(f"<lora:{alias}:") + " + " + (str(preferred_weight) if preferred_weight else "opts.extra_networks_default_multiplier") + " + " + quote_js(">")

        if activation_text:
            item["prompt"] += " + " + quote_js(" " + activation_text)

        negative_prompt = item["user_metadata"].get("negative text")
        item["negative_prompt"] = quote_js("")
        if negative_prompt:
            item["negative_prompt"] = quote_js('(' + negative_prompt + ':1)')

        canonical = normalize_sd_version(item["user_metadata"].get("sd version"))
        if canonical is not None and canonical != "Unknown":
            item["sd_version"] = canonical
        if canonical in network.SdVersion.__members__:
            sd_version = network.SdVersion[canonical]
        elif canonical in ("Illustrious", "Noob", "PonyXL"):
            sd_version = network.SdVersion.SDXL
        elif canonical == "Pony7":
            sd_version = network.SdVersion.Unknown
        else:
            sd_version = lora_on_disk.sd_version

        model = _filter_model() if enable_filter and not shared.opts.lora_show_all else None
        loaded_family = getattr(model, "family", None)
        lora_family = getattr(lora_on_disk, "family", None)
        hidden = getattr(shared.opts, "lora_hide_unknown_for_versions", None) or ()

        if model is None:
            pass
        elif loaded_family is not None and getattr(loaded_family, "sampling_mode", None) == "native":
            loaded_name = getattr(loaded_family, "name", None)
            loaded_label = getattr(loaded_family, "label", None)
            loaded_cls = getattr(loaded_family, "cls", None)
            lora_families = (lora_family,) if lora_family else getattr(lora_on_disk, "_compatible_families", ())
            if lora_families:
                candidates = {x.casefold() for x in (loaded_name, loaded_label, loaded_cls) if isinstance(x, str) and x}
                if not candidates.intersection(family.casefold() for family in lora_families):
                    return None
            elif sd_version != network.SdVersion.Unknown:
                return None
            else:
                hidden_keys = {str(h).casefold() for h in hidden if h}
                family_keys = {x.casefold() for x in (loaded_name, loaded_label or loaded_name) if isinstance(x, str) and x}
                if family_keys & hidden_keys:
                    return None
        elif getattr(lora_on_disk, "_compatible_families", ()) or (
            lora_family and lora_family.casefold() not in ("sd1", "sd2", "sdxl", "sd15", "sd20", "sdxlrefiner")
        ):
            return None
        elif sd_version == network.SdVersion.Unknown:
            is_sdxl = getattr(model, "is_sdxl", False)
            is_sd2 = getattr(model, "is_sd2", False)
            model_version = network.SdVersion.SDXL if is_sdxl else network.SdVersion.SD2 if is_sd2 else network.SdVersion.SD1
            if model_version.name.casefold() in {str(h).casefold() for h in hidden if h}:
                return None
        elif getattr(model, "is_sdxl", False) and sd_version != network.SdVersion.SDXL:
            return None
        elif getattr(model, "is_sd2", False) and sd_version != network.SdVersion.SD2:
            return None
        elif getattr(model, "is_sd1", False) and sd_version != network.SdVersion.SD1:
            return None

        return item

    def list_items(self):
        # instantiate a list to protect against concurrent modification
        names = list(networks.available_networks)
        for index, name in enumerate(names):
            item = self.create_item(name, index)
            if item is not None:
                yield item

    def allowed_directories_for_previews(self):
        from modules import model_dirs
        return model_dirs.dedupe_real([*model_dirs.lora_dirs(), shared.cmd_opts.lyco_dir_backcompat])

    def create_user_metadata_editor(self, ui, tabname):
        return LoraUserMetadataEditor(ui, tabname, self)
    