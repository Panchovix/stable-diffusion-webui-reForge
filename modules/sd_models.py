import collections
import os
import sys
import threading
import time
import enum

import torch
import re
import safetensors.torch
from omegaconf import OmegaConf, ListConfig
from urllib import request
import gc

from modules import catalog_scan, paths, shared, model_dirs, modelloader, devices, script_callbacks, sd_vae, errors, hashes, sd_models_config, sd_models_xl, cache, extra_networks, processing, lowvram, sd_hijack, patches
from modules.timer import Timer
import numpy as np
from modules_forge import forge_loader
from modules_forge import forge_memory
from modules_forge import forge_model
from modules_forge import role_loader
from modules_forge import attention_kernel, torch_compile
from modules_forge import family_ui
import modules_forge.ops as forge_ops
from comfy import model_management as model_management
import comfy.model_patcher
from comfy.model_patcher import ModelPatcher
import logging as log

import comfy.utils
from comfy.patcher_extension import PatcherInjection

# Create VAE structure preservation class
class VAEStructurePreserver(PatcherInjection):
    """Injection that preserves VAE structure during model unloading"""
    
    def __init__(self):
        self.preserved_vae_refs = set()
        
    def inject(self, model_patcher):
        # Track important VAE references when we inject
        self.preserved_vae_refs = set()
        model = model_patcher.model
        
        if hasattr(model, 'forge_objects') and hasattr(model.forge_objects, 'vae'):
            vae = model.forge_objects.vae
            self.preserved_vae_refs.add(id(vae))
            
            for vae_attr in ('first_stage_model', 'model'):
                vae_model = getattr(vae, vae_attr, None)
                if vae_model is not None:
                    self.preserved_vae_refs.add(id(vae_model))
                    
                    if hasattr(vae_model, 'encoder'):
                        self.preserved_vae_refs.add(id(vae_model.encoder))
                    
                    if hasattr(vae_model, 'decoder'):
                        self.preserved_vae_refs.add(id(vae_model.decoder))
                    
            if hasattr(vae, 'patcher'):
                self.preserved_vae_refs.add(id(vae.patcher))
    
    def eject(self, model_patcher):
        # Nothing needed on ejection
        pass

# Add a validation function for the VAE
def validate_and_fix_vae(sd_model):
    """Checks if VAE has required components and attempts to fix if not"""
    if not hasattr(sd_model, 'forge_objects'):
        return
        
    if not hasattr(sd_model.forge_objects, 'vae'):
        print("Warning: Model has no VAE object")
        return
        
    vae = sd_model.forge_objects.vae
    vae_model = getattr(vae, 'first_stage_model', None) or getattr(vae, 'model', None)
    
    # Check model attribute exists
    if vae_model is None:
        print("Reloading VAE")
        sd_vae.delete_base_vae()
        sd_vae.clear_loaded_vae()
        vae_file, vae_source = sd_vae.resolve_vae(sd_model.sd_checkpoint_info.filename).tuple()
        sd_vae.load_vae(sd_model, vae_file, vae_source)
        return
        
    # Check encoder/decoder exist
    missing_components = []
    if not hasattr(vae_model, 'encoder') or vae_model.encoder is None:
        missing_components.append('encoder')
        
    if not hasattr(vae_model, 'decoder') or vae_model.decoder is None:
        missing_components.append('decoder')
        
    if len(missing_components) > 0:
        print(f"Warning: VAE missing components: {', '.join(missing_components)}, attempting to reload VAE")
        sd_vae.delete_base_vae()
        sd_vae.clear_loaded_vae()
        vae_file, vae_source = sd_vae.resolve_vae(sd_model.sd_checkpoint_info.filename).tuple()
        sd_vae.load_vae(sd_model, vae_file, vae_source)

model_dir = "Stable-diffusion"
model_path = os.path.abspath(os.path.join(paths.models_path, model_dir))

_CATALOG_LOCK = threading.RLock()
_CHECKPOINT_READY = threading.Condition(_CATALOG_LOCK)
_EMPTY_CATALOG_GRACE = 5.0
_checkpoint_grace_until = 0.0
checkpoints_list = {}
checkpoint_aliases = {}
checkpoint_alisases = checkpoint_aliases  # for compatibility with old name
checkpoints_loaded = collections.OrderedDict()


class ModelType(enum.Enum):
    SD1 = 1
    SD2 = 2
    SDXL = 3
    SSD = 4
    SD3 = 5


def replace_key(d, key, new_key, value):
    global checkpoints_list
    with _CATALOG_LOCK:
        is_live_catalog = d is checkpoints_list
        src = checkpoints_list if is_live_catalog else d
        keys = list(src.keys())
        if key not in keys:
            new_d = dict(src)
            new_d[new_key] = value
        else:
            index = keys.index(key)
            keys[index] = new_key
            new_d = {k: (value if k == new_key else src[k]) for k in keys}
        if is_live_catalog:
            checkpoints_list = new_d
            return checkpoints_list
        d.clear()
        d.update(new_d)
        return d


class CheckpointInfo:
    def __init__(self, filename, *, raise_on_oserror=False):
        self.filename = filename
        abspath = os.path.abspath(filename)

        self.is_safetensors = os.path.splitext(filename)[1].lower() == ".safetensors"

        rel = model_dirs.relpath_from_roots(abspath, [*model_dirs.ckpt_extra_dirs(), model_path])
        name = rel if rel is not None else os.path.basename(filename)

        file_read_error = []

        def read_metadata():
            try:
                metadata = read_metadata_from_safetensors(filename)
            except OSError as exc:
                file_read_error.append(exc)
                raise
            self.modelspec_thumbnail = metadata.pop('modelspec.thumbnail', None)

            return metadata

        self.metadata = {}
        if self.is_safetensors:
            try:
                cached_meta = cache.cached_data_for_file('safetensors-metadata', "checkpoint/" + name, filename, read_metadata)
                if cached_meta is None and raise_on_oserror:
                    os.stat(filename)
                self.metadata = cached_meta or {}
            except OSError as e:
                if file_read_error:
                    if raise_on_oserror:
                        raise file_read_error[0]
                    errors.display(file_read_error[0], f"reading metadata for {filename}")
                else:
                    if raise_on_oserror:
                        os.stat(filename)
                    errors.display(e, f"reading metadata for {filename}")
                    if raise_on_oserror:
                        try:
                            self.metadata = read_metadata() or {}
                        except OSError:
                            raise
                        except Exception as meta_exc:
                            errors.display(meta_exc, f"reading metadata for {filename}")
            except Exception as e:
                errors.display(e, f"reading metadata for {filename}")

        self.hash = model_hash(filename, raise_on_error=raise_on_oserror)
        try:
            self.sha256 = hashes.sha256_from_cache(self.filename, f"checkpoint/{name}")
        except OSError as exc:
            if raise_on_oserror:
                os.stat(self.filename)
            log.warning("[sd_models] Failed reading cached sha256 mtime for '%s': %s", self.filename, exc)
            self.sha256 = None
        self.shorthash = self.sha256[0:10] if self.sha256 else None
        self.apply_display_name(name)

    def apply_display_name(self, name):
        self.name = name
        self.name_for_extra = os.path.splitext(os.path.basename(self.filename))[0]
        self.model_name = os.path.splitext(name.replace("/", "_").replace("\\", "_"))[0]
        self.title = name if self.shorthash is None else f'{name} [{self.shorthash}]'
        self.short_title = self.name_for_extra if self.shorthash is None else f'{self.name_for_extra} [{self.shorthash}]'
        self.ids = [self.model_name, self.title, name, self.name_for_extra]
        if self.hash:
            self.ids = [self.hash, *self.ids, f'{name} [{self.hash}]']
        if self.shorthash:
            self.ids += [self.shorthash, self.sha256, f'{self.name} [{self.shorthash}]', f'{self.name_for_extra} [{self.shorthash}]']
        if getattr(self, 'family', None) is not None:
            family_ui.tag(self)

    def register(self):
        global checkpoints_list, checkpoint_aliases, checkpoint_alisases
        with _CATALOG_LOCK:
            new_ckpts = dict(checkpoints_list)
            new_ckpts[self.title] = self
            new_aliases = dict(checkpoint_aliases)
            for id in self.ids:
                new_aliases[id] = self
            checkpoints_list = new_ckpts
            checkpoint_aliases = new_aliases
            checkpoint_alisases = new_aliases

    def calculate_shorthash(self):
        global checkpoints_list, checkpoint_aliases, checkpoint_alisases
        self.sha256 = hashes.sha256(self.filename, f"checkpoint/{self.name}")
        if self.sha256 is None:
            return

        shorthash = self.sha256[0:10]
        if self.shorthash == self.sha256[0:10]:
            return self.shorthash

        self.shorthash = shorthash

        if self.shorthash not in self.ids:
            self.ids += [self.shorthash, self.sha256, f'{self.name} [{self.shorthash}]', f'{self.name_for_extra} [{self.shorthash}]']

        old_title = self.title
        self.title = f'{self.name} [{self.shorthash}]'
        self.short_title = f'{self.name_for_extra} [{self.shorthash}]'
        family_ui.tag(self)

        with _CATALOG_LOCK:
            current_ckpts = checkpoints_list
            if current_ckpts.get(old_title) is self or any(v is self for v in current_ckpts.values()):
                keys = list(current_ckpts.keys())
                if old_title in keys and current_ckpts[old_title] is self:
                    idx = keys.index(old_title)
                    keys[idx] = self.title
                    new_ckpts = {k: (self if k == self.title else current_ckpts[k]) for k in keys}
                else:
                    new_ckpts = {k: v for k, v in current_ckpts.items() if v is not self}
                    new_ckpts[self.title] = self
                new_aliases = dict(checkpoint_aliases)
                for id_val in self.ids:
                    new_aliases[id_val] = self
                checkpoints_list = new_ckpts
                checkpoint_aliases = new_aliases
                checkpoint_alisases = new_aliases

        return self.shorthash


try:
    # this silences the annoying "Some weights of the model checkpoint were not used when initializing..." message at start.
    from transformers import logging, CLIPModel  # noqa: F401

    logging.set_verbosity_error()
except Exception:
    pass


def setup_model():
    """called once at startup to do various one-time tasks related to SD models"""

    if model_dirs.probe_path(model_path, check_write=False, role="checkpoint").ok:
        return
    model_dirs.validate_output_dir(model_path, label="checkpoint dir", create=True)
    model_dirs.invalidate_probe_cache()


def checkpoint_tiles(use_short=False):
    ckpts = checkpoints_list
    return [x.short_title if use_short else x.title for x in ckpts.values()]


def _safe_realpath(path):
    try:
        return os.path.realpath(path)
    except OSError:
        return path


def _wrap_storage_read_error(path, exc):
    msg = f"Storage/read failure while loading weights from '{path}' (drive disconnected, unavailable, or unreadable): {exc}"
    if getattr(exc, "errno", None) is not None:
        return OSError(exc.errno, msg, path)
    if isinstance(exc, FileNotFoundError):
        return FileNotFoundError(msg)
    if isinstance(exc, PermissionError):
        return PermissionError(msg)
    if isinstance(exc, TimeoutError):
        return TimeoutError(msg)
    return OSError(msg)


DEFAULT_CLASSIC_CHECKPOINT_URL = "https://huggingface.co/Laxhar/noobai-XL-1.1/resolve/main/NoobAI-XL-v1.1.safetensors"
DEFAULT_CLASSIC_CHECKPOINT_NAME = "NoobAI-XL-v1.1.safetensors"

# Downloaded in dependency order (VAE -> TE -> DiT) so an interrupted or failed
# download leaves dit_entries empty and automatically resumes on the next launch
# without re-downloading files that already finished.
DEFAULT_ANIMA_FILES = (
    (
        "vae",
        "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/vae/qwen_image_vae.safetensors",
        "qwen_image_vae.safetensors",
    ),
    (
        "text_encoder",
        "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/text_encoders/qwen_3_06b_base.safetensors",
        "qwen_3_06b_base.safetensors",
    ),
    (
        "diffusion_model",
        "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-base-v1.0.safetensors",
        "anima-base-v1.0.safetensors",
    ),
)


def _safetensors_file_state(path):
    """Classify a model file as 'missing', 'empty', 'valid', or 'corrupt' without loading tensors."""
    from modules import util
    try:
        if not model_dirs.is_path_volume_available(path, fresh=False) or not os.path.isfile(path):
            return "missing"
        size = os.path.getsize(path)
    except OSError:
        return "missing"
    if size == 0:
        return "empty"
    if not path.lower().endswith(".safetensors"):
        return "valid"
    try:
        util.validate_safetensors_file(path)
    except Exception:
        return "corrupt"
    return "valid"


def _find_existing_role_file(role, filename, search_roots, entries):
    roots = model_dirs.dedupe_real(search_roots)
    for root in roots:
        candidate = os.path.join(root, filename)
        if _safetensors_file_state(candidate) == "valid":
            return candidate

    target_base = filename.lower()
    target_stem = os.path.splitext(filename)[0].lower()
    for entry in (entries or {}).values():
        fpath = entry.get("file")
        if not fpath:
            continue
        if model_dirs.matching_root(os.path.abspath(fpath), roots) is None:
            continue
        base = os.path.basename(fpath).lower()
        stem = os.path.splitext(base)[0]
        if base == target_base or (stem == target_stem and entry.get("role") == role):
            if _safetensors_file_state(fpath) == "valid":
                return fpath
    return None


def _find_corrupt_role_file(filename, search_roots):
    for root in model_dirs.dedupe_real(search_roots):
        candidate = os.path.join(root, filename)
        if _safetensors_file_state(candidate) == "corrupt":
            return candidate
    return None


def _pick_default_download_dir(configured_dirs, default_dir, role):
    seen = set()
    for raw in [*configured_dirs, default_dir]:
        if not raw:
            continue
        key = catalog_scan.normalize_origin_key(raw)
        if not key or key in seen:
            continue
        seen.add(key)
        st = model_dirs.probe_path(raw, check_write=True, role=role)
        if st.ok:
            return st.normalized
        if raw == default_dir:
            model_dirs._warn_once(st, context="model download dir")
    return None


def _download_default_anima_models(entries, diff_dirs, te_dirs, vae_dirs):
    default_dirs = {
        "diffusion_model": os.path.join(paths.models_path, "diffusion_models"),
        "text_encoder": os.path.join(paths.models_path, "text_encoders"),
        "vae": os.path.join(paths.models_path, "VAE"),
    }
    configured_dirs = {
        "diffusion_model": diff_dirs,
        "text_encoder": te_dirs,
        "vae": vae_dirs,
    }
    search_roots = {
        "diffusion_model": [*diff_dirs, os.path.join(paths.models_path, "diffusion_models"), os.path.join(paths.models_path, "unet")],
        "text_encoder": [*te_dirs, os.path.join(paths.models_path, "text_encoders")],
        "vae": [*vae_dirs, os.path.join(paths.models_path, "VAE"), os.path.join(paths.models_path, "vae")],
    }

    pending = []
    for role, url, filename in DEFAULT_ANIMA_FILES:
        if role != "diffusion_model":
            existing = _find_existing_role_file(role, filename, search_roots[role], entries)
            if existing is not None:
                log.info("[sd_models] Default Anima %s '%s' already present at '%s'; skipping download.", role, filename, existing)
                continue
        corrupt = _find_corrupt_role_file(filename, search_roots[role])
        if corrupt is not None:
            msg = (
                f"[sd_models] Skipping automatic default Anima download: existing {role} file '{corrupt}' "
                "is truncated or invalid safetensors. Remove or replace it to allow automatic download."
            )
            log.warning(msg)
            print(msg, file=sys.stderr)
            return {}
        pending.append((role, url, filename))

    if not pending:
        return {}

    needed_names = ", ".join(filename for _role, _url, filename in pending)
    print(f"[sd_models] No checkpoints or diffusion models found. Downloading default Anima Base 1.0 files: {needed_names}")

    downloaded = {}
    for role, url, filename in pending:
        target_dir = _pick_default_download_dir(configured_dirs[role], default_dirs[role], role)
        if not target_dir:
            log.warning("[sd_models] Skipping remaining default Anima downloads because target directory for %s is unavailable.", role)
            return downloaded
        dest_path = os.path.join(target_dir, filename)
        dest_state = _safetensors_file_state(dest_path)
        if dest_state == "corrupt":
            msg = (
                f"[sd_models] Skipping remaining default Anima downloads: existing {role} file '{dest_path}' "
                "is truncated or invalid safetensors. Remove or replace it to allow automatic download."
            )
            log.warning(msg)
            print(msg, file=sys.stderr)
            return downloaded
        try:
            if dest_state == "empty":
                path = modelloader.load_file_from_url(url, model_dir=target_dir, file_name=filename, re_download=True)
            else:
                path = modelloader.load_file_from_url(url, model_dir=target_dir, file_name=filename)
        except Exception as exc:
            log.warning("[sd_models] Failed downloading default Anima %s '%s' into '%s': %s", role, filename, target_dir, exc)
            return downloaded
        if not path or _safetensors_file_state(path) != "valid":
            msg = f"[sd_models] Default Anima {role} download at '{path}' is empty or invalid safetensors; stopping remaining downloads."
            log.warning(msg)
            print(msg, file=sys.stderr)
            return downloaded
        downloaded[role] = path

    return downloaded


def list_models(*, _retry_for=None):
    """Build a new snapshot. A recovery belongs to the original build, never a newer Refresh."""
    global checkpoints_list, checkpoint_aliases, checkpoint_alisases

    build_seq = _retry_for if _retry_for is not None else catalog_scan.begin_catalog_build("checkpoint")
    prev_checkpoints = checkpoints_list

    cmd_ckpt = shared.cmd_opts.ckpt
    cmd_ckpt_exists = False
    if cmd_ckpt and not model_dirs.is_foreign_or_uri_path(cmd_ckpt):
        if not model_dirs.is_path_volume_available(cmd_ckpt, fresh=True):
            log.warning("[sd_models] Skipping --ckpt '%s': volume is not mounted or path is unavailable.", cmd_ckpt)
        else:
            try:
                cmd_ckpt_exists = os.path.exists(cmd_ckpt)
            except OSError as exc:
                log.warning("[sd_models] Cannot access --ckpt path '%s': %s", cmd_ckpt, exc)

    allow_default_download = not (
        _retry_for is not None
        or shared.cmd_opts.no_download_sd_model
        or cmd_ckpt != shared.sd_model_file
        or cmd_ckpt_exists
    )

    ckpt_dirs = model_dirs.ckpt_extra_dirs()
    diff_dirs = model_dirs.diffusion_models_dirs()
    origins = [model_path, *ckpt_dirs]

    extra_origin_raw = {}
    for raw_d in ckpt_dirs:
        k = catalog_scan.normalize_origin_key(raw_d)
        if k and k not in extra_origin_raw:
            extra_origin_raw[k] = raw_d
    default_mp_key = catalog_scan.normalize_origin_key(model_path)

    def _build_ckpt_entry(origin, full_path, heartbeat, resolved_origin):
        heartbeat()
        real = os.path.realpath(full_path)
        heartbeat()
        ckpt_info = CheckpointInfo(full_path, raise_on_oserror=True)
        ckpt_info._realpath = real
        heartbeat()
        return (real, full_path, ckpt_info)

    scan_results = catalog_scan.scan_file_origins(
        "checkpoint",
        origins,
        allowed_extensions=[".ckpt", ".safetensors"],
        excluded_suffixes=[".vae.ckpt", ".vae.safetensors"],
        skip_hidden=not getattr(shared.opts, "list_hidden_files", True),
        warn_unavailable=False,
        prune_others=_retry_for is None,
        entry_builder=_build_ckpt_entry,
        task_key_extra="checkpoint_info",
    )

    stalled = {r.origin for r in scan_results if r.code == "timeout"}
    scanned_ckpts = []
    seen_scanned_real = set()
    busy_origins = []
    for res in scan_results:
        if res.status == "unavailable":
            if res.origin in extra_origin_raw:
                model_dirs._warn_once(
                    model_dirs.PathStatus(extra_origin_raw[res.origin], res.origin, res.code, False, res.detail, role="checkpoint"),
                    context="model dir",
                )
            elif res.origin == default_mp_key and res.code != "missing":
                model_dirs._warn_once(
                    model_dirs.PathStatus(model_path, res.origin, res.code, False, res.detail, role="checkpoint"),
                    context="model dir",
                )
            continue
        if res.status == "timeout" and res.code == "pool_busy":
            busy_origins.append(res.origin)
            continue
        if res.status in ("ok", "partial_error"):
            for real_file, full_path, ckpt_info in res.items:
                if real_file not in seen_scanned_real:
                    seen_scanned_real.add(real_file)
                    scanned_ckpts.append((real_file, full_path, ckpt_info))

    entries = {}
    dit_entries = []
    if shared.opts.dit_checkpoints:
        from modules_forge import model_index
        entries = model_index.index()
        diff_roots = [*diff_dirs, *(os.path.join(paths.models_path, d) for d in model_index.FOLDERS["diffusion_model"])]
        stalled.update(h.origin for h in catalog_scan.has_unhealthy_origins("model_index", [*origins, *diff_roots]) if h.code == "timeout")
        # a checkpoint of a class the hints reject (3D, segmentation, detection...) stays out of the list
        detected = {path: model_index.family(entry) for path, entry in entries.items() if entry.get('cls')}
        scanned_ckpts = [item for item in scanned_ckpts if not getattr(detected.get(item[0]), "rejected", False)]
        # Keep the header classification with the snapshot for deferred UI filtering.
        # Do not tag classic checkpoints as native or rescan files for each LoRA.
        for real_file, _, ckpt_info in scanned_ckpts:
            ckpt_info.catalog_family = detected.get(real_file)
        dit_entries = model_index.diffusion_models(entries)

    downloaded_models = []
    if allow_default_download and len(scanned_ckpts) == 0:
        offline_reasons = []
        for res in scan_results:
            if res.status == "ok":
                continue
            if (
                res.status == "unavailable"
                and res.code == "missing"
                and res.origin == default_mp_key
                and res.origin not in extra_origin_raw
            ):
                continue
            code_desc = res.code if res.code and res.code != "ok" else res.status
            disp = extra_origin_raw.get(res.origin, res.origin)
            offline_reasons.append(f"{disp} [{code_desc}]")

        for st in model_dirs.unavailable_dirs(diff_dirs, role="diffusion_model"):
            offline_reasons.append(f"{st.raw} [{st.code}]")

        te_dirs = []
        vae_dirs = []
        if shared.opts.dit_checkpoints:
            te_dirs = model_dirs.text_encoders_dirs()
            vae_dirs = model_dirs.vae_dirs()
            for st in model_dirs.unavailable_dirs(te_dirs, role="text_encoder"):
                offline_reasons.append(f"{st.raw} [{st.code}]")
            for st in model_dirs.unavailable_dirs(vae_dirs, role="vae"):
                offline_reasons.append(f"{st.raw} [{st.code}]")
            for h in catalog_scan.has_unhealthy_origins("model_index", [*diff_dirs, *te_dirs, *vae_dirs]):
                code_desc = h.code if h.code and h.code != "ok" else h.status
                offline_reasons.append(f"{h.origin} [{code_desc}]")
            default_role_dirs = [
                os.path.join(paths.models_path, "diffusion_models"),
                os.path.join(paths.models_path, "unet"),
                os.path.join(paths.models_path, "text_encoders"),
                os.path.join(paths.models_path, "VAE"),
            ]
            for h in catalog_scan.has_unhealthy_origins("model_index", default_role_dirs):
                if h.status == "unavailable" and h.code == "missing":
                    continue
                code_desc = h.code if h.code and h.code != "ok" else h.status
                offline_reasons.append(f"{h.origin} [{code_desc}]")

        offline_reasons = list(dict.fromkeys(offline_reasons))
        if offline_reasons:
            offline_desc = ", ".join(offline_reasons)
            msg = f"[sd_models] Skipping automatic default checkpoint download because configured model directories are currently unavailable or failed scanning: {offline_desc}"
            log.warning(msg)
            print(msg, file=sys.stderr)
        elif dit_entries:
            pass
        elif shared.opts.dit_checkpoints:
            downloaded_anima = _download_default_anima_models(entries, diff_dirs, te_dirs, vae_dirs)
            if downloaded_anima:
                model_dirs.invalidate_probe_cache(clear_scan_state=False)
                entries = model_index.index()
                dit_entries = model_index.diffusion_models(entries)
                if "text_encoder" in downloaded_anima:
                    te_was_loaded = "modules.sd_text_encoder" in sys.modules
                    from modules import sd_text_encoder
                    if te_was_loaded:
                        sd_text_encoder.list_text_encoders()
                if "vae" in downloaded_anima:
                    sd_vae.refresh_vae_list()
        else:
            available_ckpt_dirs = [
                extra_origin_raw[res.origin]
                for res in scan_results
                if res.status == "ok" and res.origin in extra_origin_raw
            ]
            downloaded_models = modelloader.load_models(
                model_path=model_path,
                model_url=DEFAULT_CLASSIC_CHECKPOINT_URL,
                command_path=available_ckpt_dirs,
                ext_filter=[".ckpt", ".safetensors"],
                download_name=DEFAULT_CLASSIC_CHECKPOINT_NAME,
                ext_blacklist=[".vae.ckpt", ".vae.safetensors"],
            )

    new_checkpoints_list = {}
    new_checkpoint_aliases = {}
    registered_real_by_title = {}
    seen_real = set()

    def _register_ckpt_info(checkpoint_info, real, family=None):
        if real in seen_real:
            return None
        seen_real.add(real)
        checkpoint_info._realpath = real
        if family is not None:
            checkpoint_info.family = family
            family_ui.tag(checkpoint_info)
        if checkpoint_info.title in new_checkpoints_list:
            existing_real = registered_real_by_title.get(checkpoint_info.title)
            if existing_real == real:
                return None
            filename = checkpoint_info.filename
            root = model_dirs.matching_root(os.path.abspath(filename), [*ckpt_dirs, model_path, *diff_dirs])
            tag_name = os.path.basename(os.path.normpath(root)) if root else os.path.basename(os.path.dirname(os.path.abspath(filename)))
            if tag_name and not checkpoint_info.name.startswith((f"{tag_name}/", f"{tag_name}\\")):
                base_name = f"{tag_name}/{checkpoint_info.name}"
            else:
                base_name = f"{os.path.basename(os.path.dirname(os.path.abspath(filename)))}/{checkpoint_info.name}"
            checkpoint_info.apply_display_name(base_name)
            idx = 2
            while checkpoint_info.title in new_checkpoints_list:
                checkpoint_info.apply_display_name(f"{base_name}#{idx}")
                idx += 1
        new_checkpoints_list[checkpoint_info.title] = checkpoint_info
        registered_real_by_title[checkpoint_info.title] = real
        for id_val in checkpoint_info.ids:
            new_checkpoint_aliases[id_val] = checkpoint_info
        return checkpoint_info

    def _register_ckpt_into(filename, family=None):
        try:
            real = os.path.realpath(filename)
        except OSError as exc:
            log.warning("[sd_models] Skipping unreadable checkpoint '%s': %s", filename, exc)
            return None
        if real in seen_real:
            return None
        try:
            checkpoint_info = CheckpointInfo(filename)
        except OSError as exc:
            log.warning("[sd_models] Skipping unreadable checkpoint '%s': %s", filename, exc)
            return None
        return _register_ckpt_info(checkpoint_info, real, family=family)

    cmd_ckpt_title = None
    if cmd_ckpt_exists:
        checkpoint_info = _register_ckpt_into(cmd_ckpt)
        if checkpoint_info is not None:
            cmd_ckpt_title = checkpoint_info.title
    elif cmd_ckpt is not None and cmd_ckpt != shared.default_sd_model_file:
        print(f"Checkpoint in --ckpt argument not found (Possible it was moved to {model_path}: {cmd_ckpt}", file=sys.stderr)

    for real_file, _full_path, ckpt_info in scanned_ckpts:
        _register_ckpt_info(ckpt_info, real_file)

    for filename in downloaded_models:
        _register_ckpt_into(filename)

    if busy_origins:
        for prev_info in prev_checkpoints.values():
            if model_dirs.matching_root(prev_info.filename, busy_origins) is None:
                continue
            if not model_dirs.is_path_volume_available(prev_info.filename, fresh=False):
                continue
            prev_real = getattr(prev_info, "_realpath", None) or prev_info.filename
            if prev_real in seen_real:
                continue
            seen_real.add(prev_real)
            if prev_info.title not in new_checkpoints_list:
                new_checkpoints_list[prev_info.title] = prev_info
                registered_real_by_title[prev_info.title] = prev_real
                for id_val in prev_info.ids:
                    new_checkpoint_aliases[id_val] = prev_info

    if shared.opts.dit_checkpoints and dit_entries:
        pending_dit = [entry for entry in dit_entries if entry['path'] not in seen_real]
        if pending_dit:
            dit_by_origin = {}
            dit_origin_order = []
            default_diff_roots = [
                os.path.join(paths.models_path, "diffusion_models"),
                os.path.join(paths.models_path, "unet"),
            ]
            all_diff_roots = [*diff_dirs, *default_diff_roots]
            for entry in pending_dit:
                raw_origin = model_dirs.matching_root(entry['file'], all_diff_roots) or os.path.dirname(os.path.abspath(entry['file']))
                norm_origin = catalog_scan.normalize_origin_key(raw_origin)
                if norm_origin not in dit_by_origin:
                    dit_by_origin[norm_origin] = []
                    dit_origin_order.append(raw_origin)
                dit_by_origin[norm_origin].append(entry)

            def _dit_ckpt_worker(origin, heartbeat, gen):
                built = []
                errs = []
                for entry in dit_by_origin.get(origin, ()):
                    heartbeat()
                    fpath = entry['file']
                    try:
                        ckpt_info = CheckpointInfo(fpath, raise_on_oserror=True)
                        ckpt_info._realpath = entry['path']
                        built.append((entry['path'], ckpt_info, model_index.family(entry)))
                    except OSError as exc:
                        st_err = model_dirs._classify_oserror(exc, fpath, fpath)
                        errs.append((fpath, st_err.code, st_err.detail))
                        log.warning("[sd_models] Skipping unreadable diffusion checkpoint '%s': %s", fpath, exc)
                    heartbeat()
                return catalog_scan._classify_origin_result("checkpoint_dit", origin, gen, built, errs)

            dit_results = catalog_scan.scan_origins(
                "checkpoint_dit",
                dit_origin_order,
                _dit_ckpt_worker,
                warn_unavailable=False,
                prune_others=_retry_for is None,
                task_key_extra="dit_ckpt_info",
            )
            stalled.update(r.origin for r in dit_results if r.code == "timeout")
            for res in dit_results:
                if res.status not in ("ok", "partial_error"):
                    continue
                for real_path, ckpt_info, fam in res.items:
                    _register_ckpt_info(ckpt_info, real_path, family=fam)
        else:
            catalog_scan.prune_removed_origins("checkpoint_dit", [])
    elif _retry_for is None:
        catalog_scan.prune_removed_origins("checkpoint_dit", [])

    def _publish_checkpoints():
        global checkpoints_list, checkpoint_aliases, checkpoint_alisases, _checkpoint_grace_until
        with _CHECKPOINT_READY:
            checkpoints_list = new_checkpoints_list
            checkpoint_aliases = new_checkpoint_aliases
            checkpoint_alisases = new_checkpoint_aliases
            if new_checkpoints_list or not stalled:
                _checkpoint_grace_until = 0.0
            elif _retry_for is None:
                _checkpoint_grace_until = time.monotonic() + _EMPTY_CATALOG_GRACE
            _CHECKPOINT_READY.notify_all()
        # A background scan must never reapply --ckpt over a user's new selection.
        if cmd_ckpt_title is not None and _retry_for is None:
            shared.opts.data['sd_model_checkpoint'] = cmd_ckpt_title

    published = catalog_scan.publish_catalog_if_latest("checkpoint", build_seq, _publish_checkpoints)
    if not published:
        return

    if _retry_for is None:
        catalog_scan.retry_after_stalls("checkpoint", build_seq, stalled, lambda: list_models(_retry_for=build_seq))

    selected_ckpt = getattr(shared.opts, 'sd_model_checkpoint', None)
    if selected_ckpt and selected_ckpt not in new_checkpoint_aliases and get_closet_checkpoint_match(selected_ckpt) is None:
        log.warning(
            "[sd_models] Configured checkpoint '%s' is currently unavailable or not found in active model directories; keeping setting unchanged.",
            selected_ckpt,
        )


re_strip_checksum = re.compile(r"\s*\[[^]]+]\s*$")


def get_closet_checkpoint_match(search_string):
    if not search_string:
        return None

    aliases = checkpoint_aliases
    ckpts = checkpoints_list
    checkpoint_info = aliases.get(search_string, None)
    if checkpoint_info is not None:
        return checkpoint_info

    found = sorted([info for info in ckpts.values() if search_string in info.title], key=lambda x: len(x.title))
    if found:
        return found[0]

    search_string_without_checksum = re.sub(re_strip_checksum, '', search_string)
    found = sorted([info for info in ckpts.values() if search_string_without_checksum in info.title], key=lambda x: len(x.title))
    if found:
        return found[0]

    return None


def model_hash(filename, *, raise_on_error=False):
    """old hash that only looks at a small part of the file and is prone to collisions"""

    try:
        with open(filename, "rb") as file:
            import hashlib
            m = hashlib.sha256()

            file.seek(0x100000)
            m.update(file.read(0x10000))
            return m.hexdigest()[0:8]
    except FileNotFoundError:
        if raise_on_error:
            raise
        return 'NOFILE'
    except OSError as exc:
        if raise_on_error:
            raise
        log.warning("[sd_models] Failed reading model hash for '%s': %s", filename, exc)
        return None


def select_checkpoint():
    """Raises `FileNotFoundError` if no checkpoints are found."""
    # Give an empty startup catalog one bounded chance to recover. The grace
    # period is shared by all callers and never restarted by Generate.
    with _CHECKPOINT_READY:
        if not checkpoints_list and _checkpoint_grace_until:
            _CHECKPOINT_READY.wait_for(lambda: checkpoints_list or not _checkpoint_grace_until,
                                       timeout=max(0.0, _checkpoint_grace_until - time.monotonic()))
        aliases = checkpoint_aliases
        ckpts = checkpoints_list
    model_checkpoint = shared.opts.sd_model_checkpoint

    checkpoint_info = aliases.get(model_checkpoint, None)
    if checkpoint_info is not None:
        if model_dirs.is_path_volume_available(checkpoint_info.filename, fresh=True):
            return checkpoint_info
        log.warning(
            "[sd_models] Configured checkpoint '%s' (%s) is on an unavailable or timed-out volume; searching for an available fallback without changing settings.",
            model_checkpoint,
            checkpoint_info.filename,
        )

    available_fallback = None
    for candidate in ckpts.values():
        if model_dirs.is_path_volume_available(candidate.filename, fresh=True):
            available_fallback = candidate
            break

    if available_fallback is None:
        if catalog_scan.recovery_pending("checkpoint"):
            raise FileNotFoundError(
                "No checkpoints are available yet. A model directory is still responding slowly. "
                "The catalog will retry automatically when the scan returns. Try Generate again or use Refresh."
            )
        error_message = "No checkpoints found. When searching for checkpoints, looked at:"
        if shared.cmd_opts.ckpt is not None:
            ckpt_disp = shared.cmd_opts.ckpt if model_dirs.is_foreign_or_uri_path(shared.cmd_opts.ckpt) else os.path.abspath(shared.cmd_opts.ckpt)
            error_message += f"\n - file {ckpt_disp}"
        error_message += f"\n - directory {model_path}"
        for ckpt_dir in model_dirs.ckpt_extra_dirs():
            dir_disp = ckpt_dir if model_dirs.is_foreign_or_uri_path(ckpt_dir) else os.path.abspath(ckpt_dir)
            st = model_dirs.probe_path(ckpt_dir, check_write=False, role="checkpoint")
            suffix = "" if st.ok else f" [unavailable: {st.code}]"
            error_message += f"\n - directory {dir_disp}{suffix}"
        error_message += "Can't run without a checkpoint. Find and place a .ckpt or .safetensors file into any of those locations."
        raise FileNotFoundError(error_message)

    if model_checkpoint is not None:
        print(f"Checkpoint {model_checkpoint} not found or unavailable; loading fallback {available_fallback.title}", file=sys.stderr)

    return available_fallback


checkpoint_dict_replacements_sd1 = {
    'cond_stage_model.transformer.embeddings.': 'cond_stage_model.transformer.text_model.embeddings.',
    'cond_stage_model.transformer.encoder.': 'cond_stage_model.transformer.text_model.encoder.',
    'cond_stage_model.transformer.final_layer_norm.': 'cond_stage_model.transformer.text_model.final_layer_norm.',
}

checkpoint_dict_replacements_sd2_turbo = { # Converts SD 2.1 Turbo from SGM to LDM format.
    'conditioner.embedders.0.': 'cond_stage_model.',
}


def transform_checkpoint_dict_key(k, replacements):
    for text, replacement in replacements.items():
        if k.startswith(text):
            k = replacement + k[len(text):]

    return k


def get_state_dict_from_checkpoint(pl_sd):
    pl_sd = pl_sd.pop("state_dict", pl_sd)
    pl_sd.pop("state_dict", None)

    is_sd2_turbo = 'conditioner.embedders.0.model.ln_final.weight' in pl_sd and pl_sd['conditioner.embedders.0.model.ln_final.weight'].size()[0] == 1024

    sd = {}
    for k, v in pl_sd.items():
        if is_sd2_turbo:
            new_key = transform_checkpoint_dict_key(k, checkpoint_dict_replacements_sd2_turbo)
        else:
            new_key = transform_checkpoint_dict_key(k, checkpoint_dict_replacements_sd1)

        if new_key is not None:
            sd[new_key] = v

    pl_sd.clear()
    pl_sd.update(sd)

    return pl_sd


class InvalidSafetensorsError(ValueError, AssertionError):
    """Raised when a file is not a valid safetensors file; inherits AssertionError for A1111 extension compatibility."""


def read_metadata_from_safetensors(filename, *, include_tensor_headers=False):
    import json

    res = {}
    header = {}
    with open(filename, mode="rb", buffering=0) as file:
        prefix = file.read(9)
        metadata_len = int.from_bytes(prefix[:8], "little")
        if not 2 <= metadata_len <= 100_000_000 or prefix[8:] != b'{':
            raise InvalidSafetensorsError(f"{filename} is not a safetensors file")

        try:
            json_data = prefix[8:] + file.read(metadata_len - 1)
            if len(json_data) != metadata_len:
                raise ValueError("Incomplete safetensors header")
            header = json.loads(json_data)
            for k, v in header.get("__metadata__", {}).items():
                res[k] = v
                if isinstance(v, str) and v[0:1] == '{':
                    try:
                        res[k] = json.loads(v)
                    except Exception:
                        pass
        except OSError:
            raise
        except Exception:
            errors.report(f"Error reading metadata from file: {filename}", exc_info=True)
            header = {}

    return (res, header) if include_tensor_headers else res


def read_state_dict(checkpoint_file, print_global_state=False, map_location=None):
    model_dirs.ensure_file_volume_available(checkpoint_file, label="checkpoint", fresh=True)
    _, extension = os.path.splitext(checkpoint_file)
    try:
        if extension.lower() == ".safetensors":
            from modules_forge import vae_nan
            device = map_location or shared.weight_load_location or devices.get_optimal_device_name()
            vae_nan.sync_disable_mmap()

            if not (shared.opts.disable_mmap_load_safetensors or getattr(shared.cmd_opts, 'disable_mmap', False)):
                pl_sd = safetensors.torch.load_file(checkpoint_file, device=device)
            else:
                dev_obj = torch.device(device) if isinstance(device, str) else device
                with safetensors.safe_open(checkpoint_file, framework="pt", device=str(dev_obj)) as fh:
                    pl_sd = {k: fh.get_tensor(k).to(device=dev_obj, copy=True) for k in fh.keys()}
        else:
            from modules import safe

            pl_sd = safe.load_with_extra(checkpoint_file, map_location=map_location or shared.weight_load_location)
            if pl_sd is None:
                raise RuntimeError(f"Safe unpickle rejected checkpoint file: {checkpoint_file}")
    except OSError as exc:
        wrapped = _wrap_storage_read_error(checkpoint_file, exc)
        log.error("[sd_models] %s", wrapped)
        raise wrapped from exc

    if print_global_state and "global_step" in pl_sd:
        print(f"Global Step: {pl_sd['global_step']}")

    sd = get_state_dict_from_checkpoint(pl_sd)
    return sd

def complete_model_teardown(model):
    """Completely tear down a model by breaking all references to its components"""
    if model is None:
        return
    if model is model_data.sd_model:
        model_data._active_checkpoint_setting = None
        
    model_name = "Unknown"
    if hasattr(model, 'sd_checkpoint_info') and hasattr(model.sd_checkpoint_info, 'title'):
        model_name = model.sd_checkpoint_info.title
    elif hasattr(model, 'filename'):
        model_name = model.filename
        
    print(f"Performing complete teardown of model: {model_name}")
    forge_memory.unload_models_of(model)
    
    # Create a set of objects to preserve (don't nullify these)
    preserve_attributes = set()
    
    # Preserve critical VAE structure
    if hasattr(model, 'forge_objects'):
        preserve_attributes.add(id(model.forge_objects))
        
        if hasattr(model.forge_objects, 'vae'):
            vae = model.forge_objects.vae
            preserve_attributes.add(id(vae))
            
            for vae_attr in ('first_stage_model', 'model'):
                vae_mod = getattr(vae, vae_attr, None)
                if vae_mod is not None:
                    preserve_attributes.add(id(vae_mod))
                    
                    # Preserve encoder/decoder structure but not their internal weights
                    if hasattr(vae_mod, 'encoder'):
                        preserve_attributes.add(id(vae_mod.encoder))
                        
                    if hasattr(vae_mod, 'decoder'):
                        preserve_attributes.add(id(vae_mod.decoder))
                        
                    # Also preserve quantizer if it exists
                    if hasattr(vae_mod, 'quantize'):
                        preserve_attributes.add(id(vae_mod.quantize))
                    
            # Preserve patcher for VRAM offloading
            if hasattr(vae, 'patcher'):
                preserve_attributes.add(id(vae.patcher))
    
    # Safer implementation that avoids errors and preserves critical structures
    def replace_attributes(obj, path="", visited=None, depth=0):
        if visited is None:
            visited = set()
            
        # Limit recursion depth for safety
        if depth > 10:
            return
            
        # Don't process the same object twice
        obj_id = id(obj)
        if obj_id in visited:
            return
        visited.add(obj_id)
        
        # Skip objects that need to be preserved
        if obj_id in preserve_attributes:
            # Process children of preserved objects, but don't nullify the structure
            pass
        
        try:
            # Handle torch.nn.Module
            if hasattr(obj, 'parameters') and hasattr(obj, 'named_parameters'):
                # Handle parameters
                try:
                    for name, param in list(obj.named_parameters(recurse=False)):
                        try:
                            if hasattr(param, 'data'):
                                # Don't nullify parameters of preserved objects
                                if obj_id not in preserve_attributes:
                                    param.data = None
                        except:
                            pass
                except:
                    pass
                    
                # Handle buffers
                try:
                    for name, buffer in list(obj.named_buffers(recurse=False)):
                        try:
                            if hasattr(buffer, 'data'):
                                if obj_id not in preserve_attributes:
                                    buffer.data = None
                        except:
                            pass
                except:
                    pass
                    
                # Process child modules
                try:
                    for name, module in list(obj.named_children()):
                        try:
                            replace_attributes(module, f"{path}.{name}", visited, depth+1)
                            # Only nullify if not in preserve list
                            if id(obj) not in preserve_attributes and id(module) not in preserve_attributes:
                                setattr(obj, name, None)
                        except:
                            pass
                except:
                    pass
                
            # Handle dictionaries
            elif isinstance(obj, dict):
                for key in list(obj.keys()):
                    try:
                        val = obj[key]
                        if hasattr(val, 'parameters') or hasattr(val, 'numel'):
                            replace_attributes(val, f"{path}[{key}]", visited, depth+1)
                            # Only nullify if not in preserve list
                            if obj_id not in preserve_attributes and id(val) not in preserve_attributes:
                                obj[key] = None
                    except:
                        pass
                # Don't clear dictionaries that might contain preserved objects
                if obj_id not in preserve_attributes:
                    try:
                        obj.clear()
                    except:
                        pass
                    
            # Handle lists and tuples
            elif isinstance(obj, (list, tuple)) and len(obj) > 0:
                for i, item in enumerate(obj):
                    try:
                        if hasattr(item, 'parameters') or hasattr(item, 'numel'):
                            replace_attributes(item, f"{path}[{i}]", visited, depth+1)
                    except:
                        pass
        except:
            pass
                    
    # Safely process the model's attribute tree
    for attr_name in dir(model):
        if attr_name.startswith('__'):
            continue
            
        try:
            attr = getattr(model, attr_name)
            if attr is not None:
                if isinstance(attr, (dict, list, tuple)) or hasattr(attr, 'parameters') or hasattr(attr, 'numel'):
                    replace_attributes(attr, attr_name)
                    # Only nullify attributes that aren't in the preserve list
                    if id(attr) not in preserve_attributes:
                        setattr(model, attr_name, None)
        except:
            pass
    
    # Clear CUDA cache forcefully
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except:
            pass
    
    forge_memory.invalidate_param_mode_cache()
    from modules_forge import native_pipeline, sampling_host
    native_pipeline.clear_cond_cache()
    sampling_host.clear_row_conds_cache()
    gc.collect()

    print(f"Model teardown completed")

# Global tracking to find leaks
models_loaded_count = 0
peak_memory_usage = 0

def force_memory_deallocation():
    """Force deallocation of memory using memory profiling"""
    import gc
    import psutil
    
    # 1. Get pre-cleanup memory for comparison
    process = psutil.Process()
    pre_mem = process.memory_info().rss
    
    # 2. Clear all caches that might hold model references
    global checkpoints_loaded
    if len(checkpoints_loaded) > 0:
        print(f"Clearing {len(checkpoints_loaded)} cached state dictionaries")
        checkpoints_loaded.clear()
    
    # 3. Clear torch CUDA caches
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    # 4. Run a single garbage collection pass
    count = gc.collect()
    if count:
        print(f"GC pass: collected {count} objects")
    
    # 5. Report memory change
    post_mem = process.memory_info().rss
    mem_diff = (post_mem - pre_mem) / (1024 * 1024)
    print(f"Memory change: {mem_diff:.2f} MB ({post_mem/(1024*1024*1024):.2f} GB total)")
    
    # Special measure for large leaks
    global peak_memory_usage, models_loaded_count
    models_loaded_count += 1
    peak_memory_usage = max(peak_memory_usage, post_mem)
    
    return f"Memory cleanup: {post_mem/(1024*1024*1024):.2f} GB used"

disable_checkpoint_caching = True  # Global flag to completely disable checkpoint caching

def get_checkpoint_state_dict(checkpoint_info: CheckpointInfo, timer):
    global disable_checkpoint_caching

    model_dirs.ensure_file_volume_available(checkpoint_info.filename, label="checkpoint", fresh=True)

    try:
        sd_model_hash = checkpoint_info.calculate_shorthash()
        timer.record("calculate hash")

        # Completely disable checkpoint caching - always load fresh
        print(f"Loading weights [{sd_model_hash}] from {checkpoint_info.filename}")

        # Use a more direct loading approach to avoid duplicate copies
        if checkpoint_info.filename.lower().endswith('.gguf'):
            from modules_forge.gguf import reader
            res, metadata = reader.load(checkpoint_info.filename)
        elif checkpoint_info.is_safetensors:
            import safetensors.torch
            from modules_forge import vae_nan
            # Load directly to the appropriate device
            device = shared.weight_load_location or model_management.get_torch_device()
            vae_nan.sync_disable_mmap()

            if shared.opts.disable_mmap_load_safetensors or getattr(shared.cmd_opts, 'disable_mmap', False):
                with torch.no_grad():
                    with open(checkpoint_info.filename, 'rb') as fh:
                        data = fh.read()
                    res = safetensors.torch.load(data)
                    # Move tensors to target device
                    res = {k: v.to(device) for k, v in res.items()}
                    del data  # Immediately delete raw data
                metadata = read_safetensors_header_metadata(checkpoint_info.filename)
            else:
                # Direct file loading to device
                res, metadata = comfy.utils.load_torch_file(checkpoint_info.filename, device=torch.device(device), return_metadata=True)
        else:
            # For regular checkpoints
            from modules import safe

            res = safe.load_with_extra(
                checkpoint_info.filename,
                map_location=shared.weight_load_location or model_management.get_torch_device(),
            )
            if res is None:
                raise RuntimeError(f"Safe unpickle rejected checkpoint file: {checkpoint_info.filename}")
            res = get_state_dict_from_checkpoint(res)
            metadata = None
    except OSError as exc:
        wrapped = _wrap_storage_read_error(checkpoint_info.filename, exc)
        log.error("[sd_models] %s", wrapped)
        raise wrapped from exc

    timer.record("load weights from disk")
    return res, metadata


def read_safetensors_header_metadata(filename):
    with safetensors.safe_open(filename, "pt") as f:
        return f.metadata()


class SkipWritingToConfig:
    """This context manager prevents load_model_weights from writing checkpoint name to the config when it loads weight."""

    skip = False
    previous = None

    def __enter__(self):
        self.previous = SkipWritingToConfig.skip
        SkipWritingToConfig.skip = True
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        SkipWritingToConfig.skip = self.previous


def set_model_type(model, state_dict):
    model.is_sd1 = False
    model.is_sd2 = False
    model.is_sdxl = False
    model.is_ssd = False
    model.is_sd3 = False

    if "model.diffusion_model.x_embedder.proj.weight" in state_dict:
        model.is_sd3 = True
        model.model_type = ModelType.SD3
    elif hasattr(model, 'conditioner'):
        model.is_sdxl = True

        if 'model.diffusion_model.middle_block.1.transformer_blocks.0.attn1.to_q.weight' not in state_dict.keys():
            model.is_ssd = True
            model.model_type = ModelType.SSD
        else:
            model.model_type = ModelType.SDXL
    elif hasattr(model.cond_stage_model, 'model'):
        model.is_sd2 = True
        model.model_type = ModelType.SD2
    else:
        model.is_sd1 = True
        model.model_type = ModelType.SD1


def set_model_fields(model):
    # Prefer latent info from the wrapped model/latent_format when available.
    if hasattr(model, "latent_format"):
        model.latent_channels = getattr(model.latent_format, "latent_channels", 4)
        model.latent_dimensions = getattr(model.latent_format, "latent_dimensions", 2)
    elif hasattr(model, "model") and hasattr(getattr(model, "model"), "latent_format"):
        lf = model.model.latent_format
        model.latent_channels = getattr(lf, "latent_channels", 4)
        model.latent_dimensions = getattr(lf, "latent_dimensions", 2)
    elif not hasattr(model, 'latent_channels'):
        model.latent_channels = 4


def load_model_weights(model, checkpoint_info: CheckpointInfo, state_dict, timer):
    return


class SdModelData:
    def __init__(self):
        self.sd_model = None
        self.loaded_sd_models = []
        self.was_loaded_at_least_once = False
        self.lock = threading.Lock()
        self._active_checkpoint_setting = None
        self._refiner_swapped = False
        self._in_memory_custom_model = False

    def get_sd_model(self):
        # --skip-load-model-at-start or Load on Generation: reading shared.sd_model before generation does not load one
        if (
            self.was_loaded_at_least_once
            or shared.cmd_opts.skip_load_model_at_start
            or getattr(shared.opts, 'skip_load_model_at_start', False)
            or is_deferred_load_mode()
        ):
            return self.sd_model

        if self.sd_model is None:
            with self.lock:
                if self.sd_model is not None or self.was_loaded_at_least_once:
                    return self.sd_model

                try:
                    load_model()

                except Exception as e:
                    errors.display(e, "loading stable diffusion model", full_traceback=True)
                    print("", file=sys.stderr)
                    print("Stable diffusion model failed to load", file=sys.stderr)
                    self.sd_model = None

        return self.sd_model

    def set_sd_model(self, v, already_loaded=False):
        self.sd_model = v
        if v is None:
            self._active_checkpoint_setting = None
            self._refiner_swapped = False
            self._in_memory_custom_model = False
        elif SkipWritingToConfig.skip:
            self._refiner_swapped = True
            self._in_memory_custom_model = False
        else:
            self._active_checkpoint_setting = getattr(shared.opts, 'sd_model_checkpoint', None)
            self._refiner_swapped = False
            self._in_memory_custom_model = v not in self.loaded_sd_models
        if v is not None:
            db = sd_hijack.model_hijack.embedding_db
            if db.expected_shape != db.get_expected_shape():
                db.load_textual_inversion_embeddings(force_reload=True)
        if already_loaded:
            sd_vae.base_vae = getattr(v, "base_vae", None)
            sd_vae.loaded_vae_file = getattr(v, "loaded_vae_file", None)
            # with no base VAE stored, the next VAE load has to store the one the model has now unless an external VAE is already active
            sd_vae.checkpoint_info = v.sd_checkpoint_info if (sd_vae.base_vae is not None or sd_vae.loaded_vae_file is not None) else None


model_data = SdModelData()


def get_empty_cond(sd_model):

    p = processing.StableDiffusionProcessingTxt2Img()
    extra_networks.activate(p, {})

    if hasattr(sd_model, 'get_learned_conditioning'):
        d = sd_model.get_learned_conditioning([""])
    else:
        d = sd_model.cond_stage_model([""])

    if isinstance(d, dict):
        d = d['crossattn']

    return d


def send_model_to_cpu(m):
    pass


def model_target_device(m):
    return devices.device


def send_model_to_device(m):
    if m is None:
        return
    objects = getattr(m, "forge_objects", None)
    if objects is None:
        return
    patchers = []
    for attr in ("unet", "clip", "vae", "audio_vae"):
        obj = getattr(objects, attr, None)
        if obj is None:
            continue
        patcher = getattr(obj, "patcher", obj)
        if isinstance(patcher, ModelPatcher):
            patchers.append(patcher)
    if patchers:
        model_management.load_models_gpu(patchers)


def send_model_to_trash(m):
    pass


def _sdnq_attn_load_settings():
    if attention_kernel.option() != 'sdnq':
        return {}
    return {
        'sdnq_attn_dtype': getattr(shared.opts, 'sdnq_attn_dtype', 'int8'),
        'sdnq_attn_smooth_k': getattr(shared.opts, 'sdnq_attn_smooth_k', True),
        'sdnq_attn_hadamard': getattr(shared.opts, 'sdnq_attn_hadamard', False),
    }


def load_settings_changed(model):
    """Why a loaded model no longer matches the settings a fresh load of it would read, None if it still does"""
    recorded = getattr(model, 'load_settings', None)
    if recorded is None:
        return None
    from modules_forge import multigpu, sdnq_quant
    primary = str(multigpu.active_primary_device())
    if recorded.get('primary_device') and recorded['primary_device'] != primary:
        return f"it was loaded on primary GPU {recorded['primary_device']}, primary GPU is now {primary}"
    for key in ('sd_unet_device', 'sd_text_encoder_device', 'sd_vae_device'):
        if key in recorded:
            cur_dev = multigpu.normalize_device_option(getattr(shared.opts, key, 'Default'))
            if recorded[key] != cur_dev:
                return f"it was loaded with {key} {recorded[key]}, the setting is now {cur_dev}"
    if multigpu.is_available():
        rec_te_shard = multigpu.normalize_te_shard_mode(recorded.get('multigpu_te_shard_mode', 'Off'))
        cur_te_shard = multigpu.normalize_te_shard_mode(getattr(shared.opts, 'multigpu_te_shard_mode', 'Off'))
        if rec_te_shard != cur_te_shard:
            return f"it was loaded with multigpu_te_shard_mode {rec_te_shard}, the setting is now {cur_te_shard}"
        if cur_te_shard != "off":
            rec_devs = multigpu.normalize_shard_devices_option(recorded.get('multigpu_shard_devices', 'Auto (All GPUs)'))
            cur_devs = multigpu.normalize_shard_devices_option(getattr(shared.opts, 'multigpu_shard_devices', 'Auto (All GPUs)'))
            if rec_devs != cur_devs:
                return f"it was loaded with multigpu_shard_devices {rec_devs}, the setting is now {cur_devs}"
            if cur_te_shard in ("tp", "auto"):
                rec_bal = multigpu.normalize_tp_balance_setting(recorded.get('multigpu_tp_balance', 'Auto (Proportional / Asymmetric)'))
                cur_bal = multigpu.normalize_tp_balance_setting(getattr(shared.opts, 'multigpu_tp_balance', 'Auto (Proportional / Asymmetric)'))
                if rec_bal != cur_bal:
                    return f"it was loaded with multigpu_tp_balance {rec_bal}, the setting is now {cur_bal}"
            if cur_te_shard in ("pp", "auto"):
                rec_res = multigpu.normalize_vram_pool_reserve_mb(recorded.get('multigpu_vram_pool_reserve_mb', 512))
                cur_res = multigpu.normalize_vram_pool_reserve_mb(getattr(shared.opts, 'multigpu_vram_pool_reserve_mb', 512))
                if rec_res != cur_res:
                    return f"it was loaded with multigpu_vram_pool_reserve_mb {rec_res}, the setting is now {cur_res}"
            rec_offload = multigpu.normalize_cpu_offload_mode(recorded.get('multigpu_cpu_offload_mode', 'Auto (Overflow to CPU)'))
            cur_offload = multigpu.normalize_cpu_offload_mode(getattr(shared.opts, 'multigpu_cpu_offload_mode', 'Auto (Overflow to CPU)'))
            if rec_offload != cur_offload:
                return f"it was loaded with multigpu_cpu_offload_mode {rec_offload}, the setting is now {cur_offload}"
            rec_cap = multigpu.normalize_max_vram_per_gpu_option(recorded.get('multigpu_max_vram_per_gpu_gb', ''))
            cur_cap = multigpu.normalize_max_vram_per_gpu_option(getattr(shared.opts, 'multigpu_max_vram_per_gpu_gb', ''))
            if rec_cap != cur_cap:
                return f"it was loaded with multigpu_max_vram_per_gpu_gb {rec_cap or 'auto'}, the setting is now {cur_cap or 'auto'}"
    dtype = forge_loader.unet_dtype_option()
    if recorded['sd_unet_dtype'] != dtype:
        return f"it was loaded with sd_unet_dtype {recorded['sd_unet_dtype']}, the setting is now {dtype}"
    kernel = attention_kernel.option()
    if recorded.get('attention_kernel', 'Automatic') != kernel:
        return f"it was loaded with attention_kernel {recorded.get('attention_kernel', 'Automatic')}, the setting is now {kernel}"
    changed = torch_compile.load_settings_changed(recorded, forge_loader.args)
    if changed:
        return changed
    family = role_loader.native_diffusion_model(model.filename)
    if model is model_data.sd_model and role_loader.is_incomplete_multi_te_selection(model):
        current = recorded['sd_text_encoder']
    elif family is None:
        current = getattr(shared.opts, 'sd_text_encoder', 'Automatic')
    else:
        try:
            current = role_loader.text_encoder_option(family, model.sd_checkpoint_info, fallback=False).label
        except RuntimeError:
            # the setting does not resolve for this family: the loaded text encoder stays
            current = recorded['sd_text_encoder']
    if recorded['sd_text_encoder'] != current:
        return f"it was loaded with text encoder {recorded['sd_text_encoder']}, the setting is now {current}"
    te_dtype = forge_loader.text_encoder_dtype_option()
    if recorded.get('sd_text_encoder_dtype', 'Automatic') != te_dtype:
        return f"it was loaded with sd_text_encoder_dtype {recorded.get('sd_text_encoder_dtype', 'Automatic')}, the setting is now {te_dtype}"
    vae_dtype = forge_loader.vae_dtype_option()
    if recorded.get('sd_vae_dtype', 'Automatic') != vae_dtype:
        return f"it was loaded with sd_vae_dtype {recorded.get('sd_vae_dtype', 'Automatic')}, the setting is now {vae_dtype}"
    sdnq_changed = sdnq_quant.load_settings_changed(recorded)
    if sdnq_changed:
        return sdnq_changed
    if kernel == 'sdnq':
        for attn_key, default_val in (
            ('sdnq_attn_dtype', 'int8'),
            ('sdnq_attn_smooth_k', True),
            ('sdnq_attn_hadamard', False),
        ):
            cur_val = getattr(shared.opts, attn_key, default_val)
            if attn_key in recorded and recorded[attn_key] != cur_val:
                return f"it was loaded with {attn_key} {recorded[attn_key]}, the setting is now {cur_val}"
    return None


def load_model(checkpoint_info=None, already_loaded_state_dict=None, forced_reload=False):
    import logging as log
    global model_data

    checkpoint_info = checkpoint_info or select_checkpoint()
    timer = Timer()

    same_checkpoint_reload = False
    # Check if the model is already loaded BEFORE hitting disk / safetensors header rejection
    if not forced_reload:
        for i, loaded_model in enumerate(model_data.loaded_sd_models):
            if loaded_model.filename == checkpoint_info.filename:
                # In instant mode onchange reloads the active model (mode switch reconciles via reload_model_weights_if_changed(reconcile=True));
                # in deferred mode ("Load on Generation") onchange was skipped so we reconcile here on generate.
                switched = loaded_model is not model_data.sd_model
                check_settings = switched or is_deferred_load_mode()
                changed = load_settings_changed(loaded_model) if check_settings else None
                if changed:
                    same_checkpoint_reload = True
                    print(f"Reloading {loaded_model.sd_checkpoint_info.title}: {changed}")
                    model_data.loaded_sd_models.remove(loaded_model)
                    if model_data.sd_model is loaded_model:
                        model_data.set_sd_model(model_data.loaded_sd_models[0] if model_data.loaded_sd_models else None)
                    complete_model_teardown(loaded_model)
                    break
                log.debug(f"Using already loaded model {loaded_model.sd_checkpoint_info.title}")
                # Set this model as active by moving it to the front
                model_data.loaded_sd_models.remove(loaded_model)
                model_data.loaded_sd_models.insert(0, loaded_model)
                model_data.set_sd_model(loaded_model, already_loaded=True)
                load_settings = getattr(loaded_model, 'load_settings', None)
                vae_file = sd_vae.resolve_vae(checkpoint_info.filename).vae if check_settings else None
                # a VAE the model rejected resolves the same again and is not retried
                if check_settings and (load_settings is None or load_settings.get('vae_file') != vae_file):
                    try:
                        sd_vae.reload_vae_weights(loaded_model)
                    except Exception as e:
                        errors.display(e, f"loading the VAE of {loaded_model.sd_checkpoint_info.title}")
                    if load_settings is not None:
                        load_settings['vae_file'] = vae_file
                while len(model_data.loaded_sd_models) > max(shared.opts.sd_checkpoints_limit, 1):
                    unload_first_loaded_model()
                return loaded_model
    else:
        # For forced reload, remove any existing model with the same filename first
        for i, loaded_model in enumerate(model_data.loaded_sd_models):
            if loaded_model.filename == checkpoint_info.filename:
                same_checkpoint_reload = True
                print(f"Forced reload: Unloading existing model {loaded_model.sd_checkpoint_info.title}")
                model_data.loaded_sd_models.remove(loaded_model)
                if model_data.sd_model is loaded_model:
                    model_data.set_sd_model(model_data.loaded_sd_models[0] if model_data.loaded_sd_models else None)
                # Completely unload the existing model
                complete_model_teardown(loaded_model)
                break

    model_dirs.ensure_file_volume_available(checkpoint_info.filename, label="checkpoint", fresh=True)
    role_loader.reject(checkpoint_info.filename)

    loaded_model = None
    # Enforce model limit
    while len(model_data.loaded_sd_models) >= shared.opts.sd_checkpoints_limit:
        unload_first_loaded_model()
    
    from modules_forge import vision_tools
    in_active_job = getattr(shared.state, "job_count", 0) != 0
    skip_vision_unload = (
        same_checkpoint_reload
        or SkipWritingToConfig.skip
        or (in_active_job and vision_tools.cached_tool_is_preprocessor())
    )
    if not skip_vision_unload and vision_tools.has_cached_models():
        vision_tools.unload_vision_models()

    # Force memory deallocation
    force_memory_deallocation()
    timer.record("memory cleanup")

    current_loaded_models = len(model_data.loaded_sd_models)
    print(f"Loading model {checkpoint_info.title} ({current_loaded_models + 1} of {shared.opts.sd_checkpoints_limit})")

    # State dict handling with explicit scoping
    sd_model = None
    try:
        if already_loaded_state_dict is not None:
            state_dict = already_loaded_state_dict
            metadata = read_safetensors_header_metadata(checkpoint_info.filename) if checkpoint_info.is_safetensors else None
        else:
            state_dict, metadata = get_checkpoint_state_dict(checkpoint_info, timer)

        # Load the model
        sd_model = forge_loader.load_model_for_a1111(timer=timer, checkpoint_info=checkpoint_info, state_dict=state_dict, metadata=metadata)
        sd_model.filename = checkpoint_info.filename
        if not hasattr(sd_model, 'load_settings'):
            # the A1111 path applies the text encoder setting after the load, in this function
            from modules_forge import multigpu, sdnq_quant
            sd_model.load_settings = {
                'sd_unet_dtype': sd_model.weights_info['selected'],
                'sd_text_encoder': getattr(shared.opts, 'sd_text_encoder', 'Automatic'),
                'sd_text_encoder_dtype': forge_loader.text_encoder_dtype_option(),
                'sd_vae_dtype': forge_loader.vae_dtype_option(),
                'attention_kernel': attention_kernel.option(),
                **multigpu.load_settings(),
                **torch_compile.load_settings(sd_model),
                **sdnq_quant.load_settings(),
                **_sdnq_attn_load_settings(),
            }
    finally:
        # Always clear state dict, even on failure
        if 'state_dict' in locals():
            del state_dict
            gc.collect()

    # Only proceed if model loaded successfully
    if sd_model is not None:
        model_data.loaded_sd_models.insert(0, sd_model)  # Add new model to the front
        if not SkipWritingToConfig.skip and getattr(checkpoint_info, "title", None):
            use_short = getattr(shared.opts, "sd_checkpoint_dropdown_use_short", False)
            canonical_ckpt = (
                getattr(checkpoint_info, "short_title", checkpoint_info.title)
                if use_short
                else checkpoint_info.title
            )
            shared.opts.data["sd_model_checkpoint"] = canonical_ckpt
        model_data.set_sd_model(sd_model)
        model_data.was_loaded_at_least_once = True
        vae_preserver = VAEStructurePreserver()
        sd_model.forge_objects.vae_preserver = vae_preserver
        # sd_model.set_injections("vae_protection", [vae_preserver]) #This seems to give issues, have to check if injection is needed for the fix

        shared.opts.data["sd_checkpoint_hash"] = checkpoint_info.sha256

        sd_vae.delete_base_vae()
        sd_vae.clear_loaded_vae()
        vae_file, vae_source = sd_vae.resolve_vae(checkpoint_info.filename).tuple()
        sd_model.load_settings['vae_file'] = vae_file
        sd_vae.load_vae(sd_model, vae_file, vae_source)
        timer.record("load VAE")
        # validate_and_fix_vae(sd_model) # comment it for now, go back if any issue happens.
        timer.record("load textual inversion embeddings")

        script_callbacks.model_loaded_callback(sd_model)
        timer.record("scripts callbacks")

        try:
            from modules import sd_text_encoder
            # Only apply text encoder if we haven't already loaded a separate one during model loading
            if not hasattr(sd_model, '_separate_te_loaded'):
                sd_text_encoder.apply_text_encoder()
            else:
                print("Skipping apply_text_encoder() - separate TE already loaded during model initialization")
            timer.record("apply text encoder")
        except Exception as e:
            print(f"Warning: Error applying text encoder: {e}")

        with torch.no_grad():
            sd_model.cond_stage_model_empty_prompt = None if isinstance(sd_model, forge_model.NativeModel) else get_empty_cond(sd_model)
        timer.record("calculate empty prompt")

        print(f"Model {checkpoint_info.title} loaded in {timer.summary()}.")
        forge_memory.invalidate_param_mode_cache()
        from modules_forge import native_pipeline
        native_pipeline.clear_cond_cache()
    else:
        print("Error: Model failed to load")

    return sd_model

def set_model_active(model_index):
    """Set a specific model as active based on its index in loaded_sd_models"""
    global model_data
    
    try:
        model_index = int(model_index)
    except:
        return "Model index must be a number"
    
    if not model_data.loaded_sd_models:
        return "No models currently loaded"
    
    if model_index < 0 or model_index >= len(model_data.loaded_sd_models):
        return f"Invalid model index: {model_index}, valid range is 0-{len(model_data.loaded_sd_models)-1}"
    
    # Get the model we want to activate
    model_to_activate = model_data.loaded_sd_models[model_index]
    
    # If it's already active, no need to do anything
    if model_data.sd_model == model_to_activate:
        return f"Model {model_to_activate.sd_checkpoint_info.title} is already active"
    
    # Move the model to the front of the list and set it as active
    model_data.loaded_sd_models.remove(model_to_activate)
    model_data.loaded_sd_models.insert(0, model_to_activate)
    model_data.set_sd_model(model_to_activate, already_loaded=True)
    
    return f"Activated model: {model_to_activate.sd_checkpoint_info.title}"

def unload_first_loaded_model():
    """Completely unload the first loaded model using aggressive teardown"""
    global model_data
    if not model_data.loaded_sd_models:
        return

    first_loaded_model = model_data.loaded_sd_models.pop(-1)  # Remove the last item (first loaded)
    if model_data.sd_model is first_loaded_model:
        model_data.set_sd_model(model_data.loaded_sd_models[0] if model_data.loaded_sd_models else None)
    
    # Get the model name safely
    if hasattr(first_loaded_model, 'sd_checkpoint_info'):
        if hasattr(first_loaded_model.sd_checkpoint_info, 'title'):
            model_name = first_loaded_model.sd_checkpoint_info.title
        else:
            model_name = str(first_loaded_model.sd_checkpoint_info)
    elif hasattr(first_loaded_model, 'filename'):
        model_name = first_loaded_model.filename
    else:
        model_name = "Unknown"
        
    print(f"Unloading first loaded model: {model_name}")
    
    # Complete teardown of the model
    complete_model_teardown(first_loaded_model)
    
    # Force reference removal
    first_loaded_model = None
    
    # Force GC
    gc.collect()
    gc.collect()
    
    # Get memory statistics
    import psutil
    process = psutil.Process()
    mem_info = process.memory_info()
    print(f"Current memory usage after unload: RSS={mem_info.rss/(1024*1024*1024):.2f} GB")
    
    return None  # Return None instead of the model to ensure no references remain

def reuse_model_from_already_loaded(sd_model, checkpoint_info, timer):
    pass


LOAD_MODE_INSTANT = "Load when selected (instant)"
LOAD_MODE_DEFERRED = "Load on Generation"


def is_deferred_load_mode():
    return getattr(shared.opts, 'sd_checkpoint_load_mode', LOAD_MODE_DEFERRED) == LOAD_MODE_DEFERRED


def selected_checkpoint_is_loaded():
    model = model_data.sd_model
    if model is None:
        return False
    picked = get_closet_checkpoint_match(getattr(shared.opts, 'sd_model_checkpoint', None))
    loaded_info = getattr(model, 'sd_checkpoint_info', None)
    return bool(picked is not None and loaded_info is not None and picked.filename == loaded_info.filename)


def reload_model_weights(sd_model=None, info=None, forced_reload=False):
    return load_model(info, forced_reload=forced_reload)


def reload_model_weights_if_changed(sd_model=None, info=None, reconcile=False):
    if info is not None or model_data.sd_model is None or model_data._refiner_swapped:
        return reload_model_weights(sd_model=sd_model, info=info)
    if getattr(shared.opts, 'sd_model_checkpoint', None) != model_data._active_checkpoint_setting:
        return reload_model_weights(sd_model=sd_model, info=info)
    if model_data._in_memory_custom_model:
        return model_data.sd_model
    skip_enabled = (
        getattr(shared.opts, 'reload_checkpoint_only_when_changed', False)
        or getattr(shared.cmd_opts, 'only_reload_changed_checkpoint', False)
    )
    if not skip_enabled and not reconcile:
        return reload_model_weights(sd_model=sd_model, info=info)
    if load_settings_changed(model_data.sd_model) is not None:
        return reload_model_weights(sd_model=sd_model, info=info, forced_reload=True)
    loaded_ckpt = getattr(getattr(model_data.sd_model, 'sd_checkpoint_info', None), 'filename', None)
    if loaded_ckpt:
        vae_file = sd_vae.resolve_vae(loaded_ckpt).vae
        load_settings = getattr(model_data.sd_model, 'load_settings', None)
        recorded_vae = load_settings.get('vae_file') if isinstance(load_settings, dict) and 'vae_file' in load_settings else sd_vae.loaded_vae_file
        if vae_file != recorded_vae and vae_file != getattr(model_data.sd_model, 'vae_rejected', None):
            try:
                sd_vae.reload_vae_weights(model_data.sd_model)
            except Exception as e:
                errors.display(e, f"loading the VAE of {model_data.sd_model.sd_checkpoint_info.title}")
                family_ui.notify_warning(f"Notice: failed to load VAE for {model_data.sd_model.sd_checkpoint_info.title} ({e}). Keeping the previous VAE")
            if isinstance(load_settings, dict):
                load_settings['vae_file'] = vae_file
    return model_data.sd_model


def unload_model_weights(model=None):
    """Unload the currently active model to RAM"""
    if model is None:
        model = model_data.sd_model
        
    if model is None:
        from modules_forge import vision_tools
        if vision_tools.has_cached_models():
            vision_tools.unload_vision_models()
            gc.collect()
            model_management.soft_empty_cache(force=True)
            return "Unloaded cached vision tool models"
        return "No model is currently loaded"
        
    print(f"Unloading model weights for {model.sd_checkpoint_info.title}")
    
    try:
        model_management.unload_all_models()
    finally:
        forge_memory.drop_unloaded_models()
        from modules import face_restoration_utils
        from modules_forge import vision_tools
        face_restoration_utils.offload_face_restorers()
        vision_tools.unload_vision_models()
    
    gc.collect()
    model_management.soft_empty_cache(force=True)
    
    return f"Unloaded model {model.sd_checkpoint_info.title} to RAM"

def load_model_to_device(model=None):
    """Load a model from RAM to VRAM"""
    if model is None:
        model = model_data.sd_model
        
    if model is None:
        return "No model is currently loaded"
    
    print(f"Loading model weights for {model.sd_checkpoint_info.title} to device")
    
    if hasattr(model, 'model_load'):
        model.model_load()
    else:
        device = model_management.get_torch_device()
        model.to(device)
    
    return f"Loaded model {model.sd_checkpoint_info.title} to device"

def list_loaded_models():
    """Return a list of all currently loaded models"""
    if not model_data.loaded_sd_models:
        return "No models currently loaded"
    
    import psutil
    process = psutil.Process()
    total_ram = process.memory_info().rss / (1024 * 1024 * 1024)
    
    result = f"Currently loaded models (Total RAM: {total_ram:.2f} GB):\n"
    for i, model in enumerate(model_data.loaded_sd_models):
        active = " (active)" if model == model_data.sd_model else ""
        result += f"[{i}] {model.sd_checkpoint_info.title}{active}\n"
    
    return result

def unload_specific_model(model_index):
    """Unload a specific model by index"""
    try:
        model_index = int(model_index)
    except:
        return "Model index must be a number"
    
    if not model_data.loaded_sd_models:
        return "No models currently loaded"
    
    if model_index < 0 or model_index >= len(model_data.loaded_sd_models):
        return f"Invalid model index: {model_index}, valid range is 0-{len(model_data.loaded_sd_models)-1}"
    
    model_to_unload = model_data.loaded_sd_models[model_index]
    name = model_to_unload.sd_checkpoint_info.title
    
    # Check if we're unloading the active model
    is_active = model_to_unload == model_data.sd_model
    
    # If unloading active model, switch to another model first
    if is_active and len(model_data.loaded_sd_models) > 1:
        new_index = 0 if model_index != 0 else 1
        new_active_model = model_data.loaded_sd_models[new_index]
        print(f"Switching active model from {name} to {new_active_model.sd_checkpoint_info.title}")
        model_data.set_sd_model(new_active_model, already_loaded=True)
    
    # Remove from list
    model_data.loaded_sd_models.pop(model_index)
    
    # Unload model
    if hasattr(model_to_unload, 'model_unload'):
        print(f"Calling model_unload() for {name}")
        model_to_unload.model_unload()
    complete_model_teardown(model_to_unload)
    
    # Force cleanup
    gc.collect()
    model_management.soft_empty_cache(force=True)
    
    status = f"Unloaded model: {name}"
    if is_active and len(model_data.loaded_sd_models) == 0:
        model_data.set_sd_model(None)
        status += "\nWarning: No active model remaining"
    
    return status


def apply_token_merging(sd_model, token_merging_ratio):
    if token_merging_ratio <= 0:
        return

    family = getattr(sd_model, "family", None)
    if getattr(family, "caps", {}).get("unet_blocks") is False:
        return

    stride = int(shared.opts.token_merging_stride)
    if stride <= 1:
        return

    print(f'token_merging_ratio = {token_merging_ratio}')

    from modules_forge import token_merging

    sd_model.forge_objects.unet = token_merging.patch_model(
        unet=sd_model.forge_objects.unet,
        ratio=token_merging_ratio,
        stride=stride,
        max_downsample=int(shared.opts.token_merging_downsample),
        no_rand=shared.opts.token_merging_no_rand,
    )
