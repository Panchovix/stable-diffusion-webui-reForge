import os
from collections import namedtuple

import torch
import safetensors.torch

from PIL import Image

from modules import catalog_scan, model_dirs, shared, devices, errors, hashes, cache

from modules.textual_inversion.image_embedding import embedding_from_b64, extract_image_data_embed


TextualInversionTemplate = namedtuple("TextualInversionTemplate", ["name", "path"])
textual_inversion_templates = {}
_UNSET = object()


def list_textual_inversion_templates():
    global textual_inversion_templates
    build_seq = catalog_scan.begin_catalog_build("textual_inversion_templates")
    templates_dir = shared.cmd_opts.textual_inversion_templates_dir
    new_templates = {}
    if templates_dir:
        scan_results = catalog_scan.scan_file_origins(
            "textual_inversion_templates",
            [templates_dir],
            warn_unavailable=False,
            prune_others=True,
        )
        for res in scan_results:
            for path in res.items:
                fn = os.path.basename(path)
                new_templates[fn] = TextualInversionTemplate(fn, path)

    def _publish():
        global textual_inversion_templates
        textual_inversion_templates = new_templates

    catalog_scan.publish_catalog_if_latest("textual_inversion_templates", build_seq, _publish)
    return textual_inversion_templates


class Embedding:
    def __init__(self, vec, name, step=None):
        self.vec = vec
        self.name = name
        self.step = step
        self.shape = None
        self.vectors = 0
        self.cached_checksum = None
        self.sd_checkpoint = None
        self.sd_checkpoint_name = None
        self.optimizer_state_dict = None
        self.filename = None
        self.hash = None
        self.shorthash = None

    def save(self, filename):
        embedding_data = {
            "string_to_token": {"*": 265},
            "string_to_param": {"*": self.vec},
            "name": self.name,
            "step": self.step,
            "sd_checkpoint": self.sd_checkpoint,
            "sd_checkpoint_name": self.sd_checkpoint_name,
        }

        torch.save(embedding_data, filename)

    def checksum(self):
        if self.cached_checksum is not None:
            return self.cached_checksum

        def const_hash(a):
            r = 0
            for v in a:
                r = (r * 281 ^ int(v) * 997) & 0xFFFFFFFF
            return r

        self.cached_checksum = f'{const_hash(self.vec.reshape(-1) * 100) & 0xffff:04x}'
        return self.cached_checksum

    def set_hash(self, v):
        self.hash = v
        self.shorthash = self.hash[0:12]


class DirWithTextualInversionEmbeddings:
    def __init__(self, path):
        self.path = path
        self.mtime = None

    def has_changed(self):
        if not model_dirs.is_path_volume_available(self.path, fresh=False):
            return False
        try:
            if not os.path.isdir(self.path):
                return False
            mt = os.path.getmtime(self.path)
        except OSError:
            return False
        if self.mtime is None or mt > self.mtime:
            return True
        return False

    def update(self):
        if not model_dirs.is_path_volume_available(self.path, fresh=False):
            return
        try:
            if not os.path.isdir(self.path):
                return
            self.mtime = os.path.getmtime(self.path)
        except OSError:
            return


class EmbeddingDatabase:
    def __init__(self):
        self.ids_lookup = {}
        self.word_embeddings = {}
        self.catalog_revision = 0
        self.skipped_embeddings = {}
        self.expected_shape = -1
        self.embedding_dirs = {}
        self.previously_displayed_embeddings = ()
        self.image_embedding_cache = cache.cache('image-embedding')

    def add_embedding_dir(self, path):
        self.embedding_dirs[path] = DirWithTextualInversionEmbeddings(path)

    def clear_embedding_dirs(self):
        self.embedding_dirs.clear()

    def register_embedding(self, embedding, model):
        return self.register_embedding_by_name(embedding, model, embedding.name)

    def _register_embedding_into(self, ids_lookup, word_embeddings, embedding, model, name):
        ids = model.cond_stage_model.tokenize([name])[0]
        first_id = ids[0]
        if first_id not in ids_lookup:
            ids_lookup[first_id] = []
        if name in word_embeddings:
            # remove old one from the lookup list
            lookup = [x for x in ids_lookup[first_id] if x[1].name != name]
        else:
            lookup = ids_lookup[first_id]
        if embedding is not None:
            lookup = lookup + [(ids, embedding)]
        ids_lookup[first_id] = sorted(lookup, key=lambda x: len(x[0]), reverse=True)
        if embedding is None:
            # unregister embedding with specified name
            if name in word_embeddings:
                del word_embeddings[name]
            if len(ids_lookup[first_id]) == 0:
                del ids_lookup[first_id]
            return None
        word_embeddings[name] = embedding
        return embedding

    def register_embedding_by_name(self, embedding, model, name):
        return self._register_embedding_into(self.ids_lookup, self.word_embeddings, embedding, model, name)

    def _loaded_sd_model(self):
        from modules import sd_models
        model_data = sd_models.model_data
        loaded = getattr(model_data, 'sd_model', None)
        if loaded is not None:
            return loaded
        getter = getattr(model_data, 'get_sd_model', None)
        if callable(getter) and getattr(getter, '__func__', None) is not getattr(type(model_data), 'get_sd_model', None):
            return getter()
        return None

    def get_expected_shape(self):
        sd_model = self._loaded_sd_model()
        cond_stage = getattr(sd_model, 'cond_stage_model', None)
        if cond_stage is None or not hasattr(cond_stage, 'encode_embedding_init_text'):
            return None
        devices.torch_npu_set_device()
        vec = cond_stage.encode_embedding_init_text(",", 1)
        return vec.shape[1]
    
    def read_embedding_from_image(self, path, name):
        try:
            ondisk_mtime = os.path.getmtime(path)
            if (cache_embedding := self.image_embedding_cache.get(path)) and ondisk_mtime == cache_embedding.get('mtime', 0):
                # cache will only be used if the file has not been modified time matches
                return cache_embedding.get('data', None), cache_embedding.get('name', None)
            embed_image = Image.open(path)
            if hasattr(embed_image, 'text') and 'sd-ti-embedding' in embed_image.text:
                data = embedding_from_b64(embed_image.text['sd-ti-embedding'])
                name = data.get('name', name)
            elif data := extract_image_data_embed(embed_image):
                name = data.get('name', name)
            if data is None or shared.opts.textual_inversion_image_embedding_data_cache:
                # data of image embeddings only will be cached if the option textual_inversion_image_embedding_data_cache is enabled
                # results of images that are not embeddings will allways be cached to reduce unnecessary future disk reads
                self.image_embedding_cache[path] = {'data': data, 'name': None if data is None else name, 'mtime': ondisk_mtime}
            return data, name
        except Exception:
            errors.report(f"Error loading embedding {path}", exc_info=True)
        return None, None

    def load_from_file(self, path, filename, *, _target_ids_lookup=None, _target_word_embeddings=None, _target_skipped_embeddings=None, _expected_shape=_UNSET):
        model_dirs.ensure_file_volume_available(path, label="embedding", fresh=True)
        name, ext = os.path.splitext(filename)
        ext = ext.upper()

        if ext in ['.PNG', '.WEBP', '.JXL', '.AVIF']:
            _, second_ext = os.path.splitext(name)
            if second_ext.upper() == '.PREVIEW':
                return

            data, name = self.read_embedding_from_image(path, name)
            if data is None:
                return
        elif ext in ['.BIN', '.PT']:
            data = torch.load(path, map_location="cpu")
        elif ext in ['.SAFETENSORS']:
            data = safetensors.torch.load_file(path, device="cpu")
        else:
            return

        if data is not None:
            embedding = create_embedding_from_data(data, name, filename=filename, filepath=path)
            eff_shape = self.expected_shape if _expected_shape is _UNSET else _expected_shape
            ids_lookup = self.ids_lookup if _target_ids_lookup is None else _target_ids_lookup
            word_embeddings = self.word_embeddings if _target_word_embeddings is None else _target_word_embeddings
            skipped_embeddings = self.skipped_embeddings if _target_skipped_embeddings is None else _target_skipped_embeddings

            sd_model = self._loaded_sd_model()
            cond_stage = getattr(sd_model, 'cond_stage_model', None)
            can_register = cond_stage is not None and hasattr(cond_stage, 'tokenize')
            if can_register and (eff_shape == -1 or eff_shape == embedding.shape):
                self._register_embedding_into(ids_lookup, word_embeddings, embedding, sd_model, embedding.name)
            else:
                skipped_embeddings[name] = embedding
        else:
            print(f"Unable to load Textual inversion embedding due to data issue: '{name}'.")


    def load_from_dir(self, embdir, *, _target_ids_lookup=None, _target_word_embeddings=None, _target_skipped_embeddings=None, _expected_shape=_UNSET):
        scan_results = catalog_scan.scan_file_origins(
            "embeddings",
            [embdir.path],
            allowed_extensions=[".pt", ".bin", ".safetensors", ".png", ".webp", ".jxl", ".avif"],
            collect_stat=True,
            warn_unavailable=False,
        )
        for res in scan_results:
            for fullfn, st in res.items:
                fn = os.path.basename(fullfn)
                try:
                    if st.st_size == 0:
                        continue
                    self.load_from_file(
                        fullfn,
                        fn,
                        _target_ids_lookup=_target_ids_lookup,
                        _target_word_embeddings=_target_word_embeddings,
                        _target_skipped_embeddings=_target_skipped_embeddings,
                        _expected_shape=_expected_shape,
                    )
                except Exception:
                    errors.report(f"Error loading embedding {fn}", exc_info=True)
                    continue

    def load_textual_inversion_embeddings(self, force_reload=False):
        embdirs = list(self.embedding_dirs.values())
        if not force_reload:
            need_reload = False
            for embdir in embdirs:
                if embdir.has_changed():
                    need_reload = True
                    break

            if not need_reload:
                return

        build_seq = catalog_scan.begin_catalog_build("embeddings")

        scan_results = catalog_scan.scan_file_origins(
            "embeddings",
            [embdir.path for embdir in embdirs],
            allowed_extensions=[".pt", ".bin", ".safetensors", ".png", ".webp", ".jxl", ".avif"],
            collect_stat=True,
            warn_unavailable=False,
            prune_others=True,
        )

        expected_shape = self.get_expected_shape()
        new_ids_lookup = {}
        new_word_embeddings = {}
        new_skipped_embeddings = {}

        for res in scan_results:
            for fullfn, st in res.items:
                fn = os.path.basename(fullfn)
                try:
                    if st.st_size == 0:
                        continue
                    self.load_from_file(
                        fullfn,
                        fn,
                        _target_ids_lookup=new_ids_lookup,
                        _target_word_embeddings=new_word_embeddings,
                        _target_skipped_embeddings=new_skipped_embeddings,
                        _expected_shape=expected_shape,
                    )
                except Exception:
                    errors.report(f"Error loading embedding {fn}", exc_info=True)
                    continue

        sorted_word_embeddings = {e.name: e for e in sorted(new_word_embeddings.values(), key=lambda e: e.name.lower())}

        def _publish():
            self.expected_shape = expected_shape
            self.ids_lookup = new_ids_lookup
            self.word_embeddings = sorted_word_embeddings
            self.skipped_embeddings = new_skipped_embeddings
            self.catalog_revision = build_seq

            displayed_embeddings = (tuple(sorted_word_embeddings.keys()), tuple(new_skipped_embeddings.keys()))
            if shared.opts.textual_inversion_print_at_load and self.previously_displayed_embeddings != displayed_embeddings:
                self.previously_displayed_embeddings = displayed_embeddings
                print(f"Textual inversion embeddings loaded({len(sorted_word_embeddings)}): {', '.join(sorted_word_embeddings.keys())}")
                if new_skipped_embeddings:
                    print(f"Textual inversion embeddings skipped({len(new_skipped_embeddings)}): {', '.join(new_skipped_embeddings.keys())}")

        if catalog_scan.publish_catalog_if_latest("embeddings", build_seq, _publish):
            for embdir in embdirs:
                embdir.update()

    def find_embedding_at_position(self, tokens, offset):
        token = tokens[offset]
        possible_matches = self.ids_lookup.get(token, None)

        if possible_matches is None:
            return None, None

        for ids, embedding in possible_matches:
            if tokens[offset:offset + len(ids)] == ids:
                return embedding, len(ids)

        return None, None


def create_embedding_from_data(data, name, filename='unknown embedding file', filepath=None):
    if 'string_to_param' in data:  # textual inversion embeddings
        param_dict = data['string_to_param']
        param_dict = getattr(param_dict, '_parameters', param_dict)  # fix for torch 1.12.1 loading saved file from torch 1.11
        assert len(param_dict) == 1, 'embedding file has multiple terms in it'
        emb = next(iter(param_dict.items()))[1]
        vec = emb.detach().to(devices.device, dtype=torch.float32)
        shape = vec.shape[-1]
        vectors = vec.shape[0]
    elif type(data) == dict and 'clip_g' in data and 'clip_l' in data:  # SDXL embedding
        vec = {k: v.detach().to(devices.device, dtype=torch.float32) for k, v in data.items()}
        shape = data['clip_g'].shape[-1] + data['clip_l'].shape[-1]
        vectors = data['clip_g'].shape[0]
    elif type(data) == dict and type(next(iter(data.values()))) == torch.Tensor:  # diffuser concepts
        assert len(data.keys()) == 1, 'embedding file has multiple terms in it'

        emb = next(iter(data.values()))
        if len(emb.shape) == 1:
            emb = emb.unsqueeze(0)
        vec = emb.detach().to(devices.device, dtype=torch.float32)
        shape = vec.shape[-1]
        vectors = vec.shape[0]
    else:
        raise Exception(f"Couldn't identify {filename} as neither textual inversion embedding nor diffuser concept.")

    embedding = Embedding(vec, name)
    embedding.step = data.get('step', None)
    embedding.sd_checkpoint = data.get('sd_checkpoint', None)
    embedding.sd_checkpoint_name = data.get('sd_checkpoint_name', None)
    embedding.vectors = vectors
    embedding.shape = shape

    if filepath:
        embedding.filename = filepath
        embedding.set_hash(hashes.sha256(filepath, "textual_inversion/" + name) or '')

    return embedding
    