import ast
import contextlib
import errno
import functools
import json
import logging
import os
import struct
import tempfile
import threading

logger = logging.getLogger(__name__)
_LAST_SCAN_OSERROR = threading.local()

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map

import comfy.checkpoint_convert
import comfy.diffusers_convert
import comfy.model_detection
import comfy.sd
import comfy.supported_models
import comfy.utils
from modules import cache, paths, shared
from modules_forge import families, family_hints, mossfet_vae, qwen2d_vae
from modules_forge.gguf import reader, remap

EXTENSIONS = ('.safetensors', '.sft', '.gguf', '.ckpt', '.pt', '.pth', '.bin')
HEADERS = ('.safetensors', '.sft', '.gguf')
FOLDERS = {
    'checkpoint': ('Stable-diffusion',),
    'diffusion_model': ('diffusion_models', 'unet'),
    'text_encoder': ('text_encoder', 'text_encoders', 'clip'),
    'vae': ('VAE', 'vae'),
    'lora': ('Lora', 'loras'),
    'upscaler': ('latent_upscale_models',),
    'model_patch': ('model_patches',),
    'clip_vision': ('clip_vision',),
    'audio_encoder': ('audio_encoders',),
    'geometry_estimation': ('geometry_estimation',),
    'detection': ('detection',),
    'background_removal': ('background_removal',),
}
FLAGS = {
    'checkpoint': 'ckpt_dir',
    'diffusion_model': 'diffusion_models_dir',
    'text_encoder': 'text_encoders_dir',
    'vae': 'vae_dir',
    'lora': 'lora_dir',
    'model_patch': 'model_patches_dir',
    'geometry_estimation': 'geometry_estimation_dir',
    'detection': 'detection_dir',
    'background_removal': 'background_removal_dir',
}
LORA_KEYS = ('lora_up', 'lora_down', 'lora_A', 'lora_B', 'lora.up', 'lora.down', 'hada_w1', 'lokr_w1')


def roots(roles=None):
    from modules import model_dirs
    found = {}
    for role, folders in FOLDERS.items():
        if roles is not None and role not in roles:
            continue
        default_candidates = [os.path.join(paths.models_path, folder) for folder in folders]
        extra_candidates = model_dirs.extra_dirs_for_role(role)
        available = [
            *model_dirs.filter_available_dirs(default_candidates, role=role, warn=False),
            *model_dirs.filter_available_dirs(extra_candidates, role=role, warn=True),
        ]
        for root in available:
            try:
                key = os.path.realpath(root)
            except OSError:
                key = root
            found.setdefault(key, root)
    return list(found.values())


def _candidate_roots(roles=None):
    from modules import catalog_scan, model_dirs

    candidates = []
    extra_roles = {}
    for role, folders in FOLDERS.items():
        if roles is not None and role not in roles:
            continue
        for folder in folders:
            candidates.append(os.path.join(paths.models_path, folder))
        for extra in model_dirs.extra_dirs_for_role(role):
            candidates.append(extra)
            key = catalog_scan.normalize_origin_key(extra)
            if key and key not in extra_roles:
                extra_roles[key] = (extra, role)
    return model_dirs.dedupe_real(candidates), extra_roles


def files(root_list, *, prune_others=False):
    from modules import catalog_scan

    def _build_file_entry(origin, raw_item, heartbeat, resolved_origin):
        path, st = raw_item
        if st.st_size <= 0:
            return None
        heartbeat()
        real = os.path.realpath(path)
        heartbeat()
        return (real, path, st.st_size, st.st_mtime_ns)

    found = {}
    scan_results = catalog_scan.scan_file_origins(
        "model_index",
        list(root_list),
        allowed_extensions=EXTENSIONS,
        collect_stat=True,
        follow_symlinks=True,
        warn_unavailable=False,
        prune_others=prune_others,
        entry_builder=_build_file_entry,
        task_key_extra="files",
    )
    for res in scan_results:
        if res.status not in ("ok", "partial_error"):
            continue
        for real, path, size, mtime in res.items:
            found.setdefault(real, (path, size, mtime))
    return found


def read_exact(f, size):
    data = bytearray()
    while len(data) < size:
        chunk = f.read(size - len(data))
        if not chunk:
            raise ValueError('the file ends before the expected bytes')
        data += chunk
    return bytes(data)


class Values(TorchDispatchMode):
    # an operation that needs the data of a header tensor reads that tensor from the file, nothing else is read
    def __init__(self, path, base, header, sd):
        super().__init__()
        self.path, self.base, self.header = path, base, header
        self.names = {id(tensor): name for name, tensor in sd.items()}
        self.keys = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return func(*tree_map(self.value, args), **tree_map(self.value, kwargs or {}))

    def value(self, tensor):
        name = self.names.get(id(tensor)) if isinstance(tensor, torch.Tensor) else None
        if name is None:
            return tensor
        start, end = self.header[name]['data_offsets']
        with open(self.path, 'rb', buffering=0) as f:
            f.seek(self.base + start)
            data = read_exact(f, end - start)
        self.keys.append(name)
        return torch.frombuffer(bytearray(data), dtype=tensor.dtype).reshape(tensor.shape) if data else torch.empty(tensor.shape, dtype=tensor.dtype)

    def detect(self, sd, prefix, metadata):
        with self:
            return attempt(comfy.model_detection.model_config_from_unet, sd, prefix, False, metadata)


def attempt(fn, *args):
    try:
        return fn(*args)
    except Exception:
        return None


@functools.cache
def vae_branches():
    tree = ast.parse(open(comfy.sd.__file__, encoding='utf-8').read())
    init = next(node for cls in tree.body if isinstance(cls, ast.ClassDef) and cls.name == 'VAE' for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == '__init__')
    node = next(node for node in init.body if isinstance(node, ast.If) and ast.unparse(node.test) == 'config is None').body[0]
    branches = []
    while isinstance(node, ast.If):
        branches.append((node.lineno, compile(ast.Expression(node.test), comfy.sd.__file__, 'eval')))
        node = node.orelse[0] if len(node.orelse) == 1 else None
    return branches


def has_parts(config, sd, prefix):
    # keys outside the diffusion model that comfy takes as VAE or text encoder, without the sentinels some classes add,
    # or both parts from sentinels alone: a class that keeps them inside its diffusion model (HiDream-O1)
    rest = {k: v for k, v in sd.items() if not k.startswith(prefix)}
    try:
        vae = config.process_vae_state_dict(comfy.utils.state_dict_prefix_replace(dict(rest), {k: '' for k in config.vae_key_prefix}, filter_keys=True))
        clip = config.process_clip_state_dict(dict(rest)) if config.clip_target(state_dict=dict(rest)) is not None else {}
    except Exception:
        return False
    found = {id(tensor) for tensor in rest.values()}
    return any(id(tensor) in found for tensor in list(vae.values()) + list(clip.values())) or bool(vae and clip)


def detect(path, header, base):
    metadata = header.pop('__metadata__', None) or {}
    sd = {k: torch.empty(v['shape'], dtype=comfy.utils._TYPES.get(v['dtype'], torch.uint8), device='meta') for k, v in header.items()}
    values = Values(path, base, header, sd)
    patch = control_patch(sd)
    if patch is not None:
        return {'role': 'model_patch', 'patch': patch, 'prefix': ''}

    checkpoint = comfy.checkpoint_convert.convert_checkpoint(dict(sd))
    prefix = comfy.model_detection.unet_prefix_from_state_dict(checkpoint)
    config = values.detect(checkpoint, prefix, metadata)
    if config is not None:
        role = 'checkpoint' if has_parts(config, checkpoint, prefix) else 'diffusion_model'
        return {'role': role, 'cls': type(config).__name__, 'prefix': prefix, 'read': values.keys}

    prefix = comfy.model_detection.unet_prefix_from_state_dict(sd)
    unet = comfy.utils.state_dict_prefix_replace(dict(sd), {prefix: ''}, filter_keys=True)
    if len(unet) == 0:
        prefix, unet = '', dict(sd)
    config = values.detect(unet, '', metadata)
    if config is None:
        converted = attempt(comfy.model_detection.convert_diffusers_mmdit, dict(unet), '')
        config = values.detect(converted, '', metadata) if converted is not None else attempt(comfy.model_detection.model_config_from_diffusers_unet, dict(unet))
    if config is not None:
        return {'role': 'diffusion_model', 'cls': type(config).__name__, 'prefix': prefix, 'read': values.keys}

    te = dict(sd)
    if 'transformer.resblocks.0.ln_1.weight' in te:
        te = comfy.utils.clip_text_transformers_convert(te, '', '')
    te_model = comfy.sd.detect_te_model(te)
    if te_model is not None:
        return {'role': 'text_encoder', 'te_model': te_model.name, 'prefix': ''}

    vae = dict(sd)
    if mossfet_vae.is_mossfet_vae(vae):
        return {'role': 'vae', 'vae_branch': 'mossfet', 'prefix': ''}
    if 'decoder.up_blocks.0.resnets.0.norm1.weight' in vae and 'decoder.up_blocks.2.upsamplers.0.upscale_conv.weight' not in vae:
        vae = comfy.diffusers_convert.convert_vae_state_dict(vae)
    if qwen2d_vae.is_qwen2d_vae(vae):
        return {'role': 'vae', 'vae_branch': 'qwen2d', 'prefix': ''}
    line = next((line for line, test in vae_branches() if eval(test, {'sd': vae})), None)
    if line is not None:
        return {'role': 'vae', 'vae_branch': line, 'prefix': ''}

    if any(mark in key for key in sd for mark in LORA_KEYS):
        return {'role': 'lora', 'prefix': None}
    if 'bb.layers.1.blocks.0.attn.relative_position_index' in sd or 'decoder.pyramid_necks.0.weight' in sd:
        return {'role': 'background_removal', 'tool': 'birefnet', 'prefix': ''}
    if (
        ('scale_head.2.weight' in sd or 'points_head.projects.0.weight' in sd or 'head.projects.0.weight' in sd)
        and any(
            k in sd for k in (
                'encoder.backbone.blocks.0.attn.qkv.weight',
                'backbone.blocks.0.attn.qkv.weight',
                'encoder.backbone.encoder.layer.0.attention.attention.query.weight',
                'backbone.encoder.layer.0.attention.attention.query.weight',
            )
        )
    ):
        return {'role': 'geometry_estimation', 'tool': 'moge', 'prefix': ''}
    if 'ray_cond_emb.norm.weight' in sd and 'ray_cond_emb_hand.conv.weight' in sd:
        return {'role': 'detection', 'tool': 'sam3d_body', 'prefix': ''}
    if 'blocks.0.block.0.conv.weight' in sd or 'up.0.block.0.conv1.conv.weight' in sd:
        return {'role': 'upscaler', 'tool': 'hunyuan15_latent_upsampler', 'prefix': ''}
    if 'model.control_model.input_hint_block.0.weight' in sd or 'control_model.input_hint_block.0.weight' in sd:
        return {'role': 'model_patch', 'tool': 'supir', 'prefix': ''}
    if 'layer.0.mlp.gate_proj.weight' in sd and 'layer.31.norm1.weight' in sd:
        return {'role': 'clip_vision', 'vision_arch': 'dinov3_vith', 'prefix': ''}
    if 'layer.23.attention.o_proj.bias' in sd:
        return {'role': 'clip_vision', 'vision_arch': 'dinov3_large', 'prefix': ''}
    if 'encoder.layer.39.layer_scale2.lambda1' in sd:
        return {'role': 'clip_vision', 'vision_arch': 'dino2_giant', 'prefix': ''}
    if 'encoder.layer.23.layer_scale2.lambda1' in sd:
        return {'role': 'clip_vision', 'vision_arch': 'dino2_large', 'prefix': ''}
    if 'vision_model.encoder.layers.47.layer_norm1.weight' in sd:
        return {'role': 'clip_vision', 'vision_arch': 'clip_vision_g', 'prefix': ''}
    if 'vision_model.encoder.layers.30.layer_norm1.weight' in sd:
        return {'role': 'clip_vision', 'vision_arch': 'clip_vision_h', 'prefix': ''}
    if 'vision_model.encoder.layers.22.layer_norm1.weight' in sd:
        return {'role': 'clip_vision', 'vision_arch': 'clip_vision_l', 'prefix': ''}
    return {'role': 'unknown', 'prefix': None}


def scan(path):
    _LAST_SCAN_OSERROR.exc = None
    if not path.lower().endswith(HEADERS):
        return {'format': 'pickle', 'role': 'unknown', 'prefix': None}
    from modules import model_dirs
    entry = {'format': 'unknown', 'role': 'unknown', 'prefix': None}
    try:
        model_dirs.ensure_file_volume_available(path, label="model", fresh=False)
        with open(path, 'rb', buffering=0) as f:
            head = read_exact(f, 8)
            if head[:4] == b'GGUF':
                entry['format'] = 'gguf'
                info = reader.read_header(f, head)
                entry.update(header=info['data_offset'], gguf={'version': info['version'], 'tensors': len(info['tensors']), 'kv': len(info['kv']), 'arch': info['arch'], 'types': reader.types(info)})
                entry.update(reader.detect(info))
                if entry['role'] == 'unknown':
                    entry['unsupported'] = f"GGUF architecture {info['arch']!r} with tensors that match no diffusion model or text encoder the GGUF reader loads"
                return entry
            size = struct.unpack('<Q', head)[0]
            if size > comfy.utils._SAFETENSORS_MAX_HEADER_SIZE:
                raise ValueError('the safetensors header is too large')
            header = json.loads(read_exact(f, size))
        from modules import util
        util.validate_safetensors_file(path)
        entry.update(format='safetensors', header=8 + size)
        entry.update(detect(path, header, 8 + size))
    except OSError as e:
        _LAST_SCAN_OSERROR.exc = e
        entry['error'] = f'{type(e).__name__}: {e}'
    except Exception as e:
        entry['error'] = f'{type(e).__name__}: {e}'
    return entry


def stamp():
    modules = (comfy.model_detection, comfy.supported_models, comfy.sd, comfy.utils, comfy.checkpoint_convert, comfy.diffusers_convert, family_hints, mossfet_vae, qwen2d_vae)
    return [os.stat(module.__file__).st_mtime_ns for module in modules + (reader, remap)] + [os.stat(__file__).st_mtime_ns]


def _cache_location(cache_file):
    from modules import model_dirs

    raw_cache_file = cache_file or os.path.join(cache.cache_dir, 'model_index.json')
    raw_cache_str = str(raw_cache_file).strip() if raw_cache_file else ""
    foreign_cache = not raw_cache_str or model_dirs.is_foreign_or_uri_path(raw_cache_str)
    norm_cache_file = "" if foreign_cache else model_dirs.normalize_config_path(raw_cache_str)
    cache_dir = "" if foreign_cache else (os.path.dirname(norm_cache_file) or ".")
    cache_name = "" if foreign_cache else os.path.basename(norm_cache_file)
    return raw_cache_str, cache_dir, cache_name


def cached_entries(cache_file=None):
    """Read the existing header index without walking model directories."""
    from modules import model_dirs

    _, cache_dir, cache_name = _cache_location(cache_file)
    saved = {}
    if cache_name:
        load_st = model_dirs.probe_path(cache_dir, check_write=False, role="model_index cache")
        if load_st.ok:
            validated_read_path = os.path.join(load_st.normalized, cache_name)
            try:
                with open(validated_read_path, encoding='utf-8') as f:
                    saved = json.load(f)
            except (OSError, ValueError):
                saved = {}

    if not isinstance(saved, dict) or saved.get('stamp') != stamp():
        return {}
    files = saved.get('files')
    return files if isinstance(files, dict) else {}


def cached_entry(known, real_path, st):
    entry = known.get(real_path)
    if isinstance(entry, dict) and (entry.get('size'), entry.get('mtime')) == (st.st_size, st.st_mtime_ns):
        return entry
    return None


def scan_for_catalog(path):
    """Keep filesystem errors distinct from genuinely unrecognized headers."""
    os_error_prefixes = (
        "OSError:",
        "PermissionError:",
        "TimeoutError:",
        "FileNotFoundError:",
        "IsADirectoryError:",
        "NotADirectoryError:",
    )

    _LAST_SCAN_OSERROR.exc = None
    try:
        entry = scan(path)
        if _LAST_SCAN_OSERROR.exc is not None:
            raise _LAST_SCAN_OSERROR.exc
        error = entry.get('error')
        if isinstance(error, str) and error.startswith(os_error_prefixes):
            raise OSError(errno.EIO, error, path)
        return entry
    finally:
        _LAST_SCAN_OSERROR.exc = None


def index(root_list=None, cache_file=None):
    from modules import catalog_scan, model_dirs

    build_scope = "model_index" if root_list is None else None
    build_seq = catalog_scan.begin_catalog_build(build_scope) if build_scope is not None else 0
    known = cached_entries(cache_file)
    entries, fresh = {}, False

    def _build_index_entry(origin, raw_item, heartbeat, resolved_origin):
        path, st = raw_item
        if st.st_size <= 0:
            return None
        heartbeat()
        real = os.path.realpath(path)
        heartbeat()
        cached = cached_entry(known, real, st)
        if cached is not None:
            return (real, path, cached, False)
        scanned = dict(scan_for_catalog(path), size=st.st_size, mtime=st.st_mtime_ns)
        heartbeat()
        return (real, path, scanned, True)

    if root_list is None:
        target_roots, extra_roles = _candidate_roots()
        prune_flag = True
    else:
        target_roots, extra_roles = list(root_list), {}
        prune_flag = False

    scan_results = catalog_scan.scan_file_origins(
        "model_index",
        target_roots,
        allowed_extensions=EXTENSIONS,
        collect_stat=True,
        follow_symlinks=True,
        warn_unavailable=False,
        prune_others=prune_flag,
        entry_builder=_build_index_entry,
        task_key_extra="index",
    )

    busy_origins = []
    for res in scan_results:
        if res.status == "unavailable" and res.origin in extra_roles:
            raw_extra, role_name = extra_roles[res.origin]
            model_dirs._warn_once(
                model_dirs.PathStatus(raw_extra, res.origin, res.code, False, res.detail, role=role_name),
                context="model dir",
            )
            continue
        if res.status == "timeout" and res.code == "pool_busy":
            busy_origins.append(res.origin)
            continue
        if res.status not in ("ok", "partial_error"):
            continue
        for real, path, entry, is_fresh in res.items:
            if real in entries:
                continue
            if is_fresh:
                fresh = True
            entries[real] = dict(entry, path=real, file=path)

    if busy_origins:
        for real, cached in known.items():
            if real in entries:
                continue
            if model_dirs.matching_root(real, busy_origins) is not None and model_dirs.is_path_volume_available(real, fresh=False):
                entries[real] = dict(cached, path=real, file=cached.get('file', real))
    if fresh:
        raw_cache_str, cache_dir, cache_name = _cache_location(cache_file)
        if not cache_name:
            if raw_cache_str:
                model_dirs._warn_once(
                    model_dirs.probe_path(raw_cache_str, check_write=True, role="model_index cache"),
                    context="model_index cache",
                )
        else:
            write_st = model_dirs.probe_path(cache_dir, check_write=True, role="model_index cache")
            if write_st.ok:
                created = write_st.code == "ok_creatable"
                if not created or model_dirs.safe_makedirs_if_available(cache_dir, label="model_index cache"):
                    if created:
                        model_dirs.probe_path(cache_dir, check_write=False, role="model_index cache", force_refresh=True)
                    validated_write_path = os.path.join(write_st.normalized, cache_name)
                    tmp_file = None
                    try:
                        fd, tmp_file = tempfile.mkstemp(prefix=".model_index-", suffix=".tmp", dir=write_st.normalized)
                        with os.fdopen(fd, 'w', encoding='utf-8') as f:
                            json.dump({'stamp': stamp(), 'files': {**known, **entries}}, f)

                        def _commit_cache():
                            nonlocal tmp_file
                            os.replace(tmp_file, validated_write_path)
                            tmp_file = None

                        if build_scope is not None:
                            catalog_scan.publish_catalog_if_latest(build_scope, build_seq, _commit_cache)
                        else:
                            _commit_cache()
                    except OSError as exc:
                        logger.warning("[model_index] Could not write model index cache '%s': %s", validated_write_path, exc)
                    finally:
                        if tmp_file:
                            try:
                                if os.path.exists(tmp_file):
                                    os.remove(tmp_file)
                            except OSError:
                                pass
            else:
                model_dirs._warn_once(write_st, context="model_index cache")
    return entries


def family(entry):
    return families.describe(next(cls for cls in comfy.supported_models.models if cls.__name__ == entry['cls']))


def diffusion_models(entries=None):
    found = ((entry, family(entry)) for entry in (index() if entries is None else entries).values() if entry.get('cls'))
    return [entry for entry, described in found if described.sampling_mode == 'native' and not described.rejected]


def control_kind(sd):
    # the loader comfy.controlnet.load_controlnet_state_dict picks for a state dict, by the same keys
    if 'after_proj_list.18.bias' in sd:
        return 'hunyuandit'
    if 'lora_controlnet' in sd:
        return 'control_lora'
    if 'controlnet_cond_embedding.conv_in.weight' in sd:
        return 'cldm'
    if 'controlnet_blocks.0.weight' in sd:
        if 'double_blocks.0.img_attn.norm.key_norm.scale' in sd:
            return 'flux_xlabs'
        if 'pos_embed_input.proj.weight' in sd:
            return 'sd35' if 'transformer_blocks.0.adaLN_modulation.1.bias' in sd else 'mmdit'
        if 'transformer_blocks.0.img_mlp.net.0.proj.weight' in sd:
            return 'qwen_instantx'
        if 'controlnet_x_embedder.weight' in sd:
            return 'flux_instantx'
    elif all(key in sd for key in ('control_blocks.0.after_proj.weight', 'control_blocks.0.img_mod.1.weight', 'control_img_in.weight')):
        return 'qwen_fun'
    elif 'controlnet_blocks.0.linear.weight' in sd:
        return 'mistoline'
    if 'control_model.zero_convs.0.0.weight' in sd or 'zero_convs.0.0.weight' in sd:
        return 'cldm'
    if any(key in sd for key in ('adapter', 'adapter.body.0.resnets.0.block1.weight', 'body.0.in_conv.weight')) or 'conv_in.weight' in sd and 'body.0.block2.weight' in sd:
        return 't2i_adapter'
    if 'backbone.0.0.weight' in sd or 'backbone.10.blocks.0.weight' in sd:
        # the Stable Cascade ControlNets of load_t2i_adapter
        return 'cascade'
    return None


def control_family(sd, kind, values=None):
    # the model class the loader takes its config from, or the one the hints name for a loader that reads none
    import comfy.controlnet

    def detect(state_dict, prefix=''):
        with values or contextlib.nullcontext():
            return attempt(comfy.model_detection.model_config_from_unet, state_dict, prefix, True)
    config = None
    if kind in family_hints.CONTROLNET_CLASS:
        return family_hints.CONTROLNET_CLASS[kind]
    if kind in ('hunyuandit', 'flux_xlabs', 'qwen_instantx'):
        config = detect(sd)
    elif kind in ('mmdit', 'flux_instantx'):
        converted = attempt(comfy.model_detection.convert_diffusers_mmdit, dict(sd), '')
        config = detect(converted) if converted is not None else None
    elif kind == 'mistoline':
        config = detect(comfy.controlnet.convert_mistoline(dict(sd)))
    elif kind == 'cldm' and 'controlnet_cond_embedding.conv_in.weight' in sd:
        unet = attempt(comfy.model_detection.unet_config_from_diffusers_unet, dict(sd))
        config = attempt(comfy.model_detection.model_config_from_unet_config, unet) if unet is not None else None
    elif kind == 'cldm':
        config = detect(sd, 'control_model.' if 'control_model.zero_convs.0.0.weight' in sd else '')
    name = type(config).__name__ if config is not None else None
    return None if name in (None, 'BASE') else name


def control_patch(sd):
    # the model patch recipe whose keys the state dict has
    return next((name for name, entry in family_hints.RECIPES.items() if entry['applies_to'] == 'patch' and all(key in sd for key in entry['keys'])), None)


@functools.cache
def control_header(path, mtime):
    if not path.lower().endswith(HEADERS) or path.lower().endswith('.gguf'):
        return None
    with open(path, 'rb', buffering=0) as f:
        size = struct.unpack('<Q', read_exact(f, 8))[0]
        if size > comfy.utils._SAFETENSORS_MAX_HEADER_SIZE:
            raise ValueError('the safetensors header is too large')
        header = json.loads(read_exact(f, size))
    header.pop('__metadata__', None)
    sd = {k: torch.empty(v['shape'], dtype=comfy.utils._TYPES.get(v['dtype'], torch.uint8), device='meta') for k, v in header.items()}
    kind = control_kind(sd)
    if kind is not None:
        return {'control': kind, 'family': control_family(sd, kind, Values(path, 8 + size, header, sd))}
    patch = control_patch(sd)
    return {'patch': patch} if patch is not None else None


def control_file(path):
    from modules import model_dirs
    try:
        model_dirs.ensure_file_volume_available(path, label="model", fresh=True)
    except OSError:
        return None
    return attempt(lambda: control_header(path, os.stat(path).st_mtime_ns))


def same_model(name, loaded):
    # a ControlNet for a class fits the class, its subclasses and its bases with the same image model
    by_name = {cls.__name__: cls for cls in comfy.supported_models.models}
    a, b = by_name.get(name), by_name.get(loaded)
    return a is not None and b is not None and (a is b or (issubclass(a, b) or issubclass(b, a)) and a.unet_config.get('image_model') == b.unet_config.get('image_model'))
