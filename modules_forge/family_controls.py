import math
import os
import re
import types

import gradio as gr

from modules import shared
from modules_forge import media, recipe_ui, video_upscale

ROLES = {'audio_vae': 'sd_audio_vae', 'latent_upscaler': 'sd_latent_upscaler', 'clip_vision': 'sd_clip_vision', 'audio_encoder': 'sd_audio_encoder'}
INDEX_ROLES = {'audio_vae': 'vae', 'latent_upscaler': 'upscaler', 'clip_vision': 'clip_vision', 'audio_encoder': 'audio_encoder'}
CLIP_OPTIONS = ('CLIP_stop_at_last_layers', 'sdxl_clip_l_skip', 'emphasis', 'comma_padding_backtrack', 'pad_cond_uncond', 'pad_cond_uncond_v0')
SIZE_STEP = 8
RES_STEP_VALUES = (8, 16, 32, 64, 128, 256)


def resolution_step(family=None):
    """UI-only granularity, independent of the sizes accepted by API and recipes."""
    required = getattr(family, "size_multiple", None) or SIZE_STEP
    raw = getattr(shared.opts, "res_step", SIZE_STEP)
    try:
        step = int(raw)
    except (TypeError, ValueError):
        return required
    return math.lcm(required, step) if step in RES_STEP_VALUES else required


VIDEO_KINDS = ('video', 'av')
VIDEO_MODES = ('Text', 'Image', 'First & last frame', 'References', 'Control', 'Camera', 'Voice', 'Animate')
VIDEO_MODE_FIELDS = (
    'first_frame', 'last_frame',
    'reference_images', 'reference_videos', 'reference_video_audios', 'reference_audios',
    'control_video', 'camera_pose',
    'pose_video', 'face_video', 'background_video', 'character_mask',
)
SECTIONS = ('family', 'dual_connector', 'mosstard', 'references', 'enhancer', 'video', 'audio')
# the controls of the Video and Audio tabs, which take the kinds of family each makes
TAB_SECTIONS = {'video': ('family', 'video'), 'audio': ('family', 'audio', 'music', 'audio_recipes')}
TAB_KINDS = {'video': VIDEO_KINDS, 'audio': ('audio',)}
# the musical arguments of ACE-Step 1.5 that the Audio tab sets, the ones of the language model stay in the API
MUSIC_RECIPE = 'ace15_encode'
MUSIC_ARGS = ('bpm', 'timesignature', 'language', 'keyscale', 'generate_audio_codes')
AUDIO_RECIPES = ('sa_conditioning', 'ace_encode', 'ace_tonemap', 'ace_flash_encode', 'minimax_music_encode', 'yue2_encode')
# seconds of the default video length, rounded up to the frames rule
VIDEO_SECONDS = 5
MOSS_REFERENCE_METHODS = ("Disable", "ai-toolkit", "ai-toolkit (kv_cache off)", "Moss-Image-Edit")
FAMILY_ACCORDION_STATES = ('Open', 'Collapsed', 'Hidden')
tabs = {}
parts = {}
clip_options = {}
watched = []
memo = types.SimpleNamespace(state=None, accordion_mode=None)
_header_sampling_cache = {}
_variant_header_cache = {}
_class_sampling_cache = {}
_baseline_cache = {}
_STATE_MARKER = '__family_controls_state__'
_BASELINE_ATTRS = ('visible', 'label', 'value', 'choices', 'step', 'minimum', 'maximum', 'open', 'interactive')
_EDITABLE_INPUT_TYPES = (gr.Slider, gr.Number, gr.Checkbox, gr.Dropdown, gr.Radio, gr.Textbox)


def reset():
    tabs.clear()
    parts.clear()
    clip_options.clear()
    watched.clear()
    _header_sampling_cache.clear()
    _variant_header_cache.clear()
    _class_sampling_cache.clear()
    _baseline_cache.clear()
    memo.state = None
    memo.accordion_mode = None


def accordion_state():
    raw = getattr(shared.opts, 'family_accordion_state', 'Open')
    return raw if raw in FAMILY_ACCORDION_STATES else 'Open'


def loaded():
    from modules import sd_models
    model = sd_models.model_data.sd_model
    family = getattr(model, 'family', None)
    if family is None or family.sampling_mode != 'native':
        return model, None, None
    objects = getattr(model, 'forge_objects_original', None) or model.forge_objects
    return model, family, objects.unet.get_model_object('model_sampling')


def checkpoint_family(info):
    """The native family of a checkpoint, from its info or the model index, without loading it."""
    from modules_forge import model_index
    family = getattr(info, 'family', None)
    if family is None and getattr(info, 'filename', None):
        entry = model_index.index().get(os.path.realpath(info.filename)) or {}
        family = model_index.family(entry) if entry.get('cls') else None
    return family if family is not None and family.sampling_mode == 'native' else None


def effective(override_settings):
    """The checkpoint a generation runs with, as process_images loads it (its override, else the one of the settings), with its
    native family, and the loaded or inferred sampling for that checkpoint."""
    from modules import sd_models
    model, family, sampling = loaded()
    current = getattr(model, 'sd_checkpoint_info', None)
    info = sd_models.checkpoint_aliases.get((override_settings or {}).get('sd_model_checkpoint') or shared.opts.sd_model_checkpoint)
    if info is None:
        return current, family, sampling
    if current is not None and getattr(info, 'filename', None) == getattr(current, 'filename', None):
        return info, family, sampling
    # ScriptFamily.setup runs before the loader swaps a deferred checkpoint.
    # Resolve the same sampling capabilities used to display its controls.
    target = checkpoint_family(info)
    return info, target, _infer_native_class_sampling(getattr(target, 'cls', None))


def label(family):
    return family.label or family.name


def shift_label(sampling):
    import comfy.model_sampling
    if isinstance(sampling, comfy.model_sampling.ModelSamplingFlux):
        return 'Mu (flux)'
    # a sampling with its own sigma, like the PDD grid of a file, takes no shift
    if isinstance(sampling, comfy.model_sampling.ModelSamplingDiscreteFlow) and type(sampling).sigma is comfy.model_sampling.ModelSamplingDiscreteFlow.sigma:
        return 'Shift (flow)' if getattr(sampling, 'audio_shift', None) is None else 'Shift (video and audio)'
    return None


def _infer_native_class_sampling(cls_name):
    if not cls_name:
        return None
    if cls_name in _class_sampling_cache:
        return _class_sampling_cache[cls_name]
    import inspect
    import re
    import comfy.model_base
    import comfy.supported_models

    cls = next((c for c in comfy.supported_models.models if c.__name__ == cls_name), None)
    if cls is None:
        _class_sampling_cache[cls_name] = None
        return None
    ms = None
    try:
        ms = cls({'disable_unet_model_creation': True}).get_model({}).model_sampling
    except Exception:
        try:
            src = inspect.getsource(cls.get_model)
            if 'pdd_sigmas' not in src and 'ModelSamplingPDD' not in src:
                mt = None
                m_type = re.search(r'ModelType\.([A-Z0-9_]+)', src)
                if m_type:
                    mt = getattr(comfy.model_base.ModelType, m_type.group(1), None)
                if mt is None:
                    m_base = re.search(r'model_base\.([A-Za-z0-9_]+)\s*\(', src)
                    base_name = m_base.group(1) if m_base else cls_name
                    base_cls = getattr(comfy.model_base, base_name, None)
                    if base_cls is not None:
                        param = inspect.signature(base_cls.__init__).parameters.get('model_type')
                        if param is not None and isinstance(param.default, comfy.model_base.ModelType):
                            mt = param.default
                if mt is not None:
                    dummy_cfg = types.SimpleNamespace(sampling_settings=dict(getattr(cls, 'sampling_settings', {}) or {}))
                    ms = comfy.model_base.model_sampling(dummy_cfg, mt)
        except Exception:
            ms = None
    _class_sampling_cache[cls_name] = ms
    return ms


def shift_label_from_kind(shift_kind):
    if shift_kind == 'flux':
        return 'Mu (flux)'
    if shift_kind == 'flow':
        return 'Shift (flow)'
    if shift_kind == 'av':
        return 'Shift (video and audio)'
    return None


def sigmas_recipe_names(family=None):
    from modules_forge import family_hints
    names = tuple(
        name for name, spec in family_hints.RECIPES.items()
        if spec.get('applies_to') == 'sigmas' and recipe_ui.recipe_fields(name)
    )
    if family is None:
        return names
    fam_recipes = getattr(family, 'recipes', None) or ()
    return tuple(name for name in names if name in fam_recipes)


def family_supports_mu_by_resolution(family):
    if family is None:
        return False
    if (getattr(family, 'defaults', None) or {}).get('mu_by_resolution') is not None:
        return True
    return any((spec or {}).get('mu_by_resolution') is not None for spec in (getattr(family, 'variants', None) or {}).values())


def _read_yaml_parameterization(filename):
    base, _ = os.path.splitext(filename)
    yaml_path = base + '.yaml'
    if not os.path.isfile(yaml_path):
        return None
    try:
        import yaml
        with open(yaml_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f) or {}
        params = ((cfg.get('model') or {}).get('params') or {})
        if params.get('parameterization') in ('v', 'flow', 'eps'):
            return params['parameterization']
        denoiser_params = ((params.get('denoiser_config') or {}).get('params') or {})
        scaling_target = str((denoiser_params.get('scaling_config') or {}).get('target') or '')
        if scaling_target.endswith('.VScaling'):
            return 'v'
    except Exception:
        return None
    return None


def classic_header_sampling_info(filename):
    """Inspect a classic checkpoint's safetensors/YAML header without loading tensor weights."""
    from modules_forge import forge_loader
    if not filename or not os.path.isfile(filename):
        return {'prediction': 'eps', 'ztsnr': False, 'shift': None, 'source': 'default', 'advanced_needed': False}
    real = os.path.realpath(filename)
    try:
        st = os.stat(real)
        cache_key = (real, st.st_mtime_ns, st.st_size)
    except OSError:
        return {'prediction': 'eps', 'ztsnr': False, 'shift': None, 'source': 'default', 'advanced_needed': False}
    cached = _header_sampling_cache.get(cache_key)
    if cached is not None:
        return dict(cached)

    keys_map = {}
    metadata = {}
    low = real.lower()
    if low.endswith(('.safetensors', '.sft')):
        try:
            import json
            import struct
            with open(real, 'rb') as f:
                raw_len = f.read(8)
                if len(raw_len) == 8:
                    hdr_len = struct.unpack('<Q', raw_len)[0]
                    if 0 < hdr_len <= 100 * 1024 * 1024:
                        hdr = json.loads(f.read(hdr_len))
                        if isinstance(hdr, dict):
                            meta = hdr.get('__metadata__')
                            if isinstance(meta, dict):
                                metadata = meta
                            for sentinel in ('v_pred', 'ztsnr'):
                                if sentinel in hdr:
                                    keys_map[sentinel] = True
        except Exception:
            pass
    yaml_param = _read_yaml_parameterization(filename)
    info = forge_loader.detect_sampling_info(keys_map, metadata, yaml_parameterization=yaml_param)
    _header_sampling_cache[cache_key] = dict(info)
    return info


def classic_loaded_sampling(model):
    """Return classic ('flow' or 'v') UI sampling metadata when `model` is a loaded A1111-mode model."""
    if model is None:
        return None
    fam = getattr(model, 'family', None)
    if fam is not None and getattr(fam, 'sampling_mode', 'a1111') == 'native':
        return None
    info = getattr(model, 'sampling_info', None)
    if not isinstance(info, dict):
        return None
    pred = info.get('prediction')
    if pred == 'flow':
        objects = getattr(model, 'forge_objects_original', None) or getattr(model, 'forge_objects', None)
        unet = getattr(objects, 'unet', None)
        ms = unet.get_model_object('model_sampling') if unet is not None and hasattr(unet, 'get_model_object') else None
        s_label = (shift_label(ms) if ms is not None else None) or 'Shift (flow)'
        s_def = getattr(ms, 'shift', None)
        if s_def is None:
            s_def = info.get('shift')
        return {
            'kind': 'flow',
            'label': 'Model sampling (Flow)',
            'shift_label': s_label,
            'shift_default': float(1.0 if s_def is None else s_def),
        }
    if pred == 'v':
        return {
            'kind': 'v',
            'label': 'Model sampling (v-pred)',
            'ztsnr_default': bool(getattr(model, 'ztsnr', info.get('ztsnr', False))),
        }
    return None


def classic_info_sampling(model, info):
    """Resolve classic ('flow' or 'v') UI sampling metadata from a loaded model or checkpoint headers."""
    if model is not None:
        return classic_loaded_sampling(model)
    filename = getattr(info, 'filename', None)
    if not filename:
        return None
    header = classic_header_sampling_info(filename)
    pred = header.get('prediction')
    if pred == 'flow':
        s_def = header.get('shift')
        return {
            'kind': 'flow',
            'label': 'Model sampling (Flow)',
            'shift_label': 'Shift (flow)',
            'shift_default': float(1.0 if s_def is None else s_def),
        }
    if pred == 'v':
        return {
            'kind': 'v',
            'label': 'Model sampling (v-pred)',
            'ztsnr_default': bool(header.get('ztsnr', False)),
        }
    return None


def checkpoint_sampling_profile(checkpoint=None, *, family_hint=False):
    """Resolve schedule capabilities for a checkpoint name or CheckpointInfo without loading weights."""
    empty = {
        'known': False,
        'mode': None,
        'family': None,
        'variant': 'None',
        'prediction': None,
        'shift_label': None,
        'shift_default': None,
        'supports_shift': False,
        'supports_mu_by_resolution': False,
        'supports_ztsnr': False,
        'ztsnr_default': None,
        'sigmas_recipes': (),
    }
    if checkpoint is None:
        return empty
    from modules import sd_models

    info = None
    raw_name = ''
    if isinstance(checkpoint, str):
        raw_name = checkpoint.strip()
        if not raw_name or raw_name == 'None':
            return empty
        # An editor family hint must never fuzzy-match an unrelated local file.
        if not family_hint:
            info = sd_models.checkpoint_aliases.get(raw_name)
            if info is None and sd_models.checkpoints_list:
                info = sd_models.get_closet_checkpoint_match(raw_name)
    else:
        info = checkpoint
        raw_name = getattr(info, 'title', None) or getattr(info, 'name', None) or getattr(info, 'filename', None) or ''

    loaded_model = getattr(sd_models.model_data, 'sd_model', None)
    loaded_info = getattr(loaded_model, 'sd_checkpoint_info', None) if loaded_model is not None else None
    is_loaded = (
        info is not None
        and loaded_info is not None
        and (
            (getattr(info, 'filename', None) and getattr(info, 'filename', None) == getattr(loaded_info, 'filename', None))
            or (getattr(info, 'title', None) and getattr(info, 'title', None) == getattr(loaded_info, 'title', None))
        )
    )

    fam = None
    if info is not None:
        fam = checkpoint_family(info)
    if fam is None and raw_name:
        from modules_forge import families, family_hints
        import comfy.supported_models
        low = os.path.basename(raw_name).lower()
        stem = os.path.splitext(low)[0]
        raw_low = raw_name.lower()
        by_cls = {c.__name__: c for c in comfy.supported_models.models}
        for cls_name, spec in family_hints.HINTS.items():
            lbl = (spec.get('label') or '').lower()
            if cls_name.lower() in (raw_low, low, stem) or (lbl and lbl in (raw_low, low, stem)):
                fam = families.describe(by_cls[cls_name]) if cls_name in by_cls else types.SimpleNamespace(
                    name=cls_name, sampling_mode='native', shift_kind=None, shift_default=None,
                    variants=spec.get('variants'), defaults=spec.get('defaults'),
                    negative_cond=spec.get('negative_cond'), recipes=spec.get('recipes') or (),
                )
                break

    if fam is not None and getattr(fam, 'sampling_mode', 'native') == 'native':
        fname = getattr(info, 'filename', None) or raw_name
        variant = detect_variant(fam, fname)
        defaults = family_defaults(fam, variant)
        sig_recs = sigmas_recipe_names(fam)
        has_default_sigmas_recipe = any(recipe_ui.recipe_defaults(r, fam, variant)[0] for r in sig_recs)
        s_label = None
        s_def = defaults.get('shift', getattr(fam, 'shift_default', None))
        if isinstance(s_def, tuple):
            s_def = s_def[0]
        if not has_default_sigmas_recipe:
            if is_loaded:
                _, _, live_sampling = loaded()
                if live_sampling is not None:
                    s_label = shift_label(live_sampling)
                    if s_def is None and s_label is not None:
                        s_def = getattr(live_sampling, 'shift', None)
            if s_label is None:
                inferred_ms = _infer_native_class_sampling(getattr(fam, 'cls', None) or getattr(fam, 'name', None))
                if inferred_ms is not None:
                    s_label = shift_label(inferred_ms)
                    if s_def is None and s_label is not None:
                        s_def = getattr(inferred_ms, 'shift', None)
            if s_label is None:
                s_kind = getattr(fam, 'shift_kind', None)
                if s_kind is None and 'shift' in defaults:
                    s_kind = 'flow'
                s_label = shift_label_from_kind(s_kind)
        return {
            'known': True,
            'mode': 'native',
            'family': fam,
            'variant': variant,
            'prediction': None,
            'shift_label': s_label,
            'shift_default': float(s_def) if (s_label is not None and s_def is not None) else None,
            'supports_shift': s_label is not None,
            'supports_mu_by_resolution': family_supports_mu_by_resolution(fam),
            'supports_ztsnr': False,
            'ztsnr_default': None,
            'sigmas_recipes': sig_recs,
        }

    if is_loaded:
        classic = classic_loaded_sampling(loaded_model)
        if classic is not None and classic['kind'] == 'flow':
            return {
                'known': True,
                'mode': 'a1111',
                'family': None,
                'variant': 'None',
                'prediction': 'flow',
                'shift_label': classic['shift_label'],
                'shift_default': classic['shift_default'],
                'supports_shift': True,
                'supports_mu_by_resolution': False,
                'supports_ztsnr': False,
                'ztsnr_default': None,
                'sigmas_recipes': (),
            }
        if classic is not None and classic['kind'] == 'v':
            return {
                'known': True,
                'mode': 'a1111',
                'family': None,
                'variant': 'None',
                'prediction': 'v',
                'shift_label': None,
                'shift_default': None,
                'supports_shift': False,
                'supports_mu_by_resolution': False,
                'supports_ztsnr': True,
                'ztsnr_default': classic['ztsnr_default'],
                'sigmas_recipes': (),
            }
        return dict(empty, known=True, mode='a1111', prediction='eps')

    filename = getattr(info, 'filename', None) if info is not None else None
    if filename and os.path.isfile(filename):
        s_info = classic_header_sampling_info(filename)
        pred = s_info.get('prediction', 'eps')
        is_flow = pred == 'flow'
        is_v = pred == 'v'
        return {
            'known': True,
            'mode': 'a1111',
            'family': None,
            'variant': 'None',
            'prediction': pred,
            'shift_label': 'Shift (flow)' if is_flow else None,
            'shift_default': float(s_info.get('shift') or 1.0) if is_flow else None,
            'supports_shift': is_flow,
            'supports_mu_by_resolution': False,
            'supports_ztsnr': is_v,
            'ztsnr_default': bool(s_info.get('ztsnr', False)) if is_v else None,
            'sigmas_recipes': (),
        }

    if info is not None:
        return dict(empty, known=True, mode='a1111', prediction='eps')
    return empty


def _safetensors_header_keys(filename):
    if not filename or not isinstance(filename, str):
        return None
    if not filename.lower().endswith(('.safetensors', '.sft')):
        return None
    if not os.path.isfile(filename):
        return None
    real = os.path.realpath(filename)
    try:
        st = os.stat(real)
        cache_key = (real, st.st_mtime_ns, st.st_size)
    except OSError:
        return None
    cached = _variant_header_cache.get(cache_key)
    if cached is not None:
        return cached
    keys = frozenset()
    try:
        import json
        import struct
        with open(real, 'rb') as f:
            raw_len = f.read(8)
            if len(raw_len) == 8:
                hdr_len = struct.unpack('<Q', raw_len)[0]
                if 0 < hdr_len <= 100 * 1024 * 1024:
                    hdr = json.loads(f.read(hdr_len))
                    if isinstance(hdr, dict):
                        keys = frozenset(k for k in hdr.keys() if k != '__metadata__')
    except Exception:
        keys = frozenset()
    _variant_header_cache[cache_key] = keys
    return keys


def detect_variant(family, name):
    variants = (family.variants or {}) if family is not None else {}
    if not variants:
        return 'None'
    if any(spec.get('header_key') for spec in variants.values()):
        hdr_keys = _safetensors_header_keys(name)
        if hdr_keys:
            for key, spec in variants.items():
                hkey = spec.get('header_key')
                if not hkey:
                    continue
                suffix = '.' + hkey
                if hkey in hdr_keys or any(k.endswith(suffix) for k in hdr_keys):
                    return key
    base = os.path.basename(name or '').lower()
    for key, spec in variants.items():
        pattern = spec.get('match_regex')
        if pattern:
            if re.search(pattern, base):
                return key
        elif spec.get('match') and spec['match'] in base:
            return key
    return 'None'


def resolve_variant(family, variant):
    if family is None or not variant or variant == 'None':
        return None
    variants = family.variants or {}
    if variant in variants:
        return variant
    low = str(variant).strip().lower()
    for key, spec in variants.items():
        if low in tuple(str(a).lower() for a in (spec or {}).get('aliases') or ()):
            return key
    return None


def family_defaults(family, variant):
    values = dict(family.defaults or {})
    resolved = resolve_variant(family, variant)
    values.update(((family.variants or {}).get(resolved) or {}).get('defaults') or {})
    return values


def mu_default(family, variant):
    resolved = resolve_variant(family, variant)
    spec = (family.variants or {}).get(resolved) or {}
    return spec.get('mu_by_resolution', (family.defaults or {}).get('mu_by_resolution'))


def extra_roles(family):
    return [role for role in ROLES if role in ((family.roles or {}) if family is not None else {})]


def dual_expert_spec(family, variant=None):
    if family is None:
        return None
    spec = dict(getattr(family, 'dual_expert', None) or {})
    resolved = resolve_variant(family, variant)
    v_spec = ((family.variants or {}).get(resolved) or {}).get('dual_expert')
    if v_spec:
        spec.update(v_spec)
    return spec or None


def dual_expert_items(family=None, variant=None, current_filename=None):
    from modules_forge import family_ui, model_index
    family = family_ui.loaded_family() if family is None else family
    if dual_expert_spec(family, variant) is None:
        return ['None']
    current = os.path.realpath(current_filename) if current_filename else None
    names = {
        os.path.basename(entry['file'])
        for entry in model_index.index().values()
        if entry.get('role') == 'diffusion_model'
        and entry.get('cls') == family.cls
        and (current is None or os.path.realpath(entry['file']) != current)
    }
    return ['None'] + sorted(names, key=shared.natural_sort_key)


def role_entries(role):
    from modules_forge import family_ui, model_index, role_loader
    if INDEX_ROLES[role] == 'vae':
        return family_ui.entries('vae')
    roots = tuple(os.path.join(root, '') for root in role_loader.role_roots(INDEX_ROLES[role]))
    return [entry for entry in model_index.index().values() if os.path.join(os.path.realpath(os.path.dirname(entry['file'])), '').startswith(roots)]


def role_items(role):
    found = role_entries(role)
    return ['Automatic'] + sorted({os.path.basename(entry['file']) for entry in found}, key=shared.natural_sort_key)


def native_lists(family, native_only=False):
    if family is None and not native_only:
        return None, None
    from modules_forge import native_pipeline
    return native_pipeline.samplers(), native_pipeline.schedulers(family)


def sampler_choices(family, native_only=False):
    from modules import sd_samplers, sd_schedulers
    samplers, schedulers = native_lists(family, native_only=native_only)
    visible = [x.name for x in sd_samplers.visible_samplers()]
    labels = [x.label for x in sd_schedulers.schedulers]
    return [x for x in visible if samplers is None or x in samplers], [x for x in labels if schedulers is None or x in schedulers]


def scheduler_update(component, value):
    """Keep only the explicitly restored hidden value in the compatible UI choices."""
    from modules import sd_schedulers

    if not getattr(component, "hidden_schedulers", None) or not isinstance(value, str):
        return gr.update(value=value)
    entry = sd_schedulers.schedulers_map.get(value)
    if entry is not None:
        value = entry.label
    tab = next((t for t in tabs.values() if component in (t.scheduler, t.hr_scheduler)), None)
    labels = None
    if tab is not None:
        _, _, family, _ = _resolve_active_checkpoint()
        if tab.kinds is not None and (family is None or family.kind not in tab.kinds):
            family = None
        labels = sampler_choices(family, native_only=tab.kinds is not None)[1]
        if tab.kinds == TAB_KINDS['audio'] and family is None:
            labels = [name for name in labels if name != 'Flux2']
    choices = sd_schedulers.visible_scheduler_labels(labels, selected=value)
    if tab is None or component is tab.hr_scheduler:
        choices.insert(0, 'Use same scheduler')
    return gr.update(choices=choices, value=value) if value in choices else gr.skip()


def preferred_sampler(family, choices, native_only=False):
    from modules import sd_schedulers
    from modules_forge import native_pipeline
    defaults = (family.defaults or {}) if family is not None else {}
    if family is None and native_only:
        sampler = next((x for x in choices[0] if x == 'Euler'), choices[0][0] if choices[0] else None)
        scheduler = next((x for x in choices[1] if x == 'Simple'), choices[1][0] if choices[1] else None)
        return sampler, scheduler
    sampler = next((x for x in choices[0] if defaults.get('sampler') and native_pipeline.sampler_name(x) == defaults['sampler']), None)
    scheduler = next((x.label for x in sd_schedulers.schedulers if defaults.get('scheduler') and x.label in choices[1] and native_pipeline.scheduler_name(x.name) == defaults['scheduler']), None)
    return sampler, scheduler


def pick(value, choices, preferred, extra=(), keep=False):
    choices = [*extra, *choices]
    if not choices:
        return gr.update(choices=choices)
    if value in choices:
        return gr.update(choices=choices, value=value)
    if keep and value:
        return gr.update(choices=[*choices, value], value=value)
    return gr.update(choices=choices, value=preferred if preferred in choices else choices[0])


def music_defaults():
    import inspect
    from modules_forge import native_pipeline
    params = inspect.signature(native_pipeline.recipe(MUSIC_RECIPE)).parameters
    return {key: params[key].default for key in MUSIC_ARGS}


def pasted_music(key):
    def read(params):
        from modules_forge import native_pipeline
        found = native_pipeline.pasted_recipes(params)
        if MUSIC_RECIPE not in found:
            return None
        # an infotext of the recipe without the argument had its default
        return found[MUSIC_RECIPE][key] if key in found[MUSIC_RECIPE] else music_defaults()[key]
    return read


def _file_bytes(value):
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if isinstance(value, memoryview):
        return value.tobytes()
    return None


def _file_list(value):
    if not value:
        return None
    items = value if isinstance(value, (list, tuple)) else [value]
    out = [x for x in (_file_bytes(item) for item in items) if x is not None]
    return out or None


def _effective_variant(model, family, variant):
    if family is not None and variant in (family.variants or {}):
        return variant
    return detect_variant(family, getattr(getattr(model, 'sd_checkpoint_info', None), 'filename', None)) if family is not None else 'None'


def video_mode_specs(family, variant, mode=None):
    """Return `(caps, active_mode, active_fields, cond_active)` for Video tab mode visibility and setup."""
    from modules_forge import family_ui
    caps = family_ui.video_capabilities(family, variant)
    active = mode if mode in caps['modes'] else caps['default_mode']
    if family is None or family.kind not in VIDEO_KINDS:
        fields = set()
    elif active == 'Image':
        fields = {'first_frame'}
    elif active == 'First & last frame':
        fields = {'first_frame', 'last_frame'}
    elif active == 'References':
        fields = {'reference_images', 'reference_videos', 'reference_video_audios', 'reference_audios'}
    elif caps['cond_name'] is not None and active == family_ui.VIDEO_COND_MODES.get(caps['cond_name']):
        fields = set(caps['cond_inputs'])
    else:
        fields = set()
    cond_active = caps['cond_name'] if (caps['cond_name'] is not None and active == family_ui.VIDEO_COND_MODES.get(caps['cond_name'])) else None
    return caps, active, fields, cond_active


def _video_mode_updates(controls, family, variant, mode=None, fresh=True):
    """Return Gradio component updates for Video tab mode radio, file boxes, and video_cond recipe controls."""
    caps, active, active_fields, cond_active = video_mode_specs(family, variant, mode)
    out = {}
    if controls.video_mode is not None:
        out[controls.video_mode] = gr.update(choices=list(caps['modes']), value=active) if fresh else gr.update(choices=list(caps['modes']))
    for attr, box in controls.video_mode_boxes.items():
        out[box] = gr.update(visible=attr in active_fields)
    if controls.video_recipes is not None:
        visible_names = (cond_active,) if cond_active is not None else ()
        out.update(recipe_ui.refresh_updates(controls.video_recipes, family, variant, visible_names=visible_names, fresh=fresh))
    return out


def _video_outputs(controls, include_mode=True):
    comps = []
    if include_mode and controls.video_mode is not None:
        comps.append(controls.video_mode)
    comps.extend(controls.video_mode_boxes.values())
    comps.extend(recipe_ui.output_components(controls.video_recipes))
    return comps


def _merge_recipes(p, extracted):
    if not extracted:
        return
    merged = dict(p.recipes or {})
    for key, val in extracted.items():
        if isinstance(val, dict):
            existing = merged.get(key)
            merged[key] = dict(existing if isinstance(existing, dict) else {}, **val)
        else:
            merged[key] = val
    p.recipes = merged


def pasted_video_mode(params):
    from modules_forge import family_ui, native_pipeline
    found = native_pipeline.pasted_recipes(params)
    mode = next((family_ui.VIDEO_COND_MODES[name] for name in found if name in family_ui.VIDEO_COND_MODES), None)
    if mode is None:
        return None
    _, family, _ = loaded()
    if family is not None:
        variants = (None, *(family.variants or {}))
        if not any(mode in family_ui.video_capabilities(family, var)['modes'] for var in variants):
            return None
    return mode


def pasted_camera_pose(params):
    from modules_forge import family_hints, native_pipeline
    pose = params.get('Camera pose')
    if pose in family_hints.CAMERA_POSES:
        return pose
    if 'wan_camera' in native_pipeline.pasted_recipes(params):
        return 'Static'
    return None


def render_guidance(runner):
    # The Family script owns these inputs and their positions in the API.
    # Render them in the CFG row once both reorderable sections exist.
    controls = runner.script('Family').family
    for component in (controls.shift, controls.mu_by_resolution, controls.ztsnr):
        component.render()


def create(elem_id, sections=SECTIONS, media_tab=False, *, defer_guidance=False):
    """media_tab: the Video and Audio tabs, whose files keep their bytes (gr.File) as the API takes them, with the ranges of the API"""

    from modules.infotext_utils import PasteField
    from modules.ui_components import FormRow
    from modules_forge import family_hints, family_ui

    c = types.SimpleNamespace(accordion=None, optional_rows={}, variant=None, defaults=None, shift=None, mu_by_resolution=None, ztsnr=None, sigmas_recipes=None,
                              low_noise_expert=None, expert_split=None, expert_boundary=None, low_noise_cfg=None,
                              dual_connector=None, dual_connector_strength=None, dual_connector_negative=None, dual_connector_neg_strength=None,
                              mosstard_source=None, mosstard_mix=None, mosstard_strength=None, mosstard_length_comp=None, mosstard_extra=None, mosstard_search_box=None,
                              references=None, images=[], enhancer=None, enhance=None,
                              max_length=None, enhance_seed=None, video=None, frames=None, fps=None, duration=None, first_frame=None, last_frame=None, upscaler=None,
                              upscale_by=None, audio=None, audio_duration=None, lyrics=None, music=None, bpm=None, timesignature=None, language=None, keyscale=None,
                              generate_audio_codes=None, video_mode=None, video_mode_boxes={}, video_recipes=None, audio_recipes=None,
                              reference_images=None, reference_videos=None, reference_video_audios=None, reference_audios=None,
                              control_video=None, camera_pose=None, pose_video=None, face_video=None, background_video=None, character_mask=None)

    def optional_row(feature):
        # Hide the row itself too. An empty rendered Row still adds a flex gap.
        row = gr.Row(visible=False)
        c.optional_rows[row] = feature
        return row

    if 'family' in sections:
        c.shift = gr.Slider(label='Shift', minimum=0.0, maximum=100.0, step=0.01, value=0.0,
                            min_width=210, visible=False, render=not defer_guidance, elem_id=elem_id('family_shift'))
        c.mu_by_resolution = gr.Checkbox(label='Mu by resolution', value=False, min_width=144, scale=0,
                                         visible=False, render=not defer_guidance, elem_id=elem_id('family_mu_by_resolution'))
        c.ztsnr = gr.Checkbox(label='Zero Terminal SNR', value=False, min_width=162, scale=0,
                              visible=False, render=not defer_guidance, elem_id=elem_id('family_ztsnr'))
        acc_mode = accordion_state()
        memo.accordion_mode = acc_mode
        with gr.Accordion('Family', open=(acc_mode != 'Collapsed'), visible=False, elem_id=elem_id('family')) as c.accordion:
            with FormRow():
                c.variant = gr.Dropdown(label='Variant', choices=['None'], value='None', visible=False, allow_custom_value=True, elem_id=elem_id('family_variant'))
                c.defaults = gr.Button('Family defaults', visible=False, elem_id=elem_id('family_defaults'))
            c.sigmas_recipes = recipe_ui.build_panel(elem_id, sigmas_recipe_names(), toggle=True, accordion=False, visible=False)
            with optional_row('expert'):
                c.low_noise_expert = gr.Dropdown(label='Low-noise expert', choices=['None'], value='None', visible=False, allow_custom_value=True, elem_id=elem_id('family_low_noise_expert'))
                c.expert_split = gr.Dropdown(label='Expert split', choices=['sigma', 'step'], value='sigma', visible=False, elem_id=elem_id('family_expert_split'))
            with optional_row('expert'):
                c.expert_boundary = gr.Slider(label='Expert boundary', minimum=0.0, maximum=1.0, step=0.005, value=0.875, visible=False, elem_id=elem_id('family_expert_boundary'))
                c.low_noise_cfg = gr.Slider(label='Low-noise CFG (0 = same as CFG)', minimum=0.0, maximum=30.0, step=0.1, value=0.0, visible=False, elem_id=elem_id('family_low_noise_cfg'))
            if 'dual_connector' in sections:
                with optional_row('connector'):
                    c.dual_connector = gr.Dropdown(label='Semantic connector', choices=['Off'], value='Off', visible=False, allow_custom_value=True, elem_id=elem_id('family_dual_connector'))
                    c.dual_connector_strength = gr.Slider(label='Connector strength', minimum=0.0, maximum=2.0, step=0.05, value=1.0, visible=False, elem_id=elem_id('family_dual_connector_strength'))
                with optional_row('connector'):
                    c.dual_connector_negative = gr.Checkbox(label='Connector on negative', value=False, visible=False, elem_id=elem_id('family_dual_connector_negative'))
                    c.dual_connector_neg_strength = gr.Slider(label='Negative connector strength', minimum=0.0, maximum=2.0, step=0.05, value=1.0, visible=False, elem_id=elem_id('family_dual_connector_neg_strength'))
            if 'mosstard' in sections:
                from modules_forge import mosstard
                with optional_row('artist'):
                    c.mosstard_source = gr.Dropdown(label='Artist embeddings', choices=['Off'], value='Off', visible=False, allow_custom_value=True, elem_id=elem_id('family_mosstard_source'))
                    c.mosstard_mix = gr.Dropdown(label='Artist mix mode', choices=['concat', 'blend', 'auto'], value='concat', visible=False, elem_id=elem_id('family_mosstard_mix'))
                with optional_row('artist'):
                    c.mosstard_strength = gr.Slider(label='Artist strength', minimum=0.0, maximum=2.5, step=0.05, value=1.0, visible=False, elem_id=elem_id('family_mosstard_strength'))
                    c.mosstard_length_comp = gr.Slider(label='Length compensation', minimum=0.0, maximum=2.0, step=0.05, value=mosstard.DEFAULT_MOSSTARD_LENGTH_COMP, visible=False, elem_id=elem_id('family_mosstard_length_comp'))
                with optional_row('artist'):
                    c.mosstard_extra = gr.Textbox(label='Extra artists (optional)', placeholder='by chen bin, (@mika pikazo:0.7), diives', lines=1, visible=False, elem_id=elem_id('family_mosstard_extra'))
                with gr.Accordion('Artist search', open=False, visible=False, elem_id=elem_id('family_mosstard_search')) as c.mosstard_search_box:
                    with FormRow():
                        mt_q = gr.Textbox(label='Artist query', placeholder='fangdoye, pikazo, wlop...', lines=1, elem_id=elem_id('family_mosstard_search_q'))
                        mt_btn = gr.Button('Search', scale=0, elem_id=elem_id('family_mosstard_search_btn'))
                    mt_out = gr.Textbox(label='Matches', lines=4, interactive=False, elem_id=elem_id('family_mosstard_search_out'))
                    mt_btn.click(fn=mosstard.search_artists_ui, inputs=[mt_q, c.mosstard_source], outputs=[mt_out], show_progress='hidden', queue=False)
                    mt_q.submit(fn=mosstard.search_artists_ui, inputs=[mt_q, c.mosstard_source], outputs=[mt_out], show_progress='hidden', queue=False)
                c.mosstard_source.input(fn=mosstard.length_comp_for_source_ui, inputs=[c.mosstard_source], outputs=[c.mosstard_length_comp], show_progress='hidden', queue=False)
    if 'references' in sections:
        with gr.Accordion('Reference images', open=False, visible=False, elem_id=elem_id('family_references')) as c.references:
            with FormRow():
                c.images = [gr.Image(label=f'Reference {i + 1}', type='pil', height=200, elem_id=elem_id(f'family_reference_{i + 1}')) for i in range(family_ui.REFERENCE_SLOTS)]
    if 'enhancer' in sections:
        with gr.Accordion('Prompt enhancer', open=False, visible=False, elem_id=elem_id('family_enhancer')) as c.enhancer:
            with FormRow():
                c.enhance = gr.Button('Enhance prompt', elem_id=elem_id('family_enhance'))
                c.max_length = gr.Slider(label='Max tokens', minimum=16, maximum=4096, step=16, value=512, elem_id=elem_id('family_enhance_max_length'))
                c.enhance_seed = gr.Number(label='Seed', value=0, precision=0, elem_id=elem_id('family_enhance_seed'))
    if 'video' in sections:
        with gr.Accordion('Video', open=True, visible=False, elem_id=elem_id('family_video')) as c.video:
            with FormRow():
                c.frames = gr.Number(label='Frames', value=1, precision=0, minimum=1, elem_id=elem_id('family_frames'))
                c.fps = gr.Number(label='FPS', value=media.FPS, minimum=0.01, elem_id=elem_id('family_fps'))
                c.duration = gr.HTML(value='', elem_id=elem_id('family_duration'))
            if media_tab:
                def file_with_preview(attr, label_text, id_suffix, preview_kind, **file_kwargs):
                    with gr.Column(visible=False, min_width=180) as box:
                        comp = gr.File(label=label_text, type='binary', elem_id=elem_id(id_suffix), **file_kwargs)
                        preview = gr.HTML(value='', elem_id=elem_id(f'{id_suffix}_preview'))
                    comp.change(fn=None, _js=f"(x) => mediaFilePreview(x, '{preview_kind}')", inputs=[comp], outputs=[preview], show_progress=False)
                    setattr(c, attr, comp)
                    c.video_mode_boxes[attr] = box

                c.video_mode = gr.Radio(label='Mode', choices=list(VIDEO_MODES), value='Text', elem_id=elem_id('family_video_mode'))
                with FormRow():
                    file_with_preview('first_frame', 'First frame', 'family_first_frame', 'image', file_types=['image'])
                    file_with_preview('last_frame', 'Last frame', 'family_last_frame', 'image', file_types=['image'])
                with FormRow():
                    file_with_preview('reference_images', 'Reference images', 'family_reference_images', 'image', file_count='multiple', file_types=['image'])
                    file_with_preview('reference_videos', 'Reference videos', 'family_reference_videos', 'video', file_count='multiple', file_types=['video', 'image'])
                    file_with_preview('reference_video_audios', 'Reference video soundtracks', 'family_reference_video_audios', 'audio', file_count='multiple', file_types=['audio', 'video'])
                    file_with_preview('reference_audios', 'Reference audios', 'family_reference_audios', 'audio', file_count='multiple', file_types=['audio', 'video'])
                with FormRow():
                    file_with_preview('control_video', 'Control video', 'family_control_video', 'auto', file_types=['video', 'image'])
                    with gr.Column(visible=False, min_width=180) as camera_box:
                        c.camera_pose = gr.Dropdown(label='Camera pose', choices=list(family_hints.CAMERA_POSES), value='Static', elem_id=elem_id('family_camera_pose'))
                    c.video_mode_boxes['camera_pose'] = camera_box
                with FormRow():
                    file_with_preview('pose_video', 'Pose video', 'family_pose_video', 'auto', file_types=['video', 'image'])
                    file_with_preview('face_video', 'Face video', 'family_face_video', 'auto', file_types=['video', 'image'])
                    file_with_preview('background_video', 'Background video', 'family_background_video', 'auto', file_types=['video', 'image'])
                    file_with_preview('character_mask', 'Character mask', 'family_character_mask', 'auto', file_types=['image', 'video'])
                cond_names = [
                    name for name, spec in family_hints.RECIPES.items()
                    if spec.get('applies_to') == 'video_cond' and name not in family_ui.EXCLUDED_VIDEO_COND
                ]
                c.video_recipes = recipe_ui.build_panel(elem_id, cond_names, toggle=False, accordion=False, visible=False)
            else:
                with FormRow():
                    c.first_frame = gr.Image(label='First frame', type='pil', height=200, elem_id=elem_id('family_first_frame'))
                    c.last_frame = gr.Image(label='Last frame', type='pil', height=200, elem_id=elem_id('family_last_frame'))
            with FormRow():
                upscaler_choices = ['None', *[x.name for x in shared.sd_upscalers if x.name != 'None']]
                c.upscaler = gr.Dropdown(label='Upscaler', choices=upscaler_choices, value=video_upscale.default_name(upscaler_choices), elem_id=elem_id('family_video_upscaler'))
                c.upscale_by = gr.Slider(label='Upscale by', minimum=1.0, maximum=8.0 if media_tab else 4.0, step=0.05, value=2.0, elem_id=elem_id('family_video_upscale_by'))
    # audio_duration, since duration is the length text of the Video accordion
    if 'audio' in sections:
        with gr.Accordion('Audio', open=True, visible=False, elem_id=elem_id('family_audio')) as c.audio:
            c.audio_duration = gr.Number(label='Duration (seconds, 0 = family default)', value=0, minimum=0, elem_id=elem_id('family_audio_duration'))
            c.lyrics = gr.Textbox(label='Lyrics', lines=4, elem_id=elem_id('family_lyrics'))
            if 'music' in sections:
                defaults, choices = music_defaults(), family_hints.RECIPES[MUSIC_RECIPE]['choices']
                with FormRow(visible=False, elem_id=elem_id('family_music')) as c.music:
                    c.bpm = gr.Number(label='BPM', value=defaults['bpm'], precision=0, minimum=1, elem_id=elem_id('family_bpm'))
                    c.timesignature = gr.Dropdown(label='Time signature', choices=list(choices['timesignature']), value=defaults['timesignature'], elem_id=elem_id('family_timesignature'))
                    c.keyscale = gr.Dropdown(label='Key and scale', choices=list(choices['keyscale']), value=defaults['keyscale'], elem_id=elem_id('family_keyscale'))
                    c.language = gr.Dropdown(label='Language', choices=list(choices['language']), value=defaults['language'], elem_id=elem_id('family_language'))
                    c.generate_audio_codes = gr.Checkbox(label='Audio codes', value=defaults['generate_audio_codes'], elem_id=elem_id('family_generate_audio_codes'))
            if 'audio_recipes' in sections:
                c.audio_recipes = recipe_ui.build_panel(elem_id, AUDIO_RECIPES, toggle=True, accordion=True, visible=False)

    # Defaults tracks input values, not layout blocks. Keep these mirrors outside
    # the lazy panels and out of the script's generation inputs.
    panels = [c.accordion, c.references, c.enhancer, c.video, c.audio, c.mosstard_search_box]
    if c.audio_recipes is not None:
        panels.extend(panel.container for panel in c.audio_recipes.panels.values())
    with gr.Row(elem_classes='hidden'):
        for panel in panels:
            if panel is None:
                continue
            panel.elem_classes.append('family-accordion')
            initial = 'Default' if panel is c.accordion else ('Open' if panel.open else 'Collapsed')
            gr.Textbox(label=f'{panel.label} accordion', value=initial, visible='hidden', interactive=True,
                       elem_id=f'{panel.elem_id}_state', elem_classes='family-accordion-state')

    def _pasted_ztsnr(d):
        raw = d.get('Zero Terminal SNR')
        if raw is None:
            return None
        return str(raw).strip().lower() in ('true', '1', 'yes', 'on')

    def _pasted_variant(d):
        raw = d.get('Variant')
        if not raw:
            return None
        return resolve_variant(loaded()[1], raw) or raw

    def _pasted_mosstard_length_comp(d):
        if 'MOSS-TARD length comp' in d:
            return float(d['MOSS-TARD length comp'])
        if 'MOSS-TARD' not in d:
            return None
        from modules_forge import mosstard
        return mosstard.default_length_comp_for_source(None, d.get('MOSS-TARD source') or 'Automatic')

    fields = [
        (c.variant, _pasted_variant, 'variant'),
        (c.shift, lambda d: d.get('Shift', d.get('Mu')), 'shift'),
        (c.ztsnr, _pasted_ztsnr, None),
        (c.low_noise_expert, lambda d: d.get('Low-noise expert', 'None'), 'low_noise_expert'),
        (c.expert_split, lambda d: d.get('Expert split', 'sigma'), 'expert_split'),
        (c.expert_boundary, 'Expert boundary', 'expert_boundary'),
        (c.low_noise_cfg, lambda d: d.get('Low-noise CFG', 0.0), 'low_noise_cfg'),
        (c.dual_connector, lambda d: ('Automatic' if d['Anima connector'] == 'Semantic Connector v2' else d['Anima connector']) if 'Anima connector' in d else None, None),
        (c.dual_connector_strength, lambda d: float(d['Anima connector strength']) if 'Anima connector strength' in d else (1.0 if 'Anima connector' in d else None), None),
        (c.dual_connector_negative, lambda d: True if 'Anima negative connector' in d else (False if 'Anima connector' in d else None), None),
        (c.dual_connector_neg_strength, lambda d: float(d['Anima negative connector']) if 'Anima negative connector' in d else (1.0 if 'Anima connector' in d else None), None),
        (c.mosstard_source, lambda d: d.get('MOSS-TARD source', 'Automatic' if 'MOSS-TARD' in d else None), None),
        (c.mosstard_mix, lambda d: d.get('MOSS-TARD mix', 'concat' if 'MOSS-TARD' in d else None), None),
        (c.mosstard_strength, lambda d: float(d['MOSS-TARD strength']) if 'MOSS-TARD strength' in d else (1.0 if 'MOSS-TARD' in d else None), None),
        (c.mosstard_length_comp, _pasted_mosstard_length_comp, None),
        (c.mosstard_extra, lambda d: d.get('MOSS-TARD extra', '' if 'MOSS-TARD' in d else None), None),
        (c.frames, 'Frames', 'frames'),
        (c.fps, 'FPS', 'fps'),
        (c.upscaler, lambda d: d.get('Video upscaler', 'None'), 'video_upscaler'),
        (c.upscale_by, lambda d: d.get('Video upscale by', 2.0), 'video_upscale_by'),
        (c.audio_duration, 'Duration', 'duration'),
        (c.lyrics, 'Lyrics', 'lyrics'),
    ]
    if c.video_mode is not None:
        fields.append((c.video_mode, pasted_video_mode, None))
    if c.camera_pose is not None:
        fields.append((c.camera_pose, pasted_camera_pose, 'camera_pose'))
    fields += [(getattr(c, key), pasted_music(key), None) for key in MUSIC_ARGS]
    c.paste_fields = [PasteField(component, target, api=api) for component, target, api in fields if component is not None]
    if c.sigmas_recipes is not None:
        c.paste_fields += c.sigmas_recipes.paste_fields
    if c.video_recipes is not None:
        c.paste_fields += c.video_recipes.paste_fields
    if c.audio_recipes is not None:
        c.paste_fields += c.audio_recipes.paste_fields
    named = [(name, getattr(c, name)) for name in (
        'variant', 'shift', 'mu_by_resolution', 'ztsnr', 'low_noise_expert', 'expert_split', 'expert_boundary', 'low_noise_cfg',
        'dual_connector', 'dual_connector_strength', 'dual_connector_negative', 'dual_connector_neg_strength',
        'mosstard_source', 'mosstard_mix', 'mosstard_strength', 'mosstard_length_comp', 'mosstard_extra',
        'frames', 'fps', 'video_mode',
        *VIDEO_MODE_FIELDS, 'upscaler', 'upscale_by', 'audio_duration', 'lyrics', *MUSIC_ARGS,
    )]
    if c.sigmas_recipes is not None:
        named += list(zip(c.sigmas_recipes.names, c.sigmas_recipes.inputs))
    if c.video_recipes is not None:
        named += list(zip(c.video_recipes.names, c.video_recipes.inputs))
    if c.audio_recipes is not None:
        named += list(zip(c.audio_recipes.names, c.audio_recipes.inputs))
    named += [('images', x) for x in c.images]
    # inputs of the Family script, by the names setup_values takes
    c.names = [name for name, x in named if x is not None]
    c.inputs = [x for name, x in named if x is not None]
    return c


def values(controls, args):
    found = {name: x for name, x in zip(controls.names, args) if name != 'images'}
    if 'images' in controls.names:
        found['images'] = tuple(x for name, x in zip(controls.names, args) if name == 'images')
    return found


def frames_run(rule, frames):
    # one frame is a still image, as in native_pipeline.fit
    if int(frames) == 1:
        return None
    aligned = max(int(frames), rule['offset'])
    return aligned + -(aligned - rule['offset']) % rule['step']


def video_defaults(family):
    rule = family.frames_rule or {'step': 1, 'offset': 1}
    rate = rule.get('fps') or media.FPS
    return rule, frames_run(rule, round(VIDEO_SECONDS * rate)), rate


def duration_text(frames, fps):
    family = loaded()[1]
    if family is None or family.kind not in VIDEO_KINDS or not frames or not fps:
        return ''
    rule = video_defaults(family)[0]
    aligned = frames_run(rule, frames)
    if aligned is None:
        return '<p>1 frame makes a still image</p>'
    note = '' if aligned == int(frames) else f"{int(frames)} frames run as {aligned} ({rule['step']}k+{rule['offset']}), "
    return f'<p>{note}{aligned / fps:.2f} s</p>'


def setup(p, variant, shift, mu_by_resolution, frames, fps, first_frame, last_frame, upscaler, upscale_by, audio_duration, lyrics, *images):
    setup_values(p, dict(variant=variant, shift=shift, mu_by_resolution=mu_by_resolution, frames=frames, fps=fps, first_frame=first_frame, last_frame=last_frame, upscaler=upscaler,
                         upscale_by=upscale_by, audio_duration=audio_duration, lyrics=lyrics, images=images))


def _apply_dual_connector(p, values, model=None):
    from modules_forge import anima38b

    adapter = values.get('dual_connector') or 'Off'
    strength = 1.0 if values.get('dual_connector_strength') is None else float(values['dual_connector_strength'])
    neg = bool(values.get('dual_connector_negative'))
    neg_strength = 1.0 if values.get('dual_connector_neg_strength') is None else float(values['dual_connector_neg_strength'])
    unet = getattr(getattr(model, 'forge_objects', None), 'unet', None)
    bundled = anima38b.has_bundled_v2(unet)
    existing = dict(getattr(p, 'recipes', None) or {})
    if 'anima_qwen35' in existing:
        return
    if adapter == 'Off':
        if bundled:
            p.recipes = dict(existing, anima_qwen35=False)
        return
    if adapter == 'Automatic':
        if strength == 1.0 and not neg and neg_strength == 1.0:
            return
        cfg = {'strength': strength}
    else:
        cfg = {'adapter': adapter, 'strength': strength}
    if neg:
        cfg['negative'] = True
        if neg_strength != 1.0:
            cfg['negative_strength'] = neg_strength
    p.recipes = dict(existing, anima_qwen35=cfg)


def _apply_mosstard(p, values, model=None, info=None):
    from modules_forge import mosstard

    source = values.get('mosstard_source') or 'Off'
    mix_mode = values.get('mosstard_mix') or 'concat'
    strength = 1.0 if values.get('mosstard_strength') is None else float(values['mosstard_strength'])
    raw_lc = values.get('mosstard_length_comp')
    extra = (values.get('mosstard_extra') or '').strip()
    unet = getattr(getattr(model, 'forge_objects', None), 'unet', None)
    bundled = mosstard.has_bundled_mosstard(unet) or mosstard.has_header_mosstard(getattr(info, 'filename', None))
    existing = dict(getattr(p, 'recipes', None) or {})
    if 'mosstard' in existing:
        return
    if source == 'Off':
        if bundled:
            p.recipes = dict(existing, mosstard=False)
        return
    if source == 'Automatic':
        default_lc = mosstard.default_length_comp_for_source(unet, source, info=info)
        lc_changed = raw_lc is not None and abs(float(raw_lc) - default_lc) > 1e-4
        if strength == 1.0 and mix_mode == 'concat' and not extra and not lc_changed:
            return
        cfg = {'strength': strength}
        if lc_changed:
            cfg['length_comp'] = float(raw_lc)
    else:
        cfg = {'source': source, 'strength': strength}
        if raw_lc is not None:
            cfg['length_comp'] = float(raw_lc)
    if mix_mode != 'concat':
        cfg['mix_mode'] = mix_mode
    if extra:
        cfg['extra_artists'] = extra
    p.recipes = dict(existing, mosstard=cfg)


def setup_values(p, values, checkpoint=None, controls=None):
    """The values the Family script has, by name: a tab without some of the controls leaves those fields of p as they are.
    checkpoint: what effective gives for p, the loaded model when None."""

    from modules_forge import family_ui
    model = None
    if checkpoint is None:
        model, family, sampling = loaded()
        checkpoint = getattr(model, 'sd_checkpoint_info', None), family, sampling
    info, family, sampling = checkpoint
    xyz_overrides = getattr(p, '_xyz_family_overrides', ())
    if family is None:
        sd_model = getattr(p, 'sd_model', None) or model
        current = getattr(sd_model, 'sd_checkpoint_info', None)
        if info is not None and getattr(current, 'filename', None) != getattr(info, 'filename', None):
            sd_model = None
        classic = classic_info_sampling(sd_model, info)
        if classic is not None:
            if classic['kind'] == 'flow' and 'shift' not in xyz_overrides and values.get('shift') and getattr(p, 'shift', None) is None:
                p.shift = float(values['shift'])
            elif classic['kind'] == 'v' and 'ztsnr' not in xyz_overrides and 'ztsnr' in values and getattr(p, 'ztsnr', None) is None:
                p.ztsnr = bool(values['ztsnr'])
        return
    variant = resolve_variant(family, values.get('variant'))
    chosen = variant if variant is not None else detect_variant(family, getattr(info, 'filename', None))
    if family.kind in VIDEO_KINDS and 'frames' in values:
        frames, fps, upscaler = values['frames'], values['fps'], values['upscaler']
        p.frames, p.fps = int(frames) if frames else None, float(fps) if fps else None
        if 'video_mode' in values:
            _caps, _active_mode, active_fields, cond_active = video_mode_specs(family, chosen, values.get('video_mode'))
            for attr in ('first_frame', 'last_frame', 'control_video', 'pose_video', 'face_video', 'background_video', 'character_mask'):
                setattr(p, attr, _file_bytes(values.get(attr)) if attr in active_fields else None)
            for attr in ('reference_images', 'reference_videos', 'reference_video_audios', 'reference_audios'):
                setattr(p, attr, _file_list(values.get(attr)) if attr in active_fields else None)
            if 'camera_pose' in active_fields:
                pose = values.get('camera_pose')
                p.camera_pose = None if pose in (None, '', 'Static') else pose
            else:
                p.camera_pose = None
            if cond_active is not None:
                _merge_recipes(p, recipe_ui.extract(getattr(controls, 'video_recipes', None), values, family, chosen, only=(cond_active,)))
        else:
            p.first_frame, p.last_frame = values['first_frame'], values['last_frame']
        if upscaler and upscaler != 'None':
            p.video_upscaler, p.video_upscale_by = upscaler, float(values['upscale_by'])
    if family.kind == 'audio' and 'audio_duration' in values:
        p.duration, p.lyrics = float(values['audio_duration']) if values['audio_duration'] else None, values['lyrics'] or ''
    if MUSIC_RECIPE in family.recipes and 'bpm' in values:
        given = dict({key: values[key] for key in MUSIC_ARGS}, bpm=int(values['bpm']) if values['bpm'] is not None else None)
        defaults = music_defaults()
        changed = {key: value for key, value in given.items() if value is not None and value != defaults[key]}
        if changed:
            p.recipes = dict(p.recipes or {}, **{MUSIC_RECIPE: dict((p.recipes or {}).get(MUSIC_RECIPE) or {}, **changed)})
    if family.kind == 'audio' and getattr(controls, 'audio_recipes', None) is not None:
        _merge_recipes(p, recipe_ui.extract(controls.audio_recipes, values, family, chosen))
    if getattr(controls, 'sigmas_recipes', None) is not None:
        _merge_recipes(p, recipe_ui.extract(controls.sigmas_recipes, values, family, chosen))
    if 'images' in values and family_ui.takes_references(family, chosen):
        family_ui.set_reference_images(p, *values['images'])
    if 'variant' not in xyz_overrides and variant is not None:
        p.variant = variant
    if 'shift' not in xyz_overrides and shift_label(sampling) is not None and values.get('shift'):
        p.shift = values['shift']
    if 'mu_by_resolution' not in xyz_overrides and 'mu_by_resolution' in values and mu_default(family, variant) is not None:
        p.mu_by_resolution = bool(values['mu_by_resolution'])
    if dual_expert_spec(family, chosen) is not None and values.get('low_noise_expert') not in (None, '', 'None'):
        p.low_noise_expert = values['low_noise_expert']
        split = values.get('expert_split')
        if split in ('sigma', 'step'):
            p.expert_split = split
        if values.get('expert_boundary') is not None:
            p.expert_boundary = float(values['expert_boundary'])
        low_cfg = values.get('low_noise_cfg')
        if low_cfg is not None and float(low_cfg) > 0:
            p.low_noise_cfg = float(low_cfg)
    if 'anima_qwen35' in (family.recipes or ()) and 'dual_connector' in values:
        _apply_dual_connector(p, values, model)
    if 'mosstard' in (family.recipes or ()) and 'mosstard_source' in values:
        _apply_mosstard(p, values, model, info=info)


def apply_defaults(variant, negative, controls=None):
    from modules import sd_models
    model, family, sampling = loaded()
    extra_comps = []
    if controls is not None:
        if controls.ztsnr is not None:
            extra_comps.append(controls.ztsnr)
        extra_comps.extend(recipe_ui.output_components(controls.sigmas_recipes))
    if family is None:
        raw_model = model if model is not None else getattr(sd_models.model_data, 'sd_model', None)
        classic = classic_loaded_sampling(raw_model)
        base_out = [gr.update(), gr.update(), gr.update(), gr.update()]
        if classic is not None and classic['kind'] == 'flow':
            base_out[3] = gr.update(value=classic['shift_default'])
        extra_map = {}
        if controls is not None and controls.ztsnr is not None and classic is not None and classic['kind'] == 'v':
            extra_map[controls.ztsnr] = gr.update(value=classic['ztsnr_default'])
        return [*base_out, *[extra_map.get(comp, gr.update()) for comp in extra_comps]]
    values = family_defaults(family, variant)
    shift = values.get('shift', getattr(sampling, 'shift', None)) if shift_label(sampling) is not None else None
    base_out = [
        gr.update(value=values['steps']) if 'steps' in values else gr.update(),
        gr.update(value=values['cfg']) if 'cfg' in values else gr.update(),
        gr.update(value=values['negative']) if values.get('negative') and not (negative or '').strip() else gr.update(),
        gr.update(value=shift) if shift is not None else gr.update(),
    ]
    if not extra_comps:
        return base_out
    sig_updates = recipe_ui.refresh_updates(controls.sigmas_recipes, family, variant, fresh=True)
    return [*base_out, *[sig_updates.get(comp, gr.update()) for comp in extra_comps]]


def clip_option(key, family):
    info = shared.opts.data_labels[key]
    if family is None:
        return gr.update(label=info.label, interactive=True)
    return gr.update(label=f'{info.label} (does not apply to {label(family)})', interactive=False)


def enhance(prompt, max_length, seed, width=None, height=None, *images):
    import inspect
    from modules_forge import family_ui, native_pipeline
    family = loaded()[1]
    name = family_ui.prompt_recipe_name(family)
    fn = native_pipeline.recipe(name) if name is not None else None
    params = inspect.signature(fn).parameters if fn is not None else {}
    extra = {}
    if 'width' in params and width is not None:
        extra['width'] = int(width)
    if 'height' in params and height is not None:
        extra['height'] = int(height)
    refs = [img for img in images if img is not None]
    if 'images' in params and refs:
        extra['reference_images'] = refs
    text = native_pipeline.untag(prompt)
    return native_pipeline.rewrite(prompt, {text: family_ui.enhance_prompt(text, max_length=int(max_length), seed=int(seed), **extra)})


def bind(tabname, runner, width, height, cfg, negative, hr_sampler=None, hr_scheduler=None, prompt=None, kinds=None,
         hr_family_row=None, hr_shift=None, hr_mu_by_resolution=None, hr_ztsnr=None):
    sampler, seed = runner.script('Sampler'), runner.script('Seed')
    seed_extra = next(x for x in runner.inputs[seed.args_from:seed.args_to] if (x.elem_id or '').endswith('subseed_show'))
    bind_controls(tabname, runner.script('Family').family, width, height, sampler.sampler_name, sampler.scheduler, sampler.steps, cfg, negative,
                  seed_extra=seed_extra, hr_sampler=hr_sampler, hr_scheduler=hr_scheduler, prompt=prompt, kinds=kinds,
                  hr_family_row=hr_family_row, hr_shift=hr_shift, hr_mu_by_resolution=hr_mu_by_resolution, hr_ztsnr=hr_ztsnr)


def bind_controls(tabname, controls, width, height, sampler, scheduler, steps, cfg, negative, seed_extra=None, hr_sampler=None, hr_scheduler=None, prompt=None, kinds=None,
                  hr_family_row=None, hr_shift=None, hr_mu_by_resolution=None, hr_ztsnr=None):
    # kinds: the family kinds the tab is for, None for all of them
    from modules.call_queue import wrap_queued_call
    tab = types.SimpleNamespace(controls=controls, width=width, height=height, sampler=sampler, scheduler=scheduler, steps=steps, cfg=cfg, negative=negative,
                                hr_sampler=hr_sampler, hr_scheduler=hr_scheduler,
                                hr_family_row=hr_family_row, hr_shift=hr_shift, hr_mu_by_resolution=hr_mu_by_resolution, hr_ztsnr=hr_ztsnr,
                                seed_extra=seed_extra, kinds=kinds)
    tabs[tabname] = tab
    watched.extend(x for x in (tab.sampler, tab.scheduler, hr_sampler, hr_scheduler, controls.variant, controls.video_mode) if x is not None)
    if tab.negative is not None and tab.negative not in watched:
        watched.append(tab.negative)
    if controls.defaults is not None:
        default_outputs = [steps, cfg, negative, controls.shift]
        if controls.ztsnr is not None:
            default_outputs.append(controls.ztsnr)
        default_outputs.extend(recipe_ui.output_components(controls.sigmas_recipes))
        controls.defaults.click(fn=lambda var, neg, _c=controls: apply_defaults(var, neg, controls=_c), inputs=[controls.variant, negative], outputs=default_outputs, show_progress=False)
        if hr_mu_by_resolution is not None:
            mu_outputs = [controls.mu_by_resolution, hr_mu_by_resolution] + ([hr_family_row] if hr_family_row is not None else [])
            controls.variant.change(
                fn=lambda var, _row=(hr_family_row is not None), _kinds=kinds: mu_and_hr_visible(var, include_row=_row, kinds=_kinds),
                inputs=[controls.variant],
                outputs=mu_outputs,
                show_progress=False,
            )
        else:
            controls.variant.change(fn=lambda var, _kinds=kinds: mu_visible(var, kinds=_kinds), inputs=[controls.variant], outputs=[controls.mu_by_resolution], show_progress=False)
    if controls.variant is not None and controls.expert_boundary is not None:
        def boundary_for_variant(variant):
            model, family, _ = loaded()
            spec = dual_expert_spec(family, _effective_variant(model, family, variant))
            return gr.update(value=float(spec['boundary'])) if spec and 'boundary' in spec else gr.update()

        controls.variant.change(fn=boundary_for_variant, inputs=[controls.variant], outputs=[controls.expert_boundary], show_progress=False)
    if controls.references is not None and controls.variant is not None:
        controls.variant.change(fn=references_visible, inputs=[controls.variant], outputs=[controls.references], show_progress=False)
    if controls.video is not None:
        for control in (controls.frames, controls.fps):
            control.change(fn=duration_text, inputs=[controls.frames, controls.fps], outputs=[controls.duration], show_progress=False)
    if controls.video_mode is not None:
        mode_outputs = _video_outputs(controls, include_mode=False)

        def on_video_mode_change(mode, variant=None, _controls=controls, _kinds=kinds, _outputs=mode_outputs):
            model, family, _ = loaded()
            active_family = family if (family is not None and (_kinds is None or family.kind in _kinds)) else None
            updates = _video_mode_updates(_controls, active_family, _effective_variant(model, active_family, variant), mode=mode, fresh=False)
            return [updates.get(comp, gr.update()) for comp in _outputs]

        mode_inputs = [controls.video_mode] + ([controls.variant] if controls.variant is not None else [])
        controls.video_mode.change(fn=on_video_mode_change, inputs=mode_inputs, outputs=mode_outputs, show_progress=False)

        if controls.variant is not None:
            variant_outputs = _video_outputs(controls, include_mode=True)

            def on_video_variant_change(variant, _controls=controls, _kinds=kinds, _outputs=variant_outputs):
                model, family, _ = loaded()
                active_family = family if (family is not None and (_kinds is None or family.kind in _kinds)) else None
                updates = _video_mode_updates(_controls, active_family, _effective_variant(model, active_family, variant), mode=None, fresh=True)
                return [updates.get(comp, gr.update()) for comp in _outputs]

            controls.variant.change(fn=on_video_variant_change, inputs=[controls.variant], outputs=variant_outputs, show_progress=False)
    if prompt is not None and controls.enhancer is not None:
        enhance_inputs = [prompt, controls.max_length, controls.enhance_seed]
        if width is not None and height is not None:
            enhance_inputs.extend([width, height, *controls.images])
        controls.enhance.click(fn=wrap_queued_call(enhance), inputs=enhance_inputs, outputs=[prompt], show_progress=False)


def _resolve_active_checkpoint():
    from modules import sd_models
    model, family, sampling = loaded()
    loaded_info = getattr(model, 'sd_checkpoint_info', None)
    active_info = loaded_info
    if sd_models.is_deferred_load_mode():
        eff_info, eff_family, eff_sampling = effective({})
        if eff_info is not None and (loaded_info is None or getattr(eff_info, 'filename', None) != getattr(loaded_info, 'filename', None)):
            model = None
            active_info = eff_info
            family = eff_family
            sampling = eff_sampling if eff_sampling is not None else (_infer_native_class_sampling(getattr(family, 'cls', None)) if family is not None else None)
    return model, active_info, family, sampling


def _resolve_active_family_sampling():
    _, _, family, sampling = _resolve_active_checkpoint()
    return family, sampling


def mu_visible(variant, kinds=None):
    _, _, family, _ = _resolve_active_checkpoint()
    active_family = family if (family is not None and (kinds is None or family.kind in kinds)) else None
    return gr.update(visible=active_family is not None and mu_default(active_family, variant) is not None)


def mu_and_hr_visible(variant, include_row=True, kinds=None):
    model, active_info, family, sampling = _resolve_active_checkpoint()
    active_family = family if (family is not None and (kinds is None or family.kind in kinds)) else None
    has_mu = active_family is not None and mu_default(active_family, variant) is not None
    if not include_row:
        return gr.update(visible=has_mu), gr.update(visible=has_mu)
    has_shift = active_family is not None and sampling is not None and shift_label(sampling) is not None
    classic = classic_info_sampling(model, active_info) if (active_family is None and kinds is None) else None
    has_classic = classic is not None and classic.get('kind') in ('v', 'flow')
    return gr.update(visible=has_mu), gr.update(visible=has_mu), gr.update(visible=has_shift or has_mu or has_classic)


def _reference_update(family, variant):
    from modules_forge import family_ui

    labels = {"Anima": "Reference images (Anima Edit LoRA)", "Flux2": "Reference images (Klein)"}
    return gr.update(visible=family is not None and family_ui.takes_references(family, variant),
                     label=labels.get(getattr(family, 'cls', None), "Reference images"))


def references_visible(variant):
    _, active_info, family, _ = _resolve_active_checkpoint()
    resolved = resolve_variant(family, variant)
    if family is not None and resolved is None:
        resolved = detect_variant(family, getattr(active_info, 'filename', None))
    return _reference_update(family, resolved)


def model_parts(settings):
    from modules.ui_components import FormRow

    keys = [key for key in ROLES.values() if key not in settings.quicksettings_names]
    with gr.Accordion('Model parts', open=True, visible=False, elem_id='model_parts') as accordion:
        with FormRow():
            for key in keys:
                info = shared.opts.data_labels[key]
                parts[key] = gr.Dropdown(label=info.label, value=getattr(shared.opts, key), visible=False, elem_id=f'model_parts_{key}', **info.component_args())
                parts[key].change(fn=lambda value, key=key: settings.run_settings_single(value, key=key), inputs=[parts[key]], outputs=[parts[key], settings.text_settings], show_progress=False)
    parts['accordion'] = accordion
    clip_options.update((key, settings.component_dict[key]) for key in CLIP_OPTIONS if key in settings.component_dict)
    memo.state = gr.State(None)


def _tab_rendered(tab, root):
    c = tab.controls
    anchor = next((x for x in (tab.width, tab.sampler, c.accordion, c.audio, c.video) if x is not None), None)
    return getattr(anchor, '_id', None) in root.blocks


def _prune_unrendered():
    root = gr.context.Context.root_block
    if root is None:
        return
    for key in [k for k, comp in clip_options.items() if getattr(comp, '_id', None) not in root.blocks]:
        del clip_options[key]
    for name in [n for n, tab in tabs.items() if not _tab_rendered(tab, root)]:
        del tabs[name]
    watched[:] = [comp for comp in watched if getattr(comp, '_id', None) in root.blocks]


def inputs():
    _prune_unrendered()
    return [memo.state, *watched]


def outputs():
    _prune_unrendered()
    found = [memo.state, *parts.values(), *clip_options.values()]
    for tab in tabs.values():
        c = tab.controls
        found += [x for x in (c.accordion, *c.optional_rows, c.references, c.enhancer, c.variant, c.defaults, c.shift, c.mu_by_resolution, c.ztsnr,
                                *recipe_ui.output_components(c.sigmas_recipes),
                                c.low_noise_expert, c.expert_split, c.expert_boundary, c.low_noise_cfg,
                                c.dual_connector, c.dual_connector_strength, c.dual_connector_negative, c.dual_connector_neg_strength,
                                c.mosstard_source, c.mosstard_mix, c.mosstard_strength, c.mosstard_length_comp, c.mosstard_extra, c.mosstard_search_box,
                                tab.width, tab.height, tab.seed_extra, tab.sampler, tab.scheduler, tab.hr_sampler, tab.hr_scheduler,
                                getattr(tab, 'hr_family_row', None), getattr(tab, 'hr_shift', None), getattr(tab, 'hr_mu_by_resolution', None), getattr(tab, 'hr_ztsnr', None),
                                getattr(tab, 'steps', None), getattr(tab, 'cfg', None), getattr(tab, 'negative', None)) if x is not None]
        found += [x for x in (c.video, c.frames, c.fps, c.duration, *_video_outputs(c, include_mode=True), c.audio, c.music, *recipe_ui.output_components(c.audio_recipes)) if x is not None]
    return found


def family_view(model, family, sampling, info=None, native_only=False):
    choices = sampler_choices(family, native_only=native_only)
    variants = list((family.variants or {}) if family is not None else {})
    ckpt_info = info if info is not None else getattr(model, 'sd_checkpoint_info', None)
    filename = getattr(ckpt_info, 'filename', None)
    return types.SimpleNamespace(
        family=family,
        choices=choices,
        preferred=preferred_sampler(family, choices, native_only=native_only),
        shift=shift_label(sampling) if family is not None and sampling is not None else None,
        variants=variants,
        variant=detect_variant(family, filename) if variants and filename else 'None',
    )


def _dual_connector_state(model, family):
    if family is None or 'anima_qwen35' not in (family.recipes or ()):
        return False, ['Off'], 'Off'
    from modules_forge import anima38b
    unet = getattr(getattr(model, 'forge_objects', None), 'unet', None)
    bundled = anima38b.has_bundled_v2(unet)
    adapters = list(anima38b.find_adapters().keys())
    if not bundled and not adapters:
        return False, ['Off'], 'Off'
    choices = (['Automatic', 'Off'] if bundled else ['Off']) + adapters
    return True, choices, ('Automatic' if bundled else 'Off')


def _mosstard_state(model, family, info=None):
    if family is None or 'mosstard' not in (family.recipes or ()):
        return False, ['Off'], 'Off'
    from modules_forge import mosstard
    unet = getattr(getattr(model, 'forge_objects', None), 'unet', None)
    filename = getattr(info, 'filename', None) or getattr(getattr(model, 'sd_checkpoint_info', None), 'filename', None)
    bundled = mosstard.has_bundled_mosstard(unet) or mosstard.has_header_mosstard(filename)
    tables = [k for k, fp in mosstard.find_engram_tables().items() if not (filename and os.path.realpath(fp) == os.path.realpath(filename))]
    if not bundled and not tables:
        return False, ['Off'], 'Off'
    choices = (['Automatic', 'Off'] if bundled else ['Off']) + tables
    return True, choices, ('Automatic' if bundled else 'Off')


def _norm_choices(raw):
    if raw is None:
        return None
    out = []
    for item in raw:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            out.append((str(item[0]), item[1]))
        else:
            out.append((str(item), item))
    return tuple(out)


def _scalar_equal(a, b):
    if a is b:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) or math.isnan(b):
            return False
        return a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_scalar_equal(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _prop_equal(key, proposed, known):
    if key == 'choices':
        return _scalar_equal(_norm_choices(proposed), _norm_choices(known))
    return _scalar_equal(proposed, known)


def _component_baseline(comp):
    cid = id(comp)
    cached = _baseline_cache.get(cid)
    if cached is not None:
        return cached
    snap = {}
    for attr in _BASELINE_ATTRS:
        if not hasattr(comp, attr):
            continue
        val = getattr(comp, attr)
        if attr == 'choices':
            val = _norm_choices(val)
        elif attr == 'interactive':
            val = True if val is None else bool(val)
        snap[attr] = val
    _baseline_cache[cid] = snap
    return snap


def _unpack_state(previous):
    if isinstance(previous, dict) and previous.get(_STATE_MARKER):
        return previous.get('key'), previous.get('snap') or {}, previous.get('acc_mode'), False
    return previous, None, None, previous is None


def _collect_dirty_ids(session_snap, mode_changed=False):
    """Components whose state may have been mutated out-of-band by variant/video_mode/accordion handlers."""
    dirty = set()
    for tab in tabs.values():
        c = tab.controls
        if mode_changed and c.accordion is not None:
            dirty.add(getattr(c.accordion, '_id', id(c.accordion)))
        var_vis = False
        if c.variant is not None:
            vkey = getattr(c.variant, '_id', id(c.variant))
            var_vis = (session_snap.get(vkey) or _component_baseline(c.variant)).get('visible', True) is not False
        vid_vis = False
        if c.video is not None:
            vkey = getattr(c.video, '_id', id(c.video))
            vid_vis = (session_snap.get(vkey) or _component_baseline(c.video)).get('visible', True) is not False
        if var_vis:
            for comp in (c.mu_by_resolution, c.references, getattr(tab, 'hr_mu_by_resolution', None), getattr(tab, 'hr_family_row', None)):
                if comp is not None:
                    dirty.add(getattr(comp, '_id', id(comp)))
        if vid_vis or (var_vis and c.video_mode is not None):
            for comp in _video_outputs(c, include_mode=True):
                if comp is not None:
                    dirty.add(getattr(comp, '_id', id(comp)))
    return dirty


def refresh(previous, *values, skip_unchanged=False):
    from modules import sd_models, sd_schedulers
    from modules_forge import family_ui

    model, active_info, family, sampling = _resolve_active_checkpoint()
    title = getattr(active_info, 'title', None)
    ident = getattr(active_info, 'filename', None) or title
    key = (
        ident,
        sd_models.selected_checkpoint_is_loaded(),
        getattr(shared.opts, 'sd_checkpoint_load_mode', None),
    )
    prev_key, session_snap, prev_acc_mode, is_initial = _unpack_state(previous)
    prev_ident = prev_key[0] if isinstance(prev_key, tuple) else prev_key
    fresh = prev_ident != ident

    def _was_hidden(comp):
        if comp is None:
            return False
        known = (session_snap or {}).get(getattr(comp, '_id', id(comp))) or _component_baseline(comp)
        return known.get('visible', True) is False
    acc_mode = accordion_state()
    if skip_unchanged and session_snap is not None:
        mode_changed = prev_acc_mode != acc_mode
    else:
        mode_changed = memo.accordion_mode != acc_mode
    memo.accordion_mode = acc_mode
    current = dict(zip(watched, values))
    views = {
        (True, False): family_view(model, family, sampling, info=active_info),
        (True, True): family_view(model, family, sampling, info=active_info, native_only=True),
    }
    roles = extra_roles(family)
    out = {memo.state: key}
    if 'accordion' in parts:
        out[parts['accordion']] = gr.update(visible=bool(roles))
    for role, option in ROLES.items():
        if option in parts:
            out[parts[option]] = gr.update(visible=role in roles, choices=role_items(role), value=getattr(shared.opts, option))
    for k, component in clip_options.items():
        out[component] = clip_option(k, family)

    def put(component, update):
        if component is not None:
            out[component] = update

    def _keep_initial(comp, allowed=None):
        if not is_initial or comp is None or not getattr(comp, '_ui_config_restored', False):
            return False
        if allowed is not None:
            return getattr(comp, 'value', None) in allowed
        return True

    for tab in tabs.values():
        # a tab for other kinds sees no family
        shown = tab.kinds is None or (family is not None and family.kind in tab.kinds)
        native_only = tab.kinds is not None
        view_key = (shown, native_only)
        if view_key not in views:
            views[view_key] = family_view(model, None, None, info=active_info, native_only=native_only)
        v, c = views[view_key], tab.controls
        if is_initial and v.family is not None and c.variant is not None:
            live_var = current.get(c.variant)
            if live_var is None:
                live_var = getattr(c.variant, 'value', None)
            resolved_saved = resolve_variant(v.family, live_var)
            chosen_variant = resolved_saved if resolved_saved is not None else v.variant
        else:
            chosen_variant = current.get(c.variant) if (not fresh and c.variant in current) else v.variant
            if v.family is None or chosen_variant not in (v.family.variants or {}):
                chosen_variant = v.variant
        dual = dual_expert_spec(v.family, chosen_variant)
        conn_visible, conn_choices, conn_default = _dual_connector_state(model, v.family)
        mt_visible, mt_choices, mt_default = _mosstard_state(model, v.family, info=active_info)
        sig_names = sigmas_recipe_names(v.family) if v.family is not None else ()
        classic = classic_info_sampling(model, active_info) if (v.family is None and tab.kinds is None) else None
        classic_flow = classic is not None and classic['kind'] == 'flow'
        classic_v = classic is not None and classic['kind'] == 'v'
        auto_apply = bool(getattr(shared.opts, 'family_auto_apply_defaults', False)) and fresh and not is_initial and v.family is not None
        defaults = family_defaults(v.family, chosen_variant) if auto_apply else {}
        tab_steps, tab_cfg, tab_negative = getattr(tab, 'steps', None), getattr(tab, 'cfg', None), getattr(tab, 'negative', None)
        if auto_apply:
            put(tab_steps, gr.update(value=defaults['steps']) if 'steps' in defaults else gr.update())
            put(tab_cfg, gr.update(value=defaults['cfg']) if 'cfg' in defaults else gr.update())
            put(tab_negative, gr.update(value=defaults['negative']) if defaults.get('negative') and not (current.get(tab_negative) or '').strip() else gr.update())
        else:
            put(tab_steps, gr.update())
            put(tab_cfg, gr.update())
            put(tab_negative, gr.update())
        accordion_visible = (
            acc_mode != 'Hidden'
            and ((v.family is not None and bool(v.variants or v.shift or dual or conn_visible or mt_visible or sig_names)) or classic is not None)
        )
        accordion_label = label(v.family) if v.family is not None else (classic['label'] if classic is not None else 'Family')
        acc_kw = {'visible': accordion_visible, 'label': accordion_label}
        # The browser restores each panel on mount. A late boot response must
        # not undo that choice. Explicit setting changes still apply live.
        apply_mode = not skip_unchanged if is_initial else mode_changed
        if apply_mode and acc_mode in ('Open', 'Collapsed'):
            acc_kw['open'] = (acc_mode == 'Open')
        put(c.accordion, gr.update(**acc_kw))
        # the Variant list keeps its value while the checkpoint stays, references_visible follows it then
        put(c.references, _reference_update(v.family, chosen_variant) if fresh else gr.update())
        put(c.enhancer, gr.update(visible=v.family is not None and family_ui.has_enhancer(v.family)))
        put(c.variant, gr.update(visible=bool(v.variants), choices=['None', *v.variants], **({'value': chosen_variant} if fresh else {})))
        put(c.defaults, gr.update(visible=v.family is not None or classic is not None))
        eff_shift_label = v.shift if v.family is not None else (classic['shift_label'] if classic_flow else None)
        shift_val = (
            defaults['shift'] if (auto_apply and 'shift' in defaults)
            else (sampling.shift if v.shift is not None else (classic['shift_default'] if classic_flow else None))
        )
        put(c.shift, gr.update(visible=eff_shift_label is not None, label=eff_shift_label or 'Shift', **({'value': shift_val} if fresh and eff_shift_label is not None and not _keep_initial(c.shift) else {})))
        mu = mu_default(v.family, chosen_variant) if v.family is not None else None
        put(c.mu_by_resolution, gr.update(visible=mu is not None, **({'value': bool(mu)} if fresh and mu is not None and not _keep_initial(c.mu_by_resolution) else {})))
        put(c.ztsnr, gr.update(visible=classic_v, **({'value': classic['ztsnr_default']} if fresh and classic_v and not _keep_initial(c.ztsnr) else {})))
        hr_row_vis = (eff_shift_label is not None) or (mu is not None) or classic_v
        put(getattr(tab, 'hr_family_row', None), gr.update(visible=hr_row_vis))
        hr_s_label = f'Hires {eff_shift_label} (0 = same)' if eff_shift_label else 'Hires Shift (0 = same)'
        put(getattr(tab, 'hr_shift', None), gr.update(visible=eff_shift_label is not None, label=hr_s_label, **({'value': 0.0} if fresh else {})))
        put(getattr(tab, 'hr_mu_by_resolution', None), gr.update(visible=mu is not None, **({'value': 'Use same'} if fresh else {})))
        put(getattr(tab, 'hr_ztsnr', None), gr.update(visible=classic_v, **({'value': 'Use same'} if fresh else {})))
        if c.sigmas_recipes is not None:
            out.update(recipe_ui.refresh_updates(c.sigmas_recipes, v.family, chosen_variant, fresh=fresh))
        expert_choices = dual_expert_items(v.family, chosen_variant, getattr(getattr(model, 'sd_checkpoint_info', None), 'filename', None)) if dual is not None else ['None']
        put(c.low_noise_expert, gr.update(visible=dual is not None, choices=expert_choices, **({'value': 'None'} if fresh and not _keep_initial(c.low_noise_expert, expert_choices) else {})))
        put(c.expert_split, gr.update(visible=dual is not None, **({'value': 'sigma'} if fresh and not _keep_initial(c.expert_split) else {})))
        put(c.expert_boundary, gr.update(visible=dual is not None, **({'value': float(dual['boundary'])} if fresh and dual is not None and 'boundary' in dual and not _keep_initial(c.expert_boundary) else {})))
        put(c.low_noise_cfg, gr.update(visible=dual is not None, **({'value': 0.0} if fresh and not _keep_initial(c.low_noise_cfg) else {})))
        reset_conn = (fresh or (conn_visible and c.dual_connector is not None and _was_hidden(c.dual_connector))) and not _keep_initial(c.dual_connector, conn_choices)
        put(c.dual_connector, gr.update(visible=conn_visible, choices=conn_choices, **({'value': conn_default} if reset_conn else {})))
        put(c.dual_connector_strength, gr.update(visible=conn_visible, **({'value': 1.0} if fresh and not _keep_initial(c.dual_connector_strength) else {})))
        put(c.dual_connector_negative, gr.update(visible=conn_visible, **({'value': False} if fresh and not _keep_initial(c.dual_connector_negative) else {})))
        put(c.dual_connector_neg_strength, gr.update(visible=conn_visible, **({'value': 1.0} if fresh and not _keep_initial(c.dual_connector_neg_strength) else {})))
        keep_mt_src = _keep_initial(c.mosstard_source, mt_choices)
        reset_mt = (fresh or (mt_visible and c.mosstard_source is not None and _was_hidden(c.mosstard_source))) and not keep_mt_src
        mt_lc_default = 0.45
        eff_mt_source = getattr(c.mosstard_source, 'value', mt_default) if keep_mt_src else mt_default
        reset_mt_lc = (reset_mt or (fresh and keep_mt_src)) and not _keep_initial(c.mosstard_length_comp)
        if mt_visible and reset_mt_lc:
            from modules_forge import mosstard
            mt_lc_default = mosstard.default_length_comp_for_source(
                getattr(getattr(model, 'forge_objects', None), 'unet', None),
                eff_mt_source,
                info=active_info,
            )
        put(c.mosstard_source, gr.update(visible=mt_visible, choices=mt_choices, **({'value': mt_default} if reset_mt else {})))
        put(c.mosstard_mix, gr.update(visible=mt_visible, **({'value': 'concat'} if fresh and not _keep_initial(c.mosstard_mix) else {})))
        put(c.mosstard_strength, gr.update(visible=mt_visible, **({'value': 1.0} if fresh and not _keep_initial(c.mosstard_strength) else {})))
        put(c.mosstard_length_comp, gr.update(visible=mt_visible, **({'value': mt_lc_default} if reset_mt_lc else {})))
        put(c.mosstard_extra, gr.update(visible=mt_visible, **({'value': ''} if fresh and not _keep_initial(c.mosstard_extra) else {})))
        put(c.mosstard_search_box, gr.update(visible=mt_visible))
        row_visibility = {'expert': dual is not None, 'connector': conn_visible, 'artist': mt_visible}
        for row, feature in c.optional_rows.items():
            put(row, gr.update(visible=row_visibility[feature]))
        step = resolution_step(v.family)
        audio = v.family is not None and v.family.kind == 'audio'
        # an audio family takes no size: the gallery shows a waveform image of a fixed size
        size = gr.update(step=step, visible=not audio)
        put(tab.width, size)
        put(tab.height, size)
        put(c.audio, gr.update(visible=audio))
        put(c.music, gr.update(visible=audio and MUSIC_RECIPE in v.family.recipes))
        if c.audio_recipes is not None:
            out.update(recipe_ui.refresh_updates(c.audio_recipes, v.family if audio else None, chosen_variant, fresh=fresh))
        put(tab.seed_extra, gr.update(visible=True))
        video = c.video is not None and v.family is not None and v.family.kind in VIDEO_KINDS
        put(c.video, gr.update(visible=video))
        for component in (c.frames, c.fps, c.duration):
            put(component, gr.update())
        if video:
            # every update of a gr.Number sends its step, 1 when it is not given
            rule, frames, rate = video_defaults(v.family)
            out[c.frames] = gr.update(minimum=1, step=rule['step'], label=f"Frames ({rule['step']}k+{rule['offset']})", **({'value': frames} if fresh and not _keep_initial(c.frames) else {}))
        if video and fresh:
            if not _keep_initial(c.fps):
                out[c.fps] = gr.update(value=rate)
            eff_frames = getattr(c.frames, 'value', frames) if _keep_initial(c.frames) else frames
            eff_rate = getattr(c.fps, 'value', rate) if _keep_initial(c.fps) else rate
            out[c.duration] = gr.update(value=f'<p>{eff_frames / eff_rate:.2f} s</p>')
        if c.video_mode is not None:
            chosen_mode = current.get(c.video_mode) if not fresh else None
            out.update(_video_mode_updates(c, v.family if video else None, chosen_variant, mode=chosen_mode, fresh=fresh))
        keep = v.family is None and tab.kinds is None
        put(tab.sampler, pick(current.get(tab.sampler), v.choices[0], v.preferred[0], keep=keep))
        schedules = v.choices[1]
        if v.family is None and active_info is not None and tab.kinds is None and not classic_flow:
            schedules = [name for name in schedules if name != 'FlowMatch']
        if tab.kinds == TAB_KINDS['audio'] and v.family is None:
            # The Audio tab has no dimensions even before a checkpoint is selected.
            schedules = [name for name in schedules if name != 'Flux2']
        schedule_choices = sd_schedulers.visible_scheduler_labels(schedules, current.get(tab.scheduler))
        # Keep extension schedulers when switching to classic checkpoints, but
        # never reinsert an incompatible FlowMatch choice from the previous model.
        put(tab.scheduler, pick(current.get(tab.scheduler), schedule_choices, v.preferred[1],
                                keep=keep and current.get(tab.scheduler) != 'FlowMatch'))
        put(tab.hr_sampler, pick(current.get(tab.hr_sampler), v.choices[0], None, ['Use same sampler'], keep) if tab.hr_sampler is not None else None)
        if tab.hr_scheduler is not None:
            hr_schedules = sd_schedulers.visible_scheduler_labels(schedules, current.get(tab.hr_scheduler))
            put(tab.hr_scheduler, pick(current.get(tab.hr_scheduler), hr_schedules, None, ['Use same scheduler'], keep and current.get(tab.hr_scheduler) != 'FlowMatch'))

    if skip_unchanged:
        has_known_state = is_initial or session_snap is not None
        prev_snap = session_snap if session_snap is not None else {}
        next_snap = dict(prev_snap)
        dirty_ids = set() if is_initial else _collect_dirty_ids(prev_snap, mode_changed=mode_changed)
        for comp, upd in list(out.items()):
            if comp is memo.state:
                continue
            if not isinstance(upd, dict) or upd.get('__type__') != 'update':
                continue
            props = {k: v for k, v in upd.items() if k != '__type__'}
            if not props:
                out[comp] = gr.skip()
                continue
            comp_key = getattr(comp, '_id', id(comp))
            known = prev_snap.get(comp_key)
            if known is None:
                known = _component_baseline(comp)

            can_skip = has_known_state and (comp_key not in dirty_ids)
            if can_skip and not is_initial and 'value' in props and comp not in current:
                # Non-watched editable controls (or duration HTML updated by frames/fps.change)
                # may have been edited by the user while visible; do not skip explicit value resets.
                known_vis = known.get('visible', True)
                target_vis = props.get('visible', known_vis)
                if known_vis is not False or target_vis is not False:
                    if isinstance(comp, (*_EDITABLE_INPUT_TYPES, gr.HTML)):
                        can_skip = False

            if can_skip:
                for k, v in props.items():
                    if k == 'value' and comp in current:
                        live_val = current[comp]
                        ref_val = known.get('value') if (is_initial and live_val is None) else live_val
                        if not _prop_equal('value', v, ref_val):
                            can_skip = False
                            break
                    else:
                        if k not in known or not _prop_equal(k, v, known[k]):
                            can_skip = False
                            break

            if can_skip:
                out[comp] = gr.skip()
            else:
                updated = dict(known)
                for k, v in props.items():
                    updated[k] = _norm_choices(v) if k == 'choices' else v
                next_snap[comp_key] = updated

        out[memo.state] = {
            _STATE_MARKER: True,
            'key': key,
            'acc_mode': acc_mode,
            'snap': next_snap,
        }
    return out


def refresh_ui(previous, *values):
    """Gradio event handler variant of refresh() that emits gr.skip() for unchanged outputs."""
    return refresh(previous, *values, skip_unchanged=True)


def role_known(role, value):
    names = {name for entry in role_entries(role) for name in (os.path.basename(entry['file']), os.path.splitext(os.path.basename(entry['file']))[0])}
    return value in names


def role_error(settings):
    from modules import sd_models, sd_text_encoder, sd_vae
    from modules_forge import family_ui, model_index, role_loader
    for key, value in settings.items():
        if not isinstance(value, str):
            continue
        if key == 'sd_model_checkpoint' and value not in sd_models.checkpoint_aliases:
            return f"sd_model_checkpoint {value!r} not found: use a title or name from /sdapi/v1/sd-models"
        if key == 'sd_text_encoder' and value not in ('Automatic', 'None') and not any(x.label == value for x in sd_text_encoder.text_encoder_options) and sd_text_encoder.get_text_encoder_option(value) is None:
            return f"sd_text_encoder {value!r} not found: put {value.removeprefix('TE: ')}.safetensors in models/text_encoders or use a label from the Text Encoder setting"
        if key == 'sd_vae' and value not in ('Automatic', 'auto', 'None') and value not in sd_vae.vae_dict and family_ui.role_file('vae', value) is None:
            return f"sd_vae {value!r} not found: put it in models/VAE or models/vae or use a name from /sdapi/v1/sd-vae"
        role = next((role for role, option in ROLES.items() if option == key), None)
        if role is not None and value != 'Automatic' and not role_known(role, value):
            return f"{key} {value!r} not found: put it in models/{'vae' if INDEX_ROLES[role] == 'vae' else model_index.FOLDERS[INDEX_ROLES[role]][0]} or use Automatic"
    te_value = settings.get('sd_text_encoder')
    if isinstance(te_value, str) and te_value in ('Automatic', 'None'):
        ckpt_name = settings.get('sd_model_checkpoint')
        if isinstance(ckpt_name, str):
            target_info = sd_models.checkpoint_aliases.get(ckpt_name)
        else:
            current_model = getattr(sd_models.model_data, 'sd_model', None)
            target_info = getattr(current_model, 'sd_checkpoint_info', None)
        filename = getattr(target_info, 'filename', None)
        if filename:
            family = role_loader.native_diffusion_model(filename)
            if family is not None and role_loader.automatic_text_encoder_option(family, target_info) is None:
                return role_loader._missing_te_reason(family)
    return None


def variant_error(variant, info, family):
    variants = list((family.variants or {}) if family is not None else {})
    if resolve_variant(family, variant) is not None:
        return None
    return f"variant {variant!r} does not apply to {info.title if info is not None else 'the checkpoint'}: " + (f"its variants are {', '.join(variants)}" if variants else 'it has no variants')


def request_error(req):
    from modules import sd_models
    settings = req.override_settings or {}
    message = role_error(settings)
    if message is not None:
        return message
    images = (req.batch_size or 1) * (req.n_iter or 1)
    if isinstance(req.prompt, list) and len(req.prompt) != images:
        return f'prompt is a list of {len(req.prompt)} prompts, but batch_size times n_iter is {images}'
    if req.variant is not None:
        info = sd_models.checkpoint_aliases.get(settings.get('sd_model_checkpoint') or shared.opts.sd_model_checkpoint)
        message = variant_error(req.variant, info, getattr(info, 'family', None))
        if message is not None:
            return message
    upscaler = getattr(req, 'video_upscaler', None)
    if upscaler not in (None, 'None') and not any(x.name == upscaler for x in shared.sd_upscalers):
        return f'video_upscaler {upscaler!r} is not an upscaler of this install: use a name from /sdapi/v1/upscalers'
    from modules_forge import role_loader
    expert = getattr(req, 'low_noise_expert', None)
    if expert not in (None, '', 'None') and role_loader.resolve_dual_expert(expert) is None:
        return f"low_noise_expert {expert!r} not found: put it in models/diffusion_models or use None"
    return None
