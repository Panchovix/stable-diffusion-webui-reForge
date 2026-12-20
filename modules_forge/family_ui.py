import functools
import json
import os
import struct

from modules import shared
from modules_forge import model_index, mossfet_vae, qwen2d_vae


def tag(info):
    family = getattr(info, 'family', None)
    if family is None:
        return
    suffix = f' [{family.cls}]'
    info.title, info.short_title = info.title + suffix, info.short_title + suffix
    info.ids += [info.title, info.short_title, info.name + suffix, info.name_for_extra + suffix]


def loaded_family():
    from modules import sd_models
    return getattr(sd_models.model_data.sd_model, 'family', None)


def entries(role):
    return [entry for entry in model_index.index().values() if entry.get('role') == role]


def role_file(role, name):
    if not name or name in ('Automatic', 'auto', 'None'):
        return None
    return next((entry['file'] for entry in entries(role) if name in (os.path.basename(entry['file']), os.path.splitext(os.path.basename(entry['file']))[0])), None)


_VAE_HEAD_MARKERS = (
    (lambda h: 'decoder.conv_in_x_t.weight' in h and isinstance(h.get('decoder.conv_in.weight'), dict), lambda h: (h['decoder.conv_in.weight']['shape'][1], 5)),
    (lambda h: 'decoder.layers.1.layers.0.beta' in h, lambda _h: (64, 3)),
    (lambda h: 'dec_in_proj.weight' in h and 'decoder.model.0.weight_g' in h, lambda _h: (128, 3)),
    (lambda h: 'pre_block.attn.zero_k_bias' in h, lambda _h: (32, 4)),
    (lambda h: 'decoder.layers.3.transformers.0.pre_norm.alpha' in h, lambda _h: (256, 3)),
    (lambda h: 'vocoder.backbone.channel_layers.0.0.bias' in h, lambda _h: (8, 4)),
    (lambda h: 'vocoder.activation_post.downsample.lowpass.filter' in h, lambda _h: (20, 3)),
    (lambda h: 'vocoder.resblocks.0.convs1.0.weight' in h or 'vocoder.vocoder.resblocks.0.convs1.0.weight' in h, lambda _h: (8, 4)),
    (lambda h: 'decoder.unpatcher3d.wavelets' in h, lambda _h: (16, 5)),
    (lambda h: 'decoder.up_blocks.0.res_blocks.0.conv1.conv.weight' in h, lambda _h: (128, 5)),
    (lambda h: any(k in h for k in ('blocks.2.blocks.3.stack.5.weight', 'decoder.blocks.2.blocks.3.stack.5.weight', 'layers.4.layers.1.attn_block.attn.qkv.weight', 'encoder.layers.4.layers.1.attn_block.attn.qkv.weight')), lambda _h: (12, 5)),
    (lambda h: 'decoder.transformer_blocks.0.scale1' in h or 'decoder.blocks.0.scale1' in h or 'encoder.down.5.block.0.nin_shortcut.weight' in h or ('blocks.0.scale1' in h and 'x_embedder.weight' in h), lambda _h: (24, 5)),
    (lambda h: 'decoder.22.bias' in h and isinstance(h.get('decoder.1.weight'), dict), lambda h: (h['decoder.1.weight']['shape'][1], 5)),
    (lambda h: 'decoder.up_blocks.2.upsamplers.0.upscale_conv.weight' in h, lambda _h: (16, 5)),
    (lambda h: 'student.dconv_encoder.proj_out.weight' in h, lambda _h: (128, 4)),
    (lambda h: 'geo_decoder.cross_attn_decoder.ln_1.bias' in h, lambda _h: (64, 3)),
    (lambda h: 'lr_encoder.layers.0.weight' in h and 'condition_encoder.projection.weight' in h, lambda _h: (48, 5)),
    (lambda h: any(k in h for k in ('backbone.1.0.block.0.1.num_batches_tracked', 'blocks.11.num_batches_tracked', 'encoder.backbone.1.0.block.0.1.num_batches_tracked')), lambda _h: (16, 4)),
    (lambda h: 'pixel_space_vae' in h, lambda _h: (3, 4)),
)


def _header_conv_input(header, suffixes):
    keys = sorted((key for key in header if key.endswith(suffixes) and isinstance(header.get(key), dict) and 'shape' in header[key]), key=len)
    shape = header[keys[0]]['shape'] if keys else None
    return (shape[1], len(shape)) if shape and len(shape) > 2 else None


@functools.cache
def latent_input(path, mtime):
    from modules import model_dirs
    if not path.lower().endswith(('.safetensors', '.sft')):
        return None
    if not model_dirs.is_path_volume_available(path, fresh=False):
        return None
    with open(path, 'rb', buffering=0) as f:
        size = struct.unpack('<Q', model_index.read_exact(f, 8))[0]
        header = json.loads(model_index.read_exact(f, size))
    if qwen2d_vae.is_qwen2d_vae(header):
        return (header['post_quant_conv.weight']['shape'][0], 5)
    if mossfet_vae.is_mossfet_vae(header):
        return (header['decoder.conv_in.weight']['shape'][1] * 4, 4)
    found = _header_conv_input(header, ('decoder.conv_in.weight', 'decoder.conv1.weight', 'decoder.conv_in.conv.weight', 'taesd_decoder.1.weight'))
    if found is not None:
        return found
    for match, resolve in _VAE_HEAD_MARKERS:
        if match(header):
            return resolve(header)
    return _header_conv_input(header, ('decoder.layers.0.weight_v', 'dec_in_proj.weight'))


def vae_input(path, mtime=None):
    from modules import model_dirs
    if not path or not model_dirs.is_path_volume_available(path, fresh=False):
        return None
    return model_index.attempt(latent_input, path, os.stat(path).st_mtime_ns if mtime is None else mtime)


def notify_warning(message):
    print(message)
    try:
        import gradio as gr
        from gradio.context import LocalContext

        if LocalContext.request.get(None) is not None:
            gr.Warning(message)
    except Exception:
        pass


def vae_fits(path, model):
    from modules import model_dirs
    if not path or not model_dirs.is_path_volume_available(path, fresh=False):
        return True
    found = vae_input(path)
    if found is None or found == (model.latent_channels, 4):
        return True
    notify_warning(f"Notice: sd_vae {os.path.basename(path)} makes latents with {found[0]} channels in {found[1] - 2} dimensions, but {model.sd_checkpoint_info.title} uses {model.latent_channels} channels in 2 dimensions. Using the checkpoint VAE instead, the setting keeps its value")
    return False


def text_encoder_fits(option):
    from modules_forge import role_loader
    info = getattr(option, 'te_info', None)
    filenames = getattr(info, 'filenames', None) if info is not None else None
    if filenames and len(filenames) > 1:
        for path in filenames:
            te = model_index.scan(path).get('te_model')
            if te is not None and not te.startswith('CLIP_'):
                return False
        return True
    found = role_loader.te_model(option)
    return found is None or found.startswith('CLIP_')


MULTI_TE_COMPONENT_SETS = {
    'SD3': frozenset({'CLIP_L', 'CLIP_G', 'T5_XXL'}),
    'HIDREAM': frozenset({'CLIP_L', 'CLIP_G', 'T5_XXL', 'LLAMA3_8'}),
    'FLUX': frozenset({'CLIP_L', 'T5_XXL'}),
    'HUNYUAN_VIDEO': frozenset({'CLIP_L', 'LLAMA3_8'}),
    'HUNYUAN_IMAGE': frozenset({'QWEN25_7B', 'BYT5_SMALL_GLYPH'}),
    'HUNYUAN_VIDEO_15': frozenset({'QWEN25_7B', 'BYT5_SMALL_GLYPH'}),
    'KANDINSKY5': frozenset({'CLIP_L', 'QWEN25_7B'}),
    'KANDINSKY5_IMAGE': frozenset({'CLIP_L', 'QWEN25_7B'}),
    'NEWBIE': frozenset({'GEMMA_3_4B', 'GEMMA_3_4B_VISION', 'JINA_CLIP_2'}),
    'ACE': frozenset({'QWEN3_4B', 'QWEN3_2B', 'QWEN3_06B'}),
}


def text_encoder_items():
    from modules import sd_text_encoder
    family = loaded_family()
    roles = {'text_encoder'}
    if getattr(shared.opts, 'sd_text_encoder_show_checkpoints', False):
        roles.add('checkpoint')
    labels = []
    for option in sd_text_encoder.text_encoder_options:
        info = getattr(option, 'te_info', None)
        if family is not None and not info:
            continue
        if roles.issuperset(getattr(info, 'source_roles', ())):
            labels.append(option.label)
    return ['Automatic', *dict.fromkeys(labels), 'None']


def vae_items():
    from modules import sd_vae
    if loaded_family() is None:
        return None
    names = set(sd_vae.vae_dict.keys())
    for entry in entries('vae'):
        names.add(os.path.basename(entry['file']))
    return ['Automatic', 'None'] + sorted(names, key=shared.natural_sort_key)


def role_choices(keys):
    import gradio as gr
    return [gr.update(choices=shared.opts.data_labels[key].component_args()['choices']) for key in keys]


REFERENCE_SLOTS = 3
EXCLUDED_VIDEO_COND = frozenset({'wan_dancer'})
VIDEO_COND_MODES = {
    'wan_i2v': 'Image',
    'wan_fun_control': 'Control',
    'wan22_fun_control': 'Control',
    'wan_camera': 'Camera',
    'wan_s2v': 'Voice',
    'wan_humo': 'Voice',
    'wan_animate': 'Animate',
    'wan_animate2': 'Animate',
    'wan_scail': 'Animate',
}


def active_recipe_names(family=None, variant=None):
    """Return active recipe names for `(family, variant)` matching `native_pipeline.chosen`."""
    from modules_forge import family_hints
    family = loaded_family() if family is None else family
    if family is None:
        return []
    specs = family_hints.RECIPES
    selected = dict((family.defaults or {}).get('recipes') or {})
    selected.update(((family.variants or {}).get(variant) or {}).get('defaults', {}).get('recipes') or {})
    needs = ((family.variants or {}).get(variant) or {}).get('recipe')
    if needs is not None:
        kind = specs[needs]['applies_to']
        selected = {name: args for name, args in selected.items() if specs.get(name, {}).get('applies_to') != kind}
        selected[needs] = {}
    return [name for name, args in selected.items() if args is not None and name in family.recipes]


def video_cond_spec(family=None, variant=None):
    """Return `(recipe_name, inputs_dict)` for the active exposed `video_cond` recipe of `(family, variant)`."""
    from modules_forge import family_hints
    specs = family_hints.RECIPES
    for name in active_recipe_names(family, variant):
        spec = specs.get(name, {})
        if spec.get('applies_to') == 'video_cond' and name not in EXCLUDED_VIDEO_COND:
            return name, dict(spec.get('inputs') or {})
    return None, {}


def video_capabilities(family=None, variant=None):
    """Return Video tab mode availability and conditioning inputs for `(family, variant)`."""
    import inspect
    from modules_forge import family_hints, native_pipeline

    family = loaded_family() if family is None else family
    empty = {
        'cond_name': None,
        'cond_inputs': {},
        'modes': ('Text',),
        'default_mode': 'Text',
        'has_video_ref': False,
        'has_first_frame': False,
        'has_last_frame': False,
    }
    if family is None or family.kind not in ('video', 'av'):
        return empty
    specs = family_hints.RECIPES
    names = active_recipe_names(family, variant)
    cond_name, cond_inputs = video_cond_spec(family, variant)
    has_video_ref = any(
        specs.get(n, {}).get('applies_to') == 'video'
        and (specs[n].get('references') or 'reference_images' in (specs[n].get('inputs') or {}))
        for n in names
    )
    has_first = False
    has_last = False
    for name in names:
        spec = specs.get(name, {})
        applies_to = spec.get('applies_to')
        if applies_to in ('frame', 'guide'):
            frames = spec.get('frames', ())
            has_first = has_first or 'first_frame' in frames
            has_last = has_last or frames == ('first_frame', 'last_frame')
        elif applies_to == 'video' and not spec.get('references'):
            fn = native_pipeline.recipe(name)
            params = inspect.signature(fn).parameters if fn is not None else {}
            has_first = has_first or 'first_frame' in params
            has_last = has_last or 'last_frame' in params
    modes = ['Text']
    cond_mode = VIDEO_COND_MODES.get(cond_name)
    if cond_mode is not None:
        modes.append(cond_mode)
        default_mode = cond_mode
    elif has_video_ref:
        modes.append('References')
        default_mode = 'References'
    else:
        if has_first:
            modes.append('Image')
        if has_last:
            modes.append('First & last frame')
        default_mode = 'Text'
    return {
        'cond_name': cond_name,
        'cond_inputs': cond_inputs,
        'modes': tuple(modes),
        'default_mode': default_mode,
        'has_video_ref': has_video_ref,
        'has_first_frame': has_first,
        'has_last_frame': has_last,
    }


def takes_references(family=None, variant=None):
    from modules_forge import family_hints
    family = loaded_family() if family is None else family
    if family is None:
        return False
    specs = family_hints.RECIPES
    if any(specs.get(name, {}).get('applies_to') in ('encode', 'cond') for name in family.recipes):
        return True
    # the video recipe that runs, as native_pipeline.chosen picks it: the one of the variant, else the default
    names = active_recipe_names(family, variant)
    video = next((name for name in names if name in family.recipes and specs.get(name, {}).get('applies_to') in ('video', 'video_cond')), None)
    return video is not None and bool(specs[video].get('references') or 'reference_images' in specs[video].get('inputs', {}))


def set_reference_images(p, *images):
    p.reference_images = [image for image in images if image is not None] or None


enhanced = {}


def prompt_recipe_name(family=None):
    from modules_forge import family_hints
    family = loaded_family() if family is None else family
    if family is None:
        return None
    return next((x for x in getattr(family, 'recipes', ()) if family_hints.RECIPES.get(x, {}).get('applies_to') == 'prompt'), None)


def has_enhancer(family=None):
    return prompt_recipe_name(family) is not None


def _find_prompt_lora(match):
    import os
    from modules import catalog_scan, model_dirs

    candidates = []
    token = match.lower()
    scan_results = catalog_scan.scan_file_origins(
        "lora",
        model_dirs.lora_dirs(),
        allowed_extensions=('.safetensors', '.pt', '.ckpt'),
        warn_unavailable=False,
    )
    for res in scan_results:
        for path in res.items:
            if token in os.path.basename(path).lower() and model_dirs.is_path_volume_available(path, fresh=True):
                candidates.append(path)
    candidates.sort(key=lambda p: (0 if 'ideogram' in os.path.basename(p).lower() or '4.6' in os.path.basename(p).lower() else 1, os.path.basename(p).lower()))
    return candidates[0] if candidates else None


def _resolve_prompt_lora(lora, default_match=None):
    import os
    from modules import catalog_scan, model_dirs

    if lora in (False, 'none', 'None'):
        return None
    if not lora or lora == 'auto':
        return _find_prompt_lora(default_match) if default_match else None
    if model_dirs.is_path_volume_available(lora, fresh=True):
        try:
            if os.path.isfile(lora):
                return lora
        except OSError:
            pass
    needle = str(lora).lower()
    stem = os.path.splitext(needle)[0]
    scan_results = catalog_scan.scan_file_origins(
        "lora",
        model_dirs.lora_dirs(),
        allowed_extensions=('.safetensors', '.pt', '.ckpt'),
        warn_unavailable=False,
    )
    for res in scan_results:
        for path in res.items:
            base = os.path.basename(path).lower()
            if (base == needle or os.path.splitext(base)[0] == stem) and model_dirs.is_path_volume_available(path, fresh=True):
                return path
    raise FileNotFoundError(f"Prompt enhancer LoRA {lora!r} was not found in LoRA directories")


def _clip_with_prompt_lora(clip, lora_path, strength=1.0):
    import comfy.sd
    from modules import model_dirs
    from modules_forge import lora_hooks

    model_dirs.ensure_file_volume_available(lora_path, label="LoRA", fresh=True)
    lora_sd = lora_hooks.load_lora_state_dict_cached(lora_path)
    _, patched = comfy.sd.load_lora_for_models(None, clip, lora_sd, 0.0, float(strength))
    return patched


def enhancer_options(max_length=512, seed=0, sampling='on', temperature=0.7, top_k=64, top_p=0.95, min_p=0.05, repetition_penalty=1.05, presence_penalty=0.0, **options):
    # the inputs of TextGenerateV2 with its defaults, the sampling mode flat as in the API
    mode = {'sampling_mode': sampling}
    if sampling == 'on':
        mode.update(temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p, repetition_penalty=repetition_penalty, presence_penalty=presence_penalty, seed=seed)
    return dict(options, max_length=max_length, sampling_mode=mode)


def enhance_prompt(prompt, sd_model=None, **args):
    import inspect
    import os
    import torch
    from modules import sd_models
    from modules_forge import family_hints, native_pipeline
    sd_model = sd_models.model_data.sd_model if sd_model is None else sd_model
    family = getattr(sd_model, 'family', None)
    name = prompt_recipe_name(family)
    if name is None:
        raise ValueError(f"{native_pipeline.label(family) if family is not None else 'The loaded model'} has no prompt enhancer")
    fn = native_pipeline.recipe(name)
    spec = family_hints.RECIPES.get(name, {})
    params = inspect.signature(fn).parameters
    objects = getattr(sd_model, 'forge_objects_original', None) or sd_model.forge_objects
    clip = objects.clip
    extra_args = dict(args)
    lora_arg = extra_args.pop('lora', 'auto' if 'lora_match' in spec else None) if ('lora' in extra_args or 'lora_match' in spec) else None
    lora_strength = extra_args.pop('lora_strength', 1.0) if ('lora_strength' in extra_args or lora_arg is not None) else 1.0
    if lora_arg is not None and float(lora_strength) != 0.0:
        lora_path = _resolve_prompt_lora(lora_arg, spec.get('lora_match'))
        if lora_path is not None:
            clip = _clip_with_prompt_lora(clip, lora_path, lora_strength)
            print(f"Prompt recipe {name}: applied LoRA {os.path.basename(lora_path)} (strength {float(lora_strength):g}) to cloned text encoder")
        elif spec.get('lora_match') and lora_arg in (None, 'auto'):
            print(f"Notice: prompt recipe {name}: no matching LoRA ({spec['lora_match']}) found in LoRA directories, running on the base text encoder")
    if 'sampling_mode' in params:
        options = enhancer_options(**extra_args)
    else:
        if 'reference_images' in extra_args:
            refs = extra_args.pop('reference_images') or []
            if 'images' in params and 'images' not in extra_args and refs:
                extra_args['images'] = {f'image_{i:03d}': native_pipeline.read_input(f'reference_images[{i}]', native_pipeline.picture, x) for i, x in enumerate(refs)}
        options = dict(extra_args)
        if 'seed' in params and 'seed' not in options:
            options['seed'] = 0
    with torch.inference_mode():
        result = native_pipeline.call(name, fn, clip, prompt, **options)
    text = result[0] if isinstance(result, tuple) else result
    if not text:
        return prompt
    mode = options.get('sampling_mode') or {}
    max_len = options.get('max_length') if options.get('max_length') is not None else params['max_length'].default
    seed_val = mode['seed'] if 'seed' in mode else options.get('seed')
    enhanced[text] = {'Prompt enhancer': f"seed {seed_val}, max length {max_len}" if seed_val is not None else f"no sampling, max length {max_len}", 'Original prompt': prompt}
    return text
