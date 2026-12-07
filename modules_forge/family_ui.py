import functools
import json
import os
import struct

from modules import shared
from modules_forge import model_index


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


@functools.cache
def latent_input(path, mtime):
    if not path.lower().endswith(('.safetensors', '.sft')):
        return None
    with open(path, 'rb', buffering=0) as f:
        size = struct.unpack('<Q', model_index.read_exact(f, 8))[0]
        header = json.loads(model_index.read_exact(f, size))
    keys = sorted((key for key in header if key.endswith(('decoder.conv_in.weight', 'decoder.conv1.weight'))), key=len)
    shape = header[keys[0]]['shape'] if keys else None
    return (shape[1], len(shape)) if shape and len(shape) > 2 else None


def vae_input(path, mtime=None):
    return model_index.attempt(latent_input, path, os.stat(path).st_mtime_ns if mtime is None else mtime)


def vae_fits(path, model):
    found = vae_input(path)
    if found is None or found == (model.latent_channels, 4):
        return True
    print(f"Notice: sd_vae {os.path.basename(path)} makes latents with {found[0]} channels in {found[1] - 2} dimensions, but {model.sd_checkpoint_info.title} uses {model.latent_channels} channels in 2 dimensions. Using the checkpoint VAE instead, the setting keeps its value")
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


def text_encoder_items():
    from modules import sd_text_encoder
    family, loaded = loaded_family(), sd_text_encoder.current_text_encoder_option
    if family is None:
        return None
    models = {entry['path']: entry.get('te_model') for entry in entries('text_encoder')}
    found = [(option, models.get(os.path.realpath(option.te_info.filename))) for option in sd_text_encoder.text_encoder_options if getattr(option, 'te_info', None)]
    reference = next((model for option, model in found if option is loaded), None)
    return ['Automatic'] + list(dict.fromkeys(option.label for option, model in found if model is not None and reference in (None, model)))


def vae_items():
    family = loaded_family()
    if family is None:
        return None
    found = entries('vae')
    signature = {entry['path']: (entry.get('vae_branch'), vae_input(entry['file'], entry['mtime'])) for entry in found}
    preferred = next((entry['path'] for entry in found if os.path.splitext(os.path.basename(entry['file']))[0] == (family.roles or {}).get('vae')), None)
    names = {os.path.basename(entry['file']) for entry in found if preferred is None or signature[entry['path']] == signature[preferred]}
    return ['Automatic'] + sorted(names, key=shared.natural_sort_key)


def role_choices(keys):
    import gradio as gr
    return [gr.update(choices=shared.opts.data_labels[key].component_args()['choices']) for key in keys]


REFERENCE_SLOTS = 3
EXCLUDED_VIDEO_COND = frozenset({'wan_dancer'})
VIDEO_COND_MODES = {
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


def has_enhancer(family=None):
    from modules_forge import family_hints
    family = loaded_family() if family is None else family
    return family is not None and any(family_hints.RECIPES.get(name, {}).get('applies_to') == 'prompt' for name in family.recipes)


def enhancer_options(max_length=512, seed=0, sampling='on', temperature=0.7, top_k=64, top_p=0.95, min_p=0.05, repetition_penalty=1.05, presence_penalty=0.0, **options):
    # the inputs of TextGenerateV2 with its defaults, the sampling mode flat as in the API
    mode = {'sampling_mode': sampling}
    if sampling == 'on':
        mode.update(temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p, repetition_penalty=repetition_penalty, presence_penalty=presence_penalty, seed=seed)
    return dict(options, max_length=max_length, sampling_mode=mode)


def enhance_prompt(prompt, sd_model=None, **args):
    import torch
    from modules import sd_models
    from modules_forge import family_hints, native_pipeline
    sd_model = sd_models.model_data.sd_model if sd_model is None else sd_model
    family = getattr(sd_model, 'family', None)
    name = next((x for x in getattr(family, 'recipes', ()) if family_hints.RECIPES.get(x, {}).get('applies_to') == 'prompt'), None)
    if name is None:
        raise ValueError(f"{native_pipeline.label(family) if family is not None else 'The loaded model'} has no prompt enhancer")
    options = enhancer_options(**args)
    objects = getattr(sd_model, 'forge_objects_original', None) or sd_model.forge_objects
    with torch.inference_mode():
        text, _ = native_pipeline.call(name, native_pipeline.recipe(name), objects.clip, prompt, **options)
    if not text:
        return prompt
    mode = options['sampling_mode']
    enhanced[text] = {'Prompt enhancer': f"seed {mode['seed']}, max length {options['max_length']}" if 'seed' in mode else f"no sampling, max length {options['max_length']}", 'Original prompt': prompt}
    return text
