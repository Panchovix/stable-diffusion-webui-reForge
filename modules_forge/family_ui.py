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


def takes_references(family=None):
    from modules_forge import family_hints
    family = loaded_family() if family is None else family
    return family is not None and any(family_hints.RECIPES.get(name, {}).get('applies_to') in ('encode', 'cond') for name in family.recipes)


def set_reference_images(p, *images):
    p.reference_images = [image for image in images if image is not None] or None
