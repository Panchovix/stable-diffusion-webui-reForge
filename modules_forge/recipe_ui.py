import dataclasses
import inspect
import types

import gradio as gr

# Parameters whose signature default is None that represent optional scalar inputs rather than tensor/object slots.
OPTIONAL_SCALARS = {
    ('yue2_encode', 'cfg_scale'): float,
}


@dataclasses.dataclass(frozen=True)
class FieldSpec:
    name: str
    label: str
    scalar_type: type
    default: object
    choices: tuple | None = None


def _label(name):
    text = name.replace('_', ' ').strip()
    return text[:1].upper() + text[1:] if text else name


def excluded_params(name, function=None, spec=None):
    """Return parameter names injected by native_pipeline for recipe `name`."""
    from modules_forge import family_hints, native_pipeline

    spec = family_hints.RECIPES.get(name, {}) if spec is None else spec
    function = native_pipeline.recipe(name) if function is None else function
    if function is None:
        return set()
    params = list(inspect.signature(function).parameters)
    applies_to = spec.get('applies_to')
    excluded = set()
    if applies_to == 'unet':
        excluded.update(params[:1])
    elif applies_to == 'conditioning':
        excluded.update(params[:2])
        if 'frame_rate' in params:
            excluded.add('frame_rate')
        if 'duration' in spec:
            excluded.add(spec['duration'])
    elif applies_to == 'audio_encode':
        excluded.update(params[:2])
        for key in ('lyrics', 'seed', 'duration'):
            if key in params:
                excluded.add(key)
    elif applies_to == 'video_cond':
        excluded.update(params[:2])
        for key in ('vae', 'width', 'height', 'length', 'batch_size', 'audio_encoder'):
            if key in params:
                excluded.add(key)
        excluded.update((spec.get('inputs') or {}).values())
    elif applies_to == 'audio_latent':
        for key in ('seconds', 'batch_size'):
            if key in params:
                excluded.add(key)
    elif applies_to == 'sigmas':
        for key in ('steps', 'width', 'height', 'latent', 'sigmas'):
            if key in params:
                excluded.add(key)
    elif applies_to == 'post_decode':
        excluded.update(params[:1])
        for key in ('reference', 'mask'):
            if key in params:
                excluded.add(key)
    elif applies_to == 'prompt':
        excluded.update(params[:2])
        for key in ('images', 'width', 'height'):
            if key in params:
                excluded.add(key)
    elif applies_to in ('encode', 'cond', 'video', 'image', 'frame', 'guide'):
        excluded.update(params[:1])
        for key in ('vae', 'prompt', 'width', 'height', 'length', 'latent', 'image'):
            if key in params:
                excluded.add(key)
        excluded.update((spec.get('inputs') or {}).values())
    return excluded


def _hint_param_defaults(name):
    from modules_forge import family_hints

    out = {}
    spec_defs = (family_hints.RECIPES.get(name) or {}).get('defaults')
    if isinstance(spec_defs, dict):
        for k, v in spec_defs.items():
            if isinstance(v, (bool, int, float, str)):
                out[k] = v
    for hint in family_hints.HINTS.values():
        raw = ((hint.get('defaults') or {}).get('recipes') or {}).get(name)
        if isinstance(raw, dict):
            for k, v in raw.items():
                if isinstance(v, (bool, int, float, str)):
                    out.setdefault(k, v)
    return out


def recipe_fields(name, exclude=()):
    """Derive scalar UI FieldSpec descriptors for recipe `name` from its signature and RECIPES metadata."""
    from modules_forge import family_hints, native_pipeline

    spec = family_hints.RECIPES.get(name, {})
    function = native_pipeline.recipe(name)
    if function is None:
        return []
    skip = excluded_params(name, function, spec) | set(exclude)
    choices_map = spec.get('choices') or {}
    hint_defaults = _hint_param_defaults(name)
    out = []
    for param_name, param in inspect.signature(function).parameters.items():
        if param_name in skip:
            continue
        choices = choices_map.get(param_name)
        default = hint_defaults[param_name] if (param.default is inspect.Parameter.empty and param_name in hint_defaults) else param.default
        if default is inspect.Parameter.empty:
            continue
        if default is None and choices is None:
            scalar_type = param.annotation if param.annotation in (bool, int, float, str) else OPTIONAL_SCALARS.get((name, param_name))
            if scalar_type is None:
                continue
        elif choices is not None:
            scalar_type = bool if (isinstance(default, bool) or set(choices) <= {False, True}) else (type(choices[0]) if default is None and choices else type(default))
        else:
            if not isinstance(default, (bool, int, float, str)):
                continue
            scalar_type = type(default)
        out.append(FieldSpec(
            name=param_name,
            label=_label(param_name),
            scalar_type=scalar_type,
            default=default,
            choices=tuple(choices) if choices is not None else None,
        ))
    return out


def normalize_args(name, raw):
    """Normalize a raw recipe argument value (None/bool/scalar/dict) into None or a dict of arguments."""
    from modules_forge import family_hints

    if raw is None or raw is False:
        return None
    if raw is True:
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    key = (family_hints.RECIPES.get(name) or {}).get('value')
    if key is None:
        raise ValueError(f'recipe {name}: takes true, null or a dictionary of arguments, not {raw!r}')
    return {key: raw}


def recipe_defaults(name, family=None, variant=None):
    """Return (default_enabled, default_args_dict) for recipe `name` under `(family, variant)`."""
    from modules_forge import family_controls, family_hints

    spec = family_hints.RECIPES.get(name, {})
    required = bool(spec.get('required'))
    defaults = {field.name: field.default for field in recipe_fields(name)}
    if family is None:
        return required, defaults
    fam_recipes = dict(family_controls.family_defaults(family, variant).get('recipes') or {})
    needs = ((family.variants or {}).get(variant) or {}).get('recipe')
    if needs is not None:
        kind = family_hints.RECIPES[needs]['applies_to']
        fam_recipes = {k: v for k, v in fam_recipes.items() if family_hints.RECIPES.get(k, {}).get('applies_to') != kind}
        fam_recipes[needs] = {}
    raw = fam_recipes.get(name)
    default_enabled = required or (name in fam_recipes and raw is not None)
    if raw not in (None, False, True):
        defaults.update(normalize_args(name, raw) or {})
    return default_enabled, defaults


def _widget(field, component_id):
    if field.choices is not None and field.scalar_type is bool:
        return gr.Checkbox(label=field.label, value=bool(field.default), elem_id=component_id)
    if field.choices is not None:
        return gr.Dropdown(label=field.label, choices=list(field.choices), value=field.default, elem_id=component_id)
    if field.scalar_type is bool:
        return gr.Checkbox(label=field.label, value=bool(field.default), elem_id=component_id)
    if field.scalar_type is int:
        return gr.Number(label=field.label, value=field.default, precision=0, elem_id=component_id)
    if field.scalar_type is float:
        label = f'{field.label} (auto if blank)' if field.default is None else field.label
        return gr.Number(label=label, value=field.default, step=0.01, elem_id=component_id)
    return gr.Textbox(label=field.label, value=field.default, lines=3 if field.name in ('abc', 'plan') else 1, elem_id=component_id)


def _arg_paste_reader(recipe_name, field):
    def read(params):
        from modules_forge import native_pipeline

        found = native_pipeline.pasted_recipes(params)
        if recipe_name not in found:
            return None
        raw = found[recipe_name].get(field.name, field.default)
        if field.default is None:
            val = None if raw in (None, '') else field.scalar_type(raw)
            return gr.update(value=val)
        return field.default if raw is None else raw
    return read


def _pasted_family(params):
    from modules import sd_models
    from modules_forge import family_controls, family_hints

    fam_cls = params.get('Family')
    if fam_cls and fam_cls in family_hints.HINTS:
        return family_hints.HINTS[fam_cls].get('recipes') or ()
    for key in ('Model hash', 'Model'):
        alias = params.get(key)
        if alias and alias in sd_models.checkpoint_aliases:
            fam = family_controls.checkpoint_family(sd_models.checkpoint_aliases[alias])
            if fam is not None:
                return fam.recipes
    if 'Text route' in params or any(spec.get('infotext') in params for spec in family_hints.RECIPES.values() if spec.get('infotext')):
        fam = family_controls.loaded()[1]
        if fam is not None:
            return fam.recipes
    return ()


def _enable_paste_reader(recipe_name, infotext_key):
    def read(params):
        from modules_forge import native_pipeline

        found = native_pipeline.pasted_recipes(params)
        if recipe_name in found:
            return True
        if recipe_name in _pasted_family(params):
            return False
        if infotext_key and params.get(infotext_key) in ('None', 'False', 'false', ''):
            return False
        return None
    return read


def input_key(recipe_name, arg_name):
    return f'recipe:{recipe_name}:{arg_name}'


def enable_key(recipe_name):
    return f'recipe:{recipe_name}:__enable__'


def build_panel(elem_id, names, *, toggle=True, accordion=True, visible=False, exclude=()):
    """Create Gradio controls, paste fields, and input mappings for the given recipe names."""
    from modules.infotext_utils import PasteField
    from modules_forge import family_hints

    panels = {}
    all_inputs = []
    all_names = []
    paste_fields = []

    for name in names:
        spec = family_hints.RECIPES.get(name, {})
        fields = recipe_fields(name, exclude=exclude)
        if not fields and (not toggle or spec.get('required')):
            continue
        pretty = _label(name)
        title = f"{spec['infotext']}: {name}" if accordion and 'infotext' in spec else pretty
        container_id = elem_id(f'family_{name}')
        ctx = gr.Accordion(title, open=True, visible=visible, elem_id=container_id) if accordion else gr.Group(visible=visible, elem_id=container_id)
        field_map = {}
        panel_inputs = []
        panel_names = []
        enable_comp = None
        with ctx as container:
            if toggle and not spec.get('required'):
                enable_comp = gr.Checkbox(label=f'Enable {pretty}', value=True, elem_id=elem_id(f'family_{name}_enable'))
                enable_comp.do_not_save_to_config = True
                key = enable_key(name)
                panel_inputs.append(enable_comp)
                panel_names.append(key)
                paste_fields.append(PasteField(enable_comp, _enable_paste_reader(name, spec.get('infotext')), api=None))
            for field in fields:
                comp = _widget(field, elem_id(f'family_{name}_{field.name}'))
                comp.do_not_save_to_config = True
                field_map[field.name] = (field, comp)
                key = input_key(name, field.name)
                panel_inputs.append(comp)
                panel_names.append(key)
                paste_fields.append(PasteField(comp, _arg_paste_reader(name, field), api=None))
        panels[name] = types.SimpleNamespace(
            name=name,
            container=container,
            enable=enable_comp,
            fields=field_map,
            inputs=panel_inputs,
            names=panel_names,
        )
        all_inputs.extend(panel_inputs)
        all_names.extend(panel_names)

    return types.SimpleNamespace(panels=panels, inputs=all_inputs, names=all_names, paste_fields=paste_fields)


def _coerce(field, raw):
    if raw in (None, ''):
        return None if field.default is None else field.default
    if field.choices is not None:
        return bool(raw) if field.scalar_type is bool else raw
    if field.scalar_type is bool:
        return bool(raw)
    if field.scalar_type is int:
        return int(raw)
    if field.scalar_type is float:
        return float(raw)
    return str(raw)


def extract(group, values, family=None, variant=None, only=None):
    """Build a p.recipes dict containing only entries that differ from `(family, variant)` defaults."""
    if group is None:
        return {}
    out = {}
    for name, panel in group.panels.items():
        if only is not None and name not in only:
            continue
        if family is not None and name not in family.recipes:
            continue
        default_enabled, default_args = recipe_defaults(name, family, variant)
        changed = {}
        for arg_name, (field, _) in panel.fields.items():
            key = input_key(name, arg_name)
            if key not in values:
                continue
            val = _coerce(field, values[key])
            if val != default_args[arg_name]:
                changed[arg_name] = val
        if panel.enable is not None:
            key = enable_key(name)
            enabled = bool(values.get(key, default_enabled))
            if not enabled:
                if default_enabled:
                    out[name] = None
            elif changed:
                out[name] = changed
            elif not default_enabled:
                out[name] = True
        elif changed:
            out[name] = changed
    return out


def refresh_updates(group, family, variant, *, visible_names=None, fresh=True):
    """Return Gradio component updates for `group` visibility and (when `fresh`) default values."""
    out = {}
    if group is None:
        return out
    for name, panel in group.panels.items():
        shown = family is not None and name in family.recipes and (visible_names is None or name in visible_names)
        out[panel.container] = gr.update(visible=shown)
        if not fresh or not shown:
            continue
        default_enabled, default_args = recipe_defaults(name, family, variant)
        if panel.enable is not None:
            out[panel.enable] = gr.update(value=default_enabled)
        for arg_name, (_, comp) in panel.fields.items():
            out[comp] = gr.update(value=default_args[arg_name])
    return out


def output_components(group):
    """Return all components in `group` that can receive updates from refresh / mode switches."""
    if group is None:
        return []
    out = []
    for panel in group.panels.values():
        out.append(panel.container)
        if panel.enable is not None:
            out.append(panel.enable)
        out.extend(comp for _, comp in panel.fields.values())
    return out
