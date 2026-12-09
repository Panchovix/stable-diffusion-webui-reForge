import os
import types

import gradio as gr

from modules import shared
from modules_forge import media, recipe_ui, video_upscale

ROLES = {'audio_vae': 'sd_audio_vae', 'latent_upscaler': 'sd_latent_upscaler', 'clip_vision': 'sd_clip_vision', 'audio_encoder': 'sd_audio_encoder'}
INDEX_ROLES = {'audio_vae': 'vae', 'latent_upscaler': 'upscaler', 'clip_vision': 'clip_vision', 'audio_encoder': 'audio_encoder'}
CLIP_OPTIONS = ('CLIP_stop_at_last_layers', 'sdxl_clip_l_skip', 'emphasis', 'comma_padding_backtrack', 'pad_cond_uncond', 'pad_cond_uncond_v0')
SIZE_STEP = 8
VIDEO_KINDS = ('video', 'av')
VIDEO_MODES = ('Text', 'Image', 'First & last frame', 'References', 'Control', 'Camera', 'Voice', 'Animate')
VIDEO_MODE_FIELDS = (
    'first_frame', 'last_frame',
    'reference_images', 'reference_videos', 'reference_video_audios', 'reference_audios',
    'control_video', 'camera_pose',
    'pose_video', 'face_video', 'background_video', 'character_mask',
)
SECTIONS = ('family', 'dual_connector', 'references', 'enhancer', 'video', 'audio')
# the controls of the Video and Audio tabs, which take the kinds of family each makes
TAB_SECTIONS = {'video': ('family', 'video'), 'audio': ('family', 'audio', 'music', 'audio_recipes')}
TAB_KINDS = {'video': VIDEO_KINDS, 'audio': ('audio',)}
# the musical arguments of ACE-Step 1.5 that the Audio tab sets, the ones of the language model stay in the API
MUSIC_RECIPE = 'ace15_encode'
MUSIC_ARGS = ('bpm', 'timesignature', 'language', 'keyscale', 'generate_audio_codes')
AUDIO_RECIPES = ('sa_conditioning', 'ace_encode', 'ace_tonemap', 'minimax_music_encode', 'yue2_encode')
# seconds of the default video length, rounded up to the frames rule
VIDEO_SECONDS = 5
tabs = {}
parts = {}
clip_options = {}
watched = []
memo = types.SimpleNamespace(state=None)


def reset():
    tabs.clear()
    parts.clear()
    clip_options.clear()
    watched.clear()
    memo.state = None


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
    native family, and its model sampling when it is the loaded model."""
    from modules import sd_models
    model, family, sampling = loaded()
    current = getattr(model, 'sd_checkpoint_info', None)
    info = sd_models.checkpoint_aliases.get((override_settings or {}).get('sd_model_checkpoint') or shared.opts.sd_model_checkpoint)
    if info is None:
        return current, family, sampling
    if current is not None and getattr(info, 'filename', None) == getattr(current, 'filename', None):
        return info, family, sampling
    return info, checkpoint_family(info), None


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


def detect_variant(family, name):
    name = os.path.basename(name or '').lower()
    return next((key for key, spec in (family.variants or {}).items() if spec.get('match') and spec['match'] in name), 'None')


def family_defaults(family, variant):
    values = dict(family.defaults or {})
    values.update(((family.variants or {}).get(variant) or {}).get('defaults') or {})
    return values


def mu_default(family, variant):
    spec = (family.variants or {}).get(variant) or {}
    return spec.get('mu_by_resolution', (family.defaults or {}).get('mu_by_resolution'))


def extra_roles(family):
    return [role for role in ROLES if role in ((family.roles or {}) if family is not None else {})]


def dual_expert_spec(family, variant=None):
    if family is None:
        return None
    spec = dict(getattr(family, 'dual_expert', None) or {})
    v_spec = ((family.variants or {}).get(variant) or {}).get('dual_expert')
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
    from modules_forge import family_ui
    family, found = family_ui.loaded_family(), role_entries(role)
    preferred = (family.roles or {}).get(role) if family is not None else None
    if INDEX_ROLES[role] == 'vae' and preferred is not None:
        signature = {entry['path']: (entry.get('vae_branch'), family_ui.vae_input(entry['file'], entry['mtime'])) for entry in found}
        reference = next((signature[entry['path']] for entry in found if os.path.splitext(os.path.basename(entry['file']))[0] == preferred), None)
        found = [entry for entry in found if reference is None or signature[entry['path']] == reference]
    return ['Automatic'] + sorted({os.path.basename(entry['file']) for entry in found}, key=shared.natural_sort_key)


def native_lists(family):
    if family is None:
        return None, None
    from modules_forge import native_pipeline
    return native_pipeline.samplers(), native_pipeline.schedulers()


def sampler_choices(family):
    from modules import sd_samplers, sd_schedulers
    samplers, schedulers = native_lists(family)
    visible = [x.name for x in sd_samplers.visible_samplers()]
    labels = [x.label for x in sd_schedulers.schedulers]
    return [x for x in visible if samplers is None or x in samplers], [x for x in labels if schedulers is None or x in schedulers]


def preferred_sampler(family, choices):
    from modules import sd_schedulers
    from modules_forge import native_pipeline
    defaults = (family.defaults or {}) if family is not None else {}
    sampler = next((x for x in choices[0] if defaults.get('sampler') and native_pipeline.sampler_name(x) == defaults['sampler']), None)
    scheduler = next((x.label for x in sd_schedulers.schedulers if defaults.get('scheduler') and x.label in choices[1] and native_pipeline.scheduler_name(x.name) == defaults['scheduler']), None)
    return sampler, scheduler


def pick(value, choices, preferred, extra=(), keep=False):
    choices = [*extra, *choices]
    if keep or value in choices or not choices:
        return gr.update(choices=choices)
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


def create(elem_id, sections=SECTIONS, media_tab=False):
    """media_tab: the Video and Audio tabs, whose files keep their bytes (gr.File) as the API takes them, with the ranges of the API"""

    from modules.infotext_utils import PasteField
    from modules.ui_components import FormRow
    from modules_forge import family_hints, family_ui

    c = types.SimpleNamespace(accordion=None, variant=None, defaults=None, shift=None, mu_by_resolution=None,
                              low_noise_expert=None, expert_split=None, expert_boundary=None, low_noise_cfg=None,
                              dual_connector=None, dual_connector_strength=None, dual_connector_negative=None, dual_connector_neg_strength=None,
                              references=None, images=[], enhancer=None, enhance=None,
                              max_length=None, enhance_seed=None, video=None, frames=None, fps=None, duration=None, first_frame=None, last_frame=None, upscaler=None,
                              upscale_by=None, audio=None, audio_duration=None, lyrics=None, music=None, bpm=None, timesignature=None, language=None, keyscale=None,
                              generate_audio_codes=None, video_mode=None, video_mode_boxes={}, video_recipes=None, audio_recipes=None,
                              reference_images=None, reference_videos=None, reference_video_audios=None, reference_audios=None,
                              control_video=None, camera_pose=None, pose_video=None, face_video=None, background_video=None, character_mask=None)
    if 'family' in sections:
        with gr.Accordion('Family', open=True, visible=False, elem_id=elem_id('family')) as c.accordion:
            with FormRow():
                c.variant = gr.Dropdown(label='Variant', choices=['None'], value='None', visible=False, allow_custom_value=True, elem_id=elem_id('family_variant'))
                c.defaults = gr.Button('Family defaults', elem_id=elem_id('family_defaults'))
            with FormRow():
                c.shift = gr.Slider(label='Shift', minimum=0.0, maximum=100.0, step=0.01, value=0.0, visible=False, elem_id=elem_id('family_shift'))
                c.mu_by_resolution = gr.Checkbox(label='Mu by resolution', value=False, visible=False, elem_id=elem_id('family_mu_by_resolution'))
            with FormRow():
                c.low_noise_expert = gr.Dropdown(label='Low-noise expert', choices=['None'], value='None', visible=False, allow_custom_value=True, elem_id=elem_id('family_low_noise_expert'))
                c.expert_split = gr.Dropdown(label='Expert split', choices=['sigma', 'step'], value='sigma', visible=False, elem_id=elem_id('family_expert_split'))
            with FormRow():
                c.expert_boundary = gr.Slider(label='Expert boundary', minimum=0.0, maximum=1.0, step=0.005, value=0.875, visible=False, elem_id=elem_id('family_expert_boundary'))
                c.low_noise_cfg = gr.Slider(label='Low-noise CFG (0 = same as CFG)', minimum=0.0, maximum=30.0, step=0.1, value=0.0, visible=False, elem_id=elem_id('family_low_noise_cfg'))
            if 'dual_connector' in sections:
                with FormRow():
                    c.dual_connector = gr.Dropdown(label='Semantic connector', choices=['Off'], value='Off', visible=False, allow_custom_value=True, elem_id=elem_id('family_dual_connector'))
                    c.dual_connector_strength = gr.Slider(label='Connector strength', minimum=0.0, maximum=2.0, step=0.05, value=1.0, visible=False, elem_id=elem_id('family_dual_connector_strength'))
                with FormRow():
                    c.dual_connector_negative = gr.Checkbox(label='Connector on negative', value=False, visible=False, elem_id=elem_id('family_dual_connector_negative'))
                    c.dual_connector_neg_strength = gr.Slider(label='Negative connector strength', minimum=0.0, maximum=2.0, step=0.05, value=1.0, visible=False, elem_id=elem_id('family_dual_connector_neg_strength'))
    if 'references' in sections:
        with gr.Accordion('Reference images', open=True, visible=False, elem_id=elem_id('family_references')) as c.references:
            with FormRow():
                c.images = [gr.Image(label=f'Reference {i + 1}', type='pil', elem_id=elem_id(f'family_reference_{i + 1}')) for i in range(family_ui.REFERENCE_SLOTS)]
    if 'enhancer' in sections:
        with gr.Accordion('Prompt enhancer', open=True, visible=False, elem_id=elem_id('family_enhancer')) as c.enhancer:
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
                    c.first_frame = gr.Image(label='First frame', type='pil', elem_id=elem_id('family_first_frame'))
                    c.last_frame = gr.Image(label='Last frame', type='pil', elem_id=elem_id('family_last_frame'))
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
    fields = [
        (c.variant, 'Variant', 'variant'),
        (c.shift, lambda d: d.get('Shift', d.get('Mu')), 'shift'),
        (c.low_noise_expert, lambda d: d.get('Low-noise expert', 'None'), 'low_noise_expert'),
        (c.expert_split, lambda d: d.get('Expert split', 'sigma'), 'expert_split'),
        (c.expert_boundary, 'Expert boundary', 'expert_boundary'),
        (c.low_noise_cfg, lambda d: d.get('Low-noise CFG', 0.0), 'low_noise_cfg'),
        (c.dual_connector, lambda d: ('Automatic' if d['Anima connector'] == 'Semantic Connector v2' else d['Anima connector']) if 'Anima connector' in d else None, None),
        (c.dual_connector_strength, lambda d: float(d['Anima connector strength']) if 'Anima connector strength' in d else (1.0 if 'Anima connector' in d else None), None),
        (c.dual_connector_negative, lambda d: True if 'Anima negative connector' in d else (False if 'Anima connector' in d else None), None),
        (c.dual_connector_neg_strength, lambda d: float(d['Anima negative connector']) if 'Anima negative connector' in d else (1.0 if 'Anima connector' in d else None), None),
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
    if c.video_recipes is not None:
        c.paste_fields += c.video_recipes.paste_fields
    if c.audio_recipes is not None:
        c.paste_fields += c.audio_recipes.paste_fields
    named = [(name, getattr(c, name)) for name in (
        'variant', 'shift', 'mu_by_resolution', 'low_noise_expert', 'expert_split', 'expert_boundary', 'low_noise_cfg',
        'dual_connector', 'dual_connector_strength', 'dual_connector_negative', 'dual_connector_neg_strength',
        'frames', 'fps', 'video_mode',
        *VIDEO_MODE_FIELDS, 'upscaler', 'upscale_by', 'audio_duration', 'lyrics', *MUSIC_ARGS,
    )]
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


def setup_values(p, values, checkpoint=None, controls=None):
    """The values the Family script has, by name: a tab without some of the controls leaves those fields of p as they are.
    checkpoint: what effective gives for p, the loaded model when None."""

    from modules_forge import family_ui
    model = None
    if checkpoint is None:
        model, family, sampling = loaded()
        checkpoint = getattr(model, 'sd_checkpoint_info', None), family, sampling
    info, family, sampling = checkpoint
    if family is None:
        return
    variant = values.get('variant')
    chosen = variant if variant in (family.variants or {}) else detect_variant(family, getattr(info, 'filename', None))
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
    if 'images' in values and family_ui.takes_references(family, chosen):
        family_ui.set_reference_images(p, *values['images'])
    xyz_overrides = getattr(p, '_xyz_family_overrides', ())
    if 'variant' not in xyz_overrides and variant in (family.variants or {}):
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


def apply_defaults(variant, negative):
    model, family, sampling = loaded()
    if family is None:
        return [gr.update()] * 4
    values = family_defaults(family, variant)
    shift = values.get('shift', getattr(sampling, 'shift', None)) if shift_label(sampling) is not None else None
    return [
        gr.update(value=values['steps']) if 'steps' in values else gr.update(),
        gr.update(value=values['cfg']) if 'cfg' in values else gr.update(),
        gr.update(value=values['negative']) if values.get('negative') and not (negative or '').strip() else gr.update(),
        gr.update(value=shift) if shift is not None else gr.update(),
    ]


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


def bind(tabname, runner, width, height, cfg, negative, hr_sampler=None, hr_scheduler=None, prompt=None, kinds=None):
    sampler, seed = runner.script('Sampler'), runner.script('Seed')
    seed_extra = next(x for x in runner.inputs[seed.args_from:seed.args_to] if (x.elem_id or '').endswith('subseed_show'))
    bind_controls(tabname, runner.script('Family').family, width, height, sampler.sampler_name, sampler.scheduler, sampler.steps, cfg, negative,
                  seed_extra=seed_extra, hr_sampler=hr_sampler, hr_scheduler=hr_scheduler, prompt=prompt, kinds=kinds)


def bind_controls(tabname, controls, width, height, sampler, scheduler, steps, cfg, negative, seed_extra=None, hr_sampler=None, hr_scheduler=None, prompt=None, kinds=None):
    # kinds: the family kinds the tab is for, None for all of them
    from modules.call_queue import wrap_queued_call
    tab = types.SimpleNamespace(controls=controls, width=width, height=height, sampler=sampler, scheduler=scheduler, steps=steps, cfg=cfg, negative=negative, hr_sampler=hr_sampler, hr_scheduler=hr_scheduler, seed_extra=seed_extra, kinds=kinds)
    tabs[tabname] = tab
    watched.extend(x for x in (tab.sampler, tab.scheduler, hr_sampler, hr_scheduler, controls.variant, controls.video_mode) if x is not None)
    if tab.negative is not None and tab.negative not in watched:
        watched.append(tab.negative)
    if controls.defaults is not None:
        controls.defaults.click(fn=apply_defaults, inputs=[controls.variant, negative], outputs=[steps, cfg, negative, controls.shift], show_progress=False)
        controls.variant.change(fn=mu_visible, inputs=[controls.variant], outputs=[controls.mu_by_resolution], show_progress=False)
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


def mu_visible(variant):
    family = loaded()[1]
    return gr.update(visible=family is not None and mu_default(family, variant) is not None)


def references_visible(variant):
    from modules_forge import family_ui
    model, family, sampling = loaded()
    if family is not None and variant not in (family.variants or {}):
        variant = detect_variant(family, getattr(getattr(model, 'sd_checkpoint_info', None), 'filename', None))
    return gr.update(visible=family is not None and family_ui.takes_references(family, variant))


def model_parts(settings):
    from modules.ui_components import FormRow

    keys = [key for key in ROLES.values() if key not in settings.quicksettings_names]
    with gr.Accordion('Model parts', open=True, visible=False, elem_id='model_parts') as accordion:
        with FormRow():
            for key in keys:
                info = shared.opts.data_labels[key]
                parts[key] = gr.Dropdown(label=info.label, value=getattr(shared.opts, key), elem_id=f'model_parts_{key}', **info.component_args())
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
        found += [x for x in (c.accordion, c.references, c.enhancer, c.variant, c.defaults, c.shift, c.mu_by_resolution,
                                c.low_noise_expert, c.expert_split, c.expert_boundary, c.low_noise_cfg,
                                c.dual_connector, c.dual_connector_strength, c.dual_connector_negative, c.dual_connector_neg_strength,
                                tab.width, tab.height, tab.seed_extra, tab.sampler, tab.scheduler, tab.hr_sampler, tab.hr_scheduler,
                                getattr(tab, 'steps', None), getattr(tab, 'cfg', None), getattr(tab, 'negative', None)) if x is not None]
        found += [x for x in (c.video, c.frames, c.fps, c.duration, *_video_outputs(c, include_mode=True), c.audio, c.music, *recipe_ui.output_components(c.audio_recipes)) if x is not None]
    return found


def family_view(model, family, sampling):
    choices = sampler_choices(family)
    variants = list((family.variants or {}) if family is not None else {})
    return types.SimpleNamespace(family=family, choices=choices, preferred=preferred_sampler(family, choices), shift=shift_label(sampling) if family is not None else None,
                                 variants=variants, variant=detect_variant(family, model.sd_checkpoint_info.filename) if variants else 'None')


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


def refresh(previous, *values):
    from modules_forge import family_ui
    model, family, sampling = loaded()
    key = getattr(getattr(model, 'sd_checkpoint_info', None), 'title', None)
    fresh = previous != key
    current = dict(zip(watched, values))
    views = {True: family_view(model, family, sampling)}
    roles = extra_roles(family)
    out = {memo.state: key}
    if 'accordion' in parts:
        out[parts['accordion']] = gr.update(visible=bool(roles))
    for role, option in ROLES.items():
        if option in parts:
            out[parts[option]] = gr.update(visible=role in roles, choices=role_items(role), value=getattr(shared.opts, option))
    for key, component in clip_options.items():
        out[component] = clip_option(key, family)

    def put(component, update):
        if component is not None:
            out[component] = update

    for tab in tabs.values():
        # a tab for other kinds sees no family
        shown = tab.kinds is None or (family is not None and family.kind in tab.kinds)
        if shown not in views:
            views[shown] = family_view(model, None, None)
        v, c = views[shown], tab.controls
        chosen_variant = current.get(c.variant) if (not fresh and c.variant in current) else v.variant
        if v.family is None or chosen_variant not in (v.family.variants or {}):
            chosen_variant = v.variant
        dual = dual_expert_spec(v.family, chosen_variant)
        conn_visible, conn_choices, conn_default = _dual_connector_state(model, v.family)
        auto_apply = bool(getattr(shared.opts, 'family_auto_apply_defaults', False)) and fresh and previous is not None and v.family is not None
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
        put(c.accordion, gr.update(visible=v.family is not None and bool(v.variants or v.shift or dual or conn_visible), label=label(v.family) if v.family is not None else 'Family'))
        # the Variant list keeps its value while the checkpoint stays, references_visible follows it then
        put(c.references, gr.update(visible=v.family is not None and family_ui.takes_references(v.family, v.variant)) if fresh else gr.update())
        put(c.enhancer, gr.update(visible=v.family is not None and family_ui.has_enhancer(v.family)))
        put(c.variant, gr.update(visible=bool(v.variants), choices=['None', *v.variants], **({'value': v.variant} if fresh else {})))
        put(c.defaults, gr.update(visible=v.family is not None))
        shift_val = defaults['shift'] if (auto_apply and 'shift' in defaults) else (sampling.shift if v.shift is not None else None)
        put(c.shift, gr.update(visible=v.shift is not None, label=v.shift or 'Shift', **({'value': shift_val} if fresh and v.shift is not None else {})))
        mu = mu_default(v.family, v.variant) if v.family is not None else None
        put(c.mu_by_resolution, gr.update(visible=mu is not None, **({'value': bool(mu)} if fresh and mu is not None else {})))
        expert_choices = dual_expert_items(v.family, chosen_variant, getattr(getattr(model, 'sd_checkpoint_info', None), 'filename', None)) if dual is not None else ['None']
        put(c.low_noise_expert, gr.update(visible=dual is not None, choices=expert_choices, **({'value': 'None'} if fresh else {})))
        put(c.expert_split, gr.update(visible=dual is not None, **({'value': 'sigma'} if fresh else {})))
        put(c.expert_boundary, gr.update(visible=dual is not None, **({'value': float(dual['boundary'])} if fresh and dual is not None and 'boundary' in dual else {})))
        put(c.low_noise_cfg, gr.update(visible=dual is not None, **({'value': 0.0} if fresh else {})))
        put(c.dual_connector, gr.update(visible=conn_visible, choices=conn_choices, **({'value': conn_default} if fresh else {})))
        put(c.dual_connector_strength, gr.update(visible=conn_visible, **({'value': 1.0} if fresh else {})))
        put(c.dual_connector_negative, gr.update(visible=conn_visible, **({'value': False} if fresh else {})))
        put(c.dual_connector_neg_strength, gr.update(visible=conn_visible, **({'value': 1.0} if fresh else {})))
        step = v.family.size_multiple if v.family is not None and v.family.size_multiple else SIZE_STEP
        audio = v.family is not None and v.family.kind == 'audio'
        # an audio family takes no size: the gallery shows a waveform image of a fixed size
        size = gr.update(step=step, visible=not audio)
        put(tab.width, size)
        put(tab.height, size)
        put(c.audio, gr.update(visible=audio))
        put(c.music, gr.update(visible=audio and MUSIC_RECIPE in v.family.recipes))
        if c.audio_recipes is not None:
            out.update(recipe_ui.refresh_updates(c.audio_recipes, v.family if audio else None, chosen_variant, fresh=fresh))
        put(tab.seed_extra, gr.update(visible=True) if v.family is None else gr.update(visible=False, value=False))
        video = c.video is not None and v.family is not None and v.family.kind in VIDEO_KINDS
        put(c.video, gr.update(visible=video))
        for component in (c.frames, c.fps, c.duration):
            put(component, gr.update())
        if video:
            # every update of a gr.Number sends its step, 1 when it is not given
            rule, frames, rate = video_defaults(v.family)
            out[c.frames] = gr.update(minimum=1, step=rule['step'], label=f"Frames ({rule['step']}k+{rule['offset']})", **({'value': frames} if fresh else {}))
        if video and fresh:
            out[c.fps] = gr.update(value=rate)
            out[c.duration] = gr.update(value=f'<p>{frames / rate:.2f} s</p>')
        if c.video_mode is not None:
            chosen_mode = current.get(c.video_mode) if not fresh else None
            out.update(_video_mode_updates(c, v.family if video else None, chosen_variant, mode=chosen_mode, fresh=fresh))
        keep = v.family is None
        put(tab.sampler, pick(current.get(tab.sampler), v.choices[0], v.preferred[0], keep=keep))
        put(tab.scheduler, pick(current.get(tab.scheduler), v.choices[1], v.preferred[1], keep=keep))
        put(tab.hr_sampler, pick(current.get(tab.hr_sampler), v.choices[0], None, ['Use same sampler'], keep) if tab.hr_sampler is not None else None)
        put(tab.hr_scheduler, pick(current.get(tab.hr_scheduler), v.choices[1], None, ['Use same scheduler'], keep) if tab.hr_scheduler is not None else None)
    return out


def role_known(role, value):
    names = {name for entry in role_entries(role) for name in (os.path.basename(entry['file']), os.path.splitext(os.path.basename(entry['file']))[0])}
    return value in names


def role_error(settings):
    from modules import sd_models, sd_text_encoder, sd_vae
    from modules_forge import family_ui, model_index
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
    return None


def variant_error(variant, info, family):
    variants = list((family.variants or {}) if family is not None else {})
    if variant in variants:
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
