import inspect
import os

import gradio as gr

from modules import errors, shared
from modules.paths_internal import script_path


_GRADIO4_CLASSIC_THEME_OVERRIDES = {
    "primary_200": "#fed7aa",
    "slider_color": "#2563eb",
    "slider_color_dark": "#2563eb",
    "checkbox_background_color_selected": "*secondary_600",
    "checkbox_background_color_selected_dark": "*secondary_600",
    "checkbox_border_color_selected": "*secondary_600",
    "checkbox_border_color_selected_dark": "*secondary_600",
    "checkbox_border_color_focus": "*secondary_500",
    "checkbox_border_color_focus_dark": "*secondary_500",
    "checkbox_label_background_fill": "linear-gradient(to top, *neutral_50, white)",
    "checkbox_label_background_fill_dark": "linear-gradient(to top, *neutral_900, *neutral_800)",
    "checkbox_label_background_fill_hover": "linear-gradient(to top, *neutral_100, white)",
    "checkbox_label_background_fill_hover_dark": "linear-gradient(to top, *neutral_900, *neutral_800)",
    "checkbox_label_shadow": "*shadow_drop",
    "block_radius": "*radius_lg",
    "container_radius": "*radius_lg",
    "embed_radius": "*radius_lg",
    "input_radius": "*radius_lg",
    "table_radius": "*radius_lg",
    "block_label_radius": "calc(*radius_lg - 1px) 0 calc(*radius_lg - 1px) 0",
    "block_label_right_radius": "0 calc(*radius_lg - 1px) 0 calc(*radius_lg - 1px)",
    "button_border_width": "*input_border_width",
    "button_large_radius": "*radius_lg",
    "button_small_radius": "*radius_lg",
    "button_small_padding": "*spacing_sm calc(2 * *spacing_sm)",
    "button_small_text_size": "*text_md",
    "button_primary_background_fill": "linear-gradient(to bottom right, *primary_100, *primary_300)",
    "button_primary_background_fill_dark": "linear-gradient(to bottom right, *primary_500, *primary_600)",
    "button_primary_background_fill_hover": "linear-gradient(to bottom right, *primary_100, *primary_200)",
    "button_primary_background_fill_hover_dark": "linear-gradient(to bottom right, *primary_500, *primary_500)",
    "button_primary_border_color": "*primary_200",
    "button_primary_border_color_dark": "*primary_500",
    "button_primary_border_color_hover": "*button_primary_border_color",
    "button_primary_border_color_hover_dark": "*button_primary_border_color",
    "button_primary_text_color": "*primary_600",
    "button_secondary_background_fill": "linear-gradient(to bottom right, *neutral_100, *neutral_200)",
    "button_secondary_background_fill_dark": "linear-gradient(to bottom right, *neutral_600, *neutral_700)",
    "button_secondary_background_fill_hover": "linear-gradient(to bottom right, *neutral_100, *neutral_100)",
    "button_secondary_background_fill_hover_dark": "linear-gradient(to bottom right, *neutral_600, *neutral_600)",
    "button_secondary_border_color_hover": "*button_secondary_border_color",
    "button_secondary_border_color_hover_dark": "*button_secondary_border_color",
    "button_secondary_text_color": "*neutral_700",
    "button_cancel_background_fill": "linear-gradient(to bottom right, #fee2e2, #fecaca)",
    "button_cancel_background_fill_dark": "linear-gradient(to bottom right, #dc2626, #b91c1c)",
    "button_cancel_background_fill_hover": "linear-gradient(to bottom right, #fee2e2, #fee2e2)",
    "button_cancel_background_fill_hover_dark": "linear-gradient(to bottom right, #dc2626, #dc2626)",
    "button_cancel_border_color": "#fecaca",
    "button_cancel_border_color_dark": "#dc2626",
    "button_cancel_text_color": "#dc2626",
    "input_shadow": "0 0 0 *shadow_spread transparent, *shadow_inset",
}


def _build_classic_default_theme(default_theme_args):
    theme = gr.themes.Default(neutral_hue=gr.themes.colors.gray, **default_theme_args)
    allowed = inspect.signature(theme.set).parameters
    return theme.set(**{k: v for k, v in _GRADIO4_CLASSIC_THEME_OVERRIDES.items() if k in allowed})


# https://huggingface.co/datasets/freddyaboulton/gradio-theme-subdomains/resolve/main/subdomains.json
gradio_hf_hub_themes = [
    "gradio/base",
    "gradio/glass",
    "gradio/monochrome",
    "gradio/seafoam",
    "gradio/soft",
    "gradio/dracula_test",
    "abidlabs/dracula_test",
    "abidlabs/Lime",
    "abidlabs/pakistan",
    "Ama434/neutral-barlow",
    "dawood/microsoft_windows",
    "finlaymacklon/smooth_slate",
    "Franklisi/darkmode",
    "freddyaboulton/dracula_revamped",
    "freddyaboulton/test-blue",
    "gstaff/xkcd",
    "Insuz/Mocha",
    "Insuz/SimpleIndigo",
    "JohnSmith9982/small_and_pretty",
    "nota-ai/theme",
    "nuttea/Softblue",
    "ParityError/Anime",
    "reilnuud/polite",
    "remilia/Ghostly",
    "rottenlittlecreature/Moon_Goblin",
    "step-3-profit/Midnight-Deep",
    "Taithrah/Minimal",
    "ysharma/huggingface",
    "ysharma/steampunk",
    "NoCrypt/miku"
]


def reload_gradio_theme(theme_name=None):
    if not theme_name:
        theme_name = shared.opts.gradio_theme

    default_theme_args = dict(
        font=["Source Sans Pro", 'ui-sans-serif', 'system-ui', 'sans-serif'],
        font_mono=['IBM Plex Mono', 'ui-monospace', 'Consolas', 'monospace'],
    )

    if theme_name == "Default":
        shared.gradio_theme = _build_classic_default_theme(default_theme_args)
    elif theme_name == "Gradio 6 Default":
        shared.gradio_theme = gr.themes.Default(**default_theme_args)
    else:
        try:
            theme_cache_dir = os.path.join(script_path, 'tmp', 'gradio_themes')
            theme_cache_path = os.path.join(theme_cache_dir, f'{theme_name.replace("/", "_")}.json')
            if shared.opts.gradio_themes_cache and os.path.exists(theme_cache_path):
                shared.gradio_theme = gr.themes.ThemeClass.load(theme_cache_path)
            else:
                os.makedirs(theme_cache_dir, exist_ok=True)
                shared.gradio_theme = gr.themes.ThemeClass.from_hub(theme_name)
                shared.gradio_theme.dump(theme_cache_path)
        except Exception as e:
            errors.display(e, "changing gradio theme")
            shared.gradio_theme = _build_classic_default_theme(default_theme_args)

    # append additional values gradio_theme
    shared.gradio_theme.sd_webui_modal_lightbox_toolbar_opacity = shared.opts.sd_webui_modal_lightbox_toolbar_opacity
    shared.gradio_theme.sd_webui_modal_lightbox_icon_opacity = shared.opts.sd_webui_modal_lightbox_icon_opacity

def resolve_var(name: str, gradio_theme=None, history=None):
    """
    Attempt to resolve a theme variable name to its value
    Parameters:
        name (str): The name of the theme variable
            ie "background_fill_primary", "background_fill_primary_dark"
            spaces and asterisk (*) prefix is removed from name before lookup
        gradio_theme (gradio.themes.ThemeClass): The theme object to resolve the variable from
            blank to use the webui default shared.gradio_theme
        history (list): A list of previously resolved variables to prevent circular references
            for regular use leave blank
    Returns:
        str: The resolved value
    Error handling:
        return either #000000 or #ffffff depending on initial name ending with "_dark"
    """
    try:
        if history is None:
            history = []
        if gradio_theme is None:
            gradio_theme = shared.gradio_theme

        name = name.strip()
        name = name[1:] if name.startswith("*") else name

        if name in history:
            raise ValueError(f'Circular references: name "{name}" in {history}')

        if value := getattr(gradio_theme, name, None):
            return resolve_var(value, gradio_theme, history + [name])
        else:
            return name

    except Exception:
        name = history[0] if history else name
        errors.report(f'resolve_color({name})', exc_info=True)
        return '#000000' if name.endswith("_dark") else '#ffffff'