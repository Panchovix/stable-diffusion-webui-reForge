import os
import gradio as gr
from gradio.routes import API_PREFIX

from modules import localization, shared, scripts, util
from modules.paths import script_path, data_path


_FILE_PREFIX = f"{API_PREFIX.strip('/')}/file=" if API_PREFIX.strip("/") else "file="


def webpath(fn):
    return f'{_FILE_PREFIX}{util.truncate_path(fn)}?{os.path.getmtime(fn)}'


def javascript_html():
    # Ensure localization is in `window` before scripts
    head = f'<script type="text/javascript">{localization.localization_js(shared.opts.localization)}</script>\n'

    script_js = os.path.join(script_path, "script.js")
    head += f'<script type="text/javascript" src="{webpath(script_js)}"></script>\n'

    for script in scripts.list_scripts("javascript", ".js"):
        head += f'<script type="text/javascript" src="{webpath(script.path)}"></script>\n'

    for script in scripts.list_scripts("javascript", ".mjs"):
        head += f'<script type="module" src="{webpath(script.path)}"></script>\n'

    if shared.cmd_opts.theme:
        import json

        head += f'<script type="text/javascript">set_theme({json.dumps(shared.cmd_opts.theme)});</script>\n'

    return head


def css_html():
    head = ""

    def stylesheet(fn):
        return f'<link rel="stylesheet" property="stylesheet" href="{webpath(fn)}">'

    for cssfile in scripts.list_files_with_name("style.css"):
        head += stylesheet(cssfile)

    user_css = os.path.join(data_path, "user.css")
    if os.path.exists(user_css):
        head += stylesheet(user_css)

    from modules.shared_gradio_themes import resolve_var
    light = resolve_var('background_fill_primary')
    dark = resolve_var('background_fill_primary_dark')
    head += f'<style>html {{ background-color: {light}; }} @media (prefers-color-scheme: dark) {{ html {{background-color:  {dark}; }} }}</style>'

    return head


_SHARE_TEMPLATE_NAME = "frontend/share.html"
_INDEX_TEMPLATE_NAME = "frontend/index.html"


def _rewrite_share_template_args(args, kwargs):
    """Redirect Gradio's share.html (S3 CDN bundle) to local index.html so patched ./assets/* load under --share."""
    if kwargs.get("name") == _SHARE_TEMPLATE_NAME:
        kwargs = dict(kwargs)
        kwargs["name"] = _INDEX_TEMPLATE_NAME
        return args, kwargs
    if len(args) >= 1 and args[0] == _SHARE_TEMPLATE_NAME:
        args = (_INDEX_TEMPLATE_NAME, *args[1:])
        return args, kwargs
    if len(args) >= 2 and args[1] == _SHARE_TEMPLATE_NAME:
        args = (args[0], _INDEX_TEMPLATE_NAME, *args[2:])
        return args, kwargs
    return args, kwargs


reload_generation = 0


def reload_javascript():
    global reload_generation
    reload_generation += 1

    js = javascript_html()
    css = css_html()

    def template_response(*args, **kwargs):
        args, kwargs = _rewrite_share_template_args(args, kwargs)
        res = shared.GradioTemplateResponseOriginal(*args, **kwargs)
        res.body = res.body.replace(b'</head>', f'{js}<meta name="referrer" content="no-referrer"/></head>'.encode("utf8"))
        res.body = res.body.replace(b'</body>', f'{css}</body>'.encode("utf8"))
        res.init_headers()
        res.headers["content-length"] = str(len(res.body))
        return res

    gr.routes.templates.TemplateResponse = template_response


if not hasattr(shared, 'GradioTemplateResponseOriginal'):
    shared.GradioTemplateResponseOriginal = gr.routes.templates.TemplateResponse
