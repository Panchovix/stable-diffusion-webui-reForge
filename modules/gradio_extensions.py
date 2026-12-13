import inspect
import threading
import time
import warnings
from functools import wraps
from pathlib import Path
from urllib.parse import urlparse

import gradio as gr
import gradio.blocks
import gradio.component_meta
import gradio.components.gallery
import gradio.context
import gradio.events
import gradio.networking
import httpx
from gradio.data_classes import ImageData
from gradio_client import utils as client_utils
from gradio_client.utils import is_http_url_like

from modules import patches


def gradio_component_meta_create_or_modify_pyi(component_class, class_name, events):
    if hasattr(component_class, "webui_do_not_create_gradio_pyi_thank_you"):
        return

    gradio_component_meta_create_or_modify_pyi_original(component_class, class_name, events)


# this prevents creation of .pyi files in webui dir, so it goes before scripts imports ui_components
gradio_component_meta_create_or_modify_pyi_original = patches.patch(__file__, gradio.component_meta, "create_or_modify_pyi", gradio_component_meta_create_or_modify_pyi)

from modules import scripts, ui_tempdir  # noqa: E402


class GradioDeprecationWarning(DeprecationWarning):
    pass


def add_classes_to_gradio_component(comp: gr.components.Component):
    """
    this adds gradio-* to the component for css styling (ie gradio-button to gr.Button), as well as some others
    """

    comp.elem_classes = [f"gradio-{comp.get_block_name()}", *(getattr(comp, "elem_classes", None) or [])]

    if getattr(comp, "multiselect", False):
        comp.elem_classes.append("multiselect")


def Component_init(self, *args, **kwargs):
    self.webui_tooltip = kwargs.pop("tooltip", None)
    shadow = kwargs.get("render", True) is False and gradio.context.Context.root_block is None

    if not shadow:
        if scripts.scripts_current is not None:
            scripts.scripts_current.before_component(self, **kwargs)

        scripts.script_callbacks.before_component_callback(self, **kwargs)

    res = original_Component_init(self, *args, **kwargs)

    add_classes_to_gradio_component(self)

    if not shadow:
        scripts.script_callbacks.after_component_callback(self, **kwargs)

        if scripts.scripts_current is not None:
            scripts.scripts_current.after_component(self, **kwargs)

    return res


def Block_get_config(self, *args, **kwargs):
    config = original_Block_get_config(self, *args, **kwargs)

    webui_tooltip = getattr(self, "webui_tooltip", None)
    if webui_tooltip:
        config["webui_tooltip"] = webui_tooltip

    config.pop("example_inputs", None)

    return config


def BlockContext_init(self, *args, **kwargs):
    shadow = kwargs.get("render", True) is False and gradio.context.Context.root_block is None
    if isinstance(self, gr.Row) and "equal_height" in inspect.signature(original_BlockContext_init).parameters:
        kwargs.setdefault("equal_height", True)

    if not shadow:
        if scripts.scripts_current is not None:
            scripts.scripts_current.before_component(self, **kwargs)

        scripts.script_callbacks.before_component_callback(self, **kwargs)

    res = original_BlockContext_init(self, *args, **kwargs)

    add_classes_to_gradio_component(self)

    if not shadow:
        scripts.script_callbacks.after_component_callback(self, **kwargs)

        if scripts.scripts_current is not None:
            scripts.scripts_current.after_component(self, **kwargs)

    return res


_skip_api_tls = threading.local()


def Blocks_get_config_file(self, *args, **kwargs):
    hide_api = not getattr(self, "show_api", True)
    prev = getattr(_skip_api_tls, "active", False)
    _skip_api_tls.active = hide_api
    try:
        config = original_Blocks_get_config_file(self, *args, **kwargs)
    finally:
        _skip_api_tls.active = prev

    for comp_config in config["components"]:
        if hide_api:
            comp_config.pop("example_inputs", None)
            comp_config.pop("api_info", None)
            comp_config.pop("api_info_as_input", None)
            comp_config.pop("api_info_as_output", None)
        elif "example_inputs" in comp_config:
            comp_config["example_inputs"] = {"serialized": []}

    return config


def BlocksConfig_config_for_block(_id, rendered_ids, block, renderable=None):
    """Gradio's config_for_block strips None props, making the Svelte Dropdown fall back to num_choices_shown=100."""
    if getattr(_skip_api_tls, "active", False):
        if renderable and _id not in rendered_ids:
            return {}
        props = block.get_config() if hasattr(block, "get_config") else {}
        skip_none_deletion = []
        if renderable and getattr(block, "key", None):
            skip_none_deletion = [
                prop for prop, val in getattr(block, "constructor_args", {}).items() if val is None
            ]
        gradio.blocks.utils.delete_none(props, skip_props=skip_none_deletion)
        if isinstance(block, gr.Dropdown) and getattr(block, "num_choices_shown", 100) is None:
            props["num_choices_shown"] = None
        block_config = {
            "id": _id,
            "type": block.get_block_name(),
            "props": props,
            "skip_api": block.skip_api,
            "component_class_id": getattr(block, "component_class_id", None),
            "key": block.unique_key(),
        }
        if renderable:
            block_config["renderable"] = renderable._id
        rendered_in = getattr(block, "rendered_in", None)
        if rendered_in is not None:
            block_config["rendered_in"] = rendered_in._id
        return block_config

    block_config = original_BlocksConfig_config_for_block(_id, rendered_ids, block, renderable=renderable)
    if block_config and isinstance(block, gr.Dropdown) and getattr(block, "num_choices_shown", 100) is None:
        block_config.setdefault("props", {})["num_choices_shown"] = None
    return block_config


def Blocks_init(self, *args, **kwargs):
    for compat_key in ("theme", "css", "head", "js"):
        if compat_key in kwargs:
            setattr(self, f"_compat_{compat_key}", kwargs.pop(compat_key))
    if "fill_width" in inspect.signature(original_Blocks_init).parameters:
        kwargs.setdefault("fill_width", True)
    return original_Blocks_init(self, *args, **kwargs)


def Blocks_get_api_info(self, all_endpoints: bool = False, page: str | None = None, **kwargs):
    if not all_endpoints and not getattr(self, "show_api", True):
        return {"named_endpoints": {}, "unnamed_endpoints": {}}
    return original_Blocks_get_api_info(self, all_endpoints=all_endpoints, page=page, **kwargs)


def Slider_preprocess(self, payload):
    """Gradio 6 rejects out-of-range values, but some sliders use them as sentinels (e.g. -1 in ControlNet)."""
    if payload is None:
        return None
    res = original_Number_round_to_precision(payload, self.precision)
    if self.precision is None and isinstance(getattr(self, "step", None), int) and isinstance(res, float) and res.is_integer():
        return int(res)
    return res


def Dropdown_preprocess(self, payload):
    """Gradio 6 rejects values missing from choices, though WebUI populates or reloads dropdown choices dynamically."""
    return payload if self.type == "value" else original_Dropdown_preprocess(self, payload)


original_Component_init = patches.patch(__name__, obj=gr.components.Component, field="__init__", replacement=Component_init)
original_Block_get_config = patches.patch(__name__, obj=gradio.blocks.Block, field="get_config", replacement=Block_get_config)
original_BlockContext_init = patches.patch(__name__, obj=gradio.blocks.BlockContext, field="__init__", replacement=BlockContext_init)
original_Blocks_init = patches.patch(__name__, obj=gradio.blocks.Blocks, field="__init__", replacement=Blocks_init)
original_Blocks_get_config_file = patches.patch(__name__, obj=gradio.blocks.Blocks, field="get_config_file", replacement=Blocks_get_config_file)
original_BlocksConfig_config_for_block = patches.patch(
    __name__,
    obj=gradio.blocks.BlocksConfig,
    field="config_for_block",
    replacement=staticmethod(BlocksConfig_config_for_block),
)
original_Blocks_get_api_info = patches.patch(__name__, obj=gradio.blocks.Blocks, field="get_api_info", replacement=Blocks_get_api_info)
original_Slider_preprocess = patches.patch(__name__, obj=gr.Slider, field="preprocess", replacement=Slider_preprocess)
original_Dropdown_preprocess = patches.patch(__name__, obj=gr.Dropdown, field="preprocess", replacement=Dropdown_preprocess)


ui_tempdir.install_ui_tempdir_override()

# this function is broken and does not seem to do anything useful
gradio.component_meta.updateable = lambda x: x


class EventWrapper:
    def __init__(self, replaced_event):
        self.replaced_event = replaced_event
        self.has_trigger = getattr(replaced_event, "has_trigger", None)
        self.event_name = getattr(replaced_event, "event_name", None)
        self.callback = getattr(replaced_event, "callback", None)
        self.real_self = getattr(replaced_event, "__self__", None)

    def __call__(self, *args, **kwargs):
        if "_js" in kwargs:
            kwargs["js"] = kwargs.pop("_js")
        return self.replaced_event(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.replaced_event, name)

    @property
    def __self__(self):
        return self.real_self


def inside_unrendered_parent():
    block = gradio.context.Context.block
    while block is not None:
        if getattr(block, "visible", True) is False:
            return True
        block = getattr(block, "parent", None)
    return False


def inside_settings_tabs():
    block = gradio.context.Context.block
    while block is not None:
        elem_id = getattr(block, "elem_id", None) or ""
        if elem_id in ("settings", "tab_settings", "tab_extensions"):
            return True
        block = getattr(block, "parent", None)
    return False


def repair(grclass):
    if grclass is None:
        return
    grclass.update = staticmethod(gr.update)
    if not getattr(grclass, "EVENTS", None):
        return

    @wraps(grclass.__init__)
    def __repaired_init__(self, *args, tooltip=None, source=None, original=grclass.__init__, **kwargs):
        if source and "sources" in inspect.signature(original).parameters and "sources" not in kwargs:
            kwargs["sources"] = [source]

        allowed_kwargs = inspect.signature(original).parameters

        # Translate removed Gradio 4 button booleans into Gradio 6 buttons=[] for core and extensions.
        if "buttons" in allowed_kwargs and "buttons" not in kwargs:
            if "show_copy_button" in kwargs:
                show_copy = kwargs.pop("show_copy_button")
                kwargs["buttons"] = ["copy"] if show_copy else []
            elif any(k in kwargs for k in ("show_download_button", "show_share_button", "show_fullscreen_button")):
                btns = []
                if kwargs.pop("show_download_button", False):
                    btns.append("download")
                if kwargs.pop("show_share_button", False):
                    btns.append("share")
                if kwargs.pop("show_fullscreen_button", False):
                    btns.append("fullscreen")
                kwargs["buttons"] = btns

        # JavaScript bindings need core active tabs and DOM-queried hidden leaf controls to stay mounted.
        # Keep Settings/Extensions sub-tabs lazy so 40+ settings pages don't mount 750+ components upfront.
        if grclass is gr.Tab:
            tab_elem_id = kwargs.get("elem_id") or ""
            is_lazy_tab = (
                tab_elem_id in ("tab_settings", "tab_extensions")
                or tab_elem_id.startswith("settings_")
                or inside_settings_tabs()
            )
            if not is_lazy_tab:
                kwargs.setdefault("render_children", True)
        if grclass is gr.Tabs:
            kwargs.setdefault("overflow_behavior", "wrap")
        if (
            not issubclass(grclass, gradio.blocks.BlockContext)
            and kwargs.get("visible") is False
            and kwargs.get("elem_id")
            and kwargs.get("render", True)
            and not inside_unrendered_parent()
        ):
            kwargs["visible"] = "hidden"

        if grclass is gr.CheckboxGroup and isinstance(kwargs.get("value"), bool):
            kwargs["value"] = []
        if grclass is gr.Gallery:
            kwargs.setdefault("object_fit", "contain")
            kwargs.setdefault("fit_columns", False)
        if isinstance(grclass, type) and issubclass(grclass, gr.Dropdown):
            kwargs.setdefault("num_choices_shown", None)

        fixed_kwargs = {}
        for k, v in kwargs.items():
            if k in allowed_kwargs:
                fixed_kwargs[k] = v
            else:
                warnings.warn(f"unexpected argument for {grclass.__name__}: {k}", GradioDeprecationWarning, stacklevel=2)

        original(self, *args, **fixed_kwargs)

        self.webui_tooltip = tooltip

        for event in self.EVENTS:
            replaced_event = getattr(self, str(event))
            fun = EventWrapper(replaced_event)
            setattr(self, str(event), fun)

    grclass.__init__ = __repaired_init__


for component in set(gr.components.__all__ + gr.layouts.__all__):
    repair(getattr(gr, component, None))


def default_to_empty_string(grclass):
    original = grclass.__init__

    @wraps(original)
    def __init__(self, *args, **kwargs):
        # a subclass that converts its own values (the hidden image fields of ForgeCanvas) keeps the Gradio 4 default
        if not args and "value" not in kwargs and type(self).postprocess is grclass.postprocess:
            kwargs["value"] = ""
        original(self, *args, **kwargs)

    grclass.__init__ = __init__


# Gradio 3 started these at "" and Gradio 4 starts them at None, which scripts and API defaults would receive
for component in (gr.Textbox, gr.TextArea, gr.HTML, gr.Markdown):
    default_to_empty_string(component)


original_Number_round_to_precision = gr.Number.round_to_precision


def Number_round_to_precision(num, precision):
    # Gradio 3 gave a float without a precision, Gradio 4+ keeps an int
    if precision is None:
        return float(num)
    return original_Number_round_to_precision(num, precision)


gr.Number.round_to_precision = staticmethod(Number_round_to_precision)
gr.Number._round_to_precision = staticmethod(Number_round_to_precision)


class Dependency(gradio.events.Dependency):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for chain_name in ("then", "success", "failure"):
            original_chain = getattr(self, chain_name)

            @wraps(original_chain)
            def _wrapped_chain(*xargs, _js=None, _orig=original_chain, **xkwargs):
                if _js:
                    xkwargs["js"] = _js
                return _orig(*xargs, **xkwargs)

            setattr(self, chain_name, _wrapped_chain)


gradio.events.Dependency = Dependency
gr.Box = gr.Group


def _gallery_path_item(item):
    caption = None
    if isinstance(item, (tuple, list)):
        if len(item) != 2:
            return None
        item, caption = item
    if isinstance(item, str):
        mime_type = client_utils.get_mimetype(item)
        if mime_type is not None and "video" in mime_type:
            return None
        if is_http_url_like(item):
            return item, item, Path(urlparse(item).path).name, caption, mime_type
        return item, None, Path(item).name, caption, mime_type
    if isinstance(item, Path):
        mime_type = client_utils.get_mimetype(str(item))
        if mime_type is not None and "video" in mime_type:
            return None
        return str(item), None, item.name, caption, mime_type
    return None


def Gallery_postprocess(self, value):
    gallery_mod = gradio.components.gallery
    if value is None:
        return gallery_mod.GalleryData(root=[])
    fast_items = []
    for item in value:
        parsed = _gallery_path_item(item)
        if parsed is None:
            return original_Gallery_postprocess(self, value)
        file_path, url, orig_name, caption, mime_type = parsed
        fast_items.append(
            gallery_mod.GalleryImage(
                image=ImageData(path=file_path, url=url, orig_name=orig_name, mime_type=mime_type),
                caption=caption,
            )
        )
    return gallery_mod.GalleryData(root=fast_items)


original_Gallery_postprocess = patches.patch(__name__, obj=gr.Gallery, field="postprocess", replacement=Gallery_postprocess)


def CheckboxGroup_postprocess(self, value):
    if isinstance(value, bool):
        choice_values = {v for _, v in self.choices}
        if value not in choice_values:
            value = []
    return original_CheckboxGroup_postprocess(self, value)


def CheckboxGroup_preprocess(self, payload):
    if payload is None or isinstance(payload, bool):
        payload = []
    elif isinstance(payload, list):
        choice_values = {v for _, v in self.choices}
        payload = [x for x in payload if not (isinstance(x, bool) and x not in choice_values)]
    return original_CheckboxGroup_preprocess(self, payload)


original_CheckboxGroup_postprocess = patches.patch(__name__, obj=gr.CheckboxGroup, field="postprocess", replacement=CheckboxGroup_postprocess)
original_CheckboxGroup_preprocess = patches.patch(__name__, obj=gr.CheckboxGroup, field="preprocess", replacement=CheckboxGroup_preprocess)


def gradio_url_ok_fix(url: str) -> bool:
    # gradio's own check gives up after 3 seconds, which a startup with many extensions can exceed
    try:
        for _ in range(5):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                r = httpx.head(url, timeout=999, verify=False)
            if r.status_code in (200, 401, 302):
                return True
            time.sleep(0.500)
    except (ConnectionError, httpx.ConnectError):
        return False
    return False


gradio.networking.url_ok = gradio_url_ok_fix
