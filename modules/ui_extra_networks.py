import functools
import os.path
import stat
import urllib.parse
from base64 import b64decode
from io import BytesIO
from pathlib import Path
from typing import Optional, Union
from contextlib import nullcontext
from dataclasses import dataclass

from modules import catalog_scan, model_dirs, shared, ui_extra_networks_user_metadata, errors, extra_networks, util, sd_models
from modules.extra_networks_description import card_description
from modules.images import read_info_from_image, save_image_with_geninfo
import gradio as gr
import json
import html
from fastapi.exceptions import HTTPException
from PIL import Image

from modules.infotext_utils import image_from_url_text

extra_pages = []
allowed_dirs = set()
default_allowed_preview_extensions = ["png", "jpg", "jpeg", "webp", "gif"]

@functools.cache
def allowed_preview_extensions_with_extra(extra_extensions=None):
    return set(default_allowed_preview_extensions) | set(extra_extensions or [])


def allowed_preview_extensions():
    return allowed_preview_extensions_with_extra((shared.opts.samples_format, ))


@dataclass
class ExtraNetworksItem:
    """Wrapper for dictionaries representing ExtraNetworks items."""
    item: dict


def get_tree(paths: Union[str, list[str]], items: dict[str, ExtraNetworksItem]) -> dict:
    """Recursively builds a directory tree from known items under root directories.

    Args:
        paths: Path or list of paths to directories. These paths are treated as roots from which
            the tree will be built.
        items: A dictionary associating filepaths to an ExtraNetworksItem instance.

    Returns:
        The result directory tree.
    """
    if isinstance(paths, (str,)):
        paths = [paths]

    norm_items: list[tuple[str, ExtraNetworksItem]] = []
    for item_path, item_val in items.items():
        if not item_path or model_dirs.is_foreign_or_uri_path(str(item_path)):
            continue
        norm_items.append((os.path.normpath(os.path.abspath(item_path)), item_val))

    res = {}
    # Handle each root directory separately.
    # Each root WILL have a key/value at the root of the result dict though
    # the value can be an empty dict if the directory is empty. We want these
    # placeholders for empty dirs so we can inform the user later.
    for path in paths:
        if not path or model_dirs.is_foreign_or_uri_path(str(path)):
            continue
        abs_dir = os.path.normpath(os.path.abspath(path))
        root = os.path.dirname(abs_dir)
        try:
            root_rel = os.path.relpath(abs_dir, root)
        except ValueError:
            root_rel = abs_dir
        # Roots that share a folder name are merged instead of overwriting each other.
        root_bucket = res.setdefault(root_rel, {})
        for abs_item, item_val in norm_items:
            try:
                if os.path.commonpath([abs_dir, abs_item]) != abs_dir or abs_item == abs_dir:
                    continue
                rel_from_dir = os.path.relpath(abs_item, abs_dir)
            except ValueError:
                continue
            parts = rel_from_dir.split(os.sep)
            cur = root_bucket
            for i in range(len(parts) - 1):
                dir_key = os.path.join(root_rel, *parts[: i + 1])
                next_node = cur.get(dir_key)
                if not isinstance(next_node, dict):
                    next_node = {}
                    cur[dir_key] = next_node
                cur = next_node
            leaf_key = os.path.join(root_rel, *parts)
            cur[leaf_key] = item_val

    return res

def register_page(page):
    """registers extra networks page for the UI; recommend doing it in on_before_ui() callback for extensions"""

    extra_pages.append(page)
    refresh_allowed_dirs()


def refresh_allowed_dirs():
    global allowed_dirs
    build_seq = catalog_scan.begin_catalog_build("extra_networks_allowed_dirs")
    new_allowed = set()
    for page in list(extra_pages):
        try:
            new_allowed.update(page.allowed_directories_for_previews())
        except OSError:
            continue

    def _publish():
        global allowed_dirs
        allowed_dirs = new_allowed

    catalog_scan.publish_catalog_if_latest("extra_networks_allowed_dirs", build_seq, _publish)


def fetch_file(filename: str = ""):
    from starlette.responses import FileResponse

    try:
        if not filename or model_dirs.is_foreign_or_uri_path(filename) or not model_dirs.is_path_volume_available(filename, fresh=False):
            raise HTTPException(status_code=404, detail="File not found")
        if not os.path.isfile(filename):
            raise HTTPException(status_code=404, detail="File not found")
        resolved_file = Path(filename).resolve()
    except OSError:
        raise HTTPException(status_code=404, detail="File not found")

    abs_file = Path(os.path.normpath(os.path.abspath(filename)))
    allowed_resolved = []
    allowed_abs = []
    dirs_snapshot = list(allowed_dirs)
    for x in dirs_snapshot:
        if not x or model_dirs.is_foreign_or_uri_path(str(x)):
            continue
        st = model_dirs.probe_path(str(x), check_write=False, role="preview_dir")
        if not st.ok:
            continue
        if st.resolved:
            allowed_resolved.append(Path(st.resolved))
        if st.normalized:
            allowed_abs.append(Path(os.path.normpath(os.path.abspath(st.normalized))))
    if not (any(d in resolved_file.parents for d in allowed_resolved) or any(d in abs_file.parents for d in allowed_abs)):
        raise HTTPException(status_code=403, detail="File cannot be fetched: must be in one of directories registered by extra pages.")

    ext = os.path.splitext(str(resolved_file))[1].lower()[1:]
    if ext not in allowed_preview_extensions():
        raise HTTPException(status_code=403, detail=f"File cannot be fetched: extension .{ext} is not allowed.")

    # would profit from returning 304
    return FileResponse(str(resolved_file), headers={"Accept-Ranges": "bytes"})


def fetch_cover_images(page: str = "", item: str = "", index: int = 0):
    from starlette.responses import Response

    page = next(iter([x for x in extra_pages if x.name == page]), None)
    if page is None:
        raise HTTPException(status_code=404, detail="File not found")

    metadata = page.metadata.get(item)
    item_dict = page.items.get(item)
    if metadata is None and item_dict is None:
        raise HTTPException(status_code=404, detail="File not found")

    raw_covers = (metadata or {}).get('ssmd_cover_images')
    if raw_covers is None and item_dict is not None:
        filename = item_dict.get("filename")
        if filename and filename.lower().endswith(".safetensors") and model_dirs.is_path_volume_available(filename, fresh=False):
            try:
                disk_meta = sd_models.read_metadata_from_safetensors(filename)
                raw_covers = disk_meta.get('ssmd_cover_images')
            except (OSError, ValueError):
                raw_covers = None

    if not raw_covers:
        raise HTTPException(status_code=404, detail="File not found")

    cover_images = json.loads(raw_covers)
    image = cover_images[index] if index < len(cover_images) else None
    if not image:
        raise HTTPException(status_code=404, detail="File not found")

    try:
        image = Image.open(BytesIO(b64decode(image)))
        buffer = BytesIO()
        image.save(buffer, format=image.format)
        return Response(content=buffer.getvalue(), media_type=image.get_format_mimetype())
    except Exception as err:
        raise ValueError(f"File cannot be fetched: {item}. Failed to load cover image.") from err


def get_metadata(page: str = "", item: str = ""):
    from starlette.responses import JSONResponse

    page = next(iter([x for x in extra_pages if x.name == page]), None)
    if page is None:
        return JSONResponse({})

    metadata = page.metadata.get(item)
    if metadata is None:
        return JSONResponse({})

    metadata = {i: metadata[i] for i in metadata if i not in ('ssmd_cover_images', '_has_ssmd_cover_images')}  # those are cover images, and they are too big to display in UI as text

    return JSONResponse({"metadata": json.dumps(metadata, indent=4, ensure_ascii=False)})


def get_single_card(page: str = "", tabname: str = "", name: str = ""):
    from fastapi import HTTPException
    from starlette.responses import JSONResponse

    page_obj = next(iter([x for x in extra_pages if x.name == page]), None)
    if page_obj is None:
        raise HTTPException(status_code=404, detail=f"Extra networks page {page!r} not found")

    try:
        item = page_obj.create_item(name, enable_filter=False)
        if item is not None:
            page_obj.items[name] = item
    except Exception as e:
        errors.display(e, "creating item for extra network")
        item = page_obj.items.get(name)

    if item is None:
        raise HTTPException(status_code=404, detail=f"Extra networks item {name!r} not found on page {page!r}")

    page_obj.read_user_metadata(item, use_cache=False)
    item_html = page_obj.create_item_html(tabname, item, shared.html("extra-networks-card.html"))

    return JSONResponse({"html": item_html})


def add_pages_to_demo(app):
    from fastapi import Depends, Request
    from modules import ui

    def _auth_dep(request: Request):
        return ui.require_webui_auth(request)

    deps = [Depends(_auth_dep)]
    app.add_api_route("/sd_extra_networks/thumb", fetch_file, methods=["GET"], dependencies=deps)
    app.add_api_route("/sd_extra_networks/cover-images", fetch_cover_images, methods=["GET"], dependencies=deps)
    app.add_api_route("/sd_extra_networks/metadata", get_metadata, methods=["GET"], dependencies=deps)
    app.add_api_route("/sd_extra_networks/get-single-card", get_single_card, methods=["GET"], dependencies=deps)


def quote_js(s: str):
    return json.dumps(s, ensure_ascii=False)


class ExtraNetworksPage:
    def __init__(self, title):
        self.title = title
        self.name = title.lower()
        # This is the actual name of the extra networks tab (not txt2img/img2img).
        self.extra_networks_tabname = self.name.replace(" ", "_")
        self.allow_prompt = True
        self.allow_negative_prompt = False
        self.metadata = {}
        self.items = {}
        self.lister = util.MassFileLister()
        self.metadata_revision = 0
        self._dirs_html = {}
        # HTML Templates
        self.pane_tpl = shared.html("extra-networks-pane.html")
        self.pane_content_tree_tpl = shared.html("extra-networks-pane-tree.html")
        self.pane_content_dirs_tpl = shared.html("extra-networks-pane-dirs.html")
        self.card_tpl = shared.html("extra-networks-card.html")
        self.btn_tree_tpl = shared.html("extra-networks-tree-button.html")
        self.btn_copy_path_tpl = shared.html("extra-networks-copy-path-button.html")
        self.btn_metadata_tpl = shared.html("extra-networks-metadata-button.html")
        self.btn_edit_item_tpl = shared.html("extra-networks-edit-item-button.html")

    def refresh(self):
        pass

    def read_user_metadata(self, item, use_cache=True):
        filename = item.get("filename", None)
        metadata = extra_networks.get_user_metadata(filename, lister=self.lister if use_cache else None)

        if not isinstance(metadata, dict):
            metadata = {}
        desc = metadata.get("description", None)
        if desc is not None:
            item["description"] = desc

        item["user_metadata"] = metadata

    def link_preview(self, filename):
        quoted_filename = urllib.parse.quote(filename.replace('\\', '/'))
        mtime, _ = self.lister.mctime(filename)
        return f"./sd_extra_networks/thumb?filename={quoted_filename}&mtime={mtime}"

    def search_terms_from_path(self, filename, possible_directories=None):
        abspath = os.path.abspath(filename)
        for parentdir in (possible_directories if possible_directories is not None else self.allowed_directories_for_previews()):
            parentdir = os.path.dirname(os.path.abspath(parentdir))
            if abspath.startswith(parentdir):
                return os.path.relpath(abspath, parentdir)

        return ""

    def create_item_html(
        self,
        tabname: str,
        item: dict,
        template: Optional[str] = None,
    ) -> Union[str, dict]:
        """Generates HTML for a single ExtraNetworks Item.

        Args:
            tabname: The name of the active tab.
            item: Dictionary containing item information.
            template: Optional template string to use.

        Returns:
            If a template is passed: HTML string generated for this item.
                Can be empty if the item is not meant to be shown.
            If no template is passed: A dictionary containing the generated item's attributes.
        """
        preview = item.get("preview", None)
        style_height = f"height: {shared.opts.extra_networks_card_height}px;" if shared.opts.extra_networks_card_height else ''
        style_width = f"width: {shared.opts.extra_networks_card_width}px;" if shared.opts.extra_networks_card_width else ''
        style_font_size = f"font-size: {shared.opts.extra_networks_card_text_scale*100}%;"
        card_style = style_height + style_width + style_font_size
        background_image = f'<img src="{html.escape(preview)}" class="preview" loading="lazy">' if preview else ''

        onclick = item.get("onclick", None)
        if onclick is None:
            # Don't quote prompt/neg_prompt since they are stored as js strings already.
            onclick_js_tpl = "cardClicked('{tabname}', {prompt}, {neg_prompt}, {allow_neg});"
            onclick = onclick_js_tpl.format(
                **{
                    "tabname": tabname,
                    "prompt": item["prompt"],
                    "neg_prompt": item.get("negative_prompt", "''"),
                    "allow_neg": str(self.allow_negative_prompt).lower(),
                }
            )
            onclick = html.escape(onclick)

        btn_copy_path = self.btn_copy_path_tpl.format(**{"filename": html.escape(str(item["filename"]), quote=True)})
        btn_metadata = ""
        metadata = item.get("metadata")
        if metadata:
            btn_metadata = self.btn_metadata_tpl.format(
                **{
                    "extra_networks_tabname": self.extra_networks_tabname,
                }
            )
        btn_edit_item = self.btn_edit_item_tpl.format(
            **{
                "tabname": tabname,
                "extra_networks_tabname": self.extra_networks_tabname,
            }
        )

        local_path = ""
        filename = item.get("filename", "")
        for reldir in self.allowed_directories_for_previews():
            absdir = os.path.abspath(reldir)

            if filename.startswith(absdir):
                local_path = filename[len(absdir):]

        # if this is true, the item must not be shown in the default view, and must instead only be
        # shown when searching for it
        if shared.opts.extra_networks_hidden_models == "Always":
            search_only = False
        else:
            search_only = "/." in local_path or "\\." in local_path

        if search_only and shared.opts.extra_networks_hidden_models == "Never":
            return ""

        sort_keys = " ".join(
            [
                f'data-sort-{k}="{html.escape(str(v))}"'
                for k, v in item.get("sort_keys", {}).items()
            ]
        ).strip()

        search_terms_html = ""
        search_term_template = "<span class='hidden {class}'>{search_term}</span>"
        for search_term in item.get("search_terms", []):
            search_terms_html += search_term_template.format(
                **{
                    "class": f"search_terms{' search_only' if search_only else ''}",
                    "search_term": html.escape(str(search_term)),
                }
            )

        description = ""
        if shared.opts.extra_networks_card_show_desc:
            description = card_description(item, shared.opts.extra_networks_card_description_is_html)

        # Some items here might not be used depending on HTML template used.
        args = {
            "background_image": background_image,
            "card_clicked": onclick,
            "copy_path_button": btn_copy_path,
            "description": description,
            "edit_button": btn_edit_item,
            "local_preview": quote_js(item["local_preview"]),
            "metadata_button": btn_metadata,
            "name": html.escape(item["name"]),
            "prompt": item.get("prompt", None),
            "save_card_preview": html.escape(f"return saveCardPreview(event, {quote_js(tabname)}, {quote_js(item['local_preview'])});", quote=True),
            "search_only": " search_only" if search_only else "",
            "search_terms": search_terms_html,
            "sort_keys": sort_keys,
            "style": card_style,
            "tabname": tabname,
            "extra_networks_tabname": self.extra_networks_tabname,
        }

        if template:
            return template.format(**args)
        else:
            return args

    def create_tree_dir_item_html(
        self,
        tabname: str,
        dir_path: str,
        content: Optional[str] = None,
    ) -> Optional[str]:
        """Generates HTML for a directory item in the tree.

        The generated HTML is of the format:
        ```html
        <li class="tree-list-item tree-list-item--has-subitem">
            <div class="tree-list-content tree-list-content-dir"></div>
            <ul class="tree-list tree-list--subgroup">
                {content}
            </ul>
        </li>
        ```

        Args:
            tabname: The name of the active tab.
            dir_path: Path to the directory for this item.
            content: Optional HTML string that will be wrapped by this <ul>.

        Returns:
            HTML formatted string.
        """
        if not content:
            return None

        btn = self.btn_tree_tpl.format(
            **{
                "search_terms": "",
                "subclass": "tree-list-content-dir",
                "tabname": tabname,
                "extra_networks_tabname": self.extra_networks_tabname,
                "onclick_extra": "",
                "data_path": html.escape(str(dir_path), quote=True),
                "data_hash": "",
                "action_list_item_action_leading": "<i class='tree-list-item-action-chevron'></i>",
                "action_list_item_visual_leading": "🗀",
                "action_list_item_label": html.escape(os.path.basename(dir_path), quote=True),
                "action_list_item_visual_trailing": "",
                "action_list_item_action_trailing": "",
            }
        )
        ul = f"<ul class='tree-list tree-list--subgroup' hidden>{content}</ul>"
        return (
            "<li class='tree-list-item tree-list-item--has-subitem' data-tree-entry-type='dir'>"
            f"{btn}{ul}"
            "</li>"
        )

    def create_tree_file_item_html(self, tabname: str, file_path: str, item: dict) -> str:
        """Generates HTML for a file item in the tree.

        The generated HTML is of the format:
        ```html
        <li class="tree-list-item tree-list-item--subitem">
            <span data-filterable-item-text hidden></span>
            <div class="tree-list-content tree-list-content-file"></div>
        </li>
        ```

        Args:
            tabname: The name of the active tab.
            file_path: The path to the file for this item.
            item: Dictionary containing the item information.

        Returns:
            HTML formatted string.
        """
        item_html_args = self.create_item_html(tabname, item)
        action_buttons = "".join(
            [
                item_html_args["copy_path_button"],
                item_html_args["metadata_button"],
                item_html_args["edit_button"],
            ]
        )
        action_buttons = f"<div class=\"button-row\">{action_buttons}</div>"
        btn = self.btn_tree_tpl.format(
            **{
                "search_terms": "",
                "subclass": "tree-list-content-file",
                "tabname": tabname,
                "extra_networks_tabname": self.extra_networks_tabname,
                "onclick_extra": item_html_args["card_clicked"],
                "data_path": html.escape(str(file_path), quote=True),
                "data_hash": html.escape(str(item["shorthash"]), quote=True),
                "action_list_item_action_leading": "<i class='tree-list-item-action-chevron'></i>",
                "action_list_item_visual_leading": "🗎",
                "action_list_item_label": html.escape(str(item["name"]), quote=True),
                "action_list_item_visual_trailing": "",
                "action_list_item_action_trailing": action_buttons,
            }
        )
        return (
            "<li class='tree-list-item tree-list-item--subitem' data-tree-entry-type='file'>"
            f"{btn}"
            "</li>"
        )

    def create_tree_view_html(self, tabname: str) -> str:
        """Generates HTML for displaying folders in a tree view.

        Args:
            tabname: The name of the active tab.

        Returns:
            HTML string generated for this tree view.
        """
        res = ""

        # Setup the tree dictionary.
        roots = [
            os.path.abspath(x)
            for x in self.allowed_directories_for_previews()
            if x and not model_dirs.is_foreign_or_uri_path(str(x))
        ]
        tree_items = {v["filename"]: ExtraNetworksItem(v) for v in list(self.items.values())}
        tree = get_tree(roots, items=tree_items)

        if not tree:
            return res

        def _build_tree(data: Optional[dict[str, ExtraNetworksItem]] = None) -> Optional[str]:
            """Recursively builds HTML for a tree.

            Args:
                data: Dictionary representing a directory tree. Can be NoneType.
                    Data keys should be absolute paths from the root and values
                    should be subdirectory trees or an ExtraNetworksItem.

            Returns:
                If data is not None: HTML string
                Else: None
            """
            if not data:
                return None

            # Lists for storing <li> items html for directories and files separately.
            _dir_li = []
            _file_li = []

            for k, v in sorted(data.items(), key=lambda x: shared.natural_sort_key(x[0])):
                if isinstance(v, (ExtraNetworksItem,)):
                    _file_li.append(self.create_tree_file_item_html(tabname, k, v.item))
                else:
                    _dir_li.append(self.create_tree_dir_item_html(tabname, k, _build_tree(v)))

            # Directories should always be displayed before files so we order them here.
            return "".join(_dir_li) + "".join(_file_li)

        # Add each root directory to the tree.
        for k, v in sorted(tree.items(), key=lambda x: shared.natural_sort_key(x[0])):
            item_html = self.create_tree_dir_item_html(tabname, k, _build_tree(v))
            # Only add non-empty entries to the tree.
            if item_html is not None:
                res += item_html

        return f"<ul class='tree-list tree-list--tree'>{res}</ul>"

    def create_dirs_view_html(self, tabname: str) -> str:
        """Generates HTML for displaying folders."""

        subdirs = {}
        roots = [x for x in self.allowed_directories_for_previews() if x]
        scan_results = catalog_scan.scan_file_origins(
            "extra_networks_dirs",
            roots,
            include_dirs=True,
            allowed_extensions=None,
            collect_stat=True,
            warn_unavailable=False,
        )
        for res in scan_results:
            parentdir = res.origin
            non_empty = {os.path.dirname(p) for p, _st in res.items}
            dir_paths = sorted(
                (p for p, st in res.items if stat.S_ISDIR(st.st_mode)),
                key=shared.natural_sort_key,
            )
            for x in dir_paths:
                is_empty = x not in non_empty
                abs_x = os.path.abspath(x)
                subdir = abs_x[len(parentdir):] if abs_x.startswith(parentdir) else os.path.relpath(abs_x, parentdir)

                if shared.opts.extra_networks_dir_button_function:
                    if not subdir.startswith(os.path.sep):
                        subdir = os.path.sep + subdir
                else:
                    while subdir.startswith(os.path.sep):
                        subdir = subdir[1:]

                if not is_empty and not subdir.endswith(os.path.sep):
                    subdir = subdir + os.path.sep

                if (os.path.sep + "." in subdir or subdir.startswith(".")) and not shared.opts.extra_networks_show_hidden_directories:
                    continue

                subdirs[subdir] = 1

        if subdirs:
            subdirs = {"": 1, **subdirs}

        subdirs_html = "".join([f"""
        <button class='lg secondary gradio-button custom-button{" search-all" if subdir == "" else ""}' onclick='extraNetworksSearchButton("{tabname}", "{self.extra_networks_tabname}", event)'>
        {html.escape(subdir if subdir != "" else "all")}
        </button>
        """ for subdir in subdirs])

        return subdirs_html

    def create_card_view_html(self, tabname: str, *, none_message) -> str:
        """Generates HTML for the network Card View section for a tab.

        This HTML goes into the `extra-networks-pane.html` <div> with
        `id='{tabname}_{extra_networks_tabname}_cards`.

        Args:
            tabname: The name of the active tab.
            none_message: HTML text to show when there are no cards.

        Returns:
            HTML formatted string.
        """
        res = []
        for item in list(self.items.values()):
            res.append(self.create_item_html(tabname, item, self.card_tpl))

        if not res:
            dirs = "".join([f"<li>{html.escape(str(x))}</li>" for x in self.allowed_directories_for_previews()])
            res = [none_message or shared.html("extra-networks-no-cards.html").format(dirs=dirs)]

        return "".join(res)

    def create_html(self, tabname, *, empty=False):
        """Generates an HTML string for the current pane.

        The generated HTML uses `extra-networks-pane.html` as a template.

        Args:
            tabname: The name of the active tab.
            empty: create an empty HTML page with no items

        Returns:
            HTML formatted string.
        """
        self._load_items(empty=empty)
        return self._render_html(tabname, empty=empty)

    def _load_items(self, *, empty=False):
        self.lister.reset()
        scope = f"extra_networks_page:{self.name}"
        build_seq = catalog_scan.begin_catalog_build(scope)

        items_list = [] if empty else self.list_items()
        new_items = {x["name"]: x for x in items_list}
        new_metadata = {}

        # Populate the instance metadata for each item.
        for item in new_items.values():
            metadata = item.get("metadata")
            if metadata:
                new_metadata[item["name"]] = metadata

            if "user_metadata" not in item:
                self.read_user_metadata(item)

        def _publish():
            self.metadata = new_metadata
            self.items = new_items

        catalog_scan.publish_catalog_if_latest(scope, build_seq, _publish)

    def _render_html(self, tabname, *, empty=False, reuse_dirs=False):
        show_tree = shared.opts.extra_networks_tree_view_default_enabled

        page_params = {
            "tabname": tabname,
            "extra_networks_tabname": self.extra_networks_tabname,
            "data_sortdir": shared.opts.extra_networks_card_order,
            "sort_path_active": ' extra-network-control--enabled' if shared.opts.extra_networks_card_order_field == 'Path' else '',
            "sort_name_active": ' extra-network-control--enabled' if shared.opts.extra_networks_card_order_field == 'Name' else '',
            "sort_date_created_active": ' extra-network-control--enabled' if shared.opts.extra_networks_card_order_field == 'Date Created' else '',
            "sort_date_modified_active": ' extra-network-control--enabled' if shared.opts.extra_networks_card_order_field == 'Date Modified' else '',
            "tree_view_btn_extra_class": "extra-network-control--enabled" if show_tree else "",
            "items_html": self.create_card_view_html(tabname, none_message="Loading..." if empty else None),
            "extra_networks_tree_view_default_width": shared.opts.extra_networks_tree_view_default_width,
            "tree_view_div_default_display_class": "" if show_tree else "extra-network-dirs-hidden",
        }

        if shared.opts.extra_networks_tree_view_style == "Tree":
            pane_content = self.pane_content_tree_tpl.format(**page_params, tree_html=self.create_tree_view_html(tabname))
        else:
            if not reuse_dirs or tabname not in self._dirs_html:
                self._dirs_html[tabname] = self.create_dirs_view_html(tabname)
            pane_content = self.pane_content_dirs_tpl.format(**page_params, dirs_html=self._dirs_html[tabname])

        return self.pane_tpl.format(**page_params, pane_content=pane_content)

    def create_item(self, name, index=None):
        raise NotImplementedError()

    def list_items(self):
        raise NotImplementedError()

    def allowed_directories_for_previews(self):
        return []

    def get_sort_keys(self, path):
        """
        List of default keys used for sorting in the UI.
        """
        pth = Path(path)
        mtime, ctime = self.lister.mctime(path)
        return {
            "date_created": int(mtime),
            "date_modified": int(ctime),
            "name": pth.name.lower(),
            "path": str(pth).lower(),
        }

    def find_preview(self, path):
        """
        Find a preview PNG for a given path (without extension) and call link_preview on it.
        """

        potential_files = sum([[f"{path}.{ext}", f"{path}.preview.{ext}"] for ext in allowed_preview_extensions()], [])

        for file in potential_files:
            if self.lister.exists(file):
                return self.link_preview(file)

        return None

    def find_embedded_preview(self, path, name, metadata):
        """
        Find if embedded preview exists in safetensors metadata and return endpoint for it.
        """

        file = f"{path}.safetensors"
        if not self.lister.exists(file) or not metadata:
            return None

        has_embedded = bool(metadata.get('_has_ssmd_cover_images'))
        if not has_embedded and 'ssmd_cover_images' in metadata:
            try:
                has_embedded = any(json.loads(metadata['ssmd_cover_images']))
            except Exception:
                has_embedded = False

        if has_embedded:
            return f"./sd_extra_networks/cover-images?page={self.extra_networks_tabname}&item={urllib.parse.quote(name)}"

        return None

    def find_description(self, path):
        """
        Find and read a description file for a given path (without extension).
        """
        for file in [f"{path}.txt", f"{path}.description.txt"]:
            if not self.lister.exists(file):
                continue

            try:
                with open(file, "r", encoding="utf-8", errors="replace") as f:
                    return f.read()
            except OSError:
                pass
        return None

    def create_user_metadata_editor(self, ui, tabname):
        return ui_extra_networks_user_metadata.UserMetadataEditor(ui, tabname, self)


def refresh_card_metadata(page_names, *, moved_loras=False):
    """Reload previews and sidecars once per page from the existing model catalogs."""
    for page in list(extra_pages):
        if page.extra_networks_tabname not in page_names:
            continue
        try:
            if moved_loras and page.extra_networks_tabname == "lora":
                page.refresh()
                page._dirs_html.clear()
            page._load_items()
            page.metadata_revision += 1
        except Exception as exc:
            errors.display(exc, f"refreshing {page.name} card metadata")


def initialize():
    extra_pages.clear()


def register_default_pages():
    from modules.ui_extra_networks_textual_inversion import ExtraNetworksPageTextualInversion
    from modules.ui_extra_networks_checkpoints import ExtraNetworksPageCheckpoints
    register_page(ExtraNetworksPageTextualInversion())
    register_page(ExtraNetworksPageCheckpoints())


class ExtraNetworksUi:
    def __init__(self):
        self.pages = None
        """gradio HTML components related to extra networks' pages"""

        self.page_contents = None
        """HTML content of the above; empty initially, filled when extra pages have to be shown"""

        self.stored_extra_pages = None

        self.button_save_preview = None
        self.preview_target_filename = None

        self.tabname = None


def pages_in_preferred_order(pages):
    tab_order = [x.lower().strip() for x in shared.opts.ui_extra_networks_tab_reorder.split(",")]

    def tab_name_score(name):
        name = name.lower()
        for i, possible_match in enumerate(tab_order):
            if possible_match in name:
                return i

        return len(pages)

    tab_scores = {page.name: (tab_name_score(page.name), original_index) for original_index, page in enumerate(pages)}

    return sorted(pages, key=lambda x: tab_scores[x.name])


def create_ui(interface: gr.Blocks, unrelated_tabs, tabname, lazy=False):
    """lazy: the cards reach the page when one of the Extra Networks tabs is first opened, and not on every page load."""

    ui = ExtraNetworksUi()
    ui.pages = []
    ui.pages_contents = []
    ui.user_metadata_editors = []
    ui.stored_extra_pages = pages_in_preferred_order(extra_pages.copy())
    ui.tabname = tabname

    related_tabs = []

    for page in ui.stored_extra_pages:
        with gr.Tab(page.title, elem_id=f"{tabname}_{page.extra_networks_tabname}", elem_classes=["extra-page"]) as tab:
            with gr.Column(elem_id=f"{tabname}_{page.extra_networks_tabname}_prompts", elem_classes=["extra-page-prompts"]):
                pass

            elem_id = f"{tabname}_{page.extra_networks_tabname}_cards_html"
            page_elem = gr.HTML(page.create_html(tabname, empty=True), elem_id=elem_id)
            ui.pages.append(page_elem)
            editor = page.create_user_metadata_editor(ui, tabname)
            editor.create_ui()
            ui.user_metadata_editors.append(editor)
            related_tabs.append(tab)

    with related_tabs[0] if related_tabs else nullcontext():
        ui.button_save_preview = gr.Button('Save preview', elem_id=f"{tabname}_save_preview", visible=False)
        ui.preview_target_filename = gr.Textbox('Preview save filename', elem_id=f"{tabname}_preview_filename", visible=False)

    for tab in unrelated_tabs:
        tab.select(fn=None, _js=f"function(){{extraNetworksUnrelatedTabSelected('{tabname}');}}", inputs=[], outputs=[], show_progress=False)

    for page, tab in zip(ui.stored_extra_pages, related_tabs):
        jscode = (
            "function(){{"
            f"extraNetworksTabSelected('{tabname}', '{tabname}_{page.extra_networks_tabname}_prompts', {str(page.allow_prompt).lower()}, {str(page.allow_negative_prompt).lower()}, '{tabname}_{page.extra_networks_tabname}');"
            f"applyExtraNetworkFilter('{tabname}_{page.extra_networks_tabname}');"
            "}}"
        )
        tab.select(fn=None, _js=jscode, inputs=[], outputs=[], show_progress=False)

        def refresh():
            for pg in ui.stored_extra_pages:
                pg.refresh()
            create_html()
            return ui.pages_contents

        with tab:
            button_refresh = gr.Button("Refresh", elem_id=f"{tabname}_{page.extra_networks_tabname}_extra_refresh_internal", visible=False)
        button_refresh.click(fn=refresh, inputs=[], outputs=ui.pages).then(fn=None, _js=f"function(){{ applyExtraNetworkFilter('{tabname}_{page.extra_networks_tabname}'); setupAllResizeHandles(); }}", inputs=[], outputs=[], show_progress=False)

    def revisions():
        return tuple((getattr(pg, "cards_revision", None), getattr(pg, "metadata_revision", 0))
                     for pg in ui.stored_extra_pages)

    def create_html():
        ui.page_revisions = revisions()
        ui.pages_contents = [pg.create_html(ui.tabname) for pg in ui.stored_extra_pages]

    def pages_html():
        if not ui.pages_contents:
            create_html()
        return ui.pages_contents

    if not lazy:
        interface.load(fn=pages_html, inputs=[], outputs=ui.pages).then(fn=None, _js='setupAllResizeHandles', inputs=[], outputs=[], show_progress=False)
        return ui

    with related_tabs[0] if related_tabs else nullcontext():
        filled = gr.State(None)

    # Gradio only mounts the contents of a related tab once it is selected.
    # The generation tab is available even if the first card tab was never opened.
    with unrelated_tabs[0] if unrelated_tabs else nullcontext():
        sync_cards = gr.Button(visible="hidden", elem_id=f"{tabname}_sync_cards")

    def updated_page(pg, rev, old, content):
        if rev == old:
            return content
        if rev[0] == old[0]:
            # The extension already rebuilt the items. Only the tab-specific HTML differs.
            return pg._render_html(ui.tabname, reuse_dirs=True)
        return pg.create_html(ui.tabname)

    def pages_once(done):
        # A deferred load can publish embeddings after the tabs were built.
        # Refresh only the changed cards, including for an already open client.
        current = revisions()
        pages_html()
        if current != ui.page_revisions:
            ui.pages_contents = [
                updated_page(pg, rev, old, content)
                for pg, rev, old, content in zip(ui.stored_extra_pages, current, ui.page_revisions, ui.pages_contents)
            ]
            ui.page_revisions = current
        return [current, *[gr.skip() if done is not None and done[i] == rev else ui.pages_contents[i]
                           for i, rev in enumerate(current)]]

    sync_cards.click(fn=pages_once, inputs=[filled], outputs=[filled, *ui.pages], queue=False, show_progress=False).then(
        fn=None, _js=f"() => extraNetworksCardsSynced('{tabname}')", inputs=[], outputs=[], queue=False, show_progress=False)

    for page, tab in zip(ui.stored_extra_pages, related_tabs):
        triggers = [tab.select]
        if page.extra_networks_tabname in ("textual_inversion", "lora"):
            suffix = "embeddings" if page.extra_networks_tabname == "textual_inversion" else "lora"
            with tab:
                sync = gr.Button(visible="hidden", elem_id=f"{tabname}_sync_{suffix}")
            triggers.append(sync.click)
        gr.on(triggers=triggers, fn=pages_once, inputs=[filled], outputs=[filled, *ui.pages], queue=False, show_progress=False).then(
            fn=None, _js=f"function(){{applyExtraNetworkFilter('{tabname}_{page.extra_networks_tabname}'); setupAllResizeHandles();}}", inputs=[], outputs=[], queue=False, show_progress=False)

    return ui


def path_is_parent(parent_path, child_path):
    parent_path = os.path.abspath(parent_path)
    child_path = os.path.abspath(child_path)

    return child_path.startswith(parent_path)


def setup_ui(ui, gallery):
    def save_preview(index, images, filename):
        # this function is here for backwards compatibility and likely will be removed soon

        if not images:
            print("There is no image in gallery to save as a preview.")
            return [page.create_html(ui.tabname) for page in ui.stored_extra_pages]

        index = int(index)
        index = 0 if index < 0 else index
        index = len(images) - 1 if index >= len(images) else index

        img_info = images[index if index >= 0 else 0]
        image = image_from_url_text(img_info)
        geninfo, items = read_info_from_image(image)

        is_allowed = False
        for extra_page in ui.stored_extra_pages:
            if any(path_is_parent(x, filename) for x in extra_page.allowed_directories_for_previews()):
                is_allowed = True
                break

        assert is_allowed, f'writing to {filename} is not allowed'

        save_image_with_geninfo(image, geninfo, filename)

        return [page.create_html(ui.tabname) for page in ui.stored_extra_pages]

    ui.button_save_preview.click(
        fn=save_preview,
        _js="function(x, y, z){return [selected_gallery_index(), y, z]}",
        inputs=[ui.preview_target_filename, gallery, ui.preview_target_filename],
        outputs=[*ui.pages]
    )

    for editor in ui.user_metadata_editors:
        editor.setup_ui(gallery)
