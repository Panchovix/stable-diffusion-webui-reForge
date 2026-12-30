"""Plain-text presentation of imported Extra Networks metadata."""

import html
import re
from html.parser import HTMLParser


# Don't treat a prompt like <lora:foo:1> as markup, even in old unmarked JSON.
_MARKUP = re.compile(
    r"<(?:!--|/?(?:h[1-6]|p|br|hr|div|span|ul|ol|li|a|img|strong|em|b|i|u|s|del|mark|"
    r"pre|code|blockquote|table|tr|th|td|script|style|iframe|video|audio|source|svg)(?=[\s/>]))",
    re.IGNORECASE,
)
_ENTITY = re.compile(r"&(?:#\d+|#x[\da-fA-F]+|[a-zA-Z]\w*);")


class _DescriptionParser(HTMLParser):
    paragraphs = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "blockquote", "pre"}
    hidden = {"script", "style", "iframe", "video", "audio", "svg"}

    def __init__(self):
        super().__init__()
        self.parts = []
        self.lists = []
        self.link = None
        self.skip = None
        self.breaks = 0
        self.marker = ""

    def handle_starttag(self, tag, attrs):
        if self.skip:
            return
        if tag in self.hidden:
            self.skip = tag
        elif tag in {"ul", "ol"}:
            self.breaks = max(self.breaks, 1)
            self.lists.append(0 if tag == "ol" else None)
        elif tag == "li":
            self.breaks = max(self.breaks, 1)
            if self.lists and self.lists[-1] is not None:
                self.lists[-1] += 1
                self.marker = f"{self.lists[-1]}. "
            else:
                self.marker = "• "
        elif tag in self.paragraphs:
            self.breaks = max(self.breaks, 1 if self.lists else 2)
        elif tag in {"div", "hr", "tr"}:
            self.breaks = max(self.breaks, 1)
        elif tag == "br":
            self.breaks = min(2, self.breaks + 1)
        elif tag == "a":
            url = (dict(attrs).get("href") or "").strip()
            if url.lower().startswith(("https://", "http://")):
                self.link = (url, len(self.parts))
        elif ":" in tag:
            self.handle_data(self.get_starttag_text())

    def handle_endtag(self, tag):
        if self.skip:
            if tag == self.skip:
                self.skip = None
            return
        if tag == "a" and self.link:
            url, start = self.link
            label = "".join(self.parts[start:]).strip()
            if label != url:
                self.handle_data(f" ({url})" if label else url)
            self.link = None
        elif tag in self.paragraphs:
            self.breaks = max(self.breaks, 1 if self.lists else 2)
        elif tag in {"div", "tr", "ul", "ol", "li"}:
            if tag in {"ul", "ol"} and self.lists:
                self.lists.pop()
            self.breaks = max(self.breaks, 1)
            self.marker = ""
        elif tag in {"td", "th"}:
            self.parts.append(" ")

    def handle_data(self, data):
        if self.skip:
            return
        if self.breaks:
            data = data.lstrip()
            if not data:
                return
            self.parts.append("\n" * self.breaks + self.marker)
            self.breaks = 0
            self.marker = ""
        self.parts.append(data.replace("\xa0", " "))


def description_text(value):
    if not isinstance(value, str):
        return ""
    if not _MARKUP.search(value):
        return _ENTITY.sub(lambda match: html.unescape(match[0]), value) if "&" in value else value
    parser = _DescriptionParser()
    try:
        parser.feed(value)
        parser.close()
    except AssertionError:  # malformed HTML declarations
        return value
    text = re.sub(r"[ \t\r]*\n[ \t\r]*", "\n", "".join(parser.parts))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def from_helper(metadata):
    extensions = metadata.get("extensions")
    return isinstance(extensions, dict) and "sd_civitai_helper" in extensions


def card_description(item, allow_html):
    value = item.get("description") or ""
    if allow_html and not from_helper(item.get("user_metadata") or {}):
        return value
    return html.escape(description_text(value))


def editor_fields(metadata, *, allow_html=False):
    description = metadata.get("description") or ""
    if not allow_html or from_helper(metadata):
        description = description_text(description)
    notes = metadata.get("notes") or ""
    return description, description_text(notes) if from_helper(metadata) else notes


def update_editor_fields(metadata, description, notes, *, allow_html=False):
    # Keep the original HTML if the user only edited another field.
    old_description, old_notes = editor_fields(metadata, allow_html=allow_html)
    if description != old_description and description != old_description.replace("\r\n", "\n"):
        metadata["description"] = description
    if notes != old_notes and notes != str(old_notes).replace("\r\n", "\n"):
        metadata["notes"] = notes
