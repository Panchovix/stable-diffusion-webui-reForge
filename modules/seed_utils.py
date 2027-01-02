"""Translate seed labels to ordinary integer seeds before sampling."""

import zlib


def parse_seed(value):
    """Keep numbers numeric and preserve the exact text of labels for display."""
    if not isinstance(value, str):
        return value
    if not value.strip():
        return -1
    try:
        return int(value)
    except ValueError:
        return value


def normalize_seed(value) -> int:
    """Resolve a label like comfy.utils.string_to_seed on UTF-8 bytes."""
    value = parse_seed(value)
    if isinstance(value, str):
        return zlib.crc32(value.encode("utf-8"))
    return -1 if value is None else int(value)


def set_seed(p, value, *, variation=False):
    """Replace the number and its optional source label together."""
    value = parse_seed(value)
    key = "subseed" if variation else "seed"
    setattr(p, key, normalize_seed(value))
    setattr(p, key + "_text", value if isinstance(value, str) else None)


def resolve_text_seeds(p):
    """Handle API inputs and script overrides without touching lists or rerolling -1."""
    if isinstance(p.seed, str):
        set_seed(p, p.seed)
    if isinstance(p.subseed, str):
        set_seed(p, p.subseed, variation=True)


def seed_for_display(params, *, variation=False):
    """Use the actual number when a batch offset or an edit changed the seed."""
    key = "Variation seed" if variation else "Seed"
    value = params.get(key, -1)
    text = parse_seed(params.get(key + " text"))
    if isinstance(text, str) and parse_seed(value) == normalize_seed(text):
        return text
    return value
