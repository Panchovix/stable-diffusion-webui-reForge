"""Extract generation settings from decoded NovelAI PNG/WebP/stealth metadata."""

import json
import math
import re


_WEIGHT_TOKEN = re.compile(
    r"""
    ([+-]?(?:\d+\.?\d*|\.\d+))::|
    ::|
    \{|
    \}|
    \[|
    \]|
    [^:\[\]{}\d.+\-]+|
    \d+|
    \.|
    [+\-]|
    :
    """,
    re.X,
)
_UNESCAPED_PARENS = re.compile(r"(?<!\\)([()])")
_MAX_COMMENT_BYTES = 8 * 1024**2
_BRACE_MULTIPLIER = 1.05
_CONCRETE_SCHEDULES = {"karras", "exponential", "polyexponential"}


def _decode_comment(value):
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and len(value) <= _MAX_COMMENT_BYTES and value.lstrip().startswith("{"):
        try:
            obj = json.loads(value)
        except (ValueError, RecursionError):
            return None
        if isinstance(obj, dict):
            return obj
    return None


def convert_nai_prompt(text: str) -> str:
    """Convert NovelAI emphasis syntax (w::...::, {}, []) into A1111/reForge syntax."""
    if not text:
        return ""

    runs: list[list] = []
    cur_weight = 1.0
    weight_set = False

    for match in _WEIGHT_TOKEN.finditer(text):
        token = match.group(0)
        weight_str = match.group(1)

        if token in ("{", "]"):
            cur_weight *= _BRACE_MULTIPLIER
        elif token in ("[", "}"):
            cur_weight /= _BRACE_MULTIPLIER
        elif token == "::":
            cur_weight = 1.0
        elif weight_str is not None:
            try:
                parsed = float(weight_str)
            except ValueError:
                parsed = 1.0
            cur_weight = parsed if math.isfinite(parsed) else 1.0
        else:
            if math.isclose(cur_weight, 1.0, abs_tol=1e-6):
                cur_weight = 1.0
            if weight_set and runs and math.isclose(runs[-1][1], cur_weight, abs_tol=1e-6):
                if re.search(r"^[^\s,]", token) and re.search(r"[^\s,]+$", runs[-1][0]):
                    token = " " + token
            runs.append([token, cur_weight])
            weight_set = False
            continue
        weight_set = True

    if not runs:
        return ""

    merged: list[list] = [runs[0]]
    for segment, weight in runs[1:]:
        if math.isclose(merged[-1][1], weight, abs_tol=1e-6):
            merged[-1][0] += segment
        else:
            merged.append([segment, weight])

    out = []
    for segment, weight in merged:
        escaped = _UNESCAPED_PARENS.sub(r"\\\1", segment)
        if math.isclose(weight, 1.0, abs_tol=1e-6):
            out.append(escaped)
        else:
            formatted = f"{weight:.5f}".rstrip("0").rstrip(".")
            if formatted in ("", "-0"):
                formatted = "0"
            out.append(f"({escaped}:{formatted})")
    return "".join(out)


def _extract_prompt(v4_obj, fallback):
    if isinstance(v4_obj, dict):
        caption = v4_obj.get("caption")
        if isinstance(caption, dict):
            base = caption.get("base_caption")
            if not isinstance(base, str):
                base = fallback if isinstance(fallback, str) else ""
            parts = []
            base_clean = base.strip()
            if base_clean:
                parts.append(convert_nai_prompt(base_clean))
            char_captions = caption.get("char_captions")
            if isinstance(char_captions, list):
                for entry in char_captions:
                    if not isinstance(entry, dict):
                        continue
                    char_text = entry.get("char_caption")
                    if isinstance(char_text, str) and char_text.strip():
                        parts.append(convert_nai_prompt(char_text.strip()))
            return "\n".join(parts)
    if isinstance(fallback, str):
        return convert_nai_prompt(fallback.strip())
    return None


def extract_novelai(items):
    """Return raw reForge fields from NovelAI metadata. The caller validates and formats them."""
    if not isinstance(items, dict) or items.get("Software") != "NovelAI":
        return {}
    comment = _decode_comment(items.get("Comment"))
    if not comment:
        return {}

    fallback_prompt = items.get("Description") if isinstance(items.get("Description"), str) else comment.get("prompt")
    prompt = _extract_prompt(comment.get("v4_prompt"), fallback_prompt)
    if not isinstance(prompt, str):
        return {}

    fallback_uc = comment.get("uc") if isinstance(comment.get("uc"), str) else ""
    negative = _extract_prompt(comment.get("v4_negative_prompt"), fallback_uc)

    fields = {
        "Prompt": prompt,
        "Negative prompt": negative if isinstance(negative, str) else "",
    }

    for src, dest in (
        ("steps", "Steps"),
        ("scale", "CFG scale"),
        ("seed", "Seed"),
        ("width", "Size-1"),
        ("height", "Size-2"),
        ("strength", "Denoising strength"),
    ):
        if src in comment and comment[src] is not None:
            fields[dest] = comment[src]

    raw_sampler = comment.get("sampler")
    is_ddim = False
    if isinstance(raw_sampler, str) and raw_sampler.strip():
        sampler = raw_sampler.strip().lower()
        if sampler.startswith("ddim"):
            fields["Sampler"] = "ddim"
            is_ddim = True
        else:
            fields["Sampler"] = sampler.replace("ancestral", "a")

    raw_sched = comment.get("noise_schedule")
    if not is_ddim and isinstance(raw_sched, str):
        sched = raw_sched.strip().lower()
        if sched in _CONCRETE_SCHEDULES:
            fields["Schedule type"] = sched

    return fields
