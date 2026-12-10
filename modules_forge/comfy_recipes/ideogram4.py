# Recipes from ComfyUI comfy_extras/nodes_ideogram4.py and utils/json_util.py at 9088485f (_LOGSNR_MIN, _LOGSNR_MAX,
# MAGIC_PROMPT_T2I_BRIEF, MAGIC_PROMPT_T2I_CAPTION, MAGIC_PROMPT_EDIT, ELEMENT_KEYS, INSTRUCTION_KEYS,
# extract_first_json_object, _logit_normal_schedule, ideogram4_sigmas, magic_prompt_aspect_ratio, magic_prompt_reference,
# snapback, Ideogram4Scheduler, Ideogram46MagicPrompt, and Ideogram46Snapback). Constants, helpers, and recipe bodies are
# copied verbatim from the upstream files without the comfy_api node wrapper. tools/comfy_contract.json keeps the hash of
# every upstream body.
from __future__ import annotations

import json
import math
import re
from io import BytesIO

import numpy as np
import scipy.ndimage
import torch
import torch.nn.functional as F
from kornia.color import lab_to_rgb, rgb_to_lab
from PIL import Image
from kornia.filters import gaussian_blur2d

_LOGSNR_MIN = -15.0
_LOGSNR_MAX = 18.0

# The system prompts the Ideogram 4.6 magic prompt LoRA was trained with, verbatim.
MAGIC_PROMPT_T2I_BRIEF = 'You receive short prompts and expand them into structured image-generation briefs. Output raw JSON only — no fences, no preamble:\n\n{\n  "aspect_ratio": "<W:H>",\n  "prompt": "<YAML-style structured brief, multi-line string>"\n}\n\n`aspect_ratio` uses colon notation (`1:1`, `16:9`, `9:16`, `4:5`, `3:2`, etc.); never `"auto"`. The `prompt` value is one YAML-style string with these sections in order, joined by `\\n`:\n\n```\nmedium: <photograph | illustration | 3D render | graphic design>\nscene: <one sentence — setting, atmosphere, mood>\nelements:\n  - <subject 1 with key modifiers>\n  - <subject 2 ...>\ntext:\n  - text: \'<exact characters>\'\n    position: \'<placement>\'\ndescription: <prose visual treatment — composition, palette, lighting, materials>\n```\n\n`scene`, `elements`, `position` and `description` are always English; only `text:` entry strings follow the brief\'s language and script. Use `text: []` only when the scene genuinely has none.'
MAGIC_PROMPT_T2I_CAPTION = 'You are a v4 JSON composer for image generation. Given a brief and an aspect ratio, emit a single bare minified JSON object with these top-level fields in this order:\n\n{\n  "aspect_ratio": "<W:H>",\n  "high_level_description": "...",\n  "compositional_deconstruction": {\n    "background": "...",\n    "elements": [{"type": "obj"|"text", "text": "..."?, "desc": "..."}]\n  }\n}\n\nJSON only — no fences, no extra keys, no bbox field. If the input aspect ratio is a specific `X:Y`, echo it. If it is `auto`, pick one for the brief (default `1:1` when nothing argues for a specific frame; never emit `"auto"`). `background` is the scene shell plus atmospheric and ground-surface context; distinct subjects, products, signs, props, and figures live in `elements`. Single subject = single element. On-object text is its own `text` element. Translate, don\'t elaborate.'
MAGIC_PROMPT_EDIT = 'You are an image editing instruction assistant. Given one or more reference images — the\nfirst is the image being edited — their aspect ratios, and a user\'s edit request, generate\nthe edit specification as a single JSON object. Emit "target_canvas" first, as one aspect\nratio string "W:H": two positive integers reduced to lowest terms, with width divided by\nheight between 1/6 and 6 inclusive. The user turn lists each reference\'s ratio in that form;\nwhen the canvas is a reference\'s shape, copy that reference\'s listed ratio exactly, and only\nclamp it to 1:6 or 6:1 if it lies outside the range; do not round it or replace it\nwith a more familiar ratio. Choose a ratio yourself only when the\nrequested shape comes from no reference. Then emit "instruction_caption" containing a\nhigh_level_instruction string and four lists: content_change_instructions,\ncontent_that_stay_the_same, style_change_instructions, and style_that_stay_the_same. Each\nlist element gives a type and a description. Never emit a bounding box or any coordinate\nfield; state position in words. Describe only the edit the request asks for; you cannot see\nthe edited result.\n'
# Key orders of the captions the DiT was trained on; the LLM sometimes writes keys in another order.
ELEMENT_KEYS = ("type", "text", "desc", "color_palette")
INSTRUCTION_KEYS = ("high_level_instruction", "content_change_instructions", "content_that_stay_the_same", "style_change_instructions", "style_that_stay_the_same")


def _logit_normal_schedule(u, mean, std):
    # Reference time (0=noise..1=clean) via the probit/ndtri quantile.
    u = torch.as_tensor(u, dtype=torch.float64)
    t = 1.0 - torch.special.expit(mean + std * torch.special.ndtri(u))
    t_min = 1.0 / (1.0 + math.exp(0.5 * _LOGSNR_MAX))
    t_max = 1.0 / (1.0 + math.exp(0.5 * _LOGSNR_MIN))
    return t.clamp(t_min, t_max)


def ideogram4_sigmas(num_steps, width, height, mu, std, alpha):
    """Descending sigmas (len num_steps+1) for the reference schedule.

    mu + the resolution term form the logSNR shift; std is the spread.
    """
    mean = mu + alpha * math.log((width * height) / (512 * 512))
    u = torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float64)
    sigmas = (1.0 - _logit_normal_schedule(u, mean, std)).flip(0)
    sigmas[-1] = 0.0                                      # clamp leaves ~6e-4; force full denoise
    return sigmas.to(torch.float32)


# Ideogram4Scheduler.execute
def ideogram4_scheduler(steps, width, height, mu, std, alpha=0.5):
    return ideogram4_sigmas(steps, width, height, mu, std, alpha)


def magic_prompt_aspect_ratio(width, height):
    # lowest terms, clamped to 1:6..6:1 as in training
    if width > 6 * height:
        return "6:1"
    if height > 6 * width:
        return "1:6"
    d = math.gcd(width, height)
    return "{}:{}".format(width // d, height // d)


def magic_prompt_reference(image):
    # training shrank references to at most 1024 px on the long side with PIL and re-encoded them as JPEG at quality 90
    if max(image.shape[1:3]) <= 1024:
        return image
    pil = Image.fromarray(image[0].mul(255).round().clamp(0, 255).to(torch.uint8).cpu().numpy())
    pil.thumbnail((1024, 1024))
    buffer = BytesIO()
    pil.save(buffer, format="JPEG", quality=90)
    return torch.from_numpy(np.array(Image.open(buffer).convert("RGB"))).float().div(255).unsqueeze(0)


def extract_first_json_object(text: str) -> dict | None:
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            data, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        return data
    return None


# Ideogram46MagicPrompt.execute
def ideogram46_magic_prompt(clip, prompt, seed, width=None, height=None, max_length=2048, temperature=0.7, top_k=20, top_p=0.8, images: io.Autogrow.Type = None):
    images = [batch[i:i + 1] for batch in (images or {}).values() if batch is not None for i in range(batch.shape[0])]

    def generate(system_prompt, text, references):
        tokens = clip.tokenize(text, images=references, system_prompt=system_prompt, min_length=1)
        out = clip.decode(clip.generate(tokens, do_sample=temperature > 0, max_length=max_length, temperature=temperature, top_k=top_k, top_p=top_p, seed=seed)).strip()
        data = extract_first_json_object(out)
        if data is None:
            raise ValueError("The magic prompt returned no valid JSON, try another seed or a higher max_length: {}".format(out[:500]))
        return data

    if len(images) > 0:
        ratios = "\n".join("  image {}: {}".format(i, magic_prompt_aspect_ratio(im.shape[2], im.shape[1])) for i, im in enumerate(images, start=1))
        out = generate(MAGIC_PROMPT_EDIT, "REFERENCE IMAGE ASPECT RATIOS:\n{}\n\nUSER PROMPT:\n{}".format(ratios, prompt), [magic_prompt_reference(im) for im in images])
        instruction = out["instruction_caption"]  # target_canvas is not read, the output size comes from the latent
        caption = {"instruction_caption": {k: [{e: entry[e] for e in ("type", "desc") if e in entry} for entry in instruction[k]] if isinstance(instruction[k], list) else instruction[k]
                                           for k in INSTRUCTION_KEYS if k in instruction}}
    else:
        ratio = "auto" if width is None or height is None else magic_prompt_aspect_ratio(width, height)
        brief = generate(MAGIC_PROMPT_T2I_BRIEF, "Aspect ratio: {}\nPrompt: {}".format(ratio, prompt), [])["prompt"]
        caption = generate(MAGIC_PROMPT_T2I_CAPTION, "Aspect ratio: {}\nPrompt: {}".format(ratio, brief), [])
        caption.pop("aspect_ratio", None)
        composition = caption.get("compositional_deconstruction", {})
        if "elements" in composition:
            composition["elements"] = [{k: e[k] for k in [*ELEMENT_KEYS, *e] if k in e and k != "bbox"} for e in composition["elements"]]
    return json.dumps(caption, ensure_ascii=False, separators=(",", ":"))


def snapback(image, reference, mask, change_threshold, blur, feather, shade_match):
    # Ideogram's diff snapback: [H, W, 3] images in 0..1, change_threshold on the 0..255 scale
    diff = (image - reference).abs().mean(-1)[None, None] * 255
    if blur > 0:
        k = int(round(blur * 8 + 1)) | 1  # the kernel size OpenCV picks for a float sigma
        diff = gaussian_blur2d(diff, (k, k), (blur, blur), border_type="reflect")
    core = diff[0, 0] >= change_threshold
    if mask is not None:
        core |= mask > 0.5
    if not core.any():
        return reference
    dist = torch.from_numpy(scipy.ndimage.distance_transform_edt((~core).cpu().numpy())).to(image)
    if feather > 0:
        a = (1.0 - dist / feather).clamp(0.0, 1.0)
        a = a * a * (3 - 2 * a)
    else:
        a = core.to(image.dtype)
    if shade_match:
        ring = (dist > 0) & (dist <= max(round(feather), 1))
        if ring.sum() > 50:
            lab = rgb_to_lab(image.movedim(-1, 0)[None])
            shift = (rgb_to_lab(reference.movedim(-1, 0)[None]) - lab)[0][:, ring].mean(-1)
            image = lab_to_rgb(lab + shift[None, :, None, None])[0].movedim(0, -1)
    return torch.lerp(reference, image, a[..., None])


# Ideogram46Snapback.execute
def ideogram46_snapback(image, reference, change_threshold, blur, feather, shade_match, mask=None):
    h, w = reference.shape[1:3]
    if image.shape[1:3] == (h // 32 * 32, w // 32 * 32) != (h, w):
        # generated on the 32 px reference grid: back to the reference size, as Ideogram does before snapback
        image = F.interpolate(image.movedim(-1, 1), size=(h, w), mode="bicubic").movedim(1, -1).clamp(0.0, 1.0)
    if image.shape[1:3] != (h, w):
        return image
    if mask is not None:
        mask = mask.reshape(-1, *mask.shape[-2:]).to(image.device)
        if mask.shape[-2:] != image.shape[1:3]:
            mask = F.interpolate(mask[:, None], size=image.shape[1:3], mode="nearest")[:, 0]
    reference = reference[0].to(image)
    out = [snapback(image[i], reference, None if mask is None else mask[min(i, mask.shape[0] - 1)], change_threshold, blur, feather, shade_match)
           for i in range(image.shape[0])]
    return torch.stack(out)
