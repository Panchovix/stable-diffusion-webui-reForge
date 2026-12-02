import re

from modules import prompt_parser

PROBE = '(reforge:1.5) x'
re_marks = re.compile(r'\b(AND|BREAK)\b')


def token_weights(tokens):
    for stream in tokens.values():
        if isinstance(stream, list):
            for batch in stream:
                for token in batch:
                    yield token[1]


def probe(clip):
    return 'weighted' if any(weight != 1.0 for weight in token_weights(clip.tokenize(PROBE))) else 'literal'


def route(sd_model):
    family = sd_model.family
    if family.text_route is None:
        family.text_route = probe(sd_model.forge_objects.clip)
    return family.text_route


def escape(text):
    return text.replace('(', '\\(').replace(')', '\\)')


def serialize(prompt):
    text, after_break = '', False
    for segment, weight in prompt_parser.parse_prompt_attention(prompt):
        if segment == 'BREAK' and weight == -1:
            text += ' BREAK' if text else 'BREAK'
            after_break = True
        elif segment:
            text += (' ' if after_break else '') + (escape(segment) if weight == 1.0 else f'({escape(segment)}:{weight!r})')
            after_break = False
    return text


def text(route, prompt):
    return serialize(prompt) if route == 'weighted' else prompt


def encode(clip, route, prompt):
    return clip.encode_from_tokens_scheduled(clip.tokenize(text(route, prompt)))


def notices(route, name, *prompts):
    marks = sorted({mark for prompt in prompts for mark in re_marks.findall(prompt)})
    out = [f'{name} takes AND as text: composable prompts do not apply to native families yet' if mark == 'AND' else
           f'{name} takes BREAK as text: it only splits prompts for CLIP' for mark in marks]
    if route == 'literal' and any(weight != 1.0 and (segment, weight) != ('BREAK', -1) for prompt in prompts for segment, weight in prompt_parser.parse_prompt_attention(prompt)):
        out.append(f'{name} passes the prompt to its text encoder as written: A1111 emphasis and prompt editing do not apply')
    return out
