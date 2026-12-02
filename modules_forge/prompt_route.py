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


def schedule(route, prompt, steps, old_scheduling=False):
    if route != 'weighted':
        return [[steps, prompt]]
    return prompt_parser.get_learned_conditioning_prompt_schedules([prompt], steps, None, old_scheduling)[0]


def encode_schedule(clip, route, prompt, steps, old_scheduling=False):
    encoded, out = {}, []
    for end, part in schedule(route, prompt, steps, old_scheduling):
        if part not in encoded:
            encoded[part] = encode(clip, route, part)
        out.append((end, [[cond, dict(extra)] for cond, extra in encoded[part]]))
    return out


def flat(scheduled):
    return [entry for _, entries in scheduled for entry in entries]


def set_ranges(scheduled, sigmas):
    # A1111 uses the part ending at step N up to step N included: the edge sits between sigmas N and N + 1
    last = len(sigmas) - 1
    edges = [(float(sigmas[min(end, last)]) + float(sigmas[min(end + 1, last)])) / 2 for end, _ in scheduled[:-1]]
    for k, (_, entries) in enumerate(scheduled):
        for _, extra in entries:
            if k > 0:
                extra['timestep_start'] = edges[k - 1]
            if k < len(edges):
                extra['timestep_end'] = edges[k]


def notices(route, name, *prompts):
    marks = sorted({mark for prompt in prompts for mark in re_marks.findall(prompt)})
    out = [f'{name} takes AND as text: composable prompts do not apply to native families yet' if mark == 'AND' else
           f'{name} takes BREAK as text: it only splits prompts for CLIP' for mark in marks]
    if route == 'literal' and any(weight != 1.0 and (segment, weight) != ('BREAK', -1) for prompt in prompts for segment, weight in prompt_parser.parse_prompt_attention(prompt)):
        out.append(f'{name} passes the prompt to its text encoder as written: A1111 emphasis and prompt editing do not apply')
    return out
