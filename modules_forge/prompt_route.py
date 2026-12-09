import re

from modules import prompt_parser

PROBE = '(reforge:1.5) x'
re_break = re.compile(r'\s*\bBREAK\b\s*')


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
    # each BREAK goes through parse_prompt_attention as a private use character and comes back as written, with no weight
    marks = {chr(0xE000 + k): mark for k, mark in enumerate(re_break.findall(prompt))}
    parts = re_break.split(prompt)
    prompt = parts[0] + ''.join(mark + part for mark, part in zip(marks, parts[1:]))
    text = ''
    for segment, weight in prompt_parser.parse_prompt_attention(prompt):
        for part in re.split(f"([{''.join(marks)}])", segment) if marks else [segment]:
            if part in marks:
                text += marks[part]
            elif part:
                text += escape(part) if weight == 1.0 else f'({escape(part)}:{weight!r})'
    return text


def text(route, prompt):
    return serialize(prompt) if route == 'weighted' else prompt


def encode(clip, route, prompt):
    from modules_forge import forge_memory
    with forge_memory.match_inference_mode(clip):
        return clip.encode_from_tokens_scheduled(clip.tokenize(text(route, prompt)))


def schedule(route, prompt, steps, old_scheduling=False):
    if route != 'weighted':
        return [[steps, prompt]]
    return prompt_parser.get_learned_conditioning_prompt_schedules([prompt], steps, None, old_scheduling)[0]


def encode_schedule(clip, route, prompt, steps, old_scheduling=False, encoder=None):
    encoded, out = {}, []
    for end, part in schedule(route, prompt, steps, old_scheduling):
        if part not in encoded:
            encoded[part] = (encoder or encode)(clip, route, part)
        out.append((end, [[cond, dict(extra)] for cond, extra in encoded[part]]))
    return out


def subprompts(prompt):
    if not prompt_parser.re_AND.search(prompt):
        return None
    indexes, texts, _ = prompt_parser.get_multicond_prompt_list([prompt])
    return [(texts[index], weight) for index, weight in indexes[0]]


def encode_prompt(clip, route, prompt, steps, old_scheduling=False, encoder=None):
    parts = subprompts(prompt)
    if parts is None or sum(weight for _, weight in parts) <= 0:
        return [encode_schedule(clip, route, prompt, steps, old_scheduling, encoder)]
    out = []
    for part, weight in parts:
        scheduled = encode_schedule(clip, route, part, steps, old_scheduling, encoder)
        for _, extra in flat([scheduled]):
            extra['strength'] = weight
        out.append(scheduled)
    return out


def flat(schedules):
    return [entry for scheduled in schedules for _, entries in scheduled for entry in entries]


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


def notices(route, name, prompt, negative=''):
    out = []
    parts = subprompts(prompt)
    if parts is not None:
        total = sum(weight for _, weight in parts)
        out.append(f'{name} splits the prompt at AND into {len(parts)} parts weighted as in A1111, one pass of the model each: write and in lower case to keep the word' if total > 0 else
                   f'{name} takes AND as text: the weights of its parts add up to {total:g}')
    if prompt_parser.re_AND.search(negative):
        out.append(f'{name} takes AND in the negative prompt as text')
    if re_break.search(prompt) or re_break.search(negative):
        out.append(f'{name} takes BREAK as text: it only splits prompts for CLIP')
    if route == 'literal' and any(weight != 1.0 and (segment, weight) != ('BREAK', -1) for text in (prompt, negative) for segment, weight in prompt_parser.parse_prompt_attention(text)):
        out.append(f'{name} passes the prompt to its text encoder as written: A1111 emphasis and prompt editing do not apply')
    return out
