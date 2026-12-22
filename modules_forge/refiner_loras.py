"""Parse and apply LoRA changes to the refiner's extra-network activation."""

import math
import os
import sys
from copy import deepcopy
from typing import NamedTuple

from modules import extra_networks


class _Rule(NamedTuple):
    operation: str
    name: str
    value: str | float | None = None


def _rule_name(text, line_number):
    name = text.strip()
    if not name or any(char in name for char in ":=<>"):
        raise ValueError(f"Line {line_number}: invalid LoRA name {name!r}")
    return name


def _addition(line, line_number):
    name, separator, weight_text = line.partition("+")
    while separator:
        try:
            weight = float(weight_text)
        except ValueError:
            # A plus can be part of the name or the numeric weight.
            fragment, separator, weight_text = weight_text.partition("+")
            name += "+" + fragment
            continue
        if not math.isfinite(weight):
            raise ValueError(f"Line {line_number}: LoRA weight must be finite")
        return _Rule("add", _rule_name(name, line_number), weight)
    raise ValueError(f"Line {line_number}: expected -Name, Old=New, or Name+weight")


def parse_rules(text: str | None) -> tuple[_Rule, ...]:
    """Parse one rule per line. Remove first, replace in order, then append in order.

    Use -Name to remove a LoRA, -* to remove all base LoRAs, Old=New to
    replace a LoRA while retaining all of its arguments, or Name+weight to add one.
    """
    if text is None:
        return ()
    if not isinstance(text, str):
        raise ValueError("LoRA rules must be text")

    rules = []
    for line_number, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        if "=" in line:
            before, after = line.split("=", 1)
            rules.append(_Rule("replace", _rule_name(before, line_number), _rule_name(after, line_number)))
        elif line.startswith("-"):
            rules.append(_Rule("remove", _rule_name(line[1:], line_number)))
        else:
            rules.append(_addition(line, line_number))

    return tuple(rules)


def _catalog_lookup():
    # Importing networks starts a catalog scan. Use only its published data.
    catalog = sys.modules.get("networks")
    registered = getattr(catalog, "available_networks", {})
    aliases = getattr(catalog, "available_network_aliases", {})
    forbidden = getattr(catalog, "forbidden_network_aliases", {})
    exact = {name: (name, entry) for name, entry in registered.items()}
    exact.update((name, (name, entry)) for name, entry in aliases.items() if name.lower() not in forbidden)

    folded = {}

    def add_spelling(spelling, resolved):
        key = spelling.casefold()
        if key not in folded:
            folded[key] = resolved
        elif folded[key] is not None and folded[key][1] is not resolved[1]:
            folded[key] = None

    for name, resolved in exact.items():
        add_spelling(name, resolved)
    for name, entry in registered.items():
        filename = getattr(entry, "filename", None)
        if filename and exact[name][1] is entry:
            add_spelling(os.path.basename(filename), exact[name])

    def resolve(name):
        return exact.get(name) or folded.get(name.casefold())

    return resolve


def apply_rules(extra_network_data, rules: tuple[_Rule, ...]):
    """Return a mutable activation mapping independent of the base prompt's data."""
    result = deepcopy(dict(extra_network_data or {}))
    if not rules:
        return result

    removed = tuple(rule.name for rule in rules if rule.operation == "remove")
    replacements = tuple((rule.name, rule.value) for rule in rules if rule.operation == "replace")
    additions = tuple((rule.name, rule.value) for rule in rules if rule.operation == "add")
    lookup = _catalog_lookup()

    def matches(first, second):
        if first == second:
            return True
        left, right = lookup(first), lookup(second)
        if left is None and right is None:
            return first.casefold() == second.casefold()
        return left is not None and right is not None and left[1] is right[1]

    def activation_name(name):
        resolved = lookup(name)
        return resolved[0] if resolved is not None else name

    lora = extra_networks.extra_network_registry.get("lora")
    last_lora_key = "lora"
    for key, entries in result.items():
        if key != "lora" and (
            lora is None
            or extra_networks.extra_network_registry.get(key, extra_networks.extra_network_aliases.get(key)) is not lora
        ):
            continue
        last_lora_key = key
        if "*" in removed:
            result[key] = []
            continue

        updated = []
        for params in entries:
            if not params.positional or not isinstance(params.positional[0], str):
                updated.append(params)
                continue
            original = name = params.positional[0]
            if any(matches(name, rule_name) for rule_name in removed):
                continue
            for before, after in replacements:
                if matches(name, before):
                    name = activation_name(after)
            if name != original:
                params.items[params.items.index(original)] = name
                params = extra_networks.ExtraNetworkParams(params.items)
                # The original tag is still the one printed in an AND subprompt.
                params.refiner_source_name = original
            updated.append(params)
        result[key] = updated

    if additions:
        result.setdefault(last_lora_key, []).extend(
            extra_networks.ExtraNetworkParams([activation_name(name), weight]) for name, weight in additions
        )

    return result
