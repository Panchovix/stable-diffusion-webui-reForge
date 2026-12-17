import networks

list_available_loras = networks.list_available_networks

_LIVE_NETWORK_ATTRS = {
    "available_loras": "available_networks",
    "available_lora_aliases": "available_network_aliases",
    "available_lora_hash_lookup": "available_network_hash_lookup",
    "forbidden_lora_aliases": "forbidden_network_aliases",
    "loaded_loras": "loaded_networks",
}


def __getattr__(name):
    target = _LIVE_NETWORK_ATTRS.get(name)
    if target is not None:
        return getattr(networks, target)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LIVE_NETWORK_ATTRS))
