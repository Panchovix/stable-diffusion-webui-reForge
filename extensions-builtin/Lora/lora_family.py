"""Conservative LoRA family hints from safetensors tensor descriptors."""

import re


_PAIR_SUFFIXES = {
    ".lora_A": ".lora_B",
    ".lora_A.weight": ".lora_B.weight",
    ".lora_A.default.weight": ".lora_B.default.weight",
    ".lora_down.weight": ".lora_up.weight",
    ".lora.down.weight": ".lora.up.weight",
    "_lora.down.weight": "_lora.up.weight",
}
_PAIR_SUFFIX = re.compile("(?:" + "|".join(re.escape(s) for s in _PAIR_SUFFIXES) + ")$")
_SD_CROSS_ATTN = re.compile(
    r"(?:diffusion_model[._]|lora_unet_|lycoris_|unet\.)?"
    r"(?:input_blocks|middle_block|output_blocks|down_blocks|mid_block|up_blocks)"
    r"[._].+[._]attn2[._](?:processor[._])?to_[kv]$"
)
_SD_CONTEXT = {
    768: ("SD1", (320, 640, 1280)),
    1024: ("SD2", (320, 640, 1280)),
    1280: ("SDXL", (384, 768, 1536)),  # SDXL refiner
    2048: ("SDXL", (320, 640, 1280)),
}

# Anima and Cosmos Predict2 2B have these same transformer blocks.
_SHARED_BLOCK = re.compile(r"blocks_(?:[0-9]|1[0-9]|2[0-7])_(.+)$")
_SHARED_BLOCK_SHAPES = {
    f"adaln_modulation_{layer}_{index}": dimensions
    for layer in ("self_attn", "cross_attn", "mlp")
    for index, dimensions in ((1, (2048, 256)), (2, (256, 6144)))
} | {
    "cross_attn_k_proj": (1024, 2048),
    "cross_attn_v_proj": (1024, 2048),
    "cross_attn_q_proj": (2048, 2048),
    "cross_attn_output_proj": (2048, 2048),
    "self_attn_k_proj": (2048, 2048),
    "self_attn_v_proj": (2048, 2048),
    "self_attn_q_proj": (2048, 2048),
    "self_attn_output_proj": (2048, 2048),
    "mlp_layer1": (2048, 8192),
    "mlp_layer2": (8192, 2048),
}
_ANIMA_ADAPTER = re.compile(r"llm_adapter_blocks_[0-5]_(.+)$")
_ANIMA_ADAPTER_SHAPES = {
    f"{attention}_{projection}_proj": (1024, 1024)
    for attention in ("self_attn", "cross_attn")
    for projection in ("k", "q", "v", "o")
} | {"mlp_0": (1024, 4096), "mlp_2": (4096, 1024)}
_SHARED_FAMILIES = ("Anima", "CosmosT2IPredict2", "CosmosI2VPredict2")


def _linear_pair_dimensions(down, up):
    down = down.get("shape") if isinstance(down, dict) else None
    up = up.get("shape") if isinstance(up, dict) else None
    if not isinstance(down, list) or not isinstance(up, list) or len(down) != 2 or len(up) != 2:
        return None
    if not all(type(dimension) is int and dimension > 0 for dimension in (*down, *up)) or down[0] != up[1]:
        return None
    return down[1], up[0]


def detect_tensor_family(header):
    """Return a family or compatible families, using complete low-rank pairs."""
    sd_families = set()
    shared_layers = set()
    anima_specific = False
    shared_keys = {"__metadata__"}
    for key, tensor in header.items():
        suffix = _PAIR_SUFFIX.search(key)
        if suffix is None:
            continue
        stem = key[:suffix.start()]
        up_key = stem + _PAIR_SUFFIXES[suffix[0]]
        dimensions = _linear_pair_dimensions(tensor, header.get(up_key))
        if dimensions is None:
            continue

        if _SD_CROSS_ATTN.fullmatch(stem):
            version, outputs = _SD_CONTEXT.get(dimensions[0], (None, ()))
            if dimensions[1] in outputs:
                sd_families.add(version)

        normalized = stem.removeprefix("diffusion_model.").removeprefix("lora_unet_").replace(".", "_")
        adapter = _ANIMA_ADAPTER.fullmatch(normalized)
        if adapter and _ANIMA_ADAPTER_SHAPES.get(adapter[1]) == dimensions:
            anima_specific = True
            continue
        block = _SHARED_BLOCK.fullmatch(normalized)
        if block and _SHARED_BLOCK_SHAPES.get(block[1]) == dimensions:
            shared_layers.add(block[1])
            shared_keys.update((key, up_key, stem + ".alpha"))

    shared_signature = (
        bool(shared_layers.intersection(("cross_attn_k_proj", "cross_attn_v_proj")))
        and any(layer.startswith(("mlp_", "adaln_modulation_")) for layer in shared_layers)
    )
    if sd_families:
        if len(sd_families) == 1 and not anima_specific and not shared_signature:
            return sd_families.pop(), ()
    elif anima_specific:
        return "Anima", ()
    elif shared_signature and shared_keys.issuperset(header):
        return None, _SHARED_FAMILIES
    return None, ()
