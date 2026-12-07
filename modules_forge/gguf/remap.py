# (c) City96 || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
# llama.cpp key names of ComfyUI-GGUF 6ea2651 (loader.py): qwen3 needs no permutation of q and k
LLAMA_SD_MAP = {
    "blk.": "model.layers.",
    "attn_norm": "input_layernorm",
    "attn_q_norm.": "self_attn.q_norm.",
    "attn_k_norm.": "self_attn.k_norm.",
    "attn_v_norm.": "self_attn.v_norm.",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_norm": "post_attention_layernorm",
    "token_embd": "model.embed_tokens",
    "output_norm": "model.norm",
    "output.weight": "lm_head.weight",
}
KEY_MAPS = {'qwen3': LLAMA_SD_MAP}
EMBEDDINGS = 'token_embd.weight'
LARGE_VOCAB = 64 * 1024


def sd_map_replace(raw_sd, key_map):
    sd = {}
    for k, v in raw_sd.items():
        for s, d in key_map.items():
            k = k.replace(s, d)
        sd[k] = v
    return sd


def text_encoder(sd, arch, dequantize=None):
    if dequantize is not None and EMBEDDINGS in sd and sd[EMBEDDINGS].shape[0] >= LARGE_VOCAB:
        sd = dict(sd, **{EMBEDDINGS: dequantize(sd[EMBEDDINGS])})
    return sd_map_replace(sd, KEY_MAPS[arch])
