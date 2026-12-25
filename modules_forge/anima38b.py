"""Native Anima 3.8B support (Qwen3.5 4B hybrid encoder, CrossAdapter v1, Semantic Connector v2).

Model definitions and connector math follow the MIT-licensed reference
implementation in GumGum10/comfyui-anima-3-8B, adapted to load cleanly inside
reForge's native pipeline with instance-scoped hooks and zero modifications to
vendored ComfyUI modules.
"""

from __future__ import annotations

import json
import logging
import math
import os
import struct
import types
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

import comfy.conds
import comfy.model_base
import comfy.model_management
import comfy.ops
import comfy.patcher_extension
import comfy.sd
import comfy.sd1_clip
import comfy.utils
from comfy.ldm.anima.model import Attention
from comfy.supported_models_base import ClipTarget

logger = logging.getLogger(__name__)

BUNDLE_ARCHITECTURE = "anima_3_8b_semantic_connector_v2_bundle"
BUNDLE_FORMAT = "1"
CONNECTOR_PREFIX = "net.anima_v2_connector."
V1_ARCHITECTURE = "anima_progressive_qwen35_cross_adapter_v1"
V2_ARCHITECTURE = "anima_qwen35_quality_anchored_semantic_connector_v2"
SUPPORTED_ADAPTER_ARCHITECTURES = (V1_ARCHITECTURE, V2_ARCHITECTURE)
LAYER_INDICES = (7, 15, 23, 31)
RUN_WINDOW = 64

_QWEN35_CACHE: dict[str, object] = {"key": None, "clip": None}
_STANDALONE_ADAPTER_CACHE: dict[str, object] = {"key": None, "adapter": None}
_V2_RUNS: dict[int, _V2AdapterRun] = {}
_V2_RUN_COUNTER = [0]


def _read_safetensors_header(path: str) -> dict | None:
    if not path or not path.lower().endswith((".safetensors", ".sft")):
        return None
    try:
        with open(path, "rb", buffering=0) as f:
            head = f.read(8)
            if len(head) != 8:
                return None
            size = struct.unpack("<Q", head)[0]
            if size <= 0 or size > comfy.utils._SAFETENSORS_MAX_HEADER_SIZE:
                return None
            data = bytearray()
            while len(data) < size:
                chunk = f.read(size - len(data))
                if not chunk:
                    return None
                data += chunk
            header = json.loads(data)
            return header if isinstance(header, dict) else None
    except (OSError, ValueError, struct.error):
        return None


def is_v2_bundle(sd: dict, metadata: dict | None) -> bool:
    """Return True if checkpoint state_dict/metadata carries a bundled Semantic Connector v2."""
    meta = metadata or {}
    if meta.get("architecture") == BUNDLE_ARCHITECTURE and meta.get("anima_v2_bundle_format") == BUNDLE_FORMAT:
        return True
    prefix = meta.get("anima_v2_connector_prefix", CONNECTOR_PREFIX)
    return any(isinstance(k, str) and k.startswith(prefix) for k in sd)


def split_v2_bundle(sd: dict, metadata: dict | None) -> tuple[dict, dict]:
    """Separate bundled Semantic Connector v2 tensors from Anima DiT state dict."""
    meta = metadata or {}
    prefix = meta.get("anima_v2_connector_prefix", CONNECTOR_PREFIX)
    clean_sd = {}
    connector_state = {}
    for key, value in sd.items():
        if key.startswith(prefix):
            connector_state[key[len(prefix):]] = value
        else:
            clean_sd[key] = value
    if not connector_state:
        raise RuntimeError("Bundled Anima 3.8B v2 checkpoint contains no connector tensors.")
    return clean_sd, connector_state


def is_qwen35_4b_header(header: dict) -> bool:
    """Return True if a safetensors header matches the Qwen3.5 4B hybrid text encoder."""
    if not isinstance(header, dict):
        return False
    emb = header.get("embed_tokens.weight")
    norm0 = header.get("norm.0.weight")
    return (
        "layers.0.linear_attn.A_log" in header
        and isinstance(emb, dict)
        and emb.get("shape") == [248320, 2560]
        and isinstance(norm0, dict)
        and norm0.get("shape") == [1024, 2560]
    )


def _walk_safetensors(roots: Sequence[str]):
    seen = set()
    for root in roots:
        if not os.path.isdir(root):
            continue
        for base, dirs, names in os.walk(root, followlinks=True):
            dirs.sort()
            for name in sorted(names):
                if not name.lower().endswith((".safetensors", ".sft")):
                    continue
                path = os.path.join(base, name)
                real = os.path.realpath(path)
                if real in seen:
                    continue
                seen.add(real)
                yield name, path


def find_qwen35_4b() -> str | None:
    """Locate Qwen3.5 4B safetensors under configured text_encoder model directories."""
    from modules_forge import role_loader

    matches = []
    for name, path in _walk_safetensors(role_loader.role_roots("text_encoder")):
        header = _read_safetensors_header(path)
        if header is not None and is_qwen35_4b_header(header):
            matches.append((name, path))
    if not matches:
        return None
    for name, path in matches:
        if name.lower() == "qwen35_4b.safetensors":
            return path
    markers = ("qwen35_4b", "qwen3.5-4b", "qwen3_5_4b")
    for name, path in matches:
        lower = name.lower()
        if any(m in lower for m in markers):
            return path
    return matches[0][1]


def find_adapters() -> dict[str, str]:
    """Return {filename: full_path} for standalone Anima 3.8B adapters in text_encoder dirs."""
    from modules_forge import role_loader

    found: dict[str, str] = {}
    for name, path in _walk_safetensors(role_loader.role_roots("text_encoder")):
        header = _read_safetensors_header(path)
        if header is None:
            continue
        meta = header.get("__metadata__") or {}
        arch = meta.get("architecture")
        if arch not in SUPPORTED_ADAPTER_ARCHITECTURES:
            continue
        keys = [k for k in header.keys() if k != "__metadata__"]
        if any(k.startswith("dit_blocks.") for k in keys):
            continue
        if arch == V1_ARCHITECTURE and any(
            k.startswith(("timestep_gates.", "anchor_deviation")) for k in keys
        ):
            continue
        if name not in found:
            found[name] = path
    return dict(sorted(found.items(), key=lambda kv: kv[0].casefold()))


def clear_cache() -> None:
    """Release cached Qwen3.5 4B encoder and standalone adapters from memory/VRAM."""
    clip = _QWEN35_CACHE.get("clip")
    if clip is not None:
        try:
            comfy.model_management.unload_model_and_clones(
                clip.patcher, unload_additional_models=False, all_devices=True
            )
        except Exception:
            pass
    _QWEN35_CACHE["key"] = None
    _QWEN35_CACHE["clip"] = None
    _STANDALONE_ADAPTER_CACHE["key"] = None
    _STANDALONE_ADAPTER_CACHE["adapter"] = None


# ---------------------------------------------------------------------------
# Qwen3.5 4B hybrid text encoder
# ---------------------------------------------------------------------------


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


class RMSNorm(nn.Module):
    """Standard RMSNorm used inside Qwen3.5 GatedDeltaNet output norm."""

    def __init__(self, dim: int, eps: float = 1e-6, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, device=device, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        y = y * self.weight.to(device=y.device, dtype=torch.float32)
        return y.to(dtype=x.dtype)


class Qwen35RMSNorm(nn.Module):
    """Qwen3.5 RMSNorm whose checkpoint weights store delta offsets around 1.0."""

    def __init__(self, dim: int, eps: float = 1e-6, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim, device=device, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        y = y * (1.0 + self.weight.to(device=y.device, dtype=torch.float32))
        return y.to(dtype=x.dtype)


class SSMBlock(nn.Module):
    """Qwen3.5 GatedDeltaNet linear-attention block."""

    def __init__(
        self,
        hidden_size: int = 2560,
        d_inner: int = 8192,
        n_groups: int = 32,
        d_gate: int = 4096,
        conv_kernel: int = 4,
        norm_dim: int = 128,
        device=None,
        dtype=None,
        ops=None,
    ):
        super().__init__()
        del d_inner, d_gate
        ops = ops or comfy.ops.disable_weight_init
        self.num_v_heads = n_groups
        self.num_k_heads = 16
        self.head_k_dim = norm_dim
        self.head_v_dim = norm_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.in_proj_qkv = ops.Linear(hidden_size, self.conv_dim, bias=False, device=device, dtype=dtype)
        self.in_proj_z = ops.Linear(hidden_size, self.value_dim, bias=False, device=device, dtype=dtype)
        self.in_proj_a = ops.Linear(hidden_size, self.num_v_heads, bias=False, device=device, dtype=dtype)
        self.in_proj_b = ops.Linear(hidden_size, self.num_v_heads, bias=False, device=device, dtype=dtype)
        self.conv1d = ops.Conv1d(
            self.conv_dim,
            self.conv_dim,
            conv_kernel,
            groups=self.conv_dim,
            padding=conv_kernel - 1,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.out_proj = ops.Linear(self.value_dim, hidden_size, bias=False, device=device, dtype=dtype)
        self.norm = RMSNorm(self.head_v_dim, device=device, dtype=dtype)
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads, device=device, dtype=dtype))
        self.dt_bias = nn.Parameter(torch.zeros(self.num_v_heads, device=device, dtype=dtype))

    @staticmethod
    def _delta_rule_scan(query, key, value, g, beta):
        initial_dtype = query.dtype
        query = _l2norm(query, dim=-1).transpose(1, 2).contiguous().float()
        key = _l2norm(key, dim=-1).transpose(1, 2).contiguous().float()
        value = value.transpose(1, 2).contiguous().float()
        beta = beta.transpose(1, 2).contiguous().float()
        g = g.transpose(1, 2).contiguous().float()

        batch, heads, seq_len, k_dim = key.shape
        v_dim = value.shape[-1]
        query = query * (1.0 / (k_dim ** 0.5))
        state = torch.zeros(batch, heads, k_dim, v_dim, device=query.device, dtype=torch.float32)
        outputs = []
        for i in range(seq_len):
            q_t = query[:, :, i]
            k_t = key[:, :, i]
            v_t = value[:, :, i]
            g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
            beta_t = beta[:, :, i].unsqueeze(-1)
            state = state * g_t
            kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
            delta = (v_t - kv_mem) * beta_t
            state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
            outputs.append((state * q_t.unsqueeze(-1)).sum(dim=-2))
        return torch.stack(outputs, dim=2).transpose(1, 2).contiguous().to(initial_dtype)

    def forward(self, hidden_states: torch.Tensor, attention_mask=None) -> torch.Tensor:
        if attention_mask is not None and attention_mask.shape[1] > 1 and attention_mask.shape[0] > 1:
            hidden_states = hidden_states * attention_mask[:, :, None].to(dtype=hidden_states.dtype)

        batch, seq_len, _ = hidden_states.shape
        z = self.in_proj_z(hidden_states).reshape(batch, seq_len, self.num_v_heads, self.head_v_dim)
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :seq_len]).transpose(1, 2)
        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(batch, seq_len, self.num_k_heads, self.head_k_dim)
        key = key.reshape(batch, seq_len, self.num_k_heads, self.head_k_dim)
        value = value.reshape(batch, seq_len, self.num_v_heads, self.head_v_dim)

        beta = self.in_proj_b(hidden_states).sigmoid()
        a_log = self.A_log.to(device=hidden_states.device, dtype=torch.float32)
        dt_bias = self.dt_bias.to(device=hidden_states.device, dtype=torch.float32)
        g = -a_log.exp() * F.softplus(self.in_proj_a(hidden_states).float() + dt_bias)

        repeat = self.num_v_heads // self.num_k_heads
        if repeat > 1:
            query = query.repeat_interleave(repeat, dim=2)
            key = key.repeat_interleave(repeat, dim=2)

        y = self._delta_rule_scan(query, key, value, g, beta)
        y = self.norm(y.reshape(-1, self.head_v_dim))
        y = y * F.silu(z.reshape(-1, self.head_v_dim).float()).to(y.dtype)
        return self.out_proj(y.reshape(batch, seq_len, self.value_dim))


def _apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    x_rot = x[..., :rotary_dim]
    x_pass = x[..., rotary_dim:]
    x1 = x_rot[..., : rotary_dim // 2]
    x2 = x_rot[..., rotary_dim // 2 :]
    rotated = torch.cat((-x2, x1), dim=-1)
    x_embed = (x_rot * cos) + (rotated * sin)
    return torch.cat((x_embed, x_pass), dim=-1)


def _precompute_freqs_cis(head_dim: int, max_seq_len: int, theta: float = 10000000.0, device=None, dtype=None):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos().unsqueeze(0).unsqueeze(0).repeat(1, 1, 1, 2)
    sin = freqs.sin().unsqueeze(0).unsqueeze(0).repeat(1, 1, 1, 2)
    if dtype is not None:
        cos = cos.to(dtype)
        sin = sin.to(dtype)
    return cos, sin


class GatedSelfAttention(nn.Module):
    """Self-attention block with gated Q projection."""

    def __init__(
        self,
        hidden_size: int = 2560,
        num_heads: int = 16,
        num_kv_heads: int = 4,
        head_dim: int = 256,
        device=None,
        dtype=None,
        ops=None,
    ):
        super().__init__()
        ops = ops or comfy.ops.disable_weight_init
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.gqa_ratio = num_heads // num_kv_heads
        self.inner_dim = num_heads * head_dim

        self.q_proj = ops.Linear(hidden_size, 2 * self.inner_dim, bias=False, device=device, dtype=dtype)
        self.k_proj = ops.Linear(hidden_size, num_kv_heads * head_dim, bias=False, device=device, dtype=dtype)
        self.v_proj = ops.Linear(hidden_size, num_kv_heads * head_dim, bias=False, device=device, dtype=dtype)
        self.o_proj = ops.Linear(self.inner_dim, hidden_size, bias=False, device=device, dtype=dtype)

        self.q_norm = Qwen35RMSNorm(head_dim, device=device, dtype=dtype)
        self.k_norm = Qwen35RMSNorm(head_dim, device=device, dtype=dtype)

    def forward(self, hidden_states: torch.Tensor, attention_mask=None, freqs_cis=None) -> torch.Tensor:
        b, l, _ = hidden_states.shape
        qg = self.q_proj(hidden_states).view(b, l, self.num_heads, self.head_dim * 2)
        q, gate = qg.chunk(2, dim=-1)
        gate = gate.reshape(b, l, self.inner_dim)

        q = self.q_norm(q.view(b, l, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(b, l, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(b, l, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if freqs_cis is not None:
            cos, sin = freqs_cis
            q = _apply_rotary_emb(q, cos, sin)
            k = _apply_rotary_emb(k, cos, sin)

        k = k.repeat_interleave(self.gqa_ratio, dim=1)
        v = v.repeat_interleave(self.gqa_ratio, dim=1)

        attn_mask = attention_mask.to(dtype=q.dtype) if attention_mask is not None else None
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=(attention_mask is None))
        attn_out = attn_out.transpose(1, 2).reshape(b, l, self.inner_dim) * torch.sigmoid(gate)
        return self.o_proj(attn_out)


class Qwen35MLP(nn.Module):
    """SwiGLU MLP block."""

    def __init__(self, hidden_size: int = 2560, intermediate_size: int = 9216, device=None, dtype=None, ops=None):
        super().__init__()
        ops = ops or comfy.ops.disable_weight_init
        self.gate_proj = ops.Linear(hidden_size, intermediate_size, bias=False, device=device, dtype=dtype)
        self.up_proj = ops.Linear(hidden_size, intermediate_size, bias=False, device=device, dtype=dtype)
        self.down_proj = ops.Linear(intermediate_size, hidden_size, bias=False, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class HybridBlock(nn.Module):
    """Single Qwen3.5 hybrid transformer block (linear SSM or gated self-attention)."""

    def __init__(
        self,
        hidden_size: int = 2560,
        intermediate_size: int = 9216,
        use_ssm: bool = True,
        has_mlp: bool = True,
        device=None,
        dtype=None,
        ops=None,
    ):
        super().__init__()
        self.use_ssm = use_ssm
        self.has_mlp = has_mlp
        self.input_layernorm = Qwen35RMSNorm(hidden_size, device=device, dtype=dtype)
        if use_ssm:
            self.linear_attn = SSMBlock(hidden_size=hidden_size, device=device, dtype=dtype, ops=ops)
        else:
            self.self_attn = GatedSelfAttention(hidden_size=hidden_size, device=device, dtype=dtype, ops=ops)
        if has_mlp:
            self.post_attention_layernorm = Qwen35RMSNorm(hidden_size, device=device, dtype=dtype)
            self.mlp = Qwen35MLP(hidden_size=hidden_size, intermediate_size=intermediate_size, device=device, dtype=dtype, ops=ops)

    def forward(self, x: torch.Tensor, attention_mask=None, freqs_cis=None, linear_attention_mask=None) -> torch.Tensor:
        residual = x
        x_norm = self.input_layernorm(x)
        if self.use_ssm:
            x = residual + self.linear_attn(x_norm, attention_mask=linear_attention_mask)
        else:
            x = residual + self.self_attn(x_norm, attention_mask=attention_mask, freqs_cis=freqs_cis)
        if self.has_mlp:
            x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen35HybridModel(nn.Module):
    """Qwen3.5 4B hybrid text backbone paired with Anima 3.8B adapters."""

    SELF_ATTN_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31}
    NUM_LAYERS = 32
    HIDDEN_SIZE = 2560
    INTERMEDIATE_SIZE = 9216
    VOCAB_SIZE = 248320
    OUTPUT_DIM = 1024
    ROTARY_DIM = 64
    ROPE_THETA = 10000000.0

    def __init__(self, config_dict=None, dtype=None, device=None, operations=None):
        super().__init__()
        cfg = config_dict or {}
        operations = operations or comfy.ops.disable_weight_init
        self.num_layers = int(cfg.get("num_layers", self.NUM_LAYERS))
        hidden_size = int(cfg.get("hidden_size", self.HIDDEN_SIZE))
        intermediate_size = int(cfg.get("intermediate_size", self.INTERMEDIATE_SIZE))
        vocab_size = int(cfg.get("vocab_size", self.VOCAB_SIZE))
        output_dim = int(cfg.get("output_dim", self.OUTPUT_DIM))
        self.dtype = dtype

        self.embed_tokens = operations.Embedding(vocab_size, hidden_size, device=device, dtype=dtype)
        self.layers = nn.ModuleList([
            HybridBlock(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                use_ssm=index not in self.SELF_ATTN_LAYERS,
                has_mlp=index != (self.num_layers - 1),
                device=device,
                dtype=dtype,
                ops=operations,
            )
            for index in range(self.num_layers)
        ])
        self.norm = nn.Sequential(
            operations.Linear(hidden_size, output_dim, bias=True, device=device, dtype=dtype),
            Qwen35RMSNorm(output_dim, device=device, dtype=dtype),
            nn.SiLU(),
            operations.Linear(output_dim, output_dim, bias=True, device=device, dtype=dtype),
        )

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, embeddings):
        self.embed_tokens = embeddings

    def forward(
        self,
        input_ids,
        attention_mask=None,
        embeds=None,
        num_tokens=None,
        intermediate_output=None,
        final_layer_norm_intermediate=True,
        dtype=None,
        embeds_info=None,
        **kwargs,
    ):
        del num_tokens, final_layer_norm_intermediate, embeds_info, kwargs
        if embeds is not None:
            hidden_states = embeds
        else:
            hidden_states = self.embed_tokens(input_ids, out_dtype=dtype or torch.float32)

        seq_len = hidden_states.shape[1]
        rotary = _precompute_freqs_cis(
            self.ROTARY_DIM,
            seq_len,
            theta=self.ROPE_THETA,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        linear_attention_mask = attention_mask
        attention_bias = None
        if attention_mask is not None:
            mask_fill = torch.finfo(hidden_states.dtype).min / 4
            causal = torch.empty(seq_len, seq_len, dtype=hidden_states.dtype, device=hidden_states.device).fill_(mask_fill).triu_(1)
            padding = 1.0 - attention_mask.to(hidden_states.dtype).reshape(
                attention_mask.shape[0], 1, -1, attention_mask.shape[-1]
            ).expand(attention_mask.shape[0], 1, seq_len, attention_mask.shape[-1])
            padding = padding.masked_fill(padding.to(torch.bool), mask_fill)
            attention_bias = causal + padding
        elif seq_len > 1:
            mask_fill = torch.finfo(hidden_states.dtype).min / 4
            attention_bias = torch.empty(seq_len, seq_len, dtype=hidden_states.dtype, device=hidden_states.device).fill_(mask_fill).triu_(1)

        intermediate = None
        for index, layer in enumerate(self.layers):
            hidden_states = layer(
                hidden_states,
                attention_mask=attention_bias,
                freqs_cis=rotary,
                linear_attention_mask=linear_attention_mask,
            )
            if isinstance(intermediate_output, int) and index == intermediate_output:
                intermediate = hidden_states.clone()
            elif isinstance(intermediate_output, list) and index in intermediate_output:
                if intermediate is None:
                    intermediate = {}
                intermediate[index] = hidden_states.clone()

        return self.norm(hidden_states), intermediate


def _find_tokenizer_dir() -> str:
    from modules_forge import role_loader

    candidates = [
        os.path.join(root, "qwen35_tokenizer")
        for root in role_loader.role_roots("text_encoder")
    ]
    vendored = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "comfy", "text_encoders", "qwen35_tokenizer")
    candidates.append(vendored)
    for candidate in candidates:
        if os.path.isfile(os.path.join(candidate, "tokenizer.json")) or (
            os.path.isfile(os.path.join(candidate, "vocab.json"))
            and os.path.isfile(os.path.join(candidate, "merges.txt"))
        ):
            return candidate
    raise FileNotFoundError(
        "Qwen3.5 tokenizer files were not found locally. Expected tokenizer files in comfy/text_encoders/qwen35_tokenizer or models/text_encoders/qwen35_tokenizer."
    )


class Qwen35Tokenizer:
    """Offline HuggingFace Qwen3.5 tokenizer returning weighted token tuples."""

    max_length = 1024
    pad_token_id = 248044

    def __init__(self, embedding_directory=None, tokenizer_data=None):
        del embedding_directory, tokenizer_data
        from transformers import AutoTokenizer

        tok_dir = _find_tokenizer_dir()
        self.tokenizer = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=False, local_files_only=True)
        if self.tokenizer.pad_token_id is not None:
            self.pad_token_id = int(self.tokenizer.pad_token_id)
        self.embedding_size = 1024
        self.embedding_key = "qwen35_4b"

    def tokenize_with_weights(self, text: str, return_word_ids: bool = False, **kwargs):
        del kwargs
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not token_ids:
            token_ids = [self.pad_token_id]
        token_ids = token_ids[: self.max_length]
        if return_word_ids:
            return [[(token_id, 1.0, index) for index, token_id in enumerate(token_ids)]]
        return [[(token_id, 1.0) for token_id in token_ids]]

    def untokenize(self, token_weight_pair):
        token_ids = [item[0] for item in token_weight_pair if item[0] != self.pad_token_id]
        return self.tokenizer.decode(token_ids)

    def state_dict(self):
        return {}

    def decode(self, token_ids, **kwargs):
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        return self.tokenizer.decode(token_ids, **kwargs)


class AnimaQwen35Tokenizer:
    """Tokenizer wrapper producing the qwen35_4b token stream expected by Qwen35ClipModel."""

    def __init__(self, embedding_directory=None, tokenizer_data=None):
        self.qwen35_4b = Qwen35Tokenizer(embedding_directory=embedding_directory, tokenizer_data=tokenizer_data)

    def tokenize_with_weights(self, text: str, return_word_ids: bool = False, **kwargs):
        return {"qwen35_4b": self.qwen35_4b.tokenize_with_weights(text, return_word_ids, **kwargs)}

    def untokenize(self, token_weight_pair):
        return self.qwen35_4b.untokenize(token_weight_pair)

    def state_dict(self):
        return {}

    def decode(self, token_ids, **kwargs):
        return self.qwen35_4b.decode(token_ids, **kwargs)


class Qwen35ClipModel(comfy.sd1_clip.SDClipModel):
    """SDClipModel wrapper exposing multi-layer hidden state extraction for Anima connectors."""

    def __init__(self, device="cpu", layer="last", layer_idx=None, dtype=None, attention_mask=True, model_options=None):
        super().__init__(
            device=device,
            layer=layer,
            layer_idx=layer_idx,
            textmodel_json_config={},
            dtype=dtype,
            special_tokens={"pad": 248044},
            layer_norm_hidden_state=False,
            model_class=Qwen35HybridModel,
            enable_attention_masks=attention_mask,
            return_attention_masks=attention_mask,
            model_options=model_options or {},
        )

    def raw_hidden_states(self, tokens, layer_indices: Sequence[int], execution_device):
        if len(tokens) != 1:
            raise RuntimeError("Anima 3.8B Qwen3.5 encoder expects one prompt chunk per pass.")
        token_ids = []
        for item in tokens[0]:
            token = item[0] if isinstance(item, (tuple, list)) else item
            if not isinstance(token, int):
                raise RuntimeError("Textual-inversion embeddings are not supported by Qwen3.5 4B.")
            token_ids.append(token)
        embeds, attention_mask, num_tokens, embeds_info = self.process_tokens([token_ids], execution_device)
        if attention_mask is not None and attention_mask.sum() == 0:
            attention_mask = torch.ones_like(attention_mask)
        outputs = self.transformer(
            None,
            attention_mask,
            embeds=embeds,
            num_tokens=num_tokens,
            intermediate_output=list(layer_indices),
            final_layer_norm_intermediate=False,
            dtype=torch.float32,
            embeds_info=embeds_info,
        )
        intermediate = outputs[1]
        if not isinstance(intermediate, dict):
            raise RuntimeError("Qwen3.5 4B did not return requested hidden layers.")
        return [intermediate[index].float() for index in layer_indices], attention_mask


class AnimaQwen35TextEncoder(comfy.sd1_clip.SD1ClipModel):
    """SD1ClipModel container registering Qwen35ClipModel under qwen35_4b."""

    def __init__(self, device="cpu", dtype=None, model_options=None):
        super().__init__(
            device=device,
            dtype=dtype,
            name="qwen35_4b",
            clip_model=Qwen35ClipModel,
            model_options=model_options or {},
        )


def text_encoder_factory(dtype_llama=None, llama_quantization_metadata=None):
    class ConfiguredAnimaQwen35TextEncoder(AnimaQwen35TextEncoder):
        def __init__(self, device="cpu", dtype=None, model_options=None):
            if dtype_llama is not None:
                dtype = dtype_llama
            options = dict(model_options or {})
            if llama_quantization_metadata is not None:
                options["quantization_metadata"] = llama_quantization_metadata
            super().__init__(device=device, dtype=dtype, model_options=options)

    return ConfiguredAnimaQwen35TextEncoder


def load_qwen35_clip():
    """Load and cache the auxiliary Qwen3.5 4B CLIP model required by Anima 3.8B."""
    from modules_forge import multigpu, sdnq_ops, sdnq_quant, vae_nan

    path = find_qwen35_4b()
    if path is None or not os.path.isfile(path):
        raise FileNotFoundError(
            "Anima 3.8B requires qwen35_4b.safetensors in models/text_encoders or models/text_encoder."
        )
    stat = os.stat(path)
    te_device = multigpu.resolve_text_encoder_device()
    sdnq_sig = sdnq_quant.config_signature("text_encoder", te_device)
    key = (os.path.realpath(path), stat.st_size, stat.st_mtime_ns, str(te_device), sdnq_sig)
    if _QWEN35_CACHE["key"] == key and _QWEN35_CACHE["clip"] is not None:
        return _QWEN35_CACHE["clip"]

    clear_cache()
    vae_nan.sync_disable_mmap()
    sd, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
    clip_opts = {"initial_device": comfy.model_management.text_encoder_offload_device()}
    if te_device is not None:
        clip_opts["load_device"] = te_device
        if te_device.type == "cpu":
            clip_opts["offload_device"] = te_device
    if sdnq_sig is not None:
        te_load_dev = te_device or comfy.model_management.text_encoder_device()
        if sdnq_quant.resolve_option(sd, metadata, te_load_dev, path, role="text_encoder"):
            sd = sdnq_quant.quantize_state_dict(sd, metadata, te_load_dev, filename=path, role="text_encoder")
            clip_opts["custom_operations"] = sdnq_ops.make_sdnq_ops(sdnq_quant.get_config("text_encoder", te_load_dev))
    detection = {}
    for k in ("model.norm.weight", "model.layers.0.input_layernorm.weight", "norm.1.weight", "layers.0.input_layernorm.weight"):
        if k in sd:
            detection["dtype_llama"] = sd[k].dtype
            break
    quant = comfy.utils.detect_layer_quantization(sd, "")
    if quant is not None:
        detection["llama_quantization_metadata"] = quant
    params = sum(t.numel() for t in sd.values())
    target = ClipTarget(AnimaQwen35Tokenizer, text_encoder_factory(**detection))
    clip = comfy.sd.CLIP(
        target=target,
        state_dict=[sd],
        parameters=params,
        model_options=clip_opts,
        disable_dynamic=(getattr(te_device, "type", None) == "cpu"),
    )
    del sd
    _QWEN35_CACHE["key"] = key
    _QWEN35_CACHE["clip"] = clip
    logger.info("Loaded auxiliary Qwen3.5 4B encoder: %s", os.path.basename(path))
    return clip


def encode_semantic_layers(prompt_text: str) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Encode prompt text through Qwen3.5 4B layers (7, 15, 23, 31) and immediately offload."""
    from modules import prompt_parser

    clean_text = "".join(seg for seg, _ in prompt_parser.parse_prompt_attention(prompt_text))
    qwen_clip = load_qwen35_clip()
    tokens = qwen_clip.tokenize(clean_text)
    token_pairs = tokens.get("qwen35_4b")
    if token_pairs is None:
        raise RuntimeError("Failed to tokenize prompt for Qwen3.5 4B.")

    qwen_clip.load_model(tokens)
    execution_device = qwen_clip.patcher.load_device
    try:
        inner = qwen_clip.cond_stage_model.qwen35_4b
        inner.set_clip_options({"execution_device": execution_device})
        with comfy.model_management.cuda_device_context(execution_device):
            states, attention_mask = inner.raw_hidden_states(token_pairs, LAYER_INDICES, execution_device)
    finally:
        comfy.model_management.unload_model_and_clones(
            qwen_clip.patcher, unload_additional_models=False, all_devices=True
        )

    intermediate_device = comfy.model_management.intermediate_device()
    return (
        [state.to(device=intermediate_device, dtype=torch.bfloat16) for state in states],
        attention_mask.to(intermediate_device),
    )


# ---------------------------------------------------------------------------
# CrossAdapter v1 and Quality-Anchored Semantic Connector v2
# ---------------------------------------------------------------------------


def _native_adapter_dtype(native_adapter: nn.Module) -> torch.dtype:
    embed = getattr(native_adapter, "embed", None)
    w = getattr(embed, "weight", None)
    raw = getattr(w, "dtype", None)
    return raw if raw in (torch.float16, torch.bfloat16, torch.float32) else torch.bfloat16


def _native_adapter_device(native_adapter: nn.Module) -> torch.device:
    embed = getattr(native_adapter, "embed", None)
    w = getattr(embed, "weight", None)
    dev = getattr(w, "device", None)
    if dev is None or getattr(dev, "type", None) == "meta":
        return torch.device("cpu")
    return dev


class ProgressiveQwen35CrossAdapter(nn.Module):
    """Progressive Qwen3.5 cross-attention adapter wrapping Anima's frozen LLM adapter."""

    architecture = V1_ARCHITECTURE

    def __init__(
        self,
        native_adapter: nn.Module,
        semantic_source_dim: int,
        layer_indices: Sequence[int],
        operations,
        register_native_adapter: bool = False,
    ) -> None:
        super().__init__()
        if register_native_adapter:
            self.native_adapter = native_adapter
            object.__setattr__(self, "_unregistered_native_adapter", None)
        else:
            object.__setattr__(self, "_unregistered_native_adapter", native_adapter)

        self.layer_indices = tuple(int(i) for i in layer_indices)
        model_dim = native_adapter.embed.weight.shape[1]
        num_heads = native_adapter.blocks[0].self_attn.n_heads
        head_dim = model_dim // num_heads
        device = _native_adapter_device(native_adapter)
        dtype = _native_adapter_dtype(native_adapter)

        self.query_norms = nn.ModuleList([
            operations.RMSNorm(model_dim, eps=1e-6, device=device, dtype=dtype)
            for _ in native_adapter.blocks
        ])
        self.source_norms = nn.ModuleList([
            operations.RMSNorm(semantic_source_dim, eps=1e-6, device=device, dtype=dtype)
            for _ in native_adapter.blocks
        ])
        self.semantic_attentions = nn.ModuleList([
            Attention(
                query_dim=model_dim,
                context_dim=semantic_source_dim,
                n_heads=num_heads,
                head_dim=head_dim,
                device=device,
                dtype=dtype,
                operations=operations,
            )
            for _ in native_adapter.blocks
        ])
        self.layer_mix_logits = nn.Parameter(
            torch.zeros(len(native_adapter.blocks), len(self.layer_indices), device=device, dtype=dtype)
        )

    def get_native_adapter(self) -> nn.Module:
        adapter = getattr(self, "native_adapter", None)
        if adapter is None:
            adapter = self._unregistered_native_adapter
        if adapter is None:
            raise RuntimeError("Embedded Anima native adapter is no longer available.")
        return adapter

    @staticmethod
    def _attention_mask(mask: torch.Tensor | None) -> torch.Tensor | None:
        if mask is None:
            return None
        mask = mask.to(torch.bool)
        return mask.unsqueeze(1).unsqueeze(1) if mask.ndim == 2 else mask

    @staticmethod
    def _mixed_source(hidden_states: Sequence[torch.Tensor], mix: torch.Tensor, block_index: int) -> torch.Tensor:
        return sum(hidden * mix[block_index, layer_index] for layer_index, hidden in enumerate(hidden_states))

    def forward(
        self,
        native_source: torch.Tensor,
        target_input_ids: torch.Tensor,
        semantic_hidden_states: Sequence[torch.Tensor],
        target_attention_mask: torch.Tensor | None = None,
        native_source_mask: torch.Tensor | None = None,
        semantic_source_mask: torch.Tensor | None = None,
        include_inserted_blocks: bool = True,
        **_ignored,
    ) -> torch.Tensor:
        if len(semantic_hidden_states) != len(self.layer_indices):
            raise ValueError(f"Expected {len(self.layer_indices)} semantic layers, got {len(semantic_hidden_states)}")

        target_attention_mask = self._attention_mask(target_attention_mask)
        native_source_mask = self._attention_mask(native_source_mask)
        semantic_source_mask = self._attention_mask(semantic_source_mask)

        native_adapter = self.get_native_adapter()
        x = native_adapter.in_proj(native_adapter.embed(target_input_ids, out_dtype=native_source.dtype))
        query_positions = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        native_positions = torch.arange(native_source.shape[1], device=x.device).unsqueeze(0)
        semantic_positions = torch.arange(semantic_hidden_states[0].shape[1], device=x.device).unsqueeze(0)
        query_rope = native_adapter.rotary_emb(x, query_positions)
        native_rope = native_adapter.rotary_emb(x, native_positions)
        semantic_rope = native_adapter.rotary_emb(x, semantic_positions)
        mix = self.layer_mix_logits.to(device=x.device, dtype=torch.float32).softmax(dim=-1).to(dtype=x.dtype)

        for index, native_block in enumerate(native_adapter.blocks):
            x = native_block(
                x,
                native_source,
                target_attention_mask=target_attention_mask,
                source_attention_mask=native_source_mask,
                position_embeddings=query_rope,
                position_embeddings_context=native_rope,
            )
            if include_inserted_blocks:
                semantic_source = self.source_norms[index](self._mixed_source(semantic_hidden_states, mix, index))
                x = x + self.semantic_attentions[index](
                    self.query_norms[index](x),
                    mask=semantic_source_mask,
                    context=semantic_source,
                    position_embeddings=query_rope,
                    position_embeddings_context=semantic_rope,
                )
        return native_adapter.norm(native_adapter.out_proj(x))

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor], *, assign: bool = False) -> None:
        incompatible = self.load_state_dict(state, strict=False, assign=assign)
        missing = sorted(k for k in incompatible.missing_keys if not k.startswith("native_adapter."))
        unexpected = sorted(incompatible.unexpected_keys)
        if missing or unexpected:
            raise RuntimeError(f"Cross-adapter checkpoint mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}")


def sinusoidal_timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10_000) -> torch.Tensor:
    """Embed Anima continuous [0, 1] flow timestep."""
    half = dim // 2
    frequencies = torch.exp(
        -math.log(max_period)
        * torch.arange(half, device=timesteps.device, dtype=torch.float32)
        / max(half, 1)
    )
    angles = timesteps.float().reshape(-1, 1) * 1_000.0 * frequencies.reshape(1, -1)
    embedding = torch.cat((angles.cos(), angles.sin()), dim=-1)
    if dim % 2:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class MultiHeadAttention(nn.Module):
    """SDPA multi-head attention with independent query and context widths."""

    def __init__(self, query_dim: int, context_dim: int, num_heads: int, device, dtype, operations) -> None:
        super().__init__()
        if query_dim % num_heads:
            raise ValueError("query_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = query_dim // num_heads
        self.query_dim = query_dim
        self.q_proj = operations.Linear(query_dim, query_dim, bias=False, device=device, dtype=dtype)
        self.k_proj = operations.Linear(context_dim, query_dim, bias=False, device=device, dtype=dtype)
        self.v_proj = operations.Linear(context_dim, query_dim, bias=False, device=device, dtype=dtype)
        self.o_proj = operations.Linear(query_dim, query_dim, bias=False, device=device, dtype=dtype)

    def forward(self, query: torch.Tensor, context: torch.Tensor, context_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, query_tokens, _ = query.shape
        context_tokens = context.shape[1]
        q = self.q_proj(query).reshape(batch, query_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(context).reshape(batch, context_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(context).reshape(batch, context_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        mask = None
        if context_mask is not None:
            mask = context_mask.to(torch.bool).reshape(batch, 1, 1, context_tokens)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o_proj(attended.transpose(1, 2).reshape(batch, query_tokens, self.query_dim))


class TimestepModulatedNorm(nn.Module):
    """Parameter-free LayerNorm modulated by diffusion timestep scale and shift."""

    def __init__(self, dim: int, device, dtype, operations) -> None:
        super().__init__()
        self.norm = operations.LayerNorm(dim, elementwise_affine=False, device=device, dtype=dtype)

    def forward(self, value: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        return self.norm(value) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class SemanticResamplerBlock(nn.Module):
    """Timestep-aware query-resampler block for Semantic Connector v2."""

    def __init__(self, dim: int, qwen_dim: int, num_heads: int, mlp_hidden_dim: int, device, dtype, operations) -> None:
        super().__init__()
        self.cross_norm = TimestepModulatedNorm(dim, device, dtype, operations)
        self.self_norm = TimestepModulatedNorm(dim, device, dtype, operations)
        self.mlp_norm = TimestepModulatedNorm(dim, device, dtype, operations)
        self.source_norm = operations.LayerNorm(qwen_dim, device=device, dtype=dtype)
        self.cross_attention = MultiHeadAttention(dim, qwen_dim, num_heads, device, dtype, operations)
        self.self_attention = MultiHeadAttention(dim, dim, num_heads, device, dtype, operations)
        self.mlp_in = operations.Linear(dim, 2 * mlp_hidden_dim, bias=False, device=device, dtype=dtype)
        self.mlp_out = operations.Linear(mlp_hidden_dim, dim, bias=False, device=device, dtype=dtype)
        self.time_modulation = operations.Linear(dim, 6 * dim, bias=True, device=device, dtype=dtype)

    def forward(
        self,
        queries: torch.Tensor,
        qwen_features: torch.Tensor,
        timestep_embedding: torch.Tensor,
        qwen_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        c_scale, c_shift, s_scale, s_shift, m_scale, m_shift = self.time_modulation(F.silu(timestep_embedding)).chunk(6, dim=-1)
        queries = queries + self.cross_attention(
            self.cross_norm(queries, c_scale, c_shift),
            self.source_norm(qwen_features),
            qwen_mask,
        )
        normalized = self.self_norm(queries, s_scale, s_shift)
        queries = queries + self.self_attention(normalized, normalized)
        gate, value = self.mlp_in(self.mlp_norm(queries, m_scale, m_shift)).chunk(2, dim=-1)
        return queries + self.mlp_out(F.silu(gate) * value)


class TimestepAwareSemanticResampler(nn.Module):
    """Resample four Qwen3.5 layer streams into timestep-conditioned semantic queries."""

    def __init__(
        self,
        qwen_dim: int,
        output_dim: int,
        num_layers: int,
        num_queries: int,
        num_blocks: int,
        model_dim: int,
        num_heads: int,
        mlp_hidden_dim: int,
        device,
        dtype,
        operations,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.model_dim = model_dim
        self.query_tokens = nn.Parameter(torch.empty(1, num_queries, model_dim, device=device, dtype=dtype))
        self.layer_embeddings = nn.Parameter(torch.empty(num_layers, 1, qwen_dim, device=device, dtype=dtype))
        self.time_mlp = nn.Sequential(
            operations.Linear(model_dim, model_dim, device=device, dtype=dtype),
            nn.SiLU(),
            operations.Linear(model_dim, model_dim, device=device, dtype=dtype),
        )
        self.blocks = nn.ModuleList([
            SemanticResamplerBlock(model_dim, qwen_dim, num_heads, mlp_hidden_dim, device, dtype, operations)
            for _ in range(num_blocks)
        ])
        self.output_norm = operations.LayerNorm(model_dim, device=device, dtype=dtype)
        self.output_projection = operations.Linear(model_dim, output_dim, bias=False, device=device, dtype=dtype)

    def forward(
        self,
        hidden_states: Sequence[torch.Tensor],
        timesteps: torch.Tensor,
        source_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if len(hidden_states) != self.num_layers:
            raise ValueError(f"Expected {self.num_layers} Qwen layers, got {len(hidden_states)}")
        batch = hidden_states[0].shape[0]
        layer_streams = [
            hidden + self.layer_embeddings[index].to(device=hidden.device, dtype=hidden.dtype).unsqueeze(0)
            for index, hidden in enumerate(hidden_states)
        ]
        qwen_features = torch.cat(layer_streams, dim=1)
        qwen_mask = torch.cat([source_mask] * self.num_layers, dim=1) if source_mask is not None else None

        time = self.time_mlp(sinusoidal_timestep_embedding(timesteps, self.model_dim).to(dtype=qwen_features.dtype))
        queries = self.query_tokens.to(device=qwen_features.device, dtype=qwen_features.dtype).expand(batch, -1, -1)
        for block in self.blocks:
            queries = block(queries, qwen_features, time, qwen_mask)
        return self.output_projection(self.output_norm(queries))


class QualityAnchoredSemanticConnectorV2(nn.Module):
    """Timestep-aware Semantic Connector v2 anchored on ProgressiveQwen35CrossAdapter."""

    architecture = V2_ARCHITECTURE

    def __init__(
        self,
        native_adapter: nn.Module,
        semantic_source_dim: int,
        layer_indices: Sequence[int],
        operations,
        num_queries: int = 64,
        resampler_blocks: int = 6,
        resampler_dim: int = 2048,
        resampler_heads: int = 16,
        mlp_hidden_dim: int = 5632,
        register_native_adapter: bool = False,
    ) -> None:
        super().__init__()
        self.layer_indices = tuple(int(i) for i in layer_indices)
        self.quality_anchor = ProgressiveQwen35CrossAdapter(
            native_adapter,
            semantic_source_dim=semantic_source_dim,
            layer_indices=self.layer_indices,
            operations=operations,
            register_native_adapter=register_native_adapter,
        )
        model_dim = native_adapter.embed.weight.shape[1]
        num_heads = native_adapter.blocks[0].self_attn.n_heads
        head_dim = model_dim // num_heads
        device = _native_adapter_device(native_adapter)
        dtype = _native_adapter_dtype(native_adapter)

        self.semantic_resampler = TimestepAwareSemanticResampler(
            qwen_dim=semantic_source_dim,
            output_dim=model_dim,
            num_layers=len(self.layer_indices),
            num_queries=num_queries,
            num_blocks=resampler_blocks,
            model_dim=resampler_dim,
            num_heads=resampler_heads,
            mlp_hidden_dim=mlp_hidden_dim,
            device=device,
            dtype=dtype,
            operations=operations,
        )
        self.v2_query_norms = nn.ModuleList([
            operations.RMSNorm(model_dim, eps=1e-6, device=device, dtype=dtype)
            for _ in native_adapter.blocks
        ])
        self.v2_semantic_norms = nn.ModuleList([
            operations.RMSNorm(model_dim, eps=1e-6, device=device, dtype=dtype)
            for _ in native_adapter.blocks
        ])
        self.v2_attentions = nn.ModuleList([
            Attention(
                query_dim=model_dim,
                context_dim=model_dim,
                n_heads=num_heads,
                head_dim=head_dim,
                device=device,
                dtype=dtype,
                operations=operations,
            )
            for _ in native_adapter.blocks
        ])

    @property
    def native_adapter(self) -> nn.Module:
        return self.quality_anchor.get_native_adapter()

    @staticmethod
    def _attention_mask(mask: torch.Tensor | None) -> torch.Tensor | None:
        if mask is None:
            return None
        mask = mask.to(torch.bool)
        return mask.unsqueeze(1).unsqueeze(1) if mask.ndim == 2 else mask

    def forward(
        self,
        native_source: torch.Tensor,
        target_input_ids: torch.Tensor,
        semantic_hidden_states: Sequence[torch.Tensor],
        target_attention_mask: torch.Tensor | None = None,
        native_source_mask: torch.Tensor | None = None,
        semantic_source_mask: torch.Tensor | None = None,
        timesteps: torch.Tensor | None = None,
        include_inserted_blocks: bool = True,
        include_v2: bool = True,
        **_ignored,
    ) -> torch.Tensor:
        if timesteps is None:
            raise ValueError("QualityAnchoredSemanticConnectorV2 requires diffusion timesteps.")
        if len(semantic_hidden_states) != len(self.layer_indices):
            raise ValueError(f"Expected {len(self.layer_indices)} semantic layers, got {len(semantic_hidden_states)}")

        target_attention_mask = self._attention_mask(target_attention_mask)
        native_source_mask = self._attention_mask(native_source_mask)
        semantic_attention_mask = self._attention_mask(semantic_source_mask)
        semantic_bank = None
        if include_inserted_blocks and include_v2:
            semantic_bank = self.semantic_resampler(semantic_hidden_states, timesteps, semantic_source_mask)

        x = self.native_adapter.in_proj(self.native_adapter.embed(target_input_ids, out_dtype=native_source.dtype))
        query_positions = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        native_positions = torch.arange(native_source.shape[1], device=x.device).unsqueeze(0)
        anchor_positions = torch.arange(semantic_hidden_states[0].shape[1], device=x.device).unsqueeze(0)
        bank_rope = None
        if semantic_bank is not None:
            bank_positions = torch.arange(semantic_bank.shape[1], device=x.device).unsqueeze(0)
            bank_rope = self.native_adapter.rotary_emb(x, bank_positions)
        query_rope = self.native_adapter.rotary_emb(x, query_positions)
        native_rope = self.native_adapter.rotary_emb(x, native_positions)
        anchor_rope = self.native_adapter.rotary_emb(x, anchor_positions)
        anchor_mix = (
            self.quality_anchor.layer_mix_logits.to(device=x.device, dtype=torch.float32)
            .softmax(dim=-1)
            .to(dtype=x.dtype)
        )

        for index, native_block in enumerate(self.native_adapter.blocks):
            x = native_block(
                x,
                native_source,
                target_attention_mask=target_attention_mask,
                source_attention_mask=native_source_mask,
                position_embeddings=query_rope,
                position_embeddings_context=native_rope,
            )
            if not include_inserted_blocks:
                continue
            anchor_source = self.quality_anchor.source_norms[index](
                self.quality_anchor._mixed_source(semantic_hidden_states, anchor_mix, index)
            )
            x = x + self.quality_anchor.semantic_attentions[index](
                self.quality_anchor.query_norms[index](x),
                mask=semantic_attention_mask,
                context=anchor_source,
                position_embeddings=query_rope,
                position_embeddings_context=anchor_rope,
            )
            if semantic_bank is not None:
                x = x + self.v2_attentions[index](
                    self.v2_query_norms[index](x),
                    context=self.v2_semantic_norms[index](semantic_bank),
                    position_embeddings=query_rope,
                    position_embeddings_context=bank_rope,
                )
        return self.native_adapter.norm(self.native_adapter.out_proj(x))

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor], *, assign: bool = False) -> None:
        incompatible = self.load_state_dict(state, strict=False, assign=assign)
        missing = sorted(k for k in incompatible.missing_keys if not k.startswith("quality_anchor.native_adapter."))
        unexpected = sorted(incompatible.unexpected_keys)
        if missing or unexpected:
            raise RuntimeError(f"Semantic Connector v2 mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}")


def _connector_config(metadata: dict | None, *, prefixed: bool = True) -> dict[str, int]:
    meta = metadata or {}
    if prefixed:
        p = "anima_v2_adapter_"
        meta = {k[len(p):]: v for k, v in meta.items() if k.startswith(p)}
    return {
        "num_queries": int(meta.get("semantic_query_tokens", "64")),
        "resampler_blocks": int(meta.get("semantic_resampler_blocks", "6")),
        "resampler_dim": int(meta.get("semantic_resampler_dim", "2048")),
        "resampler_heads": int(meta.get("semantic_resampler_heads", "16")),
        "mlp_hidden_dim": int(meta.get("semantic_resampler_mlp_hidden_dim", "5632")),
    }


def _pad_context(context: torch.Tensor, length: int = 512) -> torch.Tensor:
    if context.shape[1] >= length:
        return context[:, :length]
    return F.pad(context, (0, 0, 0, length - context.shape[1]))


# ---------------------------------------------------------------------------
# Runtime hooks (instance-scoped on loaded ModelPatcher + BaseModel)
# ---------------------------------------------------------------------------


class _V2AdapterRun:
    """Cached semantic conditioning payload evaluated per diffusion timestep."""

    def __init__(self, *, adapter, native_adapter, strength: float, name: str):
        self.model_managed = bool(getattr(adapter, "_anima_v2_model_managed", False))
        self.adapter = None if self.model_managed else adapter
        self.native_adapter = None if self.model_managed else native_adapter
        self.strength = float(strength)
        self.name = name

    def apply(
        self,
        context: torch.Tensor,
        target_ids: torch.Tensor,
        semantic_states: list[torch.Tensor],
        semantic_mask: torch.Tensor | None,
        target_weights: torch.Tensor | None,
        timesteps: torch.Tensor,
        *,
        model_adapter=None,
        model_native_adapter=None,
        target_device: torch.device | None = None,
        target_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        adapter = model_adapter if self.model_managed else self.adapter
        native_adapter = model_native_adapter if self.model_managed else self.native_adapter
        if adapter is None or native_adapter is None:
            raise RuntimeError("Loaded Anima model has no Semantic Connector v2 attached.")

        device = target_device if target_device is not None else context.device
        if getattr(device, "type", None) in ("cpu", "meta"):
            adapter_dev = _native_adapter_device(native_adapter)
            if getattr(adapter_dev, "type", None) not in ("cpu", "meta", None):
                device = adapter_dev

        resident_dtype = None
        if self.model_managed:
            time_mlp = getattr(getattr(adapter, "semantic_resampler", None), "time_mlp", None)
            first_layer = time_mlp[0] if isinstance(time_mlp, nn.Sequential) and len(time_mlp) > 0 else None
            if first_layer is not None and not getattr(first_layer, "comfy_cast_weights", False):
                w_dtype = getattr(getattr(first_layer, "weight", None), "dtype", None)
                if w_dtype in (torch.float16, torch.bfloat16, torch.float32):
                    resident_dtype = w_dtype
        if resident_dtype is not None:
            dtype = resident_dtype
        elif target_dtype in (torch.float16, torch.bfloat16, torch.float32):
            dtype = target_dtype
        else:
            dtype = _native_adapter_dtype(native_adapter)

        if not self.model_managed:
            adapter.to(device=device, dtype=dtype)
        source = context.to(device=device, dtype=dtype)
        target_ids = target_ids.to(device=device, dtype=torch.long)
        states = [state.to(device=device, dtype=dtype) for state in semantic_states]
        mask = semantic_mask.to(device=device, dtype=torch.bool) if semantic_mask is not None else None

        expanded = adapter(
            source,
            target_ids,
            states,
            semantic_source_mask=mask,
            timesteps=timesteps.to(device=device),
            include_inserted_blocks=True,
        )
        if self.strength != 1.0:
            native_out = native_adapter(source, target_ids)
            expanded = native_out + self.strength * (expanded - native_out)
        if target_weights is not None:
            weights = target_weights.to(device=device, dtype=expanded.dtype).reshape(expanded.shape[0], -1, 1)
            expanded = expanded * weights[:, : expanded.shape[1]]
        out_dtype = context.dtype if context.dtype in (torch.float16, torch.bfloat16, torch.float32) else dtype
        return _pad_context(expanded).to(device=device, dtype=out_dtype)


def _register_v2_run(run: _V2AdapterRun) -> int:
    _V2_RUN_COUNTER[0] += 1
    run_id = _V2_RUN_COUNTER[0]
    _V2_RUNS[run_id] = run
    for stale in sorted(_V2_RUNS)[:-RUN_WINDOW]:
        _V2_RUNS.pop(stale, None)
    return run_id


def _unwrapped_diffusion_model(base_model):
    dm = getattr(base_model, "diffusion_model", None)
    return getattr(dm, "_orig_mod", dm)


def has_bundled_v2(unet) -> bool:
    """Return True if the loaded UNet/DiT carries an attached anima_v2_connector."""
    base_model = getattr(unet, "model", None)
    dm = _unwrapped_diffusion_model(base_model)
    return getattr(dm, "anima_v2_connector", None) is not None


def _v2_apply_model_wrapper(executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
    run_ref = kwargs.pop("anima_v2_run", None)
    semantic_states = []
    while f"anima_v2_semantic_{len(semantic_states)}" in kwargs:
        semantic_states.append(kwargs.pop(f"anima_v2_semantic_{len(semantic_states)}"))
    semantic_mask = kwargs.pop("anima_v2_semantic_mask", None)
    if run_ref is None:
        return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)

    target_ids = kwargs.pop("t5xxl_ids", None)
    target_weights = kwargs.pop("t5xxl_weights", None)
    if target_ids is None:
        raise RuntimeError("Semantic Connector v2 conditioning is missing T5 token IDs.")

    base_model = executor.class_obj
    dm = _unwrapped_diffusion_model(base_model)
    model_adapter = getattr(dm, "anima_v2_connector", None)
    model_native_adapter = getattr(dm, "llm_adapter", None)
    timesteps = base_model.model_sampling.timestep(t).float()

    flat_ids = run_ref.reshape(-1).to(dtype=torch.long)
    batch_total = c_crossattn.shape[0]
    if flat_ids.numel() != batch_total:
        repeats = (batch_total + flat_ids.numel() - 1) // flat_ids.numel()
        flat_ids = flat_ids.repeat_interleave(repeats)[:batch_total]
    timestep_rows = timesteps.reshape(-1)
    if timestep_rows.numel() != batch_total:
        repeats = (batch_total + timestep_rows.numel() - 1) // timestep_rows.numel()
        timestep_rows = timestep_rows.repeat_interleave(repeats)[:batch_total]

    def _broadcast(tensor: torch.Tensor | None) -> torch.Tensor | None:
        if tensor is None or tensor.shape[0] == batch_total:
            return tensor
        repeats = (batch_total + tensor.shape[0] - 1) // tensor.shape[0]
        return tensor.repeat_interleave(repeats, dim=0)[:batch_total]

    target_ids = _broadcast(target_ids)
    target_weights = _broadcast(target_weights)
    semantic_states = [_broadcast(s) for s in semantic_states]
    semantic_mask = _broadcast(semantic_mask)

    infer_dtype = base_model.get_dtype_inference() if hasattr(base_model, "get_dtype_inference") else None
    unique_ids = flat_ids.unique().tolist()
    if len(unique_ids) == 1:
        run = _V2_RUNS.get(int(unique_ids[0]))
        if run is None:
            raise RuntimeError(f"Semantic Connector v2 run {int(unique_ids[0])} expired from cache.")
        c_crossattn = run.apply(
            c_crossattn,
            target_ids,
            semantic_states,
            semantic_mask,
            target_weights,
            timestep_rows,
            model_adapter=model_adapter,
            model_native_adapter=model_native_adapter,
            target_device=x.device,
            target_dtype=infer_dtype,
        )
    else:
        outputs: list[torch.Tensor | None] = [None] * batch_total
        for rid in unique_ids:
            run = _V2_RUNS.get(int(rid))
            if run is None:
                raise RuntimeError(f"Semantic Connector v2 run {int(rid)} expired from cache.")
            indices = (flat_ids == rid).nonzero(as_tuple=False).reshape(-1)
            part = run.apply(
                c_crossattn[indices],
                target_ids[indices],
                [s[indices] for s in semantic_states],
                semantic_mask[indices] if semantic_mask is not None else None,
                target_weights[indices] if target_weights is not None else None,
                timestep_rows[indices],
                model_adapter=model_adapter,
                model_native_adapter=model_native_adapter,
                target_device=x.device,
                target_dtype=infer_dtype,
            )
            for out_idx, row_idx in enumerate(indices.tolist()):
                outputs[row_idx] = part[out_idx : out_idx + 1]
        c_crossattn = torch.cat(outputs, dim=0)

    return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)


def install_v2_hooks(patcher) -> None:
    """Attach instance-level extra_conds and APPLY_MODEL wrapper onto an Anima patcher."""
    base_model = getattr(patcher, "model", None)
    if base_model is not None and not getattr(base_model, "_anima_v2_extra_conds_installed", False):
        orig_extra_conds = base_model.extra_conds

        def instance_extra_conds(self, **kwargs):
            run_id = kwargs.get("anima_v2_run")
            if run_id is None:
                return orig_extra_conds(**kwargs)
            out = comfy.model_base.BaseModel.extra_conds(self, **kwargs)
            cross_attn = kwargs.get("cross_attn")
            if cross_attn is None:
                return out
            device = kwargs["device"]
            out["c_crossattn"] = comfy.conds.CONDRegular(cross_attn.to(device))
            out["anima_v2_run"] = comfy.conds.CONDRegular(torch.tensor([[int(run_id)]], dtype=torch.long, device=device))
            target_ids = kwargs.get("t5xxl_ids")
            if target_ids is None:
                raise RuntimeError("Semantic Connector v2 conditioning is missing T5 token IDs.")
            out["t5xxl_ids"] = comfy.conds.CONDRegular(
                torch.as_tensor(target_ids, dtype=torch.long).reshape(1, -1).to(device)
            )
            target_weights = kwargs.get("t5xxl_weights")
            if target_weights is not None:
                out["t5xxl_weights"] = comfy.conds.CONDRegular(
                    torch.as_tensor(target_weights).reshape(1, -1).to(device)
                )
            for index, state in enumerate(kwargs.get("anima_v2_semantic_states") or ()):
                out[f"anima_v2_semantic_{index}"] = comfy.conds.CONDRegular(state.to(device))
            semantic_mask = kwargs.get("anima_v2_semantic_mask")
            if semantic_mask is not None:
                out["anima_v2_semantic_mask"] = comfy.conds.CONDRegular(
                    semantic_mask.reshape(1, -1).to(device=device, dtype=torch.long)
                )
            return out

        base_model.extra_conds = types.MethodType(instance_extra_conds, base_model)
        base_model._anima_v2_extra_conds_installed = True

    if hasattr(patcher, "wrappers") and not patcher.get_wrappers(comfy.patcher_extension.WrappersMP.APPLY_MODEL, "anima_v2_connector"):
        wrappers = patcher.wrappers.setdefault(comfy.patcher_extension.WrappersMP.APPLY_MODEL, {})
        # Keep anima_v2_connector ahead of torch.compile wrapper so compiled DiT sees plain [B, 512, 1024] context.
        existing = dict(wrappers)
        wrappers.clear()
        wrappers["anima_v2_connector"] = [_v2_apply_model_wrapper]
        wrappers.update(existing)

    if hasattr(patcher, "callbacks") and "anima_v2_connector" not in patcher.callbacks.get(comfy.model_patcher.CallbacksMP.ON_DEEPCLONE_MULTIGPU, {}):
        patcher.add_callback_with_key(
            comfy.model_patcher.CallbacksMP.ON_DEEPCLONE_MULTIGPU,
            "anima_v2_connector",
            lambda src, dst: install_v2_hooks(dst),
        )


def attach_v2_bundle(patcher, connector_state: dict, metadata: dict | None, filename: str) -> None:
    """Instantiate, load, and attach QualityAnchoredSemanticConnectorV2 onto a loaded Anima patcher."""
    base_model = patcher.model
    diffusion_model = getattr(base_model, "diffusion_model", None)
    native_adapter = getattr(diffusion_model, "llm_adapter", None)
    if native_adapter is None or len(getattr(native_adapter, "blocks", ())) != 6:
        raise RuntimeError(f"Bundled checkpoint {os.path.basename(filename)} is missing a 6-block Anima llm_adapter.")

    operations = getattr(getattr(base_model, "model_config", None), "custom_operations", None)
    if operations is None:
        fp8 = bool((getattr(getattr(base_model, "model_config", None), "optimizations", None) or {}).get("fp8", False))
        operations = comfy.ops.pick_operations(
            base_model.get_dtype(),
            base_model.manual_cast_dtype,
            fp8_optimizations=fp8,
            model_config=getattr(base_model, "model_config", None),
        )
    connector = QualityAnchoredSemanticConnectorV2(
        native_adapter=native_adapter,
        semantic_source_dim=2560,
        layer_indices=LAYER_INDICES,
        operations=operations,
        register_native_adapter=False,
        **_connector_config(metadata, prefixed=True),
    )
    connector.load_trainable_state_dict(connector_state, assign=patcher.is_dynamic())
    connector.eval().requires_grad_(False)
    connector._anima_v2_model_managed = True
    connector._anima_v2_bundle_path = filename
    diffusion_model.add_module("anima_v2_connector", connector)
    comfy.model_management.archive_model_dtypes(connector)
    patcher.size = 0
    install_v2_hooks(patcher)
    logger.info("Attached Semantic Connector v2 for %s", os.path.basename(filename))


# ---------------------------------------------------------------------------
# Host recipe entrypoint for native_pipeline
# ---------------------------------------------------------------------------


def _load_standalone_adapter(adapter_path: str, native_adapter: nn.Module, arch: str, metadata: dict[str, str]):
    stat = os.stat(adapter_path)
    key = (arch, os.path.realpath(adapter_path), stat.st_size, stat.st_mtime_ns, id(native_adapter))
    if _STANDALONE_ADAPTER_CACHE["key"] == key and _STANDALONE_ADAPTER_CACHE["adapter"] is not None:
        return _STANDALONE_ADAPTER_CACHE["adapter"]

    state = comfy.utils.load_torch_file(adapter_path, safe_load=True)
    if arch == V2_ARCHITECTURE:
        adapter = QualityAnchoredSemanticConnectorV2(
            native_adapter=native_adapter,
            semantic_source_dim=2560,
            layer_indices=LAYER_INDICES,
            operations=comfy.ops.disable_weight_init,
            register_native_adapter=False,
            **_connector_config(metadata, prefixed=False),
        )
    else:
        adapter = ProgressiveQwen35CrossAdapter(
            native_adapter=native_adapter,
            semantic_source_dim=2560,
            layer_indices=LAYER_INDICES,
            operations=comfy.ops.disable_weight_init,
            register_native_adapter=False,
        )
    adapter.load_trainable_state_dict(state)
    adapter.eval().requires_grad_(False)
    _STANDALONE_ADAPTER_CACHE["key"] = key
    _STANDALONE_ADAPTER_CACHE["adapter"] = adapter
    return adapter


def _resolve_adapter_path(choice: str) -> str:
    available = find_adapters()
    if choice and choice not in ("Automatic", "auto"):
        if choice in available:
            return available[choice]
        if os.path.isfile(choice):
            return choice
        for name, path in available.items():
            if os.path.splitext(name)[0] == choice:
                return path
        raise FileNotFoundError(f"Anima 3.8B adapter {choice!r} not found in models/text_encoders.")
    if not available:
        raise FileNotFoundError("No standalone Anima 3.8B adapter safetensors found in models/text_encoders.")
    return next(iter(available.values()))


def _normalize_recipe_arg(recipe_arg) -> dict | None:
    if recipe_arg is False:
        return None
    if recipe_arg is None or recipe_arg is True:
        return {}
    if isinstance(recipe_arg, (int, float)):
        return {"strength": float(recipe_arg)}
    if isinstance(recipe_arg, dict):
        return dict(recipe_arg)
    raise ValueError(f"recipe anima_qwen35 expects bool, float, or dict, got {recipe_arg!r}")


def configure(p, objects, recipe_arg=None):
    """Return (positive_encoder, negative_encoder) for Anima 3.8B Semantic Connector paths.

    Bundled v2 checkpoints activate automatically when recipe_arg is None unless
    explicitly turned off (False or adapter='Off'). Legacy separate v1/v2
    adapters activate when selected via recipes['anima_qwen35'].
    """
    from modules_forge import prompt_route

    args = _normalize_recipe_arg(recipe_arg)
    if args is None:
        return None, None
    adapter_choice = str(args.get("adapter") or "Automatic")
    if adapter_choice == "Off":
        return None, None

    unet = getattr(objects, "unet", None)
    bundled = has_bundled_v2(unet)
    if recipe_arg is None and not bundled:
        return None, None

    strength = float(args.get("strength", 1.0))
    use_negative = bool(args.get("negative", False))
    neg_strength = float(args.get("negative_strength", 1.0))
    if strength <= 0.0 and (not use_negative or neg_strength <= 0.0):
        return None, None

    base_model = getattr(unet, "model", None)
    dm = _unwrapped_diffusion_model(base_model)
    native_adapter = getattr(dm, "llm_adapter", None)
    if native_adapter is None:
        raise RuntimeError("Anima 3.8B connector requires an Anima model with llm_adapter.")

    intermediate = comfy.model_management.intermediate_device()

    def _make_v2_encoder(adapter_obj, connector_label: str, encode_strength: float):
        def encode(clip, route, part):
            native = clip.encode_from_tokens_scheduled(clip.tokenize(prompt_route.text(route, part)))
            native_source, native_meta = native[0]
            if native_source.ndim != 3 or native_source.shape[-1] != 1024:
                raise RuntimeError("Anima 3.8B requires native Anima Qwen3 0.6B text encoder.")
            target_ids = native_meta.get("t5xxl_ids")
            if target_ids is None:
                raise RuntimeError("Native Anima conditioning is missing t5xxl_ids.")
            semantic_states, semantic_mask = encode_semantic_layers(part)
            run_id = _register_v2_run(
                _V2AdapterRun(
                    adapter=adapter_obj,
                    native_adapter=native_adapter,
                    strength=encode_strength,
                    name=connector_label,
                )
            )
            meta = {k: v for k, v in native_meta.items() if k != "attention_mask"}
            meta["t5xxl_ids"] = torch.as_tensor(target_ids, dtype=torch.long).reshape(1, -1)[:, :512].to(intermediate)
            if meta.get("t5xxl_weights") is not None:
                meta["t5xxl_weights"] = torch.as_tensor(meta["t5xxl_weights"]).reshape(1, -1)[:, :512].to(intermediate)
            meta["anima_v2_semantic_states"] = [s.to(intermediate) for s in semantic_states]
            meta["anima_v2_semantic_mask"] = semantic_mask.to(device=intermediate, dtype=torch.long)
            meta["anima_v2_run"] = run_id
            return [[native_source.to(intermediate), meta]]

        return encode

    if bundled and adapter_choice in ("", "Automatic"):
        connector = getattr(dm, "anima_v2_connector", None)
        install_v2_hooks(unet)
        connector_label = "Semantic Connector v2"
        pos_enc = _make_v2_encoder(connector, connector_label, strength) if strength > 0.0 else None
        neg_enc = _make_v2_encoder(connector, connector_label, neg_strength) if use_negative and neg_strength > 0.0 else None
    else:
        adapter_path = _resolve_adapter_path(adapter_choice)
        with safe_open(adapter_path, framework="pt", device="cpu") as f:
            adapter_meta = f.metadata() or {}
        arch = adapter_meta.get("architecture", "")
        if arch not in SUPPORTED_ADAPTER_ARCHITECTURES:
            raise RuntimeError(f"Unsupported adapter architecture {arch!r} in {os.path.basename(adapter_path)}.")
        connector_label = os.path.basename(adapter_path)
        adapter_mod = _load_standalone_adapter(adapter_path, native_adapter, arch, adapter_meta)

        if arch == V2_ARCHITECTURE:
            install_v2_hooks(unet)
            pos_enc = _make_v2_encoder(adapter_mod, connector_label, strength) if strength > 0.0 else None
            neg_enc = _make_v2_encoder(adapter_mod, connector_label, neg_strength) if use_negative and neg_strength > 0.0 else None
        else:
            native_context_scale = float(adapter_meta.get("native_context_scale", "1.0"))

            def make_v1_encoder(encode_strength: float):
                def encode(clip, route, part):
                    native = clip.encode_from_tokens_scheduled(clip.tokenize(prompt_route.text(route, part)))
                    native_source, native_meta = native[0]
                    target_ids = native_meta.get("t5xxl_ids")
                    if target_ids is None:
                        raise RuntimeError("Native Anima conditioning is missing t5xxl_ids.")
                    semantic_states, semantic_mask = encode_semantic_layers(part)
                    if isinstance(unet, comfy.model_patcher.ModelPatcher):
                        comfy.model_management.load_models_gpu([unet])
                        exec_device = unet.load_device
                    else:
                        exec_device = _native_adapter_device(native_adapter)
                    exec_dtype = _native_adapter_dtype(native_adapter)
                    adapter_mod.to(device=exec_device, dtype=exec_dtype)
                    source = native_source.to(device=exec_device, dtype=exec_dtype)
                    ids = torch.as_tensor(target_ids, device=exec_device, dtype=torch.long).reshape(1, -1)[:, :512]
                    states = [s.to(device=exec_device, dtype=exec_dtype) for s in semantic_states]
                    mask = semantic_mask.to(device=exec_device, dtype=torch.bool)
                    try:
                        with torch.no_grad():
                            expanded = adapter_mod(source, ids, states, semantic_source_mask=mask, include_inserted_blocks=True)
                            if native_context_scale != 1.0 or encode_strength != 1.0:
                                native_out = native_adapter(source, ids)
                                if native_context_scale != 1.0:
                                    expanded = expanded + (native_context_scale - 1.0) * native_out
                                if encode_strength != 1.0:
                                    expanded = native_out + encode_strength * (expanded - native_out)
                            weights = native_meta.get("t5xxl_weights")
                            if weights is not None:
                                w = torch.as_tensor(weights, device=exec_device, dtype=expanded.dtype).reshape(1, -1, 1)[:, : expanded.shape[1]]
                                expanded = expanded * w
                    finally:
                        if isinstance(unet, comfy.model_patcher.ModelPatcher):
                            adapter_mod.to(device="cpu")
                    out_meta = {
                        k: v for k, v in native_meta.items() if k not in {"t5xxl_ids", "t5xxl_weights", "attention_mask"}
                    }
                    return [[_pad_context(expanded).to(intermediate), out_meta]]

                return encode

            pos_enc = make_v1_encoder(strength) if strength > 0.0 else None
            neg_enc = make_v1_encoder(neg_strength) if use_negative and neg_strength > 0.0 else None

    if pos_enc is not None:
        p.extra_generation_params["Anima connector"] = connector_label
        if strength != 1.0:
            p.extra_generation_params["Anima connector strength"] = strength
    if neg_enc is not None:
        p.extra_generation_params["Anima negative connector"] = neg_strength
    return pos_enc, neg_enc
