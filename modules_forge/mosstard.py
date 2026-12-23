"""Native artist embedding / engram support for MOSS-Image (MOSS-TARD, Kromoss, and compatible tables).

Implements single-file embedded engram extraction (`moss_engrams.weight` + `vocab_json`),
standalone artist embedding table loading (uniform `[N, K, D]`, `[N, D]`, and variable
per-artist `token_counts`), collision-safe fuzzy tokenization (`by`, `@`, bare, `<engram:...>`),
multi-artist mixing (`concat`, `blend`, `auto`), and ComfyUI-native `context_attention_bias`
conditioning injection.

Adapted from the MIT-licensed reference implementations in GumGum10/ComfyUI-MossTard and
GumGum10/sd-forge-mosstard, with zero modifications to vendored ComfyUI modules.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import struct
import threading
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

import comfy.utils

logger = logging.getLogger(__name__)

EMBEDDED_ENGRAM_KEY = "moss_engrams.weight"
DEFAULT_MOSSTARD_LENGTH_COMP = 0.45
DEFAULT_KROMOSS_LENGTH_COMP = 0.0

_OUTER_WEIGHT_RE = re.compile(r"^\(\s*(.+?)\s*:\s*([0-9]*\.?[0-9]+)\s*\)$")
_TRAILING_WEIGHT_RE = re.compile(r"^(.+?)\s*:\s*([0-9]*\.?[0-9]+)$")
_PAREN_GROUP_RE = re.compile(r"\(([^()]+)\)")
_BY_PREFIX_RE = re.compile(r"^(?:by\s+|by\s*:\s*|artist\s*:\s*|style(?:\s+of)?\s*:\s*)(.+)$", re.IGNORECASE)
_INLINE_ENGRAM_TAG_RE = re.compile(
    r"<(?:engram|artist|tag|mosstard)\s*:\s*([^:>]+?)(?:\s*:\s*([0-9]*\.?[0-9]+))?\s*>",
    re.IGNORECASE,
)
_INLINE_WEIGHTED_AT_RE = re.compile(r"\(\s*@([^():,\n]+?)\s*:\s*([0-9]*\.?[0-9]+)\s*\)")
_INLINE_WEIGHTED_BY_RE = re.compile(
    r"\(\s*(?:by|artist)\s+([^():,\n]+?)\s*:\s*([0-9]*\.?[0-9]+)\s*\)",
    re.IGNORECASE,
)

_BARE_COMMON_STOPWORDS = frozenset({
    "1girl", "2girls", "3girls", "1boy", "2boys", "solo", "smile", "blush", "wink", "grin",
    "posing", "pose", "v", "masterpiece", "best quality", "absurdres", "highres", "newest",
    "white background", "simple background", "grey background", "black background", "blue sky",
    "sky", "cloud", "water", "fire", "ice", "wind", "rain", "snow", "moon", "sun", "star",
    "night", "day", "sunset", "morning", "beach", "ocean", "forest", "tree", "flower", "rose",
    "lily", "sakura", "cherry", "apple", "peach", "lemon", "orange", "milk", "tea", "coffee",
    "cake", "candy", "chocolate", "strawberry", "food", "cup", "book", "chair", "bed", "window",
    "shirt", "white shirt", "long white shirt", "long shirt", "dress", "skirt", "shorts",
    "pants", "jacket", "coat", "hoodie", "sweater", "vest", "apron", "kimono", "bikini",
    "swimsuit", "leotard", "bodysuit", "lingerie", "panties", "bra", "underwear", "socks",
    "thighhighs", "pantyhose", "kneehighs", "boots", "shoes", "sandals", "gloves", "hat",
    "bow", "ribbon", "choker", "collar", "necklace", "earrings", "glasses", "sunglasses",
    "mask", "scarf", "cape", "armor", "sword", "gun", "weapon", "wings", "tail", "horns",
    "halo", "ears", "cat", "dog", "fox", "wolf", "bunny", "rabbit", "bear", "bird", "fish",
    "maid", "witch", "angel", "demon", "elf", "vampire", "nurse", "knight", "ninja", "samurai",
    "blue", "red", "green", "pink", "purple", "black", "white", "gold", "silver", "grey",
    "gray", "brown", "blonde", "yellow", "aqua", "cyan", "magenta", "dark", "light", "shadow",
    "nude", "nsfw", "sfw", "yuri", "yaoi", "bara", "chibi", "sketch", "lineart", "monochrome",
    "greyscale", "watercolor", "portrait", "full body", "upper body", "cowboy shot",
    "close-up", "from behind", "from side", "from above", "from below", "looking at viewer",
    "open mouth", "closed eyes", "closed mouth", "long hair", "short hair", "medium hair",
    "very long hair", "twintails", "ponytail", "braid", "bangs", "ahoge", "sidelocks",
    "blue eyes", "red eyes", "green eyes", "yellow eyes", "purple eyes", "brown eyes",
    "black hair", "blonde hair", "brown hair", "blue hair", "pink hair", "white hair",
    "silver hair", "red hair", "green hair", "purple hair", "orange hair", "grey hair",
    "genshin", "genshin impact", "touhou", "hololive", "blue archive", "arknights", "fate",
    "azur lane", "nikke", "pokemon", "vocaloid", "honkai", "honkai star rail", "zenless zone zero",
    "miku", "hatsune miku", "furina", "hu tao", "ganyu", "raiden", "raiden shogun",
    "asuka", "rei", "rin", "rem", "ram", "saber", "alice", "sakuya", "reimu", "marisa",
    "style", "artist", "official", "original", "comic", "manga", "anime", "photo", "3d",
    "dragon", "tomato", "qr code", "qrcode", "tulip", "circle", "ketchup", "takoyaki",
    "nightcap", "magnet", "maneki-neko", "manekineko", "fish boy", "distortion", "hanetsuki",
    "artist name", "artist request", "artist logo", "artist collaboration",
    "taco", "barbarian", "watering", "toy block", "flippers", "koala", "asacoco",
    "2010", "november", "plum", "plank", "nightmare", "spice", "michiyuki", "maze",
})


def _read_safetensors_header(path: str | Path) -> dict | None:
    p = str(path or "")
    if not p or not p.lower().endswith((".safetensors", ".sft")):
        return None
    try:
        with open(p, "rb", buffering=0) as f:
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


def has_header_mosstard(path: str | Path | None) -> bool:
    """Fast header-only check (<1ms, zero tensor reads) for embedded or standalone MOSS-TARD engrams."""
    if not path:
        return False
    p = Path(path)
    if not p.is_file():
        return False
    header = _read_safetensors_header(p)
    if not header:
        return False
    meta = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
    preferred_key = meta.get("engram.tensor_key") or meta.get("mosstard.engram_key") or EMBEDDED_ENGRAM_KEY
    tensor_keys = [k for k in header.keys() if k != "__metadata__"]
    if preferred_key in header or EMBEDDED_ENGRAM_KEY in header:
        return True
    if ("weight" in header or "engram.weight" in header) and len(tensor_keys) <= 2:
        if meta.get("vocab_json"):
            return True
        for sidecar in (p.parent / f"{p.stem}_artists.json", p.with_suffix(".json"), p.parent / "artists.json"):
            if sidecar.is_file():
                return True
    return False


def is_mosstard_bundle(sd: dict, metadata: dict | None) -> bool:
    meta = metadata or {}
    tkey = meta.get("engram.tensor_key") or meta.get("mosstard.engram_key") or EMBEDDED_ENGRAM_KEY
    return tkey in sd or EMBEDDED_ENGRAM_KEY in sd


def split_mosstard_bundle(sd: dict, metadata: dict | None) -> tuple[dict, dict]:
    """Separate embedded `moss_engrams.weight` from a MOSS-Image DiT state_dict before Comfy load."""
    meta = metadata or {}
    tkey = meta.get("engram.tensor_key") or meta.get("mosstard.engram_key") or EMBEDDED_ENGRAM_KEY
    clean_sd = dict(sd)
    engram_tensor = None
    actual_key = None
    for candidate in (tkey, EMBEDDED_ENGRAM_KEY):
        if candidate in clean_sd:
            engram_tensor = clean_sd.pop(candidate)
            actual_key = candidate
            break
    return clean_sd, {"tensor": engram_tensor, "tensor_key": actual_key}


def _unwrapped_diffusion_model(base_model):
    dm = getattr(base_model, "diffusion_model", None)
    return getattr(dm, "_orig_mod", dm)


def has_bundled_mosstard(unet) -> bool:
    if unet is None:
        return False
    if getattr(unet, "_mosstard_table", None) is not None:
        return True
    base = getattr(unet, "model", None)
    if getattr(base, "_mosstard_table", None) is not None:
        return True
    dm = _unwrapped_diffusion_model(base)
    return getattr(dm, "_mosstard_table", None) is not None


def get_bundled_mosstard(unet) -> LoadedEngramTable | None:
    if unet is None:
        return None
    for holder in (unet, getattr(unet, "model", None), _unwrapped_diffusion_model(getattr(unet, "model", None))):
        tbl = getattr(holder, "_mosstard_table", None)
        if tbl is not None:
            return tbl
    return None


def normalize_text(s: str) -> str:
    s = (s or "").strip().lower()
    s = s.replace("\\(", "(").replace("\\)", ")").replace("\\_", "_")
    if s.startswith("@"):
        s = s[1:].strip()
    m = _BY_PREFIX_RE.match(s)
    if m:
        s = m.group(1).strip()
    s = s.replace("_", " ")
    return re.sub(r"\s+", " ", s).strip()


def compact_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def char_trigrams(s: str) -> set[str]:
    if not s:
        return set()
    padded = f"  {s} "
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def damerau_levenshtein(a: str, b: str, max_dist: int = 8) -> int:
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if a == b:
        return 0
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev2 = list(range(lb + 1))
    prev1 = list(range(lb + 1))
    curr = [0] * (lb + 1)
    for i in range(1, la + 1):
        curr[0] = i
        ai = a[i - 1]
        row_min = i
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            val = min(prev1[j] + 1, curr[j - 1] + 1, prev1[j - 1] + cost)
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == b[j - 1]:
                val = min(val, prev2[j - 2] + cost)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev2, prev1, curr = prev1, curr, prev2
    return prev1[lb]


def subsequence_score(q: str, target: str) -> float:
    if not q or not target or len(q) > len(target):
        return 0.0
    qi = 0
    first = -1
    last = -1
    for ti, ch in enumerate(target):
        if ch == q[qi]:
            if first < 0:
                first = ti
            last = ti
            qi += 1
            if qi == len(q):
                break
    if qi != len(q):
        return 0.0
    span = max(1, last - first + 1)
    return 0.55 * (len(q) / float(span)) + 0.45 * (len(q) / float(len(target)))


@dataclass(frozen=True)
class ResolvedEngram:
    raw: str
    name: str
    index: int
    weight: float
    score: float
    match_kind: str


class FuzzyEngramIndex:
    """Fast inverted-trigram + alias + Damerau-Levenshtein fuzzy tokenizer over 5,002+ artists."""

    def __init__(
        self,
        names: list[str],
        counts: dict[str, int] | None = None,
        sha256: str = "",
        source_path: str = "",
    ) -> None:
        self.names = list(names)
        self.counts = dict(counts or {})
        self.sha256 = sha256
        self.source_path = source_path

        self.by_exact: dict[str, int] = {}
        self.by_norm: dict[str, int] = {}
        self.by_compact: dict[str, int] = {}
        self.by_token_bag: dict[tuple[str, ...], int] = {}
        self.by_alias: dict[str, list[int]] = defaultdict(list)
        self.by_paren_handle: dict[str, list[int]] = defaultdict(list)
        self.trigrams: dict[str, list[int]] = defaultdict(list)

        self._entry_norm: list[str] = []
        self._entry_compact: list[str] = []
        self._entry_trigrams: list[set[str]] = []
        self._entry_tokens: list[tuple[str, ...]] = []
        self._max_log_count = max(1.0, math.log1p(max(self.counts.values(), default=1)))

        for idx, name in enumerate(self.names):
            low = name.lower().strip()
            norm = normalize_text(name)
            comp = compact_key(norm)
            toks = tuple(sorted(t for t in re.split(r"[^a-z0-9]+", norm) if t))
            tgs = char_trigrams(comp)

            self.by_exact[low] = idx
            self.by_norm.setdefault(norm, idx)
            if comp:
                self.by_compact.setdefault(comp, idx)
            if toks:
                self.by_token_bag.setdefault(toks, idx)

            base_no_paren = _PAREN_GROUP_RE.sub("", norm).strip()
            if base_no_paren and base_no_paren != norm:
                self.by_alias[base_no_paren].append(idx)
                bc = compact_key(base_no_paren)
                if bc:
                    self.by_alias[bc].append(idx)

            for grp in _PAREN_GROUP_RE.findall(norm):
                g_clean = grp.strip()
                if g_clean:
                    self.by_alias[g_clean].append(idx)
                    gc = compact_key(g_clean)
                    if gc:
                        self.by_alias[gc].append(idx)
                    if len(g_clean) >= 4 and g_clean not in _BARE_COMMON_STOPWORDS:
                        if idx not in self.by_paren_handle[g_clean]:
                            self.by_paren_handle[g_clean].append(idx)
                        if gc and len(gc) >= 4 and gc != g_clean and gc not in _BARE_COMMON_STOPWORDS:
                            if idx not in self.by_paren_handle[gc]:
                                self.by_paren_handle[gc].append(idx)

            for tg in tgs:
                self.trigrams[tg].append(idx)

            self._entry_norm.append(norm)
            self._entry_compact.append(comp)
            self._entry_trigrams.append(tgs)
            self._entry_tokens.append(toks)

        self.ranked_indices = sorted(
            range(len(self.names)),
            key=lambda i: (-self.counts.get(self.names[i], 0), self.names[i]),
        )

    def _pop_bonus(self, idx: int) -> float:
        c = self.counts.get(self.names[idx], 0)
        return 0.025 * (math.log1p(max(0, c)) / self._max_log_count)

    def _score_candidate(
        self,
        q_norm: str,
        q_comp: str,
        q_toks: tuple[str, ...],
        q_tgs: set[str],
        idx: int,
    ) -> tuple[float, str]:
        e_norm = self._entry_norm[idx]
        e_comp = self._entry_compact[idx]
        e_toks = self._entry_tokens[idx]

        if q_norm == e_norm or (q_comp and q_comp == e_comp):
            return 1.0, "exact"
        if q_toks and q_toks == e_toks:
            return 0.96, "token_swap"
        if e_norm.startswith(q_norm) or (q_comp and e_comp.startswith(q_comp)):
            cov = len(q_comp) / max(1, len(e_comp))
            return 0.86 + 0.10 * cov, "prefix"

        e_tgs = self._entry_trigrams[idx]
        inter = len(q_tgs & e_tgs)
        dice = (2.0 * inter) / max(1, len(q_tgs) + len(e_tgs))

        max_len = max(len(q_comp), len(e_comp), 1)
        dist = damerau_levenshtein(q_comp, e_comp, max_dist=max(4, max_len // 2))
        dl_sim = max(0.0, 1.0 - dist / float(max_len))

        tok_sim = 0.0
        distinctive_tok_sim = 0.0
        if q_toks and e_toks:
            hits = []
            strong_hits = []
            for qt in q_toks:
                best_t = 0.0
                best_strong = 0.0
                for et in e_toks:
                    ml = max(len(qt), len(et), 1)
                    d = damerau_levenshtein(qt, et, max_dist=max(2, ml // 2))
                    s = max(0.0, 1.0 - d / float(ml))
                    if len(qt) >= 6 and min(len(qt), len(et)) / float(ml) >= 0.75 and s > best_strong:
                        best_strong = s
                    if et.startswith(qt) and len(qt) >= 2:
                        s = max(s, 0.85)
                    if s > best_t:
                        best_t = s
                hits.append(best_t)
                strong_hits.append(best_strong)
            tok_cov = len(q_toks) / max(len(q_toks), len(e_toks))
            tok_sim = (sum(hits) / len(hits)) * tok_cov
            if all(sh >= 0.78 for sh in strong_hits):
                distinctive_tok_sim = (sum(strong_hits) / len(strong_hits)) * (0.94 + 0.06 * tok_cov)

        sub_bonus = 0.0
        if q_comp and len(q_comp) >= 3 and q_comp in e_comp:
            sub_bonus = 0.80 + 0.12 * (len(q_comp) / float(len(e_comp)))
        else:
            seq = subsequence_score(q_comp, e_comp)
            if seq > 0.0:
                sub_bonus = 0.72 * seq

        single_typo = 0.0
        if dist == 1 and max_len >= 4:
            transp_boost = 0.08 if sorted(q_comp) == sorted(e_comp) else 0.02
            single_typo = min(0.92, dl_sim + transp_boost)

        combined = max(
            0.55 * dl_sim + 0.28 * dice + 0.17 * tok_sim,
            single_typo,
            0.88 * tok_sim,
            distinctive_tok_sim,
            sub_bonus,
        )
        return min(0.95, combined), "fuzzy"

    def search(self, query: str, limit: int = 20, min_score: float = 0.35) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 100))
        raw = (query or "").strip()
        if not raw or raw == "@":
            return [
                {
                    "name": self.names[i],
                    "index": i,
                    "count": self.counts.get(self.names[i], 0),
                    "score": 1.0,
                    "kind": "top",
                }
                for i in self.ranked_indices[:limit]
            ]

        q_norm = normalize_text(raw)
        q_comp = compact_key(q_norm)
        q_toks = tuple(sorted(t for t in re.split(r"[^a-z0-9]+", q_norm) if t))
        q_tgs = char_trigrams(q_comp)

        cand_votes: dict[int, int] = defaultdict(int)
        if raw.lower() in self.by_exact:
            cand_votes[self.by_exact[raw.lower()]] += 100
        if q_norm in self.by_norm:
            cand_votes[self.by_norm[q_norm]] += 100
        if q_comp in self.by_compact:
            cand_votes[self.by_compact[q_comp]] += 100
        if q_toks in self.by_token_bag:
            cand_votes[self.by_token_bag[q_toks]] += 90
        for alias_k in (q_norm, q_comp):
            for idx in self.by_alias.get(alias_k, ()):
                cand_votes[idx] += 80
        for tg in q_tgs:
            for idx in self.trigrams.get(tg, ()):
                cand_votes[idx] += 1

        if len(self.names) <= 2000 or len(q_comp) <= 2:
            candidates = list(range(len(self.names)))
        else:
            candidates = [i for i, _ in sorted(cand_votes.items(), key=lambda kv: -kv[1])[:250]]

        scored: list[tuple[float, float, str, int]] = []
        for idx in candidates:
            is_alias = idx in self.by_alias.get(q_norm, ()) or idx in self.by_alias.get(q_comp, ())
            if is_alias and q_norm != self._entry_norm[idx]:
                base_score, kind = 0.97, "alias"
            else:
                base_score, kind = self._score_candidate(q_norm, q_comp, q_toks, q_tgs, idx)
            if base_score >= min_score:
                scored.append((base_score + self._pop_bonus(idx), base_score, kind, idx))

        scored.sort(key=lambda item: (-item[0], -self.counts.get(self.names[item[3]], 0), self.names[item[3]]))
        return [
            {
                "name": self.names[idx],
                "index": idx,
                "count": self.counts.get(self.names[idx], 0),
                "score": round(float(base_s), 3),
                "kind": kind,
            }
            for _, base_s, kind, idx in scored[:limit]
        ]

    @staticmethod
    def _split_weight(raw: str, by_exact: dict[str, int]) -> tuple[str, float]:
        name_part = raw.strip()
        weight = 1.0
        low_direct = name_part.lstrip("@").strip().lower()
        if low_direct not in by_exact:
            m = _OUTER_WEIGHT_RE.match(name_part)
            if m:
                name_part, weight = m.group(1).strip(), float(m.group(2))
            else:
                m2 = _TRAILING_WEIGHT_RE.match(name_part)
                if m2:
                    name_part, weight = m2.group(1).strip(), float(m2.group(2))
        return name_part, weight

    def resolve_one(self, query: str, fuzzy_threshold: float = 0.72) -> tuple[ResolvedEngram | None, list[dict[str, Any]]]:
        raw = (query or "").strip()
        if not raw:
            return None, []
        name_part, weight = self._split_weight(raw, self.by_exact)
        hits = self.search(name_part, limit=5, min_score=0.35)
        if not hits:
            return None, []
        top = hits[0]
        if top["score"] >= fuzzy_threshold:
            return (
                ResolvedEngram(
                    raw=raw,
                    name=top["name"],
                    index=int(top["index"]),
                    weight=weight,
                    score=float(top["score"]),
                    match_kind=str(top["kind"]),
                ),
                hits,
            )
        return None, hits

    def resolve_bare(self, segment: str, fuzzy_threshold: float = 0.85) -> ResolvedEngram | None:
        raw = (segment or "").strip()
        if not raw or len(raw) > 64:
            return None
        name_part, weight = self._split_weight(raw, self.by_exact)
        q_norm = normalize_text(name_part)
        if not q_norm or q_norm in _BARE_COMMON_STOPWORDS:
            return None
        q_comp = compact_key(q_norm)
        if not q_comp or q_comp in _BARE_COMMON_STOPWORDS:
            return None

        if q_norm in self.by_norm:
            idx = self.by_norm[q_norm]
            return ResolvedEngram(raw, self.names[idx], idx, weight, 1.0, "exact")
        if len(q_comp) >= 4 and q_comp in self.by_compact:
            idx = self.by_compact[q_comp]
            return ResolvedEngram(raw, self.names[idx], idx, weight, 1.0, "exact")

        for hk in (q_norm, q_comp):
            cands = self.by_paren_handle.get(hk)
            if cands and len(cands) == 1:
                idx = cands[0]
                return ResolvedEngram(raw, self.names[idx], idx, weight, 0.97, "handle")

        n_words = len(q_norm.split())
        if len(q_comp) >= 8 and n_words <= 5 and "(" not in q_norm:
            q_toks = tuple(sorted(t for t in re.split(r"[^a-z0-9]+", q_norm) if t))
            if q_toks in self.by_token_bag and len(q_toks) >= 2:
                idx = self.by_token_bag[q_toks]
                return ResolvedEngram(raw, self.names[idx], idx, weight, 0.96, "token_swap")
            q_tgs = char_trigrams(q_comp)
            cand_votes: dict[int, int] = defaultdict(int)
            for tg in q_tgs:
                for idx in self.trigrams.get(tg, ()):
                    cand_votes[idx] += 1
            best_idx = -1
            best_s = 0.0
            for idx, _ in sorted(cand_votes.items(), key=lambda kv: -kv[1])[:40]:
                e_comp = self._entry_compact[idx]
                if min(len(q_comp), len(e_comp)) / float(max(len(q_comp), len(e_comp), 1)) < 0.72:
                    continue
                max_len = max(len(q_comp), len(e_comp), 1)
                dist = damerau_levenshtein(q_comp, e_comp, max_dist=max(5, max_len // 3))
                dl_sim = max(0.0, 1.0 - dist / float(max_len))
                if dl_sim > best_s:
                    best_s = dl_sim
                    best_idx = idx
            min_bare_sim = 0.78 if (len(q_comp) >= 14 and n_words >= 2) else max(0.84, float(fuzzy_threshold))
            if best_idx >= 0 and best_s >= min_bare_sim:
                return ResolvedEngram(raw, self.names[best_idx], best_idx, weight, round(best_s, 3), "fuzzy")
        return None

    def parse_engram_box(
        self,
        text: str,
        *,
        fuzzy_threshold: float = 0.72,
    ) -> tuple[list[ResolvedEngram], list[str], list[str]]:
        if not text or not text.strip():
            return [], [], []
        parts = [p.strip() for p in re.split(r"[,\n]+", text) if p.strip()]
        resolved: list[ResolvedEngram] = []
        unknown: list[str] = []
        warnings: list[str] = []
        for part in parts:
            match, hints = self.resolve_one(part, fuzzy_threshold=fuzzy_threshold)
            if match is None:
                unknown.append(part)
                hint_s = ", ".join(f"{h['name']} ({h['score']:.2f})" for h in hints[:3])
                msg = f"[MOSS-TARD] Unmatched {part!r} (threshold={fuzzy_threshold:.2f})."
                if hint_s:
                    msg += f" Closest: {hint_s}"
                warnings.append(msg)
                continue
            if match.weight > 0.0:
                resolved.append(match)
        return resolved, unknown, warnings

    def tokenize_prompt_inline(
        self,
        prompt: str,
        *,
        fuzzy_threshold: float = 0.74,
        match_by: bool = True,
        match_at: bool = True,
        match_bare: bool = True,
        strip_matched: bool = True,
    ) -> tuple[str, list[ResolvedEngram]]:
        if not prompt or not prompt.strip():
            return prompt, []

        found: list[ResolvedEngram] = []
        cleaned = prompt

        def _sub_angle(m: re.Match) -> str:
            inner = m.group(1).strip()
            w = float(m.group(2)) if m.group(2) else 1.0
            res, _ = self.resolve_one(inner, fuzzy_threshold=fuzzy_threshold)
            if res is not None:
                found.append(ResolvedEngram(m.group(0), res.name, res.index, w, res.score, res.match_kind))
                return "" if strip_matched else m.group(0)
            return m.group(0)

        cleaned = _INLINE_ENGRAM_TAG_RE.sub(_sub_angle, cleaned)

        if match_at:
            def _sub_wat(m: re.Match) -> str:
                inner = m.group(1).strip()
                w = float(m.group(2))
                res, _ = self.resolve_one(inner, fuzzy_threshold=fuzzy_threshold)
                if res is not None:
                    found.append(ResolvedEngram(m.group(0), res.name, res.index, w, res.score, res.match_kind))
                    return "" if strip_matched else m.group(0)
                return m.group(0)

            cleaned = _INLINE_WEIGHTED_AT_RE.sub(_sub_wat, cleaned)

        if match_by:
            def _sub_wby(m: re.Match) -> str:
                inner = m.group(1).strip()
                w = float(m.group(2))
                res, _ = self.resolve_one(inner, fuzzy_threshold=fuzzy_threshold)
                if res is not None:
                    found.append(ResolvedEngram(m.group(0), res.name, res.index, w, res.score, res.match_kind))
                    return "" if strip_matched else m.group(0)
                return m.group(0)

            cleaned = _INLINE_WEIGHTED_BY_RE.sub(_sub_wby, cleaned)

        kept_lines: list[str] = []
        for raw_line in cleaned.splitlines():
            segments = [seg.strip() for seg in raw_line.split(",")]
            kept_segments: list[str] = []
            for seg in segments:
                if not seg:
                    continue
                inner_paren = seg[1:].lstrip() if seg.startswith("(") else ""
                is_at = seg.startswith("@") or inner_paren.startswith("@")
                is_by = bool(_BY_PREFIX_RE.match(seg)) or bool(inner_paren and _BY_PREFIX_RE.match(inner_paren))

                if is_at and match_at:
                    res, _ = self.resolve_one(seg, fuzzy_threshold=fuzzy_threshold)
                    if res is not None:
                        found.append(res)
                        if not strip_matched:
                            kept_segments.append(seg)
                        continue
                elif is_by and match_by:
                    res, _ = self.resolve_one(seg, fuzzy_threshold=fuzzy_threshold)
                    if res is not None:
                        found.append(res)
                        if not strip_matched:
                            kept_segments.append(seg)
                        continue
                elif (not is_at and not is_by) and match_bare:
                    res = self.resolve_bare(seg, fuzzy_threshold=max(0.84, float(fuzzy_threshold)))
                    if res is not None:
                        found.append(res)
                        if not strip_matched:
                            kept_segments.append(seg)
                        continue

                kept_segments.append(seg)

            line_out = ", ".join(kept_segments)
            line_out = re.sub(r"\s*,\s*,+", ", ", line_out).strip(" ,")
            if line_out:
                kept_lines.append(line_out)

        dedup: list[ResolvedEngram] = []
        seen_idx: set[int] = set()
        for r in found:
            if r.weight > 0.0 and r.index not in seen_idx:
                seen_idx.add(r.index)
                dedup.append(r)

        cleaned_out = ", ".join(kept_lines)
        cleaned_out = re.sub(r"\s*,\s*,+", ", ", cleaned_out).strip(" ,")
        return cleaned_out, dedup


def compute_vocab_sha256(artists: list[str], version: int = 1) -> str:
    payload = json.dumps(
        {"version": int(version), "artists": artists},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def weight_to_bias(weight: float, mapping: str = "linear") -> float:
    w = float(weight)
    if abs(w - 1.0) <= 1e-6:
        return 0.0
    if mapping == "log":
        return math.log(max(w, 1e-4))
    return 2.0 * (w - 1.0)


def prompt_length_bias(valid_tokens: int, ref_tokens: int = 0, length_comp: float = 0.0, max_bonus: float = 0.85) -> float:
    if length_comp <= 0.0:
        return 0.0
    ref = float(ref_tokens if ref_tokens > 0 else 64)
    ratio = max(float(valid_tokens) / max(ref, 1.0), 1.0)
    return min(float(max_bonus), float(length_comp) * math.log(ratio))


@dataclass
class LoadedEngramTable:
    path: str
    weight: torch.Tensor       # [N, K, D] (uniform) or [sum(K_i), D] (variable token_counts) fp32 on CPU
    tokens_per_entry: int      # K > 0 for uniform tables, 0 when variable per-entry token_counts is used
    dim: int
    index: FuzzyEngramIndex
    metadata: dict[str, str]
    embedded: bool = False
    token_counts: tuple[int, ...] | None = None
    offsets: tuple[int, ...] | None = None

    def get_vectors(self, index: int) -> torch.Tensor:
        """Return [K_i, D] fp32 vectors for artist at `index`."""
        if self.offsets is not None:
            return self.weight[self.offsets[index] : self.offsets[index + 1]]
        return self.weight[index]

    def entry_token_count(self, index: int) -> int:
        if self.token_counts is not None:
            return self.token_counts[index]
        return self.tokens_per_entry


def default_length_comp_from_meta(
    metadata: dict[str, str] | None,
    *,
    embedded: bool = False,
    tokens_per_entry: int | None = None,
) -> float:
    """Infer default length compensation for a MOSS artist embedding table.

    MOSS-TARD tables (embedded checkpoints or multi-token K=4 engrams) default to 0.45.
    Kromoss and standalone single-token (K=1) artist tables default to 0.0.
    """
    meta = metadata or {}
    for key in ("default_length_comp", "engram.default_length_comp", "mosstard.default_length_comp", "length_comp"):
        raw = meta.get(key)
        if raw is not None and str(raw).strip() != "":
            try:
                return max(0.0, float(raw))
            except (TypeError, ValueError):
                pass
    if any(k.startswith(("mosstard.", "engram.")) for k in meta):
        return DEFAULT_MOSSTARD_LENGTH_COMP
    base_model = str(meta.get("base_model") or "").lower()
    method = str(meta.get("method") or "").lower()
    if "kromoss" in base_model or "requires_lora" in meta or method == "embedding_inversion":
        return DEFAULT_KROMOSS_LENGTH_COMP
    if embedded or (tokens_per_entry is not None and tokens_per_entry != 1):
        return DEFAULT_MOSSTARD_LENGTH_COMP
    return DEFAULT_KROMOSS_LENGTH_COMP


def default_length_comp(table: LoadedEngramTable | None) -> float:
    if table is None:
        return DEFAULT_MOSSTARD_LENGTH_COMP
    if table.token_counts is not None:
        tok_hint = max(table.token_counts) if any(k != 1 for k in table.token_counts) else 1
    else:
        tok_hint = table.tokens_per_entry
    return default_length_comp_from_meta(
        table.metadata,
        embedded=table.embedded,
        tokens_per_entry=tok_hint,
    )


def default_length_comp_for_path(path: str | Path | None) -> float:
    """Fast header-only default length_comp lookup (<1ms, zero tensor loads)."""
    if not path:
        return DEFAULT_MOSSTARD_LENGTH_COMP
    p = Path(path)
    if not p.is_file():
        return DEFAULT_MOSSTARD_LENGTH_COMP
    header = _read_safetensors_header(p)
    if not header:
        return DEFAULT_MOSSTARD_LENGTH_COMP
    meta = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
    tensor_keys = [k for k in header.keys() if k != "__metadata__"]
    preferred_key = meta.get("engram.tensor_key") or meta.get("mosstard.engram_key") or EMBEDDED_ENGRAM_KEY
    tkey = None
    for cand in (preferred_key, EMBEDDED_ENGRAM_KEY, "weight", "engram.weight"):
        if cand in header and isinstance(header[cand], dict):
            tkey = cand
            break
    is_embedded = bool(tkey == EMBEDDED_ENGRAM_KEY or len(tensor_keys) > 2)
    tok_hint: int | None = None
    if tkey is not None:
        shape = header[tkey].get("shape")
        if isinstance(shape, list):
            if len(shape) == 3:
                tok_hint = int(shape[1])
            elif len(shape) == 2:
                raw_k = meta.get("tokens_per_artist") or meta.get("engram.tokens_per_artist")
                if raw_k is not None:
                    try:
                        tok_hint = int(raw_k)
                    except (TypeError, ValueError):
                        tok_hint = 1
                elif isinstance(meta.get("vocab_json"), str) and '"token_counts"' in meta["vocab_json"]:
                    try:
                        vj = json.loads(meta["vocab_json"])
                        tc = vj.get("token_counts") if isinstance(vj, dict) else None
                        if isinstance(tc, list) and tc:
                            ints = [int(x) for x in tc]
                            tok_hint = max(ints) if any(k != 1 for k in ints) else 1
                        else:
                            tok_hint = 1
                    except Exception:
                        tok_hint = 1
                else:
                    tok_hint = 1
    return default_length_comp_from_meta(meta, embedded=is_embedded, tokens_per_entry=tok_hint)


def default_length_comp_for_source(unet, source_choice: str | None, info=None) -> float:
    sel = (source_choice or "Automatic").strip()
    if sel == "Off":
        return DEFAULT_MOSSTARD_LENGTH_COMP
    if sel in ("", "Automatic"):
        bundled = get_bundled_mosstard(unet)
        if bundled is not None:
            return default_length_comp(bundled)
        filename = getattr(info, "filename", None)
        if filename and os.path.isfile(filename):
            return default_length_comp_for_path(filename)
        return DEFAULT_MOSSTARD_LENGTH_COMP
    if os.path.isfile(sel):
        return default_length_comp_for_path(sel)
    available = find_engram_tables()
    if sel in available:
        return default_length_comp_for_path(available[sel])
    for name, path in available.items():
        if os.path.basename(path) == sel or os.path.splitext(name)[0] == sel:
            return default_length_comp_for_path(path)
    return DEFAULT_MOSSTARD_LENGTH_COMP


class _EngramCache:
    """Thread-safe mtime+size keyed cache for embedded & standalone artist embedding tables."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._indices: dict[tuple[str, int, int], FuzzyEngramIndex] = {}
        self._tables: dict[tuple[str, int, int], LoadedEngramTable] = {}

    def _file_key(self, path: str | Path) -> tuple[str, int, int]:
        real = os.path.realpath(str(path))
        st = os.stat(real)
        return (real, st.st_mtime_ns, st.st_size)

    def _load_vocab_raw(
        self,
        emb_path: Path | None,
        meta: dict[str, str],
    ) -> tuple[list[str], dict[str, int], str, list[int] | None]:
        raw_obj: Any = None
        if emb_path is not None:
            for sidecar in (emb_path.parent / f"{emb_path.stem}_artists.json", emb_path.with_suffix(".json")):
                if sidecar.is_file():
                    try:
                        cand = json.loads(sidecar.read_text(encoding="utf-8"))
                        if isinstance(cand, list) or (isinstance(cand, dict) and ("artists" in cand or "tags" in cand)):
                            raw_obj = cand
                            break
                    except Exception:
                        pass
        if raw_obj is None and meta.get("vocab_json"):
            raw_obj = json.loads(meta["vocab_json"])
        if raw_obj is None and emb_path is not None:
            aj = emb_path.parent / "artists.json"
            if aj.is_file():
                raw_obj = json.loads(aj.read_text(encoding="utf-8"))
        if raw_obj is None:
            label = emb_path.name if emb_path is not None else "<in-memory>"
            raise FileNotFoundError(f"No embedded vocab_json or sidecar JSON found for {label}")

        version = 1
        token_counts: list[int] | None = None
        if isinstance(raw_obj, list):
            names = [str(x) for x in raw_obj]
            counts: dict[str, int] = {}
            exp_sha = ""
        elif isinstance(raw_obj, dict) and isinstance(raw_obj.get("artists") or raw_obj.get("tags"), list):
            version = int(raw_obj.get("version", 1))
            names = [str(x) for x in (raw_obj.get("artists") or raw_obj.get("tags"))]
            rc = raw_obj.get("counts") or {}
            if isinstance(rc, dict):
                counts = {str(k): int(v) for k, v in rc.items()}
            elif isinstance(rc, list) and len(rc) == len(names):
                counts = {n: int(c) for n, c in zip(names, rc)}
            else:
                counts = {}
            exp_sha = str(raw_obj.get("sha256") or "")
            raw_tc = raw_obj.get("token_counts")
            if raw_tc is not None:
                if not isinstance(raw_tc, list) or len(raw_tc) != len(names):
                    raise ValueError(
                        f"Artist embedding vocab token_counts length mismatch: expected {len(names)}, got {len(raw_tc) if isinstance(raw_tc, list) else type(raw_tc).__name__}"
                    )
                token_counts = [int(x) for x in raw_tc]
                if any(k < 1 for k in token_counts):
                    raise ValueError("Artist embedding vocab token_counts must contain positive integers >= 1")
        else:
            raise ValueError("Unsupported artist embedding vocab JSON schema")

        sha = compute_vocab_sha256(names, version=version)
        if exp_sha and exp_sha != sha:
            logger.warning("MOSS-TARD vocab sha256 mismatch (expected %s, got %s)", exp_sha[:10], sha[:10])
        return names, counts, sha, token_counts

    def build_from_tensor(
        self,
        raw_tensor: torch.Tensor,
        metadata: dict[str, str] | None,
        filename: str | None = None,
        *,
        embedded: bool = True,
    ) -> LoadedEngramTable:
        meta = dict(metadata or {})
        emb_path = Path(filename) if filename and os.path.isfile(filename) else None
        key = self._file_key(emb_path) if emb_path is not None else None
        if key is not None:
            with self._lock:
                hit = self._tables.get(key)
                if hit is not None:
                    return hit

        tensor = raw_tensor.detach().to(device="cpu", dtype=torch.float32).clone().contiguous()
        names, counts, sha, token_counts = self._load_vocab_raw(emb_path, meta)
        tc_tuple: tuple[int, ...] | None = None
        offsets: tuple[int, ...] | None = None

        if tensor.ndim == 2:
            rows, dim = int(tensor.shape[0]), int(tensor.shape[1])
            if token_counts is not None:
                expected_rows = sum(token_counts)
                if rows != expected_rows:
                    raise ValueError(
                        f"Artist embedding row mismatch: tensor has {rows}, sum(token_counts) is {expected_rows}"
                    )
                tc_tuple = tuple(token_counts)
                if len(set(token_counts)) == 1:
                    tokens_per_entry = token_counts[0]
                    tensor = tensor.view(len(names), tokens_per_entry, dim)
                else:
                    tokens_per_entry = 0
                    prefix = [0]
                    for c in token_counts:
                        prefix.append(prefix[-1] + c)
                    offsets = tuple(prefix)
            else:
                k_meta = int(meta.get("tokens_per_artist") or meta.get("engram.tokens_per_artist") or "1")
                if k_meta > 1 and rows == len(names) * k_meta:
                    tensor = tensor.view(len(names), k_meta, dim)
                    tokens_per_entry = k_meta
                elif len(names) == 1 and rows >= 1:
                    tensor = tensor.unsqueeze(0)
                    tokens_per_entry = rows
                elif rows == len(names):
                    tensor = tensor.unsqueeze(1)
                    tokens_per_entry = 1
                else:
                    raise ValueError(f"Artist embedding row mismatch: tensor has {rows}, vocab has {len(names)}")
        elif tensor.ndim == 3:
            if tensor.shape[0] != len(names):
                raise ValueError(f"Artist embedding row mismatch: tensor has {tensor.shape[0]}, vocab has {len(names)}")
            tokens_per_entry = int(tensor.shape[1])
            dim = int(tensor.shape[2])
            if token_counts is not None:
                if any(k != tokens_per_entry for k in token_counts):
                    raise ValueError(
                        f"3D artist embedding tensor has K={tokens_per_entry}, incompatible with variable token_counts"
                    )
                tc_tuple = tuple(token_counts)
        else:
            raise ValueError(f"Expected 2D [N, D] or 3D [N, K, D] artist embedding tensor, got {tuple(tensor.shape)}")

        src_str = key[0] if key is not None else (str(filename) if filename else "<in-memory>")
        idx = FuzzyEngramIndex(names=names, counts=counts, sha256=sha, source_path=src_str)
        loaded = LoadedEngramTable(
            path=src_str,
            weight=tensor,
            tokens_per_entry=tokens_per_entry,
            dim=dim,
            index=idx,
            metadata=meta,
            embedded=embedded,
            token_counts=tc_tuple,
            offsets=offsets,
        )
        if key is not None:
            with self._lock:
                for k in [k for k in self._tables if k[0] == key[0]]:
                    del self._tables[k]
                for k in [k for k in self._indices if k[0] == key[0]]:
                    del self._indices[k]
                self._indices[key] = idx
                self._tables[key] = loaded
        return loaded

    def get_table(self, emb_path: str | Path) -> LoadedEngramTable:
        p = Path(emb_path)
        key = self._file_key(p)
        with self._lock:
            hit = self._tables.get(key)
            if hit is not None:
                return hit
        with safe_open(key[0], framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            keys = set(f.keys())
            preferred_key = meta.get("engram.tensor_key") or meta.get("mosstard.engram_key") or EMBEDDED_ENGRAM_KEY
            if preferred_key in keys:
                tkey = preferred_key
                is_embedded = len(keys) > 2
            elif EMBEDDED_ENGRAM_KEY in keys:
                tkey = EMBEDDED_ENGRAM_KEY
                is_embedded = len(keys) > 2
            elif "weight" in keys:
                tkey = "weight"
                is_embedded = False
            elif "engram.weight" in keys:
                tkey = "engram.weight"
                is_embedded = False
            else:
                raise KeyError(f"No MOSS-TARD engram tensor (`{EMBEDDED_ENGRAM_KEY}` or `weight`) found in {p.name}")
            raw_tensor = f.get_tensor(tkey).float().clone().contiguous()
        return self.build_from_tensor(raw_tensor, meta, key[0], embedded=is_embedded)


ENGRAM_CACHE = _EngramCache()


def attach_mosstard_bundle(patcher, bundle: dict, metadata: dict | None, filename: str | None) -> LoadedEngramTable | None:
    raw_tensor = (bundle or {}).get("tensor")
    if raw_tensor is None:
        return None
    table = ENGRAM_CACHE.build_from_tensor(raw_tensor, metadata, filename, embedded=True)
    setattr(patcher, "_mosstard_table", table)
    base = getattr(patcher, "model", None)
    if base is not None:
        setattr(base, "_mosstard_table", table)
        dm = _unwrapped_diffusion_model(base)
        if dm is not None:
            setattr(dm, "_mosstard_table", table)
    tok_desc = (
        f"K={table.tokens_per_entry}"
        if table.tokens_per_entry > 0
        else f"K={min(table.token_counts)}..{max(table.token_counts)}"
    )
    logger.info(
        "Attached bundled artist embedding table from %s (%d artists, %s, D=%d)",
        os.path.basename(filename or table.path),
        len(table.index.names),
        tok_desc,
        table.dim,
    )
    return table


def find_engram_tables() -> dict[str, str]:
    """Discover standalone engram `.safetensors` tables and MOSS-TARD checkpoints."""
    from modules import paths, shared
    from modules_forge import model_index

    found: dict[str, str] = {}
    seen_real: set[str] = set()

    def _consider(fp: str) -> None:
        if not fp or not fp.lower().endswith((".safetensors", ".sft")) or not os.path.isfile(fp):
            return
        real = os.path.realpath(fp)
        if real in seen_real:
            return
        if not has_header_mosstard(real):
            return
        seen_real.add(real)
        base = os.path.basename(fp)
        if base in found and os.path.realpath(found[base]) != real:
            parent = os.path.basename(os.path.dirname(fp))
            base = f"{parent}/{base}"
        found[base] = fp

    roots: list[str] = []
    cmd_opts = getattr(shared, "cmd_opts", None)
    emb_dir = getattr(cmd_opts, "embeddings_dir", None)
    if isinstance(emb_dir, str) and emb_dir:
        roots.append(emb_dir)
    models_root = getattr(paths, "models_path", None)
    if isinstance(models_root, str) and models_root:
        for sub in ("embeddings", "engrams", "artist_embeddings"):
            roots.append(os.path.join(models_root, sub))
    data_root = getattr(paths, "data_path", None)
    if isinstance(data_root, str) and data_root:
        roots.append(os.path.join(data_root, "embeddings"))

    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
            dirnames.sort()
            for fn in sorted(filenames):
                if fn.lower().endswith((".safetensors", ".sft")):
                    _consider(os.path.join(dirpath, fn))

    try:
        for entry in model_index.index().values():
            if entry.get("cls") == "MOSSImage":
                fp = entry.get("file") or ""
                _consider(fp)
    except Exception:
        pass

    return dict(sorted(found.items(), key=lambda kv: kv[0].lower()))


def resolve_engram_table(unet, choice: str | None) -> tuple[LoadedEngramTable | None, str]:
    sel = (choice or "Automatic").strip()
    if sel == "Off":
        return None, "Off"
    bundled = get_bundled_mosstard(unet)
    if sel in ("", "Automatic"):
        if bundled is not None:
            return bundled, "Automatic"
        return None, "Off"
    if os.path.isfile(sel):
        return ENGRAM_CACHE.get_table(sel), os.path.basename(sel)
    available = find_engram_tables()
    if sel in available:
        return ENGRAM_CACHE.get_table(available[sel]), sel
    for name, path in available.items():
        if os.path.basename(path) == sel or os.path.splitext(name)[0] == sel:
            return ENGRAM_CACHE.get_table(path), name
    if bundled is not None:
        return bundled, "Automatic"
    raise FileNotFoundError(
        f"MOSS-TARD engram table {sel!r} not found in models/embeddings, models/engrams, or MOSS checkpoints."
    )


def search_artists_ui(query: str, source_choice: str = "Automatic") -> str:
    from modules import sd_models, shared

    table: LoadedEngramTable | None = None
    model = getattr(sd_models.model_data, "sd_model", None)
    unet = getattr(getattr(model, "forge_objects", None), "unet", None)
    try:
        table, _ = resolve_engram_table(unet, source_choice)
    except Exception:
        table = None

    if table is None:
        ckpt_title = getattr(shared.opts, "sd_model_checkpoint", None)
        info = sd_models.checkpoint_aliases.get(ckpt_title) if ckpt_title else None
        ckpt_file = getattr(info, "filename", None)
        if ckpt_file and has_header_mosstard(ckpt_file):
            try:
                table = ENGRAM_CACHE.get_table(ckpt_file)
            except Exception:
                table = None

    if table is None:
        for path in find_engram_tables().values():
            try:
                table = ENGRAM_CACHE.get_table(path)
                break
            except Exception:
                continue

    if table is None:
        return "No artist embedding table or bundled MOSS checkpoint found on disk."

    hits = table.index.search(query or "", limit=15, min_score=0.35)
    if not hits:
        return f"No matches for {query!r} in {len(table.index.names):,d} artists."
    lines = [f"Found in {os.path.basename(table.path)} ({len(table.index.names):,d} artists):"]
    for h in hits:
        lines.append(f"  {h['name']}  ({h['count']} posts | {h['kind']} {int(round(h['score'] * 100))}%)")
    return "\n".join(lines)


def length_comp_for_source_ui(source_choice: str = "Automatic"):
    import gradio as gr
    from modules import sd_models, shared

    sel = (source_choice or "").strip()
    if not sel or sel == "Off":
        return gr.update()
    model = getattr(sd_models.model_data, "sd_model", None)
    unet = getattr(getattr(model, "forge_objects", None), "unet", None)
    info = getattr(model, "sd_checkpoint_info", None)
    if info is None:
        ckpt_title = getattr(shared.opts, "sd_model_checkpoint", None)
        info = sd_models.checkpoint_aliases.get(ckpt_title) if ckpt_title else None
    return gr.update(value=default_length_comp_for_source(unet, sel, info=info))


def build_engram_prefix(
    table: LoadedEngramTable,
    resolved: list[ResolvedEngram],
    *,
    mode: str = "concat",
    strength: float = 1.0,
    bias_mapping: str = "linear",
    extra_bias: float = 0.0,
    scale_vectors_by_weight: bool = False,
) -> tuple[torch.Tensor | None, list[float]]:
    if not resolved or strength <= 0.0:
        return None, []

    eff_mode = mode
    if eff_mode == "auto":
        has_frac = len(resolved) > 1 and any(abs(r.weight - 1.0) > 1e-4 for r in resolved)
        eff_mode = "blend" if has_frac else "concat"

    entry_vecs = [table.get_vectors(r.index) for r in resolved]
    m_cnt = len(entry_vecs)
    weights = [float(r.weight) for r in resolved]

    if eff_mode == "blend" and m_cnt > 1:
        tok_counts = [int(v.shape[0]) for v in entry_vecs]
        if len(set(tok_counts)) > 1:
            raise ValueError(
                f"Cannot blend artists with different token counts ({tok_counts}); use mix_mode='concat'."
            )
        k_tok = tok_counts[0]
        vecs = torch.stack(entry_vecs, dim=0)  # [M, K, D]
        w = torch.tensor(weights, dtype=torch.float32).view(m_cnt, 1, 1)
        w_sum = w.sum().clamp_min(1e-8)
        mixed = (vecs * w).sum(dim=0) / w_sum
        norms = vecs.norm(dim=-1, keepdim=True)
        target_norm = (norms * w).sum(dim=0) / w_sum
        mixed = mixed * (target_norm / mixed.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        if scale_vectors_by_weight and abs(strength - 1.0) > 1e-4:
            mixed = mixed * float(strength)
        b = weight_to_bias(strength, mapping=bias_mapping) + float(extra_bias)
        return mixed, [b] * k_tok

    if eff_mode == "blend":
        v0 = entry_vecs[0]
        k_tok = int(v0.shape[0])
        if scale_vectors_by_weight and abs(weights[0] * strength - 1.0) > 1e-4:
            v0 = v0 * float(weights[0] * strength)
        b = weight_to_bias(weights[0] * strength, mapping=bias_mapping) + float(extra_bias)
        return v0, [b] * k_tok

    if eff_mode != "concat":
        raise ValueError(f"Unsupported artist mix_mode {mode!r}; expected 'concat', 'blend', or 'auto'")

    if scale_vectors_by_weight:
        flat = torch.cat([v * float(w_i * strength) for v, w_i in zip(entry_vecs, weights)], dim=0)
    else:
        flat = torch.cat(entry_vecs, dim=0)

    biases: list[float] = []
    for v, w_i in zip(entry_vecs, weights):
        b = weight_to_bias(w_i * strength, mapping=bias_mapping) + float(extra_bias)
        biases.extend([b] * int(v.shape[0]))
    return flat, biases


def apply_engrams_to_conditioning(
    conditioning: list[list[Any]],
    table: LoadedEngramTable,
    resolved: list[ResolvedEngram],
    *,
    mode: str = "concat",
    strength: float = 1.0,
    bias_mapping: str = "linear",
    length_comp: float = 0.45,
    ref_tokens: int = 0,
) -> list[list[Any]]:
    """Prepend MOSS-TARD K=4 artist engrams and `context_attention_bias` to MOSS-Image conditioning."""
    if not resolved or strength <= 0.0:
        return conditioning

    out: list[list[Any]] = []
    for entry in conditioning:
        cond_tensor = entry[0]
        cond_dict = entry[1].copy()
        if cond_tensor.ndim != 3:
            raise ValueError(f"Expected [B, L, D] conditioning tensor, got {tuple(cond_tensor.shape)}")

        batch, seq_len, dim_in = cond_tensor.shape
        mask = cond_dict.get("attention_mask")
        valid_len = int(mask[0].bool().sum().item()) if (mask is not None and mask.ndim >= 2) else int(seq_len)
        len_bias = prompt_length_bias(valid_len, ref_tokens=ref_tokens, length_comp=length_comp)

        prefix_cpu, prefix_biases = build_engram_prefix(
            table,
            resolved,
            mode=mode,
            strength=strength,
            bias_mapping=bias_mapping,
            extra_bias=len_bias,
        )
        if prefix_cpu is None or prefix_cpu.shape[0] == 0:
            out.append([cond_tensor, cond_dict])
            continue
        if prefix_cpu.shape[-1] != dim_in:
            raise ValueError(f"MOSS-TARD engram dim {prefix_cpu.shape[-1]} != conditioning dim {dim_in}")

        num_prefix = int(prefix_cpu.shape[0])
        prefix = prefix_cpu.to(device=cond_tensor.device, dtype=cond_tensor.dtype).unsqueeze(0).expand(batch, -1, -1)
        new_cond = torch.cat([prefix, cond_tensor], dim=1)

        if mask is not None:
            pref_mask = torch.ones((mask.shape[0], num_prefix), device=mask.device, dtype=mask.dtype)
            cond_dict["attention_mask"] = torch.cat([pref_mask, mask], dim=1)

        need_bias = any(abs(b) > 1e-6 for b in prefix_biases)
        old_bias = cond_dict.get("context_attention_bias")
        if old_bias is not None or need_bias:
            pref_b = torch.tensor(prefix_biases, device=cond_tensor.device, dtype=torch.float32).unsqueeze(0).expand(batch, -1)
            if old_bias is not None:
                old_b = old_bias.to(device=cond_tensor.device, dtype=torch.float32)
                if old_b.shape[0] == 1 and batch > 1:
                    old_b = old_b.expand(batch, -1)
                cond_dict["context_attention_bias"] = torch.cat([pref_b, old_b], dim=1)
            else:
                tail_b = torch.zeros((batch, seq_len), device=cond_tensor.device, dtype=torch.float32)
                cond_dict["context_attention_bias"] = torch.cat([pref_b, tail_b], dim=1)

        raw_mc = cond_dict.get("model_conds")
        if isinstance(raw_mc, dict) and ("c_negpip_mask" in raw_mc or "c_negpip_bias" in raw_mc):
            import comfy.conds

            mc = dict(raw_mc)
            for nk, pad_val in (("c_negpip_mask", 1.0), ("c_negpip_bias", 0.0)):
                c_obj = mc.get(nk)
                t_val = getattr(c_obj, "cond", None)
                if torch.is_tensor(t_val) and t_val.ndim == 3 and t_val.shape[1] == seq_len:
                    pref_t = torch.full((t_val.shape[0], num_prefix, t_val.shape[2]), pad_val, device=t_val.device, dtype=t_val.dtype)
                    wrap_cls = type(c_obj) if isinstance(c_obj, comfy.conds.CONDRegular) else comfy.conds.CONDRegular
                    mc[nk] = wrap_cls(torch.cat([pref_t, t_val], dim=1))
            cond_dict["model_conds"] = mc

        out.append([new_cond, cond_dict])
    return out


def _format_summary(resolved: list[ResolvedEngram]) -> str:
    parts = []
    for r in resolved:
        w = f":{r.weight:.2g}" if abs(r.weight - 1.0) > 1e-4 else ""
        parts.append(f"{r.name}{w}")
    return ", ".join(parts)


def _normalize_recipe_arg(recipe_arg) -> dict | None:
    if recipe_arg is False:
        return None
    if recipe_arg is None or recipe_arg is True:
        return {}
    if isinstance(recipe_arg, (int, float)):
        return {"strength": float(recipe_arg)}
    if isinstance(recipe_arg, dict):
        return dict(recipe_arg)
    raise ValueError(f"recipe mosstard expects bool, float, or dict, got {recipe_arg!r}")


def configure(p, objects, recipe_arg=None, base_encoder=None):
    """Return `(positive_encoder, None)` for MOSS-TARD artist engram injection on MOSS-Image.

    Bundled `MossTard_v1_*` checkpoints activate automatically when `recipe_arg` is None
    unless explicitly disabled (`False` or `source='Off'`). Other MOSS-Image models activate
    when an external engram source is selected via UI or `p.recipes['mosstard']`.
    """
    from modules_forge import prompt_route

    args = _normalize_recipe_arg(recipe_arg)
    if args is None:
        return None, None

    source_choice = str(args.get("source") or "Automatic")
    if source_choice == "Off":
        return None, None

    unet = getattr(objects, "unet", None)
    bundled = has_bundled_mosstard(unet)
    if recipe_arg is None and not bundled:
        return None, None

    strength = float(args.get("strength", 1.0))
    if strength <= 0.0:
        return None, None

    table, resolved_source = resolve_engram_table(unet, source_choice)
    if table is None:
        return None, None

    mix_mode = str(args.get("mix_mode") or "concat")
    if mix_mode not in ("concat", "blend", "auto"):
        raise ValueError(f"Invalid MOSS-TARD mix_mode {mix_mode!r}; expected 'concat', 'blend', or 'auto'")
    fuzzy_threshold = float(args.get("fuzzy_threshold", 0.74))
    match_by = bool(args.get("match_by", True))
    match_at = bool(args.get("match_at", True))
    match_bare = bool(args.get("match_bare", True))
    strip_triggers = bool(args.get("strip_triggers", True))
    default_lc = default_length_comp(table)
    raw_lc = args.get("length_comp")
    length_comp = default_lc if raw_lc is None else float(raw_lc)
    extra_artists = str(args.get("extra_artists") or "").strip()

    box_res, _unknown, warnings = table.index.parse_engram_box(extra_artists, fuzzy_threshold=fuzzy_threshold)
    for w in warnings:
        logger.warning(w)

    def encode_positive(clip, route, part):
        raw_text = prompt_route.text(route, part)
        cleaned, inline_res = table.index.tokenize_prompt_inline(
            raw_text,
            fuzzy_threshold=fuzzy_threshold,
            match_by=match_by,
            match_at=match_at,
            match_bare=match_bare,
            strip_matched=strip_triggers,
        )
        combined: list[ResolvedEngram] = []
        seen: set[int] = set()
        for r in (*inline_res, *box_res):
            if r.index not in seen:
                seen.add(r.index)
                combined.append(r)

        text_for_te = cleaned if cleaned.strip() else " "
        if base_encoder is not None:
            cond_list = base_encoder(clip, route, text_for_te)
        else:
            cond_list = prompt_route.encode(clip, route, text_for_te)

        if not combined:
            return cond_list

        cond_list = apply_engrams_to_conditioning(
            cond_list,
            table,
            combined,
            mode=mix_mode,
            strength=strength,
            bias_mapping="linear",
            length_comp=length_comp,
        )
        summary = _format_summary(combined)
        if summary and "MOSS-TARD" not in p.extra_generation_params:
            p.extra_generation_params["MOSS-TARD"] = summary
            if resolved_source not in ("", "Automatic"):
                p.extra_generation_params["MOSS-TARD source"] = resolved_source
            if mix_mode != "concat":
                p.extra_generation_params["MOSS-TARD mix"] = mix_mode
            if abs(strength - 1.0) > 1e-4:
                p.extra_generation_params["MOSS-TARD strength"] = round(strength, 3)
            if abs(length_comp - default_lc) > 1e-4:
                p.extra_generation_params["MOSS-TARD length comp"] = round(length_comp, 3)
            if extra_artists:
                p.extra_generation_params["MOSS-TARD extra"] = extra_artists
            logger.info("[MOSS-TARD] Applied (%s, str=%.2f, lc=%.2f): %s", mix_mode, strength, length_comp, summary)
        return cond_list

    return encode_positive, None
