"""CPU tests for native Anima cross-generation remapping (LoRA, ControlNet-LLLite, Checkpoint Merger)."""

import json
import os
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

import torch


def _make_anima_patcher(num_blocks: int, cls_name: str = "Anima"):
    blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4, bias=False) for _ in range(num_blocks)])

    class FakeDiff(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = blocks

    FakeDiff.__name__ = cls_name
    diff = FakeDiff()

    class FakeModelSampling:
        def percent_to_sigma(self, pct: float) -> float:
            return 1.0 - float(pct)

    class FakePatcher:
        def __init__(self):
            self.model = types.SimpleNamespace(diffusion_model=diff)
            self.model_options = {"transformer_options": {"patches": {}}}
            self.patches = {}
            self._post_input = []
            self._attn1 = []
            self._attn2 = []
            self._mlp = []

        def clone(self):
            c = FakePatcher()
            c.model = self.model
            return c

        def get_model_object(self, name):
            if name == "model_sampling":
                return FakeModelSampling()
            return None

        def set_model_post_input_patch(self, p):
            self._post_input.append(p)

        def set_model_attn1_patch(self, p):
            self._attn1.append(p)

        def set_model_attn2_patch(self, p):
            self._attn2.append(p)

        def set_model_patch(self, p, name):
            self._mlp.append((name, p))

    return FakePatcher()


def _make_synthetic_anima_lora(num_blocks: int, *, style: str = "dot", dtype=torch.float32) -> dict[str, torch.Tensor]:
    sd = {}
    for i in range(num_blocks):
        val = float(i + 1)
        if style == "dot":
            sd[f"diffusion_model.net.blocks.{i}.self_attn.q_proj.lora_down.weight"] = torch.full((2, 4), val, dtype=dtype)
            sd[f"diffusion_model.net.blocks.{i}.self_attn.q_proj.lora_up.weight"] = torch.full((4, 2), val * 0.1, dtype=dtype)
        else:
            sd[f"lora_unet_net_blocks_{i}_self_attn_q_proj.lora_down.weight"] = torch.full((2, 4), val, dtype=dtype)
            sd[f"lora_unet_net_blocks_{i}_self_attn_q_proj.lora_up.weight"] = torch.full((4, 2), val * 0.1, dtype=dtype)
    sd["diffusion_model.net.llm_adapter.blocks.0.cross_attn.q_proj.lora_down.weight"] = torch.full((2, 4), 99.0, dtype=dtype)
    sd["lora_te_layers_0_self_attn_q_proj.lora_down.weight"] = torch.full((2, 4), 77.0, dtype=dtype)
    return sd


def _make_synthetic_anima_ckpt(num_blocks: int, base_val: float, *, with_v2_connector: bool = False, dtype=torch.float32) -> dict[str, torch.Tensor]:
    sd = {}
    for i in range(num_blocks):
        sd[f"net.blocks.{i}.self_attn.q_proj.weight"] = torch.full((4, 4), base_val + i, dtype=dtype)
        sd[f"net.blocks.{i}.adaln_modulation_cross_attn.1.weight"] = torch.full((4, 4), base_val + 0.5, dtype=dtype)
    sd["net.llm_adapter.blocks.0.cross_attn.q_proj.weight"] = torch.full((4, 4), base_val + 100.0, dtype=dtype)
    sd["net.final_layer.linear.weight"] = torch.full((4, 4), base_val + 200.0, dtype=dtype)
    if with_v2_connector:
        sd["net.anima_v2_connector.semantic_resampler.blocks.0.cross_attention.q_proj.weight"] = torch.full((4, 4), 777.0, dtype=dtype)
        sd["net.anima_v2_connector.quality_anchor.semantic_attentions.0.q_proj.weight"] = torch.full((4, 4), 888.0, dtype=dtype)
    return sd


def _make_tiny_lllite_patcher(num_blocks: int):
    from comfy.ldm.anima.lllite import AnimaLLLite

    sd = {
        "lllite_conditioning1.conv1.weight": torch.zeros((4, 3, 4, 4)),
        "lllite_conditioning1.conv1.bias": torch.zeros((4,)),
        "lllite_conditioning1.norm1.weight": torch.ones((4,)),
        "lllite_conditioning1.norm1.bias": torch.zeros((4,)),
        "lllite_conditioning1.conv2.weight": torch.zeros((4, 4, 3, 3)),
        "lllite_conditioning1.conv2.bias": torch.zeros((4,)),
        "lllite_conditioning1.norm2.weight": torch.ones((4,)),
        "lllite_conditioning1.norm2.bias": torch.zeros((4,)),
        "lllite_conditioning1.conv3.weight": torch.zeros((8, 4, 4, 4)),
        "lllite_conditioning1.conv3.bias": torch.zeros((8,)),
        "lllite_conditioning1.norm3.weight": torch.ones((8,)),
        "lllite_conditioning1.norm3.bias": torch.zeros((8,)),
        "lllite_conditioning1.proj.weight": torch.zeros((4, 8, 1, 1)),
        "lllite_conditioning1.proj.bias": torch.zeros((4,)),
        "lllite_conditioning1.out_norm.weight": torch.ones((4,)),
        "lllite_conditioning1.out_norm.bias": torch.zeros((4,)),
    }
    in_dim, cond_dim, mlp_dim = 4, 4, 4
    for i in range(num_blocks):
        prefix = f"lllite_dit_blocks_{i}_self_attn_q_proj"
        sd[f"{prefix}.down.weight"] = torch.eye(mlp_dim, in_dim)
        sd[f"{prefix}.down.bias"] = torch.zeros((mlp_dim,))
        sd[f"{prefix}.mid.weight"] = torch.ones((mlp_dim, mlp_dim + cond_dim)) * 0.25
        sd[f"{prefix}.mid.bias"] = torch.zeros((mlp_dim,))
        sd[f"{prefix}.cond_to_film.weight"] = torch.zeros((2 * mlp_dim, cond_dim))
        sd[f"{prefix}.cond_to_film.bias"] = torch.zeros((2 * mlp_dim,))
        # Encode block index into up.bias so every block's contribution is uniquely identifiable
        sd[f"{prefix}.up.weight"] = torch.zeros((in_dim, mlp_dim))
        sd[f"{prefix}.up.bias"] = torch.full((in_dim,), float(i + 1))
        sd[f"{prefix}.depth_embed"] = torch.zeros((cond_dim,))

    import comfy.ops
    lllite = AnimaLLLite(sd, {"lllite.version": "2"}, device="cpu", dtype=torch.float32, operations=comfy.ops.manual_cast)
    lllite.load_state_dict(sd, strict=True)
    return types.SimpleNamespace(model=lllite)


def run():
    from safetensors.torch import save_file, load_file
    from modules import extras, sd_models, shared, ui_checkpoint_merger
    from modules_forge import anima_remap, lora_hooks
    from modules_forge.comfy_recipes import model_patch
    from comfy.ldm.anima.lllite import AnimaLLLitePatch, AnimaLLLiteAttentionPatch, AnimaLLLiteMLPPatch

    checks = {}

    # 1. Manifests and composition consistency
    manifests = anima_remap.list_available_manifests()
    m28_40 = anima_remap.resolve_manifest(anima_remap.AUTO_MANIFEST_LABEL, 28, 40)
    m40_52 = anima_remap.resolve_manifest(anima_remap.AUTO_MANIFEST_LABEL, 40, 52)
    m28_52 = anima_remap.resolve_manifest(anima_remap.AUTO_MANIFEST_LABEL, 28, 52)
    map_28_40 = anima_remap.build_base_to_target(m28_40)
    map_40_52 = anima_remap.build_base_to_target(m40_52)
    map_28_52 = anima_remap.build_base_to_target(m28_52)
    composed = {i: map_40_52[map_28_40[i]] for i in range(28)}
    checks["manifests: 28->40, 40->52, 28->52 load cleanly and 28->52 equals exact composition"] = (
        len(manifests) >= 3
        and len(map_28_40) == 28 and len(map_40_52) == 40 and len(map_28_52) == 28
        and map_28_52 == composed
        and set(map_28_40.values()).isdisjoint(set(m28_40["insertion_positions"]))
        and set(map_40_52.values()).isdisjoint(set(m40_52["insertion_positions"]))
        and set(map_28_52.values()).isdisjoint(set(m28_52["insertion_positions"]))
        and all(anima_remap.build_insertion_neighbors(m)[int(k)][0] == v for m in (m28_40, m40_52, m28_52) for k, v in m["inserted_to_source"].items())
    )

    # 2. Key exclusions: llm_adapter and Anima-3.8B semantic_resampler.blocks.* are untouched
    ckpt52 = _make_synthetic_anima_ckpt(52, 10.0, with_v2_connector=True)
    checks["block detection excludes llm_adapter and Anima-3.8B semantic_resampler.blocks.*"] = (
        anima_remap.is_anima_state_dict(ckpt52)
        and anima_remap.get_state_dict_block_count(ckpt52.keys()) == 52
        and anima_remap.remap_key("net.llm_adapter.blocks.0.cross_attn.q_proj.weight", map_28_40) == ("net.llm_adapter.blocks.0.cross_attn.q_proj.weight", None)
        and anima_remap.remap_key("net.anima_v2_connector.semantic_resampler.blocks.0.cross_attention.q_proj.weight", map_28_40)
            == ("net.anima_v2_connector.semantic_resampler.blocks.0.cross_attention.q_proj.weight", None)
    )

    # 3. Non-Anima model early exit
    non_anima = _make_anima_patcher(40, cls_name="Flux")
    lora28 = _make_synthetic_anima_lora(28, style="dot")
    out_non, info_non = anima_remap.remap_lora_state_dict(lora28, non_anima)
    checks["non-Anima models are bypassed untouched and have no remap cache key"] = (
        out_non is lora28 and info_non["action"] == "not_anima" and anima_remap.lora_remap_cache_key(non_anima) is None
    )

    # 4. LoRA auto-remap 28->40, 28->52, kohya underscore, extension, front/back blend, FP8, mismatch guard, disk cache
    u28, u40, u52 = _make_anima_patcher(28), _make_anima_patcher(40), _make_anima_patcher(52)
    rem40, info40 = anima_remap.remap_lora_state_dict(lora28, u40, auto_remap=True, extend_to_new_layers=False)
    rem52, info52 = anima_remap.remap_lora_state_dict(lora28, u52, auto_remap=True, extend_to_new_layers=False)
    lora28_kohya = _make_synthetic_anima_lora(28, style="kohya")
    rem40_k, _ = anima_remap.remap_lora_state_dict(lora28_kohya, u40, auto_remap=True, extend_to_new_layers=False)
    checks["LoRA remap 28->40 and 28->52 preserves non-block keys, maps dot & kohya keys, and never mutates input"] = (
        info40["action"] == "remapped" and info52["action"] == "remapped"
        and "diffusion_model.net.blocks.2.self_attn.q_proj.lora_down.weight" not in rem40
        and float(rem40["diffusion_model.net.blocks.3.self_attn.q_proj.lora_down.weight"][0, 0]) == 3.0  # base idx 2 -> target 3
        and float(rem52["diffusion_model.net.blocks.4.self_attn.q_proj.lora_down.weight"][0, 0]) == 3.0  # base idx 2 -> target 4
        and "diffusion_model.net.llm_adapter.blocks.0.cross_attn.q_proj.lora_down.weight" in rem40
        and "lora_te_layers_0_self_attn_q_proj.lora_down.weight" in rem40
        and "lora_unet_net_blocks_2_self_attn_q_proj.lora_down.weight" not in rem40_k
        and float(rem40_k["lora_unet_net_blocks_3_self_attn_q_proj.lora_down.weight"][0, 0]) == 3.0
        and "diffusion_model.net.blocks.2.self_attn.q_proj.lora_down.weight" in lora28
    )

    rem40_ext_front, info_ef = anima_remap.remap_lora_state_dict(
        lora28, u40, auto_remap=True, extend_to_new_layers=True, extend_strength=0.5, blend_ratio=1.0
    )
    rem40_ext_blend, info_eb = anima_remap.remap_lora_state_dict(
        lora28, u40, auto_remap=True, extend_to_new_layers=True, extend_strength=0.5, blend_ratio=0.25
    )
    # Inserted target block 2 sits between base 1 (val=2.0) and base 2 (val=3.0)
    v_front = float(rem40_ext_front["diffusion_model.net.blocks.2.self_attn.q_proj.lora_down.weight"][0, 0])
    v_blend = float(rem40_ext_blend["diffusion_model.net.blocks.2.self_attn.q_proj.lora_down.weight"][0, 0])
    expected_blend = (2.0 * 0.25 + 3.0 * 0.75) * 0.5
    # FP8 LoRA with extend_to_new_layers on CPU
    lora28_fp8 = _make_synthetic_anima_lora(28, style="dot", dtype=torch.float8_e4m3fn)
    rem40_fp8, info_fp8 = anima_remap.remap_lora_state_dict(
        lora28_fp8, u40, auto_remap=True, extend_to_new_layers=True, extend_strength=0.5, blend_ratio=0.5
    )
    checks["LoRA extend_to_new_layers supports front copy, front/back blend, and FP8 CPU arithmetic"] = (
        info_ef["extended"] == 24 and abs(v_front - 1.0) < 1e-5
        and info_eb["extended"] == 24 and abs(v_blend - expected_blend) < 1e-5
        and info_fp8["extended"] == 24
        and rem40_fp8["diffusion_model.net.blocks.2.self_attn.q_proj.lora_down.weight"].dtype == torch.float32
    )

    # Downward LoRA mismatch raises by default, warns under opt-out
    lora52 = _make_synthetic_anima_lora(52, style="dot")
    raised_mismatch = False
    try:
        anima_remap.remap_lora_state_dict(lora52, u28, mismatch_policy=anima_remap.MISMATCH_ERROR)
    except anima_remap.AnimaBlockMismatchError:
        raised_mismatch = True
    warn_sd, warn_info = anima_remap.remap_lora_state_dict(lora52, u28, mismatch_policy=anima_remap.MISMATCH_WARN)
    checks["LoRA downward mismatch raises AnimaBlockMismatchError by default and allows warn opt-out"] = (
        raised_mismatch and warn_sd is lora52 and warn_info["action"] == "mismatch_warn"
    )

    # Disk cache + settings hash + lora_hooks.build_lora_hook_group wiring
    with tempfile.TemporaryDirectory() as tmp:
        src_lora = os.path.join(tmp, "test_anima28.safetensors")
        save_file(lora28, src_lora)
        _, info_s1 = anima_remap.remap_lora_state_dict(
            lora28, u40, filename=src_lora, auto_remap=True, save_remapped=True, extend_to_new_layers=False
        )
        _, info_s2 = anima_remap.remap_lora_state_dict(
            lora28, u40, filename=src_lora, auto_remap=True, save_remapped=True, extend_to_new_layers=False
        )
        _, info_s3 = anima_remap.remap_lora_state_dict(
            lora28, u40, filename=src_lora, auto_remap=True, save_remapped=False, extend_to_new_layers=True, extend_strength=0.75
        )
        # Verify lora_hooks.build_lora_hook_group and networks.load_lora_for_models both remap 28->40
        import importlib.util
        sys.path.insert(0, os.path.join(str(Path(__file__).resolve().parents[1]), "extensions-builtin", "Lora"))
        import networks
        seen_lora_keys = []
        def fake_comfy_load(m, c, lora_d, sm, sc):
            seen_lora_keys.extend(lora_d.keys())
            return m, c
        with mock.patch.dict(shared.opts.data, {"anima_lora_auto_remap": True, "anima_lora_extend_to_new_layers": False}), \
             mock.patch("comfy.sd.load_lora_for_models", side_effect=fake_comfy_load):
            hg = lora_hooks.build_lora_hook_group(src_lora, strength_model=0.8, strength_clip=0.0, model=u40)
            hook_keys = list(hg.hooks[0].weights.keys())
            networks.load_lora_for_models(u40, None, lora28, 0.8, 0.0, filename=src_lora)
        checks["LoRA disk cache hashes settings cleanly and networks + lora_hooks both auto-remap"] = (
            info_s1["saved_path"] is not None and os.path.isfile(info_s1["saved_path"])
            and info_s2["action"] == "cache_hit" and info_s2["cache_path"] == info_s1["saved_path"]
            and info_s3["action"] == "remapped"
            and "diffusion_model.net.blocks.3.self_attn.q_proj.lora_down.weight" in hook_keys
            and "diffusion_model.net.blocks.2.self_attn.q_proj.lora_down.weight" not in hook_keys
            and "diffusion_model.net.blocks.3.self_attn.q_proj.lora_down.weight" in seen_lora_keys
            and "diffusion_model.net.blocks.2.self_attn.q_proj.lora_down.weight" not in seen_lora_keys
        )

    # Cache key changes when settings change
    ck1 = anima_remap.lora_remap_cache_key(u40, {"anima_lora_extend_to_new_layers": False})
    ck2 = anima_remap.lora_remap_cache_key(u40, {"anima_lora_extend_to_new_layers": True, "anima_lora_extend_strength": 0.5})
    ck3 = anima_remap.lora_remap_cache_key(u40, {"anima_lora_extend_to_new_layers": True, "anima_lora_extend_strength": 0.8})
    checks["networks cache key invalidates whenever Anima remap settings change"] = (
        ck1 is not None and ck1 != ck2 and ck2 != ck3
    )

    # 5. Anima ControlNet-LLLite zero-copy block routing via model_patch.anima_lllite_apply
    lllite28 = _make_tiny_lllite_patcher(28)
    lllite40 = _make_tiny_lllite_patcher(40)
    img = torch.zeros((1, 16, 16, 3))
    cond_emb = torch.zeros((1, 4, 4))
    q_in = torch.zeros((1, 4, 4))

    with mock.patch.dict(shared.opts.data, {
        "anima_lllite_auto_remap": True,
        "anima_remap_manifest": anima_remap.AUTO_MANIFEST_LABEL,
        "anima_lllite_extend_to_new_layers": False,
        "anima_lllite_extend_strength": 0.5,
    }):
        # 28 -> 28: stock patch classes (no wrapper)
        patched28 = model_patch.anima_lllite_apply(u28, lllite28, img, 1.0, 0.0, 1.0)
        # 28 -> 40 without extension
        patched40 = model_patch.anima_lllite_apply(u40, lllite28, img, 1.0, 0.0, 1.0)
        p40_post = patched40._post_input[0]
        p40_attn1 = patched40._attn1[0]
        out_blk2_noop = p40_attn1(q_in.clone(), q_in.clone(), q_in.clone(), extra_options={"model_patch_data": {p40_post: cond_emb}, "block_index": 2})["q"]
        out_blk3_from2 = p40_attn1(q_in.clone(), q_in.clone(), q_in.clone(), extra_options={"model_patch_data": {p40_post: cond_emb}, "block_index": 3})["q"]
        # 40 -> 28 downward remap: host block 2 routes from checkpoint block 3 (bias = 4.0)
        patched_down = model_patch.anima_lllite_apply(u28, lllite40, img, 1.0, 0.0, 1.0)
        pd_post = patched_down._post_input[0]
        pd_attn1 = patched_down._attn1[0]
        out_down_blk2 = pd_attn1(q_in.clone(), q_in.clone(), q_in.clone(), extra_options={"model_patch_data": {pd_post: cond_emb}, "block_index": 2})["q"]

    with mock.patch.dict(shared.opts.data, {
        "anima_lllite_auto_remap": True,
        "anima_remap_manifest": anima_remap.AUTO_MANIFEST_LABEL,
        "anima_lllite_extend_to_new_layers": True,
        "anima_lllite_extend_strength": 0.5,
    }):
        # 28 -> 40 WITH extension: host block 2 routes from base block 1 (bias = 2.0) scaled by 0.5 => 1.0
        patched40_ext = model_patch.anima_lllite_apply(u40, lllite28, img, 1.0, 0.0, 1.0)
        pe_post = patched40_ext._post_input[0]
        pe_attn1 = patched40_ext._attn1[0]
        out_blk2_ext = pe_attn1(q_in.clone(), q_in.clone(), q_in.clone(), extra_options={"model_patch_data": {pe_post: cond_emb}, "block_index": 2})["q"]

    # Missing manifest pair raises AnimaBlockMismatchError
    u36 = _make_anima_patcher(36)
    lllite_err = False
    try:
        anima_remap.build_lllite_routing(u36, lllite28, auto_remap=True)
    except anima_remap.AnimaBlockMismatchError:
        lllite_err = True

    checks["Anima ControlNet-LLLite routes 28->40, 40->28, extend_to_new_layers zero-copy, and keeps AnimaLLLitePatch"] = (
        isinstance(patched28._attn1[0], AnimaLLLiteAttentionPatch)
        and isinstance(patched28._mlp[0][1], AnimaLLLiteMLPPatch)
        and isinstance(p40_post, AnimaLLLitePatch)
        and torch.equal(out_blk2_noop, q_in)
        and float(out_blk3_from2[0, 0, 0]) == 3.0  # base block 2 -> up.bias = 3.0
        and float(out_blk2_ext[0, 0, 0]) == 1.0    # base block 1 (bias 2.0) * 0.5 = 1.0
        and float(out_down_blk2[0, 0, 0]) == 4.0   # checkpoint block 3 -> up.bias = 4.0
        and lllite_err
    )

    # 6. Anima Checkpoint Merger (28+40, 40+28, 40+52 with semantic_resampler, Add difference, FP8 + safetensors save)
    c28 = _make_synthetic_anima_ckpt(28, 100.0)
    c40 = _make_synthetic_anima_ckpt(40, 200.0)
    c52 = _make_synthetic_anima_ckpt(52, 300.0, with_v2_connector=True)

    # Weighted sum A=28, B=40, M=0.25 => A*0.75 + B*0.25 on shared blocks; inserted blocks 100% B (40)
    m_ab, info_ab = anima_remap.merge_anima_state_dicts(c28, c40, None, interp_method="Weighted sum", multiplier=0.25)
    # Weighted sum A=40, B=28, M=0.75 => A*0.25 + B*0.75 (exact mirror of above!)
    m_ba, info_ba = anima_remap.merge_anima_state_dicts(c40, c28, None, interp_method="Weighted sum", multiplier=0.75)
    # Block 3 in 40 corresponds to base block 2 in 28: c28[2]=102, c40[3]=203 => 0.75*102 + 0.25*203 = 127.25
    # Inserted block 2 in 40 stays 202.0 when extend_ratio=0.0
    m_ext, info_ext = anima_remap.merge_anima_state_dicts(
        c40, c28, None, interp_method="Weighted sum", multiplier=0.5, extend_ratio=0.4, blend_ratio=0.25
    )
    # Inserted block 2 in 40: small front=base1(101), back=base2(102) => blended_small = 101*0.25 + 102*0.75 = 101.75
    # final = 202*(1-0.4) + 101.75*0.4 = 121.2 + 40.7 = 161.9
    m_40_52, info_40_52 = anima_remap.merge_anima_state_dicts(c40, c52, None, interp_method="Weighted sum", multiplier=0.5)
    # Add difference: A=40 + 0.5 * (B=28_ft - C=28_base)
    c28_ft = {k: v + 10.0 for k, v in c28.items()}
    m_diff, info_diff = anima_remap.merge_anima_state_dicts(
        c40, c28_ft, c28, interp_method="Add difference", multiplier=0.5, extend_ratio=0.4, blend_ratio=1.0
    )
    # Shared block 3: 203 + 0.5*10 = 208; inserted block 2: 202 + 0.5*0.4*10 = 204
    diff_down_err = False
    try:
        anima_remap.merge_anima_state_dicts(c28, c40, c40, interp_method="Add difference", multiplier=0.5)
    except anima_remap.AnimaBlockMismatchError:
        diff_down_err = True

    checks["Anima merge handles 28<->40 symmetry, 40<->52 v2 connector, extend+blend, and Add difference"] = (
        info_ab["output_blocks"] == 40 and info_ba["output_blocks"] == 40
        and abs(float(m_ab["net.blocks.3.self_attn.q_proj.weight"][0, 0]) - 127.25) < 1e-4
        and abs(float(m_ba["net.blocks.3.self_attn.q_proj.weight"][0, 0]) - 127.25) < 1e-4
        and abs(float(m_ab["net.blocks.2.self_attn.q_proj.weight"][0, 0]) - 202.0) < 1e-4
        and abs(float(m_ext["net.blocks.2.self_attn.q_proj.weight"][0, 0]) - 161.9) < 1e-4
        and info_40_52["output_blocks"] == 52
        and abs(float(m_40_52["net.anima_v2_connector.semantic_resampler.blocks.0.cross_attention.q_proj.weight"][0, 0]) - 777.0) < 1e-4
        and abs(float(m_40_52["net.llm_adapter.blocks.0.cross_attn.q_proj.weight"][0, 0]) - 350.0) < 1e-4
        and info_diff["action"] == "remapped_add_difference"
        and abs(float(m_diff["net.blocks.3.self_attn.q_proj.weight"][0, 0]) - 208.0) < 1e-4
        and abs(float(m_diff["net.blocks.2.self_attn.q_proj.weight"][0, 0]) - 204.0) < 1e-4
        and diff_down_err
    )

    # End-to-end extras.run_modelmerger with real safetensors on disk
    with tempfile.TemporaryDirectory() as tmp:
        p_a = os.path.join(tmp, "anima28.safetensors")
        p_b = os.path.join(tmp, "anima40.safetensors")
        save_file(c28, p_a)
        save_file(c40, p_b)
        info_a = sd_models.CheckpointInfo(p_a)
        info_b = sd_models.CheckpointInfo(p_b)
        info_a.sha256, info_b.sha256 = "aaaa", "bbbb"
        with mock.patch.dict(sd_models.checkpoints_list, {"A": info_a, "B": info_b}, clear=False), \
             mock.patch.object(sd_models, "model_path", tmp), \
             mock.patch.object(sd_models, "list_models", lambda: None), \
             mock.patch.object(shared.cmd_opts, "ckpt_dir", tmp):
            res = extras.run_modelmerger(
                "task1", "A", "B", "", "Weighted sum", 0.5, False, "merged_anima40",
                "safetensors", 3, "None", "", True, True, False, "{}",
                anima_auto_remap=True, anima_manifest=anima_remap.AUTO_MANIFEST_LABEL,
                anima_extend_ratio=1.0, anima_blend_ratio=1.0,
            )
        out_file = os.path.join(tmp, "merged_anima40.safetensors")
        saved_sd = load_file(out_file)
        from safetensors import safe_open
        with safe_open(out_file, framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}
        recipe = json.loads(meta.get("sd_merge_recipe", "{}"))
        checks["extras.run_modelmerger writes valid remapped 40-block safetensors and merge_recipe metadata"] = (
            os.path.isfile(out_file)
            and anima_remap.get_state_dict_block_count(saved_sd.keys()) == 40
            and abs(float(saved_sd["net.blocks.3.self_attn.q_proj.weight"][0, 0]) - 152.5) < 1e-4
            and abs(float(saved_sd["net.blocks.2.self_attn.q_proj.weight"][0, 0]) - 101.0) < 1e-4
            and recipe.get("anima_remap", {}).get("manifest") == "expand_manifest_28_40.json"
            and "Anima remap -> 40 blocks" in res[-1]
        )

    # 7. Settings and Checkpoint Merger UI wiring
    expected_opts = (
        "anima_lora_auto_remap",
        "anima_lllite_auto_remap",
        "anima_remap_manifest",
        "anima_lora_mismatch_policy",
        "anima_lora_extend_to_new_layers",
        "anima_lora_extend_strength",
        "anima_lora_extend_blend_ratio",
        "anima_lora_save_remapped",
        "anima_lllite_extend_to_new_layers",
        "anima_lllite_extend_strength",
    )
    merger_ui = ui_checkpoint_merger.UiCheckpointMerger()
    checks["Settings expose all 10 Anima Remap options and UiCheckpointMerger exposes cross-gen controls"] = (
        all(opt in shared.options_templates for opt in expected_opts)
        and shared.opts.anima_lora_auto_remap is True
        and shared.opts.anima_lllite_auto_remap is True
        and hasattr(merger_ui, "anima_auto_remap")
        and hasattr(merger_ui, "anima_manifest")
        and hasattr(merger_ui, "anima_extend_ratio")
        and hasattr(merger_ui, "anima_blend_ratio")
    )

    failed = [name for name, ok in checks.items() if not ok]
    for name, ok in checks.items():
        print(("ok  " if ok else "FAIL"), name)
    assert not failed, f"Failed checks: {failed}"
    print("OK")


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [
            str(root / "launch.py"),
            "--always-cpu",
            "--skip-prepare-environment",
            "--no-download-sd-model",
            "--disable-extra-extensions",
            "--data-dir",
            data,
        ]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        import modules.processing  # noqa: F401
        run()
