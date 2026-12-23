"""CPU-only unit and native pipeline integration tests for MOSS-TARD (5,002+ Artist Engrams)."""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks() -> dict[str, bool]:
    import torch
    from safetensors.torch import save_file
    import comfy.conds
    import comfy.supported_models
    from modules_forge import families, family_controls, mosstard, native_pipeline, prompt_route

    checks: dict[str, bool] = {}

    artists = [
        "by dairi",
        "by chen bin",
        "by mika pikazo",
        "by wlop",
        "by ask (askzy)",
        "by tianliang duohe fangdongye",
        "by smile (qd4nsvik)",
        "by forest (4423)",
        "by terada tera",
        "by diives",
    ]
    counts = {name: (10000 - i * 500) for i, name in enumerate(artists)}
    sha = mosstard.compute_vocab_sha256(artists, version=1)
    vocab_json = json.dumps({"version": 1, "artists": artists, "counts": counts, "sha256": sha})

    torch.manual_seed(1234)
    k_tok, dim = 4, 64
    engram_weights = torch.randn(len(artists), k_tok, dim, dtype=torch.bfloat16)

    with tempfile.TemporaryDirectory() as tmpdir:
        bundled_ckpt = os.path.join(tmpdir, "MossTard_v1_bf16.safetensors")
        standalone_tbl = os.path.join(tmpdir, "MossTard_v1_engrams_only_bf16.safetensors")
        plain_ckpt = os.path.join(tmpdir, "moss_image_sft_bf16.safetensors")

        meta_bundled = {
            "engram.tensor_key": "moss_engrams.weight",
            "engram.tokens_per_artist": str(k_tok),
            "engram.dim": str(dim),
            "mosstard.version": "1.0",
            "mosstard.variant": "bf16",
            "vocab_json": vocab_json,
        }
        save_file(
            {
                "img_in.weight": torch.zeros(16, 16, dtype=torch.bfloat16),
                "txt_in.weight": torch.zeros(16, 16, dtype=torch.bfloat16),
                "double_blocks.0.img_attn.qkv.weight": torch.zeros(16, 16, dtype=torch.bfloat16),
                "moss_engrams.weight": engram_weights,
            },
            bundled_ckpt,
            metadata=meta_bundled,
        )
        save_file(
            {"weight": engram_weights},
            standalone_tbl,
            metadata={"tokens_per_artist": str(k_tok), "vocab_json": vocab_json},
        )
        save_file(
            {"img_in.weight": torch.zeros(16, 16, dtype=torch.bfloat16)},
            plain_ckpt,
        )

        # 1. Header detection & bundle splitting
        raw_sd = {
            "img_in.weight": torch.ones(4, 4),
            "moss_engrams.weight": engram_weights.clone(),
        }
        is_bundle = mosstard.is_mosstard_bundle(raw_sd, meta_bundled)
        clean_sd, bundle = mosstard.split_mosstard_bundle(raw_sd, meta_bundled)
        dummy_dm = types.SimpleNamespace()
        dummy_patcher = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=dummy_dm))
        attached = mosstard.attach_mosstard_bundle(dummy_patcher, bundle, meta_bundled, bundled_ckpt)

        checks["header detection and split_mosstard_bundle pop moss_engrams.weight cleanly and attach table"] = (
            mosstard.has_header_mosstard(bundled_ckpt)
            and mosstard.has_header_mosstard(standalone_tbl)
            and not mosstard.has_header_mosstard(plain_ckpt)
            and is_bundle
            and "moss_engrams.weight" not in clean_sd
            and "img_in.weight" in clean_sd
            and attached is not None
            and mosstard.has_bundled_mosstard(dummy_patcher)
            and attached.weight.shape == (len(artists), k_tok, dim)
        )

        # 2. Trigger syntaxes (`by`, `@`, bare, `<engram:...>`, weights, fuzzy typos) & 0% false positives on common tags
        table = mosstard.ENGRAM_CACHE.get_table(standalone_tbl)
        cleaned, hits = table.index.tokenize_prompt_inline(
            "masterpiece, 1girl, solo, smile, forest, bow, white shirt, "
            "(by chen bin:0.75), @wlop, askzy, by fangdoye, <engram:diives:0.9>"
        )
        matched_names = [(h.name, round(h.weight, 2)) for h in hits]
        checks["fuzzy tokenizer resolves by/@/bare/handle/typo/<engram> triggers and ignores common Danbooru tags"] = (
            matched_names
            == [
                ("by diives", 0.9),
                ("by chen bin", 0.75),
                ("by wlop", 1.0),
                ("by ask (askzy)", 1.0),
                ("by tianliang duohe fangdongye", 1.0),
            ]
            and "smile" in cleaned
            and "forest" in cleaned
            and "chen bin" not in cleaned
            and "@wlop" not in cleaned
            and "<engram:" not in cleaned
        )

        # 3. Conditioning injection (`concat` vs `blend`, `attention_mask`, `context_attention_bias` + length_comp)
        long_seq = 128
        base_cond = [[
            torch.ones(1, long_seq, dim, dtype=torch.bfloat16),
            {"attention_mask": torch.ones(1, long_seq, dtype=torch.long)},
        ]]
        _, mix_res = table.index.tokenize_prompt_inline("(by chen bin:0.65), (@terada tera:0.65)")
        cond_concat = mosstard.apply_engrams_to_conditioning(base_cond, table, mix_res, mode="concat", strength=1.0, length_comp=0.45)
        cond_blend = mosstard.apply_engrams_to_conditioning(base_cond, table, mix_res, mode="blend", strength=1.0, length_comp=0.45)
        cond_auto = mosstard.apply_engrams_to_conditioning(base_cond, table, mix_res, mode="auto", strength=1.0, length_comp=0.45)

        checks["apply_engrams_to_conditioning prepends K=4 tokens, updates attention_mask, and builds context_attention_bias"] = (
            cond_concat[0][0].shape == (1, 2 * k_tok + long_seq, dim)
            and cond_concat[0][1]["attention_mask"].shape == (1, 2 * k_tok + long_seq)
            and cond_concat[0][1]["context_attention_bias"].shape == (1, 2 * k_tok + long_seq)
            and cond_blend[0][0].shape == (1, k_tok + long_seq, dim)
            and cond_blend[0][1]["context_attention_bias"].shape == (1, k_tok + long_seq)
            and torch.allclose(cond_blend[0][0].float(), cond_auto[0][0].float(), atol=1e-5)
            and float(cond_concat[0][1]["context_attention_bias"][0, -1].item()) == 0.0
            and float(cond_concat[0][1]["context_attention_bias"][0, 0].item()) != 0.0
        )

        # 4. Native pipeline end-to-end `conds` auto-activation on bundled MOSSImage (positive ONLY, negative untouched!)
        by_name = {cls.__name__: cls for cls in comfy.supported_models.models}
        moss_family = families.describe(by_name["MOSSImage"])

        class ToyMossClip:
            def __init__(self):
                self.seen: list[str] = []

            def tokenize(self, text):
                self.seen.append(text)
                return {"text": text}

            def encode_from_tokens_scheduled(self, tokens):
                t = torch.zeros(1, 12, dim, dtype=torch.bfloat16)
                return [[t, {"attention_mask": torch.ones(1, 12, dtype=torch.long)}]]

        toy_clip = ToyMossClip()
        sd_model = types.SimpleNamespace(
            family=moss_family,
            sd_checkpoint_info=types.SimpleNamespace(filename=bundled_ckpt, title="MossTard_v1_bf16.safetensors"),
            forge_objects=types.SimpleNamespace(unet=dummy_patcher, clip=toy_clip, vae=None),
        )
        p = types.SimpleNamespace(
            sd_model=sd_model,
            extra_generation_params={},
            recipes=None,
            reference_images=None,
            init_latent=None,
        )
        scheduled = native_pipeline.conds(
            p,
            toy_clip,
            "1girl, princess zelda, by mika pikazo, by wlop",
            "by mika pikazo, blurry, watermark",
            22,
            variant="Embeddings (artists)",
        )
        pos_flat = prompt_route.flat(scheduled[0])
        neg_flat = prompt_route.flat(scheduled[1])

        checks["native_pipeline.conds auto-activates bundled MOSS-TARD on positive prompt only and leaves negative untouched"] = (
            toy_clip.seen == ["1girl, princess zelda", "by mika pikazo, blurry, watermark"]
            and pos_flat[0][0].shape == (1, 2 * k_tok + 12, dim)
            and neg_flat[0][0].shape == (1, 12, dim)
            and "context_attention_bias" not in neg_flat[0][1]
            and p.extra_generation_params.get("MOSS-TARD") == "by mika pikazo, by wlop"
        )

        # 5. MOSSImage `Embeddings (artists)` variant detection, defaults, and legacy `mosstard` alias
        detected_var = family_controls.detect_variant(moss_family, bundled_ckpt)
        detected_kromoss = family_controls.detect_variant(moss_family, "/m/kromoss_bf16_OPD-priming.safetensors")
        detected_plain = family_controls.detect_variant(moss_family, plain_ckpt)
        var_defaults = family_controls.family_defaults(moss_family, detected_var)
        alias_defaults = family_controls.family_defaults(moss_family, "mosstard")
        active_recs = native_pipeline.chosen(types.SimpleNamespace(recipes=None, variant_recipe=None, variant_recipes=var_defaults.get("recipes")), moss_family)
        checks["MOSSImage Embeddings (artists) variant auto-detects MossTard/Kromoss, preserves legacy mosstard alias, and sets 22 steps / CFG 3.2 / Euler / Shift 5.0 / SLG off"] = (
            detected_var == "Embeddings (artists)"
            and detected_kromoss == "Embeddings (artists)"
            and detected_plain == "None"
            and family_controls.resolve_variant(moss_family, "mosstard") == "Embeddings (artists)"
            and family_controls.variant_error("mosstard", sd_model.sd_checkpoint_info, moss_family) is None
            and var_defaults == alias_defaults
            and var_defaults.get("steps") == 22
            and var_defaults.get("cfg") == 3.2
            and var_defaults.get("sampler") == "euler"
            and var_defaults.get("shift") == 5.0
            and active_recs.get("slg") is None
        )

        # 6. NegPiP token alignment (`c_negpip_mask` / `c_negpip_bias` in `model_conds`)
        np_seq = 8
        mask_tensor = torch.tensor([[[1.0], [-1.0], [1.0], [-0.5], [1.0], [1.0], [-1.0], [1.0]]], dtype=torch.float32)
        bias_tensor = torch.tensor([[[0.0], [0.25], [-0.1], [0.5], [0.0], [-0.3], [0.4], [0.0]]], dtype=torch.float32)
        orig_mc = {
            "c_negpip_mask": comfy.conds.CONDRegular(mask_tensor),
            "c_negpip_bias": comfy.conds.CONDRegular(bias_tensor),
        }
        in_cond_dict = {
            "attention_mask": torch.ones(1, np_seq, dtype=torch.long),
            "model_conds": orig_mc,
        }
        np_cond = [[torch.ones(1, np_seq, dim, dtype=torch.bfloat16), in_cond_dict]]
        _, single_res = table.index.tokenize_prompt_inline("by wlop")
        np_out = mosstard.apply_engrams_to_conditioning(np_cond, table, single_res, mode="concat", strength=1.0)
        out_mc = np_out[0][1]["model_conds"]
        out_mask = out_mc["c_negpip_mask"].cond
        out_bias = out_mc["c_negpip_bias"].cond
        checks["apply_engrams_to_conditioning pads c_negpip_mask (1.0) and c_negpip_bias (0.0) without mutating input model_conds"] = (
            len(single_res) == 1
            and out_mc is not orig_mc
            and in_cond_dict["model_conds"] is orig_mc
            and orig_mc["c_negpip_mask"].cond is mask_tensor
            and orig_mc["c_negpip_bias"].cond is bias_tensor
            and orig_mc["c_negpip_mask"].cond.shape == (1, np_seq, 1)
            and orig_mc["c_negpip_bias"].cond.shape == (1, np_seq, 1)
            and isinstance(out_mc["c_negpip_mask"], comfy.conds.CONDRegular)
            and isinstance(out_mc["c_negpip_bias"], comfy.conds.CONDRegular)
            and out_mask.shape == (1, k_tok + np_seq, 1)
            and out_bias.shape == (1, k_tok + np_seq, 1)
            and torch.equal(out_mask[:, :k_tok, :], torch.ones(1, k_tok, 1, dtype=mask_tensor.dtype))
            and torch.equal(out_mask[:, k_tok:, :], mask_tensor)
            and torch.equal(out_bias[:, :k_tok, :], torch.zeros(1, k_tok, 1, dtype=bias_tensor.dtype))
            and torch.equal(out_bias[:, k_tok:, :], bias_tensor)
        )

        # 7. Kromoss-style K=1 [N, D] standalone table: header detection, default length_comp=0.0, and infotext override
        kromoss_tbl = os.path.join(tmpdir, "artist_embeddings_nolora.safetensors")
        kromoss_weights = torch.randn(len(artists), dim, dtype=torch.float32)
        kromoss_meta = {
            "base_model": "lodestones/Kromoss",
            "method": "embedding_inversion",
            "requires_lora": "False",
            "vocab_json": vocab_json,
        }
        save_file({"weight": kromoss_weights}, kromoss_tbl, metadata=kromoss_meta)

        k_table = mosstard.ENGRAM_CACHE.get_table(kromoss_tbl)
        k_default_path = mosstard.default_length_comp_for_path(kromoss_tbl)
        k_default_tbl = mosstard.default_length_comp(k_table)
        mt_default_path = mosstard.default_length_comp_for_path(standalone_tbl)
        mt_default_bundled = mosstard.default_length_comp_for_path(bundled_ckpt)

        class LongToyMossClip:
            def tokenize(self, text):
                return {"text": text}

            def encode_from_tokens_scheduled(self, tokens):
                t = torch.zeros(1, 128, dim, dtype=torch.bfloat16)
                return [[t, {"attention_mask": torch.ones(1, 128, dtype=torch.long)}]]

        plain_sd_model = types.SimpleNamespace(
            family=moss_family,
            sd_checkpoint_info=types.SimpleNamespace(filename=plain_ckpt, title="moss_image_sft_bf16.safetensors"),
            forge_objects=types.SimpleNamespace(unet=types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=types.SimpleNamespace())), clip=LongToyMossClip(), vae=None),
        )
        p_k_default = types.SimpleNamespace(
            sd_model=plain_sd_model,
            extra_generation_params={},
            recipes={"mosstard": {"source": kromoss_tbl}},
            reference_images=None,
            init_latent=None,
        )
        sched_k_def = native_pipeline.conds(p_k_default, plain_sd_model.forge_objects.clip, "1girl, by wlop", "", 22)
        pos_k_def = prompt_route.flat(sched_k_def[0])

        p_k_custom = types.SimpleNamespace(
            sd_model=plain_sd_model,
            extra_generation_params={},
            recipes={"mosstard": {"source": kromoss_tbl, "length_comp": 0.35}},
            reference_images=None,
            init_latent=None,
        )
        sched_k_cust = native_pipeline.conds(p_k_custom, plain_sd_model.forge_objects.clip, "1girl, by wlop", "", 22)
        pos_k_cust = prompt_route.flat(sched_k_cust[0])

        checks["Kromoss K=1 standalone table defaults length_comp to 0.0 and records MOSS-TARD length comp only when overridden"] = (
            mosstard.has_header_mosstard(kromoss_tbl)
            and k_table.weight.shape == (len(artists), 1, dim)
            and k_table.tokens_per_entry == 1
            and k_default_path == 0.0
            and k_default_tbl == 0.0
            and mt_default_path == 0.45
            and mt_default_bundled == 0.45
            and pos_k_def[0][0].shape == (1, 129, dim)
            and "context_attention_bias" not in pos_k_def[0][1]
            and "MOSS-TARD length comp" not in p_k_default.extra_generation_params
            and pos_k_cust[0][0].shape == (1, 129, dim)
            and "context_attention_bias" in pos_k_cust[0][1]
            and float(pos_k_cust[0][1]["context_attention_bias"][0, 0].item()) > 0.0
            and p_k_custom.extra_generation_params.get("MOSS-TARD length comp") == 0.35
        )

        # 8. Variable per-artist token_counts and single-artist multi-token 2D tables
        var_artists = ["by dairi", "by wlop", "by diives", "by chen bin"]
        var_counts = [1, 3, 2, 2]
        var_vocab = json.dumps({"version": 1, "artists": var_artists, "token_counts": var_counts})
        var_weights = torch.randn(sum(var_counts), dim, dtype=torch.float32)
        var_tbl_path = os.path.join(tmpdir, "kromoss_variable_tokens.safetensors")
        save_file(
            {"weight": var_weights},
            var_tbl_path,
            metadata={"base_model": "lodestones/Kromoss", "vocab_json": var_vocab},
        )
        var_table = mosstard.ENGRAM_CACHE.get_table(var_tbl_path)
        _, var_concat_res = var_table.index.tokenize_prompt_inline("(by wlop:0.75), by dairi")
        var_cond_in = [[torch.zeros(1, 10, dim, dtype=torch.float32), {"attention_mask": torch.ones(1, 10, dtype=torch.long)}]]
        var_cond_out = mosstard.apply_engrams_to_conditioning(var_cond_in, var_table, var_concat_res, mode="concat", strength=1.0, length_comp=0.0)
        var_bias = var_cond_out[0][1]["context_attention_bias"][0]

        blend_err = False
        try:
            mosstard.build_engram_prefix(var_table, var_concat_res, mode="blend", strength=1.0)
        except ValueError:
            blend_err = True

        _, same_k_res = var_table.index.tokenize_prompt_inline("(by diives:0.6), (by chen bin:0.4)")
        same_k_pref, same_k_biases = mosstard.build_engram_prefix(var_table, same_k_res, mode="blend", strength=1.0)

        single_tbl_path = os.path.join(tmpdir, "single_artist_k3.safetensors")
        single_weights = torch.randn(3, dim, dtype=torch.float32)
        save_file(
            {"weight": single_weights},
            single_tbl_path,
            metadata={"base_model": "lodestones/Kromoss", "vocab_json": json.dumps({"version": 1, "artists": ["by wlop"]})},
        )
        single_table = mosstard.ENGRAM_CACHE.get_table(single_tbl_path)

        checks["variable per-artist token_counts and single-artist multi-token 2D tables load, concat, and guard blend cleanly"] = (
            var_table.tokens_per_entry == 0
            and var_table.token_counts == (1, 3, 2, 2)
            and var_table.offsets == (0, 1, 4, 6, 8)
            and mosstard.default_length_comp(var_table) == 0.0
            and mosstard.default_length_comp_for_path(var_tbl_path) == 0.0
            and [r.name for r in var_concat_res] == ["by wlop", "by dairi"]
            and var_cond_out[0][0].shape == (1, 14, dim)
            and torch.allclose(var_cond_out[0][0][0, 0:3], var_weights[1:4])
            and torch.allclose(var_cond_out[0][0][0, 3:4], var_weights[0:1])
            and all(abs(float(var_bias[i].item()) - (-0.5)) < 1e-5 for i in (0, 1, 2))
            and abs(float(var_bias[3].item())) < 1e-6
            and blend_err
            and same_k_pref is not None and same_k_pref.shape == (2, dim)
            and len(same_k_biases) == 2
            and single_table.weight.shape == (1, 3, dim)
            and single_table.tokens_per_entry == 3
        )

        # 9. Generic UI labels, length_comp slider wiring, _apply_mosstard, source switch callback, and paste fields
        import gradio as gr
        from unittest import mock

        family_controls.reset()
        with gr.Blocks(analytics_enabled=False):
            c = family_controls.create(lambda key: f"txt2img_{key}", ("family", "mosstard"))
            family_controls.memo.state = gr.State(None)
            family_controls.bind_controls("txt2img", c, gr.Slider(), gr.Slider(), gr.Dropdown(), gr.Dropdown(), gr.Slider(), gr.Slider(), gr.Textbox())

        p_auto_def = types.SimpleNamespace(recipes=None)
        family_controls._apply_mosstard(
            p_auto_def,
            {"mosstard_source": "Automatic", "mosstard_mix": "concat", "mosstard_strength": 1.0, "mosstard_length_comp": 0.45, "mosstard_extra": ""},
            model=sd_model,
            info=sd_model.sd_checkpoint_info,
        )
        p_auto_lc = types.SimpleNamespace(recipes=None)
        family_controls._apply_mosstard(
            p_auto_lc,
            {"mosstard_source": "Automatic", "mosstard_mix": "concat", "mosstard_strength": 1.0, "mosstard_length_comp": 0.15, "mosstard_extra": ""},
            model=sd_model,
            info=sd_model.sd_checkpoint_info,
        )
        p_ext_lc = types.SimpleNamespace(recipes=None)
        family_controls._apply_mosstard(
            p_ext_lc,
            {"mosstard_source": kromoss_tbl, "mosstard_mix": "concat", "mosstard_strength": 1.0, "mosstard_length_comp": 0.0, "mosstard_extra": ""},
            model=plain_sd_model,
            info=plain_sd_model.sd_checkpoint_info,
        )

        with mock.patch.object(mosstard, "find_engram_tables", return_value={
            "artist_embeddings_nolora.safetensors": kromoss_tbl,
            "MossTard_v1_engrams_only_bf16.safetensors": standalone_tbl,
        }):
            ui_upd_kromoss = mosstard.length_comp_for_source_ui("artist_embeddings_nolora.safetensors")
            ui_upd_mt = mosstard.length_comp_for_source_ui("MossTard_v1_engrams_only_bf16.safetensors")
            ui_upd_off = mosstard.length_comp_for_source_ui("Off")
            lc_paste_fn = next(pf.function for pf in c.paste_fields if pf.component is c.mosstard_length_comp)
            pasted_explicit = lc_paste_fn({"MOSS-TARD": "by wlop", "MOSS-TARD length comp": "0.25"})
            pasted_kromoss_def = lc_paste_fn({"MOSS-TARD": "by wlop", "MOSS-TARD source": "artist_embeddings_nolora.safetensors"})
            pasted_mt_legacy = lc_paste_fn({"MOSS-TARD": "by wlop"})
            pasted_none = lc_paste_fn({"Steps": "20"})

        checks["family_controls exposes generic Artist labels, wires length_comp in inputs/outputs/paste, and syncs defaults per source"] = (
            c.mosstard_source.label == "Artist embeddings"
            and c.mosstard_strength.label == "Artist strength"
            and c.mosstard_length_comp.label == "Length compensation"
            and c.mosstard_search_box.label == "Artist search"
            and c.mosstard_source.elem_id == "txt2img_family_mosstard_source"
            and c.mosstard_strength.elem_id == "txt2img_family_mosstard_strength"
            and c.mosstard_length_comp.elem_id == "txt2img_family_mosstard_length_comp"
            and "mosstard_length_comp" in c.names
            and c.mosstard_length_comp in c.inputs
            and c.mosstard_length_comp in family_controls.outputs()
            and p_auto_def.recipes is None
            and p_auto_lc.recipes == {"mosstard": {"strength": 1.0, "length_comp": 0.15}}
            and p_ext_lc.recipes == {"mosstard": {"source": kromoss_tbl, "strength": 1.0, "length_comp": 0.0}}
            and ui_upd_kromoss.get("value") == 0.0
            and ui_upd_mt.get("value") == 0.45
            and "value" not in ui_upd_off
            and pasted_explicit == 0.25
            and pasted_kromoss_def == 0.0
            and pasted_mt_legacy == 0.45
            and pasted_none is None
        )

    return checks


def main() -> int:
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_mosstard():
    result = subprocess.run(
        [sys.executable, "-I", "-B", __file__],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
