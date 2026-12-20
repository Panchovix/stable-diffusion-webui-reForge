import importlib
import json
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def write_st(path, tensors):
    import safetensors.torch

    os.makedirs(os.path.dirname(path), exist_ok=True)
    safetensors.torch.save_file(tensors, path)


def write_preview(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"RIFF\x1a\x00\x00\x00WEBPVP8L\x0d\x00\x00\x00\x2f\x00\x00\x00\x10\x07\x10\x11\x11\x88\x88\xfe\x07\x00")


def cli_multi_dir_checks(data):
    cmd_script = """
import json, os, sys
ROOT = sys.argv[1]
sys.path.insert(0, ROOT)
sys.argv = [
    os.path.join(ROOT, 'launch.py'),
    '--data-dir', sys.argv[2],
    '--ckpt-dir', os.path.join(sys.argv[2], 'ck1'), os.path.join(sys.argv[2], 'ck2'),
    '--ckpt-dir', os.path.join(sys.argv[2], 'ck3'),
    '--vae-dir', os.path.join(sys.argv[2], 'v1'), '--vae-dir', os.path.join(sys.argv[2], 'v2'),
    '--lora-dir', os.path.join(sys.argv[2], 'l1'), os.path.join(sys.argv[2], 'l2'),
]
from modules import shared_cmd_options, model_dirs
print(json.dumps({
    'ckpt_dir': shared_cmd_options.cmd_opts.ckpt_dir,
    'ckpt_dirs': shared_cmd_options.cmd_opts.ckpt_dirs,
    'vae_dir': shared_cmd_options.cmd_opts.vae_dir,
    'vae_dirs': shared_cmd_options.cmd_opts.vae_dirs,
    'lora_dir': shared_cmd_options.cmd_opts.lora_dir,
    'lora_dirs': shared_cmd_options.cmd_opts.lora_dirs,
    'cmd_ckpts': model_dirs.cmd_dir_list('ckpt_dir', cmd_opts=shared_cmd_options.cmd_opts),
}))
"""
    res = subprocess.run(
        [sys.executable, "-I", "-B", "-c", cmd_script, ROOT, data],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    info = json.loads(res.stdout.strip().splitlines()[-1])
    return (
        isinstance(info["ckpt_dir"], str)
        and info["ckpt_dir"] == os.path.join(data, "ck1")
        and info["ckpt_dirs"] == [os.path.join(data, "ck1"), os.path.join(data, "ck2"), os.path.join(data, "ck3")]
        and isinstance(info["vae_dir"], str)
        and info["vae_dir"] == os.path.join(data, "v1")
        and info["vae_dirs"] == [os.path.join(data, "v1"), os.path.join(data, "v2")]
        and isinstance(info["lora_dir"], str)
        and info["lora_dir"] == os.path.join(data, "l1")
        and info["lora_dirs"] == [os.path.join(data, "l1"), os.path.join(data, "l2")]
        and info["cmd_ckpts"] == info["ckpt_dirs"]
    )


def run_all_checks(data):
    import torch
    import gradio as gr
    from modules import (
        infotext_utils,
        initialize_util,
        model_dirs,
        paths,
        sd_models,
        sd_text_encoder,
        sd_vae,
        shared,
        shared_items,
        ui,
        ui_components,
        ui_extra_networks,
        ui_settings,
    )
    from modules.ui_extra_networks_checkpoints import ExtraNetworksPageCheckpoints
    from modules_forge import family_ui, model_index, role_loader, user_presets
    import networks as lora_networks
    import ui_extra_networks_lora

    checks = {}

    # 1. CLI multi-path & helper edge cases
    checks["CLI parses multiple --ckpt-dir, --vae-dir, and --lora-dir while keeping single-str primary"] = cli_multi_dir_checks(data)

    sibling_a = os.path.join(data, "models_base")
    sibling_b = os.path.join(data, "models_base_hdd")
    os.makedirs(sibling_a, exist_ok=True)
    os.makedirs(sibling_b, exist_ok=True)
    parsed = model_dirs.parse_extra_dirs(f'\r\n  # comment\n"{sibling_a}"\n\'{sibling_b}\'\n{sibling_a}\n')
    rel_b = model_dirs.relpath_from_roots(os.path.join(sibling_b, "sub", "m.safetensors"), [sibling_a, sibling_b])
    checks["parse_extra_dirs handles quotes/comments/CRLF/dedup and relpath_from_roots avoids prefix collision"] = (
        parsed == [sibling_a, sibling_b] and rel_b == os.path.join("sub", "m.safetensors")
    )

    # 2. Settings extra_dirs restricted_opts & offline dir safety
    extra_keys = (
        "extra_ckpt_dirs",
        "extra_diffusion_models_dirs",
        "extra_text_encoders_dirs",
        "extra_vae_dirs",
        "extra_lora_dirs",
        "extra_model_patches_dirs",
        "extra_clip_vision_dirs",
        "extra_audio_encoders_dirs",
        "extra_latent_upscale_dirs",
        "extra_geometry_estimation_dirs",
        "extra_detection_dirs",
        "extra_background_removal_dirs",
    )
    checks["all 12 extra dir settings exist in opts and restricted_opts"] = (
        all(k in shared.opts.data_labels for k in extra_keys)
        and all(k in shared.restricted_opts for k in extra_keys)
    )

    with mock.patch.object(shared.cmd_opts, "hide_ui_dir_config", True):
        blocked_set = [shared.opts.set(k, sibling_a) for k in extra_keys]
    checks["hide_ui_dir_config prevents changing extra dir settings"] = blocked_set == [False] * len(extra_keys)

    role_opt_pairs = (
        ("model_patch", "extra_model_patches_dirs"),
        ("clip_vision", "extra_clip_vision_dirs"),
        ("audio_encoder", "extra_audio_encoders_dirs"),
        ("upscaler", "extra_latent_upscale_dirs"),
        ("geometry_estimation", "extra_geometry_estimation_dirs"),
        ("detection", "extra_detection_dirs"),
        ("background_removal", "extra_background_removal_dirs"),
    )
    role_dirs_ok = True
    for role, opt_key in role_opt_pairs:
        role_dir = os.path.join(data, f"extra_{role}")
        os.makedirs(role_dir, exist_ok=True)
        with mock.patch.dict(shared.opts.data, {opt_key: role_dir}):
            if os.path.realpath(role_dir) not in [os.path.realpath(p) for p in model_dirs.extra_dirs_for_role(role)]:
                role_dirs_ok = False
    checks["extra_dirs_for_role resolves configured directories for all 7 auxiliary roles"] = role_dirs_ok

    hdd_root = os.path.join(data, "hdd_models_root")
    hdd_diff = os.path.join(hdd_root, "diffusion_models")
    hdd_drama = os.path.join(hdd_root, "drama3")
    hdd_custom = os.path.join(data, "custom_drama_weights")
    for d in (hdd_diff, hdd_drama, hdd_custom):
        os.makedirs(d, exist_ok=True)
    with mock.patch.dict(shared.opts.data, {"extra_diffusion_models_dirs": hdd_diff, "drama3_extra_model_dirs": hdd_custom}):
        roots_found = [os.path.realpath(p) for p in model_dirs.extra_model_roots()]
        ext_dirs_found = [os.path.realpath(p) for p in model_dirs.extension_model_dirs("drama3", "diffusion_models", extra_opt="drama3_extra_model_dirs", roles=("diffusion_model",))]
    checks["extra_model_roots and extension_model_dirs discover sibling extension folders and custom dirs"] = (
        os.path.realpath(hdd_root) in roots_found
        and os.path.realpath(hdd_custom) in ext_dirs_found
        and os.path.realpath(hdd_drama) in ext_dirs_found
        and os.path.realpath(hdd_diff) in ext_dirs_found
    )

    # 3. Multi-root discovery for Checkpoints, VAE, LoRA, TE + collisions + previews + missing dir safety
    disk1 = os.path.join(data, "disk1")
    disk2 = os.path.join(data, "disk2")
    unmounted = os.path.join(data, "not_mounted_hdd", "lora")

    ckpt1 = os.path.join(disk1, "ckpts", "Nested", "one.safetensors")
    ckpt2 = os.path.join(disk2, "ckpts_hdd", "two.safetensors")
    dup_ckpt1 = os.path.join(disk1, "ckpts", "shared_model.safetensors")
    dup_ckpt2 = os.path.join(disk2, "ckpts_hdd", "shared_model.safetensors")
    for p in (ckpt1, ckpt2, dup_ckpt1, dup_ckpt2):
        write_st(p, {"model.diffusion_model.input_blocks.0.0.weight": torch.zeros((2, 2))})
    ckpt1_prev = os.path.splitext(ckpt1)[0] + ".preview.webp"
    ckpt2_prev = os.path.splitext(ckpt2)[0] + ".preview.webp"
    write_preview(ckpt1_prev)
    write_preview(ckpt2_prev)

    vae1 = os.path.join(disk1, "vaes", "vae_disk1.safetensors")
    vae2 = os.path.join(disk2, "vaes_hdd", "vae_disk2.safetensors")
    vae_near = os.path.join(disk2, "ckpts_hdd", "inline.vae.safetensors")
    for p in (vae1, vae2, vae_near):
        write_st(p, {"decoder.conv_in.weight": torch.zeros((4, 4, 3, 3))})

    lora1 = os.path.join(disk1, "loras", "lora_disk1.safetensors")
    lora2 = os.path.join(disk2, "loras_hdd", "lora_disk2.safetensors")
    dup_lora1 = os.path.join(disk1, "loras", "common_lora.safetensors")
    dup_lora2 = os.path.join(disk2, "loras_hdd", "common_lora.safetensors")
    for p in (lora1, lora2, dup_lora1, dup_lora2):
        write_st(p, {"lora_unet_down_blocks_0.lora_up.weight": torch.zeros((2, 2))})
    lora1_prev = os.path.splitext(lora1)[0] + ".preview.webp"
    lora2_prev = os.path.splitext(lora2)[0] + ".preview.webp"
    write_preview(lora1_prev)
    write_preview(lora2_prev)

    te1_clip_l = os.path.join(disk1, "tes", "clip_l.safetensors")
    te2_clip_g = os.path.join(disk2, "tes_hdd", "clip_g.safetensors")
    te2_t5_a = os.path.join(disk2, "tes_hdd", "t5xxl_fp8.safetensors")
    te2_t5_b = os.path.join(disk2, "tes_hdd", "t5xxl_fp16.safetensors")
    te2_llama = os.path.join(disk2, "tes_hdd", "llama3_8b.safetensors")
    te2_qwen = os.path.join(disk2, "tes_hdd", "qwen3_4b.safetensors")
    write_st(te1_clip_l, {"text_model.encoder.layers.0.mlp.fc1.weight": torch.zeros((4, 4))})
    write_st(te2_clip_g, {"text_model.encoder.layers.30.mlp.fc1.weight": torch.zeros((4, 4))})
    write_st(te2_t5_a, {"encoder.block.23.layer.1.DenseReluDense.wi_1.weight": torch.zeros((10240, 1))})
    write_st(te2_t5_b, {"encoder.block.23.layer.1.DenseReluDense.wi_1.weight": torch.zeros((10240, 1))})
    write_st(te2_llama, {"model.layers.0.post_attention_layernorm.weight": torch.zeros((4096,))})
    write_st(te2_qwen, {
        "model.layers.0.post_attention_layernorm.weight": torch.zeros((2560,)),
        "model.layers.0.self_attn.q_norm.weight": torch.zeros((128,)),
    })

    # Discovery must use file roles even when the two roots contain mixed models.
    write_st(os.path.join(disk1, "ckpts", "inline_clip.safetensors"), {
        "text_model.encoder.layers.0.mlp.fc1.weight": torch.zeros((4, 4)),
    })
    mixed = os.path.join(disk1, "tes", "mixed")
    write_st(os.path.join(mixed, "clip.safetensors"), {
        "text_model.encoder.layers.0.mlp.fc1.weight": torch.zeros((4, 4)),
    })
    write_st(os.path.join(mixed, "aio.safetensors"), {
        "model.t_embedder1.mlp.0.weight": torch.zeros((4, 4)),
        "model.x_embedder.proj1.weight": torch.zeros((4, 4)),
        "model.language_model.embed_tokens.weight": torch.zeros((4, 4)),
    })
    write_st(os.path.join(disk1, "tes", "dit.safetensors"), {
        "content_mode_blocks.image.0.attn_out.weight": torch.zeros((256, 256)),
        "single_stream_modulations.txt.lin.weight": torch.zeros((4, 256)),
        "txt_mode_blocks.0.attn_out.weight": torch.zeros((4, 4)),
        "single_blocks.0.qkv.weight": torch.zeros((4, 4)),
    })
    write_st(os.path.join(disk1, "tes", "custom.safetensors"), {"custom.weight": torch.zeros(1)})
    for filename in ("legacy.bin", "legacy_ckpt.ckpt"):
        with open(os.path.join(disk1, "tes", filename), "wb") as f:
            f.write(b"legacy")

    # Also test a folder bundle alongside loose files
    bundle_dir = os.path.join(disk1, "tes", "sd3_bundle")
    write_st(os.path.join(bundle_dir, "01_l.safetensors"), {"text_model.encoder.layers.0.mlp.fc1.weight": torch.zeros((4, 4))})
    write_st(os.path.join(bundle_dir, "02_g.safetensors"), {"text_model.encoder.layers.30.mlp.fc1.weight": torch.zeros((4, 4))})
    write_st(os.path.join(bundle_dir, "03_t5.safetensors"), {"encoder.block.23.layer.1.DenseReluDense.wi_1.weight": torch.zeros((10240, 1))})

    def fetched(fn, *args):
        try:
            return type(fn(*args)).__name__
        except Exception as e:
            return type(e).__name__

    ckpt_page = ExtraNetworksPageCheckpoints()
    lora_page = ui_extra_networks_lora.ExtraNetworksPageLora()
    ui_extra_networks.register_page(ckpt_page)
    ui_extra_networks.register_page(lora_page)

    with mock.patch.dict(shared.opts.data, {
        "extra_ckpt_dirs": f"{os.path.join(disk1, 'ckpts')}\n{os.path.join(disk2, 'ckpts_hdd')}\n{unmounted}",
        "extra_vae_dirs": f"{os.path.join(disk1, 'vaes')}\n{os.path.join(disk2, 'vaes_hdd')}\n{unmounted}",
        "extra_lora_dirs": f"{os.path.join(disk1, 'loras')}\n{os.path.join(disk2, 'loras_hdd')}\n{unmounted}",
        "extra_text_encoders_dirs": f"{os.path.join(disk1, 'tes')}\n{os.path.join(disk2, 'tes_hdd')}\n{unmounted}",
    }):
        sd_models.list_models()
        sd_vae.refresh_vae_list()
        # Change one indexed header. Unchanged files must reuse the checkpoint scan.
        changed = os.path.join(disk1, "ckpts", "inline_clip.safetensors")
        write_st(changed, {"text_model.encoder.layers.0.mlp.fc1.weight": torch.zeros((8, 8))})
        with mock.patch.object(model_index, "scan", return_value={"role": "unknown", "error": "OSError: stale handle"}):
            sd_text_encoder.list_text_encoders()
            readable = [option.label for option in sd_text_encoder.text_encoder_options]
            checks["a failed header read omits only that file from the TE catalog"] = (
                "TE: inline_clip" not in readable and "TE: mixed/clip" in readable
            )
        with mock.patch.object(model_index, "scan", wraps=model_index.scan) as scan, \
                mock.patch.object(model_index, "index", side_effect=AssertionError("do not walk model roots twice")):
            sd_text_encoder.list_text_encoders()
        checks["TE discovery reads only changed headers from previously indexed roots"] = (
            scan.call_args_list == [mock.call(changed)]
        )
        lora_networks.list_available_networks()
        ui_extra_networks.refresh_allowed_dirs()

        ckpt_files = {os.path.realpath(v.filename) for v in sd_models.checkpoints_list.values()}
        checks["multi-path checkpoints register all roots, handle name collisions, and ignore unmounted dir"] = (
            {os.path.realpath(p) for p in (ckpt1, ckpt2, dup_ckpt1, dup_ckpt2)} <= ckpt_files
            and len([v for v in sd_models.checkpoints_list.values() if os.path.basename(v.filename) == "shared_model.safetensors"]) == 2
            and not os.path.exists(unmounted)
        )
        checks["multi-path VAEs include extra_vae_dirs and inline VAEs in extra_ckpt_dirs"] = (
            {"vae_disk1.safetensors", "vae_disk2.safetensors", "inline.vae.safetensors"} <= set(sd_vae.vae_dict.keys())
        )
        lora_files = {os.path.realpath(v.filename) for v in lora_networks.available_networks.values()}
        checks["multi-path LoRAs find both roots, preserve colliding filenames, and do not makedirs unmounted path"] = (
            {os.path.realpath(p) for p in (lora1, lora2, dup_lora1, dup_lora2)} <= lora_files
            and not os.path.exists(unmounted)
        )
        checks["Extra Networks preview fetch_file serves previews from all multi-root checkpoint & LoRA dirs"] = (
            fetched(ui_extra_networks.fetch_file, ckpt1_prev) == "FileResponse"
            and fetched(ui_extra_networks.fetch_file, ckpt2_prev) == "FileResponse"
            and fetched(ui_extra_networks.fetch_file, lora1_prev) == "FileResponse"
            and fetched(ui_extra_networks.fetch_file, lora2_prev) == "FileResponse"
        )

        def te_choices():
            return shared.opts.data_labels["sd_text_encoder"].component_args()["choices"]

        switch = "sd_text_encoder_show_checkpoints"
        encoders = {"TE: inline_clip", "TE: mixed/clip", "TE: legacy", "TE: custom", "TE: sd3_bundle (L+G+T5)"}
        checkpoints = {"TE: Nested/one", "TE: two", "TE: mixed/aio", "TE: mixed (L+G)", "TE: legacy_ckpt"}
        unrelated = {"TE: inline.vae", "TE: dit"}
        with mock.patch.object(model_index, "index", side_effect=AssertionError("choices must not rescan roots")), \
                mock.patch.object(model_index, "scan", side_effect=AssertionError("choices must not read model headers")):
            for family in (None, types.SimpleNamespace(clip_type="FLUX")):
                with mock.patch.object(family_ui, "loaded_family", return_value=family):
                    choices = te_choices()
                    with mock.patch.dict(shared.opts.data, {switch: True}):
                        expanded = te_choices()
                    checks[f"TE dropdown filters checkpoints and non-TE files by role with family {family}"] = (
                        shared.opts.data_labels[switch].default is False
                        and choices[0] == "Automatic" and choices[-1] == "None"
                        and encoders <= set(choices)
                        and not (checkpoints | unrelated).intersection(choices)
                        and encoders | checkpoints <= set(expanded)
                        and not unrelated.intersection(expanded)
                    )
            selected = "TE: two + TE: mixed/aio"
            with mock.patch.dict(shared.opts.data, {"sd_text_encoder": selected}):
                kept = te_choices()
                checks["hidden checkpoint labels still resolve for saved pairs, API and presets"] = (
                    kept.count("TE: two") == kept.count("TE: mixed/aio") == 1
                    and "TE: Nested/one" not in kept
                    and sd_text_encoder.get_text_encoder_option("TE: two").te_info.filename == ckpt2
                    and user_presets.resolve_text_encoder({"text_encoders": ["two", "aio"]}) == selected
                )

        # 4. Loose multi-TE combinations (2, 3, 4 files + reverse order + infotext + preset)
        opt_2 = sd_text_encoder.get_text_encoder_option("TE: clip_l + TE: t5xxl_fp8")
        opt_3 = sd_text_encoder.get_text_encoder_option("TE: clip_l + TE: clip_g + TE: t5xxl_fp8")
        opt_4 = sd_text_encoder.get_text_encoder_option("TE: clip_l + TE: clip_g + TE: t5xxl_fp8 + TE: llama3_8b")
        parsed_3 = infotext_utils.parse_generation_parameters(
            "a cat\nSteps: 10, Sampler: Euler, CFG scale: 5, Seed: 1, Size: 512x512, "
            "Text encoder: clip_l.safetensors+clip_g.safetensors+t5xxl_fp8.safetensors",
            skip_fields=[],
        )
        parsed_4 = infotext_utils.parse_generation_parameters(
            "a cat\nSteps: 10, Sampler: Euler, CFG scale: 5, Seed: 1, Size: 512x512, "
            "Text encoder: clip_l.safetensors+clip_g.safetensors+t5xxl_fp8.safetensors+llama3_8b.safetensors",
            skip_fields=[],
        )
        resolved_preset_3 = user_presets.resolve_text_encoder({"text_encoders": ["clip_l", "clip_g", "t5xxl_fp8"]})
        checks["2/3/4 loose TEs resolve across extra TE roots + infotext + presets"] = (
            opt_2 is not None and opt_2.te_info.filenames == [te1_clip_l, te2_t5_a]
            and opt_3 is not None and opt_3.te_info.filenames == [te1_clip_l, te2_clip_g, te2_t5_a]
            and opt_4 is not None and opt_4.te_info.filenames == [te1_clip_l, te2_clip_g, te2_t5_a, te2_llama]
            and parsed_3.get("Text encoder") == "TE: clip_l + TE: clip_g + TE: t5xxl_fp8"
            and parsed_4.get("Text encoder") == "TE: clip_l + TE: clip_g + TE: t5xxl_fp8 + TE: llama3_8b"
            and resolved_preset_3 == "TE: clip_l + TE: clip_g + TE: t5xxl_fp8"
        )

        # 5. UI codec (sentinels, folder bundles, smart same-type slot swap)
        bundle_label = "TE: sd3_bundle (L+G+T5)"
        checks["to_ui_value and from_ui_value handle sentinels, bundles, empty, and 1-click same-architecture replacement"] = (
            sd_text_encoder.to_ui_value("Automatic") == ["Automatic"]
            and sd_text_encoder.to_ui_value("TE: clip_l + TE: t5xxl_fp8") == ["TE: clip_l", "TE: t5xxl_fp8"]
            and sd_text_encoder.to_ui_value(bundle_label) == [bundle_label]
            and sd_text_encoder.from_ui_value([], previous="TE: clip_l") == "Automatic"
            and sd_text_encoder.from_ui_value(["Automatic", "TE: clip_l"], previous="Automatic") == "TE: clip_l"
            and sd_text_encoder.from_ui_value(["TE: clip_l", "Automatic"], previous="TE: clip_l") == "Automatic"
            and sd_text_encoder.from_ui_value(["TE: clip_l", bundle_label], previous="TE: clip_l") == bundle_label
            and sd_text_encoder.from_ui_value([bundle_label, "TE: clip_l"], previous=bundle_label) == "TE: clip_l"
            and sd_text_encoder.from_ui_value(
                ["TE: clip_l", "TE: t5xxl_fp8", "TE: t5xxl_fp16"],
                previous="TE: clip_l + TE: t5xxl_fp8",
            ) == "TE: clip_l + TE: t5xxl_fp16"
        )

        # 6. family_ui.text_encoder_items & role_loader order independence & deferral
        flux_fam = types.SimpleNamespace(name="Flux", label="Flux", clip_type="FLUX", roles={})
        klein_fam = types.SimpleNamespace(name="Flux3", label="Flux.3", clip_type="FLUX", roles={"text_encoder": "qwen3_4b"})
        sd3_fam = types.SimpleNamespace(name="SD3", label="SD3", clip_type="SD3", roles={})
        ckpt_dummy = types.SimpleNamespace(filename=ckpt1, model_name="one")

        saved_opt = sd_text_encoder.current_text_encoder_option
        try:
            sd_text_encoder.current_text_encoder_option = opt_2
            with mock.patch.object(family_ui, "loaded_family", return_value=flux_fam):
                flux_items = family_ui.text_encoder_items()
            with mock.patch.object(family_ui, "loaded_family", return_value=sd3_fam):
                sd3_items = family_ui.text_encoder_items()
            qwen_opt = sd_text_encoder.get_text_encoder_option("TE: qwen3_4b")
            sd_text_encoder.current_text_encoder_option = qwen_opt
            with mock.patch.object(family_ui, "loaded_family", return_value=klein_fam):
                klein_items = family_ui.text_encoder_items()
        finally:
            sd_text_encoder.current_text_encoder_option = saved_opt

        checks["family_ui keeps text_encoder_items unrestricted across all discovered TEs and bundles"] = (
            flux_items is not None
            and "TE: clip_l" in flux_items
            and "TE: t5xxl_fp8" in flux_items
            and "TE: qwen3_4b" in flux_items
            and sd3_items is not None
            and bundle_label in sd3_items
            and "TE: clip_g" in sd3_items
            and klein_items is not None
            and "TE: qwen3_4b" in klein_items
            and "TE: t5xxl_fp8" in klein_items
        )

        with mock.patch.dict(shared.opts.data, {"sd_text_encoder": "TE: t5xxl_fp8 + TE: clip_l"}):
            chosen_rev = role_loader.text_encoder_option(flux_fam, ckpt_dummy, fallback=False)
        checks["role_loader accepts reverse-ordered loose Flux TE combination"] = (
            chosen_rev is not None and chosen_rev.te_info.filenames == [te2_t5_a, te1_clip_l]
        )

        # Deferral checks
        with mock.patch.object(sd_models.model_data, "sd_model", types.SimpleNamespace(family=flux_fam, is_sdxl=False)), \
                mock.patch.object(sd_models, "reload_model_weights") as reload_mock:
            with mock.patch.dict(shared.opts.data, {"sd_text_encoder": "TE: clip_l"}):
                incomplete_one = role_loader.is_incomplete_multi_te_selection(sd_models.model_data.sd_model)
                initialize_util.reload_model_for_text_encoder_change()
            with mock.patch.dict(shared.opts.data, {"sd_text_encoder": "TE: clip_l + TE: t5xxl_fp8"}):
                incomplete_two = role_loader.is_incomplete_multi_te_selection(sd_models.model_data.sd_model)
                initialize_util.reload_model_for_text_encoder_change()
        checks["reload_model_for_text_encoder_change defers single loose CLIP on Flux and reloads once 2nd TE added"] = (
            incomplete_one is True and incomplete_two is False and reload_mock.call_count == 1
        )

        # 7. Real ui.create_ui() + run_settings_single roundtrip with DropdownMulti
        from modules import extensions, modelloader, scripts
        modelloader.load_upscalers()
        extensions.list_extensions()
        scripts.load_scripts()
        with mock.patch.dict(shared.opts.data, {
            "sd_model_checkpoint": "one.safetensors",
            "sd_text_encoder": "Automatic",
            "sd_vae": "Automatic",
            "quicksettings_list": ["sd_model_checkpoint", "sd_vae", "sd_text_encoder"],
            "hidden_tabs": [],
        }):
            demo = ui.create_ui()
            cfg = demo.get_config_file()
            comp_ids = {c["id"] for c in cfg["components"]}
            missing = [
                cid for dep in cfg["dependencies"]
                for cid in dep.get("inputs", []) + dep.get("outputs", [])
                if cid not in comp_ids
            ]
            te_comp = shared.settings_components.get("sd_text_encoder")
            with mock.patch.object(shared.opts, "save"):
                upd1, _ = ui_settings.UiSettings().run_settings_single(["Automatic", "TE: clip_l"], key="sd_text_encoder")
                after1 = shared.opts.sd_text_encoder
                upd2, _ = ui_settings.UiSettings().run_settings_single(["TE: clip_l", "TE: t5xxl_fp8"], key="sd_text_encoder")
                after2 = shared.opts.sd_text_encoder
        checks["ui.create_ui compiles with DropdownMulti TE in quicksettings and run_settings_single converts list <-> str"] = (
            missing == []
            and isinstance(te_comp, ui_components.DropdownMulti)
            and te_comp.value == ["Automatic"]
            and after1 == "TE: clip_l"
            and upd1.get("value") == ["TE: clip_l"]
            and after2 == "TE: clip_l + TE: t5xxl_fp8"
            and upd2 == gr.skip()
        )

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        ext_lora = os.path.join(ROOT, "extensions-builtin", "Lora")
        if ext_lora not in sys.path:
            sys.path.insert(0, ext_lora)
        checks = run_all_checks(data)
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_multi_paths_and_te_multiselect():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
