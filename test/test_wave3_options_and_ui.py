import importlib
import json
import os
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def wave3_checks():
    from modules import extensions, initialize_util, modelloader, script_callbacks, scripts, sd_models, shared, shared_options, ui, util
    from modules_forge import args_parser, bootstrap, vae_nan

    checks = {}

    # 1. Startup settings precedence in bootstrap.apply_startup_settings
    def parse_args(cli_flags):
        saved_argv = sys.argv
        try:
            sys.argv = ["test"] + cli_flags
            parsed, _ = args_parser.parser.parse_known_args()
            return parsed
        finally:
            sys.argv = saved_argv

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg_path = os.path.join(tmpdir, "config.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "dynamic_vram": "Enabled",
                    "vram_headroom": 1.5,
                    "fast_features": ["fp8_matrix_mult", "autotune", "diffusion_graphs", "unknown_ignored", "autotune"],
                },
                f,
            )

        args_from_cfg = parse_args([])
        args_from_cfg.ui_settings_file = cfg_path
        bootstrap.apply_startup_settings(args_from_cfg)
        translated = bootstrap.translate(args_from_cfg, False)
        checks["bootstrap apply_startup_settings applies dynamic_vram, vram_headroom, and fast_features (including autotune and diffusion_graphs) from config.json"] = (
            args_from_cfg.enable_dynamic_vram is True
            and args_from_cfg.disable_dynamic_vram is False
            and args_from_cfg.vram_headroom == 1.5
            and any(g == ["--enable-dynamic-vram"] for g in translated)
            and any(g == ["--vram-headroom", "1.5"] for g in translated)
            and any(g == ["--fast", "fp8_matrix_mult", "autotune", "diffusion_graphs"] for g in translated)
        )

        # CLI flags take precedence over config.json
        args_cli = parse_args(["--always-low-vram", "--vram-headroom", "0.5", "--fast", "cublas_ops", "diffusion_graphs"])
        args_cli.ui_settings_file = cfg_path
        bootstrap.apply_startup_settings(args_cli)
        checks["bootstrap apply_startup_settings lets CLI flags override dynamic_vram, vram_headroom, and fast"] = (
            args_cli.always_low_vram is True
            and args_cli.enable_dynamic_vram is False
            and args_cli.disable_dynamic_vram is False
            and args_cli.vram_headroom == 0.5
            and [f.value for f in args_cli.fast] == ["cublas_ops", "diffusion_graphs"]
        )

        args_dg_on = parse_args(["--fast", "cublas_ops", "diffusion_graphs"])
        args_dg_on._cuda_malloc_active = True
        tr_dg_on = bootstrap.translate(args_dg_on, False)
        args_dg_off = parse_args(["--fast", "cublas_ops", "diffusion_graphs"])
        args_dg_off._cuda_malloc_active = False
        tr_dg_off = bootstrap.translate(args_dg_off, False)
        checks["bootstrap translate forwards --cuda-malloc and guards diffusion_graphs when cudaMallocAsync is inactive"] = (
            ["--cuda-malloc"] in tr_dg_on
            and ["--fast", "cublas_ops", "diffusion_graphs"] in tr_dg_on
            and ["--cuda-malloc"] not in tr_dg_off
            and ["--fast", "cublas_ops"] in tr_dg_off
        )

        # Dynamic VRAM Disabled in config.json without CLI flags
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump({"dynamic_vram": "Disabled", "vram_headroom": 0.0, "fast_features": []}, f)
        args_dis = parse_args([])
        args_dis.ui_settings_file = cfg_path
        bootstrap.apply_startup_settings(args_dis)
        checks["bootstrap apply_startup_settings sets disable_dynamic_vram on Disabled and skips non-positive headroom"] = (
            args_dis.disable_dynamic_vram is True
            and args_dis.enable_dynamic_vram is False
            and args_dis.vram_headroom is None
            and args_dis.fast is None
        )

        # Missing or corrupt config.json is safely ignored
        bad_cfg = os.path.join(tmpdir, "bad.json")
        with open(bad_cfg, "w", encoding="utf-8") as f:
            f.write("{not valid json")
        args_bad = parse_args([])
        args_bad.ui_settings_file = bad_cfg
        bootstrap.apply_startup_settings(args_bad)
        args_missing = parse_args([])
        args_missing.ui_settings_file = os.path.join(tmpdir, "missing.json")
        bootstrap.apply_startup_settings(args_missing)
        checks["bootstrap apply_startup_settings safely ignores corrupt or missing config.json"] = (
            args_bad.enable_dynamic_vram is False
            and args_missing.enable_dynamic_vram is False
        )

    # 2. Retired options absent & legacy cleanup
    retired = (
        "use_upscaler_name_as_suffix",
        "hide_ldm_prints",
        "sd_checkpoints_keep_in_cpu",
        "enable_batch_seeds",
        "cond_stage_model_device_compatibility_check",
        "batch_cond_uncond",
        "interrogate_keep_models_in_memory",
        "live_preview_content",
        "ddim_discretize",
        "dpm_fast_s_noise",
        "dpm_adaptive_s_noise",
        "print_hypernet_extra",
        "sd_unet",
        "sd_hypernetwork",
    )
    opts_map = shared_options.options_templates
    checks["shared_options removes all retired dead and hypernetwork options"] = all(
        k not in opts_map for k in retired
    )
    checks["shared.batch_cond_uncond removed and util.ldm_print is a safe callable"] = (
        not hasattr(shared, "batch_cond_uncond") and util.ldm_print("ignored") is None
    )

    # 3. Categories, section organization, and HTML fix
    cats = shared_options.categories.mapping
    checks["categories renamed to Saving media and Models & Sampling"] = (
        cats["saving"].label == "Saving media" and cats["sd"].label == "Models & Sampling"
    )
    section_labels = {
        k: v.section[1]
        for k, v in opts_map.items()
        if getattr(v, "section", None) is not None
    }
    checks["sections reorganize Diffusion models, Classic SD1/SD2/SDXL, Compatibility, and dit_checkpoints"] = (
        section_labels.get("sd_model_checkpoint") == "Diffusion models"
        and section_labels.get("dit_checkpoints") == "Diffusion models"
        and section_labels.get("sdxl_crop_top") == "Classic SD1 / SD2 / SDXL"
        and section_labels.get("epsilon_scaling_enabled") == "Classic SD1 / SD2 / SDXL"
        and section_labels.get("token_merging_ratio") == "Classic SD1 / SD2 / SDXL"
        and section_labels.get("sd_vae_encode_method") == "Classic SD1 / SD2 / SDXL"
        and section_labels.get("auto_backcompat") == "Compatibility (Classic SD1 / SD2 / SDXL)"
        and opts_map["outdir_txt2img_samples"].label == "Output directory for txt2img / txt2media images"
        and "DPM++ 2M DY CFG++" in shared_options.REFORGE_SAMPLER_PARAM_GROUPS
        and "reforge_sampler_params_selector" in opts_map
    )

    # 4. New options & restricted_opts
    expected_new = (
        "outdir_video_samples",
        "outdir_audio_samples",
        "video_codec",
        "video_crf",
        "audio_format",
        "media_save_preview_png",
        "sd_text_encoder_dtype",
        "sd_vae_dtype",
        "dynamic_vram",
        "vram_headroom",
        "fast_features",
        "no_hashing",
        "skip_load_model_at_start",
        "family_auto_apply_defaults",
        "video_upscaler_default",
    )
    checks["new options registered with expected defaults and restricted_opts"] = (
        all(k in opts_map for k in expected_new)
        and "fp8_e4m3fn_fast" in opts_map["sd_unet_dtype"].component_args["choices"]
        and opts_map["video_codec"].default == "h264"
        and opts_map["video_crf"].default == 18
        and opts_map["audio_format"].default == "flac"
        and opts_map["media_save_preview_png"].default is True
        and opts_map["sd_text_encoder_dtype"].default == "Automatic"
        and opts_map["sd_vae_dtype"].default == "Automatic"
        and opts_map["dynamic_vram"].default == "Automatic"
        and opts_map["vram_headroom"].default == 0.0
        and opts_map["fast_features"].default == []
        and opts_map["no_hashing"].default is False
        and opts_map["skip_load_model_at_start"].default is False
        and opts_map["family_auto_apply_defaults"].default is False
        and opts_map["video_upscaler_default"].default == "None"
        and "outdir_video_samples" in shared_options.restricted_opts
        and "outdir_audio_samples" in shared_options.restricted_opts
    )

    # 5. initialize_util onchange wiring
    registered = []
    with mock.patch.object(vae_nan, "sync_disable_mmap") as sync_mmap, \
         mock.patch.object(vae_nan, "sync_upcast_attn") as sync_upcast, \
         mock.patch.object(shared.opts, "onchange", side_effect=lambda key, fn, call=True: registered.append((key, fn, call))):
        initialize_util.configure_opts_onchange()
    keys_reg = {k for k, _, _ in registered}
    checks["configure_opts_onchange syncs startup flags and registers new option callbacks"] = (
        sync_mmap.called
        and sync_upcast.called
        and {
            "sd_text_encoder_dtype",
            "sd_vae_dtype",
            "disable_mmap_load_safetensors",
            "upcast_attn",
        }.issubset(keys_reg)
    )

    # 6. sampling_info_html indicator & ui.create_ui() compilation
    with mock.patch.object(sd_models.model_data, "sd_model", None):
        none_res = ui.sampling_info_html()
    with mock.patch.object(sd_models.model_data, "sd_model", types.SimpleNamespace(sampling_info={"prediction": "eps", "ztsnr": False, "shift": None, "source": "model_type", "advanced_needed": False})):
        eps_res = ui.sampling_info_html()
    with mock.patch.object(sd_models.model_data, "sd_model", types.SimpleNamespace(sampling_info={"prediction": "v", "ztsnr": True, "shift": 2.5, "source": "<meta>", "advanced_needed": True})):
        vpred_res = ui.sampling_info_html()
    with mock.patch.object(sd_models.model_data, "sd_model", types.SimpleNamespace(sampling_info={"prediction": "flow", "ztsnr": False, "shift": 3.0, "source": "metadata", "advanced_needed": True})):
        flow_res = ui.sampling_info_html()

    checks["sampling_info_html hides eps/None and renders escaped badge for v-prediction, ztsnr, and Flow"] = (
        none_res.get("visible") is False
        and eps_res.get("visible") is False
        and vpred_res.get("visible") is True
        and "v-prediction" in vpred_res.get("value", "")
        and "Zero Terminal SNR" in vpred_res.get("value", "")
        and "&lt;meta&gt;" in vpred_res.get("value", "")
        and "shift 2.5" in vpred_res.get("value", "")
        and flow_res.get("visible") is True
        and "Flow" in flow_res.get("value", "")
        and "shift 3" in flow_res.get("value", "")
    )

    modelloader.load_upscalers()
    extensions.list_extensions()
    scripts.load_scripts()
    script_callbacks.ui_settings_callback()
    with mock.patch.object(sd_models.model_data, "sd_model", None):
        demo = ui.create_ui()
    config = demo.get_config_file()
    comp_ids = {c["id"] for c in config.get("components", [])}
    missing_deps = [
        cid
        for dep in config.get("dependencies", [])
        for cid in dep.get("inputs", []) + dep.get("outputs", [])
        if cid not in comp_ids
    ]
    has_elem = any(getattr(b, "elem_id", None) == "sd_model_sampling_info" for b in demo.blocks.values())
    has_extra_opts = (
        "extra_options_video" in shared.opts.data_labels
        and "extra_options_audio" in shared.opts.data_labels
    )
    checks["real ui.create_ui() builds #sd_model_sampling_info cleanly with zero missing dependency IDs and extension options"] = (
        has_elem and has_extra_opts and missing_deps == []
    )

    return checks


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = wave3_checks()
    failed = [name for name, passed in checks.items() if not passed]
    for name, passed in checks.items():
        print(f"{'ok  ' if passed else 'FAIL'} {name}")
    assert not failed, failed
    print("OK")


if __name__ == "__main__":
    main()
