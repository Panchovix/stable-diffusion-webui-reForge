import importlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

import gradio as gr
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTHON = sys.executable


def _run_module_probe(code: str, extra_args=None) -> str:
    cmd = [PYTHON, "-I", "-B", "-c", code, *(extra_args or [])]
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    return proc.stdout.strip()


def check_controlnet_shared_preprocessor_dir(checks):
    with tempfile.TemporaryDirectory() as tmpdir:
        data_dir = os.path.join(tmpdir, "data")
        os.makedirs(data_dir, exist_ok=True)
        cli_dir = os.path.join(tmpdir, "cli_pre")
        json_dir = os.path.join(tmpdir, "json_pre")
        custom_cfg_dir = os.path.join(tmpdir, "custom_cfg_pre")
        custom_cfg_path = os.path.join(tmpdir, "custom_settings.json")

        with open(os.path.join(data_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"control_net_modules_path": json_dir}, f)

        with open(custom_cfg_path, "w", encoding="utf-8") as f:
            json.dump({"control_net_modules_path": custom_cfg_dir}, f)

        probe = (
            "import sys; sys.path.insert(0, %r); "
            "from modules_forge import shared; print(shared.preprocessor_dir)" % ROOT
        )

        # 1. Default config.json in --data-dir overrides --controlnet-preprocessor-models-dir
        out_default_cfg = _run_module_probe(
            probe,
            ["--data-dir", data_dir, "--controlnet-preprocessor-models-dir", cli_dir],
        )

        # 2. --ui-settings-file overrides --data-dir/config.json and --controlnet-preprocessor-models-dir
        out_custom_cfg = _run_module_probe(
            probe,
            [
                "--data-dir", data_dir,
                "--ui-settings-file", custom_cfg_path,
                "--controlnet-preprocessor-models-dir", cli_dir,
            ],
        )

        # 3. Missing / corrupt / empty settings fall back cleanly to --controlnet-preprocessor-models-dir
        missing_cfg_path = os.path.join(tmpdir, "missing.json")
        corrupt_cfg_path = os.path.join(tmpdir, "corrupt.json")
        empty_cfg_path = os.path.join(tmpdir, "empty.json")
        with open(corrupt_cfg_path, "w", encoding="utf-8") as f:
            f.write("{not valid json")
        with open(empty_cfg_path, "w", encoding="utf-8") as f:
            json.dump({"control_net_modules_path": "   "}, f)

        out_missing = _run_module_probe(
            probe,
            ["--data-dir", data_dir, "--ui-settings-file", missing_cfg_path, "--controlnet-preprocessor-models-dir", cli_dir],
        )
        out_corrupt = _run_module_probe(
            probe,
            ["--data-dir", data_dir, "--ui-settings-file", corrupt_cfg_path, "--controlnet-preprocessor-models-dir", cli_dir],
        )
        out_empty = _run_module_probe(
            probe,
            ["--data-dir", data_dir, "--ui-settings-file", empty_cfg_path, "--controlnet-preprocessor-models-dir", cli_dir],
        )

        # 4. Default models/ControlNetPreprocessor when neither setting nor CLI flag is given
        out_fallback = _run_module_probe(
            probe,
            ["--data-dir", data_dir, "--ui-settings-file", missing_cfg_path],
        )

        checks["ControlNet: control_net_modules_path overrides CLI flag and guards missing/corrupt JSON"] = (
            out_default_cfg == json_dir
            and os.path.isdir(json_dir)
            and out_custom_cfg == custom_cfg_dir
            and os.path.isdir(custom_cfg_dir)
            and out_missing == cli_dir
            and out_corrupt == cli_dir
            and out_empty == cli_dir
            and out_fallback == os.path.join(data_dir, "models", "ControlNetPreprocessor")
        )


def check_controlnet_settings_and_detectmap(checks):
    cn_root = os.path.join(ROOT, "extensions-builtin", "sd_forge_controlnet")
    legacy_root = os.path.join(ROOT, "extensions-builtin", "forge_legacy_preprocessors")
    for p_dir in (cn_root, legacy_root):
        if p_dir not in sys.path:
            sys.path.insert(0, p_dir)

    from lib_controlnet import external_code, global_state
    from lib_controlnet.controlnet_ui import controlnet_ui_group
    from modules import shared

    cn_path = os.path.join(cn_root, "scripts", "controlnet.py")
    spec = importlib.util.spec_from_file_location("test_cn_mod_wiring", cn_path)
    cn_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cn_mod)

    dead_cn_opts = {
        "control_net_ipadapter_cache_size",
        "control_net_allow_script_control",
        "controlnet_show_batch_images_in_ui",
        "controlnet_increment_seed_during_batch",
    }
    kept_cn_opts = {"control_net_modules_path", "control_net_no_detectmap", "control_net_detectedmap_dir", "control_net_detectmap_autosaving"}

    checks["ControlNet: module paths, gallery and disk controls are registered, unused settings stay removed"] = (
        dead_cn_opts.isdisjoint(shared.opts.data_labels)
        and kept_cn_opts <= set(shared.opts.data_labels)
    )
    checks["ControlNet: unused PuLIDMode imports cleaned from external_code and controlnet_ui_group"] = (
        not hasattr(external_code, "PuLIDMode")
        and not hasattr(controlnet_ui_group, "PuLIDMode")
    )

    xyz_path = os.path.join(cn_root, "scripts", "xyz_grid_support.py")
    xyz_spec = importlib.util.spec_from_file_location("test_cn_xyz_mod_wiring", xyz_path)
    xyz_mod = importlib.util.module_from_spec(xyz_spec)
    xyz_spec.loader.exec_module(xyz_mod)

    fake_axis_options = []

    class FakeAxisOption:
        def __init__(self, label, type_fn, apply_fn, **kwargs):
            self.label = label
            self.apply_fn = apply_fn

    fake_xyz_grid = types.SimpleNamespace(AxisOption=FakeAxisOption, axis_options=fake_axis_options)
    xyz_mod.add_axis_options(fake_xyz_grid)
    fake_p = types.SimpleNamespace()
    with mock.patch.dict(shared.opts.data, {}, clear=False):
        shared.opts.data.pop("control_net_allow_script_control", None)
        fake_axis_options[0].apply_fn(fake_p, True, [True])
        xyz_clean = (
            getattr(fake_p, "control_net_enabled", None) is True
            and "control_net_allow_script_control" not in shared.opts.data
        )
    checks["ControlNet xyz_grid_support no longer mutates removed control_net_allow_script_control"] = xyz_clean

    class DummyPre:
        name = "dummy_pre"
        tags = ()
        do_not_need_model = True
        corp_image_with_a1111_mask_when_in_img2img_inpaint_tab = False
        expand_mask_when_resize_and_fill = False
        fill_mask_with_one_when_resize_and_fill = False

        def process_after_running_preprocessors(self, **kwargs):
            pass

        def __call__(self, input_image, **kwargs):
            return input_image

    dummy_pre = DummyPre()
    script_inst = cn_mod.ControlNetForForgeOfficial()
    img_in = np.full((16, 16, 3), 100, dtype=np.uint8)
    dummy_sd_model = types.SimpleNamespace(
        family=None,
        is_sdxl=False,
        forge_objects=types.SimpleNamespace(unet=types.SimpleNamespace(model=types.SimpleNamespace())),
    )

    def run_unit_with_flag(no_detectmap, outdir=None, *, unit_save=True, save=True):
        p = types.SimpleNamespace(
            height=16,
            width=16,
            batch_size=1,
            n_iter=1,
            seed=42,
            subseed=0,
            subseed_strength=0.0,
            seed_resize_from_h=0,
            seed_resize_from_w=0,
            extra_result_images=[],
            sd_model=dummy_sd_model,
            outpath_samples=outdir,
            save_samples=lambda: save,
        )
        unit = external_code.to_processing_unit(
            external_code.ControlNetUnit(enabled=True, module="dummy_pre", model="None", image=img_in, save_detected_map=unit_save)
        )
        params = cn_mod.ControlNetCachedParameters()
        with mock.patch.object(global_state, "get_preprocessor", return_value=dummy_pre), \
             mock.patch.dict(shared.opts.data, {"control_net_no_detectmap": no_detectmap}):
            script_inst.process_unit_after_click_generate(p, unit, params)
        return p.extra_result_images

    from pathlib import Path
    from PIL import Image
    import tempfile

    with tempfile.TemporaryDirectory() as directory, mock.patch.dict(shared.opts.data, {
            "control_net_detectmap_autosaving": True, "control_net_detectedmap_dir": "maps"}):
        root = Path(directory)
        hidden = run_unit_with_flag(True, directory)
        files = list((root / "maps" / "dummy_pre").glob("*.png"))
        assert len(files) == 1, files
        with Image.open(files[0]) as saved:
            assert saved.size == (16, 16)
            assert np.array(saved).mean() == 100
        run_unit_with_flag(False, directory, unit_save=False)
        run_unit_with_flag(True, directory, save=False)
        checks["ControlNet saves PNGs separately from gallery visibility and respects unit and job opt-outs"] = (
            not hidden and len(list(root.rglob("*.png"))) == 1
        )

    res_with_map = run_unit_with_flag(False)
    res_no_map = run_unit_with_flag(True)
    checks["ControlNet: control_net_no_detectmap skips appending detectmaps to extra_result_images"] = (
        len(res_with_map) == 1 and len(res_no_map) == 0
    )


def check_lora_cache_and_settings(checks):
    lora_ext = os.path.join(ROOT, "extensions-builtin", "Lora")
    if lora_ext not in sys.path:
        sys.path.insert(0, lora_ext)

    import networks
    import comfy.utils
    from modules import shared
    from modules_forge import lora_hooks

    dead_lora_opts = {
        "lora_not_found_warning_console",
        "lora_not_found_gradio_warning",
        "lora_functional",
    }
    checks["LoRA: dead settings removed and lora_in_memory_limit defaults to 5"] = (
        dead_lora_opts.isdisjoint(shared.opts.data_labels)
        and shared.opts.data_labels["lora_in_memory_limit"].default == 5
        and not hasattr(networks, "networks_in_memory")
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        paths = []
        for idx, name in enumerate(("a", "b", "c")):
            fpath = os.path.join(tmpdir, f"{name}.safetensors")
            with open(fpath, "wb") as f:
                f.write(b"dummy")
            os.utime(fpath, (1000 + idx, 1000 + idx))
            paths.append(fpath)

        load_calls = []

        def fake_load_torch_file(filename, safe_load=True):
            load_calls.append(filename)
            return {"file": filename, "seq": len(load_calls)}

        lora_hooks._lora_state_dict_cache.clear()
        try:
            with mock.patch.object(comfy.utils, "load_torch_file", side_effect=fake_load_torch_file):
                with mock.patch.dict(shared.opts.data, {"lora_in_memory_limit": 2}):
                    networks.purge_networks_from_memory()
                    d_a1 = networks.load_lora_state_dict(paths[0])
                    d_b1 = networks.load_lora_state_dict(paths[1])
                    # Refresh 'a' so 'b' becomes LRU
                    d_a2 = lora_hooks.load_lora_state_dict_cached(paths[0])
                    # Load 'c' -> evicts 'b'
                    d_c1 = networks.load_lora_state_dict(paths[2])
                    cached_after_c = [k[0] for k in lora_hooks._lora_state_dict_cache.keys()]
                    # 'a' is still cached, 'b' must reload
                    d_a3 = networks.load_lora_state_dict(paths[0])
                    d_b2 = networks.load_lora_state_dict(paths[1])
                    cached_after_b2 = [k[0] for k in lora_hooks._lora_state_dict_cache.keys()]

                    # Modify mtime on 'b' -> forces reload and replaces old entry
                    os.utime(paths[1], (2000, 2000))
                    d_b3 = networks.load_lora_state_dict(paths[1])

                    # Lower limit to 1 and purge -> trims oldest entry ('a'), keeps 'b'
                    shared.opts.data["lora_in_memory_limit"] = 1
                    networks.purge_networks_from_memory()
                    cached_after_trim = [k[0] for k in lora_hooks._lora_state_dict_cache.keys()]

                    # Set limit to 0 and purge -> clears cache and disables caching
                    shared.opts.data["lora_in_memory_limit"] = 0
                    networks.purge_networks_from_memory()
                    empty_after_zero = len(lora_hooks._lora_state_dict_cache) == 0
                    d_b4 = networks.load_lora_state_dict(paths[1])
                    d_b5 = networks.load_lora_state_dict(paths[1])
                    still_empty_zero = len(lora_hooks._lora_state_dict_cache) == 0
        finally:
            lora_hooks._lora_state_dict_cache.clear()

        checks["LoRA: LRU cache respects lora_in_memory_limit, mtime invalidation, trim, and 0 disable/purge"] = (
            d_a1 is d_a2 is d_a3
            and d_c1["file"] == paths[2]
            and cached_after_c == [paths[0], paths[2]]
            and cached_after_b2 == [paths[0], paths[1]]
            and d_b2["seq"] != d_b1["seq"]
            and d_b3["seq"] != d_b2["seq"]
            and cached_after_trim == [paths[1]]
            and empty_after_zero
            and d_b5["seq"] != d_b4["seq"]
            and still_empty_zero
            and len(load_calls) == 7
        )


def check_lora_native_family_filtering(checks):
    lora_ext = os.path.join(ROOT, "extensions-builtin", "Lora")
    if lora_ext not in sys.path:
        sys.path.insert(0, lora_ext)

    import comfy.supported_models
    import network
    import networks
    import ui_extra_networks_lora
    from modules import sd_models, shared
    from modules_forge import families, family_hints

    comp_args = shared.opts.data_labels["lora_hide_unknown_for_versions"].component_args
    raw_choices = comp_args()["choices"] if callable(comp_args) else comp_args["choices"]
    choice_values = [c[1] if isinstance(c, tuple) else c for c in raw_choices]
    choice_labels = [c[0] if isinstance(c, tuple) else c for c in raw_choices]

    native_classes = [
        cls for cls in comfy.supported_models.models
        if families.sampling_mode(cls) == "native"
        and family_hints.HINTS.get(cls.__name__, {}).get("kind") != "other"
        and not family_hints.HINTS.get(cls.__name__, {}).get("rejected")
    ]
    fam_a = families.describe(native_classes[0])
    fam_b = families.describe(native_classes[1])
    labeled_native = next(
        families.describe(cls) for cls in native_classes
        if family_hints.HINTS.get(cls.__name__, {}).get("label")
        and family_hints.HINTS[cls.__name__]["label"] != cls.__name__
    )
    rejected_name = next(
        k for k, h in family_hints.HINTS.items() if h.get("kind") == "other"
    )

    checks["LoRA: lora_hide_unknown_for_versions dynamically includes SD1/SD2/SDXL + sorted native families"] = (
        raw_choices[:3] == ["SD1", "SD2", "SDXL"]
        and fam_a.name in choice_values
        and labeled_native.name in choice_values
        and labeled_native.label in choice_labels
        and rejected_name not in choice_values
    )

    page = ui_extra_networks_lora.ExtraNetworksPageLora()
    page.find_preview = lambda *a, **kw: None
    page.find_embedded_preview = lambda *a, **kw: None
    page.find_description = lambda *a, **kw: ""
    page.read_user_metadata = lambda item: item.update({"user_metadata": {}})

    def make_lora(name, sd_ver, family=None):
        return types.SimpleNamespace(
            name=name,
            filename=f"/tmp/{name}.safetensors",
            shorthash="abc123",
            metadata={},
            sd_version=sd_ver,
            family=family,
            get_alias=lambda: name,
            hash="deadbeef",
        )

    fake_loras = {
        "nat_a": make_lora("nat_a", network.SdVersion.Unknown, fam_a.name),
        "nat_a_lower": make_lora("nat_a_lower", network.SdVersion.Unknown, fam_a.name.lower()),
        "nat_a_label": make_lora("nat_a_label", network.SdVersion.Unknown, labeled_native.label),
        "nat_b": make_lora("nat_b", network.SdVersion.Unknown, fam_b.name),
        "sdxl_lora": make_lora("sdxl_lora", network.SdVersion.SDXL, "SDXL"),
        "sd1_lora": make_lora("sd1_lora", network.SdVersion.SD1, "SD1"),
        "unknown_lora": make_lora("unknown_lora", network.SdVersion.Unknown, None),
    }

    native_model_a = types.SimpleNamespace(family=fam_a, is_sdxl=False, is_sd2=False, is_sd1=False)
    native_model_labeled = types.SimpleNamespace(family=labeled_native, is_sdxl=False, is_sd2=False, is_sd1=False)
    classic_sdxl_no_family = types.SimpleNamespace(is_sdxl=True, is_sd2=False, is_sd1=False)

    with mock.patch.dict(networks.available_networks, fake_loras, clear=True):
        with mock.patch.object(sd_models.model_data, "sd_model", native_model_a), \
             mock.patch.dict(shared.opts.data, {"lora_show_all": False, "lora_hide_unknown_for_versions": []}):
            res_nat_open = {n: page.create_item(n, i, enable_filter=True) for i, n in enumerate(fake_loras)}

        with mock.patch.object(sd_models.model_data, "sd_model", native_model_a), \
             mock.patch.dict(shared.opts.data, {"lora_show_all": False, "lora_hide_unknown_for_versions": [fam_a.name]}):
            res_nat_hidden_name = {n: page.create_item(n, i, enable_filter=True) for i, n in enumerate(fake_loras)}

        with mock.patch.object(sd_models.model_data, "sd_model", native_model_labeled), \
             mock.patch.dict(shared.opts.data, {"lora_show_all": False, "lora_hide_unknown_for_versions": [labeled_native.label]}):
            res_nat_hidden_label = page.create_item("unknown_lora", 0, enable_filter=True)
            res_nat_label_match = page.create_item("nat_a_label", 0, enable_filter=True)

        with mock.patch.object(sd_models.model_data, "sd_model", classic_sdxl_no_family), \
             mock.patch.dict(shared.opts.data, {"lora_show_all": False, "lora_hide_unknown_for_versions": []}):
            res_classic_sdxl = {n: page.create_item(n, i, enable_filter=True) for i, n in enumerate(fake_loras)}

    checks["LoRA: native models filter by family, hide SD1/SD2/SDXL, and honor lora_hide_unknown_for_versions by name or label"] = (
        res_nat_open["nat_a"] is not None
        and res_nat_open["nat_a_lower"] is not None
        and res_nat_open["nat_b"] is None
        and res_nat_open["sdxl_lora"] is None
        and res_nat_open["sd1_lora"] is None
        and res_nat_open["unknown_lora"] is not None
        and res_nat_hidden_name["nat_a"] is not None
        and res_nat_hidden_name["unknown_lora"] is None
        and res_nat_hidden_label is None
        and res_nat_label_match is not None
        and res_classic_sdxl["sdxl_lora"] is not None
        and res_classic_sdxl["sd1_lora"] is None
        and res_classic_sdxl["nat_a"] is None
        and res_classic_sdxl["nat_b"] is None
        and res_classic_sdxl["unknown_lora"] is not None
    )


    # With deferred loading, card filtering must follow the selector, not a stale
    # model in memory or the user-defined name of a preset.
    selection = types.SimpleNamespace(filename="pending", catalog_family=types.SimpleNamespace(sampling_mode="a1111", cls="SDXL"))
    with mock.patch.dict(networks.available_networks, fake_loras, clear=True), \
            mock.patch.object(sd_models.model_data, "sd_model", native_model_a), \
            mock.patch.dict(sd_models.checkpoint_aliases, {"choice": selection}), \
            mock.patch.dict(shared.opts.data, lora_show_all=False, lora_hide_unknown_for_versions=[],
                            lora_preset_filter=True, sd_model_checkpoint="choice", reForge_preset="MOSS"):
        rev = page.cards_revision
        assert page.create_item("sdxl_lora") is not None
        assert page.create_item("nat_a") is None
        assert page.create_item("unknown_lora") is not None
        selection.family = fam_b
        assert page.cards_revision != rev and page.create_item("nat_b") is not None
        assert page.create_item("sdxl_lora") is None
        shared.opts.data["lora_show_all"] = True
        assert page.create_item("sdxl_lora") is not None
        shared.opts.data.update(lora_show_all=False, sd_model_checkpoint="unknown")
        assert page.create_item("sdxl_lora") is not None
        checks["LoRA cards follow the selected family before generation and keep unknown models visible"] = True


def check_extra_options_video_audio(checks):
    from modules import shared

    eos_path = os.path.join(ROOT, "extensions-builtin", "extra-options-section", "scripts", "extra_options_section.py")
    spec = importlib.util.spec_from_file_location("test_extra_options_mod_wiring", eos_path)
    eos_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eos_mod)

    checks["ExtraOptions: registers extra_options_video and extra_options_audio with JS hints and reload"] = (
        eos_mod.ExtraOptionsSection.media_tabs == ("video", "audio")
        and "extra_options_video" in shared.opts.data_labels
        and "extra_options_audio" in shared.opts.data_labels
        and shared.opts.data_labels["extra_options_video"].label == "Settings for Video tab"
        and shared.opts.data_labels["extra_options_audio"].label == "Settings for Audio tab"
        and "settingsHintsShowQuicksettings" in shared.opts.data_labels["extra_options_video"].comment_before
        and "settingsHintsShowQuicksettings" in shared.opts.data_labels["extra_options_audio"].comment_before
        and "requires Reload UI" in shared.opts.data_labels["extra_options_video"].comment_after
        and "requires Reload UI" in shared.opts.data_labels["extra_options_audio"].comment_after
    )

    results = {}
    for tabname, opt_key, is_img2img in (
        ("video", "extra_options_video", False),
        ("audio", "extra_options_audio", False),
        (None, "extra_options_txt2img", False),
        (None, "extra_options_img2img", True),
    ):
        sec = eos_mod.ExtraOptionsSection()
        sec.tabname = tabname
        with gr.Blocks() as tab_block:
            with mock.patch.dict(shared.opts.data, {opt_key: ["sd_model_checkpoint"], "extra_options_cols": 1, "extra_options_accordion": False}), \
                 mock.patch("modules.ui_settings.create_setting_component", side_effect=lambda k: gr.Textbox(label=k)):
                comps = sec.ui(is_img2img)
        with gr.Blocks() as demo_block:
            tab_block.render()
        cfg = demo_block.get_config_file()
        load_deps = [d for d in cfg["dependencies"] if any(t[1] == "load" for t in d.get("targets", []))]
        elem_ids = {c.get("props", {}).get("elem_id") for c in cfg["components"]}
        expected_elem = f"extra_options_{tabname or ('img2img' if is_img2img else 'txt2img')}"
        p_dummy = types.SimpleNamespace(override_settings={})
        sec.before_process(p_dummy, "my_ckpt.safetensors")
        results[expected_elem] = (
            len(comps) == 1
            and sec.setting_names == ["sd_model_checkpoint"]
            and expected_elem in elem_ids
            and len(load_deps) == 1
            and comps[0]._id in load_deps[0]["outputs"]
            and p_dummy.override_settings == {"sd_model_checkpoint": "my_ckpt.safetensors"}
        )

    checks["ExtraOptions: renders tab-specific options, elem_ids, .load(), and before_process for video/audio/txt2img/img2img"] = (
        len(results) == 4 and all(results.values())
    )


def check_reforge_schedulers(checks):
    import comfy.model_sampling
    from modules import shared
    from modules_forge import sampler_options, schedulers_extra

    class DummySampling(comfy.model_sampling.ModelSamplingDiscrete, comfy.model_sampling.EPS):
        pass

    ms = DummySampling()

    with mock.patch.dict(
        shared.opts.data,
        {"reforge_normal_sgm": False, "reforge_beta_dist_alpha": 0.6, "reforge_beta_dist_beta": 0.6},
    ):
        kw_norm_false = sampler_options.scheduler_kwargs("normal")
        kw_sgm = sampler_options.scheduler_kwargs("sgm_uniform")
        kw_beta_def = sampler_options.scheduler_kwargs("beta")
        sig_norm_false = schedulers_extra.calculate_sigmas(ms, "normal", 8, **kw_norm_false)
        sig_sgm = schedulers_extra.calculate_sigmas(ms, "sgm_uniform", 8, **kw_sgm)
        sig_beta_def = schedulers_extra.calculate_sigmas(ms, "beta", 8, **kw_beta_def)

    with mock.patch.dict(
        shared.opts.data,
        {"reforge_normal_sgm": True, "reforge_beta_dist_alpha": 1.8, "reforge_beta_dist_beta": 0.2},
    ):
        kw_norm_true = sampler_options.scheduler_kwargs("normal")
        kw_sgm_still = sampler_options.scheduler_kwargs("sgm_uniform")
        kw_beta_custom = sampler_options.scheduler_kwargs("beta")
        sig_norm_true = schedulers_extra.calculate_sigmas(ms, "normal", 8, **kw_norm_true)
        sig_sgm_still = schedulers_extra.calculate_sigmas(ms, "sgm_uniform", 8, **kw_sgm_still)
        sig_beta_custom = schedulers_extra.calculate_sigmas(ms, "beta", 8, **kw_beta_custom)

    checks["Schedulers: reforge_normal_sgm and reforge_beta_dist_* wire through scheduler_kwargs and calculate_sigmas without touching sgm_uniform"] = (
        kw_norm_false == {"reforge_normal_sgm": False}
        and kw_norm_true == {"reforge_normal_sgm": True}
        and kw_sgm == {}
        and kw_sgm_still == {}
        and kw_beta_def == {"reforge_beta_dist_alpha": 0.6, "reforge_beta_dist_beta": 0.6}
        and kw_beta_custom == {"reforge_beta_dist_alpha": 1.8, "reforge_beta_dist_beta": 0.2}
        and not torch.allclose(sig_norm_false, sig_sgm)
        and torch.equal(sig_norm_true, sig_sgm)
        and torch.equal(sig_sgm, sig_sgm_still)
        and (sig_beta_def.shape != sig_beta_custom.shape or not torch.allclose(sig_beta_def, sig_beta_custom))
        and torch.equal(sig_beta_custom, schedulers_extra.beta_scheduler(ms, 8, alpha=1.8, beta=0.2))
    )


def run_checks():
    checks = {}
    check_controlnet_shared_preprocessor_dir(checks)
    check_controlnet_settings_and_detectmap(checks)
    check_lora_cache_and_settings(checks)
    check_lora_native_family_filtering(checks)
    check_extra_options_video_audio(checks)
    check_reforge_schedulers(checks)

    failed = [name for name, ok in checks.items() if not ok]
    for name, ok in checks.items():
        print(f"{'ok' if ok else 'FAIL'}  {name}")
    return len(failed)


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data, "--no-download-sd-model"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        from modules import extensions, modelloader, script_callbacks, scripts
        modelloader.load_upscalers()
        extensions.list_extensions()
        scripts.load_scripts()
        script_callbacks.ui_settings_callback()
        failed = run_checks()
    if failed:
        print("FAILED:", failed)
        return 1
    print("OK")
    return 0


def test_extensions_settings_wiring():
    proc = subprocess.run(
        [sys.executable, "-I", "-B", __file__],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0 and proc.stdout.strip().splitlines()[-1:] == ["OK"], proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
