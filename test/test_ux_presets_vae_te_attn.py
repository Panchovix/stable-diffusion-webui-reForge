import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _bootstrap_cpu(data_dir):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data_dir]
    from modules_forge import bootstrap
    bootstrap.initialize()
    from modules import shared_init
    shared_init.initialize()
    import modules.processing  # noqa: F401


def _check_dropdown_and_pick():
    from modules import extensions, modelloader, scripts, ui
    from modules_forge import family_controls

    update = family_controls.pick("SA-Solver-Pece", ["Euler", "SA-Solver-Pece", "RES 3S ODE"], "Euler")
    assert update.get("value") == "SA-Solver-Pece", update
    assert update.get("choices") == ["Euler", "SA-Solver-Pece", "RES 3S ODE"]

    update_keep = family_controls.pick("CustomSampler", ["Euler"], "Euler", keep=True)
    assert update_keep.get("value") == "CustomSampler"
    assert "CustomSampler" in update_keep.get("choices", [])

    js_path = os.path.join(ROOT, "javascript", "dropdown-sync.js")
    assert os.path.isfile(js_path)
    node_bin = subprocess.run(["which", "node"], capture_output=True, text=True).stdout.strip()
    if node_bin:
        res = subprocess.run([node_bin, "--check", js_path], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr

    modelloader.load_upscalers()
    extensions.list_extensions()
    scripts.load_scripts()
    demo = ui.create_ui()
    by_id = {comp.elem_id: comp for comp in demo.blocks.values() if getattr(comp, "elem_id", None)}
    for eid in ("txt2img_sampling", "txt2img_scheduler", "hr_sampler", "hr_scheduler"):
        assert eid in by_id, f"missing {eid}"
        assert by_id[eid].allow_custom_value is False, f"{eid} expected allow_custom_value=False"
    return demo


def _check_options_legacy_key_guard():
    from modules import shared

    shared.opts.data["batch_cond_uncond"] = True
    try:
        assert "batch_cond_uncond" not in shared.opts.data_labels
        shared.opts.batch_cond_uncond = False
        assert shared.opts.data["batch_cond_uncond"] is False
    finally:
        shared.opts.data.pop("batch_cond_uncond", None)


def _check_attention_kernel_status():
    from modules import sd_models, shared, ui_settings
    from modules_forge import attention_kernel

    assert "attention_kernel_status" in shared.opts.data_labels
    rendered = ui_settings.get_value_for_setting("attention_kernel_status")
    assert "Active attention kernel:" in rendered.get("value", ""), rendered
    orig_model = sd_models.model_data.sd_model
    try:
        sd_models.model_data.sd_model = types.SimpleNamespace(attention_kernel="sage")
        with mock.patch.dict(shared.opts.data, {"attention_kernel": "Automatic"}):
            name, desc = attention_kernel.active_info()
            html_out = attention_kernel.status_html()
        assert name == "sage"
        assert "Automatic" in desc
        assert "<code>sage</code>" in html_out
        assert "reloads the active model on the go without restarting" in html_out

        settings = ui_settings.UiSettings()
        sd_models.model_data.sd_model = types.SimpleNamespace(attention_kernel="sage", sd_checkpoint_info=types.SimpleNamespace(filename="x.safetensors"))
        st1 = settings._current_model_state()
        sd_models.model_data.sd_model.attention_kernel = "flash"
        st2 = settings._current_model_state()
        assert st1 != st2
    finally:
        sd_models.model_data.sd_model = orig_model


def _check_unrestricted_vae_te_and_fallback(tmpdir):
    from modules import sd_text_encoder, sd_vae, shared
    from modules_forge import family_controls, family_ui, role_loader

    anima = types.SimpleNamespace(
        name="Anima",
        label="Anima",
        clip_type="QWEN3",
        te_expected=("qwen.Qwen3Tokenizer", "qwen.Qwen3Model"),
        roles={"text_encoder": "qwen_3_06b_base", "vae": "qwen_image_vae"},
        variants={},
        defaults={},
    )

    vae_a = os.path.join(tmpdir, "qwen_image_vae.safetensors")
    vae_ft = os.path.join(tmpdir, "my_custom_vae_finetune.safetensors")
    vae_sd15 = os.path.join(tmpdir, "sd15_4ch.safetensors")
    for p in (vae_a, vae_ft, vae_sd15):
        with open(p, "wb") as f:
            f.write(b"0")

    fake_vae_entries = [
        {"path": vae_a, "file": vae_a, "mtime": 1, "vae_branch": "b1"},
        {"path": vae_ft, "file": vae_ft, "mtime": 2, "vae_branch": "b2"},
        {"path": vae_sd15, "file": vae_sd15, "mtime": 3, "vae_branch": "b3"},
    ]
    with mock.patch.object(family_ui, "loaded_family", return_value=anima), \
         mock.patch.object(family_ui, "entries", return_value=fake_vae_entries), \
         mock.patch.dict(sd_vae.vae_dict, {"qwen_image_vae.safetensors": vae_a, "my_custom_vae_finetune.safetensors": vae_ft}, clear=True):
        vaes = family_ui.vae_items()
    assert "my_custom_vae_finetune.safetensors" in vaes
    assert "sd15_4ch.safetensors" in vaes

    with mock.patch.object(family_ui, "loaded_family", return_value=anima), \
         mock.patch.object(family_controls, "role_entries", return_value=fake_vae_entries):
        role_vaes = family_controls.role_items("vae")
    assert "my_custom_vae_finetune.safetensors" in role_vaes and "sd15_4ch.safetensors" in role_vaes

    # Custom finetuned standalone TE in models/text_encoders with unknown te_model () is allowed through to loader
    te_root = os.path.join(tmpdir, "text_encoders")
    os.makedirs(te_root, exist_ok=True)
    ft_te_path = os.path.join(te_root, "qwen_finetuned.safetensors")
    auto_te_path = os.path.join(te_root, "qwen_3_06b_base.safetensors")
    for p in (ft_te_path, auto_te_path):
        with open(p, "wb") as f:
            f.write(b"0")
    ft_opt = types.SimpleNamespace(label="TE: qwen_finetuned", model_name="qwen_finetuned", te_info=types.SimpleNamespace(filename=ft_te_path, filenames=None))
    auto_opt = types.SimpleNamespace(label="TE: qwen_3_06b_base", model_name="qwen_3_06b_base", te_info=types.SimpleNamespace(filename=auto_te_path, filenames=None))
    ckpt_info = types.SimpleNamespace(filename="anima-base.safetensors", model_name="anima-base")

    with mock.patch.object(role_loader, "role_roots", return_value=[te_root]), \
         mock.patch.object(sd_text_encoder, "text_encoder_options", [ft_opt, auto_opt]), \
         mock.patch.object(role_loader, "te_models", side_effect=lambda o: ("QWEN3_06B",) if o is auto_opt else ()), \
         mock.patch.dict(shared.opts.data, {"sd_text_encoder": "TE: qwen_finetuned"}):
        chosen = role_loader.text_encoder_option(anima, ckpt_info)
    assert chosen is ft_opt

    # Mismatched TE with Automatic present falls back to Automatic and logs Notice
    ft_opt_bad = types.SimpleNamespace(
        label="TE: t5_bad",
        model_name="t5_bad",
        te_info=types.SimpleNamespace(filename=ft_te_path, filenames=None),
        create_text_encoder=lambda fam=None: types.SimpleNamespace(
            clip_model=types.SimpleNamespace(cond_stage_model=type("BadT5Model", (), {})()),
            _load_clip_from_checkpoint=lambda: None,
        ),
    )
    auto_opt_good = types.SimpleNamespace(
        label="TE: qwen_3_06b_base",
        model_name="qwen_3_06b_base",
        te_info=types.SimpleNamespace(filename=auto_te_path, filenames=None),
        create_text_encoder=lambda fam=None: types.SimpleNamespace(
            clip_model=types.SimpleNamespace(cond_stage_model=type("GoodQwenModel", (), {})()),
            _load_clip_from_checkpoint=lambda: None,
        ),
    )
    te_buf = io.StringIO()
    with mock.patch.object(role_loader, "role_roots", return_value=[te_root]), \
         mock.patch.object(sd_text_encoder, "text_encoder_options", [ft_opt_bad, auto_opt_good]), \
         mock.patch.object(role_loader, "te_models", side_effect=lambda o: ("T5_XXL",) if o is ft_opt_bad else ("QWEN3_06B",)), \
         mock.patch.dict(shared.opts.data, {"sd_text_encoder": "TE: t5_bad"}), \
         contextlib.redirect_stdout(te_buf):
        chosen_fallback = role_loader.text_encoder_option(anima, ckpt_info)
    assert chosen_fallback is auto_opt_good
    assert "Loading TE: qwen_3_06b_base instead" in te_buf.getvalue()

    # Mismatched TE when Automatic is missing raises combined error during load_roles
    fake_unet = types.SimpleNamespace(is_dynamic=lambda: False, model=types.SimpleNamespace(model_config=object()))
    with mock.patch.object(role_loader, "role_roots", return_value=[te_root]), \
         mock.patch.object(sd_text_encoder, "text_encoder_options", [ft_opt_bad]), \
         mock.patch.object(role_loader, "te_models", return_value=("T5_XXL",)), \
         mock.patch.object(role_loader, "model_options", return_value={}), \
         mock.patch.object(role_loader, "load_diffusion_model", return_value=fake_unet), \
         mock.patch("modules_forge.torch_compile.wanted", return_value=False), \
         mock.patch("modules_forge.torch_compile.compiles", return_value=False), \
         mock.patch("modules_forge.torch_compile.mark"), \
         mock.patch.object(role_loader, "expected_text_encoders", return_value=("qwen.Qwen3Model",)), \
         mock.patch.dict(shared.opts.data, {"sd_text_encoder": "TE: t5_bad"}):
        try:
            role_loader.load_roles(ckpt_info, anima, {}, {}, "Automatic")
            assert False, "expected RuntimeError when TE mismatched and Automatic missing"
        except RuntimeError as e:
            msg = str(e)
            assert "Automatic fallback also failed" in msg and "qwen_3_06b_base.safetensors" in msg

    # Incompatible VAE during sd_vae.load_vae falls back to Automatic, and raises clear reason if Automatic also fails
    class FakeNativeModel:
        def __init__(self):
            self.family = anima
            self.sd_checkpoint_info = types.SimpleNamespace(title="anima-base")
            self.vae_rejected = None
            self.forge_objects = types.SimpleNamespace(vae=None)

    model = FakeNativeModel()
    buf = io.StringIO()
    with mock.patch("modules_forge.forge_model.NativeModel", FakeNativeModel), \
         mock.patch.object(sd_vae, "find_vae", return_value=vae_a), \
         mock.patch.object(sd_vae, "store_base_vae"), \
         mock.patch.object(sd_vae, "_load_vae_dict"), \
         mock.patch.object(role_loader, "load_vae", side_effect=[RuntimeError("makes latents with 4 channels"), "AUTO_OK"]), \
         contextlib.redirect_stdout(buf):
        sd_vae.load_vae(model, vae_sd15, "specified in settings")
    assert "Loading qwen_image_vae.safetensors instead" in buf.getvalue()

    with mock.patch("modules_forge.forge_model.NativeModel", FakeNativeModel), \
         mock.patch.object(sd_vae, "find_vae", return_value=vae_a), \
         mock.patch.object(role_loader, "load_vae", side_effect=[RuntimeError("bad vae"), RuntimeError("corrupt fallback")]):
        try:
            sd_vae.load_vae(model, vae_sd15, "specified in settings")
            assert False, "expected RuntimeError when both selected and Automatic fallback fail"
        except RuntimeError as e:
            msg = str(e)
            assert "bad vae" in msg and "Automatic fallback" in msg and "corrupt fallback" in msg


def _check_inline_preset_editor_and_starters(demo, tmpdir):
    from modules_forge import user_presets

    # Starters test in isolated directory (preserving existing Anima custom preset)
    user_presets.upsert_preset("Anima", {"sampler_name": "SA-Solver-Pece", "steps": 25}, data_dir=tmpdir)
    added = user_presets.ensure_starter_presets(data_dir=tmpdir)
    assert set(added) == {"Krea2", "MiniMax H3", "MOSS", "SDXL"}
    loaded = user_presets.load_presets(data_dir=tmpdir)
    assert loaded["Anima"] == {"sampler_name": "SA-Solver-Pece", "steps": 25}
    for name in ("Krea2", "MiniMax H3", "MOSS", "SDXL"):
        assert name in loaded
        assert "prompt_prefix" not in loaded[name] and "negative_prompt_prefix" not in loaded[name]

    # Inline editor UI components and wired Gradio callbacks
    qb = user_presets.quickbar
    elem_ids = {comp.elem_id for comp in demo.blocks.values() if getattr(comp, "elem_id", None)}
    for eid in (
        "reforge_preset_edit_btn",
        "reforge_preset_inline_editor",
        "reforge_preset_inline_name",
        "reforge_preset_inline_save",
        "reforge_preset_inline_save_apply",
        "reforge_preset_inline_delete",
        "reforge_preset_inline_starters",
        "reforge_preset_inline_close",
    ):
        assert eid in elem_ids, f"missing {eid}"

    deps = demo.config["dependencies"]
    toggle_dep = [d for d in deps if qb.edit_btn._id in [t[0] for t in d.get("targets", [])]]
    save_dep = [d for d in deps if qb.inline_save_btn._id in [t[0] for t in d.get("targets", [])]]
    del_dep = [d for d in deps if qb.inline_delete_btn._id in [t[0] for t in d.get("targets", [])]]
    starters_dep = [d for d in deps if qb.inline_starters_btn._id in [t[0] for t in d.get("targets", [])]]
    assert len(toggle_dep) == 1 and len(save_dep) == 1 and len(del_dep) == 1 and len(starters_dep) == 1

    # Invoke inline starters -> toggle -> save (drop steps) -> delete on live temp data_dir
    res_starters = demo.fns[starters_dep[0]["id"]].fn()
    assert len(res_starters) == len(starters_dep[0]["outputs"])
    assert "Krea2" in user_presets.list_preset_choices()

    res_open = demo.fns[toggle_dep[0]["id"]].fn("Krea2", False)
    assert res_open[0] is True and res_open[1]["visible"] is True

    # form_vals: name, ckpt, te, vae, sampler, scheduler, steps, cfg, shift, denoise, w, h, batch, hr_mode, hr_up, hr_scale, hr_steps, hr_cfg
    form_args = ["CustomNoSteps", "", "", "", "Euler", "Simple", "", "4.5", "3.0", "", "1024", "1024", "", "Unchanged", "", "", "", ""]
    res_save = demo.fns[save_dep[0]["id"]].fn("Krea2", *form_args)
    assert len(res_save) == len(save_dep[0]["outputs"])
    saved = user_presets.get_preset("CustomNoSteps")
    assert saved == {"sampler_name": "Euler", "scheduler": "Simple", "cfg_scale": 4.5, "shift": 3.0, "width": 1024, "height": 1024}

    res_del = demo.fns[del_dep[0]["id"]].fn("CustomNoSteps", "CustomNoSteps")
    assert len(res_del) == len(del_dep[0]["outputs"])
    assert user_presets.get_preset("CustomNoSteps") is None


def main():
    with tempfile.TemporaryDirectory() as data:
        _bootstrap_cpu(data)
        demo = _check_dropdown_and_pick()
        _check_options_legacy_key_guard()
        _check_attention_kernel_status()
        with tempfile.TemporaryDirectory() as tmp:
            _check_unrestricted_vae_te_and_fallback(tmp)
        with tempfile.TemporaryDirectory() as ptmp:
            _check_inline_preset_editor_and_starters(demo, ptmp)
    print("test_ux_presets_vae_te_attn: ALL PASSED")
    return 0


def test_ux_presets_vae_te_attn():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
