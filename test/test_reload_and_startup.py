import importlib
import os
import subprocess
import sys
import tempfile
import threading
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def reload_checks():
    import torch
    from comfy.model_patcher import ModelPatcher
    from modules import sd_models
    from modules.api.api import Api

    checks = {}
    cpu = torch.device("cpu")
    unet = ModelPatcher(torch.nn.Linear(2, 2), cpu, cpu)
    clip_patcher = ModelPatcher(torch.nn.Linear(2, 2), cpu, cpu)
    vae_patcher = ModelPatcher(torch.nn.Linear(2, 2), cpu, cpu)
    audio_patcher = ModelPatcher(torch.nn.Linear(2, 2), cpu, cpu)
    model = types.SimpleNamespace(
        forge_objects=types.SimpleNamespace(
            unet=unet,
            clip=types.SimpleNamespace(patcher=clip_patcher),
            vae=types.SimpleNamespace(patcher=vae_patcher),
            audio_vae=types.SimpleNamespace(patcher=audio_patcher),
        )
    )

    loaded = []
    with mock.patch.object(sd_models.model_management, "load_models_gpu", lambda patchers: loaded.extend(patchers)):
        sd_models.send_model_to_device(None)
        sd_models.send_model_to_device(types.SimpleNamespace())
        sd_models.send_model_to_device(model)
    checks["send_model_to_device passes ModelPatcher objects from unet, clip, vae and audio_vae to load_models_gpu"] = (
        loaded == [unet, clip_patcher, vae_patcher, audio_patcher]
    )

    calls = []
    reloaded_model = types.SimpleNamespace(name="reloaded")

    def fake_reload():
        calls.append("reload")
        sd_models.model_data.sd_model = reloaded_model

    def fake_send(m):
        calls.append(("send", m))

    api = Api.__new__(Api)
    with mock.patch.object(sd_models.model_data, "sd_model", None), \
            mock.patch.object(sd_models, "reload_model_weights", fake_reload), \
            mock.patch.object(sd_models, "send_model_to_device", fake_send):
        result = api.reloadapi()
    checks["Api.reloadapi reloads the checkpoint weights and then sends model_data.sd_model to device"] = (
        result == {} and calls == ["reload", ("send", reloaded_model)]
    )
    return checks


def startup_checks():
    from modules import (
        extensions,
        extra_networks,
        initialize,
        initialize_util,
        localization,
        modelloader,
        scripts,
        sd_models,
        sd_samplers,
        sd_vae,
        shared,
        textual_inversion,
        ui_extra_networks,
    )
    from modules_forge import main_thread

    checks = {}
    queued = []
    checks["a fresh configuration defers checkpoint loading until generation"] = (
        shared.opts.get_default("sd_checkpoint_load_mode") == sd_models.LOAD_MODE_DEFERRED
        and sd_models.is_deferred_load_mode()
    )
    noop = lambda *a, **kw: None
    with mock.patch.object(sd_samplers, "set_samplers", noop), \
            mock.patch.object(extensions, "list_extensions", noop), \
            mock.patch.object(initialize_util, "restore_config_state_file", noop), \
            mock.patch.object(sd_models, "list_models", noop), \
            mock.patch.object(localization, "list_localizations", noop), \
            mock.patch.object(scripts, "load_scripts", noop), \
            mock.patch.object(modelloader, "load_upscalers", noop), \
            mock.patch.object(sd_vae, "refresh_vae_list", noop), \
            mock.patch.object(textual_inversion.textual_inversion, "list_textual_inversion_templates", noop), \
            mock.patch.object(ui_extra_networks, "initialize", noop), \
            mock.patch.object(ui_extra_networks, "register_default_pages", noop), \
            mock.patch.object(extra_networks, "initialize", noop), \
            mock.patch.object(extra_networks, "register_default_extra_networks", noop), \
            mock.patch.object(main_thread, "run_detached", lambda fn, *a, **kw: queued.append(fn)), \
            mock.patch.dict(shared.opts.data, {}):
        with mock.patch.object(shared.cmd_opts, "skip_load_model_at_start", False), \
                mock.patch.dict(shared.opts.data, {"skip_load_model_at_start": False}), \
                mock.patch.object(shared.cmd_opts, "ui_debug_mode", False):
            initialize.initialize_rest(reload_script_modules=False)
        checks["default startup does not enqueue a model load"] = not queued
        queued.clear()
        shared.opts.data["sd_checkpoint_load_mode"] = sd_models.LOAD_MODE_INSTANT
        with mock.patch.object(shared.cmd_opts, "skip_load_model_at_start", True), \
                mock.patch.dict(shared.opts.data, {"skip_load_model_at_start": False}), \
                mock.patch.object(shared.cmd_opts, "ui_debug_mode", False):
            initialize.initialize_rest(reload_script_modules=False)
        skipped = list(queued)
        queued.clear()
        with mock.patch.object(shared.cmd_opts, "skip_load_model_at_start", False), \
                mock.patch.dict(shared.opts.data, {"skip_load_model_at_start": True}), \
                mock.patch.object(shared.cmd_opts, "ui_debug_mode", False):
            initialize.initialize_rest(reload_script_modules=False)
        opts_skipped = list(queued)
        queued.clear()
        with mock.patch.object(shared.cmd_opts, "skip_load_model_at_start", False), \
                mock.patch.dict(shared.opts.data, {"skip_load_model_at_start": False}), \
                mock.patch.object(shared.cmd_opts, "ui_debug_mode", False):
            initialize.initialize_rest(reload_script_modules=False)
        enqueued = list(queued)

    checks["an explicit instant load respects both skip_load_model_at_start settings"] = (
        skipped == [] and opts_skipped == [] and enqueued == [sd_models.model_data.get_sd_model]
    )
    return checks


def reload_if_changed_checks():
    from modules import cmd_args, sd_hijack, sd_models, shared

    parsed_default, _ = cmd_args.parser.parse_known_args([])
    parsed_flag, _ = cmd_args.parser.parse_known_args(["--only-reload-changed-checkpoint"])

    reloads = []
    base_model = types.SimpleNamespace(name="base", filename="/models/base.safetensors")
    refiner_model = types.SimpleNamespace(name="refiner", filename="/models/refiner.safetensors")
    dummy_db = types.SimpleNamespace(expected_shape=768, get_expected_shape=lambda: 768)

    def fake_reload(sd_model=None, info=None, forced_reload=False):
        reloads.append((sd_model, info))
        return base_model

    checks = {}
    checks["--only-reload-changed-checkpoint CLI flag defaults to False and parses True"] = (
        parsed_default.only_reload_changed_checkpoint is False
        and parsed_flag.only_reload_changed_checkpoint is True
        and "reload_checkpoint_only_when_changed" in shared.opts.data_labels
    )

    with mock.patch.object(sd_hijack.model_hijack, "embedding_db", dummy_db), \
            mock.patch.object(sd_models, "reload_model_weights", fake_reload), \
            mock.patch.object(sd_models, "load_settings_changed", lambda m: None), \
            mock.patch.object(sd_models.model_data, "loaded_sd_models", [base_model]), \
            mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": "base.safetensors", "reload_checkpoint_only_when_changed": False}), \
            mock.patch.object(shared.cmd_opts, "only_reload_changed_checkpoint", False):
        sd_models.model_data.set_sd_model(base_model)
        reloads.clear()
        sd_models.reload_model_weights_if_changed()
        off_calls = len(reloads)

        with mock.patch.dict(shared.opts.data, {"reload_checkpoint_only_when_changed": True}):
            reloads.clear()
            ret_opt = sd_models.reload_model_weights_if_changed()
            opt_calls = len(reloads)

        with mock.patch.object(shared.cmd_opts, "only_reload_changed_checkpoint", True):
            reloads.clear()
            ret_flag = sd_models.reload_model_weights_if_changed()
            flag_calls = len(reloads)

            with mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": "other.safetensors"}):
                reloads.clear()
                sd_models.reload_model_weights_if_changed()
                ckpt_changed_calls = len(reloads)

            with mock.patch.object(sd_models, "load_settings_changed", lambda m: "dtype changed"):
                reloads.clear()
                sd_models.reload_model_weights_if_changed()
                settings_changed_calls = len(reloads)

            with sd_models.SkipWritingToConfig():
                sd_models.model_data.set_sd_model(refiner_model)
            reloads.clear()
            sd_models.reload_model_weights_if_changed()
            refiner_calls = len(reloads)

        sd_models.model_data.set_sd_model(None)

    checks["reload_model_weights_if_changed skips reload only when enabled and checkpoint, settings and refiner state are unchanged"] = (
        off_calls == 1
        and opt_calls == 0
        and ret_opt is base_model
        and flag_calls == 0
        and ret_flag is base_model
        and ckpt_changed_calls == 1
        and settings_changed_calls == 1
        and refiner_calls == 1
    )

    merged_model = types.SimpleNamespace(name="merged", filename="/models/merged.safetensors")
    with mock.patch.object(sd_hijack.model_hijack, "embedding_db", dummy_db), \
            mock.patch.object(sd_models, "reload_model_weights", fake_reload), \
            mock.patch.object(sd_models, "load_settings_changed", lambda m: None), \
            mock.patch.object(sd_models.model_data, "loaded_sd_models", [base_model]), \
            mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": "base.safetensors", "reload_checkpoint_only_when_changed": False}), \
            mock.patch.object(shared.cmd_opts, "only_reload_changed_checkpoint", False):
        shared.sd_model = merged_model
        reloads.clear()
        preserved = sd_models.reload_model_weights_if_changed()
        preserved_calls = len(reloads)

        with mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": "other.safetensors"}):
            reloads.clear()
            sd_models.reload_model_weights_if_changed()
            after_switch_calls = len(reloads)

        sd_models.model_data.set_sd_model(None)

    checks["in-memory merged model assigned to shared.sd_model is preserved with default settings until sd_model_checkpoint changes"] = (
        preserved is merged_model
        and preserved_calls == 0
        and after_switch_calls == 1
    )

    import inspect
    from modules import launch_utils

    src = inspect.getsource(launch_utils.prepare_environment)
    with open(os.path.join(ROOT, "requirements_versions.txt"), encoding="utf-8") as f:
        reqs = [line.strip() for line in f if line.strip().startswith("open-clip-torch")]
    checks["launch_utils.prepare_environment defaults OPENCLIP_PACKAGE to open-clip-torch==2.30.0 matching requirements_versions.txt"] = (
        reqs == ["open-clip-torch==2.30.0"]
        and "os.environ.get('OPENCLIP_PACKAGE', \"open-clip-torch==2.30.0\")" in src
    )
    return checks


def settings_reload_checks():
    import gradio as gr
    from modules import errors, initialize_util, options, sd_models, sd_vae, shared, ui_settings

    checks = {}

    # 1. Options.set compares absent keys against option.default and cleans up on onchange failure
    opts_obj = options.Options({}, set())
    opts_obj.add_option("test_def", options.OptionInfo("Automatic", "Test Default"))
    opts_obj.data.clear()
    cb_calls = []
    opts_obj.onchange("test_def", lambda: cb_calls.append("called"), call=False)
    same_default_ret = opts_obj.set("test_def", "Automatic")
    same_default_clean = "test_def" not in opts_obj.data and cb_calls == []

    def boom():
        raise RuntimeError("boom")

    opts_obj.onchange("test_def", boom, call=False)
    failed_ret = opts_obj.set("test_def", "Custom")
    failed_clean = failed_ret is False and "test_def" not in opts_obj.data
    checks["Options.set treats absent keys as option.default and pops them cleanly if onchange fails"] = (
        same_default_ret is False and same_default_clean and failed_clean
    )

    # 2. initialize_util helpers skip reloads when sd_model is None, keep sd_model_checkpoint loading
    model_reloads = []
    vae_reloads = []
    loaded_flag = [False]
    with mock.patch.object(sd_models.model_data, "sd_model", None), \
            mock.patch.object(sd_models, "reload_model_weights", side_effect=lambda *a, **kw: model_reloads.append((a, kw))), \
            mock.patch.object(sd_vae, "reload_vae_weights", side_effect=lambda *a, **kw: vae_reloads.append((a, kw))), \
            mock.patch("modules_forge.role_loader.text_encoder_loaded", side_effect=lambda m: loaded_flag[0]):
        initialize_util.reload_loaded_model_weights()
        initialize_util.reload_loaded_vae_weights()
        initialize_util.reload_model_for_text_encoder_change()
        no_model_skips = model_reloads == [] and vae_reloads == []

    dummy_model = types.SimpleNamespace(name="dummy")
    with mock.patch.object(sd_models.model_data, "sd_model", dummy_model), \
            mock.patch.object(sd_models, "reload_model_weights", side_effect=lambda *a, **kw: model_reloads.append((a, kw))), \
            mock.patch.object(sd_vae, "reload_vae_weights", side_effect=lambda *a, **kw: vae_reloads.append((a, kw))), \
            mock.patch("modules_forge.role_loader.text_encoder_loaded", side_effect=lambda m: loaded_flag[0]):
        initialize_util.reload_loaded_model_weights()
        initialize_util.reload_loaded_vae_weights()
        initialize_util.reload_model_for_text_encoder_change()
        with_model_runs = len(model_reloads) == 2 and len(vae_reloads) == 1
    checks["initialize_util reload helpers are no-ops when sd_model is None and reload when a model is loaded"] = (
        no_model_skips and with_model_runs
    )

    # 3. UiSettings.run_settings coalesces multiple reload callbacks in one Apply settings click
    fake_ui = ui_settings.UiSettings()
    fake_ui.dummy_component = object()
    keys = list(shared.opts.data_labels.keys())
    fake_ui.components = [object() if k in ("sd_unet_dtype", "sd_text_encoder_dtype", "attention_kernel", "sd_model_checkpoint", "sd_vae") else fake_ui.dummy_component for k in keys]

    reload_calls = []
    fake_data = dict(shared.opts.data)
    fake_data["sd_unet_dtype"] = "Automatic"
    fake_data["sd_text_encoder_dtype"] = "Automatic"
    fake_data["attention_kernel"] = "Automatic"
    fake_data["sd_vae"] = "Automatic"
    fake_data["sd_model_checkpoint"] = "a.safetensors"

    def make_cb(name):
        return lambda: reload_calls.append((name, shared.opts.data.get("sd_unet_dtype"), shared.opts.data.get("attention_kernel")))

    with mock.patch.dict(shared.opts.data, fake_data, clear=True), \
            mock.patch.object(shared.opts, "save", lambda fn: None), \
            mock.patch.object(shared.opts.data_labels["sd_unet_dtype"], "onchange", make_cb("unet_dtype")), \
            mock.patch.object(shared.opts.data_labels["sd_text_encoder_dtype"], "onchange", make_cb("te_dtype")), \
            mock.patch.object(shared.opts.data_labels["attention_kernel"], "onchange", make_cb("attn")), \
            mock.patch.object(shared.opts.data_labels["sd_model_checkpoint"], "onchange", make_cb("ckpt")), \
            mock.patch.object(shared.opts.data_labels["sd_vae"], "onchange", make_cb("vae")):
        args1 = [
            "fp16" if k == "sd_unet_dtype"
            else "bf16" if k == "sd_text_encoder_dtype"
            else "pytorch" if k == "attention_kernel"
            else fake_data.get(k, shared.opts.data_labels[k].default)
            for k in keys
        ]
        _, msg1 = fake_ui.run_settings(*args1)
        calls1 = list(reload_calls)

        reload_calls.clear()
        args2 = [
            "fp32" if k == "sd_unet_dtype"
            else "b.safetensors" if k == "sd_model_checkpoint"
            else "none" if k == "sd_vae"
            else shared.opts.data.get(k, shared.opts.data_labels[k].default)
            for k in keys
        ]
        _, msg2 = fake_ui.run_settings(*args2)
        calls2 = list(reload_calls)

    checks["UiSettings.run_settings coalesces multi-setting reloads into a single reload callback"] = (
        len(calls1) == 1
        and calls1[0] == ("unet_dtype", "fp16", "pytorch")
        and "3 settings changed" in msg1
        and len(calls2) == 2
        and ("ckpt", "fp32", "pytorch") in calls2
        and ("vae", "fp32", "pytorch") in calls2
        and "3 settings changed" in msg2
    )

    # 4. UiSettings.next_model_revision skips unchanged/unrelated edits and increments when model/VAE/TE/load_mode state changes
    rev_ui = ui_settings.UiSettings()
    with mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": "a.safetensors", "dit_checkpoints": True}, clear=True), \
            mock.patch.object(sd_models.model_data, "sd_model", None):
        rev_ui._last_model_state = rev_ui._current_model_state()
        same_upd = rev_ui.next_model_revision()
        shared.opts.data["samples_format"] = "webp"
        unrelated_upd = rev_ui.next_model_revision()
        rev_after_unrelated = rev_ui._model_rev
        shared.opts.data["sd_vae"] = "some_vae.safetensors"
        vae_changed_val = rev_ui.next_model_revision()
        shared.opts.data["sd_text_encoder"] = "t5xxl.safetensors"
        te_changed_val = rev_ui.next_model_revision()
        shared.opts.data["sd_checkpoint_load_mode"] = "Load on Generation"
        load_mode_changed_val = rev_ui.next_model_revision()
        shared.opts.data["sd_model_checkpoint"] = "b.safetensors"
        ckpt_changed_val = rev_ui.next_model_revision()
        shared.opts.data["sd_text_encoder_show_checkpoints"] = True
        choices_changed_val = rev_ui.next_model_revision()
        shared.opts.data["family_accordion_state"] = "Collapsed"
        panels_changed_val = rev_ui.next_model_revision()
    checks["UiSettings.next_model_revision skips unrelated edits and bumps revision when model, VAE, TE, or load_mode state changes"] = (
        same_upd == gr.skip()
        and unrelated_upd == gr.skip()
        and rev_after_unrelated == 0
        and vae_changed_val == "1"
        and te_changed_val == "2"
        and load_mode_changed_val == "3"
        and ckpt_changed_val == "4"
        and choices_changed_val == "5"
        and panels_changed_val == "6"
    )

    # 5. Apply settings submit routes errors to result (not model_revision), run_settings handles save AssertionError/OSError,
    #    and run_settings_single reverts rejected edits cleanly.
    with mock.patch.dict(shared.opts.data, {"samples_format": "png", "samples_save": True}, clear=False):
        err_ui = ui_settings.UiSettings()
        err_ui.component_dict = {}
        err_ui.component_snapshots = {}
        err_ui.quicksettings_list = []
        err_ui.quicksettings_names = {}
        with gr.Blocks() as err_demo:
            err_ui.dummy_component = gr.Label(visible=False)
            err_ui.submit = gr.Button("Apply settings")
            err_ui.result = gr.HTML()
            err_ui.text_settings = gr.Textbox(value="{}", visible=False)
            err_ui.model_revision = gr.Textbox(value="0", visible=False)
            fmt_comp = ui_settings.create_setting_component("samples_format")
            err_ui.component_dict["samples_format"] = fmt_comp
            err_ui.component_snapshots["samples_format"] = getattr(fmt_comp, "_initial_setting_snapshot", None)
            err_ui.components = [err_ui.component_dict.get(k, err_ui.dummy_component) for k in shared.opts.data_labels.keys()]
            err_ui.add_functionality(err_demo)

        err_cfg = err_demo.get_config_file()
        sub_dep = next(d for d in err_cfg["dependencies"] if [err_ui.submit._id, "click"] in [list(t) for t in d.get("targets", [])])
        sub_fn = err_demo.fns[sub_dep["id"]].fn
        displayed_errs = []
        bad_args = [12345 if k == "samples_format" else None for k in shared.opts.data_labels.keys()]
        with mock.patch.object(errors, "display", side_effect=lambda e, task, **kw: displayed_errs.append((type(e).__name__, str(e), task))):
            err_res = sub_fn(gr.Request(session_hash="err_sess"), *bad_args)
            with mock.patch.object(err_ui, "run_settings", side_effect=RuntimeError("boom <xss> & fail")):
                rt_res = sub_fn(gr.Request(session_hash="err_sess"), *bad_args)

        err_routing_ok = (
            len(err_res) == 3
            and err_res[0] == gr.update()
            and isinstance(err_res[1], str) and "<div class='error'>" in err_res[1] and "Bad value for setting samples_format" in err_res[1]
            and err_res[2] == gr.skip()
            and err_ui._model_rev == 0
            and len(rt_res) == 3
            and rt_res[0] == gr.update()
            and rt_res[1] == "<div class='error'>boom &lt;xss&gt; &amp; fail</div>"
            and rt_res[2] == gr.skip()
            and len(displayed_errs) == 2
        )

    # run_settings handles opts.save AssertionError and OSError
    save_err_ui = ui_settings.UiSettings()
    save_err_ui.dummy_component = object()
    keys_all = list(shared.opts.data_labels.keys())
    save_err_ui.components = [save_err_ui.dummy_component for _ in keys_all]
    save_args = [shared.opts.data.get(k, shared.opts.data_labels[k].default) for k in keys_all]
    save_displayed = []
    with mock.patch.object(errors, "display", side_effect=lambda e, task, **kw: save_displayed.append((type(e).__name__, task))):
        with mock.patch.object(shared.opts, "save", side_effect=AssertionError("saving settings is disabled")):
            _j1, msg_assert = save_err_ui.run_settings(*save_args)
        with mock.patch.object(shared.opts, "save", side_effect=OSError("disk full")):
            _j2, msg_os = save_err_ui.run_settings(*save_args)
    run_settings_save_ok = (
        "without save" in msg_assert
        and "without save" in msg_os
        and save_displayed == [("OSError", "saving settings")]
    )

    # run_settings_single reverts rejected edits and handles opts.set/save exceptions
    single_ui = ui_settings.UiSettings()
    single_displayed = []
    with mock.patch.dict(shared.opts.data, {"samples_save": True, "samples_format": "png", "sd_model_checkpoint": "a.safetensors"}, clear=False), \
            mock.patch.object(errors, "display", side_effect=lambda e, task, **kw: single_displayed.append((type(e).__name__, task))):
        # 1) same_type failure -> reverts to True, gr.skip() for settings_json
        r_type_val, r_type_json = single_ui.run_settings_single("not_a_bool", "samples_save")
        # 2) None value when current is non-None -> reverts to True
        r_none_val, r_none_json = single_ui.run_settings_single(None, "samples_save")
        # 3) opts.set returns False -> reverts to "png"
        with mock.patch.object(shared.opts, "set", return_value=False):
            r_false_val, r_false_json = single_ui.run_settings_single("webp", "samples_format")
        # 4) opts.set raises AssertionError -> caught, logged, reverts to "png"
        with mock.patch.object(shared.opts, "set", side_effect=AssertionError("frozen setting")):
            r_assert_val, r_assert_json = single_ui.run_settings_single("jpg", "samples_format")
        # 5) unchanged no-op -> keeps (gr.skip(), gr.skip())
        r_noop_val, r_noop_json = single_ui.run_settings_single("png", "samples_format")
        # 6) opts.save raises AssertionError / OSError after successful set -> returns updated value and JSON cleanly
        with mock.patch.object(shared.opts, "save", side_effect=AssertionError("saving disabled")):
            r_save_assert_val, r_save_assert_json = single_ui.run_settings_single("jpg", "samples_format")
        with mock.patch.object(shared.opts, "save", side_effect=OSError("read only")):
            r_save_os_val, r_save_os_json = single_ui.run_settings_single("webp", "samples_format")

    single_revert_ok = (
        isinstance(r_type_val, dict) and r_type_val.get("value") is True and r_type_json == gr.skip()
        and isinstance(r_none_val, dict) and r_none_val.get("value") is True and r_none_json == gr.skip()
        and isinstance(r_false_val, dict) and r_false_val.get("value") == "png" and r_false_json == gr.skip()
        and isinstance(r_assert_val, dict) and r_assert_val.get("value") == "png" and r_assert_json == gr.skip()
        and r_noop_val == gr.skip() and r_noop_json == gr.skip()
        and isinstance(r_save_assert_val, dict) and r_save_assert_val.get("value") == "jpg" and isinstance(r_save_assert_json, str)
        and isinstance(r_save_os_val, dict) and r_save_os_val.get("value") == "webp" and isinstance(r_save_os_json, str)
        and ("AssertionError", "changing setting samples_format") in single_displayed
        and ("OSError", "saving settings") in single_displayed
    )

    checks["Apply settings error routing, opts.save AssertionError/OSError handling, and run_settings_single revert behavior"] = (
        err_routing_ok and run_settings_save_ok and single_revert_ok
    )
    return checks


def manual_selection_checks():
    from modules import call_queue, fifo_lock, shared, ui_settings

    checks = {}
    flag = "allow_mid_generation_model_changes"
    checks["manual model changes wait for the full job by default"] = shared.opts.get_default(flag) is False
    key = "sd_model_checkpoint"
    ui = ui_settings.UiSettings()
    for enabled in (False, True):
        # Hold the real FIFO like a multi-cell job. Observe the exact point where the
        # request joins the queue, instead of racing a sleep against the UI worker.
        joined = threading.Event()
        results = []
        callbacks = []

        class ObservedQueue(fifo_lock.FIFOLock):
            def __enter__(self):
                joined.set()
                return super().__enter__()

        def change():
            results.append(ui.run_settings_single("next.safetensors", key))

        callback = call_queue.wrap_queued_call(lambda: callbacks.append(shared.opts.sd_model_checkpoint))
        with mock.patch.dict(shared.opts.data, {key: "base.safetensors", flag: enabled}), \
                mock.patch.object(shared.opts, "save"), \
                mock.patch.object(ui_settings, "get_value_for_setting", return_value=None), \
                mock.patch.object(shared.opts.data_labels[key], "onchange", callback):
            with mock.patch.object(call_queue, "queue_lock", ObservedQueue()):
                with call_queue.queue_lock:
                    joined.clear()
                    worker = threading.Thread(target=change, daemon=True)
                    worker.start()
                    assert joined.wait(4), "selection did not reach the generation queue"
                    expected = "next.safetensors" if enabled else "base.safetensors"
                    checks[f"during a job the quicksetting honors mid-generation changes={enabled}"] = (
                        shared.opts.sd_model_checkpoint == expected and not callbacks
                    )
                worker.join(4)
            assert not worker.is_alive(), "model callback tried to acquire its own queue lock"
            checks[f"one callback after the job with mid-generation changes={enabled}"] = (
                len(results) == 1 and callbacks == ["next.safetensors"] and shared.opts.sd_model_checkpoint == "next.safetensors"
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
        checks = {**reload_checks(), **startup_checks(), **reload_if_changed_checks(), **settings_reload_checks(), **manual_selection_checks()}
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_reload_and_startup():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
