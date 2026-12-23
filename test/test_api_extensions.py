import argparse
import base64
import enum
import importlib
from io import BytesIO
import os
import subprocess
import sys
import tempfile
import threading
import types
from pathlib import Path
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_git_extension(data, name="git-extension", detached=False):
    import git

    path = os.path.join(data, "extensions", name)
    os.makedirs(path)
    repo = git.Repo.init(path)
    with open(os.path.join(path, "README.md"), "w") as f:
        f.write("x\n")
    repo.index.add(["README.md"])
    author = git.Actor("test", "test@example.com")
    commit = repo.index.commit("init", author=author, committer=author)
    repo.create_remote("origin", f"https://example.com/{name}")
    if detached:
        repo.head.reference = commit
        repo.head.reset(index=True, working_tree=True)
    return commit


def run_checks(data):
    # GitPython gives the commit date as an int, the response model declares a str
    from fastapi import Body, FastAPI
    from fastapi.testclient import TestClient

    from modules import sd_models, shared
    from modules.api import api, models
    from modules_forge import args_parser, family_controls

    commit = make_git_extension(data)
    detached_commit = make_git_extension(data, name="detached-extension", detached=True)
    app = FastAPI()
    api_inst = types.SimpleNamespace(queue_lock=threading.Lock(), _pil_b64_str=api.Api._pil_b64_str)
    app.add_api_route("/sdapi/v1/extensions", lambda: api.Api.get_extensions_list(None), methods=["GET"], response_model=list[models.ExtensionItem])
    app.add_api_route("/sdapi/v1/cmd-flags", lambda: api.Api.get_cmd_flags(api_inst), methods=["GET"], response_model=models.FlagsModel)
    app.add_api_route("/sdapi/v1/options", lambda req=Body(...): api.Api.set_config(api_inst, req), methods=["POST"])
    app.add_api_route("/sdapi/v1/threed/run", lambda req=Body(...): api.Api.threed_run_api(api_inst, req), methods=["POST"])
    app.add_api_route("/sdapi/v1/upscale/run", lambda req=Body(...): api.Api.upscale_run_api(api_inst, req), methods=["POST"])
    client = TestClient(app, raise_server_exceptions=False)

    response = client.get("/sdapi/v1/extensions")
    payload = response.json() if response.status_code == 200 else []
    items = [item for item in payload if item.get("name") == "git-extension"]
    detached_items = [item for item in payload if item.get("name") == "detached-extension"]
    checks = {
        "GET /sdapi/v1/extensions answers 200 with a git extension": response.status_code == 200,
        "the git extension is listed with its commit hash": len(items) == 1 and items[0]["commit_hash"] == commit.hexsha,
        "commit_date is the commit timestamp as a string": len(items) == 1 and items[0]["commit_date"] == str(commit.committed_date),
        "detached-HEAD git extension validates with branch=None": (
            len(detached_items) == 1
            and detached_items[0]["branch"] is None
            and detached_items[0]["commit_hash"] == detached_commit.hexsha
            and detached_items[0]["commit_date"] == str(detached_commit.committed_date)
        ),
    }

    # GET /sdapi/v1/cmd-flags preserves A1111 NumberAsStr contract for default=None scalars (port, disable_tls_verify, default_device, reserve_vram)
    # while validating multi-dir lists, nargs=2, action="append", Path, Enum, and redacting ngrok_options
    orig_ngrok_opts = {"authtoken": "secret_token", "basic_auth": "user:secret_pass"}
    with mock.patch.object(shared.cmd_opts, "ckpt_dir", "/tmp/ckpts_primary", create=True), \
         mock.patch.object(shared.cmd_opts, "diffusion_models_dir", ["/tmp/dm1", "/tmp/dm2"], create=True), \
         mock.patch.object(shared.cmd_opts, "styles_file", ["/tmp/s1.csv", "/tmp/s2.csv"], create=True), \
         mock.patch.object(shared.cmd_opts, "controlnet_dir", Path("/tmp/cn_models"), create=True), \
         mock.patch.object(shared.cmd_opts, "fast", [args_parser.PerformanceFeature.Fp16Accumulation, args_parser.PerformanceFeature.AutoTune], create=True), \
         mock.patch.object(shared.cmd_opts, "port", 7741, create=True), \
         mock.patch.object(shared.cmd_opts, "default_device", 1, create=True), \
         mock.patch.object(shared.cmd_opts, "reserve_vram", 1.5, create=True), \
         mock.patch.object(shared.cmd_opts, "disable_tls_verify", False, create=True), \
         mock.patch.object(shared.cmd_opts, "api_auth", "api_u:api_p", create=True), \
         mock.patch.object(shared.cmd_opts, "gradio_auth", "g_u:g_p", create=True), \
         mock.patch.object(shared.cmd_opts, "gradio_auth_path", "/tmp/auth.txt", create=True), \
         mock.patch.object(shared.cmd_opts, "ngrok", "ng_secret", create=True), \
         mock.patch.object(shared.cmd_opts, "tls_keyfile_password", "tls_secret", create=True), \
         mock.patch.object(shared.cmd_opts, "ngrok_options", orig_ngrok_opts, create=True):
        flags_direct = api.Api.get_cmd_flags(api_inst)
        flags_resp = client.get("/sdapi/v1/cmd-flags")

    flags_body = flags_resp.json() if flags_resp.status_code == 200 else {}
    direct_path_model = models.FlagsModel.model_validate({
        **flags_body,
        "controlnet_dir": Path("/tmp/cn_models"),
        "fast": [args_parser.PerformanceFeature.Fp16Accumulation, args_parser.PerformanceFeature.AutoTune],
        "port": 7741,
        "disable_tls_verify": False,
    })

    class SampleMode(enum.Enum):
        ALPHA = "alpha"
        BETA = "beta"

    custom_parser = argparse.ArgumentParser(add_help=False)
    custom_parser.add_argument("--pair", nargs=2, default=None)
    custom_parser.add_argument("--tag", action="append", default=None)
    custom_parser.add_argument("--root", type=Path, default=None)
    custom_parser.add_argument("--mode", type=SampleMode, default=None)
    custom_parser.add_argument("--preview", action=args_parser.EnumAction, type=args_parser.LatentPreviewMethod, default=args_parser.LatentPreviewMethod.Auto)
    custom_parser.add_argument("--port", type=int, default=None)
    custom_parser.add_argument("--disable-tls-verify", action="store_false", default=None)
    CustomFlags = models._build_flags_model(custom_parser)
    custom_validated = CustomFlags.model_validate({
        "pair": ["left", 2],
        "tag": ["t1", "t2"],
        "root": Path("/tmp/root"),
        "mode": SampleMode.ALPHA,
        "preview": args_parser.LatentPreviewMethod.TAESD,
        "port": 7741,
        "disable_tls_verify": False,
    })
    custom_dumped = custom_validated.model_dump(mode="json")

    checks["GET /sdapi/v1/cmd-flags preserves NumberAsStr for port/disable_tls_verify while supporting lists/nargs=2/append/Path/Enum and ngrok redaction"] = (
        flags_resp.status_code == 200
        and flags_body.get("ckpt_dir") == "/tmp/ckpts_primary"
        and flags_body.get("diffusion_models_dir") == ["/tmp/dm1", "/tmp/dm2"]
        and flags_body.get("styles_file") == ["/tmp/s1.csv", "/tmp/s2.csv"]
        and flags_body.get("controlnet_dir") == "/tmp/cn_models"
        and flags_body.get("fast") == ["fp16_accumulation", "autotune"]
        and flags_body.get("port") == "7741"
        and flags_body.get("default_device") == "1"
        and flags_body.get("reserve_vram") == "1.5"
        and flags_body.get("disable_tls_verify") == "False"
        and all(flags_body.get(k) == "***" for k in ("api_auth", "gradio_auth", "gradio_auth_path", "ngrok"))
        and flags_direct.get("tls_keyfile_password") == "***"
        and flags_body.get("ngrok_options") == {"authtoken": "***", "basic_auth": "***"}
        and orig_ngrok_opts == {"authtoken": "secret_token", "basic_auth": "user:secret_pass"}
        and direct_path_model.controlnet_dir == Path("/tmp/cn_models")
        and direct_path_model.port == "7741"
        and direct_path_model.disable_tls_verify == "False"
        and direct_path_model.model_dump(mode="json")["fast"] == ["fp16_accumulation", "autotune"]
        and custom_dumped == {
            "pair": ["left", "2"],
            "tag": ["t1", "t2"],
            "root": "/tmp/root",
            "mode": "alpha",
            "preview": "taesd",
            "port": "7741",
            "disable_tls_verify": "False",
        }
    )

    # POST /sdapi/v1/options: validation before mutation + 403/422 + full rollback
    cfg_file = os.path.join(data, "test_config.json")
    with mock.patch.object(shared, "config_filename", cfg_file), \
         mock.patch.dict(shared.opts.data, {"samples_format": "png", "show_progress_in_title": True, "CLIP_stop_at_last_layers": 1}, clear=False):
        r_bad_type = client.post("/sdapi/v1/options", json={"samples_format": "webp", "show_progress_in_title": "not-a-bool"})
        r_bad_int = client.post("/sdapi/v1/options", json={"CLIP_stop_at_last_layers": "two"})
        r_bad_bool_as_int = client.post("/sdapi/v1/options", json={"CLIP_stop_at_last_layers": True})
        after_bad_type = (
            shared.opts.data.get("samples_format"),
            shared.opts.data.get("show_progress_in_title"),
            shared.opts.data.get("CLIP_stop_at_last_layers"),
        )
    checks["POST /sdapi/v1/options rejects invalid types with 422 without mutating config"] = (
        r_bad_type.status_code == 422
        and r_bad_int.status_code == 422
        and r_bad_bool_as_int.status_code == 422
        and after_bad_type == ("png", True, 1)
    )

    with mock.patch.object(shared, "config_filename", cfg_file):
        r_ckpt_int = client.post("/sdapi/v1/options", json={"sd_model_checkpoint": 123})
        r_ckpt_list = client.post("/sdapi/v1/options", json={"sd_model_checkpoint": ["bad"]})
    checks["POST /sdapi/v1/options rejects non-str sd_model_checkpoint with 422"] = (
        r_ckpt_int.status_code == 422
        and "sd_model_checkpoint must be a string" in r_ckpt_int.json().get("detail", "")
        and r_ckpt_list.status_code == 422
        and "sd_model_checkpoint must be a string" in r_ckpt_list.json().get("detail", "")
    )

    ckpt_a = types.SimpleNamespace(filename="/tmp/ckpt_a.safetensors", title="ckpt_a")
    ckpt_b = types.SimpleNamespace(filename="/tmp/ckpt_b.safetensors", title="ckpt_b")
    aliases = {"ckpt_a": ckpt_a, "ckpt_b": ckpt_b}
    with mock.patch.object(shared, "config_filename", cfg_file), \
         mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": "ckpt_a", "sd_vae": "Automatic", "samples_format": "png"}, clear=False), \
         mock.patch.object(sd_models, "checkpoint_aliases", aliases), \
         mock.patch.object(sd_models.model_data, "sd_model", types.SimpleNamespace(sd_checkpoint_info=ckpt_a)), \
         mock.patch.object(family_controls, "role_error", return_value=None), \
         mock.patch.object(shared.opts, "set", wraps=shared.opts.set) as set_spy:
        r_ckpt_unknown = client.post("/sdapi/v1/options", json={"sd_model_checkpoint": "ckpt_b", "sd_vae": "None", "nonexistent_opt_xyz": 1})
        set_calls_on_unknown = set_spy.call_count
        state_after_unknown = (shared.opts.data.get("sd_model_checkpoint"), shared.opts.data.get("sd_vae"))
    checks["POST /sdapi/v1/options validates unknown keys on checkpoint_switching with 422 before mutation"] = (
        r_ckpt_unknown.status_code == 422
        and "Unknown option: nonexistent_opt_xyz" in r_ckpt_unknown.json().get("detail", "")
        and set_calls_on_unknown == 0
        and state_after_unknown == ("ckpt_a", "Automatic")
    )

    with mock.patch.object(shared.opts, "set", wraps=shared.opts.set) as set_spy:
        bad_values = {
            "alpha_threshold": [None, True, -1, 256, 1.25, "16"],
            "token_merging_stride": [0, 1.5, 9, True, None],
            "token_merging_downsample": [0, 5, 2.75, False, "4"],
            "token_merging_no_rand": [None, 1],
            "txt2img_upscale_single_batch": [None, "true"],
            "klein_do_reference": [0, None],
            "anima_do_reference": [[], "yes"],
            "qwen21_do_reference": [None, 1, "true"],
            "krea2_do_reference": [None, 0, "false"],
            "moss_do_reference": [None, True, 0, [], {}, "", "unknown"],
            "control_net_model_cache_size": [None, True, -1, 11, 0.5, "0", []],
            "use_dynamic_shifting": [0, "false"],
            "use_beta_sigmas": [1, "true"],
            "use_karras_sigmas": [0, None],
            "use_exponential_sigmas": ["yes", {}],
            "video_container": [None, "webm", "MP4", "", False, 0, [], {}],
            "video_profile": [None, "ultrafast", "main10", []],
            "sdxl_zero_neg": [None, 1],
            "strip_whitespaces": [None, "false"],
            "video_player_auto": [None, 0],
        }
        for option, values in bad_values.items():
            for value in values:
                result = client.post("/sdapi/v1/options", json={"samples_format": "webp", option: value})
                assert result.status_code == 422 and option in result.json()["detail"], (option, value, result.text)
        result = client.post("/sdapi/v1/options", json={"use_beta_sigmas": True, "use_karras_sigmas": True})
        assert result.status_code == 422 and "FlowMatch" in result.json()["detail"]
        for bad_rule in (None, [1], "-", "A=", "name+inf", "A=B\ninvalid"):
            result = client.post("/sdapi/v1/options", json={"samples_format": "webp", "refiner_lora_replacement": bad_rule})
            assert result.status_code == 422 and "Refiner LoRA" in result.json()["detail"]
        checks["invalid export and prompt preferences are rejected before applying other changes"] = not set_spy.called

    # The integrated extension registers after the base API schema in a full WebUI.
    key = "control_net_model_cache_size"
    with mock.patch.dict(shared.opts.data_labels, {key: shared.OptionInfo(5, "Model cache size")}), \
            mock.patch.dict(shared.opts.data, {key: 0}):
        api_inst.options_model = models.options_response_model()
        assert key in api_inst.options_model.model_fields
        assert api_inst.options_model.model_validate(shared.opts.data).control_net_model_cache_size == 0
        assert client.post("/sdapi/v1/options", json={key: 2.0}).status_code == 200
        assert shared.opts.data[key] == 2 and type(shared.opts.data[key]) is int
    checks["ControlNet accepts cache size zero and exposes the setting after late registration"] = True

    # Implicit img2img references share the same slots as explicit inputs.
    from fastapi import HTTPException
    for cls, option, recipe, maximum in (("QwenImage21", "qwen21_do_reference", "qwen21_edit", 16),
                                         ("Krea2", "krea2_do_reference", "qwen_edit_plus", 3)):
        descriptor = types.SimpleNamespace(cls=cls)
        with mock.patch.object(family_controls, "effective", return_value=(None, descriptor, None)):
            req = types.SimpleNamespace(override_settings={option: True}, init_images=["input"], recipes={},
                                        reference_images=["reference"] * maximum)
            try:
                api._validate_input_references(req)
            except HTTPException as error:
                assert error.status_code == 422 and str(maximum) in error.detail
            else:
                raise AssertionError(f"{cls} accepted too many reference images")
            req.recipes[recipe] = False
            api._validate_input_references(req)
            req.recipes.clear()
            req.override_settings[option] = False
            api._validate_input_references(req)
            req.reference_images.pop()
            req.override_settings[option] = True
            api._validate_input_references(req)
    checks["reference limits account for the first input, overrides and recipe opt-out"] = True

    # Frozen setting -> 403 BEFORE checkpoint load on both --freeze-specific-settings and --freeze-settings-in-sections
    checkpoint_load_calls = 0

    def spy_set(k, v, is_api=False, run_callbacks=True):
        nonlocal checkpoint_load_calls
        if k == "sd_model_checkpoint":
            checkpoint_load_calls += 1
        setattr(shared.opts, k, v)
        return True

    with mock.patch.object(shared, "config_filename", cfg_file), \
         mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": "ckpt_a", "sd_vae": "Automatic", "samples_format": "png", "show_progress_in_title": True}, clear=False), \
         mock.patch.object(shared.cmd_opts, "freeze_specific_settings", "samples_format", create=True), \
         mock.patch.object(sd_models, "checkpoint_aliases", aliases), \
         mock.patch.object(sd_models.model_data, "sd_model", types.SimpleNamespace(sd_checkpoint_info=ckpt_a)), \
         mock.patch.object(family_controls, "role_error", return_value=None):
        r_frozen_normal = client.post("/sdapi/v1/options", json={"show_progress_in_title": False, "samples_format": "jpg"})
        after_frozen_normal = (shared.opts.data.get("show_progress_in_title"), shared.opts.data.get("samples_format"))

        with mock.patch.object(shared.opts, "set", side_effect=spy_set):
            r_frozen_ckpt = client.post("/sdapi/v1/options", json={"sd_model_checkpoint": "ckpt_b", "sd_vae": "None", "samples_format": "jpg"})
        after_frozen_ckpt = (
            shared.opts.data.get("sd_model_checkpoint"),
            shared.opts.data.get("sd_vae"),
            shared.opts.data.get("samples_format"),
        )

    samples_section_key = shared.opts.data_labels["samples_format"].section[0]
    with mock.patch.object(shared, "config_filename", cfg_file), \
         mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": "ckpt_a", "sd_vae": "Automatic", "samples_format": "png"}, clear=False), \
         mock.patch.object(shared.cmd_opts, "freeze_settings_in_sections", samples_section_key, create=True), \
         mock.patch.object(sd_models, "checkpoint_aliases", aliases), \
         mock.patch.object(sd_models.model_data, "sd_model", types.SimpleNamespace(sd_checkpoint_info=ckpt_a)), \
         mock.patch.object(family_controls, "role_error", return_value=None), \
         mock.patch.object(shared.opts, "set", side_effect=spy_set):
        r_frozen_section = client.post("/sdapi/v1/options", json={"sd_model_checkpoint": "ckpt_b", "sd_vae": "None", "samples_format": "jpg"})
        after_frozen_section = (
            shared.opts.data.get("sd_model_checkpoint"),
            shared.opts.data.get("sd_vae"),
            shared.opts.data.get("samples_format"),
        )

    with mock.patch.object(shared, "config_filename", cfg_file), \
         mock.patch.object(shared.cmd_opts, "freeze_settings", True, create=True):
        r_frozen_save = client.post("/sdapi/v1/options", json={})

    checks["POST /sdapi/v1/options rejects frozen specific/section settings with 403 before triggering any checkpoint load"] = (
        r_frozen_normal.status_code == 403
        and after_frozen_normal == (True, "png")
        and r_frozen_ckpt.status_code == 403
        and after_frozen_ckpt == ("ckpt_a", "Automatic", "png")
        and r_frozen_section.status_code == 403
        and after_frozen_section == ("ckpt_a", "Automatic", "png")
        and checkpoint_load_calls == 0
        and r_frozen_save.status_code == 403
    )

    hidden_info = shared.OptionInfo("", "hidden", component_args={"visible": False}, section=("test-frozen", "Test frozen"))
    with mock.patch.object(shared, "config_filename", cfg_file), \
         mock.patch.dict(shared.opts.data_labels, {"test_hidden_opt": hidden_info}), \
         mock.patch.dict(shared.opts.data, {"outdir_samples": "", "temp_dir": "", "show_progress_in_title": True}, clear=False), \
         mock.patch.object(shared.cmd_opts, "hide_ui_dir_config", True, create=True), \
         mock.patch.object(shared.cmd_opts, "freeze_settings_in_sections", "test-frozen", create=True):
        r_ignored = client.post(
            "/sdapi/v1/options",
            json={
                "test_hidden_opt": "x",
                "outdir_samples": "/tmp/elsewhere",
                "temp_dir": "/tmp/other_tmp",
                "show_progress_in_title": False,
            },
        )
        after_ignored = (
            shared.opts.data.get("test_hidden_opt"),
            shared.opts.data.get("outdir_samples"),
            shared.opts.data.get("temp_dir"),
            shared.opts.data.get("show_progress_in_title"),
        )
    checks["POST /sdapi/v1/options ignores hidden and --hide-ui-dir-config restricted options with 200 and applies the rest"] = (
        r_ignored.status_code == 200
        and after_ignored == (None, "", "", False)
    )

    # POST /sdapi/v1/threed/run rejects unknown sampler / scheduler with 422 before running tool
    from PIL import Image
    from modules_forge import three_d_tools

    buf = BytesIO()
    Image.new("RGB", (8, 8), (120, 140, 160)).save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    seen_3d_calls = []

    def fake_run_hy(*args, **kwargs):
        seen_3d_calls.append((kwargs.get("sampler_name"), kwargs.get("scheduler")))
        return ("/tmp/out.glb", b"glb", None, {"ok": True})

    with mock.patch.object(three_d_tools, "run_hunyuan3d", side_effect=fake_run_hy):
        r_3d_bad_sampler_a2 = client.post("/sdapi/v1/threed/run", json={"tool": "hunyuan3d", "image": img_b64, "sampler_name": "Euler A2"})
        r_3d_bad_sampler_junk = client.post("/sdapi/v1/threed/run", json={"tool": "hunyuan3d", "image": img_b64, "sampler_name": "garbage"})
        r_3d_bad_sched = client.post("/sdapi/v1/threed/run", json={"tool": "hunyuan3d", "image": img_b64, "scheduler": "Align Your Steps"})
        r_3d_valid = client.post("/sdapi/v1/threed/run", json={"tool": "hunyuan3d", "image": img_b64, "sampler_name": "DPM++ 2M", "scheduler": "Karras"})

    checks["POST /sdapi/v1/threed/run returns 422 on unknown sampler/scheduler and passes validated names to runner"] = (
        r_3d_bad_sampler_a2.status_code == 422
        and r_3d_bad_sampler_junk.status_code == 422
        and r_3d_bad_sched.status_code == 422
        and r_3d_valid.status_code == 200
        and seen_3d_calls == [("dpmpp_2m", "karras")]
    )

    # POST /sdapi/v1/options returns 422 (instead of 500) when sd_text_encoder='Automatic' cannot resolve
    # for the active native diffusion model, while preserving the previous setting and allowing compatible pairs.
    from modules import sd_text_encoder
    from modules_forge import role_loader

    fake_flux_info = types.SimpleNamespace(
        filename=os.path.join(data, "models", "Stable-diffusion", "flux-2-klein-4b.safetensors"),
        model_name="flux-2-klein-4b",
        title="flux-2-klein-4b.safetensors",
    )
    fake_classic_info = types.SimpleNamespace(
        filename=os.path.join(data, "models", "Stable-diffusion", "classic_sdxl.safetensors"),
        model_name="classic_sdxl",
        title="classic_sdxl.safetensors",
    )
    fake_flux_family = types.SimpleNamespace(name="Flux2", label="Flux2", roles={"text_encoder": None}, sampling_mode="native")
    fake_flux_model = types.SimpleNamespace(sd_checkpoint_info=fake_flux_info, family=fake_flux_family)
    fake_te_opt = types.SimpleNamespace(label="TE: qwen_3_4b", model_name="qwen_3_4b")
    te_callback_calls = 0

    def _fail_if_called():
        nonlocal te_callback_calls
        te_callback_calls += 1
        raise RuntimeError("should not run callback when Automatic TE cannot resolve")

    def _fake_native(path):
        return fake_flux_family if path == fake_flux_info.filename else None

    te_opt_info = shared.opts.data_labels["sd_text_encoder"]
    ckpt_opt_info = shared.opts.data_labels["sd_model_checkpoint"]
    with mock.patch.object(shared, "config_filename", cfg_file), \
         mock.patch.object(sd_models.model_data, "sd_model", fake_flux_model), \
         mock.patch.dict(sd_models.checkpoint_aliases, {fake_flux_info.title: fake_flux_info, fake_classic_info.title: fake_classic_info}, clear=False), \
         mock.patch.object(sd_text_encoder, "text_encoder_options", [fake_te_opt]), \
         mock.patch.object(role_loader, "native_diffusion_model", side_effect=_fake_native), \
         mock.patch.object(role_loader, "automatic_text_encoder_option", return_value=None), \
         mock.patch.object(te_opt_info, "onchange", _fail_if_called), \
         mock.patch.object(ckpt_opt_info, "onchange", lambda: None), \
         mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": fake_flux_info.title, "sd_text_encoder": fake_te_opt.label}, clear=False):
        r_auto_missing = client.post("/sdapi/v1/options", json={"sd_text_encoder": "Automatic"})
        kept_after_422 = shared.opts.data.get("sd_text_encoder")
        r_manual_ok = client.post("/sdapi/v1/options", json={"sd_text_encoder": fake_te_opt.label})
        r_pair_classic = client.post(
            "/sdapi/v1/options",
            json={"sd_model_checkpoint": fake_classic_info.title, "sd_text_encoder": "Automatic"},
        )
        after_pair_classic = (shared.opts.data.get("sd_model_checkpoint"), shared.opts.data.get("sd_text_encoder"))

    checks["POST /sdapi/v1/options returns 422 on unresolvable Automatic TE without mutating or calling reload, and allows paired switch"] = (
        r_auto_missing.status_code == 422
        and "Flux2 needs a text encoder" in r_auto_missing.json().get("detail", "")
        and kept_after_422 == fake_te_opt.label
        and te_callback_calls == 0
        and r_manual_ok.status_code == 200
        and r_pair_classic.status_code == 200
        and after_pair_classic == (fake_classic_info.title, "Automatic")
    )

    # POST /sdapi/v1/upscale/run distinguishes omitted fields from invalid values (0, bool, null, [], "") with 422
    from modules_forge import sr_tools

    upscale_calls = []

    def fake_seedvr2(src, **kwargs):
        upscale_calls.append(kwargs)
        return ([Image.new("RGB", (8, 8), (1, 2, 3))], None, {"ok": True})

    base_upscale = {"tool": "seedvr2", "image": img_b64}
    bad_upscale_cases = [
        {"fps": 0},
        {"fps": "0"},
        {"fps": -5},
        {"fps": False},
        {"fps": True},
        {"fps": []},
        {"fps": ""},
        {"fps": "abc"},
        {"fps": "nan"},
        {"fps": None},
        {"steps": None},
        {"steps": 0},
        {"steps": True},
        {"steps": 1.5},
        {"steps": "test"},
        {"scale": None},
        {"scale": 0},
        {"scale": -2},
        {"scale": False},
        {"scale": "nan"},
    ]
    with mock.patch.object(sr_tools, "run_seedvr2", side_effect=fake_seedvr2):
        bad_statuses = [client.post("/sdapi/v1/upscale/run", json={**base_upscale, **extra}).status_code for extra in bad_upscale_cases]
        calls_after_bad = len(upscale_calls)
        r_up_default = client.post("/sdapi/v1/upscale/run", json=base_upscale)
        r_up_fps_int = client.post("/sdapi/v1/upscale/run", json={**base_upscale, "fps": 24, "steps": 2, "scale": 1.5})
        r_up_fps_frac = client.post("/sdapi/v1/upscale/run", json={**base_upscale, "fps": 23.976})

    checks["POST /sdapi/v1/upscale/run rejects invalid fps/steps/scale values with 422 before calling runner and accepts omitted/valid values"] = (
        all(code == 422 for code in bad_statuses)
        and calls_after_bad == 0
        and r_up_default.status_code == 200
        and r_up_fps_int.status_code == 200
        and r_up_fps_frac.status_code == 200
        and len(upscale_calls) == 3
        and upscale_calls[1]["steps"] == 2
        and upscale_calls[1]["scale"] == 1.5
    )

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_checks(data)
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_api_extensions():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
