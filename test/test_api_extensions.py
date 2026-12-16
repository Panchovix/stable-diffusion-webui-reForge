import importlib
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_git_extension(data):
    import git

    path = os.path.join(data, "extensions", "git-extension")
    os.makedirs(path)
    repo = git.Repo.init(path)
    with open(os.path.join(path, "README.md"), "w") as f:
        f.write("x\n")
    repo.index.add(["README.md"])
    author = git.Actor("test", "test@example.com")
    commit = repo.index.commit("init", author=author, committer=author)
    repo.create_remote("origin", "https://example.com/git-extension")
    return commit


def run_checks(data):
    # GitPython gives the commit date as an int, the response model declares a str
    from fastapi import Body, FastAPI
    from fastapi.testclient import TestClient

    from modules import sd_models, shared
    from modules.api import api, models
    from modules_forge import args_parser, family_controls

    commit = make_git_extension(data)
    app = FastAPI()
    api_inst = types.SimpleNamespace()
    app.add_api_route("/sdapi/v1/extensions", lambda: api.Api.get_extensions_list(None), methods=["GET"], response_model=list[models.ExtensionItem])
    app.add_api_route("/sdapi/v1/cmd-flags", lambda: api.Api.get_cmd_flags(api_inst), methods=["GET"], response_model=models.FlagsModel)
    app.add_api_route("/sdapi/v1/options", lambda req=Body(...): api.Api.set_config(api_inst, req), methods=["POST"])
    client = TestClient(app, raise_server_exceptions=False)

    response = client.get("/sdapi/v1/extensions")
    items = [item for item in response.json() if item.get("name") == "git-extension"] if response.status_code == 200 else []
    checks = {
        "GET /sdapi/v1/extensions answers 200 with a git extension": response.status_code == 200,
        "the git extension is listed with its commit hash": len(items) == 1 and items[0]["commit_hash"] == commit.hexsha,
        "commit_date is the commit timestamp as a string": len(items) == 1 and items[0]["commit_date"] == str(commit.committed_date),
    }

    # GET /sdapi/v1/cmd-flags handles multi-dir lists, Path, PerformanceFeature lists, nullable ints/bools, and ngrok_options redaction
    orig_ngrok_opts = {"authtoken": "secret_token", "basic_auth": "user:secret_pass"}
    with mock.patch.object(shared.cmd_opts, "ckpt_dir", "/tmp/ckpts_primary", create=True), \
         mock.patch.object(shared.cmd_opts, "diffusion_models_dir", ["/tmp/dm1", "/tmp/dm2"], create=True), \
         mock.patch.object(shared.cmd_opts, "controlnet_dir", Path("/tmp/cn_models"), create=True), \
         mock.patch.object(shared.cmd_opts, "fast", [args_parser.PerformanceFeature.Fp16Accumulation, args_parser.PerformanceFeature.AutoTune], create=True), \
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
    direct_path_model = models.FlagsModel.model_validate({**flags_body, "controlnet_dir": Path("/tmp/cn_models")})
    checks["GET /sdapi/v1/cmd-flags validates multi-dir, Path, PerformanceFeature, nullable int/bool, and redacts ngrok_options"] = (
        flags_resp.status_code == 200
        and flags_body.get("ckpt_dir") == "/tmp/ckpts_primary"
        and flags_body.get("diffusion_models_dir") == ["/tmp/dm1", "/tmp/dm2"]
        and flags_body.get("controlnet_dir") == "/tmp/cn_models"
        and flags_body.get("fast") == ["fp16_accumulation", "autotune"]
        and flags_body.get("default_device") == 1
        and flags_body.get("reserve_vram") == 1.5
        and flags_body.get("disable_tls_verify") is False
        and all(flags_body.get(k) == "***" for k in ("api_auth", "gradio_auth", "gradio_auth_path", "ngrok"))
        and flags_direct.get("tls_keyfile_password") == "***"
        and flags_body.get("ngrok_options") == {"authtoken": "***", "basic_auth": "***"}
        and orig_ngrok_opts == {"authtoken": "secret_token", "basic_auth": "user:secret_pass"}
        and direct_path_model.controlnet_dir == Path("/tmp/cn_models")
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

    # Frozen setting -> 403 + rollback on both normal and checkpoint_switching paths
    with mock.patch.object(shared, "config_filename", cfg_file), \
         mock.patch.dict(shared.opts.data, {"sd_model_checkpoint": "ckpt_a", "sd_vae": "Automatic", "samples_format": "png", "show_progress_in_title": True}, clear=False), \
         mock.patch.object(shared.cmd_opts, "freeze_specific_settings", "samples_format", create=True), \
         mock.patch.object(sd_models, "checkpoint_aliases", aliases), \
         mock.patch.object(sd_models.model_data, "sd_model", types.SimpleNamespace(sd_checkpoint_info=ckpt_a)), \
         mock.patch.object(family_controls, "role_error", return_value=None):
        r_frozen_normal = client.post("/sdapi/v1/options", json={"show_progress_in_title": False, "samples_format": "jpg"})
        after_frozen_normal = (shared.opts.data.get("show_progress_in_title"), shared.opts.data.get("samples_format"))

        def switch_then_freeze_set(k, v, is_api=False, run_callbacks=True):
            setattr(shared.opts, k, v)
            return True

        with mock.patch.object(shared.opts, "set", side_effect=switch_then_freeze_set):
            r_frozen_ckpt = client.post("/sdapi/v1/options", json={"sd_model_checkpoint": "ckpt_b", "sd_vae": "None", "samples_format": "jpg"})
        after_frozen_ckpt = (
            shared.opts.data.get("sd_model_checkpoint"),
            shared.opts.data.get("sd_vae"),
            shared.opts.data.get("samples_format"),
        )

    with mock.patch.object(shared, "config_filename", cfg_file), \
         mock.patch.object(shared.cmd_opts, "freeze_settings", True, create=True):
        r_frozen_save = client.post("/sdapi/v1/options", json={})

    checks["POST /sdapi/v1/options handles frozen settings with 403 and full rollback"] = (
        r_frozen_normal.status_code == 403
        and after_frozen_normal == (True, "png")
        and r_frozen_ckpt.status_code == 403
        and after_frozen_ckpt == ("ckpt_a", "Automatic", "png")
        and r_frozen_save.status_code == 403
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
