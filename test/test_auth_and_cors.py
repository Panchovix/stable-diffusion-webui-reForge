"""Standalone CPU regression tests for Gradio 6 WebUI auth cookies, API exception headers, and CORS filtering."""

from __future__ import annotations

import base64
import contextlib
import importlib
import io
import os
import subprocess
import sys
import tempfile
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks() -> dict[str, bool]:
    import urllib.error
    import gradio as gr
    from fastapi import HTTPException
    from fastapi.testclient import TestClient
    from gradio.routes import App
    from modules import initialize_util, shared, sysinfo, ui, ui_extra_networks
    from modules.api import api as api_module

    checks: dict[str, bool] = {}

    def _build_app(auth_pairs=None, with_api_middleware=True):
        with gr.Blocks() as demo:
            gr.Textbox(label="probe")
        if auth_pairs is not None:
            demo.auth = auth_pairs
        app = App.create_app(demo)
        initialize_util.strip_gradio_cors(app)
        initialize_util.configure_cors_middleware(app)
        app.build_middleware_stack()
        ui.setup_ui_api(app)
        ui_extra_networks.add_pages_to_demo(app)
        if with_api_middleware:
            api_module.api_middleware(app)
            app.build_middleware_stack()
        return demo, app

    # 1. Gradio 6 --gradio-auth: cookie_id-suffixed cookie authenticates /internal/sysinfo and /sd_extra_networks/*
    demo1, app1 = _build_app(auth_pairs=[("alice", "s3cret")], with_api_middleware=True)
    with mock.patch.object(shared, "demo", demo1), \
         mock.patch.object(shared.cmd_opts, "gradio_auth", "alice:s3cret", create=True), \
         mock.patch.object(shared.cmd_opts, "gradio_auth_path", None, create=True), \
         mock.patch.object(shared.cmd_opts, "api_auth", None, create=True), \
         mock.patch.object(ui.sysinfo, "get", return_value='{"ok": true}'):
        client = TestClient(app1, base_url="http://lan-rig.local:7860")
        r_unauth = client.get("/internal/sysinfo")
        r_en_unauth = client.get("/sd_extra_networks/metadata?page=lora&item=missing")
        r_login = client.post("/login", data={"username": "alice", "password": "s3cret"})
        has_prefixed_cookie = any(k.startswith("access-token-") for k in client.cookies.keys())
        r_cookie = client.get("/internal/sysinfo")
        r_en_cookie = client.get("/sd_extra_networks/metadata?page=lora&item=missing")

        basic_ok_hdr = "Basic " + base64.b64encode(b"alice:s3cret").decode("ascii")
        basic_bad_hdr = "Basic " + base64.b64encode(b"alice:wrong").decode("ascii")
        anon = TestClient(app1, base_url="http://lan-rig.local:7860")
        r_basic_ok = anon.get("/internal/sysinfo", headers={"Authorization": basic_ok_hdr})
        r_basic_bad = anon.get("/internal/sysinfo", headers={"Authorization": basic_bad_hdr})

    checks["require_webui_auth accepts Gradio 6 cookie_id session cookies and Basic auth under --gradio-auth"] = (
        r_unauth.status_code == 401
        and "www-authenticate" not in {k.lower() for k in r_unauth.headers.keys()}
        and r_en_unauth.status_code == 401
        and r_login.status_code == 200
        and has_prefixed_cookie
        and r_cookie.status_code == 200
        and r_en_cookie.status_code != 401
        and r_basic_ok.status_code == 200
        and r_basic_bad.status_code == 401
    )

    # 2. --gradio-auth-path file credentials behave identically
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tf:
        tf.write("bob:pass99\n")
        auth_file = tf.name
    try:
        demo2, app2 = _build_app(auth_pairs=[("bob", "pass99")], with_api_middleware=False)
        with mock.patch.object(shared, "demo", demo2), \
             mock.patch.object(shared.cmd_opts, "gradio_auth", None, create=True), \
             mock.patch.object(shared.cmd_opts, "gradio_auth_path", auth_file, create=True), \
             mock.patch.object(shared.cmd_opts, "api_auth", None, create=True), \
             mock.patch.object(ui.sysinfo, "get", return_value='{"ok": true}'):
            client2 = TestClient(app2)
            r2_unauth = client2.get("/internal/sysinfo")
            r2_login = client2.post("/login", data={"username": "bob", "password": "pass99"})
            r2_cookie = client2.get("/internal/sysinfo")
        checks["require_webui_auth works with --gradio-auth-path and omits Basic popup header without --api"] = (
            r2_unauth.status_code == 401
            and "www-authenticate" not in {k.lower() for k in r2_unauth.headers.keys()}
            and r2_login.status_code == 200
            and r2_cookie.status_code == 200
        )
    finally:
        os.unlink(auth_file)

    # 3. --api-auth alone does NOT block WebUI routes; api_middleware preserves HTTPException headers but ignores foreign exception .headers
    demo3, app3 = _build_app(auth_pairs=None, with_api_middleware=True)

    @app3.get("/_test/basic-challenge")
    def _basic_challenge():
        raise HTTPException(status_code=401, detail="API auth required", headers={"WWW-Authenticate": "Basic"})

    @app3.get("/_test/foreign-headers-error")
    def _foreign_headers_error():
        raise urllib.error.HTTPError(
            "http://remote.example/resource",
            404,
            "Not Found",
            {"Content-Length": "9999", "Set-Cookie": "upstream=evil", "X-Upstream": "leak"},
            None,
        )

    with mock.patch.object(shared, "demo", demo3), \
         mock.patch.object(shared.cmd_opts, "gradio_auth", None, create=True), \
         mock.patch.object(shared.cmd_opts, "gradio_auth_path", None, create=True), \
         mock.patch.object(shared.cmd_opts, "api_auth", "apiuser:apipass", create=True), \
         mock.patch.object(ui.sysinfo, "get", return_value='{"ok": true}'):
        client3 = TestClient(app3)
        r3_sysinfo = client3.get("/internal/sysinfo")
        r3_en = client3.get("/sd_extra_networks/metadata?page=lora&item=missing")
        r3_hdr = client3.get("/_test/basic-challenge")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            r3_foreign = client3.get("/_test/foreign-headers-error")
        r3_foreign_hdrs = {k.lower() for k in r3_foreign.headers.keys()}
        r3_foreign_json = r3_foreign.json()

    checks["--api-auth alone leaves WebUI routes open, api_middleware preserves HTTPException headers and ignores non-HTTPException .headers"] = (
        r3_sysinfo.status_code == 200
        and r3_en.status_code != 401
        and r3_hdr.status_code == 401
        and r3_hdr.headers.get("www-authenticate") == "Basic"
        and r3_foreign.status_code == 500
        and r3_foreign_json.get("error") == "HTTPError"
        and "set-cookie" not in r3_foreign_hdrs
        and "x-upstream" not in r3_foreign_hdrs
    )

    # 4. initialize_util.strip_gradio_cors strips Gradio 6 CustomCORSMiddleware so arbitrary Origin is NOT reflected on LAN host
    with gr.Blocks() as raw_demo:
        gr.Textbox(label="cors-probe")
    raw_app = App.create_app(raw_demo)
    ui.setup_ui_api(raw_app)
    had_custom_cors = any(x.cls.__name__ == "CustomCORSMiddleware" for x in raw_app.user_middleware)
    unstripped_client = TestClient(raw_app, base_url="http://192.168.1.50:7860")
    r_unstripped_evil = unstripped_client.get("/internal/ping", headers={"Origin": "https://evil.example"})

    initialize_util.strip_gradio_cors(raw_app)
    with mock.patch.object(shared.cmd_opts, "cors_allow_origins", None, create=True), \
         mock.patch.object(shared.cmd_opts, "cors_allow_origins_regex", None, create=True):
        raw_app.middleware_stack = None
        initialize_util.configure_cors_middleware(raw_app)
        raw_app.build_middleware_stack()
        cors_client = TestClient(raw_app, base_url="http://192.168.1.50:7860")
        r_evil = cors_client.get("/internal/ping", headers={"Origin": "https://evil.example"})
        r_preflight = cors_client.options(
            "/internal/ping",
            headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"},
        )

    # Also check explicit --cors-allow-origins still works
    with gr.Blocks() as allow_demo:
        gr.Textbox(label="cors-allow-probe")
    allow_app = App.create_app(allow_demo)
    initialize_util.strip_gradio_cors(allow_app)
    with mock.patch.object(shared.cmd_opts, "cors_allow_origins", "https://trusted.example", create=True), \
         mock.patch.object(shared.cmd_opts, "cors_allow_origins_regex", None, create=True):
        initialize_util.configure_cors_middleware(allow_app)
        allow_app.middleware_stack = None
        allow_app.build_middleware_stack()
        ui.setup_ui_api(allow_app)
        allow_client = TestClient(allow_app, base_url="http://192.168.1.50:7860")
        r_trusted = allow_client.get("/internal/ping", headers={"Origin": "https://trusted.example"})
        r_untrusted = allow_client.get("/internal/ping", headers={"Origin": "https://evil.example"})

    with open(os.path.join(ROOT, "webui.py"), "r", encoding="utf-8") as f:
        webui_src = f.read()

    checks["initialize_util.strip_gradio_cors strips Gradio 6 CustomCORSMiddleware so arbitrary origins are not reflected on non-localhost hosts"] = (
        had_custom_cors
        and r_unstripped_evil.headers.get("access-control-allow-origin") == "https://evil.example"
        and not any(x.cls.__name__ == "CustomCORSMiddleware" for x in raw_app.user_middleware)
        and "initialize_util.strip_gradio_cors(app)" in webui_src
        and r_evil.status_code == 200
        and "access-control-allow-origin" not in {k.lower() for k in r_evil.headers.keys()}
        and r_preflight.status_code == 400
        and r_trusted.headers.get("access-control-allow-origin") == "https://trusted.example"
        and "access-control-allow-origin" not in {k.lower() for k in r_untrusted.headers.keys()}
    )

    # 5. sysinfo redacts --api-auth/--gradio-auth/--ngrok/--ngrok-options (including repeated abbreviations and =value) and excludes COMMANDLINE_ARGS
    import json
    fake_argv = [
        "launch.py",
        "--api",
        "--api-au",
        "first_api:first_abbr_pass",
        "--api-au=first_eq:first_eq_pass",
        "--api-auth",
        "sep_api:sep_pass",
        "--api-auth=eq_api:eq_pass",
        "--api-au=abbr_api:abbr_pass",
        "--gradio-auth",
        "sep_g:sep_gpass",
        "--gradio-auth=eq_g:eq_gpass",
        "--gradio-auth-path",
        "/tmp/sep_auth.txt",
        "--gradio-auth-path=/tmp/auth.txt",
        "--gradio-auth-p=/tmp/abbr_auth.txt",
        "--ngrok",
        "ng_tok_1",
        "--ngrok-options",
        '{"basic_auth":"ng_u:ng_pass"}',
        "--ngrok-o={\"authtoken\":\"ng_tok_2\"}",
        "--tls-keyfile",
        "/tmp/sep_priv.key",
        "--tls-keyfile=/tmp/eq_priv.key",
        "--tls-key=/tmp/abbr_priv.key",
        "--tls-keyfile-password",
        "tls_pass_1",
        "--ngrok-region",
        "us",
    ]
    with mock.patch.object(sys, "argv", fake_argv), \
         mock.patch.object(sysinfo.shared_cmd_options.cmd_opts, "api_auth", "abbr_api:abbr_pass", create=True), \
         mock.patch.object(sysinfo.shared_cmd_options.cmd_opts, "gradio_auth", "sep_g:sep_gpass", create=True), \
         mock.patch.object(sysinfo.shared_cmd_options.cmd_opts, "gradio_auth_path", "/tmp/sep_auth.txt", create=True), \
         mock.patch.object(sysinfo.shared_cmd_options.cmd_opts, "ngrok", "ng_tok_1", create=True), \
         mock.patch.object(sysinfo.shared_cmd_options.cmd_opts, "tls_keyfile", "/tmp/sep_priv.key", create=True), \
         mock.patch.object(sysinfo.shared_cmd_options.cmd_opts, "tls_keyfile_password", "tls_pass_1", create=True), \
         mock.patch.dict(os.environ, {"COMMANDLINE_ARGS": "--api --api-auth env_u:env_secret --gradio-auth=env_g:env_gsecret"}):
        redacted_argv = sysinfo.get_argv()
        env_info = sysinfo.get_environment()
        with mock.patch.object(sysinfo, "get_packages", return_value=[]), \
             mock.patch.object(sysinfo, "get_torch_sysinfo", return_value={}), \
             mock.patch.object(sysinfo, "get_extensions", return_value=[]), \
             mock.patch.object(sysinfo, "get_config", return_value={}):
            sysinfo_dict = sysinfo.get_dict()

    full_serialized = json.dumps(sysinfo_dict)
    all_secrets = (
        "first_abbr_pass",
        "first_eq_pass",
        "sep_pass",
        "eq_pass",
        "abbr_pass",
        "sep_gpass",
        "eq_gpass",
        "/tmp/sep_auth.txt",
        "/tmp/auth.txt",
        "/tmp/abbr_auth.txt",
        "ng_tok_1",
        "ng_pass",
        "ng_tok_2",
        "/tmp/sep_priv.key",
        "/tmp/eq_priv.key",
        "/tmp/abbr_priv.key",
        "tls_pass_1",
        "env_secret",
        "env_gsecret",
    )
    checks["sysinfo redacts auth, ngrok, and tls-keyfile flags (including repeated abbreviations) and does not leak COMMANDLINE_ARGS in Environment"] = (
        redacted_argv == [
            "launch.py",
            "--api",
            "--api-au",
            "<hidden>",
            "--api-au=<hidden>",
            "--api-auth",
            "<hidden>",
            "--api-auth=<hidden>",
            "--api-au=<hidden>",
            "--gradio-auth",
            "<hidden>",
            "--gradio-auth=<hidden>",
            "--gradio-auth-path",
            "<hidden>",
            "--gradio-auth-path=<hidden>",
            "--gradio-auth-p=<hidden>",
            "--ngrok",
            "<hidden>",
            "--ngrok-options",
            "<hidden>",
            "--ngrok-o=<hidden>",
            "--tls-keyfile",
            "<hidden>",
            "--tls-keyfile=<hidden>",
            "--tls-key=<hidden>",
            "--tls-keyfile-password",
            "<hidden>",
            "--ngrok-region",
            "us",
        ]
        and "COMMANDLINE_ARGS" not in env_info
        and "COMMANDLINE_ARGS" not in sysinfo_dict.get("Environment", {})
        and all(secret not in full_serialized for secret in all_secrets)
    )

    # 6. /sdapi/v1/cmd-flags redacts tls_keyfile and tls_keyfile_password
    from modules.api import api as api_mod
    with mock.patch.object(shared.cmd_opts, "tls_keyfile", "/tmp/secret_priv.key", create=True), \
         mock.patch.object(shared.cmd_opts, "tls_keyfile_password", "secret_pw", create=True):
        cmd_flags_out = api_mod.Api.get_cmd_flags(None)
    checks["API get_cmd_flags redacts tls_keyfile and tls_keyfile_password"] = (
        cmd_flags_out.get("tls_keyfile") == "***"
        and cmd_flags_out.get("tls_keyfile_password") == "***"
    )

    # 7. launch_utils.list_extensions and list_extensions_builtin ignore non-directory files (e.g. put extensions here.txt)
    from modules import launch_utils
    with tempfile.TemporaryDirectory() as ext_td:
        ext_dir = os.path.join(ext_td, "extensions")
        builtin_dir = os.path.join(ext_td, "extensions-builtin")
        os.makedirs(os.path.join(ext_dir, "real_ext"))
        os.makedirs(os.path.join(builtin_dir, "real_builtin"))
        with open(os.path.join(ext_dir, "put extensions here.txt"), "w", encoding="utf8") as fh:
            fh.write("placeholder\n")
        with open(os.path.join(builtin_dir, "README.txt"), "w", encoding="utf8") as fh:
            fh.write("readme\n")
        absent_cfg = os.path.join(ext_td, "absent.json")
        with mock.patch.object(launch_utils, "extensions_dir", ext_dir), \
             mock.patch.object(launch_utils, "extensions_builtin_dir", builtin_dir):
            listed_ext = launch_utils.list_extensions(absent_cfg)
            listed_builtin = launch_utils.list_extensions_builtin(absent_cfg)
    checks["launch_utils.list_extensions and list_extensions_builtin return only extension directories"] = (
        listed_ext == ["real_ext"] and listed_builtin == ["real_builtin"]
    )

    return checks


def main() -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as td:
        sys.argv = [
            os.path.join(ROOT, "launch.py"),
            "--always-cpu",
            "--skip-prepare-environment",
            "--data-dir",
            td,
            "--no-download-sd-model",
        ]
        importlib.import_module("modules.launch_utils")
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_checks()

    for name, ok in checks.items():
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_auth_and_cors():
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
