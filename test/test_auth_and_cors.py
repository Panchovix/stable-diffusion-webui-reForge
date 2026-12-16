"""Standalone CPU regression tests for Gradio 6 WebUI auth cookies, API exception headers, and CORS filtering."""

from __future__ import annotations

import base64
import importlib
import os
import subprocess
import sys
import tempfile
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks() -> dict[str, bool]:
    import gradio as gr
    from fastapi import HTTPException
    from fastapi.testclient import TestClient
    from gradio.routes import App
    from modules import initialize_util, shared, ui, ui_extra_networks
    from modules.api import api as api_module

    checks: dict[str, bool] = {}

    def _build_app(auth_pairs=None, with_api_middleware=True):
        with gr.Blocks() as demo:
            gr.Textbox(label="probe")
        if auth_pairs is not None:
            demo.auth = auth_pairs
        app = App.create_app(demo)
        app.user_middleware = [
            x for x in app.user_middleware
            if x.cls.__name__ not in ("CORSMiddleware", "CustomCORSMiddleware")
        ]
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

    # 3. --api-auth alone does NOT block WebUI routes, and api_middleware preserves HTTPException headers
    demo3, app3 = _build_app(auth_pairs=None, with_api_middleware=True)

    @app3.get("/_test/basic-challenge")
    def _basic_challenge():
        raise HTTPException(status_code=401, detail="API auth required", headers={"WWW-Authenticate": "Basic"})

    with mock.patch.object(shared, "demo", demo3), \
         mock.patch.object(shared.cmd_opts, "gradio_auth", None, create=True), \
         mock.patch.object(shared.cmd_opts, "gradio_auth_path", None, create=True), \
         mock.patch.object(shared.cmd_opts, "api_auth", "apiuser:apipass", create=True), \
         mock.patch.object(ui.sysinfo, "get", return_value='{"ok": true}'):
        client3 = TestClient(app3)
        r3_sysinfo = client3.get("/internal/sysinfo")
        r3_en = client3.get("/sd_extra_networks/metadata?page=lora&item=missing")
        r3_hdr = client3.get("/_test/basic-challenge")

    checks["--api-auth alone leaves WebUI routes open and api_middleware preserves HTTPException headers"] = (
        r3_sysinfo.status_code == 200
        and r3_en.status_code != 401
        and r3_hdr.status_code == 401
        and r3_hdr.headers.get("www-authenticate") == "Basic"
    )

    # 4. Gradio 6 CustomCORSMiddleware is stripped by webui.py filter; arbitrary Origin is NOT reflected on LAN host
    with gr.Blocks() as raw_demo:
        gr.Textbox(label="cors-probe")
    raw_app = App.create_app(raw_demo)
    had_custom_cors = any(x.cls.__name__ == "CustomCORSMiddleware" for x in raw_app.user_middleware)
    filtered_mw = [x for x in raw_app.user_middleware if x.cls.__name__ not in ("CORSMiddleware", "CustomCORSMiddleware")]
    raw_app.user_middleware = filtered_mw
    with mock.patch.object(shared.cmd_opts, "cors_allow_origins", None, create=True), \
         mock.patch.object(shared.cmd_opts, "cors_allow_origins_regex", None, create=True):
        initialize_util.configure_cors_middleware(raw_app)
        raw_app.middleware_stack = None
        raw_app.build_middleware_stack()
        ui.setup_ui_api(raw_app)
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
    allow_app.user_middleware = [
        x for x in allow_app.user_middleware
        if x.cls.__name__ not in ("CORSMiddleware", "CustomCORSMiddleware")
    ]
    with mock.patch.object(shared.cmd_opts, "cors_allow_origins", "https://trusted.example", create=True), \
         mock.patch.object(shared.cmd_opts, "cors_allow_origins_regex", None, create=True):
        initialize_util.configure_cors_middleware(allow_app)
        allow_app.middleware_stack = None
        allow_app.build_middleware_stack()
        ui.setup_ui_api(allow_app)
        allow_client = TestClient(allow_app, base_url="http://192.168.1.50:7860")
        r_trusted = allow_client.get("/internal/ping", headers={"Origin": "https://trusted.example"})
        r_untrusted = allow_client.get("/internal/ping", headers={"Origin": "https://evil.example"})

    # Verify webui.py actually strips CustomCORSMiddleware
    with open(os.path.join(ROOT, "webui.py"), "r", encoding="utf-8") as f:
        webui_src = f.read()

    checks["Gradio 6 CustomCORSMiddleware is stripped so arbitrary origins are not reflected on non-localhost hosts"] = (
        had_custom_cors
        and not any(x.cls.__name__ == "CustomCORSMiddleware" for x in filtered_mw)
        and "CustomCORSMiddleware" in webui_src
        and r_evil.status_code == 200
        and "access-control-allow-origin" not in {k.lower() for k in r_evil.headers.keys()}
        and r_preflight.status_code == 400
        and r_trusted.headers.get("access-control-allow-origin") == "https://trusted.example"
        and "access-control-allow-origin" not in {k.lower() for k in r_untrusted.headers.keys()}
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
