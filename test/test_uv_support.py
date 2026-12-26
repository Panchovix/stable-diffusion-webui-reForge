import base64
import contextlib
import hashlib
import importlib.metadata
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import types
import zipfile
from pathlib import Path
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _make_dummy_wheel(dest_dir: str, name: str = "dummy_uv_test_pkg", version: str = "0.1.0", requires=()) -> str:
    dist_info = f"{name}-{version}.dist-info"
    wheel_path = os.path.join(dest_dir, f"{name}-{version}-py3-none-any.whl")
    files = {
        f"{name}/__init__.py": f'__version__ = "{version}"\nVALUE = 42\n'.encode("utf-8"),
        f"{dist_info}/METADATA": (
            f"Metadata-Version: 2.1\nName: {name.replace('_', '-')}\nVersion: {version}\n"
            + "".join(f"Requires-Dist: {requirement}\n" for requirement in requires)
        ).encode("utf-8"),
        f"{dist_info}/WHEEL": (
            "Wheel-Version: 1.0\nGenerator: test_uv_support\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        ).encode("utf-8"),
    }
    record_lines = []
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, data in files.items():
            zf.writestr(rel, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
            record_lines.append(f"{rel},sha256={digest},{len(data)}")
        record_path = f"{dist_info}/RECORD"
        record_lines.append(f"{record_path},,")
        zf.writestr(record_path, ("\n".join(record_lines) + "\n").encode("utf-8"))
    return wheel_path


def _check_torch_installers(venv_py, wheel_dir, uv, env):
    """Resolve only local, metadata-only test wheels inside the disposable venv."""
    installed = {"torch": "2.15.0+cpu", "torchvision": "0.29.2+cpu", "torchaudio": "2.15.0"}
    wheels = [_make_dummy_wheel(wheel_dir, name, version) for name, version in installed.items()]
    for name, version in installed.items():
        _make_dummy_wheel(wheel_dir, name, version.split("+")[0] + "+cu134")
    _make_dummy_wheel(wheel_dir, "torch", "2.16.0")
    for name in ("via_pip", "via_uv", "via_launch"):
        _make_dummy_wheel(wheel_dir, name, requires=tuple(installed))
    _make_dummy_wheel(wheel_dir, "incompatible", requires=["torch>=2.16.0"])

    ext = Path(wheel_dir).parent / "extension with spaces"
    ext.mkdir()
    env = {
        **env, "USE_UV": "1", "UV_BIN": uv, "UV_NO_INDEX": "1", "PIP_NO_INDEX": "1",
        "UV_FIND_LINKS": Path(wheel_dir).as_uri(), "PIP_FIND_LINKS": Path(wheel_dir).as_uri(),
        "PIP_DISABLE_PIP_VERSION_CHECK": "1", "WEBUI_LAUNCH_LIVE_OUTPUT": "0",
    }
    subprocess.run([uv, "pip", "install", "--python", venv_py, *wheels], env=env, check=True, timeout=30)
    (ext / "constraints.txt").write_text("via-launch==0.1.0\n", encoding="utf-8")
    (ext / "install.py").write_text(
        """import os, subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-U", "--upgrade-strategy=eager", "via-pip"])
subprocess.check_call([os.environ["UV_BIN"], "pip", "install", "--python", sys.executable, "-U", "via-uv"])
""", encoding="utf-8")
    driver = """
import importlib.metadata as meta
import json
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import launch
from modules import launch_utils
ext = Path(sys.argv[2])
expected = json.loads(sys.argv[3])
launch.run_extension_installer(ext)
for name in ("via-pip", "via-uv"):
    assert meta.version(name) == "0.1.0"
# UI callbacks can run outside install.py and pass their own constraints.
launch.run_pip(f'install -U -c "{ext / "constraints.txt"}" via-launch', live=False)
assert meta.version("via-launch") == "0.1.0"
for cmd in (
    "install incompatible",
    f'install --isolated --no-index -f "{ext.parent / "wheels"}" torch==2.16.0',
    "uninstall -y TorchVision",
):
    try:
        launch.run_pip(cmd, live=False)
    except RuntimeError as exc:
        assert "torch" in str(exc).lower(), str(exc)
    else:
        raise AssertionError(f"Expected a Torch conflict for {cmd}")
for name, version in expected.items():
    assert meta.version(name) == version, name
# The launcher's intentional build selection remains independent of extension pins.
launch_utils._run_torch_command("pip install --no-deps torch==2.16.0", live=False)
assert meta.version("torch") == "2.16.0"
"""
    proc = subprocess.run(
        [venv_py, "-I", "-B", "-c", driver, ROOT, str(ext), json.dumps(installed)],
        cwd=ROOT, env=env, text=True, capture_output=True, timeout=80,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.count("falling back to pip") == 2, proc.stdout


def _check_eol_and_ascii(rel_path: str, expect_crlf: bool, require_ascii: bool = False) -> bool:
    raw = Path(os.path.join(ROOT, rel_path)).read_bytes()
    crlf = raw.count(b"\r\n")
    lf_only = raw.count(b"\n") - crlf
    if expect_crlf:
        eol_ok = crlf > 0 and lf_only == 0
    else:
        eol_ok = crlf == 0 and lf_only > 0
    ascii_ok = (not require_ascii) or all(b < 128 for b in raw)
    return eol_ok and ascii_ok


def run_checks():
    sys.path.insert(0, ROOT)
    from modules import cmd_args, launch_utils, sysinfo

    checks = {}

    # 1. CLI flag --use-uv and activation precedence (USE_UV vs --use-uv, USE_UV=0 forces pip)
    parsed_default, _ = cmd_args.parser.parse_known_args([])
    parsed_flag, _ = cmd_args.parser.parse_known_args(["--use-uv"])
    args_off = types.SimpleNamespace(**{**vars(launch_utils.args), "use_uv": False})
    args_on = types.SimpleNamespace(**{**vars(launch_utils.args), "use_uv": True})

    with mock.patch.object(launch_utils, "args", args_off):
        act_default = launch_utils.use_uv_enabled({})
        act_truthy = all(launch_utils.use_uv_enabled({"USE_UV": v}) for v in ("1", "true", "TRUE", "yes", "On"))
        act_falsy = all(not launch_utils.use_uv_enabled({"USE_UV": v}) for v in ("0", "false", "FALSE", "no", "off"))
        act_garbage = not launch_utils.use_uv_enabled({"USE_UV": "maybe"})

    with mock.patch.object(launch_utils, "args", args_on):
        act_cli = launch_utils.use_uv_enabled({})
        act_cli_overridden = all(
            not launch_utils.use_uv_enabled({"USE_UV": v}) for v in ("0", "false", "no", "off")
        )

    checks["--use-uv CLI flag and USE_UV env precedence (USE_UV=0/false/no/off forces pip even with --use-uv)"] = (
        parsed_default.use_uv is False
        and parsed_flag.use_uv is True
        and act_default is False
        and act_truthy
        and act_falsy
        and act_garbage
        and act_cli is True
        and act_cli_overridden
        and {"USE_UV", "UV_BIN", "UV"}.issubset(sysinfo.environment_whitelist)
    )

    # 2. find_uv binary detection and UV_BIN / UV overrides
    with tempfile.TemporaryDirectory() as tmp:
        fake_uv = os.path.join(tmp, "custom-uv")
        Path(fake_uv).write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        os.chmod(fake_uv, 0o755)
        with mock.patch.object(launch_utils.shutil, "which", return_value="/usr/bin/uv"):
            found_default = launch_utils.find_uv({})
            found_uv_bin = launch_utils.find_uv({"UV_BIN": fake_uv})
            found_uv_alt = launch_utils.find_uv({"UV": fake_uv})
            found_precedence = launch_utils.find_uv({"UV_BIN": fake_uv, "UV": "/nonexistent/uv"})
        with mock.patch.object(launch_utils.shutil, "which", return_value=None):
            found_missing_override = launch_utils.find_uv({"UV_BIN": "/definitely/missing/uv"})
            found_missing_path = launch_utils.find_uv({})

    checks["find_uv resolves PATH and respects UV_BIN > UV overrides without silent wrong fallback"] = (
        found_default == "/usr/bin/uv"
        and found_uv_bin == fake_uv
        and found_uv_alt == fake_uv
        and found_precedence == fake_uv
        and found_missing_override is None
        and found_missing_path is None
    )

    # 3. Command translation: install, --prefer-binary strip, -I/--ignore-installed -> --reinstall, --python, --extra-index-url, INDEX_URL
    uv_exe = "/usr/bin/uv"
    py_exe = "/opt/my venv/bin/python"

    t_basic = launch_utils.translate_pip_to_uv(
        "install --prefer-binary requests==2.32.3",
        uv_exe,
        python_exe=py_exe,
        index_url_override="",
        env={},
        is_windows=False,
    )
    toks_basic = shlex.split(t_basic)

    t_torch = launch_utils.translate_pip_to_uv(
        "install torch==2.15.0 torchvision==0.29.2 --extra-index-url https://download.pytorch.org/whl/cu134",
        uv_exe,
        python_exe=py_exe,
        index_url_override="https://mirror.example/simple",
        env={},
        append_index_url=False,
        is_windows=False,
    )
    toks_torch = shlex.split(t_torch)

    t_torch_custom_strat = launch_utils.translate_pip_to_uv(
        "install torch==2.15.0 --extra-index-url=https://download.pytorch.org/whl/cu134 --index-strategy first-index",
        uv_exe,
        python_exe=py_exe,
        index_url_override="",
        env={},
        is_windows=False,
    )
    toks_torch_strat = shlex.split(t_torch_custom_strat)

    t_xformers = launch_utils.translate_pip_to_uv(
        "install -U -I --no-deps --index-url https://download.pytorch.org/whl/cu134 xformers==0.0.36 mslk==1.4.0",
        uv_exe,
        python_exe=py_exe,
        index_url_override="https://mirror.example/simple",
        env={},
        is_windows=False,
    )
    toks_xformers = shlex.split(t_xformers)

    t_with_index = launch_utils.translate_pip_to_uv(
        "install wheel",
        uv_exe,
        python_exe=py_exe,
        index_url_override="https://mirror.example/simple",
        env={},
        is_windows=False,
    )
    toks_with_index = shlex.split(t_with_index)

    t_uninstall = launch_utils.translate_pip_to_uv(
        "uninstall -y gradio_rangeslider",
        uv_exe,
        python_exe=py_exe,
        index_url_override="https://mirror.example/simple",
        env={},
        is_windows=False,
    )
    toks_uninstall = shlex.split(t_uninstall)

    t_list = launch_utils.translate_pip_to_uv("list", uv_exe, python_exe=py_exe, index_url_override="https://m", env={}, is_windows=False)
    t_freeze = launch_utils.translate_pip_to_uv("freeze", uv_exe, python_exe=py_exe, index_url_override="https://m", env={}, is_windows=False)

    t_unsupported_sub = launch_utils.translate_pip_to_uv("download requests", uv_exe, python_exe=py_exe, env={}, is_windows=False)
    t_unsupported_shell = launch_utils.translate_pip_to_uv("install foo && echo hi", uv_exe, python_exe=py_exe, env={}, is_windows=False)
    t_unbalanced = launch_utils.translate_pip_to_uv('install "unterminated', uv_exe, python_exe=py_exe, env={}, is_windows=False)

    t_win = launch_utils.translate_pip_to_uv(
        r'install -r "C:\Users\Pancho\My Repo\requirements_versions.txt" "setuptools<81"',
        r"C:\Program Files\uv\uv.exe",
        python_exe=r"C:\Users\Pancho\venv\Scripts\python.exe",
        index_url_override="",
        env={},
        is_windows=True,
    )

    checks["translate_pip_to_uv strips --prefer-binary/-y, maps -I->--reinstall, injects --python/--index-strategy, handles Windows paths & rejects unsupported commands"] = (
        toks_basic == [uv_exe, "pip", "install", "--python", py_exe, "requests==2.32.3"]
        and "--prefer-binary" not in toks_basic
        and "--index-strategy" in toks_torch
        and "unsafe-best-match" in toks_torch
        and "--index-url" not in toks_torch
        and toks_torch_strat.count("--index-strategy") == 1
        and "first-index" in toks_torch_strat
        and "-I" not in toks_xformers
        and "--reinstall" in toks_xformers
        and toks_xformers.count("--index-url") == 1
        and "https://download.pytorch.org/whl/cu134" in toks_xformers
        and "--index-url" in toks_with_index
        and "https://mirror.example/simple" in toks_with_index
        and toks_uninstall == [uv_exe, "pip", "uninstall", "--python", py_exe, "gradio_rangeslider"]
        and shlex.split(t_list) == [uv_exe, "pip", "list", "--python", py_exe]
        and shlex.split(t_freeze) == [uv_exe, "pip", "freeze", "--python", py_exe]
        and t_unsupported_sub is None
        and t_unsupported_shell is None
        and t_unbalanced is None
        and r'"C:\Program Files\uv\uv.exe"' in t_win
        and r'"C:\Users\Pancho\My Repo\requirements_versions.txt"' in t_win
        and '"setuptools<81"' in t_win
    )

    # 4. PIP_CONSTRAINT -> UV_CONSTRAINT propagation in _build_uv_env, run_pip, run_extension_installer, and prepare_environment
    built_env = launch_utils._build_uv_env(
        {
            "PIP_CONSTRAINT": "file:///tmp/a.txt file:///tmp/b.txt",
            "UV_CONSTRAINT": "file:///tmp/b.txt file:///tmp/c.txt",
            "PIP_EXTRA_INDEX_URL": "https://download.pytorch.org/whl/cu134",
        }
    )
    constraint_merge_ok = (
        built_env["UV_CONSTRAINT"] == "file:///tmp/b.txt file:///tmp/c.txt file:///tmp/a.txt"
        and built_env["UV_EXTRA_INDEX_URL"] == "https://download.pytorch.org/whl/cu134"
    )

    req_uri = Path(os.path.join(ROOT, "requirements_versions.txt")).resolve().as_uri()
    run_calls = []

    def _capture_run(cmd, desc=None, errdesc=None, custom_env=None, live=launch_utils.default_command_live):
        run_calls.append((cmd, desc, custom_env, live))
        return ""

    base_uv_args = types.SimpleNamespace(
        **{
            **vars(launch_utils.args),
            "use_uv": True,
            "skip_install": False,
            "reinstall_torch": False,
            "skip_torch_cuda_test": True,
            "skip_python_version_check": True,
            "use_ipex": False,
            "xformers": False,
            "reinstall_xformers": False,
            "ngrok": False,
            "update_check": False,
            "update_all_extensions": False,
        }
    )
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("USE_UV", "UV_BIN", "UV", "TORCH_COMMAND", "TORCH_INDEX_URL", "PIP_CONSTRAINT", "UV_CONSTRAINT", "OPENCLIP_PACKAGE", "REQS_FILE")
    }
    installed = set()

    def _fake_is_installed(pkg):
        return pkg in installed

    def _fake_run_prep(cmd, desc=None, errdesc=None, custom_env=None, live=launch_utils.default_command_live):
        run_calls.append((cmd, desc, custom_env, live))
        if "torch==" in cmd:
            installed.update({"torch", "torchvision"})
        if "wheel" in cmd:
            installed.add("wheel")
        if "CLIP" in cmd:
            installed.add("clip")
        if "-r " in cmd or "open-clip-torch" in cmd:
            installed.add("open_clip")
        return ""

    with (
        mock.patch.dict(os.environ, clean_env, clear=True),
        mock.patch.object(launch_utils, "args", base_uv_args),
        mock.patch.object(launch_utils, "find_uv", return_value="/usr/bin/uv"),
        mock.patch.object(launch_utils, "is_installed", side_effect=_fake_is_installed),
        mock.patch.object(launch_utils, "needs_legacy_torch", return_value=False),
        mock.patch.object(launch_utils, "_heal_python313_numpy"),
        mock.patch.object(launch_utils, "requirements_met", return_value=False),
        mock.patch.object(launch_utils, "run_extensions_installers"),
        mock.patch.object(launch_utils, "run", side_effect=_fake_run_prep),
        mock.patch.object(launch_utils.importlib.metadata, "distribution", side_effect=importlib.metadata.PackageNotFoundError),
        mock.patch.object(launch_utils.importlib.metadata, "version", side_effect=importlib.metadata.PackageNotFoundError),
    ):
        launch_utils.prepare_environment()

    torch_uv_cmd, torch_uv_desc, torch_uv_env, torch_uv_live = run_calls[0]
    torch_uv_tokens = shlex.split(torch_uv_cmd)

    ext_calls = []
    with tempfile.TemporaryDirectory() as tmp_ext:
        Path(os.path.join(tmp_ext, "install.py")).write_text("pass\n", encoding="utf-8")
        with (
            mock.patch.dict(os.environ, clean_env, clear=True),
            mock.patch.object(launch_utils, "args", base_uv_args),
            mock.patch.object(launch_utils, "run", side_effect=lambda cmd, **kw: (ext_calls.append((cmd, kw)), "")[1]),
        ):
            launch_utils.run_extension_installer(tmp_ext)

    ext_env = ext_calls[0][1].get("custom_env") or {}
    checks["PIP_CONSTRAINT->UV_CONSTRAINT, TORCH_COMMAND uv routing, and extension USE_UV/UV_CONSTRAINT propagation work"] = (
        constraint_merge_ok
        and torch_uv_desc == "Installing torch and torchvision"
        and torch_uv_live is True
        and torch_uv_tokens[:3] == ["/usr/bin/uv", "pip", "install"]
        and "--python" in torch_uv_tokens
        and "--index-strategy" in torch_uv_tokens
        and "unsafe-best-match" in torch_uv_tokens
        and "--extra-index-url" in torch_uv_tokens
        and req_uri in (torch_uv_env or {}).get("PIP_CONSTRAINT", "")
        and req_uri in (torch_uv_env or {}).get("UV_CONSTRAINT", "")
        and ext_env.get("USE_UV") == "1"
        and req_uri in ext_env.get("PIP_CONSTRAINT", "")
        and req_uri in ext_env.get("UV_CONSTRAINT", "")
    )

    # 5. Graceful fallback when uv is missing, when uv pip fails, when USE_UV=0, and skip_install no-op
    fb_missing_calls = []
    with (
        mock.patch.dict(os.environ, {**clean_env, "USE_UV": "1"}, clear=True),
        mock.patch.object(launch_utils, "args", args_off),
        mock.patch.object(launch_utils, "find_uv", return_value=None),
        mock.patch.object(launch_utils, "run", side_effect=lambda cmd, **kw: (fb_missing_calls.append(cmd), "")[1]),
    ):
        launch_utils.run_pip("install foo==1.0", "foo", live=False)

    fb_error_calls = []

    def _fail_uv_then_ok(cmd, **kw):
        fb_error_calls.append(cmd)
        if cmd.startswith("/usr/bin/uv "):
            raise RuntimeError("Error code: 2\nstderr: error: unexpected argument '--no-warn-script-location' found")
        return "ok"

    with (
        mock.patch.dict(os.environ, {**clean_env, "USE_UV": "1"}, clear=True),
        mock.patch.object(launch_utils, "args", args_off),
        mock.patch.object(launch_utils, "find_uv", return_value="/usr/bin/uv"),
        mock.patch.object(launch_utils, "run", side_effect=_fail_uv_then_ok),
    ):
        fb_res = launch_utils.run_pip("install --no-warn-script-location foo==1.0", "foo", live=False)

    forced_pip_calls = []
    with (
        mock.patch.dict(os.environ, {**clean_env, "USE_UV": "0"}, clear=True),
        mock.patch.object(launch_utils, "args", args_on),
        mock.patch.object(launch_utils, "find_uv", return_value="/usr/bin/uv"),
        mock.patch.object(launch_utils, "run", side_effect=lambda cmd, **kw: (forced_pip_calls.append(cmd), "")[1]),
    ):
        launch_utils.run_pip("install foo==1.0", "foo", live=False)

    skip_calls = []
    args_skip = types.SimpleNamespace(**{**vars(launch_utils.args), "use_uv": True, "skip_install": True})
    with (
        mock.patch.dict(os.environ, {**clean_env, "USE_UV": "1"}, clear=True),
        mock.patch.object(launch_utils, "args", args_skip),
        mock.patch.object(launch_utils, "run", side_effect=lambda cmd, **kw: (skip_calls.append(cmd), "")[1]),
    ):
        launch_utils.run_pip("install foo==1.0", "foo", live=False)

    checks["run_pip falls back to python -m pip when uv is absent or fails, respects USE_UV=0 and --skip-install"] = (
        len(fb_missing_calls) == 1
        and "-m pip install foo==1.0 --prefer-binary" in fb_missing_calls[0]
        and len(fb_error_calls) == 2
        and fb_error_calls[0].startswith("/usr/bin/uv pip install ")
        and "-m pip install --no-warn-script-location foo==1.0 --prefer-binary" in fb_error_calls[1]
        and fb_res == "ok"
        and len(forced_pip_calls) == 1
        and "-m pip install foo==1.0 --prefer-binary" in forced_pip_calls[0]
        and skip_calls == []
    )

    # 6. Real end-to-end uv smoke test: uv venv --seed + local dummy wheel install + constraint enforcement + unsupported-flag pip fallback + uninstall
    real_uv = shutil.which("uv")
    assert real_uv, "uv binary must be available on PATH for end-to-end smoke test"
    with tempfile.TemporaryDirectory() as tmp:
        venv_dir = os.path.join(tmp, "venv")
        wheel_dir = os.path.join(tmp, "wheels")
        os.makedirs(wheel_dir, exist_ok=True)
        whl_path = _make_dummy_wheel(wheel_dir, "dummy_uv_test_pkg", "0.1.0")

        create_proc = subprocess.run(
            [real_uv, "venv", "--python", sys.executable, "--seed", venv_dir],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert create_proc.returncode == 0, create_proc.stdout + create_proc.stderr
        venv_py = os.path.join(venv_dir, "Scripts" if os.name == "nt" else "bin", "python.exe" if os.name == "nt" else "python")

        # Seeded pip must exist inside the venv
        pip_ver = subprocess.run(
            [venv_py, "-m", "pip", "--version"],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True,
            text=True,
            timeout=30,
        )
        seeded_pip_ok = pip_ver.returncode == 0 and "pip" in pip_ver.stdout.lower()

        e2e_env = {**clean_env, "CUDA_VISIBLE_DEVICES": "", "USE_UV": "1", "PATH": os.environ.get("PATH", "")}
        with (
            mock.patch.dict(os.environ, e2e_env, clear=True),
            mock.patch.object(launch_utils, "python", venv_py),
            mock.patch.object(launch_utils, "index_url", ""),
            mock.patch.object(launch_utils, "args", args_off),
        ):
            # 6a. Install local dummy wheel via launch_utils.run_pip (with --prefer-binary stripped by translator)
            launch_utils.run_pip(f'install --no-index --prefer-binary "{whl_path}"', "dummy wheel", live=False)
            imp_ok = subprocess.run(
                [venv_py, "-c", "import dummy_uv_test_pkg; assert dummy_uv_test_pkg.VALUE == 42 and dummy_uv_test_pkg.__version__ == '0.1.0'"],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                capture_output=True,
                text=True,
            ).returncode == 0

            # 6b. Uninstall via launch_utils.run_pip (strips -y cleanly)
            launch_utils.run_pip("uninstall -y dummy-uv-test-pkg", "dummy wheel", live=False)
            uninstalled_ok = subprocess.run(
                [venv_py, "-c", "import dummy_uv_test_pkg"],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                capture_output=True,
                text=True,
            ).returncode != 0

            # 6c. PIP_CONSTRAINT with spaces (as file:// URI) is enforced by uv itself via UV_CONSTRAINT
            spaced_dir = os.path.join(tmp, "dir with spaces")
            os.makedirs(spaced_dir, exist_ok=True)
            c_file = Path(os.path.join(spaced_dir, "constraints.txt"))
            c_file.write_text("dummy-uv-test-pkg==9.9.9\n", encoding="utf-8")
            c_env = {**e2e_env, "PIP_CONSTRAINT": c_file.resolve().as_uri()}
            constraint_rejected = False
            c_out = io.StringIO()
            with contextlib.redirect_stdout(c_out):
                try:
                    launch_utils.run_pip(f'install --no-index "{whl_path}"', "constrained wheel", live=False, custom_env=c_env)
                except RuntimeError:
                    constraint_rejected = True
            uv_enforced_constraint = "uv pip failed" in c_out.getvalue() and "9.9.9" in c_out.getvalue()

            # Matching constraint installs cleanly via uv without falling back to pip
            c_ok_file = Path(os.path.join(spaced_dir, "constraints_ok.txt"))
            c_ok_file.write_text("dummy-uv-test-pkg==0.1.0\n", encoding="utf-8")
            c_ok_env = {**e2e_env, "PIP_CONSTRAINT": c_ok_file.resolve().as_uri()}
            c_ok_out = io.StringIO()
            with contextlib.redirect_stdout(c_ok_out):
                launch_utils.run_pip(f'install --no-index "{whl_path}"', "matching constrained wheel", live=False, custom_env=c_ok_env)
            uv_matching_ok = "falling back to pip" not in c_ok_out.getvalue()
            launch_utils.run_pip("uninstall -y dummy-uv-test-pkg", "dummy wheel", live=False)

            # 6d. Unsupported pip-only flag (--no-warn-script-location) fails uv pip and falls back to seeded venv pip
            fb_out = io.StringIO()
            with contextlib.redirect_stdout(fb_out):
                launch_utils.run_pip(f'install --no-index --no-warn-script-location "{whl_path}"', "fallback wheel", live=False)
            fallback_installed_ok = (
                "falling back to pip" in fb_out.getvalue()
                and subprocess.run(
                    [venv_py, "-c", "import dummy_uv_test_pkg; assert dummy_uv_test_pkg.VALUE == 42"],
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                    capture_output=True,
                    text=True,
                ).returncode == 0
            )

        _check_torch_installers(venv_py, wheel_dir, real_uv, clean_env)
        checks["extension installers preserve installed Torch builds in pip, uv, and pip fallback"] = True

    checks["end-to-end uv venv --seed + run_pip local wheel install, uninstall, UV_CONSTRAINT enforcement, and live pip fallback"] = (
        seeded_pip_ok and imp_ok and uninstalled_ok and constraint_rejected and uv_enforced_constraint and uv_matching_ok and fallback_installed_ok
    )

    # 7. Launcher scripts syntax, shell detection logic, and exact EOL / ASCII checks
    bash_ok = all(
        subprocess.run(["bash", "-n", os.path.join(ROOT, s)], cwd=ROOT).returncode == 0
        for s in ("webui.sh", "webui-user.sh")
    )

    # Verify the exact bash USE_UV / --use-uv detection logic from webui.sh
    webui_sh_text = Path(os.path.join(ROOT, "webui.sh")).read_text(encoding="utf-8")
    snippet_start = webui_sh_text.index("use_uv=0")
    snippet_end = webui_sh_text.index('uv_cmd="${UV_BIN:-${UV:-uv}}"')
    detect_snippet = webui_sh_text[snippet_start:snippet_end] + '\necho "$use_uv"\n'

    def _run_sh_detect(env_extra, cli_args=()):
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), **env_extra}
        proc = subprocess.run(["bash", "-c", detect_snippet, "webui.sh", *cli_args], env=env, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        return proc.stdout.strip()

    sh_detect_ok = (
        _run_sh_detect({}) == "0"
        and _run_sh_detect({"USE_UV": "1"}) == "1"
        and _run_sh_detect({"USE_UV": "True"}) == "1"
        and _run_sh_detect({"USE_UV": "0", "COMMANDLINE_ARGS": "--use-uv"}, ("--use-uv",)) == "0"
        and _run_sh_detect({"USE_UV": "false"}, ("--use-uv",)) == "0"
        and _run_sh_detect({"COMMANDLINE_ARGS": "--xformers --use-uv"}) == "1"
        and _run_sh_detect({}, ("--listen", "--use-uv")) == "1"
    )

    webui_bat_text = Path(os.path.join(ROOT, "webui.bat")).read_text(encoding="utf-8")
    webui_user_bat_text = Path(os.path.join(ROOT, "webui-user.bat")).read_text(encoding="utf-8")
    eol_ok = (
        _check_eol_and_ascii("modules/launch_utils.py", expect_crlf=True)
        and _check_eol_and_ascii("modules/cmd_args.py", expect_crlf=True)
        and _check_eol_and_ascii("modules/sysinfo.py", expect_crlf=True)
        and _check_eol_and_ascii("README.md", expect_crlf=True)
        and _check_eol_and_ascii("webui.bat", expect_crlf=True, require_ascii=True)
        and _check_eol_and_ascii("webui-user.bat", expect_crlf=True, require_ascii=True)
        and _check_eol_and_ascii("webui.sh", expect_crlf=False)
        and _check_eol_and_ascii("webui-user.sh", expect_crlf=False)
        and _check_eol_and_ascii("docs/advanced_install.md", expect_crlf=False)
        and _check_eol_and_ascii("test/test_uv_support.py", expect_crlf=False)
    )

    checks["webui.sh bash -n + detection matrix, webui.bat/webui-user.bat ASCII+CRLF, and uniform EOLs across all touched files"] = (
        bash_ok
        and sh_detect_ok
        and '--seed "${venv_dir}"' in webui_sh_text
        and '--seed "%VENV_DIR%"' in webui_bat_text
        and "USE_UV" in webui_bat_text
        and "UV_BIN" in webui_bat_text
        and "USE_UV" in webui_user_bat_text
        and eol_ok
    )

    return checks


def main():
    checks = run_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_uv_support():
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
