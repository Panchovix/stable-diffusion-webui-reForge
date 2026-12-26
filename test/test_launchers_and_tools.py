import builtins
import importlib.util
import inspect
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_text(rel_path):
    with open(os.path.join(ROOT, rel_path), encoding="utf-8") as f:
        return f.read()


def load_module(name, rel_path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_checks():
    checks = {}

    # 1. comfy_sync.py nofam-regex
    nofam = subprocess.run(
        [sys.executable, "-B", os.path.join(ROOT, "tools", "comfy_sync.py"), "nofam-regex"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    pattern = nofam.stdout.strip()
    compiled = re.compile(pattern) if nofam.returncode == 0 and pattern else None
    checks["tools/comfy_sync.py nofam-regex emits valid regex with Flux2 and QwenImage"] = (
        nofam.returncode == 0
        and compiled is not None
        and bool(compiled.search("Flux2"))
        and bool(compiled.search("QwenImage"))
    )

    # 1b. patches/comfy tracked patches integrity
    patches_dir = os.path.join(ROOT, "patches", "comfy")
    patch_files = sorted(f for f in os.listdir(patches_dir) if f.endswith(".patch")) if os.path.isdir(patches_dir) else []
    patches_valid = bool(patch_files) and all(
        "diff --git a/comfy/" in read_text(os.path.join("patches", "comfy", pf))
        and "b/comfy/" in read_text(os.path.join("patches", "comfy", pf))
        for pf in patch_files
    )
    checks["patches/comfy tracks clean unified diffs targeting only comfy/"] = patches_valid

    # 2. role_oracle.ram_guard fallback via psutil when /proc/meminfo is missing
    role_oracle = load_module("role_oracle_tested", "tools/role_oracle.py")
    with tempfile.TemporaryDirectory() as tmp:
        st_path = os.path.join(tmp, "tiny.safetensors")
        hdr = json.dumps({"w": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]}}).encode("utf-8")
        with open(st_path, "wb") as f:
            f.write(struct.pack("<Q", len(hdr)))
            f.write(hdr)
            f.write(b"\x00" * 64)

        real_open = builtins.open

        def fake_open(path, *args, **kwargs):
            if path == "/proc/meminfo":
                raise FileNotFoundError(path)
            return real_open(path, *args, **kwargs)

        fake_psutil = types.SimpleNamespace(
            virtual_memory=lambda: types.SimpleNamespace(available=16 * (2**30))
        )
        with mock.patch.object(builtins, "open", side_effect=fake_open), mock.patch.dict(sys.modules, {"psutil": fake_psutil}):
            res = role_oracle.ram_guard([st_path], margin_gb=4)
            too_high = False
            try:
                role_oracle.ram_guard([st_path], margin_gb=32)
            except SystemExit:
                too_high = True
    checks["role_oracle.ram_guard falls back to psutil when /proc/meminfo is absent"] = (
        res == {"estimado_gb": 0.0, "disponible_gb": 16.0} and too_high
    )

    # 3. Shell launchers syntax & content
    sh_scripts = ("webui.sh", "webui-user.sh", "webui-macos-env.sh")
    syntax_ok = all(
        subprocess.run(["bash", "-n", os.path.join(ROOT, s)], cwd=ROOT).returncode == 0
        for s in sh_scripts
    )
    webui_sh = read_text("webui.sh")
    accel_false = subprocess.run(
        ["bash", "-c", 'ACCELERATE="False"; if [[ "${ACCELERATE}" == "True" ]]; then echo YES; else echo NO; fi'],
        capture_output=True,
        text=True,
    )
    checks["shell launchers pass bash -n and webui.sh drops dead A1111/ROCm/Navi1/ACCELERATE bugs"] = (
        syntax_ok
        and "AUTOMATIC1111/stable-diffusion-webui.git" not in webui_sh
        and "https://github.com/Panchovix/stable-diffusion-webui-reForge.git" in webui_sh
        and "RX 5000 series GPUs python version" not in webui_sh
        and "; pip install" not in webui_sh
        and "rocm6.4" in webui_sh
        and '[[ "${ACCELERATE}" == "True" ]]' in webui_sh
        and accel_false.stdout.strip() == "NO"
    )

    # 4. webui-macos-env.sh & webui-user.sh
    macos_sh = read_text("webui-macos-env.sh")
    user_sh = read_text("webui-user.sh")
    checks["webui-macos-env.sh and webui-user.sh remove obsolete pins and flags"] = (
        "--use-cpu interrogate" not in macos_sh
        and "torch==2.1.0" not in macos_sh
        and "torch==2.3.1" not in macos_sh
        and "torch==2.4.0" not in macos_sh
        and "stable-diffusion-webui-reForge" in user_sh
        and "K_DIFFUSION_PACKAGE" not in user_sh
        and "GFPGAN_PACKAGE" not in user_sh
    )

    # 5. webui.bat fixes
    webui_bat = read_text("webui.bat")
    show_stderr_block = webui_bat.split("\n:show_stderr", 1)[1].split("\n:endofscript", 1)[0]
    checks["webui.bat fixes ACCELERATE condition, %* forwarding, and show_stderr jump"] = (
        'if /I "%ACCELERATE%" == "True" goto :accelerate' in webui_bat
        and "%ACCELERATE% launch --num_cpu_threads_per_process=6 launch.py %*" in webui_bat
        and "goto :show_stderr" not in show_stderr_block
        and "goto :endofscript" in show_stderr_block
    )

    # 6. modules/launch_utils.py
    sys.path.insert(0, ROOT)
    launch_utils = load_module("launch_utils_tested", "modules/launch_utils.py")
    vc_src = inspect.getsource(launch_utils.version_check)
    pyv_src = inspect.getsource(launch_utils.check_python_version)
    prep_src = inspect.getsource(launch_utils.prepare_environment)
    checks["launch_utils.py updates version_check repo, drops v1.0.0-pre link, keeps xpu index-url, widens CFLAGS to 3.13"] = (
        "Panchovix/stable-diffusion-webui-reForge/branches/main" in vc_src
        and "AUTOMATIC1111/stable-diffusion-webui/branches/master" not in vc_src
        and "v1.0.0-pre" not in pyv_src
        and "--index-url {torch_index_url}" in prep_src
        and "sys.version_info >= (3, 13)" in prep_src
    )

    # 7. modules/errors.py version floor
    errors = load_module("errors_tested", "modules/errors.py")
    warned_versions = []
    with mock.patch.object(errors, "print_error_explanation", side_effect=warned_versions.append):
        for ver in ("2.6.0", "2.7.0", "2.15.0"):
            with mock.patch.dict(
                sys.modules,
                {
                    "modules": types.SimpleNamespace(shared=types.SimpleNamespace(xformers_available=False)),
                    "modules.shared": types.SimpleNamespace(xformers_available=False),
                    "torch": types.SimpleNamespace(__version__=ver),
                    "gradio": types.SimpleNamespace(__version__="6.33.0"),
                },
                clear=False,
            ):
                errors.check_versions()
    checks["errors.check_versions enforces torch >= 2.7.0 without false positives"] = (
        len(warned_versions) == 1 and "2.7.0" in warned_versions[0]
    )

    # 8. test/test_extras.py endpoints
    extras = load_module("test_extras_tested", "test/test_extras.py")
    posted_urls = []
    with mock.patch.object(
        extras.requests,
        "post",
        side_effect=lambda url, **kw: (posted_urls.append(url), types.SimpleNamespace(status_code=200))[1],
    ):
        extras.test_png_info_performed("http://localhost:7860", "abc")
        extras.test_interrogate_performed("http://localhost:7860", "abc")
    checks["test/test_extras.py calls /sdapi/v1/png-info and /sdapi/v1/interrogate"] = (
        posted_urls == ["http://localhost:7860/sdapi/v1/png-info", "http://localhost:7860/sdapi/v1/interrogate"]
    )

    # 9. requirements.txt alignment
    reqs = {line.strip() for line in read_text("requirements.txt").splitlines() if line.strip()}
    expected_reqs = {
        "setuptools>=77.0.3,<81",
        'pillow<11; python_version < "3.13"',
        'pillow>=11.3.0,<12; python_version >= "3.13" and python_version < "3.15"',
        'pillow>=13.0.0,<14; python_version >= "3.15"',
        'numpy<2; python_version < "3.13"',
        'numpy>=2,<3; python_version >= "3.13"',
        "gradio==6.33.0",
        "comfy-aimdo",
        "comfy-kitchen",
        "spandrel",
        "gguf",
        "av",
    }
    checks["requirements.txt includes core backend packages and compatibility pins"] = expected_reqs.issubset(reqs)

    # 9b. requirements_versions.txt constraint compatibility
    import importlib.metadata
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.utils import canonicalize_name
    from packaging.version import parse as parse_version

    pinned_reqs = {}
    exact_pins = {}
    for raw_line in read_text("requirements_versions.txt").splitlines():
        line = raw_line.partition("#")[0].strip()
        if not line:
            continue
        req = Requirement(line)
        if req.marker is not None and not req.marker.evaluate():
            continue
        cname = canonicalize_name(req.name)
        pinned_reqs[cname] = req
        exact = [s.version for s in req.specifier if s.operator == "=="]
        if exact:
            exact_pins[cname] = exact[0]

    pin_conflicts = []
    for cname in pinned_reqs:
        try:
            dist = importlib.metadata.distribution(cname)
        except importlib.metadata.PackageNotFoundError:
            continue
        if cname in exact_pins and parse_version(dist.version) != parse_version(exact_pins[cname]):
            continue
        for dep_str in dist.requires or []:
            dep = Requirement(dep_str)
            if dep.marker is not None and not (
                dep.marker.evaluate({"extra": ""}) or dep.marker.evaluate({"extra": "torch"})
            ):
                continue
            dep_name = canonicalize_name(dep.name)
            if dep_name in exact_pins and not dep.specifier.contains(exact_pins[dep_name], prereleases=True):
                pin_conflicts.append(
                    f"{cname}=={dist.version} requires {dep} vs pinned {dep_name}=={exact_pins[dep_name]}"
                )

    checks["requirements_versions.txt pins have no internal or extra=='torch' conflicts (including accelerate for transformers/diffusers)"] = (
        "accelerate" in exact_pins
        and SpecifierSet(">=0.31.0").contains(exact_pins["accelerate"], prereleases=True)
        and pin_conflicts == []
    )

    def _specs_for_py(py_ver):
        exact_out = {}
        spec_out = {}
        for raw_line in read_text("requirements_versions.txt").splitlines():
            line = raw_line.partition("#")[0].strip()
            if not line:
                continue
            req = Requirement(line)
            if req.marker is not None and not req.marker.evaluate({"python_version": py_ver}):
                continue
            cname = canonicalize_name(req.name)
            spec_out[cname] = req.specifier
            exact = [s.version for s in req.specifier if s.operator == "=="]
            if exact:
                exact_out[cname] = exact[0]
        return exact_out, spec_out

    pins_312, _ = _specs_for_py("3.12")
    pins_313, _ = _specs_for_py("3.13")
    pins_314, _ = _specs_for_py("3.14")
    pins_315, specs_315 = _specs_for_py("3.15")
    checks["requirements_versions.txt selects numpy/blendmodes/pillow/scikit-image pins cleanly across Python 3.12-3.15"] = (
        pins_312.get("numpy") == "1.26.4"
        and pins_312.get("blendmodes") == "2024.1.1"
        and pins_312.get("pillow") == "10.4.0"
        and pins_312.get("scikit-image") == "0.25.1"
        and pins_313.get("numpy") == "2.3.5"
        and pins_313.get("blendmodes") == "2025"
        and pins_313.get("pillow") == "11.3.0"
        and pins_313.get("scikit-image") == "0.25.1"
        and pins_314.get("numpy") == "2.3.5"
        and pins_314.get("blendmodes") == "2025"
        and pins_314.get("pillow") == "11.3.0"
        and pins_314.get("scikit-image") == "0.26.0"
        and pins_315.get("numpy") == "2.5.5"
        and pins_315.get("blendmodes") == "2025"
        and pins_315.get("pillow") == "13.0.0"
        and "scikit-image" in specs_315
        and specs_315["scikit-image"].contains("0.26.0", prereleases=True)
        and specs_315["scikit-image"].contains("0.27.0rc1", prereleases=True)
    )

    # 9b2. check_python_version allows 3.11-3.15, notices manual 3-lib builds on 3.15, warns on 3.16
    pyv_errs = []
    pyv_prints = []
    for major, minor, micro in ((3, 14, 11), (3, 15, 2), (3, 16, 0)):
        ver_info = types.SimpleNamespace(major=major, minor=minor, micro=micro)
        with (
            mock.patch.object(launch_utils, "sys", types.SimpleNamespace(version_info=ver_info)),
            mock.patch.object(launch_utils.errors, "print_error_explanation", side_effect=lambda msg, m=minor: pyv_errs.append((m, msg))),
            mock.patch("builtins.print", side_effect=lambda *a, m=minor, **kw: pyv_prints.append((m, " ".join(str(x) for x in a)))),
        ):
            launch_utils.check_python_version()
    checks["launch_utils.check_python_version accepts 3.14-3.15 with 3-lib compile notice on 3.15 and rejects 3.16"] = (
        [m for m, _ in pyv_errs] == [16]
        and "3.11 to 3.15" in pyv_errs[0][1]
        and len(pyv_prints) == 1
        and pyv_prints[0][0] == 15
        and "kornia-rs" in pyv_prints[0][1]
        and "onnxruntime-gpu" in pyv_prints[0][1]
        and "scikit-image" in pyv_prints[0][1]
    )

    # 9c. launch_utils Python >=3.13 numpy self-heal & gpu_check stderr surfacing
    ok_check, err_check = launch_utils.run_python_check("import sys; sys.stderr.write('OverflowError: longdouble\\n'); sys.exit(1)")
    pip_calls = []

    def _fake_meta_ver(pkg):
        if pkg == "numpy":
            return "1.26.4"
        if pkg == "blendmodes":
            return "2024.1.1"
        if pkg == "Pillow":
            return "10.4.0"
        raise importlib.metadata.PackageNotFoundError(pkg)

    with (
        mock.patch.object(launch_utils, "sys", types.SimpleNamespace(version_info=(3, 13, 16), stderr=sys.stderr, version=sys.version)),
        mock.patch.object(launch_utils, "args", types.SimpleNamespace(**{**vars(launch_utils.args), "skip_install": False})),
        mock.patch.object(launch_utils.importlib.metadata, "version", side_effect=_fake_meta_ver),
        mock.patch.object(launch_utils, "run_pip", side_effect=lambda cmd, desc=None, **kw: pip_calls.append(cmd)),
    ):
        launch_utils._heal_python313_numpy()

    pip_calls_315 = []
    with (
        mock.patch.object(launch_utils, "sys", types.SimpleNamespace(version_info=(3, 15, 2), stderr=sys.stderr, version=sys.version)),
        mock.patch.object(launch_utils, "args", types.SimpleNamespace(**{**vars(launch_utils.args), "skip_install": False})),
        mock.patch.object(launch_utils.importlib.metadata, "version", side_effect=_fake_meta_ver),
        mock.patch.object(launch_utils, "run_pip", side_effect=lambda cmd, desc=None, **kw: pip_calls_315.append(cmd)),
    ):
        launch_utils._heal_python313_numpy()

    pip_calls_312 = []
    with (
        mock.patch.object(launch_utils, "sys", types.SimpleNamespace(version_info=(3, 12, 8), stderr=sys.stderr, version=sys.version)),
        mock.patch.object(launch_utils, "args", types.SimpleNamespace(**{**vars(launch_utils.args), "skip_install": False})),
        mock.patch.object(launch_utils.importlib.metadata, "version", side_effect=_fake_meta_ver),
        mock.patch.object(launch_utils, "run_pip", side_effect=lambda cmd, desc=None, **kw: pip_calls_312.append(cmd)),
    ):
        launch_utils._heal_python313_numpy()

    gpu_exc_msg = ""
    with (
        mock.patch.object(launch_utils, "_heal_python313_numpy"),
        mock.patch.object(launch_utils, "is_installed", return_value=True),
        mock.patch.object(launch_utils, "args", types.SimpleNamespace(**{**vars(launch_utils.args), "reinstall_torch": False, "skip_torch_cuda_test": False, "skip_python_version_check": True, "use_ipex": False})),
        mock.patch.object(launch_utils, "run_python_check", return_value=(False, "OverflowError: cannot convert longdouble infinity to integer")),
    ):
        try:
            launch_utils.prepare_environment()
        except RuntimeError as exc:
            gpu_exc_msg = str(exc)

    checks["launch_utils self-heals broken numpy<2 on Python >=3.13 (and 3.15 pins) and surfaces subprocess stderr in GPU check"] = (
        not ok_check
        and "OverflowError: longdouble" in err_check
        and pip_calls == ["install numpy==2.3.5 blendmodes==2025 pillow==11.3.0"]
        and pip_calls_315 == ["install numpy==2.5.5 blendmodes==2025 pillow==13.0.0"]
        and pip_calls_312 == []
        and "Torch is not able to use GPU" in gpu_exc_msg
        and "OverflowError: cannot convert longdouble infinity to integer" in gpu_exc_msg
    )

    # 9d. triton-windows, sageattention (Windows ABI3), and flash-attn (Windows/Linux) wheel resolution & auto-install
    tw_215_win = launch_utils._resolve_triton_windows_spec("2.15.0+cu134", system="Windows", py_ver=(3, 15))
    tw_214_win = launch_utils._resolve_triton_windows_spec("2.14.1+cu126", system="Windows", py_ver=(3, 14))
    tw_214_315 = launch_utils._resolve_triton_windows_spec("2.14.1+cu126", system="Windows", py_ver=(3, 15))
    tw_cpu_win = launch_utils._resolve_triton_windows_spec("2.15.0+cpu", system="Windows", py_ver=(3, 12))
    tw_linux = launch_utils._resolve_triton_windows_spec("2.15.0+cu134", system="Linux", py_ver=(3, 12))

    sage_win_cu13 = launch_utils._resolve_sageattention_wheel("2.15.0+cu134", system="Windows", machine="AMD64", py_ver=(3, 15), free_threaded=False)
    sage_win_cu12 = launch_utils._resolve_sageattention_wheel("2.14.1+cu126", system="Windows", machine="AMD64", py_ver=(3, 12), free_threaded=False)
    sage_linux = launch_utils._resolve_sageattention_wheel("2.15.0+cu134", system="Linux", machine="x86_64", py_ver=(3, 12), free_threaded=False)
    sage_old_torch = launch_utils._resolve_sageattention_wheel("2.9.1+cu130", system="Windows", machine="AMD64", py_ver=(3, 12), free_threaded=False)

    fa_win_312 = launch_utils._resolve_flash_attn_wheel("2.15.0+cu134", system="Windows", machine="AMD64", py_ver=(3, 12), free_threaded=False)
    fa_win_315 = launch_utils._resolve_flash_attn_wheel("2.15.0+cu134", system="Windows", machine="AMD64", py_ver=(3, 15), free_threaded=False)
    fa_lin_314 = launch_utils._resolve_flash_attn_wheel("2.15.0+cu134", system="Linux", machine="x86_64", py_ver=(3, 14), free_threaded=False)
    fa_lin_315 = launch_utils._resolve_flash_attn_wheel("2.15.0+cu134", system="Linux", machine="x86_64", py_ver=(3, 15), free_threaded=False)
    fa_wrong_torch = launch_utils._resolve_flash_attn_wheel("2.14.1+cu126", system="Linux", machine="x86_64", py_ver=(3, 12), free_threaded=False)
    fa_freethreaded = launch_utils._resolve_flash_attn_wheel("2.15.0+cu134", system="Linux", machine="x86_64", py_ver=(3, 14), free_threaded=True)

    # Verify ensure_triton_windows installs on fresh Windows, upgrades stale 3.8 on torch 2.15, skips when satisfied or disabled
    tw_cmds_fresh = []
    with (
        mock.patch.object(launch_utils.platform, "system", return_value="Windows"),
        mock.patch.object(launch_utils, "sys", types.SimpleNamespace(version_info=(3, 14, 11))),
        mock.patch.object(launch_utils, "args", types.SimpleNamespace(**{**vars(launch_utils.args), "skip_install": False, "use_ipex": False, "always_cpu": False})),
        mock.patch.dict(os.environ, {}, clear=False),
        mock.patch.object(launch_utils.importlib.metadata, "version", side_effect=importlib.metadata.PackageNotFoundError("triton-windows")),
        mock.patch.object(launch_utils, "is_installed", return_value=False),
        mock.patch.object(launch_utils, "run_pip", side_effect=lambda cmd, desc=None, **kw: tw_cmds_fresh.append(cmd)),
    ):
        os.environ.pop("TRITON_WINDOWS_PACKAGE", None)
        launch_utils._ensure_triton_windows("2.15.0+cu134")

    tw_cmds_upgrade = []
    with (
        mock.patch.object(launch_utils.platform, "system", return_value="Windows"),
        mock.patch.object(launch_utils, "sys", types.SimpleNamespace(version_info=(3, 12, 16))),
        mock.patch.object(launch_utils, "args", types.SimpleNamespace(**{**vars(launch_utils.args), "skip_install": False, "use_ipex": False, "always_cpu": False})),
        mock.patch.object(launch_utils.importlib.metadata, "version", return_value="3.8.0.post29"),
        mock.patch.object(launch_utils, "run_pip", side_effect=lambda cmd, desc=None, **kw: tw_cmds_upgrade.append(cmd)),
    ):
        launch_utils._ensure_triton_windows("2.15.0+cu134")

    tw_cmds_ok = []
    with (
        mock.patch.object(launch_utils.platform, "system", return_value="Windows"),
        mock.patch.object(launch_utils, "sys", types.SimpleNamespace(version_info=(3, 12, 16))),
        mock.patch.object(launch_utils, "args", types.SimpleNamespace(**{**vars(launch_utils.args), "skip_install": False, "use_ipex": False, "always_cpu": False})),
        mock.patch.object(launch_utils.importlib.metadata, "version", return_value="3.9.0.post30"),
        mock.patch.object(launch_utils, "run_pip", side_effect=lambda cmd, desc=None, **kw: tw_cmds_ok.append(cmd)),
    ):
        launch_utils._ensure_triton_windows("2.15.0+cu134")

    tw_cmds_disabled = []
    with (
        mock.patch.object(launch_utils.platform, "system", return_value="Windows"),
        mock.patch.object(launch_utils, "args", types.SimpleNamespace(**{**vars(launch_utils.args), "skip_install": False, "use_ipex": False, "always_cpu": False})),
        mock.patch.dict(os.environ, {"TRITON_WINDOWS_PACKAGE": "0"}),
        mock.patch.object(launch_utils, "run_pip", side_effect=lambda cmd, desc=None, **kw: tw_cmds_disabled.append(cmd)),
    ):
        launch_utils._ensure_triton_windows("2.15.0+cu134")

    # Verify _ensure_sageattention and _ensure_flash_attn invoke run_pip with --no-deps and preserve %2B under uv translation
    sage_cmds = []
    with (
        mock.patch.object(launch_utils.platform, "system", return_value="Windows"),
        mock.patch.object(launch_utils.platform, "machine", return_value="AMD64"),
        mock.patch.object(launch_utils, "_is_free_threaded_python", return_value=False),
        mock.patch.object(launch_utils, "args", types.SimpleNamespace(**{**vars(launch_utils.args), "skip_install": False, "use_sage_attention": True})),
        mock.patch.object(launch_utils, "is_installed", return_value=False),
        mock.patch.object(launch_utils, "run_pip", side_effect=lambda cmd, desc=None, **kw: sage_cmds.append(cmd)),
    ):
        launch_utils._ensure_sageattention("2.15.0+cu134")

    fa_cmds_lin = []
    with (
        mock.patch.object(launch_utils.platform, "system", return_value="Linux"),
        mock.patch.object(launch_utils.platform, "machine", return_value="x86_64"),
        mock.patch.object(launch_utils, "sys", types.SimpleNamespace(version_info=(3, 14, 11))),
        mock.patch.object(launch_utils, "_is_free_threaded_python", return_value=False),
        mock.patch.object(launch_utils, "args", types.SimpleNamespace(**{**vars(launch_utils.args), "skip_install": False, "use_flash_attention": True})),
        mock.patch.object(launch_utils, "is_installed", return_value=False),
        mock.patch.object(launch_utils, "run_pip", side_effect=lambda cmd, desc=None, **kw: fa_cmds_lin.append(cmd)),
    ):
        launch_utils._ensure_flash_attn("2.15.0+cu134")

    uv_win_sage = launch_utils.translate_pip_to_uv(sage_cmds[0], "uv.exe", python_exe="C:\\venv\\python.exe", is_windows=True) if sage_cmds else None
    uv_lin_fa = launch_utils.translate_pip_to_uv(fa_cmds_lin[0], "/usr/bin/uv", python_exe="/venv/bin/python", is_windows=False) if fa_cmds_lin else None
    uv_win_tw = launch_utils.translate_pip_to_uv(tw_cmds_fresh[0], "uv.exe", python_exe="C:\\venv\\python.exe", is_windows=True) if tw_cmds_fresh else None

    sysinfo = load_module("sysinfo_tested", "modules/sysinfo.py")
    checks["launch_utils resolves and auto-installs triton-windows, Windows sageattention ABI3, and Win/Linux flash-attn wheels cleanly"] = (
        tw_215_win == "triton-windows>=3.9.0,<3.10"
        and tw_214_win == "triton-windows>=3.8.0,<3.9"
        and tw_214_315 is None
        and tw_cpu_win is None
        and tw_linux is None
        and sage_win_cu13 is not None and "cu130torch2.10.0andhigher.post6-cp310-abi3-win_amd64.whl" in sage_win_cu13
        and sage_win_cu12 is not None and "cu128torch2.10.0andhigher.post6-cp310-abi3-win_amd64.whl" in sage_win_cu12
        and sage_linux is None
        and sage_old_torch is None
        and fa_win_312 is not None and "v1.6.1/flash_attn-2.8.3%2Bcu134torch2.15-cp312-cp312-win_amd64.whl" in fa_win_312
        and fa_win_315 is not None and "v1.6.1/flash_attn-2.8.3%2Bcu134torch2.15-cp315-cp315-win_amd64.whl" in fa_win_315
        and fa_lin_314 is not None and "v1.5.0/flash_attn-2.8.3%2Bcu134torch2.15-cp314-cp314-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl" in fa_lin_314
        and fa_lin_315 is not None and "v1.5.0/flash_attn-2.8.3%2Bcu134torch2.15-cp315-cp315-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl" in fa_lin_315
        and fa_wrong_torch is None
        and fa_freethreaded is None
        and tw_cmds_fresh == ['install "triton-windows>=3.9.0,<3.10"']
        and tw_cmds_upgrade == ['install -U "triton-windows>=3.9.0,<3.10"']
        and tw_cmds_ok == []
        and tw_cmds_disabled == []
        and sage_cmds == [f'install --no-deps "{sage_win_cu13}"']
        and fa_cmds_lin == [f'install --no-deps "{fa_lin_314}"']
        and uv_win_sage is not None and "%2Bcu130torch2.10.0andhigher" in uv_win_sage and "--no-deps" in uv_win_sage
        and uv_lin_fa is not None and "%2Bcu134torch2.15-cp314-cp314-manylinux" in uv_lin_fa and "--no-deps" in uv_lin_fa
        and uv_win_tw is not None and "triton-windows>=3.9.0,<3.10" in uv_win_tw
        and {"TRITON_WINDOWS_PACKAGE", "SAGEATTENTION_PACKAGE", "FLASH_ATTN_PACKAGE"}.issubset(sysinfo.environment_whitelist)
    )

    # 10. CI workflows & pyproject.toml
    warn_wf = read_text(".github/workflows/warns_merge_master.yml")
    test_wf = read_text(".github/workflows/run_tests.yaml")
    pyproject = read_text("pyproject.toml")
    checks["CI workflows target main/Python 3.12 CPU suite and pyproject targets py311"] = (
        "- main" in warn_wf
        and "master" not in warn_wf
        and '"3.12"' in test_wf
        and "comfy_sync.py check" in test_wf
        and 'target-version = "py311"' in pyproject
    )

    return checks


def main():
    checks = run_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_launchers_and_tools():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
