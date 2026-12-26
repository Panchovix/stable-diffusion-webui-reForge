import importlib.metadata
import importlib.util
import ntpath
import os
import shlex
import stat
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_fresh(name, rel_path):
    path = os.path.join(ROOT, rel_path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_windows_relative_output_dirs():
    from modules import model_dirs

    checks = {}

    # 1. Mocked ntpath on POSIX host (fresh directory without `outputs/`): relative Windows paths resolve to cwd '.'
    with tempfile.TemporaryDirectory() as tmp:
        prev_cwd = os.getcwd()
        try:
            os.chdir(tmp)
            model_dirs.invalidate_probe_cache()
            fake_os_mod = types.SimpleNamespace(path=ntpath, name="nt")
            with mock.patch.object(model_dirs, "os", fake_os_mod):
                st_nested = model_dirs.validate_output_dir(r"outputs\txt2img-images", label="samples output", create=False)
                st_single = model_dirs.validate_output_dir("outputs", label="samples output", create=False)

                # Unmounted drive, drive-relative, and offline UNC must still fail and NEVER fall back to '.'
                z_abs = model_dirs.probe_path(r"Z:\missing\outputs\txt2img-images", check_write=True, force_refresh=True)
                z_rel = model_dirs.probe_path(r"Z:outputs\txt2img-images", check_write=True, force_refresh=True)
                unc_off = model_dirs.probe_path(r"\\offline-srv\share\outputs", check_write=True, force_refresh=True)
        finally:
            os.chdir(prev_cwd)

    checks["ntpath relative outputs\\txt2img-images and outputs resolve to ok_creatable while Z: and UNC still fail"] = (
        st_nested.ok
        and st_nested.code == "ok_creatable"
        and st_nested.ancestor == "."
        and st_single.ok
        and st_single.code == "ok_creatable"
        and st_single.ancestor == "."
        and not z_abs.ok
        and z_abs.code == "unmounted"
        and not z_rel.ok
        and not unc_off.ok
        and unc_off.code == "network_error"
    )

    # 2. Simulated real Windows host (_OS.name == "nt", C:\reForge exists, outputs\ does NOT exist yet)
    dir_stat = types.SimpleNamespace(st_mode=stat.S_IFDIR | 0o777)
    existing_dirs = {r"C:\\", r"C:\reForge"}
    created_dirs = []

    def _norm_win_key(p):
        norm = ntpath.normpath(p)
        if len(norm) == 2 and norm[1] == ":":
            norm += "\\"
        return norm

    def _fake_abspath(p):
        if ntpath.isabs(p):
            return ntpath.normpath(p)
        return ntpath.normpath(ntpath.join(r"C:\reForge", p))

    def _fake_exists(p):
        return _norm_win_key(p) in {_norm_win_key(x) for x in existing_dirs}

    def _fake_lstat(p):
        key = _norm_win_key(_fake_abspath(p))
        if key in {_norm_win_key(x) for x in existing_dirs}:
            return dir_stat
        raise FileNotFoundError(2, "The system cannot find the path specified", p)

    def _fake_access(p, mode):
        return _norm_win_key(_fake_abspath(p)) in {_norm_win_key(x) for x in existing_dirs}

    def _fake_makedirs(p, exist_ok=False):
        created_dirs.append(p)
        existing_dirs.add(_fake_abspath(p))

    fake_win_path = types.SimpleNamespace(
        __name__="ntpath",
        abspath=_fake_abspath,
        dirname=ntpath.dirname,
        normpath=ntpath.normpath,
        expanduser=ntpath.expanduser,
        expandvars=ntpath.expandvars,
        exists=_fake_exists,
        isabs=ntpath.isabs,
        realpath=_fake_abspath,
    )
    fake_win_os = types.SimpleNamespace(
        name="nt",
        path=fake_win_path,
        lstat=_fake_lstat,
        stat=_fake_lstat,
        access=_fake_access,
        makedirs=_fake_makedirs,
        W_OK=os.W_OK,
        X_OK=os.X_OK,
    )

    model_dirs.invalidate_probe_cache()
    with mock.patch.object(model_dirs, "os", fake_win_os), mock.patch.object(model_dirs, "_OS", fake_win_os):
        st_win = model_dirs.validate_output_dir(r"outputs\txt2img-images", label="samples output", create=False)
        st_win_create = model_dirs.validate_output_dir(r"outputs\txt2img-images", label="samples output", create=True)
        st_win_z = model_dirs.probe_path(r"Z:\missing\outputs", check_write=True, force_refresh=True)

    checks["simulated Windows host resolves outputs\\txt2img-images under C:\\reForge, creates on demand, and rejects missing Z:\\"] = (
        st_win.ok
        and st_win.code == "ok_creatable"
        and st_win.ancestor == r"C:\reForge"
        and st_win.mount_root == "C:\\"
        and st_win_create.ok
        and created_dirs == [r"outputs\txt2img-images"]
        and not st_win_z.ok
        and st_win_z.code == "unmounted"
    )

    return checks


def check_launch_utils_live_and_constraints():
    checks = {}

    # 1. WEBUI_LAUNCH_LIVE_OUTPUT env handling across subprocesses (default, "0", "1")
    probe = (
        "import json, sys; sys.path.insert(0, sys.argv[1]); "
        "from modules import launch_utils; "
        "print(json.dumps({'cmd': launch_utils.default_command_live, 'pip': launch_utils.default_pip_live}))"
    )
    env_results = {}
    for label, val in (("default", None), ("zero", "0"), ("one", "1")):
        env = {k: v for k, v in os.environ.items() if k != "WEBUI_LAUNCH_LIVE_OUTPUT"}
        env["CUDA_VISIBLE_DEVICES"] = ""
        if val is not None:
            env["WEBUI_LAUNCH_LIVE_OUTPUT"] = val
        proc = subprocess.run(
            [sys.executable, "-I", "-B", "-c", probe, ROOT],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        import json
        env_results[label] = json.loads(proc.stdout.strip().splitlines()[-1])

    checks["default_pip_live is True by default and respects WEBUI_LAUNCH_LIVE_OUTPUT=0 without changing default_command_live"] = (
        env_results["default"] == {"cmd": False, "pip": True}
        and env_results["zero"] == {"cmd": False, "pip": False}
        and env_results["one"] == {"cmd": True, "pip": True}
    )

    # 2. Fresh install simulation in prepare_environment(): PIP_CONSTRAINT on torch/build/clip, batched build deps, no redundant open_clip
    from modules import launch_utils

    req_uri = Path(os.path.join(ROOT, "requirements_versions.txt")).resolve().as_uri()
    installed_set = set()
    run_calls = []
    pip_calls = []

    def _fake_is_installed(pkg):
        return pkg in installed_set

    def _fake_run(cmd, desc=None, errdesc=None, custom_env=None, live=launch_utils.default_command_live):
        run_calls.append((cmd, desc, custom_env, live))
        if "torch==" in cmd:
            installed_set.update({"torch", "torchvision"})
        return ""

    def _fake_run_pip(cmd, desc=None, live=launch_utils.default_pip_live, custom_env=None):
        pip_calls.append((cmd, desc, live, custom_env))
        if "wheel" in cmd:
            installed_set.add("wheel")
        if "CLIP" in cmd:
            installed_set.add("clip")
        if "-r " in cmd:
            installed_set.add("open_clip")
        if "open-clip-torch" in cmd:
            installed_set.add("open_clip")
        return ""

    def _fake_meta_dist(name):
        raise importlib.metadata.PackageNotFoundError(name)

    def _fake_meta_ver(name):
        raise importlib.metadata.PackageNotFoundError(name)

    base_args = types.SimpleNamespace(
        **{
            **vars(launch_utils.args),
            "reinstall_torch": False,
            "skip_torch_cuda_test": True,
            "skip_python_version_check": True,
            "skip_install": False,
            "use_ipex": False,
            "xformers": False,
            "reinstall_xformers": False,
            "ngrok": False,
            "update_check": False,
            "update_all_extensions": False,
        }
    )
    clean_env = {k: v for k, v in os.environ.items() if k not in ("TORCH_COMMAND", "OPENCLIP_PACKAGE", "REQS_FILE", "PIP_CONSTRAINT")}
    with (
        mock.patch.dict(os.environ, clean_env, clear=True),
        mock.patch.object(launch_utils, "args", base_args),
        mock.patch.object(launch_utils, "is_installed", side_effect=_fake_is_installed),
        mock.patch.object(launch_utils, "needs_legacy_torch", return_value=False),
        mock.patch.object(launch_utils, "_heal_python313_numpy"),
        mock.patch.object(launch_utils, "requirements_met", return_value=False),
        mock.patch.object(launch_utils, "run_extensions_installers"),
        mock.patch.object(launch_utils, "run", side_effect=_fake_run),
        mock.patch.object(launch_utils, "run_pip", side_effect=_fake_run_pip),
        mock.patch.object(launch_utils.importlib.metadata, "distribution", side_effect=_fake_meta_dist),
        mock.patch.object(launch_utils.importlib.metadata, "version", side_effect=_fake_meta_ver),
    ):
        launch_utils.prepare_environment()

    torch_call = run_calls[0] if run_calls else None
    pip_descs = [d for _, d, _, _ in pip_calls]
    fresh_ok = (
        torch_call is not None
        and torch_call[1] == "Installing torch and torchvision"
        and torch_call[3] is True
        and torch_call[2] is not None
        and req_uri in torch_call[2].get("PIP_CONSTRAINT", "")
        and pip_descs == ["wheel and setuptools", "clip", "requirements"]
        and all(live is True for _, _, live, _ in pip_calls)
        and req_uri in (pip_calls[0][3] or {}).get("PIP_CONSTRAINT", "")
        and req_uri in (pip_calls[1][3] or {}).get("PIP_CONSTRAINT", "")
    )

    # 3. Custom OPENCLIP_PACKAGE runs without PIP_CONSTRAINT; fallback runs if requirements did not install open_clip
    custom_pip_calls = []

    def _fake_run_pip_custom(cmd, desc=None, live=launch_utils.default_pip_live, custom_env=None):
        custom_pip_calls.append((cmd, desc, custom_env))
        return ""

    with (
        mock.patch.dict(os.environ, {**clean_env, "OPENCLIP_PACKAGE": "open-clip-torch==2.99.0"}, clear=True),
        mock.patch.object(launch_utils, "args", base_args),
        mock.patch.object(launch_utils, "is_installed", side_effect=lambda p: p != "open_clip"),
        mock.patch.object(launch_utils, "_heal_python313_numpy"),
        mock.patch.object(launch_utils, "requirements_met", return_value=True),
        mock.patch.object(launch_utils, "run_extensions_installers"),
        mock.patch.object(launch_utils, "run_pip", side_effect=_fake_run_pip_custom),
        mock.patch.object(launch_utils.importlib.metadata, "distribution", side_effect=_fake_meta_dist),
        mock.patch.object(launch_utils.importlib.metadata, "version", return_value="80.10.2"),
    ):
        launch_utils.prepare_environment()

    custom_openclip_ok = (
        len(custom_pip_calls) >= 1
        and custom_pip_calls[0] == ("install open-clip-torch==2.99.0", "open_clip", None)
    )

    # 4. run_extension_installer streams live=default_pip_live and sets PIP_CONSTRAINT URI
    ext_run_calls = []
    with tempfile.TemporaryDirectory() as tmp_ext:
        with open(os.path.join(tmp_ext, "install.py"), "w", encoding="utf-8") as fh:
            fh.write("pass\n")
        with (
            mock.patch.dict(os.environ, clean_env, clear=True),
            mock.patch.object(launch_utils, "run", side_effect=lambda cmd, **kw: (ext_run_calls.append((cmd, kw)), "")[1]),
        ):
            launch_utils.run_extension_installer(tmp_ext)

    ext_live_ok = (
        len(ext_run_calls) == 1
        and ext_run_calls[0][1].get("live") is True
        and req_uri in (ext_run_calls[0][1].get("custom_env") or {}).get("PIP_CONSTRAINT", "")
    )

    checks["prepare_environment propagates PIP_CONSTRAINT, batches build deps, deduplicates open_clip, and streams extension installers"] = (
        fresh_ok and custom_openclip_ok and ext_live_ok
    )
    return checks


def check_batched_builtin_installers():
    checks = {}

    def installs_only_requested_packages(command):
        tokens = shlex.split(command)
        return tokens[:1] == ["install"] and "-U" not in tokens and "--upgrade" not in tokens

    for label, rel_path in (
        ("sd_forge_controlnet", "extensions-builtin/sd_forge_controlnet/install.py"),
        ("forge_legacy_preprocessors", "extensions-builtin/forge_legacy_preprocessors/install.py"),
    ):
        # 1. All missing -> single batched pip call (including 3 wheels for forge_legacy_preprocessors)
        batch_calls = []
        fake_launch = types.SimpleNamespace(
            is_installed=lambda pkg: False,
            run_pip=lambda cmd, desc=None: batch_calls.append((cmd, desc)),
        )
        with (
            mock.patch.dict(sys.modules, {"launch": fake_launch}),
            mock.patch.object(importlib.metadata, "version", side_effect=importlib.metadata.PackageNotFoundError),
        ):
            mod = _load_fresh(f"test_inst_batch_{label}", rel_path)

        batched_ok = (
            len(batch_calls) == 1
            and installs_only_requested_packages(batch_calls[0][0])
            and "fvcore" in batch_calls[0][0]
            and "mediapipe" in batch_calls[0][0]
            and "onnxruntime" in batch_calls[0][0]
            and "svglib" in batch_calls[0][0]
        )
        if label == "forge_legacy_preprocessors":
            batched_ok = (
                batched_ok
                and "handrefinerportable" in batch_calls[0][0]
                and "depth_anything-2024" in batch_calls[0][0]
                and "depth_anything_v2" in batch_calls[0][0]
            )

        # 2. All satisfied (including .post version string) -> 0 pip calls
        noop_calls = []
        fake_launch_ok = types.SimpleNamespace(
            is_installed=lambda pkg: True,
            run_pip=lambda cmd, desc=None: noop_calls.append((cmd, desc)),
        )

        def _all_installed_ver(pkg):
            return {
                "opencv-python": "5.1.0.95",
                "fvcore": "0.1.5.post20221221",
                "handrefinerportable": "2024.2.12.0",
                "depth_anything": "2024.1.22.0",
                "depth_anything_v2": "2024.7.1.0",
                "insightface": "0.7.3",
            }.get(pkg, "1.0.0")

        with (
            mock.patch.dict(sys.modules, {"launch": fake_launch_ok}),
            mock.patch.object(importlib.metadata, "version", side_effect=_all_installed_ver),
        ):
            _load_fresh(f"test_inst_noop_{label}", rel_path)

        noop_ok = noop_calls == []

        # 3. Batched call fails -> automatic per-package fallback installs remaining items without crashing
        fallback_calls = []

        def _fail_batch_and_one(cmd, desc=None):
            fallback_calls.append(cmd)
            if len(fallback_calls) == 1:
                raise RuntimeError("batched pip failed")
            if "mediapipe" in cmd:
                raise RuntimeError("mediapipe unavailable")

        fake_launch_fb = types.SimpleNamespace(
            is_installed=lambda pkg: False,
            run_pip=_fail_batch_and_one,
        )
        with (
            mock.patch.dict(sys.modules, {"launch": fake_launch_fb}),
            mock.patch.object(importlib.metadata, "version", side_effect=importlib.metadata.PackageNotFoundError),
        ):
            _load_fresh(f"test_inst_fb_{label}", rel_path)

        expected_items = 8 if label == "forge_legacy_preprocessors" else 5
        fallback_ok = (
            len(fallback_calls) == 1 + expected_items
            and all(installs_only_requested_packages(cmd) for cmd in fallback_calls)
            and any("svglib" in c for c in fallback_calls[1:])
            and any("onnxruntime" in c for c in fallback_calls[1:])
        )

        # A single outdated dependency must still request the minimum version.
        single_calls = []
        fake_launch_single = types.SimpleNamespace(
            is_installed=lambda pkg: True,
            run_pip=lambda cmd, desc=None: single_calls.append(cmd),
        )
        with (
            mock.patch.dict(sys.modules, {"launch": fake_launch_single}),
            mock.patch.object(importlib.metadata, "version", side_effect=lambda pkg: "4.7.0" if pkg == "opencv-python" else _all_installed_ver(pkg)),
        ):
            single = _load_fresh(f"test_inst_single_{label}", rel_path)
        single_ok = len(single_calls) == 1 and shlex.split(single_calls[0]) == ["install", "opencv-python>=4.8.0"]
        if label == "forge_legacy_preprocessors":
            single_calls.clear()
            with mock.patch.object(single, "get_installed_version", return_value=None):
                single.install_requirements(os.devnull, single._WHEEL_SPECS[-1:])
                single.try_install_from_wheel(*single._WHEEL_SPECS[-1])
            single_ok = single_ok and len(single_calls) == 2 and all(
                shlex.split(cmd) == ["install", single._WHEEL_SPECS[-1][1]] for cmd in single_calls
            )
        checks[f"{label} installs pending packages without upgrading transitive dependencies such as torch"] = (
            batched_ok and fallback_ok and single_ok
        )

        # 4. Version comparison handles .post suffixes safely
        post_ok = mod.comparable_version("0.1.5.post20221221") < mod.comparable_version("0.2.0")

        checks[f"{label}/install.py batches missing packages, skips when satisfied, and falls back individually on error"] = (
            batched_ok and noop_ok and fallback_ok and post_ok
        )

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [
            os.path.join(ROOT, "launch.py"),
            "--always-cpu",
            "--skip-prepare-environment",
            "--data-dir",
            data,
            "--loglevel",
            "warning",
        ]
        from modules_forge import bootstrap
        bootstrap.initialize()
        checks = {}
        checks.update(check_windows_relative_output_dirs())
        checks.update(check_launch_utils_live_and_constraints())
        checks.update(check_batched_builtin_installers())

    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_windows_install_and_outputs():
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
