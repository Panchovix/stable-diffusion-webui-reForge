import importlib
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks():
    from modules import launch_utils, sysinfo, ui

    forge_version = importlib.import_module("modules_forge.forge_version")
    tag = launch_utils.git_tag()
    versions = ui.versions_html()
    info = sysinfo.get_dict()

    return {
        "forge_version.release == '2.0.0'": getattr(forge_version, "release", None) == "2.0.0",
        "forge_version.version keeps '1.10.1'": "1.10.1" in forge_version.version,
        "launch_utils.git_tag() starts with 'f1'": tag.startswith("f1"),
        "ui.versions_html() contains 'reForge', 'v2.0.0', and git_tag()": (
            "reForge" in versions and "v2.0.0" in versions and tag in versions
        ),
        "sysinfo.get_dict() has Release with '2.0.0' and Version starting with 'f1'": (
            "2.0.0" in info.get("Release", "") and info.get("Version", "").startswith("f1")
        ),
    }


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_version_compat():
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
