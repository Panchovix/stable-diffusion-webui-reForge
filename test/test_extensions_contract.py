import importlib
import importlib.util
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks():
    # the comparisons third-party extensions make to tell reForge apart, see docs/extensions_contract.md
    from modules import launch_utils, ui

    tag = launch_utils.git_tag()
    forge_version = importlib.import_module("modules_forge.forge_version")
    return {
        "git_tag()[0:2] == 'f1' (LoRA Block Weight, Regional Prompter, SuperMerger)": tag[0:2] == "f1" and tag[0:2] != "f2" and not tag.startswith("neo"),
        "'reForge' in versions_html() (NegPiP)": "reForge" in ui.versions_html(),
        "'1.10.1' in modules_forge.forge_version.version (IC-Light)": "1.10.1" in forge_version.version,
        "modules_forge.forge_version imports (Detail Daemon, IC-Light)": forge_version.__name__ == "modules_forge.forge_version",
        "no top-level backend package, the Forge probe of IC-Light fails (NegPiP stops at the ldm shim before its own)": importlib.util.find_spec("backend") is None,
    }


def main():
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


def test_extensions_contract():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
