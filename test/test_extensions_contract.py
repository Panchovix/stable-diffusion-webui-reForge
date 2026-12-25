import importlib
import importlib.util
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks():
    # the comparisons third-party extensions make to tell reForge apart and the Gradio 3 calls they keep, see docs/extensions_contract.md
    import gradio as gr

    from modules import launch_utils, ui

    tag = launch_utils.git_tag()
    forge_version = importlib.import_module("modules_forge.forge_version")
    textbox = gr.Textbox(elem_id="t")
    update = {"__type__": "update", "value": "x"}
    return {
        "git_tag() starts with 'reforge-2.2.0' and never collides with Forge 'f2' or Forge Neo 'neo'": (
            tag.startswith("reforge-2.2.0") and tag[0:2] != "f2" and not tag.startswith("neo")
        ),
        "'reForge' in versions_html() (NegPiP)": "reForge" in ui.versions_html(),
        "modules_forge.forge_version.version == '2.2.0' and != 'classic' (Tag Autocomplete)": (
            forge_version.version == "2.2.0" and forge_version.version != "classic"
        ),
        "modules_forge.forge_version imports (Detail Daemon, CD Tuner, Image Browser)": forge_version.__name__ == "modules_forge.forge_version",
        "structural reForge probe: modules_forge.native_pipeline present and no top-level backend package": (
            importlib.util.find_spec("modules_forge.native_pipeline") is not None
            and importlib.util.find_spec("backend") is None
        ),
        "gr.Textbox.update(value=...) on the class returns a plain update (Gradio 3 extensions)": gr.Textbox.update(value="x") == update,
        "gr.Textbox(...).update(value=...) on an instance returns the same update and keeps its elem_id": textbox.update(value="x") == update and textbox.elem_id == "t",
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
