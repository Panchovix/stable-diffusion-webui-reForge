import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def run_checks():
    from modules.ui_extensions import get_extension_dirname_from_url

    assert get_extension_dirname_from_url("https://github.com/user/extension/") == "extension"
    assert get_extension_dirname_from_url("https://github.com/user/extension.git/") == "extension"
    assert get_extension_dirname_from_url("https://github.com/user/extension//") == "extension"
    assert get_extension_dirname_from_url("https://github.com/user/extension") == "extension"
    assert get_extension_dirname_from_url("https://github.com/user/extension.git") == "extension"

    with open(os.path.join(ROOT, "javascript", "ui.js"), "r", encoding="utf-8") as f:
        ui_js = f.read()
    for required in (
        "var _tabActiveTasks = {};",
        "function markTabSubmitPending(",
        "function clearTabSubmitPending(",
        "function isTabGenerating(",
        "activeTasks.add(id);",
        "activeTasks.delete(id);",
        "activeTasks.size === 0 && !_tabSubmitPending[tabname]",
        "markTabSubmitPending(tabname);",
    ):
        assert required in ui_js, f"Missing {required!r} in javascript/ui.js"
    is_tab_block = ui_js.split("function isTabGenerating", 1)[1].split("function setSubmitButtonsVisibility", 1)[0]
    assert "offsetParent" not in is_tab_block

    with open(os.path.join(ROOT, "javascript", "contextMenus.js"), "r", encoding="utf-8") as f:
        cm_js = f.read()
    listener_block = cm_js.split("function addContextMenuEventListener", 1)[1].split("return [appendContextMenuOption", 1)[0]
    assert "menuSpecs.forEach" in listener_block
    assert "menuEntries" not in listener_block
    assert "offsetParent" not in cm_js
    for required in (
        "el.closest(k)",
        "isTabGenerating(tabname)",
        "markTabSubmitPending(tabname)",
        "window.generateOnRepeatInterval = null;",
        "'_generate'",
        "'_interrupt'",
        "'_skip'",
        "'_interrupting'",
    ):
        assert required in cm_js, f"Missing {required!r} in javascript/contextMenus.js"

    print("test_generate_forever_race: ALL PASSED")


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
        from modules_forge import bootstrap

        bootstrap.initialize()
        run_checks()
    return 0


def test_generate_forever_race():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
