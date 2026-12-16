import importlib
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


NODE_CTRL_ENTER_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const scriptPath = process.argv[1];
const code = fs.readFileSync(scriptPath, "utf8");

const listeners = {};
let observers = [];

class MockMutationObserver {
    constructor(cb) {
        this.cb = cb;
        this.observed = [];
        this.disconnected = false;
        observers.push(this);
    }
    observe(target, opts) {
        this.observed.push({ target, opts });
    }
    disconnect() {
        this.disconnected = true;
    }
    trigger(mutations) {
        if (!this.disconnected) {
            this.cb(mutations);
        }
    }
}

function makeButton(display = "", onClick = null) {
    return {
        style: { display },
        click() {
            if (onClick) onClick();
        },
    };
}

let tabContent = null;
const appEl = {
    querySelector: (sel) => (sel.includes(".tabitem") ? tabContent : null),
};

const ctx = {
    document: {
        addEventListener: (ev, fn) => { listeners[ev] = fn; },
        getElementsByTagName: (tag) => (tag === "gradio-app" ? [appEl] : []),
        getElementById: () => null,
        querySelector: () => null,
        activeElement: null,
    },
    window: {},
    MutationObserver: MockMutationObserver,
    setTimeout,
    clearTimeout,
};

vm.runInNewContext(code, ctx);
assert.strictEqual(typeof listeners["keydown"], "function");

// Scenario A: generating -> Ctrl+Enter clicks Interrupt -> waits past interrupting AND skip until ALL 3 hidden -> clicks Generate once
let genClicks = 0;
let interruptClicks = 0;
let generateBtn = makeButton("", () => { genClicks++; });
let interruptingBtn = makeButton("none");
let skipBtn = makeButton("block");
let interruptBtn = makeButton("block", () => {
    interruptClicks++;
    interruptBtn.style.display = "none";
    interruptingBtn.style.display = "block";
    skipBtn.style.display = "block";
});

tabContent = {
    querySelector: (sel) => {
        if (sel === "button[id$=_generate]") return generateBtn;
        if (sel === "button[id$=_interrupt]") return interruptBtn;
        if (sel === "button[id$=_interrupting]") return interruptingBtn;
        if (sel === "button[id$=_skip]") return skipBtn;
        return null;
    },
};

let prevented = false;
listeners["keydown"]({ key: "Enter", keyCode: 13, ctrlKey: true, preventDefault: () => { prevented = true; } });
assert.strictEqual(prevented, true);
assert.strictEqual(interruptClicks, 1, "Interrupt button must be clicked when visible");
assert.strictEqual(genClicks, 0, "Generate must not click immediately while interrupting");
assert.strictEqual(observers.length, 1);
const obsA = observers[0];
assert.deepStrictEqual(obsA.observed.map((o) => o.target), [interruptBtn, interruptingBtn, skipBtn]);

// Mutation while interruptingButton and skipButton are still visible must NOT fire generate
obsA.trigger([{ type: "attributes", attributeName: "style", target: interruptBtn }]);
assert.strictEqual(genClicks, 0);
assert.strictEqual(obsA.disconnected, false);

// interruptingButton hides, skipButton STILL visible -> must STILL wait!
interruptingBtn.style.display = "none";
obsA.trigger([{ type: "attributes", attributeName: "style", target: interruptingBtn }]);
assert.strictEqual(genClicks, 0, "Generate must wait until skipButton is also hidden");
assert.strictEqual(obsA.disconnected, false);

// Non-style attribute mutation must be ignored even when buttons hide
skipBtn.style.display = "none";
obsA.trigger([{ type: "attributes", attributeName: "class", target: skipBtn }]);
assert.strictEqual(genClicks, 0);

// Batch of style mutations once all 3 are hidden -> clicks Generate exactly ONCE and disconnects
obsA.trigger([
    { type: "attributes", attributeName: "style", target: interruptBtn },
    { type: "attributes", attributeName: "style", target: interruptingBtn },
    { type: "attributes", attributeName: "style", target: skipBtn },
]);
assert.strictEqual(genClicks, 1, "Generate must click once when all 3 buttons are hidden");
assert.strictEqual(obsA.disconnected, true);

// Scenario B: already interrupting (interruptBtn='none', interruptingBtn='block', skipBtn='block') + repeated Ctrl+Enter
observers = [];
genClicks = 0;
interruptClicks = 0;
interruptBtn.style.display = "none";
interruptingBtn.style.display = "block";
skipBtn.style.display = "block";

listeners["keydown"]({ key: "Enter", keyCode: 13, ctrlKey: true, preventDefault: () => {} });
assert.strictEqual(interruptClicks, 0, "Must NOT click hidden interruptButton while interrupting");
assert.strictEqual(genClicks, 0, "Must NOT click Generate immediately while interruptingButton is visible");
assert.strictEqual(observers.length, 1);

// Second Ctrl+Enter while still interrupting must disconnect previous observer
listeners["keydown"]({ key: "Enter", keyCode: 13, ctrlKey: true, preventDefault: () => {} });
assert.strictEqual(interruptClicks, 0);
assert.strictEqual(genClicks, 0);
assert.strictEqual(observers.length, 2);
assert.strictEqual(observers[0].disconnected, true, "Previous observer must be disconnected on repeated Ctrl+Enter");
assert.strictEqual(observers[1].disconnected, false);

interruptingBtn.style.display = "none";
skipBtn.style.display = "none";
observers[0].trigger([{ type: "attributes", attributeName: "style", target: interruptingBtn }]);
assert.strictEqual(genClicks, 0, "Disconnected observer must not trigger Generate");
observers[1].trigger([{ type: "attributes", attributeName: "style", target: skipBtn }]);
assert.strictEqual(genClicks, 1, "Active deduplicated observer must trigger Generate once");
assert.strictEqual(observers[1].disconnected, true);

// Scenario C: idle -> Ctrl+Enter clicks Generate immediately
genClicks = 0;
interruptClicks = 0;
interruptBtn.style.display = "none";
interruptingBtn.style.display = "none";
skipBtn.style.display = "none";
listeners["keydown"]({ key: "Enter", keyCode: 13, ctrlKey: true, preventDefault: () => {} });
assert.strictEqual(interruptClicks, 0);
assert.strictEqual(genClicks, 1);

console.log("NODE_CTRL_ENTER_OK");
"""


def run_checks():
    from modules import extensions, modelloader, scripts, ui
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

    script_js_path = os.path.join(ROOT, "script.js")
    chk = subprocess.run(["node", "--check", script_js_path], capture_output=True, text=True)
    assert chk.returncode == 0, chk.stderr
    node_res = subprocess.run(["node", "-e", NODE_CTRL_ENTER_HARNESS, script_js_path], capture_output=True, text=True)
    assert node_res.returncode == 0 and "NODE_CTRL_ENTER_OK" in node_res.stdout, node_res.stdout + "\n" + node_res.stderr

    # Verify trigger_mode="multiple" on txt2img, img2img, video, and audio .submit() + .click() in real ui.create_ui()
    modelloader.load_upscalers()
    extensions.list_extensions()
    scripts.load_scripts()
    demo = ui.create_ui()
    cfg = demo.get_config_file()
    elem_to_id = {
        c.get("props", {}).get("elem_id"): c["id"]
        for c in cfg["components"]
        if c.get("props", {}).get("elem_id")
    }
    deps_by_target = {}
    for dep in cfg["dependencies"]:
        for target_id, event_name in dep.get("targets", []):
            deps_by_target[(target_id, event_name)] = dep

    for prefix in ("txt2img", "img2img", "video", "audio"):
        prompt_id = elem_to_id[f"{prefix}_prompt"]
        gen_id = elem_to_id[f"{prefix}_generate"]
        sub_dep = deps_by_target.get((prompt_id, "submit"))
        clk_dep = deps_by_target.get((gen_id, "click"))
        assert sub_dep is not None and sub_dep.get("trigger_mode") == "multiple", f"{prefix}_prompt.submit missing trigger_mode='multiple': {sub_dep}"
        assert clk_dep is not None and clk_dep.get("trigger_mode") == "multiple", f"{prefix}_generate.click missing trigger_mode='multiple': {clk_dep}"

    print("test_generate_forever_race: ALL PASSED")


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data, "--no-download-sd-model"]
        from modules_forge import bootstrap

        bootstrap.initialize()
        from modules import shared_init

        shared_init.initialize()
        importlib.import_module("modules.processing")
        run_checks()
    return 0


def test_generate_forever_race():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
