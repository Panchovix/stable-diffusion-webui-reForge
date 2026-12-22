"""A cancelled reload must leave Gradio's active generation connected."""
import shutil
import subprocess
from pathlib import Path


CHECK = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const listeners = {};
const opts = {confirm_leave: false, example: false};
let configure;
const layout = {textContent: ""};
const win = {
    addEventListener(name, f) { (listeners[name] ??= new Set()).add(f); },
    removeEventListener(name, f) { listeners[name].delete(f); },
};
const ctx = {window: win, opts, onOptionsChanged: f => configure = f,
    gradioApp: () => ({querySelector: () => layout})};
vm.runInNewContext(fs.readFileSync('javascript/confirmLeave.js', 'utf8'), ctx);
const drafts = vm.runInNewContext("reforgeDrafts", ctx);
let disconnected;
win.addEventListener("beforeunload", () => disconnected = true);
function check(dirty) {
    disconnected = false;
    const e = {preventDefault(){this.blocked = true;}, stopImmediatePropagation(){this.stop = true;}};
    for (const f of listeners.beforeunload) {
        f(e);
        if (e.stop) break;
    }
    assert.equal(!!e.blocked, dirty);
    assert.equal(disconnected, !dirty);
}
function field(id, parent, type = "text") {
    const el = {type, checked:false, value:""};
    const root = {id, isConnected:true, closest: selector => selector === parent,
        querySelectorAll: () => [el], matches: () => true};
    const target = {closest: () => root};
    return {edit(v) {
        for (const f of listeners.pointerdown || []) f({target});
        if (type === "checkbox") el.checked = v;
        else el.value = v;
    }};
}
const prompt = field('txt2img_prompt');
const hr = field('hires_neg_prompt');
const other = field('audio_prompt');
const setting = field('setting_example', '#settings', 'checkbox');
const preset = field('reforge_preset_inline_name', '#reforge_preset_inline_editor');
configure();
prompt.edit("untracked");
check(false);
opts.confirm_leave = true;
configure();
check(false);
prompt.edit("draft");
check(true);
prompt.edit("untracked");
check(false);
hr.edit("new");
other.edit("lyrics");
drafts.clear("txt2img");
check(true);
drafts.clear("audio");
check(false);
setting.edit(true);
opts.sd_vae = 'Automatic';
configure();
check(true);
opts.example = true;
configure();
check(false);
preset.edit("new preset");
drafts.clear("manager");
check(true);
drafts.clear("inline");
check(false);
layout.textContent = "Unsaved layout";
check(true);
layout.textContent = "";
prompt.edit("new");
drafts.stop();
check(false);
"""


def test_confirm_leave():
    node = shutil.which("node")
    if node:
        subprocess.run([node, "-e", CHECK], cwd=Path(__file__).resolve().parents[1], check=True)
    else:
        print("Skipped browser script checks: Node.js unavailable")


if __name__ == "__main__":
    test_confirm_leave()
