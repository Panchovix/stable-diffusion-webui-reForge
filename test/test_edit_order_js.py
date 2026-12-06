import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JS_PATH = os.path.join(ROOT, "javascript", "edit-order.js")

NODE_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const jsCode = fs.readFileSync(process.argv[1], "utf8");

function makeHarness(initialOpts) {
    let keydownListener = null;
    let updatedTargets = 0;
    const context = {
        opts: Object.assign({
            keyedit_move: true,
            keyedit_delimiters: ".,\\/!?%^*;:{}=`~() ",
            keyedit_delimiters_whitespace: ["Tab", "Carriage Return", "Line Feed"],
        }, initialOpts),
        addEventListener: (name, fn) => {
            if (name === "keydown") keydownListener = fn;
        },
        updateInput: () => {
            updatedTargets++;
        },
    };
    vm.createContext(context);
    vm.runInContext(jsCode, context);
    assert(typeof keydownListener === "function", "keydown listener registered");

    function press(value, selStart, selEnd, key, modOverrides) {
        let prevented = false;
        const target = {
            value,
            selectionStart: selStart,
            selectionEnd: selEnd,
            matches: () => true,
        };
        const event = Object.assign({
            altKey: true,
            ctrlKey: false,
            metaKey: false,
            shiftKey: false,
            key,
            originalTarget: target,
            composedPath: () => [target],
            preventDefault: () => { prevented = true; },
        }, modOverrides || {});
        keydownListener(event);
        return {
            value: target.value,
            selectionStart: target.selectionStart,
            selectionEnd: target.selectionEnd,
            prevented,
            updatedTargets,
        };
    }
    return { press, context };
}

const checks = {};

// 1. Balanced brackets: moving (a, b:1.2) right swaps whole group without splitting
{
    const { press } = makeHarness();
    const res = press("(a, b:1.2), c", 3, 3, "ArrowRight");
    checks["balanced brackets move (a, b:1.2) right intact"] = (
        res.value === "c, (a, b:1.2)"
        && res.value.slice(res.selectionStart, res.selectionEnd) === "(a, b:1.2)"
    );
}

// 2. Multi-line prompts (\n in keyedit_delimiters_whitespace)
{
    const { press } = makeHarness();
    const res = press("first line\nsecond line\nthird", 14, 14, "ArrowLeft");
    checks["newlines in keyedit_delimiters_whitespace split and preserve newlines"] = (
        res.value === "second line\nfirst line\nthird"
        && res.value.slice(res.selectionStart, res.selectionEnd) === "second line"
    );
}

// 3. Semicolon / pipe delimiters when configured in opts.keyedit_delimiters
{
    const { press } = makeHarness({ keyedit_delimiters: ",;|" });
    const resSemi = press("one; two; three", 6, 6, "ArrowRight");
    const resPipe = press("alpha|beta|gamma", 0, 5, "ArrowRight");
    const resNestedPipe = press("[cat|dog]|bird", 2, 2, "ArrowRight");
    checks["configured semicolon and pipe delimiters move tokens without splitting brackets"] = (
        resSemi.value === "one; three; two"
        && resPipe.value === "beta|alpha|gamma"
        && resNestedPipe.value === "bird|[cat|dog]"
    );
}

// 4. BREAK and AND / AND_PERP boundaries
{
    const { press } = makeHarness();
    const resBreak = press("cat BREAK dog", 1, 1, "ArrowRight");
    const resAnd = press("sun AND moon", 9, 9, "ArrowLeft");
    const resAndPerp = press("sky:1.0 AND_PERP cloud:0.5", 1, 1, "ArrowRight");
    checks["BREAK, AND, and AND_PERP boundaries act as top-level separators"] = (
        resBreak.value === "dog BREAK cat"
        && resAnd.value === "moon AND sun"
        && resAndPerp.value === "cloud:0.5 AND_PERP sky:1.0"
    );
}

// 5. Escaped parentheses \(a\), b
{
    const { press } = makeHarness();
    const res = press("\\(a\\), b", 1, 1, "ArrowRight");
    checks["escaped parentheses stay intact across token swap"] = (
        res.value === "b, \\(a\\)"
        && res.value.slice(res.selectionStart, res.selectionEnd) === "\\(a\\)"
    );
}

// 6. Ctrl+Alt+ArrowLeft is ignored (does not hijack Ctrl+word movement)
{
    const { press } = makeHarness();
    const res = press("one, two", 6, 6, "ArrowLeft", { ctrlKey: true });
    checks["Ctrl+Alt+ArrowLeft does not intercept cursor movement"] = (
        res.value === "one, two" && res.prevented === false
    );
}

console.log(JSON.stringify(checks));
for (const [name, ok] of Object.entries(checks)) {
    if (!ok) {
        process.exitCode = 1;
    }
}
"""


def run_checks():
    node = shutil.which("node")
    if node is None:
        return None
    proc = subprocess.run(
        [node, "-e", NODE_HARNESS, JS_PATH],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print("NODE STDERR:", proc.stderr)
        print("NODE STDOUT:", proc.stdout)
        return 1
    checks = json.loads(proc.stdout.strip().splitlines()[-1])
    for name, ok in checks.items():
        print(f"{'ok' if ok else 'FAIL'}  {name}")
    failed = sum(1 for ok in checks.values() if not ok)
    return failed


def main():
    failed = run_checks()
    if failed is None:
        print("SKIP: node not found")
        return 0
    if failed:
        print("FAILED:", failed)
        return 1
    print("OK")
    return 0


def test_edit_order_js():
    failed = run_checks()
    if failed is None:
        import pytest
        pytest.skip("node not found")
    assert failed == 0


if __name__ == "__main__":
    sys.exit(main())
