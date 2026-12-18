import ast
import asyncio
import glob
import gzip
import os
import re
import subprocess
import sys
import tempfile
import types

import gradio
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules import gradio_frontend_perf as gfp


def _load_ui_core_route_helpers():
    """Extract _patch_gradio_core_js and _install_gradio_core_js_route from modules/ui.py without importing torch/comfy."""
    ui_path = os.path.join(ROOT, "modules", "ui.py")
    src = open(ui_path, "r", encoding="utf-8").read()
    tree = ast.parse(src, filename=ui_path)
    want = {
        "_GRADIO_CORE_JS_CACHE",
        "_GRADIO_CORE_JS_PATCHES",
        "_GRADIO_INDEX_JS_PATCHES",
        "_patch_gradio_core_js",
        "_patch_gradio_index_js",
        "_install_gradio_core_js_route",
    }
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in want:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id in want for t in node.targets):
                selected.append(node)
    mod = ast.Module(body=selected, type_ignores=[])
    ns = {"gr": gradio}
    exec(compile(mod, ui_path, "exec"), ns)
    return ns


def _gradio_assets_dir() -> str:
    return os.path.join(os.path.dirname(gradio.__file__), "templates", "frontend", "assets")


def _find_real_asset(kind: str) -> str:
    matches = sorted(glob.glob(os.path.join(_gradio_assets_dir(), f"{kind}-*.js")))
    assert len(matches) == 1, f"Expected 1 {kind}-*.js in {_gradio_assets_dir()}, found {matches}"
    return matches[0]


NODE_BEHAVIOR_HARNESS = r"""
const fs = require("fs");
const assert = require("assert");

const [origCorePath, patchedCorePath, patchedBlocksPath] = process.argv.slice(1);
const origCore = fs.readFileSync(origCorePath, "utf8");
const patchedCore = fs.readFileSync(patchedCorePath, "utf8");
const patchedBlocks = fs.readFileSync(patchedBlocksPath, "utf8");

// 1. Verify patched Blocks reload_count $effect semantics
{
    const effMatch = patchedBlocks.match(/(\w+)\(\(\)=>\{if\((\w+)\(\)>0\)(\w+)\(\(\)=>\{(\w+)\.reload\(/);
    assert(effMatch, "Expected guarded reload_count $effect in patched Blocks JS");
    let reloadCountVal = 0;
    let reads = 0;
    let reloads = 0;
    const rc = () => { reads += 1; return reloadCountVal; };
    const untrack = (fn) => fn();
    const runEffect = () => { if (rc() > 0) untrack(() => { reloads += 1; }); };

    // Initial mount (reload_count === 0): tracks rc(), does NOT reload
    runEffect();
    assert.strictEqual(reads, 1, "reload_count getter must be read on initial mount for Svelte tracking");
    assert.strictEqual(reloads, 0, "reload() must be skipped when reload_count === 0");

    // Subsequent hot reload (reload_count === 1): tracks rc() AND reloads
    reloadCountVal = 1;
    runEffect();
    assert.strictEqual(reads, 2);
    assert.strictEqual(reloads, 1, "reload() must run when reload_count > 0");
}

// 2. Execute the REAL patched AppTree (Ee) class from patched core-*.js against counting stubs
function buildCoreEnv(coreSource) {
    const startIdx = coreSource.indexOf("function _e(");
    const endIdx = coreSource.indexOf("var Le=", startIdx);
    assert(startIdx > 0 && endIdx > startIdx, "Failed to locate AppTree block in core JS");
    const snippet = coreSource.slice(startIdx, endIdx);

    const stats = {
        setRootCalls: 0,
        proxyMutations: 0,
        tickCalls: 0,
        loadedIds: [],
        hydratedNodeIds: [],
    };

    const proxyMap = new WeakMap();
    function makeDeepProxy(obj) {
        if (!obj || typeof obj !== "object") return obj;
        if (proxyMap.has(obj)) return proxyMap.get(obj);
        const p = new Proxy(obj, {
            get(target, prop, receiver) {
                const val = Reflect.get(target, prop, receiver);
                if (val && typeof val === "object") return makeDeepProxy(val);
                return val;
            },
            set(target, prop, value, receiver) {
                stats.proxyMutations += 1;
                return Reflect.set(target, prop, value, receiver);
            },
        });
        proxyMap.set(obj, p);
        return p;
    }

    const factory = new Function(
        "f", "v", "ae", "r", "I", "k", "D", "A", "G", "C", "x", "O", "oe", "stats",
        `${snippet}\nreturn { Ee, Z, q };`
    );

    const f = () => ({ val: undefined });
    const v = (sig) => sig.val;
    const ae = (sig, val, shouldProxy) => {
        stats.setRootCalls += 1;
        sig.val = shouldProxy ? makeDeepProxy(val) : val;
    };
    const r = () => (s) => s;
    const I = {};
    const k = (s) => s;
    const D = (_s, fn) => fn();
    const A = (root, prefix) => ({ toString: () => `${root}${prefix}` });
    const G = (type, clsId, _url) => {
        stats.loadedIds.push(`${type}:${clsId}`);
        return { component: Promise.resolve({ default: type }), runtime: false };
    };
    const C = async () => { stats.tickCalls += 1; };
    const x = async () => {};
    const O = ["visible", "interactive", "label", "elem_id", "scale", "loading_status", "attached_events"];
    const oe = (a, b) => JSON.stringify(a) === JSON.stringify(b);

    const mod = factory(f, v, ae, r, I, k, D, A, G, C, x, O, oe, stats);
    return { ...mod, stats };
}

async function runCoreChecks() {
    const components = [
        { id: 1, type: "column", props: { visible: true }, component_class_id: "col" },
        { id: 2, type: "textbox", props: { visible: true, value: "hello", label: "A" }, component_class_id: "tb" },
        { id: 3, type: "dropdown", props: { visible: false, value: "x", choices: ["x"] }, component_class_id: "dd" },
        { id: 4, type: "dropdown", props: { visible: false, value: "y", choices: ["y"] }, component_class_id: "dd" },
        { id: 5, type: "tabs", props: { visible: true, selected: "t1" }, component_class_id: "tabs" },
        { id: 6, type: "tabitem", props: { visible: true, id: "t1", label: "Tab 1" }, component_class_id: "ti" },
        { id: 7, type: "textbox", props: { visible: true, value: "in-tab1" }, component_class_id: "tb" },
        { id: 8, type: "tabitem", props: { visible: true, id: "t2", label: "Tab 2" }, component_class_id: "ti" },
        { id: 9, type: "textbox", props: { visible: true, value: "in-tab2" }, component_class_id: "tb" },
    ];
    const layout = {
        id: 0,
        children: [
            {
                id: 1,
                children: [
                    { id: 2, children: [] },
                    { id: 3, children: [] },
                    { id: 4, children: [] },
                    {
                        id: 5,
                        children: [
                            { id: 6, children: [{ id: 7, children: [] }] },
                            { id: 8, children: [{ id: 9, children: [] }] },
                        ],
                    },
                ],
            },
        ],
    };
    const deps = [
        { id: 0, inputs: [2], outputs: [3], targets: [[2, "change"], [2, "input"]] }, // duplicate id in same dep -> first wins
        { id: 1, inputs: [2], outputs: [3], targets: [[2, "submit"]] },
        { id: 2, inputs: [3], outputs: [4], targets: [[3, ""], [3, "change"]] },      // falsy first event -> skipped
        { id: 3, inputs: [7], outputs: [9], targets: [[7, "blur"], [9, "focus"]] },
    ];
    const cfg = { root: "http://127.0.0.1:7860", api_prefix: "/gradio_api", fill_height: false };

    const clone = (o) => JSON.parse(JSON.stringify(o));
    const origEnv = buildCoreEnv(origCore);
    const patchedEnv = buildCoreEnv(patchedCore);

    const origTree = new origEnv.Ee(clone(components), clone(layout), clone(deps), cfg, {}, (s) => s, () => {});
    const patchedTree = new patchedEnv.Ee(clone(components), clone(layout), clone(deps), cfg, {}, (s) => s, () => {});

    // (2a) Original sets root twice and mutates through proxy during construction; patched sets root ONCE with 0 proxy mutations!
    assert.strictEqual(origEnv.stats.setRootCalls, 2, "Original constructor assigns this.root twice");
    assert(origEnv.stats.proxyMutations > 10, "Original constructor mutates heavily through Svelte proxy");
    assert.strictEqual(patchedEnv.stats.setRootCalls, 1, "Patched constructor must assign this.root exactly ONCE");
    assert.strictEqual(patchedEnv.stats.proxyMutations, 0, "Patched constructor must perform 0 proxy mutations");

    // (2b) Exact attached_events parity across all nodes (including duplicate-id and falsy-first edge cases)
    for (const id of [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]) {
        const onode = origEnv.Z(origTree.root, id);
        const pnode = patchedTree._find(id);
        assert(onode && pnode, `Node ${id} must exist`);
        assert.deepStrictEqual(
            pnode.props.shared_props.attached_events,
            onode.props.shared_props.attached_events,
            `attached_events mismatch for node ${id}`
        );
    }
    assert.deepStrictEqual(patchedTree._find(2).props.shared_props.attached_events, ["change", "submit"]);
    assert.deepStrictEqual(patchedTree._find(3).props.shared_props.attached_events, []);
    assert.deepStrictEqual(patchedTree._find(7).props.shared_props.attached_events, ["blur"]);
    assert.deepStrictEqual(patchedTree._find(9).props.shared_props.attached_events, ["focus"]);

    // (2c) _find returns the exact same proxied object reference as Z(this.root, id)
    for (const id of [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]) {
        assert.strictEqual(patchedTree._find(id), patchedEnv.Z(patchedTree.root, id), `Proxy identity mismatch for ${id}`);
    }
    assert(patchedTree._nm instanceof Map && patchedTree._nm.size === 10);

    // (2d) Invisible node staying invisible skips await C() and G() hydration, while still updating props
    patchedEnv.stats.tickCalls = 0;
    patchedEnv.stats.loadedIds.length = 0;
    await patchedTree.update_state(3, { visible: false, choices: ["x", "z"] }, true);
    assert.strictEqual(patchedEnv.stats.tickCalls, 0, "Invisible-staying-invisible must skip tick()");
    assert.strictEqual(patchedEnv.stats.loadedIds.length, 0, "Invisible-staying-invisible must skip G()");
    assert.strictEqual(patchedTree._find(3).component, null);
    assert.deepStrictEqual(patchedTree._find(3).props.props.choices, ["x", "z"]);

    // (2d) Invisible node becoming visible hydrates ONLY itself (not sibling node 4)
    await patchedTree.update_state(3, { visible: true }, true);
    assert(patchedEnv.stats.tickCalls >= 2, "Becoming visible must await tick()");
    assert.strictEqual(patchedEnv.stats.loadedIds.length, 1, "Only target node 3 should hydrate");
    assert(patchedTree._find(3).component !== null, "Node 3 must now have component");
    assert.strictEqual(patchedTree._find(4).component, null, "Sibling invisible node 4 must stay null");

    // (2d) Non-existent ID with n=true must not throw
    await patchedTree.update_state(999999, { visible: true }, true);

    // (2c) rerender invalidates _nm and exposes newly added nodes
    patchedTree.rerender(
        [
            { id: 1, type: "column", props: { visible: true }, component_class_id: "col" },
            { id: 99, type: "textbox", props: { visible: true, value: "rerendered" }, component_class_id: "tb" },
        ],
        { id: 1, children: [{ id: 99, children: [] }] }
    );
    assert.strictEqual(patchedTree._nm, null, "rerender must invalidate _nm");
    assert.strictEqual(patchedTree._find(99).props.props.value, "rerendered");
    assert.strictEqual(patchedTree._find(2), null, "Old removed child must no longer be found");

    // (2a)+(2c) reload builds plain tree (1 set root) and resets _nm
    patchedEnv.stats.setRootCalls = 0;
    patchedEnv.stats.proxyMutations = 0;
    patchedTree.reload(clone(components), clone(layout), clone(deps), cfg);
    assert.strictEqual(patchedEnv.stats.setRootCalls, 1, "reload() must assign this.root once");
    assert.strictEqual(patchedEnv.stats.proxyMutations, 0, "reload() must perform 0 proxy mutations during build");
    assert.strictEqual(patchedTree._nm, null, "reload() must invalidate _nm");
    assert.strictEqual(patchedTree._find(2).props.props.value, "hello");

    // (2c-iv) render_previously_invisible_children must sync live component state (#m)
    // before pushing tree props (#p) so text typed before requestAnimationFrame is not clobbered.
    {
        const rafQueue = [];
        globalThis.requestAnimationFrame = (cb) => { rafQueue.push(cb); return rafQueue.length; };
        let liveSearchVal = "";
        let pushedProps = null;
        patchedTree.register_component(
            9,
            (props) => {
                pushedProps = props;
                if ("value" in props) liveSearchVal = props.value;
            },
            async () => ({ value: liveSearchVal })
        );
        const renderPromise = patchedTree.render_previously_invisible_children(8);
        // Wait until requestAnimationFrame is queued, then simulate the user typing before rAF fires.
        for (let i = 0; i < 6 && rafQueue.length === 0; i++) {
            await Promise.resolve();
        }
        assert.strictEqual(rafQueue.length, 1, "Expected render_previously_invisible_children to wait on rAF");
        liveSearchVal = "live previews";
        rafQueue.shift()();
        await renderPromise;
        assert.strictEqual(liveSearchVal, "live previews", "Patched render_previously_invisible_children must preserve user edits typed before rAF");
        assert.strictEqual(pushedProps && pushedProps.value, "live previews");
        assert.strictEqual(patchedTree._find(9).props.props.value, "live previews");
    }

    console.log("NODE_CORE_BEHAVIOR_OK");
}

runCoreChecks().catch((err) => {
    console.error(err);
    process.exit(1);
});
"""


def test_match_gradio_perf_asset():
    assert gfp.match_gradio_perf_asset("/assets/Blocks-MVtqv0lS.js") == "Blocks"
    assert gfp.match_gradio_perf_asset("/webui/assets/core-CxhDJ6TN.js") == "core"
    assert gfp.match_gradio_perf_asset("/assets/Index-CZm3ttAA.js") == "Index"
    assert gfp.match_gradio_perf_asset("assets/Blocks-abc_123.js") == "Blocks"
    assert gfp.match_gradio_perf_asset("/assets/flowGraphMathBlocks-DppibCRE.js") is None
    assert gfp.match_gradio_perf_asset("/assets/mermaid.core-8yoUZAZ_.js") is None
    assert gfp.match_gradio_perf_asset("/assets/index-GzHUabCe.js") is None
    assert gfp.match_gradio_perf_asset("/assets/Blocks-MVtqv0lS.js.map") is None
    assert gfp.match_gradio_perf_asset("") is None


def test_real_gradio_assets_patch_syntax_and_behavior():
    blocks_path = _find_real_asset("Blocks")
    core_path = _find_real_asset("core")

    blocks_raw = open(blocks_path, "rb").read()
    core_raw = open(core_path, "rb").read()

    blocks_patched, blocks_ok = gfp.patch_gradio_asset("Blocks", blocks_raw)
    core_patched, core_ok = gfp.patch_gradio_asset("core", core_raw)

    assert blocks_ok is True
    assert core_ok is True
    assert blocks_patched != blocks_raw
    assert core_patched != core_raw

    # Idempotency / safety: already-patched assets must NOT double-patch
    blocks_second, blocks_second_ok = gfp.patch_gradio_asset("Blocks", blocks_patched)
    core_second, core_second_ok = gfp.patch_gradio_asset("core", core_patched)
    assert blocks_second_ok is False and blocks_second == blocks_patched
    assert core_second_ok is False and core_second == core_patched

    with tempfile.TemporaryDirectory() as tmpdir:
        p_blocks = os.path.join(tmpdir, "Blocks-patched.mjs")
        p_core = os.path.join(tmpdir, "core-patched.mjs")
        with open(p_blocks, "wb") as f:
            f.write(blocks_patched)
        with open(p_core, "wb") as f:
            f.write(core_patched)

        # Syntax check both patched real ES modules with Node
        for js_file in (p_blocks, p_core):
            chk = subprocess.run(["node", "--check", js_file], capture_output=True, text=True)
            assert chk.returncode == 0, f"node --check failed on {js_file}: {chk.stderr}"

        # Behavioral verification in Node against real patched classes/effects
        beh = subprocess.run(
            ["node", "-e", NODE_BEHAVIOR_HARNESS, core_path, p_core, p_blocks],
            capture_output=True,
            text=True,
        )
        assert beh.returncode == 0 and "NODE_CORE_BEHAVIOR_OK" in beh.stdout, beh.stdout + beh.stderr

        # Also verify chaining on top of modules/ui.py's _patch_gradio_core_js (live server route!)
        ui_ns = _load_ui_core_route_helpers()

        ui_prepatched_str, ui_ok = ui_ns["_patch_gradio_core_js"](core_raw.decode("utf-8"))
        assert ui_ok is True
        chained_bytes, chained_ok = gfp.patch_gradio_asset("core", ui_prepatched_str.encode("utf-8"))
        assert chained_ok is True
        assert chained_bytes != ui_prepatched_str.encode("utf-8")
        assert b"_zCache.delete(this.root),this._nm=null," in chained_bytes
        # Idempotency on chained output
        chained_again, chained_again_ok = gfp.patch_gradio_asset("core", chained_bytes)
        assert chained_again_ok is False and chained_again == chained_bytes

        p_core_chained = os.path.join(tmpdir, "core-chained-patched.mjs")
        with open(p_core_chained, "wb") as f:
            f.write(chained_bytes)
        chk_chained = subprocess.run(["node", "--check", p_core_chained], capture_output=True, text=True)
        assert chk_chained.returncode == 0, f"node --check failed on chained core: {chk_chained.stderr}"
        beh_chained = subprocess.run(
            ["node", "-e", NODE_BEHAVIOR_HARNESS, core_path, p_core_chained, p_blocks],
            capture_output=True,
            text=True,
        )
        assert beh_chained.returncode == 0 and "NODE_CORE_BEHAVIOR_OK" in beh_chained.stdout, (
            beh_chained.stdout + beh_chained.stderr
        )

        # Also verify Dropdown Index-*.js stale filtered_indices patch matches exactly 1 Index asset and passes node --check
        index_matches = []
        for idx_path in sorted(glob.glob(os.path.join(_gradio_assets_dir(), "Index-*.js"))):
            raw_idx = open(idx_path, "rb").read()
            patched_idx, ok_idx = gfp.patch_gradio_asset("Index", raw_idx)
            if ok_idx:
                index_matches.append((idx_path, patched_idx))
                # Idempotent: second patch returns False
                again_idx, again_ok = gfp.patch_gradio_asset("Index", patched_idx)
                assert again_ok is False and again_idx == patched_idx
                p_dd = os.path.join(tmpdir, "Index-dropdown-patched.mjs")
                with open(p_dd, "wb") as f:
                    f.write(patched_idx)
                chk_dd = subprocess.run(["node", "--check", p_dd], capture_output=True, text=True)
                assert chk_dd.returncode == 0, f"node --check failed on patched dropdown: {chk_dd.stderr}"
        assert len(index_matches) == 1, f"Expected exactly 1 Dropdown Index-*.js asset to patch, got {len(index_matches)}"


def test_non_matching_assets_fall_back_untouched():
    unknown_js = b"export default function Blocks() { return 42; }\n"
    out_b, ok_b = gfp.patch_gradio_asset("Blocks", unknown_js)
    assert ok_b is False and out_b == unknown_js

    out_c, ok_c = gfp.patch_gradio_asset("core", unknown_js)
    assert ok_c is False and out_c == unknown_js

    # Non-UTF-8 bytes fall back cleanly without raising
    bad_bytes = b"\xff\xfe\x00not-utf8"
    out_bad, ok_bad = gfp.patch_gradio_asset("core", bad_bytes)
    assert ok_bad is False and out_bad == bad_bytes

    # Partial match on core-*.js must abort atomically and return original bytes untouched
    core_raw = open(_find_real_asset("core"), "r", encoding="utf-8").read()
    broken_core = core_raw.replace("async get_state(", "async renamed_get_state(", 1)
    assert broken_core != core_raw
    out_partial, ok_partial = gfp.patch_core_js(broken_core)
    assert ok_partial is False and out_partial == broken_core


def test_etag_helpers():
    assert gfp.make_patched_etag('"abc123"', b"data") == '"abc123-rfperf2"'
    assert gfp.make_patched_etag('W/"abc123"', b"data") == 'W/"abc123-rfperf2"'
    assert gfp.make_patched_etag("6.33.0", b"data") == '"6.33.0-rfperf2"'
    fallback = gfp.make_patched_etag(None, b"data")
    assert fallback.startswith('"') and fallback.endswith('-rfperf2"')

    assert gfp.etag_matches_if_none_match('"abc-rfperf2"', '"abc-rfperf2"') is True
    assert gfp.etag_matches_if_none_match('W/"abc-rfperf2"', '"abc-rfperf2"') is True
    assert gfp.etag_matches_if_none_match('"other", "abc-rfperf2"', '"abc-rfperf2"') is True
    assert gfp.etag_matches_if_none_match("*", '"abc-rfperf2"') is True
    assert gfp.etag_matches_if_none_match('"abc"', '"abc-rfperf2"') is False
    assert gfp.etag_matches_if_none_match("", '"abc-rfperf2"') is False


def _asgi_request_raw(app, path: str, query_string: bytes = b"", headers: list[tuple[bytes, bytes]] | None = None):
    """Run a single GET request directly through the ASGI stack, returning raw and merged headers."""
    req_headers = [(b"host", b"127.0.0.1:7860")]
    if headers:
        req_headers.extend(headers)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query_string,
        "root_path": "",
        "headers": req_headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 7860),
        "extensions": {"http.response.pathsend": {}},
    }

    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    raw_hdrs = list(start.get("headers") or ())
    hdrs = {}
    for hk, hv in raw_hdrs:
        lk = hk.decode("latin-1").lower()
        hdrs[lk] = f"{hdrs[lk]}, {hv.decode('latin-1')}" if lk in hdrs else hv.decode("latin-1")
    return start["status"], raw_hdrs, hdrs, body


def _asgi_request(app, path: str, query_string: bytes = b"", headers: list[tuple[bytes, bytes]] | None = None):
    """Run a single GET request directly through the ASGI stack to inspect exact wire bytes."""
    status, _raw_hdrs, hdrs, body = _asgi_request_raw(app, path, query_string=query_string, headers=headers)
    return status, hdrs, body


def _make_setup_middleware_app():
    from gradio.brotli_middleware import BrotliMiddleware
    from modules import initialize_util

    # Ensure shared_cmd_options.cmd_opts exists for configure_cors_middleware
    from modules import shared_cmd_options

    if not hasattr(shared_cmd_options, "cmd_opts"):
        shared_cmd_options.cmd_opts = types.SimpleNamespace(
            cors_allow_origins=None,
            cors_allow_origins_regex=None,
        )

    app = FastAPI()
    # Mirror real Gradio 6.33.0: BrotliMiddleware is added INSIDE before setup_middleware()
    app.add_middleware(BrotliMiddleware, quality=4)
    return app, initialize_util


def test_gradio_frontend_perf_middleware_real_assets_etag_304_and_no_double_gzip():
    blocks_path = _find_real_asset("Blocks")
    core_path = _find_real_asset("core")
    blocks_name = os.path.basename(blocks_path)
    core_name = os.path.basename(core_path)
    blocks_expected, _ = gfp.patch_gradio_asset("Blocks", open(blocks_path, "rb").read())
    core_expected, _ = gfp.patch_gradio_asset("core", open(core_path, "rb").read())

    app, initialize_util = _make_setup_middleware_app()
    initialize_util._GRADIO_ASSET_PERF_CACHE.clear()
    hits = {"blocks": 0, "core": 0, "unknown": 0, "other": 0}

    @app.get(f"/assets/{blocks_name}")
    def _serve_blocks():
        hits["blocks"] += 1
        return FileResponse(blocks_path, headers={"Cache-Control": "public, max-age=31536000"})

    @app.get(f"/assets/{core_name}")
    def _serve_core():
        hits["core"] += 1
        return FileResponse(core_path, headers={"Cache-Control": "public, max-age=31536000"})

    @app.get("/assets/core-FUTURE99.js")
    def _serve_unknown():
        hits["unknown"] += 1
        return Response(
            content=b"export const future = " + b"x" * 1500 + b";\n",
            media_type="application/javascript",
            headers={"ETag": '"future-orig"'},
        )

    @app.get("/assets/index-OTHER.js")
    def _serve_other():
        hits["other"] += 1
        return PlainTextResponse("console.log('other');", media_type="application/javascript")

    initialize_util.setup_middleware(app)

    try:
        # 1. Blocks-*.js with browser Accept-Encoding: gzip, deflate, br (tests BrotliMiddleware bypass + single gzip!)
        status, hdrs, wire_body = _asgi_request(
            app,
            f"/assets/{blocks_name}",
            headers=[(b"accept-encoding", b"gzip, deflate, br")],
        )
        assert status == 200
        assert hits["blocks"] == 1
        assert hdrs.get("content-encoding") == "gzip"
        assert int(hdrs["content-length"]) == len(wire_body)
        assert hdrs["etag"].endswith('-rfperf2"')
        vary_tokens = [t.strip().lower() for t in hdrs.get("vary", "").split(",") if t.strip()]
        assert vary_tokens.count("accept-encoding") == 1
        # Decompress ONCE -> must equal exact patched UTF-8 JS (proves NO double-gzip and NO brotli corruption!)
        assert gzip.decompress(wire_body) == blocks_expected
        blocks_etag = hdrs["etag"]

        # 2. Cached identity request (no gzip) -> hits cache, exact uncompressed Content-Length
        status_id, hdrs_id, body_id = _asgi_request(
            app,
            f"/assets/{blocks_name}",
            headers=[(b"accept-encoding", b"identity")],
        )
        assert status_id == 200
        assert hits["blocks"] == 1, "Second request must be served from in-memory cache"
        assert "content-encoding" not in hdrs_id
        assert int(hdrs_id["content-length"]) == len(blocks_expected)
        assert body_id == blocks_expected
        assert hdrs_id["etag"] == blocks_etag

        # 3. Conditional 304 Not Modified on matching patched ETag (even with Accept-Encoding: gzip)
        status_304, hdrs_304, body_304 = _asgi_request(
            app,
            f"/assets/{blocks_name}",
            headers=[
                (b"accept-encoding", b"gzip"),
                (b"if-none-match", blocks_etag.encode("ascii")),
            ],
        )
        assert status_304 == 304
        assert body_304 == b""
        assert hdrs_304["etag"] == blocks_etag
        assert "content-encoding" not in hdrs_304
        assert hits["blocks"] == 1

        # 4. Stale unpatched ETag must NOT get 304; must return 200 with patched asset
        orig_etag = blocks_etag.replace("-rfperf2", "")
        status_stale, hdrs_stale, wire_stale = _asgi_request(
            app,
            f"/assets/{blocks_name}",
            headers=[
                (b"accept-encoding", b"gzip"),
                (b"if-none-match", orig_etag.encode("ascii")),
            ],
        )
        assert status_stale == 200
        assert hdrs_stale["etag"] == blocks_etag
        assert gzip.decompress(wire_stale) == blocks_expected

        # 5. core-*.js patched + cached + single-gzipped
        c_status, c_hdrs, c_wire = _asgi_request(
            app,
            f"/assets/{core_name}",
            headers=[(b"accept-encoding", b"gzip, br")],
        )
        assert c_status == 200
        assert hits["core"] == 1
        assert c_hdrs.get("content-encoding") == "gzip"
        assert int(c_hdrs["content-length"]) == len(c_wire)
        assert c_hdrs["etag"].endswith('-rfperf2"')
        assert gzip.decompress(c_wire) == core_expected

        # 6. Cache miss when client already has patched ETag (e.g., after server restart) -> 304 after populating cache
        core_etag = c_hdrs["etag"]
        initialize_util._GRADIO_ASSET_PERF_CACHE.clear()
        c_304_status, c_304_hdrs, c_304_body = _asgi_request(
            app,
            f"/assets/{core_name}",
            headers=[
                (b"accept-encoding", b"gzip"),
                (b"if-none-match", core_etag.encode("ascii")),
            ],
        )
        assert c_304_status == 304
        assert c_304_body == b""
        assert c_304_hdrs["etag"] == core_etag
        assert hits["core"] == 2

        # 7. Unrecognized future asset falls back untouched (no -rfperf1, original ETag preserved)
        u_status, u_hdrs, u_wire = _asgi_request(
            app,
            "/assets/core-FUTURE99.js",
            headers=[(b"accept-encoding", b"gzip")],
        )
        assert u_status == 200
        assert u_hdrs["etag"] == '"future-orig"'
        assert gzip.decompress(u_wire) == b"export const future = " + b"x" * 1500 + b";\n"

        # 7b. Unrecognized asset still honors 304 on original ETag
        u304_status, u304_hdrs, u304_body = _asgi_request(
            app,
            "/assets/core-FUTURE99.js",
            headers=[(b"if-none-match", b'"future-orig"')],
        )
        assert u304_status == 304
        assert u304_hdrs["etag"] == '"future-orig"'
        assert u304_body == b""

        # 8. Non-target asset & 404 pass through untouched without populating perf cache
        o_status, _, o_body = _asgi_request(app, "/assets/index-OTHER.js")
        assert o_status == 200 and o_body == b"console.log('other');"
        m_status, _, _ = _asgi_request(app, "/assets/Blocks-MISSING.js")
        assert m_status == 404
    finally:
        initialize_util._GRADIO_ASSET_PERF_CACHE.clear()


def test_gradio_frontend_perf_middleware_chains_with_ui_core_route():
    """Verify live ReForge route order: _GradioFrontendPerfMiddleware wraps ui._install_gradio_core_js_route."""
    ui_ns = _load_ui_core_route_helpers()

    core_path = _find_real_asset("core")
    core_name = os.path.basename(core_path)
    raw_core_str = open(core_path, "r", encoding="utf-8").read()
    ui_prepatched, ui_ok = ui_ns["_patch_gradio_core_js"](raw_core_str)
    assert ui_ok is True
    expected_chained, chained_ok = gfp.patch_gradio_asset("core", ui_prepatched.encode("utf-8"))
    assert chained_ok is True

    app, initialize_util = _make_setup_middleware_app()
    ui_ns["_install_gradio_core_js_route"](app)
    initialize_util.setup_middleware(app)
    initialize_util._GRADIO_ASSET_PERF_CACHE.clear()
    try:
        status, hdrs, wire_body = _asgi_request(
            app,
            f"/assets/{core_name}",
            headers=[(b"accept-encoding", b"gzip, deflate, br")],
        )
        assert status == 200
        assert hdrs.get("content-encoding") == "gzip"
        assert int(hdrs["content-length"]) == len(wire_body)
        assert hdrs["etag"].endswith('-rfperf2"')
        assert "-reforge-o1-rfperf2" in hdrs["etag"]
        assert gzip.decompress(wire_body) == expected_chained

        # 304 on matching chained ETag
        s304, h304, b304 = _asgi_request(
            app,
            f"/assets/{core_name}",
            headers=[(b"if-none-match", hdrs["etag"].encode("ascii"))],
        )
        assert s304 == 304 and b304 == b"" and h304["etag"] == hdrs["etag"]
    finally:
        initialize_util._GRADIO_ASSET_PERF_CACHE.clear()


def test_cached_index_html_middleware_theme_query_strings():
    from modules import initialize_util, shared, ui_gradio_extensions

    if not hasattr(ui_gradio_extensions, "reload_generation"):
        ui_gradio_extensions.reload_generation = 0

    app, _ = _make_setup_middleware_app()
    calls = []

    @app.get("/")
    def _index(request: Request):
        qs = request.url.query
        calls.append(qs)
        return HTMLResponse(f"<html>qs={qs}|" + ("z" * 2048) + "</html>")

    saved_demo = getattr(shared, "demo", None)
    initialize_util._INDEX_HTML_CACHE.clear()
    try:
        shared.demo = types.SimpleNamespace(config={"v": 1}, share=False)
        initialize_util.setup_middleware(app)

        with TestClient(app) as client:
            # Empty query string caches cleanly
            r0a = client.get("/", headers={"Accept-Encoding": "identity"})
            r0b = client.get("/", headers={"Accept-Encoding": "gzip"})
            assert len(calls) == 1
            assert r0a.text.startswith("<html>qs=|")
            assert r0b.text == r0a.text
            assert r0b.headers.get("content-encoding") == "gzip"

            # ?__theme=dark is cached under its own key (miss once, then hit for both identity and gzip)
            rd1 = client.get("/?__theme=dark", headers={"Accept-Encoding": "identity"})
            rd2 = client.get("/?__theme=dark", headers={"Accept-Encoding": "identity"})
            rd3 = client.get("/?__theme=dark", headers={"Accept-Encoding": "gzip"})
            assert len(calls) == 2
            assert rd1.text.startswith("<html>qs=__theme=dark|")
            assert rd2.text == rd1.text
            assert rd3.text == rd1.text
            assert rd3.headers.get("content-encoding") == "gzip"

            # ?__theme=light is cached under its own key
            rl1 = client.get("/?__theme=light", headers={"Accept-Encoding": "gzip"})
            rl2 = client.get("/?__theme=light", headers={"Accept-Encoding": "identity"})
            assert len(calls) == 3
            assert rl1.text.startswith("<html>qs=__theme=light|")
            assert rl2.text == rl1.text

            # Arbitrary / unsafe / compound query strings MUST NOT be cached
            ra1 = client.get("/?foo=bar", headers={"Accept-Encoding": "identity"})
            ra2 = client.get("/?foo=bar", headers={"Accept-Encoding": "identity"})
            rb1 = client.get("/?__theme=custom", headers={"Accept-Encoding": "identity"})
            rc1 = client.get("/?__theme=dark&view=api", headers={"Accept-Encoding": "identity"})
            assert len(calls) == 7
            assert ra1.text.startswith("<html>qs=foo=bar|")
            assert ra2.text == ra1.text
            assert rb1.text.startswith("<html>qs=__theme=custom|")
            assert rc1.text.startswith("<html>qs=__theme=dark&view=api|")

            # Config change invalidates cached theme entries cleanly
            shared.demo.config = {"v": 2}
            rd_after = client.get("/?__theme=dark", headers={"Accept-Encoding": "identity"})
            assert len(calls) == 8
            assert rd_after.text.startswith("<html>qs=__theme=dark|")
    finally:
        initialize_util._INDEX_HTML_CACHE.clear()
        shared.demo = saved_demo


def _make_share_template_context():
    return {
        "base_url": "./",
        "config": {
            "title": "reForge",
            "simple_description": "test",
            "thumbnail": "",
            "root": "https://abc123.gradio.live",
            "is_colab": True,
            "body_css": {},
        },
        "gradio_api_info": {},
    }


def _assert_local_share_html(html: str):
    js_match = re.search(r'src="(\./assets/index-[^"]+\.js)"', html)
    css_match = re.search(r'href="(\./assets/index-[^"]+\.css)"', html)
    assert js_match is not None, "Expected local ./assets/index-*.js script tag"
    assert css_match is not None, "Expected local ./assets/index-*.css stylesheet tag"
    assets_dir = _gradio_assets_dir()
    assert os.path.isfile(os.path.join(assets_dir, os.path.basename(js_match.group(1))))
    assert os.path.isfile(os.path.join(assets_dir, os.path.basename(css_match.group(1))))
    assert "gradio.s3-us-west-2.amazonaws.com" not in html
    assert "isColab" in html
    assert "iframeResizer" in html
    assert '<base href="./"' in html
    assert "<script" in html and "script.js" in html
    assert '<link rel="stylesheet"' in html and "style.css" in html
    assert '<meta name="referrer" content="no-referrer"/>' in html


def test_share_template_redirects_to_local_index_assets():
    from modules import shared, ui_gradio_extensions

    # 1. Direct helper unit checks across all Starlette calling conventions
    req_sentinel = object()
    ctx = {"base_url": "./"}

    kw_in = {"request": req_sentinel, "name": "frontend/share.html", "context": ctx}
    a1, k1 = ui_gradio_extensions._rewrite_share_template_args((), kw_in)
    assert a1 == () and k1["name"] == "frontend/index.html"
    assert kw_in["name"] == "frontend/share.html", "Helper must not mutate caller kwargs dict"

    a2, k2 = ui_gradio_extensions._rewrite_share_template_args(("frontend/share.html", {"request": req_sentinel}), {})
    assert a2 == ("frontend/index.html", {"request": req_sentinel}) and k2 == {}

    a3, k3 = ui_gradio_extensions._rewrite_share_template_args((req_sentinel, "frontend/share.html", ctx), {})
    assert a3 == (req_sentinel, "frontend/index.html", ctx) and k3 == {}

    a4, k4 = ui_gradio_extensions._rewrite_share_template_args((req_sentinel, "frontend/index.html", ctx), {})
    assert a4 == (req_sentinel, "frontend/index.html", ctx) and k4 == {}

    a5, k5 = ui_gradio_extensions._rewrite_share_template_args((), {"name": "other.html"})
    assert a5 == () and k5 == {"name": "other.html"}

    saved_orig = shared.GradioTemplateResponseOriginal
    saved_tpl_resp = gradio.routes.templates.TemplateResponse
    saved_opts = shared.opts
    saved_cmd_opts = shared.cmd_opts
    saved_gen = ui_gradio_extensions.reload_generation
    try:
        shared.opts = types.SimpleNamespace(
            localization="None",
            gradio_theme="Default",
            disable_all_extensions="none",
        )
        shared.cmd_opts = types.SimpleNamespace(
            theme=None,
            disable_all_extensions=False,
            disable_extra_extensions=False,
        )

        # 2. Verify reload_javascript() rewrites keyword name=, args[0], and args[1] before calling original
        seen_calls = []

        def _spy_original(*args, **kwargs):
            seen_calls.append((args, kwargs))
            return HTMLResponse("<html><head></head><body></body></html>")

        shared.GradioTemplateResponseOriginal = _spy_original
        ui_gradio_extensions.reload_javascript()

        gradio.routes.templates.TemplateResponse(request=req_sentinel, name="frontend/share.html", context=ctx)
        gradio.routes.templates.TemplateResponse("frontend/share.html", {"request": req_sentinel})
        gradio.routes.templates.TemplateResponse(req_sentinel, "frontend/share.html", ctx)

        assert seen_calls[0][1]["name"] == "frontend/index.html"
        assert seen_calls[1][0][0] == "frontend/index.html"
        assert seen_calls[2][0][1] == "frontend/index.html"

        # 3. Render REAL Gradio 6.33 templates with simulated blocks.share = True request
        shared.GradioTemplateResponseOriginal = saved_orig
        ui_gradio_extensions.reload_javascript()

        req = Request(
            {
                "type": "http",
                "method": "GET",
                "scheme": "http",
                "path": "/",
                "raw_path": b"/",
                "query_string": b"",
                "headers": [(b"host", b"127.0.0.1:7860")],
                "server": ("127.0.0.1", 7860),
                "client": ("127.0.0.1", 12345),
            }
        )
        resp = gradio.routes.templates.TemplateResponse(
            request=req,
            name="frontend/share.html",
            context=_make_share_template_context(),
        )
        assert resp.status_code == 200
        assert int(resp.headers["content-length"]) == len(resp.body)
        _assert_local_share_html(resp.body.decode("utf-8"))
    finally:
        shared.GradioTemplateResponseOriginal = saved_orig
        gradio.routes.templates.TemplateResponse = saved_tpl_resp
        shared.opts = saved_opts
        shared.cmd_opts = saved_cmd_opts
        ui_gradio_extensions.reload_generation = saved_gen


def test_gradio_frontend_perf_middleware_cache_control_no_cache_no_duplicates():
    ui_ns = _load_ui_core_route_helpers()
    blocks_path = _find_real_asset("Blocks")
    blocks_name = os.path.basename(blocks_path)
    core_path = _find_real_asset("core")
    core_name = os.path.basename(core_path)

    app, initialize_util = _make_setup_middleware_app()
    # Install real ui.py core-*.js route (which emits Cache-Control: no-cache)
    ui_ns["_install_gradio_core_js_route"](app)

    # Blocks-*.js route with NO upstream Cache-Control (mirrors Gradio StaticFiles)
    @app.get(f"/assets/{blocks_name}")
    def _serve_blocks_no_cc():
        return FileResponse(blocks_path)

    # Blocks-*.js route with aggressive upstream Cache-Control (must be normalized to no-cache)
    @app.get(f"/sub/assets/{blocks_name}")
    def _serve_blocks_max_age():
        return FileResponse(blocks_path, headers={"Cache-Control": "public, max-age=31536000"})

    initialize_util.setup_middleware(app)
    initialize_util._GRADIO_ASSET_PERF_CACHE.clear()

    def _cc_values(raw_hdrs):
        return [hv.decode("latin-1") for hk, hv in raw_hdrs if hk.lower() == b"cache-control"]

    try:
        for asset_path in (f"/assets/{blocks_name}", f"/sub/assets/{blocks_name}", f"/assets/{core_name}"):
            # 200 gzip (cache miss)
            s_gz, raw_gz, hdrs_gz, _ = _asgi_request_raw(
                app, asset_path, headers=[(b"accept-encoding", b"gzip, br")]
            )
            assert s_gz == 200
            assert _cc_values(raw_gz) == ["no-cache"], f"Duplicate/missing Cache-Control on 200 gzip {asset_path}: {raw_gz}"
            etag = hdrs_gz["etag"]

            # 200 identity (cache hit)
            s_id, raw_id, _, _ = _asgi_request_raw(
                app, asset_path, headers=[(b"accept-encoding", b"identity")]
            )
            assert s_id == 200
            assert _cc_values(raw_id) == ["no-cache"], f"Duplicate/missing Cache-Control on 200 identity {asset_path}: {raw_id}"

            # 304 Not Modified (cache hit)
            s_304, raw_304, hdrs_304, body_304 = _asgi_request_raw(
                app,
                asset_path,
                headers=[(b"accept-encoding", b"gzip"), (b"if-none-match", etag.encode("ascii"))],
            )
            assert s_304 == 304 and body_304 == b"" and hdrs_304["etag"] == etag
            assert _cc_values(raw_304) == ["no-cache"], f"Duplicate/missing Cache-Control on 304 hit {asset_path}: {raw_304}"

            # 304 Not Modified (cache miss after restart)
            initialize_util._GRADIO_ASSET_PERF_CACHE.clear()
            s_304_miss, raw_304_miss, hdrs_304_miss, body_304_miss = _asgi_request_raw(
                app,
                asset_path,
                headers=[(b"accept-encoding", b"gzip"), (b"if-none-match", etag.encode("ascii"))],
            )
            assert s_304_miss == 304 and body_304_miss == b"" and hdrs_304_miss["etag"] == etag
            assert _cc_values(raw_304_miss) == ["no-cache"], f"Duplicate/missing Cache-Control on 304 miss {asset_path}: {raw_304_miss}"
    finally:
        initialize_util._GRADIO_ASSET_PERF_CACHE.clear()


def test_cached_index_html_middleware_share_mode_serves_local_assets():
    from modules import initialize_util, shared, ui_gradio_extensions

    app, _ = _make_setup_middleware_app()
    calls = []

    @app.get("/")
    def _index(request: Request):
        calls.append(bool(getattr(shared.demo, "share", False)))
        template = "frontend/share.html" if getattr(shared.demo, "share", False) else "frontend/index.html"
        return gradio.routes.templates.TemplateResponse(
            request=request,
            name=template,
            context=_make_share_template_context(),
        )

    saved_orig = shared.GradioTemplateResponseOriginal
    saved_tpl_resp = gradio.routes.templates.TemplateResponse
    saved_opts = shared.opts
    saved_cmd_opts = shared.cmd_opts
    saved_gen = ui_gradio_extensions.reload_generation
    saved_demo = getattr(shared, "demo", None)
    initialize_util._INDEX_HTML_CACHE.clear()
    try:
        shared.opts = types.SimpleNamespace(
            localization="None",
            gradio_theme="Default",
            disable_all_extensions="none",
        )
        shared.cmd_opts = types.SimpleNamespace(
            theme=None,
            disable_all_extensions=False,
            disable_extra_extensions=False,
        )
        ui_gradio_extensions.reload_javascript()
        shared.demo = types.SimpleNamespace(config={"v": 1}, share=True)
        initialize_util.setup_middleware(app)

        # 1. Cache miss with demo.share = True serves local patched index.html assets
        s1, hdrs1, body1 = _asgi_request(app, "/", headers=[(b"accept-encoding", b"identity")])
        assert s1 == 200
        assert calls == [True]
        assert "content-encoding" not in hdrs1
        html1 = body1.decode("utf-8")
        _assert_local_share_html(html1)

        # 2. Cache hit (gzip) with demo.share = True serves identical local-assets HTML without re-rendering
        s2, hdrs2, body2 = _asgi_request(app, "/", headers=[(b"accept-encoding", b"gzip")])
        assert s2 == 200
        assert calls == [True], "Second share=True request must hit _INDEX_HTML_CACHE"
        assert hdrs2.get("content-encoding") == "gzip"
        assert int(hdrs2["content-length"]) == len(body2)
        assert gzip.decompress(body2).decode("utf-8") == html1

        # 3. Cache hit (identity) with demo.share = True
        s3, _hdrs3, body3 = _asgi_request(app, "/", headers=[(b"accept-encoding", b"identity")])
        assert s3 == 200 and calls == [True] and body3 == body1

        # 4. Switching demo.share = False uses distinct cache key and still serves local assets
        shared.demo.share = False
        s4, _hdrs4, body4 = _asgi_request(app, "/", headers=[(b"accept-encoding", b"identity")])
        assert s4 == 200 and calls == [True, False]
        _assert_local_share_html(body4.decode("utf-8"))
    finally:
        initialize_util._INDEX_HTML_CACHE.clear()
        shared.demo = saved_demo
        shared.GradioTemplateResponseOriginal = saved_orig
        gradio.routes.templates.TemplateResponse = saved_tpl_resp
        shared.opts = saved_opts
        shared.cmd_opts = saved_cmd_opts
        ui_gradio_extensions.reload_generation = saved_gen


def main():
    tests = [
        test_match_gradio_perf_asset,
        test_real_gradio_assets_patch_syntax_and_behavior,
        test_non_matching_assets_fall_back_untouched,
        test_etag_helpers,
        test_gradio_frontend_perf_middleware_real_assets_etag_304_and_no_double_gzip,
        test_gradio_frontend_perf_middleware_chains_with_ui_core_route,
        test_cached_index_html_middleware_theme_query_strings,
        test_share_template_redirects_to_local_index_assets,
        test_gradio_frontend_perf_middleware_cache_control_no_cache_no_duplicates,
        test_cached_index_html_middleware_share_mode_serves_local_assets,
    ]
    for fn in tests:
        fn()
        print("ok  ", fn.__name__)
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

