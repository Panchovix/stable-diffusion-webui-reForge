import http.server
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN_PARAMS_JS = os.path.join(ROOT, "javascript", "generationParams.js")
UI_JS = os.path.join(ROOT, "javascript", "ui.js")


NODE_GALLERY_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

function makeButton(tag, attrs = {}, classes = []) {
    const classSet = new Set(classes);
    const el = {
        tagName: tag.toUpperCase(),
        attrs: Object.assign({}, attrs),
        children: [],
        clicks: 0,
        classList: {
            add: (c) => classSet.add(c),
            remove: (c) => classSet.delete(c),
            contains: (c) => classSet.has(c),
        },
        getAttribute: (k) => (Object.prototype.hasOwnProperty.call(el.attrs, k) ? el.attrs[k] : null),
        setAttribute: (k, v) => { el.attrs[k] = String(v); },
        querySelector: (sel) => {
            for (const ch of el.children) {
                if (sel === "img" && ch.tagName === "IMG") return ch;
                if (sel === "video" && ch.tagName === "VIDEO") return ch;
            }
            return null;
        },
        click: () => {
            el.clicks += 1;
            if (typeof el.onClick === "function") el.onClick();
        },
    };
    return el;
}

function makeFakeGallery(tabName) {
    const listeners = {};
    const gallery = {
        id: tabName + "_gallery",
        isConnected: true,
        gridButtons: [],
        smallButtons: [],
        previewOpen: false,
        selectedIndex: -1,
        closeButton: null,
        _observers: [],
        addEventListener: (ev, fn) => {
            if (!listeners[ev]) listeners[ev] = [];
            listeners[ev].push(fn);
        },
        dispatchEvent: (ev) => {
            for (const fn of (listeners[ev.type] || [])) fn(ev);
        },
        querySelector: (sel) => {
            if (sel === ".preview") {
                return gallery.previewOpen ? { isPreview: true } : null;
            }
            if (sel.includes('aria-label="Close"')) {
                return gallery.previewOpen ? gallery.closeButton : null;
            }
            return null;
        },
        querySelectorAll: (sel) => {
            if (sel === ".grid-container .thumbnail-item.thumbnail-lg") {
                return gallery.gridButtons;
            }
            if (sel === ".thumbnails > .thumbnail-item.thumbnail-small") {
                return gallery.previewOpen ? gallery.smallButtons : [];
            }
            return [];
        },
        setItems: (urls) => {
            gallery.gridButtons = urls.map((url, idx) => {
                const btn = makeButton("button", { "aria-label": `Thumbnail ${idx + 1} of ${urls.length}` }, ["thumbnail-item", "thumbnail-lg"]);
                const img = makeButton("img", { src: url });
                img.src = url;
                btn.children.push(img);
                btn.onClick = () => {
                    gallery.previewOpen = true;
                    gallery.setSelected(idx);
                    gallery.dispatchEvent({ type: "click" });
                };
                return btn;
            });
            gallery.smallButtons = urls.map((url, idx) => {
                const btn = makeButton("button", { "aria-label": `Thumbnail ${idx + 1} of ${urls.length}` }, ["thumbnail-item", "thumbnail-small"]);
                const img = makeButton("img", { src: url });
                img.src = url;
                btn.children.push(img);
                btn.onClick = () => {
                    gallery.previewOpen = true;
                    gallery.setSelected(idx);
                    gallery.dispatchEvent({ type: "click" });
                };
                return btn;
            });
            if (gallery.previewOpen && urls.length > 0) {
                gallery.setSelected(Math.max(0, Math.min(gallery.selectedIndex, urls.length - 1)));
            } else if (urls.length === 0) {
                gallery.previewOpen = false;
                gallery.selectedIndex = -1;
            }
            gallery.notifyMutation();
        },
        setSelected: (idx) => {
            gallery.selectedIndex = idx;
            gallery.gridButtons.forEach((b, i) => {
                if (i === idx) b.classList.add("selected");
                else b.classList.remove("selected");
            });
            gallery.smallButtons.forEach((b, i) => {
                if (i === idx) b.classList.add("selected");
                else b.classList.remove("selected");
            });
        },
        notifyMutation: () => {
            for (const obs of gallery._observers) {
                obs.cb([{ target: gallery }]);
            }
        },
    };
    gallery.closeButton = makeButton("button", { "aria-label": "Close", title: "Close" });
    gallery.closeButton.onClick = () => {
        gallery.previewOpen = false;
        gallery.selectedIndex = -1;
        gallery.gridButtons.forEach((b) => b.classList.remove("selected"));
        gallery.smallButtons.forEach((b) => b.classList.remove("selected"));
        gallery.dispatchEvent({ type: "click" });
    };
    return gallery;
}

function runSuite(genParamsPath, uiJsPath) {
    const genCode = fs.readFileSync(genParamsPath, "utf8");
    const uiCode = fs.readFileSync(uiJsPath, "utf8");

    const uiUpdateCallbacks = [];
    const mountedCallbacks = {};
    const rafQueue = [];
    const timerQueue = [];
    let nextId = 1;

    const galleries = {
        txt2img: makeFakeGallery("txt2img"),
        img2img: makeFakeGallery("img2img"),
        video: makeFakeGallery("video"),
        audio: makeFakeGallery("audio"),
        extras: makeFakeGallery("extras"),
    };
    const genInfoTextareas = {
        txt2img: { value: "" },
        img2img: { value: "" },
        video: { value: "" },
        audio: { value: "" },
    };
    const genInfoButtons = {
        txt2img: makeButton("button"),
        img2img: makeButton("button"),
        video: makeButton("button"),
        audio: makeButton("button"),
    };

    const appRoot = {
        getElementById: (id) => {
            for (const t of Object.keys(genInfoButtons)) {
                if (id === t + "_generation_info_button") return genInfoButtons[t];
            }
            for (const t of Object.keys(galleries)) {
                if (id === t + "_gallery") return galleries[t];
            }
            return null;
        },
        querySelector: (sel) => {
            for (const t of Object.keys(galleries)) {
                if (sel === "#" + t + "_gallery") return galleries[t];
            }
            for (const t of Object.keys(genInfoTextareas)) {
                if (sel.includes("#generation_info_" + t)) return genInfoTextareas[t];
            }
            return null;
        },
        querySelectorAll: (sel) => {
            if (sel.includes("thumbnail-small")) {
                return galleries.txt2img.previewOpen ? galleries.txt2img.smallButtons : [];
            }
            return [];
        },
    };

    const opts = {
        gallery_auto_select: "First individual image",
        hires_button_gallery_inset: false,
    };

    class FakeMutationObserver {
        constructor(cb) {
            this.cb = cb;
        }
        observe(target) {
            if (target && Array.isArray(target._observers)) {
                target._observers.push(this);
            }
        }
        disconnect() {}
    }

    let currentTab = "txt2img";
    const ctx = {
        console,
        opts,
        window: { opts },
        document: {
            addEventListener: () => {},
            querySelector: () => null,
            querySelectorAll: () => [],
            getElementById: () => null,
        },
        localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
        generationTabs: ["txt2img", "img2img", "video", "audio"],
        gradioApp: () => appRoot,
        get_uiCurrentGenerationTab: () => currentTab,
        onAfterUiUpdate: (cb) => uiUpdateCallbacks.push(cb),
        onUiLoaded: () => {},
        onUiUpdate: () => {},
        onOptionsChanged: () => {},
        onElementMounted: (sel, cb) => { mountedCallbacks[sel] = cb; },
        MutationObserver: FakeMutationObserver,
        requestAnimationFrame: (fn) => {
            const id = nextId++;
            rafQueue.push({ id, fn });
            return id;
        },
        cancelAnimationFrame: (id) => {
            const i = rafQueue.findIndex((x) => x.id === id);
            if (i >= 0) rafQueue.splice(i, 1);
        },
        setTimeout: (fn) => {
            const id = nextId++;
            timerQueue.push({ id, fn });
            return id;
        },
        clearTimeout: (id) => {
            const i = timerQueue.findIndex((x) => x.id === id);
            if (i >= 0) timerQueue.splice(i, 1);
        },
        requestProgress: () => {},
        randomId: () => "task_1",
        localSet: () => {},
        localGet: () => null,
        localRemove: () => {},
        create_submit_args: (args) => Array.from(args),
    };

    function flushAsync() {
        let guard = 0;
        while ((rafQueue.length || timerQueue.length) && guard++ < 50) {
            while (rafQueue.length) {
                const item = rafQueue.shift();
                item.fn();
            }
            while (timerQueue.length) {
                const item = timerQueue.shift();
                item.fn();
            }
        }
    }

    function runUiUpdate() {
        for (const cb of uiUpdateCallbacks) cb();
        flushAsync();
    }

    // Load generationParams.js and extract submit + submit_txt2img_upscale from ui.js
    vm.runInNewContext(genCode, ctx);
    // Bind submit helpers from ui.js
    const submitFnMatch = uiCode.match(/function submit\(\)\s*\{[\s\S]*?function submit_txt2img_upscale\(\)\s*\{[\s\S]*?\n\}/);
    assert(submitFnMatch, "submit and submit_txt2img_upscale must exist in ui.js");
    ctx.submit_tab = (tabname, args) => Array.from(args);
    ctx.selected_gallery_index = () => galleries.txt2img.selectedIndex;
    vm.runInNewContext(submitFnMatch[0], ctx);

    // Initial mount across all tabs including extras
    runUiUpdate();
    assert.strictEqual(galleries.txt2img._observers.length, 1, "txt2img observer bound");
    assert.strictEqual(galleries.extras._observers.length, 1, "extras observer bound");
    assert.strictEqual(rafQueue.length, 0, "no RAF scheduled on empty initial mount");

    // 1. Default mode ("First individual image") on 3-item batch with index_of_first_image=1
    genInfoTextareas.txt2img.value = JSON.stringify({ index_of_first_image: 1, infotexts: ["grid", "img1", "img2"] });
    galleries.txt2img.setItems(["/file=b1_grid.png", "/file=b1_img1.png", "/file=b1_img2.png"]);
    flushAsync();
    assert.strictEqual(galleries.txt2img.previewOpen, true, "preview opens on first generation");
    assert.strictEqual(galleries.txt2img.selectedIndex, 1, "selects index_of_first_image=1");
    assert.strictEqual(galleries.txt2img.gridButtons[1].clicks, 1, "clicked thumbnail-lg[1]");
    assert(genInfoButtons.txt2img.clicks >= 1, "scheduled generation_info_button update");

    // 2. Non-interference: user manually clicks thumbnail 2, then UI updates and mutations fire without URL changes
    const prevInfoClicks = genInfoButtons.txt2img.clicks;
    galleries.txt2img.smallButtons[2].click();
    flushAsync();
    assert.strictEqual(galleries.txt2img.selectedIndex, 2);
    runUiUpdate();
    galleries.txt2img.notifyMutation();
    flushAsync();
    assert.strictEqual(galleries.txt2img.selectedIndex, 2, "manual user selection must not be overridden");

    // 3. Non-interference: user closes preview (Escape / Close), UI updates must NOT reopen preview
    galleries.txt2img.closeButton.click();
    flushAsync();
    assert.strictEqual(galleries.txt2img.previewOpen, false);
    runUiUpdate();
    galleries.txt2img.notifyMutation();
    flushAsync();
    assert.strictEqual(galleries.txt2img.previewOpen, false, "closed preview must stay closed when media unchanged");

    // 4. Second batch arrives after user closed preview -> re-opens preview on index 1
    genInfoTextareas.txt2img.value = JSON.stringify({ index_of_first_image: 1, infotexts: ["g2", "i2_1", "i2_2"] });
    galleries.txt2img.setItems(["/file=b2_grid.png", "/file=b2_img1.png", "/file=b2_img2.png"]);
    flushAsync();
    assert.strictEqual(galleries.txt2img.previewOpen, true, "batch #2 reopens preview");
    assert.strictEqual(galleries.txt2img.selectedIndex, 1, "batch #2 selects index 1");

    // 5. Third batch arrives while preview is ALREADY open on index 1 -> keeps index 1 AND still refreshes infotext!
    const infoClicksBeforeB3 = genInfoButtons.txt2img.clicks;
    galleries.txt2img.setItems(["/file=b3_grid.png", "/file=b3_img1.png", "/file=b3_img2.png"]);
    flushAsync();
    assert.strictEqual(galleries.txt2img.selectedIndex, 1);
    assert(genInfoButtons.txt2img.clicks > infoClicksBeforeB3, "infotext button must refresh even if index 1 stayed selected");

    // 6. User selects index 2, then batch #4 arrives -> switches preview back to index 1
    galleries.txt2img.smallButtons[2].click();
    flushAsync();
    assert.strictEqual(galleries.txt2img.selectedIndex, 2);
    galleries.txt2img.setItems(["/file=b4_grid.png", "/file=b4_img1.png", "/file=b4_img2.png"]);
    flushAsync();
    assert.strictEqual(galleries.txt2img.selectedIndex, 1, "batch #4 switches from stale index 2 to index 1");

    // 7. Mode "First gallery item (grid if enabled)" selects index 0 (classic Gradio 3 parity)
    opts.gallery_auto_select = "First gallery item (grid if enabled)";
    galleries.txt2img.setItems(["/file=b5_grid.png", "/file=b5_img1.png", "/file=b5_img2.png"]);
    flushAsync();
    assert.strictEqual(galleries.txt2img.previewOpen, true);
    assert.strictEqual(galleries.txt2img.selectedIndex, 0, "classic mode selects index 0 (grid)");

    // 8. Mode "Stay in grid view" closes open preview on new batch and leaves fresh gallery in grid view
    opts.gallery_auto_select = "Stay in grid view";
    galleries.txt2img.setItems(["/file=b6_grid.png", "/file=b6_img1.png", "/file=b6_img2.png"]);
    flushAsync();
    assert.strictEqual(galleries.txt2img.previewOpen, false, "Stay in grid view closes open preview on new batch");
    galleries.img2img.setItems(["/file=i1_a.png", "/file=i1_b.png"]);
    flushAsync();
    assert.strictEqual(galleries.img2img.previewOpen, false, "Stay in grid view leaves fresh gallery in grid view");

    // 9. txt2img_upscale (hires button): inset=false keeps replaced index 2; inset=true selects inserted index 2 from base 1
    opts.gallery_auto_select = "First individual image";
    opts.hires_button_gallery_inset = false;
    galleries.txt2img.setItems(["/file=u0_grid.png", "/file=u0_1.png", "/file=u0_2.png"]);
    flushAsync();
    galleries.txt2img.smallButtons[2].click();
    flushAsync();
    assert.strictEqual(galleries.txt2img.selectedIndex, 2);
    ctx.submit_txt2img_upscale("id", [], -1, "{}");
    galleries.txt2img.setItems(["/file=u0_grid.png", "/file=u0_1.png", "/file=u0_2_hr.png"]);
    flushAsync();
    assert.strictEqual(galleries.txt2img.selectedIndex, 2, "upscale with inset=false keeps upscaled image at index 2");

    opts.hires_button_gallery_inset = true;
    galleries.txt2img.smallButtons[1].click();
    flushAsync();
    assert.strictEqual(galleries.txt2img.selectedIndex, 1);
    ctx.submit_txt2img_upscale("id", [], -1, "{}");
    galleries.txt2img.setItems(["/file=u0_grid.png", "/file=u0_1.png", "/file=u0_1_hr.png", "/file=u0_2_hr.png"]);
    flushAsync();
    assert.strictEqual(galleries.txt2img.selectedIndex, 2, "upscale with inset=true selects inserted image at index 2");

    // Normal submit() must clear any stale pending upscale index
    galleries.txt2img.smallButtons[3].click();
    flushAsync();
    ctx.submit_txt2img_upscale("id", [], -1, "{}");
    ctx.submit("id", "prompt");
    galleries.txt2img.setItems(["/file=after_sub_grid.png", "/file=after_sub_1.png", "/file=after_sub_2.png"]);
    flushAsync();
    assert.strictEqual(galleries.txt2img.selectedIndex, 1, "regular submit() clears pending upscale index");

    // 10. extras gallery (no JSON generation_info textarea) safely selects index 0
    galleries.extras.setItems(["/file=extras_1.png", "/file=extras_2.png"]);
    flushAsync();
    assert.strictEqual(galleries.extras.previewOpen, true, "extras gallery auto-opens preview");
    assert.strictEqual(galleries.extras.selectedIndex, 0, "extras gallery falls back to index 0");

    // 11. Clearing gallery resets signature so re-emitting identical URLs later still triggers auto-select
    galleries.extras.setItems([]);
    flushAsync();
    galleries.extras.setItems(["/file=extras_1.png", "/file=extras_2.png"]);
    flushAsync();
    assert.strictEqual(galleries.extras.previewOpen, true);
    assert.strictEqual(galleries.extras.selectedIndex, 0);

    console.log("NODE_GALLERY_AUTO_SELECT_OK");
}

runSuite(process.argv[2], process.argv[3]);
"""


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _verify_real_gradio_and_firefox():
    firefox = shutil.which("firefox")
    if not firefox:
        return None

    import gradio as gr
    from PIL import Image

    with open(GEN_PARAMS_JS, "r", encoding="utf-8") as f:
        gen_params_code = f.read().replace("</script>", "<\\/script>")

    probe_port = _free_port()
    gradio_port = _free_port()
    report_holder = {"data": None}
    done_event = threading.Event()

    class ProbeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_POST(self):
            if self.path == "/report":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8", errors="replace")
                try:
                    report_holder["data"] = json.loads(raw)
                except Exception as exc:
                    report_holder["data"] = {"ok": False, "error": f"bad json: {exc}", "raw": raw}
                done_event.set()
                self.send_response(200)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok":true}')
                return
            self.send_response(404)
            self.end_headers()

    probe_server = http.server.ThreadingHTTPServer(("127.0.0.1", probe_port), ProbeHandler)
    probe_thread = threading.Thread(target=probe_server.serve_forever, daemon=True)
    probe_thread.start()

    batch_counter = {"n": 0}

    def run_generate():
        batch_counter["n"] += 1
        n = batch_counter["n"]
        # Distinct pixel colors per batch so Gradio generates distinct temp image URLs
        imgs = [
            Image.new("RGB", (64, 64), ((200 + n) % 255, 20, 20)),
            Image.new("RGB", (64, 64), (20, (200 + n) % 255, 20)),
            Image.new("RGB", (64, 64), (20, 20, (200 + n) % 255)),
        ]
        geninfo = json.dumps({
            "index_of_first_image": 1,
            "infotexts": [f"batch_{n}_grid", f"batch_{n}_img1", f"batch_{n}_img2"],
        })
        return imgs, geninfo, f"<p>batch_{n}_grid</p>"

    def update_info(gen_info_str, html_cur, idx):
        try:
            data = json.loads(gen_info_str)
            infos = data.get("infotexts") or []
            i = int(idx)
            if 0 <= i < len(infos):
                return f"<p>{infos[i]}</p>"
        except Exception:
            pass
        return html_cur

    driver_js = f"""
<script>
window.opts = {{ gallery_auto_select: "First individual image", hires_button_gallery_inset: false }};
var opts = window.opts;
window.generationTabs = ["txt2img", "img2img", "video", "audio"];
var generationTabs = window.generationTabs;
function gradioApp() {{
    const el = document.querySelector('gradio-app');
    return (el && el.shadowRoot) ? el.shadowRoot : document;
}}
window.gradioApp = gradioApp;
function get_uiCurrentGenerationTab() {{ return "txt2img"; }}
window.get_uiCurrentGenerationTab = get_uiCurrentGenerationTab;
function selected_gallery_index() {{
    const btns = Array.from(gradioApp().querySelectorAll('#txt2img_gallery .thumbnails > .thumbnail-item.thumbnail-small'));
    return btns.findIndex((b) => b.classList.contains('selected'));
}}
window.selected_gallery_index = selected_gallery_index;
const __uiUpdateCbs = [];
function onAfterUiUpdate(cb) {{ __uiUpdateCbs.push(cb); }}
window.onAfterUiUpdate = onAfterUiUpdate;
function __triggerUiUpdate() {{ for (const cb of __uiUpdateCbs) {{ try {{ cb(); }} catch (e) {{}} }} }}

{gen_params_code}

(function() {{
    function sleep(ms) {{ return new Promise((r) => setTimeout(r, ms)); }}
    async function waitFor(pred, timeoutMs, label) {{
        const deadline = Date.now() + timeoutMs;
        while (Date.now() < deadline) {{
            __triggerUiUpdate();
            const v = pred();
            if (v) return v;
            await sleep(50);
        }}
        throw new Error("Timed out waiting for: " + label);
    }}
    async function runBrowserChecks() {{
        const log = [];
        try {{
            const genBtn = await waitFor(() => gradioApp().querySelector('#txt2img_generate'), 15000, "generate button");
            await waitFor(() => gradioApp().querySelector('#txt2img_gallery'), 15000, "txt2img gallery");
            __triggerUiUpdate();

            // Scenario 1: Batch #1 with default "First individual image" -> opens preview on index 1 and syncs html_info
            genBtn.click();
            await waitFor(() => {{
                const g = gradioApp().querySelector('#txt2img_gallery');
                const preview = g && g.querySelector('.preview');
                const smalls = g ? Array.from(g.querySelectorAll('.thumbnails > .thumbnail-item.thumbnail-small')) : [];
                const html = gradioApp().querySelector('#html_info_txt2img')?.textContent || '';
                return preview && smalls.length === 3 && smalls[1].classList.contains('selected') && html.includes('batch_1_img1');
            }}, 10000, "batch 1 auto-select index 1 + infotext sync");
            log.push("batch1_ok");

            // Scenario 2: User clicks Close -> preview closes and stays closed across UI update ticks
            const closeBtn1 = gradioApp().querySelector('#txt2img_gallery .preview button[aria-label="Close"], #txt2img_gallery .preview button[title="Close"]');
            if (!closeBtn1) throw new Error("Close button not found in Gradio 6 preview");
            closeBtn1.click();
            await waitFor(() => !gradioApp().querySelector('#txt2img_gallery .preview'), 5000, "preview closed");
            for (let i = 0; i < 4; i++) {{
                __triggerUiUpdate();
                await sleep(60);
            }}
            if (gradioApp().querySelector('#txt2img_gallery .preview')) {{
                throw new Error("Preview reopened after user Close with unchanged media");
            }}
            log.push("manual_close_preserved_ok");

            // Scenario 3: Batch #2 arrives after user closed preview -> reopens preview on index 1 + syncs batch_2_img1
            genBtn.click();
            await waitFor(() => {{
                const g = gradioApp().querySelector('#txt2img_gallery');
                const preview = g && g.querySelector('.preview');
                const smalls = g ? Array.from(g.querySelectorAll('.thumbnails > .thumbnail-item.thumbnail-small')) : [];
                const html = gradioApp().querySelector('#html_info_txt2img')?.textContent || '';
                return preview && smalls.length === 3 && smalls[1].classList.contains('selected') && html.includes('batch_2_img1');
            }}, 10000, "batch 2 reopen preview index 1 + infotext sync");
            log.push("batch2_reopen_ok");

            // Scenario 4: Live switch to "Stay in grid view" (no reload) + Batch #3 -> closes preview back to grid view
            window.opts.gallery_auto_select = "Stay in grid view";
            genBtn.click();
            await waitFor(() => {{
                const g = gradioApp().querySelector('#txt2img_gallery');
                const html = gradioApp().querySelector('#html_info_txt2img')?.textContent || '';
                const gridItems = g ? g.querySelectorAll('.grid-container .thumbnail-item.thumbnail-lg') : [];
                return gridItems.length === 3 && !g.querySelector('.preview') && html.includes('batch_3_grid');
            }}, 10000, "batch 3 stays in grid view");
            log.push("batch3_grid_mode_ok");

            // Scenario 5: Live switch to "First gallery item (grid if enabled)" + Batch #4 -> opens preview on index 0
            window.opts.gallery_auto_select = "First gallery item (grid if enabled)";
            genBtn.click();
            await waitFor(() => {{
                const g = gradioApp().querySelector('#txt2img_gallery');
                const preview = g && g.querySelector('.preview');
                const smalls = g ? Array.from(g.querySelectorAll('.thumbnails > .thumbnail-item.thumbnail-small')) : [];
                const html = gradioApp().querySelector('#html_info_txt2img')?.textContent || '';
                return preview && smalls.length === 3 && smalls[0].classList.contains('selected') && html.includes('batch_4_grid');
            }}, 10000, "batch 4 classic mode selects index 0");
            log.push("batch4_classic_ok");

            await fetch("http://127.0.0.1:{probe_port}/report", {{
                method: "POST",
                headers: {{ "Content-Type": "application/json" }},
                body: JSON.stringify({{ ok: true, log }})
            }});
        }} catch (err) {{
            await fetch("http://127.0.0.1:{probe_port}/report", {{
                method: "POST",
                headers: {{ "Content-Type": "application/json" }},
                body: JSON.stringify({{ ok: false, error: String(err && err.stack || err), log }})
            }}).catch(() => {{}});
        }}
    }}
    setTimeout(runBrowserChecks, 200);
}})();
</script>
"""

    sse_payload_ok = False
    sse_detail = ""
    with gr.Blocks(analytics_enabled=False) as demo:
        gallery = gr.Gallery(
            label="Output",
            show_label=False,
            elem_id="txt2img_gallery",
            columns=4,
            preview=True,
            interactive=False,
            type="pil",
        )
        gen_info = gr.Textbox(visible=False, elem_id="generation_info_txt2img")
        html_info = gr.HTML(elem_id="html_info_txt2img")
        info_btn = gr.Button(visible=False, elem_id="txt2img_generation_info_button")
        gen_btn = gr.Button("Generate", elem_id="txt2img_generate")

        gen_btn.click(
            fn=run_generate,
            inputs=[],
            outputs=[gallery, gen_info, html_info],
            api_name="txt2img",
        )
        info_btn.click(
            fn=update_info,
            js="(x, y, z) => [x, y, selected_gallery_index()]",
            inputs=[gen_info, html_info, html_info],
            outputs=[html_info],
            show_progress="hidden",
        )

    demo.launch(
        server_name="127.0.0.1",
        server_port=gradio_port,
        prevent_thread_lock=True,
        quiet=True,
        head=driver_js,
    )
    try:
        base_url = f"http://127.0.0.1:{gradio_port}"
        # 1. Verify /gradio_api/call/txt2img SSE payload still returns plain JSON Array for gallery (not gr.update dict)
        req = urllib.request.Request(
            f"{base_url}/gradio_api/call/txt2img",
            data=json.dumps({"data": []}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            event_id = json.loads(resp.read().decode("utf-8"))["event_id"]
        with urllib.request.urlopen(f"{base_url}/gradio_api/call/txt2img/{event_id}", timeout=10) as sse:
            sse_text = sse.read().decode("utf-8")
        # Reset counter before Firefox runs so Firefox starts cleanly at batch_1
        batch_counter["n"] = 0
        lines = [ln.strip() for ln in sse_text.splitlines()]
        for i, ln in enumerate(lines):
            if ln == "event: complete" and i + 1 < len(lines) and lines[i + 1].startswith("data: "):
                payload = json.loads(lines[i + 1][len("data: "):])
                sse_payload_ok = (
                    isinstance(payload, list)
                    and len(payload) >= 1
                    and isinstance(payload[0], list)
                    and len(payload[0]) == 3
                    and isinstance(payload[0][0], dict)
                    and "image" in payload[0][0]
                )
                sse_detail = f"type(data[0])={type(payload[0]).__name__} len={len(payload[0]) if isinstance(payload[0], list) else 'n/a'}"
                break

        # 2. Run real headless Firefox against live Gradio 6.33.0 app
        with tempfile.TemporaryDirectory() as tmp:
            profile_dir = os.path.join(tmp, "ff_prof")
            os.makedirs(profile_dir, exist_ok=True)
            env = dict(os.environ, HOME=tmp, MOZ_HEADLESS="1")
            proc = subprocess.Popen(
                [
                    firefox,
                    "--headless",
                    "--no-remote",
                    "--profile",
                    profile_dir,
                    "--window-size=1280,900",
                    base_url,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            try:
                done_event.wait(timeout=30)
            finally:
                proc.terminate()
                try:
                    _, stderr_out = proc.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    _, stderr_out = proc.communicate(timeout=5)
            report = report_holder["data"]
            if report is None:
                return (
                    sse_payload_ok,
                    sse_detail,
                    False,
                    f"no browser report received (rc={proc.returncode}, stderr={(stderr_out or '')[-300:]})",
                )
            return (
                sse_payload_ok,
                sse_detail,
                bool(report.get("ok")),
                json.dumps(report),
            )
    finally:
        done_event.set()
        try:
            demo.close()
        except Exception:
            pass
        probe_server.shutdown()
        probe_server.server_close()


def run_checks():
    from modules import shared_options

    checks = {}

    # Layer A: shared_options registration
    info = shared_options.options_templates.get("gallery_auto_select")
    expected_choices = [
        "First individual image",
        "First gallery item (grid if enabled)",
        "Stay in grid view",
    ]
    comment_after = str(getattr(info, "comment_after", "")) if info is not None else ""
    comp_args = info.component_args if info is not None else {}
    if callable(comp_args):
        comp_args = comp_args()
    opts_ok = (
        info is not None
        and info.default == "First individual image"
        and info.section[0] == "ui_gallery"
        and comp_args.get("choices") == expected_choices
        and not getattr(info, "do_not_save", False)
        and "requires Reload UI" not in comment_after
        and "requires restart" not in comment_after
    )
    checks["shared_options registers live gallery_auto_select under ui_gallery with 3 choices"] = opts_ok

    # Layer B: Node.js VM harness on generationParams.js + ui.js
    node = shutil.which("node")
    assert node, "node binary is required for JS harness tests"
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as nf:
        nf.write(NODE_GALLERY_HARNESS)
        harness_path = nf.name
    try:
        proc = subprocess.run([node, harness_path, GEN_PARAMS_JS, UI_JS], capture_output=True, text=True, timeout=30)
        node_ok = proc.returncode == 0 and "NODE_GALLERY_AUTO_SELECT_OK" in proc.stdout
        checks["generationParams.js + ui.js Node VM suite (all 3 modes, non-interference, upscale, extras)"] = node_ok
        if not node_ok:
            print("NODE STDERR:", proc.stderr, "STDOUT:", proc.stdout)
    finally:
        os.unlink(harness_path)

    # Layer C: Live Gradio 6.33.0 SSE payload + real headless Firefox DOM E2E
    ff_res = _verify_real_gradio_and_firefox()
    if ff_res is not None:
        sse_ok, sse_detail, browser_ok, browser_detail = ff_res
        checks[f"Gradio 6 /gradio_api/call/txt2img SSE preserves plain list gallery ({sse_detail})"] = sse_ok
        checks[f"Headless Firefox live Gradio 6 Gallery E2E ({browser_detail})"] = browser_ok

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
        from modules import shared_init
        shared_init.initialize()
        checks = run_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_gallery_auto_select():
    result = subprocess.run(
        [sys.executable, "-I", "-B", __file__],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", GRADIO_ANALYTICS_ENABLED="False"),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
