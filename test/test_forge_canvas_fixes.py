import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CANVAS_JS = os.path.join(ROOT, "modules_forge", "forge_canvas", "canvas.js")


NODE_CANVAS_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

function makeEl(id, tag = "DIV", extra = {}) {
    const listeners = {};
    const attrs = {};
    const classSet = new Set();
    const el = {
        id,
        tagName: tag,
        type: extra.type || "",
        value: extra.value !== undefined ? extra.value : "",
        textContent: "",
        title: "",
        disabled: false,
        isConnected: true,
        clientWidth: extra.clientWidth || 800,
        clientHeight: extra.clientHeight || 600,
        width: extra.width || 800,
        height: extra.height || 600,
        style: {},
        classList: {
            add: (c) => classSet.add(c),
            remove: (c) => classSet.delete(c),
            contains: (c) => classSet.has(c),
        },
        setAttribute: (k, v) => { attrs[k] = v; if (k === "title") el.title = v; },
        removeAttribute: (k) => { delete attrs[k]; if (k === "title") el.title = ""; },
        getBoundingClientRect: () => ({ left: 0, top: 0, width: el.clientWidth, height: el.clientHeight }),
        addEventListener: (ev, fn) => {
            if (!listeners[ev]) listeners[ev] = [];
            listeners[ev].push(fn);
        },
        dispatchEvent: (ev) => {
            ev.target = ev.target || el;
            for (const fn of (listeners[ev.type] || [])) fn(ev);
        },
        click: () => {
            el._clicks = (el._clicks || 0) + 1;
            el.dispatchEvent({ type: "click", preventDefault() {}, stopPropagation() {} });
        },
        querySelector: (sel) => {
            if (sel === ".forge-toolbar-box-b") return extra.boxB || makeEl(id + "_boxb");
            return null;
        },
        setPointerCapture: () => {},
        releasePointerCapture: () => {},
        hasPointerCapture: () => false,
        toDataURL: () => "data:image/png;base64,AA==",
        _listeners: listeners,
        _clicks: 0,
    };
    return el;
}

function runSuite(canvasJsPath) {
    const code = fs.readFileSync(canvasJsPath, "utf8");
    const uuid = "uuid_test1";

    const docListeners = {};
    const winListeners = {};
    const optionsCallbacks = [];
    const drawOps = [];
    const fakeCtx = {
        globalCompositeOperation: "source-over",
        globalAlpha: 1.0,
        strokeStyle: "#000000",
        lineWidth: 1,
        lineCap: "butt",
        lineJoin: "miter",
        save() {},
        restore() {},
        beginPath() {},
        moveTo() {},
        lineTo() {},
        arc() {},
        fillRect() {},
        clearRect() {},
        drawImage() {},
        createPattern() { return {}; },
        getImageData() { return { data: new Uint8ClampedArray(16) }; },
        putImageData() {},
        stroke() {
            drawOps.push({ gco: this.globalCompositeOperation, alpha: this.globalAlpha });
        },
    };

    const byId = {};
    const register = (el) => { byId[el.id] = el; return el; };
    const container = register(makeEl(`container_${uuid}`, "DIV", { clientWidth: 800, clientHeight: 600 }));
    const imageContainer = register(makeEl(`imageContainer_${uuid}`, "DIV", { clientWidth: 800, clientHeight: 600 }));
    const drawingCanvas = register(makeEl(`drawingCanvas_${uuid}`, "CANVAS", { width: 512, height: 512 }));
    drawingCanvas.getContext = () => fakeCtx;
    const toolbar = register(makeEl(`toolbar_${uuid}`, "DIV"));
    const maxButton = register(makeEl(`maxButton_${uuid}`, "BUTTON"));
    const minButton = register(makeEl(`minButton_${uuid}`, "BUTTON"));
    const uploadButton = register(makeEl(`uploadButton_${uuid}`, "BUTTON"));
    const removeButton = register(makeEl(`removeButton_${uuid}`, "BUTTON"));
    const centerButton = register(makeEl(`centerButton_${uuid}`, "BUTTON"));
    const resetButton = register(makeEl(`resetButton_${uuid}`, "BUTTON"));
    const undoButton = register(makeEl(`undoButton_${uuid}`, "BUTTON"));
    const redoButton = register(makeEl(`redoButton_${uuid}`, "BUTTON"));
    const uploadHint = register(makeEl(`uploadHint_${uuid}`, "DIV"));
    const scribbleIndicator = register(makeEl(`scribbleIndicator_${uuid}`, "DIV"));
    const scribbleColorBlock = register(makeEl(`scribbleColorBlock_${uuid}`, "DIV"));
    const scribbleColor = register(makeEl(`scribbleColor_${uuid}`, "INPUT", { type: "color", value: "#ffffff" }));
    const scribbleWidthBlock = register(makeEl(`scribbleWidthBlock_${uuid}`, "DIV"));
    const scribbleWidth = register(makeEl(`scribbleWidth_${uuid}`, "INPUT", { type: "range", value: "25" }));
    register(makeEl(`widthLabel_${uuid}`, "DIV"));
    const scribbleAlphaBlock = register(makeEl(`scribbleAlphaBlock_${uuid}`, "DIV"));
    const scribbleAlpha = register(makeEl(`scribbleAlpha_${uuid}`, "INPUT", { type: "range", value: "100" }));
    register(makeEl(`alphaLabel_${uuid}`, "DIV"));
    const scribbleSoftnessBlock = register(makeEl(`scribbleSoftnessBlock_${uuid}`, "DIV"));
    const scribbleSoftness = register(makeEl(`scribbleSoftness_${uuid}`, "INPUT", { type: "range", value: "0" }));
    register(makeEl(`softnessLabel_${uuid}`, "DIV"));
    register(makeEl(`imageInput_${uuid}`, "INPUT", { type: "file" }));
    register(makeEl(`image_${uuid}`, "IMG"));

    const bgTA = makeEl("bg_ta", "TEXTAREA");
    const fgTA = makeEl("fg_ta", "TEXTAREA");

    const opts = {};
    const ctx = {
        window: {
            opts,
            gradio_config: { version: "6.33.0" },
            addEventListener: (ev, fn) => {
                if (!winListeners[ev]) winListeners[ev] = [];
                winListeners[ev].push(fn);
            },
        },
        opts,
        gradio_config: { version: "6.33.0" },
        document: {
            getElementById: (id) => byId[id] || null,
            querySelector: (sel) => {
                if (sel === `#${uuid}.logical_image_background textarea`) return bgTA;
                if (sel === `#${uuid}.logical_image_foreground textarea`) return fgTA;
                return null;
            },
            createElement: (tag) => {
                const c = makeEl("tmp_" + tag, tag.toUpperCase());
                c.getContext = () => fakeCtx;
                return c;
            },
            addEventListener: (ev, fn) => {
                if (!docListeners[ev]) docListeners[ev] = [];
                docListeners[ev].push(fn);
            },
        },
        Image: class {},
        ResizeObserver: class { observe() {} disconnect() {} },
        Event: class { constructor(type, init) { this.type = type; this.bubbles = Boolean(init && init.bubbles); } },
        setInterval: () => 1,
        onOptionsChanged: (cb) => optionsCallbacks.push(cb),
        updateInput: (target) => {
            target.dispatchEvent({ type: "input", target, preventDefault() {}, stopPropagation() {} });
        },
    };
    vm.runInNewContext(code + "\nthis.__ForgeCanvas = ForgeCanvas;", ctx);

    const fc = new ctx.__ForgeCanvas(
        uuid, false, false, false, 512, "#ffffff", false, 25, false, false, 100, false, 0, false
    );
    fc.img = "data:image/png;base64,AA==";
    fc.orgWidth = 512;
    fc.orgHeight = 512;
    fc.imgScale = 1.0;
    fc.imgX = 100;
    fc.imgY = 50;

    function fireDoc(type, props = {}) {
        let prevented = false;
        const ev = Object.assign({
            type,
            key: "",
            code: "",
            ctrlKey: false,
            altKey: false,
            shiftKey: false,
            metaKey: false,
            repeat: false,
            target: drawingCanvas,
            preventDefault() { prevented = true; },
            stopPropagation() {},
        }, props);
        for (const fn of (docListeners[type] || [])) fn(ev);
        return prevented;
    }

    function fireWheel(props = {}) {
        let prevented = false;
        const ev = Object.assign({
            type: "wheel",
            target: drawingCanvas, // Wheel events bubble from the drawing surface to the container.
            deltaY: -100,
            deltaX: 0,
            clientX: 200,
            clientY: 200,
            ctrlKey: false,
            altKey: false,
            shiftKey: false,
            metaKey: false,
            preventDefault() { prevented = true; },
            stopPropagation() {},
        }, props);
        container.dispatchEvent(ev);
        return prevented;
    }

    function firePointer(el, type, props = {}) {
        let prevented = false;
        const ev = Object.assign({
            type,
            button: 0,
            pointerId: 1,
            clientX: 200,
            clientY: 200,
            preventDefault() { prevented = true; },
            stopPropagation() {},
        }, props);
        el.dispatchEvent(ev);
        return prevented;
    }

    // --- 1. handleDraw compositing (no destination-out when scribbleAlpha > 0) ---
    fc.temp_draw_bg = { data: new Uint8ClampedArray(16) };
    fc.temp_draw_points = [];
    fc.scribbleSoftness = 0;
    fc.scribbleAlpha = 100;
    fc.scribbleAlphaFixed = true;
    drawOps.length = 0;
    fc.handleDraw({ clientX: 200, clientY: 200 });
    assert.strictEqual(drawOps.length, 1, "Hard opaque stroke must use a single source-over stroke");
    assert.strictEqual(drawOps[0].gco, "source-over");
    assert.strictEqual(drawOps[0].alpha, 1.0);

    fc.scribbleAlphaFixed = false;
    fc.scribbleAlpha = 50;
    fc.temp_draw_points = [];
    drawOps.length = 0;
    fc.handleDraw({ clientX: 210, clientY: 210 });
    assert.strictEqual(drawOps.length, 1, "Semi-transparent hard stroke must not punch destination-out holes");
    assert.strictEqual(drawOps[0].gco, "source-over");
    assert.strictEqual(drawOps[0].alpha, 0.5);

    fc.scribbleAlpha = 0;
    fc.temp_draw_points = [];
    drawOps.length = 0;
    fc.handleDraw({ clientX: 220, clientY: 220 });
    assert.strictEqual(drawOps.length, 1, "Eraser must still use destination-out");
    assert.strictEqual(drawOps[0].gco, "destination-out");
    fc.scribbleAlpha = 100;

    // --- 2. Default modern ForgeCanvas hotkeys ---
    firePointer(container, "pointerenter");
    const scale0 = fc.imgScale;
    assert.strictEqual(fireWheel({ deltaY: -100 }), true);
    assert.ok(fc.imgScale > scale0, "Default plain Scroll zooms");

    const w0 = parseInt(scribbleWidth.value, 10);
    const scaleBeforeW = fc.imgScale;
    fireDoc("keydown", { key: "w", code: "KeyW" });
    assert.strictEqual(fireWheel({ deltaY: -100 }), true);
    assert.strictEqual(parseInt(scribbleWidth.value, 10), w0 + 3, "Default W+Scroll increases brush width");
    assert.strictEqual(fc.imgScale, scaleBeforeW, "W+Scroll must not zoom");
    fireDoc("keyup", { key: "w", code: "KeyW" });

    // Shift eraser hold + releasing another key must NOT cancel eraser
    scribbleAlpha.value = "80";
    ctx.updateInput(scribbleAlpha);
    fireDoc("keydown", { key: "Shift", code: "ShiftLeft", shiftKey: true });
    assert.strictEqual(parseFloat(scribbleAlpha.value), 0, "Holding Shift sets opacity to 0");
    fireDoc("keyup", { key: "x", code: "KeyX" });
    assert.strictEqual(parseFloat(scribbleAlpha.value), 0, "Unrelated keyup must not cancel Shift eraser");
    fireDoc("keyup", { key: "Shift", code: "ShiftLeft" });
    assert.strictEqual(parseFloat(scribbleAlpha.value), 80, "Releasing Shift restores previous opacity");

    // R center, F maximize/minimize, E color picker
    const c0 = centerButton._clicks;
    fireDoc("keydown", { key: "r", code: "KeyR" });
    assert.strictEqual(centerButton._clicks, c0 + 1, "Default R triggers center");
    assert.strictEqual(fc.maximized, false);
    fireDoc("keydown", { key: "f", code: "KeyF" });
    assert.strictEqual(fc.maximized, true, "Default F maximizes");
    fireDoc("keydown", { key: "f", code: "KeyF" });
    assert.strictEqual(fc.maximized, false, "Second F minimizes");
    const col0 = scribbleColor._clicks;
    fireDoc("keydown", { key: "e", code: "KeyE" });
    assert.strictEqual(scribbleColor._clicks, col0 + 1, "Default E opens color picker");

    // Typing inside textarea / text input must NOT fire hotkeys
    const cBeforeType = centerButton._clicks;
    fireDoc("keydown", { key: "r", code: "KeyR", target: makeEl("prompt", "TEXTAREA") });
    fireDoc("keydown", { key: "r", code: "KeyR", target: makeEl("txt", "INPUT", { type: "text" }) });
    assert.strictEqual(centerButton._clicks, cBeforeType, "Text inputs must ignore canvas hotkeys");

    // --- 3. oaf40's Gradio v3 config: Ctrl+Scroll zoom, Scroll brush width, Alt center ---
    opts.forge_canvas_zoom_hotkey = "Ctrl + Scroll";
    opts.forge_canvas_brush_size_hotkey = "Scroll";
    opts.forge_canvas_hotkey_center = "Alt";
    for (const cb of optionsCallbacks) cb();
    assert.ok(centerButton.title.includes("[Alt]"), "Tooltip updates live for Alt center");
    assert.ok(scribbleWidthBlock.title.includes("[Scroll]"), "Tooltip updates live for Scroll brush width");

    const wOaf = parseInt(scribbleWidth.value, 10);
    const sOaf = fc.imgScale;
    assert.strictEqual(fireWheel({ deltaY: -100 }), true);
    assert.strictEqual(parseInt(scribbleWidth.value, 10), wOaf + 3, "Plain Scroll adjusts brush width");
    assert.strictEqual(fc.imgScale, sOaf, "Plain Scroll must not zoom when zoom is Ctrl + Scroll");
    assert.strictEqual(scribbleIndicator.style.display, "inline-block", "Brush indicator shown on Scroll resize");

    const wAfterScroll = parseInt(scribbleWidth.value, 10);
    assert.strictEqual(fireWheel({ deltaY: -100, ctrlKey: true }), true);
    assert.ok(fc.imgScale > sOaf, "Ctrl+Scroll zooms");
    assert.strictEqual(parseInt(scribbleWidth.value, 10), wAfterScroll, "Ctrl+Scroll must not change brush width");

    // Alt tap centers; Alt + another key does NOT center
    const cAlt0 = centerButton._clicks;
    assert.strictEqual(fireDoc("keydown", { key: "Alt", code: "AltLeft", altKey: true }), true, "Alt keydown prevents menu");
    fireDoc("keyup", { key: "Alt", code: "AltLeft" });
    assert.strictEqual(centerButton._clicks, cAlt0 + 1, "Alt tap triggers Center Position");

    fireDoc("keydown", { key: "Alt", code: "AltLeft", altKey: true });
    fireDoc("keydown", { key: "Tab", code: "Tab", altKey: true });
    fireDoc("keyup", { key: "Alt", code: "AltLeft" });
    assert.strictEqual(centerButton._clicks, cAlt0 + 1, "Alt+Tab must not trigger Center Position");

    // --- 4. Classic canvas-zoom-and-pan config ---
    opts.forge_canvas_zoom_hotkey = "Alt + Scroll";
    opts.forge_canvas_brush_size_hotkey = "Ctrl + Scroll";
    opts.forge_canvas_opacity_hotkey = "Shift + Scroll";
    opts.forge_canvas_softness_hotkey = "S + Scroll";
    opts.forge_canvas_hotkey_center = "R";
    opts.forge_canvas_hotkey_maximize = "S";
    opts.forge_canvas_hotkey_move = "F";
    opts.forge_canvas_hotkey_shrink_brush = "Q";
    opts.forge_canvas_hotkey_grow_brush = "W";
    for (const cb of optionsCallbacks) cb();

    // Unmapped plain Scroll must NOT preventDefault (allow normal page scrolling)
    const sPlain = fc.imgScale;
    const wPlain = parseInt(scribbleWidth.value, 10);
    assert.strictEqual(fireWheel({ deltaY: 120 }), false, "Unmapped plain Scroll must let page scroll");
    assert.strictEqual(fc.imgScale, sPlain);
    assert.strictEqual(parseInt(scribbleWidth.value, 10), wPlain);

    // Alt+Scroll zooms and suppresses Alt menu on keyup
    fireDoc("keydown", { key: "Alt", code: "AltLeft", altKey: true });
    assert.strictEqual(fireWheel({ deltaY: -100, altKey: true }), true);
    assert.ok(fc.imgScale > sPlain, "Alt+Scroll zooms");
    assert.strictEqual(fireDoc("keyup", { key: "Alt", code: "AltLeft" }), true, "Alt keyup after Alt+Scroll suppresses menu");

    // Shift+Scroll horizontal deltaX fallback changes opacity
    const op0 = parseInt(scribbleAlpha.value, 10);
    assert.strictEqual(fireWheel({ deltaY: 0, deltaX: -100, shiftKey: true }), true);
    assert.strictEqual(parseInt(scribbleAlpha.value, 10), Math.min(100, op0 + 5), "Shift+Scroll deltaX adjusts opacity");

    // S shared between S+Scroll (softness) and S tap (maximize)
    const soft0 = parseInt(scribbleSoftness.value, 10);
    assert.strictEqual(fc.maximized, false);
    fireDoc("keydown", { key: "s", code: "KeyS" });
    assert.strictEqual(fc.maximized, false, "Shared S key defers maximize until keyup");
    assert.strictEqual(fireWheel({ deltaY: -100 }), true);
    assert.strictEqual(parseInt(scribbleSoftness.value, 10), soft0 + 5, "S+Scroll adjusts softness");
    fireDoc("keyup", { key: "s", code: "KeyS" });
    assert.strictEqual(fc.maximized, false, "S+Scroll must NOT toggle maximize on keyup");

    fireDoc("keydown", { key: "s", code: "KeyS" });
    fireDoc("keyup", { key: "s", code: "KeyS" });
    assert.strictEqual(fc.maximized, true, "Tapping S without scroll toggles maximize");
    fireDoc("keydown", { key: "s", code: "KeyS" });
    fireDoc("keyup", { key: "s", code: "KeyS" });
    assert.strictEqual(fc.maximized, false);

    // F hold-to-pan cursor movement
    firePointer(container, "pointermove", { clientX: 100, clientY: 100 });
    const imgX0 = fc.imgX;
    const imgY0 = fc.imgY;
    fireDoc("keydown", { key: "f", code: "KeyF" });
    assert.strictEqual(fc._moveKeyHeld, true);
    // Drawing blocked while move key held
    firePointer(drawingCanvas, "pointerdown", { clientX: 100, clientY: 100 });
    assert.strictEqual(fc.drawing, false, "Drawing blocked while move hotkey is held");
    firePointer(container, "pointermove", { clientX: 140, clientY: 125 });
    assert.strictEqual(fc.imgX, imgX0 + 40, "Move hotkey pans X");
    assert.strictEqual(fc.imgY, imgY0 + 25, "Move hotkey pans Y");
    fireDoc("keyup", { key: "f", code: "KeyF" });
    assert.strictEqual(fc._moveKeyHeld, false);

    // Q / W shrink and grow brush width
    const wStep0 = parseInt(scribbleWidth.value, 10);
    fireDoc("keydown", { key: "q", code: "KeyQ" });
    assert.strictEqual(parseInt(scribbleWidth.value, 10), Math.max(1, wStep0 - 3), "Q shrinks brush width");
    fireDoc("keydown", { key: "w", code: "KeyW" });
    assert.strictEqual(parseInt(scribbleWidth.value, 10), Math.min(100, Math.max(1, wStep0 - 3) + 3), "W grows brush width");

    // A stroke after right-button pan used to inherit "grabbing" from the frame.
    function checkBrush() {
        assert.strictEqual(scribbleIndicator.style.display, "inline-block");
        assert.strictEqual(drawingCanvas.style.cursor, "none");
        assert.strictEqual(imageContainer.style.cursor, "");
        assert.strictEqual(container.style.cursor, "");
    }
    function stroke() {
        firePointer(drawingCanvas, "pointerdown");
        firePointer(drawingCanvas, "pointermove");
        checkBrush();
        firePointer(drawingCanvas, "pointerup");
        checkBrush();
    }
    firePointer(drawingCanvas, "pointermove");
    checkBrush();
    stroke();
    const panStart = {button: 2, clientX: fc.imgX + 40, clientY: fc.imgY + 40};
    firePointer(container, "pointerdown", panStart);
    assert.strictEqual(imageContainer.style.cursor, "grabbing");
    assert.strictEqual(scribbleIndicator.style.display, "none");
    firePointer(container, "pointermove", {...panStart, clientX: panStart.clientX + 20});
    firePointer(container, "pointerup", panStart);
    checkBrush();
    stroke();

    fireDoc("keydown", { key: "f", code: "KeyF" });
    assert.strictEqual(imageContainer.style.cursor, "grabbing");
    fireDoc("keyup", { key: "f", code: "KeyF" });
    checkBrush();
    firePointer(container, "pointerdown", panStart);
    firePointer(container, "pointercancel");
    assert.strictEqual(fc.dragging, false);
    assert.strictEqual(imageContainer.style.cursor, "");
    assert.strictEqual(drawingCanvas.style.cursor, "");
    firePointer(drawingCanvas, "pointermove");
    checkBrush();
    firePointer(drawingCanvas, "pointerout");
    assert.strictEqual(scribbleIndicator.style.display, "none");
    assert.strictEqual(drawingCanvas.style.cursor, "");
    fc.no_scribbles = true;
    firePointer(drawingCanvas, "pointermove");
    assert.strictEqual(drawingCanvas.style.cursor, "");
    fc.loadImage("");
    assert.strictEqual(container.style.cursor, "pointer");

    console.log("NODE_CANVAS_OK");
}

runSuite(process.argv[2]);
"""


def _verify_real_browser_canvas_alpha():
    """Render two overlapping hard white strokes in headless Firefox and verify zero <255 alpha trench."""
    firefox = shutil.which("firefox")
    if not firefox:
        return None  # skipped if Firefox unavailable

    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        # Extract the exact handleDraw body from canvas.js by loading canvas.js directly in the page.
        html_path = os.path.join(tmp, "test_overlap.html")
        shot_path = os.path.join(tmp, "result.png")
        html = f"""<!doctype html>
<html>
<body style="margin:0;padding:0;background:#000;">
<canvas id="c_new" width="200" height="200" style="display:none;"></canvas>
<canvas id="c_old" width="200" height="200" style="display:none;"></canvas>
<div id="status" style="width:200px;height:200px;background:#808080;"></div>
<script src="file://{CANVAS_JS}"></script>
<script>
function runStroke(canvas, useLegacyDestOut) {{
    const ctx = canvas.getContext("2d", {{willReadFrequently: true}});
    ctx.clearRect(0, 0, 200, 200);

    // Stroke 1: thick white horizontal stroke covering [40..160, 70..130]
    ctx.beginPath();
    ctx.moveTo(40, 100);
    ctx.lineTo(160, 100);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = 60;
    ctx.strokeStyle = "#ffffff";
    ctx.globalCompositeOperation = "source-over";
    ctx.globalAlpha = 1.0;
    ctx.stroke();

    const bg = ctx.getImageData(0, 0, 200, 200);
    if (!useLegacyDestOut) {{
        // Invoke actual ForgeCanvas.prototype.handleDraw on stroke 2 inside stroke 1
        const fakeInstance = {{
            drawingCanvas_: canvas,
            imgScale: 1.0,
            temp_draw_points: [[70, 100]],
            temp_draw_bg: bg,
            scribbleWidth: 6,
            scribbleWidthConsistent: false,
            scribbleAlpha: 75,
            scribbleAlphaFixed: true,
            scribbleSoftness: 0,
            contrast_scribbles: false,
            scribbleColor: "#ffffff",
        }};
        ForgeCanvas.prototype.handleDraw.call(fakeInstance, {{ clientX: 130, clientY: 100 }});
    }} else {{
        ctx.putImageData(bg, 0, 0);
        ctx.beginPath();
        ctx.moveTo(70, 100);
        ctx.lineTo(130, 100);
        ctx.lineWidth = 24;
        ctx.strokeStyle = "#ffffff";
        ctx.save();
        ctx.globalCompositeOperation = "destination-out";
        ctx.globalAlpha = 1.0;
        ctx.stroke();
        ctx.restore();
        ctx.globalCompositeOperation = "source-over";
        ctx.globalAlpha = 1.0;
        ctx.stroke();
    }}

    const img = ctx.getImageData(55, 80, 90, 40).data;
    let minAlpha = 255;
    for (let i = 3; i < img.length; i += 4) {{
        if (img[i] < minAlpha) minAlpha = img[i];
    }}
    return minAlpha;
}}

const minNew = runStroke(document.getElementById("c_new"), false);
const minOld = runStroke(document.getElementById("c_old"), true);
const ok = (minNew === 255) && (minOld < 220);
document.getElementById("status").style.background = ok ? "rgb(0, 255, 0)" : "rgb(255, 0, 0)";
</script>
</body>
</html>
"""
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html)

        profile_dir = os.path.join(tmp, "ff_prof")
        os.makedirs(profile_dir, exist_ok=True)
        env = dict(os.environ, HOME=tmp, MOZ_HEADLESS="1")
        res = subprocess.run(
            [firefox, "--headless", "--no-remote", "--profile", profile_dir, "--window-size=200,200", f"--screenshot={shot_path}", f"file://{html_path}"],
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
        )
        if res.returncode != 0 or not os.path.isfile(shot_path):
            raise RuntimeError(f"Headless Firefox screenshot failed: rc={res.returncode} stderr={res.stderr}")

        im = Image.open(shot_path).convert("RGB")
        r, g, b = im.getpixel((100, 100))
        return (r < 10 and g > 245 and b < 10), (r, g, b)


def run_checks():
    from modules import shared_options

    checks = {}

    # 1. Verify all 11 new ForgeCanvas hotkey options exist with modern defaults and live apply (no needs_reload_ui)
    expected_defaults = {
        "forge_canvas_zoom_hotkey": "Scroll",
        "forge_canvas_brush_size_hotkey": "W + Scroll",
        "forge_canvas_opacity_hotkey": "A + Scroll",
        "forge_canvas_softness_hotkey": "S + Scroll",
        "forge_canvas_hotkey_eraser": "Shift",
        "forge_canvas_hotkey_center": "R",
        "forge_canvas_hotkey_maximize": "F",
        "forge_canvas_hotkey_move": "Disable",
        "forge_canvas_hotkey_color": "E",
        "forge_canvas_hotkey_shrink_brush": "",
        "forge_canvas_hotkey_grow_brush": "",
    }
    opts_ok = True
    for k, default in expected_defaults.items():
        info = shared_options.options_templates.get(k)
        if info is None or info.default != default or info.section[0] != "ui_forgecanvas" or getattr(info, "do_not_save", False):
            opts_ok = False
        if getattr(info, "refresh", None) is not None:
            opts_ok = False
        # Must NOT require UI reload or restart (canvas.js reads opts live)
        comment_after = str(getattr(info, "comment_after", ""))
        if "requires Reload UI" in comment_after or "requires restart" in comment_after:
            opts_ok = False
    checks["shared_options registers all 11 live ForgeCanvas hotkey settings with modern defaults"] = opts_ok

    # 2. Node.js VM harness on canvas.js
    node = shutil.which("node")
    assert node, "node binary is required for JS harness tests"
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as nf:
        nf.write(NODE_CANVAS_HARNESS)
        harness_path = nf.name
    try:
        proc = subprocess.run([node, harness_path, CANVAS_JS], capture_output=True, text=True, timeout=30)
        checks["canvas.js Node VM suite (compositing, hotkeys, brush and pan cursors)"] = (
            proc.returncode == 0 and "NODE_CANVAS_OK" in proc.stdout
        )
        if not checks["canvas.js Node VM suite (compositing, hotkeys, brush and pan cursors)"]:
            print("NODE STDERR:", proc.stderr, "STDOUT:", proc.stdout)
    finally:
        os.unlink(harness_path)

    # 3. Real headless Firefox HTML5 2D canvas alpha-trench test
    ff_res = _verify_real_browser_canvas_alpha()
    if ff_res is not None:
        ff_ok, rgb = ff_res
        checks[f"Headless Firefox real 2D canvas overlap preserves alpha=255 (old drops <220), pixel={rgb}"] = ff_ok

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--loglevel", "warning"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        checks = run_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_forge_canvas_fixes():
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
