import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import types
from unittest import mock

import gradio as gr
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NODE_JS_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

function runScriptJsChecks(scriptPath) {
    const code = fs.readFileSync(scriptPath, "utf8");
    const listeners = {};
    let uiLoadedCount = 0;
    const footerEl = { id: "footer" };
    let hasFooter = true;
    const appEl = {
        querySelector: (sel) => {
            if (sel === "#txt2img_prompt") return null;
            if (sel === "#footer") return hasFooter ? footerEl : null;
            return null;
        },
    };
    let currentTabContent = null;
    let tabWrapperEl = null;
    let currentTabBtn = null;
    class DummyMutationObserver {
        constructor(cb) { this.cb = cb; }
        observe() {}
        disconnect() {}
    }
    const ctx = {
        document: {
            addEventListener: (ev, fn) => { listeners[ev] = fn; },
            getElementsByTagName: (tag) => (tag === "gradio-app" ? [appEl] : []),
            getElementById: () => null,
            querySelector: () => null,
            activeElement: null,
        },
        window: {},
        MutationObserver: DummyMutationObserver,
        setTimeout,
        clearTimeout,
    };
    appEl.querySelector = (sel) => {
        if (sel === "#txt2img_prompt") return null;
        if (sel === "#footer") return hasFooter ? footerEl : null;
        if (sel === "#tabs > .tab-wrapper, #tabs > .tab-nav") return tabWrapperEl;
        if (sel.includes('aria-selected="true"') && sel.includes("#tabs > .tab-wrapper")) return currentTabBtn;
        if (sel.includes(".tabitem")) return currentTabContent;
        return null;
    };
    vm.runInNewContext(code, ctx);
    ctx.onUiLoaded(() => { uiLoadedCount++; });
    // Trigger DOMContentLoaded and run observer callback with #txt2img_prompt absent, #footer present
    let observedCb = null;
    ctx.MutationObserver = class {
        constructor(cb) { observedCb = cb; }
        observe() {}
        disconnect() {}
    };
    listeners["DOMContentLoaded"]();
    assert.strictEqual(typeof observedCb, "function");
    observedCb([]);
    assert.strictEqual(uiLoadedCount, 1, "onUiLoaded must fire when #footer exists even if #txt2img_prompt is hidden");

    // Trigger keydown when get_uiCurrentTabContent() is null and when buttons are absent
    for (const tabObj of [null, { querySelector: () => null }]) {
        currentTabContent = tabObj;
        for (const ev of [
            { key: "Enter", keyCode: 13, ctrlKey: true, preventDefault() {} },
            { key: "Enter", keyCode: 13, altKey: true, preventDefault() {} },
            { key: "Escape", keyCode: 27, preventDefault() {} },
        ]) {
            listeners["keydown"](ev);
        }
    }

    // When #tabs > .tab-wrapper exists, script.js attaches an attribute observer and fires onUiTabChange on attribute-only tab switch
    const tabBtn1 = { id: "tab_txt2img-button", textContent: "txt2img" };
    const tabBtn2 = { id: "tab_img2img-button", textContent: "img2img" };
    tabWrapperEl = { id: "tabs_wrapper", isConnected: true };
    currentTabBtn = tabBtn1;
    const tabChangeEvents = [];
    ctx.onUiTabChange(() => { tabChangeEvents.push(ctx.uiCurrentTab); });
    const tabObservers = [];
    ctx.MutationObserver = class {
        constructor(cb) {
            this.cb = cb;
            this.observed = [];
            this.disconnected = false;
            tabObservers.push(this);
        }
        observe(target, opts) { this.observed.push({ target, opts }); }
        disconnect() { this.disconnected = true; }
    };
    observedCb([]);
    assert.strictEqual(tabObservers.length, 1, "must attach attribute observer to #tabs > .tab-wrapper");
    assert.strictEqual(tabObservers[0].observed.length, 1);
    assert.strictEqual(tabObservers[0].observed[0].target, tabWrapperEl);
    assert.deepStrictEqual(JSON.parse(JSON.stringify(tabObservers[0].observed[0].opts)), {
        attributes: true,
        attributeFilter: ["class", "aria-selected"],
        subtree: true,
    });
    assert.strictEqual(ctx.uiCurrentTab, tabBtn1);
    assert.deepStrictEqual(tabChangeEvents, [tabBtn1]);

    // Reuse existing attribute observer while tabWrapperEl remains connected
    observedCb([]);
    assert.strictEqual(tabObservers.length, 1, "must not recreate attribute observer while #tabs > .tab-wrapper stays connected");

    // Switching active tab and firing only the attribute observer (no childList mutation) updates uiCurrentTab and invokes onUiTabChange
    currentTabBtn = tabBtn2;
    tabObservers[0].cb([{ type: "attributes", attributeName: "aria-selected", target: tabBtn2 }]);
    assert.strictEqual(ctx.uiCurrentTab, tabBtn2, "uiCurrentTab must update when attribute observer fires");
    assert.deepStrictEqual(tabChangeEvents, [tabBtn1, tabBtn2], "onUiTabChange must fire without childList mutation");
}

function runUiJsChecks(uiJsPath) {
    const code = fs.readFileSync(uiJsPath, "utf8");
    const clicked = [];
    const subButtons = [0, 1, 2, 3].map((idx) => ({
        click: () => clicked.push("mode_" + idx),
        classList: { contains: () => false },
        getAttribute: (k) => (idx === 2 && k === "aria-selected" ? "true" : null),
    }));
    const elements = {
        tab_txt2img: null,
        "tab_txt2img-button": { click: () => clicked.push("tab_txt2img") },
        "tab_img2img-button": { click: () => clicked.push("tab_img2img") },
        "tab_extras-button": { click: () => clicked.push("tab_extras") },
        mode_img2img: {
            querySelectorAll: (sel) => (sel === "button" ? subButtons : []),
            querySelector: () => ({ querySelectorAll: (sel) => (sel === "button" ? subButtons : []) }),
        },
    };
    const appEl = {
        getElementById: (id) => elements[id] || null,
        querySelector: () => null,
    };
    const ctx = {
        window: {},
        gradioApp: () => appEl,
        onUiLoaded: () => {},
        onUiUpdate: () => {},
        onAfterUiUpdate: () => {},
        onUiTabChange: () => {},
        onOptionsChanged: () => {},
        opts: {},
        localGet: () => null,
        localSet: () => {},
        localRemove: () => {},
        showSubmitButtons: () => {},
        requestProgress: () => {},
        create_submit_args: (a) => Array.from(a),
        randomId: () => "id",
        updateInput: () => {},
    };
    vm.runInNewContext(code, ctx);
    assert.strictEqual(typeof ctx.switch_to_svd, "undefined", "switch_to_svd must be removed");
    ctx.switch_to_txt2img();
    ctx.switch_to_img2img();
    ctx.switch_to_inpaint();
    ctx.switch_to_extras();
    assert.deepStrictEqual(
        clicked,
        ["tab_txt2img", "tab_img2img", "mode_0", "tab_img2img", "mode_2", "tab_extras"],
        "tab switches must target #tab_<ifid>-button and mode_img2img subtabs"
    );
    assert.deepStrictEqual(
        Array.from(ctx.create_submit_args(["task", "p", "n", "s1", "s2"], 4)),
        ["task", "p", "n", "s1", "s2"],
        "create_submit_args must preserve all Gradio 6 input arguments without slicing"
    );
    assert.deepStrictEqual(
        Array.from(ctx.get_img2img_tab_index(0, "x", "y")),
        [2, "x", "y"],
        "get_img2img_tab_index must preserve arguments and read aria-selected tabs"
    );
    // setupResolutionPasting must not throw when inputs are absent
    ctx.setupResolutionPasting("txt2img");
    ctx.setupResolutionPasting("img2img");
}

function runAspectRatioChecks(arPath) {
    const code = fs.readFileSync(arPath, "utf8");
    let afterUiUpdateCb = null;
    const widthListeners = {};
    const heightListeners = {};
    const makeInput = (containerId, val, listenerStore) => ({
        value: val,
        classList: {
            set: new Set(),
            contains(c) { return this.set.has(c); },
            add(c) { this.set.add(c); },
        },
        parentElement: { id: "head_wrap" },
        closest(sel) {
            if (sel === "#" + containerId) return { id: containerId };
            return null;
        },
        addEventListener(ev, fn) { listenerStore[ev] = fn; },
    });
    const wInput = makeInput("img2img_width", "768", widthListeners);
    const hInput = makeInput("img2img_height", "512", heightListeners);
    const arPreviewRect = { id: "imageARPreview", style: { display: "none" } };
    const dummyImg = {
        naturalWidth: 1024,
        naturalHeight: 1024,
        clientWidth: 256,
        clientHeight: 256,
        getBoundingClientRect: () => ({ top: 10, left: 20 }),
    };
    const appEl = {
        querySelector: (sel) => {
            if (sel === "#imageARPreview") return arPreviewRect;
            if (sel === "#tab_img2img") return { style: { display: "block" } };
            if (sel === "#img2img_image div[data-testid=image] img") return dummyImg;
            return null;
        },
        querySelectorAll: (sel) => (sel === "input" ? [wInput, hInput] : []),
        appendChild: () => {},
    };
    const ctx = {
        gradioApp: () => appEl,
        get_tab_index: () => 0,
        onAfterUiUpdate: (fn) => { afterUiUpdateCb = fn; },
        window: { scrollX: 0, scrollY: 0 },
        document: { createElement: () => arPreviewRect },
        setTimeout,
        clearTimeout,
    };
    vm.runInNewContext(code, ctx);
    assert.strictEqual(typeof afterUiUpdateCb, "function");
    afterUiUpdateCb();
    assert.ok(wInput.classList.contains("scrollwatch"), "nested number input under #img2img_width must bind scrollwatch");
    assert.ok(hInput.classList.contains("scrollwatch"), "nested number input under #img2img_height must bind scrollwatch");
    assert.strictEqual(typeof widthListeners["input"], "function");
    wInput.value = "1024";
    widthListeners["input"]({ target: wInput });
    assert.strictEqual(arPreviewRect.style.display, "block");
    assert.strictEqual(arPreviewRect.style.width, "256px");
    assert.strictEqual(arPreviewRect.style.height, "128px");
}

function runMobileJsChecks(mobilePath) {
    const code = fs.readFileSync(mobilePath, "utf8");
    const appEl = {
        querySelector: () => null,
        getElementById: (id) => (id === "txt2img_results" ? { offsetParent: {}, offsetLeft: 0, classList: { toggle() {} } } : null),
    };
    const ctx = {
        window: { addEventListener: () => {} },
        gradioApp: () => appEl,
        onUiLoaded: () => {},
    };
    vm.runInNewContext(code, ctx);
    ctx.reportWindowSize();
}

function runGenerationParamsChecks(genParamsPath) {
    const code = fs.readFileSync(genParamsPath, "utf8");
    let afterUiUpdateCb = null;
    const mountedCallbacks = {};
    const rafQueue = new Map();
    const timeoutQueue = new Map();
    let nextRafId = 1;
    let nextTimerId = 1;
    const infoClicks = [];

    const makeGallery = () => {
        const handlers = {};
        return {
            isConnected: true,
            handlers,
            counts: { click: 0, keydown: 0 },
            addEventListener(ev, fn) {
                this.counts[ev] = (this.counts[ev] || 0) + 1;
                handlers[ev] = fn;
            },
        };
    };

    let txtGallery = makeGallery();
    let modalEl = null;
    let modalObserverCb = null;

    const appEl = {
        querySelector: (sel) => (sel === "#txt2img_gallery" ? txtGallery : null),
        getElementById: (id) => {
            if (id === "lightboxModal") return modalEl;
            if (id === "txt2img_generation_info_button") return { click: () => infoClicks.push(id) };
            return null;
        },
    };

    const ctx = {
        generationTabs: ["txt2img", "img2img", "video", "audio"],
        gradioApp: () => appEl,
        get_uiCurrentGenerationTab: () => "txt2img",
        onAfterUiUpdate: (fn) => { afterUiUpdateCb = fn; },
        onElementMounted: (sel, fn) => { mountedCallbacks[sel] = fn; },
        MutationObserver: class {
            constructor(cb) { this.cb = cb; if (!modalObserverCb) modalObserverCb = cb; }
            observe(target) { if (target === modalEl) modalObserverCb = this.cb; }
            disconnect() {}
        },
        requestAnimationFrame: (fn) => {
            const id = nextRafId++;
            rafQueue.set(id, fn);
            return id;
        },
        cancelAnimationFrame: (id) => { rafQueue.delete(id); },
        setTimeout: (fn) => {
            const id = nextTimerId++;
            timeoutQueue.set(id, fn);
            return id;
        },
        clearTimeout: (id) => { timeoutQueue.delete(id); },
    };

    const flushAsync = () => {
        for (const [id, fn] of Array.from(rafQueue.entries())) {
            rafQueue.delete(id);
            fn();
        }
        assert.strictEqual(infoClicks.length, 0, "button must not click before post-rAF setTimeout flushes");
        for (const [id, fn] of Array.from(timeoutQueue.entries())) {
            timeoutQueue.delete(id);
            fn();
        }
    };

    vm.runInNewContext(code, ctx);
    assert.strictEqual(typeof mountedCallbacks["#txt2img_gallery"], "function");
    // Must not throw when lightboxModal is null and must not double-bind listeners
    mountedCallbacks["#txt2img_gallery"](txtGallery);
    afterUiUpdateCb();
    assert.strictEqual(txtGallery.counts.click, 1, "click listener must bind once");
    assert.strictEqual(txtGallery.counts.keydown, 1, "keydown listener must bind once");

    // Rapid clicks must NOT fire synchronously and must debounce into 1 deferred click
    txtGallery.handlers.click();
    txtGallery.handlers.click();
    assert.strictEqual(infoClicks.length, 0, "click must schedule asynchronously via rAF + setTimeout");
    flushAsync();
    assert.strictEqual(infoClicks.length, 1, "debounced clicks must trigger info button once after DOM flush");

    // Keyboard navigation (ArrowLeft, ArrowRight, ArrowUp, ArrowDown, Escape)
    for (const ev of [
        { key: "ArrowLeft", keyCode: 37 },
        { key: "ArrowUp", keyCode: 38 },
        { key: "ArrowRight", keyCode: 39 },
        { key: "ArrowDown", keyCode: 40 },
        { key: "Escape", keyCode: 27 },
    ]) {
        infoClicks.length = 0;
        txtGallery.handlers.keydown(ev);
        assert.strictEqual(infoClicks.length, 0, "keydown must not click synchronously");
        flushAsync();
        assert.strictEqual(infoClicks.length, 1, "keydown " + ev.key + " must trigger info update after flush");
    }

    // Replaced gallery element re-binds when old element becomes disconnected
    txtGallery.isConnected = false;
    const replacementGallery = makeGallery();
    txtGallery = replacementGallery;
    modalEl = { isConnected: true, style: { display: "none" } };
    afterUiUpdateCb();
    assert.strictEqual(replacementGallery.counts.click, 1, "disconnected gallery must rebind on replacement element");
    infoClicks.length = 0;
    modalObserverCb([{ target: modalEl }]);
    assert.strictEqual(infoClicks.length, 0);
    flushAsync();
    assert.strictEqual(infoClicks.length, 1);
}

const [scriptJs, uiJs, arJs, mobileJs, genParamsJs] = process.argv.slice(1);
runScriptJsChecks(scriptJs);
runUiJsChecks(uiJs);
runAspectRatioChecks(arJs);
runMobileJsChecks(mobileJs);
runGenerationParamsChecks(genParamsJs);
console.log("NODE_OK");
"""


def ui_gradio4_checks():
    from modules import (
        infotext_utils,
        scripts,
        shared,
        txt2img,
        ui_extra_networks_checkpoints_user_metadata,
        ui_loadsave,
        ui_settings,
    )
    from modules_forge import family_controls

    checks = {}

    # 1. connect_paste + connect_paste_params_buttons switch_to_* chained after backend dependency
    infotext_utils.reset()
    with gr.Blocks() as demo_send:
        src_gal = gr.Gallery()
        src_info = gr.Textbox()
        btn_img = gr.Button("Send to img2img")
        btn_inp = gr.Button("Send to inpaint")
        dst_img = gr.Image()
        dst_inp = gr.Image()
        w_comp = gr.Slider(minimum=64, maximum=2048, step=8, value=512)
        h_comp = gr.Slider(minimum=64, maximum=2048, step=8, value=512)
        infotext_utils.add_paste_fields("img2img", dst_img, [(w_comp, "Size-1"), (h_comp, "Size-2")])
        infotext_utils.add_paste_fields("inpaint", dst_inp, [(w_comp, "Size-1"), (h_comp, "Size-2")])
        infotext_utils.register_paste_params_button(
            infotext_utils.ParamBinding(paste_button=btn_img, tabname="img2img", source_text_component=src_info, source_image_component=src_gal)
        )
        infotext_utils.register_paste_params_button(
            infotext_utils.ParamBinding(paste_button=btn_inp, tabname="inpaint", source_text_component=src_info, source_image_component=src_gal)
        )
        infotext_utils.connect_paste_params_buttons()
    cfg_send = demo_send.get_config_file()
    deps_by_id = {d["id"]: d for d in cfg_send["dependencies"]}
    then_img = [d for d in cfg_send["dependencies"] if "switch_to_img2img" in (d.get("js") or "")]
    then_inp = [d for d in cfg_send["dependencies"] if "switch_to_inpaint" in (d.get("js") or "")]
    checks["Send to img2img and Send to inpaint chain switch_to_* after backend paste dependency"] = (
        len(then_img) == 1
        and then_img[0].get("trigger_after") in deps_by_id
        and deps_by_id[then_img[0]["trigger_after"]].get("backend_fn") is True
        and len(then_inp) == 1
        and then_inp[0].get("trigger_after") in deps_by_id
        and deps_by_id[then_inp[0]["trigger_after"]].get("backend_fn") is True
    )
    infotext_utils.reset()

    # 2. hidden_tabs for txt2media / img2img: family_controls._prune_unrendered + connect_paste_params_buttons
    family_controls.reset()
    infotext_utils.reset()
    with gr.Blocks() as hidden_tab:
        h_w = gr.Slider(value=512)
        h_h = gr.Slider(value=512)
        h_sampler = gr.Dropdown(choices=["Euler"], value="Euler")
        h_sched = gr.Dropdown(choices=["Automatic"], value="Automatic")
        h_seed_extra = gr.Checkbox(value=False)
        h_img = gr.Image()
        h_btn_to_hidden = gr.Button("To hidden")
        h_controls = types.SimpleNamespace(
            accordion=gr.Accordion(),
            references=gr.Accordion(),
            enhancer=gr.Accordion(),
            variant=gr.Dropdown(),
            defaults=gr.Button(),
            shift=gr.Slider(),
            mu_by_resolution=gr.Checkbox(),
            video=gr.Accordion(),
            frames=gr.Number(),
            fps=gr.Number(),
            duration=gr.HTML(),
            audio=gr.Accordion(),
        )
        family_controls.tabs["txt2img"] = types.SimpleNamespace(
            controls=h_controls, width=h_w, height=h_h, sampler=h_sampler, scheduler=h_sched,
            hr_sampler=None, hr_scheduler=None, seed_extra=h_seed_extra,
        )
        family_controls.watched.extend([h_sampler, h_sched])
        infotext_utils.add_paste_fields("txt2img", h_img, [(h_w, "Size-1"), (h_h, "Size-2")])

    with gr.Blocks() as demo_hidden:
        settings_textbox = gr.Textbox(value="{}")
        family_controls.memo.state = gr.State(None)
        visible_img = gr.Image()
        visible_w = gr.Slider(value=512)
        visible_btn = gr.Button("Send to hidden txt2img")
        visible_from_hidden_btn = gr.Button("From hidden to img2img")
        infotext_utils.add_paste_fields("img2img", visible_img, [(visible_w, "Prompt")])
        infotext_utils.register_paste_params_button(
            infotext_utils.ParamBinding(paste_button=visible_btn, tabname="txt2img", source_tabname="img2img")
        )
        infotext_utils.register_paste_params_button(
            infotext_utils.ParamBinding(paste_button=visible_from_hidden_btn, tabname="img2img", source_tabname="txt2img")
        )
        settings_textbox.change(
            fn=lambda *a: {},
            inputs=family_controls.inputs(),
            outputs=family_controls.outputs(),
        )
        infotext_utils.connect_paste_params_buttons()
    cfg_hidden = demo_hidden.get_config_file()
    comp_ids_hidden = {c["id"] for c in cfg_hidden["components"]}
    missing_hidden = [
        cid for d in cfg_hidden["dependencies"]
        for cid in d.get("inputs", []) + d.get("outputs", [])
        if cid not in comp_ids_hidden
    ]
    checks["hidden txt2media/img2img prunes family_controls and skips unrendered paste bindings cleanly"] = (
        missing_hidden == []
        and "txt2img" not in family_controls.tabs
        and family_controls.watched == []
    )
    family_controls.reset()
    infotext_utils.reset()

    # 3. ExtraOptionsSection.ui attaches .load() to root parent Blocks
    eos_path = os.path.join(ROOT, "extensions-builtin", "extra-options-section", "scripts", "extra_options_section.py")
    spec_eos = importlib.util.spec_from_file_location("test_extra_options_section_mod", eos_path)
    eos_mod = importlib.util.module_from_spec(spec_eos)
    spec_eos.loader.exec_module(eos_mod)
    eos_sec = eos_mod.ExtraOptionsSection()
    with gr.Blocks() as tab_eos:
        with mock.patch.dict(shared.opts.data, {"extra_options_txt2img": ["sd_model_checkpoint"], "extra_options_cols": 1, "extra_options_accordion": False}), \
                mock.patch("modules.ui_settings.create_setting_component", side_effect=lambda k: gr.Textbox(label=k)):
            comps = eos_sec.ui(False)
    with gr.Blocks() as demo_eos:
        tab_eos.render()
    cfg_eos = demo_eos.get_config_file()
    load_deps = [d for d in cfg_eos["dependencies"] if any(t[1] == "load" for t in d.get("targets", []))]
    checks["ExtraOptionsSection registers .load() onto parent Blocks visible in demo.get_config_file()"] = (
        len(comps) == 1 and len(load_deps) == 1 and comps[0]._id in load_deps[0]["outputs"]
    )

    # 4. txt2img_upscale_function falls back to index_of_first_image when gallery_index == -1
    img_grid = Image.new("RGB", (32, 32), (1, 1, 1))
    img_gen = Image.new("RGB", (64, 64), (2, 2, 2))
    geninfo = json.dumps({
        "index_of_first_image": 1,
        "infotexts": ["grid", "a cat\nSteps: 20, Size: 64x64, Seed: 123"],
    })
    recorded_firstpass = []

    def fake_create(id_task, req, *args, force_enable_hr=False):
        p = types.SimpleNamespace(
            width=64, height=64, hr_scale=1.25, hr_resize_x=0, hr_resize_y=0,
            hr_upscale_to_x=0, hr_upscale_to_y=0, override_settings={},
            extra_generation_params={}, script_args=[],
        )
        p.calculate_target_resolution = lambda: setattr(p, "hr_upscale_to_x", 80) or setattr(p, "hr_upscale_to_y", 80)
        p.close = lambda: None
        return p

    def fake_proc_img(p):
        recorded_firstpass.append(p.firstpass_image.size)
        out = Image.new("RGB", (80, 80), (3, 3, 3))
        return types.SimpleNamespace(images=[out], infotexts=["upscaled"], info="ok", comments="")

    dummy_args = ["a cat", "", [], 1, 1, 7.0, 64, 64, False, 0.5, 1.25, "Latent", 0, 0, 0, "Use same checkpoint", "Use same sampler", "Use same scheduler", "", "", 0.0]
    with mock.patch.object(txt2img, "txt2img_create_processing", side_effect=fake_create), \
            mock.patch.object(txt2img.modules.processing, "process_images", side_effect=fake_proc_img), \
            mock.patch.object(txt2img.modules.scripts, "scripts_txt2img", types.SimpleNamespace(run=lambda *a, **kw: None)), \
            mock.patch.dict(shared.opts.data, {"hires_button_gallery_inset": True}):
        out_gal, _, _, _ = txt2img.txt2img_upscale_function(
            "t1", types.SimpleNamespace(username="test"), [(img_grid, None), (img_gen, None)], -1, geninfo, *dummy_args
        )
        out_gal_zero, _, _, _ = txt2img.txt2img_upscale_function(
            "t2", types.SimpleNamespace(username="test"), [(img_gen, None)], -1, json.dumps({"index_of_first_image": 0, "infotexts": ["a cat"]}), *dummy_args
        )
    checks["txt2img_upscale_function falls back cleanly when gallery_index == -1"] = (
        recorded_firstpass == [(64, 64), (64, 64)] and len(out_gal) == 3 and len(out_gal_zero) == 2
    )

    # 5. CheckpointUserMetadataEditor unique elem_ids and no checpoint typo
    fake_page = types.SimpleNamespace(name="Checkpoints", extra_networks_tabname="checkpoints", items={})
    with gr.Blocks():
        ed_t2i = ui_extra_networks_checkpoints_user_metadata.CheckpointUserMetadataEditor(None, "txt2img", fake_page)
        ed_t2i.create_ui()
        ed_i2i = ui_extra_networks_checkpoints_user_metadata.CheckpointUserMetadataEditor(None, "img2img", fake_page)
        ed_i2i.create_ui()
    checks["CheckpointUserMetadataEditor uses unique tab-scoped elem_id without checpoint typo"] = (
        ed_t2i.select_vae.elem_id == "txt2img_checkpoints_edit_user_metadata_preferred_vae"
        and ed_i2i.select_vae.elem_id == "img2img_checkpoints_edit_user_metadata_preferred_vae"
    )

    # 6. Source checks on ui.py, ui_extra_networks.py, style.css
    ui_src = open(os.path.join(ROOT, "modules", "ui.py"), encoding="utf-8").read()
    en_src = open(os.path.join(ROOT, "modules", "ui_extra_networks.py"), encoding="utf-8").read()
    settings_src = open(os.path.join(ROOT, "modules", "ui_settings.py"), encoding="utf-8").read()
    ext_src = open(os.path.join(ROOT, "modules", "ui_extensions.py"), encoding="utf-8").read()
    media_src = open(os.path.join(ROOT, "modules", "ui_media_tabs.py"), encoding="utf-8").read()
    mgpu_src = open(os.path.join(ROOT, "modules_forge", "multigpu.py"), encoding="utf-8").read()
    tc_src = open(os.path.join(ROOT, "extensions-builtin", "sd_forge_torch_compile", "scripts", "forge_torch_compile.py"), encoding="utf-8").read()
    css_src = open(os.path.join(ROOT, "style.css"), encoding="utf-8").read()
    checks["Copy image uses .then(), ui_extra_networks drops lambda: None roundtrips, style.css deduplicated"] = (
        "copy_event.then(" in ui_src
        and ui_src.count('elem_id="img2img_column_size"') == 1
        and ".then(fn=lambda: None" not in en_src
        and css_src.count("#txt2img_generate, #img2img_generate, #video_generate, #audio_generate {") == 1
        and "#txt2img_generate, #img2img_generate {" not in css_src
        and "overflow: overlay" not in css_src
        and "min-width: max-content !important;" in css_src
        and "max-width: calc(100vw - 2rem) !important;" in css_src
        and "width: auto !important;" in css_src
    )
    checks["Page load uses lazy extra networks, unqueued/spinner-free load hooks, and static initial values"] = (
        "ui_extra_networks.create_ui(txt2img_interface, [txt2img_generation_tab], 'txt2img', lazy=True)" in ui_src
        and "ui_extra_networks.create_ui(img2img_interface, [img2img_generation_tab], 'img2img', lazy=True)" in ui_src
        and "value=lambda:" not in tc_src
        and "value=lambda: opts.dumpjson()" not in ui_src
        and "value=lambda: opts.dumpjson()" not in settings_src
        and "value=lambda: shared.opts.img2img_batch_process_order" not in ui_src
        and "_register_consolidated_boot_load(" in ui_src
        and "fn=_consolidated_boot_load," in ui_src
        and "extensions_tab.select(" in ui_src
        and "ui.load(" not in ext_src
        and "backup_tab.select(fn=update_config_states_table, inputs=[config_states_list], outputs=[config_states_table], queue=False, show_progress=False)" in ext_src
        and "demo.load(fn=sync_models, inputs=[], outputs=sync_outputs, queue=False, show_progress=False)" in media_src
        and "demo.load(fn=_refresh_ui, inputs=[], outputs=refresh_outputs, queue=False, show_progress=False)" in mgpu_src
        and 'show_progress="hidden",' in settings_src
        and "show_progress_on=self.text_settings" in settings_src
    )

    # 7. Node --check & VM execution on JS files
    webui_src = open(os.path.join(ROOT, "webui.py"), encoding="utf-8").read()
    from modules import shared
    with gr.Blocks() as api_blk:
        api_tb = gr.Textbox()
        api_btn = gr.Button("Go")
        api_btn.click(lambda x: x, inputs=[api_tb], outputs=[api_tb], api_name="go")
    api_blk.show_api = False
    empty_api = api_blk.get_api_info()
    api_blk.show_api = True
    full_api = api_blk.get_api_info()
    checks["webui.py passes show_api=False, Blocks.get_api_info short-circuits when show_api=False, and quicksettings_list defaults cleanly"] = (
        "shared.demo.show_api = False" in webui_src
        and "footer_links=[]" in webui_src
        and empty_api == {"named_endpoints": {}, "unnamed_endpoints": {}}
        and "/go" in full_api.get("named_endpoints", {})
        and shared.opts.data_labels["quicksettings_list"].default == ["sd_model_checkpoint", "sd_vae", "sd_text_encoder", "sd_checkpoint_load_mode"]
    )
    js_paths = [
        os.path.join(ROOT, "script.js"),
        os.path.join(ROOT, "javascript", "ui.js"),
        os.path.join(ROOT, "javascript", "aspectRatioOverlay.js"),
        os.path.join(ROOT, "extensions-builtin", "mobile", "javascript", "mobile.js"),
        os.path.join(ROOT, "javascript", "generationParams.js"),
    ]
    dd_js = os.path.join(ROOT, "javascript", "dropdown_options.js")
    db_js = os.path.join(ROOT, "javascript", "input_debounce.js")
    for p in js_paths + [dd_js, db_js]:
        res_chk = subprocess.run(["node", "--check", p], capture_output=True, text=True)
        assert res_chk.returncode == 0, f"node --check failed for {p}: {res_chk.stderr}"
    checks["javascript/dropdown_options.js exists and passes node --check"] = os.path.isfile(dd_js)
    checks["javascript/input_debounce.js exists and passes node --check"] = os.path.isfile(db_js)
    node_res = subprocess.run(["node", "-e", NODE_JS_HARNESS, *js_paths], capture_output=True, text=True)
    checks["Node VM harness verifies script.js, ui.js, aspectRatioOverlay.js, mobile.js, and generationParams.js"] = (
        node_res.returncode == 0 and node_res.stdout.strip().splitlines()[-1:] == ["NODE_OK"]
    )
    if not checks["Node VM harness verifies script.js, ui.js, aspectRatioOverlay.js, mobile.js, and generationParams.js"]:
        print("NODE STDERR:", node_res.stdout, node_res.stderr)

    # 8. gradio_extensions skips callbacks on render=False shadow updates outside gr.Blocks
    import gradio.context
    from modules import script_callbacks

    assert gradio.context.Context.root_block is None
    with mock.patch.object(script_callbacks, "before_component_callback") as before_cb, \
         mock.patch.object(script_callbacks, "after_component_callback") as after_cb:
        gr.Textbox(elem_id="settings_json", render=False)
        gr.Column(elem_id="shadow_col", render=False)
        shadow_skipped = before_cb.call_count == 0 and after_cb.call_count == 0

        with gr.Blocks():
            before_cb.reset_mock()
            after_cb.reset_mock()
            tb = gr.Textbox(elem_id="settings_json")
            col = gr.Column(elem_id="real_col")
            with col:
                pass
            real_after_ids = [getattr(call.args[0], "elem_id", None) for call in after_cb.call_args_list]
            real_triggered = (
                before_cb.call_count >= 2
                and getattr(tb, "elem_id", None) in real_after_ids
                and getattr(col, "elem_id", None) in real_after_ids
            )
    checks["gradio_extensions skips callbacks on render=False shadow updates outside Blocks but fires inside Blocks"] = (
        shadow_skipped and real_triggered
    )

    with gr.Blocks():
        top_hid = gr.Textbox(visible=False, elem_id="top_hid")
        int_slider = gr.Slider(minimum=1, maximum=50, step=1, value=1)
        float_slider = gr.Slider(minimum=0.0, maximum=1.0, step=0.05, value=0.5)
        with gr.Accordion("Hidden", visible=False):
            dyn_cb = gr.Checkbox(visible=False, elem_id="dyn_cb")
    checks["gradio_extensions preserves int-step Slider values and keeps visible=False inside hidden parents"] = (
        isinstance(int_slider.preprocess(1), int)
        and int_slider.preprocess(1) == 1
        and isinstance(int_slider.preprocess(1.0), int)
        and int_slider.preprocess(1.0) == 1
        and isinstance(int_slider.preprocess(-1), int)
        and int_slider.preprocess(-1) == -1
        and isinstance(float_slider.preprocess(0.5), float)
        and top_hid.visible == "hidden"
        and dyn_cb.visible is False
    )

    # 9. ui_tempdir in-place local Gallery/Image serving + Gallery_postprocess fast-path
    import asyncio
    from pathlib import Path
    from modules import gradio_extensions, ui_tempdir

    with tempfile.TemporaryDirectory() as img_dir:
        disk_png = os.path.join(img_dir, "sample.png")
        unregistered_png = os.path.join(img_dir, "unregistered.png")
        Image.new("RGB", (16, 16), (12, 34, 56)).save(disk_png)
        Image.new("RGB", (16, 16), (65, 43, 21)).save(unregistered_png)

        with gr.Blocks() as demo_gal:
            gal = gr.Gallery()
            img_comp = gr.Image()

        set_before = demo_gal.temp_file_sets[0]
        ui_tempdir.register_tmp_file(None, disk_png)
        ui_tempdir.register_tmp_file(demo_gal, disk_png)
        in_place_set = demo_gal.temp_file_sets[0] is set_before
        demo_gal.temp_file_sets.append({os.path.abspath(disk_png)})
        str_and_path_match = ui_tempdir.check_tmp_file(demo_gal, disk_png) and ui_tempdir.check_tmp_file(demo_gal, Path(disk_png))

        fresh_png = os.path.join(img_dir, "fresh.png")
        Image.new("RGB", (16, 16), (90, 80, 70)).save(fresh_png)
        prev_demo = shared.demo
        shared.demo = demo_gal
        try:
            post_data = gal.postprocess([fresh_png, (Path(fresh_png), "cap")])
            with mock.patch.object(gal, "async_move_resource_to_block_cache", wraps=gal.async_move_resource_to_block_cache) as copy_spy:
                cached = asyncio.run(ui_tempdir.async_move_files_to_cache(post_data, gal, postprocess=True))
                from gradio.routes import API_PREFIX
                from gradio_client import utils as client_utils

                expected_url = f"{API_PREFIX}/file={client_utils.encode_file_path(fresh_png)}"
                zero_copy_gallery = (
                    copy_spy.call_count == 0
                    and cached[0]["image"]["path"] == fresh_png
                    and cached[0]["image"]["url"] == expected_url
                    and cached[1]["caption"] == "cap"
                    and ui_tempdir.check_tmp_file(demo_gal, fresh_png)
                )

            rejected_outside_upload = False
            try:
                asyncio.run(
                    ui_tempdir.async_move_files_to_cache(
                        {"path": unregistered_png, "meta": {"_type": "gradio.FileData"}},
                        img_comp,
                        postprocess=False,
                        check_in_upload_folder=True,
                    )
                )
            except ValueError:
                rejected_outside_upload = True

            pil_fallback = gal.postprocess([fresh_png, Image.new("RGB", (8, 8))])
            expected_fast = gradio_extensions.original_Gallery_postprocess(gal, [fresh_png, (Path(fresh_png), "cap")])
            fast_parity = post_data.model_dump() == expected_fast.model_dump() and len(pil_fallback.root) == 2
        finally:
            shared.demo = prev_demo

    checks["ui_tempdir serves existing local Gallery/Image files without SHA1/temp-copy and enforces upload security"] = (
        in_place_set and str_and_path_match and zero_copy_gallery and rejected_outside_upload and fast_parity
    )

    # 9b. Issue #512 regression: Gradio 6 /gradio_api/file= serving for external outdir_samples, runtime outdir changes,
    # and registered Gallery files outside data_path (while blocking unregistered external files and blocked_paths).
    from starlette.exceptions import HTTPException as StarletteHTTPException
    from starlette.requests import Request as StarletteRequest
    import gradio.routes as gr_routes

    ui_tempdir.install_ui_tempdir_override()
    with tempfile.TemporaryDirectory() as ext_root:
        fake_data_dir = os.path.join(ext_root, "reforge_new")
        ext_outdir = os.path.join(ext_root, "external_outputs")
        runtime_outdir = os.path.join(ext_root, "runtime_outputs")
        adhoc_dir = os.path.join(ext_root, "adhoc_browser")
        blocked_dir = os.path.join(ext_root, "blocked_secret")
        for d in (fake_data_dir, ext_outdir, runtime_outdir, adhoc_dir, blocked_dir):
            os.makedirs(d, exist_ok=True)

        saved_jpg = os.path.join(ext_outdir, "00001-anima.jpg")
        runtime_png = os.path.join(runtime_outdir, "00002-runtime.png")
        adhoc_registered = os.path.join(adhoc_dir, "registered.png")
        adhoc_unregistered = os.path.join(adhoc_dir, "unregistered.png")
        blocked_png = os.path.join(blocked_dir, "secret.png")
        for p in (saved_jpg, runtime_png, adhoc_registered, adhoc_unregistered, blocked_png):
            Image.new("RGB", (12, 12), (20, 120, 220)).save(p)

        with gr.Blocks() as demo_512:
            gal_512 = gr.Gallery()

        prev_demo_512 = shared.demo
        prev_outdir_samples = getattr(shared.opts, "outdir_samples", "")
        prev_outdir_t2i = getattr(shared.opts, "outdir_txt2img_samples", "")
        try:
            shared.opts.data["outdir_samples"] = ext_outdir
            demo_512.allowed_paths = [fake_data_dir, *ui_tempdir.collect_configured_output_dirs()]
            demo_512.blocked_paths = [blocked_dir]
            shared.demo = demo_512

            pil_out = Image.new("RGB", (12, 12), (20, 120, 220))
            pil_out.already_saved_as = saved_jpg
            saved_ret = ui_tempdir.save_pil_to_file(pil_out)
            clean_saved_ret = "?" not in saved_ret and os.path.isfile(saved_ret)

            dummy_req = StarletteRequest({"type": "http", "method": "GET", "path": "/", "headers": []})
            upload_tmp = os.path.join(ext_root, "uploads")
            os.makedirs(upload_tmp, exist_ok=True)

            resp_ext_outdir = gr_routes.file_fetch(saved_jpg, dummy_req, demo_512, upload_tmp)
            ext_outdir_ok = getattr(resp_ext_outdir, "status_code", 200) == 200

            # Live Settings update to outdir_txt2img_samples without server restart
            shared.opts.data["outdir_txt2img_samples"] = runtime_outdir
            ui_tempdir.on_allowed_dirs_changed()
            resp_runtime_outdir = gr_routes.file_fetch(runtime_png, dummy_req, demo_512, upload_tmp)
            runtime_outdir_ok = getattr(resp_runtime_outdir, "status_code", 200) == 200

            # Single file registered via Gallery postprocess from adhoc external folder works, sibling stays 403
            post_adhoc = gal_512.postprocess([adhoc_registered])
            asyncio.run(ui_tempdir.async_move_files_to_cache(post_adhoc, gal_512, postprocess=True))
            resp_adhoc_ok = gr_routes.file_fetch(adhoc_registered, dummy_req, demo_512, upload_tmp)
            adhoc_registered_ok = getattr(resp_adhoc_ok, "status_code", 200) == 200 and adhoc_dir not in demo_512.allowed_paths

            sibling_blocked_403 = False
            try:
                gr_routes.file_fetch(adhoc_unregistered, dummy_req, demo_512, upload_tmp)
            except StarletteHTTPException as exc:
                sibling_blocked_403 = exc.status_code == 403

            # Blocked path remains 403 even if registered
            ui_tempdir.register_tmp_file(demo_512, blocked_png)
            explicit_blocked_403 = False
            try:
                gr_routes.file_fetch(blocked_png, dummy_req, demo_512, upload_tmp)
            except StarletteHTTPException as exc:
                explicit_blocked_403 = exc.status_code == 403
        finally:
            shared.opts.data["outdir_samples"] = prev_outdir_samples
            shared.opts.data["outdir_txt2img_samples"] = prev_outdir_t2i
            shared.demo = prev_demo_512

    checks["Gradio 6 file_fetch serves external outdir_samples, runtime outdir updates, and registered files while blocking unregistered/blocked paths (#512)"] = (
        clean_saved_ret
        and ext_outdir_ok
        and runtime_outdir_ok
        and adhoc_registered_ok
        and sibling_blocked_403
        and explicit_blocked_403
    )

    canvas_js_path = os.path.join(ROOT, "modules_forge", "forge_canvas", "canvas.js")
    assert subprocess.run(["node", "--check", canvas_js_path], capture_output=True, text=True).returncode == 0
    canvas_js_src = open(canvas_js_path, encoding="utf-8").read()
    cfg_guidance_src = open(os.path.join(ROOT, "extensions-builtin", "sd_forge_cfg_guidance", "scripts", "cfg_guidance.py"), encoding="utf-8").read()
    checks["ForgeCanvas supports Gradio >= 4 and safe_rescale_cfg takes 1 parameter"] = (
        'version.startsWith("4.")' not in canvas_js_src
        and "def safe_rescale_cfg(args, _orig=" not in cfg_guidance_src
    )

    webui_src = open(os.path.join(ROOT, "webui.py"), encoding="utf-8").read()
    checks["webui allowed_paths includes data_path, extensions_dir, and resolved extension paths"] = all(
        token in webui_src
        for token in (
            "data_path,",
            "extensions_dir,",
            "extensions_builtin_dir,",
            "os.path.realpath(ext.path)",
        )
    )

    cbg = gr.CheckboxGroup(choices=["a", "b"], value=False)
    checks["CheckboxGroup coerces boolean defaults and layout classes expose update()"] = (
        cbg.value == []
        and cbg.postprocess(False) == []
        and cbg.preprocess([False, "a"]) == ["a"]
        and hasattr(gr.Column, "update")
        and hasattr(gr.Group, "update")
    )

    from modules import ui as webui_ui

    assets_dir = Path(gr.__file__).parent / "templates" / "frontend" / "assets"
    core_candidates = sorted(assets_dir.glob("core-*.js"))
    core_patched_ok = False
    if core_candidates:
        raw_core = core_candidates[0].read_text(encoding="utf-8")
        patched_core, is_patched = webui_ui._patch_gradio_core_js(raw_core)
        with tempfile.NamedTemporaryFile("w", suffix=".mjs", encoding="utf-8") as tmp_core:
            tmp_core.write(patched_core)
            tmp_core.flush()
            chk_core = subprocess.run(["node", "--check", tmp_core.name], capture_output=True, text=True)
        core_patched_ok = is_patched and chk_core.returncode == 0
    checks["_patch_gradio_core_js patches Gradio 6 core bundle cleanly and passes node --check"] = core_patched_ok

    # Dual checkpoint load mode: config migration, deferred onchange guard, and safe token counter
    from modules import initialize_util, infotext_utils, options as options_mod, sd_models, sd_vae
    opts_mig = options_mod.Options(
        {
            "quicksettings_list": options_mod.OptionInfo(
                ["sd_model_checkpoint", "sd_vae", "sd_text_encoder", "sd_checkpoint_load_mode"],
                "Quicksettings",
            ),
            "sd_checkpoint_load_mode": options_mod.OptionInfo("Load when selected (instant)", "Load mode"),
        },
        [],
    )
    with tempfile.NamedTemporaryFile("w+", suffix=".json") as tmp_opt:
        tmp_opt.write(json.dumps({"quicksettings_list": ["sd_model_checkpoint", "sd_vae", "sd_text_encoder"]}))
        tmp_opt.flush()
        opts_mig.load(tmp_opt.name)
        migrated_qs = opts_mig.data["quicksettings_list"] == ["sd_model_checkpoint", "sd_vae", "sd_text_encoder", "sd_checkpoint_load_mode"]
    with tempfile.NamedTemporaryFile("w+", suffix=".json") as tmp_opt2:
        tmp_opt2.write(json.dumps({"quicksettings_list": ["sd_model_checkpoint", "sd_vae", "sd_text_encoder"], "sd_checkpoint_load_mode": "Load on Generation"}))
        tmp_opt2.flush()
        opts_mig.load(tmp_opt2.name)
        preserved_qs = opts_mig.data["quicksettings_list"] == ["sd_model_checkpoint", "sd_vae", "sd_text_encoder"]

    from modules_forge import main_thread
    saved_model_ref = sd_models.model_data.sd_model
    saved_onchanges = {k: item.onchange for k, item in shared.opts.data_labels.items()}
    try:
        initialize_util.configure_opts_onchange()
        sd_models.model_data.sd_model = types.SimpleNamespace(
            sd_checkpoint_info=types.SimpleNamespace(filename="/models/a.safetensors", title="a.safetensors"),
            cond_stage_model=object(),
        )
        other_ckpt = types.SimpleNamespace(filename="/models/b.safetensors", title="b.safetensors")
        with mock.patch.dict(shared.opts.data, {"sd_checkpoint_load_mode": "Load on Generation", "sd_model_checkpoint": "b.safetensors"}), \
             mock.patch.dict(sd_models.checkpoint_aliases, {"b.safetensors": other_ckpt}, clear=False), \
             mock.patch.object(main_thread, "run_and_wait_result", side_effect=lambda fn, *a, **kw: fn(*a, **kw)):
            tok_html = webui_ui.update_token_counter("a cat", 20, [])
            deferred_tok_ok = "?/?" in tok_html
            with mock.patch.object(sd_models, "reload_model_weights", side_effect=AssertionError("must not reload when deferred")):
                shared.opts.data_labels["sd_model_checkpoint"].onchange()
                deferred_onchange_ok = True
    finally:
        sd_models.model_data.sd_model = saved_model_ref
        for k, cb in saved_onchanges.items():
            shared.opts.data_labels[k].onchange = cb

    checks["sd_checkpoint_load_mode migrates default quicksettings, defers onchange reload, and guards token counter"] = (
        migrated_qs and preserved_qs and deferred_tok_ok and deferred_onchange_ok
        and "sd_checkpoint_load_mode" in shared.opts.data_labels
        and initialize_util is not None
    )

    # Deferred TE/VAE/load-setting reconciliation on active checkpoint + reload_vae_weights load_settings sync
    from modules_forge import role_loader
    saved_sd_model = sd_models.model_data.sd_model
    saved_loaded_models = list(sd_models.model_data.loaded_sd_models)
    saved_active_ckpt = sd_models.model_data._active_checkpoint_setting
    saved_refiner_swapped = sd_models.model_data._refiner_swapped
    saved_in_mem_custom = sd_models.model_data._in_memory_custom_model
    saved_loaded_vae_file = sd_vae.loaded_vae_file
    saved_base_vae = sd_vae.base_vae
    saved_vae_ckpt_info = sd_vae.checkpoint_info
    try:
        ckpt_a = types.SimpleNamespace(filename="/models/a.safetensors", title="a.safetensors", is_safetensors=True)
        active_a = types.SimpleNamespace(
            filename="/models/a.safetensors",
            sd_checkpoint_info=ckpt_a,
            cond_stage_model=object(),
            vae_rejected=None,
            load_settings={"vae_file": None, "sd_text_encoder": "Automatic", "sd_vae_dtype": "Automatic"},
        )
        sd_models.model_data.loaded_sd_models[:] = [active_a]
        sd_models.model_data.sd_model = active_a
        sd_models.model_data._active_checkpoint_setting = "a.safetensors"
        sd_models.model_data._refiner_swapped = False
        sd_models.model_data._in_memory_custom_model = False

        # 1) Deferred mode + active checkpoint + changed sd_vae -> reuses checkpoint and reloads VAE once
        with mock.patch.dict(shared.opts.data, {"sd_checkpoint_load_mode": "Load on Generation", "sd_model_checkpoint": "a.safetensors"}), \
             mock.patch.object(role_loader, "reject"), \
             mock.patch.object(role_loader, "is_incomplete_multi_te_selection", return_value=False), \
             mock.patch.object(sd_models, "load_settings_changed", return_value=None), \
             mock.patch.object(sd_vae, "resolve_vae", return_value=sd_vae.VaeResolution("/models/new_vae.safetensors", "specified in settings")), \
             mock.patch.object(sd_vae, "reload_vae_weights") as mock_reload_vae, \
             mock.patch.object(sd_models.sd_hijack.model_hijack.embedding_db, "load_textual_inversion_embeddings"):
            res_same = sd_models.load_model(ckpt_a)
            deferred_vae_reconcile_ok = (
                res_same is active_a
                and mock_reload_vae.call_count == 1
                and mock_reload_vae.call_args[0][0] is active_a
                and active_a.load_settings["vae_file"] == "/models/new_vae.safetensors"
            )

        # 2) Deferred mode + active checkpoint + changed load settings (e.g. TE) -> teardown & fresh load
        active_a_te = types.SimpleNamespace(
            filename="/models/a.safetensors",
            sd_checkpoint_info=ckpt_a,
            cond_stage_model=object(),
            vae_rejected=None,
            load_settings={"vae_file": "/models/new_vae.safetensors", "sd_text_encoder": "Automatic"},
        )
        sd_models.model_data.loaded_sd_models[:] = [active_a_te]
        sd_models.model_data.sd_model = active_a_te
        class _FreshLoadEntered(RuntimeError):
            pass

        with mock.patch.dict(shared.opts.data, {"sd_checkpoint_load_mode": "Load on Generation", "sd_model_checkpoint": "a.safetensors"}), \
             mock.patch.object(role_loader, "reject"), \
             mock.patch.object(role_loader, "is_incomplete_multi_te_selection", return_value=False), \
             mock.patch.object(sd_models, "load_settings_changed", return_value="it was loaded with text encoder Automatic, the setting is now te_new"), \
             mock.patch.object(sd_models, "complete_model_teardown") as mock_teardown, \
             mock.patch.object(sd_models, "force_memory_deallocation"), \
             mock.patch.object(sd_models, "get_checkpoint_state_dict", side_effect=_FreshLoadEntered()) as mock_get_sd, \
             mock.patch.object(sd_models.sd_hijack.model_hijack.embedding_db, "load_textual_inversion_embeddings"):
            fresh_load_entered = False
            try:
                sd_models.load_model(ckpt_a)
            except _FreshLoadEntered:
                fresh_load_entered = True
            deferred_te_reload_ok = (
                fresh_load_entered
                and mock_teardown.call_count == 1
                and mock_teardown.call_args[0][0] is active_a_te
                and mock_get_sd.call_count == 1
            )

        # 3) Unresolvable native TE in load_settings_changed does not mask sd_vae_dtype changes
        active_native = types.SimpleNamespace(
            filename="/models/native.safetensors",
            sd_checkpoint_info=types.SimpleNamespace(filename="/models/native.safetensors", title="native.safetensors"),
            load_settings={
                "sd_unet_dtype": "Automatic",
                "attention_kernel": "Automatic",
                "sd_text_encoder": "t5.safetensors",
                "sd_text_encoder_dtype": "Automatic",
                "sd_vae_dtype": "fp32",
            },
        )
        with mock.patch.dict(shared.opts.data, {"sd_vae_dtype": "bf16", "sd_text_encoder": "bad_te.safetensors"}), \
             mock.patch.object(sd_models.forge_loader, "unet_dtype_option", return_value="Automatic"), \
             mock.patch.object(sd_models.attention_kernel, "option", return_value="Automatic"), \
             mock.patch.object(sd_models.torch_compile, "load_settings_changed", return_value=None), \
             mock.patch.object(role_loader, "native_diffusion_model", return_value=object()), \
             mock.patch.object(role_loader, "text_encoder_option", side_effect=RuntimeError("bad TE")), \
             mock.patch.object(sd_models.forge_loader, "text_encoder_dtype_option", return_value="Automatic"), \
             mock.patch.object(sd_models.forge_loader, "vae_dtype_option", return_value="bf16"):
            changed_msg = sd_models.load_settings_changed(active_native)
            native_dtype_not_masked_ok = changed_msg is not None and "sd_vae_dtype" in changed_msg

        # 4) reload_checkpoint_only_when_changed + sd_vae change calls reload_vae_weights cleanly + syncs load_settings
        sd_models.model_data.loaded_sd_models[:] = [active_a]
        sd_models.model_data.sd_model = active_a
        sd_models.model_data._active_checkpoint_setting = "a.safetensors"
        sd_models.model_data._refiner_swapped = False
        sd_models.model_data._in_memory_custom_model = False
        active_a.load_settings["vae_file"] = "/models/old_vae.safetensors"
        sd_vae.loaded_vae_file = "/models/old_vae.safetensors"
        with mock.patch.dict(shared.opts.data, {"reload_checkpoint_only_when_changed": True, "sd_model_checkpoint": "a.safetensors"}), \
             mock.patch.object(sd_models, "load_settings_changed", return_value=None), \
             mock.patch.object(sd_vae, "resolve_vae", return_value=sd_vae.VaeResolution("/models/other_vae.safetensors", "specified in settings")), \
             mock.patch.object(sd_vae, "load_vae") as mock_load_vae, \
             mock.patch.object(sd_vae.sd_hijack.model_hijack, "undo_hijack"), \
             mock.patch.object(sd_vae.sd_hijack.model_hijack, "hijack"), \
             mock.patch.object(sd_vae.script_callbacks, "model_loaded_callback"):
            sd_models.reload_model_weights_if_changed()
            only_when_changed_vae_ok = (
                mock_load_vae.call_count == 1
                and active_a.load_settings["vae_file"] == "/models/other_vae.safetensors"
            )
    finally:
        sd_models.model_data.sd_model = saved_sd_model
        sd_models.model_data.loaded_sd_models[:] = saved_loaded_models
        sd_models.model_data._active_checkpoint_setting = saved_active_ckpt
        sd_models.model_data._refiner_swapped = saved_refiner_swapped
        sd_models.model_data._in_memory_custom_model = saved_in_mem_custom
        sd_vae.loaded_vae_file = saved_loaded_vae_file
        sd_vae.base_vae = saved_base_vae
        sd_vae.checkpoint_info = saved_vae_ckpt_info

    checks["deferred mode reconciles active checkpoint TE/VAE/load settings and reload_checkpoint_only_when_changed VAE"] = (
        deferred_vae_reconcile_ok and deferred_te_reload_ok and native_dtype_not_masked_ok and only_when_changed_vae_ok
    )

    # Send to img2img compatibility when stealth_pnginfo monkey-patches send_image_and_dimensions to 1-arg
    orig_send_img_fn = infotext_utils.send_image_and_dimensions
    orig_paste_fields = dict(infotext_utils.paste_fields)
    try:
        sample_img = Image.new("RGB", (640, 384))
        with gr.Blocks() as paste_blk:
            src_gal = gr.Gallery()
            dst_img = gr.Image()
            w_sl = gr.Slider(minimum=64, maximum=2048, step=8, value=512)
            h_sl = gr.Slider(minimum=64, maximum=2048, step=8, value=512)
            send_btn = gr.Button("Send")
            infotext_utils.paste_fields["img2img"] = {
                "init_img": dst_img,
                "fields": [(w_sl, "Size-1"), (h_sl, "Size-2")],
                "override_settings_component": None,
                "tabname": "img2img",
            }
            binding = infotext_utils.ParamBinding(paste_button=send_btn, tabname="img2img", source_image_component=src_gal)
            infotext_utils.send_image_and_dimensions = lambda x: (sample_img, 640, 384)
            with mock.patch.dict(shared.opts.data, {"send_size": True}):
                with mock.patch.object(infotext_utils, "image_from_url_text", return_value=sample_img):
                    saved_bindings = list(infotext_utils.registered_param_bindings)
                    infotext_utils.registered_param_bindings[:] = [binding]
                    infotext_utils.connect_paste_params_buttons()
                    infotext_utils.registered_param_bindings[:] = saved_bindings
            dep_fn = next(d.fn for d in paste_blk.fns.values() if getattr(d.fn, "__name__", "") == "send_image_func")
            res_img, res_w, res_h = dep_fn("dummy")
            stealth_send_ok = res_img is sample_img and res_w == 640 and res_h == 384
    finally:
        infotext_utils.send_image_and_dimensions = orig_send_img_fn
        infotext_utils.paste_fields = orig_paste_fields

    checks["send_image_func supports 1-arg monkey-patched send_image_and_dimensions (stealth_pnginfo)"] = stealth_send_ok

    # Gradio 6 dropdown num_choices_shown=None default (and preserved in Blocks config JSON)
    with gr.Blocks() as dd_blk:
        dd_test = gr.Dropdown(choices=["a", "b"], elem_id="dd_num_choices_test")
    dd_cfg = next(
        c for c in dd_blk.get_config_file()["components"]
        if c.get("props", {}).get("elem_id") == "dd_num_choices_test"
    )
    checks["gr.Dropdown defaults num_choices_shown to None"] = (
        dd_test.num_choices_shown is None
        and "num_choices_shown" in dd_cfg["props"]
        and dd_cfg["props"]["num_choices_shown"] is None
    )

    # ui_settings.to_ui_value normalizes sd_model_checkpoint against checkpoint_aliases / checkpoints_list
    fake_ckpt_info = types.SimpleNamespace(
        title="foo.safetensors [1234567890]",
        short_title="foo [1234567890]",
    )
    saved_ckpt_list = dict(sd_models.checkpoints_list)
    saved_ckpt_aliases = dict(sd_models.checkpoint_aliases)
    try:
        sd_models.checkpoints_list.clear()
        sd_models.checkpoint_aliases.clear()
        sd_models.checkpoints_list[fake_ckpt_info.title] = fake_ckpt_info
        sd_models.checkpoint_aliases["foo.safetensors"] = fake_ckpt_info
        sd_models.checkpoint_aliases[fake_ckpt_info.title] = fake_ckpt_info
        with mock.patch.dict(shared.opts.data, {"sd_checkpoint_dropdown_use_short": False}):
            resolved_full = ui_settings.to_ui_value("sd_model_checkpoint", "foo.safetensors")
        with mock.patch.dict(shared.opts.data, {"sd_checkpoint_dropdown_use_short": True}):
            resolved_short = ui_settings.to_ui_value("sd_model_checkpoint", "foo.safetensors")
        checks["ui_settings.to_ui_value normalizes sd_model_checkpoint full and short"] = (
            resolved_full == "foo.safetensors [1234567890]"
            and resolved_short == "foo [1234567890]"
        )
    finally:
        sd_models.checkpoints_list.clear()
        sd_models.checkpoints_list.update(saved_ckpt_list)
        sd_models.checkpoint_aliases.clear()
        sd_models.checkpoint_aliases.update(saved_ckpt_aliases)

    # style.css does not apply min-height: 768px to #video_gallery or #audio_gallery and defines selected option style
    with open(os.path.join(ROOT, "style.css"), "r", encoding="utf-8") as f:
        style_css = f.read()
    gallery_768_ok = True
    for block in style_css.split("}"):
        if "min-height: 768px" in block:
            header = block.split("{", 1)[0]
            if "#video_gallery" in header or "#audio_gallery" in header:
                gallery_768_ok = False
    checks["style.css isolates #video_gallery/#audio_gallery from 768px and styles selected option"] = (
        gallery_768_ok and "ul.option-list li.item.selected" in style_css
    )

    # modules/launch_utils.py uninstalls legacy PyPI gradio_rangeslider via metadata distribution check without --prefer-binary
    from importlib import metadata as importlib_metadata
    import gradio_rangeslider  # noqa: F401
    with open(os.path.join(ROOT, "modules", "launch_utils.py"), "r", encoding="utf-8") as f:
        launch_utils_src = f.read()
    idx_check = launch_utils_src.find('importlib.metadata.distribution("gradio_rangeslider")')
    idx_uninst = launch_utils_src.find("pip uninstall -y gradio_rangeslider")
    idx_reqs = launch_utils_src.find("if not requirements_met(requirements_file):")
    vendored_not_flagged = False
    try:
        importlib_metadata.distribution("gradio_rangeslider")
    except importlib_metadata.PackageNotFoundError:
        vendored_not_flagged = True
    checks["launch_utils.py uninstalls legacy PyPI gradio_rangeslider cleanly before requirements_met"] = (
        0 <= idx_check < idx_uninst < idx_reqs
        and vendored_not_flagged
        and 'run_pip("uninstall' not in launch_utils_src
    )

    # stealth_infotext.add_data copies read-only transparent RGBA images before mutating pixels
    from modules import stealth_infotext

    ro_img = Image.frombuffer("RGBA", (64, 64), b"\x80\x40\x20\x00" * (64 * 64), "raw", "RGBA", 0, 1)
    assert bool(getattr(ro_img, "readonly", False)) is True
    ro_params = types.SimpleNamespace(image=ro_img, pnginfo={"parameters": "Steps: 10, Sampler: Euler"})
    stealth_infotext.add_data(ro_params, mode="Alpha", compressed=True)
    checks["stealth_infotext.add_data copies readonly transparent RGBA images before pixel write"] = (
        stealth_infotext.read_info_from_image_stealth(ro_params.image) == "Steps: 10, Sampler: Euler"
    )

    # Cold-boot ui_tab_order / hidden_tabs choices populated before render + construction-time snapshot sync
    from modules import shared_items, ui_components
    saved_tab_names = list(getattr(shared, "tab_names", []))
    saved_settings_comps = getattr(shared, "settings_components", None)
    saved_data_labels = dict(shared.opts.data_labels)
    late_backing = []
    try:
        shared.tab_names = []
        shared.opts.data_labels["_test_late_mutated_list"] = options_mod.OptionInfo(
            [],
            "Late mutated test setting",
            ui_components.DropdownMulti,
            lambda: {"choices": late_backing},
            section=("ui", "User interface"),
        )
        with tempfile.NamedTemporaryFile("w+", suffix=".json") as tmp_uiconf, \
             mock.patch.dict(shared.opts.data, {"ui_tab_order": ["txt2media"], "hidden_tabs": []}), \
             mock.patch.object(shared_items, "callbacks_order_settings", return_value={}), \
             mock.patch.object(shared_items, "postprocessing_scripts", return_value=[]):
            tmp_uiconf.write("{}")
            tmp_uiconf.flush()
            ls_cold = ui_loadsave.UiLoadsave(tmp_uiconf.name)
            cold_settings = ui_settings.UiSettings()
            dummy_cold = gr.Label(visible=False, render=False)
            cold_settings.create_ui(ls_cold, dummy_cold)
            empty_before_refresh = (
                cold_settings.component_dict["ui_tab_order"].choices == []
                and cold_settings.component_dict["hidden_tabs"].choices == []
            )
            shared.tab_names = ["txt2media", "img2img", "Video", "Audio", "Settings"]
            cold_settings.refresh_dynamic_components()
            late_backing.append("late_choice")
            with gr.Blocks() as cold_demo:
                cold_settings.add_quicksettings()
                with gr.Tabs():
                    with gr.TabItem("Settings", id="settings") as cold_tab:
                        cold_settings.interface.render()
                    cold_settings.settings_tab = cold_tab
                cold_settings.add_functionality(cold_demo)

            cold_cfg = cold_demo.get_config_file()
            comp_by_elem_id = {
                c.get("props", {}).get("elem_id"): c.get("props", {})
                for c in cold_cfg["components"]
            }
            expected_tab_choices = [(t, t) for t in shared.tab_names]
            norm_choices = lambda ch: [tuple(x) for x in (ch or [])]
            initial_props_ok = (
                norm_choices(comp_by_elem_id.get("setting_ui_tab_order", {}).get("choices")) == expected_tab_choices
                and comp_by_elem_id.get("setting_ui_tab_order", {}).get("value") == ["txt2media"]
                and norm_choices(comp_by_elem_id.get("setting_hidden_tabs", {}).get("choices")) == expected_tab_choices
            )
            select_dep = next(
                d for d in cold_cfg["dependencies"]
                if [cold_tab._id, "select"] in [list(t) for t in d.get("targets", [])]
            )
            select_fn = cold_demo.fns[select_dep["id"]].fn
            select_out = select_fn()
            late_comp_id = cold_settings.component_dict["_test_late_mutated_list"]._id
            late_idx = select_dep["outputs"].index(late_comp_id)
            late_upd = select_out[late_idx]
            tab_idx = select_dep["outputs"].index(cold_settings.component_dict["ui_tab_order"]._id)
            tab_upd = select_out[tab_idx]
            late_sync_ok = (
                isinstance(late_upd, dict)
                and late_upd.get("__type__") == "update"
                and late_upd.get("choices") == ["late_choice"]
                and tab_upd == gr.skip()
            )
    finally:
        shared.tab_names = saved_tab_names
        shared.settings_components = saved_settings_comps
        shared.opts.data_labels.clear()
        shared.opts.data_labels.update(saved_data_labels)

    checks["cold-boot ui_tab_order and hidden_tabs populate choices before render and sync late mutations"] = (
        empty_before_refresh and initial_props_ok and late_sync_ok
    )

    # _CachedIndexHTMLMiddleware preserves origin headers, honors Cache-Control/Pragma/Vary, and deduplicates Vary: Accept-Encoding
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse
    from fastapi.testclient import TestClient

    saved_demo_for_cache = shared.demo
    initialize_util._INDEX_HTML_CACHE.clear()
    try:
        # (a) Cache-Control: no-store + Content-Language: es-CL + Vary: Accept-Language -> never cached, headers preserved
        shared.demo = types.SimpleNamespace(config={"id": 1}, share=False)
        app_nostore = FastAPI()
        nostore_calls = []

        @app_nostore.get("/")
        def _home_nostore():
            nostore_calls.append(1)
            return HTMLResponse(
                "<html>" + str(shared.demo.config["id"]) + ("a" * 2048) + "</html>",
                headers={
                    "Content-Language": "es-CL",
                    "Cache-Control": "no-store",
                    "Vary": "Accept-Language",
                },
            )

        initialize_util.setup_middleware(app_nostore)
        with TestClient(app_nostore) as client_ns:
            r_ns1 = client_ns.get("/", headers={"Accept-Encoding": "identity"})
            r_ns2 = client_ns.get("/", headers={"Accept-Encoding": "identity"})
            r_ns3 = client_ns.get("/", headers={"Accept-Encoding": "gzip"})
        nostore_vary_1 = [t.strip() for t in (r_ns1.headers.get("Vary") or "").split(",") if t.strip()]
        nostore_vary_3 = [t.strip() for t in (r_ns3.headers.get("Vary") or "").split(",") if t.strip()]
        nostore_ok = (
            len(nostore_calls) == 3
            and all(r.status_code == 200 and r.text.startswith("<html>1") for r in (r_ns1, r_ns2, r_ns3))
            and all(r.headers.get("Content-Language") == "es-CL" for r in (r_ns1, r_ns2, r_ns3))
            and all(r.headers.get("Cache-Control") == "no-store" for r in (r_ns1, r_ns2, r_ns3))
            and "Accept-Language" in nostore_vary_1
            and "Accept-Language" in nostore_vary_3
            and r_ns1.headers.get("Content-Encoding") is None
            and r_ns3.headers.get("Content-Encoding") == "gzip"
            and initialize_util._INDEX_HTML_CACHE == {}
        )

        # (b) Cache-Control: private (and query string / Authorization bypasses) -> never cached, headers preserved
        shared.demo = types.SimpleNamespace(config={"id": 10}, share=False)
        app_priv = FastAPI()
        priv_calls = []

        @app_priv.get("/")
        def _home_priv():
            priv_calls.append(1)
            return HTMLResponse(
                "<html>" + ("b" * 2048) + "</html>",
                headers={
                    "Content-Language": "es-CL",
                    "Cache-Control": "private, max-age=60",
                    "X-Frame-Options": "SAMEORIGIN",
                },
            )

        initialize_util.setup_middleware(app_priv)
        with TestClient(app_priv) as client_priv:
            rp1 = client_priv.get("/", headers={"Accept-Encoding": "identity"})
            rp2 = client_priv.get("/", headers={"Accept-Encoding": "gzip"})
        private_ok = (
            len(priv_calls) == 2
            and all(
                r.headers.get("Content-Language") == "es-CL"
                and r.headers.get("Cache-Control") == "private, max-age=60"
                and r.headers.get("X-Frame-Options") == "SAMEORIGIN"
                for r in (rp1, rp2)
            )
            and initialize_util._INDEX_HTML_CACHE == {}
        )

        # (c) Cacheable 200 text/html (>1 KB) with Content-Language: es-CL and Vary: Host, Accept-Encoding
        cfg_v1 = {"id": 1}
        cfg_v2 = {"id": 2}
        shared.demo = types.SimpleNamespace(config=cfg_v1, share=False)
        app_cache = FastAPI()
        cache_calls = []

        @app_cache.get("/")
        def _home_cache():
            cache_calls.append(1)
            return HTMLResponse(
                "<html>" + str(shared.demo.config["id"]) + ("c" * 2048) + "</html>",
                headers={
                    "Content-Language": "es-CL",
                    "Vary": "Host, Accept-Encoding",
                },
            )

        initialize_util.setup_middleware(app_cache)
        with TestClient(app_cache) as client_c:
            rc_miss_id = client_c.get("/", headers={"Accept-Encoding": "identity"})
            calls_after_miss = len(cache_calls)
            rc_hit_id = client_c.get("/", headers={"Accept-Encoding": "identity"})
            rc_hit_gz = client_c.get("/", headers={"Accept-Encoding": "gzip"})
            calls_after_hits = len(cache_calls)
            # Query string and Authorization header must bypass cache without corrupting it
            rc_qs = client_c.get("/?__theme=light", headers={"Accept-Encoding": "identity"})
            rc_auth = client_c.get("/", headers={"Accept-Encoding": "identity", "Authorization": "Bearer tok"})
            calls_after_bypass = len(cache_calls)
            # Config change must invalidate cleanly
            shared.demo.config = cfg_v2
            rc_inval_id = client_c.get("/", headers={"Accept-Encoding": "identity"})
            rc_inval_gz = client_c.get("/", headers={"Accept-Encoding": "gzip"})
            calls_after_inval = len(cache_calls)

        def _check_cached_vary(resp):
            tokens = [t.strip() for t in (resp.headers.get("Vary") or "").split(",") if t.strip()]
            lower_tokens = [t.lower() for t in tokens]
            return (
                tokens[:2] == ["Host", "Accept-Encoding"]
                and lower_tokens.count("accept-encoding") == 1
                and lower_tokens.count("host") == 1
            )

        # Also inspect stored cached tuple directly to ensure downstream MutableHeaders never mutated it
        cached_entries = list(initialize_util._INDEX_HTML_CACHE.values())
        tuple_immutable_ok = bool(cached_entries) and all(
            isinstance(entry[1], tuple)
            and isinstance(entry[3], tuple)
            and dict(entry[1]).get(b"vary") == b"Host, Accept-Encoding"
            and dict(entry[3]).get(b"vary") == b"Host, Accept-Encoding"
            for entry in cached_entries
        )
        cacheable_ok = (
            calls_after_miss == 1
            and calls_after_hits == 1
            and calls_after_bypass == 3
            and calls_after_inval == 4
            and all(
                r.status_code == 200 and r.headers.get("Content-Language") == "es-CL" and _check_cached_vary(r)
                for r in (rc_miss_id, rc_hit_id, rc_hit_gz, rc_qs, rc_auth, rc_inval_id, rc_inval_gz)
            )
            and rc_miss_id.text.startswith("<html>1")
            and rc_hit_id.text == rc_miss_id.text
            and rc_hit_gz.text == rc_miss_id.text
            and rc_hit_id.headers.get("Content-Encoding") is None
            and rc_hit_gz.headers.get("Content-Encoding") == "gzip"
            and rc_inval_id.text.startswith("<html>2")
            and rc_inval_gz.text == rc_inval_id.text
            and rc_inval_gz.headers.get("Content-Encoding") == "gzip"
            and tuple_immutable_ok
        )
    finally:
        initialize_util._INDEX_HTML_CACHE.clear()
        shared.demo = saved_demo_for_cache

    checks["_CachedIndexHTMLMiddleware honors Cache-Control/Vary, preserves origin headers, deduplicates Vary, and invalidates on config change"] = (
        nostore_ok and private_ok and cacheable_ok
    )

    # Per-session UiSettings sync: >80-option deferred choices hydrate without value= and preserve unsaved drafts across sessions
    from gradio import helpers as gr_helpers

    saved_data_labels_sess = dict(shared.opts.data_labels)
    saved_opts_data_sess = dict(shared.opts.data)
    saved_settings_comps_sess = getattr(shared, "settings_components", None)
    try:
        choices_80 = [f"v{i:02d}" for i in range(80)]
        choices_81 = [f"v{i:02d}" for i in range(81)]
        shared.opts.data_labels["_test_quick_opt"] = options_mod.OptionInfo("q0", "Quick opt", gr.Dropdown, lambda: {"choices": ["q0", "q1"]}, section=("ui", "UI"))
        shared.opts.data_labels["_test_opt80"] = options_mod.OptionInfo("v00", "List 80", gr.Dropdown, lambda: {"choices": list(choices_80)}, section=("ui", "UI"))
        shared.opts.data_labels["_test_opt81"] = options_mod.OptionInfo("v00", "List 81", gr.Dropdown, lambda: {"choices": list(choices_81)}, section=("ui", "UI"))
        shared.opts.data.update({"_test_quick_opt": "q0", "_test_opt80": "v00", "_test_opt81": "v00", "hidden_tabs": []})

        sess_ui = ui_settings.UiSettings()
        sess_ui.component_dict = {}
        sess_ui.component_snapshots = {}
        sess_ui.quicksettings_names = {"_test_quick_opt": 0}
        sess_ui.quicksettings_list = [(0, "_test_quick_opt", shared.opts.data_labels["_test_quick_opt"])]

        with tempfile.NamedTemporaryFile("w+", suffix=".json") as tmp_cfg_file, \
             mock.patch.object(shared, "config_filename", tmp_cfg_file.name):
            tmp_cfg_file.write("{}")
            tmp_cfg_file.flush()

            with gr.Blocks() as sess_demo:
                sess_ui.dummy_component = gr.Label(visible=False)
                sess_ui.add_quicksettings()
                with gr.Tabs():
                    with gr.TabItem("txt2media", id="txt2img"):
                        gr.Textbox(value="prompt")
                    with gr.TabItem("Settings", id="settings") as sess_tab:
                        sess_ui.settings_tab = sess_tab
                        sess_ui.submit = gr.Button("Apply settings")
                        sess_ui.result = gr.HTML()
                        for k in ("_test_opt80", "_test_opt81"):
                            c = ui_settings.create_setting_component(k)
                            sess_ui.component_dict[k] = c
                            sess_ui.component_snapshots[k] = getattr(c, "_initial_setting_snapshot", None)
                sess_ui.components = [
                    sess_ui.component_dict.get(k, sess_ui.dummy_component)
                    for k in shared.opts.data_labels.keys()
                ]
                sess_ui.add_functionality(sess_demo)

            sess_cfg = sess_demo.get_config_file()
            sess_props = {
                c.get("props", {}).get("elem_id"): c.get("props", {})
                for c in sess_cfg["components"]
            }
            deferred_html_ok = (
                len(sess_props["setting__test_opt80"]["choices"]) == 80
                and len(sess_props["setting__test_opt81"]["choices"]) == 1
            )

            load_dep_s = next(d for d in sess_cfg["dependencies"] if any(t[1] == "load" for t in d.get("targets", [])))
            sel_dep_s = next(d for d in sess_cfg["dependencies"] if [sess_tab._id, "select"] in [list(t) for t in d.get("targets", [])])
            sub_dep_s = next(d for d in sess_cfg["dependencies"] if [sess_ui.submit._id, "click"] in [list(t) for t in d.get("targets", [])])

            load_fn_s = sess_demo.fns[load_dep_s["id"]].fn
            sel_fn_s = sess_demo.fns[sel_dep_s["id"]].fn
            sub_fn_s = sess_demo.fns[sub_dep_s["id"]].fn

            idx_80 = sel_dep_s["outputs"].index(sess_ui.component_dict["_test_opt80"]._id)
            idx_81 = sel_dep_s["outputs"].index(sess_ui.component_dict["_test_opt81"]._id)

            def _make_submit_inputs(val80, val81):
                mapping = {"_test_opt80": val80, "_test_opt81": val81}
                return [mapping.get(k) for k in shared.opts.data_labels.keys()]

            req_a = gr.Request(session_hash="session_a")
            req_b = gr.Request(session_hash="session_b")

            # Verify Gradio special_args injects gr.Request for load, select, and submit
            sub_inputs_v03 = _make_submit_inputs("v03", "v03")
            inj_load, *_ = gr_helpers.special_args(load_fn_s, inputs=[], request=req_a)
            inj_sel, *_ = gr_helpers.special_args(sel_fn_s, inputs=[], request=req_a)
            inj_sub, *_ = gr_helpers.special_args(sub_fn_s, inputs=list(sub_inputs_v03), request=req_a)
            special_args_ok = (
                inj_load == [req_a]
                and inj_sel == [req_a]
                and inj_sub == [req_a, *sub_inputs_v03]
            )

            # Session A 1st Settings entry: _test_opt80 skipped, _test_opt81 hydrates 81 choices WITHOUT value=
            out_a1 = sel_fn_s(*inj_sel)
            hydrate_a1_ok = (
                out_a1[idx_80] == gr.skip()
                and isinstance(out_a1[idx_81], dict)
                and out_a1[idx_81].get("__type__") == "update"
                and out_a1[idx_81].get("choices") == choices_81
                and "value" not in out_a1[idx_81]
            )

            # Session A 2nd Settings entry (after unsaved client draft): both skipped -> draft preserved
            out_a2 = sel_fn_s(req_a)
            draft_before_save_ok = out_a2[idx_80] == gr.skip() and out_a2[idx_81] == gr.skip()

            # Session A saves v03 via Apply settings, then starts new unsaved draft v05 -> next select still skips!
            sub_fn_s(*inj_sub)
            out_a3 = sel_fn_s(req_a)
            draft_after_save_ok = (
                shared.opts.data["_test_opt81"] == "v03"
                and out_a3[idx_80] == gr.skip()
                and out_a3[idx_81] == gr.skip()
            )

            # Session B 1st Settings entry: receives BOTH saved value='v03' AND full 81 choices
            out_b1 = sel_fn_s(req_b)
            sess_b_sync_ok = (
                isinstance(out_b1[idx_81], dict)
                and out_b1[idx_81].get("value") == "v03"
                and out_b1[idx_81].get("choices") == choices_81
            )

            # Session B resets _test_opt80 & _test_opt81 back to initial 'v00' and clicks Apply settings
            sub_fn_s(req_b, *_make_submit_inputs("v00", "v00"))
            out_b2 = sel_fn_s(req_b)
            # Session A re-enters Settings -> MUST receive value='v00' even though 'v00' equals initial HTML value!
            out_a4 = sel_fn_s(req_a)
            out_a5 = sel_fn_s(req_a)
            revert_to_initial_ok = (
                shared.opts.data["_test_opt81"] == "v00"
                and out_b2[idx_81] == gr.skip()
                and isinstance(out_a4[idx_80], dict)
                and out_a4[idx_80].get("value") == "v00"
                and isinstance(out_a4[idx_81], dict)
                and out_a4[idx_81].get("value") == "v00"
                and out_a5[idx_80] == gr.skip()
                and out_a5[idx_81] == gr.skip()
            )
    finally:
        shared.opts.data_labels.clear()
        shared.opts.data_labels.update(saved_data_labels_sess)
        shared.opts.data.clear()
        shared.opts.data.update(saved_opts_data_sess)
        shared.settings_components = saved_settings_comps_sess

    checks["UiSettings hydrates >80 lazy choices without overwriting drafts and tracks dirty values per session"] = (
        deferred_html_ok
        and special_args_ok
        and hydrate_a1_ok
        and draft_before_save_ok
        and draft_after_save_ok
        and sess_b_sync_ok
        and revert_to_initial_ok
    )

    # Gallery infotext sync: update_generation_info handles 0..N and resets to infotexts[0] when preview closes (-1)
    from modules import ui_common
    gen_payload = json.dumps({
        "infotexts": [
            "__animal__\nSeed: 100",
            "cat\nSeed: 100",
            "dog\nSeed: 101",
        ]
    })
    checks["ui_common.update_generation_info returns infotexts[0..2] and resets to infotexts[0] when preview closes (img_index == -1)"] = (
        ui_common.update_generation_info(gen_payload, "<p>old</p>", 0)[0] == ui_common.plaintext_to_html("__animal__\nSeed: 100")
        and ui_common.update_generation_info(gen_payload, "<p>old</p>", 1)[0] == ui_common.plaintext_to_html("cat\nSeed: 100")
        and ui_common.update_generation_info(gen_payload, "<p>old</p>", 2)[0] == ui_common.plaintext_to_html("dog\nSeed: 101")
        and ui_common.update_generation_info(gen_payload, "<p>old</p>", -1)[0] == ui_common.plaintext_to_html("__animal__\nSeed: 100")
        and ui_common.update_generation_info(gen_payload, "<p>old</p>", 3)[0] == "<p>old</p>"
        and ui_common.update_generation_info(gen_payload, "<p>old</p>", -2)[0] == "<p>old</p>"
    )

    # A second thumbnail click must not be discarded while the previous
    # gallery infotext request is still in flight.
    with mock.patch("modules.scripts.scripts_txt2img", paste_field_names=[]), gr.Blocks() as gallery_demo:
        ui_common.create_output_panel("txt2img", "", send_to=False)
    updates = [fn for fn in gallery_demo.fns.values() if fn.fn is ui_common.update_generation_info]
    checks["gallery infotext queues the last selection during an update"] = (
        len(updates) == 1 and updates[0].trigger_mode == "always_last"
    )

    # Grid main_infotext in processing.process_images_inner with n_iter=2, batch_size=1, enable_hr=True, wildcard main_prompt
    import contextlib
    import io
    import torch
    from modules import extra_networks, images, processing, shared_items
    from modules.processing_scripts.comments import ScriptStripComments
    from modules_forge import sampling_link, torch_compile

    class _GridScriptRunner:
        def __init__(self, scripts_list):
            self.alwayson_scripts = scripts_list
            self.scripts = scripts_list

        def process(self, p):
            for s in self.alwayson_scripts:
                s.process(p)

        def __getattr__(self, name):
            return lambda *a, **kw: None

    class _WildcardScript:
        def process(self, p):
            p.all_prompts = ["expanded_cat", "expanded_dog"]
            if getattr(p, "enable_hr", False):
                p.all_hr_prompts = ["expanded_cat", "expanded_dog"]

    def _run_grid_case(save_comments):
        dummy_sd = types.SimpleNamespace(
            sd_checkpoint_info=types.SimpleNamespace(name_for_extra="dummy", title="dummy", model_name="dummy", shorthash="0000000000"),
            sd_model_hash="0000000000",
            is_sdxl=False,
            is_sd3=False,
            is_sd2=False,
            is_sd1=True,
            forge_objects=types.SimpleNamespace(),
            forge_objects_original=types.SimpleNamespace(shallow_copy=lambda: types.SimpleNamespace()),
            forge_objects_after_applying_lora=types.SimpleNamespace(shallow_copy=lambda: types.SimpleNamespace()),
            fix_dimensions=lambda w, h: (w, h),
        )
        p_grid = processing.StableDiffusionProcessingTxt2Img(
            sd_model=dummy_sd,
            prompt="__animal__ # tpl note",
            negative_prompt="bad # neg note",
            seed=100,
            subseed=200,
            n_iter=2,
            batch_size=1,
            steps=1,
            width=64,
            height=64,
            enable_hr=True,
            hr_scale=2.0,
            hr_upscaler="Latent",
            denoising_strength=0.5,
            do_not_save_samples=True,
            do_not_save_grid=False,
        )
        p_grid.scripts = _GridScriptRunner([ScriptStripComments(), _WildcardScript()])
        p_grid.sample = lambda **kw: torch.zeros((len(kw["prompts"]), 4, 8, 8), dtype=torch.float32)
        p_grid.setup_conds = lambda: None
        saved_grid_infos = []

        def _capture_save(image, path, basename, seed=None, prompt=None, extension="png", info=None, **kw):
            if kw.get("grid"):
                saved_grid_infos.append(info)

        with mock.patch.object(
            shared.opts,
            "data",
            {
                **shared.opts.data,
                "enable_prompt_comments_def": save_comments,
                "return_grid": True,
                "grid_save": True,
                "grid_only_if_multiple": True,
                "save_images_before_face_restoration": False,
                "live_previews_enable": False,
            },
        ), \
                mock.patch.object(sd_models.model_data, "sd_model", dummy_sd), \
                mock.patch.object(sd_models, "reload_model_weights", lambda *a, **kw: dummy_sd), \
                mock.patch.object(torch_compile, "reconcile", lambda *a, **kw: None), \
                mock.patch.object(torch_compile, "new_batch", lambda *a, **kw: None), \
                mock.patch.object(extra_networks, "activate", lambda *a, **kw: None), \
                mock.patch.object(processing, "apply_circular_forge", lambda *a, **kw: None), \
                mock.patch.object(processing, "decode_latent_batch", lambda m, s, **kw: [torch.zeros((3, 64, 64)) for _ in range(s.shape[0])]), \
                mock.patch.object(shared_items, "get_sd_vae_model_name", lambda: None, create=True), \
                mock.patch.object(sampling_link, "generation", lambda *a, **kw: contextlib.nullcontext()), \
                mock.patch.object(images, "save_image", _capture_save):
            with contextlib.redirect_stdout(io.StringIO()):
                res_grid = processing.process_images_inner(p_grid)
        return res_grid, saved_grid_infos

    res_g_off, saved_g_off = _run_grid_case(False)
    res_g_on, saved_g_on = _run_grid_case(True)
    checks["Grid main_infotext uses main_prompt and all_seeds[0] for n_iter=2 without leaking iteration 2 or spurious Hires prompt"] = (
        len(res_g_off.infotexts) == 3
        and res_g_off.infotexts[0].startswith("__animal__")
        and "# tpl note" not in res_g_off.infotexts[0]
        and "expanded_cat" not in res_g_off.infotexts[0]
        and "expanded_dog" not in res_g_off.infotexts[0]
        and "Seed: 100" in res_g_off.infotexts[0]
        and "Seed: 101" not in res_g_off.infotexts[0]
        and "Hires prompt" not in res_g_off.infotexts[0]
        and "Hires negative prompt" not in res_g_off.infotexts[0]
        and saved_g_off == [res_g_off.infotexts[0]]
        and res_g_off.infotexts[1].startswith("expanded_cat\n")
        and "Seed: 100" in res_g_off.infotexts[1]
        and res_g_off.infotexts[2].startswith("expanded_dog\n")
        and "Seed: 101" in res_g_off.infotexts[2]
        and len(res_g_on.infotexts) == 3
        and res_g_on.infotexts[0].startswith("__animal__ # tpl note\n")
        and "Negative prompt: bad # neg note\n" in res_g_on.infotexts[0]
        and "Seed: 100" in res_g_on.infotexts[0]
        and "Hires prompt" not in res_g_on.infotexts[0]
        and "Hires negative prompt" not in res_g_on.infotexts[0]
        and saved_g_on == [res_g_on.infotexts[0]]
    )

    checks["sd_forge_controlnet style.css avoids negative margins on controlnet_control_type_filter_group and hides legend"] = (
        _check_controlnet_filter_group_css()
    )

    return checks


def _check_controlnet_filter_group_css():
    css_path = os.path.join(ROOT, "extensions-builtin", "sd_forge_controlnet", "style.css")
    with open(css_path, "r", encoding="utf-8") as f:
        css_src = re.sub(r"/\*.*?\*/", "", f.read(), flags=re.DOTALL)

    found_wrap = False
    found_label = False
    found_legend_hidden = False
    for match in re.finditer(r"([^{}]+)\{([^{}]*)\}", css_src):
        selectors = [re.sub(r"\s+", " ", s.strip()) for s in match.group(1).split(",")]
        body = match.group(2)
        if ".controlnet_control_type_filter_group > .wrap" in selectors:
            found_wrap = True
            if re.search(r"margin-top\s*:\s*-", body, re.IGNORECASE):
                return False
        if ".controlnet_control_type_filter_group label" in selectors:
            found_label = True
            if re.search(r"margin-left\s*:\s*-", body, re.IGNORECASE):
                return False
        if ".controlnet_control_type_filter_group > legend" in selectors and re.search(r"display\s*:\s*none\b", body, re.IGNORECASE):
            found_legend_hidden = True

    return found_wrap and found_label and found_legend_hidden


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        checks = ui_gradio4_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_controlnet_filter_group_css_no_negative_margins():
    assert _check_controlnet_filter_group_css()


def test_ui_gradio4_fixes():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
