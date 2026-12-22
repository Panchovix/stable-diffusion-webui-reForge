import ast
import inspect
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

import gradio as gr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NODE_JS_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

function makeClassList(initial = []) {
    const set = new Set(initial);
    return {
        add(c) { set.add(c); },
        remove(c) { set.delete(c); },
        contains(c) { return set.has(c); },
        toggle(c, force) {
            const next = force === undefined ? !set.has(c) : Boolean(force);
            if (next) set.add(c); else set.delete(c);
            return next;
        },
        toArray() { return Array.from(set); },
    };
}

async function runUiJsLatencyChecks(uiJsPath) {
    const code = fs.readFileSync(uiJsPath, "utf8");
    const timers = new Map();
    let nextTimerId = 1;
    const elements = {};
    let progressFinishCb = null;

    const appEl = {
        getElementById: (id) => elements[id] || null,
        querySelector: () => null,
        querySelectorAll: () => [],
    };

    const ctx = {
        window: {},
        gradioApp: () => appEl,
        onUiLoaded: () => {},
        onUiUpdate: () => {},
        onAfterUiUpdate: () => {},
        onUiTabChange: () => {},
        onOptionsChanged: () => {},
        onElementMounted: () => {},
        opts: {},
        localGet: () => null,
        localSet: () => {},
        localRemove: () => {},
        requestProgress: (_id, _gc, _g, onDone) => { progressFinishCb = onDone; },
        randomId: () => "task(test123)",
        setTimeout: (fn, ms) => {
            const id = nextTimerId++;
            timers.set(id, { fn, ms });
            return id;
        },
        clearTimeout: (id) => {
            timers.delete(id);
        },
    };

    vm.runInNewContext(code, ctx);

    // 1. Null-safe when interrupt/skip buttons are not yet mounted
    ctx.markTabSubmitPending("txt2img", 50);
    assert.strictEqual(ctx.isTabGenerating("txt2img"), true);
    ctx.clearTabSubmitPending("txt2img");
    assert.strictEqual(ctx.isTabGenerating("txt2img"), false);

    // 2. Immediate grey Interrupt/Skip overlay on Generate click capture
    elements["txt2img_interrupt"] = { style: { display: "none" } };
    elements["txt2img_skip"] = { style: { display: "none" } };
    elements["txt2img_interrupting"] = { style: { display: "none" } };

    ctx.markTabSubmitPending("txt2img", 120);
    assert.strictEqual(elements["txt2img_interrupt"].style.display, "block", "Interrupt must display immediately on click capture");
    assert.strictEqual(elements["txt2img_skip"].style.display, "block", "Skip must display immediately on click capture");
    assert.strictEqual(elements["txt2img_interrupting"].style.display, "none");
    assert.strictEqual(ctx.isTabGenerating("txt2img"), true);
    assert.strictEqual(timers.size, 1, "Fallback pending timeout must be scheduled");

    // 3. Fallback timeout restores Generate button if pre-submit handler aborts before submit_tab
    const [pendingTimerId, pendingTimer] = Array.from(timers.entries())[0];
    assert.strictEqual(pendingTimer.ms, 120);
    timers.delete(pendingTimerId);
    pendingTimer.fn();

    assert.strictEqual(ctx.isTabGenerating("txt2img"), false, "Tab must not remain marked generating after idle pending timeout");
    assert.strictEqual(elements["txt2img_interrupt"].style.display, "none", "Interrupt must hide if submit_tab never fired");
    assert.strictEqual(elements["txt2img_skip"].style.display, "none", "Skip must hide if submit_tab never fired");

    // 4. Normal flow: markTabSubmitPending -> submit() -> task completion
    ctx.markTabSubmitPending("txt2img", 15000);
    assert.strictEqual(elements["txt2img_interrupt"].style.display, "block");
    assert.strictEqual(timers.size, 1);

    const submitArgs = ctx.submit("placeholder_id", "1girl", "bad quality");
    assert.strictEqual(submitArgs[0], "task(test123)");
    assert.strictEqual(timers.size, 0, "submit_tab must clear pending fallback timer");
    assert.strictEqual(elements["txt2img_interrupt"].style.display, "block");
    assert.strictEqual(ctx.isTabGenerating("txt2img"), true);

    assert.strictEqual(typeof progressFinishCb, "function");
    progressFinishCb();
    assert.strictEqual(ctx.isTabGenerating("txt2img"), false);
    assert.strictEqual(elements["txt2img_interrupt"].style.display, "none");
    assert.strictEqual(elements["txt2img_skip"].style.display, "none");
}

async function runSettingsHintsAndSearchChecks(hintsJsPath, settingsJsPath) {
    const hintsCode = fs.readFileSync(hintsJsPath, "utf8");
    const settingsCode = fs.readFileSync(settingsJsPath, "utf8");

    // First verify ensureSettingsCommentsLoaded queueing & failure-retry behavior
    let pendingRequests = [];
    const sharedWindow = {
        opts: { some_setting: true },
        localization: {
            "Localized precision": "Precisión localizada",
        },
    };

    const mountedPanels = new Map();
    const clickLog = [];
    const mountLifecycleEvents = [];

    let currentSelectedPanelId = "settings_saving-paths";

    const tabSpecs = [
        {
            panelId: "settings_saving-paths",
            compId: 10,
            items: [
                { compId: 11, elemId: "setting_samples_save", label: "Save all generated images", info: "writes PNG files" },
            ],
        },
        {
            panelId: "settings_optimizations",
            compId: 20,
            items: [
                { compId: 21, elemId: "setting_attention_kernel", label: "Cross attention optimization", info: "select kernel" },
                { compId: 22, elemId: "setting_sdp_no_mem", label: "Disable mem-efficient SDP", info: "deterministic" },
            ],
        },
        {
            panelId: "settings_callbacks",
            compId: 30,
            items: [
                { compId: 31, elemId: "setting_post_sample_cb", label: "Post sample callback order", info: "" },
            ],
        },
        {
            panelId: "settings_localized",
            compId: 40,
            items: [
                { compId: 41, elemId: "setting_loc_opt", label: "Localized precision", info: "" },
            ],
        },
        {
            panelId: "settings_unrelated",
            compId: 50,
            items: [
                { compId: 51, elemId: "setting_jpeg_quality", label: "JPEG quality", info: "1-100" },
            ],
        },
        {
            panelId: "settings_tab_licenses",
            compId: 60,
            items: [
                { compId: 61, elemId: "licenses", label: "Third-party attention licenses", info: "huge 7867px table" },
            ],
        },
        {
            panelId: "settings_tab_defaults",
            compId: 70,
            items: [
                { compId: 71, elemId: "defaults_info", label: "Defaults attention preview", info: "" },
            ],
        },
    ];

    // Build window.gradio_config matching Gradio 6 structure
    const components = [];
    const tabLayoutChildren = [];
    for (const spec of tabSpecs) {
        components.push({
            id: spec.compId,
            type: "tabitem",
            props: { elem_id: spec.panelId, label: spec.panelId },
        });
        const colChildren = [];
        for (const item of spec.items) {
            components.push({
                id: item.compId,
                type: "dropdown",
                props: {
                    elem_id: item.elemId,
                    label: item.label,
                    info: item.info,
                    choices: item.choices || [],
                    value: item.value || "",
                },
            });
            colChildren.push({ id: item.compId, children: [] });
        }
        tabLayoutChildren.push({ id: spec.compId, children: colChildren });
    }
    sharedWindow.gradio_config = {
        components,
        layout: { id: 1, children: tabLayoutChildren },
    };

    const settingsClassList = makeClassList();
    let settingsHeightLockedAtRemove = null;
    const origRemove = settingsClassList.remove.bind(settingsClassList);
    settingsClassList.remove = function(cls) {
        if (cls === "settings-mounting") {
            const panelDisplaysAtUnlock = {};
            for (const [pid, panel] of mountedPanels.entries()) {
                panelDisplaysAtUnlock[pid] = panel.style.display;
            }
            mountLifecycleEvents.push({
                event: "unlock_mounting",
                minHeightBeforeClear: settingsEl.style.minHeight,
                panelDisplaysAtUnlock,
            });
            settingsHeightLockedAtRemove = settingsEl.style.minHeight;
        }
        return origRemove(cls);
    };

    const settingsEl = {
        id: "settings",
        style: { minHeight: "" },
        classList: settingsClassList,
        getBoundingClientRect: () => ({ height: 1819 }),
        querySelectorAll: (sel) => appEl.querySelectorAll(sel),
    };

    function createDomPanel(spec) {
        const itemElems = spec.items.map((item) => {
            const span = {
                textContent: item.label,
                nextSibling: null,
                parentElement: null,
            };
            const extraTexts = [item.info || ""];
            const parent = {
                insertBefore(node) {
                    if (node && node.innerHTML) {
                        extraTexts.push(String(node.innerHTML).replace(/<[^>]*>/g, ""));
                    } else if (node && node.textContent) {
                        extraTexts.push(node.textContent);
                    }
                },
            };
            span.parentElement = parent;
            const labelText = sharedWindow.localization[item.label] || item.label;
            return {
                id: item.elemId,
                nodeType: 1,
                style: { display: "" },
                classList: makeClassList(["gradio-dropdown"]),
                get textContent() {
                    return [labelText, ...extraTexts].join(" ").trim();
                },
                querySelector(sel) {
                    if (sel.includes("block-info") || sel.includes("label span")) {
                        return span;
                    }
                    return null;
                },
            };
        });

        const panel = {
            id: spec.panelId,
            style: { display: "flex" },
            get textContent() {
                return itemElems.map((e) => e.textContent).join(" ");
            },
            querySelectorAll(sel) {
                if (sel === "div[id^=column_settings_] > *") return itemElems;
                if (sel === "[id^=setting_]") return itemElems.filter((e) => e.id.startsWith("setting_"));
                return [];
            },
            _items: itemElems,
        };
        return panel;
    }

    // Initially only the first Settings tab is mounted
    mountedPanels.set("settings_saving-paths", createDomPanel(tabSpecs[0]));

    const tabButtons = tabSpecs.map((spec) => {
        const btnListeners = [];
        const btn = {
            id: spec.panelId + "-button",
            textContent: spec.panelId,
            parentElement: { insertBefore() {} },
            classList: {
                contains: (c) => c === "selected" && currentSelectedPanelId === spec.panelId,
            },
            getAttribute: (attr) => (attr === "aria-selected" ? (currentSelectedPanelId === spec.panelId ? "true" : "false") : null),
            addEventListener: (ev, fn) => {
                if (ev === "click") btnListeners.push(fn);
            },
            click: () => {
                clickLog.push({
                    panelId: spec.panelId,
                    mountingClassActive: settingsEl.classList.contains("settings-mounting"),
                    minHeight: settingsEl.style.minHeight,
                });
                currentSelectedPanelId = spec.panelId;
                if (!mountedPanels.has(spec.panelId)) {
                    mountedPanels.set(spec.panelId, createDomPanel(spec));
                }
                for (const [pid, p] of mountedPanels.entries()) {
                    p.style.display = pid === spec.panelId ? "flex" : "none";
                }
                for (const fn of btnListeners) fn();
            },
        };
        return btn;
    });

    const searchBoxEl = { id: "settings_search", style: {} };
    const searchInputEl = { value: "", addEventListener() {} };
    let showAllClickHandler = null;
    const showAllBtnEl = {
        id: "settings_show_all_pages",
        addEventListener(ev, fn) {
            if (ev === "click") showAllClickHandler = fn;
        },
    };
    const showOnePageBtnEl = { id: "settings_show_one_page", click() {} };
    const tabListEl = {
        firstChild: tabButtons[0],
        insertBefore() {},
        appendChild() {},
    };

    let registeredSearchHandler = null;

    const appEl = {
        getElementById(id) {
            if (id === "settings") return settingsEl;
            if (id === "settings_show_all_pages") return showAllBtnEl;
            if (mountedPanels.has(id)) return mountedPanels.get(id);
            for (const p of mountedPanels.values()) {
                for (const item of p._items) {
                    if (item.id === id) return item;
                }
            }
            return null;
        },
        querySelector(sel) {
            if (sel === "#settings") return settingsEl;
            if (sel === "#settings_search") return searchBoxEl;
            if (sel === "#settings_search input") return searchInputEl;
            if (sel === "#settings_show_one_page") return showOnePageBtnEl;
            if (sel.includes("[role=tablist]")) return tabListEl;
            return null;
        },
        querySelectorAll(sel) {
            if (sel.includes("button:not(#settings_show_all_pages)")) {
                return tabButtons;
            }
            if (sel === "#settings > div[id^=settings_]") {
                return Array.from(mountedPanels.values());
            }
            if (sel === "#settings > div[id^=settings_] div[id^=column_settings_] > *") {
                const allItems = [];
                for (const p of mountedPanels.values()) {
                    allItems.push(...p._items);
                }
                return allItems;
            }
            if (sel === "[id^=setting_]") {
                const allSettingItems = [];
                for (const p of mountedPanels.values()) {
                    for (const it of p._items) {
                        if (it.id.startsWith("setting_")) allSettingItems.push(it);
                    }
                }
                return allSettingItems;
            }
            return [];
        },
    };

    const ctx = {
        window: sharedWindow,
        opts: sharedWindow.opts,
        localization: sharedWindow.localization,
        gradio_config: sharedWindow.gradio_config,
        document: {
            createElement: (tag) => ({ tagName: tag, className: "", innerHTML: "", textContent: "" }),
            createTextNode: (txt) => ({ textContent: txt }),
            addEventListener: () => {},
        },
        gradioApp: () => appEl,
        requestGet: (url, params, onSuccess, onError) => {
            pendingRequests.push({ url, params, onSuccess, onError });
        },
        onEdit: (editId, _elem, _ms, fn) => {
            if (editId === "settingsSearch") registeredSearchHandler = fn;
        },
        onUiLoaded: () => {},
        onOptionsChanged: () => {},
        onElementMounted: () => {},
        onAfterUiUpdate: () => {},
        requestAnimationFrame: (fn) => setTimeout(fn, 0),
        setTimeout,
        clearTimeout,
        console,
    };

    vm.runInNewContext(hintsCode, ctx);
    vm.runInNewContext(settingsCode, ctx);

    // Verify ensureSettingsCommentsLoaded queues concurrent callbacks & retries on error
    const callbackOrder = [];
    assert.strictEqual(ctx.ensureSettingsCommentsLoaded(() => callbackOrder.push("fail1")), false);
    assert.strictEqual(ctx.ensureSettingsCommentsLoaded(() => callbackOrder.push("fail2")), false);
    assert.strictEqual(pendingRequests.length, 1, "In-flight settings-comments request must be deduplicated");
    pendingRequests.shift().onError();
    assert.deepStrictEqual(callbackOrder, [], "Failed request must clear queued callbacks without firing");

    // Retry after failure: queue two concurrent callbacks and resolve
    assert.strictEqual(ctx.ensureSettingsCommentsLoaded(() => callbackOrder.push("cb1")), false);
    assert.strictEqual(ctx.ensureSettingsCommentsLoaded(() => callbackOrder.push("cb2")), false);
    assert.strictEqual(pendingRequests.length, 1, "Must retry settings-comments after previous failure");

    // Initialize settings search while comments request is still in-flight!
    ctx.setupSettingsSearch();
    assert.strictEqual(typeof registeredSearchHandler, "function");

    searchInputEl.value = "attention";
    const firstSearchPromise = registeredSearchHandler();
    await firstSearchPromise;

    // Before comments arrive, only settings_optimizations matched "attention" (excluded tabs skipped!)
    assert.strictEqual(mountedPanels.has("settings_optimizations"), true, "Matching tab from gradio_config must mount");
    assert.strictEqual(mountedPanels.has("settings_unrelated"), false, "Non-matching tab must NOT mount");
    assert.strictEqual(mountedPanels.has("settings_tab_licenses"), false, "Excluded Licenses tab must NEVER mount");
    assert.strictEqual(mountedPanels.has("settings_tab_defaults"), false, "Excluded Defaults tab must NEVER mount");

    // Now deliver ./internal/settings-comments with an HTML-tagged comment on post_sample_cb
    pendingRequests.shift().onSuccess({
        _comments_before: {},
        _comments_after: {
            post_sample_cb: "<span class='info'>runs after <b>Attention</b> hook</span>",
        },
    });
    assert.deepStrictEqual(callbackOrder, ["cb1", "cb2"], "All queued ensureSettingsCommentsLoaded callbacks must run");

    // Wait for async re-triggered search to mount settings_callbacks
    await new Promise((r) => setTimeout(r, 30));

    assert.strictEqual(mountedPanels.has("settings_callbacks"), true, "Async comments arrival must re-trigger search and mount HTML-stripped comment match");
    assert.strictEqual(mountedPanels.has("settings_unrelated"), false, "Non-matching tab still must NOT mount");
    assert.strictEqual(mountedPanels.has("settings_tab_licenses"), false, "Excluded Licenses tab still must NOT mount");
    assert.strictEqual(mountedPanels.has("settings_tab_defaults"), false, "Excluded Defaults tab still must NOT mount");

    // Verify .settings-mounting lock was active on every programmatic tab click and removed only AFTER display styles were applied
    assert.ok(clickLog.length > 0);
    for (const entry of clickLog) {
        assert.strictEqual(entry.mountingClassActive, true, "Every programmatic tab click must happen under #settings.settings-mounting");
        assert.strictEqual(entry.minHeight, "1819px", "#settings minHeight must stay locked during tab mounting");
    }
    assert.ok(mountLifecycleEvents.length >= 2);
    const lastUnlock = mountLifecycleEvents[mountLifecycleEvents.length - 1];
    assert.strictEqual(lastUnlock.minHeightBeforeClear, "1819px");
    assert.strictEqual(lastUnlock.panelDisplaysAtUnlock["settings_saving-paths"], "none", "Non-matching initial panel must already be hidden before .settings-mounting unlocks");
    assert.strictEqual(lastUnlock.panelDisplaysAtUnlock["settings_optimizations"], "block", "Matching panel must already be display:block before .settings-mounting unlocks");
    assert.strictEqual(lastUnlock.panelDisplaysAtUnlock["settings_callbacks"], "block", "Comment-matching panel must already be display:block before .settings-mounting unlocks");

    assert.strictEqual(settingsEl.classList.contains("settings-mounting"), false, ".settings-mounting must be cleaned up");
    assert.strictEqual(settingsEl.style.minHeight, "", "minHeight lock must be cleaned up");
    assert.strictEqual(settingsEl.classList.contains("settings-searching"), true);
    assert.strictEqual(currentSelectedPanelId, "settings_saving-paths", "Originally selected tab button must be restored");

    // Verify item-level filtering inside settings_optimizations
    const optItems = mountedPanels.get("settings_optimizations")._items;
    assert.strictEqual(optItems[0].style.display, "", "Matching item must be visible");
    assert.strictEqual(optItems[1].style.display, "none", "Non-matching sibling item must be hidden");

    // Test localization-indexed search
    searchInputEl.value = "localizada";
    await registeredSearchHandler();
    assert.strictEqual(mountedPanels.has("settings_localized"), true, "Localized translation in search index must mount tab");
    assert.strictEqual(mountedPanels.get("settings_localized").style.display, "block");
    assert.strictEqual(mountedPanels.get("settings_optimizations").style.display, "none");
    assert.strictEqual(mountedPanels.get("settings_unrelated"), undefined);

    // Test clearing search restores single active tab with display: flex
    searchInputEl.value = "";
    await registeredSearchHandler();
    assert.strictEqual(settingsEl.classList.contains("settings-searching"), false);
    assert.strictEqual(mountedPanels.get("settings_saving-paths").style.display, "flex", "Selected tab must restore to display:flex");
    assert.strictEqual(mountedPanels.get("settings_optimizations").style.display, "none", "Other mounted tabs must hide when search clears");
    assert.strictEqual(mountedPanels.get("settings_callbacks").style.display, "none");
    assert.strictEqual(mountedPanels.get("settings_localized").style.display, "none");
    assert.strictEqual(optItems[1].style.display, "", "All item inline display filters must reset on clear");

    // Test Show all pages mounts remaining non-excluded tabs while still skipping excluded tabs
    assert.strictEqual(typeof showAllClickHandler, "function");
    await showAllClickHandler();
    assert.strictEqual(mountedPanels.has("settings_unrelated"), true, "Show all pages must mount remaining non-excluded tabs");
    assert.strictEqual(mountedPanels.has("settings_tab_licenses"), false, "Show all pages must skip settings_tab_licenses");
    assert.strictEqual(mountedPanels.has("settings_tab_defaults"), false, "Show all pages must skip settings_tab_defaults");
    assert.strictEqual(mountedPanels.get("settings_unrelated").style.display, "block");
}

async function runUiJsTextareaAutoResizeChecks(uiJsPath) {
    const code = fs.readFileSync(uiJsPath, "utf8");
    const rafQueue = [];
    const mountedCallbacks = [];
    const tabChangeCallbacks = [];
    let resizeCallback = null;
    const observed = new Set();

    class FakeResizeObserver {
        constructor(cb) { resizeCallback = cb; }
        observe(el) { observed.add(el); }
        disconnect() { observed.clear(); }
    }

    function makeTextarea({ rows = 3, value = "", isPrompt = true, styleHeight = "78.8px", width = 0, contentHeight = 216, maxHeight = "none" }) {
        let dispatchedInput = 0;
        const ta = {
            tagName: "TEXTAREA",
            rows,
            value,
            isConnected: true,
            scrollTop: 12,
            style: { height: styleHeight, overflowY: "hidden" },
            _width: width,
            _contentHeight: contentHeight,
            _maxHeight: maxHeight,
            get offsetParent() { return this._width > 0 ? {} : null; },
            get clientHeight() { return Math.max(0, Math.round((parseFloat(this.style.height) || 0) - 2)); },
            get scrollHeight() {
                if (this._width <= 0) return 0;
                const h = parseFloat(this.style.height) || 0;
                return Math.max(h <= 1 ? 0 : Math.round(h - 2), this._contentHeight);
            },
            getAttribute(name) { return name === "rows" ? String(this.rows) : null; },
            getBoundingClientRect() { return { width: this._width, height: parseFloat(this.style.height) || 0 }; },
            closest(sel) { return isPrompt && sel.split(",").some(part => part.trim() === ".prompt") ? {} : null; },
            dispatchEvent() { dispatchedInput += 1; },
            get dispatchedInputCount() { return dispatchedInput; },
        };
        return ta;
    }

    const activeTabTextareas = [];
    const appEl = {
        getElementById: () => null,
        querySelector: () => null,
        querySelectorAll: () => activeTabTextareas,
    };

    const winObj = {
        getComputedStyle(ta) {
            return {
                paddingTop: "10px",
                paddingBottom: "10px",
                fontSize: "14px",
                lineHeight: "19.6px",
                maxHeight: ta._maxHeight || "none",
            };
        },
    };

    const ctx = {
        window: winObj,
        gradioApp: () => appEl,
        get_uiCurrentTabContent: () => ({ querySelectorAll: () => activeTabTextareas }),
        onUiLoaded: () => {},
        onUiUpdate: () => {},
        onAfterUiUpdate: () => {},
        onUiTabChange: (cb) => { tabChangeCallbacks.push(cb); },
        onOptionsChanged: () => {},
        onElementMounted: (sel, cb) => { mountedCallbacks.push({ sel, cb }); },
        ResizeObserver: FakeResizeObserver,
        requestAnimationFrame: (cb) => { rafQueue.push(cb); return rafQueue.length; },
        opts: {},
        localGet: () => null,
        localSet: () => {},
        localRemove: () => {},
        setTimeout: (fn) => { fn(); return 1; },
        clearTimeout: () => {},
    };

    vm.runInNewContext(code, ctx);

    const flushRaf = () => {
        while (rafQueue.length) {
            const fn = rafQueue.shift();
            fn();
        }
    };

    // 1. Prompt updated while hidden (width 0 -> 960) resizes from 78.8px to 216px without dispatching synthetic input
    const posPrompt = makeTextarea({ rows: 3, value: "line1\n".repeat(10), isPrompt: true, styleHeight: "78.8px", width: 0, contentHeight: 216 });
    const negPrompt = makeTextarea({ rows: 3, value: "neg1\n".repeat(10), isPrompt: true, styleHeight: "78.8px", width: 0, contentHeight: 216 });
    activeTabTextareas.push(posPrompt, negPrompt);

    ctx.observeGradioTextareaAutoResize(posPrompt);
    ctx.observeGradioTextareaAutoResize(negPrompt);
    assert.strictEqual(observed.has(posPrompt), true);
    assert.strictEqual(observed.has(negPrompt), true);

    // Hidden observation records width=0 and does not touch style.height
    resizeCallback([
        { target: posPrompt, contentRect: { width: 0 } },
        { target: negPrompt, contentRect: { width: 0 } },
    ]);
    flushRaf();
    assert.strictEqual(posPrompt.style.height, "78.8px");

    // Tab becomes visible (Send to Inpaint / Send to txt2img): width 0 -> 960
    posPrompt._width = 960;
    negPrompt._width = 960;
    resizeCallback([
        { target: posPrompt, contentRect: { width: 960 } },
        { target: negPrompt, contentRect: { width: 960 } },
    ]);
    flushRaf();
    assert.strictEqual(posPrompt.style.height, "216px", "Positive prompt must auto-expand on reveal");
    assert.strictEqual(negPrompt.style.height, "216px", "Negative prompt must auto-expand on reveal");
    assert.strictEqual(posPrompt.style.overflowY, "hidden");
    assert.strictEqual(posPrompt.scrollTop, 12, "scrollTop must be preserved");
    assert.strictEqual(posPrompt.dispatchedInputCount, 0, "Must never dispatch synthetic input events");

    // 2. Manual vertical resize (same width 960, user dragged taller to 340px) is NOT clobbered
    posPrompt.style.height = "340px";
    resizeCallback([{ target: posPrompt, contentRect: { width: 960 } }]);
    flushRaf();
    assert.strictEqual(posPrompt.style.height, "340px", "Manual vertical resize with unchanged width must be preserved");

    // 3. Very long prompt (>20 lines) clamps to max_lines=20 (412px) and enables vertical scroll
    const longPrompt = makeTextarea({ rows: 3, value: "line\n".repeat(30), isPrompt: true, styleHeight: "78.8px", width: 960, contentHeight: 610 });
    assert.strictEqual(ctx.syncGradioTextareaHeight(longPrompt), true);
    assert.strictEqual(longPrompt.style.height, "412px");
    assert.strictEqual(longPrompt.style.overflowY, "scroll");

    // 4. Empty prompt shrinks cleanly back to minHeight (78.8px)
    longPrompt.value = "";
    assert.strictEqual(ctx.syncGradioTextareaHeight(longPrompt), true);
    assert.strictEqual(longPrompt.style.height, "78.8px");
    assert.strictEqual(longPrompt.style.overflowY, "hidden");

    // 5. Fixed-height non-prompt textarea (lines==max_lines, no inline style.height) and rows==1 are untouched
    const fixedTa = makeTextarea({ rows: 4, value: "a\nb\nc\nd\ne\nf", isPrompt: false, styleHeight: "", width: 600, contentHeight: 200 });
    assert.strictEqual(ctx.syncGradioTextareaHeight(fixedTa), false);
    assert.strictEqual(fixedTa.style.height, "");
    const singleLineTa = makeTextarea({ rows: 1, value: "hello", isPrompt: true, styleHeight: "40px", width: 600, contentHeight: 80 });
    assert.strictEqual(ctx.syncGradioTextareaHeight(singleLineTa), false);
    assert.strictEqual(singleLineTa.style.height, "40px");

    // 6. onUiTabChange hook re-syncs visible textareas on tab switch
    posPrompt.style.height = "78.8px";
    assert.ok(tabChangeCallbacks.length >= 1, "onUiTabChange hook must be registered");
    tabChangeCallbacks.forEach((cb) => cb());
    flushRaf();
    assert.strictEqual(posPrompt.style.height, "216px", "onUiTabChange must re-sync visible prompt heights");
}

(async () => {
    const [uiJs, hintsJs, settingsJs] = process.argv.slice(1);
    await runUiJsLatencyChecks(uiJs);
    await runUiJsTextareaAutoResizeChecks(uiJs);
    await runSettingsHintsAndSearchChecks(hintsJs, settingsJs);
    console.log("NODE_FRONTEND_OK");
})().catch((err) => {
    console.error(err);
    process.exit(1);
});
"""


def _check_webui_run_history_launch():
    webui_path = os.path.join(ROOT, "webui.py")
    with open(webui_path, "r", encoding="utf-8") as f:
        source = f.read()

    tree = ast.parse(source, filename=webui_path)
    selected_nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in ("_build_demo_launch_kwargs", "webui_worker")
    ]
    if len(selected_nodes) != 2:
        return False

    mod_ast = ast.Module(body=selected_nodes, type_ignores=[])
    ast.fix_missing_locations(mod_ast)

    ns = {
        "inspect": inspect,
        "os": os,
        "time": types.SimpleNamespace(sleep=lambda _s: None),
        "initialize_util": types.SimpleNamespace(
            get_gradio_auth_creds=lambda: [],
            gradio_server_name=lambda: "127.0.0.1",
            strip_gradio_cors=lambda _app: None,
            setup_middleware=lambda _app: None,
        ),
        "startup_timer": types.SimpleNamespace(
            record=lambda *_a, **_k: None,
            subcategory=lambda *_a, **_k: _NullCtx(),
            dump=lambda: {},
            summary=lambda: "0s",
            reset=lambda: None,
        ),
        "timer": types.SimpleNamespace(startup_record=None),
        "warning_if_invalid_install_dir": lambda: None,
        "create_api": lambda _app: None,
    }
    exec(compile(mod_ast, webui_path, "exec"), ns)

    build_fn = ns["_build_demo_launch_kwargs"]
    worker_fn = ns["webui_worker"]

    # 1. Direct check against real Gradio Blocks.launch
    with gr.Blocks() as sample_blocks:
        pass
    real_has_param = "run_history" in inspect.signature(sample_blocks.launch).parameters
    real_kwargs = build_fn(sample_blocks.launch, share=False)
    if real_has_param and real_kwargs.get("run_history") is not False:
        return False
    if not real_has_param and "run_history" in real_kwargs:
        return False

    # 2. Check both launch signatures (with and without run_history) through webui_worker()
    def _exercise_worker(accept_run_history: bool):
        captured = {}

        if accept_run_history:
            def fake_launch(
                *,
                share=False,
                server_name=None,
                server_port=None,
                ssl_keyfile=None,
                ssl_certfile=None,
                ssl_verify=True,
                debug=False,
                auth=None,
                inbrowser=False,
                prevent_thread_lock=False,
                allowed_paths=None,
                footer_links=None,
                theme=None,
                head=None,
                app_kwargs=None,
                root_path="",
                run_history=True,
            ):
                captured.update(locals())
                return types.SimpleNamespace(user_middleware=[]), "http://127.0.0.1:7860", None
        else:
            def fake_launch(
                *,
                share=False,
                server_name=None,
                server_port=None,
                ssl_keyfile=None,
                ssl_certfile=None,
                ssl_verify=True,
                debug=False,
                auth=None,
                inbrowser=False,
                prevent_thread_lock=False,
                allowed_paths=None,
                footer_links=None,
                theme=None,
                head=None,
                app_kwargs=None,
                root_path="",
            ):
                captured.update(locals())
                return types.SimpleNamespace(user_middleware=[]), "http://127.0.0.1:7860", None

        fake_demo = types.SimpleNamespace(
            queue=lambda **_kw: None,
            launch=fake_launch,
            close=lambda: None,
            show_api=True,
        )
        fake_cmd_opts = types.SimpleNamespace(
            api=False,
            no_gradio_queue=False,
            autolaunch=False,
            webui_is_non_local=True,
            gradio_allowed_path=[],
            share=False,
            port=7860,
            tls_keyfile=None,
            tls_certfile=None,
            disable_tls_verify=False,
            gradio_debug=False,
            subpath="",
        )
        fake_shared = types.SimpleNamespace(
            opts=types.SimpleNamespace(clean_temp_dir_at_start=False, auto_launch_browser="Disable"),
            gradio_theme=None,
            demo=None,
            state=types.SimpleNamespace(wait_for_server_command=lambda timeout=5: "stop"),
        )
        stub_modules = {
            "modules.shared_cmd_options": types.SimpleNamespace(cmd_opts=fake_cmd_opts),
            "modules": types.SimpleNamespace(
                extensions=types.SimpleNamespace(active=lambda: []),
                progress=types.SimpleNamespace(setup_progress_api=lambda _app: None),
                script_callbacks=types.SimpleNamespace(
                    before_ui_callback=lambda: None,
                    app_started_callback=lambda *_a: None,
                ),
                shared=fake_shared,
                ui=types.SimpleNamespace(create_ui=lambda: fake_demo, setup_ui_api=lambda _app: None),
                ui_extra_networks=types.SimpleNamespace(add_pages_to_demo=lambda _app: None),
                ui_tempdir=types.SimpleNamespace(cleanup_tmpdr=lambda **_kw: None),
            ),
            "modules.paths": types.SimpleNamespace(
                data_path="data",
                extensions_builtin_dir="extensions-builtin",
                extensions_dir="extensions",
                script_path="root",
            ),
            "modules_forge.forge_canvas.canvas": types.SimpleNamespace(
                canvas_head="",
                canvas_js_root_path="canvas",
            ),
        }
        with mock.patch.dict(sys.modules, stub_modules):
            worker_fn()
        return captured

    with_rh = _exercise_worker(True)
    without_rh = _exercise_worker(False)
    return with_rh.get("run_history") is False and "run_history" not in without_rh


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _check_ui_settings_show_progress_on():
    from modules import options as options_mod
    from modules import shared, ui_settings

    saved_labels = dict(shared.opts.data_labels)
    saved_data = dict(shared.opts.data)
    saved_comps = getattr(shared, "settings_components", None)
    try:
        shared.opts.data_labels["_test_quick_prog"] = options_mod.OptionInfo(
            "a", "Quick progress opt", gr.Dropdown, lambda: {"choices": ["a", "b"]}, section=("ui", "UI")
        )
        shared.opts.data_labels["_test_tab_prog"] = options_mod.OptionInfo(
            "x", "Tab progress opt", gr.Dropdown, lambda: {"choices": ["x", "y"]}, section=("ui", "UI")
        )
        shared.opts.data.update({"_test_quick_prog": "a", "_test_tab_prog": "x", "hidden_tabs": []})

        def _build_case(render_text_settings: bool):
            sess_ui = ui_settings.UiSettings()
            sess_ui.component_dict = {}
            sess_ui.component_snapshots = {}
            sess_ui.quicksettings_names = {"_test_quick_prog": 0}
            sess_ui.quicksettings_list = [(0, "_test_quick_prog", shared.opts.data_labels["_test_quick_prog"])]

            with tempfile.NamedTemporaryFile("w+", suffix=".json") as tmp_cfg, \
                    mock.patch.object(shared, "config_filename", tmp_cfg.name):
                tmp_cfg.write("{}")
                tmp_cfg.flush()

                with gr.Blocks() as demo:
                    sess_ui.dummy_component = gr.Label(visible=False)
                    if render_text_settings:
                        sess_ui.add_quicksettings()
                    else:
                        sess_ui.text_settings = gr.Textbox(elem_id="settings_json", value="{}", visible=False, render=False)
                        sess_ui.model_revision = gr.Textbox(elem_id="model_revision_token", value="0", visible=False, render=False)
                        c_quick = ui_settings.create_setting_component("_test_quick_prog", is_quicksettings=True)
                        sess_ui.component_dict["_test_quick_prog"] = c_quick
                        sess_ui.component_snapshots["_test_quick_prog"] = getattr(c_quick, "_initial_setting_snapshot", None)

                    with gr.Tabs():
                        with gr.TabItem("Settings", id="settings") as sess_tab:
                            sess_ui.settings_tab = sess_tab
                            sess_ui.submit = gr.Button("Apply settings")
                            sess_ui.result = gr.HTML()
                            c_tab = ui_settings.create_setting_component("_test_tab_prog")
                            sess_ui.component_dict["_test_tab_prog"] = c_tab
                            sess_ui.component_snapshots["_test_tab_prog"] = getattr(c_tab, "_initial_setting_snapshot", None)

                    sess_ui.components = [
                        sess_ui.component_dict.get(k, sess_ui.dummy_component)
                        for k in shared.opts.data_labels.keys()
                    ]
                    sess_ui.add_functionality(demo)

                cfg = demo.get_config_file()
                load_dep = next(d for d in cfg["dependencies"] if any(t[1] == "load" for t in d.get("targets", [])))
                sel_dep = next(
                    d for d in cfg["dependencies"] if [sess_tab._id, "select"] in [list(t) for t in d.get("targets", [])]
                )
                return sess_ui, load_dep, sel_dep

        ui_rendered, load_r, sel_r = _build_case(True)
        expected_target = [ui_rendered.text_settings._id]
        rendered_ok = (
            load_r.get("show_progress") == "hidden"
            and load_r.get("show_progress_on") == expected_target
            and sel_r.get("show_progress") == "hidden"
            and sel_r.get("show_progress_on") == expected_target
        )

        ui_unrendered, load_u, sel_u = _build_case(False)
        fallback_target = [ui_unrendered.text_settings._id]
        unrendered_ok = (
            load_u.get("show_progress") == "hidden"
            and load_u.get("show_progress_on") == fallback_target
            and sel_u.get("show_progress") == "hidden"
            and sel_u.get("show_progress_on") == fallback_target
        )
        return rendered_ok and unrendered_ok
    finally:
        shared.opts.data_labels.clear()
        shared.opts.data_labels.update(saved_labels)
        shared.opts.data.clear()
        shared.opts.data.update(saved_data)
        shared.settings_components = saved_comps


def _check_style_css_mounting_rule():
    css_path = os.path.join(ROOT, "style.css")
    with open(css_path, "r", encoding="utf-8") as f:
        css = f.read()
    if "#settings.settings-mounting" not in css:
        return False
    block = css.split("#settings.settings-mounting", 1)[1].split("}", 1)[0]
    required_props = (
        "visibility: hidden !important;",
        "position: absolute !important;",
        "top: 0 !important;",
        "left: 0 !important;",
        "max-height: 0 !important;",
        "overflow: hidden !important;",
        "pointer-events: none !important;",
    )
    return all(prop in block for prop in required_props)


def _check_node_frontend_vm():
    ui_js = os.path.join(ROOT, "javascript", "ui.js")
    hints_js = os.path.join(ROOT, "javascript", "ui_settings_hints.js")
    settings_js = os.path.join(ROOT, "javascript", "settings.js")
    proc = subprocess.run(
        ["node", "-e", NODE_JS_HARNESS, ui_js, hints_js, settings_js],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or "NODE_FRONTEND_OK" not in proc.stdout:
        sys.stderr.write(proc.stdout + proc.stderr)
        return False
    return True


def run_checks():
    return {
        "webui.py passes run_history=False to demo.launch when supported by signature": _check_webui_run_history_launch(),
        "ui_settings.py scopes show_progress_on to text_settings on both demo.load and settings_tab.select": _check_ui_settings_show_progress_on(),
        "style.css defines out-of-flow #settings.settings-mounting rule to prevent layout jumps": _check_style_css_mounting_rule(),
        "Node vm behavioral suite for ui.js immediate pending overlay and settings.js targeted zero-jump search": _check_node_frontend_vm(),
    }


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [
            os.path.join(ROOT, "launch.py"),
            "--always-cpu",
            "--skip-prepare-environment",
            "--data-dir",
            data,
            "--no-download-sd-model",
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


def test_frontend_latency_and_settings():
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
