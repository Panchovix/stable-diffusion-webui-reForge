/* eslint-env node */
"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const tabs = ["txt2img", "img2img", "video", "audio"];
const clicked = [];
let hiddenTree = false;
const removed = [];
const search = {value: "Blue", addEventListener() {}};
const page = {id: "txt2img_checkpoints", dataset: {}, style: {display: "none"}};
const duplicate = {id: page.id + "_controls", remove() { removed.push(this.id); }};
const card = {
    dataset: {},
    querySelector() {},
    querySelectorAll() { return [{textContent: "A blue sky"}]; },
    classList: {add() { throw Error("unexpected hidden card"); }, remove(key) { removed.push(key); }},
};

const app = {
    querySelector(selector) {
        if (selector.includes(".extra-network-cards")) return !selector.startsWith("#audio");
        if (selector.endsWith("_extra_search")) return search;
        if (selector.endsWith("_extra_sort_dir")) return {dataset: {}};
        if (selector.endsWith("_extra_refresh")) return {};
    },
    querySelectorAll(selector) {
        if (selector.includes("> [id^=")) return [page];
        if (selector.endsWith(".extra-network-control") || selector.includes("_cards_html #")) return [duplicate];
        if (selector.endsWith("div.card")) {
            assert.equal(selector, "#txt2img_checkpoints div.card");
            return [card];
        }
        return [];
    },
    getElementById(id) {
        if (id.endsWith("_extra_tree_view")) return {classList: {contains: () => false}};
        if (id.endsWith("_pane")) return {classList: {toggle: (_key, value) => { hiddenTree = value; }}};
        return {click() { clicked.push(id); }};
    },
};

let optionsChanged, tabChanged;
const ctx = {
    generationTabs: tabs, gradioApp: () => app, window: {addEventListener() {}, setupAllResizeHandles() {}},
    onUiTabChange(fn) { tabChanged = fn; }, requestAnimationFrame(fn) { fn(); },
    onUiLoaded() {}, onOptionsChanged(fn) { optionsChanged = fn; }, onElementMounted() {},
    setTimeout(fn) { fn(); },
};
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../javascript/extraNetworks.js"), "utf8"), ctx);

ctx.extraNetworksSyncCards();
assert.deepEqual(clicked, ["txt2img_sync_cards", "img2img_sync_cards", "video_sync_cards"]);
ctx.setupExtraNetworksForTab("txt2img");
removed.length = 0;
ctx.extraNetworksCardsSynced("txt2img");
assert.deepEqual(removed, ["txt2img_checkpoints_controls", "hidden"]);
assert.equal(search.value, "Blue");
assert.equal(hiddenTree, true);

// The same toolbar button also toggles the Dirs layout, which has no tree.
const toggled = [];
const toggle = key => toggled.push(key);
app.getElementById = id => id.endsWith("_pane") ? {classList: {toggle}} : null;
ctx.extraNetworksControlTreeViewOnClick({currentTarget: {classList: {toggle}}}, "txt2img", "lora");
assert.deepEqual(toggled, ["extra-network-control--enabled", "extra-network-dirs-hidden"]);

// LoRA visibility can change even when the selected-checkpoint filter is off.
clicked.length = 0;
ctx.opts = {lora_preset_filter: false, lora_show_all: false, sd_model_checkpoint: "moss"};
const visible = new Set(["video_lora_cards"]);
app.getElementById = id => ({
    getClientRects: () => visible.has(id) ? [{}] : [],
    click: () => clicked.push(id),
});
optionsChanged();
optionsChanged();
assert.deepEqual(clicked, []);
ctx.opts.sd_model_checkpoint = "anima";
optionsChanged();
ctx.opts.lora_show_all = true;
optionsChanged();
ctx.opts.sd_model_checkpoint = "moss";
optionsChanged();
assert.deepEqual(clicked, ["video_sync_lora", "video_sync_lora"]);
visible.clear();
ctx.opts.lora_show_all = false;
optionsChanged();
assert.equal(clicked.length, 2);

// An already open LoRA subtab in a background view must catch up exactly once.
visible.add("txt2img_lora_cards");
tabChanged();
tabChanged();
assert.deepEqual(clicked, ["video_sync_lora", "video_sync_lora", "txt2img_sync_lora"]);
