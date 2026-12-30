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

const ctx = {
    generationTabs: tabs, gradioApp: () => app, window: {addEventListener() {}, setupAllResizeHandles() {}},
    onUiLoaded() {}, onOptionsChanged() {}, onElementMounted() {},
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
