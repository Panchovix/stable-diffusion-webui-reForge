/* global gradioApp, onUiLoaded, onElementMounted, onOptionsChanged, onOptionsAvailable, opts, localGet, localSet */
(function() {
    const selector = [ "txt2img", "img2img", "video", "audio", "hires" ]
        .flatMap(tab => [`#${tab}_prompt textarea`, `#${tab}_neg_prompt textarea`]).join(", ");
    const histories = new WeakMap();
    const original = new WeakMap();

    function snapshot(el) {
        return {text: el.value, start: el.selectionStart, end: el.selectionEnd};
    }

    function remember(el, state, group) {
        if (state.replaying) return;
        const now = performance.now();
        const last = state.entries[state.index];
        if (last.text === el.value) {
            last.start = el.selectionStart;
            last.end = el.selectionEnd;
            return;
        }
        state.entries.length = state.index + 1;
        if (group && group === state.group && now - state.time < 650) {
            state.entries[state.index] = snapshot(el);
        } else {
            state.entries.push(snapshot(el));
            if (state.entries.length > 64) state.entries.shift();
            state.index = state.entries.length - 1;
        }
        state.time = now;
        state.group = group;
    }

    function configure(el) {
        if (opts.no_spellcheck && !original.has(el)) {
            const saved = {};
            for (const key of ["spellcheck", "autocorrect", "autocapitalize"]) {
                saved[key] = el.getAttribute(key);
                el.setAttribute(key, key === "spellcheck" ? "false" : "off");
            }
            original.set(el, saved);
        } else if (!opts.no_spellcheck && original.has(el)) {
            for (const [key, value] of Object.entries(original.get(el))) {
                if (value === null) el.removeAttribute(key);
                else el.setAttribute(key, value);
            }
            original.delete(el);
        }
        if (!opts.undo_redo) histories.delete(el);
        else if (!histories.has(el)) histories.set(el, {entries: [snapshot(el)], index: 0});
    }

    // input_debounce.js coalesces native input at the document. Record edits
    // on the window first, without bypassing the debounce for Gradio.
    window.addEventListener("input", e => {
        const el = e.target;
        const state = histories.get(el);
        if (!state || e.isComposing) return;
        const typing = e.inputType === "insertText" && e.data?.length === 1;
        const deleting = e.inputType === "deleteContentBackward" || e.inputType === "deleteContentForward";
        remember(el, state, typing || deleting ? e.inputType : null);
    }, true);

    onElementMounted(selector, el => {
        configure(el);
        el.addEventListener("beforeinput", () => {
            const state = histories.get(el);
            if (state) remember(el, state);
        });
        el.addEventListener("keydown", e => {
            const state = histories.get(el);
            if (!state) return;
            if (["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"].includes(e.key)) state.group = null;
            if (e.defaultPrevented || e.isComposing || e.altKey || !(e.ctrlKey || e.metaKey)) return;
            const key = e.key.toLowerCase();
            if (key !== "z" && key !== "y") return;
            e.preventDefault();
            // A preset or Send to can replace the value without an input event.
            remember(el, state);
            const next = state.index + (key === "y" || e.shiftKey ? 1 : -1);
            if (!state.entries[next]) return;
            const saved = state.entries[next];
            state.index = next;
            state.group = null;
            state.replaying = true;
            try {
                el.value = saved.text;
                el.setSelectionRange(saved.start, saved.end);
                const event = new InputEvent("input", {bubbles: true, inputType: key === "y" || e.shiftKey ? "historyRedo" : "historyUndo"});
                event.reforgePromptHistory = true;
                el.dispatchEvent(event);
            } finally {
                state.replaying = false;
            }
        });
    });

    function refresh() {
        gradioApp().querySelectorAll(selector).forEach(configure);
    }
    onUiLoaded(() => onOptionsAvailable(refresh));
    onOptionsChanged(refresh);

    onElementMounted("#quicksettings_panel > .label-wrap, .prompt-panel > .label-wrap", label => {
        const panel = label.parentElement;
        const initial = label.classList.contains("open") ? "open" : "closed";
        const key = "reforge:layout:" + location.pathname + ":" + panel.id + ":" + initial;
        const saved = localGet(key);
        if ((saved === "open" || saved === "closed") && saved !== initial) label.click();
        label.addEventListener("click", e => {
            if (!e.isTrusted) return;
            localSet(key, label.classList.contains("open") ? "closed" : "open");
        }, true);
        if (panel.id !== "quicksettings_panel") return;
        const summary = document.createElement("span");
        summary.className = "quicksettings-summary";
        const update = () => {
            const preset = opts.reForge_preset;
            const model = (opts.sd_model_checkpoint || "").split(/[\\/]/).pop();
            summary.textContent = [preset && preset !== "None" ? preset : "", model].filter(Boolean).join(" · ");
        };
        label.insertBefore(summary, label.querySelector(".icon"));
        onOptionsAvailable(update);
        onOptionsChanged(update);
    });
})();
