/* global gradioApp, opts, onOptionsChanged */
// Compare only fields the user interacted with. Do not persist draft contents or
// mark a form as edited merely because Gradio mounted or hydrated it.
const reforgeDrafts = (() => {
    const edits = new Map();
    const prompt = /^(txt2img|img2img|hires|video|audio)_(neg_)?prompt$/;
    let enabled = false;

    function value(field) {
        const controls = field.querySelectorAll("textarea, input, select, .token");
        return JSON.stringify(Array.from(controls, el => {
            if (el.type === "checkbox" || el.type === "radio") return el.checked;
            return el.value ?? el.textContent;
        }));
    }

    function remember(event) {
        const field = event.target.closest?.('[id^="setting_"], [id^="presets_editor_"], [id^="reforge_preset_"], [id$="_prompt"]');
        if (!field || edits.has(field)) return;
        const id = field.id;
        const tab = prompt.exec(id)?.[1];
        let scope, key;
        if (tab) {
            scope = tab === "hires" ? "txt2img" : tab;
        } else if (id.startsWith("setting_") && field.closest("#settings")) {
            scope = "settings";
            key = id.slice(8);
        } else if (id !== "presets_editor_select" && id !== "reforge_preset_inline_select" &&
                   field.matches(".block, .gradio-checkbox, .gradio-checkboxgroup, .gradio-radio")) {
            if (field.closest("#reforge_preset_inline_editor")) scope = "inline";
            if (field.closest("#reforge_presets_editor")) scope = "manager";
        }
        if (scope) edits.set(field, {scope, value: value(field), key, saved: key && JSON.stringify(opts[key])});
    }

    function clear(scope) {
        for (const [field, entry] of edits) {
            if (entry.scope === scope) edits.delete(field);
        }
    }

    function beforeLeave(event) {
        if (!enabled) return;
        const tabs = gradioApp().querySelector("#reforge_tab_layout .tab-layout [role=status]");
        if (!tabs?.textContent && !Array.from(edits).some(([field, entry]) => field.isConnected && value(field) !== entry.value)) return;
        event.stopImmediatePropagation();
        event.preventDefault();
        event.returnValue = true;
    }

    function listen(active) {
        if (active === enabled) return;
        enabled = active;
        const method = active ? "addEventListener" : "removeEventListener";
        // Capture the previous value before a checkbox toggles or a text edit lands.
        for (const type of ["focusin", "pointerdown", "beforeinput", "keydown"]) {
            window[method](type, remember, true);
        }
        if (!active) edits.clear();
    }

    // Register at script load, before Gradio 6 registers its client teardown.
    // Waiting for settings or using capture alone can lose an in-flight result
    // even when the user cancels the browser's native reload dialog.
    window.addEventListener("beforeunload", beforeLeave);
    onOptionsChanged(() => {
        listen(Boolean(opts.confirm_leave));
        for (const [field, entry] of edits) {
            // An unrelated Quicksettings update must not discard an unapplied edit.
            if (!field.isConnected || (entry.key && JSON.stringify(opts[entry.key]) !== entry.saved)) edits.delete(field);
        }
    });

    return {clear, stop: () => listen(false)};
})();
