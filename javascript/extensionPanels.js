/* global onElementMounted, localGet, localSet, updateInput */
(function() {
    const preferences = new Map();
    const prefix = "reforge:extension-panel:" + location.pathname + ":";
    let input;
    let pending = false;

    function syncDefaults() {
        if (!input || pending) return;
        // Several nested panels can mount together. Update one local field
        // without adding backend callbacks or script arguments.
        pending = true;
        queueMicrotask(() => {
            pending = false;
            const value = JSON.stringify(Object.fromEntries(preferences));
            if (input.value !== value) {
                input.value = value;
                updateInput(input);
            }
        });
    }

    onElementMounted("#extension_panel_states textarea", function(el) {
        input = el;
        syncDefaults();
    });

    onElementMounted(".extension-panel > .label-wrap", function(label) {
        const panel = label.parentElement;
        const marker = [...panel.classList].find(name => name.startsWith("panel-key-"));
        if (!marker) return;
        const key = marker.slice("panel-key-".length);
        const initial = panel.classList.contains("panel-default-open") ? "open" :
            panel.classList.contains("panel-default-closed") ? "closed" : "default";
        // Discard a browser override when the saved server default changes.
        const saved = localGet(prefix + key);
        const explicit = saved === initial + ":open" || saved === initial + ":closed";
        const isOpen = () => label.classList.contains("open");

        if (explicit && !preferences.has(key)) {
            preferences.set(key, saved.endsWith(":open"));
            syncDefaults();
        }
        if (preferences.has(key) || initial !== "default") {
            const open = preferences.get(key) ?? (initial === "open");
            panel.extensionPanelOpen = open;
            if (panel.classList.contains("input-accordion")) {
                // The checkbox can mount after the label. setupAccordion handles that case.
                panel.restorePanelOpen?.(open);
            } else if (open !== isOpen()) {
                label.click();
            }
        }

        label.addEventListener("click", event => {
            // Ignore PNG Info, scripted changes and clicks on the feature switch itself.
            if (!event.isTrusted || event.target.closest("input, .input-accordion-extra")) return;
            const open = !isOpen();
            panel.extensionPanelOpen = open;
            preferences.set(key, open);
            localSet(prefix + key, initial + (open ? ":open" : ":closed"));
            syncDefaults();
        }, true);
    });
})();
