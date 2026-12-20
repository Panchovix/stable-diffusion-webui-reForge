/* global onElementMounted, onOptionsAvailable */
// Only the layout panels created by family_controls. InputAccordion toggles features.
(function() {
    const states = new Map();
    const mounted = new WeakSet();
    let mode;

    function write(state, value) {
        state.value = value;
        if (state.input.value !== value) {
            state.input.value = value;
            updateInput(state.input);
        }
    }

    function restore(state) {
        const label = gradioApp().getElementById(state.id)?.querySelector(':scope > .label-wrap');
        if (!mounted.has(label) || (state.main && mode === 'Hidden')) return;
        const open = (state.value === 'Default' ? mode : state.value) === 'Open';
        if (label.classList.contains('open') !== open) {
            state.restoring = true;
            label.click();
            state.restoring = false;
        }
    }

    function remember(state, value) {
        write(state, value);
        // A different server default or display mode invalidates this preference.
        localSet(state.key, state.prefix + state.value);
    }

    onOptionsChanged(() => {
        const next = opts.family_accordion_state || 'Open';
        if (next === mode) return;
        mode = next;
        for (const state of states.values()) {
            if (!state.main) continue;
            state.prefix = state.initial + ':' + mode + ':';
            remember(state, 'Default');
            restore(state);
        }
    });

    onUiLoaded(() => onOptionsAvailable(() => {
        mode = opts.family_accordion_state || 'Open';
        onElementMounted('.family-accordion-state textarea', input => {
            const id = input.closest('.family-accordion-state').id.replace(/_state$/, '');
            const main = id.endsWith('_family');
            const key = 'reforge:accordion:' + location.pathname + ':' + id;
            const initial = input.value;
            const prefix = initial + ':' + (main ? mode : '') + ':';
            const state = {id, main, key, initial, prefix, input};
            states.set(id, state);
            const saved = localGet(key);
            const value = saved?.startsWith(prefix) ? saved.slice(prefix.length) : initial;
            write(state, value === 'Open' || value === 'Collapsed' ? value : 'Default');
            restore(state);
        });

        onElementMounted('.family-accordion > .label-wrap', label => {
            mounted.add(label);
            const id = label.parentElement.id;
            const state = states.get(id);
            if (state) restore(state);
            // Capture before Gradio toggles the class, including keyboard activation.
            label.addEventListener('click', () => {
                const current = states.get(id);
                if (!current || current.restoring) return;
                const next = label.classList.contains('open') ? 'Collapsed' : 'Open';
                remember(current, current.main && next === mode ? 'Default' : next);
            }, true);
        });
    }));
})();
