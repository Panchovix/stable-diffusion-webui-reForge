(function() {
    let liveInputElemIds = null;
    let dirtyEl = null;
    let dirtyInputType = 'insertText';
    let dirtyData = null;
    let timerId = null;

    function getLiveInputIds() {
        if (liveInputElemIds !== null) return liveInputElemIds;
        liveInputElemIds = new Set();
        const cfg = window.gradio_config;
        if (!cfg || !Array.isArray(cfg.components) || !Array.isArray(cfg.dependencies)) {
            return liveInputElemIds;
        }
        const compById = new Map();
        for (const c of cfg.components) {
            if (c && c.id !== undefined) compById.set(c.id, c);
        }
        for (const dep of cfg.dependencies) {
            if (!Array.isArray(dep.targets)) continue;
            for (const t of dep.targets) {
                const tid = Array.isArray(t) ? t[0] : t;
                const trig = Array.isArray(t) ? t[1] : dep.trigger;
                if (trig !== 'input') continue;
                const comp = compById.get(tid);
                const eid = comp && comp.props && comp.props.elem_id;
                if (eid) liveInputElemIds.add(eid);
            }
        }
        return liveInputElemIds;
    }

    function shouldDebounce(el) {
        if (!el || (el.tagName !== 'TEXTAREA' && el.tagName !== 'INPUT')) return false;
        if (el.tagName === 'INPUT' && el.type && el.type !== 'text' && el.type !== 'search') return false;
        if (el.closest('.gradio-dropdown')) return false;
        if (el.closest('#settings_search') || el.closest('.extra-network-control--search')) return false;
        const container = el.closest('.gradio-textbox');
        if (!container) return false;
        if (container.id && getLiveInputIds().has(container.id)) return false;
        return true;
    }

    function flushDirty() {
        if (timerId !== null) {
            clearTimeout(timerId);
            timerId = null;
        }
        const el = dirtyEl;
        if (!el) return;
        const typeToSend = dirtyInputType || 'insertText';
        const dataToSend = dirtyData;
        dirtyEl = null;
        dirtyInputType = 'insertText';
        dirtyData = null;
        if (!el.isConnected) return;
        el.dispatchEvent(new InputEvent('input', {
            bubbles: true,
            inputType: typeToSend,
            data: dataToSend
        }));
    }

    function install() {
        document.addEventListener('input', function(e) {
            // Keep a history replay and subsequent typing in one update. Sending
            // the replay immediately lets a stale Gradio render overwrite the new text.
            if (!e.isTrusted && !e.reforgePromptHistory) return;
            if (e.isComposing) {
                if (timerId !== null && dirtyEl === e.target) {
                    clearTimeout(timerId);
                    timerId = null;
                    dirtyEl = null;
                    dirtyInputType = 'insertText';
                    dirtyData = null;
                }
                return;
            }
            const el = e.target;
            if (!shouldDebounce(el)) return;
            if (dirtyEl && dirtyEl !== el) {
                flushDirty();
            }
            e.stopImmediatePropagation();
            dirtyEl = el;
            dirtyInputType = e.inputType || 'insertText';
            dirtyData = e.data !== undefined ? e.data : null;
            if (timerId !== null) clearTimeout(timerId);
            const delay = el.classList && el.classList.contains('autocomplete') ? 75 : 150;
            timerId = setTimeout(flushDirty, delay);
        }, true);

        for (const evtName of ['change', 'blur']) {
            document.addEventListener(evtName, function(e) {
                if (dirtyEl && (e.target === dirtyEl || evtName === 'change')) {
                    flushDirty();
                }
            }, true);
        }

        document.addEventListener('keydown', function(e) {
            if (!dirtyEl) return;
            if (e.key === 'Enter' || e.key === 'Tab' || e.key === 'Escape') {
                flushDirty();
            }
        }, true);

        document.addEventListener('pointerdown', function(e) {
            if (dirtyEl && e.target !== dirtyEl) {
                flushDirty();
            }
        }, true);
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', install, {once: true});
    } else {
        install();
    }
})();
