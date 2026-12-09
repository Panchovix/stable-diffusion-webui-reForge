(function () {
    const DEBOUNCE_MS = 180;
    let liveInputElemIds = null;
    let dirtyEl = null;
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
        dirtyEl = null;
        if (!el.isConnected) return;
        el.dispatchEvent(new InputEvent('input', { bubbles: true, inputType: 'insertText' }));
    }

    function install() {
        document.addEventListener('input', function (e) {
            if (!e.isTrusted) return;
            const el = e.target;
            if (!shouldDebounce(el)) return;
            if (dirtyEl && dirtyEl !== el) {
                flushDirty();
            }
            e.stopImmediatePropagation();
            dirtyEl = el;
            if (timerId !== null) clearTimeout(timerId);
            timerId = setTimeout(flushDirty, DEBOUNCE_MS);
        }, true);

        for (const evtName of ['change', 'blur']) {
            document.addEventListener(evtName, function (e) {
                if (dirtyEl && (e.target === dirtyEl || evtName === 'change')) {
                    flushDirty();
                }
            }, true);
        }

        document.addEventListener('keydown', function (e) {
            if (!dirtyEl) return;
            if (e.key === 'Enter' || e.key === 'Tab' || e.key === 'Escape') {
                flushDirty();
            }
        }, true);

        document.addEventListener('pointerdown', function (e) {
            if (dirtyEl && e.target !== dirtyEl) {
                flushDirty();
            }
        }, true);
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', install, { once: true });
    } else {
        install();
    }
})();
