function gradioApp() {
    const elems = document.getElementsByTagName('gradio-app');
    const elem = elems.length == 0 ? document : elems[0];

    if (elem !== document) {
        elem.getElementById = function(id) {
            return document.getElementById(id);
        };
    }
    return elem.shadowRoot ? elem.shadowRoot : elem;
}

/**
 * Get the currently selected top-level UI tab button (e.g. the button that says "Extras").
 */
function get_uiCurrentTab() {
    return gradioApp().querySelector('#tabs > .tab-wrapper > [role=tablist] > button.selected, #tabs > .tab-wrapper > [role=tablist] > button[aria-selected="true"], #tabs > .tab-wrapper > .overflow-menu button.selected, #tabs > .tab-wrapper > .overflow-menu button[aria-selected="true"], #tabs > .tab-nav > button.selected');
}

/**
 * Get the first currently visible top-level UI tab content (e.g. the div hosting the "txt2img" UI).
 */
function get_uiCurrentTabContent() {
    return gradioApp().querySelector(
        '#tabs > .tabitem[id^=tab_]:not([style*="display: none"]):not([hidden]):not(.hide), ' +
        '#tabs > .tab-container > [role="tabpanel"][id^=tab_]:not([style*="display: none"]):not([hidden]):not(.hide), ' +
        '#tabs [role="tabpanel"][id^=tab_]:not([style*="display: none"]):not([hidden]):not(.hide)'
    );
}

/**
 * Ids of the top-level tabs that generate, each with the toprow and output panel of its id (<id>_prompt, <id>_generate,
 * <id>_gallery, ...). The tab of an id is #tab_<id>, whatever its label.
 */
var generationTabs = ['txt2img', 'img2img', 'video', 'audio'];

/**
 * Id of the generation tab shown, or null when the tab shown does not generate.
 */
function get_uiCurrentGenerationTab() {
    var id = get_uiCurrentTabContent()?.id?.replace(/^tab_/, '');
    return generationTabs.includes(id) ? id : null;
}

var uiUpdateCallbacks = [];
var uiAfterUpdateCallbacks = [];
var uiLoadedCallbacks = [];
var elementMountedCallbacks = [];
var uiTabChangeCallbacks = [];
var optionsChangedCallbacks = [];
var optionsAvailableCallbacks = [];
var uiAfterUpdateTimeout = null;
var uiCurrentTab = null;
var uiTabNavObserved = null;
var uiTabNavObserver = null;

/**
 * Register callback to be called at each UI update.
 * The callback receives an array of MutationRecords as an argument.
 */
function onUiUpdate(callback) {
    uiUpdateCallbacks.push(callback);
}

/**
 * Register callback to be called soon after UI updates.
 * The callback receives no arguments.
 *
 * This is preferred over `onUiUpdate` if you don't need
 * access to the MutationRecords, as your function will
 * not be called quite as often.
 */
function onAfterUiUpdate(callback) {
    uiAfterUpdateCallbacks.push(callback);
}

/**
 * Register callback to be called when the UI is loaded.
 * The callback receives no arguments.
 */
function onUiLoaded(callback) {
    uiLoadedCallbacks.push(callback);
}

/**
 * Register callback to be called once for every element matching the selector.
 * Gradio 6 only mounts closed accordion contents when first opened.
 */
function onElementMounted(selector, callback) {
    const entry = {selector, callback, seen: new WeakSet(), initialized: false};
    elementMountedCallbacks.push(entry);
    if (executedOnLoaded) {
        entry.initialized = true;
        sweepMountedEntry(entry, [gradioApp()]);
    }
}

/**
 * Register callback to be called when the UI tab is changed.
 * The callback receives no arguments.
 */
function onUiTabChange(callback) {
    uiTabChangeCallbacks.push(callback);
}

/**
 * Register callback to be called when the options are changed.
 * The callback receives no arguments.
 * @param callback
 */
function onOptionsChanged(callback) {
    optionsChangedCallbacks.push(callback);
}

/**
 * Register callback to be called when the options (in opts global variable) are available.
 * The callback receives no arguments.
 * If you register the callback after the options are available, it's just immediately called.
 */
function onOptionsAvailable(callback) {
    if (Object.keys(opts).length != 0) {
        callback();
        return;
    }

    optionsAvailableCallbacks.push(callback);
}

function executeCallbacks(queue, arg) {
    for (const callback of queue) {
        try {
            callback(arg);
        } catch (e) {
            console.error("error running callback", callback, ":", e);
        }
    }
}

function isIgnoredOverlayMutation(record) {
    if (!record || record.type !== 'childList' || !record.target) return false;
    const targetElem = record.target.nodeType === 1 ? record.target : record.target.parentElement;
    return Boolean(targetElem && targetElem.closest && targetElem.closest('.autocompleteResults, .acRuby, .tac_Ruby, #context-menu, .token-counter'));
}

function sweepMountedEntry(entry, roots) {
    const app = gradioApp();
    for (const root of roots) {
        if (!root) continue;
        if (root !== app && root.isConnected === false) continue;
        if (root.nodeType === 1 && root.matches && root.matches(entry.selector) && !entry.seen.has(root)) {
            entry.seen.add(root);
            executeCallbacks([entry.callback], root);
        }
        if (root.querySelectorAll) {
            for (const elem of root.querySelectorAll(entry.selector)) {
                if (!entry.seen.has(elem)) {
                    entry.seen.add(elem);
                    executeCallbacks([entry.callback], elem);
                }
            }
        }
    }
}

function collectAddedElementRoots(records) {
    const addedSet = new Set();
    for (const record of records) {
        if (!record.addedNodes) continue;
        for (const node of record.addedNodes) {
            if (node.nodeType === 1 && node.isConnected) {
                addedSet.add(node);
            }
        }
    }
    if (addedSet.size <= 1) {
        return Array.from(addedSet);
    }
    const roots = [];
    for (const node of addedSet) {
        let hasAddedAncestor = false;
        let p = node.parentElement;
        while (p) {
            if (addedSet.has(p)) {
                hasAddedAncestor = true;
                break;
            }
            p = p.parentElement;
        }
        if (!hasAddedAncestor) {
            roots.push(node);
        }
    }
    return roots;
}

function executeElementMountedCallbacks(roots) {
    const targetRoots = roots !== undefined ? roots : [gradioApp()];
    if (!targetRoots || targetRoots.length === 0) return;
    for (const entry of elementMountedCallbacks) {
        if (!entry.initialized) {
            entry.initialized = true;
            sweepMountedEntry(entry, [gradioApp()]);
        } else {
            sweepMountedEntry(entry, targetRoots);
        }
    }
}

/**
 * Schedule the execution of the callbacks registered with onAfterUiUpdate.
 * The callbacks are executed after a short while, unless another call to this function
 * is made before that time. IOW, the callbacks are executed only once, even
 * when there are multiple mutations observed.
 */
function scheduleAfterUiUpdateCallbacks() {
    clearTimeout(uiAfterUpdateTimeout);
    uiAfterUpdateTimeout = setTimeout(function() {
        executeCallbacks(uiAfterUpdateCallbacks);
    }, 200);
}

function notifyUiTabChange() {
    const newTab = get_uiCurrentTab();
    if (newTab && (newTab !== uiCurrentTab)) {
        uiCurrentTab = newTab;
        executeCallbacks(uiTabChangeCallbacks);
    }
}

function ensureTabChangeObserver() {
    const tabNav = gradioApp().querySelector('#tabs > .tab-wrapper, #tabs > .tab-nav');
    if (!tabNav) return;
    if (tabNav === uiTabNavObserved && uiTabNavObserved.isConnected !== false) return;
    if (uiTabNavObserver) {
        uiTabNavObserver.disconnect();
    }
    uiTabNavObserved = tabNav;
    uiTabNavObserver = new MutationObserver(function() {
        notifyUiTabChange();
    });
    uiTabNavObserver.observe(tabNav, {attributes: true, attributeFilter: ['class', 'aria-selected'], subtree: true});
}

var executedOnLoaded = false;

document.addEventListener("DOMContentLoaded", function() {
    var mutationObserver = new MutationObserver(function(m) {
        const hasRecords = Array.isArray(m) && m.length > 0;
        const relevant = hasRecords ? m.filter(r => !isIgnoredOverlayMutation(r)) : [];
        if (executedOnLoaded && hasRecords && relevant.length === 0) return;

        if (!executedOnLoaded && (gradioApp().querySelector('#txt2img_prompt') || gradioApp().querySelector('#footer'))) {
            executedOnLoaded = true;
            executeCallbacks(uiLoadedCallbacks);
            const app = gradioApp();
            for (const entry of elementMountedCallbacks) {
                if (!entry.initialized) {
                    entry.initialized = true;
                    sweepMountedEntry(entry, [app]);
                }
            }
        } else if (executedOnLoaded) {
            let hasInitializedEntries = false;
            let app = null;
            for (const entry of elementMountedCallbacks) {
                if (!entry.initialized) {
                    entry.initialized = true;
                    if (!app) app = gradioApp();
                    sweepMountedEntry(entry, [app]);
                } else {
                    hasInitializedEntries = true;
                }
            }
            if (hasInitializedEntries) {
                const addedRoots = collectAddedElementRoots(relevant);
                if (addedRoots.length > 0) {
                    executeElementMountedCallbacks(addedRoots);
                }
            }
        }

        executeCallbacks(uiUpdateCallbacks, relevant);
        scheduleAfterUiUpdateCallbacks();
        ensureTabChangeObserver();
        notifyUiTabChange();
    });
    mutationObserver.observe(gradioApp(), {childList: true, subtree: true});
});

/**
 * Add keyboard shortcuts:
 * Ctrl+Enter to start/restart a generation
 * Alt/Option+Enter to skip a generation
 * Esc to interrupt a generation
 */
var ctrlEnterObserver = null;

function isSubmitBoxButtonVisible(btn) {
    return Boolean(btn && btn.style && btn.style.display && btn.style.display !== 'none');
}

function handleShiftEnterQueueGuard(e) {
    const isEnter = e.key === 'Enter' || e.keyCode === 13;
    if (!isEnter || !e.shiftKey || e.ctrlKey || e.metaKey || e.altKey) return;

    const target = e.target;
    const promptBox = target && typeof target.closest === 'function'
        ? target.closest('[id$=_prompt]:not([id$=_neg_prompt])')
        : null;
    if (!promptBox) return;

    const tabname = promptBox.id ? promptBox.id.replace(/_prompt$/, '') : '';
    if (tabname && !generationTabs.includes(tabname)) return;

    const tabContent = get_uiCurrentTabContent();
    if (!tabContent) return;

    const interruptButton = tabContent.querySelector('button[id$=_interrupt]');
    const interruptingButton = tabContent.querySelector('button[id$=_interrupting]');
    const skipButton = tabContent.querySelector('button[id$=_skip]');

    const isBusy = isSubmitBoxButtonVisible(interruptButton)
        || isSubmitBoxButtonVisible(interruptingButton)
        || isSubmitBoxButtonVisible(skipButton)
        || (Boolean(tabname) && typeof _getActiveTaskSet === 'function' && _getActiveTaskSet(tabname).size > 0)
        || (Boolean(tabname) && typeof isTabGenerating === 'function' && isTabGenerating(tabname));
    if (!isBusy) return;

    const queueAllowed = typeof opts !== 'undefined' && Boolean(opts && opts.queue_generate_on_shift_enter);
    if (!queueAllowed) {
        e.preventDefault();
        if (typeof e.stopImmediatePropagation === 'function') e.stopImmediatePropagation();
        if (typeof e.stopPropagation === 'function') e.stopPropagation();
    }
}

document.addEventListener('keydown', handleShiftEnterQueueGuard, {capture: true});
document.addEventListener('keypress', handleShiftEnterQueueGuard, {capture: true});

document.addEventListener('keydown', function(e) {
    const isEnter = e.key === 'Enter' || e.keyCode === 13;
    const isCtrlKey = e.metaKey || e.ctrlKey;
    const isAltKey = e.altKey;
    const isEsc = e.key === 'Escape';

    const tabContent = get_uiCurrentTabContent();
    if (!tabContent) return;

    const generateButton = tabContent.querySelector('button[id$=_generate]');
    const interruptButton = tabContent.querySelector('button[id$=_interrupt]');
    const interruptingButton = tabContent.querySelector('button[id$=_interrupting]');
    const skipButton = tabContent.querySelector('button[id$=_skip]');

    if (isCtrlKey && isEnter && generateButton) {
        const interruptOnly = typeof opts !== "undefined" && opts.ctrl_enter_interrupt;
        if (interruptOnly && e.repeat) {
            e.preventDefault();
            return;
        }
        if (ctrlEnterObserver) {
            ctrlEnterObserver.disconnect();
            ctrlEnterObserver = null;
        }
        const interruptVisible = isSubmitBoxButtonVisible(interruptButton);
        const interruptingVisible = isSubmitBoxButtonVisible(interruptingButton);
        if (interruptVisible || interruptingVisible) {
            if (interruptOnly) {
                if (interruptVisible) interruptButton.click();
                e.preventDefault();
                return;
            }
            const observedButtons = [interruptButton, interruptingButton, skipButton].filter(Boolean);
            const allHidden = () => observedButtons.every(btn => !isSubmitBoxButtonVisible(btn));
            const observer = new MutationObserver((mutationList) => {
                for (const mutation of mutationList) {
                    if (mutation.type === 'attributes' && mutation.attributeName === 'style') {
                        if (allHidden()) {
                            observer.disconnect();
                            if (ctrlEnterObserver === observer) {
                                ctrlEnterObserver = null;
                            }
                            generateButton.click();
                            break;
                        }
                    }
                }
            });
            ctrlEnterObserver = observer;
            for (const btn of observedButtons) {
                observer.observe(btn, {attributes: true});
            }
            if (interruptVisible) {
                interruptButton.click();
            }
        } else {
            generateButton.click();
        }
        e.preventDefault();
    }

    if (isAltKey && isEnter && skipButton) {
        skipButton.click();
        e.preventDefault();
    }

    if (isEsc && interruptButton) {
        const globalPopup = document.querySelector('.global-popup');
        const lightboxModal = document.querySelector('#lightboxModal');
        if (!globalPopup || globalPopup.style.display === 'none') {
            if (document.activeElement === lightboxModal) return;
            if (interruptButton.style.display && interruptButton.style.display !== 'none') {
                interruptButton.click();
                e.preventDefault();
            }
        }
    }
});

/**
 * checks that a UI element is not in another hidden element or tab content
 */
function uiElementIsVisible(el) {
    if (el === document) {
        return true;
    }

    const computedStyle = getComputedStyle(el);
    const isVisible = computedStyle.display !== 'none';

    if (!isVisible) return false;
    return uiElementIsVisible(el.parentNode);
}

function uiElementInSight(el) {
    const clRect = el.getBoundingClientRect();
    const windowHeight = window.innerHeight;
    const isOnScreen = clRect.bottom > 0 && clRect.top < windowHeight;

    return isOnScreen;
}
