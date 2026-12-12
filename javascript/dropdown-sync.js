(function() {
    "use strict";

    function findDropdownContainer(el) {
        if (!el || !el.closest) return null;
        return el.closest(".wrap, .wrap-inner, .gradio-dropdown") || el.parentElement;
    }

    function isMultiSelectDropdown(wrapEl, inputEl) {
        if (!wrapEl && !inputEl) return false;
        if (inputEl && inputEl.getAttribute("aria-multiselectable") === "true") return true;
        if (wrapEl && (wrapEl.classList.contains("multiselect") || wrapEl.querySelector(".token"))) return true;
        return false;
    }

    function reconcileDropdownOptions(wrapEl, inputEl) {
        if (!wrapEl || !inputEl) return;
        if (isMultiSelectDropdown(wrapEl, inputEl)) return;
        const listEl = wrapEl.querySelector("ul.option-list, ul.options");
        if (!listEl) return;
        const targetLabel = (inputEl.dataset && inputEl.dataset.committedValue) ? inputEl.dataset.committedValue : (inputEl.value || "").trim();
        if (!targetLabel) return;

        const items = listEl.querySelectorAll("li.item");
        if (!items || !items.length) return;

        let matched = null;
        for (let i = 0; i < items.length; i++) {
            const aria = items[i].getAttribute("aria-label");
            if (aria === targetLabel) {
                matched = items[i];
                break;
            }
        }
        if (!matched) return;

        const matchedSpan = matched.querySelector("span.inner-item");
        if (!matchedSpan || !matchedSpan.classList.contains("hide")) {
            return;
        }

        for (let i = 0; i < items.length; i++) {
            const span = items[i].querySelector("span.inner-item");
            if (!span) continue;
            if (items[i] === matched) {
                span.classList.remove("hide");
            } else {
                span.classList.add("hide");
            }
        }

        try {
            if (listEl.scrollHeight > listEl.clientHeight) {
                listEl.scrollTop = Math.max(0, matched.offsetTop - Math.floor(listEl.clientHeight / 3));
            }
        } catch (_err) {}
    }

    function captureCommittedValue(inputEl) {
        if (!inputEl || inputEl.getAttribute("role") !== "listbox") return;
        const wrapEl = findDropdownContainer(inputEl);
        if (isMultiSelectDropdown(wrapEl, inputEl)) return;
        if (inputEl.getAttribute("aria-expanded") !== "true") {
            inputEl.dataset.committedValue = (inputEl.value || "").trim();
        }
    }

    function attachObserver() {
        const root = (typeof gradioApp === "function" ? gradioApp() : null) || document.body;
        if (!root) return;

        root.addEventListener("pointerdown", function(ev) {
            const inputEl = ev.target && ev.target.closest ? ev.target.closest("input[role='listbox']") : null;
            if (inputEl) captureCommittedValue(inputEl);
        }, true);

        root.addEventListener("focusin", function(ev) {
            const inputEl = ev.target && ev.target.closest ? ev.target.closest("input[role='listbox']") : null;
            if (inputEl) captureCommittedValue(inputEl);
        }, true);

        root.addEventListener("mousedown", function(ev) {
            const itemEl = ev.target && ev.target.closest ? ev.target.closest("ul.option-list li.item, ul.options li.item") : null;
            if (!itemEl) return;
            const wrapEl = findDropdownContainer(itemEl);
            const inputEl = wrapEl ? wrapEl.querySelector("input[role='listbox']") : null;
            if (isMultiSelectDropdown(wrapEl, inputEl)) return;
            const aria = itemEl.getAttribute("aria-label");
            if (inputEl && aria !== null) {
                inputEl.dataset.committedValue = aria.trim();
            }
        }, true);

        const observer = new MutationObserver(function(mutations) {
            for (let i = 0; i < mutations.length; i++) {
                const m = mutations[i];
                if (m.type === "attributes" && m.attributeName === "aria-expanded") {
                    const inputEl = m.target;
                    if (inputEl.getAttribute("role") === "listbox") {
                        const wrapEl = findDropdownContainer(inputEl);
                        if (isMultiSelectDropdown(wrapEl, inputEl)) {
                            delete inputEl.dataset.committedValue;
                        } else if (inputEl.getAttribute("aria-expanded") === "true") {
                            requestAnimationFrame(function() {
                                reconcileDropdownOptions(wrapEl, inputEl);
                            });
                        } else {
                            delete inputEl.dataset.committedValue;
                        }
                    }
                    continue;
                }
                if (m.type === "childList" && m.addedNodes && m.addedNodes.length) {
                    for (let j = 0; j < m.addedNodes.length; j++) {
                        const node = m.addedNodes[j];
                        if (!node || node.nodeType !== 1) continue;
                        const listEl = node.matches && (node.matches("ul.option-list") || node.matches("ul.options")) ? node : (node.querySelector ? node.querySelector("ul.option-list, ul.options") : null);
                        if (!listEl) continue;
                        const wrapEl = findDropdownContainer(listEl);
                        const inputEl = wrapEl ? wrapEl.querySelector("input[role='listbox']") : null;
                        if (inputEl) {
                            requestAnimationFrame(function() {
                                reconcileDropdownOptions(wrapEl, inputEl);
                            });
                        }
                    }
                }
            }
        });

        observer.observe(root, {
            childList: true,
            subtree: true,
            attributes: true,
            attributeFilter: ["aria-expanded"],
        });
    }

    if (typeof onUiLoaded === "function") {
        onUiLoaded(attachObserver);
    } else if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", attachObserver);
    } else {
        attachObserver();
    }
})();
