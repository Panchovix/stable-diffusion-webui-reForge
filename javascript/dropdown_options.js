(function() {
    const MARGIN = 12;
    const LISTBOX_SELECTOR = 'ul.option-list[role="listbox"], ul.options[role="listbox"]';

    function stripHash(s) {
        return s.replace(/\s*\[[0-9a-fA-F]{6,12}\]\s*$/, '');
    }

    function clampOptionsList(ul) {
        if (!ul || !ul.isConnected || !ul.matches(LISTBOX_SELECTOR)) return;
        const box = (ul.parentElement && ul.parentElement.classList.contains('options')) ? ul.parentElement : ul;
        box.style.left = '';
        box.style.right = '';
        const rect = box.getBoundingClientRect();
        if (!rect.width) return;

        let left = rect.left;
        const maxRight = window.innerWidth - MARGIN;
        if (rect.right > maxRight) {
            left = Math.max(MARGIN, maxRight - rect.width);
            box.style.left = `${left}px`;
            box.style.right = 'auto';
        } else if (rect.left < MARGIN) {
            box.style.left = `${MARGIN}px`;
            box.style.right = 'auto';
        }
    }

    function syncAndScrollDropdown(ul) {
        if (!ul || !ul.isConnected || !ul.matches(LISTBOX_SELECTOR)) return;

        if (!ul.dataset.reforgeScrollWatch) {
            ul.dataset.reforgeScrollWatch = '1';
            const markUserScrolled = () => {
                ul.dataset.reforgeUserScrolled = '1';
            };
            ul.addEventListener('wheel', markUserScrolled, {once: true, passive: true});
            ul.addEventListener('touchmove', markUserScrolled, {once: true, passive: true});
        }

        const wrap = ul.closest('.wrap');
        const input = wrap ? wrap.querySelector('input[role="combobox"]') : null;
        let sel = ul.querySelector('li.item.selected, li.item[aria-selected="true"]');

        if (!sel && input && input.value && input.value.trim() && (!wrap || !wrap.querySelector('.token'))) {
            const rawVal = input.value.trim();
            const stemVal = stripHash(rawVal);
            let exactMatch = null;
            let stemMatch = null;
            for (const li of ul.querySelectorAll('li.item[role="option"]')) {
                const optLabel = (li.getAttribute('aria-label') || li.textContent.replace(/^\s*✓\s*/, '')).trim();
                if (optLabel === rawVal) {
                    exactMatch = li;
                    break;
                }
                if (!stemMatch && stemVal && stripHash(optLabel) === stemVal) {
                    stemMatch = li;
                }
            }
            const matched = exactMatch || stemMatch;
            if (matched) {
                matched.classList.add('selected');
                matched.setAttribute('aria-selected', 'true');
                const inner = matched.querySelector('.inner-item');
                if (inner) inner.classList.remove('hide');
                sel = matched;
            }
        }

        if (sel && !ul.dataset.reforgeUserScrolled && ul.clientHeight > 0) {
            const targetTop = Math.max(0, sel.offsetTop - Math.max(0, (ul.clientHeight - sel.offsetHeight) / 2));
            ul.scrollTop = targetTop;
        }
    }

    function updateDropdown(ul) {
        clampOptionsList(ul);
        syncAndScrollDropdown(ul);
    }

    function scheduleUpdate(ul) {
        requestAnimationFrame(() => updateDropdown(ul));
        setTimeout(() => updateDropdown(ul), 45);
    }

    function observeDropdownMenus() {
        const observer = new MutationObserver((mutations) => {
            for (const m of mutations) {
                for (const node of m.addedNodes) {
                    if (node.nodeType !== Node.ELEMENT_NODE) continue;
                    if (node.matches && node.matches(LISTBOX_SELECTOR)) {
                        scheduleUpdate(node);
                    } else if (node.querySelectorAll) {
                        node.querySelectorAll(LISTBOX_SELECTOR).forEach(scheduleUpdate);
                    }
                }
            }
        });
        observer.observe(document.body, {childList: true, subtree: true});

        window.addEventListener('resize', () => {
            document.querySelectorAll(LISTBOX_SELECTOR).forEach(clampOptionsList);
        });
    }

    if (document.body) {
        observeDropdownMenus();
    } else {
        document.addEventListener('DOMContentLoaded', observeDropdownMenus, {once: true});
    }
})();
