(function() {
    const MARGIN = 12;

    function clampOptionsList(ul) {
        if (!ul || !ul.isConnected || !ul.matches('ul.option-list[role="listbox"], ul.options[role="listbox"]')) return;
        ul.style.left = '';
        ul.style.right = '';
        const rect = ul.getBoundingClientRect();
        if (!rect.width) return;

        let left = rect.left;
        const maxRight = window.innerWidth - MARGIN;
        if (rect.right > maxRight) {
            left = Math.max(MARGIN, maxRight - rect.width);
            ul.style.left = `${left}px`;
            ul.style.right = 'auto';
        } else if (rect.left < MARGIN) {
            ul.style.left = `${MARGIN}px`;
            ul.style.right = 'auto';
        }
    }

    function scheduleClamp(ul) {
        requestAnimationFrame(() => clampOptionsList(ul));
    }

    function observeDropdownMenus() {
        const observer = new MutationObserver((mutations) => {
            for (const m of mutations) {
                for (const node of m.addedNodes) {
                    if (node.nodeType !== Node.ELEMENT_NODE) continue;
                    if (node.matches && node.matches('ul.option-list[role="listbox"], ul.options[role="listbox"]')) {
                        scheduleClamp(node);
                    } else if (node.querySelectorAll) {
                        node.querySelectorAll('ul.option-list[role="listbox"], ul.options[role="listbox"]').forEach(scheduleClamp);
                    }
                }
            }
        });
        observer.observe(document.body, {childList: true, subtree: true});

        window.addEventListener('resize', () => {
            document.querySelectorAll('ul.option-list[role="listbox"], ul.options[role="listbox"]').forEach(clampOptionsList);
        });
    }

    if (document.body) {
        observeDropdownMenus();
    } else {
        document.addEventListener('DOMContentLoaded', observeDropdownMenus, {once: true});
    }
})();
