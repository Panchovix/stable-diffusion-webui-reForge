(function () {
    const cnetModalRegisteredElements = new Set();

    function hasControlNetMutation(mutations) {
        if (!Array.isArray(mutations)) return true;
        for (const record of mutations) {
            if (record.target && record.target.nodeType === 1 && record.target.closest && record.target.closest('#controlnet')) {
                return true;
            }
            if (!record.addedNodes) continue;
            for (const n of record.addedNodes) {
                if (n.nodeType !== 1) continue;
                if (
                    n.id === 'controlnet' ||
                    (n.classList && (
                        n.classList.contains('cnet-modal-open') ||
                        n.classList.contains('cnet-modal-close') ||
                        n.classList.contains('cnet-input-image-group')
                    )) ||
                    (n.closest && n.closest('#controlnet')) ||
                    (n.querySelector && n.querySelector('#controlnet, .cnet-modal-open, .cnet-modal-close'))
                ) {
                    return true;
                }
            }
        }
        return false;
    }

    function initControlNetModals(mutations) {
        if (!hasControlNetMutation(mutations)) return;

        // Get all the buttons that open a modal
        const btns = gradioApp().querySelectorAll(".cnet-modal-open");

        // Get all the <span> elements that close a modal
        const spans = document.querySelectorAll(".cnet-modal-close");

        // For each button, add a click event listener that opens the corresponding modal
        btns.forEach((btn) => {
            if (cnetModalRegisteredElements.has(btn)) return;
            cnetModalRegisteredElements.add(btn);

            const modalId = btn.id.replace('cnet-modal-open-', '');
            const modal = document.getElementById("cnet-modal-" + modalId);
            btn.addEventListener('click', () => {
                modal.style.display = "block";
            });
        });

        // For each <span> element, add a click event listener that closes the corresponding modal
        spans.forEach((span) => {
            if (cnetModalRegisteredElements.has(span)) return;
            cnetModalRegisteredElements.add(span);

            const modal = span.parentNode;
            span.addEventListener('click', () => {
                modal.style.display = "none";
            });
        });
    }

    if (typeof onUiLoaded === 'function') {
        onUiLoaded(initControlNetModals);
    }
    onUiUpdate(initControlNetModals);
})();
