/* global gradioApp, onElementMounted, onOptionsChanged, onAfterUiUpdate, opts */
(() => {
    let button, count, size, originalLabel;
    function update() {
        if (!button || !count || !size) return;
        const total = opts.txt2img_upscale_single_batch === false ? Number(count.value) * Number(size.value) : 1;
        const shown = Number.isInteger(total) && total > 1 ? String(total) : "";
        if ((button.dataset.variants || "") === shown) return;
        if (shown) {
            button.dataset.variants = shown;
            button.setAttribute("aria-label", "Upscale selected image (" + shown + " variants)");
        } else {
            delete button.dataset.variants;
            if (originalLabel === null) button.removeAttribute("aria-label");
            else button.setAttribute("aria-label", originalLabel);
        }
    }

    onElementMounted("#txt2img_upscale", el => {
        button = el;
        originalLabel = el.getAttribute("aria-label");
        el.addEventListener("focus", update);
        el.addEventListener("pointerenter", update);
        update();
    });
    for (const id of ["txt2img_batch_count", "txt2img_batch_size"]) {
        onElementMounted("#" + id + " input[type=range]", el => {
            el.addEventListener("input", () => requestAnimationFrame(update));
        });
        onElementMounted("#" + id + " input[type=number]", el => {
            if (id === "txt2img_batch_count") count = el;
            else size = el;
            el.addEventListener("input", update);
            el.addEventListener("change", update);
            update();
        });
    }
    onOptionsChanged(update);
    // Presets and infotext can update both sliders without a native input event.
    onAfterUiUpdate(() => {
        if (opts.txt2img_upscale_single_batch === false) update();
    });
})();
