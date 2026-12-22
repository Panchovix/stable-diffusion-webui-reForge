function inputAccordionChecked(id, checked) {
    var accordion = gradioApp().getElementById(id);
    if (!accordion || !accordion.visibleCheckbox) return;
    var next = Boolean(checked);
    if (accordion.syncVisibleFromBackend) {
        accordion.syncVisibleFromBackend(next);
        return;
    }
    if (accordion.visibleCheckbox.checked === next) return;
    accordion.visibleCheckbox.checked = next;
    accordion.onVisibleCheckboxChange();
}

function setupAccordion(accordion, attempts = 100) {
    var labelWrap = accordion.querySelector(':scope > .label-wrap') || accordion.querySelector('.label-wrap');
    var gradioCheckbox = gradioApp().querySelector('#' + accordion.id + "-checkbox input");
    if (!labelWrap || !gradioCheckbox) {
        if (attempts > 0) setTimeout(() => setupAccordion(accordion, attempts - 1), 50);
        return;
    }
    if (accordion.visibleCheckbox) return;
    var extra = gradioApp().querySelector('#' + accordion.id + "-extra");
    var span = labelWrap.querySelector('span');
    if (!span) return;
    var linked = !accordion.classList.contains('input-accordion-unlinked');

    var isOpen = function() {
        return labelWrap.classList.contains('open');
    };

    var lastOpen = isOpen();
    var restoring = false;
    var observerAccordionOpen = new MutationObserver(function() {
        var open = isOpen();
        if (lastOpen === open) return;
        lastOpen = open;
        accordion.classList.toggle('input-accordion-open', open);
        if (linked && !restoring) {
            accordion.visibleCheckbox.checked = open;
            accordion.onVisibleCheckboxChange();
        }
        restoring = false;
    });
    observerAccordionOpen.observe(labelWrap, {attributes: true, attributeFilter: ['class']});

    if (extra) {
        labelWrap.insertBefore(extra, labelWrap.lastElementChild);
    }

    accordion.onChecked = function(checked) {
        if (isOpen() != checked) {
            labelWrap.click();
        }
    };

    var visibleCheckbox = document.createElement('INPUT');
    visibleCheckbox.type = 'checkbox';
    visibleCheckbox.checked = linked ? isOpen() : Boolean(gradioCheckbox.checked);
    visibleCheckbox.id = accordion.id + "-visible-checkbox";
    visibleCheckbox.className = gradioCheckbox.className + " input-accordion-checkbox";
    span.insertBefore(visibleCheckbox, span.firstChild);

    accordion.visibleCheckbox = visibleCheckbox;
    accordion.onVisibleCheckboxChange = function() {
        if (linked && isOpen() != visibleCheckbox.checked) {
            labelWrap.click();
        }

        gradioCheckbox.checked = visibleCheckbox.checked;
        updateInput(gradioCheckbox);
    };
    accordion.syncVisibleFromBackend = function(checked) {
        var next = Boolean(checked);
        var changed = visibleCheckbox.checked !== next;
        visibleCheckbox.checked = next;
        if (linked && accordion.extensionPanelOpen === undefined && isOpen() != next) {
            labelWrap.click();
        }
        if (gradioCheckbox.checked !== next) {
            gradioCheckbox.checked = next;
        }
        if (changed) {
            visibleCheckbox.dispatchEvent(new CustomEvent('input-accordion-sync', {detail: {checked: next}}));
        }
    };

    visibleCheckbox.addEventListener('click', function(event) {
        linked = false;
        event.stopPropagation();
    });
    visibleCheckbox.addEventListener('input', accordion.onVisibleCheckboxChange);

    // Restoring the layout must never write to the underlying feature checkbox.
    accordion.restorePanelOpen = function(open) {
        if (isOpen() !== open) {
            restoring = true;
            labelWrap.click();
        }
    };
    if (accordion.extensionPanelOpen !== undefined) accordion.restorePanelOpen(accordion.extensionPanelOpen);
}

// Only the presentation changes. Pasting parameters can still check a hidden Refiner.
onOptionsChanged(function() {
    document.documentElement.classList.toggle("hide-inactive-refiner", opts.show_refiner === false);
});

onUiLoaded(function() {
    for (var accordion of gradioApp().querySelectorAll('.input-accordion')) {
        setupAccordion(accordion);
    }
});

if (typeof onElementMounted === "function") {
    onElementMounted('.input-accordion', setupAccordion);
}
