// attaches listeners to the galleries of the generation tabs to update displayed generation param text when the image changes

let generationGalleries = {}, modal = undefined;
let generationInfoRafs = {}, generationInfoTimers = {};

const GALLERY_NAV_KEYS = new Set(['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Escape']);
const GALLERY_NAV_KEYCODES = new Set([37, 38, 39, 40, 27]);

function scheduleGenerationInfoUpdate(tab_name) {
    if (!tab_name) {
        return;
    }
    if (generationInfoRafs[tab_name] != null) {
        if (typeof cancelAnimationFrame === "function") {
            cancelAnimationFrame(generationInfoRafs[tab_name]);
        }
        delete generationInfoRafs[tab_name];
    }
    if (generationInfoTimers[tab_name] != null) {
        clearTimeout(generationInfoTimers[tab_name]);
        delete generationInfoTimers[tab_name];
    }
    const scheduleFrame = typeof requestAnimationFrame === "function"
        ? requestAnimationFrame
        : function(fn) { return setTimeout(fn, 0); };
    generationInfoRafs[tab_name] = scheduleFrame(function() {
        delete generationInfoRafs[tab_name];
        generationInfoTimers[tab_name] = setTimeout(function() {
            delete generationInfoTimers[tab_name];
            gradioApp().getElementById(tab_name + "_generation_info_button")?.click();
        }, 0);
    });
}

onAfterUiUpdate(function() {
    for (const tab_name of generationTabs) {
        if (!generationGalleries[tab_name] || !generationGalleries[tab_name].isConnected) {
            generationGalleries[tab_name] = attachGalleryListeners(tab_name);
        }
    }
    if (!modal || !modal.isConnected) {
        modal = gradioApp().getElementById('lightboxModal');
        if (modal && !modal._reforgeGenParamsModalObserved) {
            modal._reforgeGenParamsModalObserved = true;
            modalObserver.observe(modal, {attributes: true, attributeFilter: ['style']});
        }
    }
});

if (typeof onElementMounted === "function") {
    for (const tab_name of generationTabs) {
        onElementMounted('#' + tab_name + '_gallery', function(gallery) {
            generationGalleries[tab_name] = attachGalleryListeners(tab_name, gallery);
        });
    }
}

let modalObserver = new MutationObserver(function(mutations) {
    mutations.forEach(function(mutationRecord) {
        let selectedTab = get_uiCurrentGenerationTab();
        if (mutationRecord.target.style.display === 'none' && selectedTab) {
            scheduleGenerationInfoUpdate(selectedTab);
        }
    });
});

function attachGalleryListeners(tab_name, gallery) {
    gallery = gallery || gradioApp().querySelector('#' + tab_name + '_gallery');
    if (!gallery) {
        return null;
    }
    if (!gallery._reforgeGenParamsBound) {
        gallery._reforgeGenParamsBound = true;
        gallery.addEventListener('click', () => scheduleGenerationInfoUpdate(tab_name));
        gallery.addEventListener('keydown', (e) => {
            if (GALLERY_NAV_KEYS.has(e.key) || GALLERY_NAV_KEYCODES.has(e.keyCode)) {
                scheduleGenerationInfoUpdate(tab_name);
            }
        });
    }
    return gallery;
}
