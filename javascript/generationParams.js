// attaches listeners to the galleries of the generation tabs to update displayed generation param text when the image changes
// and auto-selects newly generated gallery items according to opts.gallery_auto_select

let generationGalleries = {}, modal = undefined;
let generationInfoRafs = {}, generationInfoTimers = {};
let galleryAutoSelectRafs = {}, galleryAutoSelectTimers = {};
let pendingGalleryUpscaleIndices = {};
let galleryItemStampSeq = 0;

const GALLERY_NAV_KEYS = new Set(['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Escape']);
const GALLERY_NAV_KEYCODES = new Set([37, 38, 39, 40, 27]);

const GALLERY_AUTO_SELECT_FIRST_IMAGE = "First individual image";
const GALLERY_AUTO_SELECT_FIRST_ITEM = "First gallery item (grid if enabled)";
const GALLERY_AUTO_SELECT_GRID = "Stay in grid view";

function getGalleryAutoSelectTabs() {
    const base = (typeof generationTabs !== "undefined" && Array.isArray(generationTabs))
        ? generationTabs
        : ["txt2img", "img2img", "video", "audio"];
    return base.includes("extras") ? base : [...base, "extras"];
}

function setPendingGalleryUpscaleIndex(tab_name, index) {
    if (!tab_name) {
        return;
    }
    if (index === null || index === undefined) {
        pendingGalleryUpscaleIndices[tab_name] = null;
        return;
    }
    const parsed = Number(index);
    pendingGalleryUpscaleIndices[tab_name] = Number.isFinite(parsed) ? parsed : null;
}

function getGalleryAutoSelectMode() {
    const raw = (typeof opts !== "undefined" && opts && opts.gallery_auto_select)
        ? String(opts.gallery_auto_select)
        : GALLERY_AUTO_SELECT_FIRST_IMAGE;
    if (
        raw === GALLERY_AUTO_SELECT_FIRST_IMAGE ||
        raw === GALLERY_AUTO_SELECT_FIRST_ITEM ||
        raw === GALLERY_AUTO_SELECT_GRID
    ) {
        return raw;
    }
    return GALLERY_AUTO_SELECT_FIRST_IMAGE;
}

function getGalleryGridButtons(gallery) {
    if (!gallery || typeof gallery.querySelectorAll !== "function") {
        return [];
    }
    return Array.from(gallery.querySelectorAll('.grid-container .thumbnail-item.thumbnail-lg'));
}

function computeGalleryMediaSignature(gallery) {
    const gridButtons = getGalleryGridButtons(gallery);
    if (!gridButtons.length) {
        return "";
    }
    const parts = [];
    for (let i = 0; i < gridButtons.length; i++) {
        const btn = gridButtons[i];
        const img = typeof btn.querySelector === "function" ? btn.querySelector('img') : null;
        if (img) {
            const src = (typeof img.getAttribute === "function" ? img.getAttribute('src') : null) || img.src || '';
            if (!src) {
                return null;
            }
            parts.push('i:' + src);
            continue;
        }
        const video = typeof btn.querySelector === "function" ? btn.querySelector('video') : null;
        if (video) {
            if (!btn._reforgeMediaStamp) {
                const vsrc = (typeof video.getAttribute === "function" ? video.getAttribute('src') : null) || video.src || '';
                btn._reforgeMediaStamp = (vsrc && !vsrc.startsWith('blob:'))
                    ? ('v:' + vsrc)
                    : ('vn:' + (++galleryItemStampSeq));
            }
            parts.push(btn._reforgeMediaStamp);
            continue;
        }
        if (!btn._reforgeMediaStamp) {
            btn._reforgeMediaStamp = 'n:' + (++galleryItemStampSeq);
        }
        parts.push(btn._reforgeMediaStamp);
    }
    return parts.join('\n');
}

function readFirstImageIndex(tab_name, itemCount) {
    const app = gradioApp();
    if (!app || typeof app.querySelector !== "function") {
        return 0;
    }
    const genInfoEl = app.querySelector(
        '#generation_info_' + tab_name + ' textarea, #generation_info_' + tab_name + ' input'
    );
    const raw = genInfoEl && typeof genInfoEl.value === "string" ? genInfoEl.value.trim() : "";
    if (!raw) {
        return 0;
    }
    try {
        const parsed = JSON.parse(raw);
        const idx = Number(parsed && parsed.index_of_first_image);
        if (Number.isInteger(idx) && idx >= 0 && idx < itemCount) {
            return idx;
        }
    } catch (e) {
        // Ignore non-JSON generation info (e.g. extras)
    }
    return 0;
}

function applyGalleryAutoSelect(tab_name, gallery) {
    if (!tab_name) {
        return;
    }
    gallery = (gallery && gallery.isConnected)
        ? gallery
        : gradioApp().querySelector('#' + tab_name + '_gallery');
    if (!gallery) {
        return;
    }
    const sig = computeGalleryMediaSignature(gallery);
    if (sig === null) {
        return;
    }
    if (sig === "") {
        gallery._reforgeLastMediaSig = "";
        return;
    }
    if (sig === gallery._reforgeLastMediaSig) {
        return;
    }
    gallery._reforgeLastMediaSig = sig;

    const pendingUpscale = Object.prototype.hasOwnProperty.call(pendingGalleryUpscaleIndices, tab_name)
        ? pendingGalleryUpscaleIndices[tab_name]
        : null;
    pendingGalleryUpscaleIndices[tab_name] = null;

    const mode = getGalleryAutoSelectMode();
    if (mode === GALLERY_AUTO_SELECT_GRID) {
        if (typeof gallery.querySelector === "function" && gallery.querySelector('.preview')) {
            const closeBtn = gallery.querySelector(
                '.preview button[aria-label="Close"], .preview button[title="Close"]'
            );
            closeBtn?.click();
            scheduleGenerationInfoUpdate(tab_name);
        }
        return;
    }

    const gridButtons = getGalleryGridButtons(gallery);
    const itemCount = gridButtons.length;
    if (!itemCount) {
        return;
    }

    let targetIndex = 0;
    if (pendingUpscale !== null && pendingUpscale !== undefined && Number.isFinite(pendingUpscale)) {
        const baseIdx = pendingUpscale >= 0 ? pendingUpscale : readFirstImageIndex(tab_name, itemCount);
        const inset = typeof opts !== "undefined" && opts && Boolean(opts.hires_button_gallery_inset);
        targetIndex = Math.max(0, Math.min(inset ? (baseIdx + 1) : baseIdx, itemCount - 1));
    } else if (mode === GALLERY_AUTO_SELECT_FIRST_IMAGE) {
        targetIndex = readFirstImageIndex(tab_name, itemCount);
    } else {
        targetIndex = 0;
    }

    const previewEl = typeof gallery.querySelector === "function" ? gallery.querySelector('.preview') : null;
    if (!previewEl) {
        gridButtons[targetIndex]?.click();
    } else {
        const smallButtons = gallery.querySelectorAll('.thumbnails > .thumbnail-item.thumbnail-small');
        if (smallButtons && smallButtons.length > targetIndex) {
            if (!smallButtons[targetIndex].classList.contains('selected')) {
                smallButtons[targetIndex].click();
            }
        } else {
            gridButtons[targetIndex]?.click();
        }
    }
    scheduleGenerationInfoUpdate(tab_name);
}

function scheduleGalleryAutoSelectCheck(tab_name, gallery) {
    if (!tab_name) {
        return;
    }
    if (galleryAutoSelectRafs[tab_name] != null) {
        if (typeof cancelAnimationFrame === "function") {
            cancelAnimationFrame(galleryAutoSelectRafs[tab_name]);
        }
        delete galleryAutoSelectRafs[tab_name];
    }
    if (galleryAutoSelectTimers[tab_name] != null) {
        clearTimeout(galleryAutoSelectTimers[tab_name]);
        delete galleryAutoSelectTimers[tab_name];
    }
    const scheduleFrame = typeof requestAnimationFrame === "function"
        ? requestAnimationFrame
        : function(fn) { return setTimeout(fn, 0); };
    galleryAutoSelectRafs[tab_name] = scheduleFrame(function() {
        delete galleryAutoSelectRafs[tab_name];
        galleryAutoSelectTimers[tab_name] = setTimeout(function() {
            delete galleryAutoSelectTimers[tab_name];
            applyGalleryAutoSelect(tab_name, gallery);
        }, 0);
    });
}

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
    for (const tab_name of getGalleryAutoSelectTabs()) {
        if (!generationGalleries[tab_name] || !generationGalleries[tab_name].isConnected) {
            generationGalleries[tab_name] = attachGalleryListeners(tab_name);
        } else {
            const gallery = generationGalleries[tab_name];
            const sig = computeGalleryMediaSignature(gallery);
            if (sig !== null && sig !== gallery._reforgeLastMediaSig) {
                scheduleGalleryAutoSelectCheck(tab_name, gallery);
            }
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
    for (const tab_name of getGalleryAutoSelectTabs()) {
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
    if (!gallery._reforgeAutoSelectObserver && typeof MutationObserver === "function") {
        const observer = new MutationObserver(function() {
            scheduleGalleryAutoSelectCheck(tab_name, gallery);
        });
        observer.observe(gallery, {
            childList: true,
            subtree: true,
            attributes: true,
            attributeFilter: ['src'],
        });
        gallery._reforgeAutoSelectObserver = observer;
    }
    const sig = computeGalleryMediaSignature(gallery);
    if (sig === "") {
        gallery._reforgeLastMediaSig = "";
    } else if (sig !== null && sig !== gallery._reforgeLastMediaSig) {
        scheduleGalleryAutoSelectCheck(tab_name, gallery);
    }
    return gallery;
}
