// attaches listeners to the galleries of the generation tabs to update displayed generation param text when the image changes

let generationGalleries = {}, modal = undefined;
onAfterUiUpdate(function() {
    for (const tab_name of generationTabs) {
        if (!generationGalleries[tab_name]) {
            generationGalleries[tab_name] = attachGalleryListeners(tab_name);
        }
    }
    if (!modal) {
        modal = gradioApp().getElementById('lightboxModal');
        modalObserver.observe(modal, {attributes: true, attributeFilter: ['style']});
    }
});

let modalObserver = new MutationObserver(function(mutations) {
    mutations.forEach(function(mutationRecord) {
        let selectedTab = get_uiCurrentGenerationTab();
        if (mutationRecord.target.style.display === 'none' && selectedTab) {
            gradioApp().getElementById(selectedTab + "_generation_info_button")?.click();
        }
    });
});

function attachGalleryListeners(tab_name) {
    var gallery = gradioApp().querySelector('#' + tab_name + '_gallery');
    gallery?.addEventListener('click', () => gradioApp().getElementById(tab_name + "_generation_info_button")?.click());
    gallery?.addEventListener('keydown', (e) => {
        if (e.keyCode == 37 || e.keyCode == 39) { // left or right arrow
            gradioApp().getElementById(tab_name + "_generation_info_button")?.click();
        }
    });
    return gallery;
}
