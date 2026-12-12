let settingsExcludeTabsFromShowAll = {
    settings_tab_defaults: 1,
    settings_tab_sysinfo: 1,
    settings_tab_actions: 1,
    settings_tab_licenses: 1,
};

function settingsTabButtons() {
    return Array.from(gradioApp().querySelectorAll('#settings > .tab-wrapper > [role=tablist] > button:not(#settings_show_all_pages), #settings > div.tab-nav > button:not(#settings_show_all_pages)'));
}

function settingsTabPanelId(button) {
    return button.id.replace(/-button$/, "");
}

let settingsTabsMounted = null;
let settingsMountingTabs = false;

function settingsMountAllTabs() {
    if (settingsTabsMounted) return settingsTabsMounted;

    settingsTabsMounted = (async function() {
        const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
        const buttons = settingsTabButtons();
        const selected = buttons.find((button) => button.classList.contains("selected") || button.getAttribute("aria-selected") === "true");

        settingsMountingTabs = true;
        try {
            for (const button of buttons) {
                const panelId = settingsTabPanelId(button);
                const isMounted = () => Boolean(gradioApp().getElementById(panelId));
                if (isMounted()) continue;

                button.click();
                for (let i = 0; i < 25 && !isMounted(); i++) await wait(20);
            }
            selected?.click();
            await wait(50);
        } finally {
            settingsMountingTabs = false;
        }
    })();

    return settingsTabsMounted;
}

async function settingsShowAllTabs() {
    await settingsMountAllTabs();

    gradioApp().querySelectorAll('#settings > div[id^=settings_]').forEach(function(elem) {
        if (settingsExcludeTabsFromShowAll[elem.id]) return;

        elem.style.display = "block";
    });
}

function settingsShowOneTab() {
    const onePageBtn = gradioApp().querySelector('#settings_show_one_page');
    if (onePageBtn) onePageBtn.click();

    const selected = settingsTabButtons().find((button) => button.classList.contains("selected") || button.getAttribute("aria-selected") === "true");
    if (!selected) return;

    const selectedId = settingsTabPanelId(selected);
    gradioApp().querySelectorAll('#settings > div[id^=settings_]').forEach(function(elem) {
        elem.style.display = elem.id == selectedId ? "flex" : "none";
    });
}

var settingsSearchIsSetup = false;
function setupSettingsSearch() {
    var edit = gradioApp().querySelector('#settings_search');
    var editTextarea = gradioApp().querySelector('#settings_search input');
    var buttonShowAllPages = gradioApp().getElementById('settings_show_all_pages');
    var settings_tabs = gradioApp().querySelector('#settings > .tab-wrapper > [role=tablist], #settings div.tab-nav');
    if (settingsSearchIsSetup || !edit || !editTextarea || !buttonShowAllPages || !settings_tabs) return;
    settingsSearchIsSetup = true;

    onEdit('settingsSearch', editTextarea, 250, async function() {
        if ((editTextarea.value || "").trim() != "") {
            await settingsMountAllTabs();
        }
        var searchText = (editTextarea.value || "").trim().toLowerCase();
        var settingsEl = gradioApp().querySelector('#settings');
        if (settingsEl) {
            settingsEl.classList.toggle('settings-searching', searchText !== "");
        }

        gradioApp().querySelectorAll('#settings > div[id^=settings_] div[id^=column_settings_] > *').forEach(function(elem) {
            var visible = elem.textContent.trim().toLowerCase().indexOf(searchText) != -1;
            elem.style.display = visible ? "" : "none";
        });

        if (searchText != "") {
            settingsShowAllTabs();
        } else {
            settingsShowOneTab();
        }
    });

    initSettingsParamGroupSelectors();

    settings_tabs.insertBefore(edit, settings_tabs.firstChild);
    settings_tabs.appendChild(buttonShowAllPages);
    setupSettingsCategories();

    buttonShowAllPages.addEventListener("click", settingsShowAllTabs);
    settingsTabButtons().forEach(function(btn) {
        btn.addEventListener("click", function() {
            if (settingsMountingTabs) return;
            setTimeout(settingsShowOneTab, 0);
        });
    });
}

onUiLoaded(setupSettingsSearch);
if (typeof onElementMounted === "function") {
    onElementMounted('#settings_search input, #settings_show_all_pages, #settings > .tab-wrapper > [role=tablist]', setupSettingsSearch);
    onElementMounted('#settings > .tab-wrapper > [role=tablist] > button', setupSettingsCategories);
    onElementMounted('#setting_scheduler_params_selector, #setting_reforge_sampler_params_selector', initSettingsParamGroupSelectors);
}

function initSettingsParamGroupSelectors() {
    var dataEl = gradioApp().querySelector('#reforge_settings_param_groups');
    if (!dataEl || !dataEl.dataset || !dataEl.dataset.groups) return;
    var configs;
    try {
        configs = JSON.parse(dataEl.dataset.groups);
    } catch (e) {
        return;
    }

    Object.entries(configs).forEach(function([selectorId, groups]) {
        var selectorElem = gradioApp().getElementById(selectorId);
        if (!selectorElem || selectorElem.dataset.paramGroupInit === "1") return;
        selectorElem.dataset.paramGroupInit = "1";
        var container = selectorElem.closest('[id^="column_settings_"]') || selectorElem.parentElement;
        if (!container) return;

        var managedSet = new Set();
        Object.values(groups).forEach(function(keys) {
            keys.forEach(function(k) { managedSet.add('setting_' + k); });
        });

        var applyGroup = function() {
            var input = selectorElem.querySelector('input');
            var selected = input ? (input.value || '').trim() : '';
            var showAll = selected === 'All' || (!selected && !Object.keys(groups).length);
            var activeKeys = groups[selected];
            if (!showAll && !activeKeys) {
                var firstKey = Object.keys(groups)[0];
                activeKeys = firstKey ? groups[firstKey] : [];
            }
            var allowed = new Set((activeKeys || []).map(function(k) { return 'setting_' + k; }));
            managedSet.forEach(function(elemId) {
                var target = container.querySelector('[id="' + elemId + '"]') || gradioApp().getElementById(elemId);
                if (target) {
                    target.classList.toggle('settings-group-hidden', !showAll && !allowed.has(elemId));
                }
            });
        };

        var scheduleApply = function() {
            requestAnimationFrame(applyGroup);
            setTimeout(applyGroup, 20);
        };

        selectorElem.addEventListener('input', scheduleApply, true);
        selectorElem.addEventListener('change', scheduleApply, true);
        selectorElem.addEventListener('keyup', scheduleApply, true);
        document.addEventListener('click', function(e) {
            if (e.target && (selectorElem.contains(e.target) || e.target.closest('ul.option-list, ul.options, [role="listbox"], [role="option"]'))) {
                scheduleApply();
            }
        }, true);

        var obs = new MutationObserver(scheduleApply);
        obs.observe(selectorElem, {childList: true, subtree: true, characterData: true, attributes: true});
        applyGroup();
    });
}


function setupSettingsCategories() {
    if (!window.opts || !opts._categories) return;
    if (gradioApp().querySelector('#settings .settings-category')) return;

    var buttons = settingsTabButtons();
    if (!buttons.length) return;

    var sectionMap = {};
    buttons.forEach(function(x) {
        sectionMap[x.textContent.trim()] = x;
    });

    opts._categories.forEach(function(x) {
        var section = localization[x[0]] ?? x[0];
        var category = localization[x[1]] ?? x[1];

        var span = document.createElement('SPAN');
        span.textContent = category;
        span.className = 'settings-category';

        var sectionElem = sectionMap[section];
        if (!sectionElem) return;

        sectionElem.parentElement.insertBefore(span, sectionElem);
    });
}

onOptionsChanged(setupSettingsCategories);

