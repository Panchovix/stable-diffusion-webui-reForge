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
let settingsMountQueue = Promise.resolve();
let settingsSearchIndexCache = null;

function settingsStripHtml(html) {
    if (!html) return "";
    return String(html)
        .replace(/<[^>]*>/g, "")
        .replace(/&nbsp;/gi, " ")
        .replace(/&amp;/gi, "&")
        .replace(/&lt;/gi, "<")
        .replace(/&gt;/gi, ">")
        .replace(/&quot;/gi, '"')
        .replace(/&#39;/gi, "'");
}

function settingsPushSearchChunk(chunks, rawText, stripTags, locMap) {
    if (rawText === undefined || rawText === null) return;
    const rawStr = String(rawText);
    const text = stripTags ? settingsStripHtml(rawStr) : rawStr;
    const trimmed = text.trim();
    if (!trimmed) return;
    chunks.push(trimmed.toLowerCase());
    if (locMap) {
        const direct = locMap[trimmed] || locMap[text];
        if (typeof direct === "string" && direct.trim()) {
            chunks.push(direct.trim().toLowerCase());
        }
        if (stripTags && rawStr.indexOf("<") !== -1) {
            for (const part of rawStr.split(/<[^>]*>/g)) {
                const pTrim = settingsStripHtml(part).trim();
                if (pTrim && typeof locMap[pTrim] === "string" && locMap[pTrim].trim()) {
                    chunks.push(locMap[pTrim].trim().toLowerCase());
                }
            }
        }
    }
}

function buildSettingsSearchIndex() {
    const cfg = (typeof window !== "undefined" && window.gradio_config) || (typeof gradio_config !== "undefined" ? gradio_config : null);
    if (!cfg || !Array.isArray(cfg.components) || !cfg.layout) return null;

    const optsObj = (typeof opts !== "undefined" && opts) ? opts : (typeof window !== "undefined" ? window.opts : null);
    const hasComments = Boolean(optsObj && optsObj._comments_before && optsObj._comments_after);
    const locObj = (typeof window !== "undefined" && window.localization) || (typeof localization !== "undefined" ? localization : null);
    const locMap = (locObj && typeof locObj === "object" && Object.keys(locObj).length > 0) ? locObj : null;

    if (
        settingsSearchIndexCache
        && settingsSearchIndexCache.cfgRef === cfg
        && settingsSearchIndexCache.hasComments === hasComments
        && settingsSearchIndexCache.locRef === locMap
    ) {
        return settingsSearchIndexCache.index;
    }

    const compById = new Map();
    for (const comp of cfg.components) {
        if (comp && comp.id !== undefined) {
            compById.set(comp.id, comp);
        }
    }

    const index = new Map();

    function collectTexts(node, chunks) {
        if (!node) return;
        const comp = compById.get(node.id);
        if (comp && comp.props) {
            const p = comp.props;
            const elemId = typeof p.elem_id === "string" ? p.elem_id : "";
            if (elemId !== "settings_json" && elemId !== "reforge_settings_param_groups") {
                if (p.label) settingsPushSearchChunk(chunks, p.label, false, locMap);
                if (p.info) settingsPushSearchChunk(chunks, p.info, true, locMap);
                if (elemId) chunks.push(elemId.toLowerCase());
                if (typeof p.value === "string") {
                    settingsPushSearchChunk(chunks, p.value, true, locMap);
                } else if (Array.isArray(p.value)) {
                    for (const item of p.value) {
                        if (typeof item === "string" || typeof item === "number") {
                            settingsPushSearchChunk(chunks, String(item), false, locMap);
                        }
                    }
                }
                if (Array.isArray(p.choices)) {
                    for (const ch of p.choices) {
                        const lbl = Array.isArray(ch) ? ch[0] : ch;
                        if (lbl !== undefined && lbl !== null) {
                            settingsPushSearchChunk(chunks, String(lbl), false, locMap);
                        }
                    }
                }
                if (elemId.startsWith("setting_") && optsObj) {
                    const key = elemId.slice(8);
                    if (optsObj._comments_before && optsObj._comments_before[key]) {
                        settingsPushSearchChunk(chunks, optsObj._comments_before[key], true, locMap);
                    }
                    if (optsObj._comments_after && optsObj._comments_after[key]) {
                        settingsPushSearchChunk(chunks, optsObj._comments_after[key], true, locMap);
                    }
                }
            }
        }
        if (Array.isArray(node.children)) {
            for (const child of node.children) {
                collectTexts(child, chunks);
            }
        }
    }

    function walkLayout(node) {
        if (!node) return;
        const comp = compById.get(node.id);
        const elemId = comp && comp.props && comp.props.elem_id;
        if (comp && (comp.type === "tabitem" || comp.type === "tab") && typeof elemId === "string" && elemId.startsWith("settings_")) {
            if (!settingsExcludeTabsFromShowAll[elemId]) {
                const chunks = [];
                collectTexts(node, chunks);
                index.set(elemId, chunks);
            }
            return;
        }
        if (Array.isArray(node.children)) {
            for (const child of node.children) {
                walkLayout(child);
            }
        }
    }

    walkLayout(cfg.layout);
    settingsSearchIndexCache = {
        index,
        cfgRef: cfg,
        hasComments,
        locRef: locMap,
    };
    return index;
}

function settingsMountTabsSubset(panelIds, afterMount) {
    let panelSet = null;
    if (panelIds instanceof Set) {
        panelSet = panelIds;
    } else if (Array.isArray(panelIds)) {
        panelSet = new Set(panelIds);
    }

    settingsMountQueue = settingsMountQueue.then(async function() {
        const app = gradioApp();
        const allButtons = settingsTabButtons();
        const buttonsToMount = allButtons.filter(function(button) {
            const panelId = settingsTabPanelId(button);
            if (settingsExcludeTabsFromShowAll[panelId]) return false;
            if (panelSet && !panelSet.has(panelId)) return false;
            return !app.getElementById(panelId);
        });

        if (!buttonsToMount.length) {
            if (typeof afterMount === "function") {
                afterMount();
            }
            return;
        }

        const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
        const waitFrame = () => new Promise((resolve) => {
            if (typeof requestAnimationFrame === "function") {
                let done = false;
                const finish = () => {
                    if (!done) {
                        done = true;
                        resolve();
                    }
                };
                requestAnimationFrame(finish);
                setTimeout(finish, 50);
            } else {
                setTimeout(resolve, 0);
            }
        });

        const selected = allButtons.find((button) => button.classList.contains("selected") || button.getAttribute("aria-selected") === "true");
        const settingsEl = (typeof app.getElementById === "function" && app.getElementById("settings")) || app.querySelector("#settings");
        const prevMinHeight = settingsEl && settingsEl.style ? settingsEl.style.minHeight : "";

        if (settingsEl) {
            const rect = typeof settingsEl.getBoundingClientRect === "function" ? settingsEl.getBoundingClientRect() : null;
            if (rect && rect.height > 0 && settingsEl.style) {
                settingsEl.style.minHeight = Math.round(rect.height) + "px";
            }
            if (settingsEl.classList) {
                settingsEl.classList.add("settings-mounting");
            }
        }

        settingsMountingTabs = true;
        try {
            for (const button of buttonsToMount) {
                const panelId = settingsTabPanelId(button);
                const isMounted = () => Boolean(gradioApp().getElementById(panelId));
                if (isMounted()) continue;

                button.click();
                for (let i = 0; i < 25 && !isMounted(); i++) {
                    await wait(16);
                }
            }
            selected?.click();
            await waitFrame();
            if (typeof afterMount === "function") {
                afterMount();
            }
        } finally {
            settingsMountingTabs = false;
            if (settingsEl) {
                if (settingsEl.classList) {
                    settingsEl.classList.remove("settings-mounting");
                }
                if (settingsEl.style) {
                    settingsEl.style.minHeight = prevMinHeight;
                }
            }
        }
    });

    return settingsMountQueue;
}

function settingsMountAllTabs(afterMount) {
    settingsTabsMounted = settingsMountTabsSubset(null, afterMount);
    return settingsTabsMounted;
}

async function settingsShowAllTabs() {
    await settingsMountAllTabs(function() {
        gradioApp().querySelectorAll('#settings > div[id^=settings_]').forEach(function(elem) {
            if (settingsExcludeTabsFromShowAll[elem.id]) {
                elem.style.display = "none";
                return;
            }

            elem.style.display = "block";
        });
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

    let settingsSearchSeq = 0;

    function applySettingsSearchClear() {
        var settingsEl = gradioApp().querySelector('#settings');
        if (settingsEl && settingsEl.classList) {
            settingsEl.classList.remove('settings-searching');
        }
        gradioApp().querySelectorAll('#settings > div[id^=settings_] div[id^=column_settings_] > *').forEach(function(elem) {
            elem.style.display = "";
        });
        settingsShowOneTab();
    }

    function applySettingsSearchFilter(searchText) {
        if (typeof applySettingsHints === "function") {
            applySettingsHints();
        }
        var settingsEl = gradioApp().querySelector('#settings');
        if (settingsEl && settingsEl.classList) {
            settingsEl.classList.add('settings-searching');
        }
        gradioApp().querySelectorAll('#settings > div[id^=settings_]').forEach(function(panel) {
            if (settingsExcludeTabsFromShowAll[panel.id]) {
                panel.style.display = "none";
                return;
            }
            var panelHasVisibleMatch = false;
            panel.querySelectorAll('div[id^=column_settings_] > *').forEach(function(elem) {
                var textMatch = (elem.textContent || "").trim().toLowerCase().indexOf(searchText) !== -1;
                var idMatch = Boolean(elem.id && elem.id.toLowerCase().indexOf(searchText) !== -1);
                var visible = textMatch || idMatch;
                elem.style.display = visible ? "" : "none";
                if (visible) {
                    panelHasVisibleMatch = true;
                }
            });
            panel.style.display = panelHasVisibleMatch ? "block" : "none";
        });
    }

    async function runSettingsSearch() {
        const mySeq = ++settingsSearchSeq;
        const searchText = (editTextarea.value || "").trim().toLowerCase();

        if (searchText === "") {
            if (!settingsMountingTabs) {
                applySettingsSearchClear();
                return;
            }
            await settingsMountQueue;
            if (mySeq !== settingsSearchSeq) return;
            applySettingsSearchClear();
            return;
        }

        if (typeof ensureSettingsCommentsLoaded === "function") {
            ensureSettingsCommentsLoaded(function() {
                settingsSearchIndexCache = null;
                if ((editTextarea.value || "").trim() !== "") {
                    runSettingsSearch();
                }
            });
        }

        const idx = buildSettingsSearchIndex();
        let matchingPanelIds = null;
        if (idx && idx.size > 0) {
            matchingPanelIds = new Set();
            for (const [panelId, chunks] of idx.entries()) {
                if (chunks.some((chunk) => chunk.indexOf(searchText) !== -1)) {
                    matchingPanelIds.add(panelId);
                }
            }
            gradioApp().querySelectorAll('#settings > div[id^=settings_]').forEach(function(panel) {
                if (!settingsExcludeTabsFromShowAll[panel.id] && (panel.textContent || "").toLowerCase().indexOf(searchText) !== -1) {
                    matchingPanelIds.add(panel.id);
                }
            });
            for (const btn of settingsTabButtons()) {
                const panelId = settingsTabPanelId(btn);
                if (!settingsExcludeTabsFromShowAll[panelId] && !idx.has(panelId)) {
                    matchingPanelIds.add(panelId);
                }
            }
        }

        await settingsMountTabsSubset(matchingPanelIds, function() {
            if (mySeq !== settingsSearchSeq) return;
            const latestText = (editTextarea.value || "").trim().toLowerCase();
            if (latestText === "") {
                applySettingsSearchClear();
            } else {
                applySettingsSearchFilter(latestText);
            }
        });
    }

    const hadFocus = document.activeElement === editTextarea;
    const selStart = hadFocus ? editTextarea.selectionStart : null;
    const selEnd = hadFocus ? editTextarea.selectionEnd : null;
    const preTyped = editTextarea.value || "";

    onEdit('settingsSearch', editTextarea, 250, runSettingsSearch);

    initSettingsParamGroupSelectors();

    settings_tabs.insertBefore(edit, settings_tabs.firstChild);
    settings_tabs.appendChild(buttonShowAllPages);
    setupSettingsCategories();

    if (hadFocus && document.activeElement !== editTextarea) {
        editTextarea.focus({ preventScroll: true });
        if (typeof selStart === "number" && typeof selEnd === "number") {
            try {
                editTextarea.setSelectionRange(selStart, selEnd);
            } catch (e) {}
        }
    }
    if (preTyped.trim() !== "") {
        runSettingsSearch();
    }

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

