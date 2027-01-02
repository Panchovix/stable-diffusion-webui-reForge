// various functions for interaction with ui.py not large enough to warrant putting them in separate files

function set_theme(theme) {
    var gradioURL = window.location.href;
    if (!gradioURL.includes('?__theme=')) {
        window.location.replace(gradioURL + '?__theme=' + theme);
    }
}

function all_gallery_buttons() {
    var allGalleryButtons = gradioApp().querySelectorAll('.tabitem[style*="display: flex"] div[id$=_gallery].gradio-gallery .thumbnails > .thumbnail-item.thumbnail-small, .tabitem:not([style*="display: none"]) div[id$=_gallery].gradio-gallery .thumbnails > .thumbnail-item.thumbnail-small, [style="display: block;"].tabitem div[id$=_gallery].gradio-gallery .thumbnails > .thumbnail-item.thumbnail-small');
    var visibleGalleryButtons = [];
    allGalleryButtons.forEach(function(elem) {
        if (elem.parentElement.offsetParent) {
            visibleGalleryButtons.push(elem);
        }
    });
    return visibleGalleryButtons;
}

function selected_gallery_button() {
    return all_gallery_buttons().find(elem => elem.classList.contains('selected')) ?? null;
}

function selected_gallery_index() {
    return all_gallery_buttons().findIndex(elem => elem.classList.contains('selected'));
}

function gallery_container_buttons(gallery_container) {
    return gradioApp().querySelectorAll(`#${gallery_container} .thumbnail-item.thumbnail-small`);
}

function selected_gallery_index_id(gallery_container) {
    return Array.from(gallery_container_buttons(gallery_container)).findIndex(elem => elem.classList.contains('selected'));
}

function extract_image_from_gallery(gallery) {
    if (!gallery || gallery.length == 0) {
        return [null];
    }

    var index = selected_gallery_index();

    if (index < 0 || index >= gallery.length) {
        // Use the first image in the gallery as the default
        index = 0;
    }

    // the gallery input takes a list of images
    return [[gallery[index]]];
}

// Use the gallery index once, while the source tab is still active. The generation
// record also works for unsaved images and for images with PNG metadata disabled.
function extract_image_and_infotext(gallery, generationInfo) {
    if (!gallery?.length) return [[], ""];
    const selected = selected_gallery_index();
    const index = selected < 0 ? 0 : selected;
    if (index >= gallery.length) return [[], ""];
    const item = [gallery[index]];
    try {
        const info = JSON.parse(generationInfo);
        const mapped = info?.gallery_infotext_indices;
        const i = Array.isArray(mapped) ? mapped[index] : index;
        const first = info?.index_of_first_image ?? 0;
        const text = info?.infotexts?.[i];
        if (index >= first && Number.isInteger(i) && i >= first && typeof text === "string") {
            return [item, text];
        }
    } catch {
        // Missing or stale generation information should not overwrite the target.
    }
    return [item, ""];
}

window.args_to_array = Array.from; // Compatibility with e.g. extensions that may expect this to be around

// by the id of the tab, which stays when tabs are hidden, reordered or renamed
function switch_to_tab(ifid) {
    gradioApp().getElementById('tab_' + ifid + '-button')?.click();
}

function switch_to_txt2img() {
    switch_to_tab('txt2img');

    return Array.from(arguments);
}

function switch_to_img2img_tab(no, attempts = 40) {
    switch_to_tab('img2img');
    var modeEl = gradioApp().getElementById('mode_img2img');
    if (!modeEl) {
        if (attempts > 0) setTimeout(function() { switch_to_img2img_tab(no, attempts - 1); }, 50);
        return;
    }
    var buttons = modeEl.querySelectorAll(':scope > .tab-wrapper > [role=tablist] > button, :scope > .tab-nav > button');
    if (!buttons || !buttons.length) {
        buttons = modeEl.querySelectorAll('button');
    }
    if (buttons && buttons.length > no) {
        buttons[no].click();
    } else if (attempts > 0) {
        setTimeout(function() { switch_to_img2img_tab(no, attempts - 1); }, 50);
    }
}
function switch_to_img2img() {
    switch_to_img2img_tab(0);
    return Array.from(arguments);
}

function switch_to_sketch() {
    switch_to_img2img_tab(1);
    return Array.from(arguments);
}

function switch_to_inpaint() {
    switch_to_img2img_tab(2);
    return Array.from(arguments);
}

function switch_to_inpaint_sketch() {
    switch_to_img2img_tab(3);
    return Array.from(arguments);
}

function switch_to_extras() {
    switch_to_tab('extras');

    return Array.from(arguments);
}

function switch_to_video() {
    switch_to_tab('video');

    return Array.from(arguments);
}

function switch_to_audio() {
    switch_to_tab('audio');

    return Array.from(arguments);
}

function switch_to_3d() {
    switch_to_tab('3d');

    return Array.from(arguments);
}

function get_tab_index(tabId) {
    let tabEl = gradioApp().getElementById(tabId);
    if (!tabEl) return 0;
    let buttons = tabEl.querySelectorAll(':scope > .tab-wrapper > [role=tablist] > button, :scope > .tab-nav > button');
    if (!buttons.length) {
        buttons = tabEl.querySelector('div')?.querySelectorAll('button') || [];
    }
    for (let i = 0; i < buttons.length; i++) {
        if (buttons[i].classList.contains('selected') || buttons[i].getAttribute('aria-selected') === 'true') {
            return i;
        }
    }
    return 0;
}

function create_tab_index_args(tabId, args) {
    var res = Array.from(args);
    res[0] = get_tab_index(tabId);
    return res;
}

function get_img2img_tab_index() {
    let res = Array.from(arguments);
    res[0] = get_tab_index('mode_img2img');
    return res;
}

function create_submit_args(args) {
    // Gradio 6 passes only inputs (including null placeholders for gr.State) to js= callbacks.
    return Array.from(args);
}

var _tabActiveTasks = {};
var _tabSubmitPending = {};
var _tabSubmitPendingTimers = {};
var _tabPendingOwnedOverlay = {};

function _getActiveTaskSet(tabname) {
    if (!_tabActiveTasks[tabname]) {
        _tabActiveTasks[tabname] = new Set();
    }
    return _tabActiveTasks[tabname];
}

function clearTabSubmitPending(tabname) {
    delete _tabSubmitPending[tabname];
    delete _tabPendingOwnedOverlay[tabname];
    if (_tabSubmitPendingTimers[tabname]) {
        clearTimeout(_tabSubmitPendingTimers[tabname]);
        delete _tabSubmitPendingTimers[tabname];
    }
}

function markTabSubmitPending(tabname, timeoutMs) {
    clearTabSubmitPending(tabname);
    _tabSubmitPending[tabname] = true;
    showSubmitButtons(tabname, false);
    _tabPendingOwnedOverlay[tabname] = true;
    var waitMs = (typeof timeoutMs === 'number' && timeoutMs > 0) ? timeoutMs : 15000;
    _tabSubmitPendingTimers[tabname] = setTimeout(function() {
        var ownedOverlay = Boolean(_tabPendingOwnedOverlay[tabname]);
        clearTabSubmitPending(tabname);
        if (ownedOverlay) {
            _tabPendingOwnedOverlay[tabname] = true;
        }
        var generating = isTabGenerating(tabname);
        delete _tabPendingOwnedOverlay[tabname];
        if (!generating) {
            showSubmitButtons(tabname, true);
        }
    }, waitMs);
}

function isTabGenerating(tabname) {
    if (_tabSubmitPending[tabname]) {
        return true;
    }
    var activeTasks = _tabActiveTasks[tabname];
    if (activeTasks && activeTasks.size > 0) {
        return true;
    }
    if (_tabPendingOwnedOverlay[tabname]) {
        return false;
    }
    var app = typeof gradioApp === 'function' ? gradioApp() : null;
    if (!app || typeof app.getElementById !== 'function') {
        return false;
    }
    for (const suffix of ['_interrupt', '_interrupting']) {
        var btn = app.getElementById(tabname + suffix);
        if (btn && btn.style && btn.style.display && btn.style.display !== 'none') {
            return true;
        }
    }
    return false;
}

function setSubmitButtonsVisibility(tabname, showInterrupt, showSkip, showInterrupting) {
    delete _tabPendingOwnedOverlay[tabname];
    var app = typeof gradioApp === 'function' ? gradioApp() : null;
    if (!app || typeof app.getElementById !== 'function') return;
    var interruptBtn = app.getElementById(tabname + '_interrupt');
    var skipBtn = app.getElementById(tabname + '_skip');
    var interruptingBtn = app.getElementById(tabname + '_interrupting');
    if (interruptBtn && interruptBtn.style) interruptBtn.style.display = showInterrupt ? "block" : "none";
    if (skipBtn && skipBtn.style) skipBtn.style.display = showSkip ? "block" : "none";
    if (interruptingBtn && interruptingBtn.style) interruptingBtn.style.display = showInterrupting ? "block" : "none";
}

function showSubmitButtons(tabname, show) {
    setSubmitButtonsVisibility(tabname, !show, !show, false);
}

function showSubmitInterruptingPlaceholder(tabname) {
    setSubmitButtonsVisibility(tabname, false, true, true);
}

function showRestoreProgressButton(tabname, show) {
    var button = gradioApp().getElementById(tabname + "_restore_progress");
    if (!button) return;
    button.style.setProperty('display', show ? 'flex' : 'none', 'important');
}

function submit_tab(tabname, args, outputCount) {
    if (typeof reforgeDrafts !== "undefined") reforgeDrafts.clear(tabname);
    clearTabSubmitPending(tabname);
    showSubmitButtons(tabname, false);

    var id = randomId();
    var activeTasks = _getActiveTaskSet(tabname);
    activeTasks.add(id);
    localSet(tabname + "_task_id", id);

    requestProgress(id, gradioApp().getElementById(tabname + '_gallery_container'), gradioApp().getElementById(tabname + '_gallery'), function() {
        activeTasks.delete(id);
        if (activeTasks.size === 0 && !_tabSubmitPending[tabname]) {
            showSubmitButtons(tabname, true);
            if (localGet(tabname + "_task_id") === id) {
                localRemove(tabname + "_task_id");
            }
            showRestoreProgressButton(tabname, false);
            if (typeof syncVisibleLoraCards === "function" && !opts.lora_show_all) {
                syncVisibleLoraCards();
            }
            if (typeof recalculate_unknown_prompt_tokens === 'function') {
                recalculate_unknown_prompt_tokens();
            }
            const pending = gradioApp().getElementById(tabname + '_textual_inversion_cards')?.querySelector('.ti-awaiting-model');
            if (pending?.getClientRects().length) {
                gradioApp().getElementById(tabname + '_sync_embeddings')?.click();
            }
        }
    });

    var res = create_submit_args(args, outputCount);

    res[0] = id;

    return res;
}

function submit() {
    if (typeof setPendingGalleryUpscaleIndex === "function") {
        setPendingGalleryUpscaleIndex('txt2img', null);
    }
    // outputs: gallery, generation_info, html_info, html_log
    return submit_tab('txt2img', arguments, 4);
}

function submit_txt2img_upscale() {
    var res = submit(...arguments);
    var idx = selected_gallery_index();

    res[2] = idx;
    if (typeof setPendingGalleryUpscaleIndex === "function") {
        setPendingGalleryUpscaleIndex('txt2img', idx);
    }

    return res;
}

function submit_img2img() {
    // outputs: gallery, generation_info, html_info, html_log
    var res = submit_tab('img2img', arguments, 4);

    res[1] = get_tab_index('mode_img2img');

    return res;
}

// outputs: gallery, video, audio, download_files, generation_info, html_info, html_log
function submit_video() {
    return submit_tab('video', arguments, 7);
}

function submit_audio() {
    return submit_tab('audio', arguments, 7);
}

function submit_extras() {
    showSubmitButtons('extras', false);

    var id = randomId();

    requestProgress(id, gradioApp().getElementById('extras_gallery_container'), gradioApp().getElementById('extras_gallery'), function() {
        showSubmitButtons('extras', true);
    });

    var res = create_submit_args(arguments, 3);

    res[0] = id;

    console.log(res);
    return res;
}

function restoreProgressTab(tabname) {
    showRestoreProgressButton(tabname, false);

    var id = localGet(tabname + "_task_id");

    if (id) {
        var activeTasks = _getActiveTaskSet(tabname);
        activeTasks.add(id);
        showSubmitInterruptingPlaceholder(tabname);
        requestProgress(id, gradioApp().getElementById(tabname + '_gallery_container'), gradioApp().getElementById(tabname + '_gallery'), function() {
            activeTasks.delete(id);
            localRemove(tabname + "_task_id");
            if (activeTasks.size === 0 && !_tabSubmitPending[tabname]) {
                showSubmitButtons(tabname, true);
                if (typeof syncVisibleLoraCards === "function" && !opts.lora_show_all) {
                    syncVisibleLoraCards();
                }
            }
        }, null, 0);
    }

    return id;
}

function restoreProgressTxt2img() {
    return restoreProgressTab('txt2img');
}

function restoreProgressImg2img() {
    return restoreProgressTab('img2img');
}

function restoreProgressVideo() {
    return restoreProgressTab('video');
}

function restoreProgressAudio() {
    return restoreProgressTab('audio');
}


/**
 * Configure the width and height elements on `tabname` to accept
 * pasting of resolutions in the form of "width x height".
 */
function setupResolutionPasting(tabname) {
    var width = gradioApp().querySelector(`#${tabname}_width input[type=number]`);
    var height = gradioApp().querySelector(`#${tabname}_height input[type=number]`);
    if (!width || !height || width.dataset.resolutionPasting) return;
    width.dataset.resolutionPasting = "true";
    for (const el of [width, height]) {
        el.addEventListener('paste', function(event) {
            var pasteData = event.clipboardData.getData('text/plain');
            var parsed = pasteData.match(/^\s*(\d+)\D+(\d+)\s*$/);
            if (parsed) {
                width.value = parsed[1];
                height.value = parsed[2];
                updateInput(width);
                updateInput(height);
                event.preventDefault();
            }
        });
    }
}

var _uiGenerationTabs = typeof generationTabs !== "undefined" ? generationTabs : ["txt2img", "img2img", "video", "audio"];

onUiLoaded(function() {
    for (const tabname of _uiGenerationTabs) {
        showRestoreProgressButton(tabname, localGet(tabname + "_task_id"));
    }
    for (const tabname of _uiGenerationTabs) {
        setupResolutionPasting(tabname);
    }
    for (const tabname of _uiGenerationTabs) {
        var genBtn = gradioApp().getElementById(tabname + "_generate");
        if (genBtn && !genBtn._reforgePendingListener) {
            genBtn._reforgePendingListener = true;
            genBtn.addEventListener('click', function() {
                markTabSubmitPending(tabname);
            }, true);
        }
    }
});

if (typeof onElementMounted === "function") {
    for (const tabname of _uiGenerationTabs) {
        onElementMounted(`#${tabname}_restore_progress`, () => showRestoreProgressButton(tabname, localGet(`${tabname}_task_id`)));
        onElementMounted(`#${tabname}_width input[type=number], #${tabname}_height input[type=number]`, () => setupResolutionPasting(tabname));
        onElementMounted(`#${tabname}_generate`, function(genBtn) {
            if (!genBtn._reforgePendingListener) {
                genBtn._reforgePendingListener = true;
                genBtn.addEventListener('click', function() {
                    markTabSubmitPending(tabname);
                }, true);
            }
        });
    }
}


function modelmerger() {
    var id = randomId();
    requestProgress(id, gradioApp().getElementById('modelmerger_results_panel'), null, function() {});

    var res = create_submit_args(arguments, 5);
    res[0] = id;
    return res;
}


function ask_for_style_name(_, prompt_text, negative_prompt_text) {
    var name_ = prompt('Style name:');
    return [name_, prompt_text, negative_prompt_text];
}

// Intercept only the prompt toolbar. PNG Info and gallery transfers have their own buttons.
if (typeof document !== "undefined" && document.addEventListener) {
    document.addEventListener("click", function(event) {
        if (typeof opts === "undefined" || !opts.paste_safe_guard) return;
        const button = event.target.closest?.("button#paste");
        if (!button) return;
        const tab = button.closest('[id^="tab_"]');
        const negative = tab?.querySelector('[id$="_neg_prompt"] textarea');
        if (negative?.value.trim() && !confirm("Reading generation parameters may replace your negative prompt. Continue?")) {
            event.preventDefault();
            event.stopImmediatePropagation();
        }
    }, true);
}

function confirm_clear_prompt(prompt, negative_prompt) {
    if (confirm("Delete prompt?")) {
        prompt = "";
        negative_prompt = "";
    }

    return [prompt, negative_prompt];
}


var opts = {};
onAfterUiUpdate(function() {
    if (Object.keys(opts).length != 0) return;

    var json_elem = gradioApp().getElementById('settings_json');
    if (json_elem == null) return;

    var textarea = json_elem.querySelector('textarea');
    if (!textarea) return;
    var jsdata = textarea.value;
    if (!jsdata || !jsdata.trim()) return;
    var prevBefore = opts._comments_before, prevAfter = opts._comments_after;
    opts = JSON.parse(jsdata);
    if (prevBefore && !opts._comments_before) opts._comments_before = prevBefore;
    if (prevAfter && !opts._comments_after) opts._comments_after = prevAfter;

    executeCallbacks(optionsAvailableCallbacks); /*global optionsAvailableCallbacks*/
    executeCallbacks(optionsChangedCallbacks); /*global optionsChangedCallbacks*/

    Object.defineProperty(textarea, 'value', {
        set: function(newValue) {
            var valueProp = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value');
            var oldValue = valueProp.get.call(textarea);
            valueProp.set.call(textarea, newValue);

            if (oldValue != newValue && textarea.value && textarea.value.trim()) {
                var prevBefore = opts._comments_before, prevAfter = opts._comments_after;
                opts = JSON.parse(textarea.value);
                if (prevBefore && !opts._comments_before) opts._comments_before = prevBefore;
                if (prevAfter && !opts._comments_after) opts._comments_after = prevAfter;
            }

            executeCallbacks(optionsChangedCallbacks);
        },
        get: function() {
            var valueProp = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value');
            return valueProp.get.call(textarea);
        }
    });

    json_elem.style.display = "none";
});

function applyGalleryHeightOption() {
    const root = typeof document !== "undefined" ? document.documentElement : null;
    if (!root) return;
    const raw = typeof opts !== "undefined" && opts ? opts.gallery_height : "";
    const text = typeof raw === "number" ? `${raw}px` : String(raw ?? "").trim();
    const height = /^\d+(\.\d+)?$/.test(text) ? `${text}px` : text;
    if (height && height.toLowerCase() !== "auto" && typeof CSS !== "undefined" && CSS.supports && CSS.supports("min-height", height)) {
        root.style.setProperty("--gallery-height", height);
    } else {
        root.style.removeProperty("--gallery-height");
    }
}

if (typeof onOptionsAvailable === "function") {
    onOptionsAvailable(applyGalleryHeightOption);
}

onOptionsChanged(function() {
    applyGalleryHeightOption();
    var elem = gradioApp().getElementById('sd_checkpoint_hash');
    var sd_checkpoint_hash = opts.sd_checkpoint_hash || "";
    var shorthash = sd_checkpoint_hash.substring(0, 10);

    if (elem && elem.textContent != shorthash) {
        elem.textContent = shorthash;
        elem.title = sd_checkpoint_hash;
        elem.href = "https://google.com/search?q=" + sd_checkpoint_hash;
    }
});

let txt2img_textarea, img2img_textarea = undefined;

function restart_reload() {
    if (typeof reforgeDrafts !== "undefined") reforgeDrafts.stop();
    document.body.style.backgroundColor = "var(--background-fill-primary)";
    // hide the page instead of replacing it: Gradio 4 keeps updating its components until the reload and logs an
    // error for each one that is no longer in the document
    for (const child of Array.from(document.body.children)) {
        child.style.display = 'none';
    }
    document.body.insertAdjacentHTML('beforeend', '<h1 style="font-family:monospace;margin-top:20%;color:lightgray;text-align:center;">Reloading...</h1>');
    var requestPing = function() {
        requestGet("./internal/ping", {}, function(data) {
            location.reload();
        }, function() {
            setTimeout(requestPing, 500);
        });
    };

    setTimeout(requestPing, 2000);

    return [];
}

// Simulate an `input` DOM event for Gradio Textbox component. Needed after you edit its contents in javascript, otherwise your edits
// will only visible on web page and not sent to python.
function updateInput(target) {
    let e = new Event("input", {bubbles: true});
    Object.defineProperty(e, "target", {value: target});
    target.dispatchEvent(e);
}


var desiredCheckpointName = null;
function selectCheckpoint(name) {
    desiredCheckpointName = name;
    gradioApp().getElementById('change_checkpoint')?.click();
}

function currentImg2imgSourceResolution(w, h, scaleBy) {
    // The drawing buffer already has the file's dimensions before the preview image decodes.
    const canvas = Array.from(gradioApp().querySelectorAll("#mode_img2img canvas.forge-drawing-canvas"))
        .find(el => el.getClientRects().length && el.width > 1 && el.height > 1);
    if (canvas) return [canvas.width, canvas.height, scaleBy];
    var img = gradioApp().querySelector('#mode_img2img > .tabitem[style*="display: flex"] :is(img, canvas), #mode_img2img > div[style="display: block;"] :is(img, canvas)');
    if (!img) return [0, 0, scaleBy];
    var width = img.naturalWidth || img.width;
    var height = img.naturalHeight || img.height;
    return width && height ? [width, height, scaleBy] : [0, 0, scaleBy];
}

function updateImg2imgResizeToTextAfterChangingImage() {
    // At the time this is called from gradio, the image has no yet been replaced.
    // There may be a better solution, but this is simple and straightforward so I'm going with it.

    setTimeout(function() {
        gradioApp().getElementById('img2img_update_resize_to')?.click();
    }, 500);

    return [];

}



function setRandomSeed(elem_id) {
    var input = gradioApp().querySelector("#" + elem_id + " :is(textarea, input)");
    if (!input) return [];

    input.value = "-1";
    updateInput(input);
    return [];
}

function switchWidthHeight(tabname) {
    var width = gradioApp().querySelector("#" + tabname + "_width input[type=number]");
    var height = gradioApp().querySelector("#" + tabname + "_height input[type=number]");
    if (!width || !height) return [];

    var tmp = width.value;
    width.value = height.value;
    height.value = tmp;

    updateInput(width);
    updateInput(height);
    return [];
}


var onEditTimers = {};

// calls func after afterMs milliseconds has passed since the input elem has been edited by user
function onEdit(editId, elem, afterMs, func) {
    var edited = function() {
        var existingTimer = onEditTimers[editId];
        if (existingTimer) clearTimeout(existingTimer);

        onEditTimers[editId] = setTimeout(func, afterMs);
    };

    elem.addEventListener("input", edited);

    return edited;
}

function mediaFilePreview(files, kind) {
    if (!files) return '';
    var list = Array.isArray(files) ? files : [files];
    var esc = function(s) {
        return String(s || '').replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    };
    var items = [];
    for (var i = 0; i < list.length; i++) {
        var f = list[i];
        if (!f) continue;
        var src = f.url || (f.path ? 'gradio_api/file=' + encodeURIComponent(f.path) : '');
        if (!src) continue;
        var name = f.orig_name || f.path || '';
        var mime = f.mime_type || '';
        var isVideo = kind === 'video' || mime.indexOf('video/') === 0 || /\.(mp4|webm|mov|mkv|avi|m4v)(\?|$)/i.test(name);
        var isAudio = !isVideo && (kind === 'audio' || mime.indexOf('audio/') === 0 || /\.(mp3|wav|flac|ogg|m4a|aac|opus)(\?|$)/i.test(name));
        var isImage = !isVideo && !isAudio && (kind === 'image' || mime.indexOf('image/') === 0 || /\.(png|jpe?g|webp|gif|bmp|tiff?)(\?|$)/i.test(name));
        if (isVideo) {
            items.push('<video controls muted preload="metadata" src="' + esc(src) + '" title="' + esc(name) + '"></video>');
        } else if (isAudio) {
            items.push('<audio controls preload="metadata" src="' + esc(src) + '" title="' + esc(name) + '"></audio>');
        } else if (isImage) {
            items.push('<img src="' + esc(src) + '" alt="' + esc(name) + '" title="' + esc(name) + '"/>');
        }
    }
    return items.length ? '<div class="media-file-preview">' + items.join('') + '</div>' : '';
}

// Gradio 6 only opens a dropdown when its inner input receives focus/click.
if (typeof document !== "undefined" && document.addEventListener) {
    document.addEventListener("mousedown", function(event) {
        if (event.button != 0) return;

        const wrap = event.target.closest?.(".gradio-dropdown .wrap-inner");
        if (!wrap || event.target.closest("input, .token-remove")) return;

        const input = wrap.querySelector("input");
        if (!input || input.disabled) return;

        event.preventDefault();
        input.focus();
        input.click();
    });

    // Horizontal wheel scrolling across Gradio 6 gallery thumbnail strips.
    document.addEventListener("wheel", function(event) {
        const thumbs = event.target.closest?.(".gradio-gallery .thumbnails");
        if (!thumbs) return;
        const delta = Math.abs(event.deltaX) > Math.abs(event.deltaY) ? event.deltaX : event.deltaY;
        if (!delta) return;
        if (thumbs.scrollWidth <= thumbs.clientWidth) return;
        event.preventDefault();
        thumbs.scrollLeft += delta;
    }, {passive: false});
}

function bindGradio6SliderStepper(slider) {
    if (!slider || !slider.querySelector) return;
    const numInput = slider.querySelector("input[type='number']");
    if (!numInput || numInput.dataset.reforgeStepperBound === "1") return;
    const parent = numInput.parentElement;
    if (!parent) return;

    numInput.dataset.reforgeStepperBound = "1";
    const stepper = document.createElement("span");
    stepper.className = "reforge-slider-stepper";

    const upBtn = document.createElement("button");
    upBtn.type = "button";
    upBtn.className = "reforge-step-up";
    upBtn.tabIndex = -1;
    upBtn.title = "Increase (Shift: 10x)";
    upBtn.setAttribute("aria-label", "Increase");
    upBtn.textContent = "▲";

    const downBtn = document.createElement("button");
    downBtn.type = "button";
    downBtn.className = "reforge-step-down";
    downBtn.tabIndex = -1;
    downBtn.title = "Decrease (Shift: 10x)";
    downBtn.setAttribute("aria-label", "Decrease");
    downBtn.textContent = "▼";

    const stepBy = function(dir, event) {
        event.preventDefault();
        event.stopPropagation();
        if (numInput.disabled) return;

        const rangeInput = slider.querySelector("input[type='range']");
        const stepRaw = parseFloat(numInput.step) || (rangeInput && parseFloat(rangeInput.step)) || 1;
        const step = Number.isFinite(stepRaw) && stepRaw > 0 ? stepRaw : 1;
        const mult = event.shiftKey ? 10 : 1;
        const curRaw = parseFloat(numInput.value);
        const cur = Number.isFinite(curRaw) ? curRaw : 0;

        let next = cur + dir * step * mult;
        const minVal = parseFloat(numInput.min !== "" ? numInput.min : (rangeInput ? rangeInput.min : ""));
        const maxVal = parseFloat(numInput.max !== "" ? numInput.max : (rangeInput ? rangeInput.max : ""));
        if (Number.isFinite(minVal)) next = Math.max(minVal, next);
        if (Number.isFinite(maxVal)) next = Math.min(maxVal, next);

        const stepStr = String(step);
        const dotIdx = stepStr.indexOf(".");
        const decimals = dotIdx >= 0 ? stepStr.length - dotIdx - 1 : 0;
        next = decimals > 0 ? Number(next.toFixed(decimals)) : Math.round(next);

        numInput.value = String(next);
        if (rangeInput) rangeInput.value = String(next);
        numInput.dispatchEvent(new Event("input", {bubbles: true}));
        numInput.dispatchEvent(new Event("change", {bubbles: true}));
    };

    upBtn.addEventListener("click", function(e) { stepBy(1, e); });
    downBtn.addEventListener("click", function(e) { stepBy(-1, e); });

    stepper.appendChild(upBtn);
    stepper.appendChild(downBtn);
    numInput.insertAdjacentElement("afterend", stepper);
}

function initGradio6SliderSteppers() {
    if (typeof gradioApp !== "function") return;
    const root = gradioApp();
    if (!root || !root.querySelectorAll) return;

    root.querySelectorAll(".gradio-slider").forEach(bindGradio6SliderStepper);
}

if (typeof onUiLoaded === "function") {
    onUiLoaded(initGradio6SliderSteppers);
}
if (typeof onElementMounted === "function") {
    onElementMounted(".gradio-slider", bindGradio6SliderStepper);
} else if (typeof onUiUpdate === "function") {
    onUiUpdate(initGradio6SliderSteppers);
}

// Gradio 6 auto-resizing Textboxes compute scrollHeight while hidden tabs/accordions
// have display:none (scrollHeight === 0) and lock at min-lines height until the user types.
// Re-sync auto-resizing multiline textareas whenever they become visible or change width.
var _gradioTextareaResizeObserver = null;
var _gradioTextareaLastWidth = typeof WeakMap === "function" ? new WeakMap() : null;
var _gradioTextareaObserved = typeof WeakSet === "function" ? new WeakSet() : null;
var _gradioTextareaPendingRaf = typeof WeakSet === "function" ? new WeakSet() : null;

function isAutoResizeGradioTextarea(ta) {
    if (!ta || ta.tagName !== "TEXTAREA" || ta.closest?.(".prompts-scrollable")) return false;
    const rowsAttr = typeof ta.getAttribute === "function" ? ta.getAttribute("rows") : null;
    const rows = parseInt(rowsAttr, 10) || ta.rows || 0;
    if (rows <= 1) return false;
    if (typeof ta.closest === "function" && ta.closest('.prompt, [id$="_prompt"], [id$="_neg_prompt"]')) {
        return true;
    }
    return Boolean(ta.style && ta.style.height);
}

function syncGradioTextareaHeight(ta) {
    if (!isAutoResizeGradioTextarea(ta)) return false;
    if (ta.isConnected === false) return false;

    const rect = typeof ta.getBoundingClientRect === "function" ? ta.getBoundingClientRect() : null;
    if (rect) {
        if (rect.width <= 0) return false;
    } else if (ta.offsetParent === null) {
        return false;
    }

    const cs = typeof window !== "undefined" && typeof window.getComputedStyle === "function"
        ? window.getComputedStyle(ta)
        : null;
    if (!cs) return false;

    const padTop = parseFloat(cs.paddingTop) || 0;
    const padBottom = parseFloat(cs.paddingBottom) || 0;
    const fontSize = parseFloat(cs.fontSize) || 14;
    const lineHeight = parseFloat(cs.lineHeight) || (fontSize * 1.4);
    const rowsAttr = typeof ta.getAttribute === "function" ? ta.getAttribute("rows") : null;
    const minLines = Math.max(1, parseInt(rowsAttr, 10) || ta.rows || 1);
    const maxLines = Math.max(minLines, 20);
    const minHeight = Math.round((padTop + padBottom + minLines * lineHeight) * 100) / 100;
    let maxHeight = Math.round((padTop + padBottom + maxLines * lineHeight) * 100) / 100;

    if (cs.maxHeight && cs.maxHeight !== "none") {
        const cssMaxHeight = parseFloat(cs.maxHeight);
        if (Number.isFinite(cssMaxHeight) && cssMaxHeight > 0) {
            maxHeight = Math.min(maxHeight, cssMaxHeight);
        }
    }

    if (!ta.value) {
        const targetH = minHeight + "px";
        if (ta.style.height !== targetH) ta.style.height = targetH;
        if (ta.style.overflowY !== "hidden") ta.style.overflowY = "hidden";
        return true;
    }

    const prevScrollTop = ta.scrollTop || 0;
    const prevHeight = ta.style.height;
    ta.style.height = "1px";
    const sh = ta.scrollHeight;
    if (!sh) {
        ta.style.height = prevHeight;
        return false;
    }

    const rawNextHeight = sh > maxHeight ? maxHeight : (sh < minHeight ? minHeight : sh);
    const nextHeight = Math.round(rawNextHeight * 100) / 100;
    const nextHeightPx = nextHeight + "px";
    ta.style.height = nextHeightPx;
    const needsScroll = (sh > maxHeight + 1) || (ta.scrollHeight > ta.clientHeight + lineHeight * 0.5);
    ta.style.overflowY = needsScroll ? "scroll" : "hidden";
    ta.scrollTop = prevScrollTop;
    return true;
}

function scheduleGradioTextareaHeightSync(ta) {
    if (!ta || !_gradioTextareaPendingRaf) {
        syncGradioTextareaHeight(ta);
        return;
    }
    if (_gradioTextareaPendingRaf.has(ta)) return;
    _gradioTextareaPendingRaf.add(ta);
    const run = function() {
        _gradioTextareaPendingRaf.delete(ta);
        syncGradioTextareaHeight(ta);
    };
    if (typeof requestAnimationFrame === "function") {
        requestAnimationFrame(run);
    } else {
        setTimeout(run, 0);
    }
}

function ensureGradioTextareaResizeObserver() {
    if (_gradioTextareaResizeObserver || typeof ResizeObserver !== "function") {
        return _gradioTextareaResizeObserver;
    }
    _gradioTextareaResizeObserver = new ResizeObserver(function(entries) {
        for (const entry of entries) {
            const ta = entry.target;
            const width = entry.contentRect ? entry.contentRect.width : 0;
            const prevWidth = _gradioTextareaLastWidth ? _gradioTextareaLastWidth.get(ta) : undefined;
            if (width <= 0) {
                if (_gradioTextareaLastWidth) _gradioTextareaLastWidth.set(ta, 0);
                continue;
            }
            if (prevWidth === undefined || prevWidth <= 0 || Math.abs(width - prevWidth) >= 1) {
                if (_gradioTextareaLastWidth) _gradioTextareaLastWidth.set(ta, width);
                scheduleGradioTextareaHeightSync(ta);
            }
        }
    });
    return _gradioTextareaResizeObserver;
}

function observeGradioTextareaAutoResize(ta) {
    if (!ta || ta.tagName !== "TEXTAREA") return;
    const rowsAttr = typeof ta.getAttribute === "function" ? ta.getAttribute("rows") : null;
    const rows = parseInt(rowsAttr, 10) || ta.rows || 0;
    if (rows <= 1) return;

    const observer = ensureGradioTextareaResizeObserver();
    if (observer && _gradioTextareaObserved && !_gradioTextareaObserved.has(ta)) {
        _gradioTextareaObserved.add(ta);
        observer.observe(ta);
    } else if (!observer) {
        scheduleGradioTextareaHeightSync(ta);
    }
}

function syncVisibleGradioTextareas(container) {
    const root = container || (typeof get_uiCurrentTabContent === "function" ? get_uiCurrentTabContent() : null) || (typeof gradioApp === "function" ? gradioApp() : null);
    if (!root || !root.querySelectorAll) return;
    root.querySelectorAll(".gradio-textbox textarea, .prompt textarea").forEach(function(ta) {
        observeGradioTextareaAutoResize(ta);
        if (ta.offsetParent !== null) {
            scheduleGradioTextareaHeightSync(ta);
        }
    });
}

function initGradio6TextareaAutoResize() {
    if (typeof gradioApp !== "function") return;
    const root = gradioApp();
    if (!root || !root.querySelectorAll) return;
    root.querySelectorAll(".gradio-textbox textarea, .prompt textarea").forEach(observeGradioTextareaAutoResize);
}

if (typeof onUiLoaded === "function") {
    onUiLoaded(initGradio6TextareaAutoResize);
}
if (typeof onElementMounted === "function") {
    onElementMounted(".gradio-textbox textarea, .prompt textarea", observeGradioTextareaAutoResize);
}
if (typeof onUiTabChange === "function") {
    onUiTabChange(function() {
        syncVisibleGradioTextareas();
    });
}
