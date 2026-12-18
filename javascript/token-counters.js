let promptTokenCountUpdateFunctions = {};

function update_tab_tokens(tabname, args) {
    update_token_counter(tabname + "_token_button");
    update_token_counter(tabname + "_negative_token_button");
    if (args.length == 2) {
        return args[0];
    }
    return args;
}

function update_txt2img_tokens(...args) {
    // Called from Gradio
    return update_tab_tokens('txt2img', args);
}

function update_img2img_tokens(...args) {
    // Called from Gradio
    return update_tab_tokens('img2img', args);
}

function update_video_tokens(...args) {
    // Called from Gradio
    return update_tab_tokens('video', args);
}

function update_audio_tokens(...args) {
    // Called from Gradio
    return update_tab_tokens('audio', args);
}

function update_token_counter(button_id) {
    promptTokenCountUpdateFunctions[button_id]?.();
}


function recalculatePromptTokens(name) {
    promptTokenCountUpdateFunctions[name]?.();
}

function recalculate_prompts_tab(tabname, args) {
    recalculatePromptTokens(tabname + '_prompt');
    recalculatePromptTokens(tabname + '_neg_prompt');
    return Array.from(args);
}

function recalculate_prompts_txt2img() {
    // Called from Gradio
    return recalculate_prompts_tab('txt2img', arguments);
}

function recalculate_prompts_img2img() {
    // Called from Gradio
    return recalculate_prompts_tab('img2img', arguments);
}

function recalculate_prompts_video() {
    // Called from Gradio
    return recalculate_prompts_tab('video', arguments);
}

function recalculate_prompts_audio() {
    // Called from Gradio
    return recalculate_prompts_tab('audio', arguments);
}

function _recalculate_prompt_tokens(onlyUnknown) {
    const app = gradioApp();
    if (!app) return;
    for (const tabname of generationTabs) {
        const pairs = [
            [`${tabname}_prompt`, `${tabname}_token_counter`, `${tabname}_token_button`],
            [`${tabname}_neg_prompt`, `${tabname}_negative_token_counter`, `${tabname}_negative_token_button`],
        ];
        for (const [idPrompt, idCounter, idButton] of pairs) {
            const counter = app.getElementById(idCounter);
            if (!counter || !counter.classList.contains("token-counter-visible")) continue;
            const hasUnknown = Boolean(counter.textContent && counter.textContent.includes("?"));
            if (onlyUnknown) {
                if (hasUnknown) {
                    app.getElementById(idButton)?.click();
                }
                continue;
            }
            const textarea = app.querySelector(`#${idPrompt} textarea`) || app.querySelector(`#${idPrompt} > label > textarea`);
            const hasText = Boolean(textarea && textarea.value && textarea.value.trim().length > 0);
            if (hasText || hasUnknown) {
                app.getElementById(idButton)?.click();
            }
        }
    }
}

function recalculate_all_prompt_tokens() {
    _recalculate_prompt_tokens(false);
}

function recalculate_unknown_prompt_tokens() {
    _recalculate_prompt_tokens(true);
}

const _observedTokenCounters = new WeakSet();
let _syncingTokenCounter = false;

function syncTokenCounterVisibility(counter) {
    if (!counter) return;
    const disabled = Boolean(typeof opts !== "undefined" && opts && opts.disable_token_counters);
    const wantDisplay = disabled ? "none" : "block";
    const hasVisible = counter.classList.contains("token-counter-visible");
    const hasHide = !disabled && (counter.classList.contains("hide") || counter.classList.contains("hidden"));
    if (counter.style.display === wantDisplay && hasVisible === !disabled && !hasHide) {
        return;
    }
    _syncingTokenCounter = true;
    try {
        counter.style.display = wantDisplay;
        counter.classList.toggle("token-counter-visible", !disabled);
        if (!disabled && counter.classList?.remove) {
            counter.classList.remove("hide", "hidden");
        }
    } finally {
        _syncingTokenCounter = false;
    }
}

function observeTokenCounterVisibility(counter) {
    if (!counter || _observedTokenCounters.has(counter) || typeof MutationObserver !== "function") return;
    _observedTokenCounters.add(counter);
    const observer = new MutationObserver(function() {
        if (_syncingTokenCounter) return;
        syncTokenCounterVisibility(counter);
    });
    observer.observe(counter, { attributes: true, attributeFilter: ["class", "style"] });
}

function setupTokenCounting(id, id_counter, id_button) {
    var prompt = gradioApp().getElementById(id);
    var counter = gradioApp().getElementById(id_counter);
    var textarea = gradioApp().querySelector(`#${id} textarea`) || gradioApp().querySelector(`#${id} > label > textarea`);

    if (!prompt || !counter || !textarea) return;

    if (counter.parentElement != prompt.parentElement) {
        prompt.parentElement.insertBefore(counter, prompt);
        prompt.parentElement.style.position = "relative";

        var func = onEdit(id, textarea, 800, function() {
            if (counter.classList.contains("token-counter-visible")) {
                gradioApp().getElementById(id_button)?.click();
            }
        });
        promptTokenCountUpdateFunctions[id] = func;
        promptTokenCountUpdateFunctions[id_button] = func;
    }

    syncTokenCounterVisibility(counter);
    observeTokenCounterVisibility(counter);
}

function toggleTokenCountingVisibility(id, id_counter, id_button) {
    var counter = gradioApp().getElementById(id_counter);
    if (!counter) return;

    syncTokenCounterVisibility(counter);
    observeTokenCounterVisibility(counter);
}

function runCodeForTokenCounters(fun) {
    for (const tabname of generationTabs) {
        fun(tabname + '_prompt', tabname + '_token_counter', tabname + '_token_button');
        fun(tabname + '_neg_prompt', tabname + '_negative_token_counter', tabname + '_negative_token_button');
    }
}

onUiLoaded(function() {
    runCodeForTokenCounters(setupTokenCounting);
});

if (typeof onElementMounted === "function") {
    var _tokenGenTabs = typeof generationTabs !== "undefined" ? generationTabs : ["txt2img", "img2img", "video", "audio"];
    for (const tabname of _tokenGenTabs) {
        onElementMounted(`#${tabname}_prompt textarea, #${tabname}_token_counter`, () => setupTokenCounting(`${tabname}_prompt`, `${tabname}_token_counter`, `${tabname}_token_button`));
        onElementMounted(`#${tabname}_neg_prompt textarea, #${tabname}_negative_token_counter`, () => setupTokenCounting(`${tabname}_neg_prompt`, `${tabname}_negative_token_counter`, `${tabname}_negative_token_button`));
    }
}

onOptionsChanged(function() {
    runCodeForTokenCounters(toggleTokenCountingVisibility);
});
