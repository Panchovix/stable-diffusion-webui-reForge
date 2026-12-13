// various hints and extra info for the settings tab

var processedSettingsHints = new WeakSet();
var settingsCommentsRequested = false;

function ensureSettingsCommentsLoaded(onReady) {
    if (window.opts && opts._comments_before && opts._comments_after) return true;
    if (!window.opts || Object.keys(opts).length === 0) return false;
    if (!settingsCommentsRequested && typeof requestGet === "function") {
        settingsCommentsRequested = true;
        requestGet("./internal/settings-comments", {}, function(data) {
            if (data && window.opts) {
                opts._comments_before = data._comments_before || {};
                opts._comments_after = data._comments_after || {};
                if (onReady) onReady();
            } else {
                settingsCommentsRequested = false;
            }
        }, function() {
            settingsCommentsRequested = false;
        });
    }
    return false;
}

function findSettingsHintTarget(div) {
    if (div.classList.contains('gradio-checkbox')) {
        return div.querySelector('label > span:last-child, label span');
    }
    if (div.classList.contains('gradio-checkboxgroup') || div.classList.contains('gradio-radio')) {
        var blockInfo = div.querySelector('[data-testid="block-info"]');
        if (blockInfo) return blockInfo.firstChild || blockInfo;
        var span = div.querySelector('span');
        return span ? (span.firstChild || span) : null;
    }
    var elem = div.querySelector('label [data-testid="block-info"], label span, [data-testid="block-info"]');
    if (!elem) return null;
    return elem.firstChild || elem;
}

function applySingleSettingHint(div) {
    if (!div || processedSettingsHints.has(div)) return;

    var name = div.id.substr(8);
    var commentBefore = opts._comments_before[name];
    var commentAfter = opts._comments_after[name];

    if (!commentBefore && !commentAfter) {
        processedSettingsHints.add(div);
        return;
    }

    var span = findSettingsHintTarget(div);
    if (!span || !span.parentElement) return;

    processedSettingsHints.add(div);

    if (commentBefore) {
        var comment = document.createElement('SPAN');
        comment.className = 'settings-comment';
        comment.innerHTML = commentBefore;
        span.parentElement.insertBefore(document.createTextNode('\xa0'), span);
        span.parentElement.insertBefore(comment, span);
        span.parentElement.insertBefore(document.createTextNode('\xa0'), span);
    }
    if (commentAfter) {
        var commentAfterEl = document.createElement('SPAN');
        commentAfterEl.className = 'settings-comment';
        commentAfterEl.innerHTML = commentAfter;
        span.parentElement.insertBefore(commentAfterEl, span.nextSibling);
        span.parentElement.insertBefore(document.createTextNode('\xa0'), span.nextSibling);
    }
}

function applySettingsHints(target) {
    const settingsRoot = gradioApp().getElementById('settings');
    if (!settingsRoot && !(target && target.nodeType === 1)) return;
    if (!ensureSettingsCommentsLoaded(() => applySettingsHints())) return;

    if (target && target.nodeType === 1) {
        applySingleSettingHint(target);
    } else {
        (settingsRoot || gradioApp()).querySelectorAll('[id^=setting_]').forEach(applySingleSettingHint);
    }
}

onOptionsChanged(applySettingsHints);
if (typeof onElementMounted === "function") {
    onElementMounted('#settings [id^=setting_]', applySettingsHints);
} else if (typeof onAfterUiUpdate === "function") {
    onAfterUiUpdate(applySettingsHints);
}

function settingsHintsShowQuicksettings() {
    requestGet("./internal/quicksettings-hint", {}, function(data) {
        var table = document.createElement('table');
        table.className = 'popup-table';

        data.forEach(function(obj) {
            var tr = document.createElement('tr');
            var td = document.createElement('td');
            td.textContent = obj.name;
            tr.appendChild(td);

            td = document.createElement('td');
            td.textContent = obj.label;
            tr.appendChild(td);

            table.appendChild(tr);
        });

        popup(table);
    });
}
