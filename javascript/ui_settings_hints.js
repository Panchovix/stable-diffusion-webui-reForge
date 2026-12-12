// various hints and extra info for the settings tab

var processedSettingsHints = new WeakSet();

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

function applySettingsHints() {
    if (!window.opts || !opts._comments_before || !opts._comments_after) return;

    gradioApp().querySelectorAll('#settings [id^=setting_]').forEach(function(div) {
        if (processedSettingsHints.has(div)) return;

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
    });
}

onOptionsChanged(applySettingsHints);
if (typeof onAfterUiUpdate === "function") {
    onAfterUiUpdate(applySettingsHints);
}
if (typeof onUiTabChange === "function") {
    onUiTabChange(applySettingsHints);
}
if (typeof onElementMounted === "function") {
    onElementMounted('#settings [id^=setting_]', applySettingsHints);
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
