/* alt+left/right moves text in prompt */

function splitPromptTokens(text, config) {
    const rawDelims = (config && typeof config.keyedit_delimiters === "string" && config.keyedit_delimiters.length > 0)
        ? config.keyedit_delimiters
        : ",";
    const charDelims = new Set();
    if (rawDelims.includes(",")) charDelims.add(",");
    for (const ch of [";", "|", "/"]) {
        if (rawDelims.includes(ch)) charDelims.add(ch);
    }
    if (charDelims.size === 0) charDelims.add(",");

    const whitespaceMap = {"Tab": "\t", "Carriage Return": "\r", "Line Feed": "\n"};
    const wsConfig = (config && Array.isArray(config.keyedit_delimiters_whitespace))
        ? config.keyedit_delimiters_whitespace
        : ["Tab", "Carriage Return", "Line Feed"];
    const wsDelims = new Set();
    for (const name of wsConfig) {
        if (whitespaceMap[name]) wsDelims.add(whitespaceMap[name]);
    }

    const openToClose = {"(": ")", "[": "]", "<": ">"};
    const closeChars = new Set([")", "]", ">"]);
    const keywords = ["AND_PERP", "BREAK", "AND"];

    function matchKeywordAt(pos) {
        if (pos > 0) {
            const prev = text[pos - 1];
            if (!charDelims.has(prev) && !/\s/.test(prev)) return null;
        }
        for (const kw of keywords) {
            if (text.startsWith(kw, pos)) {
                const end = pos + kw.length;
                if (end === text.length || charDelims.has(text[end]) || /\s/.test(text[end])) {
                    return kw;
                }
            }
        }
        return null;
    }

    function isDelimiterAt(pos, stack) {
        if (stack.length > 0) return false;
        const ch = text[pos];
        if (charDelims.has(ch) || wsDelims.has(ch)) return true;
        return matchKeywordAt(pos) !== null;
    }

    const tokens = [];
    const seps = [];
    const stack = [];

    let i = 0;
    const n = text.length;

    // Leading whitespace before the first token stays in seps[0]
    let leadStart = 0;
    while (i < n && (text[i] === " " || text[i] === "\t" || wsDelims.has(text[i]) || charDelims.has(text[i]))) {
        i++;
    }
    seps.push(text.slice(leadStart, i));

    let tokStart = i;
    let tokEnd = i;

    while (i < n) {
        if (text[i] === "\\" && i + 1 < n) {
            i += 2;
            tokEnd = i;
            continue;
        }

        if (stack.length === 0) {
            // Look ahead past horizontal spaces to check if a separator follows
            let j = i;
            while (j < n && text[j] === " ") j++;
            const kw = j < n ? matchKeywordAt(j) : null;
            if (j < n && (charDelims.has(text[j]) || wsDelims.has(text[j]) || kw !== null)) {
                if (tokEnd > tokStart) {
                    tokens.push({text: text.slice(tokStart, tokEnd), start: tokStart, end: tokEnd});
                }
                const sepStart = tokEnd;
                i = j;
                while (i < n) {
                    if (charDelims.has(text[i]) || wsDelims.has(text[i]) || text[i] === " ") {
                        i++;
                        continue;
                    }
                    const nextKw = matchKeywordAt(i);
                    if (nextKw !== null) {
                        i += nextKw.length;
                        continue;
                    }
                    break;
                }
                if (tokens.length === 0) {
                    seps[0] += text.slice(sepStart, i);
                } else {
                    seps.push(text.slice(sepStart, i));
                }
                tokStart = i;
                tokEnd = i;
                continue;
            }
        }

        const ch = text[i];
        if (openToClose[ch]) {
            stack.push(openToClose[ch]);
        } else if (closeChars.has(ch) && stack.length > 0 && stack[stack.length - 1] === ch) {
            stack.pop();
        }
        i++;
        if (ch !== " " || stack.length > 0) {
            tokEnd = i;
        }
    }

    if (tokEnd > tokStart) {
        tokens.push({text: text.slice(tokStart, tokEnd), start: tokStart, end: tokEnd});
        seps.push(text.slice(tokEnd));
    } else if (tokStart < n) {
        if (seps.length > tokens.length) {
            seps[seps.length - 1] += text.slice(tokStart);
        } else {
            seps.push(text.slice(tokStart));
        }
    } else if (seps.length === tokens.length) {
        seps.push("");
    }

    return {tokens, seps, charDelims, wsDelims, keywords};
}

function keyupEditOrder(event) {
    if (!opts.keyedit_move) return;

    let target = event.originalTarget || event.composedPath()[0];
    if (!target.matches("*:is([id*='_toprow'] [id*='_prompt'], .prompt) textarea")) return;
    if (!event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;

    let isLeft = event.key == "ArrowLeft";
    let isRight = event.key == "ArrowRight";
    if (!isLeft && !isRight) return;
    event.preventDefault();

    let selectionStart = target.selectionStart;
    let selectionEnd = target.selectionEnd;
    let text = target.value;

    let parsed = splitPromptTokens(text, opts);
    let tokens = parsed.tokens;
    let seps = parsed.seps;
    if (tokens.length < 2) return;

    function tokenIndexForCursor(pos) {
        for (let i = 0; i < tokens.length; i++) {
            if (pos >= tokens[i].start && pos <= tokens[i].end) {
                return i;
            }
        }
        if (pos < tokens[0].start) return 0;
        for (let i = 1; i < tokens.length; i++) {
            if (pos > tokens[i - 1].end && pos < tokens[i].start) {
                const beforeCursor = text.slice(tokens[i - 1].end, pos);
                const hasDelim = [...beforeCursor].some(c => parsed.charDelims.has(c) || parsed.wsDelims.has(c))
                    || parsed.keywords.some(kw => beforeCursor.includes(kw));
                return hasDelim ? i : i - 1;
            }
        }
        return tokens.length - 1;
    }

    let indexStart;
    let indexEnd;
    if (selectionStart === selectionEnd) {
        indexStart = tokenIndexForCursor(selectionStart);
        indexEnd = indexStart;
    } else {
        const overlapping = [];
        for (let i = 0; i < tokens.length; i++) {
            if (tokens[i].end > selectionStart && tokens[i].start < selectionEnd) {
                overlapping.push(i);
            }
        }
        if (overlapping.length > 0) {
            indexStart = overlapping[0];
            indexEnd = overlapping[overlapping.length - 1];
        } else {
            indexStart = tokenIndexForCursor(selectionStart);
            indexEnd = indexStart;
        }
    }

    let range = indexEnd - indexStart + 1;
    let items = tokens.map(t => t.text);
    let newStartIdx;
    let newEndIdx;

    if (isLeft && indexStart > 0) {
        items.splice(indexStart - 1, 0, ...items.splice(indexStart, range));
        newStartIdx = indexStart - 1;
        newEndIdx = indexEnd - 1;
    } else if (isRight && indexEnd < items.length - 1) {
        items.splice(indexStart + 1, 0, ...items.splice(indexStart, range));
        newStartIdx = indexStart + 1;
        newEndIdx = indexEnd + 1;
    } else {
        return;
    }

    let out = seps[0];
    let newSelStart = 0;
    let newSelEnd = 0;
    for (let i = 0; i < items.length; i++) {
        if (i === newStartIdx) newSelStart = out.length;
        out += items[i];
        if (i === newEndIdx) newSelEnd = out.length;
        out += seps[i + 1];
    }

    target.value = out;
    target.selectionStart = newSelStart;
    target.selectionEnd = newSelEnd;

    updateInput(target);
}

addEventListener('keydown', (event) => {
    keyupEditOrder(event);
});
