// Keep the Gradio settings as a fallback. Reordering sends no requests until Apply.
function reforgeTabSettings(args, orderIndex, hiddenIndex) {
    const layout = gradioApp().querySelector("#reforge_tab_layout .tab-layout");
    const draft = layout?.readLayout?.();
    if (draft) {
        args[orderIndex] = draft.order;
        args[hiddenIndex] = draft.hidden;
    }
    return args;
}

onElementMounted("#reforge_tab_layout .tab-layout", function(root) {
    const names = [...new Set(JSON.parse(root.dataset.tabs))];
    let order = [], hidden = new Set(), dragSource = null, saved = null;
    const toolbar = document.createElement("div");
    toolbar.className = "tab-layout-toolbar";
    const list = document.createElement("ol");
    const notice = document.createElement("span");
    notice.setAttribute("role", "status");
    const help = document.createElement("p");
    help.textContent = "Drag a tab or use the arrows. Uncheck a tab to hide it. Click Apply settings, then Reload UI.";
    function button(label, caption, fn) {
        const el = document.createElement("button");
        el.type = "button";
        el.textContent = caption;
        el.title = label;
        el.setAttribute("aria-label", label);
        el.addEventListener("click", fn);
        return el;
    }
    function move(name, index) {
        const from = order.indexOf(name);
        if (from < 0 || index < 0 || index >= order.length || from === index) return;
        order.splice(from, 1);
        order.splice(index, 0, name);
        draw();
    }
    function readLayout() {
        // Keep saved labels of temporarily disabled extensions.
        const previous = opts.ui_tab_order || [];
        const original = [...new Set([...previous.filter(n => names.includes(n)), ...names])];
        const same = order.every((v, i) => v === original[i]);
        const custom = order.some((name, i) => name !== names[i]) ? order : [];
        const ordered = same ? previous : [...custom, ...previous.filter(n => !names.includes(n))];
        return {order: ordered, hidden: [...hidden]};
    }
    function update() {
        const state = readLayout();
        notice.textContent = JSON.stringify(state) !== saved ? "Unsaved layout" : "";
    }
    function draw() {
        list.replaceChildren();
        order.forEach((name, index) => {
            const row = document.createElement("li");
            row.draggable = true;
            const grip = document.createElement("span");
            grip.className = "tab-layout-grip";
            grip.setAttribute("aria-hidden", "true");
            grip.textContent = "⠿";
            const label = document.createElement("label");
            const check = document.createElement("input");
            check.type = "checkbox";
            check.checked = !hidden.has(name);
            check.disabled = name === "Settings";
            check.title = check.disabled ? "Keep Settings available to restore tabs" : "Show tab";
            check.addEventListener("change", () => {
                if (check.checked) hidden.delete(name);
                else hidden.add(name);
                update();
            });
            label.append(check, document.createTextNode(name));
            const up = button("Move " + name + " up", "↑", () => {
                move(name, index - 1);
                list.children[index - 1]?.querySelector("button:not(:disabled)")?.focus();
            });
            const down = button("Move " + name + " down", "↓", () => {
                move(name, index + 1);
                const buttons = list.children[index + 1]?.querySelectorAll("button:not(:disabled)");
                buttons?.[buttons.length - 1]?.focus();
            });
            up.disabled = index === 0;
            down.disabled = index === order.length - 1;
            row.append(grip, label, up, down);
            row.addEventListener("dragstart", e => {
                dragSource = name;
                e.dataTransfer.effectAllowed = "move";
                e.dataTransfer.setData("text/plain", name);
            });
            row.addEventListener("dragend", () => { dragSource = null; });
            row.addEventListener("dragover", e => {
                if (dragSource === null) return;
                e.preventDefault();
                row.classList.add("drag-target");
            });
            row.addEventListener("dragleave", () => row.classList.remove("drag-target"));
            row.addEventListener("drop", e => {
                e.preventDefault();
                row.classList.remove("drag-target");
                move(dragSource, index);
                dragSource = null;
            });
            list.append(row);
        });
        update();
    }
    function load() {
        const raw = {order: opts.ui_tab_order || [], hidden: opts.hidden_tabs || []};
        const next = JSON.stringify(raw);
        if (next === saved) return;
        saved = next;
        order = [...new Set([...raw.order.filter(n => names.includes(n)), ...names])];
        hidden = new Set(raw.hidden);
        hidden.delete("Settings");
        draw();
        root.readLayout = readLayout;
        root.classList.add("ready");
    }
    toolbar.append(
        button("Default order", "Default order", () => { order = names.slice(); draw(); }),
        button("Show all tabs", "Show all", () => { hidden.clear(); draw(); }),
        notice
    );
    root.append(help, toolbar, list);
    onOptionsAvailable(load);
    onOptionsChanged(load);
});
