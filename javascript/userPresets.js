function openPresetEditor() {
    const editor = gradioApp().getElementById("reforge_preset_inline_editor");
    if (!editor) return;
    editor.setAttribute("role", "dialog");
    popup(editor);
    editor.tabIndex = -1;
    editor.focus({preventScroll: true});
}

function closePresetEditor() {
    const editor = gradioApp().getElementById("reforge_preset_inline_editor");
    if (editor?.closest(".global-popup")) {
        closePopup();
        gradioApp().getElementById("reforge_preset_edit_btn")?.focus();
    }
}

onElementMounted("#reforge_preset_edit_btn", function(button) {
    button.setAttribute("aria-label", "Edit preset");
    button.setAttribute("aria-haspopup", "dialog");
});

onElementMounted("#reforge_preset_inline_editor", function(editor) {
    // Keep the same Gradio inputs, including unsaved values, in both views.
    const home = editor.parentElement;
    function dock() {
        const mount = gradioApp().getElementById("reforge_preset_settings_mount");
        editor.setAttribute("role", "group");
        (mount || home).appendChild(editor);
    }
    editor.setAttribute("aria-label", "Preset editor");
    editor.addEventListener("popup-close", dock);
    onElementMounted("#reforge_preset_settings_mount", function() {
        if (!editor.closest(".global-popup")) dock();
    });

    editor.addEventListener("keydown", event => {
        if (event.key === "Escape" && event.target.closest(".gradio-dropdown")?.querySelector(".options")) {
            event.preventDefault();
        }
    });
    editor.querySelector("#reforge_preset_status")?.setAttribute("role", "status");
});
