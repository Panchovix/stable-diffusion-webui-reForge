onElementMounted("#reforge_preset_edit_btn", function(button) {
    button.setAttribute("aria-label", "Edit preset");
    button.setAttribute("aria-haspopup", "dialog");
});

onElementMounted("#reforge_preset_inline_editor", function(editor) {
    // Escape dismisses the open menu first, keeping any unsaved edits.
    editor.addEventListener("keydown", event => {
        if (event.key === "Escape" && event.target.closest(".gradio-dropdown")?.querySelector(".options")) {
            event.preventDefault();
        }
    });
    editor.setAttribute("role", "dialog");
    editor.setAttribute("aria-labelledby", "reforge_preset_inline_title");
    editor.querySelector("#reforge_preset_status")?.setAttribute("role", "status");
});
