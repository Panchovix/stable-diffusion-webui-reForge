/* global gradioApp, onAfterUiUpdate, onElementMounted */
(() => {
    // The options keep Neo's boolean names for API clients. The settings page
    // permits one conversion at a time, or none for the original schedule.
    const curves = ["beta", "karras", "exponential"].map(name => "#setting_use_" + name + "_sigmas input[type=checkbox]");
    onElementMounted(curves.join(", "), input => {
        input.addEventListener("change", () => {
            if (!input.checked) return;
            for (const selector of curves) {
                const other = gradioApp().querySelector(selector);
                if (other !== input && other?.checked) other.click();
            }
        });
    });

    const controls = new Map();
    const schedules = new Map();
    const isFlow = id => schedules.get(id)?.value === "FlowMatch";

    function update() {
        for (const [tab, panel] of controls) {
            let visible;
            if (tab === "txt2img_hr") {
                const same = !schedules.get("hr_scheduler")?.value || schedules.get("hr_scheduler").value === "Use same scheduler";
                visible = isFlow("hr_scheduler") || (same && isFlow("txt2img_scheduler") && schedules.get("txt2img_hr-checkbox")?.checked);
            } else {
                visible = isFlow(tab + "_scheduler") || (isFlow(tab + "_refiner_scheduler") && schedules.get(tab + "_enable-checkbox")?.checked);
            }
            panel.classList.toggle("flow-match-active", Boolean(visible));
        }
    }

    onElementMounted(".flow-match-controls", el => {
        controls.set(el.id.replace(/_flow_match$/, ""), el);
        update();
    });
    const inputs = ["#hr_scheduler input", "#txt2img_hr-checkbox input"];
    for (const tab of ["txt2img", "img2img", "video", "audio"]) {
        inputs.push("#" + tab + "_scheduler input", "#" + tab + "_refiner_scheduler input", "#" + tab + "_enable-checkbox input");
    }
    onElementMounted(inputs.join(", "), el => {
        const group = el.closest("[id$='_scheduler'], [id$='-checkbox']");
        if (!group) return;
        schedules.set(group.id, el);
        el.addEventListener("change", update);
        update();
    });
    // Presets and pasted parameters can update values without a native change event.
    onAfterUiUpdate(update);
})();
