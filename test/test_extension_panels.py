"""Extension layout persistence, lazy panels and independence from generation state."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

NODE_CHECK = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const storage = new Map();

function boot(key, initial, enabled, delayed, blocked = false) {
    const handlers = {}, input = {value: '{}'}, checkbox = {checked: enabled};
    const classes = new Set(['input-accordion', 'panel-key-' + key]);
    if (initial) classes.add('panel-default-' + initial);
    classes.contains = classes.has;
    classes.toggle = () => {};
    let open = enabled, observer, clicked;
    const panel = {id: key, classList: classes, querySelector: () => label};
    const label = {
        parentElement: panel,
        classList: {contains: () => open},
        querySelector: () => ({insertBefore() {}}),
        addEventListener: (name, fn) => {clicked = fn;},
        click(isTrusted = false) {
            clicked?.({isTrusted, target:{closest: () => null}});
            open = !open;
            observer?.();
        },
    };
    const context = {
        onElementMounted: (sel, fn) => { handlers[sel] = fn; },
        onOptionsChanged() {}, onUiLoaded() {}, location: {pathname: '/ui/'},
        localGet: k => blocked ? null : storage.get(k),
        localSet: (k,v) => {if (!blocked) storage.set(k,v);},
        queueMicrotask: fn => fn(),
        updateInput: x => {x.updated = true;},
        gradioApp: () => ({querySelector: sel => sel.endsWith(' input') ? checkbox : null, getElementById: () => null}),
        document: {createElement: () => ({addEventListener(){}, dispatchEvent(){}})},
        MutationObserver: class {constructor(fn) {observer=fn;} observe(){}},
        CustomEvent: class {},
    };
    for (const file of ['extensionPanels.js', 'inputAccordion.js']) {
        vm.runInNewContext(fs.readFileSync('javascript/'+file, 'utf8'), context);
    }
    handlers['#extension_panel_states textarea'](input);
    if (!delayed) handlers['.input-accordion'](panel);
    handlers['.extension-panel > .label-wrap'](label);
    if (delayed) handlers['.input-accordion'](panel);
    return {panel, label, checkbox, input, open: () => open};
}
let a = boot('txt', null, false, false);
a.label.click(true);
assert.equal(a.checkbox.checked, true);
assert.equal(JSON.parse(a.input.value).txt, true);
a = boot('txt', null, false, true);
assert.equal(a.open(), true);
assert.equal(a.checkbox.checked, false);
assert.equal(a.checkbox.updated, undefined);
a.panel.syncVisibleFromBackend(true);
a.panel.syncVisibleFromBackend(false);
assert.equal(a.open(), true);
assert.equal(boot('img', null, false, false).open(), false);
const b = boot('txt', 'closed', true, false);
assert.equal(b.open(), false);
assert.equal(b.panel.visibleCheckbox.checked, true);
assert.equal(b.checkbox.updated, undefined);
assert.equal(boot('txt', 'open', false, true, true).open(), true);
const c = boot('fresh', null, false, false);
c.panel.syncVisibleFromBackend(true);
assert.equal(c.open(), true);
assert.equal(c.input.value, '{}');
"""


def check_defaults(data):
    import gradio as gr
    from modules.ui_loadsave import UiLoadsave

    filename = os.path.join(data, 'ui-config.json')

    def build(extra=False):
        layout = UiLoadsave(filename)
        with gr.Blocks(analytics_enabled=False) as ui:
            with gr.Accordion("Outside"):
                gr.Textbox(label="Prompt")
            for tab in ('txt2img', 'img2img'):
                with gr.Group(elem_id=f'{tab}_script_container'):
                    if extra:
                        with gr.Accordion('Other'):
                            gr.Checkbox(label='Other setting')
                    with gr.Accordion('Example', open=False):
                        gr.Checkbox(label="Enabled")
                        with gr.Tabs():
                            for name in ('First', 'Second'):
                                with gr.Tab(name):
                                    with gr.Accordion('Advanced', open=False):
                                        gr.Slider(label=f"Amount {name}", value=3)
                    with gr.Accordion('Private') as private:
                        private.do_not_save_to_config = True
            layout.create_ui()
            for group in ui.children:
                if group.elem_id in ('txt2img_script_container', 'img2img_script_container'):
                    layout.add_block(group, group.elem_id.split('_')[0])
            layout.setup_ui()
        return layout, ui

    layout, _ = build()
    layout.dump_defaults()
    assert len(layout.extension_panels) == len(set(layout.extension_panels.values())) == 6
    first = next(k for k, v in layout.extension_panels.items() if v == 'txt2img/Extension panels/Example/First/Advanced/open')
    current = [item.value for item in layout.component_mapping.values()]
    assert layout.ui_apply(*current, '{}') == 'No changes.'
    assert layout.ui_apply(*current, 'invalid') == 'No changes.'
    assert layout.ui_apply(*current, json.dumps({first: 'false', 'unknown': True})) == 'No changes.'
    assert layout.ui_apply(*current, json.dumps({first: True})) == 'Wrote 1 changes.'
    restored, ui = build(extra=True)
    assert restored.extension_panels[first] == layout.extension_panels[first]
    marked = [c for c in ui.blocks.values() if 'panel-default-open' in (getattr(c, 'elem_classes', None) or [])]
    assert len(marked) == 1 and 'panel-key-' + first in marked[0].elem_classes
    assert layout.read_from_file()['txt2img/Enabled/value'] is False


def test_extension_panels():
    subprocess.run([sys.executable, '-I', '-B', __file__], cwd=ROOT, check=True)


if __name__ == '__main__':
    if node := shutil.which('node'):
        subprocess.run([node, '-e', NODE_CHECK], cwd=ROOT, check=True)
    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [str(ROOT / 'launch.py'), '--always-cpu', '--skip-prepare-environment', '--data-dir', data, '--no-download-sd-model']
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        check_defaults(data)
    print('OK')
