"""Regression checks for per-tab family layout preferences and dynamic rows."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]

NODE_CHECK = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('javascript/familyAccordions.js', 'utf8');
const storage = new Map();

function boot(blocked = false) {
    const callbacks = {}, labels = {};
    const context = {
        location: {pathname: '/ui/'}, opts: {family_accordion_state: 'Open'},
        onUiLoaded: fn => fn(), onOptionsAvailable: fn => fn(),
        onOptionsChanged: fn => callbacks.changed = fn,
        onElementMounted: (selector, fn) => callbacks[selector] = fn,
        localSet: (key, value) => !blocked && storage.set(key, value),
        localGet: key => blocked ? null : storage.get(key),
        updateInput: input => input.saved = input.value,
        gradioApp: () => ({getElementById: id => ({querySelector: () => labels[id]})}),
    };
    vm.runInNewContext(source, context);
    function mount(id) {
        let listener, open = true;
        const label = labels[id] = {
            parentElement: {id}, classList: {contains: () => open},
            addEventListener: (_, fn) => listener = fn,
            click() { listener?.(); open = !open; },
            get open() { return open; },
        };
        callbacks['.family-accordion > .label-wrap'](label);
        return label;
    }
    function panel(id, value = 'Open') {
        const input = {value, closest: () => ({id: id + '_state'})};
        callbacks['.family-accordion-state textarea'](input);
        return {input, label: mount(id)};
    }
    function mode(value) {
        context.opts.family_accordion_state = value;
        callbacks.changed();
    }
    return {mount, panel, mode};
}

const refs = 'txt2img_family_references', main = 'txt2img_family';
let page = boot();
const ref = page.panel(refs);
ref.label.click();
assert.equal(ref.input.saved, 'Collapsed');
assert.equal(page.mount(refs).open, false);
assert.equal(page.panel('img2img_family_references').label.open, true);
page.panel(main, 'Default').label.click();
page = boot();
assert.equal(page.panel(refs).label.open, false);
const family = page.panel(main, 'Default');
assert.equal(family.label.open, false);
page.mode('Hidden');
page.mode('Open');
assert.equal(family.label.open, true);
assert.equal(family.input.value, 'Default');
page.mode('Collapsed');
assert.equal(family.label.open, false);
assert.equal(page.mount(refs).open, false);
page.mount(refs).click();
assert.equal(boot().panel(refs, 'Collapsed').label.open, false);
const restricted = boot(true);
restricted.panel(refs).label.click();
assert.equal(restricted.mount(refs).open, false);
"""


def check_defaults_and_rows(data):
    import gradio as gr
    from modules import ui_loadsave
    from modules_forge import family_controls as fc
    from test.test_startup_load_perf import _make_family_stub

    fc.reset()
    path = os.path.join(data, 'ui-config.json')
    defaults = ui_loadsave.UiLoadsave(path)
    with gr.Blocks(analytics_enabled=False) as demo:
        c = fc.create(lambda key: f'txt2img_{key}', ('family', 'references', 'enhancer', 'dual_connector', 'mosstard'))
        fc.memo.state = gr.State(None)
        fc.bind_controls('txt2img', c, gr.Slider(), gr.Slider(), gr.Dropdown(), gr.Dropdown(), gr.Slider(), gr.Slider(), gr.Textbox())
    defaults.add_block(demo, 'txt2img')
    defaults.dump_defaults()
    key = 'txt2img/Reference images accordion/value'
    assert defaults.component_mapping[key] not in c.inputs
    assert defaults.component_mapping[key].value == 'Collapsed'
    values = ['Open' if k == key else item.value for k, item in defaults.component_mapping.items()]
    defaults.ui_apply(*values)
    restored = ui_loadsave.UiLoadsave(path)
    restored.add_block(demo, 'txt2img')
    assert restored.component_mapping[key].value == 'Open'
    assert restored.component_mapping['txt2img/Prompt enhancer accordion/value'].value == 'Collapsed'

    model = _make_family_stub('MOSSImage', shift=5.0)
    watched = [x.value for x in fc.watched]
    assert len(c.optional_rows) == 7 and all(row.visible is False for row in c.optional_rows)
    assert set(c.optional_rows).issubset(fc.outputs())
    with mock.patch.object(fc, 'loaded', return_value=(model, model.family, None)), mock.patch.object(fc, '_mosstard_state') as artist:
        artist.return_value = False, ['Off'], 'Off'
        first = fc.refresh_ui(None, *watched)
        assert 'open' not in first[c.accordion]
        assert all('visible' not in first[row] for row in c.optional_rows)
        artist.return_value = True, ['Automatic', 'Off'], 'Automatic'
        model.sd_checkpoint_info.filename = 'other.safetensors'
        switched = fc.refresh_ui(first[fc.memo.state], *watched)
        for panel in (c.accordion, c.references, c.enhancer):
            assert 'open' not in switched[panel]
        for row, feature in c.optional_rows.items():
            assert switched[row].get('visible', False) == (feature == 'artist')
        artist.return_value = False, ['Off'], 'Off'
        back = fc.refresh_ui(switched[fc.memo.state], *watched)
        assert all(back[row].get('visible') is False for row, feature in c.optional_rows.items() if feature == 'artist')


def main():
    if node := shutil.which('node'):
        subprocess.run([node, '-e', NODE_CHECK], cwd=ROOT, check=True)
    else:
        print('SKIP browser state checks (node not found)')
    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [str(ROOT / 'launch.py'), '--always-cpu', '--skip-prepare-environment', '--data-dir', data, '--no-download-sd-model']
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        check_defaults_and_rows(data)
    print('OK')


def test_family_accordions():
    subprocess.run([sys.executable, '-I', '-B', __file__], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
