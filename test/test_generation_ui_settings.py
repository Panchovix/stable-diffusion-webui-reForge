"""CPU regressions for prompt handling, gallery transfers and presentation-only settings."""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def check_javascript():
    if not shutil.which("node"):
        return
    subprocess.run(["node", "-e", r"""
const fs = require("fs"), vm = require("vm"), assert = require("assert");
const noop = () => {};
let guard, selected = 2;
const ctx = {
    onUiLoaded: noop, onUiUpdate: noop, onAfterUiUpdate: noop, onUiTabChange: noop,
    onOptionsChanged: noop, onElementMounted: noop, navigator: {}, opts: {},
    document: {addEventListener(type, fn, capture) {if (type === "click" && capture) guard = fn;}},
    setTimeout: noop, clearTimeout: noop
};
ctx.window = ctx;
vm.runInNewContext(fs.readFileSync("javascript/ui.js", "utf8"), ctx);
ctx.selected_gallery_index = () => selected;
const gallery = ["grid", "A", "B", "map"];
const info = {index_of_first_image: 1, infotexts: ["grid", "first", "second"]};
const send = () => ctx.extract_image_and_infotext(gallery, JSON.stringify(info));
assert.strictEqual(send()[0][0], "B");
assert.strictEqual(send()[1], "second");
selected = 0;
assert.strictEqual(send()[1], "");
selected = 3;
assert.strictEqual(send()[1], "");
info.gallery_infotext_indices = [null, 1, null, 2];
assert.strictEqual(send()[1], "second");
selected = 2;
assert.strictEqual(send()[1], "");
assert.strictEqual(ctx.extract_image_and_infotext(gallery, "invalid")[1], "");
assert.strictEqual(ctx.extract_image_and_infotext([], "{}")[0].length, 0);
let negative = "draft", prompted = 0, blocked = 0;
const paste = {closest: () => ({querySelector: () => ({value: negative})})};
const event = {target: {closest: () => paste}, preventDefault: noop, stopImmediatePropagation: () => blocked++};
ctx.confirm = () => {prompted++; return false;};
guard(event);
ctx.opts.paste_safe_guard = true;
guard(event);
ctx.confirm = () => {prompted++; return true;};
guard(event);
negative = "  ";
guard(event);
assert.strictEqual(prompted, 2);
assert.strictEqual(blocked, 1);
"""], cwd=ROOT, check=True)


def run_checks():
    import gradio as gr
    from PIL import Image
    from modules import infotext_utils as it, sd_models, sd_schedulers, shared, ui, ui_components, ui_loadsave
    from modules.processing_scripts import comments
    from modules_forge import family_controls

    for key, value in dict(send_image_info_not_ui=False, allow_i2i_send_info=False, send_cfg=False,
                           paste_safe_guard=False, enable_prompt_comments=True, img2img_autosize=False,
                           hide_schedulers=[]).items():
        assert getattr(shared.opts, key) == value, key

    text = '{"caption":"#fe9842 https://example.org/path"}'
    neg = "bad // literal"
    assert comments.strip_comments("first # ignored") == "first \n"
    with patch.dict(shared.opts.data, enable_prompt_comments=False):
        p = SimpleNamespace(all_prompts=[text], main_prompt=text, main_negative_prompt=neg, all_negative_prompts=[neg],
                            enable_hr=True, all_hr_prompts=[text], all_hr_negative_prompts=[neg],
                            hr_prompt=text, hr_negative_prompt=neg, hr_main_prompt=text, hr_main_negative_prompt=neg)
        comments.ScriptStripComments().process(p)
        assert p.all_prompts == p.all_hr_prompts == [text]
        assert p.all_negative_prompts == p.all_hr_negative_prompts == [neg]
        assert p.hr_prompt == p.hr_main_prompt == text and p.hr_negative_prompt == neg
        counter = SimpleNamespace(prompt=text)
        comments.before_token_counter(counter)
        assert counter.prompt == text
    print("PASS literal prompt, negative, Hires and token count")

    fields = [("Prompt", gr.Textbox()), ("Negative prompt", gr.Textbox()), ("Steps", gr.Number(value=20)),
              ("CFG scale", gr.Slider(value=7)), ("Seed", gr.Number(value=-1))]
    image = Image.new("RGB", (96, 128))
    send = it._gallery_transfer(it.send_image_and_dimensions, [object()] * 3, fields)
    params = "a blue teapot\nNegative prompt: smoke\nSteps: 2, Sampler: Euler, CFG scale: 4.5, Seed: 322, Size: 96x128"
    with patch.dict(shared.opts.data, send_size=True, infotext_skip_pasting=[]):
        result = send([image], params)
        assert result[:3] == [image, 96, 128]
        assert [v["value"] for v in result[3:]] == ["a blue teapot", "smoke", 2, 4.5, 322]
        assert all(v == gr.skip() for v in send([], ""))
        with patch.object(gr, "Warning"):
            for invalid in ("", "invalid", params + ", Script: X/Y/Z plot"):
                result = send([image], invalid)
                assert result[0] is image and result[1:] == [gr.skip()] * 7
        with patch.dict(shared.opts.data, send_size=False, infotext_skip_pasting=["Seed", "Negative prompt"]):
            result = send([image], params)
            assert result[1:3] == [gr.skip()] * 2 and result[4] == result[-1] == gr.skip()
    print("PASS matching gallery fields, no draft fallback, grid, send_size and skip fields")

    slider = SimpleNamespace(maximum=2048)
    name = "test-model"
    with patch.dict(shared.opts.data, sd_model_checkpoint=name), patch.dict(sd_models.checkpoint_aliases, {
            name: SimpleNamespace(family=SimpleNamespace(size_multiple=32))}):
        assert ui.img2img_upload_size(0, 100, slider, slider) == (gr.skip(), gr.skip())
        w, h = ui.img2img_upload_size(2570, 110, slider, slider)
        assert w["maximum"] == w["value"] == 2560 and h == 96
        assert ui.img2img_upload_size(12, 4, slider, slider) == (64, 64)
    print("PASS img2img dimensions respect model step, minimum and large sizes")

    original = list(sd_schedulers.schedulers)
    with patch.dict(shared.opts.data, hide_schedulers=["Karras", "flux2", "Automatic"]):
        labels = sd_schedulers.visible_scheduler_labels()
        assert "Karras" not in labels and "Flux2" not in labels and "Automatic" in labels
        assert sd_schedulers.visible_scheduler_labels(["Simple", "Karras"], selected="Karras") == ["Simple", "Karras"]
        assert sd_schedulers.visible_scheduler_labels(["Simple"], selected="Flux2") == ["Simple"]
        assert sd_schedulers.schedulers == original and sd_schedulers.schedulers_map["karras"].label == "Karras"
        with gr.Blocks():
            selector = ui_components.scheduler_dropdown("test_refiner_scheduler", use_same=True)
            saved = ui_loadsave.UiLoadsave("unused.json")
            saved.ui_settings = {"demo/value": "Karras"}
            saved.add_component("demo", selector)
            assert selector.value == "Karras"
            restored = family_controls.scheduler_update(selector, "Flux2")
            assert restored["value"] == "Flux2" and restored["choices"][0] == "Use same scheduler"
            assert "Flux2" in restored["choices"] and "Karras" not in restored["choices"]
    print("PASS scheduler filtering, UI defaults, restoration and unchanged sampler registry")
    check_javascript()


def test_generation_ui_settings():
    subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, check=True)


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [str(ROOT / "launch.py"), "--always-cpu", "--data-dir", data, "--skip-prepare-environment", "--no-download-sd-model"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        import modules.processing
        run_checks()
    print("OK")
