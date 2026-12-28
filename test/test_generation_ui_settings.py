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
                           send_sampling_params=True, preset_quick_save_sync_tabs=True,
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

    # Callable PasteFields (Sampler, Schedule type, Variant, Shift) pair across tabs for both UI and gallery Send to
    from modules import sd_samplers
    it.reset()
    with patch.dict(shared.opts.data, hide_schedulers=["Flux2"], send_seed=True, infotext_skip_pasting=[]):
        with gr.Blocks() as transfer_demo:
            t2i_gallery = gr.Gallery()
            t2i_info = gr.Textbox()
            btn_ui = gr.Button("Send UI")
            btn_gal = gr.Button("Send Gallery")
            t2i_prompt, i2i_prompt = gr.Textbox(), gr.Textbox()
            t2i_sampler, i2i_sampler = gr.Dropdown(choices=["Euler", "ER SDE"], value="ER SDE"), gr.Dropdown(choices=["Euler", "ER SDE"], value="Euler")
            t2i_sched, i2i_sched = ui_components.scheduler_dropdown("t2i_sched_test"), ui_components.scheduler_dropdown("i2i_sched_test")
            t2i_shift, i2i_shift = gr.Slider(value=5.0), gr.Slider(value=1.0)
            t2i_variant, i2i_variant = gr.Dropdown(choices=["None", "Edit"], value="Edit"), gr.Dropdown(choices=["None", "Edit"], value="None")
            i2i_img = gr.Image()

            it.add_paste_fields("txt2img", None, [
                it.PasteField(t2i_prompt, "Prompt", api="prompt"),
                it.PasteField(t2i_sampler, sd_samplers.get_sampler_from_infotext, api="sampler_name"),
                it.PasteField(t2i_sched, sd_samplers.get_scheduler_from_infotext, api="scheduler"),
                it.PasteField(t2i_shift, lambda d: d.get("Shift", d.get("Mu")), api="shift"),
                it.PasteField(t2i_variant, lambda d: d.get("Variant"), api="variant"),
            ])
            it.add_paste_fields("img2img", i2i_img, [
                it.PasteField(i2i_prompt, "Prompt", api="prompt"),
                it.PasteField(i2i_sampler, sd_samplers.get_sampler_from_infotext, api="sampler_name"),
                it.PasteField(i2i_sched, sd_samplers.get_scheduler_from_infotext, api="scheduler"),
                it.PasteField(i2i_shift, lambda d: d.get("Shift", d.get("Mu")), api="shift"),
                it.PasteField(i2i_variant, lambda d: d.get("Variant"), api="variant"),
            ])
            it.register_paste_params_button(it.ParamBinding(
                paste_button=btn_ui, tabname="img2img", source_tabname="txt2img",
                paste_field_names=["Sampler", "Schedule type", "Variant", "Shift"],
            ))
            it.register_paste_params_button(it.ParamBinding(
                paste_button=btn_gal, tabname="img2img", source_tabname="txt2img",
                source_image_component=t2i_gallery, generation_info=t2i_info,
                paste_field_names=["Sampler", "Schedule type", "Variant", "Shift"],
            ))
            it.connect_paste_params_buttons()

        t_deps = transfer_demo.get_config_file()["dependencies"]
        ui_dep = next(d for d in t_deps if (btn_ui._id, "click") in map(tuple, d.get("targets", [])) and d.get("inputs"))
        gal_dep = next(d for d in t_deps if (btn_gal._id, "click") in map(tuple, d.get("targets", [])) and d.get("inputs"))
        assert ui_dep["outputs"] == [i2i_prompt._id, i2i_sampler._id, i2i_sched._id, i2i_shift._id, i2i_variant._id]
        ui_res = transfer_demo.fns[ui_dep["id"]].fn("hello", "ER SDE", "Flux2", 5.0, "Edit")
        assert ui_res[0] == "hello" and ui_res[1] == "ER SDE"
        assert isinstance(ui_res[2], dict) and ui_res[2]["value"] == "Flux2" and "Flux2" in ui_res[2]["choices"]
        assert ui_res[3] == 5.0 and ui_res[4] == "Edit"

        gal_info = "hello\nSteps: 22, Sampler: ER SDE, Schedule type: Flux2, Shift: 5, Variant: Edit, Seed: 7"
        gal_res = transfer_demo.fns[gal_dep["id"]].fn([image], gal_info)
        assert gal_res[0] is image
        assert gal_res[1]["value"] == "hello"
        assert gal_res[2]["value"] == "ER SDE"
        assert gal_res[3]["value"] == "Flux2" and "Flux2" in gal_res[3]["choices"]
        assert gal_res[4]["value"] == 5.0 and gal_res[5]["value"] == "Edit"

        with patch.dict(shared.opts.data, infotext_skip_pasting=["Sampler", "Schedule type"]):
            gal_skip = transfer_demo.fns[gal_dep["id"]].fn([image], gal_info)
            assert gal_skip[2] == gr.skip() and gal_skip[3] == gr.skip() and gal_skip[4]["value"] == 5.0
    it.reset()
    print("PASS callable PasteFields (Sampler, Schedule type, Shift, Variant) transfer in UI and gallery Send to")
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
