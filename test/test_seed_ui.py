"""CPU-only Gradio checks for text seeds, PNG Info and gallery transfers."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def run_checks():
    import gradio as gr

    from modules import infotext_utils as it, seed_utils, shared, ui_loadsave
    from modules.processing_scripts.seed import ScriptSeed

    def controls(tab):
        script = ScriptSeed()
        script.tabname = tab
        script.is_img2img = tab == "img2img"
        seed, _, variation, *_ = script.ui(script.is_img2img)
        assert isinstance(seed, gr.Textbox) and isinstance(variation, gr.Textbox)
        assert seed.elem_id == f"{tab}_seed" and variation.elem_id == f"{tab}_subseed"
        assert variation.value == "-1"
        info = gr.Textbox(elem_id=f"generation_info_{tab}")
        for elem_id, callback in script.on_after_component_elem_id:
            assert elem_id == info.elem_id
            callback(SimpleNamespace(component=info))
        return script, seed, variation, info

    text, variation_text = "123x456", 'Árbol 2, "sur": 4'
    number, variation_number = map(seed_utils.normalize_seed, (text, variation_text))
    params = (f"sky\nSteps: 5, Seed: {number}, Seed text: {json.dumps(text)}, "
              f"Variation seed: {variation_number}, Variation seed text: {json.dumps(variation_text)}, "
              "Variation seed strength: 0.5, Size: 32x48")
    numeric = "sky\nSteps: 5, Seed: 00123, Size: 32x48"
    stale = params.replace(f"Seed: {number},", "Seed: 789,")

    with gr.Blocks() as demo:
        source, seed, variation, info = controls("txt2img")
        assert seed.value == "-1"
        with patch.object(shared.cmd_opts, "use_textbox_seed", True):
            dest, other_seed, _, _ = controls("img2img")
            assert other_seed.value == ""

        defaults = ui_loadsave.UiLoadsave("unused.json")
        defaults.ui_settings = {"txt2img/Seed/value": 1234, "txt2img/Variation seed/value": "abc"}
        defaults.add_component("txt2img/Seed", seed)
        defaults.add_component("txt2img/Variation seed", variation)
        assert seed.value == "1234" and variation.value == "abc"
        assert not list(defaults.iter_changes(defaults.ui_settings, [seed.value, variation.value]))

        paste = gr.Button("Paste PNG Info")
        source_text = gr.Textbox(elem_id="pnginfo_generation_info")
        it.connect_paste(paste, dest.infotext_fields, source_text, None, "img2img")
        gallery = gr.Gallery()
        it.add_paste_fields("txt2img", None, source.infotext_fields)
        it.add_paste_fields("img2img", None, dest.infotext_fields)
        buttons = {}
        for enabled in (True, False):
            buttons[enabled] = gr.Button("Send")
            binding = it.ParamBinding(buttons[enabled], "img2img", source_tabname="txt2img",
                                      source_image_component=gallery, generation_info=info)
            with patch.dict(shared.opts.data, send_seed=enabled), patch.object(it, "registered_param_bindings", [binding]):
                it.connect_paste_params_buttons()

    def events(button):
        return [demo.fns[dep["id"]] for dep in demo.get_config_file()["dependencies"]
                if (button._id, "click") in map(tuple, dep["targets"]) and dep["backend_fn"]]

    def reuse(name):
        button = next(block for block in demo.blocks.values() if block.elem_id == f"txt2img_reuse_{name}")
        return events(button)[0].fn

    p = SimpleNamespace()
    source.setup(p, text, True, variation_text, 0.5, 0, 0)
    assert (p.seed, p.subseed, p.subseed_strength) == (number, variation_number, 0.5)
    source.setup(p, "00123", True, "", 0.5, 0, 0)
    assert (p.seed, p.subseed) == (123, -1)

    pasted = events(paste)[0].fn
    result = pasted(params)
    assert [v["value"] for v in result[:4]] == [text, True, variation_text, 0.5]
    assert pasted(numeric)[0]["value"] == "00123"
    assert pasted(numeric)[2] == gr.skip()
    assert pasted(numeric.replace("00123", text))[0]["value"] == text
    assert pasted(stale)[0]["value"] == "789"
    with patch.dict(shared.opts.data, infotext_skip_pasting=["Seed", "Variation seed"]):
        result = pasted(params)
        assert result[0] == result[2] == gr.skip()
    assert pasted("sky\nSteps: 8, Sampler: Euler, Size: 32x48")[0] == gr.skip()

    assert not events(buttons[False])
    send, = events(buttons[True])
    assert send.outputs == [other_seed]
    assert send.fn(["image"], params)[0]["value"] == text

    info = json.dumps({"infotexts": [numeric, params, stale]})
    assert reuse("seed")(info, "1") == text
    assert reuse("subseed")(info, "1") == variation_text
    assert reuse("seed")(info, "2") == "789"
    mapped = json.dumps({"gallery_infotext_indices": [0, None, 1], "infotexts": [numeric, params]})
    assert reuse("seed")(mapped, "1") == gr.skip()
    assert reuse("seed")(mapped, "2") == text


def test_seed_ui():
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
