import importlib.util
from itertools import product
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def check_gallery_seeds():
    from modules import processing, scripts, shared, txt2img
    from modules.processing_scripts.seed import ScriptSeed

    def infotext(seed, subseed, prompt="a cat", negative="old negative"):
        return f"{prompt}\nNegative prompt: {negative}\nSteps: 20, Size: 64x64, Seed: {seed}, Variation seed: {subseed}"

    def upscale_infotext(seed, subseed):
        return infotext(seed, subseed, "processed cat", "processed negative")

    seed_script = ScriptSeed()
    seed_script.filename = __file__
    seed_script.args_from = 1
    seed_script.args_to = 7
    runner = scripts.ScriptRunner()
    runner.alwayson_scripts = [seed_script]
    source = [Image.new("RGB", (64, 64), (i, 0, 0)) for i in range(4)]
    gallery = [(im, None) for im in source]
    info = json.dumps({
        "index_of_first_image": 1,
        "infotexts": ["grid", infotext(11, 21), infotext(12, 22)],
        "all_seeds": [11, 12], "all_subseeds": [21, 22], "seed": 11, "subseed": 21,
        "all_prompts": [" a cat ", "a cat"], "all_negative_prompts": ["old negative", " old negative "],
        "prompt": " a cat ", "negative_prompt": "old negative",
    })
    req = SimpleNamespace(username="test")

    expected = []
    labels = []
    result_image = Image.new("RGB", (80, 80))

    def finish_processing(p):
        assert (p.batch_size, p.n_iter, p.do_not_save_grid, p.enable_hr) == (1, 1, True, True)
        assert (p.seed, p.subseed) == expected.pop(0)
        labels.append((p.seed_text, p.subseed_text))
        assert p.subseed_strength == 0.5
        processing.fix_seed(p)
        text = upscale_infotext(p.seed, p.subseed)
        return processing.Processed(
            p, [result_image], p.seed, text, subseed=p.subseed,
            all_prompts=[" processed cat "], all_negative_prompts=["processed negative"],
        )

    def upscale(index, seed=91, subseed=92, images=gallery, generation_info=info):
        return txt2img.txt2img_upscale_function(
            "test", req, images, index, generation_info,
            "a cat", "", [], 3, 4, 7.0, 64, 64, False, 0.5, 1.25, "Latent",
            0, 0, 0, "Use same checkpoint", "Use same sampler", "Use same scheduler",
            "", "", 0.0, 0.0, "Use same", "Use same", [],
            0, seed, True, subseed, 0.5, 0, 0,
        )

    assert shared.opts.txt2img_upscale_same_seed is True
    with mock.patch.object(scripts, "scripts_txt2img", runner), \
         mock.patch.object(processing, "process_images", side_effect=finish_processing), \
         mock.patch.dict(shared.opts.data, {"hires_button_gallery_inset": False}):
        expected.append((12, 22))
        items, text, html, _ = upscale("2")
        data = json.loads(text)
        assert items[2] is result_image and len(items) == 4
        assert data["all_seeds"] == [11, 12] and data["all_subseeds"] == [21, 22]
        assert data["infotexts"][2] == upscale_infotext(12, 22) and "Seed: 12" in html
        assert data["all_prompts"] == [" a cat ", " processed cat "]
        assert data["all_negative_prompts"] == ["old negative", "processed negative"]
        assert (data["prompt"], data["negative_prompt"]) == (" a cat ", "old negative")

        with mock.patch.dict(shared.opts.data, {
            "txt2img_upscale_same_seed": False, "hires_button_gallery_inset": True,
        }):
            expected.append((91, 92))
            items, text, _, _ = upscale(1)
        data = json.loads(text)
        assert items[2] is result_image and len(items) == 5
        assert data["all_seeds"] == [11, 91, 12] and data["all_subseeds"] == [21, 92, 22]
        assert data["infotexts"][1:] == [infotext(11, 21), upscale_infotext(91, 92), infotext(12, 22)]
        assert data["all_prompts"] == [" a cat ", " processed cat ", "a cat"]
        assert data["all_negative_prompts"] == ["old negative", "processed negative", " old negative "]
        assert (data["prompt"], data["negative_prompt"]) == (" a cat ", "old negative")

        expected.append((91, 92))
        _, text, _, _ = upscale(2, images=items, generation_info=text)
        assert json.loads(text)["infotexts"][2] == upscale_infotext(91, 92)

        with_text = json.loads(info)
        with_text["infotexts"][1] = infotext(2754877823, 21) + ', Seed text: "Rinkah-2027"'
        expected.append((2754877823, 21))
        upscale(1, seed="different", subseed="another", generation_info=json.dumps(with_text))
        assert labels[-1] == ("Rinkah-2027", None)

        stale = json.loads(text)
        del stale["all_prompts"]
        stale["all_negative_prompts"] = ["stale negative"]
        expected.append((11, 21))
        _, text, _, _ = upscale(1, images=items, generation_info=json.dumps(stale))
        data = json.loads(text)
        assert data["all_prompts"] == [" processed cat ", "processed cat", "a cat"]
        assert data["all_negative_prompts"] == ["processed negative", "processed negative", "old negative"]
        assert (data["prompt"], data["negative_prompt"]) == (" processed cat ", "processed negative")

        with mock.patch.dict(shared.opts.data, {"txt2img_upscale_same_seed": False}), \
             mock.patch.object(processing.random, "randrange", side_effect=[71, 72]) as rand:
            expected.append((-1, -1))
            _, text, _, _ = upscale(-1, seed=-1, subseed=-1)
            assert rand.call_count == 2
        data = json.loads(text)
        assert data["seed"] == 71 and data["subseed"] == 72
        assert data["all_seeds"] == [71, 12] and data["all_subseeds"] == [72, 22]
        assert data["infotexts"][1] == upscale_infotext(71, 72)
        assert (data["prompt"], data["negative_prompt"]) == (" processed cat ", "processed negative")

        with mock.patch.dict(shared.opts.data, {
            "txt2img_upscale_same_seed": False, "hires_button_gallery_inset": True,
        }):
            expected.append((91, 92))
            items, text, _, _ = upscale(0, images=gallery[:1], generation_info="{}")
        data = json.loads(text)
        assert len(items) == 2 and items[1] is result_image
        assert data["infotexts"] == [None, upscale_infotext(91, 92)]
        assert data["all_seeds"] == [-1, 91] and data["all_subseeds"] == [-1, 92]
        assert data["all_prompts"] == ["", " processed cat "]
        assert data["all_negative_prompts"] == ["", "processed negative"]

        for idx, source_items in ((0, gallery), (0, gallery[:1]), (3, gallery)):
            returned, text, html, _ = upscale(idx, images=source_items)
            assert returned is source_items and text == info and "Unable to upscale" in html

    scripted_images = [Image.new("RGB", (80, 80)) for _ in range(3)]
    scripted_text = infotext(31, 41, "script prompt", "script negative")
    scripted = SimpleNamespace(
        images=scripted_images, index_of_first_image=1,
        infotexts=[None, scripted_text], info=scripted_text, comments="",
        all_prompts=(" script sample 1 ", "script sample 2"),
        all_negative_prompts=["incomplete"],
        all_seeds=(31, 32),
    )
    with mock.patch.object(scripts, "scripts_txt2img", runner), \
         mock.patch.object(runner, "run", return_value=scripted), \
         mock.patch.dict(shared.opts.data, {"hires_button_gallery_inset": True}):
        items, text, _, _ = upscale(1)
    data = json.loads(text)
    assert items[2:5] == scripted_images and len(items) == 7
    assert data["index_of_first_image"] == 1
    assert data["infotexts"] == ["grid", infotext(11, 21), None, scripted_text, None, infotext(12, 22)]
    assert data["all_prompts"] == [" a cat ", "", " script sample 1 ", "script sample 2", "a cat"]
    assert data["all_negative_prompts"] == ["old negative", "", "script negative", "", " old negative "]
    assert data["all_seeds"] == [11, -1, 31, 32, 12] and data["all_subseeds"] == [21, -1, 41, -1, 22]

    assert not expected

    def finish_variants(p):
        assert (p.batch_size, p.n_iter, p.do_not_save_grid, p.enable_hr) == (4, 3, True, True)
        assert p.firstpass_image.size == (64, 64)
        processing.fix_seed(p)
        count = p.batch_size * p.n_iter
        seeds = [p.seed] * count
        subseeds = list(range(p.subseed, p.subseed + count))
        prompts = [f" variant {i} " for i in range(count)]
        negatives = [f"negative {i}" for i in range(count)]
        texts = [infotext(seed, subseed, prompt.strip(), negative)
                 for seed, subseed, prompt, negative in zip(seeds, subseeds, prompts, negatives)]
        rendered = 5 if shared.state.interrupted else count
        return processing.Processed(
            p, [result_image] * rendered, p.seed, texts[0], subseed=p.subseed,
            all_prompts=prompts, all_negative_prompts=negatives, all_seeds=seeds,
            all_subseeds=subseeds, infotexts=texts[:rendered],
        )

    assert shared.opts.txt2img_upscale_single_batch is True
    for insert, same_seed, interrupted in ((False, True, False), (True, False, True)):
        with mock.patch.object(scripts, "scripts_txt2img", runner), \
             mock.patch.object(processing, "process_images", side_effect=finish_variants), \
             mock.patch.object(shared.state, "interrupted", interrupted), \
             mock.patch.dict(shared.opts.data, {
                 "txt2img_upscale_single_batch": False, "hires_button_gallery_inset": insert,
                 "txt2img_upscale_same_seed": same_seed,
             }):
            items, text, _, _ = upscale(1)
        data = json.loads(text)
        count = 5 if interrupted else 12
        seed, subseed = (11, 21) if same_seed else (91, 92)
        start = 1 + int(insert)
        assert len(items) == 3 + int(insert) + count
        assert items[start:start + count] == [result_image] * count
        assert data["all_seeds"][start - 1:start - 1 + count] == [seed] * count
        assert data["all_subseeds"][start - 1:start - 1 + count] == list(range(subseed, subseed + count))
        assert data["all_prompts"][start - 1:start - 1 + count] == [f" variant {i} " for i in range(count)]
        assert data["all_negative_prompts"][start - 1:start - 1 + count] == [f"negative {i}" for i in range(count)]
        assert data["infotexts"][start:start + count] == [
            infotext(seed, subseed + i, f"variant {i}", f"negative {i}") for i in range(count)
        ]
        assert data["index_of_first_image"] == 1
        assert data["infotexts"][-1] == infotext(12, 22)
        assert items[-1].getpixel((0, 0)) == source[-1].getpixel((0, 0))

        with mock.patch.object(scripts, "scripts_txt2img", runner), \
             mock.patch.object(processing, "process_images", side_effect=finish_processing), \
             mock.patch.dict(shared.opts.data, {"txt2img_upscale_same_seed": True}):
            expected.append((seed, subseed + 1))
            _, text, _, _ = upscale(start + 1, images=items, generation_info=text)
            assert json.loads(text)["infotexts"][start + 1] == upscale_infotext(seed, subseed + 1)
    assert not expected
    print("OK gallery: seeds, prompt metadata, grids, control images, scripted outputs, and upscale variants")


def check_xyz_order():
    from modules import processing, shared

    spec = importlib.util.spec_from_file_location("xyz_grid_settings_tested", ROOT / "scripts/xyz_grid.py")
    xyz = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(xyz)
    script = xyz.Script()
    script.current_axis_options = [
        xyz.AxisOption("Nothing", str, lambda *args: None),
        xyz.AxisOption("Test X", int, xyz.apply_field("test_x"), cost=1.0),
        xyz.AxisOption("Test Y", int, xyz.apply_field("test_y"), cost=0.7),
        xyz.AxisOption("Test Z", int, xyz.apply_field("test_z")),
    ]
    executed = []

    def process_cell(p):
        coord = p.test_x, p.test_y, p.test_z
        executed.append(coord)
        text = str(coord)
        return processing.Processed(p, [Image.new("RGB", (8, 8), coord)], seed=1, info=text)

    def run():
        executed.clear()
        p = processing.StableDiffusionProcessingTxt2Img(prompt="test", seed=1, width=8, height=8)
        result = script.run(
            p, 1, "1,2", [], 2, "3,4", [], 3, "5,6", [],
            False, False, False, 0, True, False, True, False, False, False, 0, True,
        )
        return list(executed), [im.getpixel((0, 0)) for im in result.images[1:]], result.infotexts[1:]

    assert shared.opts.xyz_use_cost is True
    with mock.patch.object(xyz, "process_images", side_effect=process_cell), \
         mock.patch.object(processing, "create_infotext", return_value="grid"), \
         mock.patch.object(xyz.modules.sd_models, "reload_model_weights"), \
         mock.patch.object(xyz.modules.sd_vae, "reload_vae_weights"), \
         mock.patch.dict(shared.opts.data, {"return_grid": False, "grid_save": False}):
        optimized, pixels_optimized, texts_optimized = run()
        with mock.patch.dict(shared.opts.data, {"xyz_use_cost": False}):
            manual, pixels_manual, texts_manual = run()

    expected_manual = [(x, y, z) for z, y, x in product((5, 6), (3, 4), (1, 2))]
    assert optimized == list(product((1, 2), (3, 4), (5, 6)))
    assert manual == pixels_optimized == pixels_manual == expected_manual
    assert texts_optimized == texts_manual == list(map(str, expected_manual))
    print("OK XYZ: runtime setting controls time order and preserves grid coordinates and infotext")


def check_xyz_failed_cell_cleanup_and_gallery_height():
    from modules import devices, extra_networks, processing, shared
    from modules_forge import native_pipeline

    spec = importlib.util.spec_from_file_location("xyz_grid_cleanup_tested", ROOT / "scripts/xyz_grid.py")
    xyz = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(xyz)
    script = xyz.Script()
    script.current_axis_options = [
        xyz.AxisOption("Nothing", str, lambda *args: None),
        xyz.AxisOption("Test X", int, xyz.apply_field("test_x")),
    ]

    p = processing.StableDiffusionProcessingTxt2Img(
        prompt="test",
        seed=1,
        width=8,
        height=8,
        override_settings={"CLIP_stop_at_last_layers": 1},
    )
    processing.StableDiffusionProcessing.cached_c = ["c", "c", "c"]
    processing.StableDiffusionProcessing.cached_uc = ["u", "u", "u"]
    processing.StableDiffusionProcessingTxt2Img.cached_hr_c = ["hc", "hc", "hc"]
    processing.StableDiffusionProcessingTxt2Img.cached_hr_uc = ["hu", "hu", "hu"]
    p.cached_hr_perp_uc = ["p", "p"]

    deactivated = []
    closed_cells = []
    torch_gc_calls = []
    cond_cache_clears = []
    seen_extra_data = []
    seen_overrides = []
    orig_close = processing.StableDiffusionProcessingTxt2Img.close

    def tracked_close(self):
        closed_cells.append(self.test_x)
        return orig_close(self)

    def process_cell(pc):
        seen_extra_data.append(pc.extra_network_data)
        seen_overrides.append(dict(pc.override_settings))
        pc.override_settings["mutated"] = pc.test_x
        if pc.test_x == 1:
            pc.extra_network_data = {"lora": ["dummy"]}
            shared.state.current_latent = "stale_latent"
            raise RuntimeError("boom cell 1")
        pc.all_prompts = [pc.prompt]
        pc.all_seeds = [pc.seed]
        pc.all_subseeds = [pc.subseed]
        return processing.Processed(pc, [Image.new("RGB", (8, 8), (pc.test_x, 0, 0))], seed=pc.seed, info=f"cell-{pc.test_x}")

    with mock.patch.object(xyz, "process_images", side_effect=process_cell), \
         mock.patch.object(xyz.errors, "display"), \
         mock.patch.object(extra_networks, "deactivate", side_effect=lambda pc, data: deactivated.append((pc.test_x, data))), \
         mock.patch.object(processing.StableDiffusionProcessingTxt2Img, "close", tracked_close), \
         mock.patch.object(devices, "torch_gc", side_effect=lambda: torch_gc_calls.append(True)), \
         mock.patch.object(native_pipeline, "clear_cond_cache", side_effect=lambda: cond_cache_clears.append(True)), \
         mock.patch.object(processing, "create_infotext", side_effect=lambda pc, *a, **kw: f"grid-from-{pc.test_x}"), \
         mock.patch.object(xyz.modules.sd_models, "reload_model_weights"), \
         mock.patch.object(xyz.modules.sd_vae, "reload_vae_weights"), \
         mock.patch.dict(shared.opts.data, {"return_grid": True, "grid_save": False, "persistent_cond_cache": True}):
        result = script.run(
            p, 1, "1,2", [], 0, "", [], 0, "", [],
            False, False, False, 0, True, False, True, False, False, False, 0, True,
        )

    assert seen_extra_data == [None, None], seen_extra_data
    assert seen_overrides == [{"CLIP_stop_at_last_layers": 1}, {"CLIP_stop_at_last_layers": 1}], seen_overrides
    assert p.override_settings == {"CLIP_stop_at_last_layers": 1}
    assert deactivated == [(1, {"lora": ["dummy"]})], deactivated
    assert closed_cells == [1], closed_cells
    assert shared.state.current_latent is None
    assert processing.StableDiffusionProcessing.cached_c == [None, None, None]
    assert processing.StableDiffusionProcessing.cached_uc == [None, None, None]
    assert processing.StableDiffusionProcessingTxt2Img.cached_hr_c == [None, None, None]
    assert processing.StableDiffusionProcessingTxt2Img.cached_hr_uc == [None, None, None]
    assert p.cached_hr_perp_uc == [None, None]
    assert len(cond_cache_clears) >= 1
    assert len(torch_gc_calls) >= 1
    assert result.infotexts[0] == "grid-from-2", result.infotexts

    ui_js = (ROOT / "javascript/ui.js").read_text(encoding="utf-8")
    css = (ROOT / "style.css").read_text(encoding="utf-8")
    assert "applyGalleryHeightOption" in ui_js and "--gallery-height" in ui_js
    assert "onOptionsAvailable(applyGalleryHeightOption)" in ui_js
    assert "var(--gallery-height, auto)" in css and "var(--gallery-height, 768px)" in css
    assert "#video_gallery, #audio_gallery" in css
    print("OK XYZ + gallery height: failed cell cleans up extra networks/caches/VRAM, grid infotext falls back, and --gallery-height CSS var is wired")


def main():
    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [
            str(ROOT / "launch.py"), "--always-cpu", "--skip-torch-cuda-test",
            "--skip-load-model-at-start", "--no-download-sd-model", "--data-dir", data,
        ]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        check_gallery_seeds()
        check_xyz_order()
        check_xyz_failed_cell_cleanup_and_gallery_height()


def test_gallery_xyz_settings():
    import subprocess

    result = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    main()
