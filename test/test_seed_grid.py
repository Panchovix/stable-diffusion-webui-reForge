"""Run the actual XYZ grid and infotext paths on CPU, with synthetic cells."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch
from zlib import crc32

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def check_seed_grid():
    from modules import infotext_utils, processing, shared
    from scripts import xyz_grid as xyz

    script = xyz.Script()
    script.current_axis_options = xyz.axis_options
    axes = {axis.label: n for n, axis in enumerate(xyz.axis_options)}
    seen = []

    def process_cell(p):
        seen.append((p.seed, p.seed_text, p.subseed, p.subseed_text))
        processing.fix_seed(p)
        p.all_prompts, p.all_negative_prompts = [p.prompt], [p.negative_prompt]
        p.all_seeds, p.all_subseeds = [p.seed], [p.subseed]
        info = processing.create_infotext(p, p.all_prompts, p.all_seeds, p.all_subseeds)
        return processing.Processed(p, [Image.new("RGB", (8, 8))], p.seed, info, subseed=p.subseed)

    def run(x, y=("Nothing", ""), z=("Nothing", ""), *, keep=False, vary=False, chunk=0, skip=False, subgrids=False):
        seen.clear()
        p = processing.StableDiffusionProcessingTxt2Img(
            prompt="test", seed="parent", subseed="parent2", subseed_strength=0.5, width=8, height=8,
        )
        result = script.run(
            p, axes[x[0]], x[1], [], axes[y[0]], y[1], [], axes[z[0]], z[1], [],
            False, False, skip, chunk, True, subgrids, keep, vary, vary, vary, 0, True,
        )
        assert (p.seed_text, p.subseed_text) == ("parent", "parent2")
        return result

    def params(text):
        return infotext_utils.parse_generation_parameters(text, [], extract_styles=False)

    with patch.object(xyz, "process_images", process_cell), \
            patch.object(xyz.modules.sd_models, "reload_model_weights"), \
            patch.object(xyz.modules.sd_vae, "reload_vae_weights"), \
            patch.object(xyz.images, "save_image") as save, \
            patch.dict(shared.opts.data, {"return_grid": False, "grid_save": True}):
        value = " niño,42 "
        seed, variation = crc32(value.encode()), crc32(b"blue7")
        csv = '" niño,42 ",0, 2-6(+2), 10-20[3], -1'
        with patch.object(xyz.random, "randrange", return_value=123) as rand:
            result = run(("Seed", csv), ("Var. seed", "blue7,9"))
        rand.assert_called_once()
        seeds = [seed, 0, 2, 4, 6, 10, 15, 20, 123]
        assert result.all_seeds == seeds * 2
        assert result.all_subseeds == [variation] * len(seeds) + [9] * len(seeds)
        assert [call.kwargs["seed"] for call in save.call_args_list] == [seed] + seeds * 2
        assert seen[0] == (seed, value, variation, "blue7") and seen[-1] == (123, None, 9, None)
        grid = params(result.infotexts[0])
        assert grid["X Values"] == csv and grid["Fixed X Values"] == ", ".join(map(str, seeds))
        assert grid["Y Values"] == "blue7,9" and grid["Fixed Y Values"] == f"{variation}, 9"
        assert grid["Seed text"] == value and grid["Variation seed text"] == "blue7"
        assert "Seed text" not in params(result.infotexts[-1])
        axis, values = shared.state.xyz_plot_x
        assert axis.format_value(None, axis, values[0]) == f"Seed: {value}"

        dimensions = run(("Seed", "123x456"))
        assert params(dimensions.infotexts[0])["X Values"] == "123x456"

        result = run(("Seed", "12,-1"), ("Steps", "1-2"), ("Var. seed", "blue7"), keep=True, vary=True)
        assert [item[0] for item in seen] == [12, -1, 14, -1]
        assert "Fixed X Values" not in params(result.infotexts[0])

        save.reset_mock()
        result = run(("Seed", "1, 2"), z=("Var. seed", "5-6"), subgrids=True)
        assert result.all_seeds == [1, 1, 1, 2, 1, 2]
        assert result.all_subseeds == [5, 6, 5, 5, 6, 6]
        assert params(result.infotexts[0])["Fixed Z Values"] == "5, 6"
        for call in save.call_args_list:
            assert str(call.kwargs["seed"]) == params(call.kwargs["info"])["Seed"]

        for skip, chunk in ((False, 0), (True, 0), (False, 2)):
            result = run(("Seed", "abc,abc,abc"), ("Steps", "1-2"), vary=True, chunk=chunk, skip=skip)
            offsets = [0, 1, 3, 4, 2, 5] if chunk else list(range(6))
            base = crc32(b"abc")
            assert [(s, text) for s, text, *_ in seen] == [(base + i, "abc") for i in offsets]
            assert len(result.images) == 6 + (0 if skip else 2 if chunk else 1)
            assert len(json.loads(result.js())["all_seeds"]) == len(result.images) - result.index_of_first_image
            if chunk:
                assert params(result.infotexts[5])["Seed"] == str(base + 2)


def test_seed_grid():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, capture_output=True, text=True, check=False, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [str(ROOT / "launch.py"), "--always-cpu", "--skip-torch-cuda-test", "--skip-load-model-at-start", "--no-download-sd-model", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        check_seed_grid()
