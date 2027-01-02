"""Text labels, noise parity and saved PNGs with the real CPU RNG."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def check_seeds(folder):
    from PIL import Image
    import torch
    from comfy.utils import string_to_seed
    from modules import images, infotext_utils, processing, seed_utils, shared

    label = "Rinkah-2027"
    variation = '  Ñ, 東京: "🪴"\\\nSeed: 17  '
    number = 2754877823
    other = string_to_seed(variation.encode("utf-8"))
    assert processing.get_fixed_seed(label) == number
    assert processing.get_fixed_seed(label.lower()) != number
    for value in ("00123", "+5", "0", " 12 ", "18446744073709551615", -2, 0):
        assert processing.get_fixed_seed(value) == int(value)
    with patch.object(processing.random, "randrange", side_effect=range(5)):
        assert [processing.get_fixed_seed(value) for value in (None, "", " ", "-1", -1)] == list(range(5))

    for cls in (processing.StableDiffusionProcessingTxt2Img, processing.StableDiffusionProcessingImg2Img):
        p = cls(prompt="cloud", seed=label, subseed=variation, subseed_strength=0.35)
        processing.fix_seed(p)
        assert (p.seed, p.subseed, p.seed_text, p.subseed_text) == (number, other, label, variation)
        with patch.dict(shared.opts.data, randn_source="CPU"):
            for strength in (0, 0.35):
                actual = processing.create_random_tensors((4, 8, 8), [p.seed], [p.subseed], strength)
                expected = processing.create_random_tensors((4, 8, 8), [number], [other], strength)
                assert torch.equal(actual, expected)

        p.all_negative_prompts = ["", ""]
        for strength in (0, 0.35):
            p.subseed_strength = strength
            for i in range(2):
                seeds = [number, number if strength else number + 1]
                info = processing.create_infotext(p, ["cloud"] * 2, seeds, [other, other + 1], index=i)
                path = folder / "output.png"
                images.save_image_with_geninfo(Image.new("RGB", (64, 64)), info, path)
                with Image.open(path) as image:
                    restored, _ = images.read_info_from_image(image)
                params = infotext_utils.parse_generation_parameters(restored, [], extract_styles=False)
                assert params["Seed"] == str(seeds[i]) and params["Seed text"] == label
                assert seed_utils.seed_for_display(params) == (label if seeds[i] == number else str(number + 1))
                if strength:
                    assert params["Variation seed text"] == variation
                    assert params["Variation seed"] == str(other + i)
                    assert seed_utils.seed_for_display(params, variation=True) == (variation if not i else str(other + 1))
                else:
                    assert "Variation seed text" not in params and "Variation seed" not in params

        seed_utils.set_seed(p, "42")
        assert p.seed == 42 and p.seed_text is None
        p.subseed_strength = 0
        numeric = processing.create_infotext(p, ["cloud"], [42], [other])
        assert "Seed: 42" in numeric and "seed text" not in numeric.lower()


def test_seed_processing():
    subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, check=True, timeout=120)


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
        check_seeds(Path(data))
        print("OK numeric and text seeds, CPU noise parity, PNG round trip and batch offsets")
