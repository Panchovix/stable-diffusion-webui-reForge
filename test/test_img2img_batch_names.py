"""Batch source names and collision-safe image saves."""
import errno
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def check_save_path(root):
    from modules import images, script_callbacks, shared

    original = root / "renamed.png"
    source = Image.new("RGB", (16, 16), "red")
    source.save(original)
    original_bytes = original.read_bytes()
    original_text = root / "renamed.txt"
    original_text.write_text("original", encoding="utf8")
    source = Image.new("RGB", (24, 24), "blue")
    before = []
    after = []

    def rename(params):
        before.append(params.filename)
        params.filename = str(original)

    with patch.dict(shared.opts.data, {
        "save_images_replace_action": "Add number suffix", "save_txt": True, "export_for_4chan": True,
        "target_side_length": 16, "enable_pnginfo": True, "stealth_pnginfo_opt": "None",
    }), patch.object(script_callbacks, "before_image_saved_callback", side_effect=rename), patch.object(
        script_callbacks, "image_saved_callback", side_effect=lambda params: after.append(params.filename)
    ):
        path, text = images.save_image(source, root, "", forced_filename="initial", info="generation", save_to_dirs=False)

    expected = root / "renamed-1.png"
    assert before == [str(root / "initial.png")], before
    assert path == source.already_saved_as == str(expected), (path, expected)
    assert after == [path]
    assert original.read_bytes() == original_bytes
    assert original_text.read_text(encoding="utf8") == "original"
    assert Path(text) == expected.with_suffix(".txt")
    assert Path(text).read_text(encoding="utf8") == "generation\n"
    with Image.open(expected) as saved:
        # LastPNG can encode a lossless flat colour as a palette index.
        assert saved.convert("RGBA").getpixel((0, 0)) == (0, 0, 255, 255)
        assert saved.info["parameters"] == "generation"
    with Image.open(expected.with_suffix(".jpg")) as exported:
        assert exported.size == (16, 16)
    # Some shares do not support the hard-link publish path.
    with patch.dict(shared.opts.data, {"save_images_replace_action": "Add number suffix", "export_for_4chan": False}), \
            patch.object(images.os, "link", side_effect=OSError(errno.EOPNOTSUPP, "no hard links")):
        fallback, _ = images.save_image(source, root, "", forced_filename="renamed", save_to_dirs=False)
        assert fallback == str(root / "renamed-2.png")
        assert original.read_bytes() == original_bytes
        with Image.open(fallback) as published:
            assert published.size == (24, 24)
    assert not list(root.glob("*.tmp"))

    with patch.dict(shared.opts.data, {"save_images_replace_action": "Replace", "export_for_4chan": False}):
        path, _ = images.save_image(source, root, "", forced_filename="renamed", save_to_dirs=False)
    assert path == str(original)
    with Image.open(original) as replaced:
        assert replaced.convert("RGBA").getpixel((0, 0)) == (0, 0, 255, 255)


def check_batch(root):
    from modules import images, img2img, processing, sd_models, shared

    sources = root / "input"
    sources.mkdir()
    nested = sources / "nested"
    nested.mkdir()
    for directory in (sources, nested):
        for ext in ("png", "jpg"):
            Image.new("RGB", (16, 16), "red").save(directory / f"photo[seed].{ext}")
    original_bytes = {path: path.read_bytes() for path in sources.rglob("*") if path.is_file()}

    def process_output(p):
        saved = []
        for p.iteration in range(p.n_iter):
            for p.batch_index in range(p.batch_size):
                if shared.opts.alpha_threshold:
                    image = Image.new("RGBA", (16, 16), (0, 0, 255, 15))
                else:
                    image = Image.new("RGB", (16, 16), "blue")
                filename, _ = images.save_image(image, p.outpath_samples, "", 314, p.prompt, p=p, info="batch")
                assert filename == image.already_saved_as
                if shared.opts.alpha_threshold:
                    assert image.getpixel((0, 0)) == (0, 0, 255, 15)
                    with Image.open(filename) as exported:
                        assert exported.convert("RGBA").getpixel((0, 0)) == (0, 0, 0, 0)
                        assert exported.info["parameters"] == "batch"
                saved.append(image)
        return SimpleNamespace(images=saved, infotexts=["batch"] * len(saved))

    def run(output, *, explicit=False, original_names=False, script=False, generations=1, batch_size=1, pattern="default-[seed]", numbered=False, alpha_threshold=0):
        p = SimpleNamespace(
            prompt="p", negative_prompt="", seed=314, subseed=0, cfg_scale=7.0, sampler_name="Euler", steps=2,
            override_settings={}, override_settings_restore_afterwards=True, n_iter=generations, batch_size=batch_size,
            outpath_samples=str(output), scripts=None,
        )
        with patch.dict(shared.opts.data, {
            "img2img_batch_use_original_name": original_names, "save_images_replace_action": "Replace",
            "save_images_add_number": numbered, "samples_filename_pattern": pattern, "export_for_4chan": False,
            "save_txt": False, "save_to_dirs": False, "grid_save": False, "save_init_img": False,
            "alpha_threshold": alpha_threshold, "stealth_pnginfo_opt": "None" if alpha_threshold else "Alpha",
        }), patch.object(processing, "process_images_inner", side_effect=process_output), patch.object(
            processing.sd_samplers, "fix_p_invalid_sampler_and_scheduler"
        ), patch.object(sd_models, "reload_model_weights_if_changed"), patch.object(
            img2img.modules.scripts, "scripts_img2img", SimpleNamespace(run=process_output if script else lambda p: None)
        ):
            inputs = [SimpleNamespace(name=str(path)) for path in original_bytes]
            result = img2img.process_batch(p, inputs, str(output) if explicit else "", "", ())
        return {Path(image.already_saved_as).name for image in result.images}

    default_names = run(root / "default")
    assert default_names == {"default-314.png", "default-314-1.png", "default-314-2.png", "default-314-3.png"}

    assert run(root / "alpha", alpha_threshold=16) == default_names

    explicit_names = run(root / "explicit", explicit=True, numbered=True)
    assert explicit_names == {f"{i:05}-photo[seed].png" for i in range(4)}

    script_names = run(root / "script", explicit=True, script=True)
    assert script_names == {"photo[seed].png", "photo[seed]-1.png", "photo[seed]-2.png", "photo[seed]-3.png"}

    # Use the input folder's symlink as output and a normal filename pattern that
    # resolves to an input file. Even with source names disabled, keep the input.
    overlap = root / "overlap"
    overlap.symlink_to(sources, target_is_directory=True)
    fixed_input = sources / "fixed.png"
    Image.new("RGB", (16, 16), "red").save(fixed_input)
    fixed_input_bytes = fixed_input.read_bytes()
    assert run(overlap, pattern="fixed") == {f"fixed-{n}.png" for n in range(1, 5)}
    assert fixed_input.read_bytes() == fixed_input_bytes
    overlap_names = run(overlap, original_names=True)
    assert overlap_names == {f"photo[seed]-{suffix}.png" for suffix in range(1, 5)}

    multi_names = run(root / "multiple", original_names=True, generations=2, batch_size=2)
    expect = {f"photo[seed]-{i}.png" for i in range(1, 5)}
    expect |= {f"photo[seed]-{i}-{j}.png" for i in range(1, 5) for j in range(1, 4)}
    assert multi_names == expect
    assert {path: path.read_bytes() for path in original_bytes} == original_bytes


def test_img2img_batch_names():
    subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, check=True)


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [__file__, "--always-cpu", "--skip-prepare-environment", "--no-download-sd-model", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        import modules.processing
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            check_save_path(root)
            check_batch(root)
    print("OK")
