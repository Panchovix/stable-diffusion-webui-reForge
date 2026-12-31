import importlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INFO = "a red apple on a wooden table\nSteps: 2, Sampler: Euler, Seed: 12345, Size: 64x64"


def save(image, folder, name):
    from PIL import Image
    from modules import images

    images.save_image(image, folder, "", info=INFO, forced_filename=name, save_to_dirs=False)
    saved = Image.open(os.path.join(folder, f"{name}.png"))
    saved.load()
    return saved


def lsb_only(a, b):
    return all((x ^ y) <= 1 for x, y in zip(a.tobytes(), b.tobytes()))


def run_checks(folder):
    from PIL import Image
    from modules import shared, stealth_infotext

    read = stealth_infotext.read_info_from_image_stealth
    shared.opts.data["stealth_pnginfo_opt"] = "Alpha"

    rgb = Image.new("RGB", (64, 64))
    rgb.putdata([(x * 4, y * 4, (x * y) % 256) for y in range(64) for x in range(64)])
    rgb_saved_in = rgb.copy()
    rgb_saved = save(rgb_saved_in, folder, "rgb")

    rgba = rgb.copy()
    rgba.putalpha(Image.linear_gradient("L").resize((64, 64)))
    rgba.paste((0, 0, 0, 0), (0, 0, 16, 16))
    rgba_in = rgba.copy()
    rgba_saved = save(rgba_in, folder, "rgba")

    opaque_in = rgb.convert("RGBA")
    opaque_saved = save(opaque_in, folder, "opaque")

    shared.opts.data["stealth_pnginfo_opt"] = "RGB"
    rgba_rgb_in = rgba.copy()
    rgba_rgb_saved = save(rgba_rgb_in, folder, "rgba-rgb-opt")
    shared.opts.data.pop("stealth_pnginfo_opt", None)

    alpha = rgba.getchannel("A")
    return {
        "RGB image, Alpha mode: RGB channels identical, alpha 254-255, info read back": rgb_saved.convert("RGB").tobytes() == rgb.tobytes() and rgb_saved.getchannel("A").getextrema() == (254, 255) and read(rgb_saved) == INFO,
        "RGB image, Alpha mode: the object returned by the API matches the saved file": rgb_saved_in.tobytes() == rgb_saved.tobytes(),
        "RGBA image with real alpha: alpha identical in the saved file and in the object": rgba_saved.getchannel("A").tobytes() == alpha.tobytes() and rgba_in.getchannel("A").tobytes() == alpha.tobytes(),
        "RGBA image with real alpha: RGB changes only in the low bit and the info is read back": lsb_only(rgba_saved.convert("RGB"), rgba.convert("RGB")) and read(rgba_saved) == INFO,
        "opaque RGBA image keeps the Alpha mode": opaque_saved.convert("RGB").tobytes() == rgb.tobytes() and opaque_saved.getchannel("A").getextrema() == (254, 255) and read(opaque_saved) == INFO,
        "RGBA image with the RGB option: alpha identical and info read back": rgba_rgb_saved.getchannel("A").tobytes() == alpha.tobytes() and read(rgba_rgb_saved) == INFO,
    }


def check_alpha_exports(folder):
    from PIL import Image
    from modules import images, script_callbacks, shared, stealth_infotext

    folder = Path(folder)
    alphas = (0, 1, 15, 16, 17, 254, 255)
    pixels = [(12, 34, 56, a) for a in alphas]
    source = Image.new("RGBA", (len(alphas), 1))
    source.putdata(pixels)
    source.info["source_marker"] = "unchanged"
    defaults = {
        "enable_pnginfo": True, "stealth_pnginfo_opt": "None", "webp_lossless": True,
        "save_txt": False, "export_for_4chan": False,
    }
    # A new config omits unchanged options. Stealth must then use the same
    # default as Settings, without altering pixels or removing ordinary metadata.
    for setting in (None, "None"):
        with patch.dict(shared.opts.data, defaults):
            if setting is None:
                shared.opts.data.pop("stealth_pnginfo_opt", None)
            assert shared.opts.stealth_pnginfo_opt == "None"
            for mode in ("RGB", "RGBA"):
                for ext in ("png", "webp"):
                    im = Image.new(mode, (64, 64), (26, 55, 89, 160) if mode == "RGBA" else (26, 55, 89))
                    raw = im.tobytes()
                    path, _ = images.save_image(im, folder, "", extension=ext, info=INFO,
                                                forced_filename=f"plain-{setting is None}-{mode}-{ext}", save_to_dirs=False)
                    with Image.open(path) as saved:
                        if saved.mode == "P" and ext == "png":
                            # LastPNG may index the same pixels, including palette alpha.
                            assert saved.convert("RGBA").tobytes() == im.convert("RGBA").tobytes(), (setting, mode)
                        else:
                            assert saved.mode == mode and saved.tobytes() == raw, (setting, mode, ext)
                        assert not stealth_infotext.read_info_from_image_stealth(saved)
                        assert images.read_info_from_image(saved)[0] == INFO
                    assert im.tobytes() == raw

    with patch.dict(shared.opts.data, defaults):
        for threshold in (0, 1, 16, 255):
            expected = [(0, 0, 0, 0) if a < threshold else pixel for a, pixel in zip(alphas, pixels)]
            for ext in ("png", "webp"):
                if threshold == 0 and ext == "webp":
                    continue
                filename = folder / f"preview-{threshold}.{ext}"
                with patch.dict(shared.opts.data, {"alpha_threshold": threshold}):
                    images.save_image_with_geninfo(source, INFO, str(filename), existing_pnginfo=dict(source.info))
                with Image.open(filename) as result:
                    # Binary alpha may also be encoded as RGB plus a tRNS key.
                    if ext == "png" and (result.mode == "P" or "transparency" in result.info):
                        result = result.convert("RGBA")
                    assert result.mode == "RGBA", (threshold, ext, result.mode)
                    assert [result.getpixel((x, 0)) for x in range(len(alphas))] == expected, (threshold, ext)
                    assert images.read_info_from_image(result)[0] == INFO, (threshold, ext)
                    if ext == "png":
                        assert result.info["source_marker"] == "unchanged"
        assert [source.getpixel((x, 0)) for x in range(len(alphas))] == pixels
        assert source.info == {"source_marker": "unchanged"}

    for mode in ("Alpha", "RGB"):
        for ext in ("png", "webp"):
            # Include hidden RGB in the pixels the Stealth RGB payload will use.
            rgba = Image.new("RGBA", (64, 64), (12, 34, 56, 15))
            rgba.paste((12, 34, 56, 16), (32, 0, 64, 64))
            original = rgba.tobytes()
            rgba.info["source_marker"] = "unchanged"
            before, after = [], []

            def before_save(params):
                before.append(params.image)
                params.filename = str(folder / f"filtered-{ext}-{mode}.{ext}")

            def after_save(params):
                after.append((params.image, params.filename, params.image.already_saved_as))

            settings = {**defaults, "alpha_threshold": 16, "stealth_pnginfo_opt": mode, "webp_lossless": False}
            with patch.dict(shared.opts.data, settings), patch.object(
                script_callbacks, "before_image_saved_callback", side_effect=before_save
            ), patch.object(script_callbacks, "image_saved_callback", side_effect=after_save):
                path, _ = images.save_image(
                    rgba, folder, "", extension=ext, info=INFO, existing_info=dict(rgba.info),
                    forced_filename="callback-input", save_to_dirs=False,
                )

            assert rgba.tobytes() == original and rgba.info == {"source_marker": "unchanged"}
            assert before[0] is not rgba and after == [(before[0], path, path)]
            assert rgba.already_saved_as == path == str(folder / f"filtered-{ext}-{mode}.{ext}")
            with Image.open(path) as result:
                assert result.tobytes() == before[0].tobytes(), (ext, mode)
                assert result.getpixel((63, 63)) == (12, 34, 56, 16), (ext, mode)
                assert result.getpixel((31, 63)) == (0, 0, 0, 0), (ext, mode)
                assert result.getpixel((0, 0))[3] == 0, (ext, mode)
                assert images.read_info_from_image(result)[0] == INFO, (ext, mode)
                assert stealth_infotext.read_info_from_image_stealth(result) == INFO, (ext, mode)

    # An explicit RGB payload needs lossless WebP even if the alpha filter is off.
    for mode in ("RGB", "RGBA"):
        im = Image.new(mode, (64, 64), (12, 34, 56, 133) if mode == "RGBA" else (12, 34, 56))
        with patch.dict(shared.opts.data, {**defaults, "stealth_pnginfo_opt": "RGB", "webp_lossless": False}):
            path, _ = images.save_image(im, folder, "", extension="webp", info=INFO,
                                        forced_filename=f"unfiltered-{mode}", save_to_dirs=False)
        with Image.open(path) as result:
            assert result.mode == mode
            assert stealth_infotext.read_info_from_image_stealth(result) == INFO

    # RGB carries three bits per pixel. The final pixel may have only one or
    # two remaining payload bits and must still select lossless WebP.
    for text in ("a", "ab", "abc"):
        rgba = Image.new("RGBA", (64, 64), (12, 34, 56, 15))
        rgba.paste((12, 34, 56, 128), (32, 0, 64, 64))
        with patch.dict(shared.opts.data, {**defaults, "stealth_pnginfo_opt": "Alpha", "webp_lossless": False, "alpha_threshold": 16}):
            path, _ = images.save_image(rgba, folder, "", extension="webp", info=text, forced_filename=f"tail-{len(text)}", save_to_dirs=False)
        with Image.open(path) as result:
            assert stealth_infotext.read_info_from_image_stealth(result) == text, text

    # The Alpha payload may itself create pixels below the highest threshold.
    for ext in ("png", "webp"):
        rgba = Image.new("RGBA", (64, 64), (12, 34, 56, 255))
        with patch.dict(shared.opts.data, {**defaults, "stealth_pnginfo_opt": "Alpha", "alpha_threshold": 255}):
            path, _ = images.save_image(
                rgba, folder, "", extension=ext, info=INFO, forced_filename=f"opaque-{ext}", save_to_dirs=False,
            )
        with Image.open(path) as result:
            assert result.getchannel("A").getextrema() == (254, 255), ext
            assert stealth_infotext.read_info_from_image_stealth(result) == INFO, ext
        assert rgba.getchannel("A").getextrema() == (255, 255)


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_checks(data)
        check_alpha_exports(data)
        checks["alpha threshold: real PNG/WebP and callbacks, with and without Stealth"] = True
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_stealth_infotext():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
