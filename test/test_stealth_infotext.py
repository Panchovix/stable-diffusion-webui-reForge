import importlib
import os
import subprocess
import sys
import tempfile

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
    shared.opts.data.pop("stealth_pnginfo_opt", None)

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
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_stealth_infotext():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
