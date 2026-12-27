import base64
import io
import os
import subprocess
import sys
import tempfile
from unittest import mock

import numpy as np
from PIL import Image, PngImagePlugin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks():
    from modules import images, shared, stealth_infotext, ui_tempdir
    from modules.api import api
    from modules.script_callbacks import ImageSaveParams

    checks = {}

    # 1. Settings defaults
    checks["png_encoder defaults to LastPNG and lastpng_compression_level defaults to 2 (range 1..6)"] = (
        shared.opts.png_encoder == "LastPNG"
        and shared.opts.lastpng_compression_level == 2
        and shared.opts.data_labels["png_encoder"].component_args["choices"] == ["Pillow", "LastPNG"]
        and shared.opts.data_labels["lastpng_compression_level"].component_args == {"minimum": 1, "maximum": 6, "step": 1}
    )

    # 2. Real LastPNG save + lossless pixel & Unicode PngInfo roundtrip across levels
    has_lastpng = images._ensure_lastpng_available()
    assert has_lastpng, "lastpng package must be installed in test environment"

    rng = np.random.default_rng(77)
    rgb_arr = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
    rgb_img = Image.fromarray(rgb_arr, "RGB")
    geninfo = "1girl, 雪景色, café, ñandú, masterpiece\nNegative prompt: blurry\nSteps: 20, Seed: 77"
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("parameters", geninfo)

    levels_ok = True
    for level in (1, 2, 3, 6):
        buf = io.BytesIO()
        with mock.patch.dict(shared.opts.data, {"png_encoder": "LastPNG", "lastpng_compression_level": level}):
            used = images.save_png(rgb_img, buf, pnginfo=pnginfo)
        buf.seek(0)
        dec = Image.open(buf)
        dec.load()
        if (
            used != "LastPNG"
            or dec.info.get("parameters") != geninfo
            or not np.array_equal(np.asarray(dec.convert("RGB")), rgb_arr)
        ):
            levels_ok = False
            break
    checks["save_png encodes lossless LastPNG across levels 1..6 with exact Unicode PngInfo roundtrip"] = levels_ok

    # 3. Default Pillow mode stays on Pillow and saves cleanly
    buf_pil = io.BytesIO()
    with mock.patch.dict(shared.opts.data, {"png_encoder": "Pillow"}):
        used_pil = images.save_png(rgb_img, buf_pil, pnginfo=pnginfo, compress_level=4)
    buf_pil.seek(0)
    dec_pil = Image.open(buf_pil)
    checks["save_png uses Pillow when png_encoder=='Pillow'"] = (
        used_pil == "Pillow"
        and dec_pil.info.get("parameters") == geninfo
        and np.array_equal(np.asarray(dec_pil.convert("RGB")), rgb_arr)
    )

    # 4. Stealth mode falls back to Pillow so RGB/alpha=0 and low-color palette images never lose stealth payload
    with tempfile.TemporaryDirectory() as tmpdir:
        rgba_arr = np.zeros((128, 128, 4), dtype=np.uint8)
        rgba_arr[:, :, :3] = rgb_arr
        rgba_arr[:, :, 3] = 255
        rgba_arr[:32, :32, 3] = 0
        rgba_img = Image.fromarray(rgba_arr, "RGBA")
        p_rgb = ImageSaveParams(rgba_img, None, "stealth_rgb.png", {"parameters": geninfo})
        stealth_mode_rgb = stealth_infotext.add_data(p_rgb, "RGB", True)
        out_rgb = os.path.join(tmpdir, "stealth_rgb.png")
        with mock.patch.dict(shared.opts.data, {"png_encoder": "LastPNG", "lastpng_compression_level": 2, "enable_pnginfo": True}):
            used_stealth = images.save_png(p_rgb.image, out_rgb, pnginfo=pnginfo, stealth_mode=stealth_mode_rgb)
        with Image.open(out_rgb) as dec_s:
            dec_s.load()
            got_rgb = stealth_infotext.read_info_from_image_stealth(dec_s)
            mode_s = dec_s.mode

        # Also verify read_info_from_image_stealth handles palette ('P') PNGs without TypeError
        flat = Image.new("RGBA", (128, 128), (40, 80, 120, 255))
        p_flat = ImageSaveParams(flat, None, "flat.png", {"parameters": geninfo})
        stealth_infotext.add_data(p_flat, "Alpha", True)
        buf_pal = io.BytesIO()
        p_flat.image.save(buf_pal, format="LASTPNG", level=2, exact=True)
        buf_pal.seek(0)
        with Image.open(buf_pal) as dec_pal:
            dec_pal.load()
            pal_mode = dec_pal.mode
            got_pal = stealth_infotext.read_info_from_image_stealth(dec_pal)

    checks["save_png preserves stealth RGB/alpha=0 via Pillow fallback and stealth reader handles mode P PNGs"] = (
        used_stealth == "Pillow"
        and mode_s == "RGBA"
        and got_rgb == geninfo
        and pal_mode == "P"
        and got_pal == geninfo
    )

    # 5. Graceful fallback when lastpng is unavailable, unsupported mode (CMYK), or forbidden chunk raises
    orig_checked = images._LASTPNG_PLUGIN_CHECKED
    orig_avail = images._LASTPNG_PLUGIN_AVAILABLE
    orig_warned = images._LASTPNG_WARNED_UNAVAILABLE
    try:
        images._LASTPNG_PLUGIN_CHECKED = True
        images._LASTPNG_PLUGIN_AVAILABLE = False
        images._LASTPNG_WARNED_UNAVAILABLE = False
        buf_unavail = io.BytesIO()
        with mock.patch.dict(shared.opts.data, {"png_encoder": "LastPNG"}):
            used_unavail = images.save_png(rgb_img, buf_unavail, pnginfo=pnginfo)
        buf_unavail.seek(0)
        unavail_ok = used_unavail == "Pillow" and Image.open(buf_unavail).info.get("parameters") == geninfo
    finally:
        images._LASTPNG_PLUGIN_CHECKED = orig_checked
        images._LASTPNG_PLUGIN_AVAILABLE = orig_avail
        images._LASTPNG_WARNED_UNAVAILABLE = orig_warned

    bad_info = PngImagePlugin.PngInfo()
    bad_info.add(b"bKGD", b"\x00\x00\x00\x00\x00\x00")
    bad_info.add_text("parameters", geninfo)
    buf_fb = io.BytesIO()
    with mock.patch.dict(shared.opts.data, {"png_encoder": "LastPNG", "lastpng_compression_level": 2}):
        used_fb = images.save_png(rgb_img, buf_fb, pnginfo=bad_info)
    buf_fb.seek(0)
    dec_fb = Image.open(buf_fb)
    dec_fb.load()
    fallback_ok = (
        used_fb == "Pillow"
        and dec_fb.info.get("parameters") == geninfo
        and np.array_equal(np.asarray(dec_fb.convert("RGB")), rgb_arr)
    )
    checks["save_png falls back cleanly to Pillow when lastpng is missing or rejects a chunk"] = (
        unavail_ok and fallback_ok
    )

    # 6. End-to-end wiring: save_image_with_geninfo, api.encode_pil_to_base64, ui_tempdir.save_pil_to_file
    with tempfile.TemporaryDirectory() as tmpdir:
        out_disk = os.path.join(tmpdir, "sample.png")
        save_calls = []
        orig_save_png = images.save_png

        def spy_save_png(*args, **kwargs):
            res = orig_save_png(*args, **kwargs)
            save_calls.append(res)
            return res

        rgb_with_info = rgb_img.copy()
        rgb_with_info.info["parameters"] = geninfo
        with mock.patch.dict(shared.opts.data, {"png_encoder": "LastPNG", "lastpng_compression_level": 2, "samples_format": "png", "enable_pnginfo": True, "stealth_pnginfo_opt": "None", "temp_dir": tmpdir}), \
             mock.patch.object(images, "save_png", side_effect=spy_save_png):
            images.save_image_with_geninfo(rgb_img, geninfo, out_disk)
            b64_bytes = api.encode_pil_to_base64(rgb_with_info)
            tmp_path = ui_tempdir.save_pil_to_file(rgb_with_info, cache_dir=tmpdir)

        stealth_calls = []

        def spy_stealth_png(*args, **kwargs):
            res = orig_save_png(*args, **kwargs)
            stealth_calls.append((res, kwargs.get("stealth_mode")))
            return res

        with mock.patch.dict(shared.opts.data, {"png_encoder": "LastPNG", "lastpng_compression_level": 2, "samples_format": "png", "enable_pnginfo": True, "stealth_pnginfo_opt": "RGB", "temp_dir": tmpdir}), \
             mock.patch.object(images, "save_png", side_effect=spy_stealth_png):
            api.encode_pil_to_base64(rgb_with_info)
            ui_tempdir.save_pil_to_file(rgb_with_info, cache_dir=tmpdir)

        dec_disk = Image.open(out_disk)
        dec_api = Image.open(io.BytesIO(base64.b64decode(b64_bytes)))
        dec_tmp = Image.open(tmp_path)
        wiring_ok = (
            save_calls == ["LastPNG", "LastPNG", "LastPNG"]
            and stealth_calls == [("Pillow", "RGB"), ("Pillow", "RGB")]
            and dec_disk.info.get("parameters") == geninfo
            and dec_api.info.get("parameters") == geninfo
            and dec_tmp.info.get("parameters") == geninfo
            and np.array_equal(np.asarray(dec_disk.convert("RGB")), rgb_arr)
            and np.array_equal(np.asarray(dec_api.convert("RGB")), rgb_arr)
            and np.array_equal(np.asarray(dec_tmp.convert("RGB")), rgb_arr)
        )
    checks["save_image_with_geninfo, api.encode_pil_to_base64, and ui_tempdir.save_pil_to_file route PNGs through save_png"] = wiring_ok

    # 7. Requirements pins present
    req_ver = open(os.path.join(ROOT, "requirements_versions.txt"), encoding="utf-8").read()
    req_txt = open(os.path.join(ROOT, "requirements.txt"), encoding="utf-8").read()
    checks["requirements_versions.txt and requirements.txt declare lastpng"] = (
        "lastpng==0.6.0" in req_ver and "lastpng>=0.6.0" in req_txt
    )

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [
            os.path.join(ROOT, "launch.py"),
            "--always-cpu",
            "--skip-prepare-environment",
            "--data-dir",
            data,
            "--no-download-sd-model",
        ]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        from modules import processing  # noqa: F401
        checks = run_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_lastpng_encoder():
    result = subprocess.run(
        [sys.executable, "-I", "-B", __file__],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
