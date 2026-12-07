import importlib
import json
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_txt2img_args(width=64, height=64, hr_scale=1.25):
    return [
        "a cat", "", [], 1, 1, 7.0, height, width, False, 0.5, hr_scale,
        "Latent", 0, 0, 0, "Use same checkpoint", "Use same sampler", "Use same scheduler",
        "", "", 0.0, [],
    ]


def run_checks():
    from modules import processing, shared, txt2img

    checks = {}
    req = types.SimpleNamespace(username="test")

    # 1. Cumulative scaling across two consecutive txt2img_upscale_function presses
    recorded_ps = []

    def fake_process_images(p):
        p.calculate_target_resolution()
        recorded_ps.append((p.width, p.height, p.hr_upscale_to_x, p.hr_upscale_to_y, dict(p.extra_generation_params)))
        out_img = Image.new("RGB", (p.hr_upscale_to_x, p.hr_upscale_to_y), (10, 20, 30))
        info = f"a cat\nSteps: 20, Size: {out_img.width}x{out_img.height}, Seed: 123"
        if "Original Size" in p.extra_generation_params:
            info += f", Original Size: {p.extra_generation_params['Original Size']}"
        return types.SimpleNamespace(images=[out_img], infotexts=[info], info=info, comments="")

    img0 = Image.new("RGB", (64, 64), (1, 2, 3))
    geninfo0 = json.dumps({"index_of_first_image": 0, "infotexts": ["a cat\nSteps: 20, Size: 64x64, Seed: 123"]})

    dummy_runner = types.SimpleNamespace(run=lambda *a, **kw: None)
    with mock.patch.object(processing, "process_images", side_effect=fake_process_images), \
         mock.patch.object(txt2img.modules.scripts, "scripts_txt2img", dummy_runner), \
         mock.patch.object(txt2img, "txt2img_create_processing") as mock_create, \
         mock.patch.dict(shared.opts.data, {"hires_button_gallery_inset": True}):
        def real_create(id_task, request, *args, force_enable_hr=False):
            p = types.SimpleNamespace(
                width=args[7],
                height=args[6],
                hr_scale=args[10],
                hr_resize_x=args[13],
                hr_resize_y=args[14],
                hr_upscale_to_x=0,
                hr_upscale_to_y=0,
                override_settings={},
                extra_generation_params={},
                script_args=args[21:],
            )
            def calc():
                p.hr_upscale_to_x = int(p.width * p.hr_scale)
                p.hr_upscale_to_y = int(p.height * p.hr_scale)
            p.calculate_target_resolution = calc
            p.close = lambda: None
            return p

        mock_create.side_effect = real_create

        gal1, ginfo1_str, _, _ = txt2img.txt2img_upscale_function(
            "t1", req, [(img0, None)], 0, geninfo0, *make_txt2img_args(64, 64, 1.25)
        )
        gal2, ginfo2_str, _, _ = txt2img.txt2img_upscale_function(
            "t2", req, [(x, None) for x in gal1], 1, ginfo1_str, *make_txt2img_args(64, 64, 1.25)
        )

    checks["cumulative upscale scales 64 -> 80 -> 100 and records Original Size on 2nd press"] = (
        len(recorded_ps) == 2
        and recorded_ps[0][:4] == (64, 64, 80, 80)
        and "Original Size" not in recorded_ps[0][4]
        and recorded_ps[1][:4] == (80, 80, 100, 100)
        and recorded_ps[1][4].get("Original Size") == "64x64"
        and len(gal1) == 2
        and gal1[1].size == (80, 80)
        and len(gal2) == 3
        and gal2[2].size == (100, 100)
    )

    # 2. #485 batch gallery preservation: saved files on disk + unsaved in-memory PIL images
    with tempfile.TemporaryDirectory() as tmpdir:
        batch_imgs = []
        batch_infos = []
        for idx in range(6):
            color = (idx * 40, idx * 30 + 10, idx * 20 + 5)
            im = Image.new("RGB", (32, 32), color)
            if idx < 3:
                fpath = os.path.join(tmpdir, f"img_{idx}.png")
                im.save(fpath)
                im.filename = fpath
            batch_imgs.append((im, f"cap_{idx}"))
            batch_infos.append(f"prompt {idx}\nSize: 32x32, Seed: {100 + idx}")

        batch_geninfo = json.dumps({"index_of_first_image": 0, "infotexts": batch_infos})

        def fake_upscale_idx2(p):
            out_img = Image.new("RGB", (40, 40), (255, 255, 255))
            return types.SimpleNamespace(images=[out_img], infotexts=["upscaled 2"], info="ok", comments="")

        with mock.patch.object(processing, "process_images", side_effect=fake_upscale_idx2), \
             mock.patch.object(txt2img.modules.scripts, "scripts_txt2img", dummy_runner), \
             mock.patch.object(txt2img, "txt2img_create_processing", side_effect=real_create), \
             mock.patch.dict(shared.opts.data, {"hires_button_gallery_inset": True}):
            out_gal, out_info_json, _, _ = txt2img.txt2img_upscale_function(
                "t3", req, batch_imgs, 2, batch_geninfo, *make_txt2img_args(32, 32, 1.25)
            )

    out_info = json.loads(out_info_json)
    preserved_ok = True
    # Indices: 0, 1, 2 (kept original), 3 (upscaled 40x40), 4, 5, 6 (originals 3, 4, 5)
    orig_map = [(0, 0), (1, 1), (2, 2), (4, 3), (5, 4), (6, 5)]
    for gal_i, orig_i in orig_map:
        item = out_gal[gal_i]
        pil = item[0] if isinstance(item, tuple) else item
        exp_color = (orig_i * 40, orig_i * 30 + 10, orig_i * 20 + 5)
        if pil.size != (32, 32) or pil.getpixel((0, 0)) != exp_color:
            preserved_ok = False
        if orig_i < 3 and not getattr(pil, "already_saved_as", "").endswith(f"img_{orig_i}.png"):
            preserved_ok = False
    up_item = out_gal[3]
    up_pil = up_item[0] if isinstance(up_item, tuple) else up_item
    checks["batch gallery preserves all other saved and unsaved thumbnails intact"] = (
        len(out_gal) == 7
        and preserved_ok
        and up_pil.size == (40, 40)
        and out_info["infotexts"][3] == "upscaled 2"
        and len(out_info["infotexts"]) == 7
    )

    # 3. Guard grid/control index safely
    grid_gal = [(Image.new("RGB", (64, 64), (1, 1, 1)), None), (Image.new("RGB", (32, 32), (2, 2, 2)), None)]
    grid_geninfo = json.dumps({"index_of_first_image": 1, "infotexts": ["grid", "img1"]})
    ret_gal, ret_info, ret_html, _ = txt2img.txt2img_upscale_function(
        "t4", req, grid_gal, 0, grid_geninfo, *make_txt2img_args(32, 32, 1.25)
    )
    checks["upscaling batch grid index returns safe message without crashing"] = (
        ret_gal is grid_gal
        and ret_info == grid_geninfo
        and "Unable to upscale grid or control images." in ret_html
    )

    failed = [name for name, ok in checks.items() if not ok]
    for name, ok in checks.items():
        print(f"{'ok' if ok else 'FAIL'}  {name}")
    return len(failed)


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        failed = run_checks()
    if failed:
        print("FAILED:", failed)
        return 1
    print("OK")
    return 0


def test_txt2img_upscale():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
