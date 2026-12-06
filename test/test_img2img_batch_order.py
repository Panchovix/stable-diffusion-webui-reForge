import importlib
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks():
    from modules import img2img, processing, sd_models, shared, shared_options

    checks = {}
    img = Image.new("RGB", (16, 16), (1, 2, 3))
    with tempfile.TemporaryDirectory() as tmpdir:
        names = ["img2.png", "img10.png", "img1.png"]
        paths = {}
        for n in names:
            p = os.path.join(tmpdir, n)
            img.save(p)
            paths[n] = p

        # Assign controlled mtimes: img10 oldest (1000), img1 middle (2000), img2 newest (3000)
        os.utime(paths["img10.png"], (1000, 1000))
        os.utime(paths["img1.png"], (2000, 2000))
        os.utime(paths["img2.png"], (3000, 3000))

        raw_list = [paths["img2.png"], paths["img10.png"], paths["img1.png"]]

        checks["option defaults to Natural (A to Z) with all 6 choices"] = (
            shared.opts.data_labels["img2img_batch_process_order"].default == "Natural (A to Z)"
            and len(shared_options.IMG2IMG_BATCH_ORDER_CHOICES) == 6
        )

        checks["Natural (A to Z) and Alphabetical (Z to A) order naturally"] = (
            [os.path.basename(x) for x in img2img.sort_batch_images(raw_list, "Natural (A to Z)")]
            == ["img1.png", "img2.png", "img10.png"]
            and [os.path.basename(x) for x in img2img.sort_batch_images(raw_list, "Alphabetical (Z to A)")]
            == ["img10.png", "img2.png", "img1.png"]
        )

        checks["Modified time oldest/newest follow mtime"] = (
            [os.path.basename(x) for x in img2img.sort_batch_images(raw_list, "Modified time (oldest to newest)")]
            == ["img10.png", "img1.png", "img2.png"]
            and [os.path.basename(x) for x in img2img.sort_batch_images(raw_list, "Modified time (newest to oldest)")]
            == ["img2.png", "img1.png", "img10.png"]
        )

        # Creation time via deterministic stat mock (covering st_birthtime when present and ctime fallback)
        fake_stats = {
            paths["img2.png"]: types.SimpleNamespace(st_birthtime=200, st_ctime=200),
            paths["img10.png"]: types.SimpleNamespace(st_birthtime=300, st_ctime=300),
            paths["img1.png"]: types.SimpleNamespace(st_ctime=100),
        }
        with mock.patch.object(os, "stat", side_effect=lambda p: fake_stats[p]):
            c_old = [os.path.basename(x) for x in img2img.sort_batch_images(raw_list, "Creation time (oldest to newest)")]
            c_new = [os.path.basename(x) for x in img2img.sort_batch_images(raw_list, "Creation time (newest to oldest)")]

        checks["Creation time oldest/newest use st_birthtime with st_ctime fallback"] = (
            c_old == ["img1.png", "img2.png", "img10.png"]
            and c_new == ["img10.png", "img2.png", "img1.png"]
        )

        # End-to-end process_batch ordering
        seen = []
        def fake_run(p, *args):
            seen.append(p.init_images[0].filename if hasattr(p.init_images[0], "filename") else len(seen))
            return types.SimpleNamespace(images=[img], extra_images=[], infotexts=["ok"], info="ok", comments="", js=lambda: "{}")

        read_names = []
        orig_read = img2img.images.read
        def tracking_read(path, *a, **kw):
            read_names.append(os.path.basename(path))
            return orig_read(path, *a, **kw)

        p = types.SimpleNamespace(
            prompt="p", negative_prompt="", seed=1, cfg_scale=7.0, sampler_name="Euler",
            steps=10, override_settings={}, n_iter=1, batch_size=1, width=512, height=512,
        )
        with mock.patch.dict(shared.opts.data, {"img2img_batch_process_order": "Modified time (oldest to newest)"}), \
             mock.patch.object(processing, "fix_seed", lambda _p: None), \
             mock.patch.object(img2img.images, "read", side_effect=tracking_read), \
             mock.patch.object(img2img.modules.scripts, "scripts_img2img", types.SimpleNamespace(run=fake_run)):
            img2img.process_batch(p, tmpdir, "", "", ())

        checks["process_batch processes images in configured img2img_batch_process_order"] = (
            read_names == ["img10.png", "img1.png", "img2.png"]
        )

        # img2img_function batch mode passes img2img_batch_process_order without mutating shared.opts
        fn_read_names = []
        def tracking_read_fn(path, *a, **kw):
            fn_read_names.append(os.path.basename(path))
            return orig_read(path, *a, **kw)

        dummy_req = types.SimpleNamespace(username="test")
        with mock.patch.dict(shared.opts.data, {"img2img_batch_process_order": "Natural (A to Z)"}), \
             mock.patch.object(sd_models.model_data, "sd_model", object()), \
             mock.patch.object(processing, "fix_seed", lambda _p: None), \
             mock.patch.object(img2img.images, "read", side_effect=tracking_read_fn), \
             mock.patch.object(img2img.modules.scripts, "scripts_img2img", types.SimpleNamespace(run=fake_run)):
            def fake_proc_cls(**kwargs):
                ns = types.SimpleNamespace(**kwargs)
                ns.seed = 1
                ns.sampler_name = "Euler"
                ns.steps = 10
                ns.n_iter = 1
                ns.batch_size = 1
                ns.extra_images = []
                ns.info = "ok"
                ns.comments = ""
                ns.js = lambda: "{}"
                ns.close = lambda: None
                return ns
            with mock.patch.object(img2img, "StableDiffusionProcessingImg2Img", side_effect=fake_proc_cls):
                img2img.img2img_function(
                    "t", dummy_req, 5, "p", "", [], None, None, None, None, None, None, None, None, None,
                    4, 0.0, 0, 1, 1, 7.0, 1.5, 0.5, 0, 512, 512, 1.0, 0, False, 0, 0,
                    tmpdir, "", "", [], False, [], "", "Alphabetical (Z to A)"
                )
            opts_after = shared.opts.img2img_batch_process_order

        checks["img2img_function mode=5 applies img2img_batch_process_order without mutating shared.opts"] = (
            fn_read_names == ["img10.png", "img2.png", "img1.png"]
            and opts_after == "Natural (A to Z)"
        )

    # Subfolder ordering matches shared.walk_files
    with tempfile.TemporaryDirectory() as subdir:
        os.makedirs(os.path.join(subdir, "b"), exist_ok=True)
        for rel in ("a.png", "c.png", "d.png", os.path.join("b", "x.png"), os.path.join("b", "y.png")):
            img.save(os.path.join(subdir, rel))
        walked = list(shared.walk_files(subdir, allowed_extensions=(".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff")))
        checks["Natural (A to Z) matches shared.walk_files directory-then-file order with subfolders"] = (
            img2img.sort_batch_images(reversed(walked), "Natural (A to Z)") == walked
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


def test_img2img_batch_order():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
