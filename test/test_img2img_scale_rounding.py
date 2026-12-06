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
    from modules import img2img, processing, sd_models, shared, ui

    checks = {}
    checks["img2img_scale_round_to_16 defaults to False"] = (
        shared.opts.data_labels["img2img_scale_round_to_16"].default is False
    )

    # 1. resize_from_to_html preview
    # 500 * 1.5 = 750 -> rounded to nearest 16: round(750/16)=47 -> 47*16 = 752
    # 300 * 1.1 = 330 -> round(330/16)=21 -> 21*16 = 336
    with mock.patch.dict(shared.opts.data, {"img2img_scale_round_to_16": False}):
        html_off = ui.resize_from_to_html(500, 300, 1.1)
    with mock.patch.dict(shared.opts.data, {"img2img_scale_round_to_16": True}):
        html_on = ui.resize_from_to_html(500, 300, 1.1)

    checks["resize_from_to_html keeps int truncation when False and rounds to 16 when True"] = (
        "550x330" in html_off and "544x336" in html_on
    )

    # 2. img2img_function width/height scaling
    src_img = Image.new("RGB", (500, 300), (1, 2, 3))
    recorded = []

    def fake_run(p, *args):
        recorded.append((p.width, p.height))
        return types.SimpleNamespace(images=[src_img], extra_images=[], infotexts=["ok"], info="ok", comments="", js=lambda: "{}")

    dummy_scripts = types.SimpleNamespace(run=fake_run)
    dummy_req = types.SimpleNamespace(username="test")

    def call_i2i(round_opt):
        with mock.patch.dict(shared.opts.data, {"img2img_scale_round_to_16": round_opt}), \
             mock.patch.object(sd_models.model_data, "sd_model", object()), \
             mock.patch.object(img2img.modules.scripts, "scripts_img2img", dummy_scripts), \
             mock.patch.object(img2img, "StableDiffusionProcessingImg2Img") as mock_proc:
            def make_p(**kwargs):
                p = types.SimpleNamespace(**kwargs)
                p.close = lambda: None
                return p
            mock_proc.side_effect = make_p
            img2img.img2img_function(
                "task", dummy_req, 0, "p", "", [], src_img, None, None, None, None, None, None, None, None,
                4, 0.0, 0, 1, 1, 7.0, 1.5, 0.5, 1, 512, 512, 1.1, 0, False, 0, 0, "", "", "", [], False, [], ""
            )

    call_i2i(False)
    call_i2i(True)
    checks["img2img_function passes unrounded dims when False and multiples of 16 when True"] = (
        recorded == [(550, 330), (544, 336)]
    )

    # 3. process_batch width/height scaling
    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = os.path.join(tmpdir, "sample.png")
        src_img.save(img_path)

        batch_recorded = []
        def fake_batch_run(p, *args):
            batch_recorded.append((p.width, p.height))
            return types.SimpleNamespace(images=[src_img], infotexts=["ok"])

        dummy_batch_scripts = types.SimpleNamespace(run=fake_batch_run)

        for round_opt in (False, True):
            p = types.SimpleNamespace(
                prompt="p", negative_prompt="", seed=1, cfg_scale=7.0, sampler_name="Euler",
                steps=10, override_settings={}, n_iter=1, batch_size=1, width=512, height=512,
            )
            with mock.patch.dict(shared.opts.data, {"img2img_scale_round_to_16": round_opt}), \
                 mock.patch.object(processing, "fix_seed", lambda _p: None), \
                 mock.patch.object(img2img.modules.scripts, "scripts_img2img", dummy_batch_scripts):
                img2img.process_batch(p, tmpdir, "", "", (), to_scale=True, scale_by=1.1)

    checks["process_batch rounds scaled dims to multiples of 16 when enabled"] = (
        batch_recorded == [(550, 330), (544, 336)]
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


def test_img2img_scale_rounding():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
