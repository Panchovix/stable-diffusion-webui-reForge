import importlib
import os
import subprocess
import sys
import tempfile
from unittest import mock

import gradio as gr
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks():
    from modules import infotext_utils, shared

    infotext_utils.reset()
    with gr.Blocks() as demo:
        src_gallery = gr.Gallery()
        src_info = gr.Textbox()
        btn_img2img = gr.Button("Send to img2img")
        btn_inpaint = gr.Button("Send to inpaint")
        dst_img2img = gr.Image()
        dst_inpaint = gr.Image()
        width_slider = gr.Slider(minimum=64, maximum=2048, step=8, value=512)
        height_slider = gr.Slider(minimum=64, maximum=2048, step=8, value=512)

        infotext_utils.add_paste_fields(
            "img2img", dst_img2img, [(width_slider, "Size-1"), (height_slider, "Size-2")]
        )
        infotext_utils.add_paste_fields(
            "inpaint", dst_inpaint, [(width_slider, "Size-1"), (height_slider, "Size-2")]
        )
        infotext_utils.register_paste_params_button(
            infotext_utils.ParamBinding(
                paste_button=btn_img2img,
                tabname="img2img",
                source_text_component=src_info,
                source_image_component=src_gallery,
            )
        )
        infotext_utils.register_paste_params_button(
            infotext_utils.ParamBinding(
                paste_button=btn_inpaint,
                tabname="inpaint",
                source_text_component=src_info,
                source_image_component=src_gallery,
            )
        )
        infotext_utils.connect_paste_params_buttons()

    cfg = demo.get_config_file()
    deps = cfg["dependencies"]

    checks = {}

    img_deps = [d for d in deps if d.get("targets") == [(btn_img2img._id, "click")]]
    inp_deps = [d for d in deps if d.get("targets") == [(btn_inpaint._id, "click")]]

    checks["img2img wires [dest_img, width, height] outputs and inpaint wires [dest_img]"] = (
        len(img_deps) >= 1
        and img_deps[0]["outputs"] == [dst_img2img._id, width_slider._id, height_slider._id]
        and len(inp_deps) >= 1
        and inp_deps[0]["outputs"] == [dst_inpaint._id]
    )

    # switch_to_img2img / switch_to_inpaint are chained via .then (trigger_after in dependencies)
    then_img = [d for d in deps if "switch_to_img2img" in (d.get("js") or "")]
    then_inp = [d for d in deps if "switch_to_inpaint" in (d.get("js") or "")]
    checks["switch_to_img2img and switch_to_inpaint are chained via .then after data extraction"] = (
        len(then_img) == 1
        and then_img[0].get("trigger_after") is not None
        and len(then_inp) == 1
        and then_inp[0].get("trigger_after") is not None
    )

    # Check send_image_and_dimensions normal, disabled send_size, and oversized > 2048
    img_norm = Image.new("RGB", (768, 1024), (1, 2, 3))
    img_big = Image.new("RGB", (2432, 2432), (4, 5, 6))
    with mock.patch.dict(shared.opts.data, {"send_size": True}):
        out_norm = infotext_utils.send_image_and_dimensions(img_norm, width_slider, height_slider)
        out_big = infotext_utils.send_image_and_dimensions(img_big, width_slider, height_slider)
    with mock.patch.dict(shared.opts.data, {"send_size": False}):
        out_off = infotext_utils.send_image_and_dimensions(img_norm, width_slider, height_slider)

    skip_val = gr.skip()
    checks["send_image_and_dimensions returns ints <=2048, skips when disabled, expands maximum >2048"] = (
        out_norm[0] is img_norm
        and out_norm[1] == 768
        and type(out_norm[1]) is int
        and out_norm[2] == 1024
        and type(out_norm[2]) is int
        and out_off[1] == skip_val
        and out_off[2] == skip_val
        and out_big[1] == gr.update(value=2432, maximum=2432)
        and out_big[2] == gr.update(value=2432, maximum=2432)
    )

    infotext_utils.reset()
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


def test_send_to_dimensions():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
