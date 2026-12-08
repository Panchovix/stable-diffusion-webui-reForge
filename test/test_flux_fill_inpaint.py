import importlib
import os
import sys
import tempfile
import types
from unittest import mock

from PIL import Image, ImageDraw
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def flux_fill_checks():
    from modules_forge import native_pipeline

    checks = {}

    encoded_inputs = []

    class FakeVAE:
        first_stage_model = None

        def encode(self, pixels_nhwc):
            encoded_inputs.append(pixels_nhwc.clone())
            b, h, w, _ = pixels_nhwc.shape
            return torch.ones((b, 16, h // 8, w // 8), dtype=torch.float32) * len(encoded_inputs)

    vae = FakeVAE()
    flux_inpaint_family = types.SimpleNamespace(cls="FluxInpaint", name="FluxInpaint", label="Flux.1 Fill", kind="image", latent={"spatial": 8}, defaults=None, recipes=())
    flux_plain_family = types.SimpleNamespace(cls="Flux", name="Flux", label="Flux.1", kind="image", latent={"spatial": 8}, defaults=None, recipes=())

    def make_p(family):
        return types.SimpleNamespace(
            sd_model=types.SimpleNamespace(
                family=family,
                forge_objects=types.SimpleNamespace(vae=vae),
            ),
            resize_mode=0,
            inpainting_fill=1,
            width=64,
            height=64,
            native_controlnets=None,
            extra_generation_params={},
            _lora_hook_specs=[],
        )

    # 1. FluxInpaint with mask sets native_inpaint_cond (zeroing masked pixels to 0.5)
    encoded_inputs.clear()
    pixels = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
    pixels[:, 0, :, :] = 0.2
    pixels[:, 1, :, :] = 0.4
    pixels[:, 2, :, :] = 0.8

    mask_img = Image.new("L", (64, 64), 0)
    draw = ImageDraw.Draw(mask_img)
    draw.rectangle([16, 16, 47, 47], fill=255)

    p = make_p(flux_inpaint_family)
    with mock.patch("modules_forge.dynamic_vram.after_stage"):
        latent = native_pipeline.init_latent(p, pixels, mask_img)

    cond_data = getattr(p, "native_inpaint_cond", None)
    masked_px_nhwc = encoded_inputs[1]  # NHWC in encoder
    center_val = masked_px_nhwc[0, 24:40, 24:40, :]
    border_r = masked_px_nhwc[0, 0:8, 0:8, 0]
    border_b = masked_px_nhwc[0, 0:8, 0:8, 2]

    checks["FluxInpaint init_latent sets concat_latent_image and concat_mask with masked pixels zeroed to 0.5"] = (
        latent.shape == (1, 16, 8, 8)
        and len(encoded_inputs) == 2
        and isinstance(cond_data, dict)
        and cond_data["concat_latent_image"].shape == (1, 16, 8, 8)
        and cond_data["concat_mask"].shape == (1, 1, 64, 64)
        and torch.allclose(center_val, torch.full_like(center_val, 0.5), atol=1e-5)
        and torch.allclose(border_r, torch.full_like(border_r, 0.2), atol=1e-5)
        and torch.allclose(border_b, torch.full_like(border_b, 0.8), atol=1e-5)
    )

    # 2. Non-divisible-by-8 dimensions center-crop cleanly
    encoded_inputs.clear()
    pixels_odd = torch.full((1, 3, 70, 70), 0.1, dtype=torch.float32)
    mask_odd = Image.new("L", (70, 70), 0)
    p_odd = make_p(flux_inpaint_family)
    with mock.patch("modules_forge.dynamic_vram.after_stage"):
        native_pipeline.init_latent(p_odd, pixels_odd, mask_odd)
    checks["FluxInpaint center-crops non-multiple-of-8 inputs to 64x64 cleanly"] = (
        p_odd.native_inpaint_cond["concat_latent_image"].shape == (1, 16, 8, 8)
        and p_odd.native_inpaint_cond["concat_mask"].shape == (1, 1, 64, 64)
    )

    # 3. conditioned() attaches concat_latent_image and concat_mask to both positive & negative
    pos_in = [[torch.ones((1, 4, 8)), {}]]
    neg_in = [[torch.zeros((1, 4, 8)), {}]]
    pos_out, neg_out = native_pipeline.conditioned(p, flux_inpaint_family, pos_in, neg_in, hook_specs=[])
    checks["conditioned() attaches native_inpaint_cond keys to positive and negative"] = (
        "concat_latent_image" in pos_out[0][1]
        and "concat_mask" in pos_out[0][1]
        and "concat_latent_image" in neg_out[0][1]
        and "concat_mask" in neg_out[0][1]
    )

    # 4. mask=None or non-FluxInpaint leaves native_inpaint_cond=None
    p_nomask = make_p(flux_inpaint_family)
    with mock.patch("modules_forge.dynamic_vram.after_stage"):
        native_pipeline.init_latent(p_nomask, pixels, None)
    p_plain = make_p(flux_plain_family)
    with mock.patch("modules_forge.dynamic_vram.after_stage"):
        native_pipeline.init_latent(p_plain, pixels, mask_img)
    checks["FluxInpaint without mask and non-FluxInpaint with mask keep native_inpaint_cond=None"] = (
        p_nomask.native_inpaint_cond is None and p_plain.native_inpaint_cond is None
    )

    # 5. Stale native_inpaint_cond cleared when generate() starts without init_latent
    stale_p = make_p(flux_inpaint_family)
    stale_p.native_inpaint_cond = {"concat_latent_image": torch.zeros(1), "concat_mask": torch.zeros(1)}
    stale_p.init_latent = None
    stale_p.sampler_name = "Euler"
    stale_p.scheduler = "Simple"
    with mock.patch.object(native_pipeline, "stop_audio"), \
         mock.patch.object(native_pipeline, "check", side_effect=RuntimeError("stop-early")):
        try:
            native_pipeline.generate(stale_p)
        except RuntimeError:
            pass
    checks["generate() clears stale native_inpaint_cond when init_latent is None"] = (
        stale_p.native_inpaint_cond is None
    )

    return checks


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = flux_fill_checks()
    failed = [name for name, ok in checks.items() if not ok]
    for name, ok in checks.items():
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
    assert not failed, failed
    print("OK")


if __name__ == "__main__":
    main()
