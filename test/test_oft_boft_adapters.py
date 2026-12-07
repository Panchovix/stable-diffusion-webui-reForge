import importlib
import logging
import os
import subprocess
import sys
import tempfile
import types

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class ListHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


def make_patcher_and_clip():
    import comfy.model_patcher

    class ToyDiffusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(16, 16, bias=False)
            self.conv = nn.Conv2d(16, 16, 3, padding=1, bias=False)

    class ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_model = ToyDiffusion()
            self.model_config = types.SimpleNamespace(unet_config={})

    class ToyClipModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = nn.Module()
            self.transformer.text_model = nn.Module()
            self.transformer.text_model.linear = nn.Linear(16, 16, bias=False)

    model = ToyModel()
    torch.manual_seed(0)
    with torch.no_grad():
        model.diffusion_model.linear.weight.normal_(0.0, 0.1)
        model.diffusion_model.conv.weight.normal_(0.0, 0.1)

    patcher = comfy.model_patcher.ModelPatcher(
        model,
        load_device=torch.device("cpu"),
        offload_device=torch.device("cpu"),
    )

    clip_inner = nn.Module()
    clip_inner.clip_l = ToyClipModule()
    with torch.no_grad():
        clip_inner.clip_l.transformer.text_model.linear.weight.normal_(0.0, 0.1)
    clip_patcher = comfy.model_patcher.ModelPatcher(
        clip_inner,
        load_device=torch.device("cpu"),
        offload_device=torch.device("cpu"),
    )
    class Clip:
        def __init__(self, cp):
            self.patcher = cp
            self.cond_stage_model = cp.model

        def clone(self):
            return Clip(self.patcher.clone())

        def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
            return self.patcher.add_patches(patches, strength_patch, strength_model)

    clip = Clip(clip_patcher)
    return patcher, clip


def run_and_check(patcher, clip, lora_sd, strength=1.0):
    import networks

    handler = ListHandler()
    root_logger = logging.getLogger()
    root_logger.addHandler(handler)
    try:
        orig_lin = patcher.model.diffusion_model.linear.weight.detach().clone()
        orig_conv = patcher.model.diffusion_model.conv.weight.detach().clone()
        orig_clip = (
            clip.patcher.model.clip_l.transformer.text_model.linear.weight.detach().clone()
            if clip is not None
            else None
        )

        patched_unet, patched_clip = networks.load_lora_for_models(
            patcher, clip, lora_sd, strength, strength
        )
        patched_unet.patch_model()
        new_lin = patched_unet.model.diffusion_model.linear.weight.detach().clone()
        new_conv = patched_unet.model.diffusion_model.conv.weight.detach().clone()
        patched_unet.unpatch_model()

        new_clip = None
        if patched_clip is not None:
            patched_clip.patcher.patch_model()
            new_clip = patched_clip.patcher.model.clip_l.transformer.text_model.linear.weight.detach().clone()
            patched_clip.patcher.unpatch_model()
    finally:
        root_logger.removeHandler(handler)

    messages = [r.getMessage() for r in handler.records]
    errors = [r.getMessage() for r in handler.records if r.levelno >= logging.ERROR]
    not_loaded = [m for m in messages if "lora key not loaded" in m]
    return {
        "orig_lin": orig_lin,
        "new_lin": new_lin,
        "orig_conv": orig_conv,
        "new_conv": new_conv,
        "orig_clip": orig_clip,
        "new_clip": new_clip,
        "patched_unet": patched_unet,
        "patched_clip": patched_clip,
        "errors": errors,
        "not_loaded": not_loaded,
    }


def run_checks():
    lora_ext = os.path.join(ROOT, "extensions-builtin", "Lora")
    if lora_ext not in sys.path:
        sys.path.insert(0, lora_ext)

    import comfy.model_patcher
    import comfy.weight_adapter
    import oft_adapters

    checks = {}

    # 0. Idempotent installation
    oft_adapters.install_oft_adapters()
    count_after_first = len(comfy.weight_adapter.adapters)
    oft_adapters.install_oft_adapters()
    checks["install_oft_adapters registers OFTv2Adapter and OFTDiagAdapter idempotently"] = (
        count_after_first == len(comfy.weight_adapter.adapters)
        and oft_adapters.OFTv2Adapter in comfy.weight_adapter.adapters
        and oft_adapters.OFTDiagAdapter in comfy.weight_adapter.adapters
    )

    # 1. 3D .oft_blocks with and without .rescale
    torch.manual_seed(1)
    blocks_3d = torch.randn(4, 4, 4) * 0.2
    blocks_3d = blocks_3d - blocks_3d.transpose(-1, -2)
    lora_oft_plain = {
        "lora_unet_linear.oft_blocks": blocks_3d.clone(),
        "lora_unet_conv.oft_blocks": blocks_3d.clone(),
    }
    p1, _ = make_patcher_and_clip()
    res_oft_plain = run_and_check(p1, None, lora_oft_plain)

    rescale_2d = torch.full((16, 1), 1.5)
    lora_oft_rescaled = {
        "lora_unet_linear.oft_blocks": blocks_3d.clone(),
        "lora_unet_linear.rescale": rescale_2d.clone(),
        "lora_unet_conv.oft_blocks": blocks_3d.clone(),
        "lora_unet_conv.rescale": rescale_2d.clone(),
    }
    p2, _ = make_patcher_and_clip()
    res_oft_rescaled = run_and_check(p2, None, lora_oft_rescaled)
    lin_key = "diffusion_model.linear.weight"
    conv_key = "diffusion_model.conv.weight"
    checks["3D oft_blocks applies without warnings and rescale modifies both Linear and Conv2d weights"] = (
        res_oft_plain["not_loaded"] == []
        and res_oft_plain["errors"] == []
        and res_oft_rescaled["not_loaded"] == []
        and res_oft_rescaled["errors"] == []
        and not torch.allclose(res_oft_plain["new_lin"], res_oft_plain["orig_lin"])
        and not torch.allclose(res_oft_plain["new_conv"], res_oft_plain["orig_conv"])
        and isinstance(res_oft_rescaled["patched_unet"].patches[lin_key][0][1], oft_adapters.RescaledOFTAdapter)
        and isinstance(res_oft_rescaled["patched_unet"].patches[conv_key][0][1], oft_adapters.RescaledOFTAdapter)
        and not torch.allclose(res_oft_rescaled["new_lin"], res_oft_plain["new_lin"])
        and not torch.allclose(res_oft_rescaled["new_conv"], res_oft_plain["new_conv"])
    )

    # 2. 4D BOFT .oft_blocks with alpha=None (omitted) and 2D rescale [16, 1] on Linear + 4D Conv2d
    torch.manual_seed(2)
    boft_blocks = torch.randn(2, 4, 4, 4) * 0.2
    lora_boft = {
        "lora_unet_linear.oft_blocks": boft_blocks.clone(),
        "lora_unet_linear.rescale": torch.full((16, 1), 1.25),
        "lora_unet_conv.oft_blocks": boft_blocks.clone(),
        "lora_unet_conv.rescale": torch.full((16, 1), 1.25),
    }
    p3, _ = make_patcher_and_clip()
    res_boft = run_and_check(p3, None, lora_boft)
    boft_adapter_conv = res_boft["patched_unet"].patches[conv_key][0][1]
    checks["4D BOFT with alpha=None and 2D rescale patches Linear and 4D Conv2d without errors"] = (
        res_boft["not_loaded"] == []
        and res_boft["errors"] == []
        and boft_adapter_conv.weights[2] == 0
        and boft_adapter_conv.weights[1].shape == (16, 1, 1, 1)
        and not torch.allclose(res_boft["new_lin"], res_boft["orig_lin"])
        and not torch.allclose(res_boft["new_conv"], res_boft["orig_conv"])
    )

    # 3. OFTv2 .oft_R.weight with .oft_R.scaled_oft on Linear and Conv2d
    torch.manual_seed(3)
    # Linear in_features=16 -> block_size=4, r=4, n_elements=6
    # Conv2d in_features=16*3*3=144 -> block_size=4, r=36, n_elements=6
    lora_oftv2 = {
        "lora_unet_linear.oft_R.weight": torch.randn(4, 6) * 0.3,
        "lora_unet_linear.oft_R.scaled_oft": torch.tensor(True),
        "lora_unet_conv.oft_R.weight": torch.randn(36, 6) * 0.3,
        "lora_unet_conv.oft_R.scaled_oft": torch.tensor(True),
    }
    p4, _ = make_patcher_and_clip()
    res_oftv2 = run_and_check(p4, None, lora_oftv2)
    checks["OFTv2 .oft_R.weight with scaled_oft patches Linear and Conv2d with zero unloaded keys or errors"] = (
        res_oftv2["not_loaded"] == []
        and res_oftv2["errors"] == []
        and isinstance(res_oftv2["patched_unet"].patches[lin_key][0][1], oft_adapters.OFTv2Adapter)
        and isinstance(res_oftv2["patched_unet"].patches[conv_key][0][1], oft_adapters.OFTv2Adapter)
        and not torch.allclose(res_oftv2["new_lin"], res_oftv2["orig_lin"])
        and not torch.allclose(res_oftv2["new_conv"], res_oftv2["orig_conv"])
    )

    # 4. Legacy Diag-OFT .oft_diag (rotation matrix R directly) + .rescale + CLIP check
    torch.manual_seed(4)
    # Orthogonal blocks via QR
    q_mats = torch.linalg.qr(torch.randn(4, 4, 4)).Q
    lora_diag = {
        "lora_unet_linear.oft_diag": q_mats.clone(),
        "lora_unet_linear.rescale": torch.full((16, 1), 1.1),
        "lora_unet_conv.oft_diag": q_mats.clone(),
    }
    p5, _ = make_patcher_and_clip()
    res_diag = run_and_check(p5, None, lora_diag)
    expected_lin = torch.full((16, 1), 1.1) * torch.einsum(
        "k n m, k n f -> k m f", q_mats, res_diag["orig_lin"].view(4, 4, 16)
    ).reshape(16, 16)
    checks["legacy .oft_diag applies direct orthogonal rotation and rescale cleanly"] = (
        res_diag["not_loaded"] == []
        and res_diag["errors"] == []
        and isinstance(res_diag["patched_unet"].patches[lin_key][0][1], oft_adapters.OFTDiagAdapter)
        and torch.allclose(res_diag["new_lin"], expected_lin, atol=1e-5)
        and not torch.allclose(res_diag["new_conv"], res_diag["orig_conv"])
    )

    # 5. CLIP patcher sanitization check (clip.patcher receives BOFT alpha=None and OFT+rescale)
    p6, clip6 = make_patcher_and_clip()
    # Add a matching key in comfy's clip key_map format for clip_l: lora_te_linear or generic path
    clip_key_map = comfy.lora.model_lora_keys_clip(clip6.cond_stage_model)
    clip_lora_prefix = next(
        k for k, v in clip_key_map.items() if v == "clip_l.transformer.text_model.linear.weight"
    )
    lora_clip = {
        f"{clip_lora_prefix}.oft_blocks": boft_blocks.clone(),
        f"{clip_lora_prefix}.rescale": torch.full((16, 1), 1.2),
    }
    res_clip = run_and_check(p6, clip6, lora_clip)
    clip_patcher = res_clip["patched_clip"].patcher
    clip_w_key = "clip_l.transformer.text_model.linear.weight"
    checks["clip.patcher also gets sanitize_oft_boft_patches applied"] = (
        res_clip["not_loaded"] == []
        and res_clip["errors"] == []
        and clip_patcher.patches[clip_w_key][0][1].weights[2] == 0
        and not torch.allclose(res_clip["new_clip"], res_clip["orig_clip"])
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


def test_oft_boft_adapters():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
