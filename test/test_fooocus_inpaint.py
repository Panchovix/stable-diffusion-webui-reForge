import contextlib
import importlib
import importlib.util
import logging
import os
import subprocess
import sys
import tempfile
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@contextlib.contextmanager
def warnings_logged():
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logging.getLogger().addHandler(handler)
    try:
        yield records
    finally:
        logging.getLogger().removeHandler(handler)


def load_fooocus_module():
    path = os.path.join(ROOT, "extensions-builtin", "sd_forge_fooocus_inpaint", "scripts", "forge_fooocus_inpaint.py")
    spec = importlib.util.spec_from_file_location("forge_fooocus_inpaint", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fooocus_checks():
    import comfy.lora
    import comfy.memory_management
    from modules_forge.unet_patcher import UnetPatcher

    mod = load_fooocus_module()
    checks = {}
    cpu = torch.device("cpu")

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(4, 3, bias=False)
            self.tensor_layer = torch.nn.Linear(4, 3, bias=False)
            with torch.no_grad():
                self.layer.weight.fill_(1.0)
                self.tensor_layer.weight.fill_(2.0)

    model = DummyModel()
    patcher = UnetPatcher(model, cpu, cpu)

    w1 = torch.tensor([[0, 127, 255, 64], [10, 20, 30, 40], [200, 100, 50, 0]], dtype=torch.uint8)
    w_min = torch.tensor(-0.5, dtype=torch.float32)
    w_max = torch.tensor(0.5, dtype=torch.float32)
    direct_diff = torch.full((3, 4), 0.25, dtype=torch.float32)

    state_dict = {
        "layer.weight": (w1, w_min, w_max),
        "tensor_layer.weight": direct_diff,
    }
    to_load = {k: k for k in state_dict}
    patch_dict = mod.load_fooocus_patch(state_dict, to_load)
    checks["load_fooocus_patch wraps 3-tuple quantized patches in FooocusPatchAdapter and tensor patches as diff"] = (
        isinstance(patch_dict["layer.weight"], mod.FooocusPatchAdapter)
        and patch_dict["tensor_layer.weight"][0] == "diff"
    )

    added = patcher.add_patches(patch_dict, strength_patch=0.75)
    checks["UnetPatcher.add_patches registers both FooocusPatchAdapter and tensor diff keys"] = (
        set(added) == {"layer.weight", "tensor_layer.weight"}
    )

    with warnings_logged() as records:
        out_quant = comfy.lora.calculate_weight(
            patcher.patches["layer.weight"],
            model.layer.weight.clone(),
            "layer.weight",
        )
        out_tensor = comfy.lora.calculate_weight(
            patcher.patches["tensor_layer.weight"],
            model.tensor_layer.weight.clone(),
            "tensor_layer.weight",
        )
    unrecognized = [r.getMessage() for r in records if "patch type not recognized" in r.getMessage()]
    expected_quant = model.layer.weight + 0.75 * ((w1.to(torch.float32) / 255.0) * (w_max - w_min) + w_min)
    expected_tensor = model.tensor_layer.weight + 0.75 * direct_diff

    checks["calculate_weight emits zero 'patch type not recognized' warnings and matches Fooocus dequantization formula"] = (
        unrecognized == []
        and torch.allclose(out_quant, expected_quant)
        and torch.allclose(out_tensor, expected_tensor)
    )

    adapter = patch_dict["layer.weight"]
    counter = [0]
    prefetched_none = comfy.lora.prefetch_prepared_value(adapter, counter, None, None, False)
    buf = torch.empty(counter[0], dtype=torch.uint8, device=cpu)
    counter2 = [0]
    prefetched_copy = comfy.lora.prefetch_prepared_value(adapter, counter2, buf, None, True)
    checks["prefetch_prepared_value supports FooocusPatchAdapter for Dynamic VRAM"] = (
        isinstance(prefetched_none, mod.FooocusPatchAdapter)
        and isinstance(prefetched_copy, mod.FooocusPatchAdapter)
        and counter[0] > 0
        and counter2[0] == counter[0]
        and prefetched_copy.loaded_keys == adapter.loaded_keys
        and torch.equal(prefetched_copy.weights[0], w1)
    )

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = fooocus_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_fooocus_inpaint():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
