import importlib
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def vae_padding_checks():
    import torch
    from modules import sd_vae, shared

    checks = {}

    class DummyFirstStage(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv3x3 = torch.nn.Conv2d(3, 3, kernel_size=3, padding=1, bias=False)
            self.conv1x1 = torch.nn.Conv2d(3, 3, kernel_size=1, padding=0, bias=False)
            with torch.no_grad():
                self.conv3x3.weight.fill_(1.0)
                self.conv1x1.weight.fill_(1.0)

    first_stage = DummyFirstStage()
    vae = types.SimpleNamespace(first_stage_model=first_stage)
    x = torch.arange(1, 1 + 3 * 4 * 4, dtype=torch.float32).reshape(1, 3, 4, 4)
    zeros_out = first_stage.conv3x3(x).clone()

    with mock.patch.dict(shared.opts.data, {"reflective_padding_vae_sd": "Enabled"}):
        sd_vae.apply_vae_reflective_padding(vae)
    reflect_out = first_stage.conv3x3(x).clone()
    checks["Enabled switches Conv2d with padding > 0 to reflect and leaves 1x1 padding == 0 on zeros"] = (
        first_stage.conv3x3.padding_mode == "reflect" and first_stage.conv1x1.padding_mode == "zeros"
    )
    checks["reflect padding changes Conv2d border output relative to zeros while keeping interior identical"] = (
        not torch.equal(zeros_out, reflect_out)
        and torch.equal(zeros_out[:, :, 1:-1, 1:-1], reflect_out[:, :, 1:-1, 1:-1])
        and not torch.equal(zeros_out[:, :, 0, :], reflect_out[:, :, 0, :])
    )

    with mock.patch.dict(shared.opts.data, {"reflective_padding_vae_sd": "Disabled"}):
        sd_vae.apply_vae_reflective_padding(vae)
    restored_out = first_stage.conv3x3(x).clone()
    checks["Disabled restores Conv2d padding_mode to zeros and restores the original output"] = (
        first_stage.conv3x3.padding_mode == "zeros"
        and first_stage.conv1x1.padding_mode == "zeros"
        and torch.equal(zeros_out, restored_out)
    )

    class StringPaddingModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_same = torch.nn.Conv2d(4, 4, 3, padding="same")
            self.conv_pad = torch.nn.Conv2d(4, 4, 3, padding=1)

    str_mod = StringPaddingModule()
    sd_vae.apply_vae_reflective_padding(str_mod, enabled=True)
    checks["string padding='same' is skipped without TypeError while integer padding=1 switches to reflect"] = (
        str_mod.conv_same.padding_mode == "zeros"
        and str_mod.conv_pad.padding_mode == "reflect"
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
        checks = vae_padding_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_vae_padding():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
