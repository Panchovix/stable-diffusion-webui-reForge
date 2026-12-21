"""CPU unit tests for built-in Unlocked FP32-Accumulate Triton Linear optimization."""

from __future__ import annotations

import ast
import os
import sys
import types
from unittest import mock

import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def _check_no_subprocess_or_nvml(checks: dict[str, bool]) -> None:
    path = os.path.join(REPO_ROOT, "modules_forge", "unlocked_fp32_linear.py")
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src, filename=path)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    checks["ast: zero subprocess / pynvml imports"] = (
        "subprocess" not in imported and "pynvml" not in imported and "nvidia-smi" not in src.lower()
    )


def _check_mode_and_sku_table(checks: dict[str, bool]) -> None:
    from modules_forge import unlocked_fp32_linear as u

    checks["normalize_mode handles Automatic, legacy Auto alias, Force On, Off"] = (
        u.normalize_mode("Automatic") == "auto"
        and u.normalize_mode("Auto (probe >= +40%)") == "auto"
        and u.normalize_mode("Force On") == "force"
        and u.normalize_mode("Off") == "off"
    )

    with mock.patch.dict(os.environ, {"FORGE_UNLOCKED_LINEAR": "0"}):
        checks["env FORGE_UNLOCKED_LINEAR=0 overrides Force On to off"] = u.resolve_mode("Force On") == "off"
    with mock.patch.dict(os.environ, {"FORGE_UNLOCKED_LINEAR": "1"}):
        checks["env FORGE_UNLOCKED_LINEAR=1 overrides Off to force"] = u.resolve_mode("Off") == "force"
    with mock.patch.dict(os.environ, {"FORGE_UNLOCKED_LINEAR": ""}):
        checks["empty env falls back to option mode"] = u.resolve_mode("Automatic") == "auto"

    checks["supported_dtypes_for_capability covers sm75, sm86, sm89, sm120"] = (
        u.supported_dtypes_for_capability((7, 5)) == (torch.float16,)
        and u.supported_dtypes_for_capability((8, 6)) == (torch.bfloat16, torch.float16)
        and u.supported_dtypes_for_capability((8, 9)) == (torch.bfloat16, torch.float16)
        and u.supported_dtypes_for_capability((12, 0)) == (torch.bfloat16, torch.float16)
        and u.supported_dtypes_for_capability((7, 0)) == ()
    )

    checks["lookup_expected_locked_tflops matches desktop GeForce table SKUs"] = (
        u.lookup_expected_locked_tflops("NVIDIA GeForce RTX 4090") == (165.2, "table:RTX 4090")
        and u.lookup_expected_locked_tflops("NVIDIA GeForce RTX 4090 D") == (147.1, "table:RTX 4090 D")
        and u.lookup_expected_locked_tflops("NVIDIA GeForce RTX 4080") == (97.5, "table:RTX 4080")
        and u.lookup_expected_locked_tflops("NVIDIA GeForce RTX 3080", 70) == (61.3, "table:RTX 3080 12GB")
        and u.lookup_expected_locked_tflops("NVIDIA GeForce RTX 3080", 68) == (59.5, "table:RTX 3080")
        and u.lookup_expected_locked_tflops("NVIDIA GeForce RTX 2080 Ti") == (53.8, "table:RTX 2080 Ti")
    )

    checks["lookup_expected_locked_tflops skips Workstation PRO, Max-Q, Laptop, Datacenter"] = (
        u.lookup_expected_locked_tflops("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition")[0] == 0.0
        and u.lookup_expected_locked_tflops("NVIDIA RTX 6000 Ada Generation")[0] == 0.0
        and u.lookup_expected_locked_tflops("NVIDIA RTX A2000")[0] == 0.0
        and u.lookup_expected_locked_tflops("NVIDIA GeForce RTX 4090 Laptop GPU")[0] == 0.0
        and u.lookup_expected_locked_tflops("NVIDIA A100-SXM4-80GB")[0] == 0.0
    )


def _check_dispatch_and_bypass(checks: dict[str, bool]) -> None:
    from modules_forge import unlocked_fp32_linear as u

    class FakeQuantTensor(torch.Tensor):
        pass

    class FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    dispatched: list[tuple] = []
    fallback: list[tuple] = []

    def fake_launch(x_2d, weight, bias, *, allow_small=False):
        dispatched.append((tuple(x_2d.shape), tuple(weight.shape), bias is not None))
        return torch.zeros((x_2d.shape[0], weight.shape[0]), dtype=x_2d.dtype)

    def fake_orig(x, w, b=None):
        fallback.append((tuple(x.shape), tuple(w.shape), b is not None))
        return torch.ones((*x.shape[:-1], w.shape[0]), dtype=x.dtype)

    # Simulate an eligible plain CUDA tensor using a mocked Tensor subclass? No:
    # _unlocked_inference_f_linear checks `type(x) in (torch.Tensor, torch.nn.Parameter)` strictly,
    # so we patch torch.Tensor.is_cuda and device via a lightweight proxy check on plain CPU tensors
    # by testing each bypass branch with real plain torch.Tensor objects.
    x_big = torch.zeros((2, 256, 1024), dtype=torch.bfloat16)
    w_big = torch.zeros((1024, 1024), dtype=torch.bfloat16)
    b_big = torch.zeros((1024,), dtype=torch.bfloat16)

    # 1. Plain CPU tensors bypass (not CUDA)
    with mock.patch.object(u, "_launch_nt_linear", fake_launch), \
         mock.patch.object(u, "_ORIG_F_LINEAR", fake_orig), \
         mock.patch.dict(u._ENABLED_DTYPES_BY_DEVICE, {0: {torch.bfloat16, torch.float16}}, clear=True):
        with torch.no_grad():
            u._unlocked_inference_f_linear(x_big, w_big, b_big)
        checks["bypass: CPU tensors fall back to original F.linear"] = (
            len(dispatched) == 0 and len(fallback) == 1
        )

    # 2. Eligible simulated CUDA plain tensors dispatch; autograd, compiling, subclass, small, K%8!=0, fp16_acc bypass
    dispatched.clear()
    fallback.clear()
    fake_cuda_dev = types.SimpleNamespace(index=0, type="cuda")
    with mock.patch.object(u, "_launch_nt_linear", fake_launch), \
         mock.patch.object(u, "_ORIG_F_LINEAR", fake_orig), \
         mock.patch.object(torch.Tensor, "is_cuda", new=property(lambda self: True)), \
         mock.patch.object(torch.Tensor, "device", new=property(lambda self: fake_cuda_dev)), \
         mock.patch.dict(u._ENABLED_DTYPES_BY_DEVICE, {0: {torch.bfloat16, torch.float16}}, clear=True):

        # Eligible BF16 inference -> dispatches to Triton
        with torch.no_grad():
            out = u._unlocked_inference_f_linear(x_big, w_big, b_big)
        checks["dispatch: eligible plain BF16 inference tensor hits Triton kernel"] = (
            len(dispatched) == 1 and dispatched[0] == ((512, 1024), (1024, 1024), True) and tuple(out.shape) == (2, 256, 1024)
        )

        # Autograd enabled -> bypass
        dispatched.clear()
        fallback.clear()
        with torch.enable_grad():
            u._unlocked_inference_f_linear(x_big, w_big, b_big)
        checks["bypass: autograd enabled skips Triton"] = len(dispatched) == 0 and len(fallback) == 1

        # torch.compiler.is_compiling() -> bypass (zero Dynamo graph break)
        dispatched.clear()
        fallback.clear()
        with torch.no_grad(), mock.patch.object(torch.compiler, "is_compiling", return_value=True):
            u._unlocked_inference_f_linear(x_big, w_big, b_big)
        checks["bypass: torch.compiler.is_compiling() skips Triton"] = len(dispatched) == 0 and len(fallback) == 1

        # Tensor subclass (e.g. QuantizedTensor / GGUF / NF4) -> bypass
        dispatched.clear()
        fallback.clear()
        w_sub = w_big.as_subclass(FakeQuantTensor)
        with torch.no_grad():
            u._unlocked_inference_f_linear(x_big, w_sub, b_big)
        checks["bypass: Tensor subclass (QuantizedTensor/GGUF) skips Triton"] = len(dispatched) == 0 and len(fallback) == 1

        # Small shape (< _MIN_M / < _MIN_MNK) -> bypass
        dispatched.clear()
        fallback.clear()
        x_small = torch.zeros((64, 1024), dtype=torch.bfloat16)
        with torch.no_grad():
            u._unlocked_inference_f_linear(x_small, w_big, b_big)
        checks["bypass: small M/MNK shape skips Triton"] = len(dispatched) == 0 and len(fallback) == 1

        # FP16 with allow_fp16_accumulation=True -> bypass
        dispatched.clear()
        fallback.clear()
        x_f16 = torch.zeros((2, 256, 1024), dtype=torch.float16)
        w_f16 = torch.zeros((1024, 1024), dtype=torch.float16)
        prev_fp16_acc = getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
        try:
            torch.backends.cuda.matmul.allow_fp16_accumulation = True
            with torch.no_grad():
                u._unlocked_inference_f_linear(x_f16, w_f16, None)
            checks["bypass: FP16 skips Triton when allow_fp16_accumulation is True"] = (
                len(dispatched) == 0 and len(fallback) == 1
            )

            # FP16 with allow_fp16_accumulation=False -> dispatches
            dispatched.clear()
            fallback.clear()
            torch.backends.cuda.matmul.allow_fp16_accumulation = False
            with torch.no_grad():
                u._unlocked_inference_f_linear(x_f16, w_f16, None)
            checks["dispatch: FP16 hits Triton when allow_fp16_accumulation is False"] = (
                len(dispatched) == 1 and len(fallback) == 0
            )
        finally:
            torch.backends.cuda.matmul.allow_fp16_accumulation = prev_fp16_acc

    # 3. External extension supersede
    called_ext = []
    fake_ext = types.SimpleNamespace(uninstall=lambda: called_ext.append(True))
    with mock.patch.dict(sys.modules, {"unlocked_fp32_core": fake_ext}):
        u._EXTERNAL_SUPERSEDED = False
        sup = u.supersede_external_extension()
    checks["supersede_external_extension uninstalls external unlocked_fp32_core"] = sup is True and called_ext == [True]


def _check_shared_options_and_status_html(checks: dict[str, bool]) -> None:
    if not torch.cuda.is_available():
        from comfy import cli_args
        cli_args.args.cpu = True
    from modules import shared_options
    from modules_forge import unlocked_fp32_linear as u

    tpl = shared_options.options_templates
    checks["shared_options registers all 4 unlocked_fp32_linear options in optimizations"] = all(
        k in tpl and tpl[k].section[0] == "optimizations"
        for k in (
            "unlocked_fp32_linear_mode",
            "unlocked_fp32_linear_dtypes",
            "unlocked_fp32_linear_min_speedup",
            "unlocked_fp32_linear_status",
        )
    )
    checks["shared_options default mode is Automatic with choices Automatic/Force On/Off"] = (
        tpl["unlocked_fp32_linear_mode"].default == "Automatic"
        and tpl["unlocked_fp32_linear_mode"].component_args.get("choices") == ["Automatic", "Force On", "Off"]
    )
    u.uninstall()
    html_out = u.status_html()
    checks["status_html renders unlocked-fp32-linear-status div with OFF (cuBLAS)"] = (
        'class="unlocked-fp32-linear-status"' in html_out and "OFF (cuBLAS)" in html_out
    )


def main() -> int:
    checks: dict[str, bool] = {}
    _check_no_subprocess_or_nvml(checks)
    _check_mode_and_sku_table(checks)
    _check_dispatch_and_bypass(checks)
    _check_shared_options_and_status_html(checks)

    failed = [k for k, v in checks.items() if not v]
    for k, v in checks.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    print(f"Summary: {len(checks) - len(failed)}/{len(checks)} passed")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
