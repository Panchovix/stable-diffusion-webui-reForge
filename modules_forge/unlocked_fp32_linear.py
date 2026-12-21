"""Built-in Unlocked FP32-Accumulate Triton Linear optimization for reForge.

Accelerates dense BF16 -> FP32 and FP16 -> FP32 inference GEMMs when a GPU's
FP32-accumulate Tensor Core cap has been unlocked to full rate while cuBLAS
heuristics remain throttled to half rate.

Pure-inference direct Triton dispatch (zero autograd overhead, safe under both
``torch.inference_mode()`` and ``torch.no_grad()``, skipped while
``torch.compiler.is_compiling()`` is active), cleanly bypassing FP8/INT8
``QuantizedTensor`` subclasses, GGUF/NF4 subclasses, small low-occupancy shapes,
and FP16 when ``allow_fp16_accumulation`` is enabled.
"""

from __future__ import annotations

from dataclasses import dataclass
import html
import os
import re
import sys
from typing import Callable, Optional

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


def _triton_jit(fn):
    if _HAS_TRITON:
        return triton.jit(fn)

    def _unavailable(*_args, **_kwargs):
        raise RuntimeError("Unlocked FP32 linear requires Triton")

    return _unavailable


CHOICES: list[str] = ["Automatic", "Force On", "Off"]
DTYPE_CHOICES: list[str] = ["BF16 + FP16", "BF16 only", "FP16 only"]
DEFAULT_MIN_SPEEDUP: float = 1.40

_MODE_ALIASES: dict[str, str] = {
    "automatic": "auto",
    "auto": "auto",
    "auto (probe >= +40%)": "auto",
    "auto (probe >= threshold)": "auto",
    "force on": "force",
    "force": "force",
    "on": "force",
    "off": "off",
    "disabled": "off",
}

_DTYPE_MAP: dict[str, tuple[torch.dtype, ...]] = {
    "BF16 + FP16": (torch.bfloat16, torch.float16),
    "BF16 only": (torch.bfloat16,),
    "FP16 only": (torch.float16,),
}

# Stock (locked) desktop consumer GeForce dense 16-bit -> FP32-accumulate TFLOPS table.
# Formula: SMs * 512 FLOPs/clk/SM * boost_GHz / 1000. Unlocked runs at 1024 FLOPs/clk/SM.
EXPECTED_LOCKED_FP32_ACCUM_TFLOPS: dict[str, float] = {
    # Ada Lovelace (SM 8.9 — BF16/FP16 -> FP32)
    "RTX 4090 D": 147.1,
    "RTX 4090": 165.2,
    "RTX 4080 SUPER": 104.4,
    "RTX 4080": 97.5,
    "RTX 4070 Ti SUPER": 88.2,
    "RTX 4070 Ti": 80.2,
    "RTX 4070 SUPER": 71.0,
    "RTX 4070": 58.3,
    "RTX 4060 Ti": 44.1,
    "RTX 4060": 30.2,
    # Ampere (SM 8.6 — BF16/FP16 -> FP32)
    "RTX 3090 Ti": 80.0,
    "RTX 3090": 71.2,
    "RTX 3080 Ti": 68.2,
    "RTX 3080 12GB": 61.3,
    "RTX 3080": 59.5,
    "RTX 3070 Ti": 43.5,
    "RTX 3070": 40.6,
    "RTX 3060 Ti": 32.4,
    "RTX 3060": 25.5,
    "RTX 3050": 18.2,
    # Turing (SM 7.5 — FP16 -> FP32 only)
    "RTX 2080 Ti": 53.8,
    "RTX 2080 SUPER": 44.6,
    "RTX 2080": 40.3,
    "RTX 2070 SUPER": 36.2,
    "RTX 2070": 29.9,
    "RTX 2060 SUPER": 28.7,
    "RTX 2060": 25.8,
}

_NON_DESKTOP_CONSUMER_MARKERS = (
    "LAPTOP",
    "MOBILE",
    "MAX-Q",
    "PRO ",
    "WORKSTATION",
    "QUADRO",
    "TESLA",
    "RTX A",
)

# Inference compute-bound shape thresholds: skip tiny/low-occupancy projections
# (e.g., short text cross-attn K/V, AdaLN, small heads) where cuBLAS split-K wins.
_MIN_M = 256
_MIN_N = 512
_MIN_K = 512
_MIN_MNK = 128_000_000


def normalize_mode(val: Optional[str]) -> str:
    key = str(val or "Automatic").strip().lower()
    return _MODE_ALIASES.get(key, "auto")


def env_mode_override() -> Optional[str]:
    env_flag = os.environ.get("FORGE_UNLOCKED_LINEAR", "").strip().lower()
    if env_flag in ("0", "false", "off", "no"):
        return "off"
    if env_flag in ("1", "true", "on", "yes", "force"):
        return "force"
    return None


def resolve_mode(val: Optional[str]) -> str:
    override = env_mode_override()
    return override if override is not None else normalize_mode(val)


def supported_dtypes_for_capability(cap: tuple[int, int]) -> tuple[torch.dtype, ...]:
    if cap == (7, 5):
        return (torch.float16,)
    if cap >= (8, 0):
        return (torch.bfloat16, torch.float16)
    return ()


def lookup_expected_locked_tflops(gpu_name: str, sm_count: int = 0) -> tuple[float, str]:
    norm = re.sub(r"\s+", " ", gpu_name or "").strip().upper()
    if not norm:
        return 0.0, "none"
    if norm.endswith("PRO") or any(marker in norm for marker in _NON_DESKTOP_CONSUMER_MARKERS):
        return 0.0, "none"
    if "RTX 3080" in norm and "TI" not in norm and "10GB" not in norm and sm_count >= 70:
        return 61.3, "table:RTX 3080 12GB"
    for key in sorted(EXPECTED_LOCKED_FP32_ACCUM_TFLOPS, key=len, reverse=True):
        if key.upper() in norm:
            return EXPECTED_LOCKED_FP32_ACCUM_TFLOPS[key], f"table:{key}"
    return 0.0, "none"


# ---------------------------------------------------------------------------
# Zero-Autotune Vectorized Triton 16-bit -> FP32 Inference GEMM (NT + Bias)
# ---------------------------------------------------------------------------

@_triton_jit
def _unlocked_fp32_linear_nt_kernel(
    x_ptr, w_ptr, bias_ptr, y_ptr,
    M, N, K,
    stride_xm, stride_wn,
    stride_ym,
    HAS_BIAS: tl.constexpr,
    EVEN_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GM * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GM
    group_size_m = min(num_pid_m - first_pid_m, GM)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = (pid_m * BM + tl.arange(0, BM)) % M
    offs_n = (pid_n * BN + tl.arange(0, BN)) % N
    offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
    w_ptrs = w_ptr + offs_k[:, None] + offs_n[None, :] * stride_wn

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    num_full_k = K // BK
    for _ in range(0, num_full_k):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
        x_ptrs += BK
        w_ptrs += BK

    if not EVEN_K:
        rem = K - num_full_k * BK
        if rem > 0:
            a = tl.load(x_ptrs, mask=offs_k[None, :] < rem, other=0.0)
            b = tl.load(w_ptrs, mask=offs_k[:, None] < rem, other=0.0)
            acc = tl.dot(a, b, acc, out_dtype=tl.float32)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]
    y_ptrs = y_ptr + rm[:, None] * stride_ym + rn[None, :]
    tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))


_DEV_META_CACHE: dict[int, tuple[tuple[int, int], int]] = {}


def _device_meta(device_index: int) -> tuple[tuple[int, int], int]:
    meta = _DEV_META_CACHE.get(device_index)
    if meta is None:
        props = torch.cuda.get_device_properties(device_index)
        meta = ((props.major, props.minor), props.multi_processor_count)
        _DEV_META_CACHE[device_index] = meta
    return meta


def _wave_efficiency(tiles: int, sm_count: int) -> float:
    waves = (tiles + sm_count - 1) // sm_count
    return tiles / float(waves * sm_count)


def _select_nt_tile_cfg(
    M: int,
    N: int,
    capability: tuple[int, int],
    sm_count: int,
) -> tuple[int, int, int, int, int]:
    if capability == (7, 5):
        tiles_128 = ((M + 127) // 128) * ((N + 127) // 128)
        return (128, 128, 32, 4, 2) if tiles_128 >= sm_count else (64, 128, 32, 4, 2)

    tiles_big = ((M + 127) // 128) * ((N + 255) // 256)
    if tiles_big >= sm_count and (M % 128 == 0 or _wave_efficiency(tiles_big, sm_count) >= 0.85):
        return (128, 256, 64, 8, 3)
    return (128, 128, 32, 4, 4) if M % 128 != 0 else (128, 128, 64, 4, 4)


def _launch_nt_linear(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    *,
    allow_small: bool = False,
) -> torch.Tensor:
    M, K = x_2d.shape
    N = weight.shape[0]
    if M <= 0 or N <= 0 or K <= 0:
        return _ORIG_F_LINEAR(x_2d, weight, bias)
    dev_idx = x_2d.device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    capability, sm_count = _device_meta(dev_idx)

    # Ensure sufficient SM occupancy and 16-byte vectorization along K.
    tiles_128 = ((M + 127) // 128) * ((N + 127) // 128)
    if (not allow_small and tiles_128 < max(16, sm_count // 2)) or (K % 8 != 0):
        return _ORIG_F_LINEAR(x_2d, weight, bias)

    # Enforce contiguous 16-byte aligned rows and base pointers for cp.async loads.
    if not x_2d.is_contiguous() or (x_2d.storage_offset() % 8 != 0):
        x_2d = x_2d.contiguous()
    if not weight.is_contiguous() or (weight.storage_offset() % 8 != 0):
        weight = weight.contiguous()
    has_bias = bias is not None
    if has_bias and not bias.is_contiguous():
        bias = bias.contiguous()

    BM, BN, BK, nw, ns = _select_nt_tile_cfg(M, N, capability, sm_count)
    y = torch.empty((M, N), device=x_2d.device, dtype=x_2d.dtype)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _unlocked_fp32_linear_nt_kernel[grid](
        x_2d, weight, bias if has_bias else y, y,
        M, N, K,
        x_2d.stride(0), weight.stride(0), y.stride(0),
        HAS_BIAS=has_bias,
        EVEN_K=(K % BK == 0),
        BM=BM, BN=BN, BK=BK, GM=8,
        num_warps=nw,
        num_stages=ns,
    )
    return y


# ---------------------------------------------------------------------------
# Probe & Patch Management
# ---------------------------------------------------------------------------

_ORIG_F_LINEAR: Callable = getattr(F.linear, "_unlocked_orig_f_linear", F.linear)
_PLAIN_TENSOR_TYPES = (torch.Tensor, torch.nn.Parameter)


@dataclass(frozen=True)
class UnlockProbeResult:
    device_index: int
    gpu_name: str
    capability: tuple[int, int]
    sm_count: int
    dtype: torch.dtype
    triton_tflops: float
    cublas_tflops: float
    expected_locked_tflops: float
    expected_source: str
    speedup_vs_cublas: float
    speedup_vs_expected: float
    fp32_accum_verified: bool
    enabled: bool
    reason: str

    def summary_line(self) -> str:
        cc = f"sm{self.capability[0]}{self.capability[1]}"
        dt = "BF16" if self.dtype == torch.bfloat16 else "FP16"
        pct = (self.speedup_vs_cublas - 1.0) * 100.0
        sign = "+" if pct >= 0 else ""
        stock_part = f", stock {self.expected_locked_tflops:.1f} TF" if self.expected_locked_tflops > 0 else ""
        status = f"ENABLED ({self.reason})" if self.enabled else f"OFF ({self.reason})"
        return (
            f"[UnlockedFP32Linear] {self.gpu_name} ({cc}, {dt}->FP32): "
            f"Triton {self.triton_tflops:.1f} vs cuBLAS {self.cublas_tflops:.1f} TFLOPS "
            f"({sign}{pct:.1f}%{stock_part}) - {status}"
        )


_PROBE_CACHE: dict[tuple[int, torch.dtype, str, float], UnlockProbeResult] = {}
_ENABLED_DTYPES_BY_DEVICE: dict[int, set[torch.dtype]] = {}
_LAST_RESULTS: list[UnlockProbeResult] = []
_LAST_STATUS_MSG: str = ""
_PATCHED = False
_EXTERNAL_SUPERSEDED = False


def _verify_fp32_accum(device: torch.device, dtype: torch.dtype) -> bool:
    K = 4096
    a = torch.full((128, K), 0.25, device=device, dtype=dtype)
    a[:, 0] = 2048.0
    w = torch.ones((128, K), device=device, dtype=dtype)
    out = _launch_nt_linear(a, w, None, allow_small=True)
    got = float(out[0, 0].item())
    expected = 2048.0 + (K - 1) * 0.25
    return abs(got - expected) <= 32.0


def _time_cuda_ms(fn: Callable[[], object], warmup: int, iters: int, dev_idx: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(dev_idx)
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(iters):
        fn()
    t1.record()
    torch.cuda.synchronize(dev_idx)
    return t0.elapsed_time(t1) / iters


def probe_device(
    device: torch.device | int,
    dtype: torch.dtype,
    *,
    mode: str = "auto",
    min_speedup: float = DEFAULT_MIN_SPEEDUP,
    force_reprobe: bool = False,
) -> UnlockProbeResult:
    """Benchmark Triton vs cuBLAS inference NT GEMMs on ``device`` and decide activation."""
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if dev.type != "cuda":
        return UnlockProbeResult(
            -1, "CPU", (0, 0), 0, dtype, 0.0, 0.0, 0.0, "none", 1.0, 0.0, False, False, "non-CUDA",
        )
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    eff_mode = resolve_mode(mode)

    cache_key = (dev_idx, dtype, eff_mode, round(float(min_speedup), 3))
    if not force_reprobe and cache_key in _PROBE_CACHE:
        return _PROBE_CACHE[cache_key]

    props = torch.cuda.get_device_properties(dev_idx)
    cap = (props.major, props.minor)
    sm_count = props.multi_processor_count
    gpu_name = props.name
    _DEV_META_CACHE[dev_idx] = (cap, sm_count)
    expected_tf, expected_src = lookup_expected_locked_tflops(gpu_name, sm_count)

    if eff_mode == "off":
        res = UnlockProbeResult(
            dev_idx, gpu_name, cap, sm_count, dtype, 0.0, 0.0, expected_tf, expected_src,
            1.0, 0.0, False, False, "disabled in settings/env",
        )
        _PROBE_CACHE[cache_key] = res
        return res

    supported = supported_dtypes_for_capability(cap)
    if not _HAS_TRITON or dtype not in supported:
        reason = "Triton not installed" if not _HAS_TRITON else f"unsupported arch sm{cap[0]}{cap[1]} for {dtype}"
        res = UnlockProbeResult(
            dev_idx, gpu_name, cap, sm_count, dtype, 0.0, 0.0, expected_tf, expected_src,
            1.0, 0.0, False, False, reason,
        )
        _PROBE_CACHE[cache_key] = res
        return res

    with torch.cuda.device(dev_idx), torch.no_grad():
        fp32_ok = _verify_fp32_accum(torch.device("cuda", dev_idx), dtype)
        if not fp32_ok:
            res = UnlockProbeResult(
                dev_idx, gpu_name, cap, sm_count, dtype, 0.0, 0.0, expected_tf, expected_src,
                1.0, 0.0, False, False, "FP32 accumulation verification failed",
            )
            _PROBE_CACHE[cache_key] = res
            return res

        # Representative DiT inference shapes: MLP up (M x 8192 x 2048) + MLP down (M x 2048 x 8192)
        m_probe = 4096 if sm_count >= 48 else 2048
        p_dev = torch.device("cuda", dev_idx)
        x1 = torch.randn((m_probe, 2048), device=p_dev, dtype=dtype)
        w1 = torch.randn((8192, 2048), device=p_dev, dtype=dtype)
        x2 = torch.randn((m_probe, 8192), device=p_dev, dtype=dtype)
        w2 = torch.randn((2048, 8192), device=p_dev, dtype=dtype)
        total_flops = 4.0 * m_probe * 8192 * 2048
        iters = 12 if sm_count >= 64 else 8

        prev_fp16_acc = getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
        if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
            torch.backends.cuda.matmul.allow_fp16_accumulation = False
        try:
            cb_ms = _time_cuda_ms(
                lambda: (_ORIG_F_LINEAR(x1, w1), _ORIG_F_LINEAR(x2, w2)),
                warmup=4, iters=iters, dev_idx=dev_idx,
            )
            tr_ms = _time_cuda_ms(
                lambda: (_launch_nt_linear(x1, w1, None), _launch_nt_linear(x2, w2, None)),
                warmup=4, iters=iters, dev_idx=dev_idx,
            )
        finally:
            if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
                torch.backends.cuda.matmul.allow_fp16_accumulation = prev_fp16_acc
            del x1, w1, x2, w2

    cb_tf = (total_flops / (cb_ms * 1e-3)) / 1e12
    tr_tf = (total_flops / (tr_ms * 1e-3)) / 1e12
    speedup_cb = tr_tf / max(cb_tf, 1e-6)
    speedup_exp = tr_tf / max(expected_tf, 1e-6) if expected_tf > 0 else 0.0

    if eff_mode == "force":
        enabled = True
        reason = "forced on"
    elif speedup_cb >= min_speedup:
        enabled = True
        reason = f"+{(speedup_cb - 1.0) * 100.0:.1f}% vs cuBLAS >= +{(min_speedup - 1.0) * 100.0:.0f}%"
    else:
        enabled = False
        if expected_tf > 0 and cb_tf >= expected_tf * 1.35:
            reason = (
                f"{speedup_cb:.2f}x vs cuBLAS < {min_speedup:.2f}x threshold "
                f"(cuBLAS already full-rate, {cb_tf / expected_tf:.2f}x stock)"
            )
        else:
            reason = f"{speedup_cb:.2f}x vs cuBLAS < {min_speedup:.2f}x threshold"

    res = UnlockProbeResult(
        dev_idx, gpu_name, cap, sm_count, dtype, tr_tf, cb_tf, expected_tf, expected_src,
        speedup_cb, speedup_exp, True, enabled, reason,
    )
    _PROBE_CACHE[cache_key] = res
    return res


def _unlocked_inference_f_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # Fast path: only intercept plain dense CUDA tensors during eager inference.
    # Skips torch.compile tracing, autograd, QuantizedTensor/GGUF/NF4 subclasses,
    # small low-occupancy shapes, and FP16 when allow_fp16_accumulation is active.
    if (
        not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and type(input) in _PLAIN_TENSOR_TYPES
        and type(weight) in _PLAIN_TENSOR_TYPES
        and (bias is None or type(bias) in _PLAIN_TENSOR_TYPES)
        and input.is_cuda
        and weight.is_cuda
        and input.dtype == weight.dtype
        and input.ndim >= 2
        and weight.ndim == 2
        and (bias is None or (bias.is_cuda and bias.dtype == input.dtype))
    ):
        dt = input.dtype
        dev_idx = input.device.index
        if dev_idx is None:
            dev_idx = torch.cuda.current_device()
        if dt in _ENABLED_DTYPES_BY_DEVICE.get(dev_idx, ()):
            if dt != torch.float16 or not getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False):
                N, K = weight.shape
                if N >= _MIN_N and K >= _MIN_K:
                    in_shape = input.shape
                    x_2d = input.reshape(-1, K)
                    M = x_2d.shape[0]
                    if M >= _MIN_M and (M * N * K) >= _MIN_MNK:
                        out_2d = _launch_nt_linear(x_2d, weight, bias)
                        return out_2d.reshape(*in_shape[:-1], N)
    return _ORIG_F_LINEAR(input, weight, bias)


_unlocked_inference_f_linear._unlocked_orig_f_linear = _ORIG_F_LINEAR
_unlocked_inference_f_linear._is_unlocked_fp32_linear = True


def resolve_active_cuda_device_index() -> Optional[int]:
    """Return the active primary CUDA device index without touching unselected GPUs."""
    if not torch.cuda.is_available():
        return None
    for mod_name in ("comfy.model_management", "backend.memory_management"):
        try:
            mod = sys.modules.get(mod_name)
            if mod is None:
                continue
            dev = mod.get_torch_device()
            if isinstance(dev, torch.device):
                if dev.type != "cuda":
                    return None
                return dev.index if dev.index is not None else torch.cuda.current_device()
        except Exception:
            pass
    try:
        from modules import devices

        dev = getattr(devices, "device", None)
        if isinstance(dev, torch.device):
            if dev.type != "cuda":
                return None
            return dev.index if dev.index is not None else torch.cuda.current_device()
    except Exception:
        pass
    return None


def supersede_external_extension() -> bool:
    """Uninstall any external sd-forge-unlocked-fp32-linear extension to avoid double wrapping."""
    global _EXTERNAL_SUPERSEDED
    ext = sys.modules.get("unlocked_fp32_core")
    if ext is None:
        return False
    uninstall_fn = getattr(ext, "uninstall", None)
    if callable(uninstall_fn):
        try:
            uninstall_fn()
        except Exception:
            pass
    if not _EXTERNAL_SUPERSEDED:
        _EXTERNAL_SUPERSEDED = True
        print(
            "[UnlockedFP32Linear] External sd-forge-unlocked-fp32-linear extension detected; "
            "superseded by built-in Settings -> Optimizations implementation."
        )
    return True


def apply_config(
    *,
    mode: str = "auto",
    dtypes: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float16),
    min_speedup: float = DEFAULT_MIN_SPEEDUP,
    printer: Callable[[str], None] = print,
    devices: Optional[list[int]] = None,
) -> list[UnlockProbeResult]:
    """Probe target CUDA device(s) and install or uninstall the inference hook immediately."""
    global _PATCHED, _LAST_RESULTS, _LAST_STATUS_MSG
    if not torch.cuda.is_available():
        uninstall()
        _LAST_RESULTS = []
        _LAST_STATUS_MSG = "CUDA unavailable; using default linear."
        return []

    eff_mode = resolve_mode(mode)
    if eff_mode == "off":
        uninstall()
        _LAST_RESULTS = []
        _LAST_STATUS_MSG = "Disabled (using cuBLAS)."
        printer("[UnlockedFP32Linear] Disabled (using cuBLAS).")
        return []

    if devices is None:
        active = resolve_active_cuda_device_index()
        target_devs = [active] if active is not None else []
    else:
        target_devs = [int(d) for d in devices if d is not None]

    if not target_devs:
        uninstall()
        _LAST_RESULTS = []
        _LAST_STATUS_MSG = "No active CUDA device (CPU mode); using default linear."
        return []

    results: list[UnlockProbeResult] = []
    _ENABLED_DTYPES_BY_DEVICE.clear()

    for dev_idx in target_devs:
        cap, _ = _device_meta(dev_idx)
        supported = supported_dtypes_for_capability(cap)
        if not supported:
            continue
        dev_dtypes = tuple(dt for dt in dtypes if dt in supported)
        enabled_set = _ENABLED_DTYPES_BY_DEVICE.setdefault(dev_idx, set())
        for dt in dev_dtypes:
            res = probe_device(dev_idx, dt, mode=eff_mode, min_speedup=min_speedup)
            results.append(res)
            if res.enabled:
                enabled_set.add(dt)
            printer(res.summary_line())

    _LAST_RESULTS = list(results)
    _LAST_STATUS_MSG = ""
    if any(s for s in _ENABLED_DTYPES_BY_DEVICE.values()):
        F.linear = _unlocked_inference_f_linear
        _PATCHED = True
    else:
        uninstall()
    return results


def uninstall() -> None:
    global _PATCHED
    F.linear = _ORIG_F_LINEAR
    _PATCHED = False
    _ENABLED_DTYPES_BY_DEVICE.clear()


def sync_from_opts(printer: Callable[[str], None] = print) -> list[UnlockProbeResult]:
    """Apply current Settings -> Optimizations options live on the active GPU."""
    global _LAST_RESULTS, _LAST_STATUS_MSG
    supersede_external_extension()

    try:
        from modules import shared

        opts = getattr(shared, "opts", None)
    except Exception:
        opts = None

    mode_label = getattr(opts, "unlocked_fp32_linear_mode", "Automatic") if opts is not None else "Automatic"
    dtype_label = getattr(opts, "unlocked_fp32_linear_dtypes", "BF16 + FP16") if opts is not None else "BF16 + FP16"
    min_speedup = float(getattr(opts, "unlocked_fp32_linear_min_speedup", DEFAULT_MIN_SPEEDUP)) if opts is not None else DEFAULT_MIN_SPEEDUP

    eff_mode = resolve_mode(mode_label)
    if eff_mode == "off":
        uninstall()
        _LAST_RESULTS = []
        _LAST_STATUS_MSG = "Disabled (using cuBLAS)."
        return []

    if not _HAS_TRITON:
        uninstall()
        _LAST_RESULTS = []
        _LAST_STATUS_MSG = "Triton is not installed in this Python venv; staying on cuBLAS."
        return []

    dev_idx = resolve_active_cuda_device_index()
    if dev_idx is None:
        uninstall()
        _LAST_RESULTS = []
        _LAST_STATUS_MSG = "No active CUDA device (CPU mode); using default linear."
        return []

    dtypes = _DTYPE_MAP.get(dtype_label, (torch.bfloat16, torch.float16))
    try:
        return apply_config(
            mode=eff_mode,
            dtypes=dtypes,
            min_speedup=min_speedup,
            printer=printer,
            devices=[dev_idx],
        )
    except Exception as exc:
        uninstall()
        _LAST_RESULTS = []
        _LAST_STATUS_MSG = f"Probe failed, falling back to cuBLAS: {exc}"
        printer(f"[UnlockedFP32Linear] {_LAST_STATUS_MSG}")
        return []


def on_app_started() -> None:
    if supersede_external_extension() or (not _LAST_RESULTS and not _LAST_STATUS_MSG):
        sync_from_opts()


def status_html() -> str:
    try:
        from modules import shared

        opts = getattr(shared, "opts", None)
    except Exception:
        opts = None
    mode_label = getattr(opts, "unlocked_fp32_linear_mode", "Automatic") if opts is not None else "Automatic"
    override = env_mode_override()
    mode_desc = f"{mode_label} (env FORGE_UNLOCKED_LINEAR={override})" if override is not None else str(mode_label)

    if _PATCHED:
        active_dtypes = sorted(
            {"BF16" if dt == torch.bfloat16 else "FP16" for dts in _ENABLED_DTYPES_BY_DEVICE.values() for dt in dts}
        )
        state = f"ENABLED (Triton: {', '.join(active_dtypes)})"
    else:
        state = "OFF (cuBLAS)"

    parts: list[str] = []
    for res in _LAST_RESULTS:
        dt = "BF16" if res.dtype == torch.bfloat16 else "FP16"
        pct = (res.speedup_vs_cublas - 1.0) * 100.0
        sign = "+" if pct >= 0 else ""
        parts.append(
            f"{dt}: Triton {res.triton_tflops:.1f} vs cuBLAS {res.cublas_tflops:.1f} TFLOPS ({sign}{pct:.1f}%)"
        )
    detail = "; ".join(parts) if parts else (_LAST_STATUS_MSG or "not probed yet")
    return (
        f'<div class="unlocked-fp32-linear-status" style="padding:4px 8px;margin:2px 0;">'
        f'<strong>Unlocked FP32 Linear:</strong> <code>{html.escape(state)}</code> '
        f'(mode: <code>{html.escape(mode_desc)}</code>; {html.escape(detail)}; applies live without restart)'
        f'</div>'
    )
