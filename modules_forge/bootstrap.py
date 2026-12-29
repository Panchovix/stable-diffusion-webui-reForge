import importlib
import json
import logging
import math
import os
import re
import sys

_FORGE_PACKAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "packages")
if os.path.isdir(_FORGE_PACKAGES_DIR) and _FORGE_PACKAGES_DIR not in sys.path:
    sys.path.insert(0, _FORGE_PACKAGES_DIR)

FLAGS = [
    ("always_gpu", "--gpu-only"),
    ("always_high_vram", "--highvram"),
    ("always_low_vram", "--lowvram"),
    ("always_no_vram", "--novram"),
    ("always_offload_from_vram", "--disable-smart-memory"),
    ("disable_smart_memory", "--disable-smart-memory"),
    ("all_in_fp32", "--force-fp32"),
    ("all_in_fp16", "--force-fp16"),
    ("unet_in_bf16", "--bf16-unet"),
    ("unet_in_fp16", "--fp16-unet"),
    ("unet_in_fp8_e4m3fn", "--fp8_e4m3fn-unet"),
    ("unet_in_fp8_e5m2", "--fp8_e5m2-unet"),
    ("fp32_unet", "--fp32-unet"),
    ("fp64_unet", "--fp64-unet"),
    ("fp8_e8m0fnu_unet", "--fp8_e8m0fnu-unet"),
    ("vae_in_fp16", "--fp16-vae"),
    ("vae_in_fp32", "--fp32-vae"),
    ("vae_in_bf16", "--bf16-vae"),
    ("vae_in_cpu", "--cpu-vae"),
    ("clip_in_fp8_e4m3fn", "--fp8_e4m3fn-text-enc"),
    ("clip_in_fp8_e5m2", "--fp8_e5m2-text-enc"),
    ("clip_in_fp16", "--fp16-text-enc"),
    ("clip_in_fp32", "--fp32-text-enc"),
    ("bf16_text_enc", "--bf16-text-enc"),
    ("attention_split", "--use-split-cross-attention"),
    ("attention_quad", "--use-quad-cross-attention"),
    ("attention_pytorch", "--use-pytorch-cross-attention"),
    ("use_flash_attention", "--use-flash-attention"),
    ("disable_xformers", "--disable-xformers"),
    ("force_upcast_attention", "--force-upcast-attention"),
    ("dont_upcast_attention", "--dont-upcast-attention"),
    ("pytorch_deterministic", "--deterministic"),
    ("force_channels_last", "--force-channels-last"),
    ("supports_fp8_compute", "--supports-fp8-compute"),
    ("mmap_torch_files", "--mmap-torch-files"),
    ("disable_mmap", "--disable-mmap"),
]
# A1111 order of preference, the backend takes a single attention flag
A1111_ATTENTION = [
    ("opt_split_attention", "--use-split-cross-attention"),
    ("opt_sdp_no_mem_attention", "--use-pytorch-cross-attention"),
    ("opt_sdp_attention", "--use-pytorch-cross-attention"),
    ("opt_sub_quad_attention", "--use-quad-cross-attention"),
    ("opt_split_attention_v1", "--use-split-cross-attention"),
    ("opt_split_attention_invokeai", "--use-split-cross-attention"),
]
ATTENTION_FLAGS = {"attention_split": "--use-split-cross-attention", "attention_quad": "--use-quad-cross-attention",
                   "attention_pytorch": "--use-pytorch-cross-attention", "use_flash_attention": "--use-flash-attention"}
VALUE_FLAGS = [("reserve_vram", "--reserve-vram"), ("vram_headroom", "--vram-headroom"), ("oneapi_device_selector", "--oneapi-device-selector")]
MEMORY_FLAGS = [
    ("disable_async_offload", "--disable-async-offload"),
    ("disable_pinned_memory", "--disable-pinned-memory"),
    ("disable_dynamic_vram", "--disable-dynamic-vram"),
    ("disable_nvml_pressure", "--disable-nvml-pressure"),
    ("enable_dynamic_vram", "--enable-dynamic-vram"),
    ("fast_disk", "--fast-disk"),
    ("disable_fast_disk", "--disable-fast-disk"),
    ("disable_comfy_compiler", "--disable-comfy-compiler"),
]
VRAM_FLAGS = {"--gpu-only", "--highvram", "--lowvram", "--novram", "--enable-dynamic-vram"}
FAST_DEFAULT = ["fp16_accumulation", "fp8_matrix_mult", "cublas_ops"]
LOW_VRAM_HINT = ", when dynamic VRAM is on it already offloads what does not fit in VRAM, without it use --always-low-vram"
SUB_QUAD_HINT = ", the backend sizes the sub-quadratic attention chunks itself"
IGNORED = {
    "always_normal_vram": "",
    "cuda_stream": "",
    "device_id": ", use --cuda-device to isolate GPU(s) or --default-device to choose the primary GPU while keeping others visible",
    "directml": ", use the main-pre-newbackend branch for DirectML",
    "disable_ipex_hijack": "",
    "disable_opt_split_attention": ", the default attention is already pytorch attention",
    "lowvram": LOW_VRAM_HINT,
    "medvram": LOW_VRAM_HINT,
    "medvram_sdxl": LOW_VRAM_HINT,
    "nightly_builds": "",
    "no_half_vae": ", use the --vae-in-fp32 flag or the VAE dtype setting instead",
    "precision": ", use --all-in-fp32, --all-in-fp16, or the component dtype flags/settings instead",
    "sub_quad_q_chunk_size": SUB_QUAD_HINT,
    "sub_quad_kv_chunk_size": SUB_QUAD_HINT,
    "sub_quad_chunk_threshold": SUB_QUAD_HINT,
    "upcast_sampling": ", precision upcasting is handled automatically by the ComfyUI backend",
    "use_cpu": ", use --always-cpu to run on CPU",
    "xformers_flash_attention": ", use --use-flash-attention or the Attention kernel setting instead",
}


def xformers_requested(args):
    return getattr(args, "xformers", False) or getattr(args, "force_enable_xformers", False)


def a1111_attention(args, argv):
    requested = [(name, flag) for name, flag in A1111_ATTENTION if getattr(args, name, False)]
    if not requested:
        return
    chosen = next((("--" + name.replace("_", "-"), flag) for name, flag in ATTENTION_FLAGS.items() if getattr(args, name, False)), None)
    if xformers_requested(args):
        name = "xformers" if getattr(args, "xformers", False) else "force_enable_xformers"
        chosen = ("--" + name.replace("_", "-"), None)
    if chosen is None:
        name, flag = requested[0]
        chosen = ("--" + name.replace("_", "-"), flag)
        argv.append([flag])
    for name, flag in requested:
        if flag != chosen[1]:
            logging.warning("--%s is ignored, %s already chooses the attention", name.replace("_", "-"), chosen[0])


def translate(args, cpu):
    from modules_forge import args_parser
    argv = [["--cpu"]] if cpu else []
    for name, flag in FLAGS:
        if getattr(args, name) and [flag] not in argv and not (cpu and flag in VRAM_FLAGS):
            argv.append([flag])
    a1111_attention(args, argv)
    if not xformers_requested(args) and ["--disable-xformers"] not in argv:
        argv.append(["--disable-xformers"])
    for name, flag in VALUE_FLAGS:
        if getattr(args, name) is not None:
            argv.append([flag, str(getattr(args, name))])
    fast = None if args.fast is None else [getattr(feature, "value", str(feature)) for feature in args.fast] or list(FAST_DEFAULT)
    if args.allow_fp16_accumulation:
        fast = fast or []
        if "fp16_accumulation" not in fast:
            fast.append("fp16_accumulation")
    cuda_malloc_active = getattr(args, "_cuda_malloc_active", None)
    if (cuda_malloc_active is True or (cuda_malloc_active is None and getattr(args, "cuda_malloc", False))) and not cpu:
        argv.append(["--cuda-malloc"])
    if fast is not None and "diffusion_graphs" in fast and not cpu and cuda_malloc_active is False:
        logging.warning("--fast diffusion_graphs requires cudaMallocAsync (incompatible with autotune or unsupported allocator); disabling diffusion_graphs")
        fast = [f for f in fast if f != "diffusion_graphs"]
    if fast is not None and fast:
        argv.append(["--fast"] + fast)
    if args.async_offload:
        argv.append(["--async-offload", "2"])
    if getattr(args, "default_device", None) is not None and not cpu:
        argv.append(["--default-device", str(args.default_device)])
    for name, flag in MEMORY_FLAGS:
        if getattr(args, name) and not (cpu and flag in VRAM_FLAGS):
            argv.append([flag])
    # the flags that keep dynamic VRAM off in enables_dynamic_vram() of comfy/cli_args.py
    classic = cpu or any([flag] in argv for flag in ("--disable-dynamic-vram", "--gpu-only", "--highvram", "--novram"))
    if args.torch_compile and not classic and not args.enable_dynamic_vram:
        logging.warning("--torch-compile disables dynamic VRAM, torch.compile does not compile a dynamically loaded diffusion model")
        argv.append(["--disable-dynamic-vram"])
    if args.pin_shared_memory:
        logging.warning("--pin-shared-memory has no effect: pinned memory is enabled by default, --disable-pinned-memory disables it")
    for name, hint in IGNORED.items():
        value = getattr(args, name, None)
        # --sub-quad-q-chunk-size has a default of its own, only a value given on the command line warns
        if value is not None and value is not False and value != args_parser.parser.get_default(name):
            logging.warning("--%s has no effect on the reforge_comfy backend and is ignored%s", name.replace("_", "-"), hint)
    return argv


def enable_mslk_xformers(args, model_management):
    if not xformers_requested(args) or model_management.XFORMERS_IS_AVAILABLE:
        return
    if model_management.args.disable_xformers or model_management.args.use_pytorch_cross_attention:
        return
    try:
        import xformers
        import xformers.ops
    except Exception:
        return
    if not hasattr(xformers.ops, "memory_efficient_attention"):
        return
    model_management.XFORMERS_IS_AVAILABLE = True
    model_management.XFORMERS_VERSION = xformers.__version__
    model_management.XFORMERS_ENABLED_VAE = False
    logging.warning("xformers %s detected through mslk, the VAE keeps pytorch attention", xformers.__version__)
    # Defensive sync if comfy.ldm.modules.attention was already imported before this call.
    attn_mod = sys.modules.get("comfy.ldm.modules.attention")
    if attn_mod is not None and model_management.xformers_enabled():
        attn_mod.xformers = xformers
        attn_mod.register_attention_function("xformers", attn_mod.attention_xformers)
        if not (
            model_management.sage_attention_enabled()
            or model_management.flash_attention_enabled()
            or model_management.comfy_kitchen_attention_enabled()
        ):
            attn_mod.optimized_attention = attn_mod.attention_xformers
            attn_mod.optimized_attention_masked = attn_mod.attention_xformers


def console_log_level(args):
    level = (getattr(args, "loglevel", None) or getattr(args, "verbose", None) or os.environ.get("SD_WEBUI_LOG_LEVEL") or "INFO").upper()
    return "WARNING" if level == "WARN" else level


def init_aimdo(args):
    # main.py of the pin: before the comfy and comfy_aimdo modules that copy comfy_aimdo.control.lib are imported
    import comfy.cli_args
    import comfy_aimdo.control

    if comfy.cli_args.enables_dynamic_vram():
        simple_vram_headroom = None if args.reserve_vram is None else int(args.reserve_vram * 1024 ** 3)
        comfy_aimdo.control.init(simple_vram_headroom=simple_vram_headroom, nvml_pressure=not args.disable_nvml_pressure)


def dynamic_vram_supported(model_management):
    if model_management.is_nvidia():
        return True
    if model_management.is_amd():
        if model_management.rocm_version >= (7, 14):
            return True
    return False


def enable_dynamic_vram(args, model_management, console_log_level):
    # main.py of the pin, once comfy.model_management is imported and before any model is built
    import comfy.cli_args
    import comfy.memory_management
    import comfy.model_patcher
    import comfy_aimdo.control

    if args.enable_dynamic_vram or (comfy.cli_args.enables_dynamic_vram() and dynamic_vram_supported(model_management)):
        if (not args.enable_dynamic_vram) and (model_management.torch_version_numeric < (2, 8)):
            logging.warning("Unsupported Pytorch detected. DynamicVRAM support requires Pytorch version 2.8 or later (2.12+ is recommended). Falling back to legacy ModelPatcher. VRAM estimates may be unreliable especially on Windows")
        else:
            try:
                aimdo_initialized = comfy_aimdo.control.init_devices((d.index, int(args.vram_headroom * 1024 ** 3)) for d in model_management.get_all_torch_devices())
            except TypeError:
                # comfy-aimdo 0.4.9 protocol.
                aimdo_initialized = comfy_aimdo.control.init_devices(d.index for d in model_management.get_all_torch_devices())

            if aimdo_initialized:
                if console_log_level == 'DEBUG':
                    comfy_aimdo.control.set_log_debug()
                elif console_log_level == 'DETAIL':
                    try:
                        comfy_aimdo.control.set_log_detail()
                    except AttributeError:
                        comfy_aimdo.control.set_log_info()
                elif console_log_level == 'CRITICAL':
                    comfy_aimdo.control.set_log_critical()
                elif console_log_level == 'ERROR':
                    comfy_aimdo.control.set_log_error()
                elif console_log_level == 'WARNING':
                    comfy_aimdo.control.set_log_warning()
                else: #INFO
                    comfy_aimdo.control.set_log_info()

                comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
                comfy.memory_management.aimdo_enabled = True
                logging.info("DynamicVRAM support detected and enabled")
            else:
                logging.warning("No working comfy-aimdo install detected. DynamicVRAM support disabled. Falling back to legacy ModelPatcher. VRAM estimates may be unreliable especially on Windows")
    return comfy.memory_management.aimdo_enabled


def check_comfy_path():
    import comfy

    expected = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "comfy")
    paths = list(comfy.__path__)
    if len(paths) != 1 or os.path.realpath(paths[0]) != os.path.realpath(expected):
        raise SystemExit(f"comfy resolves to {paths} instead of only {expected}: remove the other comfy package from the Python path")


def parse_comfy_args(argv_groups):
    import comfy.options
    import comfy.cli_args

    known = comfy.cli_args.parser._option_string_actions
    argv = []
    for group in argv_groups:
        if group[0] in known:
            argv += group
        else:
            logging.warning("comfy has no %s option, it is skipped", group[0])
    print("reforge_comfy backend args:", " ".join(argv))

    saved = sys.argv
    comfy.options.enable_args_parsing()
    try:
        sys.argv = [saved[0]] + argv
        importlib.reload(comfy.cli_args)
    finally:
        sys.argv = saved
        comfy.options.enable_args_parsing(False)


def apply_startup_settings(args):
    settings_file = getattr(args, "ui_settings_file", None) or "config.json"
    if not os.path.isfile(settings_file):
        return args
    try:
        with open(settings_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return args
    if not isinstance(data, dict):
        return args

    cli_vram = any(
        bool(getattr(args, attr, False))
        for attr in (
            "enable_dynamic_vram",
            "disable_dynamic_vram",
            "always_gpu",
            "always_high_vram",
            "always_low_vram",
            "always_no_vram",
            "always_cpu",
        )
    )
    if not cli_vram:
        dyn = data.get("dynamic_vram")
        if dyn == "Enabled":
            args.enable_dynamic_vram = True
        elif dyn == "Disabled":
            args.disable_dynamic_vram = True

    if getattr(args, "vram_headroom", None) is None:
        headroom = data.get("vram_headroom")
        if isinstance(headroom, (int, float)) and not isinstance(headroom, bool) and math.isfinite(headroom) and float(headroom) > 0:
            args.vram_headroom = float(headroom)

    if getattr(args, "fast", None) is None:
        raw_fast = data.get("fast_features")
        if isinstance(raw_fast, list) and raw_fast:
            from modules_forge import args_parser

            valid_vals = {"fp16_accumulation", "fp8_matrix_mult", "cublas_ops", "autotune", "diffusion_graphs"}
            enum_map = {e.value: e for e in args_parser.PerformanceFeature}
            chosen = []
            seen = set()
            for item in raw_fast:
                val = str(item).strip()
                if val in valid_vals and val not in seen:
                    seen.add(val)
                    chosen.append(enum_map.get(val, val))
            if chosen:
                args.fast = chosen

    if getattr(args, "default_device", None) is None:
        raw_primary = data.get("sd_primary_gpu")
        if isinstance(raw_primary, int) and not isinstance(raw_primary, bool) and raw_primary >= 0:
            args._startup_primary_gpu = raw_primary
        elif isinstance(raw_primary, str):
            m = re.match(r"^\s*(?:gpu\s*:\s*)?(\d+)(?:\s*(?:$|-|\())", raw_primary.strip(), re.IGNORECASE)
            if m:
                args._startup_primary_gpu = int(m.group(1))

    return args


def install_cublas_ops_guards():
    """Guard cublas_ops 0.0.5 against simt_hgemv.cu bugs and missing CUDAGuard in cublas_hgemm_axbT.

    Protects all batch==1 calls where cublas_half_matmul dispatches to hgemv_simt
    (in_features % 256 != 0 silent truncation, in_features < 256 crash,
    out_features % 4 != 0 OOB/dropped rows, hardcoded stream 0), and wraps
    _cublas_hgemm_axbT with torch.cuda.device(dev) on cross-device mismatch.
    Idempotent and safe on CPU-only runs (does not initialize CUDA).
    """
    try:
        import cublas_ops
    except (ImportError, OSError):
        return False

    import torch
    from torch.nn import functional as F

    cur_hgemv_simt = getattr(cublas_ops, "hgemv_simt", None)
    if cur_hgemv_simt is not None and not getattr(cur_hgemv_simt, "_reforge_cublas_guard", False):
        @torch.no_grad()
        def _safe_hgemv_simt(vec, mat, block_dim_x=32):
            return F.linear(vec, mat, None)

        _safe_hgemv_simt._reforge_cublas_guard = True
        _safe_hgemv_simt._reforge_orig = cur_hgemv_simt
        cublas_ops.hgemv_simt = _safe_hgemv_simt

    cur_simt_hgemv = getattr(cublas_ops, "_simt_hgemv", None)
    if cur_simt_hgemv is not None and not getattr(cur_simt_hgemv, "_reforge_cublas_guard", False):
        @torch.no_grad()
        def _safe_simt_hgemv(mat, vec, block_dim_x=32, block_dim_y=4):
            return F.linear(vec.reshape(1, -1), mat, None).reshape(-1, 1)

        _safe_simt_hgemv._reforge_cublas_guard = True
        _safe_simt_hgemv._reforge_orig = cur_simt_hgemv
        cublas_ops._simt_hgemv = _safe_simt_hgemv

    cur_hgemm_axbT = getattr(cublas_ops, "_cublas_hgemm_axbT", None)
    if callable(cur_hgemm_axbT) and not getattr(cur_hgemm_axbT, "_reforge_cublas_guard", False):
        orig_hgemm_axbT = cur_hgemm_axbT

        def _guarded_cublas_hgemm_axbT(a, b, *args, **kwargs):
            dev = getattr(b, "device", None)
            if dev is None or getattr(dev, "type", None) != "cuda":
                dev = getattr(a, "device", None)
            if (
                dev is not None
                and getattr(dev, "type", None) == "cuda"
                and torch.cuda.is_initialized()
                and dev.index is not None
                and dev.index != torch.cuda.current_device()
            ):
                with torch.cuda.device(dev):
                    return orig_hgemm_axbT(a, b, *args, **kwargs)
            return orig_hgemm_axbT(a, b, *args, **kwargs)

        _guarded_cublas_hgemm_axbT._reforge_cublas_guard = True
        _guarded_cublas_hgemm_axbT._reforge_orig = orig_hgemm_axbT
        cublas_ops._cublas_hgemm_axbT = _guarded_cublas_hgemm_axbT

    return True


def initialize():
    # adds the A1111 flags to the parser and COMMANDLINE_ARGS to sys.argv, as launch.py does before webui.py
    import modules.cmd_args  # noqa: F401
    from modules_forge import args_parser

    args_parser.args, _ = args_parser.parser.parse_known_args()
    args = apply_startup_settings(args_parser.args)

    requested_fast = [] if args.fast is None else [getattr(feature, "value", str(feature)) for feature in args.fast] or list(FAST_DEFAULT)
    wants_diffusion_graphs = "diffusion_graphs" in requested_fast
    wants_autotune = "autotune" in requested_fast
    env_alloc = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    cuda_malloc_active = "backend:cudaMallocAsync" in env_alloc
    if not args.always_cpu and (args.cuda_malloc or (wants_diffusion_graphs and not wants_autotune)):
        from modules_forge.cuda_malloc import try_cuda_malloc
        cuda_malloc_active = bool(try_cuda_malloc())
    args._cuda_malloc_active = cuda_malloc_active

    if args.cuda_device == "all":
        print("Set cuda devices to: all")
    elif args.cuda_device is not None:
        dev_str = str(args.cuda_device)
        os.environ['CUDA_VISIBLE_DEVICES'] = dev_str
        os.environ['HIP_VISIBLE_DEVICES'] = dev_str
        os.environ['ASCEND_RT_VISIBLE_DEVICES'] = dev_str
        print("Set device to:", args.cuda_device)

    if getattr(args, "oneapi_device_selector", None) is not None:
        os.environ["ONEAPI_DEVICE_SELECTOR"] = str(args.oneapi_device_selector)

    import torch

    cpu_wheel = torch.version.cuda is None and torch.version.hip is None and getattr(torch.version, "xpu", None) is None and not torch.backends.mps.is_available()
    cpu_mode = bool(args.always_cpu or cpu_wheel)
    startup_primary_idx = None
    if not cpu_mode:
        if getattr(args, "default_device", None) is not None:
            idx = int(args.default_device)
            if torch.cuda.is_available():
                count = torch.cuda.device_count()
                if not (0 <= idx < count):
                    raise SystemExit(f"--default-device {idx} is out of range ({count} visible CUDA device(s))")
                torch.cuda.set_device(idx)
                startup_primary_idx = idx
                print(f"Set default device to: cuda:{idx} ({count} visible)")
            elif getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
                count = torch.xpu.device_count()
                if not (0 <= idx < count):
                    raise SystemExit(f"--default-device {idx} is out of range ({count} visible XPU device(s))")
                torch.xpu.set_device(idx)
                startup_primary_idx = idx
                print(f"Set default device to: xpu:{idx} ({count} visible)")
        elif getattr(args, "_startup_primary_gpu", None) is not None:
            saved_idx = int(args._startup_primary_gpu)
            if torch.cuda.is_available():
                count = torch.cuda.device_count()
                if count > 1 and 0 <= saved_idx < count:
                    torch.cuda.set_device(saved_idx)
                    print(f"Applied saved Primary GPU: cuda:{saved_idx} ({count} visible)")
            elif getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
                count = torch.xpu.device_count()
                if count > 1 and 0 <= saved_idx < count:
                    torch.xpu.set_device(saved_idx)
                    print(f"Applied saved Primary GPU: xpu:{saved_idx} ({count} visible)")

    check_comfy_path()
    parse_comfy_args(translate(args, cpu_mode))
    import comfy.cli_args
    init_aimdo(comfy.cli_args.args)

    from modules_forge.compat import ldm_patched_alias, tokenizer_compat
    ldm_patched_alias.install()
    tokenizer_compat.install()

    import comfy.model_management as model_management
    # Must run BEFORE importing modules_forge.{forge_memory,multigpu,vae_strips}, which transitively
    # import comfy.ldm.modules.attention and lock optimized_attention at import time.
    enable_mslk_xformers(args, model_management)
    from modules_forge import comfy_multigpu_patcher, forge_memory, multigpu, vae_strips
    if not cpu_mode:
        if startup_primary_idx is not None:
            dev_type = "xpu" if model_management.is_intel_xpu() else "cuda"
            multigpu.set_startup_primary_device(torch.device(dev_type, startup_primary_idx))
        else:
            gpus = multigpu.visible_gpu_devices()
            multigpu.set_startup_primary_device(gpus[0] if gpus else model_management.get_torch_device())
    else:
        multigpu.set_startup_primary_device(model_management.get_torch_device())
    comfy_multigpu_patcher.install()
    install_cublas_ops_guards()
    forge_memory.install_cleanup_models_gc(model_management)
    vae_strips.install_strip_decode_hook()
    from modules_forge import clip_cache
    clip_cache.install()
    dynamic_vram = enable_dynamic_vram(comfy.cli_args.args, model_management, console_log_level(args))
    import comfy.ldm.modules.attention as attention

    device = model_management.get_torch_device()
    torch.zeros((1, 1)).to(device, torch.float32)
    model_management.soft_empty_cache()
    print(f"reforge_comfy backend: device {device}, vram state {model_management.vram_state.name}, "
          f"attention {attention.optimized_attention.__name__}, streams {model_management.NUM_STREAMS}, "
          f"pinned memory {model_management.MAX_PINNED_MEMORY > 0}, dynamic vram {dynamic_vram}")

    from modules_forge.shared import diffusers_dir

    for key in ('HF_HOME', 'HF_DATASETS_CACHE', 'HUGGINGFACE_HUB_CACHE', 'HUGGINGFACE_ASSETS_CACHE', 'HF_HUB_CACHE'):
        if key not in os.environ:
            os.environ[key] = diffusers_dir

    from modules_forge import families
    families.register()
