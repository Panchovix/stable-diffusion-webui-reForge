import importlib
import logging
import os
import sys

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
    ("disable_attention_upcast", "--dont-upcast-attention"),
    ("dont_upcast_attention", "--dont-upcast-attention"),
    ("pytorch_deterministic", "--deterministic"),
    ("force_channels_last", "--force-channels-last"),
    ("supports_fp8_compute", "--supports-fp8-compute"),
    ("mmap_torch_files", "--mmap-torch-files"),
    ("disable_mmap", "--disable-mmap"),
]
VALUE_FLAGS = [("reserve_vram", "--reserve-vram"), ("oneapi_device_selector", "--oneapi-device-selector")]
VRAM_FLAGS = {"--gpu-only", "--highvram", "--lowvram", "--novram"}
FAST_DEFAULT = ["fp16_accumulation", "fp8_matrix_mult", "cublas_ops"]
IGNORED = ["always_normal_vram", "cuda_stream", "directml", "disable_ipex_hijack", "nightly_builds"]


def xformers_requested(args):
    return getattr(args, "xformers", False) or getattr(args, "force_enable_xformers", False)


def translate(args, cpu):
    argv = [["--cpu"]] if cpu else []
    for name, flag in FLAGS:
        if getattr(args, name) and [flag] not in argv and not (cpu and flag in VRAM_FLAGS):
            argv.append([flag])
    if not xformers_requested(args) and ["--disable-xformers"] not in argv:
        argv.append(["--disable-xformers"])
    for name, flag in VALUE_FLAGS:
        if getattr(args, name) is not None:
            argv.append([flag, str(getattr(args, name))])
    fast = None if args.fast is None else [feature.value for feature in args.fast] or list(FAST_DEFAULT)
    if args.allow_fp16_accumulation:
        fast = fast or []
        if "fp16_accumulation" not in fast:
            fast.append("fp16_accumulation")
    if fast is not None:
        argv.append(["--fast"] + fast)
    argv.append(["--async-offload", "2"] if args.async_offload else ["--disable-async-offload"])
    if not args.pin_shared_memory:
        argv.append(["--disable-pinned-memory"])
    argv.append(["--disable-dynamic-vram"])
    argv.append(["--disable-nvml-pressure"])
    for name in IGNORED:
        value = getattr(args, name)
        if value is not None and value is not False:
            logging.warning("--%s has no effect on the reforge_comfy backend and is ignored%s", name.replace("_", "-"), ", use the lts branch for DirectML" if name == "directml" else "")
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


def initialize():
    from modules_forge import args_parser

    args_parser.args, _ = args_parser.parser.parse_known_args()
    args = args_parser.args

    if args.cuda_malloc:
        from modules_forge.cuda_malloc import try_cuda_malloc
        try_cuda_malloc()

    if args.cuda_device is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.cuda_device)
        print("Set device to:", args.cuda_device)

    import torch

    cpu_wheel = torch.version.cuda is None and torch.version.hip is None and getattr(torch.version, "xpu", None) is None and not torch.backends.mps.is_available()
    check_comfy_path()
    parse_comfy_args(translate(args, args.always_cpu or cpu_wheel))

    from modules_forge.compat import ldm_patched_alias
    ldm_patched_alias.install()

    import comfy.model_management as model_management
    enable_mslk_xformers(args, model_management)
    import comfy.ldm.modules.attention as attention

    device = model_management.get_torch_device()
    torch.zeros((1, 1)).to(device, torch.float32)
    model_management.soft_empty_cache()
    print(f"reforge_comfy backend: device {device}, vram state {model_management.vram_state.name}, "
          f"attention {attention.optimized_attention.__name__}, streams {model_management.NUM_STREAMS}, "
          f"pinned memory {not model_management.DISABLE_PINNED_MEMORY}")

    import modules_forge.patch_basic
    modules_forge.patch_basic.patch_all_basics()

    from modules_forge.shared import diffusers_dir

    for key in ('HF_HOME', 'HF_DATASETS_CACHE', 'HUGGINGFACE_HUB_CACHE', 'HUGGINGFACE_ASSETS_CACHE', 'HF_HUB_CACHE'):
        if key not in os.environ:
            os.environ[key] = diffusers_dir

    from modules_forge import families
    families.register()
