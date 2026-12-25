import contextlib
import dataclasses
import functools
import inspect
import logging
import os
import warnings

import torch

import comfy.utils
from comfy.patcher_extension import WrappersMP
from comfy.quant_ops import QUANT_ALGOS
from modules.paths_internal import data_path
from modules_forge import block_modifiers

COMPILE_KEY = "torch.compile"
EAGER_SETTING = "torch_compile_eager is on in Settings"
RECOMPILE_LIMIT = 64
# bumped when a fake kernel changes, the FX graph cache does not key on fake implementations
INDUCTOR_CACHE = "inductor-2"
STEP_KEYS = ("sample_sigmas", "cond_or_uncond", "uuids", "sigmas")
# the inductor options of the torch_compile_options setting and their flags, triton.cudagraphs has its own setting
FLAG_OPTIONS = {
    "epilogue_fusion": "torch_compile_epilogue_fusion",
    "max_autotune": "torch_compile_max_autotune",
    "fallback_random": "torch_compile_fallback_random",
    "shape_padding": "torch_compile_shape_padding",
    "trace.enabled": "torch_compile_trace",
    "trace.graph_diagram": "torch_compile_graph_diagram",
}


# TRITON_LIBDEVICE_PATH the server started with, otherwise inductor sets it while emulate_precision_casts is on
STARTUP_LIBDEVICE = os.environ.get("TRITON_LIBDEVICE_PATH")
# without a CUDA toolkit emulate_precision_casts keeps Triton's bundled libdevice, a 1 ULP difference in pow and erf
warnings.filterwarnings("ignore", message=r".*; using Triton's bundled libdevice")


def skip_step_guards(guard_entries):
    return [not ("transformer_options" in entry.name and any(f"['{key}']" in entry.name for key in STEP_KEYS)) for entry in guard_entries]


AUDIO_TIME_AXIS = {"LTXAV": 2, "MiniMaxH3": 3}


def dynamic_dims(family):
    if family is None:
        return 4, [2, 3]
    if family.nested:
        audio = AUDIO_TIME_AXIS.get(family.name)
        return list, {5: [2, 3, 4], **({4: [audio]} if audio is not None else {})}
    dimensions = (family.latent or {}).get("dimensions")
    if dimensions == 2:
        return 4, [2, 3]
    if dimensions == 3:
        return 5, ([2] if family.kind in ("video", "av") else []) + [3, 4]
    return None, []


def dynamic_dims_hook(family):
    ndim, dims = dynamic_dims(family)
    # a hard mark raises when the model specializes the dim (Wan frames in its RoPE), a soft one recompiles
    mark = torch._dynamo.mark_dynamic if family is None else torch._dynamo.maybe_mark_dynamic

    def mark_dims_dynamic(module, args, kwargs=None):
        if dims and args:
            if ndim is list:
                if isinstance(args[0], (list, tuple)):
                    for x in args[0]:
                        if isinstance(x, torch.Tensor) and x.ndim in dims:
                            mark(x, dims[x.ndim])
            elif isinstance(args[0], torch.Tensor) and args[0].ndim == ndim:
                mark(args[0], dims)
        context = kwargs.get("context") if kwargs else (args[2] if len(args) > 2 else None)
        if isinstance(context, torch.Tensor) and context.ndim == 3:
            torch._dynamo.maybe_mark_dynamic(context, 1)

    return mark_dims_dynamic


def setting(name, default="Command line"):
    from modules import shared
    return getattr(shared.opts, name, default)


def option():
    return setting("torch_compile")


def mode_option():
    return setting("torch_compile_mode")


def eager_option():
    return bool(setting("torch_compile_eager", False))


def on_off(selected, flag):
    if selected in ("on", "off"):
        return selected == "on"
    return bool(flag)


def emulate_option(cmd_args):
    """emulate_precision_casts of the setting and the flags, None for Automatic"""
    selected = setting("torch_compile_emulate_precision_casts")
    if selected in ("on", "off"):
        return selected == "on"
    if selected == "Automatic":
        return None
    if getattr(cmd_args, "torch_compile_no_emulate_precision_casts", False):
        return False
    return True if getattr(cmd_args, "torch_compile_emulate_precision_casts", False) else None


@dataclasses.dataclass(frozen=True)
class Settings:
    backend: str
    mode: str
    cudagraphs: bool
    static: bool
    options: tuple
    # None follows the family, see emulate_for
    emulate_precision_casts: bool | None = None
    # whether cudagraphs comes from the Settings radio, for the warnings only
    cudagraphs_setting: bool = dataclasses.field(default=False, compare=False)


@functools.cache
def warn_unknown_mode(mode):
    logging.warning("torch.compile: this torch has no mode %s, compiling with mode default", mode)


def settings(cmd_args):
    """The compile configuration of the Settings, each knob in Command line falls back to its flag"""
    backend = setting("torch_compile_backend")
    backend = cmd_args.torch_compile_backend if backend == "Command line" else backend
    mode = mode_option()
    mode = cmd_args.torch_compile_mode if mode == "Command line" else mode
    if backend == "inductor":
        from torch._inductor import list_mode_options

        # lite is missing from older torch builds
        if mode not in list_mode_options():
            warn_unknown_mode(mode)
            mode = "default"
    graphs = setting("torch_compile_cudagraphs")
    chosen = set(setting("torch_compile_options", None) or ()) | {key for key, flag in FLAG_OPTIONS.items() if getattr(cmd_args, flag, False)}
    return Settings(backend=backend, mode=mode,
                    cudagraphs=on_off(graphs, getattr(cmd_args, "torch_compile_cudagraphs", False)),
                    static=on_off(setting("torch_compile_static"), getattr(cmd_args, "torch_compile_static", False)),
                    options=tuple(key for key in FLAG_OPTIONS if key in chosen),
                    emulate_precision_casts=emulate_option(cmd_args),
                    cudagraphs_setting=graphs in ("on", "off"))


def eager_reason(model, transformer_options):
    if eager_option():
        return EAGER_SETTING
    if block_modifiers.active(transformer_options):
        return "block modifiers are set"
    # an extension that swaps modules during the call leaves its name in model_options["transformer_options"]
    requested = transformer_options.get("eager_reason")
    if requested:
        return str(requested)
    if getattr(model, "model_lowvram", False):
        return "the model is partially loaded (lowvram)"
    patcher = getattr(model, "current_patcher", None)
    if patcher is not None and patcher.weight_wrapper_patches:
        return "weight wrapper patches are set"
    return None


def wanted(family, cmd_args):
    return on_off(option(), cmd_args.torch_compile)


def compile_mode(cmd_args):
    return settings(cmd_args).mode


def effective_mode(cmd_args):
    config = settings(cmd_args)
    return config.mode if config.backend == "inductor" else config.backend


def compiles(family, cmd_args, dynamic):
    # apply() does not compile a dynamically loaded diffusion model
    return wanted(family, cmd_args) and not dynamic


def mark(unet, capable):
    # on the inner model, which the clones of the patcher share
    unet.model.compile_capable = bool(capable)


def capable(unet):
    """Whether the diffusion model was loaded classic with ordinary weights, so it can be compiled without a reload"""
    return bool(getattr(getattr(unet, "model", None), "compile_capable", False))


def model_unet(sd_model):
    objects = getattr(sd_model, "forge_objects_original", None) or getattr(sd_model, "forge_objects", None)
    return getattr(objects, "unet", None)


def load_settings(sd_model):
    return {"torch_compile_capable": capable(model_unet(sd_model))}


def load_settings_changed(recorded, cmd_args):
    """Why a model loaded with the recorded compile support has to load again now, None if it does not"""
    if wanted(None, cmd_args) and not recorded.get("torch_compile_capable", False):
        return "it was loaded without compile support, torch.compile is now on"
    return None


def emulate_for(config, family):
    """emulate_precision_casts of a compile of family, Automatic takes the hint of the family and is off without one"""
    if config.emulate_precision_casts is not None:
        return config.emulate_precision_casts
    return bool(getattr(family, "compile_emulate_precision_casts", False))


def settings_key(cmd_args, family=None):
    # what compile_kwargs reads from the settings and the flags, the rest of the kwargs is fixed for a loaded model
    config = settings(cmd_args)
    # emulate_precision_casts is an inductor option, it does not rebuild the cudagraphs backend
    if config.backend != "inductor":
        return dataclasses.replace(config, emulate_precision_casts=True)
    # resolved, so Automatic recompiles for a family that resolves otherwise and not for the same one
    return dataclasses.replace(config, emulate_precision_casts=emulate_for(config, family))


def toolkit_libdevice_off():
    """Undoes the CUDA toolkit libdevice an emulated compile left in the process, so off compiles like a server started with it off"""
    if STARTUP_LIBDEVICE is not None or os.environ.pop("TRITON_LIBDEVICE_PATH", None) is None:
        return
    try:
        from triton import knobs
    except ImportError:
        return
    del knobs.nvidia.libdevice_path


def _clone_output(out):
    if getattr(out, "is_nested", False) and hasattr(out, "unbind"):
        import comfy.nested_tensor

        return comfy.nested_tensor.NestedTensor([t.clone() if torch.is_tensor(t) else t for t in out.unbind()])
    if torch.is_tensor(out):
        return out.clone()
    return out


_DIFFUSION_CACHE_WRAPPER_KEYS = ("easycache", "forecast_cache")
_NONRECURSIVE_DISABLED_CACHE: dict[object, object] = {}


def _has_diffusion_cache_wrapper(transformer_options):
    if not isinstance(transformer_options, dict):
        return False
    wrappers = transformer_options.get("wrappers")
    if not isinstance(wrappers, dict):
        return False
    dm_wrappers = wrappers.get(WrappersMP.DIFFUSION_MODEL)
    if not isinstance(dm_wrappers, dict):
        return False
    return any(dm_wrappers.get(key) for key in _DIFFUSION_CACHE_WRAPPER_KEYS)


def _disable_cache_wrappers_nonrecursive(transformer_options):
    wrappers = transformer_options.get("wrappers")
    dm_wrappers = wrappers.get(WrappersMP.DIFFUSION_MODEL)
    new_dm = dict(dm_wrappers)
    changed = False
    for key in _DIFFUSION_CACHE_WRAPPER_KEYS:
        fns = new_dm.get(key)
        if not fns:
            continue
        wrapped = []
        for fn in fns:
            disabled = _NONRECURSIVE_DISABLED_CACHE.get(fn)
            if disabled is None:
                disabled = torch.compiler.disable(fn, recursive=False)
                _NONRECURSIVE_DISABLED_CACHE[fn] = disabled
            wrapped.append(disabled)
        new_dm[key] = wrapped
        changed = True
    if not changed:
        return transformer_options
    new_wrappers = dict(wrappers)
    new_wrappers[WrappersMP.DIFFUSION_MODEL] = new_dm
    new_topts = dict(transformer_options)
    new_topts["wrappers"] = new_wrappers
    return new_topts


class _InnerForwardModule(torch.nn.Module):
    def __init__(self, module, fn):
        super().__init__()
        self.module = module
        self._fn = fn

    def forward(self, *args, **kwargs):
        return self._fn(*args, **kwargs)


class CompiledApplyModel:
    def __init__(self, compiled, cudagraphs, mode=None, settings=None, static=False, emulate=False, source_model=None, compile_kwargs=None, family=None):
        self.compiled = compiled
        self.cudagraphs = cudagraphs
        self.mode = mode
        self.settings = settings
        self.static = static
        self.emulate = emulate
        self.source_model = source_model
        self._compile_kwargs = compile_kwargs
        self._family = family
        self._compiled_inner = None
        self.eager_reason = None
        self.new_batch()

    def new_batch(self):
        # the calls of the current batch, for the infotext
        self.compiled_calls = 0
        self.eager_reasons = []

    def __deepcopy__(self, memo):
        return self

    def _get_compiled_inner(self, actual_model):
        if self._compiled_inner is not None:
            return self._compiled_inner
        if self._compile_kwargs is None or actual_model is None:
            return None
        orig_inner = getattr(actual_model, "_forward", None)
        if not callable(orig_inner):
            return None
        inner_mod = _InnerForwardModule(actual_model, orig_inner)
        compiled_inner = torch.compile(inner_mod, **self._compile_kwargs)
        if not self.static:
            compiled_inner.register_forward_pre_hook(dynamic_dims_hook(self._family), with_kwargs=True)
        self._compiled_inner = compiled_inner
        return compiled_inner

    def _run_with_inner_compiled(self, executor, actual_model, compiled_inner, x, t, c_concat, c_crossattn, control, transformer_options, kwargs):
        had_attr = "_forward" in actual_model.__dict__
        prev = actual_model.__dict__.get("_forward")

        def _restore():
            if had_attr:
                actual_model.__dict__["_forward"] = prev
            else:
                actual_model.__dict__.pop("_forward", None)

        def _proxy(*a, **kw):
            _restore()
            try:
                if self.cudagraphs:
                    torch.compiler.cudagraph_mark_step_begin()
                    return _clone_output(compiled_inner(*a, **kw))
                return compiled_inner(*a, **kw)
            finally:
                actual_model.__dict__["_forward"] = _proxy

        actual_model.__dict__["_forward"] = _proxy
        try:
            return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
        finally:
            _restore()

    def __call__(self, executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
        actual_model = getattr(executor.class_obj, "diffusion_model", None)
        if self.source_model is not None and actual_model is not None and actual_model is not self.source_model:
            secondary_reason = "MultiGPU secondary clone"
            if secondary_reason not in self.eager_reasons:
                self.eager_reasons.append(secondary_reason)
            return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
        reason = eager_reason(executor.class_obj, transformer_options)
        if reason != self.eager_reason:
            self.eager_reason = reason
            if reason is not None:
                logging.warning("torch.compile: %s, running without torch.compile until that changes", reason)
        if reason is not None:
            if reason not in self.eager_reasons:
                self.eager_reasons.append(reason)
            return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
        self.compiled_calls += 1
        if _has_diffusion_cache_wrapper(transformer_options):
            compiled_inner = self._get_compiled_inner(actual_model)
            if compiled_inner is not None:
                return self._run_with_inner_compiled(
                    executor, actual_model, compiled_inner, x, t, c_concat, c_crossattn, control, transformer_options, kwargs
                )
            transformer_options = _disable_cache_wrappers_nonrecursive(transformer_options)
        original = comfy.utils.set_attr(executor.class_obj, "diffusion_model", self.compiled)
        try:
            if self.cudagraphs:
                torch.compiler.cudagraph_mark_step_begin()
                return _clone_output(executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs))
            return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
        finally:
            comfy.utils.set_attr(executor.class_obj, "diffusion_model", original)


def _apply_inductor_tuning_options(options):
    from torch._inductor import config as inductor_config

    conv_env = os.environ.get("REFORGE_COMPILE_CONV_BACKENDS", "").strip()
    if conv_env:
        if hasattr(inductor_config, "max_autotune_conv_backends"):
            options["max_autotune_conv_backends"] = conv_env.upper()
    elif (
        options.get("max_autotune")
        and getattr(torch.version, "cuda", None)
        and not getattr(torch.version, "hip", None)
        and hasattr(inductor_config, "max_autotune_conv_backends")
    ):
        # Triton conv2d templates lose 2-10x to cuDNN on NVIDIA CUDA while wasting minutes of autotuning.
        options.setdefault("max_autotune_conv_backends", "ATEN")

    cpp_wrapper_env = os.environ.get("REFORGE_COMPILE_CPP_WRAPPER", "").strip().lower()
    if cpp_wrapper_env in ("1", "true", "yes", "on") and hasattr(inductor_config, "cpp_wrapper"):
        options["cpp_wrapper"] = True
    elif cpp_wrapper_env in ("0", "false", "no", "off") and hasattr(inductor_config, "cpp_wrapper"):
        options["cpp_wrapper"] = False

    realize_env = os.environ.get("REFORGE_COMPILE_REALIZE_READS", "").strip()
    if realize_env and hasattr(inductor_config, "realize_reads_threshold"):
        try:
            val = int(realize_env)
        except ValueError:
            logging.warning("torch.compile: ignoring invalid REFORGE_COMPILE_REALIZE_READS=%r", realize_env)
        else:
            if val > 0:
                options["realize_reads_threshold"] = val
            else:
                logging.warning("torch.compile: ignoring non-positive REFORGE_COMPILE_REALIZE_READS=%r", realize_env)

    gemm_env = os.environ.get("REFORGE_COMPILE_GEMM_BACKENDS", "").strip()
    if gemm_env and hasattr(inductor_config, "max_autotune_gemm_backends"):
        options["max_autotune_gemm_backends"] = gemm_env.upper()


def compile_kwargs(cmd_args, sage, family=None):
    config = settings(cmd_args)
    backend = config.backend
    if backend == "cudagraphs":
        if sage:
            logging.warning("torch.compile: the cudagraphs backend is not used with sage attention, the model runs without torch.compile")
            return None
        options = {}
    else:
        from torch._inductor import list_mode_options

        mode = config.mode
        options = dict(list_mode_options(mode))
        options.update({key: True for key in config.options})
        # keeps the bf16/fp16 rounding of eager between fused ops, explicit so TORCHINDUCTOR_EMULATE_PRECISION_CASTS does not decide
        options["emulate_precision_casts"] = emulate_for(config, family)
        if config.cudagraphs:
            options["triton.cudagraphs"] = True
        if sage or not config.cudagraphs:
            if options.get("triton.cudagraphs"):
                source = "the torch.compile CUDA graphs setting" if config.cudagraphs_setting else "--torch-compile-cudagraphs"
                sources = ([f"mode {mode}"] if list_mode_options(mode).get("triton.cudagraphs") else []) + ([source] if config.cudagraphs else [])
                if sage:
                    reason = "sage attention is active"
                else:
                    reason = "torch.compile CUDA graphs is off in Settings" if config.cudagraphs_setting else "--torch-compile-cudagraphs is not set"
                logging.warning("torch.compile: CUDA graphs of %s are turned off because %s (triton.cudagraphs=False)", " and ".join(sources), reason)
            options["triton.cudagraphs"] = False
        _apply_inductor_tuning_options(options)
    static = config.static
    print(f"torch.compile: {backend} backend, options {options}" + (", static shapes" if static else ""))
    options["guard_filter_fn"] = skip_step_guards
    limit = {"recompile_limit": RECOMPILE_LIMIT} if "recompile_limit" in inspect.signature(torch.compile).parameters else {}
    return dict(backend=backend, options=options, dynamic=False if static else None, **limit)


@functools.cache
def warn_unsupported_attention():
    logging.warning("torch.compile: split and sub-quadratic attention are not supported under compile, running eager")


def dynamic_notice(cmd_args):
    # --torch-compile turns dynamic VRAM off unless --enable-dynamic-vram keeps it on
    if getattr(cmd_args, "torch_compile", False):
        print("torch.compile is on in Settings but the server runs with dynamic VRAM: --enable-dynamic-vram keeps it on, start the server without it to compile")
    else:
        print("torch.compile is on in Settings but the server runs with dynamic VRAM: start it with --disable-dynamic-vram (or --torch-compile) to compile")


def install_malloc_graph_guard():
    """Let Dynamo compile the model without tracing Comfy's native allocation recorder."""
    import comfy.model_prefetch as prefetch

    def eager_only(fn, skipped):
        if getattr(fn, "_reforge_eager_allocations", False):
            return fn

        @functools.wraps(fn)
        def guarded(*args, **kwargs):
            if torch.compiler.is_compiling():
                return skipped
            return fn(*args, **kwargs)

        guarded._reforge_eager_allocations = True
        return guarded

    # A stream resumed by Dynamo can be torch.Stream, without the CUDA handle
    # required by aimdo. Skip both edges so an enclosing eager scope stays intact.
    prefetch.malloc_graph_enabled = eager_only(prefetch.malloc_graph_enabled, False)
    prefetch.malloc_graph_begin = eager_only(prefetch.malloc_graph_begin, None)
    prefetch.malloc_graph_end = eager_only(prefetch.malloc_graph_end, None)
    if not getattr(prefetch.prefetch_queue_pop, "_reforge_eager_allocations", False):
        orig_pop = prefetch.prefetch_queue_pop

        @functools.wraps(orig_pop)
        def guarded_pop(queue, device, module, dtype=None, core=None, enable_graph=False, generator=None, malloc_scope=None, malloc_close_scope=False):
            if torch.compiler.is_compiling():
                if core is not None:
                    core()
                return
            return orig_pop(queue, device, module, dtype=dtype, core=core, enable_graph=enable_graph, generator=generator, malloc_scope=malloc_scope, malloc_close_scope=malloc_close_scope)

        guarded_pop._reforge_eager_allocations = True
        prefetch.prefetch_queue_pop = guarded_pop


def _fake_tensor_mode_active() -> bool:
    if torch.compiler.is_compiling():
        return True
    try:
        return torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is not None
    except Exception:
        return False


def install_comfy_kitchen_empty_tensor_guard(device=None) -> bool:
    """Prevent comfy_kitchen._empty_cuda_tensor from caching FakeTensors during cold torch.compile."""
    try:
        import comfy_kitchen.backends.cuda as ck_cuda
    except Exception:
        return False
    orig = getattr(ck_cuda, "_empty_cuda_tensor", None)
    cache = getattr(ck_cuda, "_empty_cuda_tensors", None)
    if orig is None or not isinstance(cache, dict):
        return False

    from torch._subclasses.fake_tensor import FakeTensor

    if not getattr(orig, "_reforge_fake_safe", False):
        @functools.wraps(orig)
        def guarded_empty_cuda_tensor(dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
            if _fake_tensor_mode_active():
                return torch.empty(0, dtype=dtype, device=dev)
            key = (dev.type, dev.index, dtype)
            empty = cache.get(key)
            if empty is None or isinstance(empty, FakeTensor):
                empty = torch.empty(0, dtype=dtype, device=dev)
                if not isinstance(empty, FakeTensor):
                    cache[key] = empty
            return empty

        guarded_empty_cuda_tensor._reforge_fake_safe = True
        ck_cuda._empty_cuda_tensor = guarded_empty_cuda_tensor

    # Evict any FakeTensor that may have been cached before the guard was installed.
    for key in [k for k, v in list(cache.items()) if isinstance(v, FakeTensor)]:
        cache.pop(key, None)

    if device is not None and not _fake_tensor_mode_active():
        try:
            dev = torch.device(device)
            if dev.type == "cuda" and torch.cuda.is_available():
                if dev.index is None:
                    dev = torch.device("cuda", torch.cuda.current_device())
                for dt in (torch.bfloat16, torch.float16, torch.float32, torch.int8):
                    ck_cuda._empty_cuda_tensor(dev, dt)
        except Exception:
            pass
    return True


def apply(unet, cmd_args, family=None):
    from modules_forge import multigpu

    if unet.is_dynamic():
        logging.warning("torch.compile: the diffusion model is loaded with dynamic VRAM, which torch.compile does not compile, the model runs without torch.compile")
        if option() == "on":
            dynamic_notice(cmd_args)
        return
    if multigpu.has_gpu() and getattr(getattr(unet, "load_device", None), "type", None) == "cpu":
        logging.warning("torch.compile: diffusion model is placed on CPU, running eager without torch.compile")
        return
    # the kernel forge_loader.apply_attention_override recorded on this model, a per-model override or the backend one
    kernel = getattr(unet, "attention_kernel", None)
    if kernel in ("split", "sub_quad"):
        warn_unsupported_attention()
        return
    w4a8 = sorted({m.quant_format for m in unet.model.diffusion_model.modules() if QUANT_ALGOS.get(getattr(m, "quant_format", None), {}).get("comfy_tensor_layout") == "AsymW4A8Int8Layout"})
    if w4a8:
        logging.warning("torch.compile: %s weights cannot be compiled, the model runs without torch.compile", ", ".join(w4a8))
        return
    from modules_forge import sdnq_quant
    if sdnq_quant.has_quantized_matmul_layers(unet):
        logging.warning("torch.compile: SDNQ quantized matmul layers are not compiled yet; running eager without torch.compile (set SDNQ quantized matmul to disabled to compile eager-dequant SDNQ)")
        return
    import comfy.model_management

    # sage counts only when that kernel is sage, or the backend attention is sage
    sage3 = None
    if kernel == "sage3":
        from modules_forge import attention_sage3
        sage3 = attention_sage3.function(unet.load_device)
    sage = kernel in ("sage", "sage3") or comfy.model_management.sage_attention_enabled()
    kwargs = compile_kwargs(cmd_args, bool(sage), family)
    if kwargs is None:
        # a wrapper built with earlier settings would keep the model compiled
        unet.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, COMPILE_KEY)
        return
    if sage3 is not None:
        attention_sage3.compile_through_op()
    emulate = kwargs["options"].get("emulate_precision_casts")
    if emulate is False:
        toolkit_libdevice_off()
    import torch._dynamo
    from torch._inductor.runtime.cache_dir_utils import default_cache_dir

    if os.environ.get("TORCHINDUCTOR_CACHE_DIR", default_cache_dir()) == default_cache_dir():
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(data_path, "cache", INDUCTOR_CACHE)
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = RECOMPILE_LIMIT
        torch._dynamo.config.accumulated_recompile_limit = 512
    else:
        torch._dynamo.config.cache_size_limit = RECOMPILE_LIMIT
    source_model = unet.get_model_object("diffusion_model")
    install_malloc_graph_guard()
    install_comfy_kitchen_empty_tensor_guard(getattr(unet, "load_device", None))
    compiled = torch.compile(source_model, **kwargs)
    static = kwargs["dynamic"] is False
    if not static:
        compiled.register_forward_pre_hook(dynamic_dims_hook(family), with_kwargs=True)
    unet.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, COMPILE_KEY)
    cudagraphs = kwargs["backend"] == "cudagraphs" or kwargs["options"].get("triton.cudagraphs", False)
    unet.add_wrapper_with_key(
        WrappersMP.APPLY_MODEL,
        COMPILE_KEY,
        CompiledApplyModel(
            compiled,
            cudagraphs,
            effective_mode(cmd_args),
            settings_key(cmd_args, family),
            static,
            emulate is True,
            source_model=source_model,
            compile_kwargs=kwargs,
            family=family,
        ),
    )


def patcher_wrapper(unet):
    if unet is None or not hasattr(unet, "get_wrappers"):
        return None
    return next((w for w in unet.get_wrappers(WrappersMP.APPLY_MODEL, COMPILE_KEY) if isinstance(w, CompiledApplyModel)), None)


def compiled_wrapper(sd_model):
    return patcher_wrapper(getattr(getattr(sd_model, "forge_objects", None), "unet", None))


def reconcile(sd_model, cmd_args):
    """Brings the compile wrapper of the base patcher in line with the settings, before the LoRA clone of the generation"""
    unet = getattr(getattr(sd_model, "forge_objects_original", None), "unet", None)
    if unet is None or not hasattr(unet, "get_wrappers"):
        return
    family = getattr(sd_model, "family", None)
    attn_kernel = getattr(sd_model, "attention_kernel", None) or getattr(unet, "attention_kernel", None)
    if not wanted(family, cmd_args):
        state = "off"
    elif not capable(unet):
        state = "unsupported"
    else:
        state = (settings_key(cmd_args, family), attn_kernel)
    # each message once per change of state, not per generation
    if getattr(sd_model, "compile_state", None) == state:
        return
    sd_model.compile_state = state
    wrapper = patcher_wrapper(unet)
    if state == "off":
        if wrapper is not None:
            unet.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, COMPILE_KEY)
            print("torch.compile: off in Settings, the model runs eager")
    elif state == "unsupported":
        print("torch.compile is on in Settings but this model was loaded without compile support (dynamic VRAM or weights built for eager): reload it to compile")
    elif wrapper is None or wrapper.mode != effective_mode(cmd_args) or wrapper.settings != state[0] or getattr(wrapper, "_attention_kernel", attn_kernel) != attn_kernel:
        if family is not None and not family.compile_verified:
            print(f'Notice: {family.label or family.name} compiles without a verified compile window, report problems with torch.compile on this family')
        apply(unet, cmd_args, family)
        built = patcher_wrapper(unet)
        if built is not None:
            built._attention_kernel = attn_kernel
        if built is None and wrapper is not None:
            print("torch.compile: the model runs eager from the next step")
        elif built is not None and built is not wrapper:
            print(f"torch.compile: {built.mode} from the next step")
    # a LoRA clone kept from an earlier generation (the LoRA did not change) does not see the base patcher again
    target = patcher_wrapper(unet)
    for objects in (getattr(sd_model, "forge_objects_after_applying_lora", None), getattr(sd_model, "forge_objects", None)):
        other = getattr(objects, "unet", None)
        if other is None or other is unet or not hasattr(other, "get_wrappers") or patcher_wrapper(other) is target:
            continue
        other.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, COMPILE_KEY)
        if target is not None:
            other.add_wrapper_with_key(WrappersMP.APPLY_MODEL, COMPILE_KEY, target)


def new_batch(sd_model):
    wrapper = compiled_wrapper(sd_model)
    if wrapper is not None:
        wrapper.new_batch()


def infotext(sd_model):
    # models loaded without compile stay out, so references recorded without it do not change
    wrapper = compiled_wrapper(sd_model)
    if wrapper is None:
        return None
    # the cudagraphs backend already names its CUDA graphs
    mode = wrapper.mode + (" cudagraphs" if wrapper.cudagraphs and wrapper.mode != "cudagraphs" else "") + (" static" if wrapper.static else "") + (" emulate" if wrapper.emulate else "")
    if wrapper.compiled_calls == 0 and not wrapper.eager_reasons:
        # before the first step of the batch (params.txt) only the setting is known
        return f"eager ({EAGER_SETTING})" if eager_option() else mode
    if not wrapper.eager_reasons:
        return mode
    reasons = ", ".join(wrapper.eager_reasons)
    return f"eager ({reasons})" if wrapper.compiled_calls == 0 else f"{mode}, partly eager ({reasons})"


@contextlib.contextmanager
def uniform_grad_mode(patcher):
    # a model that can be compiled keeps its weights ordinary also while the wrapper is off, so it can turn on without a reload
    if capable(patcher) or patcher.get_wrappers(WrappersMP.APPLY_MODEL, COMPILE_KEY):
        with torch.inference_mode(False), torch.no_grad():
            yield
    else:
        yield
