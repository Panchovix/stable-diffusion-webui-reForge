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


_PP_STATE_UNCLONED_KEYS = frozenset({"transformer_options", "control", "ref_kv", "prefix_cache"})
_PP_COMPILE_META_KEY = "_torch_compile_pp_stages"
_TP_COMPILE_META_KEY = "_torch_compile_tp_ranks"


def _clone_pp_stage_output(out):
    """Clone stage output tensors safely so CUDA graph replay on microbatch m+1 never clobbers m."""
    if isinstance(out, dict):
        cloned = {}
        for k, v in out.items():
            if k in _PP_STATE_UNCLONED_KEYS:
                cloned[k] = v
            elif torch.is_tensor(v) or getattr(v, "is_nested", False):
                cloned[k] = _clone_output(v)
            elif isinstance(v, list):
                cloned[k] = [_clone_output(item) if (torch.is_tensor(item) or getattr(item, "is_nested", False)) else item for item in v]
            elif isinstance(v, tuple):
                cloned[k] = tuple(_clone_output(item) if (torch.is_tensor(item) or getattr(item, "is_nested", False)) else item for item in v)
            else:
                cloned[k] = v
        return cloned
    if isinstance(out, list):
        return [_clone_output(item) if (torch.is_tensor(item) or getattr(item, "is_nested", False)) else item for item in out]
    if isinstance(out, tuple):
        return tuple(_clone_output(item) if (torch.is_tensor(item) or getattr(item, "is_nested", False)) else item for item in out)
    return _clone_output(out)


def _pp_stage_dynamic_dims_hook(family):
    """Per-stage forward pre-hook marking dynamic dims inside PP `state: dict` or direct tensor args."""
    base_hook = dynamic_dims_hook(family)

    def mark_stage_dims(module, args, kwargs=None):
        if args and isinstance(args[0], dict):
            state = args[0]
            primary = None
            for key in ("x", "h", "img", "hidden_states", "vx"):
                val = state.get(key)
                if val is not None:
                    primary = val
                    break
            ctx = None
            for ckey in ("context", "txt", "v_context", "crossattn_emb"):
                cval = state.get(ckey)
                if torch.is_tensor(cval) and cval.ndim == 3:
                    ctx = cval
                    break
            if primary is not None:
                if torch.is_tensor(primary) and primary.ndim == 3:
                    torch._dynamo.maybe_mark_dynamic(primary, 1)
                    if ctx is not None:
                        torch._dynamo.maybe_mark_dynamic(ctx, 1)
                else:
                    base_hook(module, (primary,), {"context": ctx} if ctx is not None else {})
            elif ctx is not None:
                torch._dynamo.maybe_mark_dynamic(ctx, 1)
            for seq_key in ("img", "txt", "vx", "ax", "a_context"):
                t = state.get(seq_key)
                if torch.is_tensor(t) and t.ndim == 3:
                    torch._dynamo.maybe_mark_dynamic(t, 1)
            return
        base_hook(module, args, kwargs)

    return mark_stage_dims


class CompiledPPStages:
    """Tracks per-stage PP torch.compile state for infotext and reconcile without monolithic wrapping."""

    def __init__(self, executor, cudagraphs, mode=None, settings=None, static=False, emulate=False, stage_count=0):
        self.executor = executor
        self.cudagraphs = cudagraphs
        self.mode = mode
        self.settings = settings
        self.static = static
        self.emulate = emulate
        self.stage_count = stage_count
        self.eager_reason = None
        self.new_batch()

    def new_batch(self):
        self.compiled_calls = 0
        self.eager_reason = None
        self.eager_reasons = []

    def clear(self):
        if self.executor is not None and callable(getattr(self.executor, "clear_compiled_stages", None)):
            self.executor.clear_compiled_stages()

    def __deepcopy__(self, memo):
        return self


class CompiledTPRanks:
    """Tracks per-rank TP torch.compile state for infotext and reconcile without monolithic wrapping."""

    def __init__(self, tp_wrapper, cudagraphs, mode=None, settings=None, static=False, emulate=False, world_size=0):
        self.tp_wrapper = tp_wrapper
        self.cudagraphs = cudagraphs
        self.mode = mode
        self.settings = settings
        self.static = static
        self.emulate = emulate
        self.world_size = world_size
        self.eager_reason = None
        self.new_batch()

    def new_batch(self):
        self.compiled_calls = 0
        self.eager_reason = None
        self.eager_reasons = []

    def clear(self):
        if self.tp_wrapper is not None and callable(getattr(self.tp_wrapper, "clear_compiled_ranks", None)):
            self.tp_wrapper.clear_compiled_ranks()

    def __deepcopy__(self, memo):
        return self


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
        patcher = getattr(executor.class_obj, "current_patcher", None)
        if patcher is not None and (
            getattr(patcher, "shard_plan", None) is not None
            or getattr(patcher, "tp_wrapper", None) is not None
            or (getattr(patcher, "model_options", None) or {}).get("tp_wrapper") is not None
        ):
            return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
        actual_model = getattr(executor.class_obj, "diffusion_model", None)
        if getattr(actual_model, "_is_tp_wrapper", False):
            return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
        is_tp_shard = bool(getattr(actual_model, "_is_tp_shard", False))
        if (
            not is_tp_shard
            and self.source_model is not None
            and actual_model is not None
            and actual_model is not self.source_model
        ):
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


def _prepare_compile_env(unet, cmd_args, family=None):
    """Shared pre-compile checks, kwargs construction, and inductor cache/guard setup."""
    from modules_forge import multigpu

    if unet.is_dynamic():
        logging.warning("torch.compile: the diffusion model is loaded with dynamic VRAM, which torch.compile does not compile, the model runs without torch.compile")
        if option() == "on":
            dynamic_notice(cmd_args)
        return None
    if multigpu.has_gpu() and getattr(getattr(unet, "load_device", None), "type", None) == "cpu":
        logging.warning("torch.compile: diffusion model is placed on CPU, running eager without torch.compile")
        return None
    kernel = getattr(unet, "attention_kernel", None)
    if kernel in ("split", "sub_quad"):
        warn_unsupported_attention()
        return None
    dm = unet.model.diffusion_model
    inspect_root = getattr(dm, "orig_model", None) if getattr(dm, "_is_tp_wrapper", False) else dm
    if inspect_root is None:
        inspect_root = dm
    w4a8 = sorted({m.quant_format for m in inspect_root.modules() if QUANT_ALGOS.get(getattr(m, "quant_format", None), {}).get("comfy_tensor_layout") == "AsymW4A8Int8Layout"})
    if w4a8:
        logging.warning("torch.compile: %s weights cannot be compiled, the model runs without torch.compile", ", ".join(w4a8))
        return None
    from modules_forge import sdnq_quant
    if sdnq_quant.has_quantized_matmul_layers(unet):
        logging.warning("torch.compile: SDNQ quantized matmul layers are not compiled yet; running eager without torch.compile (set SDNQ quantized matmul to disabled to compile eager-dequant SDNQ)")
        return None
    import comfy.model_management

    sage3 = None
    if kernel == "sage3":
        from modules_forge import attention_sage3
        sage3 = attention_sage3.function(unet.load_device)
    sage = kernel in ("sage", "sage3") or comfy.model_management.sage_attention_enabled()
    kwargs = compile_kwargs(cmd_args, bool(sage), family)
    if kwargs is None:
        unet.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, COMPILE_KEY)
        opts = getattr(unet, "model_options", None)
        if isinstance(opts, dict):
            prev_pp = opts.pop(_PP_COMPILE_META_KEY, None)
            if isinstance(prev_pp, CompiledPPStages):
                prev_pp.clear()
            prev_tp = opts.pop(_TP_COMPILE_META_KEY, None)
            if isinstance(prev_tp, CompiledTPRanks):
                prev_tp.clear()
        return None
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
    install_malloc_graph_guard()
    return kwargs, emulate


def apply_pp_stages(unet, cmd_args, family=None):
    """Compile each PipelineStageModule independently in its owning worker thread (bypassing monolithic CompiledApplyModel)."""
    shard_plan = getattr(unet, "shard_plan", None)
    opts = getattr(unet, "model_options", None) or {}
    executor = opts.get("pipeline_parallel_executor")
    if shard_plan is None or executor is None:
        return None

    prepared = _prepare_compile_env(unet, cmd_args, family=family)
    if prepared is None:
        if callable(getattr(executor, "clear_compiled_stages", None)):
            executor.clear_compiled_stages()
        if isinstance(opts, dict):
            opts.pop(_PP_COMPILE_META_KEY, None)
        return None
    kwargs, emulate = prepared

    # Bypass monolithic CompiledApplyModel completely (no monolithic torch.compile or diffusion_model swap).
    if callable(getattr(unet, "remove_wrappers_with_key", None)):
        unet.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, COMPILE_KEY)
    if callable(getattr(executor, "clear_compiled_stages", None)):
        executor.clear_compiled_stages()

    stage_devices = list(getattr(shard_plan, "stage_devices", None) or ())
    for d_k in stage_devices:
        install_comfy_kitchen_empty_tensor_guard(d_k)

    static = kwargs["dynamic"] is False
    cudagraphs = kwargs["backend"] == "cudagraphs" or kwargs["options"].get("triton.cudagraphs", False)
    stages = list(getattr(executor, "stages", None) or ())
    inner_model = getattr(unet, "model", None)
    tracker = CompiledPPStages(
        executor,
        cudagraphs,
        effective_mode(cmd_args),
        settings_key(cmd_args, family),
        static,
        emulate is True,
        stage_count=len(stages),
    )
    tracker._attention_kernel = getattr(unet, "attention_kernel", None)

    pool = opts.get("multigpu_thread_pool") or getattr(executor, "thread_pool", None)
    created_pool = False
    if pool is None and callable(getattr(executor, "start_pool", None)):
        executor.start_pool()
        pool = getattr(executor, "thread_pool", None)
    if pool is None and stage_devices:
        unique_devs = list(dict.fromkeys(stage_devices))
        if len(unique_devs) == len(stage_devices) and all(getattr(d, "type", None) != "cpu" for d in unique_devs):
            import comfy.multigpu
            pool = comfy.multigpu.MultiGPUThreadPool(unique_devs)
            created_pool = True

    def _compile_stage(stage_idx, stage_mod, stage_dev):
        import comfy.model_management

        if getattr(stage_dev, "type", None) != "cpu":
            if getattr(stage_dev, "type", None) != "cuda" or (torch.cuda.is_initialized() and torch.cuda.is_available()):
                comfy.model_management.set_torch_device(stage_dev)
        compiled_stage = torch.compile(stage_mod, **kwargs)
        if not static:
            compiled_stage.register_forward_pre_hook(_pp_stage_dynamic_dims_hook(family), with_kwargs=True)

        def _compiled_stage_runner(*args, **kw):
            topts = None
            if args and isinstance(args[0], dict):
                topts = args[0].get("transformer_options")
            if not isinstance(topts, dict):
                topts = kw.get("transformer_options") or {}
            reason = eager_reason(inner_model, topts)
            if reason != tracker.eager_reason:
                tracker.eager_reason = reason
                if reason is not None:
                    logging.warning("torch.compile (PP stage %d): %s, running eager until that changes", stage_idx, reason)
            if reason is not None:
                if reason not in tracker.eager_reasons:
                    tracker.eager_reasons.append(reason)
                return stage_mod(*args, **kw)
            tracker.compiled_calls += 1
            if cudagraphs:
                torch.compiler.cudagraph_mark_step_begin()
                return _clone_pp_stage_output(compiled_stage(*args, **kw))
            return compiled_stage(*args, **kw)

        _compiled_stage_runner.compiled_module = compiled_stage
        _compiled_stage_runner.stage_idx = stage_idx
        _compiled_stage_runner.stage_device = stage_dev
        _compiled_stage_runner.cudagraphs = cudagraphs
        return _compiled_stage_runner

    try:
        pool_devices = set(getattr(pool, "devices", ()) or ()) if pool is not None else set()
        submitted = []
        direct_results = {}
        for k, stage_mod in enumerate(stages):
            d_k = (
                getattr(stage_mod, "stage_device", None)
                or getattr(stage_mod, "device", None)
                or (stage_devices[k] if k < len(stage_devices) else getattr(unet, "load_device", None))
            )
            if pool is not None and d_k in pool_devices and callable(getattr(pool, "submit", None)):
                pool.submit(d_k, _compile_stage, k, stage_mod, d_k)
                submitted.append(("dev", k, d_k))
            elif pool is not None and callable(getattr(pool, "submit_stage", None)):
                pool.submit_stage(k, _compile_stage, k, stage_mod, d_k)
                submitted.append(("stage", k, d_k))
            else:
                direct_results[k] = _compile_stage(k, stage_mod, d_k)

        for mode_kind, k, d_k in submitted:
            if mode_kind == "dev":
                compiled_fn, err = pool.get_result(d_k)
            else:
                compiled_fn, err = pool.get_result_stage(k)
            if err is not None:
                raise err
            direct_results[k] = compiled_fn

        for k in sorted(direct_results):
            executor.set_compiled_stage(k, direct_results[k])
    finally:
        if created_pool and pool is not None:
            pool.shutdown()

    if isinstance(getattr(unet, "model_options", None), dict):
        unet.model_options[_PP_COMPILE_META_KEY] = tracker
    return tracker


def apply_tp_ranks(unet, cmd_args, family=None):
    """Compile each TP rank shard independently in its owning worker thread."""
    opts = getattr(unet, "model_options", None) or {}
    tp_wrapper = getattr(unet, "tp_wrapper", None) or opts.get("tp_wrapper")
    if tp_wrapper is None:
        dm = getattr(getattr(unet, "model", None), "diffusion_model", None)
        if getattr(dm, "_is_tp_wrapper", False):
            tp_wrapper = dm
    if tp_wrapper is None:
        return None

    prepared = _prepare_compile_env(unet, cmd_args, family=family)
    if prepared is None:
        if callable(getattr(tp_wrapper, "clear_compiled_ranks", None)):
            tp_wrapper.clear_compiled_ranks()
        if isinstance(opts, dict):
            opts.pop(_TP_COMPILE_META_KEY, None)
        return None
    kwargs, emulate = prepared

    # Bypass monolithic CompiledApplyModel completely.
    if callable(getattr(unet, "remove_wrappers_with_key", None)):
        unet.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, COMPILE_KEY)
    if callable(getattr(tp_wrapper, "clear_compiled_ranks", None)):
        tp_wrapper.clear_compiled_ranks()

    tp_group = getattr(tp_wrapper, "tp_group", None)
    supports_cg = bool(getattr(tp_group, "supports_cudagraphs", False))
    config = settings(cmd_args)
    rank_kwargs = dict(kwargs)
    rank_options = dict(kwargs.get("options") or {})
    rank_kwargs["options"] = rank_options

    if not supports_cg:
        if rank_kwargs["backend"] == "cudagraphs":
            logging.warning(
                "torch.compile (TP): cudagraphs backend is not supported for TP comm backend %s; running eager",
                getattr(tp_group, "backend", "unknown"),
            )
            if isinstance(opts, dict):
                opts.pop(_TP_COMPILE_META_KEY, None)
            return None
        if rank_options.get("triton.cudagraphs", False):
            logging.warning(
                "torch.compile (TP): disabling triton.cudagraphs because TP comm backend %s does not support CUDA graphs",
                getattr(tp_group, "backend", "unknown"),
            )
        rank_options["triton.cudagraphs"] = False
    elif not config.cudagraphs:
        # Default triton.cudagraphs=False safely on Linux NCCL unless explicitly requested.
        rank_options["triton.cudagraphs"] = False

    rank_devices = list(getattr(tp_wrapper, "devices", None) or ())
    for d_r in rank_devices:
        install_comfy_kitchen_empty_tensor_guard(d_r)

    static = rank_kwargs["dynamic"] is False
    cudagraphs = rank_kwargs["backend"] == "cudagraphs" or bool(rank_options.get("triton.cudagraphs", False))
    shards = list(getattr(tp_wrapper, "shards", None) or ())
    world_size = len(shards)
    inner_model = getattr(unet, "model", None)
    tracker = CompiledTPRanks(
        tp_wrapper,
        cudagraphs,
        effective_mode(cmd_args),
        settings_key(cmd_args, family),
        static,
        emulate is True,
        world_size=world_size,
    )
    tracker._attention_kernel = getattr(unet, "attention_kernel", None)

    was_started = bool(getattr(tp_wrapper, "is_pool_started", False))
    if not was_started and callable(getattr(tp_wrapper, "start_pool", None)):
        tp_wrapper.start_pool()

    def _compile_rank(rank_idx, rank_mod, rank_dev):
        import comfy.model_management

        if rank_dev is not None and getattr(rank_dev, "type", None) != "cpu":
            if getattr(rank_dev, "type", None) != "cuda" or (torch.cuda.is_initialized() and torch.cuda.is_available()):
                comfy.model_management.set_torch_device(rank_dev)
        install_comfy_kitchen_empty_tensor_guard(rank_dev)
        compiled_rank = torch.compile(rank_mod, **rank_kwargs)
        if not static:
            compiled_rank.register_forward_pre_hook(dynamic_dims_hook(family), with_kwargs=True)

        def _compiled_rank_runner(*args, **kw):
            topts = kw.get("transformer_options")
            if not isinstance(topts, dict):
                topts = {}
            reason = eager_reason(inner_model, topts)
            if rank_idx == 0:
                if reason != tracker.eager_reason:
                    tracker.eager_reason = reason
                    if reason is not None:
                        logging.warning("torch.compile (TP rank %d): %s, running eager until that changes", rank_idx, reason)
                if reason is not None and reason not in tracker.eager_reasons:
                    tracker.eager_reasons.append(reason)
            if reason is not None:
                return rank_mod(*args, **kw)
            if rank_idx == 0:
                tracker.compiled_calls += 1
            if cudagraphs:
                torch.compiler.cudagraph_mark_step_begin()
                return _clone_output(compiled_rank(*args, **kw))
            return compiled_rank(*args, **kw)

        _compiled_rank_runner.compiled_module = compiled_rank
        _compiled_rank_runner.rank = rank_idx
        _compiled_rank_runner.device = rank_dev
        _compiled_rank_runner.cudagraphs = cudagraphs
        return _compiled_rank_runner

    get_rank_mod = getattr(tp_wrapper, "get_rank_module", None)
    submit_rank = getattr(tp_wrapper, "submit_rank", None)
    get_rank_res = getattr(tp_wrapper, "get_rank_result", None)
    compiled_results = {}
    submitted = []
    for r in range(world_size):
        rank_mod = get_rank_mod(r) if callable(get_rank_mod) else shards[r]
        d_r = rank_devices[r] if r < len(rank_devices) else getattr(unet, "load_device", None)
        if callable(submit_rank) and callable(get_rank_res):
            submit_rank(r, _compile_rank, r, rank_mod, d_r)
            submitted.append(r)
        else:
            compiled_results[r] = _compile_rank(r, rank_mod, d_r)

    for r in submitted:
        compiled_fn, err = get_rank_res(r)
        if err is not None:
            raise err
        compiled_results[r] = compiled_fn

    for r in sorted(compiled_results):
        tp_wrapper.set_compiled_rank(r, compiled_results[r])

    if isinstance(getattr(unet, "model_options", None), dict):
        unet.model_options[_TP_COMPILE_META_KEY] = tracker
    return tracker


def apply(unet, cmd_args, family=None):
    opts = getattr(unet, "model_options", None) or {}
    if (
        getattr(unet, "tp_wrapper", None) is not None
        or opts.get("tp_wrapper") is not None
        or getattr(getattr(getattr(unet, "model", None), "diffusion_model", None), "_is_tp_wrapper", False)
    ):
        return apply_tp_ranks(unet, cmd_args, family=family)

    if (
        getattr(unet, "shard_plan", None) is not None
        and opts.get("pipeline_parallel_executor") is not None
    ):
        return apply_pp_stages(unet, cmd_args, family=family)

    prepared = _prepare_compile_env(unet, cmd_args, family=family)
    if prepared is None:
        return
    kwargs, emulate = prepared
    source_model = unet.get_model_object("diffusion_model")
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
    if unet is None:
        return None
    if hasattr(unet, "get_wrappers"):
        found = next((w for w in unet.get_wrappers(WrappersMP.APPLY_MODEL, COMPILE_KEY) if isinstance(w, CompiledApplyModel)), None)
        if found is not None:
            return found
    opts = getattr(unet, "model_options", None)
    if isinstance(opts, dict):
        tp_tracker = opts.get(_TP_COMPILE_META_KEY)
        if isinstance(tp_tracker, CompiledTPRanks):
            return tp_tracker
        pp_tracker = opts.get(_PP_COMPILE_META_KEY)
        if isinstance(pp_tracker, CompiledPPStages):
            return pp_tracker
    return None


def compiled_wrapper(sd_model):
    return patcher_wrapper(getattr(getattr(sd_model, "forge_objects", None), "unet", None))


def _clear_patcher_sharded_compile(patcher) -> bool:
    """Clear compiled PP/TP runners and metadata trackers attached to *patcher*."""
    if patcher is None:
        return False
    cleared = False
    opts = getattr(patcher, "model_options", None)
    if isinstance(opts, dict):
        prev_pp = opts.pop(_PP_COMPILE_META_KEY, None)
        if isinstance(prev_pp, CompiledPPStages):
            prev_pp.clear()
            cleared = True
        prev_tp = opts.pop(_TP_COMPILE_META_KEY, None)
        if isinstance(prev_tp, CompiledTPRanks):
            prev_tp.clear()
            cleared = True
        executor = opts.get("pipeline_parallel_executor")
        if executor is not None and callable(getattr(executor, "clear_compiled_stages", None)):
            if getattr(executor, "compiled_stages", None):
                cleared = True
            executor.clear_compiled_stages()
    tp_wrapper = getattr(patcher, "tp_wrapper", None)
    if tp_wrapper is None and isinstance(opts, dict):
        tp_wrapper = opts.get("tp_wrapper")
    if tp_wrapper is None:
        dm = getattr(getattr(patcher, "model", None), "diffusion_model", None)
        if getattr(dm, "_is_tp_wrapper", False):
            tp_wrapper = dm
    if tp_wrapper is not None and callable(getattr(tp_wrapper, "clear_compiled_ranks", None)):
        if any(r is not None for r in (getattr(tp_wrapper, "compiled_runners", None) or ())):
            cleared = True
        tp_wrapper.clear_compiled_ranks()
    return cleared


def clear_active_sharded_compile(patcher) -> bool:
    """Clear compiled PP/TP runners and trackers on *patcher* and any cached MultiGPU sharded template."""
    cleared = _clear_patcher_sharded_compile(patcher)
    if patcher is None:
        return cleared
    try:
        from modules_forge import multigpu

        state = multigpu._get_active_shard_state(patcher)
        cached = state.get("patcher") if isinstance(state, dict) else None
        if cached is not None and cached is not patcher:
            if _clear_patcher_sharded_compile(cached):
                cleared = True
    except Exception:
        pass
    return cleared


def resolve_attention_kernel(sd_model=None, unet=None, sharded=None):
    """Resolve the active attention kernel from sd_model, base/sharded patchers, parent chain, or explicit Settings."""
    for obj in (sd_model, unet, sharded):
        if obj is not None:
            k = getattr(obj, "attention_kernel", None)
            if k:
                return k
    cur = getattr(unet, "parent", None) if unet is not None else None
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        k = getattr(cur, "attention_kernel", None)
        if k:
            return k
        cur = getattr(cur, "parent", None)
    if sd_model is not None:
        for attr in ("forge_objects_original", "forge_objects_after_applying_lora", "forge_objects"):
            cand = getattr(getattr(sd_model, attr, None), "unet", None)
            if cand is not None:
                k = getattr(cand, "attention_kernel", None)
                if k:
                    return k
    try:
        from modules_forge import attention_kernel

        opt = attention_kernel.option()
        if opt and opt != "Automatic":
            return opt
    except Exception:
        pass
    return None


def _sharded_tracker_intact(tracker, patcher, expected_settings, expected_mode, expected_attn) -> bool:
    """Return True iff *tracker* matches the live PP/TP runtime on *patcher* with all compiled runners populated."""
    if patcher is None:
        return False
    opts = getattr(patcher, "model_options", None) or {}
    if isinstance(tracker, CompiledPPStages):
        executor = opts.get("pipeline_parallel_executor")
        if executor is None or tracker.executor is not executor:
            return False
        if tracker.settings != expected_settings or tracker.mode != expected_mode:
            return False
        if getattr(tracker, "_attention_kernel", expected_attn) != expected_attn:
            return False
        stages = getattr(executor, "stages", None) or ()
        compiled_stages = getattr(executor, "compiled_stages", None) or {}
        return bool(stages) and all(compiled_stages.get(idx) is not None for idx in range(len(stages)))
    if isinstance(tracker, CompiledTPRanks):
        tp_wrapper = getattr(patcher, "tp_wrapper", None) or opts.get("tp_wrapper")
        if tp_wrapper is None:
            dm = getattr(getattr(patcher, "model", None), "diffusion_model", None)
            if getattr(dm, "_is_tp_wrapper", False):
                tp_wrapper = dm
        if tp_wrapper is None or tracker.tp_wrapper is not tp_wrapper:
            return False
        if tracker.settings != expected_settings or tracker.mode != expected_mode:
            return False
        if getattr(tracker, "_attention_kernel", expected_attn) != expected_attn:
            return False
        shards = getattr(tp_wrapper, "shards", None) or ()
        compiled_runners = getattr(tp_wrapper, "compiled_runners", None) or ()
        return bool(shards) and len(compiled_runners) >= len(shards) and all(compiled_runners[r] is not None for r in range(len(shards)))
    return False


def _active_sharded_patcher(unet):
    if unet is None:
        return None, None
    try:
        from modules_forge import multigpu

        state = multigpu._get_active_shard_state(unet)
        if isinstance(state, dict):
            eff_tier = state.get("eff_tier")
            cached = state.get("patcher")
            if eff_tier in ("tier2", "tier3") and cached is not None:
                return eff_tier, cached
    except Exception:
        pass
    return None, None


def _sync_other_patchers(sd_model, unet, target) -> None:
    # a LoRA clone kept from an earlier generation (the LoRA did not change) does not see the base patcher again
    for objects in (getattr(sd_model, "forge_objects_after_applying_lora", None), getattr(sd_model, "forge_objects", None)):
        other = getattr(objects, "unet", None)
        if other is None or other is unet or not hasattr(other, "get_wrappers"):
            continue
        if target is None:
            other.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, COMPILE_KEY)
            _clear_patcher_sharded_compile(other)
            continue
        if patcher_wrapper(other) is target:
            continue
        other.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, COMPILE_KEY)
        if isinstance(target, CompiledTPRanks):
            if isinstance(getattr(other, "model_options", None), dict):
                other.model_options[_TP_COMPILE_META_KEY] = target
                other.model_options.pop(_PP_COMPILE_META_KEY, None)
        elif isinstance(target, CompiledPPStages):
            if isinstance(getattr(other, "model_options", None), dict):
                other.model_options[_PP_COMPILE_META_KEY] = target
                other.model_options.pop(_TP_COMPILE_META_KEY, None)
        else:
            if isinstance(getattr(other, "model_options", None), dict):
                other.model_options.pop(_PP_COMPILE_META_KEY, None)
                other.model_options.pop(_TP_COMPILE_META_KEY, None)
            other.add_wrapper_with_key(WrappersMP.APPLY_MODEL, COMPILE_KEY, target)


def _sync_sharded_tracker_to_active_clones(sd_model, unet, eff_tier: str, tracker) -> None:
    meta_key = _PP_COMPILE_META_KEY if eff_tier == "tier2" else _TP_COMPILE_META_KEY
    other_key = _TP_COMPILE_META_KEY if eff_tier == "tier2" else _PP_COMPILE_META_KEY
    for objects in (getattr(sd_model, "forge_objects_after_applying_lora", None), getattr(sd_model, "forge_objects", None)):
        other = getattr(objects, "unet", None)
        if other is None or other is unet:
            continue
        opts = getattr(other, "model_options", None)
        if not isinstance(opts, dict):
            continue
        if eff_tier == "tier2" and opts.get("pipeline_parallel_executor") is getattr(tracker, "executor", None):
            opts[meta_key] = tracker
            opts.pop(other_key, None)
            if callable(getattr(other, "remove_wrappers_with_key", None)):
                other.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, COMPILE_KEY)
        elif eff_tier == "tier3":
            other_tp = getattr(other, "tp_wrapper", None) or opts.get("tp_wrapper")
            if other_tp is getattr(tracker, "tp_wrapper", None):
                opts[meta_key] = tracker
                opts.pop(other_key, None)
                if callable(getattr(other, "remove_wrappers_with_key", None)):
                    other.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, COMPILE_KEY)


def reconcile(sd_model, cmd_args):
    """Brings the compile wrapper of the base patcher in line with the settings, before the LoRA clone of the generation"""
    unet = getattr(getattr(sd_model, "forge_objects_original", None), "unet", None)
    if unet is None or not hasattr(unet, "get_wrappers"):
        return
    family = getattr(sd_model, "family", None)
    attn_kernel = resolve_attention_kernel(sd_model=sd_model, unet=unet)
    if not wanted(family, cmd_args):
        state = "off"
    elif not capable(unet):
        state = "unsupported"
    else:
        state = (settings_key(cmd_args, family), attn_kernel)
    # each message once per change of state, not per generation
    if getattr(sd_model, "compile_state", None) == state:
        if state == "off":
            clear_active_sharded_compile(unet)
            for objects in (getattr(sd_model, "forge_objects_after_applying_lora", None), getattr(sd_model, "forge_objects", None)):
                other = getattr(objects, "unet", None)
                if other is not None and other is not unet:
                    _clear_patcher_sharded_compile(other)
            return
        if state == "unsupported" or getattr(sd_model, "_compile_declined_state", None) == state:
            return
        expected_settings, expected_attn = state
        expected_mode = effective_mode(cmd_args)
        eff_tier, cached = _active_sharded_patcher(unet)
        if eff_tier in ("tier2", "tier3") and cached is not None:
            meta_key = _PP_COMPILE_META_KEY if eff_tier == "tier2" else _TP_COMPILE_META_KEY
            cached_tracker = (getattr(cached, "model_options", None) or {}).get(meta_key)
            if _sharded_tracker_intact(cached_tracker, cached, expected_settings, expected_mode, expected_attn):
                return
            if expected_attn is not None:
                cached.attention_kernel = expected_attn
            built = apply_pp_stages(cached, cmd_args, family=family) if eff_tier == "tier2" else apply_tp_ranks(cached, cmd_args, family=family)
            if built is not None:
                built._attention_kernel = expected_attn
                _sync_sharded_tracker_to_active_clones(sd_model, unet, eff_tier, built)
            else:
                sd_model._compile_declined_state = state
                clear_active_sharded_compile(unet)
            return
        wrapper = patcher_wrapper(unet)
        wrapper_ok = (
            wrapper is not None
            and wrapper.mode == expected_mode
            and wrapper.settings == expected_settings
            and getattr(wrapper, "_attention_kernel", expected_attn) == expected_attn
            and (
                not isinstance(wrapper, (CompiledPPStages, CompiledTPRanks))
                or _sharded_tracker_intact(wrapper, unet, expected_settings, expected_mode, expected_attn)
            )
        )
        if wrapper_ok:
            return
        if isinstance(wrapper, (CompiledPPStages, CompiledTPRanks)):
            _clear_patcher_sharded_compile(unet)
        if expected_attn is not None and getattr(unet, "attention_kernel", None) is None:
            unet.attention_kernel = expected_attn
        apply(unet, cmd_args, family)
        built = patcher_wrapper(unet)
        if built is not None:
            built._attention_kernel = expected_attn
        else:
            sd_model._compile_declined_state = state
            clear_active_sharded_compile(unet)
        _sync_other_patchers(sd_model, unet, built)
        return
    sd_model._compile_declined_state = None
    sd_model.compile_state = state
    wrapper = patcher_wrapper(unet)
    if state == "off":
        sharded_cleared = clear_active_sharded_compile(unet)
        if wrapper is not None:
            unet.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, COMPILE_KEY)
            if isinstance(wrapper, (CompiledPPStages, CompiledTPRanks)):
                wrapper.clear()
        if wrapper is not None or sharded_cleared:
            print("torch.compile: off in Settings, the model runs eager")
    elif state == "unsupported":
        clear_active_sharded_compile(unet)
        print("torch.compile is on in Settings but this model was loaded without compile support (dynamic VRAM or weights built for eager): reload it to compile")
    else:
        expected_settings, expected_attn = state
        expected_mode = effective_mode(cmd_args)
        needs_compile = (
            wrapper is None
            or wrapper.mode != expected_mode
            or wrapper.settings != expected_settings
            or getattr(wrapper, "_attention_kernel", expected_attn) != expected_attn
            or (
                isinstance(wrapper, (CompiledPPStages, CompiledTPRanks))
                and not _sharded_tracker_intact(wrapper, unet, expected_settings, expected_mode, expected_attn)
            )
        )
        if needs_compile:
            if family is not None and not family.compile_verified:
                print(f'Notice: {family.label or family.name} compiles without a verified compile window, report problems with torch.compile on this family')
            if expected_attn is not None and getattr(unet, "attention_kernel", None) is None:
                unet.attention_kernel = expected_attn
            apply(unet, cmd_args, family)
            built = patcher_wrapper(unet)
            if built is not None:
                built._attention_kernel = expected_attn
            if built is None:
                sd_model._compile_declined_state = state
                clear_active_sharded_compile(unet)
                if wrapper is not None:
                    print("torch.compile: the model runs eager from the next step")
            elif built is not wrapper:
                print(f"torch.compile: {built.mode} from the next step")
    _sync_other_patchers(sd_model, unet, patcher_wrapper(unet))


def _reset_patcher_batch_trackers(patcher, seen: set[int]) -> None:
    if patcher is None:
        return
    wrapper = patcher_wrapper(patcher)
    if wrapper is not None and id(wrapper) not in seen:
        seen.add(id(wrapper))
        wrapper.new_batch()
    opts = getattr(patcher, "model_options", None)
    if isinstance(opts, dict):
        for meta_key in (_TP_COMPILE_META_KEY, _PP_COMPILE_META_KEY):
            tracker = opts.get(meta_key)
            if isinstance(tracker, (CompiledPPStages, CompiledTPRanks)) and id(tracker) not in seen:
                seen.add(id(tracker))
                tracker.new_batch()


def new_batch(sd_model):
    if sd_model is None:
        return
    patchers = []
    seen_patchers: set[int] = set()

    def _add_patcher(p):
        if p is not None and id(p) not in seen_patchers:
            seen_patchers.add(id(p))
            patchers.append(p)

    if (
        hasattr(sd_model, "forge_objects")
        or hasattr(sd_model, "forge_objects_original")
        or hasattr(sd_model, "forge_objects_after_applying_lora")
    ):
        for attr in ("forge_objects", "forge_objects_after_applying_lora", "forge_objects_original"):
            objs = getattr(sd_model, attr, None)
            _add_patcher(getattr(objs, "unet", None))
    else:
        _add_patcher(sd_model)

    seen_wrappers: set[int] = set()
    for p in patchers:
        _reset_patcher_batch_trackers(p, seen_wrappers)
        try:
            from modules_forge import multigpu

            state = multigpu._get_active_shard_state(p)
            cached = state.get("patcher") if isinstance(state, dict) else None
            if cached is not None:
                _reset_patcher_batch_trackers(cached, seen_wrappers)
        except Exception:
            pass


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
    if capable(patcher) or patcher.get_wrappers(WrappersMP.APPLY_MODEL, COMPILE_KEY) or patcher_wrapper(patcher) is not None:
        with torch.inference_mode(False), torch.no_grad():
            yield
    else:
        yield
