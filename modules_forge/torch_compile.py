import contextlib
import functools
import inspect
import logging
import os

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
FLAG_OPTIONS = {
    "epilogue_fusion": "torch_compile_epilogue_fusion",
    "max_autotune": "torch_compile_max_autotune",
    "fallback_random": "torch_compile_fallback_random",
    "shape_padding": "torch_compile_shape_padding",
    "triton.cudagraphs": "torch_compile_cudagraphs",
    "trace.enabled": "torch_compile_trace",
    "trace.graph_diagram": "torch_compile_graph_diagram",
}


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

    def mark_dims_dynamic(module, args):
        if not dims or not args:
            return
        if ndim is list:
            if isinstance(args[0], (list, tuple)):
                for x in args[0]:
                    if isinstance(x, torch.Tensor) and x.ndim in dims:
                        mark(x, dims[x.ndim])
        elif isinstance(args[0], torch.Tensor) and args[0].ndim == ndim:
            mark(args[0], dims)

    return mark_dims_dynamic


def option():
    from modules import shared
    return getattr(shared.opts, "torch_compile", "Command line")


def mode_option():
    from modules import shared
    return getattr(shared.opts, "torch_compile_mode", "Command line")


def eager_option():
    from modules import shared
    return bool(getattr(shared.opts, "torch_compile_eager", False))


def eager_reason(model, transformer_options):
    if eager_option():
        return EAGER_SETTING
    if block_modifiers.active(transformer_options):
        return "block modifiers are set"
    if getattr(model, "model_lowvram", False):
        return "the model is partially loaded (lowvram)"
    patcher = getattr(model, "current_patcher", None)
    if patcher is not None and patcher.weight_wrapper_patches:
        return "weight wrapper patches are set"
    return None


def wanted(family, cmd_args):
    selected = option()
    if selected in ("on", "off"):
        return selected == "on"
    return bool(cmd_args.torch_compile)


def compile_mode(cmd_args):
    selected = mode_option()
    return cmd_args.torch_compile_mode if selected == "Command line" else selected


def effective_mode(cmd_args):
    return compile_mode(cmd_args) if cmd_args.torch_compile_backend == "inductor" else cmd_args.torch_compile_backend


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


def settings_key(cmd_args):
    # what compile_kwargs reads from the settings and the flags, the rest of the kwargs is fixed for a loaded model
    return (cmd_args.torch_compile_backend, compile_mode(cmd_args), cmd_args.torch_compile_static, cmd_args.torch_compile_cudagraphs,
            tuple(bool(getattr(cmd_args, flag)) for flag in FLAG_OPTIONS.values()))


class CompiledApplyModel:
    def __init__(self, compiled, cudagraphs, mode=None, settings=None):
        self.compiled = compiled
        self.cudagraphs = cudagraphs
        self.mode = mode
        self.settings = settings
        self.eager_reason = None
        self.new_batch()

    def new_batch(self):
        # the calls of the current batch, for the infotext
        self.compiled_calls = 0
        self.eager_reasons = []

    def __deepcopy__(self, memo):
        return self

    def __call__(self, executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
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
        original = comfy.utils.set_attr(executor.class_obj, "diffusion_model", self.compiled)
        try:
            if self.cudagraphs:
                torch.compiler.cudagraph_mark_step_begin()
                return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs).clone()
            return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
        finally:
            comfy.utils.set_attr(executor.class_obj, "diffusion_model", original)


def compile_kwargs(cmd_args, sage):
    backend = cmd_args.torch_compile_backend
    if backend == "cudagraphs":
        if sage:
            logging.warning("torch.compile: the cudagraphs backend is not used with sage attention, the model runs without torch.compile")
            return None
        options = {}
    else:
        from torch._inductor import list_mode_options

        mode = compile_mode(cmd_args)
        options = dict(list_mode_options(mode))
        options.update({key: True for key, flag in FLAG_OPTIONS.items() if getattr(cmd_args, flag)})
        if sage or not cmd_args.torch_compile_cudagraphs:
            if options.get("triton.cudagraphs"):
                sources = ([f"mode {mode}"] if list_mode_options(mode).get("triton.cudagraphs") else []) + (["--torch-compile-cudagraphs"] if cmd_args.torch_compile_cudagraphs else [])
                reason = "sage attention is active" if sage else "--torch-compile-cudagraphs is not set"
                logging.warning("torch.compile: CUDA graphs of %s are turned off because %s (triton.cudagraphs=False)", " and ".join(sources), reason)
            options["triton.cudagraphs"] = False
    static = cmd_args.torch_compile_static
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


def apply(unet, cmd_args, family=None):
    if unet.is_dynamic():
        logging.warning("torch.compile: the diffusion model is loaded with dynamic VRAM, which torch.compile does not compile, the model runs without torch.compile")
        if option() == "on":
            dynamic_notice(cmd_args)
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
    import comfy.model_management

    # sage counts only when that kernel is sage, or the backend attention is sage
    sage3 = None
    if kernel == "sage3":
        from modules_forge import attention_sage3
        sage3 = attention_sage3.function(unet.load_device)
    sage = kernel in ("sage", "sage3") or comfy.model_management.sage_attention_enabled()
    kwargs = compile_kwargs(cmd_args, bool(sage))
    if kwargs is None:
        return
    if sage3 is not None:
        attention_sage3.compile_through_op()
    import torch._dynamo
    from torch._inductor.runtime.cache_dir_utils import default_cache_dir

    if os.environ.get("TORCHINDUCTOR_CACHE_DIR", default_cache_dir()) == default_cache_dir():
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(data_path, "cache", INDUCTOR_CACHE)
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = RECOMPILE_LIMIT
        torch._dynamo.config.accumulated_recompile_limit = 512
    else:
        torch._dynamo.config.cache_size_limit = RECOMPILE_LIMIT
    compiled = torch.compile(unet.get_model_object("diffusion_model"), **kwargs)
    if not cmd_args.torch_compile_static:
        compiled.register_forward_pre_hook(dynamic_dims_hook(family))
    unet.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, COMPILE_KEY)
    cudagraphs = kwargs["backend"] == "cudagraphs" or kwargs["options"].get("triton.cudagraphs", False)
    unet.add_wrapper_with_key(WrappersMP.APPLY_MODEL, COMPILE_KEY, CompiledApplyModel(compiled, cudagraphs, effective_mode(cmd_args), settings_key(cmd_args)))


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
    if not wanted(family, cmd_args):
        state = "off"
    elif not capable(unet):
        state = "unsupported"
    else:
        state = settings_key(cmd_args)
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
    elif wrapper is None or wrapper.mode != effective_mode(cmd_args) or wrapper.settings != state:
        if family is not None and not family.compile_verified:
            print(f'Notice: {family.label or family.name} compiles without a verified compile window, report problems with torch.compile on this family')
        apply(unet, cmd_args, family)
        built = patcher_wrapper(unet)
        if built is not None and built is not wrapper:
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
    if wrapper.compiled_calls == 0 and not wrapper.eager_reasons:
        # before the first step of the batch (params.txt) only the setting is known
        return f"eager ({EAGER_SETTING})" if eager_option() else wrapper.mode
    if not wrapper.eager_reasons:
        return wrapper.mode
    reasons = ", ".join(wrapper.eager_reasons)
    return f"eager ({reasons})" if wrapper.compiled_calls == 0 else f"{wrapper.mode}, partly eager ({reasons})"


@contextlib.contextmanager
def uniform_grad_mode(patcher):
    # a model that can be compiled keeps its weights ordinary also while the wrapper is off, so it can turn on without a reload
    if capable(patcher) or patcher.get_wrappers(WrappersMP.APPLY_MODEL, COMPILE_KEY):
        with torch.inference_mode(False), torch.no_grad():
            yield
    else:
        yield
