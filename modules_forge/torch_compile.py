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
RECOMPILE_LIMIT = 64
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


def eager_reason(model, transformer_options):
    if block_modifiers.active(transformer_options):
        return "block modifiers are set"
    if getattr(model, "model_lowvram", False):
        return "the model is partially loaded (lowvram)"
    patcher = getattr(model, "current_patcher", None)
    if patcher is not None and patcher.weight_wrapper_patches:
        return "weight wrapper patches are set"
    return None


def wanted(family, cmd_args):
    from modules import shared
    return bool(cmd_args.torch_compile and (family.compile_verified or shared.opts.torch_compile_unverified_families))


class CompiledApplyModel:
    def __init__(self, compiled, cudagraphs):
        self.compiled = compiled
        self.cudagraphs = cudagraphs
        self.eager_reason = None

    def __deepcopy__(self, memo):
        return self

    def __call__(self, executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
        reason = eager_reason(executor.class_obj, transformer_options)
        if reason != self.eager_reason:
            self.eager_reason = reason
            if reason is not None:
                logging.warning("torch.compile: %s, running without torch.compile until that changes", reason)
        if reason is not None:
            return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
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

        mode = cmd_args.torch_compile_mode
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


def apply(unet, cmd_args, family=None):
    if unet.is_dynamic():
        logging.warning("torch.compile: the diffusion model is loaded with dynamic VRAM, which torch.compile does not compile, the model runs without torch.compile")
        return
    if cmd_args.attention_split or cmd_args.attention_quad:
        warn_unsupported_attention()
        return
    w4a8 = sorted({m.quant_format for m in unet.model.diffusion_model.modules() if QUANT_ALGOS.get(getattr(m, "quant_format", None), {}).get("comfy_tensor_layout") == "AsymW4A8Int8Layout"})
    if w4a8:
        logging.warning("torch.compile: %s weights cannot be compiled, the model runs without torch.compile", ", ".join(w4a8))
        return
    import comfy.model_management
    from modules_forge import attention_sage

    # reForge registers its sage wrappers only for the SD UNet, a family loaded by roles keeps the attention of the backend
    sage3 = None
    if family is None and cmd_args.use_sage_attention3:
        from modules_forge import attention_sage3
        sage3 = attention_sage3.function(unet.load_device)
    sage = (family is None and cmd_args.use_sage_attention and attention_sage.available()) or sage3 is not None or comfy.model_management.sage_attention_enabled()
    kwargs = compile_kwargs(cmd_args, bool(sage))
    if kwargs is None:
        return
    if sage3 is not None:
        attention_sage3.compile_through_op()
    import torch._dynamo
    from torch._inductor.runtime.cache_dir_utils import default_cache_dir

    if os.environ.get("TORCHINDUCTOR_CACHE_DIR", default_cache_dir()) == default_cache_dir():
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(data_path, "cache", "inductor")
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
    unet.add_wrapper_with_key(WrappersMP.APPLY_MODEL, COMPILE_KEY, CompiledApplyModel(compiled, cudagraphs))


@contextlib.contextmanager
def uniform_grad_mode(patcher):
    if patcher.get_wrappers(WrappersMP.APPLY_MODEL, COMPILE_KEY):
        with torch.inference_mode(False), torch.no_grad():
            yield
    else:
        yield
