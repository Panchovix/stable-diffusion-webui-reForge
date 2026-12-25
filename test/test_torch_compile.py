import contextlib
import importlib
import io
import os
import subprocess
import sys
import tempfile
import types
import warnings
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def family(kind, dimensions, nested=False, compile_verified=False, name=None, emulate=False):
    return types.SimpleNamespace(name=name or f"Test{kind}", label=None, kind=kind, nested=nested, compile_verified=compile_verified,
                                 compile_emulate_precision_casts=emulate, latent={"channels": 16, "dimensions": dimensions, "spatial": 8, "temporal": 4})


def described(name):
    import comfy.supported_models
    from modules_forge import families
    return families.describe(next(cls for cls in comfy.supported_models.models if cls.__name__ == name))


def marked(hook, *shape, soft=True):
    import torch
    x = torch.zeros(shape)
    hook(None, (x,))
    hard = set(getattr(x, "_dynamo_dynamic_indices", set()))
    weak = set(getattr(x, "_dynamo_weak_dynamic_indices", set()))
    if soft:
        return weak if not hard else None
    return hard if not weak else None


def soft_marks(x):
    return set(getattr(x, "_dynamo_weak_dynamic_indices", set())) if not getattr(x, "_dynamo_dynamic_indices", None) else None


def compile_checks():
    from modules_forge import args_parser, torch_compile

    def kwargs(*flags, sage=False):
        cmd_args = args_parser.parser.parse_known_args(list(flags))[0]
        with contextlib.redirect_stdout(io.StringIO()):
            result = torch_compile.compile_kwargs(cmd_args, sage)
        options = {k: v for k, v in result["options"].items() if k != "guard_filter_fn"}
        return result["backend"], result["dynamic"], options

    checks = {}
    for sage in (False, True):
        checks[f"compile_kwargs: max-autotune without --torch-compile-cudagraphs is max-autotune-no-cudagraphs (sage={sage})"] = (
            kwargs("--torch-compile-mode", "max-autotune", sage=sage) == kwargs("--torch-compile-mode", "max-autotune-no-cudagraphs", sage=sage))
    checks["compile_kwargs: max-autotune with --torch-compile-cudagraphs and no sage keeps triton.cudagraphs"] = (
        kwargs("--torch-compile-mode", "max-autotune", "--torch-compile-cudagraphs")[2].get("triton.cudagraphs") is True)
    return checks


def static_checks():
    import torch
    from modules_forge import args_parser, torch_compile

    def run(*flags):
        cmd_args = args_parser.parser.parse_known_args(list(flags))[0]
        diffusion_model = torch.nn.Linear(1, 1)
        unet = types.SimpleNamespace(is_dynamic=lambda: False, model=types.SimpleNamespace(diffusion_model=diffusion_model), load_device="cpu", model_options={},
                                     get_model_object=lambda name: diffusion_model, remove_wrappers_with_key=lambda *a: None, add_wrapper_with_key=lambda *a: None)
        out = io.StringIO()
        with mock.patch.object(torch, "compile") as compile, contextlib.redirect_stdout(out):
            torch_compile.apply(unet, cmd_args, family("image", 2))
        line = next((l for l in out.getvalue().splitlines() if l.startswith("torch.compile: inductor backend, options")), "")
        return compile.call_args.kwargs["dynamic"], compile.return_value.register_forward_pre_hook.call_count, line

    dynamic, hooks, line = run("--torch-compile-static")
    default_dynamic, default_hooks, default_line = run()
    return {
        "static: --torch-compile-static compiles with dynamic=False, registers no dynamic dims hook and logs static shapes":
            dynamic is False and hooks == 0 and line.endswith(", static shapes"),
        "static: without --torch-compile-static apply compiles with dynamic=None and registers the dynamic dims hook":
            default_dynamic is None and default_hooks == 1 and default_line != "" and not default_line.endswith(", static shapes"),
    }


def knob_checks():
    import torch
    from modules import shared
    from modules_forge import args_parser, torch_compile
    from torch._inductor import list_mode_options, list_options

    line = dict(torch_compile_backend="Command line", torch_compile_mode="Command line", torch_compile_cudagraphs="Command line",
                torch_compile_static="Command line", torch_compile_options=[], torch_compile_emulate_precision_casts="Command line")

    def parse(*flags):
        return args_parser.parser.parse_known_args(list(flags))[0]

    def config(*flags, **values):
        with mock.patch.dict(shared.opts.data, dict(line, **values)):
            return torch_compile.settings(parse(*flags))

    def kwargs(*flags, sage=False, fam=None, **values):
        with mock.patch.dict(shared.opts.data, dict(line, **values)), mock.patch("logging.warning") as warning, contextlib.redirect_stdout(io.StringIO()):
            result = torch_compile.compile_kwargs(parse(*flags), sage, fam)
        warnings = [call.args for call in warning.call_args_list]
        if result is None:
            return None, warnings
        return {k: v for k, v in result["options"].items() if k != "guard_filter_fn"}, warnings

    def run(*flags, fam=None, **values):
        diffusion_model = torch.nn.Linear(1, 1)
        added = []
        unet = types.SimpleNamespace(is_dynamic=lambda: False, model=types.SimpleNamespace(diffusion_model=diffusion_model), load_device="cpu", model_options={},
                                     get_model_object=lambda name: diffusion_model, remove_wrappers_with_key=lambda *a: None, add_wrapper_with_key=lambda *a: added.append(a[2]))
        with mock.patch.dict(shared.opts.data, dict(line, **values)), mock.patch.object(torch, "compile") as compile, contextlib.redirect_stdout(io.StringIO()):
            torch_compile.apply(unet, parse(*flags), fam or family("image", 2))
        return compile.call_args.kwargs["dynamic"], compile.return_value.register_forward_pre_hook.call_count, added[0].static

    base = torch_compile.Settings(backend="inductor", mode="default", cudagraphs=False, static=False, options=())
    flags = all(config(*f) == expected for f, expected in [
        ((), base),
        (("--torch-compile-backend", "cudagraphs"), torch_compile.Settings("cudagraphs", "default", False, False, ())),
        (("--torch-compile-mode", "lite"), torch_compile.Settings("inductor", "lite", False, False, ())),
        (("--torch-compile-cudagraphs",), torch_compile.Settings("inductor", "default", True, False, ())),
        (("--torch-compile-static",), torch_compile.Settings("inductor", "default", False, True, ())),
    ]) and all(config("--" + flag.replace("_", "-")).options == (key,) and kwargs("--" + flag.replace("_", "-"))[0].get(key) is True
               for key, flag in torch_compile.FLAG_OPTIONS.items())
    overrides = (config("--torch-compile-backend", "cudagraphs", torch_compile_backend="inductor").backend == "inductor"
                 and config(torch_compile_backend="cudagraphs").backend == "cudagraphs"
                 and config("--torch-compile-mode", "max-autotune", torch_compile_mode="lite").mode == "lite"
                 and config("--torch-compile-cudagraphs", torch_compile_cudagraphs="off").cudagraphs is False and config(torch_compile_cudagraphs="on").cudagraphs is True
                 and config("--torch-compile-static", torch_compile_static="off").static is False and config(torch_compile_static="on").static is True)
    union = config("--torch-compile-epilogue-fusion", "--torch-compile-shape-padding", torch_compile_options=["trace.enabled", "shape_padding"])
    union_options = kwargs("--torch-compile-epilogue-fusion", torch_compile_options=["trace.enabled"])[0]
    # Command line without the flags is Automatic, off without a family
    emulate = {"emulate_precision_casts": False}
    lite = dict(list_mode_options("lite"), **emulate, **{"triton.cudagraphs": False})
    graphs = {mode: (kwargs(torch_compile_mode=mode, torch_compile_cudagraphs="on"), kwargs(torch_compile_mode=mode, torch_compile_cudagraphs="on", sage=True),
                     kwargs("--torch-compile-mode", mode, "--torch-compile-cudagraphs", sage=True)) for mode in ("reduce-overhead", "max-autotune")}
    sage_warning = "torch.compile: CUDA graphs of %s are turned off because %s (triton.cudagraphs=False)"
    unknown_warning = "torch.compile: this torch has no mode %s, compiling with mode default"

    def without_lite(mode=None, dynamic=None):
        if mode is None:
            return {key: value for key, value in list_mode_options().items() if key != "lite"}
        if mode == "lite":
            raise RuntimeError("Unrecognized mode=lite")
        return list_mode_options(mode, dynamic)

    no_lite = []
    for lite_flags, lite_values in (((), {"torch_compile_mode": "lite"}), (("--torch-compile-mode", "lite"), {})):
        with mock.patch("torch._inductor.list_mode_options", without_lite), mock.patch("logging.warning"):
            mode = config(*lite_flags, **lite_values).mode
            # the warning is once per mode
            torch_compile.warn_unknown_mode.cache_clear()
            no_lite.append((mode, kwargs(*lite_flags, **lite_values)))
    torch_compile.warn_unknown_mode.cache_clear()
    modes = list(list_mode_options())
    casts = "--torch-compile-no-emulate-precision-casts"
    emulate_on = "--torch-compile-emulate-precision-casts"
    flux2, anima, plain = described("Flux2"), described("Anima"), family("image", 2)

    def resolved(*flags, **values):
        return [kwargs(*flags, **dict(values, torch_compile_mode=mode))[0].get("emulate_precision_casts") for mode in modes]

    automatic = all(resolved(**values) == [False] * len(modes) and resolved(fam=anima, **values) == [False] * len(modes)
                    and resolved(fam=plain, **values) == [False] * len(modes) and resolved(fam=flux2, **values) == [True] * len(modes)
                    and resolved(fam=family("image", 2, emulate=True), **values) == [True] * len(modes)
                    for values in ({}, {"torch_compile_emulate_precision_casts": "Automatic"}))
    automatic = (automatic and config().emulate_precision_casts is None and config(torch_compile_emulate_precision_casts="Automatic").emulate_precision_casts is None
                 and torch_compile.emulate_for(config(), None) is False and torch_compile.emulate_for(config(), types.SimpleNamespace()) is False
                 and flux2.compile_emulate_precision_casts is True and anima.compile_emulate_precision_casts is False)
    emulate_forced = all(resolved(emulate_on, fam=fam) == [True] * len(modes) for fam in (None, anima, plain)) and config(emulate_on).emulate_precision_casts is True
    emulate_flag = all(resolved(casts, fam=fam) == [False] * len(modes) for fam in (None, plain, flux2)) and config(casts).emulate_precision_casts is False
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            parse(emulate_on, casts)
        exclusive = False
    except SystemExit:
        exclusive = True
    emulate_setting = (config(casts, torch_compile_emulate_precision_casts="on").emulate_precision_casts is True
                       and kwargs(casts, fam=anima, torch_compile_emulate_precision_casts="on")[0].get("emulate_precision_casts") is True
                       and config(emulate_on, torch_compile_emulate_precision_casts="off").emulate_precision_casts is False
                       and kwargs(emulate_on, fam=flux2, torch_compile_emulate_precision_casts="off")[0].get("emulate_precision_casts") is False
                       and config(casts, torch_compile_emulate_precision_casts="Automatic").emulate_precision_casts is None
                       and kwargs(casts, fam=flux2, torch_compile_emulate_precision_casts="Automatic")[0].get("emulate_precision_casts") is True
                       and kwargs(emulate_on, fam=anima, torch_compile_emulate_precision_casts="Automatic")[0].get("emulate_precision_casts") is False
                       and config(casts, torch_compile_emulate_precision_casts="Command line").emulate_precision_casts is False
                       and config(emulate_on, torch_compile_emulate_precision_casts="Command line").emulate_precision_casts is True)

    def key(*flags, fam=None, **values):
        with mock.patch.dict(shared.opts.data, dict(line, **values)):
            return torch_compile.settings_key(parse(*flags), fam)

    emulate_key = (key(fam=flux2) != key(fam=anima) and key(fam=flux2, torch_compile_emulate_precision_casts="Automatic") != key(fam=anima, torch_compile_emulate_precision_casts="Automatic")
                   and key(fam=flux2) == key(fam=described("Flux2")) and key(fam=anima) == key(fam=described("Anima")) == key(fam=plain) == key()
                   and key(fam=flux2) != key(casts, fam=flux2) and key(fam=flux2) != key(fam=flux2, torch_compile_emulate_precision_casts="off")
                   and key(casts, fam=flux2) == key(fam=anima) == key(casts) == key(torch_compile_emulate_precision_casts="off")
                   and key(emulate_on, fam=anima) == key(fam=flux2) == key(torch_compile_emulate_precision_casts="on"))
    backend_key = all(key(*flags, fam=fam, torch_compile_backend="cudagraphs", **values) == key(torch_compile_backend="cudagraphs")
                      for fam in (None, anima, flux2) for flags, values in (((), {}), ((casts,), {}), ((emulate_on,), {}), ((), {"torch_compile_emulate_precision_casts": "off"})))

    def resets(*flags, **values):
        with mock.patch.object(torch_compile, "toolkit_libdevice_off") as off:
            run(*flags, **values)
        return off.call_count

    def libdevice(startup, env):
        # what an emulated compile left (the env var and the Triton knob) after toolkit_libdevice_off
        knobs = types.SimpleNamespace(nvidia=types.SimpleNamespace(libdevice_path="/cuda/libdevice.10.bc"))
        with mock.patch.object(torch_compile, "STARTUP_LIBDEVICE", startup), mock.patch.dict(os.environ), mock.patch.dict(sys.modules, {"triton": types.SimpleNamespace(knobs=knobs)}):
            os.environ.pop("TRITON_LIBDEVICE_PATH", None)
            if env is not None:
                os.environ["TRITON_LIBDEVICE_PATH"] = env
            torch_compile.toolkit_libdevice_off()
            return os.environ.get("TRITON_LIBDEVICE_PATH"), getattr(knobs.nvidia, "libdevice_path", None)

    libdevice_reset = (resets(casts) == 1 and resets(torch_compile_emulate_precision_casts="off") == 1 and resets() == 1 and resets(fam=anima) == 1
                       and resets(fam=flux2) == 0 and resets(casts, fam=flux2) == 1 and resets(emulate_on) == 0
                       and resets(casts, torch_compile_emulate_precision_casts="on") == 0
                       and libdevice(None, "/cuda/libdevice.10.bc") == (None, None)
                       and libdevice("/user/libdevice.10.bc", "/user/libdevice.10.bc") == ("/user/libdevice.10.bc", "/cuda/libdevice.10.bc")
                       and libdevice(None, None) == (None, "/cuda/libdevice.10.bc"))
    bundled = [f[1] for f in warnings.filters if f[0] == "ignore" and f[1] is not None and "bundled libdevice" in f[1].pattern]
    bundled_quiet = len(bundled) == 1 and all(bundled[0].match(message) for message in (
        "CUDA_HOME not set; using Triton's bundled libdevice which may cause minor precision differences in pow operations.",
        "CUDA libdevice not found at /usr/local/cuda/nvvm/libdevice/libdevice.10.bc; using Triton's bundled libdevice which may cause",
        "torch.utils.cpp_extension not available; using Triton's bundled libdevice which may cause")) and not bundled[0].match("an unrelated warning")
    backend_warning = ("torch.compile: the cudagraphs backend is not used with sage attention, the model runs without torch.compile",)
    return {
        "settings: every knob in Command line reproduces the flags, backend, mode, CUDA graphs, static and each inductor option": flags,
        "settings: each knob from Settings wins over its flag, on and off both ways": overrides,
        "settings: the inductor options are the union of the Settings list and the flags, in a fixed order": (
            union.options == ("epilogue_fusion", "shape_padding", "trace.enabled") and union_options.get("epilogue_fusion") is True and union_options.get("trace.enabled") is True),
        "settings: mode lite from Settings or the flag compiles with list_mode_options('lite'), whose keys torch.compile accepts": (
            kwargs(torch_compile_mode="lite")[0] == lite and kwargs("--torch-compile-mode", "lite")[0] == lite and set(list_mode_options("lite")) <= set(list_options())),
        "settings: CUDA graphs on from Settings keeps triton.cudagraphs for reduce-overhead and max-autotune without sage, without a warning": all(
            plain == (
                dict(
                    list_mode_options(mode),
                    **emulate,
                    **{"triton.cudagraphs": True},
                    **({"max_autotune_conv_backends": "ATEN"} if list_mode_options(mode).get("max_autotune") and getattr(torch.version, "cuda", None) and not getattr(torch.version, "hip", None) else {}),
                ),
                [],
            )
            for mode, (plain, _, _) in graphs.items()
        ),
        "settings: CUDA graphs on from Settings with sage turns triton.cudagraphs off as the flag does, the warning names the source": all(
            sage[0].get("triton.cudagraphs") is False and sage[0] == flag[0]
            and sage[1] == [(sage_warning, f"mode {mode} and the torch.compile CUDA graphs setting", "sage attention is active")]
            and flag[1] == [(sage_warning, f"mode {mode} and --torch-compile-cudagraphs", "sage attention is active")]
            for mode, (_, sage, flag) in graphs.items()),
        "settings: CUDA graphs off from Settings with --torch-compile-cudagraphs keeps reduce-overhead off without sage, the warning names the setting": (
            kwargs("--torch-compile-cudagraphs", torch_compile_mode="reduce-overhead", torch_compile_cudagraphs="off")
            == ({**emulate, "triton.cudagraphs": False}, [(sage_warning, "mode reduce-overhead", "torch.compile CUDA graphs is off in Settings")])
            and kwargs(torch_compile_mode="reduce-overhead") == ({**emulate, "triton.cudagraphs": False}, [(sage_warning, "mode reduce-overhead", "--torch-compile-cudagraphs is not set")])),
        "settings: a torch without mode lite compiles with default and a warning, from Settings or the flag": no_lite == [
            ("default", ({**emulate, "triton.cudagraphs": False}, [(unknown_warning, "lite")]))] * 2,
        "settings: the cudagraphs backend from Settings runs eager with sage and the warning, and compiles without sage": (
            kwargs(torch_compile_backend="cudagraphs", sage=True) == (None, [backend_warning]) and kwargs(torch_compile_backend="cudagraphs") == ({}, [])),
        "emulate: Automatic, or Command line without the flags, compiles every mode with emulate_precision_casts only for a family with the hint (Flux.2 Klein), off without a family": automatic,
        "emulate: --torch-compile-emulate-precision-casts compiles every mode with emulate_precision_casts True, also without a family or the hint": emulate_forced,
        "emulate: --torch-compile-no-emulate-precision-casts compiles every mode with emulate_precision_casts False, Flux.2 Klein included": emulate_flag,
        "emulate: the two flags are mutually exclusive": exclusive,
        "emulate: the setting on, off and Automatic wins over the flags, Command line follows them": emulate_setting,
        "emulate: settings_key holds the resolved value, Flux.2 Klein and Anima differ under Automatic, the same family or the same resolved value do not": emulate_key,
        "emulate: torch accepts emulate_precision_casts as an inductor option": "emulate_precision_casts" in list_options() and hasattr(torch._inductor.config, "emulate_precision_casts"),
        "emulate: the cudagraphs backend passes no inductor options": kwargs(torch_compile_backend="cudagraphs")[0] == {},
        "emulate: with the cudagraphs backend emulate_precision_casts does not change settings_key, so it does not rebuild the wrapper": backend_key,
        "emulate: a compile that resolves off undoes the CUDA toolkit libdevice an emulated compile left (env var and Triton knob), a TRITON_LIBDEVICE_PATH of the server stays": libdevice_reset,
        "emulate: torch's warning about Triton's bundled libdevice without a CUDA toolkit is filtered, others are not": bundled_quiet,
        "settings: static shapes from Settings compile with dynamic=False and skip the dynamic dims hook, off wins over the flag": (
            run(torch_compile_static="on") == (False, 0, True) and run("--torch-compile-static", torch_compile_static="off") == (None, 1, False)),
    }


def dims_checks():
    import torch
    from modules_forge import torch_compile

    checks = {}
    sd = torch_compile.dynamic_dims_hook(None)
    checks["dims: the SD path marks height and width of a 4D latent as hard dynamic and nothing else"] = marked(sd, 1, 4, 8, 8, soft=False) == {2, 3} and marked(sd, 1, 4, 2, 8, 8, soft=False) == set()
    image = torch_compile.dynamic_dims_hook(family("image", 2))
    checks["dims: an image family marks height and width of a 4D latent"] = marked(image, 1, 16, 8, 8) == {2, 3}
    for kind in ("video", "av"):
        hook = torch_compile.dynamic_dims_hook(family(kind, 3))
        checks[f"dims: a family of kind {kind} marks frames, height and width of a 5D latent"] = marked(hook, 1, 16, 3, 8, 8) == {2, 3, 4}
    still = torch_compile.dynamic_dims_hook(family("image", 3))
    checks["dims: an image family with a 3D latent format marks height and width of its 5D latent"] = marked(still, 1, 16, 1, 8, 8) == {3, 4}
    nested = torch_compile.dynamic_dims_hook(family("av", 3, nested=True, name="LTXAV"))
    listed = [torch.zeros(1, 128, 3, 8, 8), torch.zeros(1, 8, 12, 16)]
    nested(None, (listed,))
    checks["dims: LTXAV marks frames, height and width of the video latent and the time of the [B, C, T, F] audio latent"] = [soft_marks(x) for x in listed] == [{2, 3, 4}, {2}]
    minimax = torch_compile.dynamic_dims_hook(family("av", 3, nested=True, name="MiniMaxH3"))
    listed = (torch.zeros(1, 24, 3, 8, 8), torch.zeros(1, 32, 2, 20))
    minimax(None, (listed,))
    checks["dims: MiniMax H3 marks frames, height and width of the video latent and the time of the [B, C, 2, T] audio latent"] = [soft_marks(x) for x in listed] == [{2, 3, 4}, {3}]
    listed = [torch.zeros(1, 16, 3, 8, 8), torch.zeros(1, 8, 12, 16), torch.zeros(1, 1, 64)]
    nested_unknown = torch_compile.dynamic_dims_hook(family("av", 3, nested=True))
    nested_unknown(None, (listed,))
    checks["dims: a nested family without a known audio layout marks only the video latent, and a 3D element marks nothing"] = [soft_marks(x) for x in listed] == [{2, 3, 4}, set(), set()]
    checks["dims: a mismatched ndim marks nothing"] = (marked(image, 1, 16, 1, 8, 8) == set() and marked(nested, 1, 16, 3, 8, 8) == set()
                                                         and marked(torch_compile.dynamic_dims_hook(family("video", 3)), 1, 16, 8, 8) == set())
    audio = torch_compile.dynamic_dims_hook(family("audio", 1))
    checks["dims: a family with a 1D latent format marks nothing"] = marked(audio, 1, 8, 64) == set()
    ctx_kw = torch.zeros(1, 32, 64)
    image(None, (torch.zeros(1, 16, 8, 8), torch.zeros(1)), {"context": ctx_kw})
    ctx_pos = torch.zeros(1, 48, 64)
    image(None, (torch.zeros(1, 16, 8, 8), torch.zeros(1), ctx_pos))
    ctx_2d = torch.zeros(1, 64)
    image(None, (torch.zeros(1, 16, 8, 8), torch.zeros(1)), {"context": ctx_2d})
    checks["dims: 3D context tensor has dim 1 soft-marked dynamic via kwarg or positional arg, 2D context is untouched"] = (
        soft_marks(ctx_kw) == {1} and soft_marks(ctx_pos) == {1} and soft_marks(ctx_2d) == set()
    )
    return checks


def specialized_checks():
    import torch
    import torch._dynamo
    from modules_forge import torch_compile

    class FramesInRope(torch.nn.Module):
        def forward(self, x):
            return x * torch.linspace(0, 1, steps=x.shape[2]).view(1, 1, -1, 1, 1)

    torch._dynamo.reset()
    compiled = torch.compile(FramesInRope(), backend="eager", dynamic=None)
    compiled.register_forward_pre_hook(torch_compile.dynamic_dims_hook(family("video", 3)))
    try:
        with torch.no_grad():
            for shape in ((1, 4, 3, 8, 8), (1, 4, 5, 12, 8)):
                compiled(torch.randn(shape))
        ok = True
    except Exception as e:
        print("specialized:", type(e).__name__, str(e)[:300])
        ok = False
    torch._dynamo.reset()
    return {"dims: a model that specializes the frames of a video latent recompiles under compile instead of raising": ok}


def sage_checks():
    import torch
    from modules_forge import args_parser, attention_sage, torch_compile

    def sage_for(fam, *flags, kernel=None, comfy_sage=False):
        # kernel: what forge_loader.apply_attention_override recorded on the model, an override is set for every kernel but the global one
        cmd_args = args_parser.parser.parse_known_args(list(flags))[0]
        diffusion_model = torch.nn.Linear(1, 1)
        transformer_options = {"optimized_attention_override": lambda func, *a, **k: func(*a, **k)} if kernel is not None else {}
        unet = types.SimpleNamespace(is_dynamic=lambda: False, model=types.SimpleNamespace(diffusion_model=diffusion_model), load_device="cpu",
                                     model_options={"transformer_options": transformer_options},
                                     get_model_object=lambda name: diffusion_model, remove_wrappers_with_key=lambda *a: None, add_wrapper_with_key=lambda *a: None)
        if kernel is not None:
            unet.attention_kernel = kernel
        with mock.patch.object(attention_sage, "available", return_value=True), \
                mock.patch("comfy.model_management.sage_attention_enabled", return_value=comfy_sage), \
                mock.patch.object(torch_compile, "compile_kwargs", return_value=None) as kwargs:
            torch_compile.apply(unet, cmd_args, fam)
        return kwargs.call_args.args[1] if kwargs.called else None

    def sage3_for(fam, kernel, *flags):
        from modules_forge import attention_sage3
        with mock.patch.object(attention_sage3, "function", return_value=object()) as function:
            return sage_for(fam, *flags, kernel=kernel), function.called

    return {
        "apply: a family with the sage override set on its model compiles with sage": sage_for(family("image", 2), "--use-sage-attention", kernel="sage") is True,
        "apply: a family with the pytorch override from the Attention kernel setting compiles without sage, so CUDA graphs stay on": sage_for(family("image", 2), kernel="pytorch") is False,
        "apply: a family with the xformers override, also with --use-sage-attention, compiles without sage": sage_for(family("image", 2), "--use-sage-attention", kernel="xformers") is False,
        "apply: a family with --use-sage-attention but no override on its model (PixArt, Hunyuan-DiT, ERNIE) compiles without sage": sage_for(family("image", 2), "--use-sage-attention") is False,
        "apply: a family without --use-sage-attention compiles without sage": sage_for(family("image", 2)) is False,
        "apply: a family with --use-sage-attention3 and the sage 3 override compiles with sage": sage3_for(family("image", 2), "sage3", "--use-sage-attention3") == (True, True),
        "apply: sage 3 chosen by the Attention kernel setting without --use-sage-attention3 compiles with sage through the sage 3 op": sage3_for(family("image", 2), "sage3") == (True, True),
        "apply: --use-sage-attention3 without an override on the model, as when sage 3 does not run on the device, compiles without sage": sage3_for(family("image", 2), None, "--use-sage-attention3") == (False, False),
        "apply: --use-sage-attention3 with the sage override of the setting compiles with sage but not through the sage 3 op": sage3_for(family("image", 2), "sage", "--use-sage-attention3") == (True, False),
        "apply: the SD path with the sage override compiles with sage": sage_for(None, "--use-sage-attention", kernel="sage") is True,
        "apply: the SD path without --use-sage-attention compiles without sage": sage_for(None) is False,
        "apply: a family compiles with sage when the backend attention is sage": sage_for(family("image", 2), comfy_sage=True) is True,
        "apply: a model whose recorded kernel is split or sub_quad runs eager, also when --opt-split-attention or --opt-sub-quad-attention chose it": all(
            sage_for(family("image", 2), flag, kernel=kernel) is None for flag, kernel in (("--opt-split-attention", "split"), ("--opt-sub-quad-attention", "sub_quad"), ("--attention-split", "split"))),
        "apply: --attention-split with the sage or pytorch override of the setting compiles, the diffusion model does not run split attention": (
            sage_for(family("image", 2), "--attention-split", kernel="sage") is True and sage_for(family("image", 2), "--attention-split", kernel="pytorch") is False),
    }


def loader_checks():
    import inspect
    from modules import shared, shared_options
    from modules_forge import forge_loader

    def load(compile_verified, flag=True, setting="Command line"):
        fam = family("image", 2, compile_verified=compile_verified)
        unet = types.SimpleNamespace(model=types.SimpleNamespace(model_config=None, requires_grad_=lambda flag: None), model_options={})
        forge_objects = types.SimpleNamespace(unet=unet, clip=None, vae=None)
        checkpoint = types.SimpleNamespace(calculate_shorthash=lambda: "0", filename="x.safetensors")
        out = io.StringIO()
        with mock.patch.object(forge_loader.args, "torch_compile", flag), mock.patch.dict(shared.opts.data, {"torch_compile": setting}), \
                mock.patch.object(forge_loader.families, "describe", return_value=fam), \
                mock.patch.object(forge_loader.forge_model, "NativeModel", lambda f, o: types.SimpleNamespace()), \
                mock.patch.object(forge_loader, "weights_info", return_value={"text": "bf16"}), \
                mock.patch.object(forge_loader, "native_roles", return_value={}), \
                mock.patch("modules_forge.torch_compile.apply") as apply, contextlib.redirect_stdout(out):
            forge_loader.native_model(types.SimpleNamespace(record=lambda name: None), checkpoint, forge_objects, "Automatic", "cpu")
        return apply, out.getvalue(), unet, fam

    checks = {}
    loads = [load(False), load(True), load(True, flag=False, setting="on"), load(False, flag=True, setting="off")]
    checks["native_model: nothing compiles at load, with or without --torch-compile and the setting, and no unverified notice"] = all(
        apply.call_count == 0 and "compiles without a verified compile window" not in out for apply, out, unet, fam in loads)
    checks["option: torch_compile_unverified_families is gone"] = "torch_compile_unverified_families" not in shared_options.options_templates
    a1111 = inspect.getsource(forge_loader.load_model_for_a1111)
    checks["load_model_for_a1111: the A1111 path does not compile at load, loads for compile when wanted() says so and marks capable only a UNet built for compile"] = (
        "torch_compile.apply" not in inspect.getsource(forge_loader) and "compile_at_load = torch_compile.wanted(None, args)" in a1111
        and "load_checkpoint(sd, metadata, model_options, not should_skip_clip, compile_at_load)" in a1111
        and "torch_compile.mark(unet, compile_at_load and not unet.is_dynamic())" in a1111
        and "args.torch_compile" not in inspect.getsource(forge_loader).replace("args.torch_compile_", ""))
    return checks


def a1111_checks():
    import torch
    from modules_forge import forge_loader

    def load(compile_at_load, checkpoint=True):
        calls = []

        def guess(sd, **kwargs):
            weight = torch.ones(1)
            calls.append(dict(kwargs, keys=set(sd), inference=torch.is_inference(weight)))
            if not checkpoint:
                return ("model", None, "empty vae", None)
            return tuple(name if kwargs.get(f"output_{name}") else None for name in ("model", "clip", "vae", "clipvision"))

        # a refiner or hires checkpoint loads inside the inference mode of the generation
        with mock.patch.object(forge_loader._comfy, "load_state_dict_guess_config", side_effect=guess), torch.inference_mode():
            out = forge_loader.load_checkpoint({"unet": 1, "clip": 2}, {}, {"load_device": "cpu"}, True, compile_at_load)
        return out, calls

    full = ("model", "clip", "vae", "clipvision")
    eager, eager_calls = load(False)
    compiled, compiled_calls = load(True)
    model_call, rest_call = (compiled_calls + [{}, {}])[:2]
    fallback, fallback_calls = load(True, checkpoint=False)
    return {
        "load_checkpoint: with compile off at load the checkpoint loads in one call as before, dynamic and inside the inference mode of the generation":
            eager == full and len(eager_calls) == 1 and not eager_calls[0].get("disable_dynamic", False) and eager_calls[0]["inference"],
        "load_checkpoint: with compile on at load only the UNet loads classic and with ordinary weights, also during a generation":
            compiled == full and len(compiled_calls) == 2 and model_call["disable_dynamic"] is True and not model_call["inference"]
            and model_call["output_model"] and not (model_call["output_vae"] or model_call["output_clip"] or model_call["output_clipvision"])
            and model_call["keys"] == {"unet", "clip"},
        "load_checkpoint: with compile on at load the text encoder and the VAE load as without compile (dynamic, in the inference mode of the generation)":
            not rest_call.get("output_model", True) and not rest_call.get("disable_dynamic", False) and rest_call.get("inference") is True
            and rest_call.get("output_clip") and rest_call.get("output_vae") and rest_call.get("keys") == {"unet", "clip"},
        "load_checkpoint: a file that is not a checkpoint comes back from the model call without loading again":
            fallback == ("model", None, "empty vae", None) and len(fallback_calls) == 1,
    }


def inference_checks():
    import torch
    import torch._dynamo

    def run(built_in_inference):
        torch._dynamo.reset()
        with torch.inference_mode(built_in_inference):
            module = torch.nn.Linear(4, 4)
            module.requires_grad_(False)
        # the patcher moves the weights to the load device inside uniform_grad_mode, sampling runs in inference mode
        with torch.inference_mode(False), torch.no_grad():
            module.to(torch.float64)
        with torch.inference_mode():
            x = torch.randn(2, 3, 4, dtype=torch.float64)
            compiled = torch.compile(module, backend="eager")
            try:
                compiled(x)
                return "ok"
            except RuntimeError as e:
                return str(e)
            finally:
                torch._dynamo.reset()

    return {
        "inference: a model built in inference mode and moved outside it fails under compile with the error of the GPU window":
            run(True) == "Inference tensors do not track version counter.",
        "inference: a model built with ordinary weights and moved outside inference mode runs under compile in inference mode":
            run(False) == "ok",
    }


def flash_fake_checks():
    import importlib.util
    import torch
    import torch._dynamo
    from torch._library.custom_ops import CustomOpDef
    from torch._subclasses.fake_tensor import FakeTensorMode
    import comfy.ldm.modules.attention as comfy_attention
    from modules_forge import attention_kernel

    # same contract as comfy::flash_attn: the real kernel allocates like flash-attn, empty_like(q), the fake contiguous
    @torch.library.custom_op("reforge_test::flash_attn", mutates_args=())
    def stand_in(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, dropout_p: float = 0.0, causal: bool = False, softmax_scale: float = -1.0) -> torch.Tensor:
        ref = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return torch.empty_like(q).copy_(ref.transpose(1, 2))

    @stand_in.register_fake
    def _(q, k, v, dropout_p=0.0, causal=False, softmax_scale=-1.0):
        return q.new_empty(q.shape)

    def attention(q, k, v):
        return stand_in(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)

    q, k, v = (torch.randn(1, 24, 64, 32) for _ in range(3))
    eager = attention(q, k, v)

    def compiled():
        torch._dynamo.reset()
        # a fresh cache per run, the FX graph cache does not key on the fake
        with tempfile.TemporaryDirectory() as cache, mock.patch.dict(os.environ, {"TORCHINDUCTOR_CACHE_DIR": cache}):
            try:
                return torch.compile(attention, backend="inductor")(q, k, v)
            except AssertionError as e:
                return str(e)
            finally:
                torch._dynamo.reset()

    before = compiled()
    fixed = attention_kernel.fix_flash_fake(stand_in)
    after = compiled()

    def fake_strides(op):
        with FakeTensorMode():
            qt = torch.empty(1, 24, 64, 32).transpose(1, 2)
            return op(qt, qt, qt).stride() == qt.stride()

    def fake_contiguous(op):
        with FakeTensorMode():
            qt = torch.empty(1, 64, 32, 24).transpose(2, 3)
            return op(qt, qt, qt).is_contiguous()

    comfy_op = getattr(comfy_attention, "flash_attn_wrapper", None)
    plain = lambda q, k, v, dropout_p=0.0, causal=False, softmax_scale=-1.0: q
    out = io.StringIO()
    with mock.patch.object(comfy_attention, "flash_attn_wrapper", plain), contextlib.redirect_stdout(out):
        spec = importlib.util.spec_from_file_location("attention_kernel_plain", os.path.join(ROOT, "modules_forge", "attention_kernel.py"))
        plain_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(plain_module)
        plain_default = plain_module.fix_flash_fake()

    return {
        "flash fake: a plain function, as comfy defines flash_attn_wrapper when torch has no custom_op, is left alone": attention_kernel.fix_flash_fake(plain) is False,
        "flash fake: with the contiguous fake, inductor asserts on the strides of the output of a transposed q, as on Krea2 and Flux.2 Klein":
            isinstance(before, str) and "stride" in before and "reforge_test.flash_attn" in before,
        "flash fake: with the fake of fix_flash_fake the compiled call returns what eager returns": fixed is True and torch.is_tensor(after) and torch.allclose(after, eager, atol=1e-5),
        "flash fake: a q whose last dim is not unit-stride gets a contiguous output, as flash-attn makes q contiguous first": fixed is True and fake_contiguous(stand_in),
        "flash fake: the fake of comfy::flash_attn keeps the strides of q once attention_kernel is imported": not isinstance(comfy_op, CustomOpDef) or fake_strides(torch.ops.comfy.flash_attn),
        "flash fake: attention_kernel imports without a line when comfy's flash_attn_wrapper is a plain function": plain_default is False and out.getvalue() == "",
    }


def guard_checks():
    import logging
    import torch
    import torch._dynamo
    import comfy.ldm.modules.attention as comfy_attention
    from modules_forge import attention_kernel

    q, k, v = (torch.randn(1, 6, 2 * 64, generator=torch.Generator().manual_seed(i)) for i in range(3))
    expected = comfy_attention.attention_pytorch(q, k, v, 2)
    calls = []

    def failing(*args, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("CompilationError: mslk")

    def fallback(*args, **kwargs):
        fallback_calls.append(kwargs)
        return comfy_attention.attention_pytorch(*args, **kwargs)

    fallback_calls = []
    oom_calls = []

    def out_of_memory(*args, **kwargs):
        oom_calls.append(kwargs)
        raise torch.OutOfMemoryError("CUDA out of memory")

    def run(guarded, compiling=False):
        with mock.patch.object(logging, "error") as error, mock.patch.object(torch.compiler, "is_compiling", return_value=compiling):
            try:
                results = [guarded(q, k, v, 2, skip_output_reshape=False, transformer_options={}) for _ in range(2)]
            except RuntimeError as e:
                results = e
        return results, [c.args for c in error.call_args_list]

    oom_guard = attention_kernel.guarded_attention("xformers", out_of_memory, fallback)
    oom_runs = [run(oom_guard) for _ in range(2)]
    oom_fallback_calls = len(fallback_calls)

    failed, failed_logs = run(attention_kernel.guarded_attention("xformers", failing, fallback))
    failed_calls = list(calls)
    other, other_logs = run(attention_kernel.guarded_attention("xformers", failing, fallback))
    worked, worked_logs = run(attention_kernel.guarded_attention("flash", comfy_attention.attention_pytorch, failing))
    compiling, compiling_logs = run(attention_kernel.guarded_attention("xformers", failing, fallback), compiling=True)
    torch._dynamo.reset()
    traced = torch.compile(attention_kernel.guarded_attention("xformers", comfy_attention.attention_pytorch, failing), backend="eager", fullgraph=True)(q, k, v, 2)
    torch._dynamo.reset()
    return {
        "guarded_attention: a kernel that raises returns the pytorch fallback with the same arguments, logs once and is not retried on the next call": (
            isinstance(failed, list) and all(torch.allclose(x, expected) for x in failed) and len(failed_calls) == 1 and failed_calls[0]["transformer_options"] == {}
            and len(failed_logs) == 1 and failed_logs[0][0] == "Error running %s attention: %s, using pytorch attention instead." and failed_logs[0][1] == "xformers"
            and str(failed_logs[0][2]) == "CompilationError: mslk"),
        "guarded_attention: the guard of another model logs its own kernel error": (
            isinstance(other, list) and all(torch.allclose(x, expected) for x in other) and len(other_logs) == 1 and other_logs[0][1] == "xformers"),
        "guarded_attention: a kernel that works returns its result and logs nothing": (
            isinstance(worked, list) and all(torch.allclose(x, expected) for x in worked) and worked_logs == []),
        "guarded_attention: an out of memory error propagates, logs nothing, skips the fallback and the next call tries the kernel again": (
            all(isinstance(r, torch.OutOfMemoryError) and logs == [] for r, logs in oom_runs) and len(oom_calls) == 2 and oom_fallback_calls == 0),
        "guarded_attention: while compiling the kernel runs without the try, so its error propagates and nothing is logged": (
            isinstance(compiling, RuntimeError) and compiling_logs == []),
        "guarded_attention: the guarded function carries the kernel name and compiles with fullgraph": (
            attention_kernel.guarded_attention("flash", failing, fallback).kernel_name == "flash" and torch.allclose(traced, expected)),
    }


def wanted_checks():
    from modules_forge import torch_compile

    def wanted(flag, compile_verified):
        return torch_compile.wanted(family("image", 2, compile_verified=compile_verified), types.SimpleNamespace(torch_compile=flag))

    return {
        "wanted: no family compiles without --torch-compile": not wanted(False, True) and not wanted(False, False),
        "wanted: a family without a verified compile window compiles": wanted(True, False),
        "wanted: a verified family compiles": wanted(True, True),
    }


def settings_checks():
    import torch
    from comfy.patcher_extension import WrappersMP
    from modules import shared
    from modules_forge import args_parser, torch_compile
    from modules_forge.unet_patcher import UnetPatcher

    def opts(**values):
        return mock.patch.dict(shared.opts.data, values)

    def wanted(setting, flag):
        with opts(torch_compile=setting):
            return torch_compile.wanted(family("image", 2), types.SimpleNamespace(torch_compile=flag))

    def options(setting, *flags):
        cmd_args = args_parser.parser.parse_known_args(list(flags))[0]
        with opts(torch_compile_mode=setting), contextlib.redirect_stdout(io.StringIO()):
            result = torch_compile.compile_kwargs(cmd_args, False)
        return {k: v for k, v in result["options"].items() if k != "guard_filter_fn"}

    def apply(*flags, fam=None, **values):
        cmd_args = args_parser.parser.parse_known_args(list(flags))[0]
        diffusion_model = torch.nn.Linear(1, 1)
        added = []
        unet = types.SimpleNamespace(is_dynamic=lambda: False, model=types.SimpleNamespace(diffusion_model=diffusion_model), load_device="cpu", model_options={},
                                     get_model_object=lambda name: diffusion_model, remove_wrappers_with_key=lambda *a: None, add_wrapper_with_key=lambda *a: added.append(a[2]))
        with opts(**values), mock.patch.object(torch, "compile"), contextlib.redirect_stdout(io.StringIO()):
            torch_compile.apply(unet, cmd_args, fam or family("image", 2))
        return added[0]

    def dynamic(setting, flag=False):
        out = io.StringIO()
        unet = types.SimpleNamespace(is_dynamic=lambda: True)
        with opts(torch_compile=setting), mock.patch.object(torch_compile, "compile_kwargs") as kwargs, contextlib.redirect_stdout(out):
            result = torch_compile.apply(unet, types.SimpleNamespace(torch_compile=flag))
        return result is None and not kwargs.called, out.getvalue()

    def model(wrapper):
        # a real patcher with another wrapper under its own key, cloned as processing does for each batch
        patcher = UnetPatcher(torch.nn.Linear(1, 1), torch.device("cpu"), torch.device("cpu"))
        patcher.add_wrapper_with_key(WrappersMP.APPLY_MODEL, "other", lambda executor, *a, **k: executor(*a, **k))
        if wrapper is not None:
            patcher.add_wrapper_with_key(WrappersMP.APPLY_MODEL, torch_compile.COMPILE_KEY, wrapper)
        return types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=patcher.clone()))

    def infotexts(sd_model, *steps):
        # each step: (eager setting, lowvram model, new batch before the call or not)
        texts = []
        for eager, lowvram, new_batch in steps:
            with opts(torch_compile_eager=eager):
                if new_batch:
                    torch_compile.new_batch(sd_model)
                texts.append(torch_compile.infotext(sd_model))
                if lowvram is not None:
                    executor = mock.Mock(class_obj=types.SimpleNamespace(diffusion_model=None, model_lowvram=lowvram))
                    torch_compile.compiled_wrapper(sd_model)(executor, "x", "t")
                    texts.append(torch_compile.infotext(sd_model))
        return texts

    def onchange(setting, capable, flag=False):
        from modules import initialize_util, sd_models
        from modules_forge import forge_loader
        reloads = []
        out = io.StringIO()
        unet = types.SimpleNamespace(model=types.SimpleNamespace(compile_capable=capable))
        active = types.SimpleNamespace(forge_objects_original=types.SimpleNamespace(unet=unet), sd_checkpoint_info=types.SimpleNamespace(title="a"))
        with opts(torch_compile=setting), mock.patch.object(forge_loader.args, "torch_compile", flag), mock.patch.object(sd_models.model_data, "sd_model", active), \
                mock.patch.object(sd_models, "reload_model_weights", lambda forced_reload=False: reloads.append(forced_reload)), contextlib.redirect_stdout(out):
            initialize_util.reload_model_for_compile_change()
        return reloads, out.getvalue()

    notice = "torch.compile is on in Settings but the server runs with dynamic VRAM: start it with --disable-dynamic-vram (or --torch-compile) to compile"
    kept_on = "torch.compile is on in Settings but the server runs with dynamic VRAM: --enable-dynamic-vram keeps it on, start the server without it to compile"
    on_ok, on_out = dynamic("on")
    reload_line = "Reloading a: it was loaded without compile support, torch.compile is now on\n"
    import inspect
    from modules import initialize_util
    registered = inspect.getsource(initialize_util.configure_opts_onchange)
    line_ok, line_out = dynamic("Command line")
    flag_ok, flag_out = dynamic("on", flag=True)
    wrapper = apply("--torch-compile-mode", "default", torch_compile_mode="max-autotune-no-cudagraphs")
    flag_wrapper = apply("--torch-compile-mode", "max-autotune-no-cudagraphs")
    cudagraphs_wrapper = apply("--torch-compile-backend", "cudagraphs")
    executor = mock.Mock(class_obj=types.SimpleNamespace(diffusion_model=None))
    with opts(torch_compile_eager=True):
        eager_reason = torch_compile.eager_reason(types.SimpleNamespace(), {})
        wrapper(executor, "x", "t")
    with opts(torch_compile_eager=False):
        wrapper(executor, "x", "t")
        no_reason = torch_compile.eager_reason(types.SimpleNamespace(), {})
    compiled = model(apply("--torch-compile-mode", "default"))
    lowvram = "the model is partially loaded (lowvram)"
    # an extension leaves its reason on a clone of the unet, the sampler hands model_options["transformer_options"] to the wrapper
    couple_unet = UnetPatcher(torch.nn.Linear(1, 1), torch.device("cpu"), torch.device("cpu")).clone()
    couple_unet.model_options.setdefault("transformer_options", {})["eager_reason"] = "Forge Couple"
    couple_wrapper = apply("--torch-compile-mode", "default")
    couple_executor = mock.Mock(class_obj=types.SimpleNamespace(diffusion_model=None))
    with opts(torch_compile_eager=False), mock.patch.object(torch_compile.logging, "warning") as couple_warning:
        couple_reason = torch_compile.eager_reason(types.SimpleNamespace(), couple_unet.model_options["transformer_options"])
        couple_wrapper(couple_executor, "x", "t", transformer_options=couple_unet.model_options["transformer_options"])
        couple_wrapper(couple_executor, "x", "t", transformer_options={})
        empty_reason = torch_compile.eager_reason(types.SimpleNamespace(), {"eager_reason": ""})
    # generation 1 eager by the setting, generation 2 compiled after turning it off, generation 3 the reverse
    sequence = infotexts(compiled, (True, False, True), (False, None, False), (False, False, True), (True, None, True), (True, False, False))
    partial = infotexts(compiled, (False, False, True), (False, True, False))
    only_lowvram = infotexts(compiled, (False, True, True))
    import inspect
    from modules import processing
    batch_loop = inspect.getsource(processing.process_images_inner)
    graphs_wrapper = apply(torch_compile_mode="reduce-overhead", torch_compile_cudagraphs="on")
    static_wrapper = apply(torch_compile_mode="max-autotune-no-cudagraphs", torch_compile_static="on")
    both_wrapper = apply("--torch-compile-mode", "max-autotune", "--torch-compile-cudagraphs", "--torch-compile-static")
    backend_wrapper = apply(torch_compile_backend="cudagraphs", torch_compile_static="on")
    suffixed_partial = infotexts(model(apply(torch_compile_mode="max-autotune-no-cudagraphs", torch_compile_static="on")), (False, False, True), (False, True, False))
    flux2, anima = described("Flux2"), described("Anima")
    emulated = [torch_compile.infotext(model(apply(*flags, fam=fam, **values))) for flags, fam, values in (
        ((), flux2, {}), ((), anima, {}), (("--torch-compile-emulate-precision-casts",), None, {}), (("--torch-compile-no-emulate-precision-casts",), flux2, {}),
        ((), anima, {"torch_compile_emulate_precision_casts": "on"}), ((), flux2, {"torch_compile_emulate_precision_casts": "off"}),
        ((), flux2, {"torch_compile_mode": "max-autotune-no-cudagraphs", "torch_compile_static": "on"}), ((), flux2, {"torch_compile_backend": "cudagraphs"}))]
    return {
        "infotext: emulate follows the mode only when emulate_precision_casts resolves on, Automatic on Flux.2 Klein, the flag or the setting on any family": emulated == [
            "default emulate", "default", "default emulate", "default", "default emulate", "default", "max-autotune-no-cudagraphs static emulate", "cudagraphs"],
        "infotext: CUDA graphs and static shapes are appended to the mode, the cudagraphs backend is not named twice": (
            torch_compile.infotext(model(graphs_wrapper)) == "reduce-overhead cudagraphs" and torch_compile.infotext(model(static_wrapper)) == "max-autotune-no-cudagraphs static"
            and torch_compile.infotext(model(both_wrapper)) == "max-autotune cudagraphs static" and torch_compile.infotext(model(backend_wrapper)) == "cudagraphs static"),
        "infotext: a partly eager batch keeps the suffixes of the mode":
            suffixed_partial == ["max-autotune-no-cudagraphs static"] * 3 + [f"max-autotune-no-cudagraphs static, partly eager ({lowvram})"],
        "settings: torch_compile Command line follows --torch-compile": wanted("Command line", True) is True and wanted("Command line", False) is False,
        "settings: torch_compile on compiles with and without --torch-compile": wanted("on", True) is True and wanted("on", False) is True,
        "settings: torch_compile off does not compile with or without --torch-compile": wanted("off", True) is False and wanted("off", False) is False,
        "settings: torch_compile_mode Command line follows --torch-compile-mode":
            options("Command line", "--torch-compile-mode", "max-autotune-no-cudagraphs") == options("max-autotune-no-cudagraphs") != options("Command line"),
        "settings: torch_compile_mode wins over --torch-compile-mode and reduce-overhead keeps CUDA graphs off without --torch-compile-cudagraphs":
            options("reduce-overhead", "--torch-compile-mode", "default") == options("Command line", "--torch-compile-mode", "reduce-overhead")
            and options("reduce-overhead").get("triton.cudagraphs") is False,
        "settings: apply records the mode of the setting, of the flag, or the cudagraphs backend on the wrapper":
            wrapper.mode == "max-autotune-no-cudagraphs" and flag_wrapper.mode == "max-autotune-no-cudagraphs" and cudagraphs_wrapper.mode == "cudagraphs",
        "settings: torch_compile_eager gives the eager reason, off gives none on a plain model":
            eager_reason == "torch_compile_eager is on in Settings" and no_reason is None,
        "eager_reason: a reason an extension leaves in transformer_options runs the call eager with the same warning, an empty one does not":
            couple_reason == "Forge Couple" and empty_reason is None and couple_executor.call_count == 2 and couple_wrapper.compiled_calls == 1
            and couple_wrapper.eager_reasons == ["Forge Couple"] and couple_wrapper.eager_reason is None
            and couple_warning.call_args_list[0].args == ("torch.compile: %s, running without torch.compile until that changes", "Forge Couple"),
        "settings: the compiled wrapper runs eager while torch_compile_eager is on and compiled again when it is off":
            executor.call_count == 2 and wrapper.eager_reason is None and wrapper.compiled_calls == 1 and wrapper.eager_reasons == ["torch_compile_eager is on in Settings"],
        "infotext: a model without the compile wrapper adds nothing, a wrapper under another key does not count":
            torch_compile.infotext(model(None)) is None and torch_compile.infotext(types.SimpleNamespace()) is None and torch_compile.infotext(None) is None,
        "infotext: a compiled model records its mode, also through a clone of its patcher": torch_compile.infotext(model(flag_wrapper)) == "max-autotune-no-cudagraphs",
        "infotext: params.txt, written before the first step, follows the eager setting of this generation, not the state of the previous one": (
            sequence[0] == "eager (torch_compile_eager is on in Settings)" and sequence[3] == "default" and sequence[5] == "eager (torch_compile_eager is on in Settings)"),
        "infotext: after sampling the batch records eager with the reason, or the mode, as the calls ran": (
            sequence[1] == "eager (torch_compile_eager is on in Settings)" and sequence[2] == "eager (torch_compile_eager is on in Settings)"
            and sequence[4] == "default" and sequence[6] == "eager (torch_compile_eager is on in Settings)"),
        "infotext: a batch where only some calls ran eager records the mode and the reason of those calls":
            partial == ["default", "default", "default", f"default, partly eager ({lowvram})"] and only_lowvram == ["default", f"eager ({lowvram})"],
        "processing: each batch starts the compile record of the infotext before params.txt is written":
            batch_loop.index("for n in range(p.n_iter)") < batch_loop.index("torch_compile.new_batch(p.sd_model)") < batch_loop.index("params.txt"),
        "apply: torch_compile on with dynamic VRAM prints the notice naming the setting and does not compile": on_ok and on_out.count(notice) == 1 and kept_on not in on_out,
        "apply: dynamic VRAM with torch_compile Command line does not print the settings notice": line_ok and notice not in line_out and kept_on not in line_out,
        "apply: torch_compile on with --torch-compile still dynamic names --enable-dynamic-vram, not a flag the server has": (
            flag_ok and flag_out.count(kept_on) == 1 and notice not in flag_out),
        "onchange: torch_compile on with a model loaded without compile support reloads it once": onchange("on", False) == ([True], reload_line),
        "onchange: Command line with --torch-compile and a model loaded without compile support reloads it once": onchange("Command line", False, flag=True) == ([True], reload_line),
        "onchange: torch_compile on with a model loaded with compile support does not reload, the next generation compiles it": onchange("on", True) == ([], ""),
        "onchange: torch_compile off or Command line without --torch-compile never reloads": (
            onchange("off", False) == ([], "") and onchange("off", True) == ([], "") and onchange("Command line", False) == ([], "")),
        "onchange: only torch_compile has an onchange, the mode, backend, CUDA graphs, static shapes, options, emulate precision casts and eager never reload": (
            'onchange("torch_compile",' in registered and all(name not in registered for name in (
                "torch_compile_mode", "torch_compile_eager", "torch_compile_backend", "torch_compile_cudagraphs", "torch_compile_static", "torch_compile_options", "torch_compile_emulate_precision_casts"))),
    }


def role_loader_checks():
    import torch
    import comfy.memory_management
    import comfy.sd
    from modules import shared
    from modules_forge import forge_loader, role_loader, torch_compile

    def load(compile_wanted=None, setting="Command line", flag=False, aimdo=False, state_dict=None):
        modes = {}
        fam = types.SimpleNamespace(name="Test", label=None, roles={})
        encoder = types.SimpleNamespace(_load_clip_from_checkpoint=lambda: modes.update(text_encoder=torch.is_inference_mode_enabled()))
        option = types.SimpleNamespace(create_text_encoder=lambda f: encoder)

        def vae(path, f=None):
            modes["vae"] = torch.is_inference_mode_enabled()
            return object()

        def diffusion_model(sd, model_options=None, metadata=None, disable_dynamic=False):
            with torch.inference_mode(torch.is_inference_mode_enabled()):
                weight = torch.ones(1)
            modes["diffusion_model"] = torch.is_inference_mode_enabled()
            modes["weight_inference"] = torch.is_inference(weight)
            modes["disable_dynamic"] = disable_dynamic
            # ComfyUI's dynamic patcher is the core one only while dynamic VRAM runs
            dynamic = aimdo and not disable_dynamic
            return types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=None), is_dynamic=lambda: dynamic)

        compiles = mock.patch.object(torch_compile, "compiles", return_value=compile_wanted) if compile_wanted is not None else contextlib.nullcontext()
        with compiles as wanted, mock.patch.dict(shared.opts.data, {"torch_compile": setting}), mock.patch.object(forge_loader.args, "torch_compile", flag), \
                mock.patch.object(comfy.memory_management, "aimdo_enabled", aimdo), \
                mock.patch.object(role_loader, "model_options", return_value={"load_device": torch.device("cpu")}), \
                mock.patch.object(forge_loader, "check_quant_formats"), mock.patch.object(comfy.sd, "load_diffusion_model_state_dict", side_effect=diffusion_model), \
                mock.patch("modules_forge.gguf.patcher.adopt"), mock.patch("modules_forge.gguf.reader.label", return_value="Q8_0"), \
                mock.patch.object(role_loader, "text_encoder_option", return_value=option), \
                mock.patch.object(role_loader, "vae_file", return_value="vae.safetensors"), \
                mock.patch.object(role_loader, "load_vae", side_effect=vae), contextlib.redirect_stdout(io.StringIO()):
            parts = role_loader.load_roles(types.SimpleNamespace(filename="x.safetensors"), fam, state_dict or {}, {}, "Automatic")
        modes["capable"] = torch_compile.capable(parts["diffusion_model"])
        return modes, wanted is None or wanted.call_args.args == (fam, forge_loader.args, False)

    compiled, compiled_args = load(True)
    eager, eager_args = load(False)
    gguf = {"w": types.SimpleNamespace(tensor_type="Q8_0")}
    ordinary = {"diffusion_model": False, "weight_inference": False, "text_encoder": True, "vae": True, "capable": True}
    inference = {"diffusion_model": True, "weight_inference": True, "text_encoder": True, "vae": True, "capable": False}

    def without(modes, key="disable_dynamic"):
        return {k: v for k, v in modes.items() if k != key}

    on_dynamic, off_dynamic = load(setting="on", aimdo=True)[0], load(setting="off", aimdo=True)[0]
    flag_dynamic, line_dynamic = load(flag=True, aimdo=True)[0], load(aimdo=True)[0]
    return {
        "load_roles: torch_compile on in Settings without --torch-compile builds ordinary weights, off with --torch-compile builds inference weights":
            without(load(setting="on")[0]) == ordinary and without(load(setting="off", flag=True)[0]) == inference
            and without(load(flag=True)[0]) == ordinary and without(load()[0]) == inference,
        "load_roles: with dynamic VRAM, torch_compile on (or --torch-compile) loads the diffusion model classic with ordinary weights, recorded as compile capable":
            on_dynamic == dict(ordinary, disable_dynamic=True) and flag_dynamic == dict(ordinary, disable_dynamic=True),
        "load_roles: with dynamic VRAM and compile off the diffusion model loads dynamic with inference weights, not compile capable":
            off_dynamic == dict(inference, disable_dynamic=False) and line_dynamic == dict(inference, disable_dynamic=False),
        "load_roles: GGUF weights load classic in any case and build ordinary weights only when compile is on":
            load(setting="on", aimdo=True, state_dict=gguf)[0] == dict(ordinary, disable_dynamic=True)
            and load(setting="off", aimdo=True, state_dict=gguf)[0] == dict(inference, disable_dynamic=True),
        "load_roles: a family that compiles builds its diffusion model with ordinary weights, the text encoder and VAE stay in inference mode":
            without(compiled) == ordinary and compiled_args,
        "load_roles: a family that does not compile builds every role in inference mode":
            without(eager) == inference and eager_args,
    }


def reconcile_checks():
    import inspect
    import torch
    from modules import processing, sd_samplers_common, shared
    from modules_forge import args_parser, refiner_stage, sampling_host, torch_compile
    from modules_forge.unet_patcher import UnetPatcher

    cpu = torch.device("cpu")

    def sd_model(capable=True, lora=True, fam=None):
        inner = torch.nn.Module()
        inner.diffusion_model = torch.nn.Linear(1, 1)
        base = UnetPatcher(inner, cpu, cpu)
        torch_compile.mark(base, capable)
        # with a LoRA, extra_networks keeps a clone of the base patcher while the LoRA does not change
        after = types.SimpleNamespace(unet=base.clone() if lora else base)
        return types.SimpleNamespace(forge_objects_original=types.SimpleNamespace(unet=base), forge_objects_after_applying_lora=after,
                                     forge_objects=types.SimpleNamespace(unet=after.unet), family=fam)

    def reconcile(model, setting, mode="Command line", *flags, **values):
        cmd_args = args_parser.parser.parse_known_args(list(flags))[0]
        out = io.StringIO()
        with mock.patch.dict(shared.opts.data, {"torch_compile": setting, "torch_compile_mode": mode, **values}), contextlib.redirect_stdout(out):
            torch_compile.reconcile(model, cmd_args)
        return torch_compile.patcher_wrapper(model.forge_objects_original.unet), out.getvalue()

    def clones(model):
        return torch_compile.patcher_wrapper(model.forge_objects_original.unet.clone()), torch_compile.patcher_wrapper(model.forge_objects_after_applying_lora.unet)

    off_line = "torch.compile: off in Settings, the model runs eager"
    unsupported = "torch.compile is on in Settings but this model was loaded without compile support (dynamic VRAM or weights built for eager): reload it to compile"
    unverified = "Notice: Testimage compiles without a verified compile window, report problems with torch.compile on this family"
    model = sd_model(fam=family("image", 2))
    first, first_out = reconcile(model, "on")
    first_clones = clones(model)
    again, again_out = reconcile(model, "on")
    changed, changed_out = reconcile(model, "on", "max-autotune-no-cudagraphs")
    changed_clones = clones(model)
    off, off_out = reconcile(model, "off")
    off_clones = clones(model)
    off_again, off_again_out = reconcile(model, "off")
    back, back_out = reconcile(model, "on", "max-autotune-no-cudagraphs")

    eager = sd_model(capable=False)
    eager_on, eager_out = reconcile(eager, "on")
    eager_again, eager_again_out = reconcile(eager, "on")
    eager_off, eager_off_out = reconcile(eager, "off")
    eager_back, eager_back_out = reconcile(eager, "on")

    verified, verified_out = reconcile(sd_model(fam=family("image", 2, compile_verified=True)), "on")
    flux2_model, anima_model = sd_model(fam=described("Flux2")), sd_model(fam=described("Anima"))
    flux2_auto, anima_auto = reconcile(flux2_model, "on")[0], reconcile(anima_model, "on")[0]
    flux2_off, flux2_off_out = reconcile(flux2_model, "on", torch_compile_emulate_precision_casts="off")
    anima_off, anima_off_out = reconcile(anima_model, "on", torch_compile_emulate_precision_casts="off")
    flux2_back, anima_back = reconcile(flux2_model, "on", torch_compile_emulate_precision_casts="Automatic")[0], reconcile(anima_model, "on", "Command line", "--torch-compile-emulate-precision-casts")[0]
    flag, flag_out = reconcile(sd_model(lora=False), "Command line", "Command line", "--torch-compile")
    line, line_out = reconcile(sd_model(), "Command line")

    knobs = [((), {"torch_compile_backend": "cudagraphs"}), ((), {"torch_compile_mode": "lite"}), ((), {"torch_compile_cudagraphs": "on"}),
             ((), {"torch_compile_static": "on"}), ((), {"torch_compile_options": ["shape_padding"]}), (("--torch-compile-trace",), {}),
             (("--torch-compile-static",), {}), (("--torch-compile-cudagraphs",), {}), (("--torch-compile-backend", "cudagraphs"), {})]
    knob_model = sd_model()
    built = [reconcile(knob_model, "on")[0]]
    for knob_flags, values in knobs:
        # back to the plain settings after each knob, so each one changes one thing
        built += [reconcile(knob_model, "on", "Command line", *knob_flags, **values)[0], reconcile(knob_model, "on")[0]]
    # base, the five Settings knobs, then --torch-compile-trace and three flags that match a Settings knob
    keys = [built[0].settings] + [wrapper.settings for wrapper in built[1::2]]

    def with_sage(model, **values):
        with mock.patch("comfy.model_management.sage_attention_enabled", return_value=True), mock.patch("logging.warning") as warning:
            wrapper, out = reconcile(model, "on", "Command line", **values)
        return wrapper, out, [call.args for call in warning.call_args_list]

    sage_model = sd_model()
    sage_first = with_sage(sage_model)
    sage_switch = with_sage(sage_model, torch_compile_backend="cudagraphs")
    sage_switch_clones = clones(sage_model)
    sage_again = with_sage(sage_model, torch_compile_backend="cudagraphs")
    sage_back = with_sage(sage_model)

    batch_loop = inspect.getsource(processing.process_images_inner)
    order = ["for n in range(p.n_iter)", "sd_models.reload_model_weights_if_changed()", "torch_compile.reconcile(p.sd_model, args_parser.args)",
             "extra_networks.activate(p, p.extra_network_data)", "p.sd_model.forge_objects = p.sd_model.forge_objects_after_applying_lora.shallow_copy()"]

    def before_lora(source, reload, activate):
        return source.index(reload) < source.index("torch_compile.reconcile(") < source.index(activate)

    hires = inspect.getsource(processing.StableDiffusionProcessingTxt2Img.sample)
    return {
        "reconcile: on with a capable model adds a CompiledApplyModel with the effective mode, a lazy torch.compile of the diffusion model, and says so once": (
            isinstance(first, torch_compile.CompiledApplyModel) and first.mode == "default" and isinstance(first.compiled, torch._dynamo.eval_frame.OptimizedModule)
            and first_out.count("torch.compile: default from the next step") == 1 and first_out.count(unverified) == 1),
        "reconcile: the LoRA clone kept from an earlier generation and a new clone of the base patcher get the same wrapper": first_clones == (first, first),
        "reconcile: the same settings twice do not rebuild the wrapper and print nothing": again is first and again_out == "",
        "reconcile: a new mode replaces the wrapper with a new compiled object and mode, on the clones too": (
            isinstance(changed, torch_compile.CompiledApplyModel) and changed is not first and changed.compiled is not first.compiled
            and changed.mode == "max-autotune-no-cudagraphs" and changed_out.count("torch.compile: max-autotune-no-cudagraphs from the next step") == 1
            and changed_clones == (changed, changed)),
        "reconcile: off removes the wrapper from the base patcher and the LoRA clone and says so once": (
            off is None and off_clones == (None, None) and off_out.count(off_line) == 1 and off_again is None and off_again_out == ""),
        "reconcile: on again after off compiles again from the next step": isinstance(back, torch_compile.CompiledApplyModel) and back is not changed and "from the next step" in back_out,
        "reconcile: on with a model loaded without compile support prints the notice once per state change and adds nothing": (
            eager_on is None and eager_out.count(unsupported) == 1 and eager_again is None and eager_again_out == ""
            and eager_off is None and eager_off_out == "" and eager_back is None and eager_back_out.count(unsupported) == 1),
        "reconcile: a verified family and the SD path compile without the unverified notice":
            verified is not None and "compiles without a verified compile window" not in verified_out,
        "reconcile: emulate rebuilds the wrapper only when its resolved value changes, Flux.2 Klein on under Automatic and Anima off": (
            flux2_auto.emulate is True and anima_auto.emulate is False and flux2_off is not flux2_auto and flux2_off.emulate is False and "from the next step" in flux2_off_out
            and anima_off is anima_auto and anima_off_out == "" and flux2_back is not flux2_off and flux2_back.emulate is True
            and anima_back is not anima_auto and anima_back.emulate is True),
        "reconcile: every knob of the Settings and every flag changes settings_key and rebuilds the wrapper at the next reconcile": (
            all(b is not a and b.settings != a.settings for a, b in zip(built, built[1:])) and len(set(keys[:7])) == 7 and keys[7:] == [keys[4], keys[3], keys[1]]),
        "reconcile: the cudagraphs backend from Settings with sage drops the inductor wrapper from the base patcher and the LoRA clone and says so once": (
            sage_first[0] is not None and sage_first[0].mode == "default"
            and sage_switch[0] is None and sage_switch_clones == (None, None)
            and sage_switch[1].count("torch.compile: the model runs eager from the next step") == 1
            and sage_switch[2] == [("torch.compile: the cudagraphs backend is not used with sage attention, the model runs without torch.compile",)]
            and sage_again[0] is None and sage_again[1] == "" and sage_again[2] == []
            and sage_back[0] is not None and sage_back[0] is not sage_first[0] and "default from the next step" in sage_back[1]),
        "reconcile: Command line follows --torch-compile, nothing compiles without it": flag is not None and line is None and line_out == "",
        "processing: reconcile runs on the base patcher after the model reload and before the LoRA clone of each batch":
            all(batch_loop.index(a) < batch_loop.index(b) for a, b in zip(order, order[1:])),
        "processing: the hires checkpoint and both refiner paths reconcile the model they load before its LoRA": (
            before_lora(hires, "reload_model_weights(info=self.hr_checkpoint_info)", "return self.sample_hr_pass(")
            and before_lora(inspect.getsource(sd_samplers_common.apply_refiner), "reload_model_weights(info=refiner_checkpoint_info)", "refiner_stage.activate(")
            and before_lora(inspect.getsource(sampling_host.sample_processing), "reload_model_weights(info=p.refiner_checkpoint_info)", "refiner_stage.activate(")
            and "extra_networks.activate(p, p.extra_network_data)" in inspect.getsource(refiner_stage.activate)
            and "extra_networks.activate(p, data)" in inspect.getsource(refiner_stage.activate)),
    }


def unload_checks():
    import torch
    import comfy.ops
    from comfy.patcher_extension import WrappersMP
    from comfy.quant_ops import QuantizedTensor
    from modules_forge import torch_compile
    from modules_forge.unet_patcher import UnetPatcher

    cpu = torch.device("cpu")

    def run(compiled, operation, capable=False):
        # the model of a family that compiles is built with ordinary weights and loaded inside uniform_grad_mode
        with torch.inference_mode(False):
            ops = comfy.ops.mixed_precision_ops({}, compute_dtype=torch.float32)
            model = torch.nn.Sequential(*[ops.Linear(64, 64, device="cpu", dtype=torch.float32) for _ in range(4)])
            noise = torch.Generator().manual_seed(0)
            for layer in model:
                layer.load_state_dict({"weight": torch.randint(-127, 128, (64, 64), generator=noise, dtype=torch.int8), "weight_scale": torch.tensor(0.01), "bias": torch.zeros(64),
                                       "comfy_quant": torch.tensor(list(b'{"format": "int8_tensorwise"}'), dtype=torch.uint8)})
        patcher = UnetPatcher(model, cpu, cpu)
        torch_compile.mark(patcher, capable)
        if compiled:
            patcher.add_wrapper_with_key(WrappersMP.APPLY_MODEL, torch_compile.COMPILE_KEY, lambda executor, *args, **kwargs: executor(*args, **kwargs))
        with torch.inference_mode(False), torch.no_grad():
            patcher.load(cpu, full_load=True)
        # the backend frees memory inside the inference mode of the generation
        with torch.inference_mode():
            try:
                operation(patcher)
            except RuntimeError as e:
                return str(e)
        weights = [layer.weight for layer in model]
        return all(isinstance(w, QuantizedTensor) and not w.is_inference() for w in weights)

    operations = {
        "partially_unload": lambda p: p.partially_unload(cpu, p.model_size() // 2),
        "detach": lambda p: p.detach(),
        "unpatch_model": lambda p: p.unpatch_model(cpu),
    }
    error = "Cannot set version_counter for inference tensor"
    checks = {}
    for name, operation in operations.items():
        checks[f"unload: {name} of a compiled patcher with int8 weights inside inference mode keeps ordinary quantized weights"] = run(True, operation) is True
        checks[f"unload: {name} of a patcher that does not compile inside inference mode keeps the error of the backend"] = run(False, operation) == error
        checks[f"unload: {name} of a compile capable patcher whose wrapper is off (torch_compile off) keeps ordinary quantized weights"] = run(False, operation, capable=True) is True
    return checks


def inductor_tuning_checks():
    import torch
    from torch._inductor import config as inductor_config, list_options
    from modules_forge import args_parser, torch_compile

    env_keys = (
        "REFORGE_COMPILE_CONV_BACKENDS",
        "REFORGE_COMPILE_CPP_WRAPPER",
        "REFORGE_COMPILE_REALIZE_READS",
        "REFORGE_COMPILE_GEMM_BACKENDS",
    )

    def opts_for(*flags, env=None, cuda="13.4", hip=None):
        cmd_args = args_parser.parser.parse_known_args(list(flags))[0]
        clean_env = {k: v for k, v in os.environ.items() if k not in env_keys}
        if env:
            clean_env.update(env)
        with mock.patch.dict(os.environ, clean_env, clear=True), \
             mock.patch.object(torch.version, "cuda", cuda), \
             mock.patch.object(torch.version, "hip", hip), \
             mock.patch("logging.warning") as warning, \
             contextlib.redirect_stdout(io.StringIO()):
            result = torch_compile.compile_kwargs(cmd_args, False)
        return {k: v for k, v in result["options"].items() if k != "guard_filter_fn"}, [c.args for c in warning.call_args_list]

    nv_ma, _ = opts_for("--torch-compile-mode", "max-autotune")
    nv_manc, _ = opts_for("--torch-compile-mode", "max-autotune-no-cudagraphs")
    nv_flag, _ = opts_for("--torch-compile-max-autotune")
    nv_def, _ = opts_for("--torch-compile-mode", "default")
    nv_ro, _ = opts_for("--torch-compile-mode", "reduce-overhead")
    hip_ma, _ = opts_for("--torch-compile-mode", "max-autotune", cuda="13.4", hip="6.3")
    cpu_ma, _ = opts_for("--torch-compile-mode", "max-autotune", cuda=None, hip=None)
    conv_ov, _ = opts_for("--torch-compile-mode", "max-autotune", env={"REFORGE_COMPILE_CONV_BACKENDS": "aten,triton"})
    cppw_on, _ = opts_for("--torch-compile-mode", "default", env={"REFORGE_COMPILE_CPP_WRAPPER": "1"})
    cppw_off, _ = opts_for("--torch-compile-mode", "default", env={"REFORGE_COMPILE_CPP_WRAPPER": "0"})
    realize_2, _ = opts_for("--torch-compile-mode", "default", env={"REFORGE_COMPILE_REALIZE_READS": "2"})
    realize_bad, bad_warns = opts_for("--torch-compile-mode", "default", env={"REFORGE_COMPILE_REALIZE_READS": "abc"})
    realize_zero, zero_warns = opts_for("--torch-compile-mode", "default", env={"REFORGE_COMPILE_REALIZE_READS": "0"})
    gemm_aten, _ = opts_for("--torch-compile-mode", "max-autotune", env={"REFORGE_COMPILE_GEMM_BACKENDS": "aten"})
    cg_opts, _ = opts_for(
        "--torch-compile-backend", "cudagraphs",
        env={"REFORGE_COMPILE_CONV_BACKENDS": "ATEN", "REFORGE_COMPILE_CPP_WRAPPER": "1", "REFORGE_COMPILE_REALIZE_READS": "2", "REFORGE_COMPILE_GEMM_BACKENDS": "ATEN"},
    )
    all_keys = {"max_autotune_conv_backends", "max_autotune_gemm_backends", "cpp_wrapper", "realize_reads_threshold"}
    with inductor_config.patch({"max_autotune_conv_backends": "ATEN", "max_autotune_gemm_backends": "ATEN", "cpp_wrapper": True, "realize_reads_threshold": 2}):
        patch_ok = (
            inductor_config.max_autotune_conv_backends == "ATEN"
            and inductor_config.max_autotune_gemm_backends == "ATEN"
            and inductor_config.cpp_wrapper is True
            and inductor_config.realize_reads_threshold == 2
        )

    return {
        "inductor tuning: NVIDIA CUDA autotune modes default max_autotune_conv_backends=ATEN; non-autotune modes stay clean": (
            nv_ma.get("max_autotune_conv_backends") == "ATEN"
            and nv_manc.get("max_autotune_conv_backends") == "ATEN"
            and nv_flag.get("max_autotune_conv_backends") == "ATEN"
            and "max_autotune_conv_backends" not in nv_def
            and "max_autotune_conv_backends" not in nv_ro
        ),
        "inductor tuning: ROCm/HIP and CPU-only builds do not force max_autotune_conv_backends=ATEN; env override wins": (
            "max_autotune_conv_backends" not in hip_ma
            and "max_autotune_conv_backends" not in cpu_ma
            and conv_ov.get("max_autotune_conv_backends") == "ATEN,TRITON"
        ),
        "inductor tuning: A/B env knobs REFORGE_COMPILE_{CPP_WRAPPER,REALIZE_READS,GEMM_BACKENDS} default off, apply when set, and guard invalid ints": (
            "cpp_wrapper" not in nv_def
            and "realize_reads_threshold" not in nv_def
            and "max_autotune_gemm_backends" not in nv_ma
            and cppw_on.get("cpp_wrapper") is True
            and cppw_off.get("cpp_wrapper") is False
            and realize_2.get("realize_reads_threshold") == 2
            and "realize_reads_threshold" not in realize_bad and len(bad_warns) == 1
            and "realize_reads_threshold" not in realize_zero and len(zero_warns) == 1
            and gemm_aten.get("max_autotune_gemm_backends") == "ATEN"
            and cg_opts == {}
        ),
        "inductor tuning: all 4 tuning keys exist in torch._inductor.list_options() and patch cleanly": (
            all_keys <= set(list_options()) and patch_ok
        ),
    }


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--loglevel", "warning"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = {**compile_checks(), **static_checks(), **knob_checks(), **inductor_tuning_checks(), **dims_checks(), **specialized_checks(), **sage_checks(), **loader_checks(), **a1111_checks(), **inference_checks(), **flash_fake_checks(), **guard_checks(), **wanted_checks(), **settings_checks(), **role_loader_checks(), **reconcile_checks(), **unload_checks()}
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_torch_compile():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
