import contextlib
import importlib
import io
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def family(kind, dimensions, nested=False, compile_verified=False, name=None):
    return types.SimpleNamespace(name=name or f"Test{kind}", label=None, kind=kind, nested=nested, compile_verified=compile_verified,
                                 latent={"channels": 16, "dimensions": dimensions, "spatial": 8, "temporal": 4})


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
    from modules import shared_options
    from modules_forge import forge_loader

    def load(compile_verified):
        fam = family("image", 2, compile_verified=compile_verified)
        unet = types.SimpleNamespace(model=types.SimpleNamespace(model_config=None, requires_grad_=lambda flag: None), model_options={})
        forge_objects = types.SimpleNamespace(unet=unet, clip=None, vae=None)
        checkpoint = types.SimpleNamespace(calculate_shorthash=lambda: "0", filename="x.safetensors")
        out = io.StringIO()
        with mock.patch.object(forge_loader.args, "torch_compile", True), \
                mock.patch.object(forge_loader.families, "describe", return_value=fam), \
                mock.patch.object(forge_loader.forge_model, "NativeModel", lambda f, o: types.SimpleNamespace()), \
                mock.patch.object(forge_loader, "weights_info", return_value={"text": "bf16"}), \
                mock.patch.object(forge_loader, "native_roles", return_value={}), \
                mock.patch("modules_forge.torch_compile.apply") as apply, contextlib.redirect_stdout(out):
            forge_loader.native_model(types.SimpleNamespace(record=lambda name: None), checkpoint, forge_objects, "Automatic", "cpu")
        return apply, out.getvalue(), unet, fam

    notice = "Notice: Testimage compiles without a verified compile window, report problems with torch.compile on this family"
    checks = {}
    apply, out, unet, fam = load(False)
    checks["native_model: a family without a verified compile window compiles on load, with the family"] = (
        apply.call_count == 1 and apply.call_args.args[0] is unet and apply.call_args.args[2] is fam)
    checks["native_model: a family without a verified compile window prints the unverified notice once"] = out.count(notice) == 1
    apply, out, unet, fam = load(True)
    checks["native_model: a family with a verified compile window compiles on load without the notice"] = (
        apply.call_count == 1 and apply.call_args.args[2] is fam and "compiles without a verified compile window" not in out)
    checks["option: torch_compile_unverified_families is gone"] = "torch_compile_unverified_families" not in shared_options.options_templates
    return checks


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


def wanted_checks():
    from modules_forge import torch_compile

    def wanted(flag, compile_verified):
        return torch_compile.wanted(family("image", 2, compile_verified=compile_verified), types.SimpleNamespace(torch_compile=flag))

    return {
        "wanted: no family compiles without --torch-compile": not wanted(False, True) and not wanted(False, False),
        "wanted: a family without a verified compile window compiles": wanted(True, False),
        "wanted: a verified family compiles": wanted(True, True),
    }


def role_loader_checks():
    import torch
    from modules_forge import forge_loader, role_loader, torch_compile

    def load(compile_wanted):
        modes = {}
        fam = types.SimpleNamespace(name="Test", label=None, roles={})
        encoder = types.SimpleNamespace(_load_clip_from_checkpoint=lambda: modes.update(text_encoder=torch.is_inference_mode_enabled()))
        option = types.SimpleNamespace(create_text_encoder=lambda f: encoder)

        def vae(path, f=None):
            modes["vae"] = torch.is_inference_mode_enabled()
            return object()

        def diffusion_model(*a):
            with torch.inference_mode(torch.is_inference_mode_enabled()):
                weight = torch.ones(1)
            modes["diffusion_model"] = torch.is_inference_mode_enabled()
            modes["weight_inference"] = torch.is_inference(weight)
            return object()

        with mock.patch.object(torch_compile, "wanted", return_value=compile_wanted) as wanted, \
                mock.patch.object(role_loader, "model_options", return_value={}), \
                mock.patch.object(role_loader, "load_diffusion_model", side_effect=diffusion_model), \
                mock.patch.object(role_loader, "text_encoder_option", return_value=option), \
                mock.patch.object(role_loader, "vae_file", return_value="vae.safetensors"), \
                mock.patch.object(role_loader, "load_vae", side_effect=vae), contextlib.redirect_stdout(io.StringIO()):
            role_loader.load_roles(types.SimpleNamespace(filename="x.safetensors"), fam, {}, {}, "Automatic")
        return modes, wanted.call_args.args == (fam, forge_loader.args)

    compiled, compiled_args = load(True)
    eager, eager_args = load(False)
    return {
        "load_roles: a family that compiles builds its diffusion model with ordinary weights, the text encoder and VAE stay in inference mode":
            compiled == {"diffusion_model": False, "weight_inference": False, "text_encoder": True, "vae": True} and compiled_args,
        "load_roles: a family that does not compile builds every role in inference mode":
            eager == {"diffusion_model": True, "weight_inference": True, "text_encoder": True, "vae": True} and eager_args,
    }


def unload_checks():
    import torch
    import comfy.ops
    from comfy.patcher_extension import WrappersMP
    from comfy.quant_ops import QuantizedTensor
    from modules_forge import torch_compile
    from modules_forge.unet_patcher import UnetPatcher

    cpu = torch.device("cpu")

    def run(compiled, operation):
        # the model of a family that compiles is built with ordinary weights and loaded inside uniform_grad_mode
        with torch.inference_mode(False):
            ops = comfy.ops.mixed_precision_ops({}, compute_dtype=torch.float32)
            model = torch.nn.Sequential(*[ops.Linear(64, 64, device="cpu", dtype=torch.float32) for _ in range(4)])
            noise = torch.Generator().manual_seed(0)
            for layer in model:
                layer.load_state_dict({"weight": torch.randint(-127, 128, (64, 64), generator=noise, dtype=torch.int8), "weight_scale": torch.tensor(0.01), "bias": torch.zeros(64),
                                       "comfy_quant": torch.tensor(list(b'{"format": "int8_tensorwise"}'), dtype=torch.uint8)})
        patcher = UnetPatcher(model, cpu, cpu)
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
    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--loglevel", "warning"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = {**compile_checks(), **static_checks(), **dims_checks(), **specialized_checks(), **sage_checks(), **loader_checks(), **inference_checks(), **wanted_checks(), **role_loader_checks(), **unload_checks()}
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_torch_compile():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
