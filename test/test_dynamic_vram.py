import contextlib
import importlib
import io
import logging
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COPIES_CONTROL_LIB = ("comfy.memory_management", "comfy.model_management", "comfy_aimdo.model_vbar", "comfy_aimdo.host_buffer", "comfy_aimdo.vram_buffer", "comfy_aimdo.model_mmap")
OPT_OUT = ["--disable-dynamic-vram", "--disable-nvml-pressure", "--disable-async-offload", "--disable-pinned-memory"]
BEFORE_DYNAMIC_VRAM = [["--disable-xformers"], ["--disable-async-offload"], ["--disable-pinned-memory"], ["--disable-dynamic-vram"], ["--disable-nvml-pressure"]]


@contextlib.contextmanager
def warnings_logged():
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logging.getLogger().addHandler(handler)
    try:
        yield records
    finally:
        logging.getLogger().removeHandler(handler)


def run_checks(seen_at_init):
    import torch
    import comfy.cli_args
    import comfy.memory_management
    import comfy.model_patcher
    import comfy_aimdo.control
    import comfy_aimdo.host_buffer
    from modules import sd_models_xl, sd_vae
    from modules_forge import args_parser, bootstrap, torch_compile, unet_patcher

    checks = {}

    def translate(*flags, cpu=False):
        with warnings_logged() as records:
            argv = bootstrap.translate(args_parser.parser.parse_args(list(flags)), cpu)
        return argv, [r.getMessage() for r in records if r.levelno == logging.WARNING]

    default, notes = translate()
    checks["translate: by default no flag turns off dynamic VRAM, NVML pressure, async offload or pinned memory, as ComfyUI on Nvidia"] = default == [["--disable-xformers"]] and notes == []
    checks["translate: the four opt-out flags give the backend argv reForge passed before dynamic VRAM"] = translate(*OPT_OUT) == (BEFORE_DYNAMIC_VRAM, [])
    single = {flag: [flag] for flag in ("--disable-dynamic-vram", "--enable-dynamic-vram", "--fast-disk", "--disable-fast-disk", "--disable-comfy-compiler",
                                        "--disable-async-offload", "--disable-pinned-memory", "--disable-nvml-pressure")}
    checks["translate: each dynamic VRAM and memory flag reaches the backend as the same comfy flag"] = all(translate(flag)[0] == [["--disable-xformers"], out] for flag, out in single.items())
    checks["translate: --vram-headroom passes its GB and --async-offload is the explicit --async-offload 2"] = (
        translate("--vram-headroom", "1.5")[0] == [["--disable-xformers"], ["--vram-headroom", "1.5"]]
        and translate("--async-offload")[0] == [["--disable-xformers"], ["--async-offload", "2"]])
    known = comfy.cli_args.parser._option_string_actions
    checks["translate: comfy/cli_args.py knows every flag the translation can pass"] = all(flag in known for flag in list(single) + ["--vram-headroom", "--async-offload"])
    argv, notes = translate("--pin-shared-memory")
    checks["translate: --pin-shared-memory passes nothing and warns once that pinned memory is the default"] = argv == default and len(notes) == 1 and "--pin-shared-memory has no effect" in notes[0]
    lowvram = [translate(flag) for flag in ("--lowvram", "--medvram", "--medvram-sdxl")]
    checks["translate: the A1111 --lowvram, --medvram and --medvram-sdxl pass nothing and warn with the ignored notice and the dynamic VRAM hint"] = all(
        argv == default and len(notes) == 1 and "has no effect on the reforge_comfy backend and is ignored" in notes[0]
        and "when dynamic VRAM is on it already offloads what does not fit in VRAM, without it use --always-low-vram" in notes[0]
        for argv, notes in lowvram)
    attention = {"--opt-sdp-attention": "--use-pytorch-cross-attention", "--opt-sdp-no-mem-attention": "--use-pytorch-cross-attention",
                 "--opt-split-attention": "--use-split-cross-attention", "--opt-split-attention-v1": "--use-split-cross-attention",
                 "--opt-split-attention-invokeai": "--use-split-cross-attention", "--opt-sub-quad-attention": "--use-quad-cross-attention"}
    checks["translate: each A1111 attention flag reaches the backend as its comfy attention flag, without a notice"] = all(
        translate(flag) == ([[out], ["--disable-xformers"]], []) for flag, out in attention.items()) and all(out in known for out in attention.values())
    checks["translate: two A1111 flags and the reForge flag that all want pytorch attention pass --use-pytorch-cross-attention once, without a notice"] = (
        translate("--opt-sdp-attention", "--opt-sdp-no-mem-attention", "--attention-pytorch") == ([["--use-pytorch-cross-attention"], ["--disable-xformers"]], []))
    comfy_attention = {"--use-split-cross-attention", "--use-quad-cross-attention", "--use-pytorch-cross-attention", "--use-flash-attention"}
    def comfy_accepts(argv):
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                comfy.cli_args.parser.parse_args([x for flag in argv for x in flag])
            return True
        except SystemExit:
            return False

    combos = {("--opt-sdp-attention", "--opt-split-attention"): ("--use-split-cross-attention", ["--opt-sdp-attention"], "--opt-split-attention"),
              ("--opt-sub-quad-attention", "--opt-sdp-attention"): ("--use-pytorch-cross-attention", ["--opt-sub-quad-attention"], "--opt-sdp-attention"),
              ("--opt-sdp-no-mem-attention", "--use-flash-attention"): ("--use-flash-attention", ["--opt-sdp-no-mem-attention"], "--use-flash-attention"),
              ("--opt-split-attention", "--attention-pytorch"): ("--use-pytorch-cross-attention", ["--opt-split-attention"], "--attention-pytorch"),
              ("--attention-split", "--opt-sub-quad-attention", "--opt-split-attention-v1"): ("--use-split-cross-attention", ["--opt-sub-quad-attention"], "--attention-split")}
    results = {flags: translate(*flags) for flags in combos}
    checks["translate: A1111 attention flags that want different backend attention pass one flag in the A1111 order, a reForge attention flag wins, the rest warn as ignored and ComfyUI parses the result"] = all(
        [flag for flag in argv if flag[0] in comfy_attention] == [[out]] and comfy_accepts(argv)
        and notes == [f"{name} is ignored, {winner} already chooses the attention" for name in dropped]
        for flags, (out, dropped, winner) in combos.items() for argv, notes in [results[flags]])
    xformers = translate("--xformers", "--opt-sdp-attention", "--opt-split-attention")
    checks["translate: with --xformers the A1111 attention flags pass nothing and warn that --xformers chooses the attention, as A1111 preferred xformers"] = xformers == (
        [], ["--opt-split-attention is ignored, --xformers already chooses the attention", "--opt-sdp-attention is ignored, --xformers already chooses the attention"])
    ignored = [translate(*flag) for flag in (["--disable-opt-split-attention"], ["--sub-quad-q-chunk-size", "512"], ["--sub-quad-kv-chunk-size", "256"], ["--sub-quad-chunk-threshold", "80"])]
    checks["translate: --disable-opt-split-attention and the --sub-quad-* sizes pass nothing and warn once with the ignored notice and their hint"] = all(
        argv == default and len(notes) == 1 and "has no effect on the reforge_comfy backend and is ignored" in notes[0] for argv, notes in ignored) and (
        "the default attention is already pytorch attention" in ignored[0][1][0] and all("sizes the sub-quadratic attention chunks itself" in notes[0] for _, notes in ignored[1:]))
    checks["translate: the default --sub-quad-q-chunk-size 1024 gives no notice"] = translate("--sub-quad-q-chunk-size", "1024") == (default, [])
    checks["translate: on CPU --enable-dynamic-vram is dropped like the VRAM modes"] = translate("--enable-dynamic-vram", cpu=True)[0] == [["--cpu"], ["--disable-xformers"]]
    compiled, notes = translate("--torch-compile")
    checks["translate: --torch-compile disables dynamic VRAM with a warning, not with --enable-dynamic-vram, nor when it is already off: --disable-dynamic-vram, --always-gpu, --always-high-vram, --always-no-vram or CPU"] = (
        compiled == [["--disable-xformers"], ["--disable-dynamic-vram"]] and len(notes) == 1
        and translate("--torch-compile", "--enable-dynamic-vram")[0] == [["--disable-xformers"], ["--enable-dynamic-vram"]]
        and translate("--torch-compile", "--disable-dynamic-vram") == ([["--disable-xformers"], ["--disable-dynamic-vram"]], [])
        and translate("--torch-compile", "--always-gpu") == ([["--gpu-only"], ["--disable-xformers"]], [])
        and translate("--torch-compile", "--always-high-vram") == ([["--highvram"], ["--disable-xformers"]], [])
        and translate("--torch-compile", "--always-no-vram") == ([["--novram"], ["--disable-xformers"]], [])
        and translate("--torch-compile", cpu=True) == ([["--cpu"], ["--disable-xformers"]], []))

    with mock.patch.dict(os.environ, {"SD_WEBUI_LOG_LEVEL": "debug"}):
        from_env = bootstrap.console_log_level(types.SimpleNamespace(loglevel=None))
        from_arg = bootstrap.console_log_level(types.SimpleNamespace(loglevel="error"))
    with mock.patch.dict(os.environ, {"SD_WEBUI_LOG_LEVEL": ""}):
        default_level = bootstrap.console_log_level(types.SimpleNamespace())
        warn = bootstrap.console_log_level(types.SimpleNamespace(loglevel="warn"))
    checks["log level of aimdo: --loglevel, then SD_WEBUI_LOG_LEVEL, INFO by default, WARN read as WARNING"] = (from_env, from_arg, default_level, warn) == ("DEBUG", "ERROR", "INFO", "WARNING")

    checks["control.init runs before comfy.memory_management, comfy.model_management and the comfy_aimdo modules that copy control.lib are imported"] = seen_at_init.get("imported") == []
    checks["startup line: pinned memory False on CPU, where comfy pins nothing"] = "streams 0, pinned memory False, dynamic vram False" in seen_at_init["startup"]
    checks["started without launch.py, as webui.py run directly: the A1111 --medvram warns and --loglevel sets the aimdo log level"] = (
        not seen_at_init["cmd_args imported before"] and seen_at_init["log level"] == "WARNING"
        and sum("--medvram has no effect on the reforge_comfy backend" in note for note in seen_at_init["notes"]) == 1)

    def comfy_args(**kw):
        base = dict(enable_dynamic_vram=False, disable_dynamic_vram=False, highvram=False, gpu_only=False, novram=False, cpu=False,
                    vram_headroom=0, reserve_vram=None, disable_nvml_pressure=False)
        return types.SimpleNamespace(**dict(base, **kw))

    def init(args):
        calls = []
        with mock.patch.object(comfy.cli_args, "args", args), mock.patch.object(comfy_aimdo.control, "init", lambda **kw: calls.append(kw)):
            bootstrap.init_aimdo(args)
        return calls

    checks["init_aimdo: control.init as main.py of the pin, the --reserve-vram GB as simple_vram_headroom in bytes and NVML pressure unless disabled, not with dynamic VRAM off or on CPU"] = (
        init(comfy_args()) == [{"simple_vram_headroom": None, "nvml_pressure": True}]
        and init(comfy_args(reserve_vram=2.5, disable_nvml_pressure=True)) == [{"simple_vram_headroom": int(2.5 * 1024 ** 3), "nvml_pressure": False}]
        and init(comfy_args(disable_dynamic_vram=True)) == [] and init(comfy_args(cpu=True)) == [] and init(comfy_args(highvram=True)) == [])

    def gpu(nvidia=True, amd=False, rocm=(0, 0), torch_version=(2, 15), devices=(0,)):
        return types.SimpleNamespace(is_nvidia=lambda: nvidia, is_amd=lambda: amd, rocm_version=rocm, torch_version_numeric=torch_version,
                                     get_all_torch_devices=lambda: [types.SimpleNamespace(index=i) for i in devices])

    def enable(args, model_management, level="INFO", initialized=True, legacy=False):
        calls = []

        def init_devices(ids):
            ids = list(ids)
            if legacy and any(isinstance(x, tuple) for x in ids):
                raise TypeError("legacy protocol")
            calls.append(("init_devices", ids))
            return initialized

        logs = {f"set_log_{name}": (lambda name=name: calls.append(name)) for name in ("debug", "info", "warning", "error", "critical")}
        with contextlib.ExitStack() as stack, warnings_logged() as records:
            stack.enter_context(mock.patch.object(comfy.cli_args, "args", args))
            stack.enter_context(mock.patch.object(comfy_aimdo.control, "init_devices", init_devices))
            for name, function in logs.items():
                stack.enter_context(mock.patch.object(comfy_aimdo.control, name, function))
            stack.enter_context(mock.patch.object(comfy.model_patcher, "CoreModelPatcher", comfy.model_patcher.ModelPatcher))
            stack.enter_context(mock.patch.object(comfy.memory_management, "aimdo_enabled", False))
            enabled = bootstrap.enable_dynamic_vram(args, model_management, level)
            state = (comfy.model_patcher.CoreModelPatcher is comfy.model_patcher.ModelPatcherDynamic, comfy.memory_management.aimdo_enabled)
        return enabled, state, calls, [r.getMessage() for r in records if r.levelno == logging.WARNING]

    on = (True, (True, True))
    off = (False, (False, False))
    result = enable(comfy_args(), gpu(devices=(0, 1)))
    checks["enable_dynamic_vram on Nvidia by default: init_devices on every device with its headroom, aimdo log at INFO, CoreModelPatcher is ModelPatcherDynamic and aimdo_enabled"] = (
        result[:2] == on and result[2] == [("init_devices", [(0, 0), (1, 0)]), "info"] and result[3] == [])
    checks["enable_dynamic_vram: --vram-headroom in GB reaches init_devices in bytes"] = enable(comfy_args(vram_headroom=1.5), gpu())[2][0] == ("init_devices", [(0, int(1.5 * 1024 ** 3))])
    checks["enable_dynamic_vram: off with --disable-dynamic-vram, --cpu, --highvram, --gpu-only and --novram, with no init_devices"] = all(
        enable(comfy_args(**{key: True}), gpu())[:3] == (False, (False, False), []) for key in ("disable_dynamic_vram", "cpu", "highvram", "gpu_only", "novram"))
    checks["enable_dynamic_vram: off without Nvidia or ROCm 7.14, on with ROCm 7.14"] = (
        enable(comfy_args(), gpu(nvidia=False))[:3] == (False, (False, False), [])
        and enable(comfy_args(), gpu(nvidia=False, amd=True, rocm=(7, 0)))[:3] == (False, (False, False), [])
        and enable(comfy_args(), gpu(nvidia=False, amd=True, rocm=(7, 14)))[:2] == on)
    old = enable(comfy_args(), gpu(torch_version=(2, 7)))
    checks["enable_dynamic_vram: torch before 2.8 warns and keeps the legacy ModelPatcher, --enable-dynamic-vram enables it anyway"] = (
        old[:3] == (False, (False, False), []) and len(old[3]) == 1 and "requires Pytorch version 2.8" in old[3][0]
        and enable(comfy_args(enable_dynamic_vram=True), gpu(torch_version=(2, 7)))[:2] == on
        and enable(comfy_args(enable_dynamic_vram=True, disable_dynamic_vram=True), gpu(nvidia=False))[:2] == on)
    failed = enable(comfy_args(), gpu(), initialized=False)
    checks["enable_dynamic_vram: init_devices that fails warns and falls back to the legacy ModelPatcher"] = failed[:2] == off and len(failed[3]) == 1 and "No working comfy-aimdo install detected" in failed[3][0]
    checks["enable_dynamic_vram: the comfy-aimdo 0.4.9 protocol without headrooms is the fallback on TypeError"] = enable(comfy_args(), gpu(devices=(0, 1)), legacy=True)[2][0] == ("init_devices", [0, 1])
    levels = {level: enable(comfy_args(), gpu(), level=level)[2][1] for level in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL", "TRACE")}
    checks["enable_dynamic_vram: aimdo log level from the console level, INFO for anything else"] = levels == {"DEBUG": "debug", "INFO": "info", "WARNING": "warning", "ERROR": "error", "CRITICAL": "critical", "TRACE": "info"}

    class Dummy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(2))

    with mock.patch.object(comfy_aimdo.host_buffer, "HostBuffer", lambda *a: object()):
        static = comfy.model_patcher.ModelPatcher(Dummy(), torch.device("cpu"), torch.device("cpu"))
        dynamic = comfy.model_patcher.ModelPatcherDynamic(Dummy(), torch.device("cuda", 0), torch.device("cpu"))
        wrapped_static = unet_patcher.UnetPatcher.from_model_patcher(static)
        wrapped = unet_patcher.UnetPatcher.from_model_patcher(dynamic)
        wrapped.extra_concat_condition = "kept"
        clone = wrapped.clone()
    checks["UnetPatcher over a dynamic patcher stays dynamic: DynamicUnetPatcher with ModelPatcherDynamic in its MRO, its clone too, a classic patcher stays UnetPatcher"] = (
        type(wrapped_static) is unet_patcher.UnetPatcher and not wrapped_static.is_dynamic()
        and type(wrapped) is unet_patcher.DynamicUnetPatcher and wrapped.is_dynamic() and isinstance(wrapped, unet_patcher.UnetPatcher)
        and comfy.model_patcher.ModelPatcherDynamic in type(wrapped).__mro__ and wrapped.model is dynamic.model and wrapped.load_device == torch.device("cuda", 0)
        and type(clone) is unet_patcher.DynamicUnetPatcher and clone.extra_concat_condition == "kept" and clone.controlnet_linked_list is None)

    with warnings_logged() as records:
        torch_compile.apply(types.SimpleNamespace(is_dynamic=lambda: True), types.SimpleNamespace())
    checks["torch.compile skips a dynamic diffusion model with a warning"] = len(records) == 1 and "loaded with dynamic VRAM" in records[0].getMessage()

    class FirstStage:
        def load_state_dict(self, *a, **kw):
            raise AssertionError("loaded in place")

    def vae_model(is_dynamic):
        vae = types.SimpleNamespace(patcher=types.SimpleNamespace(is_dynamic=lambda: is_dynamic), first_stage_model=FirstStage())
        objects = types.SimpleNamespace(vae=vae)
        return types.SimpleNamespace(forge_objects=objects, forge_objects_original=objects, forge_objects_after_applying_lora=objects,
                                     first_stage_model=vae.first_stage_model, sd_checkpoint_info="checkpoint")

    model = vae_model(True)
    rebuilt = []
    saved = sd_vae.base_vae, sd_vae.checkpoint_info, sd_vae.loaded_vae_file
    try:
        sd_vae.base_vae = sd_vae.checkpoint_info = sd_vae.loaded_vae_file = None
        sd_vae.store_base_vae(model)
        stored = sd_vae.base_vae
        with mock.patch.object(sd_vae, "_rebuild_vae", lambda *a: rebuilt.append(a[2])):
            sd_vae._load_vae_dict(model, {"decoder.conv_in.weight": torch.zeros(1)})
    finally:
        sd_vae.base_vae, sd_vae.checkpoint_info, sd_vae.loaded_vae_file = saved
    checks["VAE by file over a dynamic VAE: the base VAE is kept as the object and the new one is rebuilt, never loaded in place on its read-only file mappings"] = (
        stored is model.forge_objects.vae and [list(x) for x in rebuilt] == [["decoder.conv_in.weight"]])
    checks["vae_is_dynamic is False for a classic VAE and for a model without forge objects, which keep loading the VAE in place"] = sd_vae.vae_is_dynamic(vae_model(False)) is False and sd_vae.vae_is_dynamic(types.SimpleNamespace()) is False

    diffusion_model = torch.nn.Linear(2, 2, dtype=torch.float32)
    diffusion_model.dtype = torch.float16
    sdxl = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=diffusion_model))
    sd_models_xl.extend_sdxl(sdxl, "eps")
    checks["extend_sdxl keeps the dtype comfy gave the diffusion model, not the dtype of its first weight (the file dtype under dynamic VRAM)"] = diffusion_model.dtype == torch.float16
    checks.update(te_checks())
    checks.update(stage_checks())
    checks.update(unload_checks())
    checks.update(main_thread_checks())
    return checks


def te_checks():
    import torch
    import comfy.model_patcher
    import comfy.ops
    from modules import sd_hijack, sd_models, sd_models_xl
    from modules_forge import forge_clip

    checks = {}
    calls = []

    class Embeddings(torch.nn.Module):
        def to(self, *args, **kwargs):
            calls.append(("to", *args))
            return self

    class TextModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = Embeddings()
            self.final_layer_norm = torch.nn.Identity()

        def forward(self, input_tokens=None, intermediate_output=None, final_layer_norm_intermediate=True):
            calls.append(("text_model", intermediate_output))
            x = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)
            return x, x, x[:, -1]

    def encode(cls, is_dynamic, text_projection=torch.nn.Identity()):
        encoder = cls.__new__(cls)
        torch.nn.Module.__init__(encoder)
        encoder.wrapped = types.SimpleNamespace(transformer=types.SimpleNamespace(text_model=TextModel()), layer="last", layer_idx=None, text_projection=text_projection)
        encoder.minimal_clip_skip = 1 if cls is forge_clip.CLIP_SD_15_L else 2
        clip = types.SimpleNamespace(patcher=types.SimpleNamespace(is_dynamic=lambda: is_dynamic))
        model = None if is_dynamic is None else types.SimpleNamespace(forge_objects=types.SimpleNamespace(clip=clip))
        del calls[:]
        with mock.patch.object(sd_models.model_data, "sd_model", model), mock.patch.object(forge_clip, "move_clip_to_gpu", lambda: calls.append(("load",))):
            z = encoder.encode_with_transformers(torch.zeros(1, 2, dtype=torch.long))
        return list(calls), z

    encoders = {forge_clip.CLIP_SD_15_L: -1, forge_clip.CLIP_SD_21_H: None, forge_clip.CLIP_SD_XL_L: None, forge_clip.CLIP_SD_XL_G: None}

    def expected(cls, moved):
        load = [("load",)] if cls in (forge_clip.CLIP_SD_15_L, forge_clip.CLIP_SD_21_H) else []
        return load + ([("to", torch.device("cpu"))] if moved else []) + [("text_model", encoders[cls])]

    checks["TE embeddings: with a dynamic CLIP patcher the SD1, SD2 and SDXL L and G encoders leave the embeddings module where it is, with a classic patcher or no model they move it to the device of the tokens as before, the other calls unchanged"] = all(
        encode(cls, True)[0] == expected(cls, False) and encode(cls, False)[0] == expected(cls, True) and encode(cls, None)[0] == expected(cls, True) for cls in encoders)

    round_to_te_dtype = [lambda w: w.to(torch.float16).to(w.dtype)]

    def op(module, weight, cast_to_te_dtype):
        module.weight = torch.nn.Parameter(weight, requires_grad=False)
        if cast_to_te_dtype:
            module.weight_function = round_to_te_dtype
        return module

    weight = torch.randn(4, 4, generator=torch.Generator().manual_seed(0))
    pooled = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)[:, -1]
    before = torch.nn.functional.linear(pooled, weight.half().float())
    classic = encode(forge_clip.CLIP_SD_XL_G, False, op(comfy.ops.manual_cast.Linear(4, 4, bias=False, dtype=torch.float16), weight.half(), False))[1].pooled
    dynamic = encode(forge_clip.CLIP_SD_XL_G, True, op(comfy.ops.manual_cast.Linear(4, 4, bias=False), weight, True))[1].pooled
    checks["SDXL G pooled through the text_projection module: a classic fp16 projection gives the result of the old fp32 product bit for bit, a file fp32 weight cast to the TE dtype by the module gives the same, the raw fp32 weight would not"] = (
        torch.equal(classic, before) and torch.equal(dynamic, before) and not torch.equal(torch.nn.functional.linear(pooled, weight), before))

    table = torch.randn(10, 4, generator=torch.Generator().manual_seed(1))
    hijack = types.SimpleNamespace(fixes=None)
    ids = torch.tensor([[0, 3, 7, 9]])

    def embed(module, fixes=None):
        hijack.fixes = fixes
        return sd_hijack.EmbeddingsWithFixes(module, hijack)(ids, out_dtype=torch.float32)

    ti = [[(1, types.SimpleNamespace(vec=torch.full((1, 4), 0.1)))]]
    results = {}
    for fixes in (None, ti):
        results[fixes is None] = (embed(op(comfy.ops.manual_cast.Embedding(10, 4, dtype=torch.float16), table.half(), False), fixes),
                                  embed(op(comfy.ops.manual_cast.Embedding(10, 4), table, True), fixes),
                                  embed(op(comfy.ops.manual_cast.Embedding(10, 4), table, False), fixes))
    rows = table[ids].half().float()
    plain, with_ti = results[True], results[False]
    checks["EmbeddingsWithFixes over a comfy.ops Embedding, with and without a TI vector: fp32 out as CLIPEmbeddings asks, the file fp32 table cast to the TE dtype by the module equals the table converted to fp16 at load bit for bit, also its rows cast one by one, the raw fp32 rows differ"] = (
        all(classic.dtype == torch.float32 and torch.equal(cast, classic) and not torch.equal(raw, classic) for classic, cast, raw in results.values())
        and torch.equal(plain[0], rows) and torch.equal(with_ti[0][:, [0, 1, 3]], rows[:, [0, 1, 3]]) and torch.equal(with_ti[0][0, 2], torch.full((4,), 0.1)))

    wrapped = torch.nn.Embedding(10, 4)
    module = sd_hijack.EmbeddingsWithFixes(wrapped, hijack)
    reference = wrapped(ids)
    outputs = {}
    for fixes in (None, ti):
        hijack.fixes = fixes
        outputs[fixes is None] = module(ids)
    loaded = [entry[-3] for entry in comfy.model_patcher.ModelPatcher(torch.nn.ModuleDict({"token_embedding": module}), torch.device("cpu"), torch.device("cpu"))._load_list(for_dynamic=True)]
    checks["EmbeddingsWithFixes registers no weight of its own: one parameter even counting duplicates, .weight is the wrapped table, the dynamic load list only has the wrapped Embedding, the forward with and without a TI vector as before"] = (
        [name for name, _ in module.named_parameters(remove_duplicate=False)] == ["wrapped.weight"] and list(module.state_dict()) == ["wrapped.weight"]
        and module.weight is wrapped.weight and loaded == ["token_embedding.wrapped"]
        and torch.equal(outputs[True], reference) and torch.equal(outputs[False][:, [0, 1, 3]], reference[:, [0, 1, 3]]) and torch.equal(outputs[False][0, 2], torch.full((4,), 0.1)))

    class InitText(torch.nn.Module):
        def __init__(self, width, where):
            super().__init__()
            self.width, self.where = width, where

        def encode_embedding_init_text(self, init_text, nvpt):
            return torch.zeros(nvpt, self.width, device=self.where)

    def expected_width(*where):
        conditioner = sd_models_xl.Conditioner([InitText(width, device) for width, device in zip((768, 1280), where)])
        with mock.patch.object(sd_models.model_data, "get_sd_model", lambda: types.SimpleNamespace(cond_stage_model=conditioner)):
            return sd_hijack.model_hijack.embedding_db.get_expected_shape(), conditioner.encode_embedding_init_text(",", 1).device.type

    checks["SDXL embedding init text joins the CLIP-L and CLIP-G rows on the device of the first: the expected TI width is 768 + 1280 = 2048 with both on CPU and with the CLIP-L rows on another device (meta here)"] = (
        expected_width("cpu", "cpu") == (2048, "cpu") and expected_width("meta", "cpu") == (2048, "meta"))
    return checks


def stage_checks():
    import torch
    import comfy.latent_formats
    import comfy.memory_management
    import comfy.model_management
    import comfy.model_patcher
    import comfy.model_prefetch
    import comfy.nested_tensor
    import comfy.system_memory
    import comfy_aimdo.control
    import comfy_aimdo.model_vbar
    from modules_forge import args_parser, dynamic_vram, native_pipeline, sampling_host
    from modules_forge.comfy_recipes import audio

    checks = {}

    @contextlib.contextmanager
    def node_end(aimdo, headroom=0, available=64 * 1024 ** 3, loglevel=None, dyn_models=()):
        calls = []
        record = lambda name: (lambda *a, **kw: calls.append((name, *a)) or 0)
        def _loaded():
            calls.append(("loaded_models",))
            return list(dyn_models)
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(comfy.memory_management, "aimdo_enabled", aimdo))
            stack.enter_context(mock.patch.object(comfy.memory_management, "RAM_CACHE_HEADROOM", headroom))
            stack.enter_context(mock.patch.object(comfy.system_memory, "virtual_memory_available", lambda: available))
            stack.enter_context(mock.patch.object(args_parser, "args", types.SimpleNamespace(loglevel=loglevel)))
            stack.enter_context(mock.patch.dict(os.environ, {"SD_WEBUI_LOG_LEVEL": ""}))
            for module, name in ((comfy_aimdo.control, "analyze"), (comfy.model_prefetch, "cleanup_prefetch_queues"), (comfy.model_management, "reset_cast_buffers"),
                                 (comfy_aimdo.model_vbar, "vbars_reset_watermark_limits"), (comfy.model_management, "cleanup_ephemeral_models"),
                                 (comfy.model_management, "free_pins"), (comfy.model_management, "cleanup_models_gc"),
                                 (comfy.memory_management, "set_ram_cache_release_state"), (comfy.model_management, "unload_all_models")):
                stack.enter_context(mock.patch.object(module, name, record(name)))
            stack.enter_context(mock.patch.object(comfy.model_management, "loaded_models", _loaded))
            yield calls

    dyn_pin = {"cuda:0": {"active": True}, "cuda:1": {"active": True}}
    dyn_dummy = types.SimpleNamespace(is_dynamic=lambda: True, load_device="cuda:0", model=types.SimpleNamespace(dynamic_pins=dyn_pin))
    with node_end(False) as calls:
        dynamic_vram.after_stage()
    checks["after_stage without dynamic VRAM only cleans up ephemeral models"] = calls == [("cleanup_ephemeral_models",)]
    with node_end(True, dyn_models=[dyn_dummy]) as calls:
        dynamic_vram.after_stage()
    with node_end(True, loglevel="DEBUG") as debug:
        dynamic_vram.after_stage()
    checks["after_stage with dynamic VRAM: cleanup_prefetch_queues, reset_cast_buffers, deactivates dynamic pins, vbars_reset_watermark_limits, cleanup_ephemeral_models"] = (
        calls == [("cleanup_prefetch_queues",), ("reset_cast_buffers",), ("loaded_models",), ("vbars_reset_watermark_limits",), ("cleanup_ephemeral_models",)]
        and debug == [("analyze",), ("cleanup_prefetch_queues",), ("reset_cast_buffers",), ("loaded_models",), ("vbars_reset_watermark_limits",), ("cleanup_ephemeral_models",)]
        and dyn_pin["cuda:0"]["active"] is False
        and dyn_pin["cuda:1"]["active"] is False)
    with node_end(True, headroom=10 * 1024 ** 3, available=4 * 1024 ** 3) as pressure:
        dynamic_vram.after_stage()
    checks["after_stage frees pins by the RAM shortfall under the headroom of the generation plus 512 MB, as the executor of the pin"] = (
        pressure[-1] == ("free_pins", 6 * 1024 ** 3 + 512 * 1024 ** 2) and len(pressure) == 6)

    class Tracker:
        made = []

        def __init__(self):
            self.log = []
            Tracker.made.append(self)

        def add(self, outputs):
            self.log.append(("add", outputs))

        def end(self):
            self.log.append("end")

    objects = types.SimpleNamespace(unet="unet", clip="clip", vae="vae", audio_vae="audio_vae")
    headroom = int(min(10.0, max(2.0, comfy.model_management.total_ram * 0.10 / 1024.0)) * 1024 ** 3)
    with mock.patch.object(comfy.model_patcher, "PromptModelTracker", Tracker):
        with node_end(False) as off:
            with dynamic_vram.generation():
                dynamic_vram.track(objects)
        with node_end(True) as on:
            with dynamic_vram.generation():
                inside = dynamic_vram.tracker
                with dynamic_vram.generation():
                    nested = dynamic_vram.tracker
                dynamic_vram.track(objects)
        raised = False
        with node_end(True) as failed:
            try:
                with dynamic_vram.generation():
                    raise ValueError("stage")
            except ValueError:
                raised = True
    checks["generation without dynamic VRAM tracks nothing and sets nothing"] = off == [] and Tracker.made[:1] == [inside]
    checks["generation with dynamic VRAM: PromptModelTracker add/end, the RAM headroom of the pin cache during the generation and 0 after, cleanup_models_gc, a nested generation inside the outer one"] = (
        on == [("set_ram_cache_release_state", None, headroom), ("cleanup_models_gc",), ("set_ram_cache_release_state", None, 0)]
        and inside.log == [("add", ["unet", "clip", "vae", "audio_vae"]), "end"] and nested is inside and dynamic_vram.tracker is None and len(Tracker.made) == 2)
    checks["generation that fails runs the end of a stage once and keeps the error"] = raised and [c[0] for c in failed].count("reset_cast_buffers") == 1 and dynamic_vram.tracker is None
    with mock.patch.object(comfy.model_patcher, "PromptModelTracker", Tracker), mock.patch.object(comfy.model_management, "DISABLE_SMART_MEMORY", True):
        with node_end(False) as no_smart_off:
            with dynamic_vram.generation():
                pass
        with node_end(True) as no_smart:
            with dynamic_vram.generation():
                with dynamic_vram.generation():
                    pass
        with node_end(True) as no_smart_failed:
            try:
                with dynamic_vram.generation():
                    raise ValueError("stage")
            except ValueError:
                pass
    checks["generation with dynamic VRAM and --always-offload-from-vram unloads all models once after it succeeds, as the pin after a prompt with DISABLE_SMART_MEMORY, not when it fails nor without dynamic VRAM"] = (
        no_smart_off == [] and [c[0] for c in no_smart] == ["set_ram_cache_release_state", "cleanup_models_gc", "unload_all_models", "set_ram_cache_release_state"]
        and "unload_all_models" not in [c[0] for c in no_smart_failed] and ("unload_all_models",) not in on)

    count = []

    def spy():
        count.append(1)

    def stage(function):
        del count[:]
        try:
            function()
        except ValueError:
            pass
        return len(count)

    def fail():
        raise ValueError("node")

    vae = types.SimpleNamespace(encode=lambda x: torch.zeros(1, 4, 2, 2), decode=lambda x: torch.zeros(1, 8, 8, 3))
    family = types.SimpleNamespace(roles={"audio_vae": "x"}, audio_decode=None)
    av = comfy.nested_tensor.NestedTensor([torch.zeros(1, 4, 1, 2, 2), torch.zeros(1, 8, 2, 4)])
    p = types.SimpleNamespace()

    class Guider:
        model_options = {}

        def __init__(self, unet):
            pass

        def sample(self, noise, latent, sampler, sigmas, denoise_mask=None, callback=None, seed=None):
            return latent

    fmt = comfy.latent_formats.SD15()
    unet = types.SimpleNamespace(get_model_object=lambda key: fmt)
    with mock.patch.object(dynamic_vram, "after_stage", spy), mock.patch.object(audio, "vae_decode_audio", lambda audio_vae, samples: {"waveform": [torch.zeros(2, 4)], "sample_rate": 48000}):
        sites = {
            "call": stage(lambda: native_pipeline.call("x", lambda: 1)),
            "call that fails": stage(lambda: native_pipeline.call("x", fail)),
            "call with wrong arguments": stage(lambda: native_pipeline.call("x", lambda a: 1)),
            "encode": stage(lambda: native_pipeline.encode(vae, torch.zeros(2, 3, 8, 8))),
            "decode": stage(lambda: native_pipeline.decode(vae, torch.zeros(1, 4, 2, 2))),
            "decode_audio": stage(lambda: native_pipeline.decode_audio(p, family, types.SimpleNamespace(audio_vae="vae"), av)),
            "sample_native": stage(lambda: sampling_host.sample_native(unet, [], [], torch.zeros(1, 4, 2, 2), seed=1, sampler=object(), steps=1, sigmas=torch.tensor([1.0, 0.0]), cfg=1.0, guider=Guider)),
        }
    checks["end of a stage once per node: a recipe call also when it fails, VAE encode once for the batch, VAE decode, audio decode and sampling, none for a recipe with wrong arguments"] = sites == {
        "call": 1, "call that fails": 1, "call with wrong arguments": 0, "encode": 1, "decode": 1, "decode_audio": 1, "sample_native": 1}
    native_stage = sampling_host.Stage(unet, [], [], 1.0, object(), torch.tensor([1.0, 0.0]), None, Guider)
    with mock.patch.object(dynamic_vram, "after_stage", spy):
        staged = stage(lambda: sampling_host.sample_stages(iter([native_stage, native_stage]), torch.zeros(1, 4, 2, 2), seed=1))
    checks["sample_stages of the nativo modes: an end of a stage after the conds the stages generator encodes and another after sampling, for each stage"] = staged == 4
    checks.update(hires_checks())
    return checks


def hires_checks():
    import torch
    from PIL import Image
    from modules import images, processing, sd_models, sd_samplers, shared
    from modules_forge import dynamic_vram, sampling_link

    events = []

    def event(name, result=None):
        return lambda *a, **kw: events.append(name) or (result() if callable(result) else result)

    latent = lambda: torch.zeros(1, 4, 8, 8)

    class Sampler:
        sample = event("sample", latent)
        sample_img2img = event("sample_img2img", latent)

    class Txt2Img(processing.StableDiffusionProcessingTxt2Img):
        sd_model = None

    def hires(**kw):
        p = Txt2Img.__new__(Txt2Img)
        p.__dict__.update(dict(sampler_name="Euler", hr_sampler_name=None, sd_model=types.SimpleNamespace(forge_objects_after_applying_lora=types.SimpleNamespace(shallow_copy=lambda: None)),
                               firstpass_image=None, enable_hr=True, latent_scale_mode=None, rng=types.SimpleNamespace(next=latent), scripts_value=None, modified_noise=None,
                               hr_checkpoint_info=None, hr_upscale_to_x=64, hr_upscale_to_y=64, hr_upscaler=None, truncate_x=0, truncate_y=0, seeds=[1], subseeds=[1],
                               subseed_strength=0, seed_resize_from_h=0, seed_resize_from_w=0, disable_extra_networks=True, hr_c=None, hr_uc=None, hr_second_pass_steps=1,
                               steps=1, extra_generation_params={}, is_hr_pass=False), **kw)
        p.get_token_merging_ratio = lambda for_hr=False: 0
        p.txt2img_image_conditioning = p.img2img_image_conditioning = lambda *a, **kw: None
        p.save_samples = lambda: False
        p.calculate_hr_conds = event("conds")
        del events[:]
        with contextlib.ExitStack() as stack:
            for module, name, function in ((sd_samplers, "create_sampler", lambda *a: Sampler()), (processing, "apply_token_merging", lambda *a: None),
                                           (sampling_link, "patch_unet", lambda *a: None), (sd_models, "reload_model_weights", lambda *a, **kw: None),
                                           (processing, "decode_latent_batch", event("decode", lambda: [torch.zeros(3, 64, 64)])),
                                           (processing, "decode_first_stage", event("decode", lambda: torch.zeros(1, 3, 64, 64))),
                                           (processing, "images_tensor_to_samples", event("encode", latent)), (images, "resize_image", lambda mode, image, *a, **kw: image),
                                           (processing.rng, "ImageRNG", lambda *a, **kw: types.SimpleNamespace(next=latent)), (shared.state, "nextjob", lambda: None),
                                           (dynamic_vram, "after_stage", event("end"))):
                stack.enter_context(mock.patch.object(module, name, function))
            p.sample(None, None, [1], [1], 0, ["x"])
        return list(events)

    upscale = {"mode": "bilinear", "antialias": False}
    return {
        "hires fix in the A1111 path: an end of a stage after the first pass, its VAE decode, the upscale and VAE encode, the hires conds and the second pass, the final decode ends after p.sample": hires() == [
            "sample", "end", "decode", "end", "encode", "end", "conds", "end", "sample_img2img", "end", "decode"],
        "hires fix with a latent upscale of a first pass image: an end of a stage after its VAE encode and after the latent upscale, none after conds already encoded": hires(
            firstpass_image=Image.new("RGB", (64, 64)), latent_scale_mode=upscale, hr_c="encoded") == ["encode", "end", "end", "conds", "sample_img2img", "end", "decode"],
        "hires fix with a latent upscale and the inpainting conditioning: its VAE decode ends with the latent upscale": hires(latent_scale_mode=upscale, inpainting_mask_weight=0.5) == [
            "sample", "end", "decode", "end", "conds", "end", "sample_img2img", "end", "decode"],
    }


def unload_checks():
    import torch
    import comfy.model_management
    import comfy.utils
    from comfy.model_patcher import ModelPatcher
    from modules import sd_models
    from modules_forge import forge_memory
    from modules_forge.forge_loader import ForgeSD
    from modules_forge.unet_patcher import UnetPatcher

    cpu = torch.device("cpu")
    loaded = comfy.model_management.current_loaded_models
    keys, weights = {}, {}

    class Node(torch.nn.Module):
        def __init__(self, **children):
            super().__init__()
            for name, child in children.items():
                self.add_module(name, child)

    def checkpoint(title):
        # what forge_loader gives an A1111 model: the UNet, the CLIP transformer and the VAE are the modules of the comfy patchers
        diffusion = Node(time_embed=torch.nn.Sequential(torch.nn.Linear(4, 4)), out=torch.nn.Sequential(torch.nn.Linear(4, 4)))
        transformer = Node(text_model=Node(encoder=Node(layers=torch.nn.ModuleList([Node(mlp=Node(fc1=torch.nn.Linear(4, 4)))])), final_layer_norm=torch.nn.LayerNorm(4)))
        first_stage = Node(encoder=Node(conv_in=torch.nn.Conv2d(3, 4, 1)), decoder=Node(conv_out=torch.nn.Conv2d(4, 3, 1)))
        roots = {"unet": Node(diffusion_model=diffusion), "clip": Node(clip_l=Node(transformer=transformer)), "vae": first_stage}
        for role, root in roots.items():
            root.requires_grad_(False)
            root.device = cpu
            keys[title, role] = list(root.state_dict())
            weights[title, role] = {k: v.clone() for k, v in root.state_dict().items()}
        clip = types.SimpleNamespace(patcher=ModelPatcher(roots["clip"], cpu, cpu), cond_stage_model=roots["clip"])
        vae = types.SimpleNamespace(patcher=ModelPatcher(first_stage, cpu, cpu), first_stage_model=first_stage)
        objects = ForgeSD(UnetPatcher(roots["unet"], cpu, cpu), clip, vae, None)
        return types.SimpleNamespace(sd_checkpoint_info=types.SimpleNamespace(title=title), forge_objects=objects, forge_objects_original=objects.shallow_copy(),
                                     forge_objects_after_applying_lora=objects.shallow_copy(), model=Node(diffusion_model=diffusion),
                                     cond_stage_model=Node(wrapped=Node(transformer=transformer)), first_stage_model=first_stage)

    def lora(model):
        # networks.load_networks: clones of the original UNet and CLIP with the patches, loaded as a generation loads them
        objects, original = model.forge_objects, model.forge_objects_original
        objects.unet = original.unet.clone()
        objects.unet.add_patches({"diffusion_model.time_embed.0.weight": (torch.ones(4, 4),)}, 0.5)
        objects.clip = types.SimpleNamespace(patcher=original.clip.patcher.clone(), cond_stage_model=original.clip.cond_stage_model)
        objects.clip.patcher.add_patches({"clip_l.transformer.text_model.encoder.layers.0.mlp.fc1.weight": (torch.ones(4, 4),)}, 0.5)
        model.forge_objects_after_applying_lora = objects.shallow_copy()
        comfy.model_management.load_models_gpu([objects.unet, objects.clip.patcher, objects.vae.patcher])

    def patchers(model):
        objects = model.forge_objects
        return {"unet": objects.unet, "clip": objects.clip.patcher, "vae": objects.vae.patcher}

    def unresolved(model):
        bad = []
        for role, patcher in patchers(model).items():
            for key in keys[model.sd_checkpoint_info.title, role]:
                try:
                    comfy.utils.resolve_attr(patcher.model, key)
                except AttributeError as e:
                    bad.append(f"{key}: {e}")
        return bad

    def restored(model):
        title = model.sd_checkpoint_info.title
        return all(torch.equal(comfy.utils.get_attr(p.model, k), weights[title, role][k]) for role, p in patchers(model).items() for k in keys[title, role])

    def backups(model):
        return [len(p.backup) for p in patchers(model).values()]

    def tracked(model):
        modules = {id(p.model) for p in patchers(model).values()}
        return [m for m in loaded if m.model is not None and id(m.model.model) in modules]

    checks = {}
    loaded.clear()
    first = checkpoint("first")
    lora(first)
    patched = not restored(first) and backups(first) == [1, 1, 0] and len(tracked(first)) == 3 and unresolved(first) == []
    with contextlib.redirect_stdout(io.StringIO()):
        sd_models.unload_model_weights(first)
    checks["unload-checkpoint after a LoRA: the three patchers leave current_loaded_models with their backups restored, all their keys resolve before and after"] = (
        patched and unresolved(first) == [] and tracked(first) == [] and backups(first) == [0, 0, 0] and restored(first))

    lora(first)
    second = checkpoint("second")
    with contextlib.redirect_stdout(io.StringIO()):
        sd_models.complete_model_teardown(first)
        lora(second)
        ok_before = unresolved(second) == [] and len(tracked(second)) == 3
        sd_models.unload_model_weights(second)
    checks["a checkpoint switch with a LoRA takes the old model apart only after its patchers left current_loaded_models with their backups restored, unload-checkpoint then unloads the new one"] = (
        len(unresolved(first)) > 0 and tracked(first) == [] and backups(first) == [0, 0, 0]
        and ok_before and unresolved(second) == [] and tracked(second) == [] and restored(second) and loaded == [])

    third, fourth = checkpoint("third"), checkpoint("fourth")
    lora(third)
    lora(fourth)
    error = None
    with mock.patch.object(forge_memory, "unload_models_of", lambda model: None), contextlib.redirect_stdout(io.StringIO()):
        sd_models.complete_model_teardown(third)
        try:
            sd_models.unload_model_weights(fourth)
        except AttributeError as e:
            error = str(e)
    stale = tracked(third)
    no_dead = all(m.real_model is not None and m.model is not None for m in loaded)
    lora(fourth)
    comfy.model_management.cleanup_models_gc()
    checks["without it unload-checkpoint fails on the taken apart CLIP as in the window, and leaves no entry without real model behind, the next load still works"] = (
        error == "'NoneType' object has no attribute 'encoder'" and len(stale) == 3 and no_dead and len(tracked(fourth)) == 3)
    for m in stale:
        m.model_finalizer.detach()
    loaded.clear()

    class Entry:
        def __init__(self, model, real_model):
            self.model, self.real_model = model, real_model

    alive = Entry(object(), lambda: None)
    leaked = Entry(None, lambda: alive)
    loaded[:] = [Entry(object(), None), alive, Entry(None, lambda: None), leaked, Entry(None, None)]
    forge_memory.drop_unloaded_models()
    checks["drop_unloaded_models takes out of current_loaded_models, in place, the entries without real model or with patcher and real model both gone, and keeps the leaks cleanup_models_gc reports"] = (
        loaded == [alive, leaked] and comfy.model_management.current_loaded_models is loaded)

    class LeakedTarget:
        pass

    target = LeakedTarget()
    alive_gc = Entry(object(), lambda: None)
    alive_gc.is_dead = lambda: False
    dead_gc = Entry(None, lambda: target)
    dead_gc.is_dead = lambda: True
    dead_gc.model_finalizer = mock.Mock()
    loaded[:] = [alive_gc, dead_gc]
    with warnings_logged() as records:
        comfy.model_management.cleanup_models_gc()
        first_warnings = [r.getMessage() for r in records if r.levelno == logging.WARNING and "LeakedTarget" in r.getMessage()]
        records.clear()
        comfy.model_management.cleanup_models_gc()
        second_warnings = [r.getMessage() for r in records if r.levelno == logging.WARNING and "LeakedTarget" in r.getMessage()]
    checks["cleanup_models_gc warns once for a dead leaked model, detaches its finalizer, removes it from current_loaded_models and does not warn again"] = (
        len(first_warnings) == 1 and second_warnings == [] and dead_gc.model_finalizer.detach.called and loaded == [alive_gc])
    loaded.clear()
    return checks


def main_thread_checks():
    import gc
    import threading
    import time
    import weakref
    from modules_forge import main_thread

    class Model:
        pass

    def detached():
        model = Model()
        main_thread.run_detached(lambda: model)
        return weakref.ref(model)

    def fails():
        raise ValueError("detached failure")

    threading.Thread(target=main_thread.loop, daemon=True).start()
    model_ref = detached()
    for _ in range(500):
        gc.collect()
        if model_ref() is None:
            break
        time.sleep(0.01)
    freed = model_ref() is None and main_thread.finished_list == [] and main_thread.waiting_list == []
    result = main_thread.run_and_wait_result(lambda x, y=0: x + y, 40, y=2)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        main_thread.run_detached(fails)
        after_failure = main_thread.run_and_wait_result(lambda: "next")
    return {
        "main thread: a detached task (the first model load at startup) leaves nothing in finished_list and its result is freed once it ran, without waiting for another task, run_and_wait_result still returns its result": (
            freed and result == 42 and main_thread.finished_list == []),
        "main thread: a detached task that raises prints the error as before and is not kept, the next task runs": (
            after_failure == "next" and "detached failure" in out.getvalue() and "ValueError" in err.getvalue() and main_thread.finished_list == []),
    }


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--medvram", "--loglevel", "warning"]
        from modules_forge import bootstrap
        seen_at_init = {"cmd_args imported before": "modules.cmd_args" in sys.modules}
        init_aimdo, enable_dynamic_vram = bootstrap.init_aimdo, bootstrap.enable_dynamic_vram

        def recorded(args):
            seen_at_init["imported"] = [name for name in COPIES_CONTROL_LIB if name in sys.modules]
            return init_aimdo(args)

        def enable_recorded(args, model_management, console_log_level):
            seen_at_init["log level"] = console_log_level
            return enable_dynamic_vram(args, model_management, console_log_level)
        bootstrap.init_aimdo, bootstrap.enable_dynamic_vram = recorded, enable_recorded
        startup = io.StringIO()
        with warnings_logged() as records, contextlib.redirect_stdout(startup):
            bootstrap.initialize()
        sys.stdout.write(startup.getvalue())
        bootstrap.init_aimdo, bootstrap.enable_dynamic_vram = init_aimdo, enable_dynamic_vram
        seen_at_init["notes"] = [r.getMessage() for r in records if r.levelno == logging.WARNING]
        seen_at_init["startup"] = startup.getvalue()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_checks(seen_at_init)
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_dynamic_vram():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
