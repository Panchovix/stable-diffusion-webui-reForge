import copy
import json
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


class FakePatcher:
    def __init__(self, device_str="cuda:0", *, dynamic=False, dtype=torch.float16):
        self.load_device = torch.device(device_str)
        self.offload_device = torch.device("cpu")
        self.model = types.SimpleNamespace(diffusion_model=torch.nn.Linear(2, 2))
        self._dynamic = dynamic
        self._dtype = dtype
        self.compute_dtype = None
        self.is_multigpu_base_clone = False
        self.additional_models = {}
        self.model_options = {}
        self.callbacks = {}
        self.wrappers = {}
        self.clone_base_uuid = "uuid-base"

    def is_dynamic(self):
        return self._dynamic

    def model_dtype(self):
        return self._dtype

    def set_model_compute_dtype(self, dt):
        self.compute_dtype = dt

    def get_additional_models_with_key(self, key):
        return list(self.additional_models.get(key, []))

    def set_additional_models(self, key, val):
        self.additional_models[key] = list(val)

    def get_wrappers(self, *args):
        return []

    def register_load_device(self, dev):
        return None

    def match_multigpu_clones(self):
        return None

    def clone(self, *, disable_dynamic=None, model_override=None):
        c = copy.copy(self)
        if disable_dynamic is not None:
            c._dynamic = not disable_dynamic
        c.additional_models = {k: list(v) for k, v in self.additional_models.items()}
        c.model_options = dict(self.model_options)
        if model_override is not None:
            c.model = model_override[0]
        return c

    def deepclone_multigpu(self, new_load_device=None, models_cache=None):
        c = self.clone()
        c.model = types.SimpleNamespace(diffusion_model=torch.nn.Linear(2, 2))
        if new_load_device is not None:
            c.load_device = new_load_device
        c.additional_models = {}
        return c


def _fake_patcher(device_str="cuda:0", *, dynamic=False, dtype=torch.float16):
    return FakePatcher(device_str, dynamic=dynamic, dtype=dtype)


def check_args_parser():
    from modules_forge import args_parser

    for argv, expected_cuda, expected_default in [
        (["--cuda-device", "1"], "1", None),
        (["--cuda-device", "0,1"], "0,1", None),
        (["--cuda-device", "all"], "all", None),
        (["--default-device", "1"], None, 1),
        (["--cuda-device", "0,1", "--default-device", "1"], "0,1", 1),
    ]:
        parsed, _ = args_parser.parser.parse_known_args(argv)
        assert parsed.cuda_device == expected_cuda
        assert parsed.default_device == expected_default


def check_bootstrap_translate_and_precedence():
    from modules_forge import args_parser, bootstrap

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = os.path.join(tmpdir, "config.json")
        with open(cfg, "w", encoding="utf-8") as f:
            json.dump({"sd_primary_gpu": "gpu:1 - NVIDIA RTX PRO 6000, 96 GB"}, f)

        parsed_cfg, _ = args_parser.parser.parse_known_args([])
        parsed_cfg.ui_settings_file = cfg
        bootstrap.apply_startup_settings(parsed_cfg)
        assert getattr(parsed_cfg, "_startup_primary_gpu", None) == 1
        assert parsed_cfg.default_device is None
        argv_cfg = bootstrap.translate(parsed_cfg, cpu=False)
        assert ["--default-device", "1"] not in argv_cfg

        parsed_cli, _ = args_parser.parser.parse_known_args(["--default-device", "0"])
        parsed_cli.ui_settings_file = cfg
        bootstrap.apply_startup_settings(parsed_cli)
        assert parsed_cli.default_device == 0
        assert not hasattr(parsed_cli, "_startup_primary_gpu")
        argv_cli = bootstrap.translate(parsed_cli, cpu=False)
        assert ["--default-device", "0"] in argv_cli
        assert bootstrap.translate(parsed_cli, cpu=True) == [["--cpu"], ["--disable-xformers"]]


def check_bootstrap_out_of_range_default_device_exits():
    code = f"""
import sys, torch
sys.path.insert(0, {ROOT!r})
sys.argv = ["webui", "--default-device", "3"]
torch.version.cuda = "12.8"
torch.cuda.is_available = lambda: True
torch.cuda.device_count = lambda: 2
torch.cuda.set_device = lambda idx: None
from modules_forge import bootstrap
try:
    bootstrap.initialize()
except SystemExit as e:
    assert "out of range" in str(e), str(e)
    sys.exit(0)
sys.exit(1)
"""
    res = subprocess.run([sys.executable, "-I", "-B", "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + "\n" + res.stderr


def check_normalize_and_resolve_device():
    from modules_forge import multigpu

    gpus = [torch.device("cuda", 0), torch.device("cuda", 1)]
    with mock.patch.object(multigpu, "visible_gpu_devices", return_value=list(gpus)):
        assert multigpu.normalize_device_option("Default") == "default"
        assert multigpu.normalize_device_option(None) == "default"
        assert multigpu.normalize_device_option("CPU") == "cpu"
        assert multigpu.normalize_device_option("gpu:1 - NVIDIA RTX PRO 6000, 96 GB") == "gpu:1"
        assert multigpu.normalize_device_option("gpu:0") == "gpu:0"
        assert multigpu.normalize_device_option("1") == "gpu:1"
        assert multigpu.normalize_device_option(1) == "gpu:1"

        assert multigpu.resolve_device("Default") is None
        assert multigpu.resolve_device("CPU", allow_cpu=True) == torch.device("cpu")
        assert multigpu.resolve_device("CPU", allow_cpu=False) is None
        assert multigpu.resolve_device("gpu:1 - NVIDIA RTX PRO 6000, 96 GB") == torch.device("cuda", 1)
        assert multigpu.resolve_device("gpu:9") is None
        assert multigpu.resolve_device("bogus") is None

        choices = multigpu.device_choices(include_cpu=True, include_default=True)
        assert all(isinstance(c, str) for c in choices)
        assert choices[0] == "Default"
        assert choices[1] == "CPU"
        assert len(choices) == 4
        assert multigpu.cfg_split_choices() == ["Off", "2 GPUs"]


def check_visibility_hiding_and_settings_section():
    from modules_forge import multigpu

    with mock.patch.object(multigpu, "visible_gpu_devices", return_value=[]):
        assert multigpu.has_gpu() is False
        assert multigpu.is_available() is False
        assert multigpu.settings_section()[0] is None
        assert multigpu.multigpu_only_settings_section()[0] is None
        assert multigpu.gpu_summary_html() == ""
        assert multigpu.infotext_devices(None) == {}

    with mock.patch.object(multigpu, "visible_gpu_devices", return_value=[torch.device("cuda", 0)]):
        assert multigpu.has_gpu() is True
        assert multigpu.is_available() is False
        assert multigpu.settings_section() == ("multigpu", "Offloading / MultiGPU / Devices", "sd")
        assert multigpu.multigpu_only_settings_section()[0] is None
        summary1 = multigpu.gpu_summary_html()
        assert "Visible GPU (1):" in summary1 and "[Primary]" not in summary1

    with mock.patch.object(multigpu, "visible_gpu_devices", return_value=[torch.device("cuda", 0), torch.device("cuda", 1)]), \
         mock.patch.object(multigpu, "_ACTIVE_PRIMARY_DEVICE", torch.device("cuda", 0)):
        assert multigpu.has_gpu() is True
        assert multigpu.is_available() is True
        assert multigpu.settings_section() == ("multigpu", "Offloading / MultiGPU / Devices", "sd")
        assert multigpu.multigpu_only_settings_section() == ("multigpu", "Offloading / MultiGPU / Devices", "sd")
        summary2 = multigpu.gpu_summary_html()
        assert "Visible GPUs (2):" in summary2 and "[Primary]" in summary2


def check_shared_options_and_ui_settings_conditional_subprocess():
    code_0gpu = r"""
import sys, tempfile, types
from unittest import mock
sys.path.insert(0, __ROOT__)
with tempfile.TemporaryDirectory() as data:
    sys.argv = ["webui", "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
    from modules_forge import bootstrap
    bootstrap.initialize()
    from modules import shared_init
    shared_init.initialize()
    from modules_forge import multigpu
    from modules import shared, shared_options, ui_settings
    import gradio as gr

    assert not multigpu.has_gpu()
    assert not multigpu.is_available()
    for k in multigpu.OPTION_KEYS + ("multigpu_status", "multigpu_show_bar"):
        assert shared.opts.data_labels[k].section[0] is None, k
    assert "sd_unet_device" not in shared.opts.data_labels["quicksettings_list"].component_args()["choices"]

    s = ui_settings.UiSettings()
    with mock.patch.dict(shared.opts.data, {"quicksettings_list": ["sd_model_checkpoint", "sd_unet_device", "sd_primary_gpu"]}), \
         mock.patch("modules.shared_items.callbacks_order_settings", return_value={}), \
         mock.patch("modules.ui_settings.create_setting_component", lambda k: f"COMP:{k}"):
        s.create_ui(types.SimpleNamespace(create_ui=lambda: None), gr.State())
    assert [k for _, k, _ in s.quicksettings_list] == ["sd_model_checkpoint"]
    for k in multigpu.OPTION_KEYS + ("multigpu_status", "multigpu_show_bar"):
        assert k not in s.component_dict
""".replace("__ROOT__", repr(ROOT))
    res0 = subprocess.run([sys.executable, "-I", "-B", "-c", code_0gpu], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert res0.returncode == 0, res0.stdout + "\n" + res0.stderr

    code_1gpu = r"""
import sys, tempfile, types, torch
from unittest import mock
sys.path.insert(0, __ROOT__)
with tempfile.TemporaryDirectory() as data:
    sys.argv = ["webui", "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
    from modules_forge import bootstrap
    bootstrap.initialize()
    import comfy.model_management
    comfy.model_management.get_all_torch_devices = lambda exclude_current=False: [torch.device("cuda", 0)]
    from modules import shared_init
    shared_init.initialize()
    from modules_forge import multigpu
    from modules import shared, shared_options, ui_settings
    import gradio as gr

    assert multigpu.has_gpu()
    assert not multigpu.is_available()
    for k in ("multigpu_status", "multigpu_show_bar", "sd_unet_device", "sd_text_encoder_device", "sd_vae_device"):
        assert shared.opts.data_labels[k].section == ("multigpu", "Offloading / MultiGPU / Devices"), k
    for k in multigpu.MULTIGPU_ONLY_KEYS:
        assert shared.opts.data_labels[k].section[0] is None, k
    qchoices = shared.opts.data_labels["quicksettings_list"].component_args()["choices"]
    assert "sd_unet_device" in qchoices and "sd_primary_gpu" not in qchoices

    s = ui_settings.UiSettings()
    with mock.patch.dict(shared.opts.data, {"quicksettings_list": ["sd_model_checkpoint", "sd_unet_device", "sd_primary_gpu"]}), \
         mock.patch("modules.shared_items.callbacks_order_settings", return_value={}), \
         mock.patch("modules.ui_settings.create_setting_component", lambda k: f"COMP:{k}"):
        s.create_ui(types.SimpleNamespace(create_ui=lambda: None), gr.State())
    assert [k for _, k, _ in s.quicksettings_list] == ["sd_model_checkpoint", "sd_unet_device"]
    for k in multigpu.MULTIGPU_ONLY_KEYS:
        assert k not in s.component_dict
""".replace("__ROOT__", repr(ROOT))
    res1 = subprocess.run([sys.executable, "-I", "-B", "-c", code_1gpu], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert res1.returncode == 0, res1.stdout + "\n" + res1.stderr

    code_2gpu = r"""
import sys, tempfile, torch
sys.path.insert(0, __ROOT__)
with tempfile.TemporaryDirectory() as data:
    sys.argv = ["webui", "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
    from modules_forge import bootstrap
    bootstrap.initialize()
    import comfy.model_management
    comfy.model_management.get_all_torch_devices = lambda exclude_current=False: [torch.device("cuda", 0), torch.device("cuda", 1)]
    from modules import shared_init
    shared_init.initialize()
    from modules_forge import multigpu
    from modules import shared

    assert multigpu.has_gpu() and multigpu.is_available()
    for k in multigpu.OPTION_KEYS + ("multigpu_status", "multigpu_show_bar"):
        assert shared.opts.data_labels[k].section == ("multigpu", "Offloading / MultiGPU / Devices"), k
    qchoices = shared.opts.data_labels["quicksettings_list"].component_args()["choices"]
    for k in multigpu.OPTION_KEYS:
        assert k in qchoices, k
""".replace("__ROOT__", repr(ROOT))
    res2 = subprocess.run([sys.executable, "-I", "-B", "-c", code_2gpu], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert res2.returncode == 0, res2.stdout + "\n" + res2.stderr


def check_select_device_helpers_and_collision_pruning():
    import comfy.model_management
    from modules_forge import multigpu

    gpus = [torch.device("cuda", 0), torch.device("cuda", 1)]
    with mock.patch.object(multigpu, "visible_gpu_devices", return_value=list(gpus)):
        base_unet = _fake_patcher("cuda:0", dtype=torch.float16)
        clone1 = _fake_patcher("cuda:1", dtype=torch.float16)
        clone1.is_multigpu_base_clone = True
        base_unet.set_additional_models("multigpu", [clone1])

        multigpu._prune_multigpu_collision(base_unet, torch.device("cuda", 1))
        assert base_unet.get_additional_models_with_key("multigpu") == []

        with mock.patch.object(comfy.model_management, "unet_manual_cast", side_effect=lambda dt, dev: torch.float32 if dev == torch.device("cuda", 1) else None):
            moved_unet = multigpu.select_model_device(base_unet, "gpu:1")
        assert moved_unet.load_device == torch.device("cuda", 1)
        assert moved_unet.compute_dtype == torch.float32
        assert moved_unet.get_additional_models_with_key("multigpu") == []

        dyn_unet = _fake_patcher("cuda:0", dynamic=True)
        cpu_unet = multigpu.select_model_device(dyn_unet, "CPU")
        assert cpu_unet.load_device == torch.device("cpu")
        assert cpu_unet.is_dynamic() is False

        clip_patcher = _fake_patcher("cuda:0")
        clip = types.SimpleNamespace(patcher=clip_patcher, cond_stage_model=clip_patcher.model)
        clip.clone = lambda: types.SimpleNamespace(patcher=clip_patcher, cond_stage_model=clip_patcher.model, clone=clip.clone)
        moved_clip = multigpu.select_clip_device(clip, "gpu:1")
        assert moved_clip.patcher.load_device == torch.device("cuda", 1)
        assert moved_clip.cond_stage_model is moved_clip.patcher.model

        vae_patcher = _fake_patcher("cuda:0")
        vae_mod = torch.nn.Linear(2, 2, dtype=torch.float16)
        vae_patcher.model = vae_mod
        vae = types.SimpleNamespace(
            patcher=vae_patcher,
            first_stage_model=vae_mod,
            device=torch.device("cuda", 0),
            vae_dtype=torch.float16,
            working_dtypes=[torch.float32],
        )
        cpu_vae = multigpu.select_vae_device(vae, "CPU")
        assert cpu_vae.device == torch.device("cpu")
        assert cpu_vae.patcher.load_device == torch.device("cpu")
        exp_cpu_dtype = comfy.model_management.vae_dtype(torch.device("cpu"), [torch.float32])
        assert cpu_vae.vae_dtype == exp_cpu_dtype
        assert cpu_vae.first_stage_model.weight.dtype == exp_cpu_dtype
        gpu_vae = multigpu.select_vae_device(vae, "gpu:1")
        assert gpu_vae.device == torch.device("cuda", 1)
        assert gpu_vae.first_stage_model is gpu_vae.patcher.model


def check_apply_cfg_split_behavior():
    import comfy.multigpu
    from modules_forge import dynamic_vram, multigpu

    gpus = [torch.device("cuda", 0), torch.device("cuda", 1)]
    with mock.patch.object(multigpu, "visible_gpu_devices", return_value=list(gpus)):
        unet = _fake_patcher("cuda:0")
        p = types.SimpleNamespace(multigpu_cfg_split="Off", extra_generation_params={})
        assert multigpu.apply_cfg_split(p, unet) is unet

        cpu_unet = _fake_patcher("cpu")
        p_on = types.SimpleNamespace(multigpu_cfg_split="2 GPUs", extra_generation_params={})
        assert multigpu.apply_cfg_split(p_on, cpu_unet) is cpu_unet

        tracked = []
        clone1 = _fake_patcher("cuda:1")
        clone1.is_multigpu_base_clone = True

        def fake_create(model, max_gpus, reuse_loaded=False):
            assert max_gpus == 2
            assert reuse_loaded is True
            c = model.clone()
            c.set_additional_models("multigpu", [clone1])
            return c

        with mock.patch.object(dynamic_vram, "track_extra", side_effect=lambda models: tracked.extend(models)), \
             mock.patch.object(comfy.multigpu, "create_multigpu_deepclones", side_effect=fake_create):
            split_unet = multigpu.apply_cfg_split(p_on, unet)
        assert split_unet is not unet
        assert p_on.extra_generation_params["MultiGPU CFG split"] == 2
        assert tracked == [clone1]


def check_a1111_cfg_split_wiring():
    import comfy.model_management
    from modules_forge import forge_sampler, sampling_host

    unet = _fake_patcher("cuda:0")
    unet.extra_preserved_memory_during_sampling = 0
    unet.extra_model_patchers_during_sampling = []
    unet.controlnet_linked_list = None
    unet.pre_run = lambda: None
    unet.cleanup = lambda: None
    unet.list_controlnets = lambda: []
    unet.memory_required = lambda shape: 100
    unet.model.model_sampling = types.SimpleNamespace(percent_to_sigma=lambda p: 1.0)

    clone1 = _fake_patcher("cuda:1")
    clone1.is_multigpu_base_clone = True
    clone1.cleanup = lambda: None
    unet.set_additional_models("multigpu", [clone1])

    _model, _conds, extra = sampling_host.a1111_prepare_sampling(lambda *a, **kw: None, unet, [1, 4, 8, 8], {})
    assert extra == [clone1]

    loaded_batches = []
    with mock.patch.object(comfy.model_management, "load_models_gpu", side_effect=lambda models, **kw: loaded_batches.append(models)):
        forge_sampler.sampling_prepare(unet, torch.zeros(1, 4, 8, 8))
    assert loaded_batches == [[unet, clone1]]

    seen_opts = {}

    class DummySampler:
        def __init__(self):
            self.model_wrap_cfg = types.SimpleNamespace()
            self.model_wrap = types.SimpleNamespace(inner_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=unet)))
            self.sampler_extra_args = {}
            self.last_latent = torch.zeros(1, 4, 8, 8)
            self.callback_state = lambda d: None

        def func(self, wrap_cfg, noise, extra_args=None, disable=False, callback=None):
            seen_opts["multigpu_clones"] = unet.model_options.get("multigpu_clones")
            seen_opts["multigpu_thread_pool"] = unet.model_options.get("multigpu_thread_pool")
            return noise

    a1111_sampler_cls = sampling_host.a1111_sampler_class()
    s = DummySampler()
    wrapped = a1111_sampler_cls(s, {})
    extra_args = {
        "model_options": {
            "transformer_options": {"sample_sigmas": torch.tensor([1.0, 0.0])},
            "multigpu_clones": {torch.device("cuda", 0): unet, torch.device("cuda", 1): clone1},
            "multigpu_thread_pool": "POOL_SENTINEL",
        }
    }
    wrapped.sample(None, torch.tensor([1.0, 0.0]), extra_args, lambda *a: None, torch.zeros(1, 4, 8, 8))
    assert seen_opts["multigpu_clones"][torch.device("cuda", 1)] is clone1
    assert seen_opts["multigpu_thread_pool"] == "POOL_SENTINEL"
    assert "multigpu_clones" not in unet.model_options
    assert "multigpu_thread_pool" not in unet.model_options


def check_forge_memory_recurses_multigpu_clones():
    from comfy.model_patcher import ModelPatcher
    from modules_forge import forge_memory

    m0 = torch.nn.Linear(2, 2)
    m1 = torch.nn.Linear(2, 2)
    p0 = ModelPatcher(m0, torch.device("cpu"), torch.device("cpu"))
    p1 = ModelPatcher(m1, torch.device("cpu"), torch.device("cpu"))
    p1.is_multigpu_base_clone = True
    p0.set_additional_models("multigpu", [p1])
    p1.set_additional_models("multigpu", [p0])

    modules = set()
    forge_memory._collect_patcher_models(p0, modules)
    assert id(m0) in modules
    assert id(m1) in modules


def check_torch_compile_skips_foreign_clone():
    from modules_forge import torch_compile

    src_model = torch.nn.Linear(2, 2)
    clone_model = torch.nn.Linear(2, 2)
    compiled_calls = []

    def compiled_fn(*args, **kwargs):
        compiled_calls.append(args)
        return "compiled"

    wrapper = torch_compile.CompiledApplyModel(compiled_fn, cudagraphs=False, source_model=src_model)
    wrapper.eager_reason = "existing_reason"

    exec_calls = []

    def executor_fn(*args, **kwargs):
        exec_calls.append(executor_fn.class_obj.diffusion_model)
        return "eager"

    executor_fn.class_obj = types.SimpleNamespace(diffusion_model=clone_model, model_lowvram=False, current_patcher=None)
    result = wrapper(executor_fn, "x", "t")
    assert result == "eager"
    assert exec_calls == [clone_model]
    assert compiled_calls == []
    assert wrapper.eager_reason == "existing_reason"


def check_apply_primary_device_and_sync_thread():
    import comfy.model_management
    from modules import devices, sd_models, shared
    from modules_forge import anima38b, forge_memory, multigpu

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    current_dev = [dev0]
    set_devs = []
    reloaded = []

    with mock.patch.object(multigpu, "visible_gpu_devices", return_value=[dev0, dev1]), \
         mock.patch.object(multigpu, "_STARTUP_PRIMARY_DEVICE", dev0), \
         mock.patch.object(multigpu, "_ACTIVE_PRIMARY_DEVICE", dev0), \
         mock.patch.object(comfy.model_management, "get_torch_device", side_effect=lambda: current_dev[0]), \
         mock.patch.object(comfy.model_management, "set_torch_device", side_effect=lambda d: current_dev.__setitem__(0, d)), \
         mock.patch.object(comfy.model_management, "unload_all_models"), \
         mock.patch.object(comfy.model_management, "soft_empty_cache"), \
         mock.patch.object(comfy.model_management, "get_total_memory", return_value=96 * (1024 ** 3)), \
         mock.patch.object(forge_memory, "drop_unloaded_models"), \
         mock.patch.object(anima38b, "clear_cache"), \
         mock.patch.object(devices, "set_device", side_effect=lambda d: set_devs.append(d)), \
         mock.patch.object(sd_models.model_data, "sd_model", object()), \
         mock.patch.object(sd_models, "reload_model_weights", side_effect=lambda forced_reload=False: reloaded.append(forced_reload)):
        changed = multigpu.apply_primary_device("gpu:1 - NVIDIA RTX PRO 6000, 96 GB")
        assert changed is True
        assert current_dev[0] == dev1
        assert multigpu.active_primary_device() == dev1
        assert set_devs == [dev1]
        assert reloaded == [True]

        current_dev[0] = dev0
        multigpu.sync_thread_device()
        assert current_dev[0] == dev1

        changed_back = multigpu.apply_primary_device("Default")
        assert changed_back is True
        assert multigpu.active_primary_device() == dev0

        with mock.patch.dict(shared.opts.data, {
            "sd_unet_device": "gpu:1 - Foo",
            "sd_text_encoder_device": "CPU",
            "sd_vae_device": "Default",
            "sd_unet_dtype": "Automatic",
            "attention_kernel": "Automatic",
        }):
            info = multigpu.infotext_devices(None)
            assert info == {"Model device": "gpu:1", "Text encoder device": "cpu"}
            dummy_model = types.SimpleNamespace(
                filename="/nonexistent.safetensors",
                load_settings={
                    "primary_device": "cuda:0",
                    "sd_unet_device": "default",
                    "sd_text_encoder_device": "cpu",
                    "sd_vae_device": "default",
                    "sd_unet_dtype": "Automatic",
                    "attention_kernel": "Automatic",
                },
            )
            reason = sd_models.load_settings_changed(dummy_model)
            assert reason is not None and "sd_unet_device" in reason


def check_reload_factories_under_inference_mode():
    import comfy.utils
    from modules import sd_text_encoder, sd_vae
    from modules_forge import _comfy, forge_loader, role_loader

    def _fake_load(*_args, **_kwargs):
        assert not torch.is_inference_mode_enabled()
        return ({"w": torch.zeros(2, 2)}, {})

    def _fake_guess(sd, **_kwargs):
        assert not torch.is_inference_mode_enabled()
        assert not sd["w"].is_inference()
        mod = torch.nn.Module()
        mod.w = torch.nn.Parameter(sd["w"])
        patcher = types.SimpleNamespace(model=mod)
        comp = types.SimpleNamespace(patcher=patcher, first_stage_model=mod, cond_stage_model=mod)
        return (patcher, comp, comp)

    def _fake_role_diffusion(sd, *_args, **_kwargs):
        assert not torch.is_inference_mode_enabled()
        assert not sd["w"].is_inference()
        mod = torch.nn.Module()
        mod.w = torch.nn.Parameter(sd["w"])
        return types.SimpleNamespace(model=mod)

    def _fake_vae_cls(sd=None, **_kwargs):
        assert not torch.is_inference_mode_enabled()
        assert not sd["w"].is_inference()
        mod = torch.nn.Module()
        mod.w = torch.nn.Parameter(sd["w"])
        return types.SimpleNamespace(patcher=types.SimpleNamespace(model=mod), first_stage_model=mod, throw_exception_if_invalid=lambda: None)

    def _fake_role_te(*_args, **_kwargs):
        assert not torch.is_inference_mode_enabled()
        mod = torch.nn.Module()
        mod.w = torch.nn.Parameter(torch.zeros(2, 2))
        return types.SimpleNamespace(patcher=types.SimpleNamespace(model=mod))

    def _fake_dual_clip(*_args, **_kwargs):
        assert not torch.is_inference_mode_enabled()
        mod = torch.nn.Module()
        mod.w = torch.nn.Parameter(torch.zeros(2, 2))
        return types.SimpleNamespace(patcher=types.SimpleNamespace(model=mod), cond_stage_model=mod)

    def _fake_ckpt_clip(self, disable_dynamic=False):
        assert not torch.is_inference_mode_enabled()
        mod = torch.nn.Module()
        mod.w = torch.nn.Parameter(torch.zeros(2, 2))
        self.clip_model = types.SimpleNamespace(patcher=types.SimpleNamespace(model=mod), cond_stage_model=mod)
        return self.clip_model

    with (
        mock.patch.object(comfy.utils, "load_torch_file", side_effect=_fake_load),
        mock.patch.object(_comfy, "convert_checkpoint", side_effect=lambda sd: sd),
        mock.patch.object(_comfy, "load_state_dict_guess_config", side_effect=_fake_guess),
        mock.patch.object(sd_vae, "apply_vae_reflective_padding", lambda _v: None),
        mock.patch.object(sd_vae, "load_vae_dict", side_effect=lambda *_a, **_kw: _fake_load()[0]),
        mock.patch.object(comfy.sd, "VAE", side_effect=_fake_vae_cls),
        mock.patch.object(role_loader, "load_diffusion_model", side_effect=_fake_role_diffusion),
        mock.patch.object(role_loader, "load_text_encoders", side_effect=_fake_role_te),
        mock.patch.object(role_loader, "load_vae", side_effect=lambda *_a, **_kw: _fake_vae_cls({"w": torch.zeros(2, 2)})),
        mock.patch.object(sd_text_encoder, "_load_sdxl_dual_clip", side_effect=_fake_dual_clip),
        mock.patch.object(sd_text_encoder.CheckpointTextEncoder, "_load_clip_from_checkpoint", _fake_ckpt_clip),
    ):
        with torch.inference_mode():
            p_unet = forge_loader._reload_checkpoint_unet("ckpt.safetensors", {"load_device": torch.device("cpu")})
            p_clip = forge_loader._reload_checkpoint_clip("ckpt.safetensors", {})
            p_vae = forge_loader._reload_checkpoint_vae("ckpt.safetensors", torch.device("cpu"))
            p_r_diff = role_loader._reload_role_diffusion_model("diff.safetensors", {})
            p_r_te = role_loader._reload_role_text_encoders(("te.safetensors",), None, {})
            p_r_vae = role_loader._reload_role_vae("vae.safetensors", None)
            p_ext_vae = sd_vae._reload_external_vae("vae.safetensors")
            p_dual_te = sd_text_encoder._reload_sdxl_extracted_dual_clip(("l.safetensors", "g.safetensors"), None)
            p_ext_te = sd_text_encoder._reload_checkpoint_extracted_clip("ckpt.safetensors")
            for patcher in (p_unet, p_clip, p_vae, p_r_diff, p_r_te, p_r_vae, p_ext_vae, p_dual_te, p_ext_te):
                assert patcher is not None and not any(param.requires_grad for param in patcher.model.parameters())


def check_quick_bar_hide_and_show_option():
    import gradio as gr
    from modules import shared
    from modules_forge import multigpu

    assert getattr(shared.opts, "multigpu_show_bar", None) is False
    saved_calls = []

    with mock.patch.object(multigpu, "visible_gpu_devices", return_value=[torch.device("cuda", 0)]):
        with gr.Blocks() as demo:
            dummy_text = gr.Textbox(visible=False)
            show_cb = gr.Checkbox(value=False)
            status_comp = gr.HTML("")
            settings = types.SimpleNamespace(
                quicksettings_names={},
                text_settings=dummy_text,
                component_dict={"multigpu_status": status_comp, "multigpu_show_bar": show_cb},
                run_settings_single=lambda v, key=None: (v, "{}"),
            )
            multigpu.create_quick_bar(settings)
            assert multigpu._quick_bar_accordion is not None
            assert multigpu._quick_bar_accordion.visible is False
            assert multigpu._quick_bar_hide_btn is not None
            assert multigpu._quick_bar_hide_btn.value == "Hide bar"

        try:
            shared.opts.set("multigpu_show_bar", True)
            with gr.Blocks() as demo2:
                dummy_text2 = gr.Textbox(visible=False)
                show_cb2 = gr.Checkbox(value=True)
                status_comp2 = gr.HTML("")
                settings2 = types.SimpleNamespace(
                    quicksettings_names={},
                    text_settings=dummy_text2,
                    component_dict={"multigpu_status": status_comp2, "multigpu_show_bar": show_cb2},
                    run_settings_single=lambda v, key=None: (v, "{}"),
                )
                multigpu.create_quick_bar(settings2)
                assert multigpu._quick_bar_accordion.visible is True
                multigpu.bind_demo(demo2, settings2)

            hide_fn = None
            for block_fn in demo2.fns.values():
                if any(t[0] == multigpu._quick_bar_hide_btn._id for t in (getattr(block_fn, "targets", None) or [])):
                    hide_fn = block_fn.fn
                    break
            assert hide_fn is not None
            with mock.patch.object(shared.opts, "save", side_effect=lambda path: saved_calls.append(path)):
                out = hide_fn()
                assert out[0]["visible"] is False
                assert out[2] is False
                assert shared.opts.multigpu_show_bar is False
                assert len(saved_calls) == 1
        finally:
            shared.opts.set("multigpu_show_bar", False)


def check_quantized_offload_under_inference_mode():
    import comfy.model_management
    import comfy.model_patcher
    import comfy.ops
    from modules_forge import forge_memory, multigpu, prompt_route

    forge_memory.install_cleanup_models_gc()

    class QuantShim(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros((2, 2), dtype=torch.float32), requires_grad=False)

        def _apply(self, fn, recurse=True):
            return comfy.ops._quantized_apply(self, fn, recurse)

    class ShimPatcher(comfy.model_patcher.ModelPatcher):
        def __init__(self, model):
            super().__init__(model, torch.device("cpu"), torch.device("cpu"))
            self.to_calls = 0

        def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
            self.to_calls += 1
            self.model.to(device_to)
            return super().partially_load(device_to, extra_memory, force_patch_weights=force_patch_weights)

    with torch.inference_mode(False):
        qmod = QuantShim()
    qpatcher = ShimPatcher(qmod)

    with torch.inference_mode(True):
        qmod_inf = QuantShim()
    qpatcher_inf = ShimPatcher(qmod_inf)

    seen_inf = {}

    class FakeClip:
        def __init__(self, mod):
            self.cond_stage_model = mod

        def tokenize(self, text):
            return {"g": [[(1, 1.0)]]}

        def encode_from_tokens_scheduled(self, tokens):
            seen_inf["encode"] = torch.is_inference_mode_enabled()
            self.cond_stage_model.to("cpu")
            return [[torch.zeros((1, 2)), {}]]

    with mock.patch.object(multigpu, "visible_gpu_devices", return_value=[torch.device("cuda", 0)]):
        with torch.inference_mode():
            comfy.model_management.load_models_gpu([qpatcher])
            prompt_route.encode(FakeClip(qmod), "literal", "test")
            assert qpatcher.to_calls >= 1
            assert seen_inf.get("encode") is False

            comfy.model_management.load_models_gpu([qpatcher_inf])
            prompt_route.encode(FakeClip(qmod_inf), "literal", "test")
            assert seen_inf.get("encode") is True
            assert qmod_inf.weight.is_inference() is True
            qmod_inf.to("cpu")

        for build_inf in (False, True):
            with torch.inference_mode(build_inf):
                vae_mod = torch.nn.Conv1d(2, 2, 1, dtype=torch.float16)
            vae_patcher = _fake_patcher("cuda:0", dtype=torch.float16)
            vae_patcher.model = vae_mod
            vae = types.SimpleNamespace(
                patcher=vae_patcher,
                first_stage_model=vae_mod,
                device=torch.device("cuda", 0),
                vae_dtype=torch.float16,
                working_dtypes=[torch.float32],
            )
            with torch.inference_mode():
                with mock.patch.object(comfy.model_management, "vae_dtype", return_value=torch.float32):
                    cpu_vae = multigpu.select_vae_device(vae, "CPU")
            assert cpu_vae.first_stage_model.weight.is_inference() is build_inf
            for fwd_inf in (False, True):
                with torch.inference_mode(fwd_inf), torch.no_grad():
                    out = cpu_vae.first_stage_model(torch.randn(1, 2, 4))
                    assert out.shape == (1, 2, 4)

    comfy.model_management.unload_all_models()


def check_release_dynamic_pins_and_component_unload():
    import comfy.model_management
    from modules import sd_vae, shared
    from modules_forge import forge_memory, forge_model, multigpu

    class FakeHostBuffer:
        def __init__(self):
            self.calls = []

        def truncate(self, offset, do_unregister=True):
            self.calls.append((offset, do_unregister))

    fake_hb = FakeHostBuffer()
    mods = []
    sizes = [1024, 1024, 2048]
    offsets = [0, 1024, 2048]
    stack = []
    for idx, (off, sz) in enumerate(zip(offsets, sizes)):
        m = torch.nn.Linear(2, 2)
        bal = [-idx, idx, m]
        m._pins = {
            "weights": {
                "pin": torch.empty(sz, dtype=torch.uint8),
                "registered": True,
                "stack_index": idx,
                "balancer_entry": bal,
            }
        }
        mods.append(m)
        stack.append((m, off))

    dev0 = torch.device("cuda", 0)
    dyn_model = types.SimpleNamespace(
        dynamic_pins={dev0: {"weights": (fake_hb, stack, [2], [4096], [3], {})}}
    )
    fake_patcher = _fake_patcher("cuda:0", dynamic=True)
    fake_patcher.model = dyn_model

    prev_total = comfy.model_management.TOTAL_PINNED_MEMORY
    try:
        comfy.model_management.TOTAL_PINNED_MEMORY = 4096
        with mock.patch.object(comfy.model_management, "sync_all_offload_streams"):
            freed = forge_memory.release_dynamic_pins(fake_patcher)
        assert freed == 4096
        assert fake_hb.calls == [(2048, True), (1024, True), (0, True)]
        assert comfy.model_management.TOTAL_PINNED_MEMORY == 0
        assert dyn_model.dynamic_pins[dev0]["weights"][3][0] == 0
        assert all(not m._pins["weights"]["registered"] and "pin" not in m._pins["weights"] for m in mods)
    finally:
        comfy.model_management.TOTAL_PINNED_MEMORY = prev_total

    cur_unet = _fake_patcher("cuda:0", dynamic=True)
    cur_clip_patcher = _fake_patcher("cuda:0", dynamic=True)
    cur_clip = types.SimpleNamespace(patcher=cur_clip_patcher, cond_stage_model=cur_clip_patcher.model)
    cur_clip.clone = lambda: types.SimpleNamespace(patcher=cur_clip.patcher, cond_stage_model=cur_clip.cond_stage_model, clone=cur_clip.clone)
    cur_vae_patcher = _fake_patcher("cuda:0", dynamic=True)
    cur_vae = types.SimpleNamespace(patcher=cur_vae_patcher, first_stage_model=torch.nn.Linear(2, 2), device=dev0, vae_dtype=torch.float16, working_dtypes=[torch.float32])

    class DummyNativeModel(forge_model.NativeModel):
        def __init__(self):
            self.forge_objects = types.SimpleNamespace(unet=cur_unet, clip=cur_clip, vae=cur_vae)
            self.forge_objects_original = self.forge_objects
            self.forge_objects_after_applying_lora = self.forge_objects
            self.load_settings = {}

    sd_model = DummyNativeModel()
    unloaded = []
    with mock.patch.object(multigpu, "visible_gpu_devices", return_value=[dev0, torch.device("cuda", 1)]), \
         mock.patch.dict(shared.opts.data, {"sd_unet_device": "Default", "sd_text_encoder_device": "CPU", "sd_vae_device": "CPU"}), \
         mock.patch.object(forge_memory, "unload_patcher", side_effect=lambda p: unloaded.append(p)), \
         mock.patch.object(sd_vae, "apply_vae_reflective_padding"):
        changed = multigpu.apply_component_devices(sd_model)
    assert changed is True
    assert cur_clip_patcher in unloaded and cur_vae_patcher in unloaded


def check_apply_component_devices_reapplies_attention():
    from modules import sd_models, shared
    from modules_forge import forge_loader, forge_model, multigpu

    dev0 = torch.device("cuda", 0)
    cur_unet = _fake_patcher("cuda:0")
    cur_unet.model.model_config = object()
    cur_unet.model_options = {"transformer_options": {"optimized_attention_override": "stale_ck"}}

    class DummyNative(forge_model.NativeModel):
        def __init__(self):
            self.forge_objects = types.SimpleNamespace(unet=cur_unet, clip=None, vae=None)
            self.forge_objects_original = self.forge_objects
            self.forge_objects_after_applying_lora = self.forge_objects
            self.load_settings = {}
            self.attention_kernel = "ck"

    sd_model = DummyNative()
    seen = []

    def fake_apply_override(unet):
        seen.append(("optimized_attention_override" in unet.model_options.get("transformer_options", {}), unet.load_device.type))
        unet.attention_kernel = "pytorch" if unet.load_device.type == "cpu" else "ck"

    with mock.patch.object(multigpu, "visible_gpu_devices", return_value=[dev0]), \
         mock.patch.dict(shared.opts.data, {"sd_unet_device": "CPU", "sd_text_encoder_device": "Default", "sd_vae_device": "Default"}), \
         mock.patch.object(forge_loader, "apply_attention_override", side_effect=fake_apply_override):
        changed = multigpu.apply_component_devices(sd_model)
    assert changed is True
    assert seen == [(False, "cpu")], seen
    assert sd_model.attention_kernel == "pytorch"


def check_native_model_retarget_syncs_and_drops_refs():
    import gc
    import weakref
    from modules import sd_text_encoder, shared
    from modules_forge import forge_loader, forge_model, multigpu

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)

    class FakeClipPatcher(FakePatcher):
        def __init__(self, device_str="cuda:0"):
            super().__init__(device_str)
            self.model = torch.nn.Linear(2, 2)
            self.patches = {}

        def add_callback_with_key(self, *args, **kwargs):
            return None

    class FakeClip:
        def __init__(self, patcher):
            self.patcher = patcher
            self.cond_stage_model = patcher.model

        def clone(self):
            return FakeClip(self.patcher)

    old_unet = _fake_patcher("cuda:0")
    old_diffusion_model = old_unet.model.diffusion_model
    old_clip_patcher = FakeClipPatcher("cuda:0")
    old_clip = FakeClip(old_clip_patcher)
    old_clip_mod = old_clip.cond_stage_model

    forge_objects = forge_loader.ForgeSD(old_unet, old_clip, None, None)
    sd_model = forge_model.NativeModel(types.SimpleNamespace(latent_channels=4), forge_objects)
    sd_model.load_settings = {}
    assert sd_model.model.diffusion_model is old_diffusion_model
    assert sd_model.cond_stage_model is old_clip

    old_unet_ref = weakref.ref(old_unet)
    old_diff_ref = weakref.ref(old_diffusion_model)
    old_clip_ref = weakref.ref(old_clip)
    old_clip_patcher_ref = weakref.ref(old_clip_patcher)
    old_clip_mod_ref = weakref.ref(old_clip_mod)

    deactivated = []

    class FakeActiveTE:
        def __init__(self, clip_model):
            self.clip_model = clip_model

        def deactivate(self):
            deactivated.append(self.clip_model)

    active_te = FakeActiveTE(old_clip)
    saved_te = sd_text_encoder.current_text_encoder
    try:
        sd_text_encoder.current_text_encoder = active_te
        del forge_objects, old_unet, old_diffusion_model, old_clip, old_clip_patcher, old_clip_mod

        with mock.patch.object(multigpu, "visible_gpu_devices", return_value=[dev0, dev1]), \
             mock.patch.object(multigpu, "_ACTIVE_PRIMARY_DEVICE", dev0), \
             mock.patch("comfy.model_management.get_torch_device", return_value=dev0), \
             mock.patch.dict(shared.opts.data, {"sd_unet_device": "gpu:1", "sd_text_encoder_device": "gpu:1", "sd_vae_device": "Default"}):
            changed = multigpu.apply_component_devices(sd_model)

        assert changed is True
        new_unet = sd_model.forge_objects.unet
        new_clip = sd_model.forge_objects.clip
        assert new_unet.load_device == dev1
        assert new_clip.patcher.load_device == dev1
        assert sd_model.model.diffusion_model is new_unet.model.diffusion_model
        assert sd_model.cond_stage_model is new_clip
        assert active_te.clip_model is new_clip

        active_te.deactivate()
        assert deactivated == [new_clip]
        del new_unet, new_clip
        deactivated.clear()
        gc.collect()

        assert old_diff_ref() is None
        assert old_unet_ref() is None
        assert old_clip_ref() is None
        assert old_clip_patcher_ref() is None
        assert old_clip_mod_ref() is None

        # Classic model with separate TE also updates current_text_encoder.clip_model
        classic_unet = _fake_patcher("cuda:0")
        classic_clip = FakeClip(FakeClipPatcher("cuda:0"))
        classic_objects = forge_loader.ForgeSD(classic_unet, classic_clip, None, None)
        classic_model = types.SimpleNamespace(
            forge_objects=classic_objects,
            forge_objects_original=classic_objects.shallow_copy(),
            forge_objects_after_applying_lora=classic_objects.shallow_copy(),
            model=types.SimpleNamespace(diffusion_model=classic_unet.model.diffusion_model),
            cond_stage_model=object(),
            load_settings={},
        )
        classic_te = FakeActiveTE(classic_clip)
        sd_text_encoder.current_text_encoder = classic_te
        with mock.patch.object(multigpu, "visible_gpu_devices", return_value=[dev0, dev1]), \
             mock.patch.object(multigpu, "_ACTIVE_PRIMARY_DEVICE", dev0), \
             mock.patch("comfy.model_management.get_torch_device", return_value=dev0), \
             mock.patch.object(forge_loader, "rebuild_classic_clip_wrappers") as rebuild_mock, \
             mock.patch.dict(shared.opts.data, {"sd_unet_device": "Default", "sd_text_encoder_device": "gpu:1", "sd_vae_device": "Default"}):
            classic_changed = multigpu.apply_component_devices(classic_model)
        assert classic_changed is True
        assert rebuild_mock.call_count == 1
        assert classic_te.clip_model is classic_model.forge_objects.clip
        assert classic_te.clip_model is not classic_clip
    finally:
        sd_text_encoder.current_text_encoder = saved_te


def check_inference_mode_preserves_classic_and_ordinary_models():
    import torch.nn.functional as F
    import comfy.model_management
    import comfy.model_patcher
    import comfy.ops
    import comfy.quant_ops
    from modules_forge import forge_memory, native_pipeline, sampling_host

    forge_memory.install_cleanup_models_gc()

    class MovingPatcher(comfy.model_patcher.ModelPatcher):
        def __init__(self, model, load_dtype, unload_dtype):
            super().__init__(model, torch.device("cpu"), torch.device("cpu"))
            self._load_dtype = load_dtype
            self._unload_dtype = unload_dtype

        def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
            if self._load_dtype is not None:
                self.model.to(device=device_to, dtype=self._load_dtype)
            return super().partially_load(device_to, extra_memory, force_patch_weights=force_patch_weights)

        def detach(self, unpatch_all=True):
            if self._unload_dtype is not None:
                self.model.to(dtype=self._unload_dtype)
            else:
                self.model.to("cpu")
            return super().detach(unpatch_all=unpatch_all)

    class QuantModule(torch.nn.Module):
        def __init__(self, qt):
            super().__init__()
            self.weight = torch.nn.Parameter(qt, requires_grad=False)

        def _apply(self, fn, recurse=True):
            return comfy.ops._quantized_apply(self, fn, recurse)

    class FakeVAE:
        def __init__(self, conv, patcher):
            self.first_stage_model = conv
            self.patcher = patcher

        def decode(self, latent):
            comfy.model_management.load_models_gpu([self.patcher])
            w = self.first_stage_model.weight[:, :, -1:, :, :]
            return F.conv3d(latent.to(dtype=w.dtype), w)

    with torch.inference_mode(True):
        lin_inf = torch.nn.Linear(4, 4)
        conv_inf = torch.nn.Conv3d(2, 2, (2, 1, 1))
    with torch.inference_mode(False):
        qt = comfy.quant_ops.QuantizedTensor.from_float(torch.randn(4, 4, dtype=torch.bfloat16), "TensorCoreFP8Layout")
        qmod_ord = QuantModule(qt)

    lin_patcher = MovingPatcher(lin_inf, torch.bfloat16, torch.float32)
    conv_patcher = MovingPatcher(conv_inf, torch.bfloat16, torch.float32)
    q_patcher = MovingPatcher(qmod_ord, None, None)

    def _fake_executor(model, noise_shape, conds, **kwargs):
        comfy.model_management.load_models_gpu([model])
        return model.model, conds, []

    try:
        # 1. native_prepare_sampling on an inference Linear preserves is_inference and F.linear
        for caller_inf in (False, True):
            with torch.inference_mode(caller_inf):
                sampling_host.native_prepare_sampling(_fake_executor, lin_patcher, [1, 4, 8, 8], {}, model_options={})
            assert lin_inf.weight.is_inference() is True
            for fwd_inf in (False, True):
                with torch.inference_mode(fwd_inf), torch.no_grad():
                    out = F.linear(torch.randn(2, 4, dtype=lin_inf.weight.dtype), lin_inf.weight, lin_inf.bias)
                    assert out.shape == (2, 4)

        # 2. native_pipeline.decode on an inference Conv3d VAE succeeds under both caller modes
        fake_vae = FakeVAE(conv_inf, conv_patcher)
        for caller_inf in (True, False):
            with torch.inference_mode(caller_inf):
                decoded = native_pipeline.decode(fake_vae, torch.randn(1, 2, 2, 2, 2))
            assert conv_inf.weight.is_inference() is True
            assert decoded.shape[1] == 2

        # 3. Simultaneous ordinary QuantizedTensor + inference Linear unload under inference_mode(True)
        with torch.inference_mode(True):
            comfy.model_management.load_models_gpu([q_patcher])
            comfy.model_management.load_models_gpu([lin_patcher])
            comfy.model_management.unload_all_models()
        assert qmod_ord.weight.is_inference() is False
        assert lin_inf.weight.is_inference() is True
        with torch.inference_mode(True):
            out = F.linear(torch.randn(2, 4, dtype=lin_inf.weight.dtype), lin_inf.weight, lin_inf.bias)
            assert out.shape == (2, 4)
    finally:
        with torch.inference_mode(False), torch.no_grad():
            comfy.model_management.current_loaded_models.clear()


def check_retarget_clears_dual_expert_and_anima38b_cache():
    from modules import shared
    from modules_forge import anima38b, forge_loader, forge_memory, multigpu

    dev0, dev1 = torch.device("cuda:0"), torch.device("cuda:1")
    unet = _fake_patcher("cuda:0")
    dual_patcher = _fake_patcher("cuda:0")

    class _RetargetClipPatcher(FakePatcher):
        def __init__(self, dev_str):
            super().__init__(dev_str)
            self.model = torch.nn.Linear(2, 2)
            self.patches = {}

        def add_callback_with_key(self, *args, **kwargs):
            return None

    class _RetargetClip:
        def __init__(self, patcher):
            self.patcher = patcher
            self.cond_stage_model = patcher.model

        def clone(self):
            return _RetargetClip(self.patcher)

    clip = _RetargetClip(_RetargetClipPatcher("cuda:0"))
    objs = forge_loader.ForgeSD(unet, clip, None, None)
    sd_model = types.SimpleNamespace(
        forge_objects=objs,
        forge_objects_original=objs.shallow_copy(),
        forge_objects_after_applying_lora=objs.shallow_copy(),
        model=types.SimpleNamespace(diffusion_model=unet.model.diffusion_model),
        cond_stage_model=clip,
        load_settings={},
        _dual_expert_cache=(("key",), dual_patcher),
    )

    unloaded = []
    orig_unload = forge_memory.unload_patcher

    def spy_unload(p):
        unloaded.append(p)
        return orig_unload(p)

    # 1. UNet retarget unloads & clears _dual_expert_cache without calling anima38b.clear_cache
    with mock.patch.object(multigpu, "visible_gpu_devices", return_value=[dev0, dev1]), \
         mock.patch.object(multigpu, "_ACTIVE_PRIMARY_DEVICE", dev0), \
         mock.patch("comfy.model_management.get_torch_device", return_value=dev0), \
         mock.patch("comfy.model_management.text_encoder_device", return_value=dev0), \
         mock.patch.object(forge_memory, "unload_patcher", side_effect=spy_unload), \
         mock.patch.object(anima38b, "clear_cache") as clear_anima_mock, \
         mock.patch.dict(shared.opts.data, {"sd_unet_device": "gpu:1", "sd_text_encoder_device": "Default", "sd_vae_device": "Default"}):
        changed_unet = multigpu.apply_component_devices(sd_model)
    assert changed_unet is True
    assert dual_patcher in unloaded
    assert sd_model._dual_expert_cache is None
    assert clear_anima_mock.call_count == 0

    # 2. TE retarget calls anima38b.clear_cache() without touching _dual_expert_cache
    keep_dual = (("keep",), _fake_patcher("cuda:1"))
    sd_model._dual_expert_cache = keep_dual
    with mock.patch.object(multigpu, "visible_gpu_devices", return_value=[dev0, dev1]), \
         mock.patch.object(multigpu, "_ACTIVE_PRIMARY_DEVICE", dev0), \
         mock.patch("comfy.model_management.get_torch_device", return_value=dev0), \
         mock.patch("comfy.model_management.text_encoder_device", return_value=dev0), \
         mock.patch.object(forge_loader, "rebuild_classic_clip_wrappers"), \
         mock.patch.object(anima38b, "clear_cache") as clear_anima_mock2, \
         mock.patch.dict(shared.opts.data, {"sd_unet_device": "gpu:1", "sd_text_encoder_device": "gpu:1", "sd_vae_device": "Default"}):
        changed_te = multigpu.apply_component_devices(sd_model)
    assert changed_te is True
    assert clear_anima_mock2.call_count == 1
    assert sd_model._dual_expert_cache is keep_dual


def check_cublas_ops_guards():
    import contextlib
    import inspect
    from modules_forge import bootstrap

    assert not torch.cuda.is_initialized()

    # 1. Missing cublas_ops no-ops cleanly without initializing CUDA.
    with mock.patch.dict(sys.modules, {"cublas_ops": None}):
        assert bootstrap.install_cublas_ops_guards() is False
    assert not torch.cuda.is_initialized()

    shapes = [
        ((1, 320), (1280, 320)),     # SDXL time_embed.0 (in % 256 != 0)
        ((1, 128), (62, 128)),       # in < 256 and out % 4 == 2
        ((1, 1, 320), (1283, 320)),  # 3D and out % 4 == 3
    ]

    # 2. If real cublas_ops is installed in this venv, verify bootstrap already guarded it.
    try:
        import cublas_ops as real_cublas_ops
    except (ImportError, OSError):
        real_cublas_ops = None

    if real_cublas_ops is not None:
        assert getattr(real_cublas_ops.hgemv_simt, "_reforge_cublas_guard", False) is True
        assert getattr(real_cublas_ops._simt_hgemv, "_reforge_cublas_guard", False) is True
        assert getattr(real_cublas_ops._cublas_hgemm_axbT, "_reforge_cublas_guard", False) is True
        before = (
            real_cublas_ops.hgemv_simt,
            real_cublas_ops._simt_hgemv,
            real_cublas_ops._cublas_hgemm_axbT,
        )
        assert bootstrap.install_cublas_ops_guards() is True
        assert (
            real_cublas_ops.hgemv_simt,
            real_cublas_ops._simt_hgemv,
            real_cublas_ops._cublas_hgemm_axbT,
        ) == before
        assert not torch.cuda.is_initialized()

        gen = torch.Generator().manual_seed(1234)
        for vec_shape, mat_shape in shapes:
            vec = torch.randn(vec_shape, generator=gen, dtype=torch.float32)
            mat = torch.randn(mat_shape, generator=gen, dtype=torch.float32)
            ref = torch.nn.functional.linear(vec, mat, None)
            assert torch.equal(real_cublas_ops.hgemv_simt(vec, mat), ref)
            assert torch.equal(real_cublas_ops.hgemv_simt(vec, mat, block_dim_x=32), ref)
            assert torch.equal(real_cublas_ops._simt_hgemv(mat, vec.reshape(-1, 1)), ref.reshape(-1, 1))

    # 3. Synthetic cublas_ops module: verify idempotency, exact F.linear parity,
    #    non-invocation of broken _simt_hgemv, and _cublas_hgemm_axbT CUDAGuard behavior.
    fake_mod = types.ModuleType("cublas_ops")
    broken_simt_calls = []

    def broken_simt_hgemv(mat, vec, block_dim_x=32, block_dim_y=4):
        broken_simt_calls.append((mat.shape, vec.shape))
        raise AssertionError("original broken _simt_hgemv must not be invoked")

    def orig_hgemv_simt(vec, mat, block_dim_x=32):
        prev_dims = vec.shape[:-1]
        return fake_mod._simt_hgemv(mat, vec.view(-1, 1), block_dim_x=block_dim_x).view(*prev_dims, -1)

    hgemm_calls = []

    def orig_hgemm_axbT(a, b):
        hgemm_calls.append((a, b))
        return "hgemm-ok"

    fake_mod._simt_hgemv = broken_simt_hgemv
    fake_mod.hgemv_simt = orig_hgemv_simt
    fake_mod._cublas_hgemm_axbT = orig_hgemm_axbT

    with mock.patch.dict(sys.modules, {"cublas_ops": fake_mod}):
        assert bootstrap.install_cublas_ops_guards() is True
        patched_triplet = (fake_mod.hgemv_simt, fake_mod._simt_hgemv, fake_mod._cublas_hgemm_axbT)
        assert bootstrap.install_cublas_ops_guards() is True
        assert (fake_mod.hgemv_simt, fake_mod._simt_hgemv, fake_mod._cublas_hgemm_axbT) == patched_triplet
        assert not torch.cuda.is_initialized()

        sig = inspect.signature(fake_mod.hgemv_simt)
        assert list(sig.parameters.keys()) == ["vec", "mat", "block_dim_x"]
        assert sig.parameters["block_dim_x"].default == 32

        gen = torch.Generator().manual_seed(4321)
        for vec_shape, mat_shape in shapes:
            vec = torch.randn(vec_shape, generator=gen, dtype=torch.float32)
            mat = torch.randn(mat_shape, generator=gen, dtype=torch.float32)
            ref = torch.nn.functional.linear(vec, mat, None)
            assert torch.equal(fake_mod.hgemv_simt(vec, mat), ref)
            assert torch.equal(fake_mod.hgemv_simt(vec, mat, block_dim_x=32), ref)
            assert torch.equal(fake_mod._simt_hgemv(mat, vec.reshape(-1, 1)), ref.reshape(-1, 1))
            # Direct torch.ops.cublas_ops_ext.hgemv_simt dispatch hits orig_hgemv_simt -> fake_mod._simt_hgemv.
            assert torch.equal(orig_hgemv_simt(vec, mat), ref)
        assert broken_simt_calls == []

        entered_devices = []

        @contextlib.contextmanager
        def fake_cuda_device(dev):
            entered_devices.append(dev)
            yield

        dev0 = torch.device("cuda", 0)
        dev1 = torch.device("cuda", 1)
        w1 = types.SimpleNamespace(device=dev1)
        x1 = types.SimpleNamespace(device=dev1)
        w0 = types.SimpleNamespace(device=dev0)
        x0 = types.SimpleNamespace(device=dev0)

        with mock.patch.object(torch.cuda, "is_initialized", return_value=True), \
             mock.patch.object(torch.cuda, "current_device", return_value=0), \
             mock.patch.object(torch.cuda, "device", side_effect=fake_cuda_device):
            assert fake_mod._cublas_hgemm_axbT(w1, x1) == "hgemm-ok"
            assert entered_devices == [dev1]
            assert hgemm_calls == [(w1, x1)]

            entered_devices.clear()
            hgemm_calls.clear()
            assert fake_mod._cublas_hgemm_axbT(w0, x0) == "hgemm-ok"
            assert entered_devices == []
            assert hgemm_calls == [(w0, x0)]

        entered_devices.clear()
        hgemm_calls.clear()
        with mock.patch.object(torch.cuda, "is_initialized", return_value=False), \
             mock.patch.object(torch.cuda, "current_device", side_effect=AssertionError("must not query current_device when uninitialized")), \
             mock.patch.object(torch.cuda, "device", side_effect=fake_cuda_device):
            assert fake_mod._cublas_hgemm_axbT(w1, x1) == "hgemm-ok"
            assert entered_devices == []
            assert hgemm_calls == [(w1, x1)]


def check_te_shard_load_settings_and_reload_on_devices_and_ratio_change():
    """Changing multigpu_shard_devices or multigpu_tp_balance while TE sharding is active must trigger reload."""
    from modules import initialize_util, script_callbacks, sd_models, shared, ui_tempdir
    from modules_forge import attention_kernel, forge_loader, multigpu, role_loader, unlocked_fp32_linear, vae_nan

    m = types.SimpleNamespace(filename="test.safetensors")

    def _snapshot():
        return dict(
            multigpu.load_settings(),
            sd_unet_dtype=forge_loader.unet_dtype_option(),
            sd_text_encoder=getattr(shared.opts, "sd_text_encoder", "Automatic"),
            sd_text_encoder_dtype=forge_loader.text_encoder_dtype_option(),
            sd_vae_dtype=forge_loader.vae_dtype_option(),
            attention_kernel=attention_kernel.option(),
        )

    # Verify configure_opts_onchange registers all three TE shard setting keys.
    registered_keys = []
    with mock.patch.object(shared.opts, "onchange", side_effect=lambda k, *_a, **_kw: registered_keys.append(k)), \
         mock.patch.object(vae_nan, "sync_disable_mmap", return_value=None), \
         mock.patch.object(vae_nan, "sync_upcast_attn", return_value=None), \
         mock.patch.object(unlocked_fp32_linear, "sync_from_opts", return_value=None), \
         mock.patch.object(script_callbacks, "on_app_started", return_value=None), \
         mock.patch.object(ui_tempdir, "on_tmpdir_changed", return_value=None):
        initialize_util.configure_opts_onchange()
    for key in (
        "multigpu_te_shard_mode",
        "multigpu_shard_devices",
        "multigpu_tp_balance",
        "multigpu_vram_pool_reserve_mb",
        "multigpu_cpu_offload_mode",
        "multigpu_max_vram_per_gpu_gb",
    ):
        assert key in registered_keys, f"{key} missing from configure_opts_onchange registrations"

    assert multigpu.normalize_vram_pool_reserve_mb(512) == 512
    assert multigpu.normalize_vram_pool_reserve_mb(512.0) == 512
    assert multigpu.normalize_vram_pool_reserve_mb("512") == 512
    assert multigpu.normalize_vram_pool_reserve_mb("512.0") == 512
    assert multigpu.normalize_vram_pool_reserve_mb(-64) == 0
    assert multigpu.normalize_vram_pool_reserve_mb(None) == 512
    assert multigpu.normalize_vram_pool_reserve_mb("invalid") == 512

    with mock.patch.object(multigpu, "has_gpu", return_value=True), \
         mock.patch.object(multigpu, "is_available", return_value=True), \
         mock.patch.object(multigpu, "active_primary_device", return_value=torch.device("meta:0")), \
         mock.patch.object(role_loader, "native_diffusion_model", return_value=None), \
         mock.patch.object(sd_models.model_data, "sd_model", m), \
         mock.patch.object(role_loader, "is_incomplete_multi_te_selection", return_value=False), \
         mock.patch.object(initialize_util, "reload_loaded_model_weights", return_value="reloaded"):
        with mock.patch.dict(
            shared.opts.data,
            dict(
                multigpu_te_shard_mode="Pipeline Parallel",
                multigpu_shard_devices="gpu:0,gpu:1",
                multigpu_tp_balance="2:1",
                multigpu_vram_pool_reserve_mb=512,
            ),
        ):
            m.load_settings = _snapshot()
            assert m.load_settings.get("multigpu_vram_pool_reserve_mb") == 512
            assert sd_models.load_settings_changed(m) is None
            assert initialize_util.reload_model_for_te_shard_change() is None

            # Equivalent reserve representations must not trigger spurious reload.
            shared.opts.data["multigpu_vram_pool_reserve_mb"] = "512.0"
            assert _snapshot() == m.load_settings
            assert sd_models.load_settings_changed(m) is None
            assert initialize_util.reload_model_for_te_shard_change() is None

            # Changing PP reserve while TE PP is active must invalidate & trigger reload.
            shared.opts.data["multigpu_vram_pool_reserve_mb"] = 4096
            assert _snapshot() != m.load_settings
            reason_res = sd_models.load_settings_changed(m)
            assert reason_res is not None and "multigpu_vram_pool_reserve_mb" in reason_res
            assert initialize_util.reload_model_for_te_shard_change() == "reloaded"
            shared.opts.data["multigpu_vram_pool_reserve_mb"] = 512
            m.load_settings = _snapshot()

            # Changing PP reserve while TE Auto is active must invalidate & trigger reload.
            shared.opts.data["multigpu_te_shard_mode"] = "Auto"
            m.load_settings = _snapshot()
            assert m.load_settings.get("multigpu_vram_pool_reserve_mb") == 512
            assert sd_models.load_settings_changed(m) is None
            shared.opts.data["multigpu_vram_pool_reserve_mb"] = 4096
            assert _snapshot() != m.load_settings
            reason_auto_res = sd_models.load_settings_changed(m)
            assert reason_auto_res is not None and "multigpu_vram_pool_reserve_mb" in reason_auto_res
            assert initialize_util.reload_model_for_te_shard_change() == "reloaded"
            shared.opts.data["multigpu_vram_pool_reserve_mb"] = 512
            shared.opts.data["multigpu_te_shard_mode"] = "Pipeline Parallel"
            m.load_settings = _snapshot()

            # Changing shard devices while TE PP is active must invalidate & trigger reload.
            shared.opts.data["multigpu_shard_devices"] = "gpu:0,gpu:2"
            assert _snapshot() != m.load_settings
            reason_dev = sd_models.load_settings_changed(m)
            assert reason_dev is not None and "multigpu_shard_devices" in reason_dev
            assert initialize_util.reload_model_for_te_shard_change() == "reloaded"

            # Switching TE PP -> TP must invalidate & trigger reload.
            shared.opts.data["multigpu_te_shard_mode"] = "Tensor Parallel"
            reason_mode = sd_models.load_settings_changed(m)
            assert reason_mode is not None and "multigpu_te_shard_mode" in reason_mode
            assert initialize_util.reload_model_for_te_shard_change() == "reloaded"

            # Changing PP reserve while TE TP is active must stay a no-op (TP does not use PP reserve).
            m.load_settings = _snapshot()
            assert "multigpu_vram_pool_reserve_mb" not in m.load_settings
            shared.opts.data["multigpu_vram_pool_reserve_mb"] = 4096
            assert _snapshot() == m.load_settings
            assert sd_models.load_settings_changed(m) is None
            assert initialize_util.reload_model_for_te_shard_change() is None
            shared.opts.data["multigpu_vram_pool_reserve_mb"] = 512

            # Changing TP ratio while TE TP is active must invalidate & trigger reload.
            m.load_settings = _snapshot()
            assert sd_models.load_settings_changed(m) is None
            shared.opts.data["multigpu_tp_balance"] = "1:2"
            assert _snapshot() != m.load_settings
            reason_bal = sd_models.load_settings_changed(m)
            assert reason_bal is not None and "multigpu_tp_balance" in reason_bal
            assert initialize_util.reload_model_for_te_shard_change() == "reloaded"

            # When TE sharding is Off, changing shard devices / TP ratio / PP reserve must NOT reload the checkpoint.
            shared.opts.data["multigpu_te_shard_mode"] = "Off"
            m.load_settings = _snapshot()
            assert "multigpu_vram_pool_reserve_mb" not in m.load_settings
            shared.opts.data["multigpu_shard_devices"] = "gpu:0,gpu:1"
            shared.opts.data["multigpu_tp_balance"] = "2:1"
            shared.opts.data["multigpu_vram_pool_reserve_mb"] = 4096
            assert _snapshot() == m.load_settings
            assert sd_models.load_settings_changed(m) is None
            assert initialize_util.reload_model_for_te_shard_change() is None


def check_multigpu_compile_intent_attention_and_session_ownership():
    """Verify resolve_attention_kernel precedence, _has_compile_intent across wrapper types, and weak-free session tokens."""
    import gc
    import weakref
    from modules import shared
    from modules_forge import multigpu, pipeline_parallel, torch_compile as tc, tp_sharding

    # 1. resolve_attention_kernel precedence: sd_model > unet > sharded > parent > non-Automatic Settings
    p_parent = _fake_patcher("cpu")
    p_parent.attention_kernel = "sage"
    p_child = _fake_patcher("cpu")
    p_child.parent = p_parent
    sd_none = types.SimpleNamespace()
    sd_flash = types.SimpleNamespace(attention_kernel="flash")
    with mock.patch.dict(shared.opts.data, {"attention_kernel": "Automatic"}):
        assert tc.resolve_attention_kernel(sd_model=sd_flash, unet=p_child) == "flash"
        assert tc.resolve_attention_kernel(sd_model=sd_none, unet=p_child) == "sage"
        assert tc.resolve_attention_kernel(sd_model=sd_none, unet=_fake_patcher("cpu")) is None
    with mock.patch.dict(shared.opts.data, {"attention_kernel": "sage"}):
        assert tc.resolve_attention_kernel(sd_model=sd_none, unet=_fake_patcher("cpu")) == "sage"
        # Explicit fallback recorded on patcher must take precedence over Settings
        p_fb = _fake_patcher("cpu")
        p_fb.attention_kernel = "pytorch"
        assert tc.resolve_attention_kernel(sd_model=sd_none, unet=p_fb) == "pytorch"

    # 2. _has_compile_intent recognizes CompiledApplyModel, CompiledPPStages, CompiledTPRanks, and capable+wanted
    u_plain = _fake_patcher("cpu")
    u_pp = _fake_patcher("cpu")
    u_pp.model_options = {tc._PP_COMPILE_META_KEY: tc.CompiledPPStages(None, False)}
    u_tp = _fake_patcher("cpu")
    u_tp.model_options = {tc._TP_COMPILE_META_KEY: tc.CompiledTPRanks(None, False)}
    with mock.patch.dict(shared.opts.data, {"torch_compile": "Command line"}):
        assert multigpu._has_compile_intent(None, u_plain) is False
        assert multigpu._has_compile_intent(None, u_pp) is True
        assert multigpu._has_compile_intent(None, u_tp) is True
        assert multigpu._has_compile_intent(None, u_plain, prev_state={"patcher": u_tp}) is True
        assert multigpu._has_compile_intent(types.SimpleNamespace(run_eager=True), u_tp) is False
    with mock.patch.dict(shared.opts.data, {"torch_compile": "off"}):
        assert multigpu._has_compile_intent(None, u_tp) is False
    tc.mark(u_plain, True)
    with mock.patch.dict(shared.opts.data, {"torch_compile": "on"}):
        assert multigpu._has_compile_intent(None, u_plain) is True

    # 3. Session ownership tokens on PPExecutor / TPModelWrapper never pin retired patchers
    dummy_plan = types.SimpleNamespace(stage_devices=[torch.device("cpu")], stage_ranges=[(0, 1)], family="flux")
    ex = pipeline_parallel.PPExecutor(dummy_plan, types.SimpleNamespace())
    dummy_tp = tp_sharding.TPModelWrapper(
        torch.nn.Linear(2, 2),
        [torch.nn.Linear(2, 2)],
        types.SimpleNamespace(devices=[torch.device("cpu")], world_size=1),
        types.SimpleNamespace(family="flux", device_bytes={}),
    )

    class _DummyPatcher:
        pass

    p1 = _DummyPatcher()
    p2 = _DummyPatcher()
    wr1 = weakref.ref(p1)
    assert ex.is_session_owner(p1) is True  # unclaimed (gen==0)
    ex.claim_session(p1)
    dummy_tp.claim_session(p1)
    assert ex.is_session_owner(p1) is True and ex.is_session_owner(p2) is False
    assert dummy_tp.is_session_owner(p1) is True and dummy_tp.is_session_owner(p2) is False
    ex.claim_session(p2)
    dummy_tp.claim_session(p2)
    assert ex.is_session_owner(p1) is False and ex.is_session_owner(p2) is True
    assert dummy_tp.is_session_owner(p1) is False and dummy_tp.is_session_owner(p2) is True
    del p1
    gc.collect()
    assert wr1() is None


def check_cpu_offload_options_normalizers_wants_classic_and_te_reload():
    """Verify MultiGPU CPU offload parsers, wants_classic_patcher Dynamic VRAM preservation, and TE reload triggers."""
    from modules import initialize_util, script_callbacks, sd_models, shared, ui_tempdir
    from modules_forge import forge_loader, multigpu, role_loader, unlocked_fp32_linear, vae_nan

    GIB = 1024 ** 3

    # 1. normalize_cpu_offload_mode
    assert multigpu.normalize_cpu_offload_mode("Auto (Overflow to CPU)") == "auto"
    assert multigpu.normalize_cpu_offload_mode("auto") == "auto"
    assert multigpu.normalize_cpu_offload_mode("") == "auto"
    assert multigpu.normalize_cpu_offload_mode(None) == "auto"
    assert multigpu.normalize_cpu_offload_mode(True) == "auto"
    assert multigpu.normalize_cpu_offload_mode("Off (GPUs Only)") == "off"
    assert multigpu.normalize_cpu_offload_mode("off") == "off"
    assert multigpu.normalize_cpu_offload_mode("gpu_only") == "off"
    assert multigpu.normalize_cpu_offload_mode(False) == "off"
    assert multigpu.normalize_cpu_offload_mode("Force Hybrid (GPUs + CPU Budget)") == "force_hybrid"
    assert multigpu.normalize_cpu_offload_mode("force_hybrid") == "force_hybrid"
    assert multigpu.normalize_cpu_offload_mode("hybrid") == "force_hybrid"
    assert multigpu.normalize_cpu_offload_mode("unknown-token") == "auto"

    # 2. parse_max_vram_per_gpu_bytes & normalize_max_vram_per_gpu_option
    for empty_val in ("", "  ", None, False, 0, "0", "0.0", "0, 0", "auto", "none", "default"):
        assert multigpu.parse_max_vram_per_gpu_bytes(empty_val) is None, empty_val
        assert multigpu.parse_max_vram_per_gpu_bytes(empty_val, num_devices=2) is None, empty_val
        assert multigpu.normalize_max_vram_per_gpu_option(empty_val) == "", empty_val

    assert multigpu.parse_max_vram_per_gpu_bytes("12") == [12 * GIB]
    assert multigpu.parse_max_vram_per_gpu_bytes(12, num_devices=2) == [12 * GIB, 12 * GIB]
    assert multigpu.parse_max_vram_per_gpu_bytes("12.5", num_devices=3) == [int(12.5 * GIB)] * 3
    assert multigpu.parse_max_vram_per_gpu_bytes("20,10") == [20 * GIB, 10 * GIB]
    assert multigpu.parse_max_vram_per_gpu_bytes("20, 10", num_devices=2) == [20 * GIB, 10 * GIB]
    assert multigpu.parse_max_vram_per_gpu_bytes("20, 10", num_devices=3) == [20 * GIB, 10 * GIB, None]
    assert multigpu.parse_max_vram_per_gpu_bytes("20, 0", num_devices=2) == [20 * GIB, None]
    assert multigpu.parse_max_vram_per_gpu_bytes("20, 10, 8", num_devices=2) == [20 * GIB, 10 * GIB]

    for bad_val in ("abc", "-5", "20,abc", "20,-1", "nan", "inf", "-inf"):
        assert multigpu.parse_max_vram_per_gpu_bytes(bad_val) is None, bad_val
        assert multigpu.parse_max_vram_per_gpu_bytes(bad_val, num_devices=2) is None, bad_val
        assert multigpu.normalize_max_vram_per_gpu_option(bad_val) == "", bad_val

    assert multigpu.normalize_max_vram_per_gpu_option("12") == "12"
    assert multigpu.normalize_max_vram_per_gpu_option("12.0") == "12"
    assert multigpu.normalize_max_vram_per_gpu_option("20.0, 10") == "20,10"
    assert multigpu.normalize_max_vram_per_gpu_option("20, 0") == "20,0"

    # 3. wants_classic_patcher preserves Dynamic VRAM for Tier 2 / TE PP / TE Auto under auto & force_hybrid
    with mock.patch.object(multigpu, "is_available", return_value=True):
        with mock.patch.dict(shared.opts.data, {"multigpu_cpu_offload_mode": "Auto (Overflow to CPU)"}):
            for shard_mode, expected in (
                ("Off", False),
                ("Auto (Overflow + Speed)", False),
                ("Auto (Overflow Only)", False),
                ("Virtual VRAM Pool (Tier 1)", False),
                ("Pipeline Parallel (Tier 2)", False),
                ("Tensor Parallel (Tier 3)", True),
            ):
                shared.opts.data["multigpu_shard_mode"] = shard_mode
                assert multigpu.wants_classic_patcher("diffusion") is expected, shard_mode
            for te_mode, expected in (
                ("Off", False),
                ("Auto", False),
                ("Pipeline Parallel", False),
                ("Tensor Parallel", True),
            ):
                shared.opts.data["multigpu_te_shard_mode"] = te_mode
                assert multigpu.wants_classic_patcher("text_encoder") is expected, te_mode

        with mock.patch.dict(shared.opts.data, {"multigpu_cpu_offload_mode": "Force Hybrid (GPUs + CPU Budget)"}):
            for shard_mode in ("Pipeline Parallel (Tier 2)", "Tensor Parallel (Tier 3)"):
                shared.opts.data["multigpu_shard_mode"] = shard_mode
                assert multigpu.wants_classic_patcher("diffusion") is False, shard_mode
            for te_mode in ("Auto", "Pipeline Parallel", "Tensor Parallel"):
                shared.opts.data["multigpu_te_shard_mode"] = te_mode
                assert multigpu.wants_classic_patcher("text_encoder") is False, te_mode

        with mock.patch.dict(shared.opts.data, {"multigpu_cpu_offload_mode": "Off (GPUs Only)"}):
            shared.opts.data["multigpu_shard_mode"] = "Pipeline Parallel (Tier 2)"
            assert multigpu.wants_classic_patcher("diffusion") is True
            shared.opts.data["multigpu_shard_mode"] = "Tensor Parallel (Tier 3)"
            assert multigpu.wants_classic_patcher("diffusion") is True
            shared.opts.data["multigpu_te_shard_mode"] = "Pipeline Parallel"
            assert multigpu.wants_classic_patcher("text_encoder") is True
            shared.opts.data["multigpu_te_shard_mode"] = "Auto"
            assert multigpu.wants_classic_patcher("text_encoder") is True

    # 4. opts.onchange registration + load_settings / load_settings_changed / reload_model_for_te_shard_change
    registered_keys = []
    with mock.patch.object(shared.opts, "onchange", side_effect=lambda k, *_a, **_kw: registered_keys.append(k)), \
         mock.patch.object(vae_nan, "sync_disable_mmap", return_value=None), \
         mock.patch.object(vae_nan, "sync_upcast_attn", return_value=None), \
         mock.patch.object(unlocked_fp32_linear, "sync_from_opts", return_value=None), \
         mock.patch.object(script_callbacks, "on_app_started", return_value=None), \
         mock.patch.object(ui_tempdir, "on_tmpdir_changed", return_value=None):
        initialize_util.configure_opts_onchange()
    assert "multigpu_cpu_offload_mode" in registered_keys
    assert "multigpu_max_vram_per_gpu_gb" in registered_keys

    def _snapshot():
        return {
            "sd_unet_dtype": forge_loader.unet_dtype_option(),
            "attention_kernel": getattr(shared.opts, "attention_kernel", "Automatic"),
            "sd_text_encoder": getattr(shared.opts, "sd_text_encoder", "Automatic"),
            "sd_text_encoder_dtype": forge_loader.text_encoder_dtype_option(),
            "sd_vae_dtype": forge_loader.vae_dtype_option(),
            "sd_vae": getattr(shared.opts, "sd_vae", "Automatic"),
            "sd_vae_overrides_per_model_preferences": getattr(shared.opts, "sd_vae_overrides_per_model_preferences", True),
            **multigpu.load_settings(),
        }

    m = types.SimpleNamespace(filename="dummy.safetensors", sd_checkpoint_info=None, load_settings={})
    with mock.patch.object(multigpu, "has_gpu", return_value=True), \
         mock.patch.object(multigpu, "is_available", return_value=True), \
         mock.patch.object(multigpu, "active_primary_device", return_value=torch.device("meta:0")), \
         mock.patch.object(role_loader, "native_diffusion_model", return_value=None), \
         mock.patch.object(sd_models.model_data, "sd_model", m), \
         mock.patch.object(role_loader, "is_incomplete_multi_te_selection", return_value=False), \
         mock.patch.object(initialize_util, "reload_loaded_model_weights", return_value="reloaded"):
        with mock.patch.dict(
            shared.opts.data,
            dict(
                multigpu_te_shard_mode="Pipeline Parallel",
                multigpu_shard_devices="gpu:0,gpu:1",
                multigpu_cpu_offload_mode="Auto (Overflow to CPU)",
                multigpu_max_vram_per_gpu_gb="12",
            ),
        ):
            m.load_settings = _snapshot()
            assert m.load_settings["multigpu_cpu_offload_mode"] == "auto"
            assert m.load_settings["multigpu_max_vram_per_gpu_gb"] == "12"
            assert sd_models.load_settings_changed(m) is None
            assert initialize_util.reload_model_for_te_shard_change() is None

            # Equivalent representations must NOT trigger spurious reloads.
            shared.opts.data["multigpu_max_vram_per_gpu_gb"] = "12.0"
            shared.opts.data["multigpu_cpu_offload_mode"] = "auto"
            assert _snapshot() == m.load_settings
            assert sd_models.load_settings_changed(m) is None
            assert initialize_util.reload_model_for_te_shard_change() is None

            # Changing cpu offload mode while TE sharding is active must invalidate & reload.
            shared.opts.data["multigpu_cpu_offload_mode"] = "Force Hybrid (GPUs + CPU Budget)"
            reason_mode = sd_models.load_settings_changed(m)
            assert reason_mode is not None and "multigpu_cpu_offload_mode" in reason_mode
            assert initialize_util.reload_model_for_te_shard_change() == "reloaded"
            m.load_settings = _snapshot()

            # Changing per-GPU VRAM cap while TE sharding is active must invalidate & reload.
            shared.opts.data["multigpu_max_vram_per_gpu_gb"] = "20,10"
            reason_cap = sd_models.load_settings_changed(m)
            assert reason_cap is not None and "multigpu_max_vram_per_gpu_gb" in reason_cap
            assert initialize_util.reload_model_for_te_shard_change() == "reloaded"
            m.load_settings = _snapshot()

            # Also active when TE sharding is Tensor Parallel.
            shared.opts.data["multigpu_te_shard_mode"] = "Tensor Parallel"
            m.load_settings = _snapshot()
            shared.opts.data["multigpu_max_vram_per_gpu_gb"] = "8,8"
            reason_tp_cap = sd_models.load_settings_changed(m)
            assert reason_tp_cap is not None and "multigpu_max_vram_per_gpu_gb" in reason_tp_cap
            assert initialize_util.reload_model_for_te_shard_change() == "reloaded"

            # When TE sharding is Off: both settings are omitted from load_settings and changes are no-ops.
            shared.opts.data["multigpu_te_shard_mode"] = "Off"
            m.load_settings = _snapshot()
            assert "multigpu_cpu_offload_mode" not in m.load_settings
            assert "multigpu_max_vram_per_gpu_gb" not in m.load_settings
            shared.opts.data["multigpu_cpu_offload_mode"] = "Off (GPUs Only)"
            shared.opts.data["multigpu_max_vram_per_gpu_gb"] = "4,4"
            assert _snapshot() == m.load_settings
            assert sd_models.load_settings_changed(m) is None
            assert initialize_util.reload_model_for_te_shard_change() is None


CHECKS = [
    check_args_parser,
    check_bootstrap_translate_and_precedence,
    check_bootstrap_out_of_range_default_device_exits,
    check_normalize_and_resolve_device,
    check_visibility_hiding_and_settings_section,
    check_shared_options_and_ui_settings_conditional_subprocess,
    check_select_device_helpers_and_collision_pruning,
    check_apply_cfg_split_behavior,
    check_a1111_cfg_split_wiring,
    check_forge_memory_recurses_multigpu_clones,
    check_torch_compile_skips_foreign_clone,
    check_apply_primary_device_and_sync_thread,
    check_reload_factories_under_inference_mode,
    check_quick_bar_hide_and_show_option,
    check_quantized_offload_under_inference_mode,
    check_release_dynamic_pins_and_component_unload,
    check_apply_component_devices_reapplies_attention,
    check_native_model_retarget_syncs_and_drops_refs,
    check_inference_mode_preserves_classic_and_ordinary_models,
    check_retarget_clears_dual_expert_and_anima38b_cache,
    check_cublas_ops_guards,
    check_te_shard_load_settings_and_reload_on_devices_and_ratio_change,
    check_multigpu_compile_intent_attention_and_session_ownership,
    check_cpu_offload_options_normalizers_wants_classic_and_te_reload,
]


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        import importlib
        importlib.import_module("modules.shared_options")
        importlib.import_module("modules.processing")

        failed = []
        for fn in CHECKS:
            try:
                fn()
                print(f"ok   {fn.__name__}")
            except Exception as exc:
                print(f"FAIL {fn.__name__}: {exc}")
                failed.append((fn.__name__, exc))
    if failed:
        print("FAILED:", [name for name, _ in failed])
        return 1
    print("OK")
    return 0


def test_multigpu():
    res = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert res.returncode == 0 and res.stdout.strip().splitlines()[-1:] == ["OK"], res.stdout + "\n" + res.stderr


if __name__ == "__main__":
    sys.exit(main())
