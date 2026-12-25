import contextlib
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import types
from contextlib import redirect_stdout
from unittest import mock

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_module(name, *rel_parts):
    path = os.path.join(ROOT, *rel_parts)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def extensions_checks():
    from comfy import controlnet as comfy_controlnet
    from comfy import model_management
    from modules import devices, modelloader, shared
    from modules_forge import forge_memory
    from modules_forge.unet_patcher import UnetPatcher

    checks = {}

    # 1. soft-inpainting apply_masks builds list cleanly without IndexError
    soft_mod = load_module("test_soft_inpainting_mod", "extensions-builtin", "soft-inpainting", "scripts", "soft_inpainting.py")
    overlay_images = [Image.new("RGBA", (32, 32), (10, 20, 30, 255)), Image.new("RGBA", (32, 32), (40, 50, 60, 255))]
    nmask = torch.ones((1, 8, 8), dtype=torch.float32)
    settings = types.SimpleNamespace(mask_blend_scale=1.0)
    masks = soft_mod.apply_masks(settings, nmask, overlay_images, 32, 32, None)
    checks["soft_inpainting.apply_masks handles multi-image overlays without IndexError"] = (
        len(masks) == 2 and len(overlay_images) == 2
    )

    # 2. UpscalerScuNET downloads PSNR path (model_url2), caches on CPU, offloads in finally, and stays resident in upscaler_session
    from modules import upscaler_utils
    scunet_mod = load_module("test_scunet_mod", "extensions-builtin", "ScuNET", "scripts", "scunet_model.py")
    with tempfile.TemporaryDirectory() as tdir, \
            mock.patch("modules.upscaler.Upscaler.find_models", return_value=[]):
        ups_scu = scunet_mod.UpscalerScuNET(tdir)
        url_calls = []
        scu_load_devs = []
        scu_dev = object()

        class RecordingModel:
            def __init__(self):
                self.moves = []

            def to(self, dev):
                self.moves.append(dev)
                return self

        rec_scu = RecordingModel()
        dummy_img = Image.new("RGB", (8, 8))
        scu_prefer_half = []
        with mock.patch.object(modelloader, "load_file_from_url", side_effect=lambda url, **kw: (url_calls.append((url, kw)), "/tmp/scunet_psnr.pth")[1]), \
                mock.patch.object(modelloader, "load_spandrel_model", side_effect=lambda path, device=None, prefer_half=False, **kw: (scu_load_devs.append(device), scu_prefer_half.append(prefer_half), rec_scu)[2]), \
                mock.patch.dict(shared.opts.data, {"prefer_fp16_upscalers": True}):
            loaded = ups_scu.load_model(ups_scu.model_url2)
            loaded2 = ups_scu.load_model(ups_scu.model_url2)
        assert loaded is rec_scu and loaded2 is rec_scu and scu_prefer_half == [True]

        rec_err = RecordingModel()
        with mock.patch.object(devices, "get_device_for", return_value=scu_dev), \
                mock.patch.object(ups_scu, "load_model", side_effect=[rec_scu, rec_err]), \
                mock.patch("modules.upscaler_utils.upscale_with_model", side_effect=[dummy_img, RuntimeError("scu boom")]), \
                mock.patch("modules_forge.forge_util.prepare_free_memory") as prep_scu, \
                mock.patch.dict(shared.opts.data, {"SCUNET_tile": 256, "SCUNET_tile_overlap": 8}), \
                mock.patch.object(devices, "torch_gc") as gc_mock:
            out_ok = ups_scu.do_upscale(dummy_img, ups_scu.model_url2)
            err_raised = False
            try:
                ups_scu.do_upscale(dummy_img, ups_scu.model_url2)
            except RuntimeError:
                err_raised = True

        rec_batch = RecordingModel()
        with mock.patch.object(devices, "get_device_for", return_value=scu_dev), \
                mock.patch.object(ups_scu, "load_model", return_value=rec_batch), \
                mock.patch("modules.upscaler_utils.upscale_with_model", return_value=dummy_img), \
                mock.patch("modules_forge.forge_util.prepare_free_memory") as prep_batch, \
                mock.patch.dict(shared.opts.data, {"SCUNET_tile": 256, "SCUNET_tile_overlap": 8}), \
                mock.patch.object(devices, "torch_gc") as gc_batch:
            with upscaler_utils.upscaler_session():
                ups_scu.do_upscale(dummy_img, ups_scu.model_url2)
                ups_scu.do_upscale(dummy_img, ups_scu.model_url2)
                ups_scu.do_upscale(dummy_img, ups_scu.model_url2)
        checks["UpscalerScuNET downloads PSNR URL, caches on CPU, offloads in finally, and batches in upscaler_session"] = (
            url_calls == [
                (ups_scu.model_url2, {"model_dir": ups_scu.model_download_path, "file_name": "scunet_color_real_psnr.pth"}),
                (ups_scu.model_url2, {"model_dir": ups_scu.model_download_path, "file_name": "scunet_color_real_psnr.pth"}),
            ]
            and scu_load_devs == [devices.cpu]
            and out_ok is dummy_img
            and err_raised
            and rec_scu.moves == [scu_dev, devices.cpu]
            and rec_err.moves == [scu_dev, devices.cpu]
            and prep_scu.call_count == 2
            and gc_mock.call_count == 2
            and rec_batch.moves == [scu_dev, devices.cpu]
            and prep_batch.call_count == 1
            and gc_batch.call_count == 1
        )

    # 3. UpscalerSwinIR tracks SWIN_torch_compile in cache key, loads on CPU, and offloads on exit
    swin_mod = load_module("test_swinir_mod", "extensions-builtin", "SwinIR", "scripts", "swinir_model.py")
    with tempfile.TemporaryDirectory() as tdir, \
            mock.patch("modules.upscaler.Upscaler.find_models", return_value=[]):
        ups_swin = swin_mod.UpscalerSwinIR(tdir)
        fake_dev = object()
        swin_loads = []

        class FakeSwin:
            def __init__(self):
                self.scale = 4
                self.moves = []
                self.compiled = 0
                self.model = types.SimpleNamespace(compile=self._compile)

            def _compile(self):
                self.compiled += 1

            def to(self, dev):
                self.moves.append(dev)
                return self

        created = []

        swin_prefer_half = []

        def fake_load_spandrel(path, device=None, prefer_half=False, expected_architecture=None):
            swin_loads.append(device)
            swin_prefer_half.append(prefer_half)
            inst = FakeSwin()
            created.append(inst)
            return inst

        with mock.patch.object(ups_swin, "_get_device", return_value=fake_dev), \
                mock.patch.object(modelloader, "load_spandrel_model", side_effect=fake_load_spandrel), \
                mock.patch("modules.upscaler_utils.upscale_with_model", return_value=dummy_img), \
                mock.patch("modules_forge.forge_util.prepare_free_memory"), \
                mock.patch.object(devices, "torch_gc"):
            with mock.patch.dict(shared.opts.data, {"SWIN_tile": 192, "SWIN_tile_overlap": 8, "SWIN_torch_compile": False, "prefer_fp16_upscalers": False}):
                ups_swin.do_upscale(dummy_img, "swin.pth")
                ups_swin.do_upscale(dummy_img, "swin.pth")
            with mock.patch.dict(shared.opts.data, {"SWIN_tile": 192, "SWIN_tile_overlap": 8, "SWIN_torch_compile": True, "prefer_fp16_upscalers": True}):
                ups_swin.do_upscale(dummy_img, "swin.pth")
        checks["UpscalerSwinIR keys cache on SWIN_torch_compile, loads on CPU, and offloads after upscale"] = (
            swin_loads == [devices.cpu, devices.cpu]
            and swin_prefer_half == [False, True]
            and len(created) == 2
            and created[0].compiled == 0
            and created[1].compiled == 1
            and created[0].moves == [fake_dev, devices.cpu, fake_dev, devices.cpu]
            and created[1].moves == [fake_dev, devices.cpu]
        )

    # 4. FooocusInpaintPatcher: is_model_loaded UUID match + batch timestep + unpatching + unrelated patch preservation
    foo_mod = load_module("test_fooocus_mod", "extensions-builtin", "sd_forge_fooocus_inpaint", "scripts", "forge_fooocus_inpaint.py")

    class DummyUnet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                self.layer.weight.fill_(1.0)
            self.diffusion_model = types.SimpleNamespace(time_embed=[types.SimpleNamespace(weight=self.layer.weight)])
            self.latent_format = types.SimpleNamespace(process_in=lambda x: x)
            self.model_loaded_weight_memory = 0
            self.model_lowvram = False
            self.lowvram_patch_counter = 0
            self.model_offload_buffer_memory = 0

        def memory_required(self, input_shape):
            return 0

    cpu = torch.device("cpu")
    m_foo = DummyUnet()
    base_patcher = UnetPatcher(m_foo, cpu, cpu)
    base_patcher.add_object_patch(
        "model_sampling",
        types.SimpleNamespace(percent_to_sigma=lambda pct: 10.0 * (1.0 - float(pct))),
    )
    unrelated_patch = lambda h, opts: h
    base_patcher.set_model_input_block_patch(unrelated_patch)

    orig_loaded = list(model_management.current_loaded_models)
    try:
        model_management.current_loaded_models.clear()
        fake_inpaint_head = types.SimpleNamespace(
            load_state_dict=lambda *a, **k: None,
        )
        fake_inpaint_head.to = lambda *a, **k: fake_inpaint_head
        with mock.patch.object(foo_mod, "InpaintHead", return_value=fake_inpaint_head), \
                mock.patch.object(foo_mod, "load_torch_file", return_value={}):
            patcher_foo = foo_mod.FooocusInpaintPatcher({"diffusion_model.time_embed.0.weight": (torch.zeros(1), 0, 1)})
        patcher_foo.inpaint_head = lambda feed: torch.zeros((1, 4, 1, 1))
        patcher_foo.start_percent = 0.2  # sigma_start = 8.0
        patcher_foo.end_percent = 0.8    # sigma_end = 2.0

        proc = types.SimpleNamespace(
            sd_model=types.SimpleNamespace(
                forge_objects=types.SimpleNamespace(
                    unet=base_patcher,
                    vae=types.SimpleNamespace(encode=lambda x: torch.zeros((1, 4, 2, 2))),
                )
            )
        )
        with mock.patch.object(foo_mod, "model_lora_keys_unet", return_value={"layer.weight": "layer.weight"}), \
                mock.patch.object(foo_mod, "load_fooocus_patch", return_value={"layer.weight": ("diff", (torch.full((4, 4), 2.0),))}):
            patcher_foo.process_before_every_sampling(
                proc,
                torch.zeros((1, 4, 2, 2)),
                torch.ones((1, 1, 16, 16)),
                cond_original=torch.zeros((1, 3, 16, 16)),
                mask_original=torch.ones((1, 1, 16, 16)),
            )

        unet_active = proc.sd_model.forge_objects.unet
        cond_mod = unet_active.model_options["conditioning_modifiers"][-1]
        base_mo = {
            "transformer_options": {
                "patches": {
                    "input_block_patch": list(unet_active.model_options["transformer_options"]["patches"]["input_block_patch"])
                }
            }
        }
        # First inside Fooocus range [2.0, 8.0] using a batch timestep tensor
        _, _, _, _, _, _, mo_in, _ = cond_mod(m_foo, torch.zeros((2, 4, 2, 2)), torch.tensor([5.0, 5.0]), None, None, 7.0, base_mo, 0)
        w_in = float(m_foo.layer.weight[0, 0])
        is_foo_loaded_while_in = foo_mod.is_model_loaded(unet_active)
        patches_in = len(mo_in["transformer_options"]["patches"]["input_block_patch"])

        # Then outside range [2.0, 8.0] -> must unpatch back to 1.0 and remove only Fooocus patch
        orig_clone = UnetPatcher(m_foo, cpu, cpu)
        orig_loaded_check_before = foo_mod.is_model_loaded(orig_clone)
        _, _, _, _, _, _, mo_out, _ = cond_mod(m_foo, torch.zeros((2, 4, 2, 2)), torch.tensor([9.5, 9.5]), None, None, 7.0, base_mo, 0)
        w_out = float(m_foo.layer.weight[0, 0])
        kept_patches = mo_out["transformer_options"]["patches"].get("input_block_patch", [])

        checks["FooocusInpaintPatcher switches unpatched/patched weights cleanly on batch timesteps"] = (
            abs(w_in - 3.0) < 1e-5
            and is_foo_loaded_while_in is True
            and orig_loaded_check_before is False
            and patches_in == 2
            and abs(w_out - 1.0) < 1e-5
            and kept_patches == [unrelated_patch]
        )
    finally:
        for lm in list(model_management.current_loaded_models):
            try:
                lm.model_finalizer.detach()
            except Exception:
                pass
        model_management.current_loaded_models[:] = orig_loaded

    # 5. tiled_diffusion 1-channel T2IAdapter averages cns channels cleanly
    td_mod = load_module("test_tiled_diffusion_mod", "extensions-builtin", "sd_forge_multidiffusion", "lib_multidiffusion", "tiled_diffusion.py")

    class DummyT2IAdapter(comfy_controlnet.T2IAdapter):
        def __init__(self):
            self.cond_hint = None
            self.compression_ratio = 2
            self.vae = None
            self.latent_format = None
            self.device = cpu
            self.manual_cast_dtype = torch.float32
            self.control_model = None
            self.cond_hint_original = torch.ones((1, 3, 16, 16), dtype=torch.float32)
            self.upscale_algorithm = "bilinear"
            self.channels_in = 1
            self.previous_controlnet = None

        def scale_image_to(self, pw, ph):
            return int(pw), int(ph)

    td_host = types.SimpleNamespace(
        control_params={},
        refresh=True,
        h=8,
        w=8,
    )
    adapter = DummyT2IAdapter()
    td_mod.AbstractDiffusion.process_controlnet(
        td_host,
        torch.zeros((1, 4, 8, 8)),
        {"control": adapter},
        [0],
        [(0, 0, 8, 8)],
        1,
        0,
    )
    checks["tiled_diffusion averages 3-channel hint for 1-channel T2IAdapter without AttributeError"] = (
        adapter.cond_hint is not None and tuple(adapter.cond_hint.shape) == (1, 1, 16, 16)
    )

    # 6. LegacyPreprocessor assigns slider_resolution without mutating legacy_preprocessors dict
    legacy_ext = os.path.join(ROOT, "extensions-builtin", "forge_legacy_preprocessors")
    if legacy_ext not in sys.path:
        sys.path.insert(0, legacy_ext)
    lp_mod = load_module("test_legacy_pp_mod", "extensions-builtin", "forge_legacy_preprocessors", "scripts", "legacy_preprocessors.py")
    from legacy_preprocessors.preprocessor_compiled import legacy_preprocessors as lp_table
    orig_res_keys = set(lp_table["animal_openpose"]["resolution"].keys())
    pp_inv = lp_mod.LegacyPreprocessor(lp_table["invert (from white bg & black line)"])
    pp_anim = lp_mod.LegacyPreprocessor(lp_table["animal_openpose"])
    checks["LegacyPreprocessor sets slider_resolution and leaves legacy_preprocessors dict unmutated"] = (
        pp_inv.slider_resolution is pp_inv.resolution
        and pp_anim.slider_resolution is pp_anim.resolution
        and pp_inv.slider_resolution.gradio_update_kwargs["visible"] is False
        and pp_anim.slider_resolution.gradio_update_kwargs["visible"] is True
        and pp_anim.slider_resolution.gradio_update_kwargs["minimum"] == 64
        and pp_anim.slider_resolution.gradio_update_kwargs["step"] == 8
        and set(lp_table["animal_openpose"]["resolution"].keys()) == orig_res_keys
        and "step" not in orig_res_keys
    )

    # 7. PreprocessorRecolor preserves use_intensity
    recolor_mod = load_module("test_recolor_mod", "extensions-builtin", "forge_preprocessor_recolor", "scripts", "preprocessor_recolor.py")
    rec_int = recolor_mod.PreprocessorRecolor("recolor_intensity", use_intensity=True)
    rec_lum = recolor_mod.PreprocessorRecolor("recolor_luminance", use_intensity=False)
    sample_bgr = np.full((16, 16, 3), [200, 10, 50], dtype=np.uint8)
    out_int = rec_int(sample_bgr, 512, slider_1=1.0)
    out_lum = rec_lum(sample_bgr, 512, slider_1=1.0)
    checks["PreprocessorRecolor honors use_intensity=True vs False"] = (
        rec_int.use_intensity is True
        and rec_lum.use_intensity is False
        and not np.array_equal(out_int, out_lum)
    )

    # 8. Lora/networks.py store_weights_backup + ControlNet getattr + NeverOOM log typo
    lora_ext = os.path.join(ROOT, "extensions-builtin", "Lora")
    if lora_ext not in sys.path:
        sys.path.insert(0, lora_ext)
    import networks as lora_networks
    backup = lora_networks.store_weights_backup(torch.ones((2, 2)))
    neveroom_mod = load_module("test_neveroom_mod", "extensions-builtin", "sd_forge_neveroom", "scripts", "forge_never_oom.py")
    sc_never = neveroom_mod.NeverOOMForForge()
    forge_memory.NEVEROOM_ORIGINAL_VRAM_STATE = model_management.vram_state
    buf_never = io.StringIO()
    with mock.patch.object(model_management, "unload_all_models"), redirect_stdout(buf_never):
        sc_never.process(types.SimpleNamespace(), False, False, 512, 64)
    cn_src = open(os.path.join(ROOT, "extensions-builtin", "sd_forge_controlnet", "scripts", "controlnet.py"), encoding="utf-8").read()
    cn_ui_src = open(os.path.join(ROOT, "extensions-builtin", "sd_forge_controlnet", "lib_controlnet", "controlnet_ui", "controlnet_ui_group.py"), encoding="utf-8").read()
    checks["Lora backup, ControlNet is_sdxl guard, UI group dead field removal, and NeverOOM VRAM log work cleanly"] = (
        backup.device == devices.cpu
        and "VRAM State Changed To" in buf_never.getvalue()
        and "VARM" not in buf_never.getvalue()
        and "getattr(p.sd_model, 'is_sdxl', False)" in cn_src
        and "multi_inputs_input_gallery" not in cn_ui_src
    )

    # 9. UnetPatcher CFG collision warning & uniform_grad_mode shutdown guard
    cfg_patcher = UnetPatcher(DummyUnet(), cpu, cpu)
    fn_a = lambda args: args
    fn_b = lambda args: args
    buf_cfg = io.StringIO()
    with redirect_stdout(buf_cfg):
        cfg_patcher.set_model_sampler_cfg_function(fn_a)
        cfg_patcher.set_model_sampler_cfg_function(fn_a)
        cfg_patcher.set_model_sampler_cfg_function(fn_b)
    notices = [l for l in buf_cfg.getvalue().splitlines() if "overriding sampler_cfg_function" in l]
    with mock.patch.object(sys, "meta_path", None):
        with cfg_patcher.uniform_grad_mode():
            meta_guard_ok = True
    checks["UnetPatcher warns on CFG modifier collision and guards uniform_grad_mode when sys.meta_path is None"] = (
        len(notices) == 1 and meta_guard_ok
    )

    # 10. NeverOOM cross-tab & Reload UI state reconciliation + non-CUDA device guard
    from modules import script_loading

    saved_vram = model_management.vram_state
    saved_orig = forge_memory.NEVEROOM_ORIGINAL_VRAM_STATE
    saved_vae_cfg = (
        forge_memory.VAE_ALWAYS_TILED,
        forge_memory.VAE_ENCODE_TILE_SIZE_X,
        forge_memory.VAE_ENCODE_TILE_SIZE_Y,
        forge_memory.VAE_DECODE_TILE_SIZE_X,
        forge_memory.VAE_DECODE_TILE_SIZE_Y,
    )
    try:
        model_management.vram_state = model_management.VRAMState.NORMAL_VRAM
        forge_memory.NEVEROOM_ORIGINAL_VRAM_STATE = None
        tab_a = neveroom_mod.NeverOOMForForge()
        tab_b = neveroom_mod.NeverOOMForForge()
        with mock.patch.object(model_management, "unload_all_models") as unload_mock, redirect_stdout(io.StringIO()):
            tab_a.process(types.SimpleNamespace(), True, False, 512, 64)
            after_tab_a = (model_management.vram_state, forge_memory.NEVEROOM_ORIGINAL_VRAM_STATE, unload_mock.call_count)
            # Enabling on tab B must NOT clobber NEVEROOM_ORIGINAL_VRAM_STATE with NO_VRAM
            tab_b.process(types.SimpleNamespace(), True, False, 512, 64)
            after_tab_b_on = (model_management.vram_state, forge_memory.NEVEROOM_ORIGINAL_VRAM_STATE, unload_mock.call_count)
            # Reload UI re-executes the script module via script_loading.load_module;
            # running with UNet NeverOOM off must still restore NORMAL_VRAM
            reloaded_mod = script_loading.load_module(neveroom_mod.__file__)
            tab_reloaded = reloaded_mod.NeverOOMForForge()
            reloaded_seen_active = (tab_reloaded.previous_unet_enabled, tab_reloaded.original_vram_state)
            tab_reloaded.process(types.SimpleNamespace(), False, False, 512, 64)
            after_reload_off = (model_management.vram_state, forge_memory.NEVEROOM_ORIGINAL_VRAM_STATE, tab_reloaded.previous_unet_enabled, unload_mock.call_count)

        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
             mock.patch.object(devices, "device", torch.device("mps")), \
             mock.patch.object(torch.cuda, "get_device_properties", side_effect=AssertionError("must not query CUDA properties for non-CUDA device")):
            enc_fallback = tab_reloaded.get_rcmd_enc_tsize()
            dec_fallback = tab_reloaded.get_rcmd_dec_tsize()

        checks["NeverOOM reconciles UNet state across tabs/reloads without clobbering original_vram_state and guards non-CUDA devices"] = (
            reloaded_mod is not neveroom_mod
            and after_tab_a == (model_management.VRAMState.NO_VRAM, model_management.VRAMState.NORMAL_VRAM, 1)
            and after_tab_b_on == (model_management.VRAMState.NO_VRAM, model_management.VRAMState.NORMAL_VRAM, 1)
            and reloaded_seen_active == (True, model_management.VRAMState.NORMAL_VRAM)
            and after_reload_off == (model_management.VRAMState.NORMAL_VRAM, None, False, 2)
            and enc_fallback == 512
            and dec_fallback == 64
        )
    finally:
        model_management.vram_state = saved_vram
        forge_memory.NEVEROOM_ORIGINAL_VRAM_STATE = saved_orig
        (
            forge_memory.VAE_ALWAYS_TILED,
            forge_memory.VAE_ENCODE_TILE_SIZE_X,
            forge_memory.VAE_ENCODE_TILE_SIZE_Y,
            forge_memory.VAE_DECODE_TILE_SIZE_X,
            forge_memory.VAE_DECODE_TILE_SIZE_Y,
        ) = saved_vae_cfg

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        checks = extensions_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_extensions_fixes():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
