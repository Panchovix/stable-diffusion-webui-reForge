import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def core_memory_checks():
    import torch

    checks = {}

    # 1. Lazy import invariant on sampling_host before importing comfy/sd_samplers
    from modules_forge import sampling_host
    checks["sampling_host keeps comfy.samplers lazy on import"] = "comfy.samplers" not in sys.modules

    from modules import (
        devices,
        processing,
        sd_hijack_clip,
        sd_models,
        sd_samplers_common,
        sd_samplers_kdiffusion_smea,
        sd_schedulers,
        sd_vae,
        shared,
    )
    from modules.upscaler import UpscalerData
    from modules.upscaler_utils import upscale_with_offload
    from modules_forge import lora_hooks
    from PIL import Image

    # 2. unload_specific_model calls complete_model_teardown and VAE helpers inspect first_stage_model
    class DummyVAEMod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Linear(2, 2)
            self.decoder = torch.nn.Linear(2, 2)
            self.quantize = torch.nn.Linear(2, 2)
            self.weight = torch.nn.Parameter(torch.ones(2, 2))

    class DummyChildModel:
        def __init__(self, with_vae=True):
            self.sd_checkpoint_info = types.SimpleNamespace(title="ckpt_a")
            self.lowvram = False
            self.model = DummyVAEMod()
            if with_vae:
                vae_mod = DummyVAEMod()
                self.forge_objects = types.SimpleNamespace(
                    vae=types.SimpleNamespace(first_stage_model=vae_mod, patcher=object()),
                    unet=object(),
                    clip=None,
                )

    victim = DummyChildModel(with_vae=True)
    vae_mod = victim.forge_objects.vae.first_stage_model
    preserver = sd_models.VAEStructurePreserver()
    preserver.inject(types.SimpleNamespace(model=victim))
    checks["VAEStructurePreserver tracks first_stage_model and encoder/decoder"] = (
        id(vae_mod) in preserver.preserved_vae_refs
        and id(vae_mod.encoder) in preserver.preserved_vae_refs
        and id(vae_mod.decoder) in preserver.preserved_vae_refs
    )

    with mock.patch.object(sd_vae, "delete_base_vae") as del_base, \
            mock.patch.object(sd_vae, "clear_loaded_vae") as clr_vae, \
            mock.patch.object(sd_vae, "reload_vae_weights") as rel_vae:
        sd_models.validate_and_fix_vae(victim)
    checks["validate_and_fix_vae accepts first_stage_model without spurious reload"] = (
        del_base.call_count == 0 and clr_vae.call_count == 0 and rel_vae.call_count == 0
    )

    unload_called = []
    with mock.patch.object(sd_models.model_data, "loaded_sd_models", [victim]), \
            mock.patch.object(sd_models, "complete_model_teardown", side_effect=lambda m: unload_called.append(m)), \
            mock.patch.object(sd_models.model_management, "soft_empty_cache"):
        victim.model_unload = lambda: unload_called.append("model_unload")
        status = sd_models.unload_specific_model(0)
    checks["unload_specific_model runs model_unload and complete_model_teardown"] = (
        status == "Unloaded model: ckpt_a" and unload_called == ["model_unload", victim]
    )

    # 3. Cached model switch preserves checkpoint_info when external loaded_vae_file is active
    orig_data = (
        sd_models.model_data.sd_model,
        sd_vae.base_vae,
        sd_vae.loaded_vae_file,
        sd_vae.checkpoint_info,
    )
    try:
        cached_ext = types.SimpleNamespace(
            sd_checkpoint_info=types.SimpleNamespace(title="cached_ext"),
            cond_stage_model=None,
            base_vae=None,
            loaded_vae_file="/tmp/external_vae.safetensors",
            is_loaded=True,
        )
        sd_models.model_data.set_sd_model(cached_ext, already_loaded=True)
        ext_kept = sd_vae.checkpoint_info is cached_ext.sd_checkpoint_info

        cached_plain = types.SimpleNamespace(
            sd_checkpoint_info=types.SimpleNamespace(title="cached_plain"),
            cond_stage_model=None,
            base_vae=None,
            loaded_vae_file=None,
            is_loaded=True,
        )
        sd_models.model_data.set_sd_model(cached_plain, already_loaded=True)
        plain_cleared = sd_vae.checkpoint_info is None
        checks["set_sd_model preserves checkpoint_info only when base_vae or loaded_vae_file exists"] = (
            ext_kept and plain_cleared
        )
    finally:
        sd_models.model_data.sd_model, sd_vae.base_vae, sd_vae.loaded_vae_file, sd_vae.checkpoint_info = orig_data

    # 4. No-VAE A1111 checkpoints: store_base_vae and _load_vae_dict/_rebuild_vae
    orig_vae_state = (sd_vae.base_vae, sd_vae.loaded_vae_file, sd_vae.checkpoint_info)
    try:
        sd_vae.base_vae = "sentinel"
        sd_vae.loaded_vae_file = None
        sd_vae.checkpoint_info = None
        no_vae_model = types.SimpleNamespace(
            sd_checkpoint_info=types.SimpleNamespace(title="no_vae_ckpt"),
            first_stage_model=None,
            forge_objects=types.SimpleNamespace(vae=None),
            forge_objects_original=types.SimpleNamespace(vae=None),
            forge_objects_after_applying_lora=types.SimpleNamespace(vae=None),
        )
        sd_vae.store_base_vae(no_vae_model)
        store_ok = sd_vae.base_vae is None and sd_vae.checkpoint_info is no_vae_model.sd_checkpoint_info

        rebuilt_fsm = DummyVAEMod()
        rebuilt_vae = types.SimpleNamespace(
            first_stage_model=rebuilt_fsm,
            throw_exception_if_invalid=lambda: None,
        )
        import comfy.sd
        with mock.patch.object(comfy.sd, "VAE", return_value=rebuilt_vae), \
                mock.patch.object(sd_vae, "apply_vae_reflective_padding"):
            sd_vae._load_vae_dict(no_vae_model, {"encoder.weight": torch.ones(1)})
        rebuild_ok = (
            no_vae_model.first_stage_model is rebuilt_fsm
            and no_vae_model.forge_objects.vae is rebuilt_vae
            and no_vae_model.forge_objects_original.vae is rebuilt_vae
            and no_vae_model.forge_objects_after_applying_lora.vae is rebuilt_vae
        )
        checks["no-VAE A1111 store_base_vae and external VAE rebuild update all holders"] = store_ok and rebuild_ok
    finally:
        sd_vae.base_vae, sd_vae.loaded_vae_file, sd_vae.checkpoint_info = orig_vae_state

    # 5. upscale_with_offload moves to device, offloads to CPU on both success & error, and reads prefer_fp16_upscalers
    class RecordingUpscaler:
        def __init__(self):
            self.moves = []

        def to(self, dev):
            self.moves.append(dev)
            return self

        def __call__(self, tensor):
            return tensor

    rec = RecordingUpscaler()
    sentinel_dev = object()
    dummy_img = Image.new("RGB", (8, 8))
    with mock.patch("modules.upscaler_utils.upscale_with_model", return_value=dummy_img) as u_mock, \
            mock.patch.object(devices, "torch_gc") as gc_mock:
        out = upscale_with_offload(rec, dummy_img, device=sentinel_dev, tile_size=64, tile_overlap=8)
    ok_offload = out is dummy_img and rec.moves == [sentinel_dev, devices.cpu] and gc_mock.call_count == 1 and u_mock.call_count == 1

    rec_err = RecordingUpscaler()
    with mock.patch("modules.upscaler_utils.upscale_with_model", side_effect=RuntimeError("boom")), \
            mock.patch.object(devices, "torch_gc") as gc_err:
        raised = False
        try:
            upscale_with_offload(rec_err, dummy_img, device=sentinel_dev, tile_size=64)
        except RuntimeError:
            raised = True
    ok_err_offload = raised and rec_err.moves == [sentinel_dev, devices.cpu] and gc_err.call_count == 1

    from modules import esrgan_model, realesrgan_model, spandrel_model
    import spandrel
    prefer_calls = []

    class FakeSpandrel(spandrel.ImageModelDescriptor):
        def __init__(self):
            self.moves = []

        def to(self, dev):
            self.moves.append(dev)
            return self

        def __call__(self, tensor):
            return tensor

    with tempfile.TemporaryDirectory() as tdir, \
            mock.patch("modules.upscaler.Upscaler.find_models", return_value=[]):
        fake_path = os.path.join(tdir, "model_4x.pth")
        with open(fake_path, "wb") as fp:
            fp.write(b"x")
        ups_sp = spandrel_model.UpscalerSpandrel(tdir)
        ups_es = esrgan_model.UpscalerESRGAN(tdir)
        ups_re = realesrgan_model.UpscalerRealESRGAN(tdir)
        ups_re.scalers = [UpscalerData("Dummy", fake_path, upscaler=ups_re, scale=4)]

        def fake_load_spandrel(path, device=None, prefer_half=False, **kw):
            prefer_calls.append((device, prefer_half))
            return FakeSpandrel()

        with mock.patch("modules.modelloader.load_spandrel_model", side_effect=fake_load_spandrel), \
                mock.patch("modules.upscaler_utils.upscale_with_model", return_value=dummy_img), \
                mock.patch("modules_forge.forge_util.prepare_free_memory"), \
                mock.patch.object(devices, "torch_gc"):
            with mock.patch.dict(shared.opts.data, {"prefer_fp16_upscalers": False}):
                ups_sp.do_upscale(dummy_img, fake_path)
                ups_es.do_upscale(dummy_img, fake_path)
                ups_re.do_upscale(dummy_img, fake_path)
            with mock.patch.dict(shared.opts.data, {"prefer_fp16_upscalers": True}):
                ups_sp.do_upscale(dummy_img, fake_path)
                ups_es.do_upscale(dummy_img, fake_path)
                ups_re.do_upscale(dummy_img, fake_path)

        dyn_ok = prefer_calls == [
            (devices.cpu, False),
            (devices.cpu, False),
            (devices.cpu, False),
            (devices.cpu, True),
            (devices.cpu, True),
            (devices.cpu, True),
        ]
        cache_ok = (
            ups_sp._load_model_cached.cache_info().maxsize == 2
            and ups_es._load_model_cached.cache_info().maxsize == 2
            and ups_re._load_spandrel.cache_info().maxsize == 2
        )
    checks["Spandrel upscalers offload after upscale and track prefer_fp16_upscalers dynamically"] = (
        ok_offload and ok_err_offload and dyn_ok and cache_ok
    )

    # 7. Processing close() resets caches to 3-element lists
    orig_caches = (
        processing.StableDiffusionProcessing.cached_c,
        processing.StableDiffusionProcessing.cached_uc,
        processing.StableDiffusionProcessingTxt2Img.cached_hr_c,
        processing.StableDiffusionProcessingTxt2Img.cached_hr_uc,
    )
    try:
        with mock.patch.dict(shared.opts.data, {"persistent_cond_cache": False}):
            processing.StableDiffusionProcessing.cached_c = ["x", "y", "z"]
            processing.StableDiffusionProcessing.cached_uc = ["x", "y", "z"]
            processing.StableDiffusionProcessingTxt2Img.cached_hr_c = ["x", "y", "z"]
            processing.StableDiffusionProcessingTxt2Img.cached_hr_uc = ["x", "y", "z"]
            p_base = processing.StableDiffusionProcessing()
            p_base.close()
            base_ok = (
                processing.StableDiffusionProcessing.cached_c == [None, None, None]
                and processing.StableDiffusionProcessing.cached_uc == [None, None, None]
            )
            p_t2i = processing.StableDiffusionProcessingTxt2Img()
            p_t2i.close()
            t2i_ok = (
                processing.StableDiffusionProcessingTxt2Img.cached_hr_c == [None, None, None]
                and processing.StableDiffusionProcessingTxt2Img.cached_hr_uc == [None, None, None]
            )
        checks["processing.close resets all cond caches to 3-element lists"] = base_ok and t2i_ok
    finally:
        (
            processing.StableDiffusionProcessing.cached_c,
            processing.StableDiffusionProcessing.cached_uc,
            processing.StableDiffusionProcessingTxt2Img.cached_hr_c,
            processing.StableDiffusionProcessingTxt2Img.cached_hr_uc,
        ) = orig_caches

    # 8. Karras and Polyexponential scheduler comfy import works
    karras_sigs = sd_schedulers.get_sigmas_karras(5, 0.1, 10.0, device="cpu")
    poly_sigs = sd_schedulers.get_sigmas_polyexponential(5, 0.1, 10.0, device="cpu")
    checks["get_sigmas_karras and get_sigmas_polyexponential return valid schedules"] = (
        karras_sigs.shape == (6,) and float(karras_sigs[-1]) == 0.0
        and poly_sigs.shape == (6,) and float(poly_sigs[-1]) == 0.0
    )

    # 9. scoped_torch_hijack swaps and restores sd_samplers_kdiffusion_smea.torch
    orig_smea_torch = sd_samplers_kdiffusion_smea.torch
    sentinel_hijack = object()
    inside_torch = None
    with sampling_host.scoped_torch_hijack(sentinel_hijack):
        inside_torch = sd_samplers_kdiffusion_smea.torch
    checks["scoped_torch_hijack wraps sd_samplers_kdiffusion_smea.torch and restores it"] = (
        inside_torch is sentinel_hijack and sd_samplers_kdiffusion_smea.torch is orig_smea_torch
    )

    # 10. embed_init_tokens handles meta, host, and comfy_cast embeddings + encoder delegates
    meta_emb = torch.nn.Embedding(16, 6, device="meta", dtype=torch.float16)
    ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    out_meta = sd_hijack_clip.embed_init_tokens(meta_emb, ids)
    meta_ok = out_meta.device == devices.cpu and out_meta.shape == (3, 6) and out_meta.dtype == torch.float16 and torch.all(out_meta == 0)

    class HostCheckEmb(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.arange(16 * 4, dtype=torch.float32).reshape(16, 4))
            self.seen_devices = []

        def forward(self, x):
            self.seen_devices.append(x.device)
            return torch.nn.functional.embedding(x, self.weight)

    host_emb = HostCheckEmb()
    wrapped_host = types.SimpleNamespace(wrapped=host_emb)
    out_host = sd_hijack_clip.embed_init_tokens(wrapped_host, ids)
    host_ok = out_host.shape == (3, 4) and host_emb.seen_devices == [torch.device("cpu")]

    class VbarMetaEmb(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty((16, 5), device="meta", dtype=torch.float16), requires_grad=False)
            self.comfy_cast_weights = True
            self._v = object()
            self.called_device = None

        def forward(self, x):
            self.called_device = x.device
            return torch.ones((x.shape[0], x.shape[1], 5), dtype=torch.float16)

    vbar_emb = VbarMetaEmb()
    out_vbar = sd_hijack_clip.embed_init_tokens(vbar_emb, ids)
    vbar_ok = out_vbar.shape == (3, 5) and vbar_emb.called_device == devices.device

    checks["embed_init_tokens handles meta, host, and comfy_cast weights"] = (
        meta_ok and host_ok and vbar_ok
    )

    # 11. lora_hooks.prepare_registered_hooks + cleanup_registered_hooks + sample_processing refiner contract
    import comfy.hooks

    events = []
    hook = types.SimpleNamespace(initialize_timesteps=lambda m: events.append(("init_ts", m)))
    hg = types.SimpleNamespace(hooks=[hook])
    spec = types.SimpleNamespace(hook_group=hg)
    sentinel_unet_model = object()
    fake_unet = types.SimpleNamespace(
        model=sentinel_unet_model,
        hook_mode=comfy.hooks.EnumHookMode.MaxSpeed,
        model_options={"reforge_lora_hook_specs": [spec]},
        restore_hook_patches=lambda: events.append(("restore_hook_patches",)),
    )

    def fake_prepare_mp(unet, conds, mo):
        events.append(("prepare_mp", len(conds["positive"])))
        mo["registered_hooks"] = "reg_group"

    with mock.patch("comfy.sampler_helpers.prepare_model_patcher", side_effect=fake_prepare_mp), \
            mock.patch("comfy.samplers.get_total_hook_groups_in_conds", return_value=1):
        state = lora_hooks.prepare_registered_hooks(fake_unet)
        prepared_ok = (
            state is not None
            and fake_unet.hook_mode == comfy.hooks.EnumHookMode.MinVram
            and fake_unet.model_options.get("registered_hooks") == "reg_group"
            and events == [("prepare_mp", 1), ("init_ts", sentinel_unet_model)]
        )
        lora_hooks.cleanup_registered_hooks(state)
    cleanup_ok = (
        fake_unet.hook_mode == comfy.hooks.EnumHookMode.MaxSpeed
        and "registered_hooks" not in fake_unet.model_options
        and events[-1] == ("restore_hook_patches",)
    )

    # Refiner hook lifecycle in apply_refiner + sample_processing native refiner stage
    class FakeForgeModel:
        def __init__(self, title):
            self.sd_checkpoint_info = types.SimpleNamespace(title=title, short_title=title)
            unet = types.SimpleNamespace(
                model=types.SimpleNamespace(process_latent_out=lambda t: t),
                model_options={},
                get_model_object=lambda name: None,
            )
            clip = types.SimpleNamespace(
                tokenize=lambda txt: txt,
                encode_from_tokens_scheduled=lambda toks: [[torch.zeros((1, 4, 4)), {}]],
            )
            vae = types.SimpleNamespace(decode=lambda samples: samples.movedim(1, -1))
            self.forge_objects = types.SimpleNamespace(unet=unet, clip=clip, vae=vae)
            self.forge_objects_after_applying_lora = self.forge_objects

        def shallow_copy(self):
            return types.SimpleNamespace(
                unet=self.forge_objects.unet,
                clip=self.forge_objects.clip,
                vae=self.forge_objects.vae,
            )

    def run_native_refiner(mode):
        base_m = FakeForgeModel("base")
        ref_m = FakeForgeModel("refiner")
        base_m.forge_objects_after_applying_lora = base_m
        ref_m.forge_objects_after_applying_lora = ref_m
        setup_calls = []
        stage_events = []

        class FakeP:
            def __init__(self):
                self.sd_model = base_m
                self.refiner_checkpoint_info = ref_m.sd_checkpoint_info
                self.refiner_switch_at = 0.5
                self.steps = 2
                self.cfg_scale = 7.0
                self.sampler_name = "Euler"
                self.scheduler = "Automatic"
                self.prompts = ["a"]
                self.negative_prompts = ["b"]
                self.batch_size = 1
                self.height = 64
                self.width = 64
                self.seed = 1
                self.seeds = [1]
                self.disable_extra_networks = True
                self.extra_network_data = {}
                self.extra_generation_params = {}
                self.c = None
                self.uc = None
                self.sampler = None

            def setup_conds(self):
                setup_calls.append("setup_conds")

        p = FakeP()

        def fake_reload(info=None):
            p.sd_model = ref_m

        def fake_patch_unet(p_arg, is_refiner=False, hooks=True):
            stage_events.append(("patch_unet", is_refiner, hooks))

        with mock.patch("modules.sd_models.reload_model_weights", side_effect=fake_reload), \
                mock.patch("modules.sd_models.SkipWritingToConfig", return_value=mock.MagicMock()), \
                mock.patch("modules_forge.torch_compile.reconcile", side_effect=lambda m, a: stage_events.append(("reconcile", m.sd_checkpoint_info.title))), \
                mock.patch("modules_forge.torch_compile.new_batch", side_effect=lambda m: stage_events.append(("new_batch", m.sd_checkpoint_info.title))), \
                mock.patch("modules_forge.sampling_link.native_sigmas", return_value=torch.tensor([1.0, 0.5, 0.0])), \
                mock.patch("modules_forge.sampling_link.patch_unet", side_effect=fake_patch_unet), \
                mock.patch("modules_forge.sampling_host.sample_stages", side_effect=lambda stages, lat, **kw: (list(stages), lat)[1]), \
                mock.patch("modules.prompt_parser.reconstruct_multicond_batch", return_value=(None, torch.zeros((1, 4, 4)))), \
                mock.patch("modules.prompt_parser.reconstruct_cond_batch", return_value=torch.zeros((1, 4, 4))), \
                mock.patch.object(lora_hooks, "apply_hooks_to_comfy_conds", side_effect=lambda p_, pos, neg: (pos, neg)), \
                mock.patch("modules.sd_samplers_kdiffusion.sampling_prepare") if mode == "nativo-ab" else mock.MagicMock(), \
                mock.patch("modules.sd_samplers.create_sampler", return_value=types.SimpleNamespace(func=lambda *a, **k: None, get_sigmas=lambda *a: torch.tensor([1.0, 0.5, 0.0]), initialize=lambda *a: {})) if mode == "nativo-ab" else mock.MagicMock(), \
                mock.patch.object(p, "rng", create=True) if mode == "nativo-ab" else mock.MagicMock():
            if mode == "nativo-ab":
                p.rng = types.SimpleNamespace(next=lambda: torch.zeros((1, 4, 8, 8)))
            sampling_host.sample_processing(p, mode)
        return setup_calls, stage_events

    sc_nat, ev_nat = run_native_refiner("nativo")
    sc_ab, ev_ab = run_native_refiner("nativo-ab")

    # Also test A1111 apply_refiner + A1111Sampler.sample cleanup for swapped refiner unet hooks
    a1111_events = []
    ref_unet_a1111 = types.SimpleNamespace(
        model=object(),
        hook_mode=comfy.hooks.EnumHookMode.MaxSpeed,
        model_options={"reforge_lora_hook_specs": [spec]},
        restore_hook_patches=lambda: a1111_events.append("restore_a1111"),
    )
    ref_sd_model = types.SimpleNamespace(
        sd_checkpoint_info=types.SimpleNamespace(title="refiner", short_title="refiner"),
        forge_objects=types.SimpleNamespace(unet=ref_unet_a1111, clip=None, vae=None),
        forge_objects_after_applying_lora=types.SimpleNamespace(
            shallow_copy=lambda: types.SimpleNamespace(unet=ref_unet_a1111, clip=None, vae=None)
        ),
    )
    base_unet_a1111 = types.SimpleNamespace(model_options={})
    base_sd_model = types.SimpleNamespace(
        sd_checkpoint_info=types.SimpleNamespace(title="base", short_title="base"),
        forge_objects=types.SimpleNamespace(unet=base_unet_a1111, clip=None, vae=None),
    )

    class FakeCfgDenoiser:
        def __init__(self):
            self.p = types.SimpleNamespace(
                refiner_checkpoint_info=ref_sd_model.sd_checkpoint_info,
                refiner_switch_at=0.5,
                enable_hr=False,
                is_hr_pass=False,
                disable_extra_networks=True,
                extra_network_data={},
                extra_generation_params={},
                scripts=None,
                setup_conds=lambda: None,
                get_token_merging_ratio=lambda for_hr=False: 0.0,
            )
            self.step = 2
            self.total_steps = 4
            self.inner_model = types.SimpleNamespace(inner_model=ref_sd_model)
            self.update_inner_model = lambda: None

    cfg_den = FakeCfgDenoiser()
    current_a1111_model = [base_sd_model]

    def fake_reload_a1111(info=None):
        current_a1111_model[0] = ref_sd_model

    with mock.patch.object(sd_models.model_data, "get_sd_model", side_effect=lambda: current_a1111_model[0]), \
            mock.patch.object(sd_models.model_data, "sd_model", base_sd_model), \
            mock.patch("modules.sd_models.reload_model_weights", side_effect=fake_reload_a1111), \
            mock.patch("modules.sd_models.SkipWritingToConfig", return_value=mock.MagicMock()), \
            mock.patch("modules_forge.torch_compile.reconcile"), \
            mock.patch("modules_forge.torch_compile.new_batch") as a1111_new_batch, \
            mock.patch("modules.processing.apply_token_merging"), \
            mock.patch("modules_forge.sampling_link.patch_unet"), \
            mock.patch("modules.sd_samplers_common.sampling_cleanup"), \
            mock.patch("modules.sd_samplers_common.sampling_prepare"), \
            mock.patch("comfy.sampler_helpers.prepare_model_patcher", side_effect=fake_prepare_mp), \
            mock.patch("comfy.samplers.get_total_hook_groups_in_conds", return_value=1):
        switched = sd_samplers_common.apply_refiner(cfg_den, torch.zeros((1, 4, 4, 4)))
        has_state = getattr(cfg_den, "_refiner_hook_state", None) is not None
        sampler_cls = sampling_host.a1111_sampler_class()
        fake_sampler = types.SimpleNamespace(
            model_wrap_cfg=cfg_den,
            model_wrap=None,
            sampler_extra_args={},
            callback_state=None,
            func=lambda *a, **k: torch.zeros((1, 4, 4, 4)),
        )
        sampler_cls(fake_sampler, {}).sample(
            None, None, {"model_options": {"transformer_options": {"sample_sigmas": None}}}, None, torch.zeros((1, 4, 4, 4))
        )
    a1111_refiner_ok = (
        switched is True
        and a1111_new_batch.call_count == 1
        and has_state
        and getattr(cfg_den, "_refiner_hook_state", None) is None
        and "registered_hooks" not in ref_unet_a1111.model_options
        and a1111_events == ["restore_a1111"]
    )
    refiner_ok = (
        sc_nat == []
        and sc_ab == ["setup_conds"]
        and ("new_batch", "refiner") in ev_nat
        and ("patch_unet", True, False) in ev_nat
        and ("new_batch", "refiner") in ev_ab
        and ("patch_unet", True, False) in ev_ab
        and a1111_refiner_ok
    )
    checks["refiner prepares/restores hooks and runs compile new_batch + patch_unet natively"] = (
        prepared_ok and cleanup_ok and refiner_ok
    )

    from PIL import Image
    from modules import modelloader, upscaler_utils

    class _MockConvUpscaler(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 3, 3, padding=1)

        def forward(self, x):
            return self.conv(x)

        def to(self, target):
            # Flip dtype to force new tensor allocation like CPU <-> CUDA transfers.
            if target == "sim_gpu":
                return super().to(dtype=torch.float64)
            return super().to(dtype=torch.float32)

    img_tiny = Image.new("RGB", (8, 8), (64, 128, 192))
    upscaler_net = _MockConvUpscaler()
    with torch.inference_mode():
        upscaler_utils.upscale_with_offload(upscaler_net, img_tiny, device="sim_gpu", tile_size=0)
    was_normal_after_hires = not upscaler_net.conv.weight.is_inference()
    upscaler_utils.upscale_with_offload(upscaler_net, img_tiny, device="sim_gpu", tile_size=0)

    loaded_in_inf = [None]
    fake_desc = types.SimpleNamespace(
        architecture=types.SimpleNamespace(name="MockArch"),
        supports_half=True,
        supports_bfloat16=False,
        eval=lambda: None,
        half=lambda: loaded_in_inf.__setitem__(0, loaded_in_inf[0].to(torch.float16) if hasattr(loaded_in_inf[0], "to") else None),
    )
    conv_load = torch.nn.Conv2d(3, 3, 1)
    loaded_in_inf[0] = conv_load
    with torch.inference_mode():
        with mock.patch.object(modelloader, "_init_spandrel_extra_archs"), \
                mock.patch.object(modelloader, "load_torch_file", side_effect=lambda *a, **k: {"w": torch.ones(2)}), \
                mock.patch("spandrel.ModelLoader") as mock_loader:
            def _load_sd(_sd):
                t = torch.nn.Conv2d(3, 3, 1)
                fake_desc.half = lambda: t.to(torch.float16)
                fake_desc._inner = t
                return fake_desc

            mock_loader.return_value.load_from_state_dict.side_effect = _load_sd
            desc = modelloader.load_spandrel_model("mock.pth", device=devices.cpu, prefer_half=True)
    checks["upscaler load and offload stay outside inference_mode across Hires to Extras reuse"] = (
        was_normal_after_hires
        and not desc._inner.weight.is_inference()
    )

    from modules import face_restoration_utils

    class _DummyRestorer(face_restoration_utils.CommonFaceRestoration):
        def __init__(self, tmp_dir):
            super().__init__(tmp_dir)
            self.moves = []

        def get_device(self):
            return "sim_gpu"

        def load_net(self):
            class _Net(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.conv = torch.nn.Conv2d(3, 3, 1)

                def to(self, target):
                    if target == "sim_gpu":
                        return super().to(dtype=torch.float64)
                    return super().to(dtype=torch.float32)

            return _Net()

    with tempfile.TemporaryDirectory() as face_dir:
        unused_restorer = _DummyRestorer(face_dir)
        unused_restorer.send_model_to(devices.cpu)
        unused_not_loaded = "face_helper" not in unused_restorer.__dict__

        active_restorer = _DummyRestorer(face_dir)
        det_moves = []
        parse_moves = []

        class _Part(torch.nn.Module):
            def __init__(self, log):
                super().__init__()
                self.w = torch.nn.Conv2d(3, 3, 1)
                self._log = log

            def to(self, target):
                self._log.append(target)
                return super().to(dtype=(torch.float64 if target == "sim_gpu" else torch.float32))

        fake_helper = types.SimpleNamespace(
            device=devices.cpu,
            face_det=_Part(det_moves),
            face_parse=_Part(parse_moves),
        )
        orig_create_helper = face_restoration_utils.create_face_helper
        with torch.inference_mode(), \
                mock.patch.object(face_restoration_utils, "prepare_free_memory"), \
                mock.patch.object(face_restoration_utils, "create_face_helper", return_value=fake_helper), \
                mock.patch.object(face_restoration_utils, "restore_with_face_helper", return_value="ok_face"), \
                mock.patch.object(devices, "torch_gc") as mock_gc:
            res_face = active_restorer.restore_with_helper(None, lambda x: x)
            first_det_moves = list(det_moves)
            det_moves.clear()
            parse_moves.clear()
            res_face2 = active_restorer.restore_with_helper(None, lambda x: x)

        loaded_ok = (
            res_face == "ok_face"
            and res_face2 == "ok_face"
            and active_restorer.net is not None
            and not active_restorer.net.conv.weight.is_inference()
            and not fake_helper.face_det.w.weight.is_inference()
        )
        offloaded_ok = (
            first_det_moves == [devices.cpu]
            and det_moves == ["sim_gpu", devices.cpu]
            and parse_moves == ["sim_gpu", devices.cpu]
            and mock_gc.call_count >= 2
        )

        # Verify unload_model_weights triggers offload_face_restorers
        with mock.patch.object(shared, "face_restorers", [unused_restorer, active_restorer]), \
                mock.patch.object(sd_models.model_data, "sd_model", types.SimpleNamespace(sd_checkpoint_info=types.SimpleNamespace(title="ckpt_x"))), \
                mock.patch("modules.sd_models.model_management.unload_all_models"), \
                mock.patch("modules.sd_models.forge_memory.drop_unloaded_models"), \
                mock.patch("modules.sd_models.model_management.soft_empty_cache"):
            det_moves.clear()
            parse_moves.clear()
            sd_models.unload_model_weights()
        unload_hook_ok = (
            "face_helper" not in unused_restorer.__dict__
            and det_moves == [devices.cpu]
            and parse_moves == [devices.cpu]
        )
        _ = orig_create_helper

    checks["face restorers default face_restoration_unload=True and offload cleanly without lazy loading"] = (
        shared.opts.get_default("face_restoration_unload") is True
        and unused_not_loaded
        and loaded_ok
        and offloaded_ok
        and unload_hook_ok
    )

    def _composite_tiles_checks():
        from unittest import mock
        import numpy as np
        import torch.nn as nn
        import torch.nn.functional as F
        from PIL import Image
        from modules import upscaler_utils

        class _MockTileUpscaler(nn.Module):
            def __init__(self, dtype=torch.float32, fail_bf16=False):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(1, dtype=dtype), requires_grad=False)
                self.fail_bf16 = fail_bf16
                self.calls = []
                self.bf16_failures = 0

            def forward(self, x):
                self.calls.append((tuple(x.shape), x.dtype))
                if self.fail_bf16 and x.dtype == torch.bfloat16:
                    self.bf16_failures += 1
                    raise RuntimeError("expected m1 and m2 to have the same dtype")
                return F.interpolate(x.float(), scale_factor=2, mode="nearest").to(dtype=x.dtype)

        prev_comp = shared.opts.data.get("composite_tiles_on_gpu", False)
        prev_pbar = shared.opts.data.get("enable_upscale_progressbar", True)
        prev_interrupted = shared.state.interrupted
        try:
            default_comp_ok = (
                shared.opts.get_default("composite_tiles_on_gpu") is False
                and getattr(shared.opts, "composite_tiles_on_gpu", None) is False
            )

            # Default False routes to CPU path
            shared.opts.data["composite_tiles_on_gpu"] = False
            rgb_small = Image.new("RGB", (20, 20), (80, 140, 200))
            with mock.patch.object(upscaler_utils, "upscale_with_model_cpu", return_value="cpu_path") as m_cpu, mock.patch.object(
                upscaler_utils, "upscale_with_model_gpu", side_effect=AssertionError("unexpected gpu path")
            ):
                cpu_dispatch_ok = upscaler_utils.upscale_with_model(_MockTileUpscaler(), rgb_small, tile_size=16, tile_overlap=4) == "cpu_path"
                cpu_dispatch_ok = cpu_dispatch_ok and m_cpu.call_count == 1

            # Enabled path: non-multiple (37, 29) constant + smooth gradient RGB and RGBA, full tile sizes, 4-tile no-skip
            shared.opts.data["composite_tiles_on_gpu"] = True
            shared.opts.data["enable_upscale_progressbar"] = False
            shared.state.interrupted = False

            const_rgb = Image.new("RGB", (37, 29), (80, 140, 200))
            const_model = _MockTileUpscaler()
            out_const_rgb = upscaler_utils.upscale_with_model(const_model, const_rgb, tile_size=16, tile_overlap=4)
            const_arr = np.asarray(out_const_rgb, dtype=np.int16)
            expected_rgb = np.array([80, 140, 200], dtype=np.int16)
            const_rgb_ok = (
                out_const_rgb.size == (74, 58)
                and len(const_model.calls) == 9
                and all(s == (1, 3, 16, 16) for s, _ in const_model.calls)
                and int(np.max(np.abs(const_arr - expected_rgb))) <= 1
            )

            const_rgba = Image.new("RGBA", (37, 29), (80, 140, 200, 255))
            out_const_rgba = upscaler_utils.upscale_with_model(_MockTileUpscaler(), const_rgba, tile_size=16, tile_overlap=4)
            rgba_pil_ok = out_const_rgba.size == (74, 58) and int(np.max(np.abs(np.asarray(out_const_rgba, dtype=np.int16) - expected_rgb))) <= 1

            # 4-channel tensor directly preserves 4 channels cleanly
            tensor4 = torch.full((1, 4, 29, 37), 0.5, dtype=torch.float32)
            out_tensor4 = upscaler_utils.upscale_tensor_tiles(_MockTileUpscaler(), tensor4, tile_size=16, tile_overlap=4)
            tensor4_ok = (
                out_tensor4 is not None
                and tuple(out_tensor4.shape) == (1, 4, 58, 74)
                and float(torch.max(torch.abs(out_tensor4 - 0.5)).item()) < 1e-5
            )

            # Smooth horizontal/vertical gradient matches full-frame upscale without edge seams
            ys_grid, xs_grid = np.meshgrid(np.linspace(0, 255, 29), np.linspace(0, 255, 37), indexing="ij")
            grad_arr = np.stack([xs_grid, ys_grid, (xs_grid + ys_grid) * 0.5], axis=-1).round().clip(0, 255).astype(np.uint8)
            grad_img = Image.fromarray(grad_arr, mode="RGB")
            grad_tiled = upscaler_utils.upscale_with_model(_MockTileUpscaler(), grad_img, tile_size=16, tile_overlap=4)
            grad_full = upscaler_utils.upscale_with_model(_MockTileUpscaler(), grad_img, tile_size=0, tile_overlap=4)
            grad_diff = int(np.max(np.abs(np.asarray(grad_tiled, dtype=np.int16) - np.asarray(grad_full, dtype=np.int16))))
            grad_ok = grad_tiled.size == (74, 58) and grad_diff <= 1

            # <=4 tiles still tile when tile_size > 0 and <= tile_size / tile_size=0 run in 1 call
            four_tile_model = _MockTileUpscaler()
            _ = upscaler_utils.upscale_with_model(four_tile_model, rgb_small, tile_size=16, tile_overlap=4)
            four_tile_ok = len(four_tile_model.calls) == 4 and all(s == (1, 3, 16, 16) for s, _ in four_tile_model.calls)

            single_tile_model = _MockTileUpscaler()
            single_out = upscaler_utils.upscale_with_model(single_tile_model, Image.new("RGB", (16, 12), (10, 20, 30)), tile_size=16, tile_overlap=4)
            single_ok = single_out.size == (32, 24) and len(single_tile_model.calls) == 1

            # Interrupted stops cleanly returning original image
            shared.state.interrupted = True
            int_model = _MockTileUpscaler()
            int_out = upscaler_utils.upscale_with_model(int_model, rgb_small, tile_size=16, tile_overlap=4)
            interrupted_ok = int_out is rgb_small and len(int_model.calls) == 0
            shared.state.interrupted = False

            # bfloat16 -> float32 fallback persists across subsequent tiles
            bf16_model = _MockTileUpscaler(dtype=torch.bfloat16, fail_bf16=True)
            bf16_out = upscaler_utils.upscale_with_model(bf16_model, rgb_small, tile_size=16, tile_overlap=4)
            bf16_ok = (
                bf16_out.size == (40, 40)
                and bf16_model.weight.dtype == torch.float32
                and bf16_model.bf16_failures == 1
                and len(bf16_model.calls) == 5
            )
        finally:
            shared.opts.data["composite_tiles_on_gpu"] = prev_comp
            shared.opts.data["enable_upscale_progressbar"] = prev_pbar
            shared.state.interrupted = prev_interrupted

        return (
            default_comp_ok
            and cpu_dispatch_ok
            and const_rgb_ok
            and rgba_pil_ok
            and tensor4_ok
            and grad_ok
            and four_tile_ok
            and single_ok
            and interrupted_ok
            and bf16_ok
        )

    checks["composite_tiles_on_gpu defaults False, blends non-multiple tiles smoothly, and handles bf16 fallback"] = _composite_tiles_checks()

    from modules_forge import vision_tools

    saved_tool = dict(vision_tools._LOADED_TOOL)
    saved_lotus = dict(vision_tools._LOTUS_VAE_CACHE)
    orig_sd_model = sd_models.model_data.sd_model
    try:
        vision_tools._LOADED_TOOL.update({"key": ("birefnet", "/tmp/b.safetensors"), "obj": object(), "patchers": ()})
        vision_tools._LOTUS_VAE_CACHE.update({"path": "/tmp/lotus_vae.safetensors", "vae": types.SimpleNamespace(patcher=None)})
        with mock.patch.object(sd_models.model_data, "sd_model", types.SimpleNamespace(sd_checkpoint_info=types.SimpleNamespace(title="ckpt_vis"))), \
                mock.patch("modules.sd_models.model_management.unload_all_models"), \
                mock.patch("modules.sd_models.forge_memory.drop_unloaded_models"), \
                mock.patch("modules.face_restoration_utils.offload_face_restorers"), \
                mock.patch("modules.sd_models.model_management.soft_empty_cache"), \
                mock.patch.object(vision_tools, "unload_vision_models", wraps=vision_tools.unload_vision_models) as spy_unload_loaded:
            res_loaded = sd_models.unload_model_weights()
        loaded_ok = (
            spy_unload_loaded.call_count == 1
            and "ckpt_vis" in res_loaded
            and vision_tools._LOADED_TOOL == {"key": None, "obj": None, "patchers": ()}
            and vision_tools._LOTUS_VAE_CACHE == {"path": None, "vae": None}
        )

        vision_tools._LOADED_TOOL.update({"key": ("sam3", "/tmp/s.safetensors"), "obj": object(), "patchers": ()})
        vision_tools._LOTUS_VAE_CACHE.update({"path": None, "vae": None})
        with mock.patch.object(sd_models.model_data, "sd_model", None), \
                mock.patch("modules.sd_models.model_management.soft_empty_cache"), \
                mock.patch.object(vision_tools, "has_cached_models", wraps=vision_tools.has_cached_models) as spy_has_tool, \
                mock.patch.object(vision_tools, "unload_vision_models", wraps=vision_tools.unload_vision_models) as spy_unload_tool:
            sd_models.unload_model_weights()
        tool_only_ok = (
            spy_has_tool.call_count == 1
            and spy_unload_tool.call_count == 1
            and vision_tools._LOADED_TOOL == {"key": None, "obj": None, "patchers": ()}
        )

        vision_tools._LOADED_TOOL.update({"key": None, "obj": None, "patchers": ()})
        vision_tools._LOTUS_VAE_CACHE.update({"path": "/tmp/lotus_vae.safetensors", "vae": types.SimpleNamespace(patcher=None)})
        with mock.patch.object(sd_models.model_data, "sd_model", None), \
                mock.patch("modules.sd_models.model_management.soft_empty_cache"), \
                mock.patch.object(vision_tools, "has_cached_models", wraps=vision_tools.has_cached_models) as spy_has_lotus, \
                mock.patch.object(vision_tools, "unload_vision_models", wraps=vision_tools.unload_vision_models) as spy_unload_lotus:
            sd_models.unload_model_weights()
        lotus_only_ok = (
            spy_has_lotus.call_count == 1
            and spy_unload_lotus.call_count == 1
            and vision_tools._LOTUS_VAE_CACHE == {"path": None, "vae": None}
        )

        with mock.patch.object(sd_models.model_data, "sd_model", None), \
                mock.patch.object(vision_tools, "has_cached_models", wraps=vision_tools.has_cached_models) as spy_has_empty, \
                mock.patch.object(vision_tools, "unload_vision_models") as spy_noop:
            res_empty = sd_models.unload_model_weights()
        noop_ok = spy_has_empty.call_count == 1 and spy_noop.call_count == 0 and res_empty == "No model is currently loaded"

        # load_model unloads cached vision/3D/SR models before loading a new checkpoint
        load_order = []
        vision_tools._LOADED_TOOL.update({"key": ("hunyuan3d", "/tmp/hy.safetensors"), "obj": object(), "patchers": ()})
        vision_tools._LOTUS_VAE_CACHE.update({"path": None, "vae": None})
        orig_unload_vis = vision_tools.unload_vision_models

        def spy_vis_unload():
            load_order.append("unload_vision")
            return orig_unload_vis()

        def fake_load_a1111(*args, **kwargs):
            load_order.append("load_checkpoint")
            return types.SimpleNamespace(
                sd_checkpoint_info=fake_ckpt_info,
                forge_objects=types.SimpleNamespace(),
                load_settings={},
                _separate_te_loaded=True,
            )

        fake_ckpt_info = types.SimpleNamespace(
            filename="/tmp/new_ckpt.safetensors",
            title="new_ckpt.safetensors",
            short_title="new_ckpt",
            sha256="0" * 64,
            is_safetensors=True,
        )
        with mock.patch.object(sd_models.model_data, "loaded_sd_models", []), \
                mock.patch.object(sd_models.model_data, "sd_model", None), \
                mock.patch.object(sd_models.model_data, "set_sd_model", lambda m, already_loaded=False: None), \
                mock.patch.object(sd_models.role_loader, "reject", lambda path: None), \
                mock.patch.object(sd_models.role_loader, "native_diffusion_model", lambda path: None), \
                mock.patch.object(sd_models, "force_memory_deallocation", lambda: load_order.append("force_dealloc")), \
                mock.patch.object(sd_models, "get_checkpoint_state_dict", lambda info, timer: ({}, None)), \
                mock.patch.object(sd_models, "get_empty_cond", lambda m: None), \
                mock.patch.object(sd_models.sd_vae, "delete_base_vae", lambda: None), \
                mock.patch.object(sd_models.sd_vae, "clear_loaded_vae", lambda: None), \
                mock.patch.object(sd_models.sd_vae, "resolve_vae", lambda filename: types.SimpleNamespace(tuple=lambda: (None, "none"))), \
                mock.patch.object(sd_models.sd_vae, "load_vae", lambda m, vf, vs: None), \
                mock.patch.object(sd_models.script_callbacks, "model_loaded_callback", lambda m: None), \
                mock.patch.object(sd_models.forge_loader, "load_model_for_a1111", side_effect=fake_load_a1111), \
                mock.patch.object(vision_tools, "has_cached_models", wraps=vision_tools.has_cached_models) as spy_load_has, \
                mock.patch.object(vision_tools, "unload_vision_models", side_effect=spy_vis_unload):
            sd_models.load_model(fake_ckpt_info)

        load_unloads_vision_ok = (
            spy_load_has.call_count == 1
            and load_order[:3] == ["unload_vision", "force_dealloc", "load_checkpoint"]
            and not vision_tools.has_cached_models()
        )

        # Intra-generation swaps (SkipWritingToConfig), same-checkpoint forced_reload, active-job preprocessors,
        # and active_tool_scope() preserve cached tools while deferred 3D/SR tools still unload on job checkpoint load.
        def _run_load(ckpt_info, *, forced_reload=False, loaded_list=None):
            with mock.patch.object(sd_models.model_data, "loaded_sd_models", loaded_list if loaded_list is not None else []), \
                    mock.patch.object(sd_models.model_data, "sd_model", None), \
                    mock.patch.object(sd_models.model_data, "set_sd_model", lambda m, already_loaded=False: None), \
                    mock.patch.object(sd_models.role_loader, "reject", lambda path: None), \
                    mock.patch.object(sd_models.role_loader, "native_diffusion_model", lambda path: None), \
                    mock.patch.object(sd_models, "force_memory_deallocation", lambda: None), \
                    mock.patch.object(sd_models, "complete_model_teardown", lambda m: None), \
                    mock.patch.object(sd_models, "get_checkpoint_state_dict", lambda info, timer: ({}, None)), \
                    mock.patch.object(sd_models, "get_empty_cond", lambda m: None), \
                    mock.patch.object(sd_models.sd_vae, "delete_base_vae", lambda: None), \
                    mock.patch.object(sd_models.sd_vae, "clear_loaded_vae", lambda: None), \
                    mock.patch.object(sd_models.sd_vae, "resolve_vae", lambda filename: types.SimpleNamespace(tuple=lambda: (None, "none"))), \
                    mock.patch.object(sd_models.sd_vae, "load_vae", lambda m, vf, vs: None), \
                    mock.patch.object(sd_models.script_callbacks, "model_loaded_callback", lambda m: None), \
                    mock.patch.object(sd_models.forge_loader, "load_model_for_a1111", side_effect=fake_load_a1111):
                return sd_models.load_model(ckpt_info, forced_reload=forced_reload)

        # a) SkipWritingToConfig (Hires/refiner swap) keeps cached vision tool
        vision_tools._LOADED_TOOL.update({"key": ("depth_anything_3", "/tmp/da3.safetensors"), "obj": object(), "patchers": ()})
        with sd_models.SkipWritingToConfig():
            _run_load(fake_ckpt_info)
        keep_on_skip_ok = vision_tools.has_cached_models()

        # b) forced_reload=True on the SAME checkpoint keeps cached tool
        existing_same = types.SimpleNamespace(filename=fake_ckpt_info.filename, sd_checkpoint_info=fake_ckpt_info)
        _run_load(fake_ckpt_info, forced_reload=True, loaded_list=[existing_same])
        keep_on_same_forced_ok = vision_tools.has_cached_models()

        # c) Active job (both job_count=-1 from state.begin() and job_count>0) keeps cached ControlNet preprocessor across checkpoint reload, but still unloads standalone 3D/SR tools
        with mock.patch.object(shared.state, "job_count", -1):
            _run_load(fake_ckpt_info)
            keep_prep_in_begin_job_ok = vision_tools.has_cached_models()
        with mock.patch.object(shared.state, "job_count", 1):
            _run_load(fake_ckpt_info)
            keep_prep_in_job_ok = keep_prep_in_begin_job_ok and vision_tools.has_cached_models()
            vision_tools._LOADED_TOOL.update({"key": ("trellis2", "/tmp/tr.safetensors"), "obj": object(), "patchers": ()})
            _run_load(fake_ckpt_info)
            unload_3d_in_job_ok = not vision_tools.has_cached_models()

        # d) active_tool_scope prevents concurrent load_model / unload_vision_models from evicting live patchers
        live_patcher = object()
        unloaded_during_scope = []
        vision_tools._LOADED_TOOL.update({"key": ("sam3d_body", "/tmp/s3d.safetensors"), "obj": object(), "patchers": (live_patcher,)})
        with mock.patch("modules_forge.forge_memory.unload_patcher", side_effect=lambda p: unloaded_during_scope.append(p)):
            with vision_tools.active_tool_scope():
                assert vision_tools.is_in_use()
                _run_load(fake_ckpt_info)
                still_alive_mid_forward = vision_tools.has_cached_models() and not unloaded_during_scope
            assert not vision_tools.is_in_use()
            _run_load(fake_ckpt_info)
            unloaded_after_scope = (not vision_tools.has_cached_models()) and unloaded_during_scope == [live_patcher]

        load_guard_ok = (
            keep_on_skip_ok
            and keep_on_same_forced_ok
            and keep_prep_in_job_ok
            and unload_3d_in_job_ok
            and still_alive_mid_forward
            and unloaded_after_scope
        )
    finally:
        vision_tools._LOADED_TOOL.clear()
        vision_tools._LOADED_TOOL.update(saved_tool)
        vision_tools._LOTUS_VAE_CACHE.clear()
        vision_tools._LOTUS_VAE_CACHE.update(saved_lotus)
        sd_models.model_data.sd_model = orig_sd_model

    checks["unload_model_weights and load_model use vision_tools.has_cached_models() and unload cached vision/3D/SR models before checkpoint loads"] = (
        loaded_ok and tool_only_ok and lotus_only_ok and noop_ok and load_unloads_vision_ok and load_guard_ok
    )

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        checks = core_memory_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_core_memory_fixes():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
