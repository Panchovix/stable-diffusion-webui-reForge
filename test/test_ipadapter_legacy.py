import importlib
import importlib.util
import os
import subprocess
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IPA_ROOT = os.path.join(ROOT, "extensions-builtin", "sd_forge_ipadapter")
CN_ROOT = os.path.join(ROOT, "extensions-builtin", "sd_forge_controlnet")
LEGACY_ROOT = os.path.join(ROOT, "extensions-builtin", "forge_legacy_preprocessors")


def load_ipadapter_module():
    for p in (IPA_ROOT, CN_ROOT):
        if p not in sys.path:
            sys.path.insert(0, p)
    path = os.path.join(IPA_ROOT, "scripts", "forge_ipadapter.py")
    spec = importlib.util.spec_from_file_location("forge_ipadapter", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_legacy_preprocessor_module():
    if LEGACY_ROOT not in sys.path:
        sys.path.insert(0, LEGACY_ROOT)
    path = os.path.join(LEGACY_ROOT, "legacy_preprocessors", "preprocessor.py")
    spec = importlib.util.spec_from_file_location("legacy_preprocessor", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ipadapter_legacy_checks():
    import torch
    import comfy.model_base
    import comfy.supported_models
    from modules_forge.unet_patcher import UnetPatcher

    ipa_mod = load_ipadapter_module()
    legacy_mod = load_legacy_preprocessor_module()
    from lib_ipadapter.IPAdapterPlus import ImageProjModel, MLPProjModelFaceId, ProjModelFaceIdPlus, Resampler
    checks = {}
    cpu = torch.device("cpu")

    def make_process():
        base = comfy.model_base.BaseModel(
            comfy.supported_models.SD15({"disable_unet_model_creation": True}),
            comfy.model_base.ModelType.EPS,
            device=cpu,
        )
        unet = UnetPatcher(base, cpu, cpu)
        sd_model = types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=unet))
        return types.SimpleNamespace(sd_model=sd_model)

    # 1) Legacy FaceID (tensor input [512])
    faceid_sd = {
        "image_proj": MLPProjModelFaceId(cross_attention_dim=768, id_embeddings_dim=512, num_tokens=4).state_dict(),
        "ip_adapter": {
            "0.to_q_lora.down.weight": torch.zeros((4, 768), dtype=torch.float32),
            "1.to_k_ip.weight": torch.zeros((768, 768), dtype=torch.float32),
        },
    }
    patcher_faceid = ipa_mod.IPAdapterPatcher(faceid_sd, "ip-adapter-faceid_sd15.bin")
    proc_faceid = make_process()
    face_tensor = torch.randn((512,), dtype=torch.float32)
    patcher_faceid.process_before_every_sampling(proc_faceid, face_tensor, None)
    attn2_faceid = proc_faceid.sd_model.forge_objects.unet.model_options["transformer_options"].get("patches_replace", {}).get("attn2", {})
    checks["IPAdapterPatcher handles legacy FaceID 1D tensor input and installs attn2 patches"] = len(attn2_faceid) > 0

    # 2) Legacy FaceID Plus v2 (FaceIdPlusInput)
    faceid_plus_sd = {
        "image_proj": ProjModelFaceIdPlus(cross_attention_dim=768, id_embeddings_dim=512, clip_embeddings_dim=1280, num_tokens=4).state_dict(),
        "ip_adapter": {
            "0.to_q_lora.down.weight": torch.zeros((4, 768), dtype=torch.float32),
            "1.to_k_ip.weight": torch.zeros((768, 768), dtype=torch.float32),
        },
    }
    patcher_plus = ipa_mod.IPAdapterPatcher(faceid_plus_sd, "ip-adapter-faceid-plusv2_sd15.bin")
    patcher_plus.faceid_v2 = True
    patcher_plus.weight_v2 = True
    proc_plus = make_process()
    face_plus_in = legacy_mod.FaceIdPlusInput(
        face_embed=torch.randn((1, 512), dtype=torch.float32),
        clip_embed={"hidden_states": [torch.zeros((1, 257, 1280)), torch.randn((1, 257, 1280)), torch.zeros((1, 257, 1280))]},
    )
    patcher_plus.process_before_every_sampling(proc_plus, face_plus_in, None)
    attn2_plus = proc_plus.sd_model.forge_objects.unet.model_options["transformer_options"].get("patches_replace", {}).get("attn2", {})
    checks["IPAdapterPatcher handles legacy FaceIdPlusInput and installs attn2 patches"] = len(attn2_plus) > 0

    # 3) InsightFaceModel.run_model error formatting without NameError
    class NoFaces:
        def get(self, img):
            return []

    model_no_face = legacy_mod.InsightFaceModel()
    model_no_face.load_model = lambda: None
    model_no_face.model = NoFaces()
    import numpy as np
    err_msg = ""
    try:
        model_no_face.run_model(np.zeros((16, 16, 3), dtype=np.uint8))
    except Exception as e:
        err_msg = str(e)
    checks["InsightFaceModel.run_model raises clean Exception without NameError when no face is found"] = (
        err_msg == "Insightface: No face found in image."
    )

    # 4) Default target_blocks is None (not (None,)) and legacy CLIP vision dict inputs work for standard & Plus SD1.5/SDXL
    std_sd15 = {
        "image_proj": ImageProjModel(cross_attention_dim=768, clip_embeddings_dim=1024, clip_extra_context_tokens=4).state_dict(),
        "ip_adapter": {"1.to_k_ip.weight": torch.zeros((768, 768), dtype=torch.float32)},
    }
    patcher_std = ipa_mod.IPAdapterPatcher(std_sd15, "ip-adapter_sd15.safetensors")
    legacy_clip_std = {
        "image_embeds": torch.randn((1, 1024), dtype=torch.float32),
        "hidden_states": [torch.zeros((1, 257, 1280)), torch.randn((1, 257, 1280)), torch.zeros((1, 257, 1280))],
    }
    proc_std = make_process()
    patcher_std.process_before_every_sampling(proc_std, legacy_clip_std, None)
    attn2_std = proc_std.sd_model.forge_objects.unet.model_options["transformer_options"].get("patches_replace", {}).get("attn2", {})

    plus_sdxl = {
        "image_proj": Resampler(dim=1280, depth=4, dim_head=64, heads=20, num_queries=16, embedding_dim=1280, output_dim=2048, ff_mult=4).state_dict(),
        "ip_adapter": {"1.to_k_ip.weight": torch.zeros((2048, 2048), dtype=torch.float32)},
    }
    patcher_plus_sdxl = ipa_mod.IPAdapterPatcher(plus_sdxl, "ip-adapter-plus_sdxl_vit-h.safetensors")
    legacy_clip_plus = {
        "image_embeds": torch.randn((1, 1280), dtype=torch.float32),
        "hidden_states": [torch.zeros((1, 257, 1280)), torch.randn((1, 257, 1280)), torch.zeros((1, 257, 1280))],
    }
    proc_plus_sdxl = make_process()
    patcher_plus_sdxl.process_before_every_sampling(proc_plus_sdxl, legacy_clip_plus, None)
    attn2_plus_sdxl = proc_plus_sdxl.sd_model.forge_objects.unet.model_options["transformer_options"].get("patches_replace", {}).get("attn2", {})

    checks["IPAdapterPatcher sets target_blocks=None and supports legacy CLIP vision dicts for standard SD1.5 and Plus SDXL"] = (
        patcher_std.target_blocks is None
        and patcher_plus_sdxl.target_blocks is None
        and len(attn2_std) > 0
        and len(attn2_plus_sdxl) > 0
        and "weight_type" not in legacy_clip_std
        and "weight_type" not in legacy_clip_plus
    )

    # 5) IP-Adapter ignores dict soft_weighting (non-Balanced Control Mode) on SD1.5 & SDXL
    soft_dict = {"input": [0.5] * 12, "middle": [1.0], "output": [0.5] * 12}
    std_sd15_kv = {
        "image_proj": std_sd15["image_proj"],
        "ip_adapter": {
            "1.to_k_ip.weight": torch.zeros((768, 768), dtype=torch.float32),
            "1.to_v_ip.weight": torch.zeros((768, 768), dtype=torch.float32),
        },
    }

    patcher_std_dict = ipa_mod.IPAdapterPatcher(std_sd15_kv, "ip-adapter_sd15_dict_test.safetensors")
    patcher_std_dict.strength = 0.75
    patcher_std_dict.positive_advanced_weighting = soft_dict
    proc_std_dict = make_process()
    patcher_std_dict.process_before_every_sampling(proc_std_dict, legacy_clip_std, None)
    attn2_std_dict = proc_std_dict.sd_model.forge_objects.unet.model_options["transformer_options"].get("patches_replace", {}).get("attn2", {})
    first_patch = next(iter(attn2_std_dict.values()))
    q_dummy = torch.zeros((2, 16, 768), dtype=torch.float32)
    kv_dummy = torch.zeros((2, 4, 768), dtype=torch.float32)
    patch_out_dict = first_patch(
        q_dummy, kv_dummy, kv_dummy,
        {"cond_or_uncond": [0, 1], "n_heads": 8, "original_shape": (2, 4, 4, 4), "sigmas": torch.tensor([1.0]), "transformer_index": 0},
    )

    gen = torch.Generator().manual_seed(42)
    xl_k_w = torch.randn((2048, 2048), generator=gen, dtype=torch.float32) * 0.05
    xl_v_w = torch.randn((2048, 2048), generator=gen, dtype=torch.float32) * 0.05
    plus_sdxl_kv = {
        "image_proj": plus_sdxl["image_proj"],
        "ip_adapter": {
            "1.to_k_ip.weight": xl_k_w,
            "1.to_v_ip.weight": xl_v_w,
        },
    }
    patcher_xl_dict = ipa_mod.IPAdapterPatcher(plus_sdxl_kv, "ip-adapter-plus_sdxl_vit-h.safetensors")
    patcher_xl_dict.strength = 0.8
    patcher_xl_dict.positive_advanced_weighting = soft_dict
    proc_xl_dict = make_process()
    patcher_xl_dict.process_before_every_sampling(proc_xl_dict, legacy_clip_plus, None)
    attn2_xl_dict = proc_xl_dict.sd_model.forge_objects.unet.model_options["transformer_options"].get("patches_replace", {}).get("attn2", {})

    checks["IP-Adapter ignores dict soft_weighting (non-Balanced Control Mode) on SD1.5 and SDXL without error"] = (
        len(attn2_std_dict) == 16
        and patch_out_dict.shape == q_dummy.shape
        and len(attn2_xl_dict) > 0
    )

    # 6) Legitimate list advanced_weighting on SDXL scales element-wise with target_blocks and matches scalar output
    patcher_xl_list = ipa_mod.IPAdapterPatcher(plus_sdxl_kv, "ip-adapter-plus_sdxl_vit-h.safetensors")
    patcher_xl_list.positive_advanced_weighting = [0.6] * 70
    patcher_xl_list.target_blocks = ",".join(["0.5"] * 11)
    proc_xl_list = make_process()
    patcher_xl_list.process_before_every_sampling(proc_xl_list, legacy_clip_plus, None)
    attn2_xl_list = proc_xl_list.sd_model.forge_objects.unet.model_options["transformer_options"].get("patches_replace", {}).get("attn2", {})

    patcher_xl_scalar = ipa_mod.IPAdapterPatcher(plus_sdxl_kv, "ip-adapter-plus_sdxl_vit-h.safetensors")
    patcher_xl_scalar.strength = 0.3
    proc_xl_scalar = make_process()
    patcher_xl_scalar.process_before_every_sampling(proc_xl_scalar, legacy_clip_plus, None)
    attn2_xl_scalar = proc_xl_scalar.sd_model.forge_objects.unet.model_options["transformer_options"].get("patches_replace", {}).get("attn2", {})

    q_xl = torch.randn((2, 16, 2048), generator=gen, dtype=torch.float32)
    kv_xl = torch.randn((2, 4, 2048), generator=gen, dtype=torch.float32)
    xl_extra = {"cond_or_uncond": [0, 1], "n_heads": 8, "original_shape": (2, 4, 4, 4), "sigmas": torch.tensor([1.0]), "transformer_index": 0}
    out_xl_list = attn2_xl_list[("input", 4, 0)](q_xl, kv_xl, kv_xl, xl_extra)
    out_xl_scalar = attn2_xl_scalar[("input", 4, 0)](q_xl, kv_xl, kv_xl, xl_extra)
    scaled_w = attn2_xl_list[("input", 4, 0)].weights[0]

    checks["IP-Adapter SDXL list advanced_weighting with target_blocks scales element-wise and matches equivalent scalar output"] = (
        len(attn2_xl_list) > 0
        and isinstance(scaled_w, list)
        and abs(scaled_w[0] - 0.3) < 1e-6
        and out_xl_list.shape == q_xl.shape
        and torch.allclose(out_xl_list, out_xl_scalar, atol=1e-5)
    )

    # 7) ControlNet UI resets control_mode only when preprocessor hides it (not when hidden by native family) in model_changed and build_sliders
    from unittest import mock
    from lib_controlnet import external_code, global_state
    from lib_controlnet.controlnet_ui.controlnet_ui_group import ControlNetUiGroup
    from modules_forge import native_pipeline
    cn_script_path = os.path.join(CN_ROOT, "scripts", "controlnet.py")
    cn_spec = importlib.util.spec_from_file_location("test_cn_script_ipa", cn_script_path)
    cn_mod = importlib.util.module_from_spec(cn_spec)
    cn_spec.loader.exec_module(cn_mod)

    dummy_slider = types.SimpleNamespace(gradio_update_kwargs={"visible": False})
    fake_ipa_preproc = types.SimpleNamespace(
        name="ip-adapter_clip_sd15",
        show_control_mode=False,
        do_not_need_model=False,
        slider_resolution=dummy_slider,
        slider_1=dummy_slider,
        slider_2=dummy_slider,
        use_soft_projection_in_hr_fix=False,
        process_before_every_sampling=lambda p, c, m, *a, **k: (c, m),
    )
    fake_canny_preproc = types.SimpleNamespace(
        name="canny",
        show_control_mode=True,
        do_not_need_model=False,
        slider_resolution=dummy_slider,
        slider_1=dummy_slider,
        slider_2=dummy_slider,
        use_soft_projection_in_hr_fix=False,
        process_before_every_sampling=lambda p, c, m, *a, **k: (c, m),
    )

    # Test model_changed across IP-Adapter (resets) and Canny on classic vs native (native hides without resetting)
    with mock.patch.object(global_state, "get_filtered_controlnet_names", return_value=["None"]):
        with mock.patch.object(global_state, "get_preprocessor", return_value=fake_ipa_preproc), \
             mock.patch.object(native_pipeline, "applies", return_value=False):
            _, mc_ipa = ControlNetUiGroup.model_changed("IP-Adapter", "ip-adapter_clip_sd15")
        with mock.patch.object(global_state, "get_preprocessor", return_value=fake_canny_preproc), \
             mock.patch.object(native_pipeline, "applies", return_value=True):
            _, mc_canny_native = ControlNetUiGroup.model_changed("Canny", "canny")
        with mock.patch.object(global_state, "get_preprocessor", return_value=fake_canny_preproc), \
             mock.patch.object(native_pipeline, "applies", return_value=False):
            _, mc_canny_classic = ControlNetUiGroup.model_changed("Canny", "canny")

    # Test real register_build_sliders handler via FakeComponent
    change_handlers = []

    class FakeComponent:
        def change(self, fn=None, inputs=None, outputs=None, **kwargs):
            change_handlers.append((self, fn, inputs, outputs, kwargs))

    group = ControlNetUiGroup.__new__(ControlNetUiGroup)
    for key in external_code.ControlNetUnit.infotext_fields():
        setattr(group, key, FakeComponent())
    for attr in ("type_filter", "union_control_type", "model", "advanced", "refresh_models"):
        setattr(group, attr, FakeComponent())
    group.prevent_next_n_module_update = 0
    group.prevent_next_n_slider_value_update = 0
    ControlNetUiGroup.register_build_sliders(group)
    build_sliders_fn = [h[1] for h in change_handlers if h[0] is group.module][0]

    with mock.patch.object(global_state, "get_preprocessor", return_value=fake_ipa_preproc), \
         mock.patch.object(native_pipeline, "applies", return_value=False):
        bs_ipa_cm = build_sliders_fn("ip-adapter_clip_sd15", False)[-1]
    with mock.patch.object(global_state, "get_preprocessor", return_value=fake_canny_preproc), \
         mock.patch.object(native_pipeline, "applies", return_value=True):
        bs_canny_native_cm = build_sliders_fn("canny", False)[-1]
    with mock.patch.object(global_state, "get_preprocessor", return_value=fake_canny_preproc), \
         mock.patch.object(native_pipeline, "applies", return_value=False):
        bs_canny_classic_cm = build_sliders_fn("canny", False)[-1]

    checks["ControlNet model_changed and build_sliders reset control_mode for hidden-mode preprocessors but preserve it on native families"] = (
        mc_ipa.get("visible") is False
        and mc_ipa.get("value") == external_code.ControlMode.BALANCED.value
        and mc_canny_native.get("visible") is False
        and "value" not in mc_canny_native
        and mc_canny_classic.get("visible") is True
        and "value" not in mc_canny_classic
        and bs_ipa_cm.get("visible") is False
        and bs_ipa_cm.get("value") == external_code.ControlMode.BALANCED.value
        and bs_canny_native_cm.get("visible") is False
        and "value" not in bs_canny_native_cm
        and bs_canny_classic_cm.get("visible") is True
        and "value" not in bs_canny_classic_cm
    )

    # 8) controlnet.py skips soft_weighting when preprocessor.show_control_mode is False
    seen_adv = []
    fake_model = types.SimpleNamespace(
        strength=1.0, start_percent=0.0, end_percent=1.0,
        positive_advanced_weighting=None, negative_advanced_weighting=None,
        advanced_frame_weighting=None, advanced_sigma_weighting=None,
        target_blocks=None, control_type=None,
        process_before_every_sampling=lambda p, c, m, *a, **k: seen_adv.append(fake_model.positive_advanced_weighting),
    )
    fake_unit = external_code.ControlNetUnit(
        enabled=True,
        control_mode=external_code.ControlMode.CONTROL,
        weight=0.7,
        guidance_start=0.0,
        guidance_end=1.0,
    )
    fake_params = types.SimpleNamespace(
        unit=fake_unit,
        model=fake_model,
        preprocessor=fake_ipa_preproc,
        unet_model_class=None,
        control_cond=torch.zeros((1, 3, 8, 8)),
        control_mask=None,
        control_cond_for_hr_fix=None,
        control_mask_for_hr_fix=None,
    )
    cn_inst = cn_mod.ControlNetForForgeOfficial()
    fake_p = types.SimpleNamespace(is_hr_pass=False, iteration=0, batch_size=1, sd_model=types.SimpleNamespace(is_sdxl=True))
    cn_inst.process_unit_before_every_sampling(fake_p, fake_unit, fake_params)

    checks["ControlNet skips soft_weighting for preprocessors with show_control_mode=False even under ControlMode.CONTROL"] = (
        seen_adv == [None]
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
        importlib.import_module("modules.processing")
        checks = ipadapter_legacy_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_ipadapter_legacy():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
