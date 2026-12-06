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
    from lib_ipadapter.IPAdapterPlus import MLPProjModelFaceId, ProjModelFaceIdPlus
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
