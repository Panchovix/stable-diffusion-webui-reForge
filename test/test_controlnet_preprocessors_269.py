import importlib
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks():
    legacy_ext = os.path.join(ROOT, "extensions-builtin", "forge_legacy_preprocessors")
    normalbae_ext = os.path.join(ROOT, "extensions-builtin", "forge_preprocessor_normalbae")
    for path in (legacy_ext, normalbae_ext):
        if path not in sys.path:
            sys.path.insert(0, path)

    # Register legacy and normalbae preprocessors exactly as startup does.
    importlib.import_module("scripts.legacy_preprocessors")
    importlib.import_module("scripts.preprocessor_normalbae")
    from modules_forge.shared import supported_preprocessors

    img = np.random.RandomState(0).randint(0, 256, (64, 64, 3), dtype=np.uint8)
    checks = {}

    # 1. pidinet: imports cleanly without basicsr and runs all modes + LegacyPreprocessor wrappers
    with mock.patch.dict(sys.modules, {"basicsr": None, "basicsr.utils": None}):
        if "annotator.pidinet.model" in sys.modules:
            importlib.reload(sys.modules["annotator.pidinet.model"])
        import annotator.pidinet as pidinet_pkg
        from annotator.pidinet.model import pidinet

        assert "basicsr" not in {k for k, v in sys.modules.items() if v is not None}
        pidinet_pkg.netNetwork = pidinet().eval()
        raw_soft = pidinet_pkg.apply_pidinet(img)
        raw_safe = pidinet_pkg.apply_pidinet(img, is_safe=True)
        raw_filt = pidinet_pkg.apply_pidinet(img, apply_fliter=True)
        out_scribble = supported_preprocessors["scribble_pidinet"](img, resolution=64)
        out_softedge = supported_preprocessors["softedge_pidinet"](img, resolution=64)
        out_pidisafe = supported_preprocessors["softedge_pidisafe"](img, resolution=64)
        out_t2ia = supported_preprocessors["t2ia_sketch_pidi"](img, resolution=64)

    checks["pidinet imports without basicsr and produces (64,64,3) uint8 across scribble/softedge/pidisafe/t2ia"] = (
        raw_soft.shape == (64, 64)
        and raw_safe.shape == (64, 64)
        and raw_filt.shape == (64, 64)
        and all(
            isinstance(o, np.ndarray) and o.shape == (64, 64, 3) and o.dtype == np.uint8
            for o in (out_scribble, out_softedge, out_pidisafe, out_t2ia)
        )
    )

    # 2. uniformer (seg_ufade20k): pure-Python addict.Dict fallback + optional yapf + Config + init_segmentor + forward
    with mock.patch.dict(
        sys.modules,
        {"addict": None, "yapf": None, "yapf.yapflib": None, "yapf.yapflib.yapf_api": None, "mmcv": None, "mmseg": None},
    ):
        for mod_name in [k for k in list(sys.modules) if k.startswith("annotator.mmpkg") or k.startswith("annotator.uniformer")]:
            sys.modules.pop(mod_name, None)
        import annotator.uniformer as uniformer_pkg
        from annotator.mmpkg.mmcv.utils import config as mmcv_config

        d_fallback = mmcv_config.Dict({"a": {"b": 1}, "items_list": [{"c": 2}]})
        d_fallback.update({"a": {"d": 3}})
        assert d_fallback.a.b == 1 and d_fallback.a.d == 3
        assert d_fallback.items_list[0].c == 2
        plain_d = d_fallback.to_dict()
        assert type(plain_d) is dict and type(plain_d["a"]) is dict and type(plain_d["items_list"][0]) is dict

        uniformer_pkg.model = uniformer_pkg.init_segmentor(
            uniformer_pkg.config_file, checkpoint=None, device="cpu"
        )
        uniformer_pkg.model.CLASSES = uniformer_pkg.get_palette("ade")
        cfg_pretty = uniformer_pkg.model.cfg.pretty_text
        raw_uni = uniformer_pkg.apply_uniformer(img)
        seg_uni = supported_preprocessors["seg_ufade20k"](img, resolution=64)

    checks["uniformer runs with pure-Python addict.Dict fallback, optional yapf, Config.fromfile, and seg_ufade20k forward"] = (
        isinstance(cfg_pretty, str)
        and "UniFormer" in cfg_pretty
        and isinstance(raw_uni, np.ndarray)
        and raw_uni.shape == (64, 64, 3)
        and raw_uni.dtype == np.uint8
        and isinstance(seg_uni, np.ndarray)
        and seg_uni.shape == (64, 64, 3)
        and seg_uni.dtype == np.uint8
    )

    # 3. normalbae & normal_bae_variant: get_dtype() + float scaling + delegation + M8 model_management unload
    import scripts.preprocessor_normalbae as nb_mod
    from comfy import model_management

    pp_nb = supported_preprocessors["normalbae"]
    pp_var = supported_preprocessors["normal_bae_variant"]
    pp_nb.model_patcher = None

    with mock.patch.object(nb_mod, "load_file_from_url", return_value="/nonexistent/scannet.pt"), \
         mock.patch.object(nb_mod, "load_checkpoint", side_effect=lambda _path, m: m):
        out_nb = pp_nb(img, resolution=64)
        out_var = pp_var(img, resolution=64)
        loaded_after_var1 = [
            m for m in model_management.current_loaded_models
            if m.model is not None and id(m.model.model) == id(pp_nb.model_patcher.model)
        ]
        out_var2 = pp_var(img, resolution=64)
        loaded_after_var2 = [
            m for m in model_management.current_loaded_models
            if m.model is not None and id(m.model.model) == id(pp_nb.model_patcher.model)
        ]
        out_nb_after_unload = pp_nb(img, resolution=64)

    checks["normalbae and normal_bae_variant pass ModelPatcher load/unpatch, unload via model_management twice, share resolution slider, and match bit-for-bit"] = (
        pp_nb.model_patcher is not None
        and callable(getattr(pp_nb.model_patcher.model, "get_dtype", None))
        and pp_nb.model_patcher.model_dtype() == torch.float32
        and loaded_after_var1 == []
        and loaded_after_var2 == []
        and pp_var.resolution.gradio_update_kwargs.get("visible") is True
        and pp_var.resolution.gradio_update_kwargs.get("value") == 512
        and isinstance(out_nb, np.ndarray)
        and out_nb.shape == (64, 64, 3)
        and out_nb.dtype == np.uint8
        and np.array_equal(out_nb, out_var)
        and np.array_equal(out_nb, out_var2)
        and np.array_equal(out_nb, out_nb_after_unload)
    )

    # 4. Lazy imports (depth_anything_v2, depth_anything, oneformer, mediapipe_face) & install.py metadata
    def _no_subprocess(*args, **kwargs):
        raise AssertionError(f"subprocess unexpectedly called: {args}")

    blocked_opt = {
        "depth_anything_v2": None,
        "depth_anything_v2.dpt": None,
        "depth_anything_v2.util": None,
        "depth_anything_v2.util.transform": None,
        "depth_anything": None,
        "depth_anything.dpt": None,
        "depth_anything.util": None,
        "depth_anything.util.transform": None,
        "fvcore": None,
        "mediapipe": None,
    }
    with mock.patch.dict(sys.modules, blocked_opt), \
         mock.patch("subprocess.check_call", side_effect=_no_subprocess):
        for mod_name in (
            "annotator.depth_anything_v2",
            "annotator.depth_anything",
            "annotator.oneformer",
            "annotator.oneformer.api",
            "annotator.mediapipe_face",
            "annotator.mediapipe_face.mediapipe_face_common",
        ):
            sys.modules.pop(mod_name, None)

        da2_mod = importlib.import_module("annotator.depth_anything_v2")
        da_mod = importlib.import_module("annotator.depth_anything")
        of_mod = importlib.import_module("annotator.oneformer")
        mp_mod = importlib.import_module("annotator.mediapipe_face")

        err_msgs = {}
        try:
            da2_mod.DepthAnythingV2Detector(torch.device("cpu"))
        except RuntimeError as exc:
            err_msgs["da2"] = str(exc)
        try:
            da_mod.DepthAnythingDetector(torch.device("cpu"))
        except RuntimeError as exc:
            err_msgs["da"] = str(exc)
        try:
            of_mod.OneformerDetector(of_mod.OneformerDetector.configs["ade20k"])(img)
        except RuntimeError as exc:
            err_msgs["oneformer"] = str(exc)
        try:
            mp_mod.apply_mediapipe_face(img)
        except RuntimeError as exc:
            err_msgs["mediapipe"] = str(exc)

    # Scenario B: modern mediapipe>=0.10.30 without mp.solutions or without face_mesh
    fake_mp_no_sol = types.ModuleType("mediapipe")
    fake_mp_no_sol.__version__ = "1.3.0"
    fake_mp_empty_sol = types.ModuleType("mediapipe")
    fake_mp_empty_sol.__version__ = "0.10.32"
    fake_mp_empty_sol.solutions = types.SimpleNamespace()

    saved_mp_mods = {
        k: sys.modules.get(k)
        for k in ("mediapipe", "annotator.mediapipe_face.mediapipe_face_common")
        if k in sys.modules
    }
    try:
        sys.modules.pop("annotator.mediapipe_face.mediapipe_face_common", None)
        sys.modules["mediapipe"] = fake_mp_no_sol
        try:
            mp_mod.apply_mediapipe_face(img)
        except RuntimeError as exc:
            err_msgs["mediapipe_no_sol"] = str(exc)

        sys.modules.pop("annotator.mediapipe_face.mediapipe_face_common", None)
        sys.modules["mediapipe"] = fake_mp_empty_sol
        try:
            mp_mod.apply_mediapipe_face(img)
        except RuntimeError as exc:
            err_msgs["mediapipe_empty_sol"] = str(exc)
    finally:
        for k in ("mediapipe", "annotator.mediapipe_face.mediapipe_face_common"):
            if k in saved_mp_mods:
                sys.modules[k] = saved_mp_mods[k]
            else:
                sys.modules.pop(k, None)

    legacy_install = open(os.path.join(legacy_ext, "install.py"), encoding="utf-8").read()
    cn_install = open(os.path.join(ROOT, "extensions-builtin", "sd_forge_controlnet", "install.py"), encoding="utf-8").read()

    checks["optional preprocessors import lazily without subprocess and raise clear RuntimeErrors; install.py uses importlib.metadata"] = (
        "depth_anything_v2" in err_msgs.get("da2", "")
        and "--skip-install" in err_msgs.get("da2", "")
        and "--skip-prepare-environment" in err_msgs.get("da2", "")
        and "depth_anything" in err_msgs.get("da", "")
        and "--skip-install" in err_msgs.get("da", "")
        and "--skip-prepare-environment" in err_msgs.get("da", "")
        and "fvcore" in err_msgs.get("oneformer", "")
        and "--skip-install" in err_msgs.get("oneformer", "")
        and "mediapipe<0.10.30" in err_msgs.get("mediapipe", "")
        and "--skip-install" in err_msgs.get("mediapipe", "")
        and "--skip-prepare-environment" in err_msgs.get("mediapipe", "")
        and "mediapipe<0.10.30" in err_msgs.get("mediapipe_no_sol", "")
        and "0.10.21" in err_msgs.get("mediapipe_no_sol", "")
        and "1.3.0" in err_msgs.get("mediapipe_no_sol", "")
        and "--skip-install" in err_msgs.get("mediapipe_no_sol", "")
        and "--skip-prepare-environment" in err_msgs.get("mediapipe_no_sol", "")
        and "mediapipe<0.10.30" in err_msgs.get("mediapipe_empty_sol", "")
        and "0.10.21" in err_msgs.get("mediapipe_empty_sol", "")
        and "0.10.32" in err_msgs.get("mediapipe_empty_sol", "")
        and "--skip-install" in err_msgs.get("mediapipe_empty_sol", "")
        and "--skip-prepare-environment" in err_msgs.get("mediapipe_empty_sol", "")
        and "importlib.metadata" in legacy_install
        and "pkg_resources" not in legacy_install
        and "depth_anything_v2" in legacy_install
        and "importlib.metadata" in cn_install
        and "pkg_resources" not in cn_install
    )

    failed = [name for name, ok in checks.items() if not ok]
    for name, ok in checks.items():
        print(f"{'ok' if ok else 'FAIL'}  {name}")
    return len(failed)


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        failed = run_checks()
    if failed:
        print("FAILED:", failed)
        return 1
    print("OK")
    return 0


def test_controlnet_preprocessors_269():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
