import importlib
import importlib.util
import logging
import os
import subprocess
import sys
import tempfile

ALIAS_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "modules_forge", "compat", "ldm_patched_alias.py")
REAL_FILE = "raise RuntimeError('the ldm_patched directory on disk was loaded')\n"
TOY_TREE = {
    "toy_torch.py": "def randn_like(x):\n    return 'real'\n",
    "comfy/model_management.py": "current_loaded_models = []\n",
    "comfy/checkpoint_pickle.py": "",
    "comfy/ldm/modules/attention.py": "class CrossAttention:\n    def forward(self):\n        return 'original'\n",
    "comfy/k_diffusion/sampling.py": "import toy_torch as torch\n\n\ndef sample_euler():\n    return torch.randn_like(0)\n",
    "comfy/cldm/cldm.py": "class ControlNet:\n    pass\n",
    "modules_forge/path_utils.py": "models_dir = 'models'\n",
    "modules_forge/nodes_frozen/nodes.py": "class KSampler:\n    pass\n",
    "ldm_patched/__init__.py": REAL_FILE,
    "ldm_patched/modules/model_management.py": REAL_FILE,
    "ldm_patched/ldm/modules/attention.py": REAL_FILE,
    "ldm_patched/helpers/torch_compile.py": REAL_FILE,
    "ldm_patched/utils/path_utils.py": REAL_FILE,
    "third_party.py": "import ldm_patched.k_diffusion.sampling\n",
}


def build_tree(root):
    for relative, text in TOY_TREE.items():
        path = os.path.join(root, *relative.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)


def load_alias():
    spec = importlib.util.spec_from_file_location("ldm_patched_alias_under_test", ALIAS_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fails_cleanly(name):
    try:
        importlib.import_module(name)
    except ModuleNotFoundError:
        return True
    return False


def run_toy_checks(root):
    sys.path.insert(0, root)
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logging.getLogger().addHandler(handler)

    alias = load_alias()
    alias.install()
    alias.install()

    import comfy
    import comfy.model_management as mm
    import comfy.ldm.modules.attention as att
    import comfy.k_diffusion.sampling as samp
    import comfy.cldm.cldm as cldm
    import modules_forge.path_utils
    import modules_forge.nodes_frozen.nodes
    import third_party  # noqa: F401
    import ldm_patched.modules.model_management as amm
    from ldm_patched.modules import model_management as amm2
    import ldm_patched.ldm.modules.attention as aatt
    import ldm_patched.k_diffusion.sampling as asamp
    from ldm_patched.controlnet import cldm as acldm
    import ldm_patched.utils.path_utils as apu
    from ldm_patched.contrib import nodes as anodes

    checks = {}
    checks["finder first in sys.meta_path and installed once"] = isinstance(sys.meta_path[0], alias.Finder) and sum(isinstance(f, alias.Finder) for f in sys.meta_path) == 1
    checks["same model_management"] = amm is mm and amm2 is mm
    checks["same attention"] = aatt is att
    checks["same k_diffusion.sampling"] = asamp is samp
    checks["controlnet to comfy.cldm"] = acldm is cldm
    checks["path_utils redirect"] = apu is modules_forge.path_utils
    checks["frozen nodes redirect"] = anodes is modules_forge.nodes_frozen.nodes
    amm.current_loaded_models.append(1)
    checks["same current_loaded_models list"] = mm.current_loaded_models == [1]
    checks["__spec__ of the target kept"] = mm.__spec__.name == "comfy.model_management" and att.__spec__.name == "comfy.ldm.modules.attention"
    checks["leaf modules without __path__"] = not hasattr(mm, "__path__") and not hasattr(att, "__path__") and not hasattr(samp, "__path__")

    class Hijack:
        def randn_like(self, x):
            return "hijack"

    asamp.torch = Hijack()
    checks["monkeypatch through the alias reaches the module"] = samp.sample_euler() == "hijack"
    aatt.CrossAttention.forward = lambda self: "patched"
    checks["class patch through the alias"] = att.CrossAttention().forward() == "patched"
    checks["reload of the comfy module"] = importlib.reload(mm) is sys.modules["comfy.model_management"] is sys.modules["ldm_patched.modules.model_management"]
    on_disk = os.path.join(root, "ldm_patched")
    checks["ldm_patched on disk never loaded"] = not any((getattr(m, "__file__", None) or "").startswith(on_disk) for m in list(sys.modules.values()))
    checks["no attributes left on the comfy package"] = not any(hasattr(comfy, n) for n in ("path_utils", "utils", "contrib", "nodes_frozen", "nodes"))
    checks["names without target fail cleanly"] = all(fails_cleanly(n) for n in ("ldm_patched.pfn.x", "ldm_patched.helpers.torch_compile", "ldm_patched.taesd.taesd", "ldm_patched.modules.args_parser", "ldm_patched.modules.checkpoint_pickle", "ldm_patched.utils.other"))
    warnings = [r.getMessage() for r in records if r.levelno == logging.WARNING]
    third = [w for w in warnings if w.startswith("ldm_patched.k_diffusion.sampling ")]
    checks["one warning for a third-party importer"] = len(third) == 1 and os.path.join(root, "third_party.py") in third[0]
    checks["no warning for importers inside the repo"] = not any(w.startswith(("ldm_patched.modules.model_management ", "ldm_patched.ldm.modules.attention ", "ldm_patched.controlnet ")) for w in warnings)
    return checks


def test_toy_packages():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


def test_real_tree():
    import pytest

    if "comfy.model_management" not in sys.modules:
        pytest.skip("comfy is not imported")
    import comfy.model_management
    import comfy.ldm.modules.attention
    import comfy.k_diffusion.sampling
    import ldm_patched.modules.model_management
    import ldm_patched.ldm.modules.attention
    import ldm_patched.k_diffusion.sampling

    assert ldm_patched.modules.model_management is comfy.model_management
    assert ldm_patched.ldm.modules.attention is comfy.ldm.modules.attention
    assert ldm_patched.k_diffusion.sampling is comfy.k_diffusion.sampling


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        build_tree(tmp)
        failed = [name for name, ok in run_toy_checks(tmp).items() if not ok]
    for name in failed:
        print("FAIL", name)
    print("FAIL" if failed else "OK")
    sys.exit(1 if failed else 0)
