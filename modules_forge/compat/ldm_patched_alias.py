import importlib
import importlib.abc
import importlib.util
import logging
import os
import sys

ROOT = "ldm_patched"
PREFIXES = [
    (ROOT + ".modules", "comfy"),
    (ROOT + ".ldm", "comfy.ldm"),
    (ROOT + ".k_diffusion", "comfy.k_diffusion"),
    (ROOT + ".controlnet", "comfy.cldm"),
]
FROZEN_NODES = ["nodes", "nodes_freelunch", "nodes_hypertile", "nodes_model_downscale", "nodes_photomaker", "nodes_sag",
                "nodes_stable3d", "nodes_tomesd", "nodes_video_model"]
REDIRECTS = {ROOT + ".utils.path_utils": "modules_forge.path_utils"}
REDIRECTS.update({f"{ROOT}.contrib.{name}": f"modules_forge.nodes_frozen.{name}" for name in FROZEN_NODES})
SYNTHESIZED = {ROOT, ROOT + ".utils", ROOT + ".contrib"}
NO_TARGET = {ROOT + ".modules.args_parser", ROOT + ".modules.checkpoint_pickle"}
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
THIRD_PARTY = os.path.join(REPO, "extensions") + os.sep
_warned = set()


def target_for(name):
    if name in REDIRECTS:
        return REDIRECTS[name]
    for prefix, target in PREFIXES:
        if name == prefix or name.startswith(prefix + "."):
            return target + name[len(prefix):]
    return None


def _importer():
    frame = sys._getframe(1)
    while frame is not None and (frame.f_code.co_filename.startswith("<") or frame.f_code.co_filename == __file__
                                 or frame.f_globals.get("__name__", "").partition(".")[0] == "importlib"):
        frame = frame.f_back
    return os.path.abspath(frame.f_code.co_filename) if frame is not None else None


def _warn_once(name, target):
    if name in _warned:
        return
    _warned.add(name)
    importer = _importer()
    if importer is not None and importer.startswith(REPO + os.sep) and not importer.startswith(THIRD_PARTY):
        return
    logging.warning("%s is a compatibility alias of %s and will be removed (imported from %s)", name, target, importer)


class _Synthesized(importlib.abc.Loader):
    def exec_module(self, module):
        pass


class _Alias(importlib.abc.Loader):
    def __init__(self, target):
        self.target = target

    def create_module(self, spec):
        module = importlib.import_module(self.target)
        self.spec = module.__spec__
        return module

    def exec_module(self, module):
        module.__spec__ = self.spec


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name != ROOT and not name.startswith(ROOT + "."):
            return None
        if name in SYNTHESIZED:
            return importlib.util.spec_from_loader(name, _Synthesized(), is_package=True)
        if name in NO_TARGET:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        destination = target_for(name)
        if destination is None:
            return None
        destination_spec = importlib.util.find_spec(destination)
        if destination_spec is None:
            return None
        _warn_once(name, destination)
        return importlib.util.spec_from_loader(name, _Alias(destination), is_package=destination_spec.submodule_search_locations is not None)


def install():
    if not any(isinstance(finder, Finder) for finder in sys.meta_path):
        sys.meta_path.insert(0, Finder())
