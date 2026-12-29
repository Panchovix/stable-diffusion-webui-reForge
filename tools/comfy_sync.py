import argparse
import ast
import hashlib
import importlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import types
import warnings

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONTRACT = os.path.join(REPO, "tools", "comfy_contract.json")
UPSTREAM = os.path.join(REPO, "comfy_upstream.txt")
REQUIREMENTS = os.path.join(REPO, "requirements_versions.txt")
PATCHES_DIR = os.path.join(REPO, "patches", "comfy")
PATCH_MANIFEST = os.path.join(PATCHES_DIR, "manifest.json")
VENDORED = ["comfy", "node_helpers.py"]
ALLOWED_PATCH_FILES = {"node_helpers.py"}
SCAN_DIRS = ["modules", "modules_forge", "extensions-builtin", "ldm", "sgm"]
UPSTREAM_KEYS = ["commit", "describe", "date", "comfy_kitchen", "comfy_aimdo", "transformers", "huggingface_hub", "node_helpers_sha256"]
PINS = {"comfy-kitchen": "comfy_kitchen", "comfy-aimdo": "comfy_aimdo", "transformers": "transformers", "huggingface-hub": "huggingface_hub"}
THIRD_PARTY = [
    "comfy.samplers.calc_cond_uncond_batch",
    "comfy.ldm.modules.attention.optimized_attention",
    "comfy.ldm.modules.attention.CrossAttention",
    "comfy.ldm.modules.attention.BasicTransformerBlock",
    "comfy.model_management.current_loaded_models",
    "comfy.model_management.cast_to_device",
    "comfy.model_patcher.ModelPatcher",
    "comfy.model_patcher.set_model_options_patch_replace",
    "comfy.sd.VAE",
    "comfy.utils.load_torch_file",
    "comfy.utils.bislerp",
    "comfy.sdxl_clip.SDXLClipG",
    "comfy.sdxl_clip.SDXLClipModel",
    "comfy.sdxl_clip.SDXLRefinerClipModel",
    "comfy.ldm.modules.diffusionmodules.openaimodel",
    "comfy.clip_vision.clip_preprocess",
]
BODIES = [
    "comfy.samplers.sampling_function",
    "comfy.samplers.cfg_function",
    "comfy.samplers.calc_cond_batch",
    "comfy.samplers._calc_cond_batch",
    "comfy.samplers.get_area_and_mult",
    "comfy.model_patcher.ModelPatcher.clone",
    "comfy.model_patcher.ModelPatcher.pre_run",
    "comfy.model_patcher.ModelPatcher.cleanup",
    "comfy.model_patcher.ModelPatcher.prepare_state",
    "comfy.model_patcher.ModelPatcher.set_model_optimized_attention",
    "comfy.sd.load_state_dict_guess_config",
    "comfy.sd.VAE.__init__",
    "comfy.ops.pick_operations",
    "comfy.ldm.modules.attention.wrap_attn",
    "comfy.ldm.modules.attention.optimized_attention_for_device",
    "comfy.clip_model.CLIPTextModel_.forward",
    "comfy.clip_model.CLIPEmbeddings.forward",
    "comfy.k_diffusion.sampling.default_noise_sampler",
    "comfy.utils.set_attr",
    "comfy.utils.deepcopy_list_dict",
    "comfy.model_detection.model_config_from_unet_config",
    "comfy.supported_models_base.BASE.__getattr__",
    "comfy.model_management.LoadedModel.is_dead",
    "comfy.model_management.cleanup_models_gc",
    "comfy.model_patcher.ModelPatcher.load",
    "comfy.model_patcher.ModelPatcher.partially_load",
    "comfy.model_patcher.ModelPatcherDynamic.load",
    "comfy.model_management.free_memory",
    "comfy.controlnet.ControlLora.pre_run",
    "comfy.model_prefetch.make_prefetch_queue",
    "comfy.model_prefetch.cleanup_malloc_graph",
    "comfy.model_prefetch.cleanup_prefetch_queues",
    "comfy.model_prefetch.prefetch_queue_pop",
    "comfy.text_encoders.llama.VerifyTree.update",
    "comfy.text_encoders.llama.KVCacheModel.set_verification_tree",
    "comfy.text_encoders.llama.KVCacheModel.load",
    "comfy.text_encoders.llama.Llama2_.init_kv_cache",
    "comfy.text_encoders.llama.Llama2_.forward",
    "comfy.text_encoders.llama.BaseGenerate._logits",
    "comfy.text_encoders.llama.BaseQwen3.logits",
    "comfy.text_encoders.qwen35.Qwen35.prefill",
    "comfy.text_encoders.qwen35.Qwen35._generate_mtp",
    "comfy.text_encoders.qwen35.Qwen35.init_kv_cache",
    "comfy.text_encoders.qwen35.Qwen35.init_layer_caches",
    "comfy.text_encoders.qwen35.MTPHead.forward",
    "comfy.text_encoders.gemma4.Gemma4Transformer.forward",
    "comfy.text_encoders.gemma4.Gemma4Base.logits",
    "comfy.text_encoders.gemma4.Gemma4Base.init_kv_cache",
    "comfy.text_encoders.muse_glimmer.MuseGlimmerModel.forward",
    "comfy.text_encoders.muse_glimmer.MuseGlimmerModel.init_layer_caches",
    "comfy.text_encoders.muse_glimmer.MuseGlimmer.init_kv_cache",
]
HOST_BODIES = [
    "comfy.samplers.CFGGuider.sample",
    "comfy.samplers.CFGGuider.outer_sample",
    "comfy.samplers.CFGGuider.inner_sample",
    "comfy.samplers.CFGGuider.predict_noise",
    "comfy.samplers.Sampler.max_denoise",
    "comfy.samplers.KSAMPLER.sample",
    "comfy.samplers.process_conds",
    "comfy.samplers.calculate_sigmas",
    "comfy.samplers.KSampler.calculate_sigmas",
    "comfy.samplers.KSampler.set_steps",
    "comfy.samplers.KSampler.sample",
    "comfy.sampler_helpers.prepare_sampling",
    "comfy.sampler_helpers._prepare_sampling",
    "comfy.sampler_helpers.prepare_model_patcher",
    "comfy.sample.prepare_noise",
    "comfy.sample.sample_custom",
    "comfy.sample.fix_empty_latent_channels",
    "comfy.model_sampling.ModelSamplingDiscrete._register_schedule",
    "comfy.model_sampling.ModelSamplingDiscrete.set_sigmas",
    "comfy.model_sampling.rescale_zero_terminal_snr_sigmas",
    "comfy.model_sampling.EPS.noise_scaling",
    "comfy.model_sampling.CONST.noise_scaling",
]
HOST_SIGNATURES = [
    "comfy.samplers.CFGGuider",
    "comfy.samplers.CFGGuider.set_conds",
    "comfy.samplers.CFGGuider.set_cfg",
    "comfy.samplers.Sampler",
    "comfy.samplers.KSAMPLER",
    "comfy.samplers.KSampler",
    "comfy.samplers.SAMPLER_NAMES",
    "comfy.samplers.sampler_object",
    "comfy.samplers.cast_to_load_options",
    "comfy.sampler_helpers.cleanup_models",
    "comfy.model_sampling.ModelSamplingDiscrete",
    "comfy.model_sampling.ModelSamplingDiscrete.timestep",
    "comfy.model_sampling.ModelSamplingDiscrete.sigma",
    "comfy.model_sampling.EPS.inverse_noise_scaling",
    "comfy.model_sampling.CONST.inverse_noise_scaling",
]
RECIPE_KEYS = ["source", "symbol", "commit", "body_hash", "local_delta"]
ALIAS_MODULES = [
    "modules", "modules.model_management", "modules.model_patcher", "modules.samplers", "modules.sd", "modules.utils",
    "modules.ops", "modules.lora", "modules.sd1_clip", "modules.sdxl_clip", "modules.clip_model", "modules.clip_vision",
    "modules.controlnet", "modules.model_base", "modules.model_detection", "modules.model_sampling",
    "modules.latent_formats", "modules.supported_models", "modules.supported_models_base", "modules.conds",
    "modules.sampler_helpers", "modules.patcher_extension", "modules.weight_adapter", "modules.text_encoders",
    "ldm", "ldm.modules.attention", "ldm.modules.diffusionmodules.openaimodel", "ldm.util",
    "k_diffusion", "k_diffusion.sampling", "k_diffusion.utils", "k_diffusion.deis", "k_diffusion.sa_solver",
    "controlnet", "controlnet.cldm",
]
HOT_PATCHES = [
    "comfy.k_diffusion.sampling.torch",
    "comfy.supported_models.models",
    "comfy.ldm.modules.attention.register_attention_function",
    "comfy.ldm.modules.attention.flash_attn_wrapper",
    "comfy.model_management.cleanup_models_gc",
    "comfy.sd.VAE.decode",
    "comfy.sd.VAE.decode_tiled_",
    "comfy.text_encoders.tokenizer.FastTokenizer",
    "comfy.model_patcher.ModelPatcher.__init__",
    "comfy.model_patcher.ModelPatcher.clone",
    "comfy.model_patcher.ModelPatcher.match_multigpu_clones",
    "comfy.model_patcher.ModelPatcher.unpin_all_weights",
    "comfy.model_patcher.ModelPatcher.load",
    "comfy.model_patcher.ModelPatcher.unpatch_model",
    "comfy.model_patcher.ModelPatcher.partially_load",
    "comfy.model_patcher.ModelPatcher.detach",
    "comfy.model_patcher.ModelPatcher.cleanup",
    "comfy.model_patcher.ModelPatcherDynamic._vbar_get",
    "comfy.model_patcher.ModelPatcherDynamic.loaded_size",
    "comfy.model_patcher.ModelPatcherDynamic.restore_loaded_backups",
    "comfy.model_patcher.ModelPatcherDynamic.load",
    "comfy.model_patcher.ModelPatcherDynamic.partially_unload",
    "comfy.model_management.LoadedModel.model_memory_required",
    "comfy.model_management.LoadedModel.model_unload",
    "comfy.model_management.LoadedModel.is_dead",
    "comfy.model_management.free_memory",
    "comfy.model_management.load_models_gpu",
    "comfy.model_management.current_stream",
    "comfy.model_management.reset_cast_buffers",
    "comfy.ops.linear_input_act",
    "comfy.ops.cast_bias_weight",
    "comfy.ops.CombinedLinear.prepare",
    "comfy.controlnet.ControlLora.pre_run",
    "comfy.multigpu.MultiGPUThreadPool.__init__",
    "comfy.ldm.ace.music_flash.AceMusicFlashDiT.forward",
    "comfy.model_prefetch.malloc_graph_enabled",
    "comfy.model_prefetch.malloc_graph_begin",
    "comfy.model_prefetch.malloc_graph_end",
    "comfy.model_prefetch.cleanup_malloc_graph",
    "comfy.model_prefetch.pause_malloc_graph",
    "comfy.model_prefetch.malloc_graph_scope",
    "comfy.model_prefetch.malloc_graph_recording",
    "comfy.model_prefetch.make_prefetch_queue",
    "comfy.model_prefetch.prefetch_queue_pop",
    "comfy.model_prefetch.cleanup_prefetch_queues",
    "comfy.text_encoders.llama.FixedKV.cast",
    "comfy.text_encoders.llama.VerifyTree.update",
    "comfy.text_encoders.llama.Llama2_.forward",
    "comfy.text_encoders.llama.Llama2_.init_kv_cache",
    "comfy.text_encoders.llama.BaseGenerate._logits",
    "comfy.text_encoders.llama.BaseQwen3.logits",
    "comfy.text_encoders.qwen35.Qwen35.prefill",
    "comfy.text_encoders.qwen35.Qwen35.init_kv_cache",
    "comfy.text_encoders.qwen35.MTPHead.forward",
    "comfy.text_encoders.gemma4.Gemma4Transformer.forward",
    "comfy.text_encoders.gemma4.Gemma4Base.logits",
    "comfy.text_encoders.gemma4.Gemma4Base.init_kv_cache",
    "comfy.text_encoders.gemma4._fixed_kv_decode_mask",
    "comfy.text_encoders.muse_glimmer.MuseGlimmerModel.forward",
    "comfy.text_encoders.muse_glimmer.MuseGlimmer.init_kv_cache",
]
RUNTIME_IMPORTS = ["comfy.sd", "comfy.samplers", "comfy.controlnet", "comfy.lora"]
SD_BASES = ["SD15", "SD20", "SDXL", "SDXLRefiner"]
REGISTRY_KEYS = [("model_classes", "model class"), ("clip_types", "CLIP type"), ("latent_formats", "latent format")]


class Report:
    def __init__(self):
        self.red = 0
        self.yellow = 0

    def add(self, level, layer, message):
        if level == "red":
            self.red += 1
        elif level == "yellow":
            self.yellow += 1
        print(f"{level.upper():<7}{layer:<11}{message}")

    def finish(self):
        print(f"comfy_sync: {self.red} red, {self.yellow} yellow")
        return 1 if self.red else 0


def git(args, cwd=None, binary=False, env=None):
    if cwd is None:
        cwd = REPO
    run_env = dict(os.environ, GIT_OPTIONAL_LOCKS="0") if env is None else dict(env, GIT_OPTIONAL_LOCKS="0")
    result = subprocess.run(["git", "-C", cwd] + args, capture_output=True, text=not binary, env=run_env)
    if result.returncode:
        stderr = result.stderr.decode(errors="replace") if binary else result.stderr
        raise SystemExit(f"git {' '.join(args)} failed in {cwd}: {stderr.strip()}")
    return result.stdout


def repo_index_sha256(rel_path):
    return hashlib.sha256(git(["show", f":{rel_path}"], binary=True)).hexdigest()


def repo_vendored_entries():
    entries = set()
    for entry in git(["ls-files", "-s", "-z", "--"] + VENDORED).split("\0"):
        if entry:
            meta, path = entry.split("\t", 1)
            mode, blob, _ = meta.split()
            entries.add((mode, blob, path))
    return entries


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def read_upstream():
    info = {}
    for line in read(UPSTREAM).splitlines():
        key, _, value = line.partition("=")
        if key.strip():
            info[key.strip()] = value.strip()
    return info


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def version_key(version):
    return tuple(int(n) for n in re.findall(r"\d+", version))


_trees = {}


def tree(path):
    if path not in _trees:
        _trees[path] = ast.parse(read(path), filename=path)
    return _trees[path]


def module_path(dotted):
    base = os.path.join(REPO, *dotted.split("."))
    for candidate in (base + ".py", os.path.join(base, "__init__.py")):
        if os.path.isfile(candidate):
            return candidate
    return base if os.path.isdir(base) else None


def resolve(dotted):
    parts = dotted.split(".")
    for i in range(len(parts), 0, -1):
        path = module_path(".".join(parts[:i]))
        if path:
            return path, parts[i:]
    return None, parts


def submodules(directory):
    return {os.path.splitext(n)[0] for n in os.listdir(directory) if n != "__pycache__" and (n.endswith(".py") or os.path.isdir(os.path.join(directory, n)))}


def _collect(body, out):
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(node.name)
            continue
        if isinstance(node, ast.Assign):
            for target in node.targets:
                out.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and isinstance(node.target, ast.Name):
            out.add(node.target.id)
        elif isinstance(node, ast.Import):
            out.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            out.update(a.asname or a.name for a in node.names)
        for field in ("body", "orelse", "finalbody", "handlers"):
            _collect(getattr(node, field, None) or [], out)


_names = {}


def names_in(path):
    if path not in _names:
        if os.path.isdir(path):
            out = submodules(path)
        else:
            module = tree(path)
            out = set()
            _collect(module.body, out)
            out.update(name for node in ast.walk(module) if isinstance(node, ast.Global) for name in node.names)
            if os.path.basename(path) == "__init__.py":
                out |= submodules(os.path.dirname(path))
        _names[path] = out
    return _names[path]


def exists(dotted):
    path, rest = resolve(dotted)
    if path is None:
        return False
    if not rest:
        return True
    names = names_in(path)
    return rest[0] in names or "__getattr__" in names or (rest[0].startswith("__") and rest[0].endswith("__"))


def first_missing(dotted):
    path, rest = resolve(dotted)
    parts = dotted.split(".")
    return ".".join(parts[:len(parts) - len(rest) + 1])


def _find(body, name):
    found = None
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == name:
                found = node
            continue
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            found = node
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            found = node
        for field in ("body", "orelse", "finalbody", "handlers"):
            inner = _find(getattr(node, field, None) or [], name)
            if inner is not None:
                found = inner
    return found


def lookup(dotted):
    path, rest = resolve(dotted)
    if path is None or not rest or os.path.isdir(path):
        return path, None
    node, body = None, tree(path).body
    for name in rest:
        if node is not None and not isinstance(node, ast.ClassDef):
            return path, None
        node = _find(body, name)
        if node is None:
            return path, None
        body = node.body if isinstance(node, ast.ClassDef) else []
    return path, node


def params(fn):
    a = fn.args
    out = []
    positional = a.posonlyargs + a.args
    defaults = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)
    for i, (arg, default) in enumerate(zip(positional, defaults)):
        out.append([arg.arg, "posonly" if i < len(a.posonlyargs) else "pos", None if default is None else ast.unparse(default)])
    if a.vararg:
        out.append([a.vararg.arg, "var", None])
    for arg, default in zip(a.kwonlyargs, a.kw_defaults):
        out.append([arg.arg, "kwonly", None if default is None else ast.unparse(default)])
    if a.kwarg:
        out.append([a.kwarg.arg, "varkw", None])
    return out


def signature(dotted, depth=0):
    path, rest = resolve(dotted)
    if path is None:
        return None
    if not rest:
        return {"kind": "module"}
    _, node = lookup(dotted)
    if node is None:
        return None
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return {"kind": "function", "params": params(node)}
    if isinstance(node, ast.ClassDef):
        init = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
        return {"kind": "class", "params": params(init) if init else None}
    target = ast.unparse(node.value) if isinstance(node.value, ast.Attribute) else ""
    if target.startswith("comfy.") and depth < 3:
        found = signature(target, depth + 1)
        if found:
            return dict(found, via=target)
    return {"kind": "value"}


def compare_params(old, new):
    if old == new:
        return None, ""
    if old is None or new is None:
        return "yellow", "__init__ is now " + ("defined in the class" if old is None else "inherited")
    new_positional = [p[0] for p in new if p[1] in ("posonly", "pos")]
    for i, name in enumerate(p[0] for p in old if p[1] in ("posonly", "pos")):
        if i >= len(new_positional) or new_positional[i] != name:
            return "red", f"positional parameter {name} moved or removed"
    by_name = {p[0]: p for p in new}
    for name, kind, default in old:
        current = by_name.get(name)
        if current is None:
            return "red", f"parameter {name} removed"
        if kind in ("var", "varkw") and current[1] != kind:
            return "red", f"*{name} changed kind"
        if default is not None and current[2] is None and current[1] not in ("var", "varkw"):
            return "red", f"parameter {name} lost its default"
    old_names = {p[0] for p in old}
    for name, kind, default in new:
        if name not in old_names and default is None and kind not in ("var", "varkw"):
            return "red", f"new parameter {name} without default"
    return "yellow", "new parameters with a default or changed defaults"


def body_hash(dotted):
    path, node = lookup(dotted)
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None, None
    return hashlib.sha256(ast.unparse(node).encode("utf-8")).hexdigest(), (os.path.relpath(path, REPO).replace(os.sep, "/"), node.lineno, node.end_lineno)


def recipe_hash(clone, commit, source, symbol):
    if not git(["ls-tree", commit, "--", source], cwd=clone).strip():
        return None, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        module = ast.parse(git(["show", f"{commit}:{source}"], cwd=clone), filename=source)
    node, body = None, module.body
    for name in symbol.split("."):
        if node is not None and not isinstance(node, ast.ClassDef):
            return None, None
        node = _find(body, name)
        if node is None:
            return None, None
        body = node.body if isinstance(node, ast.ClassDef) else []
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return None, None
    return hashlib.sha256(ast.unparse(node).encode("utf-8")).hexdigest(), (node.lineno, node.end_lineno)


def contract_recipes():
    if not os.path.isfile(CONTRACT):
        return {}
    with open(CONTRACT, encoding="utf-8") as f:
        return json.load(f).get("recipes", {})


def contract_registry():
    if not os.path.isfile(CONTRACT):
        return {}
    with open(CONTRACT, encoding="utf-8") as f:
        return json.load(f).get("registry", {})


def load_alias():
    spec = importlib.util.spec_from_file_location("comfy_sync_alias", os.path.join(REPO, "modules_forge", "compat", "ldm_patched_alias.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_recipes_check():
    spec = importlib.util.spec_from_file_location("comfy_sync_recipes_check", os.path.join(REPO, "tools", "recipes_check.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def facade_symbols():
    out = []
    for node in tree(os.path.join(REPO, "modules_forge", "_comfy.py")).body:
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "comfy":
            out += [f"{node.module}.{a.name}" for a in node.names]
        elif isinstance(node, ast.Import):
            out += [a.name for a in node.names if a.name.split(".")[0] == "comfy"]
    return out


def bootstrap_flags():
    module = tree(os.path.join(REPO, "modules_forge", "bootstrap.py"))
    return sorted({n.value for n in ast.walk(module) if isinstance(n, ast.Constant) and isinstance(n.value, str) and re.fullmatch(r"--[a-z0-9_-]+", n.value)})


def cli_flags(source):
    out = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            out.update(a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.startswith("--"))
    return out


def registry(root=None):
    if root is None:
        root = REPO
    models = next(node.value for node in tree(os.path.join(root, "comfy", "supported_models.py")).body
                  if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "models" for t in node.targets))
    clip_type = next(node for node in tree(os.path.join(root, "comfy", "sd.py")).body if isinstance(node, ast.ClassDef) and node.name == "CLIPType")
    return {
        "model_classes": sorted(dotted_name(e) for e in models.elts),
        "clip_types": sorted(t.id for node in clip_type.body if isinstance(node, ast.Assign) for t in node.targets if isinstance(t, ast.Name)),
        "latent_formats": sorted(node.name for node in tree(os.path.join(root, "comfy", "latent_formats.py")).body if isinstance(node, ast.ClassDef)),
    }


def build_contract():
    alias = load_alias()
    names = ["ldm_patched." + n for n in ALIAS_MODULES] + sorted(alias.REDIRECTS)
    info = read_upstream()
    return {
        "comfy": {"commit": info.get("commit"), "describe": info.get("describe")},
        "python": "%d.%d" % sys.version_info[:2],
        "signatures": {name: signature(name) for name in sorted(set(facade_symbols() + THIRD_PARTY + HOST_BODIES + HOST_SIGNATURES))},
        "bodies": {name: body_hash(name)[0] for name in BODIES + HOST_BODIES},
        "alias": {name: alias.target_for(name) for name in names},
        "hot_patches": list(HOT_PATCHES),
        "flags": bootstrap_flags(),
        "recipes": contract_recipes(),
        "registry": dict(registry(), nofam_exceptions=contract_registry().get("nofam_exceptions", [])),
    }


def write_contract():
    contract = build_contract()
    missing = [n for n, v in list(contract["signatures"].items()) + list(contract["bodies"].items()) + list(contract["alias"].items()) if v is None]
    if missing:
        raise SystemExit("cannot write the contract, missing in the tree: " + ", ".join(missing))
    with open(CONTRACT, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(contract, indent=1, sort_keys=True) + "\n")
    print("written", os.path.relpath(CONTRACT, REPO))


def _is_allowed_vendored_path(rel_path):
    if not isinstance(rel_path, str) or not rel_path or "\\" in rel_path or rel_path.startswith("/"):
        return False
    parts = rel_path.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return False
    return rel_path in ALLOWED_PATCH_FILES or rel_path.startswith("comfy/")


def _patch_numstat_paths(patch_path):
    proc = subprocess.run(
        ["git", "-C", REPO, "apply", "--numstat", "-z", patch_path],
        capture_output=True,
        env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"),
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).decode(errors="replace").strip().splitlines()
        return None, detail[0] if detail else f"exit {proc.returncode}"
    tokens = proc.stdout.split(b"\0")
    paths = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if not tok:
            i += 1
            continue
        parts = tok.split(b"\t", 2)
        if len(parts) != 3:
            return None, f"unexpected numstat record: {tok!r}"
        path_bytes = parts[2]
        if path_bytes == b"":
            if i + 2 >= len(tokens):
                return None, "truncated rename record in patch numstat"
            paths.append(tokens[i + 1].decode("utf-8", errors="surrogateescape"))
            paths.append(tokens[i + 2].decode("utf-8", errors="surrogateescape"))
            i += 3
        else:
            paths.append(path_bytes.decode("utf-8", errors="surrogateescape"))
            i += 1
    return sorted(set(paths)), None


def load_patch_manifest(require_tracked=True):
    has_dir = os.path.isdir(PATCHES_DIR)
    has_manifest = os.path.isfile(PATCH_MANIFEST)
    disk_files = sorted(
        name for name in os.listdir(PATCHES_DIR)
        if name.endswith(".patch") and os.path.isfile(os.path.join(PATCHES_DIR, name))
    ) if has_dir else []
    if not has_manifest:
        if disk_files:
            return [], ["missing patches/comfy/manifest.json for tracked patch series"]
        return [], []

    errors = []
    try:
        with open(PATCH_MANIFEST, encoding="utf-8") as f:
            raw = json.load(f)
    except Exception as exc:
        return [], [f"cannot parse patches/comfy/manifest.json: {exc}"]

    if not isinstance(raw, dict) or not isinstance(raw.get("patches"), list):
        return [], ["patches/comfy/manifest.json must contain a 'patches' list"]

    entries = []
    seen_files = set()
    for idx, item in enumerate(raw["patches"]):
        if not isinstance(item, dict):
            errors.append(f"manifest entry #{idx} must be an object")
            continue
        fname = item.get("file")
        declared_paths = item.get("paths")
        if (
            not isinstance(fname, str)
            or not fname.endswith(".patch")
            or os.path.basename(fname) != fname
            or "/" in fname
            or "\\" in fname
        ):
            errors.append(f"manifest entry #{idx} has invalid patch filename: {fname!r}")
            continue
        if fname in seen_files:
            errors.append(f"duplicate patch filename in manifest: {fname}")
            continue
        seen_files.add(fname)
        if (
            not isinstance(declared_paths, list)
            or not declared_paths
            or not all(_is_allowed_vendored_path(p) for p in declared_paths)
            or len(set(declared_paths)) != len(declared_paths)
        ):
            errors.append(f"manifest entry {fname} has invalid paths: {declared_paths!r}")
            continue
        abs_path = os.path.join(PATCHES_DIR, fname)
        if not os.path.isfile(abs_path):
            errors.append(f"manifest patch file missing on disk: patches/comfy/{fname}")
            continue
        numstat_paths, numstat_err = _patch_numstat_paths(abs_path)
        if numstat_err:
            errors.append(f"cannot inspect patch {fname}: {numstat_err}")
            continue
        if numstat_paths != sorted(declared_paths):
            errors.append(
                f"patch {fname} touches {numstat_paths}, manifest declares {sorted(declared_paths)}"
            )
            continue
        entries.append({"file": fname, "path": abs_path, "paths": sorted(declared_paths)})

    unlisted = sorted(set(disk_files) - seen_files)
    if unlisted:
        errors.append("unlisted patch file(s) in patches/comfy/: " + ", ".join(unlisted))

    if require_tracked:
        tracked_manifest = git(["ls-files", "--", "patches/comfy/manifest.json"]).splitlines()
        if not tracked_manifest:
            errors.append("patches/comfy/manifest.json is not tracked in git")
        tracked_patches = sorted(
            os.path.basename(p) for p in git(["ls-files", "--", "patches/comfy/*.patch"]).splitlines()
        )
        if tracked_patches != sorted(seen_files):
            errors.append(
                f"tracked patches/comfy/*.patch ({tracked_patches}) do not match manifest.json ({sorted(seen_files)})"
            )

    return entries, errors


def reconstruct_vendored_tree(clone, commit, manifest, stage_dir=None):
    upstream_objects = git(["rev-parse", "--path-format=absolute", "--git-path", "objects"], cwd=clone).strip()
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    prev_alt = env.get("GIT_ALTERNATE_OBJECT_DIRECTORIES", "")
    env["GIT_ALTERNATE_OBJECT_DIRECTORIES"] = (
        upstream_objects + os.pathsep + prev_alt if prev_alt else upstream_objects
    )

    with tempfile.TemporaryDirectory() as tmp:
        git(["init", "-q"], cwd=tmp, env=env)
        proc = subprocess.run(
            ["git", "-C", tmp, "read-tree", commit],
            capture_output=True,
            text=True,
            env=env,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip().splitlines()
            return None, f"read-tree {commit[:10]} failed: {detail[0] if detail else f'exit {proc.returncode}'}"

        lic_line = git(["ls-files", "-s", "--", "LICENSE"], cwd=tmp, env=env).strip()
        if not lic_line:
            return None, f"LICENSE is missing in upstream {commit[:10]}"
        license_blob = lic_line.split()[1]

        for entry in manifest:
            before_tree = git(["write-tree"], cwd=tmp, env=env).strip()
            apply_proc = subprocess.run(
                ["git", "-C", tmp, "apply", "--cached", entry["path"]],
                capture_output=True,
                text=True,
                env=env,
            )
            if apply_proc.returncode != 0:
                detail = (apply_proc.stderr or apply_proc.stdout or "").strip().splitlines()
                why = detail[0] if detail else f"exit {apply_proc.returncode}"
                return None, f"{entry['file']} failed to apply to {commit[:10]}: {why}"
            raw_diff = git(
                ["diff-index", "--no-renames", "--name-only", "-z", "--cached", before_tree, "--"],
                cwd=tmp,
                env=env,
            )
            touched = sorted(p for p in raw_diff.split("\0") if p)
            if touched != entry["paths"]:
                return None, f"scope mismatch in {entry['file']}: touched {touched}, manifest declares {entry['paths']}"

        entries = set()
        modes = {}
        for line in git(["ls-files", "-s", "-z", "--"] + VENDORED, cwd=tmp, env=env).split("\0"):
            if line:
                meta, path = line.split("\t", 1)
                mode, blob, _ = meta.split()
                entries.add((mode, blob, path))
                modes[path] = mode
        if "node_helpers.py" not in modes:
            return None, f"node_helpers.py is missing in upstream {commit[:10]}"
        node_helpers_sha = hashlib.sha256(
            git(["show", ":node_helpers.py"], cwd=tmp, env=env, binary=True)
        ).hexdigest()

        if stage_dir is not None:
            final_tree = git(["write-tree"], cwd=tmp, env=env).strip()
            archive = git(
                ["archive", "--format=tar", final_tree, "--"] + VENDORED + ["LICENSE"],
                cwd=tmp,
                env=env,
                binary=True,
            )
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                if hasattr(tarfile, "data_filter"):
                    tar.extractall(stage_dir, filter="data")
                else:
                    tar.extractall(stage_dir)

        return {
            "entries": entries,
            "modes": modes,
            "license_blob": license_blob,
            "node_helpers_sha256": node_helpers_sha,
        }, None


def check_verbatim(report, clone, commit):
    watch_paths = list(VENDORED) + ["LICENSE-ComfyUI"]
    if os.path.isdir(PATCHES_DIR):
        watch_paths.append(os.path.relpath(PATCHES_DIR, REPO))
    changed = [
        line[3:]
        for line in git(["status", "--porcelain", "--untracked-files=all", "--"] + watch_paths).splitlines()
        if line[1] != " "
    ]
    if changed:
        report.add("red", "verbatim", "local changes: " + " ".join(changed[:10]))
    info = read_upstream()
    if repo_index_sha256("node_helpers.py") != info.get("node_helpers_sha256"):
        report.add("red", "verbatim", "node_helpers.py does not match node_helpers_sha256 in comfy_upstream.txt")
    manifest, manifest_errors = load_patch_manifest(require_tracked=True)
    for err in manifest_errors:
        report.add("red", "patches", err)
    if clone is None:
        note = f" ({len(manifest)} tracked patch(es) in patches/comfy/manifest.json)" if manifest else ""
        report.add("yellow", "verbatim", f"no --clone given: comfy/ was not compared with upstream{note}")
        return
    if manifest_errors:
        return
    rebuilt, err = reconstruct_vendored_tree(clone, commit, manifest)
    if err:
        report.add("red", "patches", err)
        return
    local = repo_vendored_entries()
    expected = rebuilt["entries"]
    for mode, blob, path in sorted(local ^ expected, key=lambda e: e[2])[:20]:
        side = "repo" if (mode, blob, path) in local else ("upstream+patches" if manifest else "upstream")
        report.add("red", "verbatim", f"{path} {mode} {blob[:10]} only in {side}")
    license_local = git(["ls-files", "-s", "--", "LICENSE-ComfyUI"]).split()
    if not license_local or rebuilt["license_blob"] != license_local[1]:
        report.add("red", "verbatim", "LICENSE-ComfyUI differs from LICENSE upstream")
    if local == expected:
        suffix = f" + {len(manifest)} tracked patch(es)" if manifest else ""
        report.add("ok", "verbatim", f"{len(local)} entries identical to {commit[:10]}{suffix}")


def check_contract(report, clone=None, old=None, new=None):
    with open(CONTRACT, encoding="utf-8") as f:
        contract = json.load(f)
    current = build_contract()
    if contract["comfy"]["commit"] != current["comfy"]["commit"]:
        report.add("yellow", "contract", f"written for {contract['comfy']['describe']}, comfy_upstream.txt names {current['comfy']['describe']}")
    if contract["python"] != current["python"]:
        report.add("yellow", "contract", f"written with Python {contract['python']}, body hashes may differ on {current['python']}")

    for name, before in contract["signatures"].items():
        after = signature(name)
        if after is None:
            report.add("red", "signature", f"{name} is missing")
        elif after["kind"] != before["kind"]:
            report.add("red", "signature", f"{name} was a {before['kind']}, now a {after['kind']}")
        else:
            level, why = compare_params(before.get("params"), after.get("params"))
            if level:
                report.add(level, "signature", f"{name}: {why}")
    for name in sorted(set(current["signatures"]) - set(contract["signatures"])):
        report.add("red" if current["signatures"][name] is None else "yellow", "signature", f"{name} is not in the contract, run check --write")

    for name, before in contract["bodies"].items():
        after, where = body_hash(name)
        if after is None:
            report.add("red", "body", f"{name} is missing")
        elif after != before:
            report.add("yellow", "body", f"{name} changed ({where[0]}:{where[1]})")
            if clone and old and new and old != new:
                print(git(["log", "--format=%h %as %s", f"-L{where[1]},{where[2]}:{where[0]}", f"{old}..{new}"], cwd=clone))

    alias = load_alias()
    for name, target in contract["alias"].items():
        if alias.target_for(name) != target:
            report.add("red", "alias", f"{name} now resolves to {alias.target_for(name)} instead of {target}")
        elif module_path(target) is None:
            report.add("red", "alias", f"{name} -> {target} does not exist")
    for name in sorted(set(current["alias"]) - set(contract["alias"])):
        report.add("yellow", "alias", f"{name} is not in the contract, run check --write")

    for dotted in contract["hot_patches"]:
        if not exists(dotted):
            report.add("red", "hot patch", f"{dotted} does not exist")

    available = cli_flags(read(os.path.join(REPO, "comfy", "cli_args.py")))
    for flag in sorted(set(contract["flags"]) | set(current["flags"])):
        if flag not in available:
            report.add("red", "flags", f"the bootstrap passes {flag}, comfy/cli_args.py does not define it")

    checked, problems = scan_imports()
    for level, message in problems:
        report.add(level, "imports", message)
    report.add("ok", "contract", f"{len(contract['signatures'])} signatures, {len(contract['bodies'])} bodies, {len(contract['alias'])} alias entries, "
               f"{len(contract['hot_patches'])} hot patches, {len(contract['flags'])} flags, {checked} comfy references")


def check_recipes(report, clone, commit, old=None):
    recipes = contract_recipes()
    # local functions of reForge that chain copies, checked by recipes_check.py against the hash of their source
    local = {name for name, recipe in recipes.items() if recipe.get("kind") == "local"}
    if len(recipes) > len(local) and clone is None:
        report.add("yellow", "recipes", f"no --clone given: {len(recipes) - len(local)} recipes were not compared with upstream")
        for level, message in load_recipes_check().verify_local(recipes):
            if level != "ok":
                report.add(level, "recipes", message)
        return
    problems = 0
    for name, recipe in sorted(recipes.items()):
        if name in local:
            continue
        missing = [key for key in RECIPE_KEYS if key not in recipe]
        if missing:
            report.add("red", "recipes", f"{name} lacks {', '.join(missing)}")
            problems += 1
            continue
        after, where = recipe_hash(clone, commit, recipe["source"], recipe["symbol"])
        if after is None:
            report.add("red", "recipes", f"{name}: {recipe['symbol']} is missing in {recipe['source']} at {commit[:10]}")
            problems += 1
        elif after != recipe["body_hash"]:
            report.add("yellow", "recipes", f"{name}: {recipe['symbol']} changed upstream ({recipe['source']}:{where[0]})")
            problems += 1
            if old and old != commit:
                print(git(["log", "--format=%h %as %s", f"-L{where[0]},{where[1]}:{recipe['source']}", f"{old}..{commit}"], cwd=clone))
    complete = {name: recipe for name, recipe in recipes.items() if name not in local and all(key in recipe for key in RECIPE_KEYS)}
    checker = load_recipes_check()
    found = list(checker.verify(clone, complete)) if complete else []
    for level, message in found + list(checker.verify_local(recipes)):
        if level != "ok":
            report.add(level, "recipes", message)
            problems += 1
    if not problems:
        copies = len(recipes) - len(local)
        report.add("ok", "recipes", f"{copies} recipes" + (f" identical to {commit[:10]}, local copies match their origin" if copies else "")
                   + (f", {len(local)} local functions match their source and call copies" if local else ""))


def check_registry(report, root=None):
    if root is None:
        root = REPO
    contract = contract_registry()
    if not contract:
        report.add("red", "registry", "the contract has no registry section, run check --write")
        return
    current = registry(root)
    for key, label in REGISTRY_KEYS:
        for name in sorted(set(current[key]) - set(contract[key])):
            report.add("yellow", "registry", f"{label} {name} is new in the pin: it gets a derived descriptor, decide whether it needs hints in modules_forge/family_hints.py, then check --write")
        for name in sorted(set(contract[key]) - set(current[key])):
            report.add("yellow", "registry", f"{label} {name} is no longer in the pin: check modules_forge/family_hints.py, then check --write")
    exceptions = contract.get("nofam_exceptions", [])
    for entry in exceptions:
        if not all(entry.get(key) for key in ("path", "text", "reason")):
            report.add("red", "registry", f"nofam exception without path, text or reason: {entry}")
            continue
        path = os.path.join(REPO, entry["path"])
        if not os.path.isfile(path) or entry["text"] not in read(path).replace("\r", "").split("\n"):
            report.add("yellow", "registry", f"nofam exception no longer matches a line, remove it: {entry['path']}: {entry['text'].strip()}")
    report.add("ok", "registry", f"{len(current['model_classes'])} model classes, {len(current['clip_types'])} CLIP types, "
               f"{len(current['latent_formats'])} latent formats, {len(exceptions)} nofam exceptions")


def nofam_regex(root=None):
    if root is None:
        root = REPO
    bases, formats = {}, {}
    for node in tree(os.path.join(root, "comfy", "supported_models.py")).body:
        if isinstance(node, ast.ClassDef):
            bases[node.name] = dotted_name(node.bases[0]).split(".")[-1] if node.bases else None
            for item in node.body:
                if isinstance(item, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "latent_format" for t in item.targets):
                    formats[node.name] = dotted_name(item.value).split(".")[-1]

    def lineage(name):
        out = []
        while name in bases and name not in out:
            out.append(name)
            name = bases[name]
        return out

    def latent_format(name):
        return next((formats[n] for n in lineage(name) if n in formats), None)

    classes = contract_registry().get("model_classes", [])
    family = [name for name in classes if not set(lineage(name)) & set(SD_BASES)]
    sd_formats = {latent_format(name) for name in classes if name not in family}
    names = set(family) | ({latent_format(name) for name in family} - sd_formats - {None, "LatentFormat"})
    hints = {node.targets[0].id: ast.literal_eval(node.value) for node in tree(os.path.join(REPO, "modules_forge", "family_hints.py")).body
             if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("CLIPTYPE", "IDENTIFIERS")}
    names |= set(hints.get("CLIPTYPE", {}).values()) | set(hints.get("IDENTIFIERS", ()))
    return r"\b(" + "|".join(sorted(names)) + r")\b"


def dotted_name(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def scan_file(path):
    rel = os.path.relpath(path, REPO).replace(os.sep, "/")
    try:
        source = read(path)
        if "comfy" not in source:
            return 0, []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            module = ast.parse(source, filename=path)
    except (SyntaxError, UnicodeDecodeError) as e:
        return 0, [("yellow", f"{rel}: not parsed ({e})")]
    aliases, wanted = {}, []
    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] == "comfy":
                    wanted.append((a.name, node.lineno))
                    aliases[a.asname or "comfy"] = a.name if a.asname else "comfy"
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and node.module.split(".")[0] == "comfy":
            for a in node.names:
                wanted.append((f"{node.module}.{a.name}", node.lineno))
                aliases[a.asname or a.name] = f"{node.module}.{a.name}"
    for node in ast.walk(module):
        if isinstance(node, ast.Attribute):
            chain = dotted_name(node)
            head = chain.split(".")[0] if chain else None
            if head in aliases:
                wanted.append((aliases[head] + chain[len(head):], node.lineno))
    problems = sorted({("red", f"{rel}:{line} {first_missing(dotted)} does not exist in comfy/") for dotted, line in wanted if not exists(dotted)})
    return len(wanted), problems


def scan_imports():
    total, problems = 0, []
    for base in SCAN_DIRS:
        for root, dirs, files in os.walk(os.path.join(REPO, base)):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for name in sorted(files):
                if name.endswith(".py"):
                    count, found = scan_file(os.path.join(root, name))
                    total += count
                    problems += found
    return total, problems


def check_runtime(report, python):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([python, "-B", os.path.abspath(__file__), "runtime"], cwd=REPO, env=env, capture_output=True, text=True)
    lines = result.stdout.splitlines()
    for line in lines:
        if line.startswith("FAIL "):
            report.add("red", "runtime", line[5:])
    if result.returncode or lines[-1:] != ["OK"]:
        tail = "\n".join((result.stdout + result.stderr).strip().splitlines()[-15:])
        report.add("red", "runtime", f"{python} exited with {result.returncode}\n{tail}")
    else:
        report.add("ok", "runtime", lines[-2] if len(lines) > 1 else "OK")


def run_runtime():
    sys.path.insert(0, REPO)
    os.chdir(REPO)
    sys.argv = [os.path.join(REPO, "launch.py"), "--always-cpu", "--skip-prepare-environment"]
    from modules_forge import bootstrap
    bootstrap.initialize()
    with open(CONTRACT, encoding="utf-8") as f:
        contract = json.load(f)
    failures = []

    def attempt(label, fn):
        try:
            if not fn():
                failures.append(label)
        except Exception as e:
            failures.append(f"{label}: {type(e).__name__}: {e}")

    def resolve_object(dotted):
        parts = dotted.split(".")
        for i in range(len(parts), 0, -1):
            try:
                obj = importlib.import_module(".".join(parts[:i]))
            except ModuleNotFoundError:
                continue
            for attr in parts[i:]:
                obj = getattr(obj, attr)
            return obj
        raise ModuleNotFoundError(dotted)

    for name in RUNTIME_IMPORTS:
        attempt(f"import {name}", lambda name=name: importlib.import_module(name) is not None)
    for name, target in contract["alias"].items():
        attempt(f"alias {name} is {target}", lambda name=name, target=target: importlib.import_module(name) is importlib.import_module(target))
    for dotted in list(contract["signatures"]) + contract["hot_patches"]:
        attempt(f"{dotted} exists", lambda dotted=dotted: resolve_object(dotted) is not None)
    if importlib.util.find_spec("pytest") is None:
        def skip(reason):
            raise RuntimeError("skipped: " + reason)
        sys.modules["pytest"] = types.SimpleNamespace(skip=skip)
    spec = importlib.util.spec_from_file_location("test_backend_alias", os.path.join(REPO, "test", "test_backend_alias.py"))
    test = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(test)
    for fn in (test.test_real_tree, test.test_toy_packages):
        attempt(fn.__name__, lambda fn=fn: fn() is None)
    for failure in failures:
        print("FAIL", failure)
    print(f"{len(RUNTIME_IMPORTS)} imports, {len(contract['alias'])} alias entries, {len(contract['signatures']) + len(contract['hot_patches'])} objects, 2 alias tests")
    print("FAIL" if failures else "OK")
    return 1 if failures else 0


def check_flags_diff(report, clone, old, new):
    before = cli_flags(git(["show", f"{old}:comfy/cli_args.py"], cwd=clone))
    after = cli_flags(git(["show", f"{new}:comfy/cli_args.py"], cwd=clone))
    used = set(bootstrap_flags())
    for flag in sorted(before - after):
        report.add("red" if flag in used else "yellow", "flags", f"{flag} removed upstream" + (", the bootstrap passes it" if flag in used else ""))
    for flag in sorted(after - before):
        report.add("yellow", "flags", f"{flag} added upstream, decide whether the bootstrap translates it")


def torch_floors(clone, commit):
    readme = git(["show", f"{commit}:README.md"], cwd=clone)
    found = re.search(r"torch (\d+(?:\.\d+)+) is minimally supported", readme)
    launcher = re.findall(r"torch==(\d+\.\d+\.\d+)\s", read(os.path.join(REPO, "modules", "launch_utils.py")))
    return (found.group(1) if found else None), (min(launcher, key=version_key) if launcher else None)


def compute_pins(clone, commit):
    floors = {}
    for line in git(["show", f"{commit}:requirements.txt"], cwd=clone).splitlines():
        found = re.match(r"\s*([A-Za-z0-9_.-]+)\s*(?:==|>=|~=)\s*([0-9][0-9A-Za-z.]*)", line)
        if found:
            floors[re.sub(r"[-_.]+", "-", found.group(1).lower())] = found.group(2)
    with open(REQUIREMENTS, encoding="utf-8", newline="") as f:
        orig_lines = f.readlines()
    lines = list(orig_lines)
    pins, moved = {}, []
    for i, line in enumerate(lines):
        found = re.match(r"([A-Za-z0-9_.-]+)==([^\s#]+)", line)
        if not found:
            continue
        name = re.sub(r"[-_.]+", "-", found.group(1).lower())
        if name not in PINS:
            continue
        version = found.group(2)
        floor = floors.get(name)
        if floor and version_key(floor) > version_key(version):
            lines[i] = line.replace(found.group(0), f"{found.group(1)}=={floor}", 1)
            moved.append(f"{found.group(1)} {version} -> {floor}")
            version = floor
        pins[PINS[name]] = version
    return pins, moved, "".join(lines), lines != orig_lines


def format_upstream(clone, commit, pins, node_helpers_sha):
    info = {
        "commit": commit,
        "describe": git(["describe", "--tags", "--abbrev=8", commit], cwd=clone).strip(),
        "date": git(["log", "-1", "--format=%cs", commit], cwd=clone).strip(),
        "node_helpers_sha256": node_helpers_sha,
    }
    info.update(pins)
    text = "".join(f"{key}={info.get(key, '')}\n" for key in UPSTREAM_KEYS)
    return info, text


def _remove_path(path, is_dir=False):
    if not path or not os.path.exists(path):
        return
    try:
        if is_dir:
            shutil.rmtree(path)
        else:
            os.remove(path)
    except OSError:
        pass


def _stage_file_bytes(staged_path, data, mode):
    with open(staged_path, "wb") as f:
        f.write(data)
    if os.name == "posix" and mode is not None:
        os.chmod(staged_path, mode)


def _publish_sync_transaction(stage_dir, cand_rebuilt, req_text, req_changed, upstream_text, initial_head, initial_index_bytes=None):
    """Publish all 5 sync targets and update the Git index as one rollback-safe transaction."""
    pid = os.getpid()
    nonce = hashlib.sha256(os.urandom(16)).hexdigest()[:8]
    index_path = git(["rev-parse", "--path-format=absolute", "--git-path", "index"]).strip()
    index_lock = index_path + ".lock"
    if os.path.exists(index_lock):
        raise RuntimeError(f"git index is locked ({index_lock})")

    if initial_index_bytes is None:
        with open(index_path, "rb") as f:
            index_orig_bytes = f.read()
    else:
        index_orig_bytes = initial_index_bytes
    index_orig_mode = (os.stat(index_path).st_mode & 0o777) if os.name == "posix" else None

    def _existing_mode(path, default=0o644):
        if os.name != "posix":
            return None
        try:
            return os.stat(path).st_mode & 0o777
        except OSError:
            return default

    nh_mode = (0o755 if cand_rebuilt["modes"].get("node_helpers.py") == "100755" else 0o644) if os.name == "posix" else None
    comfy_dst = os.path.join(REPO, "comfy")
    nh_dst = os.path.join(REPO, "node_helpers.py")
    lic_dst = os.path.join(REPO, "LICENSE-ComfyUI")

    comfy_new = os.path.join(REPO, f".comfy.__sync_new_{pid}_{nonce}__")
    nh_tmp = os.path.join(REPO, f".node_helpers.py.__sync_tmp_{pid}_{nonce}__")
    lic_tmp = os.path.join(REPO, f".LICENSE-ComfyUI.__sync_tmp_{pid}_{nonce}__")
    req_tmp = os.path.join(REPO, f".requirements_versions.txt.__sync_tmp_{pid}_{nonce}__") if req_changed else None
    up_tmp = os.path.join(REPO, f".comfy_upstream.txt.__sync_tmp_{pid}_{nonce}__")
    alt_index = os.path.join(os.path.dirname(index_path), f"index.__sync_tmp_{pid}_{nonce}__")

    targets = [
        (comfy_new, comfy_dst, True),
        (nh_tmp, nh_dst, False),
        (lic_tmp, lic_dst, False),
    ]
    if req_changed:
        targets.append((req_tmp, REQUIREMENTS, False))
    targets.append((up_tmp, UPSTREAM, False))

    swapped = []
    acquired_lock = False
    try:
        # Phase A: stage all candidate payloads inside REPO before mutating any live target
        shutil.copytree(os.path.join(stage_dir, "comfy"), comfy_new)
        with open(os.path.join(stage_dir, "node_helpers.py"), "rb") as f:
            _stage_file_bytes(nh_tmp, f.read(), nh_mode)
        with open(os.path.join(stage_dir, "LICENSE"), "rb") as f:
            _stage_file_bytes(lic_tmp, f.read(), _existing_mode(lic_dst))
        if req_changed:
            _stage_file_bytes(req_tmp, req_text.encode("utf-8"), _existing_mode(REQUIREMENTS))
        _stage_file_bytes(up_tmp, upstream_text.encode("utf-8"), _existing_mode(UPSTREAM))

        # Fetch and candidate reconstruction can take time. Acquire Git's writer lock
        # and re-verify HEAD, raw index bytes, and all sync inputs/targets before swapping any file.
        lock_fd = os.open(index_lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        acquired_lock = True
        os.close(lock_fd)
        tracked = VENDORED + ["LICENSE-ComfyUI", "requirements_versions.txt", "comfy_upstream.txt", "patches/comfy"]
        if git(["rev-parse", "HEAD"]).strip() != initial_head:
            raise RuntimeError("HEAD changed while preparing sync")
        with open(index_path, "rb") as f:
            if f.read() != index_orig_bytes:
                raise RuntimeError("Git index changed while preparing sync")
        if git(["status", "--porcelain", "--untracked-files=all", "--"] + tracked).strip():
            raise RuntimeError("sync inputs or targets changed during preflight, preserving local edits")

        # Phase B: swap all targets while keeping every backup alive until the entire transaction commits
        for staged_src, dst, is_dir in targets:
            backup_path = os.path.join(
                os.path.dirname(dst),
                f".{os.path.basename(dst)}.__sync_old_{pid}_{nonce}__",
            )
            had_existing = os.path.exists(dst)
            if had_existing:
                os.replace(dst, backup_path)
            swapped.append((dst, backup_path if had_existing else None, is_dir))
            os.replace(staged_src, dst)

        # Phase C: build the complete updated Git index in an alternate index file, then publish under index.lock
        shutil.copy2(index_path, alt_index)
        alt_env = dict(os.environ, GIT_INDEX_FILE=alt_index)
        git(
            ["add", "-f", "-A", "--"] + VENDORED + ["LICENSE-ComfyUI", "comfy_upstream.txt", "requirements_versions.txt"],
            env=alt_env,
        )
        modes = cand_rebuilt["modes"]
        for entry in git(["ls-files", "-s", "-z", "--"] + VENDORED, env=alt_env).split("\0"):
            if entry:
                meta, path = entry.split("\t", 1)
                wanted = modes.get(path)
                if wanted in ("100644", "100755") and wanted != meta.split()[0]:
                    git(
                        ["update-index", "--chmod=" + ("+x" if wanted == "100755" else "-x"), "--", path],
                        env=alt_env,
                    )
        if os.name == "posix" and index_orig_mode is not None:
            os.chmod(alt_index, index_orig_mode)

        with open(index_path, "rb") as f:
            if f.read() != index_orig_bytes:
                raise RuntimeError("git index changed concurrently during sync; aborting without overwriting")
        os.replace(alt_index, index_path)
    except BaseException:
        # Rollback: restore every swapped target in reverse order and clean up all staged/temp artifacts
        for dst, backup_path, is_dir in reversed(swapped):
            if os.path.exists(dst):
                discard = os.path.join(
                    os.path.dirname(dst),
                    f".{os.path.basename(dst)}.__sync_discard_{pid}_{nonce}__",
                )
                try:
                    os.replace(dst, discard)
                    _remove_path(discard, is_dir=is_dir)
                except OSError:
                    _remove_path(dst, is_dir=is_dir)
            if backup_path and os.path.exists(backup_path):
                os.replace(backup_path, dst)
        for staged_src, _dst, is_dir in targets:
            _remove_path(staged_src, is_dir=is_dir)
        _remove_path(alt_index, is_dir=False)
        _remove_path(alt_index + ".lock", is_dir=False)
        if acquired_lock:
            _remove_path(index_lock, is_dir=False)
        raise
    else:
        if acquired_lock:
            _remove_path(index_lock, is_dir=False)
        for _dst, backup_path, is_dir in swapped:
            if backup_path:
                _remove_path(backup_path, is_dir=is_dir)
        _remove_path(alt_index, is_dir=False)
        _remove_path(alt_index + ".lock", is_dir=False)


def sync(args):
    clone = os.path.abspath(args.clone)
    initial_head = git(["rev-parse", "HEAD"]).strip()
    initial_index_path = git(["rev-parse", "--path-format=absolute", "--git-path", "index"]).strip()
    with open(initial_index_path, "rb") as f:
        initial_index_bytes = f.read()
    if git(["status", "--porcelain", "--untracked-files=all"]).strip():
        raise SystemExit("the worktree has local changes, run sync on a clean worktree")
    if git(["status", "--porcelain"], cwd=clone).strip():
        raise SystemExit(f"{clone} has local changes")
    if not args.no_fetch:
        git(["fetch", "--tags"], cwd=clone)
    commit = git(["rev-parse", "--verify", "--end-of-options", args.ref + "^{commit}"], cwd=clone).strip()
    old = read_upstream()["commit"]
    old_commit = git(["rev-parse", "--verify", "--end-of-options", old + "^{commit}"], cwd=clone).strip()
    needed, installed = torch_floors(clone, commit)
    if needed is None or installed is None:
        print("warning: could not read the torch floor of upstream or of the launcher, check it by hand")
    elif version_key(needed)[:2] > version_key(installed)[:2]:
        raise SystemExit(f"upstream needs torch {needed}, the launcher installs {installed}: raise the launcher first")

    # Preflight 1: validate patch manifest & verify the current checkout reproduces from current pin + manifest
    manifest, manifest_errors = load_patch_manifest(require_tracked=True)
    if manifest_errors:
        report = Report()
        for err in manifest_errors:
            report.add("red", "patches", err)
        return report.finish()

    cur_rebuilt, cur_err = reconstruct_vendored_tree(clone, old_commit, manifest)
    if cur_err:
        report = Report()
        report.add("red", "preflight", f"current pin {old_commit[:10]} failed preflight: {cur_err}")
        return report.finish()

    local_entries = repo_vendored_entries()
    license_local = git(["ls-files", "-s", "--", "LICENSE-ComfyUI"]).split()
    license_mismatch = not license_local or cur_rebuilt["license_blob"] != license_local[1]
    if local_entries != cur_rebuilt["entries"] or license_mismatch:
        report = Report()
        diff_paths = sorted({e[2] for e in (local_entries ^ cur_rebuilt["entries"])})
        if diff_paths:
            report.add(
                "red",
                "preflight",
                f"checkout already diverges from current pin {old_commit[:10]} + manifest ({len(diff_paths)} path(s)): {', '.join(diff_paths[:12])}",
            )
        if license_mismatch:
            report.add("red", "preflight", f"LICENSE-ComfyUI already diverges from current pin {old_commit[:10]}")
        return report.finish()

    # Preflight 2: build complete candidate tree, pins, and metadata in a temporary staging area before touching REPO
    with tempfile.TemporaryDirectory() as stage_dir:
        cand_rebuilt, cand_err = reconstruct_vendored_tree(clone, commit, manifest, stage_dir=stage_dir)
        if cand_err:
            report = Report()
            report.add("red", "patches", f"sync aborted without modifying worktree: {cand_err}")
            return report.finish()

        pins, moved, req_text, req_changed = compute_pins(clone, commit)
        info, upstream_text = format_upstream(clone, commit, pins, cand_rebuilt["node_helpers_sha256"])

        # Transactional publication: all 5 targets + alternate Git index commit atomically with full rollback on error
        try:
            _publish_sync_transaction(
                stage_dir, cand_rebuilt, req_text, req_changed, upstream_text, initial_head, initial_index_bytes
            )
        except (OSError, RuntimeError, SystemExit) as exc:
            report = Report()
            report.add("red", "publish", f"sync publication aborted and rolled back: {exc}")
            return report.finish()
    _trees.clear()
    _names.clear()

    if manifest:
        print(f"reapplied {len(manifest)} tracked patch(es) from patches/comfy/ (manifest verified)")
    print(f"synced comfy/ from {old[:10]} to {info['describe']}")
    for line in moved:
        print("pin moved:", line)

    report = Report()
    check_verbatim(report, clone, commit)
    check_flags_diff(report, clone, old, commit)
    check_contract(report, clone, old, commit)
    check_recipes(report, clone, commit, old)
    check_registry(report)
    if not args.no_runtime:
        check_runtime(report, args.python)
    status = report.finish()
    if status == 0:
        print(f"next: commit only comfy/, node_helpers.py, LICENSE-ComfyUI, comfy_upstream.txt and requirements_versions.txt as "
              f"'Backend: sync comfy/ to {info['describe']}'; adapt reForge in a separate commit with check --write; "
              f"generate on the GPU against the current reference before pushing")
    return status


def check(args):
    if args.write:
        write_contract()
    clone = os.path.abspath(args.clone) if args.clone else None
    commit = read_upstream()["commit"]
    report = Report()
    check_verbatim(report, clone, commit)
    check_contract(report)
    check_recipes(report, clone, commit)
    check_registry(report)
    if not args.no_runtime:
        check_runtime(report, args.python)
    return report.finish()


def main():
    parser = argparse.ArgumentParser(prog="comfy_sync.py", description="Sync and contract checks for the vendored comfy/ backend")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "sync"):
        sub = commands.add_parser(name)
        if name == "sync":
            sub.add_argument("ref", help="ComfyUI tag or commit")
            sub.add_argument("--clone", required=True, help="ComfyUI clone, only fetched")
            sub.add_argument("--no-fetch", action="store_true")
        else:
            sub.add_argument("--clone", help="ComfyUI clone to compare comfy/ and the recipes with, never fetched")
            sub.add_argument("--write", action="store_true", help="regenerate tools/comfy_contract.json from the current tree first")
        sub.add_argument("--no-runtime", action="store_true", help="skip the CPU import of the backend")
        sub.add_argument("--python", default=sys.executable, help="interpreter of the WebUI venv for the CPU import")
    commands.add_parser("runtime", help="CPU import of the backend in this interpreter (used by check and sync)")
    nofam = commands.add_parser("nofam-regex", help="expression of the nofam check: model classes outside SD1, SD2 and SDXL, their latent formats and the names in modules_forge/family_hints.py")
    nofam.add_argument("--exceptions", action="store_true", help="print the nofam_exceptions of the contract as path:line, for grep -vxFf")
    args = parser.parse_args()
    if args.command == "runtime":
        return run_runtime()
    if args.command == "nofam-regex":
        for line in ([f"{e['path']}:{e['text']}" for e in contract_registry().get("nofam_exceptions", [])] if args.exceptions else [nofam_regex()]):
            print(line)
        return 0
    return sync(args) if args.command == "sync" else check(args)


if __name__ == "__main__":
    sys.exit(main())
