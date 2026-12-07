import argparse
import contextlib
import gc
import hashlib
import importlib
import json
import math
import os
import struct
import sys
import tempfile
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROLES = ("diffusion_model", "text_encoder", "vae", "vae_audio")
ST_DTYPES = {"F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16", "I64": "int64", "I32": "int32",
             "I16": "int16", "I8": "int8", "U8": "uint8", "U16": "uint16", "U32": "uint32", "U64": "uint64",
             "BOOL": "bool", "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2", "F8_E8M0": "float8_e8m0fnu"}
CPU_BYTES = {"F64": 8, "F32": 4, "F16": 4, "BF16": 4, "I64": 8, "I32": 4, "I16": 2, "U16": 2, "U32": 4, "U64": 8}
REAL_NUMEL = 256
VAE_ATTRS = ("latent_channels", "latent_dim", "downscale_ratio", "upscale_ratio", "output_channels",
             "working_dtypes", "not_video", "disable_offload", "extra_1d_channel", "crop_input", "pad_channel_value")


def initialize(data):
    sys.path.insert(0, ROOT)
    sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data]
    from modules_forge import bootstrap
    bootstrap.initialize()
    from modules import shared_init
    shared_init.initialize()
    importlib.import_module("modules.processing")


def read_header(path):
    with open(path, "rb") as f:
        raw = f.read(8)
        hdr = f.read(struct.unpack("<Q", raw)[0])
    info = json.loads(hdr)
    metadata = info.pop("__metadata__", None)
    return info, metadata, hashlib.sha256(raw + hdr).hexdigest()


def ram_guard(paths, margin_gb):
    need = 0
    for p in paths:
        info, _, _ = read_header(p)
        need += sum(math.prod(v["shape"]) * CPU_BYTES.get(v["dtype"], 1) for v in info.values())
    try:
        with open("/proc/meminfo") as f:
            avail = next(int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable:"))
    except OSError:
        import psutil
        avail = psutil.virtual_memory().available
    rest = (avail - need) / 2**30
    if rest < margin_gb:
        raise SystemExit(f"RAM: {rest:.1f} GB would remain after loading ~{need / 2**30:.1f} GB ({', '.join(paths)}), the minimum is {margin_gb} GB")
    return {"estimado_gb": round(need / 2**30, 1), "disponible_gb": round(avail / 2**30, 1)}


def file_origin(path, mode):
    _, _, sha = read_header(path)
    return {"ruta": path, "bytes": os.path.getsize(path), "sha256_cabecera": sha, "modo": mode}


def dtype_name(dt):
    return None if dt is None else str(dt).replace("torch.", "")


def jsonable(v):
    import enum
    import torch
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, (set, frozenset)):
        return [jsonable(x) for x in sorted(v, key=str)]
    if isinstance(v, torch.dtype):
        return dtype_name(v)
    if torch.is_tensor(v):
        if v.is_meta or v.numel() > 16:
            return f"<tensor {list(v.shape)} {dtype_name(v.dtype)}>"
        return v.tolist()
    if isinstance(v, enum.Enum):
        return v.name
    return f"<{type(v).__name__}>"


def meta_state_dict(path):
    import torch
    from safetensors import safe_open
    info, _, _ = read_header(path)
    sd = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        for k in f.keys():
            v = info[k]
            if math.prod(v["shape"]) <= REAL_NUMEL or k.endswith((".comfy_quant", "scaled_fp8")):
                sd[k] = f.get_tensor(k).clone()
            elif v["dtype"] not in ST_DTYPES:
                raise SystemExit(f"{path}: dtype {v['dtype']} has no meta equivalent in {k}")
            else:
                sd[k] = torch.empty(v["shape"], dtype=getattr(torch, ST_DTYPES[v["dtype"]]), device="meta")
        metadata = f.metadata()
    return sd, metadata


@contextlib.contextmanager
def meta_mode(cls=None):
    import torch
    import comfy.utils
    original, original_load = getattr(cls, "__init__", None), comfy.utils.load_torch_file

    def init(self, *args, **kwargs):
        with torch.device("meta"):
            original(self, *args, **kwargs)

    def load(ckpt, safe_load=False, device=None, return_metadata=False):
        sd, metadata = meta_state_dict(ckpt)
        return (sd, metadata) if return_metadata else sd

    comfy.utils.load_torch_file = load
    if cls is not None:
        cls.__init__ = init
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*")
            yield
    finally:
        comfy.utils.load_torch_file = original_load
        if cls is not None:
            cls.__init__ = original


def sd_list(module):
    from comfy.quant_ops import QuantizedTensor
    layouts = {}
    for name, mod in module.named_modules():
        w = getattr(mod, "weight", None)
        if isinstance(w, QuantizedTensor):
            lc = getattr(w, "_layout_cls", None)
            layouts[f"{name}.weight" if name else "weight"] = lc if isinstance(lc, str) else getattr(lc, "__name__", str(lc))
    return [[k, list(t.shape), dtype_name(t.dtype), layouts.get(k, str(t.layout).replace("torch.", ""))]
            for k, t in module.state_dict().items()]


def dm_info(patcher):
    m = patcher.model
    mc, ms, lf = m.model_config, m.model_sampling, m.latent_format
    return {"model_config": type(mc).__name__, "unet_config": jsonable(mc.unet_config), "model_type": m.model_type.name,
            "model_sampling": f"{type(ms).__name__}({', '.join(b.__name__ for b in type(ms).__bases__)})",
            "sampling": {k: jsonable(getattr(ms, k)) for k in ("shift", "multiplier") if hasattr(ms, k)},
            "latent_format": type(lf).__name__, "latent_channels": lf.latent_channels,
            "latent_dimensions": lf.latent_dimensions, "unet_dtype": dtype_name(m.get_dtype()),
            "manual_cast_dtype": dtype_name(m.manual_cast_dtype), "quant_config": jsonable(getattr(mc, "quant_config", None)),
            "state_dict": sd_list(m)}


def te_models(paths):
    import comfy.sd
    import comfy.utils
    out = []
    for p in paths:
        sd, metadata = meta_state_dict(p)
        sd, _ = comfy.utils.convert_old_quants(sd, model_prefix="", metadata=metadata)
        te = comfy.sd.detect_te_model(sd)
        out.append(te.name if te is not None else None)
    return out


def te_info(clip, family, paths, with_sd=True):
    from modules_forge import role_loader
    out = {"clip_type": role_loader.clip_type(family).name, "te_model": te_models(paths),
           "cond_stage_model": type(clip.cond_stage_model).__name__, "tokenizer": type(clip.tokenizer).__name__,
           "layer_idx": clip.layer_idx}
    if with_sd:
        out["state_dict"] = sd_list(clip.cond_stage_model)
    return out


def vae_info(vae):
    out = {"first_stage_model": type(vae.first_stage_model).__name__, "vae_dtype": dtype_name(vae.vae_dtype)}
    for k in VAE_ATTRS:
        if hasattr(vae, k):
            out[k] = jsonable(getattr(vae, k))
    out["state_dict"] = sd_list(vae.first_stage_model)
    return out


def load_vae(path, family, mode, margin):
    import comfy.sd
    from modules_forge import role_loader
    if mode == "real":
        guard = ram_guard([path], margin)
        return role_loader.load_vae(path, family), guard
    with meta_mode(comfy.sd.VAE):
        return role_loader.load_vae(path, family), None


def vae_decode(a):
    import torch
    from safetensors import safe_open
    family = family_of(a.familia)
    src = os.path.join(a.inputs, "vae_decode", "vae_decode.safetensors")
    with safe_open(src, framework="pt", device="cpu") as f:
        vin = f.get_tensor("vae_in").clone()
    with torch.inference_mode():
        vae, _ = load_vae(a.vae, family, "real", a.margen_ram)
        decoded = vae.decode(vin)
        images = decoded.reshape(-1, *decoded.shape[-3:]) if decoded.ndim == 5 else decoded
        tensors = {"vae_in": vin, "decoded": decoded, "pixels": images.movedim(-1, 1) * 2.0 - 1.0}
        if decoded.ndim == 5:
            tensors["images"] = images
        tensors = {k: v.detach().to("cpu", torch.float32) for k, v in tensors.items()}
    path = save_st(a.out, "vae_decode", tensors)
    print("vae_decode", path, {k: list(v.shape) for k, v in tensors.items()}, "vae", type(vae.first_stage_model).__name__, dtype_name(vae.vae_dtype))
    return 0


def family_of(path):
    from modules_forge import model_index
    entry = model_index.scan(path)
    if not entry.get("cls"):
        raise SystemExit(f"{path}: no model class detected ({entry.get('role')})")
    return model_index.family(entry)


def load_te(paths, family, mode, margin):
    import torch
    from modules_forge import role_loader
    if mode == "real":
        guard = ram_guard(paths, margin)
        return role_loader.load_text_encoders(paths, family), guard
    with meta_mode():
        return role_loader.load_text_encoders(paths, family, {"initial_device": torch.device("meta")}), None


def save_st(out, name, tensors, metadata=None):
    from safetensors.torch import save_file
    os.makedirs(os.path.join(out, name), exist_ok=True)
    path = os.path.join(out, name, f"{name}.safetensors")
    save_file({k: v.detach().to("cpu").contiguous().clone() for k, v in tensors.items()}, path, metadata=metadata)
    return path


def flatten_cond(prefix, cond, tensors, metadata):
    import torch
    for j, (c, d) in enumerate(cond):
        base = f"{prefix}.{j}"
        tensors[f"{base}.cond"] = c
        rest = {}
        for k, v in d.items():
            if torch.is_tensor(v):
                tensors[f"{base}.{k}"] = v
            elif isinstance(v, (list, tuple)) and v and all(torch.is_tensor(x) for x in v):
                for i, x in enumerate(v):
                    tensors[f"{base}.{k}.{i}"] = x
                rest[k] = {"__lista__": len(v)}
            else:
                js = jsonable(v)
                rest[k] = js if json.dumps(js) == json.dumps(v, default=str) else {"__no_serializable__": js}
        metadata[base] = json.dumps(rest)


def cond(a):
    import torch
    family = family_of(a.familia)
    with torch.inference_mode():
        clip, _ = load_te(a.text_encoder, family, "real", a.margen_ram)
        print("text_encoder:", json.dumps(te_info(clip, family, a.text_encoder, with_sd=False)))
        tensors, metadata = {}, {"prompt": a.prompt}
        flatten_cond("positive", clip.encode_from_tokens_scheduled(clip.tokenize(a.prompt)), tensors, metadata)
        if a.negative is not None:
            metadata["negative"] = a.negative
            flatten_cond("negative", clip.encode_from_tokens_scheduled(clip.tokenize(a.negative)), tensors, metadata)
    path = save_st(a.out, "cond", tensors, metadata)
    print("cond", path, {k: list(v.shape) for k, v in tensors.items()})
    return 0


def load_file(path, mode, margin):
    import comfy.utils
    if mode == "real":
        guard = ram_guard([path], margin)
        sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
        return sd, metadata, guard
    sd, metadata = meta_state_dict(path)
    return sd, metadata, None


def estructura(a):
    import torch
    import comfy.model_base
    import comfy.model_management
    from modules_forge import families, role_loader

    real = set(ROLES) if a.real == "todos" else {r for r in a.real.split(",") if r}
    out = {"version": 1, "lado": "reforge",
           "origen": {"comfy": os.path.join(ROOT, "comfy"), "pin": None, "comfy_args": sys.argv[1:], "torch": torch.__version__}}
    tiempos = {}
    with torch.inference_mode():
        if a.diffusion_model:
            p = a.diffusion_model
            mode = "real" if "diffusion_model" in real else "meta"
            out["origen"]["diffusion_model"] = file_origin(p, mode)
            t = time.time()
            sd, metadata, guard = load_file(p, mode, a.margen_ram)
            if guard:
                out["origen"]["diffusion_model"]["ram"] = guard
            options = role_loader.model_options(sd, metadata, "Automatic", comfy.model_management.get_torch_device())
            with meta_mode(comfy.model_base.BaseModel) if mode == "meta" else contextlib.nullcontext():
                patcher = role_loader.load_diffusion_model(sd, metadata, p, options)
            del sd
            out["diffusion_model"] = dm_info(patcher)
            family = families.describe(patcher.model.model_config, model=patcher.model)
            out["origen"]["descriptor"] = {"cls": family.cls, "sampling_mode": family.sampling_mode, "arch": family.arch,
                                           "model_type": family.model_type, "model_sampling": type(patcher.model.model_sampling).__name__,
                                           "kind": family.kind, "caps": family.caps, "clip_type": family.clip_type, "te_expected": family.te_expected}
            print("descriptor:", json.dumps(out["origen"]["descriptor"]))
            tiempos["diffusion_model"] = round(time.time() - t, 1)
            del patcher
            gc.collect()
        if a.text_encoder:
            mode = "real" if "text_encoder" in real else "meta"
            out["origen"]["text_encoder"] = [file_origin(p, mode) for p in a.text_encoder]
            t = time.time()
            family = family_of(a.familia or a.diffusion_model)
            clip, guard = load_te(a.text_encoder, family, mode, a.margen_ram)
            if guard:
                out["origen"]["text_encoder"][0]["ram"] = guard
            out["text_encoder"] = te_info(clip, family, a.text_encoder)
            tiempos["text_encoder"] = round(time.time() - t, 1)
            del clip
            gc.collect()
        for role, path in (("vae", a.vae), ("vae_audio", a.vae_audio)):
            if not path:
                continue
            mode = "real" if role in real else "meta"
            out["origen"][role] = file_origin(path, mode)
            t = time.time()
            family = family_of(a.familia or a.diffusion_model) if role == "vae" and (a.familia or a.diffusion_model) else None
            vae, guard = load_vae(path, family, mode, a.margen_ram)
            if guard:
                out["origen"][role]["ram"] = guard
            out[role] = vae_info(vae)
            tiempos[role] = round(time.time() - t, 1)
            del vae
            gc.collect()
    out["origen"]["segundos"] = tiempos
    os.makedirs(os.path.dirname(os.path.abspath(a.salida)), exist_ok=True)
    with open(a.salida, "w") as f:
        json.dump(out, f, indent=1)
    for role in ROLES:
        if role in out:
            r = out[role]
            print(f"{role}: {r.get('model_config') or r.get('cond_stage_model') or r.get('first_stage_model')} {len(r['state_dict'])} tensors, {tiempos[role]} s")
    print(f"estructura: {a.salida}")
    return 0


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("estructura")
    e.add_argument("--salida", required=True)
    e.add_argument("--real", default="")
    e.add_argument("--diffusion-model")
    e.add_argument("--text-encoder", action="append")
    e.add_argument("--familia")
    e.add_argument("--vae")
    e.add_argument("--vae-audio")
    e.add_argument("--margen-ram", type=float, default=60.0)
    v = sub.add_parser("vae_decode")
    v.add_argument("--out", required=True)
    v.add_argument("--inputs", required=True)
    v.add_argument("--vae", required=True)
    v.add_argument("--familia", required=True)
    v.add_argument("--margen-ram", type=float, default=60.0)
    c = sub.add_parser("cond")
    c.add_argument("--out", required=True)
    c.add_argument("--text-encoder", action="append", required=True)
    c.add_argument("--familia", required=True)
    c.add_argument("--prompt", required=True)
    c.add_argument("--negative")
    c.add_argument("--margen-ram", type=float, default=60.0)
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as data:
        initialize(data)
        return {"estructura": estructura, "cond": cond, "vae_decode": vae_decode}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
