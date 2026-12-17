"""Non-generative vision, depth, detection, segmentation, and FlowRVS engines."""

from __future__ import annotations

import base64
import contextlib
import functools
import json
import math
import os
import struct
import threading
import zlib
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

_CACHE_LOCK = threading.RLock()
_ACTIVE_USES = 0
_VISION_PREPROCESSOR_TOOLS = frozenset({"depth_anything_3", "moge", "lotus", "sam3d_body", "birefnet"})
_LOADED_TOOL: dict[str, Any] = {"key": None, "obj": None, "patchers": ()}
_LOTUS_VAE_CACHE: dict[str, Any] = {"path": None, "vae": None}

# Exact (1, 2, 1024) float16 null prompt embedding from ComfyUI LotusConditioning.
_LOTUS_EMB_B85 = (
    "c-jq>iGK|D8^;@ovq}jKX@ttPlHKfXvghoPmDG_qf+!N|J`+a~#SaaFx~k$1bwncB?C#9Ycjo*3&apGQo49XPbyTP$A#D|*"
    "iVA-Ig6DaEUZ3avgrPp1>Cj-7(-yHI?AAlAP*zHUyBAKT*7W=Vo>HzMYZ*_{_2i<?X<|?OH&{u(BX4_e)9aYE?0NP%RYL+"
    "*6{`R@@Bn%)WPuX5(IvUJddBR`R1k2tvhvU}W;Ps7jo_xT<x!33ceIW9nI^d1%<$Oz@G^ZT{tkb;Vo~CVL;u1DppMQ~Uedg!"
    "oaD#64R5I8sCVE`>_B#@OYaVe-KgUp8a7iQuoqql@|^$BF96B<lVe#m6UN-fw_STUHGDv|=491lFbmbdlkfm|jh50$Fa}SddZ"
    "3w}W_%9}!md49brMvuIwpdTR>Zj$!(%W4PE|)78x0o1ZTvj?GJ6<bVn=z_(FNXpbfDr*@C7}I?S)r+Gs#szkG#-Cmf~iZai~"
    "QP1$&hq&W)f6U?&GE$HpD>mQ&|oHP@9qUVa6xLNPFr%fy>1&%r0jx$q3?26r;u-GQVL+&uP2@Esn`o^@qZg)^5{_ZNx)$t|PT"
    ";isCs$P>}!OanK@k<M*`zrt4VFmso_COF88iG$(q+8kI%=8y?=1~*-KD}FGL@GE+Z`y#wleUj_Q+OfOmqWx)9IUUCSj`OjO>E"
    "*drb*s9cyFy*guxK)H!*aNd;cykVmT5r$g6sGoIIq0Liq39Pwa2HFO=9)z2qqMa24CREuJh`@kWg`fj^OjS_q3c;(q{@i+p`@"
    ";bERx3`vU*uRA{!xb>~OYA=DhW5-bN%+-qhyOvWA13B2q>x`iNA8Ol68u$e6*<JeUoz-6HS`b@0u;e8Z$dhZ4Ptf~#8hoM-<f"
    "9GwFPp~{rSFS)A%1!8NdIl4V4GH`EOsXj7?ohqy9w;6?;%1it@D0|GcEwb>15&xB!F<oN%1DaQXz<F)6PUu`_$%g1emq*BOhO"
    "^d)n50to!}+dNV>?s)aNxPy(eI+K8Q{LKQa?58rk3J-ta~8HMoyGin?*F$Oxf7H5`?Kr*H@p0u#7;5PonI(*-snhxb$O0;osfF"
    "-YO2H=?<$&aLD=V*f`Lz$QALO@JF!r}xcAcRU@SdYkMnN81%|m;!b&I1$^d8p>oUik%gGb~3i=)$V~w<zy4pGx^nrS&81M-r}"
    "r;$U%G)80XnbGk`!&6aspo>AfiG2D%BqL)-Ch&TKD)$CS;CG2YHP5e@P|4O`=FNiISsnfClRelTvJwlm}DAQ+9anWci-`OLY"
    "|^9}Wmj>SFD=jv=6t!mA;0hXv+-eT4T_fb3HrP$ka3~G!W=$*uO(e{L|*k<UU_M^+_sb?(v0Fo}*y8sUWnQ<YglxofI2eX(hU"
    "<(t%ob^6+f9ssh++psqfdg8qkeiCb*%+!F{g8Cg|1xE89ppdk7(~s?zUpmE1?=WNPA^1vtM9=Go}o(7OKKb#0Izt5QjcI2Xbm"
    "${K4;gm`<$g<7whF{_H(L<wctJA2`VfT>5P2_bOtV_SHn!IxMG+4s%JM?4^^N&_g9~LpxRZ>s=bAj0o1}V_y={>0Rt*Q_o|bqw"
    "di%(CbR=Kf;o^soP)#p-rg6WkvR{#B_Y^Hd5{kG)C1;_12lnSs;v0;72ohb!%*%g&!vRpbb8_r_BDODB9HYzfJ)#&kV{tM3vn"
    "baF}!0xiXGzYQys%sxT?veOf%XJ4+HOqri>*KO2%5{7%k82KiEs7{OJWVx3Ywt1HxRbs?VUVuJ&jajD&x?PkXm<52-hTmDZr?u"
    "AT5;@={>NT{IKXHF%hH(p|uDcC+({w*~r2y$|N`kKlR|u^Zq`yquf@y6WyLlkqYpgZ`U($6Z$qX6{s6rHfG~^v=0d(@%5Md8{I"
    "bUge3v3s8ZlUFw<MT|lJpnU>(^u+P9R%v;=mkATc=r|}R^2|7gA!>gzkP3K~`?o4m*Z5-{XLw9gX@3{}$%kgBgE$rl45H*Jy1"
    "0RDPOi6M~OqO#l>W9W9wP!rwHtr80K0!O+c%~SHXd#mcJ9%!P`RE_m6CEb2(b26c@ER;&E`YVH0;lkqy{|Bj;UQ25ZTttnz|l"
    "#6pn9qR?O~Q48ID`At?20LGk7R1vjX)>V^EjS{pl!gC@zGYGu-<}YJ0ere~--QTFNKXG&B*dMAIn~&idk<W<4_k+i`2UN)rmRJ"
    "r}7sryq@^)`6{w8O%NK7`@S~M7!V;&ox*C9l*{{qC3)+h@-Q(S~Ll!vK^VXs%PvdrUG4tL)jpEfy_z`!mu(3H&PEiaLKOKDI4f"
    "V+J|a_%Hi+h3*;z%B>R!)r1uGTfH_e4UXj6dLqFq3sENr}U9ax0j_kTW<w^B2)(2-LrGYw^5+0>{fn0tPJA)TNG`q#~yZ4Z{Bm"
    "4%Xd2dl$nd7KX)fV1F!{CgRPxzrp&CnD-6L{G$e4eRS{=%*GF6Bef4t_oza3<kc#Zdg6i=^ICd*M4Ys^Vid2uD|4W}Jzvt0SyZ"
    "zGpAcW2qw4NtfW1;SpPH&s$hh{TjF2IZZO8SR8G|Y~5X9mNd`h;_t>^;V<)~)ItYwKK~m`CJHS-&|4he^Bt_%H%3?~7TN4lw8Z"
    "<{m>(D?n%`K$rIxO@XhZ5-TR*?rSe0UzR)T-|IM9yZ_!8z+QhrKydhOB9j@4F&c2Zz`_vyqmw8cpA|5*kb>a8vPeTCiDNB(7jX"
    "!~5@luX!d=yhL;rfP2LWI<2Wu=(a`!G~ft-yl(TQmTfN_$p_jwbB0@Zvh8W^=3-)rmZ%0Fia&rlQ!cY9M@rwfZF<}&0|jVKi^to"
    "?dn)=vU_8!SChu|?Z>~DZVR2IHd3bT07uF>ritPWp;F%M+Z<dWZIC<j3DOFmn;$66mJBs7lcEhfaU;6zyDD4&Teu(iPTt&_1-d"
    "%%8_Tb0^E947v_IR_#boh)N+ks+TeiU^Vl#P(ZzU7vH2p2lm+U1N&lmV7*j=_UzB#ayNJ_8#CaWFVoeOn&^2bTR<a8;;dQdKsd"
    "hk}M(Z61LY)GgX7|azzO?7GaEi?2s@fu+if?Pr0#U@P8<=cwS{Hv^!rC9i)@7H=k|CaRWeqx8%oyq6zzY4eI`Aiq{8@g4H(1$1"
    "Hf_~yZK0C3Up6Jam0bi77m+gRkre7--=xXtw#FwVAhB|4WA&k#wAK2XX#c8Q>V(RC72<MTKMW6kRX_Dg{pC-(Z>>LRb`xeV<Qm"
    "^`t$e;3;#SC9Pu^_lkzHGih*u)4&1I{Mur0Zm~2?mzXWx8voV#{-K1Xu4HB0RE9(G7rld7=C`a9`YuA*=}a?C%Ys)|Q5GWo2R%"
    "-><f-wY}U<%C$Ou!@k&N&m^L)&y5K-jp<V20cNb|mPRN34@Sg45&BE_3C@~n$>6dAlYJq4KtG$9BlkfIC52?<6Xg}?x)j9>a;&R"
    "<gd&1>@d|zzDCBkphe;Ep1JnvW&;2YA#h0011&wmG9~#e!(`rUBTUG18Q2C7Xk2M9?d3MC#kWQ-7gIoP~={>2-ZAFe7wlIB5(;T"
    "|1e9xR=eu&4*i<0S-=rSjfZaa#{`LFUjQfK?`^J)Gy_Q}E`A(<cHTg461mFhNDb~i4!kCPVgvDOwSw_2s!qOS@LO}!`<2Y2Xu!"
    "#ilA_^p(iHj;TJN!5GIYixzqXQ~e7xBL>*ZWw3Jz+TrHX})PIJcf$Rv&>nM4b~o7i~QaaR&zrt)dr-e(iU%vfJO0Ls<AdfYA}W"
    "P+UxTrwQimCpYRN?x9!Dk1HFh>QKK{pQBTh_NVXDXZzaQ5@)gi1_tZ>>vdQiEnlI!P#zOI?s!HI{bm?2ZGdI&PQn(>sF;DY9&~"
    "*54krM+C+1ciIhSKzMt0?RhO~#ra;G4t_svM0T1&uCi0=Pp@;0whP-EeIvua$<_!xZk+bfGnEmn^nl;7cjeJizbPA5R^CUziYI"
    "=jWJ1;vl_MYhj6GGp9^r{3HFT!SmcpG1PodeoId@=Gx|^nzaMWIaXJ4N3#YgC5^N~J|lji$=AHld@T)%?TohCs+0=rV(TDopy#"
    "fuok<kWNv$nU%|$6;>a%>F{6tU)LuDytp6vIRa5?a~h4mF%^SGhh6JML7O@RjU6iX3*N>&6nSVqZN$u~`R^=;BONqzk$3j)Wr;"
    "V6o4vO1h+ZEda7E$-w<Vy#@DD=^KlzWzX~H|OZ)pw+$*>V&YyHUa+wU&=m93*#Hp;<$~eYPogna<L)pE_=+pgJ>^)DHQ8Z*Q|x"
    "1HUy`emxyyMQMNn&VPKbWFJ3BN@!7;=$>Ot-4Ppaz7S`j9oYOMbI>yqK_|trg{8Kn#`3koY)4@;Vu!ON6jQrYh-4JFjH9l5V5F3"
    "U5M2zocaEW4)ypP)n>x9UZTb#PKhdfaDg`U|bQtG048W@5<lDA4xX}41IMFXM7b*Ri*uP*Ua+LjB7+O~>vVF=M=SP&Q~+Z+XQf"
    "8njX(x3=h<#~x0`8HO2QowgAK3XdfrPAi=VrHs!o3tL@z!R)9gunT=eSO5@v_0DI@y4or=<yX$@2s84EH0if+gAk)^gMYOv6%Q"
    "mO5=lcOyI4wTuZp-i2spyEPKsEO-oY(Ql9C1>okJUx0iE_<<`|G!~8hqm~|>7j{G6cx0tQF%~$9wbb*+q4C?jpy?T7?U%t;wDD"
    "{!4jqrk~@!TLT>awIcekTfWSNTDl+p@$q&a~XLPHzxO@DgSSfXb6ZYTy&eM!PNJgdA~7@B;qBuaqQn7w&}gw<+SoZ>tbyn=do0"
    "KTk3W8>BMF5i|m}3x>;0x)pG(JlP*>K4C8vTgkgkW9<E{VZJB&d)8B?(>-6Q4)`Wl?)067DWx7;foFo>sqdfBOI#$?8J>&zzGh"
    "~&MC%B4gei+F62201q|Uljxsm&oPP3oGr@8*d?uiS%xk-tdWmFO0XnW(IY8%Ei6KZ#)uilqo|IfI@)Rqk~Pt<i2_TsK`x-!>hw"
    "iv~a{Ide-a+8>iBD6a#Zm`9k7i3Lm4VzJ{dApIbY_?_l;;d7I5c~fD8sl#>"
)

_EXPECTED_FOLDER_HINTS = {
    "birefnet": "models/background_removal",
    "depth_anything_3": "models/geometry_estimation or models/diffusion_models",
    "moge": "models/geometry_estimation",
    "lotus": "models/diffusion_models",
    "rtdetr": "models/diffusion_models",
    "sam3": "models/Stable-diffusion",
    "sam3d_body": "models/detection",
}


def _lotus_null_embeds() -> torch.Tensor:
    raw = zlib.decompress(base64.b85decode(_LOTUS_EMB_B85))
    vals = struct.unpack(f"<{2 * 1024}e", raw)
    return torch.tensor(vals, dtype=torch.float32).reshape(1, 2, 1024)


def list_tool_models(tool: str) -> list[tuple[str, str]]:
    """Return sorted [(filename, real_path)] discovered for a vision/geometry/seg tool."""
    from modules_forge import family_hints, model_index

    cls_names = set(family_hints.VISION_TOOLS.get(tool, ()))
    entries = model_index.index()
    by_name: dict[str, str] = {}
    for entry in entries.values():
        matched = entry.get("tool") == tool or (cls_names and entry.get("cls") in cls_names)
        if not matched:
            continue
        filepath = entry.get("file") or entry.get("path")
        if not filepath:
            continue
        name = os.path.basename(filepath)
        by_name.setdefault(name, entry.get("path") or filepath)
    return sorted(by_name.items(), key=lambda item: item[0].lower())


def is_allowed_model_file(path: str) -> bool:
    """Return True iff `path` is an existing file inside configured model roots or the model index."""
    if not isinstance(path, str) or not path or not os.path.isfile(path):
        return False

    from modules import paths_internal, shared
    from modules_forge import model_index

    real_path = os.path.realpath(path)
    abs_path = os.path.normpath(os.path.abspath(path))
    try:
        if real_path in model_index.index():
            return True
    except Exception:
        pass

    roots: list[str] = []
    try:
        roots.extend(model_index.roots())
    except Exception:
        pass
    for val in (
        getattr(paths_internal, "models_path", None),
        os.path.join(paths_internal.data_path, "models") if getattr(paths_internal, "data_path", None) else None,
    ):
        if isinstance(val, str) and val.strip():
            roots.append(val)

    cmd_opts = getattr(shared, "cmd_opts", None)
    if cmd_opts is not None:
        for attr in (
            "ckpt_dir",
            "vae_dir",
            "lora_dir",
            "clip_dir",
            "text_encoders_dir",
            "diffusion_models_dir",
            "model_patches_dir",
            "geometry_estimation_dir",
            "detection_dir",
            "background_removal_dir",
            "esrgan_models_path",
            "swinir_models_path",
            "scunet_models_path",
            "gradio_allowed_path",
        ):
            val = getattr(cmd_opts, attr, None)
            if isinstance(val, str) and val.strip():
                roots.append(val)
            elif isinstance(val, (list, tuple)):
                for item in val:
                    if isinstance(item, str) and item.strip():
                        roots.append(item)

    for root in roots:
        real_root = os.path.realpath(os.path.abspath(root))
        abs_root = os.path.normpath(os.path.abspath(root))
        try:
            if os.path.commonpath([real_root, real_path]) == real_root or os.path.commonpath([abs_root, abs_path]) == abs_root:
                return True
        except ValueError:
            continue
    return False


def ensure_allowed_model_file(path: str) -> str:
    """Ensure an explicit existing file path resides inside allowed model directories."""
    if not is_allowed_model_file(path):
        raise ValueError(f"Model path {path!r} is outside allowed model directories")
    return path


def resolve_tool_model(tool: str, requested: str | None = None) -> str:
    """Resolve a requested model name/path for a tool, or return the first discovered weight."""
    if requested and requested not in ("Automatic", "None"):
        if os.path.isfile(requested):
            return ensure_allowed_model_file(requested)
        candidates = list_tool_models(tool)
        for name, path in candidates:
            stem = os.path.splitext(name)[0]
            if requested in (name, stem, path):
                return path
        raise FileNotFoundError(
            f"{tool}: requested model {requested!r} not found (available: {[n for n, _ in candidates]})"
        )
    candidates = list_tool_models(tool)
    if not candidates:
        hint = _EXPECTED_FOLDER_HINTS.get(tool, "models")
        raise FileNotFoundError(f"No model found for {tool}: put weights in {hint}")
    return candidates[0][1]


def _unload_cached_unlocked():
    from modules import devices
    from modules_forge import dynamic_vram, forge_memory

    patchers = _LOADED_TOOL.get("patchers") or ()
    for patcher in patchers:
        if patcher is not None:
            try:
                forge_memory.unload_patcher(patcher)
            except Exception:
                pass
    _LOADED_TOOL["key"] = None
    _LOADED_TOOL["obj"] = None
    _LOADED_TOOL["patchers"] = ()
    vae = _LOTUS_VAE_CACHE.get("vae")
    if vae is not None and getattr(vae, "patcher", None) is not None:
        try:
            forge_memory.unload_patcher(vae.patcher)
        except Exception:
            pass
    _LOTUS_VAE_CACHE["path"] = None
    _LOTUS_VAE_CACHE["vae"] = None
    dynamic_vram.after_stage()
    try:
        devices.torch_gc()
    except Exception:
        pass


@contextlib.contextmanager
def active_tool_scope():
    """Mark a cached vision/3D/SR tool as actively executing so concurrent unloads do not evict its patchers."""
    global _ACTIVE_USES
    with _CACHE_LOCK:
        _ACTIVE_USES += 1
    try:
        yield
    finally:
        with _CACHE_LOCK:
            _ACTIVE_USES = max(0, _ACTIVE_USES - 1)


def guard_active_tool(fn):
    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        with active_tool_scope():
            return fn(*args, **kwargs)
    return _wrapped


def is_in_use() -> bool:
    """Return True while any vision, 3D, or SR tool forward is currently running."""
    with _CACHE_LOCK:
        return _ACTIVE_USES > 0


def cached_tool_is_preprocessor() -> bool:
    """Return True when the cached tool belongs to the ControlNet vision preprocessors rather than standalone 3D/SR engines."""
    with _CACHE_LOCK:
        key = _LOADED_TOOL.get("key")
        if key is not None:
            return key[0] in _VISION_PREPROCESSOR_TOOLS
        return _LOTUS_VAE_CACHE.get("vae") is not None


def has_cached_models() -> bool:
    """Return True if any vision, 3D, or SR tool model or Lotus VAE is currently cached."""
    with _CACHE_LOCK:
        return bool(_LOADED_TOOL.get("obj") is not None or _LOTUS_VAE_CACHE.get("vae") is not None)


def unload_vision_models(force: bool = False) -> bool:
    """Unload any cached vision/geometry/segmentation model and reset DynamicVRAM buffers."""
    with _CACHE_LOCK:
        if not force and _ACTIVE_USES > 0:
            return False
        _unload_cached_unlocked()
        return True


def _extract_patchers(obj) -> tuple:
    if obj is None:
        return ()
    if isinstance(obj, dict):
        out = []
        for val in obj.values():
            out.extend(_extract_patchers(val))
        return tuple(out)
    if hasattr(obj, "patcher"):
        return (obj.patcher,)
    return (obj,)


def _normalize_extra_cache_key(extra_paths) -> tuple:
    norm = []
    for item in extra_paths or ():
        if isinstance(item, (list, tuple)):
            norm.append(_normalize_extra_cache_key(item))
        elif isinstance(item, str) and item and os.path.exists(item):
            norm.append(os.path.realpath(item))
        else:
            norm.append(str(item or ""))
    return tuple(norm)


def get_cached_tool_model(tool: str, path: str, loader_fn, *, extra_paths=()):
    """Return a cached loaded model for (tool, realpath, extra_paths), unloading the previous tool if needed."""
    real = os.path.realpath(path)
    extra_key = _normalize_extra_cache_key(extra_paths)
    key = (tool, real) if not extra_key else (tool, real, extra_key)
    with _CACHE_LOCK:
        if _LOADED_TOOL.get("key") == key and _LOADED_TOOL.get("obj") is not None:
            return _LOADED_TOOL["obj"]
        _unload_cached_unlocked()
        obj = loader_fn(real)
        _LOADED_TOOL["key"] = key
        _LOADED_TOOL["obj"] = obj
        _LOADED_TOOL["patchers"] = _extract_patchers(obj)
        return obj


def coerce_image_tensor(images) -> torch.Tensor:
    """Normalize PIL image(s), numpy HWC array, or torch BHWC tensor to float32 [B, H, W, 3] in [0, 1]."""
    if isinstance(images, torch.Tensor):
        t = images.detach().cpu().float()
        if t.ndim == 3:
            t = t.unsqueeze(0)
        return t[..., :3].clamp(0.0, 1.0).contiguous()
    if isinstance(images, np.ndarray):
        arr = images
        if arr.dtype == np.uint8:
            t = torch.from_numpy(arr.astype(np.float32) / 255.0)
        else:
            t = torch.from_numpy(arr.astype(np.float32))
        if t.ndim == 3:
            t = t.unsqueeze(0)
        return t[..., :3].clamp(0.0, 1.0).contiguous()
    seq = images if isinstance(images, (list, tuple)) else [images]
    if not seq:
        raise ValueError("Expected at least one input image")
    items = []
    for item in seq:
        if isinstance(item, Image.Image):
            rgb = item.convert("RGB")
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
            items.append(torch.from_numpy(arr))
        elif isinstance(item, np.ndarray):
            arr = item.astype(np.float32) / (255.0 if item.dtype == np.uint8 else 1.0)
            items.append(torch.from_numpy(arr[..., :3]))
        elif isinstance(item, torch.Tensor):
            t = item.detach().cpu().float()
            items.append(t[0, ..., :3] if t.ndim == 4 else t[..., :3])
        else:
            raise TypeError(f"Unsupported image input type: {type(item).__name__}")
    return torch.stack(items, dim=0).clamp(0.0, 1.0).contiguous()


def pil_to_tensor(images) -> torch.Tensor:
    return coerce_image_tensor(images)


def tensor_to_pil_list(tensor: torch.Tensor) -> list[Image.Image]:
    t = tensor.detach().cpu().float().clamp(0.0, 1.0)
    if t.ndim == 3:
        t = t.unsqueeze(0)
    if t.shape[-1] == 1:
        t = t.expand(*t.shape[:-1], 3)
    arr = (t[..., :3].numpy() * 255.0).round().astype(np.uint8)
    return [Image.fromarray(arr[i], mode="RGB") for i in range(arr.shape[0])]


def tensor_to_mask_pil_list(mask_tensor: torch.Tensor) -> list[Image.Image]:
    t = mask_tensor.detach().cpu().float().clamp(0.0, 1.0)
    if t.ndim == 4 and t.shape[1] == 1:
        t = t[:, 0]
    elif t.ndim == 4 and t.shape[-1] == 1:
        t = t[..., 0]
    elif t.ndim == 2:
        t = t.unsqueeze(0)
    arr = (t.numpy() * 255.0).round().astype(np.uint8)
    return [Image.fromarray(arr[i], mode="L").convert("RGB") for i in range(arr.shape[0])]


def _pil_list_to_rgba_cutouts(orig_tensor: torch.Tensor, mask_tensor: torch.Tensor) -> list[Image.Image]:
    rgb = (orig_tensor.detach().cpu().float().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    m = mask_tensor.detach().cpu().float().clamp(0.0, 1.0)
    if m.ndim == 2:
        m = m.unsqueeze(0)
    alpha = (m.numpy() * 255.0).round().astype(np.uint8)
    out = []
    for i in range(rgb.shape[0]):
        rgba = np.dstack([rgb[i, :, :, :3], alpha[min(i, alpha.shape[0] - 1)]])
        out.append(Image.fromarray(rgba, mode="RGBA"))
    return out


# ---------------------------------------------------------------------------
# BiRefNet Background Removal
# ---------------------------------------------------------------------------
def _load_birefnet(path: str):
    import comfy.bg_removal_model
    from modules_forge import vae_nan

    vae_nan.sync_disable_mmap()
    bg = comfy.bg_removal_model.load(path)
    if bg is None:
        raise RuntimeError(f"{os.path.basename(path)} is not a valid background removal model")
    return bg


@guard_active_tool
def run_birefnet(
    images,
    model_path: str | None = None,
    output_mode: str = "rgba",
    *,
    keep_cached: bool = True,
) -> tuple[list[Image.Image], list[Image.Image], dict[str, Any]]:
    from modules_forge import dynamic_vram, forge_memory

    resolved = resolve_tool_model("birefnet", model_path)
    img_t = coerce_image_tensor(images)
    real = os.path.realpath(resolved)
    with _CACHE_LOCK:
        cached = _LOADED_TOOL.get("key") == ("birefnet", real) and _LOADED_TOOL.get("obj") is not None
    transient = not keep_cached and not cached
    bg_model = None
    try:
        if transient:
            bg_model = _load_birefnet(real)
        else:
            bg_model = get_cached_tool_model("birefnet", resolved, _load_birefnet)
        with torch.no_grad():
            mask = bg_model.encode_image(img_t)
        mask_pils = tensor_to_mask_pil_list(mask)
        if output_mode == "mask":
            primary = mask_pils
        else:
            primary = _pil_list_to_rgba_cutouts(img_t, mask)
        info = {
            "model": os.path.basename(resolved),
            "output_mode": output_mode,
            "frames": int(img_t.shape[0]),
            "mask_mean": round(float(mask.mean().item()), 4),
        }
        return primary, mask_pils, info
    finally:
        if transient and bg_model is not None:
            try:
                forge_memory.unload_patcher(getattr(bg_model, "patcher", None))
            except Exception:
                pass
            del bg_model
        dynamic_vram.after_stage()


# ---------------------------------------------------------------------------
# Depth Anything 3
# ---------------------------------------------------------------------------
def _load_diffusion_tool(path: str):
    import comfy.sd
    from modules_forge import vae_nan

    vae_nan.sync_disable_mmap()
    return comfy.sd.load_diffusion_model(path)


def _da3_normalize_confidence(conf: torch.Tensor) -> torch.Tensor:
    out = []
    for i in range(conf.shape[0]):
        c = conf[i]
        c_min, c_max = c.min(), c.max()
        out.append((c - c_min) / (c_max - c_min) if c_max > c_min else torch.ones_like(c))
    return torch.stack(out, dim=0)


@guard_active_tool
def run_depth_anything_3(
    images,
    model_path: str | None = None,
    resolution: int = 504,
    resize_method: str = "upper_bound_resize",
    output: str = "depth",
    normalization: str = "v2_style",
    apply_sky_clip: bool = False,
    colored: bool = False,
) -> tuple[list[Image.Image], dict[str, Any]]:
    import comfy.model_management as mm
    from comfy.ldm.colormap import turbo as _turbo
    from comfy.ldm.depth_anything_3 import preprocess as da3_preprocess
    from modules_forge import dynamic_vram

    resolved = resolve_tool_model("depth_anything_3", model_path)
    img_t = coerce_image_tensor(images)
    b, h, w, _ = img_t.shape
    patcher = get_cached_tool_model("depth_anything_3", resolved, _load_diffusion_tool)
    notices: list[str] = []

    try:
        mm.load_model_gpu(patcher)
        diffusion = patcher.model.diffusion_model
        device = mm.get_torch_device()
        dtype = diffusion.dtype if getattr(diffusion, "dtype", None) is not None else torch.float32
        res_int = max(140, min(2520, (int(resolution) // 14) * 14 or 504))

        depths, confs, skies = [], [], []
        for i in range(b):
            single = img_t[i:i + 1].to(device)
            x = da3_preprocess.preprocess_image(single, process_res=res_int, method=resize_method).to(dtype=dtype)
            with torch.no_grad():
                out = diffusion(x)
            depth_full = F.interpolate(out["depth"].unsqueeze(1).float(), size=(h, w), mode="bilinear", align_corners=False).squeeze(1).cpu()
            depths.append(depth_full)
            if "depth_conf" in out:
                confs.append(F.interpolate(out["depth_conf"].unsqueeze(1).float(), size=(h, w), mode="bilinear", align_corners=False).squeeze(1).cpu())
            if "sky" in out:
                skies.append(F.interpolate(out["sky"].unsqueeze(1).float(), size=(h, w), mode="bilinear", align_corners=False).squeeze(1).cpu())

        depth = torch.cat(depths, dim=0)
        sky = torch.cat(skies, dim=0) if skies else None
        confidence = torch.cat(confs, dim=0) if confs else None

        want_colored = bool(colored or output == "depth_colored")
        if output in ("depth", "depth_colored"):
            if apply_sky_clip and sky is not None:
                depth = torch.stack([da3_preprocess.apply_sky_aware_clip(depth[i], sky[i]) for i in range(depth.shape[0])], dim=0)
            elif apply_sky_clip and sky is None:
                notices.append("apply_sky_clip requested but model produced no sky head; skipped sky clip")

            if normalization == "v2_style":
                norm = torch.stack(
                    [da3_preprocess.normalize_depth_v2_style(depth[i], sky[i] if sky is not None else None) for i in range(b)],
                    dim=0,
                )
            elif normalization == "min_max":
                norm = da3_preprocess.normalize_depth_min_max(depth)
            else:
                norm = depth
            if normalization != "raw":
                norm = norm.clamp(0.0, 1.0)
            else:
                d_min = norm.amin(dim=(-2, -1), keepdim=True)
                d_max = norm.amax(dim=(-2, -1), keepdim=True)
                norm = ((norm - d_min) / (d_max - d_min).clamp_min(1e-6)).clamp(0.0, 1.0)
            vis = _turbo(norm) if want_colored else norm.unsqueeze(-1).repeat(1, 1, 1, 3)
        elif output == "sky_mask":
            if sky is None:
                notices.append("sky_mask unavailable on this DA3 variant; falling back to normalized depth")
                norm = da3_preprocess.normalize_depth_v2_style(depth[0]).unsqueeze(0) if b == 1 else da3_preprocess.normalize_depth_min_max(depth)
                vis = _turbo(norm) if want_colored else norm.unsqueeze(-1).repeat(1, 1, 1, 3)
            else:
                vis = _turbo(sky) if want_colored else sky.unsqueeze(-1).expand(*sky.shape, 3)
        elif output == "confidence":
            if confidence is None:
                notices.append("confidence unavailable on this DA3 variant; falling back to normalized depth")
                norm = da3_preprocess.normalize_depth_min_max(depth)
                vis = _turbo(norm) if want_colored else norm.unsqueeze(-1).repeat(1, 1, 1, 3)
            else:
                conf_n = _da3_normalize_confidence(confidence)
                vis = _turbo(conf_n) if want_colored else conf_n.unsqueeze(-1).expand(*conf_n.shape, 3)
        else:
            raise ValueError(f"Unknown DA3 output mode: {output!r}")

        info = {
            "model": os.path.basename(resolved),
            "output": output,
            "has_sky": sky is not None,
            "has_confidence": confidence is not None,
            "resolution": res_int,
            "notices": notices,
        }
        return tensor_to_pil_list(vis), info
    finally:
        dynamic_vram.after_stage()


# ---------------------------------------------------------------------------
# MoGe 2 (and MoGe v1 / v3)
# ---------------------------------------------------------------------------
def _moge_normals_from_points(points: torch.Tensor) -> torch.Tensor:
    finite = torch.isfinite(points).all(dim=-1)
    pts = torch.where(finite.unsqueeze(-1), points, torch.zeros_like(points))
    dx = pts[..., :, 2:, :] - pts[..., :, :-2, :]
    dy = pts[..., 2:, :, :] - pts[..., :-2, :, :]
    dx = F.pad(dx.permute(0, 3, 1, 2), (1, 1, 0, 0)).permute(0, 2, 3, 1)
    dy = F.pad(dy.permute(0, 3, 1, 2), (0, 0, 1, 1)).permute(0, 2, 3, 1)
    n = torch.cross(dy, dx, dim=-1)
    n = F.normalize(n, dim=-1)
    return torch.where(finite.unsqueeze(-1), n, torch.zeros_like(n))


def _moge_normalize_disparity(depth: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(depth)
    for i in range(depth.shape[0]):
        d = depth[i]
        valid = torch.isfinite(d) & (d > 0)
        if not valid.any():
            continue
        disp = torch.where(valid, 1.0 / d.clamp_min(1e-6), torch.zeros_like(d))
        disp_valid = disp[valid]
        lo = torch.quantile(disp_valid, 0.001)
        hi = torch.quantile(disp_valid, 0.999)
        scale = (hi - lo).clamp_min(1e-6)
        norm = ((disp - lo) / scale).clamp(0.0, 1.0)
        out[i] = torch.where(valid, norm, torch.zeros_like(norm))
    return out


def _load_moge(path: str):
    import comfy.utils
    from comfy.ldm.moge.model import MoGeModel
    from modules_forge import vae_nan

    vae_nan.sync_disable_mmap()
    sd = comfy.utils.load_torch_file(path, safe_load=True)
    return MoGeModel(sd)


@guard_active_tool
def run_moge(
    images,
    model_path: str | None = None,
    resolution_level: int = 9,
    fov_x_degrees: float = 0.0,
    output: str = "depth",
    force_projection: bool = True,
    apply_mask: bool = True,
    batch_size: int = 4,
) -> tuple[list[Image.Image], dict[str, Any]]:
    from comfy.ldm.colormap import turbo as _turbo
    from modules_forge import dynamic_vram

    resolved = resolve_tool_model("moge", model_path)
    img_t = coerce_image_tensor(images)
    bchw = img_t.movedim(-1, -3).contiguous()
    fov = None if float(fov_x_degrees) <= 0 else float(fov_x_degrees)
    res_level = max(0, min(9, int(resolution_level)))
    moge = get_cached_tool_model("moge", resolved, _load_moge)

    try:
        chunks = []
        step = max(1, int(batch_size))
        with torch.no_grad():
            for i in range(0, bchw.shape[0], step):
                chunks.append(
                    moge.infer(
                        bchw[i:i + step],
                        resolution_level=res_level,
                        fov_x=fov,
                        force_projection=bool(force_projection),
                        apply_mask=bool(apply_mask),
                    )
                )

        geom: dict[str, torch.Tensor] = {}
        for field in ("points", "depth", "intrinsics", "mask", "normal"):
            vals = [c[field] for c in chunks if field in c]
            if vals:
                geom[field] = torch.cat(vals, dim=0)

        is_normal = output in ("normal_directx", "normal_opengl")
        opengl = output.endswith("_opengl")
        if output in ("depth", "depth_colored"):
            src = geom["depth"]
        elif is_normal:
            src = geom["normal"] if "normal" in geom else geom["points"]
        elif output == "mask":
            src = geom["mask"].float()
        else:
            raise ValueError(f"Unknown MoGe output mode: {output!r}")

        rendered = []
        for i in range(src.shape[0]):
            slc = src[i:i + 1].float()
            if output in ("depth", "depth_colored"):
                d = _moge_normalize_disparity(slc)
                rendered.append(_turbo(d) if output == "depth_colored" else d.unsqueeze(-1).expand(*d.shape, 3))
            elif is_normal:
                n = slc if "normal" in geom else _moge_normals_from_points(slc)
                y_sign = -1.0 if opengl else 1.0
                n = n * n.new_tensor([1.0, y_sign, -1.0])
                rendered.append((n * 0.5 + 0.5).clamp(0.0, 1.0))
            else:
                rendered.append(slc.unsqueeze(-1).expand(*slc.shape, 3))

        fovs = []
        if "intrinsics" in geom:
            for k in geom["intrinsics"]:
                fx_norm = float(k[0, 0].item())
                if fx_norm > 0:
                    fovs.append(round(2.0 * math.degrees(math.atan(0.5 / fx_norm)), 2))

        info = {
            "model": os.path.basename(resolved),
            "version": getattr(moge, "version", "v2"),
            "output": output,
            "has_normal_head": "normal" in geom,
            "fov_x_degrees": fovs,
        }
        return tensor_to_pil_list(torch.cat(rendered, dim=0)), info
    finally:
        dynamic_vram.after_stage()


# ---------------------------------------------------------------------------
# Lotus Depth / Normal
# ---------------------------------------------------------------------------
def _find_sd15_vae_path(explicit: str | None = None) -> str:
    from modules import sd_vae

    if explicit and os.path.isfile(explicit):
        return ensure_allowed_model_file(explicit)
    if not sd_vae.vae_dict:
        sd_vae.refresh_vae_list()
    bad_tokens = ("flux", "wan", "hunyuan", "cogvideo", "ace", "seedvr", "mochi", "trellis", "tripo", "relay", "minimax", "qwen", "lumina", "ltx", "ae.safetensors")
    scored: list[tuple[int, str]] = []
    for name, path in sd_vae.vae_dict.items():
        low = name.lower()
        if any(tok in low for tok in bad_tokens):
            continue
        score = 0 if ("vae-ft-mse" in low or "vae-ft-ema" in low or "sd-vae" in low or "sd15" in low) else 1
        scored.append((score, path))
    scored.sort(key=lambda item: (item[0], item[1]))
    if not scored:
        raise FileNotFoundError("Lotus requires a standard SD1.5 4-channel VAE in models/VAE (e.g. vae-ft-mse)")
    return scored[0][1]


def _get_lotus_vae(vae_path: str | None = None):
    import comfy.sd
    import comfy.utils
    from modules import sd_models, sd_vae

    if vae_path is None:
        sd_model = sd_models.model_data.sd_model
        if sd_model is not None and (getattr(sd_model, "is_sd1", False) or getattr(sd_model, "is_sd2", False)):
            vae = getattr(getattr(sd_model, "forge_objects", None), "vae", None)
            if vae is not None and getattr(vae, "latent_channels", None) == 4 and getattr(vae, "latent_dim", None) == 2:
                return vae, "active_model_vae"

    resolved_vae = _find_sd15_vae_path(vae_path)
    real_vae = os.path.realpath(resolved_vae)
    with _CACHE_LOCK:
        if _LOTUS_VAE_CACHE.get("path") == real_vae and _LOTUS_VAE_CACHE.get("vae") is not None:
            return _LOTUS_VAE_CACHE["vae"], os.path.basename(real_vae)
        sd = comfy.utils.load_torch_file(real_vae, safe_load=True)
        vae = comfy.sd.VAE(sd=sd)
        if (vae.latent_channels, vae.latent_dim, vae.downscale_ratio) != (4, 2, 8):
            raise RuntimeError(f"VAE {os.path.basename(real_vae)} is not an SD1.5 4-channel 8x VAE")
        sd_vae.apply_vae_reflective_padding(vae)
        _LOTUS_VAE_CACHE["path"] = real_vae
        _LOTUS_VAE_CACHE["vae"] = vae
        return vae, os.path.basename(real_vae)


@guard_active_tool
def run_lotus(
    images,
    model_path: str | None = None,
    vae_path: str | None = None,
    resolution: int = 768,
) -> tuple[list[Image.Image], dict[str, Any]]:
    import comfy.sample
    import comfy.utils
    from modules_forge import dynamic_vram

    resolved = resolve_tool_model("lotus", model_path)
    img_t = coerce_image_tensor(images)
    b, orig_h, orig_w, _ = img_t.shape
    patcher = get_cached_tool_model("lotus", resolved, _load_diffusion_tool)
    vae, vae_label = _get_lotus_vae(vae_path)

    try:
        res = max(128, int(resolution))
        if orig_h >= orig_w:
            target_h = max(8, (res // 8) * 8)
            target_w = max(8, round(orig_w * target_h / orig_h / 8) * 8)
        else:
            target_w = max(8, (res // 8) * 8)
            target_h = max(8, round(orig_h * target_w / orig_w / 8) * 8)

        resized = comfy.utils.common_upscale(img_t.movedim(-1, 1), target_w, target_h, "bilinear", "disabled").movedim(1, -1)
        latent = vae.encode(resized[..., :3].cpu().float())

        cond = [[_lotus_null_embeds(), {}]]
        noise = comfy.sample.prepare_empty_noise(latent)
        with torch.no_grad():
            samples = comfy.sample.sample(
                patcher,
                noise=noise,
                steps=1,
                cfg=1.0,
                sampler_name="euler",
                scheduler="simple",
                positive=cond,
                negative=cond,
                latent_image=latent,
                denoise=1.0,
                disable_noise=True,
                seed=0,
            )
        decoded = vae.decode(samples)
        if decoded.ndim == 5:
            decoded = decoded[:, 0]
        if (decoded.shape[1], decoded.shape[2]) != (orig_h, orig_w):
            decoded = comfy.utils.common_upscale(decoded.movedim(-1, 1), orig_w, orig_h, "bilinear", "disabled").movedim(1, -1)

        info = {
            "model": os.path.basename(resolved),
            "vae": vae_label,
            "work_size": [target_w, target_h],
            "frames": int(b),
        }
        return tensor_to_pil_list(decoded), info
    finally:
        dynamic_vram.after_stage()


# ---------------------------------------------------------------------------
# RT-DETR v4 Object Detection
# ---------------------------------------------------------------------------
def _draw_bboxes_pil(img: Image.Image, detections: list[dict[str, Any]]) -> Image.Image:
    from comfy.ldm.rt_detr.rtdetr_v4 import COCO_CLASSES

    out = img.copy()
    if not detections:
        return out
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font = ImageFont.load_default()
    palette = [
        (255, 0, 0), (0, 200, 0), (0, 0, 255), (255, 165, 0),
        (128, 0, 128), (0, 255, 255), (255, 20, 147), (100, 149, 237),
    ]
    for det in sorted(detections, key=lambda d: d.get("score", 1.0)):
        x1 = float(det["x"])
        y1 = float(det["y"])
        x2 = x1 + float(det["width"])
        y2 = y1 + float(det["height"])
        label = det.get("label")
        score = float(det.get("score", 1.0))
        color_idx = COCO_CLASSES.index(label) if label in COCO_CLASSES else 0
        c = palette[color_idx % len(palette)]
        draw.rectangle([x1, y1, x2, y2], outline=c, width=3)
        if label:
            draw.text((x1 + 2, y1 + 2), f"{label} {score:.2f}", fill=c, font=font)
    return out


@guard_active_tool
def run_rtdetr(
    images,
    model_path: str | None = None,
    threshold: float = 0.5,
    class_name: str = "all",
    max_detections: int = 100,
    draw: bool = True,
) -> tuple[list[Image.Image], list[list[dict[str, Any]]], dict[str, Any]]:
    import comfy.model_management
    import comfy.utils
    from comfy.ldm.rt_detr.rtdetr_v4 import COCO_CLASSES
    from modules_forge import dynamic_vram

    resolved = resolve_tool_model("rtdetr", model_path)
    img_t = coerce_image_tensor(images)
    b, h, w, _ = img_t.shape
    patcher = get_cached_tool_model("rtdetr", resolved, _load_diffusion_tool)

    try:
        comfy.model_management.load_model_gpu(patcher)
        results = []
        with torch.no_grad():
            for i in range(0, b, 32):
                batch = img_t[i:i + 32]
                image_in = comfy.utils.common_upscale(batch.movedim(-1, 1), 640, 640, "bilinear", crop="disabled")
                results.extend(patcher.model.diffusion_model(image_in, (w, h)))

        all_bbox_dicts: list[list[dict[str, Any]]] = []
        for det in results:
            keep = det["scores"] > float(threshold)
            boxes = det["boxes"][keep].cpu()
            labels = det["labels"][keep].cpu()
            scores = det["scores"][keep].cpu()
            bbox_dicts = [
                {
                    "x": float(box[0]),
                    "y": float(box[1]),
                    "width": float(box[2] - box[0]),
                    "height": float(box[3] - box[1]),
                    "label": COCO_CLASSES[int(label)],
                    "score": float(score),
                }
                for box, label, score in zip(boxes, labels, scores)
                if class_name == "all" or COCO_CLASSES[int(label)] == class_name
            ]
            bbox_dicts.sort(key=lambda d: d["score"], reverse=True)
            all_bbox_dicts.append(bbox_dicts[:max(1, int(max_detections))])

        pils = tensor_to_pil_list(img_t)
        if draw:
            pils = [_draw_bboxes_pil(pil, dets) for pil, dets in zip(pils, all_bbox_dicts)]

        info = {
            "model": os.path.basename(resolved),
            "threshold": float(threshold),
            "class_name": class_name,
            "detections_per_frame": [len(x) for x in all_bbox_dicts],
            "total_detections": sum(len(x) for x in all_bbox_dicts),
            "bboxes": all_bbox_dicts,
        }
        return pils, all_bbox_dicts, info
    finally:
        dynamic_vram.after_stage()


# ---------------------------------------------------------------------------
# SAM 3 / SAM 3.1 Segmentation & Tracking
# ---------------------------------------------------------------------------
def _load_sam3_bundle(path: str):
    import comfy.sd
    from modules import shared
    from modules_forge import vae_nan

    vae_nan.sync_disable_mmap()
    model, clip, _, _ = comfy.sd.load_checkpoint_guess_config(
        path,
        output_vae=False,
        output_clip=True,
        output_model=True,
        embedding_directory=getattr(shared.cmd_opts, "embeddings_dir", None),
    )
    if model is None:
        raise RuntimeError(f"Failed to load SAM3 model from {path}")
    return {"model": model, "clip": clip}


def _sam3_extract_text_prompts(conditioning, device, dtype, default_max_detections: int = 10):
    cond_meta = conditioning[0][1]
    multi = cond_meta.get("sam3_multi_cond")
    prompts = []
    if multi is not None:
        for entry in multi:
            emb = entry["cond"].to(device=device, dtype=dtype)
            mask = entry["attention_mask"].to(device) if entry["attention_mask"] is not None else None
            if mask is None:
                mask = torch.ones(emb.shape[0], emb.shape[1], dtype=torch.int64, device=device)
            prompts.append((emb, mask, entry.get("max_detections", default_max_detections)))
    else:
        emb = conditioning[0][0].to(device=device, dtype=dtype)
        mask = cond_meta.get("attention_mask")
        mask = mask.to(device) if mask is not None else torch.ones(emb.shape[0], emb.shape[1], dtype=torch.int64, device=device)
        prompts.append((emb, mask, default_max_detections))
    return prompts


def _sam3_refine_mask(sam3_model, orig_image_hwc, coarse_mask, box_xyxy, h, w, device, dtype, iterations):
    import comfy.utils

    def _coarse_fallback():
        return (F.interpolate(coarse_mask.unsqueeze(0).unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False)[0] > 0).float()

    if iterations <= 0:
        return _coarse_fallback()

    pad_frac = 0.1
    x1, y1, x2, y2 = box_xyxy.tolist()
    bw, bh = x2 - x1, y2 - y1
    cx1 = max(0, int(x1 - bw * pad_frac))
    cy1 = max(0, int(y1 - bh * pad_frac))
    cx2 = min(w, int(x2 + bw * pad_frac))
    cy2 = min(h, int(y2 + bh * pad_frac))
    if cx2 <= cx1 or cy2 <= cy1:
        return _coarse_fallback()

    crop = orig_image_hwc[cy1:cy2, cx1:cx2, :3]
    crop_1008 = comfy.utils.common_upscale(crop.unsqueeze(0).movedim(-1, 1), 1008, 1008, "bilinear", crop="disabled")
    crop_frame = crop_1008.to(device=device, dtype=dtype)
    crop_h, crop_w = cy2 - cy1, cx2 - cx1

    mask_h, mask_w = coarse_mask.shape[-2:]
    mx1, my1 = int(cx1 / w * mask_w), int(cy1 / h * mask_h)
    mx2, my2 = int(cx2 / w * mask_w), int(cy2 / h * mask_h)
    if mx2 <= mx1 or my2 <= my1:
        return _coarse_fallback()
    mask_logit = coarse_mask[..., my1:my2, mx1:mx2].unsqueeze(0).unsqueeze(0)
    for _ in range(iterations):
        coarse_input = F.interpolate(mask_logit, size=(1008, 1008), mode="bilinear", align_corners=False)
        mask_logit = sam3_model.forward_segment(crop_frame, mask_inputs=coarse_input)

    refined_crop = F.interpolate(mask_logit, size=(crop_h, crop_w), mode="bilinear", align_corners=False)
    full_mask = torch.zeros(1, 1, h, w, device=device, dtype=dtype)
    full_mask[:, :, cy1:cy2, cx1:cx2] = refined_crop
    coarse_full = F.interpolate(coarse_mask.unsqueeze(0).unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False)
    return ((full_mask[0] > 0) | (coarse_full[0] > 0)).float()


def _parse_coords_arg(coords) -> list[dict[str, float]]:
    if not coords:
        return []
    if isinstance(coords, str):
        parsed = json.loads(coords)
        return parsed if isinstance(parsed, list) else []
    return list(coords)


def _sam3_overlay_pil(img_tensor_single: torch.Tensor, union_mask: torch.Tensor, frame_boxes: list[dict[str, Any]]) -> Image.Image:
    base = img_tensor_single[..., :3].detach().cpu().float().clone()
    m = union_mask.detach().cpu().float().clamp(0.0, 1.0) > 0.5
    tint = torch.tensor([0.1, 0.85, 0.45], dtype=torch.float32)
    base[m] = base[m] * 0.45 + tint * 0.55
    pil = Image.fromarray((base.clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8), mode="RGB")
    if frame_boxes:
        draw = ImageDraw.Draw(pil)
        for box in frame_boxes:
            x1, y1 = float(box["x"]), float(box["y"])
            draw.rectangle([x1, y1, x1 + float(box["width"]), y1 + float(box["height"])], outline=(0, 230, 140), width=2)
    return pil


@guard_active_tool
def run_sam3_detect(
    images,
    model_path: str | None = None,
    prompt: str = "",
    bboxes=None,
    positive_coords=None,
    negative_coords=None,
    threshold: float = 0.5,
    refine_iterations: int = 2,
    individual_masks: bool = False,
    output_mode: str = "mask",
    max_detections: int = 10,
) -> tuple[list[Image.Image], list[Image.Image], list[list[dict[str, Any]]], dict[str, Any]]:
    import comfy.model_management
    import comfy.utils
    from modules_forge import dynamic_vram

    resolved = resolve_tool_model("sam3", model_path)
    img_t = coerce_image_tensor(images)
    b, h, w, _ = img_t.shape
    bundle = get_cached_tool_model("sam3", resolved, _load_sam3_bundle)
    model = bundle["model"]
    clip = bundle.get("clip")

    try:
        conditioning = None
        if prompt and prompt.strip():
            if clip is None:
                raise RuntimeError(f"SAM3 checkpoint {os.path.basename(resolved)} has no embedded language backbone for text prompts")
            tokens = clip.tokenize(prompt.strip())
            conditioning = clip.encode_from_tokens_scheduled(tokens)

        pos_pts = _parse_coords_arg(positive_coords)
        neg_pts = _parse_coords_arg(negative_coords)
        if conditioning is None and not bboxes and not pos_pts and not neg_pts:
            raise ValueError("SAM3 requires a text prompt, bounding boxes, or point coordinates")

        image_in = comfy.utils.common_upscale(img_t.movedim(-1, 1), 1008, 1008, "bilinear", crop="disabled")

        def _boxes_to_tensor(box_list):
            coords = []
            for d in box_list:
                cx = (d["x"] + d["width"] / 2) / w
                cy = (d["y"] + d["height"] / 2) / h
                coords.append([cx, cy, d["width"] / w, d["height"] / h])
            return torch.tensor([coords], dtype=torch.float32)

        per_frame_boxes = None
        if bboxes:
            if isinstance(bboxes, dict):
                shared_b = _boxes_to_tensor([bboxes])
                per_frame_boxes = [shared_b] * b
            elif isinstance(bboxes, list) and isinstance(bboxes[0], list):
                per_frame_boxes = [_boxes_to_tensor(fb) if fb else None for fb in bboxes]
                while len(per_frame_boxes) < b:
                    per_frame_boxes.append(per_frame_boxes[-1] if per_frame_boxes else None)
            elif isinstance(bboxes, list):
                shared_b = _boxes_to_tensor(bboxes)
                per_frame_boxes = [shared_b] * b

        comfy.model_management.load_model_gpu(model)
        device = comfy.model_management.get_torch_device()
        dtype = model.model.get_dtype()
        sam3_model = model.model.diffusion_model

        point_inputs = None
        if pos_pts or neg_pts:
            all_coords = [[p["x"] / w * 1008, p["y"] / h * 1008] for p in pos_pts] + [[p["x"] / w * 1008, p["y"] / h * 1008] for p in neg_pts]
            all_labels = [1] * len(pos_pts) + [0] * len(neg_pts)
            point_inputs = {
                "point_coords": torch.tensor([all_coords], dtype=dtype, device=device),
                "point_labels": torch.tensor([all_labels], dtype=torch.int32, device=device),
            }

        cond_list = _sam3_extract_text_prompts(conditioning, device, dtype, default_max_detections=max(1, int(max_detections))) if conditioning else []
        has_text = len(cond_list) > 0

        all_bbox_dicts: list[list[dict[str, Any]]] = []
        union_masks: list[torch.Tensor] = []
        individual_list: list[torch.Tensor] = []

        with torch.no_grad():
            for idx in range(b):
                frame = image_in[idx:idx + 1].to(device=device, dtype=dtype)
                b_boxes = per_frame_boxes[idx].to(device=device, dtype=dtype) if (per_frame_boxes is not None and per_frame_boxes[idx] is not None) else None
                frame_bbox_dicts: list[dict[str, Any]] = []
                frame_masks: list[torch.Tensor] = []

                if point_inputs is not None:
                    mask_logit = sam3_model.forward_segment(frame, point_inputs=point_inputs)
                    for _ in range(max(0, int(refine_iterations) - 1)):
                        mask_logit = sam3_model.forward_segment(frame, mask_inputs=mask_logit)
                    mask = F.interpolate(mask_logit, size=(h, w), mode="bilinear", align_corners=False)
                    frame_masks.append((mask[0] > 0).float())

                if b_boxes is not None and not has_text:
                    for box_cxcywh in b_boxes[0]:
                        cx, cy, bw, bh = box_cxcywh.tolist()
                        sam_box = torch.tensor(
                            [[[(cx - bw / 2) * 1008, (cy - bh / 2) * 1008], [(cx + bw / 2) * 1008, (cy + bh / 2) * 1008]]],
                            device=device,
                            dtype=dtype,
                        )
                        mask_logit = sam3_model.forward_segment(frame, box_inputs=sam_box)
                        for _ in range(max(0, int(refine_iterations) - 1)):
                            mask_logit = sam3_model.forward_segment(frame, mask_inputs=mask_logit)
                        mask = F.interpolate(mask_logit, size=(h, w), mode="bilinear", align_corners=False)
                        frame_masks.append((mask[0] > 0).float())

                for text_embeddings, text_mask, max_det in cond_list:
                    results = sam3_model(
                        frame,
                        text_embeddings=text_embeddings,
                        text_mask=text_mask,
                        boxes=b_boxes,
                        threshold=float(threshold),
                        orig_size=(h, w),
                    )
                    pred_boxes = results["boxes"][0]
                    scores = results["scores"][0]
                    masks = results["masks"][0]
                    probs = scores.sigmoid()
                    keep = probs > float(threshold)
                    kept_boxes = pred_boxes[keep].cpu()
                    kept_scores = probs[keep].cpu()
                    kept_masks = masks[keep]
                    order = kept_scores.argsort(descending=True)[:max_det]
                    kept_boxes = kept_boxes[order]
                    kept_scores = kept_scores[order]
                    kept_masks = kept_masks[order]

                    for box, score in zip(kept_boxes, kept_scores):
                        frame_bbox_dicts.append({
                            "x": float(box[0]),
                            "y": float(box[1]),
                            "width": float(box[2] - box[0]),
                            "height": float(box[3] - box[1]),
                            "score": float(score),
                        })
                    for m, box in zip(kept_masks, kept_boxes):
                        frame_masks.append(
                            _sam3_refine_mask(sam3_model, img_t[idx], m, box, h, w, device, dtype, int(refine_iterations))
                        )

                all_bbox_dicts.append(frame_bbox_dicts)
                if frame_masks:
                    combined = torch.cat(frame_masks, dim=0)
                    union_masks.append((combined > 0).any(dim=0).float().cpu())
                    individual_list.append(combined.cpu())
                else:
                    union_masks.append(torch.zeros(h, w))
                    individual_list.append(torch.zeros(0, h, w))

        union_t = torch.stack(union_masks, dim=0)
        union_mask_pils = tensor_to_mask_pil_list(union_t)
        extra_pils: list[Image.Image] = []
        if output_mode == "cutout":
            primary = _pil_list_to_rgba_cutouts(img_t, union_t)
            extra_pils = union_mask_pils
        elif output_mode == "overlay":
            primary = [_sam3_overlay_pil(img_t[i], union_t[i], all_bbox_dicts[i]) for i in range(b)]
            extra_pils = union_mask_pils
        else:
            primary = union_mask_pils
            if individual_masks or output_mode == "individual_masks":
                for comb in individual_list:
                    if comb.shape[0] > 0:
                        extra_pils.extend(tensor_to_mask_pil_list(comb))

        info = {
            "model": os.path.basename(resolved),
            "prompt": prompt,
            "output_mode": output_mode,
            "objects_per_frame": [int(c.shape[0]) for c in individual_list],
            "bboxes": all_bbox_dicts,
        }
        return primary, extra_pils, all_bbox_dicts, info
    finally:
        dynamic_vram.after_stage()


@guard_active_tool
def run_sam3_video_track(
    frames,
    model_path: str | None = None,
    prompt: str = "",
    initial_mask: torch.Tensor | None = None,
    detection_threshold: float = 0.5,
    max_objects: int = 4,
    detect_interval: int = 1,
) -> torch.Tensor:
    import comfy.model_management
    from comfy.ldm.sam3.tracker import unpack_masks
    from modules_forge import dynamic_vram

    resolved = resolve_tool_model("sam3", model_path)
    img_t = coerce_image_tensor(frames)
    n_frames, h, w, _ = img_t.shape
    bundle = get_cached_tool_model("sam3", resolved, _load_sam3_bundle)
    model = bundle["model"]
    clip = bundle.get("clip")

    try:
        comfy.model_management.load_model_gpu(model)
        device = comfy.model_management.get_torch_device()
        dtype = model.model.get_dtype()
        sam3_model = model.model.diffusion_model

        text_prompts = None
        if prompt and prompt.strip():
            if clip is None:
                raise RuntimeError("SAM3 video tracking prompt requires an embedded text encoder")
            tokens = clip.tokenize(prompt.strip())
            cond = clip.encode_from_tokens_scheduled(tokens)
            text_prompts = [(emb, mask) for emb, mask, _ in _sam3_extract_text_prompts(cond, device, dtype)]
        elif initial_mask is None:
            raise ValueError("SAM3 video tracking requires either a prompt or an initial_mask")

        init_masks = initial_mask.unsqueeze(1).to(device=device, dtype=dtype) if initial_mask is not None else None
        with torch.no_grad():
            result = sam3_model.forward_video(
                images=img_t.movedim(-1, 1),
                initial_masks=init_masks,
                pbar=None,
                text_prompts=text_prompts,
                new_det_thresh=float(detection_threshold),
                max_objects=int(max_objects),
                detect_interval=max(1, int(detect_interval)),
                target_device=device,
                target_dtype=dtype,
            )

        packed = result.get("packed_masks")
        if packed is None or packed.shape[1] == 0:
            return torch.zeros(n_frames, h, w)
        union_packed = packed[:, 0].clone()
        for i in range(1, packed.shape[1]):
            union_packed |= packed[:, i]
        union = unpack_masks(union_packed).unsqueeze(1).float()
        return F.interpolate(union, size=(h, w), mode="bilinear", align_corners=False)[:, 0].cpu()
    finally:
        dynamic_vram.after_stage()


# ---------------------------------------------------------------------------
# WAN 2.1 FlowRVS Video Segmentation Conditioning Recipe (host recipe)
# ---------------------------------------------------------------------------
def wan_flow_rvs_encode(positive, negative, vae, width, height, length, batch_size=1, control_video=None):
    """Encode input video frames through the 3-ch Wan mask VAE encoder for FlowRVS."""
    import comfy.model_management
    import comfy.utils

    if control_video is None:
        raise ValueError("FlowRVS on Wan 2.1 requires a Control video (control_video)")

    frames = control_video[..., :3]
    target_len = int(length) if length is not None else int(frames.shape[0])
    target_len = max(1, target_len)
    if frames.shape[0] > target_len:
        frames = frames[:target_len]
    elif frames.shape[0] < target_len:
        pad = frames[-1:].repeat(target_len - frames.shape[0], 1, 1, 1)
        frames = torch.cat([frames, pad], dim=0)

    resized = comfy.utils.common_upscale(frames.movedim(-1, 1), int(width), int(height), "bilinear", "center").movedim(1, -1)
    latent = vae.encode(resized.cpu().float())
    if int(batch_size) > 1 and latent.shape[0] != int(batch_size):
        latent = latent.repeat(int(batch_size), 1, 1, 1, 1)
    return (positive, negative, {"samples": latent.to(comfy.model_management.intermediate_device())})
