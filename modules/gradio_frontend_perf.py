"""Runtime frontend JS patches for Gradio 6.33+ large-tree performance bottlenecks.

Patches served in-memory by ``_GradioFrontendPerfMiddleware`` in
``modules/initialize_util.py`` without modifying files inside site-packages.
Every transform validates exact match counts and falls back untouched if an
upstream Gradio release changes the expected bundle structure.
"""

from __future__ import annotations

import hashlib
import re

PATCH_ETAG_SUFFIX = "-rfperf2"

ASSET_PATH_RE = re.compile(r"(?:^|/)assets/(?P<kind>Blocks|core|Index)-[^/]+\.js$")

_ID = r"[A-Za-z_$][\w$]*"
_PRIV = r"#[A-Za-z_$][\w$]*"

# Bug 1 (Blocks-*.js): locate the reactive reload_count prop getter (default 0)
_RE_BLOCKS_RELOAD_COUNT = re.compile(
    rf"\b(?P<rc>{_ID})={_ID}\((?P<props>{_ID}),[`'\"]reload_count[`'\"],\d+,0\)"
)

# Bug 2 (core-*.js): Core / AppTree class accessors, tree construction, postprocess, lookups
_RE_CORE_ROOT_ACCESSORS = re.compile(
    rf"get root\(\)\{{return (?P<get_fn>{_ID})\(this\.(?P<sig>{_PRIV})\)\}}"
    rf"set root\((?P<arg>{_ID})\)\{{(?P<set_fn>{_ID})\(this\.(?P=sig),(?P=arg),!0\)\}}"
)

_RE_CORE_BUILD_TREE = re.compile(
    rf"(?P<sep>[,;])this\.root=this\.create_node\(\{{id:(?P<layout>{_ID})\.id,children:\[\]\}},new Map,!0\);"
    rf"(?P<mid>for\(let {_ID} of {_ID}\){_ID}\.props\.visible!=0&&this\.components_to_register\.add\({_ID}\.id\);"
    rf"(?:this\.client={_ID},)?"
    rf"this\.prepare\(\);let {_ID}={_ID}\.reduce\(\({_ID},{_ID}\)=>\({_ID}\.set\({_ID}\.id,{_ID}\),{_ID}\),new Map\);)"
    rf"this\.root\.children=(?P<children_expr>this\.{_PRIV}\.children\.map\([^;]+?\)),"
    rf"(?P<meta>this\.component_ids={_ID}\.map\([^)]+\),this\.initial_tabs=\{{\}},)"
    rf"(?P<tabs_fn>{_ID})\(this\.root,this\.initial_tabs\),this\.postprocess\(this\.root\)"
)

# Recognize core-*.js already pre-patched with plain-tree build by modules/ui.py (_patch_gradio_core_js)
_RE_CORE_BUILD_TREE_ALREADY_PLAIN = re.compile(
    rf";let (?P<rt>{_ID})=this\.create_node\(\{{id:{_ID}\.id,children:\[\]\}},new Map,!0\);"
    rf"for\(let {_ID} of {_ID}\){_ID}\.props\.visible!=0&&this\.components_to_register\.add\({_ID}\.id\);"
    rf"(?:this\.client={_ID},)?"
    rf"this\.prepare\(\);let {_ID}={_ID}\.reduce\(\({_ID},{_ID}\)=>\({_ID}\.set\({_ID}\.id,{_ID}\),{_ID}\),new Map\);"
    rf"(?P=rt)\.children=this\.{_PRIV}\.children\.map\([^;]+?\),"
    rf"this\.component_ids={_ID}\.map\([^)]+\),this\.initial_tabs=\{{\}},"
    rf"{_ID}\((?P=rt),this\.initial_tabs\),this\.postprocess\((?P=rt)\)"
)

_RE_CORE_POSTPROCESS = re.compile(
    rf"postprocess\((?P<arg>{_ID})\)\{{this\.root=this\.traverse\((?P=arg),\["
    rf"(?P<prefix>[^\[\]]*?),"
    rf"(?P<narg>{_ID})=>this\.find_attached_events\((?P=narg),this\.(?P<deps>{_PRIV})\),"
    rf"(?P<suffix>[^\[\]]*?)"
    rf"\]\)\}}"
)

_RE_CORE_RERENDER = re.compile(
    rf"(?P<head>rerender\([^)]+\)\{{[^}}]*?,(?P<node>{_ID})=)"
    rf"(?P<find_fn>{_ID})\(this\.root,(?P<subroot>{_ID})\.id\);"
    rf"(?P<guard>if\(!(?P=node)\)throw Error\([`'\"]Rerender failed: root node not found in current tree[`'\"]\);)"
    rf"(?P=node)\.children=(?P=subroot)\.children,(?P<extra>_zCache\.delete\(this\.root\),)?"
)


def match_gradio_perf_asset(path: str) -> str | None:
    """Return ``'Blocks'`` or ``'core'`` if *path* targets a patchable Gradio JS bundle."""
    if not path:
        return None
    m = ASSET_PATH_RE.search(path)
    return m.group("kind") if m else None


def patch_blocks_js(text: str) -> tuple[str, bool]:
    """Skip redundant ``O.reload()`` + ``R.reload()`` on initial mount when ``reload_count === 0``.

    Keeps ``v()`` evaluated unconditionally inside the Svelte 5 ``$effect`` so
    ``reload_count`` remains tracked as a reactive dependency if it ever increments.
    """
    rc_matches = list(_RE_BLOCKS_RELOAD_COUNT.finditer(text))
    if len(rc_matches) != 1:
        return text, False

    rc = rc_matches[0].group("rc")
    props = rc_matches[0].group("props")

    effect_re = re.compile(
        rf"(?P<eff>{_ID})\(\(\)=>\{{(?P<rc>{re.escape(rc)})\(\),"
        rf"(?P<unt>{_ID})\(\(\)=>\{{(?P<app>{_ID})\.reload\({re.escape(props)}\.components,"
    )
    eff_matches = list(effect_re.finditer(text))
    if len(eff_matches) != 1:
        return text, False

    m = eff_matches[0]
    replacement = (
        f"{m.group('eff')}(()=>{{if({m.group('rc')}()>0)"
        f"{m.group('unt')}(()=>{{{m.group('app')}.reload({props}.components,"
    )
    patched = text[: m.start()] + replacement + text[m.end() :]
    return patched, True


def patch_core_js(text: str) -> tuple[str, bool]:
    """Apply atomic O(N)/plain-tree speedups to Gradio's ``Core`` (``AppTree``) class.

    All four sub-transforms (plain JS tree construction, O(N + D) attached_events map,
    O(1) proxied node lookup map ``_find``, and scoped ``q()`` hydration inside
    ``update_state``) are validated strictly; if any pattern fails to match its exact
    expected multiplicity, the original source is returned untouched.
    """
    out = text

    # 1. Inject _nm/_find and reset _nm inside set root(e)
    root_matches = list(_RE_CORE_ROOT_ACCESSORS.finditer(out))
    if len(root_matches) != 1:
        return text, False
    rm = root_matches[0]
    root_repl = (
        "_nm=null;"
        "_find(e){if(!this._nm){let t=this.root;if(!t)return null;"
        "let n=new Map,r=i=>{if(!i)return;n.has(i.id)||n.set(i.id,i);"
        "if(i.children)for(let a of i.children)r(a)};r(t),this._nm=n}"
        "return this._nm.get(e)??null}"
        f"get root(){{return {rm.group('get_fn')}(this.{rm.group('sig')})}}"
        f"set root({rm.group('arg')}){{this._nm=null,{rm.group('set_fn')}(this.{rm.group('sig')},{rm.group('arg')},!0)}}"
    )
    out = out[: rm.start()] + root_repl + out[rm.end() :]

    # 2a. Build tree in plain JS (_rt) in constructor and reload before assigning this.root once
    #     (also accept core-*.js already pre-patched with plain-tree build by modules/ui.py)
    build_matches = list(_RE_CORE_BUILD_TREE.finditer(out))
    if len(build_matches) == 2:
        for bm in reversed(build_matches):
            build_repl = (
                f";let _rt=this.create_node({{id:{bm.group('layout')}.id,children:[]}},new Map,!0);"
                f"{bm.group('mid')}"
                f"_rt.children={bm.group('children_expr')},"
                f"{bm.group('meta')}"
                f"{bm.group('tabs_fn')}(_rt,this.initial_tabs),this.postprocess(_rt)"
            )
            out = out[: bm.start()] + build_repl + out[bm.end() :]
    elif len(list(_RE_CORE_BUILD_TREE_ALREADY_PLAIN.finditer(out))) != 2:
        return text, False

    # 2b. O(N + D) Map pre-pass for attached_events inside postprocess
    pp_matches = list(_RE_CORE_POSTPROCESS.finditer(out))
    if len(pp_matches) != 1:
        return text, False
    pm = pp_matches[0]
    pp_arg = pm.group("arg")
    pp_narg = pm.group("narg")
    pp_deps = pm.group("deps")
    pp_repl = (
        f"postprocess({pp_arg}){{"
        f"let _em=new Map;for(let _d of this.{pp_deps}){{"
        f"let _ts=_d.targets;if(!_ts||!_ts.length)continue;"
        f"if(_ts.length===1){{let[_id,_ev]=_ts[0];if(_ev){{let _a=_em.get(_id);_a?_a.push(_ev):_em.set(_id,[_ev])}}}}"
        f"else{{let _s=new Set;for(let[_id,_ev]of _ts){{if(_s.has(_id))continue;_s.add(_id);if(_ev){{let _a=_em.get(_id);_a?_a.push(_ev):_em.set(_id,[_ev])}}}}}}"
        f"}}"
        f"this.root=this.traverse({pp_arg},["
        f"{pm.group('prefix')},"
        f"{pp_narg}=>{{let _ev=_em.get({pp_narg}.id);return {pp_narg}.props.shared_props.attached_events=_ev?_ev.slice():[],{pp_narg}}},"
        f"{pm.group('suffix')}"
        f"])}}"
    )
    out = out[: pm.start()] + pp_repl + out[pm.end() :]

    # 2c (i). rerender: use this._find(subroot.id) and invalidate this._nm after replacing children
    rr_matches = list(_RE_CORE_RERENDER.finditer(out))
    if len(rr_matches) != 1:
        return text, False
    rrm = rr_matches[0]
    find_fn = rrm.group("find_fn")
    extra_inval = rrm.group("extra") or ""
    rr_repl = (
        f"{rrm.group('head')}this._find({rrm.group('subroot')}.id);"
        f"{rrm.group('guard')}"
        f"{rrm.group('node')}.children={rrm.group('subroot')}.children,{extra_inval}this._nm=null,"
    )
    out = out[: rrm.start()] + rr_repl + out[rrm.end() :]

    # 2c (ii) + 2d. update_state: use this._find, scope q() to target node, skip when staying invisible
    update_state_re = re.compile(
        rf"async update_state\((?P<id>{_ID}),(?P<val>{_ID}),(?P<vis>{_ID})=!0\)\{{"
        rf"let (?P<r>{_ID})={re.escape(find_fn)}\(this\.root,(?P=id)\),(?P<loaded>{_ID})=!1;"
        rf"if\((?P=vis)&&!(?P=r)\?\.component\)\{{"
        rf"await (?P<tick>{_ID})\(\);"
        rf"let (?P<n2>{_ID})={re.escape(find_fn)}\(this\.root,(?P=id)\);"
        rf"(?P=n2)&&[`'\"]visible[`'\"]in (?P=val)&&\((?P=n2)\.props\.shared_props\.visible=(?P=val)\.visible\),"
        rf"(?P<hyd>{_ID})\(this\.root,this\.(?P<cfg>{_PRIV})\.api_url\),"
        rf"await (?P=tick)\(\),(?P=r)={re.escape(find_fn)}\(this\.root,(?P=id)\),(?P=loaded)=!0\}}"
    )
    us_matches = list(update_state_re.finditer(out))
    if len(us_matches) != 1:
        return text, False
    um = us_matches[0]
    u_id = um.group("id")
    u_val = um.group("val")
    u_vis = um.group("vis")
    u_r = um.group("r")
    u_loaded = um.group("loaded")
    u_tick = um.group("tick")
    u_hyd = um.group("hyd")
    u_cfg = um.group("cfg")
    us_repl = (
        f"async update_state({u_id},{u_val},{u_vis}=!0){{"
        f"let {u_r}=this._find({u_id}),{u_loaded}=!1,"
        f'_nv={u_r}&&("visible"in {u_val}?!!{u_val}.visible:!!{u_r}.props.shared_props.visible);'
        f"if({u_vis}&&{u_r}&&!{u_r}.component&&_nv){{"
        f"await {u_tick}();"
        f"let _u=this._find({u_id});"
        f'_u&&("visible"in {u_val}&&(_u.props.shared_props.visible={u_val}.visible),'
        f"{u_hyd}(_u,this.{u_cfg}.api_url));"
        f"await {u_tick}();{u_r}=this._find({u_id});{u_loaded}=!0}}"
        f"else if({u_vis}&&(!{u_r}||!{u_r}.component)){u_loaded}=!0;"
    )
    out = out[: um.start()] + us_repl + out[um.end() :]

    # 2c (iii). get_state: use this._find
    get_state_re = re.compile(
        rf"(?P<head>async get_state\((?P<id>{_ID})\)\{{let {_ID}=this\.{_PRIV}\.get\((?P=id)\),{_ID}=)"
        rf"{re.escape(find_fn)}\(this\.root,(?P=id)\);"
    )
    gs_matches = list(get_state_re.finditer(out))
    if len(gs_matches) != 1:
        return text, False
    gm = gs_matches[0]
    out = out[: gm.start()] + f"{gm.group('head')}this._find({gm.group('id')});" + out[gm.end() :]

    # 2c (iv). render_previously_invisible_children: use this._find and sync live
    # component state (#m) before pushing tree props (#p) so user edits typed before
    # the requestAnimationFrame flush are not overwritten with stale initial values.
    sync_live_re = re.compile(
        rf"async\s*(?P<sync>{_PRIV})\((?P<p1>{_ID}),(?P<p2>{_ID})\)\{{"
        rf"let (?P<fn>{_ID})=this\.{_PRIV}\.get\((?P=p1)\);"
        rf"if\(!(?P=fn)\)return;let (?P<st>{_ID})=await (?P=fn)\(\);"
        rf"if\(!(?P=st)\)return;"
    )
    sl_matches = list(sync_live_re.finditer(out))
    if len(sl_matches) != 1:
        return text, False
    sync_method = sl_matches[0].group("sync")

    render_invis_re = re.compile(
        rf"(?P<head>async render_previously_invisible_children\((?P<id>{_ID})\)\{{let {_ID}=)"
        rf"{re.escape(find_fn)}\(this\.root,(?P=id)\);"
        rf"(?P<mid>.*?for\(let (?P<item>{_ID}) of (?P<list>{_ID})\))"
        rf"(?P<push>this\.{_PRIV}\((?P=item)\))"
        rf"(?P<tail>\}}\}})",
        re.DOTALL,
    )
    ri_matches = list(render_invis_re.finditer(out))
    if len(ri_matches) != 1:
        return text, False
    rim = ri_matches[0]
    ri_item = rim.group("item")
    ri_push = rim.group("push")
    ri_repl = (
        f"{rim.group('head')}this._find({rim.group('id')});"
        f"{rim.group('mid')}{{await this.{sync_method}({ri_item}.id,{ri_item});{ri_push}}}"
        f"{rim.group('tail')}"
    )
    out = out[: rim.start()] + ri_repl + out[rim.end() :]

    # Sanity verification: no remaining recursive find_fn(this.root, ...) calls
    if f"{find_fn}(this.root," in out:
        return text, False

    return out, True


def patch_dropdown_js(text: str) -> tuple[str, bool]:
    """Guard stale filtered_indices in Gradio 6 DropdownOptions when choices shrink."""
    if "filtered_indices" not in text or "aria-label" not in text:
        return text, False
    pattern = re.compile(
        rf"(?P<before_each>{_ID}\({_ID},\d+,\(\)=>)"
        rf"(?P<props>{_ID})\.filtered_indices"
        rf"(?P<mid1>,{_ID},\({_ID},(?P<item>{_ID}),{_ID}\)=>\{{.{{0,500}}?"
        rf"[`'\"]aria-label[`'\"],)"
        rf"(?P=props)\.choices\[(?P<get>{_ID})\((?P=item)\)\]\[0\]"
        rf"(?P<mid2>.{{0,300}}?\$\{{)"
        rf"(?P=props)\.choices\[(?P=get)\((?P=item)\)\]\[0\]"
        rf"(?P<after>\?\?[`'\"][`'\"]\}})",
        re.DOTALL,
    )
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        return text, False
    m = matches[0]
    props = m.group("props")
    item = m.group("item")
    get_fn = m.group("get")
    repl = (
        f"{m.group('before_each')}"
        f"{props}.filtered_indices.filter(_i=>_i<{props}.choices.length)"
        f"{m.group('mid1')}"
        f"{props}.choices[{get_fn}({item})]?.[0]??\"\""
        f"{m.group('mid2')}"
        f"{props}.choices[{get_fn}({item})]?.[0]"
        f"{m.group('after')}"
    )
    out = text[: m.start()] + repl + text[m.end() :]
    return out, True


def patch_gradio_asset(kind: str, raw_bytes: bytes) -> tuple[bytes, bool]:
    """Patch a Gradio frontend JS asset payload if its structure matches."""
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return raw_bytes, False

    if kind == "Blocks":
        patched_text, patched = patch_blocks_js(text)
    elif kind == "core":
        patched_text, patched = patch_core_js(text)
    elif kind == "Index":
        patched_text, patched = patch_dropdown_js(text)
    else:
        return raw_bytes, False

    if not patched:
        return raw_bytes, False
    return patched_text.encode("utf-8"), True


def make_patched_etag(
    orig_etag: str | None,
    patched_bytes: bytes,
    suffix: str = PATCH_ETAG_SUFFIX,
) -> str:
    """Derive a distinct ETag for patched asset bytes."""
    if orig_etag:
        tag = orig_etag.strip()
        if tag.startswith('W/"') and tag.endswith('"') and len(tag) >= 4:
            return f'{tag[:-1]}{suffix}"'
        if tag.startswith('"') and tag.endswith('"') and len(tag) >= 2:
            return f'{tag[:-1]}{suffix}"'
        if tag:
            return f'"{tag}{suffix}"'
    digest = hashlib.sha256(patched_bytes).hexdigest()[:16]
    return f'"{digest}{suffix}"'


def etag_matches_if_none_match(if_none_match: str | None, etag: str) -> bool:
    """Return True if *if_none_match* matches *etag* per RFC 9110 weak comparison."""
    if not if_none_match or not etag:
        return False

    def _strip_weak(val: str) -> str:
        s = val.strip()
        if s.startswith("W/") or s.startswith("w/"):
            s = s[2:].strip()
        return s

    target = _strip_weak(etag)
    for part in if_none_match.split(","):
        cand = part.strip()
        if not cand:
            continue
        if cand == "*" or _strip_weak(cand) == target:
            return True
    return False
