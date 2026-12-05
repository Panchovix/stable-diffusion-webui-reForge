"""Lists the Gradio components of a running server by tab and accordion, with the events that wire them, and compares two lists.

The same UI built by Gradio 3.41 and by Gradio 4.40 gives the same list, because the /config of each is normalized:

- block names that only changed between the two versions (box is group in Gradio 4), also in the gradio-<name> css
  class the webui adds to each block;
- form blocks are left out and their children count as children of the parent: Gradio wraps form components in them
  on its own, and Gradio 3 and 4 do it in different places;
- a state is only its type: Gradio 3 writes no value for it and Gradio 4 no visibility or css classes;
- an empty text is one value: Gradio 3 sends "" and Gradio 4 leaves out the value of a textbox, html or markdown
  that starts empty;
- props that only Gradio 4 has, at their default (a tab is interactive), and props that Gradio 4 dropped for a type
  (an html or markdown is never interactive);
- choices: a [label, value] pair whose label is the value is the value;
- event targets: Gradio 3 lists ids plus one trigger, Gradio 4 [id, trigger] pairs;
- event show_progress: Gradio 3 keeps a bool, Gradio 4 turns true into "full" and false into "hidden";
- event api_name: Gradio 4 names every event after its function, so in a comparison of a Gradio 3 list with a Gradio 4
  one an event without a name in Gradio 3 may have any name in Gradio 4; a name given in Gradio 3 has to stay;
- event targets that are not components: Gradio 3 gives a load event no target, Gradio 4 the Blocks it belongs to;
- paths, dates, commit hashes, git describe suffixes and the python, torch, xformers and gradio versions of the
  footer in labels and values.

A list can be built from a running server (--url) or from a saved /config (--config). --diff compares a list or a
saved /config with another one, or with the one just built.
"""

import argparse
import fnmatch
import json
import re
import sys
import urllib.request

OUTSIDE = "(outside the layout)"
# block names that only changed between Gradio 3 and 4, mapped to the Gradio 4 name
TYPE_ALIASES = {"box": "group"}
# blocks Gradio adds around form components by itself
TRANSPARENT = {"form"}
# types whose value is text, where Gradio 3 starts with "" and Gradio 4 with no value
TEXT_TYPES = {"textbox", "html", "markdown", "code"}
# props that only Gradio 4 writes, at their default value
GRADIO4_DEFAULTS = {"tabitem": {"interactive": True}}
# props that Gradio 4 does not take for a type
GRADIO3_ONLY = {"html": ("interactive",), "markdown": ("interactive",)}
SHOW_PROGRESS = {True: "full", False: "hidden"}
# version of the normalization above, written in the meta of each list
NORMALIZED = 2

PATH_RE = re.compile(r"(?<![\w.:/])/(?:run|var|tmp|home|root|usr|opt|mnt|media|srv|data)(?:/[\w.@+~%=-]+)+/?")
WIN_PATH_RE = re.compile(r"\b[A-Za-z]:\\[^\s\"'<>]*")
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[ T_-]\d{2}[-:.]?\d{2}(?:[-:.]?\d{2}(?:[.,]\d+)?)?)?\b")
DESCRIBE_RE = re.compile(r"-\d+-g[0-9a-f]{7,40}\b")
HASH_RE = re.compile(r"\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{8,}\b")
VERSION_RE = re.compile(r"\b(python|torch|xformers|gradio): (?:<span title=\"[^\"]*\">)?[^<\s&]+(?:</span>)?")


def scrub(value):
    if isinstance(value, str):
        value = PATH_RE.sub("<path>", value)
        value = WIN_PATH_RE.sub("<path>", value)
        value = DATE_RE.sub("<date>", value)
        value = DESCRIBE_RE.sub("-<n>-g<hash>", value)
        value = VERSION_RE.sub(r"\1: <version>", value)
        return HASH_RE.sub("<hash>", value)
    if isinstance(value, list | tuple):
        return [scrub(v) for v in value]
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    return value


def norm_choices(choices):
    # Gradio 4 always sends [label, value] pairs, Gradio 3 often a bare value: a pair whose label is the value is the value
    if not isinstance(choices, list):
        return choices
    out = []
    for c in choices:
        if isinstance(c, list | tuple) and len(c) == 2 and (c[0] == c[1] or c[0] == str(c[1])):
            c = c[1]
        out.append(list(c) if isinstance(c, tuple) else c)
    return scrub(out)


def fetch(url, timeout):
    with urllib.request.urlopen(url.rstrip("/") + "/config", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def norm_classes(classes):
    if not isinstance(classes, list):
        return classes
    return [f"gradio-{TYPE_ALIASES[c[7:]]}" if c.startswith("gradio-") and c[7:] in TYPE_ALIASES else c for c in classes]


def describe(comp):
    props = comp.get("props") or {}
    kind = TYPE_ALIASES.get(comp.get("type"), comp.get("type"))
    if kind == "state":
        return {"type": kind}
    desc = {
        "type": kind,
        "label": scrub(props.get("label")),
        "value": scrub(props.get("value")),
        "choices": norm_choices(props.get("choices")),
        "visible": props.get("visible"),
        "interactive": props.get("interactive"),
        "elem_classes": norm_classes(props.get("elem_classes")),
    }
    if kind in TEXT_TYPES and desc["value"] == "":
        desc["value"] = None
    for prop, default in GRADIO4_DEFAULTS.get(kind, {}).items():
        if desc.get(prop) == default:
            desc[prop] = None
    for prop in GRADIO3_ONLY.get(kind, ()):
        desc[prop] = None
    return desc


def inventory(config):
    comps = {c["id"]: c for c in config.get("components", [])}
    names, buckets, seen = {}, {}, {}

    def place(cid, tab, acc, key):
        bucket_keys = seen.setdefault(tab, {})
        n = bucket_keys.get(key, 0) + 1
        bucket_keys[key] = n
        if n > 1:
            key = f"{key}#{n}"
        buckets.setdefault(tab, {}).setdefault(acc, {})[key] = describe(comps[cid])
        names[cid] = f"{tab} :: {key}" if tab else key
        return key

    def walk(node, tabs, accs, anchor, rel):
        cid = node["id"]
        comp = comps.get(cid)
        if comp is None:
            return
        props = comp.get("props") or {}
        kind = TYPE_ALIASES.get(comp.get("type"), comp.get("type"))
        elem_id = props.get("elem_id")
        key = elem_id or "/".join(x for x in (anchor, rel) if x)
        key = place(cid, " > ".join(tabs), " > ".join(accs), key)
        if elem_id:
            anchor, rel = key, ""
        if kind == "tabitem":
            tabs, accs = tabs + [str(scrub(props.get("label")))], []
        elif kind == "accordion":
            accs = accs + [str(scrub(props.get("label")))]
        walk_children(node, tabs, accs, anchor, rel)

    def children(node):
        for child in node.get("children") or []:
            ctype = comps.get(child["id"], {}).get("type")
            if TYPE_ALIASES.get(ctype, ctype) in TRANSPARENT:
                skipped.add(child["id"])
                yield from children(child)
            else:
                yield child

    def walk_children(node, tabs, accs, anchor, rel):
        counts = {}
        for child in children(node):
            ckind = comps.get(child["id"], {}).get("type", "?")
            ckind = TYPE_ALIASES.get(ckind, ckind)
            i = counts.get(ckind, 0)
            counts[ckind] = i + 1
            step = f"{ckind}[{i}]"
            walk(child, tabs, accs, anchor, f"{rel}/{step}" if rel else step)

    skipped = set()
    layout = config.get("layout") or {}
    walk_children(layout, [], [], "", "")

    loose = {}
    for cid in sorted(comps):
        if cid in names or cid in skipped or cid == layout.get("id"):
            continue
        if comps[cid].get("type") in TRANSPARENT:
            continue
        comp = comps[cid]
        key = (comp.get("props") or {}).get("elem_id") or TYPE_ALIASES.get(comp.get("type"), comp.get("type"))
        loose[key] = loose.get(key, 0) + 1
        place(cid, OUTSIDE, "", f"{key}[{loose[key] - 1}]")

    events, ev_seen, ev_labels = {}, {}, []
    for dep in config.get("dependencies", []):
        # Gradio 3: "targets" is a list of ids plus one "trigger", Gradio 4: a list of [id, trigger] pairs
        targets = []
        for t in dep.get("targets") or []:
            if isinstance(t, list | tuple):
                targets.append((t[0], t[1]))
            else:
                targets.append((t, dep.get("trigger")))
        trigger = targets[0][1] if targets else dep.get("trigger")
        targets = [(i, trig) for i, trig in targets if i in comps]
        after = dep.get("trigger_after")
        if after is not None and after < len(ev_labels):
            # a .then() names the event it follows, not a component
            label = f"{ev_labels[after]} > then"
        else:
            label = ", ".join(f"{names.get(i, f'#{i}')}.{trig}" for i, trig in targets) or f"(no target).{trigger}"
        n = ev_seen.get(label, 0) + 1
        ev_seen[label] = n
        if n > 1:
            label = f"{label}#{n}"
        ev_labels.append(label)
        events[label] = {
            "inputs": [names.get(i, f"#{i}") for i in dep.get("inputs") or []],
            "outputs": [names.get(i, f"#{i}") for i in dep.get("outputs") or []],
            "backend_fn": dep.get("backend_fn"),
            "js": bool(dep.get("js")),
            "api_name": dep.get("api_name"),
            "show_progress": SHOW_PROGRESS.get(dep.get("show_progress"), dep.get("show_progress")),
        }

    return {
        "meta": {"gradio": config.get("version"), "components": len(comps), "dependencies": len(config.get("dependencies", [])), "normalized": NORMALIZED},
        "components": buckets,
        "events": events,
    }


def load(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    # a saved /config has a list of components and a layout, a list made by this tool a dict of tabs
    if isinstance(data.get("components"), list) and "layout" in data:
        return inventory(data)
    if (data.get("meta") or {}).get("normalized") != NORMALIZED:
        print(f"ui_inventory: {path} was made with another normalization, rebuild it from its /config with --config", file=sys.stderr)
    return data


def major(inv):
    version = str((inv.get("meta") or {}).get("gradio") or "")
    return version.split(".")[0]


def flatten(inv):
    flat = {}
    for tab, accs in inv.get("components", {}).items():
        for acc, items in accs.items():
            for key, desc in items.items():
                flat[("components", tab, acc, key)] = desc
    for label, desc in inv.get("events", {}).items():
        flat[("events", label)] = desc
    return flat


def short(value, limit=160):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return text if len(text) <= limit else text[:limit] + f"... ({len(text)} chars)"


def diff(path_a, path_b, declared_paths, inv_b=None):
    inv_a = load(path_a)
    if inv_b is None:
        inv_b = load(path_b)
    # Gradio 4 gives every event without an api_name the name of its function
    auto_api_names = major(inv_a) == "3" and major(inv_b) == "4"
    a, b = flatten(inv_a), flatten(inv_b)
    patterns = []
    for declared_path in declared_paths or []:
        with open(declared_path, encoding="utf-8") as f:
            patterns += [line.strip() for line in f if line.strip() and not line.lstrip().startswith("#")]

    lines = []
    for where in sorted(set(a) | set(b)):
        ident = " | ".join(where)
        if where not in b:
            lines.append((ident, f"- {ident}"))
        elif where not in a:
            lines.append((ident, f"+ {ident}"))
        else:
            for field in sorted(set(a[where]) | set(b[where])):
                va, vb = a[where].get(field), b[where].get(field)
                if field == "api_name" and va is None and auto_api_names:
                    continue
                if va != vb:
                    lines.append((f"{ident} | {field}", f"~ {ident} | {field}: {short(va)} -> {short(vb)}"))

    undeclared = 0
    for ident, text in lines:
        if any(fnmatch.fnmatchcase(ident, p) for p in patterns):
            print(f"  declared {text}")
        else:
            undeclared += 1
            print(text)
    print(f"ui_inventory: {len(lines)} differences, {undeclared} not declared, {len(a)} entries in {path_a}, {len(b)} in {path_b}")
    return 1 if undeclared else 0


def main():
    parser = argparse.ArgumentParser(description="Lists the Gradio components of a running server by tab and accordion, or compares two lists")
    parser.add_argument("--url", help="base URL of the running server, e.g. http://127.0.0.1:7860")
    parser.add_argument("--config", help="a saved /config of a server, in place of --url")
    parser.add_argument("--out", help="write the inventory here instead of stdout")
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--diff", nargs="+", metavar="A", help="compare two inventories or saved /config files (A B), or A with the one built from --url or --config; exit 1 if they differ")
    parser.add_argument("--declared", "--declarados", dest="declared", action="append", help="file with fnmatch patterns of expected differences, one per line; can be repeated")
    args = parser.parse_args()

    built = args.url or args.config
    if args.diff and (len(args.diff) > 2 or (len(args.diff) == 1) != bool(built)):
        parser.error("--diff takes A B, or A together with --url or --config")
    if args.diff and not built:
        return diff(args.diff[0], args.diff[1], args.declared)
    if not built:
        parser.error("--url, --config or --diff is required")

    if args.url:
        inv = inventory(fetch(args.url, args.timeout))
    else:
        with open(args.config, encoding="utf-8") as f:
            inv = inventory(json.load(f))
    text = json.dumps(inv, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    elif not args.diff:
        sys.stdout.write(text)
    if args.diff:
        return diff(args.diff[0], args.out or args.url or args.config, args.declared, inv_b=inv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
