import argparse
import fnmatch
import json
import re
import sys
import urllib.request

OUTSIDE = "(outside the layout)"
# block names that only changed between Gradio 3 and 4, mapped to the Gradio 4 name
TYPE_ALIASES = {"box": "group"}

PATH_RE = re.compile(r"(?<![\w.:/])/(?:run|var|tmp|home|root|usr|opt|mnt|media|srv|data)(?:/[\w.@+~%=-]+)+/?")
WIN_PATH_RE = re.compile(r"\b[A-Za-z]:\\[^\s\"'<>]*")
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[ T_-]\d{2}[-:.]?\d{2}(?:[-:.]?\d{2}(?:[.,]\d+)?)?)?\b")
DESCRIBE_RE = re.compile(r"-\d+-g[0-9a-f]{7,40}\b")
HASH_RE = re.compile(r"\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{8,}\b")


def scrub(value):
    if isinstance(value, str):
        value = PATH_RE.sub("<path>", value)
        value = WIN_PATH_RE.sub("<path>", value)
        value = DATE_RE.sub("<date>", value)
        value = DESCRIBE_RE.sub("-<n>-g<hash>", value)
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


def describe(comp):
    props = comp.get("props") or {}
    kind = TYPE_ALIASES.get(comp.get("type"), comp.get("type"))
    return {
        "type": kind,
        "label": scrub(props.get("label")),
        "value": scrub(props.get("value")),
        "choices": norm_choices(props.get("choices")),
        "visible": props.get("visible"),
        "interactive": props.get("interactive"),
        "elem_classes": props.get("elem_classes"),
    }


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

    def walk_children(node, tabs, accs, anchor, rel):
        counts = {}
        for child in node.get("children") or []:
            ckind = comps.get(child["id"], {}).get("type", "?")
            ckind = TYPE_ALIASES.get(ckind, ckind)
            i = counts.get(ckind, 0)
            counts[ckind] = i + 1
            step = f"{ckind}[{i}]"
            walk(child, tabs, accs, anchor, f"{rel}/{step}" if rel else step)

    layout = config.get("layout") or {}
    walk_children(layout, [], [], "", "")

    loose = {}
    for cid in sorted(comps):
        if cid in names or cid == layout.get("id"):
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
        after = dep.get("trigger_after")
        if after is not None and after < len(ev_labels):
            # a .then() names the event it follows, not a component
            label = f"{ev_labels[after]} > then"
        else:
            label = ", ".join(f"{names.get(i, f'#{i}')}.{trig}" for i, trig in targets) or f"(no target).{dep.get('trigger')}"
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
            "show_progress": dep.get("show_progress"),
        }

    return {
        "meta": {"gradio": config.get("version"), "components": len(comps), "dependencies": len(config.get("dependencies", []))},
        "components": buckets,
        "events": events,
    }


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


def diff(path_a, path_b, declared_path):
    with open(path_a, encoding="utf-8") as f:
        a = flatten(json.load(f))
    with open(path_b, encoding="utf-8") as f:
        b = flatten(json.load(f))
    patterns = []
    if declared_path:
        with open(declared_path, encoding="utf-8") as f:
            patterns = [line.strip() for line in f if line.strip() and not line.lstrip().startswith("#")]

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
    parser.add_argument("--out", help="write the inventory here instead of stdout")
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--diff", nargs=2, metavar=("A", "B"), help="compare two inventories, exit 1 if they differ")
    parser.add_argument("--declared", "--declarados", dest="declared", help="file with fnmatch patterns of expected differences, one per line")
    args = parser.parse_args()

    if args.diff:
        return diff(args.diff[0], args.diff[1], args.declared)
    if not args.url:
        parser.error("--url or --diff is required")

    text = json.dumps(inventory(fetch(args.url, args.timeout)), ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
