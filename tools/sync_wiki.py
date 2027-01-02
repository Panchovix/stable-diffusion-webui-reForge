"""Render docs/ into a separate local GitHub Wiki checkout. No Git or network access.

Run python3 tools/sync_wiki.py --wiki-dir PATH and commit the generated pages
together with .docs-sync.json in the wiki. Edit docs/ or tools/wiki_templates/
in the main repository. The initial import only adopts byte-identical pages.
To reconcile a conflict, preserve the wiki edits in the source or template,
then restore the last generated version of that page and rerun the command.
New Markdown guides get their own Wiki page. Add prominent ones to the Wiki
sidebar by hand. Renames and deletions need manual review in the Wiki repo.
"""

import argparse
import hashlib
import json
import os
import posixpath
import re
import stat
import tempfile
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = Path(__file__).with_name("wiki_templates")
PROJECT = "Panchovix/stable-diffusion-webui-reForge"
REPO = f"https://github.com/{PROJECT}"
WIKI = f"{REPO}/wiki"
RAW = f"https://raw.githubusercontent.com/{PROJECT}/main"
STATE = ".docs-sync.json"
GUIDES = {
    "advanced_install.md": "Installation",
    "backend_sync.md": "Backend-sync",
    "examples/README.md": "Examples",
    "extensions_contract.md": "Extension-development",
    "gradio6_extensions.md": "Extensions",
    "launch_options.md": "Launch-options",
    "model_families.md": "Model-families",
    "multigpu.md": "MultiGPU",
    "sdnq.md": "SDNQ",
    "supported_models.md": "Supported-models",
}
MANUAL = {"Home", "_Sidebar", "_Footer", "Backend", "Branches"}
# Only adopt the reviewed manual page from Wiki commit 93395a8. Any later
# hand edit must be reconciled first. The manifest takes over after this sync.
MANUAL_LAUNCH_SHA256 = "ddea60c9f5b71be8f3fb564ac557fc0443c5c1aeb5d0c044b6a3486a1cc9fe6f"
FAMILIES = {
    "Image": {"MOSS-Image", "Anima", "MiniMax H3 Image", "Krea2", "Flux2", "Ideogram 4.6"},
    "Video": {"MiniMax H3", "LTX 2.5", "Wan 2.2 14B", "Wan Fun Control", "Wan Fun Camera",
              "Wan 2.2 S2V", "HuMo", "Wan Animate and Animate 2", "SCAIL and SCAIL 2"},
    "Audio": {"Stable Audio Open and Stable Audio 3", "ACE-Step 1.0", "ACE-Step 1.5",
              "ACE Music v1 Flash", "MiniMax Music 3", "YuE2"},
}
SECTIONS = {
    "Schedule type": "Schedulers",
    "Reference images for Klein and Anima": "Reference images",
    "UI": "Controls and API",
    "More img2img references": "Editing with img2img",
    "Video container": "Video and audio",
    "torch.compile": "Compilation and attention",
}


def template(name):
    path = TEMPLATES / f"{name}.md"
    if TEMPLATES.is_symlink() or path.is_symlink():
        raise ValueError(f"Unsafe Wiki template: {path}")
    return path.read_text(encoding="utf-8").replace("@wiki", WIKI).replace("@repo", REPO)


def split_at(text, heading):
    """Split at a unique structural marker. Fail before writing if a guide was reorganized."""
    parts = re.split(rf"^{re.escape(heading)}[ \t]*$", text, flags=re.M)
    if len(parts) != 2:
        raise ValueError(f"Expected exactly one {heading!r}. Check the source and Wiki template.")
    return parts[0].strip(), parts[1].strip()


def families(text):
    intro, rows = split_at(text, "| Family | Files by role | Variants | What works | Recipes | Known limits |")
    body = intro.replace("the file the family names in the table", "the file listed for that family below")
    for label, title in SECTIONS.items():
        bullet = f"- **{label}.**"
        body = body.replace(bullet, f"\n## {title}\n\n{bullet}", 1)

    table, _, rest = rows.partition("\n\n")
    separator, *entries = table.splitlines()
    if not re.fullmatch(r"\|(?:\s*:?-+:?\s*\|){6}", separator) or not entries:
        raise ValueError("Malformed family table in model_families.md")
    labels = ("Files", "Variants", "Supported workflows", "Recipes", "Limits")
    cards = {}
    for row in entries:
        fields = [cell.strip().replace(r"\|", "|") for cell in re.split(r"(?<!\\)\|", row.strip().strip("|"))]
        name = fields[0]
        if len(fields) != 6 or not name or name in cards:
            raise ValueError(f"Malformed or duplicate model family: {row!r}")
        cards[name] = "\n".join(f"* **{key}** · {value}" for key, value in zip(labels, fields[1:], strict=True))

    # The Wiki has an extra verified family until it appears in the source table.
    cards.setdefault("Ideogram 4.6", template("Ideogram").strip())
    sections = [body]
    groups = {**FAMILIES, "Other": cards.keys() - set().union(*FAMILIES.values())}
    for kind, names in groups.items():
        group = [f"### {name}\n\n{details}" for name, details in cards.items() if name in names]
        if group:
            sections.extend([f"## {kind} models", *group])
    return "\n\n".join([*sections, rest]).strip()


def layout(name, text):
    """Adapt the source sections while retaining the Wiki's own quick starts and navigation."""
    if name == "Installation":
        text = text.removeprefix("What the launcher (`modules/launch_utils.py`) installs and how to change it. For the basic install, see the README.")
        text = text.replace("`main` / `dev` since 12-07-26", "`main` / `dev` on the ComfyUI backend")
    elif name == "MultiGPU":
        guide, results = split_at(text, "## Verified Benchmarks")
        yield "MultiGPU-benchmarks", results
        text = guide.removesuffix("---")
    elif name == "Model-families":
        text = families(text)
    elif name == "Supported-models":
        text = text.replace("the families in the README table", f"the families in the [README summary]({REPO}#model-families)")
        text = text.replace("`comfy_upstream.txt`", f"[`comfy_upstream.txt`]({REPO}/blob/main/comfy_upstream.txt)", 1)
    elif name == "Extensions":
        heading = "## What changed for extensions in Gradio 6"
        text = text.removeprefix(heading).strip()
        changes, ports = split_at(text, "## Ported extensions for reForge & Gradio 6")
        ports = ports.replace("## Built-in extensions (verified on Gradio 6)", "## Built-in features")
        ports = ports.replace(
            "MOSS-Image layout prompts with Dynamic Prompts and marks on the first Qwen-Image 2.1 reference.",
            "MOSS-Image layouts with Dynamic Prompts, marks on the first Qwen-Image 2.1 reference, and timeline editing in the standalone MAGI-2 tab.",
        )
        text = f"{ports}\n\n{heading}\n\n{changes}"
    elif name == "Extension-development":
        text, history = split_at(text, "## Verified extensions")
        text = text.replace("`[[tensor, extras]]`", "<code>&#91;&#91;tensor, extras&#93;&#93;</code>")
        yield "Extension-verification", "## Verified extensions\n\n" + history
    yield name, text.strip()


def page_name(source):
    if source in GUIDES:
        return GUIDES[source]
    path = PurePosixPath(source).with_suffix("")
    if path.name.casefold() == "readme" and path.parent.parts:
        path = path.parent
    name = re.sub(r"[\W_]+", "-", path.as_posix()).strip("-")
    if not name:
        raise ValueError(f"Cannot derive a Wiki page name from {source!r}")
    return name[0].upper() + name[1:]


# Leave fenced examples and inline code unchanged. Support inline URLs, optional
# titles and reference definitions, including angle-bracketed paths with spaces.
LINKS = re.compile(
    r"(?P<code>^```[^\n]*\n.*?^```[ \t]*$|^~~~[^\n]*\n.*?^~~~[ \t]*$|`+[^`\n]+`+)"
    r"|(?P<start>!?\[[^\]\n]*\]\(|^ {0,3}\[[^\]\n]+\]:[ \t]+)"
    r"(?P<url><[^>\n]+>|(?:[^\s()]+|\([^()\n]*\))+)",
    re.M | re.S,
)


def rewrite_links(text, root, source, name, pages):
    def replace(match):
        if match["code"]:
            return match[0]
        link = match["url"].strip("<>")
        uri = urlsplit(link)
        if uri.scheme or uri.netloc or link.startswith("/"):
            return match[0]
        folder = posixpath.dirname("docs/" + source)
        relative = posixpath.normpath(posixpath.join(folder, unquote(uri.path))) if uri.path else "docs/" + source
        file = root / relative
        if not file.resolve().is_relative_to(root) or not file.exists():
            raise ValueError(f"Missing or out-of-tree link in {source}: {link}")
        fragment = uri.fragment
        if relative == "README.md":
            url = REPO
        elif relative.startswith("docs/") and relative[5:] in pages:
            doc = relative[5:]
            target, anchors = pages[doc]
            target, fragment = anchors.get(unquote(fragment), (target, fragment))
            if not uri.path and target == name and fragment == uri.fragment:
                return match[0]
            url = f"{WIKI}/{quote(target)}"
        elif match["start"].startswith("!") or file.suffix.lower() in {".webp", ".png", ".jpg", ".jpeg", ".gif", ".svg"}:
            url = f"{RAW}/{quote(relative)}"
        else:
            kind = "tree" if file.is_dir() else "blob"
            url = f"{REPO}/{kind}/main/{quote(relative)}"
        label = match["start"].replace("[docs/gradio6_extensions.md]", "[Gradio 6 compatibility]")
        label = label.replace("[supported_models.md]", "[supported models]").replace("[model_families.md]", "[model families]")
        return label + url + ("?" + uri.query if uri.query else "") + ("#" + fragment if fragment else "")

    return LINKS.sub(replace, text)


def render(root=ROOT):
    """Yield (filename, source, bytes) for each Wiki page derived from Markdown."""
    root = root.resolve()
    docs = root / "docs"
    if docs.is_symlink() or not docs.is_dir():
        raise ValueError(f"Expected a local docs directory: {docs}")
    sources = {}
    for path in docs.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Symlinks are not supported in docs: {path}")
        if path.is_file() and path.suffix.lower() == ".md":
            sources[path.relative_to(docs).as_posix()] = path
    missing = GUIDES.keys() - sources.keys()
    if missing:
        raise ValueError(f"Missing source guides: {sorted(missing)}")
    pages = {}
    output = {}
    names = {n.casefold() for n in MANUAL}
    for source, path in sorted(sources.items()):
        name = page_name(source)
        text = path.read_text(encoding="utf-8").strip()
        if source in GUIDES:
            text = re.sub(r"\A# [^\n]*(?:\n|$)", "", text).strip()
        # Keep source introductions ahead of the quick starts on rearranged pages.
        # Changes above the first section must reach the Wiki too.
        intro = ""
        first_section = {
            "MultiGPU": "## Requirements & Hardware",
            "Model-families": "- **Files by role.**",
            "Extensions": "## What changed for extensions in Gradio 6",
        }.get(name)
        if first_section:
            intro, section, rest = text.partition(first_section)
            if not section:
                raise ValueError(f"Missing {first_section!r} in {source}")
            intro = intro.strip().removesuffix("---").strip()
            text = section + rest
        anchors = {}
        pages[source] = name, anchors
        for slug, body in layout(name, text):
            if slug.casefold() in names:
                raise ValueError(f"Duplicate or reserved Wiki page {slug!r} for {source}")
            names.add(slug.casefold())
            if (TEMPLATES / f"{slug}.md").exists() and slug != "Ideogram":
                wrapper = template(slug)
                if wrapper.count("<!-- content -->") != 1:
                    raise ValueError(f"Expected a single content marker in template {slug}")
                body = wrapper.replace("<!-- content -->", body)
            if intro and slug == name:
                body = f"{intro}\n\n{body}"
            if not body.strip():
                raise ValueError(f"Empty Wiki page {slug} from {source}")
            if slug != name:
                for heading in re.findall(r"^#{1,6} (.+)$", body, re.M):
                    anchor = re.sub(r"[^\w -]", "", heading.lower()).replace(" ", "-")
                    anchors[anchor] = (slug, anchor)
            output[slug] = (source, body)
        if name == "MultiGPU":
            anchors["verified-benchmarks"] = ("MultiGPU-benchmarks", "measurements")
        if name == "Extensions":
            anchors["ported-extensions-for-reforge--gradio-6"] = (name, "ported-extensions")
            anchors["built-in-extensions-verified-on-gradio-6"] = (name, "built-in-features")

    for slug, (source, body) in output.items():
        body = rewrite_links(body, root, source, slug, pages)
        lines = [line.rstrip() + ("<br>" if line.endswith("  ") else "") for line in body.strip().splitlines()]
        yield slug + ".md", source, ("\n".join(lines) + "\n").encode("utf-8")


def sync(wiki, root=ROOT):
    """Preflight all conflicts before writing. Ignore pages outside the manifest."""
    if not wiki.is_dir() or wiki.is_symlink() or wiki.resolve() != Path(os.path.abspath(wiki)):
        raise ValueError(f"Expected an existing Wiki directory without symlinks: {wiki}")
    manifest = wiki / STATE
    if manifest.is_symlink() or (manifest.exists() and not manifest.is_file()):
        raise ValueError(f"Unsafe Wiki manifest: {manifest}")
    previous = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    if not isinstance(previous, dict):
        raise ValueError("Invalid Wiki manifest")
    # Gollum resolves titles case-insensitively and treats spaces as hyphens.
    titles = {}
    for entry in wiki.iterdir():
        if entry.suffix.casefold() in {".md", ".markdown", ".asciidoc", ".mediawiki", ".org", ".textile", ".rdoc"}:
            titles.setdefault(entry.stem.replace(" ", "-").casefold(), set()).add(entry.name)
    pending = {}
    current = {}
    for filename, source, data in render(root):
        path = wiki / filename
        aliases = titles.get(path.stem.casefold(), set()) - {filename}
        if aliases:
            raise ValueError(f"Wiki title collision for {filename}: {sorted(aliases)}")
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Unsafe Wiki destination: {path}")
        digest = hashlib.sha256(data).hexdigest()
        current[filename] = {"source": source, "sha256": digest}
        if filename in previous:
            prior = previous[filename]
            if not isinstance(prior, dict) or prior.get("source") != source or not path.is_file():
                raise ValueError(f"Missing or reassigned Wiki page: {filename}")
            old = path.read_bytes()
            if hashlib.sha256(old).hexdigest() != prior.get("sha256"):
                raise ValueError(f"Manual edits in {filename}. Reconcile them with docs/{source} before syncing.")
        elif path.exists():
            old = path.read_bytes()
            initial = source in GUIDES and not manifest.exists() and old == data
            migrate_launch = (
                filename == "Launch-options.md" and source == "launch_options.md"
                and manifest.exists() and hashlib.sha256(old).hexdigest() == MANUAL_LAUNCH_SHA256
            )
            if not (initial or migrate_launch):
                raise ValueError(f"Cannot adopt existing Wiki page {filename}. Review its contents first.")
        else:
            old = None
        if data != old:
            pending[path] = data
    stale = previous.keys() - current.keys()
    if stale:
        raise ValueError(f"Sources removed for {sorted(stale)}. Resolve the Wiki pages and manifest manually.")
    metadata = (json.dumps(current, sort_keys=True, indent=2) + "\n").encode()
    if not manifest.exists() or manifest.read_bytes() != metadata:
        pending[manifest] = metadata
    for path, data in pending.items():
        with tempfile.NamedTemporaryFile(dir=wiki, delete=False) as temp:
            temp.write(data)
        os.chmod(temp.name, 0o644)
        os.replace(temp.name, path)
    return list(pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wiki-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        changed = sync(args.wiki_dir)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print("Updated " + ", ".join(p.name for p in changed) if changed else "Wiki is up to date.")


if __name__ == "__main__":
    main()
