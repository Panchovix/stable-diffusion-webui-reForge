"""Check the launcher reference offline with only the Python standard library."""

import json
import os
import re
import runpy
import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def registry():
    """Use a clean interpreter so local flags and third-party extensions cannot affect CI."""
    import argparse

    sys.argv = ["launch.py"]
    os.environ.pop("COMMANDLINE_ARGS", None)
    sys.path.insert(0, str(ROOT))
    from modules import cmd_args, paths_internal

    # Current built-in preloads only need directory constants. Importing the full
    # modules.paths would pull in torch before the environment is installed.
    sys.modules["modules.paths"] = paths_internal
    for path in sorted((ROOT / "extensions-builtin").glob("*/preload.py")):
        preload = runpy.run_path(str(path)).get("preload")
        if preload is not None:
            preload(cmd_args.parser)

    return {
        name: action.help != argparse.SUPPRESS
        for action in cmd_args.parser._actions
        for name in action.option_strings
        if name.startswith("--") and name != "--help"
    }


def table_options(markdown):
    """Collect option names from the first cell of real reference rows, including aliases."""
    sections = {True: Counter(), False: Counter()}
    public = True
    fence = None
    for line in markdown.splitlines():
        if fence:
            if line.strip() == fence:
                fence = None
            continue
        if line.startswith(("```", "~~~")):
            fence = line[:3]
        elif line.startswith("## "):
            public = line not in ("## Legacy flags", "## Internal diagnostics")
        elif line.startswith("| `--"):
            cells = line.split("|")
            if len(cells) >= 4 and cells[2].strip():
                sections[public].update(re.findall(r"`(--[^\s`]+)`", cells[1]))
    return sections


class LaunchOptionsTests(unittest.TestCase):
    def test_reference_matches_launcher(self):
        flags = json.loads(subprocess.check_output(
            [sys.executable, "-I", "-S", "-B", __file__, "--registry"], cwd=ROOT, text=True,
        ))
        docs = (ROOT / "docs/launch_options.md").read_text(encoding="utf-8")
        sections = table_options(docs)
        for public, rows in sections.items():
            expected = {flag for flag, visible in flags.items() if visible == public}
            with self.subTest(section="public" if public else "hidden"):
                self.assertEqual(sorted(name for name, n in rows.items() if n > 1), [], "Duplicate option rows")
                self.assertEqual(set(rows) - expected, set(), "Removed, misspelled or misclassified options")
                if public:
                    self.assertEqual(expected - set(rows), set(), "Missing public options in docs/launch_options.md")

    def test_examples_and_mentions_are_not_documentation(self):
        entries = table_options(
            "## Startup\nUse `--example`.\n"
            "| `--first`, `--alias` | See `--example`. |\n"
            "| `--empty` | |\n"
            "```text\n| `--example` | Example only. |\n```\n"
            "## Legacy flags\n| `--ignored` | Ignored. |\n"
        )
        self.assertEqual(entries[True], {"--first": 1, "--alias": 1})
        self.assertEqual(entries[False], {"--ignored": 1})


if __name__ == "__main__":
    if sys.argv[1:] == ["--registry"]:
        print(json.dumps(registry()))
    else:
        unittest.main()
