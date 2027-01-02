"""Offline tests. From the repository root: python3 -m unittest test.test_sync_wiki."""

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import sync_wiki as wiki


class WikiSyncTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temp) / "repo"
        self.docs = self.root / "docs"
        self.dest = Path(temp) / "wiki"
        self.dest.mkdir()
        shutil.copytree(wiki.ROOT / "docs", self.docs)
        (self.root / "README.md").write_text("# Test\n")

    def sync(self):
        return {p.name for p in wiki.sync(self.dest, self.root)}

    def page(self, name):
        return (self.dest / f"{name}.md").read_text(encoding="utf-8")

    def snapshot(self):
        return {p.name: p.read_bytes() for p in self.dest.iterdir() if p.is_file()}

    def test_existing_guides_and_first_adoption(self):
        for name in (*wiki.MANUAL, "Community-page"):
            (self.dest / f"{name}.md").write_text("Manual\n")
        manual = self.snapshot()
        generated = self.sync()
        manifest = self.dest / wiki.STATE
        entries = json.loads(manifest.read_text())
        self.assertEqual(generated, set(entries) | {wiki.STATE})
        self.assertEqual(set(wiki.GUIDES) - {item["source"] for item in entries.values()}, set())
        self.assertTrue(manual.items() <= self.snapshot().items())
        self.assertIn("## Quick start", self.page("MultiGPU"))
        self.assertIn("## Measurements", self.page("MultiGPU-benchmarks"))
        self.assertNotIn("## Verified extensions", self.page("Extension-development"))
        self.assertIn("## Verified extensions", self.page("Extension-verification"))
        self.assertIn("## Extension routes", self.page("Extension-development"))
        self.assertIn("## Install a port", self.page("Extensions"))
        self.assertIn("## First install", self.page("Installation"))
        self.assertIn("### Ideogram 4.6", self.page("Model-families"))
        self.assertIn(f"{wiki.RAW}/docs/examples/", self.page("Examples"))
        files = self.snapshot()
        manifest.unlink()
        # Only the original guides existed before adoption. Future docs become
        # new pages and must not be mistaken for pre-existing community pages.
        new_pages = {name for name, info in entries.items() if info["source"] not in wiki.GUIDES}
        for name in new_pages:
            (self.dest / name).unlink()
        self.assertEqual(self.sync(), {wiki.STATE} | new_pages)
        self.assertEqual(files, self.snapshot())
        self.assertFalse(self.sync())

    def test_migrate_only_the_reviewed_manual_launch_reference(self):
        self.sync()
        manifest = self.dest / wiki.STATE
        entries = json.loads(manifest.read_text())
        entries.pop("Launch-options.md")
        manifest.write_text(json.dumps(entries))
        page = self.dest / "Launch-options.md"
        old = b"Previously reviewed manual guide\n"
        with patch.object(wiki, "MANUAL_LAUNCH_SHA256", hashlib.sha256(old).hexdigest()):
            page.write_bytes(old + b"Edited after review\n")
            before = self.snapshot()
            with self.assertRaisesRegex(ValueError, "Cannot adopt existing Wiki page Launch-options"):
                self.sync()
            self.assertEqual(before, self.snapshot())

            page.write_bytes(old)
            self.assertEqual(self.sync(), {page.name, wiki.STATE})
            self.assertIn("`--ckpt-dir`", self.page("Launch-options"))
            self.assertIn("## Model directories", self.page("Launch-options"))
            self.assertFalse(self.sync())

            # Even the formerly accepted manual text now counts as a conflict.
            page.write_bytes(old)
            with self.assertRaisesRegex(ValueError, "Manual edits in Launch-options"):
                self.sync()

    def test_launch_guide_updates_and_links(self):
        self.sync()
        self.assertIn(f"{wiki.WIKI}/Launch-options#model-directories", self.page("Model-families"))
        self.assertIn(f"{wiki.WIKI}/Model-families", self.page("Launch-options"))
        with (self.docs / "launch_options.md").open("a", encoding="utf-8") as f:
            f.write("\nLaunch update.\n")
        self.assertEqual(self.sync(), {"Launch-options.md", wiki.STATE})
        self.assertIn("Launch update.", self.page("Launch-options"))

    def test_introductions_reach_their_primary_pages(self):
        self.sync()
        for source, name in wiki.GUIDES.items():
            path = self.docs / source
            title, body = path.read_text(encoding="utf-8").split("\n", 1)
            path.write_text(f"{title}\n\nFresh note for {name}.\n{body}", encoding="utf-8")
            self.assertEqual(self.sync(), {name + ".md", wiki.STATE})
            self.assertIn(f"Fresh note for {name}.", self.page(name))

    def test_source_change_updates_only_its_page(self):
        self.sync()
        with (self.docs / "extensions_contract.md").open("a", encoding="utf-8") as f:
            f.write("\nNew verification result.\n")
        self.assertEqual(self.sync(), {"Extension-verification.md", wiki.STATE})
        self.assertIn("New verification result.", self.page("Extension-verification"))
        self.assertFalse(self.sync())

    def test_family_rows_are_grouped_by_name_and_unknown_families_are_retained(self):
        path = self.docs / "model_families.md"
        text = path.read_text(encoding="utf-8")
        new_row = r"| Future | a \| b | all | tested | none | unknown |"
        text = text.replace("| MOSS-Image |", new_row + "\n| MOSS-Image |", 1)
        path.write_text(text, encoding="utf-8")
        self.sync()
        result = self.page("Model-families")
        self.assertIn("### MOSS-Image", result.split("## Video models")[0])
        self.assertIn("### Future\n\n* **Files** · a | b", result.split("## Other models")[1])

    def test_new_guide_assets_and_links_across_split_pages(self):
        folder = self.docs / "extra"
        folder.mkdir()
        (folder / "image (1).png").write_bytes(b"image")
        (folder / "README.md").write_text(
            '# New guide\n\n![Diagram](<image (1).png> "Example")\n'
            "[results](../multigpu.md#verified-benchmarks)\n"
            "[tests](../extensions_contract.md#verified-extensions)\n"
            "[local](#example)\n[repo](../../README.md)\n"
            "[more]: ../sdnq.md\n"
            "`[literal](missing.md)`\n\n```md\n[example](not-a-link.md)\n```\n",
            encoding="utf-8",
        )
        with (self.docs / "sdnq.md").open("a", encoding="utf-8") as f:
            f.write("\n[New](extra/README.md)\n")
        self.sync()
        result = self.page("Extra")
        self.assertIn(f'{wiki.RAW}/docs/extra/image%20%281%29.png "Example"', result)
        self.assertIn(f"{wiki.WIKI}/MultiGPU-benchmarks#measurements", result)
        self.assertIn(f"{wiki.WIKI}/Extension-verification#verified-extensions", result)
        self.assertIn("[local](#example)", result)
        self.assertIn(f"[repo]({wiki.REPO})", result)
        self.assertIn(f"[more]: {wiki.WIKI}/SDNQ", result)
        self.assertIn(f"[New]({wiki.WIKI}/Extra)", self.page("SDNQ"))
        self.assertIn("`[literal](missing.md)`", result)
        self.assertIn("[example](not-a-link.md)", result)

    def test_manual_edit_stops_all_writes(self):
        self.sync()
        (self.dest / "SDNQ.md").write_text("Manual changes\n")
        with (self.docs / "advanced_install.md").open("a") as f:
            f.write("\nNew instructions\n")
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "Manual edits in SDNQ"):
            self.sync()
        self.assertEqual(before, self.snapshot())

    def test_initial_divergence_and_new_page_collision(self):
        target = self.dest / "Examples.md"
        target.write_text("Manual changes\n")
        with self.assertRaisesRegex(ValueError, "Cannot adopt"):
            self.sync()
        self.assertEqual(self.snapshot(), {target.name: b"Manual changes\n"})
        target.unlink()
        self.sync()
        (self.dest / "Notes.md").write_text("User wiki\n")
        (self.docs / "notes.md").write_text("New documentation\n")
        with self.assertRaisesRegex(ValueError, "Cannot adopt"):
            self.sync()
        self.assertEqual(self.page("Notes"), "User wiki\n")

    def test_conflicting_titles_and_reserved_pages(self):
        (self.dest / "User guide.markdown").write_text("Manual page")
        (self.docs / "user_guide.md").write_text("Automated page")
        with self.assertRaisesRegex(ValueError, "title collision"):
            self.sync()
        (self.docs / "user_guide.md").rename(self.docs / "home.md")
        with self.assertRaisesRegex(ValueError, "reserved"):
            self.sync()

    def test_missing_asset_and_removed_source(self):
        path = self.docs / "notes.md"
        path.write_text("![Broken](missing.png)\n")
        with self.assertRaisesRegex(ValueError, "Missing or out-of-tree"):
            self.sync()
        self.assertFalse(self.snapshot())
        path.write_text("A new page\n")
        self.sync()
        before = self.snapshot()
        path.unlink()
        with self.assertRaisesRegex(ValueError, "Sources removed"):
            self.sync()
        self.assertEqual(before, self.snapshot())

    def test_symlinks_are_not_followed(self):
        victim = self.root / "README.md"
        for target in (self.dest / "SDNQ.md", self.dest / wiki.STATE, self.docs / "linked.md"):
            with self.subTest(target=target):
                target.symlink_to(victim)
                try:
                    with self.assertRaises(ValueError):
                        self.sync()
                    self.assertEqual(victim.read_text(), "# Test\n")
                    self.assertTrue(target.is_symlink())
                finally:
                    target.unlink()
        link = self.root / "unsafe"
        link.symlink_to(self.dest, target_is_directory=True)
        with self.assertRaises(ValueError):
            wiki.sync(link, self.root)
        self.assertFalse(self.snapshot())
        (self.dest / "nested").mkdir()
        with self.assertRaises(ValueError):
            wiki.sync(link / "nested", self.root)
        self.docs.rename(self.root / "outside")
        self.docs.symlink_to(self.root / "outside", target_is_directory=True)
        with self.assertRaises(ValueError):
            self.sync()


if __name__ == "__main__":
    unittest.main()
