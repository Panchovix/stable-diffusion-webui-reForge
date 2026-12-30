import sys
import unittest
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.extra_networks_description import card_description, description_text, editor_fields, update_editor_fields


class DescriptionTests(unittest.TestCase):
    def test_existing_html_and_links(self):
        raw = (
            '<h1>Tips &amp; tricks</h1><p>First<br>Second&nbsp;line.</p>'
            '<ul>\n<li><p>One</p></li>\n<li><p>Two</p></li></ul>'
            '<ol><li>Three</li><li>Four</li></ol>'
            '<p><a href="https://example.org/?a=1&amp;b=2"><b>Guide</b></a> '
            '<a href="http://example.org">http://example.org</a></p>'
        )
        expected = (
            'Tips & tricks\n\nFirst\nSecond line.\n\n• One\n• Two\n1. Three\n2. Four'
            '\n\nGuide (https://example.org/?a=1&b=2) http://example.org'
        )
        self.assertEqual(editor_fields({"description": raw}), (expected, ""))
        self.assertEqual(card_description({"description": raw}, False), expected.replace("&", "&amp;"))

    def test_prompts_and_plain_text(self):
        prompt = "<lora:Foo bar:1> <embedding:xyz> 1<2 & 4>3"
        self.assertEqual(description_text(f"  {prompt}\n\n\n"), f"  {prompt}\n\n\n")
        self.assertEqual(description_text(f"<p>{prompt}</p>"), prompt)
        self.assertEqual(description_text("&lt;lora:foo:1&gt;"), "<lora:foo:1>")

    def test_imported_html_never_executes(self):
        item = {
            "description": (
                '[SDXL] <script>bad()</script><style>bad{}</style><img src="https://example.org/i">'
                '<a href="javascript:bad()">label</a> <lora:example:1> &lt;b&gt;'
            ),
            "user_metadata": {"extensions": {"sd_civitai_helper": {}}},
        }
        for allow_html in (False, True):
            self.assertEqual(card_description(item, allow_html), "[SDXL] label &lt;lora:example:1&gt; &lt;b&gt;")
        self.assertEqual(card_description({"description": "<b>Local</b>"}, True), "<b>Local</b>")

    def test_edit_only_changed_fields(self):
        metadata = {
            "description": "<p>Model</p>", "notes": "<p>Version</p>",
            "extensions": {"sd_civitai_helper": {}}, "activation text": "manual",
        }
        original = metadata.copy()
        self.assertEqual(editor_fields(metadata), ("Model", "Version"))
        update_editor_fields(metadata, "Model", "Version")
        self.assertEqual(metadata, original)
        update_editor_fields(metadata, "Model", "new notes")
        self.assertEqual(metadata, {**original, "notes": "new notes"})
        update_editor_fields(metadata, "", "new notes")
        self.assertEqual(metadata, {**original, "description": "", "notes": "new notes"})

    def test_manual_html_opt_in_does_not_change_imported_text(self):
        raw = '<p>Local</p>'
        manual = {"description": raw}
        self.assertEqual(editor_fields(manual, allow_html=True)[0], raw)
        update_editor_fields(manual, raw + "!", "", allow_html=True)
        self.assertEqual(manual["description"], raw + "!")
        imported = {"description": raw, "extensions": {"sd_civitai_helper": {}}}
        self.assertEqual(editor_fields(imported, allow_html=True)[0], "Local")

    def test_manual_notes_and_line_endings(self):
        metadata = {"description": "line 1\r\nline 2", "notes": "<b>manual</b>"}
        original = metadata.copy()
        self.assertEqual(editor_fields(metadata)[1], "<b>manual</b>")
        update_editor_fields(metadata, "line 1\nline 2", "<b>manual</b>")
        self.assertEqual(metadata, original)


if __name__ == "__main__":
    unittest.main()
