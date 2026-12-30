"""Exercise the lazy UI callbacks without model loaders, devices or a Gradio server."""

from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import MagicMock, patch


class CardMetadataRefreshTest(unittest.TestCase):
    def test_shared_items_and_lazy_clients(self):
        modules, gr = MagicMock(), MagicMock()
        modules.shared.opts.ui_extra_networks_tab_reorder = ""
        modules.shared.opts.extra_networks_tree_view_style = "Dirs"
        modules.catalog_scan.publish_catalog_if_latest.side_effect = lambda scope, seq, fn: fn()
        with patch.dict(sys.modules, {
            "gradio": gr, "modules": modules, "modules.images": MagicMock(),
            "modules.extra_networks_description": MagicMock(),
            "modules.infotext_utils": MagicMock(), "fastapi.exceptions": MagicMock(), "PIL": MagicMock(),
        }):
            ui = runpy.run_path(str(Path(__file__).resolve().parents[1] / "modules/ui_extra_networks.py"))

        page = ui["ExtraNetworksPage"]("Checkpoints")
        page.list_items = MagicMock(side_effect=lambda: [{"name": "test", "filename": "test.ckpt"}])
        page.refresh = MagicMock(side_effect=AssertionError("Unexpected catalog scan"))
        page.create_dirs_view_html = MagicMock(return_value="folders")
        page.pane_content_dirs_tpl = "{items_html} {dirs_html}"
        page.pane_tpl = "{tabname}: {pane_content}"
        page.create_item_html = lambda tab, item, template: item["user_metadata"]["description"]
        other = MagicMock(name="Lora", metadata_revision=0, cards_revision=0)
        other.name = other.extra_networks_tabname = "lora"
        ui["extra_pages"].extend([page, other])

        def build_view(tab):
            ui["create_ui"](gr.Blocks(), [], tab, lazy=True)
            return gr.Button.return_value.click.call_args.kwargs["fn"]

        views = {tab: build_view(tab) for tab in ("txt2img", "img2img", "video", "audio")}

        read = modules.extra_networks.get_user_metadata
        read.return_value = {"description": "old"}
        states = {tab: callback(None)[0] for tab, callback in views.items()}
        before = page.create_dirs_view_html.call_count
        page.list_items.reset_mock()
        page.lister.reset.reset_mock()
        other.create_html.reset_mock()
        read.return_value = {"description": "new"}
        ui["refresh_card_metadata"]({"checkpoints"})
        self.assertEqual(page.items["test"]["user_metadata"], read.return_value)
        for tab, callback in views.items():
            state, cards, untouched = callback(states[tab])
            self.assertEqual(cards, f"{tab}: new folders")
            self.assertIs(untouched, gr.skip())
            self.assertIs(callback(state)[1], gr.skip())
            self.assertEqual(callback(None)[1], cards)
        page.list_items.assert_called_once()
        page.lister.reset.assert_called_once()
        self.assertEqual(page.create_dirs_view_html.call_count, before)
        other.create_html.assert_not_called()
        read.return_value = []
        ui["refresh_card_metadata"]({"checkpoints"})
        self.assertEqual(page.items["test"]["user_metadata"], {})
        read.return_value = {"description": "new"}
        ui["refresh_card_metadata"]({"checkpoints"})
        other.cards_revision += 1
        views["video"](state)
        other.create_html.assert_called_once_with("video")
        other.refresh.assert_not_called()
        ui["refresh_card_metadata"]({"lora"}, moved_loras=True)
        other.refresh.assert_called_once()
        other._dirs_html.clear.assert_called_once()
        other._load_items.assert_called_once()


if __name__ == "__main__":
    unittest.main()
