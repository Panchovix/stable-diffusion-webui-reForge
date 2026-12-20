import os

from modules import ui_extra_networks, sd_hijack, shared
from modules.ui_extra_networks import quote_js


class ExtraNetworksPageTextualInversion(ui_extra_networks.ExtraNetworksPage):
    def __init__(self):
        super().__init__('Textual Inversion')
        self.allow_negative_prompt = True

    @property
    def cards_revision(self):
        from modules import sd_models
        return (sd_hijack.model_hijack.embedding_db.catalog_revision,
                sd_models.model_data.sd_model is not None, shared.opts.textual_inversion_show_all)

    def create_card_view_html(self, tabname, *, none_message):
        from modules import sd_models
        if not self.items and not none_message and sd_models.model_data.sd_model is None:
            none_message = (
                '<div class="nocards ti-awaiting-model" role="status">'
                'Generate an image or load a checkpoint to see compatible embeddings here.</div>'
            )
        return super().create_card_view_html(tabname, none_message=none_message)

    def refresh(self):
        sd_hijack.model_hijack.embedding_db.load_textual_inversion_embeddings(force_reload=True)

    def create_item(self, name, index=None, enable_filter=True):
        db = sd_hijack.model_hijack.embedding_db
        embedding = db.word_embeddings.get(name)
        if embedding is None and (shared.opts.textual_inversion_show_all or not enable_filter):
            embedding = db.skipped_embeddings.get(name)
        if embedding is None:
            return

        path, ext = os.path.splitext(embedding.filename)
        search_terms = [self.search_terms_from_path(embedding.filename)]
        if embedding.hash:
            search_terms.append(embedding.hash)
        return {
            "name": name,
            "filename": embedding.filename,
            "shorthash": embedding.shorthash,
            "preview": self.find_preview(path),
            "description": self.find_description(path),
            "search_terms": search_terms,
            "prompt": quote_js(embedding.name),
            "local_preview": f"{path}.preview.{shared.opts.samples_format}",
            "sort_keys": {'default': index, **self.get_sort_keys(embedding.filename)},
        }

    def list_items(self):
        # instantiate a list to protect against concurrent modification
        db = sd_hijack.model_hijack.embedding_db
        names = list(db.word_embeddings)
        if shared.opts.textual_inversion_show_all:
            names.extend(k for k in db.skipped_embeddings if k not in db.word_embeddings)
        for index, name in enumerate(names):
            item = self.create_item(name, index)
            if item is not None:
                yield item

    def allowed_directories_for_previews(self):
        return list(sd_hijack.model_hijack.embedding_db.embedding_dirs)
