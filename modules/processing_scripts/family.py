from modules import scripts
from modules_forge import family_controls


class ScriptFamily(scripts.ScriptBuiltinUI):
    section = "accordions"
    media_tabs = scripts.MEDIA_TABS
    create_group = False

    def title(self):
        return "Family"

    def ui(self, is_img2img):
        media = self.tabname in scripts.MEDIA_TABS
        self.family = family_controls.create(self.elem_id, family_controls.TAB_SECTIONS[self.tabname] if media else family_controls.SECTIONS, media_tab=media)
        self.infotext_fields = self.family.paste_fields
        return self.family.inputs

    def setup(self, p, *args):
        if self.tabname in scripts.MEDIA_TABS:
            # the family of the checkpoint p runs with, also when override_settings changes it
            family_controls.setup_values(p, family_controls.values(self.family, args), family_controls.effective(p.override_settings), controls=self.family)
        else:
            family_controls.setup(p, *args)
