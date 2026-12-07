from modules import scripts
from modules_forge import family_controls


class ScriptFamily(scripts.ScriptBuiltinUI):
    section = "accordions"
    create_group = False

    def title(self):
        return "Family"

    def ui(self, is_img2img):
        self.family = family_controls.create(self.elem_id)
        self.infotext_fields = self.family.paste_fields
        return self.family.inputs

    def setup(self, p, *args):
        family_controls.setup(p, *args)
