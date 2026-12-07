from modules_forge.comfy_recipes.tomesd import do_nothing, mps_gather_workaround, bipartite_soft_matching_random2d, get_functions, tome_patch_model


class TomePatcher:
    def patch(self, model, ratio):
        return tome_patch_model(model, ratio)
