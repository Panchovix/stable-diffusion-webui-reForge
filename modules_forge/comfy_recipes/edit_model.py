# Recipes from ComfyUI comfy_extras/nodes_edit_model.py at 026ed501 (ReferenceLatent, lines 10-31). Each recipe is the
# node method named above it without the node layer: it takes the conditioning and returns the new one.
# tools/comfy_contract.json keeps the hash of every upstream body.
import node_helpers


# ReferenceLatent.execute
def reference_latent(conditioning, latent=None):
    if latent is not None:
        conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_latents": [latent["samples"]]}, append=True)
    return conditioning
