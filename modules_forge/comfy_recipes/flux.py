# Recipes from ComfyUI comfy_extras/nodes_flux.py at 026ed501 (FluxKontextMultiReferenceLatentMethod, lines 154-182).
# Each recipe is the node method named above it without the node layer: it takes the conditioning and returns the new
# one. tools/comfy_contract.json keeps the hash of every upstream body.
import node_helpers


# FluxKontextMultiReferenceLatentMethod.execute
def flux_kontext_multi_reference_latent_method(conditioning, reference_latents_method):
    if "uxo" in reference_latents_method or "uso" in reference_latents_method:
        reference_latents_method = "uxo"
    c = node_helpers.conditioning_set_values(conditioning, {"reference_latents_method": reference_latents_method})
    return c
