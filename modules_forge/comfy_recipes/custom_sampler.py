# Recipes from ComfyUI comfy_extras/nodes_custom_sampler.py at 026ed501 (ManualSigmas, lines 1125-1144). The recipe is
# the node method without the node layer: it takes the sigmas as the text of the node and returns the tensor.
# tools/comfy_contract.json keeps the hash of every upstream body.
import re

import torch


# ManualSigmas.execute
def manual_sigmas(sigmas):
    sigmas = re.findall(r"[-+]?(?:\d*\.*\d+)", sigmas)
    sigmas = [float(i) for i in sigmas]
    sigmas = torch.FloatTensor(sigmas)
    return sigmas
