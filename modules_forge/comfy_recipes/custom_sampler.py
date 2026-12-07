# Recipes from ComfyUI comfy_extras/nodes_custom_sampler.py at 026ed501 (SamplerEulerAncestral, lines 494-512, and
# ManualSigmas, lines 1125-1144). Each recipe is the node method named above it without the node layer: the sampler one
# returns the sampler object, the sigmas one takes the sigmas as the text of the node and returns the tensor.
# tools/comfy_contract.json keeps the hash of every upstream body.
import re

import torch

import comfy.samplers


# SamplerEulerAncestral.execute
def sampler_euler_ancestral(eta, s_noise):
    sampler = comfy.samplers.ksampler("euler_ancestral", {"eta": eta, "s_noise": s_noise})
    return sampler


# ManualSigmas.execute
def manual_sigmas(sigmas):
    sigmas = re.findall(r"[-+]?(?:\d*\.*\d+)", sigmas)
    sigmas = [float(i) for i in sigmas]
    sigmas = torch.FloatTensor(sigmas)
    return sigmas
