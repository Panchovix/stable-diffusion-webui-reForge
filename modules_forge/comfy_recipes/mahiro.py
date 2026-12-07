# Recipe from ComfyUI comfy_extras/nodes_mahiro.py at 026ed501. It is the node method named above it without the node
# layer: it takes the unet and returns the patched clone. tools/comfy_contract.json keeps the hash of the upstream body.
import torch
import torch.nn.functional as F


# Mahiro.execute
def mahiro(unet):
    m = unet.clone()

    def mahiro_normd(args):
        scale: float = args["cond_scale"]
        cond_p: torch.Tensor = args["cond_denoised"]
        uncond_p: torch.Tensor = args["uncond_denoised"]
        # naive leap
        leap = cond_p * scale
        # sim with uncond leap
        u_leap = uncond_p * scale
        cfg = args["denoised"]
        merge = (leap + cfg) / 2
        normu = torch.sqrt(u_leap.abs()) * u_leap.sign()
        normm = torch.sqrt(merge.abs()) * merge.sign()
        sim = F.cosine_similarity(normu, normm).mean()
        simsc = 2 * (sim + 1)
        wm = (simsc * cfg + (4 - simsc) * leap) / 4
        return wm

    m.set_model_sampler_post_cfg_function(mahiro_normd)
    return m
