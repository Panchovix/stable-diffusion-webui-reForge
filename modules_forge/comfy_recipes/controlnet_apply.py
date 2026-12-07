# Recipes from ComfyUI nodes.py at 026ed501 (ControlNetApplyAdvanced, lines 941-989) and comfy_extras/nodes_controlnet.py
# at 026ed501 (ControlNetInpaintingAliMamaApply, lines 38-75). Each recipe is the node method without the node layer: it
# hangs a copy of the control on every cond of the positive and the negative and returns both, the inpaint one with the
# masked image and the mask as extra_concat when the control takes a mask. tools/comfy_contract.json keeps the hash of
# every upstream body.
import comfy.utils


# ControlNetApplyAdvanced.apply_controlnet
def apply_controlnet(positive, negative, control_net, image, strength, start_percent, end_percent, vae=None, extra_concat=[]):
    if strength == 0:
        return (positive, negative)

    control_hint = image.movedim(-1,1)
    cnets = {}

    out = []
    for conditioning in [positive, negative]:
        c = []
        for t in conditioning:
            d = t[1].copy()

            prev_cnet = d.get('control', None)
            if prev_cnet in cnets:
                c_net = cnets[prev_cnet]
            else:
                c_net = control_net.copy().set_cond_hint(control_hint, strength, (start_percent, end_percent), vae=vae, extra_concat=extra_concat)
                c_net.set_previous_controlnet(prev_cnet)
                cnets[prev_cnet] = c_net

            d['control'] = c_net
            d['control_apply_to_uncond'] = False
            n = [t[0], d]
            c.append(n)
        out.append(c)
    return (out[0], out[1])


# nodes.ControlNetApplyAdvanced().apply_controlnet, which the inpaint node calls
apply_controlnet_advanced = apply_controlnet


# ControlNetInpaintingAliMamaApply.execute, with nodes.ControlNetApplyAdvanced().apply_controlnet as apply_controlnet_advanced
def apply_inpaint_controlnet(positive, negative, control_net, vae, image, mask, strength, start_percent, end_percent):
    extra_concat = []
    if control_net.concat_mask:
        mask = 1.0 - mask.reshape((-1, 1, mask.shape[-2], mask.shape[-1]))
        mask_apply = comfy.utils.common_upscale(mask, image.shape[2], image.shape[1], "bilinear", "center").round()
        image = image * mask_apply.movedim(1, -1).repeat(1, 1, 1, image.shape[3])
        extra_concat = [mask]

    result = apply_controlnet_advanced(positive, negative, control_net, image, strength, start_percent, end_percent, vae=vae, extra_concat=extra_concat)
    return (result[0], result[1])
