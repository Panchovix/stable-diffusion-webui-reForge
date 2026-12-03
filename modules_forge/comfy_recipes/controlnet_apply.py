# Recipe from ComfyUI nodes.py at 026ed501 (ControlNetApplyAdvanced, lines 941-989). The recipe is the node method
# without the node layer: it hangs a copy of the control on every cond of the positive and the negative and returns
# both. tools/comfy_contract.json keeps the hash of the upstream body.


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
