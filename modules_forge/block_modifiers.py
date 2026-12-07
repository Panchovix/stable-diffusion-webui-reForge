import functools

import torch

import comfy.patcher_extension
from comfy.ldm.modules.diffusionmodules.openaimodel import UNetModel

KEY = "block_modifiers"


def active(transformer_options):
    return bool(transformer_options.get("block_modifiers") or transformer_options.get("block_inner_modifiers"))


def register(patcher):
    if diffusion_model_wrapper not in patcher.get_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, KEY):
        patcher.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, KEY, diffusion_model_wrapper)


def cond_marks(transformer_options):
    cond_or_uncond = transformer_options["cond_or_uncond"]
    sigmas = transformer_options["sigmas"]
    size = int(sigmas.shape[0])
    cond_indices, uncond_indices = [], []
    for i, cx in enumerate(cond_or_uncond):
        (cond_indices if cx == 0 else uncond_indices).extend(range(i * size, (i + 1) * size))
    transformer_options["cond_mark"] = torch.Tensor([cx for cx in cond_or_uncond for _ in range(size)]).to(sigmas)
    transformer_options["cond_indices"] = cond_indices
    transformer_options["uncond_indices"] = uncond_indices


def call(modifiers, h, flag, transformer_options):
    for modifier in modifiers:
        h = modifier(h, flag, transformer_options)
    return h


def call_inner(modifiers, flag, index, block, transformer_options, layer, x):
    for modifier in modifiers:
        x = modifier(x, flag, layer, index, block, transformer_options)
    return x


def diffusion_model_wrapper(executor, *args, **kwargs):
    if not isinstance(executor.class_obj, UNetModel):
        return executor(*args, **kwargs)
    return unet_forward(executor, *args, **kwargs)


def unet_forward(executor, x, timesteps=None, context=None, y=None, control=None, transformer_options={}, **kwargs):
    if not active(transformer_options):
        return executor(x, timesteps, context, y, control, transformer_options, **kwargs)
    unet = executor.class_obj
    to = dict(transformer_options)
    if "cond_or_uncond" in to and "sigmas" in to:
        cond_marks(to)
    modifiers = to.get("block_modifiers", [])
    inner_modifiers = to.get("block_inner_modifiers", [])

    def before(layer, args):
        return (call(modifiers, args[0], "before", to),) + args[1:]

    def after(layer, args, output):
        return call(modifiers, output, "after", to)

    def last_before(layer, args):
        to["block"] = ("last", 0)
        return before(layer, args)

    def inner_before(index, block, layer, args):
        return (call_inner(inner_modifiers, "before", index, block, to, layer, args[0]),) + args[1:]

    def inner_after(index, block, layer, args, output):
        return call_inner(inner_modifiers, "after", index, block, to, layer, output)

    def input_after(h, transformer_options):
        return call(modifiers, h, "after", transformer_options)

    def middle_after(args):
        return dict(args, h=call(modifiers, args["h"], "after", args["transformer_options"]))

    if modifiers:
        patches = dict(to.get("patches", {}))
        patches["input_block_patch"] = [input_after] + list(patches.get("input_block_patch", []))
        patches["middle_block_after_patch"] = [middle_after] + list(patches.get("middle_block_after_patch", []))
        to["patches"] = patches
    handles = []
    try:
        for location, blocks in (("input", unet.input_blocks), ("middle", [unet.middle_block]), ("output", unet.output_blocks)):
            for block in blocks:
                if block is None:
                    continue
                for index, layer in enumerate(block):
                    if modifiers and index == 0:
                        handles.append(layer.register_forward_pre_hook(before))
                    if inner_modifiers:
                        handles.append(layer.register_forward_pre_hook(functools.partial(inner_before, index, block)))
                        handles.append(layer.register_forward_hook(functools.partial(inner_after, index, block)))
                    if modifiers and location == "output" and index == len(block) - 1:
                        handles.append(layer.register_forward_hook(after))
        if modifiers:
            handles.append(unet.out.register_forward_pre_hook(last_before))
            handles.append(unet.out.register_forward_hook(after))
        return executor(x, timesteps, context, y, control, to, **kwargs)
    finally:
        for handle in handles:
            handle.remove()
