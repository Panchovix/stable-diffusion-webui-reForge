import contextlib


@contextlib.contextmanager
def scoped_torch_hijack(hijack):
    from comfy.k_diffusion import sampling as comfy_sampling
    from k_diff.k_diffusion import sampling as k_diff_sampling
    from modules_forge import samplers_extra

    modules = (k_diff_sampling, comfy_sampling, samplers_extra)
    originals = [module.torch for module in modules]
    for module in modules:
        module.torch = hijack
    try:
        yield
    finally:
        for module, original in zip(modules, originals):
            module.torch = original
