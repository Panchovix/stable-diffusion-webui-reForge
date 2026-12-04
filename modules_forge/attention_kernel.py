import functools

CHOICES = ["Automatic", "pytorch", "xformers", "flash", "sage", "sage3"]
GLOBAL_NAMES = {
    "attention_pytorch": "pytorch",
    "attention_xformers": "xformers",
    "attention_flash": "flash",
    "attention_sage": "sage",
    "attention_split": "split",
    "attention_sub_quad": "sub_quad",
    "attention_basic": "basic",
}


def option():
    from modules import shared
    return getattr(shared.opts, "attention_kernel", "Automatic")


@functools.cache
def unavailable_notice(name):
    from modules_forge import args_parser, bootstrap
    # the backend registers xformers only when it was launched with --xformers
    if name == "xformers" and not bootstrap.xformers_requested(args_parser.args):
        print("Attention kernel xformers needs --xformers on the command line, following the command line flags")
        return
    print(f"Attention kernel {name} is not available, following the command line flags")


def resolve(name, load_device):
    import comfy.ldm.modules.attention as comfy_attention
    if name == "pytorch":
        return comfy_attention.attention_pytorch
    if name in ("xformers", "flash"):
        # comfy registers them only when the package is installed (xformers also needs xformers enabled)
        return comfy_attention.get_attention_function(name, None)
    if name == "sage":
        from modules_forge import attention_sage
        if not attention_sage.available():
            return None
        attention_sage.register()
        return attention_sage.attention_sage_reforge
    if name == "sage3":
        from modules_forge import attention_sage3
        return attention_sage3.function(load_device)
    return None


def global_name():
    import comfy.ldm.modules.attention as comfy_attention
    name = getattr(comfy_attention.optimized_attention, "__name__", str(comfy_attention.optimized_attention))
    return GLOBAL_NAMES.get(name, name)


def infotext(sd_model):
    # the backend default stays out, so references recorded with it do not change
    name = getattr(sd_model, "attention_kernel", None)
    return None if name in (None, global_name()) else name
