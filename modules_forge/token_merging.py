from modules_forge.comfy_recipes.tomesd import bipartite_soft_matching_random2d


def patch_model(unet, ratio, *, stride, max_downsample, no_rand):
    if stride <= 1:
        return unet

    def merge_queries(q, k, v, extra_options):
        original = extra_options.get("original_shape", ())
        grid = extra_options.get("activations_shape", ())
        if len(original) != 4 or len(grid) != 4 or q.ndim != 3:
            return q, k, v

        height, width = grid[-2:]
        tokens = q.shape[1]
        remove = int(tokens * ratio)
        if height * width != tokens or min(height, width) < stride or remove <= 0:
            return q, k, v

        # UNet downsamples by powers of two. Derive the scale from the actual
        # spatial dimensions, since a token-count ratio loses odd-size rounding.
        original_height, original_width = original[-2:]
        for scale in (1, 2, 4):
            if scale > max_downsample:
                return q, k, v
            if (height, width) == ((original_height + scale - 1) // scale, (original_width + scale - 1) // scale):
                break
        else:
            return q, k, v

        merge, unmerge = bipartite_soft_matching_random2d(q, width, height, stride, stride, remove, no_rand)
        q = merge(q)
        # BasicTransformerBlock passes the same local options to both hooks.
        extra_options["_reforge_tome_unmerge"] = unmerge
        return q, k, v

    def restore_queries(output, extra_options):
        unmerge = extra_options.pop("_reforge_tome_unmerge", None)
        return output if unmerge is None else unmerge(output)

    patched = unet.clone()
    patched.set_model_attn1_patch(merge_queries)
    patched.set_model_attn1_output_patch(restore_queries)
    return patched
