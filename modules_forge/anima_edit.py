"""Anima Edit reference latents attached to a sampling patcher."""

import torch

from comfy.conds import CONDList
from comfy.ldm.anima.lllite import AnimaLLLitePatch
from comfy.patcher_extension import WrappersMP


_KEY = "reforge_anima_edit"
_COND_KEY = "anima_edit_reference_latents"


def _reference_frames(references, noise_shape):
    if not isinstance(references, (list, tuple)):
        raise ValueError("Anima Edit reference_latents must be an ordered list of VAE latents.")
    if not references:
        return 0
    if len(noise_shape) != 5:
        raise ValueError(f"Anima Edit needs a target latent with shape [B, C, T, H, W], got {tuple(noise_shape)}.")

    batch, channels, _, height, width = noise_shape
    frames = 0
    for index, reference in enumerate(references, 1):
        if (
            not isinstance(reference, torch.Tensor)
            or not reference.is_floating_point()
            or reference.ndim != 5
            or reference.shape[0] not in (1, batch)
            or reference.shape[1] != channels
            or reference.shape[2] < 1
            or reference.shape[-2:] != (height, width)
        ):
            shape = tuple(reference.shape) if isinstance(reference, torch.Tensor) else type(reference).__name__
            raise ValueError(
                f"Anima Edit reference {index} must be a floating-point latent with shape "
                f"[1 or {batch}, {channels}, T>=1, {height}, {width}], got {shape}."
            )
        frames += reference.shape[2]
    return frames


def _prepare_sampling(executor, model, noise_shape, conds, model_options=None, **kwargs):
    extra_frames = 0
    for branch in conds.values():
        for condition in branch:
            references = condition.get("reference_latents")
            if references is not None:
                extra_frames = max(extra_frames, _reference_frames(references, noise_shape))

    if not extra_frames:
        return executor(model, noise_shape, conds, model_options=model_options, **kwargs)

    options = (model_options or {}).get("transformer_options", {})
    post_input = options.get("patches", {}).get("post_input", ())
    if any(isinstance(patch, AnimaLLLitePatch) and patch.strength != 0 for patch in post_input):
        raise ValueError("Anima Edit references cannot be combined with Anima LLLite, which needs a single latent frame.")

    frames = noise_shape[2] + extra_frames

    # The prepare wrapper uses the shape for memory estimation. Sampling still uses the original noise.
    estimated_shape = [*noise_shape[:2], frames, *noise_shape[3:]]
    base, prepared, loaded_models = executor(model, estimated_shape, conds, model_options=model_options, **kwargs)
    normalized = {}
    processed = {}
    for name, branch in prepared.items():
        processed[name] = []
        for condition in branch:
            references = condition.get("reference_latents")
            if references:
                latents = []
                for reference in references:
                    key = id(reference)
                    if key not in normalized:
                        normalized[key] = base.process_latent_in(reference)
                    latents.append(normalized[key])

                # encode_model_conds merges extra_conds into this dictionary. Keep the original
                # method and text connector in place and copy the dictionary for this sample only.
                model_conds = {**condition["model_conds"], _COND_KEY: CONDList(latents)}
                condition = {**condition, "model_conds": model_conds}
            processed[name].append(condition)
    return base, processed, loaded_models


def _diffusion_forward(executor, x, *args, anima_edit_reference_latents=None, **kwargs):
    if not anima_edit_reference_latents:
        return executor(x, *args, **kwargs)

    for index, reference in enumerate(anima_edit_reference_latents, 1):
        if reference.shape[:2] != x.shape[:2] or reference.shape[-2:] != x.shape[-2:]:
            raise ValueError(
                f"Anima Edit reference {index} has shape {tuple(reference.shape)} and cannot be appended "
                f"to the current DiT input {tuple(x.shape)}. References must match batch, channels, height and width."
            )
    x_with_references = torch.cat([x, *anima_edit_reference_latents], dim=2)
    return executor(x_with_references, *args, **kwargs)[:, :, :x.shape[2]]


def patch(unet):
    """Return a patcher clone that reads raw VAE latents from conditioning metadata."""
    patched = unet.clone()
    # PREPARE_SAMPLING sizes the initial load. The per-step CFG batcher makes
    # a separate estimate from CONDList.size() for each candidate branch.
    fields = patched.get_model_object("memory_usage_factor_conds")
    if _COND_KEY not in fields:
        patched.add_object_patch("memory_usage_factor_conds", (*fields, _COND_KEY))
    if not patched.get_wrappers(WrappersMP.PREPARE_SAMPLING, _KEY):
        patched.add_wrapper_with_key(WrappersMP.PREPARE_SAMPLING, _KEY, _prepare_sampling)
        patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, _KEY, _diffusion_forward)
    return patched
