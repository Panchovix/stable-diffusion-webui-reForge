# Recipes from ComfyUI comfy_extras/nodes_lt_upsampler.py at 026ed501 (LTXVLatentUpsampler, lines 7-65). The recipe is
# the node method without the node layer: it takes the latent dict, the latent upscale model and the video VAE and
# returns the latent dict. tools/comfy_contract.json keeps the hash of every upstream body.
import math

from comfy import model_management


# LTXVLatentUpsampler.execute
def ltxv_latent_upsampler(samples, upscale_model, vae):
    """
        Upsample the input latent using the provided model.

        Args:
            samples (dict): Input latent samples
            upscale_model (LatentUpsampler): Loaded upscale model
            vae: VAE model for normalization

        Returns:
            tuple: Tuple containing the upsampled latent
        """
    device = upscale_model.load_device
    model = upscale_model.model
    model_dtype = upscale_model.model_dtype()
    latents = samples["samples"]
    input_dtype = latents.dtype

    memory_required = math.prod(latents.shape) * 3000.0  # TODO: more accurate
    model_management.load_models_gpu([upscale_model], memory_required=memory_required)

    latents = latents.to(dtype=model_dtype, device=device)

    """Upsample latents without tiling."""
    latents = vae.first_stage_model.per_channel_statistics.un_normalize(latents)
    upsampled_latents = model(latents)

    upsampled_latents = vae.first_stage_model.per_channel_statistics.normalize(
        upsampled_latents
    )
    upsampled_latents = upsampled_latents.to(dtype=input_dtype, device=model_management.intermediate_device())
    return_dict = samples.copy()
    return_dict["samples"] = upsampled_latents
    return_dict.pop("noise_mask", None)
    return return_dict
