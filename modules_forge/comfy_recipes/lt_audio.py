# Recipes from ComfyUI comfy_extras/nodes_lt_audio.py at 026ed501 (LTXVEmptyLatentAudio, lines 93-166). Each recipe
# is the node method named above it without the node layer: it takes the audio VAE of the node and returns the latent
# dict. tools/comfy_contract.json keeps the hash of every upstream body.
import torch

import comfy.model_management


# LTXVEmptyLatentAudio.execute
def ltxv_empty_latent_audio(
    frames_number: int,
    frame_rate: float,
    batch_size: int,
    audio_vae,
):
    """Generate empty audio latents matching the reference pipeline structure."""

    assert audio_vae is not None, "Audio VAE model is required"

    z_channels = audio_vae.latent_channels
    audio_freq = audio_vae.first_stage_model.latent_frequency_bins

    num_audio_latents = audio_vae.first_stage_model.num_of_latents_from_frames(frames_number, frame_rate)

    audio_latents = torch.zeros(
        (batch_size, z_channels, num_audio_latents, audio_freq),
        device=comfy.model_management.intermediate_device(),
    )

    return {
        "samples": audio_latents,
        "type": "audio",
    }
