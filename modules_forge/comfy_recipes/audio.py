# Recipes from ComfyUI comfy_extras/nodes_audio.py at 026ed501 (vae_decode_audio, lines 99-113, the body of
# VAEDecodeAudio, copied as it is). The recipe takes the audio VAE and the latent and returns the dict of the node, the
# waveform [B, C, T] and the sample rate of the VAE.
# tools/comfy_contract.json keeps the hash of every upstream body.
import torch


# vae_decode_audio, which VAEDecodeAudio.execute returns
def vae_decode_audio(audio_vae, samples, tile=None, overlap=None):
    latent = samples["samples"]
    if latent.is_nested:
        latent = latent.unbind()[-1]

    if tile is not None:
        audio = audio_vae.decode_tiled(latent, tile_x=tile, tile_y=tile, overlap=overlap).movedim(-1, 1)
    else:
        audio = audio_vae.decode(latent).movedim(-1, 1)

    std = torch.std(audio, dim=[1, 2], keepdim=True) * 5.0
    std[std < 1.0] = 1.0
    audio /= std
    vae_sample_rate = getattr(audio_vae, "audio_sample_rate_output", getattr(audio_vae, "audio_sample_rate", 44100))
    return {"waveform": audio, "sample_rate": vae_sample_rate if "sample_rate" not in samples else samples["sample_rate"]}
