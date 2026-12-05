# Recipes from ComfyUI comfy_extras/nodes_audio.py at 026ed501 (EmptyLatentAudio, lines 31-35, ConditioningStableAudio,
# lines 58-62, and vae_decode_audio, lines 99-113, the body of VAEDecodeAudio, copied as they are) and nodes.py at
# 026ed501 (ConditioningZeroOut.zero_out, lines 285-303). The decode takes the audio VAE and the latent and returns the
# dict of the node, the waveform [B, C, T] and the sample rate of the VAE. The empty latent takes the seconds and the
# batch size and returns the latent dict of the node, the conditioning one takes and returns the positive and the
# negative. zero_out returns the conditioning with its tensors zeroed, the negative of the audio families that declare
# it. tools/comfy_contract.json keeps the hash of every upstream body. conditioning_stable_audio is reForge's, not a
# copy, and the contract keeps it as a local function with the hash of its source and the copy it calls: it gives
# seconds_start its node default.
import torch

import comfy.model_management
import node_helpers


# EmptyLatentAudio.execute
def empty_latent_audio(seconds, batch_size):
    length = round((seconds * 44100 / 2048) / 2) * 2
    latent = torch.zeros([batch_size, 64, length], device=comfy.model_management.intermediate_device())
    return {"samples": latent, "type": "audio", "downscale_ratio_temporal": 2048}


# ConditioningStableAudio.execute
def conditioning_stable_audio_node(positive, negative, seconds_start, seconds_total):
    positive = node_helpers.conditioning_set_values(positive, {"seconds_start": seconds_start, "seconds_total": seconds_total})
    negative = node_helpers.conditioning_set_values(negative, {"seconds_start": seconds_start, "seconds_total": seconds_total})
    return positive, negative


# reForge's, not a copy: ConditioningStableAudio with seconds_start at its node default
def conditioning_stable_audio(positive, negative, seconds_total, seconds_start=0.0):
    return conditioning_stable_audio_node(positive, negative, seconds_start, seconds_total)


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


# ConditioningZeroOut.zero_out
def zero_out(conditioning):
    c = []
    for t in conditioning:
        d = t[1].copy()
        pooled_output = d.get("pooled_output", None)
        if pooled_output is not None:
            d["pooled_output"] = torch.zeros_like(pooled_output)
        conditioning_lyrics = d.get("conditioning_lyrics", None)
        if conditioning_lyrics is not None:
            d["conditioning_lyrics"] = torch.zeros_like(conditioning_lyrics)
        conditioning_scale = d.get("conditioning_scale", None)
        if conditioning_scale is not None:
            d["conditioning_scale"] = torch.zeros_like(conditioning_scale)
        direct_context = d.get("direct_context", None)
        if direct_context is not None:
            d["direct_context"] = torch.zeros_like(direct_context)
        n = [torch.zeros_like(t[0]), d]
        c.append(n)
    return c
