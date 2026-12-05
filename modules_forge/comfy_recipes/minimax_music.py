# Recipes from ComfyUI comfy_extras/nodes_minimax_music.py at 026ed501 (MiniMaxMusic3TextEncode.execute, lines 34-41,
# and EmptyMiniMaxMusic3LatentAudio.execute, lines 60-67). Each recipe is the node method named above it without the
# node layer: the encode returns the conditioning and the seconds of the acoustic sequence the language model made, the
# empty latent the latent dict of the node. tools/comfy_contract.json keeps the hash of every upstream body.
# minimax_music_encode is reForge's, not a copy, and the contract keeps it as a local function with the hash of its
# source and the copy it calls: it gives cfg_scale and top_k the values of ComfyUI's MiniMax Music 3 blueprint.
import torch

import comfy.model_management
from comfy.ldm.minimax_music.ar import AUDIO_FRAMES_PER_SECOND, MAX_AUDIO_FRAMES
from comfy.ldm.minimax_music.dit import latent_length


# MiniMaxMusic3TextEncode.execute
def minimax_music3_text_encode(clip, caption, lyrics, seed, max_duration, cfg_scale, top_k):
    max_audio_frames = min(MAX_AUDIO_FRAMES, max(1, round(max_duration * AUDIO_FRAMES_PER_SECOND)))
    tokens = clip.tokenize(caption, lyrics=lyrics, seed=seed, max_audio_frames=max_audio_frames, cfg_scale=cfg_scale, top_k=top_k)
    conditioning = clip.encode_from_tokens_scheduled(tokens)
    for cond in conditioning:
        hidden = cond[0]
        cond[1]["conditioning_scale"] = torch.ones((hidden.shape[0], 1, 1), device=hidden.device, dtype=hidden.dtype)
    return conditioning, conditioning[0][0].shape[1] / AUDIO_FRAMES_PER_SECOND


# EmptyMiniMaxMusic3LatentAudio.execute
def empty_minimax_music3_latent_audio(seconds, batch_size):
    audio_frames = min(MAX_AUDIO_FRAMES, max(1, round(seconds * AUDIO_FRAMES_PER_SECOND)))
    latent = torch.zeros(
        (batch_size, 128, latent_length(audio_frames)),
        device=comfy.model_management.intermediate_device(),
        dtype=comfy.model_management.intermediate_dtype(),
    )
    return {"samples": latent, "type": "audio", "downscale_ratio_temporal": 512}


# reForge's, not a copy: MiniMaxMusic3TextEncode with the prompt as the caption and the duration as max_duration
def minimax_music_encode(clip, text, lyrics, seed, duration, cfg_scale=1.7, top_k=50):
    return minimax_music3_text_encode(clip, text, lyrics, seed, duration, cfg_scale, top_k)
