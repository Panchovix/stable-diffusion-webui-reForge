# Recipes from ComfyUI comfy_extras/nodes_yue2.py at 026ed501 (YuE2GenerateMusic.execute, lines 67-76, and
# EmptyYuE2LatentAudio.execute, lines 94-97). Each recipe is the node method named above it without the node layer: the
# encode returns the conditioning and the seconds of the music tokens the language model made, the empty latent the
# latent dict of the node. tools/comfy_contract.json keeps the hash of every upstream body. yue2_encode is reForge's, not
# a copy, and the contract keeps it as a local function with the hash of its source and the copy it calls: it gives the
# arguments the defaults of the node.
import torch

import comfy.model_management
from comfy.text_encoders.yue2 import FRAMES_PER_SECOND


# YuE2GenerateMusic.execute
def yue2_generate_music(clip, style, lyrics, seed, mode, max_duration, temperature, top_p, top_k, repetition_penalty, abc="", cfg_scale=None):
    if not abc.strip():
        mode = "off"
    if cfg_scale is None:
        cfg_scale = 1.01 if mode == "off" else 1.0
    tokens = clip.tokenize(style, lyrics=lyrics, cot=mode, seed=seed, abc=abc,
                           max_tokens=max(1, round(max_duration * FRAMES_PER_SECOND)),
                           temperature=temperature, top_p=top_p, top_k=top_k, repetition_penalty=repetition_penalty, cfg_scale=cfg_scale)
    conditioning = clip.encode_from_tokens_scheduled(tokens)
    return conditioning, conditioning[0][1]["yue2_frames"] / FRAMES_PER_SECOND


# EmptyYuE2LatentAudio.execute
def empty_yue2_latent_audio(seconds, batch_size):
    latent = torch.zeros((batch_size, 64, max(1, round(seconds * FRAMES_PER_SECOND))),
                         device=comfy.model_management.intermediate_device(), dtype=comfy.model_management.intermediate_dtype())
    return {"samples": latent, "type": "audio", "downscale_ratio_temporal": 1920}


# reForge's, not a copy: YuE2GenerateMusic with the prompt as the style and the duration as max_duration
def yue2_encode(clip, text, lyrics, seed, duration, mode="full", temperature=1.0, top_p=0.95, top_k=100, repetition_penalty=1.2, abc="", cfg_scale=None):
    return yue2_generate_music(clip, text, lyrics, seed, mode, duration, temperature, top_p, top_k, repetition_penalty, abc, cfg_scale)
