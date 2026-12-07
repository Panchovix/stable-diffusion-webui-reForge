# Recipes from ComfyUI comfy_extras/nodes_ace.py at 026ed501 (TextEncodeAceStepAudio.execute, lines 25-29,
# TextEncodeAceStepAudio15.execute, lines 58-61, EmptyAceStepLatentAudio.execute, lines 81-84, and
# EmptyAceStep15LatentAudio.execute, lines 104-107) and comfy_extras/nodes_latent.py at 026ed501
# (LatentApplyOperationCFG.execute, lines 361-379, and LatentOperationTonemapReinhard.execute, lines 431-448). Each
# recipe is the node method named above it without the node layer: the encodes return the conditioning, the empty
# latents the latent dict of the node, the tonemap the latent operation and LatentApplyOperationCFG the patched model.
# tools/comfy_contract.json keeps the hash of every upstream body. ace_encode, ace_tonemap and ace15_encode are
# reForge's, not copies, and the contract keeps them as local functions with the hash of their source and the copies
# they call: ace_encode gives lyrics_strength the node default, ace_tonemap chains the tonemap operation into
# LatentApplyOperationCFG over the whole schedule, as the official ACE-Step workflow of ComfyUI does, and ace15_encode
# takes the seed and the duration of the request and gives the other inputs the node defaults (the first option of a
# combo without one).
import torch

import comfy.model_management
import node_helpers


# TextEncodeAceStepAudio.execute
def text_encode_ace_step_audio(clip, tags, lyrics, lyrics_strength):
    tokens = clip.tokenize(tags, lyrics=lyrics)
    conditioning = clip.encode_from_tokens_scheduled(tokens)
    conditioning = node_helpers.conditioning_set_values(conditioning, {"lyrics_strength": lyrics_strength})
    return conditioning


# EmptyAceStepLatentAudio.execute
def empty_ace_step_latent_audio(seconds, batch_size):
    length = int(seconds * 44100 / 512 / 8)
    latent = torch.zeros([batch_size, 8, 16, length], device=comfy.model_management.intermediate_device(), dtype=comfy.model_management.intermediate_dtype())
    return {"samples": latent, "type": "audio"}


# TextEncodeAceStepAudio15.execute
def text_encode_ace_step_audio15(clip, tags, lyrics, seed, bpm, duration, timesignature, language, keyscale, generate_audio_codes, cfg_scale, temperature, top_p, top_k, min_p):
    tokens = clip.tokenize(tags, lyrics=lyrics, bpm=bpm, duration=duration, timesignature=int(timesignature), language=language, keyscale=keyscale, seed=seed, generate_audio_codes=generate_audio_codes, cfg_scale=cfg_scale, temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p)
    conditioning = clip.encode_from_tokens_scheduled(tokens)
    return conditioning


# EmptyAceStep15LatentAudio.execute
def empty_ace_step15_latent_audio(seconds, batch_size):
    length = round((seconds * 48000 / 1920))
    latent = torch.zeros([batch_size, 64, length], device=comfy.model_management.intermediate_device(), dtype=comfy.model_management.intermediate_dtype())
    return {"samples": latent, "type": "audio", "downscale_ratio_temporal": 1764}


# LatentApplyOperationCFG.execute
def latent_apply_operation_cfg(model, operation, start_percent=0.0, end_percent=1.0):
    m = model.clone()
    model_sampling = m.get_model_object("model_sampling")
    sigma_start = model_sampling.percent_to_sigma(start_percent)
    sigma_end = model_sampling.percent_to_sigma(end_percent)

    def pre_cfg_function(args):
        conds_out = args["conds_out"]
        sigma = args["sigma"][0].item()
        if sigma > sigma_start or sigma < sigma_end:
            return conds_out
        if len(conds_out) == 2:
            conds_out[0] = operation(latent=(conds_out[0] - conds_out[1])) + conds_out[1]
        else:
            conds_out[0] = operation(latent=conds_out[0])
        return conds_out

    m.set_model_sampler_pre_cfg_function(pre_cfg_function)
    return m


# LatentOperationTonemapReinhard.execute
def latent_operation_tonemap_reinhard(multiplier):
    def tonemap_reinhard(latent, **kwargs):
        latent_vector_magnitude = (torch.linalg.vector_norm(latent, dim=(1)) + 0.0000000001)[:,None]
        normalized_latent = latent / latent_vector_magnitude

        dims = list(range(1, latent_vector_magnitude.ndim))
        mean = torch.mean(latent_vector_magnitude, dim=dims, keepdim=True)
        std = torch.std(latent_vector_magnitude, dim=dims, keepdim=True)

        top = (std * 5 + mean) * multiplier

        #reinhard
        latent_vector_magnitude *= (1.0 / top)
        new_magnitude = latent_vector_magnitude / (latent_vector_magnitude + 1.0)
        new_magnitude *= top

        return normalized_latent * new_magnitude
    return tonemap_reinhard


# reForge's, not a copy: TextEncodeAceStepAudio with the node default of lyrics_strength
def ace_encode(clip, tags, lyrics, lyrics_strength=1.0):
    return text_encode_ace_step_audio(clip, tags, lyrics, lyrics_strength)


# reForge's, not a copy: LatentOperationTonemapReinhard into LatentApplyOperationCFG, from the first step to the last
def ace_tonemap(model, multiplier=1.0):
    return latent_apply_operation_cfg(model, latent_operation_tonemap_reinhard(multiplier))


# reForge's, not a copy: TextEncodeAceStepAudio15 with the prompt as tags, the seed and the duration of the request
def ace15_encode(clip, text, lyrics, seed, duration, bpm=120, timesignature='2', language='en', keyscale='C major', generate_audio_codes=True, cfg_scale=2.0,
                 temperature=0.85, top_p=0.9, top_k=0, min_p=0.0):
    return text_encode_ace_step_audio15(clip, text, lyrics, seed, bpm, duration, timesignature, language, keyscale, generate_audio_codes, cfg_scale, temperature, top_p, top_k, min_p)
