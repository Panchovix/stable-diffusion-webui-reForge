# Recipes from ComfyUI comfy_extras/nodes_ace.py at 026ed501 (TextEncodeAceStepAudio.execute, lines 25-29,
# TextEncodeAceStepAudio15.execute, lines 58-61, EmptyAceStepLatentAudio.execute, lines 81-84, and
# EmptyAceStep15LatentAudio.execute, lines 104-107), comfy_extras/nodes_ace.py at 35415aed (flash_plan_text,
# flash_sampling, TextEncodeAceMusicFlash.execute and EmptyAceMusicFlashLatentAudio.execute) and
# comfy_extras/nodes_latent.py at 026ed501 (LatentApplyOperationCFG.execute, lines 361-379, and
# LatentOperationTonemapReinhard.execute, lines 431-448). Each recipe is the node method named above it without the
# node layer: the encodes return the conditioning (and seconds for ACE Music Flash), the empty latents the latent dict
# of the node, the tonemap the latent operation and LatentApplyOperationCFG the patched model.
# tools/comfy_contract.json keeps the hash of every upstream body. ace_encode, ace_tonemap, ace15_encode and
# ace_flash_encode are reForge's, not copies, and the contract keeps them as local functions with the hash of their
# source and the copies they call: ace_encode gives lyrics_strength the node default, ace_tonemap chains the tonemap
# operation into LatentApplyOperationCFG over the whole schedule, as the official ACE-Step workflow of ComfyUI does,
# ace15_encode takes the seed and the duration of the request and gives the other inputs the node defaults (the first
# option of a combo without one), and ace_flash_encode passes flat scalar inputs to TextEncodeAceMusicFlash.
import torch

import comfy.model_management
from comfy.text_encoders.ace_music_flash import FRAMES_PER_SECOND, SAMPLING_DEFAULTS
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


# flash_plan_text
def flash_plan_text(plan_mode, widgets):
    if plan_mode and plan_mode["plan_mode"] == "generate":
        widgets.update({key: value for key, value in plan_mode.items() if key != "plan_mode" and value is not None})
        return ""
    return (plan_mode or {}).get("plan") or ""


# flash_sampling
def flash_sampling(widgets, *stages):
    sampling = {}
    for stage in stages:
        defaults = SAMPLING_DEFAULTS[stage]
        overrides = {field: widgets[f"{stage}_{field}"] for field in defaults._fields if f"{stage}_{field}" in widgets}
        sampling[stage] = defaults._replace(**overrides)
    return sampling


# TextEncodeAceMusicFlash.execute
def text_encode_ace_music_flash(clip, caption, lyrics, duration, seed, use_abc=False, plan_mode=None, abc="", loop_depth=2, **widgets):
    plan = flash_plan_text(plan_mode, widgets)
    tokens = clip.tokenize(caption, lyrics=lyrics, duration=duration, seed=seed, plan=plan, use_abc=use_abc, abc=abc,
                           sampling=flash_sampling(widgets, "music", "plan", "abc"), loop_depth=loop_depth)
    conditioning = clip.encode_from_tokens_scheduled(tokens)
    return conditioning, conditioning[0][1]["audio_codes"].shape[-1] / FRAMES_PER_SECOND


# EmptyAceMusicFlashLatentAudio.execute
def empty_ace_music_flash_latent_audio(seconds, batch_size):
    latent = torch.zeros((batch_size, 128, max(1, round(seconds * FRAMES_PER_SECOND))),
                         device=comfy.model_management.intermediate_device(), dtype=comfy.model_management.intermediate_dtype())
    return {"samples": latent, "type": "audio", "downscale_ratio_temporal": 1920}


# reForge's, not a copy: TextEncodeAceMusicFlash with the prompt as caption, the seed and the duration of the request,
# and flat scalar inputs for plan, ABC score, loop depth and the stage language-model sampling parameters
def ace_flash_encode(
    clip, text, lyrics, seed, duration,
    use_abc=False, plan="", abc="", loop_depth=2,
    music_temperature=1.0, music_top_k=100, music_top_p=0.95, music_repetition_penalty=1.2, music_penalty_window=50,
    plan_temperature=1.0, plan_top_k=30, plan_top_p=0.9, plan_repetition_penalty=1.0, plan_penalty_window=0,
    abc_temperature=0.7, abc_top_k=30, abc_top_p=0.9, abc_repetition_penalty=1.005, abc_penalty_window=100,
):
    mode = {"plan_mode": "use supplied plan", "plan": plan} if plan.strip() else {
        "plan_mode": "generate",
        "plan_temperature": plan_temperature,
        "plan_top_k": plan_top_k,
        "plan_top_p": plan_top_p,
        "plan_repetition_penalty": plan_repetition_penalty,
        "plan_penalty_window": plan_penalty_window,
    }
    return text_encode_ace_music_flash(
        clip, text, lyrics, duration, seed,
        use_abc=use_abc, plan_mode=mode, abc=abc, loop_depth=loop_depth,
        music_temperature=music_temperature, music_top_k=music_top_k, music_top_p=music_top_p,
        music_repetition_penalty=music_repetition_penalty, music_penalty_window=music_penalty_window,
        abc_temperature=abc_temperature, abc_top_k=abc_top_k, abc_top_p=abc_top_p,
        abc_repetition_penalty=abc_repetition_penalty, abc_penalty_window=abc_penalty_window,
    )
