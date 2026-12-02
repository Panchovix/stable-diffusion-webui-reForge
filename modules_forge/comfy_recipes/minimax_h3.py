# Recipes from ComfyUI comfy_extras/nodes_minimax_h3.py at 026ed501 (MiniMaxH3SigmaShift, lines 412-453). Each recipe is
# the node method named above it without the node layer: it takes the unet and returns the patched clone.
# tools/comfy_contract.json keeps the hash of every upstream body.
import comfy.model_sampling


# MiniMaxH3SigmaShift.execute
def minimax_h3_sigma_shift(unet, shift_video, shift_audio):
    m = unet.clone()

    class ModelSamplingAdvanced(comfy.model_sampling.ModelSamplingAV, comfy.model_sampling.CONST):
        pass

    original = m.get_model_object("model_sampling")
    model_sampling = ModelSamplingAdvanced(unet.model.model_config)
    model_sampling.set_parameters(shift=shift_video, audio_shift=shift_audio)
    if hasattr(original, "noise_scale"):
        model_sampling.set_noise_scale(original.noise_scale)
    m.add_object_patch("model_sampling", model_sampling)

    to = m.model_options["transformer_options"] = m.model_options.get("transformer_options", {}).copy()
    to["minimax_h3_sigma_shift_video"] = shift_video
    to["minimax_h3_sigma_shift_audio"] = shift_audio
    return m
