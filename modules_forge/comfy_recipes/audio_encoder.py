# Recipe from ComfyUI comfy_extras/nodes_audio_encoder.py at 026ed501 (AudioEncoderLoader, lines 8-31). The recipe is
# the node method without the node layer: it takes the path of the file, which the audio encoder role resolves, in
# place of the name folder_paths looks up, declared as its local_delta, and returns the audio encoder.
# tools/comfy_contract.json keeps the hash of the upstream body.
import comfy.audio_encoders.audio_encoders
import comfy.utils


# AudioEncoderLoader.execute, with the path of the file in place of folder_paths
def audio_encoder_loader(audio_encoder_path):
    sd = comfy.utils.load_torch_file(audio_encoder_path, safe_load=True)
    audio_encoder = comfy.audio_encoders.audio_encoders.load_audio_encoder_from_sd(sd)
    if audio_encoder is None:
        raise RuntimeError("ERROR: audio encoder file is invalid and does not contain a valid model.")
    return audio_encoder
