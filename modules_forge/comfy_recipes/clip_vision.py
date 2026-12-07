# Recipe from ComfyUI nodes.py at 026ed501 (CLIPVisionLoader, lines 1074-1089). The recipe is the node method without
# the node layer: it takes the path of the file, which the clip vision role resolves, in place of the name
# folder_paths looks up, declared as its local_delta, and returns the clip vision model. tools/comfy_contract.json
# keeps the hash of the upstream body.
import comfy.clip_vision


# CLIPVisionLoader.load_clip, with the path of the file in place of folder_paths
def clip_vision_loader(clip_path):
    clip_vision = comfy.clip_vision.load(clip_path)
    if clip_vision is None:
        raise RuntimeError("ERROR: clip vision file is invalid and does not contain a valid vision model.")
    return clip_vision
