# Recipes from ComfyUI comfy_extras/nodes_hunyuan.py at 026ed501 (LatentUpscaleModelLoader, lines 181-244). The recipe
# is the node method without the node layer: it takes the path of the file, which the latent upscaler role resolves,
# in place of the name folder_paths looks up, declared as its local_delta, and returns the model.
# tools/comfy_contract.json keeps the hash of every upstream body.
import json

import torch

import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.storage
import comfy.utils
from comfy.ldm.hunyuan_video.upsampler import HunyuanVideo15SRModel
from comfy.ldm.lightricks.latent_upsampler import LatentUpsampler
from comfy.ldm.minimax.latent_upscaler import MiniMaxH3LatentUpscaler


# LatentUpscaleModelLoader.execute, with the path of the file in place of folder_paths
def latent_upscale_model_loader(model_path):
    sd, metadata = comfy.utils.load_torch_file(model_path, safe_load=True, return_metadata=True)
    fast_disk = comfy.storage.state_dict_fast_disk(sd)

    if "blocks.0.block.0.conv.weight" in sd:
        config = {
            "in_channels": sd["in_conv.conv.weight"].shape[1],
            "out_channels": sd["out_conv.conv.weight"].shape[0],
            "hidden_channels": sd["in_conv.conv.weight"].shape[0],
            "num_blocks": len([k for k in sd.keys() if k.startswith("blocks.") and k.endswith(".block.0.conv.weight")]),
            "global_residual": False,
        }
        model_type = "720p"
        model = HunyuanVideo15SRModel(model_type, config, fast_disk=fast_disk)
        model.load_sd(sd)
    elif "up.0.block.0.conv1.conv.weight" in sd:
        sd = {key.replace("nin_shortcut", "nin_shortcut.conv", 1): value for key, value in sd.items()}
        config = {
            "z_channels": sd["conv_in.conv.weight"].shape[1],
            "out_channels": sd["conv_out.conv.weight"].shape[0],
            "block_out_channels": tuple(sd[f"up.{i}.block.0.conv1.conv.weight"].shape[0] for i in range(len([k for k in sd.keys() if k.startswith("up.") and k.endswith(".block.0.conv1.conv.weight")]))),
        }
        model_type = "1080p"
        model = HunyuanVideo15SRModel(model_type, config, fast_disk=fast_disk)
        model.load_sd(sd)
    elif "post_upsample_res_blocks.0.conv2.bias" in sd:
        config = json.loads(metadata["config"])
        model = LatentUpsampler.from_config(config, operations=comfy.ops.disable_weight_init).to(dtype=comfy.model_management.vae_dtype(allowed_dtypes=[torch.bfloat16, torch.float32]))
        comfy.model_management.archive_model_dtypes(model)
        model_patcher = comfy.model_patcher.CoreModelPatcher(model, load_device=comfy.model_management.get_torch_device(), offload_device=comfy.model_management.unet_offload_device(), fast_disk=fast_disk)
        model.load_state_dict(sd, assign=model_patcher.is_dynamic())
        model = model_patcher
    elif "in_blocks.0.emb_layers.1.weight" in sd and "conv_in.weight" in sd and "in_blocks.1.dwconv.weight" in sd:
        model = MiniMaxH3LatentUpscaler(
            in_channels=sd["conv_in.weight"].shape[1],
            channels=sd["conv_in.weight"].shape[0],
            in_blocks=len({k.split(".")[1] for k in sd if k.startswith("in_blocks.") and ".in_layers." in k}),
            out_blocks=len({k.split(".")[1] for k in sd if k.startswith("out_blocks.") and ".in_layers." in k}),
            temporal_kernel=sd["in_blocks.1.dwconv.weight"].shape[2],
            dtype=comfy.model_management.vae_dtype(allowed_dtypes=[torch.float16, torch.bfloat16, torch.float32]),
            operations=comfy.ops.disable_weight_init)
        comfy.model_management.archive_model_dtypes(model)
        model_patcher = comfy.model_patcher.CoreModelPatcher(model, load_device=comfy.model_management.get_torch_device(), offload_device=comfy.model_management.unet_offload_device(), fast_disk=fast_disk)
        model.load_state_dict(sd, assign=model_patcher.is_dynamic())
        model = model_patcher

    return model
