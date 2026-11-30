import os

import torch
from omegaconf import OmegaConf

from modules import sd_disable_initialization, devices


def is_using_v_parameterization_for_sd2(state_dict):
    """
    Detects whether unet in state_dict is using v-parameterization. Returns True if it is. You're welcome.
    """

    import ldm.modules.diffusionmodules.openaimodel

    device = devices.device

    with sd_disable_initialization.DisableInitialization():
        unet = ldm.modules.diffusionmodules.openaimodel.UNetModel(
            use_checkpoint=False,
            use_fp16=False,
            image_size=32,
            in_channels=4,
            out_channels=4,
            model_channels=320,
            attention_resolutions=[4, 2, 1],
            num_res_blocks=2,
            channel_mult=[1, 2, 4, 4],
            num_head_channels=64,
            use_spatial_transformer=True,
            use_linear_in_transformer=True,
            transformer_depth=1,
            context_dim=1024,
            legacy=False
        )
        unet.eval()

    with torch.no_grad():
        unet_sd = {k.replace("model.diffusion_model.", ""): v for k, v in state_dict.items() if "model.diffusion_model." in k}
        unet.load_state_dict(unet_sd, strict=True)
        unet.to(device=device, dtype=torch.float32)

        test_cond = torch.ones((1, 2, 1024), device=device) * 0.5
        x_test = torch.ones((1, 4, 8, 8), device=device) * 0.5

        out = (unet(x_test, torch.asarray([999], device=device), context=test_cond) - x_test).mean().cpu().item()

    return out < -1


def find_parameterization(state_dict, info):
    path = find_checkpoint_config_near_filename(info)
    if path is not None:
        config = OmegaConf.load(path)
        if OmegaConf.select(config, 'model.params.beta_schedule', default='linear') != 'linear' or OmegaConf.select(config, 'model.params.given_betas') is not None:
            raise RuntimeError(f'Unsupported model config {path}: only the linear beta schedule is supported')
        scaling = OmegaConf.select(config, 'model.params.denoiser_config.params.scaling_config.target') or ''
        return 'v' if OmegaConf.select(config, 'model.params.parameterization') == 'v' or scaling.endswith('.VScaling') else 'eps'

    sd2_cond_proj_weight = state_dict.get('cond_stage_model.model.transformer.resblocks.0.attn.in_proj_weight', None)
    diffusion_model_input = state_dict.get('model.diffusion_model.input_blocks.0.0.weight', None)
    if sd2_cond_proj_weight is not None and sd2_cond_proj_weight.shape[1] == 1024 and diffusion_model_input.shape[1] == 4 and is_using_v_parameterization_for_sd2(state_dict):
        return 'v'

    return 'eps'


def find_checkpoint_config_near_filename(info):
    if info is None:
        return None

    config = f"{os.path.splitext(info.filename)[0]}.yaml"
    if os.path.exists(config):
        return config

    return None

