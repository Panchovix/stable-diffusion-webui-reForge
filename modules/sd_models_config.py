import os

from omegaconf import OmegaConf


def find_parameterization(info):
    path = find_checkpoint_config_near_filename(info)
    if path is None:
        return None

    config = OmegaConf.load(path)
    if OmegaConf.select(config, 'model.params.beta_schedule', default='linear') != 'linear' or OmegaConf.select(config, 'model.params.given_betas') is not None:
        raise RuntimeError(f'Unsupported model config {path}: only the linear beta schedule is supported')
    scaling = OmegaConf.select(config, 'model.params.denoiser_config.params.scaling_config.target') or ''
    return 'v' if OmegaConf.select(config, 'model.params.parameterization') == 'v' or scaling.endswith('.VScaling') else 'eps'


def find_checkpoint_config_near_filename(info):
    if info is None:
        return None

    config = f"{os.path.splitext(info.filename)[0]}.yaml"
    if os.path.exists(config):
        return config

    return None

