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
    prediction = OmegaConf.select(config, 'model.params.parameterization')
    if prediction == 'flow':
        return 'flow'
    if prediction == 'v' or scaling.endswith('.VScaling'):
        return 'v'
    # Sidecars that only describe the architecture do not declare a prediction type.
    return 'eps' if prediction in ('eps', 'epsilon') else None


def find_checkpoint_config_near_filename(info):
    if info is None:
        return None

    config = f"{os.path.splitext(info.filename)[0]}.yaml"
    if os.path.exists(config):
        return config

    return None

