import numpy as np
import torch


def make_betas(linear_start, linear_end, timesteps):
    return (torch.linspace(linear_start ** 0.5, linear_end ** 0.5, timesteps, dtype=torch.float64) ** 2).numpy()


def make_alphas_cumprod(linear_start, linear_end, timesteps):
    return np.cumprod(1. - make_betas(linear_start, linear_end, timesteps), axis=0)
