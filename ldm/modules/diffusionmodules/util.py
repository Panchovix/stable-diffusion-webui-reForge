from torch import nn

from ldm_patched.ldm.modules.diffusionmodules.util import make_ddim_sampling_parameters, noise_like  # noqa: F401


class GroupNorm32(nn.GroupNorm):
    def forward(self, x):
        return super().forward(x.float()).type(x.dtype)
