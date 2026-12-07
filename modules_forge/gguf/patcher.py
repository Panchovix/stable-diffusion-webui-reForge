# (c) City96 || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
# GGUFModelPatcher of ComfyUI-GGUF 6ea2651 (nodes.py) as a mixin, with the signature of the pinned patch_weight_to_device
import functools
import logging

import comfy.memory_management
import comfy.model_patcher
import comfy.utils
from modules_forge.gguf.dequant import is_quantized, is_torch_compatible
from modules_forge.gguf.ops import move_patch_to_device
from modules_forge.unet_patcher import UnetPatcher


class GGUFPatcherMixin:
    patch_on_device = False
    mmap_released = False
    named_modules_to_munmap = {}

    def patch_weight_to_device(self, key, device_to=None, inplace_update=False, return_weight=False, force_cast=False):
        weight = comfy.utils.get_attr(self.model, key)
        if not is_quantized(weight):
            return super().patch_weight_to_device(key, device_to=device_to, inplace_update=inplace_update, return_weight=return_weight, force_cast=force_cast)
        if key not in self.patches:
            return weight
        out_weight = weight.to(device_to)
        patches = move_patch_to_device(self.patches[key], self.load_device if self.patch_on_device else self.offload_device)
        out_weight.patches = [(patches, key)]
        if return_weight:
            return out_weight
        if inplace_update:
            comfy.utils.copy_to_param(self.model, key, out_weight)
        else:
            comfy.utils.set_attr_param(self.model, key, out_weight)

    def unpatch_model(self, device_to=None, unpatch_weights=True):
        if unpatch_weights:
            for p in self.model.parameters():
                if not is_torch_compatible(p) and len(getattr(p, "patches", [])) > 0:
                    p.patches = []
        return super().unpatch_model(device_to=device_to, unpatch_weights=unpatch_weights)

    def pin_weight_to_device(self, key):
        op_key = key.rsplit('.', 1)[0]
        if not self.mmap_released and op_key in self.named_modules_to_munmap:
            self.named_modules_to_munmap[op_key].to(self.load_device).to(self.offload_device)
            del self.named_modules_to_munmap[op_key]
        super().pin_weight_to_device(key)

    def load(self, *args, force_patch_weights=False, **kwargs):
        if not self.mmap_released:
            self.named_modules_to_munmap = dict(self.model.named_modules())
        super().load(*args, force_patch_weights=True, **kwargs)
        if not self.mmap_released:
            linked = []
            if kwargs.get("lowvram_model_memory", 0) > 0:
                for n, m in self.named_modules_to_munmap.items():
                    if getattr(getattr(m, "weight", None), "device", None) == self.offload_device or getattr(getattr(m, "bias", None), "device", None) == self.offload_device:
                        linked.append((n, m))
            if linked and self.load_device != self.offload_device:
                logging.info(f"Attempting to release mmap ({len(linked)})")
                for n, m in linked:
                    m.to(self.load_device).to(self.offload_device)
            self.mmap_released = True
            self.named_modules_to_munmap = {}

    def clone(self, *args, **kwargs):
        n = super().clone(*args, **kwargs)
        n.patch_on_device = self.patch_on_device
        n.mmap_released = self.mmap_released
        return n


class GGUFModelPatcher(GGUFPatcherMixin, comfy.model_patcher.ModelPatcher):
    pass


class GGUFUnetPatcher(GGUFPatcherMixin, UnetPatcher):
    pass


@functools.cache
def classic_notice():
    if comfy.memory_management.aimdo_enabled:
        print('Notice: GGUF models load with the classic model patcher, dynamic VRAM does not apply to them')


def adopt(patcher, module, label):
    if type(patcher) is not comfy.model_patcher.ModelPatcher:
        raise RuntimeError(f'a GGUF model needs the classic model patcher, got {type(patcher).__name__}')
    patcher.__class__ = GGUFModelPatcher
    module.gguf_type = label
    return patcher
