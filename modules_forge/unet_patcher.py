import contextlib
import functools
import sys

import torch

from comfy.model_patcher import ModelPatcher, ModelPatcherDynamic
from comfy.weight_adapter.lora import LoRAAdapter
from comfy.sampler_helpers import convert_cond
from comfy.samplers import encode_model_conds
from modules_forge import block_modifiers


class UnetPatcher(ModelPatcher):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.controlnet_linked_list = None
        self.extra_preserved_memory_during_sampling = 0
        self.extra_model_patchers_during_sampling = []
        self.extra_concat_condition = None

    @classmethod
    def from_model_patcher(cls, mp):
        if mp.is_dynamic():
            cls = DynamicUnetPatcher
        elif getattr(getattr(mp.model, 'diffusion_model', None), 'gguf_type', None):
            from modules_forge.gguf.patcher import GGUFUnetPatcher
            cls = GGUFUnetPatcher
        patcher = cls(mp.model, mp.load_device, mp.offload_device, mp.size, weight_inplace_update=mp.weight_inplace_update, fast_disk=mp.fast_disk)
        patcher.cached_patcher_init = mp.cached_patcher_init
        return patcher

    def clone(self, *args, **kwargs):
        n = super().clone(*args, **kwargs)
        if type(n) is ModelPatcher:
            n.__class__ = UnetPatcher
        n.controlnet_linked_list = self.controlnet_linked_list
        n.extra_preserved_memory_during_sampling = self.extra_preserved_memory_during_sampling
        n.extra_model_patchers_during_sampling = self.extra_model_patchers_during_sampling.copy()
        n.extra_concat_condition = self.extra_concat_condition
        return n

    def uniform_grad_mode(self):
        # the backend also moves the weights inside the inference mode of a generation, which breaks the ordinary weights of a compiled model
        if sys.meta_path is None:
            return contextlib.nullcontext()
        from modules_forge import torch_compile
        return torch_compile.uniform_grad_mode(self)

    def set_model_sampler_cfg_function(self, sampler_cfg_function, disable_cfg1_optimization=False):
        existing = self.model_options.get("sampler_cfg_function")
        if existing is not None and existing is not sampler_cfg_function:
            existing_name = getattr(existing, "__qualname__", getattr(existing, "__name__", repr(existing)))
            new_name = getattr(sampler_cfg_function, "__qualname__", getattr(sampler_cfg_function, "__name__", repr(sampler_cfg_function)))
            print(f"Notice: overriding sampler_cfg_function {existing_name} with {new_name}; only one CFG modifier can run at a time")
        return super().set_model_sampler_cfg_function(sampler_cfg_function, disable_cfg1_optimization=disable_cfg1_optimization)

    def load(self, *args, **kwargs):
        with self.uniform_grad_mode():
            return super().load(*args, **kwargs)

    def partially_load(self, *args, **kwargs):
        with self.uniform_grad_mode():
            return super().partially_load(*args, **kwargs)

    def partially_unload(self, *args, **kwargs):
        with self.uniform_grad_mode():
            return super().partially_unload(*args, **kwargs)

    def unpatch_model(self, *args, **kwargs):
        with self.uniform_grad_mode():
            return super().unpatch_model(*args, **kwargs)

    def detach(self, *args, **kwargs):
        with self.uniform_grad_mode():
            return super().detach(*args, **kwargs)

    def model_patches_to(self, *args, **kwargs):
        with self.uniform_grad_mode():
            return super().model_patches_to(*args, **kwargs)

    def add_patches(self, patches, strength_patch=1.0, strength_model=1.0, *, filename=None, online_mode=None):
        # the signature of Forge Neo: filename becomes the 6th element of the new patch tuples, comfy reads the first 5
        if online_mode:
            online_lora_notice()
        before = patch_counts(self)
        keys = super().add_patches(patches, strength_patch, strength_model)
        tag_patches(self, before, filename)
        return keys

    def add_extra_preserved_memory_during_sampling(self, memory_in_bytes: int):
        # Use this to ask Forge to preserve a certain amount of memory during sampling.
        # If GPU VRAM is 8 GB, and memory_in_bytes is 2GB, i.e., memory_in_bytes = 2 * 1024 * 1024 * 1024
        # Then the sampling will always use less than 6GB memory by dynamically offload modules to CPU RAM.
        # You can estimate this using model_management.module_size(any_pytorch_model) to get size of any pytorch models.
        self.extra_preserved_memory_during_sampling += memory_in_bytes
        return

    def add_extra_model_patcher_during_sampling(self, model_patcher: ModelPatcher):
        # Use this to ask Forge to move extra model patchers to GPU during sampling.
        # This method will manage GPU memory perfectly.
        self.extra_model_patchers_during_sampling.append(model_patcher)
        return

    def add_extra_torch_module_during_sampling(self, m: torch.nn.Module, cast_to_unet_dtype: bool = True):
        # Use this method to bind an extra torch.nn.Module to this UNet during sampling.
        # This model `m` will be delegated to Forge memory management system.
        # `m` will be loaded to GPU everytime when sampling starts.
        # `m` will be unloaded if necessary.
        # `m` will influence Forge's judgement about use GPU memory or
        # capacity and decide whether to use module offload to make user's batch size larger.
        # Use cast_to_unet_dtype if you want `m` to have same dtype with unet during sampling.

        if cast_to_unet_dtype:
            m.to(self.model.diffusion_model.dtype)

        patcher = ModelPatcher(model=m, load_device=self.load_device, offload_device=self.offload_device)

        self.add_extra_model_patcher_during_sampling(patcher)
        return patcher

    def add_patched_controlnet(self, cnet):
        cnet.set_previous_controlnet(self.controlnet_linked_list)
        self.controlnet_linked_list = cnet
        return

    def list_controlnets(self):
        results = []
        pointer = self.controlnet_linked_list
        while pointer is not None:
            results.append(pointer)
            pointer = pointer.previous_controlnet
        return results

    def append_model_option(self, k, v, ensure_uniqueness=False):
        if k not in self.model_options:
            self.model_options[k] = []

        if ensure_uniqueness and v in self.model_options[k]:
            return

        self.model_options[k].append(v)
        return

    def append_transformer_option(self, k, v, ensure_uniqueness=False):
        if 'transformer_options' not in self.model_options:
            self.model_options['transformer_options'] = {}

        to = self.model_options['transformer_options']

        if k not in to:
            to[k] = []

        if ensure_uniqueness and v in to[k]:
            return

        to[k].append(v)
        return

    def set_transformer_option(self, k, v):
        if 'transformer_options' not in self.model_options:
            self.model_options['transformer_options'] = {}

        self.model_options['transformer_options'][k] = v
        return

    def add_conditioning_modifier(self, modifier, ensure_uniqueness=False):
        self.append_model_option('conditioning_modifiers', modifier, ensure_uniqueness)
        return

    def add_sampler_pre_cfg_function(self, modifier, ensure_uniqueness=False):
        self.append_model_option('sampler_pre_cfg_function', modifier, ensure_uniqueness)
        return

    def set_memory_peak_estimation_modifier(self, modifier):
        self.model_options['memory_peak_estimation_modifier'] = modifier
        return

    def add_alphas_cumprod_modifier(self, modifier, ensure_uniqueness=False):
        """

        For some reasons, this function only works in A1111's Script.process_batch(self, p, *args, **kwargs)

        For example, below is a worked modification:

        class ExampleScript(scripts.Script):

            def process_batch(self, p, *args, **kwargs):
                unet = p.sd_model.forge_objects.unet.clone()

                def modifier(x):
                    return x ** 0.5

                unet.add_alphas_cumprod_modifier(modifier)
                p.sd_model.forge_objects.unet = unet

                return

        This add_alphas_cumprod_modifier is the only patch option that should be used in process_batch()
        All other patch options should be called in process_before_every_sampling()

        """

        self.append_model_option('alphas_cumprod_modifiers', modifier, ensure_uniqueness)
        return

    def add_block_modifier(self, modifier, ensure_uniqueness=False):
        self.append_transformer_option('block_modifiers', modifier, ensure_uniqueness)
        block_modifiers.register(self)
        return

    def add_block_inner_modifier(self, modifier, ensure_uniqueness=False):
        self.append_transformer_option('block_inner_modifiers', modifier, ensure_uniqueness)
        block_modifiers.register(self)
        return

    def add_controlnet_conditioning_modifier(self, modifier, ensure_uniqueness=False):
        self.append_transformer_option('controlnet_conditioning_modifiers', modifier, ensure_uniqueness)
        return

    def set_controlnet_model_function_wrapper(self, wrapper):
        self.set_transformer_option('controlnet_model_function_wrapper', wrapper)
        return

    def set_model_replace_all(self, patch, target="attn1"):
        for block_name in ['input', 'middle', 'output']:
            for number in range(16):
                for transformer_index in range(16):
                    self.set_model_patch_replace(patch, target, block_name, number, transformer_index)
        return

    def encode_conds_after_clip(self, conds, noise, prompt_type="positive"):
        return encode_model_conds(
            model_function=self.model.extra_conds,
            conds=convert_cond(conds),
            noise=noise,
            device=noise.device,
            prompt_type=prompt_type
        )

    def load_frozen_patcher(self, state_dict, strength):
        patch_dict = {}
        for k, w in state_dict.items():
            model_key, patch_type, weight_index = k.split('::')
            if model_key not in patch_dict:
                patch_dict[model_key] = {}
            if patch_type not in patch_dict[model_key]:
                patch_dict[model_key][patch_type] = [None] * 16
            patch_dict[model_key][patch_type][int(weight_index)] = w

        patch_flat = {}
        for model_key, v in patch_dict.items():
            for patch_type, weight_list in v.items():
                if patch_type == 'lora':
                    # calculate_weight only reads LoRA patches as weight adapters now;
                    # slots are (up, down, alpha, mid, dora_scale, reshape).
                    patch_flat[model_key] = LoRAAdapter(set(), tuple(weight_list[:6]))
                else:
                    patch_flat[model_key] = (patch_type, weight_list)

        self.add_patches(patches=patch_flat, strength_patch=float(strength), strength_model=1.0)
        return


def cast_to_archived_model_dtypes(base_model):
    from comfy.quant_ops import QuantizedTensor

    diffusion_model = getattr(base_model, "diffusion_model", None)
    if diffusion_model is None or getattr(diffusion_model, "gguf_type", None) is not None:
        return
    with torch.inference_mode(False):
        for module in diffusion_model.modules():
            if getattr(module, "gguf_type", None) is not None:
                continue
            for param_name, param in list(module.named_parameters(recurse=False)):
                if (
                    param is None
                    or isinstance(param, QuantizedTensor)
                    or getattr(param, "tensor_type", None) is not None
                    or not param.is_floating_point()
                ):
                    continue
                target_dtype = getattr(module, f"{param_name}_comfy_model_dtype", None)
                if target_dtype is not None and param.dtype != target_dtype:
                    setattr(module, param_name, torch.nn.Parameter(param.to(dtype=target_dtype), requires_grad=False))
            for buf_name, buf in list(module.named_buffers(recurse=False)):
                if (
                    buf is None
                    or isinstance(buf, QuantizedTensor)
                    or getattr(buf, "tensor_type", None) is not None
                    or not buf.is_floating_point()
                ):
                    continue
                target_dtype = getattr(module, f"{buf_name}_comfy_model_dtype", None)
                if target_dtype is not None and buf.dtype != target_dtype:
                    module._buffers[buf_name] = buf.to(dtype=target_dtype)


class DynamicUnetPatcher(UnetPatcher, ModelPatcherDynamic):
    def get_non_dynamic_delegate(self):
        root = self
        while getattr(root, "parent", None) is not None and root.parent.is_dynamic():
            root = root.parent
        first_create = root.non_dynamic_delegate_model is None and self.non_dynamic_delegate_model is None
        override = self.non_dynamic_delegate_model or root.non_dynamic_delegate_model
        model_patcher = self.clone(disable_dynamic=True, model_override=override)
        delegate_override = model_patcher.get_clone_model_override()
        if self is not root:
            self.non_dynamic_delegate_model = None
        root.non_dynamic_delegate_model = delegate_override
        if first_create:
            with torch.inference_mode(False):
                cast_to_archived_model_dtypes(delegate_override[0])
        root_patcher = getattr(root, "_non_dynamic_root_patcher", None)
        if root_patcher is None:
            import comfy.model_management
            cast_size = comfy.model_management.module_size(delegate_override[0])
            root_patcher = UnetPatcher(
                delegate_override[0],
                root.load_device,
                root.offload_device,
                cast_size,
                weight_inplace_update=root.weight_inplace_update,
                fast_disk=root.fast_disk,
            )
            root_patcher.backup, root_patcher.backup_buffers, root_patcher.object_patches_backup, root_patcher.pinned = delegate_override[1]
            root_patcher.cached_patcher_init = root.cached_patcher_init
            root._non_dynamic_root_patcher = root_patcher
        root_patcher.clean_hooks()
        model_patcher.size = root_patcher.model_size()
        model_patcher.parent = root_patcher
        model_patcher.hook_backup = root_patcher.hook_backup
        if first_create:
            gib = model_patcher.model_size() / (1024 ** 3)
            print(
                f"Notice: LoRA hooks with dynamic VRAM loaded a classic copy of {type(delegate_override[0]).__name__} "
                f"(~{gib:.2f} GiB in RAM while hooked generations run)"
            )
        return model_patcher


def patch_counts(patcher):
    return {key: len(patches) for key, patches in patcher.patches.items()}


def tag_patches(patcher, before, filename):
    if patcher is None or filename is None:
        return
    for key, patches in patcher.patches.items():
        for i in range(before.get(key, 0), len(patches)):
            if len(patches[i]) == 5:
                patches[i] = (*patches[i], filename)


@functools.cache
def online_lora_notice():
    print('Notice: reForge has no online (on the fly) LoRA, online_mode is ignored and the patches apply as usual')


def copy_and_update_model_options(model_options, patch, name, block_name, number, transformer_index=None):
    model_options = model_options.copy()
    transformer_options = model_options.get("transformer_options", {}).copy()
    patches_replace = transformer_options.get("patches_replace", {}).copy()
    name_patches = patches_replace.get(name, {}).copy()
    block = (block_name, number, transformer_index) if transformer_index is not None else (block_name, number)
    name_patches[block] = patch
    patches_replace[name] = name_patches
    transformer_options["patches_replace"] = patches_replace
    model_options["transformer_options"] = transformer_options
    return model_options
