from __future__ import annotations
import json
import os
from collections import namedtuple
import enum
import re

import torch.nn as nn
import torch.nn.functional as F

import comfy.supported_models
from modules import sd_models, cache, errors, hashes, shared

NetworkWeights = namedtuple('NetworkWeights', ['network_key', 'sd_key', 'w', 'sd_module'])

metadata_tags_order = {"ss_sd_model_name": 1, "ss_resolution": 2, "ss_clip_skip": 3, "ss_num_train_images": 10, "ss_tag_frequency": 20}
sd_base_models = ("sd_v1", "sd_v2", "sdxl_", "stable-diffusion-v1", "stable-diffusion-v2", "stable-diffusion-xl")


class SdVersion(enum.Enum):
    Unknown = 1
    SD1 = 2
    SD2 = 3
    SDXL = 4


class NetworkOnDisk:
    def __init__(self, name, filename, *, hash_lookup: dict | None = None):
        self.name = name
        self.filename = filename
        self._hash_lookup = hash_lookup
        self.metadata = {}
        self.is_safetensors = os.path.splitext(filename)[1].lower() == ".safetensors"

        file_read_error: list[OSError] = []

        def read_metadata():
            try:
                metadata = sd_models.read_metadata_from_safetensors(filename)
            except OSError as exc:
                file_read_error.append(exc)
                raise
            raw_covers = metadata.pop('ssmd_cover_images', None)
            if raw_covers:
                try:
                    if any(json.loads(raw_covers)):
                        metadata['_has_ssmd_cover_images'] = True
                except Exception:
                    pass
            return metadata

        if self.is_safetensors:
            try:
                cached_meta = cache.cached_data_for_file('safetensors-metadata', "lora/" + self.name, filename, read_metadata)
                if cached_meta is None:
                    # cached_data_for_file returns None if os.path.getmtime(filename) failed with OSError
                    os.stat(filename)
                self.metadata = cached_meta or {}
            except OSError as e:
                if file_read_error:
                    raise file_read_error[0]
                # Distinguish storage errors on the LoRA file itself from an unavailable cache directory
                os.stat(filename)
                errors.display(e, f"reading lora {filename}")
                try:
                    self.metadata = read_metadata() or {}
                except OSError:
                    raise
                except Exception as meta_exc:
                    errors.display(meta_exc, f"reading lora {filename}")
            except Exception as e:
                errors.display(e, f"reading lora {filename}")

        if self.metadata:
            raw_covers = self.metadata.get('ssmd_cover_images')
            m = {}
            for k, v in sorted(self.metadata.items(), key=lambda x: metadata_tags_order.get(x[0], 999)):
                if k != 'ssmd_cover_images':
                    m[k] = v
            if raw_covers:
                try:
                    if any(json.loads(raw_covers)):
                        m['_has_ssmd_cover_images'] = True
                except Exception:
                    pass

            self.metadata = m

        self.alias = self.metadata.get('ss_output_name', self.name)

        self.hash = None
        self.shorthash = None
        cached_hash = self.metadata.get('sshs_model_hash')
        if not cached_hash:
            try:
                cached_hash = hashes.sha256_from_cache(self.filename, "lora/" + self.name, use_addnet_hash=self.is_safetensors)
            except OSError as e:
                # Re-raise if the LoRA file itself failed stat/read; swallow only cache-dir failures
                os.stat(self.filename)
                errors.display(e, f"reading cached hash for lora {filename}")
                cached_hash = None
        self.set_hash(cached_hash or '', hash_lookup=hash_lookup)

        self.sd_version = self.detect_version()
        self.family = self.detect_family()

    def base_model(self):
        return str(self.metadata.get('ss_base_model_version') or self.metadata.get('modelspec.architecture') or "").split("/")[0]

    def detect_version(self):
        if str(self.metadata.get('ss_base_model_version', "")).startswith("sdxl_"):
            return SdVersion.SDXL
        elif str(self.metadata.get('ss_v2', "")) == "True":
            return SdVersion.SD2
        elif self.base_model() and not self.base_model().startswith(sd_base_models):
            return SdVersion.Unknown
        elif len(self.metadata):
            return SdVersion.SD1

        return SdVersion.Unknown

    def detect_family(self):
        base = self.base_model()
        if not base:
            return None
        if self.sd_version != SdVersion.Unknown:
            return self.sd_version.name
        key = re.sub(r"[^0-9a-z]", "", base.lower())
        return next((cls.__name__ for cls in comfy.supported_models.models if cls.__name__.lower() == key), base)

    def set_hash(self, v, *, hash_lookup: dict | None = None):
        self.hash = v
        self.shorthash = self.hash[0:12]

        if self.shorthash:
            if hash_lookup is not None:
                hash_lookup[self.shorthash] = self
            else:
                import networks
                with networks._CATALOG_LOCK:
                    current_nets = networks.available_networks
                    if current_nets.get(self.name) is self or any(val is self for val in current_nets.values()):
                        updated_lookup = dict(networks.available_network_hash_lookup)
                        updated_lookup[self.shorthash] = self
                        networks.available_network_hash_lookup = updated_lookup

    def read_hash(self):
        if not self.hash:
            self.set_hash(hashes.sha256(self.filename, "lora/" + self.name, use_addnet_hash=self.is_safetensors) or '')

    def get_alias(self):
        import networks
        if shared.opts.lora_preferred_name == "Filename" or self.alias.lower() in networks.forbidden_network_aliases:
            return self.name
        else:
            return self.alias


class Network:  # LoraModule
    def __init__(self, name, network_on_disk: NetworkOnDisk):
        self.name = name
        self.network_on_disk = network_on_disk
        self.te_multiplier = 1.0
        self.unet_multiplier = 1.0
        self.dyn_dim = None
        self.modules = {}
        self.bundle_embeddings = {}
        self.mtime = None

        self.mentioned_name = None
        """the text that was used to add the network to prompt - can be either name or an alias"""


class ModuleType:
    def create_module(self, net: Network, weights: NetworkWeights) -> Network | None:
        return None


class NetworkModule:
    def __init__(self, net: Network, weights: NetworkWeights):
        self.network = net
        self.network_key = weights.network_key
        self.sd_key = weights.sd_key
        self.sd_module = weights.sd_module

        if hasattr(self.sd_module, 'weight'):
            self.shape = self.sd_module.weight.shape
        elif isinstance(self.sd_module, nn.MultiheadAttention):
            # For now, only self-attn use Pytorch's MHA
            # So assume all qkvo proj have same shape
            self.shape = self.sd_module.out_proj.weight.shape
        else:
            self.shape = None

        self.ops = None
        self.extra_kwargs = {}
        if isinstance(self.sd_module, nn.Conv2d):
            self.ops = F.conv2d
            self.extra_kwargs = {
                'stride': self.sd_module.stride,
                'padding': self.sd_module.padding
            }
        elif isinstance(self.sd_module, nn.Linear):
            self.ops = F.linear
        elif isinstance(self.sd_module, nn.LayerNorm):
            self.ops = F.layer_norm
            self.extra_kwargs = {
                'normalized_shape': self.sd_module.normalized_shape,
                'eps': self.sd_module.eps
            }
        elif isinstance(self.sd_module, nn.GroupNorm):
            self.ops = F.group_norm
            self.extra_kwargs = {
                'num_groups': self.sd_module.num_groups,
                'eps': self.sd_module.eps
            }

        self.dim = None
        self.bias = weights.w.get("bias")
        self.alpha = weights.w["alpha"].item() if "alpha" in weights.w else None
        self.scale = weights.w["scale"].item() if "scale" in weights.w else None

        self.dora_scale = weights.w.get("dora_scale", None)
        self.dora_norm_dims = len(self.shape) - 1

    def multiplier(self):
        if 'transformer' in self.sd_key[:20]:
            return self.network.te_multiplier
        else:
            return self.network.unet_multiplier

    def calc_scale(self):
        if self.scale is not None:
            return self.scale
        if self.dim is not None and self.alpha is not None:
            return self.alpha / self.dim

        return 1.0

    def apply_weight_decompose(self, updown, orig_weight):
        # Match the device/dtype
        orig_weight = orig_weight.to(updown.dtype)
        dora_scale = self.dora_scale.to(device=orig_weight.device, dtype=updown.dtype)
        updown = updown.to(orig_weight.device)

        merged_scale1 = updown + orig_weight
        merged_scale1_norm = (
            merged_scale1.transpose(0, 1)
            .reshape(merged_scale1.shape[1], -1)
            .norm(dim=1, keepdim=True)
            .reshape(merged_scale1.shape[1], *[1] * self.dora_norm_dims)
            .transpose(0, 1)
        )

        dora_merged = (
            merged_scale1 * (dora_scale / merged_scale1_norm)
        )
        final_updown = dora_merged - orig_weight
        return final_updown

    def finalize_updown(self, updown, orig_weight, output_shape, ex_bias=None):
        if self.bias is not None:
            updown = updown.reshape(self.bias.shape)
            updown += self.bias.to(orig_weight.device, dtype=updown.dtype)
            updown = updown.reshape(output_shape)

        if len(output_shape) == 4:
            updown = updown.reshape(output_shape)

        if orig_weight.size().numel() == updown.size().numel():
            updown = updown.reshape(orig_weight.shape)

        if ex_bias is not None:
            ex_bias = ex_bias * self.multiplier()

        updown = updown * self.calc_scale()

        if self.dora_scale is not None:
            updown = self.apply_weight_decompose(updown, orig_weight)

        return updown * self.multiplier(), ex_bias

    def calc_updown(self, target):
        raise NotImplementedError()

    def forward(self, x, y):
        """A general forward implementation for all modules"""
        if self.ops is None:
            raise NotImplementedError()
        else:
            updown, ex_bias = self.calc_updown(self.sd_module.weight)
            return y + self.ops(x, weight=updown, bias=ex_bias, **self.extra_kwargs)

