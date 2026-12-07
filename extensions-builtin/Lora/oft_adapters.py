import logging
import math
from typing import Optional

import torch

import comfy.model_management
import comfy.weight_adapter
from comfy.weight_adapter.base import WeightAdapterBase, weight_decompose
from comfy.weight_adapter.boft import BOFTAdapter
from comfy.weight_adapter.oft import OFTAdapter


class OFTRotationUtil:
    def __init__(
        self,
        weight: torch.Tensor,
        block_size: int,
        coft: bool = False,
        eps: float = 6e-5,
        use_cayley_neumann: bool = True,
        num_cayley_neumann_terms: int = 5,
        scaled_oft: bool = False,
    ):
        self.weight = weight
        self.block_size = block_size
        self.coft = coft
        self.eps = eps
        self.use_cayley_neumann = use_cayley_neumann
        self.num_cayley_neumann_terms = num_cayley_neumann_terms
        self.use_scaled_oft = scaled_oft
        self.rows, self.cols = torch.triu_indices(self.block_size, self.block_size, 1)

    def _get_triu_indices(self, device):
        if self.rows.device != device:
            self.rows = self.rows.to(device)
            self.cols = self.cols.to(device)
        return self.rows, self.cols

    def _pytorch_skew_symmetric(self, vec: torch.Tensor) -> torch.Tensor:
        batch_size = vec.shape[0]
        matrix = torch.zeros(batch_size, self.block_size, self.block_size, device=vec.device, dtype=vec.dtype)
        rows, cols = self._get_triu_indices(vec.device)
        matrix[:, rows, cols] = vec
        matrix = matrix - matrix.transpose(-2, -1)
        return matrix

    def _pytorch_skew_symmetric_inv(self, matrix: torch.Tensor) -> torch.Tensor:
        rows, cols = self._get_triu_indices(matrix.device)
        return matrix[:, rows, cols]

    def _project_batch(self) -> torch.Tensor:
        oft_R = self._pytorch_skew_symmetric(self.weight)
        eps = self.eps / math.sqrt(oft_R.shape[0])
        origin_matrix = torch.zeros_like(oft_R)
        diff = oft_R - origin_matrix
        norm_diff = torch.norm(diff, dim=(1, 2), keepdim=True)
        mask = (norm_diff <= eps).bool()
        out = torch.where(mask, oft_R, origin_matrix + eps * (diff / norm_diff))
        return self._pytorch_skew_symmetric_inv(out)

    def _cayley_batch(self, Q: torch.Tensor) -> torch.Tensor:
        b, _ = Q.shape
        previous_dtype = Q.dtype
        Q_skew = self._pytorch_skew_symmetric(Q)
        if self.use_cayley_neumann:
            R = torch.eye(self.block_size, device=Q.device, dtype=Q.dtype).repeat(b, 1, 1)
            if self.num_cayley_neumann_terms > 1:
                R.add_(Q_skew, alpha=2.0)
                if self.num_cayley_neumann_terms > 2:
                    Q_squared = torch.bmm(Q_skew, Q_skew)
                    R.add_(Q_squared, alpha=2.0)
                    Q_power = Q_squared
                    for _ in range(3, self.num_cayley_neumann_terms - 1):
                        Q_power = torch.bmm(Q_power, Q_skew)
                        R.add_(Q_power, alpha=2.0)
                    Q_power = torch.bmm(Q_power, Q_skew)
                    R.add_(Q_power)
        else:
            id_mat = torch.eye(self.block_size, device=Q_skew.device, dtype=Q_skew.dtype).unsqueeze(0).expand_as(Q_skew)
            R = torch.linalg.solve(id_mat + Q_skew, id_mat - Q_skew, left=False)
        return R.to(previous_dtype)

    def get_rotation_matrix(self) -> torch.Tensor:
        weight = self.weight
        if self.coft:
            with torch.no_grad():
                projected_weight = self._project_batch()
                weight.copy_(projected_weight)
        if self.use_scaled_oft:
            n_elements = weight.shape[-1]
            effective_weight = weight / (n_elements ** 0.5)
        else:
            effective_weight = weight
        return self._cayley_batch(effective_weight)


class OFTv2Adapter(WeightAdapterBase):
    """Adapter for PEFT/diffusers OFTv2 weights (.oft_R.weight and optional .oft_R.scaled_oft)."""

    name = "oftv2"

    def __init__(self, loaded_keys: set[str], weights: tuple):
        self.loaded_keys = loaded_keys
        self.weights = weights

    @classmethod
    def load(
        cls,
        x: str,
        lora: dict[str, torch.Tensor],
        alpha: float,
        dora_scale: torch.Tensor,
        loaded_keys: Optional[set[str]] = None,
    ) -> Optional["OFTv2Adapter"]:
        if loaded_keys is None:
            loaded_keys = set()
        oft_r_weight_name = f"{x}.oft_R.weight"
        if oft_r_weight_name not in lora:
            return None

        oft_r_weight = lora[oft_r_weight_name]
        loaded_keys.add(oft_r_weight_name)
        is_scaled = False
        scaled_oft_flag_name = f"{x}.oft_R.scaled_oft"
        if scaled_oft_flag_name in lora:
            flag = lora[scaled_oft_flag_name]
            is_scaled = bool(flag.item()) if isinstance(flag, torch.Tensor) and flag.numel() == 1 else True
            loaded_keys.add(scaled_oft_flag_name)
        weights = (oft_r_weight, alpha, dora_scale, is_scaled)
        return cls(loaded_keys, weights)

    def calculate_weight(
        self,
        weight,
        key,
        strength,
        strength_model,
        offset,
        function,
        intermediate_dtype=torch.float32,
        original_weight=None,
    ):
        if strength == 0.0:
            return weight

        oft_r_weight_orig, alpha, dora_scale, is_scaled = self.weights

        try:
            oft_r_weight_processed = comfy.model_management.cast_to_device(
                oft_r_weight_orig, weight.device, intermediate_dtype
            )
            r_loaded, n_elements = oft_r_weight_processed.shape
            block_size_f = (1 + (1 + 8 * n_elements) ** 0.5) / 2
            if abs(block_size_f - round(block_size_f)) > 1e-6:
                logging.error("OFTv2: Could not determine integer block_size for %s. n_elements=%s is invalid.", key, n_elements)
                return weight
            block_size = int(round(block_size_f))

            # comfy/lora.py passes original_weights (backup dict), not a tensor
            base_weight = original_weight if isinstance(original_weight, torch.Tensor) else weight
            out_features, *in_dims_tuple = base_weight.shape
            in_features = math.prod(in_dims_tuple)

            if in_features % block_size != 0:
                logging.warning("OFTv2: in_features (%s) not divisible by block_size (%s) for %s.", in_features, block_size, key)
                return weight

            r_actual = in_features // block_size
            block_share = r_loaded == 1
            if not block_share and r_loaded != r_actual:
                logging.error("OFTv2: Mismatch in number of blocks for %s. Loaded: %s, Expected: %s.", key, r_loaded, r_actual)
                return weight

            util = OFTRotationUtil(oft_r_weight_processed, block_size, scaled_oft=is_scaled)
            orth_rotate = util.get_rotation_matrix()

            I = torch.eye(block_size, device=orth_rotate.device, dtype=orth_rotate.dtype)
            rotation_matrix_for_weight = orth_rotate if base_weight.dim() == 4 else orth_rotate.transpose(-1, -2)
            diff_matrix = rotation_matrix_for_weight - (I.unsqueeze(0) if block_share else I)

            w_reshaped = base_weight.view(out_features, r_actual, block_size).to(intermediate_dtype)
            if block_share:
                w_diff_reshaped = torch.einsum("ork, kc -> orc", w_reshaped, diff_matrix.squeeze(0))
            else:
                w_diff_reshaped = torch.einsum("ork, rkc -> orc", w_reshaped, diff_matrix)

            lora_diff = w_diff_reshaped.reshape(base_weight.shape)
            if dora_scale is not None:
                weight = weight_decompose(dora_scale, weight, lora_diff, 1.0, strength, intermediate_dtype, function)
            else:
                weight += function((lora_diff * strength).type(weight.dtype))
        except comfy.model_management.OOM_EXCEPTION:
            raise
        except Exception as e:
            logging.error("ERROR %s %s %s", self.name, key, e)

        return weight


def _apply_block_rotation_and_rescale(
    weight: torch.Tensor,
    r: torch.Tensor,
    rescale: Optional[torch.Tensor],
    alpha,
    dora_scale: Optional[torch.Tensor],
    strength: float,
    intermediate_dtype: torch.dtype,
    function,
) -> torch.Tensor:
    block_num, block_size, _ = r.shape
    w = weight.to(dtype=intermediate_dtype)
    merged = torch.einsum(
        "k n m, k n ... -> k m ...",
        r.to(dtype=intermediate_dtype),
        w.view(block_num, block_size, *w.shape[1:]),
    ).view(-1, *w.shape[1:])
    if rescale is not None:
        scale = comfy.model_management.cast_to_device(rescale, weight.device, intermediate_dtype)
        merged = merged * scale.reshape(-1, *([1] * (weight.ndim - 1)))
    lora_diff = merged - w
    if dora_scale is not None:
        return weight_decompose(
            dora_scale,
            weight,
            lora_diff,
            1.0 if alpha is None else alpha,
            strength,
            intermediate_dtype,
            function,
        )
    weight += function((strength * lora_diff).type(weight.dtype))
    return weight


class OFTDiagAdapter(WeightAdapterBase):
    """Adapter for legacy LyCORIS Diag-OFT weights (.oft_diag storing rotation matrices directly)."""

    name = "oft_diag"

    def __init__(self, loaded_keys: set[str], weights: tuple):
        self.loaded_keys = loaded_keys
        self.weights = weights

    @classmethod
    def load(
        cls,
        x: str,
        lora: dict[str, torch.Tensor],
        alpha: float,
        dora_scale: torch.Tensor,
        loaded_keys: Optional[set[str]] = None,
    ) -> Optional["OFTDiagAdapter"]:
        if loaded_keys is None:
            loaded_keys = set()
        diag_name = f"{x}.oft_diag"
        if diag_name not in lora:
            return None

        diag = lora[diag_name]
        if diag.ndim != 3:
            return None
        loaded_keys.add(diag_name)

        rescale = None
        rescale_name = f"{x}.rescale"
        if rescale_name in lora:
            rescale = lora[rescale_name]
            loaded_keys.add(rescale_name)

        return cls(loaded_keys, (diag, rescale, alpha, dora_scale))

    def calculate_weight(
        self,
        weight,
        key,
        strength,
        strength_model,
        offset,
        function,
        intermediate_dtype=torch.float32,
        original_weight=None,
    ):
        if strength == 0.0:
            return weight

        diag, rescale, alpha, dora_scale = self.weights
        try:
            r = comfy.model_management.cast_to_device(diag, weight.device, intermediate_dtype)
            block_num, block_size, _ = r.shape
            if weight.shape[0] != block_num * block_size:
                logging.error(
                    "OFTDiag: shape mismatch for %s. out_features=%s, blocks=%sx%s",
                    key,
                    weight.shape[0],
                    block_num,
                    block_size,
                )
                return weight
            return _apply_block_rotation_and_rescale(
                weight, r, rescale, alpha, dora_scale, strength, intermediate_dtype, function
            )
        except comfy.model_management.OOM_EXCEPTION:
            raise
        except Exception as e:
            logging.error("ERROR %s %s %s", self.name, key, e)
        return weight


class RescaledOFTAdapter(WeightAdapterBase):
    """Wrapper for 3D .oft_blocks with .rescale so rescale is applied after block rotation."""

    name = "oft"

    def __init__(self, loaded_keys: set[str], weights: tuple):
        self.loaded_keys = loaded_keys
        self.weights = weights

    def calculate_weight(
        self,
        weight,
        key,
        strength,
        strength_model,
        offset,
        function,
        intermediate_dtype=torch.float32,
        original_weight=None,
    ):
        if strength == 0.0:
            return weight

        blocks, rescale, alpha, dora_scale = self.weights
        constraint = 0 if alpha is None else alpha
        try:
            blocks = comfy.model_management.cast_to_device(blocks, weight.device, intermediate_dtype)
            _, block_size, _ = blocks.shape
            I = torch.eye(block_size, device=blocks.device, dtype=blocks.dtype)
            q = blocks - blocks.transpose(1, 2)
            normed_q = q
            if constraint > 0:
                q_norm = torch.norm(q) + 1e-8
                if q_norm > constraint:
                    normed_q = q * constraint / q_norm
            r = (I + normed_q) @ (I - normed_q).float().inverse()
            return _apply_block_rotation_and_rescale(
                weight, r, rescale, alpha, dora_scale, strength, intermediate_dtype, function
            )
        except comfy.model_management.OOM_EXCEPTION:
            raise
        except Exception as e:
            logging.error("ERROR %s %s %s", self.name, key, e)
        return weight


def install_oft_adapters():
    """Register OFTv2Adapter and OFTDiagAdapter idempotently into comfy.weight_adapter.adapters."""
    for adapter_cls in (OFTv2Adapter, OFTDiagAdapter):
        if adapter_cls not in comfy.weight_adapter.adapters:
            comfy.weight_adapter.adapters.append(adapter_cls)


def sanitize_oft_boft_patches(patcher):
    """Fix BOFT alpha=None / Conv2d 2D rescale shapes and apply rescale for 3D OFT patches."""
    if patcher is None or not getattr(patcher, "patches", None):
        return
    model_sd = None
    for key, patch_list in patcher.patches.items():
        for i, entry in enumerate(patch_list):
            adapter = entry[1]
            if isinstance(adapter, BOFTAdapter):
                blocks, rescale, alpha, dora_scale = adapter.weights
                changed = False
                if alpha is None:
                    alpha = 0
                    changed = True
                if rescale is not None and rescale.ndim == 2:
                    if model_sd is None:
                        model_sd = patcher.model.state_dict()
                    target_weight = model_sd.get(key)
                    if target_weight is not None and target_weight.ndim != rescale.ndim and rescale.numel() == target_weight.shape[0]:
                        rescale = rescale.reshape(-1, *([1] * (target_weight.ndim - 1)))
                        changed = True
                if changed:
                    new_adapter = type(adapter)(adapter.loaded_keys, (blocks, rescale, alpha, dora_scale))
                    patch_list[i] = (entry[0], new_adapter, *entry[2:])
            elif isinstance(adapter, OFTAdapter) and not isinstance(adapter, RescaledOFTAdapter):
                _, rescale, _, _ = adapter.weights
                if rescale is not None:
                    new_adapter = RescaledOFTAdapter(adapter.loaded_keys, adapter.weights)
                    patch_list[i] = (entry[0], new_adapter, *entry[2:])
