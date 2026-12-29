"""Zero-patch dynamic instance-level Pipeline Parallel runtime for standalone LLM Text Encoders.

Installs instance-bound method wrappers onto sharded TE backbones and wrappers
(``Llama2_``, ``Qwen35Transformer`` / ``Qwen35``, ``Gemma4Transformer`` / ``Gemma4Base``,
``MuseGlimmerModel`` / ``MuseGlimmer``) without modifying ``comfy/text_encoders/*``.

Design invariants:
- Single-GPU TEs never run any code in this module (0 overhead, 100% verbatim upstream).
- Exact ``type(kv)`` is preserved for ``FixedKV`` / ``FixedKVCache`` / ``LinearKV`` /
  ``RingKV`` / ``MuseRingKV`` (never subclassed, because ``Llama2_.forward`` checks
  ``type(past_kv) is FixedKV``).
- Upstream ``Qwen35._generate_mtp`` (290 lines) is NOT duplicated; PP routing is achieved via
  ``wrapper.mtp.forward`` and per-cache ``kv.cast`` instance wrappers plus disabling
  ``graph_dynamic_vbar_blocks`` and ``prefetch_dynamic_vbars`` while PP is active.
- ``detach_te_pp_runtime`` restores ``__dict__`` cleanly; double-attach is idempotent via
  ``backbone._pp_restore_state``.
"""

from __future__ import annotations

import contextlib
import importlib
import types
from typing import Any

import torch
import torch.nn as nn

import comfy.model_management
import comfy.model_prefetch
import comfy_kitchen
import comfy.text_encoders.llama as llama_mod
from comfy.text_encoders.llama import (
    BaseGenerate,
    BaseQwen3,
    FixedKV,
    FixedKVCache,
    FixedKVState,
    KVCacheModel,
    Llama2_,
    SPEC_ROWS,
    VerifyTree,
    get_graph_owner,
)


# ---------------------------------------------------------------------------
# 1. Core PP transfer / CUDA context / epilogue / logits helpers
# ---------------------------------------------------------------------------


def _pp_cuda_ctx(device: Any, pp_active: bool):
    if (
        pp_active
        and isinstance(device, torch.device)
        and device.type == "cuda"
        and torch.cuda.is_initialized()
        and torch.cuda.is_available()
    ):
        return comfy.model_management.cuda_device_context(device)
    return contextlib.nullcontext()


def _pp_get_layer_devices(model: Any):
    devs = getattr(model, "_pp_layer_devices", None)
    return devs if devs else None


def _pp_transfer(model: Any, tensor: Any, target_device: torch.device, *, non_blocking: bool = True, tag: str | None = None):
    if tensor is None:
        return None
    hook = getattr(model, "_pp_transfer_hook", None)
    if hook is not None:
        return hook(tensor, target_device, tag)
    if tensor.device == target_device:
        return tensor
    return tensor.to(target_device, non_blocking=non_blocking)


def _pp_move_freqs_cis(model: Any, freqs_cis: Any, target_device: torch.device, cache: dict | None = None):
    if freqs_cis is None:
        return None
    if cache is not None and target_device in cache:
        return cache[target_device]
    if torch.is_tensor(freqs_cis):
        moved = _pp_transfer(model, freqs_cis, target_device, tag="freqs_cis")
    elif isinstance(freqs_cis, tuple):
        moved = tuple(
            _pp_transfer(model, t, target_device, tag="freqs_cis") if torch.is_tensor(t) else t
            for t in freqs_cis
        )
    elif isinstance(freqs_cis, list):
        moved = [_pp_move_freqs_cis(model, item, target_device) for item in freqs_cis]
    else:
        moved = freqs_cis
    if cache is not None:
        cache[target_device] = moved
    return moved


def _pp_gather_device(num_layers: int, is_all_layers: bool, epilogue_dev: torch.device) -> torch.device:
    # For "all" on 48+ layers, gather taps onto pinned CPU to prevent 2x VRAM peak on d_{K-1}.
    if is_all_layers and num_layers >= 48:
        return torch.device("cpu")
    return epilogue_dev


def _pp_move_to_gather(model: Any, tensor: Any, gather_dev: torch.device):
    if tensor is None:
        return None
    hook = getattr(model, "_pp_transfer_hook", None)
    if hook is not None:
        return hook(tensor, gather_dev, "intermediate_gather")
    if tensor.device == gather_dev:
        return tensor
    if gather_dev.type == "cpu" and tensor.device.type == "cuda":
        try:
            pinned = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True)
            pinned.copy_(tensor, non_blocking=True)
            return pinned
        except RuntimeError:
            pass
    return tensor.to(gather_dev, non_blocking=True)


def _pp_apply_norm_on_epilogue(model: Any, norm: nn.Module | None, tensor: Any, epilogue_dev: torch.device):
    if norm is None or tensor is None:
        return tensor
    hook = getattr(model, "_pp_transfer_hook", None)
    if hook is not None:
        t = _pp_transfer(model, tensor, epilogue_dev, tag="intermediate_norm_in")
        return norm(t)
    if tensor.device == epilogue_dev:
        return norm(tensor)
    if tensor.device.type == "cpu" and tensor.ndim == 4 and epilogue_dev.type != "cpu":
        out = torch.empty_like(tensor)
        for idx in range(tensor.shape[1]):
            sl = tensor[:, idx].to(epilogue_dev, non_blocking=True)
            out[:, idx].copy_(norm(sl).to("cpu", non_blocking=True))
        return out
    return norm(tensor.to(epilogue_dev, non_blocking=True))


def _pp_prepare_logits_input(model: Any, module: Any, inp: torch.Tensor, *, is_epilogue: bool):
    entry_dev = getattr(model, "_pp_entry_device", None)
    epilogue_dev = getattr(model, "_pp_epilogue_device", None)
    pp_devs = _pp_get_layer_devices(model)
    if entry_dev is None and pp_devs:
        entry_dev = pp_devs[0]
    if epilogue_dev is None and pp_devs:
        epilogue_dev = pp_devs[-1]
    hook = getattr(model, "_pp_transfer_hook", None)
    if hook is not None:
        target_dev = epilogue_dev if is_epilogue else entry_dev
        if target_dev is not None:
            inp = hook(inp, target_dev, "logits_input_lm_head" if is_epilogue else "logits_input_embed")
        exec_dev = target_dev if target_dev is not None else inp.device
        return inp, entry_dev, exec_dev

    weight = getattr(module, "weight", None)
    target_dev = weight.device if isinstance(weight, torch.Tensor) else None
    if target_dev is not None and target_dev.type not in ("meta", "cpu") and inp.device != target_dev:
        inp = inp.to(target_dev, non_blocking=True)
    return inp, (entry_dev if entry_dev is not None else inp.device), inp.device


def _pp_finish_logits_output(model: Any, logits: torch.Tensor, return_dev: torch.device | None):
    if return_dev is None:
        return logits
    hook = getattr(model, "_pp_transfer_hook", None)
    if hook is not None:
        return hook(logits, return_dev, "logits_output")
    if logits.device != return_dev and return_dev.type != "meta":
        return logits.to(return_dev, non_blocking=True)
    return logits


# ---------------------------------------------------------------------------
# 2. VerifyTree per-device mirror & _PPKVCacheModel
# ---------------------------------------------------------------------------


def _install_verify_tree_update_sync(tree: Any) -> None:
    """Lazily wrap ``tree.update`` on this VerifyTree instance so all device views stay synced."""
    if getattr(tree, "_pp_update_wrapped", False):
        return
    orig_update = tree.update

    def _synced_update(spec):
        res = orig_update(spec)
        views = getattr(tree, "_pp_device_views", None)
        if views:
            for view in views.values():
                view.sync_from(tree)
        return res

    tree.update = _synced_update
    tree._pp_update_wrapped = True


class _VerifyTreeDeviceView:
    """Per-device mirror of VerifyTree.mask / positions for PP-sharded KV caches."""

    def __init__(self, root: Any, device: torch.device | str):
        self._root = root
        self.device = torch.device(device) if isinstance(device, str) else device
        self.mask = None
        self.positions = None
        if not hasattr(root, "_pp_device_views"):
            root._pp_device_views = {}
        _install_verify_tree_update_sync(root)
        self.sync_from(root)

    def sync_from(self, root: Any) -> None:
        self.rows = root.rows
        self.parent = root.parent
        self.children = root.children
        self.depth = root.depth
        self.chain = root.chain
        self.fanout = root.fanout
        self.ctl = root.ctl
        mask = root.mask.to(self.device) if root.mask.device != self.device else root.mask
        if self.mask is None:
            self.mask = mask.clone() if mask is root.mask else mask
        else:
            self.mask.copy_(mask)
        positions = root.positions.to(self.device) if root.positions.device != self.device else root.positions
        if self.positions is None:
            self.positions = positions.clone() if positions is root.positions else positions
        else:
            self.positions.copy_(positions)


def verify_tree_for_device(tree: Any, device: torch.device | str | None):
    """Return *tree* or a synced ``_VerifyTreeDeviceView`` resident on *device*."""
    if tree is None or device is None:
        return tree
    target = torch.device(device) if isinstance(device, str) else device
    tree_dev = torch.device(tree.device) if isinstance(tree.device, str) else tree.device
    if target == tree_dev:
        return tree
    views = getattr(tree, "_pp_device_views", None)
    if views is None:
        views = {}
        tree._pp_device_views = views
    _install_verify_tree_update_sync(tree)
    view = views.get(target)
    if view is None:
        view = _VerifyTreeDeviceView(tree, target)
        views[target] = view
    return view


def _pp_set_verification_tree(cache_model: KVCacheModel, tree: Any) -> None:
    for cache in cache_model.caches:
        if tree is None:
            cache.set_verification_tree(None)
            continue
        dev = None
        if hasattr(cache, "position") and torch.is_tensor(cache.position):
            dev = cache.position.device
        elif hasattr(cache, "ctl") and torch.is_tensor(cache.ctl):
            dev = cache.ctl.device
        cache.set_verification_tree(verify_tree_for_device(tree, dev) if dev is not None else tree)


class _PPKVCacheModel(KVCacheModel):
    """``KVCacheModel`` subclass routing ``VerifyTree`` per shard device."""

    def set_verification_tree(self, tree: Any) -> None:
        _pp_set_verification_tree(self, tree)

    def load(self, state: Any, device: torch.device):
        model = super().load(state, device)
        if not isinstance(model, _PPKVCacheModel):
            model.set_verification_tree = types.MethodType(_pp_set_verification_tree, model)
        return model


def _wrap_pp_kv_cast(kv: Any, alloc_dev: torch.device, stage_dev: torch.device):
    """Instance-wrap ``kv.cast(req_dev)`` -> ``orig_cast(alloc_dev)`` under ``_pp_cuda_ctx``.

    Preserves exact ``type(kv)`` (never subclasses ``FixedKV`` / ``LinearKV``).
    Enters ``_pp_cuda_ctx(stage_dev)`` only around ``__enter__`` and ``__exit__`` so holding
    multiple KVs open in a ``contextlib.ExitStack`` across shards never leaks ``current_device``.
    """
    orig_cast = kv.cast

    @contextlib.contextmanager
    def _pp_kv_cast(_req_device):
        cm = orig_cast(alloc_dev)
        with _pp_cuda_ctx(stage_dev, True):
            cm.__enter__()
        try:
            yield
        except BaseException as exc:
            with _pp_cuda_ctx(stage_dev, True):
                suppressed = cm.__exit__(type(exc), exc, exc.__traceback__)
            if not suppressed:
                raise
        else:
            with _pp_cuda_ctx(stage_dev, True):
                cm.__exit__(None, None, None)

    kv._pp_alloc_device = alloc_dev
    kv._pp_device = stage_dev
    kv.cast = _pp_kv_cast
    return kv


# ---------------------------------------------------------------------------
# 3. Llama2_ / Qwen35Transformer PP runtime methods
# ---------------------------------------------------------------------------


def _pp_llama2_init_kv_cache(self, batch, capacity, device, dtype):
    pp_devices = _pp_get_layer_devices(self)
    if pp_devices is None:
        return Llama2_.init_kv_cache(self, batch, capacity, device, dtype)

    caches = []
    flash = getattr(comfy_kitchen, "flash_attention_decode_is_available", None)
    use_mock = getattr(self, "_pp_transfer_hook", None) is not None
    shared_by_dev = {}
    flash_state_by_dev = {}
    for i in range(self.config.num_hidden_layers):
        layer_dev = pp_devices[i]
        alloc_dev = device if use_mock else layer_dev
        if layer_dev not in shared_by_dev:
            shared_by_dev[layer_dev] = FixedKVState.shared(batch, alloc_dev)
        flash_kv = self.fixed_kv and flash is not None and flash(alloc_dev)
        if flash_kv:
            state = flash_state_by_dev.get(layer_dev)
            if state is None:
                pos = torch.empty((batch,), device=alloc_dev, dtype=torch.int64)
                seqlen = torch.zeros((batch,), device=alloc_dev, dtype=torch.int32)
                state = (pos, seqlen)
                flash_state_by_dev[layer_dev] = state
            pos, seqlen = state
            key = torch.empty((batch, capacity, self.config.num_key_value_heads, self.config.head_dim), device=alloc_dev, dtype=dtype)
            value = torch.empty_like(key)
            kv = FixedKV(key, value, 0, pos, seqlen)
            kv._pp_device = layer_dev
            caches.append(kv)
        else:
            key = torch.empty((batch, self.config.num_key_value_heads, capacity, self.config.head_dim), device=alloc_dev, dtype=dtype)
            caches.append((key, torch.empty_like(key), 0))
    self._pp_kv_shared_by_dev = shared_by_dev
    return caches


def _pp_llama2_forward(
    self,
    x,
    attention_mask=None,
    embeds=None,
    num_tokens=None,
    intermediate_output=None,
    final_layer_norm_intermediate=True,
    dtype=None,
    position_ids=None,
    embeds_info=[],
    past_key_values=None,
    input_ids=None,
    deepstack_embeds=None,
    visual_pos_masks=None,
    decode_buffers=None,
    freqs_cis=None,
    graph_owners=None,
):
    pp_devices = _pp_get_layer_devices(self)
    if pp_devices is None:
        return Llama2_.forward(
            self,
            x,
            attention_mask=attention_mask,
            embeds=embeds,
            num_tokens=num_tokens,
            intermediate_output=intermediate_output,
            final_layer_norm_intermediate=final_layer_norm_intermediate,
            dtype=dtype,
            position_ids=position_ids,
            embeds_info=embeds_info,
            past_key_values=past_key_values,
            input_ids=input_ids,
            deepstack_embeds=deepstack_embeds,
            visual_pos_masks=visual_pos_masks,
            decode_buffers=decode_buffers,
            freqs_cis=freqs_cis,
            graph_owners=graph_owners,
        )

    if embeds is not None:
        x = embeds
    else:
        x = self.embed_tokens(x, out_dtype=dtype)

    seq_len = x.shape[1]
    past_len = 0
    if past_key_values is not None and len(past_key_values) > 0:
        past_len = self.get_past_len(past_key_values)
    fixed_kv = past_key_values is not None and len(past_key_values) > 0 and isinstance(past_key_values[0], FixedKV)
    fixed_kv_decode = fixed_kv and past_len > 0 and seq_len == 1
    if fixed_kv_decode:
        attention_mask = None

    if freqs_cis is None:
        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + seq_len, device=x.device).unsqueeze(0)
        freqs_cis = self.compute_freqs_cis(position_ids, x.device)

    mask = None
    if attention_mask is not None:
        mask = 1.0 - attention_mask.to(x.dtype).reshape((attention_mask.shape[0], 1, -1, attention_mask.shape[-1])).expand(
            attention_mask.shape[0], 1, seq_len, attention_mask.shape[-1]
        )
        mask = mask.masked_fill(mask.to(torch.bool), torch.finfo(x.dtype).min / 4)

    spec_decode = fixed_kv and any(isinstance(kv, FixedKVState) for kv in past_key_values) and 2 <= seq_len <= SPEC_ROWS and past_len > 0 and attention_mask is None
    if seq_len > 1 and not spec_decode:
        causal_mask = torch.empty(past_len + seq_len, past_len + seq_len, dtype=x.dtype, device=x.device).fill_(torch.finfo(x.dtype).min / 4).triu_(1)
        if mask is not None:
            mask += causal_mask
        else:
            mask = causal_mask

    transfer_hook = getattr(self, "_pp_transfer_hook", None)
    entry_device = getattr(self, "_pp_entry_device", None) or pp_devices[0]
    epilogue_device = getattr(self, "_pp_epilogue_device", None) or pp_devices[-1]
    cur_stage_dev = pp_devices[0] if transfer_hook is not None else x.device

    optimized_attention = llama_mod.optimized_attention_for_device(cur_stage_dev, mask=mask is not None, small_input=True)

    intermediate = None
    all_intermediate = None
    only_layers = None
    if intermediate_output is not None:
        if isinstance(intermediate_output, list):
            all_intermediate = []
            only_layers = set(intermediate_output)
        elif intermediate_output == "all":
            all_intermediate = []
            intermediate_output = None
        elif intermediate_output < 0:
            intermediate_output = len(self.layers) + intermediate_output

    freqs_cis_cache = {cur_stage_dev: freqs_cis}
    mask_cache = {cur_stage_dev: mask} if mask is not None else None
    visual_pos_masks_cache = {cur_stage_dev: visual_pos_masks} if visual_pos_masks is not None else None
    gather_dev = _pp_gather_device(len(self.layers), only_layers is None, epilogue_device)
    prepared_fixed_kv = set()

    prefetch_modules = (
        [(layer, kv.storage) if kv.storage is not None else layer for layer, kv in zip(self.layers, past_key_values)]
        if fixed_kv else list(self.layers)
    )
    prefetch_queue = comfy.model_prefetch.make_prefetch_queue(
        prefetch_modules, x.device, {"prefetch_dynamic_vbars": False}
    )
    next_key_values = list(past_key_values) if past_key_values is not None else []
    i = -1
    for i, layer in enumerate(self.layers):
        layer_dev = pp_devices[i]
        need_hop = (layer_dev != cur_stage_dev) or (transfer_hook is None and x.device != layer_dev)
        if need_hop:
            x = _pp_transfer(self, x, layer_dev, tag="x")
            if mask is not None:
                if layer_dev not in mask_cache:
                    base_mask = mask_cache[entry_device] if entry_device in mask_cache else mask
                    mask_cache[layer_dev] = _pp_transfer(self, base_mask, layer_dev, tag="mask")
                mask = mask_cache[layer_dev]
            base_freqs = freqs_cis_cache[entry_device] if entry_device in freqs_cis_cache else freqs_cis
            freqs_cis = _pp_move_freqs_cis(self, base_freqs, layer_dev, cache=freqs_cis_cache)
            optimized_attention = llama_mod.optimized_attention_for_device(layer_dev, mask=mask is not None, small_input=True)
            cur_stage_dev = layer_dev

        if all_intermediate is not None:
            if only_layers is None or (i in only_layers):
                with comfy.model_prefetch.pause_malloc_graph():
                    tap = _pp_move_to_gather(self, x.unsqueeze(1).clone(), gather_dev)
                    all_intermediate.append(tap)

        past_kv = None
        if past_key_values is not None:
            past_kv = past_key_values[i] if len(past_key_values) > 0 else []

        if fixed_kv and type(past_kv) is not FixedKV:
            past_kv.prepare(seq_len)

        def core():
            nonlocal x
            # Plain FixedKV shares GPU counters per shard device; prepare once per distinct position buffer.
            if type(past_kv) is FixedKV and id(past_kv.position) not in prepared_fixed_kv:
                past_kv.prepare(seq_len)
                prepared_fixed_kv.add(id(past_kv.position))
            with _pp_cuda_ctx(cur_stage_dev, True):
                with past_kv.cast(x.device) if fixed_kv else contextlib.nullcontext():
                    output, current_kv = layer(
                        x=x,
                        attention_mask=mask,
                        freqs_cis=freqs_cis,
                        optimized_attention=optimized_attention,
                        past_key_value=past_kv,
                    )
            x = output
            if next_key_values:
                next_key_values[i] = current_kv

        comfy.model_prefetch.prefetch_queue_pop(
            prefetch_queue, x.device, get_graph_owner(layer, graph_owners), x.dtype,
            core=core, enable_graph=False, malloc_scope="block",
        )
        if fixed_kv:
            next_key_values[i].advance(seq_len)

        if deepstack_embeds is not None and i < len(deepstack_embeds):
            if cur_stage_dev not in visual_pos_masks_cache:
                visual_pos_masks_cache[cur_stage_dev] = _pp_transfer(self, visual_pos_masks, cur_stage_dev, tag="visual_pos_masks")
            vpm = visual_pos_masks_cache[cur_stage_dev]
            ds_i = deepstack_embeds[i]
            if cur_stage_dev != entry_device or (transfer_hook is None and ds_i.device != cur_stage_dev):
                ds_i = _pp_transfer(self, ds_i, cur_stage_dev, tag="deepstack_embeds")
            x[vpm] = x[vpm] + ds_i.to(x)

        if i == intermediate_output:
            intermediate = x.clone()

    comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, None, malloc_scope="block")

    if epilogue_device != cur_stage_dev or (transfer_hook is None and x.device != epilogue_device):
        x = _pp_transfer(self, x, epilogue_device, tag="epilogue_x")
        cur_stage_dev = epilogue_device

    if only_layers is not None and (i + 1) in only_layers:
        tap = _pp_move_to_gather(self, x.unsqueeze(1).clone(), gather_dev)
        all_intermediate.append(tap)

    if self.norm is not None:
        with _pp_cuda_ctx(epilogue_device, True):
            x = self.norm(x)

    if all_intermediate is not None and only_layers is None:
        tap = _pp_move_to_gather(self, x.unsqueeze(1).clone(), gather_dev)
        all_intermediate.append(tap)

    if all_intermediate is not None:
        intermediate = torch.cat(all_intermediate, dim=1)
        all_intermediate = None

    if intermediate is not None and final_layer_norm_intermediate and self.norm is not None:
        with _pp_cuda_ctx(epilogue_device, True):
            intermediate = _pp_apply_norm_on_epilogue(self, self.norm, intermediate, epilogue_device)

    if entry_device != cur_stage_dev or (transfer_hook is None and x.device != entry_device):
        x = _pp_transfer(self, x, entry_device, tag="return_x")
    if intermediate is not None and (transfer_hook is not None or intermediate.device != entry_device):
        intermediate = _pp_transfer(self, intermediate, entry_device, tag="return_intermediate")

    if next_key_values:
        return x, intermediate, next_key_values
    return x, intermediate


# ---------------------------------------------------------------------------
# 4. Qwen35 wrapper PP runtime methods (0 duplication of _generate_mtp)
# ---------------------------------------------------------------------------


def _pp_qwen35_prefill(self, embeds, past_key_values, position_ids=None, **kwargs):
    from comfy.text_encoders.qwen35 import LinearKV

    if past_key_values[0].index == 0:
        return BaseGenerate.prefill(self, embeds, past_key_values, position_ids, **kwargs)
    kwargs.pop("decode_buffers", None)
    start = 0
    result = None
    try:
        while start < embeds.shape[1]:
            size = next(s for s in (SPEC_ROWS, 4, 1) if start + s <= embeds.shape[1])
            spec = []
            for _ in range(size - 1):
                spec = [spec]
            tree = VerifyTree(spec, size, embeds.device) if size > 1 else None
            for kv in past_key_values:
                if tree is None:
                    kv.set_verification_tree(None)
                else:
                    kv_dev = kv.ctl.device if isinstance(kv, LinearKV) else kv.position.device
                    kv.set_verification_tree(verify_tree_for_device(tree, kv_dev))
            positions = position_ids[..., start:start + size] if position_ids is not None else None
            result = BaseGenerate.prefill(self, embeds[:, start:start + size], past_key_values, positions, **kwargs)
            start += size
    finally:
        for kv in past_key_values:
            kv.set_verification_tree(None)
    return result


def _pp_qwen35_init_kv_cache(self, batch, max_cache_len, device, execution_dtype, mtp=False):
    from comfy.text_encoders.qwen35 import LinearKV, Qwen35

    pp_devices = _pp_get_layer_devices(self.model)
    if pp_devices is None:
        return Qwen35.init_kv_cache(self, batch, max_cache_len, device, execution_dtype, mtp=mtp)

    use_mock = getattr(self.model, "_pp_transfer_hook", None) is not None
    model_config = self.model.config
    layers = self.model.layers

    past_key_values = []
    shared_by_dev = {}
    tracker_by_dev = {}
    for idx, layer in enumerate(layers):
        layer_dev = pp_devices[idx]
        alloc_dev = device if use_mock else layer_dev
        if layer.layer_type == "linear_attention":
            tracker = tracker_by_dev.get(layer_dev)
            if tracker is None:
                tracker = LinearKV.deferred_tracker(alloc_dev)
                tracker_by_dev[layer_dev] = tracker
            recurrent_state = torch.zeros(
                [batch, model_config.linear_num_value_heads, model_config.linear_key_head_dim, model_config.linear_value_head_dim],
                device="meta", dtype=torch.float32,
            )
            conv_dim = (
                model_config.linear_num_key_heads * model_config.linear_key_head_dim * 2
                + model_config.linear_num_value_heads * model_config.linear_value_head_dim
            )
            conv_state = torch.zeros(
                [batch, conv_dim, model_config.conv_kernel_size - 1],
                device="meta", dtype=execution_dtype,
            )
            kv = LinearKV(conv_state, recurrent_state, 0, None, None)
            kv.qkv_buf, kv.proj_buf, kv.gates_buf, kv.sumsq_buf = comfy_kitchen.gated_delta_deferred_buffers(
                batch, conv_dim, model_config.linear_num_value_heads, model_config.linear_num_key_heads,
                execution_dtype, "meta",
            )
            kv.ctl, kv.ctl_tracker = tracker["ctl"], tracker
            _wrap_pp_kv_cast(kv, alloc_dev, layer_dev)
            past_key_values.append(kv)
        else:
            shared = shared_by_dev.setdefault(layer_dev, {})
            kv = layer.self_attn.init_kv_cache(batch, max_cache_len, alloc_dev, execution_dtype, shared, storage_device="meta")
            _wrap_pp_kv_cast(kv, alloc_dev, layer_dev)
            past_key_values.append(kv)

    extra = []
    if mtp:
        mtp_stage_dev = getattr(self.model, "_pp_epilogue_device", None) or pp_devices[-1]
        mtp_alloc_dev = device if use_mock else mtp_stage_dev
        mtp_kv = self.mtp.layers[0].self_attn.init_kv_cache(
            batch, max_cache_len, mtp_alloc_dev, execution_dtype, {}, storage_device="meta"
        )
        _wrap_pp_kv_cast(mtp_kv, mtp_alloc_dev, mtp_stage_dev)
        extra = [mtp_kv]

    return _PPKVCacheModel(past_key_values, extra)


# ---------------------------------------------------------------------------
# 5. Gemma4Transformer / Gemma4Base PP runtime methods
# ---------------------------------------------------------------------------


def _pp_gemma4_forward(
    self,
    x,
    attention_mask=None,
    embeds=None,
    num_tokens=None,
    intermediate_output=None,
    final_layer_norm_intermediate=True,
    dtype=None,
    position_ids=None,
    embeds_info=None,
    past_key_values=None,
    input_ids=None,
):
    from comfy.text_encoders.gemma4 import Gemma4Transformer, _fixed_kv_decode_mask

    pp_devices = _pp_get_layer_devices(self)
    if pp_devices is None:
        return Gemma4Transformer.forward(
            self,
            x,
            attention_mask=attention_mask,
            embeds=embeds,
            num_tokens=num_tokens,
            intermediate_output=intermediate_output,
            final_layer_norm_intermediate=final_layer_norm_intermediate,
            dtype=dtype,
            position_ids=position_ids,
            embeds_info=embeds_info,
            past_key_values=past_key_values,
            input_ids=input_ids,
        )

    if embeds is not None:
        x = embeds
    else:
        x = self.embed_tokens(x, out_dtype=dtype)

    seq_len = x.shape[1]
    past_len = 0
    if past_key_values is not None and len(past_key_values) > 0:
        past_len = self.get_past_len(past_key_values)

    if position_ids is None:
        position_ids = torch.arange(past_len, past_len + seq_len, device=x.device).unsqueeze(0)

    freqs_cis = self.compute_freqs_cis(position_ids, x.device, dtype=x.dtype)

    mask = None
    min_val = torch.finfo(x.dtype).min
    if attention_mask is not None:
        mask = 1.0 - attention_mask.to(x.dtype).reshape((attention_mask.shape[0], 1, -1, attention_mask.shape[-1])).expand(
            attention_mask.shape[0], 1, seq_len, attention_mask.shape[-1]
        )
        mask = mask.masked_fill(mask.to(torch.bool), min_val)

    if seq_len > 1:
        causal_mask = torch.zeros(past_len + seq_len, past_len + seq_len, dtype=x.dtype, device=x.device)
        causal_mask.masked_fill_(torch.ones_like(causal_mask, dtype=torch.bool).triu_(1), min_val)
        mask = mask + causal_mask if mask is not None else causal_mask

        if self.config.vision_bidirectional and past_len == 0 and embeds_info:
            block_ids = torch.full((seq_len,), -1, dtype=torch.long, device=x.device)
            group = 0
            for info in embeds_info:
                if info.get("type") == "image":
                    start = info["index"]
                    block_ids[start:start + info["size"]] = group
                    group += 1
            if group > 0:
                same_block = (block_ids[:, None] == block_ids[None, :]) & (block_ids[:, None] >= 0)
                mask = mask.masked_fill(same_block, 0.0)

    per_layer_inputs = None
    if self.hidden_size_per_layer_input:
        num_layers = self.config.num_hidden_layers
        hpl = self.hidden_size_per_layer_input
        per_layer_proj = self.per_layer_model_projection(x) * (1.0 / (self.config.hidden_size ** 0.5))
        per_layer_proj = self.per_layer_projection_norm(per_layer_proj.reshape(*x.shape[:-1], num_layers, hpl))
        if input_ids is not None and input_ids.shape[1] == x.shape[1]:
            per_layer_emb = self.embed_tokens_per_layer(input_ids).reshape(*input_ids.shape, num_layers, hpl)
            per_layer_inputs = (per_layer_proj + per_layer_emb) * (0.5 ** 0.5)
        else:
            per_layer_inputs = per_layer_proj

    transfer_hook = getattr(self, "_pp_transfer_hook", None)
    entry_device = getattr(self, "_pp_entry_device", None) or pp_devices[0]
    epilogue_device = getattr(self, "_pp_epilogue_device", None) or pp_devices[-1]
    cur_stage_dev = pp_devices[0] if transfer_hook is not None else x.device

    num_kv_shared = self.config.num_kv_shared_layers
    first_kv_shared = self.config.num_hidden_layers - num_kv_shared if num_kv_shared > 0 else self.config.num_hidden_layers
    shared_sliding_kv = None
    shared_global_kv = None
    shared_sliding_by_dev = {}
    shared_global_by_dev = {}
    shared_decode_kv_by_dev = {}
    share_source = {}
    if num_kv_shared > 0:
        for i in range(first_kv_shared):
            share_source[bool(self.layers[i].sliding_attention)] = i

    prefetch_queue = comfy.model_prefetch.make_prefetch_queue(
        list(self._prefetch_units), x.device, {"prefetch_dynamic_vbars": False}
    )

    fixed_kv = past_key_values is not None and len(past_key_values) > 0 and isinstance(past_key_values[0], FixedKV)
    decode = fixed_kv and seq_len == 1
    decode_masks = None
    if fixed_kv:
        prepared = set()
        for kv in past_key_values:
            if isinstance(kv, FixedKV) and id(kv.position) not in prepared:
                kv.prepare(seq_len)
                prepared.add(id(kv.position))
    if decode and mask is not None:
        decode_masks = {}
        for kv in past_key_values:
            if isinstance(kv, FixedKV) and id(kv.position) not in decode_masks:
                kv_mask = mask
                if transfer_hook is None and kv.position.device != mask.device:
                    kv_mask = _pp_transfer(self, mask, kv.position.device, tag="decode_mask")
                decode_masks[id(kv.position)] = _fixed_kv_decode_mask(kv_mask, kv, min_val)

    intermediate = None
    all_intermediate = None
    only_layers = None
    if intermediate_output is not None:
        if isinstance(intermediate_output, list):
            all_intermediate = []
            only_layers = {len(self.layers) + layer if layer < 0 else layer for layer in intermediate_output}
        elif intermediate_output == "all":
            all_intermediate = []
            intermediate_output = None
        elif intermediate_output < 0:
            intermediate_output = len(self.layers) + intermediate_output

    freqs_cis_cache = {cur_stage_dev: freqs_cis}
    mask_cache = {cur_stage_dev: mask} if mask is not None else None
    gather_dev = _pp_gather_device(len(self.layers), only_layers is None, epilogue_device)

    next_key_values = []
    for i, layer in enumerate(self.layers):
        layer_dev = pp_devices[i]
        need_hop = (layer_dev != cur_stage_dev) or (transfer_hook is None and x.device != layer_dev)
        if need_hop:
            x = _pp_transfer(self, x, layer_dev, tag="x")
            if mask is not None:
                if layer_dev not in mask_cache:
                    base_mask = mask_cache[entry_device] if entry_device in mask_cache else mask
                    mask_cache[layer_dev] = _pp_transfer(self, base_mask, layer_dev, tag="mask")
                mask = mask_cache[layer_dev]
            base_freqs = freqs_cis_cache[entry_device] if entry_device in freqs_cis_cache else freqs_cis
            freqs_cis = _pp_move_freqs_cis(self, base_freqs, layer_dev, cache=freqs_cis_cache)
            cur_stage_dev = layer_dev

        if all_intermediate is not None:
            if only_layers is None or (i in only_layers):
                tap = _pp_move_to_gather(self, x.unsqueeze(1).clone(), gather_dev)
                all_intermediate.append(tap)

        past_kv = past_key_values[i] if past_key_values is not None and len(past_key_values) > 0 else None

        layer_kwargs = {}
        if per_layer_inputs is not None:
            pli = per_layer_inputs[:, :, i, :]
            if cur_stage_dev != entry_device or (transfer_hook is None and pli.device != cur_stage_dev):
                pli = _pp_transfer(self, pli, cur_stage_dev, tag="per_layer_input")
            layer_kwargs["per_layer_input"] = pli

        is_sliding = hasattr(layer, "sliding_attention") and layer.sliding_attention
        if i >= first_kv_shared and num_kv_shared > 0:
            if decode:
                src_idx = share_source[bool(is_sliding)]
                src_cache = past_key_values[src_idx]
                if cur_stage_dev != pp_devices[src_idx] or (transfer_hook is None and src_cache.key.device != x.device):
                    dkey = (bool(is_sliding), cur_stage_dev)
                    mirrored = shared_decode_kv_by_dev.get(dkey)
                    if mirrored is None:
                        if decode_masks is not None:
                            mk = _pp_transfer(self, src_cache.key, cur_stage_dev, tag="shared_decode_kv_k")
                            mv = _pp_transfer(self, src_cache.value, cur_stage_dev, tag="shared_decode_kv_v")
                        else:
                            n_valid = min(src_cache.index + 1, src_cache.key.shape[2])
                            mk = _pp_transfer(self, src_cache.key[:, :, :n_valid], cur_stage_dev, tag="shared_decode_kv_k")
                            mv = _pp_transfer(self, src_cache.value[:, :, :n_valid], cur_stage_dev, tag="shared_decode_kv_v")
                        mirrored = type(src_cache)(mk, mv, src_cache.index, src_cache.position, src_cache.seqlen)
                        shared_decode_kv_by_dev[dkey] = mirrored
                    layer_kwargs["shared_kv"] = mirrored
                else:
                    layer_kwargs["shared_kv"] = src_cache
            else:
                shared = shared_sliding_kv if is_sliding else shared_global_kv
                if shared is not None:
                    src_map = shared_sliding_by_dev if is_sliding else shared_global_by_dev
                    if cur_stage_dev not in src_map:
                        src_map[cur_stage_dev] = (
                            _pp_transfer(self, shared[0], cur_stage_dev, tag="shared_kv_k"),
                            _pp_transfer(self, shared[1], cur_stage_dev, tag="shared_kv_v"),
                        )
                    layer_kwargs["shared_kv"] = src_map[cur_stage_dev]

        if decode:
            bias_cache = layer_kwargs.get("shared_kv", past_kv)
            layer_mask = None if decode_masks is None else decode_masks[id(bias_cache.position)]
            if layer_mask is not None and transfer_hook is None and layer_mask.device != x.device:
                layer_mask = _pp_transfer(self, layer_mask, cur_stage_dev, tag="decode_mask")
        else:
            layer_mask = mask

        result = []

        def core():
            nonlocal x
            with _pp_cuda_ctx(cur_stage_dev, True):
                output, current_kv, shareable_kv = layer(
                    x=x, attention_mask=layer_mask, freqs_cis=freqs_cis, past_key_value=past_kv, **layer_kwargs
                )
            x = output
            result.append((current_kv, shareable_kv))

        comfy.model_prefetch.prefetch_queue_pop(
            prefetch_queue, x.device, layer, x.dtype, core=core, enable_graph=False, malloc_scope="block"
        )

        if result:
            current_kv, shareable_kv = result[0]
        else:
            current_kv, shareable_kv = past_kv, None
        next_key_values.append(current_kv if current_kv is not None else ())

        if i < first_kv_shared and shareable_kv is not None:
            if is_sliding:
                shared_sliding_kv = shareable_kv
                shared_sliding_by_dev = {cur_stage_dev: shareable_kv}
            else:
                shared_global_kv = shareable_kv
                shared_global_by_dev = {cur_stage_dev: shareable_kv}

        if i == intermediate_output:
            intermediate = x.clone()

    comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, None, malloc_scope="block")

    if fixed_kv:
        for kv in past_key_values:
            if isinstance(kv, FixedKV):
                kv.advance(seq_len)

    if epilogue_device != cur_stage_dev or (transfer_hook is None and x.device != epilogue_device):
        x = _pp_transfer(self, x, epilogue_device, tag="epilogue_x")
        cur_stage_dev = epilogue_device

    if self.norm is not None:
        with _pp_cuda_ctx(epilogue_device, True):
            x = self.norm(x)

    if all_intermediate is not None:
        if only_layers is None or (len(self.layers) in only_layers):
            tap = _pp_move_to_gather(self, x.unsqueeze(1).clone(), gather_dev)
            all_intermediate.append(tap)
        if len(all_intermediate) > 0:
            intermediate = torch.cat(all_intermediate, dim=1)
            all_intermediate = None

    if intermediate is not None and final_layer_norm_intermediate and self.norm is not None:
        with _pp_cuda_ctx(epilogue_device, True):
            intermediate = _pp_apply_norm_on_epilogue(self, self.norm, intermediate, epilogue_device)

    if entry_device != cur_stage_dev or (transfer_hook is None and x.device != entry_device):
        x = _pp_transfer(self, x, entry_device, tag="return_x")
    if intermediate is not None and (transfer_hook is not None or intermediate.device != entry_device):
        intermediate = _pp_transfer(self, intermediate, entry_device, tag="return_intermediate")

    if past_key_values is not None and len(next_key_values) > 0:
        return x, intermediate, next_key_values
    return x, intermediate


def _pp_gemma4_init_kv_cache(self, batch, max_cache_len, device, execution_dtype):
    from comfy.text_encoders.gemma4 import Gemma4Base, RingKV

    pp_devices = _pp_get_layer_devices(self.model)
    if pp_devices is None:
        return Gemma4Base.init_kv_cache(self, batch, max_cache_len, device, execution_dtype)

    cfg = self.model.config
    num_layers = cfg.num_hidden_layers
    if not self.model.fixed_kv:
        return [() for _ in range(num_layers)]
    first_shared = num_layers - cfg.num_kv_shared_layers if cfg.num_kv_shared_layers > 0 else num_layers
    use_mock = getattr(self.model, "_pp_transfer_hook", None) is not None
    trackers = {}
    caches = []
    for i in range(num_layers):
        if i >= first_shared:
            caches.append(())
            continue
        layer_dev = pp_devices[i]
        alloc_dev = device if use_mock else layer_dev
        sliding = cfg.sliding_attention[i % len(cfg.sliding_attention)] if cfg.sliding_attention else False
        head_dim = cfg.head_dim if sliding else cfg.global_head_dim
        k_eq_v = cfg.attention_k_eq_v and not sliding
        kv_heads = cfg.num_global_key_value_heads if k_eq_v else cfg.num_key_value_heads
        length = min(sliding, max_cache_len) if sliding else max_cache_len
        cache_cls = RingKV if sliding else FixedKV
        tracker_key = (layer_dev, cache_cls, length)
        tracker = trackers.get(tracker_key)
        if tracker is None:
            tracker = (
                torch.empty((1,), device=alloc_dev, dtype=torch.int64),
                torch.zeros((batch,), device=alloc_dev, dtype=torch.int32),
            )
            trackers[tracker_key] = tracker
        key = torch.zeros((batch, kv_heads, length, head_dim), device=alloc_dev, dtype=execution_dtype)
        cache = cache_cls(key, torch.zeros_like(key), 0, tracker[0], tracker[1])
        cache._pp_device = layer_dev
        caches.append(cache)
    return caches


# ---------------------------------------------------------------------------
# 6. MuseGlimmerModel / MuseGlimmer PP runtime methods
# ---------------------------------------------------------------------------


def _pp_muse_forward(
    self,
    x,
    attention_mask=None,
    embeds=None,
    num_tokens=None,
    intermediate_output=None,
    final_layer_norm_intermediate=True,
    dtype=None,
    position_ids=None,
    embeds_info=None,
    past_key_values=None,
    input_ids=None,
    decode_buffers=None,
    freqs_cis=None,
    graph_owners=None,
):
    from comfy.text_encoders.muse_glimmer import MuseGlimmerModel

    pp_devices = _pp_get_layer_devices(self)
    if pp_devices is None:
        return MuseGlimmerModel.forward(
            self,
            x,
            attention_mask=attention_mask,
            embeds=embeds,
            num_tokens=num_tokens,
            intermediate_output=intermediate_output,
            final_layer_norm_intermediate=final_layer_norm_intermediate,
            dtype=dtype,
            position_ids=position_ids,
            embeds_info=embeds_info,
            past_key_values=past_key_values,
            input_ids=input_ids,
            decode_buffers=decode_buffers,
            freqs_cis=freqs_cis,
            graph_owners=graph_owners,
        )

    x = self.embed_tokens(x, out_dtype=dtype) if embeds is None else embeds
    seq_len = x.shape[1]
    past_len = self.get_past_len(past_key_values) if past_key_values is not None and len(past_key_values) > 0 else 0
    fixed_kv = past_key_values is not None and len(past_key_values) > 0 and isinstance(past_key_values[0], FixedKV)
    fixed_kv_decode = fixed_kv and past_len > 0 and seq_len == 1 and attention_mask is None
    spec_decode = (
        fixed_kv
        and past_len > 0
        and 2 <= seq_len <= SPEC_ROWS
        and attention_mask is None
        and all(kv.can_write_in_place(seq_len) for kv in past_key_values)
    )

    if freqs_cis is None:
        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + seq_len, device=x.device).unsqueeze(0)
        freqs_cis = self.compute_freqs_cis(position_ids, x.device)

    transfer_hook = getattr(self, "_pp_transfer_hook", None)
    entry_device = getattr(self, "_pp_entry_device", None) or pp_devices[0]
    epilogue_device = getattr(self, "_pp_epilogue_device", None) or pp_devices[-1]
    cur_stage_dev = pp_devices[0] if transfer_hook is not None else x.device

    if embeds is not None:
        x = x.clone()

    intermediate = None
    all_intermediate = None
    only_layers = None
    if intermediate_output is not None:
        if isinstance(intermediate_output, list):
            all_intermediate = []
            only_layers = {idx % (len(self.layers) + 1) for idx in intermediate_output}
        elif intermediate_output == "all":
            all_intermediate = []
            intermediate_output = None
        elif intermediate_output < 0:
            intermediate_output = len(self.layers) + intermediate_output

    freqs_cis_cache = {cur_stage_dev: freqs_cis}
    attn_mask_cache = {cur_stage_dev: attention_mask} if attention_mask is not None else None
    gather_dev = _pp_gather_device(len(self.layers), only_layers is None, epilogue_device)

    prefetch_modules = (
        [(layer, kv.storage) for layer, kv in zip(self.layers, past_key_values)]
        if fixed_kv else list(self.layers)
    )
    prefetch_queue = comfy.model_prefetch.make_prefetch_queue(
        prefetch_modules, x.device, {"prefetch_dynamic_vbars": False}
    )

    for i, layer in enumerate(self.layers):
        layer_dev = pp_devices[i]
        need_hop = (layer_dev != cur_stage_dev) or (transfer_hook is None and x.device != layer_dev)
        if need_hop:
            x = _pp_transfer(self, x, layer_dev, tag="x")
            base_freqs = freqs_cis_cache[entry_device] if entry_device in freqs_cis_cache else freqs_cis
            freqs_cis = _pp_move_freqs_cis(self, base_freqs, layer_dev, cache=freqs_cis_cache)
            if attention_mask is not None:
                if layer_dev not in attn_mask_cache:
                    base_mask = attn_mask_cache[entry_device] if entry_device in attn_mask_cache else attention_mask
                    attn_mask_cache[layer_dev] = _pp_transfer(self, base_mask, layer_dev, tag="attention_mask")
                attention_mask = attn_mask_cache[layer_dev]
            cur_stage_dev = layer_dev

        if all_intermediate is not None and (only_layers is None or i in only_layers):
            with comfy.model_prefetch.pause_malloc_graph():
                tap = _pp_move_to_gather(self, x.unsqueeze(1).clone(), gather_dev)
                all_intermediate.append(tap)

        past_kv = past_key_values[i] if past_key_values is not None else None
        if fixed_kv:
            past_kv.prepare(seq_len)
            if (spec_decode or fixed_kv_decode) and layer.self_attn.comfy_attention.method is not None:
                past_kv.prepare_mask(seq_len, x.dtype)

        def core():
            with _pp_cuda_ctx(cur_stage_dev, True):
                with past_kv.cast(x.device) if fixed_kv else contextlib.nullcontext():
                    output, _ = layer(x, freqs_cis, attention_mask, past_kv, spec_decode=spec_decode)
            if output is not x:
                x.copy_(output)

        comfy.model_prefetch.prefetch_queue_pop(
            prefetch_queue, x.device, get_graph_owner(layer, graph_owners), x.dtype,
            core=core, enable_graph=False, malloc_scope="block",
        )
        if fixed_kv:
            past_kv.advance(seq_len)
        if i == intermediate_output:
            intermediate = x.clone()

    comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, None, malloc_scope="block")

    if epilogue_device != cur_stage_dev or (transfer_hook is None and x.device != epilogue_device):
        x = _pp_transfer(self, x, epilogue_device, tag="epilogue_x")
        cur_stage_dev = epilogue_device

    if all_intermediate is not None and only_layers is not None and len(self.layers) in only_layers:
        with comfy.model_prefetch.pause_malloc_graph():
            tap = _pp_move_to_gather(self, x.unsqueeze(1).clone(), gather_dev)
            all_intermediate.append(tap)

    with _pp_cuda_ctx(epilogue_device, True):
        x = self.norm(x)

    if all_intermediate is not None and only_layers is None:
        tap = _pp_move_to_gather(self, x.unsqueeze(1).clone(), gather_dev)
        all_intermediate.append(tap)
    if all_intermediate is not None:
        intermediate = torch.cat(all_intermediate, dim=1)
        all_intermediate = None
    if intermediate is not None and final_layer_norm_intermediate:
        with _pp_cuda_ctx(epilogue_device, True):
            intermediate = _pp_apply_norm_on_epilogue(self, self.norm, intermediate, epilogue_device)

    if entry_device != cur_stage_dev or (transfer_hook is None and x.device != entry_device):
        x = _pp_transfer(self, x, entry_device, tag="return_x")
    if intermediate is not None and (transfer_hook is not None or intermediate.device != entry_device):
        intermediate = _pp_transfer(self, intermediate, entry_device, tag="return_intermediate")
    if past_key_values is not None:
        return x, intermediate, past_key_values
    return x, intermediate


def _pp_muse_init_kv_cache(self, batch, max_cache_len, device, execution_dtype, *, ring_extra=None):
    from comfy.text_encoders.muse_glimmer import MuseGlimmer, MuseRingKV

    pp_devices = _pp_get_layer_devices(self.model)
    if pp_devices is None:
        return MuseGlimmer.init_kv_cache(self, batch, max_cache_len, device, execution_dtype, ring_extra=ring_extra)

    extra = self._ring_extra if ring_extra is None else ring_extra
    use_mock = getattr(self.model, "_pp_transfer_hook", None) is not None
    config = self.model.config
    layers = self.model.layers

    caches = []
    shared = {}
    for idx, layer in enumerate(layers):
        window = layer.self_attn.sliding_window
        if window:
            capacity = min(window + extra, max_cache_len)
            cls = MuseRingKV
            geom = ("ring", capacity, window)
        else:
            capacity = max_cache_len
            cls = FixedKVCache
            geom = ("fixed", capacity, 0)
        layer_dev = pp_devices[idx]
        alloc_dev = device if use_mock else layer_dev
        shared_key = (layer_dev, geom)
        if shared_key not in shared:
            shared[shared_key] = cls.shared(batch, alloc_dev)
        cache = cls.zeros(batch, config.num_key_value_heads, capacity, config.head_dim, "meta", execution_dtype, shared[shared_key])
        if window:
            cache.window = window
        _wrap_pp_kv_cast(cache, alloc_dev, layer_dev)
        caches.append(cache)
    return _PPKVCacheModel(caches)


# ---------------------------------------------------------------------------
# 7. Discovery, attach_te_pp_runtime, & detach_te_pp_runtime
# ---------------------------------------------------------------------------


def _load_optional_class(mod_name: str, cls_name: str) -> type | None:
    try:
        mod = importlib.import_module(mod_name)
        cls = getattr(mod, cls_name, None)
        return cls if isinstance(cls, type) else None
    except Exception:
        return None


def _unwrap_root_module(target: Any) -> nn.Module | None:
    if target is None:
        return None
    if isinstance(target, nn.Module):
        return target
    patcher = getattr(target, "patcher", None)
    if patcher is not None:
        pmodel = getattr(patcher, "model", None)
        if isinstance(pmodel, nn.Module):
            return pmodel
    csm = getattr(target, "cond_stage_model", None)
    if isinstance(csm, nn.Module):
        return csm
    inner = getattr(target, "model", None)
    if isinstance(inner, nn.Module):
        return inner
    return None


def _is_unsupported_te_backbone(mod: nn.Module) -> bool:
    return type(mod).__name__ in ("FlashLM", "AceMusicFlashTextEncoder") or callable(getattr(mod, "generate_stage", None))


def _resolve_wrapper_and_backbone(target: Any) -> tuple[nn.Module | None, nn.Module | None]:
    """Locate ``(wrapper, backbone)`` for a CLIP, TE wrapper, or bare TE backbone."""
    root = _unwrap_root_module(target)
    if root is None or _is_unsupported_te_backbone(root):
        return (None, None)

    classes = tuple(
        c for c in (
            _load_optional_class("comfy.text_encoders.qwen35", "Qwen35Transformer"),
            _load_optional_class("comfy.text_encoders.gemma4", "Gemma4Transformer"),
            _load_optional_class("comfy.text_encoders.muse_glimmer", "MuseGlimmerModel"),
            Llama2_,
        )
        if c is not None
    )

    found: tuple[str, nn.Module] | None = None
    for name, mod in root.named_modules():
        if _is_unsupported_te_backbone(mod):
            return (None, None)
        if found is None and isinstance(mod, classes) and isinstance(getattr(mod, "layers", None), nn.ModuleList) and len(mod.layers) > 0:
            found = (name, mod)
    if found is None:
        return (None, None)
    name, mod = found
    if not name:
        return (None, mod)
    parent_path = name.rsplit(".", 1)[0] if "." in name else ""
    if not parent_path:
        return (root, mod)
    cur: Any = root
    for part in parent_path.split("."):
        cur = getattr(cur, part, None)
        if not isinstance(cur, nn.Module):
            return (None, mod)
    return (cur, mod)


def _normalize_device(dev: torch.device | str | None) -> torch.device | None:
    if dev is None:
        return None
    return torch.device(dev) if isinstance(dev, str) else dev


def attach_te_pp_runtime(
    target: Any,
    layer_devices: list[torch.device | str],
    *,
    entry_device: torch.device | str | None = None,
    epilogue_device: torch.device | str | None = None,
    plan: Any = None,
    transfer_hook: Any = None,
) -> nn.Module:
    """Attach zero-patch TE PP runtime instance wrappers to *target* (CLIP, wrapper, or backbone).

    Idempotent: if *target*'s backbone already holds ``_pp_restore_state``, cleanly restores
    original state before re-attaching so wrappers never stack and ``detach_te_pp_runtime``
    always returns ``__dict__`` to its exact pre-PP state.
    """
    wrapper, backbone = _resolve_wrapper_and_backbone(target)
    if backbone is None:
        raise ValueError("attach_te_pp_runtime: unsupported text encoder (no supported TE backbone found)")

    norm_layer_devs = [_normalize_device(d) for d in layer_devices]
    if len(norm_layer_devs) != len(backbone.layers):
        raise ValueError(
            f"attach_te_pp_runtime: expected {len(backbone.layers)} layer devices, got {len(norm_layer_devs)}"
        )

    # Idempotency check on _pp_restore_state: restore pristine state before re-attaching.
    if getattr(backbone, "_pp_restore_state", None) is not None:
        detach_te_pp_runtime(backbone)

    entry_dev = _normalize_device(entry_device) or norm_layer_devs[0]
    epilogue_dev = _normalize_device(epilogue_device) or norm_layer_devs[-1]

    saved_entries: list[tuple[Any, str, bool, Any]] = []

    def _save_only(obj: Any, attr: str) -> None:
        saved_entries.append((obj, attr, attr in obj.__dict__, obj.__dict__.get(attr)))

    def _save_and_set(obj: Any, attr: str, value: Any) -> None:
        _save_only(obj, attr)
        setattr(obj, attr, value)

    # 1. Metadata & transfer hook attributes on backbone
    _save_and_set(backbone, "_pp_layer_devices", list(norm_layer_devs))
    _save_and_set(backbone, "_pp_entry_device", entry_dev)
    _save_and_set(backbone, "_pp_epilogue_device", epilogue_dev)
    _save_and_set(backbone, "_pp_plan", plan)
    _save_only(backbone, "_pp_kv_shared_by_dev")
    if transfer_hook is not None:
        _save_and_set(backbone, "_pp_transfer_hook", transfer_hook)
    else:
        _save_only(backbone, "_pp_transfer_hook")

    # 2. Disable graph_dynamic_vbar_blocks & prefetch_dynamic_vbars while PP is active,
    #    preserving get_dynamic_vram__units() return when hybrid_vbar / dynamic VRAM is active.
    orig_graph_flag = bool(getattr(backbone, "graph_dynamic_vbar_blocks", False))
    if orig_graph_flag and callable(getattr(backbone, "get_dynamic_vram__units", None)):
        orig_get_units = backbone.get_dynamic_vram__units

        def _pp_get_dynamic_vram_units(self_bb):
            prev = self_bb.graph_dynamic_vbar_blocks
            self_bb.graph_dynamic_vbar_blocks = True
            try:
                return orig_get_units()
            finally:
                self_bb.graph_dynamic_vbar_blocks = prev

        _save_and_set(backbone, "get_dynamic_vram__units", types.MethodType(_pp_get_dynamic_vram_units, backbone))

    _save_and_set(backbone, "graph_dynamic_vbar_blocks", False)
    _save_and_set(backbone, "prefetch_dynamic_vbars", False)

    # 3. Backbone forward & init_kv_cache bindings
    gemma4_tf_cls = _load_optional_class("comfy.text_encoders.gemma4", "Gemma4Transformer")
    muse_model_cls = _load_optional_class("comfy.text_encoders.muse_glimmer", "MuseGlimmerModel")

    if gemma4_tf_cls is not None and isinstance(backbone, gemma4_tf_cls):
        _save_and_set(backbone, "forward", types.MethodType(_pp_gemma4_forward, backbone))
    elif muse_model_cls is not None and isinstance(backbone, muse_model_cls):
        _save_and_set(backbone, "forward", types.MethodType(_pp_muse_forward, backbone))
    else:
        # Covers Llama2_ and Qwen35Transformer (which subclasses Llama2_)
        _save_and_set(backbone, "forward", types.MethodType(_pp_llama2_forward, backbone))
        _save_and_set(backbone, "init_kv_cache", types.MethodType(_pp_llama2_init_kv_cache, backbone))

    # 4. Wrapper method bindings (logits, _logits, prefill, init_kv_cache, mtp.forward)
    if wrapper is not None:
        if callable(getattr(wrapper, "_logits", None)):
            orig_under_logits = wrapper._logits

            def _pp_under_logits(self_w, inp):
                bb = self_w.model
                if _pp_get_layer_devices(bb) is None:
                    return orig_under_logits(inp)
                has_lm_head = hasattr(bb, "lm_head")
                module = bb.lm_head if has_lm_head else bb.embed_tokens
                inp, return_dev, exec_dev = _pp_prepare_logits_input(bb, module, inp, is_epilogue=has_lm_head)
                with _pp_cuda_ctx(exec_dev, True):
                    out = orig_under_logits(inp)
                if return_dev is not None:
                    out = _pp_finish_logits_output(bb, out, return_dev)
                return out

            _save_and_set(wrapper, "_logits", types.MethodType(_pp_under_logits, wrapper))

        if isinstance(wrapper, BaseQwen3):
            orig_qwen3_logits = wrapper.logits

            def _pp_qwen3_logits(self_w, x):
                bb = self_w.model
                if _pp_get_layer_devices(bb) is None:
                    return orig_qwen3_logits(x)
                inp = x[:, -1:]
                has_lm_head = bool(bb.config.lm_head)
                module = bb.lm_head if has_lm_head else bb.embed_tokens
                inp, return_dev, exec_dev = _pp_prepare_logits_input(bb, module, inp, is_epilogue=has_lm_head)
                with _pp_cuda_ctx(exec_dev, True):
                    out = orig_qwen3_logits(inp)
                if return_dev is not None:
                    out = _pp_finish_logits_output(bb, out, return_dev)
                return out

            _save_and_set(wrapper, "logits", types.MethodType(_pp_qwen3_logits, wrapper))

        gemma4_base_cls = _load_optional_class("comfy.text_encoders.gemma4", "Gemma4Base")
        if gemma4_base_cls is not None and isinstance(wrapper, gemma4_base_cls):
            orig_gemma4_logits = wrapper.logits

            def _pp_gemma4_logits(self_w, x):
                bb = self_w.model
                if _pp_get_layer_devices(bb) is None:
                    return orig_gemma4_logits(x)
                suppress = getattr(bb, "_suppress_tokens", None)
                orig_suppress = None
                hook = getattr(bb, "_pp_transfer_hook", None)
                target_dev = x.device if hook is not None else (getattr(bb, "_pp_entry_device", None) or x.device)
                if getattr(bb.config, "suppress_tokens", None) and isinstance(suppress, torch.Tensor):
                    if target_dev is not None and target_dev.type != "meta" and suppress.device != target_dev:
                        orig_suppress = suppress
                        bb._buffers["_suppress_tokens"] = suppress.to(target_dev, non_blocking=True)
                try:
                    with _pp_cuda_ctx(target_dev, hook is None):
                        return orig_gemma4_logits(x)
                finally:
                    if orig_suppress is not None:
                        bb._buffers["_suppress_tokens"] = orig_suppress

            _save_and_set(wrapper, "logits", types.MethodType(_pp_gemma4_logits, wrapper))
            _save_and_set(wrapper, "init_kv_cache", types.MethodType(_pp_gemma4_init_kv_cache, wrapper))

        qwen35_cls = _load_optional_class("comfy.text_encoders.qwen35", "Qwen35")
        if qwen35_cls is not None and isinstance(wrapper, qwen35_cls):
            _save_and_set(wrapper, "prefill", types.MethodType(_pp_qwen35_prefill, wrapper))
            _save_and_set(wrapper, "init_kv_cache", types.MethodType(_pp_qwen35_init_kv_cache, wrapper))

            mtp = getattr(wrapper, "mtp", None)
            if isinstance(mtp, nn.Module):
                orig_mtp_forward = mtp.forward

                def _pp_mtp_forward(self_mtp, embeds, hidden, freqs_cis, past_key_value):
                    pp_devs = _pp_get_layer_devices(backbone)
                    if pp_devs is None:
                        return orig_mtp_forward(embeds, hidden, freqs_cis, past_key_value)
                    mtp_dev = getattr(backbone, "_pp_epilogue_device", None) or pp_devs[-1]
                    entry_d = getattr(backbone, "_pp_entry_device", None) or pp_devs[0]
                    m_emb = _pp_transfer(backbone, embeds, mtp_dev, tag="mtp_emb")
                    m_hid = _pp_transfer(backbone, hidden, mtp_dev, tag="mtp_hidden")
                    if torch.is_tensor(freqs_cis):
                        m_freqs = _pp_transfer(backbone, freqs_cis, mtp_dev, tag="mtp_freqs")
                    else:
                        m_freqs = _pp_move_freqs_cis(backbone, freqs_cis, mtp_dev)
                    with _pp_cuda_ctx(mtp_dev, True):
                        n1, r1 = orig_mtp_forward(m_emb, m_hid, m_freqs, past_key_value)
                    r1 = _pp_transfer(backbone, r1, entry_d, tag="mtp_hidden_out")
                    return n1, r1

                _save_and_set(mtp, "forward", types.MethodType(_pp_mtp_forward, mtp))

        muse_cls = _load_optional_class("comfy.text_encoders.muse_glimmer", "MuseGlimmer")
        if muse_cls is not None and isinstance(wrapper, muse_cls):
            _save_and_set(wrapper, "init_kv_cache", types.MethodType(_pp_muse_init_kv_cache, wrapper))

    backbone._pp_restore_state = {
        "backbone": backbone,
        "wrapper": wrapper,
        "saved_entries": saved_entries,
    }
    return backbone


def detach_te_pp_runtime(target: Any) -> None:
    """Restore *target*'s TE backbone / wrapper / MTP instance attributes cleanly."""
    if target is None:
        return
    _wrapper, backbone = _resolve_wrapper_and_backbone(target)
    if backbone is None:
        return

    state = getattr(backbone, "_pp_restore_state", None)
    if isinstance(state, dict):
        saved_entries = state.get("saved_entries", ())
        for obj, attr, had_in_dict, prev_value in reversed(saved_entries):
            if had_in_dict:
                setattr(obj, attr, prev_value)
            else:
                obj.__dict__.pop(attr, None)
        backbone.__dict__.pop("_pp_restore_state", None)
    else:
        for attr in (
            "_pp_layer_devices",
            "_pp_plan",
            "_pp_entry_device",
            "_pp_epilogue_device",
            "_pp_kv_shared_by_dev",
            "_pp_transfer_hook",
            "_pp_restore_state",
        ):
            backbone.__dict__.pop(attr, None)


__all__ = [
    "_VerifyTreeDeviceView",
    "_PPKVCacheModel",
    "verify_tree_for_device",
    "_pp_cuda_ctx",
    "_pp_get_layer_devices",
    "_pp_transfer",
    "_pp_move_freqs_cis",
    "_pp_gather_device",
    "_pp_move_to_gather",
    "_pp_apply_norm_on_epilogue",
    "_pp_prepare_logits_input",
    "_pp_finish_logits_output",
    "attach_te_pp_runtime",
    "detach_te_pp_runtime",
]
