"""Runtime MultiGPU hooks for upstream ComfyUI modules.

Keeps ``comfy/model_patcher.py``, ``comfy/controlnet.py``, ``comfy/multigpu.py``,
``comfy/ldm/ace/music_flash.py``, and nearly all of ``comfy/model_management.py``
verbatim upstream while preserving exact MultiGPU Tier 0/1/2/3 behavior and zero
single-GPU hot-path duplication.

Install ordering:
- ``install()`` is called from ``modules_forge.bootstrap.initialize()`` right BEFORE
  ``forge_memory.install_cleanup_models_gc(model_management)`` so ``forge_memory``'s
  ``match_inference_mode`` wraps ``LoadedModel.model_unload`` and ``load_models_gpu``.
- ``install()`` is also idempotent and safe to call lazily from MultiGPU entrypoints
  or standalone CPU unit tests (and order-resilient if ``forge_memory`` ran first).
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import logging
import sys
import threading
import weakref

import torch

_INSTALL_LOCK = threading.RLock()
_INSTALLED = False
_ACE_HOOK_INSTALLED = False

# Saved upstream originals (kept module-local so comfy_sync.scan_imports never sees
# private attributes assigned onto imported comfy.* modules).
_ORIG_MP_INIT = None
_ORIG_MP_CLONE = None
_ORIG_MP_MATCH_MULTIGPU_CLONES = None
_ORIG_MP_UNPIN_ALL_WEIGHTS = None
_ORIG_MP_LOAD = None
_ORIG_MP_UNPATCH_MODEL = None
_ORIG_MP_PARTIALLY_LOAD = None
_ORIG_MP_DETACH = None
_ORIG_MP_CLEANUP = None

_ORIG_DYN_VBAR_GET = None
_ORIG_DYN_LOADED_SIZE = None
_ORIG_DYN_RESTORE_LOADED_BACKUPS = None
_ORIG_DYN_LOAD = None
_ORIG_DYN_PARTIALLY_UNLOAD = None

_ORIG_LM_MEMORY_REQUIRED = None
_ORIG_LM_MODEL_UNLOAD = None
_ORIG_LM_IS_DEAD = None
_ORIG_MM_FREE_MEMORY = None
_ORIG_MM_LOAD_MODELS_GPU = None
_ORIG_MM_CURRENT_STREAM = None
_ORIG_MM_RESET_CAST_BUFFERS = None

_ORIG_CONTROL_LORA_PRE_RUN = None
_ORIG_POOL_INIT = None

_PINNED_MEMORY_LOCK = threading.RLock()
_ORIG_PM_GET_PIN = None
_ORIG_PM_PIN_MEMORY = None
_ORIG_PM_FLUSH_PIN = None

_STREAM_LOCK = threading.RLock()
_ORIG_MM_GET_OFFLOAD_STREAM = None
_ORIG_MM_GET_AIMDO_CAST_BUFFER = None

_VBAR_PAGE_BYTES = 32 << 20  # 32 MiB AIMDO VBAR page size


class _NoOpFinalizer:
    @staticmethod
    def detach():
        return None


# ---------------------------------------------------------------------------
# 1. Shared Helpers & Public Exports
# ---------------------------------------------------------------------------


def _tensor_nbytes(tensor) -> int:
    if tensor is None:
        return 0
    if hasattr(tensor, "_qdata"):
        total = tensor._qdata.numel() * tensor._qdata.element_size()
        params = getattr(tensor, "_params", None)
        if params is not None:
            for v in vars(params).values():
                if isinstance(v, torch.Tensor):
                    total += v.numel() * v.element_size()
        return int(total)
    if hasattr(tensor, "nbytes"):
        return int(tensor.nbytes)
    if hasattr(tensor, "numel") and hasattr(tensor, "element_size"):
        return int(tensor.numel() * tensor.element_size())
    return 0


def _unpack_peer_backup_entry(entry):
    if isinstance(entry, tuple):
        orig_weight = entry[0]
        entry_device = entry[1] if len(entry) > 1 else None
        entry_bytes = entry[2] if len(entry) > 2 else None
    else:
        orig_weight = getattr(entry, "weight")
        entry_device = getattr(entry, "device", None)
        entry_bytes = getattr(entry, "nbytes", None)
    if isinstance(entry_device, str):
        entry_device = torch.device(entry_device)
    return orig_weight, entry_device, entry_bytes


def _resolve_shard_device(shard_plan, module_name: str, default: torch.device | None) -> torch.device | None:
    if shard_plan is None:
        return default
    dev = None
    device_for = getattr(shard_plan, "device_for", None)
    if callable(device_for):
        try:
            dev = device_for(module_name, default=default)
        except TypeError:
            dev = device_for(module_name)
    else:
        mod_map = getattr(shard_plan, "module_device_map", None)
        if isinstance(mod_map, dict):
            cur = module_name or ""
            while True:
                if cur in mod_map:
                    dev = mod_map[cur]
                    break
                if "." not in cur:
                    break
                cur = cur.rsplit(".", 1)[0]
    if dev is None:
        dev = default
    if isinstance(dev, str):
        dev = torch.device(dev)
    return dev


def _safe_device_free_memory(dev) -> int:
    if dev is None:
        return 0
    import comfy.model_management as mm

    gfm = mm.get_free_memory
    if getattr(dev, "type", None) == "cuda":
        is_real_gfm = (
            getattr(gfm, "__module__", None) == "comfy.model_management"
            and getattr(gfm, "__name__", None) == "get_free_memory"
        )
        if is_real_gfm and not (torch.cuda.is_initialized() and torch.cuda.is_available()):
            return 0
    try:
        return max(0, int(gfm(dev)))
    except Exception:
        return 0


def _compute_mixed_sm_lcd_dtype(weight_dtype, stage_devices):
    if weight_dtype is None or not stage_devices:
        return None
    import comfy.model_management as mm

    cuda_devs = []
    seen = set()
    for d in stage_devices:
        if isinstance(d, str):
            d = torch.device(d)
        if getattr(d, "type", None) == "cuda" and d not in seen:
            seen.add(d)
            cuda_devs.append(d)
    if len(cuda_devs) < 2:
        return None
    get_cap = torch.cuda.get_device_capability
    is_real_cap = getattr(get_cap, "__module__", None) == "torch.cuda"
    if is_real_cap and not (torch.cuda.is_initialized() and torch.cuda.is_available()):
        return None
    try:
        caps = {get_cap(d) for d in cuda_devs}
    except Exception:
        return None
    if len(caps) <= 1:
        return None
    try:
        casts = [mm.unet_manual_cast(weight_dtype, d) for d in cuda_devs]
    except Exception:
        return None
    if all(c is None for c in casts):
        return None
    if any(c == torch.float32 for c in casts):
        return torch.float32
    try:
        all_fp16 = all(mm.should_use_fp16(d, prioritize_performance=False) for d in cuda_devs)
        all_bf16 = all(mm.should_use_bf16(d) for d in cuda_devs)
    except Exception:
        all_fp16 = False
        all_bf16 = False
    non_none = [c for c in casts if c is not None]
    if weight_dtype == torch.bfloat16 or torch.bfloat16 in non_none:
        if all_bf16:
            return torch.bfloat16
        if all_fp16:
            return torch.float16
        return torch.float32
    if weight_dtype == torch.float16 or torch.float16 in non_none:
        if all_fp16:
            return torch.float16
        if all_bf16:
            return torch.bfloat16
        return torch.float32
    candidate = non_none[0]
    if candidate == torch.float16 and all_fp16:
        return torch.float16
    if candidate == torch.bfloat16 and all_bf16:
        return torch.bfloat16
    if all_fp16:
        return torch.float16
    if all_bf16:
        return torch.bfloat16
    return torch.float32


def empty_quantized_like_on_device(weight, dtype=None, device=None):
    """Allocate an empty QuantizedTensor on *device* without cloning source-device params."""
    import comfy.quant_ops

    if device is None:
        device = weight._qdata.device
    params = weight._params
    empty_qdata = torch.empty(weight._qdata.shape, dtype=weight._qdata.dtype, device=device)
    if dataclasses.is_dataclass(params):
        tensor_fields = set(params._tensor_fields()) if hasattr(params, "_tensor_fields") else set()
        kwargs = {}
        for f in dataclasses.fields(params):
            if f.name == "decode_lut":
                kwargs[f.name] = None
                continue
            val = getattr(params, f.name)
            if f.name in tensor_fields and isinstance(val, torch.Tensor):
                kwargs[f.name] = torch.empty(val.shape, dtype=val.dtype, device=device)
            elif f.name == "orig_dtype" and dtype is not None:
                kwargs[f.name] = dtype
            else:
                kwargs[f.name] = val
        dst_params = type(params)(**kwargs)
    else:
        dst_params = params
    return comfy.quant_ops.QuantizedTensor(empty_qdata, weight._layout_cls, dst_params)


# ---------------------------------------------------------------------------
# 2. AceMusicFlashDiT WrappersMP.DIFFUSION_MODEL Hook
# ---------------------------------------------------------------------------


def ensure_ace_music_flash_wrapper_hook() -> None:
    """Install WrappersMP.DIFFUSION_MODEL dispatch on AceMusicFlashDiT.forward if absent."""
    global _ACE_HOOK_INSTALLED
    with _INSTALL_LOCK:
        if _ACE_HOOK_INSTALLED:
            return
        from comfy.ldm.ace.music_flash import AceMusicFlashDiT
        import comfy.patcher_extension

        if not hasattr(AceMusicFlashDiT, "_forward"):
            orig_forward = AceMusicFlashDiT.forward

            def _wrapped_forward(self, x, timestep, context, fixed, music, transformer_options={}, **kwargs):
                wrappers = comfy.patcher_extension.get_all_wrappers(
                    comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
                    transformer_options,
                )
                if not wrappers:
                    return self._forward(x, timestep, context, fixed, music, transformer_options, **kwargs)
                return comfy.patcher_extension.WrapperExecutor.new_class_executor(
                    self._forward,
                    self,
                    wrappers,
                ).execute(x, timestep, context, fixed, music, transformer_options, **kwargs)

            setattr(AceMusicFlashDiT, "_forward", orig_forward)
            AceMusicFlashDiT.forward = _wrapped_forward
        _ACE_HOOK_INSTALLED = True


# ---------------------------------------------------------------------------
# 3. ModelPatcher & ModelPatcherDynamic Hooks
# ---------------------------------------------------------------------------


def _mp_loaded_devices(self) -> list[torch.device]:
    devices: list[torch.device] = []
    seen = set()

    def _add(dev):
        if dev is None:
            return
        if isinstance(dev, str):
            dev = torch.device(dev)
        if dev not in seen:
            seen.add(dev)
            devices.append(dev)

    _add(self.load_device)

    shard_plan = getattr(self, "shard_plan", None)
    if shard_plan is not None:
        stage_devs = getattr(shard_plan, "stage_devices", None)
        if callable(stage_devs):
            stage_devs = stage_devs()
        if stage_devs:
            for dev in stage_devs:
                _add(dev)
        else:
            plan_bytes = getattr(shard_plan, "device_bytes", None)
            if callable(plan_bytes):
                plan_bytes = plan_bytes()
            if isinstance(plan_bytes, dict):
                for dev in plan_bytes:
                    _add(dev)

    peer_plan = getattr(self, "peer_offload_plan", None)
    if peer_plan is not None:
        active_devs = getattr(peer_plan, "active_devices", None)
        if callable(active_devs):
            per_dev_live = getattr(self.model, "model_loaded_weight_memory_per_device", None)
            live_map = self.loaded_size_by_device() if (per_dev_live or self.loaded_size() > 0) else None
            try:
                active_devs = active_devs(live_loaded_by_device=live_map)
            except TypeError:
                active_devs = active_devs()
        if active_devs:
            for dev in active_devs:
                _add(dev)
        else:
            plan_bytes = getattr(peer_plan, "device_bytes", None)
            if callable(plan_bytes):
                plan_bytes = plan_bytes()
            if isinstance(plan_bytes, dict):
                for dev in plan_bytes:
                    _add(dev)

    tp_plan = getattr(self, "tp_plan", None)
    if tp_plan is not None:
        tp_devs = getattr(tp_plan, "active_devices", None)
        if callable(tp_devs):
            tp_devs = tp_devs()
        elif tp_devs is None:
            tp_devs = getattr(tp_plan, "devices", None)
        if tp_devs:
            for dev in tp_devs:
                _add(dev)
        else:
            plan_bytes = getattr(tp_plan, "device_bytes", None)
            if callable(plan_bytes):
                plan_bytes = plan_bytes()
            if isinstance(plan_bytes, dict):
                for dev in plan_bytes:
                    _add(dev)

    tp_wrapper = getattr(self, "tp_wrapper", None)
    if tp_wrapper is not None:
        wrapper_devs = getattr(tp_wrapper, "devices", None)
        if wrapper_devs:
            for dev in wrapper_devs:
                _add(dev)

    per_dev = getattr(self.model, "model_loaded_weight_memory_per_device", None)
    if isinstance(per_dev, dict):
        for dev, mem in per_dev.items():
            if mem and mem > 0:
                _add(dev)

    for entry in getattr(self, "peer_backup", {}).values():
        _, entry_dev, _ = _unpack_peer_backup_entry(entry)
        _add(entry_dev)

    return devices


def _mp_model_size_by_device(self) -> dict[torch.device, int]:
    shard_plan = getattr(self, "shard_plan", None)
    if shard_plan is not None:
        device_bytes = getattr(shard_plan, "device_bytes", None)
        if callable(device_bytes):
            device_bytes = device_bytes()
        if device_bytes:
            return dict(device_bytes)

    peer_plan = getattr(self, "peer_offload_plan", None)
    if peer_plan is not None:
        device_bytes = getattr(peer_plan, "device_bytes", None)
        if callable(device_bytes):
            device_bytes = device_bytes()
        if device_bytes:
            return dict(device_bytes)

    tp_plan = getattr(self, "tp_plan", None)
    if tp_plan is not None:
        device_bytes = getattr(tp_plan, "device_bytes", None)
        if callable(device_bytes):
            device_bytes = device_bytes()
        if device_bytes:
            return dict(device_bytes)

    tp_wrapper = getattr(self, "tp_wrapper", None)
    if tp_wrapper is not None:
        device_bytes = getattr(tp_wrapper, "device_bytes", None)
        if callable(device_bytes):
            device_bytes = device_bytes()
        if device_bytes:
            return dict(device_bytes)

    return {self.load_device: self.model_size()}


def _mp_loaded_size_by_device(self) -> dict[torch.device, int]:
    per_dev = getattr(self.model, "model_loaded_weight_memory_per_device", None)
    if per_dev:
        return dict(per_dev)
    tp_wrapper = getattr(self, "tp_wrapper", None)
    if tp_wrapper is not None:
        loaded_fn = getattr(tp_wrapper, "loaded_size_by_device", None)
        if callable(loaded_fn):
            loaded_map = loaded_fn()
            if loaded_map:
                return dict(loaded_map)
    return {self.load_device: self.loaded_size()}


def _mp_restore_peer_backups(self, target_device=None, memory_to_free=None) -> int:
    import comfy.utils

    peer_backup = getattr(self, "peer_backup", None)
    if not peer_backup:
        return 0
    if memory_to_free is not None and memory_to_free <= 0:
        return 0

    target_dev = torch.device(target_device) if isinstance(target_device, str) else target_device

    # Group matching keys by parent module so weight+bias of a module are restored together.
    grouped: dict[int, tuple[object, list[str]]] = {}
    for key in list(peer_backup.keys()):
        _, entry_dev, _ = _unpack_peer_backup_entry(peer_backup[key])
        if target_dev is not None and entry_dev != target_dev:
            continue
        try:
            module, _ = comfy.utils.resolve_attr(self.model, key)
        except AttributeError:
            module = None
        group_id = id(module) if module is not None else id(key)
        if group_id not in grouped:
            grouped[group_id] = (module, [])
        grouped[group_id][1].append(key)

    freed = 0
    freed_by_device: dict[torch.device, int] = {}
    restored_modules = []

    for module, mod_keys in grouped.values():
        for key in mod_keys:
            entry = peer_backup.pop(key, None)
            if entry is None:
                continue
            orig_weight, entry_dev, entry_bytes = _unpack_peer_backup_entry(entry)
            try:
                owner, attr_name = comfy.utils.resolve_attr(self.model, key)
            except AttributeError:
                owner, attr_name = None, None
            current_tensor = getattr(owner, attr_name, None) if owner is not None else None
            nbytes = (
                int(entry_bytes)
                if entry_bytes is not None
                else _tensor_nbytes(current_tensor if current_tensor is not None else orig_weight)
            )

            if owner is not None and attr_name is not None:
                if attr_name in getattr(owner, "_buffers", {}):
                    comfy.utils.set_attr_buffer(self.model, key, orig_weight)
                else:
                    comfy.utils.set_attr_param(self.model, key, orig_weight)

            freed += nbytes
            if entry_dev is not None:
                freed_by_device[entry_dev] = freed_by_device.get(entry_dev, 0) + nbytes

        if module is not None:
            restored_modules.append(module)

        if memory_to_free is not None and freed >= memory_to_free:
            break

    if restored_modules:
        remaining_module_ids = set()
        for rem_key in peer_backup:
            try:
                rem_mod, _ = comfy.utils.resolve_attr(self.model, rem_key)
                remaining_module_ids.add(id(rem_mod))
            except AttributeError:
                pass
        for module in restored_modules:
            if id(module) not in remaining_module_ids:
                if hasattr(module, "_peer_source_device"):
                    delattr(module, "_peer_source_device")
                if hasattr(module, "_peer_prefetched"):
                    delattr(module, "_peer_prefetched")

    per_dev = getattr(self.model, "model_loaded_weight_memory_per_device", None)
    if isinstance(per_dev, dict):
        for dev, dev_freed in freed_by_device.items():
            if dev in per_dev:
                per_dev[dev] = max(0, per_dev[dev] - dev_freed)

    return freed


def _mp_partially_unload_device(self, device, memory_to_free) -> int:
    if device is None or memory_to_free is None or memory_to_free <= 0:
        return 0
    return self.restore_peer_backups(target_device=device, memory_to_free=memory_to_free)


def _multigpu_mp_load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False):
    import comfy.lora
    import comfy.model_management
    import comfy.model_patcher as mp
    import comfy.ops
    import comfy.utils

    with self.use_ejected():
        self.unpatch_hooks()
        tp_wrapper = getattr(self, "tp_wrapper", None)
        prev_tp_wrapper = getattr(self.model, "_loaded_tp_wrapper", None)
        if prev_tp_wrapper is not None and prev_tp_wrapper is not tp_wrapper:
            stop_fn = getattr(prev_tp_wrapper, "stop_pool", None)
            if callable(stop_fn):
                stop_fn()
            offload_fn = getattr(prev_tp_wrapper, "offload_shards", None)
            if callable(offload_fn):
                offload_fn(self.offload_device)
            restore_fn = getattr(prev_tp_wrapper, "restore_target", None)
            if callable(restore_fn):
                restore_fn()
            self.model._loaded_tp_wrapper = None
            self.model._loaded_tp_plan = None
        if tp_wrapper is not None:
            claim_fn = getattr(tp_wrapper, "claim_session", None)
            if callable(claim_fn):
                claim_fn(self)
            install_fn = getattr(tp_wrapper, "install_target", None)
            if callable(install_fn):
                install_fn()
            load_fn = getattr(tp_wrapper, "load_shards_to_devices", None)
            per_dev_loaded = load_fn() if callable(load_fn) else {}
            total_loaded = sum(int(v) for v in per_dev_loaded.values())
            self.model.model_loaded_weight_memory = total_loaded
            per_dev = getattr(self.model, "model_loaded_weight_memory_per_device", None)
            if not isinstance(per_dev, dict):
                per_dev = {}
                self.model.model_loaded_weight_memory_per_device = per_dev
            per_dev.clear()
            per_dev.update(per_dev_loaded)
            self.model.model_lowvram = False
            self.model.model_offload_buffer_memory = 0
            self.model.device = device_to
            self.model._loaded_shard_plan = None
            self.model._loaded_tp_plan = getattr(self, "tp_plan", None)
            self.model._loaded_tp_wrapper = tp_wrapper
            self.model.current_weight_patches_uuid = self.patches_uuid
            for callback in self.get_all_callbacks(mp.CallbacksMP.ON_LOAD):
                callback(self, device_to, lowvram_model_memory, force_patch_weights, full_load)
            self.apply_hooks(self.forced_hooks, force_apply=True)
            return

        mem_counter = 0
        patch_counter = 0
        lowvram_counter = 0
        lowvram_mem_counter = 0
        shard_plan = getattr(self, "shard_plan", None)
        peer_plan = getattr(self, "peer_offload_plan", None)

        shard_mem_per_dev: dict[torch.device, int] = {}
        shard_offload_buf_per_dev: dict[torch.device, int] = {}
        shard_budget_cache: dict[torch.device, int | float] = {}
        plan_budgets: dict[torch.device, int] = {}
        disabled_quants_by_dev: dict[torch.device, set] = {}
        effective_full_load = full_load
        if shard_plan is not None:
            stage_devs = list(getattr(shard_plan, "stage_devices", None) or ())
            for sd in stage_devs:
                sd_norm = torch.device(sd) if isinstance(sd, str) else sd
                if sd_norm is not None:
                    shard_mem_per_dev.setdefault(sd_norm, 0)
            raw_budgets = getattr(shard_plan, "device_budgets", None)
            if callable(raw_budgets):
                raw_budgets = raw_budgets()
            if isinstance(raw_budgets, dict):
                for bdev, bval in raw_budgets.items():
                    if bval is None:
                        continue
                    bdev_norm = torch.device(bdev) if isinstance(bdev, str) else bdev
                    if bdev_norm is not None:
                        plan_budgets[bdev_norm] = max(0, int(bval))
            if bool(getattr(shard_plan, "hybrid_vbar", False)):
                effective_full_load = False
            elif plan_budgets:
                plan_dev_bytes = getattr(shard_plan, "device_bytes", None)
                if callable(plan_dev_bytes):
                    plan_dev_bytes = plan_dev_bytes()
                if isinstance(plan_dev_bytes, dict) and any(
                    int(plan_dev_bytes.get(bdev, 0) or 0) > bval
                    for bdev, bval in plan_budgets.items()
                ):
                    effective_full_load = False
            lcd_dtype = _compute_mixed_sm_lcd_dtype(self.model_dtype(), stage_devs)
            if lcd_dtype is not None and getattr(self.model, "manual_cast_dtype", None) != lcd_dtype:
                if "manual_cast_dtype" not in self.object_patches_backup:
                    self.object_patches_backup["manual_cast_dtype"] = getattr(self.model, "manual_cast_dtype", None)
                self.model.manual_cast_dtype = lcd_dtype
                self.force_cast_weights = True
            if torch.cuda.is_initialized() and torch.cuda.is_available():
                for sd in list(shard_mem_per_dev.keys()):
                    if getattr(sd, "type", None) == "cuda":
                        try:
                            disabled_quants_by_dev[sd] = set(comfy.ops.get_disabled_quant_formats(sd))
                        except Exception:
                            disabled_quants_by_dev[sd] = set()

        def _budget_for_shard_dev(tdev: torch.device | None) -> int | float:
            if tdev is None:
                return lowvram_model_memory
            if tdev in shard_budget_cache:
                return shard_budget_cache[tdev]
            if tdev in plan_budgets:
                budget_val = plan_budgets[tdev]
                if tdev == device_to and 0 < lowvram_model_memory < 1e30:
                    budget_val = min(budget_val, lowvram_model_memory)
            elif tdev == device_to:
                budget_val = lowvram_model_memory
            else:
                gfm = comfy.model_management.get_free_memory
                is_real_gfm = (
                    getattr(gfm, "__module__", None) == "comfy.model_management"
                    and getattr(gfm, "__name__", None) == "get_free_memory"
                )
                is_uninit_cuda = (
                    getattr(tdev, "type", None) == "cuda"
                    and is_real_gfm
                    and not (torch.cuda.is_initialized() and torch.cuda.is_available())
                )
                budget_val = lowvram_model_memory if is_uninit_cuda else _safe_device_free_memory(tdev)
            shard_budget_cache[tdev] = budget_val
            return budget_val

        loading = self._load_list()

        load_completely = []
        offloaded = []
        already_lowvram_ids: set[int] = set()
        peer_offloaded = []
        offload_buffer = 0
        loading.sort(reverse=True)
        loading_devs = (
            [_resolve_shard_device(shard_plan, item[2], device_to) for item in loading]
            if shard_plan is not None
            else [device_to] * len(loading)
        )
        shard_total_mem_per_dev: dict[torch.device, int] = {}
        if shard_plan is not None:
            for item, tdev in zip(loading, loading_devs):
                if tdev is not None:
                    shard_total_mem_per_dev[tdev] = shard_total_mem_per_dev.get(tdev, 0) + item[1]
        for i, x in enumerate(loading):
            module_offload_mem, module_mem, n, m, params = x
            target_dev = loading_devs[i]

            weight_key = "{}.weight".format(n)
            bias_key = "{}.bias".format(n)

            if peer_plan is not None and shard_plan is None:
                peer_dev = peer_plan.peer_device_for(n, m)
                if peer_dev is not None and peer_dev != device_to and getattr(peer_dev, "type", None) != "cpu":
                    m.comfy_force_cast_weights = self.force_cast_weights
                    if hasattr(m, "comfy_cast_weights"):
                        if not hasattr(m, "prev_comfy_cast_weights"):
                            m.prev_comfy_cast_weights = m.comfy_cast_weights
                        m.comfy_cast_weights = True
                        m.weight_function = []
                        m.bias_function = []
                        if weight_key in self.weight_wrapper_patches:
                            m.weight_function.extend(self.weight_wrapper_patches[weight_key])
                        if bias_key in self.weight_wrapper_patches:
                            m.bias_function.extend(self.weight_wrapper_patches[bias_key])
                        mem_counter += mp.move_weight_functions(m, device_to)
                    peer_offloaded.append((module_mem, n, m, params, peer_dev))
                    continue

            lowvram_weight = False
            is_cpu_spill = peer_plan is not None and shard_plan is None and peer_plan.is_cpu_spill(n)

            if shard_plan is not None and target_dev is not None:
                dev_budget = _budget_for_shard_dev(target_dev)
                dev_mem = shard_mem_per_dev.get(target_dev, 0)
                dev_offload_buf = shard_offload_buf_per_dev.get(target_dev, 0)
                next_same_dev_mem = 0
                num_streams = comfy.model_management.NUM_STREAMS
                if num_streams > 0:
                    same_cnt = 0
                    for j in range(i + 1, len(loading)):
                        if loading_devs[j] == target_dev:
                            next_same_dev_mem += loading[j][1]
                            same_cnt += 1
                            if same_cnt >= num_streams:
                                break
                potential_offload = max(dev_offload_buf, module_offload_mem + next_same_dev_mem)
                if shard_total_mem_per_dev.get(target_dev, 0) <= dev_budget:
                    lowvram_fits = True
                else:
                    lowvram_fits = (dev_mem + module_mem + potential_offload < dev_budget)
            else:
                potential_offload = max(
                    offload_buffer,
                    module_offload_mem + sum([x1[1] for x1 in loading[i + 1 : i + 1 + comfy.model_management.NUM_STREAMS]]),
                )
                lowvram_fits = (not is_cpu_spill) and (mem_counter + module_mem + potential_offload < lowvram_model_memory)

            if (not effective_full_load or is_cpu_spill) and hasattr(m, "comfy_cast_weights"):
                if not lowvram_fits:
                    if shard_plan is not None and target_dev is not None:
                        shard_offload_buf_per_dev[target_dev] = potential_offload
                    offload_buffer = max(offload_buffer, potential_offload)
                    lowvram_weight = True
                    lowvram_counter += 1
                    lowvram_mem_counter += module_mem
                    if hasattr(m, "prev_comfy_cast_weights"):  # Already lowvramed
                        already_lowvram_ids.add(id(m))
                        continue

            cast_weight = self.force_cast_weights
            m.comfy_force_cast_weights = self.force_cast_weights
            if shard_plan is not None:
                qfmt = getattr(m, "quant_format", None)
                if qfmt and qfmt in disabled_quants_by_dev.get(target_dev, ()):
                    m._full_precision_mm = True
            if lowvram_weight:
                if hasattr(m, "comfy_cast_weights"):
                    m.weight_function = []
                    m.bias_function = []

                if weight_key in self.patches:
                    if force_patch_weights or comfy.lora.calculate_shape(self.patches[weight_key], m.weight, weight_key) != m.weight.shape:
                        self.patch_weight_to_device(weight_key)
                    else:
                        _, set_func, convert_func = mp.get_key_weight(self.model, weight_key)
                        m.weight_function = [mp.LowVramPatch(weight_key, self.patches, convert_func, set_func)]
                        patch_counter += 1
                if bias_key in self.patches:
                    if force_patch_weights or comfy.lora.calculate_shape(self.patches[bias_key], m.bias, bias_key) != m.bias.shape:
                        self.patch_weight_to_device(bias_key)
                    else:
                        _, set_func, convert_func = mp.get_key_weight(self.model, bias_key)
                        m.bias_function = [mp.LowVramPatch(bias_key, self.patches, convert_func, set_func)]
                        patch_counter += 1

                cast_weight = True
                offloaded.append((module_mem, n, m, params))
            else:
                if hasattr(m, "comfy_cast_weights"):
                    mp.wipe_lowvram_weight(m)

                if effective_full_load or lowvram_fits:
                    mem_counter += module_mem
                    if shard_plan is not None and target_dev is not None:
                        shard_mem_per_dev[target_dev] = shard_mem_per_dev.get(target_dev, 0) + module_mem
                    load_completely.append((module_mem, n, m, params, target_dev))
                else:
                    if shard_plan is not None and target_dev is not None:
                        shard_offload_buf_per_dev[target_dev] = potential_offload
                    offload_buffer = max(offload_buffer, potential_offload)

            if cast_weight and hasattr(m, "comfy_cast_weights"):
                m.prev_comfy_cast_weights = m.comfy_cast_weights
                m.comfy_cast_weights = True

            if weight_key in self.weight_wrapper_patches:
                m.weight_function.extend(self.weight_wrapper_patches[weight_key])

            if bias_key in self.weight_wrapper_patches:
                m.bias_function.extend(self.weight_wrapper_patches[bias_key])

            wf_mem = mp.move_weight_functions(m, target_dev)
            mem_counter += wf_mem
            if shard_plan is not None and target_dev is not None and wf_mem:
                shard_mem_per_dev[target_dev] = shard_mem_per_dev.get(target_dev, 0) + wf_mem

        load_completely.sort(key=lambda item: item[0], reverse=True)
        for x in load_completely:
            n = x[1]
            m = x[2]
            params = x[3]
            target_dev = x[4]
            if hasattr(m, "comfy_patched_weights"):
                if m.comfy_patched_weights == True:
                    continue

            for param, param_value in params.items():
                if hasattr(m, "comfy_cast_weights") and getattr(param_value, "is_meta", False):
                    comfy.ops.disable_weight_init._zero_init_parameter(m, param)
                key = mp.key_param_name_to_key(n, param)
                self.unpin_weight(key)
                self.patch_weight_to_device(key, device_to=target_dev)
            if shard_plan is not None:
                if comfy.model_management.is_device_cuda(target_dev):
                    torch.cuda.synchronize(target_dev)
            elif comfy.model_management.is_device_cuda(device_to):
                torch.cuda.synchronize()

            logging.debug("lowvram: loaded module regularly {} {}".format(n, m))
            m.comfy_patched_weights = True

        for x in load_completely:
            x[2].to(x[4])

        for x in offloaded:
            n = x[1]
            params = x[3]
            for param in params:
                self.pin_weight_to_device(mp.key_param_name_to_key(n, param))

        if shard_plan is not None:
            handled_ids = (
                {id(x[2]) for x in load_completely}
                | {id(x[2]) for x in offloaded}
                | {id(x[2]) for x in peer_offloaded}
                | already_lowvram_ids
            )
            for n, m in self.model.named_modules():
                if id(m) in handled_ids:
                    continue
                target_dev = _resolve_shard_device(shard_plan, n, device_to)
                if target_dev is None:
                    continue
                for param_name, param in list(m.named_parameters(recurse=False)):
                    if param is None or getattr(param, "is_meta", False):
                        continue
                    key = mp.key_param_name_to_key(n, param_name)
                    self.unpin_weight(key)
                    self.patch_weight_to_device(key, device_to=target_dev)
                    cur_param = m._parameters.get(param_name)
                    if cur_param is not None and not getattr(cur_param, "is_meta", False):
                        if cur_param.device != target_dev:
                            comfy.utils.set_attr_param(self.model, key, cur_param.to(device=target_dev))
                        pbytes = _tensor_nbytes(m._parameters.get(param_name))
                        mem_counter += pbytes
                        shard_mem_per_dev[target_dev] = shard_mem_per_dev.get(target_dev, 0) + pbytes
                persistent_bufs = {
                    bname
                    for bname in m._buffers.keys()
                    if bname not in getattr(m, "_non_persistent_buffers_set", ())
                }
                for buf_name, buf in list(m.named_buffers(recurse=False)):
                    if buf is None or getattr(buf, "is_meta", False):
                        continue
                    if buf.device != target_dev:
                        m._buffers[buf_name] = buf.to(device=target_dev)
                    if buf_name in persistent_bufs:
                        bbytes = _tensor_nbytes(m._buffers.get(buf_name))
                        mem_counter += bbytes
                        shard_mem_per_dev[target_dev] = shard_mem_per_dev.get(target_dev, 0) + bbytes
                wf_mem = mp.move_weight_functions(m, target_dev)
                if wf_mem:
                    mem_counter += wf_mem
                    shard_mem_per_dev[target_dev] = shard_mem_per_dev.get(target_dev, 0) + wf_mem

        per_dev = getattr(self.model, "model_loaded_weight_memory_per_device", None)
        extra_primary_before = per_dev.get(device_to, 0) if isinstance(per_dev, dict) else 0
        peer_mem_counter = 0
        if peer_offloaded:
            from modules_forge import vram_pool

            for _mod_mem, n, m, params, peer_dev in peer_offloaded:
                if getattr(m, "_peer_source_device", None) == peer_dev:
                    peer_mem_counter += _mod_mem
                    continue
                peer_mem_counter += vram_pool.park_module_on_peer(self, n, m, params, peer_dev, device_to)
        if isinstance(per_dev, dict) and shard_plan is None:
            mem_counter += max(0, per_dev.get(device_to, 0) - extra_primary_before)

        if shard_plan is not None and shard_budget_cache:
            finite_budgets = [b for b in shard_budget_cache.values() if b < 1e32]
            usable_stat = "{:.2f} MB usable,".format(sum(finite_budgets) / (1024 * 1024)) if finite_budgets else ""
        else:
            usable_stat = "{:.2f} MB usable,".format(lowvram_model_memory / (1024 * 1024)) if lowvram_model_memory < 1e32 else ""
        if lowvram_counter > 0 or len(peer_offloaded) > 0:
            if len(peer_offloaded) > 0:
                logging.info(
                    "loaded partially; {} {:.2f} MB loaded, {:.2f} MB offloaded, {:.2f} MB peer-parked, {:.2f} MB buffer reserved, lowvram patches: {}".format(
                        usable_stat,
                        mem_counter / (1024 * 1024),
                        lowvram_mem_counter / (1024 * 1024),
                        peer_mem_counter / (1024 * 1024),
                        offload_buffer / (1024 * 1024),
                        patch_counter,
                    )
                )
            else:
                logging.info(
                    "loaded partially; {} {:.2f} MB loaded, {:.2f} MB offloaded, {:.2f} MB buffer reserved, lowvram patches: {}".format(
                        usable_stat,
                        mem_counter / (1024 * 1024),
                        lowvram_mem_counter / (1024 * 1024),
                        offload_buffer / (1024 * 1024),
                        patch_counter,
                    )
                )
            self.model.model_lowvram = True
        else:
            logging.info("loaded completely; {} {:.2f} MB loaded, full load: {}".format(usable_stat, mem_counter / (1024 * 1024), effective_full_load))
            self.model.model_lowvram = False
            if effective_full_load and shard_plan is None:
                self.model.to(device_to)
                mem_counter = self.model_size()

        self.model.lowvram_patch_counter += patch_counter
        self.model.device = device_to
        self.model._loaded_shard_plan = shard_plan
        if shard_plan is not None:
            total_sharded = sum(shard_mem_per_dev.values())
            self.model.model_loaded_weight_memory = total_sharded if total_sharded > 0 else mem_counter
            if not isinstance(per_dev, dict):
                per_dev = {}
                self.model.model_loaded_weight_memory_per_device = per_dev
            per_dev.clear()
            per_dev.update(shard_mem_per_dev)
        else:
            self.model.model_loaded_weight_memory = mem_counter
            if isinstance(per_dev, dict) and (len(peer_offloaded) > 0 or per_dev):
                per_dev[device_to] = mem_counter
        self.model.model_offload_buffer_memory = offload_buffer
        self.model.current_weight_patches_uuid = self.patches_uuid

        for callback in self.get_all_callbacks(mp.CallbacksMP.ON_LOAD):
            callback(self, device_to, lowvram_model_memory, force_patch_weights, full_load)

        self.apply_hooks(self.forced_hooks, force_apply=True)


def _multigpu_mp_partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
    with self.use_ejected(skip_and_inject_on_exit_only=True):
        shard_plan = getattr(self, "shard_plan", None)
        shard_plan_changed = getattr(self.model, "_loaded_shard_plan", None) is not shard_plan
        tp_plan = getattr(self, "tp_plan", None)
        tp_plan_changed = getattr(self.model, "_loaded_tp_plan", None) is not tp_plan
        used = self.model.model_loaded_weight_memory
        per_dev_before = getattr(self.model, "model_loaded_weight_memory_per_device", None)
        primary_used_before = (
            int(per_dev_before.get(device_to, 0) or 0)
            if isinstance(per_dev_before, dict) and per_dev_before
            else used
        )
        unpatch_weights = (
            (shard_plan_changed and used > 0)
            or (
                self.model.current_weight_patches_uuid is not None
                and (self.model.current_weight_patches_uuid != self.patches_uuid or force_patch_weights)
            )
        )
        self.unpatch_model(self.offload_device, unpatch_weights=unpatch_weights)
        if unpatch_weights:
            per_dev_after = getattr(self.model, "model_loaded_weight_memory_per_device", None)
            primary_used_after = (
                int(per_dev_after.get(device_to, 0) or 0)
                if isinstance(per_dev_after, dict) and per_dev_after
                else self.model.model_loaded_weight_memory
            )
            extra_memory += max(0, primary_used_before - primary_used_after)

        self.patch_model(load_weights=False)
        if extra_memory < 0 and not unpatch_weights:
            self.partially_unload(self.offload_device, -extra_memory, force_patch_weights=force_patch_weights)
            return 0
        full_load = False
        if (
            self.model.model_lowvram == False
            and self.model.model_loaded_weight_memory > 0
            and not shard_plan_changed
            and not tp_plan_changed
        ):
            self.apply_hooks(self.forced_hooks, force_apply=True)
            return 0
        effective_extra = extra_memory
        load_lowvram_memory = self.model.model_loaded_weight_memory + effective_extra
        if tp_plan is not None:
            tp_devs = list(getattr(tp_plan, "devices", None) or ())
            if len(tp_devs) > 1 and effective_extra < 1e30:
                seen_tp = {device_to}
                for td in tp_devs:
                    td_norm = torch.device(td) if isinstance(td, str) else td
                    if td_norm is None or td_norm in seen_tp:
                        continue
                    seen_tp.add(td_norm)
                    effective_extra += _safe_device_free_memory(td_norm)
            load_lowvram_memory = self.model.model_loaded_weight_memory + effective_extra
            full_load = True
        elif shard_plan is not None:
            per_dev_used = getattr(self.model, "model_loaded_weight_memory_per_device", None)
            primary_used = (
                int(per_dev_used.get(device_to, 0) or 0)
                if isinstance(per_dev_used, dict) and device_to in per_dev_used
                else self.model.model_loaded_weight_memory
            )
            load_lowvram_memory = primary_used + extra_memory
            plan_hybrid = bool(getattr(shard_plan, "hybrid_vbar", False))
            raw_budgets = getattr(shard_plan, "device_budgets", None)
            if callable(raw_budgets):
                raw_budgets = raw_budgets()
            norm_budgets: dict[torch.device, int] = {}
            if isinstance(raw_budgets, dict):
                for bdev, bval in raw_budgets.items():
                    if bval is None:
                        continue
                    bdev_norm = torch.device(bdev) if isinstance(bdev, str) else bdev
                    if bdev_norm is not None:
                        norm_budgets[bdev_norm] = max(0, int(bval))
            if not plan_hybrid:
                stage_devs = list(getattr(shard_plan, "stage_devices", None) or ())
                plan_dev_bytes = getattr(shard_plan, "device_bytes", None)
                if callable(plan_dev_bytes):
                    plan_dev_bytes = plan_dev_bytes()
                fits_all = True
                if isinstance(plan_dev_bytes, dict) and plan_dev_bytes:
                    for sd in stage_devs:
                        sd_norm = torch.device(sd) if isinstance(sd, str) else sd
                        if sd_norm is None:
                            continue
                        need = int(plan_dev_bytes.get(sd_norm, 0) or 0)
                        if sd_norm == device_to:
                            avail = min(load_lowvram_memory, norm_budgets[sd_norm]) if sd_norm in norm_budgets else load_lowvram_memory
                        elif sd_norm in norm_budgets:
                            avail = norm_budgets[sd_norm]
                        else:
                            peer_free = _safe_device_free_memory(sd_norm)
                            avail = peer_free if peer_free > 0 else load_lowvram_memory
                        if need > avail:
                            fits_all = False
                            break
                else:
                    total_avail = load_lowvram_memory
                    if len(stage_devs) > 1 and total_avail < 1e30:
                        seen_stage = {device_to}
                        for sd in stage_devs:
                            sd_norm = torch.device(sd) if isinstance(sd, str) else sd
                            if sd_norm is None or sd_norm in seen_stage:
                                continue
                            seen_stage.add(sd_norm)
                            total_avail += norm_budgets.get(sd_norm, _safe_device_free_memory(sd_norm))
                    fits_all = total_avail >= self.model_size()
                if fits_all:
                    full_load = True
        elif self.model.model_loaded_weight_memory + effective_extra > self.model_size():
            full_load = True
        current_used = self.model.model_loaded_weight_memory
        try:
            self.load(
                device_to,
                lowvram_model_memory=load_lowvram_memory,
                force_patch_weights=force_patch_weights,
                full_load=full_load,
            )
        except Exception as e:
            self.detach()
            raise e

        return self.model.model_loaded_weight_memory - current_used


def _dyn_loaded_size_by_device(self) -> dict[torch.device, int]:
    shard_plan = getattr(self, "shard_plan", None)
    per_dev = getattr(self.model, "model_loaded_weight_memory_per_device", None)
    if shard_plan is not None and getattr(shard_plan, "hybrid_vbar", False):
        result = dict(per_dev) if per_dev else {}
        for dev, vbar in self.model.dynamic_vbars.items():
            if vbar is not None:
                result[dev] = result.get(dev, 0) + vbar.loaded_size()
        if not result:
            result[self.load_device] = self.loaded_size()
        return result
    if per_dev:
        result = dict(per_dev)
        vbar = self._vbar_get()
        vbar_loaded = vbar.loaded_size() if vbar is not None else 0
        if self.load_device in result:
            result[self.load_device] = result[self.load_device] + vbar_loaded
        else:
            result[self.load_device] = vbar_loaded + self.model.model_loaded_weight_memory
        return result
    return {self.load_device: self.loaded_size()}


def _dyn_partially_unload_device(self, device, memory_to_free) -> int:
    import comfy.model_patcher as mp

    freed = super(mp.ModelPatcherDynamic, self).partially_unload_device(device, memory_to_free)
    if device is not None and memory_to_free is not None and memory_to_free > freed:
        dev = torch.device(device) if isinstance(device, str) else device
        vbar = self.model.dynamic_vbars.get(dev)
        if vbar is not None:
            freed += vbar.free_memory(memory_to_free - freed)
    return freed


def _align_vbar_watermark_bytes(cap_bytes: int) -> int:
    cap = int(cap_bytes)
    if cap <= 0:
        return 0
    if cap >= _VBAR_PAGE_BYTES:
        return (cap // _VBAR_PAGE_BYTES) * _VBAR_PAGE_BYTES
    return cap


def _apply_vbar_watermark_cap(vbar, cap_bytes: int) -> None:
    if vbar is None:
        return
    aligned = _align_vbar_watermark_bytes(cap_bytes)
    if hasattr(vbar, "set_watermark"):
        vbar.set_watermark(aligned)
    elif hasattr(vbar, "set_watermark_limit"):
        vbar.set_watermark_limit(aligned)


def _clear_module_vbar_state(module) -> None:
    for attr in ("_v", "_v_block", "_v_signature", "_v_weight", "_v_bias", "_v_relayout", "_prefetch"):
        module.__dict__.pop(attr, None)
    group = getattr(module, "_combined_linear", None)
    if group is not None:
        group._v = None
        group._v_weight = None


def _compute_vbar_layout_key(self, *, hybrid_pp: bool, shard_plan, use_peer_plan: bool, peer_plan) -> tuple:
    if hybrid_pp:
        stage_devs = tuple(
            str(torch.device(d) if isinstance(d, str) else d)
            for d in (getattr(shard_plan, "stage_devices", None) or ())
        )
        stage_ranges = tuple(tuple(r) for r in (getattr(shard_plan, "stage_ranges", None) or ()))
        mod_map = tuple(
            sorted((str(k), str(v)) for k, v in (getattr(shard_plan, "module_device_map", None) or {}).items())
        )
        return ("hybrid_pp", str(self.load_device), stage_devs, stage_ranges, mod_map)
    if use_peer_plan:
        mod_map = tuple(
            sorted((str(k), str(v)) for k, v in (getattr(peer_plan, "module_device_map", None) or {}).items())
        )
        spill = tuple(sorted(str(k) for k in (getattr(peer_plan, "cpu_spill_modules", None) or ())))
        return ("tier1_peer", str(self.load_device), mod_map, spill)
    return ("single", str(self.load_device))


def _reset_all_dynamic_vbars(self, keep_active_devs: set[torch.device] | None = None) -> None:
    """Synchronize, clear pending casts/queues/module VBAR attrs, and close every VBAR on *self.model*."""
    import comfy.model_management
    import comfy.model_prefetch

    dynamic_vbars = getattr(self.model, "dynamic_vbars", None)
    dynamic_pins = getattr(self.model, "dynamic_pins", None)
    per_dev = getattr(self.model, "model_loaded_weight_memory_per_device", None)

    comfy.model_management.synchronize()
    if torch.cuda.is_initialized() and torch.cuda.is_available() and isinstance(dynamic_vbars, dict):
        for dev in list(dynamic_vbars.keys()):
            if getattr(dev, "type", None) == "cuda":
                try:
                    torch.cuda.synchronize(dev)
                except Exception:
                    pass

    cleanup_casts = getattr(comfy.model_management, "cleanup_vbar_casts", None)
    if callable(cleanup_casts):
        try:
            cleanup_casts()
        except Exception:
            pass

    try:
        comfy.model_prefetch.cleanup_prefetch_queues(all_threads=True)
    except TypeError:
        comfy.model_prefetch.cleanup_prefetch_queues()

    for m in self.model.modules():
        _clear_module_vbar_state(m)

    if isinstance(dynamic_vbars, dict):
        for dev in list(dynamic_vbars.keys()):
            vbar = dynamic_vbars.pop(dev, None)
            if vbar is not None:
                vbar.close()

    if isinstance(per_dev, dict):
        per_dev.clear()

    keep_devs = keep_active_devs or set()
    if isinstance(dynamic_pins, dict):
        for pin_dev, pin_info in dynamic_pins.items():
            if pin_dev not in keep_devs and isinstance(pin_info, dict) and pin_info.get("active"):
                pin_info["active"] = False


def _cleanup_stale_dynamic_vbars(self, keep_vbar_devs: set[torch.device]) -> None:
    """Close & unpin stale peer dynamic VBARs and deactivate peer pins outside *keep_vbar_devs*."""
    import comfy.model_management
    import comfy.model_prefetch
    import comfy_aimdo.model_vbar

    dynamic_vbars = getattr(self.model, "dynamic_vbars", None)
    dynamic_pins = getattr(self.model, "dynamic_pins", None)
    per_dev = getattr(self.model, "model_loaded_weight_memory_per_device", None)

    stale_devs = (
        [dev for dev in list(dynamic_vbars.keys()) if dev not in keep_vbar_devs]
        if isinstance(dynamic_vbars, dict)
        else []
    )
    if stale_devs:
        comfy.model_management.synchronize()
        comfy.model_prefetch.cleanup_prefetch_queues()
        stale_vbar_ids = {
            id(dynamic_vbars[dev])
            for dev in stale_devs
            if dynamic_vbars.get(dev) is not None
        }
        if stale_vbar_ids:
            for m in self.model.modules():
                mv = getattr(m, "_v", None)
                if isinstance(mv, tuple) and mv and id(mv[0]) in stale_vbar_ids:
                    try:
                        comfy_aimdo.model_vbar.vbar_unpin(mv)
                    except Exception:
                        pass
                    for attr in ("_v", "_v_block", "_v_signature", "_v_weight", "_v_bias"):
                        m.__dict__.pop(attr, None)
                else:
                    mv_blk = getattr(m, "_v_block", None)
                    if isinstance(mv_blk, tuple) and mv_blk and id(mv_blk[0]) in stale_vbar_ids:
                        m.__dict__.pop("_v_block", None)
                group = getattr(m, "_combined_linear", None)
                if group is not None:
                    gv = getattr(group, "_v", None)
                    if isinstance(gv, tuple) and gv and id(gv[0]) in stale_vbar_ids:
                        group._v = None
                        group._v_weight = None
        for stale_dev in stale_devs:
            stale_vbar = dynamic_vbars.pop(stale_dev, None)
            if stale_vbar is not None:
                stale_vbar.close()
            if isinstance(per_dev, dict):
                per_dev.pop(stale_dev, None)

    if isinstance(dynamic_pins, dict):
        for pin_dev, pin_info in dynamic_pins.items():
            if pin_dev not in keep_vbar_devs and isinstance(pin_info, dict) and pin_info.get("active"):
                pin_info["active"] = False
            if pin_dev not in keep_vbar_devs and isinstance(per_dev, dict):
                per_dev.pop(pin_dev, None)


def _multigpu_dyn_load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False, dirty=False):
    import tqdm
    import comfy.lora
    import comfy.memory_management
    import comfy.model_management
    import comfy.model_patcher as mp
    import comfy.model_prefetch
    import comfy.quant_ops
    import comfy.utils
    import comfy_aimdo.host_buffer
    import comfy_aimdo.model_vbar

    assert not force_patch_weights
    assert not full_load
    assert device_to == self.load_device

    num_patches = 0
    allocated_size = 0
    self.restore_loaded_backups()

    with self.use_ejected():
        self.unpatch_hooks()

        pin_state = self.model.dynamic_pins[self.load_device]
        shard_plan = getattr(self, "shard_plan", None)
        hybrid_pp = shard_plan is not None and bool(getattr(shard_plan, "hybrid_vbar", False))
        peer_plan = getattr(self, "peer_offload_plan", None)
        use_peer_plan = (not hybrid_pp) and peer_plan is not None and not getattr(self.model, "comfy_writable", False)
        get_modules = getattr(self.model, "get_dynamic_vram__modules", None)
        modules = None if get_modules is None else frozenset(m for root in get_modules() for m in root.modules())
        keep_vbar_devs: set[torch.device] = {self.load_device}
        if hybrid_pp:
            for sd in list(getattr(shard_plan, "stage_devices", None) or ()):
                sd_norm = torch.device(sd) if isinstance(sd, str) else sd
                if sd_norm is not None:
                    keep_vbar_devs.add(sd_norm)
        layout_key = _compute_vbar_layout_key(
            self,
            hybrid_pp=hybrid_pp,
            shard_plan=shard_plan,
            use_peer_plan=use_peer_plan,
            peer_plan=peer_plan,
        )
        prev_layout_key = getattr(self.model, "_multigpu_vbar_layout_key", None)
        modules_changed = modules != pin_state["load_modules"]
        has_existing_v = any(hasattr(m, "_v") for m in self.model.modules())
        layout_changed = (prev_layout_key != layout_key) and (prev_layout_key is not None or has_existing_v)
        if (modules_changed or layout_changed) and (self.model.dynamic_vbars or has_existing_v):
            _reset_all_dynamic_vbars(self, keep_active_devs=keep_vbar_devs)
        self.model._multigpu_vbar_layout_key = layout_key
        pin_state["load_modules"] = modules
        _cleanup_stale_dynamic_vbars(self, keep_vbar_devs)
        vbar = self._vbar_get(create=True)
        vbar_by_dev: dict[torch.device, object] = {}
        dev_budgets: dict[torch.device, int] = {}
        hybrid_mem_per_dev: dict[torch.device, int] = {}
        if hybrid_pp:
            raw_budgets = getattr(shard_plan, "device_budgets", None)
            if callable(raw_budgets):
                raw_budgets = raw_budgets()
            if isinstance(raw_budgets, dict):
                for bdev, bval in raw_budgets.items():
                    if bval is None:
                        continue
                    bdev_norm = torch.device(bdev) if isinstance(bdev, str) else bdev
                    if bdev_norm is not None and int(bval) >= 0:
                        dev_budgets[bdev_norm] = int(bval)
            if vbar is not None:
                vbar_by_dev[self.load_device] = vbar
            hybrid_mem_per_dev[self.load_device] = 0
            for sd in list(getattr(shard_plan, "stage_devices", None) or ()):
                sd_norm = torch.device(sd) if isinstance(sd, str) else sd
                if sd_norm is None:
                    continue
                hybrid_mem_per_dev.setdefault(sd_norm, 0)
                self.register_load_device(sd_norm)
                self.model.dynamic_pins[sd_norm]["active"] = True
                stage_vbar = self._vbar_get(create=True, device=sd_norm)
                if stage_vbar is not None:
                    stage_vbar.prioritize()
                    vbar_by_dev[sd_norm] = stage_vbar
        if not pin_state["hostbufs_initialized"]:
            hostbuf_size = comfy.model_management.pinned_hostbuf_size(self.model_size())
            pin_state["weights"] = (comfy_aimdo.host_buffer.HostBuffer(0, 64 * 1024 * 1024, hostbuf_size), [], [-1], [0], [0], {})
            pin_state["patches"] = (comfy_aimdo.host_buffer.HostBuffer(0, 8 * 1024 * 1024, hostbuf_size), [], [-1], [0], [0], {})
            pin_state["weights-loaded"] = (comfy_aimdo.host_buffer.HostBuffer(0, 64 * 1024 * 1024, hostbuf_size), [], [-1], [0], [0], {})
            pin_state["patches-loaded"] = (comfy_aimdo.host_buffer.HostBuffer(0, 8 * 1024 * 1024, hostbuf_size), [], [-1], [0], [0], {})
            pin_state["weights-fast"] = (comfy_aimdo.host_buffer.HostBuffer(0, 64 * 1024 * 1024, hostbuf_size), [], [-1], [0], [0], {})
            pin_state["patches-fast"] = (comfy_aimdo.host_buffer.HostBuffer(0, 8 * 1024 * 1024, hostbuf_size), [], [-1], [0], [0], {})
            pin_state["hostbufs_initialized"] = True
        pin_state["failed"] = False
        pin_state["active"] = True
        if vbar is not None:
            vbar.prioritize()

        loading = self._load_list(for_dynamic=True, default_device=None if hybrid_pp else device_to, modules=modules)
        loading.sort()

        get_units = getattr(self.model, "get_dynamic_vram__units", None)
        dynamic_units, last_dynamic_units = get_units() if get_units is not None else ([], [])
        dynamic_units = list(dynamic_units)
        last_dynamic_units = list(last_dynamic_units)
        loading_by_module = {entry[-2]: entry for entry in loading}

        def unit_loading(units, loading_out):
            for unit in units:
                unit_modules = unit if isinstance(unit, (list, tuple)) else (unit,)
                unit_mods = []
                for root in unit_modules:
                    for module in root.modules():
                        if module not in loading_by_module or module in unit_mods:
                            continue
                        group = getattr(module, "_combined_linear", None)
                        unit_mods.extend(group.linears if group is not None else (module,))
                for index, module in enumerate(unit_mods):
                    loading_out.append((*loading_by_module.pop(module), unit if index == len(unit_mods) - 1 else None))

        loading = []
        unit_loading(dynamic_units, loading)
        last_loading = []
        unit_loading(last_dynamic_units, last_loading)
        loading.extend((*entry, None) for entry in loading_by_module.values())
        loading.extend(last_loading)
        if use_peer_plan:
            non_spill_loading = []
            spill_loading = []
            for entry in loading:
                if peer_plan.is_cpu_spill(entry[-4]):
                    spill_loading.append(entry)
                else:
                    non_spill_loading.append(entry)
            loading = non_spill_loading + spill_loading
        v_block = None
        block_has_peer = False

        for x in loading:
            *_, module_mem, n, m, params, end_of_block = x
            target_dev = _resolve_shard_device(shard_plan, n, device_to) if hybrid_pp else device_to
            target_vbar = vbar_by_dev.get(target_dev, vbar) if hybrid_pp else vbar

            peer_dev = peer_plan.peer_device_for(n, m) if use_peer_plan else None
            if peer_dev is not None and peer_dev != device_to and getattr(peer_dev, "type", None) != "cpu":
                if hasattr(m, "_v"):
                    try:
                        comfy_aimdo.model_vbar.vbar_unpin(m._v)
                    except Exception:
                        pass
                    delattr(m, "_v")
                for stale_attr in ("_v_block", "_v_signature", "_v_weight", "_v_bias"):
                    m.__dict__.pop(stale_attr, None)
                group = getattr(m, "_combined_linear", None)
                if group is not None:
                    group._v = None
                    group._v_weight = None
                if hasattr(m, "comfy_cast_weights"):
                    m.comfy_cast_weights = True
                    m.seed_key = n
                    m._pin_state = pin_state
                    m.weight_lowvram_function = None
                    m.bias_lowvram_function = None
                    w_key = mp.key_param_name_to_key(n, "weight")
                    b_key = mp.key_param_name_to_key(n, "bias")
                    m.weight_function = list(self.weight_wrapper_patches.get(w_key, ()))
                    m.bias_function = list(self.weight_wrapper_patches.get(b_key, ()))
                    mp.move_weight_functions(m, device_to)
                from modules_forge import vram_pool

                vram_pool.park_module_on_peer(self, n, m, params, peer_dev, device_to)
                block_has_peer = True
                if end_of_block is not None:
                    unit = end_of_block
                    (unit[0] if isinstance(unit, (list, tuple)) else unit)._v_block = None
                    v_block = None
                    block_has_peer = False
                continue

            def set_dirty(item, is_dirty):
                if is_dirty or not hasattr(item, "_v_signature"):
                    item._v_signature = None

            def setup_param(patcher_self, mod, name, param_key):
                nonlocal num_patches
                key = mp.key_param_name_to_key(name, param_key)

                weight_function = []

                weight, _, _ = mp.get_key_weight(patcher_self.model, key)
                if weight is None:
                    return (False, 0)
                if key in patcher_self.patches:
                    if comfy.lora.calculate_shape(patcher_self.patches[key], weight, key) != weight.shape:
                        return (True, 0)
                    lowvram_patch = mp.LowVramPatch(key, patcher_self.patches)
                    lowvram_patch._pin_state = pin_state
                    setattr(mod, param_key + "_lowvram_function", lowvram_patch)
                    num_patches += 1
                else:
                    setattr(mod, param_key + "_lowvram_function", None)

                if key in patcher_self.weight_wrapper_patches:
                    weight_function.extend(patcher_self.weight_wrapper_patches[key])
                setattr(mod, param_key + "_function", weight_function)
                geometry = weight
                if not isinstance(weight, comfy.quant_ops.QuantizedTensor):
                    model_dtype = getattr(mod, param_key + "_comfy_model_dtype", None) or weight.dtype
                    weight._model_dtype = model_dtype
                    geometry = comfy.memory_management.TensorGeometry(shape=weight.shape, dtype=model_dtype)
                return (False, comfy.memory_management.vram_aligned_size(geometry))

            def force_load_param(patcher_self, param_key, dest_dev):
                key = mp.key_param_name_to_key(n, param_key)
                weight, _, _ = mp.get_key_weight(patcher_self.model, key)
                if weight is None:
                    return
                if key in patcher_self.backup:
                    comfy.utils.set_attr_param(patcher_self.model, key, patcher_self.backup[key].weight)
                patcher_self.patch_weight_to_device(key, device_to=dest_dev, force_cast=True)
                weight, _, _ = mp.get_key_weight(patcher_self.model, key)
                if weight is not None:
                    nbytes = weight.numel() * weight.element_size()
                    patcher_self.model.model_loaded_weight_memory += nbytes
                    if hybrid_pp and dest_dev is not None:
                        hybrid_mem_per_dev[dest_dev] = hybrid_mem_per_dev.get(dest_dev, 0) + nbytes

            if hasattr(m, "comfy_cast_weights"):
                m.comfy_cast_weights = True
                m.seed_key = n
                m._pin_state = pin_state
                set_dirty(m, dirty)

                if module_mem > 16 * 1024 or self.model.comfy_writable:
                    force_load, v_weight_size = setup_param(self, m, n, "weight")
                    force_load_bias, v_weight_bias = setup_param(self, m, n, "bias")
                    force_load = force_load or force_load_bias
                    v_weight_size += v_weight_bias
                    if force_load:
                        logging.info(f"Module {n} has resizing Lora - force loading")
                else:
                    force_load = True

                if force_load:
                    if hasattr(m, "_v"):
                        _clear_module_vbar_state(m)
                    force_load_param(self, "weight", target_dev)
                    force_load_param(self, "bias", target_dev)
                else:
                    if target_vbar is not None:
                        if hasattr(m, "_v") and m._v[0] is not target_vbar:
                            _clear_module_vbar_state(m)
                            m._v_signature = None
                        if not hasattr(m, "_v"):
                            m._v = target_vbar.alloc(v_weight_size)
                    allocated_size += v_weight_size

                for param in params:
                    if param not in ("weight", "bias"):
                        force_load_param(self, param, target_dev)
            else:
                for param in params:
                    key = mp.key_param_name_to_key(n, param)
                    weight, _, _ = mp.get_key_weight(self.model, key)
                    if key not in self.backup:
                        self.backup[key] = collections.namedtuple("Dimension", ["weight", "inplace_update"])(weight, False)
                    model_dtype = getattr(m, param + "_comfy_model_dtype", None)
                    casted_weight = weight.to(dtype=model_dtype, device=target_dev)
                    comfy.utils.set_attr_param(self.model, key, casted_weight)
                    nbytes = casted_weight.numel() * casted_weight.element_size()
                    self.model.model_loaded_weight_memory += nbytes
                    if hybrid_pp and target_dev is not None:
                        hybrid_mem_per_dev[target_dev] = hybrid_mem_per_dev.get(target_dev, 0) + nbytes

            mp.move_weight_functions(m, target_dev)

            if hasattr(m, "_v"):
                if v_block is None or v_block[0] is not m._v[0]:
                    v_block = m._v
                else:
                    v_block = (v_block[0], v_block[1], max(v_block[2], m._v[1] + m._v[2] - v_block[1]))
            if end_of_block is not None:
                unit = end_of_block
                (unit[0] if isinstance(unit, (list, tuple)) else unit)._v_block = None if block_has_peer else v_block
                v_block = None
                block_has_peer = False

        if hybrid_pp:
            # Non-leaf modules skipped by _load_list(default_device=None) need direct params on their shard device.
            loaded_mod_ids = {id(x[-3]) for x in loading}
            for n, m in self.model.named_modules():
                if id(m) in loaded_mod_ids:
                    continue
                if modules is not None and m not in modules:
                    continue
                direct_params = list(m.named_parameters(recurse=False))
                if not direct_params:
                    continue
                target_dev = _resolve_shard_device(shard_plan, n, device_to)
                for param_name, param in direct_params:
                    if param is None or getattr(param, "is_meta", False):
                        continue
                    key = mp.key_param_name_to_key(n, param_name)
                    if key not in self.backup:
                        self.backup[key] = collections.namedtuple("Dimension", ["weight", "inplace_update"])(param, False)
                    model_dtype = getattr(m, param_name + "_comfy_model_dtype", None)
                    casted_weight = param.to(dtype=model_dtype, device=target_dev)
                    comfy.utils.set_attr_param(self.model, key, casted_weight)
                    nbytes = casted_weight.numel() * casted_weight.element_size()
                    self.model.model_loaded_weight_memory += nbytes
                    if target_dev is not None:
                        hybrid_mem_per_dev[target_dev] = hybrid_mem_per_dev.get(target_dev, 0) + nbytes

        for key, buf in self.model.named_buffers(recurse=True):
            module, buf_name = comfy.utils.resolve_attr(self.model, key)
            if modules is not None and module not in modules:
                continue
            if key not in self.backup_buffers:
                self.backup_buffers[key] = (module, buf)
            model_dtype = getattr(module, buf_name + "_comfy_model_dtype", None)
            buf_dev = _resolve_shard_device(shard_plan, key.rpartition(".")[0], device_to) if hybrid_pp else device_to
            casted_buf = buf.to(dtype=model_dtype, device=buf_dev)
            comfy.utils.set_attr_buffer(self.model, key, casted_buf)
            nbytes = casted_buf.numel() * casted_buf.element_size()
            self.model.model_loaded_weight_memory += nbytes
            if hybrid_pp and buf_dev is not None:
                hybrid_mem_per_dev[buf_dev] = hybrid_mem_per_dev.get(buf_dev, 0) + nbytes

        force_load_stat = (
            f" Force pre-loaded {len(self.backup)} weights: {self.model.model_loaded_weight_memory // 1024} KB."
            if len(self.backup) > 0
            else ""
        )
        log_key = (self.patches_uuid, allocated_size, num_patches, len(self.backup), self.model.model_loaded_weight_memory)
        in_loop = bool(getattr(tqdm.tqdm, "_instances", None))
        level = logging.DEBUG if in_loop and getattr(self, "_last_prepare_log_key", None) == log_key else logging.INFO
        self._last_prepare_log_key = log_key
        logging.log(
            level,
            f"Model {self.model.__class__.__name__} prepared for dynamic VRAM loading. {allocated_size // (1024 ** 2)}MB Staged. {num_patches} patches attached.{force_load_stat}",
        )

        self.model.device = device_to
        self.model.current_weight_patches_uuid = self.patches_uuid
        per_dev = getattr(self.model, "model_loaded_weight_memory_per_device", None)
        if hybrid_pp:
            if not isinstance(per_dev, dict):
                per_dev = {}
                self.model.model_loaded_weight_memory_per_device = per_dev
            per_dev.clear()
            per_dev.update(hybrid_mem_per_dev)
        elif isinstance(per_dev, dict) and per_dev:
            per_dev[device_to] = self.model.model_loaded_weight_memory

        # Ensure zero pages are pinned before lowering watermarks AFTER prioritize() and buffer loads.
        cleanup_casts = getattr(comfy.model_management, "cleanup_vbar_casts", None)
        if callable(cleanup_casts):
            try:
                cleanup_casts()
            except Exception:
                pass
        if hybrid_pp:
            for dev_k, stage_vbar in vbar_by_dev.items():
                dev_budget = dev_budgets.get(dev_k)
                if dev_budget is not None and dev_budget >= 0:
                    vbar_cap = max(0, int(dev_budget) - int(hybrid_mem_per_dev.get(dev_k, 0) or 0))
                    _apply_vbar_watermark_cap(stage_vbar, vbar_cap)
        elif use_peer_plan and vbar is not None:
            primary_budget = getattr(peer_plan, "primary_budget_bytes", None)
            if primary_budget is not None and int(primary_budget) > 0:
                vbar_cap = max(0, int(primary_budget) - int(self.model.model_loaded_weight_memory or 0))
                _apply_vbar_watermark_cap(vbar, vbar_cap)

        for callback in self.get_all_callbacks(mp.CallbacksMP.ON_LOAD):
            callback(self, device_to, lowvram_model_memory, force_patch_weights, full_load)

        self.apply_hooks(self.forced_hooks, force_apply=True)


def _install_model_patcher() -> None:
    global _ORIG_MP_INIT, _ORIG_MP_CLONE, _ORIG_MP_MATCH_MULTIGPU_CLONES
    global _ORIG_MP_UNPIN_ALL_WEIGHTS, _ORIG_MP_LOAD, _ORIG_MP_UNPATCH_MODEL
    global _ORIG_MP_PARTIALLY_LOAD, _ORIG_MP_DETACH, _ORIG_MP_CLEANUP
    global _ORIG_DYN_VBAR_GET, _ORIG_DYN_LOADED_SIZE, _ORIG_DYN_RESTORE_LOADED_BACKUPS
    global _ORIG_DYN_LOAD, _ORIG_DYN_PARTIALLY_UNLOAD

    import comfy.memory_management
    import comfy.model_patcher as mp
    import comfy.utils
    import comfy_aimdo.model_vbar

    MP = mp.ModelPatcher
    MPD = mp.ModelPatcherDynamic

    # Class defaults so ModelPatcher instances constructed before lazy install()
    # still resolve MultiGPU plan attributes cleanly without AttributeError.
    MP.shard_plan = None
    MP.peer_offload_plan = None
    MP.tp_wrapper = None
    MP.tp_plan = None

    # Attach 5 new methods on ModelPatcher
    MP.loaded_devices = _mp_loaded_devices
    MP.model_size_by_device = _mp_model_size_by_device
    MP.loaded_size_by_device = _mp_loaded_size_by_device
    MP.restore_peer_backups = _mp_restore_peer_backups
    MP.partially_unload_device = _mp_partially_unload_device

    # Wrap ModelPatcher.__init__
    _ORIG_MP_INIT = MP.__init__

    @functools.wraps(_ORIG_MP_INIT)
    def _mp_init(self, *args, **kwargs):
        _ORIG_MP_INIT(self, *args, **kwargs)
        self.shard_plan = None
        self.peer_offload_plan = None
        self.peer_backup = {}
        self.tp_wrapper = None
        self.tp_plan = None
        if not hasattr(self.model, "model_loaded_weight_memory_per_device"):
            self.model.model_loaded_weight_memory_per_device = {}

    MP.__init__ = _mp_init

    # Wrap ModelPatcher.clone
    _ORIG_MP_CLONE = MP.clone

    @functools.wraps(_ORIG_MP_CLONE)
    def _mp_clone(self, *args, **kwargs):
        n = _ORIG_MP_CLONE(self, *args, **kwargs)
        n.shard_plan = getattr(self, "shard_plan", None)
        n.peer_offload_plan = getattr(self, "peer_offload_plan", None)
        pb = getattr(self, "peer_backup", None)
        if pb is None:
            pb = {}
            self.peer_backup = pb
        n.peer_backup = pb if (n.model is self.model and n.backup is self.backup) else {}
        if n.model is self.model:
            n.tp_wrapper = getattr(self, "tp_wrapper", None)
            n.tp_plan = getattr(self, "tp_plan", None)
        else:
            n.tp_wrapper = None
            n.tp_plan = None
        if hasattr(self, "attention_kernel"):
            n.attention_kernel = self.attention_kernel
        return n

    MP.clone = _mp_clone

    # Wrap ModelPatcher.match_multigpu_clones
    _ORIG_MP_MATCH_MULTIGPU_CLONES = MP.match_multigpu_clones

    @functools.wraps(_ORIG_MP_MATCH_MULTIGPU_CLONES)
    def _mp_match_multigpu_clones(self):
        old_models = self.get_additional_models_with_key("multigpu")
        if not old_models:
            return _ORIG_MP_MATCH_MULTIGPU_CLONES(self)
        peer_backups_by_model = {id(m.model): m.peer_backup for m in old_models if hasattr(m, "peer_backup")}
        res = _ORIG_MP_MATCH_MULTIGPU_CLONES(self)
        for nm in self.get_additional_models_with_key("multigpu"):
            pb = peer_backups_by_model.get(id(nm.model))
            if pb is not None:
                nm.peer_backup = pb
        return res

    MP.match_multigpu_clones = _mp_match_multigpu_clones

    # Wrap ModelPatcher.unpin_all_weights
    _ORIG_MP_UNPIN_ALL_WEIGHTS = MP.unpin_all_weights

    @functools.wraps(_ORIG_MP_UNPIN_ALL_WEIGHTS)
    def _mp_unpin_all_weights(self):
        if mp.CallbacksMP is not None:
            return _ORIG_MP_UNPIN_ALL_WEIGHTS(self)
        for key in list(self.pinned):
            self.unpin_weight(key)

    MP.unpin_all_weights = _mp_unpin_all_weights

    # Wrap ModelPatcher.load
    _ORIG_MP_LOAD = MP.load

    @functools.wraps(_ORIG_MP_LOAD)
    def _mp_load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False):
        tp_wrapper = getattr(self, "tp_wrapper", None)
        prev_tp_wrapper = getattr(self.model, "_loaded_tp_wrapper", None)
        shard_plan = getattr(self, "shard_plan", None)
        peer_plan = getattr(self, "peer_offload_plan", None)
        if tp_wrapper is None and shard_plan is None and peer_plan is None:
            if prev_tp_wrapper is not None:
                with self.use_ejected():
                    self.unpatch_hooks()
                    stop_fn = getattr(prev_tp_wrapper, "stop_pool", None)
                    if callable(stop_fn):
                        stop_fn()
                    offload_fn = getattr(prev_tp_wrapper, "offload_shards", None)
                    if callable(offload_fn):
                        offload_fn(self.offload_device)
                    restore_fn = getattr(prev_tp_wrapper, "restore_target", None)
                    if callable(restore_fn):
                        restore_fn()
                    self.model._loaded_tp_wrapper = None
                    self.model._loaded_tp_plan = None
            res = _ORIG_MP_LOAD(
                self,
                device_to=device_to,
                lowvram_model_memory=lowvram_model_memory,
                force_patch_weights=force_patch_weights,
                full_load=full_load,
            )
            self.model._loaded_shard_plan = None
            per_dev = getattr(self.model, "model_loaded_weight_memory_per_device", None)
            if isinstance(per_dev, dict) and per_dev:
                per_dev[device_to] = self.model.model_loaded_weight_memory
            return res
        return _multigpu_mp_load(
            self,
            device_to=device_to,
            lowvram_model_memory=lowvram_model_memory,
            force_patch_weights=force_patch_weights,
            full_load=full_load,
        )

    MP.load = _mp_load

    # Wrap ModelPatcher.unpatch_model
    _ORIG_MP_UNPATCH_MODEL = MP.unpatch_model

    @functools.wraps(_ORIG_MP_UNPATCH_MODEL)
    def _mp_unpatch_model(self, device_to=None, unpatch_weights=True):
        self.eject_model()
        tp_wrapper = getattr(self, "tp_wrapper", None) or getattr(self.model, "_loaded_tp_wrapper", None)
        if tp_wrapper is not None:
            stop_fn = getattr(tp_wrapper, "stop_pool", None)
            if callable(stop_fn):
                stop_fn()
            if unpatch_weights:
                offload_fn = getattr(tp_wrapper, "offload_shards", None)
                if callable(offload_fn):
                    offload_fn(device_to)
                self.model._loaded_tp_plan = None
                self.model._loaded_tp_wrapper = None
            restore_fn = getattr(tp_wrapper, "restore_target", None)
            if callable(restore_fn):
                restore_fn()
        meta_peer_restored = []
        if unpatch_weights and getattr(self, "peer_backup", None):
            for k, entry in self.peer_backup.items():
                orig, _, _ = _unpack_peer_backup_entry(entry)
                if getattr(orig, "is_meta", False):
                    meta_peer_restored.append((k, orig))
            self.restore_peer_backups()
            if device_to is not None and meta_peer_restored:
                for k, _ in meta_peer_restored:
                    try:
                        owner, attr_name = comfy.utils.resolve_attr(self.model, k)
                    except AttributeError:
                        continue
                    placeholder = torch.empty(0, device=device_to)
                    if attr_name in getattr(owner, "_buffers", {}):
                        comfy.utils.set_attr_buffer(self.model, k, placeholder)
                    else:
                        comfy.utils.set_attr_param(self.model, k, placeholder)
        try:
            return _ORIG_MP_UNPATCH_MODEL(self, device_to=device_to, unpatch_weights=unpatch_weights)
        finally:
            if unpatch_weights:
                if device_to is not None and meta_peer_restored:
                    for k, orig in meta_peer_restored:
                        try:
                            owner, attr_name = comfy.utils.resolve_attr(self.model, k)
                        except AttributeError:
                            continue
                        if attr_name in getattr(owner, "_buffers", {}):
                            comfy.utils.set_attr_buffer(self.model, k, orig)
                        else:
                            comfy.utils.set_attr_param(self.model, k, orig)
                self.model._loaded_shard_plan = None
                per_dev = getattr(self.model, "model_loaded_weight_memory_per_device", None)
                if isinstance(per_dev, dict):
                    per_dev.clear()

    MP.unpatch_model = _mp_unpatch_model

    # Wrap ModelPatcher.partially_load
    _ORIG_MP_PARTIALLY_LOAD = MP.partially_load

    @functools.wraps(_ORIG_MP_PARTIALLY_LOAD)
    def _mp_partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
        shard_plan = getattr(self, "shard_plan", None)
        tp_plan = getattr(self, "tp_plan", None)
        shard_plan_changed = getattr(self.model, "_loaded_shard_plan", None) is not shard_plan
        tp_plan_changed = getattr(self.model, "_loaded_tp_plan", None) is not tp_plan
        if shard_plan is None and tp_plan is None and not shard_plan_changed and not tp_plan_changed:
            return _ORIG_MP_PARTIALLY_LOAD(
                self, device_to, extra_memory=extra_memory, force_patch_weights=force_patch_weights
            )
        return _multigpu_mp_partially_load(
            self, device_to, extra_memory=extra_memory, force_patch_weights=force_patch_weights
        )

    MP.partially_load = _mp_partially_load

    # Wrap ModelPatcher.detach
    _ORIG_MP_DETACH = MP.detach

    @functools.wraps(_ORIG_MP_DETACH)
    def _mp_detach(self, unpatch_all=True):
        self.eject_model()
        tp_wrapper = getattr(self, "tp_wrapper", None)
        if tp_wrapper is not None:
            is_owner = (
                unpatch_all
                or not callable(getattr(tp_wrapper, "is_session_owner", None))
                or tp_wrapper.is_session_owner(self)
            )
            if is_owner:
                stop_fn = getattr(tp_wrapper, "stop_pool", None)
                if callable(stop_fn):
                    stop_fn()
                if not unpatch_all:
                    restore_fn = getattr(tp_wrapper, "restore_target", None)
                    if callable(restore_fn):
                        restore_fn()
        if mp.CallbacksMP is not None:
            return _ORIG_MP_DETACH(self, unpatch_all=unpatch_all)
        self.model_patches_to(self.offload_device)
        if unpatch_all:
            self.unpatch_model(self.offload_device, unpatch_weights=unpatch_all)
        return self.model

    MP.detach = _mp_detach

    # Wrap ModelPatcher.cleanup
    _ORIG_MP_CLEANUP = MP.cleanup

    @functools.wraps(_ORIG_MP_CLEANUP)
    def _mp_cleanup(self):
        if mp.CallbacksMP is not None:
            return _ORIG_MP_CLEANUP(self)
        self.model_patches_call_function(function_name="cleanup")
        self.clean_hooks()
        if hasattr(self.model, "current_patcher"):
            self.model.current_patcher = None

    MP.cleanup = _mp_cleanup

    # Attach & wrap ModelPatcherDynamic methods
    MPD.loaded_size_by_device = _dyn_loaded_size_by_device
    MPD.partially_unload_device = _dyn_partially_unload_device

    _ORIG_DYN_VBAR_GET = MPD._vbar_get

    @functools.wraps(_ORIG_DYN_VBAR_GET)
    def _dyn_vbar_get(self, create=False, device=None):
        if device is None:
            if self.load_device is None or getattr(self.load_device, "type", None) == "cpu":
                return None
            return _ORIG_DYN_VBAR_GET(self, create=create)
        target_dev = device
        if target_dev == torch.device("cpu") or getattr(target_dev, "type", None) == "cpu":
            return None
        vbar = self.model.dynamic_vbars.get(target_dev, None)
        if create and vbar is None:
            size = self.model_size() * 10
            pageout = None
            if self.model.comfy_writable:
                size = sum(comfy.memory_management.vram_aligned_size(p) for p in self.model.parameters())
                model_ref = weakref.ref(self.model)

                def pageout(offset, page_size):
                    model = model_ref()
                    if model is None:
                        return
                    for m in model.modules():
                        if not hasattr(m, "_v") or m._v_signature is None:
                            continue
                        vbar_m, address, length = m._v
                        start = address - vbar_m.base_addr
                        if start < offset + page_size and start + length > offset:
                            m.writeback(m._v_weight)
                            m._v_signature = None

            vbar = comfy_aimdo.model_vbar.ModelVBAR(size, target_dev.index, pageout_callback=pageout)
            self.model.dynamic_vbars[target_dev] = vbar
        return vbar

    MPD._vbar_get = _dyn_vbar_get

    _ORIG_DYN_LOADED_SIZE = MPD.loaded_size

    @functools.wraps(_ORIG_DYN_LOADED_SIZE)
    def _dyn_loaded_size(self):
        shard_plan = getattr(self, "shard_plan", None)
        if shard_plan is not None and getattr(shard_plan, "hybrid_vbar", False) and self.model.dynamic_vbars:
            vbar_total = sum(v.loaded_size() for v in self.model.dynamic_vbars.values() if v is not None)
            return vbar_total + self.model.model_loaded_weight_memory
        return _ORIG_DYN_LOADED_SIZE(self)

    MPD.loaded_size = _dyn_loaded_size

    _ORIG_DYN_RESTORE_LOADED_BACKUPS = MPD.restore_loaded_backups

    @functools.wraps(_ORIG_DYN_RESTORE_LOADED_BACKUPS)
    def _dyn_restore_loaded_backups(self):
        peer_restored = self.restore_peer_backups()
        restored = _ORIG_DYN_RESTORE_LOADED_BACKUPS(self)
        per_dev = getattr(self.model, "model_loaded_weight_memory_per_device", None)
        if isinstance(per_dev, dict):
            per_dev.clear()
        return restored + peer_restored

    MPD.restore_loaded_backups = _dyn_restore_loaded_backups

    _ORIG_DYN_LOAD = MPD.load

    @functools.wraps(_ORIG_DYN_LOAD)
    def _dyn_load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False, dirty=False):
        shard_plan = getattr(self, "shard_plan", None)
        hybrid_pp = shard_plan is not None and bool(getattr(shard_plan, "hybrid_vbar", False))
        peer_plan = getattr(self, "peer_offload_plan", None)
        use_peer_plan = (not hybrid_pp) and peer_plan is not None and not getattr(self.model, "comfy_writable", False)
        if not hybrid_pp and not use_peer_plan:
            single_key = ("single", str(self.load_device))
            prev_key = getattr(self.model, "_multigpu_vbar_layout_key", None)
            if prev_key is not None and prev_key != single_key:
                _reset_all_dynamic_vbars(self, keep_active_devs={self.load_device})
            else:
                _cleanup_stale_dynamic_vbars(self, {self.load_device})
            self.model._multigpu_vbar_layout_key = single_key
            res = _ORIG_DYN_LOAD(
                self,
                device_to=device_to,
                lowvram_model_memory=lowvram_model_memory,
                force_patch_weights=force_patch_weights,
                full_load=full_load,
                dirty=dirty,
            )
            per_dev = getattr(self.model, "model_loaded_weight_memory_per_device", None)
            if isinstance(per_dev, dict) and per_dev:
                per_dev[device_to] = self.model.model_loaded_weight_memory
            return res
        return _multigpu_dyn_load(
            self,
            device_to=device_to,
            lowvram_model_memory=lowvram_model_memory,
            force_patch_weights=force_patch_weights,
            full_load=full_load,
            dirty=dirty,
        )

    MPD.load = _dyn_load

    _ORIG_DYN_PARTIALLY_UNLOAD = MPD.partially_unload

    @functools.wraps(_ORIG_DYN_PARTIALLY_UNLOAD)
    def _dyn_partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
        shard_plan = getattr(self, "shard_plan", None)
        has_peer_vbars = any(dev != self.load_device for dev in self.model.dynamic_vbars)
        if memory_to_free >= 1e30 and (
            (shard_plan is not None and getattr(shard_plan, "hybrid_vbar", False)) or has_peer_vbars
        ):
            assert not force_patch_weights
            assert self.load_device != torch.device("cpu")
            extra_freed = 0
            for dev, v in list(self.model.dynamic_vbars.items()):
                if v is not None and dev != self.load_device:
                    extra_freed += v.free_memory(memory_to_free)
            return extra_freed + _ORIG_DYN_PARTIALLY_UNLOAD(
                self, device_to, memory_to_free=memory_to_free, force_patch_weights=force_patch_weights
            )
        return _ORIG_DYN_PARTIALLY_UNLOAD(
            self, device_to, memory_to_free=memory_to_free, force_patch_weights=force_patch_weights
        )

    MPD.partially_unload = _dyn_partially_unload


# ---------------------------------------------------------------------------
# 4. comfy.model_management Hooks
# ---------------------------------------------------------------------------


def _lm_loaded_devices(self) -> list[torch.device]:
    model = self.model
    if model is not None and hasattr(model, "loaded_devices"):
        devices = model.loaded_devices()
        if devices:
            return list(devices)
    return [self.device]


def _lm_loaded_size_per_device(self) -> dict[torch.device, int]:
    model = self.model
    if model is not None and hasattr(model, "loaded_size_by_device"):
        return dict(model.loaded_size_by_device())
    return {self.device: self.model_loaded_memory()}


def _lm_model_size_per_device(self) -> dict[torch.device, int]:
    model = self.model
    if model is not None and hasattr(model, "model_size_by_device"):
        return dict(model.model_size_by_device())
    return {self.device: self.model_memory()}


def _multidevice_free_memory(memory_required, device, keep_loaded=[], for_dynamic=False, pins_required=0, ram_required=0):
    import comfy.model_management as mm

    mm.cleanup_models_gc()
    if not for_dynamic:
        mm.detail(
            "Non dynamic memory free called! memory_required=%s pins_required=%s ram_required=%s",
            memory_required,
            pins_required,
            ram_required,
        )
    unloaded_model = []
    can_unload = []
    unloaded_models = []

    for i in range(len(mm.current_loaded_models) - 1, -1, -1):
        shift_model = mm.current_loaded_models[i]
        if device is None or device in shift_model.loaded_devices():
            if shift_model not in keep_loaded and not shift_model.is_dead():
                model = shift_model.model
                if for_dynamic and model.is_dynamic():
                    pin_device = model.load_device if device is None else device
                    pin_info = getattr(model.model, "dynamic_pins", {}).get(pin_device)
                    if pin_info and pin_info.get("active"):
                        memory_required -= shift_model.loaded_size_per_device().get(pin_device, model.loaded_size())
                        continue
                can_unload.append(
                    (-shift_model.model_offloaded_memory(), sys.getrefcount(shift_model.model), shift_model.model_memory(), i)
                )
                shift_model.currently_used = False

    can_unload_sorted = sorted(can_unload)
    for x in can_unload_sorted:
        i = x[-1]
        memory_to_free = 1e32
        if not mm.DISABLE_SMART_MEMORY or device is None:
            memory_to_free = 0 if device is None else memory_required - mm.get_free_memory(device)
            if (
                mm.current_loaded_models[i].model.is_dynamic()
                and for_dynamic
                and (device is None or device == mm.current_loaded_models[i].device)
            ):
                loaded_on_dev = (
                    mm.current_loaded_models[i].loaded_size_per_device().get(device, mm.current_loaded_models[i].model.loaded_size())
                    if device is not None
                    else mm.current_loaded_models[i].model.loaded_size()
                )
                memory_required -= loaded_on_dev
                memory_to_free = 0
        if memory_to_free > 0 and mm.current_loaded_models[i].model_unload(memory_to_free, target_device=device):
            logging.debug(f"Unloading {mm.current_loaded_models[i].model.model.__class__.__name__}")
            unloaded_model.append(i)

    for i in sorted(unloaded_model, reverse=True):
        unloaded_models.append(mm.current_loaded_models.pop(i))

    if not for_dynamic and pins_required > 0:
        mm.ensure_pin_budget(pins_required)
        mm.ensure_pin_registerable(pins_required)

    if len(unloaded_model) > 0:
        mm.soft_empty_cache()
    elif device is not None:
        if mm.vram_state != mm.VRAMState.HIGH_VRAM:
            mem_free_total, mem_free_torch = mm.get_free_memory(device, torch_free_too=True)
            if mem_free_torch > mem_free_total * 0.25:
                mm.soft_empty_cache()
    return unloaded_models


def _install_model_management() -> None:
    global _ORIG_LM_MEMORY_REQUIRED, _ORIG_LM_MODEL_UNLOAD, _ORIG_LM_IS_DEAD
    global _ORIG_MM_FREE_MEMORY, _ORIG_MM_LOAD_MODELS_GPU
    global _ORIG_MM_CURRENT_STREAM, _ORIG_MM_RESET_CAST_BUFFERS

    import comfy.model_management as mm

    LM = mm.LoadedModel

    # Detect if forge_memory inference guards were already installed out of order
    # (normal bootstrap calls comfy_multigpu_patcher.install() BEFORE forge_memory).
    reinstall_forge_guards = False
    if getattr(LM.model_unload, "_reforge_inference_guard", False) and hasattr(LM, "_orig_model_unload"):
        LM.model_unload = getattr(LM, "_orig_model_unload")
        delattr(LM, "_orig_model_unload")
        reinstall_forge_guards = True
    if getattr(mm.load_models_gpu, "_reforge_inference_guard", False) and hasattr(mm, "_orig_load_models_gpu"):
        mm.load_models_gpu = getattr(mm, "_orig_load_models_gpu")
        delattr(mm, "_orig_load_models_gpu")
        reinstall_forge_guards = True

    # Attach 3 new LoadedModel methods
    LM.loaded_devices = _lm_loaded_devices
    LM.loaded_size_per_device = _lm_loaded_size_per_device
    LM.model_size_per_device = _lm_model_size_per_device

    # Wrap LoadedModel.model_memory_required
    _ORIG_LM_MEMORY_REQUIRED = LM.model_memory_required

    @functools.wraps(_ORIG_LM_MEMORY_REQUIRED)
    def _lm_model_memory_required(self, device):
        devices = self.loaded_devices()
        size_per_dev = self.model_size_per_device()
        if len(devices) > 1 or len(size_per_dev) > 1 or (device != self.device and device in size_per_dev):
            loaded_per_dev = self.loaded_size_per_device()
            return max(0, size_per_dev.get(device, 0) - loaded_per_dev.get(device, 0))
        return _ORIG_LM_MEMORY_REQUIRED(self, device)

    LM.model_memory_required = _lm_model_memory_required

    # Wrap LoadedModel.model_unload (0 duplicated upstream lines)
    _ORIG_LM_MODEL_UNLOAD = LM.model_unload

    @functools.wraps(_ORIG_LM_MODEL_UNLOAD)
    def _lm_model_unload(self, memory_to_free=None, unpatch_weights=True, target_device=None):
        target_dev = torch.device(target_device) if isinstance(target_device, str) else target_device
        if target_dev is not None and target_dev != self.device:
            if self.loaded_size_per_device().get(target_dev, 0) == 0:
                return False
            if (
                memory_to_free is not None
                and self.model is not None
                and hasattr(self.model, "partially_unload_device")
            ):
                freed = self.model.partially_unload_device(target_dev, memory_to_free)
                if freed >= memory_to_free:
                    return False
                if freed > 0 and self.model.loaded_size() > 0:
                    return False
        sentinel_used = self.model_finalizer is None
        if sentinel_used:
            self.model_finalizer = _NoOpFinalizer
        try:
            return _ORIG_LM_MODEL_UNLOAD(self, memory_to_free=memory_to_free, unpatch_weights=unpatch_weights)
        finally:
            if sentinel_used and self.model_finalizer is _NoOpFinalizer:
                self.model_finalizer = None

    LM.model_unload = _lm_model_unload

    # Wrap LoadedModel.is_dead
    _ORIG_LM_IS_DEAD = LM.is_dead

    @functools.wraps(_ORIG_LM_IS_DEAD)
    def _lm_is_dead(self):
        return self.real_model is not None and _ORIG_LM_IS_DEAD(self)

    LM.is_dead = _lm_is_dead

    # Wrap free_memory
    _ORIG_MM_FREE_MEMORY = mm.free_memory

    @functools.wraps(_ORIG_MM_FREE_MEMORY)
    def _mm_free_memory(memory_required, device, keep_loaded=[], for_dynamic=False, pins_required=0, ram_required=0):
        has_multidevice = any(
            len(m.loaded_devices()) > 1 or (device is not None and m.device != device and device in m.loaded_devices())
            for m in mm.current_loaded_models
            if hasattr(m, "loaded_devices")
        )
        if not has_multidevice:
            return _ORIG_MM_FREE_MEMORY(
                memory_required,
                device,
                keep_loaded=keep_loaded,
                for_dynamic=for_dynamic,
                pins_required=pins_required,
                ram_required=ram_required,
            )
        return _multidevice_free_memory(
            memory_required,
            device,
            keep_loaded=keep_loaded,
            for_dynamic=for_dynamic,
            pins_required=pins_required,
            ram_required=ram_required,
        )

    mm.free_memory = _mm_free_memory

    # Wrap load_models_gpu (0 duplicated upstream lines)
    _ORIG_MM_LOAD_MODELS_GPU = mm.load_models_gpu

    @functools.wraps(_ORIG_MM_LOAD_MODELS_GPU)
    def _mm_load_models_gpu(
        models,
        memory_required=0,
        force_patch_weights=False,
        minimum_memory_required=None,
        force_full_load=False,
    ):
        models_temp = {}
        for m in models:
            models_temp[m] = None
            for sub in m.model_patches_models():
                models_temp[sub] = None
        expanded = list(models_temp)
        expanded.reverse()

        has_multidevice = any(
            hasattr(x, "loaded_devices") and len(x.loaded_devices()) > 1
            for x in expanded
        )
        if has_multidevice:
            loaded_entries = []
            temp_lms = []
            free_for_dynamic = True
            secondary_devices: set[torch.device] = set()
            cpu_dev = torch.device("cpu")
            try:
                for x in expanded:
                    if not x.is_dynamic():
                        free_for_dynamic = False
                    probe_lm = mm.LoadedModel(x)
                    temp_lms.append(probe_lm)
                    try:
                        idx = mm.current_loaded_models.index(probe_lm)
                        lm = mm.current_loaded_models[idx]
                    except ValueError:
                        lm = probe_lm
                    loaded_entries.append(lm)
                    for dev in lm.loaded_devices():
                        if dev != lm.device and dev != cpu_dev:
                            secondary_devices.add(dev)

                if secondary_devices:
                    secondary_memory_required: dict[torch.device, int] = {}
                    secondary_pins_required: dict[torch.device, int] = {}
                    for lm in loaded_entries:
                        size_per_dev = lm.model_size_per_device()
                        seen_devs = set()
                        for dev in lm.loaded_devices():
                            if dev in seen_devs or dev not in secondary_devices:
                                continue
                            seen_devs.add(dev)
                            secondary_memory_required[dev] = (
                                secondary_memory_required.get(dev, 0) + lm.model_memory_required(dev)
                            )
                            if not lm.model.is_dynamic():
                                dev_mem = (
                                    size_per_dev.get(dev, 0)
                                    if (len(size_per_dev) > 1 or dev != lm.device)
                                    else lm.model_memory()
                                )
                                secondary_pins_required[dev] = secondary_pins_required.get(dev, 0) + dev_mem

                    mm.cleanup_models_gc()
                    keep_loaded = [
                        cm
                        for cm in mm.current_loaded_models
                        if cm.model is not None and any(x is cm.model or x.is_clone(cm.model) for x in expanded)
                    ]
                    inference_memory = mm.minimum_inference_memory()
                    extra_mem = max(inference_memory, memory_required + mm.extra_reserved_memory())
                    min_req = (
                        extra_mem
                        if minimum_memory_required is None
                        else max(inference_memory, minimum_memory_required + mm.extra_reserved_memory())
                    )
                    for dev, mem_req in secondary_memory_required.items():
                        mm.free_memory(
                            mem_req * 1.1 + extra_mem,
                            dev,
                            keep_loaded=keep_loaded,
                            for_dynamic=free_for_dynamic,
                            pins_required=secondary_pins_required.get(dev, 0),
                        )
                    for dev in secondary_memory_required:
                        free_mem = mm.get_free_memory(dev)
                        if free_mem < min_req:
                            models_l = mm.free_memory(
                                min_req,
                                dev,
                                keep_loaded=keep_loaded,
                                for_dynamic=free_for_dynamic,
                            )
                            logging.info("{} models unloaded.".format(len(models_l)))
            finally:
                for tlm in temp_lms:
                    fin = getattr(tlm, "_patcher_finalizer", None)
                    if fin is not None:
                        fin.detach()
                        tlm._patcher_finalizer = None

        return _ORIG_MM_LOAD_MODELS_GPU(
            models,
            memory_required=memory_required,
            force_patch_weights=force_patch_weights,
            minimum_memory_required=minimum_memory_required,
            force_full_load=force_full_load,
        )

    mm.load_models_gpu = _mm_load_models_gpu

    # Replace current_stream directly (zero extra frame, preserves mm.is_device_* mockability)
    _ORIG_MM_CURRENT_STREAM = mm.current_stream

    @functools.wraps(_ORIG_MM_CURRENT_STREAM)
    def _mm_current_stream(device):
        if device is None:
            return None
        if mm.is_device_cuda(device):
            return torch.cuda.current_stream(device)
        elif mm.is_device_xpu(device):
            return torch.xpu.current_stream(device)
        elif mm.is_device_npu(device):
            return torch.npu.current_stream(device)
        else:
            return None

    mm.current_stream = _mm_current_stream

    # Wrap reset_cast_buffers
    _ORIG_MM_RESET_CAST_BUFFERS = mm.reset_cast_buffers

    @functools.wraps(_ORIG_MM_RESET_CAST_BUFFERS)
    def _mm_reset_cast_buffers():
        try:
            from modules_forge import vram_pool

            vram_pool.release_all_rings()
        except ImportError:
            pass
        return _ORIG_MM_RESET_CAST_BUFFERS()

    mm.reset_cast_buffers = _mm_reset_cast_buffers

    if reinstall_forge_guards:
        from modules_forge import forge_memory

        forge_memory.install_model_management_guards(mm)


# ---------------------------------------------------------------------------
# 5. comfy.controlnet.ControlLora.pre_run Hook
# ---------------------------------------------------------------------------


def _sharded_control_lora_pre_run(self, model, percent_to_timestep_function, *, target_device, sd, is_sharded_base):
    import comfy.cldm.cldm
    import comfy.controlnet as cn
    import comfy.ops
    import comfy.utils

    super(cn.ControlLora, self).pre_run(model, percent_to_timestep_function)
    controlnet_config = model.model_config.unet_config.copy()
    controlnet_config.pop("out_channels")
    controlnet_config["hint_channels"] = self.control_weights["input_hint_block.0.weight"].shape[1]
    self.manual_cast_dtype = model.manual_cast_dtype
    dtype = model.get_dtype()

    if self.manual_cast_dtype is None and not is_sharded_base:
        class control_lora_ops(cn.ControlLoraOps, comfy.ops.disable_weight_init):
            pass
    else:
        class control_lora_ops(cn.ControlLoraOps, comfy.ops.manual_cast):
            pass
        if self.manual_cast_dtype is not None:
            dtype = self.manual_cast_dtype

    controlnet_config["operations"] = control_lora_ops
    controlnet_config["dtype"] = dtype
    self.control_model = comfy.cldm.cldm.ControlNet(**controlnet_config)
    self.control_model.to(target_device)

    for k in sd:
        weight = sd[k]
        if (
            is_sharded_base
            and isinstance(weight, torch.Tensor)
            and not getattr(weight, "is_meta", False)
            and weight.device != target_device
        ):
            try:
                owner, _ = comfy.utils.resolve_attr(self.control_model, k)
            except Exception:
                owner = None
            if not isinstance(owner, comfy.ops.CastWeightBiasOp):
                weight = weight.to(target_device)
        try:
            comfy.utils.set_attr_param(self.control_model, k, weight)
        except Exception:
            pass

    for k in self.control_weights:
        if k not in {"lora_controlnet"}:
            if (k.endswith(".up") or k.endswith(".down") or k.endswith(".weight") or k.endswith(".bias")) and ("__" not in k):
                comfy.utils.set_attr_param(self.control_model, k, self.control_weights[k].to(dtype).to(target_device))


def _install_controlnet() -> None:
    global _ORIG_CONTROL_LORA_PRE_RUN

    import comfy.controlnet as cn
    import comfy.model_management as mm

    _ORIG_CONTROL_LORA_PRE_RUN = cn.ControlLora.pre_run

    @functools.wraps(_ORIG_CONTROL_LORA_PRE_RUN)
    def _control_lora_pre_run(self, model, percent_to_timestep_function):
        patcher = getattr(model, "current_patcher", None)
        base_shard_plan = getattr(patcher, "shard_plan", None) if patcher is not None else None
        default_device = mm.get_torch_device()
        target_device = (
            getattr(self, "load_device", None)
            or (getattr(patcher, "load_device", None) if patcher is not None else None)
            or default_device
        )
        diffusion_model = model.diffusion_model
        sd = diffusion_model.state_dict()
        base_devices = {
            v.device
            for v in sd.values()
            if isinstance(v, torch.Tensor) and not getattr(v, "is_meta", False)
        }
        is_sharded_base = (
            base_shard_plan is not None
            or len(base_devices) > 1
            or any(d != target_device for d in base_devices)
        )
        if not is_sharded_base and target_device == default_device:
            return _ORIG_CONTROL_LORA_PRE_RUN(self, model, percent_to_timestep_function)
        return _sharded_control_lora_pre_run(
            self,
            model,
            percent_to_timestep_function,
            target_device=target_device,
            sd=sd,
            is_sharded_base=is_sharded_base,
        )

    cn.ControlLora.pre_run = _control_lora_pre_run


# ---------------------------------------------------------------------------
# 6. comfy.multigpu.MultiGPUThreadPool Triton Allocator Hook
# ---------------------------------------------------------------------------


def _init_worker_triton_allocator(device) -> None:
    try:
        from modules_forge.sdnq_quant import ensure_triton_allocator

        ensure_triton_allocator(device)
    except Exception:
        pass


def _install_multigpu() -> None:
    global _ORIG_POOL_INIT

    import comfy.multigpu as cmg

    _ORIG_POOL_INIT = cmg.MultiGPUThreadPool.__init__

    @functools.wraps(_ORIG_POOL_INIT)
    def _pool_init(self, devices):
        _ORIG_POOL_INIT(self, devices)
        for device in self.devices:
            self.submit(device, _init_worker_triton_allocator, device)
        for device in self.devices:
            self.get_result(device)

    cmg.MultiGPUThreadPool.__init__ = _pool_init


# ---------------------------------------------------------------------------
# 7. Public Idempotent Entrypoint
# ---------------------------------------------------------------------------


def _install_pinned_memory_and_streams() -> None:
    global _ORIG_PM_GET_PIN, _ORIG_PM_PIN_MEMORY, _ORIG_PM_FLUSH_PIN
    global _ORIG_MM_GET_OFFLOAD_STREAM, _ORIG_MM_GET_AIMDO_CAST_BUFFER

    import comfy.model_management as mm
    import comfy.pinned_memory as pm

    if _ORIG_PM_GET_PIN is None:
        _ORIG_PM_GET_PIN = pm.get_pin

        @functools.wraps(_ORIG_PM_GET_PIN)
        def _locked_get_pin(*args, **kwargs):
            with _PINNED_MEMORY_LOCK:
                return _ORIG_PM_GET_PIN(*args, **kwargs)

        pm.get_pin = _locked_get_pin

    if _ORIG_PM_PIN_MEMORY is None:
        _ORIG_PM_PIN_MEMORY = pm.pin_memory

        @functools.wraps(_ORIG_PM_PIN_MEMORY)
        def _locked_pin_memory(*args, **kwargs):
            with _PINNED_MEMORY_LOCK:
                return _ORIG_PM_PIN_MEMORY(*args, **kwargs)

        pm.pin_memory = _locked_pin_memory

    if _ORIG_PM_FLUSH_PIN is None:
        _ORIG_PM_FLUSH_PIN = pm.flush_pin

        @functools.wraps(_ORIG_PM_FLUSH_PIN)
        def _locked_flush_pin(*args, **kwargs):
            with _PINNED_MEMORY_LOCK:
                return _ORIG_PM_FLUSH_PIN(*args, **kwargs)

        pm.flush_pin = _locked_flush_pin

    if _ORIG_MM_GET_OFFLOAD_STREAM is None:
        _ORIG_MM_GET_OFFLOAD_STREAM = mm.get_offload_stream

        @functools.wraps(_ORIG_MM_GET_OFFLOAD_STREAM)
        def _locked_get_offload_stream(*args, **kwargs):
            with _STREAM_LOCK:
                return _ORIG_MM_GET_OFFLOAD_STREAM(*args, **kwargs)

        mm.get_offload_stream = _locked_get_offload_stream

    if _ORIG_MM_GET_AIMDO_CAST_BUFFER is None:
        _ORIG_MM_GET_AIMDO_CAST_BUFFER = mm.get_aimdo_cast_buffer

        @functools.wraps(_ORIG_MM_GET_AIMDO_CAST_BUFFER)
        def _locked_get_aimdo_cast_buffer(*args, **kwargs):
            with _STREAM_LOCK:
                return _ORIG_MM_GET_AIMDO_CAST_BUFFER(*args, **kwargs)

        mm.get_aimdo_cast_buffer = _locked_get_aimdo_cast_buffer


def install() -> None:
    """Install all ComfyUI MultiGPU runtime hooks idempotently."""
    global _INSTALLED
    with _INSTALL_LOCK:
        if _INSTALLED:
            ensure_ace_music_flash_wrapper_hook()
            return
        _install_model_patcher()
        _install_model_management()
        _install_pinned_memory_and_streams()
        _install_controlnet()
        _install_multigpu()
        ensure_ace_music_flash_wrapper_hook()
        _INSTALLED = True


__all__ = [
    "install",
    "ensure_ace_music_flash_wrapper_hook",
    "empty_quantized_like_on_device",
    "_unpack_peer_backup_entry",
]
