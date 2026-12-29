from __future__ import annotations

from typing import TYPE_CHECKING, Union
import comfy.patcher_extension
import logging
import torch
import comfy.model_patcher
import comfy.model_prefetch

if TYPE_CHECKING:
    from uuid import UUID
    from comfy_api.latest import io


def _extract_tensor(data, output_channels):
    """Extract tensor from data, handling both single tensors and lists."""
    if isinstance(data, list):
        # LTX2 AV tensors: [video, audio]
        return data[0][:, :output_channels], data[1][:, :output_channels]
    return data[:, :output_channels], None



def easycache_forward_wrapper(executor, *args, **kwargs):
    # get values from args
    transformer_options: dict[str] = args[-1]
    if not isinstance(transformer_options, dict):
        transformer_options = kwargs.get("transformer_options")
        if not transformer_options:
            transformer_options = args[-2]
    if transformer_options.get("_pp_cache_handled_easycache"):
        return executor(*args, **kwargs)
    easycache: EasyCacheHolder = transformer_options["easycache"]
    x, ax = _extract_tensor(args[0], easycache.output_channels)
    sigmas = transformer_options["sigmas"]
    uuids = transformer_options["uuids"]
    if sigmas is not None and easycache.is_past_end_timestep(sigmas):
        return executor(*args, **kwargs)
    # prepare next x_prev
    has_first_cond_uuid = easycache.has_first_cond_uuid(uuids)
    next_x_prev = x
    input_change = None
    do_easycache = easycache.should_do_easycache(sigmas)
    if do_easycache:
        easycache.check_metadata(x)
        # if there isn't a cache diff for current conds, we cannot skip this step
        can_apply_cache_diff = easycache.can_apply_cache_diff(uuids)
        # if first cond marked this step for skipping, skip it and use appropriate cached values
        if easycache.skip_current_step and can_apply_cache_diff:
            if easycache.verbose:
                logging.info(f"EasyCache [verbose] - was marked to skip this step by {easycache.first_cond_uuid}. Present uuids: {uuids}")
            result = easycache.apply_cache_diff(x, uuids)
            if ax is not None:
                result_audio = easycache.apply_cache_diff(ax, uuids, is_audio=True)
                return [result, result_audio]
            return result
        if easycache.initial_step:
            easycache.first_cond_uuid = uuids[0]
            has_first_cond_uuid = easycache.has_first_cond_uuid(uuids)
            easycache.initial_step = False
        if has_first_cond_uuid:
            if easycache.has_x_prev_subsampled():
                input_change = (easycache.subsample(x, uuids, clone=False) - easycache.x_prev_subsampled).flatten().abs().mean()
            if easycache.has_output_prev_norm() and easycache.has_relative_transformation_rate():
                approx_output_change_rate = (easycache.relative_transformation_rate * input_change) / easycache.output_prev_norm
                easycache.cumulative_change_rate += approx_output_change_rate
                if easycache.cumulative_change_rate < easycache.reuse_threshold and can_apply_cache_diff:
                    if easycache.verbose:
                        logging.info(f"EasyCache [verbose] - skipping step; cumulative_change_rate: {easycache.cumulative_change_rate}, reuse_threshold: {easycache.reuse_threshold}")
                    # other conds should also skip this step, and instead use their cached values
                    easycache.skip_current_step = True
                    result = easycache.apply_cache_diff(x, uuids)
                    if ax is not None:
                        result_audio = easycache.apply_cache_diff(ax, uuids, is_audio=True)
                        return [result, result_audio]
                    return result
                else:
                    if easycache.verbose:
                        logging.info(f"EasyCache [verbose] - NOT skipping step; cumulative_change_rate: {easycache.cumulative_change_rate}, reuse_threshold: {easycache.reuse_threshold}")
                    easycache.cumulative_change_rate = 0.0

    full_output: torch.Tensor = executor(*args, **kwargs)
    output, audio_output = _extract_tensor(full_output, easycache.output_channels)
    if has_first_cond_uuid and easycache.has_output_prev_norm():
        output_change = (easycache.subsample(output, uuids, clone=False) - easycache.output_prev_subsampled).flatten().abs().mean()
        if easycache.verbose:
            output_change_rate = output_change / easycache.output_prev_norm
            easycache.output_change_rates.append(output_change_rate.item())
        if easycache.has_relative_transformation_rate():
            approx_output_change_rate = (easycache.relative_transformation_rate * input_change) / easycache.output_prev_norm
            easycache.approx_output_change_rates.append(approx_output_change_rate.item())
            if easycache.verbose:
                logging.info(f"EasyCache [verbose] - approx_output_change_rate: {approx_output_change_rate}")
        if input_change is not None:
            easycache.relative_transformation_rate = output_change / input_change
        if easycache.verbose:
            logging.info(f"EasyCache [verbose] - output_change_rate: {output_change_rate}")
    # TODO: allow cache_diff to be offloaded
    easycache.update_cache_diff(output, next_x_prev, uuids)
    if audio_output is not None:
        easycache.update_cache_diff(audio_output, ax, uuids, is_audio=True)
    if has_first_cond_uuid:
        easycache.x_prev_subsampled = easycache.subsample(next_x_prev, uuids)
        easycache.output_prev_subsampled = easycache.subsample(output, uuids)
        easycache.output_prev_norm = output.flatten().abs().mean()
        if easycache.verbose:
            logging.info(f"EasyCache [verbose] - x_prev_subsampled: {easycache.x_prev_subsampled.shape}")
    return full_output


def lazycache_predict_noise_wrapper(executor, *args, **kwargs):
    # get values from args
    timestep: float = args[1]
    model_options: dict[str] = args[2]
    easycache: LazyCacheHolder = model_options["transformer_options"]["easycache"]
    if easycache.is_past_end_timestep(timestep):
        return executor(*args, **kwargs)
    x: torch.Tensor = args[0][:, :easycache.output_channels]
    # prepare next x_prev
    next_x_prev = x
    input_change = None
    do_easycache = easycache.should_do_easycache(timestep)
    if do_easycache:
        easycache.check_metadata(x)
        if easycache.has_x_prev_subsampled():
            if easycache.has_x_prev_subsampled():
                input_change = (easycache.subsample(x, clone=False) - easycache.x_prev_subsampled).flatten().abs().mean()
            if easycache.has_output_prev_norm() and easycache.has_relative_transformation_rate():
                approx_output_change_rate = (easycache.relative_transformation_rate * input_change) / easycache.output_prev_norm
                easycache.cumulative_change_rate += approx_output_change_rate
                if easycache.cumulative_change_rate < easycache.reuse_threshold:
                    if easycache.verbose:
                        logging.info(f"LazyCache [verbose] - skipping step; cumulative_change_rate: {easycache.cumulative_change_rate}, reuse_threshold: {easycache.reuse_threshold}")
                    # other conds should also skip this step, and instead use their cached values
                    easycache.skip_current_step = True
                    return easycache.apply_cache_diff(x)
                else:
                    if easycache.verbose:
                        logging.info(f"LazyCache [verbose] - NOT skipping step; cumulative_change_rate: {easycache.cumulative_change_rate}, reuse_threshold: {easycache.reuse_threshold}")
                    easycache.cumulative_change_rate = 0.0
    output: torch.Tensor = executor(*args, **kwargs)
    if easycache.has_output_prev_norm():
        output_change = (easycache.subsample(output, clone=False) - easycache.output_prev_subsampled).flatten().abs().mean()
        if easycache.verbose:
            output_change_rate = output_change / easycache.output_prev_norm
            easycache.output_change_rates.append(output_change_rate.item())
        if easycache.has_relative_transformation_rate():
            approx_output_change_rate = (easycache.relative_transformation_rate * input_change) / easycache.output_prev_norm
            easycache.approx_output_change_rates.append(approx_output_change_rate.item())
            if easycache.verbose:
                logging.info(f"LazyCache [verbose] - approx_output_change_rate: {approx_output_change_rate}")
        if input_change is not None:
            easycache.relative_transformation_rate = output_change / input_change
        if easycache.verbose:
            logging.info(f"LazyCache [verbose] - output_change_rate: {output_change_rate}")
    # TODO: allow cache_diff to be offloaded
    easycache.update_cache_diff(output, next_x_prev)
    easycache.x_prev_subsampled = easycache.subsample(next_x_prev)
    easycache.output_prev_subsampled = easycache.subsample(output)
    easycache.output_prev_norm = output.flatten().abs().mean()
    if easycache.verbose:
        logging.info(f"LazyCache [verbose] - x_prev_subsampled: {easycache.x_prev_subsampled.shape}")
    return output


def easycache_calc_cond_batch_wrapper(executor, *args, **kwargs):
    model_options = args[-1]
    easycache: EasyCacheHolder = model_options["transformer_options"]["easycache"]
    easycache.skip_current_step = False
    # TODO: check if first_cond_uuid is active at this timestep; otherwise, EasyCache needs to be partially reset
    return executor(*args, **kwargs)


def easycache_sample_wrapper(executor, *args, **kwargs):
    """
    This OUTER_SAMPLE wrapper makes sure easycache is prepped for current run, and all memory usage is cleared at the end.
    """
    try:
        guider = executor.class_obj
        orig_model_options = guider.model_options
        guider.model_options = comfy.model_patcher.create_model_options_clone(orig_model_options)
        # clone and prepare timesteps
        guider.model_options["transformer_options"]["easycache"] = guider.model_options["transformer_options"]["easycache"].clone().prepare_timesteps(guider.model_patcher.model.model_sampling)
        easycache: Union[EasyCacheHolder, LazyCacheHolder] = guider.model_options['transformer_options']['easycache']
        logging.info(f"{easycache.name} enabled - threshold: {easycache.reuse_threshold}, start_percent: {easycache.start_percent}, end_percent: {easycache.end_percent}")
        return executor(*args, **kwargs)
    finally:
        easycache = guider.model_options['transformer_options']['easycache']
        output_change_rates = easycache.output_change_rates
        approx_output_change_rates = easycache.approx_output_change_rates
        if easycache.verbose:
            logging.info(f"{easycache.name} [verbose] - output_change_rates {len(output_change_rates)}: {output_change_rates}")
            logging.info(f"{easycache.name} [verbose] - approx_output_change_rates {len(approx_output_change_rates)}: {approx_output_change_rates}")
        total_steps = len(args[3])-1
        # catch division by zero for log statement; sucks to crash after all sampling is done
        try:
            speedup = total_steps/(total_steps-easycache.total_steps_skipped)
        except ZeroDivisionError:
            speedup = 1.0
        logging.info(f"{easycache.name} - skipped {easycache.total_steps_skipped}/{total_steps} steps ({speedup:.2f}x speedup).")
        easycache.reset()
        guider.model_options = orig_model_options



class EasyCacheHolder:
    def __init__(self, reuse_threshold: float, start_percent: float, end_percent: float, subsample_factor: int, offload_cache_diff: bool, verbose: bool=False, output_channels: int=None):
        self.name = "EasyCache"
        self.reuse_threshold = reuse_threshold
        self.start_percent = start_percent
        self.end_percent = end_percent
        self.subsample_factor = subsample_factor
        self.offload_cache_diff = offload_cache_diff
        self.verbose = verbose
        # timestep values
        self.start_t = 0.0
        self.end_t = 0.0
        # control values
        self.relative_transformation_rate: float = None
        self.cumulative_change_rate = 0.0
        self.initial_step = True
        self.skip_current_step = False
        # cache values
        self.first_cond_uuid = None
        self.x_prev_subsampled: torch.Tensor = None
        self.output_prev_subsampled: torch.Tensor = None
        self.output_prev_norm: torch.Tensor = None
        self.uuid_cache_diffs: dict[UUID, torch.Tensor] = {}
        self.uuid_cache_diffs_audio: dict[UUID, torch.Tensor] = {}
        self.output_change_rates = []
        self.approx_output_change_rates = []
        self.total_steps_skipped = 0
        # how to deal with mismatched dims
        self.allow_mismatch = True
        self.cut_from_start = True
        self.state_metadata = None
        self.output_channels = output_channels

    def is_past_end_timestep(self, timestep: float) -> bool:
        return not (timestep[0] > self.end_t).item()

    def should_do_easycache(self, timestep: float) -> bool:
        return (timestep[0] <= self.start_t).item()

    def has_x_prev_subsampled(self) -> bool:
        return self.x_prev_subsampled is not None

    def has_output_prev_subsampled(self) -> bool:
        return self.output_prev_subsampled is not None

    def has_output_prev_norm(self) -> bool:
        return self.output_prev_norm is not None

    def has_relative_transformation_rate(self) -> bool:
        return self.relative_transformation_rate is not None

    def prepare_timesteps(self, model_sampling):
        self.start_t = model_sampling.percent_to_sigma(self.start_percent)
        self.end_t = model_sampling.percent_to_sigma(self.end_percent)
        return self

    def subsample(self, x: torch.Tensor, uuids: list[UUID], clone: bool = True) -> torch.Tensor:
        batch_offset = x.shape[0] // len(uuids)
        uuid_idx = uuids.index(self.first_cond_uuid)
        if self.subsample_factor > 1:
            to_return = x[uuid_idx*batch_offset:(uuid_idx+1)*batch_offset, ..., ::self.subsample_factor, ::self.subsample_factor]
            if clone:
                return to_return.clone()
            return to_return
        to_return = x[uuid_idx*batch_offset:(uuid_idx+1)*batch_offset, ...]
        if clone:
            return to_return.clone()
        return to_return

    def can_apply_cache_diff(self, uuids: list[UUID]) -> bool:
        return all(uuid in self.uuid_cache_diffs for uuid in uuids)

    def apply_cache_diff(self, x: torch.Tensor, uuids: list[UUID], is_audio: bool = False):
        if self.first_cond_uuid in uuids and not is_audio:
            self.total_steps_skipped += 1
        cache_diffs = self.uuid_cache_diffs_audio if is_audio else self.uuid_cache_diffs
        batch_offset = x.shape[0] // len(uuids)
        for i, uuid in enumerate(uuids):
            # slice out only what is relevant to this cond
            batch_slice = [slice(i*batch_offset,(i+1)*batch_offset)]
            # if cached dims don't match x dims, cut off excess and hope for the best (cosmos world2video)
            if x.shape[1:] != cache_diffs[uuid].shape[1:]:
                if not self.allow_mismatch:
                    raise ValueError(f"Cached dims {self.uuid_cache_diffs[uuid].shape} don't match x dims {x.shape} - this is no good")
                slicing = []
                skip_this_dim = True
                for dim_u, dim_x in zip(cache_diffs[uuid].shape, x.shape):
                    if skip_this_dim:
                        skip_this_dim = False
                        continue
                    if dim_u != dim_x:
                        if self.cut_from_start:
                            slicing.append(slice(dim_x-dim_u, None))
                        else:
                            slicing.append(slice(None, dim_u))
                    else:
                        slicing.append(slice(None))
                batch_slice = batch_slice + slicing
            x[tuple(batch_slice)] += cache_diffs[uuid].to(x.device)
        return x

    def update_cache_diff(self, output: torch.Tensor, x: torch.Tensor, uuids: list[UUID], is_audio: bool = False):
        cache_diffs = self.uuid_cache_diffs_audio if is_audio else self.uuid_cache_diffs
        # if output dims don't match x dims, cut off excess and hope for the best (cosmos world2video)
        if output.shape[1:] != x.shape[1:]:
            if not self.allow_mismatch:
                raise ValueError(f"Output dims {output.shape} don't match x dims {x.shape} - this is no good")
            slicing = []
            skip_dim = True
            for dim_o, dim_x in zip(output.shape, x.shape):
                if not skip_dim and dim_o != dim_x:
                    if self.cut_from_start:
                        slicing.append(slice(dim_x-dim_o, None))
                    else:
                        slicing.append(slice(None, dim_o))
                else:
                    slicing.append(slice(None))
                skip_dim = False
            x = x[tuple(slicing)]
        diff = output - x
        batch_offset = diff.shape[0] // len(uuids)
        for i, uuid in enumerate(uuids):
            cache_diffs[uuid] = diff[i*batch_offset:(i+1)*batch_offset, ...]

    def has_first_cond_uuid(self, uuids: list[UUID]) -> bool:
        return self.first_cond_uuid in uuids

    def check_metadata(self, x: torch.Tensor) -> bool:
        metadata = (x.device, x.dtype, x.shape[1:])
        if self.state_metadata is None:
            self.state_metadata = metadata
            return True
        if metadata == self.state_metadata:
            return True
        logging.warn(f"{self.name} - Tensor shape, dtype or device changed, resetting state")
        self.reset()
        return False

    def reset(self):
        self.relative_transformation_rate = 0.0
        self.cumulative_change_rate = 0.0
        self.initial_step = True
        self.skip_current_step = False
        self.output_change_rates = []
        self.first_cond_uuid = None
        del self.x_prev_subsampled
        self.x_prev_subsampled = None
        del self.output_prev_subsampled
        self.output_prev_subsampled = None
        del self.output_prev_norm
        self.output_prev_norm = None
        del self.uuid_cache_diffs
        self.uuid_cache_diffs = {}
        del self.uuid_cache_diffs_audio
        self.uuid_cache_diffs_audio = {}
        self.total_steps_skipped = 0
        self.state_metadata = None
        return self

    def clone(self):
        return EasyCacheHolder(self.reuse_threshold, self.start_percent, self.end_percent, self.subsample_factor, self.offload_cache_diff, self.verbose, output_channels=self.output_channels)

    def pp_check_microbatch(self, x_input, transformer_options: dict):
        """Main-thread PP gate check (must be called with cond microbatch first).

        Returns `(hit, cached_output, commit_state)`:
        - If `hit` is True, `cached_output` is ready on `d_0` and the microbatch skips the 1F1B wave.
        - If `hit` is False, dispatch the microbatch in the 1F1B wave and then call `pp_commit_microbatch(output, commit_state)` on the main thread.
        """
        x, ax = _extract_tensor(x_input, self.output_channels)
        sigmas = transformer_options["sigmas"]
        uuids = transformer_options["uuids"]
        if sigmas is not None and self.is_past_end_timestep(sigmas):
            return False, None, {"bypass": True}
        has_first_cond_uuid = self.has_first_cond_uuid(uuids)
        next_x_prev = x
        input_change = None
        do_easycache = self.should_do_easycache(sigmas)
        if do_easycache:
            self.check_metadata(x)
            can_apply_cache_diff = self.can_apply_cache_diff(uuids)
            if self.skip_current_step and can_apply_cache_diff:
                if self.verbose:
                    logging.info(f"EasyCache [verbose] - was marked to skip this step by {self.first_cond_uuid}. Present uuids: {uuids}")
                result = self.apply_cache_diff(x.clone(), uuids)
                if ax is not None:
                    result_audio = self.apply_cache_diff(ax.clone(), uuids, is_audio=True)
                    return True, [result, result_audio], None
                return True, result, None
            if self.initial_step:
                self.first_cond_uuid = uuids[0]
                has_first_cond_uuid = self.has_first_cond_uuid(uuids)
                self.initial_step = False
            if has_first_cond_uuid:
                if self.has_x_prev_subsampled():
                    input_change = (self.subsample(x, uuids, clone=False) - self.x_prev_subsampled).flatten().abs().mean()
                if self.has_output_prev_norm() and self.has_relative_transformation_rate():
                    approx_output_change_rate = (self.relative_transformation_rate * input_change) / self.output_prev_norm
                    self.cumulative_change_rate += approx_output_change_rate
                    if self.cumulative_change_rate < self.reuse_threshold and can_apply_cache_diff:
                        if self.verbose:
                            logging.info(f"EasyCache [verbose] - skipping step; cumulative_change_rate: {self.cumulative_change_rate}, reuse_threshold: {self.reuse_threshold}")
                        self.skip_current_step = True
                        result = self.apply_cache_diff(x.clone(), uuids)
                        if ax is not None:
                            result_audio = self.apply_cache_diff(ax.clone(), uuids, is_audio=True)
                            return True, [result, result_audio], None
                        return True, result, None
                    else:
                        if self.verbose:
                            logging.info(f"EasyCache [verbose] - NOT skipping step; cumulative_change_rate: {self.cumulative_change_rate}, reuse_threshold: {self.reuse_threshold}")
                        self.cumulative_change_rate = 0.0
        state = {
            "bypass": False,
            "has_first_cond_uuid": has_first_cond_uuid,
            "next_x_prev": next_x_prev,
            "ax": ax,
            "input_change": input_change,
            "uuids": list(uuids),
        }
        return False, None, state

    def pp_commit_microbatch(self, full_output, state):
        """Main-thread post-wave EasyCache state update for a computed microbatch."""
        if state is None or state.get("bypass"):
            return full_output
        uuids = state["uuids"]
        has_first_cond_uuid = state["has_first_cond_uuid"]
        next_x_prev = state["next_x_prev"]
        ax = state["ax"]
        input_change = state["input_change"]
        output, audio_output = _extract_tensor(full_output, self.output_channels)
        if has_first_cond_uuid and self.has_output_prev_norm():
            output_change = (self.subsample(output, uuids, clone=False) - self.output_prev_subsampled).flatten().abs().mean()
            if self.verbose:
                output_change_rate = output_change / self.output_prev_norm
                self.output_change_rates.append(output_change_rate.item())
            if self.has_relative_transformation_rate():
                approx_output_change_rate = (self.relative_transformation_rate * input_change) / self.output_prev_norm
                self.approx_output_change_rates.append(approx_output_change_rate.item())
                if self.verbose:
                    logging.info(f"EasyCache [verbose] - approx_output_change_rate: {approx_output_change_rate}")
            if input_change is not None:
                self.relative_transformation_rate = output_change / input_change
            if self.verbose:
                logging.info(f"EasyCache [verbose] - output_change_rate: {output_change_rate}")
        self.update_cache_diff(output, next_x_prev, uuids)
        if audio_output is not None:
            self.update_cache_diff(audio_output, ax, uuids, is_audio=True)
        if has_first_cond_uuid:
            self.x_prev_subsampled = self.subsample(next_x_prev, uuids)
            self.output_prev_subsampled = self.subsample(output, uuids)
            self.output_prev_norm = output.flatten().abs().mean()
            if self.verbose:
                logging.info(f"EasyCache [verbose] - x_prev_subsampled: {self.x_prev_subsampled.shape}")
        return full_output



# EasyCacheNode.execute
def easycache_node(model: io.Model.Type, reuse_threshold: float, start_percent: float, end_percent: float, verbose: bool):
    model = model.clone()
    model.model_options["transformer_options"]["easycache"] = EasyCacheHolder(reuse_threshold, start_percent, end_percent, subsample_factor=8, offload_cache_diff=False, verbose=verbose, output_channels=model.model.latent_format.latent_channels)
    model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, "easycache", easycache_sample_wrapper)
    model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.CALC_COND_BATCH, "easycache", easycache_calc_cond_batch_wrapper)
    model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "easycache", easycache_forward_wrapper)
    return model


class LazyCacheHolder:
    def __init__(self, reuse_threshold: float, start_percent: float, end_percent: float, subsample_factor: int, offload_cache_diff: bool, verbose: bool=False, output_channels: int=None):
        self.name = "LazyCache"
        self.reuse_threshold = reuse_threshold
        self.start_percent = start_percent
        self.end_percent = end_percent
        self.subsample_factor = subsample_factor
        self.offload_cache_diff = offload_cache_diff
        self.verbose = verbose
        # timestep values
        self.start_t = 0.0
        self.end_t = 0.0
        # control values
        self.relative_transformation_rate: float = None
        self.cumulative_change_rate = 0.0
        self.initial_step = True
        # cache values
        self.x_prev_subsampled: torch.Tensor = None
        self.output_prev_subsampled: torch.Tensor = None
        self.output_prev_norm: torch.Tensor = None
        self.cache_diff: torch.Tensor = None
        self.output_change_rates = []
        self.approx_output_change_rates = []
        self.total_steps_skipped = 0
        self.state_metadata = None
        self.output_channels = output_channels

    def has_cache_diff(self) -> bool:
        return self.cache_diff is not None

    def is_past_end_timestep(self, timestep: float) -> bool:
        return not (timestep[0] > self.end_t).item()

    def should_do_easycache(self, timestep: float) -> bool:
        return (timestep[0] <= self.start_t).item()

    def has_x_prev_subsampled(self) -> bool:
        return self.x_prev_subsampled is not None

    def has_output_prev_subsampled(self) -> bool:
        return self.output_prev_subsampled is not None

    def has_output_prev_norm(self) -> bool:
        return self.output_prev_norm is not None

    def has_relative_transformation_rate(self) -> bool:
        return self.relative_transformation_rate is not None

    def prepare_timesteps(self, model_sampling):
        self.start_t = model_sampling.percent_to_sigma(self.start_percent)
        self.end_t = model_sampling.percent_to_sigma(self.end_percent)
        return self

    def subsample(self, x: torch.Tensor, clone: bool = True) -> torch.Tensor:
        if self.subsample_factor > 1:
            to_return = x[..., ::self.subsample_factor, ::self.subsample_factor]
            if clone:
                return to_return.clone()
            return to_return
        if clone:
            return x.clone()
        return x

    def apply_cache_diff(self, x: torch.Tensor):
        self.total_steps_skipped += 1
        return x + self.cache_diff.to(x.device)

    def update_cache_diff(self, output: torch.Tensor, x: torch.Tensor):
        self.cache_diff = output - x

    def check_metadata(self, x: torch.Tensor) -> bool:
        metadata = (x.device, x.dtype, x.shape)
        if self.state_metadata is None:
            self.state_metadata = metadata
            return True
        if metadata == self.state_metadata:
            return True
        logging.warn(f"{self.name} - Tensor shape, dtype or device changed, resetting state")
        self.reset()
        return False

    def reset(self):
        self.relative_transformation_rate = 0.0
        self.cumulative_change_rate = 0.0
        self.initial_step = True
        self.output_change_rates = []
        self.approx_output_change_rates = []
        del self.cache_diff
        self.cache_diff = None
        del self.x_prev_subsampled
        self.x_prev_subsampled = None
        del self.output_prev_subsampled
        self.output_prev_subsampled = None
        del self.output_prev_norm
        self.output_prev_norm = None
        self.total_steps_skipped = 0
        self.state_metadata = None
        return self

    def clone(self):
        return LazyCacheHolder(self.reuse_threshold, self.start_percent, self.end_percent, self.subsample_factor, self.offload_cache_diff, self.verbose, output_channels=self.output_channels)



# LazyCacheNode.execute
def lazycache_node(model: io.Model.Type, reuse_threshold: float, start_percent: float, end_percent: float, verbose: bool):
    model = model.clone()
    model.model_options["transformer_options"]["easycache"] = LazyCacheHolder(reuse_threshold, start_percent, end_percent, subsample_factor=8, offload_cache_diff=False, verbose=verbose, output_channels=model.model.latent_format.latent_channels)
    model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, "lazycache", easycache_sample_wrapper)
    model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.PREDICT_NOISE, "lazycache", lazycache_predict_noise_wrapper)
    return model


# reForge's, not a copy: EasyCacheNode with its node defaults
def easycache(model, reuse_threshold=0.2, start_percent=0.15, end_percent=0.95, verbose=False):
    return easycache_node(model, reuse_threshold, start_percent, end_percent, verbose)


# reForge's, not a copy: LazyCacheNode with its node defaults
def lazycache(model, reuse_threshold=0.2, start_percent=0.15, end_percent=0.95, verbose=False):
    return lazycache_node(model, reuse_threshold, start_percent, end_percent, verbose)


def forecast_forward_wrapper(executor, *args, **kwargs):
    transformer_options: dict[str] = args[-1]
    if not isinstance(transformer_options, dict):
        transformer_options = kwargs.get("transformer_options")
        if not transformer_options:
            transformer_options = args[-2]
    if transformer_options.get("_pp_cache_handled_forecast_cache"):
        return executor(*args, **kwargs)
    cache: ForecastCacheHolder = transformer_options["forecast_cache"]
    step = cache.step_position(transformer_options["sigmas"][0].item())
    window = transformer_options.get("context_window")
    keys = [cache.pass_key((uuid, None if window is None else tuple(window.index_list))) for uuid in transformer_options["uuids"]]
    # the network's own input and output, audio/video models pass one tensor per stream and each is fitted and judged alone
    streams = args[0] if isinstance(args[0], list) else [args[0]]
    rows = list(zip(*(s.chunk(len(keys)) for s in streams)))
    full = cache.is_full_step(step, keys, rows)
    if full or not all(cache.is_fresh(k) for k in keys):
        output = executor(*args, **kwargs)
        cache.real_calls += 1
        # only computed steps feed the history, a stale key outside them just runs the model
        if full:
            cache.begin_full_step(int(step + 1e-4))
            outputs = output if isinstance(output, list) else [output]
            for k, d, x in zip(keys, zip(*(o.chunk(len(keys)) for o in outputs)), rows):
                cache.observe(k, step, d, x)
            cache.update_rate(keys)
        return output
    cache.forecast_calls += 1
    forecast = [torch.cat(d) for d in zip(*(cache.forecast(k, step, x) for k, x in zip(keys, rows)))]
    return forecast if len(forecast) > 1 else forecast[0]


def forecast_predict_noise_wrapper(executor, *args, **kwargs):
    executor.class_obj.model_options["transformer_options"]["forecast_cache"].passes = {}
    return executor(*args, **kwargs)


def forecast_sampler_wrapper(executor, guider, sigmas, *args, **kwargs):
    guider.model_options["transformer_options"]["forecast_cache"].prepare(sigmas, guider.model_patcher.get_model_object("model_sampling"))
    return executor(guider, sigmas, *args, **kwargs)


def forecast_sample_wrapper(executor, *args, **kwargs):
    model_options = executor.class_obj.model_options
    cache = model_options["transformer_options"]["forecast_cache"] = model_options["transformer_options"]["forecast_cache"].clone()
    # added here to run inside the context window wrapper, which calls the sampler once per sequential window
    comfy.patcher_extension.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, "forecast_cache", forecast_sampler_wrapper, model_options, is_model_options=True)
    try:
        return executor(*args, **kwargs)
    finally:
        calls = cache.real_calls + cache.forecast_calls
        if calls > 0:
            logging.info(f"ForecastCache - forecast {cache.forecast_calls}/{calls} model calls ({calls / cache.real_calls:.2f}x speedup).")
        cache.history.clear()
        cache.fit.clear()


class ForecastCacheHolder:
    def __init__(self, reuse_threshold: float, start_percent: float, end_percent: float, max_skip: int):
        self.reuse_threshold = reuse_threshold
        self.start_percent = start_percent
        self.end_percent = end_percent
        self.max_skip = max_skip
        # (uuid, context window, pass) -> last four computed calls as (step position, outputs, inputs), one tensor per stream
        self.history = {}
        self.fit = {}
        self.passes = {}
        self.real_calls = 0
        self.forecast_calls = 0

    def prepare(self, sigmas, model_sampling):
        # once per sampler run, sequential context windows make one for each window and one more for the joint steps
        self.sigmas = sigmas.tolist()
        # a step landing exactly on a percent is computed, whichever way float rounding fell
        self.start_sigma = float(model_sampling.percent_to_sigma(self.start_percent)) * (1 - 1e-5)
        self.end_sigma = float(model_sampling.percent_to_sigma(self.end_percent)) * (1 + 1e-5)
        self.history.clear()
        self.fit.clear()
        self.decided = {}
        self.last_full = -1
        self.last_gap = 0
        # skip decisions follow the first conditioning, like EasyCache
        self.ref_key = None
        self.rate = None
        self.change = []

    def step_position(self, sigma):
        # fractional step index, the final sigma counts as the last step
        s = self.sigmas
        for i in range(len(s) - 1):
            if sigma >= s[i + 1]:
                return min(i + max((s[i] - sigma) / max(s[i] - s[i + 1], 1e-12), 0.0), len(s) - 2.0)
        return len(s) - 2.0

    def is_full_step(self, step, keys, rows):
        i = int(step + 1e-4)
        if i not in self.decided:
            sigma = self.sigmas[i]
            full = (i < 3 or sigma > self.start_sigma or sigma <= self.end_sigma
                    or self.rate is None or self.ref_key not in keys or self.ref_key not in self.history)
            if not full:
                # EasyCache's estimate: relative change of the output predicted from how far the input moved since the last computed step
                _, d_ref, x_ref = self.history[self.ref_key][-1]
                x = rows[keys.index(self.ref_key)]
                self.change = [c + r * (xs[:, :xr.shape[1]] - xr.to(xs.device)).abs().mean().item() / dr.abs().mean().item()
                               for c, r, xs, xr, dr in zip(self.change, self.rate, x, x_ref, d_ref)]
                # gaps grow by at most one step, a long skip right after the start costs the most
                full = max(self.change) >= self.reuse_threshold or i - self.last_full > min(self.last_gap, self.max_skip)
            if full:
                self.change = [0.0] * len(rows[0])
                self.last_gap = i - self.last_full
            self.decided[i] = full
        return self.decided[i]

    def update_rate(self, keys):
        if self.ref_key is None:
            self.ref_key = keys[0]
        hist = self.history.get(self.ref_key, [])
        if self.ref_key in keys and len(hist) >= 2:
            (_, d1, x1), (_, d2, x2) = hist[-2:]
            dx = [(b - a).abs().mean().item() for a, b in zip(x1, x2)]
            dd = [(b - a).abs().mean().item() for a, b in zip(d1, d2)]
            self.rate = [b / a if a > 0 else 0.0 for a, b in zip(dx, dd)]

    def pass_key(self, key):
        # guidance passes (SLG, PAG, SAG) re-run a cond within the same model evaluation and get their own history
        n = self.passes.get(key, 0)
        self.passes[key] = n + 1
        return key + (n,)

    def is_fresh(self, key):
        return key in self.history and int(self.history[key][-1][0] + 1e-4) == self.last_full

    def begin_full_step(self, step):
        if step != self.last_full:
            # keys missing from the previous computed step (shifting context windows, dropped conds) are not forecast again
            self.history = {k: h for k, h in self.history.items() if h[-1][0] >= self.last_full - 1e-4}
            self.fit = {k: f for k, f in self.fit.items() if k in self.history}
            self.last_full = step

    def observe(self, key, step, d, x):
        device = d[0].device
        # forecasts go back in the dtype the model returns, not always its input's
        self.dtypes = [v.dtype for v in d]
        hist = [(s, [v.to(device) for v in hd], [v.to(device) for v in hx]) for s, hd, hx in self.history.get(key, []) if abs(s - step) >= 1e-4][-3:]
        # kept across steps in float32, the fits sum over whole latents; the input is cut to the output's channels
        with comfy.model_prefetch.pause_malloc_graph():
            hist.append((step, [v.to(torch.float32, copy=True) for v in d], [xs[:, :v.shape[1]].to(torch.float32, copy=True) for v, xs in zip(d, x)]))
        self.history[key] = hist
        if len(hist) < 2:
            return
        # per stream: output ~ r(step) + c * x, c fitted on the last computed transition, the damping beta on the last two
        fit = []
        for n in range(len(d)):
            stream = [(s, hd[n], hx[n]) for s, hd, hx in hist]
            (t1, d1, x1), (t2, d2, x2) = stream[-2:]
            dx = x2 - x1
            c = max((torch.sum((d2 - d1) * dx) / torch.sum(dx * dx).clamp_min(1e-20)).item(), 0.0)
            num = den = 0.0
            for (ta, da, xa), (tb, db, xb), (tc, dc, xc) in zip(stream, stream[1:], stream[2:]):
                p = (db - da - c * (xb - xa)) * ((tc - tb) / (tb - ta))
                num += torch.sum((dc - db - c * (xc - xb)) * p).item()
                den += torch.sum(p * p).item()
            beta = min(max(num / max(den, 1e-20), 0.0), 1.0)
            # least-squares damping falls short the same way in every gap, so damp less
            fit.append((c, 10 * beta / (9 * beta + 1)))
        self.fit[key] = fit

    def forecast(self, key, step, x):
        out = []
        for n, xs in enumerate(x):
            hist = [(s, hd[n].to(xs.device), hx[n].to(xs.device)) for s, hd, hx in self.history[key][-3:]]
            if key not in self.fit:
                out.append(hist[-1][1].to(self.dtypes[n]))
                continue
            c, beta = self.fit[key][n]
            (t1, d1, x1), (t2, d2, x2) = hist[-2:]
            r1, r2 = d1 - c * x1, d2 - c * x2
            f = torch.lerp(r2, r1, beta * ((t2 - step) / (t2 - t1))).add_(xs[:, :x2.shape[1]], alpha=c)
            if len(hist) > 2:
                # half the change of slope between the last two computed intervals
                t0, d0, x0 = hist[0]
                f.add_((r2 - r1) / (t2 - t1) - (r1 - (d0 - c * x0)) / (t1 - t0), alpha=0.5 * beta * (step - t2) ** 2 / (t2 - t1))
            out.append(f.to(self.dtypes[n]))
        return out

    def clone(self):
        return ForecastCacheHolder(self.reuse_threshold, self.start_percent, self.end_percent, self.max_skip)

    def pp_check_microbatch(self, x_input, transformer_options: dict):
        """Main-thread PP gate check for ForecastCache (must evaluate cond/ref_key first).

        Returns `(hit, forecast_output, commit_state)`:
        - If `hit` is True, `forecast_output` is produced on `d_0` and skips the 1F1B wave.
        - If `hit` is False, run the microbatch in the 1F1B wave and call `pp_commit_microbatch(output, commit_state)` on the main thread.
        """
        step = self.step_position(transformer_options["sigmas"][0].item())
        window = transformer_options.get("context_window")
        keys = [self.pass_key((uuid, None if window is None else tuple(window.index_list))) for uuid in transformer_options["uuids"]]
        streams = x_input if isinstance(x_input, list) else [x_input]
        rows = list(zip(*(s.chunk(len(keys)) for s in streams)))
        full = self.is_full_step(step, keys, rows)
        if full or not all(self.is_fresh(k) for k in keys):
            return False, None, {"step": step, "keys": keys, "rows": rows, "full": full}
        self.forecast_calls += 1
        forecast = [torch.cat(d) for d in zip(*(self.forecast(k, step, x) for k, x in zip(keys, rows)))]
        return True, (forecast if len(forecast) > 1 else forecast[0]), None

    def pp_commit_microbatch(self, output, state):
        """Main-thread post-wave ForecastCache state update for a computed microbatch."""
        if state is None:
            return output
        self.real_calls += 1
        if state["full"]:
            step = state["step"]
            keys = state["keys"]
            rows = state["rows"]
            self.begin_full_step(int(step + 1e-4))
            outputs = output if isinstance(output, list) else [output]
            for k, d, x in zip(keys, zip(*(o.chunk(len(keys)) for o in outputs)), rows):
                self.observe(k, step, d, x)
            self.update_rate(keys)
        return output


# ForecastCacheNode.execute
def forecast_cache_node(model: io.Model.Type, reuse_threshold: float, start_percent: float, end_percent: float, max_skip: int):
    model = model.clone()
    model.model_options["transformer_options"]["forecast_cache"] = ForecastCacheHolder(reuse_threshold, start_percent, end_percent, max_skip)
    model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, "forecast_cache", forecast_sample_wrapper)
    model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.PREDICT_NOISE, "forecast_cache", forecast_predict_noise_wrapper)
    model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "forecast_cache", forecast_forward_wrapper)
    return model


# reForge's, not a copy: ForecastCacheNode with its node defaults
def forecast_cache(model, reuse_threshold=0.2, start_percent=0.15, end_percent=0.9, max_skip=2):
    return forecast_cache_node(model, reuse_threshold, start_percent, end_percent, max_skip)
