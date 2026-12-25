from modules.shared import opts
import torch
import uuid
import gc
from modules import prompt_parser, sd_samplers_common
import modules.shared as shared
from modules.script_callbacks import CFGDenoiserParams, cfg_denoiser_callback
from modules.script_callbacks import CFGDenoisedParams, cfg_denoised_callback
from modules.script_callbacks import AfterCFGCallbackParams, cfg_after_cfg_callback
from modules_forge import forge_sampler
from comfy.conds import CONDRegular
import comfy.model_patcher
import comfy.samplers
from comfy.samplers import sampling_function
from modules_forge.comfy_recipes import perpneg
import comfy.patcher_extension
from comfy.patcher_extension import merge_nested_dicts


def catenate_conds(conds):
    if not isinstance(conds[0], dict):
        return torch.cat(conds)

    return {key: torch.cat([x[key] for x in conds]) for key in conds[0].keys()}


def subscript_cond(cond, a, b):
    if not isinstance(cond, dict):
        return cond[a:b]

    return {key: vec[a:b] for key, vec in cond.items()}


def pad_cond(tensor, repeats, empty):
    if not isinstance(tensor, dict):
        return torch.cat([tensor, empty.repeat((tensor.shape[0], repeats, 1))], axis=1)

    tensor['crossattn'] = pad_cond(tensor['crossattn'], repeats, empty)
    return tensor

class CFGDenoiser(torch.nn.Module):
    def __init__(self, sampler):
        super().__init__()
        self.model_wrap = None
        self.mask = None
        self.nmask = None
        self.init_latent = None
        self.steps = None
        self.total_steps = None
        self.step = 0
        self.cond_uuids = {}
        self.image_cfg_scale = None
        self.padded_cond_uncond = False
        self.padded_cond_uncond_v0 = False
        self.sampler = sampler
        self.model_wrap = None
        self.p = None
        self.mask_before_denoising = False
        self.classic_ddim_eps_estimation = False
        self.cond_scale_miltiplier = 1.0
        self.need_last_noise_uncond = False
        self.last_noise_uncond = None
        self.sample_sigmas = None
        self._refiner_cfg_scale = None
        self._refiner_cfg_applied = False
        self._refiner_stage_done = False
        self._cached_base_mo_refs = None
        self._cached_base_mo = None
        self._cached_blend_masks = None
        from modules_forge import sampling_host
        self._row_conds_cache = sampling_host.RowCondsPassCache()

    @property
    def inner_model(self):
        raise NotImplementedError()

    def combine_denoised(self, x_out, conds_list, uncond, cond_scale):
        return x_out

    def combine_denoised_for_edit_model(self, x_out, cond_scale):
        out_cond, out_img_cond, out_uncond = x_out.chunk(3)
        denoised = out_uncond + cond_scale * (out_cond - out_img_cond) + self.image_cfg_scale * (out_img_cond - out_uncond)

        return denoised

    def get_pred_x0(self, x_in, x_out, sigma):
        return x_out

    def update_inner_model(self):
        self.model_wrap = None

        c, uc = self.p.get_conds()
        self.sampler.sampler_extra_args['cond'] = c
        self.sampler.sampler_extra_args['uncond'] = uc
        if getattr(self.sampler.model_wrap, 'inner_model', None) is not shared.sd_model:
            self.sampler.model_wrap = self.inner_model
            gc.collect()
        if hasattr(self.sampler, 'unet'):
            self.sampler.model, self.sampler.unet = shared.sd_model, shared.sd_model.forge_objects.unet

    def pad_cond_uncond(self, cond, uncond):
        empty = shared.sd_model.cond_stage_model_empty_prompt
        num_repeats = (cond.shape[1] - uncond.shape[1]) // empty.shape[1]

        if num_repeats < 0:
            cond = pad_cond(cond, -num_repeats, empty)
            if hasattr(cond, '_orig_seq_lens'):
                delattr(cond, '_orig_seq_lens')
            self.padded_cond_uncond = True
        elif num_repeats > 0:
            uncond = pad_cond(uncond, num_repeats, empty)
            if hasattr(uncond, '_orig_seq_lens'):
                delattr(uncond, '_orig_seq_lens')
            self.padded_cond_uncond = True

        return cond, uncond

    def pad_cond_uncond_v0(self, cond, uncond):
        is_dict_cond = isinstance(uncond, dict)
        uncond_vec = uncond['crossattn'] if is_dict_cond else uncond

        if uncond_vec.shape[1] < cond.shape[1]:
            last_vector = uncond_vec[:, -1:]
            last_vector_repeated = last_vector.repeat([1, cond.shape[1] - uncond_vec.shape[1], 1])
            uncond_vec = torch.hstack([uncond_vec, last_vector_repeated])
            self.padded_cond_uncond_v0 = True
        elif uncond_vec.shape[1] > cond.shape[1]:
            uncond_vec = uncond_vec[:, :cond.shape[1]]
            self.padded_cond_uncond_v0 = True

        if is_dict_cond:
            uncond['crossattn'] = uncond_vec
        else:
            uncond = uncond_vec
        if self.padded_cond_uncond_v0 and hasattr(uncond, '_orig_seq_lens'):
            delattr(uncond, '_orig_seq_lens')

        return cond, uncond

    def forward(self, x, sigma, uncond, cond, cond_scale, s_min_uncond, image_cond, **kwargs):
        if shared.state.interrupted or shared.state.skipped:
            raise sd_samplers_common.InterruptedException

        original_x_device = x.device
        original_x_dtype = x.dtype

        if self.classic_ddim_eps_estimation:
            acd = self.inner_model.inner_model.alphas_cumprod.to(sigma.device)
            fake_sigmas = ((1 - acd) / acd) ** 0.5
            real_sigma = fake_sigmas[sigma.round().long().clip(0, int(fake_sigmas.shape[0]))]
            real_sigma_data = 1.0
            x = x * (((real_sigma ** 2.0 + real_sigma_data ** 2.0) ** 0.5)[:, None, None, None])
            sigma = real_sigma

        if sd_samplers_common.apply_refiner(self, x):
            cond = self.sampler.sampler_extra_args['cond']
            uncond = self.sampler.sampler_extra_args['uncond']

        if getattr(shared.opts, "dynamic_clip_skip_enabled", False):
            schedule = getattr(self.p, "dynamic_clip_skip_schedule", None)
            cond_sets = getattr(self.p, "dynamic_clip_skip_sets", None) or {}
            if schedule:
                schedule_index = min(self.step, len(schedule) - 1)
                clip_skip = schedule[schedule_index]
                selected = cond_sets.get(clip_skip)
                if selected is not None:
                    cond, uncond = selected
        cond_composition, cond = prompt_parser.reconstruct_multicond_batch(cond, self.step)
        if uncond is None:
            uncond_composition, uncond = None, None
        elif isinstance(uncond, prompt_parser.MulticondLearnedConditioning) or hasattr(uncond, 'batch'):
            uncond_composition, uncond = prompt_parser.reconstruct_multicond_batch(uncond, self.step)
        else:
            uncond_composition, uncond = None, prompt_parser.reconstruct_cond_batch(uncond, self.step)

        is_edit_model = shared.sd_model.cond_stage_key == "edit" and self.image_cfg_scale is not None and self.image_cfg_scale != 1.0

        # If we use masks, blending between the denoised and original latent images occurs here.
        def apply_blend(current_latent, noisy_initial_latent=None):
            if noisy_initial_latent is None:
                noisy_initial_latent = self.init_latent
            if noisy_initial_latent is not None and (noisy_initial_latent.device != current_latent.device or noisy_initial_latent.dtype != current_latent.dtype):
                noisy_initial_latent = noisy_initial_latent.to(device=current_latent.device, dtype=current_latent.dtype)
            cached_bm = self._cached_blend_masks
            if (
                cached_bm is not None
                and cached_bm[0] is self.nmask
                and cached_bm[1] is self.mask
                and cached_bm[2] == current_latent.device
                and cached_bm[3] == current_latent.dtype
            ):
                nmask, mask = cached_bm[4]
            else:
                nmask = self.nmask.to(device=current_latent.device, dtype=current_latent.dtype) if (self.nmask.device != current_latent.device or self.nmask.dtype != current_latent.dtype) else self.nmask
                mask = self.mask.to(device=current_latent.device, dtype=current_latent.dtype) if (self.mask.device != current_latent.device or self.mask.dtype != current_latent.dtype) else self.mask
                self._cached_blend_masks = (self.nmask, self.mask, current_latent.device, current_latent.dtype, (nmask, mask))
            blended_latent = torch.lerp(noisy_initial_latent, current_latent, nmask)

            if self.p.scripts is not None:
                from modules import scripts
                mba = scripts.MaskBlendArgs(current_latent, nmask, noisy_initial_latent, mask, blended_latent, denoiser=self, sigma=sigma)
                self.p.scripts.on_mask_blend(self.p, mba)
                blended_latent = mba.blended_latent

            return blended_latent

        if self.mask_before_denoising and self.mask is not None:
            init_lat = self.init_latent.to(x.device)
            noisy_initial_latent = init_lat + sigma[:, None, None, None] * torch.randn_like(init_lat)
            x = apply_blend(x, noisy_initial_latent)

        denoiser_params = CFGDenoiserParams(x, image_cond, sigma, shared.state.sampling_step, shared.state.sampling_steps, cond, uncond, self)
        cfg_denoiser_callback(denoiser_params)

        # Initialize skip_uncond
        skip_uncond = uncond is None

        # NGMS logic

        if self.p.is_hr_pass == True:
            cond_scale = self.p.hr_cfg
        refiner_cfg_override = getattr(self, "_refiner_cfg_scale", None)
        if refiner_cfg_override is not None:
            cond_scale = refiner_cfg_override
        s_min_uncond = getattr(shared.opts, 's_min_uncond', 0.0)
        if s_min_uncond > 0 and sigma[0] < s_min_uncond and not is_edit_model:
            if self.step % 2 == 0 or shared.opts.s_min_uncond_all:
                skip_uncond = True
                self.p.extra_generation_params["NGMS"] = s_min_uncond
                if shared.opts.s_min_uncond_all:
                    self.p.extra_generation_params["NGMS all steps"] = shared.opts.s_min_uncond_all
                print(f"Applying NGMS at step {self.step}: s_min_uncond = {s_min_uncond}, sigma = {sigma[0]}")

        # Existing skip_early_cond logic
        if not skip_uncond:
            if self.step < shared.opts.skip_early_cond:
                skip_uncond = True
            elif shared.opts.skip_early_cond != 0. and self.step / self.total_steps <= shared.opts.skip_early_cond:
                skip_uncond = True
                self.p.extra_generation_params["Skip Early CFG"] = shared.opts.skip_early_cond

        # Implement padding logic
        self.padded_cond_uncond = False
        self.padded_cond_uncond_v0 = False
        if uncond is not None and shared.opts.pad_cond_uncond_v0 and cond.shape[1] != uncond.shape[1]:
            cond, uncond = self.pad_cond_uncond_v0(cond, uncond)
        elif uncond is not None and shared.opts.pad_cond_uncond and cond.shape[1] != uncond.shape[1]:
            cond, uncond = self.pad_cond_uncond(cond, uncond)

        unet_obj = self.inner_model.inner_model.forge_objects.unet
        model = unet_obj.model
        control = unet_obj.controlnet_linked_list
        extra_concat_condition = unet_obj.extra_concat_condition
        kw_mo = kwargs.get('model_options', None)
        eps_scaling = bool(opts.epsilon_scaling_enabled)
        base_mo_refs = (unet_obj, unet_obj.model_options, unet_obj.wrappers, unet_obj.callbacks, kw_mo, self.sample_sigmas)
        base_mo_meta = (
            len(unet_obj.model_options),
            len(unet_obj.wrappers),
            len(unet_obj.callbacks),
            len(kw_mo) if kw_mo else 0,
            eps_scaling,
        )
        if (
            self._cached_base_mo_refs is not None
            and self._cached_base_mo is not None
            and self._cached_base_mo_refs[1] == base_mo_meta
            and all(a is b for a, b in zip(self._cached_base_mo_refs[0], base_mo_refs))
        ):
            base_mo, base_to, base_pre, base_post = self._cached_base_mo
            model_options = dict(base_mo)
            model_options["transformer_options"] = dict(base_to)
            model_options["sampler_pre_cfg_function"] = list(base_pre)
            if base_post is not None:
                model_options["sampler_post_cfg_function"] = list(base_post)
        else:
            model_options = dict(unet_obj.model_options)
            if kw_mo:
                model_options.update(kw_mo)
            transformer_options = dict(model_options.get("transformer_options", {}))
            transformer_options["wrappers"] = merge_nested_dicts(transformer_options.get("wrappers", {}), unet_obj.wrappers)
            transformer_options["callbacks"] = merge_nested_dicts(transformer_options.get("callbacks", {}), unet_obj.callbacks)
            if self.sample_sigmas is not None:
                transformer_options["sample_sigmas"] = self.sample_sigmas
            model_options["transformer_options"] = transformer_options
            pre_fns = list(model_options.get("sampler_pre_cfg_function", [])) + [forge_sampler.edit_strength_pre_cfg]
            model_options["sampler_pre_cfg_function"] = pre_fns
            post_fns = None
            if eps_scaling:
                post_fns = list(model_options.get("sampler_post_cfg_function", [])) + [forge_sampler.epsilon_scaling_post_cfg]
                model_options["sampler_post_cfg_function"] = post_fns
            self._cached_base_mo_refs = (base_mo_refs, base_mo_meta)
            self._cached_base_mo = (dict(model_options), dict(transformer_options), list(pre_fns), list(post_fns) if post_fns is not None else None)
        model_options["_reforge_row_conds_cache"] = self._row_conds_cache
        seed = self.p.seeds[0]

        if denoiser_params.text_uncond is None:
            uncond_patched = []
        elif uncond_composition is not None and len(denoiser_params.text_uncond) == len(uncond):
            uncond_patched = forge_sampler.cond_from_a1111_to_patched_ldm_weighted(denoiser_params.text_uncond, uncond_composition)
            if any('_batch_row' in c for c in uncond_patched):
                for r in range(x.shape[0]):
                    row_items = [c for c in uncond_patched if c.get('_batch_row') == r]
                    if row_items and sum(c.get('strength', 1.0) for c in row_items) <= 0:
                        for c in row_items:
                            c['strength'] = 1.0
            elif sum(c.get('strength', 1.0) for c in uncond_patched) <= 0:
                for c in uncond_patched:
                    c['strength'] = 1.0
        else:
            uncond_patched = forge_sampler.cond_from_a1111_to_patched_ldm(denoiser_params.text_uncond)
        cond_patched = forge_sampler.cond_from_a1111_to_patched_ldm_weighted(denoiser_params.text_cond, cond_composition)
        has_batch_rows = any('_batch_row' in c for c in uncond_patched) or any('_batch_row' in c for c in cond_patched)
        if x.shape[0] > 1 and not is_edit_model and (has_batch_rows or getattr(shared.opts, 'batch_seed_exact_parity', True)):
            from modules_forge import sampling_host
            model_options = comfy.model_patcher.create_model_options_clone(model_options)
            comfy.patcher_extension.add_wrapper_with_key(
                comfy.patcher_extension.WrappersMP.CALC_COND_BATCH,
                "parallel_rows",
                sampling_host.parallel_rows_calc_cond_batch,
                model_options,
                is_model_options=True,
            )
        for kind, patched in (("uncond", uncond_patched), ("cond", cond_patched)):
            for i, c in enumerate(patched):
                c['uuid'] = self.cond_uuids.setdefault((kind, i), uuid.uuid4())

        if extra_concat_condition is not None:
            image_cond_in = extra_concat_condition
        else:
            image_cond_in = denoiser_params.image_cond

        if isinstance(image_cond_in, torch.Tensor):
            if image_cond_in.shape[0] == x.shape[0] \
                    and image_cond_in.shape[2] == x.shape[2] \
                    and image_cond_in.shape[3] == x.shape[3]:
                for i in range(len(uncond_patched)):
                    uncond_patched[i]['model_conds']['c_concat'] = CONDRegular(image_cond_in)
                for i in range(len(cond_patched)):
                    cond_patched[i]['model_conds']['c_concat'] = CONDRegular(image_cond_in)

        if getattr(self.p, 'is_hr_pass', False):
            perp_uc = getattr(self.p, 'hr_perp_uc', None)
            perp_scale = getattr(self.p, 'hr_perp_neg_scale', 0.0) or 0.0
        else:
            perp_uc = getattr(self.p, 'perp_uc', None)
            perp_scale = getattr(self.p, 'perp_neg_scale', 0.0) or 0.0
        perp_extra = []
        if not skip_uncond and perp_scale > 0:
            if perp_uc is not None:
                perp_comp, perp_cond = prompt_parser.reconstruct_multicond_batch(perp_uc, self.step)
                perp_extra = forge_sampler.cond_from_a1111_to_patched_ldm_weighted(perp_cond, perp_comp)
                for i, c in enumerate(perp_extra):
                    c['uuid'] = self.cond_uuids.setdefault(('perp', i), uuid.uuid4())
            elif getattr(shared.sd_model, 'cond_stage_model_empty_prompt', None) is not None:
                perp_extra = forge_sampler.cond_from_a1111_to_patched_ldm(shared.sd_model.cond_stage_model_empty_prompt)
                for i, c in enumerate(perp_extra):
                    c['uuid'] = self.cond_uuids.setdefault(('perp_empty', i), uuid.uuid4())
            if isinstance(image_cond_in, torch.Tensor) and image_cond_in.shape[0] == x.shape[0] and image_cond_in.shape[2] == x.shape[2] and image_cond_in.shape[3] == x.shape[3]:
                for c in perp_extra:
                    c['model_conds']['c_concat'] = CONDRegular(image_cond_in)

        if control is not None:
            for h in cond_patched + uncond_patched + perp_extra:
                h['control'] = control

        if perp_extra:
            model_options['disable_cfg1_optimization'] = True
            use_perp_branch = perp_uc is not None
            def _perp_cfg(args):
                perp_opts = {k: v for k, v in args['model_options'].items() if k != 'sampler_cfg_function'}
                (extra_pred,) = comfy.samplers.calc_cond_batch(args['model'], [perp_extra], args['input'], args['sigma'], perp_opts)
                if use_perp_branch:
                    return args['input'] - perpneg.perp_neg(args['input'], args['cond_denoised'], extra_pred, args['uncond_denoised'], perp_scale, args['cond_scale'])
                return args['input'] - perpneg.perp_neg(args['input'], args['cond_denoised'], args['uncond_denoised'], extra_pred, perp_scale, args['cond_scale'])
            model_options['sampler_cfg_function'] = _perp_cfg

        for modifier in model_options.get('conditioning_modifiers', []):
            model, x, sigma, uncond_patched, cond_patched, cond_scale, model_options, seed = modifier(model, x, sigma, uncond_patched, cond_patched, cond_scale, model_options, seed)

        predict_wrappers = comfy.patcher_extension.get_all_wrappers(comfy.patcher_extension.WrappersMP.PREDICT_NOISE, model_options, is_model_options=True)
        if predict_wrappers:
            def _predict_noise(x_, sigma_, model_options_, seed_):
                if skip_uncond:
                    return sampling_function(model, x_, sigma_, None, cond_patched, 1.0, model_options_, seed_)
                return sampling_function(model, x_, sigma_, uncond_patched, cond_patched, cond_scale, model_options_, seed_)
            had_self_mo = hasattr(self, "model_options")
            prev_self_mo = getattr(self, "model_options", None)
            self.model_options = model_options
            try:
                denoised = comfy.patcher_extension.WrapperExecutor.new_class_executor(_predict_noise, self, predict_wrappers).execute(x, sigma, model_options, seed)
            finally:
                if had_self_mo:
                    self.model_options = prev_self_mo
                else:
                    delattr(self, "model_options")
        elif skip_uncond:
            # Only use the conditional input when skipping unconditional
            denoised = sampling_function(model, x, sigma, None, cond_patched, 1.0, model_options, seed)
        else:
            denoised = sampling_function(model, x, sigma, uncond_patched, cond_patched, cond_scale, model_options, seed)

        denoised_params = CFGDenoisedParams(denoised, shared.state.sampling_step, shared.state.sampling_steps, self.inner_model)
        cfg_denoised_callback(denoised_params)
        denoised = denoised_params.x

        if self.need_last_noise_uncond:
            if skip_uncond:
                self.last_noise_uncond = torch.zeros_like(x)  # or another appropriate default
            else:
                self.last_noise_uncond = torch.clone(denoised[-x.shape[0]:])

        if is_edit_model:
            denoised = self.combine_denoised_for_edit_model(denoised, cond_scale * self.cond_scale_miltiplier)
        elif skip_uncond:
            # No need to combine, just use the conditional result
            pass
        else:
            denoised = self.combine_denoised(denoised, cond_composition, uncond, cond_scale * self.cond_scale_miltiplier)
        
        if not self.mask_before_denoising and self.mask is not None:
            denoised = apply_blend(denoised)
        preview = self.sampler.last_latent = denoised
        sd_samplers_common.store_latent(preview)
        after_cfg_callback_params = AfterCFGCallbackParams(denoised, shared.state.sampling_step, shared.state.sampling_steps)
        cfg_after_cfg_callback(after_cfg_callback_params)
        denoised = after_cfg_callback_params.x
        self.step += 1
        if self.classic_ddim_eps_estimation:
            eps = (x - denoised) / sigma[:, None, None, None]
            return eps
        return denoised.to(device=original_x_device, dtype=original_x_dtype)
    
